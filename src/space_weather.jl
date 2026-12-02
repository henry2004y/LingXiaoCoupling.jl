# Space-Weather Integration for Coupled MHD-PIC Simulations:
# 1. CoupledIonosphereManager: single shared IonosphereSolver driven by composite Fluid+PIC FACs
# 2. Non-double-counted two-way Exosphere partitioning between Fluid (outside active) & PIC (inside active)

"""
    CoupledIonosphereManager(solver::IonosphereSolver; r_fac, field_model = DipoleFieldModel(solver.frame),
                             cadence_steps = 1, cadence_dt = 0.0,
                             fluid_fac_scale = 1.0, pic_fac_scale = 1.0,
                             fluid_u_scale = 1.0, pic_e_scale = 1.0,
                             u_max = solver.config.u_max, active = true)

Manages a single shared `IonosphereElectrodynamics.IonosphereSolver` across a coupled
`LingXiaoFluid` + `LingXiaoPIC` simulation so both inner planetary boundaries observe the exact
same ionospheric electrostatic potential ``\\Phi`` and convection field.

Composite field-aligned currents are sampled at each `(theta[i], phi[j])` footpoint on radius
`r_fac`: sample points inside `Bit.is_kinetic_active` cells use PIC's `center_B`, while all
exterior points use Fluid's `state_new`.
"""
mutable struct CoupledIonosphereManager{FT <: AbstractFloat, FM <: AbstractIonosphereFieldModel}
    solver::IonosphereSolver{FT}
    field_model::FM
    fluid_coupler::FluidIonosphereCoupler{FT, FM}
    pic_coupler::PICIonosphereCoupler{FT, FM}
    r_fac::Float64
    cadence_steps::Int
    cadence_dt::Float64
    last_solve_step::Int
    last_solve_time::Float64
    fluid_fac_scale::Float64
    pic_fac_scale::Float64
    active::Bool
    jr_buf::Matrix{FT}
    flat_buf::Vector{Float64}
    found_mask::BitVector
    sample_pts::Vector{NTuple{3, Float64}}
    br_over_b::Vector{Float64}
    b_iono_mag::Vector{Float64}
    pt_valid::BitVector
end

function CoupledIonosphereManager(
        solver::IonosphereSolver{FT};
        r_fac::Real = 1.5 * Float64(solver.frame.r_iono),
        field_model::FM = DipoleFieldModel(solver.frame),
        cadence_steps::Int = 1,
        cadence_dt::Real = 0.0,
        fluid_fac_scale::Real = 1.0,
        pic_fac_scale::Real = 1.0,
        fluid_u_scale::Real = 1.0,
        pic_e_scale::Real = 1.0,
        u_max::Real = solver.config.u_max,
        active::Bool = true,
    ) where {FT <: AbstractFloat, FM <: AbstractIonosphereFieldModel}
    # Individual couplers share the identical `solver` object; their auto-solve cadence is disabled
    # so `update_coupled_ionosphere!` acts as the single authoritative ionosphere solve while both
    # solvers keep `.active = true` to apply the shared potential on body boundaries.
    managed_cadence = typemax(Int) ÷ 2
    fluid_coupler = FluidIonosphereCoupler(
        solver;
        r_fac = r_fac, field_model = field_model,
        cadence_steps = managed_cadence, cadence_dt = Inf,
        fac_scale = fluid_fac_scale, u_scale = fluid_u_scale, u_max = u_max,
        active = active,
    )
    fluid_coupler.last_solve_step = 0
    fluid_coupler.last_solve_time = 0.0

    pic_coupler = PICIonosphereCoupler(
        solver;
        r_fac = r_fac, field_model = field_model,
        cadence_steps = managed_cadence, cadence_dt = Inf,
        fac_scale = pic_fac_scale, e_scale = pic_e_scale,
        active = active,
    )
    pic_coupler.last_solve_step = 0
    pic_coupler.last_solve_time = 0.0

    nt = solver.n_theta
    np = solver.n_phi
    npts = nt * np
    return CoupledIonosphereManager{FT, FM}(
        solver,
        field_model,
        fluid_coupler,
        pic_coupler,
        Float64(r_fac),
        max(1, cadence_steps),
        Float64(cadence_dt),
        -1,
        -Inf,
        Float64(fluid_fac_scale),
        Float64(pic_fac_scale),
        active,
        zeros(FT, nt, np),
        zeros(Float64, 2 * npts),
        falses(npts),
        copy(fluid_coupler.sample_pts),
        copy(fluid_coupler.br_over_b),
        copy(fluid_coupler.b_iono_mag),
        copy(fluid_coupler.pt_valid),
    )
end

"""
    attach_coupled_ionosphere!(coupled, mgr::CoupledIonosphereManager)

Attach `mgr`'s shared-solver `fluid_coupler` and `pic_coupler` onto `coupled.fluid` and
`coupled.pic` (holding the identical `IonosphereSolver`). Requires `coupled.pic.field_bc.body_mode`
(or `coupled.pic.grid.config.body_field_bc`) to be `BODY_IONOSPHERE` for PIC inner-boundary
application.
"""
function attach_coupled_ionosphere!(coupled, mgr::CoupledIonosphereManager)
    fluid = primary_solver(coupled)
    pic = secondary_solver(coupled)
    fluid.ionosphere = mgr.fluid_coupler
    pic.ionosphere = mgr.pic_coupler
    return coupled
end

"""
    extract_coupled_fac!(mgr::CoupledIonosphereManager, coupled) -> Matrix

Extract composite field-aligned current `Jr` onto `mgr.jr_buf` from a coupled Fluid+PIC
simulation: sample footpoints inside `Bit.is_kinetic_active` cells use PIC's `center_B` (with
PIC intrinsic `B0`), while exterior points use Fluid's `state_new` (with Fluid `eval_b0`).
"""
function extract_coupled_fac!(
        mgr::CoupledIonosphereManager{FT}, coupled,
    ) where {FT}
    fluid = primary_solver(coupled)
    if _is_gpu_grid(fluid.grid)
        return _gpu_extract_coupled_fac!(mgr, coupled)
    end
    pic = secondary_solver(coupled)
    fgrid = fluid.grid
    phys = fluid.phys
    has_b_fl = has_b0(phys)

    typeof(phys) <: LingXiaoFluid.AbstractPhysics || throw(ArgumentError("Invalid fluid physics"))
    eqT = typeof(phys).parameters[1]
    ibx, iby, ibz = iBx(eqT), iBy(eqT), iBz(eqT)

    nt = mgr.solver.n_theta
    np = mgr.solver.n_phi
    npts = nt * np
    fill!(mgr.jr_buf, zero(FT))
    fill!(mgr.found_mask, false)

    active = fgrid.active_dirs
    nlev = n_levels(fgrid)
    flat = mgr.flat_buf

    for lev in (nlev - 1):-1:0
        fill!(flat, 0.0)
        plo = AMReX.prob_lo(fgrid, lev)
        phi_hi = AMReX.prob_hi(fgrid, lev)
        dx = AMReX.cell_size(fgrid, lev)
        inv_dx = (
            active[1] ? 1.0 / dx[1] : 0.0,
            active[2] ? 1.0 / dx[2] : 0.0,
            active[3] ? 1.0 / dx[3] : 0.0,
        )
        nx_dom = round(Int, (phi_hi[1] - plo[1]) / dx[1])
        ny_dom = round(Int, (phi_hi[2] - plo[2]) / dx[2])
        nz_dom = round(Int, (phi_hi[3] - plo[3]) / dx[3])

        u_mf = fluid.state_new[lev + 1]
        cs_mf = fgrid.cell_status[lev + 1]
        p_bmf = pic.center_B[lev + 1]
        geom = AMReX.geometry(fgrid, lev)
        AMReX.fill_boundary!(u_mf, geom)
        AMReX.fill_boundary!(p_bmf, geom)

        AMReX.each_fab(u_mf) do mfi, vbx, u_arr
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            pb_arr = AMReX.array4(p_bmf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for idx in 1:npts
                mgr.found_mask[idx] && continue
                mgr.pt_valid[idx] || continue
                x, y, z = mgr.sample_pts[idx]

                rx_rel = active[1] ? (x - plo[1]) * inv_dx[1] : 0.0
                ry_rel = active[2] ? (y - plo[2]) * inv_dx[2] : 0.0
                rz_rel = active[3] ? (z - plo[3]) * inv_dx[3] : 0.0

                ic = active[1] ? (x == phi_hi[1] ? min(floor(Int, rx_rel), nx_dom - 1) : floor(Int, rx_rel)) : 0
                jc = active[2] ? (y == phi_hi[2] ? min(floor(Int, ry_rel), ny_dom - 1) : floor(Int, ry_rel)) : 0
                kc = active[3] ? (z == phi_hi[3] ? min(floor(Int, rz_rel), nz_dom - 1) : floor(Int, rz_rel)) : 0

                if (ic in rx) && (jc in ry) && (kc in rz)
                    fi = active[1] ? (rx_rel - 0.5) : 0.0
                    fj = active[2] ? (ry_rel - 0.5) : 0.0
                    fk = active[3] ? (rz_rel - 0.5) : 0.0
                    i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
                    wx = fi - i0; wy = fj - j0; wz = fk - k0
                    i1 = active[1] ? (i0 + 1) : i0
                    j1 = active[2] ? (j0 + 1) : j0
                    k1 = active[3] ? (k0 + 1) : k0

                    use_pic = Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
                    if use_pic
                        bx1 = LingXiaoPIC._pic_trilin(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1)
                        by1 = LingXiaoPIC._pic_trilin(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 2)
                        bz1 = LingXiaoPIC._pic_trilin(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 3)
                        b0_s = pic.b0 !== nothing ? eval_pic_b0(pic.b0.field, x, y, z) : eval_B0(mgr.field_model, (x, y, z))
                        bx = bx1 + Float64(b0_s[1])
                        by = by1 + Float64(b0_s[2])
                        bz = bz1 + Float64(b0_s[3])
                        bmag2 = bx * bx + by * by + bz * bz
                        if bmag2 > 1.0e-30
                            bmag = sqrt(bmag2)
                            jx, jy, jz = LingXiaoPIC._pic_trilin_curl(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, inv_dx, active)
                            jpar = (jx * bx + jy * by + jz * bz) / bmag
                            flat[idx] = mgr.pic_fac_scale * jpar * (mgr.b_iono_mag[idx] / bmag) * mgr.br_over_b[idx]
                        else
                            flat[idx] = 0.0
                        end
                    else
                        bx1 = LingXiaoFluid._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx)
                        by1 = LingXiaoFluid._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, iby)
                        bz1 = LingXiaoFluid._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibz)
                        b0_s = has_b_fl ? eval_b0(phys, x, y, z) : eval_B0(mgr.field_model, (x, y, z))
                        bx = bx1 + Float64(b0_s[1])
                        by = by1 + Float64(b0_s[2])
                        bz = bz1 + Float64(b0_s[3])
                        bmag2 = bx * bx + by * by + bz * bz
                        if bmag2 > 1.0e-30
                            bmag = sqrt(bmag2)
                            jx, jy, jz = LingXiaoFluid._trilin_curl_b1(
                                u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz,
                                ibx, iby, ibz, inv_dx, active,
                            )
                            jpar = (jx * bx + jy * by + jz * bz) / bmag
                            flat[idx] = mgr.fluid_fac_scale * jpar * (mgr.b_iono_mag[idx] / bmag) * mgr.br_over_b[idx]
                        else
                            flat[idx] = 0.0
                        end
                    end
                    flat[npts + idx] = 1.0
                end
            end
        end

        AMReX.parallel_reduce_sum_real_vec!(flat)

        all_done = true
        @inbounds for idx in 1:npts
            if !mgr.found_mask[idx]
                cnt = flat[npts + idx]
                if cnt > 0.0
                    i = mod1(idx, nt)
                    j = fld1(idx, nt)
                    mgr.jr_buf[i, j] = FT(flat[idx] / cnt)
                    mgr.found_mask[idx] = true
                elseif mgr.pt_valid[idx]
                    all_done = false
                end
            end
        end
        all_done && break
    end

    copyto!(mgr.fluid_coupler.jr_buf, mgr.jr_buf)
    copyto!(mgr.pic_coupler.jr_buf, mgr.jr_buf)
    return mgr.jr_buf
end

"""
    update_coupled_ionosphere!(mgr::CoupledIonosphereManager, coupled; force = false) -> Bool

Extract composite Fluid+PIC FACs and solve the single shared `mgr.solver` when due according
to `cadence_steps` / `cadence_dt` (or `force = true`). Both Fluid and PIC inner boundaries
automatically read the updated potential `mgr.solver.phi_pot`.
"""
function update_coupled_ionosphere!(
        mgr::CoupledIonosphereManager, coupled; force::Bool = false,
    )::Bool
    mgr.active || return false
    due_step = mgr.last_solve_step < 0 || (coupled.step - mgr.last_solve_step) >= mgr.cadence_steps
    due_dt = mgr.cadence_dt <= 0.0 || (coupled.time - mgr.last_solve_time) >= mgr.cadence_dt - 1.0e-15
    (force || (due_step && due_dt)) || return false

    extract_coupled_fac!(mgr, coupled)
    ok = solve_ionosphere!(mgr.solver, mgr.jr_buf)
    mgr.last_solve_step = coupled.step
    mgr.last_solve_time = coupled.time
    return ok
end

"""
    configure_coupled_exosphere!(coupled, fluid_src::FluidExosphereSource, pic_reactions::ReactionSet)

Validate and configure mutually exclusive cell ownership for Exosphere charge-neutral
interactions across a coupled Fluid+PIC simulation: sets `fluid_src.skip_kinetic_active = true`
and asserts `pic_reactions.active_only == true` so active kinetic cells are updated exclusively
by PIC while exterior fluid cells are updated exclusively by Fluid, preventing double-counting
of source terms and two-way neutral feedback.
"""
function configure_coupled_exosphere!(
        coupled, fluid_src::FluidExosphereSource, pic_reactions::ReactionSet,
    )
    pic_reactions.active_only || throw(
        ArgumentError(
            "configure_coupled_exosphere!: pic_reactions must be constructed with active_only = true to prevent double-counting active cells",
        ),
    )
    fluid_src.skip_kinetic_active = true
    _ = coupled
    return (fluid_src, pic_reactions)
end

"""
    step_coupled_exosphere!(coupled, fluid_src::FluidExosphereSource,
                            pic_reactions::ReactionSet, dt_fluid::Real;
                            reset_neutral_sources::Bool = false)

Execute one non-double-counted operator-split Exosphere interaction step over Fluid interval
`dt_fluid`: optionally resets any shared `Exosphere.NeutralSourceBuffer`, applies
`apply_exosphere_sources!` on non-kinetic Fluid cells, and applies `apply_reactions!` on
`Bit.is_kinetic_active` PIC cells (with time bridged by `coupled.unit_bridge.s_t`).
"""
function step_coupled_exosphere!(
        coupled, fluid_src::FluidExosphereSource, pic_reactions::ReactionSet, dt_fluid::Real;
        reset_neutral_sources::Bool = false,
    )
    configure_coupled_exosphere!(coupled, fluid_src, pic_reactions)
    if reset_neutral_sources &&
            Exosphere.coupling_mode(fluid_src.model) === Exosphere.TwoWayCoupling() &&
            hasproperty(fluid_src.model, :sources) && fluid_src.model.sources !== nothing
        Exosphere.reset_sources!(fluid_src.model.sources)
    end
    dt_f = Float64(dt_fluid)
    dt_p = dt_f * coupled.unit_bridge.s_t
    apply_exosphere_sources!(primary_solver(coupled), fluid_src, dt_f)
    apply_reactions!(secondary_solver(coupled), pic_reactions, dt_p)
    return nothing
end
