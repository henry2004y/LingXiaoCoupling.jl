"""
    LingXiaoCoupling

Shared-`AMReX.AmrCore` MHD-AEPIC coupling layer uniting `LingXiaoFluid` and `LingXiaoPIC`.
"""
module LingXiaoCoupling

using AMReX: AMReX
using LingXiaoAMReX: cell_center, n_levels
using LingXiaoBase: AbstractGeoShape, AbstractPlasmaSimulation, Bit, contains_point
import LingXiaoBase: grid, simulation_step, simulation_time, step!, units
using LingXiaoFluid: AbstractSingleFluidMhd, FluidSolver, HlldFlux, Mc3Limiter, McLimiter, MhdEq,
    MhdPhysics, MinmodLimiter, NormalizedUnits, RusanovFlux, advance!, average_down!,
    fill_ghost_cells!, regrid!
import LingXiaoFluid: extract_pic_coupling_state!, inject_pic_feedback!, mark_pic_region!
using LingXiaoPIC: FieldBCConfig, GridConfig, HybridSimulation, HybridSolverConfig, PICGrid,
    ParticleBCConfig, SpeciesConfig, allocate_cell_mf, allocate_node_mf,
    apply_center_B_bc!, apply_node_B_bc!, apply_pe_zero_gradient_bc!, assemble_ohm_E!,
    average_center_to_node!, average_node_to_center!, compute_ambipolar_E!, iPxx_,
    iPyy_, iPzz_, iRho_, iUx_, iUy_, iUz_, init_particles_maxwellian!,
    nHybridMomentsComps, nMoments, polytropic_closure, rebuild_status_masks!,
    step_hybrid!, sum_all_species_moments!
using LingXiaoPhysics: BoxShape, SphereShape
using PrecompileTools: @compile_workload, @setup_workload
using TimerOutputs: TimerOutput, @timeit
import TimerOutputs: get_timer, print_timer, reset_timer!

"""
    CoupledMhdPicSimulation{Eq<:AbstractSingleFluidMhd, FS<:FluidSolver{Eq}} <: AbstractPlasmaSimulation

Shared-`AMReX.AmrCore` coupled MHD + Hybrid-PIC simulation holding a [`FluidSolver`](@ref)
and a [`HybridSimulation`](@ref) on the identical underlying C++ `AMReX.AmrCore` mesh hierarchy.
"""
mutable struct CoupledMhdPicSimulation{
        Eq <: AbstractSingleFluidMhd,
        FS <: FluidSolver{Eq},
    } <: AbstractPlasmaSimulation
    fluid::FS
    pic::HybridSimulation
    pic_shapes::Vector{AbstractGeoShape}
    buffer_width::Float64
    coupling_B::Vector{AMReX.JlMultiFabAllocated}
    coupling_moments::Vector{AMReX.JlMultiFabAllocated}
    feedback_alpha::Float64
    time::Float64
    step::Int
    timer::TimerOutput
end

"""
    CoupledMhdPicSimulation(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig};
        pic_shapes = AbstractGeoShape[],
        buffer_width::Real = 0.0,
        feedback_alpha::Real = 1.0,
        pic_solver_cfg::HybridSolverConfig = HybridSolverConfig(),
        field_bc::FieldBCConfig = FieldBCConfig(),
        part_bc::ParticleBCConfig = ParticleBCConfig(),
        init_particles::Bool = true,
    ) -> CoupledMhdPicSimulation

Wrap an initialized `LingXiaoFluid.FluidSolver` with a `LingXiaoPIC.HybridSimulation`
sharing `fluid.grid.amr`. Initializes coupling buffers, marks `Bit.iPicActive_` /
`Bit.iPicBuffer_` regions across both grids, optionally initializes kinetic particles
from `species_cfgs`, and synchronizes initial MHD fields onto the PIC mesh.
"""
function CoupledMhdPicSimulation(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig};
        pic_shapes::AbstractVector{<:AbstractGeoShape} = AbstractGeoShape[],
        buffer_width::Real = 0.0,
        feedback_alpha::Real = 1.0,
        pic_solver_cfg::HybridSolverConfig = HybridSolverConfig(),
        field_bc::FieldBCConfig = FieldBCConfig(),
        part_bc::ParticleBCConfig = ParticleBCConfig(),
        init_particles::Bool = true,
    ) where {Eq <: AbstractSingleFluidMhd}
    fcfg = fluid.grid.config
    pic_gcfg = GridConfig(
        n_cells = fcfg.n_cells,
        prob_lo = fcfg.prob_lo,
        prob_hi = fcfg.prob_hi,
        is_periodic = fcfg.is_periodic,
        max_level = fcfg.max_level,
        ref_ratio = fcfg.ref_ratio,
        max_grid_size = fcfg.max_grid_size,
        n_ghost = fcfg.n_ghost,
        use_body = fcfg.use_body,
        body_center = fcfg.body_center,
        body_radius = fcfg.body_radius,
    )
    pic_grid = PICGrid(
        fluid.grid.amr,
        pic_gcfg;
        refine_shapes = copy(fluid.grid.refine_shapes),
    )
    pic = HybridSimulation(
        pic_grid,
        species_cfgs;
        solver_cfg = pic_solver_cfg,
        field_bc = field_bc,
        part_bc = part_bc,
    )
    if init_particles
        for sp in pic.species
            init_particles_maxwellian!(sp, pic_grid)
        end
    end

    nlev = n_levels(fluid.grid)
    coupling_B = [allocate_cell_mf(pic_grid, lev, 3) for lev in 0:(nlev - 1)]
    coupling_moments = [allocate_cell_mf(pic_grid, lev, 5) for lev in 0:(nlev - 1)]

    shapes_vec = AbstractGeoShape[s for s in pic_shapes]
    coupled = CoupledMhdPicSimulation{Eq, typeof(fluid)}(
        fluid,
        pic,
        shapes_vec,
        Float64(buffer_width),
        coupling_B,
        coupling_moments,
        Float64(feedback_alpha),
        fluid.time,
        fluid.step,
        TimerOutput("LingXiaoCoupling"),
    )

    mark_pic_region!(coupled)
    sync_fluid_to_pic!(coupled; overwrite_all = true)
    return coupled
end

@inline simulation_time(sim::CoupledMhdPicSimulation) = sim.time
@inline simulation_step(sim::CoupledMhdPicSimulation) = sim.step
@inline grid(sim::CoupledMhdPicSimulation) = sim.fluid.grid
@inline units(sim::CoupledMhdPicSimulation) = sim.fluid.units

@inline get_timer(sim::CoupledMhdPicSimulation)::TimerOutput = sim.timer
@inline reset_timer!(sim::CoupledMhdPicSimulation) = (reset_timer!(sim.timer); sim)
@inline print_timer(sim::CoupledMhdPicSimulation; kwargs...) =
    print_timer(sim.timer; kwargs...)
@inline print_timer(io::IO, sim::CoupledMhdPicSimulation; kwargs...) =
    print_timer(io, sim.timer; kwargs...)

@inline function _in_expanded_buffer(
        sh::BoxShape, xc::Float64, yc::Float64, zc::Float64, ndim::Int, buf::Float64,
    )::Bool
    lo = sh.lo
    hi = sh.hi
    in_x = (xc >= lo[1] - buf) && (xc <= hi[1] + buf)
    in_y = ndim < 2 || ((yc >= lo[2] - buf) && (yc <= hi[2] + buf))
    in_z = ndim < 3 || ((zc >= lo[3] - buf) && (zc <= hi[3] + buf))
    return in_x && in_y && in_z
end

@inline function _in_expanded_buffer(
        sh::SphereShape, xc::Float64, yc::Float64, zc::Float64, ndim::Int, buf::Float64,
    )::Bool
    c = sh.center
    dx = xc - c[1]
    dy = ndim >= 2 ? (yc - c[2]) : 0.0
    dz = ndim >= 3 ? (zc - c[3]) : 0.0
    r_exp = sh.radius + buf
    return (dx * dx + dy * dy + dz * dz) <= r_exp * r_exp
end

@inline function _in_expanded_buffer(
        sh::AbstractGeoShape, xc::Float64, yc::Float64, zc::Float64, ndim::Int, ::Float64,
    )::Bool
    return contains_point(sh, xc, yc, zc, ndim)
end

function _mark_status_mf!(
        cs::AMReX.JliMultiFab, geom::AMReX.JlGeometry,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, ndim::Int,
        shapes::Vector{AbstractGeoShape}, buf::Float64,
    )
    AMReX.each_fab(cs) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            s = Bit.remove_pic_buffer(Bit.remove_pic_active(arr[i, j, k, 1]))
            xc, yc, zc = cell_center(plo, dx, i, j, k)
            in_pic = false
            for sh in shapes
                if contains_point(sh, xc, yc, zc, ndim)
                    in_pic = true
                    break
                end
            end
            if in_pic
                s = Bit.set_pic_active(s)
            elseif buf > 0.0
                for sh in shapes
                    if _in_expanded_buffer(sh, xc, yc, zc, ndim, buf)
                        s = Bit.set_pic_buffer(s)
                        break
                    end
                end
            end
            arr[i, j, k, 1] = s
        end
    end
    AMReX.fill_boundary!(cs, geom)
    return nothing
end

"""
    mark_pic_region!(coupled::CoupledMhdPicSimulation) -> CoupledMhdPicSimulation

Synchronize `Bit.iPicActive_` and `Bit.iPicBuffer_` cell status bits across all AMR
levels of both `coupled.fluid.grid.cell_status` and `coupled.pic.grid.cell_status`.
Supports arbitrary `AbstractGeoShape` active regions and `BoxShape`/`SphereShape`
expanded buffer shells of width `coupled.buffer_width`.
"""
function mark_pic_region!(coupled::CoupledMhdPicSimulation)
    fgrid = coupled.fluid.grid
    pgrid = coupled.pic.grid
    ndim = fgrid.ndim
    shapes = coupled.pic_shapes
    buf = coupled.buffer_width
    for lev in 0:(n_levels(fgrid) - 1)
        geom = AMReX.geometry(fgrid, lev)
        plo = AMReX.prob_lo(fgrid, lev)
        dx = AMReX.cell_size(fgrid, lev)
        _mark_status_mf!(fgrid.cell_status[lev + 1], geom, plo, dx, ndim, shapes, buf)
        _mark_status_mf!(pgrid.cell_status[lev + 1], geom, plo, dx, ndim, shapes, buf)
    end
    return coupled
end

"""
    extract_pic_coupling_state!(coupled::CoupledMhdPicSimulation, lev::Int)

Extract MHD magnetic field `(Bx, By, Bz)` and bulk moments `(Rho, ux, uy, uz, P)` on level
`lev` from `coupled.fluid` into `coupled.coupling_B[lev + 1]` and `coupled.coupling_moments[lev + 1]`.
"""
function extract_pic_coupling_state!(coupled::CoupledMhdPicSimulation, lev::Int)
    extract_pic_coupling_state!(
        coupled.coupling_B[lev + 1],
        coupled.coupling_moments[lev + 1],
        coupled.fluid,
        lev,
    )
    return nothing
end

"""
    inject_pic_feedback!(coupled::CoupledMhdPicSimulation, lev::Int; alpha=coupled.feedback_alpha)

Relax or overwrite `Bit.is_pic_active` MHD cells on level `lev` of `coupled.fluid` toward
`coupled.coupling_B[lev + 1]` and `coupled.coupling_moments[lev + 1]` with relaxation factor `alpha`.
"""
function inject_pic_feedback!(
        coupled::CoupledMhdPicSimulation, lev::Int;
        alpha::Real = coupled.feedback_alpha,
    )
    inject_pic_feedback!(
        coupled.fluid,
        coupled.coupling_B[lev + 1],
        coupled.coupling_moments[lev + 1],
        lev;
        alpha = Float64(alpha),
    )
    return nothing
end

function _init_pic_electron_pressure!(pic::HybridSimulation)
    grid = pic.grid
    cfg = pic.solver_cfg
    p0 = cfg.electron_density0 * cfg.electron_temperature
    inv_rho0 = cfg.electron_density0 > 0.0 ? (1.0 / cfg.electron_density0) : 0.0
    for lev in 0:(n_levels(grid) - 1)
        AMReX.copy!(
            pic.node_rho_temp[lev + 1],
            pic.node_plasma[end][lev + 1],
            0, 0, 1,
            Int(AMReX.n_grow(pic.node_rho_temp[lev + 1])),
        )
        average_node_to_center!(
            pic.node_rho_temp[lev + 1],
            pic.center_Pe_state[lev + 1];
            is_fake_2d = grid.is_fake_2d,
        )
        AMReX.each_fab(pic.center_Pe_state[lev + 1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = polytropic_closure(
                    arr[i, j, k, 1], p0, inv_rho0,
                    cfg.electron_gamma, cfg.electron_temperature,
                )
            end
        end
        apply_pe_zero_gradient_bc!(grid, lev, pic.center_Pe_state[lev + 1])
    end
    return nothing
end

"""
    sync_fluid_to_pic!(coupled::CoupledMhdPicSimulation; overwrite_all::Bool=false)

Push MHD state `(B, Rho, u, P)` into the Hybrid-PIC solver across all AMR levels:
- When `overwrite_all == true`, overwrites `pic.center_B` everywhere (used at initialization and after regridding).
- When `overwrite_all == false`, updates `pic.center_B` outside `Bit.is_pic_active` regions so active kinetic regions preserve self-consistent kinetic magnetic fields while buffer/fluid boundaries track the MHD solution.
Re-deposits kinetic moments, updates ambipolar pressure gradient, and re-assembles `pic.node_E`.
"""
function sync_fluid_to_pic!(
        coupled::CoupledMhdPicSimulation;
        overwrite_all::Bool = false,
    )
    @timeit coupled.timer "sync_fluid_to_pic!" begin
        fluid = coupled.fluid
        pic = coupled.pic
        pgrid = pic.grid
        nlev = n_levels(fluid.grid)

        fill_ghost_cells!(fluid, fluid.time)

        for lev in 0:(nlev - 1)
            extract_pic_coupling_state!(coupled, lev)
            cB = pic.center_B[lev + 1]
            srcB = coupled.coupling_B[lev + 1]
            cs = pgrid.cell_status[lev + 1]

            mfi = AMReX.JlMFIter(cB, false)
            try
                while AMReX.is_valid(mfi)
                    vbx = AMReX.valid_box(mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    dst = AMReX.array4(cB, mfi)
                    src = AMReX.array4(srcB, mfi)
                    cs_arr = AMReX.iarray4(cs, mfi)
                    @inbounds for k in rz, j in ry, i in rx
                        if overwrite_all || !Bit.is_pic_active(cs_arr[i, j, k, 1])
                            dst[i, j, k, 1] = src[i, j, k, 1]
                            dst[i, j, k, 2] = src[i, j, k, 2]
                            dst[i, j, k, 3] = src[i, j, k, 3]
                        end
                    end
                    AMReX.next!(mfi)
                end
            finally
                AMReX.close!(mfi)
            end

            apply_center_B_bc!(pgrid, lev, cB, pic.field_bc)
            average_center_to_node!(cB, pic.node_B[lev + 1]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(pgrid, lev, pic.node_B[lev + 1], pic.field_bc; b0 = pic.b0)
        end

        sum_all_species_moments!(pic)
        if overwrite_all || coupled.step == 0
            for lev in 0:(nlev - 1)
                geom = AMReX.geometry(pgrid, lev)
                dst_prev = pic.node_plasma_prev[end][lev + 1]
                AMReX.copy!(
                    dst_prev,
                    pic.node_plasma[end][lev + 1],
                    0, 0, nHybridMomentsComps,
                    Int(AMReX.n_grow(dst_prev)),
                )
                AMReX.fill_boundary!(dst_prev, geom)
            end
        end

        if overwrite_all && pic.solver_cfg.use_electron_pressure_eq
            _init_pic_electron_pressure!(pic)
        end

        compute_ambipolar_E!(pic)
        for lev in 0:(nlev - 1)
            assemble_ohm_E!(pic, pic.center_B[lev + 1], pic.node_E[lev + 1], lev, 0.0, true)
        end
    end
    return coupled
end

"""
    sync_pic_to_fluid!(coupled::CoupledMhdPicSimulation; alpha=coupled.feedback_alpha)

Deposit kinetic ion moments from `coupled.pic.node_plasma[end]` onto cell centers inside
`Bit.is_pic_active` cells, pair them with `coupled.pic.center_B`, and inject them back
into `coupled.fluid` with relaxation parameter `alpha` (`0 <= alpha <= 1`).
Synchronizes AMR coarse levels and ghost cells on `coupled.fluid` afterwards.
"""
function sync_pic_to_fluid!(
        coupled::CoupledMhdPicSimulation;
        alpha::Real = coupled.feedback_alpha,
    )
    @timeit coupled.timer "sync_pic_to_fluid!" begin
        fluid = coupled.fluid
        pic = coupled.pic
        pgrid = pic.grid
        nlev = n_levels(fluid.grid)
        k_hi = pgrid.is_fake_2d ? 0 : 1
        avg_w = pgrid.is_fake_2d ? 0.25 : 0.125
        alpha_f = Float64(alpha)
        use_pe = pic.solver_cfg.use_electron_pressure_eq

        for lev in 0:(nlev - 1)
            # Populate fallback baseline from fluid outside/inside sparse regions
            extract_pic_coupling_state!(coupled, lev)

            cB = pic.center_B[lev + 1]
            nMom = pic.node_plasma[end][lev + 1]
            cPe = pic.center_Pe_state[lev + 1]
            cs = pgrid.cell_status[lev + 1]
            dstB = coupled.coupling_B[lev + 1]
            dstM = coupled.coupling_moments[lev + 1]

            mfi = AMReX.JlMFIter(dstM, false)
            try
                while AMReX.is_valid(mfi)
                    vbx = AMReX.valid_box(mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    cs_arr = AMReX.iarray4(cs, mfi)
                    pic_b = AMReX.array4(cB, mfi)
                    pic_m = AMReX.array4(nMom, mfi)
                    pe_arr = AMReX.array4(cPe, mfi)
                    out_b = AMReX.array4(dstB, mfi)
                    out_m = AMReX.array4(dstM, mfi)

                    @inbounds for k in rz, j in ry, i in rx
                        Bit.is_pic_active(cs_arr[i, j, k, 1]) || continue

                        rho = 0.0
                        mx = 0.0
                        my = 0.0
                        mz = 0.0
                        p_iso = 0.0
                        for dk in 0:k_hi, dj in 0:1, di in 0:1
                            ii = i + di
                            jj = j + dj
                            kk = k + dk
                            rho += pic_m[ii, jj, kk, iRho_]
                            mx += pic_m[ii, jj, kk, iUx_]
                            my += pic_m[ii, jj, kk, iUy_]
                            mz += pic_m[ii, jj, kk, iUz_]
                            p_iso += (pic_m[ii, jj, kk, iPxx_] + pic_m[ii, jj, kk, iPyy_] + pic_m[ii, jj, kk, iPzz_]) / 3.0
                        end
                        rho *= avg_w

                        if rho > 1.0e-12
                            inv_r = 1.0 / rho
                            pe_cell = use_pe ? pe_arr[i, j, k, 1] : rho * pic.solver_cfg.electron_temperature
                            out_m[i, j, k, 1] = rho
                            out_m[i, j, k, 2] = (mx * avg_w) * inv_r
                            out_m[i, j, k, 3] = (my * avg_w) * inv_r
                            out_m[i, j, k, 4] = (mz * avg_w) * inv_r
                            out_m[i, j, k, 5] = max(1.0e-12, p_iso * avg_w + pe_cell)
                            out_b[i, j, k, 1] = pic_b[i, j, k, 1]
                            out_b[i, j, k, 2] = pic_b[i, j, k, 2]
                            out_b[i, j, k, 3] = pic_b[i, j, k, 3]
                        end
                    end
                    AMReX.next!(mfi)
                end
            finally
                AMReX.close!(mfi)
            end

            inject_pic_feedback!(coupled, lev; alpha = alpha_f)
        end

        average_down!(fluid)
        fill_ghost_cells!(fluid, fluid.time)
    end
    return coupled
end

function _reallocate_pic_multifabs!(pic::HybridSimulation)
    grid = pic.grid
    nlev = n_levels(grid)
    nspec = length(pic.species)
    cfg = pic.solver_cfg

    pic.center_B = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.node_B = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.node_E = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.node_J = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.node_E_ambi = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.center_Pe = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    pic.center_Pe_state = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    pic.node_rho_temp = [allocate_node_mf(grid, l, 1) for l in 0:(nlev - 1)]

    pic.center_B_stage = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.center_B_start = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.center_B_star = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.node_E_stage = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.node_B_stage = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.k_stages = [ntuple(_ -> allocate_cell_mf(grid, l, 3), 4) for l in 0:(nlev - 1)]
    pic.center_lap_B = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.node_hyper_E = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.smooth_scratch = [allocate_node_mf(grid, l, nMoments) for l in 0:(nlev - 1)]
    pic.center_hyp_phi = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    pic.center_div_B = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    pic.node_eta_map = [allocate_node_mf(grid, l, 1; init_val = cfg.eta_resistivity) for l in 0:(nlev - 1)]
    pic.node_eta_hyper_map = [allocate_node_mf(grid, l, 1; init_val = cfg.eta_hyper) for l in 0:(nlev - 1)]
    pic.node_ue = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    pic.center_Pe_Te = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    pic.center_Pe_rho = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]

    if !isempty(cfg.regional_dissipation)
        for lev in 0:(nlev - 1)
            plo = AMReX.prob_lo_tuple(AMReX.geometry(grid, lev))
            dx = AMReX.cell_sizes(AMReX.geometry(grid, lev))
            AMReX.each_fab(pic.node_eta_map[lev + 1]) do mfi, _, arr_eta
                arr_etah = AMReX.array4(pic.node_eta_hyper_map[lev + 1], mfi)
                frx, fry, frz = axes(arr_eta)[1:3]
                @inbounds for k in frz, j in fry, i in frx
                    xn = plo[1] + i * dx[1]
                    yn = plo[2] + j * dx[2]
                    zn = grid.is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
                    for rd in cfg.regional_dissipation
                        if contains_point(rd.shape, xn, yn, zn)
                            arr_eta[i, j, k, 1] += rd.eta
                            arr_etah[i, j, k, 1] += rd.eta_hyper
                        end
                    end
                end
            end
        end
    end

    pic.node_plasma = [
        [allocate_node_mf(grid, l, nMoments) for l in 0:(nlev - 1)]
            for _ in 1:(nspec + 1)
    ]
    pic.node_plasma_prev = [
        [allocate_node_mf(grid, l, nHybridMomentsComps) for l in 0:(nlev - 1)]
            for _ in 1:(nspec + 1)
    ]
    return nothing
end

"""
    regrid_coupled!(coupled::CoupledMhdPicSimulation, time::Real=coupled.time)

Regrid the shared `AMReX.AmrCore` hierarchy consistently for both MHD and Hybrid-PIC:
1. Calls `LingXiaoFluid.regrid!(coupled.fluid, Float64(time))`.
2. Rebuilds `coupled.pic.grid` cell and node status masks.
3. Reallocates per-level `MultiFab`s on `coupled.pic`, `coupling_B`, and `coupling_moments`.
4. Re-marks `Bit.iPicActive_` / `Bit.iPicBuffer_` regions across both grids.
5. Calls `AMReX.redistribute!(sp.pc)` for every kinetic species to migrate particles onto the updated grid layout.
6. Resynchronizes electromagnetic fields and moments from `coupled.fluid` to `coupled.pic`.
"""
function regrid_coupled!(coupled::CoupledMhdPicSimulation, time::Real = coupled.time)
    @timeit coupled.timer "regrid_coupled!" begin
        t = Float64(time)
        regrid!(coupled.fluid, t)
        rebuild_status_masks!(coupled.pic.grid)
        _reallocate_pic_multifabs!(coupled.pic)

        nlev = n_levels(coupled.fluid.grid)
        coupled.coupling_B = [allocate_cell_mf(coupled.pic.grid, lev, 3) for lev in 0:(nlev - 1)]
        coupled.coupling_moments = [allocate_cell_mf(coupled.pic.grid, lev, 5) for lev in 0:(nlev - 1)]

        mark_pic_region!(coupled)

        for sp in coupled.pic.species
            empty!(sp.backups)
            AMReX.redistribute!(sp.pc)
        end

        sync_fluid_to_pic!(coupled; overwrite_all = true)
    end
    return coupled
end

"""
    step!(coupled::CoupledMhdPicSimulation, dt::Real) -> Float64

Execute one coupled MHD-AEPIC time step of duration `dt`:
1. Advance `coupled.fluid` by `dt`.
2. Synchronize fluid boundary/buffer fields into `coupled.pic` (`sync_fluid_to_pic!`).
3. Advance `coupled.pic` via `step_hybrid!(coupled.pic, dt)`.
4. If `coupled.feedback_alpha > 0`, inject kinetic feedback back into `coupled.fluid` (`sync_pic_to_fluid!`).
5. Update `coupled.time` and `coupled.step`, returning `Float64(dt)`.
"""
function step!(coupled::CoupledMhdPicSimulation, dt::Real)
    dt_f = Float64(dt)
    @timeit coupled.timer "step!" begin
        advance!(coupled.fluid, dt_f)
        sync_fluid_to_pic!(coupled; overwrite_all = false)
        step_hybrid!(coupled.pic, dt_f)
        if coupled.feedback_alpha > 0.0
            sync_pic_to_fluid!(coupled; alpha = coupled.feedback_alpha)
        end
        coupled.time = coupled.fluid.time
        coupled.step += 1
    end
    return dt_f
end

export CoupledMhdPicSimulation
export mark_pic_region!, extract_pic_coupling_state!, inject_pic_feedback!
export sync_fluid_to_pic!, sync_pic_to_fluid!, regrid_coupled!
export step!, get_timer, reset_timer!, print_timer

@setup_workload begin
    @compile_workload begin
        PhysT = typeof(MhdPhysics(MhdEq))
        for LimT in (MinmodLimiter, McLimiter, Mc3Limiter), FlxT in (HlldFlux, RusanovFlux)
            FS = FluidSolver{MhdEq, LimT, FlxT, PhysT, NormalizedUnits, Nothing}
            SimT = CoupledMhdPicSimulation{MhdEq, FS}
            precompile(CoupledMhdPicSimulation, (FS, Vector{SpeciesConfig}))
            precompile(Core.kwcall, (NamedTuple{(:pic_shapes,), Tuple{Vector{AbstractGeoShape}}}, Type{CoupledMhdPicSimulation}, FS, Vector{SpeciesConfig}))
            precompile(mark_pic_region!, (SimT,))
            precompile(extract_pic_coupling_state!, (SimT, Int))
            precompile(inject_pic_feedback!, (SimT, Int))
            precompile(sync_fluid_to_pic!, (SimT,))
            precompile(sync_pic_to_fluid!, (SimT,))
            precompile(step!, (SimT, Float64))
        end
    end
end

end # module LingXiaoCoupling
