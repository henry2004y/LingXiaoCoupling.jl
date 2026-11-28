"""
    CoupledMhdPicSimulation{Eq<:AbstractSingleFluidMhd, FS<:FluidSolver{Eq}, PS, S<:Tuple} <: AbstractSharedGridCoupling

Shared-`AMReX.AmrCore` coupled MHD + Hybrid-PIC simulation holding a [`FluidSolver`](@ref)
and a [`HybridSimulation`](@ref) on the identical underlying C++ `AMReX.AmrCore` mesh hierarchy.
"""
mutable struct CoupledMhdPicSimulation{
        Eq <: AbstractSingleFluidMhd,
        FS <: FluidSolver{Eq},
        PS,
        S <: Tuple{Vararg{AbstractGeoShape}},
    } <: AbstractSharedGridCoupling
    const fluid::FS
    const pic::PS
    const region::CouplingRegion{S}
    coupling_B::Vector{AMReX.JlMultiFabAllocated}
    coupling_moments::Vector{AMReX.JlMultiFabAllocated}
    feedback_alpha::Float64
    time::Float64
    step::Int
    const timer::TimerOutput
end

Base.@constprop :aggressive @inline function Base.getproperty(
        sim::CoupledMhdPicSimulation, sym::Symbol,
    )
    if sym === :pic_shapes
        return getfield(sim, :region).shapes
    elseif sym === :buffer_width
        return getfield(sim, :region).buffer_width
    end
    return getfield(sim, sym)
end

Base.propertynames(::CoupledMhdPicSimulation) = (
    :fluid, :pic, :region, :pic_shapes, :buffer_width,
    :coupling_B, :coupling_moments, :feedback_alpha, :time, :step, :timer,
)

"""
    primary_solver(sim::CoupledMhdPicSimulation) -> FluidSolver

Return `sim.fluid`, the primary MHD solver of `sim`.
"""
@inline primary_solver(sim::CoupledMhdPicSimulation) = sim.fluid

"""
    secondary_solver(sim::CoupledMhdPicSimulation) -> HybridSimulation

Return `sim.pic`, the secondary Hybrid-PIC solver of `sim`.
"""
@inline secondary_solver(sim::CoupledMhdPicSimulation) = sim.pic

"""
    CoupledMhdPicSimulation(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig};
        pic_shapes = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        feedback_alpha::Real = 1.0,
        pic_solver_cfg::HybridSolverConfig = HybridSolverConfig(),
        field_bc::FieldBCConfig = FieldBCConfig(),
        part_bc::ParticleBCConfig = ParticleBCConfig(),
        init_particles::Bool = true,
    ) -> CoupledMhdPicSimulation

Wrap an initialized `LingXiaoFluid.FluidSolver` with a `LingXiaoPIC.HybridSimulation`
sharing `fluid.grid.amr`. Marks `Bit.iPicActive_` / `Bit.iPicBuffer_` regions across both
grids, optionally initializes kinetic particles from `species_cfgs`, and synchronizes
initial MHD fields onto the PIC mesh.
"""
function CoupledMhdPicSimulation(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig};
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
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
    verify_shared_grid(fluid.grid, pic_grid)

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

    reg = region === nothing ? CouplingRegion(pic_shapes; buffer_width = buffer_width) : region
    coupled = CoupledMhdPicSimulation{Eq, typeof(fluid), typeof(pic), typeof(reg.shapes)}(
        fluid,
        pic,
        reg,
        AMReX.JlMultiFabAllocated[],
        AMReX.JlMultiFabAllocated[],
        Float64(feedback_alpha),
        fluid.time,
        fluid.step,
        TimerOutput("LingXiaoCoupling"),
    )

    mark_pic_region!(coupled)
    sync_fluid_to_pic!(coupled; overwrite_all = true)
    return coupled
end

function _ensure_coupling_buffers!(coupled::CoupledMhdPicSimulation)
    nlev = n_levels(coupled.fluid.grid)
    if length(coupled.coupling_B) != nlev
        pgrid = coupled.pic.grid
        coupled.coupling_B = [allocate_cell_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
        coupled.coupling_moments = [allocate_cell_mf(pgrid, lev, 5) for lev in 0:(nlev - 1)]
    end
    return nothing
end

"""
    mark_pic_region!(coupled::CoupledMhdPicSimulation) -> CoupledMhdPicSimulation

Synchronize `Bit.iPicActive_` and `Bit.iPicBuffer_` cell status bits across all AMR
levels of both `coupled.fluid.grid.cell_status` and `coupled.pic.grid.cell_status`.
"""
function mark_pic_region!(coupled::CoupledMhdPicSimulation)
    mark_coupling_region!(
        coupled.fluid.grid.cell_status,
        coupled.pic.grid.cell_status,
        coupled.fluid.grid,
        coupled.region,
    )
    return coupled
end

"""
    extract_pic_coupling_state!(coupled::CoupledMhdPicSimulation, lev::Int)

Extract MHD magnetic field `(Bx, By, Bz)` and bulk moments `(Rho, ux, uy, uz, P)` on level
`lev` from `coupled.fluid` into `coupled.coupling_B[lev + 1]` and `coupled.coupling_moments[lev + 1]`.
"""
function extract_pic_coupling_state!(coupled::CoupledMhdPicSimulation, lev::Int)
    _ensure_coupling_buffers!(coupled)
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
    _ensure_coupling_buffers!(coupled)
    inject_pic_feedback!(
        coupled.fluid,
        coupled.coupling_B[lev + 1],
        coupled.coupling_moments[lev + 1],
        lev;
        alpha = Float64(alpha),
    )
    return nothing
end

function _copy_fluid_B_to_pic_fab!(
        dst_B, u_arr, cs_arr, rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq}, overwrite_all::Bool,
    ) where {Eq <: AbstractSingleFluidMhd, Phys}
    has_b = has_b0(phys)
    @inbounds for k in rz, j in ry, i in rx
        if overwrite_all || !Bit.is_pic_active(cs_arr[i, j, k, 1])
            b0 = has_b ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
            dst_B[i, j, k, 1] = u_arr[i, j, k, iBx(Eq)] + b0[1]
            dst_B[i, j, k, 2] = u_arr[i, j, k, iBy(Eq)] + b0[2]
            dst_B[i, j, k, 3] = u_arr[i, j, k, iBz(Eq)] + b0[3]
        end
    end
    return nothing
end

"""
    sync_fluid_to_pic!(coupled::CoupledMhdPicSimulation; overwrite_all::Bool=false)

Push MHD magnetic fields into the Hybrid-PIC solver across all AMR levels:
- When `overwrite_all == true`, overwrites `pic.center_B` everywhere (used at initialization and after regridding).
- When `overwrite_all == false`, updates `pic.center_B` outside `Bit.is_pic_active` regions so active kinetic regions preserve self-consistent kinetic magnetic fields while buffer/fluid boundaries track the MHD solution.
Re-deposits kinetic moments, updates ambipolar pressure gradient, and re-assembles `pic.node_E`.
"""
function sync_fluid_to_pic!(
        coupled::CoupledMhdPicSimulation{Eq};
        overwrite_all::Bool = false,
    ) where {Eq <: AbstractSingleFluidMhd}
    @timeit coupled.timer "sync_fluid_to_pic!" begin
        fluid = coupled.fluid
        pic = coupled.pic
        fgrid = fluid.grid
        pgrid = pic.grid
        phys = fluid.phys
        nlev = n_levels(fgrid)

        fill_ghost_cells!(fluid, fluid.time)

        for lev in 0:(nlev - 1)
            src_u = fluid.state_new[lev + 1]
            cB = pic.center_B[lev + 1]
            cs = pgrid.cell_status[lev + 1]
            plo = AMReX.prob_lo(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)

            AMReX.each_fab(cB) do mfi, vbx, dst_B
                rx, ry, rz = AMReX.bounds(vbx)
                u_arr = AMReX.array4(src_u, mfi)
                cs_arr = AMReX.iarray4(cs, mfi)
                _copy_fluid_B_to_pic_fab!(
                    dst_B, u_arr, cs_arr, rx, ry, rz, plo, dx, phys, Eq, overwrite_all,
                )
            end

            apply_center_B_bc!(pgrid, lev, cB, pic.field_bc)
            average_center_to_node!(cB, pic.node_B[lev + 1]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(pic, lev, pic.node_B[lev + 1])
        end

        sum_all_species_moments!(pic)
        if overwrite_all || coupled.step == 0
            save_current_moments_to_prev!(pic)
        end

        if overwrite_all && pic.solver_cfg.use_electron_pressure_eq
            init_electron_pressure!(pic)
        end

        compute_ambipolar_E!(pic)
        for lev in 0:(nlev - 1)
            assemble_ohm_E!(pic, pic.center_B[lev + 1], pic.node_E[lev + 1], lev, 0.0, true)
        end
    end
    return coupled
end

function _inject_pic_to_fluid_fab!(
        u_arr, cs_arr, pic_b, pic_m, pe_arr, rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq}, k_hi::Int, avg_w::Float64,
        use_pe::Bool, te::Float64, alpha::Float64,
    ) where {Eq <: AbstractSingleFluidMhd, Phys}
    has_b = has_b0(phys)
    om = 1.0 - alpha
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
        rho > 1.0e-12 || continue

        b0 = has_b ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
        pe_cell = use_pe ? pe_arr[i, j, k, 1] : rho * te
        p_tot = max(1.0e-12, p_iso * avg_w + pe_cell)

        u_arr[i, j, k, iRho(Eq)] = om * u_arr[i, j, k, iRho(Eq)] + alpha * rho
        u_arr[i, j, k, iRhoUx(Eq)] = om * u_arr[i, j, k, iRhoUx(Eq)] + alpha * (mx * avg_w)
        u_arr[i, j, k, iRhoUy(Eq)] = om * u_arr[i, j, k, iRhoUy(Eq)] + alpha * (my * avg_w)
        u_arr[i, j, k, iRhoUz(Eq)] = om * u_arr[i, j, k, iRhoUz(Eq)] + alpha * (mz * avg_w)
        u_arr[i, j, k, iBx(Eq)] = om * u_arr[i, j, k, iBx(Eq)] + alpha * (pic_b[i, j, k, 1] - b0[1])
        u_arr[i, j, k, iBy(Eq)] = om * u_arr[i, j, k, iBy(Eq)] + alpha * (pic_b[i, j, k, 2] - b0[2])
        u_arr[i, j, k, iBz(Eq)] = om * u_arr[i, j, k, iBz(Eq)] + alpha * (pic_b[i, j, k, 3] - b0[3])
        u_arr[i, j, k, iP(Eq)] = om * u_arr[i, j, k, iP(Eq)] + alpha * p_tot
    end
    return nothing
end

"""
    sync_pic_to_fluid!(coupled::CoupledMhdPicSimulation; alpha=coupled.feedback_alpha)

Deposit kinetic ion moments from `coupled.pic.node_plasma[end]` onto cell centers inside
`Bit.is_pic_active` cells, pair them with `coupled.pic.center_B`, and inject them directly
into `coupled.fluid.state_new` with relaxation parameter `alpha` (`0 <= alpha <= 1`).
Synchronizes AMR coarse levels and ghost cells on `coupled.fluid` afterwards.
"""
function sync_pic_to_fluid!(
        coupled::CoupledMhdPicSimulation{Eq};
        alpha::Real = coupled.feedback_alpha,
    ) where {Eq <: AbstractSingleFluidMhd}
    @timeit coupled.timer "sync_pic_to_fluid!" begin
        fluid = coupled.fluid
        pic = coupled.pic
        fgrid = fluid.grid
        pgrid = pic.grid
        phys = fluid.phys
        nlev = n_levels(fgrid)
        k_hi = pgrid.is_fake_2d ? 0 : 1
        avg_w = pgrid.is_fake_2d ? 0.25 : 0.125
        alpha_f = Float64(alpha)
        use_pe = pic.solver_cfg.use_electron_pressure_eq
        te = pic.solver_cfg.electron_temperature

        for lev in 0:(nlev - 1)
            dst_u = fluid.state_new[lev + 1]
            cB = pic.center_B[lev + 1]
            nMom = pic.node_plasma[end][lev + 1]
            cPe = pic.center_Pe_state[lev + 1]
            cs = pgrid.cell_status[lev + 1]
            plo = AMReX.prob_lo(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)

            AMReX.each_fab(dst_u) do mfi, vbx, u_arr
                rx, ry, rz = AMReX.bounds(vbx)
                cs_arr = AMReX.iarray4(cs, mfi)
                pic_b = AMReX.array4(cB, mfi)
                pic_m = AMReX.array4(nMom, mfi)
                pe_arr = AMReX.array4(cPe, mfi)
                _inject_pic_to_fluid_fab!(
                    u_arr, cs_arr, pic_b, pic_m, pe_arr, rx, ry, rz,
                    plo, dx, phys, Eq, k_hi, avg_w, use_pe, te, alpha_f,
                )
            end
        end

        average_down!(fluid)
        fill_ghost_cells!(fluid, fluid.time)
    end
    return coupled
end

"""
    couple!(coupled::CoupledMhdPicSimulation, direction::Symbol = :both;
            overwrite_all::Bool = false, alpha::Real = coupled.feedback_alpha)

Synchronize coupled state across `coupled`:
- `:fluid_to_pic`: push MHD fields to Hybrid-PIC via [`sync_fluid_to_pic!`](@ref).
- `:pic_to_fluid`: inject kinetic moments and magnetic fields to MHD via [`sync_pic_to_fluid!`](@ref).
- `:both`: execute `:fluid_to_pic` followed by `:pic_to_fluid`.
"""
function couple!(
        coupled::CoupledMhdPicSimulation,
        direction::Symbol = :both;
        overwrite_all::Bool = false,
        alpha::Real = coupled.feedback_alpha,
    )
    if direction === :fluid_to_pic
        return sync_fluid_to_pic!(coupled; overwrite_all = overwrite_all)
    elseif direction === :pic_to_fluid
        return sync_pic_to_fluid!(coupled; alpha = alpha)
    elseif direction === :both
        sync_fluid_to_pic!(coupled; overwrite_all = overwrite_all)
        return sync_pic_to_fluid!(coupled; alpha = alpha)
    end
    throw(ArgumentError("Unknown coupling direction $(repr(direction)); expected :fluid_to_pic, :pic_to_fluid, or :both."))
end

"""
    regrid_coupled!(coupled::CoupledMhdPicSimulation, time::Real=coupled.time)

Regrid the shared `AMReX.AmrCore` hierarchy consistently for both MHD and Hybrid-PIC:
1. Calls `LingXiaoFluid.regrid!(coupled.fluid, Float64(time))`.
2. Rebuilds `coupled.pic.grid` cell and node status masks.
3. Reallocates per-level `MultiFab`s on `coupled.pic` via `reallocate_fields!(coupled.pic)` (and lazily allocated coupling scratch buffers if present).
4. Re-marks `Bit.iPicActive_` / `Bit.iPicBuffer_` regions across both grids.
5. Calls `AMReX.redistribute!(sp.pc)` for every kinetic species to migrate particles onto the updated grid layout.
6. Resynchronizes electromagnetic fields and moments from `coupled.fluid` to `coupled.pic`.
"""
function regrid_coupled!(coupled::CoupledMhdPicSimulation, time::Real = coupled.time)
    @timeit coupled.timer "regrid_coupled!" begin
        t = Float64(time)
        regrid!(coupled.fluid, t)
        rebuild_status_masks!(coupled.pic.grid)
        reallocate_fields!(coupled.pic)

        if !isempty(coupled.coupling_B)
            nlev = n_levels(coupled.fluid.grid)
            pgrid = coupled.pic.grid
            coupled.coupling_B = [allocate_cell_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
            coupled.coupling_moments = [allocate_cell_mf(pgrid, lev, 5) for lev in 0:(nlev - 1)]
        end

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
