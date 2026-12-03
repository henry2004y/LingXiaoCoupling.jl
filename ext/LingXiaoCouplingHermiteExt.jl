module LingXiaoCouplingHermiteExt

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractGeoShape, AbstractUnitSystem, Bit, reallocate_fields!, step!
import LingXiaoCoupling: CoupledMhdHermiteSimulation, CoupledSimulation, CouplingConfig,
    CouplingRegion, MhdTimeSnapshot, UnitBridge, _ensure_sdf_weights!,
    _gpu_auto_hermite_vth_max, _gpu_copy_species_C_overlap!,
    _gpu_fill_hermite_em_ghosts_from_fluid!, _gpu_fill_hermite_uncovered_traces!,
    _gpu_mask_hermite_rhs!, _gpu_sync_fluid_to_hermite_state!,
    _gpu_sync_hermite_to_fluid_lev!, _gpu_write_hermite_exterior_em_from_fluid!,
    _is_gpu_grid, _load_secondary_checkpoint!, _mhd_bulk_state, _mhd_pe_value, _mhd_pi_value, _mhd_val,
    _prepare_regrid_secondary_snapshot!, _save_secondary_checkpoint!, active_coupling_levels, advance_kinetic_substep!,
    build_unit_bridge, compute_kinetic_dt, dg_gll_to_fv, invalidate_snapshot!,
    mark_coupling_region!, regrid_coupled!, regrid_secondary!,
    sync_fluid_to_kinetic_fields!, sync_fluid_to_kinetic_state!, sync_kinetic_to_fluid!,
    validate_coupling_config, verify_shared_grid
using LingXiaoFluid: AbstractSingleFluidMhd, FluidSolver, MultiIonEq, average_down!,
    eval_b0, fill_ghost_cells!, has_b0, iBx, iBy, iBz, iFluidMx, iFluidMy, iFluidMz,
    iFluidP, iFluidRho, iP, iPe, iPpar, iRho, iRhoUx, iRhoUy, iRhoUz, regrid!, use_aniso,
    use_pe
using LingXiaoHermite: LingXiaoHermite, HermiteGrid, HermiteSimulation, HermiteSpecies,
    KoshkarovCubicCollisions, NoCollisions, compute_cfl_dt, compute_moments!,
    extract_hermite_moments!, fill_em_ghosts!, fill_maxwellian_1d_coeffs!
using TimerOutputs: TimerOutput, @timeit

mutable struct MhdHermiteAdapterState
    mom_rho::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_mx::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_my::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_mz::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_pxx::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_pyy::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_pzz::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_pxy::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_pxz::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_pyz::Union{Nothing, AMReX.JlMultiFabAllocated}
    mom_pe::Union{Nothing, AMReX.JlMultiFabAllocated}
    cx::Vector{Float64}
    cy::Vector{Float64}
    cz::Vector{Float64}
    old_em::Vector{AMReX.JlMultiFabAllocated}
    old_species_C::Vector{Any}
    old_ba::Union{Nothing, AMReX.JlBoxArrayAllocated}
    old_dm::Union{Nothing, AMReX.JlDistributionMappingAllocated}
    old_coupling_level::Int
    has_regrid_snap::Bool
end

function MhdHermiteAdapterState()
    return MhdHermiteAdapterState(
        nothing, nothing, nothing, nothing,
        nothing, nothing, nothing, nothing, nothing, nothing, nothing,
        Float64[], Float64[], Float64[],
        AMReX.JlMultiFabAllocated[], Any[], nothing, nothing, 0, false,
    )
end

function _ensure_hermite_buffers!(state::MhdHermiteAdapterState, hgrid::HermiteGrid{ND}) where {ND}
    lev = hgrid.coupling_level
    ba = AMReX.box_array(hgrid, lev)
    dm = AMReX.dist_map(hgrid, lev)
    nn = hgrid.P^ND
    if state.mom_rho === nothing || AMReX.box_array(state.mom_rho) != ba
        alloc_c() = AMReX.MultiFab(ba, dm, nn, 0)
        state.mom_rho = alloc_c()
        state.mom_mx = alloc_c()
        state.mom_my = alloc_c()
        state.mom_mz = alloc_c()
        state.mom_pxx = alloc_c()
        state.mom_pyy = alloc_c()
        state.mom_pzz = alloc_c()
        state.mom_pxy = alloc_c()
        state.mom_pxz = alloc_c()
        state.mom_pyz = alloc_c()
        state.mom_pe = alloc_c()
    end
    return state
end

function _ensure_hermite_coeff_scratch!(state::MhdHermiteAdapterState, M::NTuple{3, Int})
    length(state.cx) < M[1] && resize!(state.cx, M[1])
    length(state.cy) < M[2] && resize!(state.cy, M[2])
    length(state.cz) < M[3] && resize!(state.cz, M[3])
    return state.cx, state.cy, state.cz
end

function _infer_hermite_mass_ratio(hsim::HermiteSimulation)::Float64
    mi_max = 0.0
    me_min = Inf
    for st in hsim.species_states
        sp = st.species
        if Float64(sp.q) > 0.0
            mi_max = max(mi_max, Float64(sp.m))
        elseif Float64(sp.q) < 0.0
            me_min = min(me_min, Float64(sp.m))
        end
    end
    return (mi_max > 0.0 && isfinite(me_min) && me_min > 0.0) ? (mi_max / me_min) : 25.0
end

# ------------------------------------------------------------------------------
# Constructors
# ------------------------------------------------------------------------------

function CoupledSimulation(
        fluid::FluidSolver{Eq},
        hermite::HermiteSimulation{ND};
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        init_fields::Bool = true,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    verify_shared_grid(fluid.grid, hermite.grid)
    fluid.grid.ndim == ND || throw(
        ArgumentError(
            "Spatial dimension mismatch: FluidSolver has ND=$(fluid.grid.ndim), Hermite has ND=$ND."
        )
    )
    validate_coupling_config(config)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    mu = _infer_hermite_mass_ratio(hermite)
    bridge = unit_bridge === nothing ?
        build_unit_bridge(
            fluid.units, hermite.units;
            primary_phys = fluid.phys,
            secondary_kind = :hermite,
            wpe_wce = hermite.wpe_wce,
            mass_ratio = mu,
            rho_includes_electrons = true,
        ) :
        unit_bridge
    state = MhdHermiteAdapterState()
    sim = CoupledSimulation{typeof(fluid), typeof(hermite), typeof(reg.shapes), MhdHermiteAdapterState}(
        fluid, hermite, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], MhdTimeSnapshot(), state,
        fluid.time, fluid.step, TimerOutput("LingXiaoCoupling"),
    )
    mark_coupling_region!(
        fluid.grid.cell_status, fluid.grid, reg;
        levels = active_coupling_levels(fluid.grid, config),
    )
    _ensure_sdf_weights!(sim.sdf_weights, fluid.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    end
    return sim
end

function _auto_hermite_species(
        fluid::FluidSolver{Eq},
        coupling_level::Int,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        nv3::NTuple{3, Int},
        mass_ratio::Float64,
        nu::Float64,
        ::Type{FT},
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, FT <: AbstractFloat}
    L = coupling_level + 1
    src = fluid.state_new[L]
    mu = mass_ratio
    vti_max, vte_max = if fluid.grid.is_gpu
        _gpu_auto_hermite_vth_max(fluid, coupling_level, bridge, cfg, mass_ratio)
    else
        vti_loc = 0.0
        vte_loc = 0.0
        mp1 = mu + 1.0
        te_ti = cfg.Te_Ti_ratio
        s_rho = bridge.s_rho
        s_P = bridge.s_P
        AMReX.each_fab(src) do _, vbx, u1a
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                rho_M, _, _, _, _, _, _, p_M, pe_M = _mhd_bulk_state(u1a, u1a, i, j, k, 1.0, false, Eq)
                rho_H = max(1.0e-30, rho_M * s_rho)
                n_H = rho_H / mp1
                pi_H = max(1.0e-12, _mhd_pi_value(p_M, Eq, te_ti) * s_P)
                pe_H = max(1.0e-12, _mhd_pe_value(p_M, pe_M, Eq, te_ti) * s_P)
                vti_loc = max(vti_loc, sqrt(pi_H / (mu * n_H)))
                vte_loc = max(vte_loc, sqrt(pe_H / n_H))
            end
        end
        (vti_loc, vte_loc)
    end
    g_vti = max(1.0e-4, Float64(AMReX.parallel_reduce_max_real(vti_max)))
    g_vte = max(1.0e-4, Float64(AMReX.parallel_reduce_max_real(vte_max)))
    ai = 1.25 * sqrt(2.0) * g_vti
    ae = 1.25 * sqrt(2.0) * g_vte
    coll = nu > 0.0 ? KoshkarovCubicCollisions(nu) : NoCollisions()
    sp_e = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = nv3, alpha = (ae, ae, ae), collisions = coll, FT = FT)
    sp_i = HermiteSpecies(:i; q = 1.0, m = mu, Nv = nv3, alpha = (ai, ai, ai), collisions = coll, FT = FT)
    return HermiteSpecies{FT}[sp_e, sp_i]
end

function CoupledMhdHermiteSimulation(
        fluid::FluidSolver{Eq};
        Nv::Union{Int, NTuple{3, Int}} = (5, 5, 5),
        P::Int = 2,
        FT::Type{<:AbstractFloat} = AMReX.AMREX_REAL_TYPE,
        species::Union{Nothing, Vector{<:HermiteSpecies}} = nothing,
        mass_ratio::Real = 25.0,
        wpe_wce::Real = 2.0,
        nu::Real = 1.0,
        stepper::Symbol = :ssprk3,
        maxwell_flux::Symbol = :central,
        cfl::Real = 0.35,
        chunk_h::Int = 64,
        coupling_level::Int = n_levels(fluid.grid) - 1,
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        feedback_alpha::Real = 1.0,
        config::Union{Nothing, CouplingConfig} = nothing,
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        hermite_units::Union{Nothing, AbstractUnitSystem} = nothing,
        init_state::Bool = true,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    ND = fluid.grid.ndim
    nv3 = Nv isa Int ? (Nv, Nv, Nv) : Nv
    mu = Float64(mass_ratio)
    om = Float64(wpe_wce)
    nu_f = Float64(nu)

    fin_lev = n_levels(fluid.grid) - 1
    0 <= coupling_level <= fin_lev || throw(
        ArgumentError("coupling_level ($coupling_level) must be in 0:$fin_lev")
    )

    hunits = hermite_units === nothing ? fluid.units : hermite_units
    cfg = config === nothing ?
        CouplingConfig(; feedback_alpha = Float64(feedback_alpha), blend_width = Float64(blend_width)) :
        config
    validate_coupling_config(cfg)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = cfg.blend_width) :
        region

    bridge = unit_bridge === nothing ?
        build_unit_bridge(
            fluid.units, hunits;
            primary_phys = fluid.phys,
            secondary_kind = :hermite,
            wpe_wce = om,
            mass_ratio = mu,
            rho_includes_electrons = true,
        ) :
        unit_bridge

    sp_vec = if species === nothing
        _auto_hermite_species(fluid, coupling_level, bridge, cfg, nv3, mu, nu_f, FT)
    else
        HermiteSpecies{FT}[s for s in species]
    end

    mgs = (
        fluid.grid.config.max_grid_size,
        ND >= 2 ? fluid.grid.config.max_grid_size : 1,
        ND >= 3 ? fluid.grid.config.max_grid_size : 1,
    )
    hgrid = HermiteGrid{ND}(fluid.grid.amr; P = P, coupling_level = coupling_level, max_grid_size = mgs)
    hermite = HermiteSimulation(
        hgrid;
        species = sp_vec,
        wpe_wce = om,
        cfl = cfl,
        stepper = stepper,
        maxwell_flux = maxwell_flux,
        chunk_h = chunk_h,
        units = hunits,
    )

    sim = CoupledSimulation(
        fluid, hermite;
        region = reg, config = cfg, unit_bridge = bridge, init_fields = false,
    )
    if init_state
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    return sim
end

# ------------------------------------------------------------------------------
# Fluid -> Hermite Field & Ghost Synchronization
# ------------------------------------------------------------------------------

@inline function _fluid_eb_cell(
        u0_a, u1_a, phys, i::Int, j::Int, k::Int,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        t_frac::Float64, has_snap::Bool, has_fb0::Bool,
        bridge::UnitBridge, ::Type{Eq},
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    _, ux_M, uy_M, uz_M, _, _, _, _, _ = _mhd_bulk_state(u0_a, u1_a, i, j, k, t_frac, has_snap, Eq)
    bx_M = _mhd_val(u0_a, u1_a, i, j, k, iBx(Eq), t_frac, has_snap)
    by_M = _mhd_val(u0_a, u1_a, i, j, k, iBy(Eq), t_frac, has_snap)
    bz_M = _mhd_val(u0_a, u1_a, i, j, k, iBz(Eq), t_frac, has_snap)
    if has_fb0
        b0 = eval_b0(phys, cell_center(plo, dx, i, j, k)...)
        bx_M += b0[1]; by_M += b0[2]; bz_M += b0[3]
    end
    ex_M = -(uy_M * bz_M - uz_M * by_M)
    ey_M = -(uz_M * bx_M - ux_M * bz_M)
    ez_M = -(ux_M * by_M - uy_M * bx_M)
    return (
        ex_M * bridge.s_E, ey_M * bridge.s_E, ez_M * bridge.s_E,
        bx_M * bridge.s_B, by_M * bridge.s_B, bz_M * bridge.s_B,
    )
end

@inline function _write_const_cell_nodes!(arr, i::Int, j::Int, k::Int, nn::Int, val::Float64)
    @inbounds for s in 1:nn
        arr[i, j, k, s] = val
    end
    return nothing
end

function _fill_hermite_em_ghosts_from_fluid!(
        fields,
        hgrid::HermiteGrid{ND},
        fluid::FluidSolver{Eq},
        snap::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    fluid.grid.is_gpu && return _gpu_fill_hermite_em_ghosts_from_fluid!(
        fields, hgrid, fluid, snap, bridge, cfg, t_frac,
    )
    lev = hgrid.coupling_level
    L = lev + 1
    fgrid = fluid.grid
    phys = fluid.phys
    nlev = n_levels(fgrid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snap.state_t0[L] : src_u1
    has_fb0 = has_b0(phys)
    plo = AMReX.prob_lo(fgrid, lev)
    dx = AMReX.cell_size(fgrid, lev)
    nn = hgrid.P^ND
    is_f2d = (ND <= 2)

    AMReX.each_fab(fields.Ex) do mfi, vbx, ex_a
        ey_a = AMReX.array4(fields.Ey, mfi)
        ez_a = AMReX.array4(fields.Ez, mfi)
        bx_a = AMReX.array4(fields.Bx, mfi)
        by_a = AMReX.array4(fields.By, mfi)
        bz_a = AMReX.array4(fields.Bz, mfi)
        u1_a = AMReX.array4(src_u1, mfi)
        u0_a = AMReX.array4(src_u0, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        ix_lo, ix_hi = first(axes(u1_a, 1)), last(axes(u1_a, 1))
        iy_lo, iy_hi = first(axes(u1_a, 2)), last(axes(u1_a, 2))
        iz_lo, iz_hi = first(axes(u1_a, 3)), last(axes(u1_a, 3))

        @inbounds begin
            for k in rz, j in ry, i in (first(rx) - 1, last(rx) + 1)
                ic = clamp(i, ix_lo, ix_hi)
                jc = clamp(j, iy_lo, iy_hi)
                kc = is_f2d ? 0 : clamp(k, iz_lo, iz_hi)
                ex_v, ey_v, ez_v, bx_v, by_v, bz_v = _fluid_eb_cell(
                    u0_a, u1_a, phys, ic, jc, kc, plo, dx, t_frac, has_snap, has_fb0, bridge, Eq,
                )
                _write_const_cell_nodes!(ex_a, i, j, k, nn, ex_v)
                _write_const_cell_nodes!(ey_a, i, j, k, nn, ey_v)
                _write_const_cell_nodes!(ez_a, i, j, k, nn, ez_v)
                _write_const_cell_nodes!(bx_a, i, j, k, nn, bx_v)
                _write_const_cell_nodes!(by_a, i, j, k, nn, by_v)
                _write_const_cell_nodes!(bz_a, i, j, k, nn, bz_v)
            end
            if ND >= 2
                for k in rz, j in (first(ry) - 1, last(ry) + 1), i in rx
                    ic = clamp(i, ix_lo, ix_hi)
                    jc = clamp(j, iy_lo, iy_hi)
                    kc = is_f2d ? 0 : clamp(k, iz_lo, iz_hi)
                    ex_v, ey_v, ez_v, bx_v, by_v, bz_v = _fluid_eb_cell(
                        u0_a, u1_a, phys, ic, jc, kc, plo, dx, t_frac, has_snap, has_fb0, bridge, Eq,
                    )
                    _write_const_cell_nodes!(ex_a, i, j, k, nn, ex_v)
                    _write_const_cell_nodes!(ey_a, i, j, k, nn, ey_v)
                    _write_const_cell_nodes!(ez_a, i, j, k, nn, ez_v)
                    _write_const_cell_nodes!(bx_a, i, j, k, nn, bx_v)
                    _write_const_cell_nodes!(by_a, i, j, k, nn, by_v)
                    _write_const_cell_nodes!(bz_a, i, j, k, nn, bz_v)
                end
            end
            if ND == 3
                for k in (first(rz) - 1, last(rz) + 1), j in ry, i in rx
                    ic = clamp(i, ix_lo, ix_hi)
                    jc = clamp(j, iy_lo, iy_hi)
                    kc = clamp(k, iz_lo, iz_hi)
                    ex_v, ey_v, ez_v, bx_v, by_v, bz_v = _fluid_eb_cell(
                        u0_a, u1_a, phys, ic, jc, kc, plo, dx, t_frac, has_snap, has_fb0, bridge, Eq,
                    )
                    _write_const_cell_nodes!(ex_a, i, j, k, nn, ex_v)
                    _write_const_cell_nodes!(ey_a, i, j, k, nn, ey_v)
                    _write_const_cell_nodes!(ez_a, i, j, k, nn, ez_v)
                    _write_const_cell_nodes!(bx_a, i, j, k, nn, bx_v)
                    _write_const_cell_nodes!(by_a, i, j, k, nn, by_v)
                    _write_const_cell_nodes!(bz_a, i, j, k, nn, bz_v)
                end
            end
        end
    end
    return nothing
end

function _write_hermite_exterior_em_from_fluid!(
        hermite::HermiteSimulation{ND},
        fluid::FluidSolver{Eq},
        snap::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        overwrite_all::Bool,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    hgrid = hermite.grid
    lev = hgrid.coupling_level
    L = lev + 1
    fgrid = fluid.grid
    phys = fluid.phys
    nlev = n_levels(fgrid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snap.state_t0[L] : src_u1
    cs = fgrid.cell_status[L]
    has_fb0 = has_b0(phys)
    plo = AMReX.prob_lo(fgrid, lev)
    dx = AMReX.cell_size(fgrid, lev)
    nn = hgrid.P^ND
    is_f2d = (ND <= 2)

    if fluid.grid.is_gpu
        _gpu_write_hermite_exterior_em_from_fluid!(
            hermite, fluid, snap, bridge, cfg, t_frac, overwrite_all,
        )
    else
        AMReX.each_fab(hermite.fields.Ex) do mfi, vbx, ex_a
            ey_a = AMReX.array4(hermite.fields.Ey, mfi)
            ez_a = AMReX.array4(hermite.fields.Ez, mfi)
            bx_a = AMReX.array4(hermite.fields.Bx, mfi)
            by_a = AMReX.array4(hermite.fields.By, mfi)
            bz_a = AMReX.array4(hermite.fields.Bz, mfi)
            u1_a = AMReX.array4(src_u1, mfi)
            u0_a = AMReX.array4(src_u0, mfi)
            cs_a = AMReX.iarray4(cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)

            @inbounds for k in rz, j in ry, i in rx
                kc = is_f2d ? 0 : k
                if !overwrite_all && Bit.is_kinetic_active(cs_a[i, j, kc, 1])
                    continue
                end
                ex_v, ey_v, ez_v, bx_v, by_v, bz_v = _fluid_eb_cell(
                    u0_a, u1_a, phys, i, j, kc, plo, dx, t_frac, has_snap, has_fb0, bridge, Eq,
                )
                _write_const_cell_nodes!(ex_a, i, j, k, nn, ex_v)
                _write_const_cell_nodes!(ey_a, i, j, k, nn, ey_v)
                _write_const_cell_nodes!(ez_a, i, j, k, nn, ez_v)
                _write_const_cell_nodes!(bx_a, i, j, k, nn, bx_v)
                _write_const_cell_nodes!(by_a, i, j, k, nn, by_v)
                _write_const_cell_nodes!(bz_a, i, j, k, nn, bz_v)
            end
        end
    end

    ext_cb = (f, g) -> _fill_hermite_em_ghosts_from_fluid!(f, g, fluid, snap, bridge, cfg, t_frac)
    fill_em_ghosts!(hermite.fields, hgrid; bc_type = hermite.bc_type, ext_em_bc_cb = ext_cb)
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{<:FluidSolver, <:HermiteSimulation},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    )
    _write_hermite_exterior_em_from_fluid!(
        sim.secondary, sim.primary, sim.snapshot, sim.unit_bridge,
        sim.config, Float64(t_frac), overwrite_all,
    )
    return sim
end

# ------------------------------------------------------------------------------
# Fluid -> Hermite Species Distribution Seeding & Uncovered Boundary Traces
# ------------------------------------------------------------------------------

@inline function _curl_B_cell_M(
        u0_a, u1_a, i::Int, j::Int, kc::Int,
        inv_2dx::NTuple{3, Float64}, t_frac::Float64, has_snap::Bool,
        ::Val{ND}, ::Type{Eq},
    ) where {ND, Eq}
    ix_lo, ix_hi = first(axes(u1_a, 1)), last(axes(u1_a, 1))
    iy_lo, iy_hi = first(axes(u1_a, 2)), last(axes(u1_a, 2))
    iz_lo, iz_hi = first(axes(u1_a, 3)), last(axes(u1_a, 3))

    im = max(i - 1, ix_lo)
    ip = min(i + 1, ix_hi)
    s_x = (ip > im) ? inv_2dx[1] : 0.0
    dby_dx = (
        _mhd_val(u0_a, u1_a, ip, j, kc, iBy(Eq), t_frac, has_snap) -
            _mhd_val(u0_a, u1_a, im, j, kc, iBy(Eq), t_frac, has_snap)
    ) * s_x
    dbz_dx = (
        _mhd_val(u0_a, u1_a, ip, j, kc, iBz(Eq), t_frac, has_snap) -
            _mhd_val(u0_a, u1_a, im, j, kc, iBz(Eq), t_frac, has_snap)
    ) * s_x

    dbx_dy = 0.0
    dbz_dy = 0.0
    if ND >= 2 && iy_hi > iy_lo
        jm = max(j - 1, iy_lo)
        jp = min(j + 1, iy_hi)
        s_y = (jp > jm) ? inv_2dx[2] : 0.0
        dbx_dy = (
            _mhd_val(u0_a, u1_a, i, jp, kc, iBx(Eq), t_frac, has_snap) -
                _mhd_val(u0_a, u1_a, i, jm, kc, iBx(Eq), t_frac, has_snap)
        ) * s_y
        dbz_dy = (
            _mhd_val(u0_a, u1_a, i, jp, kc, iBz(Eq), t_frac, has_snap) -
                _mhd_val(u0_a, u1_a, i, jm, kc, iBz(Eq), t_frac, has_snap)
        ) * s_y
    end

    dbx_dz = 0.0
    dby_dz = 0.0
    if ND == 3 && iz_hi > iz_lo
        km = max(kc - 1, iz_lo)
        kp = min(kc + 1, iz_hi)
        s_z = (kp > km) ? inv_2dx[3] : 0.0
        dbx_dz = (
            _mhd_val(u0_a, u1_a, i, j, kp, iBx(Eq), t_frac, has_snap) -
                _mhd_val(u0_a, u1_a, i, j, km, iBx(Eq), t_frac, has_snap)
        ) * s_z
        dby_dz = (
            _mhd_val(u0_a, u1_a, i, j, kp, iBy(Eq), t_frac, has_snap) -
                _mhd_val(u0_a, u1_a, i, j, km, iBy(Eq), t_frac, has_snap)
        ) * s_z
    end

    return (dbz_dy - dby_dz, dbx_dz - dbz_dx, dby_dx - dbx_dy)
end

@inline function _species_maxwellian_params_cell(
        u0_a, u1_a, i::Int, j::Int, kc::Int,
        inv_2dx::NTuple{3, Float64}, t_frac::Float64, has_snap::Bool,
        bridge::UnitBridge, te_ti::Float64, wpe_wce::Float64, mu::Float64,
        sp::HermiteSpecies, ::Val{ND}, ::Type{Eq},
    ) where {ND, Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    rho_M, ux_M, uy_M, uz_M, _, _, _, p_M, pe_M = _mhd_bulk_state(u0_a, u1_a, i, j, k_safe(ND, kc), t_frac, has_snap, Eq)
    jcx_M, jcy_M, jcz_M = _curl_B_cell_M(u0_a, u1_a, i, j, kc, inv_2dx, t_frac, has_snap, Val(ND), Eq)

    rho_H = max(1.0e-30, rho_M * bridge.s_rho)
    n_H = rho_H / (mu + 1.0)
    # ∇×B_H = wpe_wce * J_H so J_H = (bridge.s_B / wpe_wce) * (∇×B_M)
    jfac = bridge.s_B / (wpe_wce * max(n_H, 1.0e-30))
    ux_H = ux_M * bridge.s_v
    uy_H = uy_M * bridge.s_v
    uz_H = uz_M * bridge.s_v

    qs = Float64(sp.q)
    ms = Float64(sp.m)
    if qs > 0.0
        w_j = 1.0 / (mu + 1.0)
        vx = ux_H + w_j * jcx_M * jfac
        vy = uy_H + w_j * jcy_M * jfac
        vz = uz_H + w_j * jcz_M * jfac
        p_H = max(1.0e-12, _mhd_pi_value(p_M, Eq, te_ti) * bridge.s_P)
    else
        w_j = -mu / (mu + 1.0)
        vx = ux_H + w_j * jcx_M * jfac
        vy = uy_H + w_j * jcy_M * jfac
        vz = uz_H + w_j * jcz_M * jfac
        p_H = max(1.0e-12, _mhd_pe_value(p_M, pe_M, Eq, te_ti) * bridge.s_P)
    end
    vT = sqrt(max(1.0e-12, p_H / max(ms * n_H, 1.0e-30)))
    return n_H, vx, vy, vz, vT
end

@inline k_safe(ND::Int, kc::Int) = ND <= 2 ? 0 : kc

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{<:FluidSolver{Eq}, <:HermiteSimulation{ND}},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    fluid = sim.primary
    hsim = sim.secondary
    hgrid = hsim.grid
    state = sim.adapter_state
    tf = Float64(t_frac)
    lev = hgrid.coupling_level
    L = lev + 1
    fgrid = fluid.grid
    nlev = n_levels(fgrid)
    has_snap = sim.snapshot.valid && sim.config.time_interp_mhd && length(sim.snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? sim.snapshot.state_t0[L] : src_u1
    cs = fgrid.cell_status[L]
    dx = AMReX.cell_size(fgrid, lev)
    inv_2dx = (0.5 / dx[1], 0.5 / dx[2], 0.5 / dx[3])
    bridge = sim.unit_bridge
    te_ti = sim.config.Te_Ti_ratio
    wpe_wce = hsim.wpe_wce
    mu = _infer_hermite_mass_ratio(hsim)
    is_f2d = (ND <= 2)

    pred = if mode === :init
        if isempty(sim.region.shapes)
            _ -> true
        else
            st -> Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)
        end
    elseif mode === :buffer
        st -> !Bit.is_kinetic_active(st)
    elseif mode === :newly_active
        st -> Bit.is_kinetic_active(st)
    else
        throw(ArgumentError("Unknown state sync mode $(repr(mode))."))
    end

    fill_ghost_cells!(fluid, fluid.time)

    if fluid.grid.is_gpu
        _gpu_sync_fluid_to_hermite_state!(sim, tf, mode)
        compute_moments!(hsim.fields, hsim.species_states, hgrid)
        return sim
    end

    for st in hsim.species_states
        sp = st.species
        Mx, My, Mz = sp.M
        cx, cy, cz = _ensure_hermite_coeff_scratch!(state, sp.M)
        ux_b, uy_b, uz_b = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
        ax, ay, az = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])

        AMReX.each_fab(src_u1) do mfi, vbx, u1_a
            gidx = Int(AMReX.grid_index(mfi))
            patch = st.patches[st.patch_map[gidx]]
            FT = eltype(patch.C)
            u0_a = AMReX.array4(src_u0, mfi)
            cs_a = AMReX.iarray4(cs, mfi)
            rx, ry, rz = patch.rx, patch.ry, patch.rz
            nx, ny, nz = length(rx), length(ry), length(rz)
            C = patch.C
            C0 = patch.C0
            nn = patch.n_nodes

            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                ig = first(rx) + ix - 1
                jg = first(ry) + jy - 1
                kg = is_f2d ? 0 : (first(rz) + kz - 1)
                pred(cs_a[ig, jg, kg, 1]) || continue
                n_s, vx, vy, vz, vT = _species_maxwellian_params_cell(
                    u0_a, u1_a, ig, jg, kg, inv_2dx, tf, has_snap,
                    bridge, te_ti, wpe_wce, mu, sp, Val(ND), Eq,
                )
                fill_maxwellian_1d_coeffs!(cx, Mx, vx, vT, ux_b, ax)
                fill_maxwellian_1d_coeffs!(cy, My, vy, vT, uy_b, ay)
                fill_maxwellian_1d_coeffs!(cz, Mz, vz, vT, uz_b, az)
                for p in 1:Mz, m in 1:My
                    d_pm = n_s * cz[p] * cy[m]
                    for n in 1:Mx
                        val = FT(d_pm * cx[n])
                        for s in 1:nn
                            C[n, m, p, s, ix, jy, kz] = val
                            C0[n, m, p, s, ix, jy, kz] = val
                        end
                    end
                end
            end
        end
    end

    compute_moments!(hsim.fields, hsim.species_states, hgrid)
    return sim
end

function _fill_hermite_uncovered_traces!(
        sp_state,
        hgrid::HermiteGrid{ND},
        fluid::FluidSolver{Eq},
        snap::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        wpe_wce::Float64,
        mu::Float64,
        adapter::MhdHermiteAdapterState,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    isempty(sp_state.uncovered_faces) && return nothing
    if fluid.grid.is_gpu
        _gpu_fill_hermite_uncovered_traces!(
            sp_state, hgrid, fluid, snap, bridge, cfg, t_frac, wpe_wce, mu,
        )
        return nothing
    end
    lev = hgrid.coupling_level
    L = lev + 1
    fgrid = fluid.grid
    nlev = n_levels(fgrid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snap.state_t0[L] : src_u1
    dx = AMReX.cell_size(fgrid, lev)
    inv_2dx = (0.5 / dx[1], 0.5 / dx[2], 0.5 / dx[3])
    te_ti = cfg.Te_Ti_ratio
    is_f2d = (ND <= 2)

    sp = sp_state.species
    Mx, My, Mz = sp.M
    cx, cy, cz = _ensure_hermite_coeff_scratch!(adapter, sp.M)
    ux_b, uy_b, uz_b = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    ax, ay, az = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])

    u0_views = Dict{Int, Any}()
    u1_views = Dict{Int, Any}()
    AMReX.each_fab(src_u1) do mfi, _, u1_a
        gidx = Int(AMReX.grid_index(mfi))
        p_idx = sp_state.patch_map[gidx]
        u1_views[p_idx] = u1_a
        u0_views[p_idx] = AMReX.array4(src_u0, mfi)
    end

    for uf in sp_state.uncovered_faces
        patch = sp_state.patches[uf.patch_idx]
        FT = eltype(patch.C)
        u1_a = u1_views[uf.patch_idx]
        u0_a = u0_views[uf.patch_idx]
        ix_lo, ix_hi = first(axes(u1_a, 1)), last(axes(u1_a, 1))
        iy_lo, iy_hi = first(axes(u1_a, 2)), last(axes(u1_a, 2))
        iz_lo, iz_hi = first(axes(u1_a, 3)), last(axes(u1_a, 3))

        if uf.axis == 1
            ig = clamp(uf.is_hi ? (last(patch.rx) + 1) : (first(patch.rx) - 1), ix_lo, ix_hi)
            jg = clamp(first(patch.ry) + uf.t1 - 1, iy_lo, iy_hi)
            kc = is_f2d ? 0 : clamp(first(patch.rz) + uf.t2 - 1, iz_lo, iz_hi)
            nbr = uf.is_hi ? patch.x_hi_nbr : patch.x_lo_nbr
        elseif uf.axis == 2
            ig = clamp(first(patch.rx) + uf.t1 - 1, ix_lo, ix_hi)
            jg = clamp(uf.is_hi ? (last(patch.ry) + 1) : (first(patch.ry) - 1), iy_lo, iy_hi)
            kc = is_f2d ? 0 : clamp(first(patch.rz) + uf.t2 - 1, iz_lo, iz_hi)
            nbr = uf.is_hi ? patch.y_hi_nbr : patch.y_lo_nbr
        else
            ig = clamp(first(patch.rx) + uf.t1 - 1, ix_lo, ix_hi)
            jg = clamp(first(patch.ry) + uf.t2 - 1, iy_lo, iy_hi)
            kc = clamp(uf.is_hi ? (last(patch.rz) + 1) : (first(patch.rz) - 1), iz_lo, iz_hi)
            nbr = uf.is_hi ? patch.z_hi_nbr : patch.z_lo_nbr
        end

        n_s, vx, vy, vz, vT = _species_maxwellian_params_cell(
            u0_a, u1_a, ig, jg, kc, inv_2dx, t_frac, has_snap,
            bridge, te_ti, wpe_wce, mu, sp, Val(ND), Eq,
        )
        fill_maxwellian_1d_coeffs!(cx, Mx, vx, vT, ux_b, ax)
        fill_maxwellian_1d_coeffs!(cy, My, vy, vT, uy_b, ay)
        fill_maxwellian_1d_coeffs!(cz, Mz, vz, vT, uz_b, az)
        nf = patch.n_face
        t1 = uf.t1
        t2 = uf.t2
        @inbounds for f in 1:nf, p in 1:Mz, m in 1:My
            d_pm = n_s * cz[p] * cy[m]
            for n in 1:Mx
                nbr[n, m, p, f, t1, t2] = FT(d_pm * cx[n])
            end
        end
    end
    return nothing
end

function _mask_hermite_rhs!(
        hsim::HermiteSimulation{ND},
        fluid::FluidSolver,
    ) where {ND}
    lev = hsim.grid.coupling_level
    fluid.grid.is_gpu && return _gpu_mask_hermite_rhs!(hsim, fluid)
    L = lev + 1
    cs = fluid.grid.cell_status[L]
    nn = hsim.fields.n_nodes
    is_f2d = (ND <= 2)

    AMReX.each_fab(hsim.fields.rhs_Ex) do mfi, vbx, rex_a
        gidx = Int(AMReX.grid_index(mfi))
        rey_a = AMReX.array4(hsim.fields.rhs_Ey, mfi)
        rez_a = AMReX.array4(hsim.fields.rhs_Ez, mfi)
        rbx_a = AMReX.array4(hsim.fields.rhs_Bx, mfi)
        rby_a = AMReX.array4(hsim.fields.rhs_By, mfi)
        rbz_a = AMReX.array4(hsim.fields.rhs_Bz, mfi)
        cs_a = AMReX.iarray4(cs, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        @inbounds for k in rz, j in ry, i in rx
            kc = is_f2d ? 0 : k
            if !Bit.is_kinetic_active(cs_a[i, j, kc, 1])
                for s in 1:nn
                    rex_a[i, j, k, s] = 0.0
                    rey_a[i, j, k, s] = 0.0
                    rez_a[i, j, k, s] = 0.0
                    rbx_a[i, j, k, s] = 0.0
                    rby_a[i, j, k, s] = 0.0
                    rbz_a[i, j, k, s] = 0.0
                end
                ix = i - first(rx) + 1
                jy = j - first(ry) + 1
                kz = k - first(rz) + 1
                for st in hsim.species_states
                    patch = st.patches[st.patch_map[gidx]]
                    R = patch.rhs
                    Mx, My, Mz = size(R, 1), size(R, 2), size(R, 3)
                    for s in 1:nn, p in 1:Mz, m in 1:My, n in 1:Mx
                        R[n, m, p, s, ix, jy, kz] = 0
                    end
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Substep & CFL
# ------------------------------------------------------------------------------

function compute_kinetic_dt(sim::CoupledSimulation{<:FluidSolver, <:HermiteSimulation})::Float64
    return compute_cfl_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:FluidSolver, <:HermiteSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    fluid = sim.primary
    hsim = sim.secondary
    snap = sim.snapshot
    cfg = sim.config
    bridge = sim.unit_bridge
    dt_H = Float64(dt_kin)

    if isempty(sim.region.shapes)
        step!(hsim; dt = dt_H)
        return sim
    end

    tf = Float64(t_frac)
    sync_fluid_to_kinetic_fields!(sim, tf; overwrite_all = false)
    sync_fluid_to_kinetic_state!(sim, tf; mode = :buffer)

    mu = _infer_hermite_mass_ratio(hsim)
    ext_em_cb = (f, g) -> _fill_hermite_em_ghosts_from_fluid!(f, g, fluid, snap, bridge, cfg, tf)
    ext_tr_cb = (st, g) -> _fill_hermite_uncovered_traces!(
        st, g, fluid, snap, bridge, cfg, tf, hsim.wpe_wce, mu, sim.adapter_state,
    )
    post_cb = s -> _mask_hermite_rhs!(s, fluid)
    active_mask = fluid.grid.cell_status[hsim.grid.coupling_level + 1]

    step!(
        hsim;
        dt = dt_H, ext_em_bc_cb = ext_em_cb, ext_trace_bc_cb = ext_tr_cb,
        rhs_post_cb = post_cb, active_mask = active_mask,
    )
    return sim
end

# ------------------------------------------------------------------------------
# Hermite -> Fluid Feedback
# ------------------------------------------------------------------------------

function _write_hermite_fluid_cell!(
        u_arr, i::Int, j::Int, k::Int,
        rho::Float64, mx::Float64, my::Float64, mz::Float64,
        bx1::Float64, by1::Float64, bz1::Float64,
        p_total::Float64, p_par_total::Float64, pe::Float64,
        eff_alpha::Float64, ::Type{Eq},
    ) where {Eq <: AbstractSingleFluidMhd}
    om = 1.0 - eff_alpha
    @inbounds begin
        u_arr[i, j, k, iRho(Eq)] = om * u_arr[i, j, k, iRho(Eq)] + eff_alpha * rho
        u_arr[i, j, k, iRhoUx(Eq)] = om * u_arr[i, j, k, iRhoUx(Eq)] + eff_alpha * mx
        u_arr[i, j, k, iRhoUy(Eq)] = om * u_arr[i, j, k, iRhoUy(Eq)] + eff_alpha * my
        u_arr[i, j, k, iRhoUz(Eq)] = om * u_arr[i, j, k, iRhoUz(Eq)] + eff_alpha * mz
        u_arr[i, j, k, iBx(Eq)] = om * u_arr[i, j, k, iBx(Eq)] + eff_alpha * bx1
        u_arr[i, j, k, iBy(Eq)] = om * u_arr[i, j, k, iBy(Eq)] + eff_alpha * by1
        u_arr[i, j, k, iBz(Eq)] = om * u_arr[i, j, k, iBz(Eq)] + eff_alpha * bz1
        if use_pe(Eq)
            pe_w = max(1.0e-12, pe)
            pi_w = max(1.0e-12, p_total - pe)
            u_arr[i, j, k, iPe(Eq)] = om * u_arr[i, j, k, iPe(Eq)] + eff_alpha * pe_w
            u_arr[i, j, k, iP(Eq)] = om * u_arr[i, j, k, iP(Eq)] + eff_alpha * pi_w
        else
            u_arr[i, j, k, iP(Eq)] = om * u_arr[i, j, k, iP(Eq)] + eff_alpha * max(1.0e-12, p_total)
        end
        if use_aniso(Eq)
            u_arr[i, j, k, iPpar(Eq)] = om * u_arr[i, j, k, iPpar(Eq)] + eff_alpha * max(1.0e-12, p_par_total)
        end
    end
    return nothing
end

function _write_hermite_fluid_cell!(
        u_arr, i::Int, j::Int, k::Int,
        rho::Float64, mx::Float64, my::Float64, mz::Float64,
        bx1::Float64, by1::Float64, bz1::Float64,
        p_total::Float64, p_par_total::Float64, pe::Float64,
        eff_alpha::Float64, ::Type{MultiIonEq{NF, UsePe}},
    ) where {NF, UsePe}
    Eq = MultiIonEq{NF, UsePe}
    om = 1.0 - eff_alpha
    _ = p_par_total
    p_ions = max(1.0e-12, UsePe ? (p_total - pe) : p_total)
    @inbounds begin
        rho_old = 0.0
        for f in 1:NF
            rho_old += max(0.0, u_arr[i, j, k, iFluidRho(Eq, f)])
        end
        inv_old = rho_old > 1.0e-30 ? inv(rho_old) : inv(Float64(NF))
        for f in 1:NF
            w_f = rho_old > 1.0e-30 ? max(0.0, u_arr[i, j, k, iFluidRho(Eq, f)]) * inv_old : inv(Float64(NF))
            u_arr[i, j, k, iFluidRho(Eq, f)] = om * u_arr[i, j, k, iFluidRho(Eq, f)] + eff_alpha * (w_f * rho)
            u_arr[i, j, k, iFluidMx(Eq, f)] = om * u_arr[i, j, k, iFluidMx(Eq, f)] + eff_alpha * (w_f * mx)
            u_arr[i, j, k, iFluidMy(Eq, f)] = om * u_arr[i, j, k, iFluidMy(Eq, f)] + eff_alpha * (w_f * my)
            u_arr[i, j, k, iFluidMz(Eq, f)] = om * u_arr[i, j, k, iFluidMz(Eq, f)] + eff_alpha * (w_f * mz)
            u_arr[i, j, k, iFluidP(Eq, f)] = om * u_arr[i, j, k, iFluidP(Eq, f)] + eff_alpha * max(1.0e-12, w_f * p_ions)
        end
        u_arr[i, j, k, iBx(Eq)] = om * u_arr[i, j, k, iBx(Eq)] + eff_alpha * bx1
        u_arr[i, j, k, iBy(Eq)] = om * u_arr[i, j, k, iBy(Eq)] + eff_alpha * by1
        u_arr[i, j, k, iBz(Eq)] = om * u_arr[i, j, k, iBz(Eq)] + eff_alpha * bz1
        if UsePe
            u_arr[i, j, k, iPe(Eq)] = om * u_arr[i, j, k, iPe(Eq)] + eff_alpha * max(1.0e-12, pe)
        end
    end
    return nothing
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{<:FluidSolver{Eq}, <:HermiteSimulation{ND}};
        alpha::Real = sim.config.feedback_alpha,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    alpha_f = Float64(alpha)
    alpha_f <= 0.0 && return sim

    fluid = sim.primary
    hsim = sim.secondary
    hgrid = hsim.grid
    fgrid = fluid.grid
    state = sim.adapter_state
    bridge = sim.unit_bridge
    w_gll = hsim.basis_f64.w
    phys = fluid.phys
    has_fb0 = has_b0(phys)

    @timeit sim.timer "sync_kinetic_to_fluid!" begin
        _ensure_hermite_buffers!(state, hgrid)
        extract_hermite_moments!(
            state.mom_rho, state.mom_mx, state.mom_my, state.mom_mz,
            state.mom_pxx, state.mom_pyy, state.mom_pzz,
            state.mom_pxy, state.mom_pxz, state.mom_pyz,
            hsim.species_states, hgrid;
            pe_mf = state.mom_pe,
        )

        lev = hgrid.coupling_level
        if !(lev in active_coupling_levels(fgrid, sim.config))
            return sim
        end
        L = lev + 1
        cs = fgrid.cell_status[L]
        u_mf = fluid.state_new[L]
        plo = AMReX.prob_lo(fgrid, lev)
        dx = AMReX.cell_size(fgrid, lev)
        has_blend = sim.region.blend_width > 0.0 && length(sim.sdf_weights) >= L
        sdf_mf = has_blend ? sim.sdf_weights[L] : u_mf
        is_f2d = (ND <= 2)
        aniso = use_aniso(Eq)

        if fgrid.is_gpu
            _gpu_sync_hermite_to_fluid_lev!(
                fluid, hsim, state, sim.sdf_weights, bridge, sim.region, lev, alpha_f,
            )
        else
            AMReX.each_fab(u_mf) do mfi, vbx, u_arr
                cs_a = AMReX.iarray4(cs, mfi)
                w_a = has_blend ? AMReX.array4(sdf_mf, mfi) : u_arr
                rho_a = AMReX.array4(state.mom_rho, mfi)
                mx_a = AMReX.array4(state.mom_mx, mfi)
                my_a = AMReX.array4(state.mom_my, mfi)
                mz_a = AMReX.array4(state.mom_mz, mfi)
                pxx_a = AMReX.array4(state.mom_pxx, mfi)
                pyy_a = AMReX.array4(state.mom_pyy, mfi)
                pzz_a = AMReX.array4(state.mom_pzz, mfi)
                pxy_a = AMReX.array4(state.mom_pxy, mfi)
                pxz_a = AMReX.array4(state.mom_pxz, mfi)
                pyz_a = AMReX.array4(state.mom_pyz, mfi)
                pe_a = AMReX.array4(state.mom_pe, mfi)
                bx_a = AMReX.array4(hsim.fields.Bx, mfi)
                by_a = AMReX.array4(hsim.fields.By, mfi)
                bz_a = AMReX.array4(hsim.fields.Bz, mfi)

                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    kc = is_f2d ? 0 : k
                    st_b = cs_a[i, j, kc, 1]
                    (Bit.is_true_leaf(st_b) && Bit.is_kinetic_active(st_b)) || continue
                    eff_alpha = has_blend ? alpha_f * w_a[i, j, kc, 1] : alpha_f
                    eff_alpha > 0.0 || continue

                    rho_v = dg_gll_to_fv(rho_a, i, j, k, w_gll, Val(ND))
                    mx_v = dg_gll_to_fv(mx_a, i, j, k, w_gll, Val(ND))
                    my_v = dg_gll_to_fv(my_a, i, j, k, w_gll, Val(ND))
                    mz_v = dg_gll_to_fv(mz_a, i, j, k, w_gll, Val(ND))
                    pxx_v = dg_gll_to_fv(pxx_a, i, j, k, w_gll, Val(ND))
                    pyy_v = dg_gll_to_fv(pyy_a, i, j, k, w_gll, Val(ND))
                    pzz_v = dg_gll_to_fv(pzz_a, i, j, k, w_gll, Val(ND))
                    pe_v = dg_gll_to_fv(pe_a, i, j, k, w_gll, Val(ND))
                    p_tot = (pxx_v + pyy_v + pzz_v) / 3.0

                    bx_v = dg_gll_to_fv(bx_a, i, j, k, w_gll, Val(ND))
                    by_v = dg_gll_to_fv(by_a, i, j, k, w_gll, Val(ND))
                    bz_v = dg_gll_to_fv(bz_a, i, j, k, w_gll, Val(ND))

                    p_par_v = p_tot
                    if aniso
                        b2 = bx_v * bx_v + by_v * by_v + bz_v * bz_v
                        if b2 > 1.0e-24
                            pxy_v = dg_gll_to_fv(pxy_a, i, j, k, w_gll, Val(ND))
                            pxz_v = dg_gll_to_fv(pxz_a, i, j, k, w_gll, Val(ND))
                            pyz_v = dg_gll_to_fv(pyz_a, i, j, k, w_gll, Val(ND))
                            p_par_v = (
                                bx_v * bx_v * pxx_v + by_v * by_v * pyy_v + bz_v * bz_v * pzz_v +
                                    2.0 * (bx_v * by_v * pxy_v + bx_v * bz_v * pxz_v + by_v * bz_v * pyz_v)
                            ) / b2
                        end
                    end

                    b0f = has_fb0 ? eval_b0(phys, cell_center(plo, dx, i, j, kc)...) : (0.0, 0.0, 0.0)
                    inv_m = bridge.inv_rho * bridge.inv_v
                    _write_hermite_fluid_cell!(
                        u_arr, i, j, kc,
                        rho_v * bridge.inv_rho, mx_v * inv_m, my_v * inv_m, mz_v * inv_m,
                        bx_v * bridge.inv_B - b0f[1], by_v * bridge.inv_B - b0f[2], bz_v * bridge.inv_B - b0f[3],
                        p_tot * bridge.inv_P, p_par_v * bridge.inv_P, pe_v * bridge.inv_P,
                        eff_alpha, Eq,
                    )
                end
            end
        end

        average_down!(fluid)
        fill_ghost_cells!(fluid, fluid.time)
    end
    return sim
end

# ------------------------------------------------------------------------------
# Kinetic-Preserving Shared-AmrCore Regridding
# ------------------------------------------------------------------------------

function _copy_species_C_overlap!(
        new_st,
        old_patches::Vector,
        old_pmap::Dict{Int, Int},
        old_ba::AMReX.JlBoxArray,
        old_dm::AMReX.JlDistributionMapping,
        hgrid::HermiteGrid{ND},
    ) where {ND}
    _is_gpu_grid(hgrid) && return _gpu_copy_species_C_overlap!(
        new_st, old_patches, old_pmap, old_ba, old_dm, hgrid,
    )
    lev = hgrid.coupling_level
    new_ba = AMReX.box_array(hgrid, lev)
    new_dm = AMReX.dist_map(hgrid, lev)
    geom = AMReX.geometry(hgrid, lev)
    sp = new_st.species
    Mx, My, Mz = sp.M
    nh = Mx * My * Mz
    nn = hgrid.P^ND
    tot_comp = nh * nn
    ch_comp = min(tot_comp, nn * max(1, new_st.chunk_h))

    c0 = 1
    while c0 <= tot_comp
        c1 = min(tot_comp, c0 + ch_comp - 1)
        nc = c1 - c0 + 1
        old_mf = AMReX.MultiFab(old_ba, old_dm, nc, 0)
        new_mf = AMReX.MultiFab(new_ba, new_dm, nc, 0)

        AMReX.each_fab(old_mf) do mfi, vbx, arr
            p = old_patches[old_pmap[Int(AMReX.grid_index(mfi))]]
            C = p.C
            rx, ry, rz = AMReX.bounds(vbx)
            nx, ny, nz = length(rx), length(ry), length(rz)
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                ig = first(rx) + ix - 1
                jg = first(ry) + jy - 1
                kg = first(rz) + kz - 1
                base = ((ix - 1) + nx * ((jy - 1) + ny * (kz - 1))) * tot_comp + (c0 - 1)
                for c in 1:nc
                    arr[ig, jg, kg, c] = Float64(C[base + c])
                end
            end
        end

        AMReX.each_fab(new_mf) do mfi, vbx, arr
            p = new_st.patches[new_st.patch_map[Int(AMReX.grid_index(mfi))]]
            C = p.C
            rx, ry, rz = AMReX.bounds(vbx)
            nx, ny, nz = length(rx), length(ry), length(rz)
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                ig = first(rx) + ix - 1
                jg = first(ry) + jy - 1
                kg = first(rz) + kz - 1
                base = ((ix - 1) + nx * ((jy - 1) + ny * (kz - 1))) * tot_comp + (c0 - 1)
                for c in 1:nc
                    arr[ig, jg, kg, c] = Float64(C[base + c])
                end
            end
        end

        AMReX.parallel_copy!(new_mf, old_mf, geom; snghost = 0, dnghost = 0)

        AMReX.each_fab(new_mf) do mfi, vbx, arr
            p = new_st.patches[new_st.patch_map[Int(AMReX.grid_index(mfi))]]
            C = p.C
            FT = eltype(C)
            rx, ry, rz = AMReX.bounds(vbx)
            nx, ny, nz = length(rx), length(ry), length(rz)
            @inbounds for kz in 1:nz, jy in 1:ny, ix in 1:nx
                ig = first(rx) + ix - 1
                jg = first(ry) + jy - 1
                kg = first(rz) + kz - 1
                base = ((ix - 1) + nx * ((jy - 1) + ny * (kz - 1))) * tot_comp + (c0 - 1)
                for c in 1:nc
                    C[base + c] = FT(arr[ig, jg, kg, c])
                end
            end
        end
        c0 = c1 + 1
    end
    return nothing
end

function _prepare_regrid_secondary_snapshot!(
        sim::CoupledSimulation{<:FluidSolver, <:HermiteSimulation},
    )
    hsim = sim.secondary
    hgrid = hsim.grid
    state = sim.adapter_state
    old_lev = hgrid.coupling_level

    if sim.config.preserve_kinetic_on_regrid
        state.old_ba = AMReX.box_array(hgrid, old_lev)
        state.old_dm = AMReX.dist_map(hgrid, old_lev)
        f = hsim.fields
        state.old_em = [f.Ex, f.Ey, f.Ez, f.Bx, f.By, f.Bz]
        state.old_species_C = [(st.patches, st.patch_map) for st in hsim.species_states]
        state.old_coupling_level = old_lev
        state.has_regrid_snap = true
    else
        state.has_regrid_snap = false
    end
    return nothing
end

function regrid_coupled!(
        sim::CoupledSimulation{<:FluidSolver, <:HermiteSimulation},
        time::Real = sim.time,
    )
    @timeit sim.timer "regrid_coupled!" begin
        t = Float64(time)
        _prepare_regrid_secondary_snapshot!(sim)

        regrid!(sim.primary, t)
        invalidate_snapshot!(sim.snapshot)
        regrid_secondary!(sim, t)
        empty!(sim.sdf_weights)
        _ensure_sdf_weights!(sim.sdf_weights, sim.primary.grid, sim.region)
    end
    return sim
end

function regrid_secondary!(
        sim::CoupledSimulation{<:FluidSolver, <:HermiteSimulation},
        time::Real = sim.time,
    )
    _ = time
    fluid = sim.primary
    hsim = sim.secondary
    hgrid = hsim.grid
    state = sim.adapter_state

    reallocate_fields!(hsim)
    mark_coupling_region!(
        fluid.grid.cell_status, fluid.grid, sim.region;
        levels = active_coupling_levels(fluid.grid, sim.config),
    )
    sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)

    preserve = sim.config.preserve_kinetic_on_regrid &&
        state.has_regrid_snap &&
        state.old_coupling_level == hgrid.coupling_level &&
        state.old_ba !== nothing &&
        state.old_dm !== nothing

    if preserve
        lev = hgrid.coupling_level
        geom = AMReX.geometry(hgrid, lev)
        f = hsim.fields
        new_em = (f.Ex, f.Ey, f.Ez, f.Bx, f.By, f.Bz)
        for (idx, dst) in enumerate(new_em)
            AMReX.parallel_copy!(dst, state.old_em[idx], geom; snghost = 0, dnghost = 0)
        end
        for (si, st) in enumerate(hsim.species_states)
            old_p, old_pm = state.old_species_C[si]
            _copy_species_C_overlap!(st, old_p, old_pm, state.old_ba, state.old_dm, hgrid)
        end
        compute_moments!(hsim.fields, hsim.species_states, hgrid)
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = false)
    end

    state.has_regrid_snap = false
    state.old_ba = nothing
    state.old_dm = nothing
    empty!(state.old_em)
    empty!(state.old_species_C)
    return sim
end

function _save_secondary_checkpoint!(secondary::HermiteSimulation, dir::AbstractString)
    return LingXiaoHermite.save_checkpoint(dir, secondary)
end

function _load_secondary_checkpoint!(secondary::HermiteSimulation, dir::AbstractString)
    return LingXiaoHermite.load_checkpoint!(dir, secondary; restore_hierarchy = false)
end

end # module LingXiaoCouplingHermiteExt
