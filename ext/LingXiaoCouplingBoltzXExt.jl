module LingXiaoCouplingBoltzXExt

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractGeoShape, Bit, LingXiaoBase, reallocate_fields!, step!
using LingXiaoBoltzX: LingXiaoBoltzX, DGGrid, DGHybridFields, Simulation as BoltzXSimulation,
    average_down_dg_fields!, average_down_dg_vlasov!, compute_moments!,
    compute_multispecies_moments!, compute_ohm_electric_field!, compute_pressure_moments!,
    compute_vlasov_dt, copy_vlasov_overlap!, fill_field_ghosts!, prolongate_dg_fields!,
    prolongate_vlasov_from_coarse!, set_cells_maxwellian!
import LingXiaoCoupling: CoupledMhdBoltzXSimulation, CoupledSimulation, CouplingConfig,
    CouplingRegion, MhdTimeSnapshot, UnitBridge, _ensure_sdf_weights!,
    _gpu_fill_boltzx_B_from_fluid_lev!, _gpu_fill_boltzx_moments_from_fluid_lev!,
    _gpu_fill_boltzx_seed_arrays!, _gpu_fill_boltzx_species_seed_arrays!,
    _gpu_pin_boltzx_E_from_fluid_lev!, _gpu_sync_boltzx_to_fluid_lev!,
    _load_secondary_checkpoint!, _mhd_bulk_state, _mhd_pe_value, _mhd_pi_value,
    _prepare_regrid_secondary_snapshot!, _save_secondary_checkpoint!, active_coupling_levels, advance_kinetic_substep!,
    build_unit_bridge, compute_kinetic_dt, dg_gll_to_fv, invalidate_snapshot!,
    mark_coupling_region!, regrid_coupled!, regrid_secondary!,
    sync_fluid_to_kinetic_fields!, sync_fluid_to_kinetic_state!, sync_kinetic_to_fluid!,
    validate_coupling_config, verify_shared_grid
using LingXiaoFluid: AbstractSingleFluidMhd, FluidSolver, MultiIonEq, average_down!,
    eval_b0, fill_ghost_cells!, has_b0, iBx, iBy, iBz, iFluidMx, iFluidMy, iFluidMz,
    iFluidP, iFluidRho, iP, iPe, iPpar, iRho, iRhoUx, iRhoUy, iRhoUz, nfluid,
    regrid!, use_aniso, use_pe
using TimerOutputs: TimerOutput, @timeit

mutable struct MhdBoltzXAdapterState
    seed_n::Vector{AMReX.JlMultiFabAllocated}
    seed_ux::Vector{AMReX.JlMultiFabAllocated}
    seed_uy::Vector{AMReX.JlMultiFabAllocated}
    seed_uz::Vector{AMReX.JlMultiFabAllocated}
    seed_vth::Vector{AMReX.JlMultiFabAllocated}
    mom_rho::Vector{AMReX.JlMultiFabAllocated}
    mom_mx::Vector{AMReX.JlMultiFabAllocated}
    mom_my::Vector{AMReX.JlMultiFabAllocated}
    mom_mz::Vector{AMReX.JlMultiFabAllocated}
    mom_pxx::Vector{AMReX.JlMultiFabAllocated}
    mom_pyy::Vector{AMReX.JlMultiFabAllocated}
    mom_pzz::Vector{AMReX.JlMultiFabAllocated}
    mom_pxy::Vector{AMReX.JlMultiFabAllocated}
    mom_pxz::Vector{AMReX.JlMultiFabAllocated}
    mom_pyz::Vector{AMReX.JlMultiFabAllocated}
    old_bas::Vector{AMReX.JlBoxArrayAllocated}
    old_dms::Vector{AMReX.JlDistributionMappingAllocated}
    old_fields::Vector{Vector{AMReX.JlMultiFabAllocated}}
    old_phases::Vector{Vector{Any}}
    has_regrid_snap::Bool
end

function MhdBoltzXAdapterState()
    empty_mfs() = AMReX.JlMultiFabAllocated[]
    return MhdBoltzXAdapterState(
        empty_mfs(), empty_mfs(), empty_mfs(), empty_mfs(), empty_mfs(),
        empty_mfs(), empty_mfs(), empty_mfs(), empty_mfs(), empty_mfs(),
        empty_mfs(), empty_mfs(), empty_mfs(), empty_mfs(), empty_mfs(),
        AMReX.JlBoxArrayAllocated[], AMReX.JlDistributionMappingAllocated[],
        Vector{AMReX.JlMultiFabAllocated}[], Vector{Any}[], false,
    )
end

function _ensure_boltzx_buffers!(state::MhdBoltzXAdapterState, vgrid::DGGrid, nn::Int)
    nlev = n_levels(vgrid)
    if length(state.seed_n) != nlev || AMReX.box_array(state.seed_n[1]) != AMReX.box_array(vgrid, 0)
        alloc_v() = [AMReX.allocate_cell_mf(vgrid.amr, l, nn, 0; init_val = 0.0) for l in 0:(nlev - 1)]
        state.seed_n = alloc_v()
        state.seed_ux = alloc_v()
        state.seed_uy = alloc_v()
        state.seed_uz = alloc_v()
        state.seed_vth = alloc_v()
        state.mom_rho = alloc_v()
        state.mom_mx = alloc_v()
        state.mom_my = alloc_v()
        state.mom_mz = alloc_v()
        state.mom_pxx = alloc_v()
        state.mom_pyy = alloc_v()
        state.mom_pzz = alloc_v()
        state.mom_pxy = alloc_v()
        state.mom_pxz = alloc_v()
        state.mom_pyz = alloc_v()
    end
    return state
end

@inline function _bv_val(a0, a1, i::Int, j::Int, k::Int, c::Int, t::Float64, has_snap::Bool)::Float64
    return @inbounds has_snap ? ((1.0 - t) * a0[i, j, k, c] + t * a1[i, j, k, c]) : a1[i, j, k, c]
end

@inline function _bv_prim(u0, u1, i::Int, j::Int, k::Int, t::Float64, has_snap::Bool, ::Type{Eq}) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    return _mhd_bulk_state(u0, u1, i, j, k, t, has_snap, Eq)
end

@inline function _tvd_grad_x(v_c::Float64, v_m::Float64, v_p::Float64)::Float64
    dl = v_c - v_m
    dr = v_p - v_c
    return (dl * dr > 0.0) ? (abs(dl) < abs(dr) ? dl : dr) : 0.0
end

@inline function _fill_cell_nodes_1d!(
        arr, i::Int, j::Int, k::Int, P::Int, xi::AbstractVector{Float64},
        v_c::Float64, sx::Float64,
    )
    @inbounds for ax in 1:P
        arr[i, j, k, ax] = v_c + sx * (0.5 * xi[ax])
    end
    return nothing
end

@inline function _fill_cell_nodes_2d!(
        arr, i::Int, j::Int, k::Int, P::Int, xi::AbstractVector{Float64},
        v_c::Float64, sx::Float64, sy::Float64,
    )
    s = 0
    @inbounds for ay in 1:P
        vy = v_c + sy * (0.5 * xi[ay])
        for ax in 1:P
            s += 1
            arr[i, j, k, s] = vy + sx * (0.5 * xi[ax])
        end
    end
    return nothing
end

@inline function _fill_cell_nodes_3d!(
        arr, i::Int, j::Int, k::Int, P::Int, xi::AbstractVector{Float64},
        v_c::Float64, sx::Float64, sy::Float64, sz::Float64,
    )
    s = 0
    @inbounds for az in 1:P
        vz = v_c + sz * (0.5 * xi[az])
        for ay in 1:P
            vyz = vz + sy * (0.5 * xi[ay])
            for ax in 1:P
                s += 1
                arr[i, j, k, s] = vyz + sx * (0.5 * xi[ax])
            end
        end
    end
    return nothing
end

"""
    CoupledSimulation(
        fluid::FluidSolver,
        vlasov::LingXiaoBoltzX.Simulation;
        pic_shapes = (),
        region = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        init_fields::Bool = true,
    ) -> CoupledSimulation

Wrap an existing `FluidSolver` and `LingXiaoBoltzX.Simulation` sharing the identical
`AMReX.AmrCore` mesh hierarchy into a [`CoupledSimulation`](@ref).
"""
function CoupledSimulation(
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND};
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        init_fields::Bool = true,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    verify_shared_grid(fluid.grid, vlasov.grid)
    fluid.grid.ndim == ND || throw(
        ArgumentError(
            "Spatial dimension mismatch: FluidSolver has ND=$(fluid.grid.ndim), BoltzX has ND=$ND."
        )
    )
    validate_coupling_config(config)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    bridge = unit_bridge === nothing ?
        build_unit_bridge(fluid.units, vlasov.units; primary_phys = fluid.phys, secondary_kind = :boltzx) :
        unit_bridge
    state = MhdBoltzXAdapterState()
    sim = CoupledSimulation{typeof(fluid), typeof(vlasov), typeof(reg.shapes), MhdBoltzXAdapterState}(
        fluid, vlasov, reg, config, bridge,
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

function CoupledMhdBoltzXSimulation(
        fluid::FluidSolver{Eq};
        Nv::Union{Int, NTuple{3, Int}} = (8, 8, 8),
        v_bounds::Union{Tuple{Real, Real}, NTuple{3, Tuple{Real, Real}}} = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        P::Int = 3,
        Pv::Int = 4,
        FT::Type{<:AbstractFloat} = AMReX.AMREX_REAL_TYPE,
        qm::Real = 1.0,
        Bx0::Union{Nothing, Real} = nothing,
        di_scale::Real = 1.0,
        Te::Real = 0.0,
        gamma_e::Real = 5.0 / 3.0,
        electron_model::Symbol = :isothermal,
        sparse::Bool = false,
        adapt_sparse::Bool = false,
        f_spawn::Real = 1.0e-7,
        f_prune::Real = 1.0e-9,
        stepper::Symbol = :ssprk3,
        cfl::Real = 0.35,
        n_subcycles::Int = 4,
        use_limiter::Bool = true,
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        feedback_alpha::Real = 1.0,
        config::Union{Nothing, CouplingConfig} = nothing,
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        vlasov_units::Union{Nothing, LingXiaoBase.AbstractUnitSystem} = nothing,
        init_phase::Bool = true,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    ND = fluid.grid.ndim
    nv3 = Nv isa Int ? (Nv, Nv, Nv) : Nv
    vb3 = v_bounds isa Tuple{Real, Real} ? (v_bounds, v_bounds, v_bounds) : v_bounds
    bx0_v = Bx0 === nothing ? (ND == 1 ? 1.0 : 0.0) : Float64(Bx0)
    mgs = (
        fluid.grid.config.max_grid_size,
        ND >= 2 ? fluid.grid.config.max_grid_size : 1,
        ND >= 3 ? fluid.grid.config.max_grid_size : 1,
    )
    vunits = vlasov_units === nothing ? fluid.units : vlasov_units
    bridge = unit_bridge === nothing ?
        build_unit_bridge(fluid.units, vunits; primary_phys = fluid.phys, secondary_kind = :boltzx) :
        unit_bridge
    cfg = config === nothing ?
        CouplingConfig(; feedback_alpha = Float64(feedback_alpha), blend_width = Float64(blend_width)) :
        config
    validate_coupling_config(cfg)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = cfg.blend_width) :
        region

    dgrid = DGGrid{ND}(
        fluid.grid.amr, nv3, vb3;
        P = P, Pv = Pv, max_grid_size = mgs, qm = qm, Bx0 = bx0_v, di_scale = di_scale,
    )
    vlasov = BoltzXSimulation(;
        dim = ND,
        Nv = nv3,
        v_bounds = vb3,
        P = P,
        Pv = Pv,
        FT = FT,
        qm = qm,
        Bx0 = bx0_v,
        Te = Te,
        gamma_e = gamma_e,
        electron_model = electron_model,
        sparse = sparse,
        adapt_sparse = adapt_sparse,
        f_spawn = f_spawn,
        f_prune = f_prune,
        stepper = stepper,
        cfl = cfl,
        n_subcycles = n_subcycles,
        use_limiter = use_limiter,
        units = vunits,
        grid_override = dgrid,
    )

    sim = CoupledSimulation(
        fluid, vlasov;
        region = reg, config = cfg, unit_bridge = bridge, init_fields = false,
    )
    if init_phase
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    return sim
end

# ------------------------------------------------------------------------------
# Fluid -> BoltzX Macroscopic Fields & Kinetic State
# ------------------------------------------------------------------------------

function _fill_boltzx_moments_from_fluid_lev!(
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    if fgrid.is_gpu
        _gpu_fill_boltzx_moments_from_fluid_lev!(
            fluid, vlasov, snapshot, bridge, cfg, lev, t_frac, overwrite_all,
        )
        return nothing
    end
    nlev = n_levels(fgrid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snapshot.state_t0[L] : src_u1
    cs = fgrid.cell_status[L]
    P = vgrid.P
    xi = vlasov.basis_f64.ξ
    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_P = bridge.s_P
    te_ti = cfg.Te_Ti_ratio
    is_f2d = (ND <= 2)
    set_pe = (vlasov.electron_model === :pe)

    AMReX.each_fab(vlasov.fields.n[L]) do mfi, vbx, n_arr
        ux_arr = AMReX.array4(vlasov.fields.ux[L], mfi)
        uy_arr = AMReX.array4(vlasov.fields.uy[L], mfi)
        uz_arr = AMReX.array4(vlasov.fields.uz[L], mfi)
        pe_arr = set_pe ? AMReX.array4(vlasov.fields.Pe[L], mfi) : n_arr
        u1_arr = AMReX.array4(src_u1, mfi)
        u0_arr = AMReX.array4(src_u0, mfi)
        cs_arr = AMReX.iarray4(cs, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        ix_lo, ix_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
        iy_lo, iy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
        iz_lo, iz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

        @inbounds for k in rz, j in ry, i in rx
            kc = is_f2d ? 0 : k
            if !overwrite_all && Bit.is_kinetic_active(cs_arr[i, j, kc, 1])
                continue
            end
            rho_c, ux_c, uy_c, uz_c, _, _, _, p_c, pe_c = _bv_prim(u0_arr, u1_arr, i, j, kc, t_frac, has_snap, Eq)
            n_v = rho_c * s_rho
            vx_v = ux_c * s_v; vy_v = uy_c * s_v; vz_v = uz_c * s_v
            pe_v = _mhd_pe_value(p_c, pe_c, Eq, te_ti) * s_P

            sx_n = 0.0; sx_ux = 0.0; sx_uy = 0.0; sx_uz = 0.0; sx_pe = 0.0
            sy_n = 0.0; sy_ux = 0.0; sy_uy = 0.0; sy_uz = 0.0; sy_pe = 0.0
            sz_n = 0.0; sz_ux = 0.0; sz_uy = 0.0; sz_uz = 0.0; sz_pe = 0.0

            if ix_hi > ix_lo
                rm, uxm, uym, uzm, _, _, _, pm, pem = _bv_prim(u0_arr, u1_arr, max(i - 1, ix_lo), j, kc, t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, pep = _bv_prim(u0_arr, u1_arr, min(i + 1, ix_hi), j, kc, t_frac, has_snap, Eq)
                sx_n = _tvd_grad_x(n_v, rm * s_rho, rp * s_rho)
                sx_ux = _tvd_grad_x(vx_v, uxm * s_v, uxp * s_v)
                sx_uy = _tvd_grad_x(vy_v, uym * s_v, uyp * s_v)
                sx_uz = _tvd_grad_x(vz_v, uzm * s_v, uzp * s_v)
                if set_pe
                    sx_pe = _tvd_grad_x(pe_v, _mhd_pe_value(pm, pem, Eq, te_ti) * s_P, _mhd_pe_value(pp, pep, Eq, te_ti) * s_P)
                end
            end
            if ND >= 2 && iy_hi > iy_lo
                rm, uxm, uym, uzm, _, _, _, pm, pem = _bv_prim(u0_arr, u1_arr, i, max(j - 1, iy_lo), kc, t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, pep = _bv_prim(u0_arr, u1_arr, i, min(j + 1, iy_hi), kc, t_frac, has_snap, Eq)
                sy_n = _tvd_grad_x(n_v, rm * s_rho, rp * s_rho)
                sy_ux = _tvd_grad_x(vx_v, uxm * s_v, uxp * s_v)
                sy_uy = _tvd_grad_x(vy_v, uym * s_v, uyp * s_v)
                sy_uz = _tvd_grad_x(vz_v, uzm * s_v, uzp * s_v)
                if set_pe
                    sy_pe = _tvd_grad_x(pe_v, _mhd_pe_value(pm, pem, Eq, te_ti) * s_P, _mhd_pe_value(pp, pep, Eq, te_ti) * s_P)
                end
            end
            if ND == 3 && iz_hi > iz_lo
                rm, uxm, uym, uzm, _, _, _, pm, pem = _bv_prim(u0_arr, u1_arr, i, j, max(kc - 1, iz_lo), t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, pep = _bv_prim(u0_arr, u1_arr, i, j, min(kc + 1, iz_hi), t_frac, has_snap, Eq)
                sz_n = _tvd_grad_x(n_v, rm * s_rho, rp * s_rho)
                sz_ux = _tvd_grad_x(vx_v, uxm * s_v, uxp * s_v)
                sz_uy = _tvd_grad_x(vy_v, uym * s_v, uyp * s_v)
                sz_uz = _tvd_grad_x(vz_v, uzm * s_v, uzp * s_v)
                if set_pe
                    sz_pe = _tvd_grad_x(pe_v, _mhd_pe_value(pm, pem, Eq, te_ti) * s_P, _mhd_pe_value(pp, pep, Eq, te_ti) * s_P)
                end
            end

            if ND == 1
                _fill_cell_nodes_1d!(n_arr, i, j, k, P, xi, n_v, sx_n)
                _fill_cell_nodes_1d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux)
                _fill_cell_nodes_1d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy)
                _fill_cell_nodes_1d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz)
                set_pe && _fill_cell_nodes_1d!(pe_arr, i, j, k, P, xi, pe_v, sx_pe)
            elseif ND == 2
                _fill_cell_nodes_2d!(n_arr, i, j, k, P, xi, n_v, sx_n, sy_n)
                _fill_cell_nodes_2d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux, sy_ux)
                _fill_cell_nodes_2d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy, sy_uy)
                _fill_cell_nodes_2d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz, sy_uz)
                set_pe && _fill_cell_nodes_2d!(pe_arr, i, j, k, P, xi, pe_v, sx_pe, sy_pe)
            else
                _fill_cell_nodes_3d!(n_arr, i, j, k, P, xi, n_v, sx_n, sy_n, sz_n)
                _fill_cell_nodes_3d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux, sy_ux, sz_ux)
                _fill_cell_nodes_3d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy, sy_uy, sz_uy)
                _fill_cell_nodes_3d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz, sy_uz, sz_uz)
                set_pe && _fill_cell_nodes_3d!(pe_arr, i, j, k, P, xi, pe_v, sx_pe, sy_pe, sz_pe)
            end
        end
    end
    geom = AMReX.geometry(vgrid, lev)
    for mf in (vlasov.fields.n[L], vlasov.fields.ux[L], vlasov.fields.uy[L], vlasov.fields.uz[L])
        fill_field_ghosts!(mf, geom, P, Val(ND); is_periodic = vgrid.is_periodic)
    end
    if set_pe
        fill_field_ghosts!(vlasov.fields.Pe[L], geom, P, Val(ND); is_periodic = vgrid.is_periodic)
    end
    return nothing
end

function _fill_boltzx_B_from_fluid_lev!(
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    L = lev + 1
    fgrid = fluid.grid
    if fgrid.is_gpu
        _gpu_fill_boltzx_B_from_fluid_lev!(
            fluid, vlasov, snapshot, bridge, cfg, lev, t_frac, overwrite_all,
        )
        return nothing
    end
    vgrid = vlasov.grid
    phys = fluid.phys
    nlev = n_levels(fgrid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snapshot.state_t0[L] : src_u1
    cs = fgrid.cell_status[L]
    P = vgrid.P
    xi = vlasov.basis_f64.ξ
    s_B = bridge.s_B
    has_fb0 = has_b0(phys)
    has_vb0 = vlasov.fields.has_B0
    plo = AMReX.prob_lo(fgrid, lev)
    dx = AMReX.cell_size(fgrid, lev)
    is_f2d = (ND <= 2)

    @inline function _total_B_cell(u0a, u1a, ii, jj, kk)
        bx = _bv_val(u0a, u1a, ii, jj, kk, iBx(Eq), t_frac, has_snap)
        by = _bv_val(u0a, u1a, ii, jj, kk, iBy(Eq), t_frac, has_snap)
        bz = _bv_val(u0a, u1a, ii, jj, kk, iBz(Eq), t_frac, has_snap)
        if has_fb0
            b0 = eval_b0(phys, cell_center(plo, dx, ii, jj, kk)...)
            bx += b0[1]; by += b0[2]; bz += b0[3]
        end
        return bx * s_B, by * s_B, bz * s_B
    end

    AMReX.each_fab(vlasov.fields.Bx[L]) do mfi, vbx, bx_arr
        by_arr = AMReX.array4(vlasov.fields.By[L], mfi)
        bz_arr = AMReX.array4(vlasov.fields.Bz[L], mfi)
        b0x_arr = has_vb0 ? AMReX.array4(vlasov.fields.B0x[L], mfi) : bx_arr
        b0y_arr = has_vb0 ? AMReX.array4(vlasov.fields.B0y[L], mfi) : by_arr
        b0z_arr = has_vb0 ? AMReX.array4(vlasov.fields.B0z[L], mfi) : bz_arr
        u1_arr = AMReX.array4(src_u1, mfi)
        u0_arr = AMReX.array4(src_u0, mfi)
        cs_arr = AMReX.iarray4(cs, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        ix_lo, ix_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
        iy_lo, iy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
        iz_lo, iz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

        @inbounds for k in rz, j in ry, i in rx
            kc = is_f2d ? 0 : k
            if !overwrite_all && Bit.is_kinetic_active(cs_arr[i, j, kc, 1])
                continue
            end
            bx_c, by_c, bz_c = _total_B_cell(u0_arr, u1_arr, i, j, kc)
            sx_bx = 0.0; sx_by = 0.0; sx_bz = 0.0
            sy_bx = 0.0; sy_by = 0.0; sy_bz = 0.0
            sz_bx = 0.0; sz_by = 0.0; sz_bz = 0.0
            if ix_hi > ix_lo
                bxm, bym, bzm = _total_B_cell(u0_arr, u1_arr, max(i - 1, ix_lo), j, kc)
                bxp, byp, bzp = _total_B_cell(u0_arr, u1_arr, min(i + 1, ix_hi), j, kc)
                sx_bx = _tvd_grad_x(bx_c, bxm, bxp)
                sx_by = _tvd_grad_x(by_c, bym, byp)
                sx_bz = _tvd_grad_x(bz_c, bzm, bzp)
            end
            if ND >= 2 && iy_hi > iy_lo
                bxm, bym, bzm = _total_B_cell(u0_arr, u1_arr, i, max(j - 1, iy_lo), kc)
                bxp, byp, bzp = _total_B_cell(u0_arr, u1_arr, i, min(j + 1, iy_hi), kc)
                sy_bx = _tvd_grad_x(bx_c, bxm, bxp)
                sy_by = _tvd_grad_x(by_c, bym, byp)
                sy_bz = _tvd_grad_x(bz_c, bzm, bzp)
            end
            if ND == 3 && iz_hi > iz_lo
                bxm, bym, bzm = _total_B_cell(u0_arr, u1_arr, i, j, max(kc - 1, iz_lo))
                bxp, byp, bzp = _total_B_cell(u0_arr, u1_arr, i, j, min(kc + 1, iz_hi))
                sz_bx = _tvd_grad_x(bx_c, bxm, bxp)
                sz_by = _tvd_grad_x(by_c, bym, byp)
                sz_bz = _tvd_grad_x(bz_c, bzm, bzp)
            end
            if ND == 1
                _fill_cell_nodes_1d!(bx_arr, i, j, k, P, xi, bx_c, sx_bx)
                _fill_cell_nodes_1d!(by_arr, i, j, k, P, xi, by_c, sx_by)
                _fill_cell_nodes_1d!(bz_arr, i, j, k, P, xi, bz_c, sx_bz)
            elseif ND == 2
                _fill_cell_nodes_2d!(bx_arr, i, j, k, P, xi, bx_c, sx_bx, sy_bx)
                _fill_cell_nodes_2d!(by_arr, i, j, k, P, xi, by_c, sx_by, sy_by)
                _fill_cell_nodes_2d!(bz_arr, i, j, k, P, xi, bz_c, sx_bz, sy_bz)
            else
                _fill_cell_nodes_3d!(bx_arr, i, j, k, P, xi, bx_c, sx_bx, sy_bx, sz_bx)
                _fill_cell_nodes_3d!(by_arr, i, j, k, P, xi, by_c, sx_by, sy_by, sz_by)
                _fill_cell_nodes_3d!(bz_arr, i, j, k, P, xi, bz_c, sx_bz, sy_bz, sz_bz)
            end
            if has_vb0
                for c in 1:(P^ND)
                    bx_arr[i, j, k, c] -= b0x_arr[i, j, k, c]
                    by_arr[i, j, k, c] -= b0y_arr[i, j, k, c]
                    bz_arr[i, j, k, c] -= b0z_arr[i, j, k, c]
                end
            end
        end
    end
    geom = AMReX.geometry(vgrid, lev)
    for mf in (vlasov.fields.Bx[L], vlasov.fields.By[L], vlasov.fields.Bz[L])
        fill_field_ghosts!(mf, geom, P, Val(ND); is_periodic = vgrid.is_periodic)
    end
    return nothing
end

function _pin_boltzx_E_from_fluid_lev!(
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        lev::Int,
        overwrite_all::Bool,
    ) where {Eq, ND}
    _ = fluid
    L = lev + 1
    fgrid = fluid.grid
    if fgrid.is_gpu
        _gpu_pin_boltzx_E_from_fluid_lev!(fluid, vlasov, lev, overwrite_all)
        return nothing
    end
    vgrid = vlasov.grid
    cs = fgrid.cell_status[L]
    nn = vlasov.fields.n_nodes
    has_vb0 = vlasov.fields.has_B0
    is_f2d = (ND <= 2)

    AMReX.each_fab(vlasov.fields.Ex[L]) do mfi, vbx, ex_arr
        ey_arr = AMReX.array4(vlasov.fields.Ey[L], mfi)
        ez_arr = AMReX.array4(vlasov.fields.Ez[L], mfi)
        bx_arr = AMReX.array4(vlasov.fields.Bx[L], mfi)
        by_arr = AMReX.array4(vlasov.fields.By[L], mfi)
        bz_arr = AMReX.array4(vlasov.fields.Bz[L], mfi)
        b0x_arr = has_vb0 ? AMReX.array4(vlasov.fields.B0x[L], mfi) : bx_arr
        b0y_arr = has_vb0 ? AMReX.array4(vlasov.fields.B0y[L], mfi) : by_arr
        b0z_arr = has_vb0 ? AMReX.array4(vlasov.fields.B0z[L], mfi) : bz_arr
        ux_arr = AMReX.array4(vlasov.fields.ux[L], mfi)
        uy_arr = AMReX.array4(vlasov.fields.uy[L], mfi)
        uz_arr = AMReX.array4(vlasov.fields.uz[L], mfi)
        cs_arr = AMReX.iarray4(cs, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        @inbounds for k in rz, j in ry, i in rx
            kc = is_f2d ? 0 : k
            if !overwrite_all && Bit.is_kinetic_active(cs_arr[i, j, kc, 1])
                continue
            end
            for c in 1:nn
                ux = ux_arr[i, j, k, c]; uy = uy_arr[i, j, k, c]; uz = uz_arr[i, j, k, c]
                bx = bx_arr[i, j, k, c] + (has_vb0 ? b0x_arr[i, j, k, c] : 0.0)
                by = by_arr[i, j, k, c] + (has_vb0 ? b0y_arr[i, j, k, c] : 0.0)
                bz = bz_arr[i, j, k, c] + (has_vb0 ? b0z_arr[i, j, k, c] : 0.0)
                ex_arr[i, j, k, c] = -(uy * bz - uz * by)
                ey_arr[i, j, k, c] = -(uz * bx - ux * bz)
                ez_arr[i, j, k, c] = -(ux * by - uy * bx)
            end
        end
    end
    geom = AMReX.geometry(vgrid, lev)
    for mf in (vlasov.fields.Ex[L], vlasov.fields.Ey[L], vlasov.fields.Ez[L])
        fill_field_ghosts!(mf, geom, vgrid.P, Val(ND); is_periodic = vgrid.is_periodic)
    end
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{<:FluidSolver, <:BoltzXSimulation},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    )
    @timeit sim.timer "sync_fluid_to_boltzx!" begin
        fluid = sim.primary
        vlasov = sim.secondary
        tf = Float64(t_frac)
        nlev = n_levels(fluid.grid)
        fill_ghost_cells!(fluid, fluid.time)
        for lev in 0:(nlev - 1)
            _fill_boltzx_B_from_fluid_lev!(fluid, vlasov, sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all)
            _fill_boltzx_moments_from_fluid_lev!(fluid, vlasov, sim.snapshot, sim.unit_bridge, sim.config, lev, tf, overwrite_all)
            if overwrite_all || !isempty(sim.region.shapes)
                compute_ohm_electric_field!(
                    vlasov.fields, vlasov.basis_f64, vlasov.grid, lev;
                    Te = vlasov.Te, gamma_e = vlasov.gamma_e, electron_model = vlasov.electron_model,
                    electron_mass = vlasov.electron_mass, nu_en = vlasov.nu_en, un = vlasov.un,
                    eta = vlasov.eta, n_floor = vlasov.n_floor,
                )
                !overwrite_all && _pin_boltzx_E_from_fluid_lev!(fluid, vlasov, lev, false)
            end
        end
    end
    return sim
end

function _fill_boltzx_seed_arrays!(
        state::MhdBoltzXAdapterState,
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    nlev = n_levels(fgrid)
    _ensure_boltzx_buffers!(state, vgrid, vlasov.fields.n_nodes)
    if fgrid.is_gpu
        _gpu_fill_boltzx_seed_arrays!(
            state, fluid, vlasov, snapshot, bridge, cfg, lev, t_frac,
        )
        return nothing
    end
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snapshot.state_t0[L] : src_u1
    P = vgrid.P
    xi = vlasov.basis_f64.ξ
    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_P = bridge.s_P
    te_ti = cfg.Te_Ti_ratio
    is_f2d = (ND <= 2)

    @inline function _vth_cell(rho, p)
        rho_v = max(1.0e-30, rho * s_rho)
        pi_v = _mhd_pi_value(p, Eq, te_ti) * s_P
        return sqrt(max(1.0e-12, pi_v / rho_v))
    end

    AMReX.each_fab(state.seed_n[L]) do mfi, vbx, n_arr
        ux_arr = AMReX.array4(state.seed_ux[L], mfi)
        uy_arr = AMReX.array4(state.seed_uy[L], mfi)
        uz_arr = AMReX.array4(state.seed_uz[L], mfi)
        vt_arr = AMReX.array4(state.seed_vth[L], mfi)
        u1_arr = AMReX.array4(src_u1, mfi)
        u0_arr = AMReX.array4(src_u0, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        ix_lo, ix_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
        iy_lo, iy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
        iz_lo, iz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

        @inbounds for k in rz, j in ry, i in rx
            kc = is_f2d ? 0 : k
            rho_c, ux_c, uy_c, uz_c, _, _, _, p_c, _ = _bv_prim(u0_arr, u1_arr, i, j, kc, t_frac, has_snap, Eq)
            n_v = rho_c * s_rho
            vx_v = ux_c * s_v; vy_v = uy_c * s_v; vz_v = uz_c * s_v
            vt_v = _vth_cell(rho_c, p_c)

            sx_n = 0.0; sx_ux = 0.0; sx_uy = 0.0; sx_uz = 0.0; sx_vt = 0.0
            sy_n = 0.0; sy_ux = 0.0; sy_uy = 0.0; sy_uz = 0.0; sy_vt = 0.0
            sz_n = 0.0; sz_ux = 0.0; sz_uy = 0.0; sz_uz = 0.0; sz_vt = 0.0
            if ix_hi > ix_lo
                rm, uxm, uym, uzm, _, _, _, pm, _ = _bv_prim(u0_arr, u1_arr, max(i - 1, ix_lo), j, kc, t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, _ = _bv_prim(u0_arr, u1_arr, min(i + 1, ix_hi), j, kc, t_frac, has_snap, Eq)
                sx_n = _tvd_grad_x(n_v, rm * s_rho, rp * s_rho)
                sx_ux = _tvd_grad_x(vx_v, uxm * s_v, uxp * s_v)
                sx_uy = _tvd_grad_x(vy_v, uym * s_v, uyp * s_v)
                sx_uz = _tvd_grad_x(vz_v, uzm * s_v, uzp * s_v)
                sx_vt = _tvd_grad_x(vt_v, _vth_cell(rm, pm), _vth_cell(rp, pp))
            end
            if ND >= 2 && iy_hi > iy_lo
                rm, uxm, uym, uzm, _, _, _, pm, _ = _bv_prim(u0_arr, u1_arr, i, max(j - 1, iy_lo), kc, t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, _ = _bv_prim(u0_arr, u1_arr, i, min(j + 1, iy_hi), kc, t_frac, has_snap, Eq)
                sy_n = _tvd_grad_x(n_v, rm * s_rho, rp * s_rho)
                sy_ux = _tvd_grad_x(vx_v, uxm * s_v, uxp * s_v)
                sy_uy = _tvd_grad_x(vy_v, uym * s_v, uyp * s_v)
                sy_uz = _tvd_grad_x(vz_v, uzm * s_v, uzp * s_v)
                sy_vt = _tvd_grad_x(vt_v, _vth_cell(rm, pm), _vth_cell(rp, pp))
            end
            if ND == 3 && iz_hi > iz_lo
                rm, uxm, uym, uzm, _, _, _, pm, _ = _bv_prim(u0_arr, u1_arr, i, j, max(kc - 1, iz_lo), t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, _ = _bv_prim(u0_arr, u1_arr, i, j, min(kc + 1, iz_hi), t_frac, has_snap, Eq)
                sz_n = _tvd_grad_x(n_v, rm * s_rho, rp * s_rho)
                sz_ux = _tvd_grad_x(vx_v, uxm * s_v, uxp * s_v)
                sz_uy = _tvd_grad_x(vy_v, uym * s_v, uyp * s_v)
                sz_uz = _tvd_grad_x(vz_v, uzm * s_v, uzp * s_v)
                sz_vt = _tvd_grad_x(vt_v, _vth_cell(rm, pm), _vth_cell(rp, pp))
            end
            if ND == 1
                _fill_cell_nodes_1d!(n_arr, i, j, k, P, xi, n_v, sx_n)
                _fill_cell_nodes_1d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux)
                _fill_cell_nodes_1d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy)
                _fill_cell_nodes_1d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz)
                _fill_cell_nodes_1d!(vt_arr, i, j, k, P, xi, vt_v, sx_vt)
            elseif ND == 2
                _fill_cell_nodes_2d!(n_arr, i, j, k, P, xi, n_v, sx_n, sy_n)
                _fill_cell_nodes_2d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux, sy_ux)
                _fill_cell_nodes_2d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy, sy_uy)
                _fill_cell_nodes_2d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz, sy_uz)
                _fill_cell_nodes_2d!(vt_arr, i, j, k, P, xi, vt_v, sx_vt, sy_vt)
            else
                _fill_cell_nodes_3d!(n_arr, i, j, k, P, xi, n_v, sx_n, sy_n, sz_n)
                _fill_cell_nodes_3d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux, sy_ux, sz_ux)
                _fill_cell_nodes_3d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy, sy_uy, sz_uy)
                _fill_cell_nodes_3d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz, sy_uz, sz_uz)
                _fill_cell_nodes_3d!(vt_arr, i, j, k, P, xi, vt_v, sx_vt, sy_vt, sz_vt)
            end
        end
    end
    return nothing
end

@inline function _bv_species_prim(
        u0, u1, i::Int, j::Int, k::Int, t_frac::Float64, has_snap::Bool,
        s_idx::Int, sp_mass::Float64, n_spec::Int, sum_mass::Float64, te_ti::Float64,
        s_rho::Float64, s_v::Float64, s_P::Float64, ::Type{Eq},
    ) where {Eq}
    if Eq <: MultiIonEq && s_idx <= nfluid(Eq)
        rho_f = max(1.0e-30, _bv_val(u0, u1, i, j, k, iFluidRho(Eq, s_idx), t_frac, has_snap))
        inv_rf = inv(rho_f)
        ux_f = _bv_val(u0, u1, i, j, k, iFluidMx(Eq, s_idx), t_frac, has_snap) * inv_rf
        uy_f = _bv_val(u0, u1, i, j, k, iFluidMy(Eq, s_idx), t_frac, has_snap) * inv_rf
        uz_f = _bv_val(u0, u1, i, j, k, iFluidMz(Eq, s_idx), t_frac, has_snap) * inv_rf
        p_f = max(0.0, _bv_val(u0, u1, i, j, k, iFluidP(Eq, s_idx), t_frac, has_snap))
        n_v = (rho_f * s_rho) / max(1.0e-30, sp_mass)
        vt_v = sqrt(max(1.0e-12, (p_f * s_P) / max(1.0e-30, rho_f * s_rho)))
        return n_v, ux_f * s_v, uy_f * s_v, uz_f * s_v, vt_v
    end
    rho_c, ux_c, uy_c, uz_c, _, _, _, p_c, _ = _bv_prim(u0, u1, i, j, k, t_frac, has_snap, Eq)
    n_v = (rho_c * s_rho) / max(1.0e-30, sum_mass)
    pi_v = _mhd_pi_value(p_c, Eq, te_ti) * s_P
    n_tot = max(1.0e-30, n_spec * n_v)
    vt_v = sqrt(max(1.0e-12, pi_v / (n_tot * max(1.0e-30, sp_mass))))
    return n_v, ux_c * s_v, uy_c * s_v, uz_c * s_v, vt_v
end

function _fill_boltzx_species_seed_arrays!(
        state::MhdBoltzXAdapterState,
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        s_idx::Int,
        sp_mass::Float64,
        n_spec::Int,
        sum_mass::Float64,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    nlev = n_levels(fgrid)
    _ensure_boltzx_buffers!(state, vgrid, vlasov.fields.n_nodes)
    if fgrid.is_gpu
        _gpu_fill_boltzx_species_seed_arrays!(
            state, fluid, vlasov, snapshot, bridge, cfg, lev, t_frac,
            s_idx, sp_mass, n_spec, sum_mass,
        )
        return nothing
    end
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snapshot.state_t0[L] : src_u1
    P = vgrid.P
    xi = vlasov.basis_f64.ξ
    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_P = bridge.s_P
    te_ti = cfg.Te_Ti_ratio
    is_f2d = (ND <= 2)

    AMReX.each_fab(state.seed_n[L]) do mfi, vbx, n_arr
        ux_arr = AMReX.array4(state.seed_ux[L], mfi)
        uy_arr = AMReX.array4(state.seed_uy[L], mfi)
        uz_arr = AMReX.array4(state.seed_uz[L], mfi)
        vt_arr = AMReX.array4(state.seed_vth[L], mfi)
        u1_arr = AMReX.array4(src_u1, mfi)
        u0_arr = AMReX.array4(src_u0, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        ix_lo, ix_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
        iy_lo, iy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
        iz_lo, iz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

        @inbounds for k in rz, j in ry, i in rx
            kc = is_f2d ? 0 : k
            n_v, vx_v, vy_v, vz_v, vt_v = _bv_species_prim(
                u0_arr, u1_arr, i, j, kc, t_frac, has_snap,
                s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq,
            )

            sx_n = 0.0; sx_ux = 0.0; sx_uy = 0.0; sx_uz = 0.0; sx_vt = 0.0
            sy_n = 0.0; sy_ux = 0.0; sy_uy = 0.0; sy_uz = 0.0; sy_vt = 0.0
            sz_n = 0.0; sz_ux = 0.0; sz_uy = 0.0; sz_uz = 0.0; sz_vt = 0.0
            if ix_hi > ix_lo
                nm, uxm, uym, uzm, vtm = _bv_species_prim(
                    u0_arr, u1_arr, max(i - 1, ix_lo), j, kc, t_frac, has_snap,
                    s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq,
                )
                np, uxp, uyp, uzp, vtp = _bv_species_prim(
                    u0_arr, u1_arr, min(i + 1, ix_hi), j, kc, t_frac, has_snap,
                    s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq,
                )
                sx_n = _tvd_grad_x(n_v, nm, np)
                sx_ux = _tvd_grad_x(vx_v, uxm, uxp)
                sx_uy = _tvd_grad_x(vy_v, uym, uyp)
                sx_uz = _tvd_grad_x(vz_v, uzm, uzp)
                sx_vt = _tvd_grad_x(vt_v, vtm, vtp)
            end
            if ND >= 2 && iy_hi > iy_lo
                nm, uxm, uym, uzm, vtm = _bv_species_prim(
                    u0_arr, u1_arr, i, max(j - 1, iy_lo), kc, t_frac, has_snap,
                    s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq,
                )
                np, uxp, uyp, uzp, vtp = _bv_species_prim(
                    u0_arr, u1_arr, i, min(j + 1, iy_hi), kc, t_frac, has_snap,
                    s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq,
                )
                sy_n = _tvd_grad_x(n_v, nm, np)
                sy_ux = _tvd_grad_x(vx_v, uxm, uxp)
                sy_uy = _tvd_grad_x(vy_v, uym, uyp)
                sy_uz = _tvd_grad_x(vz_v, uzm, uzp)
                sy_vt = _tvd_grad_x(vt_v, vtm, vtp)
            end
            if ND == 3 && iz_hi > iz_lo
                nm, uxm, uym, uzm, vtm = _bv_species_prim(
                    u0_arr, u1_arr, i, j, max(kc - 1, iz_lo), t_frac, has_snap,
                    s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq,
                )
                np, uxp, uyp, uzp, vtp = _bv_species_prim(
                    u0_arr, u1_arr, i, j, min(kc + 1, iz_hi), t_frac, has_snap,
                    s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq,
                )
                sz_n = _tvd_grad_x(n_v, nm, np)
                sz_ux = _tvd_grad_x(vx_v, uxm, uxp)
                sz_uy = _tvd_grad_x(vy_v, uym, uyp)
                sz_uz = _tvd_grad_x(vz_v, uzm, uzp)
                sz_vt = _tvd_grad_x(vt_v, vtm, vtp)
            end
            if ND == 1
                _fill_cell_nodes_1d!(n_arr, i, j, k, P, xi, n_v, sx_n)
                _fill_cell_nodes_1d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux)
                _fill_cell_nodes_1d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy)
                _fill_cell_nodes_1d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz)
                _fill_cell_nodes_1d!(vt_arr, i, j, k, P, xi, vt_v, sx_vt)
            elseif ND == 2
                _fill_cell_nodes_2d!(n_arr, i, j, k, P, xi, n_v, sx_n, sy_n)
                _fill_cell_nodes_2d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux, sy_ux)
                _fill_cell_nodes_2d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy, sy_uy)
                _fill_cell_nodes_2d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz, sy_uz)
                _fill_cell_nodes_2d!(vt_arr, i, j, k, P, xi, vt_v, sx_vt, sy_vt)
            else
                _fill_cell_nodes_3d!(n_arr, i, j, k, P, xi, n_v, sx_n, sy_n, sz_n)
                _fill_cell_nodes_3d!(ux_arr, i, j, k, P, xi, vx_v, sx_ux, sy_ux, sz_ux)
                _fill_cell_nodes_3d!(uy_arr, i, j, k, P, xi, vy_v, sx_uy, sy_uy, sz_uy)
                _fill_cell_nodes_3d!(uz_arr, i, j, k, P, xi, vz_v, sx_uz, sy_uz, sz_uz)
                _fill_cell_nodes_3d!(vt_arr, i, j, k, P, xi, vt_v, sx_vt, sy_vt, sz_vt)
            end
        end
    end
    return nothing
end

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{<:FluidSolver, <:BoltzXSimulation},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    )
    fluid = sim.primary
    vlasov = sim.secondary
    state = sim.adapter_state
    tf = Float64(t_frac)
    nlev = n_levels(vlasov.grid)
    ms = vlasov.multispecies
    pred = if mode === :init
        if isempty(sim.region.shapes)
            _ -> true
        else
            st -> Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)
        end
    elseif mode === :buffer
        st -> !Bit.is_kinetic_active(st) && Bit.is_kinetic_buffer(st)
    elseif mode === :newly_active
        st -> Bit.is_kinetic_active(st)
    else
        throw(ArgumentError("Unknown state sync mode $(repr(mode))."))
    end

    fill_ghost_cells!(fluid, fluid.time)
    for lev in 0:(nlev - 1)
        L = lev + 1
        cs = fluid.grid.cell_status[L]
        if ms !== nothing
            nspec = length(ms.species)
            sum_mass = sum(sp -> sp.mass, ms.species)
            for s in 1:nspec
                _fill_boltzx_species_seed_arrays!(
                    state, fluid, vlasov, sim.snapshot, sim.unit_bridge, sim.config, lev, tf,
                    s, ms.species[s].mass, nspec, sum_mass,
                )
                set_cells_maxwellian!(
                    ms.phases[s][L], vlasov.basis_x, vlasov.basis_v, vlasov.grid,
                    state.seed_n[L], state.seed_ux[L], state.seed_uy[L], state.seed_uz[L], state.seed_vth[L],
                    cs, pred; f_thresh = vlasov.f_spawn,
                )
            end
            compute_multispecies_moments!(vlasov.fields, ms, vlasov.basis_v, vlasov.grid, lev; n_floor = vlasov.n_floor)
        else
            _fill_boltzx_seed_arrays!(state, fluid, vlasov, sim.snapshot, sim.unit_bridge, sim.config, lev, tf)
            set_cells_maxwellian!(
                vlasov.phase[L], vlasov.basis_x, vlasov.basis_v, vlasov.grid,
                state.seed_n[L], state.seed_ux[L], state.seed_uy[L], state.seed_uz[L], state.seed_vth[L],
                cs, pred; f_thresh = vlasov.f_spawn,
            )
            compute_moments!(vlasov.fields, vlasov.phase[L], vlasov.basis_v, vlasov.grid; n_floor = vlasov.n_floor)
        end
    end
    return sim
end

# ------------------------------------------------------------------------------
# BoltzX Substep & CFL
# ------------------------------------------------------------------------------

function compute_kinetic_dt(sim::CoupledSimulation{<:FluidSolver, <:BoltzXSimulation})::Float64
    return compute_vlasov_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:FluidSolver, <:BoltzXSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    fluid = sim.primary
    vlasov = sim.secondary
    snap = sim.snapshot
    cfg = sim.config
    bridge = sim.unit_bridge
    dt_k = Float64(dt_kin)

    if isempty(sim.region.shapes)
        step!(vlasov; dt = dt_k)
        return sim
    end

    t_start_sub = vlasov.t
    span = snap.valid ? (snap.t1 - snap.t0) : 0.0
    sub_span = span > 1.0e-30 ? (dt_k * bridge.inv_t) / span : 1.0

    macro_frac_fn(t_abs) = snap.valid && cfg.time_interp_mhd ?
        clamp(Float64(t_frac) - (1.0 - clamp((t_abs - t_start_sub) / max(dt_k, 1.0e-30), 0.0, 1.0)) * sub_span, 0.0, 1.0) :
        1.0

    pre_ohm = lev -> _fill_boltzx_moments_from_fluid_lev!(
        fluid, vlasov, snap, bridge, cfg, lev, Float64(t_frac), false,
    )
    post_ohm = lev -> begin
        mf = Float64(t_frac)
        _fill_boltzx_B_from_fluid_lev!(fluid, vlasov, snap, bridge, cfg, lev, mf, false)
        _pin_boltzx_E_from_fluid_lev!(fluid, vlasov, lev, false)
        return nothing
    end
    pin_phase = sim.region.buffer_width > 0.0 ?
        (t_stage -> sync_fluid_to_kinetic_state!(sim, macro_frac_fn(t_stage); mode = :buffer)) :
        nothing

    step!(vlasov; dt = dt_k, pre_ohm_fn = pre_ohm, post_ohm_fn = post_ohm, pin_phase_fn = pin_phase)
    return sim
end

# ------------------------------------------------------------------------------
# BoltzX -> Fluid Feedback
# ------------------------------------------------------------------------------

function _write_boltzx_fluid_cell!(
        u_arr, i::Int, j::Int, k::Int,
        rho::Float64, mx::Float64, my::Float64, mz::Float64,
        bx1::Float64, by1::Float64, bz1::Float64,
        p_ion::Float64, p_par::Float64, pe::Float64,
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
            u_arr[i, j, k, iPe(Eq)] = om * u_arr[i, j, k, iPe(Eq)] + eff_alpha * max(1.0e-12, pe)
            u_arr[i, j, k, iP(Eq)] = om * u_arr[i, j, k, iP(Eq)] + eff_alpha * max(1.0e-12, p_ion)
        else
            u_arr[i, j, k, iP(Eq)] = om * u_arr[i, j, k, iP(Eq)] + eff_alpha * max(1.0e-12, p_ion + pe)
        end
        if use_aniso(Eq)
            u_arr[i, j, k, iPpar(Eq)] = om * u_arr[i, j, k, iPpar(Eq)] + eff_alpha * max(1.0e-12, p_par)
        end
    end
    return nothing
end

function _write_boltzx_fluid_cell!(
        u_arr, i::Int, j::Int, k::Int,
        rho::Float64, mx::Float64, my::Float64, mz::Float64,
        bx1::Float64, by1::Float64, bz1::Float64,
        p_ion::Float64, p_par::Float64, pe::Float64,
        eff_alpha::Float64, ::Type{MultiIonEq{NF, UsePe}},
    ) where {NF, UsePe}
    Eq = MultiIonEq{NF, UsePe}
    om = 1.0 - eff_alpha
    _ = p_par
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
            u_arr[i, j, k, iFluidP(Eq, f)] = om * u_arr[i, j, k, iFluidP(Eq, f)] + eff_alpha * max(1.0e-12, w_f * p_ion)
        end
        u_arr[i, j, k, iBx(Eq)] = om * u_arr[i, j, k, iBx(Eq)] + eff_alpha * bx1
        u_arr[i, j, k, iBy(Eq)] = om * u_arr[i, j, k, iBy(Eq)] + eff_alpha * by1
        u_arr[i, j, k, iBz(Eq)] = om * u_arr[i, j, k, iBz(Eq)] + eff_alpha * bz1
        UsePe && (u_arr[i, j, k, iPe(Eq)] = om * u_arr[i, j, k, iPe(Eq)] + eff_alpha * max(1.0e-12, pe))
    end
    return nothing
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{<:FluidSolver{Eq}, <:BoltzXSimulation{ND}};
        alpha::Real = sim.config.feedback_alpha,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, ND}
    @timeit sim.timer "sync_boltzx_to_fluid!" begin
        fluid = sim.primary
        vlasov = sim.secondary
        state = sim.adapter_state
        fgrid = fluid.grid
        vgrid = vlasov.grid
        phys = fluid.phys
        nlev = n_levels(fgrid)
        _ensure_boltzx_buffers!(state, vgrid, vlasov.fields.n_nodes)
        w_gll = vlasov.basis_f64.w
        has_fb0 = has_b0(phys)
        has_vb0 = vlasov.fields.has_B0
        has_blend = sim.config.blend_width > 0.0 && length(sim.sdf_weights) == nlev
        bridge = sim.unit_bridge
        alpha_f = Float64(alpha)
        pe_eq = (vlasov.electron_model === :pe)
        is_adi = (vlasov.electron_model === :adiabatic)
        Te_v = vlasov.Te
        ge_v = vlasov.gamma_e

        for lev in active_coupling_levels(fgrid, sim.config)
            L = lev + 1
            compute_pressure_moments!(
                state.mom_rho[L], state.mom_mx[L], state.mom_my[L], state.mom_mz[L],
                state.mom_pxx[L], state.mom_pyy[L], state.mom_pzz[L],
                state.mom_pxy[L], state.mom_pxz[L], state.mom_pyz[L],
                vlasov, lev,
            )
            dst_u = fluid.state_new[L]
            cs = fgrid.cell_status[L]
            plo = AMReX.prob_lo(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)
            w_mf = has_blend ? sim.sdf_weights[L] : state.mom_rho[L]

            if fgrid.is_gpu
                _gpu_sync_boltzx_to_fluid_lev!(
                    fluid, vlasov, state, sim.sdf_weights, bridge, sim.config, lev, alpha_f,
                )
            else
                AMReX.each_fab(state.mom_rho[L]) do mfi, vbx, rho_arr
                    u_arr = AMReX.array4(dst_u, mfi)
                    cs_arr = AMReX.iarray4(cs, mfi)
                    mx_a = AMReX.array4(state.mom_mx[L], mfi)
                    my_a = AMReX.array4(state.mom_my[L], mfi)
                    mz_a = AMReX.array4(state.mom_mz[L], mfi)
                    pxx_a = AMReX.array4(state.mom_pxx[L], mfi)
                    pyy_a = AMReX.array4(state.mom_pyy[L], mfi)
                    pzz_a = AMReX.array4(state.mom_pzz[L], mfi)
                    pxy_a = AMReX.array4(state.mom_pxy[L], mfi)
                    pxz_a = AMReX.array4(state.mom_pxz[L], mfi)
                    pyz_a = AMReX.array4(state.mom_pyz[L], mfi)
                    bx_a = AMReX.array4(vlasov.fields.Bx[L], mfi)
                    by_a = AMReX.array4(vlasov.fields.By[L], mfi)
                    bz_a = AMReX.array4(vlasov.fields.Bz[L], mfi)
                    b0x_a = has_vb0 ? AMReX.array4(vlasov.fields.B0x[L], mfi) : bx_a
                    b0y_a = has_vb0 ? AMReX.array4(vlasov.fields.B0y[L], mfi) : by_a
                    b0z_a = has_vb0 ? AMReX.array4(vlasov.fields.B0z[L], mfi) : bz_a
                    ne_a = AMReX.array4(vlasov.fields.n[L], mfi)
                    pe_a = pe_eq ? AMReX.array4(vlasov.fields.Pe[L], mfi) : rho_arr
                    w_a = AMReX.array4(w_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)

                    @inbounds for k in rz, j in ry, i in rx
                        kc = ND <= 2 ? 0 : k
                        st = cs_arr[i, j, kc, 1]
                        (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue

                        rho_v = dg_gll_to_fv(rho_arr, i, j, k, w_gll, Val(ND))
                        rho_v > 1.0e-12 || continue
                        mx_v = dg_gll_to_fv(mx_a, i, j, k, w_gll, Val(ND))
                        my_v = dg_gll_to_fv(my_a, i, j, k, w_gll, Val(ND))
                        mz_v = dg_gll_to_fv(mz_a, i, j, k, w_gll, Val(ND))
                        pxx_v = dg_gll_to_fv(pxx_a, i, j, k, w_gll, Val(ND))
                        pyy_v = dg_gll_to_fv(pyy_a, i, j, k, w_gll, Val(ND))
                        pzz_v = dg_gll_to_fv(pzz_a, i, j, k, w_gll, Val(ND))
                        p_ion_v = max(0.0, (pxx_v + pyy_v + pzz_v) / 3.0)

                        bx_v = dg_gll_to_fv(bx_a, i, j, k, w_gll, Val(ND)) + (has_vb0 ? dg_gll_to_fv(b0x_a, i, j, k, w_gll, Val(ND)) : 0.0)
                        by_v = dg_gll_to_fv(by_a, i, j, k, w_gll, Val(ND)) + (has_vb0 ? dg_gll_to_fv(b0y_a, i, j, k, w_gll, Val(ND)) : 0.0)
                        bz_v = dg_gll_to_fv(bz_a, i, j, k, w_gll, Val(ND)) + (has_vb0 ? dg_gll_to_fv(b0z_a, i, j, k, w_gll, Val(ND)) : 0.0)

                        p_par_v = p_ion_v
                        if use_aniso(Eq)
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

                        ne_v = dg_gll_to_fv(ne_a, i, j, k, w_gll, Val(ND))
                        pe_v = pe_eq ? dg_gll_to_fv(pe_a, i, j, k, w_gll, Val(ND)) :
                            (Te_v > 0.0 ? (is_adi ? Te_v * max(ne_v, vlasov.n_floor)^ge_v : Te_v * max(ne_v, vlasov.n_floor)) : 0.0)

                        b0f = has_fb0 ? eval_b0(phys, cell_center(plo, dx, i, j, kc)...) : (0.0, 0.0, 0.0)
                        eff_alpha = has_blend ? alpha_f * w_a[i, j, kc, 1] : alpha_f
                        eff_alpha > 0.0 || continue

                        inv_m = bridge.inv_rho * bridge.inv_v
                        _write_boltzx_fluid_cell!(
                            u_arr, i, j, kc,
                            rho_v * bridge.inv_rho, mx_v * inv_m, my_v * inv_m, mz_v * inv_m,
                            bx_v * bridge.inv_B - b0f[1], by_v * bridge.inv_B - b0f[2], bz_v * bridge.inv_B - b0f[3],
                            p_ion_v * bridge.inv_P, p_par_v * bridge.inv_P, pe_v * bridge.inv_P,
                            eff_alpha, Eq,
                        )
                    end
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

function _synced_boltzx_vecs(f::DGHybridFields)
    return (f.Bx, f.By, f.Bz, f.psi, f.Ex, f.Ey, f.Ez, f.n, f.ux, f.uy, f.uz, f.Pe, f.Pe_par, f.Pe_perp)
end

function _prepare_regrid_secondary_snapshot!(
        sim::CoupledSimulation{<:FluidSolver, <:BoltzXSimulation},
    )
    vlasov = sim.secondary
    vgrid = vlasov.grid
    state = sim.adapter_state
    old_nlev = n_levels(vgrid)
    ms = vlasov.multispecies
    phase_lists = ms !== nothing ? ms.phases : (vlasov.phase,)
    synced = _synced_boltzx_vecs(vlasov.fields)

    if sim.config.preserve_kinetic_on_regrid && old_nlev >= 1
        for lev in (old_nlev - 1):-1:1
            for fv in synced
                average_down_dg_fields!(fv[lev], fv[lev + 1], vlasov.basis_f64, vgrid, lev - 1)
            end
            for pl in phase_lists
                average_down_dg_vlasov!(pl[lev], pl[lev + 1], vlasov.basis_x, vgrid)
            end
        end
        state.old_bas = [AMReX.box_array(vgrid, l) for l in 0:(old_nlev - 1)]
        state.old_dms = [AMReX.dist_map(vgrid, l) for l in 0:(old_nlev - 1)]
        state.old_fields = [[fv[l + 1] for fv in synced] for l in 1:(old_nlev - 1)]
        state.old_phases = [[pl[l + 1] for l in 1:(old_nlev - 1)] for pl in phase_lists]
        state.has_regrid_snap = true
    else
        state.has_regrid_snap = false
    end
    return nothing
end

function regrid_coupled!(
        sim::CoupledSimulation{<:FluidSolver, <:BoltzXSimulation},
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
        sim::CoupledSimulation{<:FluidSolver, <:BoltzXSimulation},
        time::Real = sim.time,
    )
    _ = time
    fluid = sim.primary
    vlasov = sim.secondary
    vgrid = vlasov.grid
    state = sim.adapter_state
    preserve = sim.config.preserve_kinetic_on_regrid && state.has_regrid_snap

    old_nlev = length(state.old_bas)
    old_c0_fields = AMReX.JlMultiFabAllocated[]
    old_c0_phases = Any[]
    # Note: level 0 stays intact ONLY if old_fields wasn't reallocated yet; capture level 0 before reallocate_fields!
    synced_before = _synced_boltzx_vecs(vlasov.fields)
    if preserve && length(synced_before[1]) >= 1
        old_c0_fields = [fv[1] for fv in synced_before]
        ms = vlasov.multispecies
        phase_lists_old = ms !== nothing ? ms.phases : (vlasov.phase,)
        old_c0_phases = [pl[1] for pl in phase_lists_old]
    end

    reallocate_fields!(vlasov)
    mark_coupling_region!(
        fluid.grid.cell_status, fluid.grid, sim.region;
        levels = active_coupling_levels(fluid.grid, sim.config),
    )

    if preserve && !isempty(old_c0_fields)
        nlev = n_levels(vgrid)
        synced = _synced_boltzx_vecs(vlasov.fields)
        ms = vlasov.multispecies
        phase_lists = ms !== nothing ? ms.phases : (vlasov.phase,)
        geom0 = AMReX.geometry(vgrid, 0)
        for (idx, fv) in enumerate(synced)
            AMReX.parallel_copy!(fv[1], old_c0_fields[idx], geom0; snghost = 0, dnghost = 0)
        end
        for (sp_idx, pl) in enumerate(phase_lists)
            copy_vlasov_overlap!(
                pl[1], old_c0_phases[sp_idx],
                AMReX.box_array(vgrid, 0), AMReX.dist_map(vgrid, 0),
                state.old_bas[1], state.old_dms[1], vgrid,
            )
        end
        for lev in 1:(nlev - 1)
            L = lev + 1
            geom_l = AMReX.geometry(vgrid, lev)
            new_ba = AMReX.box_array(vgrid, lev)
            new_dm = AMReX.dist_map(vgrid, lev)
            for (idx, fv) in enumerate(synced)
                prolongate_dg_fields!(fv[L], fv[L - 1], vlasov.basis_f64, vgrid, lev)
                if lev <= length(state.old_fields)
                    AMReX.parallel_copy!(fv[L], state.old_fields[lev][idx], geom_l; snghost = 0, dnghost = 0)
                end
            end
            for (sp_idx, pl) in enumerate(phase_lists)
                prolongate_vlasov_from_coarse!(pl[L], pl[L - 1], vlasov.basis_x, vgrid)
                if lev <= length(state.old_phases[sp_idx])
                    copy_vlasov_overlap!(
                        pl[L], state.old_phases[sp_idx][lev],
                        new_ba, new_dm, state.old_bas[lev + 1], state.old_dms[lev + 1], vgrid,
                    )
                end
            end
        end
    else
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
    end

    state.has_regrid_snap = false
    empty!(state.old_bas)
    empty!(state.old_dms)
    empty!(state.old_fields)
    empty!(state.old_phases)

    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = !preserve)
    return sim
end

function _save_secondary_checkpoint!(secondary::BoltzXSimulation, dir::AbstractString)
    return LingXiaoBoltzX.save_checkpoint(dir, secondary)
end

function _load_secondary_checkpoint!(secondary::BoltzXSimulation, dir::AbstractString)
    return LingXiaoBoltzX.load_checkpoint!(dir, secondary; restore_hierarchy = false)
end

end # module LingXiaoCouplingBoltzXExt
