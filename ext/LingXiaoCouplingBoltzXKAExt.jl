module LingXiaoCouplingBoltzXKAExt

using KernelAbstractions: KernelAbstractions, @index, @kernel
using AMReX: AMReX
using LingXiaoBase: Bit
using LingXiaoBoltzX: Simulation as BoltzXSimulation, fill_field_ghosts!
using LingXiaoFluid: LingXiaoFluid, FluidSolver, MultiIonEq, cell_center, eval_b0, has_b0, iBx, iBy, iBz,
    iFluidMx, iFluidMy, iFluidMz, iFluidP, iFluidRho, nfluid, use_aniso
using LingXiaoCoupling: LingXiaoCoupling, CouplingConfig, MhdTimeSnapshot, UnitBridge,
    _mhd_bulk_state, _mhd_pe_value, _mhd_pi_value, _write_fluid_feedback_cell!
import LingXiaoCoupling: _gpu_fill_boltzx_B_from_fluid_lev!,
    _gpu_fill_boltzx_moments_from_fluid_lev!, _gpu_fill_boltzx_seed_arrays!,
    _gpu_fill_boltzx_species_seed_arrays!, _gpu_pin_boltzx_E_from_fluid_lev!,
    _gpu_sync_boltzx_to_fluid_lev!

const KA = KernelAbstractions
const LC = LingXiaoCoupling
const LF = LingXiaoFluid
const _FT = AMReX.AMREX_REAL_TYPE

struct _GpuBridge{FT <: AbstractFloat}
    s_t::FT
    s_rho::FT
    s_v::FT
    s_P::FT
    s_B::FT
    s_E::FT
    s_J::FT
    inv_t::FT
    inv_rho::FT
    inv_v::FT
    inv_P::FT
    inv_B::FT
    inv_E::FT
    inv_J::FT
end

@inline function _gpu_bridge(::Type{FT}, b::UnitBridge)::_GpuBridge{FT} where {FT <: AbstractFloat}
    return _GpuBridge{FT}(
        FT(b.s_t), FT(b.s_rho), FT(b.s_v), FT(b.s_P), FT(b.s_B), FT(b.s_E), FT(b.s_J),
        FT(b.inv_t), FT(b.inv_rho), FT(b.inv_v), FT(b.inv_P), FT(b.inv_B), FT(b.inv_E), FT(b.inv_J),
    )
end

const _MF_DESC_CACHE = WeakKeyDict{Any, Any}()
const _B0_MF_CACHE = WeakKeyDict{Any, Any}()
const _IN_GPU_STREAM = Ref{Bool}(false)

function _get_desc(mf)
    if mf isa AMReX.JlMultiFabAllocated || mf isa AMReX.JliMultiFabAllocated
        cached = get(_MF_DESC_CACHE, mf, nothing)
        cached !== nothing && return cached::AMReX.BatchedMFDescriptor
        desc = AMReX.batched_mf_descriptor(mf)
        _MF_DESC_CACHE[mf] = desc
        return desc
    end
    return AMReX.batched_mf_descriptor(mf)
end

@inline function _with_ext_stream(f::F) where {F}
    if _IN_GPU_STREAM[]
        return f()
    end
    _IN_GPU_STREAM[] = true
    try
        return AMReX.with_julia_stream(f; sync_on_exit = true)
    finally
        _IN_GPU_STREAM[] = false
    end
end

@inline function _choose_wg(mx::Int, my::Int, mzf::Int; max_threads::Int = 128)::NTuple{3, Int}
    nx = clamp(mx, 1, 32)
    rem_y = max(1, max_threads ÷ nx)
    ny = clamp(my, 1, min(8, rem_y))
    nz = clamp(mzf, 1, max(1, max_threads ÷ (nx * ny)))
    return (nx, ny, nz)
end

@inline function _batched_cell_coords(I::Int, J::Int, K_fab::Int, max_nz::Int)
    fab_idx = (K_fab - 1) ÷ max_nz + 1
    k0 = (K_fab - 1) % max_nz
    return (fab_idx, I, J, k0)
end

@inline function _launch_batched!(kernel_fn, backend, desc::AMReX.BatchedMFDescriptor, args...)
    nfab = desc.n_fabs
    mx = Int(desc.max_valid_dims[1])
    my = Int(desc.max_valid_dims[2])
    mz = Int(desc.max_valid_dims[3])
    (nfab > 0 && mx > 0 && my > 0 && mz > 0) || return nothing
    wg = _choose_wg(mx, my, mz)
    kernel_fn(backend, wg)(args..., mz; ndrange = (mx, my, mz * nfab))
    return nothing
end

function _get_fluid_tabulated_b0_mf(fluid::FluidSolver, lev::Int)
    lvl_vec = get!(_B0_MF_CACHE, fluid) do
        Dict{Int, Tuple{AMReX.JlBoxArrayAllocated, AMReX.JlMultiFabAllocated}}()
    end
    fgrid = fluid.grid
    ba = AMReX.box_array(fgrid, lev)
    entry = get(lvl_vec, lev, nothing)
    if entry !== nothing && entry[1] == ba
        return entry[2]
    end
    dm = AMReX.dist_map(fgrid, lev)
    ng = Int32(fgrid.config.n_ghost)
    dev_mf = AMReX.MultiFab(ba, dm, 3, ng)
    pinned = AMReX.pinned_multifab(dev_mf)
    plo = AMReX.prob_lo(fgrid, lev)
    dx = AMReX.cell_size(fgrid, lev)
    phys = fluid.phys
    AMReX.each_fab(pinned; tiling = false) do _, _, arr
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        @inbounds for k in az, j in ay, i in ax
            xc, yc, zc = cell_center(plo, dx, i, j, k)
            b0 = eval_b0(phys, xc, yc, zc)
            arr[i, j, k, 1] = b0[1]
            arr[i, j, k, 2] = b0[2]
            arr[i, j, k, 3] = b0[3]
        end
    end
    AMReX.copy_mf_to_device!(dev_mf, pinned; nghost = ng, sync = true)
    lvl_vec[lev] = (ba, dev_mf)
    return dev_mf
end

@inline function _needs_tabulated_b0(phys)::Bool
    has_b0(phys) || return false
    !isbitstype(typeof(phys)) && return true
    if _FT !== Float64 && hasfield(typeof(phys), :b0_field) && getfield(phys, :b0_field) !== nothing
        return true
    end
    return false
end

function _device_b0_args(fluid::FluidSolver, lev::Int, fallback_mf)
    phys = fluid.phys
    if !has_b0(phys)
        return (false, false, LF._to_precision(_FT, phys), _get_desc(fallback_mf))
    elseif _needs_tabulated_b0(phys)
        tab_mf = _get_fluid_tabulated_b0_mf(fluid, lev)
        return (true, true, nothing, _get_desc(tab_mf))
    end
    return (true, false, LF._to_precision(_FT, phys), _get_desc(fallback_mf))
end

@inline function _eval_fluid_b0_dev(
        has_fb0::Bool,
        use_tab_b0::Bool,
        phys_dev::Ph,
        b0_tab_arr,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        i::Int,
        j::Int,
        k::Int,
    )::NTuple{3, FT} where {Ph, FT <: AbstractFloat}
    if !has_fb0
        return (zero(FT), zero(FT), zero(FT))
    elseif use_tab_b0 || phys_dev === nothing
        @inbounds return (
            FT(b0_tab_arr[i, j, k, 1]),
            FT(b0_tab_arr[i, j, k, 2]),
            FT(b0_tab_arr[i, j, k, 3]),
        )
    end
    xc, yc, zc = cell_center(plo, dx, i, j, k)
    b = eval_b0(phys_dev, xc, yc, zc)
    return (FT(b[1]), FT(b[2]), FT(b[3]))
end

@inline function _bv_val_dev(a0, a1, i::Int, j::Int, k::Int, c::Int, t::FT, has_snap::Bool)::FT where {FT <: AbstractFloat}
    return @inbounds has_snap ? ((one(FT) - t) * FT(a0[i, j, k, c]) + t * FT(a1[i, j, k, c])) : FT(a1[i, j, k, c])
end

@inline function _tvd_grad_x_dev(v_c::FT, v_m::FT, v_p::FT)::FT where {FT <: AbstractFloat}
    dl = v_c - v_m
    dr = v_p - v_c
    return (dl * dr > zero(FT)) ? (abs(dl) < abs(dr) ? dl : dr) : zero(FT)
end

@inline function _fill_cell_nodes_dev!(
        arr, i::Int, j::Int, k::Int, xi::NTuple{P, FT},
        v_c::FT, sx::FT, sy::FT, sz::FT, ::Val{1},
    ) where {P, FT <: AbstractFloat}
    half = FT(0.5)
    @inbounds for ax in 1:P
        arr[i, j, k, ax] = v_c + sx * (half * xi[ax])
    end
    return nothing
end

@inline function _fill_cell_nodes_dev!(
        arr, i::Int, j::Int, k::Int, xi::NTuple{P, FT},
        v_c::FT, sx::FT, sy::FT, sz::FT, ::Val{2},
    ) where {P, FT <: AbstractFloat}
    half = FT(0.5)
    s = 0
    @inbounds for ay in 1:P
        vy = v_c + sy * (half * xi[ay])
        for ax in 1:P
            s += 1
            arr[i, j, k, s] = vy + sx * (half * xi[ax])
        end
    end
    return nothing
end

@inline function _fill_cell_nodes_dev!(
        arr, i::Int, j::Int, k::Int, xi::NTuple{P, FT},
        v_c::FT, sx::FT, sy::FT, sz::FT, ::Val{3},
    ) where {P, FT <: AbstractFloat}
    half = FT(0.5)
    s = 0
    @inbounds for az in 1:P
        vz = v_c + sz * (half * xi[az])
        for ay in 1:P
            vyz = vz + sy * (half * xi[ay])
            for ax in 1:P
                s += 1
                arr[i, j, k, s] = vyz + sx * (half * xi[ax])
            end
        end
    end
    return nothing
end

@inline function _dg_gll_to_fv_dev(
        src_nodes, i::Int, j::Int, k::Int, w_tup::NTuple{P, FT}, ::Val{1},
    )::FT where {P, FT <: AbstractFloat}
    acc = zero(FT)
    @inbounds for ax in 1:P
        acc += w_tup[ax] * FT(src_nodes[i, j, k, ax])
    end
    return FT(0.5) * acc
end

@inline function _dg_gll_to_fv_dev(
        src_nodes, i::Int, j::Int, k::Int, w_tup::NTuple{P, FT}, ::Val{2},
    )::FT where {P, FT <: AbstractFloat}
    z0 = zero(FT)
    acc = z0
    s = 0
    @inbounds for ay in 1:P
        wy = w_tup[ay]
        row = z0
        for ax in 1:P
            s += 1
            row += w_tup[ax] * FT(src_nodes[i, j, k, s])
        end
        acc += wy * row
    end
    return FT(0.25) * acc
end

@inline function _dg_gll_to_fv_dev(
        src_nodes, i::Int, j::Int, k::Int, w_tup::NTuple{P, FT}, ::Val{3},
    )::FT where {P, FT <: AbstractFloat}
    z0 = zero(FT)
    acc = z0
    s = 0
    @inbounds for az in 1:P
        wz = w_tup[az]
        plane = z0
        for ay in 1:P
            wy = w_tup[ay]
            row = z0
            for ax in 1:P
                s += 1
                row += w_tup[ax] * FT(src_nodes[i, j, k, s])
            end
            plane += wy * row
        end
        acc += wz * plane
    end
    return FT(0.125) * acc
end

@kernel function _fill_boltzx_moments_kernel!(
        n_entries,
        ux_entries,
        uy_entries,
        uz_entries,
        pe_entries,
        u1_entries,
        u0_entries,
        cs_entries,
        xi::NTuple{P, FT},
        ::Type{Eq},
        ::Val{ND},
        s_rho::FT,
        s_v::FT,
        s_P::FT,
        te_ti::FT,
        t_frac::FT,
        has_snap::Bool,
        set_pe::Bool,
        overwrite_all::Bool,
        max_nz::Int,
    ) where {P, Eq, ND, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(I, J, K_fab, max_nz)
    e = n_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        kc = ND <= 2 ? 0 : k

        cs_arr = cs_entries[fab_idx].arr
        @inbounds active_cell = Bit.is_kinetic_active(cs_arr[i, j, kc, 1])
        if overwrite_all || !active_cell
            n_arr = e.arr
            ux_arr = ux_entries[fab_idx].arr
            uy_arr = uy_entries[fab_idx].arr
            uz_arr = uz_entries[fab_idx].arr
            pe_arr = pe_entries[fab_idx].arr
            u1_arr = u1_entries[fab_idx].arr
            u0_arr = u0_entries[fab_idx].arr

            ix_lo, ix_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
            iy_lo, iy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
            iz_lo, iz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

            rho_c, ux_c, uy_c, uz_c, _, _, _, p_c, pe_c = _mhd_bulk_state(u0_arr, u1_arr, i, j, kc, t_frac, has_snap, Eq)
            n_v = rho_c * s_rho
            vx_v = ux_c * s_v; vy_v = uy_c * s_v; vz_v = uz_c * s_v
            pe_v = _mhd_pe_value(p_c, pe_c, Eq, te_ti) * s_P

            z0 = zero(FT)
            sx_n = z0; sx_ux = z0; sx_uy = z0; sx_uz = z0; sx_pe = z0
            sy_n = z0; sy_ux = z0; sy_uy = z0; sy_uz = z0; sy_pe = z0
            sz_n = z0; sz_ux = z0; sz_uy = z0; sz_uz = z0; sz_pe = z0

            if ix_hi > ix_lo
                rm, uxm, uym, uzm, _, _, _, pm, pem = _mhd_bulk_state(u0_arr, u1_arr, max(i - 1, ix_lo), j, kc, t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, pep = _mhd_bulk_state(u0_arr, u1_arr, min(i + 1, ix_hi), j, kc, t_frac, has_snap, Eq)
                sx_n = _tvd_grad_x_dev(n_v, rm * s_rho, rp * s_rho)
                sx_ux = _tvd_grad_x_dev(vx_v, uxm * s_v, uxp * s_v)
                sx_uy = _tvd_grad_x_dev(vy_v, uym * s_v, uyp * s_v)
                sx_uz = _tvd_grad_x_dev(vz_v, uzm * s_v, uzp * s_v)
                if set_pe
                    sx_pe = _tvd_grad_x_dev(pe_v, _mhd_pe_value(pm, pem, Eq, te_ti) * s_P, _mhd_pe_value(pp, pep, Eq, te_ti) * s_P)
                end
            end
            if ND >= 2 && iy_hi > iy_lo
                rm, uxm, uym, uzm, _, _, _, pm, pem = _mhd_bulk_state(u0_arr, u1_arr, i, max(j - 1, iy_lo), kc, t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, pep = _mhd_bulk_state(u0_arr, u1_arr, i, min(j + 1, iy_hi), kc, t_frac, has_snap, Eq)
                sy_n = _tvd_grad_x_dev(n_v, rm * s_rho, rp * s_rho)
                sy_ux = _tvd_grad_x_dev(vx_v, uxm * s_v, uxp * s_v)
                sy_uy = _tvd_grad_x_dev(vy_v, uym * s_v, uyp * s_v)
                sy_uz = _tvd_grad_x_dev(vz_v, uzm * s_v, uzp * s_v)
                if set_pe
                    sy_pe = _tvd_grad_x_dev(pe_v, _mhd_pe_value(pm, pem, Eq, te_ti) * s_P, _mhd_pe_value(pp, pep, Eq, te_ti) * s_P)
                end
            end
            if ND == 3 && iz_hi > iz_lo
                rm, uxm, uym, uzm, _, _, _, pm, pem = _mhd_bulk_state(u0_arr, u1_arr, i, j, max(kc - 1, iz_lo), t_frac, has_snap, Eq)
                rp, uxp, uyp, uzp, _, _, _, pp, pep = _mhd_bulk_state(u0_arr, u1_arr, i, j, min(kc + 1, iz_hi), t_frac, has_snap, Eq)
                sz_n = _tvd_grad_x_dev(n_v, rm * s_rho, rp * s_rho)
                sz_ux = _tvd_grad_x_dev(vx_v, uxm * s_v, uxp * s_v)
                sz_uy = _tvd_grad_x_dev(vy_v, uym * s_v, uyp * s_v)
                sz_uz = _tvd_grad_x_dev(vz_v, uzm * s_v, uzp * s_v)
                if set_pe
                    sz_pe = _tvd_grad_x_dev(pe_v, _mhd_pe_value(pm, pem, Eq, te_ti) * s_P, _mhd_pe_value(pp, pep, Eq, te_ti) * s_P)
                end
            end
            _fill_cell_nodes_dev!(n_arr, i, j, k, xi, n_v, sx_n, sy_n, sz_n, Val(ND))
            _fill_cell_nodes_dev!(ux_arr, i, j, k, xi, vx_v, sx_ux, sy_ux, sz_ux, Val(ND))
            _fill_cell_nodes_dev!(uy_arr, i, j, k, xi, vy_v, sx_uy, sy_uy, sz_uy, Val(ND))
            _fill_cell_nodes_dev!(uz_arr, i, j, k, xi, vz_v, sx_uz, sy_uz, sz_uz, Val(ND))
            set_pe && _fill_cell_nodes_dev!(pe_arr, i, j, k, xi, pe_v, sx_pe, sy_pe, sz_pe, Val(ND))
        end
    end
end

function _gpu_fill_boltzx_moments_from_fluid_lev!(
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    )::Nothing where {Eq, ND}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    nlev = AMReX.n_levels(fgrid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snapshot.state_t0[L] : src_u1
    cs = fgrid.cell_status[L]
    P = vgrid.P
    xi_tup = ntuple(q -> _FT(vlasov.basis_f64.ξ[q]), Val(P))
    set_pe = (vlasov.electron_model === :pe)

    d_n = _get_desc(vlasov.fields.n[L])
    d_n.n_fabs == 0 && return nothing
    d_ux = _get_desc(vlasov.fields.ux[L])
    d_uy = _get_desc(vlasov.fields.uy[L])
    d_uz = _get_desc(vlasov.fields.uz[L])
    d_pe = set_pe ? _get_desc(vlasov.fields.Pe[L]) : d_n
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    d_cs = _get_desc(cs)
    backend = KA.get_backend(d_n.entries)
    geom = AMReX.geometry(vgrid, lev)

    _with_ext_stream() do
        _launch_batched!(
            _fill_boltzx_moments_kernel!, backend, d_n,
            d_n.entries, d_ux.entries, d_uy.entries, d_uz.entries, d_pe.entries,
            d_u1.entries, d_u0.entries, d_cs.entries,
            xi_tup, Eq, Val(ND),
            _FT(bridge.s_rho), _FT(bridge.s_v), _FT(bridge.s_P), _FT(cfg.Te_Ti_ratio),
            _FT(t_frac), has_snap, set_pe, overwrite_all,
        )
        for mf in (vlasov.fields.n[L], vlasov.fields.ux[L], vlasov.fields.uy[L], vlasov.fields.uz[L])
            fill_field_ghosts!(mf, geom, P, Val(ND); is_periodic = vgrid.is_periodic)
        end
        if set_pe
            fill_field_ghosts!(vlasov.fields.Pe[L], geom, P, Val(ND); is_periodic = vgrid.is_periodic)
        end
    end
    return nothing
end

@inline function _boltzx_totB_dev(
        u0_arr, u1_arr, ii::Int, jj::Int, kk::Int, ::Type{Eq},
        t_frac::FT, has_snap::Bool, has_fb0::Bool, use_tab_b0::Bool,
        phys_dev::Ph, b0_tab_arr, plo::NTuple{3, FT}, dx::NTuple{3, FT}, s_B::FT,
    ) where {Eq, Ph, FT <: AbstractFloat}
    bx = _bv_val_dev(u0_arr, u1_arr, ii, jj, kk, iBx(Eq), t_frac, has_snap)
    by = _bv_val_dev(u0_arr, u1_arr, ii, jj, kk, iBy(Eq), t_frac, has_snap)
    bz = _bv_val_dev(u0_arr, u1_arr, ii, jj, kk, iBz(Eq), t_frac, has_snap)
    if has_fb0
        b0 = _eval_fluid_b0_dev(true, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, ii, jj, kk)
        bx += b0[1]; by += b0[2]; bz += b0[3]
    end
    return (bx * s_B, by * s_B, bz * s_B)
end

@kernel function _fill_boltzx_B_kernel!(
        bx_entries,
        by_entries,
        bz_entries,
        b0x_entries,
        b0y_entries,
        b0z_entries,
        u1_entries,
        u0_entries,
        cs_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::Ph,
        xi::NTuple{P, FT},
        ::Type{Eq},
        ::Val{ND},
        s_B::FT,
        t_frac::FT,
        has_snap::Bool,
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_vb0::Bool,
        overwrite_all::Bool,
        max_nz::Int,
    ) where {Ph, P, Eq, ND, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(I, J, K_fab, max_nz)
    e = bx_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        kc = ND <= 2 ? 0 : k

        cs_arr = cs_entries[fab_idx].arr
        @inbounds active_cell = Bit.is_kinetic_active(cs_arr[i, j, kc, 1])
        if overwrite_all || !active_cell
            bx_arr = e.arr
            by_arr = by_entries[fab_idx].arr
            bz_arr = bz_entries[fab_idx].arr
            b0x_arr = b0x_entries[fab_idx].arr
            b0y_arr = b0y_entries[fab_idx].arr
            b0z_arr = b0z_entries[fab_idx].arr
            u1_arr = u1_entries[fab_idx].arr
            u0_arr = u0_entries[fab_idx].arr
            b0_tab_arr = b0_tab_entries[fab_idx].arr

            ix_lo, ix_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
            iy_lo, iy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
            iz_lo, iz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

            bx_c, by_c, bz_c = _boltzx_totB_dev(
                u0_arr, u1_arr, i, j, kc, Eq, t_frac, has_snap, has_fb0, use_tab_b0,
                phys_dev, b0_tab_arr, plo, dx, s_B,
            )
            z0 = zero(FT)
            sx_bx = z0; sx_by = z0; sx_bz = z0
            sy_bx = z0; sy_by = z0; sy_bz = z0
            sz_bx = z0; sz_by = z0; sz_bz = z0
            if ix_hi > ix_lo
                bxm, bym, bzm = _boltzx_totB_dev(u0_arr, u1_arr, max(i - 1, ix_lo), j, kc, Eq, t_frac, has_snap, has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, s_B)
                bxp, byp, bzp = _boltzx_totB_dev(u0_arr, u1_arr, min(i + 1, ix_hi), j, kc, Eq, t_frac, has_snap, has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, s_B)
                sx_bx = _tvd_grad_x_dev(bx_c, bxm, bxp)
                sx_by = _tvd_grad_x_dev(by_c, bym, byp)
                sx_bz = _tvd_grad_x_dev(bz_c, bzm, bzp)
            end
            if ND >= 2 && iy_hi > iy_lo
                bxm, bym, bzm = _boltzx_totB_dev(u0_arr, u1_arr, i, max(j - 1, iy_lo), kc, Eq, t_frac, has_snap, has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, s_B)
                bxp, byp, bzp = _boltzx_totB_dev(u0_arr, u1_arr, i, min(j + 1, iy_hi), kc, Eq, t_frac, has_snap, has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, s_B)
                sy_bx = _tvd_grad_x_dev(bx_c, bxm, bxp)
                sy_by = _tvd_grad_x_dev(by_c, bym, byp)
                sy_bz = _tvd_grad_x_dev(bz_c, bzm, bzp)
            end
            if ND == 3 && iz_hi > iz_lo
                bxm, bym, bzm = _boltzx_totB_dev(u0_arr, u1_arr, i, j, max(kc - 1, iz_lo), Eq, t_frac, has_snap, has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, s_B)
                bxp, byp, bzp = _boltzx_totB_dev(u0_arr, u1_arr, i, j, min(kc + 1, iz_hi), Eq, t_frac, has_snap, has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, s_B)
                sz_bx = _tvd_grad_x_dev(bx_c, bxm, bxp)
                sz_by = _tvd_grad_x_dev(by_c, bym, byp)
                sz_bz = _tvd_grad_x_dev(bz_c, bzm, bzp)
            end

            _fill_cell_nodes_dev!(bx_arr, i, j, k, xi, bx_c, sx_bx, sy_bx, sz_bx, Val(ND))
            _fill_cell_nodes_dev!(by_arr, i, j, k, xi, by_c, sx_by, sy_by, sz_by, Val(ND))
            _fill_cell_nodes_dev!(bz_arr, i, j, k, xi, bz_c, sx_bz, sy_bz, sz_bz, Val(ND))
            if has_vb0
                @inbounds for c in 1:(P^ND)
                    bx_arr[i, j, k, c] = FT(bx_arr[i, j, k, c]) - FT(b0x_arr[i, j, k, c])
                    by_arr[i, j, k, c] = FT(by_arr[i, j, k, c]) - FT(b0y_arr[i, j, k, c])
                    bz_arr[i, j, k, c] = FT(bz_arr[i, j, k, c]) - FT(b0z_arr[i, j, k, c])
                end
            end
        end
    end
end

function _gpu_fill_boltzx_B_from_fluid_lev!(
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    )::Nothing where {Eq, ND}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    nlev = AMReX.n_levels(fgrid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snapshot.state_t0[L] : src_u1
    cs = fgrid.cell_status[L]
    P = vgrid.P
    xi_tup = ntuple(q -> _FT(vlasov.basis_f64.ξ[q]), Val(P))
    has_vb0 = vlasov.fields.has_B0
    plo = _FT.(AMReX.prob_lo(fgrid, lev))
    dx = _FT.(AMReX.cell_size(fgrid, lev))

    d_bx = _get_desc(vlasov.fields.Bx[L])
    d_bx.n_fabs == 0 && return nothing
    d_by = _get_desc(vlasov.fields.By[L])
    d_bz = _get_desc(vlasov.fields.Bz[L])
    d_b0x = has_vb0 ? _get_desc(vlasov.fields.B0x[L]) : d_bx
    d_b0y = has_vb0 ? _get_desc(vlasov.fields.B0y[L]) : d_by
    d_b0z = has_vb0 ? _get_desc(vlasov.fields.B0z[L]) : d_bz
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    d_cs = _get_desc(cs)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, src_u1)
    backend = KA.get_backend(d_bx.entries)
    geom = AMReX.geometry(vgrid, lev)

    _with_ext_stream() do
        _launch_batched!(
            _fill_boltzx_B_kernel!, backend, d_bx,
            d_bx.entries, d_by.entries, d_bz.entries,
            d_b0x.entries, d_b0y.entries, d_b0z.entries,
            d_u1.entries, d_u0.entries, d_cs.entries, d_b0tab.entries,
            plo, dx, phys_dev, xi_tup, Eq, Val(ND),
            _FT(bridge.s_B), _FT(t_frac), has_snap, has_fb0, use_tab_b0, has_vb0, overwrite_all,
        )
        for mf in (vlasov.fields.Bx[L], vlasov.fields.By[L], vlasov.fields.Bz[L])
            fill_field_ghosts!(mf, geom, P, Val(ND); is_periodic = vgrid.is_periodic)
        end
    end
    return nothing
end

@kernel function _pin_boltzx_E_kernel!(
        ex_entries, ey_entries, ez_entries,
        bx_entries, by_entries, bz_entries,
        b0x_entries, b0y_entries, b0z_entries,
        ux_entries, uy_entries, uz_entries,
        cs_entries,
        ::Type{FT},
        nn::Int,
        has_vb0::Bool,
        is_f2d::Bool,
        overwrite_all::Bool,
        max_nz::Int,
    ) where {FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(I, J, K_fab, max_nz)
    e = ex_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        kc = is_f2d ? 0 : k

        cs_arr = cs_entries[fab_idx].arr
        @inbounds active_cell = Bit.is_kinetic_active(cs_arr[i, j, kc, 1])
        if overwrite_all || !active_cell
            ex_arr = e.arr
            ey_arr = ey_entries[fab_idx].arr
            ez_arr = ez_entries[fab_idx].arr
            bx_arr = bx_entries[fab_idx].arr
            by_arr = by_entries[fab_idx].arr
            bz_arr = bz_entries[fab_idx].arr
            b0x_arr = b0x_entries[fab_idx].arr
            b0y_arr = b0y_entries[fab_idx].arr
            b0z_arr = b0z_entries[fab_idx].arr
            ux_arr = ux_entries[fab_idx].arr
            uy_arr = uy_entries[fab_idx].arr
            uz_arr = uz_entries[fab_idx].arr
            z0 = zero(FT)
            @inbounds for c in 1:nn
                ux = FT(ux_arr[i, j, k, c]); uy = FT(uy_arr[i, j, k, c]); uz = FT(uz_arr[i, j, k, c])
                bx = FT(bx_arr[i, j, k, c]) + (has_vb0 ? FT(b0x_arr[i, j, k, c]) : z0)
                by = FT(by_arr[i, j, k, c]) + (has_vb0 ? FT(b0y_arr[i, j, k, c]) : z0)
                bz = FT(bz_arr[i, j, k, c]) + (has_vb0 ? FT(b0z_arr[i, j, k, c]) : z0)
                ex_arr[i, j, k, c] = -(uy * bz - uz * by)
                ey_arr[i, j, k, c] = -(uz * bx - ux * bz)
                ez_arr[i, j, k, c] = -(ux * by - uy * bx)
            end
        end
    end
end

function _gpu_pin_boltzx_E_from_fluid_lev!(
        fluid::FluidSolver,
        vlasov::BoltzXSimulation{ND},
        lev::Int,
        overwrite_all::Bool,
    )::Nothing where {ND}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    cs = fgrid.cell_status[L]
    nn = vlasov.fields.n_nodes
    has_vb0 = vlasov.fields.has_B0
    is_f2d = (ND <= 2)

    d_ex = _get_desc(vlasov.fields.Ex[L])
    d_ex.n_fabs == 0 && return nothing
    d_ey = _get_desc(vlasov.fields.Ey[L])
    d_ez = _get_desc(vlasov.fields.Ez[L])
    d_bx = _get_desc(vlasov.fields.Bx[L])
    d_by = _get_desc(vlasov.fields.By[L])
    d_bz = _get_desc(vlasov.fields.Bz[L])
    d_b0x = has_vb0 ? _get_desc(vlasov.fields.B0x[L]) : d_bx
    d_b0y = has_vb0 ? _get_desc(vlasov.fields.B0y[L]) : d_by
    d_b0z = has_vb0 ? _get_desc(vlasov.fields.B0z[L]) : d_bz
    d_ux = _get_desc(vlasov.fields.ux[L])
    d_uy = _get_desc(vlasov.fields.uy[L])
    d_uz = _get_desc(vlasov.fields.uz[L])
    d_cs = _get_desc(cs)
    backend = KA.get_backend(d_ex.entries)
    geom = AMReX.geometry(vgrid, lev)

    _with_ext_stream() do
        _launch_batched!(
            _pin_boltzx_E_kernel!, backend, d_ex,
            d_ex.entries, d_ey.entries, d_ez.entries,
            d_bx.entries, d_by.entries, d_bz.entries,
            d_b0x.entries, d_b0y.entries, d_b0z.entries,
            d_ux.entries, d_uy.entries, d_uz.entries, d_cs.entries,
            _FT, nn, has_vb0, is_f2d, overwrite_all,
        )
        for mf in (vlasov.fields.Ex[L], vlasov.fields.Ey[L], vlasov.fields.Ez[L])
            fill_field_ghosts!(mf, geom, vgrid.P, Val(ND); is_periodic = vgrid.is_periodic)
        end
    end
    return nothing
end

@inline function _vth_cell_dev(
        rho::FT, p::FT, ::Type{Eq},
        s_rho::FT, s_P::FT, te_ti::FT,
    )::FT where {Eq, FT <: AbstractFloat}
    rho_v = max(FT(1.0e-30), rho * s_rho)
    pi_v = _mhd_pi_value(p, Eq, te_ti) * s_P
    return sqrt(max(FT(1.0e-12), pi_v / rho_v))
end

@kernel function _fill_boltzx_seed_kernel!(
        n_entries, ux_entries, uy_entries, uz_entries, vt_entries,
        u1_entries, u0_entries,
        xi::NTuple{P, FT},
        ::Type{Eq},
        ::Val{ND},
        s_rho::FT, s_v::FT, s_P::FT, te_ti::FT,
        t_frac::FT, has_snap::Bool,
        max_nz::Int,
    ) where {P, Eq, ND, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(I, J, K_fab, max_nz)
    e = n_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        kc = ND <= 2 ? 0 : k

        n_arr = e.arr
        ux_arr = ux_entries[fab_idx].arr
        uy_arr = uy_entries[fab_idx].arr
        uz_arr = uz_entries[fab_idx].arr
        vt_arr = vt_entries[fab_idx].arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr

        ix_lo, ix_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
        iy_lo, iy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
        iz_lo, iz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

        rho_c, ux_c, uy_c, uz_c, _, _, _, p_c, _ = _mhd_bulk_state(u0_arr, u1_arr, i, j, kc, t_frac, has_snap, Eq)
        n_v = rho_c * s_rho
        vx_v = ux_c * s_v; vy_v = uy_c * s_v; vz_v = uz_c * s_v
        vt_v = _vth_cell_dev(rho_c, p_c, Eq, s_rho, s_P, te_ti)

        z0 = zero(FT)
        sx_n = z0; sx_ux = z0; sx_uy = z0; sx_uz = z0; sx_vt = z0
        sy_n = z0; sy_ux = z0; sy_uy = z0; sy_uz = z0; sy_vt = z0
        sz_n = z0; sz_ux = z0; sz_uy = z0; sz_uz = z0; sz_vt = z0
        if ix_hi > ix_lo
            rm, uxm, uym, uzm, _, _, _, pm, _ = _mhd_bulk_state(u0_arr, u1_arr, max(i - 1, ix_lo), j, kc, t_frac, has_snap, Eq)
            rp, uxp, uyp, uzp, _, _, _, pp, _ = _mhd_bulk_state(u0_arr, u1_arr, min(i + 1, ix_hi), j, kc, t_frac, has_snap, Eq)
            sx_n = _tvd_grad_x_dev(n_v, rm * s_rho, rp * s_rho)
            sx_ux = _tvd_grad_x_dev(vx_v, uxm * s_v, uxp * s_v)
            sx_uy = _tvd_grad_x_dev(vy_v, uym * s_v, uyp * s_v)
            sx_uz = _tvd_grad_x_dev(vz_v, uzm * s_v, uzp * s_v)
            sx_vt = _tvd_grad_x_dev(vt_v, _vth_cell_dev(rm, pm, Eq, s_rho, s_P, te_ti), _vth_cell_dev(rp, pp, Eq, s_rho, s_P, te_ti))
        end
        if ND >= 2 && iy_hi > iy_lo
            rm, uxm, uym, uzm, _, _, _, pm, _ = _mhd_bulk_state(u0_arr, u1_arr, i, max(j - 1, iy_lo), kc, t_frac, has_snap, Eq)
            rp, uxp, uyp, uzp, _, _, _, pp, _ = _mhd_bulk_state(u0_arr, u1_arr, i, min(j + 1, iy_hi), kc, t_frac, has_snap, Eq)
            sy_n = _tvd_grad_x_dev(n_v, rm * s_rho, rp * s_rho)
            sy_ux = _tvd_grad_x_dev(vx_v, uxm * s_v, uxp * s_v)
            sy_uy = _tvd_grad_x_dev(vy_v, uym * s_v, uyp * s_v)
            sy_uz = _tvd_grad_x_dev(vz_v, uzm * s_v, uzp * s_v)
            sy_vt = _tvd_grad_x_dev(vt_v, _vth_cell_dev(rm, pm, Eq, s_rho, s_P, te_ti), _vth_cell_dev(rp, pp, Eq, s_rho, s_P, te_ti))
        end
        if ND == 3 && iz_hi > iz_lo
            rm, uxm, uym, uzm, _, _, _, pm, _ = _mhd_bulk_state(u0_arr, u1_arr, i, j, max(kc - 1, iz_lo), t_frac, has_snap, Eq)
            rp, uxp, uyp, uzp, _, _, _, pp, _ = _mhd_bulk_state(u0_arr, u1_arr, i, j, min(kc + 1, iz_hi), t_frac, has_snap, Eq)
            sz_n = _tvd_grad_x_dev(n_v, rm * s_rho, rp * s_rho)
            sz_ux = _tvd_grad_x_dev(vx_v, uxm * s_v, uxp * s_v)
            sz_uy = _tvd_grad_x_dev(vy_v, uym * s_v, uyp * s_v)
            sz_uz = _tvd_grad_x_dev(vz_v, uzm * s_v, uzp * s_v)
            sz_vt = _tvd_grad_x_dev(vt_v, _vth_cell_dev(rm, pm, Eq, s_rho, s_P, te_ti), _vth_cell_dev(rp, pp, Eq, s_rho, s_P, te_ti))
        end
        _fill_cell_nodes_dev!(n_arr, i, j, k, xi, n_v, sx_n, sy_n, sz_n, Val(ND))
        _fill_cell_nodes_dev!(ux_arr, i, j, k, xi, vx_v, sx_ux, sy_ux, sz_ux, Val(ND))
        _fill_cell_nodes_dev!(uy_arr, i, j, k, xi, vy_v, sx_uy, sy_uy, sz_uy, Val(ND))
        _fill_cell_nodes_dev!(uz_arr, i, j, k, xi, vz_v, sx_uz, sy_uz, sz_uz, Val(ND))
        _fill_cell_nodes_dev!(vt_arr, i, j, k, xi, vt_v, sx_vt, sy_vt, sz_vt, Val(ND))
    end
end

function _gpu_fill_boltzx_seed_arrays!(
        state::BS,
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
    )::Nothing where {BS, Eq, ND}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    nlev = AMReX.n_levels(fgrid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snapshot.state_t0[L] : src_u1
    P = vgrid.P
    xi_tup = ntuple(q -> _FT(vlasov.basis_f64.ξ[q]), Val(P))

    d_n = _get_desc(state.seed_n[L])
    d_n.n_fabs == 0 && return nothing
    d_ux = _get_desc(state.seed_ux[L])
    d_uy = _get_desc(state.seed_uy[L])
    d_uz = _get_desc(state.seed_uz[L])
    d_vt = _get_desc(state.seed_vth[L])
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    backend = KA.get_backend(d_n.entries)

    _with_ext_stream() do
        _launch_batched!(
            _fill_boltzx_seed_kernel!, backend, d_n,
            d_n.entries, d_ux.entries, d_uy.entries, d_uz.entries, d_vt.entries,
            d_u1.entries, d_u0.entries,
            xi_tup, Eq, Val(ND),
            _FT(bridge.s_rho), _FT(bridge.s_v), _FT(bridge.s_P), _FT(cfg.Te_Ti_ratio), _FT(t_frac), has_snap,
        )
    end
    return nothing
end

@inline function _bv_species_prim_dev(
        u0, u1, i::Int, j::Int, k::Int, t_frac::FT, has_snap::Bool,
        s_idx::Int, sp_mass::FT, n_spec::Int, sum_mass::FT, te_ti::FT,
        s_rho::FT, s_v::FT, s_P::FT, ::Type{Eq},
    ) where {Eq, FT <: AbstractFloat}
    z0 = zero(FT)
    rmin = FT(1.0e-30)
    pmin = FT(1.0e-12)
    if Eq <: MultiIonEq && s_idx <= nfluid(Eq)
        rho_f = max(rmin, _bv_val_dev(u0, u1, i, j, k, iFluidRho(Eq, s_idx), t_frac, has_snap))
        inv_rf = inv(rho_f)
        ux_f = _bv_val_dev(u0, u1, i, j, k, iFluidMx(Eq, s_idx), t_frac, has_snap) * inv_rf
        uy_f = _bv_val_dev(u0, u1, i, j, k, iFluidMy(Eq, s_idx), t_frac, has_snap) * inv_rf
        uz_f = _bv_val_dev(u0, u1, i, j, k, iFluidMz(Eq, s_idx), t_frac, has_snap) * inv_rf
        p_f = max(z0, _bv_val_dev(u0, u1, i, j, k, iFluidP(Eq, s_idx), t_frac, has_snap))
        n_v = (rho_f * s_rho) / max(rmin, sp_mass)
        vt_v = sqrt(max(pmin, (p_f * s_P) / max(rmin, rho_f * s_rho)))
        return n_v, ux_f * s_v, uy_f * s_v, uz_f * s_v, vt_v
    end
    rho_c, ux_c, uy_c, uz_c, _, _, _, p_c, _ = _mhd_bulk_state(u0, u1, i, j, k, t_frac, has_snap, Eq)
    n_v = (rho_c * s_rho) / max(rmin, sum_mass)
    pi_v = _mhd_pi_value(p_c, Eq, te_ti) * s_P
    n_tot = max(rmin, FT(n_spec) * n_v)
    vt_v = sqrt(max(pmin, pi_v / (n_tot * max(rmin, sp_mass))))
    return n_v, ux_c * s_v, uy_c * s_v, uz_c * s_v, vt_v
end

@kernel function _fill_boltzx_species_seed_kernel!(
        n_entries, ux_entries, uy_entries, uz_entries, vt_entries,
        u1_entries, u0_entries,
        xi::NTuple{P, FT},
        ::Type{Eq},
        ::Val{ND},
        s_rho::FT, s_v::FT, s_P::FT, te_ti::FT,
        t_frac::FT, has_snap::Bool,
        s_idx::Int, sp_mass::FT, n_spec::Int, sum_mass::FT,
        max_nz::Int,
    ) where {P, Eq, ND, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(I, J, K_fab, max_nz)
    e = n_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        kc = ND <= 2 ? 0 : k

        n_arr = e.arr
        ux_arr = ux_entries[fab_idx].arr
        uy_arr = uy_entries[fab_idx].arr
        uz_arr = uz_entries[fab_idx].arr
        vt_arr = vt_entries[fab_idx].arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr

        ix_lo, ix_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
        iy_lo, iy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
        iz_lo, iz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

        n_v, vx_v, vy_v, vz_v, vt_v = _bv_species_prim_dev(
            u0_arr, u1_arr, i, j, kc, t_frac, has_snap,
            s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq,
        )

        z0 = zero(FT)
        sx_n = z0; sx_ux = z0; sx_uy = z0; sx_uz = z0; sx_vt = z0
        sy_n = z0; sy_ux = z0; sy_uy = z0; sy_uz = z0; sy_vt = z0
        sz_n = z0; sz_ux = z0; sz_uy = z0; sz_uz = z0; sz_vt = z0
        if ix_hi > ix_lo
            nm, uxm, uym, uzm, vtm = _bv_species_prim_dev(u0_arr, u1_arr, max(i - 1, ix_lo), j, kc, t_frac, has_snap, s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq)
            np, uxp, uyp, uzp, vtp = _bv_species_prim_dev(u0_arr, u1_arr, min(i + 1, ix_hi), j, kc, t_frac, has_snap, s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq)
            sx_n = _tvd_grad_x_dev(n_v, nm, np); sx_ux = _tvd_grad_x_dev(vx_v, uxm, uxp); sx_uy = _tvd_grad_x_dev(vy_v, uym, uyp); sx_uz = _tvd_grad_x_dev(vz_v, uzm, uzp); sx_vt = _tvd_grad_x_dev(vt_v, vtm, vtp)
        end
        if ND >= 2 && iy_hi > iy_lo
            nm, uxm, uym, uzm, vtm = _bv_species_prim_dev(u0_arr, u1_arr, i, max(j - 1, iy_lo), kc, t_frac, has_snap, s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq)
            np, uxp, uyp, uzp, vtp = _bv_species_prim_dev(u0_arr, u1_arr, i, min(j + 1, iy_hi), kc, t_frac, has_snap, s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq)
            sy_n = _tvd_grad_x_dev(n_v, nm, np); sy_ux = _tvd_grad_x_dev(vx_v, uxm, uxp); sy_uy = _tvd_grad_x_dev(vy_v, uym, uyp); sy_uz = _tvd_grad_x_dev(vz_v, uzm, uzp); sy_vt = _tvd_grad_x_dev(vt_v, vtm, vtp)
        end
        if ND == 3 && iz_hi > iz_lo
            nm, uxm, uym, uzm, vtm = _bv_species_prim_dev(u0_arr, u1_arr, i, j, max(kc - 1, iz_lo), t_frac, has_snap, s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq)
            np, uxp, uyp, uzp, vtp = _bv_species_prim_dev(u0_arr, u1_arr, i, j, min(kc + 1, iz_hi), t_frac, has_snap, s_idx, sp_mass, n_spec, sum_mass, te_ti, s_rho, s_v, s_P, Eq)
            sz_n = _tvd_grad_x_dev(n_v, nm, np); sz_ux = _tvd_grad_x_dev(vx_v, uxm, uxp); sz_uy = _tvd_grad_x_dev(vy_v, uym, uyp); sz_uz = _tvd_grad_x_dev(vz_v, uzm, uzp); sz_vt = _tvd_grad_x_dev(vt_v, vtm, vtp)
        end
        _fill_cell_nodes_dev!(n_arr, i, j, k, xi, n_v, sx_n, sy_n, sz_n, Val(ND))
        _fill_cell_nodes_dev!(ux_arr, i, j, k, xi, vx_v, sx_ux, sy_ux, sz_ux, Val(ND))
        _fill_cell_nodes_dev!(uy_arr, i, j, k, xi, vy_v, sx_uy, sy_uy, sz_uy, Val(ND))
        _fill_cell_nodes_dev!(uz_arr, i, j, k, xi, vz_v, sx_uz, sy_uz, sz_uz, Val(ND))
        _fill_cell_nodes_dev!(vt_arr, i, j, k, xi, vt_v, sx_vt, sy_vt, sz_vt, Val(ND))
    end
end

function _gpu_fill_boltzx_species_seed_arrays!(
        state::BS,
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
    )::Nothing where {BS, Eq, ND}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    nlev = AMReX.n_levels(fgrid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snapshot.state_t0[L] : src_u1
    P = vgrid.P
    xi_tup = ntuple(q -> _FT(vlasov.basis_f64.ξ[q]), Val(P))

    d_n = _get_desc(state.seed_n[L])
    d_n.n_fabs == 0 && return nothing
    d_ux = _get_desc(state.seed_ux[L])
    d_uy = _get_desc(state.seed_uy[L])
    d_uz = _get_desc(state.seed_uz[L])
    d_vt = _get_desc(state.seed_vth[L])
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    backend = KA.get_backend(d_n.entries)

    _with_ext_stream() do
        _launch_batched!(
            _fill_boltzx_species_seed_kernel!, backend, d_n,
            d_n.entries, d_ux.entries, d_uy.entries, d_uz.entries, d_vt.entries,
            d_u1.entries, d_u0.entries,
            xi_tup, Eq, Val(ND),
            _FT(bridge.s_rho), _FT(bridge.s_v), _FT(bridge.s_P), _FT(cfg.Te_Ti_ratio), _FT(t_frac), has_snap,
            s_idx, _FT(sp_mass), n_spec, _FT(sum_mass),
        )
    end
    return nothing
end

@kernel function _sync_boltzx_to_fluid_kernel!(
        u_entries,
        cs_entries,
        rho_entries, mx_entries, my_entries, mz_entries,
        pxx_entries, pyy_entries, pzz_entries,
        pxy_entries, pxz_entries, pyz_entries,
        bx_entries, by_entries, bz_entries,
        b0x_entries, b0y_entries, b0z_entries,
        ne_entries, pe_entries, w_entries, b0_tab_entries,
        w_gll::NTuple{P, FT},
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::Ph,
        ::Type{Eq},
        ::Val{ND},
        bridge::_GpuBridge{FT},
        alpha_f::FT,
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_vb0::Bool,
        has_blend::Bool,
        pe_eq::Bool,
        is_adi::Bool,
        Te_v::FT,
        ge_v::FT,
        n_floor_v::FT,
        max_nz::Int,
    ) where {P, Ph, Eq, ND, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(I, J, K_fab, max_nz)
    e = rho_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        kc = ND <= 2 ? 0 : k

        cs_arr = cs_entries[fab_idx].arr
        @inbounds st = cs_arr[i, j, kc, 1]
        if Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)
            z0 = zero(FT)
            inv3 = inv(FT(3))
            two = FT(2)
            rho_arr = e.arr
            rho_v = _dg_gll_to_fv_dev(rho_arr, i, j, k, w_gll, Val(ND))
            if rho_v > FT(1.0e-12)
                u_arr = u_entries[fab_idx].arr
                w_a = w_entries[fab_idx].arr
                @inbounds eff_alpha = has_blend ? alpha_f * FT(w_a[i, j, kc, 1]) : alpha_f
                if eff_alpha > z0
                    mx_v = _dg_gll_to_fv_dev(mx_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                    my_v = _dg_gll_to_fv_dev(my_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                    mz_v = _dg_gll_to_fv_dev(mz_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                    pxx_v = _dg_gll_to_fv_dev(pxx_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                    pyy_v = _dg_gll_to_fv_dev(pyy_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                    pzz_v = _dg_gll_to_fv_dev(pzz_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                    p_ion_v = max(z0, (pxx_v + pyy_v + pzz_v) * inv3)

                    bx_v = _dg_gll_to_fv_dev(bx_entries[fab_idx].arr, i, j, k, w_gll, Val(ND)) +
                        (has_vb0 ? _dg_gll_to_fv_dev(b0x_entries[fab_idx].arr, i, j, k, w_gll, Val(ND)) : z0)
                    by_v = _dg_gll_to_fv_dev(by_entries[fab_idx].arr, i, j, k, w_gll, Val(ND)) +
                        (has_vb0 ? _dg_gll_to_fv_dev(b0y_entries[fab_idx].arr, i, j, k, w_gll, Val(ND)) : z0)
                    bz_v = _dg_gll_to_fv_dev(bz_entries[fab_idx].arr, i, j, k, w_gll, Val(ND)) +
                        (has_vb0 ? _dg_gll_to_fv_dev(b0z_entries[fab_idx].arr, i, j, k, w_gll, Val(ND)) : z0)

                    p_par_v = p_ion_v
                    if use_aniso(Eq)
                        b2 = bx_v * bx_v + by_v * by_v + bz_v * bz_v
                        if b2 > FT(1.0e-24)
                            pxy_v = _dg_gll_to_fv_dev(pxy_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                            pxz_v = _dg_gll_to_fv_dev(pxz_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                            pyz_v = _dg_gll_to_fv_dev(pyz_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                            p_par_v = (
                                bx_v * bx_v * pxx_v + by_v * by_v * pyy_v + bz_v * bz_v * pzz_v +
                                    two * (bx_v * by_v * pxy_v + bx_v * bz_v * pxz_v + by_v * bz_v * pyz_v)
                            ) / b2
                        end
                    end

                    ne_v = _dg_gll_to_fv_dev(ne_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                    pe_v = pe_eq ? _dg_gll_to_fv_dev(pe_entries[fab_idx].arr, i, j, k, w_gll, Val(ND)) :
                        (Te_v > z0 ? (is_adi ? Te_v * max(ne_v, n_floor_v)^ge_v : Te_v * max(ne_v, n_floor_v)) : z0)

                    b0f = _eval_fluid_b0_dev(
                        has_fb0, use_tab_b0, phys_dev, b0_tab_entries[fab_idx].arr, plo, dx, i, j, kc,
                    )
                    inv_m = bridge.inv_rho * bridge.inv_v
                    _write_fluid_feedback_cell!(
                        u_arr, i, j, kc,
                        rho_v * bridge.inv_rho, mx_v * inv_m, my_v * inv_m, mz_v * inv_m,
                        bx_v * bridge.inv_B - b0f[1],
                        by_v * bridge.inv_B - b0f[2],
                        bz_v * bridge.inv_B - b0f[3],
                        p_ion_v * bridge.inv_P, p_par_v * bridge.inv_P, pe_v * bridge.inv_P,
                        eff_alpha, Eq,
                    )
                end
            end
        end
    end
end

function _gpu_sync_boltzx_to_fluid_lev!(
        fluid::FluidSolver{Eq},
        vlasov::BoltzXSimulation{ND},
        state::BS,
        sdf_weights::AbstractVector{<:AMReX.JlMultiFab},
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        alpha_f::Float64,
    )::Nothing where {Eq, ND, BS}
    L = lev + 1
    fgrid = fluid.grid
    vgrid = vlasov.grid
    nlev = AMReX.n_levels(fgrid)
    has_vb0 = vlasov.fields.has_B0
    has_blend = cfg.blend_width > 0.0 && length(sdf_weights) == nlev
    pe_eq = (vlasov.electron_model === :pe)
    is_adi = (vlasov.electron_model === :adiabatic)
    Te_v = _FT(vlasov.Te)
    ge_v = _FT(vlasov.gamma_e)
    n_floor_v = _FT(vlasov.n_floor)

    P = vgrid.P
    w_tup = ntuple(q -> _FT(vlasov.basis_f64.w[q]), Val(P))
    plo = _FT.(AMReX.prob_lo(fgrid, lev))
    dx = _FT.(AMReX.cell_size(fgrid, lev))

    dst_u = fluid.state_new[L]
    cs = fgrid.cell_status[L]
    w_mf = has_blend ? sdf_weights[L] : state.mom_rho[L]

    d_rho = _get_desc(state.mom_rho[L])
    d_rho.n_fabs == 0 && return nothing
    d_u = _get_desc(dst_u)
    d_cs = _get_desc(cs)
    d_mx = _get_desc(state.mom_mx[L])
    d_my = _get_desc(state.mom_my[L])
    d_mz = _get_desc(state.mom_mz[L])
    d_pxx = _get_desc(state.mom_pxx[L])
    d_pyy = _get_desc(state.mom_pyy[L])
    d_pzz = _get_desc(state.mom_pzz[L])
    d_pxy = _get_desc(state.mom_pxy[L])
    d_pxz = _get_desc(state.mom_pxz[L])
    d_pyz = _get_desc(state.mom_pyz[L])
    d_bx = _get_desc(vlasov.fields.Bx[L])
    d_by = _get_desc(vlasov.fields.By[L])
    d_bz = _get_desc(vlasov.fields.Bz[L])
    d_b0x = has_vb0 ? _get_desc(vlasov.fields.B0x[L]) : d_bx
    d_b0y = has_vb0 ? _get_desc(vlasov.fields.B0y[L]) : d_by
    d_b0z = has_vb0 ? _get_desc(vlasov.fields.B0z[L]) : d_bz
    d_ne = _get_desc(vlasov.fields.n[L])
    d_pe = pe_eq ? _get_desc(vlasov.fields.Pe[L]) : d_rho
    d_w = _get_desc(w_mf)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, state.mom_rho[L])
    backend = KA.get_backend(d_rho.entries)

    _with_ext_stream() do
        _launch_batched!(
            _sync_boltzx_to_fluid_kernel!, backend, d_rho,
            d_u.entries, d_cs.entries,
            d_rho.entries, d_mx.entries, d_my.entries, d_mz.entries,
            d_pxx.entries, d_pyy.entries, d_pzz.entries,
            d_pxy.entries, d_pxz.entries, d_pyz.entries,
            d_bx.entries, d_by.entries, d_bz.entries,
            d_b0x.entries, d_b0y.entries, d_b0z.entries,
            d_ne.entries, d_pe.entries, d_w.entries, d_b0tab.entries,
            w_tup, plo, dx, phys_dev, Eq, Val(ND), _gpu_bridge(_FT, bridge), _FT(alpha_f),
            has_fb0, use_tab_b0, has_vb0, has_blend, pe_eq, is_adi, Te_v, ge_v, n_floor_v,
        )
    end
    return nothing
end

end
