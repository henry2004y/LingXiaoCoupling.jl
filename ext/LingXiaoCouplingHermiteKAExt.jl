module LingXiaoCouplingHermiteKAExt

using KernelAbstractions: KernelAbstractions, @index, @kernel, @localmem, @synchronize
using AMReX: AMReX
using LingXiaoBase: Bit
using LingXiaoFluid: LingXiaoFluid, AbstractSingleFluidMhd, FluidSolver, MultiIonEq, cell_center,
    eval_b0, has_b0, iBx, iBy, iBz, iFluidMx, iFluidMy, iFluidMz, iFluidP, iFluidRho,
    iP, iPe, iPpar, iRho, iRhoUx, iRhoUy, iRhoUz, use_aniso, use_pe
using LingXiaoHermite: HermiteGrid, HermiteSimulation
using LingXiaoCoupling: LingXiaoCoupling, AbstractCoupledSimulation, CouplingConfig,
    CouplingRegion, MhdTimeSnapshot, UnitBridge, _mhd_bulk_state, _mhd_pe_value,
    _mhd_pi_value, _mhd_val
import LingXiaoCoupling: _gpu_auto_hermite_vth_max, _gpu_copy_species_C_overlap!,
    _gpu_fill_hermite_em_ghosts_from_fluid!, _gpu_fill_hermite_uncovered_traces!,
    _gpu_mask_hermite_rhs!, _gpu_sync_fluid_to_hermite_state!,
    _gpu_sync_hermite_to_fluid_lev!, _gpu_write_hermite_exterior_em_from_fluid!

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

function _gid_to_fab_map(mf)::Dict{Int, Int}
    raw = AMReX._collect_raw_fab_batch(mf)
    d = Dict{Int, Int}()
    sizehint!(d, length(raw))
    @inbounds for idx in eachindex(raw)
        d[Int(raw[idx].gid)] = idx
    end
    return d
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

@inline function _fluid_eb_cell_dev(
        u0_a, u1_a, phys_dev::Ph, b0_tab_arr, i::Int, j::Int, k::Int,
        plo::NTuple{3, FT}, dx::NTuple{3, FT},
        t_frac::FT, has_snap::Bool, has_fb0::Bool, use_tab_b0::Bool,
        bridge::_GpuBridge{FT}, ::Type{Eq},
    ) where {Ph, Eq, FT <: AbstractFloat}
    _, ux_M, uy_M, uz_M, _, _, _, _, _ = _mhd_bulk_state(u0_a, u1_a, i, j, k, t_frac, has_snap, Eq)
    bx_M = _mhd_val(u0_a, u1_a, i, j, k, iBx(Eq), t_frac, has_snap)
    by_M = _mhd_val(u0_a, u1_a, i, j, k, iBy(Eq), t_frac, has_snap)
    bz_M = _mhd_val(u0_a, u1_a, i, j, k, iBz(Eq), t_frac, has_snap)
    if has_fb0
        b0 = _eval_fluid_b0_dev(true, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, i, j, k)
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

@inline function _write_const_nodes_dev!(arr, i::Int, j::Int, k::Int, nn::Int, val::FT) where {FT <: AbstractFloat}
    @inbounds for s in 1:nn
        arr[i, j, k, s] = val
    end
    return nothing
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
# 1. Auto Thermal Speed Scan
# ------------------------------------------------------------------------------

@kernel function _auto_hermite_vth_max_kernel!(
        out_max,
        u1_entries,
        ::Type{Eq},
        s_rho::Float64,
        s_P::Float64,
        te_ti::Float64,
        mu::Float64,
    ) where {Eq}
    tid = @index(Local, Linear)
    fab_idx = @index(Group, Linear)
    sh = @localmem Float64 (256, 2)

    e = u1_entries[fab_idx]
    u1a = e.arr
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    lo_x = Int(e.valid_lo[1])
    lo_y = Int(e.valid_lo[2])
    lo_z = Int(e.valid_lo[3])
    ntot = nx * ny * nz
    mp1 = mu + 1.0

    vti_loc = 0.0
    vte_loc = 0.0
    idx0 = tid - 1
    while idx0 < ntot
        ix = idx0 % nx
        rem = idx0 ÷ nx
        iy = rem % ny
        iz = rem ÷ ny
        i = lo_x + ix
        j = lo_y + iy
        k = lo_z + iz
        rho_M, _, _, _, _, _, _, p_M, pe_M = _mhd_bulk_state(u1a, u1a, i, j, k, 1.0, false, Eq)
        rho_H = max(1.0e-30, rho_M * s_rho)
        n_H = rho_H / mp1
        pi_H = max(1.0e-12, _mhd_pi_value(p_M, Eq, te_ti) * s_P)
        pe_H = max(1.0e-12, _mhd_pe_value(p_M, pe_M, Eq, te_ti) * s_P)
        vti_loc = max(vti_loc, sqrt(pi_H / (mu * n_H)))
        vte_loc = max(vte_loc, sqrt(pe_H / n_H))
        idx0 += 256
    end

    @inbounds begin
        sh[tid, 1] = vti_loc
        sh[tid, 2] = vte_loc
    end
    @synchronize()

    stride = 128
    while stride >= 1
        if tid <= stride
            o = tid + stride
            @inbounds begin
                sh[o, 1] > sh[tid, 1] && (sh[tid, 1] = sh[o, 1])
                sh[o, 2] > sh[tid, 2] && (sh[tid, 2] = sh[o, 2])
            end
        end
        @synchronize()
        stride >>= 1
    end

    if tid == 1
        @inbounds begin
            out_max[1, fab_idx] = sh[1, 1]
            out_max[2, fab_idx] = sh[1, 2]
        end
    end
end

function _gpu_auto_hermite_vth_max(
        fluid::FluidSolver{Eq},
        coupling_level::Int,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        mass_ratio::Float64,
    )::NTuple{2, Float64} where {Eq}
    src = fluid.state_new[coupling_level + 1]
    d_u1 = _get_desc(src)
    d_u1.n_fabs == 0 && return (0.0, 0.0)
    backend = KA.get_backend(d_u1.entries)
    out_dev = KA.zeros(backend, Float64, 2, d_u1.n_fabs)
    _with_ext_stream() do
        _auto_hermite_vth_max_kernel!(backend, (256, 1))(
            out_dev, d_u1.entries, Eq, bridge.s_rho, bridge.s_P, cfg.Te_Ti_ratio, mass_ratio;
            ndrange = (256, d_u1.n_fabs),
        )
    end
    out_h = Array(out_dev)
    vti = 0.0
    vte = 0.0
    @inbounds for f in 1:(d_u1.n_fabs)
        out_h[1, f] > vti && (vti = out_h[1, f])
        out_h[2, f] > vte && (vte = out_h[2, f])
    end
    return (vti, vte)
end

# ------------------------------------------------------------------------------
# 2 & 3. EM Ghost Fill & Exterior EM Write
# ------------------------------------------------------------------------------

@kernel function _fill_hermite_em_ghosts_kernel!(
        ex_entries, ey_entries, ez_entries,
        bx_entries, by_entries, bz_entries,
        u1_entries, u0_entries, b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::Ph,
        ::Type{Eq},
        bridge::_GpuBridge{FT},
        t_frac::FT,
        has_snap::Bool,
        has_fb0::Bool,
        use_tab_b0::Bool,
        nn::Int,
        is_f2d::Bool,
        ::Val{ND},
        stride_z::Int,
    ) where {Ph, Eq, ND, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx = (K_fab - 1) ÷ stride_z + 1
    k0 = (K_fab - 1) % stride_z
    e = ex_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])

    ix = I - 1
    jy = ND >= 2 ? (J - 1) : J
    kz = ND == 3 ? k0 : (k0 + 1)

    in_x = 1 <= ix <= nx
    in_y = 1 <= jy <= ny
    in_z = 1 <= kz <= nz
    on_x_halo = (ix == 0 || ix == nx + 1) && in_y && in_z
    on_y_halo = (ND >= 2) && (jy == 0 || jy == ny + 1) && in_x && in_z
    on_z_halo = (ND == 3) && (kz == 0 || kz == nz + 1) && in_x && in_y

    if on_x_halo || on_y_halo || on_z_halo
        i = Int(e.valid_lo[1]) + ix - 1
        j = Int(e.valid_lo[2]) + jy - 1
        k = Int(e.valid_lo[3]) + kz - 1

        ex_a = e.arr
        ey_a = ey_entries[fab_idx].arr
        ez_a = ez_entries[fab_idx].arr
        bx_a = bx_entries[fab_idx].arr
        by_a = by_entries[fab_idx].arr
        bz_a = bz_entries[fab_idx].arr
        u1_a = u1_entries[fab_idx].arr
        u0_a = u0_entries[fab_idx].arr
        b0_tab_a = b0_tab_entries[fab_idx].arr

        ix_lo, ix_hi = first(axes(u1_a, 1)), last(axes(u1_a, 1))
        iy_lo, iy_hi = first(axes(u1_a, 2)), last(axes(u1_a, 2))
        iz_lo, iz_hi = first(axes(u1_a, 3)), last(axes(u1_a, 3))

        ic = clamp(i, ix_lo, ix_hi)
        jc = clamp(j, iy_lo, iy_hi)
        kc = is_f2d ? 0 : clamp(k, iz_lo, iz_hi)
        ex_v, ey_v, ez_v, bx_v, by_v, bz_v = _fluid_eb_cell_dev(
            u0_a, u1_a, phys_dev, b0_tab_a, ic, jc, kc, plo, dx,
            t_frac, has_snap, has_fb0, use_tab_b0, bridge, Eq,
        )
        _write_const_nodes_dev!(ex_a, i, j, k, nn, ex_v)
        _write_const_nodes_dev!(ey_a, i, j, k, nn, ey_v)
        _write_const_nodes_dev!(ez_a, i, j, k, nn, ez_v)
        _write_const_nodes_dev!(bx_a, i, j, k, nn, bx_v)
        _write_const_nodes_dev!(by_a, i, j, k, nn, by_v)
        _write_const_nodes_dev!(bz_a, i, j, k, nn, bz_v)
    end
end

function _gpu_fill_hermite_em_ghosts_from_fluid!(
        fields,
        hgrid::HermiteGrid{ND},
        fluid::FluidSolver{Eq},
        snap::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
    )::Nothing where {Eq, ND}
    lev = hgrid.coupling_level
    L = lev + 1
    fgrid = fluid.grid
    nlev = AMReX.n_levels(fgrid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snap.state_t0[L] : src_u1
    plo = _FT.(AMReX.prob_lo(fgrid, lev))
    dx = _FT.(AMReX.cell_size(fgrid, lev))
    nn = hgrid.P^ND
    is_f2d = (ND <= 2)

    d_ex = _get_desc(fields.Ex)
    d_ex.n_fabs == 0 && return nothing
    d_ey = _get_desc(fields.Ey)
    d_ez = _get_desc(fields.Ez)
    d_bx = _get_desc(fields.Bx)
    d_by = _get_desc(fields.By)
    d_bz = _get_desc(fields.Bz)
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, src_u1)
    backend = KA.get_backend(d_ex.entries)

    sx = Int(d_ex.max_valid_dims[1]) + 2
    sy = Int(d_ex.max_valid_dims[2]) + (ND >= 2 ? 2 : 0)
    sz = Int(d_ex.max_valid_dims[3]) + (ND == 3 ? 2 : 0)
    (sx > 0 && sy > 0 && sz > 0) || return nothing
    wg = _choose_wg(sx, sy, sz)

    _with_ext_stream() do
        _fill_hermite_em_ghosts_kernel!(backend, wg)(
            d_ex.entries, d_ey.entries, d_ez.entries,
            d_bx.entries, d_by.entries, d_bz.entries,
            d_u1.entries, d_u0.entries, d_b0tab.entries,
            plo, dx, phys_dev, Eq, _gpu_bridge(_FT, bridge), _FT(t_frac), has_snap, has_fb0, use_tab_b0,
            nn, is_f2d, Val(ND), sz;
            ndrange = (sx, sy, sz * d_ex.n_fabs),
        )
    end
    return nothing
end

@kernel function _write_hermite_exterior_em_kernel!(
        ex_entries, ey_entries, ez_entries,
        bx_entries, by_entries, bz_entries,
        u1_entries, u0_entries, cs_entries, b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::Ph,
        ::Type{Eq},
        bridge::_GpuBridge{FT},
        t_frac::FT,
        has_snap::Bool,
        has_fb0::Bool,
        use_tab_b0::Bool,
        overwrite_all::Bool,
        nn::Int,
        is_f2d::Bool,
        max_nz::Int,
    ) where {Ph, Eq, FT <: AbstractFloat}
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

        cs_a = cs_entries[fab_idx].arr
        @inbounds active_cell = Bit.is_kinetic_active(cs_a[i, j, kc, 1])
        if overwrite_all || !active_cell
            ex_a = e.arr
            ey_a = ey_entries[fab_idx].arr
            ez_a = ez_entries[fab_idx].arr
            bx_a = bx_entries[fab_idx].arr
            by_a = by_entries[fab_idx].arr
            bz_a = bz_entries[fab_idx].arr
            u1_a = u1_entries[fab_idx].arr
            u0_a = u0_entries[fab_idx].arr
            b0_tab_a = b0_tab_entries[fab_idx].arr

            ex_v, ey_v, ez_v, bx_v, by_v, bz_v = _fluid_eb_cell_dev(
                u0_a, u1_a, phys_dev, b0_tab_a, i, j, kc, plo, dx,
                t_frac, has_snap, has_fb0, use_tab_b0, bridge, Eq,
            )
            _write_const_nodes_dev!(ex_a, i, j, k, nn, ex_v)
            _write_const_nodes_dev!(ey_a, i, j, k, nn, ey_v)
            _write_const_nodes_dev!(ez_a, i, j, k, nn, ez_v)
            _write_const_nodes_dev!(bx_a, i, j, k, nn, bx_v)
            _write_const_nodes_dev!(by_a, i, j, k, nn, by_v)
            _write_const_nodes_dev!(bz_a, i, j, k, nn, bz_v)
        end
    end
end

function _gpu_write_hermite_exterior_em_from_fluid!(
        hermite::HermiteSimulation{ND},
        fluid::FluidSolver{Eq},
        snap::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        overwrite_all::Bool,
    )::Nothing where {Eq, ND}
    hgrid = hermite.grid
    lev = hgrid.coupling_level
    L = lev + 1
    fgrid = fluid.grid
    nlev = AMReX.n_levels(fgrid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snap.state_t0[L] : src_u1
    cs = fgrid.cell_status[L]
    plo = _FT.(AMReX.prob_lo(fgrid, lev))
    dx = _FT.(AMReX.cell_size(fgrid, lev))
    nn = hgrid.P^ND
    is_f2d = (ND <= 2)

    d_ex = _get_desc(hermite.fields.Ex)
    d_ex.n_fabs == 0 && return nothing
    d_ey = _get_desc(hermite.fields.Ey)
    d_ez = _get_desc(hermite.fields.Ez)
    d_bx = _get_desc(hermite.fields.Bx)
    d_by = _get_desc(hermite.fields.By)
    d_bz = _get_desc(hermite.fields.Bz)
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    d_cs = _get_desc(cs)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, src_u1)
    backend = KA.get_backend(d_ex.entries)

    _with_ext_stream() do
        _launch_batched!(
            _write_hermite_exterior_em_kernel!, backend, d_ex,
            d_ex.entries, d_ey.entries, d_ez.entries,
            d_bx.entries, d_by.entries, d_bz.entries,
            d_u1.entries, d_u0.entries, d_cs.entries, d_b0tab.entries,
            plo, dx, phys_dev, Eq, _gpu_bridge(_FT, bridge), _FT(t_frac), has_snap, has_fb0, use_tab_b0,
            overwrite_all, nn, is_f2d,
        )
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 4 & 5. Fluid -> Hermite Species C / Uncovered Traces
# ------------------------------------------------------------------------------

@inline function _curl_B_cell_M_dev(
        u0_a, u1_a, i::Int, j::Int, kc::Int,
        inv_2dx::NTuple{3, FT}, t_frac::FT, has_snap::Bool,
        ::Val{ND}, ::Type{Eq},
    ) where {ND, Eq, FT <: AbstractFloat}
    ix_lo, ix_hi = first(axes(u1_a, 1)), last(axes(u1_a, 1))
    iy_lo, iy_hi = first(axes(u1_a, 2)), last(axes(u1_a, 2))
    iz_lo, iz_hi = first(axes(u1_a, 3)), last(axes(u1_a, 3))
    k_s = ND <= 2 ? 0 : kc

    z0 = zero(FT)
    dby_dx = z0
    dbz_dx = z0
    if ix_hi > ix_lo
        im = max(i - 1, ix_lo)
        ip = min(i + 1, ix_hi)
        s_x = (ip > im) ? inv_2dx[1] : z0
        dby_dx = (_mhd_val(u0_a, u1_a, ip, j, k_s, iBy(Eq), t_frac, has_snap) -
                  _mhd_val(u0_a, u1_a, im, j, k_s, iBy(Eq), t_frac, has_snap)) * s_x
        dbz_dx = (_mhd_val(u0_a, u1_a, ip, j, k_s, iBz(Eq), t_frac, has_snap) -
                  _mhd_val(u0_a, u1_a, im, j, k_s, iBz(Eq), t_frac, has_snap)) * s_x
    end

    dbx_dy = z0
    dbz_dy = z0
    if ND >= 2 && iy_hi > iy_lo
        jm = max(j - 1, iy_lo)
        jp = min(j + 1, iy_hi)
        s_y = (jp > jm) ? inv_2dx[2] : z0
        dbx_dy = (_mhd_val(u0_a, u1_a, i, jp, k_s, iBx(Eq), t_frac, has_snap) -
                  _mhd_val(u0_a, u1_a, i, jm, k_s, iBx(Eq), t_frac, has_snap)) * s_y
        dbz_dy = (_mhd_val(u0_a, u1_a, i, jp, k_s, iBz(Eq), t_frac, has_snap) -
                  _mhd_val(u0_a, u1_a, i, jm, k_s, iBz(Eq), t_frac, has_snap)) * s_y
    end

    dbx_dz = z0
    dby_dz = z0
    if ND == 3 && iz_hi > iz_lo
        km = max(kc - 1, iz_lo)
        kp = min(kc + 1, iz_hi)
        s_z = (kp > km) ? inv_2dx[3] : z0
        dbx_dz = (_mhd_val(u0_a, u1_a, i, j, kp, iBx(Eq), t_frac, has_snap) -
                  _mhd_val(u0_a, u1_a, i, j, km, iBx(Eq), t_frac, has_snap)) * s_z
        dby_dz = (_mhd_val(u0_a, u1_a, i, j, kp, iBy(Eq), t_frac, has_snap) -
                  _mhd_val(u0_a, u1_a, i, j, km, iBy(Eq), t_frac, has_snap)) * s_z
    end
    return (dbz_dy - dby_dz, dbx_dz - dbz_dx, dby_dx - dbx_dy)
end

@inline function _species_maxwellian_params_dev(
        u0_a, u1_a, i::Int, j::Int, kc::Int,
        inv_2dx::NTuple{3, FT}, t_frac::FT, has_snap::Bool,
        bridge::_GpuBridge{FT}, te_ti::FT, wpe_wce::FT, mu::FT,
        qs::FT, ms::FT, ::Val{ND}, ::Type{Eq},
    ) where {ND, Eq, FT <: AbstractFloat}
    k_s = ND <= 2 ? 0 : kc
    rho_M, ux_M, uy_M, uz_M, _, _, _, p_M, pe_M = _mhd_bulk_state(u0_a, u1_a, i, j, k_s, t_frac, has_snap, Eq)
    jcx_M, jcy_M, jcz_M = _curl_B_cell_M_dev(u0_a, u1_a, i, j, kc, inv_2dx, t_frac, has_snap, Val(ND), Eq)

    o1 = one(FT)
    rmin = FT(1.0e-30)
    pmin = FT(1.0e-12)
    rho_H = max(rmin, rho_M * bridge.s_rho)
    n_H = rho_H / (mu + o1)
    jfac = bridge.s_B / (wpe_wce * max(n_H, rmin))
    ux_H = ux_M * bridge.s_v
    uy_H = uy_M * bridge.s_v
    uz_H = uz_M * bridge.s_v

    if qs > zero(FT)
        w_j = o1 / (mu + o1)
        vx = ux_H + w_j * jcx_M * jfac
        vy = uy_H + w_j * jcy_M * jfac
        vz = uz_H + w_j * jcz_M * jfac
        p_H = max(pmin, _mhd_pi_value(p_M, Eq, te_ti) * bridge.s_P)
    else
        w_j = -mu / (mu + o1)
        vx = ux_H + w_j * jcx_M * jfac
        vy = uy_H + w_j * jcy_M * jfac
        vz = uz_H + w_j * jcz_M * jfac
        p_H = max(pmin, _mhd_pe_value(p_M, pe_M, Eq, te_ti) * bridge.s_P)
    end
    vT = sqrt(max(pmin, p_H / max(ms * n_H, rmin)))
    return (n_H, vx, vy, vz, vT)
end

@inline function _hermite_step(c0::FT, c1::FT, k::Int, delta::FT, r2::FT)::FT where {FT <: AbstractFloat}
    two = FT(2)
    kp1 = FT(k + 1)
    return sqrt(two / kp1) * delta * c1 + sqrt(FT(k) / kp1) * r2 * c0
end

@inline function _write_maxwellian_block!(
        C, C0, ix::Int, jy::Int, kz::Int, nn::Int,
        Mx::Int, My::Int, Mz::Int,
        n_s::FT, vx::FT, vy::FT, vz::FT, vT::FT,
        ux_b::FT, uy_b::FT, uz_b::FT,
        ax::FT, ay::FT, az::FT,
        ::Type{FT},
    ) where {FT <: AbstractFloat}
    o1 = one(FT)
    two = FT(2)
    s2 = sqrt(two)
    dx = (vx - ux_b) / ax; r2x = (two * vT * vT) / (ax * ax) - o1; cx_base0 = o1 / ax; cx_base1 = s2 * dx * cx_base0
    dy = (vy - uy_b) / ay; r2y = (two * vT * vT) / (ay * ay) - o1; cy_base0 = o1 / ay; cy_base1 = s2 * dy * cy_base0
    dz = (vz - uz_b) / az; r2z = (two * vT * vT) / (az * az) - o1; cz_base0 = o1 / az; cz_base1 = s2 * dz * cz_base0

    cz0 = cz_base0
    cz1 = cz_base1
    for p in 1:Mz
        cz = if p == 1
            cz_base0
        elseif p == 2
            cz_base1
        else
            c_next = _hermite_step(cz0, cz1, p - 2, dz, r2z)
            cz0 = cz1
            cz1 = c_next
            c_next
        end
        cy0 = cy_base0
        cy1 = cy_base1
        for m in 1:My
            cy = if m == 1
                cy_base0
            elseif m == 2
                cy_base1
            else
                c_next = _hermite_step(cy0, cy1, m - 2, dy, r2y)
                cy0 = cy1
                cy1 = c_next
                c_next
            end
            d_pm = n_s * cz * cy
            cx0 = cx_base0
            cx1 = cx_base1
            for n in 1:Mx
                cx = if n == 1
                    cx_base0
                elseif n == 2
                    cx_base1
                else
                    c_next = _hermite_step(cx0, cx1, n - 2, dx, r2x)
                    cx0 = cx1
                    cx1 = c_next
                    c_next
                end
                val = FT(d_pm * cx)
                @inbounds for s in 1:nn
                    C[n, m, p, s, ix, jy, kz] = val
                    C0[n, m, p, s, ix, jy, kz] = val
                end
            end
        end
    end
    return nothing
end

@kernel function _sync_hermite_patch_kernel!(
        C, C0,
        u1_entries, u0_entries, cs_entries,
        fab_idx::Int,
        rx_lo::Int, ry_lo::Int, rz_lo::Int,
        nx::Int, ny::Int, nz::Int,
        nn::Int, Mx::Int, My::Int, Mz::Int,
        inv_2dx::NTuple{3, FT},
        t_frac::FT, has_snap::Bool,
        bridge::_GpuBridge{FT}, te_ti::FT, wpe_wce::FT, mu::FT,
        qs::FT, ms::FT,
        ux_b::FT, uy_b::FT, uz_b::FT,
        ax::FT, ay::FT, az::FT,
        pred_kind::Int,
        is_f2d::Bool,
        ::Val{ND},
        ::Type{Eq},
        ::Type{FT},
    ) where {ND, Eq, FT <: AbstractFloat}
    ix, jy, kz = @index(Global, NTuple)
    if ix <= nx && jy <= ny && kz <= nz
        ig = rx_lo + ix - 1
        jg = ry_lo + jy - 1
        kg = is_f2d ? 0 : (rz_lo + kz - 1)
        @inbounds st = cs_entries[fab_idx].arr[ig, jg, kg, 1]
        do_cell = pred_kind == 0 ? true :
                  pred_kind == 1 ? !Bit.is_kinetic_active(st) : Bit.is_kinetic_active(st)
        if do_cell
            @inbounds u1_a = u1_entries[fab_idx].arr
            @inbounds u0_a = u0_entries[fab_idx].arr
            n_s, vx, vy, vz, vT = _species_maxwellian_params_dev(
                u0_a, u1_a, ig, jg, kg, inv_2dx, t_frac, has_snap,
                bridge, te_ti, wpe_wce, mu, qs, ms, Val(ND), Eq,
            )
            _write_maxwellian_block!(
                C, C0, ix, jy, kz, nn, Mx, My, Mz,
                n_s, vx, vy, vz, vT, ux_b, uy_b, uz_b, ax, ay, az, FT,
            )
        end
    end
end

function _gpu_sync_fluid_to_hermite_state!(
        sim::CS,
        t_frac::Float64,
        mode::Symbol,
    )::Nothing where {CS <: AbstractCoupledSimulation}
    fluid = sim.primary
    hsim = sim.secondary
    hgrid = hsim.grid
    lev = hgrid.coupling_level
    L = lev + 1
    fgrid = fluid.grid
    nlev = AMReX.n_levels(fgrid)
    has_snap = sim.snapshot.valid && sim.config.time_interp_mhd && length(sim.snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? sim.snapshot.state_t0[L] : src_u1
    cs = fgrid.cell_status[L]
    ND = fgrid.ndim
    is_f2d = (ND <= 2)
    dx = AMReX.cell_size(fgrid, lev)
    inv_2dx = (0.5 / dx[1], 0.5 / dx[2], 0.5 / dx[3])
    te_ti = sim.config.Te_Ti_ratio
    wpe_wce = hsim.wpe_wce
    mu = _infer_hermite_mass_ratio(hsim)
    pred_kind = mode === :init ? 0 : (mode === :buffer ? 1 : (mode === :active ? 2 : throw(ArgumentError("Unknown state sync mode $(repr(mode))."))))
    Eq = typeof(fluid.phys).parameters[1]

    d_u1 = _get_desc(src_u1)
    d_u1.n_fabs == 0 && return nothing
    d_u0 = _get_desc(src_u0)
    d_cs = _get_desc(cs)
    gid_map = _gid_to_fab_map(src_u1)
    backend = KA.get_backend(d_u1.entries)

    _with_ext_stream() do
        for st in hsim.species_states
            sp = st.species
            Mx, My, Mz = sp.M
            qs = Float64(sp.q)
            ms = Float64(sp.m)
            ux_b, uy_b, uz_b = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
            ax, ay, az = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])
            for patch in st.patches
                fab_idx = gid_map[patch.grid_idx]
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                (nx > 0 && ny > 0 && nz > 0) || continue
                FT = eltype(patch.C)
                wg = _choose_wg(nx, ny, nz)
                _sync_hermite_patch_kernel!(backend, wg)(
                    patch.C, patch.C0, d_u1.entries, d_u0.entries, d_cs.entries,
                    fab_idx, first(patch.rx), first(patch.ry), first(patch.rz),
                    nx, ny, nz, patch.n_nodes, Mx, My, Mz, FT.(inv_2dx),
                    FT(t_frac), has_snap, _gpu_bridge(FT, sim.unit_bridge), FT(te_ti), FT(wpe_wce), FT(mu),
                    FT(qs), FT(ms), FT(ux_b), FT(uy_b), FT(uz_b), FT(ax), FT(ay), FT(az), pred_kind,
                    is_f2d, Val(ND), Eq, FT;
                    ndrange = (nx, ny, nz),
                )
            end
        end
    end
    return nothing
end

@kernel function _fill_uncovered_group_kernel!(
        nbr,
        t1_vec,
        t2_vec,
        u1_entries,
        u0_entries,
        fab_idx::Int,
        rx_lo::Int, rx_hi::Int,
        ry_lo::Int, ry_hi::Int,
        rz_lo::Int, rz_hi::Int,
        axis::Int,
        is_hi::Bool,
        nf::Int,
        Mx::Int, My::Int, Mz::Int,
        inv_2dx::NTuple{3, FT},
        t_frac::FT, has_snap::Bool,
        bridge::_GpuBridge{FT}, te_ti::FT, wpe_wce::FT, mu::FT,
        qs::FT, ms::FT,
        ux_b::FT, uy_b::FT, uz_b::FT,
        ax::FT, ay::FT, az::FT,
        is_f2d::Bool,
        ::Val{ND},
        ::Type{Eq},
        ::Type{FT},
        n_items::Int,
    ) where {ND, Eq, FT <: AbstractFloat}
    idx = @index(Global, Linear)
    if idx <= n_items
        @inbounds begin
            t1 = Int(t1_vec[idx])
            t2 = Int(t2_vec[idx])
            u1_a = u1_entries[fab_idx].arr
            u0_a = u0_entries[fab_idx].arr
        end
        ix_lo, ix_hi = first(axes(u1_a, 1)), last(axes(u1_a, 1))
        iy_lo, iy_hi = first(axes(u1_a, 2)), last(axes(u1_a, 2))
        iz_lo, iz_hi = first(axes(u1_a, 3)), last(axes(u1_a, 3))

        ig = if axis == 1
            clamp(is_hi ? (rx_hi + 1) : (rx_lo - 1), ix_lo, ix_hi)
        else
            clamp(rx_lo + t1 - 1, ix_lo, ix_hi)
        end
        jg = if axis == 2
            clamp(is_hi ? (ry_hi + 1) : (ry_lo - 1), iy_lo, iy_hi)
        elseif axis == 1
            clamp(ry_lo + t1 - 1, iy_lo, iy_hi)
        else
            clamp(ry_lo + t2 - 1, iy_lo, iy_hi)
        end
        kc = if axis == 3
            clamp(is_hi ? (rz_hi + 1) : (rz_lo - 1), iz_lo, iz_hi)
        else
            is_f2d ? 0 : clamp(rz_lo + t2 - 1, iz_lo, iz_hi)
        end

        n_s, vx, vy, vz, vT = _species_maxwellian_params_dev(
            u0_a, u1_a, ig, jg, kc, inv_2dx, t_frac, has_snap,
            bridge, te_ti, wpe_wce, mu, qs, ms, Val(ND), Eq,
        )

        o1 = one(FT)
        two = FT(2)
        s2 = sqrt(two)
        dx_v = (vx - ux_b) / ax; r2x = (two * vT * vT) / (ax * ax) - o1; cx_base0 = o1 / ax; cx_base1 = s2 * dx_v * cx_base0
        dy_v = (vy - uy_b) / ay; r2y = (two * vT * vT) / (ay * ay) - o1; cy_base0 = o1 / ay; cy_base1 = s2 * dy_v * cy_base0
        dz_v = (vz - uz_b) / az; r2z = (two * vT * vT) / (az * az) - o1; cz_base0 = o1 / az; cz_base1 = s2 * dz_v * cz_base0

        cz0 = cz_base0; cz1 = cz_base1
        for p in 1:Mz
            cz = p == 1 ? cz_base0 : (p == 2 ? cz_base1 : (c = _hermite_step(cz0, cz1, p - 2, dz_v, r2z); cz0 = cz1; cz1 = c; c))
            cy0 = cy_base0; cy1 = cy_base1
            for m in 1:My
                cy = m == 1 ? cy_base0 : (m == 2 ? cy_base1 : (c = _hermite_step(cy0, cy1, m - 2, dy_v, r2y); cy0 = cy1; cy1 = c; c))
                d_pm = n_s * cz * cy
                cx0 = cx_base0; cx1 = cx_base1
                for n in 1:Mx
                    cx = n == 1 ? cx_base0 : (n == 2 ? cx_base1 : (c = _hermite_step(cx0, cx1, n - 2, dx_v, r2x); cx0 = cx1; cx1 = c; c))
                    val = FT(d_pm * cx)
                    @inbounds for f in 1:nf
                        nbr[n, m, p, f, t1, t2] = val
                    end
                end
            end
        end
    end
end

function _gpu_fill_hermite_uncovered_traces!(
        sp_state::HS,
        hgrid::HermiteGrid{ND},
        fluid::FluidSolver{Eq},
        snap::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        wpe_wce::Float64,
        mu::Float64,
    )::Nothing where {HS, Eq, ND}
    isempty(sp_state.uncovered_faces) && return nothing
    lev = hgrid.coupling_level
    L = lev + 1
    fgrid = fluid.grid
    nlev = AMReX.n_levels(fgrid)
    has_snap = snap.valid && cfg.time_interp_mhd && length(snap.state_t0) == nlev
    src_u1 = fluid.state_new[L]
    src_u0 = has_snap ? snap.state_t0[L] : src_u1
    dx = AMReX.cell_size(fgrid, lev)
    inv_2dx = (0.5 / dx[1], 0.5 / dx[2], 0.5 / dx[3])
    te_ti = cfg.Te_Ti_ratio
    is_f2d = (ND <= 2)

    sp = sp_state.species
    Mx, My, Mz = sp.M
    qs = Float64(sp.q)
    ms = Float64(sp.m)
    ux_b, uy_b, uz_b = Float64(sp.u[1]), Float64(sp.u[2]), Float64(sp.u[3])
    ax, ay, az = Float64(sp.alpha[1]), Float64(sp.alpha[2]), Float64(sp.alpha[3])

    d_u1 = _get_desc(src_u1)
    d_u1.n_fabs == 0 && return nothing
    d_u0 = _get_desc(src_u0)
    gid_map = _gid_to_fab_map(src_u1)
    backend = KA.get_backend(d_u1.entries)

    groups = Dict{Tuple{Int, Int, Bool}, Tuple{Vector{Int32}, Vector{Int32}}}()
    for uf in sp_state.uncovered_faces
        key = (uf.patch_idx, uf.axis, uf.is_hi)
        t1v, t2v = get!(groups, key) do
            (Int32[], Int32[])
        end
        push!(t1v, Int32(uf.t1))
        push!(t2v, Int32(uf.t2))
    end

    _with_ext_stream() do
        for ((p_idx, ax_id, is_hi), (t1_h, t2_h)) in groups
            patch = sp_state.patches[p_idx]
            fab_idx = gid_map[patch.grid_idx]
            nbr = ax_id == 1 ? (is_hi ? patch.x_hi_nbr : patch.x_lo_nbr) :
                  (ax_id == 2 ? (is_hi ? patch.y_hi_nbr : patch.y_lo_nbr) :
                                (is_hi ? patch.z_hi_nbr : patch.z_lo_nbr))
            n_items = length(t1_h)
            t1_dev = KA.allocate(backend, Int32, n_items)
            t2_dev = KA.allocate(backend, Int32, n_items)
            copyto!(t1_dev, t1_h)
            copyto!(t2_dev, t2_h)
            FT = eltype(patch.C)
            _fill_uncovered_group_kernel!(backend, 128)(
                nbr, t1_dev, t2_dev, d_u1.entries, d_u0.entries, fab_idx,
                first(patch.rx), last(patch.rx),
                first(patch.ry), last(patch.ry),
                first(patch.rz), last(patch.rz),
                ax_id, is_hi, patch.n_face, Mx, My, Mz,
                FT.(inv_2dx), FT(t_frac), has_snap, _gpu_bridge(FT, bridge), FT(te_ti), FT(wpe_wce), FT(mu),
                FT(qs), FT(ms), FT(ux_b), FT(uy_b), FT(uz_b), FT(ax), FT(ay), FT(az), is_f2d, Val(ND), Eq, FT, n_items;
                ndrange = n_items,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 6. Hermite RHS Masking
# ------------------------------------------------------------------------------

@kernel function _mask_hermite_fields_rhs_kernel!(
        rex_entries, rey_entries, rez_entries,
        rbx_entries, rby_entries, rbz_entries,
        cs_entries,
        ::Type{FT},
        nn::Int,
        is_f2d::Bool,
        max_nz::Int,
    ) where {FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(I, J, K_fab, max_nz)
    e = rex_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        kc = is_f2d ? 0 : k
        @inbounds st = cs_entries[fab_idx].arr[i, j, kc, 1]
        if !Bit.is_kinetic_active(st)
            rex_a = e.arr
            rey_a = rey_entries[fab_idx].arr
            rez_a = rez_entries[fab_idx].arr
            rbx_a = rbx_entries[fab_idx].arr
            rby_a = rby_entries[fab_idx].arr
            rbz_a = rbz_entries[fab_idx].arr
            z0 = zero(FT)
            @inbounds for s in 1:nn
                rex_a[i, j, k, s] = z0
                rey_a[i, j, k, s] = z0
                rez_a[i, j, k, s] = z0
                rbx_a[i, j, k, s] = z0
                rby_a[i, j, k, s] = z0
                rbz_a[i, j, k, s] = z0
            end
        end
    end
end

@kernel function _mask_hermite_species_rhs_kernel!(
        R,
        cs_entries,
        fab_idx::Int,
        rx_lo::Int, ry_lo::Int, rz_lo::Int,
        nx::Int, ny::Int, nz::Int,
        nn::Int, Mx::Int, My::Int, Mz::Int,
        is_f2d::Bool,
        ::Type{FT},
    ) where {FT}
    ix, jy, kz = @index(Global, NTuple)
    if ix <= nx && jy <= ny && kz <= nz
        ig = rx_lo + ix - 1
        jg = ry_lo + jy - 1
        kg = is_f2d ? 0 : (rz_lo + kz - 1)
        @inbounds st = cs_entries[fab_idx].arr[ig, jg, kg, 1]
        if !Bit.is_kinetic_active(st)
            z = zero(FT)
            @inbounds for s in 1:nn, p in 1:Mz, m in 1:My, n in 1:Mx
                R[n, m, p, s, ix, jy, kz] = z
            end
        end
    end
end

function _gpu_mask_hermite_rhs!(
        hsim::HermiteSimulation{ND},
        fluid::FluidSolver,
    )::Nothing where {ND}
    lev = hsim.grid.coupling_level
    L = lev + 1
    cs = fluid.grid.cell_status[L]
    nn = hsim.fields.n_nodes
    is_f2d = (ND <= 2)

    d_rex = _get_desc(hsim.fields.rhs_Ex)
    d_rex.n_fabs == 0 && return nothing
    d_rey = _get_desc(hsim.fields.rhs_Ey)
    d_rez = _get_desc(hsim.fields.rhs_Ez)
    d_rbx = _get_desc(hsim.fields.rhs_Bx)
    d_rby = _get_desc(hsim.fields.rhs_By)
    d_rbz = _get_desc(hsim.fields.rhs_Bz)
    d_cs = _get_desc(cs)
    gid_map = _gid_to_fab_map(cs)
    backend = KA.get_backend(d_rex.entries)

    _with_ext_stream() do
        _launch_batched!(
            _mask_hermite_fields_rhs_kernel!, backend, d_rex,
            d_rex.entries, d_rey.entries, d_rez.entries,
            d_rbx.entries, d_rby.entries, d_rbz.entries,
            d_cs.entries, _FT, nn, is_f2d,
        )
        for st in hsim.species_states
            for patch in st.patches
                fab_idx = gid_map[patch.grid_idx]
                nx, ny, nz = length(patch.rx), length(patch.ry), length(patch.rz)
                (nx > 0 && ny > 0 && nz > 0) || continue
                R = patch.rhs
                Mx, My, Mz = size(R, 1), size(R, 2), size(R, 3)
                FT = eltype(R)
                wg = _choose_wg(nx, ny, nz)
                _mask_hermite_species_rhs_kernel!(backend, wg)(
                    R, d_cs.entries, fab_idx,
                    first(patch.rx), first(patch.ry), first(patch.rz),
                    nx, ny, nz, nn, Mx, My, Mz, is_f2d, FT;
                    ndrange = (nx, ny, nz),
                )
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 7. Hermite -> Fluid Feedback
# ------------------------------------------------------------------------------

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

@inline function _write_hermite_fluid_cell_dev!(
        u_arr, i::Int, j::Int, k::Int,
        rho::T, mx::T, my::T, mz::T,
        bx1::T, by1::T, bz1::T,
        p_total::T, p_par_total::T, pe::T,
        eff_alpha::T, ::Type{Eq},
    ) where {T <: AbstractFloat, Eq <: AbstractSingleFluidMhd}
    om = one(T) - eff_alpha
    pmin = T(1.0e-12)
    @inbounds begin
        u_arr[i, j, k, iRho(Eq)] = om * T(u_arr[i, j, k, iRho(Eq)]) + eff_alpha * rho
        u_arr[i, j, k, iRhoUx(Eq)] = om * T(u_arr[i, j, k, iRhoUx(Eq)]) + eff_alpha * mx
        u_arr[i, j, k, iRhoUy(Eq)] = om * T(u_arr[i, j, k, iRhoUy(Eq)]) + eff_alpha * my
        u_arr[i, j, k, iRhoUz(Eq)] = om * T(u_arr[i, j, k, iRhoUz(Eq)]) + eff_alpha * mz
        u_arr[i, j, k, iBx(Eq)] = om * T(u_arr[i, j, k, iBx(Eq)]) + eff_alpha * bx1
        u_arr[i, j, k, iBy(Eq)] = om * T(u_arr[i, j, k, iBy(Eq)]) + eff_alpha * by1
        u_arr[i, j, k, iBz(Eq)] = om * T(u_arr[i, j, k, iBz(Eq)]) + eff_alpha * bz1
        if use_pe(Eq)
            pe_w = max(pmin, pe)
            pi_w = max(pmin, p_total - pe)
            u_arr[i, j, k, iPe(Eq)] = om * T(u_arr[i, j, k, iPe(Eq)]) + eff_alpha * pe_w
            u_arr[i, j, k, iP(Eq)] = om * T(u_arr[i, j, k, iP(Eq)]) + eff_alpha * pi_w
        else
            u_arr[i, j, k, iP(Eq)] = om * T(u_arr[i, j, k, iP(Eq)]) + eff_alpha * max(pmin, p_total)
        end
        if use_aniso(Eq)
            u_arr[i, j, k, iPpar(Eq)] = om * T(u_arr[i, j, k, iPpar(Eq)]) + eff_alpha * max(pmin, p_par_total)
        end
    end
    return nothing
end

@inline function _write_hermite_fluid_cell_dev!(
        u_arr, i::Int, j::Int, k::Int,
        rho::T, mx::T, my::T, mz::T,
        bx1::T, by1::T, bz1::T,
        p_total::T, p_par_total::T, pe::T,
        eff_alpha::T, ::Type{MultiIonEq{NF, UsePe}},
    ) where {T <: AbstractFloat, NF, UsePe}
    Eq = MultiIonEq{NF, UsePe}
    om = one(T) - eff_alpha
    _ = p_par_total
    z0 = zero(T)
    pmin = T(1.0e-12)
    rmin = T(1.0e-30)
    inv_nf = inv(T(NF))
    p_ions = max(pmin, UsePe ? (p_total - pe) : p_total)
    @inbounds begin
        rho_old = z0
        for f in 1:NF
            rho_old += max(z0, T(u_arr[i, j, k, iFluidRho(Eq, f)]))
        end
        inv_old = rho_old > rmin ? inv(rho_old) : inv_nf
        for f in 1:NF
            rf = T(u_arr[i, j, k, iFluidRho(Eq, f)])
            w_f = rho_old > rmin ? max(z0, rf) * inv_old : inv_nf
            u_arr[i, j, k, iFluidRho(Eq, f)] = om * rf + eff_alpha * (w_f * rho)
            u_arr[i, j, k, iFluidMx(Eq, f)] = om * T(u_arr[i, j, k, iFluidMx(Eq, f)]) + eff_alpha * (w_f * mx)
            u_arr[i, j, k, iFluidMy(Eq, f)] = om * T(u_arr[i, j, k, iFluidMy(Eq, f)]) + eff_alpha * (w_f * my)
            u_arr[i, j, k, iFluidMz(Eq, f)] = om * T(u_arr[i, j, k, iFluidMz(Eq, f)]) + eff_alpha * (w_f * mz)
            u_arr[i, j, k, iFluidP(Eq, f)] = om * T(u_arr[i, j, k, iFluidP(Eq, f)]) + eff_alpha * max(pmin, w_f * p_ions)
        end
        u_arr[i, j, k, iBx(Eq)] = om * T(u_arr[i, j, k, iBx(Eq)]) + eff_alpha * bx1
        u_arr[i, j, k, iBy(Eq)] = om * T(u_arr[i, j, k, iBy(Eq)]) + eff_alpha * by1
        u_arr[i, j, k, iBz(Eq)] = om * T(u_arr[i, j, k, iBz(Eq)]) + eff_alpha * bz1
        if UsePe
            u_arr[i, j, k, iPe(Eq)] = om * T(u_arr[i, j, k, iPe(Eq)]) + eff_alpha * max(pmin, pe)
        end
    end
    return nothing
end

@kernel function _sync_hermite_to_fluid_kernel!(
        u_entries, cs_entries, w_entries,
        rho_entries, mx_entries, my_entries, mz_entries,
        pxx_entries, pyy_entries, pzz_entries,
        pxy_entries, pxz_entries, pyz_entries, pe_entries,
        bx_entries, by_entries, bz_entries, b0_tab_entries,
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
        has_blend::Bool,
        aniso::Bool,
        is_f2d::Bool,
        max_nz::Int,
    ) where {P, Ph, Eq, ND, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(I, J, K_fab, max_nz)
    e = u_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        kc = is_f2d ? 0 : k

        cs_a = cs_entries[fab_idx].arr
        @inbounds st_b = cs_a[i, j, kc, 1]
        if Bit.is_true_leaf(st_b) && Bit.is_kinetic_active(st_b)
            w_a = w_entries[fab_idx].arr
            @inbounds eff_alpha = has_blend ? alpha_f * FT(w_a[i, j, kc, 1]) : alpha_f
            if eff_alpha > zero(FT)
                inv3 = inv(FT(3))
                two = FT(2)
                u_arr = e.arr
                rho_v = _dg_gll_to_fv_dev(rho_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                mx_v = _dg_gll_to_fv_dev(mx_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                my_v = _dg_gll_to_fv_dev(my_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                mz_v = _dg_gll_to_fv_dev(mz_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                pxx_v = _dg_gll_to_fv_dev(pxx_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                pyy_v = _dg_gll_to_fv_dev(pyy_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                pzz_v = _dg_gll_to_fv_dev(pzz_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                pe_v = _dg_gll_to_fv_dev(pe_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                p_tot = (pxx_v + pyy_v + pzz_v) * inv3

                bx_v = _dg_gll_to_fv_dev(bx_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                by_v = _dg_gll_to_fv_dev(by_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))
                bz_v = _dg_gll_to_fv_dev(bz_entries[fab_idx].arr, i, j, k, w_gll, Val(ND))

                p_par_v = p_tot
                if aniso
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

                b0f = _eval_fluid_b0_dev(
                    has_fb0, use_tab_b0, phys_dev, b0_tab_entries[fab_idx].arr, plo, dx, i, j, kc,
                )
                inv_m = bridge.inv_rho * bridge.inv_v
                _write_hermite_fluid_cell_dev!(
                    u_arr, i, j, kc,
                    rho_v * bridge.inv_rho, mx_v * inv_m, my_v * inv_m, mz_v * inv_m,
                    bx_v * bridge.inv_B - b0f[1],
                    by_v * bridge.inv_B - b0f[2],
                    bz_v * bridge.inv_B - b0f[3],
                    p_tot * bridge.inv_P, p_par_v * bridge.inv_P, pe_v * bridge.inv_P,
                    eff_alpha, Eq,
                )
            end
        end
    end
end

function _gpu_sync_hermite_to_fluid_lev!(
        fluid::FluidSolver{Eq},
        hsim::HermiteSimulation{ND},
        state::HS,
        sdf_weights::AbstractVector{<:AMReX.JlMultiFab},
        bridge::UnitBridge,
        region::CouplingRegion,
        lev::Int,
        alpha_f::Float64,
    )::Nothing where {Eq, ND, HS}
    L = lev + 1
    fgrid = fluid.grid
    hgrid = hsim.grid
    u_mf = fluid.state_new[L]
    cs = fgrid.cell_status[L]
    plo = _FT.(AMReX.prob_lo(fgrid, lev))
    dx = _FT.(AMReX.cell_size(fgrid, lev))
    has_blend = region.blend_width > 0.0 && length(sdf_weights) >= L
    sdf_mf = has_blend ? sdf_weights[L] : u_mf
    is_f2d = (ND <= 2)
    aniso = use_aniso(Eq)
    P = hgrid.P
    w_tup = ntuple(q -> _FT(hsim.basis_f64.w[q]), Val(P))

    d_u = _get_desc(u_mf)
    d_u.n_fabs == 0 && return nothing
    d_cs = _get_desc(cs)
    d_w = _get_desc(sdf_mf)
    d_rho = _get_desc(state.mom_rho)
    d_mx = _get_desc(state.mom_mx)
    d_my = _get_desc(state.mom_my)
    d_mz = _get_desc(state.mom_mz)
    d_pxx = _get_desc(state.mom_pxx)
    d_pyy = _get_desc(state.mom_pyy)
    d_pzz = _get_desc(state.mom_pzz)
    d_pxy = _get_desc(state.mom_pxy)
    d_pxz = _get_desc(state.mom_pxz)
    d_pyz = _get_desc(state.mom_pyz)
    d_pe = _get_desc(state.mom_pe)
    d_bx = _get_desc(hsim.fields.Bx)
    d_by = _get_desc(hsim.fields.By)
    d_bz = _get_desc(hsim.fields.Bz)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, u_mf)
    backend = KA.get_backend(d_u.entries)

    _with_ext_stream() do
        _launch_batched!(
            _sync_hermite_to_fluid_kernel!, backend, d_u,
            d_u.entries, d_cs.entries, d_w.entries,
            d_rho.entries, d_mx.entries, d_my.entries, d_mz.entries,
            d_pxx.entries, d_pyy.entries, d_pzz.entries,
            d_pxy.entries, d_pxz.entries, d_pyz.entries, d_pe.entries,
            d_bx.entries, d_by.entries, d_bz.entries, d_b0tab.entries,
            w_tup, plo, dx, phys_dev, Eq, Val(ND), _gpu_bridge(_FT, bridge), _FT(alpha_f),
            has_fb0, use_tab_b0, has_blend, aniso, is_f2d,
        )
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 8. Regrid Species C Overlap Pack / ParallelCopy / Unpack
# ------------------------------------------------------------------------------

@kernel function _pack_C_chunk_kernel!(
        mf_entries,
        C,
        fab_idx::Int,
        rx_lo::Int, ry_lo::Int, rz_lo::Int,
        nx::Int, ny::Int, nz::Int,
        tot_comp::Int, c0::Int, nc::Int,
        ::Type{DSTFT},
    ) where {DSTFT <: AbstractFloat}
    c, ix, jy, kz = @index(Global, NTuple)
    if c <= nc && ix <= nx && jy <= ny && kz <= nz
        @inbounds arr = mf_entries[fab_idx].arr
        ig = rx_lo + ix - 1
        jg = ry_lo + jy - 1
        kg = rz_lo + kz - 1
        base = ((ix - 1) + nx * ((jy - 1) + ny * (kz - 1))) * tot_comp + (c0 - 1)
        @inbounds arr[ig, jg, kg, c] = DSTFT(C[base + c])
    end
end

@kernel function _unpack_C_chunk_kernel!(
        C,
        mf_entries,
        fab_idx::Int,
        rx_lo::Int, ry_lo::Int, rz_lo::Int,
        nx::Int, ny::Int, nz::Int,
        tot_comp::Int, c0::Int, nc::Int,
        ::Type{FT},
    ) where {FT}
    c, ix, jy, kz = @index(Global, NTuple)
    if c <= nc && ix <= nx && jy <= ny && kz <= nz
        @inbounds arr = mf_entries[fab_idx].arr
        ig = rx_lo + ix - 1
        jg = ry_lo + jy - 1
        kg = rz_lo + kz - 1
        base = ((ix - 1) + nx * ((jy - 1) + ny * (kz - 1))) * tot_comp + (c0 - 1)
        @inbounds C[base + c] = FT(arr[ig, jg, kg, c])
    end
end

function _gpu_copy_species_C_overlap!(
        new_st::HS,
        old_patches::Vector{HP},
        old_pmap::Dict{Int, Int},
        old_ba::AMReX.JlBoxArray,
        old_dm::AMReX.JlDistributionMapping,
        hgrid::HermiteGrid{ND},
    )::Nothing where {HS, HP, ND}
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
        d_old = _get_desc(old_mf)
        d_new = _get_desc(new_mf)
        old_gmap = _gid_to_fab_map(old_mf)
        new_gmap = _gid_to_fab_map(new_mf)
        backend = d_new.n_fabs > 0 ? KA.get_backend(d_new.entries) :
                  (d_old.n_fabs > 0 ? KA.get_backend(d_old.entries) : KA.CPU())

        _with_ext_stream() do
            for (gidx, fab_idx) in old_gmap
                p = old_patches[old_pmap[gidx]]
                nx, ny, nz = length(p.rx), length(p.ry), length(p.rz)
                (nx > 0 && ny > 0 && nz > 0) || continue
                _pack_C_chunk_kernel!(backend, (clamp(nc, 1, 32), 1, 1, 1))(
                    d_old.entries, p.C, fab_idx,
                    first(p.rx), first(p.ry), first(p.rz),
                    nx, ny, nz, tot_comp, c0, nc, _FT;
                    ndrange = (nc, nx, ny, nz),
                )
            end
            for (gidx, fab_idx) in new_gmap
                p = new_st.patches[new_st.patch_map[gidx]]
                nx, ny, nz = length(p.rx), length(p.ry), length(p.rz)
                (nx > 0 && ny > 0 && nz > 0) || continue
                _pack_C_chunk_kernel!(backend, (clamp(nc, 1, 32), 1, 1, 1))(
                    d_new.entries, p.C, fab_idx,
                    first(p.rx), first(p.ry), first(p.rz),
                    nx, ny, nz, tot_comp, c0, nc, _FT;
                    ndrange = (nc, nx, ny, nz),
                )
            end

            AMReX.parallel_copy!(new_mf, old_mf, geom; snghost = 0, dnghost = 0)

            for (gidx, fab_idx) in new_gmap
                p = new_st.patches[new_st.patch_map[gidx]]
                nx, ny, nz = length(p.rx), length(p.ry), length(p.rz)
                (nx > 0 && ny > 0 && nz > 0) || continue
                FT = eltype(p.C)
                _unpack_C_chunk_kernel!(backend, (clamp(nc, 1, 32), 1, 1, 1))(
                    p.C, d_new.entries, fab_idx,
                    first(p.rx), first(p.ry), first(p.rz),
                    nx, ny, nz, tot_comp, c0, nc, FT;
                    ndrange = (nc, nx, ny, nz),
                )
            end
        end
        c0 = c1 + 1
    end
    return nothing
end

end
