# GPU descriptor caching, stream serialization, and non-isbits B0 pre-tabulation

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

@inline function _needs_tabulated_b0(phys)::Bool
    has_b0(phys) || return false
    !isbitstype(typeof(phys)) && return true
    if _FT !== Float64 && hasfield(typeof(phys), :b0_field) && getfield(phys, :b0_field) !== nothing
        return true
    end
    return false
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
        phys_dev::P,
        b0_tab_arr,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        i::Int,
        j::Int,
        k::Int,
    )::NTuple{3, FT} where {P, FT <: AbstractFloat}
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

@inline function _batched_cell_coords(e, I::Int, J::Int, K_fab::Int, max_nz::Int)
    fab_idx = (K_fab - 1) ÷ max_nz + 1
    k0 = (K_fab - 1) % max_nz
    return (fab_idx, I, J, k0)
end

@inline function _launch_batched!(
        kernel_fn,
        backend,
        desc::AMReX.BatchedMFDescriptor,
        args...,
    )
    nfab = desc.n_fabs
    mx = Int(desc.max_valid_dims[1])
    my = Int(desc.max_valid_dims[2])
    mz = Int(desc.max_valid_dims[3])
    (nfab > 0 && mx > 0 && my > 0 && mz > 0) || return nothing
    wg = _choose_wg(mx, my, mz)
    kernel_fn(backend, wg)(args..., mz; ndrange = (mx, my, mz * nfab))
    return nothing
end
