# GPU KernelAbstractions kernels for SDF weights, dynamic region adaptation,
# load-balance cost estimation, and coupled ionosphere FAC extraction

@kernel function _compute_sdf_weights_kernel!(
        w_entries,
        plo::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        ndim::Int,
        shapes::ST,
        has_shapes::Bool,
        has_blend::Bool,
        inv_bw::Float64,
        max_nz::Int,
    ) where {ST}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(w_entries, I, J, K_fab, max_nz)
    e = w_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        arr = e.arr
        if !has_shapes
            @inbounds arr[i, j, k, 1] = 0.0
        else
            xc, yc, zc = cell_center(plo, dx, i, j, k)
            d = LC._union_sdf(shapes, xc, yc, zc, ndim)
            val = if !has_blend
                d <= 0.0 ? 1.0 : 0.0
            elseif d >= 0.0
                0.0
            elseif d <= -inv(inv_bw)
                1.0
            else
                0.5 * (1.0 - cos(Float64(pi) * (-d * inv_bw)))
            end
            @inbounds arr[i, j, k, 1] = val
        end
    end
end

function _gpu_compute_sdf_weights!(
        weights_mfs::AbstractVector{<:AMReX.JlMultiFab},
        g,
        region::CouplingRegion,
    )::Nothing
    ndim = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : LC.ndim_spatial(g)
    bw = region.blend_width
    shapes = region.shapes
    nlev = min(length(weights_mfs), AMReX.n_levels(g))
    has_shapes = !isempty(shapes)
    has_blend = bw > 0.0
    inv_bw = has_blend ? inv(bw) : 0.0

    if !has_shapes || isbitstype(typeof(shapes))
        _with_ext_stream() do
            for lev in 0:(nlev - 1)
                mf = weights_mfs[lev + 1]
                d_w = _get_desc(mf)
                d_w.n_fabs == 0 && continue
                backend = KA.get_backend(d_w.entries)
                plo = AMReX.prob_lo(g, lev)
                dx = AMReX.cell_size(g, lev)
                _launch_batched!(
                    _compute_sdf_weights_kernel!, backend, d_w,
                    d_w.entries, plo, dx, ndim, shapes, has_shapes, has_blend, inv_bw,
                )
            end
        end
    else
        for lev in 0:(nlev - 1)
            mf = weights_mfs[lev + 1]
            pinned = AMReX.pinned_multifab(mf)
            plo = AMReX.prob_lo(g, lev)
            dx = AMReX.cell_size(g, lev)
            AMReX.each_fab(pinned; tiling = false) do _, vbx, w_arr
                rx, ry, rz = AMReX.bounds(vbx)
                _fill_sdf_weights_fab!(w_arr, rx, ry, rz, plo, dx, ndim, shapes, bw)
            end
            AMReX.copy_mf_to_device!(mf, pinned; nghost = 0, sync = true)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Dynamic Region Bit Operations & Hybrid Field Sync
# ------------------------------------------------------------------------------

@kernel function _snapshot_occ_kernel!(dst_entries, src_entries, max_nz::Int)
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(dst_entries, I, J, K_fab, max_nz)
    e = dst_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        dst_a = e.arr
        src_a = src_entries[fab_idx].arr
        @inbounds begin
            st = src_a[i, j, k, 1]
            dst_a[i, j, k, 1] = (Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)) ? Int32(1) : Int32(0)
        end
    end
end

function _gpu_snapshot_kinetic_occupancy!(
        dst::AMReX.JliMultiFab,
        src::AMReX.JliMultiFab,
    )::Nothing
    d_dst = _get_desc(dst)
    d_dst.n_fabs == 0 && return nothing
    d_src = _get_desc(src)
    backend = KA.get_backend(d_dst.entries)
    _with_ext_stream() do
        _launch_batched!(_snapshot_occ_kernel!, backend, d_dst, d_dst.entries, d_src.entries)
    end
    return nothing
end

@kernel function _tag_new_cells_kernel!(st_entries, occ_entries, bit_mask::Int32, max_nz::Int)
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(st_entries, I, J, K_fab, max_nz)
    e = st_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        st_arr = e.arr
        o_arr = occ_entries[fab_idx].arr
        @inbounds begin
            st = st_arr[i, j, k, 1]
            new_in = Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)
            if new_in && o_arr[i, j, k, 1] == Int32(0)
                st_arr[i, j, k, 1] = st | bit_mask
            else
                st_arr[i, j, k, 1] = st & (~bit_mask)
            end
        end
    end
end

function _gpu_tag_new_cells_bit!(
        target_cs::AbstractVector{<:AMReX.JliMultiFab},
        old_occ::AbstractVector{<:AMReX.JliMultiFab},
        bit_mask::Int32,
    )::Nothing
    _with_ext_stream() do
        for lev in eachindex(target_cs)
            d_st = _get_desc(target_cs[lev])
            d_st.n_fabs == 0 && continue
            d_occ = _get_desc(old_occ[lev])
            backend = KA.get_backend(d_st.entries)
            _launch_batched!(
                _tag_new_cells_kernel!, backend, d_st,
                d_st.entries, d_occ.entries, bit_mask,
            )
        end
    end
    return nothing
end

@kernel function _clear_new_cells_kernel!(st_entries, clear_mask::Int32, max_nz::Int)
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(st_entries, I, J, K_fab, max_nz)
    e = st_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        st_arr = e.arr
        @inbounds st_arr[i, j, k, 1] = st_arr[i, j, k, 1] & clear_mask
    end
end

function _gpu_clear_new_cells_bit!(
        target_cs::AbstractVector{<:AMReX.JliMultiFab},
        clear_mask::Int32,
    )::Nothing
    _with_ext_stream() do
        for lev in eachindex(target_cs)
            d_st = _get_desc(target_cs[lev])
            d_st.n_fabs == 0 && continue
            backend = KA.get_backend(d_st.entries)
            _launch_batched!(
                _clear_new_cells_kernel!, backend, d_st,
                d_st.entries, clear_mask,
            )
        end
    end
    return nothing
end

@kernel function _sync_new_hybrid_fields_kernel!(
        cb_entries,
        cpe_entries,
        u_entries,
        cs_entries,
        pb0_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        new_bit::Int,
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_pb0::Bool,
        use_pe_eq::Bool,
        s_B::FT,
        s_P::FT,
        te_ti::FT,
        max_nz::Int,
    ) where {Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(cb_entries, I, J, K_fab, max_nz)
    e_cb = cb_entries[fab_idx]
    nx = Int(e_cb.valid_dims[1])
    ny = Int(e_cb.valid_dims[2])
    nz = Int(e_cb.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_cb.valid_lo[1]) + i0 - 1
        j = Int(e_cb.valid_lo[2]) + j0 - 1
        k = Int(e_cb.valid_lo[3]) + k0

        b_arr = e_cb.arr
        pe_arr = cpe_entries[fab_idx].arr
        u_arr = u_entries[fab_idx].arr
        cs_arr = cs_entries[fab_idx].arr
        b0_arr = pb0_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        z0 = zero(FT)
        o1 = one(FT)
        @inbounds st = cs_arr[i, j, k, 1]
        if Bit.check_bit(st, new_bit)
            _, _, _, _, bx, by, bz, p, pe_mhd = _mhd_bulk_state(u_arr, u_arr, i, j, k, o1, false, Eq)
            b0f = _eval_fluid_b0_dev(
                has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, i, j, k,
            )
            bx += b0f[1]
            by += b0f[2]
            bz += b0f[3]
            @inbounds begin
                b0p1 = has_pb0 ? FT(b0_arr[i, j, k, 1]) : z0
                b0p2 = has_pb0 ? FT(b0_arr[i, j, k, 2]) : z0
                b0p3 = has_pb0 ? FT(b0_arr[i, j, k, 3]) : z0
                b_arr[i, j, k, 1] = bx * s_B - b0p1
                b_arr[i, j, k, 2] = by * s_B - b0p2
                b_arr[i, j, k, 3] = bz * s_B - b0p3
                if use_pe_eq
                    pe_arr[i, j, k, 1] = _mhd_pe_value(p, pe_mhd, Eq, te_ti) * s_P
                end
            end
        end
    end
end

function _gpu_sync_newly_activated_hybrid_fields!(
        fluid::FluidSolver{Eq},
        pic::HybridSimulation,
        bridge::UnitBridge,
        cfg::CouplingConfig,
    )::Nothing where {Eq}
    nlev = n_levels(fluid.grid)
    has_pb0 = pic.b0 !== nothing
    s_B = _FT(bridge.s_B)
    s_P = _FT(bridge.s_P)
    use_pe_eq = pic.solver_cfg.use_electron_pressure_eq
    te_ti = _FT(cfg.Te_Ti_ratio)
    new_bit = Int(LC._DYN_NEW_CELL_BIT)

    _with_ext_stream() do
        for lev in 0:(nlev - 1)
            src = fluid.state_new[lev + 1]
            cs = pic.grid.cell_status[lev + 1]
            cB = pic.center_B[lev + 1]
            cPe = pic.center_Pe_state[lev + 1]
            pb0 = has_pb0 ? pic.b0.center_B0[lev + 1] : cB
            plo = _FT.(AMReX.prob_lo(fluid.grid, lev))
            dx = _FT.(AMReX.cell_size(fluid.grid, lev))

            d_cb = _get_desc(cB)
            d_cb.n_fabs == 0 && continue
            d_cpe = _get_desc(cPe)
            d_u = _get_desc(src)
            d_cs = _get_desc(cs)
            d_pb0 = _get_desc(pb0)
            has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, cB)
            backend = KA.get_backend(d_cb.entries)

            _launch_batched!(
                _sync_new_hybrid_fields_kernel!, backend, d_cb,
                d_cb.entries, d_cpe.entries, d_u.entries, d_cs.entries,
                d_pb0.entries, d_b0tab.entries, plo, dx, phys_dev, Eq, new_bit,
                has_fb0, use_tab_b0, has_pb0, use_pe_eq, s_B, s_P, te_ti,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Dynamic Feature Detection & Bounding-Box Reduction
# ------------------------------------------------------------------------------

@inline function _detect_cell_dev(
        d::CurrentDensityDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    return _detect_cell_j_dev(d, Eq, u_arr, dx, ndim, i, j, k)
end

@inline function _detect_cell_j_dev(
        d::CurrentDensityDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    use_b(Eq) || return false
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)
    im, ip, jm, jp, km, kp = LC._fd_stencil_bounds(u_arr, i, j, k, ndim)
    inv_dx = ip > im ? inv((ip - im) * dx[1]) : 0.0
    inv_dy = (ndim >= 2 && jp > jm) ? inv((jp - jm) * dx[2]) : 0.0
    inv_dz = (ndim >= 3 && kp > km) ? inv((kp - km) * dx[3]) : 0.0
    @inbounds begin
        dbz_dy = ndim >= 2 ? (Float64(u_arr[i, jp, k, ibz]) - Float64(u_arr[i, jm, k, ibz])) * inv_dy : 0.0
        dby_dz = ndim >= 3 ? (Float64(u_arr[i, j, kp, iby]) - Float64(u_arr[i, j, km, iby])) * inv_dz : 0.0
        dbx_dz = ndim >= 3 ? (Float64(u_arr[i, j, kp, ibx]) - Float64(u_arr[i, j, km, ibx])) * inv_dz : 0.0
        dbz_dx = (Float64(u_arr[ip, j, k, ibz]) - Float64(u_arr[im, j, k, ibz])) * inv_dx
        dby_dx = (Float64(u_arr[ip, j, k, iby]) - Float64(u_arr[im, j, k, iby])) * inv_dx
        dbx_dy = ndim >= 2 ? (Float64(u_arr[i, jp, k, ibx]) - Float64(u_arr[i, jm, k, ibx])) * inv_dy : 0.0
        bx = Float64(u_arr[i, j, k, ibx])
        by = Float64(u_arr[i, j, k, iby])
        bz = Float64(u_arr[i, j, k, ibz])
    end
    jmag = sqrt((dbz_dy - dby_dz)^2 + (dbx_dz - dbz_dx)^2 + (dby_dx - dbx_dy)^2)
    if d.relative
        bmag = sqrt(bx * bx + by * by + bz * bz)
        return (jmag / (bmag + d.b_floor)) >= d.threshold
    end
    return jmag >= d.threshold
end

@inline function _detect_cell_dev(
        d::MagneticShearDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    _ = dx
    use_b(Eq) || return false
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)
    im, ip, jm, jp, km, kp = LC._fd_stencil_bounds(u_arr, i, j, k, ndim)
    bf2 = d.b_floor * d.b_floor
    smax = LC._pair_shear(u_arr, im, j, k, ip, j, k, ibx, iby, ibz, bf2)
    if ndim >= 2
        smax = max(smax, LC._pair_shear(u_arr, i, jm, k, i, jp, k, ibx, iby, ibz, bf2))
    end
    if ndim >= 3
        smax = max(smax, LC._pair_shear(u_arr, i, j, km, i, j, kp, ibx, iby, ibz, bf2))
    end
    return smax >= d.threshold
end

@inline function _detect_cell_dev(
        d::PressureGradientDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    im, ip, jm, jp, km, kp = LC._fd_stencil_bounds(u_arr, i, j, k, ndim)
    dp_dx = ip > im ? (LC._fluid_cell_pressure(u_arr, ip, j, k, Eq) - LC._fluid_cell_pressure(u_arr, im, j, k, Eq)) / ((ip - im) * dx[1]) : 0.0
    dp_dy = (ndim >= 2 && jp > jm) ? (LC._fluid_cell_pressure(u_arr, i, jp, k, Eq) - LC._fluid_cell_pressure(u_arr, i, jm, k, Eq)) / ((jp - jm) * dx[2]) : 0.0
    dp_dz = (ndim >= 3 && kp > km) ? (LC._fluid_cell_pressure(u_arr, i, j, kp, Eq) - LC._fluid_cell_pressure(u_arr, i, j, km, Eq)) / ((kp - km) * dx[3]) : 0.0
    gradp = sqrt(dp_dx * dp_dx + dp_dy * dp_dy + dp_dz * dp_dz)
    if d.relative
        p0 = abs(LC._fluid_cell_pressure(u_arr, i, j, k, Eq))
        dx_eff = ndim == 1 ? dx[1] : (ndim == 2 ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3]))
        return (gradp * dx_eff / (p0 + d.p_floor)) >= d.threshold
    end
    return gradp >= d.threshold
end

@inline _comp_any(::Tuple{}, ::Type{Eq}, u_arr, dx, ndim, i, j, k) where {Eq} = false
@inline function _comp_any(dt::Tuple, ::Type{Eq}, u_arr, dx, ndim, i, j, k)::Bool where {Eq}
    return _detect_cell_dev(dt[1], Eq, u_arr, dx, ndim, i, j, k) ||
        _comp_any(Base.tail(dt), Eq, u_arr, dx, ndim, i, j, k)
end

@inline _comp_all(::Tuple{}, ::Type{Eq}, u_arr, dx, ndim, i, j, k) where {Eq} = true
@inline function _comp_all(dt::Tuple, ::Type{Eq}, u_arr, dx, ndim, i, j, k)::Bool where {Eq}
    return _detect_cell_dev(dt[1], Eq, u_arr, dx, ndim, i, j, k) &&
        _comp_all(Base.tail(dt), Eq, u_arr, dx, ndim, i, j, k)
end

@inline function _detect_cell_dev(
        d::CompositeDetector,
        ::Type{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    if d.mode === :any
        return _comp_any(d.detectors, Eq, u_arr, dx, ndim, i, j, k)
    end
    return _comp_all(d.detectors, Eq, u_arr, dx, ndim, i, j, k)
end

@kernel function _detect_fab_bounds_kernel!(
        out_bounds,
        u_entries,
        cs_entries,
        det::D,
        ::Type{Eq},
        dx::NTuple{3, Float64},
        ndim::Int,
        check_leaf::Bool,
    ) where {D, Eq}
    tid = @index(Local, Linear)
    fab_idx = @index(Group, Linear)
    sh = @localmem Int32 (256, 7)

    e_u = u_entries[fab_idx]
    u_arr = e_u.arr
    cs_arr = cs_entries[fab_idx].arr
    nx = Int(e_u.valid_dims[1])
    ny = Int(e_u.valid_dims[2])
    nz = Int(e_u.valid_dims[3])
    lo_x = Int(e_u.valid_lo[1])
    lo_y = Int(e_u.valid_lo[2])
    lo_z = Int(e_u.valid_lo[3])
    nxy = nx * ny
    ntot = nxy * nz

    hit = Int32(0)
    imin = typemax(Int32)
    imax = typemin(Int32)
    jmin = typemax(Int32)
    jmax = typemin(Int32)
    kmin = typemax(Int32)
    kmax = typemin(Int32)

    idx0 = tid - 1
    while idx0 < ntot
        ix = idx0 % nx
        rem = idx0 ÷ nx
        iy = rem % ny
        iz = rem ÷ ny
        i = lo_x + ix
        j = lo_y + iy
        k = lo_z + iz

        @inbounds st = cs_arr[i, j, k, 1]
        valid = !Bit.is_body(st) && (!check_leaf || Bit.is_true_leaf(st))
        if valid && _detect_cell_dev(det, Eq, u_arr, dx, ndim, i, j, k)
            hit = Int32(1)
            ii = Int32(i)
            jj = Int32(j)
            kk = Int32(k)
            ii < imin && (imin = ii)
            ii > imax && (imax = ii)
            jj < jmin && (jmin = jj)
            jj > jmax && (jmax = jj)
            kk < kmin && (kmin = kk)
            kk > kmax && (kmax = kk)
        end
        idx0 += 256
    end

    @inbounds begin
        sh[tid, 1] = hit
        sh[tid, 2] = imin
        sh[tid, 3] = imax
        sh[tid, 4] = jmin
        sh[tid, 5] = jmax
        sh[tid, 6] = kmin
        sh[tid, 7] = kmax
    end
    @synchronize()

    stride = 128
    while stride >= 1
        if tid <= stride
            o = tid + stride
            @inbounds if sh[o, 1] != Int32(0)
                if sh[tid, 1] == Int32(0)
                    sh[tid, 1] = Int32(1)
                    sh[tid, 2] = sh[o, 2]
                    sh[tid, 3] = sh[o, 3]
                    sh[tid, 4] = sh[o, 4]
                    sh[tid, 5] = sh[o, 5]
                    sh[tid, 6] = sh[o, 6]
                    sh[tid, 7] = sh[o, 7]
                else
                    sh[o, 2] < sh[tid, 2] && (sh[tid, 2] = sh[o, 2])
                    sh[o, 3] > sh[tid, 3] && (sh[tid, 3] = sh[o, 3])
                    sh[o, 4] < sh[tid, 4] && (sh[tid, 4] = sh[o, 4])
                    sh[o, 5] > sh[tid, 5] && (sh[tid, 5] = sh[o, 5])
                    sh[o, 6] < sh[tid, 6] && (sh[tid, 6] = sh[o, 6])
                    sh[o, 7] > sh[tid, 7] && (sh[tid, 7] = sh[o, 7])
                end
            end
        end
        @synchronize()
        stride >>= 1
    end

    if tid == 1
        @inbounds for m in 1:7
            out_bounds[m, fab_idx] = sh[1, m]
        end
    end
end

function _gpu_detect_kinetic_boxes_local!(
        local_boxes::Vector{BoxShape{Float64}},
        fluid::FluidSolver{Eq},
        detector,
        det_lev::Int,
        pad_cells::Int,
    )::Nothing where {Eq}
    fgrid = fluid.grid
    nlev = AMReX.n_levels(fgrid)
    L = det_lev + 1
    ndim = fgrid.ndim
    mf = fluid.state_new[L]
    cs = fgrid.cell_status[L]
    plo = AMReX.prob_lo(fgrid, det_lev)
    dx = AMReX.cell_size(fgrid, det_lev)
    dom_lo = fgrid.config.prob_lo
    dom_hi = fgrid.config.prob_hi
    check_leaf = det_lev < (nlev - 1)

    if !(detector isa FunctionDetector) && isbitstype(typeof(detector))
        d_u = _get_desc(mf)
        d_u.n_fabs == 0 && return nothing
        d_cs = _get_desc(cs)
        backend = KA.get_backend(d_u.entries)
        out_dev = KA.zeros(backend, Int32, 7, d_u.n_fabs)
        _with_ext_stream() do
            _detect_fab_bounds_kernel!(backend, (256, 1))(
                out_dev, d_u.entries, d_cs.entries, detector, Eq, dx, ndim, check_leaf;
                ndrange = (256, d_u.n_fabs),
            )
        end
        out_h = Array(out_dev)
        @inbounds for f in 1:(d_u.n_fabs)
            out_h[1, f] != Int32(0) || continue
            imin = Int(out_h[2, f])
            imax = Int(out_h[3, f])
            jmin = Int(out_h[4, f])
            jmax = Int(out_h[5, f])
            kmin = Int(out_h[6, f])
            kmax = Int(out_h[7, f])
            lx = max(dom_lo[1], plo[1] + (imin - pad_cells) * dx[1])
            hx = min(dom_hi[1], plo[1] + (imax + 1 + pad_cells) * dx[1])
            ly = ndim >= 2 ? max(dom_lo[2], plo[2] + (jmin - pad_cells) * dx[2]) : (dom_lo[2] - dx[2])
            hy = ndim >= 2 ? min(dom_hi[2], plo[2] + (jmax + 1 + pad_cells) * dx[2]) : (dom_hi[2] + dx[2])
            lz = ndim >= 3 ? max(dom_lo[3], plo[3] + (kmin - pad_cells) * dx[3]) : (dom_lo[3] - dx[3])
            hz = ndim >= 3 ? min(dom_hi[3], plo[3] + (kmax + 1 + pad_cells) * dx[3]) : (dom_hi[3] + dx[3])
            push!(local_boxes, _make_box_shape((lx, ly, lz), (hx, hy, hz)))
        end
        return nothing
    end

    hm = AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf), mf; nghost = fgrid.config.n_ghost, sync = true)
    hcs = AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(cs), cs; nghost = 0, sync = true)
    AMReX.each_fab(hm) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(hcs, mfi)
        imin = typemax(Int)
        imax = typemin(Int)
        jmin = typemax(Int)
        jmax = typemin(Int)
        kmin = typemax(Int)
        kmax = typemin(Int)
        any_hit = false
        @inbounds for k in rz, j in ry, i in rx
            st = cs_arr[i, j, k, 1]
            Bit.is_body(st) && continue
            (check_leaf && !Bit.is_true_leaf(st)) && continue
            if _detect_cell(detector, fluid, u_arr, dx, ndim, det_lev, i, j, k)
                any_hit = true
                i < imin && (imin = i)
                i > imax && (imax = i)
                j < jmin && (jmin = j)
                j > jmax && (jmax = j)
                k < kmin && (kmin = k)
                k > kmax && (kmax = k)
            end
        end
        if any_hit
            lx = max(dom_lo[1], plo[1] + (imin - pad_cells) * dx[1])
            hx = min(dom_hi[1], plo[1] + (imax + 1 + pad_cells) * dx[1])
            ly = ndim >= 2 ? max(dom_lo[2], plo[2] + (jmin - pad_cells) * dx[2]) : (dom_lo[2] - dx[2])
            hy = ndim >= 2 ? min(dom_hi[2], plo[2] + (jmax + 1 + pad_cells) * dx[2]) : (dom_hi[2] + dx[2])
            lz = ndim >= 3 ? max(dom_lo[3], plo[3] + (kmin - pad_cells) * dx[3]) : (dom_lo[3] - dx[3])
            hz = ndim >= 3 ? min(dom_hi[3], plo[3] + (kmax + 1 + pad_cells) * dx[3]) : (dom_hi[3] + dx[3])
            push!(local_boxes, _make_box_shape((lx, ly, lz), (hx, hy, hz)))
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Kinetic-Weighted Box Cell Cost Reduction
# ------------------------------------------------------------------------------

@kernel function _box_cell_costs_kernel!(
        out_costs,
        out_gids,
        cs_entries,
        wf::Float64,
        wa::Float64,
        wb::Float64,
    )
    tid = @index(Local, Linear)
    fab_idx = @index(Group, Linear)
    sh = @localmem Float64 256

    e = cs_entries[fab_idx]
    cs_arr = e.arr
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    lo_x = Int(e.valid_lo[1])
    lo_y = Int(e.valid_lo[2])
    lo_z = Int(e.valid_lo[3])
    ntot = nx * ny * nz

    acc = 0.0
    idx0 = tid - 1
    while idx0 < ntot
        ix = idx0 % nx
        rem = idx0 ÷ nx
        iy = rem % ny
        iz = rem ÷ ny
        @inbounds st = cs_arr[lo_x + ix, lo_y + iy, lo_z + iz, 1]
        acc += wf
        if Bit.is_kinetic_active(st)
            acc += wa
        elseif Bit.is_kinetic_buffer(st)
            acc += wb
        end
        idx0 += 256
    end

    @inbounds sh[tid] = acc
    @synchronize()

    stride = 128
    while stride >= 1
        if tid <= stride
            @inbounds sh[tid] += sh[tid + stride]
        end
        @synchronize()
        stride >>= 1
    end

    if tid == 1
        @inbounds begin
            out_costs[fab_idx] = sh[1]
            out_gids[fab_idx] = e.gid
        end
    end
end

function _gpu_compute_box_cell_costs!(
        costs::Vector{Float64},
        cs::AMReX.JliMultiFab,
        wf::Float64,
        wa::Float64,
        wb::Float64,
    )::Nothing
    d_cs = _get_desc(cs)
    d_cs.n_fabs == 0 && return nothing
    backend = KA.get_backend(d_cs.entries)
    out_costs_dev = KA.zeros(backend, Float64, d_cs.n_fabs)
    out_gids_dev = KA.zeros(backend, Int32, d_cs.n_fabs)
    _with_ext_stream() do
        _box_cell_costs_kernel!(backend, (256, 1))(
            out_costs_dev, out_gids_dev, d_cs.entries, wf, wa, wb;
            ndrange = (256, d_cs.n_fabs),
        )
    end
    out_costs_h = Array(out_costs_dev)
    out_gids_h = Array(out_gids_dev)
    @inbounds for f in 1:(d_cs.n_fabs)
        costs[Int(out_gids_h[f]) + 1] += out_costs_h[f]
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Coupled Ionosphere FAC Extraction (GPU Path)
# ------------------------------------------------------------------------------

@inline function _pic_trilin_dev(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64, c::Int,
    )::Float64
    ax = axes(arr, 1)
    ay = axes(arr, 2)
    az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax))
    xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay))
    yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az))
    zb = clamp(k1, first(az), last(az))
    omx = 1.0 - wx
    omy = 1.0 - wy
    omz = 1.0 - wz
    @inbounds begin
        c00 = omx * Float64(arr[xa, ya, za, c]) + wx * Float64(arr[xb, ya, za, c])
        c10 = omx * Float64(arr[xa, yb, za, c]) + wx * Float64(arr[xb, yb, za, c])
        c01 = omx * Float64(arr[xa, ya, zb, c]) + wx * Float64(arr[xb, ya, zb, c])
        c11 = omx * Float64(arr[xa, yb, zb, c]) + wx * Float64(arr[xb, yb, zb, c])
    end
    c0 = omy * c00 + wy * c10
    c1 = omy * c01 + wy * c11
    return omz * c0 + wz * c1
end

@inline function _cell_curl_b1_dev(
        arr, i::Int, j::Int, k::Int,
        cbx::Int, cby::Int, cbz::Int,
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1)
    ay = axes(arr, 2)
    az = axes(arr, 3)

    dBx_dy = 0.0
    dBx_dz = 0.0
    dBy_dx = 0.0
    dBy_dz = 0.0
    dBz_dx = 0.0
    dBz_dy = 0.0

    @inbounds begin
        if active[1]
            im = max(first(ax), i - 1)
            ip = min(last(ax), i + 1)
            span = Float64(ip - im)
            if span > 0.0
                s = inv_dx[1] / span
                dBy_dx = (Float64(arr[ip, j, k, cby]) - Float64(arr[im, j, k, cby])) * s
                dBz_dx = (Float64(arr[ip, j, k, cbz]) - Float64(arr[im, j, k, cbz])) * s
            end
        end
        if active[2]
            jm = max(first(ay), j - 1)
            jp = min(last(ay), j + 1)
            span = Float64(jp - jm)
            if span > 0.0
                s = inv_dx[2] / span
                dBx_dy = (Float64(arr[i, jp, k, cbx]) - Float64(arr[i, jm, k, cbx])) * s
                dBz_dy = (Float64(arr[i, jp, k, cbz]) - Float64(arr[i, jm, k, cbz])) * s
            end
        end
        if active[3]
            km = max(first(az), k - 1)
            kp = min(last(az), k + 1)
            span = Float64(kp - km)
            if span > 0.0
                s = inv_dx[3] / span
                dBx_dz = (Float64(arr[i, j, kp, cbx]) - Float64(arr[i, j, km, cbx])) * s
                dBy_dz = (Float64(arr[i, j, kp, cby]) - Float64(arr[i, j, km, cby])) * s
            end
        end
    end
    return (dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
end

@inline function _trilin_curl_dev(
        arr, i0::Int, j0::Int, k0::Int, i1::Int, j1::Int, k1::Int,
        wx::Float64, wy::Float64, wz::Float64,
        cbx::Int, cby::Int, cbz::Int,
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
    )::NTuple{3, Float64}
    ax = axes(arr, 1)
    ay = axes(arr, 2)
    az = axes(arr, 3)
    xa = clamp(i0, first(ax), last(ax))
    xb = clamp(i1, first(ax), last(ax))
    ya = clamp(j0, first(ay), last(ay))
    yb = clamp(j1, first(ay), last(ay))
    za = clamp(k0, first(az), last(az))
    zb = clamp(k1, first(az), last(az))

    j000 = _cell_curl_b1_dev(arr, xa, ya, za, cbx, cby, cbz, inv_dx, active)
    j100 = _cell_curl_b1_dev(arr, xb, ya, za, cbx, cby, cbz, inv_dx, active)
    j010 = _cell_curl_b1_dev(arr, xa, yb, za, cbx, cby, cbz, inv_dx, active)
    j110 = _cell_curl_b1_dev(arr, xb, yb, za, cbx, cby, cbz, inv_dx, active)
    j001 = _cell_curl_b1_dev(arr, xa, ya, zb, cbx, cby, cbz, inv_dx, active)
    j101 = _cell_curl_b1_dev(arr, xb, ya, zb, cbx, cby, cbz, inv_dx, active)
    j011 = _cell_curl_b1_dev(arr, xa, yb, zb, cbx, cby, cbz, inv_dx, active)
    j111 = _cell_curl_b1_dev(arr, xb, yb, zb, cbx, cby, cbz, inv_dx, active)

    omx = 1.0 - wx
    omy = 1.0 - wy
    omz = 1.0 - wz
    return ntuple(3) do d
        c00 = omx * j000[d] + wx * j100[d]
        c10 = omx * j010[d] + wx * j110[d]
        c01 = omx * j001[d] + wx * j101[d]
        c11 = omx * j011[d] + wx * j111[d]
        c0 = omy * c00 + wy * c10
        c1 = omy * c01 + wy * c11
        omz * c0 + wz * c1
    end
end

@kernel function _extract_coupled_fac_kernel!(
        out_flat,
        found_dev,
        valid_dev,
        pts_dev,
        b_iono_mag_dev,
        br_over_b_dev,
        u_entries,
        cs_entries,
        pb_entries,
        plo::NTuple{3, Float64},
        phi_hi::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool},
        nx_dom::Int,
        ny_dom::Int,
        nz_dom::Int,
        n_fabs::Int,
        npts::Int,
        ibx::Int,
        iby::Int,
        ibz::Int,
        has_b_fl::Bool,
        phys_dev::P,
        has_pic_b0::Bool,
        pic_b0_dev::PB,
        fm_dev::FM,
        pic_fac_scale::Float64,
        fluid_fac_scale::Float64,
    ) where {P, PB, FM}
    idx = @index(Global, Linear)
    if idx <= npts
        @inbounds begin
            is_ready = !found_dev[idx] && valid_dev[idx]
            x = pts_dev[1, idx]
            y = pts_dev[2, idx]
            z = pts_dev[3, idx]
        end
        if is_ready
            rx_rel = active[1] ? (x - plo[1]) * inv_dx[1] : 0.0
            ry_rel = active[2] ? (y - plo[2]) * inv_dx[2] : 0.0
            rz_rel = active[3] ? (z - plo[3]) * inv_dx[3] : 0.0

            ic = active[1] ? (x == phi_hi[1] ? min(floor(Int, rx_rel), nx_dom - 1) : floor(Int, rx_rel)) : 0
            jc = active[2] ? (y == phi_hi[2] ? min(floor(Int, ry_rel), ny_dom - 1) : floor(Int, ry_rel)) : 0
            kc = active[3] ? (z == phi_hi[3] ? min(floor(Int, rz_rel), nz_dom - 1) : floor(Int, rz_rel)) : 0

            for fab_idx in 1:n_fabs
                @inbounds e_u = u_entries[fab_idx]
                lo_x = Int(e_u.valid_lo[1]); hi_x = lo_x + Int(e_u.valid_dims[1]) - 1
                lo_y = Int(e_u.valid_lo[2]); hi_y = lo_y + Int(e_u.valid_dims[2]) - 1
                lo_z = Int(e_u.valid_lo[3]); hi_z = lo_z + Int(e_u.valid_dims[3]) - 1
                if lo_x <= ic <= hi_x && lo_y <= jc <= hi_y && lo_z <= kc <= hi_z
                    u_arr = e_u.arr
                    @inbounds cs_arr = cs_entries[fab_idx].arr
                    @inbounds pb_arr = pb_entries[fab_idx].arr

                    fi = active[1] ? (rx_rel - 0.5) : 0.0
                    fj = active[2] ? (ry_rel - 0.5) : 0.0
                    fk = active[3] ? (rz_rel - 0.5) : 0.0
                    i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
                    wx = fi - i0; wy = fj - j0; wz = fk - k0
                    i1 = active[1] ? (i0 + 1) : i0
                    j1 = active[2] ? (j0 + 1) : j0
                    k1 = active[3] ? (k0 + 1) : k0

                    @inbounds use_pic = Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
                    @inbounds bi_mag = b_iono_mag_dev[idx]
                    @inbounds br_b = br_over_b_dev[idx]

                    val = 0.0
                    if use_pic
                        bx1 = _pic_trilin_dev(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1)
                        by1 = _pic_trilin_dev(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 2)
                        bz1 = _pic_trilin_dev(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 3)
                        b0_s = has_pic_b0 ? eval_pic_b0(pic_b0_dev, x, y, z) : eval_B0(fm_dev, (x, y, z))
                        bx = bx1 + Float64(b0_s[1])
                        by = by1 + Float64(b0_s[2])
                        bz = bz1 + Float64(b0_s[3])
                        bmag2 = bx * bx + by * by + bz * bz
                        if bmag2 > 1.0e-30
                            bmag = sqrt(bmag2)
                            jx, jy, jz = _trilin_curl_dev(
                                pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1, 2, 3, inv_dx, active,
                            )
                            jpar = (jx * bx + jy * by + jz * bz) / bmag
                            val = pic_fac_scale * jpar * (bi_mag / bmag) * br_b
                        end
                    else
                        bx1 = _pic_trilin_dev(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx)
                        by1 = _pic_trilin_dev(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, iby)
                        bz1 = _pic_trilin_dev(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibz)
                        b0_s = has_b_fl ? eval_b0(phys_dev, x, y, z) : eval_B0(fm_dev, (x, y, z))
                        bx = bx1 + Float64(b0_s[1])
                        by = by1 + Float64(b0_s[2])
                        bz = bz1 + Float64(b0_s[3])
                        bmag2 = bx * bx + by * by + bz * bz
                        if bmag2 > 1.0e-30
                            bmag = sqrt(bmag2)
                            jx, jy, jz = _trilin_curl_dev(
                                u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx, iby, ibz, inv_dx, active,
                            )
                            jpar = (jx * bx + jy * by + jz * bz) / bmag
                            val = fluid_fac_scale * jpar * (bi_mag / bmag) * br_b
                        end
                    end
                    @inbounds begin
                        out_flat[idx] = val
                        out_flat[npts + idx] = 1.0
                    end
                    break
                end
            end
        end
    end
end

function _gpu_extract_coupled_fac!(
        mgr::CoupledIonosphereManager{FT},
        coupled::CS,
    )::Matrix{FT} where {FT <: AbstractFloat, CS <: AbstractCoupledSimulation}
    fluid = LC.primary_solver(coupled)
    pic = LC.secondary_solver(coupled)
    fgrid = fluid.grid
    phys = fluid.phys
    has_b_fl = has_b0(phys)

    typeof(phys) <: LF.AbstractPhysics || throw(ArgumentError("Invalid fluid physics"))
    eqT = typeof(phys).parameters[1]
    ibx, iby, ibz = iBx(eqT), iBy(eqT), iBz(eqT)

    nt = mgr.solver.n_theta
    np = mgr.solver.n_phi
    npts = nt * np
    fill!(mgr.jr_buf, zero(FT))
    fill!(mgr.found_mask, false)

    active = fgrid.active_dirs
    nlev = AMReX.n_levels(fgrid)
    flat = mgr.flat_buf

    has_pic_b0 = pic.b0 !== nothing
    pure_gpu = isbitstype(typeof(mgr.field_model)) &&
        (!has_b_fl || isbitstype(typeof(phys))) &&
        (!has_pic_b0 || isbitstype(typeof(pic.b0.field)))

    if !pure_gpu
        # Fallback to pinned host staging when field models are non-isbits (e.g., spherical harmonics)
        for lev in (nlev - 1):-1:0
            fill!(flat, 0.0)
            plo = AMReX.prob_lo(fgrid, lev)
            phi_hi = AMReX.prob_hi(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)
            inv_dx = (active[1] ? 1.0 / dx[1] : 0.0, active[2] ? 1.0 / dx[2] : 0.0, active[3] ? 1.0 / dx[3] : 0.0)
            nx_dom = round(Int, (phi_hi[1] - plo[1]) / dx[1])
            ny_dom = round(Int, (phi_hi[2] - plo[2]) / dx[2])
            nz_dom = round(Int, (phi_hi[3] - plo[3]) / dx[3])

            u_mf = fluid.state_new[lev + 1]
            cs_mf = fgrid.cell_status[lev + 1]
            p_bmf = pic.center_B[lev + 1]
            geom = AMReX.geometry(fgrid, lev)
            AMReX.fill_boundary!(u_mf, geom)
            AMReX.fill_boundary!(p_bmf, geom)

            hu = AMReX.copy_mf_to_host!(AMReX.pinned_multifab(u_mf), u_mf; nghost = -1, sync = true)
            hcs = AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(cs_mf), cs_mf; nghost = -1, sync = true)
            hp = AMReX.copy_mf_to_host!(AMReX.pinned_multifab(p_bmf), p_bmf; nghost = -1, sync = true)
            AMReX.each_fab(hu) do mfi, vbx, u_arr
                cs_arr = AMReX.iarray4(hcs, mfi)
                pb_arr = AMReX.array4(hp, mfi)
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
                            bx1 = LP._pic_trilin(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 1)
                            by1 = LP._pic_trilin(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 2)
                            bz1 = LP._pic_trilin(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, 3)
                            b0_s = has_pic_b0 ? eval_pic_b0(pic.b0.field, x, y, z) : eval_B0(mgr.field_model, (x, y, z))
                            bx = bx1 + Float64(b0_s[1]); by = by1 + Float64(b0_s[2]); bz = bz1 + Float64(b0_s[3])
                            bmag2 = bx * bx + by * by + bz * bz
                            if bmag2 > 1.0e-30
                                bmag = sqrt(bmag2)
                                jx, jy, jz = LP._pic_trilin_curl(pb_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, inv_dx, active)
                                flat[idx] = mgr.pic_fac_scale * ((jx * bx + jy * by + jz * bz) / bmag) * (mgr.b_iono_mag[idx] / bmag) * mgr.br_over_b[idx]
                            end
                        else
                            bx1 = LF._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx)
                            by1 = LF._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, iby)
                            bz1 = LF._trilin_scalar(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibz)
                            b0_s = has_b_fl ? eval_b0(phys, x, y, z) : eval_B0(mgr.field_model, (x, y, z))
                            bx = bx1 + Float64(b0_s[1]); by = by1 + Float64(b0_s[2]); bz = bz1 + Float64(b0_s[3])
                            bmag2 = bx * bx + by * by + bz * bz
                            if bmag2 > 1.0e-30
                                bmag = sqrt(bmag2)
                                jx, jy, jz = LF._trilin_curl_b1(u_arr, i0, j0, k0, i1, j1, k1, wx, wy, wz, ibx, iby, ibz, inv_dx, active)
                                flat[idx] = mgr.fluid_fac_scale * ((jx * bx + jy * by + jz * bz) / bmag) * (mgr.b_iono_mag[idx] / bmag) * mgr.br_over_b[idx]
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
                        mgr.jr_buf[mod1(idx, nt), fld1(idx, nt)] = FT(flat[idx] / cnt)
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

    # Pure GPU path
    pts_h = Matrix{Float64}(undef, 3, npts)
    @inbounds for idx in 1:npts
        p = mgr.sample_pts[idx]
        pts_h[1, idx] = Float64(p[1])
        pts_h[2, idx] = Float64(p[2])
        pts_h[3, idx] = Float64(p[3])
    end

    d_u0_probe = _get_desc(fluid.state_new[1])
    backend = KA.get_backend(d_u0_probe.entries)
    pts_dev = adapt(backend, pts_h)
    valid_dev = adapt(backend, Vector{Bool}(mgr.pt_valid))
    b_iono_dev = adapt(backend, Vector{Float64}(mgr.b_iono_mag))
    br_over_b_dev = adapt(backend, Vector{Float64}(mgr.br_over_b))
    found_h = Vector{Bool}(undef, npts)
    found_dev = KA.zeros(backend, Bool, npts)
    out_dev = KA.zeros(backend, Float64, 2 * npts)
    phys_dev = has_b_fl ? phys : nothing
    pic_b0_dev = has_pic_b0 ? pic.b0.field : nothing

    for lev in (nlev - 1):-1:0
        plo = AMReX.prob_lo(fgrid, lev)
        phi_hi = AMReX.prob_hi(fgrid, lev)
        dx = AMReX.cell_size(fgrid, lev)
        inv_dx = (active[1] ? 1.0 / dx[1] : 0.0, active[2] ? 1.0 / dx[2] : 0.0, active[3] ? 1.0 / dx[3] : 0.0)
        nx_dom = round(Int, (phi_hi[1] - plo[1]) / dx[1])
        ny_dom = round(Int, (phi_hi[2] - plo[2]) / dx[2])
        nz_dom = round(Int, (phi_hi[3] - plo[3]) / dx[3])

        u_mf = fluid.state_new[lev + 1]
        cs_mf = fgrid.cell_status[lev + 1]
        p_bmf = pic.center_B[lev + 1]
        geom = AMReX.geometry(fgrid, lev)
        d_u = _get_desc(u_mf)
        d_cs = _get_desc(cs_mf)
        d_pb = _get_desc(p_bmf)

        _with_ext_stream() do
            AMReX.fill_boundary!(u_mf, geom)
            AMReX.fill_boundary!(p_bmf, geom)
            fill!(out_dev, 0.0)
            copyto!(found_h, mgr.found_mask)
            copyto!(found_dev, found_h)
            if d_u.n_fabs > 0 && npts > 0
                _extract_coupled_fac_kernel!(backend, 128)(
                    out_dev, found_dev, valid_dev, pts_dev, b_iono_dev, br_over_b_dev,
                    d_u.entries, d_cs.entries, d_pb.entries,
                    plo, phi_hi, dx, inv_dx, active, nx_dom, ny_dom, nz_dom,
                    d_u.n_fabs, npts, ibx, iby, ibz,
                    has_b_fl, phys_dev, has_pic_b0, pic_b0_dev, mgr.field_model,
                    Float64(mgr.pic_fac_scale), Float64(mgr.fluid_fac_scale);
                    ndrange = npts,
                )
            end
        end

        copyto!(flat, out_dev)
        AMReX.parallel_reduce_sum_real_vec!(flat)

        all_done = true
        @inbounds for idx in 1:npts
            if !mgr.found_mask[idx]
                cnt = flat[npts + idx]
                if cnt > 0.0
                    mgr.jr_buf[mod1(idx, nt), fld1(idx, nt)] = FT(flat[idx] / cnt)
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
