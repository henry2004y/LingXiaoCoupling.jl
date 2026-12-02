# ==============================================================================
# Dynamic Kinetic Regions, Detectors, & Kinetic-Weighted Load Balancing
# ==============================================================================

const _DYN_NEW_CELL_BIT = Int32(30)

# ------------------------------------------------------------------------------
# Physics Detectors (<: AbstractRegionDetector)
# ------------------------------------------------------------------------------

"""
    CurrentDensityDetector(; threshold, b_floor = 1e-12, relative = true, level = nothing)

Region detector flagging cells where discrete current density `|∇×B₁|` meets or exceeds
`threshold`. When `relative = true`, normalizes by `|B_tot| + b_floor` (comparing
`|∇×B₁| / (|B_tot| + b_floor) >= threshold`). Supports single-fluid MHD, multi-ion MHD,
and multi-fluid moment equations exposing magnetic field components.
"""
struct CurrentDensityDetector <: AbstractRegionDetector
    threshold::Float64
    b_floor::Float64
    relative::Bool
    level::Union{Nothing, Int}
end

function CurrentDensityDetector(;
        threshold::Real,
        b_floor::Real = 1.0e-12,
        relative::Bool = true,
        level::Union{Nothing, Integer} = nothing,
    )
    th = Float64(threshold)
    bf = Float64(b_floor)
    th >= 0.0 || throw(ArgumentError("CurrentDensityDetector: threshold must be >= 0, got $th"))
    bf >= 0.0 || throw(ArgumentError("CurrentDensityDetector: b_floor must be >= 0, got $bf"))
    lev = level === nothing ? nothing : Int(level)
    return CurrentDensityDetector(th, bf, relative, lev)
end

"""
    MagneticShearDetector(; threshold, b_floor = 1e-12, level = nothing)

Region detector flagging magnetic shear / reconnection X-line cells where adjacent cells
along any active spatial axis exhibit strong directional reversal of `B`:
`max_d (1 - dot(B_{i-1}, B_{i+1}) / (|B_{i-1}| |B_{i+1}| + b_floor^2)) >= threshold`.
Values range from `0` in uniform fields to `2` across a 180-degree current sheet reversal.
"""
struct MagneticShearDetector <: AbstractRegionDetector
    threshold::Float64
    b_floor::Float64
    level::Union{Nothing, Int}
end

function MagneticShearDetector(;
        threshold::Real,
        b_floor::Real = 1.0e-12,
        level::Union{Nothing, Integer} = nothing,
    )
    th = Float64(threshold)
    bf = Float64(b_floor)
    th >= 0.0 || throw(ArgumentError("MagneticShearDetector: threshold must be >= 0, got $th"))
    bf >= 0.0 || throw(ArgumentError("MagneticShearDetector: b_floor must be >= 0, got $bf"))
    lev = level === nothing ? nothing : Int(level)
    return MagneticShearDetector(th, bf, lev)
end

"""
    PressureGradientDetector(; threshold, p_floor = 1e-12, relative = true, level = nothing)

Region detector flagging shocks and steep pressure discontinuities using central-difference
`|∇P|`. When `relative = true`, compares `|∇P| * min_d(dx_d) / (|P| + p_floor) >= threshold`;
otherwise compares `|∇P| >= threshold`.
"""
struct PressureGradientDetector <: AbstractRegionDetector
    threshold::Float64
    p_floor::Float64
    relative::Bool
    level::Union{Nothing, Int}
end

function PressureGradientDetector(;
        threshold::Real,
        p_floor::Real = 1.0e-12,
        relative::Bool = true,
        level::Union{Nothing, Integer} = nothing,
    )
    th = Float64(threshold)
    pf = Float64(p_floor)
    th >= 0.0 || throw(ArgumentError("PressureGradientDetector: threshold must be >= 0, got $th"))
    pf >= 0.0 || throw(ArgumentError("PressureGradientDetector: p_floor must be >= 0, got $pf"))
    lev = level === nothing ? nothing : Int(level)
    return PressureGradientDetector(th, pf, relative, lev)
end

"""
    CompositeDetector(detectors; mode = :any)

Combine multiple [`AbstractRegionDetector`](@ref) instances using logical `:any` (union) or
`:all` (intersection).
"""
struct CompositeDetector <: AbstractRegionDetector
    detectors::Vector{AbstractRegionDetector}
    mode::Symbol
end

function CompositeDetector(detectors::AbstractVector{<:AbstractRegionDetector}; mode::Symbol = :any)
    isempty(detectors) && throw(ArgumentError("CompositeDetector requires at least one detector."))
    mode in (:any, :all) || throw(ArgumentError("CompositeDetector: mode must be :any or :all, got $(repr(mode))"))
    return CompositeDetector(AbstractRegionDetector[d for d in detectors], mode)
end

function CompositeDetector(detectors::Tuple{Vararg{AbstractRegionDetector}}; mode::Symbol = :any)
    isempty(detectors) && throw(ArgumentError("CompositeDetector requires at least one detector."))
    mode in (:any, :all) || throw(ArgumentError("CompositeDetector: mode must be :any or :all, got $(repr(mode))"))
    return CompositeDetector(AbstractRegionDetector[d for d in detectors], mode)
end

"""
    FunctionDetector(fn; level = nothing)

Region detector wrapping a user predicate `fn(fluid, lev, i, j, k)::Bool`.
"""
struct FunctionDetector{F} <: AbstractRegionDetector
    fn::F
    level::Union{Nothing, Int}
end

FunctionDetector(fn; level::Union{Nothing, Integer} = nothing) =
    FunctionDetector{typeof(fn)}(fn, level === nothing ? nothing : Int(level))

@inline function _fluid_cell_pressure(u_arr, i::Int, j::Int, k::Int, ::Type{Eq})::Float64 where {Eq}
    if Eq <: AbstractSingleFluidMhd
        return Float64(u_arr[i, j, k, iP(Eq)]) + (use_pe(Eq) ? Float64(u_arr[i, j, k, iPe(Eq)]) : 0.0)
    elseif Eq <: MultiIonEq
        p = use_pe(Eq) ? Float64(u_arr[i, j, k, iPe(Eq)]) : 0.0
        for f in 1:nfluid(Eq)
            p += Float64(u_arr[i, j, k, iFluidP(Eq, f)])
        end
        return p
    elseif Eq <: Union{FiveMomentEq, SixMomentEq}
        p = 0.0
        for f in 1:nfluid(Eq)
            p += Float64(u_arr[i, j, k, iFluidP(Eq, f)])
        end
        return p
    elseif Eq <: TenMomentEq
        p = 0.0
        for f in 1:nfluid(Eq)
            pxx = Float64(u_arr[i, j, k, iFluidPxx(Eq, f)])
            pyy = Float64(u_arr[i, j, k, iFluidPyy(Eq, f)])
            pzz = Float64(u_arr[i, j, k, iFluidPzz(Eq, f)])
            p += (pxx + pyy + pzz) / 3.0
        end
        return p
    end
    return Float64(u_arr[i, j, k, 1])
end

@inline function _fd_stencil_bounds(u_arr, i::Int, j::Int, k::Int, ndim::Int)
    ax1, ax2, ax3 = axes(u_arr, 1), axes(u_arr, 2), axes(u_arr, 3)
    im = max(i - 1, first(ax1))
    ip = min(i + 1, last(ax1))
    jm = ndim >= 2 ? max(j - 1, first(ax2)) : j
    jp = ndim >= 2 ? min(j + 1, last(ax2)) : j
    km = ndim >= 3 ? max(k - 1, first(ax3)) : k
    kp = ndim >= 3 ? min(k + 1, last(ax3)) : k
    return im, ip, jm, jp, km, kp
end

@inline function _detect_cell(
        d::CurrentDensityDetector,
        fluid::FluidSolver{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    _ = fluid, lev
    use_b(Eq) || return false
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)
    im, ip, jm, jp, km, kp = _fd_stencil_bounds(u_arr, i, j, k, ndim)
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

@inline function _pair_shear(
        u_arr, im::Int, jm::Int, km::Int, ip::Int, jp::Int, kp::Int,
        ibx::Int, iby::Int, ibz::Int, bfloor2::Float64,
    )::Float64
    @inbounds begin
        bxm = Float64(u_arr[im, jm, km, ibx])
        bym = Float64(u_arr[im, jm, km, iby])
        bzm = Float64(u_arr[im, jm, km, ibz])
        bxp = Float64(u_arr[ip, jp, kp, ibx])
        byp = Float64(u_arr[ip, jp, kp, iby])
        bzp = Float64(u_arr[ip, jp, kp, ibz])
    end
    mm = sqrt(bxm * bxm + bym * bym + bzm * bzm)
    mp = sqrt(bxp * bxp + byp * byp + bzp * bzp)
    denom = mm * mp + bfloor2
    return 1.0 - (bxm * bxp + bym * byp + bzm * bzp) / denom
end

@inline function _detect_cell(
        d::MagneticShearDetector,
        fluid::FluidSolver{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    _ = fluid, dx, lev
    use_b(Eq) || return false
    ibx, iby, ibz = iBx(Eq), iBy(Eq), iBz(Eq)
    im, ip, jm, jp, km, kp = _fd_stencil_bounds(u_arr, i, j, k, ndim)
    bf2 = d.b_floor * d.b_floor
    smax = _pair_shear(u_arr, im, j, k, ip, j, k, ibx, iby, ibz, bf2)
    if ndim >= 2
        smax = max(smax, _pair_shear(u_arr, i, jm, k, i, jp, k, ibx, iby, ibz, bf2))
    end
    if ndim >= 3
        smax = max(smax, _pair_shear(u_arr, i, j, km, i, j, kp, ibx, iby, ibz, bf2))
    end
    return smax >= d.threshold
end

@inline function _detect_cell(
        d::PressureGradientDetector,
        fluid::FluidSolver{Eq},
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool where {Eq}
    _ = fluid, lev
    im, ip, jm, jp, km, kp = _fd_stencil_bounds(u_arr, i, j, k, ndim)
    dp_dx = ip > im ? (_fluid_cell_pressure(u_arr, ip, j, k, Eq) - _fluid_cell_pressure(u_arr, im, j, k, Eq)) / ((ip - im) * dx[1]) : 0.0
    dp_dy = (ndim >= 2 && jp > jm) ? (_fluid_cell_pressure(u_arr, i, jp, k, Eq) - _fluid_cell_pressure(u_arr, i, jm, k, Eq)) / ((jp - jm) * dx[2]) : 0.0
    dp_dz = (ndim >= 3 && kp > km) ? (_fluid_cell_pressure(u_arr, i, j, kp, Eq) - _fluid_cell_pressure(u_arr, i, j, km, Eq)) / ((kp - km) * dx[3]) : 0.0
    gradp = sqrt(dp_dx * dp_dx + dp_dy * dp_dy + dp_dz * dp_dz)
    if d.relative
        p0 = abs(_fluid_cell_pressure(u_arr, i, j, k, Eq))
        dx_eff = ndim == 1 ? dx[1] : (ndim == 2 ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3]))
        return (gradp * dx_eff / (p0 + d.p_floor)) >= d.threshold
    end
    return gradp >= d.threshold
end

function _detect_cell(
        d::CompositeDetector,
        fluid::FluidSolver,
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool
    if d.mode === :any
        for sub in d.detectors
            _detect_cell(sub, fluid, u_arr, dx, ndim, lev, i, j, k) && return true
        end
        return false
    end
    for sub in d.detectors
        _detect_cell(sub, fluid, u_arr, dx, ndim, lev, i, j, k) || return false
    end
    return true
end

@inline function _detect_cell(
        d::FunctionDetector,
        fluid::FluidSolver,
        u_arr,
        dx::NTuple{3, Float64},
        ndim::Int,
        lev::Int,
        i::Int,
        j::Int,
        k::Int,
    )::Bool
    _ = u_arr, dx, ndim
    return Bool(d.fn(fluid, lev, i, j, k))
end

# ------------------------------------------------------------------------------
# Bounding-Box Extraction, Merging, & MPI Synchronization
# ------------------------------------------------------------------------------

@inline _box_bounds(b::BoxShape) = (getfield(b, :center) .- getfield(b, :half_extents), getfield(b, :center) .+ getfield(b, :half_extents))

function _make_box_shape(lo::NTuple{3, Float64}, hi::NTuple{3, Float64})::BoxShape{Float64}
    return BoxShape(lo, hi)
end

@inline function _boxes_within_distance(
        a_lo::NTuple{3, Float64}, a_hi::NTuple{3, Float64},
        b_lo::NTuple{3, Float64}, b_hi::NTuple{3, Float64},
        dist::Float64,
    )::Bool
    return (a_lo[1] <= b_hi[1] + dist && b_lo[1] <= a_hi[1] + dist) &&
        (a_lo[2] <= b_hi[2] + dist && b_lo[2] <= a_hi[2] + dist) &&
        (a_lo[3] <= b_hi[3] + dist && b_lo[3] <= a_hi[3] + dist)
end

@inline function _box_volume(lo::NTuple{3, Float64}, hi::NTuple{3, Float64})::Float64
    return max(0.0, hi[1] - lo[1]) * max(0.0, hi[2] - lo[2]) * max(0.0, hi[3] - lo[3])
end

function _merge_and_cap_boxes(
        raw_boxes::Vector{BoxShape{Float64}},
        merge_distance::Float64,
        max_boxes::Int,
    )::Vector{BoxShape{Float64}}
    isempty(raw_boxes) && return BoxShape{Float64}[]
    bounds = Vector{NTuple{2, NTuple{3, Float64}}}(undef, length(raw_boxes))
    for idx in eachindex(raw_boxes)
        lo, hi = _box_bounds(raw_boxes[idx])
        bounds[idx] = ((Float64(lo[1]), Float64(lo[2]), Float64(lo[3])), (Float64(hi[1]), Float64(hi[2]), Float64(hi[3])))
    end
    sort!(bounds; by = x -> (x[1][1], x[1][2], x[1][3], x[2][1], x[2][2], x[2][3]))

    merged = true
    while merged && length(bounds) > 1
        merged = false
        i = 1
        while i <= length(bounds)
            j = i + 1
            while j <= length(bounds)
                if _boxes_within_distance(bounds[i][1], bounds[i][2], bounds[j][1], bounds[j][2], merge_distance)
                    nlo = min.(bounds[i][1], bounds[j][1])
                    nhi = max.(bounds[i][2], bounds[j][2])
                    bounds[i] = (nlo, nhi)
                    deleteat!(bounds, j)
                    merged = true
                else
                    j += 1
                end
            end
            i += 1
        end
    end

    while length(bounds) > max_boxes
        best_i, best_j = 1, 2
        best_added = Inf
        for i in 1:(length(bounds) - 1), j in (i + 1):length(bounds)
            alo, ahi = bounds[i]
            blo, bhi = bounds[j]
            ulo = min.(alo, blo)
            uhi = max.(ahi, bhi)
            added = _box_volume(ulo, uhi) - (_box_volume(alo, ahi) + _box_volume(blo, bhi))
            if added < best_added
                best_added = added
                best_i = i
                best_j = j
            end
        end
        nlo = min.(bounds[best_i][1], bounds[best_j][1])
        nhi = max.(bounds[best_i][2], bounds[best_j][2])
        bounds[best_i] = (nlo, nhi)
        deleteat!(bounds, best_j)
    end

    sort!(bounds; by = x -> (x[1][1], x[1][2], x[1][3], x[2][1], x[2][2], x[2][3]))
    return [_make_box_shape(lo, hi) for (lo, hi) in bounds]
end

"""
    detect_kinetic_boxes(fluid::FluidSolver, detector::AbstractRegionDetector;
                         pad_cells = 1, merge_distance = 0.0, max_boxes = 32,
                         level = nothing) -> Vector{BoxShape{Float64}}

Evaluate `detector` across active leaf cells of `fluid`, group flagged cells into
axis-aligned [`BoxShape{Float64}`](@ref) patches padded by `pad_cells`, merge boxes within
`merge_distance` (greedily capping to `max_boxes`), and synchronize across MPI ranks so every
rank returns the identical global box list.
"""
function detect_kinetic_boxes(
        fluid::FluidSolver,
        detector::AbstractRegionDetector;
        pad_cells::Int = 1,
        merge_distance::Real = 0.0,
        max_boxes::Int = 32,
        level::Union{Nothing, Integer} = nothing,
    )::Vector{BoxShape{Float64}}
    pad_cells >= 0 || throw(ArgumentError("detect_kinetic_boxes: pad_cells must be >= 0, got $pad_cells"))
    mdist = Float64(merge_distance)
    mdist >= 0.0 || throw(ArgumentError("detect_kinetic_boxes: merge_distance must be >= 0, got $mdist"))
    max_boxes >= 1 || throw(ArgumentError("detect_kinetic_boxes: max_boxes must be >= 1, got $max_boxes"))

    fgrid = fluid.grid
    nlev = n_levels(fgrid)
    det_lev = if level !== nothing
        Int(level)
    elseif hasfield(typeof(detector), :level) && getfield(detector, :level) !== nothing
        Int(getfield(detector, :level))
    else
        nlev - 1
    end
    0 <= det_lev < nlev || throw(ArgumentError("detect_kinetic_boxes: level $det_lev out of [0, $(nlev - 1)]"))

    fill_ghost_cells!(fluid, fluid.time)

    L = det_lev + 1
    ndim = fgrid.ndim
    mf = fluid.state_new[L]
    cs = fgrid.cell_status[L]
    plo = AMReX.prob_lo(fgrid, det_lev)
    dx = AMReX.cell_size(fgrid, det_lev)
    dom_lo = fgrid.config.prob_lo
    dom_hi = fgrid.config.prob_hi
    check_leaf = det_lev < (nlev - 1)

    local_boxes = BoxShape{Float64}[]
    if _is_gpu_grid(fgrid)
        _gpu_detect_kinetic_boxes_local!(local_boxes, fluid, detector, det_lev, pad_cells)
    else
        AMReX.each_fab(mf) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs, mfi)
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
            if check_leaf && !Bit.is_true_leaf(st)
                continue
            end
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
    end

    merged_local = _merge_and_cap_boxes(local_boxes, mdist, max_boxes)
    nprocs = Int(AMReX.parallel_nprocs())
    nprocs <= 1 && return merged_local

    stride = 6 * max_boxes
    send_buf = fill(NaN, stride)
    for (idx, b) in enumerate(merged_local)
        base = 6 * (idx - 1)
        lo, hi = _box_bounds(b)
        send_buf[base + 1] = Float64(lo[1])
        send_buf[base + 2] = Float64(lo[2])
        send_buf[base + 3] = Float64(lo[3])
        send_buf[base + 4] = Float64(hi[1])
        send_buf[base + 5] = Float64(hi[2])
        send_buf[base + 6] = Float64(hi[3])
    end
    recv_buf = fill(NaN, stride * nprocs)
    AMReX.parallel_allgather!(recv_buf, send_buf; n_per_rank = stride)

    all_boxes = BoxShape{Float64}[]
    for r in 0:(nprocs - 1)
        rbase = r * stride
        for idx in 1:max_boxes
            base = rbase + 6 * (idx - 1)
            lx = recv_buf[base + 1]
            isnan(lx) && break
            push!(
                all_boxes,
                _make_box_shape(
                    (lx, recv_buf[base + 2], recv_buf[base + 3]),
                    (recv_buf[base + 4], recv_buf[base + 5], recv_buf[base + 6]),
                ),
            )
        end
    end
    return _merge_and_cap_boxes(all_boxes, mdist, max_boxes)
end

# ------------------------------------------------------------------------------
# Dynamic Coupling Region Update & Delta Particle/Field Seeding
# ------------------------------------------------------------------------------

function _find_dynamic_shape(region::CouplingRegion)
    for sh in region.shapes
        sh isa DynamicRegionShape && return sh
    end
    throw(ArgumentError("CouplingRegion does not contain a DynamicRegionShape."))
end

function _snapshot_kinetic_occupancy(fgrid::FluidGrid)
    nlev = n_levels(fgrid)
    old_mfs = Vector{AMReX.JliMultiFabAllocated}(undef, nlev)
    is_gpu = _is_gpu_grid(fgrid)
    for lev in 0:(nlev - 1)
        dst = AMReX.allocate_cell_imf(fgrid, lev, 1, 0)
        src = fgrid.cell_status[lev + 1]
        if is_gpu
            _gpu_snapshot_kinetic_occupancy!(dst, src)
        else
            AMReX.each_fab(dst) do mfi, vbx, d_arr
                s_arr = AMReX.iarray4(src, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = s_arr[i, j, k, 1]
                    d_arr[i, j, k, 1] = (Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st)) ? Int32(1) : Int32(0)
                end
            end
        end
        old_mfs[lev + 1] = dst
    end
    return old_mfs
end

function _tag_new_cells_bit!(
        target_cs::Vector{AMReX.JliMultiFabAllocated},
        old_occ::Vector{AMReX.JliMultiFabAllocated},
    )
    bit_mask = Int32(1) << _DYN_NEW_CELL_BIT
    if !isempty(target_cs) && _is_gpu_mf(target_cs[1])
        _gpu_tag_new_cells_bit!(target_cs, old_occ, bit_mask)
        return nothing
    end
    nlev = length(target_cs)
    for lev in 1:nlev
        AMReX.each_fab(target_cs[lev]) do mfi, vbx, st_arr
            o_arr = AMReX.iarray4(old_occ[lev], mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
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
    return nothing
end

function _clear_new_cells_bit!(target_cs::Vector{AMReX.JliMultiFabAllocated})
    clear_mask = ~(Int32(1) << _DYN_NEW_CELL_BIT)
    if !isempty(target_cs) && _is_gpu_mf(target_cs[1])
        _gpu_clear_new_cells_bit!(target_cs, clear_mask)
        return nothing
    end
    for mf in target_cs
        AMReX.each_fab(mf) do _, vbx, st_arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st_arr[i, j, k, 1] = st_arr[i, j, k, 1] & clear_mask
            end
        end
    end
    return nothing
end

function _sync_newly_activated_hybrid_fields!(
        fluid::FluidSolver{Eq},
        pic::HybridSimulation,
        bridge::UnitBridge,
        cfg::CouplingConfig,
    ) where {Eq}
    if _is_gpu_grid(fluid.grid)
        _gpu_sync_newly_activated_hybrid_fields!(fluid, pic, bridge, cfg)
        return nothing
    end
    _ = cfg
    nlev = n_levels(fluid.grid)
    phys = fluid.phys
    has_fb0 = has_b0(phys)
    has_pb0 = pic.b0 !== nothing
    s_B = bridge.s_B
    s_P = bridge.s_P
    use_pe_eq = pic.solver_cfg.use_electron_pressure_eq
    te_ti = cfg.Te_Ti_ratio

    for lev in 0:(nlev - 1)
        src = fluid.state_new[lev + 1]
        cs = pic.grid.cell_status[lev + 1]
        cB = pic.center_B[lev + 1]
        cPe = pic.center_Pe_state[lev + 1]
        pb0 = has_pb0 ? pic.b0.center_B0[lev + 1] : cB
        plo = AMReX.prob_lo(fluid.grid, lev)
        dx = AMReX.cell_size(fluid.grid, lev)
        AMReX.each_fab(cB) do mfi, vbx, b_arr
            u_arr = AMReX.array4(src, mfi)
            cs_arr = AMReX.iarray4(cs, mfi)
            pe_arr = AMReX.array4(cPe, mfi)
            b0_arr = AMReX.array4(pb0, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = cs_arr[i, j, k, 1]
                Bit.check_bit(st, _DYN_NEW_CELL_BIT) || continue
                _, _, _, _, bx, by, bz, p, pe_mhd = _mhd_bulk_state(u_arr, u_arr, i, j, k, 1.0, false, Eq)
                if has_fb0
                    xc, yc, zc = cell_center(plo, dx, i, j, k)
                    bx0, by0, bz0 = eval_b0(phys, xc, yc, zc)
                    bx += bx0
                    by += by0
                    bz += bz0
                end
                bxp = bx * s_B - (has_pb0 ? b0_arr[i, j, k, 1] : 0.0)
                byp = by * s_B - (has_pb0 ? b0_arr[i, j, k, 2] : 0.0)
                bzp = bz * s_B - (has_pb0 ? b0_arr[i, j, k, 3] : 0.0)
                b_arr[i, j, k, 1] = bxp
                b_arr[i, j, k, 2] = byp
                b_arr[i, j, k, 3] = bzp
                if use_pe_eq
                    pe_arr[i, j, k, 1] = _mhd_pe_value(p, pe_mhd, Eq, te_ti) * s_P
                end
            end
        end
    end
    return nothing
end

function _update_pic_dynamic_delta!(
        sim::Union{CoupledMhdPicSimulation, CoupledSimulation{<:FluidSolver, HybridSimulation}},
        old_occ::Vector{AMReX.JliMultiFabAllocated};
        reseed_new_cells::Bool,
        prune_deactivated::Bool,
    )
    fluid = primary_solver(sim)
    pic = secondary_solver(sim)
    _tag_new_cells_bit!(pic.grid.cell_status, old_occ)
    try
        if reseed_new_cells
            _fill_seed_arrays_from_fluid!(sim.adapter_state, fluid, pic, sim.snapshot, sim.unit_bridge, sim.config, 1.0)
            nspec = length(pic.species)
            total_mass_w = sum(sp -> sp.config.density, pic.species)
            inv_total = total_mass_w > 0.0 ? inv(total_mass_w) : 1.0
            for sp in pic.species
                sp.config.is_neutral && continue
                w_frac = nspec == 1 ? 1.0 : (sp.config.density * inv_total)
                populate_cells_from_arrays!(
                    sp, pic.grid,
                    sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth,
                    st -> !Bit.is_refined(st) && !Bit.is_body(st) && Bit.check_bit(st, _DYN_NEW_CELL_BIT);
                    weight_scale = w_frac,
                )
            end
            _sync_newly_activated_hybrid_fields!(fluid, pic, sim.unit_bridge, sim.config)
        end
    finally
        _clear_new_cells_bit!(pic.grid.cell_status)
    end
    if prune_deactivated
        _fill_seed_arrays_from_fluid!(sim.adapter_state, fluid, pic, sim.snapshot, sim.unit_bridge, sim.config, 1.0)
        for sp in pic.species
            sp.config.is_neutral && continue
            prune_and_refresh_buffer_particles!(
                sp, pic.grid,
                sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth;
                prune_exterior = true, refresh_buffer = false, weight_scale = 1.0,
            )
        end
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = false)
    return nothing
end

function _update_pic_dynamic_delta!(
        sim::CoupledSimulation{<:FluidSolver, <:FullPICSimulation},
        old_occ::Vector{AMReX.JliMultiFabAllocated};
        reseed_new_cells::Bool,
        prune_deactivated::Bool,
    )
    fluid = primary_solver(sim)
    pic = secondary_solver(sim)
    _tag_new_cells_bit!(pic.grid.cell_status, old_occ)
    try
        if reseed_new_cells
            for (s, sp) in enumerate(pic.species)
                sp.config.is_neutral && continue
                _fill_fullpic_species_seed!(sim.adapter_state, fluid, pic, sim.snapshot, sim.unit_bridge, sim.config, 1.0, s)
                populate_cells_from_arrays!(
                    sp, pic.grid,
                    sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth,
                    st -> !Bit.is_refined(st) && !Bit.is_body(st) && Bit.check_bit(st, _DYN_NEW_CELL_BIT);
                    weight_scale = 1.0,
                )
            end
        end
    finally
        _clear_new_cells_bit!(pic.grid.cell_status)
    end
    if prune_deactivated
        for (s, sp) in enumerate(pic.species)
            sp.config.is_neutral && continue
            _fill_fullpic_species_seed!(sim.adapter_state, fluid, pic, sim.snapshot, sim.unit_bridge, sim.config, 1.0, s)
            prune_and_refresh_buffer_particles!(
                sp, pic.grid,
                sim.adapter_state.seed_rho, sim.adapter_state.seed_u, sim.adapter_state.seed_uth;
                prune_exterior = true, refresh_buffer = false, weight_scale = 1.0,
            )
        end
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = false)
    return nothing
end

function _update_pic_dynamic_delta!(
        sim::CoupledSimulation,
        old_occ::Vector{AMReX.JliMultiFabAllocated};
        reseed_new_cells::Bool,
        prune_deactivated::Bool,
    )
    _ = old_occ, reseed_new_cells, prune_deactivated
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = false)
    sync_fluid_to_kinetic_state!(sim, 1.0; mode = :buffer)
    return nothing
end

"""
    update_dynamic_region!(sim::AbstractSharedGridCoupling, source;
                           pad_cells = 1, merge_distance = 0.0, max_boxes = 32,
                           reseed_new_cells = true, prune_deactivated = true) -> Vector{BoxShape{Float64}}

Update the [`DynamicRegionShape`](@ref) inside `coupling_region(sim)` using either an
[`AbstractRegionDetector`](@ref) (`source`) or an explicit vector of `BoxShape`s. Re-marks cell/node
status bits and SDF weights, seeds only newly activated kinetic cells (`new && !old`) while
leaving existing interior active state untouched, and optionally prunes deactivated exterior
particles.
"""
function update_dynamic_region!(
        sim::AbstractSharedGridCoupling,
        source;
        pad_cells::Int = 1,
        merge_distance::Real = 0.0,
        max_boxes::Int = 32,
        reseed_new_cells::Bool = true,
        prune_deactivated::Bool = true,
    )::Vector{BoxShape{Float64}}
    reg = coupling_region(sim)
    dyn = _find_dynamic_shape(reg)
    fluid = primary_solver(sim)
    fgrid = fluid.grid

    boxes = if source isa AbstractRegionDetector
        detect_kinetic_boxes(
            fluid, source;
            pad_cells = pad_cells, merge_distance = merge_distance, max_boxes = max_boxes,
        )
    elseif source isa AbstractVector{<:BoxShape}
        BoxShape{Float64}[
            let (lo, hi) = _box_bounds(b)
                _make_box_shape(Float64.(Tuple(lo)), Float64.(Tuple(hi)))
            end
            for b in source
        ]
    else
        throw(ArgumentError("update_dynamic_region!: expected AbstractRegionDetector or Vector{<:BoxShape}, got $(typeof(source))"))
    end

    old_occ = _snapshot_kinetic_occupancy(fgrid)
    set_boxes!(dyn, boxes)

    if sim isa CoupledMhdPicSimulation
        mark_pic_region!(sim)
    else
        levs = active_coupling_levels(fgrid, sim.config)
        sec_grid = grid(secondary_solver(sim))
        if hasfield(typeof(sec_grid), :cell_status)
            mark_coupling_region!(fgrid.cell_status, sec_grid.cell_status, fgrid, reg; levels = levs)
        else
            mark_coupling_region!(fgrid.cell_status, fgrid, reg; levels = levs)
        end
        if hasfield(typeof(sec_grid), :node_status)
            _mark_pic_node_region!(sec_grid, reg; levels = levs)
        end
        _ensure_sdf_weights!(sim.sdf_weights, fgrid, reg)
    end

    _update_pic_dynamic_delta!(
        sim, old_occ;
        reseed_new_cells = reseed_new_cells,
        prune_deactivated = prune_deactivated,
    )
    return boxes
end

# ------------------------------------------------------------------------------
# Kinetic-Weighted Load Balancing
# ------------------------------------------------------------------------------

"""
    LoadBalanceWeights(; fluid_cell = 1.0, kinetic_active_cell = 10.0,
                       kinetic_buffer_cell = 4.0, particle = 0.5)

Per-cell and per-particle cost weights used by [`compute_box_costs`](@ref),
[`compute_load_imbalance`](@ref), and [`rebalance_coupled!`](@ref).
"""
Base.@kwdef struct LoadBalanceWeights
    fluid_cell::Float64 = 1.0
    kinetic_active_cell::Float64 = 10.0
    kinetic_buffer_cell::Float64 = 4.0
    particle::Float64 = 0.5
end

"""
    compute_box_costs(sim::AbstractSharedGridCoupling, lev::Integer,
                      weights::LoadBalanceWeights = LoadBalanceWeights()) -> Vector{Float64}

Compute the MPI-global computational cost weight for every AMReX box at level `lev`,
combining background fluid cell cost, active/buffer kinetic cell cost, and local kinetic
particle counts via `AMReX.parallel_reduce_sum_real_vec!`.
"""
function compute_box_costs(
        sim::AbstractSharedGridCoupling,
        lev::Integer,
        weights::LoadBalanceWeights = LoadBalanceWeights(),
    )::Vector{Float64}
    fluid = primary_solver(sim)
    sec = secondary_solver(sim)
    l = Int(lev)
    fgrid = fluid.grid
    ba = AMReX.box_array(fgrid, l)
    n_boxes = Int(AMReX.size(ba))
    costs = zeros(Float64, n_boxes)

    cs = fgrid.cell_status[l + 1]
    wf = weights.fluid_cell
    wa = weights.kinetic_active_cell
    wb = weights.kinetic_buffer_cell
    wp = weights.particle

    has_species = wp > 0.0 &&
        hasfield(typeof(sec), :species) &&
        !isempty(getfield(sec, :species)) &&
        hasfield(typeof(first(getfield(sec, :species))), :pc)
    if _is_gpu_grid(fgrid)
        _gpu_compute_box_cell_costs!(costs, cs, wf, wa, wb)
        if has_species
            AMReX.each_fab(cs) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                c_p = 0.0
                for sp in getfield(sec, :species)
                    c_p += wp * Float64(AMReX.tile_num_particles(sp.pc, Int32(l), Int32(gidx), Int32(tidx)))
                end
                costs[gidx + 1] += c_p
            end
        end
    else
        AMReX.each_fab(cs) do mfi, vbx, status_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            rx, ry, rz = AMReX.bounds(vbx)
            c = 0.0
            @inbounds for k in rz, j in ry, i in rx
                st = status_arr[i, j, k, 1]
                c += wf
                if Bit.is_kinetic_active(st)
                    c += wa
                elseif Bit.is_kinetic_buffer(st)
                    c += wb
                end
            end
            if has_species
                for sp in getfield(sec, :species)
                    c += wp * Float64(AMReX.tile_num_particles(sp.pc, Int32(l), Int32(gidx), Int32(tidx)))
                end
            end
            costs[gidx + 1] += c
        end
    end

    if Int(AMReX.parallel_nprocs()) > 1 && n_boxes > 0
        AMReX.parallel_reduce_sum_real_vec!(costs)
    end
    for i in eachindex(costs)
        costs[i] = max(costs[i], 1.0)
    end
    return costs
end

"""
    compute_load_imbalance(sim::AbstractSharedGridCoupling,
                           weights::LoadBalanceWeights = LoadBalanceWeights())

Compute per-rank load and global imbalance ratio `max_load / mean_load` across all AMR
levels and MPI ranks. Returns a named tuple `(; imbalance, min_load, max_load, mean_load, rank_load)`.
"""
function compute_load_imbalance(
        sim::AbstractSharedGridCoupling,
        weights::LoadBalanceWeights = LoadBalanceWeights(),
    )
    fluid = primary_solver(sim)
    nlev = n_levels(fluid.grid)
    rank = Int(AMReX.parallel_myproc())
    rank_load = 0.0
    for lev in 0:(nlev - 1)
        costs = compute_box_costs(sim, lev, weights)
        dm = AMReX.dist_map(fluid.grid, lev)
        for idx in eachindex(costs)
            if Int(AMReX.get_rank(dm, Int32(idx - 1))) == rank
                rank_load += costs[idx]
            end
        end
    end
    nprocs = max(1, Int(AMReX.parallel_nprocs()))
    if nprocs == 1
        return (imbalance = 1.0, min_load = rank_load, max_load = rank_load, mean_load = rank_load, rank_load = rank_load)
    end
    min_l = Float64(AMReX.parallel_reduce_min_real(rank_load))
    max_l = Float64(AMReX.parallel_reduce_max_real(rank_load))
    sum_l = Float64(AMReX.parallel_reduce_sum_real(rank_load))
    mean_l = sum_l / nprocs
    imb = mean_l > 0.0 ? (max_l / mean_l) : 1.0
    return (imbalance = imb, min_load = min_l, max_load = max_l, mean_load = mean_l, rank_load = rank_load)
end

function _migrate_fluid_after_dmap!(
        fluid::FluidSolver{Eq},
        old_new::Vector{AMReX.JlMultiFabAllocated},
        old_old::Vector{AMReX.JlMultiFabAllocated},
    ) where {Eq}
    fgrid = fluid.grid
    nlev = n_levels(fgrid)
    nv = nvar(Eq)
    nfc = nface_comp(fluid.phys)
    ng = fgrid.config.n_ghost

    AMReX.invalidate_scratch_pool!(fluid.scratch_pool)
    rebuild_status_masks!(fgrid)

    new_state = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    new_old = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    new_fluxes = Vector{NTuple{3, AMReX.JlMultiFabAllocated}}(undef, nlev)
    new_regs = AMReX.JlYAFluxRegisterAllocated[]

    for lev in 0:(nlev - 1)
        new_state[lev + 1] = AMReX.allocate_cell_mf(fgrid, lev, nv, ng)
        new_old[lev + 1] = AMReX.allocate_cell_mf(fgrid, lev, nv, ng)
        new_fluxes[lev + 1] = (
            AMReX.allocate_face_mf(fgrid, lev, 1, nfc, 0),
            AMReX.allocate_face_mf(fgrid, lev, 2, nfc, 0),
            AMReX.allocate_face_mf(fgrid, lev, 3, nfc, 0),
        )
        geom = AMReX.geometry(fgrid, lev)
        AMReX.parallel_copy!(new_state[lev + 1], old_new[lev + 1], geom; snghost = 0, dnghost = 0)
        AMReX.parallel_copy!(new_old[lev + 1], old_old[lev + 1], geom; snghost = 0, dnghost = 0)
    end
    for lev in 1:(nlev - 1)
        push!(new_regs, AMReX.YAFluxRegister(fgrid.amr, lev, nflux(Eq)))
    end

    fluid.state_new = new_state
    fluid.state_old = new_old
    fluid.fluxes = new_fluxes
    fluid.flux_regs = new_regs
    fill_ghost_cells!(fluid, fluid.time)
    return fluid
end

"""
    rebalance_coupled!(sim::AbstractSharedGridCoupling;
                       weights::LoadBalanceWeights = LoadBalanceWeights(),
                       method::Symbol = :knapsack,
                       threshold::Real = 1.1) -> Bool

Repartition the shared `AMReX.AmrCore` `DistributionMapping` across MPI ranks according to
kinetic-weighted box costs when `compute_load_imbalance(sim, weights).imbalance >= threshold`.
Migrates both fluid and kinetic MultiFabs, redistributes PIC particles, and preserves
regions and SDF weights. Returns `true` if rebalancing ran, or `false` on single-rank runs or
when load imbalance is below `threshold`.
"""
function rebalance_coupled!(
        sim::AbstractSharedGridCoupling;
        weights::LoadBalanceWeights = LoadBalanceWeights(),
        method::Symbol = :knapsack,
        threshold::Real = 1.1,
    )::Bool
    method in (:knapsack, :sfc) ||
        throw(ArgumentError("rebalance_coupled!: method must be :knapsack or :sfc, got $(repr(method))"))
    Int(AMReX.parallel_nprocs()) <= 1 && return false

    stats = compute_load_imbalance(sim, weights)
    stats.imbalance < Float64(threshold) && return false

    @timeit sim.timer "rebalance_coupled!" begin
        fluid = primary_solver(sim)
        fgrid = fluid.grid
        amr = fgrid.amr
        nlev = n_levels(fgrid)

        _prepare_regrid_secondary_snapshot!(sim)
        old_new = copy(fluid.state_new)
        old_old = copy(fluid.state_old)

        for lev in 0:(nlev - 1)
            costs = compute_box_costs(sim, lev, weights)
            ba = AMReX.box_array(fgrid, lev)
            new_dm = method === :knapsack ?
                AMReX.make_knapsack_dmap(costs) :
                AMReX.make_sfc_dmap(costs, ba)
            AMReX.set_dmap!(amr, Int32(lev), new_dm)
        end

        _migrate_fluid_after_dmap!(fluid, old_new, old_old)
        invalidate_snapshot!(sim.snapshot)
        regrid_secondary!(sim, sim.time)

        if !(sim isa CoupledMhdPicSimulation)
            empty!(sim.sdf_weights)
            _ensure_sdf_weights!(sim.sdf_weights, fgrid, sim.region)
        end
    end
    return true
end
