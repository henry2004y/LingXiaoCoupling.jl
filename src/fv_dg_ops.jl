# ==============================================================================
# Shared Finite-Volume <-> Nodal GLL DG Transfer Operators
# ==============================================================================

@inline function _fv_minmod(a::Float64, b::Float64)::Float64
    return (a * b > 0.0) ? (abs(a) < abs(b) ? a : b) : 0.0
end

"""
    fv_to_dg_gll!(
        dst_nodes, src_fv_arr, i::Int, j::Int, k::Int,
        xi_gll, ::Val{ND};
        order::Int = 2, src_comp::Int = 1, scale::Float64 = 1.0,
    )

Reconstruct a cell-averaged Finite-Volume field value from `src_fv_arr[:, :, :, src_comp]`
at cell `(i, j, k)` onto `P^ND` nodal Gauss-Lobatto-Legendre (GLL) points in
`dst_nodes[i, j, k, 1:P^ND]` (in column-major `(ax, ay, az)` order).

- `order == 1`: piecewise-constant cell value.
- `order >= 2`: TVD minmod-limited linear reconstruction evaluated at reference coordinates
  `0.5 * xi_gll[a] ∈ [-0.5, 0.5]`, preserving the exact cell average under GLL quadrature.
"""
@inline function fv_to_dg_gll!(
        dst_nodes,
        src_fv_arr,
        i::Int,
        j::Int,
        k::Int,
        xi_gll::AbstractVector{<:Real},
        ::Val{1};
        order::Int = 2,
        src_comp::Int = 1,
        scale::Float64 = 1.0,
    )
    P = length(xi_gll)
    ix_lo = first(axes(src_fv_arr, 1))
    ix_hi = last(axes(src_fv_arr, 1))
    @inbounds begin
        u0 = Float64(src_fv_arr[i, j, k, src_comp])
        sx = 0.0
        if order >= 2 && ix_hi > ix_lo
            um = Float64(src_fv_arr[max(i - 1, ix_lo), j, k, src_comp])
            up = Float64(src_fv_arr[min(i + 1, ix_hi), j, k, src_comp])
            sx = _fv_minmod(u0 - um, up - u0)
        end
        for ax in 1:P
            rx_ref = 0.5 * Float64(xi_gll[ax])
            dst_nodes[i, j, k, ax] = (u0 + sx * rx_ref) * scale
        end
    end
    return nothing
end

@inline function fv_to_dg_gll!(
        dst_nodes,
        src_fv_arr,
        i::Int,
        j::Int,
        k::Int,
        xi_gll::AbstractVector{<:Real},
        ::Val{2};
        order::Int = 2,
        src_comp::Int = 1,
        scale::Float64 = 1.0,
    )
    P = length(xi_gll)
    ix_lo, ix_hi = first(axes(src_fv_arr, 1)), last(axes(src_fv_arr, 1))
    iy_lo, iy_hi = first(axes(src_fv_arr, 2)), last(axes(src_fv_arr, 2))
    @inbounds begin
        u0 = Float64(src_fv_arr[i, j, k, src_comp])
        sx = 0.0
        sy = 0.0
        if order >= 2
            if ix_hi > ix_lo
                um = Float64(src_fv_arr[max(i - 1, ix_lo), j, k, src_comp])
                up = Float64(src_fv_arr[min(i + 1, ix_hi), j, k, src_comp])
                sx = _fv_minmod(u0 - um, up - u0)
            end
            if iy_hi > iy_lo
                vm = Float64(src_fv_arr[i, max(j - 1, iy_lo), k, src_comp])
                vp = Float64(src_fv_arr[i, min(j + 1, iy_hi), k, src_comp])
                sy = _fv_minmod(u0 - vm, vp - u0)
            end
        end
        s = 0
        for ay in 1:P
            ry_ref = 0.5 * Float64(xi_gll[ay])
            uy = u0 + sy * ry_ref
            for ax in 1:P
                s += 1
                rx_ref = 0.5 * Float64(xi_gll[ax])
                dst_nodes[i, j, k, s] = (uy + sx * rx_ref) * scale
            end
        end
    end
    return nothing
end

@inline function fv_to_dg_gll!(
        dst_nodes,
        src_fv_arr,
        i::Int,
        j::Int,
        k::Int,
        xi_gll::AbstractVector{<:Real},
        ::Val{3};
        order::Int = 2,
        src_comp::Int = 1,
        scale::Float64 = 1.0,
    )
    P = length(xi_gll)
    ix_lo, ix_hi = first(axes(src_fv_arr, 1)), last(axes(src_fv_arr, 1))
    iy_lo, iy_hi = first(axes(src_fv_arr, 2)), last(axes(src_fv_arr, 2))
    iz_lo, iz_hi = first(axes(src_fv_arr, 3)), last(axes(src_fv_arr, 3))
    @inbounds begin
        u0 = Float64(src_fv_arr[i, j, k, src_comp])
        sx = 0.0
        sy = 0.0
        sz = 0.0
        if order >= 2
            if ix_hi > ix_lo
                um = Float64(src_fv_arr[max(i - 1, ix_lo), j, k, src_comp])
                up = Float64(src_fv_arr[min(i + 1, ix_hi), j, k, src_comp])
                sx = _fv_minmod(u0 - um, up - u0)
            end
            if iy_hi > iy_lo
                vm = Float64(src_fv_arr[i, max(j - 1, iy_lo), k, src_comp])
                vp = Float64(src_fv_arr[i, min(j + 1, iy_hi), k, src_comp])
                sy = _fv_minmod(u0 - vm, vp - u0)
            end
            if iz_hi > iz_lo
                wm = Float64(src_fv_arr[i, j, max(k - 1, iz_lo), src_comp])
                wp = Float64(src_fv_arr[i, j, min(k + 1, iz_hi), src_comp])
                sz = _fv_minmod(u0 - wm, wp - u0)
            end
        end
        s = 0
        for az in 1:P
            rz_ref = 0.5 * Float64(xi_gll[az])
            uz = u0 + sz * rz_ref
            for ay in 1:P
                ry_ref = 0.5 * Float64(xi_gll[ay])
                uyz = uz + sy * ry_ref
                for ax in 1:P
                    s += 1
                    rx_ref = 0.5 * Float64(xi_gll[ax])
                    dst_nodes[i, j, k, s] = (uyz + sx * rx_ref) * scale
                end
            end
        end
    end
    return nothing
end

"""
    dg_gll_to_fv(src_nodes, i::Int, j::Int, k::Int, w_gll, ::Val{ND}) -> Float64

Conservatively average `P^ND` nodal GLL values in `src_nodes[i, j, k, 1:P^ND]` into a
single Finite-Volume cell value using exact reference GLL quadrature weights `w_gll`
(`u_avg = 2^(-ND) * sum_a (prod_d w_gll[a_d]) * u_a`).
"""
@inline function dg_gll_to_fv(
        src_nodes, i::Int, j::Int, k::Int,
        w_gll::AbstractVector{<:Real}, ::Val{1},
    )::Float64
    P = length(w_gll)
    acc = 0.0
    @inbounds for ax in 1:P
        acc += Float64(w_gll[ax]) * Float64(src_nodes[i, j, k, ax])
    end
    return 0.5 * acc
end

@inline function dg_gll_to_fv(
        src_nodes, i::Int, j::Int, k::Int,
        w_gll::AbstractVector{<:Real}, ::Val{2},
    )::Float64
    P = length(w_gll)
    acc = 0.0
    s = 0
    @inbounds for ay in 1:P
        wy = Float64(w_gll[ay])
        row = 0.0
        for ax in 1:P
            s += 1
            row += Float64(w_gll[ax]) * Float64(src_nodes[i, j, k, s])
        end
        acc += wy * row
    end
    return 0.25 * acc
end

@inline function dg_gll_to_fv(
        src_nodes, i::Int, j::Int, k::Int,
        w_gll::AbstractVector{<:Real}, ::Val{3},
    )::Float64
    P = length(w_gll)
    acc = 0.0
    s = 0
    @inbounds for az in 1:P
        wz = Float64(w_gll[az])
        plane = 0.0
        for ay in 1:P
            wy = Float64(w_gll[ay])
            row = 0.0
            for ax in 1:P
                s += 1
                row += Float64(w_gll[ax]) * Float64(src_nodes[i, j, k, s])
            end
            plane += wy * row
        end
        acc += wz * plane
    end
    return 0.125 * acc
end
