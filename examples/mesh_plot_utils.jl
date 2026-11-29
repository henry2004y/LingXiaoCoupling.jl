if !@isdefined(_COUPLING_MESH_PLOT_UTILS_LOADED)
    const _COUPLING_MESH_PLOT_UTILS_LOADED = true

    using AMReX: AMReX, n_levels
    using CairoMakie: LineElement, Point2f, PolyElement, heatmap!, lines!, linesegments!,
        vspan!
    using LingXiaoBase: Bit, BoxShape, SphereShape, gll_basis, grid

    function _cell_region_code(s::Int32)::Float64
        Bit.is_kinetic_active(s) && return 2.0
        Bit.is_kinetic_buffer(s) && return 1.0
        return 0.0
    end

    function extract_amr_mesh_data(fgrid)
        nlev = n_levels(fgrid)
        plo_v = Vector{NTuple{3, Float64}}(undef, nlev)
        phi_v = Vector{NTuple{3, Float64}}(undef, nlev)
        dx_v = Vector{NTuple{3, Float64}}(undef, nlev)
        xc_v = Vector{Vector{Float64}}(undef, nlev)
        yc_v = Vector{Vector{Float64}}(undef, nlev)
        status_v = Vector{Matrix{Float64}}(undef, nlev)
        refined_v = Vector{Matrix{Bool}}(undef, nlev)
        fab_rects_v = Vector{Vector{NTuple{4, Float64}}}(undef, nlev)
        fab_ranges_v = Vector{Vector{Tuple{UnitRange{Int}, UnitRange{Int}}}}(undef, nlev)

        for lev in 0:(nlev - 1)
            L = lev + 1
            plo = AMReX.prob_lo(fgrid, lev)
            phi = AMReX.prob_hi(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)
            nx = round(Int, (phi[1] - plo[1]) / dx[1])
            ny = round(Int, (phi[2] - plo[2]) / dx[2])

            plo_v[L] = plo
            phi_v[L] = phi
            dx_v[L] = dx
            xc_v[L] = [plo[1] + (i + 0.5) * dx[1] for i in 0:(nx - 1)]
            yc_v[L] = [plo[2] + (j + 0.5) * dx[2] for j in 0:(ny - 1)]

            st_mat = fill(NaN, nx, ny)
            ref_mat = falses(nx, ny)
            rects = NTuple{4, Float64}[]
            ranges = Tuple{UnitRange{Int}, UnitRange{Int}}[]

            AMReX.each_fab(fgrid.cell_status[L]) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                k0 = first(rz)
                x0 = plo[1] + first(rx) * dx[1]
                x1 = plo[1] + (last(rx) + 1) * dx[1]
                y0 = plo[2] + first(ry) * dx[2]
                y1 = plo[2] + (last(ry) + 1) * dx[2]
                push!(rects, (x0, x1, y0, y1))
                push!(ranges, (rx, ry))
                @inbounds for j in ry, i in rx
                    s = Int32(arr[i, j, k0, 1])
                    st_mat[i + 1, j + 1] = _cell_region_code(s)
                    ref_mat[i + 1, j + 1] = Bit.is_refined(s)
                end
            end

            status_v[L] = st_mat
            refined_v[L] = ref_mat
            fab_rects_v[L] = rects
            fab_ranges_v[L] = ranges
        end

        return (;
            nlev,
            plo = plo_v,
            phi = phi_v,
            dx = dx_v,
            xc = xc_v,
            yc = yc_v,
            status = status_v,
            refined = refined_v,
            fab_rects = fab_rects_v,
            fab_ranges = fab_ranges_v,
        )
    end

    function extract_level_field(mf, g, lev::Int, comp::Int; scale::Real = 1.0)
        plo = AMReX.prob_lo(g, lev)
        phi = AMReX.prob_hi(g, lev)
        dx = AMReX.cell_size(g, lev)
        nx = round(Int, (phi[1] - plo[1]) / dx[1])
        ny = round(Int, (phi[2] - plo[2]) / dx[2])
        xc = [plo[1] + (i + 0.5) * dx[1] for i in 0:(nx - 1)]
        yc = [plo[2] + (j + 0.5) * dx[2] for j in 0:(ny - 1)]
        data = fill(NaN, nx, ny)
        sc = Float64(scale)
        AMReX.each_fab(mf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            k0 = first(rz)
            @inbounds for j in ry, i in rx
                data[i + 1, j + 1] = sc * Float64(arr[i, j, k0, comp])
            end
        end
        return xc, yc, data
    end

    function extract_node_status(pgrid, lev::Int)
        plo = AMReX.prob_lo(pgrid, lev)
        dx = AMReX.cell_size(pgrid, lev)
        node_map = Dict{Tuple{Int, Int}, Int}()
        AMReX.each_fab(pgrid.node_status[lev + 1]) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            k0 = first(rz)
            @inbounds for j in ry, i in rx
                s = Int32(arr[i, j, k0, 1])
                code = Bit.is_kinetic_active(s) ? 2 : (Bit.is_kinetic_buffer(s) ? 1 : 0)
                prev = get(node_map, (i, j), -1)
                if code > prev
                    node_map[(i, j)] = code
                end
            end
        end
        xa, ya = Float64[], Float64[]
        xb, yb = Float64[], Float64[]
        xe, ye = Float64[], Float64[]
        for ((i, j), code) in node_map
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            if code == 2
                push!(xa, x); push!(ya, y)
            elseif code == 1
                push!(xb, x); push!(yb, y)
            else
                push!(xe, x); push!(ye, y)
            end
        end
        return (; xa, ya, xb, yb, xe, ye)
    end

    function extract_nodal_field(mf, pgrid, lev::Int, comp::Int; scale::Real = 1.0)
        plo = AMReX.prob_lo(pgrid, lev)
        phi = AMReX.prob_hi(pgrid, lev)
        dx = AMReX.cell_size(pgrid, lev)
        nx = round(Int, (phi[1] - plo[1]) / dx[1])
        ny = round(Int, (phi[2] - plo[2]) / dx[2])
        xn = [plo[1] + i * dx[1] for i in 0:nx]
        yn = [plo[2] + j * dx[2] for j in 0:ny]
        data = fill(NaN, nx + 1, ny + 1)
        sc = Float64(scale)
        AMReX.each_fab(mf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            k0 = first(rz)
            @inbounds for j in ry, i in rx
                if 0 <= i <= nx && 0 <= j <= ny
                    data[i + 1, j + 1] = sc * Float64(arr[i, j, k0, comp])
                end
            end
        end
        return xn, yn, data
    end

    function extract_pic_particles_2d(sp, pgrid; max_per_level::Int = 2500)
        nlev = n_levels(pgrid)
        out = Vector{Tuple{Vector{Float64}, Vector{Float64}}}(undef, nlev)
        for lev in 0:(nlev - 1)
            xs = Float64[]
            ys = Float64[]
            AMReX.each_particle_tile(sp.pc, lev) do pti
                np = Int(AMReX.num_particles(pti))
                idv = AMReX.idcpu_vec(pti)
                pxv, pyv, _ = AMReX.pos_vecs(pti)
                @inbounds for p in 1:np
                    if AMReX.is_valid_idcpu(idv[p])
                        push!(xs, Float64(pxv[p]))
                        push!(ys, Float64(pyv[p]))
                    end
                end
            end
            if length(xs) > max_per_level
                idx = round.(Int, range(1, length(xs); length = max_per_level))
                xs = xs[idx]
                ys = ys[idx]
            end
            out[lev + 1] = (xs, ys)
        end
        return out
    end

    function extract_gll_nodes_2d(g, mf_ref, lev::Int, P::Int)
        plo = AMReX.prob_lo(g, lev)
        dx = AMReX.cell_size(g, lev)
        b = gll_basis(Val(P), Float64)
        xg = Float64[]
        yg = Float64[]
        AMReX.each_fab(mf_ref) do _, vbx, _
            rx, ry, _ = AMReX.bounds(vbx)
            @inbounds for j in ry, i in rx
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                for ay in 1:P, ax in 1:P
                    push!(xg, xc + 0.5 * dx[1] * b.ξ[ax])
                    push!(yg, yc + 0.5 * dx[2] * b.ξ[ay])
                end
            end
        end
        return xg, yg
    end

    function extract_hermite_uncovered_faces_2d(hsim)
        hgrid = hsim.grid
        lev = hgrid.coupling_level
        plo = AMReX.prob_lo(hgrid, lev)
        dx = AMReX.cell_size(hgrid, lev)
        sp_state = hsim.species_states[1]
        segs = Point2f[]
        for uf in sp_state.uncovered_faces
            patch = sp_state.patches[uf.patch_idx]
            if uf.axis == 1
                i_edge = uf.is_hi ? (last(patch.rx) + 1) : first(patch.rx)
                j_cell = first(patch.ry) + uf.t1 - 1
                x_e = Float32(plo[1] + i_edge * dx[1])
                y0 = Float32(plo[2] + j_cell * dx[2])
                y1 = Float32(plo[2] + (j_cell + 1) * dx[2])
                push!(segs, Point2f(x_e, y0), Point2f(x_e, y1))
            elseif uf.axis == 2
                j_edge = uf.is_hi ? (last(patch.ry) + 1) : first(patch.ry)
                i_cell = first(patch.rx) + uf.t1 - 1
                y_e = Float32(plo[2] + j_edge * dx[2])
                x0 = Float32(plo[1] + i_cell * dx[1])
                x1 = Float32(plo[1] + (i_cell + 1) * dx[1])
                push!(segs, Point2f(x0, y_e), Point2f(x1, y_e))
            end
        end
        return segs
    end

    function draw_shape_outlines!(
            ax,
            shapes;
            color = :black,
            linewidth::Real = 2.4,
            linestyle = :solid,
        )
        θ = range(0.0, 2π; length = 128)
        for sh in shapes
            if sh isa BoxShape
                x0, x1 = sh.lo[1], sh.hi[1]
                y0, y1 = sh.lo[2], sh.hi[2]
                lines!(
                    ax,
                    [x0, x1, x1, x0, x0],
                    [y0, y0, y1, y1, y0];
                    color,
                    linewidth,
                    linestyle,
                )
            elseif sh isa SphereShape
                cx, cy = sh.center[1], sh.center[2]
                r = sh.radius
                lines!(
                    ax,
                    cx .+ r .* cos.(θ),
                    cy .+ r .* sin.(θ);
                    color,
                    linewidth,
                    linestyle,
                )
            end
        end
        return ax
    end

    function _draw_fab_cells!(
            ax,
            plo::NTuple{3, Float64},
            dx::NTuple{3, Float64},
            rx::UnitRange{Int},
            ry::UnitRange{Int};
            color,
            linewidth::Real,
        )
        x0 = plo[1] + first(rx) * dx[1]
        x1 = plo[1] + (last(rx) + 1) * dx[1]
        y0 = plo[2] + first(ry) * dx[2]
        y1 = plo[2] + (last(ry) + 1) * dx[2]
        segs = Point2f[]
        for i in first(rx):(last(rx) + 1)
            xv = Float32(plo[1] + i * dx[1])
            push!(segs, Point2f(xv, Float32(y0)), Point2f(xv, Float32(y1)))
        end
        for j in first(ry):(last(ry) + 1)
            yv = Float32(plo[2] + j * dx[2])
            push!(segs, Point2f(Float32(x0), yv), Point2f(Float32(x1), yv))
        end
        linesegments!(ax, segs; color, linewidth)
        return nothing
    end

    function plot_amr_coupling_mesh!(
            ax,
            sim;
            show_cells::Bool = true,
            show_fabs::Bool = true,
            show_shapes::Bool = true,
        )
        m = extract_amr_mesh_data(grid(sim))
        cmap = [:aliceblue, :moccasin, :lightcoral]

        for lev in 0:(m.nlev - 1)
            L = lev + 1
            plo = m.plo[L]
            dx = m.dx[L]
            st = m.status[L]
            nx, ny = size(st)
            xe = [plo[1] + i * dx[1] for i in 0:nx]
            ye = [plo[2] + j * dx[2] for j in 0:ny]
            heatmap!(
                ax,
                xe,
                ye,
                st;
                colormap = cmap,
                colorrange = (-0.5, 2.5),
                interpolate = false,
            )
            if show_cells
                ccol = lev == 0 ? (:gray45, 0.45) : (:navy, 0.45)
                clw = lev == 0 ? 0.65 : 0.85
                for (rx, ry) in m.fab_ranges[L]
                    _draw_fab_cells!(ax, plo, dx, rx, ry; color = ccol, linewidth = clw)
                end
            end
            if show_fabs
                fcol = lev == 0 ? :slategray : :navy
                flw = lev == 0 ? 1.5 : 2.3
                fls = lev == 0 ? :dash : :solid
                for (x0, x1, y0, y1) in m.fab_rects[L]
                    lines!(
                        ax,
                        [x0, x1, x1, x0, x0],
                        [y0, y0, y1, y1, y0];
                        color = fcol,
                        linewidth = flw,
                        linestyle = fls,
                    )
                end
            end
        end

        if show_shapes && !isempty(sim.region.shapes)
            draw_shape_outlines!(ax, sim.region.shapes; color = :black, linewidth = 2.4)
        end

        elems = Any[
            PolyElement(; color = :aliceblue, strokecolor = :gray50, strokewidth = 0.8),
            PolyElement(; color = :moccasin, strokecolor = :gray50, strokewidth = 0.8),
            PolyElement(; color = :lightcoral, strokecolor = :gray50, strokewidth = 0.8),
        ]
        labels = String["Pure Fluid", "Kinetic Buffer", "Kinetic Active"]
        if show_fabs
            push!(elems, LineElement(; color = :slategray, linestyle = :dash, linewidth = 1.6))
            push!(labels, "Level 0 FABs")
            if m.nlev > 1
                push!(elems, LineElement(; color = :navy, linestyle = :solid, linewidth = 2.3))
                push!(labels, "Level 1 AMR FABs")
            end
        end
        if show_shapes && !isempty(sim.region.shapes)
            push!(elems, LineElement(; color = :black, linestyle = :solid, linewidth = 2.4))
            push!(labels, "CouplingShape (ϕ = 0)")
        end
        return (; mesh = m, legend_elems = elems, legend_labels = labels)
    end

    function shade_coupling_bands_1d!(ax, xc::AbstractVector{Float64}, st::AbstractVector{Float64})
        dx = length(xc) >= 2 ? (xc[2] - xc[1]) : 0.05
        i = 1
        n = length(xc)
        while i <= n
            c = st[i]
            if isnan(c) || c == 0.0
                i += 1
                continue
            end
            j = i
            while j < n && st[j + 1] == c
                j += 1
            end
            col = c == 2.0 ? (:lightcoral, 0.22) : (:moccasin, 0.35)
            vspan!(ax, xc[i] - 0.5 * dx, xc[j] + 0.5 * dx; color = col)
            i = j + 1
        end
        return ax
    end
end
