# # Demo 4: MHD (`MhdEq`) ↔ `LingXiaoBoltzX.jl` Hybrid-Vlasov DG
#
# This demonstration simulates a **uniform periodic magnetized plasma with constant bulk
# flow** ($\rho_0 = 1.0$, $u_{x0} = 0.5$, $B_{z0} = 1.0$, $P_0 = 0.5$) over
# $T_{\text{end}} = 0.20\,\Omega_{ci}^{-1}$ using two-way coupling between a 2-level AMR
# finite-volume MHD solver (`LingXiaoFluid.MhdEq`) and the Eulerian Hybrid-Vlasov DG
# solver (`LingXiaoBoltzX.jl`, activated via `LingXiaoCouplingBoltzXExt`).
#
# Key features demonstrated:
# - **Uniform Periodic Drifting Equilibrium**: Advects a shifted Maxwellian distribution
#   centered at $(v_x, v_y, v_z) = (u_{x0}, 0, 0) = (0.5, 0, 0)$ through the 2-level
#   coupled mesh while preserving uniform density, velocity, and magnetic field.
# - **Conservative FV ↔ Nodal GLL DG Transfer**: Uses [`fv_to_dg_gll!`](@ref) and
#   [`dg_gll_to_fv`](@ref) across cell-averaged FV cells and $2\times 2$ GLL DG nodes.
# - **Sparse Velocity-Space Patches (`sparse = true`)**: Allocates and evolves active
#   velocity blocks only around the populated drifting Maxwellian.
#
# Run standalone via:
# ```bash
# julia --project=docs examples/04_mhd_boltzx_vlasov.jl
# ```

using AMReX: AMReX
using CairoMakie: Axis, Colorbar, Figure, Makie, MarkerElement, axislegend, heatmap!,
    hlines!, lines!, scatter!, vlines!
using LingXiaoBase: AbstractGeoShape, BoxShape, gll_basis, simulation_step, simulation_time
using LingXiaoBoltzX: LingXiaoBoltzX, active_block_ratio
using LingXiaoCoupling: CoupledMhdBoltzXSimulation, CouplingConfig, LingXiaoCoupling,
    coupling_region, shared_amr, step!
using LingXiaoFluid: AmrConfig, BCConfig, BC_PERIODIC, FLUX_RUSANOV, FluidGrid,
    FluidSolver, GridConfig, LIMITER_MINMOD, MhdEq, MhdPhysics, SolverConfig, iBz, iRho,
    iRhoUx, init_state!
using Printf: @printf
using StaticArrays: SVector

include(joinpath(pkgdir(LingXiaoCoupling), "examples", "mesh_plot_utils.jl"))

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Shared 2-Level Grid & Uniform Drifting Hybrid-Vlasov DG Setup
#
# We set up a `16×16` base grid on $[0, 32]^2\,d_i^2$ with one `2:1` AMR level around the
# central kinetic box $[8, 24]^2$ ($\Delta x_0 = 2\,d_i$, $\Delta x_1 = 1\,d_i$), coupling
# to `LingXiaoBoltzX` (`P = 2`, `Pv = 3`, `Nv = (4, 4, 4)`, `v_bounds = (-2.5, 3.5)`).

L = 32.0
rho0 = 1.0
ux0 = 0.5
bz0 = 1.0
p0 = 0.5

ref_bx = AbstractGeoShape[BoxShape((0.25 * L, 0.25 * L, -1.0), (0.75 * L, 0.75 * L, 2.0))]

gcfg = GridConfig(;
    n_cells = (16, 16, 1),
    prob_lo = (0.0, 0.0, 0.0),
    prob_hi = (L, L, 1.0),
    is_periodic = (true, true, true),
    max_level = 1,
    ref_ratio = 2,
    max_grid_size = 8,
    blocking_factor = 4,
    n_ghost = 2,
)
fgrid = FluidGrid(gcfg; refine_shapes = ref_bx)

bc_per = BCConfig(;
    xlo = BC_PERIODIC,
    xhi = BC_PERIODIC,
    ylo = BC_PERIODIC,
    yhi = BC_PERIODIC,
    zlo = BC_PERIODIC,
    zhi = BC_PERIODIC,
)
acfg = AmrConfig(; regrid_interval = 100, refine_shapes = ref_bx)
scfg = SolverConfig(;
    n_order = 2,
    flux = FLUX_RUSANOV,
    limiter = LIMITER_MINMOD,
    cfl = 0.4,
)
fluid = FluidSolver(
    fgrid,
    MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
    solver_cfg = scfg,
    amr_cfg = acfg,
    bc_cfg = bc_per,
)

init_state!(
    fluid,
    (x, y, z) -> SVector(rho0, ux0, 0.0, 0.0, 0.0, 0.0, bz0, p0);
    is_primitive = true,
)

sim = CoupledMhdBoltzXSimulation(
    fluid;
    Nv = (4, 4, 4),
    v_bounds = (-2.5, 3.5),
    P = 2,
    Pv = 3,
    Bx0 = 0.0,
    pic_shapes = ref_bx,
    buffer_width = 0.125 * L,
    blend_width = 0.0625 * L,
    config = CouplingConfig(;
        feedback_alpha = 0.5,
        blend_width = 0.0625 * L,
        subcycle_mode = :auto,
        n_subcycles = 2,
        buffer_refresh_interval = 1,
    ),
    sparse = true,
    adapt_sparse = false,
)

@assert shared_amr(sim) === sim.secondary.grid.amr
r0 = active_block_ratio(sim.secondary.phase[1], sim.secondary.grid)
r1 = active_block_ratio(sim.secondary.phase[2], sim.secondary.grid)
@printf("BoltzX sparse active block ratio: Level 0 = %.3f, Level 1 = %.3f\n", r0, r1)

# ## 2. 2-Level FV ↔ Nodal GLL DG Mesh Visualization
#
# Panel **(a)** overlays every physical $2\times 2$ GLL DG node onto the shared 2-level AMR
# FV cells and FAB tiles. Panel **(b)** zooms into the coarse–fine boundary `[0.06 L, 0.45 L]²`,
# illustrating how `fv_to_dg_gll!` and `dg_gll_to_fv` bridge coarse Level 0 cells and fine
# Level 1 GLL nodes across the AMR interface.

xg0, yg0 = extract_gll_nodes_2d(sim.secondary.grid, sim.secondary.fields.Bz[1], 0, 2)
xg1, yg1 = extract_gll_nodes_2d(sim.secondary.grid, sim.secondary.fields.Bz[2], 1, 2)

fig_mesh = Figure(; size = (1140, 470), fontsize = 14)

ax1 = Axis(
    fig_mesh[1, 1];
    title = "(a) 2-Level Shared FV + Nodal GLL DG Mesh (P = 2)",
    xlabel = "x [d_i]",
    ylabel = "y [d_i]",
    aspect = Makie.DataAspect(),
)
res_mesh = plot_amr_coupling_mesh!(ax1, sim)
scatter!(ax1, xg0, yg0; color = :darkslategray, markersize = 3.2)
scatter!(ax1, xg1, yg1; color = :crimson, markersize = 2.6)
elems1 = vcat(
    res_mesh.legend_elems,
    [
        MarkerElement(; color = :darkslategray, marker = :circle, markersize = 6),
        MarkerElement(; color = :crimson, marker = :circle, markersize = 6),
    ],
)
labels1 = vcat(res_mesh.legend_labels, ["GLL nodes (L0)", "GLL nodes (L1)"])
axislegend(
    ax1,
    elems1,
    labels1;
    position = :lt,
    framevisible = true,
    backgroundcolor = (:white, 0.88),
    labelsize = 10,
)

ax2 = Axis(
    fig_mesh[1, 2];
    title = "(b) Coarse–Fine Interface Zoom [0.06 L, 0.45 L]²",
    xlabel = "x [d_i]",
    ylabel = "y [d_i]",
    aspect = Makie.DataAspect(),
    limits = (0.06 * L, 0.45 * L, 0.06 * L, 0.45 * L),
)
plot_amr_coupling_mesh!(ax2, sim)
scatter!(ax2, xg0, yg0; color = :darkslategray, markersize = 6.5, label = "GLL nodes (L0)")
scatter!(ax2, xg1, yg1; color = :crimson, markersize = 5.0, label = "GLL nodes (L1)")
axislegend(
    ax2;
    position = :lt,
    framevisible = true,
    backgroundcolor = (:white, 0.9),
    labelsize = 10,
)

fig_mesh

# ## 3. Coupled Simulation Over $T_{\text{end}} = 0.20$ & Final State Diagnostics
#
# We advance 5 macro steps to $T_{\text{end}} = 0.20\,\Omega_{ci}^{-1}$ with automatic
# Hall/Vlasov CFL subcycling (`subcycle_mode = :auto`), then verify the final fluid +
# GLL fields and inspect the drifting Maxwellian velocity distribution $f(v_x, v_y)$ in
# an active Level 1 cell.

T_end = 0.2
nsteps = 5
dt = T_end / nsteps
for _ in 1:nsteps
    step!(sim, dt)
end

xr0, yr0, rho0_f = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iRho(MhdEq))
xr1, yr1, rho1_f = extract_level_field(sim.fluid.state_new[2], sim.fluid.grid, 1, iRho(MhdEq))
_, _, rux0 = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iRhoUx(MhdEq))
_, _, rux1 = extract_level_field(sim.fluid.state_new[2], sim.fluid.grid, 1, iRhoUx(MhdEq))
_, _, bz0_f = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iBz(MhdEq))
_, _, bz1_f = extract_level_field(sim.fluid.state_new[2], sim.fluid.grid, 1, iBz(MhdEq))
ux0_f = rux0 ./ rho0_f
ux1_f = rux1 ./ rho1_f

@printf(
    "End state (step=%d, T=%.2f, Δx=%.2f): max|Δρ|=%.3e, max|Δu_x|=%.3e, max|ΔB_z|=%.3e\n",
    simulation_step(sim),
    simulation_time(sim),
    ux0 * simulation_time(sim),
    maximum(abs.(rho0_f .- rho0)),
    maximum(abs.(ux0_f .- ux0)),
    maximum(abs.(bz0_f .- bz0))
)

# Extract 1D GLL nodal B_z along y = L/2 on Level 1
dg = sim.secondary.grid
bx_gll = gll_basis(Val(dg.P), Float64)
bv_gll = gll_basis(Val(dg.Pv), Float64)
plo1 = AMReX.prob_lo(dg, 1)
dx1 = AMReX.cell_size(dg, 1)
j_target = findfirst(y -> y >= 0.5 * L, yr1) - 1
xg_cut = Float64[]
bzg_cut = Float64[]
AMReX.each_fab(sim.secondary.fields.Bz[2]) do _, vbx, arr
    rx, ry, rz = AMReX.bounds(vbx)
    k0 = first(rz)
    if j_target in ry
        for i in rx, ax in 1:(dg.P)
            xc = plo1[1] + (i + 0.5) * dx1[1]
            push!(xg_cut, xc + 0.5 * dx1[1] * bx_gll.ξ[ax])
            push!(bzg_cut, Float64(arr[i, j_target, k0, ax]))
        end
    end
end
perm_g = sortperm(xg_cut)

# Extract 2D velocity slice f(vx, vy) near vz ≈ 0 from center spatial cell on Level 1
ps1 = sim.secondary.phase[2]
patch1 = ps1.patch_list[1]
i_targ = first(patch1.rx) + div(length(patch1.rx), 2)
j_targ = first(patch1.ry) + div(length(patch1.ry), 2)
k_targ = first(patch1.rz)
ivz_mid = 2
qz_mid = dg.Pv
vx_pts = [
    dg.vmin[1] + dg.dv[1] * ((ivx - 1) + 0.5 * (bv_gll.ξ[qx] + 1.0))
        for ivx in 1:(dg.Nv[1]) for qx in 1:(dg.Pv)
]
vy_pts = [
    dg.vmin[2] + dg.dv[2] * ((ivy - 1) + 0.5 * (bv_gll.ξ[qy] + 1.0))
        for ivy in 1:(dg.Nv[2]) for qy in 1:(dg.Pv)
]
f_slice = zeros(Float64, dg.Nv[1] * dg.Pv, dg.Nv[2] * dg.Pv)
for b in 1:(patch1.n_active)
    ci = patch1.block_coords[1, b]
    cj = patch1.block_coords[2, b]
    ck = patch1.block_coords[3, b]
    ivx = patch1.block_coords[4, b]
    ivy = patch1.block_coords[5, b]
    ivz = patch1.block_coords[6, b]
    if ci == i_targ && cj == j_targ && ck == k_targ && ivz == ivz_mid
        for qy in 1:(dg.Pv), qx in 1:(dg.Pv)
            ix = (ivx - 1) * dg.Pv + qx
            iy = (ivy - 1) * dg.Pv + qy
            f_slice[ix, iy] = Float64(patch1.f[qx, qy, qz_mid, 1, b])
        end
    end
end

j0 = argmin(abs.(yr0 .- 0.5 * L))
j1 = argmin(abs.(yr1 .- 0.5 * L))
st0_cut = res_mesh.mesh.status[1][:, j0]

fig_results = Figure(; size = (1260, 400), fontsize = 14)

ax_r1 = Axis(
    fig_results[1, 1];
    title = "(a) Final Density ρ(x, y) at t = 0.20",
    xlabel = "x [d_i]",
    ylabel = "y [d_i]",
    aspect = Makie.DataAspect(),
)
hm_r = heatmap!(
    ax_r1,
    xr0,
    yr0,
    rho0_f;
    colormap = :viridis,
    colorrange = (0.95, 1.05),
)
heatmap!(
    ax_r1,
    xr1,
    yr1,
    rho1_f;
    colormap = :viridis,
    colorrange = (0.95, 1.05),
)
draw_shape_outlines!(ax_r1, coupling_region(sim).shapes; color = :white, linewidth = 2.0)
Colorbar(fig_results[1, 2], hm_r; label = "ρ")

ax_r2 = Axis(
    fig_results[1, 3];
    title = "(b) End-State Profile Along y ≈ L/2",
    xlabel = "x [d_i]",
    ylabel = "Value",
    limits = (0.0, L, 0.35, 1.15),
)
shade_coupling_bands_1d!(ax_r2, xr0, st0_cut)
hlines!(ax_r2, [rho0, ux0]; color = :gray45, linestyle = :dash, linewidth = 1.2)
lines!(ax_r2, xr0, rho0_f[:, j0]; color = :steelblue, linewidth = 2.2, label = "ρ FV (L0)")
lines!(ax_r2, xr0, ux0_f[:, j0]; color = :darkorange, linewidth = 2.2, label = "u_x FV (L0)")
lines!(ax_r2, xr0, bz0_f[:, j0]; color = :navy, linewidth = 2.0, label = "B_z FV (L0)")
scatter!(
    ax_r2,
    xg_cut[perm_g],
    bzg_cut[perm_g];
    color = :crimson,
    marker = :diamond,
    markersize = 5.0,
    label = "B_z GLL (L1)",
)
axislegend(
    ax_r2;
    position = :rc,
    framevisible = true,
    backgroundcolor = (:white, 0.88),
    labelsize = 10,
)

ax_r3 = Axis(
    fig_results[1, 4];
    title = "(c) Shifted Maxwellian f(v_x, v_y) at t = 0.20",
    xlabel = "v_x",
    ylabel = "v_y",
    aspect = Makie.DataAspect(),
)
hm_f = heatmap!(ax_r3, vx_pts, vy_pts, f_slice; colormap = :thermal)
vlines!(ax_r3, [ux0]; color = :white, linestyle = :dash, linewidth = 1.4)
hlines!(ax_r3, [0.0]; color = :white, linestyle = :dash, linewidth = 1.4)
Colorbar(fig_results[1, 5], hm_f; label = "f")

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig_results
