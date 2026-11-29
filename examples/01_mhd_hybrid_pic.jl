# # Demo 1: Multi-Equation MHD (`MhdPeEq`) ↔ Hybrid-PIC Drifting Plasma
#
# This demonstration simulates a **uniform periodic magnetized plasma with constant bulk
# flow** $\mathbf{u}_0 = (0.5, 0, 0)$ and $\mathbf{B}_0 = (0, 0, 1.0)$ over $T_{\text{end}} = 2.0\,d_i / v_A$
# using two-way embedded coupling between a 2-level AMR finite-volume MHD solver
# (`LingXiaoFluid.MhdPeEq` with separate electron pressure) and a kinetic-ion Hybrid-PIC
# solver (`LingXiaoPIC.HybridSimulation`) on a single shared `AMReX.AmrCore`.
#
# Key features demonstrated:
# - **Uniform Periodic Drifting Equilibrium**: Exact analytical solution remains constant
#   ($\rho = 1.0$, $u_x = 0.5$, $B_z = 1.0$, $P_i = P_e = 0.1$) as plasma advects by
#   $\Delta x = u_{x0} T_{\text{end}} = 1.0\,d_i$ across fluid ↔ kinetic boundaries.
# - **Heterogeneous `CouplingRegion`**: Union of a `BoxShape` and a `SphereShape`
#   surrounded by a transition buffer shell (`buffer_width = 0.10 L`) and an interior
#   $C^1$ cosine SDF relaxation ramp (`blend_width = 0.06 L`).
# - **Separate Ion & Electron Pressure Feedback**: `MhdPeEq` preserves `iP` (ion
#   pressure) and `iPe` (electron pressure) across `sync_pic_to_fluid!`.
#
# Run standalone via:
# ```bash
# julia --project=docs examples/01_mhd_hybrid_pic.jl
# ```

using AMReX: AMReX, n_levels
using CairoMakie: Axis, Colorbar, Figure, Makie, axislegend, heatmap!, hlines!, lines!,
    scatter!
using LingXiaoBase: AbstractGeoShape, BoxShape, SphereShape, simulation_step,
    simulation_time
using LingXiaoCoupling: CoupledMhdPicSimulation, CouplingConfig, LingXiaoCoupling,
    coupling_region, shared_amr, step!, unit_bridge
using LingXiaoFluid: AmrConfig, BCConfig, BC_PERIODIC, FLUX_RUSANOV, FluidGrid,
    FluidSolver, GridConfig, LIMITER_MINMOD, MhdPeEq, MhdPhysics, SolverConfig, iBz, iP,
    iPe, iRho, iRhoUx, init_state!
using LingXiaoPIC: HybridSolverConfig, SpeciesConfig
using Printf: @printf
using StaticArrays: SVector

include(joinpath(pkgdir(LingXiaoCoupling), "examples", "mesh_plot_utils.jl"))

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Shared 2-Level `AmrCore` Setup & Uniform Drifting Plasma
#
# We initialize a uniform periodic plasma on $[0, 16]^2\,d_i^2$ (`24×24` base grid with
# one `2:1` AMR level) with $\rho_0 = 1.0$, $u_{x0} = 0.5$, $B_{z0} = 1.0$, and
# $P_{i0} = P_{e0} = 0.1$.

L = 16.0
rho0 = 1.0
ux0 = 0.5
bz0 = 1.0
pi0 = 0.1
pe0 = 0.1

shapes = (
    BoxShape((0.2 * L, 0.25 * L, -1.0), (0.55 * L, 0.75 * L, 2.0)),
    SphereShape((0.72 * L, 0.5 * L, 0.5), 0.14 * L),
)
ref_shapes = AbstractGeoShape[shapes...]

gcfg = GridConfig(;
    n_cells = (24, 24, 1),
    prob_lo = (0.0, 0.0, 0.0),
    prob_hi = (L, L, 1.0),
    is_periodic = (true, true, true),
    max_level = 1,
    ref_ratio = 2,
    max_grid_size = 8,
    blocking_factor = 4,
    n_ghost = 2,
)
fgrid = FluidGrid(gcfg; refine_shapes = ref_shapes)

bc_per = BCConfig(;
    xlo = BC_PERIODIC,
    xhi = BC_PERIODIC,
    ylo = BC_PERIODIC,
    yhi = BC_PERIODIC,
    zlo = BC_PERIODIC,
    zhi = BC_PERIODIC,
)
acfg = AmrConfig(; regrid_interval = 100, refine_shapes = ref_shapes)
scfg = SolverConfig(;
    n_order = 2,
    flux = FLUX_RUSANOV,
    limiter = LIMITER_MINMOD,
    cfl = 0.4,
)

fluid = FluidSolver(
    fgrid,
    MhdPhysics(MhdPeEq; gamma = 5.0 / 3.0);
    solver_cfg = scfg,
    amr_cfg = acfg,
    bc_cfg = bc_per,
)

init_state!(
    fluid,
    (x, y, z) -> SVector(rho0, ux0, 0.0, 0.0, 0.0, 0.0, bz0, pi0, pe0);
    is_primitive = true,
)

vthi = sqrt(pi0 / rho0)
species = [
    SpeciesConfig(;
        name = "proton",
        charge = 1.0,
        mass = 1.0,
        ppc = (4, 4, 1),
        density = rho0,
        u_bulk = (ux0, 0.0, 0.0),
        u_th = (vthi, vthi, vthi),
        quiet_start = true,
    ),
]

sim = CoupledMhdPicSimulation(
    fluid,
    species;
    pic_shapes = shapes,
    buffer_width = 0.1 * L,
    config = CouplingConfig(;
        feedback_alpha = 0.5,
        blend_width = 0.06 * L,
        subcycle_mode = :auto,
        n_subcycles = 2,
        init_region_only = false,
    ),
    pic_solver_cfg = HybridSolverConfig(; use_electron_pressure_eq = true, use_hall = true),
)

@assert shared_amr(sim) === sim.pic.grid.amr
ub = unit_bridge(sim)
np_init = Int(AMReX.total_number_of_particles(sim.pic.species[1].pc))
@printf(
    "Hybrid-PIC setup: L=%.1f, levels=%d, particles=%d, UnitBridge s_B=%.4f\n",
    L,
    n_levels(fgrid),
    np_init,
    ub.s_B
)

# ## 2. Coupled AMR Mesh, SDF Weights & Initial Particle Distribution
#
# Panel **(a)** renders the 2-level `AmrCore` FABs, cells, and `cell_status` masks
# (Pure Fluid / Kinetic Buffer / Kinetic Active) bounded by the `BoxShape ∪ SphereShape`
# contour. Panel **(b)** displays the smooth $C^1$ cosine SDF weight $w_{\text{sdf}}$
# overlaid with quiet-start Level 0 and Level 1 ion macro-particles.

parts_init = extract_pic_particles_2d(sim.pic.species[1], sim.pic.grid; max_per_level = 1800)
xw0, yw0, w0 = extract_level_field(sim.sdf_weights[1], sim.fluid.grid, 0, 1)
xw1, yw1, w1 = extract_level_field(sim.sdf_weights[2], sim.fluid.grid, 1, 1)

fig_mesh = Figure(; size = (1140, 470), fontsize = 14)

ax1 = Axis(
    fig_mesh[1, 1];
    title = "(a) 2-Level Shared AmrCore Mesh & Coupling Masks",
    xlabel = "x [d_i]",
    ylabel = "y [d_i]",
    aspect = Makie.DataAspect(),
)
res_mesh = plot_amr_coupling_mesh!(ax1, sim)
axislegend(
    ax1,
    res_mesh.legend_elems,
    res_mesh.legend_labels;
    position = :lt,
    framevisible = true,
    backgroundcolor = (:white, 0.85),
    labelsize = 11,
)

ax2 = Axis(
    fig_mesh[1, 2];
    title = "(b) C¹ Cosine SDF Weight w_sdf & Initial Particles",
    xlabel = "x [d_i]",
    ylabel = "y [d_i]",
    aspect = Makie.DataAspect(),
)
hm_w = heatmap!(ax2, xw0, yw0, w0; colormap = :viridis, colorrange = (0.0, 1.0))
heatmap!(ax2, xw1, yw1, w1; colormap = :viridis, colorrange = (0.0, 1.0))
scatter!(
    ax2,
    parts_init[1][1],
    parts_init[1][2];
    color = (:cyan, 0.75),
    markersize = 2.6,
    label = "Level 0 ions",
)
scatter!(
    ax2,
    parts_init[2][1],
    parts_init[2][2];
    color = (:orange, 0.8),
    markersize = 2.4,
    label = "Level 1 ions",
)
draw_shape_outlines!(ax2, coupling_region(sim).shapes; color = :red, linewidth = 2.0)
Colorbar(fig_mesh[1, 3], hm_w; label = "w_sdf")
axislegend(
    ax2;
    position = :lt,
    framevisible = true,
    backgroundcolor = (:white, 0.85),
    labelsize = 11,
)

fig_mesh

# ## 3. Coupled Simulation Over $T_{\text{end}} = 2.0$ & Final State Diagnostics
#
# We advance the coupled system for 20 macro steps to $T_{\text{end}} = 2.0\,d_i/v_A$
# ($\Delta x_{\text{adv}} = u_{x0} T_{\text{end}} = 1.0\,d_i$) and verify how accurately
# the uniform drifting equilibrium $(\rho_0, u_{x0}, B_{z0}, P_{i0}, P_{e0})$ is
# maintained at the end of the run.

T_end = 2.0
nsteps = 20
dt = T_end / nsteps
for _ in 1:nsteps
    step!(sim, dt)
end

xr0, yr0, rho_fl0 = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iRho(MhdPeEq))
xr1, yr1, rho_fl1 = extract_level_field(sim.fluid.state_new[2], sim.fluid.grid, 1, iRho(MhdPeEq))
_, _, rux0 = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iRhoUx(MhdPeEq))
_, _, rux1 = extract_level_field(sim.fluid.state_new[2], sim.fluid.grid, 1, iRhoUx(MhdPeEq))
_, _, bz0_f = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iBz(MhdPeEq))
_, _, bz1_f = extract_level_field(sim.fluid.state_new[2], sim.fluid.grid, 1, iBz(MhdPeEq))
_, _, pi_f0 = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iP(MhdPeEq))
_, _, pe_f0 = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iPe(MhdPeEq))
ux_fl0 = rux0 ./ rho_fl0
ux_fl1 = rux1 ./ rho_fl1

@printf(
    "End state (step=%d, T=%.2f, Δx=%.2f): max|Δρ|=%.3e, max|Δu_x|=%.3e, max|ΔB_z|=%.3e\n",
    simulation_step(sim),
    simulation_time(sim),
    ux0 * simulation_time(sim),
    maximum(abs.(rho_fl0 .- rho0)),
    maximum(abs.(ux_fl0 .- ux0)),
    maximum(abs.(bz0_f .- bz0))
)

j0 = argmin(abs.(yr0 .- 0.5 * L))
j1 = argmin(abs.(yr1 .- 0.5 * L))
st0_cut = res_mesh.mesh.status[1][:, j0]

fig_results = Figure(; size = (1140, 440), fontsize = 14)

ax_r1 = Axis(
    fig_results[1, 1];
    title = "(a) Final Density ρ(x, y) at t = 2.0",
    xlabel = "x [d_i]",
    ylabel = "y [d_i]",
    aspect = Makie.DataAspect(),
)
hm_rho = heatmap!(
    ax_r1,
    xr0,
    yr0,
    rho_fl0;
    colormap = :viridis,
    colorrange = (0.85, 1.15),
)
heatmap!(
    ax_r1,
    xr1,
    yr1,
    rho_fl1;
    colormap = :viridis,
    colorrange = (0.85, 1.15),
)
draw_shape_outlines!(ax_r1, coupling_region(sim).shapes; color = :white, linewidth = 2.0)
Colorbar(fig_results[1, 2], hm_rho; label = "ρ")

ax_r2 = Axis(
    fig_results[1, 3];
    title = "(b) End-State Profile Along y = L/2 vs. Exact Equilibrium",
    xlabel = "x [d_i]",
    ylabel = "Value",
    limits = (0.0, L, 0.0, 1.25),
)
shade_coupling_bands_1d!(ax_r2, xr0, st0_cut)
hlines!(ax_r2, [rho0, ux0, pi0]; color = :gray45, linestyle = :dash, linewidth = 1.2)
lines!(ax_r2, xr0, rho_fl0[:, j0]; color = :steelblue, linewidth = 2.2, label = "ρ (L0)")
lines!(ax_r2, xr0, bz0_f[:, j0]; color = :navy, linewidth = 2.0, linestyle = :dot, label = "B_z (L0)")
lines!(ax_r2, xr0, ux_fl0[:, j0]; color = :darkorange, linewidth = 2.2, label = "u_x (L0)")
lines!(ax_r2, xr0, pi_f0[:, j0]; color = :crimson, linewidth = 2.0, label = "P_i (L0)")
lines!(ax_r2, xr0, pe_f0[:, j0]; color = :teal, linewidth = 2.0, label = "P_e (L0)")
scatter!(ax_r2, xr1, rho_fl1[:, j1]; color = :steelblue, markersize = 5)
scatter!(ax_r2, xr1, ux_fl1[:, j1]; color = :darkorange, markersize = 5)
axislegend(
    ax_r2;
    position = :rc,
    framevisible = true,
    backgroundcolor = (:white, 0.88),
    labelsize = 10,
)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig_results
