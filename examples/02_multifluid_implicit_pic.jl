# # Demo 2: 5-Moment Two-Fluid (`FiveMomentEq{2}`) ↔ Semi-Implicit Full-PIC
#
# This demonstration simulates a **uniform periodic magnetized drifting plasma**
# ($\rho_{i0} = 1.0$, $\rho_{e0} = 0.04$, $u_{x0} = 0.5$, $B_{z0} = 1.0$,
# $E_{y0} = u_{x0} B_{z0} = 0.5$) over $T_{\text{end}} = 1.0$ using two-way embedded
# coupling between a two-species 5-moment multi-fluid solver (`LingXiaoFluid.FiveMomentEq{2}`,
# $c_{\text{light}} = 5.0$, $m_i / m_e = 25$) and the semi-implicit ECsim Full-PIC solver
# (`LingXiaoPIC.ImplicitPICSimulation`) on a shared 2-level `AMReX.AmrCore`.
#
# Key features demonstrated:
# - **Uniform Periodic Drifting Equilibrium**: Sustains exact $\mathbf{E}\times\mathbf{B}$
#   convection ($\mathbf{E}_0 = -\mathbf{u}_0 \times \mathbf{B}_0$) across fluid cells,
#   Dirichlet-lifted exterior nodes, and active ECsim GMRES nodes.
# - **Staggered Cell-vs-Node Coupling**: Fluid variables live at cell centers while
#   ECsim evolves nodal `E` and `B` using `active_only` GMRES linear operators with
#   Dirichlet boundary lifting on `!Bit.is_kinetic_active` exterior nodes.
# - **Automatic Relativistic & CGS-Gaussian `UnitBridge`**: Translates fluid ($\mu_0 = 1$,
#   $c_F = 5$) to PIC ($4\pi$, $c_P = 1$) normalization automatically.
#
# Run standalone via:
# ```bash
# julia --project=docs examples/02_multifluid_implicit_pic.jl
# ```

using AMReX: AMReX
using CairoMakie: Axis, Colorbar, Figure, Makie, MarkerElement, axislegend, heatmap!,
    hlines!, lines!, scatter!
using LingXiaoBase: AbstractGeoShape, BoxShape, simulation_step, simulation_time
using LingXiaoCoupling: CoupledMhdImplicitPicSimulation, CouplingConfig, LingXiaoCoupling,
    coupling_region, shared_amr, step!, unit_bridge
using LingXiaoFluid: AmrConfig, BCConfig, BC_PERIODIC, FLUX_RUSANOV, FiveMomentEq,
    FiveMomentPhysics, FluidGrid, FluidSolver, GridConfig, LIMITER_MINMOD, SolverConfig,
    iBz, iEy, iFluidMx, iFluidRho, init_state!
using LingXiaoPIC: ImplicitSolverConfig, SpeciesConfig
using Printf: @printf
using StaticArrays: SVector

include(joinpath(pkgdir(LingXiaoCoupling), "examples", "mesh_plot_utils.jl"))

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Shared 2-Level Grid & Uniform Drifting 5-Moment Setup
#
# We use a `16×16` base grid on $[0, 16]^2$ refined by `ref_ratio = 2` around the central
# box $[4, 12]^2$. The plasma drifts uniformly at $u_{x0} = 0.5$ ($v / c_F = 0.1$) across
# $B_{z0} = 1.0$, supporting the uniform convective electric field $E_{y0} = +0.5$.

L = 16.0
rhoi0 = 1.0
rhoe0 = 0.04
ux0 = 0.5
bz0 = 1.0
c_light = 5.0
ey0 = ux0 * bz0

ref_box = AbstractGeoShape[BoxShape((0.25 * L, 0.25 * L, -1.0), (0.75 * L, 0.75 * L, 2.0))]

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
fgrid = FluidGrid(gcfg; refine_shapes = ref_box)

bc_per = BCConfig(;
    xlo = BC_PERIODIC,
    xhi = BC_PERIODIC,
    ylo = BC_PERIODIC,
    yhi = BC_PERIODIC,
    zlo = BC_PERIODIC,
    zhi = BC_PERIODIC,
)
acfg = AmrConfig(; regrid_interval = 100, refine_shapes = ref_box)
scfg = SolverConfig(;
    n_order = 2,
    flux = FLUX_RUSANOV,
    limiter = LIMITER_MINMOD,
    cfl = 0.4,
)
phys = FiveMomentPhysics(
    FiveMomentEq{2};
    gamma = 5.0 / 3.0,
    q_over_m = (1.0, -25.0),
    c_light = c_light,
)
fluid = FluidSolver(fgrid, phys; solver_cfg = scfg, amr_cfg = acfg, bc_cfg = bc_per)

init_state!(
    fluid,
    (x, y, z) -> SVector(
        rhoi0, ux0, 0.0, 0.0, 0.05,
        rhoe0, ux0, 0.0, 0.0, 0.05,
        0.0, 0.0, bz0,
        0.0, ey0, 0.0,
        0.0, 0.0,
    );
    is_primitive = true,
)

# Match PIC charges to `(q/m)_P = (q/m)_F / sqrt(4π)` and velocities `u_P = u_F / c_light`
species = [
    SpeciesConfig(;
        name = "ion",
        charge = 1.0 / sqrt(4π),
        mass = 1.0,
        ppc = (3, 3, 1),
        density = rhoi0,
        u_bulk = (ux0 / c_light, 0.0, 0.0),
        u_th = (0.02, 0.02, 0.02),
        quiet_start = true,
    ),
    SpeciesConfig(;
        name = "electron",
        charge = -1.0 / sqrt(4π),
        mass = 0.04,
        ppc = (3, 3, 1),
        density = rhoe0,
        u_bulk = (ux0 / c_light, 0.0, 0.0),
        u_th = (0.1, 0.1, 0.1),
        quiet_start = true,
    ),
]

sim = CoupledMhdImplicitPicSimulation(
    fluid,
    species;
    pic_shapes = ref_box,
    buffer_width = 0.125 * L,
    config = CouplingConfig(;
        feedback_alpha = 0.5,
        blend_width = 0.0625 * L,
        n_subcycles = 2,
        init_region_only = false,
    ),
    pic_solver_cfg = ImplicitSolverConfig(;
        tol = 1.0e-8,
        max_iter = 100,
        charge_conserving = false,
    ),
)

@assert shared_amr(sim) === sim.pic.grid.amr
ub = unit_bridge(sim)
@printf(
    "Implicit Full-PIC UnitBridge (c_light=%.1f): s_t=%.3f, s_B=%.4f, s_E=%.5f\n",
    c_light,
    ub.s_t,
    ub.s_B,
    ub.s_E
)

# ## 2. Staggered Cell-vs-Node AMR Mesh & Two-Species Particle Layout
#
# Panel **(a)** overlays `pic.grid.node_status` onto the 2-level FV cells, showing which
# nodes enter the active ECsim GMRES solve (`Bit.is_kinetic_active`) versus exterior nodes
# held by Dirichlet lifting. Panel **(b)** displays the quiet-start ion and electron
# macro-particles across Levels 0 and 1.

ns0 = extract_node_status(sim.pic.grid, 0)
ns1 = extract_node_status(sim.pic.grid, 1)
ions = extract_pic_particles_2d(sim.pic.species[1], sim.pic.grid; max_per_level = 1500)
elecs = extract_pic_particles_2d(sim.pic.species[2], sim.pic.grid; max_per_level = 1500)

fig_mesh = Figure(; size = (1140, 470), fontsize = 14)

ax1 = Axis(
    fig_mesh[1, 1];
    title = "(a) 2-Level Cell-vs-Node Mesh (GMRES vs. Dirichlet Nodes)",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
)
res_mesh = plot_amr_coupling_mesh!(ax1, sim)
scatter!(ax1, ns0.xe, ns0.ye; color = :gray35, markersize = 4.5, marker = :cross)
scatter!(ax1, ns0.xb, ns0.yb; color = :darkorange, markersize = 5.5)
scatter!(ax1, ns1.xa, ns1.ya; color = :crimson, markersize = 4.5)
elems1 = vcat(
    res_mesh.legend_elems[1:3],
    [
        MarkerElement(; color = :gray35, marker = :cross, markersize = 8),
        MarkerElement(; color = :darkorange, marker = :circle, markersize = 7),
        MarkerElement(; color = :crimson, marker = :circle, markersize = 7),
    ],
)
labels1 = vcat(
    res_mesh.legend_labels[1:3],
    ["Exterior pinned nodes", "Buffer nodes (L0)", "Active GMRES nodes (L1)"],
)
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
    title = "(b) Two-Species Quiet-Start Particle Distribution",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
)
plot_amr_coupling_mesh!(ax2, sim; show_cells = false)
scatter!(
    ax2,
    ions[2][1],
    ions[2][2];
    color = (:navy, 0.65),
    markersize = 2.8,
    label = "Ions (L1)",
)
scatter!(
    ax2,
    elecs[2][1],
    elecs[2][2];
    color = (:teal, 0.6),
    markersize = 2.5,
    label = "Electrons (L1)",
)
scatter!(
    ax2,
    ions[1][1],
    ions[1][2];
    color = (:royalblue, 0.55),
    markersize = 2.8,
    label = "Ions (L0)",
)
axislegend(
    ax2;
    position = :lt,
    framevisible = true,
    backgroundcolor = (:white, 0.88),
    labelsize = 10,
)

fig_mesh

# ## 3. Coupled Simulation Over $T_{\text{end}} = 1.0$ & Final State Diagnostics
#
# We run 40 steps (`dt = 0.025`, respecting the explicit `c_light = 5.0` 5-moment CFL on
# $\Delta x_1 = 0.5$) to $T_{\text{end}} = 1.0$ ($\Delta x_{\text{adv}} = 0.5$) and compare
# both the 5-moment fluid state and the Full-PIC nodal fields against the exact equilibrium.

T_end = 1.0
nsteps = 40
dt = T_end / nsteps
for _ in 1:nsteps
    step!(sim, dt)
end

xr0, yr0, rho0 = extract_level_field(
    sim.fluid.state_new[1],
    sim.fluid.grid,
    0,
    iFluidRho(FiveMomentEq{2}, 1),
)
xr1, yr1, rho1 = extract_level_field(
    sim.fluid.state_new[2],
    sim.fluid.grid,
    1,
    iFluidRho(FiveMomentEq{2}, 1),
)
_, _, mx_fl0 = extract_level_field(
    sim.fluid.state_new[1],
    sim.fluid.grid,
    0,
    iFluidMx(FiveMomentEq{2}, 1),
)
_, _, bz_fl = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iBz(FiveMomentEq{2}))
_, _, ey_fl = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iEy(FiveMomentEq{2}))
ux_fl0 = mx_fl0 ./ rho0

xn0, yn0, bz_pic = extract_nodal_field(
    sim.pic.node_B[1],
    sim.pic.grid,
    0,
    3;
    scale = ub.inv_B,
)
_, _, ey_pic = extract_nodal_field(
    sim.pic.node_E[1],
    sim.pic.grid,
    0,
    2;
    scale = ub.inv_E,
)

@printf(
    "End state (step=%d, T=%.2f, Δx=%.2f): max|Δρ_i|=%.3e, max|Δu_xi|=%.3e, max|ΔB_z|=%.3e, max|ΔE_y|=%.3e\n",
    simulation_step(sim),
    simulation_time(sim),
    ux0 * simulation_time(sim),
    maximum(abs.(rho0 .- rhoi0)),
    maximum(abs.(ux_fl0 .- ux0)),
    maximum(abs.(bz_fl .- bz0)),
    maximum(abs.(ey_fl .- ey0))
)

j_fl = argmin(abs.(yr0 .- 0.5 * L))
j_nd = argmin(abs.(yn0 .- 0.5 * L))
st_cut = res_mesh.mesh.status[1][:, j_fl]

fig_results = Figure(; size = (1140, 440), fontsize = 14)

ax_r1 = Axis(
    fig_results[1, 1];
    title = "(a) Final Ion Density ρ_i(x, y) at t = 1.0",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
)
hm_r = heatmap!(
    ax_r1,
    xr0,
    yr0,
    rho0;
    colormap = :viridis,
    colorrange = (0.85, 1.15),
)
heatmap!(ax_r1, xr1, yr1, rho1; colormap = :viridis, colorrange = (0.85, 1.15))
draw_shape_outlines!(ax_r1, coupling_region(sim).shapes; color = :white, linewidth = 2.0)
Colorbar(fig_results[1, 2], hm_r; label = "ρ_i")

ax_r2 = Axis(
    fig_results[1, 3];
    title = "(b) End-State Profile Along y = L/2 (Fluid vs. ECsim)",
    xlabel = "x",
    ylabel = "Normalized Field",
    limits = (0.0, L, 0.25, 1.2),
)
shade_coupling_bands_1d!(ax_r2, xr0, st_cut)
hlines!(ax_r2, [rhoi0, ux0]; color = :gray45, linestyle = :dash, linewidth = 1.2)
lines!(ax_r2, xr0, rho0[:, j_fl]; color = :steelblue, linewidth = 2.2, label = "ρ_i (5-Moment)")
lines!(ax_r2, xr0, bz_fl[:, j_fl]; color = :navy, linewidth = 2.2, label = "B_z (5-Moment)")
scatter!(ax_r2, xn0, bz_pic[:, j_nd]; color = :navy, markersize = 5.5, label = "B_z (ECsim / s_B)")
lines!(ax_r2, xr0, ux_fl0[:, j_fl]; color = :darkorange, linewidth = 2.0, label = "u_xi (5-Moment)")
lines!(ax_r2, xr0, ey_fl[:, j_fl]; color = :crimson, linewidth = 2.2, label = "E_y (5-Moment)")
scatter!(ax_r2, xn0, ey_pic[:, j_nd]; color = :crimson, markersize = 5.5, label = "E_y (ECsim / s_E)")
axislegend(
    ax_r2;
    position = :rt,
    framevisible = true,
    backgroundcolor = (:white, 0.88),
    labelsize = 9.5,
)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig_results
