# # Demo 3: MHD (`MhdEq`) ↔ Explicit Full-PIC Drifting Plasma
#
# This demonstration simulates a **uniform periodic magnetized plasma with constant bulk
# flow** ($\rho_0 = 1.0$, $u_{x0} = 0.1$, $B_{z0} = 1.0$, $E_{y0} = u_{x0} B_{z0} = 0.1$)
# over $T_{\text{end}} = 2.0$ using two-way coupling between ideal MHD (`LingXiaoFluid.MhdEq`)
# and an explicit leapfrog Maxwell–Boris Full-PIC solver (`LingXiaoPIC.ExplicitPICSimulation`)
# on a shared `3×3` multi-FAB `AMReX.AmrCore` mesh (`max_grid_size = 8`).
#
# Key features demonstrated:
# - **Uniform Periodic Drifting Equilibrium**: Particles stream smoothly from the
#   periodically refreshed buffer shell (`buffer_refresh_interval = 1`, `prune_exterior_particles = true`)
#   across the active Full-PIC core while conserving the uniform equilibrium.
# - **Exterior Nodal Pinning (`boundary_pin_cb`)**: During every leapfrog EM substep,
#   explicit PIC nodes outside `Bit.is_kinetic_active` are pinned to the time-interpolated
#   MHD convective fields $\mathbf{B}$ and $\mathbf{E} = -\mathbf{u} \times \mathbf{B}$.
# - **Sponge Buffer Damping (`sponge_rate = 0.2`)**: Smoothly damps EM noise across the
#   `buffer_width = 0.125 L` transition shell.
#
# Run standalone via:
# ```bash
# julia --project=docs examples/03_mhd_explicit_pic.jl
# ```

using AMReX: AMReX
using CairoMakie: Axis, Colorbar, Figure, Makie, MarkerElement, axislegend, heatmap!,
    hlines!, lines!, scatter!
using LingXiaoBase: Bit, BoxShape, simulation_step, simulation_time
using LingXiaoCoupling: CoupledMhdExplicitPicSimulation, CouplingConfig, LingXiaoCoupling,
    coupling_region, shared_amr, step!, unit_bridge
using LingXiaoFluid: BCConfig, BC_PERIODIC, FLUX_RUSANOV, FluidGrid, FluidSolver,
    GridConfig, LIMITER_MINMOD, MhdEq, MhdPhysics, SolverConfig, iBz, iRho, iRhoUx,
    init_state!
using LingXiaoPIC: ExplicitSolverConfig, SpeciesConfig
using Printf: @printf
using StaticArrays: SVector

include(joinpath(pkgdir(LingXiaoCoupling), "examples", "mesh_plot_utils.jl"))

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Multi-FAB Shared Mesh & Uniform Drifting Plasma Setup
#
# We construct a `24×24` domain on $[0, 16]^2$ partitioned into `3×3` `8×8` FABs.
# A sub-relativistic bulk flow ($u_{x0} = 0.1$, $B_{z0} = 1.0$) sustains the uniform
# convective electric field $E_{y0} = -(\mathbf{u}_0 \times \mathbf{B}_0)_y = +0.1$.

L = 16.0
rho0 = 1.0
ux0 = 0.1
bz0 = 1.0
ey0 = ux0 * bz0

gcfg = GridConfig(;
    n_cells = (24, 24, 1),
    prob_lo = (0.0, 0.0, 0.0),
    prob_hi = (L, L, 1.0),
    is_periodic = (true, true, true),
    max_level = 0,
    max_grid_size = 8,
    blocking_factor = 4,
    n_ghost = 2,
)
fgrid = FluidGrid(gcfg)

bc_per = BCConfig(;
    xlo = BC_PERIODIC,
    xhi = BC_PERIODIC,
    ylo = BC_PERIODIC,
    yhi = BC_PERIODIC,
    zlo = BC_PERIODIC,
    zhi = BC_PERIODIC,
)
scfg = SolverConfig(;
    n_order = 2,
    flux = FLUX_RUSANOV,
    limiter = LIMITER_MINMOD,
    cfl = 0.4,
)
fluid = FluidSolver(fgrid, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)

init_state!(
    fluid,
    (x, y, z) -> SVector(rho0, ux0, 0.0, 0.0, 0.0, 0.0, bz0, 0.05);
    is_primitive = true,
)

species = [
    SpeciesConfig(;
        name = "ion",
        charge = 1.0,
        mass = 1.0,
        ppc = (4, 4, 1),
        density = rho0,
        u_bulk = (ux0, 0.0, 0.0),
        u_th = (0.02, 0.02, 0.02),
        quiet_start = true,
    ),
    SpeciesConfig(;
        name = "electron",
        charge = -1.0,
        mass = 0.04,
        ppc = (4, 4, 1),
        density = 0.04 * rho0,
        u_bulk = (ux0, 0.0, 0.0),
        u_th = (0.1, 0.1, 0.1),
        quiet_start = true,
    ),
]

sim = CoupledMhdExplicitPicSimulation(
    fluid,
    species;
    pic_shapes = (BoxShape((0.25 * L, 0.25 * L, -1.0), (0.75 * L, 0.75 * L, 2.0)),),
    buffer_width = 0.125 * L,
    config = CouplingConfig(;
        feedback_alpha = 0.5,
        blend_width = 0.0625 * L,
        subcycle_mode = :auto,
        n_subcycles = 2,
        init_region_only = true,
        prune_exterior_particles = true,
        buffer_refresh_interval = 1,
        sponge_rate = 0.2,
    ),
    pic_solver_cfg = ExplicitSolverConfig(; n_subcycle = 2, use_predictor_corrector = false),
)

@assert shared_amr(sim) === sim.pic.grid.amr
ub = unit_bridge(sim)

# ## 2. Multi-FAB Shared Mesh, Sponge Shell & Staggered Nodes
#
# Panel **(a)** shows the `3×3` FAB decomposition, cell classifications (Pure Fluid, Sponge
# Buffer Shell, Active Kinetic Core), and staggered explicit PIC nodes (`node_status`).
# Panel **(b)** zooms into the upper-right coupling corner `[0.55 L, 0.95 L]²`, displaying
# exact cell-center vs. nodal staggering.

ns0 = extract_node_status(sim.pic.grid, 0)
m_data = extract_amr_mesh_data(sim.fluid.grid)

fig_mesh = Figure(; size = (1140, 470), fontsize = 14)

ax1 = Axis(
    fig_mesh[1, 1];
    title = "(a) 3×3 Multi-FAB Mesh, Sponge Shell & Nodal Mask",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
)
res_mesh = plot_amr_coupling_mesh!(ax1, sim)
scatter!(ax1, ns0.xe, ns0.ye; color = :gray35, markersize = 4.0, marker = :cross)
scatter!(ax1, ns0.xb, ns0.yb; color = :darkorange, markersize = 4.8)
scatter!(ax1, ns0.xa, ns0.ya; color = :crimson, markersize = 4.8)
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
    ["Pinned nodes", "Sponge buffer nodes", "Active kinetic nodes"],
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
    title = "(b) Corner Zoom: FV Cell Centers vs. EM Grid Nodes",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
    limits = (0.55 * L, 0.95 * L, 0.55 * L, 0.95 * L),
)
plot_amr_coupling_mesh!(ax2, sim)
cx_sub = [x for x in m_data.xc[1] if 0.55 * L <= x <= 0.95 * L]
cy_sub = [y for y in m_data.yc[1] if 0.55 * L <= y <= 0.95 * L]
cc_x = [x for _ in cy_sub, x in cx_sub]
cc_y = [y for y in cy_sub, _ in cx_sub]
scatter!(
    ax2,
    vec(cc_x),
    vec(cc_y);
    color = :navy,
    markersize = 4.2,
    marker = :rect,
    label = "FV cell centers",
)
scatter!(ax2, ns0.xa, ns0.ya; color = :crimson, markersize = 6.0, label = "Active EM nodes")
scatter!(ax2, ns0.xb, ns0.yb; color = :darkorange, markersize = 6.0, label = "Sponge nodes")
scatter!(
    ax2,
    ns0.xe,
    ns0.ye;
    color = :gray30,
    markersize = 5.5,
    marker = :cross,
    label = "Pinned nodes",
)
axislegend(
    ax2;
    position = :rt,
    framevisible = true,
    backgroundcolor = (:white, 0.9),
    labelsize = 10,
)

fig_mesh

# ## 3. Coupled Simulation Over $T_{\text{end}} = 2.0$ & Final State Diagnostics
#
# We advance 20 macro steps (`dt = 0.1`, auto-subcycling the explicit EM/Boris solver) to
# $T_{\text{end}} = 2.0$ ($\Delta x_{\text{adv}} = 0.2$) and verify equilibrium preservation
# and exterior convective $E_y = +0.1$ pinning at the end of the run.

T_end = 2.0
nsteps = 20
dt = T_end / nsteps
for _ in 1:nsteps
    step!(sim, dt)
end

xn, yn, ey_pic = extract_nodal_field(
    sim.pic.node_E[1],
    sim.pic.grid,
    0,
    2;
    scale = ub.inv_E,
)
_, _, bz_pic = extract_nodal_field(
    sim.pic.node_B[1],
    sim.pic.grid,
    0,
    3;
    scale = ub.inv_B,
)
xf, yf, rho_fl = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iRho(MhdEq))
_, _, rhoux_fl = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iRhoUx(MhdEq))
_, _, bz_fl = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iBz(MhdEq))
ux_fl = rhoux_fl ./ rho_fl
ey_fl_conv = ux_fl .* bz_fl

max_ext_err = Ref(0.0)
ns_mf = sim.pic.grid.node_status[1]
ey_mf = sim.pic.node_E[1]
AMReX.each_fab(ey_mf) do mfi, vbx, arr
    nsa = AMReX.iarray4(ns_mf, mfi)
    rx, ry, rz = AMReX.bounds(vbx)
    k0 = first(rz)
    for j in ry, i in rx
        if !Bit.is_kinetic_active(nsa[i, j, k0, 1])
            err = abs(Float64(arr[i, j, k0, 2]) * ub.inv_E - ey0)
            max_ext_err[] = max(max_ext_err[], err)
        end
    end
end
@printf(
    "End state (step=%d, T=%.2f): max|Δρ|=%.3e, max|Δu_x|=%.3e, max|ΔB_z|=%.3e, ext E_y err=%.3e\n",
    simulation_step(sim),
    simulation_time(sim),
    maximum(abs.(rho_fl .- rho0)),
    maximum(abs.(ux_fl .- ux0)),
    maximum(abs.(bz_fl .- bz0)),
    max_ext_err[]
)

j_fl = argmin(abs.(yf .- 0.5 * L))
j_nd = argmin(abs.(yn .- 0.5 * L))
st_cut = m_data.status[1][:, j_fl]

fig_results = Figure(; size = (1140, 440), fontsize = 14)

ax_r1 = Axis(
    fig_results[1, 1];
    title = "(a) Final Nodal E_y / s_E at t = 2.0 (Fluid Units)",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
)
hm_ey = heatmap!(
    ax_r1,
    xn,
    yn,
    ey_pic;
    colormap = :viridis,
    colorrange = (0.05, 0.15),
)
draw_shape_outlines!(ax_r1, coupling_region(sim).shapes; color = :white, linewidth = 2.0)
Colorbar(fig_results[1, 2], hm_ey; label = "E_y / s_E")

ax_r2 = Axis(
    fig_results[1, 3];
    title = "(b) End-State Profile Along y = L/2 vs. Exact Equilibrium",
    xlabel = "x",
    ylabel = "Field (Fluid Units)",
    limits = (0.0, L, -0.05, 1.15),
)
shade_coupling_bands_1d!(ax_r2, xf, st_cut)
hlines!(ax_r2, [rho0, ey0]; color = :gray45, linestyle = :dash, linewidth = 1.2)
lines!(ax_r2, xf, rho_fl[:, j_fl]; color = :steelblue, linewidth = 2.2, label = "ρ MHD")
lines!(ax_r2, xf, bz_fl[:, j_fl]; color = :crimson, linewidth = 2.0, label = "B_z MHD")
scatter!(ax_r2, xn, bz_pic[:, j_nd]; color = :crimson, markersize = 5, label = "B_z PIC / s_B")
lines!(ax_r2, xf, ey_fl_conv[:, j_fl]; color = :navy, linewidth = 2.2, label = "E_y MHD (-u×B)")
scatter!(ax_r2, xn, ey_pic[:, j_nd]; color = :navy, markersize = 5, label = "E_y PIC / s_E")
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
