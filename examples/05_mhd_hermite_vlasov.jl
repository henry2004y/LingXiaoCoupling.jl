# # Demo 5: MHD (`MhdEq`) ↔ `LingXiaoHermite.jl` AW-Hermite DG
#
# This demonstration simulates a **uniform periodic magnetized plasma with constant bulk
# flow** ($\rho_0 = 1.0$, $u_{x0} = 0.5$, $B_{z0} = 1.0$, $P_0 = 0.5$) over
# $T_{\text{end}} = 0.20$ using **level-embedded coupling** (`coupling_level = 1`) between
# a 2-level AMR MHD solver (`LingXiaoFluid.MhdEq`) and the asymmetrically weighted Hermite
# DG Vlasov–Maxwell solver (`LingXiaoHermite.jl`, via `LingXiaoCouplingHermiteExt`).
#
# Key features demonstrated:
# - **Uniform Periodic Drifting Equilibrium**: Level 0 evolves pure MHD everywhere while
#   the Level 1 embedded two-species (`:e`, `:i`) AW-Hermite DG solver advects the shifted
#   Maxwellian state driven by coarse–fine MHD boundary traces.
# - **Level-Embedded AMR Coupling (`coupling_level = 1`)**: Hermite DG lives exclusively
#   on the refined Level 1 `BoxArray` of the shared `AmrCore`.
# - **Coarse–Fine Face Coupling (`uncovered_faces`)**: `ext_em_bc_cb` and
#   `ext_trace_bc_cb` populate Level 1 ghost EM fields and exterior Hermite upwind traces
#   directly along `species_states[s].uncovered_faces`.
#
# Run standalone via:
# ```bash
# julia --project=docs examples/05_mhd_hermite_vlasov.jl
# ```

using AMReX: AMReX
using CairoMakie: Axis, Colorbar, Figure, LineElement, Makie, axislegend, heatmap!,
    hlines!, lines!, linesegments!, scatter!
using LingXiaoBase: AbstractGeoShape, BoxShape, gll_basis, simulation_step, simulation_time
using LingXiaoCoupling: CoupledMhdHermiteSimulation, CouplingConfig, LingXiaoCoupling,
    coupling_region, dg_gll_to_fv, shared_amr, step!, unit_bridge
using LingXiaoFluid: AmrConfig, BCConfig, BC_PERIODIC, FLUX_RUSANOV, FluidGrid,
    FluidSolver, GridConfig, LIMITER_MINMOD, MhdEq, MhdPhysics, SolverConfig, iBz, iRho,
    iRhoUx, init_state!
using LingXiaoHermite: LingXiaoHermite, extract_hermite_moments!
using Printf: @printf
using StaticArrays: SVector

include(joinpath(pkgdir(LingXiaoCoupling), "examples", "mesh_plot_utils.jl"))

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Level-Embedded 2-Level Grid (`coupling_level = 1`) & Drifting Plasma
#
# We refine the central patch $[0.375 L, 0.625 L]^2 = [12, 20]^2$ on a `16×16` base grid
# on $[0, 32]^2$ (`ref_ratio = 2`, giving `8×8` fine Hermite DG cells of width $\Delta x_1 = 1.0$
# on Level 1 with `P = 2` and `Nv = (3, 3, 3)`).

L = 32.0
rho0 = 1.0
ux0 = 0.5
bz0 = 1.0
p0 = 0.5

ref_h = AbstractGeoShape[BoxShape((0.375 * L, 0.375 * L, -1.0), (0.625 * L, 0.625 * L, 2.0))]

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
fgrid = FluidGrid(gcfg; refine_shapes = ref_h)

bc_per = BCConfig(;
    xlo = BC_PERIODIC,
    xhi = BC_PERIODIC,
    ylo = BC_PERIODIC,
    yhi = BC_PERIODIC,
    zlo = BC_PERIODIC,
    zhi = BC_PERIODIC,
)
acfg = AmrConfig(; regrid_interval = 100, refine_shapes = ref_h)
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

sim = CoupledMhdHermiteSimulation(
    fluid;
    Nv = (3, 3, 3),
    P = 2,
    mass_ratio = 25.0,
    wpe_wce = 2.0,
    coupling_level = 1,
    pic_shapes = ref_h,
    buffer_width = 0.0,
    config = CouplingConfig(;
        feedback_alpha = 0.5,
        blend_width = 0.03 * L,
        subcycle_mode = :auto,
    ),
)

@assert shared_amr(sim) === sim.secondary.grid.amr
ub = unit_bridge(sim)
uf_segs = extract_hermite_uncovered_faces_2d(sim.secondary)
@printf(
    "Hermite setup: coupling_level=%d, uncovered_faces=%d, UnitBridge s_rho=%.1f, s_t=%.1f\n",
    sim.secondary.grid.coupling_level,
    length(sim.secondary.species_states[1].uncovered_faces),
    ub.s_rho,
    ub.s_t
)

# ## 2. Level-Embedded Mesh & Coarse–Fine `uncovered_faces`
#
# Panel **(a)** shows the full Level 0 pure-MHD FV mesh alongside the Level 1 embedded
# Hermite DG FABs and the exact coarse–fine boundary segments (`uncovered_faces`) where
# MHD boundary traces enter the Hermite DG solver. Panel **(b)** zooms into `[0.30 L, 0.70 L]²`
# showing $2 \times 2$ GLL DG nodes inside every Level 1 cell.

xg_h, yg_h = extract_gll_nodes_2d(sim.secondary.grid, sim.secondary.fields.Bz, 1, 2)

fig_mesh = Figure(; size = (1140, 470), fontsize = 14)

ax1 = Axis(
    fig_mesh[1, 1];
    title = "(a) Level-Embedded Mesh (coupling_level = 1) & Uncovered Faces",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
)
res_mesh = plot_amr_coupling_mesh!(ax1, sim)
linesegments!(ax1, uf_segs; color = :magenta, linewidth = 3.5)
elems1 = vcat(
    res_mesh.legend_elems,
    [LineElement(; color = :magenta, linestyle = :solid, linewidth = 3.5)],
)
labels1 = vcat(res_mesh.legend_labels, ["Hermite uncovered_faces"])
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
    title = "(b) Level 1 Embedded Patch Zoom [0.30 L, 0.70 L]²",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
    limits = (0.3 * L, 0.7 * L, 0.3 * L, 0.7 * L),
)
plot_amr_coupling_mesh!(ax2, sim)
scatter!(
    ax2,
    xg_h,
    yg_h;
    color = :navy,
    markersize = 5.2,
    label = "Hermite GLL nodes (L1)",
)
linesegments!(
    ax2,
    uf_segs;
    color = :magenta,
    linewidth = 3.8,
    label = "Coarse–fine trace faces",
)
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
# We run 10 macro steps to $T_{\text{end}} = 0.20$ with automatic RK3 Vlasov–Maxwell CFL
# subcycling (`subcycle_mode = :auto`), then compare Level 0 MHD, Level 1 MHD, and
# extracted Hermite density $\rho_H / s_\rho$ against the uniform drifting equilibrium.

T_end = 0.2
nsteps = 10
dt = T_end / nsteps
for _ in 1:nsteps
    step!(sim, dt)
end

hgrid = sim.secondary.grid
ba_h = AMReX.box_array(hgrid, hgrid.coupling_level)
dm_h = AMReX.dist_map(hgrid, hgrid.coupling_level)
nn_h = hgrid.P^2
alloc_h() = AMReX.MultiFab(ba_h, dm_h, nn_h, 0)
m_rho, m_mx, m_my, m_mz = alloc_h(), alloc_h(), alloc_h(), alloc_h()
m_pxx, m_pyy, m_pzz = alloc_h(), alloc_h(), alloc_h()
m_pxy, m_pxz, m_pyz = alloc_h(), alloc_h(), alloc_h()
extract_hermite_moments!(
    m_rho,
    m_mx,
    m_my,
    m_mz,
    m_pxx,
    m_pyy,
    m_pzz,
    m_pxy,
    m_pxz,
    m_pyz,
    sim.secondary.species_states,
    hgrid,
)

xr0, yr0, rho0_f = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iRho(MhdEq))
xr1, yr1, rho1_f = extract_level_field(sim.fluid.state_new[2], sim.fluid.grid, 1, iRho(MhdEq))
_, _, rux0 = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iRhoUx(MhdEq))
_, _, bz0_f = extract_level_field(sim.fluid.state_new[1], sim.fluid.grid, 0, iBz(MhdEq))
ux0_f = rux0 ./ rho0_f

bh = gll_basis(Val(hgrid.P), Float64)
rho_h1 = fill(NaN, length(xr1), length(yr1))
AMReX.each_fab(m_rho) do _, vbx, arr
    rx, ry, rz = AMReX.bounds(vbx)
    k0 = first(rz)
    for j in ry, i in rx
        rho_h1[i + 1, j + 1] = ub.inv_rho * dg_gll_to_fv(arr, i, j, k0, bh.w, Val(2))
    end
end

function hermite_degree_spectrum(sp_state)
    M = sp_state.species.M
    dmax = (M[1] - 1) + (M[2] - 1) + (M[3] - 1)
    sums = zeros(Float64, dmax + 1)
    cnts = zeros(Int, dmax + 1)
    for p in sp_state.patches
        C = p.C
        for k in 1:size(C, 7), j in 1:size(C, 6), i in 1:size(C, 5), q in 1:size(C, 4)
            for p3 in 1:M[3], p2 in 1:M[2], p1 in 1:M[1]
                d = (p1 - 1) + (p2 - 1) + (p3 - 1)
                sums[d + 1] += Float64(C[p1, p2, p3, q, i, j, k])^2
                cnts[d + 1] += 1
            end
        end
    end
    return 0:dmax, [cnts[d + 1] > 0 ? sqrt(sums[d + 1] / cnts[d + 1]) : 0.0 for d in 0:dmax]
end

degs_e, amp_e = hermite_degree_spectrum(sim.secondary.species_states[1])
degs_i, amp_i = hermite_degree_spectrum(sim.secondary.species_states[2])

@printf(
    "End state (step=%d, T=%.2f): max|Δρ|=%.3e, max|Δu_x|=%.3e, max|ΔB_z|=%.3e\n",
    simulation_step(sim),
    simulation_time(sim),
    maximum(abs.(rho0_f .- rho0)),
    maximum(abs.(ux0_f .- ux0)),
    maximum(abs.(bz0_f .- bz0))
)

j0 = argmin(abs.(yr0 .- 0.5 * L))
j1 = argmin(abs.(yr1 .- 0.5 * L))
m_data = extract_amr_mesh_data(sim.fluid.grid)
st0_cut = m_data.status[1][:, j0]

fig_results = Figure(; size = (1260, 400), fontsize = 14)

ax_r1 = Axis(
    fig_results[1, 1];
    title = "(a) Final Density ρ(x, y) at t = 0.20",
    xlabel = "x",
    ylabel = "y",
    aspect = Makie.DataAspect(),
)
hm_rho = heatmap!(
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
Colorbar(fig_results[1, 2], hm_rho; label = "ρ")

ax_r2 = Axis(
    fig_results[1, 3];
    title = "(b) End-State Profile Along y = L/2",
    xlabel = "x",
    ylabel = "Value",
    limits = (0.0, L, 0.35, 1.15),
)
shade_coupling_bands_1d!(ax_r2, xr0, st0_cut)
hlines!(ax_r2, [rho0, ux0]; color = :gray45, linestyle = :dash, linewidth = 1.2)
lines!(ax_r2, xr0, rho0_f[:, j0]; color = :steelblue, linewidth = 2.2, label = "ρ MHD (L0)")
lines!(ax_r2, xr0, ux0_f[:, j0]; color = :darkorange, linewidth = 2.2, label = "u_x MHD (L0)")
lines!(ax_r2, xr0, bz0_f[:, j0]; color = :navy, linewidth = 2.0, label = "B_z MHD (L0)")
scatter!(ax_r2, xr1, rho1_f[:, j1]; color = :steelblue, markersize = 5.0, label = "ρ MHD (L1)")
scatter!(
    ax_r2,
    xr1,
    rho_h1[:, j1];
    color = :magenta,
    marker = :diamond,
    markersize = 5.0,
    label = "Hermite ρ_H / s_ρ",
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
    title = "(c) Hermite Modal Spectrum at t = 0.20",
    xlabel = "Hermite degree n_x + n_y + n_z",
    ylabel = "RMS |C_{nmp}|",
    yscale = log10,
)
lines!(
    ax_r3,
    collect(degs_e),
    max.(amp_e, 1.0e-12);
    color = :teal,
    linewidth = 2.2,
    label = "Electrons (:e)",
)
scatter!(ax_r3, collect(degs_e), max.(amp_e, 1.0e-12); color = :teal, markersize = 7)
lines!(
    ax_r3,
    collect(degs_i),
    max.(amp_i, 1.0e-12);
    color = :darkorange,
    linewidth = 2.2,
    label = "Ions (:i)",
)
scatter!(ax_r3, collect(degs_i), max.(amp_i, 1.0e-12); color = :darkorange, markersize = 7)
axislegend(
    ax_r3;
    position = :rt,
    framevisible = true,
    backgroundcolor = (:white, 0.88),
    labelsize = 10,
)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig_results
