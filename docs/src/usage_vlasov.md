```@meta
CurrentModule = LingXiaoCoupling
```

# MHD ↔ Vlasov DG Guide (`BoltzX` & `Hermite`)

`LingXiaoCoupling.jl` extends shared-`AmrCore` coupling beyond particles to Eulerian kinetic distribution solvers via package extensions:

- **`LingXiaoCouplingBoltzXExt`**: Fluid ↔ Hybrid-Vlasov DG (`LingXiaoBoltzX.jl`).
- **`LingXiaoCouplingHermiteExt`**: Fluid ↔ AW-Hermite DG Vlasov–Maxwell (`LingXiaoHermite.jl`).

Both solvers evolve nodal Gauss–Lobatto–Legendre (GLL) Discontinuous Galerkin solutions in space, so fluid ↔ kinetic transfers use [`fv_to_dg_gll!`](@ref) and [`dg_gll_to_fv`](@ref) internally.

---

## 1. MHD / Multi-Fluid ↔ `LingXiaoBoltzX.jl` (Hybrid-Vlasov DG)

::: tip Runnable Demonstration
See [Demo 4: MHD (`MhdEq`) ↔ `LingXiaoBoltzX.jl` Hybrid-Vlasov DG](examples/04_mhd_boltzx_vlasov.md) for a 2-level AMR drifting-plasma simulation ($T_{\text{end}} = 0.20$) with generated FV ↔ GLL DG mesh figures, coarse–fine interface zoom, and active-cell shifted Maxwellian $f(v_x, v_y)$ slices.
:::

Load `using LingXiaoBoltzX` before constructing [`CoupledMhdBoltzXSimulation`](@ref). It wraps `fluid.grid.amr` into a shared `DGGrid{ND}` with matching dimensionality `ND = fluid.grid.ndim`, supports both dense and adaptive `sparse = true` velocity patches, and couples at every Ohm/Faraday/Vlasov stage:

- **`pre_ohm_fn`**: Populates macroscopic ion density, bulk velocity, and electron pressure on non-active (`!Bit.is_kinetic_active`) GLL nodes from time-interpolated MHD.
- **`post_ohm_fn`**: Pins exterior magnetic field $\mathbf{B}$ (subtracting any background `B0`) and electric field $\mathbf{E}$.
- **`pin_phase_fn`**: Refreshes transition-buffer velocity blocks (`!Bit.is_kinetic_active && Bit.is_kinetic_buffer`) with shifted Maxwellians via `LingXiaoBoltzX.set_cells_maxwellian!` when `buffer_width > 0`.
- **Feedback**: `LingXiaoBoltzX.compute_pressure_moments!` evaluates full pressure tensors across species and [`sync_kinetic_to_fluid!`](@ref) averages GLL nodes back into active true-leaf FV cells.

```julia
using AMReX, LingXiaoBase, LingXiaoFluid, LingXiaoBoltzX, LingXiaoCoupling, StaticArrays

AMReX.amrex_init(false)
try
    gcfg = GridConfig(;
        n_cells = (8, 8, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_grid_size = 4,
        blocking_factor = 4,
        n_ghost = 2,
    )
    fgrid = FluidGrid(gcfg)
    fluid = FluidSolver(fgrid, MhdPhysics(MhdEq; gamma = 5.0 / 3.0))
    init_state!(
        fluid,
        (x, y, z) -> SVector(1.0, 0.02 * sin(2π * x), 0.02 * cos(2π * x), 0.0, 0.0, 0.02 * sin(2π * x), 1.0, 0.5);
        is_primitive = true,
    )

    sim = CoupledMhdBoltzXSimulation(
        fluid;
        Nv = (4, 4, 4),
        v_bounds = (-4.0, 4.0),
        P = 2,
        Pv = 3,
        Bx0 = 0.0,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125,
        feedback_alpha = 0.5,
        n_subcycles = 2,
        sparse = true,
    )

    step!(sim, 0.001)
finally
    GC.gc()
    AMReX.amrex_initialized() && AMReX.amrex_finalize()
end
```

---

## 2. MHD / Multi-Fluid ↔ `LingXiaoHermite.jl` (AW-Hermite DG)

::: tip Runnable Demonstration
See [Demo 5: MHD (`MhdEq`) ↔ `LingXiaoHermite.jl` AW-Hermite DG](examples/05_mhd_hermite_vlasov.md) for a level-embedded (`coupling_level = 1`) 2-level AMR drifting-plasma simulation ($T_{\text{end}} = 0.20$) with generated `uncovered_faces` mesh figures, end-state density cuts, and Hermite modal spectra.
:::

Load `using LingXiaoHermite` before constructing [`CoupledMhdHermiteSimulation`](@ref). Unlike BoltzX (which spans the AMR hierarchy at every level), the AW-Hermite solver embeds on a chosen AMR level **`coupling_level`** (defaulting to `n_levels(fluid.grid) - 1`, i.e. the finest fluid level covering the kinetic subdomain):

- **Shared `coupling_level` Grid**: `HermiteGrid{ND}(fluid.grid.amr; P, coupling_level)` reads geometry, `BoxArray`, and `DistributionMapping` directly from `coupling_level` of the shared `AmrCore`.
- **Automatic Global `(u, alpha)` Basis Selection**: When `species = nothing`, `CoupledMhdHermiteSimulation` builds a two-species (`:e`, `:i`) representation using the specified `mass_ratio` and chooses globally constant thermal scales `alpha_s = 1.25 * sqrt(2) * vT_max` across the coupling level via MPI max-reduction.
- **Exact Drift & Moment Mapping**:
  - MHD $\mathbf{u}$ and $\nabla \times \mathbf{B}_M$ split exact center-of-mass species drifts so total mass density, momentum density $\rho \mathbf{u}$, and Maxwell–Ampère current $\nabla \times \mathbf{B}_H = (\omega_{pe}/\omega_{ce}) \mathbf{J}_H$ match at initialization and across boundary traces.
  - Feedback calls `LingXiaoHermite.extract_hermite_moments!` directly on Hermite modes $C_{000}, C_{100}, \dots, C_{200}, \dots, C_{110}$ — no velocity-space quadrature required.
- **Coarse–Fine Boundary Callbacks**:
  - `ext_em_bc_cb`: Populates 1-cell ghost faces of $(E_x, E_y, E_z, B_x, B_y, B_z)$ from fluid before `AMReX.fill_boundary!`, so interior sibling ghosts get DG neighbors while uncovered coarse–fine interfaces keep MHD values.
  - `ext_trace_bc_cb`: Populates exterior Hermite upwind face traces on `state.uncovered_faces` (computed automatically on `SpeciesState` construction for both serial and MPI runs).
  - `rhs_post_cb`: Zeroes RHS updates on `!Bit.is_kinetic_active` cells.

```julia
using AMReX, LingXiaoBase, LingXiaoFluid, LingXiaoHermite, LingXiaoCoupling, StaticArrays

AMReX.amrex_init(false)
try
    ref_box = AbstractGeoShape[BoxShape((0.375, 0.375, -1.0), (0.625, 0.625, 2.0))]
    gcfg = GridConfig(;
        n_cells = (16, 16, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_level = 1,
        ref_ratio = 2,
        max_grid_size = 8,
        blocking_factor = 4,
        n_ghost = 2,
    )
    fgrid = FluidGrid(gcfg; refine_shapes = ref_box)
    acfg = AmrConfig(; regrid_interval = 1, refine_shapes = ref_box, grad_threshold = 0.15)
    fluid = FluidSolver(fgrid, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); amr_cfg = acfg)
    init_state!(
        fluid,
        (x, y, z) -> SVector(1.0 + 0.05 * cos(2π * x), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5);
        is_primitive = true,
    )

    # Embeds on level 1; uncovered coarse-fine faces couple directly to level-1 MHD state
    sim = CoupledMhdHermiteSimulation(
        fluid;
        Nv = (3, 3, 3),
        P = 2,
        mass_ratio = 25.0,
        wpe_wce = 2.0,
        coupling_level = 1,
        pic_shapes = ref_box,
        feedback_alpha = 0.5,
    )

    # Note: explicit EM/Vlasov CFL scales by inv(unit_bridge.s_t); use small dt or subcycle_mode = :auto
    step!(sim, 0.0001)
    regrid_coupled!(sim, simulation_time(sim))
    step!(sim, 0.0001)
finally
    GC.gc()
    AMReX.amrex_initialized() && AMReX.amrex_finalize()
end
```
