```@meta
CurrentModule = LingXiaoCoupling
```

# Overview & Shared `AmrCore` Concepts

`LingXiaoCoupling.jl` implements **two-way embedded plasma coupling** in pure Julia on top of a **single shared `AMReX.AmrCore` mesh hierarchy**. Instead of launching two separate adaptive meshes and copying data over external coupler pipes, both the background fluid solver and the embedded kinetic solver allocate their AMReX containers (`MultiFab`s, `iMultiFab`s, `ParticleContainer`s, or patch arrays) against the same `AMReX.JlAmrCoreAllocated` instance.

## Single `AMReX.AmrCore` Ownership

In a coupled run, `LingXiaoFluid.FluidSolver` owns the primary `AMReX.AmrCore` hierarchy (`fluid.grid.amr`), while the secondary solver wraps the identical handle:

- `verify_shared_grid(g1, g2)` asserts `amr_core(g1) === amr_core(g2)`.
- Both solvers therefore share identical `BoxArray`s, MPI `DistributionMapping`s, `Geometry` metadata, and physical domain extents on every overlapping AMR level.
- Zero inter-rank repartitioning is required during field boundary projection or fluid feedback on matching levels: rank-local `AMReX.each_fab` iterators visit matching FABs in lockstep.

::: tip Note on Dimensionality
`LingXiaoFluid.FluidGrid` uses AMReX's 3D build with fake-1D (`(nx, 1, 1)`) and fake-2D (`(nx, ny, 1)`) cell layouts (storing effective dimensionality in `fluid.grid.ndim`), whereas `LingXiaoBoltzX` and `LingXiaoHermite` parameterize their GLL DG types explicitly by `ND ∈ {1, 2, 3}`. Coupling constructors read `fluid.grid.ndim` automatically and apply `k = 0` clamping when accessing `ND <= 2` fluid `Array4View`s.
:::

## Region Decomposition & Bitmask Roles

[`CouplingRegion`](@ref) partitions the domain geometrically from a tuple of `LingXiaoBase.AbstractGeoShape` objects (`BoxShape`, `SphereShape`, or custom shapes implementing `signed_distance`) plus two shell widths:

1. **Active kinetic region** ($\phi(\mathbf{x}) \le 0$):
   Marked with `Bit.iKineticActive_` across `fluid.grid.cell_status`. Kinetic solvers advance fields/particles/distributions freely here and overwrite or relax the overlapping fluid cells.
2. **Transition buffer shell** ($0 < \phi(\mathbf{x}) \le \text{buffer\_width}$):
   Marked with `Bit.iKineticBuffer_`. Cells inside the buffer shell remain populated (particles, Vlasov blocks, or Hermite modes) and act as kinetic Dirichlet/ghost reservoirs pinned to the time-interpolated fluid state.
3. **Pure fluid exterior** ($\phi(\mathbf{x}) > \text{buffer\_width}$):
   Unmarked for kinetic activity. Time advance is skipped (`rhs = 0` or Dirichlet-lifted/pinned to $\mathbf{E} = -\mathbf{u} \times \mathbf{B}$ and $\mathbf{B}$ from fluid), and buffer-pruning can remove stray particles leaving the domain.

When `blend_width > 0`, [`compute_sdf_weights!`](@ref) evaluates a $C^1$ cosine ramp inside the active boundary:

$$w_{\text{sdf}}(\phi) = \begin{cases} 1, & \phi \le -\text{blend\_width}, \\ \tfrac{1}{2}\!\left(1 - \cos\!\left(\pi \frac{-\phi}{\text{blend\_width}}\right)\right), & -\text{blend\_width} < \phi \le 0, \\ 0, & \phi > 0. \end{cases}$$

Feedback relaxation multiplies `feedback_alpha` by $w_{\text{sdf}}$ on each `Bit.is_true_leaf && Bit.is_kinetic_active` cell (`u_new = (1 - α_eff) * u_fluid + α_eff * u_kinetic`), ensuring smooth MHD-to-kinetic transitions without hard jumps.

## Unified Six-Hook Coupling Lifecycle

Every solver pair implements [`CoupledSimulation`](@ref) and six generic hooks driven by [`step!`](@ref):

```
  1. snapshot_fluid_state!(sim.snapshot, fluid)       # Save U^n + ghosts
  2. advance!(fluid, dt)                              # Primary FV step to U^{n+1}
  3. Subcycle loop over m = 1:n_sub (Δt_m, t_frac = ∑Δt_k / dt):
       ├─ compute_kinetic_dt(sim)                     # If subcycle_mode == :auto
       └─ advance_kinetic_substep!(sim, dt_m, t_frac) # Uses interp_state(U^n, U^{n+1}, t_frac)
  4. sync_kinetic_to_fluid!(sim; alpha)               # α·w_sdf relaxation + average_down!
  5. Optional buffer refresh every buffer_refresh_interval macro steps
```

| Hook | Responsibility |
| :--- | :--- |
| [`sync_fluid_to_kinetic_fields!`](@ref) | Project fluid $\mathbf{B}$ (incl. `eval_b0`) and $\mathbf{E} = -\mathbf{u} \times \mathbf{B}$ onto kinetic EM containers (`overwrite_all = true` at init, exterior/buffer only otherwise). |
| [`sync_fluid_to_kinetic_state!`](@ref) | Seed or refresh kinetic particles / Vlasov blocks / Hermite modes in `:init`, `:buffer`, or `:newly_active` cells. |
| [`compute_kinetic_dt`](@ref) | Return maximum stable kinetic substep in primary (fluid) time units (`dt_sec * unit_bridge.inv_t`). |
| [`advance_kinetic_substep!`](@ref) | Advance the kinetic solver by `dt_kin`, keeping exterior/buffer boundaries pinned to fluid state interpolated at `t_frac`. |
| [`sync_kinetic_to_fluid!`](@ref) | Deposit/extract kinetic moments ($\rho, \mathbf{M}, P$, $P_e$, $P_\parallel$) + $\mathbf{B}$, relax into active true-leaf fluid cells, and run `average_down!` + `fill_ghost_cells!`. |
| [`regrid_secondary!`](@ref) | Rebuild secondary MultiFabs/particles/patches after primary AMReX regridding, preserving active kinetic data on overlaps when enabled. |

[`couple!`](@ref) also exposes single-stage synchronization (`:to_kinetic_fields`, `:to_kinetic_state`, `:to_fluid`, `:both`) for custom outer loops.

## Unit Bridging & Normalization (`UnitBridge`)

`LingXiaoCoupling` converts every quantity across solver conventions with [`UnitBridge`](@ref) — an `isbits` scalar multiplier container mapping `value_secondary = s_X * value_primary` and back (`inv_X = 1 / s_X`):

| Normalization Pair | Key Factors (`primary` → `secondary`) |
| :--- | :--- |
| `MhdUnits` → `PhysicalUnits` (PIC) | Exact SI ratio `u_p.X0 / u_s.X0` (requires matching `L0`). |
| `MhdUnits` → `HybridUnits` (BoltzX) | Exact SI ratio `u_p.X0 / u_s.X0` (`Omega_ci`, `vA`, etc.). |
| `MhdUnits` → `HermiteUnits` (Hermite) | Exact SI ratio `u_p.X0 / u_s.X0` (requires `L0 ≈ d_e`). |
| `NormalizedUnits` → `NormalizedUnits` (`:pic`, single-fluid) | `s_B = s_E = √(4π)`, `s_J = 1/√(4π)`, `s_t = s_rho = s_v = s_P = 1`. |
| `NormalizedUnits` → `NormalizedUnits` (`:pic`, 5/6/10-moment, `c_light = c_F`) | `s_t = c_F`, `s_v = 1/c_F`, `s_P = 1/c_F^2`, `s_B = √(4π)/c_F`, `s_E = √(4π)/c_F^2`. |
| `NormalizedUnits` → `NormalizedUnits` (`:boltzx`) | Identity (`1.0`). |
| `NormalizedUnits` → `NormalizedUnits` (`:hermite`, `Ω = wpe_wce`, `μ = mi/me`) | `s_t = Ω√μ`, `s_rho = μ + 1` (or `μ`), `s_v = 1/(Ω√μ)`, `s_P = 1/Ω^2`, `s_B = 1`, `s_E = 1/(Ω√μ)`, `s_J = 1/Ω`. |

## Finite-Volume ↔ Nodal GLL DG Transfer Operators

Coupling FV fluid solvers with high-order nodal Gauss–Lobatto–Legendre (GLL) DG solvers (`LingXiaoBoltzX`, `LingXiaoHermite`) uses two local operators in [fv_dg_ops.jl](file:///home/hyzhou/simulation/LingXiaoPlasma/LingXiaoCoupling.jl/src/fv_dg_ops.jl):

- [`fv_to_dg_gll!`](@ref): Evaluates piecewise-constant (`order = 1`) or TVD minmod-limited linear reconstruction (`order >= 2`) from neighboring FV cells at reference coordinates $\tfrac{1}{2}\xi_{\text{GLL}} \in [-0.5, 0.5]$, guaranteeing exact cell-average preservation under GLL quadrature.
- [`dg_gll_to_fv`](@ref): Integrates $P^{\text{ND}}$ GLL node values back to cell-averaged FV quantities via exact reference quadrature $u_{\text{FV}} = 2^{-\text{ND}} \sum_{\mathbf{a}} \left(\prod_{d=1}^{\text{ND}} w_{a_d}\right) u_{\mathbf{a}}$.
