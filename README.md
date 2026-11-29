# LingXiaoCoupling.jl

Native Julia shared-grid (`AMReX.AmrCore`) multi-solver coupling layer uniting `LingXiaoFluid.jl` (multi-level FV MHD and multi-fluid solvers) with kinetic plasma solvers across serial and MPI runs with zero C++ glue.

## Features

- **Generic Shared-Grid Coupling Utilities**:
  - `AbstractSharedGridCoupling` (`<: LingXiaoBase.AbstractCoupledSimulation`), `CoupledSimulation`, `CouplingRegion`, `CouplingConfig`, `UnitBridge` (`build_unit_bridge`), `primary_solver`, `secondary_solver`, `shared_amr`, and `verify_shared_grid` formalize multi-solver drivers on a single `AMReX.AmrCore`.
  - `mark_coupling_region!` delegates to `LingXiaoBase.mark_region_bits!` and `LingXiaoBase.sync_region_bits!` using `Bit.iKineticActive_` / `Bit.iKineticBuffer_`.
  - Unified coupling lifecycle via `sync_fluid_to_kinetic_fields!`, `sync_fluid_to_kinetic_state!`, `compute_kinetic_dt`, `advance_kinetic_substep!`, `sync_kinetic_to_fluid!`, `regrid_secondary!`, and `regrid_coupled!`.
  - Conservative FV ↔ nodal GLL DG transfer operators (`fv_to_dg_gll!`, `dg_gll_to_fv`).
- **MHD / Multi-Fluid ↔ PIC (`LingXiaoPIC.jl`)**:
  - `CoupledMhdPicSimulation` (Hybrid-PIC, including multi-equation MHD and multi-level AMR).
  - `CoupledMhdImplicitPicSimulation` and `CoupledMhdExplicitPicSimulation` (Full-PIC across single-fluid MHD, `MultiIonEq`, `FiveMomentEq`, `SixMomentEq`, and `TenMomentEq`).
- **MHD / Multi-Fluid ↔ Hybrid-Vlasov DG (`LingXiaoBoltzX.jl` weakdep)**:
  - `CoupledMhdBoltzXSimulation` via `LingXiaoCouplingBoltzXExt` (dense, `sparse = true`, and multi-level AMR).
- **MHD / Multi-Fluid ↔ AW-Hermite DG Vlasov-Maxwell (`LingXiaoHermite.jl` weakdep)**:
  - `CoupledMhdHermiteSimulation` via `LingXiaoCouplingHermiteExt` (shared `AmrCore` `coupling_level`, coarse-fine boundary trace coupling, and MPI-safe AMR overlap preservation).
