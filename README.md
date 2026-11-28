# LingXiaoCoupling.jl

Native Julia shared-grid (`AMReX.AmrCore`) multi-solver coupling layer uniting `LingXiaoFluid.jl` (multi-level fluid/MHD finite-volume solver) and `LingXiaoPIC.jl` (Hybrid-PIC kinetic solver) across serial and MPI runs with zero C++ glue, designed for future coupling between arbitrary `AbstractAMReXGrid` plasma solvers.

## Features

- **Generic Shared-Grid Coupling Utilities**:
  - `AbstractSharedGridCoupling` (`<: LingXiaoBase.AbstractCoupledSimulation`), `primary_solver`, `secondary_solver`, `shared_amr`, and `verify_shared_grid` formalize multi-solver drivers on a single `AMReX.AmrCore`.
  - `CouplingRegion` normalizes heterogeneous `AbstractGeoShape` sets into concrete tuples for zero-allocation static dispatch.
  - `mark_coupling_region!` delegates to `LingXiaoBase.mark_region_bits!` and `LingXiaoBase.sync_region_bits!` to synchronize active/buffer status bits across coupled grids in a single geometry pass.
  - `couple!` and `regrid_coupled!` provide a unified interface for field synchronization and coordinated dynamic AMR regridding.
- **Shared `AMReX.AmrCore` MHD–AEPIC Driver**: `CoupledMhdPicSimulation` constructs a `PICGrid` directly on `fluid.grid.amr`, sharing block layouts, geometries, and `LingXiaoBase.Bit` status flags.
- **Region & Buffer Tagging**: `mark_pic_region!` synchronizes `Bit.iPicActive_` and `Bit.iPicBuffer_` flags (for `BoxShape`, `SphereShape`, and general `AbstractGeoShape`s) across both fluid and PIC grids.
- **One-Way & Two-Way Coupling**: `sync_fluid_to_pic!` updates kinetic region boundaries and $E = -u \times B + \dots$, while `sync_pic_to_fluid!` deposits kinetic ion moments and relaxes active MHD cells directly with `feedback_alpha`.
- **Dynamic AMR**: `regrid_coupled!` coordinates `LingXiaoFluid.regrid!`, `PICGrid` mask rebuilding, `LingXiaoPIC.reallocate_fields!`, `AMReX.redistribute!` on all particle species, and state synchronization.
