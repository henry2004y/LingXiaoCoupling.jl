# LingXiaoCoupling.jl

Native Julia shared-grid (`AMReX.AmrCore`) MHD-AEPIC coupling layer uniting `LingXiaoFluid.jl` (multi-level fluid/MHD finite-volume solver) and `LingXiaoPIC.jl` (Hybrid-PIC kinetic solver) across serial and MPI runs with zero C++ glue.

## Features

- **Shared `AMReX.AmrCore` Hierarchy**: `CoupledMhdPicSimulation` constructs a `PICGrid` directly on `fluid.grid.amr`, sharing block layouts, geometries, and `LingXiaoBase.Bit` status flags.
- **Region & Buffer Tagging**: `mark_pic_region!` synchronizes `Bit.iPicActive_` and `Bit.iPicBuffer_` flags (for `BoxShape`, `SphereShape`, and general `AbstractGeoShape`s) across both fluid and PIC grids.
- **One-Way & Two-Way Coupling**: `sync_fluid_to_pic!` updates kinetic region boundaries and `E = -u \times B + \dots`, while `sync_pic_to_fluid!` relaxes active MHD cells toward deposited kinetic ion moments and electromagnetic fields (`feedback_alpha`).
- **Dynamic AMR**: `regrid_coupled!` coordinates `LingXiaoFluid.regrid!`, `PICGrid` mask rebuilding, `HybridSimulation` MultiFab reallocation, `AMReX.redistribute!` on all particle species, and state synchronization.
