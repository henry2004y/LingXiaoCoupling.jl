```@raw html
---
layout: home

hero:
  name: "LingXiaoCoupling.jl"
  text: "Shared-AMReX Multi-Solver Plasma Coupling"
  tagline: "Uniting finite-volume MHD and multi-fluid models with Hybrid-PIC, Full-PIC, Hybrid-Vlasov DG, and AW-Hermite DG kinetic solvers on a single AMReX.AmrCore hierarchy."
  actions:
    - theme: brand
      text: Coupling Concepts
      link: /concepts
    - theme: brand
      text: Setup & Configuration
      link: /setup
    - theme: alt
      text: Solver Guides
      link: /usage_pic
    - theme: brand
      text: Coupling Demos
      link: /examples/01_mhd_hybrid_pic
    - theme: alt
      text: API Reference
      link: /api

features:
  - title: Single Shared AMReX.AmrCore
    details: Primary fluid and embedded kinetic solvers point to the exact same AMReX AmrCore, BoxArrays, DistributionMappings, and level Geometries — eliminating external coupler copies and C++ glue.
  - title: Unified Six-Hook Coupling Lifecycle
    details: One generic step! driver orchestrates time-interpolated fluid snapshots, subcycled kinetic boundary updates, smooth C¹ SDF state relaxation (α · w_sdf), and kinetic-preserving AMR regridding.
  - title: Particle & Eulerian Vlasov Support
    details: Couples LingXiaoFluid (MhdEq, MhdPeEq, MhdAnisoPEq, MultiIonEq, Five/Six/TenMomentEq) to LingXiaoPIC (Hybrid, Implicit, Explicit) and weakdep extensions for LingXiaoBoltzX and LingXiaoHermite.
  - title: Exact Units & FV↔DG Transfers
    details: Zero-allocation isbits UnitBridge conversions across physical and normalized normalizations alongside cell-average-preserving finite-volume to nodal GLL DG reconstruction and quadrature operators.
---
```

# Overview

**LingXiaoCoupling.jl** provides a systematic, composable multi-model coupling layer across the **LingXiaoPlasma** ecosystem. Because `LingXiaoFluid`, `LingXiaoPIC`, `LingXiaoBoltzX`, and `LingXiaoHermite` all wrap `AMReX.jl`, coupled simulations share a single underlying `AMReX.JlAmrCoreAllocated` hierarchy (`fluid.grid.amr === secondary.grid.amr`), coordinate active and buffer domain masks via `LingXiaoBase.Bit` cell flags, and execute together across serial and MPI ranks.

## Supported Model Combinations

| Primary Solver (`LingXiaoFluid`) | Secondary Solver | Coupling Constructor | Module Location | Demonstration |
| :--- | :--- | :--- | :--- | :--- |
| `MhdEq`, `MhdPeEq`, `MhdAnisoPEq`, `MultiIonEq` | `LingXiaoPIC.HybridSimulation` | [`CoupledMhdPicSimulation`](@ref) | Core package | [Demo 1](examples/01_mhd_hybrid_pic.md) |
| `MhdEq`–`MultiIonEq`, `FiveMomentEq`, `SixMomentEq`, `TenMomentEq` | `LingXiaoPIC.ImplicitPICSimulation` | [`CoupledMhdImplicitPicSimulation`](@ref) | Core package | [Demo 2](examples/02_multifluid_implicit_pic.md) |
| `MhdEq`–`MultiIonEq`, `FiveMomentEq`, `SixMomentEq`, `TenMomentEq` | `LingXiaoPIC.ExplicitPICSimulation` | [`CoupledMhdExplicitPicSimulation`](@ref) | Core package | [Demo 3](examples/03_mhd_explicit_pic.md) |
| `MhdEq`–`MultiIonEq` | `LingXiaoBoltzX.Simulation` | [`CoupledMhdBoltzXSimulation`](@ref) | `LingXiaoCouplingBoltzXExt` | [Demo 4](examples/04_mhd_boltzx_vlasov.md) |
| `MhdEq`–`MultiIonEq` | `LingXiaoHermite.HermiteSimulation` | [`CoupledMhdHermiteSimulation`](@ref) | `LingXiaoCouplingHermiteExt` | [Demo 5](examples/05_mhd_hermite_vlasov.md) |

## Minimal Quick Start

```julia
using AMReX
using LingXiaoBase
using LingXiaoFluid
using LingXiaoPIC
using LingXiaoCoupling

AMReX.amrex_init(false)
try
    gcfg = GridConfig(;
        n_cells = (16, 16, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_grid_size = 8,
        blocking_factor = 4,
        n_ghost = 2,
    )
    fgrid = FluidGrid(gcfg)
    fluid = FluidSolver(fgrid, MhdPhysics(MhdEq; gamma = 5.0 / 3.0))
    init_state!(fluid, (x, y, z) -> (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2); is_primitive = true)

    sp = [SpeciesConfig(; name = "proton", charge = 1.0, mass = 1.0, ppc = (4, 4, 1))]
    sim = CoupledMhdPicSimulation(
        fluid, sp;
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125,
        config = CouplingConfig(; feedback_alpha = 0.5, blend_width = 0.0625),
    )

    @assert sim.primary.grid.amr === sim.secondary.grid.amr
    step!(sim, 0.002)
finally
    GC.gc()
    AMReX.amrex_initialized() && AMReX.amrex_finalize()
end
```
