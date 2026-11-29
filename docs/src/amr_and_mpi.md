```@meta
CurrentModule = LingXiaoCoupling
```

# Dynamic AMR, MPI & Extending

## Coordinated Dynamic AMR (`regrid_coupled!`)

Because both solvers share a single `AMReX.AmrCore`, adaptive mesh refinement must be coordinated so neither solver holds stale `BoxArray`s or loses active kinetic data across regrids. Always call [`regrid_coupled!`](@ref)`(sim, time)` instead of calling `LingXiaoFluid.regrid!` directly:

1. **Snapshot kinetic state (if `preserve_kinetic_on_regrid = true`)**:
   - *PIC (`Hybrid`, `Implicit`, `Explicit`)*: Particle positions and velocities are tracked inside `AMReX.ParticleContainer`s bound to the shared `AmrCore`. Nodal EM fields are backed up on the kinetic grid if needed, and active/buffer masks are prepared.
   - *BoltzX*: Fine levels are averaged down (`average_down_dg_fields!`, `average_down_dg_vlasov!`) and snapshots of old MultiFabs and sparse/dense `PhaseSpaceLevel` patches are retained.
   - *Hermite*: Old `Ex..Bz` MultiFabs, species coefficient arrays `C`, `BoxArray`, and `DistributionMapping` at `coupling_level` are retained.
2. **Primary Regrid & Snapshot Invalidation**:
   - Calls `LingXiaoFluid.regrid!(sim.primary, time)` and `invalidate_snapshot!(sim.snapshot)` so no stale pre-regrid MultiFab snapshot is interpolated.
3. **Secondary Regrid ([`regrid_secondary!`](@ref))**:
   - Updates secondary grid caches, calls `LingXiaoBase.reallocate_fields!(sim.secondary)`, re-marks `Bit.iKineticActive_` / `Bit.iKineticBuffer_`, rebuilds `sim.sdf_weights`, and restores kinetic data onto the new mesh:
     - *PIC*: Calls `AMReX.redistribute!` on every particle species (conserving exact particle counts across MPI ranks).
     - *BoltzX*: Restores level 0 via `AMReX.parallel_copy!` / `copy_vlasov_overlap!`, prolongates new fine boxes from coarse (`prolongate_dg_fields!`, `prolongate_vlasov_from_coarse!`), and overlays old fine overlaps.
     - *Hermite*: Seeds fresh Maxwellians from fluid in new cells, then overlays overlapping old `Ex..Bz` and species `C` values MPI-safely via `AMReX.parallel_copy!` on matching `coupling_level`.

## MPI Execution

All four coupled backends support distributed MPI parallelism through AMReX (`MPICH_jll`). Ensure you launch with the AMReX-matched `MPICH_jll.mpiexec()` environment:

```bash
julia --project=. -e 'using AMReX; run(`$(AMReX.AMReX_jll.MPICH_jll.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=. test/test_mpi.jl`)'
```

Key MPI design guarantees in `LingXiaoCoupling`:

- All reductions (`max_u`, global `vT_max`, GMRES dot products) go through `AMReX.parallel_reduce_*`.
- Domain boundary & neighbor halo exchanges use `AMReX.fill_boundary!` (`MultiFab` ghosts and `SpeciesState.trace_mf`).
- Cross-decomposition copies during AMR regridding use `AMReX.parallel_copy!`.

## Extending `LingXiaoCoupling` to a New Solver

Any future `AMReX.AmrCore`-backed solver `NewSolver` can plug into the same generic `CoupledSimulation` and `step!` driver without modifying `LingXiaoCoupling.jl` core code:

1. Construct your secondary grid by wrapping `fluid.grid.amr` (`amr_core(grid) === fluid.grid.amr`).
2. Implement `LingXiaoBase.units(::NewSolver)` and `LingXiaoBase.reallocate_fields!(::NewSolver)`.
3. Implement `CoupledSimulation(fluid::FluidSolver, sec::NewSolver; kwargs...)` calling `verify_shared_grid`, `build_unit_bridge`, `mark_coupling_region!`, and `_ensure_sdf_weights!`.
4. Specialize the six hooks on `CoupledSimulation{<:FluidSolver, <:NewSolver}`:
   - `sync_fluid_to_kinetic_fields!`
   - `sync_fluid_to_kinetic_state!`
   - `compute_kinetic_dt`
   - `advance_kinetic_substep!`
   - `sync_kinetic_to_fluid!`
   - `regrid_secondary!` (and `regrid_coupled!` if pre-regrid kinetic snapshots are required)
