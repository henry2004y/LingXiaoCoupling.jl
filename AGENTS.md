See [README.md](./README.md) for the overview of `LingXiaoCoupling.jl` (shared-`AMReX.AmrCore` multi-solver coupling layer uniting `LingXiaoFluid` with `LingXiaoPIC`, `LingXiaoBoltzX`, and `LingXiaoHermite`).

# Code, invariants, and commits
- Format Julia code with [Runic.jl](https://github.com/fredrikekre/Runic.jl) (92-char limit; checked by [`.github/workflows/CI.yml`](./.github/workflows/CI.yml)).
- Avoid `Any` in function signatures, use an explicit `;` before keyword arguments in calls, and use explicit imports (`using Pkg: sym`) in `src/` (`ExplicitImports.jl` is enforced in [test/runtests.jl](./test/runtests.jl)).
- Maintain single shared `AMReX.AmrCore` ownership (`fluid.grid.amr === pic.grid.amr`) with zero C++ glue; normalize heterogeneous `AbstractGeoShape` collections into concrete tuples (`CouplingRegion`) and delegate region/status-bit updates to `LingXiaoBase.mark_region_bits!` / `sync_region_bits!`.
- Preserve `@inferred` type stability, `0 B` steady-state allocations on `mark_pic_region!`, `extract_pic_coupling_state!`, `inject_pic_feedback!`, and `sync_pic_to_fluid!`, and exact particle count conservation across `regrid_coupled!` ([test/runtests.jl](./test/runtests.jl)).
- Wrap AMReX runs cleanly with `AMReX.amrex_init`, `GC.gc()`, and `AMReX.amrex_finalize()`, keep `@compile_workload` in [src/LingXiaoCoupling.jl](./src/LingXiaoCoupling.jl) in sync, and document every exported symbol (`verify_api_coverage` is enforced in [test/runtests.jl](./test/runtests.jl)).
- Commit titles follow `<type>(scope): brief summary` (e.g., `feat:`, `fix:`, `perf:`, `refactor(coupling):`, `docs:`); link external issues/PRs as `owner/repo#123`.
- Respect manual user edits to code you wrote; explain concerns and ask before reintroducing modified or deleted code.

# Dependencies and environments
- Never edit `Manifest.toml` manually. Manage dependencies with `Pkg.add` and `Pkg.rm`; edit [Project.toml](./Project.toml) directly only for `[compat]` (keep `run_hygiene_checks` passing; minimum supported Julia version is `1.11`).
- Keep test-only packages (`LingXiaoTest`, `Random`, `StaticArrays`, `Test`) in `[extras]`/`[targets]`.

# Testing
- Full single-rank test suite (Aqua/ExplicitImports hygiene, API docstring coverage, shared `AmrCore` bit marking, 1-way/2-way stepping, multi-level AMR `regrid_coupled!`, and `@inferred`/`0 B` allocation checks): `julia --project=. -e 'using Pkg; Pkg.test()'`
- 1- and 2-rank MPI test suite ([test/test_mpi.jl](./test/test_mpi.jl), matching [`.github/workflows/mpi.yml`](./.github/workflows/mpi.yml)):
  `julia --project=. -e 'using AMReX; run(`$(AMReX.AMReX_jll.MPICH_jll.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=. test/test_mpi.jl`)'`
