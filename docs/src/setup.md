```@meta
CurrentModule = LingXiaoCoupling
```

# Setup, Configuration & Units

## Installation & Optional Extensions

`LingXiaoCoupling.jl` depends directly on `AMReX.jl`, `LingXiaoBase.jl`, `LingXiaoFluid.jl`, and `LingXiaoPIC.jl`. Support for the two Vlasov DG solvers is provided via standard Julia package extensions (`[weakdeps]`):

| Extension | Trigger Package | Exported Constructor |
| :--- | :--- | :--- |
| `LingXiaoCouplingBoltzXExt` | `using LingXiaoBoltzX` | [`CoupledMhdBoltzXSimulation`](@ref) |
| `LingXiaoCouplingHermiteExt` | `using LingXiaoHermite` | [`CoupledMhdHermiteSimulation`](@ref) |

Calling either constructor without first loading its trigger package throws a clear `MethodError` until `using LingXiaoBoltzX` or `using LingXiaoHermite` activates the extension.

## Defining `CouplingRegion` Geometry

[`CouplingRegion`](@ref) accepts a single `AbstractGeoShape`, a tuple, or a vector of shapes (converted to a concrete tuple internally for allocation-free kernels):

```julia
# Single box kinetic core with 0.125 buffer shell and 0.0625 C¹ SDF blend ramp
region = CouplingRegion(
    BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0));
    buffer_width = 0.125,
    blend_width = 0.0625,
)

# Heterogeneous union of multiple regions
multi_region = CouplingRegion(
    (BoxShape((0.1, 0.2, -1.0), (0.4, 0.8, 2.0)), SphereShape((0.7, 0.5, 0.5), 0.15));
    buffer_width = 0.1,
)
```

For convenience, coupled constructors also accept keyword arguments `pic_shapes = ...`, `buffer_width = ...`, and `blend_width = ...` directly when a prebuilt `region` is not passed.

## `CouplingConfig` Reference

[`CouplingConfig`](@ref) validates and controls all temporal, relaxation, buffer, and AMR-level policies:

| Field | Default | Meaning & Valid Range |
| :--- | :--- | :--- |
| `feedback_alpha` | `1.0` | Maximum relaxation weight $\alpha \in [0, 1]$ (`0.0` = one-way coupling). |
| `blend_width` | `0.0` | Cosine SDF ramp width inside active boundary ($\ge 0$). |
| `subcycle_mode` | `:fixed` | `:fixed` (exactly `n_subcycles` steps per fluid `dt`) or `:auto` (CFL-limited via `compute_kinetic_dt`, floored at `n_subcycles` steps). |
| `n_subcycles` | `1` | Minimum kinetic substeps per primary fluid step ($\ge 1$). |
| `time_interp_mhd` | `true` | Linearly interpolate boundary/buffer MHD state between `t^n` and `t^{n+1}` during subcycling. |
| `buffer_refresh_interval` | `0` | Macro-step cadence for [`sync_fluid_to_kinetic_state!`](@ref) (`mode = :buffer`) after feedback (`0` = disabled). |
| `init_region_only` | `false` | When `true`, populate PIC particles only in `active \| buffer` cells on initialization. |
| `prune_exterior_particles` | `false` | When `true`, prune/refresh PIC particles outside `active \| buffer`. |
| `Te_Ti_ratio` | `1.0` | Electron-to-ion pressure split $T_e / T_i \ge 0$ when single-fluid `MhdEq` omits a separate electron pressure equation (`!use_pe(Eq)`). |
| `preserve_kinetic_on_regrid` | `true` | Keep overlapping kinetic fields/distributions/particles across `regrid_coupled!`. |
| `coupling_levels` | `:all` | `:all` (every AMR level in `min_coupling_level:finest_level`) or `:finest` (only `finest_level`). |
| `min_coupling_level` | `0` | Lowest 0-based AMR level coupled when `coupling_levels === :all`. |
| `sponge_rate` | `0.0` | Buffer relaxation weight $\in [0, 1]$ used by explicit EM damping / buffer pinning. |

## Unit Systems & Bridge Overrides

By default, every constructor calls [`build_unit_bridge`](@ref)`(fluid.units, secondary.units; primary_phys = fluid.phys, ...)` automatically:

- **Physical units**: Both `fluid` and the secondary solver must share the same reference length scale `L0` (`isapprox(u_p.L0, u_s.L0; rtol = 1e-6)`), except `HybridUnits` where SI factors divide directly.
- **Dimensionless (`NormalizedUnits`)**: Automatic exact scaling factors are derived from `fluid.phys` (`c_light` for 5/6/10-moment systems, `sqrt(4π)` for PIC CGS-Gaussian, identity for BoltzX, and `wpe_wce` / `mass_ratio` for Hermite).
- **Custom scaling**: Pass `unit_bridge = UnitBridge(; s_t = ..., ...)` to any coupled constructor to override automatic factors.

Inspect the bridge and solver accessors at runtime:

```julia
ub = unit_bridge(sim)
cfg = coupling_config(sim)
reg = coupling_region(sim)
f_solver = primary_solver(sim)
k_solver = secondary_solver(sim)
amr = shared_amr(sim)
```
