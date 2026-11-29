```@meta
CurrentModule = LingXiaoCoupling
```

# API Reference

## Module & Core Types

```@docs
LingXiaoCoupling
AbstractSharedGridCoupling
CouplingRegion
CouplingConfig
UnitBridge
CoupledSimulation
primary_solver
secondary_solver
coupling_region
unit_bridge
coupling_config
shared_amr
verify_shared_grid
active_coupling_levels
```

## Unit Bridging

```@docs
identity_unit_bridge
build_unit_bridge
```

## Generic Coupling Lifecycle & Hooks

```@docs
mark_coupling_region!
compute_sdf_weights!
couple!
regrid_coupled!
sync_fluid_to_kinetic_fields!
sync_fluid_to_kinetic_state!
compute_kinetic_dt
advance_kinetic_substep!
sync_kinetic_to_fluid!
regrid_secondary!
```

## Finite-Volume ↔ Nodal GLL DG Transfer

```@docs
fv_to_dg_gll!
dg_gll_to_fv
```

## Coupled Solver Constructors & Adapters

```@docs
CoupledMhdPicSimulation
MhdFullPicAdapterState
CoupledMhdImplicitPicSimulation
CoupledMhdExplicitPicSimulation
CoupledMhdBoltzXSimulation
CoupledMhdHermiteSimulation
```

## PIC-Specific Helpers & Time Stepping

```@docs
mark_pic_region!
extract_pic_coupling_state!
inject_pic_feedback!
sync_fluid_to_pic!
sync_pic_to_fluid!
step!
```
