```@meta
CurrentModule = LingXiaoCoupling
```

# MHD / Multi-Fluid ↔ PIC Guide

`LingXiaoCoupling.jl` provides three tight shared-`AmrCore` coupling paths to `LingXiaoPIC.jl`:

1. **Hybrid-PIC** ([`CoupledMhdPicSimulation`](@ref)): Kinetic ion particles with massless fluid electrons coupled to `MhdEq`, `MhdPeEq`, `MhdAnisoPEq`, or `MultiIonEq`.
2. **Semi-Implicit Full-PIC** ([`CoupledMhdImplicitPicSimulation`](@ref)): Unconditionally stable $\theta$-scheme ECsim Full-PIC coupled to single-fluid MHD, `MultiIonEq`, `FiveMomentEq`, `SixMomentEq`, or `TenMomentEq`.
3. **Explicit Full-PIC** ([`CoupledMhdExplicitPicSimulation`](@ref)): Explicit leapfrog Maxwell + Boris Full-PIC coupled to the same fluid equations.

---

## 1. MHD / Multi-Fluid ↔ Hybrid-PIC

::: tip Runnable Demonstration
See [Demo 1: Multi-Equation MHD (`MhdPeEq`) ↔ Hybrid-PIC](examples/01_mhd_hybrid_pic.md) for a full runnable 2-level AMR drifting-plasma simulation ($T_{\text{end}} = 2.0$) with generated mesh, SDF weight, and end-state equilibrium profiles.
:::

[`CoupledMhdPicSimulation`](@ref) creates a `LingXiaoPIC.PICGrid` directly on `fluid.grid.amr`, synchronizes `cell_status` active/buffer bits (`Bit.iKineticActive_` / `Bit.iKineticBuffer_`), and runs zero-allocation FAB kernels for boundary extraction (`extract_pic_coupling_state!`) and kinetic ion feedback (`inject_pic_feedback!`).

```julia
using AMReX
using LingXiaoBase
using LingXiaoFluid
using LingXiaoPIC
using LingXiaoCoupling
using StaticArrays

AMReX.amrex_init(false)
try
    gcfg = GridConfig(;
        n_cells = (16, 16, 1),
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_level = 0,
        max_grid_size = 8,
        blocking_factor = 4,
        n_ghost = 2,
    )
    fgrid = FluidGrid(gcfg)
    bc_per = BCConfig(;
        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
    )
    # Works with MhdEq, MhdPeEq, MhdAnisoPEq, or MultiIonEq
    fluid = FluidSolver(
        fgrid, MhdPhysics(MhdPeEq; gamma = 5.0 / 3.0);
        solver_cfg = SolverConfig(; flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
        bc_cfg = bc_per,
    )
    init_state!(
        fluid,
        (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.2, 0.4 * sin(2π * x), 0.0, 0.5, 0.5);
        is_primitive = true,
    )

    species = [
        SpeciesConfig(;
            name = "proton", charge = 1.0, mass = 1.0, ppc = (4, 4, 1),
            density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
        ),
    ]

    sim = CoupledMhdPicSimulation(
        fluid, species;
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125,
        config = CouplingConfig(;
            feedback_alpha = 0.5,
            blend_width = 0.0625,
            n_subcycles = 2,
            init_region_only = true,
            buffer_refresh_interval = 1,
        ),
        pic_solver_cfg = HybridSolverConfig(; use_electron_pressure_eq = true, use_hall = true),
    )

    for _ in 1:5
        step!(sim, 0.001)
    end
finally
    GC.gc()
    AMReX.amrex_initialized() && AMReX.amrex_finalize()
end
```

### Multi-Equation Hybrid Feedback

- **Total- vs separate-electron pressure**: When `fluid` uses `MhdPeEq` (or `MultiIon2Eq{UsePe=true}`), [`sync_pic_to_fluid!`](@ref) preserves separate ion and electron pressure updates (`iP` and `iPe`); for single-fluid `MhdEq`, kinetic ion pressure is combined with the electron contribution determined by `Te_Ti_ratio`.
- **Pressure anisotropy**: With `MhdAnisoPEq`, the parallel pressure `iPpar` is computed by contracting the deposited kinetic ion pressure tensor `(Pxx, Pxy, Pxz, Pyy, Pyz, Pzz)` along the local total magnetic field unit vector.
- **Fake-2D safety**: Two-level AMR (`fill_patch_two_levels!` with `NodeBilinear`) can touch `k = -2` on `ND <= 2` FABs; the coupling path automatically runs `apply_fake2d_k_clamp!` so all levels remain NaN-free.

---

## 2. MHD / Multi-Fluid ↔ Full-PIC (Implicit & Explicit)

::: tip Runnable Demonstrations
- [Demo 2: 5-Moment Two-Fluid (`FiveMomentEq{2}`) ↔ Semi-Implicit Full-PIC](examples/02_multifluid_implicit_pic.md) simulates a drifting magnetized plasma ($T_{\text{end}} = 1.0$) on a staggered 2-level cell-vs-node GMRES/Dirichlet mesh and verifies `UnitBridge` field consistency.
- [Demo 3: MHD (`MhdEq`) ↔ Explicit Full-PIC](examples/03_mhd_explicit_pic.md) simulates a drifting plasma ($T_{\text{end}} = 2.0$) on a multi-FAB sponge buffer mesh and verifies exterior convective $E_y$ pinning.
:::

Full-PIC coupling (`CoupledMhdImplicitPicSimulation`, `CoupledMhdExplicitPicSimulation`) solves full electron + ion Maxwell–Vlasov particle dynamics inside the kinetic subdomain:

- **Implicit Full-PIC Mode 1 (ECsim)**: Uses `active_only` linear operators (`_MaxwellLinearOp` and `_DivELinearOp`) paired with Dirichlet boundary lifting on exterior nodes (`!Bit.is_kinetic_active`) and stage callbacks (`boundary_pin_cb`) so GMRES solves only the active kinetic degrees of freedom.
- **Explicit Full-PIC**: Pins exterior nodal `E` and `B` during each leapfrog update via `boundary_pin_cb` and supports `sponge_rate` boundary damping.
- **5-, 6-, and 10-Moment Fluid Support**: When coupled to `FiveMomentEq`, `SixMomentEq`, or `TenMomentEq`, `sync_fluid_to_kinetic_state!` maps each fluid component to its matched PIC species via `species_to_fluid`, initializes per-species drifting Maxwellians, and uses the fluid `c_light` consistently inside `build_unit_bridge`.

```julia
using AMReX, LingXiaoBase, LingXiaoFluid, LingXiaoPIC, LingXiaoCoupling, StaticArrays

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
    phys = FiveMomentPhysics(FiveMomentEq{2}; gamma = 5.0 / 3.0, q_over_m = (1.0, -25.0), c_light = 10.0)
    fluid = FluidSolver(fgrid, phys)
    init_state!(
        fluid,
        (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.05, 0.04, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        is_primitive = true,
    )

    # Convert q/m from fluid (mu0=1) to PIC CGS-Gaussian (4pi): (q/m)_P = (q/m)_F / sqrt(4pi)
    sp = [
        SpeciesConfig(; name = "ion", charge = 1.0 / sqrt(4π), mass = 1.0, ppc = (2, 2, 1), u_th = (0.01, 0.01, 0.01)),
        SpeciesConfig(; name = "electron", charge = -1.0 / sqrt(4π), mass = 0.04, ppc = (2, 2, 1), u_th = (0.05, 0.05, 0.05)),
    ]

    csim = CoupledMhdImplicitPicSimulation(
        fluid, sp;
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125,
        config = CouplingConfig(; feedback_alpha = 0.5, n_subcycles = 2, init_region_only = true),
        pic_solver_cfg = ImplicitSolverConfig(; tol = 1.0e-8, max_iter = 100, charge_conserving = false),
    )

    step!(csim, 0.01)
finally
    GC.gc()
    AMReX.amrex_initialized() && AMReX.amrex_finalize()
end
```

::: warning Multi-Fluid vs PIC Charge Scaling
In `NormalizedUnits()`, `LingXiaoFluid` uses $\mu_0 = 1$ while `LingXiaoPIC` uses Heaviside-CGS Gaussian normalization ($4\pi$). Match `(q/m)_PIC = (q/m)_Fluid / sqrt(4π)` when coupling `FiveMomentEq`, `SixMomentEq`, or `TenMomentEq` so cyclotron frequencies and Hall scales stay consistent.
:::
