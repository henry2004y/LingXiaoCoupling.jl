"""
    LingXiaoCoupling

Shared-`AMReX.AmrCore` multi-solver coupling framework uniting `LingXiaoFluid` (MHD and
multi-fluid) with `LingXiaoPIC` (Hybrid-PIC, Implicit Full-PIC, Explicit Full-PIC),
`LingXiaoBoltzX` (Hybrid-Vlasov DG), and `LingXiaoHermite` (AW-Hermite DG Vlasov-Maxwell).
"""
module LingXiaoCoupling

using AMReX: AMReX, cell_center, n_levels
using Exosphere: Exosphere
using IonosphereElectrodynamics: AbstractIonosphereFieldModel, DipoleFieldModel, IonosphereSolver,
    eval_B0, solve_ionosphere!
using LingXiaoBase: AbstractAMReXGrid, AbstractCoupledSimulation, AbstractGeoShape,
    AbstractPlasmaUnits, AbstractRegionDetector, AbstractUnitSystem, Bit, BoxShape,
    DynamicRegionShape, HermiteUnits, HybridUnits, LingXiaoBase, MhdUnits, NormalizedUnits,
    PhysicalUnits, amr_core, grid, mark_region_bits!, ndim_spatial, rebuild_status_masks!,
    set_boxes!, signed_distance, simulation_time, sync_region_bits!
import LingXiaoBase: couple!, primary_solver, regrid_coupled!, secondary_solver, step!
using LingXiaoFluid: LingXiaoFluid, AbstractEquation, AbstractSingleFluidMhd, BCConfig, BC_FIXED, BC_FLOAT,
    BC_INFLOW, BC_PERIODIC, BC_REFLECT, BC_VARY, FiveMomentEq, FiveMomentPhysics, FluidGrid,
    FluidSolver, HlldFlux, Mc3Limiter, McLimiter, MhdEq, MhdPhysics, MinmodLimiter, MultiIonEq,
    OuterBCType, RusanovFlux, SixMomentEq, SixMomentPhysics, TenMomentEq, TenMomentPhysics,
    advance!, average_down!, eval_b0, fill_ghost_cells!, has_b0, iBx, iBy, iBz, iEx, iEy, iEz,
    iFluidMx, iFluidMy, iFluidMz, iFluidP, iFluidPpar, iFluidPxx, iFluidPxy, iFluidPxz, iFluidPyy,
    iFluidPyz, iFluidPzz, iFluidRho, iP, iPe, iPpar, iRho, iRhoUx, iRhoUy, iRhoUz, nface_comp,
    nfluid, nflux, nvar, regrid!, use_aniso, use_b, use_pe
import LingXiaoFluid: FluidExosphereSource, FluidIonosphereCoupler, apply_exosphere_sources!,
    extract_pic_coupling_state!, inject_pic_feedback!, mark_pic_region!
using LingXiaoIO: LingXiaoIO
using LingXiaoPIC: LingXiaoPIC, BC_CONDUCTING, BC_INFLOW as PIC_BC_INFLOW, BC_OUTFLOW,
    BC_PERIODIC as PIC_BC_PERIODIC, BC_FIXED as PIC_BC_FIXED, BODY_IONOSPHERE, BODY_LINETIED,
    BODY_NONE, DipoleB0, ExplicitPICSimulation, ExplicitSolverConfig, FieldBCConfig, FieldBCType,
    GridConfig, HybridSimulation, HybridSolverConfig, ImplicitPICSimulation, ImplicitSolverConfig,
    IntrinsicBField, PBC_OPEN, PBC_PERIODIC, PBC_REFLECT, PICGrid, PICIonosphereCoupler,
    ParticleBCConfig, ParticleBCType, ReactionSet, SpeciesConfig, allocate_cell_mf,
    allocate_node_mf, apply_center_B_bc!, apply_fake2d_k_clamp!, apply_node_B_bc!,
    apply_node_E_bc!, apply_pe_zero_gradient_bc!, apply_reactions!, assemble_ohm_E!,
    average_center_to_node!, calc_hybrid_dt_and_subcycle, calc_implicit_dt, compute_ambipolar_E!,
    eval_b0 as eval_pic_b0, explicit_cfl_dt, iMx_, iMy_, iMz_, iPxx_, iPxy_, iPxz_, iPyy_, iPyz_,
    iPzz_, iRho_, init_electron_pressure!, init_particles_maxwellian!, mark_node_region_bits!,
    polytropic_closure, populate_cells_from_arrays!, prune_and_refresh_buffer_particles!,
    reallocate_fields!, save_current_moments_to_prev!, step_explicit_pic!,
    step_hybrid!, step_implicit_pic!, sum_all_species_moments!, sum_explicit_species_moments!,
    sum_implicit_species_moments!
using PrecompileTools: @compile_workload, @setup_workload
using TimerOutputs: TimerOutput, @timeit
import TimerOutputs: get_timer, print_timer, reset_timer!

include("units_bridge.jl")
include("config.jl")
include("temporal.jl")
include("interface.jl")
include("fv_dg_ops.jl")
include("mhd_pic.jl")
include("mhd_fullpic.jl")
include("space_weather.jl")
include("dynamic_region.jl")
include("io.jl")
include("gpu_hooks.jl")

"""
    CoupledMhdBoltzXSimulation(fluid::FluidSolver; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled fluid (`LingXiaoFluid`) + Hybrid-Vlasov DG
(`LingXiaoBoltzX`) simulation. Implemented by the `LingXiaoCouplingBoltzXExt` extension
when `LingXiaoBoltzX` is loaded.
"""
function CoupledMhdBoltzXSimulation end

"""
    CoupledMhdHermiteSimulation(fluid::FluidSolver; kwargs...)

Construct a shared-`AMReX.AmrCore` coupled fluid (`LingXiaoFluid`) + AW-Hermite DG
Vlasov-Maxwell (`LingXiaoHermite`) simulation. Implemented by the
`LingXiaoCouplingHermiteExt` extension when `LingXiaoHermite` is loaded.
"""
function CoupledMhdHermiteSimulation end

export AbstractSharedGridCoupling, CouplingRegion, CouplingConfig, UnitBridge, CoupledSimulation
export identity_unit_bridge, build_unit_bridge
export primary_solver, secondary_solver, coupling_region, unit_bridge, coupling_config
export shared_amr, verify_shared_grid, active_coupling_levels
export mark_coupling_region!, compute_sdf_weights!, couple!, regrid_coupled!
export sync_fluid_to_kinetic_fields!, sync_fluid_to_kinetic_state!, compute_kinetic_dt
export advance_kinetic_substep!, sync_kinetic_to_fluid!, regrid_secondary!
export fv_to_dg_gll!, dg_gll_to_fv
export CoupledMhdPicSimulation, MhdFullPicAdapterState, CoupledMhdImplicitPicSimulation,
    CoupledMhdExplicitPicSimulation, CoupledMhdBoltzXSimulation, CoupledMhdHermiteSimulation
export mark_pic_region!, extract_pic_coupling_state!, inject_pic_feedback!
export sync_fluid_to_pic!, sync_pic_to_fluid!
export CoupledIonosphereManager, attach_coupled_ionosphere!, extract_coupled_fac!,
    update_coupled_ionosphere!, configure_coupled_exosphere!, step_coupled_exosphere!
export CurrentDensityDetector, MagneticShearDetector, PressureGradientDetector,
    CompositeDetector, FunctionDetector, detect_kinetic_boxes, update_dynamic_region!,
    LoadBalanceWeights, compute_box_costs, compute_load_imbalance, rebalance_coupled!
export step!, save_checkpoint!, load_checkpoint!, get_timer, reset_timer!, print_timer

@setup_workload begin
    @compile_workload begin
        _ = UnitBridge()
        _ = CouplingConfig()
        _ = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); secondary_kind = :pic)
        PhysT = typeof(MhdPhysics(MhdEq))
        for LimT in (MinmodLimiter, McLimiter, Mc3Limiter), FlxT in (HlldFlux, RusanovFlux)
            FS = FluidSolver{MhdEq, LimT, FlxT, PhysT, NormalizedUnits, Nothing}
            for ST in (Tuple{},)
                SimT = CoupledMhdPicSimulation{MhdEq, FS, HybridSimulation, ST}
                precompile(CoupledMhdPicSimulation, (FS, Vector{SpeciesConfig}))
                precompile(Core.kwcall, (NamedTuple{(:pic_shapes,), Tuple{Tuple{}}}, Type{CoupledMhdPicSimulation}, FS, Vector{SpeciesConfig}))
                precompile(mark_pic_region!, (SimT,))
                precompile(extract_pic_coupling_state!, (SimT, Int))
                precompile(inject_pic_feedback!, (SimT, Int))
                precompile(sync_fluid_to_pic!, (SimT,))
                precompile(sync_pic_to_fluid!, (SimT,))
                precompile(couple!, (SimT, Symbol))
                precompile(step!, (SimT, Float64))
            end
        end
    end
end

end # module LingXiaoCoupling
