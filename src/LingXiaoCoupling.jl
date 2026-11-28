"""
    LingXiaoCoupling

Shared-`AMReX.AmrCore` multi-solver coupling framework uniting `LingXiaoFluid` and
`LingXiaoPIC` (and extensible to future shared-grid plasma solvers).
"""
module LingXiaoCoupling

using AMReX: AMReX, cell_center, n_levels
using LingXiaoBase: AbstractAMReXGrid, AbstractCoupledSimulation, AbstractGeoShape, Bit,
    amr_core, grid, mark_region_bits!, ndim_spatial, sync_region_bits!
import LingXiaoBase: couple!, primary_solver, regrid_coupled!, secondary_solver, step!
using LingXiaoFluid: AbstractSingleFluidMhd, FluidSolver, HlldFlux, Mc3Limiter, McLimiter,
    MhdEq, MhdPhysics, MinmodLimiter, NormalizedUnits, RusanovFlux, advance!, average_down!,
    eval_b0, fill_ghost_cells!, has_b0, iBx, iBy, iBz, iP, iRho, iRhoUx, iRhoUy, iRhoUz,
    regrid!
import LingXiaoFluid: extract_pic_coupling_state!, inject_pic_feedback!, mark_pic_region!
using LingXiaoPIC: FieldBCConfig, GridConfig, HybridSimulation, HybridSolverConfig, PICGrid,
    ParticleBCConfig, SpeciesConfig, allocate_cell_mf, apply_center_B_bc!, apply_node_B_bc!,
    assemble_ohm_E!, average_center_to_node!, compute_ambipolar_E!, iPxx_, iPyy_, iPzz_,
    iRho_, iUx_, iUy_, iUz_, init_electron_pressure!, init_particles_maxwellian!,
    reallocate_fields!, rebuild_status_masks!, save_current_moments_to_prev!, step_hybrid!,
    sum_all_species_moments!
using PrecompileTools: @compile_workload, @setup_workload
using TimerOutputs: TimerOutput, @timeit
import TimerOutputs: get_timer, print_timer, reset_timer!

include("interface.jl")
include("mhd_pic.jl")

export AbstractSharedGridCoupling, CouplingRegion
export primary_solver, secondary_solver, coupling_region, shared_amr, verify_shared_grid
export mark_coupling_region!, couple!, regrid_coupled!
export CoupledMhdPicSimulation
export mark_pic_region!, extract_pic_coupling_state!, inject_pic_feedback!
export sync_fluid_to_pic!, sync_pic_to_fluid!
export step!, get_timer, reset_timer!, print_timer

@setup_workload begin
    @compile_workload begin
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
