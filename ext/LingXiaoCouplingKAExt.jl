module LingXiaoCouplingKAExt

using KernelAbstractions: KernelAbstractions, @index, @kernel, @localmem, @synchronize
using Adapt: adapt
using AMReX: AMReX, n_levels
using IonosphereElectrodynamics: eval_B0
using LingXiaoBase: Bit, BoxShape
using LingXiaoFluid: LingXiaoFluid, AbstractSingleFluidMhd, FluidSolver, MultiIonEq,
    cell_center, eval_b0, has_b0, iBx, iBy, iBz, iEx, iEy, iEz, use_aniso, use_b, use_pe
using LingXiaoPIC: LingXiaoPIC, HybridSimulation, PICGrid, apply_fake2d_k_clamp!,
    eval_b0 as eval_pic_b0, iMx_, iMy_, iMz_, iPxx_, iPxy_, iPxz_, iPyy_, iPyz_, iPzz_,
    iRho_, polytropic_closure
using LingXiaoCoupling: LingXiaoCoupling, AbstractCoupledSimulation, CompositeDetector,
    CoupledIonosphereManager, CouplingConfig, CouplingRegion, CurrentDensityDetector,
    FullPICSimulation, FunctionDetector, MagneticShearDetector, MhdFullPicAdapterState,
    MhdPicAdapterState, MhdTimeSnapshot, MultiFluidEMEq, PressureGradientDetector,
    UnitBridge, _detect_cell, _fill_sdf_weights_fab!, _make_box_shape, _mhd_bulk_state,
    _mhd_pe_value, _mhd_pi_value, _mhd_val, _multifluid_EM_cell, _multifluid_nf,
    _multifluid_species_prim, _pic_cell_moments_single, _write_fluid_feedback_cell!,
    _write_multifluid_species!
import LingXiaoCoupling: _gpu_clear_new_cells_bit!, _gpu_clear_node_region_bits!,
    _gpu_compute_box_cell_costs!, _gpu_compute_sdf_weights!,
    _gpu_copy_fluid_B_Pe_to_hybrid!, _gpu_copy_fluid_B_to_fullpic!,
    _gpu_copy_fluid_E_to_node_mf!, _gpu_detect_kinetic_boxes_local!,
    _gpu_extract_coupled_fac!, _gpu_fill_fullpic_mhd_seed!,
    _gpu_fill_fullpic_multifluid_seed!, _gpu_fill_hybrid_seed_arrays!,
    _gpu_inject_fullpic_mhd_to_fluid!, _gpu_inject_fullpic_multifluid_to_fluid!,
    _gpu_inject_hybrid_to_fluid!, _gpu_pin_hybrid_exterior_moments!,
    _gpu_pin_hybrid_stage_E!, _gpu_snapshot_kinetic_occupancy!,
    _gpu_sync_newly_activated_hybrid_fields!, _gpu_tag_new_cells_bit!

const KA = KernelAbstractions
const LC = LingXiaoCoupling
const LF = LingXiaoFluid
const LP = LingXiaoPIC

include("ka/cache.jl")
include("ka/pic_kernels.jl")
include("ka/dynamic_space_weather_kernels.jl")

end
