# ==============================================================================
# GPU Backend Dispatch Helpers & Extension Hook Declarations (Phase 5A)
# ==============================================================================

@inline _is_gpu_grid(g::AbstractAMReXGrid)::Bool =
    hasfield(typeof(g), :is_gpu) ? Bool(getfield(g, :is_gpu)) : AMReX.is_gpu_build()

@inline _is_gpu_mf(mf::Union{AMReX.JlMultiFab, AMReX.JliMultiFab})::Bool =
    AMReX.is_gpu_build() && !AMReX.is_host_accessible(mf)

# Core Coupling GPU Hooks (implemented by LingXiaoCouplingKAExt)
function _gpu_compute_sdf_weights! end
function _gpu_copy_fluid_B_Pe_to_hybrid! end
function _gpu_fill_hybrid_seed_arrays! end
function _gpu_pin_hybrid_exterior_moments! end
function _gpu_pin_hybrid_stage_E! end
function _gpu_inject_hybrid_to_fluid! end
function _gpu_clear_node_region_bits! end
function _gpu_copy_fluid_E_to_node_mf! end
function _gpu_copy_fluid_B_to_fullpic! end
function _gpu_fill_fullpic_mhd_seed! end
function _gpu_fill_fullpic_multifluid_seed! end
function _gpu_inject_fullpic_mhd_to_fluid! end
function _gpu_inject_fullpic_multifluid_to_fluid! end
function _gpu_extract_coupled_fac! end
function _gpu_detect_kinetic_boxes_local! end
function _gpu_snapshot_kinetic_occupancy! end
function _gpu_tag_new_cells_bit! end
function _gpu_clear_new_cells_bit! end
function _gpu_sync_newly_activated_hybrid_fields! end
function _gpu_compute_box_cell_costs! end

# BoltzX Extension GPU Hooks (implemented by LingXiaoCouplingBoltzXKAExt)
function _gpu_fill_boltzx_moments_from_fluid_lev! end
function _gpu_fill_boltzx_B_from_fluid_lev! end
function _gpu_pin_boltzx_E_from_fluid_lev! end
function _gpu_fill_boltzx_seed_arrays! end
function _gpu_fill_boltzx_species_seed_arrays! end
function _gpu_sync_boltzx_to_fluid_lev! end

# Hermite Extension GPU Hooks (implemented by LingXiaoCouplingHermiteKAExt)
function _gpu_auto_hermite_vth_max end
function _gpu_fill_hermite_em_ghosts_from_fluid! end
function _gpu_write_hermite_exterior_em_from_fluid! end
function _gpu_sync_fluid_to_hermite_state! end
function _gpu_fill_hermite_uncovered_traces! end
function _gpu_mask_hermite_rhs! end
function _gpu_sync_hermite_to_fluid_lev! end
function _gpu_copy_species_C_overlap! end
