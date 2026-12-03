# ==============================================================================
# MHD / Multi-Fluid <-> Full-PIC (ImplicitPICSimulation & ExplicitPICSimulation)
# ==============================================================================

const FullPICSimulation = Union{ImplicitPICSimulation, ExplicitPICSimulation}
const MultiFluidEMEq = Union{FiveMomentEq, SixMomentEq, TenMomentEq}
const FullPICPrimaryEq = Union{AbstractSingleFluidMhd, MultiIonEq, MultiFluidEMEq}

"""
    MhdFullPicAdapterState

Preallocated per-level `MultiFab` scratch buffers and species-mapping metadata for
shared-`AmrCore` coupling between `LingXiaoFluid` (`FluidSolver`) and full-PIC
(`ImplicitPICSimulation` or `ExplicitPICSimulation`).
"""
mutable struct MhdFullPicAdapterState
    seed_rho::Vector{AMReX.JlMultiFabAllocated}
    seed_u::Vector{AMReX.JlMultiFabAllocated}
    seed_uth::Vector{AMReX.JlMultiFabAllocated}
    boundary_E_theta::Vector{AMReX.JlMultiFabAllocated}
    species_to_fluid::Vector{Int}
    species_mass_frac::Vector{Float64}
    ion_frac::Float64
    elec_frac::Float64
    qm_ion::Float64
end

function _build_fullpic_adapter_state(
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation;
        species_to_fluid::Vector{Int} = Int[],
    ) where {Eq}
    nspec = length(pic.species)
    s2f = zeros(Int, nspec)
    mfrac = zeros(Float64, nspec)

    if Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}
        w_ion = 0.0
        w_elec = 0.0
        qm_ion_num = 0.0
        qm_elec_num = 0.0
        for s in 1:nspec
            sp = pic.species[s].config
            sp.is_neutral && continue
            w = max(0.0, sp.density)
            qm = sp.mass > 0.0 ? (sp.charge / sp.mass) : 0.0
            if sp.charge >= 0.0
                w_ion += w
                qm_ion_num += w * qm
            else
                w_elec += w
                qm_elec_num += w * (-qm)
            end
        end
        ion_frac = 1.0
        elec_frac = 0.0
        qm_ion = w_ion > 0.0 ? qm_ion_num / w_ion : 1.0
        if w_ion > 0.0 && w_elec > 0.0
            qm_e = qm_elec_num / w_elec
            denom = qm_ion + qm_e
            if denom > 0.0
                ion_frac = qm_e / denom
                elec_frac = qm_ion / denom
            end
        elseif w_elec > 0.0 && w_ion == 0.0
            ion_frac = 0.0
            elec_frac = 1.0
        end
        for s in 1:nspec
            sp = pic.species[s].config
            sp.is_neutral && continue
            w = max(0.0, sp.density)
            if sp.charge >= 0.0
                mfrac[s] = w_ion > 0.0 ? ion_frac * (w / w_ion) : 0.0
            else
                mfrac[s] = w_elec > 0.0 ? elec_frac * (w / w_elec) : 0.0
            end
        end
        return MhdFullPicAdapterState(
            AMReX.JlMultiFabAllocated[],
            AMReX.JlMultiFabAllocated[],
            AMReX.JlMultiFabAllocated[],
            AMReX.JlMultiFabAllocated[],
            s2f,
            mfrac,
            ion_frac,
            elec_frac,
            qm_ion,
        )
    else
        nf = _multifluid_nf(Eq)
        if !isempty(species_to_fluid)
            length(species_to_fluid) == nspec || throw(
                ArgumentError(
                    "species_to_fluid length ($(length(species_to_fluid))) must equal number of PIC species ($nspec)."
                )
            )
            for s in 1:nspec
                f = species_to_fluid[s]
                (1 <= f <= nf) || throw(ArgumentError("species_to_fluid[$s] = $f out of 1:$nf."))
                s2f[s] = f
            end
        else
            # Match by ordering when counts match, otherwise match sign of q/m
            f_pos = findfirst(f -> fluid.phys.q_over_m[f] >= 0.0, 1:nf)
            f_neg = findfirst(f -> fluid.phys.q_over_m[f] < 0.0, 1:nf)
            for s in 1:nspec
                if nspec == nf
                    s2f[s] = s
                else
                    sp = pic.species[s].config
                    if sp.charge >= 0.0 && f_pos !== nothing
                        s2f[s] = f_pos
                    elseif sp.charge < 0.0 && f_neg !== nothing
                        s2f[s] = f_neg
                    else
                        s2f[s] = clamp(s, 1, nf)
                    end
                end
            end
        end
        for f in 1:nf
            wf = 0.0
            for s in 1:nspec
                s2f[s] == f && (wf += max(0.0, pic.species[s].config.density))
            end
            inv_wf = wf > 0.0 ? inv(wf) : 1.0
            cnt_f = count(==(f), s2f)
            for s in 1:nspec
                s2f[s] == f && (mfrac[s] = wf > 0.0 ? pic.species[s].config.density * inv_wf : inv(Float64(max(1, cnt_f))))
            end
        end
        return MhdFullPicAdapterState(
            AMReX.JlMultiFabAllocated[],
            AMReX.JlMultiFabAllocated[],
            AMReX.JlMultiFabAllocated[],
            AMReX.JlMultiFabAllocated[],
            s2f,
            mfrac,
            1.0,
            0.0,
            1.0,
        )
    end
end

@inline _multifluid_nf(::Type{FiveMomentEq{NF}}) where {NF} = NF
@inline _multifluid_nf(::Type{SixMomentEq{NF}}) where {NF} = NF
@inline _multifluid_nf(::Type{TenMomentEq{NF}}) where {NF} = NF

function _ensure_fullpic_seed_buffers!(state::MhdFullPicAdapterState, pgrid::PICGrid, nlev::Int)
    if length(state.seed_rho) != nlev ||
            AMReX.box_array(state.seed_rho[1]) != AMReX.box_array(pgrid, 0)
        state.seed_rho = [allocate_cell_mf(pgrid, lev, 1, 0) for lev in 0:(nlev - 1)]
        state.seed_u = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
        state.seed_uth = [allocate_cell_mf(pgrid, lev, 3, 0) for lev in 0:(nlev - 1)]
    end
    return state
end

function _ensure_fullpic_boundary_E!(state::MhdFullPicAdapterState, pgrid::PICGrid, nlev::Int)
    if length(state.boundary_E_theta) != nlev ||
            AMReX.box_array(state.boundary_E_theta[1]) != AMReX.node_box_array(pgrid, 0)
        state.boundary_E_theta = [allocate_node_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
    end
    return state
end

function _mark_pic_node_region!(
        pgrid::PICGrid, region::CouplingRegion;
        levels::AbstractVector{Int} = 0:(n_levels(pgrid) - 1),
    )
    shapes = region.shapes
    buf_w = region.buffer_width
    in_active = (x, y, z) -> begin
        isempty(shapes) && return false
        for s in shapes
            signed_distance(s, x, y, z) <= 0.0 && return true
        end
        return false
    end
    in_buffer = (x, y, z) -> begin
        (isempty(shapes) || buf_w <= 0.0) && return false
        for s in shapes
            d = signed_distance(s, x, y, z)
            if 0.0 < d <= buf_w
                return true
            end
        end
        return false
    end
    mark_node_region_bits!(pgrid, in_active, in_buffer)
    for lev in 0:(n_levels(pgrid) - 1)
        lev in levels && continue
        ns = pgrid.node_status[lev + 1]
        if _is_gpu_grid(pgrid)
            _gpu_clear_node_region_bits!(ns, pgrid, lev)
        else
            AMReX.each_fab(ns) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = arr[i, j, k, 1]
                    st = Bit.remove_kinetic_active(st)
                    st = Bit.remove_kinetic_buffer(st)
                    st = Bit.remove_pic_active(st)
                    st = Bit.remove_pic_buffer(st)
                    arr[i, j, k, 1] = st
                end
            end
            AMReX.fill_boundary!(ns, AMReX.geometry(pgrid, lev))
        end
    end
    return nothing
end

"""
    CoupledSimulation(
        fluid::FluidSolver{Eq},
        pic::Union{ImplicitPICSimulation, ExplicitPICSimulation};
        pic_shapes = (),
        region = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        species_to_fluid::Vector{Int} = Int[],
        init_fields::Bool = true,
    ) -> CoupledSimulation

Wrap an existing `FluidSolver` and full-PIC (`ImplicitPICSimulation` or `ExplicitPICSimulation`)
sharing the same `AMReX.AmrCore` mesh hierarchy into the generic [`CoupledSimulation`](@ref) driver.
Supports single-fluid MHD, multi-ion MHD, and five/six/ten-moment multi-fluid primary models.
"""
function CoupledSimulation(
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation;
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        config::CouplingConfig = CouplingConfig(; blend_width = Float64(blend_width)),
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        species_to_fluid::Vector{Int} = Int[],
        init_fields::Bool = true,
    ) where {Eq <: FullPICPrimaryEq}
    verify_shared_grid(fluid.grid, pic.grid)
    validate_coupling_config(config)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = config.blend_width) :
        region
    bridge = unit_bridge === nothing ?
        build_unit_bridge(fluid.units, pic.units; primary_phys = fluid.phys, secondary_kind = :pic) :
        unit_bridge
    state = _build_fullpic_adapter_state(fluid, pic; species_to_fluid = species_to_fluid)
    sim = CoupledSimulation{typeof(fluid), typeof(pic), typeof(reg.shapes), MhdFullPicAdapterState}(
        fluid, pic, reg, config, bridge,
        AMReX.JlMultiFabAllocated[], MhdTimeSnapshot(), state,
        fluid.time, fluid.step, TimerOutput("LingXiaoCoupling"),
    )
    levs = active_coupling_levels(fluid.grid, config)
    mark_coupling_region!(fluid.grid.cell_status, pic.grid.cell_status, fluid.grid, reg; levels = levs)
    _mark_pic_node_region!(pic.grid, reg; levels = levs)
    _ensure_sdf_weights!(sim.sdf_weights, fluid.grid, reg)
    if init_fields
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    end
    return sim
end

function _build_and_wrap_fullpic(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig},
        ::Type{PType},
        solver_cfg;
        pic_shapes::Union{AbstractGeoShape, Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}} = (),
        region::Union{Nothing, CouplingRegion} = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        feedback_alpha::Real = 1.0,
        config::Union{Nothing, CouplingConfig} = nothing,
        unit_bridge::Union{Nothing, UnitBridge} = nothing,
        pic_units::Union{Nothing, AbstractUnitSystem} = nothing,
        field_bc::Union{Nothing, FieldBCConfig} = nothing,
        part_bc::Union{Nothing, ParticleBCConfig} = nothing,
        intrinsic_field::Union{Nothing, IntrinsicBField} = nothing,
        species_to_fluid::Vector{Int} = Int[],
        init_particles::Bool = true,
    ) where {Eq <: FullPICPrimaryEq, PType <: FullPICSimulation}
    punits = pic_units === nothing ?
        (fluid.units isa MhdUnits ? _default_pic_physical_units(fluid.units) : fluid.units) :
        pic_units
    bridge = unit_bridge === nothing ?
        build_unit_bridge(fluid.units, punits; primary_phys = fluid.phys, secondary_kind = :pic) :
        unit_bridge
    cfg = config === nothing ?
        CouplingConfig(; feedback_alpha = Float64(feedback_alpha), blend_width = Float64(blend_width)) :
        config
    validate_coupling_config(cfg)
    reg = region === nothing ?
        CouplingRegion(pic_shapes; buffer_width = buffer_width, blend_width = cfg.blend_width) :
        region
    fbc = field_bc === nothing ?
        _inherit_pic_field_bc(fluid.bc_cfg, fluid.grid, bridge; use_ionosphere = fluid.ionosphere !== nothing) :
        field_bc
    pbc = part_bc === nothing ? _inherit_pic_part_bc(fluid.bc_cfg, fluid.grid) : part_bc
    b0_cfg = intrinsic_field === nothing ? _inherit_pic_b0(fluid.phys, bridge) : intrinsic_field

    pic_grid = _build_pic_grid_from_fluid(fluid.grid)
    pic = PType(
        pic_grid, species_cfgs;
        solver_cfg = solver_cfg,
        field_bc = fbc,
        part_bc = pbc,
        units = punits,
        intrinsic_field = b0_cfg,
    )
    sim = CoupledSimulation(
        fluid, pic;
        region = reg,
        config = cfg,
        unit_bridge = bridge,
        species_to_fluid = species_to_fluid,
        init_fields = false,
    )
    if init_particles
        if cfg.init_region_only && !isempty(reg.shapes)
            sync_fluid_to_kinetic_state!(sim, 1.0; mode = :init)
        else
            for sp in pic.species
                init_particles_maxwellian!(sp, pic_grid)
            end
        end
        if pic isa ImplicitPICSimulation
            sum_implicit_species_moments!(pic)
        else
            sum_explicit_species_moments!(pic)
        end
    end
    sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = true)
    return sim
end

"""
    CoupledMhdImplicitPicSimulation(
        fluid::FluidSolver,
        species_cfgs::Vector{SpeciesConfig};
        pic_shapes = (),
        region = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        feedback_alpha::Real = 1.0,
        config = nothing,
        unit_bridge = nothing,
        pic_solver_cfg::ImplicitSolverConfig = ImplicitSolverConfig(),
        pic_units = nothing,
        field_bc = nothing,
        part_bc = nothing,
        intrinsic_field = nothing,
        species_to_fluid::Vector{Int} = Int[],
        init_particles::Bool = true,
    ) -> CoupledSimulation

Create a shared-`AMReX.AmrCore` coupled `FluidSolver` + `ImplicitPICSimulation` instance.
Inherits boundary conditions, intrinsic `b0`, and `UnitBridge` automatically, marks both
cell and node kinetic regions, and initializes fields/particles.
"""
function CoupledMhdImplicitPicSimulation(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig};
        pic_solver_cfg::ImplicitSolverConfig = ImplicitSolverConfig(),
        kwargs...,
    ) where {Eq <: FullPICPrimaryEq}
    return _build_and_wrap_fullpic(
        fluid, species_cfgs, ImplicitPICSimulation, pic_solver_cfg; kwargs...,
    )
end

"""
    CoupledMhdExplicitPicSimulation(
        fluid::FluidSolver,
        species_cfgs::Vector{SpeciesConfig};
        pic_shapes = (),
        region = nothing,
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
        feedback_alpha::Real = 1.0,
        config = nothing,
        unit_bridge = nothing,
        pic_solver_cfg::ExplicitSolverConfig = ExplicitSolverConfig(),
        pic_units = nothing,
        field_bc = nothing,
        part_bc = nothing,
        intrinsic_field = nothing,
        species_to_fluid::Vector{Int} = Int[],
        init_particles::Bool = true,
    ) -> CoupledSimulation

Create a shared-`AMReX.AmrCore` coupled `FluidSolver` + `ExplicitPICSimulation` instance.
"""
function CoupledMhdExplicitPicSimulation(
        fluid::FluidSolver{Eq},
        species_cfgs::Vector{SpeciesConfig};
        pic_solver_cfg::ExplicitSolverConfig = ExplicitSolverConfig(),
        kwargs...,
    ) where {Eq <: FullPICPrimaryEq}
    return _build_and_wrap_fullpic(
        fluid, species_cfgs, ExplicitPICSimulation, pic_solver_cfg; kwargs...,
    )
end

# ------------------------------------------------------------------------------
# Equation Extractors for MultiFluidEMEq (FiveMomentEq, SixMomentEq, TenMomentEq)
# ------------------------------------------------------------------------------

@inline function _multifluid_EM_cell(
        u0, u1, i::Int, j::Int, k::Int, t_frac::T, has_snap::Bool, ::Type{Eq},
    ) where {T <: AbstractFloat, Eq <: MultiFluidEMEq}
    return (
        _mhd_val(u0, u1, i, j, k, iBx(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iBy(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iBz(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iEx(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iEy(Eq), t_frac, has_snap),
        _mhd_val(u0, u1, i, j, k, iEz(Eq), t_frac, has_snap),
    )
end

@inline function _multifluid_species_prim(
        u0, u1, i::Int, j::Int, k::Int, f::Int, t_frac::T, has_snap::Bool,
        ::Type{FiveMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = FiveMomentEq{NF}
    rho = max(T(1.0e-30), _mhd_val(u0, u1, i, j, k, iFluidRho(Eq, f), t_frac, has_snap))
    inv_r = inv(rho)
    ux = _mhd_val(u0, u1, i, j, k, iFluidMx(Eq, f), t_frac, has_snap) * inv_r
    uy = _mhd_val(u0, u1, i, j, k, iFluidMy(Eq, f), t_frac, has_snap) * inv_r
    uz = _mhd_val(u0, u1, i, j, k, iFluidMz(Eq, f), t_frac, has_snap) * inv_r
    p = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidP(Eq, f), t_frac, has_snap))
    return (rho, ux, uy, uz, p, p, p)
end

@inline function _multifluid_species_prim(
        u0, u1, i::Int, j::Int, k::Int, f::Int, t_frac::T, has_snap::Bool,
        ::Type{SixMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = SixMomentEq{NF}
    rho = max(T(1.0e-30), _mhd_val(u0, u1, i, j, k, iFluidRho(Eq, f), t_frac, has_snap))
    inv_r = inv(rho)
    ux = _mhd_val(u0, u1, i, j, k, iFluidMx(Eq, f), t_frac, has_snap) * inv_r
    uy = _mhd_val(u0, u1, i, j, k, iFluidMy(Eq, f), t_frac, has_snap) * inv_r
    uz = _mhd_val(u0, u1, i, j, k, iFluidMz(Eq, f), t_frac, has_snap) * inv_r
    p = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidP(Eq, f), t_frac, has_snap))
    return (rho, ux, uy, uz, p, p, p)
end

@inline function _multifluid_species_prim(
        u0, u1, i::Int, j::Int, k::Int, f::Int, t_frac::T, has_snap::Bool,
        ::Type{TenMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = TenMomentEq{NF}
    rho = max(T(1.0e-30), _mhd_val(u0, u1, i, j, k, iFluidRho(Eq, f), t_frac, has_snap))
    inv_r = inv(rho)
    ux = _mhd_val(u0, u1, i, j, k, iFluidMx(Eq, f), t_frac, has_snap) * inv_r
    uy = _mhd_val(u0, u1, i, j, k, iFluidMy(Eq, f), t_frac, has_snap) * inv_r
    uz = _mhd_val(u0, u1, i, j, k, iFluidMz(Eq, f), t_frac, has_snap) * inv_r
    pxx = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidPxx(Eq, f), t_frac, has_snap))
    pyy = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidPyy(Eq, f), t_frac, has_snap))
    pzz = max(zero(T), _mhd_val(u0, u1, i, j, k, iFluidPzz(Eq, f), t_frac, has_snap))
    return (rho, ux, uy, uz, pxx, pyy, pzz)
end

# ------------------------------------------------------------------------------
# Fluid -> Full-PIC Field Synchronization (Node E & Cell/Node B)
# ------------------------------------------------------------------------------

function _copy_fluid_B_fullpic_fab!(
        dst_B, u1_arr, u0_arr, cs_arr, b0_arr,
        rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq},
        s_B::Float64, t_frac::Float64,
        has_snap::Bool, has_fluid_b0::Bool, has_pic_b0::Bool, overwrite_all::Bool,
        sponge_rate::Float64 = 0.0,
    ) where {Eq <: FullPICPrimaryEq, Phys}
    use_sponge = !overwrite_all && sponge_rate > 0.0
    @inbounds for k in rz, j in ry, i in rx
        st = cs_arr[i, j, k, 1]
        if overwrite_all || !Bit.is_kinetic_active(st)
            b0f = has_fluid_b0 ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
            bx1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBx(Eq), t_frac, has_snap) + b0f[1]
            by1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBy(Eq), t_frac, has_snap) + b0f[2]
            bz1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBz(Eq), t_frac, has_snap) + b0f[3]
            b0p1 = has_pic_b0 ? b0_arr[i, j, k, 1] : 0.0
            b0p2 = has_pic_b0 ? b0_arr[i, j, k, 2] : 0.0
            b0p3 = has_pic_b0 ? b0_arr[i, j, k, 3] : 0.0
            tb1 = bx1 * s_B - b0p1
            tb2 = by1 * s_B - b0p2
            tb3 = bz1 * s_B - b0p3
            if use_sponge && Bit.is_kinetic_buffer(st)
                om = 1.0 - sponge_rate
                dst_B[i, j, k, 1] = om * dst_B[i, j, k, 1] + sponge_rate * tb1
                dst_B[i, j, k, 2] = om * dst_B[i, j, k, 2] + sponge_rate * tb2
                dst_B[i, j, k, 3] = om * dst_B[i, j, k, 3] + sponge_rate * tb3
            else
                dst_B[i, j, k, 1] = tb1
                dst_B[i, j, k, 2] = tb2
                dst_B[i, j, k, 3] = tb3
            end
        end
    end
    return nothing
end

function _eval_fluid_E_at_node(
        u0_arr, u1_arr, ic::Int, jc::Int, kc::Int,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys, ::Type{Eq},
        bridge::UnitBridge, t_frac::Float64, has_snap::Bool, has_fb0::Bool,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    _, ux, uy, uz, bx1, by1, bz1, _, _ = _mhd_bulk_state(u0_arr, u1_arr, ic, jc, kc, t_frac, has_snap, Eq)
    b0f = has_fb0 ? eval_b0(phys, cell_center(plo, dx, ic, jc, kc)...) : (0.0, 0.0, 0.0)
    ux_p = ux * bridge.s_v
    uy_p = uy * bridge.s_v
    uz_p = uz * bridge.s_v
    bx_p = (bx1 + b0f[1]) * bridge.s_B
    by_p = (by1 + b0f[2]) * bridge.s_B
    bz_p = (bz1 + b0f[3]) * bridge.s_B
    # Ideal MHD Ohm's law in PIC units (c_PIC = 1): E = -u x B
    return -(uy_p * bz_p - uz_p * by_p), -(uz_p * bx_p - ux_p * bz_p), -(ux_p * by_p - uy_p * bx_p)
end

function _eval_fluid_E_at_node(
        u0_arr, u1_arr, ic::Int, jc::Int, kc::Int,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys, ::Type{Eq},
        bridge::UnitBridge, t_frac::Float64, has_snap::Bool, has_fb0::Bool,
    ) where {Eq <: MultiFluidEMEq}
    _ = plo, dx, phys, has_fb0
    _, _, _, ex, ey, ez = _multifluid_EM_cell(u0_arr, u1_arr, ic, jc, kc, t_frac, has_snap, Eq)
    return ex * bridge.s_E, ey * bridge.s_E, ez * bridge.s_E
end

function _copy_fluid_E_to_node_mf!(
        dst_E_mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        pgrid::PICGrid,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    ) where {Eq <: FullPICPrimaryEq}
    if _is_gpu_grid(fluid.grid)
        _gpu_copy_fluid_E_to_node_mf!(
            dst_E_mf, fluid, pgrid, snapshot, bridge, cfg, lev, t_frac, overwrite_all,
        )
        return nothing
    end
    nlev = n_levels(fluid.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[lev + 1]
    src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
    ns = pgrid.node_status[lev + 1]
    plo = AMReX.prob_lo(fluid.grid, lev)
    dx = AMReX.cell_size(fluid.grid, lev)
    phys = fluid.phys
    has_fb0 = has_b0(phys)
    is_f2d = pgrid.is_fake_2d
    k_lo = is_f2d ? 0 : -1
    sponge_rate = Float64(cfg.sponge_rate)
    use_sponge = !overwrite_all && sponge_rate > 0.0

    AMReX.each_fab(dst_E_mf) do mfi, vbx, dst_E
        rx, ry, rz = AMReX.bounds(vbx)
        u1_arr = AMReX.array4(src_u1, mfi)
        u0_arr = AMReX.array4(src_u0, mfi)
        ns_arr = AMReX.iarray4(ns, mfi)
        ux_lo, ux_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
        uy_lo, uy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
        uz_lo, uz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

        @inbounds for k in rz, j in ry, i in rx
            nst = ns_arr[i, j, k, 1]
            if !overwrite_all && Bit.is_kinetic_active(nst)
                continue
            end
            ex_s = 0.0; ey_s = 0.0; ez_s = 0.0
            cnt = 0.0
            for dk in k_lo:0, dj in -1:0, di in -1:0
                ic = clamp(i + di, ux_lo, ux_hi)
                jc = clamp(j + dj, uy_lo, uy_hi)
                kc = is_f2d ? 0 : clamp(k + dk, uz_lo, uz_hi)
                ex_c, ey_c, ez_c = _eval_fluid_E_at_node(
                    u0_arr, u1_arr, ic, jc, kc, plo, dx, phys, Eq,
                    bridge, t_frac, has_snap, has_fb0,
                )
                ex_s += ex_c; ey_s += ey_c; ez_s += ez_c
                cnt += 1.0
            end
            inv_c = inv(cnt)
            te1 = ex_s * inv_c
            te2 = ey_s * inv_c
            te3 = ez_s * inv_c
            if use_sponge && Bit.is_kinetic_buffer(nst)
                om = 1.0 - sponge_rate
                dst_E[i, j, k, 1] = om * dst_E[i, j, k, 1] + sponge_rate * te1
                dst_E[i, j, k, 2] = om * dst_E[i, j, k, 2] + sponge_rate * te2
                dst_E[i, j, k, 3] = om * dst_E[i, j, k, 3] + sponge_rate * te3
            else
                dst_E[i, j, k, 1] = te1
                dst_E[i, j, k, 2] = te2
                dst_E[i, j, k, 3] = te3
            end
        end
    end
    AMReX.fill_boundary!(dst_E_mf, AMReX.geometry(pgrid, lev))
    apply_fake2d_k_clamp!(dst_E_mf, is_f2d)
    return nothing
end

function _sync_fluid_to_fullpic_fields_core!(
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation,
        state::MhdFullPicAdapterState,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        timer::TimerOutput,
        t_frac::Float64,
        overwrite_all::Bool,
    ) where {Eq <: FullPICPrimaryEq}
    @timeit timer "sync_fluid_to_pic!" begin
        fgrid = fluid.grid
        pgrid = pic.grid
        phys = fluid.phys
        nlev = n_levels(fgrid)
        has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
        has_fluid_b0 = has_b0(phys)
        has_pic_b0 = pic.b0 !== nothing
        s_B = bridge.s_B

        fill_ghost_cells!(fluid, fluid.time)

        for lev in 0:(nlev - 1)
            src_u1 = fluid.state_new[lev + 1]
            src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
            cB = pic.center_B[lev + 1]
            cs = pgrid.cell_status[lev + 1]
            b0_mf = has_pic_b0 ? pic.b0.center_B0[lev + 1] : cB
            plo = AMReX.prob_lo(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)

            if fgrid.is_gpu
                _gpu_copy_fluid_B_to_fullpic!(
                    cB, src_u1, src_u0, cs, b0_mf, fluid, lev,
                    s_B, t_frac, has_snap, has_fluid_b0, has_pic_b0,
                    overwrite_all, cfg.sponge_rate,
                )
            else
                AMReX.each_fab(cB) do mfi, vbx, dst_B
                    rx, ry, rz = AMReX.bounds(vbx)
                    u1_arr = AMReX.array4(src_u1, mfi)
                    u0_arr = AMReX.array4(src_u0, mfi)
                    cs_arr = AMReX.iarray4(cs, mfi)
                    b0_arr = AMReX.array4(b0_mf, mfi)
                    _copy_fluid_B_fullpic_fab!(
                        dst_B, u1_arr, u0_arr, cs_arr, b0_arr,
                        rx, ry, rz, plo, dx, phys, Eq,
                        s_B, t_frac, has_snap, has_fluid_b0, has_pic_b0, overwrite_all, cfg.sponge_rate,
                    )
                end
            end

            if lev > 0
                cgeom = AMReX.geometry(pgrid, lev - 1)
                fgeom = AMReX.geometry(pgrid, lev)
                rr = Int32.(AMReX.ref_ratio_tuple(pgrid.amr, lev - 1))
                AMReX.fill_patch_two_levels!(
                    cB, 0.0, pic.center_B[lev], cB,
                    0, 0, 3, cgeom, fgeom, rr, AMReX.CellConservativeLinear,
                )
            end
            apply_center_B_bc!(pgrid, lev, cB, pic.field_bc; clamp_lev_boundary = (lev == 0))
            average_center_to_node!(cB, pic.node_B[lev + 1]; is_fake_2d = pgrid.is_fake_2d)
            apply_node_B_bc!(pic, lev, pic.node_B[lev + 1]; clamp_lev_boundary = (lev == 0))

            _copy_fluid_E_to_node_mf!(
                pic.node_E[lev + 1], fluid, pgrid, snapshot, bridge, cfg,
                lev, t_frac, overwrite_all,
            )
            apply_node_E_bc!(pgrid, lev, pic.node_E[lev + 1], pic.field_bc; clamp_lev_boundary = (lev == 0))
        end

        if pic isa ImplicitPICSimulation
            _ensure_fullpic_boundary_E!(state, pgrid, nlev)
            for lev in 0:(nlev - 1)
                _copy_fluid_E_to_node_mf!(
                    state.boundary_E_theta[lev + 1], fluid, pgrid, snapshot, bridge, cfg,
                    lev, t_frac, true,
                )
                apply_node_E_bc!(
                    pgrid, lev, state.boundary_E_theta[lev + 1], pic.field_bc;
                    clamp_lev_boundary = (lev == 0),
                )
            end
        end
    end
    return nothing
end

function sync_fluid_to_kinetic_fields!(
        sim::CoupledSimulation{<:FluidSolver, <:FullPICSimulation},
        t_frac::Real = 1.0;
        overwrite_all::Bool = false,
    )
    _sync_fluid_to_fullpic_fields_core!(
        sim.primary, sim.secondary, sim.adapter_state, sim.snapshot,
        sim.unit_bridge, sim.config, sim.timer, Float64(t_frac), overwrite_all,
    )
    return sim
end

# ------------------------------------------------------------------------------
# Fluid -> Full-PIC Particle Seeding & Buffer Refresh
# ------------------------------------------------------------------------------

function _fill_fullpic_species_seed!(
        state::MhdFullPicAdapterState,
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        species_idx::Int,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}}
    pgrid = pic.grid
    nlev = n_levels(pgrid)
    _ensure_fullpic_seed_buffers!(state, pgrid, nlev)
    if _is_gpu_grid(fluid.grid)
        _gpu_fill_fullpic_mhd_seed!(
            state, fluid, pic, snapshot, bridge, cfg, t_frac, species_idx,
        )
        return state
    end
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    sp = pic.species[species_idx].config
    m_frac = state.species_mass_frac[species_idx]
    is_ion = sp.charge >= 0.0
    drift_sign = is_ion ? state.elec_frac : -state.ion_frac
    p_frac = is_ion ?
        (state.ion_frac > 0.0 ? m_frac / state.ion_frac : 1.0) :
        (state.elec_frac > 0.0 ? m_frac / state.elec_frac : 1.0)
    en_scale = state.ion_frac * state.qm_ion

    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_P = bridge.s_P
    s_B = bridge.s_B
    te_ti = cfg.Te_Ti_ratio
    is_f2d = pgrid.is_fake_2d
    inv_fourpi = inv(4.0 * pi)

    for lev in 0:(nlev - 1)
        src_u1 = fluid.state_new[lev + 1]
        src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
        dx = AMReX.cell_size(pgrid, lev)
        inv_2dx = 0.5 / dx[1]
        inv_2dy = 0.5 / dx[2]
        inv_2dz = is_f2d ? 0.0 : (0.5 / dx[3])

        rmf = state.seed_rho[lev + 1]
        umf = state.seed_u[lev + 1]
        uthmf = state.seed_uth[lev + 1]

        AMReX.each_fab(rmf) do mfi, vbx, r_arr
            rx, ry, rz = AMReX.bounds(vbx)
            u1_arr = AMReX.array4(src_u1, mfi)
            u0_arr = AMReX.array4(src_u0, mfi)
            u_arr = AMReX.array4(umf, mfi)
            uth_arr = AMReX.array4(uthmf, mfi)
            ux_lo, ux_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
            uy_lo, uy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
            uz_lo, uz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

            @inbounds for k in rz, j in ry, i in rx
                rho, ux, uy, uz, _, _, _, p, pe_mhd = _mhd_bulk_state(
                    u0_arr, u1_arr, i, j, k, t_frac, has_snap, Eq,
                )
                rho_tot_p = max(1.0e-30, rho * s_rho)
                rho_s = max(1.0e-30, m_frac * rho_tot_p)

                # Central-difference J = (1 / 4pi) curl(B) in PIC units
                ip = min(i + 1, ux_hi); im = max(i - 1, ux_lo)
                jp = min(j + 1, uy_hi); jm = max(j - 1, uy_lo)
                kp = is_f2d ? 0 : min(k + 1, uz_hi)
                km = is_f2d ? 0 : max(k - 1, uz_lo)
                inv_dx_fd = ip > im ? inv((ip - im) * dx[1]) : 0.0
                inv_dy_fd = jp > jm ? inv((jp - jm) * dx[2]) : 0.0
                inv_dz_fd = (!is_f2d && kp > km) ? inv((kp - km) * dx[3]) : 0.0

                dbz_dy = (
                    _mhd_val(u0_arr, u1_arr, i, jp, k, iBz(Eq), t_frac, has_snap) -
                        _mhd_val(u0_arr, u1_arr, i, jm, k, iBz(Eq), t_frac, has_snap)
                ) * s_B * inv_dy_fd
                dby_dz = is_f2d ? 0.0 : (
                        _mhd_val(u0_arr, u1_arr, i, j, kp, iBy(Eq), t_frac, has_snap) -
                        _mhd_val(u0_arr, u1_arr, i, j, km, iBy(Eq), t_frac, has_snap)
                    ) * s_B * inv_dz_fd
                dbx_dz = is_f2d ? 0.0 : (
                        _mhd_val(u0_arr, u1_arr, i, j, kp, iBx(Eq), t_frac, has_snap) -
                        _mhd_val(u0_arr, u1_arr, i, j, km, iBx(Eq), t_frac, has_snap)
                    ) * s_B * inv_dz_fd
                dbz_dx = (
                    _mhd_val(u0_arr, u1_arr, ip, j, k, iBz(Eq), t_frac, has_snap) -
                        _mhd_val(u0_arr, u1_arr, im, j, k, iBz(Eq), t_frac, has_snap)
                ) * s_B * inv_dx_fd
                dby_dx = (
                    _mhd_val(u0_arr, u1_arr, ip, j, k, iBy(Eq), t_frac, has_snap) -
                        _mhd_val(u0_arr, u1_arr, im, j, k, iBy(Eq), t_frac, has_snap)
                ) * s_B * inv_dx_fd
                dbx_dy = (
                    _mhd_val(u0_arr, u1_arr, i, jp, k, iBx(Eq), t_frac, has_snap) -
                        _mhd_val(u0_arr, u1_arr, i, jm, k, iBx(Eq), t_frac, has_snap)
                ) * s_B * inv_dy_fd
                _ = inv_2dx, inv_2dy, inv_2dz

                jx_p = (dbz_dy - dby_dz) * inv_fourpi
                jy_p = (dbx_dz - dbz_dx) * inv_fourpi
                jz_p = (dby_dx - dbx_dy) * inv_fourpi

                ene = en_scale * rho_tot_p
                du_scale = (ene > 1.0e-30 && (state.ion_frac > 0.0 && state.elec_frac > 0.0)) ?
                    (drift_sign / ene) : 0.0

                p_species = is_ion ? (_mhd_pi_value(p, Eq, te_ti) * s_P * p_frac) :
                    (_mhd_pe_value(p, pe_mhd, Eq, te_ti) * s_P * p_frac)
                vth = sqrt(max(0.0, p_species / rho_s))

                r_arr[i, j, k, 1] = rho_s
                u_arr[i, j, k, 1] = ux * s_v + du_scale * jx_p
                u_arr[i, j, k, 2] = uy * s_v + du_scale * jy_p
                u_arr[i, j, k, 3] = uz * s_v + du_scale * jz_p
                uth_arr[i, j, k, 1] = vth
                uth_arr[i, j, k, 2] = vth
                uth_arr[i, j, k, 3] = vth
            end
        end
    end
    return state
end

function _fill_fullpic_species_seed!(
        state::MhdFullPicAdapterState,
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        species_idx::Int,
    ) where {Eq <: MultiFluidEMEq}
    pgrid = pic.grid
    nlev = n_levels(pgrid)
    _ensure_fullpic_seed_buffers!(state, pgrid, nlev)
    if _is_gpu_grid(fluid.grid)
        _gpu_fill_fullpic_multifluid_seed!(
            state, fluid, pic, snapshot, bridge, cfg, t_frac, species_idx,
        )
        return state
    end
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    f = state.species_to_fluid[species_idx]
    m_frac = state.species_mass_frac[species_idx]
    s_rho = bridge.s_rho
    s_v = bridge.s_v
    s_P = bridge.s_P

    for lev in 0:(nlev - 1)
        src_u1 = fluid.state_new[lev + 1]
        src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
        rmf = state.seed_rho[lev + 1]
        umf = state.seed_u[lev + 1]
        uthmf = state.seed_uth[lev + 1]

        AMReX.each_fab(rmf) do mfi, vbx, r_arr
            rx, ry, rz = AMReX.bounds(vbx)
            u1_arr = AMReX.array4(src_u1, mfi)
            u0_arr = AMReX.array4(src_u0, mfi)
            u_arr = AMReX.array4(umf, mfi)
            uth_arr = AMReX.array4(uthmf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                rho, ux, uy, uz, pxx, pyy, pzz = _multifluid_species_prim(
                    u0_arr, u1_arr, i, j, k, f, t_frac, has_snap, Eq,
                )
                rho_s = max(1.0e-30, m_frac * rho * s_rho)
                inv_r = inv(rho_s)
                r_arr[i, j, k, 1] = rho_s
                u_arr[i, j, k, 1] = ux * s_v
                u_arr[i, j, k, 2] = uy * s_v
                u_arr[i, j, k, 3] = uz * s_v
                uth_arr[i, j, k, 1] = sqrt(max(0.0, m_frac * pxx * s_P * inv_r))
                uth_arr[i, j, k, 2] = sqrt(max(0.0, m_frac * pyy * s_P * inv_r))
                uth_arr[i, j, k, 3] = sqrt(max(0.0, m_frac * pzz * s_P * inv_r))
            end
        end
    end
    return state
end

function _sync_fluid_to_fullpic_particles!(
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation,
        state::MhdFullPicAdapterState,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        mode::Symbol,
    ) where {Eq <: FullPICPrimaryEq}
    pgrid = pic.grid
    for (s, sp) in enumerate(pic.species)
        sp.config.is_neutral && continue
        _fill_fullpic_species_seed!(state, fluid, pic, snapshot, bridge, cfg, t_frac, s)
        if mode === :init
            populate_cells_from_arrays!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth,
                st -> Bit.is_kinetic_active(st) || Bit.is_kinetic_buffer(st);
                weight_scale = 1.0,
            )
        elseif mode === :buffer
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = (cfg.buffer_refresh_interval > 0),
                weight_scale = 1.0,
            )
        elseif mode === :newly_active
            prune_and_refresh_buffer_particles!(
                sp, pgrid, state.seed_rho, state.seed_u, state.seed_uth;
                prune_exterior = cfg.prune_exterior_particles,
                refresh_buffer = false,
                weight_scale = 1.0,
            )
        else
            throw(ArgumentError("Unknown particle sync mode $(repr(mode)); expected :init, :buffer, or :newly_active."))
        end
    end
    return nothing
end

function sync_fluid_to_kinetic_state!(
        sim::CoupledSimulation{<:FluidSolver, <:FullPICSimulation},
        t_frac::Real = 1.0;
        mode::Symbol = :buffer,
    )
    _sync_fluid_to_fullpic_particles!(
        sim.primary, sim.secondary, sim.adapter_state, sim.snapshot,
        sim.unit_bridge, sim.config, Float64(t_frac), mode,
    )
    return sim
end

# ------------------------------------------------------------------------------
# CFL & Full-PIC Time Substep
# ------------------------------------------------------------------------------

function compute_kinetic_dt(
        sim::CoupledSimulation{<:FluidSolver, ImplicitPICSimulation},
    )::Float64
    return calc_implicit_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function compute_kinetic_dt(
        sim::CoupledSimulation{<:FluidSolver, ExplicitPICSimulation},
    )::Float64
    return explicit_cfl_dt(sim.secondary) * sim.unit_bridge.inv_t
end

function _pin_fullpic_stage_B!(
        mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        pgrid::PICGrid,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        has_pic_b0::Bool,
        b0_mf::AMReX.JlMultiFab,
    ) where {Eq <: FullPICPrimaryEq}
    nlev = n_levels(fluid.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[lev + 1]
    src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
    cs = pgrid.cell_status[lev + 1]
    plo = AMReX.prob_lo(fluid.grid, lev)
    dx = AMReX.cell_size(fluid.grid, lev)
    phys = fluid.phys
    has_fb0 = has_b0(phys)
    s_B = bridge.s_B

    if fluid.grid.is_gpu
        _gpu_copy_fluid_B_to_fullpic!(
            mf, src_u1, src_u0, cs, b0_mf, fluid, lev,
            s_B, t_frac, has_snap, has_fb0, has_pic_b0, false, cfg.sponge_rate,
        )
    else
        AMReX.each_fab(mf) do mfi, vbx, dst_B
            rx, ry, rz = AMReX.bounds(vbx)
            u1_arr = AMReX.array4(src_u1, mfi)
            u0_arr = AMReX.array4(src_u0, mfi)
            cs_arr = AMReX.iarray4(cs, mfi)
            b0_arr = AMReX.array4(b0_mf, mfi)
            _copy_fluid_B_fullpic_fab!(
                dst_B, u1_arr, u0_arr, cs_arr, b0_arr,
                rx, ry, rz, plo, dx, phys, Eq,
                s_B, t_frac, has_snap, has_fb0, has_pic_b0, false, cfg.sponge_rate,
            )
        end
    end
    AMReX.fill_boundary!(mf, AMReX.geometry(pgrid, lev))
    return nothing
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:FluidSolver, ImplicitPICSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    fluid = sim.primary
    pic = sim.secondary
    snap = sim.snapshot
    bridge = sim.unit_bridge
    cfg = sim.config
    state = sim.adapter_state
    dt_k = Float64(dt_kin)
    active_only = !isempty(sim.region.shapes)

    if !active_only
        step_implicit_pic!(pic, dt_k)
        return sim
    end

    nlev = n_levels(pic.grid)
    _ensure_fullpic_boundary_E!(state, pic.grid, nlev)

    t_start_sub = pic.time
    theta = pic.solver_cfg.theta
    span = snap.valid ? (snap.t1 - snap.t0) : 0.0
    sub_span = span > 1.0e-30 ? (dt_k * bridge.inv_t) / span : 1.0
    macro_frac_theta = clamp(Float64(t_frac) - (1.0 - theta) * sub_span, 0.0, 1.0)
    has_pic_b0 = pic.b0 !== nothing

    for lev in 0:(nlev - 1)
        _copy_fluid_E_to_node_mf!(
            state.boundary_E_theta[lev + 1], fluid, pic.grid, snap, bridge, cfg,
            lev, macro_frac_theta, true,
        )
        apply_node_E_bc!(
            pic.grid, lev, state.boundary_E_theta[lev + 1], pic.field_bc;
            clamp_lev_boundary = (lev == 0),
        )
    end

    pin_cb = (psim, mf, lev, t_abs, kind) -> begin
        frac = clamp((t_abs - t_start_sub) / max(dt_k, 1.0e-30), 0.0, 1.0)
        m_frac = snap.valid && cfg.time_interp_mhd ?
            clamp(Float64(t_frac) - (1.0 - frac) * sub_span, 0.0, 1.0) : 1.0
        if kind === :B
            b0_mf = has_pic_b0 ? psim.b0.center_B0[lev + 1] : mf
            _pin_fullpic_stage_B!(mf, fluid, psim.grid, snap, bridge, cfg, lev, m_frac, has_pic_b0, b0_mf)
        elseif kind === :E
            _copy_fluid_E_to_node_mf!(mf, fluid, psim.grid, snap, bridge, cfg, lev, m_frac, false)
        end
        return nothing
    end

    step_implicit_pic!(
        pic, dt_k;
        active_only = true,
        boundary_E_theta = state.boundary_E_theta,
        boundary_pin_cb = pin_cb,
    )
    return sim
end

function advance_kinetic_substep!(
        sim::CoupledSimulation{<:FluidSolver, ExplicitPICSimulation},
        dt_kin::Real,
        t_frac::Real = 1.0,
    )
    fluid = sim.primary
    pic = sim.secondary
    snap = sim.snapshot
    bridge = sim.unit_bridge
    cfg = sim.config
    dt_k = Float64(dt_kin)

    if isempty(sim.region.shapes)
        step_explicit_pic!(pic, dt_k)
        return sim
    end

    t_start_sub = pic.time
    span = snap.valid ? (snap.t1 - snap.t0) : 0.0
    sub_span = span > 1.0e-30 ? (dt_k * bridge.inv_t) / span : 1.0
    has_pic_b0 = pic.b0 !== nothing

    pin_cb = (psim, mf, lev, t_abs, kind) -> begin
        frac = clamp((t_abs - t_start_sub) / max(dt_k, 1.0e-30), 0.0, 1.0)
        m_frac = snap.valid && cfg.time_interp_mhd ?
            clamp(Float64(t_frac) - (1.0 - frac) * sub_span, 0.0, 1.0) : 1.0
        if kind === :B
            b0_mf = has_pic_b0 ? psim.b0.center_B0[lev + 1] : mf
            _pin_fullpic_stage_B!(mf, fluid, psim.grid, snap, bridge, cfg, lev, m_frac, has_pic_b0, b0_mf)
        elseif kind === :E
            _copy_fluid_E_to_node_mf!(mf, fluid, psim.grid, snap, bridge, cfg, lev, m_frac, false)
        end
        return nothing
    end

    step_explicit_pic!(pic, dt_k; boundary_pin_cb = pin_cb)
    return sim
end

# ------------------------------------------------------------------------------
# Full-PIC -> Fluid Feedback (No Electron Fluid Double-Counting)
# ------------------------------------------------------------------------------

function _inject_fullpic_mhd_level!(
        dst_u, cs, cB, b0_mf, w_mf, pic::FullPICSimulation, lev::Int,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq}, k_hi::Int, avg_w::Float64,
        alpha::Float64, bridge::UnitBridge,
        has_fluid_b0::Bool, has_pic_b0::Bool, has_blend::Bool,
    ) where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}, Phys}
    nspec = length(pic.species)
    inv_rho = bridge.inv_rho
    inv_v = bridge.inv_v
    inv_P = bridge.inv_P
    inv_B = bridge.inv_B
    inv_m = inv_rho * inv_v

    AMReX.each_fab(dst_u) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs, mfi)
        pic_b = AMReX.array4(cB, mfi)
        b0_arr = AMReX.array4(b0_mf, mfi)
        w_arr = AMReX.array4(w_mf, mfi)

        @inbounds for k in rz, j in ry, i in rx
            st = cs_arr[i, j, k, 1]
            (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue

            rho_t = 0.0; mx_t = 0.0; my_t = 0.0; mz_t = 0.0
            sxx = 0.0; syy = 0.0; szz = 0.0
            sxy = 0.0; sxz = 0.0; syz = 0.0
            pe_sum = 0.0

            for s in 1:nspec
                sp = pic.species[s]
                sp.config.is_neutral && continue
                sp_m = AMReX.array4(pic.node_plasma[s][lev + 1], mfi)
                rs, mxs, mys, mzs, pxxs, pyys, pzzs, pxys, pxzs, pyzs =
                    _pic_cell_moments_single(sp_m, i, j, k, k_hi, avg_w)
                rs > 1.0e-20 || continue
                inv_rs = inv(rs)
                rho_t += rs; mx_t += mxs; my_t += mys; mz_t += mzs
                sxx += pxxs + mxs * mxs * inv_rs
                syy += pyys + mys * mys * inv_rs
                szz += pzzs + mzs * mzs * inv_rs
                sxy += pxys + mxs * mys * inv_rs
                sxz += pxzs + mxs * mzs * inv_rs
                syz += pyzs + mys * mzs * inv_rs
                if sp.config.charge < 0.0
                    pe_sum += (pxxs + pyys + pzzs) / 3.0
                end
            end

            rho_t > 1.0e-12 || continue
            inv_rt = inv(rho_t)
            pxx_p = max(0.0, sxx - mx_t * mx_t * inv_rt)
            pyy_p = max(0.0, syy - my_t * my_t * inv_rt)
            pzz_p = max(0.0, szz - mz_t * mz_t * inv_rt)
            pxy_p = sxy - mx_t * my_t * inv_rt
            pxz_p = sxz - mx_t * mz_t * inv_rt
            pyz_p = syz - my_t * mz_t * inv_rt

            p_tot_p = (pxx_p + pyy_p + pzz_p) / 3.0
            p_ion_or_tot = use_pe(Eq) ? max(0.0, p_tot_p - pe_sum) : p_tot_p
            pe_p = use_pe(Eq) ? pe_sum : 0.0

            b0p1 = has_pic_b0 ? b0_arr[i, j, k, 1] : 0.0
            b0p2 = has_pic_b0 ? b0_arr[i, j, k, 2] : 0.0
            b0p3 = has_pic_b0 ? b0_arr[i, j, k, 3] : 0.0
            bx_tot_p = pic_b[i, j, k, 1] + b0p1
            by_tot_p = pic_b[i, j, k, 2] + b0p2
            bz_tot_p = pic_b[i, j, k, 3] + b0p3

            p_par_p = p_ion_or_tot
            if use_aniso(Eq)
                b2 = bx_tot_p * bx_tot_p + by_tot_p * by_tot_p + bz_tot_p * bz_tot_p
                if b2 > 1.0e-24
                    inv_b2 = inv(b2)
                    p_par_p = (
                        bx_tot_p * bx_tot_p * pxx_p + by_tot_p * by_tot_p * pyy_p + bz_tot_p * bz_tot_p * pzz_p +
                            2.0 * (bx_tot_p * by_tot_p * pxy_p + bx_tot_p * bz_tot_p * pxz_p + by_tot_p * bz_tot_p * pyz_p)
                    ) * inv_b2
                end
            end

            b0f = has_fluid_b0 ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
            eff_alpha = has_blend ? alpha * w_arr[i, j, k, 1] : alpha
            eff_alpha > 0.0 || continue

            _write_fluid_feedback_cell!(
                u_arr, i, j, k,
                rho_t * inv_rho, mx_t * inv_m, my_t * inv_m, mz_t * inv_m,
                bx_tot_p * inv_B - b0f[1], by_tot_p * inv_B - b0f[2], bz_tot_p * inv_B - b0f[3],
                p_ion_or_tot * inv_P, p_par_p * inv_P, pe_p * inv_P,
                eff_alpha, Eq,
            )
        end
    end
    return nothing
end

@inline function _write_multifluid_species!(
        u_arr, i::Int, j::Int, k::Int, f::Int,
        rho::T, mx::T, my::T, mz::T,
        pxx::T, pyy::T, pzz::T,
        pxy::T, pxz::T, pyz::T,
        p_par::T, eff_alpha::T, ::Type{FiveMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = FiveMomentEq{NF}
    _ = pxy, pxz, pyz, p_par
    om = one(T) - eff_alpha
    pmin = T(1.0e-12)
    p_iso = max(pmin, (pxx + pyy + pzz) / T(3))
    @inbounds begin
        u_arr[i, j, k, iFluidRho(Eq, f)] = om * T(u_arr[i, j, k, iFluidRho(Eq, f)]) + eff_alpha * rho
        u_arr[i, j, k, iFluidMx(Eq, f)] = om * T(u_arr[i, j, k, iFluidMx(Eq, f)]) + eff_alpha * mx
        u_arr[i, j, k, iFluidMy(Eq, f)] = om * T(u_arr[i, j, k, iFluidMy(Eq, f)]) + eff_alpha * my
        u_arr[i, j, k, iFluidMz(Eq, f)] = om * T(u_arr[i, j, k, iFluidMz(Eq, f)]) + eff_alpha * mz
        u_arr[i, j, k, iFluidP(Eq, f)] = om * T(u_arr[i, j, k, iFluidP(Eq, f)]) + eff_alpha * p_iso
    end
    return nothing
end

@inline function _write_multifluid_species!(
        u_arr, i::Int, j::Int, k::Int, f::Int,
        rho::T, mx::T, my::T, mz::T,
        pxx::T, pyy::T, pzz::T,
        pxy::T, pxz::T, pyz::T,
        p_par::T, eff_alpha::T, ::Type{SixMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = SixMomentEq{NF}
    _ = pxy, pxz, pyz
    om = one(T) - eff_alpha
    pmin = T(1.0e-12)
    p_iso = max(pmin, (pxx + pyy + pzz) / T(3))
    @inbounds begin
        u_arr[i, j, k, iFluidRho(Eq, f)] = om * T(u_arr[i, j, k, iFluidRho(Eq, f)]) + eff_alpha * rho
        u_arr[i, j, k, iFluidMx(Eq, f)] = om * T(u_arr[i, j, k, iFluidMx(Eq, f)]) + eff_alpha * mx
        u_arr[i, j, k, iFluidMy(Eq, f)] = om * T(u_arr[i, j, k, iFluidMy(Eq, f)]) + eff_alpha * my
        u_arr[i, j, k, iFluidMz(Eq, f)] = om * T(u_arr[i, j, k, iFluidMz(Eq, f)]) + eff_alpha * mz
        u_arr[i, j, k, iFluidP(Eq, f)] = om * T(u_arr[i, j, k, iFluidP(Eq, f)]) + eff_alpha * p_iso
        u_arr[i, j, k, iFluidPpar(Eq, f)] = om * T(u_arr[i, j, k, iFluidPpar(Eq, f)]) + eff_alpha * max(pmin, p_par)
    end
    return nothing
end

@inline function _write_multifluid_species!(
        u_arr, i::Int, j::Int, k::Int, f::Int,
        rho::T, mx::T, my::T, mz::T,
        pxx::T, pyy::T, pzz::T,
        pxy::T, pxz::T, pyz::T,
        p_par::T, eff_alpha::T, ::Type{TenMomentEq{NF}},
    ) where {T <: AbstractFloat, NF}
    Eq = TenMomentEq{NF}
    _ = p_par
    om = one(T) - eff_alpha
    pmin = T(1.0e-12)
    @inbounds begin
        u_arr[i, j, k, iFluidRho(Eq, f)] = om * T(u_arr[i, j, k, iFluidRho(Eq, f)]) + eff_alpha * rho
        u_arr[i, j, k, iFluidMx(Eq, f)] = om * T(u_arr[i, j, k, iFluidMx(Eq, f)]) + eff_alpha * mx
        u_arr[i, j, k, iFluidMy(Eq, f)] = om * T(u_arr[i, j, k, iFluidMy(Eq, f)]) + eff_alpha * my
        u_arr[i, j, k, iFluidMz(Eq, f)] = om * T(u_arr[i, j, k, iFluidMz(Eq, f)]) + eff_alpha * mz
        u_arr[i, j, k, iFluidPxx(Eq, f)] = om * T(u_arr[i, j, k, iFluidPxx(Eq, f)]) + eff_alpha * max(pmin, pxx)
        u_arr[i, j, k, iFluidPxy(Eq, f)] = om * T(u_arr[i, j, k, iFluidPxy(Eq, f)]) + eff_alpha * pxy
        u_arr[i, j, k, iFluidPxz(Eq, f)] = om * T(u_arr[i, j, k, iFluidPxz(Eq, f)]) + eff_alpha * pxz
        u_arr[i, j, k, iFluidPyy(Eq, f)] = om * T(u_arr[i, j, k, iFluidPyy(Eq, f)]) + eff_alpha * max(pmin, pyy)
        u_arr[i, j, k, iFluidPyz(Eq, f)] = om * T(u_arr[i, j, k, iFluidPyz(Eq, f)]) + eff_alpha * pyz
        u_arr[i, j, k, iFluidPzz(Eq, f)] = om * T(u_arr[i, j, k, iFluidPzz(Eq, f)]) + eff_alpha * max(pmin, pzz)
    end
    return nothing
end

function _inject_fullpic_multifluid_level!(
        dst_u, cs, cB, b0_mf, nE, w_mf, pic::FullPICSimulation,
        state::MhdFullPicAdapterState, lev::Int,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, phys::Phys,
        ::Type{Eq}, k_hi::Int, avg_w::Float64,
        alpha::Float64, bridge::UnitBridge,
        has_fluid_b0::Bool, has_pic_b0::Bool, has_blend::Bool,
    ) where {Eq <: MultiFluidEMEq, Phys}
    nf = _multifluid_nf(Eq)
    nspec = length(pic.species)
    s2f = state.species_to_fluid
    inv_rho = bridge.inv_rho
    inv_v = bridge.inv_v
    inv_P = bridge.inv_P
    inv_B = bridge.inv_B
    inv_E = bridge.inv_E
    inv_m = inv_rho * inv_v

    AMReX.each_fab(dst_u) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs, mfi)
        pic_b = AMReX.array4(cB, mfi)
        b0_arr = AMReX.array4(b0_mf, mfi)
        pic_e = AMReX.array4(nE, mfi)
        w_arr = AMReX.array4(w_mf, mfi)

        @inbounds for k in rz, j in ry, i in rx
            st = cs_arr[i, j, k, 1]
            (Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)) || continue

            eff_alpha = has_blend ? alpha * w_arr[i, j, k, 1] : alpha
            eff_alpha > 0.0 || continue
            om = 1.0 - eff_alpha

            b0p1 = has_pic_b0 ? b0_arr[i, j, k, 1] : 0.0
            b0p2 = has_pic_b0 ? b0_arr[i, j, k, 2] : 0.0
            b0p3 = has_pic_b0 ? b0_arr[i, j, k, 3] : 0.0
            bx_p = pic_b[i, j, k, 1] + b0p1
            by_p = pic_b[i, j, k, 2] + b0p2
            bz_p = pic_b[i, j, k, 3] + b0p3
            b2 = bx_p * bx_p + by_p * by_p + bz_p * bz_p
            b0f = has_fluid_b0 ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)

            ex_s = 0.0; ey_s = 0.0; ez_s = 0.0
            for dk in 0:k_hi, dj in 0:1, di in 0:1
                ex_s += pic_e[i + di, j + dj, k + dk, 1]
                ey_s += pic_e[i + di, j + dj, k + dk, 2]
                ez_s += pic_e[i + di, j + dj, k + dk, 3]
            end

            u_arr[i, j, k, iBx(Eq)] = om * u_arr[i, j, k, iBx(Eq)] + eff_alpha * (bx_p * inv_B - b0f[1])
            u_arr[i, j, k, iBy(Eq)] = om * u_arr[i, j, k, iBy(Eq)] + eff_alpha * (by_p * inv_B - b0f[2])
            u_arr[i, j, k, iBz(Eq)] = om * u_arr[i, j, k, iBz(Eq)] + eff_alpha * (bz_p * inv_B - b0f[3])
            u_arr[i, j, k, iEx(Eq)] = om * u_arr[i, j, k, iEx(Eq)] + eff_alpha * ((ex_s * avg_w) * inv_E)
            u_arr[i, j, k, iEy(Eq)] = om * u_arr[i, j, k, iEy(Eq)] + eff_alpha * ((ey_s * avg_w) * inv_E)
            u_arr[i, j, k, iEz(Eq)] = om * u_arr[i, j, k, iEz(Eq)] + eff_alpha * ((ez_s * avg_w) * inv_E)

            for f in 1:nf
                rho_f = 0.0; mx_f = 0.0; my_f = 0.0; mz_f = 0.0
                sxx = 0.0; syy = 0.0; szz = 0.0
                sxy = 0.0; sxz = 0.0; syz = 0.0
                for s in 1:nspec
                    s2f[s] == f || continue
                    pic.species[s].config.is_neutral && continue
                    sp_m = AMReX.array4(pic.node_plasma[s][lev + 1], mfi)
                    rs, mxs, mys, mzs, pxxs, pyys, pzzs, pxys, pxzs, pyzs =
                        _pic_cell_moments_single(sp_m, i, j, k, k_hi, avg_w)
                    rs > 1.0e-20 || continue
                    inv_rs = inv(rs)
                    rho_f += rs; mx_f += mxs; my_f += mys; mz_f += mzs
                    sxx += pxxs + mxs * mxs * inv_rs
                    syy += pyys + mys * mys * inv_rs
                    szz += pzzs + mzs * mzs * inv_rs
                    sxy += pxys + mxs * mys * inv_rs
                    sxz += pxzs + mxs * mzs * inv_rs
                    syz += pyzs + mys * mzs * inv_rs
                end
                rho_f > 1.0e-12 || continue
                inv_rf = inv(rho_f)
                pxx_p = max(0.0, sxx - mx_f * mx_f * inv_rf)
                pyy_p = max(0.0, syy - my_f * my_f * inv_rf)
                pzz_p = max(0.0, szz - mz_f * mz_f * inv_rf)
                pxy_p = sxy - mx_f * my_f * inv_rf
                pxz_p = sxz - mx_f * mz_f * inv_rf
                pyz_p = syz - my_f * mz_f * inv_rf
                p_par_p = (pxx_p + pyy_p + pzz_p) / 3.0
                if b2 > 1.0e-24
                    inv_b2 = inv(b2)
                    p_par_p = (
                        bx_p * bx_p * pxx_p + by_p * by_p * pyy_p + bz_p * bz_p * pzz_p +
                            2.0 * (bx_p * by_p * pxy_p + bx_p * bz_p * pxz_p + by_p * bz_p * pyz_p)
                    ) * inv_b2
                end
                _write_multifluid_species!(
                    u_arr, i, j, k, f,
                    rho_f * inv_rho, mx_f * inv_m, my_f * inv_m, mz_f * inv_m,
                    pxx_p * inv_P, pyy_p * inv_P, pzz_p * inv_P,
                    pxy_p * inv_P, pxz_p * inv_P, pyz_p * inv_P,
                    p_par_p * inv_P, eff_alpha, Eq,
                )
            end
        end
    end
    return nothing
end

function sync_kinetic_to_fluid!(
        sim::CoupledSimulation{<:FluidSolver{Eq}, <:FullPICSimulation};
        alpha::Real = sim.config.feedback_alpha,
    ) where {Eq <: FullPICPrimaryEq}
    @timeit sim.timer "sync_pic_to_fluid!" begin
        fluid = sim.primary
        pic = sim.secondary
        fgrid = fluid.grid
        pgrid = pic.grid
        nlev = n_levels(fgrid)
        k_hi = pgrid.is_fake_2d ? 0 : 1
        avg_w = pgrid.is_fake_2d ? 0.25 : 0.125
        alpha_f = Float64(alpha)
        has_blend = sim.config.blend_width > 0.0 && length(sim.sdf_weights) == nlev

        for lev in active_coupling_levels(fgrid, sim.config)
            dst_u = fluid.state_new[lev + 1]
            cs = pgrid.cell_status[lev + 1]
            cB = pic.center_B[lev + 1]
            w_mf = has_blend ? sim.sdf_weights[lev + 1] : cB
            has_pic_b0 = pic.b0 !== nothing
            b0_mf = has_pic_b0 ? pic.b0.center_B0[lev + 1] : cB
            plo = AMReX.prob_lo(fgrid, lev)
            dx = AMReX.cell_size(fgrid, lev)

            if fgrid.is_gpu
                if Eq <: MultiFluidEMEq
                    _gpu_inject_fullpic_multifluid_to_fluid!(
                        dst_u, cs, cB, b0_mf, pic.node_E[lev + 1], w_mf, pic, fluid,
                        sim.adapter_state, lev, k_hi, avg_w, alpha_f, sim.unit_bridge,
                        has_b0(fluid.phys), has_pic_b0, has_blend,
                    )
                else
                    _gpu_inject_fullpic_mhd_to_fluid!(
                        dst_u, cs, cB, b0_mf, w_mf, pic, fluid, lev,
                        k_hi, avg_w, alpha_f, sim.unit_bridge,
                        has_b0(fluid.phys), has_pic_b0, has_blend,
                    )
                end
            elseif Eq <: MultiFluidEMEq
                _inject_fullpic_multifluid_level!(
                    dst_u, cs, cB, b0_mf, pic.node_E[lev + 1], w_mf, pic,
                    sim.adapter_state, lev, plo, dx, fluid.phys, Eq, k_hi, avg_w,
                    alpha_f, sim.unit_bridge, has_b0(fluid.phys), has_pic_b0, has_blend,
                )
            else
                _inject_fullpic_mhd_level!(
                    dst_u, cs, cB, b0_mf, w_mf, pic, lev,
                    plo, dx, fluid.phys, Eq, k_hi, avg_w,
                    alpha_f, sim.unit_bridge, has_b0(fluid.phys), has_pic_b0, has_blend,
                )
            end
        end

        average_down!(fluid)
        fill_ghost_cells!(fluid, fluid.time)
    end
    return sim
end

# ------------------------------------------------------------------------------
# AMR Regridding for Full-PIC
# ------------------------------------------------------------------------------

function _snapshot_node_mfs(mfs::Vector{AMReX.JlMultiFabAllocated})
    out = Vector{AMReX.JlMultiFabAllocated}(undef, length(mfs))
    for i in eachindex(mfs)
        src = mfs[i]
        nc = Int(AMReX.n_comp(src))
        ng = Int(AMReX.n_grow(src))
        dst = AMReX.MultiFab(AMReX.box_array(src), AMReX.dmap(src), nc, ng)
        AMReX.copy_from!(dst, src, 0, 0, nc, ng)
        out[i] = dst
    end
    return out
end

function _restore_active_node_mfs!(
        dst_mfs::Vector{AMReX.JlMultiFabAllocated},
        old_mfs::Vector{AMReX.JlMultiFabAllocated},
        old_geoms::Vector{AMReX.JlGeometryAllocated},
        pgrid::PICGrid,
        ncomp::Int,
    )
    nlev = n_levels(pgrid)
    old_nlev = length(old_mfs)
    for lev in 0:(nlev - 1)
        new_geom = AMReX.geometry(pgrid, lev)
        if lev == 0 && old_nlev >= 1
            AMReX.parallel_copy_from!(dst_mfs[1], old_mfs[1], 0, 0, ncomp, 0, 0, new_geom)
        elseif lev < old_nlev
            rr = Int32.(AMReX.ref_ratio_tuple(pgrid.amr, lev - 1))
            AMReX.fill_patch_two_levels!(
                dst_mfs[lev + 1], 0.0,
                old_mfs[lev], old_mfs[lev + 1],
                0, 0, ncomp,
                old_geoms[lev], new_geom, rr, AMReX.NodeBilinear,
            )
        elseif old_nlev >= 1
            rr = Int32.(AMReX.ref_ratio_tuple(pgrid.amr, lev - 1))
            AMReX.interp_from_coarse_to_fine!(
                dst_mfs[lev], dst_mfs[lev + 1], 0, ncomp,
                rr, AMReX.geometry(pgrid, lev - 1), new_geom, AMReX.NodeBilinear,
            )
            AMReX.fill_boundary!(dst_mfs[lev + 1], new_geom)
        end
    end
    return nothing
end

function regrid_secondary!(
        sim::CoupledSimulation{<:FluidSolver, <:FullPICSimulation},
        time::Real = sim.time,
    )
    _ = time
    pic = sim.secondary
    fluid = sim.primary
    cfg = sim.config
    preserve = cfg.preserve_kinetic_on_regrid
    old_cB = preserve ? _snapshot_cell_mfs(pic.center_B) : AMReX.JlMultiFabAllocated[]
    old_nE = preserve ? _snapshot_node_mfs(pic.node_E) : AMReX.JlMultiFabAllocated[]
    old_geoms = preserve ? copy(pic.grid.geoms) : AMReX.JlGeometryAllocated[]

    rebuild_status_masks!(pic.grid)
    reallocate_fields!(pic)
    empty!(sim.adapter_state.boundary_E_theta)

    levs = active_coupling_levels(fluid.grid, cfg)
    mark_coupling_region!(fluid.grid.cell_status, pic.grid.cell_status, fluid.grid, sim.region; levels = levs)
    _mark_pic_node_region!(pic.grid, sim.region; levels = levs)

    if preserve && !isempty(old_cB)
        _restore_active_cell_mfs!(pic.center_B, old_cB, old_geoms, pic.grid, 3)
        _restore_active_node_mfs!(pic.node_E, old_nE, old_geoms, pic.grid, 3)
        for lev in 0:(n_levels(pic.grid) - 1)
            apply_center_B_bc!(pic.grid, lev, pic.center_B[lev + 1], pic.field_bc; clamp_lev_boundary = (lev == 0))
            average_center_to_node!(pic.center_B[lev + 1], pic.node_B[lev + 1]; is_fake_2d = pic.grid.is_fake_2d)
            apply_node_B_bc!(pic, lev, pic.node_B[lev + 1]; clamp_lev_boundary = (lev == 0))
            apply_node_E_bc!(pic.grid, lev, pic.node_E[lev + 1], pic.field_bc; clamp_lev_boundary = (lev == 0))
        end
    end

    for sp in pic.species
        empty!(sp.backups)
        AMReX.redistribute!(sp.pc)
    end

    if cfg.prune_exterior_particles
        _sync_fluid_to_fullpic_particles!(
            fluid, pic, sim.adapter_state, sim.snapshot, sim.unit_bridge, cfg, 1.0, :newly_active,
        )
    end

    if pic isa ImplicitPICSimulation
        sum_implicit_species_moments!(pic)
    else
        sum_explicit_species_moments!(pic)
    end

    _sync_fluid_to_fullpic_fields_core!(
        fluid, pic, sim.adapter_state, sim.snapshot, sim.unit_bridge, cfg, sim.timer, 1.0, !preserve,
    )
    return sim
end
