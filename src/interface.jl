"""
    AbstractSharedGridCoupling <: AbstractCoupledSimulation

Abstract supertype for multi-solver plasma simulations sharing a single `AMReX.AmrCore`
mesh hierarchy (e.g. MHD–HybridPIC, MHD–ImplicitPIC, MHD–ExplicitPIC, Fluid–Vlasov,
or Fluid–Hermite).

Concrete subtypes should expose a `region::CouplingRegion` field (or specialize
[`coupling_region`](@ref)) and a `timer::TimerOutput` field, and implement
`LingXiaoBase.primary_solver` and `LingXiaoBase.secondary_solver`.
"""
abstract type AbstractSharedGridCoupling <: AbstractCoupledSimulation end

"""
    CouplingRegion(shapes = (); buffer_width::Real = 0.0, blend_width::Real = 0.0)

Concrete-typed geometric specification of an embedded solver region, its surrounding
transition buffer shell of width `buffer_width`, and an optional interior \$C^1\$ cosine SDF
blending shell of width `blend_width` (`0.0` = sharp active indicator).

Heterogeneous shape collections are normalized into a concrete `Tuple` of
`AbstractGeoShape`s so cell-marking kernels specialize statically at compile time with
zero heap allocations.
"""
struct CouplingRegion{S <: Tuple{Vararg{AbstractGeoShape}}}
    shapes::S
    buffer_width::Float64
    blend_width::Float64
end

function CouplingRegion(; buffer_width::Real = 0.0, blend_width::Real = 0.0)
    return CouplingRegion{Tuple{}}((), Float64(buffer_width), Float64(blend_width))
end

function CouplingRegion(
        shapes::Tuple{Vararg{AbstractGeoShape}};
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
    )
    return CouplingRegion{typeof(shapes)}(shapes, Float64(buffer_width), Float64(blend_width))
end

function CouplingRegion(
        shapes::AbstractVector{<:AbstractGeoShape};
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
    )
    tup = Tuple(shapes)
    return CouplingRegion{typeof(tup)}(tup, Float64(buffer_width), Float64(blend_width))
end

function CouplingRegion(
        shape::AbstractGeoShape;
        buffer_width::Real = 0.0,
        blend_width::Real = 0.0,
    )
    tup = (shape,)
    return CouplingRegion{typeof(tup)}(tup, Float64(buffer_width), Float64(blend_width))
end

"""
    coupling_region(sim::AbstractSharedGridCoupling) -> CouplingRegion

Return the [`CouplingRegion`](@ref) describing the active/buffer coupling geometry of `sim`.
"""
@inline coupling_region(sim::AbstractSharedGridCoupling) = sim.region

"""
    verify_shared_grid(g1::AbstractAMReXGrid, g2::AbstractAMReXGrid) -> Bool

Verify that `g1` and `g2` wrap the identical underlying `AMReX.JlAmrCoreAllocated`
hierarchy (`amr_core(g1) === amr_core(g2)`), throwing an `ArgumentError` otherwise.
"""
function verify_shared_grid(g1::AbstractAMReXGrid, g2::AbstractAMReXGrid)::Bool
    amr_core(g1) === amr_core(g2) || throw(
        ArgumentError(
            "Shared-grid coupling requires identical AMReX.AmrCore hierarchies (got distinct AmrCore instances)."
        )
    )
    return true
end

"""
    shared_amr(sim::AbstractSharedGridCoupling) -> AMReX.JlAmrCoreAllocated

Return the shared `AMReX.JlAmrCoreAllocated` hierarchy backing `sim`.
"""
@inline shared_amr(sim::AbstractSharedGridCoupling) = amr_core(grid(sim))

"""
    active_coupling_levels(g::AbstractAMReXGrid, cfg::CouplingConfig) -> UnitRange{Int}

Return the 0-based AMR level range coupled under `cfg.coupling_levels` (`:all` or `:finest`).
"""
@inline function active_coupling_levels(g::AbstractAMReXGrid, cfg::CouplingConfig)::UnitRange{Int}
    nlev = n_levels(g)
    if cfg.coupling_levels === :finest
        flev = nlev - 1
        return flev:flev
    end
    lo = min(cfg.min_coupling_level, nlev - 1)
    return lo:(nlev - 1)
end

"""
    mark_coupling_region!(primary_cs, [secondary_cs,] g::AbstractAMReXGrid, region::CouplingRegion;
                          active_bit=Bit.iKineticActive_, buffer_bit=Bit.iKineticBuffer_)

Mark `active_bit` and `buffer_bit` across all AMR levels of `primary_cs` for `region`.
When `secondary_cs` is also supplied, copies only those two bits into `secondary_cs` via
`LingXiaoBase.sync_region_bits!`, preserving all solver-owned status bits and avoiding
redundant geometry evaluations.
"""
function mark_coupling_region!(
        cs::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion;
        active_bit::Integer = Bit.iKineticActive_,
        buffer_bit::Integer = Bit.iKineticBuffer_,
        levels::AbstractVector{Int} = 0:(n_levels(g) - 1),
    )
    ndim = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : ndim_spatial(g)
    ab = Int32(active_bit)
    bb = Int32(buffer_bit)
    for lev in 0:(n_levels(g) - 1)
        shs = (lev in levels) ? region.shapes : ()
        mark_region_bits!(
            cs[lev + 1], AMReX.geometry(g, lev), shs;
            buffer_width = region.buffer_width,
            ndim = ndim,
            active_bit = ab,
            buffer_bit = bb,
        )
    end
    return cs
end

function mark_coupling_region!(
        primary_cs::AbstractVector{<:AMReX.JliMultiFab},
        secondary_cs::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion;
        active_bit::Integer = Bit.iKineticActive_,
        buffer_bit::Integer = Bit.iKineticBuffer_,
        levels::AbstractVector{Int} = 0:(n_levels(g) - 1),
    )
    mark_coupling_region!(
        primary_cs, g, region;
        active_bit = active_bit, buffer_bit = buffer_bit, levels = levels,
    )
    mask = (Int32(1) << active_bit) | (Int32(1) << buffer_bit)
    sync_region_bits!(secondary_cs, primary_cs, g; mask = mask)
    return primary_cs
end

@inline _union_sdf(::Tuple{}, x::Float64, y::Float64, z::Float64, ::Int)::Float64 = Inf
@inline function _union_sdf(shapes::Tuple, x::Float64, y::Float64, z::Float64, ndim::Int)::Float64
    d1 = Float64(signed_distance(shapes[1], x, y, z, ndim))
    return min(d1, _union_sdf(Base.tail(shapes), x, y, z, ndim))
end

function _fill_sdf_weights_fab!(
        w_arr, rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        ndim::Int, shapes::Tuple, bw::Float64,
    )
    if isempty(shapes)
        @inbounds for k in rz, j in ry, i in rx
            w_arr[i, j, k, 1] = 0.0
        end
        return nothing
    end
    has_blend = bw > 0.0
    inv_bw = has_blend ? inv(bw) : 0.0
    @inbounds for k in rz, j in ry, i in rx
        xc, yc, zc = cell_center(plo, dx, i, j, k)
        d = _union_sdf(shapes, xc, yc, zc, ndim)
        if !has_blend
            w_arr[i, j, k, 1] = d <= 0.0 ? 1.0 : 0.0
        elseif d >= 0.0
            w_arr[i, j, k, 1] = 0.0
        elseif d <= -bw
            w_arr[i, j, k, 1] = 1.0
        else
            w_arr[i, j, k, 1] = 0.5 * (1.0 - cos(π * (-d * inv_bw)))
        end
    end
    return nothing
end

"""
    compute_sdf_weights!(weights_mfs, g::AbstractAMReXGrid, region::CouplingRegion)

Populate per-level scalar weight `MultiFab`s `weights_mfs` with smooth \$C^1\$ cosine SDF
weights (`0.0` outside active region, `1.0` deep inside, smooth ramp across `region.blend_width`).
"""
function compute_sdf_weights!(
        weights_mfs::AbstractVector{<:AMReX.JlMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion,
    )
    if _is_gpu_grid(g)
        _gpu_compute_sdf_weights!(weights_mfs, g, region)
        return weights_mfs
    end
    ndim = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : ndim_spatial(g)
    bw = region.blend_width
    shapes = region.shapes
    nlev = min(length(weights_mfs), n_levels(g))
    for lev in 0:(nlev - 1)
        plo = AMReX.prob_lo(g, lev)
        dx = AMReX.cell_size(g, lev)
        AMReX.each_fab(weights_mfs[lev + 1]) do _, vbx, w_arr
            rx, ry, rz = AMReX.bounds(vbx)
            _fill_sdf_weights_fab!(w_arr, rx, ry, rz, plo, dx, ndim, shapes, bw)
        end
    end
    return weights_mfs
end

# ------------------------------------------------------------------------------
# Generic 6-Hook Shared-Grid Coupling Protocol & CoupledSimulation Container
# ------------------------------------------------------------------------------

"""
    sync_fluid_to_kinetic_fields!(sim, t_frac = 1.0; overwrite_all = false)

Push primary fluid fields (at normalized substep time `t_frac ∈ [0, 1]` between `t^n` and
`t^{n+1}`) onto the secondary kinetic solver's exterior/buffer cells (or everywhere when
`overwrite_all = true`), applying `unit_bridge(sim)`.
"""
function sync_fluid_to_kinetic_fields! end

"""
    sync_fluid_to_kinetic_state!(sim, t_frac = 1.0; mode = :buffer)

Seed (`mode === :init`) or replenish (`mode === :buffer`) secondary kinetic plasma state
(particles, Vlasov `f`, or Hermite modes) from primary fluid moments.
"""
function sync_fluid_to_kinetic_state! end

"""
    compute_kinetic_dt(sim) -> Float64

Return the MPI-global maximum stable kinetic timestep expressed in **primary** time units
(converted via `unit_bridge(sim).inv_t`).
"""
function compute_kinetic_dt end

"""
    advance_kinetic_substep!(sim, dt_kin, t_frac = 1.0)

Advance the secondary kinetic solver by `dt_kin` (in secondary code units), pinning
exterior/buffer boundaries to the time-interpolated primary fluid state at `t_frac`.
"""
function advance_kinetic_substep! end

"""
    sync_kinetic_to_fluid!(sim; alpha = coupling_config(sim).feedback_alpha)

Extract secondary kinetic moments and electromagnetic fields, convert via
`inv(unit_bridge(sim))`, and blend into the primary solver on `is_true_leaf && is_kinetic_active`
cells weighted by `alpha * w_sdf`.
"""
function sync_kinetic_to_fluid! end

"""
    regrid_secondary!(sim, time = simulation_time(sim))

Synchronize the secondary kinetic solver's `MultiFab`s, particles, or distribution patches
after the primary solver has regridded the shared `AMReX.AmrCore`.
"""
function regrid_secondary! end

"""
    CoupledSimulation{Primary, Secondary, S, A} <: AbstractSharedGridCoupling

Generic shared-`AMReX.AmrCore` coupled plasma simulation container uniting a `primary`
background fluid solver (`FluidSolver`) with any `secondary` kinetic solver
(`HybridSimulation`, `ImplicitPICSimulation`, `ExplicitPICSimulation`,
`LingXiaoBoltzX.Simulation`, or `LingXiaoHermite.HermiteSimulation`).
"""
mutable struct CoupledSimulation{
        Primary,
        Secondary,
        S <: Tuple{Vararg{AbstractGeoShape}},
        A,
    } <: AbstractSharedGridCoupling
    const primary::Primary
    const secondary::Secondary
    const region::CouplingRegion{S}
    const config::CouplingConfig
    const unit_bridge::UnitBridge
    sdf_weights::Vector{AMReX.JlMultiFabAllocated}
    const snapshot::MhdTimeSnapshot
    adapter_state::A
    time::Float64
    step::Int
    const timer::TimerOutput
end

"""
    primary_solver(sim::CoupledSimulation)

Return the primary (background fluid) sub-solver of `sim`.
"""
@inline primary_solver(sim::CoupledSimulation) = sim.primary

"""
    secondary_solver(sim::CoupledSimulation)

Return the secondary (embedded kinetic) sub-solver of `sim`.
"""
@inline secondary_solver(sim::CoupledSimulation) = sim.secondary

"""
    unit_bridge(sim::AbstractSharedGridCoupling) -> UnitBridge

Return the [`UnitBridge`](@ref) converting quantities between `primary_solver(sim)` and
`secondary_solver(sim)`.
"""
@inline unit_bridge(sim::CoupledSimulation) = sim.unit_bridge

"""
    coupling_config(sim::AbstractSharedGridCoupling) -> CouplingConfig

Return the [`CouplingConfig`](@ref) controlling stepping, subcycling, and feedback on `sim`.
"""
@inline coupling_config(sim::CoupledSimulation) = sim.config

function Base.getproperty(sim::CoupledSimulation, sym::Symbol)
    if sym === :fluid
        return getfield(sim, :primary)
    elseif sym === :pic
        return getfield(sim, :secondary)
    elseif sym === :pic_shapes
        return getfield(sim, :region).shapes
    elseif sym === :buffer_width
        return getfield(sim, :region).buffer_width
    elseif sym === :feedback_alpha
        return getfield(sim, :config).feedback_alpha
    end
    return getfield(sim, sym)
end

function Base.propertynames(::CoupledSimulation)
    return (
        :primary, :secondary, :fluid, :pic, :region, :pic_shapes, :buffer_width,
        :config, :feedback_alpha, :unit_bridge, :sdf_weights, :snapshot,
        :adapter_state, :time, :step, :timer,
    )
end

function _ensure_sdf_weights!(
        sdf_weights::Vector{AMReX.JlMultiFabAllocated},
        g::AbstractAMReXGrid,
        region::CouplingRegion,
    )
    region.blend_width > 0.0 || return sdf_weights
    nlev = n_levels(g)
    if length(sdf_weights) != nlev
        resize!(sdf_weights, nlev)
        for lev in 0:(nlev - 1)
            sdf_weights[lev + 1] = allocate_cell_mf(g, lev, 1, 0)
        end
    else
        for lev in 0:(nlev - 1)
            if AMReX.box_array(sdf_weights[lev + 1]) != AMReX.box_array(g, lev)
                for l in 0:(nlev - 1)
                    sdf_weights[l + 1] = allocate_cell_mf(g, l, 1, 0)
                end
                break
            end
        end
    end
    compute_sdf_weights!(sdf_weights, g, region)
    return sdf_weights
end

function couple!(
        sim::CoupledSimulation,
        direction::Symbol = :both;
        overwrite_all::Bool = false,
        alpha::Real = sim.config.feedback_alpha,
    )
    if direction === :fluid_to_kinetic || direction === :fluid_to_pic
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = overwrite_all)
        return sim
    elseif direction === :kinetic_to_fluid || direction === :pic_to_fluid
        sync_kinetic_to_fluid!(sim; alpha = Float64(alpha))
        return sim
    elseif direction === :both
        sync_fluid_to_kinetic_fields!(sim, 1.0; overwrite_all = overwrite_all)
        sync_kinetic_to_fluid!(sim; alpha = Float64(alpha))
        return sim
    end
    throw(
        ArgumentError(
            "Unknown coupling direction $(repr(direction)); expected :fluid_to_kinetic, :kinetic_to_fluid, or :both."
        )
    )
end

function _prepare_regrid_secondary_snapshot!(sim::AbstractSharedGridCoupling)
    _ = sim
    return nothing
end

function regrid_coupled!(sim::CoupledSimulation, time::Real = sim.time)
    @timeit sim.timer "regrid_coupled!" begin
        t = Float64(time)
        regrid!(sim.primary, t)
        invalidate_snapshot!(sim.snapshot)
        regrid_secondary!(sim, t)
        empty!(sim.sdf_weights)
        _ensure_sdf_weights!(sim.sdf_weights, grid(sim.primary), sim.region)
    end
    return sim
end

function _advance_kinetic_subcycles!(sim::CoupledSimulation, dt_f::Float64)
    cfg = sim.config
    n_sub = cfg.n_subcycles
    if cfg.subcycle_mode === :auto
        dt_kin_prim = compute_kinetic_dt(sim)
        if isfinite(dt_kin_prim) && dt_kin_prim > 0.0
            n_auto = ceil(Int, dt_f / dt_kin_prim)
            n_sub = max(n_sub, n_auto)
        end
    end
    n_sub = max(1, n_sub)

    sub_dt_kin = (dt_f / n_sub) * sim.unit_bridge.s_t
    for sub in 1:n_sub
        t_frac = sub / n_sub
        sync_fluid_to_kinetic_fields!(sim, t_frac; overwrite_all = false)
        advance_kinetic_substep!(sim, sub_dt_kin, t_frac)
    end

    if cfg.buffer_refresh_interval > 0 && ((sim.step + 1) % cfg.buffer_refresh_interval == 0)
        sync_fluid_to_kinetic_state!(sim, 1.0; mode = :buffer)
    end

    if cfg.feedback_alpha > 0.0
        sync_kinetic_to_fluid!(sim; alpha = cfg.feedback_alpha)
    end
    return nothing
end

function step!(sim::CoupledSimulation, dt::Real)
    dt_f = Float64(dt)
    @timeit sim.timer "step!" begin
        cfg = sim.config
        if cfg.splitting === :strang
            dt_half = 0.5 * dt_f
            advance!(sim.primary, dt_half)
            fill_ghost_cells!(sim.primary, sim.primary.time)
            if cfg.time_interp_mhd
                snapshot_fluid_state!(sim.snapshot, sim.primary)
                sim.snapshot.t1 = sim.primary.time
            end

            _advance_kinetic_subcycles!(sim, dt_f)

            advance!(sim.primary, dt_half)
            fill_ghost_cells!(sim.primary, sim.primary.time)
            invalidate_snapshot!(sim.snapshot)
        else
            if cfg.time_interp_mhd
                snapshot_fluid_state!(sim.snapshot, sim.primary)
            end
            advance!(sim.primary, dt_f)
            fill_ghost_cells!(sim.primary, sim.primary.time)
            if cfg.time_interp_mhd
                sim.snapshot.t1 = sim.primary.time
            end

            _advance_kinetic_subcycles!(sim, dt_f)
        end

        sim.time = simulation_time(sim.primary)
        sim.step += 1
    end
    return dt_f
end

@inline get_timer(sim::AbstractSharedGridCoupling)::TimerOutput = sim.timer
@inline reset_timer!(sim::AbstractSharedGridCoupling) = (reset_timer!(sim.timer); sim)
@inline print_timer(sim::AbstractSharedGridCoupling; kwargs...) =
    print_timer(sim.timer; kwargs...)
@inline print_timer(io::IO, sim::AbstractSharedGridCoupling; kwargs...) =
    print_timer(io, sim.timer; kwargs...)
