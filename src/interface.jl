"""
    AbstractSharedGridCoupling <: AbstractCoupledSimulation

Abstract supertype for multi-solver plasma simulations sharing a single `AMReX.AmrCore`
mesh hierarchy (e.g. MHD–HybridPIC, MHD–ImplicitPIC, MHD–ExplicitPIC, or Fluid–Vlasov).

Concrete subtypes should expose a `region::CouplingRegion` field (or specialize
[`coupling_region`](@ref)) and a `timer::TimerOutput` field, and implement
`LingXiaoBase.primary_solver` and `LingXiaoBase.secondary_solver`.
"""
abstract type AbstractSharedGridCoupling <: AbstractCoupledSimulation end

"""
    CouplingRegion(shapes = (); buffer_width::Real = 0.0)

Concrete-typed geometric specification of an embedded solver region and its surrounding
transition buffer shell of width `buffer_width`.

Heterogeneous shape collections are normalized into a concrete `Tuple` of
`AbstractGeoShape`s so cell-marking kernels specialize statically at compile time with
zero heap allocations.
"""
struct CouplingRegion{S <: Tuple{Vararg{AbstractGeoShape}}}
    shapes::S
    buffer_width::Float64
end

function CouplingRegion(; buffer_width::Real = 0.0)
    return CouplingRegion{Tuple{}}((), Float64(buffer_width))
end

function CouplingRegion(shapes::Tuple{Vararg{AbstractGeoShape}}; buffer_width::Real = 0.0)
    return CouplingRegion{typeof(shapes)}(shapes, Float64(buffer_width))
end

function CouplingRegion(shapes::AbstractVector{<:AbstractGeoShape}; buffer_width::Real = 0.0)
    tup = Tuple(shapes)
    return CouplingRegion{typeof(tup)}(tup, Float64(buffer_width))
end

function CouplingRegion(shape::AbstractGeoShape; buffer_width::Real = 0.0)
    tup = (shape,)
    return CouplingRegion{typeof(tup)}(tup, Float64(buffer_width))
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
    mark_coupling_region!(primary_cs, [secondary_cs,] g::AbstractAMReXGrid, region::CouplingRegion;
                          active_bit=Bit.iPicActive_, buffer_bit=Bit.iPicBuffer_)

Mark `active_bit` and `buffer_bit` across all AMR levels of `primary_cs` for `region`.
When `secondary_cs` is also supplied, copies only those two bits into `secondary_cs` via
`LingXiaoBase.sync_region_bits!`, preserving all solver-owned status bits and avoiding
redundant geometry evaluations.
"""
function mark_coupling_region!(
        cs::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion;
        active_bit::Integer = Bit.iPicActive_,
        buffer_bit::Integer = Bit.iPicBuffer_,
    )
    ndim = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : ndim_spatial(g)
    mark_region_bits!(
        cs, g, region.shapes;
        buffer_width = region.buffer_width,
        ndim = ndim,
        active_bit = active_bit,
        buffer_bit = buffer_bit,
    )
    return cs
end

function mark_coupling_region!(
        primary_cs::AbstractVector{<:AMReX.JliMultiFab},
        secondary_cs::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid,
        region::CouplingRegion;
        active_bit::Integer = Bit.iPicActive_,
        buffer_bit::Integer = Bit.iPicBuffer_,
    )
    mark_coupling_region!(primary_cs, g, region; active_bit = active_bit, buffer_bit = buffer_bit)
    mask = (Int32(1) << active_bit) | (Int32(1) << buffer_bit)
    sync_region_bits!(secondary_cs, primary_cs, g; mask = mask)
    return primary_cs
end

@inline get_timer(sim::AbstractSharedGridCoupling)::TimerOutput = sim.timer
@inline reset_timer!(sim::AbstractSharedGridCoupling) = (reset_timer!(sim.timer); sim)
@inline print_timer(sim::AbstractSharedGridCoupling; kwargs...) =
    print_timer(sim.timer; kwargs...)
@inline print_timer(io::IO, sim::AbstractSharedGridCoupling; kwargs...) =
    print_timer(io, sim.timer; kwargs...)
