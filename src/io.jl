# ==============================================================================
# Rank-Independent Coupled Simulation Checkpoint & Restart (M2A)
# ==============================================================================

_coupled_type_tag(::CoupledMhdPicSimulation) = "CoupledMhdPicSimulation"
_coupled_type_tag(::CoupledSimulation) = "CoupledSimulation"

function _save_secondary_checkpoint!(secondary::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation}, dir::AbstractString)
    return LingXiaoPIC.save_checkpoint!(secondary, dir)
end

function _save_secondary_checkpoint!(secondary, dir::AbstractString)
    error("No coupled checkpoint save handler registered for secondary solver of type $(typeof(secondary))")
end

function _load_secondary_checkpoint!(secondary::Union{HybridSimulation, ImplicitPICSimulation, ExplicitPICSimulation}, dir::AbstractString)
    empty!(secondary.grid.geoms)
    append!(secondary.grid.geoms, AMReX.cache_level_geometries(secondary.grid.amr))
    LingXiaoPIC.rebuild_status_masks!(secondary.grid)
    return LingXiaoPIC.load_checkpoint!(secondary, dir; restore_hierarchy = false)
end

function _load_secondary_checkpoint!(secondary, dir::AbstractString)
    error("No coupled checkpoint load handler registered for secondary solver of type $(typeof(secondary))")
end

function _rebuild_coupled_buffers_after_load!(sim::CoupledMhdPicSimulation)
    invalidate_snapshot!(sim.snapshot)
    empty!(sim.snapshot.state_t0)
    empty!(sim.sdf_weights)
    if !isempty(sim.adapter_state.coupling_B)
        nlev = n_levels(sim.fluid.grid)
        pgrid = sim.pic.grid
        sim.adapter_state.coupling_B = [allocate_cell_mf(pgrid, lev, 3) for lev in 0:(nlev - 1)]
        sim.adapter_state.coupling_moments = [allocate_cell_mf(pgrid, lev, 5) for lev in 0:(nlev - 1)]
    end
    mark_pic_region!(sim)
    return sim
end

function _rebuild_coupled_buffers_after_load!(sim::CoupledSimulation)
    invalidate_snapshot!(sim.snapshot)
    empty!(sim.snapshot.state_t0)
    empty!(sim.sdf_weights)
    _ensure_sdf_weights!(sim.sdf_weights, sim.primary.grid, sim.region)
    mark_coupling_region!(sim)
    return sim
end

"""
    coupled_checkpoint_callback(dir = "coupled_chk"; dn = 100, dt = 0.0) -> LingXiaoIO.CheckpointCallback

Construct a `LingXiaoIO.CheckpointCallback` that saves rank-independent coupled restart
directories `\$(dir)_\$(lpad(sim.step, 6, '0'))` on the given `EventSchedule` cadence.
"""
function coupled_checkpoint_callback(dir::AbstractString = "coupled_chk"; dn::Integer = 100, dt::Real = 0.0)
    sched = LingXiaoIO.EventSchedule(; dn = dn, dt = dt)
    return LingXiaoIO.CheckpointCallback(dir = dir, schedule = sched) do sim, d
        save_checkpoint!(sim, "$(d)_$(lpad(sim.step, 6, '0'))")
    end
end

"""
    save_checkpoint!(sim::AbstractCoupledSimulation, dir::AbstractString) -> String

Save a rank-independent coupled restart checkpoint into `dir`:
- Primary fluid solver (`joinpath(dir, "fluid")`) via `LingXiaoFluid.save_checkpoint!`.
- Secondary kinetic solver (`joinpath(dir, "kinetic")`) via its registered handler.
- Atomic coupled metadata header (`joinpath(dir, "Header")`) written on the I/O processor.
"""
function save_checkpoint!(sim::AbstractCoupledSimulation, dir::AbstractString)::String
    d = String(dir)
    mkpath(d)
    LingXiaoFluid.save_checkpoint!(primary_solver(sim), joinpath(d, "fluid"))
    _save_secondary_checkpoint!(secondary_solver(sim), joinpath(d, "kinetic"))

    if AMReX.parallel_ioprocessor()
        hdr = joinpath(d, "Header")
        tmp = joinpath(d, ".tmp_Header_$(getpid())_$(time_ns())")
        try
            open(tmp, "w") do io
                println(io, "coupling_type = ", _coupled_type_tag(sim))
                println(io, "time = ", repr(sim.time))
                println(io, "step = ", sim.step)
            end
            mv(tmp, hdr; force = true)
        catch
            rm(tmp; force = true)
            rethrow()
        end
    end
    AMReX.parallel_barrier()
    return d
end

"""
    load_checkpoint!(sim::AbstractCoupledSimulation, dir::AbstractString) -> sim

Restore a coupled simulation from `dir` written by [`save_checkpoint!`](@ref). Restores the
shared `AMReX.AmrCore` hierarchy once via the primary fluid solver, then reloads the secondary
kinetic solver on the already-restored shared `AmrCore` and refreshes coupling region masks
and adapter scratch buffers. Supports restarting across different MPI rank counts.
"""
function load_checkpoint!(sim::AbstractCoupledSimulation, dir::AbstractString)
    d = String(dir)
    hdr = joinpath(d, "Header")
    isfile(hdr) || throw(ArgumentError("Coupled checkpoint header not found: $hdr"))

    meta = Dict{String, String}()
    for line in eachline(hdr)
        s = strip(line)
        isempty(s) && continue
        parts = split(s, '='; limit = 2)
        length(parts) == 2 && (meta[strip(parts[1])] = strip(parts[2]))
    end

    expected_tag = _coupled_type_tag(sim)
    got_tag = get(meta, "coupling_type", "")
    got_tag == expected_tag || throw(
        ArgumentError("Checkpoint coupling_type=$got_tag does not match $expected_tag"),
    )

    LingXiaoFluid.load_checkpoint!(primary_solver(sim), joinpath(d, "fluid"))
    _load_secondary_checkpoint!(secondary_solver(sim), joinpath(d, "kinetic"))
    _rebuild_coupled_buffers_after_load!(sim)

    sim.time = parse(Float64, meta["time"])
    sim.step = parse(Int, meta["step"])
    return sim
end
