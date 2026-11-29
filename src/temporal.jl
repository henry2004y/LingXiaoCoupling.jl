"""
    MhdTimeSnapshot

Preallocated pre-advance MHD state snapshot (including filled ghost cells) on coupled AMR
levels, enabling safe linear temporal interpolation `(1 - θ) * U(t^n) + θ * U(t^{n+1})`
even when `FluidSolver` uses Berger–Oliger subcycling or implicit time integration.
"""
mutable struct MhdTimeSnapshot
    state_t0::Vector{AMReX.JlMultiFabAllocated}
    t0::Float64
    t1::Float64
    valid::Bool
end

MhdTimeSnapshot() = MhdTimeSnapshot(AMReX.JlMultiFabAllocated[], 0.0, 0.0, false)

@inline function invalidate_snapshot!(snap::MhdTimeSnapshot)
    snap.valid = false
    return snap
end

function _ensure_snapshot_mfs!(snap::MhdTimeSnapshot, fluid::FluidSolver)
    fgrid = fluid.grid
    nlev = n_levels(fgrid)
    nv = Int(AMReX.n_comp(fluid.state_new[1]))
    ng = Int(AMReX.n_grow(fluid.state_new[1]))
    if length(snap.state_t0) != nlev
        snap.state_t0 = [allocate_cell_mf(fgrid, lev, nv, ng) for lev in 0:(nlev - 1)]
    else
        for lev in 0:(nlev - 1)
            src = fluid.state_new[lev + 1]
            dst = snap.state_t0[lev + 1]
            if Int(AMReX.n_comp(dst)) != nv || Int(AMReX.n_grow(dst)) != ng ||
                    AMReX.box_array(dst) != AMReX.box_array(src)
                snap.state_t0 = [allocate_cell_mf(fgrid, l, nv, ng) for l in 0:(nlev - 1)]
                break
            end
        end
    end
    return snap
end

"""
    snapshot_fluid_state!(snap::MhdTimeSnapshot, fluid::FluidSolver)

Fill ghost cells on `fluid` and copy `fluid.state_new` (including `nghost` cells) into
`snap.state_t0` so subcycled kinetic advances can safely interpolate in time.
"""
function snapshot_fluid_state!(snap::MhdTimeSnapshot, fluid::FluidSolver)
    fill_ghost_cells!(fluid, fluid.time)
    _ensure_snapshot_mfs!(snap, fluid)
    nlev = n_levels(fluid.grid)
    nv = Int(AMReX.n_comp(fluid.state_new[1]))
    ng = Int(AMReX.n_grow(fluid.state_new[1]))
    for lev in 0:(nlev - 1)
        AMReX.copy_from!(snap.state_t0[lev + 1], fluid.state_new[lev + 1], 0, 0, nv, ng)
    end
    snap.t0 = fluid.time
    snap.t1 = fluid.time
    snap.valid = true
    return snap
end

@inline function interp_state(
        u0::AMReX.Array4View,
        u1::AMReX.Array4View,
        i::Int, j::Int, k::Int, c::Int,
        theta::Float64,
    )::Float64
    @inbounds return (1.0 - theta) * u0[i, j, k, c] + theta * u1[i, j, k, c]
end

@inline function interp_state(
        u1::AMReX.Array4View,
        i::Int, j::Int, k::Int, c::Int,
    )::Float64
    @inbounds return u1[i, j, k, c]
end
