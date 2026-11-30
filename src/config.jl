"""
    CouplingConfig

Configuration parameters controlling shared-`AMReX.AmrCore` multi-solver coupling:
- `feedback_alpha::Float64`: maximum relaxation weight (`0 <= alpha <= 1`) when injecting kinetic state into fluid (`0.0` = one-way coupling).
- `blend_width::Float64`: width of the smooth \$C^1\$ cosine SDF blending ramp inside the active region (`0.0` = sharp indicator).
- `subcycle_mode::Symbol`: `:fixed` (use `n_subcycles`) or `:auto` (adapt from `compute_kinetic_dt`).
- `n_subcycles::Int`: minimum number of kinetic substeps per primary fluid macro step.
- `time_interp_mhd::Bool`: linearly interpolate primary MHD boundary/buffer state between `t^n` and `t^{n+1}` during subcycling.
- `buffer_refresh_interval::Int`: macro-step cadence for refreshing buffer particles/distributions (`0` = disabled).
- `init_region_only::Bool`: when `true`, initialize kinetic particles/blocks only inside `active | buffer` cells.
- `prune_exterior_particles::Bool`: when `true`, invalidate and remove kinetic particles exiting `active | buffer`.
- `Te_Ti_ratio::Float64`: electron-to-ion temperature ratio used to split single-fluid pressure when `MhdPeEq` is absent.
- `preserve_kinetic_on_regrid::Bool`: preserve active kinetic fields across overlapping cells during `regrid_coupled!`.
- `coupling_levels::Symbol`: `:all` (full AMR hierarchy masked) or `:finest` (AMR level-embedded on `finest_level`).
- `min_coupling_level::Int`: explicit minimum AMR level when `coupling_levels === :range` or override (`0` by default).
- `sponge_rate::Float64`: buffer relaxation rate (`0 <= rate <= 1`) for explicit EM boundary wave damping.
- `splitting::Symbol`: operator-splitting order for fluid–kinetic coupling (`:lie` or `:strang`).
"""
Base.@kwdef struct CouplingConfig
    feedback_alpha::Float64 = 1.0
    blend_width::Float64 = 0.0
    subcycle_mode::Symbol = :fixed
    n_subcycles::Int = 1
    time_interp_mhd::Bool = true
    buffer_refresh_interval::Int = 0
    init_region_only::Bool = false
    prune_exterior_particles::Bool = false
    Te_Ti_ratio::Float64 = 1.0
    preserve_kinetic_on_regrid::Bool = true
    coupling_levels::Symbol = :all
    min_coupling_level::Int = 0
    sponge_rate::Float64 = 0.0
    splitting::Symbol = :lie
end

function validate_coupling_config(cfg::CouplingConfig)
    0.0 <= cfg.feedback_alpha <= 1.0 ||
        throw(ArgumentError("CouplingConfig: feedback_alpha must be in [0, 1], got $(cfg.feedback_alpha)"))
    cfg.blend_width >= 0.0 ||
        throw(ArgumentError("CouplingConfig: blend_width must be >= 0, got $(cfg.blend_width)"))
    cfg.subcycle_mode in (:fixed, :auto) ||
        throw(ArgumentError("CouplingConfig: subcycle_mode must be :fixed or :auto, got $(repr(cfg.subcycle_mode))"))
    cfg.n_subcycles >= 1 ||
        throw(ArgumentError("CouplingConfig: n_subcycles must be >= 1, got $(cfg.n_subcycles)"))
    cfg.buffer_refresh_interval >= 0 ||
        throw(ArgumentError("CouplingConfig: buffer_refresh_interval must be >= 0, got $(cfg.buffer_refresh_interval)"))
    cfg.Te_Ti_ratio >= 0.0 ||
        throw(ArgumentError("CouplingConfig: Te_Ti_ratio must be >= 0, got $(cfg.Te_Ti_ratio)"))
    cfg.coupling_levels in (:all, :finest) ||
        throw(ArgumentError("CouplingConfig: coupling_levels must be :all or :finest, got $(repr(cfg.coupling_levels))"))
    cfg.min_coupling_level >= 0 ||
        throw(ArgumentError("CouplingConfig: min_coupling_level must be >= 0, got $(cfg.min_coupling_level)"))
    0.0 <= cfg.sponge_rate <= 1.0 ||
        throw(ArgumentError("CouplingConfig: sponge_rate must be in [0, 1], got $(cfg.sponge_rate)"))
    cfg.splitting in (:lie, :strang) ||
        throw(ArgumentError("CouplingConfig: splitting must be :lie or :strang, got $(repr(cfg.splitting))"))
    return cfg
end
