"""
    UnitBridge

Zero-allocation `isbits` container of scalar conversion factors mapping quantities from a
primary solver (`LingXiaoFluid`) to a secondary kinetic solver (`LingXiaoPIC`,
`LingXiaoBoltzX`, `LingXiaoHermite`) and back (`inv_*`).

All fields convert `value_secondary = s_X * value_primary` and
`value_primary = inv_X * value_secondary`.
"""
struct UnitBridge
    s_t::Float64
    s_rho::Float64
    s_v::Float64
    s_P::Float64
    s_B::Float64
    s_E::Float64
    s_J::Float64
    inv_t::Float64
    inv_rho::Float64
    inv_v::Float64
    inv_P::Float64
    inv_B::Float64
    inv_E::Float64
    inv_J::Float64
end

function UnitBridge(;
        s_t::Real = 1.0,
        s_rho::Real = 1.0,
        s_v::Real = 1.0,
        s_P::Real = 1.0,
        s_B::Real = 1.0,
        s_E::Real = 1.0,
        s_J::Real = 1.0,
    )
    st = Float64(s_t)
    sr = Float64(s_rho)
    sv = Float64(s_v)
    sp = Float64(s_P)
    sb = Float64(s_B)
    se = Float64(s_E)
    sj = Float64(s_J)
    (st > 0 && sr > 0 && sv > 0 && sp > 0 && sb > 0 && se > 0 && sj > 0) ||
        throw(ArgumentError("UnitBridge: all scale factors must be positive"))
    return UnitBridge(
        st, sr, sv, sp, sb, se, sj,
        inv(st), inv(sr), inv(sv), inv(sp), inv(sb), inv(se), inv(sj),
    )
end

"""
    identity_unit_bridge() -> UnitBridge

Return the identity `UnitBridge` where all conversion ratios equal `1.0`.
"""
@inline identity_unit_bridge() = UnitBridge()

@inline function Base.inv(b::UnitBridge)
    return UnitBridge(
        b.inv_t, b.inv_rho, b.inv_v, b.inv_P, b.inv_B, b.inv_E, b.inv_J,
        b.s_t, b.s_rho, b.s_v, b.s_P, b.s_B, b.s_E, b.s_J,
    )
end

"""
    build_unit_bridge(u_primary, u_secondary; primary_phys=nothing, secondary_kind=:pic,
                      wpe_wce=1.0, mass_ratio=1836.15267343, rho_includes_electrons=false) -> UnitBridge

Construct an exact [`UnitBridge`](@ref) between `u_primary` and `u_secondary`:
- `(MhdUnits, PhysicalUnits)`: exact ratio `u_p.X0 / u_s.X0` (requires matching `L0`).
- `(MhdUnits, HybridUnits)`: exact ratio `u_p.X0 / u_s.X0`.
- `(MhdUnits, HermiteUnits)`: exact ratio `u_p.X0 / u_s.X0` (requires matching `L0`).
- `(NormalizedUnits, NormalizedUnits)`:
  - `secondary_kind === :pic` with single-fluid MHD: `s_B = s_E = √(4π)`, `s_J = 1/√(4π)`.
  - `secondary_kind === :pic` with `FiveMomentPhysics`/`SixMomentPhysics`/`TenMomentPhysics`
    (`c_light = c_F`): `s_t = c_F, s_v = 1/c_F, s_P = 1/c_F^2, s_B = √(4π)/c_F, s_E = √(4π)/c_F^2`.
  - `secondary_kind === :boltzx`: identity bridge (`1.0`).
  - `secondary_kind === :hermite`: Koshkarov Alfvénic bridge parameterized by `wpe_wce` and `mass_ratio`.
"""
function build_unit_bridge(
        u_p::MhdUnits,
        u_s::PhysicalUnits;
        primary_phys = nothing,
        secondary_kind::Symbol = :pic,
        wpe_wce::Real = 1.0,
        mass_ratio::Real = 1836.15267343,
        rho_includes_electrons::Bool = false,
    )
    isapprox(u_p.L0, u_s.L0; rtol = 1.0e-6) || throw(
        ArgumentError(
            "Shared-grid coupling requires matching code length units L0: " *
                "got primary L0=$(u_p.L0) m vs secondary L0=$(u_s.L0) m."
        )
    )
    return UnitBridge(;
        s_t = u_p.T0 / u_s.T0,
        s_rho = u_p.rho0 / u_s.rho0,
        s_v = u_p.U0 / u_s.U0,
        s_P = u_p.P0 / u_s.P0,
        s_B = u_p.B0 / u_s.B0,
        s_E = u_p.E0 / u_s.E0,
        s_J = u_p.J0 / u_s.J0,
    )
end

function build_unit_bridge(
        u_p::MhdUnits,
        u_s::HybridUnits;
        primary_phys = nothing,
        secondary_kind::Symbol = :boltzx,
        wpe_wce::Real = 1.0,
        mass_ratio::Real = 1836.15267343,
        rho_includes_electrons::Bool = false,
    )
    return UnitBridge(;
        s_t = u_p.T0 * Float64(u_s.Omega_ci),
        s_rho = u_p.rho0 / Float64(u_s.n0 * u_s.m_i),
        s_v = u_p.U0 / Float64(u_s.vA),
        s_P = u_p.P0 / Float64(u_s.P0),
        s_B = u_p.B0 / Float64(u_s.B0),
        s_E = u_p.E0 / Float64(u_s.E0),
        s_J = u_p.J0 / Float64(u_s.J0),
    )
end

function build_unit_bridge(
        u_p::MhdUnits,
        u_s::HermiteUnits;
        primary_phys = nothing,
        secondary_kind::Symbol = :hermite,
        wpe_wce::Real = 1.0,
        mass_ratio::Real = 1836.15267343,
        rho_includes_electrons::Bool = false,
    )
    isapprox(u_p.L0, u_s.L0; rtol = 1.0e-6) || throw(
        ArgumentError(
            "Shared-grid MHD-Hermite coupling requires matching L0 = d_e: " *
                "got primary L0=$(u_p.L0) m vs secondary L0=$(u_s.L0) m."
        )
    )
    return UnitBridge(;
        s_t = u_p.T0 / u_s.T0,
        s_rho = u_p.rho0 / u_s.rho0,
        s_v = u_p.U0 / u_s.U0,
        s_P = u_p.P0 / u_s.P0,
        s_B = u_p.B0 / u_s.B0,
        s_E = u_p.E0 / u_s.E0,
        s_J = u_p.J0 / u_s.J0,
    )
end

function build_unit_bridge(
        ::NormalizedUnits,
        ::NormalizedUnits;
        primary_phys = nothing,
        secondary_kind::Symbol = :pic,
        wpe_wce::Real = 1.0,
        mass_ratio::Real = 1836.15267343,
        rho_includes_electrons::Bool = false,
    )
    if secondary_kind === :pic
        sqrt4pi = sqrt(4.0 * π)
        if primary_phys isa Union{FiveMomentPhysics, SixMomentPhysics, TenMomentPhysics}
            c_F = Float64(primary_phys.c_light)
            inv_c = inv(c_F)
            inv_c2 = inv_c * inv_c
            return UnitBridge(;
                s_t = c_F,
                s_rho = 1.0,
                s_v = inv_c,
                s_P = inv_c2,
                s_B = sqrt4pi * inv_c,
                s_E = sqrt4pi * inv_c2,
                s_J = inv(sqrt4pi * c_F),
            )
        else
            return UnitBridge(;
                s_t = 1.0,
                s_rho = 1.0,
                s_v = 1.0,
                s_P = 1.0,
                s_B = sqrt4pi,
                s_E = sqrt4pi,
                s_J = inv(sqrt4pi),
            )
        end
    elseif secondary_kind === :boltzx
        return identity_unit_bridge()
    elseif secondary_kind === :hermite
        om = Float64(wpe_wce)
        mu = Float64(mass_ratio)
        (om > 0 && mu > 0) || throw(ArgumentError("wpe_wce and mass_ratio must be positive"))
        inv_om = inv(om)
        inv_om_smu = inv(om * sqrt(mu))
        return UnitBridge(;
            s_t = om * sqrt(mu),
            s_rho = rho_includes_electrons ? (mu + 1.0) : mu,
            s_v = inv_om_smu,
            s_P = inv_om * inv_om,
            s_B = 1.0,
            s_E = inv_om_smu,
            s_J = inv_om,
        )
    end
    throw(ArgumentError("Unknown secondary_kind $(repr(secondary_kind)) for UnitBridge"))
end

function build_unit_bridge(
        u_p::AbstractPlasmaUnits,
        u_s::AbstractPlasmaUnits;
        kwargs...,
    )
    throw(
        ArgumentError(
            "Incompatible unit systems for shared-grid coupling: $(typeof(u_p)) vs $(typeof(u_s)). " *
                "Both solvers must use physical units with matching L0 or both use NormalizedUnits."
        )
    )
end
