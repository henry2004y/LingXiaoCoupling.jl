# GPU KernelAbstractions kernels for MHD <-> Hybrid-PIC and MHD <-> Full-PIC coupling

@kernel function _copy_fluid_B_Pe_hybrid_kernel!(
        cb_entries,
        cpe_entries,
        u1_entries,
        u0_entries,
        cs_entries,
        b0_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        s_B::FT,
        s_P::FT,
        te_ti::FT,
        t_frac::FT,
        has_snap::Bool,
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_pb0::Bool,
        use_pe_eq::Bool,
        overwrite_all::Bool,
        sponge_rate::FT,
        max_nz::Int,
    ) where {Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(cb_entries, I, J, K_fab, max_nz)
    e_cb = cb_entries[fab_idx]
    nx = Int(e_cb.valid_dims[1])
    ny = Int(e_cb.valid_dims[2])
    nz = Int(e_cb.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_cb.valid_lo[1]) + i0 - 1
        j = Int(e_cb.valid_lo[2]) + j0 - 1
        k = Int(e_cb.valid_lo[3]) + k0

        dst_B = e_cb.arr
        dst_Pe = cpe_entries[fab_idx].arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr
        cs_arr = cs_entries[fab_idx].arr
        b0_arr = b0_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        z0 = zero(FT)
        o1 = one(FT)
        @inbounds st = cs_arr[i, j, k, 1]
        if overwrite_all || !Bit.is_kinetic_active(st)
            use_sponge = !overwrite_all && sponge_rate > z0
            is_buf = Bit.is_kinetic_buffer(st)

            b0f = _eval_fluid_b0_dev(
                has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, i, j, k,
            )
            bx1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBx(Eq), t_frac, has_snap) + b0f[1]
            by1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBy(Eq), t_frac, has_snap) + b0f[2]
            bz1 = _mhd_val(u0_arr, u1_arr, i, j, k, iBz(Eq), t_frac, has_snap) + b0f[3]
            @inbounds begin
                b0p1 = has_pb0 ? FT(b0_arr[i, j, k, 1]) : z0
                b0p2 = has_pb0 ? FT(b0_arr[i, j, k, 2]) : z0
                b0p3 = has_pb0 ? FT(b0_arr[i, j, k, 3]) : z0
                tb1 = bx1 * s_B - b0p1
                tb2 = by1 * s_B - b0p2
                tb3 = bz1 * s_B - b0p3
                if use_sponge && is_buf
                    om = o1 - sponge_rate
                    dst_B[i, j, k, 1] = om * FT(dst_B[i, j, k, 1]) + sponge_rate * tb1
                    dst_B[i, j, k, 2] = om * FT(dst_B[i, j, k, 2]) + sponge_rate * tb2
                    dst_B[i, j, k, 3] = om * FT(dst_B[i, j, k, 3]) + sponge_rate * tb3
                else
                    dst_B[i, j, k, 1] = tb1
                    dst_B[i, j, k, 2] = tb2
                    dst_B[i, j, k, 3] = tb3
                end
            end
            if (Eq <: Union{AbstractSingleFluidMhd, MultiIonEq}) && use_pe_eq
                _, _, _, _, _, _, _, p, pe = _mhd_bulk_state(
                    u0_arr, u1_arr, i, j, k, t_frac, has_snap, Eq,
                )
                tpe = _mhd_pe_value(p, pe, Eq, te_ti) * s_P
                @inbounds if use_sponge && is_buf
                    dst_Pe[i, j, k, 1] = (o1 - sponge_rate) * FT(dst_Pe[i, j, k, 1]) + sponge_rate * tpe
                else
                    dst_Pe[i, j, k, 1] = tpe
                end
            end
        end
    end
end

function _gpu_copy_fluid_B_Pe_to_hybrid!(
        cB::AMReX.JlMultiFab,
        cPe::AMReX.JlMultiFab,
        src_u1::AMReX.JlMultiFab,
        src_u0::AMReX.JlMultiFab,
        cs::AMReX.JliMultiFab,
        b0_mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        lev::Int,
        s_B::Float64,
        s_P::Float64,
        te_ti::Float64,
        t_frac::Float64,
        has_snap::Bool,
        has_fluid_b0::Bool,
        has_pic_b0::Bool,
        use_pe_eq::Bool,
        overwrite_all::Bool,
        sponge_rate::Float64,
    )::Nothing where {Eq}
    d_cb = _get_desc(cB)
    d_cb.n_fabs == 0 && return nothing
    d_cpe = _get_desc(cPe)
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    d_cs = _get_desc(cs)
    d_b0 = _get_desc(b0_mf)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, b0_mf)
    _ = has_fluid_b0
    backend = KA.get_backend(d_cb.entries)
    plo = _FT.(AMReX.prob_lo(fluid.grid, lev))
    dx = _FT.(AMReX.cell_size(fluid.grid, lev))
    _with_ext_stream() do
        _launch_batched!(
            _copy_fluid_B_Pe_hybrid_kernel!, backend, d_cb,
            d_cb.entries, d_cpe.entries, d_u1.entries, d_u0.entries,
            d_cs.entries, d_b0.entries, d_b0tab.entries,
            plo, dx, phys_dev, Eq, _FT(s_B), _FT(s_P), _FT(te_ti), _FT(t_frac),
            has_snap, has_fb0, use_tab_b0, has_pic_b0, use_pe_eq, overwrite_all,
            _FT(sponge_rate),
        )
    end
    return nothing
end

@kernel function _fill_hybrid_seed_kernel!(
        r_entries,
        u_entries,
        uth_entries,
        u1_entries,
        u0_entries,
        ::Type{Eq},
        s_rho::FT,
        s_v::FT,
        s_P::FT,
        te_ti::FT,
        t_frac::FT,
        has_snap::Bool,
        has_poly_pe::Bool,
        p0_e::FT,
        inv_rho0_e::FT,
        gamma_e::FT,
        te_e::FT,
        max_nz::Int,
    ) where {Eq, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(r_entries, I, J, K_fab, max_nz)
    e_r = r_entries[fab_idx]
    nx = Int(e_r.valid_dims[1])
    ny = Int(e_r.valid_dims[2])
    nz = Int(e_r.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_r.valid_lo[1]) + i0 - 1
        j = Int(e_r.valid_lo[2]) + j0 - 1
        k = Int(e_r.valid_lo[3]) + k0

        r_arr = e_r.arr
        u_arr = u_entries[fab_idx].arr
        uth_arr = uth_entries[fab_idx].arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr

        z0 = zero(FT)
        rho, ux, uy, uz, _, _, _, p, _ = _mhd_bulk_state(
            u0_arr, u1_arr, i, j, k, t_frac, has_snap, Eq,
        )
        rho_p = max(FT(1.0e-30), rho * s_rho)
        pi_p = if has_poly_pe
            pe_p = polytropic_closure(rho_p, p0_e, inv_rho0_e, gamma_e, te_e)
            max(z0, p * s_P - pe_p)
        else
            _mhd_pi_value(p, Eq, te_ti) * s_P
        end
        vth = sqrt(max(z0, pi_p / rho_p))
        @inbounds begin
            r_arr[i, j, k, 1] = rho_p
            u_arr[i, j, k, 1] = ux * s_v
            u_arr[i, j, k, 2] = uy * s_v
            u_arr[i, j, k, 3] = uz * s_v
            uth_arr[i, j, k, 1] = vth
            uth_arr[i, j, k, 2] = vth
            uth_arr[i, j, k, 3] = vth
        end
    end
end

function _gpu_fill_hybrid_seed_arrays!(
        state::MhdPicAdapterState,
        fluid::FluidSolver{Eq},
        pic::HybridSimulation,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
    )::Nothing where {Eq}
    nlev = n_levels(pic.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    s_rho = _FT(bridge.s_rho)
    s_v = _FT(bridge.s_v)
    s_P = _FT(bridge.s_P)
    te_ti = _FT(cfg.Te_Ti_ratio)
    scfg = pic.solver_cfg
    has_poly_pe = !scfg.use_electron_pressure_eq && scfg.electron_temperature > 0.0 && !use_pe(Eq)
    p0_e = _FT(scfg.electron_density0 * scfg.electron_temperature)
    inv_rho0_e = _FT(scfg.electron_density0 > 0.0 ? inv(scfg.electron_density0) : 0.0)
    gamma_e = _FT(scfg.electron_gamma)
    te_e = _FT(scfg.electron_temperature)

    _with_ext_stream() do
        for lev in 0:(nlev - 1)
            src_u1 = fluid.state_new[lev + 1]
            src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
            d_r = _get_desc(state.seed_rho[lev + 1])
            d_r.n_fabs == 0 && continue
            d_u = _get_desc(state.seed_u[lev + 1])
            d_uth = _get_desc(state.seed_uth[lev + 1])
            d_u1 = _get_desc(src_u1)
            d_u0 = _get_desc(src_u0)
            backend = KA.get_backend(d_r.entries)
            _launch_batched!(
                _fill_hybrid_seed_kernel!, backend, d_r,
                d_r.entries, d_u.entries, d_uth.entries, d_u1.entries, d_u0.entries,
                Eq, s_rho, s_v, s_P, te_ti, _FT(t_frac), has_snap, has_poly_pe,
                p0_e, inv_rho0_e, gamma_e, te_e,
            )
        end
    end
    return nothing
end

@kernel function _pin_hybrid_exterior_moments_kernel!(
        m_entries,
        u1_entries,
        u0_entries,
        cs_entries,
        ::Type{Eq},
        s_rho::FT,
        s_v::FT,
        s_P::FT,
        te_ti::FT,
        t_frac::FT,
        has_snap::Bool,
        is_f2d::Bool,
        k_lo::Int,
        max_nz::Int,
    ) where {Eq, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(m_entries, I, J, K_fab, max_nz)
    e_m = m_entries[fab_idx]
    nx = Int(e_m.valid_dims[1])
    ny = Int(e_m.valid_dims[2])
    nz = Int(e_m.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_m.valid_lo[1]) + i0 - 1
        j = Int(e_m.valid_lo[2]) + j0 - 1
        k = Int(e_m.valid_lo[3]) + k0

        arr_m = e_m.arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr
        cs_arr = cs_entries[fab_idx].arr

        crx, cry, crz = axes(cs_arr, 1), axes(cs_arr, 2), axes(cs_arr, 3)
        uax, uay, uaz = axes(u1_arr, 1), axes(u1_arr, 2), axes(u1_arr, 3)
        ix_lo = max(first(crx), first(uax))
        ix_hi = min(last(crx), last(uax))
        iy_lo = max(first(cry), first(uay))
        iy_hi = min(last(cry), last(uay))
        iz_lo = max(first(crz), first(uaz))
        iz_hi = min(last(crz), last(uaz))

        any_active = false
        for dk in k_lo:0, dj in -1:0, di in -1:0
            ic = clamp(i + di, ix_lo, ix_hi)
            jc = clamp(j + dj, iy_lo, iy_hi)
            kc = is_f2d ? 0 : clamp(k + dk, iz_lo, iz_hi)
            @inbounds if Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
                any_active = true
                break
            end
        end
        if !any_active
            z0 = zero(FT)
            o1 = one(FT)
            rho_s = z0
            mx_s = z0
            my_s = z0
            mz_s = z0
            p_s = z0
            cnt = z0
            for dk in k_lo:0, dj in -1:0, di in -1:0
                ic = clamp(i + di, ix_lo, ix_hi)
                jc = clamp(j + dj, iy_lo, iy_hi)
                kc = is_f2d ? 0 : clamp(k + dk, iz_lo, iz_hi)
                rho, ux, uy, uz, _, _, _, p, _ = _mhd_bulk_state(
                    u0_arr, u1_arr, ic, jc, kc, t_frac, has_snap, Eq,
                )
                rho_p = rho * s_rho
                pi_p = _mhd_pi_value(p, Eq, te_ti) * s_P
                rho_s += rho_p
                mx_s += rho_p * ux * s_v
                my_s += rho_p * uy * s_v
                mz_s += rho_p * uz * s_v
                p_s += pi_p
                cnt += o1
            end
            inv_c = inv(cnt)
            p_avg = p_s * inv_c
            @inbounds begin
                arr_m[i, j, k, iRho_] = rho_s * inv_c
                arr_m[i, j, k, iMx_] = mx_s * inv_c
                arr_m[i, j, k, iMy_] = my_s * inv_c
                arr_m[i, j, k, iMz_] = mz_s * inv_c
                arr_m[i, j, k, iPxx_] = p_avg
                arr_m[i, j, k, iPyy_] = p_avg
                arr_m[i, j, k, iPzz_] = p_avg
                arr_m[i, j, k, iPxy_] = z0
                arr_m[i, j, k, iPxz_] = z0
                arr_m[i, j, k, iPyz_] = z0
            end
        end
    end
end

function _gpu_pin_hybrid_exterior_moments!(
        mom_mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        pgrid::PICGrid,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
    )::Nothing where {Eq}
    nlev = n_levels(fluid.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[lev + 1]
    src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
    cs = pgrid.cell_status[lev + 1]
    is_f2d = pgrid.is_fake_2d
    k_lo = is_f2d ? 0 : -1

    d_m = _get_desc(mom_mf)
    d_m.n_fabs == 0 && return nothing
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    d_cs = _get_desc(cs)
    backend = KA.get_backend(d_m.entries)
    geom = AMReX.geometry(pgrid, lev)

    _with_ext_stream() do
        _launch_batched!(
            _pin_hybrid_exterior_moments_kernel!, backend, d_m,
            d_m.entries, d_u1.entries, d_u0.entries, d_cs.entries,
            Eq, _FT(bridge.s_rho), _FT(bridge.s_v), _FT(bridge.s_P), _FT(cfg.Te_Ti_ratio),
            _FT(t_frac), has_snap, is_f2d, k_lo,
        )
        AMReX.fill_boundary!(mom_mf, geom)
    end
    return nothing
end

@kernel function _pin_hybrid_stage_E_kernel!(
        e_entries,
        u1_entries,
        u0_entries,
        cs_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        s_v::FT,
        s_B::FT,
        t_frac::FT,
        has_snap::Bool,
        has_fb0::Bool,
        use_tab_b0::Bool,
        is_f2d::Bool,
        k_lo::Int,
        max_nz::Int,
    ) where {Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(e_entries, I, J, K_fab, max_nz)
    e_e = e_entries[fab_idx]
    nx = Int(e_e.valid_dims[1])
    ny = Int(e_e.valid_dims[2])
    nz = Int(e_e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_e.valid_lo[1]) + i0 - 1
        j = Int(e_e.valid_lo[2]) + j0 - 1
        k = Int(e_e.valid_lo[3]) + k0

        dst_E = e_e.arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr
        cs_arr = cs_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        crx, cry, crz = axes(cs_arr, 1), axes(cs_arr, 2), axes(cs_arr, 3)
        uax, uay, uaz = axes(u1_arr, 1), axes(u1_arr, 2), axes(u1_arr, 3)
        ix_lo = max(first(crx), first(uax))
        ix_hi = min(last(crx), last(uax))
        iy_lo = max(first(cry), first(uay))
        iy_hi = min(last(cry), last(uay))
        iz_lo = max(first(crz), first(uaz))
        iz_hi = min(last(crz), last(uaz))

        any_active = false
        for dk in k_lo:0, dj in -1:0, di in -1:0
            ic = clamp(i + di, ix_lo, ix_hi)
            jc = clamp(j + dj, iy_lo, iy_hi)
            kc = is_f2d ? 0 : clamp(k + dk, iz_lo, iz_hi)
            @inbounds if Bit.is_kinetic_active(cs_arr[ic, jc, kc, 1])
                any_active = true
                break
            end
        end
        if !any_active
            z0 = zero(FT)
            o1 = one(FT)
            ux_s = z0
            uy_s = z0
            uz_s = z0
            bx_s = z0
            by_s = z0
            bz_s = z0
            cnt = z0
            for dk in k_lo:0, dj in -1:0, di in -1:0
                ic = clamp(i + di, ix_lo, ix_hi)
                jc = clamp(j + dj, iy_lo, iy_hi)
                kc = is_f2d ? 0 : clamp(k + dk, iz_lo, iz_hi)
                _, ux, uy, uz, bx1, by1, bz1, _, _ = _mhd_bulk_state(
                    u0_arr, u1_arr, ic, jc, kc, t_frac, has_snap, Eq,
                )
                b0f = _eval_fluid_b0_dev(
                    has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, ic, jc, kc,
                )
                ux_s += ux
                uy_s += uy
                uz_s += uz
                bx_s += bx1 + b0f[1]
                by_s += by1 + b0f[2]
                bz_s += bz1 + b0f[3]
                cnt += o1
            end
            inv_c = inv(cnt)
            ux_p = (ux_s * inv_c) * s_v
            uy_p = (uy_s * inv_c) * s_v
            uz_p = (uz_s * inv_c) * s_v
            bx_p = (bx_s * inv_c) * s_B
            by_p = (by_s * inv_c) * s_B
            bz_p = (bz_s * inv_c) * s_B
            @inbounds begin
                dst_E[i, j, k, 1] = -(uy_p * bz_p - uz_p * by_p)
                dst_E[i, j, k, 2] = -(uz_p * bx_p - ux_p * bz_p)
                dst_E[i, j, k, 3] = -(ux_p * by_p - uy_p * bx_p)
            end
        end
    end
end

function _gpu_pin_hybrid_stage_E!(
        node_E_mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        pgrid::PICGrid,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
    )::Nothing where {Eq}
    nlev = n_levels(fluid.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[lev + 1]
    src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
    cs = pgrid.cell_status[lev + 1]
    plo = _FT.(AMReX.prob_lo(fluid.grid, lev))
    dx = _FT.(AMReX.cell_size(fluid.grid, lev))
    is_f2d = pgrid.is_fake_2d
    k_lo = is_f2d ? 0 : -1

    d_e = _get_desc(node_E_mf)
    d_e.n_fabs == 0 && return nothing
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    d_cs = _get_desc(cs)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, src_u1)
    backend = KA.get_backend(d_e.entries)
    geom = AMReX.geometry(pgrid, lev)

    _with_ext_stream() do
        _launch_batched!(
            _pin_hybrid_stage_E_kernel!, backend, d_e,
            d_e.entries, d_u1.entries, d_u0.entries, d_cs.entries, d_b0tab.entries,
            plo, dx, phys_dev, Eq, _FT(bridge.s_v), _FT(bridge.s_B),
            _FT(t_frac), has_snap, has_fb0, use_tab_b0, is_f2d, k_lo,
        )
        AMReX.fill_boundary!(node_E_mf, geom)
    end
    return nothing
end

@kernel function _inject_hybrid_single_kernel!(
        u_entries,
        cs_entries,
        cb_entries,
        mom_entries,
        pe_entries,
        b0_entries,
        w_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        k_hi::Int,
        avg_w::FT,
        use_pe_eq::Bool,
        te::FT,
        p0_e::FT,
        inv_rho0_e::FT,
        gamma_e::FT,
        alpha::FT,
        bridge::_GpuBridge{FT},
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_pb0::Bool,
        has_blend::Bool,
        max_nz::Int,
    ) where {Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(u_entries, I, J, K_fab, max_nz)
    e_u = u_entries[fab_idx]
    nx = Int(e_u.valid_dims[1])
    ny = Int(e_u.valid_dims[2])
    nz = Int(e_u.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_u.valid_lo[1]) + i0 - 1
        j = Int(e_u.valid_lo[2]) + j0 - 1
        k = Int(e_u.valid_lo[3]) + k0

        u_arr = e_u.arr
        cs_arr = cs_entries[fab_idx].arr
        pic_b = cb_entries[fab_idx].arr
        pic_m = mom_entries[fab_idx].arr
        pe_arr = pe_entries[fab_idx].arr
        b0_arr = b0_entries[fab_idx].arr
        w_arr = w_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        z0 = zero(FT)
        inv3 = inv(FT(3))
        two = FT(2)
        @inbounds st = cs_arr[i, j, k, 1]
        if Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)
            rho_p, mx_p, my_p, mz_p, pxx_p, pyy_p, pzz_p, pxy_p, pxz_p, pyz_p =
                _pic_cell_moments_single(pic_m, i, j, k, k_hi, avg_w)
            if rho_p > FT(1.0e-12)
                @inbounds pe_p = use_pe_eq ? FT(pe_arr[i, j, k, 1]) :
                    polytropic_closure(rho_p, p0_e, inv_rho0_e, gamma_e, te)
                p_ion_p = (pxx_p + pyy_p + pzz_p) * inv3
                @inbounds begin
                    b0p1 = has_pb0 ? FT(b0_arr[i, j, k, 1]) : z0
                    b0p2 = has_pb0 ? FT(b0_arr[i, j, k, 2]) : z0
                    b0p3 = has_pb0 ? FT(b0_arr[i, j, k, 3]) : z0
                    bx_tot_p = FT(pic_b[i, j, k, 1]) + b0p1
                    by_tot_p = FT(pic_b[i, j, k, 2]) + b0p2
                    bz_tot_p = FT(pic_b[i, j, k, 3]) + b0p3
                end
                p_par_p = p_ion_p
                if use_aniso(Eq)
                    b2 = bx_tot_p * bx_tot_p + by_tot_p * by_tot_p + bz_tot_p * bz_tot_p
                    if b2 > FT(1.0e-24)
                        inv_b2 = inv(b2)
                        p_par_p = (
                            bx_tot_p * bx_tot_p * pxx_p +
                                by_tot_p * by_tot_p * pyy_p +
                                bz_tot_p * bz_tot_p * pzz_p +
                                two * (bx_tot_p * by_tot_p * pxy_p + bx_tot_p * bz_tot_p * pxz_p + by_tot_p * bz_tot_p * pyz_p)
                        ) * inv_b2
                    end
                end
                b0f = _eval_fluid_b0_dev(
                    has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, i, j, k,
                )
                @inbounds eff_alpha = has_blend ? alpha * FT(w_arr[i, j, k, 1]) : alpha
                if eff_alpha > z0
                    inv_m = bridge.inv_rho * bridge.inv_v
                    _write_fluid_feedback_cell!(
                        u_arr, i, j, k,
                        rho_p * bridge.inv_rho,
                        mx_p * inv_m, my_p * inv_m, mz_p * inv_m,
                        bx_tot_p * bridge.inv_B - b0f[1],
                        by_tot_p * bridge.inv_B - b0f[2],
                        bz_tot_p * bridge.inv_B - b0f[3],
                        p_ion_p * bridge.inv_P,
                        p_par_p * bridge.inv_P,
                        pe_p * bridge.inv_P,
                        eff_alpha, Eq,
                    )
                end
            end
        end
    end
end

@kernel function _inject_hybrid_multi_kernel!(
        u_entries,
        cs_entries,
        cb_entries,
        sp_mom_entries::NTuple{NS, AM},
        sp_neutral::NTuple{NS, Bool},
        pe_entries,
        b0_entries,
        w_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        k_hi::Int,
        avg_w::FT,
        use_pe_eq::Bool,
        te::FT,
        p0_e::FT,
        inv_rho0_e::FT,
        gamma_e::FT,
        alpha::FT,
        bridge::_GpuBridge{FT},
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_pb0::Bool,
        has_blend::Bool,
        max_nz::Int,
    ) where {NS, AM, Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(u_entries, I, J, K_fab, max_nz)
    e_u = u_entries[fab_idx]
    nx = Int(e_u.valid_dims[1])
    ny = Int(e_u.valid_dims[2])
    nz = Int(e_u.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_u.valid_lo[1]) + i0 - 1
        j = Int(e_u.valid_lo[2]) + j0 - 1
        k = Int(e_u.valid_lo[3]) + k0

        u_arr = e_u.arr
        cs_arr = cs_entries[fab_idx].arr
        pic_b = cb_entries[fab_idx].arr
        pe_arr = pe_entries[fab_idx].arr
        b0_arr = b0_entries[fab_idx].arr
        w_arr = w_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        z0 = zero(FT)
        inv3 = inv(FT(3))
        two = FT(2)
        @inbounds st = cs_arr[i, j, k, 1]
        if Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)
            rho_t = z0
            mx_t = z0
            my_t = z0
            mz_t = z0
            sxx = z0
            syy = z0
            szz = z0
            sxy = z0
            sxz = z0
            syz = z0
            for s in 1:NS
                sp_neutral[s] && continue
                sp_m = sp_mom_entries[s][fab_idx].arr
                rs, mxs, mys, mzs, pxxs, pyys, pzzs, pxys, pxzs, pyzs =
                    _pic_cell_moments_single(sp_m, i, j, k, k_hi, avg_w)
                rs > FT(1.0e-20) || continue
                inv_rs = inv(rs)
                rho_t += rs
                mx_t += mxs
                my_t += mys
                mz_t += mzs
                sxx += pxxs + mxs * mxs * inv_rs
                syy += pyys + mys * mys * inv_rs
                szz += pzzs + mzs * mzs * inv_rs
                sxy += pxys + mxs * mys * inv_rs
                sxz += pxzs + mxs * mzs * inv_rs
                syz += pyzs + mys * mzs * inv_rs
            end
            if rho_t > FT(1.0e-12)
                inv_rt = inv(rho_t)
                pxx_p = max(z0, sxx - mx_t * mx_t * inv_rt)
                pyy_p = max(z0, syy - my_t * my_t * inv_rt)
                pzz_p = max(z0, szz - mz_t * mz_t * inv_rt)
                pxy_p = sxy - mx_t * my_t * inv_rt
                pxz_p = sxz - mx_t * mz_t * inv_rt
                pyz_p = syz - my_t * mz_t * inv_rt

                @inbounds pe_p = use_pe_eq ? FT(pe_arr[i, j, k, 1]) :
                    polytropic_closure(rho_t, p0_e, inv_rho0_e, gamma_e, te)
                p_ion_p = (pxx_p + pyy_p + pzz_p) * inv3

                @inbounds begin
                    b0p1 = has_pb0 ? FT(b0_arr[i, j, k, 1]) : z0
                    b0p2 = has_pb0 ? FT(b0_arr[i, j, k, 2]) : z0
                    b0p3 = has_pb0 ? FT(b0_arr[i, j, k, 3]) : z0
                    bx_tot_p = FT(pic_b[i, j, k, 1]) + b0p1
                    by_tot_p = FT(pic_b[i, j, k, 2]) + b0p2
                    bz_tot_p = FT(pic_b[i, j, k, 3]) + b0p3
                end
                p_par_p = p_ion_p
                if use_aniso(Eq)
                    b2 = bx_tot_p * bx_tot_p + by_tot_p * by_tot_p + bz_tot_p * bz_tot_p
                    if b2 > FT(1.0e-24)
                        inv_b2 = inv(b2)
                        p_par_p = (
                            bx_tot_p * bx_tot_p * pxx_p +
                                by_tot_p * by_tot_p * pyy_p +
                                bz_tot_p * bz_tot_p * pzz_p +
                                two * (bx_tot_p * by_tot_p * pxy_p + bx_tot_p * bz_tot_p * pxz_p + by_tot_p * bz_tot_p * pyz_p)
                        ) * inv_b2
                    end
                end
                b0f = _eval_fluid_b0_dev(
                    has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, i, j, k,
                )
                @inbounds eff_alpha = has_blend ? alpha * FT(w_arr[i, j, k, 1]) : alpha
                if eff_alpha > z0
                    inv_m = bridge.inv_rho * bridge.inv_v
                    _write_fluid_feedback_cell!(
                        u_arr, i, j, k,
                        rho_t * bridge.inv_rho,
                        mx_t * inv_m, my_t * inv_m, mz_t * inv_m,
                        bx_tot_p * bridge.inv_B - b0f[1],
                        by_tot_p * bridge.inv_B - b0f[2],
                        bz_tot_p * bridge.inv_B - b0f[3],
                        p_ion_p * bridge.inv_P,
                        p_par_p * bridge.inv_P,
                        pe_p * bridge.inv_P,
                        eff_alpha, Eq,
                    )
                end
            end
        end
    end
end

function _gpu_inject_hybrid_to_fluid!(
        dst_u::AMReX.JlMultiFab,
        cs::AMReX.JliMultiFab,
        cB::AMReX.JlMultiFab,
        cPe::AMReX.JlMultiFab,
        b0_mf::AMReX.JlMultiFab,
        w_mf::AMReX.JlMultiFab,
        pic::HybridSimulation,
        fluid::FluidSolver{Eq},
        lev::Int,
        k_hi::Int,
        avg_w::Float64,
        use_pe_eq::Bool,
        te::Float64,
        p0_e::Float64,
        inv_rho0_e::Float64,
        gamma_e::Float64,
        alpha::Float64,
        bridge::UnitBridge,
        has_fluid_b0::Bool,
        has_pic_b0::Bool,
        has_blend::Bool,
    )::Nothing where {Eq}
    d_u = _get_desc(dst_u)
    d_u.n_fabs == 0 && return nothing
    d_cs = _get_desc(cs)
    d_cb = _get_desc(cB)
    d_pe = _get_desc(cPe)
    d_b0 = _get_desc(b0_mf)
    d_w = _get_desc(w_mf)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, cB)
    _ = has_fluid_b0
    backend = KA.get_backend(d_u.entries)
    plo = _FT.(AMReX.prob_lo(fluid.grid, lev))
    dx = _FT.(AMReX.cell_size(fluid.grid, lev))
    gbridge = _gpu_bridge(_FT, bridge)
    nspec = length(pic.species)

    _with_ext_stream() do
        if nspec == 1
            itot = nspec + 1
            d_m = _get_desc(pic.node_plasma[itot][lev + 1])
            _launch_batched!(
                _inject_hybrid_single_kernel!, backend, d_u,
                d_u.entries, d_cs.entries, d_cb.entries, d_m.entries,
                d_pe.entries, d_b0.entries, d_w.entries, d_b0tab.entries,
                plo, dx, phys_dev, Eq, k_hi, _FT(avg_w), use_pe_eq,
                _FT(te), _FT(p0_e), _FT(inv_rho0_e), _FT(gamma_e), _FT(alpha), gbridge,
                has_fb0, use_tab_b0, has_pic_b0, has_blend,
            )
        else
            sp_entries = ntuple(s -> _get_desc(pic.node_plasma[s][lev + 1]).entries, nspec)
            sp_neut = ntuple(s -> pic.species[s].config.is_neutral, nspec)
            _launch_batched!(
                _inject_hybrid_multi_kernel!, backend, d_u,
                d_u.entries, d_cs.entries, d_cb.entries, sp_entries, sp_neut,
                d_pe.entries, d_b0.entries, d_w.entries, d_b0tab.entries,
                plo, dx, phys_dev, Eq, k_hi, _FT(avg_w), use_pe_eq,
                _FT(te), _FT(p0_e), _FT(inv_rho0_e), _FT(gamma_e), _FT(alpha), gbridge,
                has_fb0, use_tab_b0, has_pic_b0, has_blend,
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Full-PIC Coupling Kernels
# ------------------------------------------------------------------------------

@kernel function _clear_node_region_bits_kernel!(ns_entries, max_nz::Int)
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(ns_entries, I, J, K_fab, max_nz)
    e = ns_entries[fab_idx]
    nx = Int(e.valid_dims[1])
    ny = Int(e.valid_dims[2])
    nz = Int(e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e.valid_lo[1]) + i0 - 1
        j = Int(e.valid_lo[2]) + j0 - 1
        k = Int(e.valid_lo[3]) + k0
        arr = e.arr
        @inbounds begin
            st = arr[i, j, k, 1]
            st = Bit.remove_kinetic_active(st)
            st = Bit.remove_kinetic_buffer(st)
            st = Bit.remove_pic_active(st)
            st = Bit.remove_pic_buffer(st)
            arr[i, j, k, 1] = st
        end
    end
end

function _gpu_clear_node_region_bits!(
        ns::AMReX.JliMultiFab,
        pgrid::PICGrid,
        lev::Int,
    )::Nothing
    d_ns = _get_desc(ns)
    d_ns.n_fabs == 0 && return nothing
    backend = KA.get_backend(d_ns.entries)
    geom = AMReX.geometry(pgrid, lev)
    _with_ext_stream() do
        _launch_batched!(_clear_node_region_bits_kernel!, backend, d_ns, d_ns.entries)
        AMReX.fill_boundary!(ns, geom)
    end
    return nothing
end

@inline function _eval_fluid_E_dev(
        u0_arr,
        u1_arr,
        ic::Int,
        jc::Int,
        kc::Int,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        b0_tab_arr,
        ::Type{Eq},
        bridge::_GpuBridge{FT},
        t_frac::FT,
        has_snap::Bool,
        has_fb0::Bool,
        use_tab_b0::Bool,
    )::NTuple{3, FT} where {Eq, P, FT <: AbstractFloat}
    if Eq <: MultiFluidEMEq
        _, _, _, ex, ey, ez = _multifluid_EM_cell(u0_arr, u1_arr, ic, jc, kc, t_frac, has_snap, Eq)
        return (ex * bridge.s_E, ey * bridge.s_E, ez * bridge.s_E)
    end
    _, ux, uy, uz, bx1, by1, bz1, _, _ = _mhd_bulk_state(u0_arr, u1_arr, ic, jc, kc, t_frac, has_snap, Eq)
    b0f = _eval_fluid_b0_dev(has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, ic, jc, kc)
    ux_p = ux * bridge.s_v
    uy_p = uy * bridge.s_v
    uz_p = uz * bridge.s_v
    bx_p = (bx1 + b0f[1]) * bridge.s_B
    by_p = (by1 + b0f[2]) * bridge.s_B
    bz_p = (bz1 + b0f[3]) * bridge.s_B
    return (
        -(uy_p * bz_p - uz_p * by_p),
        -(uz_p * bx_p - ux_p * bz_p),
        -(ux_p * by_p - uy_p * bx_p),
    )
end

@kernel function _copy_fluid_E_node_kernel!(
        e_entries,
        u1_entries,
        u0_entries,
        ns_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        bridge::_GpuBridge{FT},
        t_frac::FT,
        has_snap::Bool,
        has_fb0::Bool,
        use_tab_b0::Bool,
        overwrite_all::Bool,
        sponge_rate::FT,
        is_f2d::Bool,
        k_lo::Int,
        max_nz::Int,
    ) where {Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(e_entries, I, J, K_fab, max_nz)
    e_e = e_entries[fab_idx]
    nx = Int(e_e.valid_dims[1])
    ny = Int(e_e.valid_dims[2])
    nz = Int(e_e.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_e.valid_lo[1]) + i0 - 1
        j = Int(e_e.valid_lo[2]) + j0 - 1
        k = Int(e_e.valid_lo[3]) + k0

        dst_E = e_e.arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr
        ns_arr = ns_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        @inbounds nst = ns_arr[i, j, k, 1]
        if overwrite_all || !Bit.is_kinetic_active(nst)
            ux_lo, ux_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
            uy_lo, uy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
            uz_lo, uz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))
            z0 = zero(FT)
            o1 = one(FT)
            ex_s = z0
            ey_s = z0
            ez_s = z0
            cnt = z0
            for dk in k_lo:0, dj in -1:0, di in -1:0
                ic = clamp(i + di, ux_lo, ux_hi)
                jc = clamp(j + dj, uy_lo, uy_hi)
                kc = is_f2d ? 0 : clamp(k + dk, uz_lo, uz_hi)
                ex_c, ey_c, ez_c = _eval_fluid_E_dev(
                    u0_arr, u1_arr, ic, jc, kc, plo, dx, phys_dev, b0_tab_arr,
                    Eq, bridge, t_frac, has_snap, has_fb0, use_tab_b0,
                )
                ex_s += ex_c
                ey_s += ey_c
                ez_s += ez_c
                cnt += o1
            end
            inv_c = inv(cnt)
            te1 = ex_s * inv_c
            te2 = ey_s * inv_c
            te3 = ez_s * inv_c
            use_sponge = !overwrite_all && sponge_rate > z0
            @inbounds if use_sponge && Bit.is_kinetic_buffer(nst)
                om = o1 - sponge_rate
                dst_E[i, j, k, 1] = om * FT(dst_E[i, j, k, 1]) + sponge_rate * te1
                dst_E[i, j, k, 2] = om * FT(dst_E[i, j, k, 2]) + sponge_rate * te2
                dst_E[i, j, k, 3] = om * FT(dst_E[i, j, k, 3]) + sponge_rate * te3
            else
                dst_E[i, j, k, 1] = te1
                dst_E[i, j, k, 2] = te2
                dst_E[i, j, k, 3] = te3
            end
        end
    end
end

function _gpu_copy_fluid_E_to_node_mf!(
        dst_E_mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        pgrid::PICGrid,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        lev::Int,
        t_frac::Float64,
        overwrite_all::Bool,
    )::Nothing where {Eq}
    nlev = n_levels(fluid.grid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    src_u1 = fluid.state_new[lev + 1]
    src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
    ns = pgrid.node_status[lev + 1]
    plo = _FT.(AMReX.prob_lo(fluid.grid, lev))
    dx = _FT.(AMReX.cell_size(fluid.grid, lev))
    is_f2d = pgrid.is_fake_2d
    k_lo = is_f2d ? 0 : -1
    sponge_rate = _FT(cfg.sponge_rate)

    d_e = _get_desc(dst_E_mf)
    d_e.n_fabs == 0 && return nothing
    d_u1 = _get_desc(src_u1)
    d_u0 = _get_desc(src_u0)
    d_ns = _get_desc(ns)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, src_u1)
    backend = KA.get_backend(d_e.entries)
    geom = AMReX.geometry(pgrid, lev)

    _with_ext_stream() do
        _launch_batched!(
            _copy_fluid_E_node_kernel!, backend, d_e,
            d_e.entries, d_u1.entries, d_u0.entries, d_ns.entries, d_b0tab.entries,
            plo, dx, phys_dev, Eq, _gpu_bridge(_FT, bridge), _FT(t_frac), has_snap, has_fb0, use_tab_b0,
            overwrite_all, sponge_rate, is_f2d, k_lo,
        )
        AMReX.fill_boundary!(dst_E_mf, geom)
        apply_fake2d_k_clamp!(dst_E_mf, is_f2d)
    end
    return nothing
end

function _gpu_copy_fluid_B_to_fullpic!(
        dst_B_mf::AMReX.JlMultiFab,
        src_u1::AMReX.JlMultiFab,
        src_u0::AMReX.JlMultiFab,
        cs::AMReX.JliMultiFab,
        b0_mf::AMReX.JlMultiFab,
        fluid::FluidSolver{Eq},
        lev::Int,
        s_B::Float64,
        t_frac::Float64,
        has_snap::Bool,
        has_fluid_b0::Bool,
        has_pic_b0::Bool,
        overwrite_all::Bool,
        sponge_rate::Float64,
    )::Nothing where {Eq}
    return _gpu_copy_fluid_B_Pe_to_hybrid!(
        dst_B_mf, dst_B_mf, src_u1, src_u0, cs, b0_mf, fluid, lev,
        s_B, 0.0, 0.0, t_frac, has_snap, has_fluid_b0, has_pic_b0,
        false, overwrite_all, sponge_rate,
    )
end

@kernel function _fill_fullpic_mhd_seed_kernel!(
        r_entries,
        u_entries,
        uth_entries,
        u1_entries,
        u0_entries,
        ::Type{Eq},
        dx::NTuple{3, FT},
        m_frac::FT,
        p_frac::FT,
        en_scale::FT,
        drift_sign::FT,
        ion_frac::FT,
        elec_frac::FT,
        is_ion::Bool,
        s_rho::FT,
        s_v::FT,
        s_P::FT,
        s_B::FT,
        te_ti::FT,
        t_frac::FT,
        has_snap::Bool,
        is_f2d::Bool,
        max_nz::Int,
    ) where {Eq, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(r_entries, I, J, K_fab, max_nz)
    e_r = r_entries[fab_idx]
    nx = Int(e_r.valid_dims[1])
    ny = Int(e_r.valid_dims[2])
    nz = Int(e_r.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_r.valid_lo[1]) + i0 - 1
        j = Int(e_r.valid_lo[2]) + j0 - 1
        k = Int(e_r.valid_lo[3]) + k0

        r_arr = e_r.arr
        u_arr = u_entries[fab_idx].arr
        uth_arr = uth_entries[fab_idx].arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr

        ux_lo, ux_hi = first(axes(u1_arr, 1)), last(axes(u1_arr, 1))
        uy_lo, uy_hi = first(axes(u1_arr, 2)), last(axes(u1_arr, 2))
        uz_lo, uz_hi = first(axes(u1_arr, 3)), last(axes(u1_arr, 3))

        z0 = zero(FT)
        rmin = FT(1.0e-30)
        rho, ux, uy, uz, _, _, _, p, pe_mhd = _mhd_bulk_state(
            u0_arr, u1_arr, i, j, k, t_frac, has_snap, Eq,
        )
        rho_tot_p = max(rmin, rho * s_rho)
        rho_s = max(rmin, m_frac * rho_tot_p)

        ip = min(i + 1, ux_hi)
        im = max(i - 1, ux_lo)
        jp = min(j + 1, uy_hi)
        jm = max(j - 1, uy_lo)
        kp = is_f2d ? 0 : min(k + 1, uz_hi)
        km = is_f2d ? 0 : max(k - 1, uz_lo)
        inv_dx_fd = ip > im ? inv(FT(ip - im) * dx[1]) : z0
        inv_dy_fd = jp > jm ? inv(FT(jp - jm) * dx[2]) : z0
        inv_dz_fd = (!is_f2d && kp > km) ? inv(FT(kp - km) * dx[3]) : z0

        dbz_dy = (
            _mhd_val(u0_arr, u1_arr, i, jp, k, iBz(Eq), t_frac, has_snap) -
                _mhd_val(u0_arr, u1_arr, i, jm, k, iBz(Eq), t_frac, has_snap)
        ) * s_B * inv_dy_fd
        dby_dz = is_f2d ? z0 : (
            _mhd_val(u0_arr, u1_arr, i, j, kp, iBy(Eq), t_frac, has_snap) -
                _mhd_val(u0_arr, u1_arr, i, j, km, iBy(Eq), t_frac, has_snap)
        ) * s_B * inv_dz_fd
        dbx_dz = is_f2d ? z0 : (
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

        inv_fourpi = FT(inv(4.0 * pi))
        jx_p = (dbz_dy - dby_dz) * inv_fourpi
        jy_p = (dbx_dz - dbz_dx) * inv_fourpi
        jz_p = (dby_dx - dbx_dy) * inv_fourpi

        ene = en_scale * rho_tot_p
        du_scale = (ene > rmin && (ion_frac > z0 && elec_frac > z0)) ?
            (drift_sign / ene) : z0
        p_species = is_ion ? (_mhd_pi_value(p, Eq, te_ti) * s_P * p_frac) :
            (_mhd_pe_value(p, pe_mhd, Eq, te_ti) * s_P * p_frac)
        vth = sqrt(max(z0, p_species / rho_s))

        @inbounds begin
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

function _gpu_fill_fullpic_mhd_seed!(
        state::MhdFullPicAdapterState,
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        species_idx::Int,
    )::Nothing where {Eq}
    pgrid = pic.grid
    nlev = n_levels(pgrid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    sp = pic.species[species_idx].config
    m_frac = state.species_mass_frac[species_idx]
    is_ion = sp.charge >= 0.0
    drift_sign = is_ion ? state.elec_frac : -state.ion_frac
    p_frac = is_ion ?
        (state.ion_frac > 0.0 ? m_frac / state.ion_frac : 1.0) :
        (state.elec_frac > 0.0 ? m_frac / state.elec_frac : 1.0)
    en_scale = state.ion_frac * state.qm_ion
    is_f2d = pgrid.is_fake_2d

    _with_ext_stream() do
        for lev in 0:(nlev - 1)
            src_u1 = fluid.state_new[lev + 1]
            src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
            dx = _FT.(AMReX.cell_size(pgrid, lev))
            d_r = _get_desc(state.seed_rho[lev + 1])
            d_r.n_fabs == 0 && continue
            d_u = _get_desc(state.seed_u[lev + 1])
            d_uth = _get_desc(state.seed_uth[lev + 1])
            d_u1 = _get_desc(src_u1)
            d_u0 = _get_desc(src_u0)
            backend = KA.get_backend(d_r.entries)
            _launch_batched!(
                _fill_fullpic_mhd_seed_kernel!, backend, d_r,
                d_r.entries, d_u.entries, d_uth.entries, d_u1.entries, d_u0.entries,
                Eq, dx, _FT(m_frac), _FT(p_frac), _FT(en_scale), _FT(drift_sign),
                _FT(state.ion_frac), _FT(state.elec_frac), is_ion,
                _FT(bridge.s_rho), _FT(bridge.s_v), _FT(bridge.s_P), _FT(bridge.s_B),
                _FT(cfg.Te_Ti_ratio), _FT(t_frac), has_snap, is_f2d,
            )
        end
    end
    return nothing
end

@kernel function _fill_fullpic_multifluid_seed_kernel!(
        r_entries,
        u_entries,
        uth_entries,
        u1_entries,
        u0_entries,
        ::Type{Eq},
        f::Int,
        m_frac::FT,
        s_rho::FT,
        s_v::FT,
        s_P::FT,
        t_frac::FT,
        has_snap::Bool,
        max_nz::Int,
    ) where {Eq, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(r_entries, I, J, K_fab, max_nz)
    e_r = r_entries[fab_idx]
    nx = Int(e_r.valid_dims[1])
    ny = Int(e_r.valid_dims[2])
    nz = Int(e_r.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_r.valid_lo[1]) + i0 - 1
        j = Int(e_r.valid_lo[2]) + j0 - 1
        k = Int(e_r.valid_lo[3]) + k0

        r_arr = e_r.arr
        u_arr = u_entries[fab_idx].arr
        uth_arr = uth_entries[fab_idx].arr
        u1_arr = u1_entries[fab_idx].arr
        u0_arr = u0_entries[fab_idx].arr

        z0 = zero(FT)
        rho, ux, uy, uz, pxx, pyy, pzz = _multifluid_species_prim(
            u0_arr, u1_arr, i, j, k, f, t_frac, has_snap, Eq,
        )
        rho_s = max(FT(1.0e-30), m_frac * rho * s_rho)
        inv_r = inv(rho_s)
        @inbounds begin
            r_arr[i, j, k, 1] = rho_s
            u_arr[i, j, k, 1] = ux * s_v
            u_arr[i, j, k, 2] = uy * s_v
            u_arr[i, j, k, 3] = uz * s_v
            uth_arr[i, j, k, 1] = sqrt(max(z0, m_frac * pxx * s_P * inv_r))
            uth_arr[i, j, k, 2] = sqrt(max(z0, m_frac * pyy * s_P * inv_r))
            uth_arr[i, j, k, 3] = sqrt(max(z0, m_frac * pzz * s_P * inv_r))
        end
    end
end

function _gpu_fill_fullpic_multifluid_seed!(
        state::MhdFullPicAdapterState,
        fluid::FluidSolver{Eq},
        pic::FullPICSimulation,
        snapshot::MhdTimeSnapshot,
        bridge::UnitBridge,
        cfg::CouplingConfig,
        t_frac::Float64,
        species_idx::Int,
    )::Nothing where {Eq}
    pgrid = pic.grid
    nlev = n_levels(pgrid)
    has_snap = snapshot.valid && cfg.time_interp_mhd && length(snapshot.state_t0) == nlev
    f = state.species_to_fluid[species_idx]
    m_frac = state.species_mass_frac[species_idx]

    _with_ext_stream() do
        for lev in 0:(nlev - 1)
            src_u1 = fluid.state_new[lev + 1]
            src_u0 = has_snap ? snapshot.state_t0[lev + 1] : src_u1
            d_r = _get_desc(state.seed_rho[lev + 1])
            d_r.n_fabs == 0 && continue
            d_u = _get_desc(state.seed_u[lev + 1])
            d_uth = _get_desc(state.seed_uth[lev + 1])
            d_u1 = _get_desc(src_u1)
            d_u0 = _get_desc(src_u0)
            backend = KA.get_backend(d_r.entries)
            _launch_batched!(
                _fill_fullpic_multifluid_seed_kernel!, backend, d_r,
                d_r.entries, d_u.entries, d_uth.entries, d_u1.entries, d_u0.entries,
                Eq, f, _FT(m_frac), _FT(bridge.s_rho), _FT(bridge.s_v), _FT(bridge.s_P), _FT(t_frac), has_snap,
            )
        end
    end
    return nothing
end

@kernel function _inject_fullpic_mhd_kernel!(
        u_entries,
        cs_entries,
        cb_entries,
        sp_mom_entries::NTuple{NS, AM},
        sp_neutral::NTuple{NS, Bool},
        sp_neg::NTuple{NS, Bool},
        b0_entries,
        w_entries,
        b0_tab_entries,
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        k_hi::Int,
        avg_w::FT,
        alpha::FT,
        bridge::_GpuBridge{FT},
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_pb0::Bool,
        has_blend::Bool,
        max_nz::Int,
    ) where {NS, AM, Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(u_entries, I, J, K_fab, max_nz)
    e_u = u_entries[fab_idx]
    nx = Int(e_u.valid_dims[1])
    ny = Int(e_u.valid_dims[2])
    nz = Int(e_u.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_u.valid_lo[1]) + i0 - 1
        j = Int(e_u.valid_lo[2]) + j0 - 1
        k = Int(e_u.valid_lo[3]) + k0

        u_arr = e_u.arr
        cs_arr = cs_entries[fab_idx].arr
        pic_b = cb_entries[fab_idx].arr
        b0_arr = b0_entries[fab_idx].arr
        w_arr = w_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        z0 = zero(FT)
        inv3 = inv(FT(3))
        two = FT(2)
        @inbounds st = cs_arr[i, j, k, 1]
        if Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)
            rho_t = z0
            mx_t = z0
            my_t = z0
            mz_t = z0
            sxx = z0
            syy = z0
            szz = z0
            sxy = z0
            sxz = z0
            syz = z0
            pe_sum = z0
            for s in 1:NS
                sp_neutral[s] && continue
                sp_m = sp_mom_entries[s][fab_idx].arr
                rs, mxs, mys, mzs, pxxs, pyys, pzzs, pxys, pxzs, pyzs =
                    _pic_cell_moments_single(sp_m, i, j, k, k_hi, avg_w)
                rs > FT(1.0e-20) || continue
                inv_rs = inv(rs)
                rho_t += rs
                mx_t += mxs
                my_t += mys
                mz_t += mzs
                sxx += pxxs + mxs * mxs * inv_rs
                syy += pyys + mys * mys * inv_rs
                szz += pzzs + mzs * mzs * inv_rs
                sxy += pxys + mxs * mys * inv_rs
                sxz += pxzs + mxs * mzs * inv_rs
                syz += pyzs + mys * mzs * inv_rs
                if sp_neg[s]
                    pe_sum += (pxxs + pyys + pzzs) * inv3
                end
            end
            if rho_t > FT(1.0e-12)
                inv_rt = inv(rho_t)
                pxx_p = max(z0, sxx - mx_t * mx_t * inv_rt)
                pyy_p = max(z0, syy - my_t * my_t * inv_rt)
                pzz_p = max(z0, szz - mz_t * mz_t * inv_rt)
                pxy_p = sxy - mx_t * my_t * inv_rt
                pxz_p = sxz - mx_t * mz_t * inv_rt
                pyz_p = syz - my_t * mz_t * inv_rt

                p_tot_p = (pxx_p + pyy_p + pzz_p) * inv3
                p_ion_or_tot = use_pe(Eq) ? max(z0, p_tot_p - pe_sum) : p_tot_p
                pe_p = use_pe(Eq) ? pe_sum : z0

                @inbounds begin
                    b0p1 = has_pb0 ? FT(b0_arr[i, j, k, 1]) : z0
                    b0p2 = has_pb0 ? FT(b0_arr[i, j, k, 2]) : z0
                    b0p3 = has_pb0 ? FT(b0_arr[i, j, k, 3]) : z0
                    bx_tot_p = FT(pic_b[i, j, k, 1]) + b0p1
                    by_tot_p = FT(pic_b[i, j, k, 2]) + b0p2
                    bz_tot_p = FT(pic_b[i, j, k, 3]) + b0p3
                end
                p_par_p = p_ion_or_tot
                if use_aniso(Eq)
                    b2 = bx_tot_p * bx_tot_p + by_tot_p * by_tot_p + bz_tot_p * bz_tot_p
                    if b2 > FT(1.0e-24)
                        inv_b2 = inv(b2)
                        p_par_p = (
                            bx_tot_p * bx_tot_p * pxx_p +
                                by_tot_p * by_tot_p * pyy_p +
                                bz_tot_p * bz_tot_p * pzz_p +
                                two * (bx_tot_p * by_tot_p * pxy_p + bx_tot_p * bz_tot_p * pxz_p + by_tot_p * bz_tot_p * pyz_p)
                        ) * inv_b2
                    end
                end
                b0f = _eval_fluid_b0_dev(
                    has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, i, j, k,
                )
                @inbounds eff_alpha = has_blend ? alpha * FT(w_arr[i, j, k, 1]) : alpha
                if eff_alpha > z0
                    inv_m = bridge.inv_rho * bridge.inv_v
                    _write_fluid_feedback_cell!(
                        u_arr, i, j, k,
                        rho_t * bridge.inv_rho,
                        mx_t * inv_m, my_t * inv_m, mz_t * inv_m,
                        bx_tot_p * bridge.inv_B - b0f[1],
                        by_tot_p * bridge.inv_B - b0f[2],
                        bz_tot_p * bridge.inv_B - b0f[3],
                        p_ion_or_tot * bridge.inv_P,
                        p_par_p * bridge.inv_P,
                        pe_p * bridge.inv_P,
                        eff_alpha, Eq,
                    )
                end
            end
        end
    end
end

function _gpu_inject_fullpic_mhd_to_fluid!(
        dst_u::AMReX.JlMultiFab,
        cs::AMReX.JliMultiFab,
        cB::AMReX.JlMultiFab,
        b0_mf::AMReX.JlMultiFab,
        w_mf::AMReX.JlMultiFab,
        pic::FullPICSimulation,
        fluid::FluidSolver{Eq},
        lev::Int,
        k_hi::Int,
        avg_w::Float64,
        alpha::Float64,
        bridge::UnitBridge,
        has_fluid_b0::Bool,
        has_pic_b0::Bool,
        has_blend::Bool,
    )::Nothing where {Eq}
    d_u = _get_desc(dst_u)
    d_u.n_fabs == 0 && return nothing
    d_cs = _get_desc(cs)
    d_cb = _get_desc(cB)
    d_b0 = _get_desc(b0_mf)
    d_w = _get_desc(w_mf)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, cB)
    _ = has_fluid_b0
    backend = KA.get_backend(d_u.entries)
    plo = _FT.(AMReX.prob_lo(fluid.grid, lev))
    dx = _FT.(AMReX.cell_size(fluid.grid, lev))
    nspec = length(pic.species)
    sp_entries = ntuple(s -> _get_desc(pic.node_plasma[s][lev + 1]).entries, nspec)
    sp_neut = ntuple(s -> pic.species[s].config.is_neutral, nspec)
    sp_neg = ntuple(s -> pic.species[s].config.charge < 0.0, nspec)

    _with_ext_stream() do
        _launch_batched!(
            _inject_fullpic_mhd_kernel!, backend, d_u,
            d_u.entries, d_cs.entries, d_cb.entries, sp_entries, sp_neut, sp_neg,
            d_b0.entries, d_w.entries, d_b0tab.entries,
            plo, dx, phys_dev, Eq, k_hi, _FT(avg_w), _FT(alpha), _gpu_bridge(_FT, bridge),
            has_fb0, use_tab_b0, has_pic_b0, has_blend,
        )
    end
    return nothing
end

@kernel function _inject_fullpic_multifluid_kernel!(
        u_entries,
        cs_entries,
        cb_entries,
        b0_entries,
        ne_entries,
        w_entries,
        b0_tab_entries,
        sp_mom_entries::NTuple{NS, AM},
        sp_s2f::NTuple{NS, Int},
        sp_neutral::NTuple{NS, Bool},
        plo::NTuple{3, FT},
        dx::NTuple{3, FT},
        phys_dev::P,
        ::Type{Eq},
        nf::Int,
        k_hi::Int,
        avg_w::FT,
        alpha::FT,
        bridge::_GpuBridge{FT},
        has_fb0::Bool,
        use_tab_b0::Bool,
        has_pb0::Bool,
        has_blend::Bool,
        max_nz::Int,
    ) where {NS, AM, Eq, P, FT <: AbstractFloat}
    I, J, K_fab = @index(Global, NTuple)
    fab_idx, i0, j0, k0 = _batched_cell_coords(u_entries, I, J, K_fab, max_nz)
    e_u = u_entries[fab_idx]
    nx = Int(e_u.valid_dims[1])
    ny = Int(e_u.valid_dims[2])
    nz = Int(e_u.valid_dims[3])
    if i0 <= nx && j0 <= ny && k0 < nz
        i = Int(e_u.valid_lo[1]) + i0 - 1
        j = Int(e_u.valid_lo[2]) + j0 - 1
        k = Int(e_u.valid_lo[3]) + k0

        u_arr = e_u.arr
        cs_arr = cs_entries[fab_idx].arr
        pic_b = cb_entries[fab_idx].arr
        b0_arr = b0_entries[fab_idx].arr
        pic_e = ne_entries[fab_idx].arr
        w_arr = w_entries[fab_idx].arr
        b0_tab_arr = b0_tab_entries[fab_idx].arr

        z0 = zero(FT)
        o1 = one(FT)
        inv3 = inv(FT(3))
        two = FT(2)
        @inbounds st = cs_arr[i, j, k, 1]
        if Bit.is_true_leaf(st) && Bit.is_kinetic_active(st)
            @inbounds eff_alpha = has_blend ? alpha * FT(w_arr[i, j, k, 1]) : alpha
            if eff_alpha > z0
                om = o1 - eff_alpha
                @inbounds begin
                    b0p1 = has_pb0 ? FT(b0_arr[i, j, k, 1]) : z0
                    b0p2 = has_pb0 ? FT(b0_arr[i, j, k, 2]) : z0
                    b0p3 = has_pb0 ? FT(b0_arr[i, j, k, 3]) : z0
                    bx_p = FT(pic_b[i, j, k, 1]) + b0p1
                    by_p = FT(pic_b[i, j, k, 2]) + b0p2
                    bz_p = FT(pic_b[i, j, k, 3]) + b0p3
                end
                b2 = bx_p * bx_p + by_p * by_p + bz_p * bz_p
                b0f = _eval_fluid_b0_dev(
                    has_fb0, use_tab_b0, phys_dev, b0_tab_arr, plo, dx, i, j, k,
                )

                ex_s = z0
                ey_s = z0
                ez_s = z0
                @inbounds for dk in 0:k_hi, dj in 0:1, di in 0:1
                    ex_s += FT(pic_e[i + di, j + dj, k + dk, 1])
                    ey_s += FT(pic_e[i + di, j + dj, k + dk, 2])
                    ez_s += FT(pic_e[i + di, j + dj, k + dk, 3])
                end

                inv_B = bridge.inv_B
                inv_E = bridge.inv_E
                inv_rho = bridge.inv_rho
                inv_m = inv_rho * bridge.inv_v
                inv_P = bridge.inv_P

                @inbounds begin
                    u_arr[i, j, k, iBx(Eq)] = om * FT(u_arr[i, j, k, iBx(Eq)]) + eff_alpha * (bx_p * inv_B - b0f[1])
                    u_arr[i, j, k, iBy(Eq)] = om * FT(u_arr[i, j, k, iBy(Eq)]) + eff_alpha * (by_p * inv_B - b0f[2])
                    u_arr[i, j, k, iBz(Eq)] = om * FT(u_arr[i, j, k, iBz(Eq)]) + eff_alpha * (bz_p * inv_B - b0f[3])
                    u_arr[i, j, k, iEx(Eq)] = om * FT(u_arr[i, j, k, iEx(Eq)]) + eff_alpha * ((ex_s * avg_w) * inv_E)
                    u_arr[i, j, k, iEy(Eq)] = om * FT(u_arr[i, j, k, iEy(Eq)]) + eff_alpha * ((ey_s * avg_w) * inv_E)
                    u_arr[i, j, k, iEz(Eq)] = om * FT(u_arr[i, j, k, iEz(Eq)]) + eff_alpha * ((ez_s * avg_w) * inv_E)
                end

                for f in 1:nf
                    rho_f = z0
                    mx_f = z0
                    my_f = z0
                    mz_f = z0
                    sxx = z0
                    syy = z0
                    szz = z0
                    sxy = z0
                    sxz = z0
                    syz = z0
                    for s in 1:NS
                        (sp_s2f[s] == f && !sp_neutral[s]) || continue
                        sp_m = sp_mom_entries[s][fab_idx].arr
                        rs, mxs, mys, mzs, pxxs, pyys, pzzs, pxys, pxzs, pyzs =
                            _pic_cell_moments_single(sp_m, i, j, k, k_hi, avg_w)
                        rs > FT(1.0e-20) || continue
                        inv_rs = inv(rs)
                        rho_f += rs
                        mx_f += mxs
                        my_f += mys
                        mz_f += mzs
                        sxx += pxxs + mxs * mxs * inv_rs
                        syy += pyys + mys * mys * inv_rs
                        szz += pzzs + mzs * mzs * inv_rs
                        sxy += pxys + mxs * mys * inv_rs
                        sxz += pxzs + mxs * mzs * inv_rs
                        syz += pyzs + mys * mzs * inv_rs
                    end
                    rho_f > FT(1.0e-12) || continue
                    inv_rf = inv(rho_f)
                    pxx_p = max(z0, sxx - mx_f * mx_f * inv_rf)
                    pyy_p = max(z0, syy - my_f * my_f * inv_rf)
                    pzz_p = max(z0, szz - mz_f * mz_f * inv_rf)
                    pxy_p = sxy - mx_f * my_f * inv_rf
                    pxz_p = sxz - mx_f * mz_f * inv_rf
                    pyz_p = syz - my_f * mz_f * inv_rf
                    p_par_p = (pxx_p + pyy_p + pzz_p) * inv3
                    if b2 > FT(1.0e-24)
                        inv_b2 = inv(b2)
                        p_par_p = (
                            bx_p * bx_p * pxx_p +
                                by_p * by_p * pyy_p +
                                bz_p * bz_p * pzz_p +
                                two * (bx_p * by_p * pxy_p + bx_p * bz_p * pxz_p + by_p * bz_p * pyz_p)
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
    end
end

function _gpu_inject_fullpic_multifluid_to_fluid!(
        dst_u::AMReX.JlMultiFab,
        cs::AMReX.JliMultiFab,
        cB::AMReX.JlMultiFab,
        b0_mf::AMReX.JlMultiFab,
        nE::AMReX.JlMultiFab,
        w_mf::AMReX.JlMultiFab,
        pic::FullPICSimulation,
        fluid::FluidSolver{Eq},
        state::MhdFullPicAdapterState,
        lev::Int,
        k_hi::Int,
        avg_w::Float64,
        alpha::Float64,
        bridge::UnitBridge,
        has_fluid_b0::Bool,
        has_pic_b0::Bool,
        has_blend::Bool,
    )::Nothing where {Eq}
    d_u = _get_desc(dst_u)
    d_u.n_fabs == 0 && return nothing
    d_cs = _get_desc(cs)
    d_cb = _get_desc(cB)
    d_b0 = _get_desc(b0_mf)
    d_ne = _get_desc(nE)
    d_w = _get_desc(w_mf)
    has_fb0, use_tab_b0, phys_dev, d_b0tab = _device_b0_args(fluid, lev, cB)
    _ = has_fluid_b0
    backend = KA.get_backend(d_u.entries)
    plo = _FT.(AMReX.prob_lo(fluid.grid, lev))
    dx = _FT.(AMReX.cell_size(fluid.grid, lev))
    nf = _multifluid_nf(Eq)
    nspec = length(pic.species)
    sp_entries = ntuple(s -> _get_desc(pic.node_plasma[s][lev + 1]).entries, nspec)
    sp_s2f = ntuple(s -> state.species_to_fluid[s], nspec)
    sp_neut = ntuple(s -> pic.species[s].config.is_neutral, nspec)

    _with_ext_stream() do
        _launch_batched!(
            _inject_fullpic_multifluid_kernel!, backend, d_u,
            d_u.entries, d_cs.entries, d_cb.entries, d_b0.entries,
            d_ne.entries, d_w.entries, d_b0tab.entries,
            sp_entries, sp_s2f, sp_neut,
            plo, dx, phys_dev, Eq, nf, k_hi, _FT(avg_w), _FT(alpha), _gpu_bridge(_FT, bridge),
            has_fb0, use_tab_b0, has_pic_b0, has_blend,
        )
    end
    return nothing
end
