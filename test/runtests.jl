using AMReX: AMReX
using Exosphere: CartesianNeutralGrid, GriddedNeutralField, Photoionization, TwoWayCoupling
using IonosphereElectrodynamics: IonosphereConfig, IonosphereSolver, UniformConductance
using LingXiaoBase: AbstractGeoShape, AbstractRegionDetector, Bit, BoxShape, DynamicRegionShape,
    HermiteUnits, HybridUnits, MhdUnits, NormalizedUnits, PhysicalUnits, SphereShape, contains_point,
    gll_basis, grid, simulation_step, simulation_time, units
using LingXiaoBoltzX: LingXiaoBoltzX, Simulation as BoltzXSimulation
using LingXiaoCoupling
using LingXiaoFluid: AmrConfig, BCConfig, BC_FLOAT, BC_INFLOW, BC_PERIODIC, FLUX_LINDE, FLUX_RUSANOV,
    FiveMomentEq, FiveMomentPhysics, FluidExosphereSource, FluidGrid, FluidSolver, GridConfig,
    LIMITER_MC3, LIMITER_MINMOD, MhdAnisoPEq, MhdEq, MhdHypEq, MhdPeEq, MhdPhysics, MultiIon2Eq,
    MultiIonPhysics, SolverConfig, TenMomentEq, TenMomentPhysics, fill_ghost_cells!, iBx, iBy, iBz,
    iP, iPe, iPpar, iRho, init_state!, n_levels, register_refine_shape!
using LingXiaoHermite: HermiteSimulation, HermiteSpecies, extract_hermite_moments!,
    init_maxwellian!
using LingXiaoPIC: BODY_IONOSPHERE, ExplicitPICSimulation, ExplicitSolverConfig, FieldBCConfig,
    HybridSimulation, HybridSolverConfig, ImplicitPICSimulation, ImplicitSolverConfig, LingXiaoPIC,
    PICGrid, ReactionSet, SourceParticles, SpeciesConfig, apply_node_E_bc!,
    init_particles_maxwellian!, GridConfig as PICGridConfig
using LingXiaoTest: run_hygiene_checks, verify_api_coverage
using Random: Random
using StaticArrays: SVector
using Test: @inferred, @test, @testset, @test_throws

function _make_coupled_sim(;
        max_level::Int = 0,
        n_cells::NTuple{3, Int} = (16, 16, 1),
        max_grid_size::Int = 8,
        feedback_alpha::Float64 = 0.5,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        refine_shapes::Vector{AbstractGeoShape} = max_level > 0 ? AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))] : AbstractGeoShape[],
        buffer_width::Float64 = 0.125,
        use_threading::Bool = Threads.nthreads() > 1,
    )
    gcfg = GridConfig(
        n_cells = n_cells,
        prob_lo = (0.0, 0.0, 0.0),
        prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true),
        max_level = max_level,
        ref_ratio = 2,
        max_grid_size = max_grid_size,
        blocking_factor = 4,
        n_ghost = 2,
    )
    fgrid = FluidGrid(gcfg; refine_shapes = refine_shapes)
    phys = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
    scfg = SolverConfig(
        n_order = 2,
        flux = FLUX_RUSANOV,
        limiter = LIMITER_MINMOD,
        cfl = 0.4,
        use_threading = use_threading,
    )
    acfg = AmrConfig(
        regrid_interval = 1,
        refine_shapes = refine_shapes,
        grad_var = 1,
        grad_threshold = 0.15,
    )
    fluid = FluidSolver(
        fgrid, phys;
        solver_cfg = scfg,
        amr_cfg = acfg,
        bc_cfg = BCConfig(
            xlo = BC_PERIODIC, xhi = BC_PERIODIC,
            ylo = BC_PERIODIC, yhi = BC_PERIODIC,
            zlo = BC_PERIODIC, zhi = BC_PERIODIC,
        ),
    )
    init_state!(
        fluid,
        (x, y, z) -> SVector(
            1.0 + 0.05 * cos(2π * x),
            0.02 * sin(2π * y),
            0.02 * cos(2π * x),
            0.0,
            1.0,
            0.1 * sin(2π * x),
            0.0,
            0.2,
        );
        is_primitive = true,
    )

    sp_cfgs = [
        SpeciesConfig(
            name = "proton",
            charge = 1.0,
            mass = 1.0,
            ppc = (2, 2, 1),
            density = 1.0,
            u_bulk = (0.0, 0.0, 0.0),
            u_th = (0.05, 0.05, 0.05),
        ),
    ]
    return CoupledMhdPicSimulation(
        fluid, sp_cfgs;
        pic_shapes = pic_shapes,
        buffer_width = buffer_width,
        feedback_alpha = feedback_alpha,
    )
end

@testset "LingXiaoCoupling.jl Test Suite" begin
    @testset "Package Hygiene & API Coverage" begin
        run_hygiene_checks(LingXiaoCoupling)
        cov = verify_api_coverage(
            LingXiaoCoupling, joinpath(@__DIR__, "..");
            ignore = Set([:get_timer, :print_timer, :reset_timer!]),
        )
        @test isempty(cov.missing_docstrings)
    end

    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end
    try
        let
            @testset "Shared AmrCore & Bit Status Marking" begin
                coupled = _make_coupled_sim(;
                    pic_shapes = [
                        BoxShape((0.25, 0.25, -1.0), (0.5, 0.5, 2.0)),
                        SphereShape((0.75, 0.75, 0.5), 0.125),
                    ],
                    buffer_width = 0.125,
                )
                @test coupled.fluid.grid.amr === coupled.pic.grid.amr
                @test shared_amr(coupled) === coupled.fluid.grid.amr
                @test verify_shared_grid(coupled.fluid.grid, coupled.pic.grid)
                @test primary_solver(coupled) === coupled.fluid
                @test secondary_solver(coupled) === coupled.pic
                @test coupling_region(coupled) === coupled.region
                @test coupled.pic_shapes === coupled.region.shapes
                @test coupled.buffer_width == 0.125
                @test grid(coupled) === coupled.fluid.grid
                @test units(coupled) === coupled.fluid.units
                @test simulation_step(coupled) == 0
                @test simulation_time(coupled) == 0.0

                r_empty = CouplingRegion(; buffer_width = 0.25)
                @test r_empty.shapes === () && r_empty.buffer_width == 0.25
                r_single = CouplingRegion(SphereShape((0.0, 0.0, 0.0), 1.0); buffer_width = 0.1)
                @test length(r_single.shapes) == 1 && r_single.buffer_width == 0.1
                r_vec = CouplingRegion(AbstractGeoShape[BoxShape((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))]; buffer_width = 0.2)
                @test isconcretetype(typeof(r_vec)) && r_vec.buffer_width == 0.2

                n_active_f = 0
                n_buf_f = 0
                n_active_p = 0
                n_buf_p = 0
                mismatch = false
                fcs = coupled.fluid.grid.cell_status[1]
                pcs = coupled.pic.grid.cell_status[1]
                AMReX.each_fab(fcs) do mfi, vbx, fa
                    pa = AMReX.iarray4(pcs, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        af = Bit.is_pic_active(fa[i, j, k, 1])
                        bf = Bit.is_pic_buffer(fa[i, j, k, 1])
                        ap = Bit.is_pic_active(pa[i, j, k, 1])
                        bp = Bit.is_pic_buffer(pa[i, j, k, 1])
                        af && (n_active_f += 1)
                        bf && (n_buf_f += 1)
                        ap && (n_active_p += 1)
                        bp && (n_buf_p += 1)
                        (af != ap || bf != bp) && (mismatch = true)
                    end
                end
                @test n_active_f > 0
                @test n_buf_f > 0
                @test n_active_f == n_active_p
                @test n_buf_f == n_buf_p
                @test !mismatch
            end

            @testset "One-Way & Two-Way Coupled Time Stepping + Timers" begin
                coupled_two = _make_coupled_sim(; feedback_alpha = 0.5)
                dt = 0.002
                for s in 1:3
                    ret = step!(coupled_two, dt)
                    @test ret == dt
                    @test simulation_step(coupled_two) == s
                    @test isapprox(simulation_time(coupled_two), s * dt; rtol = 1.0e-12)
                end

                all_finite = true
                rho_pos = true
                AMReX.each_fab(coupled_two.fluid.state_new[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        arr[i, j, k, 1] > 0.0 || (rho_pos = false)
                        for c in 1:size(arr, 4)
                            isfinite(arr[i, j, k, c]) || (all_finite = false)
                        end
                    end
                end
                AMReX.each_fab(coupled_two.pic.node_E[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx, c in 1:3
                        isfinite(arr[i, j, k, c]) || (all_finite = false)
                    end
                end
                @test all_finite
                @test rho_pos

                @test get_timer(coupled_two) === coupled_two.timer
                txt = sprint(print_timer, coupled_two)
                @test occursin("step!", txt)
                reset_timer!(coupled_two)

                coupled_one = _make_coupled_sim(; feedback_alpha = 0.0)
                step!(coupled_one, dt)
                @test simulation_step(coupled_one) == 1
            end

            @testset "Multi-Level AMR regrid_coupled! & Particle Conservation" begin
                coupled_amr = _make_coupled_sim(; max_level = 1, feedback_alpha = 0.5)
                @test n_levels(coupled_amr.fluid.grid) == 2
                @test n_levels(coupled_amr.pic.grid) == 2

                np_before = Int(AMReX.total_number_of_particles(coupled_amr.pic.species[1].pc))
                @test np_before > 0

                step!(coupled_amr, 0.001)
                regrid_coupled!(coupled_amr, simulation_time(coupled_amr))

                @test n_levels(coupled_amr.fluid.grid) == 2
                @test n_levels(coupled_amr.pic.grid) == 2
                np_after = Int(AMReX.total_number_of_particles(coupled_amr.pic.species[1].pc))
                @test np_after == np_before

                step!(coupled_amr, 0.001)
                @test simulation_step(coupled_amr) == 2
                @test Int(AMReX.total_number_of_particles(coupled_amr.pic.species[1].pc)) == np_before
            end

            @testset "Type Stability, couple! Dispatch & Zero/Minimal Allocations" begin
                coupled_perf = _make_coupled_sim(;
                    max_level = 1,
                    pic_shapes = [
                        BoxShape((0.25, 0.25, -1.0), (0.5, 0.5, 2.0)),
                        SphereShape((0.75, 0.75, 0.5), 0.125),
                    ],
                    buffer_width = 0.125,
                    feedback_alpha = 0.5,
                )
                @test coupled_perf isa AbstractSharedGridCoupling

                # Warmup all entry points
                mark_pic_region!(coupled_perf)
                extract_pic_coupling_state!(coupled_perf, 0)
                inject_pic_feedback!(coupled_perf, 0)
                couple!(coupled_perf, :fluid_to_pic; overwrite_all = false)
                couple!(coupled_perf, :pic_to_fluid; alpha = 0.5)
                couple!(coupled_perf, :both; overwrite_all = false, alpha = 0.5)
                step!(coupled_perf, 0.001)

                @test @inferred(mark_pic_region!(coupled_perf)) === coupled_perf
                @test @inferred(sync_fluid_to_pic!(coupled_perf; overwrite_all = false)) === coupled_perf
                @test @inferred(sync_pic_to_fluid!(coupled_perf; alpha = 0.5)) === coupled_perf
                @test @inferred(step!(coupled_perf, 0.001)) == 0.001
                @test_throws ArgumentError couple!(coupled_perf, :invalid)

                @test (@allocated mark_pic_region!(coupled_perf)) == 0
                @test (@allocated sync_pic_to_fluid!(coupled_perf; alpha = 0.5)) == 0
                if Threads.nthreads() == 1
                    @test (@allocated extract_pic_coupling_state!(coupled_perf, 0)) == 0
                    @test (@allocated inject_pic_feedback!(coupled_perf, 0)) == 0
                    @test (@allocated sync_fluid_to_pic!(coupled_perf; overwrite_all = false)) <= 512
                else
                    coupled_ser = _make_coupled_sim(;
                        max_level = 1,
                        pic_shapes = [
                            BoxShape((0.25, 0.25, -1.0), (0.5, 0.5, 2.0)),
                            SphereShape((0.75, 0.75, 0.5), 0.125),
                        ],
                        buffer_width = 0.125,
                        feedback_alpha = 0.5,
                        use_threading = false,
                    )
                    extract_pic_coupling_state!(coupled_ser, 0)
                    inject_pic_feedback!(coupled_ser, 0)
                    @test (@allocated extract_pic_coupling_state!(coupled_ser, 0)) == 0
                    @test (@allocated inject_pic_feedback!(coupled_ser, 0)) == 0
                    @test sync_fluid_to_pic!(coupled_perf; overwrite_all = false) === coupled_perf
                end
            end

            @testset "UnitBridge Exact Conversions" begin
                b_norm = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); secondary_kind = :pic)
                @test b_norm.s_B ≈ sqrt(4.0 * π)
                @test b_norm.s_E ≈ sqrt(4.0 * π)
                @test b_norm.s_J ≈ 1.0 / sqrt(4.0 * π)
                @test b_norm.s_t == 1.0 && b_norm.s_P == 1.0
                @test inv(b_norm).s_B ≈ 1.0 / sqrt(4.0 * π)

                mu = MhdUnits(; L0 = 1.0e6, rho0 = 1.67262192369e-21, U0 = 1.0e5)
                pu = LingXiaoCoupling._default_pic_physical_units(mu)
                b_phys = build_unit_bridge(mu, pu; secondary_kind = :pic)
                @test b_phys.s_B ≈ mu.B0 / pu.B0
                @test b_phys.s_J ≈ mu.J0 / pu.J0
                @test b_phys.s_t * b_phys.inv_t ≈ 1.0

                p5 = FiveMomentPhysics(FiveMomentEq{2}; c_light = 10.0)
                b_5m = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); primary_phys = p5, secondary_kind = :pic)
                @test b_5m.s_t ≈ 10.0
                @test b_5m.s_v ≈ 0.1
                @test b_5m.s_P ≈ 0.01
                @test b_5m.s_B ≈ sqrt(4.0 * π) / 10.0
                @test b_5m.s_E ≈ sqrt(4.0 * π) / 100.0

                hu = HybridUnits()
                mu_h = MhdUnits(; L0 = hu.di, rho0 = hu.n0 * hu.m_i, U0 = hu.vA)
                b_hyb = build_unit_bridge(mu_h, hu; secondary_kind = :boltzx)
                @test b_hyb.s_t ≈ 1.0 rtol = 1.0e-12
                @test b_hyb.s_B ≈ 1.0 rtol = 1.0e-12

                hmu = HermiteUnits(; n0 = 1.0e7, wpe_wce = 2.0, mass_ratio = 25.0)
                b_hm = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); secondary_kind = :hermite, wpe_wce = 2.0, mass_ratio = 25.0)
                @test b_hm.s_t ≈ 10.0
                @test b_hm.s_rho ≈ 25.0
                @test b_hm.s_P ≈ 0.25
                @test b_hm.s_B ≈ 1.0
                @test b_hm.s_J ≈ 0.5
                mu_hm = MhdUnits(; L0 = hmu.L0, rho0 = hmu.n0 * hmu.m_i, U0 = hmu.U0 / (hmu.wpe_wce * sqrt(hmu.mass_ratio)))
                b_hm_phys = build_unit_bridge(mu_hm, hmu; secondary_kind = :hermite)
                @test b_hm_phys.s_t ≈ 10.0 rtol = 1.0e-12
                @test b_hm_phys.s_B ≈ 1.0 rtol = 1.0e-12
            end

            @testset "Hybrid-PIC Equilibrium, Multi-Eq Feedback, SDF & Region Seeding" begin
                # 1. NormalizedUnits Uniform Magnetized Equilibrium (UnitBridge sqrt(4pi) check!)
                gcfg = GridConfig(
                    n_cells = (16, 16, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true),
                    max_level = 0,
                    max_grid_size = 8,
                    blocking_factor = 4,
                    n_ghost = 2,
                )
                fgrid = FluidGrid(gcfg)
                phys = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
                fluid_eq = FluidSolver(
                    fgrid, phys;
                    solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                    bc_cfg = BCConfig(
                        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                    ),
                )
                b0_val = 1.0
                p_val = 0.5
                init_state!(
                    fluid_eq,
                    (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, b0_val, 0.0, 0.0, p_val);
                    is_primitive = true,
                )
                # Cold ion + electron-pressure equilibrium (Te = p_val / rho = 0.5) tests exact UnitBridge balance
                sp_eq = [
                    SpeciesConfig(
                        name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
                        density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0),
                    ),
                ]
                cfg_eq = CouplingConfig(
                    feedback_alpha = 1.0,
                    blend_width = 0.1,
                    subcycle_mode = :auto,
                    n_subcycles = 1,
                    time_interp_mhd = true,
                    init_region_only = true,
                    prune_exterior_particles = true,
                    buffer_refresh_interval = 1,
                )
                coupled_eq = CoupledMhdPicSimulation(
                    fluid_eq, sp_eq;
                    pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                    buffer_width = 0.125,
                    config = cfg_eq,
                    pic_solver_cfg = HybridSolverConfig(electron_temperature = p_val, use_hall = true, use_upwind = false),
                )
                @test Int(AMReX.total_number_of_particles(coupled_eq.pic.species[1].pc)) < 16 * 16 * 4
                for _ in 1:3
                    step!(coupled_eq, 0.002)
                end
                max_db = 0.0
                max_dp = 0.0
                AMReX.each_fab(fluid_eq.state_new[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        max_db = max(max_db, abs(arr[i, j, k, iBx(MhdEq)] - b0_val))
                        max_dp = max(max_dp, abs(arr[i, j, k, iP(MhdEq)] - p_val))
                    end
                end
                @test max_db < 1.0e-12
                @test max_dp < 1.0e-12

                # 1b. Non-uniform pressure-balanced current sheet (verifies sqrt(4pi) JxB = grad(P) across boundary)
                Random.seed!(42)
                fg_cs = FluidGrid(gcfg)
                fl_cs = FluidSolver(
                    fg_cs, phys;
                    solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                    bc_cfg = BCConfig(
                        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                    ),
                )
                # Smooth periodic By(x) = 0.4 * sin(2pi x), P(x) = 1.0 - 0.5 * By(x)^2 (exact grad(P) = J x B in mu0=1)
                init_state!(
                    fl_cs,
                    (x, y, z) -> begin
                        byv = 0.4 * sin(2π * x)
                        SVector(1.0, 0.0, 0.0, 0.0, 0.2, byv, 0.0, 1.0 - 0.5 * byv * byv)
                    end;
                    is_primitive = true,
                )
                sp_cs = [
                    SpeciesConfig(
                        name = "proton", charge = 1.0, mass = 1.0, ppc = (4, 4, 1),
                        density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01),
                    ),
                ]
                coupled_cs = CoupledMhdPicSimulation(
                    fl_cs, sp_cs;
                    pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                    buffer_width = 0.125,
                    config = CouplingConfig(
                        feedback_alpha = 0.5, blend_width = 0.0625, n_subcycles = 2,
                        init_region_only = true, buffer_refresh_interval = 1,
                        Te_Ti_ratio = 100.0,
                    ),
                    pic_solver_cfg = HybridSolverConfig(
                        use_electron_pressure_eq = true, electron_temperature = 1.0,
                        use_hall = true, use_upwind = false,
                    ),
                )
                for _ in 1:2
                    step!(coupled_cs, 0.001)
                end
                max_u_cs = 0.0
                AMReX.each_fab(fl_cs.state_new[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        max_u_cs = max(max_u_cs, abs(arr[i, j, k, 2]) / arr[i, j, k, 1])
                    end
                end
                @test max_u_cs < 0.02

                # 2. Generic CoupledSimulation + MhdPeEq + MhdAnisoPEq + MultiIon2Eq dispatch checks
                for (EqT, phys_t) in (
                        (MhdPeEq, MhdPhysics(MhdPeEq; gamma = 5.0 / 3.0)),
                        (MhdAnisoPEq, MhdPhysics(MhdAnisoPEq; gamma = 5.0 / 3.0)),
                        (MultiIon2Eq, MultiIonPhysics(MultiIon2Eq; gamma = 5.0 / 3.0)),
                    )
                    fg = FluidGrid(gcfg)
                    fl = FluidSolver(fg, phys_t)
                    if EqT === MhdPeEq
                        init_state!(fl, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.25, 0.25); is_primitive = true)
                    elseif EqT === MhdAnisoPEq
                        init_state!(fl, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.5); is_primitive = true)
                    else
                        init_state!(fl, (x, y, z) -> SVector(0.5, 0.0, 0.0, 0.0, 0.25, 0.5, 0.0, 0.0, 0.0, 0.25, 1.0, 0.0, 0.0); is_primitive = true)
                    end
                    pg = PICGrid(fg.amr, PICGridConfig(n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_grid_size = 8, n_ghost = 2))
                    hpic = HybridSimulation(pg, sp_eq; solver_cfg = HybridSolverConfig(use_electron_pressure_eq = (EqT === MhdPeEq)))
                    init_particles_maxwellian!(hpic.species[1], pg)
                    csim = CoupledSimulation(
                        fl, hpic;
                        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                        buffer_width = 0.125,
                        config = CouplingConfig(feedback_alpha = 0.5, blend_width = 0.0625, n_subcycles = 2),
                    )
                    @test step!(csim, 0.001) == 0.001
                    @test simulation_step(csim) == 1
                end
            end

            @testset "Stage 2: Full-PIC (Implicit & Explicit) + Multi-Fluid Coupling" begin
                gcfg_fp = GridConfig(
                    n_cells = (16, 16, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true),
                    max_level = 0,
                    max_grid_size = 8,
                    n_ghost = 2,
                )
                scfg_fp = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4)
                bc_per = BCConfig(
                    xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                    ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                    zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                )
                sp_fp = [
                    SpeciesConfig(
                        name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
                        density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02),
                    ),
                    SpeciesConfig(
                        name = "electron", charge = -1.0, mass = 0.04, ppc = (2, 2, 1),
                        density = 0.04, u_bulk = (0.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1),
                    ),
                ]
                shape_fp = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),)

                # 1. MHD <-> ImplicitPICSimulation (full-domain & region-only Dirichlet lifting)
                for reg_shapes in ((), shape_fp)
                    fg = FluidGrid(gcfg_fp)
                    fl = FluidSolver(fg, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_fp, bc_cfg = bc_per)
                    init_state!(fl, (x, y, z) -> SVector(1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2); is_primitive = true)
                    csim = CoupledMhdImplicitPicSimulation(
                        fl, sp_fp;
                        pic_shapes = reg_shapes,
                        buffer_width = isempty(reg_shapes) ? 0.0 : 0.125,
                        config = CouplingConfig(
                            feedback_alpha = 0.5,
                            n_subcycles = 2,
                            init_region_only = !isempty(reg_shapes),
                            prune_exterior_particles = false,
                        ),
                        pic_solver_cfg = ImplicitSolverConfig(
                            tol = 1.0e-8, max_iter = 100, charge_conserving = false, correct_divE = true,
                        ),
                    )
                    @test secondary_solver(csim) isa ImplicitPICSimulation
                    @test csim.primary.grid.amr === csim.secondary.grid.amr
                    @test step!(csim, 0.002) == 0.002
                    @test simulation_step(csim) == 1
                    @test isfinite(compute_kinetic_dt(csim))
                    all_ok = true
                    AMReX.each_fab(csim.secondary.node_E[1]) do _, vbx, arr
                        rx, ry, rz = AMReX.bounds(vbx)
                        for c in 1:3, k in rz, j in ry, i in rx
                            isfinite(arr[i, j, k, c]) || (all_ok = false)
                        end
                    end
                    @test all_ok
                    if !isempty(reg_shapes)
                        # Check exterior nodes hold exact E_MHD = -u x B = (0, +0.1 * sqrt(4pi), 0)
                        ey_ext = 0.1 * sqrt(4.0 * pi)
                        ext_ok = true
                        ns1 = csim.secondary.grid.node_status[1]
                        AMReX.each_fab(csim.secondary.node_E[1]) do mfi, vbx, arr
                            ns_arr = AMReX.iarray4(ns1, mfi)
                            rx, ry, rz = AMReX.bounds(vbx)
                            for k in rz, j in ry, i in rx
                                if !Bit.is_kinetic_active(ns_arr[i, j, k, 1])
                                    isapprox(arr[i, j, k, 2], ey_ext; atol = 1.0e-10) || (ext_ok = false)
                                end
                            end
                        end
                        @test ext_ok
                    end
                end

                # 2. MHD <-> ExplicitPICSimulation (region-only)
                fg_ex = FluidGrid(gcfg_fp)
                fl_ex = FluidSolver(fg_ex, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_fp, bc_cfg = bc_per)
                init_state!(fl_ex, (x, y, z) -> SVector(1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2); is_primitive = true)
                csim_ex = CoupledMhdExplicitPicSimulation(
                    fl_ex, sp_fp;
                    pic_shapes = shape_fp,
                    buffer_width = 0.125,
                    config = CouplingConfig(
                        feedback_alpha = 0.5,
                        n_subcycles = 1,
                        init_region_only = true,
                        prune_exterior_particles = false,
                    ),
                    pic_solver_cfg = ExplicitSolverConfig(n_subcycle = 2, use_predictor_corrector = false),
                )
                @test secondary_solver(csim_ex) isa ExplicitPICSimulation
                @test step!(csim_ex, 0.001) == 0.001
                @test isfinite(compute_kinetic_dt(csim_ex))

                # 3. FiveMomentEq & TenMomentEq <-> ImplicitPICSimulation
                for (EqT, phys_mf, st_fn) in (
                        (
                            FiveMomentEq{2},
                            FiveMomentPhysics(FiveMomentEq{2}; gamma = 5.0 / 3.0, q_over_m = (1.0, -25.0), c_light = 10.0),
                            (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.05, 0.04, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                        ),
                        (
                            TenMomentEq{2},
                            TenMomentPhysics(TenMomentEq{2}; q_over_m = (1.0, -25.0), c_light = 10.0),
                            (x, y, z) -> SVector(
                                1.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.05, 0.0, 0.05,
                                0.04, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.05, 0.0, 0.05,
                                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            ),
                        ),
                    )
                    fg_m = FluidGrid(gcfg_fp)
                    fl_m = FluidSolver(fg_m, phys_mf; solver_cfg = scfg_fp, bc_cfg = bc_per)
                    init_state!(fl_m, st_fn; is_primitive = true)
                    # Convert q/m from FLX to PIC: (q/m)_P = (q/m)_F / sqrt(4pi)
                    sp_mf = [
                        SpeciesConfig(
                            name = "ion", charge = 1.0 / sqrt(4.0 * pi), mass = 1.0, ppc = (2, 2, 1),
                            density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01),
                        ),
                        SpeciesConfig(
                            name = "electron", charge = -1.0 / sqrt(4.0 * pi), mass = 0.04, ppc = (2, 2, 1),
                            density = 0.04, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                        ),
                    ]
                    csim_mf = CoupledMhdImplicitPicSimulation(
                        fl_m, sp_mf;
                        pic_shapes = shape_fp,
                        buffer_width = 0.125,
                        config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2, init_region_only = true, prune_exterior_particles = false),
                        pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 100, charge_conserving = false),
                    )
                    @test isapprox(unit_bridge(csim_mf).s_t, 10.0; rtol = 1.0e-12)
                    @test isapprox(unit_bridge(csim_mf).s_B, sqrt(4.0 * pi) / 10.0; rtol = 1.0e-12)
                    @test step!(csim_mf, 0.01) == 0.01
                    @test simulation_step(csim_mf) == 1
                end

                # 4. 2-level AMR regrid_coupled! with ImplicitPICSimulation
                ref_s = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
                gcfg_amr = GridConfig(
                    n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), max_level = 1, ref_ratio = 2,
                    max_grid_size = 8, blocking_factor = 4, n_ghost = 2,
                )
                fg_amr = FluidGrid(gcfg_amr; refine_shapes = ref_s)
                acfg_amr = AmrConfig(regrid_interval = 1, refine_shapes = ref_s, grad_var = 1, grad_threshold = 0.15)
                fl_amr = FluidSolver(fg_amr, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_fp, amr_cfg = acfg_amr, bc_cfg = bc_per)
                init_state!(fl_amr, (x, y, z) -> SVector(1.0 + 0.05 * cos(2π * x), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2); is_primitive = true)
                csim_amr = CoupledMhdImplicitPicSimulation(
                    fl_amr, sp_fp;
                    pic_shapes = shape_fp, buffer_width = 0.125,
                    config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2, init_region_only = false, prune_exterior_particles = false),
                    pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 100, charge_conserving = false),
                )
                np_i0 = Int(AMReX.total_number_of_particles(csim_amr.secondary.species[1].pc))
                np_e0 = Int(AMReX.total_number_of_particles(csim_amr.secondary.species[2].pc))
                @test step!(csim_amr, 0.001) == 0.001
                regrid_coupled!(csim_amr, simulation_time(csim_amr))
                @test Int(AMReX.total_number_of_particles(csim_amr.secondary.species[1].pc)) == np_i0
                @test Int(AMReX.total_number_of_particles(csim_amr.secondary.species[2].pc)) == np_e0
                @test step!(csim_amr, 0.001) == 0.001
            end

            @testset "FV <-> GLL DG Transfer Operators" begin
                for (ND, P) in ((1, 3), (2, 3), (3, 2))
                    b = gll_basis(Val(P), Float64)
                    nn = P^ND
                    nx, ny, nz = 4, ND >= 2 ? 4 : 1, ND == 3 ? 4 : 1
                    src = zeros(Float64, nx, ny, nz, 1)
                    dst = zeros(Float64, nx, ny, nz, nn)
                    for k in 1:nz, j in 1:ny, i in 1:nx
                        src[i, j, k, 1] = 2.0 + 0.3 * i + (ND >= 2 ? 0.2 * j : 0.0) + (ND == 3 ? 0.1 * k : 0.0)
                    end
                    for k in 1:nz, j in 1:ny, i in 1:nx
                        fv_to_dg_gll!(dst, src, i, j, k, b.ξ, Val(ND); order = 2, src_comp = 1, scale = 1.5)
                        avg = dg_gll_to_fv(dst, i, j, k, b.w, Val(ND))
                        @test isapprox(avg, 1.5 * src[i, j, k, 1]; rtol = 1.0e-13, atol = 1.0e-13)
                    end
                    # Verify interior linear slope matches 0.5 * slope * xi at GLL endpoints
                    if ND == 1
                        @test isapprox(dst[2, 1, 1, 1], 1.5 * (src[2, 1, 1, 1] - 0.15); atol = 1.0e-13)
                        @test isapprox(dst[2, 1, 1, P], 1.5 * (src[2, 1, 1, 1] + 0.15); atol = 1.0e-13)
                    elseif ND == 2
                        @test isapprox(dst[2, 2, 1, 1], 1.5 * (src[2, 2, 1, 1] - 0.15 - 0.1); atol = 1.0e-13)
                        @test isapprox(dst[2, 2, 1, P * P], 1.5 * (src[2, 2, 1, 1] + 0.15 + 0.1); atol = 1.0e-13)
                    end
                end
            end

            @testset "Stage 3: Shared-Grid MHD <-> BoltzX (Hybrid-Vlasov DG)" begin
                bc_per = BCConfig(
                    xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                    ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                    zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                )
                scfg_bx = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4)

                # 1. 1D dense equilibrium
                gcfg_1d = GridConfig(
                    n_cells = (8, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
                    blocking_factor = 4, n_ghost = 2,
                )
                fg_1d = FluidGrid(gcfg_1d)
                fl_1d = FluidSolver(fg_1d, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_bx, bc_cfg = bc_per)
                init_state!(fl_1d, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0); is_primitive = true)
                csim_1d = CoupledMhdBoltzXSimulation(
                    fl_1d;
                    Nv = (6, 6, 6), v_bounds = (-5.0, 5.0), P = 2, Pv = 4, Bx0 = 1.0,
                    pic_shapes = (BoxShape((0.25, -1.0, -1.0), (0.75, 2.0, 2.0)),),
                    buffer_width = 0.125, feedback_alpha = 0.5, n_subcycles = 2, sparse = false,
                )
                @test csim_1d isa CoupledSimulation{<:FluidSolver, <:BoltzXSimulation}
                @test csim_1d.primary.grid.amr === csim_1d.secondary.grid.amr
                @test isfinite(compute_kinetic_dt(csim_1d))
                @test step!(csim_1d, 0.002) == 0.002
                @test simulation_step(csim_1d) == 1
                eq_ok_1d = true
                AMReX.each_fab(csim_1d.primary.state_new[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        rho = arr[i, j, k, iRho(MhdEq)]
                        (isfinite(rho) && isapprox(rho, 1.0; atol = 1.0e-3)) || (eq_ok_1d = false)
                        isfinite(arr[i, j, k, iBx(MhdEq)]) || (eq_ok_1d = false)
                    end
                end
                @test eq_ok_1d

                # 2. 2D dense and sparse coupled Alfven perturbation
                for use_sparse in (false, true)
                    gcfg_2d = GridConfig(
                        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                        is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
                        blocking_factor = 4, n_ghost = 2,
                    )
                    fg_2d = FluidGrid(gcfg_2d)
                    fl_2d = FluidSolver(fg_2d, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_bx, bc_cfg = bc_per)
                    init_state!(
                        fl_2d,
                        (x, y, z) -> SVector(
                            1.0, 0.02 * sin(2π * x), 0.02 * cos(2π * x), 0.0,
                            0.0, 0.02 * sin(2π * x), 1.0, 0.5,
                        );
                        is_primitive = true,
                    )
                    csim_2d = CoupledMhdBoltzXSimulation(
                        fl_2d;
                        Nv = (4, 4, 4), v_bounds = (-4.0, 4.0), P = 2, Pv = 3, Bx0 = 0.0,
                        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                        buffer_width = 0.125, feedback_alpha = 0.5, n_subcycles = 2,
                        sparse = use_sparse, adapt_sparse = false,
                    )
                    @test csim_2d.primary.grid.amr === csim_2d.secondary.grid.amr
                    @test step!(csim_2d, 0.001) == 0.001
                    ok_2d = true
                    AMReX.each_fab(csim_2d.primary.state_new[1]) do _, vbx, arr
                        rx, ry, rz = AMReX.bounds(vbx)
                        for k in rz, j in ry, i in rx
                            for c in 1:8
                                isfinite(arr[i, j, k, c]) || (ok_2d = false)
                            end
                            arr[i, j, k, iRho(MhdEq)] > 0.5 || (ok_2d = false)
                        end
                    end
                    @test ok_2d
                end

                # 3. 2-level AMR regrid_coupled! with BoltzX
                ref_bx = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
                gcfg_bamr = GridConfig(
                    n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), max_level = 1, ref_ratio = 2,
                    max_grid_size = 4, blocking_factor = 4, n_ghost = 2,
                )
                fg_bamr = FluidGrid(gcfg_bamr; refine_shapes = ref_bx)
                acfg_bamr = AmrConfig(regrid_interval = 1, refine_shapes = ref_bx, grad_var = 1, grad_threshold = 0.15)
                fl_bamr = FluidSolver(
                    fg_bamr, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
                    solver_cfg = scfg_bx, amr_cfg = acfg_bamr, bc_cfg = bc_per,
                )
                init_state!(
                    fl_bamr,
                    (x, y, z) -> SVector(1.0 + 0.05 * cos(2π * x), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5);
                    is_primitive = true,
                )
                csim_bamr = CoupledMhdBoltzXSimulation(
                    fl_bamr;
                    Nv = (4, 4, 4), v_bounds = (-4.0, 4.0), P = 2, Pv = 3, Bx0 = 0.0,
                    pic_shapes = ref_bx, buffer_width = 0.125,
                    feedback_alpha = 0.5, n_subcycles = 2, sparse = false,
                )
                @test n_levels(csim_bamr.secondary.grid) == n_levels(csim_bamr.primary.grid)
                @test step!(csim_bamr, 0.001) == 0.001
                regrid_coupled!(csim_bamr, simulation_time(csim_bamr))
                @test n_levels(csim_bamr.secondary.grid) == n_levels(csim_bamr.primary.grid)
                @test step!(csim_bamr, 0.001) == 0.001
            end

            @testset "Stage 4: Shared-Grid MHD <-> Hermite (AW-Hermite DG)" begin
                # 1. Analytical extract_hermite_moments! round-trip check
                sp_e_m = HermiteSpecies(:e; q = -1.0, m = 1.0, Nv = (3, 3, 3), alpha = (0.5, 0.5, 0.5))
                sp_i_m = HermiteSpecies(:i; q = 1.0, m = 25.0, Nv = (3, 3, 3), alpha = (0.2, 0.2, 0.2))
                hsim_m = HermiteSimulation(;
                    dim = 1, N_cells = (4,), x_bounds = ((0.0, 1.0),),
                    species = [sp_e_m, sp_i_m], P = 2, max_grid_size = 4, wpe_wce = 2.0,
                )
                init_maxwellian!(hsim_m, 1; density = 1.5, Vx = 0.05, Vy = -0.02, Vz = 0.01, vTx = 0.25, vTy = 0.30, vTz = 0.20)
                init_maxwellian!(hsim_m, 2; density = 1.5, Vx = 0.02, Vy = 0.01, Vz = -0.01, vTx = 0.08, vTy = 0.10, vTz = 0.09)
                ba_m = AMReX.box_array(hsim_m.grid, 0)
                dm_m = AMReX.dist_map(hsim_m.grid, 0)
                nn_m = hsim_m.grid.P
                alloc_m() = AMReX.MultiFab(ba_m, dm_m, nn_m, 0)
                m_rho, m_mx, m_my, m_mz = alloc_m(), alloc_m(), alloc_m(), alloc_m()
                m_pxx, m_pyy, m_pzz = alloc_m(), alloc_m(), alloc_m()
                m_pxy, m_pxz, m_pyz, m_pe = alloc_m(), alloc_m(), alloc_m(), alloc_m()
                extract_hermite_moments!(
                    m_rho, m_mx, m_my, m_mz, m_pxx, m_pyy, m_pzz, m_pxy, m_pxz, m_pyz,
                    hsim_m.species_states, hsim_m.grid; pe_mf = m_pe,
                )
                rho_exp = 1.5 * (1.0 + 25.0)
                mx_exp = 1.5 * (1.0 * 0.05 + 25.0 * 0.02)
                my_exp = 1.5 * (1.0 * (-0.02) + 25.0 * 0.01)
                mz_exp = 1.5 * (1.0 * 0.01 + 25.0 * (-0.01))
                # Center-of-mass pressure tensor includes drift difference term m_e m_i n / rho_tot * Δu_a Δu_b
                m_red = (1.5 * 1.0 * 25.0) / 26.0
                pxx_exp = 1.5 * (1.0 * 0.25^2 + 25.0 * 0.08^2) + m_red * (0.05 - 0.02)^2
                pxy_exp = m_red * (0.05 - 0.02) * (-0.02 - 0.01)
                pe_exp = 1.5 * 1.0 * (0.25^2 + 0.30^2 + 0.20^2) / 3.0
                mom_ok = true
                AMReX.each_fab(m_rho) do mfi, vbx, r_a
                    rx, ry, rz = AMReX.bounds(vbx)
                    mx_a = AMReX.array4(m_mx, mfi)
                    my_a = AMReX.array4(m_my, mfi)
                    mz_a = AMReX.array4(m_mz, mfi)
                    pxx_a = AMReX.array4(m_pxx, mfi)
                    pxy_a = AMReX.array4(m_pxy, mfi)
                    pe_a = AMReX.array4(m_pe, mfi)
                    for k in rz, j in ry, i in rx, s in 1:nn_m
                        isapprox(r_a[i, j, k, s], rho_exp; rtol = 1.0e-12) || (mom_ok = false)
                        isapprox(mx_a[i, j, k, s], mx_exp; rtol = 1.0e-12) || (mom_ok = false)
                        isapprox(my_a[i, j, k, s], my_exp; rtol = 1.0e-12) || (mom_ok = false)
                        isapprox(mz_a[i, j, k, s], mz_exp; rtol = 1.0e-12) || (mom_ok = false)
                        isapprox(pxx_a[i, j, k, s], pxx_exp; rtol = 1.0e-12) || (mom_ok = false)
                        isapprox(pxy_a[i, j, k, s], pxy_exp; rtol = 1.0e-12, atol = 1.0e-14) || (mom_ok = false)
                        isapprox(pe_a[i, j, k, s], pe_exp; rtol = 1.0e-12) || (mom_ok = false)
                    end
                end
                @test mom_ok

                bc_per = BCConfig(
                    xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                    ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                    zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                )
                scfg_h = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4)

                # 2. 1D MHD <-> Hermite equilibrium
                gcfg_h1 = GridConfig(
                    n_cells = (8, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
                    blocking_factor = 4, n_ghost = 2,
                )
                fg_h1 = FluidGrid(gcfg_h1)
                fl_h1 = FluidSolver(fg_h1, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_h, bc_cfg = bc_per)
                init_state!(fl_h1, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5); is_primitive = true)
                csim_h1 = CoupledMhdHermiteSimulation(
                    fl_h1;
                    Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
                    pic_shapes = (BoxShape((0.25, -1.0, -1.0), (0.75, 2.0, 2.0)),),
                    buffer_width = 0.125, feedback_alpha = 0.5,
                )
                @test csim_h1 isa CoupledSimulation{<:FluidSolver, <:HermiteSimulation}
                @test csim_h1.primary.grid.amr === csim_h1.secondary.grid.amr
                @test csim_h1.secondary.grid.coupling_level == 0
                @test isfinite(compute_kinetic_dt(csim_h1))
                @test step!(csim_h1, 0.0002) == 0.0002
                @test simulation_step(csim_h1) == 1
                eq_h1_ok = true
                AMReX.each_fab(csim_h1.primary.state_new[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        rho = arr[i, j, k, iRho(MhdEq)]
                        (isfinite(rho) && isapprox(rho, 1.0; atol = 1.0e-5)) || (eq_h1_ok = false)
                        isfinite(arr[i, j, k, iBx(MhdEq)]) || (eq_h1_ok = false)
                    end
                end
                @test eq_h1_ok

                # 3. 2D MHD <-> Hermite perturbation
                gcfg_h2 = GridConfig(
                    n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
                    blocking_factor = 4, n_ghost = 2,
                )
                fg_h2 = FluidGrid(gcfg_h2)
                fl_h2 = FluidSolver(fg_h2, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_h, bc_cfg = bc_per)
                init_state!(
                    fl_h2,
                    (x, y, z) -> SVector(
                        1.0, 0.02 * sin(2π * x), 0.02 * cos(2π * x), 0.0,
                        0.0, 0.02 * sin(2π * x), 1.0, 0.5,
                    );
                    is_primitive = true,
                )
                csim_h2 = CoupledMhdHermiteSimulation(
                    fl_h2;
                    Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
                    pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                    buffer_width = 0.125, feedback_alpha = 0.5,
                )
                @test csim_h2.primary.grid.amr === csim_h2.secondary.grid.amr
                @test step!(csim_h2, 0.0002) == 0.0002
                ok_h2 = true
                AMReX.each_fab(csim_h2.primary.state_new[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        for c in 1:8
                            isfinite(arr[i, j, k, c]) || (ok_h2 = false)
                        end
                        arr[i, j, k, iRho(MhdEq)] > 0.5 || (ok_h2 = false)
                    end
                end
                @test ok_h2

                # 4. 2-level AMR coupling_level = 1 + regrid_coupled!
                ref_h = AbstractGeoShape[BoxShape((0.375, 0.375, -1.0), (0.625, 0.625, 2.0))]
                gcfg_hamr = GridConfig(
                    n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), max_level = 1, ref_ratio = 2,
                    max_grid_size = 8, blocking_factor = 4, n_ghost = 2,
                )
                fg_hamr = FluidGrid(gcfg_hamr; refine_shapes = ref_h)
                acfg_hamr = AmrConfig(regrid_interval = 1, refine_shapes = ref_h, grad_var = 1, grad_threshold = 0.15)
                fl_hamr = FluidSolver(
                    fg_hamr, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
                    solver_cfg = scfg_h, amr_cfg = acfg_hamr, bc_cfg = bc_per,
                )
                init_state!(
                    fl_hamr,
                    (x, y, z) -> SVector(1.0 + 0.05 * cos(2π * x), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5);
                    is_primitive = true,
                )
                csim_hamr = CoupledMhdHermiteSimulation(
                    fl_hamr;
                    Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
                    coupling_level = 1,
                    pic_shapes = ref_h, buffer_width = 0.0,
                    feedback_alpha = 0.5,
                )
                @test csim_hamr.secondary.grid.coupling_level == 1
                @test !isempty(csim_hamr.secondary.species_states[1].uncovered_faces)
                @test step!(csim_hamr, 0.0001) == 0.0001
                regrid_coupled!(csim_hamr, simulation_time(csim_hamr))
                @test csim_hamr.secondary.grid.coupling_level == 1
                @test step!(csim_hamr, 0.0001) == 0.0001

                # 5. Hermite time sync parity when s_t != 1.0 (dt_H should NOT double-multiply s_t)
                @test csim_h1.unit_bridge.s_t != 1.0
                @test isapprox(
                    csim_h1.secondary.t,
                    simulation_time(csim_h1.primary) * csim_h1.unit_bridge.s_t;
                    rtol = 1.0e-12,
                )
            end

            @testset "M1C Regression Tests (CouplingConfig, MultiSpecies, B0, Regrid)" begin
                bc_per = BCConfig(
                    xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                    ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                    zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                )
                scfg_m = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4)
                shape_c = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),)

                # 1. BoltzX multi-species mass-scaled seeding (Proton m=1 vs Alpha m=4 => vth ratio = 0.5)
                fg_ms = FluidGrid(
                    GridConfig(
                        n_cells = (8, 1, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                        is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
                        blocking_factor = 4, n_ghost = 2,
                    ),
                )
                fl_ms = FluidSolver(fg_ms, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg_m, bc_cfg = bc_per)
                init_state!(fl_ms, (x, y, z) -> SVector(2.5, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0); is_primitive = true)
                vgrid_ms = LingXiaoBoltzX.DGGrid{1}(
                    fg_ms.amr,
                    (4, 4, 4),
                    ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0));
                    P = 2, Pv = 3, max_grid_size = (4, 1, 1), Bx0 = 1.0,
                )
                sp_list = [LingXiaoBoltzX.Proton(), LingXiaoBoltzX.Alpha()]
                bx_ms = LingXiaoBoltzX.Simulation(;
                    dim = 1, Nv = (4, 4, 4), v_bounds = ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0)),
                    P = 2, Pv = 3, Bx0 = 1.0, species = sp_list, grid_override = vgrid_ms,
                )
                cs_ms = CoupledSimulation(
                    fl_ms, bx_ms;
                    pic_shapes = (BoxShape((0.25, -1.0, -1.0), (0.75, 2.0, 2.0)),),
                    buffer_width = 0.125,
                )
                LingXiaoCoupling.sync_fluid_to_kinetic_state!(cs_ms, 1.0; mode = :init)
                bx_ext = Base.get_extension(LingXiaoCoupling, :LingXiaoCouplingBoltzXExt)
                vth_samples = Float64[]
                for s in 1:2
                    bx_ext._fill_boltzx_species_seed_arrays!(
                        cs_ms.adapter_state, fl_ms, bx_ms, cs_ms.snapshot, cs_ms.unit_bridge, cs_ms.config,
                        0, 1.0, s, sp_list[s].mass, 2, 5.0,
                    )
                    v0 = Ref(0.0)
                    AMReX.each_fab(cs_ms.adapter_state.seed_vth[1]) do _, vbx, arr
                        rx, ry, rz = AMReX.bounds(vbx)
                        v0[] = arr[first(rx), first(ry), first(rz), 1]
                    end
                    push!(vth_samples, v0[])
                end
                @test isapprox(vth_samples[2] / vth_samples[1], 0.5; rtol = 1.0e-12)

                # 2. Full-PIC multifluid feedback with intrinsic DipoleB0
                gcfg_b0 = GridConfig(
                    n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
                    blocking_factor = 4, n_ghost = 2,
                )
                fg_b0 = FluidGrid(gcfg_b0)
                phys_mf_b0 = FiveMomentPhysics(FiveMomentEq{2}; gamma = 5.0 / 3.0, q_over_m = (1.0, -25.0), c_light = 10.0)
                fl_b0 = FluidSolver(fg_b0, phys_mf_b0; solver_cfg = scfg_m, bc_cfg = bc_per)
                init_state!(fl_b0, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.05, 0.04, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0); is_primitive = true)
                sp_mf_b0 = [
                    SpeciesConfig(name = "ion", charge = 1.0 / sqrt(4.0 * pi), mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01)),
                    SpeciesConfig(name = "electron", charge = -1.0 / sqrt(4.0 * pi), mass = 0.04, ppc = (2, 2, 1), density = 0.04, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05)),
                ]
                pgrid_b0 = PICGrid(
                    fg_b0.amr,
                    PICGridConfig(n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0), is_periodic = (true, true, true), max_level = 0, max_grid_size = 4, n_ghost = 2),
                )
                ipic_b0 = ImplicitPICSimulation(
                    pgrid_b0, sp_mf_b0;
                    solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 50, charge_conserving = false),
                    units = NormalizedUnits(),
                    intrinsic_field = LingXiaoPIC.IntrinsicBField(; dipole = LingXiaoPIC.DipoleB0((0.5, 0.5, 0.0), (0.0, 0.0, 0.01))),
                )
                cs_fp_b0 = CoupledSimulation(
                    fl_b0, ipic_b0;
                    pic_shapes = shape_c, buffer_width = 0.125,
                    config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 1, init_region_only = true, prune_exterior_particles = false),
                    unit_bridge = build_unit_bridge(NormalizedUnits(), NormalizedUnits(); primary_phys = phys_mf_b0, secondary_kind = :pic),
                )
                @test step!(cs_fp_b0, 0.005) == 0.005

                # 3. sponge_rate > 0 relaxes buffer nodes smoothly & coupling_levels = :finest skips level 0
                ref_l1 = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
                gcfg_fin = GridConfig(
                    n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true), max_level = 1, ref_ratio = 2,
                    max_grid_size = 8, blocking_factor = 4, n_ghost = 2,
                )
                fg_fin = FluidGrid(gcfg_fin; refine_shapes = ref_l1)
                fl_fin = FluidSolver(
                    fg_fin, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
                    solver_cfg = scfg_m,
                    amr_cfg = AmrConfig(refine_shapes = ref_l1, grad_var = 1, grad_threshold = 0.15),
                    bc_cfg = bc_per,
                )
                init_state!(fl_fin, (x, y, z) -> SVector(1.0 + 0.05 * cos(2π * x), 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
                sp_fin = [SpeciesConfig(name = "p", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05))]
                cs_fin = CoupledMhdPicSimulation(
                    fl_fin, sp_fin;
                    pic_shapes = ref_l1, buffer_width = 0.125,
                    config = CouplingConfig(feedback_alpha = 0.5, coupling_levels = :finest, sponge_rate = 0.25),
                )
                @test active_coupling_levels(fl_fin.grid, cs_fin.config) == 1:1
                lev0_marked = Ref(false)
                AMReX.each_fab(fl_fin.grid.cell_status[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        if Bit.is_kinetic_active(arr[i, j, k, 1]) || Bit.is_kinetic_buffer(arr[i, j, k, 1])
                            lev0_marked[] = true
                        end
                    end
                end
                @test !lev0_marked[]

                # Verify sponge_rate = 0.25 blends buffer cell center_B instead of hard pinning
                AMReX.each_fab(cs_fin.pic.center_B[2]) do mfi, vbx, arr
                    cs_a = AMReX.iarray4(cs_fin.pic.grid.cell_status[2], mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        if Bit.is_kinetic_buffer(cs_a[i, j, k, 1]) && !Bit.is_kinetic_active(cs_a[i, j, k, 1])
                            arr[i, j, k, 3] = -5.0
                        end
                    end
                end
                sync_fluid_to_pic!(cs_fin; overwrite_all = false)
                buf_vals = Float64[]
                AMReX.each_fab(cs_fin.pic.center_B[2]) do mfi, vbx, arr
                    cs_a = AMReX.iarray4(cs_fin.pic.grid.cell_status[2], mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        if Bit.is_kinetic_buffer(cs_a[i, j, k, 1]) && !Bit.is_kinetic_active(cs_a[i, j, k, 1])
                            push!(buf_vals, arr[i, j, k, 3])
                        end
                    end
                end
                @test !isempty(buf_vals)
                @test any(v -> v < 0.0 && v > -5.0, buf_vals)

                # 4. AMR regrid creating new finer level (old_nlev=1 -> new_nlev=2) exercises interp_from_coarse_to_fine!
                fg_grow = FluidGrid(gcfg_fin)
                fl_grow = FluidSolver(
                    fg_grow, MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
                    solver_cfg = scfg_m,
                    amr_cfg = AmrConfig(regrid_interval = 1, refine_shapes = ref_l1, grad_var = 1, grad_threshold = 10.0),
                    bc_cfg = bc_per,
                )
                init_state!(fl_grow, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
                cs_grow = CoupledMhdImplicitPicSimulation(
                    fl_grow, sp_mf_b0;
                    pic_shapes = ref_l1, buffer_width = 0.0,
                    config = CouplingConfig(feedback_alpha = 0.5, preserve_kinetic_on_regrid = true, prune_exterior_particles = false),
                    pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 50, charge_conserving = false),
                )
                @test n_levels(cs_grow.primary.grid) == 1
                append!(fl_grow.grid.refine_shapes, ref_l1)
                for sh in ref_l1
                    register_refine_shape!(fl_grow.grid.amr, sh)
                end
                regrid_coupled!(cs_grow, 0.0)
                @test n_levels(cs_grow.secondary.grid) == 2
                @test step!(cs_grow, 0.001) == 0.001
            end

            @testset "M2C: Shared IonosphereSolver & Non-Double-Counted Exosphere" begin
                # 1. Non-double-counted two-way Exosphere partitioning across Fluid + PIC
                g_cfg_ex = GridConfig(
                    n_cells = (4, 4, 4),
                    prob_lo = (-2.0, -2.0, -2.0),
                    prob_hi = (2.0, 2.0, 2.0),
                    is_periodic = (true, true, true),
                    max_grid_size = 4,
                )
                fgrid_ex = FluidGrid(g_cfg_ex)
                phys_ex = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
                fl_ex = FluidSolver(fgrid_ex, phys_ex; solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD))
                init_state!(fl_ex, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5); is_primitive = true)

                sp_ex = [
                    SpeciesConfig(
                        name = "proton", charge = 1.0, mass = 1.0,
                        ppc = (2, 2, 2), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                    ),
                ]
                # Half-box kinetic active: x > 0
                c_ex = CoupledMhdPicSimulation(
                    fl_ex, sp_ex;
                    pic_shapes = (BoxShape((0.0, -2.0, -2.0), (2.0, 2.0, 2.0)),),
                    buffer_width = 0.0,
                    feedback_alpha = 0.5,
                )

                ngrid_ex = CartesianNeutralGrid((-1.5, -1.5, -1.5), (1.0, 1.0, 1.0), (4, 4, 4))
                g_neu_shared = GriddedNeutralField(ngrid_ex, 1; masses = [1.0], two_way = true)
                g_neu_shared.n .= 4.0
                g_neu_shared.T .= 0.2
                nu_ph = 0.25
                fl_src = FluidExosphereSource(g_neu_shared, Photoionization(nu_ph); m_ion = 1.0, kB = 1.0)
                pic_rx_bad = ReactionSet(
                    NormalizedUnits(), c_ex.pic;
                    exosphere = g_neu_shared, component_species = [1], photo_rates = [nu_ph],
                    source_particles = SourceParticles(ppc = (1, 1, 1)), active_only = false,
                )
                @test_throws ArgumentError configure_coupled_exosphere!(c_ex, fl_src, pic_rx_bad)

                pic_rx = ReactionSet(
                    NormalizedUnits(), c_ex.pic;
                    exosphere = g_neu_shared, component_species = [1], photo_rates = [nu_ph],
                    source_particles = SourceParticles(ppc = (1, 1, 1)), active_only = true,
                )
                step_coupled_exosphere!(c_ex, fl_src, pic_rx, 0.01; reset_neutral_sources = true)

                # Every single of the 64 cells should have EXACTLY ONE contribution (rate = -nu_ph * n_n = -1.0)!
                # Any double-counting would give -2.0 in active/overlap cells, and missed cells would give 0.0.
                @test all(v -> isapprox(v, -nu_ph * 4.0; atol = 1.0e-12), g_neu_shared.sources.dn)

                # 2. Shared IonosphereSolver (CoupledIonosphereManager) across 3D dipole Fluid + PIC
                g_cfg_mi = GridConfig(
                    n_cells = (8, 8, 8),
                    prob_lo = (-4.0, -4.0, -4.0),
                    prob_hi = (4.0, 4.0, 4.0),
                    is_periodic = (false, false, false),
                    max_grid_size = 8,
                    use_body = true,
                    body_radius = 1.5,
                )
                fgrid_mi = FluidGrid(g_cfg_mi)
                sw_mi = SVector{8, Float64}(1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -0.05, 0.1)
                bs_mi = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2)
                phys_mi = MhdPhysics(
                    MhdEq;
                    use_b0 = true, dipole_moment = (0.0, 0.0, -2.0),
                    use_boris_simple = true, c_light = 10.0,
                    body_state = bs_mi, solar_wind = sw_mi,
                )
                bc_mi = BCConfig(xlo = BC_FLOAT, xhi = BC_INFLOW, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_FLOAT, zhi = BC_FLOAT)

                icfg_mi = IonosphereConfig(; n_theta_hem = 13, n_phi = 24, conductance = UniformConductance(5.0, 2.0))
                isolver_shared = IonosphereSolver(icfg_mi; r_iono = 0.75, dipole_moment = (0.0, 0.0, -2.0))
                mgr = CoupledIonosphereManager(isolver_shared; r_fac = 2.0, u_max = 0.5)

                fl_mi = FluidSolver(
                    fgrid_mi, phys_mi;
                    solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, cfl = 0.4),
                    bc_cfg = bc_mi,
                    ionosphere = mgr.fluid_coupler,
                )
                init_state!(fl_mi, (x, y, z) -> begin
                    r2 = x * x + y * y + z * z + 1.0
                    SVector{8, Float64}(1.0, -0.5, 0.0, 0.0, -0.05 * y / r2, 0.05 * x / r2, -0.05 + 0.02 * (x * z) / r2, 0.1)
                end)

                sp_mi = [
                    SpeciesConfig(
                        name = "proton", charge = 1.0, mass = 1.0,
                        ppc = (1, 1, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
                    ),
                ]
                c_mi = CoupledMhdPicSimulation(
                    fl_mi, sp_mi;
                    pic_shapes = (BoxShape((-3.0, 0.0, -3.0), (3.0, 3.0, 3.0)),),
                    buffer_width = 0.0,
                    feedback_alpha = 0.5,
                )
                attach_coupled_ionosphere!(c_mi, mgr)
                @test c_mi.fluid.ionosphere === mgr.fluid_coupler
                @test c_mi.pic.ionosphere === mgr.pic_coupler
                @test c_mi.fluid.ionosphere.solver === c_mi.pic.ionosphere.solver === isolver_shared
                @test c_mi.pic.field_bc.body_mode == BODY_IONOSPHERE

                @test update_coupled_ionosphere!(mgr, c_mi; force = true)
                @test maximum(abs, isolver_shared.phi_pot) > 0.0
                fill_ghost_cells!(c_mi.fluid, c_mi.fluid.time)
                apply_node_E_bc!(c_mi.pic.grid, 0, c_mi.pic.node_E[1], c_mi.pic.field_bc; ionosphere = c_mi.pic.ionosphere, b0 = c_mi.pic.b0)
                @test AMReX.norm0(c_mi.pic.node_E[1], 0, 0) > 0.0
            end

            @testset "Coupled Rank-Independent Checkpoint / Restart (M2A)" begin
                sim1 = _make_coupled_sim(; max_level = 0)
                step!(sim1, 0.001)

                mktempdir() do tmpdir
                    chk_dir = joinpath(tmpdir, "coupled_chk")
                    save_checkpoint!(sim1, chk_dir)
                    @test isfile(joinpath(chk_dir, "Header"))
                    @test isfile(joinpath(chk_dir, "fluid", "Header"))
                    @test isfile(joinpath(chk_dir, "fluid", "AMRHierarchy"))
                    @test isfile(joinpath(chk_dir, "kinetic", "Header"))
                    @test isfile(joinpath(chk_dir, "kinetic", "AMRHierarchy"))

                    sim2 = _make_coupled_sim(; max_level = 0, max_grid_size = 16)
                    load_checkpoint!(sim2, chk_dir)
                    @test sim2.step == sim1.step
                    @test sim2.time ≈ sim1.time atol = 1.0e-14
                    @test shared_amr(sim2) === sim2.pic.grid.amr

                    # Advance both continuous sim1 and restored sim2 one more step and verify parity
                    step!(sim1, 0.001)
                    step!(sim2, 0.001)
                    @test sim2.step == sim1.step
                    @test sim2.time ≈ sim1.time atol = 1.0e-14
                    @test isapprox(
                        AMReX.norm0(sim2.fluid.state_new[1], 0, 0),
                        AMReX.norm0(sim1.fluid.state_new[1], 0, 0);
                        rtol = 1.0e-12,
                    )
                    @test isapprox(
                        LingXiaoPIC.calc_B_energy(sim2.pic.grid, sim2.pic.center_B),
                        LingXiaoPIC.calc_B_energy(sim1.pic.grid, sim1.pic.center_B);
                        rtol = 1.0e-12,
                    )
                    cb = LingXiaoCoupling.coupled_checkpoint_callback(joinpath(tmpdir, "cb_chk"); dn = 1)
                    cb(sim2)
                    @test isfile(joinpath(tmpdir, "cb_chk_000002", "Header"))
                end
            end

            @testset "M2B: Dynamic Kinetic Regions, Load Balance & Strang Splitting" begin
                # 1. Detectors on a synthetic 2D MHD sheet + pressure jump
                gcfg_det = GridConfig(
                    n_cells = (16, 16, 1),
                    prob_lo = (0.0, 0.0, 0.0),
                    prob_hi = (1.0, 1.0, 1.0),
                    is_periodic = (true, true, true),
                    max_level = 0,
                    max_grid_size = 8,
                    blocking_factor = 4,
                    n_ghost = 2,
                )
                fg_det = FluidGrid(gcfg_det)
                phys_det = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
                fl_det = FluidSolver(
                    fg_det, phys_det;
                    solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                    bc_cfg = BCConfig(
                        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                    ),
                )
                init_state!(
                    fl_det,
                    (x, y, z) -> begin
                        byv = tanh((x - 0.5) / 0.08)
                        pv = 0.5 + 0.5 * tanh((x - 0.25) / 0.05)
                        SVector(1.0, 0.0, 0.0, 0.0, 0.0, byv, 0.0, pv)
                    end;
                    is_primitive = true,
                )

                jdet = CurrentDensityDetector(; threshold = 2.0, relative = true)
                sdet = MagneticShearDetector(; threshold = 0.5)
                pdet = PressureGradientDetector(; threshold = 0.2, relative = true)
                fdet = FunctionDetector((fl, lev, i, j, k) -> (i == 8 && j == 8))

                jboxes = detect_kinetic_boxes(fl_det, jdet; pad_cells = 0)
                sboxes = detect_kinetic_boxes(fl_det, sdet; pad_cells = 0)
                pboxes = detect_kinetic_boxes(fl_det, pdet; pad_cells = 0)
                fboxes = detect_kinetic_boxes(fl_det, fdet; pad_cells = 1)
                @test !isempty(jboxes)
                @test !isempty(sboxes)
                @test !isempty(pboxes)
                @test length(fboxes) == 1
                @test CompositeDetector((jdet,)).mode === :any
                @test_throws ArgumentError CompositeDetector(AbstractRegionDetector[])
                @test_throws ArgumentError CompositeDetector((jdet,); mode = :bad)
                any_boxes = detect_kinetic_boxes(fl_det, CompositeDetector([jdet, pdet]; mode = :any); pad_cells = 0)
                all_boxes = detect_kinetic_boxes(fl_det, CompositeDetector([jdet, pdet]; mode = :all); pad_cells = 0)
                @test !isempty(any_boxes)
                @test all(xs -> any(b -> contains_point(b, xs, 0.5, 0.5, 2), any_boxes) || !any(b -> contains_point(b, xs, 0.5, 0.5, 2), all_boxes), 0.03125:0.0625:0.96875)
                @test length(detect_kinetic_boxes(fl_det, jdet; pad_cells = 1, max_boxes = 1)) == 1
                merged_boxes = detect_kinetic_boxes(fl_det, CompositeDetector((jdet, pdet); mode = :any); pad_cells = 1, merge_distance = 0.5)
                @test length(merged_boxes) == 1

                # 2. DynamicRegionShape update + delta seeding/pruning + load balance helpers
                dyn = DynamicRegionShape([BoxShape((0.125, 0.125, -1.0), (0.5, 0.5, 2.0))])
                sp_dyn = [
                    SpeciesConfig(
                        name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
                        density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02),
                    ),
                ]
                cfg_dyn = CouplingConfig(
                    feedback_alpha = 0.5,
                    init_region_only = true,
                    prune_exterior_particles = true,
                )
                sim_dyn = CoupledMhdPicSimulation(
                    fl_det, sp_dyn;
                    pic_shapes = (dyn,),
                    buffer_width = 0.0625,
                    config = cfg_dyn,
                )
                np0 = Int(AMReX.total_number_of_particles(sim_dyn.pic.species[1].pc))
                @test np0 > 0

                new_b = [BoxShape((0.375, 0.375, -1.0), (0.875, 0.875, 2.0))]
                update_dynamic_region!(sim_dyn, new_b; reseed_new_cells = true, prune_deactivated = true)
                @test length(dyn.boxes) == 1
                @test contains_point(dyn, 0.625, 0.625, 0.5)
                @test !contains_point(dyn, 0.125, 0.125, 0.5)

                # Verify deactivated bottom-left box (x < 0.25, y < 0.25) has 0 particles and shifted region has > 0 particles
                n_deact = 0
                n_newact = 0
                plo_d = AMReX.prob_lo(sim_dyn.pic.grid, 0)
                dx_d = AMReX.cell_size(sim_dyn.pic.grid, 0)
                AMReX.each_fab(sim_dyn.pic.grid.cell_status[1]) do mfi, _, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sim_dyn.pic.species[1].pc, Int32(0), Int32(gidx), Int32(tidx)))
                    np == 0 && return nothing
                    sv = AMReX.tile_soa_views(sim_dyn.pic.species[1].pc, 0, gidx, tidx, Val(4), Val(1))
                    for p in 1:np
                        AMReX.is_valid_idcpu(sv.idcpu[p]) || continue
                        if sv.px[p] < 0.25 && sv.py[p] < 0.25
                            n_deact += 1
                        elseif sv.px[p] > 0.55 && sv.py[p] > 0.55
                            n_newact += 1
                        end
                    end
                end
                @test n_deact == 0
                @test n_newact > 0

                w_lb = LoadBalanceWeights()
                costs = compute_box_costs(sim_dyn, 0, w_lb)
                @test length(costs) == Int(AMReX.size(AMReX.box_array(sim_dyn.fluid.grid, 0)))
                @test all(>=(1.0), costs)
                @test maximum(costs) > minimum(costs)
                imb_stats = compute_load_imbalance(sim_dyn, w_lb)
                @test imb_stats.imbalance ≈ 1.0
                @test !rebalance_coupled!(sim_dyn; weights = w_lb, threshold = 0.0)
                @test step!(sim_dyn, 0.001) == 0.001

                # 3. Strang splitting on cold-ion MHD-PIC equilibrium
                fg_str = FluidGrid(gcfg_det)
                fl_str = FluidSolver(
                    fg_str, phys_det;
                    solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                    bc_cfg = BCConfig(
                        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                    ),
                )
                init_state!(fl_str, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5); is_primitive = true)
                sp_str = [
                    SpeciesConfig(
                        name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
                        density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.0, 0.0, 0.0),
                    ),
                ]
                sim_str = CoupledMhdPicSimulation(
                    fl_str, sp_str;
                    pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
                    buffer_width = 0.125,
                    config = CouplingConfig(feedback_alpha = 1.0, splitting = :strang),
                    pic_solver_cfg = HybridSolverConfig(electron_temperature = 0.5, use_hall = true, use_upwind = false),
                )
                step!(sim_str, 0.002)
                step!(sim_str, 0.002)
                @test sim_str.step == 2
                max_db_s = 0.0
                max_dp_s = 0.0
                AMReX.each_fab(fl_str.state_new[1]) do _, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    for k in rz, j in ry, i in rx
                        max_db_s = max(max_db_s, abs(arr[i, j, k, iBx(MhdEq)] - 1.0))
                        max_dp_s = max(max_dp_s, abs(arr[i, j, k, iP(MhdEq)] - 0.5))
                    end
                end
                @test max_db_s < 1.0e-12
                @test max_dp_s < 1.0e-12
            end
        end
    finally
        GC.gc()
        if AMReX.amrex_initialized()
            AMReX.amrex_finalize()
        end
    end
end
