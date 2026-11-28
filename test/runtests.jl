using AMReX: AMReX
using LingXiaoBase: AbstractGeoShape, Bit, BoxShape, SphereShape, grid, simulation_step, simulation_time, units
using LingXiaoCoupling
using LingXiaoFluid: AmrConfig, BCConfig, BC_PERIODIC, FLUX_RUSANOV,
    FluidGrid, FluidSolver, GridConfig, LIMITER_MINMOD, MhdEq, MhdPhysics, SolverConfig,
    init_state!, n_levels
using LingXiaoPIC: SpeciesConfig
using LingXiaoTest: run_hygiene_checks, verify_api_coverage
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
                @test (@allocated extract_pic_coupling_state!(coupled_perf, 0)) == 0
                @test (@allocated inject_pic_feedback!(coupled_perf, 0)) == 0
                @test (@allocated sync_pic_to_fluid!(coupled_perf; alpha = 0.5)) == 0
                @test (@allocated sync_fluid_to_pic!(coupled_perf; overwrite_all = false)) <= 512
            end
        end
    finally
        GC.gc()
        if AMReX.amrex_initialized()
            AMReX.amrex_finalize()
        end
    end
end
