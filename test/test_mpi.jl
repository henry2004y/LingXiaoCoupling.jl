using AMReX: AMReX
using LingXiaoBase: AbstractGeoShape, Bit, simulation_step, simulation_time
using LingXiaoCoupling
using LingXiaoFluid: AmrConfig, BCConfig, BC_PERIODIC, FLUX_RUSANOV, FluidGrid, FluidSolver,
    GridConfig, LIMITER_MINMOD, MhdEq, MhdPhysics, SolverConfig, init_state!, n_levels
using LingXiaoPIC: SpeciesConfig
using LingXiaoPhysics: BoxShape
using Test: @test, @testset

AMReX.amrex_init(false)
try
    let
        @testset "LingXiaoCoupling 2-Rank MPI Test" begin
            rank = Int(AMReX.parallel_myproc())
            nprocs = Int(AMReX.parallel_nprocs())
            @test nprocs >= 1

            refine_shapes = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
            gcfg = GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (0.0, 0.0, 0.0),
                prob_hi = (1.0, 1.0, 1.0),
                is_periodic = (true, true, true),
                max_level = 1,
                ref_ratio = 2,
                max_grid_size = 8,
                blocking_factor = 4,
                n_ghost = 2,
            )
            fgrid = FluidGrid(gcfg; refine_shapes = refine_shapes)
            phys = MhdPhysics(MhdEq; gamma = 5.0 / 3.0)
            fluid = FluidSolver(
                fgrid, phys;
                solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4),
                amr_cfg = AmrConfig(refine_shapes = refine_shapes, grad_threshold = 0.15),
                bc_cfg = BCConfig(
                    xlo = BC_PERIODIC, xhi = BC_PERIODIC,
                    ylo = BC_PERIODIC, yhi = BC_PERIODIC,
                    zlo = BC_PERIODIC, zhi = BC_PERIODIC,
                ),
            )
            init_state!(
                fluid,
                (x, y, z) -> (
                    1.0 + 0.05 * cos(2π * x),
                    0.02 * sin(2π * y),
                    0.0,
                    0.0,
                    1.0,
                    0.05 * sin(2π * x),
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
            coupled = CoupledMhdPicSimulation(
                fluid, sp_cfgs;
                pic_shapes = refine_shapes,
                buffer_width = 0.125,
                feedback_alpha = 0.5,
            )

            @test coupled.fluid.grid.amr === coupled.pic.grid.amr
            @test n_levels(coupled.fluid.grid) == 2
            @test n_levels(coupled.pic.grid) == 2

            np0 = Int(AMReX.total_number_of_particles(coupled.pic.species[1].pc))
            @test np0 > 0

            step!(coupled, 0.001)
            @test simulation_step(coupled) == 1

            regrid_coupled!(coupled, simulation_time(coupled))
            @test Int(AMReX.total_number_of_particles(coupled.pic.species[1].pc)) == np0

            step!(coupled, 0.001)
            @test simulation_step(coupled) == 2
            @test Int(AMReX.total_number_of_particles(coupled.pic.species[1].pc)) == np0

            active_ok = true
            AMReX.each_fab(coupled.fluid.grid.cell_status[1]) do mfi, vbx, fa
                pa = AMReX.iarray4(coupled.pic.grid.cell_status[1], mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    if Bit.is_pic_active(fa[i, j, k, 1]) != Bit.is_pic_active(pa[i, j, k, 1])
                        active_ok = false
                    end
                end
            end
            @test active_ok
            rank == 0 && println("LingXiaoCoupling MPI test passed on $nprocs ranks (np=$np0).")
        end
    end
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
