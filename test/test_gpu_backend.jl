using Serialization: deserialize, serialize
using Test: @test, @testset

const MODE = get(ENV, "LXC_GPU_TEST_MODE", "gpu_verify")
const REF_PATH = get(
    ENV,
    "LXC_GPU_REF_PATH",
    "/home/hyzhou/.gemini/antigravity/brain/33aa4a99-ccd7-4475-a008-820d6868f109/scratch/phase5a_cpu_ref.jls",
)
const IS_GPU_MODE = (MODE == "gpu_verify")

if IS_GPU_MODE
    using CUDA
    using KernelAbstractions
    using Adapt
    CUDA.allowscalar(false)
end

using AMReX: AMReX
const IS_SP = AMReX.AMREX_REAL_TYPE === Float32
using IonosphereElectrodynamics: IonosphereConfig, IonosphereSolver, UniformConductance
using LingXiaoBase: AbstractGeoShape, Bit, BoxShape, DynamicRegionShape,
    contains_point, grid, simulation_step, simulation_time
using LingXiaoBoltzX: Simulation as BoltzXSimulation
using LingXiaoCoupling
using LingXiaoFluid: AmrConfig, BCConfig, BC_FLOAT, BC_INFLOW, BC_PERIODIC,
    FLUX_LINDE, FLUX_RUSANOV, FiveMomentEq, FiveMomentPhysics, FluidGrid, FluidSolver,
    GridConfig, LIMITER_MC3, LIMITER_MINMOD, MhdEq, MhdPhysics, SolverConfig, init_state!
using LingXiaoHermite: HermiteSimulation
using LingXiaoPIC: HybridSimulation, HybridSolverConfig, ImplicitPICSimulation,
    ImplicitSolverConfig, SpeciesConfig
using Random: Random
using StaticArrays: SVector

function _init_amrex()
    if !AMReX.amrex_initialized()
        if IS_GPU_MODE
            AMReX.amrex_init(; arena_init_size = 2 * 1024^3)
        else
            AMReX.amrex_init(false)
        end
    end
    return nothing
end

function _mf_to_host_dict(mf::AMReX.JlMultiFab)
    hmf = AMReX.is_host_accessible(mf) ? mf :
          AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf), mf; nghost = 0, sync = true)
    out = Dict{Int, Array{Float64, 4}}()
    AMReX.each_fab(hmf) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        nc = size(arr, 4)
        a = Array{Float64, 4}(undef, length(rx), length(ry), length(rz), nc)
        @inbounds for c in 1:nc, (kz, k) in enumerate(rz), (jy, j) in enumerate(ry), (ix, i) in enumerate(rx)
            a[ix, jy, kz, c] = Float64(arr[i, j, k, c])
        end
        out[Int(AMReX.grid_index(mfi))] = a
    end
    return out
end

function _assert_mf_parity(ref::Dict{Int, Array{Float64, 4}}, got::Dict{Int, Array{Float64, 4}}; rtol = IS_SP ? 1.0e-4 : 1.0e-10, atol = IS_SP ? 1.0e-4 : 1.0e-10)
    @test sort!(collect(keys(ref))) == sort!(collect(keys(got)))
    max_err = 0.0
    ok = true
    for k in keys(ref)
        a = ref[k]
        b = got[k]
        @test size(a) == size(b)
        @test all(isfinite, b)
        diff = maximum(abs.(a .- b))
        diff > max_err && (max_err = diff)
        isapprox(a, b; rtol = rtol, atol = atol) || (ok = false)
    end
    if !ok
        @warn "MultiFab parity mismatch: max abs diff = $max_err (rtol=$rtol, atol=$atol)"
    end
    @test ok
    return max_err
end

function _make_per_bc()
    return BCConfig(
        xlo = BC_PERIODIC, xhi = BC_PERIODIC,
        ylo = BC_PERIODIC, yhi = BC_PERIODIC,
        zlo = BC_PERIODIC, zhi = BC_PERIODIC,
    )
end

function _run_all_cases()
    results = Dict{String, Any}()
    bc_per = _make_per_bc()
    scfg = SolverConfig(n_order = 2, flux = FLUX_RUSANOV, limiter = LIMITER_MINMOD, cfl = 0.4)

    # 1. MHD <-> Hybrid-PIC (2D w/ SDF blend + Pe + time_interp_mhd; 3D 2-species)
    Random.seed!(42)
    gcfg_hp2 = GridConfig(
        n_cells = (16, 16, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 8,
        blocking_factor = 4, n_ghost = 2,
    )
    fl_hp2 = FluidSolver(
        FluidGrid(gcfg_hp2), MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
        solver_cfg = scfg, bc_cfg = bc_per,
    )
    init_state!(
        fl_hp2,
        (x, y, z) -> SVector(1.0 + 0.05 * sin(2pi * x), 0.02 * cos(2pi * y), 0.0, 0.0, 0.0, 0.05 * sin(2pi * x), 1.0, 0.2);
        is_primitive = true,
    )
    sp_hp = [
        SpeciesConfig(
            name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1),
            density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05),
        ),
    ]
    csim_hp2 = CoupledMhdPicSimulation(
        fl_hp2, sp_hp;
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125,
        blend_width = 0.08,
        config = CouplingConfig(
            feedback_alpha = 0.5, n_subcycles = 2, time_interp_mhd = true,
            blend_width = 0.08,
        ),
        pic_solver_cfg = HybridSolverConfig(use_electron_pressure_eq = true),
    )
    sync_fluid_to_kinetic_state!(csim_hp2, 1.0; mode = :buffer)
    results["hp2_sdf"] = _mf_to_host_dict(csim_hp2.sdf_weights[1])
    results["hp2_seed_rho"] = _mf_to_host_dict(csim_hp2.adapter_state.seed_rho[1])
    results["hp2_seed_u"] = _mf_to_host_dict(csim_hp2.adapter_state.seed_u[1])
    results["hp2_seed_uth"] = _mf_to_host_dict(csim_hp2.adapter_state.seed_uth[1])
    results["hp2_init_cB"] = _mf_to_host_dict(csim_hp2.pic.center_B[1])
    results["hp2_init_cPe"] = _mf_to_host_dict(csim_hp2.pic.center_Pe_state[1])
    step!(csim_hp2, 0.002)
    step!(csim_hp2, 0.002)
    results["hp2_post_u"] = _mf_to_host_dict(csim_hp2.primary.state_new[1])
    results["hp2_post_cB"] = _mf_to_host_dict(csim_hp2.pic.center_B[1])

    # 1b. 3D 2-species Hybrid-PIC
    Random.seed!(43)
    gcfg_hp3 = GridConfig(
        n_cells = (8, 8, 8), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
        blocking_factor = 4, n_ghost = 2,
    )
    fl_hp3 = FluidSolver(
        FluidGrid(gcfg_hp3), MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
        solver_cfg = scfg, bc_cfg = bc_per,
    )
    init_state!(fl_hp3, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2); is_primitive = true)
    sp_hp3 = [
        SpeciesConfig(name = "p1", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 0.8, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05)),
        SpeciesConfig(name = "he", charge = 1.0, mass = 4.0, ppc = (1, 1, 1), density = 0.2, u_bulk = (0.0, 0.0, 0.0), u_th = (0.025, 0.025, 0.025)),
    ]
    csim_hp3 = CoupledMhdPicSimulation(
        fl_hp3, sp_hp3;
        pic_shapes = (BoxShape((0.25, 0.25, 0.25), (0.75, 0.75, 0.75)),),
        buffer_width = 0.125, feedback_alpha = 0.5,
    )
    results["hp3_init_cB"] = _mf_to_host_dict(csim_hp3.pic.center_B[1])
    step!(csim_hp3, 0.001)
    results["hp3_post_u"] = _mf_to_host_dict(csim_hp3.primary.state_new[1])

    # 2. Dynamic Regions & Box Costs
    Random.seed!(44)
    fl_det = FluidSolver(
        FluidGrid(gcfg_hp2), MhdPhysics(MhdEq; gamma = 5.0 / 3.0);
        solver_cfg = scfg, bc_cfg = bc_per,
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
    cdet = CompositeDetector((jdet, pdet); mode = :any)

    _box_tuples(bs) = [(b.center, b.half_extents) for b in bs]
    results["det_j"] = _box_tuples(detect_kinetic_boxes(fl_det, jdet; pad_cells = 0))
    results["det_s"] = _box_tuples(detect_kinetic_boxes(fl_det, sdet; pad_cells = 0))
    results["det_p"] = _box_tuples(detect_kinetic_boxes(fl_det, pdet; pad_cells = 0))
    results["det_c"] = _box_tuples(detect_kinetic_boxes(fl_det, cdet; pad_cells = 0))

    dyn = DynamicRegionShape([BoxShape((0.125, 0.125, -1.0), (0.5, 0.5, 2.0))])
    sim_dyn = CoupledMhdPicSimulation(
        fl_det, sp_hp;
        pic_shapes = (dyn,),
        buffer_width = 0.0625,
        config = CouplingConfig(feedback_alpha = 0.5, init_region_only = true, prune_exterior_particles = true),
    )
    update_dynamic_region!(sim_dyn, [BoxShape((0.375, 0.375, -1.0), (0.875, 0.875, 2.0))]; reseed_new_cells = true, prune_deactivated = true)
    results["dyn_cB"] = _mf_to_host_dict(sim_dyn.pic.center_B[1])
    results["dyn_costs"] = compute_box_costs(sim_dyn, 0, LoadBalanceWeights(; particle = 0.0))

    # 3. MHD <-> Implicit Full-PIC (MhdEq + FiveMomentEq{2})
    Random.seed!(45)
    sp_fp = [
        SpeciesConfig(name = "proton", charge = 1.0, mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.02, 0.02, 0.02)),
        SpeciesConfig(name = "electron", charge = -1.0, mass = 0.04, ppc = (2, 2, 1), density = 0.04, u_bulk = (0.0, 0.0, 0.0), u_th = (0.1, 0.1, 0.1)),
    ]
    shape_fp = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),)
    fl_fp = FluidSolver(FluidGrid(gcfg_hp2), MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
    init_state!(fl_fp, (x, y, z) -> SVector(1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2); is_primitive = true)
    csim_fp = CoupledMhdImplicitPicSimulation(
        fl_fp, sp_fp;
        pic_shapes = shape_fp, buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2, init_region_only = true, prune_exterior_particles = false),
        pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 100, charge_conserving = false, correct_divE = true),
    )
    results["fp_seed_rho"] = _mf_to_host_dict(csim_fp.adapter_state.seed_rho[1])
    results["fp_seed_u"] = _mf_to_host_dict(csim_fp.adapter_state.seed_u[1])
    results["fp_init_nE"] = _mf_to_host_dict(csim_fp.secondary.node_E[1])
    results["fp_init_cB"] = _mf_to_host_dict(csim_fp.secondary.center_B[1])
    step!(csim_fp, 0.002)
    results["fp_post_nE"] = _mf_to_host_dict(csim_fp.secondary.node_E[1])
    results["fp_post_u"] = _mf_to_host_dict(csim_fp.primary.state_new[1])

    # 3b. FiveMomentEq{2} <-> ImplicitPICSimulation
    Random.seed!(46)
    phys_5m = FiveMomentPhysics(FiveMomentEq{2}; gamma = 5.0 / 3.0, q_over_m = (1.0, -25.0), c_light = 10.0)
    fl_5m = FluidSolver(FluidGrid(gcfg_hp2), phys_5m; solver_cfg = scfg, bc_cfg = bc_per)
    init_state!(fl_5m, (x, y, z) -> SVector(1.0, 0.0, 0.0, 0.0, 0.05, 0.04, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0); is_primitive = true)
    sp_5m = [
        SpeciesConfig(name = "ion", charge = 1.0 / sqrt(4.0 * pi), mass = 1.0, ppc = (2, 2, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.01, 0.01, 0.01)),
        SpeciesConfig(name = "electron", charge = -1.0 / sqrt(4.0 * pi), mass = 0.04, ppc = (2, 2, 1), density = 0.04, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05)),
    ]
    csim_5m = CoupledMhdImplicitPicSimulation(
        fl_5m, sp_5m;
        pic_shapes = shape_fp, buffer_width = 0.125,
        config = CouplingConfig(feedback_alpha = 0.5, n_subcycles = 2, init_region_only = true, prune_exterior_particles = false),
        pic_solver_cfg = ImplicitSolverConfig(tol = 1.0e-8, max_iter = 100, charge_conserving = false),
    )
    results["5m_init_nE"] = _mf_to_host_dict(csim_5m.secondary.node_E[1])
    step!(csim_5m, 0.01)
    results["5m_post_u"] = _mf_to_host_dict(csim_5m.primary.state_new[1])

    # 4. MHD <-> BoltzX (2D dense perturbation + SDF blend)
    gcfg_bx = GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 0, max_grid_size = 4,
        blocking_factor = 4, n_ghost = 2,
    )
    fl_bx = FluidSolver(FluidGrid(gcfg_bx), MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
    init_state!(
        fl_bx,
        (x, y, z) -> SVector(1.0, 0.02 * sin(2pi * x), 0.02 * cos(2pi * x), 0.0, 0.0, 0.02 * sin(2pi * x), 1.0, 0.5);
        is_primitive = true,
    )
    csim_bx = CoupledMhdBoltzXSimulation(
        fl_bx;
        Nv = (4, 4, 4), v_bounds = (-4.0, 4.0), P = 2, Pv = 3, Bx0 = 0.0,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125, blend_width = 0.08, feedback_alpha = 0.5, n_subcycles = 2,
        sparse = false,
    )
    step!(csim_bx, 0.001)
    results["bx_u"] = _mf_to_host_dict(csim_bx.primary.state_new[1])
    results["bx_Bx"] = _mf_to_host_dict(csim_bx.secondary.fields.Bx[1])
    results["bx_By"] = _mf_to_host_dict(csim_bx.secondary.fields.By[1])
    results["bx_Ex"] = _mf_to_host_dict(csim_bx.secondary.fields.Ex[1])
    results["bx_Ey"] = _mf_to_host_dict(csim_bx.secondary.fields.Ey[1])
    results["bx_n"] = _mf_to_host_dict(csim_bx.secondary.fields.n[1])
    results["bx_ux"] = _mf_to_host_dict(csim_bx.secondary.fields.ux[1])

    # 5. MHD <-> Hermite (2D perturbation step! + 2-level AMR regrid_coupled!)
    fl_h2 = FluidSolver(FluidGrid(gcfg_bx), MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, bc_cfg = bc_per)
    init_state!(
        fl_h2,
        (x, y, z) -> SVector(1.0, 0.01 * sin(2pi * x), 0.01 * cos(2pi * x), 0.0, 0.0, 0.01 * sin(2pi * x), 1.0, 0.5);
        is_primitive = true,
    )
    csim_h2 = CoupledMhdHermiteSimulation(
        fl_h2;
        Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
        pic_shapes = (BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0)),),
        buffer_width = 0.125, blend_width = 0.08, feedback_alpha = 0.5,
    )
    step!(csim_h2, 0.0002)
    results["hm_u"] = _mf_to_host_dict(csim_h2.primary.state_new[1])
    results["hm_Ex"] = _mf_to_host_dict(csim_h2.secondary.fields.Ex)
    results["hm_Bx"] = _mf_to_host_dict(csim_h2.secondary.fields.Bx)

    ref_h = AbstractGeoShape[BoxShape((0.25, 0.25, -1.0), (0.75, 0.75, 2.0))]
    gcfg_hamr = GridConfig(
        n_cells = (8, 8, 1), prob_lo = (0.0, 0.0, 0.0), prob_hi = (1.0, 1.0, 1.0),
        is_periodic = (true, true, true), max_level = 1, ref_ratio = 2,
        max_grid_size = 4, blocking_factor = 4, n_ghost = 2,
    )
    fg_hamr = FluidGrid(gcfg_hamr; refine_shapes = ref_h)
    acfg_hamr = AmrConfig(regrid_interval = 1, refine_shapes = ref_h, grad_var = 1, grad_threshold = 0.15)
    fl_hamr = FluidSolver(fg_hamr, MhdPhysics(MhdEq; gamma = 5.0 / 3.0); solver_cfg = scfg, amr_cfg = acfg_hamr, bc_cfg = bc_per)
    init_state!(fl_hamr, (x, y, z) -> SVector(1.0 + 0.05 * cos(2pi * x), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5); is_primitive = true)
    csim_hamr = CoupledMhdHermiteSimulation(
        fl_hamr;
        Nv = (3, 3, 3), P = 2, mass_ratio = 25.0, wpe_wce = 2.0,
        pic_shapes = ref_h, buffer_width = 0.125, feedback_alpha = 0.5,
    )
    regrid_coupled!(csim_hamr, simulation_time(csim_hamr))
    step!(csim_hamr, 0.0001)
    results["hm_amr_u"] = _mf_to_host_dict(csim_hamr.primary.state_new[2])
    results["hm_amr_Bx"] = _mf_to_host_dict(csim_hamr.secondary.fields.Bx)

    # 6. CoupledIonosphereManager extract_coupled_fac!
    g_cfg_mi = GridConfig(
        n_cells = (8, 8, 8), prob_lo = (-4.0, -4.0, -4.0), prob_hi = (4.0, 4.0, 4.0),
        is_periodic = (false, false, false), max_grid_size = 8,
        use_body = true, body_radius = 1.5,
    )
    sw_mi = SVector{8, Float64}(1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -0.05, 0.1)
    bs_mi = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2)
    phys_mi = MhdPhysics(
        MhdEq; use_b0 = true, dipole_moment = (0.0, 0.0, -2.0),
        use_boris_simple = true, c_light = 10.0,
        body_state = bs_mi, solar_wind = sw_mi,
    )
    bc_mi = BCConfig(xlo = BC_FLOAT, xhi = BC_INFLOW, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_FLOAT, zhi = BC_FLOAT)
    icfg_mi = IonosphereConfig(; n_theta_hem = 13, n_phi = 24, conductance = UniformConductance(5.0, 2.0))
    isolver_shared = IonosphereSolver(icfg_mi; r_iono = 0.75, dipole_moment = (0.0, 0.0, -2.0))
    mgr = CoupledIonosphereManager(isolver_shared; r_fac = 2.0, u_max = 0.5)
    fl_mi = FluidSolver(
        FluidGrid(g_cfg_mi), phys_mi;
        solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, cfl = 0.4),
        bc_cfg = bc_mi, ionosphere = mgr.fluid_coupler,
    )
    init_state!(
        fl_mi,
        (x, y, z) -> begin
            r2 = x * x + y * y + z * z + 1.0
            SVector{8, Float64}(1.0, -0.5, 0.0, 0.0, -0.05 * y / r2, 0.05 * x / r2, -0.05 + 0.02 * (x * z) / r2, 0.1)
        end,
    )
    sp_mi = [SpeciesConfig(name = "proton", charge = 1.0, mass = 1.0, ppc = (1, 1, 1), density = 1.0, u_bulk = (0.0, 0.0, 0.0), u_th = (0.05, 0.05, 0.05))]
    c_mi = CoupledMhdPicSimulation(
        fl_mi, sp_mi;
        pic_shapes = (BoxShape((-2.5, -2.5, -2.5), (2.5, 2.5, 2.5)),),
        buffer_width = 0.25, feedback_alpha = 0.5,
    )
    sync_fluid_to_kinetic_fields!(c_mi, 1.0; overwrite_all = true)
    extract_coupled_fac!(mgr, c_mi)
    results["iono_jr"] = copy(mgr.jr_buf)

    return results
end

_init_amrex()
try
    if MODE == "cpu_ref"
        @assert !AMReX.is_gpu_build()
        res = _run_all_cases()
        mkpath(dirname(REF_PATH))
        open(REF_PATH, "w") do io
            serialize(io, res)
        end
        println("Saved CPU reference to ", REF_PATH)
    else
        @assert AMReX.is_gpu_build()
        ref = open(deserialize, REF_PATH)
        got = _run_all_cases()
        @testset "LingXiaoCoupling GPU vs CPU Parity" begin
            @testset "Hybrid-PIC 2D & 3D" begin
                _assert_mf_parity(ref["hp2_sdf"], got["hp2_sdf"])
                _assert_mf_parity(ref["hp2_seed_rho"], got["hp2_seed_rho"])
                _assert_mf_parity(ref["hp2_seed_u"], got["hp2_seed_u"])
                _assert_mf_parity(ref["hp2_seed_uth"], got["hp2_seed_uth"])
                _assert_mf_parity(ref["hp2_init_cB"], got["hp2_init_cB"])
                _assert_mf_parity(ref["hp2_init_cPe"], got["hp2_init_cPe"])
                _assert_mf_parity(ref["hp2_post_u"], got["hp2_post_u"]; rtol = 5.0e-2, atol = 5.0e-2)
                _assert_mf_parity(ref["hp2_post_cB"], got["hp2_post_cB"]; rtol = 5.0e-2, atol = 5.0e-2)
                _assert_mf_parity(ref["hp3_init_cB"], got["hp3_init_cB"])
                _assert_mf_parity(ref["hp3_post_u"], got["hp3_post_u"]; rtol = 5.0e-2, atol = 5.0e-2)
            end
            @testset "Dynamic Regions & Box Costs" begin
                for k in ("det_j", "det_s", "det_p", "det_c")
                    @test ref[k] == got[k]
                end
                _assert_mf_parity(ref["dyn_cB"], got["dyn_cB"])
                @test isapprox(ref["dyn_costs"], got["dyn_costs"]; rtol = 1.0e-12, atol = 1.0e-12)
            end
            @testset "Full-PIC Implicit & FiveMoment" begin
                _assert_mf_parity(ref["fp_seed_rho"], got["fp_seed_rho"])
                _assert_mf_parity(ref["fp_seed_u"], got["fp_seed_u"])
                _assert_mf_parity(ref["fp_init_nE"], got["fp_init_nE"])
                _assert_mf_parity(ref["fp_init_cB"], got["fp_init_cB"])
                _assert_mf_parity(ref["fp_post_nE"], got["fp_post_nE"]; rtol = 5.0e-2, atol = 5.0e-2)
                _assert_mf_parity(ref["fp_post_u"], got["fp_post_u"]; rtol = 5.0e-2, atol = 5.0e-2)
                _assert_mf_parity(ref["5m_init_nE"], got["5m_init_nE"])
                _assert_mf_parity(ref["5m_post_u"], got["5m_post_u"]; rtol = 5.0e-2, atol = 5.0e-2)
            end
            @testset "MHD <-> BoltzX Parity" begin
                _assert_mf_parity(ref["bx_u"], got["bx_u"])
                _assert_mf_parity(ref["bx_Bx"], got["bx_Bx"])
                _assert_mf_parity(ref["bx_By"], got["bx_By"])
                _assert_mf_parity(ref["bx_Ex"], got["bx_Ex"])
                _assert_mf_parity(ref["bx_Ey"], got["bx_Ey"])
                _assert_mf_parity(ref["bx_n"], got["bx_n"])
                _assert_mf_parity(ref["bx_ux"], got["bx_ux"])
            end
            @testset "MHD <-> Hermite Parity" begin
                _assert_mf_parity(ref["hm_u"], got["hm_u"])
                _assert_mf_parity(ref["hm_Ex"], got["hm_Ex"])
                _assert_mf_parity(ref["hm_Bx"], got["hm_Bx"])
                _assert_mf_parity(ref["hm_amr_u"], got["hm_amr_u"])
                _assert_mf_parity(ref["hm_amr_Bx"], got["hm_amr_Bx"])
            end
            @testset "Coupled Ionosphere FAC Parity" begin
                @test all(isfinite, got["iono_jr"])
                @test isapprox(ref["iono_jr"], got["iono_jr"]; rtol = IS_SP ? 1.0e-4 : 1.0e-10, atol = IS_SP ? 1.0e-4 : 1.0e-10)
            end
        end
    end
finally
    AMReX.amrex_finalize()
end
