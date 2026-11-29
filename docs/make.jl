using Documenter
using DocumenterVitepress
using Literate
using AMReX
using LingXiaoCoupling

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

const EXAMPLES_DIR = joinpath(@__DIR__, "..", "examples")
const EXAMPLES_OUT = joinpath(@__DIR__, "src", "examples")
mkpath(EXAMPLES_OUT)

const DEMO_SCRIPTS = [
    "01_mhd_hybrid_pic.jl",
    "02_multifluid_implicit_pic.jl",
    "03_mhd_explicit_pic.jl",
    "04_mhd_boltzx_vlasov.jl",
    "05_mhd_hermite_vlasov.jl",
]

for script in DEMO_SCRIPTS
    Literate.markdown(
        joinpath(EXAMPLES_DIR, script),
        EXAMPLES_OUT;
        documenter = true,
        credit = false,
    )
end

DocMeta.setdocmeta!(
    LingXiaoCoupling,
    :DocTestSetup,
    :(using AMReX, LingXiaoCoupling);
    recursive = true,
)

try
    has_git = isdir(joinpath(@__DIR__, "..", ".git"))
    makedocs(;
        modules = [LingXiaoCoupling],
        authors = "Hongyang Zhou <hyzhou@umich.edu> and contributors",
        repo = has_git ? Remotes.GitHub("henry2004y", "LingXiaoCoupling.jl") : "",
        sitename = "LingXiaoCoupling.jl",
        format = DocumenterVitepress.MarkdownVitepress(
            repo = "github.com/henry2004y/LingXiaoCoupling.jl",
            devbranch = "main",
            devurl = "dev",
            build_vitepress = get(ENV, "BUILD_VITEPRESS", "true") == "true",
        ),
        pages = [
            "Home" => "index.md",
            "Concepts & Architecture" => [
                "Overview & Shared AmrCore" => "concepts.md",
                "Setup, Configuration & Units" => "setup.md",
            ],
            "Solver Guides" => [
                "MHD / Multi-Fluid ↔ PIC" => "usage_pic.md",
                "MHD ↔ Vlasov DG (BoltzX & Hermite)" => "usage_vlasov.md",
                "Dynamic AMR, MPI & Extending" => "amr_and_mpi.md",
            ],
            "Coupling Demonstrations" => [
                "MHD (MhdPeEq) ↔ Hybrid-PIC" => "examples/01_mhd_hybrid_pic.md",
                "5-Moment Fluid ↔ Implicit Full-PIC" => "examples/02_multifluid_implicit_pic.md",
                "MHD ↔ Explicit Full-PIC" => "examples/03_mhd_explicit_pic.md",
                "MHD ↔ BoltzX Hybrid-Vlasov DG" => "examples/04_mhd_boltzx_vlasov.md",
                "MHD ↔ Hermite AW-Hermite DG" => "examples/05_mhd_hermite_vlasov.md",
            ],
            "API Reference" => "api.md",
        ],
        checkdocs = :exports,
        warnonly = [:cross_references],
    )

    DocumenterVitepress.deploydocs(;
        repo = "github.com/henry2004y/LingXiaoCoupling.jl",
        target = joinpath(@__DIR__, "build"),
        branch = "gh-pages",
        devbranch = "main",
        push_preview = true,
    )
finally
    GC.gc()
    if AMReX.amrex_initialized()
        AMReX.amrex_finalize()
    end
end
