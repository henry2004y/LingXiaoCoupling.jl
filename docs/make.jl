using Documenter
using DocumenterVitepress
using AMReX
using LingXiaoCoupling

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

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
