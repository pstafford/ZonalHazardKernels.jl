# Worked example: configuration C1 of the paper at Hinkley Point (PGA).
#
# The 2020 UK national seismic hazard model's 22 area zones with their full recurrence
# uncertainty (25 (a, b) branches per zone, bipartite populations in MMCW and MENA), the
# regional Mmax distribution, five hypocentral depths and 15 GMM branches (Douglas et al.
# 2024, 5-branch Rrup backbone × Al Atik 2015 σ low/central/high). 10,000 epistemic
# realisations; mean hazard and fractiles.
#
# Steps, as in the paper:
#   1. build the regional kernel geometry and the kernels, once (independent of the site);
#   2. project the zones onto the site-centred mesh (W_s) and collapse the kernels (H_s);
#   3. contract H_s with the rate matrix V of all realisations, Λ = H_s V;
#   4. accumulate the weighted mean and fractiles.
#
# Data: the BGS seismic source characterisation model, SSCmodel.zip, from
#   https://www.earthquakes.bgs.ac.uk/hazard/UKhazard2020.html
# (Mosca et al. 2022, Bull Earthquake Eng 20:633–675). Unzip it and point BGS_SSC_DIR at the
# folder holding `geometry_SSCmodel` and `FMD_SSCmodel.txt`.
#
# Run from the package root:
#   BGS_SSC_DIR=/path/to/SSCmodel julia --project=. -t 4 examples/uk_nshm2020_hinkley_point.jl
#
# On a laptop with 4 threads (Apple M2) the kernels take about 23 s to build (once per region
# and period) and each site about 0.14 s. The realisations are drawn in a different order from
# the paper's C1 script, so mean and fractiles differ from the paper's by sampling error
# (about 1-2%). Absolute hazard values depend on the testbed choices listed in the paper and
# are not estimates of UK hazard.

using ZonalHazardKernels, Distributions, Printf, Random

const SSC_DIR = get(ENV, "BGS_SSC_DIR", "")
isdir(SSC_DIR) || error("set BGS_SSC_DIR to the unzipped BGS SSCmodel folder (see the header)")

# ── projection: spherical Lambert azimuthal equal-area at (2.5°W, 55°N), km ──────────────
function laea(lon, lat; lon0 = -2.5, lat0 = 55.0, R = 6371.0)
    λ, φ, λ0, φ0 = deg2rad(lon), deg2rad(lat), deg2rad(lon0), deg2rad(lat0)
    k = sqrt(2 / (1 + sin(φ0) * sin(φ) + cos(φ0) * cos(φ) * cos(λ - λ0)))
    return R * k * cos(φ) * sin(λ - λ0), R * k * (cos(φ0) * sin(φ) - sin(φ0) * cos(φ) * cos(λ - λ0))
end

# ── BGS files ───────────────────────────────────────────────────────────────────────────
"""Zones from `geometry_SSCmodel`: (name, vertices in LAEA km), in file order."""
function read_zones(path)
    lines = readlines(path); zones = Tuple{String,Vector{NTuple{2,Float64}}}[]; i = 1
    while i <= length(lines)
        s = strip(lines[i])
        if occursin(',', s) && occursin(r"^[A-Z]", s)
            name, nv = strip.(split(s, ',')); nv = parse(Int, nv)
            ll = [(parse(Float64, f[2]), parse(Float64, f[1])) for f in (split(strip(lines[i + k])) for k in 1:nv)]
            length(ll) > 1 && ll[end] == ll[1] && pop!(ll)
            push!(zones, (String(name), [laea(p...) for p in ll])); i += nv + 1
        else
            i += 1
        end
    end
    return zones
end

"""Recurrence branches from `FMD_SSCmodel.txt`: name => (log10 N(Mw ≥ 3), b, w) per population.
Corrects two typos in the file: a decimal comma in CORN and the population name MMC1 (MMCW1)."""
function read_fmd(path)
    lines = readlines(path); raw = Dict{String,Matrix{Float64}}(); i = 1
    while i <= length(lines)
        s = strip(lines[i])
        if !isempty(s) && occursin(r"^[A-Z][A-Z0-9]*$", s)
            name = s == "MMC1" ? "MMCW1" : String(s)
            j = i + 1; while isempty(strip(lines[j])); j += 1; end
            n = parse(Int, strip(lines[j]))
            raw[name] = permutedims(hcat([parse.(Float64, split(replace(lines[j + k], ',' => '.'))[1:3]) for k in 1:n]...))
            i = j + n + 1
        else
            i += 1
        end
    end
    pops = Dict{String,Vector{Matrix{Float64}}}()
    for (name, M) in raw
        M[:, 3] ./= sum(M[:, 3])
        if (endswith(name, "1") || endswith(name, "2")) && haskey(raw, name[1:end-1] * (name[end] == '1' ? "2" : "1"))
            base = name[1:end-1]; p = parse(Int, name[end:end])
            v = get!(pops, base, Matrix{Float64}[zeros(0, 3), zeros(0, 3)]); v[p] = M
        else
            pops[name] = [M]
        end
    end
    return pops
end

zones = read_zones(joinpath(SSC_DIR, "geometry_SSCmodel"))
fmd = read_fmd(joinpath(SSC_DIR, "FMD_SSCmodel.txt"))
polys = [Polygon([Point(x, y, 0.0) for (x, y) in xy]) for (_, xy) in zones]
areas = [abs(compute_area_and_centroid(p)[1]) for p in polys]
nz = length(zones)

# ── model settings (configuration C1) ───────────────────────────────────────────────────
const MEDGES = collect(4.0:0.1:7.1); nq = length(MEDGES) - 1
const MMAX = [6.5, 6.7, 6.9, 7.1]; const MMAX_W = [0.5, 0.2, 0.2, 0.1]
const SPLIT = 4.5                                  # bipartite zones: population 2 at Mw ≥ 4.5
const DEPTHS = [5.0, 10.0, 15.0, 20.0, 25.0]; const DEPTH_W = [0.25, 0.35, 0.20, 0.15, 0.05]
const SIGMA = [:low, :central, :high]; const SIGMA_W = [0.185, 0.63, 0.185]
const IMS = exp.(range(log(1e-4), log(10.0); length = 45))
const K = 10_000
const SITE = ("Hinkley Point", -3.13, 51.21)

fixed(x) = Uniform(x - 1e-6, x + 1e-6)
regime(d) = AreaSource("uk", GutenbergRichter(4.0, 7.1, 1.0, 1.0), fixed(d), Uniform(0.0, 360.0), fixed(90.0),
                       fixed(0.0), Uniform(0.0, 1.0), Uniform(0.0, 1.0), [polys[1]], WellsCoppersmith1994())
mesh = KernelMesh(r_max = 500.0, dr0 = 0.25, growth = 1.1, dr_max = 2.0, ntheta_fixed = 288)
QK = (n_z = 1, n_θ = 16, n_δ = 1, n_xθ = 3, n_yδ = 2, n_rake = 1)
_, w5 = douglas2024_branches(5; metric = :rrup)
gb = [(i, s) for i in 1:5 for s in 1:3]; gw = [w5[i] * SIGMA_W[s] for (i, s) in gb]; G = length(gb)

# ── 1. regional kernels: once, for every site ───────────────────────────────────────────
t_build = @elapsed begin
    geoms = [build_kernel_geometry(mesh, regime(d), MEDGES; symmetry = :isotropic, QK...) for d in DEPTHS]
    kerns = [combine_kernels([build_kernel(geoms[i], DouglasEtAl2024(nbranch = 5, branch = gb[g][1], metric = :rrup,
                              sigma = SIGMA[gb[g][2]]), 0.0, IMS) for i in eachindex(DEPTHS)], DEPTH_W) for g in 1:G]
end
@printf("regional kernels (%d GMM branches × %d depths, PGA): %.1f s\n", G, length(DEPTHS), t_build)

# ── epistemic realisations: rate matrix V (n_z·n_q × K) and a GMM branch per realisation ─
pick(u, w) = (c = 0.0; for i in eachindex(w); c += w[i]; u < c && return i; end; lastindex(w))
rng = Xoshiro(20261128)
V = zeros(nz * nq, K)
for k in 1:K
    mmax = MMAX[pick(rand(rng), MMAX_W)]
    for (z, (name, _)) in enumerate(zones)
        P = fmd[name]; rates = zeros(nq)
        for (p, M) in enumerate(P)
            r = M[pick(rand(rng), M[:, 3]), :]
            lims = length(P) == 1 ? (mlo = -Inf, mhi = Inf) : p == 1 ? (mlo = -Inf, mhi = SPLIT) : (mlo = SPLIT, mhi = Inf)
            rates .+= gr_bin_rates(MEDGES, exp10(r[1]), 3.0, r[2], mmax; lims...)
        end
        for q in 1:nq; V[(q - 1) * nz + z, k] = rates[q] / areas[z]; end      # rate density per km²
    end
end
gidx = [pick(rand(rng), gw) for _ in 1:K]

# ── 2–4. per site: projection, collapse, contraction, statistics ────────────────────────
function site_hazard(x0, y0)
    W = site_projection_polygons(mesh, x0, y0, [[p] for p in polys])
    Hs = collapse_kernel(kerns, W)                       # all GMM branches share one slot projection
    st = HazardStatistics(length(IMS))
    for g in 1:G
        ks = findall(==(g), gidx); isempty(ks) && continue
        accumulate_statistics!(st, kernel_hazard(Hs[g], V[:, ks]), ones(length(ks)))
    end
    return st
end
name, lon, lat = SITE; x0, y0 = laea(lon, lat)
site_hazard(x0, y0)                                      # first call compiles
t_site = @elapsed st = site_hazard(x0, y0)
@printf("%s: projection, collapse, %d realisations and statistics in %.2f s\n", name, K, t_site)

im_at(λ, afe) = (i = findlast(>=(afe), λ); (i === nothing || i == length(λ)) ? NaN :
    exp(log(IMS[i]) + (log(afe) - log(λ[i])) / (log(λ[i+1]) - log(λ[i])) * (log(IMS[i+1]) - log(IMS[i]))))
@printf("\nPGA (g) at AFE      mean     p5    p16    p50    p84    p95\n")
for afe in (1e-4, 1e-5, 1e-6)
    @printf("  %.0e         %6.3f", afe, im_at(hazard_mean(st), afe))
    for p in (0.05, 0.16, 0.5, 0.84, 0.95); @printf(" %6.3f", im_at(hazard_fractile(st, p), afe)); end
    println()
end
