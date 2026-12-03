# Reference (direct) hazard used for verification of the kernel: source quadrature, rupture
# enumeration for an area source, and the GMM × b-value × rate tree accumulation.
# Extracted from SeismicHazardAnalysis.jl (src/hazard/PJShazardCurve.jl).

using Distributions

using ..Geometry
using ..Probability
using ..SiteProperties
using ..SeismicSourceModels
using ..GroundMotionModels
using ..GroundMotions: GroundMotion, EpsilonTruncation, NoTruncation, ccdf, accumulate_hazard!

mutable struct HazardCurve{T<:Real}
    im::Vector{T}
    λ::Vector{T}
end

"""
    SourceQuadrature{T<:Real}

Precomputed Gauss quadrature nodes and weights for all continuous dimensions of an area source.
GMM-independent — depends only on the source's distributions.
"""
struct SourceQuadrature{T<:Real}
    m_nodes::Vector{T}
    m_weights::Vector{T}
    z_nodes::Vector{T}
    z_weights::Vector{T}
    θ_nodes::Vector{T}
    θ_weights::Vector{T}
    δ_nodes::Vector{T}
    δ_weights::Vector{T}
    xθ_nodes::Vector{T}
    xθ_weights::Vector{T}
    yδ_nodes::Vector{T}
    yδ_weights::Vector{T}
end

"""
    setup_source_quadrature(asrc::AreaSource{T}; n_m=10, n_z=3, n_θ=5, n_δ=2, n_xθ=3, n_yδ=2) where T<:Real

Precompute quadrature nodes and weights for all continuous dimensions of an area source.
This is GMM-independent and should be called once per source.

Uses uniform-bin centroids (via QuadGK) for magnitude — optimal for the sharply-varying
GutenbergRichter integrand — and Gauss-Legendre via CDF transformation for all other
dimensions where the dependence is smooth.
"""
function setup_source_quadrature(asrc::AreaSource{T};
        n_m::Int=10, n_z::Int=3, n_θ::Int=5, n_δ::Int=2, n_xθ::Int=3, n_yδ::Int=2
    ) where T<:Real
    # Magnitude: uniform-bin centroids — better for GR's exponential PDF × strong M-scaling
    m_nodes, m_weights = discrete_nodes_and_weights_uniform_node_bins(asrc.magFreqDist, n_m)
    # All other dimensions: Gauss-Legendre via CDF transformation — exponential convergence
    z_nodes, z_weights = discrete_nodes_and_weights_gauss_legendre(asrc.depthDist, n_z)
    θ_nodes, θ_weights = discrete_nodes_and_weights_gauss_legendre(asrc.strikeDist, n_θ)
    δ_nodes, δ_weights = discrete_nodes_and_weights_gauss_legendre(asrc.dipDist, n_δ)
    xθ_nodes, xθ_weights = discrete_nodes_and_weights_gauss_legendre(asrc.hypoStrikeDist, n_xθ)
    yδ_nodes, yδ_weights = discrete_nodes_and_weights_gauss_legendre(asrc.hypoDepthDist, n_yδ)

    return SourceQuadrature{T}(m_nodes, m_weights, z_nodes, z_weights,
        θ_nodes, θ_weights, δ_nodes, δ_weights, xθ_nodes, xθ_weights, yδ_nodes, yδ_weights)
end

"""
    _rake_nodes_weights(rakeDist, n_rake)

Discretise a source's rake distribution into nodes/weights **independently of
any GMM** (the GMM classifies each node's mechanism downstream from the rake
itself). A near-degenerate distribution (support narrower than 0.01°) collapses
to a single node at the mean, preserving the deterministic single-mechanism
behaviour exactly.
"""
function _rake_nodes_weights(rakeDist, n_rake::Int)
    sup = Distributions.support(rakeDist)
    if (sup.ub - sup.lb) < 0.01
        return [Distributions.mean(rakeDist)], [1.0]
    end
    return discrete_nodes_and_weights_uniform_node_bins(rakeDist, n_rake)
end

struct BranchHazardResult{T<:Real}
    curves::Vector{HazardCurve{T}}
    weights::Vector{T}
end

function _gr_bin_weights(mfd, n_m::Int)
    edges = range(minimum(mfd), maximum(mfd); length = n_m + 1)
    w = Vector{Float64}(undef, n_m)
    @inbounds for i in 1:n_m
        w[i] = cdf(mfd, edges[i+1]) - cdf(mfd, edges[i])
    end
    return w
end

"""
    enumerate_area_scenarios(asrc::AreaSource, site::Site; kwargs...)
        -> (ruptures, base_w, mbin, n_m)

Enumerate every virtual rupture of `asrc` at `site` over a fixed (GMM- and
b-independent) static polar discretisation. Returns the ruptures, their base
weight (cell-area fraction × source activity rate × all node weights EXCEPT the
magnitude-bin mass), the magnitude-bin index of each over `n_m` uniform bins
spanning the source MFD support, and the bin count. Factoring the magnitude-bin
mass out lets a logic-tree branch's b-value/mmax re-apply it without recomputing
any geometry — the enumeration contract behind
[`compute_area_tree_hazard_reuse`](@ref) and the logic-tree compiler's ρ
artifacts. Keyword arguments are the polar/source discretisation
(`numθ, numr, n_m, n_z, n_θ, n_δ, n_xθ, n_yδ, n_rake`).
"""
function enumerate_area_scenarios(asrc::AreaSource{T}, site::Site{T};
        numθ::Int = 0, numr::Int = 5, n_m::Int = 10, n_z::Int = 3,
        n_θ::Int = 5, n_δ::Int = 2, n_xθ::Int = 3, n_yδ::Int = 2,
        n_rake::Int = 5) where {T<:Real}

    quad = setup_source_quadrature(asrc; n_m=n_m, n_z=n_z, n_θ=n_θ, n_δ=n_δ, n_xθ=n_xθ, n_yδ=n_yδ)
    # Place magnitude nodes at fixed bin MIDPOINTS: b-independent (so the geometry
    # is shared across branches) and matching OpenQuake's TruncatedGRMFD bin
    # centres (so the cross-engine comparison evaluates the same representative
    # magnitudes). The bin mass is re-applied per branch via `_gr_bin_weights`;
    # quad.m_weights here cancels out of `base_w`, so only the node magnitude
    # matters. The bin edges range(mmin, mmax, n_m+1) match `_gr_bin_weights`.
    m_edges = range(T(minimum(asrc.magFreqDist)), T(maximum(asrc.magFreqDist)); length = n_m + 1)
    m_mid = T[(m_edges[i] + m_edges[i+1]) / 2 for i in 1:n_m]
    quad = SourceQuadrature{T}(m_mid, quad.m_weights, quad.z_nodes, quad.z_weights,
        quad.θ_nodes, quad.θ_weights, quad.δ_nodes, quad.δ_weights,
        quad.xθ_nodes, quad.xθ_weights, quad.yδ_nodes, quad.yδ_weights)
    rake_nodes, rake_weights = _rake_nodes_weights(asrc.rakeDist, n_rake)
    cells = discretise_area_source_static(asrc, site, numθ, numr)
    source_area, _ = compute_area_and_centroid(asrc.polygons)

    ruptures = Rupture{T}[]
    base_w = T[]
    mbin = Int[]
    n_mq = length(quad.m_nodes)

    for cell in cells
        cell_area, centroid = compute_area_and_centroid(cell)
        cell_area <= zero(T) && continue
        frac = cell_area / source_area
        for im in 1:n_mq
            wm = quad.m_weights[im]
            wm <= zero(T) && continue
            _visit_cell_magnitude_scenarios(im, centroid, asrc, quad, rake_nodes, rake_weights) do rup, w
                push!(ruptures, rup)
                push!(base_w, frac * w / wm)   # frac · λ0 · (all node weights except magnitude)
                push!(mbin, im)
            end
        end
    end
    return ruptures, base_w, mbin, n_mq
end

function _area_tree_weights(::Type{T}, n_b, n_r, gmms, ssm_weight, gmm_weights) where {T<:Real}
    ssmw = ssm_weight === nothing ? one(T) / (n_b * n_r) : T(ssm_weight)
    gmw = gmm_weights === nothing ? fill(one(T) / length(gmms), length(gmms)) : T.(gmm_weights)
    return ssmw, gmw
end

"""
    compute_area_tree_hazard_reuse(imvalues, period, site, asrc, gmms, bvalues, rates; kwargs...)

Hazard curve for every branch of a GMM × b-value × activity-rate logic tree over
the single area source `asrc`, via the RuptureScenarios reuse path: ONE rupture
enumeration, ONE shared predictor SoA, ONE GMM evaluation per model, then a cheap
re-weighted accumulation per branch.

Branch order matches `enumerate_branches([SSMNode, GMMNode])` with the SSM models
ordered b-outer / rate-inner — i.e. for each `(b, rate)` in that order, for each
GMM in `gmms`. Returns a `BranchHazardResult` whose `weights` are
`ssm_weight · gmm_weight` (equal weights by default).

Bit-identical to [`compute_area_tree_hazard_naive`](@ref) on the same
discretisation; the only difference is that the naive path re-enumerates the
ruptures and re-evaluates every GMM per branch.
"""
function compute_area_tree_hazard_reuse(imvalues::Vector{T}, period::T, site::Site{T},
        asrc::AreaSource{T}, gmms::AbstractVector, bvalues::AbstractVector,
        rates::AbstractVector;
        ssm_weight = nothing, gmm_weights = nothing,
        numθ::Int = 0, numr::Int = 5, n_m::Int = 10, n_z::Int = 3,
        n_θ::Int = 5, n_δ::Int = 2, n_xθ::Int = 3, n_yδ::Int = 2, n_rake::Int = 5,
        threaded::Bool = Threads.nthreads() > 1,
        truncation::EpsilonTruncation = NoTruncation) where {T<:Real}

    ruptures, base_w, mbin, n_mq = enumerate_area_scenarios(asrc, site;
        numθ=numθ, numr=numr, n_m=n_m, n_z=n_z, n_θ=n_θ, n_δ=n_δ, n_xθ=n_xθ, n_yδ=n_yδ, n_rake=n_rake)
    mmin = T(minimum(asrc.magFreqDist)); mmax = T(maximum(asrc.magFreqDist))
    return compute_tree_hazard_from_scenarios(imvalues, period, site, ruptures, base_w, mbin,
        n_mq, mmin, mmax, gmms, bvalues, rates;
        ssm_weight=ssm_weight, gmm_weights=gmm_weights, threaded=threaded, truncation=truncation)
end

"""
    compute_tree_hazard_from_scenarios(imvalues, period, site, ruptures, base_w, mbin,
        n_m, mmin, mmax, gmms, bvalues, rates; kwargs...)

The GMM × b-value × activity-rate tree accumulation engine, decoupled from how the
scenarios were generated. Given a pre-built scenario batch — `ruptures`, their
`base_w` (per-rupture weight EXCLUDING the magnitude-bin mass and the rate
multiplier), and `mbin` (the index of each rupture's magnitude bin, 1:`n_m` over
`[mmin, mmax]`) — it builds one shared predictor SoA, evaluates each GMM once, and
re-weights per branch. `bvalues` reshape the fixed-bin GR mass; `rates` scale it
linearly. Used by the polar [`compute_area_tree_hazard_reuse`](@ref) and by the
OpenQuake-grid mimic benchmark, so both share the identical accumulation path.

Branch order: for each `(b, rate)` (b-outer, rate-inner), for each GMM.

When `threaded` (default: on whenever more than one Julia thread is available) the
independent per-branch accumulations — which dominate the cost for a logic tree
over many ruptures — run with `Threads.@threads`, and the GMM evaluations run
concurrently across models. Results are bit-identical to the serial path (each
branch's accumulation is self-contained and order-independent).
"""
function compute_tree_hazard_from_scenarios(imvalues::Vector{T}, period::T, site::Site{T},
        ruptures::AbstractVector{<:Rupture{T}}, base_w::AbstractVector{T},
        mbin::AbstractVector{<:Integer}, n_m::Int, mmin::Real, mmax::Real,
        gmms::AbstractVector, bvalues::AbstractVector, rates::AbstractVector;
        ssm_weight = nothing, gmm_weights = nothing,
        threaded::Bool = Threads.nthreads() > 1,
        truncation::EpsilonTruncation = NoTruncation) where {T<:Real}

    n = length(ruptures)
    log_im = log.(imvalues)

    # one predictor SoA shared by every GMM (union of all GMMs' inputs)
    scen = build_scenarios(ruptures, site, merge_inputs(gmms...))

    # one GMM evaluation per model on the shared SoA (independent across models)
    n_g = length(gmms)
    motions = Vector{Tuple{Vector{T},Vector{T}}}(undef, n_g)
    _eval_gmm(jg) = begin
        lnIM = Vector{T}(undef, n); σ = Vector{T}(undef, n)
        compute_motions!(lnIM, σ, gmms[jg], period, scen, site)
        motions[jg] = (lnIM, σ)
    end
    if threaded
        Threads.@threads for jg in 1:n_g; _eval_gmm(jg); end
    else
        for jg in 1:n_g; _eval_gmm(jg); end
    end

    # b-value bin masses (fixed nodes, varying weights), and the b-dependent
    # per-rupture weight factor (rate- and GMM-independent), precomputed once per b
    binws = [_gr_bin_weights(GutenbergRichter(T(mmin), T(mmax), T(b), one(T)), n_m) for b in bvalues]
    nb = length(bvalues); nr = length(rates)
    wfacs = Vector{Vector{T}}(undef, nb)
    for jb in 1:nb
        wf = Vector{T}(undef, n); bw = binws[jb]
        @inbounds for i in 1:n; wf[i] = base_w[i] * bw[mbin[i]]; end
        wfacs[jb] = wf
    end

    ssmw, gmw = _area_tree_weights(T, nb, nr, gmms, ssm_weight, gmm_weights)
    ntot = nb * nr * n_g
    curves = Vector{HazardCurve{T}}(undef, ntot)
    weights = Vector{T}(undef, ntot)

    # one independent accumulation per logic-tree branch; idx decodes to
    # (b-outer, rate, gmm-inner) so the result order matches the serial nesting.
    _branch(idx) = begin
        jb = (idx - 1) ÷ (nr * n_g) + 1
        rmn = (idx - 1) % (nr * n_g)
        ir = rmn ÷ n_g + 1
        jg = rmn % n_g + 1
        wbr = wfacs[jb] .* T(rates[ir])
        lnIM, σ = motions[jg]
        λ = zeros(T, length(imvalues))
        accumulate_hazard!(λ, log_im, lnIM, σ, wbr, truncation)
        curves[idx] = HazardCurve(copy(imvalues), λ)
        weights[idx] = ssmw * gmw[jg]
    end
    if threaded
        Threads.@threads for idx in 1:ntot; _branch(idx); end
    else
        for idx in 1:ntot; _branch(idx); end
    end
    return BranchHazardResult(curves, weights)
end


function _sof_from_rake(rake::Real)
    r = mod(rake + 180, 360) - 180   # normalise to (-180, 180]
    abs(r) <= 30 || abs(r) >= 150 ? :StrikeSlip :
        r > 0                     ? :Reverse :
                                    :Normal
end

# _visit_cell_magnitude_scenarios(f, im, centroid, asrc, quad, rake_nodes, rake_weights)
#
# Enumerate every rupture scenario for one magnitude node `im` of an area-source
# cell — the tensor product of (depth, strike, dip, rake, hypo-strike, hypo-depth)
# quadrature/discretisation nodes — and invoke `f(rup, weight)` for each. This is
# the single source-side enumeration shared by the hazard sweep (which accumulates
# `weight·ccdf`) and by scenario-store population (which retains `(rup, weight)`).
#
# Enumeration is GMM-agnostic: each scenario carries its continuous `rake`, and
# the mechanism is derived by the GMM at evaluation time. `weight` already
# includes the source activity rate `λmin` and all node weights.
@inline function _visit_cell_magnitude_scenarios(f::F, im::Int, centroid,
        asrc::AreaSource, quad::SourceQuadrature, rake_nodes, rake_weights) where {F}
    M = quad.m_nodes[im]
    w_m = quad.m_weights[im]
    λmin = asrc.magFreqDist.λmin
    for iz in eachindex(quad.z_nodes)
        z = quad.z_nodes[iz]
        w_z = quad.z_weights[iz]
        hypocentre = Point(centroid.x, centroid.y, z)
        for iθ in eachindex(quad.θ_nodes)
            θ = quad.θ_nodes[iθ]
            w_θ = quad.θ_weights[iθ]
            for iδ in eachindex(quad.δ_nodes)
                δ = quad.δ_nodes[iδ]
                w_δ = quad.δ_weights[iδ]
                for ir in eachindex(rake_nodes)
                    rake = rake_nodes[ir]
                    w_λ = rake_weights[ir]
                    sof = _sof_from_rake(rake)
                    for ixθ in eachindex(quad.xθ_nodes)
                        xθ = quad.xθ_nodes[ixθ]
                        w_xθ = quad.xθ_weights[ixθ]
                        for iyδ in eachindex(quad.yδ_nodes)
                            yδ = quad.yδ_nodes[iyδ]
                            w_yδ = quad.yδ_weights[iyδ]

                            rup = rupture_from_hypocentre_with_source_scaling(
                                hypocentre, θ, δ, M, xθ, yδ, sof, asrc.scalingRelation)
                            rup = with_rake(rup, rake)
                            w = λmin * w_m * w_z * w_θ * w_δ * w_λ * w_xθ * w_yδ
                            f(rup, w)
                        end
                    end
                end
            end
        end
    end
    return nothing
end
