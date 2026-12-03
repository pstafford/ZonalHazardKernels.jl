# script implementing a generic discrete distribution type

# using ..SeismicSourceModels
# using ..MagnitudeFrequencyDistributions

using Distributions
# include("PJSmillerRice.jl")

using StatsBase
using Statistics
using QuadGK
using FastGaussQuadrature



function discrete_nodes_and_weights_miller_rice(univariate::Distribution{Univariate,Continuous}, numNodes::Integer)
    # check for any meaningless nodes/weights
    # get the support range for the distribution
    rng = support(univariate)
    mr_n, mr_w = miller_rice(numNodes, univariate)

    rid = findall( (mr_n .>= rng.lb) .& (mr_n .<= rng.ub) )

    nw = [ mr_n[rid] mr_w[rid] ]
    snw = sortslices(nw, dims=1, lt = (x,y) -> isless(x[1],y[1]))
    return snw[:,1], snw[:,2]
end


function discrete_nodes_and_weights_gauss_legendre(univariate::Distribution{Univariate,Continuous}, numNodes::Integer)
    # Gauss-Legendre quadrature via CDF transformation:
    #   ∫ g(x) p(x) dx = ∫₀¹ g(F⁻¹(u)) du
    # where F is the CDF. Gauss-Legendre on [0,1] gives optimal nodes/weights.
    # All nodes are guaranteed within support; numerically stable for any distribution.
    gl_nodes, gl_weights = gausslegendre(numNodes)
    # Map from [-1,1] to [0,1]
    u_nodes = (gl_nodes .+ 1) ./ 2
    u_weights = gl_weights ./ 2
    # Map through inverse CDF to get physical nodes
    nodes = quantile.(univariate, u_nodes)
    return nodes, u_weights
end


function discrete_nodes_and_weights_uniform_node_bins(univariate::Distribution{Univariate,Continuous}, numNodes::Integer)
    # partition the support range into uniform bins
    # if the support range is unbounded then use extreme quantiles (equivalent to ±6σ)
    rng = support(univariate)
    if rng.lb == -Inf
        nlb = quantile(univariate,1e-9)
    else
        nlb = rng.lb
    end
    if rng.ub == Inf
        nub = quantile(univariate, 1.0-1e-9)
    else
        nub = rng.ub
    end

    # partition the range of the distribution into uniform steps
    binEdges = range(nlb, stop=nub, length=numNodes+1)

    # compute the node locations as the centroids within each bin
    ni = Vector{Float64}()
    wi = Vector{Float64}()

    integrand(x) = x*pdf(univariate, x)

    for i in 1:numNodes
        if i == 1
            weight = cdf(univariate, binEdges[i+1])
            node = quadgk(integrand, -Inf, binEdges[i+1])[1] / weight
        elseif i == numNodes
            weight = ccdf(univariate, binEdges[i])
            node = quadgk(integrand, binEdges[i], Inf)[1] / weight
        else
            weight = cdf(univariate, binEdges[i+1]) - cdf(univariate, binEdges[i])
            node = quadgk(integrand, binEdges[i], binEdges[i+1])[1] / weight
        end
        push!(ni, node)
        push!(wi, weight)
    end

    return ni, wi
end

function discrete_nodes_and_weights_uniform_prob_bins(univariate::Distribution{Univariate,Continuous}, numNodes::Integer)
    # partition the range of the distribution into uniform steps (based upon the cdf)
    probBinEdges = range(0.0, stop=1.0, length=numNodes+1)

    # compute the node locations as the centroids within each bin
    ni = Vector{Float64}()
    wi = Vector{Float64}()

    integrand(x) = x*pdf(univariate, x)
        
    for i in 1:numNodes
        weight = probBinEdges[i+1] - probBinEdges[i]
        nlo = quantile(univariate, probBinEdges[i])
        nhi = quantile(univariate, probBinEdges[i+1])
        node = quadgk(integrand, nlo, nhi)[1] / weight
        push!(ni, node)
        push!(wi, weight)
    end

    return ni, wi
end


function discrete_nodes_and_weights(univariate::Distribution{Univariate,Continuous}, numNodes::Integer; method::String="UniformNodes")
    if method == "MillerRice"
        return discrete_nodes_and_weights_miller_rice(univariate, numNodes)
    elseif method == "UniformProbs"
        return discrete_nodes_and_weights_uniform_prob_bins(univariate, numNodes)
    else
        return discrete_nodes_and_weights_uniform_node_bins(univariate, numNodes)
    end
end

# test the function

# μ = 0.0
# σ = 1.0
# lo = -3.0
# hi = +3.0
#
# nd = Normal(μ, σ)
# tnd = truncated(Normal(μ, σ), lo, hi)
#
# support(nd)
# rng = support(tnd)
# rng.lb
#
# n = 15
#
# ni_un, wi_un = discrete_nodes_and_weights_uniform_node_bins(tnd, n)
# ni_up, wi_up = discrete_nodes_and_weights_uniform_prob_bins(tnd, n)
# ni_mr, wi_mr = discrete_nodes_and_weights_miller_rice(tnd, n)
#
# ni, wi = miller_rice(n, tnd)
#
# nw = [ ni wi ]
#
# sortslices(nw, dims=1, lt = (x,y) -> isless(x[1],y[1]))
#
# mean(ni_un, weights(wi_un))
# std(ni_un, weights(wi_un), corrected=false)
#
# mean(ni_up, weights(wi_up))
# std(ni_up, weights(wi_up), corrected=false)
#
# mean(ni_mr, weights(wi_mr))
# std(ni_mr, weights(wi_mr), corrected=false)
#
#
#
# ni, wi = discrete_nodes_and_weights(nd, 13)
#
# mean(ni, weights(wi))
# std(ni, weights(wi), corrected=false)
#
# tni, twi = discrete_nodes_and_weights(tnd, 13)
# sum(twi)
#
# mean(tnd)
# std(tnd)
# mean(tni, weights(twi))
# std(tni, weights(twi), corrected=false)
