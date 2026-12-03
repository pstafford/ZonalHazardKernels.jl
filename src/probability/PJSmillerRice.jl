# script / function to implement the miller rice scheme

using LinearAlgebra
using FastGaussQuadrature
using Distributions
using QuadGK
using Polynomials


# fast Miller & Rice (1983) function for a normal distribution as input
# see https://en.wikipedia.org/wiki/Gauss–Hermite_quadrature
# for an explanation of how the standard nodes and weights should be scaled
function miller_rice(n; nd::Normal=Normal())
    μ = mean(nd)
    σ = std(nd)
    n0i, w0i = gausshermite(n)
    ni = μ .+ sqrt(2)*σ*n0i
    wi = w0i/sqrt(π)
    return ni, wi
end


# matlab translation - this should be generic for any univariate distribution
# this is a more literal implementation of the Miller & Rice (1983) paper
function miller_rice(n, dist::UnivariateDistribution)

    # get the integration limits (these are the bounds of support)
    lower = minimum(dist)
    upper = maximum(dist)

    # Coefficients
    coefs = zeros(2n,1)
    for i = 1:2n
        f(x) = pdf(dist, x) * x^(i-1)
        coefs[i] = quadgk(f, lower, upper)[1]
    end

    # A matrix
    A = zeros(n,n)
    for i = 1:n
        A[:,i] = coefs[i:(i+n-1)]
    end

    # solve for the nodes
    b = -coefs[(n+1):end]
    C = A\b
    p = Polynomial([C; 1.0])
    raw_roots = reverse(roots(p))

    # For ill-conditioned problems, roots may have small imaginary parts.
    # Take real parts and warn if imaginary parts are significant.
    nodes = real.(raw_roots)

    # re-populate the A matrix
    for i = 1:n
        A[i,:] = nodes.^(i-1)
        b[i] = coefs[i]
    end
    # solve for the weights
    weights = A\b

    return nodes, weights
end

# example usage
# n = 3
# nd = Normal()
# @time ni, wi = miller_rice(n)
#
# snd = Normal(2,5)
# @time ni, wi = miller_rice(n; nd=snd)
#
# lnd = LogNormal()
# @time ni, wi = miller_rice(n, lnd)
