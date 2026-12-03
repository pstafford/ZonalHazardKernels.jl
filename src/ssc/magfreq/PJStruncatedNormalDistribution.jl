# implement a truncated normal distribution as a magnitude frequency relation

using Distributions: RealInterval, Normal, truncated

"""
	TruncatedNormalDistribution{T<:Real} <: MagnitudeFrequencyDistribution

Representation of a truncated normal distribution as a `MagnitudeFrequencyDistribution`.
"""
struct TruncatedNormalDistribution{T<:Real} <: MagnitudeFrequencyDistribution
	μ::T
	σ::T
	mmin::T
	mmax::T
	λmin::T
end

TruncatedNormalDistribution(μ, σ, mmin, mmax, λmin) = TruncatedNormalDistribution(μ, σ, mmin, mmax, λmin)
TruncatedNormalDistribution(μ, σ, mmin, mmax) = TruncatedNormalDistribution(μ, σ, mmin, mmax, 1.0)
TruncatedNormalDistribution(μ,σ) = TruncatedNormalDistribution(μ, σ, -Inf, Inf, 1.0)

"""
	support(tnd::TruncatedNormalDistribution)

`RealInterval` defining the support for the distribution.
"""
function support(tnd::TruncatedNormalDistribution)
	return RealInterval(tnd.mmin, tnd.mmax)
end

"""
	minimum(tnd::TruncatedNormalDistribution)

Minimum magnitude supported by the distribution.
"""
function minimum(tnd::TruncatedNormalDistribution)
	return tnd.mmin
end

"""
	maximum(tnd::TruncatedNormalDistribution)

Maximum magnitude supported by the distribution.
"""
function maximum(tnd::TruncatedNormalDistribution)
	return tnd.mmax
end

"""
	pdf(tnd::TruncatedNormalDistribution{T}, m::T) where T<:Real

Probability density function for the Uniform Distribution.
"""
function pdf(tn::TruncatedNormalDistribution{T}, m::T) where T<:Real
	tnd = truncated(Normal(tn.μ, tn.σ), tn.mmin, tn.mmax)
	return pdf(tnd, m)
end

"""
	cdf(tnd::TruncatedNormalDistribution{T}, m::T) where T<:Real

Cumulative distribution function for the Uniform Distribution.
"""
function cdf(tn::TruncatedNormalDistribution{T}, m::T) where T<:Real
	if m <= tn.mmin
		return zero(T)
	elseif m >= tn.mmax
		return one(T)
	end
	tnd = truncated(Normal(tn.μ, tn.σ), tn.mmin, tn.mmax)
	return cdf(tnd, m)
end

"""
	ccdf(tnd::TruncatedNormalDistribution{T}, m::T) where T<:Real

Complimentary cumulative distribution function for the Uniform Distribution.
"""
function ccdf(tn::TruncatedNormalDistribution{T}, m::T) where T<:Real
	return 1.0 - cdf(tn, m)
end

"""
	invcdf(tnd::TruncatedNormalDistribution{T}, p::T) where T<:Real

Inverse cdf function for the Uniform distribution.
"""
function invcdf(tn::TruncatedNormalDistribution{T}, p::T) where T<:Real
	tnd = truncated(Normal(tn.μ, tn.σ), tn.mmin, tn.mmax)
	return quantile(tnd, p)
end

"""
	quantile(tnd::TruncatedNormalDistribution{T}, p::T) where T<:Real

Quantile of the uniform distribution.
"""
function quantile(tnd::TruncatedNormalDistribution{T}, p::T) where T<:Real
	return invcdf(tnd, p)
end
