# implementation of a Dirac Delta distribution

using Distributions: RealInterval

"""
	DiracDeltaDistribution{T<:Real} <: MagnitudeFrequencyDistribution

Dirac Delta Distribution representation for a magnitude-freuquency distribution.
Note that this is essentially an infinite spike at `mdelta`, but also includes a rate parameter.
"""
struct DiracDeltaDistribution{T<:Real} <: MagnitudeFrequencyDistribution
	mdelta::T
	λmin::T
end

DiracDeltaDistribution() = DiracDeltaDistribution(6.0, 1.0)
DiracDeltaDistribution(m::T) where {T<:Real} = DiracDeltaDistribution(m, 1.0)

# for consistency with UnivariateDistribution
"""
	support(dd::DiracDeltaDistribution)

`RealInterval` defining the support for the distribution.
"""
function support(dd::DiracDeltaDistribution)
	return RealInterval(-Inf, Inf)
end

"""
	minimum(dd::DiracDeltaDistribution)

Minimum magnitude supported by the distribution.
"""
function minimum(dd::DiracDeltaDistribution)
	return -Inf
end

"""
	maximum(dd::DiracDeltaDistribution)

Maximum magnitude supported by the distribution.
"""
function maximum(dd::DiracDeltaDistribution)
	return Inf
end

"""
	pdf(dd::DiracDeltaDistribution{T}, m::T)  where T<:Real

Probability density function for the Dirac Delta Distribution.
"""
function pdf(dd::DiracDeltaDistribution{T}, m::T)  where T<:Real
	if m == dd.mdelta
		fM = Inf
	else
		fM = 0.0
	end
	return fM
end

"""
	cdf(dd::DiracDeltaDistribution{T}, m::T) where T<:Real

Cumulative distribution function for the Dirac Delta Distribution.
"""
function cdf(dd::DiracDeltaDistribution{T}, m::T) where T<:Real
	if m < dd.mdelta
		FM = 0.0
	elseif m >= dd.mdelta
		FM = 1.0
	end
	return FM
end

"""
	ccdf(dd::DiracDeltaDistribution{T}, m::T) where T<:Real

Complimentary cumulative distribution function for the Dirac Delta Distribution.
"""
function ccdf(dd::DiracDeltaDistribution{T}, m::T) where T<:Real
	return 1.0 - cdf(dd, m)
end

"""
	invcdf(dd::DiracDeltaDistribution{T}, p::T) where T<:Real

Inverse cdf function. Returns the only valid quantity, `mdelta`
"""
function invcdf(dd::DiracDeltaDistribution{T}, p::T) where T<:Real
	return dd.mdelta
end

"""
	quantile( dd::DiracDeltaDistribution{T}, p::T ) where T<:Real

Quantile of the Dirac Delta Distribution. Returns `mdelta` as only valid output.
"""
function quantile(dd::DiracDeltaDistribution{T}, p::T) where T<:Real
	if p < zero(T) || p > one(T)
		return T(NaN)
	end
	return dd.mdelta
end
