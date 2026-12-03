# implementation of a magnitude frequency distribution for a uniform distribtuion

using Distributions: RealInterval, Uniform

"""
	UniformDistribution{T<:Real} <: MagnitudeFrequencyDistribution

Representation of a uniform distribution, cast as a `MagnitudeFrequencyDistribution`.
"""
struct UniformDistribution{T<:Real} <: MagnitudeFrequencyDistribution
	mmin::T
	mmax::T
end


"""
	support(ud::UniformDistribution)

`RealInterval` defining the support for the distribution.
"""
function support(ud::UniformDistribution)
	return RealInterval(ud.mmin, ud.mmax)
end

"""
	minimum(ud::UniformDistribution)

Minimum magnitude supported by the distribution.
"""
function minimum(ud::UniformDistribution)
	return ud.mmin
end

"""
	maximum(ud::UniformDistribution)

Maximum magnitude supported by the distribution.
"""
function maximum(ud::UniformDistribution)
	return ud.mmax
end

"""
	range(ud::UniformDistribution{T}) where T<:Real

Range between the max and min magnitudes.
"""
function range(ud::UniformDistribution{T}) where T<:Real
	return ud.mmax - ud.mmin
end


"""
	pdf(ud::UniformDistribution{T}, m::T) where T<:Real

Probability density function for the Uniform Distribution.
"""
function pdf(ud::UniformDistribution{T}, m::T) where T<:Real
	if m < ud.mmin
		fM = 0.0
	elseif m > ud.mmax
		fM = 0.0
	else
		fM = 1.0/range(ud)
	end
	return fM
end

"""
	cdf(ud::UniformDistribution{T}, m::T) where T<:Real

Cumulative distribution function for the Uniform Distribution.
"""
function cdf(ud::UniformDistribution{T}, m::T) where T<:Real
	if m < ud.mmin
		FM = 0.0
	elseif m > ud.mmax
		FM = 1.0
	else
		FM = (m - ud.mmin) / range(ud)
	end
	return FM
end

"""
	ccdf(ud::UniformDistribution{T}, m::T) where T<:Real

Complimentary cumulative distribution function for the Uniform Distribution.
"""
function ccdf(ud::UniformDistribution{T}, m::T) where T<:Real
	return 1.0 - cdf(ud, m)
end

"""
	invcdf(ud::UniformDistribution{T}, p::T) where T<:Real

Inverse cdf function for the Uniform distribution.
"""
function invcdf(ud::UniformDistribution{T}, p::T) where T<:Real
	if p <= 0.0
		m = ud.mmin
	elseif p >= 1.0
		m = ud.mmax
	else
		m = ud.mmin + p*range(ud)
	end
	return m
end

"""
	quantile(ud::UniformDistribution{T}, p::T) where T<:Real

Quantile of the uniform distribution.
"""
function quantile(ud::UniformDistribution{T}, p::T) where T<:Real
	return invcdf(ud, p)
end
