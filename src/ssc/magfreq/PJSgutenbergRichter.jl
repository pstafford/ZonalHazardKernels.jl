
using Distributions: RealInterval

"""
	GutenbergRichter{T<:Real} <: MagnitudeFrequencyDistribution

Representation of the Gutenberg Richter distribution.
"""
struct GutenbergRichter{T<:Real} <: MagnitudeFrequencyDistribution
	mmin::T
	mmax::T
	b::T
	λmin::T
end

GutenbergRichter(mmin, mmax, b) = GutenbergRichter(mmin, mmax, b, 1.0)
GutenbergRichter(mmin, mmax) = GutenbergRichter(mmin, mmax, 1.0, 1.0)

# for consistency with UnivariateDistribution
"""
	support(dd::DiracDeltaDistribution)

`RealInterval` defining the support for the distribution.
"""
function support(gr::GutenbergRichter)
	return RealInterval(gr.mmin, gr.mmax)
end

"""
	minimum(dd::DiracDeltaDistribution)

Minimum magnitude supported by the distribution.
"""
function minimum(gr::GutenbergRichter)
	return gr.mmin
end

"""
	maximum(dd::DiracDeltaDistribution)

Maximum magnitude supported by the distribution.
"""
function maximum(gr::GutenbergRichter)
	return gr.mmax
end

"""
	pdf(gr::GutenbergRichter, m::Float64)

Probability density function for the Gutenberg Richter Distribution.
"""
function pdf(gr::GutenbergRichter, m::Float64)
	β = gr.b * log(10.0)
	mmin = gr.mmin
	mmax = gr.mmax
	if m < mmin || m > mmax
		fM = 0.0
	else
		fM = β * exp( -β*( m - mmin ) ) / ( 1.0 - exp( -β*( mmax - mmin ) ) )
	end
	return fM
end

"""
	cdf(gr::GutenbergRichter, m::Float64)

Cumulative distribution function for the Gutenberg Richter Distribution.
"""
function cdf(gr::GutenbergRichter, m::Float64)
	beta = gr.b * log(10.0)
	mmin = gr.mmin
	mmax = gr.mmax
	if m < mmin
		FM = 0.0
	elseif m > mmax
		FM = 1.0
	else
		FM = ( 1.0 - exp( -beta*( m - mmin ) ) ) / ( 1.0 - exp( -beta*( mmax - mmin ) ) )
	end
	return FM
end

"""
	ccdf(gr::GutenbergRichter, m::Float64)

Complimentary cumulative distribution function for the Gutenberg Richter Distribution.
"""
function ccdf(gr::GutenbergRichter, m::Float64)
	return 1.0 - cdf(gr, m)
end

"""
	invcdf(gr::GutenbergRichter, p::Float64)

Inverse cdf function for the Gutenberg Richter distribution.
"""
function invcdf(gr::GutenbergRichter, p::Float64)
	beta = gr.b * log(10.0)
	mmin = gr.mmin
	mmax = gr.mmax
	if p < 0.0
		println("Error in invcdf: p < 0; probabilities must be in the range [0,1]")
		m = NaN
	elseif p == 0.0
		m = mmin
	elseif p > 1.0
		println("Error in invcdf: p > 1; probabilities must be in the range [0,1]")
		m = NaN
	elseif p == 1.0
		m = mmax
	else
		m = mmin + (-1/beta) * log( 1.0 -  p * ( 1.0 - exp( -beta*( mmax - mmin ) ) ) )
	end
	return m
end

"""
	quantile(gr::GutenbergRichter, p::Float64)

Quantile of the Gutenberg Richter distribution.
"""
function quantile(gr::GutenbergRichter, p::Float64)
	return invcdf(gr, p)
end
