
using Distributions: RealInterval

"""
	YoungsCoppersmith1985{T<:Real} <: MagnitudeFrequencyDistribution

Youngs & Coppersmith (1985) characteristic earthquake magnitude–frequency
distribution. The PDF combines a truncated-exponential (Gutenberg-Richter)
tail at low magnitudes with a uniform "characteristic" boxcar near `mchar`.

Fields:
- `mmin` — minimum magnitude
- `mchar` — characteristic-earthquake mean magnitude
- `mmax` — maximum magnitude (top of the boxcar; usually `mchar + 0.5` but
  can be less if the upper tail is truncated, as in PEER 2010/106 Case 7
  which uses `mmax = mchar + 0.25`)
- `b` — Gutenberg-Richter b-value of the exponential tail
- `λmin` — total event rate above `mmin` (events/year)
- `ΔMc` — width of the (un-truncated) characteristic boxcar; default 1.0
  per Youngs & Coppersmith (1985)
- `δ_boost` — magnitude offset defining the characteristic boost: the
  boxcar's `dN/dM` density equals the exponential extrapolation at
  `M = mchar - δ_boost`. Default 1.5 per the YC1985 paper.

The exponential tail runs from `mmin` to `mchar - ΔMc/2`; the boxcar runs
from `mchar - ΔMc/2` to `min(mmax, mchar + ΔMc/2)`. With the defaults this
gives a no-gap distribution in which the boxcar's `dN/dM` is roughly
`exp(δ_boost * β)` times higher than the GR extrapolation at the boundary
— the canonical "characteristic earthquake" boost.

# Examples
```julia
# PEER 2010/106 Case 7
yc = YoungsCoppersmith1985(5.0, 6.2, 6.45, 0.9)
```
"""
struct YoungsCoppersmith1985{T<:Real} <: MagnitudeFrequencyDistribution
	mmin::T
	mchar::T
	mmax::T
	b::T
	λmin::T
	ΔMc::T
	δ_boost::T
end

YoungsCoppersmith1985(mmin, mchar, mmax, b, λmin, ΔMc, δ_boost) =
	YoungsCoppersmith1985(promote(mmin, mchar, mmax, b, λmin, ΔMc, δ_boost)...)
YoungsCoppersmith1985(mmin, mchar, mmax, b, λmin) =
	YoungsCoppersmith1985(mmin, mchar, mmax, b, λmin, 1.0, 1.5)
YoungsCoppersmith1985(mmin, mchar, mmax, b) =
	YoungsCoppersmith1985(mmin, mchar, mmax, b, 1.0, 1.0, 1.5)


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

@inline _yc_β(yc::YoungsCoppersmith1985) = yc.b * log(10.0)
@inline _yc_M1(yc::YoungsCoppersmith1985) = yc.mchar - yc.ΔMc / 2

"""
	_yc_norm(yc::YoungsCoppersmith1985)

Return the un-normalised total mass `Z = ∫ f̃(M) dM` and the constant boxcar
density `f̃_char = exp(-β (mchar - δ_boost - mmin))`.
"""
function _yc_norm(yc::YoungsCoppersmith1985{T}) where T<:Real
	β = _yc_β(yc)
	M1 = _yc_M1(yc)
	f̃_char = exp(-β * (yc.mchar - yc.δ_boost - yc.mmin))
	mass_exp = (1 - exp(-β * (M1 - yc.mmin))) / β
	mass_char = (yc.mmax - M1) * f̃_char
	return mass_exp + mass_char, f̃_char
end


# ──────────────────────────────────────────────────────────────────────────────
# MagnitudeFrequencyDistribution interface
# ──────────────────────────────────────────────────────────────────────────────

support(yc::YoungsCoppersmith1985) = RealInterval(yc.mmin, yc.mmax)
minimum(yc::YoungsCoppersmith1985) = yc.mmin
maximum(yc::YoungsCoppersmith1985) = yc.mmax


"""
	pdf(yc::YoungsCoppersmith1985, m::Float64)

PDF of the YC1985 distribution.
"""
function pdf(yc::YoungsCoppersmith1985, m::Float64)
	if m < yc.mmin || m > yc.mmax
		return 0.0
	end
	β = _yc_β(yc)
	M1 = _yc_M1(yc)
	Z, f̃_char = _yc_norm(yc)
	if m < M1
		return exp(-β * (m - yc.mmin)) / Z
	else
		return f̃_char / Z
	end
end


"""
	cdf(yc::YoungsCoppersmith1985, m::Float64)

CDF of the YC1985 distribution.
"""
function cdf(yc::YoungsCoppersmith1985, m::Float64)
	if m <= yc.mmin
		return 0.0
	elseif m >= yc.mmax
		return 1.0
	end
	β = _yc_β(yc)
	M1 = _yc_M1(yc)
	Z, f̃_char = _yc_norm(yc)
	if m <= M1
		return (1 - exp(-β * (m - yc.mmin))) / (β * Z)
	else
		F_at_M1 = (1 - exp(-β * (M1 - yc.mmin))) / (β * Z)
		return F_at_M1 + (m - M1) * f̃_char / Z
	end
end

"""
	ccdf(yc::YoungsCoppersmith1985, m::Float64)

Complementary CDF: `P(M > m)`.
"""
ccdf(yc::YoungsCoppersmith1985, m::Float64) = 1.0 - cdf(yc, m)


"""
	quantile(yc::YoungsCoppersmith1985, p::Float64)

Inverse CDF.
"""
function quantile(yc::YoungsCoppersmith1985, p::Float64)
	if p < 0.0 || p > 1.0
		return NaN
	elseif p == 0.0
		return yc.mmin
	elseif p == 1.0
		return yc.mmax
	end
	β = _yc_β(yc)
	M1 = _yc_M1(yc)
	Z, f̃_char = _yc_norm(yc)
	F_at_M1 = (1 - exp(-β * (M1 - yc.mmin))) / (β * Z)
	if p <= F_at_M1
		return yc.mmin - log(1 - p * β * Z) / β
	else
		return M1 + (p - F_at_M1) * Z / f̃_char
	end
end
