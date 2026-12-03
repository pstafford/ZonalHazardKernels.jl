__precompile__()

"""
	WellsCoppersmith1994Module

Module representing the Wells & Coppersmith (1994) source-scaling relation.
"""
module WellsCoppersmith1994Module

using ..SourceScalingRelations

import ..SourceScalingRelations.rupture_dimension_distribution
import ..SourceScalingRelations.rupture_width_for_magnitude
import ..SourceScalingRelations.rupture_length_for_magnitude
import ..SourceScalingRelations.rupture_area_for_magnitude
import ..SourceScalingRelations.magnitude_for_rupture_width
import ..SourceScalingRelations.magnitude_for_rupture_length
import ..SourceScalingRelations.magnitude_for_rupture_area

export WellsCoppersmith1994,
		rupture_dimension_distribution,
		rupture_width_for_magnitude,
		rupture_length_for_magnitude,
		rupture_area_for_magnitude,
		magnitude_for_rupture_width,
		magnitude_for_rupture_length,
		magnitude_for_rupture_area


struct WellsCoppersmith1994 <: SourceScalingRelation end


# ──────────────────────────────────────────────────────────────────────────────
# Coefficient tables (log10-space). Rows ordered: SS, NM, RV, All.
# ──────────────────────────────────────────────────────────────────────────────
const _WC94_RW = (
	(a=-0.76, b=0.27, σ=0.14),  # :StrikeSlip
	(a=-1.14, b=0.35, σ=0.12),  # :Normal
	(a=-1.61, b=0.41, σ=0.15),  # :Reverse
	(a=-1.01, b=0.32, σ=0.15),  # :All
)
const _WC94_RL = (
	(a=-2.57, b=0.62, σ=0.15),
	(a=-1.88, b=0.50, σ=0.17),
	(a=-2.42, b=0.58, σ=0.16),
	(a=-2.44, b=0.59, σ=0.16),
)
const _WC94_RA = (
	(a=-3.42, b=0.90, σ=0.22),
	(a=-2.87, b=0.82, σ=0.22),
	(a=-3.99, b=0.98, σ=0.26),
	(a=-3.49, b=0.91, σ=0.24),
)
const _WC94_SRL = (
	(a=-3.55, b=0.74, σ=0.23),
	(a=-2.01, b=0.50, σ=0.21),
	(a=-2.86, b=0.64, σ=0.20),
	(a=-3.22, b=0.69, σ=0.22),
)
# Inverse relations (magnitude from a dimension); coefficients in linear M.
const _WC94_M_FROM_RW = (
	(a=3.80, b=2.59, σ=0.45),
	(a=4.04, b=2.11, σ=0.31),
	(a=4.37, b=1.95, σ=0.32),
	(a=4.06, b=2.25, σ=0.41),
)
const _WC94_M_FROM_RL = (
	(a=4.33, b=1.49, σ=0.24),
	(a=4.34, b=1.54, σ=0.31),
	(a=4.49, b=1.54, σ=0.31),
	(a=4.38, b=1.49, σ=0.26),
)
const _WC94_M_FROM_RA = (
	(a=3.98, b=1.02, σ=0.23),
	(a=3.93, b=1.02, σ=0.25),
	(a=4.33, b=0.90, σ=0.25),
	(a=4.07, b=0.98, σ=0.24),
)
const _WC94_M_FROM_SRL = (
	(a=5.16, b=1.12, σ=0.28),
	(a=4.86, b=1.32, σ=0.34),
	(a=5.00, b=1.22, σ=0.28),
	(a=5.08, b=1.16, σ=0.28),
)


@inline function _sof_index(sof::Symbol)
	sof == :StrikeSlip && return 1
	sof == :Normal     && return 2
	sof == :Reverse    && return 3
	return 4  # :All / unrecognised
end


"""
	rupture_dimension_distribution(::WellsCoppersmith1994, m, sof; kwargs...)

Joint log10-space distribution of rupture length, width, and area for WC94.
Width, length, and area are each modelled with their own published σ value;
WC94 does not enforce A = L·W in the mean (the three regressions are
independent).
"""
function rupture_dimension_distribution(::WellsCoppersmith1994, m::Real, sof::Symbol=:StrikeSlip;
		δ=90.0, zseis=Inf)
	i = _sof_index(sof)
	cw = _WC94_RW[i]
	cl = _WC94_RL[i]
	ca = _WC94_RA[i]
	return (
		μ_logL = cl.a + cl.b * m,  σ_logL = cl.σ,
		μ_logW = cw.a + cw.b * m,  σ_logW = cw.σ,
		μ_logA = ca.a + ca.b * m,  σ_logA = ca.σ,
	)
end


# Forward (dimension from magnitude) — thin wrappers over the primitive.
function rupture_width_for_magnitude(ssr::WellsCoppersmith1994, m::Real, ε::Real=0.0, sof::Symbol=:StrikeSlip)
	d = rupture_dimension_distribution(ssr, m, sof)
	return exp10(d.μ_logW + ε * d.σ_logW)
end

function rupture_length_for_magnitude(ssr::WellsCoppersmith1994, m::Real, ε::Real=0.0, sof::Symbol=:StrikeSlip)
	d = rupture_dimension_distribution(ssr, m, sof)
	return exp10(d.μ_logL + ε * d.σ_logL)
end

function rupture_area_for_magnitude(ssr::WellsCoppersmith1994, m::Real, ε::Real=0.0, sof::Symbol=:StrikeSlip)
	d = rupture_dimension_distribution(ssr, m, sof)
	return exp10(d.μ_logA + ε * d.σ_logA)
end


"""
	surface_rupture_length_for_magnitude(::WellsCoppersmith1994, m, ε, sof)

Surface rupture length (km). Separate WC94 regression — not exposed via the
canonical [`rupture_dimension_distribution`](@ref) since it predicts surface,
not subsurface, length.
"""
function surface_rupture_length_for_magnitude(::WellsCoppersmith1994, m::Real, ε::Real=0.0, sof::Symbol=:StrikeSlip)
	c = _WC94_SRL[_sof_index(sof)]
	return exp10(c.a + c.b * m + ε * c.σ)
end


# Inverse (magnitude from dimension).
function magnitude_for_rupture_width(::WellsCoppersmith1994, w::Real, ε::Real=0.0, sof::Symbol=:StrikeSlip)
	c = _WC94_M_FROM_RW[_sof_index(sof)]
	return c.a + c.b * log10(w) + ε * c.σ
end

function magnitude_for_rupture_length(::WellsCoppersmith1994, l::Real, ε::Real=0.0, sof::Symbol=:StrikeSlip)
	c = _WC94_M_FROM_RL[_sof_index(sof)]
	return c.a + c.b * log10(l) + ε * c.σ
end

function magnitude_for_rupture_area(::WellsCoppersmith1994, a::Real, ε::Real=0.0, sof::Symbol=:StrikeSlip)
	c = _WC94_M_FROM_RA[_sof_index(sof)]
	return c.a + c.b * log10(a) + ε * c.σ
end

function magnitude_for_surface_rupture_length(::WellsCoppersmith1994, sl::Real, ε::Real=0.0, sof::Symbol=:StrikeSlip)
	c = _WC94_M_FROM_SRL[_sof_index(sof)]
	return c.a + c.b * log10(sl) + ε * c.σ
end


end
