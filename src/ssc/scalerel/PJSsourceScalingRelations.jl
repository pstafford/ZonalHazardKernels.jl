

module SourceScalingRelations

export SourceScalingRelation,
        rupture_dimension_distribution,
        rupture_dimensions,
        rupture_width_for_magnitude,
        rupture_length_for_magnitude,
        rupture_area_for_magnitude,
        magnitude_for_rupture_width,
        magnitude_for_rupture_length,
        magnitude_for_rupture_area,
        WellsCoppersmith1994


# Abstract source scaling relation type
abstract type SourceScalingRelation end


"""
    rupture_dimension_distribution(ssr::SourceScalingRelation, m, sof::Symbol; δ=90.0, zseis=Inf)

Return the log10-space mean and standard deviation of rupture length, width, and area
predicted by the scaling relation `ssr` at magnitude `m` and style of faulting `sof`.

The returned NamedTuple has fields
`(μ_logL, σ_logL, μ_logW, σ_logW, μ_logA, σ_logA)`,
all in log10 units. Dimensions are recovered as `exp10(μ + ε * σ)`.

Optional keyword arguments `δ` (dip in degrees) and `zseis` (seismogenic thickness, km)
are required by some scaling relations (e.g. [`Stafford2026`](@ref)) but ignored by
purely magnitude-driven relations such as [`WellsCoppersmith1994`](@ref) and
[`PEERScaling`](@ref).
"""
function rupture_dimension_distribution end


"""
    rupture_dimensions(ssr::SourceScalingRelation, m, ε, sof::Symbol; δ=90.0, zseis=Inf)

Return rupture length, width, and area at standard-normal variate `ε` of the
log-dimension distribution. A single shared `ε` is applied to all three
dimensions (coupled-ε convention used by PEER 2010/106 Case 3).
"""
function rupture_dimensions(ssr::SourceScalingRelation, m, ε, sof::Symbol=:StrikeSlip;
        δ=90.0, zseis=Inf)
    d = rupture_dimension_distribution(ssr, m, sof; δ=δ, zseis=zseis)
    L = exp10(d.μ_logL + ε * d.σ_logL)
    W = exp10(d.μ_logW + ε * d.σ_logW)
    A = exp10(d.μ_logA + ε * d.σ_logA)
    return (L=L, W=W, A=A)
end


# define functions that need to be overloaded by individual models
function rupture_width_for_magnitude end
function rupture_length_for_magnitude end
function rupture_area_for_magnitude end
function magnitude_for_rupture_width end
function magnitude_for_rupture_length end
function magnitude_for_rupture_area end


# load in the specific models
include("PJSwellsCoppersmith1994.jl")
using .WellsCoppersmith1994Module




end
