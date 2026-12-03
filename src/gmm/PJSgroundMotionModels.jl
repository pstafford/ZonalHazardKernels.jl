
module GroundMotionModels

using Distributions

using ..GroundMotionModels
using ..GroundMotions
using ..SiteProperties
using ..SeismicSourceModels


export GroundMotionModel,
        compute_motions,
        compute_motions!,
        gmm_inputs,
        merge_inputs,
        build_scenarios,
        RuptureScenarios,
        mechanism_rake_limits,
        mechanism_rake_limits_unwrapped,
        mechanism_for_rake,
        equivalent_mechanism_distribution,
        ZeroSigmaGMM,
        FixedSigmaGMM,
        DouglasEtAl2024,
        douglas2024_branches,
        douglas2024_branch_table,
        douglas2024_lnmedian,
        alatik2015_global_sigma

# abstract type for designating a generic GroundMotion Model
abstract type GroundMotionModel end

# define functions that need to be overridden by individual ground motion models
function compute_motions end
function mechanism_rake_limits end

# Wrapper that zeroes out sigma
struct ZeroSigmaGMM{G<:GroundMotionModel} <: GroundMotionModel
    gmm::G
end

mechanism_rake_limits(z::ZeroSigmaGMM) = mechanism_rake_limits(z.gmm)

function compute_motions(z::ZeroSigmaGMM, T, rup::Rupture, site::Site)
    gm = compute_motions(z.gmm, T, rup, site)
    return GroundMotion(gm.IM, gm.lnIM, zero(gm.τ), zero(gm.ϕ), zero(gm.σ))
end

function compute_motions(z::ZeroSigmaGMM, Ti::Vector, rup::Rupture, site::Site)
    gms = compute_motions(z.gmm, Ti, rup, site)
    return [GroundMotion(gm.IM, gm.lnIM, zero(gm.τ), zero(gm.ϕ), zero(gm.σ)) for gm in gms]
end

# Wrapper that replaces the aleatory standard deviation with a fixed total σ
# (the median is unchanged). Used e.g. for the PEER 2018/03 Test 2.5 fixed-σ and
# mixture-model cases; a two-component lognormal mixture sharing one median is
# the weighted sum of two FixedSigmaGMM hazard curves.
struct FixedSigmaGMM{G<:GroundMotionModel,T<:Real} <: GroundMotionModel
    gmm::G
    sigma::T
end

mechanism_rake_limits(f::FixedSigmaGMM) = mechanism_rake_limits(f.gmm)

function compute_motions(f::FixedSigmaGMM, T, rup::Rupture, site::Site)
    gm = compute_motions(f.gmm, T, rup, site)
    s = oftype(gm.σ, f.sigma)
    return GroundMotion(gm.IM, gm.lnIM, zero(s), s, s)
end

function compute_motions(f::FixedSigmaGMM, Ti::Vector, rup::Rupture, site::Site)
    gms = compute_motions(f.gmm, Ti, rup, site)
    return [(s = oftype(gm.σ, f.sigma); GroundMotion(gm.IM, gm.lnIM, zero(s), s, s)) for gm in gms]
end

"""
    mechanism_rake_limits_unwrapped(gmm::GroundMotionModel)

Rake limits defining mechanisms using angular ranges from [0,360] and [-360,0].
However, extend these to span a full 360.0 degrees either side to wrap full rotation forward and back.
"""
function mechanism_rake_limits_unwrapped(gmm::GroundMotionModel)
    nmlo, nmhi, rvlo, rvhi = mechanism_rake_limits(gmm)
    pos0 = [ rvlo, rvhi, 180.0-nmhi, 180.0-nmlo ]
    pos = [ pos0 .- 360.0; pos0; pos0 .+ 360.0 ]
    neg0 = [ nmhi, nmlo, -180.0-rvlo, -180.0-rvhi ]
    neg = [ neg0 .+ 360.0; neg0; neg0 .- 360.0 ]
    return pos, neg
end


"""
    mechanism_for_rake(gmm::GroundMotionModel, λ::T) where T<:Real

Symbol (`:StrikeSlip`, `:Reverse`, `:Normal`) defining the mechanism for a given rake angle.
"""
function mechanism_for_rake(gmm::GroundMotionModel, λ::T) where T<:Real
    nmlo, nmhi, rvlo, rvhi = mechanism_rake_limits(gmm)
    if λ > rvlo && λ < rvhi
        return :Reverse
    elseif λ > nmlo && λ < nmhi
        return :Normal
    else
        return :StrikeSlip
    end
end


"""
    equivalent_mechanism_distribution(rakeDistribution::Distribution{Univariate,Continuous}, gmm::T) where {T<:GroundMotionModel}

Probabilities of being in each mechanism class for a rake distribution and ground-motion model.
Output as (Fss, p_ss), (Fnm, p_nm), (Frv, p_rv)
"""
function equivalent_mechanism_distribution(rakeDistribution::Distribution{Univariate,Continuous}, gmm::T) where {T<:GroundMotionModel}
# integrate the rake distribution over the discrete mechanism classes

    # get some metrics to help with integration (wrapping around for unbounded distributions)
    μλ0 = mean(rakeDistribution)

    # integrate over the full angular range (note this factor will be less than one for unbounded distributions)
    # use this factor to rescale the probabilities
    factor = cdf(rakeDistribution, μλ0+180.0) - cdf(rakeDistribution, μλ0-180.0)

    # get the mechanism corresponding to the mean rake angle
    mean_mech = mechanism_for_rake(gmm, μλ0)

    # get unwrapped mechanism limits
    nmlo, nmhi, rvlo, rvhi = mechanism_rake_limits(gmm)
    λcpi, λcni = mechanism_rake_limits_unwrapped(gmm)

    # initialise the probabilities
    p_ss = 0.0
    p_nm = 0.0
    p_rv = 0.0

    # first use positive angles
    μλ = μλ0
    μλop = μλ + 180.0
    λcp = sort([ λcpi; μλ; μλop ])
    λid = findall((λcp .>= μλ) .== (λcp .<= μλop))
    λcp = λcp[λid]
    δλcp = diff(λcp)
    num_mechs = length(λcp) - 1
    if mean_mech == :StrikeSlip
        if μλ0 >= nmhi && μλ0 <= rvlo
            mech_order = [ :StrikeSlip, :Reverse, :StrikeSlip, :Normal ]
        else
            mech_order = [ :StrikeSlip, :Normal, :StrikeSlip, :Reverse ]
        end
    else
        if μλ0 >= 0.0
            mech_order = [ :Reverse, :StrikeSlip, :Normal, :StrikeSlip ]
        else
            mech_order = [ :Normal, :StrikeSlip, :Reverse, :StrikeSlip ]
        end
    end
    # now add the probability contributions
    λi = μλ0
    for i in 1:num_mechs
        mech = mech_order[i]
        λf = λi + δλcp[i]
        p_cont = cdf(rakeDistribution, λf) - cdf(rakeDistribution, λi)
        if mech == :StrikeSlip
            p_ss += p_cont
        elseif mech == :Reverse
            p_rv += p_cont
        else
            p_nm += p_cont
        end
        λi = λf
    end

    # now use negative angles
    μλ = μλ0
    μλom = μλ - 180.0
    λcp = sort([ λcni; μλ; μλom ], rev=true)
    λid = findall((λcp .>= μλom) .== (λcp .<= μλ))
    λcp = λcp[λid]
    δλcp = diff(λcp)
    num_mechs = length(λcp) - 1
    if mean_mech == :StrikeSlip
        if μλ0 >= nmhi && μλ0 <= rvlo
            mech_order = [ :StrikeSlip, :Normal, :StrikeSlip, :Reverse ]
        else
            mech_order = [ :StrikeSlip, :Reverse, :StrikeSlip, :Normal ]
        end
    else
        if μλ0 >= 0.0
            mech_order = [ :Reverse, :StrikeSlip, :Normal, :StrikeSlip ]
        else
            mech_order = [ :Normal, :StrikeSlip, :Reverse, :StrikeSlip ]
        end
    end
    # now add the probability contributions
    λi = μλ0
    for i in 1:num_mechs
        mech = mech_order[i]
        λf = λi + δλcp[i]
        p_cont = cdf(rakeDistribution, λi) - cdf(rakeDistribution, λf)
        if mech == :StrikeSlip
            p_ss += p_cont
        elseif mech == :Reverse
            p_rv += p_cont
        else
            p_nm += p_cont
        end
        λi = λf
    end

    # normalise the individual probability values
    p_ss /= factor
    p_nm /= factor
    p_rv /= factor

    # define mechanism flags from these probabilities
    Fss = ( p_ss > 0.0 ) ? 1 : 0
    Fnm = ( p_nm > 0.0 ) ? 1 : 0
    Frv = ( p_rv > 0.0 ) ? 1 : 0

    return (Fss, p_ss), (Fnm, p_nm), (Frv, p_rv)
end

# GMM predictor inputs + rupture-scenario batches (shared machinery)
include("PJSgmmScenarios.jl")

# UK
include("PJSdouglasEtAl2024.jl")

end
