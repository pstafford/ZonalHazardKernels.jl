__precompile__()

module GroundMotions

using Distributions
using SpecialFunctions: erfc
# import these methods from Distributions in order to override the methods
import Distributions.pdf, Distributions.cdf, Distributions.ccdf

export GroundMotion,
    EpsilonTruncation,
    NoTruncation,
    get_spectrum,
    pdf,
    cdf,
    ccdf,
    accumulate_hazard!



"""
    GroundMotion{T<:Real}

Struct representing the output of a ground-motion model.

The type contains five fields:
- `IM` is the value of the intensity measure
- `lnIM` is the logarithmic intensity measure value
- `τ` is the between-event standard deviation
- `ϕ` is the within-event standard deviation
- `σ` is the total standard deviation

# Examples
```julia-repl
    gm = GroundMotion(0.1, log(0.1), 0.3, 0.4, 0.5)
```
"""
struct GroundMotion{T<:Real}
    IM::T
    lnIM::T
    τ::T
    ϕ::T
    σ::T
end

GroundMotion() = GroundMotion(NaN, NaN, NaN, NaN, NaN)


# ──────────────────────────────────────────────────────────────────────────────
# Truncation of the standard-normal aleatory distribution
#
# In ε-space the truncation bounds and the resulting renormalisation are
# independent of the GMM's mean/sigma, so a single EpsilonTruncation can be
# shared across all ruptures, sites, and logic-tree branches in a hazard run.
# ──────────────────────────────────────────────────────────────────────────────

# 1 / sqrt(2) — used by the std-normal cdf formula below
const _INV_SQRT2 = 0.7071067811865475

@inline _stdnorm_cdf(ε::Real) = 0.5 * erfc(-ε * _INV_SQRT2)

"""
    EpsilonTruncation{T}

Standard-normal truncation bounds applied to a GMM's aleatory distribution.

Both bounds are expressed in ε-space (standard-normal variates). The struct
caches the renormalisation constants so the hot path requires only one `erfc`
call per `ccdf` evaluation.

`NoTruncation` (`EpsilonTruncation(-Inf, Inf)`) is the no-op default.

# Examples
```julia-repl
    trunc = EpsilonTruncation(-3.0, 3.0)   # symmetric ±3σ
    trunc = EpsilonTruncation(-Inf, 3.0)   # one-sided upper truncation
```
"""
struct EpsilonTruncation{T<:Real}
    eps_lo::T
    eps_hi::T
    Φ_lo::T
    Φ_hi::T
    ΔΦ_inv::T
end

function EpsilonTruncation(eps_lo::T, eps_hi::T) where T<:Real
    eps_lo < eps_hi || throw(ArgumentError("eps_lo must be < eps_hi"))
    Φ_lo = _stdnorm_cdf(eps_lo)
    Φ_hi = _stdnorm_cdf(eps_hi)
    ΔΦ_inv = inv(Φ_hi - Φ_lo)
    return EpsilonTruncation{T}(eps_lo, eps_hi, Φ_lo, Φ_hi, ΔΦ_inv)
end

# Promote mixed-type inputs (e.g. -Inf with finite Float64)
EpsilonTruncation(eps_lo::Real, eps_hi::Real) =
    EpsilonTruncation(promote(eps_lo, eps_hi)...)

"""Default `EpsilonTruncation` — no truncation; reduces ccdf to the standard normal."""
const NoTruncation = EpsilonTruncation(-Inf, Inf)

"""
    get_spectrum(v::Vector{GroundMotion})

Extract a spectrum from a vector of ground motion instances corresponding to spectral ordinates.
Returns a vector of length equal to the input vector
"""
function get_spectrum(v::Vector{GroundMotion})
    vt = typeof(v[1].IM)
    Sai = Vector{vt}()
    for vi in v
        push!(Sai, vi.IM)
    end
    return Sai
end


"""
    distribution(gm::GroundMotion)

Build a normal distribution from the ground-motion instance
"""
function distribution(gm::GroundMotion)
    return Normal(gm.lnIM, gm.σ)
end


"""
    pdf(gm::GroundMotion{T}, lnim::T) where T<:Real

Compute the pdf for the logarithmic IM value
"""
function pdf(gm::GroundMotion{T}, lnim::T) where T<:Real
    d = distribution(gm)
    return pdf(d, lnim)
end


"""
    cdf(gm::GroundMotion{T}, lnim::T) where T<:Real

Compute the cdf for the logarithmic IM value
"""
function cdf(gm::GroundMotion{T}, lnim::T) where T<:Real
    d = distribution(gm)
    return cdf(d, lnim)
end


"""
    ccdf_eps(ε, trunc::EpsilonTruncation)

Renormalised complementary cdf of the standard normal at variate `ε`, applying
the truncation bounds carried by `trunc`. Returns 1 if `ε` is at or below the
lower bound, 0 if at or above the upper bound. Hot-path: one `erfc`, one
subtraction, one multiply.
"""
@inline function ccdf_eps(ε::Real, trunc::EpsilonTruncation)
    ε <= trunc.eps_lo && return oneunit(trunc.ΔΦ_inv)
    ε >= trunc.eps_hi && return zero(trunc.ΔΦ_inv)
    Φε = _stdnorm_cdf(ε)
    return (trunc.Φ_hi - Φε) * trunc.ΔΦ_inv
end


"""
    ccdf(gm::GroundMotion, lnim, trunc=NoTruncation)

Compute the ccdf for the logarithmic IM value. The standard-normal variate
`ε = (lnim - gm.lnIM) / gm.σ` is computed and forwarded to
[`ccdf_eps`](@ref) so the same `Normal(0,1)` (truncated or otherwise) is
shared across the whole hazard run rather than reconstructed per call.
"""
@inline function ccdf(gm::GroundMotion, lnim::Real, trunc::EpsilonTruncation=NoTruncation)
    ε = (lnim - gm.lnIM) / gm.σ
    return ccdf_eps(ε, trunc)
end


"""
    ccdf(gm::GroundMotion, lnim::AbstractVector, trunc=NoTruncation)

Compute the ccdf for a vector of logarithmic IM values.
"""
function ccdf(gm::GroundMotion, lnim::AbstractVector{<:Real}, trunc::EpsilonTruncation=NoTruncation)
    poe = similar(lnim, Float64)
    inv_σ = inv(gm.σ)
    @inbounds for i in eachindex(lnim)
        ε = (lnim[i] - gm.lnIM) * inv_σ
        poe[i] = ccdf_eps(ε, trunc)
    end
    return poe
end


"""
    accumulate_hazard!(λ, log_im, gm::GroundMotion, weight, trunc=NoTruncation)
    accumulate_hazard!(λ, log_im, lnIM, σ, weights, trunc=NoTruncation)

Accumulate exceedance-rate contributions into the preallocated hazard curve `λ`
(annual rates, one per intensity level in `log_im`) with **no per-rupture
temporary**.

The single-scenario form folds the IM-level loop straight into `λ`
(`λ[k] += weight * ccdf_eps((log_im[k] - gm.lnIM)/gm.σ, trunc)`) — bit-identical to
`λ .+= weight .* ccdf(gm, log_im, trunc)` but without allocating the `poe` vector.

The struct-of-arrays form sweeps a batch of `lnIM[i]` / `σ[i]` with per-scenario
`weights[i]` — e.g. the output of [`compute_motions!`](@ref) together with the
scenario activity rates.
"""
@inline function accumulate_hazard!(λ::AbstractVector, log_im::AbstractVector,
        gm::GroundMotion, weight::Real, trunc::EpsilonTruncation = NoTruncation)
    invσ = inv(gm.σ)
    @inbounds for k in eachindex(log_im)
        ε = (log_im[k] - gm.lnIM) * invσ
        λ[k] += weight * ccdf_eps(ε, trunc)
    end
    return λ
end

function accumulate_hazard!(λ::AbstractVector, log_im::AbstractVector,
        lnIM::AbstractVector, σ::AbstractVector, weights::AbstractVector,
        trunc::EpsilonTruncation = NoTruncation)
    n = length(lnIM)
    (length(σ) == n && length(weights) == n) ||
        throw(DimensionMismatch("lnIM/σ/weights lengths must match"))
    @inbounds for i in 1:n
        invσ = inv(σ[i]); m = lnIM[i]; w = weights[i]
        for k in eachindex(log_im)
            ε = (log_im[k] - m) * invσ
            λ[k] += w * ccdf_eps(ε, trunc)
        end
    end
    return λ
end

end
