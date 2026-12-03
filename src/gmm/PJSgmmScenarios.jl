

# ──────────────────────────────────────────────────────────────────────────────
# GMM predictor inputs + rupture-scenario batches
#
# Each GMM declares the predictor variables it consumes via `gmm_inputs`. For a
# batch of ruptures at one site (the standard hazard-curve calculation, or a
# logic tree of GMMs) `build_scenarios` computes the union of those predictors
# once and shares them, so the (expensive) rupture geometry is evaluated once
# rather than once per GMM. The scalar `compute_motions(gmm, T, rup, site)` path
# is unchanged and does NOT go through this machinery — batching only pays off
# when there is more than one scenario to amortise over.
# ──────────────────────────────────────────────────────────────────────────────

"""
    gmm_inputs(gmm) -> (distances, site, rupture)

The predictor variables a ground-motion model consumes, as a NamedTuple of
`Symbol` tuples — e.g.

    gmm_inputs(::BooreStewartSeyhanAtkinson2014) =
        (distances = (:rjb,), site = (:vs30, :z1p0), rupture = (:mag, :rake))

Methods are defined alongside each model. `distances` ⊆
`(:rrup, :rjb, :rx, :ry0, :ry)`; `rupture` ⊆ `(:mag, :rake, :ztor, :zhyp, :width, :dip)`;
`site` ⊆ `(:vs30, :z1p0, :z2p5, :measured)`.
"""
function gmm_inputs end

"""
    merge_inputs(gmms...) -> (distances, site, rupture)

Union of the predictor inputs declared by each GMM, so `build_scenarios` computes
each predictor at most once for a logic tree of models.
"""
function merge_inputs(gmms...)
    d = Symbol[]; s = Symbol[]; r = Symbol[]
    for g in gmms
        gi = gmm_inputs(g)
        union!(d, gi.distances); union!(s, gi.site); union!(r, gi.rupture)
    end
    return (distances = Tuple(d), site = Tuple(s), rupture = Tuple(r))
end

"""
    RuptureScenarios{T}

Predictor variables for a batch of rupture scenarios relative to a single site.
Site predictors (`vs30`, `z1p0`, `z2p5`, region, measured flag) are scalars
(computed once); distance and rupture-geometry predictors are per-rupture
vectors. Only the predictors requested via `gmm_inputs` are populated — the rest
are left empty. Companion to the disaggregation [`RuptureScenarioStore`](@ref).
"""
struct RuptureScenarios{T<:Real}
    vs30::T
    z1p0::T
    z2p5::T
    region::String
    measured::Bool
    mag::Vector{T}
    rrup::Vector{T}
    rjb::Vector{T}
    rx::Vector{T}
    ry0::Vector{T}
    ry::Vector{T}
    ztor::Vector{T}
    zhyp::Vector{T}
    width::Vector{T}
    dip::Vector{T}
    rake::Vector{T}
end

n_scenarios(s::RuptureScenarios) = max(length(s.mag), length(s.rrup), length(s.rjb))

"""
    build_scenarios(ruptures, site, inputs) -> RuptureScenarios

Compute the requested predictor variables (`inputs`, typically from
[`merge_inputs`](@ref)) once for every rupture relative to `site`. Each distance
predictor is computed only if requested.
"""
function build_scenarios(ruptures::AbstractVector{<:Rupture{T}}, site::Site{T}, inputs) where {T<:Real}
    n = length(ruptures)
    D, S, R = inputs.distances, inputs.site, inputs.rupture
    mk(c) = c ? Vector{T}(undef, n) : T[]
    magv   = mk(:mag in R)
    rrupv  = mk(:rrup in D); rjbv = mk(:rjb in D); rxv = mk(:rx in D)
    ry0v   = mk(:ry0 in D);  ryv = mk(:ry in D)
    ztorv  = mk(:ztor in R); zhypv = mk(:zhyp in R); widthv = mk(:width in R)
    dipv   = mk(:dip in R);  rakev = mk(:rake in R)
    @inbounds for i in 1:n
        rup = ruptures[i]
        if !isempty(D)                              # all distances in one pass
            m = rupture_metrics(rup, site, D)
            (:rrup in D) && (rrupv[i] = m.rrup)
            (:rjb in D)  && (rjbv[i]  = m.rjb)
            (:rx in D)   && (rxv[i]   = m.rx)
            (:ry0 in D)  && (ry0v[i]  = m.ry0)
            (:ry in D)   && (ryv[i]   = m.ry)
        end
        (:mag in R)   && (magv[i]   = rup.magnitude)
        (:ztor in R)  && (ztorv[i]  = ztor(rup))
        (:zhyp in R)  && (zhypv[i]  = zhyp(rup))
        (:width in R) && (widthv[i] = rup.rupWidth)
        (:dip in R)   && (dipv[i]   = dip(rup))
        (:rake in R)  && (rakev[i]  = rup.rake)
    end
    vs30v = (:vs30 in S) ? vs30(site) : T(NaN)
    z1p0v = (:z1p0 in S) ? z1p0(site) : T(NaN)
    z2p5v = (:z2p5 in S) ? z2p5(site) : T(NaN)
    return RuptureScenarios{T}(vs30v, z1p0v, z2p5v, site.region, site.measured,
        magv, rrupv, rjbv, rxv, ry0v, ryv, ztorv, zhypv, widthv, dipv, rakev)
end

"""
    mechanism_from_rake(rake, normal_lo, normal_hi, reverse_lo, reverse_hi)

Style-of-faulting flags `(Fss, Fnm, Frv, Fuk)` from a rake angle and a model's
mechanism limits — the rake-only form of [`mechanism`](@ref), for evaluating a
scenario batch where only the rake (not the full rupture) is retained.
"""
@inline function mechanism_from_rake(rake, normal_lo, normal_hi, reverse_lo, reverse_hi)
    isnan(rake) && return (0, 0, 0, 1)
    (rake > reverse_lo && rake < reverse_hi) && return (0, 0, 1, 0)
    (rake > normal_lo  && rake < normal_hi)  && return (0, 1, 0, 0)
    return (1, 0, 0, 0)
end

"""
    compute_motions!(lnIM, σ, gmm, period, ruptures, site) -> (lnIM, σ)

Batched, in-place ground-motion evaluation: fill the preallocated `lnIM`
(natural-log median IM) and `σ` (total standard deviation) vectors for a batch of
`ruptures` at one `site` and `period`. Struct-of-arrays output, suited to the
hazard integral.

This generic method evaluates each rupture through the scalar
[`compute_motions`](@ref) — correct for every GMM and allocation-free in its
output. GMMs that define a specialised `compute_motions!` (e.g.
`BooreStewartSeyhanAtkinson2014`) hoist the site- and period-constant work
(`vs30`/`z1p0`/`z2p5`, mechanism limits, region) out of the loop via
[`build_scenarios`](@ref) + [`gmm_inputs`](@ref).
"""
function compute_motions!(lnIM::AbstractVector{T}, σ::AbstractVector{T},
                          gmm::GroundMotionModel, period::Real,
                          ruptures::AbstractVector{<:Rupture}, site::Site) where {T<:Real}
    n = length(ruptures)
    (length(lnIM) == n && length(σ) == n) ||
        throw(DimensionMismatch("lnIM/σ length must match the number of ruptures"))
    @inbounds for i in 1:n
        gm = compute_motions(gmm, period, ruptures[i], site)
        lnIM[i] = gm.lnIM
        σ[i] = gm.σ
    end
    return lnIM, σ
end
