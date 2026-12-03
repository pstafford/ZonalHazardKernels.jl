# ──────────────────────────────────────────────────────────────────────────────
# Douglas, Aldama-Bustos, Tallett-Williams, Davì & Tromans (2024). Ground-motion
# models for earthquakes occurring in the United Kingdom. Bull. Earthquake Eng.
# https://doi.org/10.1007/s10518-024-01943-8   ("DATDT24")
#
# Hybrid empirical (HEM) backbone, median only, Campbell (2003) functional form in
# (Mw, R) with R = Rrup or Rjb. Three parameterisations: 3- and 5-branch resampled
# models ("original" or Bayesian-"reweighted" weights) and the full 162-branch
# model = ZTOR(2) × Δσ(3) × κ0(3) × geometric spreading(3) × Q(3).
# Coefficients (data/douglas2024) are the authors' FinalCoefficients CSVs.
#
# The model provides no aleatory variability. Following the 2024 BGS offshore model
# it is paired here with the Al Atik (2015) global ergodic σ model (PEER 2015/15,
# Table 5.22: global ϕSS + global τ + CENA ϕS2S), whose central/high/low branches
# form an epistemic σ node.
# ──────────────────────────────────────────────────────────────────────────────

const _DATDT24_DIR = normpath(joinpath(@__DIR__, "..", "..", "data", "douglas2024"))
const _DATDT24_PERIODS = [0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
                          0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]
const _DATDT24_GRAVITY = 9.80665   # model output is in m/s²; package IMs are in g

"""
    DouglasEtAl2024(; nbranch=3, branch=2, metric=:rrup, weights=:original, sigma=:central)

Douglas et al. (2024) UK hybrid-empirical backbone GMM (median) with the Al Atik (2015)
global ergodic σ.

- `nbranch` ∈ (3, 5, 162): parameterisation; `branch` ∈ 1:nbranch.
- `metric` ∈ (:rrup, :rjb): distance metric (separate coefficient sets).
- `weights` ∈ (:original, :reweighted): coefficient set for the 3/5-branch models
  (the 162-branch coefficients are the same for both; only the weights differ, see
  [`douglas2024_branches`](@ref)).
- `sigma` ∈ (:central, :high, :low): Al Atik (2015) global ergodic σ branch.

Periods: 0 (PGA, mapped to 0.01 s) and the 19 tabulated periods 0.01–10 s; other
periods throw. IMs are returned in g.
"""
struct DouglasEtAl2024 <: GroundMotionModel
    nbranch::Int
    branch::Int
    metric::Symbol
    weights::Symbol
    sigma::Symbol
    coeffs::Matrix{Float64}      # 19 periods × 10 coefficients for this branch
    function DouglasEtAl2024(nbranch::Int, branch::Int, metric::Symbol, weights::Symbol, sigma::Symbol)
        nbranch in (3, 5, 162) || throw(ArgumentError("nbranch must be 3, 5 or 162"))
        1 <= branch <= nbranch || throw(ArgumentError("branch must lie in 1:$nbranch"))
        metric in (:rrup, :rjb) || throw(ArgumentError("metric must be :rrup or :rjb"))
        weights in (:original, :reweighted) || throw(ArgumentError("weights must be :original or :reweighted"))
        sigma in (:central, :high, :low) || throw(ArgumentError("sigma must be :central, :high or :low"))
        new(nbranch, branch, metric, weights, sigma, _datdt24_coeffs(nbranch, metric, weights)[branch])
    end
end

DouglasEtAl2024(; nbranch::Int = 3, branch::Int = 2, metric::Symbol = :rrup,
                weights::Symbol = :original, sigma::Symbol = :central) =
    DouglasEtAl2024(nbranch, branch, metric, weights, sigma)

# ── coefficient loading (lazy, cached; no CSV dependency) ─────────────────────
const _DATDT24_CACHE = Dict{Tuple{Int,Symbol,Symbol},Vector{Matrix{Float64}}}()
const _DATDT24_LOCK = ReentrantLock()

function _datdt24_coeffs(nbranch::Int, metric::Symbol, weights::Symbol)
    wkey = nbranch == 162 ? :original : weights      # 162: one coefficient set
    key = (nbranch, metric, wkey)
    lock(_DATDT24_LOCK) do
        get!(_DATDT24_CACHE, key) do
            _datdt24_read(nbranch, metric, wkey)
        end
    end
end

function _datdt24_read(nbranch::Int, metric::Symbol, weights::Symbol)
    mstr = metric === :rrup ? "Rrup" : "Rjb"
    path = joinpath(_DATDT24_DIR, "DATDT24_Coefficients$(nbranch)_$(mstr).csv")
    lines = readlines(path)
    out = [fill(NaN, length(_DATDT24_PERIODS), 10) for _ in 1:nbranch]
    wstr = String(weights)
    for ln in lines[2:end]
        isempty(strip(ln)) && continue
        f = split(ln, ',')
        strip(f[2]) == wstr || continue
        b = parse(Int, f[3])
        T = parse(Float64, f[5])
        it = findfirst(p -> isapprox(p, T; rtol = 1e-9), _DATDT24_PERIODS)
        it === nothing && error("unexpected period $T in $path")
        for k in 1:10
            out[b][it, k] = parse(Float64, f[5 + k])
        end
    end
    any(m -> any(isnan, m), out) && error("incomplete coefficient table in $path ($wstr)")
    return out
end

"""
    douglas2024_branches(nbranch; metric=:rrup, weights=:original, sigma=:central)
        -> (gmms::Vector{DouglasEtAl2024}, w::Vector{Float64})

All branches of a Douglas et al. (2024) parameterisation with their logic-tree
weights (reproducing the authors' `branchweight.m`, except that the 5-branch
weights, which sum to 0.999 there, are renormalised to 1). For `nbranch = 162` the weights
are the product of the node weights (`:original`) or the Bayesian-updated weights
(`:reweighted`), and [`douglas2024_branch_table`](@ref) gives each branch's
(ZTOR, Δσ, κ0, GS, Q) indices.
"""
function douglas2024_branches(nbranch::Int; metric::Symbol = :rrup, weights::Symbol = :original,
                              sigma::Symbol = :central)
    gmms = [DouglasEtAl2024(nbranch, b, metric, weights, sigma) for b in 1:nbranch]
    w = if nbranch == 3
        [0.185, 0.63, 0.185]
    elseif nbranch == 5
        # authors' weights sum to 0.999 (rounding); renormalised here
        [0.101, 0.244, 0.309, 0.244, 0.101] ./ 0.999
    else
        tab = douglas2024_branch_table()
        weights === :original ? tab.w_original : tab.w_reweighted
    end
    return gmms, w
end

"""
    douglas2024_branch_table() -> NamedTuple of vectors

The 162-branch structure: `branch, ztor, dsigma, kappa, gs, q` indices (1-based node
levels) with `w_original` and `w_reweighted`. The `q` index is the path-attenuation
node that site studies may need to correlate with (report §9.5.3).
"""
function douglas2024_branch_table()
    lines = readlines(joinpath(_DATDT24_DIR, "DATDT24_162branch_table.csv"))
    n = length(lines) - 1
    ints = [Vector{Int}(undef, n) for _ in 1:6]
    wo = Vector{Float64}(undef, n); wr = Vector{Float64}(undef, n)
    for (i, ln) in enumerate(lines[2:end])
        f = split(ln, ',')
        for k in 1:6; ints[k][i] = parse(Int, f[k]); end
        wo[i] = parse(Float64, f[7]); wr[i] = parse(Float64, f[8])
    end
    return (branch = ints[1], ztor = ints[2], dsigma = ints[3], kappa = ints[4],
            gs = ints[5], q = ints[6], w_original = wo, w_reweighted = wr)
end

# ── median: Campbell (2003) form (authors' attfuncampbell.m), ln(m/s²) ───────
@inline function _datdt24_lnpsa_ms2(θ::AbstractVector, M::Real, R::Real)
    r1 = 50.0; r2 = 100.0
    f3 = R <= r1 ? 0.0 :
         R <= r2 ? θ[9] * (log(R) - log(r1)) :
                   θ[9] * (log(R) - log(r1)) + θ[10] * (log(R) - log(r2))
    h = θ[7] * exp(θ[8] * M)
    return θ[1] + θ[2] * M + θ[3] * (8.5 - M)^2 + θ[4] * log(sqrt(R^2 + h^2)) +
           (θ[5] + θ[6] * M) * R + f3
end

function _datdt24_period_index(T::Real)
    Tq = T == 0 ? 0.01 : Float64(T)
    it = findfirst(p -> isapprox(p, Tq; rtol = 1e-6), _DATDT24_PERIODS)
    it === nothing && throw(ArgumentError("DouglasEtAl2024: no coefficients for period $T s"))
    return it
end

"""
    douglas2024_lnmedian(gmm, T, M, R) -> ln(median PSA / g)

Natural-log median spectral acceleration in g at period `T` (0 = PGA) for magnitude
`M` and distance `R` (km, in the model's `metric`).
"""
douglas2024_lnmedian(gmm::DouglasEtAl2024, T::Real, M::Real, R::Real) =
    _datdt24_lnpsa_ms2(view(gmm.coeffs, _datdt24_period_index(T), :), M, R) - log(_DATDT24_GRAVITY)

# ── Al Atik (2015) global ergodic σ (PEER 2015/15 Table 5.22) ────────────────
const _ALATIK15_PERIODS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3,
                           0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]
# columns σ1..σ4 at magnitude breaks 4.5, 5.0, 5.5, 6.5
const _ALATIK15_CENTRAL = [
    0.8435 0.8304 0.7676 0.6744; 0.8432 0.8300 0.7676 0.6751; 0.8470 0.8339 0.7722 0.6808
    0.8557 0.8427 0.7821 0.6927; 0.8772 0.8646 0.8059 0.7200; 0.9094 0.8972 0.8417 0.7611
    0.9159 0.9039 0.8495 0.7710; 0.8985 0.8862 0.8330 0.7562; 0.8733 0.8606 0.8095 0.7361
    0.8510 0.8380 0.7890 0.7192; 0.8328 0.8194 0.7730 0.7076; 0.8056 0.7918 0.7503 0.6942
    0.7863 0.7721 0.7341 0.6851; 0.7544 0.7396 0.7075 0.6710; 0.7338 0.7186 0.6892 0.6594
    0.7070 0.6912 0.6645 0.6420; 0.6903 0.6740 0.6485 0.6295; 0.6712 0.6544 0.6281 0.6085
    0.6617 0.6447 0.6179 0.5980; 0.6567 0.6395 0.6126 0.5924; 0.6517 0.6344 0.6073 0.5870
    0.6502 0.6329 0.6057 0.5853]
const _ALATIK15_HIGH = [
    0.9445 0.9341 0.8664 0.7591; 0.9439 0.9335 0.8663 0.7599; 0.9470 0.9366 0.8702 0.7652
    0.9549 0.9446 0.8794 0.7767; 0.9745 0.9644 0.9012 0.8023; 1.0039 0.9940 0.9342 0.8416
    1.0097 0.9999 0.9416 0.8516; 0.9922 0.9823 0.9257 0.8381; 0.9679 0.9577 0.9040 0.8197
    0.9465 0.9361 0.8852 0.8046; 0.9288 0.9183 0.8705 0.7942; 0.9021 0.8913 0.8496 0.7824
    0.8828 0.8718 0.8346 0.7746; 0.8507 0.8393 0.8099 0.7622; 0.8300 0.8184 0.7932 0.7506
    0.8037 0.7917 0.7708 0.7296; 0.7875 0.7753 0.7563 0.7163; 0.7697 0.7574 0.7379 0.6968
    0.7614 0.7490 0.7289 0.6880; 0.7574 0.7448 0.7244 0.6837; 0.7537 0.7411 0.7203 0.6799
    0.7524 0.7398 0.7190 0.6785]
const _ALATIK15_LOW = [
    0.7465 0.7308 0.6729 0.5932; 0.7463 0.7307 0.6730 0.5937; 0.7507 0.7352 0.6781 0.5998
    0.7601 0.7448 0.6887 0.6120; 0.7834 0.7685 0.7143 0.6406; 0.8181 0.8038 0.7525 0.6834
    0.8253 0.8111 0.7607 0.6931; 0.8079 0.7934 0.7436 0.6772; 0.7820 0.7670 0.7186 0.6555
    0.7590 0.7435 0.6966 0.6371; 0.7403 0.7245 0.6794 0.6243; 0.7128 0.6963 0.6551 0.6095
    0.6935 0.6765 0.6380 0.5993; 0.6621 0.6443 0.6097 0.5837; 0.6416 0.6232 0.5903 0.5723
    0.6147 0.5954 0.5637 0.5582; 0.5974 0.5776 0.5464 0.5466; 0.5772 0.5566 0.5245 0.5243
    0.5667 0.5458 0.5133 0.5124; 0.5609 0.5397 0.5072 0.5057; 0.5549 0.5335 0.5009 0.4988
    0.5532 0.5318 0.4991 0.4969]

"""
    alatik2015_global_sigma(T, M; branch=:central) -> σ (ln units)

Al Atik (2015) global ergodic σ (Table 5.22), piecewise linear in M between the
breaks 4.5, 5.0, 5.5, 6.5 (constant outside), linear in ln T between tabulated
periods (T = 0 → 0.01 s; clamped to 0.01–10 s).
"""
function alatik2015_global_sigma(T::Real, M::Real; branch::Symbol = :central)
    tab = branch === :central ? _ALATIK15_CENTRAL :
          branch === :high ? _ALATIK15_HIGH :
          branch === :low ? _ALATIK15_LOW : throw(ArgumentError("branch must be :central, :high or :low"))
    lt = log(clamp(T == 0 ? 0.01 : Float64(T), 0.01, 10.0))
    P = _ALATIK15_PERIODS
    j = clamp(searchsortedlast(P, exp(lt) * (1 + 1e-12)), 1, length(P) - 1)
    f = clamp((lt - log(P[j])) / (log(P[j+1]) - log(P[j])), 0.0, 1.0)
    s = ntuple(k -> (1 - f) * tab[j, k] + f * tab[j+1, k], 4)
    return _alatik15_mag_interp(s, M)
end

@inline function _alatik15_mag_interp(s, M::Real)
    M <= 4.5 && return s[1]
    M <= 5.0 && return s[1] + (s[2] - s[1]) * (M - 4.5) / 0.5
    M <= 5.5 && return s[2] + (s[3] - s[2]) * (M - 5.0) / 0.5
    M <= 6.5 && return s[3] + (s[4] - s[3]) * (M - 5.5) / 1.0
    return s[4]
end

# ── package interface ────────────────────────────────────────────────────────
mechanism_rake_limits(::DouglasEtAl2024) = (-150.0, -30.0, 30.0, 150.0)

gmm_inputs(g::DouglasEtAl2024) =
    (distances = (g.metric,), site = (), rupture = (:mag,))

function compute_motions(gmm::DouglasEtAl2024, T::U, rup::Rupture{U}, site::Site{U}) where {U<:Real}
    R = gmm.metric === :rrup ? rupture_distance(rup, site) : joyner_boore_distance(rup, site)
    M = rup.magnitude
    lnIM = U(douglas2024_lnmedian(gmm, T, M, R))
    σ = U(alatik2015_global_sigma(T, M; branch = gmm.sigma))
    return GroundMotion(exp(lnIM), lnIM, U(NaN), U(NaN), σ)
end

function compute_motions(gmm::DouglasEtAl2024, Ti::Vector{U}, rup::Rupture{U}, site::Site{U}) where {U<:Real}
    return [compute_motions(gmm, T, rup, site) for T in Ti]
end

compute_motions!(lnIM::AbstractVector{U}, σ::AbstractVector{U}, gmm::DouglasEtAl2024,
                 period::Real, ruptures::AbstractVector{<:Rupture}, site::Site) where {U<:Real} =
    compute_motions!(lnIM, σ, gmm, period, build_scenarios(ruptures, site, gmm_inputs(gmm)), site)

function compute_motions!(lnIM::AbstractVector{U}, σ::AbstractVector{U}, gmm::DouglasEtAl2024,
                          period::Real, scen::RuptureScenarios, site::Site) where {U<:Real}
    n = n_scenarios(scen)
    (length(lnIM) == n && length(σ) == n) ||
        throw(DimensionMismatch("lnIM/σ length must match the number of scenarios"))
    θ = gmm.coeffs[_datdt24_period_index(period), :]
    lng = log(_DATDT24_GRAVITY)
    Rv = gmm.metric === :rrup ? scen.rrup : scen.rjb
    @inbounds for i in 1:n
        M = scen.mag[i]
        lnIM[i] = _datdt24_lnpsa_ms2(θ, M, Rv[i]) - lng
        σ[i] = alatik2015_global_sigma(period, M; branch = gmm.sigma)
    end
    return lnIM, σ
end
