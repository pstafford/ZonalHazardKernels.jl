
using Distributions

using ..Geometry
using ..Probability



struct AreaSource{T<:Real}
    name::String
    magFreqDist::MagnitudeFrequencyDistribution
    depthDist::UnivariateDistribution
    strikeDist::UnivariateDistribution
    dipDist::UnivariateDistribution
    rakeDist::UnivariateDistribution
    hypoDepthDist::UnivariateDistribution
    hypoStrikeDist::UnivariateDistribution
    polygons::Vector{Polygon{T}}
    scalingRelation::SourceScalingRelation
end


get_struct_type(asrc::AreaSource{T}) where {T<:Real} = T

"""
    generate_ruptures_for_cell_with_magnitude_and_depth(cell::Polygon{T}, asrc::AreaSource{T}, magnitude::T, depth::T, sof::Symbol=:StrikeSlip) where T<:Real

Vector of `Rupture` instances for the cell. Note that the assigned `rate` does not include the likelihood of the style-of-faulting.
"""
function generate_ruptures_for_cell_with_magnitude_and_depth(cell::Polygon{T}, asrc::AreaSource{T}, magnitude::T, depth::T, sof::Symbol=:StrikeSlip) where T<:Real

    ruptures = Vector{Rupture{T}}()

    area, centroid = compute_area_and_centroid(cell)
    hypocentre = Point(centroid.x, centroid.y, depth)

    θi, p_θi = discrete_nodes_and_weights_uniform_node_bins(asrc.strikeDist, 12)
    δi, p_δi = discrete_nodes_and_weights_uniform_node_bins(asrc.dipDist, 7)
    xθi, p_xθi = discrete_nodes_and_weights_uniform_node_bins(asrc.hypoStrikeDist, 7)
    yδi, p_yδi = discrete_nodes_and_weights_uniform_node_bins(asrc.hypoDepthDist, 5)
    sizehint!(ruptures, lastindex(θi) * lastindex(δi) * lastindex(xθi) * lastindex(yδi))

    for i in 1:lastindex(θi)
        θ = θi[i]
        p_θ = p_θi[i]
        for j in 1:lastindex(δi)
            δ = δi[j]
            p_δ = p_δi[j]
            for l in 1:lastindex(xθi)
                xθ = xθi[l]
                p_xθ = p_xθi[l]
                for m in 1:lastindex(yδi)
                    yδ = yδi[m]
                    p_yδ = p_yδi[m]

                    rup = rupture_from_hypocentre_with_source_scaling(hypocentre, θ, δ, magnitude, xθ, yδ, sof, asrc.scalingRelation)
                    rup = with_rate(rup, exp( log(p_θ) + log(p_δ) + log(p_xθ) + log(p_yδ) ))
                    push!(ruptures, rup)
                end
            end
        end
    end

    return ruptures
end

"""
    generate_ruptures_for_cell(cell::Polygon{T}, asrc::AreaSource{T}, Δm::T=0.1, Δzhyp::T=2.5, sof::Symbol=:StrikeSlip) where T<:Real

Vector of `Rupture` instances for a given source cell. Does not account for the probability of the style of faulting.
"""
#TODO: Still need to incorporate a style of faulting probability distribution into the area source definition
function generate_ruptures_for_cell(cell::Polygon{T}, asrc::AreaSource{T}, Δm::T = 0.1, Δzhyp::T = 2.5, sof::Symbol = :StrikeSlip) where {T<:Real}

    # generate the discrete values of magnitude and depth and
    # run the generate_ruptures_for_cell_with_magnitude_and_depth function for
    # each combination

    # magnitude distribution
    m_sup = support(asrc.magFreqDist)
    m_min = m_sup.lb
    m_max = m_sup.ub
    num_m = Int(ceil((m_max - m_min) / Δm))

    mi, p_mi = discrete_nodes_and_weights_uniform_node_bins(asrc.magFreqDist, num_m)

    # depth distribution
    z_sup = support(asrc.depthDist)
    z_min = z_sup.lb
    z_max = z_sup.ub
    num_z = Int(ceil((z_max - z_min) / Δzhyp))

    zhypi, p_zhypi = discrete_nodes_and_weights_uniform_node_bins(asrc.depthDist, num_z)

    # ruptures = Vector{Rupture}()

    # for (i, magnitude) in enumerate(mi)
    #     p_m = p_mi[i]
    #     for (j, depth) in enumerate(zhypi)
    #         p_zhyp = p_zhypi[j]

    #         rup_mz = generate_ruptures_for_cell_with_magnitude_and_depth(cell, asrc, magnitude, depth, sof)
    #         scale_rupture_rates!(rup_mz, asrc.magFreqDist.λmin * p_m * p_zhyp)

    #         append!(ruptures, rup_mz)
    #     end
    # end

    ruptures = [ Rupture{T}[] for _ in 1:lastindex(mi) ]

    Threads.@threads for i in 1:lastindex(mi)
        p_m = p_mi[i]
        for j in 1:lastindex(zhypi)
            p_zhyp = p_zhypi[j]

            rup_mz = generate_ruptures_for_cell_with_magnitude_and_depth(cell, asrc, mi[i], zhypi[j], sof)
            scale_rupture_rates!(rup_mz, asrc.magFreqDist.λmin * p_m * p_zhyp)

            append!(ruptures[i], rup_mz)
        end
    end

    return vcat(ruptures...)
end



"""
    auto_num_theta(r_max; target_arc_length=30.0, min_numtheta=4)

Compute the number of angular bins so that the arc length at the outermost
radius is approximately `target_arc_length` km.
"""
function auto_num_theta(r_max::T; target_arc_length::T = T(30.0), min_numtheta::Int = 4) where T<:Real
    numθ = max(min_numtheta, Int(ceil(2π * r_max / target_arc_length)))
    return numθ
end


function discretise_area_source_static(asrc::AreaSource{T}, site::Site{T}, numθ::Int=0, numr::Int=5) where T<:Real

    # get the minimum and maximum distances to the source
    r_min = Inf
    r_max = 0.0
    for poly in asrc.polygons
        r_n = min_distance_to_polygon(site.position, poly)
        r_x = max_distance_to_polygon(site.position, poly)
        r_min = ( r_n < r_min ) ? r_n : r_min
        r_max = ( r_x > r_max ) ? r_x : r_max
    end

    if numθ == 0
        numθ = auto_num_theta(T(r_max))
    end

    # calculation of angular bounds on a polygon is challenging
    # just work with the full θ range and then refine later
    θ_min = 0.0
    θ_max = 2π

    Δr = ( r_max - r_min ) / numr
    Δθ = ( θ_max - θ_min ) / numθ

    # centre the grid on the site
    xcen = site.position.x
    ycen = site.position.y

    # initialize cells array
    cells = Vector{Polygon{get_struct_type(asrc)}}()

    for i in 1:numr
        rn = r_min + (i-1)*Δr
        rx = rn + Δr
        for j in 1:numθ
            θn = θ_min + (j-1)*Δθ
            θx = θn + Δθ

            Δx_nn = rn * cos(θn)
            Δx_xn = rx * cos(θn)
            Δx_xx = rx * cos(θx)
            Δx_nx = rn * cos(θx)

            Δy_nn = rn * sin(θn)
            Δy_xn = rx * sin(θn)
            Δy_xx = rx * sin(θx)
            Δy_nx = rn * sin(θx)

            # internally downsample the angular differences to preserve circular nature
            # of discretisation

            cell = Polygon()
            push!(cell.points, Point(xcen + Δx_nn, ycen + Δy_nn))
            push!(cell.points, Point(xcen + Δx_xn, ycen + Δy_xn))
            for k in 1:3
                push!(cell.points, Point(xcen + rx * cos(θn + k*Δθ/4), ycen + rx * sin(θn + k*Δθ/4)))
            end
            push!(cell.points, Point(xcen + Δx_xx, ycen + Δy_xx))
            push!(cell.points, Point(xcen + Δx_nx, ycen + Δy_nx))
            for k in 1:3
                push!(cell.points, Point(xcen + rn * cos(θx - k*Δθ/4), ycen + rn * sin(θx - k*Δθ/4)))
            end

            # clip the cell to the source polygons (intersection of generic mesh
            # and the source boundaries)
            for clipped_cell in clip_polygon(cell, asrc.polygons)
                push!(cells, clipped_cell)
            end
        end
    end

    return cells
end


"""
    discretise_area_source_logr(asrc, site, numθ=12, numr=5; r_min_floor=0.5)

Discretise an area source into a polar grid with **logarithmically-spaced**
radial bins and uniform angular bins. This concentrates cells near the site
where ground-motion spatial gradients are steepest.

When the site is inside the source (`r_min = 0`), a small positive floor
`r_min_floor` (km) is used so that `log(r_min)` is defined.
"""
function discretise_area_source_logr(asrc::AreaSource{T}, site::Site{T}, numθ::Int=0, numr::Int=5; r_min_floor::T=T(0.5)) where T<:Real

    # get the minimum and maximum distances to the source
    r_min = T(Inf)
    r_max = T(0)
    for poly in asrc.polygons
        r_n = min_distance_to_polygon(site.position, poly)
        r_x = max_distance_to_polygon(site.position, poly)
        r_min = r_n < r_min ? r_n : r_min
        r_max = r_x > r_max ? r_x : r_max
    end

    if numθ == 0
        numθ = auto_num_theta(r_max)
    end

    # floor r_min so log is defined
    if r_min < r_min_floor
        r_min = r_min_floor
    end

    # logarithmic radial edges
    log_rmin = log(r_min)
    log_rmax = log(r_max)
    log_edges = range(log_rmin, log_rmax, length=numr + 1)

    θ_min = T(0)
    θ_max = T(2π)
    Δθ = (θ_max - θ_min) / numθ

    xcen = site.position.x
    ycen = site.position.y

    cells = Vector{Polygon{get_struct_type(asrc)}}()

    for i in 1:numr
        rn = exp(log_edges[i])
        rx = exp(log_edges[i+1])
        for j in 1:numθ
            θn = θ_min + (j - 1) * Δθ
            θx = θn + Δθ

            cell = Polygon()
            push!(cell.points, Point(xcen + rn * cos(θn), ycen + rn * sin(θn)))
            push!(cell.points, Point(xcen + rx * cos(θn), ycen + rx * sin(θn)))
            for k in 1:3
                push!(cell.points, Point(xcen + rx * cos(θn + k * Δθ / 4), ycen + rx * sin(θn + k * Δθ / 4)))
            end
            push!(cell.points, Point(xcen + rx * cos(θx), ycen + rx * sin(θx)))
            push!(cell.points, Point(xcen + rn * cos(θx), ycen + rn * sin(θx)))
            for k in 1:3
                push!(cell.points, Point(xcen + rn * cos(θx - k * Δθ / 4), ycen + rn * sin(θx - k * Δθ / 4)))
            end

            # clip to source boundary
            for clipped_cell in clip_polygon(cell, asrc.polygons)
                push!(cells, clipped_cell)
            end
        end
    end

    return cells
end


# ──────────────────────────────────────────────────────────────────────────────
# SourceModel: named collection of area sources
# ──────────────────────────────────────────────────────────────────────────────

struct SourceModel{T<:Real}
    name::String
    sources::Vector{AreaSource{T}}
end


# ──────────────────────────────────────────────────────────────────────────────
# GutenbergRichter parameter modification helpers
# ──────────────────────────────────────────────────────────────────────────────

"""
    with_mmax(asrc::AreaSource{T}, new_mmax) where T

Return a copy of `asrc` with the GutenbergRichter Mmax replaced by `new_mmax`.
"""
function with_mmax(asrc::AreaSource{T}, new_mmax) where T
    old_mfd = asrc.magFreqDist
    new_mfd = GutenbergRichter(old_mfd.mmin, T(new_mmax), old_mfd.b, old_mfd.λmin)
    return AreaSource(asrc.name, new_mfd, asrc.depthDist, asrc.strikeDist,
        asrc.dipDist, asrc.rakeDist, asrc.hypoDepthDist, asrc.hypoStrikeDist,
        asrc.polygons, asrc.scalingRelation)
end

"""
    with_bvalue(asrc::AreaSource{T}, new_b) where T

Return a copy of `asrc` with the GutenbergRichter b-value replaced by `new_b`.
"""
function with_bvalue(asrc::AreaSource{T}, new_b) where T
    old_mfd = asrc.magFreqDist
    new_mfd = GutenbergRichter(old_mfd.mmin, old_mfd.mmax, T(new_b), old_mfd.λmin)
    return AreaSource(asrc.name, new_mfd, asrc.depthDist, asrc.strikeDist,
        asrc.dipDist, asrc.rakeDist, asrc.hypoDepthDist, asrc.hypoStrikeDist,
        asrc.polygons, asrc.scalingRelation)
end

"""
    with_activity_rate(asrc::AreaSource{T}, rate_factor) where T

Return a copy of `asrc` with the GutenbergRichter activity rate scaled by `rate_factor`.
"""
function with_activity_rate(asrc::AreaSource{T}, rate_factor) where T
    old_mfd = asrc.magFreqDist
    new_mfd = GutenbergRichter(old_mfd.mmin, old_mfd.mmax, old_mfd.b, old_mfd.λmin * T(rate_factor))
    return AreaSource(asrc.name, new_mfd, asrc.depthDist, asrc.strikeDist,
        asrc.dipDist, asrc.rakeDist, asrc.hypoDepthDist, asrc.hypoStrikeDist,
        asrc.polygons, asrc.scalingRelation)
end

# SourceModel-level wrappers
function with_mmax(sm::SourceModel{T}, new_mmax) where T
    new_sources = [with_mmax(src, new_mmax) for src in sm.sources]
    return SourceModel(sm.name, new_sources)
end

function with_bvalue(sm::SourceModel{T}, new_b) where T
    new_sources = [with_bvalue(src, new_b) for src in sm.sources]
    return SourceModel(sm.name, new_sources)
end

function with_activity_rate(sm::SourceModel{T}, rate_factor) where T
    new_sources = [with_activity_rate(src, rate_factor) for src in sm.sources]
    return SourceModel(sm.name, new_sources)
end
