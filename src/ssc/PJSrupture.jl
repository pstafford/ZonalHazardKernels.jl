
using ..Geometry
using ..SiteProperties
using ..SeismicSourceModels



"""
    struct Rupture{T<:Real}

Immutable, isbits planar 4-corner rupture quad. Corners are stored inline as an
`NTuple{4,Point{T}}` (order: pbu, pfu, pfd, pbd), so `Vector{Rupture{Float64}}`
is a contiguous, heap-allocation-free array. Multi-segment ruptures are modelled
as `Vector{Rupture}` (see the multi-segment [`rupture_metrics`](@ref) overload).
"""
struct Rupture{T<:Real}
    magnitude::T
    points::NTuple{4,Point{T}}
    rake::T
    rupLenth::T
    rupWidth::T
    hypocentre::Point{T}
    rate::T
end


"""
    with_rate(rup::Rupture, rate) -> Rupture

Copy of `rup` with a new `rate` (the immutable-struct equivalent of mutating the
field). Allocation-free for an isbits `Rupture`.
"""
@inline with_rate(rup::Rupture, rate) =
    Rupture(rup.magnitude, rup.points, rup.rake, rup.rupLenth, rup.rupWidth,
            rup.hypocentre, oftype(rup.rate, rate))

"""
    with_rake(rup::Rupture, rake) -> Rupture

Copy of `rup` with a new `rake`. Allocation-free for an isbits `Rupture`.
"""
@inline with_rake(rup::Rupture, rake) =
    Rupture(rup.magnitude, rup.points, oftype(rup.rake, rake), rup.rupLenth,
            rup.rupWidth, rup.hypocentre, rup.rate)



"""
    ztor(rup::Rupture{T}) where T<:Real

Depth to the top of the rupture (km) for a given rupture
"""
function ztor(rup::Rupture{T}) where T<:Real
    return rup.points[1].z
end


"""
    zbot(rup::Rupture{T}) where T<:Real

Depth to the bottom of the rupture (km) for a given rupture
"""
function zbot(rup::Rupture{T}) where T<:Real
    return rup.points[4].z
end


"""
    zhyp(rup::Rupture{T}) where T<:Real

Hypocentral depth (km) for a given rupture
"""
function zhyp(rup::Rupture{T}) where T<:Real
    if isnan(rup.hypocentre.z)
        Ztor = ztor(rup)
        Zbot = zbot(rup)
        return Ztor + 2.0/3.0*(Zbot - Ztor)
    else
        return rup.hypocentre.z
    end
end


"""
mechanism(rup::Rupture{T}) where T<:Real

Style-of-faulting indicator variables Fss, Fnm, Frv, Fuk based upon the
rake angle for the rupture
"""
function mechanism(rup::Rupture{T}, normal_lo::Float64=-150.0, normal_hi::Float64=-30.0, reverse_lo::Float64=30.0, reverse_hi::Float64=150.0) where T<:Real
    if isnan(rup.rake) # unknown mechanism
        return 0, 0, 0, 1
    else
        if (rup.rake > reverse_lo && rup.rake < reverse_hi)
            # reverse or reverse-oblique
            return 0, 0, 1, 0
        elseif (rup.rake > normal_lo && rup.rake < normal_hi)
            # normal or normal oblique
            return 0, 1, 0, 0
        else
            # strike-slip
            return 1, 0, 0, 0
        end
    end
end

# mechanism(rup)


"""
    strike(rup::Rupture{T}) where T<:Real

The strike (in degrees) for a given rupture. This is based upon the orientation of the top edge of the fault
"""
function strike(rup::Rupture{T}) where T<:Real
    # work with p1 and p2 of the rupture
    Δp = rup.points[2] - rup.points[1]
    Δx = Δp.x
    Δy = Δp.y

    # reverse the normal ordering of inputs to this function
    θ = atand(Δx, Δy)
    return θ
end


"""
    dip(rup::Rupture{T}) where T<:Real

The dip (in degrees) for a given rectangular rupture.
"""
function dip(rup::Rupture{T}) where T<:Real
    p2 = rup.points[2]
    p3 = rup.points[3]
    v1 = p3 - p2
    v2 = Point(p3.x, p3.y, p2.z) - p2
    mv2 = modulus(v2)
    if mv2 == 0.0
        δ = 90.0
    else
        mv1 = modulus(v1)
        δ = acosd( dot(v1, v2)/ (mv1*mv2) )
    end
    return δ
end


function hanging_wall(rup::Rupture{T}, p::Point{T}) where T<:Real
    upper_segment = LineSegment(rup.points[1], rup.points[2])
    if left_of_line_segment(upper_segment, p)
        return 0
    else
        return 1
    end
end


function scale_rupture_rates!(rups::Vector{Rupture{T}}, factor::T) where T<:Real
    @inbounds for i in eachindex(rups)
        rups[i] = with_rate(rups[i], rups[i].rate * factor)
    end
end

function scale_rupture_rates!(rups::Vector{Rupture}, factor::T) where T<:Real
    @inbounds for i in eachindex(rups)
        rups[i] = with_rate(rups[i], rups[i].rate * factor)
    end
end


function sum_rupture_rates(rups::Vector{Rupture{T}}) where T<:Real
    rsum = 0.0
    for rup in rups
        rsum += rup.rate
    end
    return rsum
end

function sum_rupture_rates(rups::Vector{Rupture})
    rsum = 0.0
    for rup in rups
        rsum += rup.rate
    end
    return rsum
end


function rupture_from_hypocentre(hyp::Point{T}, θ::T, δ::T, L::T, W::T, xL::T, xW::T) where T<:Real
    # obtain the increments to each point
    ΔLf = (1.0 - xL) * L
    ΔLb = xL * L
    ΔWu = (1.0 - xW) * W
    ΔWd = xW * W

    Δxfu = ΔLf * sind(θ) - ΔWu * cosd(δ) * cosd(θ)
    Δxfd = ΔLf * sind(θ) + ΔWd * cosd(δ) * cosd(θ)
    Δxbu = -ΔLb * sind(θ) - ΔWu * cosd(δ) * cosd(θ)
    Δxbd = -ΔLb * sind(θ) + ΔWd * cosd(δ) * cosd(θ)

    Δyfu = ΔLf * cosd(θ) + ΔWu * cosd(δ) * sind(θ)
    Δyfd = ΔLf * cosd(θ) - ΔWd * cosd(δ) * sind(θ)
    Δybu = -ΔLb * cosd(θ) + ΔWu * cosd(δ) * sind(θ)
    Δybd = -ΔLb * cosd(θ) - ΔWd * cosd(δ) * sind(θ)

    Δzfu = -ΔWu * sind(δ)
    Δzbu = -ΔWu * sind(δ)
    Δzfd = ΔWd * sind(δ)
    Δzbd = ΔWd * sind(δ)

    pbu = Point(hyp.x+Δxbu, hyp.y+Δybu, hyp.z+Δzbu)
    pfu = Point(hyp.x+Δxfu, hyp.y+Δyfu, hyp.z+Δzfu)
    pfd = Point(hyp.x+Δxfd, hyp.y+Δyfd, hyp.z+Δzfd)
    pbd = Point(hyp.x+Δxbd, hyp.y+Δybd, hyp.z+Δzbd)

    return Rupture(NaN, (pbu, pfu, pfd, pbd), NaN, L, W, hyp, 0.0)
end



function rupture_from_hypocentre_with_source_scaling(hyp::Point{T}, θ::T, δ::T, M::T, xL::T, xW::T, sof::Symbol=:StrikeSlip, ssr::SourceScalingRelation=WellsCoppersmith1994()) where T<:Real
    # generate source dimensions
    # assume epsilon for the rupture dimensions is zero
    ε = 0.0
    W = rupture_width_for_magnitude(ssr, M, ε, sof)
    L = rupture_length_for_magnitude(ssr, M, ε, sof)

    # perform trig calculations just once here
    sθ, cθ = sincosd(θ)
    sδ, cδ = sincosd(δ)

    # obtain the increments to each point
    xWmax = hyp.z / sδ
    if (1.0-xW) * W > xWmax
        ΔWu = xWmax
        ΔWd = W - xWmax
    else
        ΔWu = (1.0 - xW) * W
        ΔWd = xW * W
    end
    ΔLf = (1.0 - xL) * L
    ΔLb = xL * L

    Δxfu = ΔLf * sθ - ΔWu * cδ * cθ
    Δxfd = ΔLf * sθ + ΔWd * cδ * cθ
    Δxbu = -ΔLb * sθ - ΔWu * cδ * cθ
    Δxbd = -ΔLb * sθ + ΔWd * cδ * cθ

    Δyfu = ΔLf * cθ + ΔWu * cδ * sθ
    Δyfd = ΔLf * cθ - ΔWd * cδ * sθ
    Δybu = -ΔLb * cθ + ΔWu * cδ * sθ
    Δybd = -ΔLb * cθ - ΔWd * cδ * sθ

    Δzfu = -ΔWu * sδ
    Δzbu = -ΔWu * sδ
    Δzfd = ΔWd * sδ
    Δzbd = ΔWd * sδ

    pbu = Point(hyp.x+Δxbu, hyp.y+Δybu, hyp.z+Δzbu)
    pfu = Point(hyp.x+Δxfu, hyp.y+Δyfu, hyp.z+Δzfu)
    pfd = Point(hyp.x+Δxfd, hyp.y+Δyfd, hyp.z+Δzfd)
    pbd = Point(hyp.x+Δxbd, hyp.y+Δybd, hyp.z+Δzbd)

    if sof == :StrikeSlip
        λ = 0.0
    elseif sof == :Normal
        λ = -90.0
    elseif sof == :Reverse
        λ = 90.0
    else
        λ = NaN
    end

    return Rupture(M, (pbu, pfu, pfd, pbd), λ, L, W, hyp, 0.0)
end



function rupture_distance(rup_points::Vector{Point{T}}, p::Point{T}) where T<:Real
    # split the rupture into two triangles
    t1 = Triangle(rup_points[1], rup_points[4], rup_points[2])
    d1 = distance_to_point(t1, p)
    if d1 > 0.0
        t2 = Triangle(rup_points[4], rup_points[3], rup_points[2])
        d2 = distance_to_point(t2, p)
        return (d1 < d2) ? d1 : d2
    else
        return 0.0
    end
end


rupture_distance(rup::Rupture{T}, p::Point{T}) where T<:Real =
    rupture_distance(rup.points[1], rup.points[2], rup.points[3], rup.points[4], p)


function rupture_distance(rup::Rupture{T}, points::Vector{Point{T}}) where T<:Real
    n = length(points)
    r_rups = zeros(T, n)
    for i in 1:n
        r_rups[i] = rupture_distance(rup, points[i])
    end
    return r_rups
end

rupture_distance(rup::Rupture{T}, site::Site{T}) where T<:Real = rupture_distance(rup, site.position)
rupture_distance(rup::Rupture{T}, sites::Vector{Site{T}}) where T<:Real = rupture_distance(rup, map(s -> s.position, sites))

# Four-corner form (no Vector) — identical triangles to rupture_distance(::Vector).
function rupture_distance(p1::Point{T}, p2::Point{T}, p3::Point{T}, p4::Point{T}, p::Point{T}) where T<:Real
    t1 = Triangle(p1, p4, p2)
    d1 = distance_to_point(t1, p)
    if d1 > 0.0
        t2 = Triangle(p4, p3, p2)
        d2 = distance_to_point(t2, p)
        return (d1 < d2) ? d1 : d2
    else
        return 0.0
    end
end


"""
    rupture_distance_and_point(rup_points::Vector{Point}, p::Point) -> (distance, closest_point)

Closest distance from `p` to the rupture plane **and** the point on the rupture
that realises it. Splits the rupture quad into the same two triangles as
[`rupture_distance`](@ref) and returns the nearer closest point.
"""
function rupture_distance_and_point(rup_points::Vector{Point{T}}, p::Point{T}) where T<:Real
    t1 = Triangle(rup_points[1], rup_points[4], rup_points[2])
    cp1 = closest_point_on_triangle(t1, p)
    d1v = p - cp1
    d1 = sqrt(max(dot(d1v, d1v), zero(T)))
    d1 == 0.0 && return (zero(T), cp1)
    t2 = Triangle(rup_points[4], rup_points[3], rup_points[2])
    cp2 = closest_point_on_triangle(t2, p)
    d2v = p - cp2
    d2 = sqrt(max(dot(d2v, d2v), zero(T)))
    return d1 < d2 ? (d1, cp1) : (d2, cp2)
end

# NTuple form (rupture corners) — same two triangles as the Vector method.
function rupture_distance_and_point(rup_points::NTuple{4,Point{T}}, p::Point{T}) where T<:Real
    t1 = Triangle(rup_points[1], rup_points[4], rup_points[2])
    cp1 = closest_point_on_triangle(t1, p)
    d1v = p - cp1
    d1 = sqrt(max(dot(d1v, d1v), zero(T)))
    d1 == 0.0 && return (zero(T), cp1)
    t2 = Triangle(rup_points[4], rup_points[3], rup_points[2])
    cp2 = closest_point_on_triangle(t2, p)
    d2v = p - cp2
    d2 = sqrt(max(dot(d2v, d2v), zero(T)))
    return d1 < d2 ? (d1, cp1) : (d2, cp2)
end

rupture_distance_and_point(rup::Rupture{T}, p::Point{T}) where T<:Real =
    rupture_distance_and_point(rup.points, p)



function joyner_boore_distance(rup::Rupture{T}, p::Point{T}) where T<:Real
    if dip(rup) == 90.0
        # work with linesegment
        seg = LineSegment(surface_point(rup.points[1]), surface_point(rup.points[2]))

        return distance_to_line_segment(seg, p)
    else
        # map all points to the surface
        sp = rup.points
        surface_p = Point(p.x, p.y)
        return rupture_distance(surface_point(sp[1]), surface_point(sp[2]),
                                surface_point(sp[3]), surface_point(sp[4]), surface_p)
    end
end


function joyner_boore_distance(rup::Rupture{T}, points::Vector{Point{T}}) where T<:Real
    n = length(points)
    r_jbs = zeros(T, n)
    for i in 1:n
        r_jbs[i] = joyner_boore_distance(rup, points[i])
    end
    return r_jbs
end

joyner_boore_distance(rup::Rupture{T}, site::Site{T}) where T<:Real = joyner_boore_distance(rup, site.position)
joyner_boore_distance(rup::Rupture{T}, sites::Vector{Site{T}}) where T<:Real = joyner_boore_distance(rup, map(s -> s.position, sites))


function epicentral_distance(rup::Rupture{T}, p::Point{T}) where T<:Real
    Δx = p.x - rup.hypocentre.x
    Δy = p.y - rup.hypocentre.y
    return sqrt( Δx^2 + Δy^2 )
end

function epicentral_distance(rup::Rupture{T}, points::Vector{Point{T}}) where T<:Real
    n = length(points)
    r_epis = zeros(T, n)
    for i in 1:n
        r_epis[i] = epicentral_distance(rup, points[i])
    end
    return r_epis
end

epicentral_distance(rup::Rupture{T}, site::Site{T}) where T<:Real = epicentral_distance(rup, site.position)
epicentral_distance(rup::Rupture{T}, sites::Vector{Site{T}}) where T<:Real = epicentral_distance(rup, map(s -> s.position, sites))


function hypocentral_distance(rup::Rupture{T}, p::Point{T}) where T<:Real
    Δx = p.x - rup.hypocentre.x
    Δy = p.y - rup.hypocentre.y
    Δz = p.z - rup.hypocentre.z
    return sqrt( Δx^2 + Δy^2 + Δz^2 )
end

function hypocentral_distance(rup::Rupture{T}, points::Vector{Point{T}}) where T<:Real
    n = length(points)
    r_hyps = zeros(T, n)
    for i in 1:n
        r_hyps[i] = hypocentral_distance(rup, points[i])
    end
    return r_hyps
end

hypocentral_distance(rup::Rupture{T}, site::Site{T}) where T<:Real = hypocentral_distance(rup, site.position)
hypocentral_distance(rup::Rupture{T}, sites::Vector{Site{T}}) where T<:Real = hypocentral_distance(rup, map(s -> s.position, sites))


function strike_distance(rup::Rupture{T}, p::Point{T}) where T<:Real
    upper_segment = LineSegment(rup.points[1], rup.points[2])
    d = distance_to_line_containing_segment(upper_segment, p)
    if left_of_line_segment(upper_segment, p)
        return -d
    else
        return d
    end
end


# function strike_distance(rup::Rupture{T}, points::Vector{Site{T}}) where T<:Real
#     n = length(points)
#     r_xs = zeros(T, n)
#     for i in 1:n
#         r_xs[i] = strike_distance(rup, points[i])
#     end
#     return r_xs
# end

strike_distance(rup::Rupture{T}, site::Site{T}) where T<:Real = strike_distance(rup, site.position)

function strike_parallel_distance(rup::Rupture{T}, p::Point{T}) where T<:Real
    if dip(rup) == 90.0
        # make a small adjustment to effectively introduce a slight dip to enable the segments to be identified properly
        Δ = 0.1
        p3 = surface_point(rup.points[3])
        p4 = surface_point(rup.points[4])

        # get the strike for the rupture
        θ = strike(rup)
        # apply the increment
        sp3 = Point(p3.x + Δ*cosd(θ), p3.y - Δ*sind(θ), 0.0)
        sp4 = Point(p4.x + Δ*cosd(θ), p4.y - Δ*sind(θ), 0.0)

        forward_seg = LineSegment(surface_point(rup.points[2]), sp3)
        backward_seg = LineSegment(sp4, surface_point(rup.points[1]))
    else
        forward_seg = LineSegment(surface_point(rup.points[2]), surface_point(rup.points[3]))
        backward_seg = LineSegment(surface_point(rup.points[4]), surface_point(rup.points[1]))
    end

    if left_of_line_segment(forward_seg, p) # point is off rupture forward along strike
        return distance_to_line_containing_segment(forward_seg, p)
    elseif left_of_line_segment(backward_seg, p) # point is off rupture backward along strike
        return distance_to_line_containing_segment(backward_seg, p)
    else # the point must be within the rupture
        return 0.0
    end
end

# function strike_parallel_distance(rup::Rupture{T}, points::Vector{Site{T}}) where T<:Real
#     n = length(points)
#     r_ys = zeros(T, n)
#     for i in 1:n
#         r_ys[i] = strike_parallel_distance(rup, points[i])
#     end
#     return r_ys
# end

strike_parallel_distance(rup::Rupture{T}, site::Site{T}) where T<:Real = strike_parallel_distance(rup, site.position)


"""
    strike_centred_distance(rup::Rupture, p) -> ry

Signed horizontal distance (km) from the top edge of the rupture, measured along
the fault strike from the **midpoint of the trace** — the `U - L/2` coordinate,
where `U` is the along-strike position and `L` the along-strike rupture length.
Positive in the strike direction (towards `rup.points[2]`) and zero at the trace
midpoint; defined everywhere (unlike `ry0`).

Contrast [`strike_parallel_distance`](@ref) (`ry0`, measured from the closest
rupture edge and zero within the along-strike extent) and [`strike_distance`](@ref)
(`rx`, perpendicular to strike).
"""
function strike_centred_distance(rup::Rupture{T}, p::Point{T}) where T<:Real
    p1 = rup.points[1]
    p2 = rup.points[2]
    dx = p2.x - p1.x
    dy = p2.y - p1.y
    L = sqrt(dx*dx + dy*dy)
    ux = dx / L
    uy = dy / L
    mx = (p1.x + p2.x) / 2
    my = (p1.y + p2.y) / 2
    return (p.x - mx) * ux + (p.y - my) * uy
end

strike_centred_distance(rup::Rupture{T}, site::Site{T}) where T<:Real = strike_centred_distance(rup, site.position)


# ry0 (= strike_parallel_distance) from already surface-projected corners `sp`,
# reproducing strike_parallel_distance exactly (same segments and predicates).
@inline function _strike_parallel_from_surface(sp, p, δ::Real, θ)
    if δ == 90.0
        Δ = 0.1
        p3 = sp[3]; p4 = sp[4]
        a3 = Point(p3.x + Δ*cosd(θ), p3.y - Δ*sind(θ), 0.0)
        a4 = Point(p4.x + Δ*cosd(θ), p4.y - Δ*sind(θ), 0.0)
        forward_seg  = LineSegment(sp[2], a3)
        backward_seg = LineSegment(a4, sp[1])
    else
        forward_seg  = LineSegment(sp[2], sp[3])
        backward_seg = LineSegment(sp[4], sp[1])
    end
    if left_of_line_segment(forward_seg, p)
        return distance_to_line_containing_segment(forward_seg, p)
    elseif left_of_line_segment(backward_seg, p)
        return distance_to_line_containing_segment(backward_seg, p)
    else
        return 0.0
    end
end

"""
    rupture_metrics(rup::Rupture, p, need=(:rrup,:rjb,:rx,:ry0,:ry,:repi,:rhyp))
        -> (rrup, rjb, rx, ry0, ry, repi, rhyp)

Compute the requested source-to-site distance metrics for `rup` and point/site `p`
in a single pass. The surface-projected rupture corners and the dip — the
operations duplicated between Rjb and Ry0 — are computed once. Only the metrics
named in `need` are evaluated; the rest are returned as `NaN`. Each computed value
is identical to its standalone function ([`rupture_distance`](@ref),
[`joyner_boore_distance`](@ref), [`strike_distance`](@ref),
[`strike_parallel_distance`](@ref), [`strike_centred_distance`](@ref)).
"""
function rupture_metrics(rup::Rupture{T}, p::Point{T},
                         need = (:rrup, :rjb, :rx, :ry0, :ry, :repi, :rhyp)) where {T<:Real}
    nan = T(NaN)
    rrup = (:rrup in need) ? rupture_distance(rup, p)         : nan
    rx   = (:rx   in need) ? strike_distance(rup, p)          : nan
    ry   = (:ry   in need) ? strike_centred_distance(rup, p)  : nan
    repi = (:repi in need) ? epicentral_distance(rup, p)      : nan
    rhyp = (:rhyp in need) ? hypocentral_distance(rup, p)     : nan
    rjb = nan; ry0 = nan
    if (:rjb in need) || (:ry0 in need)
        δ  = dip(rup)
        pts = rup.points
        # shared by Rjb and Ry0; a stack NTuple (no per-rupture Vector allocation)
        sp = (surface_point(pts[1]), surface_point(pts[2]), surface_point(pts[3]), surface_point(pts[4]))
        if :rjb in need
            rjb = (δ == 90.0) ? distance_to_line_segment(LineSegment(sp[1], sp[2]), p) :
                                rupture_distance(sp[1], sp[2], sp[3], sp[4], Point(p.x, p.y))
        end
        if :ry0 in need
            θ = (δ == 90.0) ? strike(rup) : zero(T)
            ry0 = _strike_parallel_from_surface(sp, p, δ, θ)
        end
    end
    return (rrup = rrup, rjb = rjb, rx = rx, ry0 = ry0, ry = ry, repi = repi, rhyp = rhyp)
end

rupture_metrics(rup::Rupture{T}, site::Site{T}, need = (:rrup, :rjb, :rx, :ry0, :ry, :repi, :rhyp)) where {T<:Real} =
    rupture_metrics(rup, site.position, need)


"""
    rupture_metrics(segments::AbstractVector{<:Rupture}, p, need=(:rrup,:rjb))

Metrics for a **multi-segment** rupture (a vector of planar `Rupture` segments),
by sweeping over the segments.

WELL-DEFINED across segments — taken as the minimum over segments (closest
distance to *any* segment):
  - `:rrup`, `:rjb`.

NOT YET DEFINED for multi-segment ruptures — returned as `NaN`:
  - `:rx`, `:ry0`, `:ry` — along/across-strike coordinates that require a
    generalised coordinate system (GC2-style) spanning all segments, *not* a
    per-segment reduction. There is no single strike for a kinked rupture.
  - `:repi`, `:rhyp` — defined relative to a single rupture hypocentre/epicentre,
    but each segment carries its own; the convention for the rupture-level
    hypocentre is undecided.

OPEN DESIGN QUESTION (revisit before wiring a multi-segment GMM): define a
generalised along/across-strike coordinate for kinked ruptures (Rx/Ry/Ry0) and a
rupture-level hypocentre (Repi/Rhyp). Until then, request only `:rrup`/`:rjb`.
"""
function rupture_metrics(segments::AbstractVector{<:Rupture{T}}, p::Point{T},
                         need = (:rrup, :rjb)) where {T<:Real}
    nan = T(NaN)
    rrup = (:rrup in need) ? minimum(rupture_distance(seg, p)      for seg in segments) : nan
    rjb  = (:rjb  in need) ? minimum(joyner_boore_distance(seg, p) for seg in segments) : nan
    # rx / ry0 / ry / repi / rhyp left as NaN — see the docstring's open question.
    return (rrup = rrup, rjb = rjb, rx = nan, ry0 = nan, ry = nan, repi = nan, rhyp = nan)
end

rupture_metrics(segments::AbstractVector{<:Rupture{T}}, site::Site{T}, need = (:rrup, :rjb)) where {T<:Real} =
    rupture_metrics(segments, site.position, need)
