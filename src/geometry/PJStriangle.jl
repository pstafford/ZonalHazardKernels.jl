
"""
    Triangle{T<:Real}

Triangle represented by three `Point` values.
"""
struct Triangle{T<:Real}
    p1::Point{T}
    p2::Point{T}
    p3::Point{T}
end

Triangle() = Triangle(Point(), Point(), Point())


# Closest point to `p` on the segment [a, b] (clamped to the endpoints).
@inline function _closest_point_on_segment(a::Point{T}, b::Point{T}, p::Point{T}) where T<:Real
    ab = b - a
    denom = dot(ab, ab)
    t = denom > zero(T) ? clamp(dot(p - a, ab) / denom, zero(T), one(T)) : zero(T)
    return a + scale(ab, t)
end


"""
    closest_point_on_triangle(tri::Triangle{T}, p::Point{T}) where T<:Real

The point on triangle `tri` (interior and edges) closest to `p`, in 3D. Uses no
trigonometric functions and a single square root (verbose but efficient), based
on David Eberly, "Distance Between Point and Triangle in 3D", Geometric Tools,
LLC (1999): www.geometrictools.com/Documentation/DistancePoint3Triangle3.pdf.
[`distance_to_point`](@ref) is the distance to this closest point.
"""
function closest_point_on_triangle(tri::Triangle{T}, p::Point{T}) where T<:Real
    # define the vector connecting the site and p1: p-p1
    D = Point(p.x-tri.p1.x, p.y-tri.p1.y, p.z-tri.p1.z)
    # D = p - tri.p1
    # define edge vectors p2-p1
    E1 = Point(tri.p2.x-tri.p1.x, tri.p2.y-tri.p1.y, tri.p2.z-tri.p1.z)
    # E1 = tri.p2 - tri.p1
    # define edge p3-p1
    E2 = Point(tri.p3.x-tri.p1.x, tri.p3.y-tri.p1.y, tri.p3.z-tri.p1.z)
    # E2 = tri.p3 - tri.p1


    # compute a series of dot products
    a11 = dot(E1, E1)
    a12 = dot(E1, E2)
    a22 = dot(E2, E2)
    b1 = -dot(D, E1)
    b2 = -dot(D, E2)

    det = a11 * a22 - a12 * a12

    # Degenerate (collinear / zero-area) triangle — e.g. the surface projection
    # of a vertical rupture. The interior region-0 branch would divide by det≈0,
    # so fall back to the nearest point among the three edges.
    if det <= eps(T) * max(a11, a22)
        c1 = _closest_point_on_segment(tri.p1, tri.p2, p)
        c2 = _closest_point_on_segment(tri.p2, tri.p3, p)
        c3 = _closest_point_on_segment(tri.p3, tri.p1, p)
        d1 = dot(p - c1, p - c1)
        d2 = dot(p - c2, p - c2)
        d3 = dot(p - c3, p - c3)
        return d1 <= d2 ? (d1 <= d3 ? c1 : c3) : (d2 <= d3 ? c2 : c3)
    end

    t0 = a12 * b2 - a22 * b1
    t1 = a12 * b1 - a11 * b2

    if (t0 + t1) <= det
        if t0 < 0.0
            if t1 < 0.0 #region 4
                if b1 < 0.0
                    t1 = 0.0
                    if -b1 >= a11 #
                        t0 = 1.0
                    else
                        t0 = -b1 / a11
                    end
                else
                    t0 = 0.0
                    if b2 >= 0.0
                        t1 = 0.0
                    else
                        if -b2 >= a22
                            t1 = 1.0
                        else
                            t1 = -b2 / a22
                        end
                    end
                end #of region 4
            else
                # region 3
                t0 = 0.0
                if b2 >= 0.0
                    t1 = 0.0
                else
                    if -b2 >= a22
                        t1 = 1.0
                    else
                        t1 = -b2 / a22
                    end
                end
            end #of region 3
        elseif t1 < 0.0 # region 5
            t1 = 0.0
            if b1 >= 0.0
                t0 = 0.0
            elseif -b1 >= a11
                t0 = 1.0
            else
                t0 = -b1 / a11
            end # end of region 5
        else # region 0 interior
            invDet = 1.0 / det
            t0 *= invDet
            t1 *= invDet
        end # end of region 0
    else
        if t0 < 0.0 # region 2
            tmp0 = a12 + b1
            tmp1 = a22 + b2
            if tmp1 > tmp0 # minimum on edge t0+t1=1
                numer = tmp1 - tmp0
                denom = a11 - 2.0*a12 + a22
                if numer >= denom
                    t0 = 1.0
                    t1 = 0.0
                else
                    t0 = numer/denom
                    t1 = 1.0 - t0
                end
            else # minimum on edge t0=0
                t0 = 0.0
                if tmp1 <= 0.0
                    t1 = 1.0
                elseif b2 >= 0.0
                    t1 = 0.0
                else
                    t1 = -b2 / a22
                end
            end #of region 2
        elseif t1 < 0.0 # region 6
            tmp0 = a12 + b2
            tmp1 = a11 + b1
            if tmp1 > tmp0
                numer = tmp1 - tmp0
                denom = a11 - 2.0*a12 + a22
                if numer >= denom
                    t1 = 1.0
                    t0 = 0.0
                else
                    t1 = numer / denom
                    t0 = 1.0 - t1
                end
            else
                t1 = 0.0
                if tmp1 <= 0.0
                    t0 = 1.0
                elseif b1 >= 0.0
                    t0 = 0.0
                else
                    t0 = -b1 / a11
                end
            end #end region 6
        else # region 1
            numer = a22 + b2 - a12 - b1
            if numer <= 0.0
                t0 = 0.0
                t1 = 1.0
            else
                denom = a11 - 2.0*a12 + a22
                if numer >= denom
                    t0 = 1.0
                    t1 = 0.0
                else
                    t0 = numer / denom
                    t1 = 1.0 - t0
                end
            end
        end #of region 1
    end

    # closest point
    return tri.p1 + scale(E1, t0) + scale(E2, t1)
end


"""
    distance_to_point(tri::Triangle, p::Point) -> Real

Shortest distance from point `p` to triangle `tri`.
"""
function distance_to_point(tri::Triangle{T}, p::Point{T}) where T<:Real
    cp = closest_point_on_triangle(tri, p)
    D = p - cp
    sqrDistance = dot(D, D)
    # account for numerical round-off error
    sqrDistance = ( sqrDistance < 0.0 ) ? 0.0 : sqrDistance
    return sqrt(sqrDistance)
end
