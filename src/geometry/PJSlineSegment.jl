
using LinearAlgebra

"""
    LineSegment{T<:Real}

Custom type representing a line segment connecting two points
"""
struct LineSegment{T<:Real}
    p1::Point{T}
    p2::Point{T}
end


"""
    distance_to_line_segment(seg::LineSegment{T}, p::Point{T}) where T<:Real

Function either finds the distance from (x0,y0) to its projection onto
the segment (x1,y1)-(x2,y2) if it exists, or otherwise finds the
distance to the closer of (x1,y1) and (x2,y2)
"""
function distance_to_line_segment(seg::LineSegment{T}, p::Point{T}) where T<:Real
    if dot(seg.p1-seg.p2, p-seg.p2)*dot(seg.p2-seg.p1, p-seg.p1) >= 0.0
        # perpendicular distance = |(p2-p1) x (p-p1)| / |p2-p1| (twice the triangle
        # area over the base) — the direct cross product, no 3x3 matrix/det allocation
        cross = (seg.p2.x - seg.p1.x)*(p.y - seg.p1.y) - (seg.p2.y - seg.p1.y)*(p.x - seg.p1.x)
        d = abs(cross) / modulus(seg.p1 - seg.p2)
    else
        d_as = modulus(seg.p1-p)
        d_bs = modulus(seg.p2-p)
        d = min(d_as, d_bs)
    end
    return d
end

"""
	distance_to_line_containing_segment(seg::LineSegment{T}, p::Point{T}) where T<:Real

Distance to the line that includes a given line segment
"""
function distance_to_line_containing_segment(seg::LineSegment{T}, p::Point{T}) where T<:Real
	if seg.p2.x == seg.p1.x
		return abs(p.x - seg.p1.x)
	else
		slope = (seg.p2.y - seg.p1.y) / (seg.p2.x - seg.p1.x)
		inter = seg.p1.y - slope*seg.p1.x
		a = -slope
		b = 1.0
		c = -inter
		d = abs(a*p.x + b*p.y + c) / sqrt(a^2 + b^2)
		return d
	end
end

# seg = LineSegment(Point(0.0,0.0), Point(1.0,1.0))
# p = Point(-2.0,2.0)
# distance_to_line_containing_segment(seg, p)

"""
	left_of_line_segment(seg::LineSegment{T}, p::Point{T}) where T<:Real

Determine whether the point p is 'left of' the line segment. Looking from point 1
to point 2 of the line segment, is the point p on the left?
"""
function left_of_line_segment(seg::LineSegment{T}, p::Point{T}) where T<:Real
    double_signed_area = (seg.p2.x - seg.p1.x)*(p.y - seg.p1.y) - (seg.p2.y - seg.p1.y)*(p.x - seg.p1.x)
	return ( double_signed_area >= 0.0 ) ? true : false
end


# """
# 	intersection(seg1::LineSegment{T}, seg2::LineSegment{T}) where T<:Real
#
# Intersection between two `LineSegment` instances. Returns true and the intersection point if an intersection is found. Returns false and a null point otherwise.
# """
# function intersection(seg1::LineSegment{T}, seg2::LineSegment{T}) where T<:Real
# 	Δs1 = seg1.p2 - seg1.p1
# 	Δs2 = seg2.p1 - seg2.p2
# 	A = [ Δs1.x Δs2.x; Δs1.y Δs2.y ]
# 	if det(A) != 0.0
# 		Δs1s2 = seg2.p1 - seg1.p1
# 		b = [ Δs1s2.x, Δs1s2.y ]
# 		x = A \ b
# 		s = x[1]
# 		t = x[2]
# 		if s >= 0 && s <= 1.0 && t >= 0.0 && t <= 1.0
# 			ip = scale(seg1.p1, 1.0-s) + scale(seg1.p2, s)
# 			return true, ip
# 		else
# 			return false, Point(NaN, NaN, NaN)
# 		end
# 	else # segments are colinear, will either be zero or infinite interesections (for overlapping segments)
#
# 	denom
#
# 	end
# end


function parametric_intersection(seg1::LineSegment{T}, seg2::LineSegment{T}) where {T<:Real}
    # parametric intersection of two line segments
    p1 = seg1.p1
    p2 = seg1.p2
    q1 = seg2.p1
    q2 = seg2.p2

    denom = (p2.x - p1.x)*(q1.y - q2.y) - (p2.y - p1.y)*(q1.x - q2.x)
    numerS = (q1.x - q2.x)*(p1.y - q1.y) - (q1.y - q2.y)*(p1.x - q1.x)
    numerT = (p1.x - q1.x)*(p2.y - p1.y) - (p1.y - q1.y)*(p2.x - p1.x)

    if denom != 0
        s = numerS / denom
        t = numerT / denom
        return (s, t)
    else
        return (Inf, Inf)
    end
end

function intersects(seg1::LineSegment{T}, seg2::LineSegment{T}) where {T<:Real}
    s, t = parametric_intersection(seg1, seg2)
    if s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0
        return true
    else
        return false
    end
end


"""
	intersection(seg1::LineSegment{T}, seg2::LineSegment{T}) where T<:Real

Intersection between two `LineSegment` instances. Returns true and the intersection point if an intersection is found. Returns false and a null point otherwise.
"""
function intersection(seg1::LineSegment{T}, seg2::LineSegment{T}) where {T<:Real}
    s, t = parametric_intersection(seg1, seg2)
    if isfinite(s) && isfinite(t)
        if s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0
            # there is a unique intersection point
            ip = seg1.p1 + scale(seg1.p2-seg1.p1, s)
            return true, ip
        else
            return false, Point(NaN, NaN, NaN)
        end
    else
        # segments are parallel (or collinear) — check for collinear overlap
        # project seg2 endpoints onto seg1's parameterisation
        d = seg1.p2 - seg1.p1
        len_sq = d.x^2 + d.y^2
        if len_sq == zero(T)
            # seg1 is degenerate (a point)
            return false, Point(NaN, NaN, NaN)
        end
        # check collinearity: seg2.p1 must lie on the line through seg1
        v = seg2.p1 - seg1.p1
        cross_val = d.x * v.y - d.y * v.x
        if abs(cross_val) > eps(T) * sqrt(len_sq) * T(100)
            # parallel but not collinear
            return false, Point(NaN, NaN, NaN)
        end
        # parameter values of seg2 endpoints on seg1
        s1 = (d.x * (seg2.p1.x - seg1.p1.x) + d.y * (seg2.p1.y - seg1.p1.y)) / len_sq
        s2 = (d.x * (seg2.p2.x - seg1.p1.x) + d.y * (seg2.p2.y - seg1.p1.y)) / len_sq
        s_lo = max(min(s1, s2), zero(T))
        s_hi = min(max(s1, s2), one(T))
        if s_lo <= s_hi
            # overlap exists — return midpoint of overlapping region
            s_mid = (s_lo + s_hi) / 2
            ip = seg1.p1 + scale(d, s_mid)
            return true, ip
        else
            return false, Point(NaN, NaN, NaN)
        end
    end
end
