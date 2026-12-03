
"""
    Polygon{T<:Real}

Struct to represent a polygon as a Vector of Points
Note that this is effectively just a wrapper around a vector
"""
struct Polygon{T<:Real}
    points::Vector{Point{T}}
end

Polygon() = Polygon{Float64}(Vector{Point{Float64}}())


"""
    min_distance_to_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real

Minimum distance from a Point to a Polygon
"""
function min_distance_to_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real
    # first check whether the point is inside the polygon
    # return 1 if point inside, -1 if point on edge, 0 if point outside
    # both of the first cases correspond to having zero distance to the polygon
    if point_in_polygon(p, poly) != 0
        return 0.0
    else
        # construct line segments from the polygon and find the shortest distance to these line segments
        d = Inf

        num_points = length(poly.points)
        for i in 1:num_points
            p1 = poly.points[i]
            if i == num_points
                p2 = poly.points[1]
            else
                p2 = poly.points[i+1]
            end
            s = LineSegment(p1, p2)
            dis = distance_to_line_segment(s, p)
            d = ( dis < d ) ? dis : d
        end
        return d
    end
end


"""
    max_distance_to_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real

Maximum distance from a Point to a Polygon
"""
function max_distance_to_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real
    # this is simply the maximum distance to any point (as any line segment must move closer to the test point)
    d = 0.0
    for q in poly.points
        dis = distance(p, q)
        d = ( dis > d ) ? dis : d
    end
    return d
end


# function min_angle_to_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real
#     # compute the angles to each point
#     num_points = length(poly.points)
#     θi = zeros(num_points)
#     for (i, q) in enumerate(poly.points)
#         Δy = q.y - p.y
#         Δx = q.x - p.x
#         θi[i] = atan( Δy, Δx )
#     end
#     return minimum(θi)
# end
#
#
# function max_angle_to_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real
#     # compute the angles to each point
#     num_points = length(poly.points)
#     θi = zeros(num_points)
#     for (i, q) in enumerate(poly.points)
#         Δy = q.y - p.y
#         Δx = q.x - p.x
#         θi[i] = atan( Δy, Δx )
#     end
#     return maximum(θi)
# end
#
#
# function angular_bounds_for_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real
#     # compute the angles to each point
#     num_points = length(poly.points)
#     θi = zeros(num_points)
#     for (i, q) in enumerate(poly.points)
#         Δy = q.y - p.y
#         Δx = q.x - p.x
#         θi[i] = atan( Δy, Δx )
#     end
#
#     θ_min = minimum(θi)
#     θ_max = maximum(θi)
#
#     Δθ1 = θ_max - θ_min
#     Δθ2 = 2π - Δθ1
#
#     if Δθ1 < Δθ2
#         return θ_min, θ_max, Δθ1
#     else
#         return θ_max, θ_min, Δθ2
#     end
# end
#
#
# function angular_bounds_for_multipolygon(p::Point{T}, polygons::Vector{Polygon{T}}) where T<:Real
#     # check if this is redundant
#     if length(polygons) == 1
#         return angular_bounds_for_polygon(p, polygons[1])
#     else
#         # compute the angles to each point
#         θi = Vector{typeof(p.x)}()
#         for (j, ply) in enumerate(polygons)
#             for (i, q) in enumerate(ply.points)
#                 Δy = q.y - p.y
#                 Δx = q.x - p.x
#                 push!(θi, atan( Δy, Δx ))
#             end
#         end
#
#         θ_min = minimum(θi)
#         θ_max = maximum(θi)
#
#         Δθ1 = θ_max - θ_min
#         Δθ2 = 2π - Δθ1
#
#         if Δθ1 < Δθ2
#             return θ_min, θ_max, Δθ1
#         else
#             return θ_max, θ_min, Δθ2
#         end
#     end
# end
