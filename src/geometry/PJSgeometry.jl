

"""
        Geometry

Geometry module representing basic geometric constructs used for hazard calculations.
"""
module Geometry

export Vector2D,
        Vector3D,
        modulus,
        dot,
        cross,
        Point,
        +,
        -,
        describe,
        scale,
        distance,
        squared_distance,
        surface_distance,
        point_at_cartesian_offset,
        point_at_distance_and_azimuth,
        surface_point,
        dot,
        cross,
        LineSegment,
        distance_to_line_segment,
        distance_to_line_containing_segment,
        left_of_line_segment,
        intersection,
        Polygon,
        min_distance_to_polygon,
        max_distance_to_polygon,
        Triangle,
        distance_to_point,
        closest_point_on_triangle,
        clip_polygon,
        subdivide_polygon_quadrants,
        compute_area_and_centroid,
        point_in_polygon


include("PJSvector.jl")
include("PJSpoint.jl")
include("PJSlineSegment.jl")
include("PJSpolygon.jl")
include("PJStriangle.jl")

include("PJSpolygonops.jl")

# include("PJSfaultCoordTransformation.jl")

end
