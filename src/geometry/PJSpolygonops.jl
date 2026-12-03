# Polygon operations: boolean clipping (GeometryOps), point-in-polygon
# (in-house ray-cast), area/centroid (shoelace), and plotting (Makie).
#
# Replaces the former Clipper.jl wrapper. The package only ever used Clipper for
# polygon INTERSECTION (cell ∩ source-polygon in area-source discretisation) and
# for point_in_polygon; both are provided here without the C++ FFI dependency.
# GeometryOps matches Clipper on these operations (validated in the geo-prototype
# clipper_vs_geometryops.jl) and is faster in the package's small-polygon regime.

import GeometryOps as GO
import GeoInterface as GI
# Plotting is via Makie (CairoMakie for static output). Import selectively so
# Makie's exported `Point` does not clash with this package's `Point` type.


# ── GeoInterface bridge ─────────────────────────────────────────────────────────

# Signed area of an (open or closed) ring of (x,y) tuples; >0 ⇒ counter-clockwise.
function _signed_area(ring)
    n = length(ring)
    s = 0.0
    @inbounds for i in 1:n
        x1, y1 = ring[i]
        x2, y2 = ring[i % n + 1]
        s += x1 * y2 - x2 * y1
    end
    return s / 2
end

# A `Polygon` as a closed GeoInterface polygon (single exterior ring), normalised
# to counter-clockwise winding. GeometryOps follows the OGC convention (CCW
# exterior rings) and returns an empty intersection for clockwise input, whereas
# the package builds polygons in either orientation (Clipper's even–odd fill was
# orientation-agnostic). Normalising here keeps clipping orientation-independent.
function _gi_polygon(poly::Polygon)
    pts = poly.points
    ring = [(p.x, p.y) for p in pts]
    if _signed_area(ring) < 0
        reverse!(ring)             # force counter-clockwise
    end
    if !isempty(ring) && (ring[end][1] != ring[1][1] || ring[end][2] != ring[1][2])
        push!(ring, ring[1])       # close the ring
    end
    return GI.Polygon([GI.LinearRing(ring)])
end

# Exterior ring of a GeoInterface polygon back to an (unclosed) `Polygon{T}`,
# matching the package convention that `Polygon.points` is not explicitly closed.
function _polygon_from_gi(geom, ::Type{T}) where {T<:Real}
    ring = GI.getexterior(geom)
    np = GI.npoint(ring)
    pts = Vector{Point{T}}(undef, 0)
    sizehint!(pts, np)
    for i in 1:np
        pt = GI.getpoint(ring, i)
        push!(pts, Point(T(GI.x(pt)), T(GI.y(pt))))
    end
    if length(pts) > 1 && pts[end].x == pts[1].x && pts[end].y == pts[1].y
        pop!(pts)              # drop the duplicate closing vertex
    end
    return Polygon(pts)
end


"""
    clip_polygon(subject::Polygon{T}, clips) -> Vector{Polygon{T}}

Intersect `subject` with each polygon in `clips` (e.g. an area source's
`polygons`) and return all resulting pieces. A single intersection may split
into several polygons (e.g. a bar across a U-shape); each piece is returned
separately. Degenerate (≈zero-area) edge-touch results are dropped.

This is the in-house replacement for the former Clipper
`ClipTypeIntersection` path used by area-source discretisation; for disjoint
source polygons the union of per-clip intersections equals the union-clip result.
"""
# Is the (unclosed) ring convex? (all turns the same sign, ignoring collinear)
function _is_convex(pts::Vector{Point{T}}) where {T<:Real}
    n = length(pts)
    n < 3 && return false
    sign = 0
    @inbounds for i in 1:n
        a = pts[i]
        b = pts[i % n + 1]
        c = pts[(i + 1) % n + 1]
        cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
        if cross > 1e-12
            sign < 0 && return false
            sign = 1
        elseif cross < -1e-12
            sign > 0 && return false
            sign = -1
        end
    end
    return true
end

# Intersection of segment p1→p2 with the infinite line through a→b.
@inline function _line_intersect(p1::Point{T}, p2::Point{T}, a::Point{T}, b::Point{T}) where {T<:Real}
    r1 = (b.x - a.x) * (p1.y - a.y) - (b.y - a.y) * (p1.x - a.x)
    r2 = (b.x - a.x) * (p2.y - a.y) - (b.y - a.y) * (p2.x - a.x)
    t = r1 / (r1 - r2)
    return Point(p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y))
end

# Sutherland–Hodgman clip of `subject` (any simple polygon) by the convex,
# counter-clockwise `clip` ring. Exact and area-conserving; returns one polygon.
function _clip_convex(subject::Vector{Point{T}}, clip::Vector{Point{T}}) where {T<:Real}
    out = subject
    nc = length(clip)
    @inbounds for i in 1:nc
        isempty(out) && break
        a = clip[i]
        b = clip[i % nc + 1]
        inp = out
        out = Point{T}[]
        m = length(inp)
        for j in 1:m
            cur = inp[j]
            prv = inp[j == 1 ? m : j - 1]
            cur_in = (b.x - a.x) * (cur.y - a.y) - (b.y - a.y) * (cur.x - a.x) >= 0   # left of a→b
            prv_in = (b.x - a.x) * (prv.y - a.y) - (b.y - a.y) * (prv.x - a.x) >= 0
            if cur_in
                prv_in || push!(out, _line_intersect(prv, cur, a, b))
                push!(out, cur)
            elseif prv_in
                push!(out, _line_intersect(prv, cur, a, b))
            end
        end
    end
    return out
end

function clip_polygon(subject::Polygon{T}, clips::AbstractVector{<:Polygon}) where {T<:Real}
    out = Polygon{T}[]
    isempty(subject.points) && return out
    gs = nothing
    for clip in clips
        isempty(clip.points) && continue
        if _is_convex(clip.points)
            # exact Sutherland–Hodgman against the convex source (area-conserving;
            # GeometryOps loses area on thin polar-sector cells with arc vertices)
            ring = [p for p in clip.points]
            _signed_area([(p.x, p.y) for p in ring]) < 0 && reverse!(ring)   # CCW
            q = _clip_convex(subject.points, ring)
            length(q) >= 3 || continue
            area, _ = compute_area_and_centroid(q)
            area > 1e-12 || continue
            push!(out, Polygon(q))
        else
            # non-convex clip can split the subject into several pieces — use the
            # robust GeometryOps boolean engine
            gs === nothing && (gs = _gi_polygon(subject))
            pieces = GO.intersection(gs, _gi_polygon(clip); target = GI.PolygonTrait())
            for geom in pieces
                poly = _polygon_from_gi(geom, T)
                length(poly.points) >= 3 || continue
                area, _ = compute_area_and_centroid(poly)
                area > 1e-9 || continue       # drop slivers / edge-touch artefacts
                push!(out, poly)
            end
        end
    end
    return out
end


# ── polygon splitting (half-plane clipping) ──────────────────────────────────────
#
# Sutherland–Hodgman clipping of a polygon by a single half-plane is exact for any
# simple polygon and conserves area when complementary half-planes are combined.
# This is used to subdivide a cell into quadrants about an interior point — a case
# where polygon-INTERSECTION engines (Clipper, GeometryOps) are fragile, because
# the clip polygons share a vertex at that interior point with edges radiating out.

# Clip `pts` (a polygon vertex list) to the half-plane { p : n·p <= d }.
function _clip_halfplane(pts::Vector{Point{T}}, nx::T, ny::T, d::T) where {T<:Real}
    n = length(pts)
    out = Point{T}[]
    n == 0 && return out
    @inbounds for i in 1:n
        cur = pts[i]
        prv = pts[i == 1 ? n : i - 1]
        dc = nx * cur.x + ny * cur.y - d
        dp = nx * prv.x + ny * prv.y - d
        cur_in = dc <= 0
        prv_in = dp <= 0
        if cur_in
            if !prv_in
                t = dp / (dp - dc)
                push!(out, Point(prv.x + t * (cur.x - prv.x), prv.y + t * (cur.y - prv.y)))
            end
            push!(out, cur)
        elseif prv_in
            t = dp / (dp - dc)
            push!(out, Point(prv.x + t * (cur.x - prv.x), prv.y + t * (cur.y - prv.y)))
        end
    end
    return out
end

"""
    subdivide_polygon_quadrants(poly::Polygon{T}, ux, uy) -> Vector{Polygon{T}}

Split `poly` into (up to) four pieces by two perpendicular lines with axis
direction `(ux, uy)` and its perpendicular. Each cut is placed at the midpoint of
the vertices' projected extent along that axis, so the cut always crosses the cell
and the split yields at least two pieces (the area-centroid can lie outside a
non-convex cell, which would leave a centroid cut from dividing it). Exact and
area-conserving (Sutherland–Hodgman half-plane clipping), and robust for the
shared-interior-vertex case where polygon-intersection engines drop pieces.
Empty/degenerate pieces are omitted.
"""
function subdivide_polygon_quadrants(poly::Polygon{T}, ux::T, uy::T) where {T<:Real}
    vx, vy = -uy, ux                       # perpendicular axis
    pts = poly.points
    # place each cut at the midpoint of the vertices' projected extent
    umin = umax = ux * pts[1].x + uy * pts[1].y
    vmin = vmax = vx * pts[1].x + vy * pts[1].y
    @inbounds for p in pts
        up = ux * p.x + uy * p.y
        vp = vx * p.x + vy * p.y
        up < umin && (umin = up); up > umax && (umax = up)
        vp < vmin && (vmin = vp); vp > vmax && (vmax = vp)
    end
    du = (umin + umax) / 2
    dv = (vmin + vmax) / 2
    out = Polygon{T}[]
    for (su, sv) in ((1, 1), (1, -1), (-1, 1), (-1, -1))
        # su=+1 keeps u·p ≤ du; su=-1 keeps u·p ≥ du (i.e. -u·p ≤ -du)
        q = _clip_halfplane(pts, T(su) * ux, T(su) * uy, T(su) * du)
        isempty(q) && continue
        q = _clip_halfplane(q, T(sv) * vx, T(sv) * vy, T(sv) * dv)
        length(q) >= 3 || continue
        area, _ = compute_area_and_centroid(q)
        area > 1e-12 || continue
        push!(out, Polygon(q))
    end
    return out
end


# ── area & centroid (shoelace; not a Clipper operation) ──────────────────────────

"""
    compute_area_and_centroid(poly::Vector{Point{T}}) where T<:Real

Computes the area and centroid for a given polygon represented by a vector of Point{T} instances
"""
function compute_area_and_centroid(poly::Vector{Point{T}}) where T<:Real
    doubleArea = 0.0
    centroidX = 0.0
    centroidY = 0.0

    # take the last point of the polygon
    lastPoint = poly[end]
    px = lastPoint.x
    py = lastPoint.y

    for cp in poly
        # coordinates of current point
        cx = cp.x
        cy = cp.y
        # common term crossing x & y values of current and previous point
        cross = px*cy - cx*py
        # compute the increments to the area and centroid
        doubleArea += cross
        centroidX += (cx+px)*cross
        centroidY += (cy+py)*cross
        # update the previous points to be the current points for the next loop
        px = cx
        py = cy
    end

    # The centroid sums carry the sign of the orientation, so they must be divided by
    # the SIGNED area: dividing by |area| reflects the centroid of a clockwise polygon
    # through the origin.
    area = abs(doubleArea) / 2.0
    cenX = centroidX / (3.0 * doubleArea)
    cenY = centroidY / (3.0 * doubleArea)
    centroid = Point(cenX, cenY)

    return (area, centroid)
end


"""
    compute_area_and_centroid(poly::Polygon{T}) where T<:Real

Computes the area and centroid for a given polygon represented by a Polygon instances
"""
function compute_area_and_centroid(poly::Polygon{T}) where T<:Real
    return compute_area_and_centroid(poly.points)
end


"""
    compute_area_and_centroid(polys::Vector{Polygon{T}}) where T<:Real

Computes the area and centroid for a vector of polygons represented by `Polygon` instances
"""
function compute_area_and_centroid(polys::Vector{Polygon{T}}) where T<:Real
    cum_area = 0.0
    ai = Vector{T}()
    cxi = Vector{T}()
    cyi = Vector{T}()

    for poly in polys
        area_i, centroid_i = compute_area_and_centroid(poly)
        cum_area += area_i
        push!(ai, area_i)
        push!(cxi, centroid_i.x)
        push!(cyi, centroid_i.y)
    end
    ave_x = sum( ai.*cxi ) / cum_area
    ave_y = sum( ai.*cyi ) / cum_area

    return cum_area, Point(ave_x, ave_y)
end


# ── point in polygon (in-house ray-cast, tri-state) ──────────────────────────────

# Is (px,py) on segment A→B? (collinear within tolerance and inside its bbox)
@inline function _on_segment(px, py, ax, ay, bx, by)
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    abs(cross) > 1e-12 && return false
    minx, maxx = ax < bx ? (ax, bx) : (bx, ax)
    miny, maxy = ay < by ? (ay, by) : (by, ay)
    return (px >= minx - 1e-12) && (px <= maxx + 1e-12) &&
           (py >= miny - 1e-12) && (py <= maxy + 1e-12)
end

"""
    point_in_polygon(p::Point{T}, poly::Vector{Point{T}}) where T<:Real

Test whether the Point{T} `p` is contained within the polygon `Vector{Point{T}}`.

Returns:
- `1` if the point is inside the polygon
- `0` if the point is outside the polygon
- `-1` if the point is on the edge of the polygon

In-house even–odd ray-cast (the former Clipper-backed implementation re-scaled the
whole polygon to integers on every query).
"""
function point_in_polygon(p::Point{T}, poly::Vector{Point{T}}) where T<:Real
    x = p.x; y = p.y
    n = length(poly)
    n < 3 && return 0
    # boundary check first (preserves the tri-state -1)
    @inbounds for i in 1:n
        j = i == 1 ? n : i - 1
        if _on_segment(x, y, poly[j].x, poly[j].y, poly[i].x, poly[i].y)
            return -1
        end
    end
    inside = false
    j = n
    @inbounds for i in 1:n
        xi = poly[i].x; yi = poly[i].y
        xj = poly[j].x; yj = poly[j].y
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            inside = !inside
        end
        j = i
    end
    return inside ? 1 : 0
end


"""
    point_in_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real

Test whether the Point{T} `p` is contained within the `Polygon{T}`.

Returns `1` (inside), `0` (outside) or `-1` (on an edge).
"""
function point_in_polygon(p::Point{T}, poly::Polygon{T}) where T<:Real
    return point_in_polygon(p, poly.points)
end
