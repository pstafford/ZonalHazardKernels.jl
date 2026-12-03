# ──────────────────────────────────────────────────────────────────────────────
# Factorised-kernel hazard for distributed seismicity
#
# For area/gridded sources with permeable boundaries in a laterally uniform crust,
# the unit-rate hazard contributed by an epicentral cell depends only on the cell's
# position RELATIVE to the site, on the magnitude, and on the kinematic regime
# (depth, strike, dip, rake, hypocentre position, scaling relation) and GMM. So:
#
#   λ_s(x) = Σ_src Σ_q ν[src, q] · H_s[x, src, q]
#   H_s[x, src, q] = Σ_j W_s[j, src] · K[x, q, slot(j)]
#   K[x, q, j]   = Σ_{scenarios in (j, q)} w · P(ln IM > ln x | μ, σ)
#
# - `KernelMesh`: a site-centred polar mesh in RELATIVE coordinates (cells j).
# - `KernelGeometry`: every virtual-rupture scenario of every (cell, magnitude-bin),
#   placed relative to a reference site at the origin. GMM- and site-independent.
# - `HazardKernel`: K for one (GMM, period, IM levels). Site-independent.
# - `site_projection_*`: W_s, the overlap (km²) of each mesh cell, translated to a
#   site, with each source region (zone polygon or raster cell). Site-specific, sparse.
# - `collapse_kernel`: H_s = W_sᵀ K, a dense (n_x × n_src·n_q) matrix.
# - Hazard for any number of rate realisations is one GEMM: Λ = H_s · V, with
#   V[(q-1)·n_src + src, k] the rate of events in bin q of source region src
#   (per km² for rasters, see `site_projection_raster`).
#
# Rates never enter K or W, so b, Mmax, a, zonation and GP draws only change V.
# ──────────────────────────────────────────────────────────────────────────────

using LinearAlgebra
using SparseArrays

using ..GroundMotionModels: RuptureScenarios, build_scenarios, compute_motions!, gmm_inputs, GroundMotionModel

"""
    KernelMesh(; r_max=300.0, dr0=1.0, growth=1.15, dr_max=10.0, arc_max=10.0,
               min_ntheta=8, ntheta_fixed=0, n_sub_r=1, n_sub_theta=1)

Site-centred polar mesh in relative coordinates (km). Ring widths grow geometrically
from `dr0` by `growth` up to `dr_max`, out to `r_max`. Each ring is split into
`nθ = max(min_ntheta, ceil(2π r_mid / min(arc_max, ring width)))` equal sectors, so
cells are roughly square near the site and at most `arc_max` wide far away.
With `ntheta_fixed > 0` every ring has that many sectors (a log-polar mesh when
`dr_max` is large); use a multiple of 4 so that the `:mirror` symmetry of
[`build_kernel_geometry`](@ref) maps sectors exactly onto each other.

Each cell carries `n_sub_r × n_sub_theta` sub-epicentres (area centroids of equal
sub-sectors) with area-fraction weights.
"""
struct KernelMesh{T<:Real}
    r_edges::Vector{T}
    ntheta::Vector{Int}          # sectors per ring
    ring_first::Vector{Int}      # index of the first cell of each ring
    ring::Vector{Int}            # cell -> ring
    sector::Vector{Int}          # cell -> sector within ring
    area::Vector{T}              # cell area (km²)
    sub_off::Vector{Int}         # sub-epicentres of cell j: sub_off[j]:sub_off[j+1]-1
    sub_x::Vector{T}
    sub_y::Vector{T}
    sub_w::Vector{T}             # area fraction (sums to 1 per cell)
    r_max::T
end

function KernelMesh(; r_max::Real = 300.0, dr0::Real = 1.0, growth::Real = 1.15,
                    dr_max::Real = 10.0, arc_max::Real = 10.0, min_ntheta::Int = 8,
                    ntheta_fixed::Int = 0, n_sub_r::Int = 1, n_sub_theta::Int = 1)
    T = Float64
    edges = T[0.0]
    dr = T(dr0)
    while edges[end] < r_max
        push!(edges, min(edges[end] + dr, T(r_max)))
        dr = min(dr * growth, T(dr_max))
    end
    # avoid a sliver last ring
    if length(edges) > 2 && edges[end] - edges[end-1] < 0.25 * (edges[end-1] - edges[end-2])
        deleteat!(edges, length(edges) - 1)
    end
    nr = length(edges) - 1
    ntheta = Vector{Int}(undef, nr); ring_first = Vector{Int}(undef, nr)
    ring = Int[]; sector = Int[]; area = T[]
    sub_off = Int[1]; sub_x = T[]; sub_y = T[]; sub_w = T[]
    for i in 1:nr
        r1, r2 = edges[i], edges[i+1]
        w = r2 - r1; rmid = (r1 + r2) / 2
        nθ = ntheta_fixed > 0 ? ntheta_fixed : max(min_ntheta, ceil(Int, 2π * rmid / min(T(arc_max), w)))
        ntheta[i] = nθ; ring_first[i] = length(ring) + 1
        Δθ = 2π / nθ
        for k in 1:nθ
            θ1 = (k - 1) * Δθ
            push!(ring, i); push!(sector, k)
            a = Δθ / 2 * (r2^2 - r1^2)
            push!(area, a)
            for ir in 1:n_sub_r, it in 1:n_sub_theta
                s1 = r1 + (ir - 1) * w / n_sub_r; s2 = r1 + ir * w / n_sub_r
                t1 = θ1 + (it - 1) * Δθ / n_sub_theta; δt = Δθ / n_sub_theta
                rc, tc = _sector_centroid(s1, s2, t1, δt)
                push!(sub_x, rc * cos(tc)); push!(sub_y, rc * sin(tc))
                push!(sub_w, (δt / 2 * (s2^2 - s1^2)) / a)
            end
            push!(sub_off, length(sub_x) + 1)
        end
    end
    return KernelMesh{T}(edges, ntheta, ring_first, ring, sector, area,
                         sub_off, sub_x, sub_y, sub_w, T(r_max))
end

# area centroid (radius, angle) of the annular sector [r1, r2] × [θ1, θ1 + Δθ]
function _sector_centroid(r1, r2, θ1, Δθ)
    rbar = (2 / 3) * (r2^3 - r1^3) / (r2^2 - r1^2)
    rc = rbar * sin(Δθ / 2) / (Δθ / 2)
    return rc, θ1 + Δθ / 2
end

n_cells(m::KernelMesh) = length(m.ring)
n_rings(m::KernelMesh) = length(m.ntheta)

"""
    mesh_cell_polygon(mesh, j, x0, y0) -> Polygon

Polygon of cell `j` translated to a site at (x0, y0); arcs are subdivided at ≤ 5°.
"""
function mesh_cell_polygon(mesh::KernelMesh{T}, j::Int, x0::Real, y0::Real) where {T}
    i = mesh.ring[j]; r1, r2 = mesh.r_edges[i], mesh.r_edges[i+1]
    Δθ = 2π / mesh.ntheta[i]; θ1 = (mesh.sector[j] - 1) * Δθ; θ2 = θ1 + Δθ
    na = max(1, ceil(Int, Δθ / deg2rad(5.0)))
    pts = Point{T}[]
    for k in 0:na
        θ = θ1 + k * Δθ / na; push!(pts, Point(T(x0 + r2 * cos(θ)), T(y0 + r2 * sin(θ)), zero(T)))
    end
    if r1 > 0
        for k in na:-1:0
            θ = θ1 + k * Δθ / na; push!(pts, Point(T(x0 + r1 * cos(θ)), T(y0 + r1 * sin(θ)), zero(T)))
        end
    else
        push!(pts, Point(T(x0), T(y0), zero(T)))
    end
    return Polygon(pts)
end

"""
    KernelGeometry

All virtual-rupture scenarios of a kinematic regime on a `KernelMesh`, relative to a
reference site at the origin. Scenario block `(slot, q)` is
`off[(slot-1)*n_q + q] : off[(slot-1)*n_q + q + 1] - 1`; its weights sum to one
(unit rate, so a cell's rate multiplies them).

`slot(j)` maps mesh cells to geometry slots:
- `:none`: every cell has its own slot (exact for any regime);
- `:isotropic`: one slot per ring, computed at the ring's first sector. Exact only in
  the continuum limit of a uniform strike distribution (the discrete strike
  quadrature is not rotation invariant); the error is a quadrature error;
- `:mirror`: for vertical ruptures with a single strike direction and a hypocentre
  distribution symmetric along strike, the kernel is invariant under reflection
  across the strike line and across its normal. Cells whose sub-epicentre sets map
  onto each other under these reflections share a slot (exact).
"""
struct KernelGeometry{T<:Real}
    mesh::KernelMesh{T}
    m_edges::Vector{T}
    m_nodes::Vector{T}
    slot::Vector{Int}
    n_slots::Int
    scen::RuptureScenarios{T}
    w::Vector{T}
    off::Vector{Int}
    ref_site::Site{T}
    symmetry::Symbol
end

n_mags(g::KernelGeometry) = length(g.m_nodes)

const _DEFAULT_KERNEL_INPUTS = (distances = (:rrup, :rjb), site = (), rupture = (:mag,))

"""
    build_kernel_geometry(mesh, regime::AreaSource, m_edges; symmetry=:none,
        inputs=(distances=(:rrup,:rjb), site=(), rupture=(:mag,)),
        ref_site=Site(), n_z=3, n_θ=5, n_δ=2, n_xθ=3, n_yδ=2, n_rake=5,
        r_far=Inf, far_n_xθ=1, far_n_yδ=1, r_aniso=100.0, n_θ_far=72) -> KernelGeometry

Enumerate the virtual ruptures of the kinematic `regime` (an `AreaSource` used only
for its depth/strike/dip/rake/hypocentre distributions and scaling relation; its
polygons and MFD rate are ignored) at every sub-epicentre of every geometry slot and
at every magnitude-bin midpoint of `m_edges`, using the same rupture generator and
quadrature as `enumerate_area_scenarios`. `inputs` lists the GMM predictors to
retain (use `merge_inputs(gmms...)` for GMMs needing more than the defaults).

Slots whose representative cell lies beyond `r_far` (km, outer ring edge) use
`far_n_xθ × far_n_yδ` hypocentre-position nodes instead of `n_xθ × n_yδ`: at large
distance the hypocentre position barely changes the site distance, so fewer nodes
suffice; `r_far = Inf` disables this.

`symmetry = :hybrid` (for a single-strike regime, e.g. strike 0 used as the base of a
zone strike pmf, see [`rotate_projection`](@ref)): cells of rings starting inside
`r_aniso` km keep their own slot (exact anisotropic kernel); every ring beyond is one
slot whose kernel is the strike average, enumerated at the ring's first cell with
`n_θ_far` equally spaced strikes θ₀ + k·360°/n_θ_far (periodic trapezoid rule; exactly
 the θ-mean of the anisotropic kernel when n_θ_far equals the ring sector count).
Beyond `r_aniso` the kernel is therefore isotropic whatever the zone's strike pmf.
"""
function build_kernel_geometry(mesh::KernelMesh{T}, regime::AreaSource{T}, m_edges::AbstractVector;
        symmetry::Symbol = :none, inputs = _DEFAULT_KERNEL_INPUTS, ref_site::Site{T} = Site(),
        n_z::Int = 3, n_θ::Int = 5, n_δ::Int = 2, n_xθ::Int = 3, n_yδ::Int = 2,
        n_rake::Int = 5, r_far::Real = Inf, far_n_xθ::Int = 1, far_n_yδ::Int = 1,
        r_aniso::Real = 100.0, n_θ_far::Int = 72) where {T<:Real}
    symmetry in (:none, :isotropic, :mirror, :hybrid) ||
        throw(ArgumentError("symmetry must be :none, :isotropic, :mirror or :hybrid"))
    me = T.(collect(m_edges)); issorted(me) || throw(ArgumentError("m_edges must be sorted"))
    mq = T[(me[i] + me[i+1]) / 2 for i in 1:length(me)-1]; nq = length(mq)
    quad0 = setup_source_quadrature(regime; n_m = 1, n_z = n_z, n_θ = n_θ, n_δ = n_δ, n_xθ = n_xθ, n_yδ = n_yδ)
    quad = SourceQuadrature{T}(mq, ones(T, nq), quad0.z_nodes, quad0.z_weights,
        quad0.θ_nodes, quad0.θ_weights, quad0.δ_nodes, quad0.δ_weights,
        quad0.xθ_nodes, quad0.xθ_weights, quad0.yδ_nodes, quad0.yδ_weights)
    qf = setup_source_quadrature(regime; n_m = 1, n_z = n_z, n_θ = n_θ, n_δ = n_δ, n_xθ = far_n_xθ, n_yδ = far_n_yδ)
    quad_far = SourceQuadrature{T}(mq, ones(T, nq), quad0.z_nodes, quad0.z_weights,
        quad0.θ_nodes, quad0.θ_weights, quad0.δ_nodes, quad0.δ_weights,
        qf.xθ_nodes, qf.xθ_weights, qf.yδ_nodes, qf.yδ_weights)
    rake_nodes, rake_weights = _rake_nodes_weights(regime.rakeDist, n_rake)
    λmin = regime.magFreqDist.λmin

    nc = n_cells(mesh)
    if symmetry === :none
        slot = collect(1:nc); slot_cells = collect(1:nc)
    elseif symmetry === :isotropic
        sup = Distributions.support(regime.strikeDist)
        (sup.ub - sup.lb) >= 359.0 || @warn "symmetry = :isotropic with a strike distribution narrower than 360°"
        slot = copy(mesh.ring); slot_cells = copy(mesh.ring_first)
    elseif symmetry === :hybrid
        sup = Distributions.support(regime.strikeDist)
        (sup.ub - sup.lb) < 0.01 || throw(ArgumentError("symmetry = :hybrid requires a single strike"))
        slot, slot_cells = _hybrid_slots(mesh, r_aniso)
    else
        slot, slot_cells = _mirror_slots(mesh, regime)
    end
    ns = length(slot_cells)
    # strike-averaged quadratures for the isotropic (outer) slots of :hybrid
    iso_slot = falses(ns)
    if symmetry === :hybrid
        for is in 1:ns; iso_slot[is] = mesh.r_edges[mesh.ring[slot_cells[is]]] >= r_aniso; end
    end
    θ0 = Distributions.mean(regime.strikeDist)
    θn = T[mod(θ0 + (k - 1) * 360 / n_θ_far, 360) for k in 1:n_θ_far]; θw = fill(T(1 / n_θ_far), n_θ_far)
    _iso(q) = SourceQuadrature{T}(q.m_nodes, q.m_weights, q.z_nodes, q.z_weights, θn, θw,
        q.δ_nodes, q.δ_weights, q.xθ_nodes, q.xθ_weights, q.yδ_nodes, q.yδ_weights)
    quad_iso, quad_far_iso = _iso(quad), _iso(quad_far)

    # enumerate per slot (threaded), then concatenate in slot order
    parts = Vector{Any}(undef, ns)
    Threads.@threads for is in 1:ns
        j = slot_cells[is]
        far = mesh.r_edges[mesh.ring[j]+1] > r_far
        qd = iso_slot[is] ? (far ? quad_far_iso : quad_iso) : (far ? quad_far : quad)
        rups = Rupture{T}[]; ws = T[]; cnt = zeros(Int, nq)
        for q in 1:nq
            n0 = length(ws)
            for p in mesh.sub_off[j]:mesh.sub_off[j+1]-1
                c = Point(mesh.sub_x[p], mesh.sub_y[p], zero(T)); wp = mesh.sub_w[p]
                _visit_cell_magnitude_scenarios(q, c, regime, qd, rake_nodes, rake_weights) do rup, w
                    push!(rups, rup); push!(ws, wp * w / λmin)
                end
            end
            cnt[q] = length(ws) - n0
        end
        parts[is] = (build_scenarios(rups, ref_site, inputs), ws, cnt)
    end
    off = Vector{Int}(undef, ns * nq + 1); off[1] = 1
    for is in 1:ns, q in 1:nq
        k = (is - 1) * nq + q
        off[k+1] = off[k] + parts[is][3][q]
    end
    scen = _vcat_scenarios([p[1] for p in parts])
    w = reduce(vcat, [p[2] for p in parts])
    return KernelGeometry{T}(mesh, me, mq, slot, ns, scen, w, off, ref_site, symmetry)
end

# Mirror-symmetry slots: in the frame of the strike axis (package strike θ is an
# azimuth clockwise from +y, so the strike direction is (sin θ, cos θ)), a vertical
# rupture set with a single strike and a symmetric along-strike hypocentre
# distribution is invariant under (u, v) -> (±u, ±v). Two cells share a slot when
# the folded sub-epicentre sets coincide (to 1e-6 km).
function _mirror_slots(mesh::KernelMesh{T}, regime::AreaSource) where {T}
    dsup = Distributions.support(regime.dipDist)
    (dsup.ub - dsup.lb) < 0.01 && abs(Distributions.mean(regime.dipDist) - 90) < 0.01 ||
        throw(ArgumentError("symmetry = :mirror requires vertical ruptures (dip = 90°)"))
    ssup = Distributions.support(regime.strikeDist)
    (ssup.ub - ssup.lb) < 0.01 ||
        throw(ArgumentError("symmetry = :mirror requires a single strike"))
    θs = Distributions.mean(regime.strikeDist)
    eu = (sind(θs), cosd(θs)); ev = (cosd(θs), -sind(θs))
    nc = n_cells(mesh)
    key(j) = begin
        pts = Tuple{Int,Int}[]
        for p in mesh.sub_off[j]:mesh.sub_off[j+1]-1
            x, y = mesh.sub_x[p], mesh.sub_y[p]
            u = abs(x * eu[1] + y * eu[2]); v = abs(x * ev[1] + y * ev[2])
            push!(pts, (round(Int, u * 1e6), round(Int, v * 1e6)))
        end
        (mesh.ring[j], Tuple(sort(pts)))
    end
    d = Dict{Any,Int}(); slot = Vector{Int}(undef, nc); slot_cells = Int[]
    for j in 1:nc
        k = key(j)
        s = get(d, k, 0)
        if s == 0
            push!(slot_cells, j); s = length(slot_cells); d[k] = s
        end
        slot[j] = s
    end
    return slot, slot_cells
end

# Hybrid slots: own slot for every cell of rings starting inside r_aniso, then one
# slot per ring beyond.
function _hybrid_slots(mesh::KernelMesh, r_aniso::Real)
    nc = n_cells(mesh); slot = Vector{Int}(undef, nc); slot_cells = Int[]
    ringslot = Dict{Int,Int}()
    for j in 1:nc
        i = mesh.ring[j]
        if mesh.r_edges[i] < r_aniso
            push!(slot_cells, j); slot[j] = length(slot_cells)
        else
            s = get(ringslot, i, 0)
            if s == 0
                push!(slot_cells, j); s = length(slot_cells); ringslot[i] = s
            end
            slot[j] = s
        end
    end
    return slot, slot_cells
end

function _vcat_scenarios(v::Vector)
    s1 = v[1]
    cat(f) = reduce(vcat, [getfield(s, f) for s in v])
    return RuptureScenarios(s1.vs30, s1.z1p0, s1.z2p5, s1.region, s1.measured,
        cat(:mag), cat(:rrup), cat(:rjb), cat(:rx), cat(:ry0), cat(:ry),
        cat(:ztor), cat(:zhyp), cat(:width), cat(:dip), cat(:rake))
end

"""
    HazardKernel

`K[x, q, slot]`: unit-rate exceedance rate at IM level `imvalues[x]` from magnitude
bin `q` of geometry slot `slot`, for one GMM and period.
"""
struct HazardKernel{T<:Real}
    K::Array{T,3}
    imvalues::Vector{T}
    period::T
    geom::KernelGeometry{T}
end

"""
    build_kernel(geom, gmm, period, imvalues; truncation=NoTruncation, threaded=true)

Evaluate `gmm` once on every stored scenario and accumulate the unit-rate kernel.
"""
function build_kernel(geom::KernelGeometry{T}, gmm::GroundMotionModel, period::Real,
                      imvalues::AbstractVector; truncation::EpsilonTruncation = NoTruncation,
                      threaded::Bool = Threads.nthreads() > 1) where {T<:Real}
    n = length(geom.w); nq = n_mags(geom); nx = length(imvalues)
    lnIM = Vector{T}(undef, n); σ = Vector{T}(undef, n)
    compute_motions!(lnIM, σ, gmm, period, geom.scen, geom.ref_site)
    log_im = log.(T.(imvalues))
    K = zeros(T, nx, nq, geom.n_slots)
    blk(k) = begin
        a, b = geom.off[k], geom.off[k+1] - 1
        is = (k - 1) ÷ nq + 1; q = (k - 1) % nq + 1
        b >= a && accumulate_hazard!(view(K, :, q, is), log_im, view(lnIM, a:b), view(σ, a:b),
                                     view(geom.w, a:b), truncation)
    end
    if threaded
        Threads.@threads for k in 1:geom.n_slots * nq; blk(k); end
    else
        for k in 1:geom.n_slots * nq; blk(k); end
    end
    return HazardKernel{T}(K, T.(collect(imvalues)), T(period), geom)
end

# ── site projection ───────────────────────────────────────────────────────────

_bbox(poly::Polygon) = (minimum(p.x for p in poly.points), maximum(p.x for p in poly.points),
                        minimum(p.y for p in poly.points), maximum(p.y for p in poly.points))
_overlap(a, b) = a[1] <= b[2] && b[1] <= a[2] && a[3] <= b[4] && b[3] <= a[4]

function _cell_overlap_area(cell::Polygon{T}, region::Vector{Polygon{T}}) where {T}
    a = zero(T)
    for piece in clip_polygon(cell, region)
        ar, _ = compute_area_and_centroid(piece); a += abs(ar)
    end
    return a
end

# Convex pieces of mesh cell j at the site (x0, y0): one trapezoid per arc chord
# (a triangle when the inner radius is zero), counter-clockwise.
function _cell_trapezoids(mesh::KernelMesh{T}, j::Int, x0::Real, y0::Real) where {T}
    i = mesh.ring[j]; r1, r2 = mesh.r_edges[i], mesh.r_edges[i+1]
    Δθ = 2π / mesh.ntheta[i]; θ1 = (mesh.sector[j] - 1) * Δθ
    na = max(1, ceil(Int, Δθ / deg2rad(5.0)))
    P(r, θ) = Point(T(x0 + r * cos(θ)), T(y0 + r * sin(θ)), zero(T))
    out = Vector{Vector{Point{T}}}(undef, na)
    for k in 1:na
        ta = θ1 + (k - 1) * Δθ / na; tb = θ1 + k * Δθ / na
        out[k] = r1 > 0 ? [P(r1, ta), P(r2, ta), P(r2, tb), P(r1, tb)] :
                          [Point(T(x0), T(y0), zero(T)), P(r2, ta), P(r2, tb)]
    end
    return out
end

# Exact area of (mesh cell j) ∩ (union of the region's polygons): Sutherland–Hodgman
# of each (possibly non-convex) region polygon against each convex trapezoid of the
# cell. Clipping against a convex window conserves area exactly (degenerate bridge
# edges between disjoint pieces contribute zero area), unlike the general boolean
# engine, which can drop area for non-convex polygons and thin cells. Region
# polygons are assumed not to overlap each other.
function _cell_region_area(mesh::KernelMesh{T}, j::Int, x0::Real, y0::Real,
                           region::AbstractVector{<:Polygon}) where {T}
    a = zero(T)
    for trap in _cell_trapezoids(mesh, j, x0, y0), P in region
        q = Geometry._clip_convex(P.points, trap)
        length(q) >= 3 && (a += abs(Geometry._signed_area([(p.x, p.y) for p in q])))
    end
    return a
end

"""
    site_projection_polygons(mesh, x0, y0, regions::Vector{Vector{Polygon}}) -> SparseMatrixCSC

`W[j, z]` = area (km²) of mesh cell `j` (translated to the site at (x0, y0)) inside
source region `z` (each region a vector of polygons, e.g. one zone). Cells beyond
`mesh.r_max` do not exist, so sources beyond the integration distance are excluded.
"""
function site_projection_polygons(mesh::KernelMesh{T}, x0::Real, y0::Real,
                                  regions::AbstractVector{<:AbstractVector{<:Polygon}}) where {T}
    nz = length(regions); nc = n_cells(mesh)
    rb = [reduce((a, b) -> (min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3]), max(a[4], b[4])),
                 _bbox.(r)) for r in regions]
    # region edges, for the fast inside/outside classification of cells no edge crosses
    edges = [[(P.points[i].x, P.points[i].y, P.points[mod1(i + 1, length(P.points))].x,
               P.points[mod1(i + 1, length(P.points))].y) for P in r for i in eachindex(P.points)]
             for r in regions]
    I = Int[]; J = Int[]; V = T[]
    lk = ReentrantLock()
    Threads.@threads for j in 1:nc
        cell = mesh_cell_polygon(mesh, j, x0, y0); cb = _bbox(cell)
        pad = 1e-6 * max(cb[2] - cb[1], cb[4] - cb[3])
        cbp = (cb[1] - pad, cb[2] + pad, cb[3] - pad, cb[4] + pad)
        for z in 1:nz
            _overlap(cb, rb[z]) || continue
            if any(e -> _segment_hits_box(e, cbp), edges[z])
                a = _cell_region_area(mesh, j, x0, y0, regions[z])
            else
                # no region edge crosses the cell's bounding box: the cell is wholly
                # inside or wholly outside; test one interior point
                i = mesh.ring[j]; rm = (mesh.r_edges[i] + mesh.r_edges[i+1]) / 2
                θm = (mesh.sector[j] - 0.5) * 2π / mesh.ntheta[i]
                c = Point(T(x0 + rm * cos(θm)), T(y0 + rm * sin(θm)), zero(T))
                # polygon (chord) area, consistent with the clipped cells: with a fixed
                # number of sectors per ring the cell polygons tile the plane exactly
                a = any(P -> point_in_polygon(c, P) != 0, regions[z]) ?
                    abs(compute_area_and_centroid(cell)[1]) : zero(T)
            end
            if a > 1e-9 * mesh.area[j]
                lock(lk) do
                    push!(I, j); push!(J, z); push!(V, a)
                end
            end
        end
    end
    return sparse(I, J, V, nc, nz)
end

# Liang–Barsky: does segment e = (x1, y1, x2, y2) intersect the box b = (xmin, xmax, ymin, ymax)?
function _segment_hits_box(e, b)
    x1, y1, x2, y2 = e
    (max(x1, x2) < b[1] || min(x1, x2) > b[2] || max(y1, y2) < b[3] || min(y1, y2) > b[4]) && return false
    dx = x2 - x1; dy = y2 - y1
    t0 = 0.0; t1 = 1.0
    for (p, q) in ((-dx, x1 - b[1]), (dx, b[2] - x1), (-dy, y1 - b[3]), (dy, b[4] - y1))
        if p == 0
            q < 0 && return false
        else
            r = q / p
            if p < 0
                r > t1 && return false
                r > t0 && (t0 = r)
            else
                r < t0 && return false
                r < t1 && (t1 = r)
            end
        end
    end
    return true
end

"""
    site_projection_raster(mesh, x0, y0, cx, cy, dx) -> SparseMatrixCSC

`W[j, c]` = area (km²) of mesh cell `j` (at the site (x0, y0)) inside the square
raster cell `c` (centre (cx[c], cy[c]), side `dx`). Raster rates must then be given
per km² (density). Assumes raster cells do not overlap.
"""
function site_projection_raster(mesh::KernelMesh{T}, x0::Real, y0::Real,
                                cx::AbstractVector, cy::AbstractVector, dx::Real) where {T}
    h = dx / 2
    near = findall(c -> hypot(cx[c] - x0, cy[c] - y0) <= mesh.r_max + h * sqrt(2), eachindex(cx))
    sq = [[Polygon([Point(T(cx[c] - h), T(cy[c] - h), zero(T)), Point(T(cx[c] + h), T(cy[c] - h), zero(T)),
                    Point(T(cx[c] + h), T(cy[c] + h), zero(T)), Point(T(cx[c] - h), T(cy[c] + h), zero(T))])]
          for c in near]
    Wn = site_projection_polygons(mesh, x0, y0, sq)
    Is, Js, Vs = findnz(Wn)
    return sparse(Is, near[Js], Vs, n_cells(mesh), length(cx))
end

# ── collapse and contraction ─────────────────────────────────────────────────

"""
    slot_projection(geom, W) -> A  (n_slots × n_src)

Aggregate a cell projection `W` (n_cells × n_src, km²) over the cells that share a
kernel slot: `A[s, src] = Σ_{j: slot(j) = s} W[j, src]`. Under `:isotropic` symmetry a
slot is a whole ring, so `A` is ~n_θ times smaller than `W`. `A` is returned dense
when it is more than 10% filled. Compute it once per site and pass it to
[`collapse_kernel`](@ref) for every kernel built on the same geometry slots (all GMM
branches, periods and kinematic nodes of a site).
"""
function slot_projection(geom::KernelGeometry{T}, W::AbstractMatrix) where {T}
    nc = n_cells(geom.mesh)
    size(W, 1) == nc || throw(DimensionMismatch("W rows must match mesh cells"))
    Ws = SparseMatrixCSC{T,Int}(sparse(W))
    A = geom.symmetry === :none ? Ws : sparse(geom.slot, 1:nc, ones(T, nc), geom.n_slots, nc) * Ws
    return nnz(A) > 0.1 * length(A) ? Matrix{T}(A) : A
end

"""
    collapse_kernel(kern, W) -> H::Matrix  (n_x × n_src·n_q)
    collapse_kernel(kerns::AbstractVector, W) -> Vector of H

`H[x, (q-1)·n_src + src] = Σ_j W[j, src] · K[x, q, slot(j)] = Σ_s A[s, src] · K[x, q, s]`
with `A = slot_projection(geom, W)`: one small product `K[:, q, :] · A` per magnitude
bin. `W` is either the cell projection (n_cells rows) or a precomputed `A`
(n_slots rows). The vector form computes `A` once for all kernels, which must share
geometry slots and magnitude bins, and runs the products in parallel.
"""
collapse_kernel(kern::HazardKernel, W::AbstractMatrix) = collapse_kernel([kern], W)[1]

function collapse_kernel(kerns::AbstractVector{<:HazardKernel{T}}, W::AbstractMatrix) where {T}
    isempty(kerns) && return Matrix{T}[]
    g = kerns[1].geom; nq = n_mags(g)
    for k in kerns
        (k.geom.slot == g.slot && size(k.K, 2) == nq) ||
            throw(ArgumentError("kernels must share geometry slots and magnitude bins"))
    end
    A = size(W, 1) == n_cells(g.mesh) ? slot_projection(g, W) : W
    size(A, 1) == g.n_slots || throw(DimensionMismatch("W must have n_cells or n_slots rows"))
    nsrc = size(A, 2)
    Hs = [zeros(T, length(k.imvalues), nsrc * nq) for k in kerns]
    # many slots (anisotropic kernels): skip the zero (slot block × source) parts of A
    blocks = A isa Matrix && size(A, 1) > 4 * _SLOT_BLOCK ? _slot_blocks(A) : nothing
    nblas = BLAS.get_num_threads(); BLAS.set_num_threads(1)     # many small products
    try
        Threads.@threads for t in 1:length(kerns) * nq
            ik = (t - 1) ÷ nq + 1; q = (t - 1) % nq + 1
            Hq = view(Hs[ik], :, (q-1)*nsrc+1:q*nsrc); Kq = view(kerns[ik].K, :, q, :)
            blocks === nothing ? _collapse_bin!(Hq, Kq, A) : _collapse_bin_blocked!(Hq, Kq, blocks)
        end
    finally
        BLAS.set_num_threads(nblas)
    end
    return Hs
end

_collapse_bin!(H, Kq, A::AbstractMatrix) = mul!(H, Kq, A)

# Row blocks of A with their nonzero columns, as dense sub-blocks (computed once per A).
const _SLOT_BLOCK = 1024
function _slot_blocks(A::Matrix{T}) where {T}
    out = Tuple{UnitRange{Int},Vector{Int},Matrix{T}}[]
    for r0 in 1:_SLOT_BLOCK:size(A, 1)
        rr = r0:min(r0 + _SLOT_BLOCK - 1, size(A, 1))
        cols = [c for c in axes(A, 2) if any(!iszero, view(A, rr, c))]
        isempty(cols) || push!(out, (rr, cols, A[rr, cols]))
    end
    return out
end
function _collapse_bin_blocked!(H, Kq, blocks)
    for (rr, cols, Ab) in blocks
        Hb = view(Kq, :, rr) * Ab
        @views H[:, cols] .+= Hb
    end
    return H
end
function _collapse_bin!(H, Kq, A::SparseMatrixCSC)
    rows = rowvals(A); vals = nonzeros(A); nx = size(Kq, 1)
    for src in axes(A, 2), p in nzrange(A, src)
        s = rows[p]; a = vals[p]
        @inbounds for x in 1:nx
            H[x, src] += a * Kq[x, s]
        end
    end
    return H
end

"""
    strip_kernel(kern) -> HazardKernel

The same kernel without its geometry's rupture table (`geom.scen`, `geom.w`), which
is only needed to build kernels. Collapse and hazard use only `K`, the slots and the
mesh, so stripping frees most of the geometry memory when many kernels are kept.
"""
function strip_kernel(k::HazardKernel{T}) where {T}
    g = k.geom; s = g.scen
    e = similar(s.mag, 0)
    s0 = RuptureScenarios(s.vs30, s.z1p0, s.z2p5, s.region, s.measured, e, e, e, e, e, e, e, e, e, e, e)
    g0 = KernelGeometry{T}(g.mesh, g.m_edges, g.m_nodes, g.slot, g.n_slots, s0, T[], [1], g.ref_site, g.symmetry)
    return HazardKernel{T}(k.K, k.imvalues, k.period, g0)
end

# ── zone-specific kinematics: strike pmfs and kernel mixtures ────────────────

"""
    rotate_projection(mesh, W, strikes, P; base_strike=0.0) -> W_eff (sparse)

Zone strike distributions with ONE single-strike kernel. Rotating the source by a
strike increment Δ (clockwise, degrees) is the same as shifting the site-relative
cells by Δ/(360°/n_θ) sectors, so a kernel built for `base_strike` serves every
strike on the sector grid:

`W_eff[:, src] = Σ_n P[src, n] · shift(W[:, src], strikes[n] − base_strike)`

`W` is the cell projection (n_cells × n_src), `strikes` the strike nodes (degrees),
`P` (n_src × n_strikes) each source's strike pmf (rows summing to 1). Every strike
increment must be a whole number of sectors in every ring (use `ntheta_fixed`).
Collapse `W_eff` with the `base_strike` kernel (`:none`, `:mirror` or `:hybrid`).
"""
function rotate_projection(mesh::KernelMesh{T}, W::AbstractMatrix, strikes::AbstractVector,
                           P::AbstractMatrix; base_strike::Real = 0.0) where {T}
    nc = n_cells(mesh); nsrc = size(W, 2)
    size(W, 1) == nc || throw(DimensionMismatch("W rows must match mesh cells"))
    size(P) == (nsrc, length(strikes)) || throw(DimensionMismatch("P must be n_src × n_strikes"))
    Ws = SparseMatrixCSC{T,Int}(sparse(W)); rows = rowvals(Ws); vals = nonzeros(Ws)
    # sector shift per (strike, ring)
    nr = length(mesh.ntheta)
    shift = Matrix{Int}(undef, length(strikes), nr)
    for (n, θ) in enumerate(strikes), i in 1:nr
        x = (θ - base_strike) / 360 * mesh.ntheta[i]
        abs(x - round(x)) < 1e-6 ||
            throw(ArgumentError("strike $θ is not a whole number of sectors in ring $i"))
        shift[n, i] = round(Int, x)
    end
    I = Int[]; J = Int[]; V = T[]
    for src in 1:nsrc, n in eachindex(strikes)
        p = P[src, n]; p == 0 && continue
        for k in nzrange(Ws, src)
            j = rows[k]; i = mesh.ring[j]; nθ = mesh.ntheta[i]
            jr = mesh.ring_first[i] + mod(mesh.sector[j] - 1 + shift[n, i], nθ)
            push!(I, jr); push!(J, src); push!(V, p * vals[k])
        end
    end
    return sparse(I, J, V, nc, nsrc)
end

"""
    mix_collapsed(Hs, Ω) -> H

Zone-specific mixtures of kinematic classes (depth distributions, mechanisms, dips,
scaling relations, ...). `Hs[e]` is the collapsed kernel of class `e`
(n_x × n_src·n_q, all for the same site, period and GMM; each may come from its own
projection, e.g. a rotated `W`), `Ω` (n_src × n_classes) each source's class
weights. `H[:, (q-1)·n_src + src] = Σ_e Ω[src, e] · Hs[e][:, (q-1)·n_src + src]`.
Because hazard is linear in the per-class rates, this is exact; a zone's
mechanism/depth weights thus enter after the (site-independent) kernels and the
(rate-independent) collapse, and cost one AXPY per class.
"""
function mix_collapsed(Hs::AbstractVector{<:AbstractMatrix{T}}, Ω::AbstractMatrix) where {T}
    ne = length(Hs); ne == size(Ω, 2) || throw(DimensionMismatch("Ω must have one column per class"))
    nsrc = size(Ω, 1); nx, ncol = size(Hs[1])
    ncol % nsrc == 0 || throw(DimensionMismatch("H columns must be n_src·n_q"))
    H = zeros(T, nx, ncol)
    for e in 1:ne
        size(Hs[e]) == (nx, ncol) || throw(DimensionMismatch("all H must have the same size"))
        for c in 1:ncol
            w = T(Ω[(c - 1) % nsrc + 1, e]); w == 0 && continue
            @views H[:, c] .+= w .* Hs[e][:, c]
        end
    end
    return H
end

# ── geometry-first collapse: distance histograms and GMM tables ─────────────

"""
    distance_nodes(r_hi=1000.0; du=0.01, r0=1.0) -> Vector

Distance nodes (km) equally spaced in `u = ln(r + r0)` with step `du`, from 0 to at
least `r_hi`. A fixed grid lets every kinematic class share one GMM table.
"""
function distance_nodes(r_hi::Real = 1000.0; du::Real = 0.01, r0::Real = 1.0)
    n = ceil(Int, (log(r_hi + r0) - log(r0)) / du) + 1
    return [r0 * exp((k - 1) * du) - r0 for k in 1:n]
end

"""
    DistanceHistogram

GMM-independent form of a [`KernelGeometry`](@ref) for GMMs whose only rupture
predictors are magnitude and one distance metric (`gmm_inputs(gmm)`). `P[q]`
(n_ρ × n_slots, sparse) holds, for magnitude bin `q` and slot `s`, the unit-rate
scenario weight carried by each distance node `ρ[k]`: each scenario's weight is split
between the two nodes bracketing its distance, linearly in `u = ln(r + r0)`.
"""
struct DistanceHistogram{T<:Real}
    geom::KernelGeometry{T}          # stripped: slots, mesh and magnitudes only
    metric::Symbol
    ρ::Vector{T}
    du::T
    r0::T
    P::Vector{SparseMatrixCSC{T,Int}}
end

"""
    distance_histogram(geom, metric=:rrup; ρ=distance_nodes(), du=0.01, r0=1.0) -> DistanceHistogram

Bin every stored scenario of `geom` by its `metric` distance (hat weights on the
nodes `ρ`, which must be equally spaced by `du` in `ln(r + r0)`). One pass over the
rupture table, no GMM evaluation. With it, every GMM kernel on this geometry is

`K_g[x, q, s] = Σ_k E_g[x, q, k] · P[q][k, s]`,  `E_g = gmm_table(dh, g, ...)`,

exact for a GMM linear in `u` between nodes (error O(du²) otherwise), and a site's
collapse can be done once for all GMMs: see [`collapse_geometry`](@ref).
"""
function distance_histogram(geom::KernelGeometry{T}, metric::Symbol = :rrup;
        du::Real = 0.01, r0::Real = 1.0, ρ::AbstractVector = distance_nodes(; du = du, r0 = r0)) where {T}
    rv = getfield(geom.scen, metric)
    length(rv) == length(geom.w) ||
        throw(ArgumentError("geometry has no stored $metric distances (build it with that input)"))
    ρv = T.(collect(ρ)); nρ = length(ρv); nq = n_mags(geom); ns = geom.n_slots
    u0 = log(T(r0))
    all(k -> abs(log(ρv[k] + r0) - u0 - (k - 1) * du) < 1e-8, 1:nρ) ||
        throw(ArgumentError("ρ must be equally spaced by du in ln(r + r0)"))
    rmax = isempty(rv) ? zero(T) : maximum(rv)
    rmax <= ρv[end] || throw(ArgumentError("a scenario distance ($rmax km) exceeds the last node"))
    blocks = Vector{Tuple{Vector{Int},Vector{T}}}(undef, ns * nq)
    Threads.@threads for b in 1:ns * nq
        acc = zeros(T, nρ); lo = nρ; hi = 1
        for i in geom.off[b]:geom.off[b+1]-1
            x = (log(rv[i] + r0) - u0) / du
            k = min(floor(Int, x), nρ - 2); t = x - k; w = geom.w[i]
            acc[k+1] += (1 - t) * w; acc[k+2] += t * w
            lo = min(lo, k + 1); hi = max(hi, k + 2)
        end
        idx = [k for k in lo:hi if acc[k] != 0]
        blocks[b] = (idx, acc[idx])
    end
    P = Vector{SparseMatrixCSC{T,Int}}(undef, nq)
    for q in 1:nq
        I = Int[]; J = Int[]; V = T[]
        for s in 1:ns
            idx, v = blocks[(s - 1) * nq + q]
            append!(I, idx); append!(J, fill(s, length(idx))); append!(V, v)
        end
        P[q] = sparse(I, J, V, nρ, ns)
    end
    g0 = strip_kernel(HazardKernel{T}(zeros(T, 0, 0, 0), T[], zero(T), geom)).geom
    return DistanceHistogram{T}(g0, metric, ρv, T(du), T(r0), P)
end

"""
    gmm_table(dh, gmm, period, imvalues; truncation=NoTruncation) -> E (n_x × n_q × n_ρ)

Exceedance probability of each IM level at every (magnitude-bin midpoint, distance
node) of `dh`: n_q · n_ρ GMM evaluations, independent of the geometry's size. `gmm`
must depend on the rupture only through magnitude and `dh.metric`.
"""
function gmm_table(dh::DistanceHistogram{T}, gmm::GroundMotionModel, period::Real,
                   imvalues::AbstractVector; truncation::EpsilonTruncation = NoTruncation) where {T}
    inp = gmm_inputs(gmm)
    (Tuple(inp.distances) == (dh.metric,) && all(==(:mag), inp.rupture)) ||
        throw(ArgumentError("gmm_table needs a GMM whose rupture inputs are magnitude and $(dh.metric) only; got $inp"))
    mq = dh.geom.m_nodes; nq = length(mq); nρ = length(dh.ρ); n = nq * nρ
    mag = T[mq[q] for k in 1:nρ for q in 1:nq]; r = T[dh.ρ[k] for k in 1:nρ for q in 1:nq]
    z = zeros(T, n); s0 = dh.geom.scen
    scen = RuptureScenarios(s0.vs30, s0.z1p0, s0.z2p5, s0.region, s0.measured, mag,
        dh.metric === :rrup ? r : z, dh.metric === :rjb ? r : z, z, z, z, z, z, z, z, z)
    lnIM = Vector{T}(undef, n); σ = Vector{T}(undef, n)
    compute_motions!(lnIM, σ, gmm, period, scen, dh.geom.ref_site)
    log_im = log.(T.(imvalues)); E = zeros(T, length(imvalues), nq, nρ); one1 = T[1]
    for k in 1:nρ, q in 1:nq
        i = (k - 1) * nq + q
        accumulate_hazard!(view(E, :, q, k), log_im, view(lnIM, i:i), view(σ, i:i), one1, truncation)
    end
    return E
end

"""
    kernel_from_table(dh, E, period, imvalues) -> HazardKernel

The slot kernel `K[:, q, :] = E[:, q, :] · P[q]` (for checks, or for code that wants a
`HazardKernel`). Building it this way costs no per-rupture GMM evaluations.
"""
function kernel_from_table(dh::DistanceHistogram{T}, E::AbstractArray{T,3}, period::Real,
                           imvalues::AbstractVector) where {T}
    nx, nq, _ = size(E); K = zeros(T, nx, nq, dh.geom.n_slots)
    Threads.@threads for q in 1:nq
        K[:, q, :] = view(E, :, q, :) * dh.P[q]
    end
    return HazardKernel{T}(K, T.(collect(imvalues)), T(period), dh.geom)
end

"""
    collapse_geometry(dh, W) -> D (n_ρ × n_src·n_q)

GMM-independent site collapse: `D[k, (q-1)·n_src + src] = Σ_s P[q][k, s] · A[s, src]`
with `A = slot_projection(geom, W)` (`W` may also be a precomputed `A`). `D` is the
distance distribution of each source's unit-rate scenarios at the site. Contract it
with each GMM's table using [`contract_gmm`](@ref).
"""
function collapse_geometry(dh::DistanceHistogram{T}, W::AbstractMatrix) where {T}
    g = dh.geom; nq = n_mags(g)
    A = size(W, 1) == n_cells(g.mesh) ? slot_projection(g, W) : W
    size(A, 1) == g.n_slots || throw(DimensionMismatch("W must have n_cells or n_slots rows"))
    nsrc = size(A, 2); D = zeros(T, length(dh.ρ), nsrc * nq)
    Threads.@threads for q in 1:nq
        D[:, (q-1)*nsrc+1:q*nsrc] = Matrix(dh.P[q] * A)
    end
    return D
end

"""
    contract_gmm(E, D) -> H (n_x × n_src·n_q)

`H[:, q block] = E[:, q, :] · D[:, q block]`: the collapsed kernel of one GMM, equal
to `collapse_kernel(kernel_from_table(dh, E, ...), W)` but costing n_x·n_ρ·n_src per
magnitude bin, whatever the number of slots.
"""
function contract_gmm(E::AbstractArray{T,3}, D::AbstractMatrix{T}) where {T}
    nx, nq, nρ = size(E); size(D, 1) == nρ || throw(DimensionMismatch("E and D distance nodes differ"))
    nsrc = size(D, 2) ÷ nq; H = zeros(T, nx, nsrc * nq)
    for q in 1:nq
        cols = (q-1)*nsrc+1:q*nsrc
        mul!(view(H, :, cols), view(E, :, q, :), view(D, :, cols))
    end
    return H
end

# ── streaming statistics over realisations ───────────────────────────────────

"""
    HazardStatistics(n_x; log10_min=-16, log10_max=1, nbins=17_000)

Streaming weighted mean and fractiles of hazard curves over any number of
realisations, without storing them: a weighted histogram of log10 λ per IM level
(bin width `(log10_max - log10_min)/nbins`, 0.001 by default, i.e. 0.23% in λ) plus
the weighted sum of λ. Feed batches with [`accumulate_statistics!`](@ref); read
results with [`hazard_mean`](@ref) and [`hazard_fractile`](@ref).
"""
mutable struct HazardStatistics{T<:Real}
    hist::Matrix{T}          # nbins × n_x
    sum::Vector{T}
    wtot::T
    lo::T
    hi::T
end
HazardStatistics(nx::Int; log10_min::Real = -16.0, log10_max::Real = 1.0, nbins::Int = 17_000) =
    HazardStatistics{Float64}(zeros(nbins, nx), zeros(nx), 0.0, Float64(log10_min), Float64(log10_max))

"""
    accumulate_statistics!(st, Λ, w) -> st

Add the curves in the columns of `Λ` (n_x × n) with weights `w` (length n). Threaded
over column chunks with per-thread histograms.
"""
function accumulate_statistics!(st::HazardStatistics{T}, Λ::AbstractMatrix, w::AbstractVector) where {T}
    nx, n = size(Λ)
    nx == length(st.sum) && n == length(w) || throw(DimensionMismatch("Λ is n_x × n and w has length n"))
    nb = size(st.hist, 1); scale = nb / (st.hi - st.lo)
    nt = min(Threads.nthreads(), max(1, n ÷ 256))
    parts = [(zeros(T, nb, nx), zeros(T, nx)) for _ in 1:nt]
    Threads.@threads for t in 1:nt
        h, s = parts[t]
        @inbounds for k in (t-1)*n÷nt+1:t*n÷nt
            wk = T(w[k])
            for i in 1:nx
                λ = Λ[i, k]
                s[i] += wk * λ
                b = λ > 0 ? unsafe_trunc(Int, clamp((log10(λ) - st.lo) * scale, 0.0, nb - 1.0)) + 1 : 1
                h[b, i] += wk
            end
        end
    end
    for (h, s) in parts
        st.hist .+= h; st.sum .+= s
    end
    st.wtot += sum(w)
    return st
end

"""Weighted mean curve of everything accumulated so far."""
hazard_mean(st::HazardStatistics) = st.sum ./ st.wtot

"""
    hazard_fractile(st, p) -> Vector (one value per IM level)

Weighted `p`-fractile of λ at each IM level, linearly interpolated in log10 λ within
the histogram bin.
"""
function hazard_fractile(st::HazardStatistics{T}, p::Real) where {T}
    nb, nx = size(st.hist); δ = (st.hi - st.lo) / nb
    out = Vector{T}(undef, nx)
    for i in 1:nx
        c = zero(T); target = p * st.wtot; b = nb; f = one(T)
        for j in 1:nb
            hj = st.hist[j, i]
            if c + hj >= target && hj > 0
                b = j; f = (target - c) / hj; break
            end
            c += hj
        end
        out[i] = exp10(st.lo + (b - 1 + f) * δ)
    end
    return out
end

"""
    kernel_hazard(H, V) -> Λ (n_x × n_realisations)

Exceedance-rate curves for every rate realisation in the columns of `V`
(`V[(q-1)·n_src + src, k]`). A single BLAS GEMM.
"""
kernel_hazard(H::AbstractMatrix, V::AbstractMatrix) = H * V
kernel_hazard(H::AbstractMatrix, v::AbstractVector) = H * v

"""
    gr_bin_rates(m_edges, N0, m0, b, mmax; mlo=-Inf, mhi=Inf) -> Vector

Annual rate in each magnitude bin of an untruncated-normalised Gutenberg–Richter
law with `N0` events at or above `m0`, truncated at `mmax`:
rate([m1, m2)) = N0·(10^(-b(m1-m0)) − 10^(-b(min(m2, mmax)-m0))). Only magnitudes in
[`mlo`, `mhi`) contribute (for bipartite populations); bins straddling `mlo`/`mhi`/`mmax`
are split exactly.
"""
function gr_bin_rates(m_edges::AbstractVector, N0::Real, m0::Real, b::Real, mmax::Real;
                      mlo::Real = -Inf, mhi::Real = Inf)
    nq = length(m_edges) - 1
    out = zeros(Float64, nq)
    top = min(mmax, mhi)
    for q in 1:nq
        a = max(m_edges[q], mlo); c = min(m_edges[q+1], top)
        c > a && (out[q] = N0 * (exp10(-b * (a - m0)) - exp10(-b * (c - m0))))
    end
    return out
end

"""
    combine_kernels(kernels, weights) -> HazardKernel

Weighted sum of kernels built on geometries with the same mesh, magnitude bins and
slot map. Hazard is linear in the kinematic mixture, so a discrete distribution of
depth, strike or scaling relation (one geometry per node) is the weighted sum of the
per-node kernels.
"""
function combine_kernels(kernels::AbstractVector{<:HazardKernel{T}}, weights::AbstractVector) where {T}
    length(kernels) == length(weights) || throw(DimensionMismatch("one weight per kernel"))
    k1 = kernels[1]
    for k in kernels[2:end]
        (k.geom.slot == k1.geom.slot && k.geom.m_edges == k1.geom.m_edges &&
         k.imvalues == k1.imvalues && k.period == k1.period) ||
            throw(ArgumentError("kernels must share mesh slots, magnitude bins, IM levels and period"))
    end
    K = zeros(T, size(k1.K))
    for (k, w) in zip(kernels, weights)
        K .+= T(w) .* k.K
    end
    return HazardKernel{T}(K, k1.imvalues, k1.period, k1.geom)
end
