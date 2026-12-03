# Factorised-kernel hazard (src/hazard/PJSkernelHazard.jl): small, fast checks.
using Test
using ZonalHazardKernels
using Distributions
using SparseArrays
using Random

const _SHA = ZonalHazardKernels

# stand-in GMM declaring rupture inputs (:mag, :rake), as Idriss (2014) does
struct _RakeInputGMM <: GroundMotionModel end
ZonalHazardKernels.gmm_inputs(::_RakeInputGMM) = (distances = (:rrup,), site = (:vs30,), rupture = (:mag, :rake))

@testset "Kernel hazard" begin
    half = 20.0
    zone = Polygon([Point(-half, -half, 0.0), Point(half, -half, 0.0), Point(half, half, 0.0), Point(-half, half, 0.0)])
    A = (2half)^2
    mmin, mmax, b, λ0 = 4.0, 6.0, 1.0, 0.05
    reg = AreaSource("k", GutenbergRichter(mmin, mmax, b, λ0), Uniform(5.0, 15.0), Uniform(-1e-6, 1e-6),
                     Uniform(90 - 1e-6, 90 + 1e-6), Uniform(-1e-6, 1e-6), Uniform(0.0, 1.0), Uniform(0.0, 1.0),
                     [zone], WellsCoppersmith1994())
    gmm = DouglasEtAl2024(nbranch = 3, branch = 2, metric = :rrup)
    ims = exp.(range(log(1e-3), log(1.0); length = 12))
    nm = 10
    medges = collect(range(mmin, mmax; length = nm + 1))
    bm = _SHA.HazardAnalysis._gr_bin_weights(GutenbergRichter(mmin, mmax, b, 1.0), nm)
    QK = (n_z = 2, n_θ = 1, n_δ = 1, n_xθ = 2, n_yδ = 2, n_rake = 1)

    @testset "mesh" begin
        m = KernelMesh(r_max = 60.0, dr0 = 2.0, growth = 1.3, dr_max = 8.0, ntheta_fixed = 16, n_sub_r = 2, n_sub_theta = 2)
        @test sum(m.area) ≈ π * 60.0^2
        @test all(length(m.sub_off) == n_cells(m) + 1)
        @test all(sum(m.sub_w[m.sub_off[j]:m.sub_off[j+1]-1]) ≈ 1 for j in 1:n_cells(m))
        # polygons tile the disc (arc discretisation makes them slightly smaller)
        @test sum(abs(compute_area_and_centroid(mesh_cell_polygon(m, j, 3.0, -2.0))[1]) for j in 1:n_cells(m)) ≈
              π * 60.0^2 rtol = 2e-3
    end

    mesh = KernelMesh(r_max = 60.0, dr0 = 2.0, growth = 1.3, dr_max = 8.0, ntheta_fixed = 16)
    geom = build_kernel_geometry(mesh, reg, medges; QK...)
    kern = build_kernel(geom, gmm, 0.0, ims)

    @testset "projection" begin
        W = site_projection_polygons(mesh, 5.0, 0.0, [[zone]])
        @test sum(W) ≈ A rtol = 1e-6                 # zone fully inside the 60 km disc
        # raster: 4 squares of 20 km tiling the zone
        cx = [-10.0, 10.0, -10.0, 10.0]; cy = [-10.0, -10.0, 10.0, 10.0]
        Wr = site_projection_raster(mesh, 5.0, 0.0, cx, cy, 20.0)
        @test vec(sum(Wr; dims = 1)) ≈ fill(400.0, 4) rtol = 1e-6
    end

    @testset "exact vs direct accumulation" begin
        quad0 = setup_source_quadrature(reg; n_m = 1, n_z = QK.n_z, n_θ = QK.n_θ, n_δ = QK.n_δ, n_xθ = QK.n_xθ, n_yδ = QK.n_yδ)
        quad = SourceQuadrature{Float64}(geom.m_nodes, ones(nm), quad0.z_nodes, quad0.z_weights, quad0.θ_nodes,
            quad0.θ_weights, quad0.δ_nodes, quad0.δ_weights, quad0.xθ_nodes, quad0.xθ_weights, quad0.yδ_nodes, quad0.yδ_weights)
        rk, rw = _SHA.HazardAnalysis._rake_nodes_weights(reg.rakeDist, 1)
        for (x0, y0) in ((0.0, 0.0), (30.0, 5.0))
            W = site_projection_polygons(mesh, x0, y0, [[zone]])
            λk = kernel_hazard(collapse_kernel(kern, W), λ0 .* bm ./ A)
            rups = Rupture{Float64}[]; bw = Float64[]; mb = Int[]
            Is, _, Vs = findnz(W)
            for (j, a) in zip(Is, Vs), q in 1:nm, p in mesh.sub_off[j]:mesh.sub_off[j+1]-1
                c = Point(x0 + mesh.sub_x[p], y0 + mesh.sub_y[p], 0.0)
                _SHA.HazardAnalysis._visit_cell_magnitude_scenarios(q, c, reg, quad, rk, rw) do rup, w
                    push!(rups, rup); push!(bw, a / A * mesh.sub_w[p] * w); push!(mb, q)
                end
            end
            site = Site(Point(x0, y0, 0.0), VelocityProfile([30.0], [760.0]))
            ref = compute_tree_hazard_from_scenarios(ims, 0.0, site, rups, bw, mb, nm, mmin, mmax,
                                                     [gmm], [b], [1.0]).curves[1].λ
            @test λk ≈ ref rtol = 1e-10
        end
    end

    @testset "mirror symmetry is exact" begin
        gmir = build_kernel_geometry(mesh, reg, medges; symmetry = :mirror, QK...)
        @test gmir.n_slots < geom.n_slots ÷ 3
        kmir = build_kernel(gmir, gmm, 0.0, ims)
        W = site_projection_polygons(mesh, 12.0, -7.0, [[zone]])
        v = λ0 .* bm ./ A
        @test kernel_hazard(collapse_kernel(kmir, W), v) ≈ kernel_hazard(collapse_kernel(kern, W), v) rtol = 1e-10
        regd = AreaSource("d", reg.magFreqDist, reg.depthDist, reg.strikeDist, Uniform(60.0, 60.0 + 1e-6),
                          reg.rakeDist, reg.hypoDepthDist, reg.hypoStrikeDist, [zone], WellsCoppersmith1994())
        @test_throws ArgumentError build_kernel_geometry(mesh, regd, medges; symmetry = :mirror, QK...)
    end

    @testset "multiple realisations = one GEMM" begin
        W = site_projection_polygons(mesh, 0.0, 0.0, [[zone]])
        H = collapse_kernel(kern, W)
        V = hcat((r .* λ0 .* bm ./ A for r in (0.5, 1.0, 2.0))...)
        Λ = kernel_hazard(H, V)
        @test Λ[:, 1] ≈ 0.5 .* Λ[:, 2] && Λ[:, 3] ≈ 2 .* Λ[:, 2]
    end

    @testset "gr_bin_rates" begin
        me = collect(4.0:0.1:7.1)
        r = gr_bin_rates(me, 2.0, 3.0, 1.0, 6.7)
        @test sum(r) ≈ 2.0 * (10^(-1.0) - 10^(-3.7))
        @test all(r[me[2:end] .> 6.7 + 1e-9] .== 0)
        # bipartite split at 4.5: the populations partition the bins
        r1 = gr_bin_rates(me, 2.0, 3.0, 1.0, 6.7; mhi = 4.5)
        r2 = gr_bin_rates(me, 2.0, 3.0, 1.0, 6.7; mlo = 4.5)
        @test r1 .+ r2 ≈ r
    end
end

@testset "Kernel projection fast path" begin
    # a non-convex zone; compare the fast classification against brute-force clipping
    P = Polygon([Point(-30.0, -20.0, 0.0), Point(40.0, -25.0, 0.0), Point(35.0, 30.0, 0.0),
                 Point(5.0, 2.0, 0.0), Point(-25.0, 35.0, 0.0)])
    Q = Polygon([Point(60.0, 30.0, 0.0), Point(90.0, 30.0, 0.0), Point(90.0, 60.0, 0.0)])   # inside r_max
    m = KernelMesh(r_max = 120.0, dr0 = 1.0, growth = 1.2, dr_max = 6.0, ntheta_fixed = 48)
    W = site_projection_polygons(m, 3.0, -4.0, [[P], [Q]])
    for (z, R) in enumerate((P, Q))
        # exact partition of the zone area over the cells (the general boolean clipper
        # loses ~0.1% here, at the cell containing P's reflex vertex)
        @test sum(W[:, z]) ≈ abs(compute_area_and_centroid(R)[1]) rtol = 1e-10
        # per cell: against a fine point-sampling estimate on a few boundary cells
        for j in findall(!iszero, W[:, z])[1:7:end]
            cell = mesh_cell_polygon(m, j, 3.0, -4.0)
            xs = [p.x for p in cell.points]; ys = [p.y for p in cell.points]
            n = 200; tot = 0; cnt = 0
            for x in range(minimum(xs), maximum(xs); length = n), y in range(minimum(ys), maximum(ys); length = n)
                q = Point(x, y, 0.0)
                point_in_polygon(q, cell) == 1 || continue
                tot += 1; cnt += point_in_polygon(q, R) == 1
            end
            @test W[j, z] ≈ abs(compute_area_and_centroid(cell)[1]) * cnt / tot rtol = 0.05 atol = 0.05
        end
    end
end

@testset "Kernel collapse and streaming statistics" begin
    # naive reference: H[x, (q-1)·n_src + src] = Σ_j W[j, src] K[x, q, slot(j)]
    function naive_collapse(kern, W)
        g = kern.geom; nq = n_mags(g); nsrc = size(W, 2)
        H = zeros(length(kern.imvalues), nsrc * nq)
        I, J, V = findnz(W)
        for (j, src, a) in zip(I, J, V), q in 1:nq
            H[:, (q - 1) * nsrc + src] .+= a .* kern.K[:, q, g.slot[j]]
        end
        return H
    end
    zA = Polygon([Point(-30.0, -20.0, 0.0), Point(10.0, -25.0, 0.0), Point(5.0, 15.0, 0.0), Point(-25.0, 10.0, 0.0)])
    zB = Polygon([Point(10.0, -25.0, 0.0), Point(40.0, -10.0, 0.0), Point(35.0, 30.0, 0.0), Point(5.0, 15.0, 0.0)])
    mk(strike) = AreaSource("c", GutenbergRichter(4.0, 6.0, 1.0, 1.0), Uniform(9.0, 11.0), strike,
        Uniform(90 - 1e-6, 90 + 1e-6), Uniform(-1e-6, 1e-6), Uniform(0.0, 1.0), Uniform(0.0, 1.0),
        [zA], WellsCoppersmith1994())
    mesh = KernelMesh(r_max = 80.0, dr0 = 2.0, growth = 1.3, dr_max = 8.0, ntheta_fixed = 16)
    medges = collect(4.0:0.25:6.0)
    ims = exp.(range(log(1e-3), log(1.0); length = 10))
    QK = (n_z = 1, n_θ = 4, n_δ = 1, n_xθ = 2, n_yδ = 1, n_rake = 1)
    gmms = [DouglasEtAl2024(nbranch = 3, branch = b, metric = :rrup) for b in 1:3]
    W = site_projection_polygons(mesh, 4.0, -3.0, [[zA], [zB]])
    cx = [-20.0, 0.0, 20.0, 0.0]; cy = [0.0, 0.0, 0.0, 20.0]
    Wr = site_projection_raster(mesh, 4.0, -3.0, cx, cy, 20.0)
    for (sym, strike) in ((:none, Uniform(30.0, 30.0 + 1e-6)), (:mirror, Uniform(30.0, 30.0 + 1e-6)),
                          (:isotropic, Uniform(0.0, 360.0)))
        geom = build_kernel_geometry(mesh, mk(strike), medges; symmetry = sym, QK...)
        kerns = [build_kernel(geom, g, 0.0, ims) for g in gmms]
        for Wx in (W, Wr)
            ref = [naive_collapse(k, Wx) for k in kerns]
            @test all(collapse_kernel(k, Wx) ≈ r for (k, r) in zip(kerns, ref))
            @test all(collapse_kernel(kerns, Wx) .≈ ref)
            A = slot_projection(geom, Wx)
            @test size(A, 1) == geom.n_slots
            @test all(collapse_kernel(kerns, A) .≈ ref)
        end
    end
    geom = build_kernel_geometry(mesh, mk(Uniform(0.0, 360.0)), medges; symmetry = :isotropic, QK...)
    @test_throws DimensionMismatch collapse_kernel(build_kernel(geom, gmms[1], 0.0, ims), W[1:10, :])

    # streaming statistics vs exact weighted quantiles
    rng = Random.Xoshiro(7)
    nx, n = 5, 20_000
    Λ = exp10.(-6 .+ 2 .* randn(rng, nx, n)); w = rand(rng, n)
    st = HazardStatistics(nx)
    for c in Iterators.partition(1:n, 3_000)
        accumulate_statistics!(st, Λ[:, c], w[c])
    end
    @test hazard_mean(st) ≈ Λ * w ./ sum(w)
    for p in (0.05, 0.5, 0.84)
        exact = [begin o = sortperm(Λ[i, :]); c = cumsum(w[o]) ./ sum(w); Λ[i, o[findfirst(>=(p), c)]] end for i in 1:nx]
        @test all(abs.(log10.(hazard_fractile(st, p)) .- log10.(exact)) .<= 0.0015)
    end
end

@testset "Kernel zone-specific kinematics" begin
    half = 25.0
    zA = Polygon([Point(-half, -half, 0.0), Point(0.0, -half, 0.0), Point(0.0, half, 0.0), Point(-half, half, 0.0)])
    zB = Polygon([Point(0.0, -half, 0.0), Point(half, -half, 0.0), Point(half, half, 0.0), Point(0.0, half, 0.0)])
    fixed(x) = Uniform(x - 1e-6, x + 1e-6)
    mk(strike, dip, rake, depth) = AreaSource("k", GutenbergRichter(4.0, 6.5, 1.0, 1.0), depth, strike, fixed(dip),
        fixed(rake), Uniform(0.0, 1.0), Uniform(0.0, 1.0), [zA], WellsCoppersmith1994())
    gmm = DouglasEtAl2024(nbranch = 3, branch = 2, metric = :rrup)
    ims = exp.(range(log(1e-3), log(1.0); length = 10))
    medges = collect(range(4.0, 6.5; length = 6))
    QK = (n_z = 1, n_θ = 1, n_δ = 1, n_xθ = 2, n_yδ = 2, n_rake = 1)
    mesh = KernelMesh(r_max = 50.0, dr0 = 2.0, growth = 1.3, dr_max = 6.0, ntheta_fixed = 24)   # 15° sectors
    W = site_projection_polygons(mesh, 3.0, -4.0, [[zA], [zB]])
    kb(reg, sym; kw...) = build_kernel(build_kernel_geometry(mesh, reg, medges; symmetry = sym, QK..., kw...), gmm, 0.0, ims)

    # strike pmf by rotating W equals building a kernel per strike (dipping reverse ruptures)
    k0 = kb(mk(fixed(0.0), 45.0, 90.0, fixed(8.0)), :none)
    strikes = [0.0, 30.0, 135.0]; P = [0.2 0.5 0.3; 0.0 0.0 1.0]
    ref = sum(P[1, n] * collapse_kernel(kb(mk(fixed(strikes[n]), 45.0, 90.0, fixed(8.0)), :none), W) for n in 1:3)
    ref2 = collapse_kernel(kb(mk(fixed(135.0), 45.0, 90.0, fixed(8.0)), :none), W)
    H = collapse_kernel(k0, rotate_projection(mesh, W, strikes, P))
    nq = length(medges) - 1
    cA = 1:2:2nq; cB = 2:2:2nq
    @test H[:, cA] ≈ ref[:, cA] rtol = 1e-10
    @test H[:, cB] ≈ ref2[:, cB] rtol = 1e-10
    @test_throws ArgumentError rotate_projection(mesh, W, [10.0], ones(2, 1))     # not on the 15° grid

    # :hybrid equals :none when r_aniso covers the mesh; ring average beyond r_aniso
    reg0 = mk(fixed(0.0), 90.0, 0.0, fixed(8.0))
    kn = kb(reg0, :none)
    kh = kb(reg0, :hybrid; r_aniso = 1e3)
    @test collapse_kernel(kh, W) ≈ collapse_kernel(kn, W) rtol = 1e-12
    kh0 = kb(reg0, :hybrid; r_aniso = 0.0, n_θ_far = 24)          # all rings isotropic
    @test kh0.geom.n_slots == length(mesh.ntheta)
    # with strikes on the sector grid, the ring slot is exactly the θ-mean of the :none kernel
    Kbar = zeros(size(kn.K, 1), size(kn.K, 2), length(mesh.ntheta))
    for j in 1:n_cells(mesh); Kbar[:, :, mesh.ring[j]] .+= kn.K[:, :, j] ./ 24; end
    @test kh0.K ≈ Kbar rtol = 1e-10
    khm = kb(reg0, :hybrid; r_aniso = 20.0)
    @test khm.geom.n_slots == count(mesh.r_edges[mesh.ring] .< 20.0) + count(mesh.r_edges[1:end-1] .>= 20.0)

    # zone-specific depth mixtures: mix_collapsed vs explicit per-zone kernels
    regs = [mk(Uniform(0.0, 360.0), 90.0, 0.0, fixed(d)) for d in (5.0, 15.0)]
    ks = [build_kernel(build_kernel_geometry(mesh, r, medges; symmetry = :isotropic, n_z = 1, n_θ = 8, n_δ = 1,
                                             n_xθ = 2, n_yδ = 2, n_rake = 1), gmm, 0.0, ims) for r in regs]
    Hs = collapse_kernel(ks, W)
    Ω = [0.7 0.3; 0.1 0.9]
    Hm = mix_collapsed(Hs, Ω)
    @test Hm[:, cA] ≈ collapse_kernel(combine_kernels(ks, Ω[1, :]), W)[:, cA] rtol = 1e-12
    @test Hm[:, cB] ≈ collapse_kernel(combine_kernels(ks, Ω[2, :]), W)[:, cB] rtol = 1e-12
    # stripped kernels collapse identically
    @test collapse_kernel(strip_kernel(khm), W) == collapse_kernel(khm, W)
    @test isempty(strip_kernel(khm).geom.w)

    # blocked collapse (many slots, block-sparse A) equals the plain product
    rngb = Random.Xoshiro(3)
    Ab = zeros(5000, 6); Ab[1:900, 1] .= rand(rngb, 900); Ab[2500:3100, 2:3] .= rand(rngb, 601, 2); Ab[4900:5000, :] .= rand(rngb, 101, 6)
    Kqb = rand(rngb, 7, 5000)
    Hb = zeros(7, 6)
    _SHA.HazardAnalysis._collapse_bin_blocked!(Hb, Kqb, _SHA.HazardAnalysis._slot_blocks(Ab))
    @test Hb ≈ Kqb * Ab rtol = 1e-12
end

@testset "Kernel geometry-first collapse" begin
    half = 25.0
    zA = Polygon([Point(-half, -half, 0.0), Point(0.0, -half, 0.0), Point(0.0, half, 0.0), Point(-half, half, 0.0)])
    zB = Polygon([Point(0.0, -half, 0.0), Point(half, -half, 0.0), Point(half, half, 0.0), Point(0.0, half, 0.0)])
    fixed(x) = Uniform(x - 1e-6, x + 1e-6)
    reg = AreaSource("g", GutenbergRichter(4.0, 6.5, 1.0, 1.0), Uniform(5.0, 15.0), fixed(0.0), fixed(60.0),
        fixed(90.0), Uniform(0.0, 1.0), Uniform(0.0, 1.0), [zA], WellsCoppersmith1994())
    ims = exp.(range(log(1e-3), log(1.0); length = 10))
    medges = collect(range(4.0, 6.5; length = 6))
    mesh = KernelMesh(r_max = 50.0, dr0 = 2.0, growth = 1.3, dr_max = 6.0, ntheta_fixed = 24)
    W = site_projection_polygons(mesh, 3.0, -4.0, [[zA], [zB]])
    geo = build_kernel_geometry(mesh, reg, medges; symmetry = :hybrid, r_aniso = 20.0, n_θ_far = 24,
                                n_z = 2, n_θ = 1, n_δ = 1, n_xθ = 2, n_yδ = 2, n_rake = 1)
    gmms = [DouglasEtAl2024(nbranch = 5, branch = b, metric = :rrup) for b in (1, 3, 5)]
    dh = distance_histogram(geo, :rrup; du = 0.005)
    # the histogram conserves each block's unit-rate weight
    nq = length(medges) - 1
    for q in 1:nq, s in (1, geo.n_slots)
        b = (s - 1) * nq + q
        @test sum(dh.P[q][:, s]) ≈ sum(geo.w[geo.off[b]:geo.off[b+1]-1]) rtol = 1e-12
    end
    A = slot_projection(geo, W); D = collapse_geometry(dh, A)
    for g in gmms
        E = gmm_table(dh, g, 0.0, ims)
        kt = kernel_from_table(dh, E, 0.0, ims)
        # algebra: contracting the collapsed geometry is the collapse of the tabulated kernel
        @test contract_gmm(E, D) ≈ collapse_kernel(kt, A) rtol = 1e-12
        # distance interpolation error vs per-rupture evaluation, O(du²)
        kd = build_kernel(geo, g, 0.0, ims)
        Hd = collapse_kernel(kd, A); Ht = contract_gmm(E, D)
        m = Hd .> 1e-12 * maximum(Hd)
        @test maximum(abs.(Ht[m] ./ Hd[m] .- 1)) < 2e-3
    end
    # a GMM with other rupture inputs is rejected (Idriss 2014's inputs; the model itself is not in
    # this package)
    @test_throws ArgumentError gmm_table(dh, _RakeInputGMM(), 0.0, ims)
    @test_throws ArgumentError distance_histogram(geo, :rrup; ρ = distance_nodes(10.0))
end
