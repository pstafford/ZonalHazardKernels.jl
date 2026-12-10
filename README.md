# ZonalHazardKernels.jl

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25068153.svg)](https://doi.org/10.5281/zenodo.25068153)

Reference implementation of **factorised-kernel probabilistic seismic hazard analysis for zonal
(area-source) seismicity**, accompanying:

> Stafford, P. J. (submitted). *Probabilistic seismic hazard for distributed seismicity as a
> factorised linear map: exact reorganisation of the hazard integral for fast logic-tree and
> national-scale calculations*.

The version used in the paper is v0.1.1, archived on Zenodo at
[10.5281/zenodo.25068154](https://doi.org/10.5281/zenodo.25068154). The badge above links to the
latest archived version.

The method reorganises the classical hazard integral for area sources into a site-independent
kernel, built once per region, and a cheap per-site projection, collapse and contraction. Every
epistemic realisation of the recurrence model then costs a matrix product. The results are those
of direct rupture enumeration on the same discretisation; the paper documents the verification.

## Status

This is **research code released to support the paper**. It is a frozen snapshot: it is provided
as-is, it is not under active development, and issues and pull requests may not receive a
response. Errata affecting the paper's results will be issued as new tagged releases.

## Contents

- `src/geometry`, `src/site`, `src/probability`: points, polygons, clipping, sites, quadrature.
- `src/ssc`: area sources, virtual ruptures, Gutenberg–Richter recurrence, Wells & Coppersmith
  (1994) scaling.
- `src/gmm`: the shared ground-motion machinery and the Douglas et al. (2024) UK model
  (coefficients in `data/douglas2024`, MIT licence, see `LICENSE_DouglasEtAl2024`).
- `src/hazard/PJSkernelHazard.jl`: the hazard kernel — mesh, kernel build (isotropic, mirror and
  hybrid symmetry), site projection, strike rotation, collapse, zone mixtures of kinematic
  classes, geometry-first collapse with tabulated GMMs, contraction and streaming hazard
  statistics.
- `src/hazard/PJSreferenceHazard.jl`: the direct reference hazard used for verification.

## Quick start

```julia
using ZonalHazardKernels, Distributions

zone  = Polygon([Point(-50.0, -50.0, 0.0), Point(50.0, -50.0, 0.0), Point(50.0, 50.0, 0.0), Point(-50.0, 50.0, 0.0)])
fixed(x) = Uniform(x - 1e-6, x + 1e-6)
src   = AreaSource("z", GutenbergRichter(4.0, 7.0, 1.0, 1.0), fixed(10.0), Uniform(0.0, 360.0), fixed(90.0),
                   fixed(0.0), Uniform(0.0, 1.0), Uniform(0.0, 1.0), [zone], WellsCoppersmith1994())
gmm   = DouglasEtAl2024(nbranch = 5, branch = 3, metric = :rrup, sigma = :central)
ims   = exp.(range(log(1e-3), log(2.0); length = 30))
medges = collect(4.0:0.1:7.0)

mesh  = KernelMesh(r_max = 300.0)
geo   = build_kernel_geometry(mesh, src, medges; symmetry = :isotropic,
                              n_z = 1, n_θ = 16, n_δ = 1, n_xθ = 3, n_yδ = 2, n_rake = 1)
K     = build_kernel(geo, gmm, 0.0, ims)                 # once per region
W     = site_projection_polygons(mesh, 10.0, 0.0, [[zone]])  # once per site
H     = collapse_kernel([K], W)[1]                        # n_im × n_mag
rates = gr_bin_rates(medges, 0.05, 4.0, 1.0, 7.0) ./ 1e4  # N(M≥4) = 0.05/yr over 10⁴ km², per km² per bin
λ     = H * rates                                         # annual exceedance rates
```

## Worked example and OpenQuake inputs

- `examples/uk_nshm2020_hinkley_point.jl` runs configuration C1 of the paper at Hinkley Point:
  the 2020 UK national model's 22 zones with their full recurrence uncertainty, the regional
  Mmax distribution, five depths and 15 GMM branches, 10,000 epistemic realisations, mean and
  fractile PGA. It needs the BGS source model (`SSCmodel.zip` from
  https://www.earthquakes.bgs.ac.uk/hazard/UKhazard2020.html); see the file's header.
- `validation/openquake` holds the OpenQuake 3.25.1 inputs and output curves for the paper's
  comparisons with OpenQuake, with a GSIM that evaluates the same Douglas et al. (2024)
  coefficients as this package. See its README.

The exactness of the factorisation (kernel against direct enumeration of the same ruptures) is
checked in `test/kernel_hazard_test.jl`.

## Licence

MIT (see `LICENSE`).
