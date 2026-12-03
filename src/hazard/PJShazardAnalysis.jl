

module HazardAnalysis

export HazardCurve,
    SourceQuadrature,
    setup_source_quadrature,
    BranchHazardResult,
    enumerate_area_scenarios,
    compute_area_tree_hazard_reuse,
    compute_tree_hazard_from_scenarios,
    KernelMesh,
    KernelGeometry,
    HazardKernel,
    build_kernel_geometry,
    build_kernel,
    mesh_cell_polygon,
    site_projection_polygons,
    site_projection_raster,
    collapse_kernel,
    kernel_hazard,
    gr_bin_rates,
    combine_kernels,
    n_cells,
    n_rings,
    n_mags,
    slot_projection,
    rotate_projection,
    mix_collapsed,
    strip_kernel,
    DistanceHistogram,
    distance_nodes,
    distance_histogram,
    gmm_table,
    kernel_from_table,
    collapse_geometry,
    contract_gmm,
    HazardStatistics,
    accumulate_statistics!,
    hazard_mean,
    hazard_fractile

include("PJSreferenceHazard.jl")
include("PJSkernelHazard.jl")

end
