"""
    ZonalHazardKernels

Reference implementation of factorised-kernel hazard for zonal (area-source) seismicity,
accompanying the paper. A trimmed extract of the author's SeismicHazardAnalysis.jl containing
only what the paper uses: geometry, area sources and virtual ruptures, the Douglas et al. (2024)
GMM, the hazard kernel (build, projection, rotation, collapse, mixing, contraction, streaming
statistics) and the direct reference hazard used for verification.
"""
module ZonalHazardKernels

using Distributions

include("allmodules.jl")

using .Geometry
export Vector2D, Vector3D, modulus, dot, cross, Point, +, -, describe, scale, distance, squared_distance,
    surface_distance, point_at_cartesian_offset, point_at_distance_and_azimuth, surface_point,
    LineSegment, distance_to_line_segment, distance_to_line_containing_segment, left_of_line_segment,
    intersection, Polygon, min_distance_to_polygon, max_distance_to_polygon, Triangle, distance_to_point,
    clip_polygon, compute_area_and_centroid, point_in_polygon

using .Probability
export discrete_nodes_and_weights_miller_rice, discrete_nodes_and_weights_gauss_legendre,
    discrete_nodes_and_weights_uniform_node_bins, discrete_nodes_and_weights_uniform_prob_bins,
    discrete_nodes_and_weights

using .SiteProperties
export VelocityProfile, Site, vs30, z1p0, z2p5, depth_to_velocity_horizon

using .SeismicSourceModels
export Rupture, with_rate, with_rake, ztor, zbot, zhyp, mechanism, strike, dip, hanging_wall,
    scale_rupture_rates!, sum_rupture_rates, rupture_from_hypocentre,
    rupture_from_hypocentre_with_source_scaling, rupture_distance, rupture_distance_and_point,
    joyner_boore_distance, epicentral_distance, hypocentral_distance, strike_distance,
    strike_parallel_distance, strike_centred_distance, rupture_metrics,
    AreaSource, generate_ruptures_for_cell_with_magnitude_and_depth, generate_ruptures_for_cell,
    discretise_area_source_static, discretise_area_source_logr, auto_num_theta,
    MagnitudeFrequencyDistribution, GutenbergRichter, UniformDistribution, DiracDeltaDistribution,
    TruncatedNormalDistribution, YoungsCoppersmith1985, support, minimum, maximum, pdf, cdf, ccdf, quantile,
    SourceScalingRelation, WellsCoppersmith1994, rupture_dimension_distribution, rupture_dimensions,
    rupture_width_for_magnitude, rupture_length_for_magnitude, rupture_area_for_magnitude,
    magnitude_for_rupture_width, magnitude_for_rupture_length, magnitude_for_rupture_area,
    SourceModel, with_mmax, with_bvalue, with_activity_rate

using .GroundMotions
export GroundMotion, EpsilonTruncation, NoTruncation, get_spectrum, accumulate_hazard!

using .GroundMotionModels
export GroundMotionModel, compute_motions, compute_motions!, gmm_inputs, merge_inputs, build_scenarios,
    RuptureScenarios, mechanism_rake_limits, mechanism_rake_limits_unwrapped, mechanism_for_rake,
    equivalent_mechanism_distribution, ZeroSigmaGMM, FixedSigmaGMM, DouglasEtAl2024,
    douglas2024_branches, douglas2024_branch_table, douglas2024_lnmedian, alatik2015_global_sigma

using .HazardAnalysis
export HazardCurve, SourceQuadrature, setup_source_quadrature, BranchHazardResult,
    enumerate_area_scenarios, compute_area_tree_hazard_reuse, compute_tree_hazard_from_scenarios,
    KernelMesh, KernelGeometry, HazardKernel, build_kernel_geometry, build_kernel,
    mesh_cell_polygon, site_projection_polygons, site_projection_raster, collapse_kernel,
    rotate_projection, mix_collapsed, strip_kernel, DistanceHistogram, distance_nodes,
    distance_histogram, gmm_table, kernel_from_table, collapse_geometry, contract_gmm,
    kernel_hazard, gr_bin_rates, combine_kernels, n_cells, n_rings, n_mags,
    slot_projection, HazardStatistics, accumulate_statistics!, hazard_mean, hazard_fractile

end
