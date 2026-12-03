
module SeismicSourceModels

export Rupture,
                with_rate,
                with_rake,
                ztor,
                zbot,
                zhyp,
                mechanism,
                strike,
                dip,
                hanging_wall,
                scale_rupture_rates!,
                sum_rupture_rates,
                rupture_from_hypocentre,
                rupture_from_hypocentre_with_source_scaling,
                rupture_distance,
                rupture_distance_and_point,
                joyner_boore_distance,
                epicentral_distance,
                hypocentral_distance,
                strike_distance,
                strike_parallel_distance,
                strike_centred_distance,
                rupture_metrics,
        AreaSource,
                generate_ruptures_for_cell_with_magnitude_and_depth,
                generate_ruptures_for_cell,
                discretise_area_source_static,
                discretise_area_source_logr,
                auto_num_theta,
        MagnitudeFrequencyDistribution,
                GutenbergRichter,
                UniformDistribution,
                DiracDeltaDistribution,
                TruncatedNormalDistribution,
                YoungsCoppersmith1985,
                support,
                minimum,
                maximum,
                pdf,
                cdf,
                ccdf,
                quantile,
        SourceScalingRelation,
                WellsCoppersmith1994,
                rupture_dimension_distribution,
                rupture_dimensions,
                rupture_width_for_magnitude,
                rupture_length_for_magnitude,
                rupture_area_for_magnitude,
                magnitude_for_rupture_width,
                magnitude_for_rupture_length,
                magnitude_for_rupture_area,
        SourceModel,
                with_mmax,
                with_bvalue,
                with_activity_rate


include("magfreq/PJSmagnitudeFrequencyDistributions.jl")
using .MagnitudeFrequencyDistributions
include("scalerel/PJSsourceScalingRelations.jl")
using .SourceScalingRelations

include("PJSrupture.jl")
include("PJSareaSource.jl")



end
