

module MagnitudeFrequencyDistributions

using Distributions
import Distributions.pdf
import Distributions.cdf
import Distributions.ccdf
import Distributions.support
import Distributions.minimum
import Distributions.maximum

import Statistics.quantile

export MagnitudeFrequencyDistribution,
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
        quantile


# Abstract type definition for magnitude frequency distributions
abstract type MagnitudeFrequencyDistribution <: Distribution{Univariate,Continuous} end

include("PJSgutenbergRichter.jl")
include("PJSdiracDeltaDistribution.jl")
include("PJSuniformDistribution.jl")
include("PJStruncatedNormalDistribution.jl")
include("PJSyoungsCoppersmith1985.jl")

end
