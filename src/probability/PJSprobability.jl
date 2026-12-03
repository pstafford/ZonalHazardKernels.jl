

module Probability

export discrete_nodes_and_weights_miller_rice,
        discrete_nodes_and_weights_gauss_legendre,
        discrete_nodes_and_weights_uniform_node_bins,
        discrete_nodes_and_weights_uniform_prob_bins,
        discrete_nodes_and_weights

include("PJSmillerRice.jl")
include("PJSdiscreteDistribution.jl")

end
