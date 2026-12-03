

module SiteProperties

export VelocityProfile,
        Site,
        vs30,
        z1p0,
        z2p5,
        depth_to_velocity_horizon

include("PJSvelocityProfile.jl")
include("PJSsite.jl")

end
