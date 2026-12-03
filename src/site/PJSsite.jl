

using ..Geometry: Point


"""
    Site{T<:Real}

Struct holding key characteristics associated with the site
"""
struct Site{T<:Real}
    position::Point{T}
    profile::VelocityProfile{T}
    measured::Bool
    region::String
    name::String
end

"""
    Site()

Default constructor for `Site`.

A site located at `(0.0,0.0)` with properties of California and measured Vs30 of 760 m/s.
"""
Site() = Site(Point(), VelocityProfile([30.0],[760.0]), true, "California", "Default Site")

"""
    Site(p::Point{T}, prof::VelocityProfile{T}) where T<:Real

`Site` at position `p` with a velocity profile `prof`.

The site has Californian properties and it is assumed that velocities are measured.
"""
Site(p::Point{T}, prof::VelocityProfile{T}) where T<:Real = Site(p, prof, true, "California", "Default Site")

"""
    Site(p::Point{T}, prof::VelocityProfile{T}, meas::Bool) where T<:Real

`Site` at position `p` with a velocity profile `prof` that may be measured or otherwise.

The site has Californian properties.
"""
Site(p::Point{T}, prof::VelocityProfile{T}, meas::Bool) where T<:Real = Site(p, prof, meas, "California", "Default Site")


# utility functions
"""
    vs30(s::Site)

Average shear-wave velocity (m/s) for `Site` instance `s`.
"""
vs30(s::Site) = vs30(s.profile)

"""
    z1p0(s::Site)

Depth (in metres) to the 1.0 km/s velocity horizon.

See also: [`z2p5`](@ref), [`depth_to_velocity_horizon`](@ref)
"""
z1p0(s::Site) = z1p0(s.profile)

"""
    z2p5(s::Site)

Depth (in metres) to the 2.5 km/s velocity horizon.

See also: [`z1p0`](@ref), [`depth_to_velocity_horizon`](@ref)
"""
z2p5(s::Site) = z2p5(s.profile)

"""
    depth_to_velocity_horizon(s::Site{T}, v::T) where T<:Real

Depth (in metres) to the `v` m/s velocity horizon.

See also: [`z1p0`](@ref), [`z2p5`](@ref)
"""
depth_to_velocity_horizon(s::Site{T}, v::T) where T<:Real = depth_to_velocity_horizon(s.profile, v)
