"""Earth constants: the spherical radius of the distance approximations and the WGS84 ellipsoid."""

EARTH_RADIUS_KM = 6371.0  # mean radius
EARTH_RADIUS_M = EARTH_RADIUS_KM * 1000.0
# One degree of longitude at the equator (WGS84 equatorial radius 6378.137 km), scaled by
# cos(latitude) for longitude; taken for a degree of latitude too, 0.2 % above the mean meridional one.
M_PER_DEG = 111_320.0
KM_PER_DEG = M_PER_DEG / 1000.0
HOURS_PER_YEAR = 8766.0  # Julian year, 365.25 d

# WGS84 ellipsoid: semi-major axis and flattening.
WGS84_A_M = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
