"""Channel efficiency of the fibre link and the satellite downlink."""
import math

from .config import Params


def fibre_efficiency(distance_km, attenuation_db_km, p: Params):
    if distance_km < 0 or attenuation_db_km < 0:
        raise ValueError("distance and attenuation must be non-negative")
    transmission = 10 ** (-attenuation_db_km * distance_km / 10)
    return transmission * p.optical_efficiency


def slant_range_km(elevation_deg, p: Params):
    if not 0 < elevation_deg <= 90:
        raise ValueError("elevation must be in (0, 90] degrees")
    el = math.radians(elevation_deg)
    r = p.earth_radius_km + p.altitude_km
    return math.sqrt(r ** 2 - (p.earth_radius_km * math.cos(el)) ** 2) - p.earth_radius_km * math.sin(el)


def satellite_channel(elevation_deg, zenith_loss_db, p: Params):
    """Downlink efficiency components at one elevation."""
    if zenith_loss_db < 0:
        raise ValueError("atmospheric loss must be non-negative")

    distance_km = slant_range_km(elevation_deg, p)

    # Gaussian beam: fraction collected by a circular receiver, beam radius = divergence * range
    beam_radius_m = p.beam_divergence_rad * distance_km * 1000
    receiver_radius_m = p.receiver_aperture_m / 2
    geometric = 1 - math.exp(-2 * (receiver_radius_m / beam_radius_m) ** 2)

    # plane-parallel atmosphere
    airmass = 1 / math.sin(math.radians(elevation_deg))
    atmospheric_loss_db = zenith_loss_db * airmass
    atmospheric = 10 ** (-atmospheric_loss_db / 10)

    return {
        "distance_km": distance_km,
        "geometric_efficiency": geometric,
        "atmospheric_efficiency": atmospheric,
        "atmospheric_loss_db": atmospheric_loss_db,
        "channel_efficiency": geometric * atmospheric * p.pointing_efficiency * p.optical_efficiency,
    }
