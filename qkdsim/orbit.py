"""Elevation profile of a satellite pass (circular orbit, spherical Earth, no Earth rotation)."""
import math

import numpy as np

from .config import Params


def central_angle(elevation_deg, p: Params):
    """Earth-centre angle between the station and the sub-satellite point."""
    el = math.radians(elevation_deg)
    r = p.earth_radius_km + p.altitude_km
    return math.pi / 2 - el - math.asin(p.earth_radius_km * math.cos(el) / r)


def pass_profile(peak_deg, p: Params):
    """Time (s) and elevation (deg) samples while the satellite is above the minimum elevation."""
    r = p.earth_radius_km + p.altitude_km
    omega = math.sqrt(p.gm_km3_s2 / r ** 3)
    psi_min = central_angle(peak_deg, p)                  # closest approach
    psi_vis = central_angle(p.min_elevation_deg, p)       # edge of visibility
    half_arc = math.acos(min(1.0, math.cos(psi_vis) / math.cos(psi_min)))

    dt = p.time_step_s
    t = np.arange(-half_arc / omega, half_arc / omega + dt, dt)
    cos_psi = math.cos(psi_min) * np.cos(omega * t)
    psi = np.arccos(np.clip(cos_psi, -1, 1))
    el = np.degrees(np.arctan2(cos_psi - p.earth_radius_km / r, np.sin(psi)))

    keep = el >= p.min_elevation_deg
    return (t - t[0])[keep], el[keep]
