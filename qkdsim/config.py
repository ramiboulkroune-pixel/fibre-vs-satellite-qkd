"""Model parameters and scenario grids."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    """Baseline model parameters. Lengths in km unless the name says otherwise."""

    # source and protocol; only the signal fraction enters the key rate
    mu: float = 0.54
    nu: float = 0.07
    p_signal: float = 0.80
    pulse_rate_hz: float = 1e6
    sifting_factor: float = 0.5
    ec_inefficiency: float = 1.16

    # detector
    detector_efficiency: float = 0.15
    dark_count_prob: float = 2e-6          # per pulse
    misalignment_error: float = 0.015

    # optics: optical efficiency applies to both links
    optical_efficiency: float = 0.80
    pointing_efficiency: float = 0.80

    # satellite and orbit
    earth_radius_km: float = 6371.0
    altitude_km: float = 500.0
    gm_km3_s2: float = 398600.4418
    beam_divergence_rad: float = 10e-6     # half-angle
    receiver_aperture_m: float = 1.0       # diameter
    min_elevation_deg: float = 10.0
    passes_per_day: int = 4

    # operation
    fibre_availability: float = 1.0
    time_step_s: float = 1.0


DAY_S = 86400

FIBRE_ATTENUATIONS = (0.16, 0.20, 0.24)                 # dB/km
ATMOSPHERE_LOSSES = {"Clear": 0.5, "Moderate": 1.5, "High loss": 3.0}   # zenith, dB
USABLE_FRACTIONS = (0.2, 0.3, 0.5)
PEAK_ELEVATIONS_DEG = (15, 30, 45, 60, 90)

FIBRE_DISTANCES_KM = np.arange(1, 251)                  # SKR and QBER curves
FIBRE_SWEEP_KM = np.arange(1, 301, 1.0)                 # daily volume, crossover
ELEVATIONS_DEG = np.arange(10, 91)

BASELINE_ATTENUATION = 0.20
BASELINE_ATMOSPHERE = "Clear"
BASELINE_USABLE_FRACTION = 0.3
BASELINE_PEAK_DEG = 60
