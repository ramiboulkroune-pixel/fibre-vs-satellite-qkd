"""Sweeps, daily key volume, crossover distance and sensitivity tables."""
from dataclasses import replace

import numpy as np
import pandas as pd

from . import channels, orbit, protocol
from .config import (
    ATMOSPHERE_LOSSES,
    BASELINE_ATMOSPHERE,
    BASELINE_ATTENUATION,
    BASELINE_PEAK_DEG,
    BASELINE_USABLE_FRACTION,
    DAY_S,
    ELEVATIONS_DEG,
    FIBRE_ATTENUATIONS,
    FIBRE_DISTANCES_KM,
    FIBRE_SWEEP_KM,
    PEAK_ELEVATIONS_DEG,
    USABLE_FRACTIONS,
    Params,
)


def sweep_fibre(p, attenuations=FIBRE_ATTENUATIONS, distances=FIBRE_DISTANCES_KM):
    rows = []
    for alpha in attenuations:
        for d in distances:
            metrics = protocol.evaluate(channels.fibre_efficiency(d, alpha, p), p)
            rows.append({"Distance_km": d, "Attenuation_dB_km": alpha, **metrics})
    return pd.DataFrame(rows)


def sweep_satellite(p, atmospheres=ATMOSPHERE_LOSSES, elevations=ELEVATIONS_DEG):
    rows = []
    for name, loss in atmospheres.items():
        for el in elevations:
            ch = channels.satellite_channel(el, loss, p)
            metrics = protocol.evaluate(ch["channel_efficiency"], p)
            rows.append({
                "Atmosphere": name,
                "Elevation_deg": el,
                "Distance_km": ch["distance_km"],
                "Channel_Efficiency": ch["channel_efficiency"],
                **metrics,
            })
    return pd.DataFrame(rows)


def run_pass(peak_deg, zenith_loss_db, p):
    """SKR and QBER along one pass."""
    t, el = orbit.pass_profile(peak_deg, p)
    rows = []
    for ti, e in zip(t, el):
        ch = channels.satellite_channel(float(e), zenith_loss_db, p)
        m = protocol.evaluate(ch["channel_efficiency"], p)
        rows.append((ti, e, ch["distance_km"], m["Secret_Key_Rate"], m["QBER"]))
    return pd.DataFrame(rows, columns=["t_s", "Elevation_deg", "Distance_km", "SKR", "QBER"])


def key_per_pass(peak_deg, zenith_loss_db, p):
    """Secret key (bit) from one pass, summing the rate over time steps."""
    return float(run_pass(peak_deg, zenith_loss_db, p)["SKR"].sum() * p.time_step_s)


def key_per_pass_table(p, atmospheres=ATMOSPHERE_LOSSES, peaks=PEAK_ELEVATIONS_DEG):
    return {(name, peak): key_per_pass(peak, loss, p)
            for name, loss in atmospheres.items() for peak in peaks}


def satellite_daily(bits_per_pass, usable_fraction, p):
    return bits_per_pass * p.passes_per_day * usable_fraction


def fibre_daily(p, attenuations=FIBRE_ATTENUATIONS, distances=FIBRE_SWEEP_KM):
    """Fibre key volume (bit/day) on the distance grid, one array per attenuation."""
    out = {}
    for alpha in attenuations:
        skr = np.array([protocol.evaluate(channels.fibre_efficiency(float(d), alpha, p), p)
                        ["Secret_Key_Rate"] for d in distances])
        out[alpha] = skr * DAY_S * p.fibre_availability
    return out


def fibre_cutoff_km(distances, daily):
    alive = daily > 0
    return float(distances[alive][-1]) if alive.any() else 0.0


def crossover_km(distances, v_fibre, v_sat):
    """Fibre length at which fibre key volume falls to v_sat; returns (km, flag)."""
    if v_sat <= 0:
        return np.nan, "no_sat_key"
    if v_fibre[0] <= v_sat:
        return 0.0, "sat_always"
    below = np.where(v_fibre < v_sat)[0]
    if below.size == 0:
        return np.nan, "beyond_range"
    i = below[0]
    v0, v1 = v_fibre[i - 1], max(v_fibre[i], 1e-300)
    # interpolate in log-volume between the two bracketing samples
    frac = (np.log(v0) - np.log(v_sat)) / (np.log(v0) - np.log(v1))
    return distances[i - 1] + frac * (distances[i] - distances[i - 1]), "ok"


def crossover_grid(fibre, v_sat_by_peak, distances=FIBRE_SWEEP_KM):
    """Crossover distance for every (attenuation, peak elevation) pair."""
    attenuations = list(fibre)
    peaks = list(v_sat_by_peak)
    grid = np.full((len(attenuations), len(peaks)), np.nan)
    flags = [[None] * len(peaks) for _ in attenuations]
    for i, alpha in enumerate(attenuations):
        for j, peak in enumerate(peaks):
            grid[i, j], flags[i][j] = crossover_km(distances, fibre[alpha], v_sat_by_peak[peak])
    return grid, flags


def baseline_satellite_volumes(p, bits_per_pass=None):
    """Daily satellite volume (bit/day) per peak elevation at the baseline sky and usable fraction."""
    if bits_per_pass is None:
        bits_per_pass = key_per_pass_table(p, {BASELINE_ATMOSPHERE: ATMOSPHERE_LOSSES[BASELINE_ATMOSPHERE]})
    return {peak: satellite_daily(bits_per_pass[(BASELINE_ATMOSPHERE, peak)],
                                  BASELINE_USABLE_FRACTION, p)
            for peak in PEAK_ELEVATIONS_DEG}


def table_crossover(p, fibre, v_sat_by_peak):
    """Crossover distance by peak elevation and attenuation, with the satellite volume."""
    grid, _ = crossover_grid(fibre, v_sat_by_peak)
    frame = pd.DataFrame({
        "peak_elevation_deg": list(v_sat_by_peak),
        "satellite_kbit_per_day": [v / 1e3 for v in v_sat_by_peak.values()],
    })
    for i, alpha in enumerate(fibre):
        frame[f"crossover_km_{alpha:.2f}"] = grid[i]
    return frame


def full_sensitivity(p, fibre, bits_per_pass):
    """Crossover for every combination of attenuation, sky, peak elevation and usable fraction."""
    rows = []
    for alpha in fibre:
        for atm in ATMOSPHERE_LOSSES:
            for peak in PEAK_ELEVATIONS_DEG:
                for frac in USABLE_FRACTIONS:
                    v_sat = satellite_daily(bits_per_pass[(atm, peak)], frac, p)
                    km, flag = crossover_km(FIBRE_SWEEP_KM, fibre[alpha], v_sat)
                    rows.append({"alpha_dB_km": alpha, "atmosphere": atm, "peak_el_deg": peak,
                                 "p_usable": frac, "V_sat_bit_day": v_sat,
                                 "crossover_km": km, "flag": flag})
    return pd.DataFrame(rows)


# (label, Params field, values)
SENSITIVITY_CASES = [
    ("Detector efficiency", "detector_efficiency", (0.10, 0.25, 0.50)),
    ("Dark count per pulse", "dark_count_prob", (2e-7, 2e-5, 2e-4)),
    ("Misalignment error", "misalignment_error", (0.01, 0.03)),
    ("Error-correction inefficiency", "ec_inefficiency", (1.05, 1.22)),
    ("Signal intensity", "mu", (0.3, 0.4, 0.7)),
    ("Decoy intensity", "nu", (0.03, 0.15)),
    ("Optical efficiency", "optical_efficiency", (0.5, 1.0)),
    ("Pointing efficiency", "pointing_efficiency", (0.5, 0.65)),
    ("Beam divergence (rad)", "beam_divergence_rad", (5e-6, 20e-6)),
    ("Receiver aperture (m)", "receiver_aperture_m", (0.6, 1.2)),
]


def _scenario(p):
    """Crossover, fibre cutoff and satellite volume for the baseline scenario."""
    fibre = fibre_daily(p, attenuations=(BASELINE_ATTENUATION,))[BASELINE_ATTENUATION]
    bits = key_per_pass(BASELINE_PEAK_DEG, ATMOSPHERE_LOSSES[BASELINE_ATMOSPHERE], p)
    v_sat = satellite_daily(bits, BASELINE_USABLE_FRACTION, p)
    km, flag = crossover_km(FIBRE_SWEEP_KM, fibre, v_sat)
    return km, fibre_cutoff_km(FIBRE_SWEEP_KM, fibre), v_sat, flag


def one_at_a_time(p, cases=SENSITIVITY_CASES):
    """Change one parameter at a time around the baseline scenario."""
    km, cutoff, v_sat, flag = _scenario(p)
    rows = [{"parameter": "baseline", "value": np.nan, "crossover_km": km,
             "fibre_cutoff_km": cutoff, "V_sat_bit_day": v_sat, "flag": flag}]
    for label, field, values in cases:
        for value in values:
            km, cutoff, v_sat, flag = _scenario(replace(p, **{field: value}))
            rows.append({"parameter": label, "value": value, "crossover_km": km,
                         "fibre_cutoff_km": cutoff, "V_sat_bit_day": v_sat, "flag": flag})
    return pd.DataFrame(rows)
