"""Regenerate the figures and tables of the paper.

    python run_all.py [--out results] [--extras]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from qkdsim import Params, analysis, plotting
from qkdsim.config import (
    ATMOSPHERE_LOSSES,
    BASELINE_PEAK_DEG,
    ELEVATIONS_DEG,
    FIBRE_ATTENUATIONS,
    FIBRE_DISTANCES_KM,
    FIBRE_SWEEP_KM,
    PEAK_ELEVATIONS_DEG,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--extras", action="store_true", help="also write the single-pass profile figure")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    p = Params()

    fibre_df = analysis.sweep_fibre(p, distances=FIBRE_DISTANCES_KM)
    sat_df = analysis.sweep_satellite(p, elevations=ELEVATIONS_DEG)
    fibre_df.to_csv(out / "terrestrial_results.csv", index=False)
    sat_df.to_csv(out / "satellite_results.csv", index=False)
    plotting.save(plotting.fig_fibre(fibre_df), out, "fig1_fibre_skr_qber")
    plotting.save(plotting.fig_satellite(sat_df, ATMOSPHERE_LOSSES), out, "fig2_satellite_skr_qber")

    fibre = analysis.fibre_daily(p)
    bits_per_pass = analysis.key_per_pass_table(p)
    v_sat = analysis.baseline_satellite_volumes(p, bits_per_pass)
    grid, flags = analysis.crossover_grid(fibre, v_sat)

    plotting.save(plotting.fig_daily_volume(fibre, v_sat), out, "fig3_daily_volume", bbox_inches="tight")
    plotting.save(plotting.fig_heatmap(grid, flags, list(fibre), list(v_sat), FIBRE_SWEEP_KM[-1]),
                  out, "fig4_crossover_heatmap")

    table2 = analysis.table_crossover(p, fibre, v_sat)
    table3 = analysis.one_at_a_time(p)
    full = analysis.full_sensitivity(p, fibre, bits_per_pass)
    table2.to_csv(out / "table2_crossover.csv", index=False)
    table3.to_csv(out / "table3_sensitivity.csv", index=False)
    full.to_csv(out / "crossover_sensitivity_full.csv", index=False)

    if args.extras:
        passes = {name: analysis.run_pass(BASELINE_PEAK_DEG, loss, p)
                  for name, loss in ATMOSPHERE_LOSSES.items()}
        plotting.save(plotting.fig_pass_profile(passes, BASELINE_PEAK_DEG), out, "fig_pass_profile")

    print("fibre cutoff (km):")
    for alpha, v in fibre.items():
        print(f"  {alpha:.2f} dB/km: {analysis.fibre_cutoff_km(FIBRE_SWEEP_KM, v):.0f}")
    print("\nsatellite volume (kbit/day), baseline:")
    for peak in PEAK_ELEVATIONS_DEG:
        print(f"  {peak:>3} deg: {v_sat[peak] / 1e3:6.2f}")
    print("\ncrossover distance (km):")
    print(table2.drop(columns="satellite_kbit_per_day").round(1).to_string(index=False))
    print(f"\nwritten to {out.resolve()}")


if __name__ == "__main__":
    main()
