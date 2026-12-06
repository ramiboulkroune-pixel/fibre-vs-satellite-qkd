"""Figures sized for one IEEE column (3.5 in)."""
import logging

import matplotlib.pyplot as plt
import numpy as np

from .config import FIBRE_SWEEP_KM

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

COL_W = 3.5
LINESTYLES = ["-", "--", "-."]
SATELLITE_LINESTYLES = [":", "--", "-.", (0, (5, 1)), (0, (3, 1, 1, 1))]

RC = {
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7, "axes.titlesize": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
}
RC_SMALL = {
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "font.family": "serif",
}


def save(fig, out_dir, name, **kwargs):
    fig.savefig(out_dir / f"{name}.pdf", **kwargs)
    fig.savefig(out_dir / f"{name}.png", dpi=600, **kwargs)
    plt.close(fig)


def _two_panel(groups, x_col, xlabel, xlim, legend_loc, note_x, note_ha, note_fmt):
    """SKR (top) and QBER (bottom) for several curves.
    groups: (label, dataframe sorted by x, x of a cutoff line or None)."""
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(COL_W, 4.3))
    q_max = 0.0
    for k, (label, g, vline) in enumerate(groups):
        alive = g["Secret_Key_Rate"] > 0
        color, ls = colors[k % len(colors)], LINESTYLES[k % len(LINESTYLES)]
        a1.semilogy(g.loc[alive, x_col], g.loc[alive, "Secret_Key_Rate"], color=color, ls=ls, label=label)
        a2.plot(g.loc[alive, x_col], g.loc[alive, "QBER"] * 100, color=color, ls=ls)
        a2.plot(g.loc[~alive, x_col], g.loc[~alive, "QBER"] * 100, color=color, ls=":", lw=0.8)
        q_max = max(q_max, g.loc[alive, "QBER"].max() * 100)
        if vline is not None:
            for ax in (a1, a2):
                ax.axvline(vline, color=color, ls="--", lw=0.5, alpha=0.6)
    a2.axhline(q_max, ls="--", lw=0.7, color="0.4")
    a2.text(note_x, q_max, note_fmt.format(q=q_max), va="bottom", ha=note_ha, fontsize=7)
    a1.set(ylabel="SKR (bit/s)", xlim=xlim)
    a2.set(xlabel=xlabel, ylabel="QBER (%)")
    a1.set_title("(a)", loc="left", pad=2)
    a2.set_title("(b)", loc="left", pad=2)
    a1.grid(True, which="major", lw=0.3)
    a2.grid(True, lw=0.3)
    a1.legend(loc=legend_loc)
    fig.tight_layout(pad=0.3)
    return fig


def fig_fibre(df):
    groups = []
    for alpha, g in df.groupby("Attenuation_dB_km"):
        g = g.sort_values("Distance_km")
        cutoff = g.loc[g["Secret_Key_Rate"] > 0, "Distance_km"].max()
        groups.append((f"{alpha} dB/km (cutoff {cutoff:.0f} km)", g, cutoff))
    with plt.rc_context(RC):
        return _two_panel(groups, "Distance_km", "Fibre distance (km)",
                          (0, df["Distance_km"].max()), "lower left",
                          2, "left", "key stops at QBER = {q:.1f}%")


def fig_satellite(df, atmospheres):
    groups = []
    e_lo = df["Elevation_deg"].min()
    for name in atmospheres:
        g = df[df["Atmosphere"] == name].sort_values("Elevation_deg")
        e_start = g.loc[g["Secret_Key_Rate"] > 0, "Elevation_deg"].min()
        has_cutoff = e_start > e_lo
        label = f"{name} (key from {e_start:.0f}°)" if has_cutoff else f"{name} (key at all elevations)"
        groups.append((label, g, e_start if has_cutoff else None))
    with plt.rc_context(RC):
        return _two_panel(groups, "Elevation_deg", "Elevation angle (degrees)",
                          (e_lo, 90), "lower right",
                          90, "right", "highest QBER with key: {q:.1f}%")


def fig_daily_volume(fibre, v_sat_by_peak):
    """Fibre key volume per day (solid) against the satellite volume for each peak elevation (lines)."""
    with plt.rc_context(RC_SMALL):
        fig, ax = plt.subplots(figsize=(3.5, 3.2))
        for alpha, v in fibre.items():
            valid = v > 0
            ax.semilogy(FIBRE_SWEEP_KM[valid], v[valid] / 1e6, label=f"Fibre {alpha:.2f} dB/km")
        for (peak, v_sat), ls in zip(v_sat_by_peak.items(), SATELLITE_LINESTYLES):
            ax.axhline(v_sat / 1e6, color="0.35", linestyle=ls, linewidth=0.9, label=f"Satellite {peak}°")
        x_max = 1.05 * max(FIBRE_SWEEP_KM[v > 0].max() for v in fibre.values())
        ax.set_xlim(0, x_max)
        ax.set_ylim(bottom=1e-3)
        ax.set_xlabel("Fibre distance (km)")
        ax.set_ylabel("Secret key per day (Mbit)")
        ax.set_xticks(np.arange(0, x_max + 1, 50))
        ax.grid(True, which="major", linewidth=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False,
                  handlelength=1.6, columnspacing=0.8, labelspacing=0.4)
        fig.subplots_adjust(left=0.19, right=0.97, top=0.97, bottom=0.34)
    return fig


def fig_heatmap(grid, flags, attenuations, peaks, d_max):
    labels = {"sat_always": "sat", "beyond_range": f">{d_max:.0f}", "no_sat_key": "n/a"}
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COL_W, 2.3))
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("0.85")
        im = ax.imshow(np.ma.masked_invalid(grid), origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(peaks)), [f"{p}°" for p in peaks])
        ax.set_yticks(range(len(attenuations)), [f"{a:.2f}" for a in attenuations])
        ax.set_xlabel("Satellite peak elevation")
        ax.set_ylabel("Fibre attenuation (dB/km)")
        for i in range(len(attenuations)):
            for j in range(len(peaks)):
                if flags[i][j] == "ok":
                    text, color = f"{grid[i, j]:.0f}", ("w" if im.norm(grid[i, j]) < 0.5 else "k")
                else:
                    text, color = labels[flags[i][j]], "k"
                ax.text(j, i, text, ha="center", va="center", color=color)
        fig.colorbar(im, ax=ax, pad=0.02).set_label("Crossover distance (km)")
        fig.tight_layout(pad=0.3)
    return fig


def fig_pass_profile(passes, peak_deg):
    """SKR and QBER along one pass for each sky; passes maps sky name to a run_pass frame."""
    with plt.rc_context(RC):
        fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(COL_W, 4.0))
        for k, (name, df) in enumerate(passes.items()):
            ls = LINESTYLES[k % len(LINESTYLES)]
            a1.plot(df["t_s"], df["SKR"], ls=ls, label=name)
            a2.plot(df["t_s"], df["QBER"] * 100, ls=ls)
        a1.set(ylabel="SKR (bit/s)")
        a2.set(xlabel="Time in pass (s)", ylabel="QBER (%)")
        a1.set_title(f"(a) peak elevation {peak_deg}°", loc="left", pad=2)
        a2.set_title("(b)", loc="left", pad=2)
        for ax in (a1, a2):
            ax.grid(True, lw=0.3)
        a1.legend()
        fig.tight_layout(pad=0.3)
    return fig
