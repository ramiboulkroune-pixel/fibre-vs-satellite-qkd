# Fibre vs satellite QKD: daily key volume

Simulation code for the paper comparing the secret key volume per day of a terrestrial fibre link
and a LEO satellite downlink. Both links use the same asymptotic vacuum + weak-decoy BB84 key rate,
so only the channel differs. The satellite is a trusted node between two identical ground stations.
The main output is the crossover distance: the fibre length at which the satellite's daily key
volume overtakes the fibre's.

## Run

```
pip install -r requirements.txt
python run_all.py              # writes to results/
python run_all.py --extras     # also writes the single-pass profile figure
```

The run takes a few seconds and is deterministic (no random sampling).
Tested with Python 3.12, NumPy 2.5, pandas 3.0, Matplotlib 3.11.

## Outputs

| File | Content | Paper |
|---|---|---|
| `fig1_fibre_skr_qber` | fibre SKR and QBER against distance | Fig. 1 |
| `fig2_satellite_skr_qber` | satellite SKR and QBER against elevation | Fig. 2 |
| `fig3_daily_volume` | fibre daily key volume with the satellite volume per peak elevation | Fig. 3 |
| `fig4_crossover_heatmap` | crossover distance by peak elevation and fibre attenuation | Fig. 4 |
| `table2_crossover.csv` | satellite volume and crossover distance per peak elevation | Table II |
| `table3_sensitivity.csv` | crossover when one parameter is changed at a time | Table III |
| `crossover_sensitivity_full.csv` | crossover for every attenuation, sky, peak elevation and usable fraction | Section IV-D |
| `terrestrial_results.csv`, `satellite_results.csv` | full sweep outputs behind Figs. 1 and 2 | |
| `fig_pass_profile` (`--extras`) | SKR and QBER along a 60° pass | not in the paper |

Figures are written as PDF and 600 dpi PNG, one IEEE column wide (3.5 in).

## Model

| Step | Code |
|---|---|
| Fibre transmission, optical efficiency | `channels.fibre_efficiency` |
| Slant range, Gaussian-beam collection, plane-parallel atmosphere, pointing | `channels.satellite_channel` |
| Gains, QBER, single-photon yield and error bounds, key per pulse | `protocol.evaluate` |
| Elevation along a pass (circular orbit, no Earth rotation) | `orbit.pass_profile` |
| Key per pass, daily volumes, crossover, sensitivity | `analysis.py` |

The yield and error bounds follow Ma et al., Phys. Rev. A 72, 012326 (2005). The key rate is
`q * (Q1 * (1 - h(e1)) - f * Q_mu * h(E_mu))` per signal pulse, set to zero when the bounds are
outside their physical range.

Daily volumes:

- fibre: `86400 * availability * SKR(L)`
- satellite: `passes_per_day * usable_fraction * sum(SKR(t) * dt)` over one pass

The crossover distance solves `V_fibre(L) = V_sat`, interpolated in log-volume between 1 km samples.
Cases without a crossover are flagged (`sat_always`, `beyond_range`, `no_sat_key`).

## Parameters

Baseline values are in `Params` (`qkdsim/config.py`) and match Table I of the paper. Scenario grids
(attenuations, skies, usable fractions, peak elevations, distance and elevation grids) are module
constants in the same file. Table III is produced by `analysis.one_at_a_time`, which rebuilds the
model with `dataclasses.replace(Params(), field=value)`.

The pulse rate, signal fraction and sifting factor scale both links equally and do not move the
crossover distance.

## Limitations

- Asymptotic key rate; no finite-size penalty.
- No turbulence, beam wander or background light on the satellite link.
- The same detector model is used for both links.
- Spherical Earth, circular orbit, no Earth rotation, plane-parallel atmosphere.
- Identical ground stations; with a trusted satellite the pair volume is limited by the weaker link.
- Point-to-point decoy-state BB84 only, no repeaters or twin-field protocols.

## Tests

```
pip install pytest
pytest
```

The tests cover the channel formulas, the pass geometry, the crossover logic and a few regression
values (fibre cutoffs, key per pass, baseline crossover).

## Citation

Add the paper reference here after publication.

## License

MIT, see `LICENSE`.
