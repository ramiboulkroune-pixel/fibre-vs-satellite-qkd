import numpy as np
import pytest

from qkdsim import Params, analysis, channels, orbit, protocol
from qkdsim.config import ATMOSPHERE_LOSSES, FIBRE_ATTENUATIONS, FIBRE_SWEEP_KM

P = Params()


def test_fibre_efficiency_closed_form():
    expected = 10 ** (-0.22 * 50 / 10) * P.optical_efficiency
    assert channels.fibre_efficiency(50, 0.22, P) == pytest.approx(expected)


def test_slant_range_overhead_equals_altitude():
    assert channels.slant_range_km(90, P) == pytest.approx(P.altitude_km)


def test_slant_range_decreases_with_elevation():
    ranges = [channels.slant_range_km(e, P) for e in range(10, 91, 10)]
    assert all(a > b for a, b in zip(ranges, ranges[1:]))


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        channels.slant_range_km(0, P)
    with pytest.raises(ValueError):
        channels.fibre_efficiency(-1, 0.2, P)


def test_binary_entropy():
    assert protocol.binary_entropy(0) == 0
    assert protocol.binary_entropy(0.5) == pytest.approx(1.0)


def test_no_key_far_beyond_cutoff():
    eta = channels.fibre_efficiency(400, 0.20, P)
    assert protocol.evaluate(eta, P)["Secret_Key_Rate"] == 0.0


def test_fibre_cutoffs():
    expected = {0.16: 222, 0.20: 178, 0.24: 148}
    for alpha, cutoff in expected.items():
        skr = np.array([protocol.evaluate(channels.fibre_efficiency(float(d), alpha, P), P)
                        ["Secret_Key_Rate"] for d in FIBRE_SWEEP_KM])
        assert FIBRE_SWEEP_KM[skr > 0][-1] == pytest.approx(cutoff, abs=1)


def test_overhead_pass_duration():
    t, el = orbit.pass_profile(90, P)
    assert t[-1] == pytest.approx(442, abs=2)
    assert el.max() == pytest.approx(90, abs=1)


def test_pass_peak_elevation_follows_request():
    _, el = orbit.pass_profile(45, P)
    assert el.max() == pytest.approx(45, abs=1)


def test_key_per_pass_regression():
    bits = analysis.key_per_pass(60, ATMOSPHERE_LOSSES["Clear"], P)
    assert bits == pytest.approx(16805.6, rel=1e-3)


def test_higher_pass_gives_more_key():
    low = analysis.key_per_pass(30, 0.5, P)
    high = analysis.key_per_pass(90, 0.5, P)
    assert high > low


def test_crossover_flags_and_interpolation():
    d = np.arange(1, 11, dtype=float)
    v = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 0], dtype=float)
    km, flag = analysis.crossover_km(d, v, 5.5)
    assert flag == "ok" and 5 < km < 6
    assert analysis.crossover_km(d, v, 0.0)[1] == "no_sat_key"
    assert analysis.crossover_km(d, v, 50.0)[1] == "sat_always"
    assert analysis.crossover_km(d, v + 1, 0.5)[1] == "beyond_range"


def test_baseline_crossover_close_to_cutoff():
    fibre = analysis.fibre_daily(P, attenuations=(0.20,))
    bits = analysis.key_per_pass(60, ATMOSPHERE_LOSSES["Clear"], P)
    v_sat = analysis.satellite_daily(bits, 0.3, P)
    km, flag = analysis.crossover_km(FIBRE_SWEEP_KM, fibre[0.20], v_sat)
    cutoff = analysis.fibre_cutoff_km(FIBRE_SWEEP_KM, fibre[0.20])
    assert flag == "ok"
    assert km == pytest.approx(175.8, abs=0.2)
    assert 0 < cutoff - km < 3


def test_params_are_immutable():
    with pytest.raises(Exception):
        P.mu = 1.0
