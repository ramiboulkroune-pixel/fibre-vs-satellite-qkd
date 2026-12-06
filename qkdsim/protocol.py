"""Asymptotic vacuum + weak-decoy BB84 key rate."""
import math

from .config import Params


def binary_entropy(x):
    if x <= 0 or x >= 1:
        return 0.0
    return -x * math.log2(x) - (1 - x) * math.log2(1 - x)


def gain_and_qber(intensity, eta, p: Params):
    """Gain and QBER of pulses with mean photon number `intensity`; eta includes the detector."""
    detected = 1 - math.exp(-eta * intensity)
    gain = p.dark_count_prob + detected
    error_gain = 0.5 * p.dark_count_prob + p.misalignment_error * detected
    return gain, (error_gain / gain if gain > 0 else 0.5)


def evaluate(channel_efficiency, p: Params):
    """Key rate and error statistics for a channel efficiency (detector excluded)."""
    eta = channel_efficiency * p.detector_efficiency
    mu, nu = p.mu, p.nu

    q_mu, e_mu = gain_and_qber(mu, eta, p)
    q_nu, e_nu = gain_and_qber(nu, eta, p)
    q_vac = p.dark_count_prob              # vacuum gain taken as the dark-count probability

    # single-photon yield (lower) and error rate (upper), Ma et al., PRA 72, 012326
    y1 = mu / (nu * (mu - nu)) * (
        q_nu * math.exp(nu)
        - (nu ** 2 / mu ** 2) * q_mu * math.exp(mu)
        - ((mu ** 2 - nu ** 2) / mu ** 2) * q_vac
    )
    y1 = max(0.0, y1)
    e1 = (e_nu * q_nu * math.exp(nu) - 0.5 * q_vac) / (nu * y1) if y1 > 0 else 1.0
    q1 = mu * math.exp(-mu) * y1

    bounds_ok = 0 < y1 <= 1 and 0 <= e1 <= 0.5 and 0 <= e_mu <= 0.5
    if bounds_ok:
        per_pulse = p.sifting_factor * (
            q1 * (1 - binary_entropy(e1))
            - p.ec_inefficiency * q_mu * binary_entropy(e_mu)
        )
        per_pulse = max(0.0, per_pulse)
    else:
        per_pulse = 0.0

    rate = p.pulse_rate_hz * p.p_signal
    return {
        "QBER": e_mu,
        "Detection_Rate": rate * q_mu,
        "Single_Photon_Yield": y1,
        "Single_Photon_Error": e1,
        "Secret_Key_Rate": rate * per_pulse,
    }
