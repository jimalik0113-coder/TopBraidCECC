"""Tier 2 Watrous SDP diamond norm, composable logical error, unitarity, and leakage tests."""

import numpy as np
from scipy.linalg import expm

from topbraidcecc import representations as rep
from topbraidcecc import magnus, metrics


def test_watrous_sdp_matches_exact_unitary_diamond_norm():
    rng = np.random.default_rng(42)
    for angle in [1e-4, 1e-3, 1e-2, 0.25, 1.1]:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        h = axis[0] * rep.X + axis[1] * rep.Y + axis[2] * rep.Z
        u = expm(-1.0j * angle * h)
        d_an = rep.unitary_diamond_distance_2d(u, rep.I2)
        d_sdp = metrics.diamond_distance_channels(
            metrics.choi_from_unitary(u), metrics.choi_from_unitary(rep.I2), 2, 2
        )
        assert abs(d_an - d_sdp) < 1e-8


def test_watrous_sdp_depolarizing_exact():
    # For 1-qubit depolarizing channel D_p(rho) = (1-p)rho + p I/2,
    # ||D_p - I||_diamond = (3/2) p (wait: D_p(rho) - rho = p (I/2 - rho),
    # eigenvalues of J(D_p - I) on Bell state: |(1 - 3p/4) - 1| + 3*(p/4) = 3p/2).
    for p in [0.01, 0.1, 0.3]:
        j_dp = metrics.choi_from_kraus(metrics.depolarizing_kraus(2, p))
        j_id = metrics.choi_from_unitary(rep.I2)
        d_sdp = metrics.diamond_distance_channels(j_dp, j_id, 2, 2)
        assert abs(d_sdp - 1.5 * p) < 1e-8


def test_unitarity_properties():
    # Unitary channel has u = 1
    u_rand = expm(-0.37j * (0.6 * rep.X + 0.8 * rep.Z))
    assert abs(metrics.unitarity(metrics.choi_from_unitary(u_rand), 2) - 1.0) < 1e-12

    # Depolarizing channel D_p has u(D_p) = (1 - p)^2
    for p in [0.05, 0.2, 0.5]:
        j_dp = metrics.choi_from_kraus(metrics.depolarizing_kraus(2, p))
        assert abs(metrics.unitarity(j_dp, 2) - (1.0 - p) ** 2) < 1e-12


def test_wood_gambetta_leakage_seepage_and_composable_error():
    f6g, f6e = rep.fibonacci_6anyon_generators()
    pi_c, pi_l = rep.projectors_6anyon()
    # Apply small coherent error on sigma_3 (couples C and L)
    u_err = expm(-0.05j * f6e[3])
    j_err = metrics.choi_from_unitary(u_err)
    wg = metrics.wood_gambetta_leakage_seepage(j_err, pi_c, pi_l)
    # Detailed balance for unitary channel: d_C * L1 = d_L * L2 => 4 * L1 = 1 * L2
    assert wg["L1_leakage"] > 0.0
    assert abs(4.0 * wg["L1_leakage"] - wg["L2_seepage"]) < 1e-12

    # Composable logical gate error on V_C must be strictly positive and bounded by 2
    err_l = metrics.composable_logical_gate_error(j_err, np.eye(4, dtype=np.complex128), [1, 2, 3, 4], 5)
    assert 0.01 < err_l < 0.5


def test_ising_x_quadratic_suppression():
    ig, ie = rep.ising_generators()
    w_bare = [2, 2]
    w_cecc = [2, 1, 1, 2, 2, 1, 1, -2]
    u_id = rep.eval_word(w_bare, ig)

    eps_vals = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    d_bare, d_cecc = [], []
    for eps in eps_vals:
        ed = {1: eps, 2: 1.37 * eps}
        d_bare.append(rep.unitary_diamond_distance_2d(magnus.noisy_braid_unitary(w_bare, ig, ie, ed, "T-even"), u_id))
        d_cecc.append(rep.unitary_diamond_distance_2d(magnus.noisy_braid_unitary(w_cecc, ig, ie, ed, "T-even"), u_id))
    slope_b = np.polyfit(np.log10(eps_vals), np.log10(d_bare), 1)[0]
    slope_c = np.polyfit(np.log10(eps_vals), np.log10(d_cecc), 1)[0]
    assert abs(slope_b - 1.0) < 0.01
    assert abs(slope_c - 2.0) < 0.02
    assert d_bare[0] / d_cecc[0] > 2500.0
