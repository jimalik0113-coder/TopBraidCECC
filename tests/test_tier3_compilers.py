"""Tier 3 tests: exact KBS Fibonacci synthesis, slope-2.00 CECC-Kick, and 10D MITM."""

import math
import numpy as np

from topbraidcecc import representations as rep
from topbraidcecc import magnus
from topbraidcecc.kbs_fibonacci import synthesize_rz, synthesize_su2_kbs
from topbraidcecc.fibonacci_cecc import CocycleMITM1Q, compile_cecc_kick_kbs


def test_kbs_rz_and_su2_precision():
    w_rz, err_rz = synthesize_rz(math.pi / 4.0, delta=1e-6)
    assert err_rz <= 1e-6
    assert len(w_rz) < 200

    h = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    w_h, err_h = synthesize_su2_kbs(h, delta=1e-6)
    assert err_h <= 1e-6
    assert len(w_h) < 500


def test_fibonacci_cecc_kick_kbs_slope_two():
    fg, fe = rep.fibonacci_1q_generators(su2=True)
    h = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    res = compile_cecc_kick_kbs(h, delta_base=1e-7, delta_kick=1e-6)
    assert res["residual_omega1_total"] < 1e-5
    assert res["cecc_ideal_err"] < 1e-6

    eps_vals = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    errs = []
    for eps in eps_vals:
        u_n = magnus.noisy_braid_unitary(res["cecc_word"], fg, fe, {1: eps, 2: 1.37 * eps}, "T-odd")
        errs.append(rep.unitary_diamond_distance_2d(u_n, h))
    slope = float(np.polyfit(np.log10(eps_vals), np.log10(errs), 1)[0])
    assert abs(slope - 2.0) < 0.03, f"Expected slope 2.00 +/- 0.03, got {slope:.4f}"


def test_cocycle_mitm_10d_reduces_magnus():
    mitm = CocycleMITM1Q(half_len=7, symmetry="T-even")
    h = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    std = mitm.search_standard_only(h)
    cecc = mitm.search(h, w_omega=0.5, k_neighbors=8)
    assert cecc["omega1_total"] < 0.5 * std["omega1_total"]
