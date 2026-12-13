"""Tier 1 exact algebraic & group-theoretic verification tests."""

import numpy as np
import pytest

from topbraidcecc import representations as rep
from topbraidcecc import magnus, ising


def test_artin_and_yang_baxter_all_representations():
    ig, _ = rep.ising_generators()
    fg, _ = rep.fibonacci_1q_generators(su2=True)
    f6g, _ = rep.fibonacci_6anyon_generators()

    for name, gens, n in [("Ising", ig, 2), ("Fib1Q", fg, 2), ("Fib6A", f6g, 5)]:
        res = rep.verify_artin_relations(gens, n)
        assert res["max_unitary_err"] < 1e-14, f"{name} unitarity failed"
        assert res["max_far_comm_err"] < 1e-14, f"{name} far-comm failed"
        assert res["max_yb_err"] < 1e-14, f"{name} Yang-Baxter failed"


def test_yang_baxter_symmetry_breaking_magnitudes():
    ig, ie = rep.ising_generators()
    fg, fe = rep.fibonacci_1q_generators(su2=True)
    f6g, f6e = rep.fibonacci_6anyon_generators()

    res_i_even = magnus.yang_baxter_splitting(ig, ie, 1, "T-even")
    assert res_i_even["ideal_diff_fro"] < 1e-14
    assert abs(res_i_even["magnus_diff_fro"] - 2.0 * np.sqrt(2.0)) < 1e-12

    res_i_z = magnus.yang_baxter_splitting(ig, ie, 1, "uniform_Z")
    assert abs(res_i_z["magnus_diff_fro"] - 2.0 * np.sqrt(3.0)) < 1e-12

    res_f_even = magnus.yang_baxter_splitting(fg, fe, 1, "T-even")
    assert abs(res_f_even["magnus_diff_fro"] - 2.61396551813475) < 1e-10

    res_f_z = magnus.yang_baxter_splitting(fg, fe, 1, "uniform_Z")
    assert abs(res_f_z["magnus_diff_fro"] - 3.851339472183343) < 1e-10

    pi_c, pi_l = rep.projectors_6anyon()
    _, oma6 = magnus.first_order_magnus([2, 3, 2], f6g, f6e, "T-even")
    _, omb6 = magnus.first_order_magnus([3, 2, 3], f6g, f6e, "T-even")
    cross = np.linalg.norm(pi_l @ (oma6 - omb6) @ pi_c, ord="fro")
    assert abs(cross - 1.4530850560107211) < 1e-10


def test_semidirect_cocycle_and_magnus_order():
    fg, fe = rep.fibonacci_1q_generators(su2=True)
    wl, wr = [1, 2, -1, 2], [2, -1, 2, 1, 1]
    w_tot, om_tot = magnus.first_order_magnus(wl + wr, fg, fe, "T-even")
    w1, om1 = magnus.first_order_magnus(wl, fg, fe, "T-even")
    w2, om2 = magnus.first_order_magnus(wr, fg, fe, "T-even")
    wc, omc = magnus.cocycle_compose(w2, om2, w1, om1)
    assert np.linalg.norm(w_tot - wc) < 1e-14
    assert np.linalg.norm(om_tot - omc) < 1e-14

    r1 = magnus.magnus_truncation_residual(wl + wr, fg, fe, 1e-3, "T-even")
    r2 = magnus.magnus_truncation_residual(wl + wr, fg, fe, 1e-4, "T-even")
    # O(eps^2) ratio should be ~100
    assert 95.0 < (r1 / r2) < 105.0


def test_fibonacci_b10_channel_selective_kicks():
    fg, fe = rep.fibonacci_1q_generators(su2=True)
    assert np.linalg.norm(np.linalg.matrix_power(fg[1], 10) + rep.I2) < 1e-14
    assert np.linalg.norm(np.linalg.matrix_power(fg[2], 10) + rep.I2) < 1e-14

    c = [1, 2, -1, -1, 2]
    for j in (1, 2):
        kick = c + [j] * 10 + rep.invert_word(c)
        w, omegas = magnus.multi_channel_magnus(kick, fg, fe, channels=(1, 2), symmetry="T-odd")
        assert np.linalg.norm(w + rep.I2) < 1e-13
        v_j = rep.pauli_vector(omegas[j])
        v_other = rep.pauli_vector(omegas[3 - j])
        assert abs(np.linalg.norm(v_j) - 10.0) < 1e-12
        assert np.linalg.norm(v_other) < 1e-13


def test_ribbon_twist_6anyon_z5_phases():
    f6g, _ = rep.fibonacci_6anyon_generators()
    t = rep.ribbon_twist_6anyon(f6g)
    diag = np.diag(t)
    assert np.linalg.norm(t - np.diag(diag), ord="fro") < 1e-14
    assert abs(diag[0] - np.exp(-2.0j * np.pi / 5.0)) < 1e-14
    for idx in range(1, 5):
        assert abs(diag[idx] - np.exp(2.0j * np.pi / 5.0)) < 1e-14
    rel = diag[1] / diag[0]
    assert abs(sum(rel**k for k in range(5))) < 1e-14


def test_ising_v4_exact_no_go_theorem():
    res = ising.verify_v4_mod2_cocycle_theorem()
    assert res["num_reachable_states"] == 6
    assert res["num_S3_elements"] == 6
    assert res["is_unique_function_S3_to_Z2_3"]
    assert res["is_bijective_lock"]
    assert res["only_V4_allows_zero_mod2"]
    assert res["theorem_holds_all_finite_L"]


def test_ising_optimal_bfs_words_zero_magnus():
    ig, ie = rep.ising_generators()
    res_indep = ising.bfs_ising_optimal_words(max_len=8, mode="indep_T_even", forbid_backtracking=False)
    assert set(res_indep["gates"].keys()) == {"I", "X", "Y", "Z"}
    for name, info in res_indep["gates"].items():
        assert info["in_V4"]
        assert info["length"] == 8
        _, omegas = magnus.multi_channel_magnus(info["word"], ig, ie, (1, 2), "T-even")
        assert np.linalg.norm(omegas[1]) < 1e-13
        assert np.linalg.norm(omegas[2]) < 1e-13

    res_eq = ising.bfs_ising_optimal_words(max_len=6, mode="equal_T_even", forbid_backtracking=True)
    assert set(res_eq["gates"].keys()) == {"I", "X", "Y", "Z"}
    for name, info in res_eq["gates"].items():
        assert info["length"] == 6
        _, om = magnus.first_order_magnus(info["word"], ig, ie, "T-even")
        assert np.linalg.norm(om) < 1e-13
