"""Tier 4 tests: 6-anyon Ribbon-Twist Ext-ARC, Theorem 5, BdG Y-junction, ULE, and D(S_3)."""

import numpy as np

from topbraidcecc import representations as rep
from topbraidcecc import ext_arc, metrics
from topbraidcecc.microscopic_bdg import (
    evaluate_bdg_word_fidelity,
    evolve_single_bdg_braid,
    idle_ground_covariance_and_basis,
    simulate_ule_quasiparticle_poisoning,
)
from topbraidcecc.digital_hardware import verify_ds3_ribbon_twist_generalization


def test_ext_arc_annihilates_leakage_coherence_while_pauli_rc_fails():
    pi_c, pi_l = rep.projectors_6anyon()
    p2, g_ext = ext_arc.build_twirl_groups_5d()
    j_bare = ext_arc.coherent_leakage_error_channel_5d(eta=0.05, p_incoh=0.0)
    j_p2 = ext_arc.twirl_choi(j_bare, p2, d=5)
    j_ext = ext_arc.twirl_choi(j_bare, g_ext, d=5)

    m_bare = ext_arc.verify_dlm_structure(j_bare, pi_c, pi_l)
    m_p2 = ext_arc.verify_dlm_structure(j_p2, pi_c, pi_l)
    m_ext = ext_arc.verify_dlm_structure(j_ext, pi_c, pi_l)

    assert m_bare["plusplus_leakage_coherence_fro"] > 1e-3
    assert m_p2["plusplus_leakage_coherence_fro"] > 1e-3  # Standard P_2-RC FAILS!
    assert m_ext["plusplus_leakage_coherence_fro"] < 1e-14  # Ext-ARC annihilates!
    assert m_ext["max_basis_leakage_coherence_fro"] < 1e-14


def test_theorem5_imperfect_twirling_bound_holds():
    _, g_ext = ext_arc.build_twirl_groups_5d()
    eye4 = np.eye(4, dtype=np.complex128)
    j_target = ext_arc.coherent_leakage_error_channel_5d(eta=0.04, p_incoh=0.0)
    err_ideal = metrics.composable_logical_gate_error(
        ext_arc.twirl_choi(j_target, g_ext, d=5), eye4, [1, 2, 3, 4], 5
    )
    for etw in (1e-4, 1e-3, 5e-3):
        j_imp = ext_arc.imperfect_ext_arc_choi(j_target, eps_tw_coh=etw, p_tw_incoh=0.0)
        err_imp = metrics.composable_logical_gate_error(j_imp, eye4, [1, 2, 3, 4], 5)
        bound = err_ideal + 2.0 * 14.4 * etw
        assert err_imp <= bound + 1e-8


def test_microscopic_bdg_yjunction_braiding_and_cecc_gain():
    v_q, c_bulk, _ = idle_ground_covariance_and_basis(l_arm=4, mu=0.15, j_max=0.8)
    o_cache = {
        g: evolve_single_bdg_braid(
            g, l_arm=4, mu=0.15, t_braid=250.0, n_steps=260, j_max=0.8,
            j_hyb_12=1.5e-4, j_hyb_23=1.37 * 1.5e-4,
        )
        for g in (1, 2, -2)
    }
    r_x = np.diag([1.0, -1.0, -1.0])
    rb = evaluate_bdg_word_fidelity([2, 2], o_cache, v_q, c_bulk, r_x)
    rc = evaluate_bdg_word_fidelity([2, 1, 1, 2, 2, 1, 1, -2], o_cache, v_q, c_bulk, r_x)
    assert rb["avg_state_fidelity"] > 0.99
    assert rc["avg_infidelity"] < rb["avg_infidelity"]


def test_ule_quasiparticle_poisoning_transition():
    w_bare = [2, 2]
    w_cecc = [2, 1, 1, 2, 2, 1, 1, -2]
    # Low poisoning: CECC wins dramatically
    ub_low = simulate_ule_quasiparticle_poisoning(w_bare, 0.04, 1.37 * 0.04, 1e-6)
    uc_low = simulate_ule_quasiparticle_poisoning(w_cecc, 0.04, 1.37 * 0.04, 1e-6)
    assert ub_low["avg_logical_infidelity"] / uc_low["avg_logical_infidelity"] > 10.0

    # High poisoning: shorter bare word wins (honest limitation)
    ub_hi = simulate_ule_quasiparticle_poisoning(w_bare, 0.04, 1.37 * 0.04, 1e-2)
    uc_hi = simulate_ule_quasiparticle_poisoning(w_cecc, 0.04, 1.37 * 0.04, 1e-2)
    assert ub_hi["avg_logical_infidelity"] < uc_hi["avg_logical_infidelity"]


def test_ds3_ribbon_twist_generalization():
    res = verify_ds3_ribbon_twist_generalization(eta=0.05)
    assert res["bare_leakage_coherence"] > 1e-3
    assert res["P3_rc_leakage_coherence"] > 1e-3
    assert res["DS3_ribbon_ext_arc_coherence"] < 1e-14
