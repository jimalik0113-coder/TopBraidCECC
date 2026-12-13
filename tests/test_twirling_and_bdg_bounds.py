"""
Automated test suite verifying diamond-norm bounds, Pauli vs. Clifford twirling,
4D Clifford parity, S_4 rational-flow LP, 12D conjugation identities, KBS
precision budgets, multi-qubit 3n/4n scaling, D(S_3) spins, SCT Kitaev
tri-junction scaling, 1/f^alpha braid filters, and 4D parity ULE phase maps.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topbraidcecc import digital_hardware, ext_arc, fibonacci_cecc, ising, magnus, microscopic_bdg, representations


def test_5d_depolarizing_full_vs_half_diamond_norms():
    res = ext_arc.verify_depolarizing_diamond_norms_5d(p=0.05)
    assert abs(res["exact_full_5d_diamond"] - 0.096) < 1e-12
    assert abs(res["exact_vc_diamond"] - 0.095) < 1e-12
    assert res["err_full_5d"] < 1e-7
    assert res["err_vc"] < 1e-7
    # Verify exact bound helper uses full diamond factor 19/10 = 1.90 on V_C (not 24/25 = 0.96)
    b_vc = ext_arc.imperfect_twist_analytical_bound(0.0, 0.0, 0.01, l_bar_tw=14.4, restricted_vc=True)
    b_5d = ext_arc.imperfect_twist_analytical_bound(0.0, 0.0, 0.01, l_bar_tw=14.4, restricted_vc=False)
    assert abs(b_vc - 1.90 * 14.4 * 0.01) < 1e-12
    assert abs(b_5d - 1.92 * 14.4 * 0.01) < 1e-12


def test_pauli_stochastic_vs_clifford_uniform_dle():
    res = ext_arc.verify_pauli_vs_clifford_twirl_theorem(eta_leak=0.05, eta_z1=0.20)
    assert res["ptm_offdiag_max"] < 1e-14
    assert res["is_nonuniform_under_p2z5"] is True
    assert res["non_id_ptm_spread_p2z5"] > 0.05
    assert res["diamond_formula_abs_err"] < 1e-7


def test_ising_minimal_words_and_omega2_comparison():
    res = ising.verify_ising_minimal_words_omega2()
    assert res["all_verified"] is True
    assert abs(res["omega2_fro_L8_indep"] - 11.3137085) < 1e-4
    assert abs(res["omega2_fro_L6_equal"] - 4.8989795) < 1e-4
    assert abs(res["diamond_ratio_L8_over_L6"] - 2.309401) < 1e-4
    assert abs(res["infidelity_ratio_L8_over_L6"] - 5.333333) < 1e-4
    assert abs(res["L6_mismatch_first_order_v1_fro"] - 2.44949) < 1e-4


def test_4d_clifford_parity_b3_sign_and_artin_trap():
    res = ising.verify_4d_clifford_parity_b3_sign()
    assert res["p_tot_diag_err_fro"] < 1e-14
    assert res["even_sector_B3_minus_plusB1_err_fro"] < 1e-14
    assert res["odd_sector_B3_minus_B1inv_err_fro"] < 1e-14
    # Both +B1 and B1^{-1} satisfy Artin YB, demonstrating why parity derivation is essential
    assert res["artin_yb_err_correct_B3"] < 1e-14
    assert res["artin_yb_err_wrong_B1inv"] < 1e-14


def test_s4_rational_flow_lp_integer_lattice_obstruction():
    res = ising.verify_s4_rational_flow_lp()
    assert res["num_vertices"] == 24
    assert res["num_directed_edges"] == 96
    assert res["all_24_feasible"] is True
    assert abs(res["highlights"]["S"]["min_rational_length"] - 2.0) < 1e-6
    assert abs(res["highlights"]["H"]["min_rational_length"] - 5.0) < 1e-6
    assert res["highlights"]["S"]["has_fractional_weights"] is True
    assert res["highlights"]["H"]["has_fractional_weights"] is True
    assert abs(res["highlights"]["X"]["min_rational_length"] - 4.0) < 1e-6


def test_12d_conjugation_identities_and_strict_interior_lp_certificate():
    res = fibonacci_cecc.verify_12d_conjugation_identities_and_lp_certificate()
    assert abs(res["h1_dot_h2"] - (-0.2360679775)) < 1e-8
    assert res["err_vodd_cinv_c_zero"] < 1e-13
    assert res["err_veven_cinv_c_double"] < 1e-13
    assert res["err_teven_sign_indep"] < 1e-13
    assert res["err_pair_todd_cancel"] < 1e-12
    assert res["tiny23_rank_12d"] == 12
    assert res["tiny23_interior_margin_t"] > 1e-3
    assert res["tiny23_rank_9d_global"] == 9
    assert res["tiny23_interior_margin_9d"] > 1e-3
    assert res["pool484_sparse_support"] <= 13
    assert res["pool484_sparse_residual"] < 1e-12


def test_kbs_precision_budget_and_palindromic_azimuthal_suppression():
    res = fibonacci_cecc.scan_kbs_precision_budget_and_palindromic_split(
        deltas=(3e-2, 1e-4, 1e-5)
    )
    assert res["om2_palindromic_opt_op"] < res["om2_bare_op"]
    assert res["om2_reduction_factor"] > 5.0
    row_1e5 = res["rows"][-1]
    assert row_1e5["slope_palindromic"] > 1.95
    assert row_1e5["palindromic_over_onesided_at_1e-2"] > 3.0


def test_imperfect_writhe_bilinear_bound():
    res = ext_arc.verify_imperfect_writhe_bilinear_bound(
        eps_comp_list=(1e-4, 1e-3, 1e-2),
        eps_phys_list=(1e-3, 1e-2),
    )
    assert 0.20 < res["bilinear_coeff_min"] <= res["bilinear_coeff_max"] < 0.30
    assert res["cl_lc_at_1e-3_1e-2"] < 1e-7


def test_multiqubit_3n_vs_4n_scaling_and_4anyon_t4_twist():
    sc = ext_arc.compute_multiqubit_3n_vs_4n_scaling(max_n=6)
    r3 = sc["rows"][2]
    r6 = sc["rows"][5]
    assert r3["3n_tottau"]["total_dim"] == 34 and r3["3n_tottau"]["backbone_leak"] == 8
    assert r6["3n_tot1"]["total_dim"] == 1597 and r6["3n_tot1"]["backbone_leak"] == 256
    assert r6["3n_tottau"]["total_dim"] == 2584 and r6["3n_tottau"]["backbone_leak"] == 448
    assert all(r["4n_tot1"]["backbone_leak"] == 0 for r in sc["rows"])
    assert r6["4n_tot1"]["total_dim"] == 28657

    t4 = ext_arc.verify_4anyon_quadruple_ribbon_twist_t4()
    assert t4["max_artin_err"] < 1e-14
    assert t4["t3_subbraid_corotating_2d_diff"] < 1e-14
    assert t4["t4_v1_scalar_err_fro"] < 1e-14
    assert t4["t4_vt_scalar_err_fro"] < 1e-14
    assert t4["rel_phase_err_from_exp_4ipi_5"] < 1e-14
    assert t4["z5_sum_err"] < 1e-14


def test_ds3_full_8anyon_table():
    ds3 = digital_hardware.compute_ds3_abg_spin_table()
    assert ds3["total_quantum_dim_sq"] == 36
    assert ds3["full_relative_spin_group_order"] == 6
    assert ds3["s_matrix_unitarity_err"] < 1e-14
    assert ds3["ABG_closed_subcategory"] is True
    assert len(ds3["spin_table"]) == 8


def test_kitaev_multi_arm_waveforms_filter_and_4d_ule():
    kt = microscopic_bdg.simulate_kitaev_tri_junction_scaling(
        l_arms=(4, 6, 8, 10), n_steps=160
    )
    assert 0.65 < kt["localization_length_xi"] < 0.90
    e4, e10 = kt["arm_scaling"][0]["E_hyb"], kt["arm_scaling"][3]["E_hyb"]
    assert e4 / e10 > 1000.0
    # SCT single-Majorana valve kills the ~1.9% pure-hopping central-mode plateau to <1e-6 at L=10
    assert kt["arm_scaling"][3]["zero_mode_manifold_leak"] < 1e-6
    assert kt["pure_hopping_valve_diagnostic_L8"]["zero_mode_manifold_leak"] > 1e-2
    wf120 = kt["waveform_comparison_L8"]["Tb_120"]
    assert wf120["linear"]["above_gap_leak"] / max(wf120["blackman"]["above_gap_leak"], 1e-15) > 1e4
    assert wf120["linear"]["above_gap_leak"] / max(wf120["sin2"]["above_gap_leak"], 1e-15) > 100.0

    g, e = representations.ising_generators()
    fi = magnus.compute_1_over_f_filter_integrals([2, 2], [1, 1, 2, 2, 1, 1, 2, -2], g, e)
    assert abs(fi["cecc_low_freq_slope"] - 2.0) < 1e-3
    assert fi["integrals_1_over_f_alpha"]["alpha=1"]["w_uv=0.01"] > 4000.0
    assert fi["integrals_1_over_f_alpha"]["alpha=1"]["w_uv=0.5"] > 3.0

    ule = microscopic_bdg.simulate_ule_4d_parity_phase_diagram(
        eps_hyb_grid=(1e-3, 1e-2),
        gamma_grid=(1e-5, 1e-4, 1e-3, 1e-2),
    )
    assert 0.14 < ule["mean_breakeven_gamma_over_eps"] < 0.25
