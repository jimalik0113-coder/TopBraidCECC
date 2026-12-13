"""
Automated machine-precision unit tests verifying core algebraic obstructions,
exact non-compact Kronecker density, mod-20 twirling tradeoffs, non-unital
channel reconciliation, and microscopic Model I vs. Model II Kitaev BdG closures:
  1. Theorem 1(2): Closed-form Mod-4 invariant Phi(v1, v2) + pure-algebra coset law
  2. Complete 9-regime Ising minimal braid-word table (incl. B_4 L=4/2 & A_4 L=12)
  3. Theorem 2(a-c): B_1 B_2^{-1} minpoly, Poincare recurrence counterexample,
     24-translation (6D) & 48-translation (12D) exact zero-float Q(sqrt5) Kronecker
     density certificates + LP margins, Newton-Schulz commutator & noisy-anchor floor
  4. Propositions 3 & 4: Mod-20 (W,s) 24.72% trap, fixed-L sector synthesis tradeoff,
     T_4 COMP/LEAK sign flip e^{-4i pi/5}, and n >= 5 global Z_5 failure vs Z_5^n
  5. Theorems 4 & 5: 3-way non-Clifford classification, noisy easy-layer protection,
     6-digit multi-cycle channel reconciliation, and non-unital channel boundary
  6. Proposition 5: Moving-frame Kitaev Model II Z_2={I,Z} (6,144 states, exact BdG signs)
  7. Microscopic 9-site Kitaev BdG Model II: intrinsic-aware Z achieves >80x suppression,
     slope > 1.90, >10x gain over Hahn echo, >70x under 10% dynamic crosstalk.
"""

from __future__ import annotations

import math

from topbraidcecc import digital_hardware, exact_kronecker, ext_arc, fibonacci_cecc, ising, microscopic_bdg


def test_thm1b_mod4_todd_obstruction_b3_and_b4() -> None:
    res = ising.verify_todd_mod4_obstruction_theorem()
    assert res["reachable_mod4_states"] == 1536
    assert res["pure_algebra_coset_law_mismatches"] == 0
    assert res["pure_algebra_complementary_parity_mismatches"] == 0
    assert res["phi_unique_per_R"] is True
    assert res["phi_histogram_24"] == {0: 6, 1: 6, 2: 6, 3: 6}
    assert res["phi_V4"] == {"I": 0, "X": 2, "Y": 0, "Z": 2}
    assert res["zero_mod4_reachable_gates"] == ["I", "Y"]
    assert res["b4_v1_plus_v3_exact_invariance"] is True
    assert res["equal_todd_X_sum_zero"] is True
    assert res["equal_todd_X_phi_mod4"] == 2


def test_complete_9_regime_ising_table_verified() -> None:
    res = ising.verify_complete_9_regime_ising_table()
    assert res["all_verified"] is True
    assert res["checks"]["b4_todd_indep_I_4"]["length"] == 4
    assert res["checks"]["b4_todd_equal_I_2"]["length"] == 2
    assert res["checks"]["b3_todd_indep_Y_12"]["length"] == 12
    assert res["checks"]["global_3axis_HS_12"]["length"] == 12


def test_thm2_noncompact_teven_counterexample_lp_and_newton_schulz() -> None:
    res = fibonacci_cecc.verify_noncompact_teven_theorem2_closures()
    fr = res["fibonacci_rotation"]
    assert abs(fr["tr_B1B2"] - 1.0) < 1e-13
    assert fr["B1B2_order6_err"] < 1e-14
    assert abs(fr["tr_B1B2inv"] - fr["inv_phi_sq"]) < 1e-13
    assert fr["minpoly_residual"] < 1e-14
    assert len(fr["real_roots_moduli"]) == 2
    assert fr["cf_q_times_err"] < 1.0 / math.sqrt(5.0)

    # Poincare recurrence counterexample drifts to O(1) while PSU(2) converges
    p05 = next(x for x in res["poincare_counterexample_sweep"] if abs(x["s"] - 0.05) < 1e-6)
    assert p05["psu2_err"] < 0.02
    assert p05["tangent_drift"] > 4.5

    # 24 pure-translation 6D & 48-translation 12D exact zero-float Q(sqrt5) Kronecker certificate
    lp = res["pure_translations_6d"]
    assert lp["n_vectors"] == 24
    assert lp["rank"] == 6
    assert abs(lp["lp_interior_margin_t"] - 0.028496) < 1e-4
    assert lp["max_unitary_identity_err"] < 1e-13

    kron = res["exact_kronecker_certificate"]
    assert kron["matches_numerical_pipeline"] is True
    assert kron["positive_only_8_conjugators"]["exact_rational_rank_sqrt5_part"] == 4
    assert kron["positive_only_8_conjugators"]["kronecker_dense"] is False
    assert kron["six_dim_12_conjugators"]["entries_outside_Q_sqrt5"] == 0
    assert kron["six_dim_12_conjugators"]["exact_rational_rank_sqrt5_part"] == 6
    assert kron["six_dim_12_conjugators"]["kronecker_dense"] is True
    assert kron["six_dim_12_conjugators"]["exact_symbolic_interior_certified"] is True
    assert kron["six_dim_12_conjugators"]["exact_symbolic_zero_mismatches"] == 0
    assert kron["twelve_dim_12_conjugators"]["entries_outside_Q_sqrt5"] == 0
    assert kron["twelve_dim_12_conjugators"]["exact_rational_rank_sqrt5_part"] == 12
    assert kron["twelve_dim_12_conjugators"]["kronecker_dense"] is True
    assert kron["twelve_dim_12_conjugators"]["exact_symbolic_interior_certified"] is True
    assert kron["twelve_dim_12_conjugators"]["exact_symbolic_zero_mismatches"] == 0
    assert abs(kron["twelve_dim_12_conjugators"]["lp_interior_margin_t"] - 0.014248) < 1e-4

    # Newton-Schulz exact anchors achieve machine precision at s=0.003; noisy anchors saturate
    ns_small = res["newton_schulz_exact_anchors_sweep"][-1]
    assert ns_small["comm_u_err"] < 1e-13
    assert ns_small["comm_v_err"] < 1e-15
    assert res["newton_schulz_noisy_anchor_eps1e2"]["self_map_v_saturation"] > 1e-2


def test_prop3_prop4_mod20_trap_t4_sign_flip_and_4n_global_failure() -> None:
    t4 = ext_arc.verify_4anyon_quadruple_ribbon_twist_t4()
    assert t4["rel_phase_comp_over_leak_err_from_exp_minus4ipi_5"] < 1e-14

    m = ext_arc.verify_mod20_writhe_trap_and_4n_global_failure()
    assert abs(m["bad_mod10_fixed_s_residual"] - 0.2472136) < 1e-5
    assert m["good_mod20_4k_fixed_s_residual"] < 1e-14
    assert m["good_mod20_14k_alt_s_residual"] < 1e-14
    assert m["same_index_4k_vs_14k_err"] < 1e-14
    assert m["reversed_index_4k_vs_6k_err"] < 1e-14
    assert m["good_mod20_6k_alt_s_residual"] < 1e-14
    assert m["max_keff_mod20_formula_err_even_and_odd"] < 1e-14
    assert m["odd_writhe_coset_residual"] < 1e-14

    # n=5 synchronized global Z_5 fails with survival 1.0 on weight-5 leakage; Z_5^n gives 0
    row5 = next(r for r in m["global_vs_independent_4n_rows"] if r["n_qubits"] == 5)
    assert abs(row5["max_global_comp_leak_survival"] - 1.0) < 1e-12
    assert row5["block_independent_Z5n_max_survival"] < 1e-14


def test_thm4_thm5_non_clifford_noisy_easy_and_6digit_reconciliation() -> None:
    res = ext_arc.verify_non_clifford_noisy_easy_and_reconciliation(eta_hard=0.05)
    nc = res["non_clifford"]
    assert nc["comm_T_RZZ_fro"] < 1e-14
    assert nc["comm_T_SU4_fro"] < 1e-14
    assert nc["su4_z5_coh_CL"] < 1e-15

    # Exact 6+ digit reconciliation across M=1..20
    for row in res["multicycle_reconciliation"]:
        assert row["ext_identity_abs_err"] < 1e-8
        assert abs(row["ext_1_minus_Fe"] - row["ext_5_4_r_minus_1_4_L1"]) < 1e-12
        assert row["ext_analytic_rel_err"] < 0.015

    # Block-diagonal Fibonacci easy layer suppresses coherence ~5x vs generic leaking
    e1e3 = next(r for r in res["noisy_easy_layer_sweep"] if abs(r["eps_easy"] - 1e-3) < 1e-9)
    assert e1e3["coh_suppression_ratio_bd_vs_leak"] > 4.0
    assert e1e3["D_diamond_block_diag"] < res["baselines_M1"]["p2_D_diamond"]


def test_prop3_mod20_sector_synthesis_tradeoff_and_nonunital_thm5() -> None:
    tr = ext_arc.verify_mod20_sector_synthesis_tradeoff((8, 9))
    l16 = tr["words_up_to_length"]["L16"]
    l18 = tr["words_up_to_length"]["L18"]
    # Pauli I, X, Y have zero spread at L<=16; +2 braids collapses Z, T to 1.00x and H to <=1.2x
    assert l16["I"]["spread_ratio"] == 1.0
    assert abs(l16["X"]["spread_ratio"] - 1.0) < 1e-6
    assert abs(l16["Y"]["spread_ratio"] - 1.0) < 1e-6
    assert abs(l18["Z"]["spread_ratio"] - 1.0) < 1e-6
    assert abs(l18["T"]["spread_ratio"] - 1.0) < 1e-6
    assert l18["H"]["spread_ratio"] < 1.25

    nu = ext_arc.verify_nonunital_reconciliation(eta=0.05, gamma_down=0.02)
    assert nu["trace_preserving_defect"] < 1e-14
    assert nu["unital_defect_norm"] > 0.05
    assert nu["identity_holds_nonunital"] is True
    assert nu["seepage_law_L2_eq_4L1_fails"] is True
    assert abs(nu["markov_two_rate_L1_M20_prediction"] - nu["markov_two_rate_L1_M20_exact"]) < 1e-12


def test_prop5_kitaev_moving_frame_obstruction_automaton() -> None:
    res = ising.verify_kitaev_model2_moving_frame_obstruction()
    assert res["reachable_mod244_states"] == 6144
    assert res["reachable_zero_gates_all_L"] == ["I", "Z"]
    assert res["invariant_S_separates_IZ_from_XY"] is True
    assert res["intrinsic_I_word_check"]["all_zero"] is True
    assert res["intrinsic_Z_word_check"]["all_zero"] is True
    assert res["freely_reduced_Z_min_length"] == 10
    assert res["freely_reduced_Z_word_check"]["all_zero"] is True
    assert "Z" not in res["min_lengths_reduced_up_to_8"]
    assert res["naive_active_Z_word_check"]["all_zero"] is False
    assert res["naive_active_X_word_check"]["all_zero"] is False


def test_sec6_kitaev_9site_model2_intrinsic_bdg() -> None:
    res = microscopic_bdg.simulate_kitaev_9site_model1_vs_model2_bdg(n_disorder=10, seed=2026)
    assert res["sweet_spot_T120"]["B1_D"] < 1e-5
    assert res["model1_active_bell"]["infid_gain_active_X"] > 40.0
    assert abs(res["model2_tomography_mu020"]["moving_frame_b_over_a"] - 1.685) < 0.05
    sl = res["model2_slopes"]
    assert sl["gain_at_mu010"] > 80.0
    assert sl["naive_X_gain_at_mu010"] < 0.65
    assert sl["intrinsic_Z_slope"] > 1.90
    assert res["model2_disorder_ensemble"]["median_gain_intrinsic_Z"] > 8.0
    xt = res["model2_hahn_echo_and_crosstalk_mu010"]
    xt0 = next(r for r in xt if abs(r["kappa_xtalk"] - 0.0) < 1e-9)
    xt10 = next(r for r in xt if abs(r["kappa_xtalk"] - 0.10) < 1e-9)
    assert xt0["ratio_intrinsic_over_hahn"] > 10.0
    assert xt0["gain_freely_reduced_Z_L10"] > 80.0
    assert xt10["gain_intrinsic_Z"] > 70.0


def test_thm1b_arbitrary_R_full_s4_presentation_holonomy() -> None:
    """Phi(W) mod 4 has zero holonomy around every defining relator of S_4 from EVERY start R in S_4."""
    import numpy as np

    r1 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=int)
    r2 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=int)
    rmap = {1: r1, -1: r1.T, 2: r2, -2: r2.T}
    ex, ez = np.array([1, 0, 0]), np.array([0, 0, 1])

    group = {tuple(np.eye(3, dtype=int).flatten()): np.eye(3, dtype=int)}
    queue = [np.eye(3, dtype=int)]
    while queue:
        r = queue.pop(0)
        for g in (1, -1, 2, -2):
            rn = rmap[g] @ r
            if tuple(rn.flatten()) not in group:
                group[tuple(rn.flatten())] = rn
                queue.append(rn)
    assert len(group) == 24

    def dphi(r, g):
        s = 1 if g > 0 else -1
        if abs(g) == 2:
            return int(s * np.sum(r.T @ ex)) % 4
        return int(s * np.sum(r.T @ ez) + 2 * abs(int((r.T @ ez)[0]))) % 4

    def run(r0, word):
        r, tot = r0.copy(), 0
        for g in word:
            tot = (tot + dphi(r, g)) % 4
            r = rmap[g] @ r
        return tot, r

    relators = {
        "B1^4": ([1, 1, 1, 1], []),
        "B2^4": ([2, 2, 2, 2], []),
        "YB": ([1, 2, 1], [2, 1, 2]),
        "(B1B2)^3": ([2, 1, 2, 1, 2, 1], []),
        "(B2B1)^3": ([1, 2, 1, 2, 1, 2], []),
        "B1B1^-1": ([1, -1], []),
        "B2B2^-1": ([2, -2], []),
    }
    for name, (wa, wb) in relators.items():
        for r0 in group.values():
            pa, ra = run(r0, wa)
            pb, rb = run(r0, wb)
            assert np.array_equal(ra, rb), name
            assert pa == pb, f"nonzero holonomy for {name}"

    for r in group.values():
        u, v, w = r[0], r[1], r[2]
        su, sv, sw = int(u.sum()), int(v.sum()), int(w.sum())
        ux, vx, wx = abs(int(u[0])), abs(int(v[0])), abs(int(w[0]))
        assert (-2 * sv + 2 * (ux + wx - vx)) % 4 == 0
        assert (2 * (su + sv + sw) + 2 * (ux + vx + wx)) % 4 == 0


def test_thm2_decoupled_1d_pell_and_su2_global_sign() -> None:
    """Verify exact 1D Q(sqrt5) decoupling (D0=11000, 22000), Pell positive-zero certificate, and Thm. 2(3) -I_2 sign."""
    import numpy as np
    from scipy.linalg import expm
    from topbraidcecc.representations import I2, X, Y, Z

    cert = exact_kronecker.certify_kronecker_density()
    k6 = cert["six_dim_12_conjugators"]
    k12 = cert["twelve_dim_12_conjugators"]
    assert k6["decoupled_1d_certified"] is True
    assert k6["decoupling_integer_D0"] == 11000
    assert k6["pell_positive_certified"] is True
    assert k6["pell_all_positive_all_K"] is True
    assert k12["decoupled_1d_certified"] is True
    assert k12["decoupling_integer_D0"] == 22000
    assert k12["pell_positive_certified"] is True
    assert k12["pell_all_positive_all_K"] is True

    # Theorem 2(3): exact SU(2) global -I_2 sign in w_inv^(1) and w_inv^(2)
    s = 0.01
    pauli_m = lambda vec: vec[0] * X + vec[1] * Y + vec[2] * Z
    w = (expm(-1.0j * s * pauli_m([0.4, -0.7, 0.5])), s * pauli_m([0.3, 0.6, -0.8]))
    p_anchors = [(1.0j * P, np.zeros((2, 2), dtype=np.complex128)) for P in (X, Y, Z)]

    def gmul(g1, g2):
        return (g1[0] @ g2[0], g2[1] + g2[0].conj().T @ g1[1] @ g2[0])

    def inv1(g):
        acc = (I2.copy(), np.zeros((2, 2), dtype=np.complex128))
        for p in p_anchors:
            acc = gmul(acc, gmul(p, gmul(g, p)))
        return acc

    w1 = inv1(w)
    ww1 = gmul(w, w1)
    w2 = gmul(w1, inv1(ww1))
    ww2 = gmul(w, w2)
    assert abs(np.trace(ww1[0]) / 2.0 + 1.0) < 1e-6  # -I_2 + O(s^2)
    assert np.linalg.norm(ww2[0] + I2) < 1e-12       # -I_2 + O(s^4)
    assert np.linalg.norm(ww2[1]) < 1e-12


def test_prop4_4anyon_b4_writhe_and_digital_crosstalk_sensitivity() -> None:
    """Verify exact 4-anyon B_4 structure (T_4 parallel depth & non-scalar V_tau) and digital outside crosstalk."""
    b4 = ext_arc.verify_4anyon_b4_writhe_structure()
    assert b4["v1_yb_max_err"] < 1e-14
    assert b4["vtau_yb_max_err"] < 1e-14
    assert b4["t4_parallel_factorization_err"] < 1e-14
    assert b4["t4_v1_scalar_err"] < 1e-14
    assert b4["t4_vtau_scalar_err"] < 1e-14
    assert b4["ker_g1_v1_identity_err"] < 1e-14
    assert b4["ker_g1_vtau_nonscalar_comm_fro"] > 0.5
    assert b4["explicit_t4_unmerged_braids_per_qubit_cycle"] == 28.8
    assert b4["explicit_t4_merged_braids_per_qubit_cycle"] == 14.4

    dig = digital_hardware.simulate_digital_2q_crosstalk_and_t4_sensitivity(
        eps_cross_grid=(0.0, 2e-3, 5e-3), depth_m=20, seed=2026
    )
    sc = dig["regimes"]["superconducting_2024_2025"]
    ion = dig["regimes"]["trapped_ion_2026"]
    assert sc["t4_merged_14_4_gain"] > 2.5
    assert sc["t4_unmerged_28_8_gain"] > 1.5
    assert ion["t4_merged_14_4_gain"] > 9.0
    assert ion["t4_unmerged_28_8_gain"] > 4.5
    # Verify monotonic degradation under fixed coherent outside crosstalk
    sc_fixed = [r["gain"] for r in sc["outside_crosstalk"]["fixed_coherent"]]
    ion_fixed = [r["gain"] for r in ion["outside_crosstalk"]["fixed_coherent"]]
    assert sc_fixed[0] > sc_fixed[1] > sc_fixed[2] > 5.0
    assert ion_fixed[0] > ion_fixed[1] > ion_fixed[2] > 5.0


def test_generated_latex_tables_2_and_10_every_word_verified() -> None:
    """Parse paper/generated_table2.tex and paper/generated_table10.tex and verify EVERY printed word to <1e-14."""
    import json
    import re
    from pathlib import Path
    import numpy as np
    from topbraidcecc.magnus import multi_channel_magnus
    from topbraidcecc.representations import (
        I2,
        X,
        Y,
        Z,
        eval_word,
        fibonacci_6anyon_generators,
        ising_b4_3gen_generators,
        ising_generators,
        projectors_6anyon,
        su2_to_so3,
    )

    root = Path(__file__).resolve().parents[1]
    t2_tex = (root / "paper" / "generated_table2.tex").read_text(encoding="utf-8")
    t10_tex = (root / "paper" / "generated_table10.tex").read_text(encoding="utf-8")
    dict_json = json.loads((root / "data" / "verified_braid_dictionary.json").read_text(encoding="utf-8"))

    # Zero ambiguous \pm / \mp shorthand in generated braid tables
    assert r"\mp" not in t2_tex and r"\pm" not in t2_tex
    assert r"\mp" not in t10_tex and r"\pm" not in t10_tex
    assert dict_json["all_ising_verified_lt_1e14"] is True

    gens2, errs2 = ising_generators()
    gens3, errs3 = ising_b4_3gen_generators()
    h_gate = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    targets = {"I": I2, "X": X, "Y": Y, "Z": Z, "HS": h_gate @ gens2[1], "SH": gens2[1] @ h_gate}

    def check_word(word, gate, mode):
        use3 = any(abs(g) == 3 for g in word) or "b4_" in mode
        gd, ed = (gens3, errs3) if use3 else (gens2, errs2)
        u = eval_word(word, gd)
        ov = abs(np.trace(targets[gate].conj().T @ u)) / 2.0
        assert math.sqrt(max(0.0, 1.0 - min(1.0, ov * ov))) < 1e-14
        if mode == "global_3axis":
            r_mat, sr = np.eye(3), np.zeros((3, 3))
            for g in word:
                sr += r_mat.T
                r_mat = su2_to_so3(gd[g]) @ r_mat
            assert np.linalg.norm(sr, ord="fro") < 1e-14
        elif mode == "model2":
            r_mat, vc, va, vb = np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3)
            for g in word:
                rt = r_mat.T
                if abs(g) == 1:
                    vc += rt @ np.array([0.0, 0.0, -1.0])
                elif g == 2:
                    va += rt @ np.array([0.0, -1.0, 0.0])
                    vb += rt @ np.array([0.0, 0.0, -1.0])
                else:
                    va += rt @ np.array([0.0, 0.0, -1.0])
                    vb += rt @ np.array([0.0, 1.0, 0.0])
                r_mat = su2_to_so3(gd[g]) @ r_mat
            assert max(np.linalg.norm(vc), np.linalg.norm(va), np.linalg.norm(vb)) < 1e-14
        else:
            sym = "T-even" if "teven" in mode else "T-odd"
            ch = (1, 2, 3) if use3 else (1, 2)
            _, mc = multi_channel_magnus(word, gd, ed, channels=ch, symmetry=sym)
            if "equal" in mode:
                assert np.linalg.norm(sum(mc.values()), ord="fro") < 1e-14
            else:
                assert max(np.linalg.norm(m, ord="fro") for m in mc.values()) < 1e-14

    # Independently parse every Ising row printed in generated_table10.tex
    t10_rows = [
        ln.strip()
        for ln in t10_tex.splitlines()
        if "&" in ln
        and "Fib 6-anyon" not in ln
        and r"\textbf{Model / Error Regime}" not in ln
        and not ln.strip().startswith("&")
    ]
    assert len(t10_rows) == len(dict_json["table10_ising_entries"]) == 19
    for row_tex, meta in zip(t10_rows, dict_json["table10_ising_entries"]):
        m = re.search(r"\$\[([0-9,\s\-]+)\]\$", row_tex)
        assert m is not None, f"Could not parse word from Table 10 row: {row_tex}"
        parsed_word = [int(x.strip()) for x in m.group(1).split(",")]
        assert parsed_word == meta["word"]
        check_word(parsed_word, meta["gate"], meta["mode"])
        if "(reduced)" in row_tex or "red.)" in row_tex:
            assert all(parsed_word[i] != -parsed_word[i + 1] for i in range(len(parsed_word) - 1))

    # Independently parse every Table 2 word printed in generated_table2.tex
    t2_rows = [
        ln.strip()
        for ln in t2_tex.splitlines()
        if r"\tabularnewline" in ln and r"\textbf{Physical Error Regime}" not in ln
    ]
    assert len(t2_rows) == 9
    for row_tex, reg in zip(t2_rows, dict_json["table2_regimes"]):
        cols = [c.strip() for c in row_tex.split("&")]
        for gname, col_idx in (("I", 2), ("Z", 3), ("Y", 4), ("X", 5)):
            cell = cols[col_idx]
            if r"\infty" in cell:
                assert gname not in reg["gates"]
                continue
            parts = re.findall(r"\\texttt\{([0-9\s\-]+)\}", cell)
            parsed_word = [int(tok) for seg in parts for tok in seg.split()]
            assert parsed_word == reg["gates"][gname]["word"]
            check_word(parsed_word, gname, reg["regime"])

    # Verify both 6-anyon [CNOT] words printed in Table 10 match tier3_6anyon_cnot.json
    fg6, _ = fibonacci_6anyon_generators()
    pi_c, pi_l = projectors_6anyon()
    for key in ("cecc_pareto_L18", "min_leak_std_L32"):
        entry = dict_json["table10_fib_cnot"][key]
        w = [int(x) for x in entry["word"]]
        u6 = eval_word(w, fg6)
        leak = float(np.linalg.norm(pi_l @ u6 @ pi_c, ord="fro") ** 2)
        assert abs(leak - float(entry["leakage"])) < 1e-12
        # Confirm first 6 entries appear verbatim in generated_table10.tex
        prefix = ", ".join(str(x) for x in w[:6])
        assert prefix in t10_tex

