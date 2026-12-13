"""
Exact Numerical Audit Script: prints every verified metric from data/*.json
for strict 1-to-1 consistency with the Quantum manuscript (paper/main.tex).
"""

from __future__ import annotations

import json
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    t1 = json.loads((D / "tier1_algebra.json").read_text(encoding="utf-8"))
    t2 = json.loads((D / "tier2_ising.json").read_text(encoding="utf-8"))
    t3k = json.loads((D / "tier3_fibonacci_kbs.json").read_text(encoding="utf-8"))
    t3m = json.loads((D / "tier3_mitm_pareto.json").read_text(encoding="utf-8"))
    t3c = json.loads((D / "tier3_6anyon_cnot.json").read_text(encoding="utf-8"))
    t4e = json.loads((D / "tier4_ext_arc.json").read_text(encoding="utf-8"))
    t4p = json.loads((D / "tier4_phase_diagram.json").read_text(encoding="utf-8"))
    t4b = json.loads((D / "tier4_bdg_yjunction.json").read_text(encoding="utf-8"))
    t4h = json.loads((D / "tier4_digital_hardware.json").read_text(encoding="utf-8"))

    print("=== TIER 1: ALGEBRA ===")
    for k, v in t1["artin_relations"].items():
        print(f"  Artin {k}: max_unitary={v['max_unitary_err']:.2e}, max_far={v['max_far_comm_err']:.2e}, max_yb={v['max_yb_err']:.2e}")
    yb = t1["yang_baxter_breaking"]
    print(f"  YB Ising T-even={yb['ising_T_even']['magnus_diff_fro']:.4f}, unif-Z={yb['ising_uniform_Z']['magnus_diff_fro']:.4f}")
    print(f"  YB Fib1Q T-even={yb['fib1q_T_even']['magnus_diff_fro']:.4f}, T-odd={yb['fib1q_T_odd']['magnus_diff_fro']:.4f}, unif-Z={yb['fib1q_uniform_Z']['magnus_diff_fro']:.4f}")
    print(f"  YB Fib6A full={yb['fib6a_232_vs_323_T_even']['magnus_diff_fro']:.4f}, cross={yb['fib6a_232_vs_323_T_even']['cross_block_PiL_dOmega_PiC_fro']:.4f}")
    cc = t1["cocycle_check"]
    print(f"  Cocycle W_err={cc['unitary_err_fro']:.2e}, Om_err={cc['omega1_err_fro']:.2e}, trunc(1e-4)={cc['truncation_residual_eps_1e-4']:.2e}")
    fk = t1["fibonacci_kicks"]
    print(f"  Fib B1^10+I={fk['B1_pow10_plus_I_fro']:.2e}, B2^10+I={fk['B2_pow10_plus_I_fro']:.2e}")
    print(f"  Kick1: |v1|={fk['kick1_v1_norm']:.6f}, |v2|={fk['kick1_v2_norm']:.2e}; Kick2: |v1|={fk['kick2_v1_norm']:.2e}, |v2|={fk['kick2_v2_norm']:.6f}")
    rt = t1["ribbon_twist_6anyon"]
    print(f"  Ribbon T_q1: off_diag={rt['off_diag_fro']:.2e}, roots_sum={rt['order5_roots_sum_abs']:.2e}, comp_unif={rt['comp_uniformity_err']:.2e}")

    print("\n=== TIER 2: ISING ===")
    for k in ("bfs_indep_T_even_allow_bt", "bfs_indep_T_even", "bfs_equal_T_even", "bfs_indep_T_odd"):
        print(f"  {k}: " + ", ".join(f"{g}(L={v['length']}):{v['word']}" for g, v in t2[k]["gates"].items()))
    print(f"  uniform_3axis (L<=12): {t2['bfs_uniform_3axis']['num_reachable_gates']} gates (all in A4)")
    sc = t2["ising_X_scaling"]
    print(f"  Ising X slopes: bare={sc['slope_bare']:.4f}, cecc={sc['slope_cecc']:.4f}, max_sdp_diff={sc['max_sdp_vs_analytic_err']:.2e}")
    for ek, b in sc["benchmarks"].items():
        print(f"    eps={ek}: bare={b['bare_diamond']:.4e}, cecc={b['cecc_diamond']:.4e}, ratio={b['suppression_factor']:.1f}x")

    print("\n=== TIER 3A: FIBONACCI KBS CECC-KICK ===")
    for g in ("H", "T"):
        d = t3k["named_gates"][g]
        print(
            f"  {g}: base_L={d['base_len']} (err={d['base_ideal_err']:.2e}, s={d['curve_base']['slope_to_target']:.3f}) | "
            f"rough_L={d['cecc_rough_len']} (resOm1={d['residual_omega1_rough']:.3f}, s={d['curve_cecc_rough']['slope_to_target']:.3f}, eps*={d['eps_star_rough_pred']:.2e}) | "
            f"kbs_L={d['cecc_kbs_len']} (resOm1={d['residual_omega1_kbs']:.2e}, s={d['curve_cecc_kbs']['slope_to_target']:.4f}, supp@1e-4={d['suppression_at_1e-4']:.1f}x)"
        )
    h100 = t3k["haar_100"]
    sl = sorted(r["slope_cecc_target"] for r in h100["records"])
    n03 = sum(1 for x in sl if abs(x - 2.0) <= 0.03)
    n05 = sum(1 for x in sl if abs(x - 2.0) <= 0.05)
    print(
        f"  Haar 100: mean={h100['slope_target_mean']:.4f} +/- {h100['slope_target_std']:.4f}, "
        f"median={h100['slope_target_median']:.4f}, IQR=[{sl[24]:.4f}, {sl[74]:.4f}], "
        f"in 2+/-0.03: {n03}/100, in 2+/-0.05: {n05}/100, med_supp@1e-4={h100['median_suppression_1e-4']:.1f}x, "
        f"mean_len: {h100['mean_base_len']:.1f} -> {h100['mean_cecc_len']:.1f}"
    )

    print("\n=== TIER 3B: MITM L=18 & L=20 ===")
    for lk in ("L18", "L20"):
        for g in ("H", "T"):
            gd = t3m[lk]["gates"][g]
            st, ce = gd["standard"], gd["best_cecc_at_eps_3e-2"]
            print(
                f"  {lk} {g}: std(d={st['ideal_diamond_err']:.4f}, Om1={st['omega1_total']:.3f}, tot@3e-2={st['total_err_vs_eps']['3e-02']:.4f}) | "
                f"cecc(d={ce['ideal_diamond_err']:.4f}, Om1={ce['omega1_total']:.3f}, tot@3e-2={ce['total_err_vs_eps']['3e-02']:.4f}) | coh_red={gd['coherent_error_reduction_factor']:.2f}x"
            )

    print("\n=== TIER 3C: 6-ANYON [CNOT] PARETO ===")
    print(f"  Pareto count={t3c['pareto_frontier_count']} from {t3c['good_candidates_count']} hits")
    bs, bc = t3c["best_standard_cnot"], t3c["best_cecc_cnot"]
    print(f"  Best Std : L={bs['length']}, d_CNOT={bs['d_cnot']:.5f}, leak={bs['leakage']:.5f}, Om1={bs['omega1_fro']:.3f}, word={bs['word']}")
    print(f"  Best CECC: L={bc['length']}, d_CNOT={bc['d_cnot']:.5f}, leak={bc['leakage']:.5f}, Om1={bc['omega1_fro']:.3f}, word={bc['word']}")

    print("\n=== TIER 4A: EXT-ARC & PHASE DIAGRAM ===")
    ps = t4e["pure_sigma3_multi_cycle"]["states"]
    print(
        f"  Pure-s3 1-cyc coh |++>: bare={ps['state_plusplus']['bare']['leakage_coh'][0]:.3e}, "
        f"P2={ps['state_plusplus']['pauli_rc']['leakage_coh'][0]:.3e}, Ext={ps['state_plusplus']['ext_arc']['leakage_coh'][0]:.3e}"
    )
    print(
        f"  Pure-s3 20-cyc |++> TD: bare={ps['state_plusplus']['bare']['trace_dist'][19]:.4f}, "
        f"ext={ps['state_plusplus']['ext_arc']['trace_dist'][19]:.4f} "
        f"({ps['state_plusplus']['bare']['trace_dist'][19]/ps['state_plusplus']['ext_arc']['trace_dist'][19]:.2f}x)"
    )
    print(
        f"  Pure-s3 20-cyc |11> leak: bare={ps['state_11']['bare']['leakage_pop'][19]:.4f}, "
        f"ext={ps['state_11']['ext_arc']['leakage_pop'][19]:.4f} "
        f"({ps['state_11']['bare']['leakage_pop'][19]/ps['state_11']['ext_arc']['leakage_pop'][19]:.2f}x)"
    )
    print(
        f"  Pure-s3 20-cyc Pi_C/4 leak: bare={ps['state_mixed_comp']['bare']['leakage_pop'][19]:.4f}, "
        f"ext={ps['state_mixed_comp']['ext_arc']['leakage_pop'][19]:.4f} "
        f"({ps['state_mixed_comp']['bare']['leakage_pop'][19]/ps['state_mixed_comp']['ext_arc']['leakage_pop'][19]:.2f}x)"
    )
    sc4 = t4e["multi_cycle"]["single_cycle_metrics"]
    print(
        f"  Multi-term 1-cyc DLM: L1={sc4['ext_arc']['L1_leakage']:.6f}, L2={sc4['ext_arc']['L2_seepage']:.6f}, "
        f"u_bare={sc4['bare']['unitarity_5d']:.5f}, u_ext={sc4['ext_arc']['unitarity_5d']:.5f}, "
        f"errL_bare={sc4['bare']['err_L_sdp']:.4f}, errL_ext={sc4['ext_arc']['err_L_sdp']:.4f}"
    )
    hyb = t4e["hybrid_cecc_ext_arc"]
    i20 = hyb["sdp_cycles"].index(20)
    print(
        f"  Hybrid 20-cyc SDP err_L: bare={hyb['curves']['bare']['err_L_sdp'][i20]:.4f}, "
        f"ext={hyb['curves']['ext_arc']['err_L_sdp'][i20]:.4f}, "
        f"cecc={hyb['curves']['cecc_only']['err_L_sdp'][i20]:.4f}, "
        f"hybrid={hyb['curves']['hybrid_noisy_twirl']['err_L_sdp'][i20]:.4f} "
        f"({hyb['curves']['bare']['err_L_sdp'][i20]/hyb['curves']['hybrid_noisy_twirl']['err_L_sdp'][i20]:.1f}x)"
    )
    import numpy as np
    dense_p = D / "dense_viz_cache.json"
    if dense_p.exists():
        pd32 = json.loads(dense_p.read_text(encoding="utf-8"))["phase_diagram_32x32"]
        print(
            f"  SDP Phase Diagram: max_ext_gain(9x9)={np.max(t4p['gain_ext_arc']):.2f}x, "
            f"max_hybrid_gain(9x9)={np.max(t4p['gain_hybrid']):.2f}x, "
            f"max_hybrid_gain(32x32)={np.max(pd32['gain_hybrid']):.2f}x"
        )
    else:
        print(f"  SDP Phase Diagram: max_ext_gain={np.max(t4p['gain_ext_arc']):.2f}x, max_hybrid_gain={np.max(t4p['gain_hybrid']):.2f}x")

    print("\n=== TIER 4B: BDG + ULE + DIGITAL HARDWARE ===")
    for tb_v in (200.0, 320.0, 500.0, 800.0):
        r = [x for x in t4b["tb_plateau_sweep"] if x["T_b"] == tb_v][0]
        print(f"  BdG T_b={tb_v:5.1f}: bare={r['bare_infid_mean']:.3e}, cecc={r['cecc_infid_mean']:.3e}, gain={r['infid_reduction_factor']:.2f}x")
    print(f"  ULE QP: gain@1e-6={t4b['ule_poisoning_sweep']['records'][0]['gain']:.1f}x, breakeven={t4b['ule_poisoning_sweep']['breakeven_gamma_qp']:.3e}")
    d1 = t4h["digital_1q_zero_overhead_mitm"]["profiles"]
    for k, v in d1.items():
        print(f"  Dig 1Q {k} @ eps=0.03: std={v['diamond_std_sdp'][4]:.4f}, cecc={v['diamond_cecc_sdp'][4]:.4f}, gain={v['gain_ratio'][4]:.2f}x")
    d2 = t4h["digital_2q_hardware_regimes"]
    for k, v in d2.items():
        b20 = v["err_L_sdp"]["bare"][-1]
        h20 = v["err_L_sdp"]["hybrid_zero_overhead"][-1]
        hw20 = v["err_L_sdp"].get("hybrid_writhe_zero", [h20])[-1]
        print(
            f"  Dig 2Q {k} @ M=20: bare={b20:.4f}, exp_twist_hyb={h20:.4f} ({b20/h20:.2f}x), "
            f"writhe_zero_hyb={hw20:.4f} ({b20/hw20:.2f}x)"
        )
    ds3 = t4h["ds3_quantum_double_generalization"]
    print(f"  D(S_3) Z_3: bare={ds3['bare_leakage_coherence']:.3e}, P3={ds3['P3_rc_leakage_coherence']:.3e}, Ext={ds3['DS3_ribbon_ext_arc_coherence']:.3e}")

    rt_path = D / "b4_liouville_benchmarks.json"
    if rt_path.exists():
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
        print("\n=== FULL-B4, 25D LIOUVILLE & EXTENDED BENCHMARKS ===")
        s10 = rt["fibonacci_tenth_power_signs"]
        print(
            f"  10th-power signs: phys_2D_B1={s10['phys_2d_B1_10_minus_plusI_fro']:.2e} (+I), "
            f"phys_5D_max={s10['phys_5d_max_Sj_10_minus_plusI_fro']:.2e} (+I), "
            f"su2_2D_B1={s10['su2_2d_B1_10_minus_minusI_fro']:.2e} (-I)"
        )
        b4 = rt["b4_3gen_obstruction"]["automaton"]
        print(
            f"  B_4 3-gen automaton: {b4['b3_2gen_automaton']['total_reachable_states']} -> "
            f"{b4['b4_3gen_automaton']['total_reachable_states']} states, "
            f"indep={b4['b4_3gen_automaton']['zero_indep_reachable_gates']}/24, "
            f"equal={b4['b4_3gen_automaton']['zero_equal_reachable_gates']}/24 (V4 invariant)"
        )
        lv = rt["liouville_four_block"]
        for gk in ("bare", "P2", "P2xZ2", "P2xZ5"):
            r = lv[gk]
            print(
                f"  Liouville {gk:6s}: CC->LC={r['CC_to_LC']:.2e}, LC->CC={r['LC_to_CC']:.2e}, "
                f"CL->LC={r['CL_to_LC']:.2e}, LC->LC={r['LC_to_LC']:.2e}"
            )
        wr = rt["writhe_compiled_l16"]
        print(
            f"  Writhe L=16: {wr['num_z10_sectors_covered']}/10 sectors, d_op=[{wr['min_d_op']:.5f}, {wr['max_d_op']:.5f}], "
            f"Z5_sum={wr['z5_algebraic_phase_sum']:.2e}, Z2_sum={wr['z2_algebraic_phase_sum']:.2e}, "
            f"Bell_err={wr['bell_entanglement_phase_invariance_err']:.2e}"
        )
        ts = rt["two_stage_iterative_kick"]["haar_10_summary"]
        print(
            f"  Two-Stage (10 Haar): len {ts['mean_single_shot_len']:.0f} -> {ts['mean_two_stage_len']:.0f} "
            f"({ts['mean_len_reduction_pct']:+.1f}%), ||Om2|| {ts['mean_om2_reduction_pct']:+.1f}%, "
            f"eps_useful {ts['mean_single_shot_eps_useful']:.4f} -> {ts['mean_two_stage_eps_useful']:.4f}, "
            f"slope={ts['mean_two_stage_slope']:.3f}"
        )
        cn = rt["teven_cone_and_mixed_12d"]
        print(
            f"  T-even Cone & 12D Mixed: max_res={cn['pure_teven_12d_cone_max_nnls_residual']:.2e}, "
            f"todd_leak={cn['pure_teven_max_todd_contamination']:.2e}, active_rays<={cn['caratheodory_max_active_rays_observed']}"
        )
        gf = rt["garside_fiber_rewriting"]["top_fibers"][0]
        print(
            f"  Garside Fiber top: span={gf['fiber_max_to_min_ratio']:.2f}x "
            f"(Om1 {gf['worst_omega1_fro']:.2f}->{gf['best_omega1_fro']:.2f}, L={gf['length']}, "
            f"||dU||={gf['max_ideal_unitary_diff_fro']:.1e}, dLeak={gf['leakage_diff']:.1e})"
        )
        ff = rt["braid_filter_function"]
        print(
            f"  Filter F(w): Ising slope {ff['ising_bare_X']['low_freq_slope']:.2f} -> "
            f"{ff['ising_cecc_X']['low_freq_slope']:.2f}, om_c*tau={ff['ising_crossover_omega_tau']:.3f}"
        )
        bt = rt["bdg_effective_magnus_tomography"]["proximity_mu_0"]
        print(
            f"  BdG Tomo (mu=0): B1 Z={100*bt['B1_Z_weight']:.2f}%, B2 X={100*bt['B2_X_weight']:.2f}%, "
            f"T-even={100*bt['B1_teven_purity']:.2f}%"
        )
        ds3t = rt["ds3_abg_spin_table"]
        print(
            f"  D(S_3) {{A,B,G}}: S_err={ds3t['s_matrix_unitarity_err']:.2e}, "
            f"G x G = {' + '.join(ds3t['G_x_G_fusion'])}, closed={ds3t['ABG_closed_subcategory']}"
        )


if __name__ == "__main__":
    main()
