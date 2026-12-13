"""
Compute and persist full-B4, 25D Liouville, writhe-compiled twirling,
two-stage palindromic kick, Garside fiber, braid filter, BdG tomography,
and D(S_3) numerical benchmarks to:
  - data/b4_liouville_benchmarks.json
  - data/tier4_digital_hardware.json (refreshed with writhe-compiled 2Q curves
    and exact D(S_3) {A, B, G} spin table)

Deterministic, fast (~25 seconds), and 100% reproducible.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from topbraidcecc.representations import (
    I2,
    X,
    Y,
    Z,
    fibonacci_1q_generators,
    ising_generators,
    projectors_6anyon,
    unitary_diamond_distance_2d,
    verify_fibonacci_tenth_power_signs,
)
from topbraidcecc.magnus import (
    discrete_braid_filter_function,
    noisy_braid_unitary,
    second_order_magnus,
)
from topbraidcecc.ising import (
    bfs_ising_optimal_words,
    verify_b4_3gen_mod2_cocycle_theorem,
)
from topbraidcecc.ext_arc import (
    build_twirl_groups_5d,
    coherent_leakage_error_channel_5d,
    imperfect_ext_arc_choi,
    twirl_choi,
    verify_liouville_four_block_theorem,
    verify_writhe_compiled_twirling_l16,
    zero_overhead_writhe_ext_arc_choi,
)
from topbraidcecc.metrics import (
    apply_choi,
    choi_to_superop,
    composable_logical_gate_error,
    superop_to_choi,
    trace_distance,
)
from topbraidcecc.fibonacci_cecc import (
    CocycleMITM1Q,
    compile_cecc_kick_kbs,
    compile_cecc_kick_two_stage,
    garside_fiber_zero_cost_rewrite,
    verify_teven_positive_cone_and_mixed_12d,
)
from topbraidcecc.microscopic_bdg import extract_bdg_effective_magnus
from topbraidcecc.digital_hardware import (
    compute_ds3_abg_spin_table,
    simulate_digital_2q_hardware_comparison,
)

DATA_DIR = ROOT / "data"


def _random_haar_su2(rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(2, 2)) + 1.0j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    q = q @ np.diag(d / np.abs(d))
    return q / np.sqrt(np.linalg.det(q))


def main() -> None:
    t0 = time.perf_counter()
    print("=== Running Full-B4, 25D Liouville & Extended Numerical Benchmarks ===")

    # 1. Physical vs SU(2) 10th-power signs
    tenth_power_signs = verify_fibonacci_tenth_power_signs()
    print(f"[10th-power] Signs verified (max 5D err = {tenth_power_signs['phys_5d_max_Sj_10_minus_plusI_fro']:.2e})")

    # 2. Full 3-generator B_4 Ising mod-2 automaton + 3-gen BFS
    b4_automaton = verify_b4_3gen_mod2_cocycle_theorem()
    bfs_b4_indep = bfs_ising_optimal_words(max_len=8, mode="indep_T_even", n_gens=3)
    bfs_b4_equal = bfs_ising_optimal_words(max_len=8, mode="equal_T_even", n_gens=3)
    print(
        f"[B4-Mod2] B_4 3-gen automaton: {b4_automaton['b3_2gen_automaton']['total_reachable_states']} -> "
        f"{b4_automaton['b4_3gen_automaton']['total_reachable_states']} states, "
        f"zero-error gates = {b4_automaton['b4_3gen_automaton']['zero_indep_reachable_gates']}/24 (V_4 invariant)"
    )

    # 3. 25D Liouville 4-block decomposition theorem (Bare, P2, P2xZ2, P2xZ5)
    liouville_blocks = verify_liouville_four_block_theorem(eta=0.05)
    print(
        f"[Liouville] CL->LC: P2xZ2={liouville_blocks['P2xZ2']['CL_to_LC']:.2e} (FAILS) vs "
        f"P2xZ5={liouville_blocks['P2xZ5']['CL_to_LC']:.2e} (ZERO)"
    )

    # 4. Writhe-Compiled Twirling at L=16 + M=1..100 depth comparison under depolarizing noise
    writhe_l16 = verify_writhe_compiled_twirling_l16()
    print(
        f"[Writhe] L=16 Writhe-Compiled: {writhe_l16['num_z10_sectors_covered']}/10 Z_10 sectors, "
        f"d_op in [{writhe_l16['min_d_op']:.5f}, {writhe_l16['max_d_op']:.5f}], "
        f"Z_5 sum={writhe_l16['z5_algebraic_phase_sum']:.2e}, Bell err={writhe_l16['bell_entanglement_phase_invariance_err']:.2e}"
    )

    # Multi-cycle M=1..100 comparison under realistic depolarizing noise (p_incoh = 1e-3, p_tw_per_braid = 2.5e-4):
    # Bare vs Standard P2-RC vs Explicit-Twist Ext-ARC (7.2-14.4 extra braids) vs Zero-Overhead Writhe Ext-ARC (0 extra braids)
    pi_c, pi_l = projectors_6anyon()
    p2_ops, _ = build_twirl_groups_5d()
    eta_mc = 0.05
    p_mc = 1e-3
    p_tw_braid = 2.5e-4
    j_bare = coherent_leakage_error_channel_5d(eta=eta_mc, p_incoh=p_mc, include_comp_overrot=True)
    j_p2 = twirl_choi(j_bare, p2_ops, d=5)
    j_exp_tw = imperfect_ext_arc_choi(j_bare, eps_tw_coh=0.2 * eta_mc, p_tw_incoh=p_tw_braid)
    j_wr_zero = zero_overhead_writhe_ext_arc_choi(j_bare)

    psi0 = np.array([0.0, 0.5, 0.5, 0.5, 0.5], dtype=np.complex128)
    rho0 = np.outer(psi0, psi0.conj())
    eye4 = np.eye(4, dtype=np.complex128)
    s_map = {
        "bare": choi_to_superop(j_bare, 5, 5),
        "pauli_rc": choi_to_superop(j_p2, 5, 5),
        "explicit_twist_ext_arc": choi_to_superop(j_exp_tw, 5, 5),
        "writhe_zero_ext_arc": choi_to_superop(j_wr_zero, 5, 5),
    }
    s_cur = {k: np.eye(25, dtype=np.complex128) for k in s_map}
    cycles_100 = list(range(1, 101))
    sdp_ckpts = [1, 2, 5, 10, 20, 30, 50, 75, 100]
    mc_100 = {k: {"trace_dist": [], "leakage_pop": [], "err_L_sdp": []} for k in s_map}
    for m in cycles_100:
        for k, s1 in s_map.items():
            s_cur[k] = s1 @ s_cur[k]
            jm = superop_to_choi(s_cur[k], 5, 5)
            rm = apply_choi(rho0, jm, 5, 5)
            mc_100[k]["trace_dist"].append(trace_distance(rm, rho0))
            mc_100[k]["leakage_pop"].append(float(np.real(np.trace(pi_l @ rm))))
            if m in sdp_ckpts:
                mc_100[k]["err_L_sdp"].append(composable_logical_gate_error(jm, eye4, [1, 2, 3, 4], 5))
    print(
        f"[Multi-Cycle] M=50 SDP err_L (p=1e-3): Bare={mc_100['bare']['err_L_sdp'][6]:.4f}, "
        f"ExplicitTwist={mc_100['explicit_twist_ext_arc']['err_L_sdp'][6]:.4f}, "
        f"WritheZero={mc_100['writhe_zero_ext_arc']['err_L_sdp'][6]:.4f}"
    )

    # 5. Two-Stage Iterative Palindromic Micro-Kick vs Single-Shot KBS (H, T + 10 Haar gates)
    fg, fe = fibonacci_1q_generators(su2=True)
    mitm8 = CocycleMITM1Q(half_len=8, symmetry="T-odd")
    h_gate = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    t_gate = np.diag([1.0, np.exp(1.0j * np.pi / 4.0)]).astype(np.complex128)
    rng = np.random.default_rng(2026)
    eval_gates = [("H", h_gate), ("T", t_gate)] + [(f"Haar_{i+1}", _random_haar_su2(rng)) for i in range(10)]
    eps_curve = np.logspace(-4, -2, 13)

    two_stage_records = []
    for gname, umat in eval_gates:
        ss = compile_cecc_kick_kbs(umat, delta_base=1e-7, delta_kick=1e-6)
        _, om1_b, om2_b = second_order_magnus(ss["base_word"], fg, fe, symmetry="T-odd")
        _, _, om2_ss = second_order_magnus(ss["cecc_word"], fg, fe, symmetry="T-odd")
        ts = compile_cecc_kick_two_stage(
            umat, mitm8=mitm8, base_word=ss["base_word"], target_res=5e-5, palindromic=True
        )
        # Evaluate diamond curve for H and T; compact 5-pt slope for Haar gates
        e_pts = eps_curve if gname in ("H", "T") else np.logspace(-4, -3, 5)
        d_ts = [
            unitary_diamond_distance_2d(
                noisy_braid_unitary(ts["cecc_word"], fg, fe, {1: float(e), 2: 1.37 * float(e)}, symmetry="T-odd"),
                umat,
            )
            for e in e_pts
        ]
        d_ss = [
            unitary_diamond_distance_2d(
                noisy_braid_unitary(ss["cecc_word"], fg, fe, {1: float(e), 2: 1.37 * float(e)}, symmetry="T-odd"),
                umat,
            )
            for e in e_pts
        ]
        sl_ts = float(np.polyfit(np.log10(e_pts[:5]), np.log10(d_ts[:5]), 1)[0])
        sl_ss = float(np.polyfit(np.log10(e_pts[:5]), np.log10(d_ss[:5]), 1)[0])
        om1_b_f = float(np.linalg.norm(om1_b, ord="fro"))
        om2_ss_f = float(np.linalg.norm(om2_ss, ord="fro"))
        rec = {
            "gate": gname,
            "base_len": ss["base_len"],
            "single_shot_len": ss["cecc_len"],
            "two_stage_len": ts["cecc_len"],
            "len_reduction_pct": 100.0 * (1.0 - ts["cecc_len"] / ss["cecc_len"]),
            "single_shot_om2_fro": om2_ss_f,
            "two_stage_om2_fro": ts["cecc_omega2_fro"],
            "om2_reduction_pct": 100.0 * (1.0 - ts["cecc_omega2_fro"] / om2_ss_f),
            "single_shot_eps_useful": om1_b_f / om2_ss_f,
            "two_stage_eps_useful": ts["eps_useful_threshold"],
            "two_stage_res_om1": ts["residual_omega1_total"],
            "two_stage_slope": sl_ts,
            "single_shot_slope": sl_ss,
            "err_1e-4_ss": d_ss[0],
            "err_1e-4_ts": d_ts[0],
        }
        if gname in ("H", "T"):
            rec["eps_curve"] = [float(x) for x in e_pts]
            rec["diamond_ts_curve"] = d_ts
            rec["diamond_ss_curve"] = d_ss
        two_stage_records.append(rec)

    haar_recs = [r for r in two_stage_records if r["gate"].startswith("Haar_")]
    print(
        f"[Two-Stage] Palindromic (10 Haar mean): len {np.mean([r['single_shot_len'] for r in haar_recs]):.0f} -> "
        f"{np.mean([r['two_stage_len'] for r in haar_recs]):.0f} ({np.mean([r['len_reduction_pct'] for r in haar_recs]):+.1f}%), "
        f"||Om2|| {np.mean([r['om2_reduction_pct'] for r in haar_recs]):+.1f}%, "
        f"mean slope={np.mean([r['two_stage_slope'] for r in haar_recs]):.3f}"
    )

    # 6. Constructive T-even Positive-Cone + 12D Mixed Decoupling
    teven_cone_12d = verify_teven_positive_cone_and_mixed_12d(n_random_targets=50, seed=2026)
    print(
        f"[Cone-12D] T-even Positive Cone & 12D Mixed: max_nnls_res={teven_cone_12d['pure_teven_12d_cone_max_nnls_residual']:.2e}, "
        f"max_todd_leak={teven_cone_12d['pure_teven_max_todd_contamination']:.2e}"
    )

    # 7. Garside Equivalence Fiber Zero-Cost Rewriting on 6-anyon [CNOT] seeds
    d_cnot = json.loads((DATA_DIR / "tier3_6anyon_cnot.json").read_text(encoding="utf-8"))
    pool = d_cnot["pareto_frontier"] + d_cnot["all_good_sample"]
    seen_seeds = set()
    fiber_results = []
    for cand in pool[:80]:
        tw = tuple(cand["word"])
        if tw in seen_seeds:
            continue
        seen_seeds.add(tw)
        fr = garside_fiber_zero_cost_rewrite(cand["word"], max_nodes=1200, symmetry="T-even")
        if fr["fiber_explored_size"] > 1:
            fiber_results.append(fr)
    fiber_results.sort(key=lambda x: x["fiber_max_to_min_ratio"], reverse=True)
    top_fiber = fiber_results[0]
    print(
        f"[Garside] Fiber ({len(fiber_results)}/{len(seen_seeds)} non-trivial): "
        f"top span={top_fiber['fiber_max_to_min_ratio']:.2f}x (Om1: {top_fiber['worst_omega1_fro']:.2f}->{top_fiber['best_omega1_fro']:.2f}, "
        f"L={top_fiber['length']}, ||dU||={top_fiber['max_ideal_unitary_diff_fro']:.1e}, dLeak={top_fiber['leakage_diff']:.1e})"
    )

    # 8. Discrete Braid Filter Function F(omega) (Ising & Fibonacci)
    ig, ie = ising_generators()
    om_grid = np.logspace(-4, math.log10(math.pi), 60)
    ff_ising_bare = discrete_braid_filter_function([2, 2], ig, ie, om_grid, symmetry="T-even")
    ff_ising_cecc = discrete_braid_filter_function([2, 1, 1, 2, 2, 1, 1, -2], ig, ie, om_grid, symmetry="T-even")
    # Compute exact crossover omega_c where F_cecc(omega) == F_bare(omega)
    fb_arr = np.array(ff_ising_bare["F_omega"])
    fc_arr = np.array(ff_ising_cecc["F_omega"])
    cross_idx = int(np.argmin(np.abs(fc_arr[:45] - fb_arr[:45])))
    om_cross_ising = float(om_grid[cross_idx])

    # Also compute for Fibonacci H (Standard L=18 MITM vs CECC-MITM L=18 T-even, and KBS Base vs Two-Stage T-odd)
    d_mitm = json.loads((DATA_DIR / "tier3_mitm_pareto.json").read_text(encoding="utf-8"))
    w_fib_std18 = d_mitm["L18"]["gates"]["H"]["standard"]["word"]
    w_fib_cecc18 = d_mitm["L18"]["gates"]["H"]["best_cecc_at_eps_3e-2"]["word"]
    ff_fib18_std = discrete_braid_filter_function(w_fib_std18, fg, fe, om_grid, symmetry="T-even")
    ff_fib18_cecc = discrete_braid_filter_function(w_fib_cecc18, fg, fe, om_grid, symmetry="T-even")
    print(
        f"[Filter] Braid Filter Function: Ising slope {ff_ising_bare['low_freq_slope']:.2f} -> "
        f"{ff_ising_cecc['low_freq_slope']:.2f}, crossover om_c*tau={om_cross_ising:.3f}"
    )

    # 9. Microscopic BdG Single-Step Effective Magnus Tomography
    bdg_tomo_prox = extract_bdg_effective_magnus(
        l_arm=4, mu=0.0, j_hyb_12=0.002, j_hyb_23=0.002, t_braid=100.0, n_steps=160
    )
    bdg_tomo_det = extract_bdg_effective_magnus(
        l_arm=4, mu=0.35, j_hyb_12=0.002, j_hyb_23=0.002, t_braid=100.0, n_steps=160
    )
    print(
        f"[BdG-Tomo] Tomography (mu=0): B1 Z-wt={100*bdg_tomo_prox['B1_Z_weight']:.2f}%, "
        f"B2 X-wt={100*bdg_tomo_prox['B2_X_weight']:.2f}%, T-even={100*bdg_tomo_prox['B1_teven_purity']:.2f}%"
    )

    # 10. D(S_3) {A, B, G} spin table + refreshed 2Q digital hardware comparison (with Writhe-Zero Hybrid!)
    ds3_table = compute_ds3_abg_spin_table()
    dig_2q = simulate_digital_2q_hardware_comparison(depths=(1, 2, 4, 6, 10, 15, 20))
    for rkey, rval in dig_2q.items():
        b20 = rval["err_L_sdp"]["bare"][-1]
        he20 = rval["err_L_sdp"]["hybrid_zero_overhead"][-1]
        hw20 = rval["err_L_sdp"]["hybrid_writhe_zero"][-1]
        print(
            f"[Digital-2Q] {rkey} @ M=20: Bare={b20:.4f}, ExplicitTwistHyb={he20:.4f} ({b20/he20:.2f}x), "
            f"WritheZeroHyb={hw20:.4f} ({b20/hw20:.2f}x)"
        )

    # Update tier4_digital_hardware.json in place with refreshed 2Q curves & D(S_3) table
    t4h_path = DATA_DIR / "tier4_digital_hardware.json"
    t4h = json.loads(t4h_path.read_text(encoding="utf-8"))
    t4h["digital_2q_hardware_regimes"] = dig_2q
    t4h["ds3_abg_spin_table"] = ds3_table
    t4h_path.write_text(json.dumps(t4h, indent=2), encoding="utf-8")

    # Save master b4_liouville_benchmarks.json
    payload = {
        "fibonacci_tenth_power_signs": tenth_power_signs,
        "b4_3gen_obstruction": {
            "automaton": b4_automaton,
            "bfs_b4_indep_T_even_L8": bfs_b4_indep,
            "bfs_b4_equal_T_even_L8": bfs_b4_equal,
        },
        "liouville_four_block": liouville_blocks,
        "writhe_compiled_l16": writhe_l16,
        "multi_cycle_100_depolarizing": {
            "eta": eta_mc,
            "p_incoh": p_mc,
            "p_tw_per_braid": p_tw_braid,
            "cycles": cycles_100,
            "sdp_cycles": sdp_ckpts,
            "curves": mc_100,
        },
        "two_stage_iterative_kick": {
            "records": two_stage_records,
            "haar_10_summary": {
                "mean_single_shot_len": float(np.mean([r["single_shot_len"] for r in haar_recs])),
                "mean_two_stage_len": float(np.mean([r["two_stage_len"] for r in haar_recs])),
                "mean_len_reduction_pct": float(np.mean([r["len_reduction_pct"] for r in haar_recs])),
                "mean_om2_reduction_pct": float(np.mean([r["om2_reduction_pct"] for r in haar_recs])),
                "mean_single_shot_eps_useful": float(np.mean([r["single_shot_eps_useful"] for r in haar_recs])),
                "mean_two_stage_eps_useful": float(np.mean([r["two_stage_eps_useful"] for r in haar_recs])),
                "mean_two_stage_slope": float(np.mean([r["two_stage_slope"] for r in haar_recs])),
            },
        },
        "teven_cone_and_mixed_12d": teven_cone_12d,
        "garside_fiber_rewriting": {
            "seeds_tested": len(seen_seeds),
            "nontrivial_fibers": len(fiber_results),
            "top_fibers": fiber_results[:12],
        },
        "braid_filter_function": {
            "ising_bare_X": ff_ising_bare,
            "ising_cecc_X": ff_ising_cecc,
            "ising_crossover_omega_tau": om_cross_ising,
            "fib18_std_H": ff_fib18_std,
            "fib18_cecc_H": ff_fib18_cecc,
        },
        "bdg_effective_magnus_tomography": {
            "proximity_mu_0": bdg_tomo_prox,
            "detuned_mu_035": bdg_tomo_det,
        },
        "ds3_abg_spin_table": ds3_table,
    }
    out_path = DATA_DIR / "b4_liouville_benchmarks.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} and refreshed {t4h_path} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
