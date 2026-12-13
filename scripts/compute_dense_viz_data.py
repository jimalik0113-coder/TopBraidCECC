"""
High-Density Parallel Physics Data Generator for Precision-Instrument Figures.

Uses warm-started DPP parametric Watrous SDP row-sweeps across 4 worker processes
to generate high-resolution exact physical datasets in ~40s:
  1. 32x32 (1,024-point!) exact Watrous SDP 2D (eps_coh, p_incoh) Net-Gain Phase Map
  2. Dense 25-pt Theorem 5 imperfect-twirling SDP sweep & 30-cycle Hybrid SDP curve
  3. Dense 26-pt disorder-averaged Kitaev-chain Y-junction BdG adiabatic plateau,
     24-pt proximity hybridization sweep, and 45-pt 4D ULE poisoning curve
  4. Dense 25-pt 1Q digital hardware MITM & 20-cycle 2Q digital hardware SDP curves
  5. Exact 5x5 output density matrices |rho| (Bare, P2-RC, Ext-ARC) & 5x5 |Delta Omega_1|
  6. 96-pt continuous curves for Ising X diamond norm & coupling-asymmetry sweep,
     Magnus order-2 truncation across Ising/Fib1Q/Fib6A, and 70-pt L=18 MITM crossover.

Outputs deterministic JSON to data/dense_viz_cache.json without mutating Tier 1--4 audit JSONs.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import cvxpy as cp
from scipy.linalg import expm

from topbraidcecc import representations as rep
from topbraidcecc import magnus
from topbraidcecc.ext_arc import (
    build_twirl_groups_5d,
    coherent_leakage_error_channel_5d,
    imperfect_ext_arc_choi,
    twirl_choi,
)
from topbraidcecc.metrics import (
    apply_choi,
    choi_from_unitary,
    choi_to_superop,
    composable_logical_gate_error,
    superop_to_choi,
)
from topbraidcecc.microscopic_bdg import (
    evaluate_bdg_word_fidelity,
    evolve_single_bdg_braid,
    idle_ground_covariance_and_basis,
    simulate_ule_quasiparticle_poisoning,
)
from topbraidcecc.digital_hardware import (
    simulate_digital_1q_fibonacci_hardware,
    simulate_digital_2q_hardware_comparison,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def _make_dpp_sdp_solver():
    """Construct a reusable warm-started DPP Watrous SDP solver for 5D->4D err_L."""
    d_in, d_out = 4, 5
    n = d_in * d_out
    j_param = cp.Parameter((n, n), hermitian=True)
    lam = cp.Variable(nonneg=True)
    z0 = cp.Variable((n, n), hermitian=True)
    z1 = cp.Variable((n, n), hermitian=True)
    pt_expr = sum((z0 + z1)[a * d_in:(a + 1) * d_in, a * d_in:(a + 1) * d_in] for a in range(d_out))
    prob = cp.Problem(
        cp.Minimize(lam),
        [z0 >> 0, z1 >> 0, z0 - z1 == j_param, lam * np.eye(d_in) - pt_expr >> 0],
    )
    v_c = np.zeros((5, 4), dtype=np.complex128)
    for idx, b in enumerate((1, 2, 3, 4)):
        v_c[b, idx] = 1.0
    j_id = np.outer(v_c.ravel(), v_c.conj().ravel())

    def solve_err_l(j_5x5: np.ndarray, eps_tol: float = 1e-4) -> float:
        j_res = np.einsum("abcd,bi,dj->aicj", j_5x5.reshape(5, 5, 5, 5), v_c, v_c.conj()).reshape(20, 20)
        diff = j_res - j_id
        diff = 0.5 * (diff + diff.conj().T)
        scale = float(np.linalg.norm(diff, "fro"))
        if scale < 1e-15:
            return 0.0
        j_param.value = diff / scale
        prob.solve(solver=cp.SCS, eps=eps_tol, warm_start=True, max_iters=3000)
        if lam.value is None:
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)
        return float(lam.value * scale)

    return solve_err_l


def _sdp_phase_row(args: tuple[int, float, list[float], int]) -> tuple[int, list[float], list[float]]:
    ip, p, eps_list, depth_m = args
    solve_err_l = _make_dpp_sdp_solver()
    row_b, row_h = [], []
    # Sweep bare row first (smooth warm start)
    for eps in eps_list:
        j_b1 = coherent_leakage_error_channel_5d(eps, p_incoh=p)
        s_bm = np.linalg.matrix_power(choi_to_superop(j_b1, 5, 5), depth_m)
        row_b.append(solve_err_l(superop_to_choi(s_bm, 5, 5)))
    # Sweep hybrid row (smooth warm start)
    for eps in eps_list:
        eta_c = 4.0 * (eps ** 2)
        p_c = 1.0 - (1.0 - p) ** 3 if p > 0 else 0.0
        j_c1 = coherent_leakage_error_channel_5d(eta_c, p_incoh=p_c)
        j_h1 = imperfect_ext_arc_choi(j_c1, eps_tw_coh=eta_c, p_tw_incoh=0.25 * p)
        s_hm = np.linalg.matrix_power(choi_to_superop(j_h1, 5, 5), depth_m)
        row_h.append(solve_err_l(superop_to_choi(s_hm, 5, 5)))
    return ip, row_b, row_h


def _bdg_tb_point(args: tuple[float, list[list[float]]]) -> dict:
    tb, disorder_list = args
    l_arm = 4
    mu_val = 0.20
    j_hyb_12 = 1.6e-4
    j_hyb_23 = 1.37 * 1.6e-4
    w_bare = [2, 2]
    w_cecc = [2, 1, 1, 2, 2, 1, 1, -2]
    r_target_x = np.diag([1.0, -1.0, -1.0])
    n_steps = min(320, max(80, int(tb * 1.5)))

    bare_fids, cecc_fids = [], []
    for dis_raw in disorder_list:
        dis = np.array(dis_raw, dtype=float)
        v_q, c_bulk, _ = idle_ground_covariance_and_basis(l_arm=l_arm, mu=mu_val, j_max=0.8, disorder=dis)
        o_cache = {
            g: evolve_single_bdg_braid(
                g, l_arm=l_arm, mu=mu_val, t_braid=tb, n_steps=n_steps,
                j_max=0.8, j_hyb_12=j_hyb_12, j_hyb_23=j_hyb_23, disorder=dis,
            )
            for g in (1, 2, -2)
        }
        bare_fids.append(evaluate_bdg_word_fidelity(w_bare, o_cache, v_q, c_bulk, r_target_x)["avg_state_fidelity"])
        cecc_fids.append(evaluate_bdg_word_fidelity(w_cecc, o_cache, v_q, c_bulk, r_target_x)["avg_state_fidelity"])
    b_inf = 1.0 - float(np.mean(bare_fids))
    c_inf = 1.0 - float(np.mean(cecc_fids))
    return {
        "T_b": float(tb),
        "bare_infid_mean": b_inf,
        "cecc_infid_mean": c_inf,
        "bare_std": float(np.std(bare_fids)),
        "cecc_std": float(np.std(cecc_fids)),
        "gain": b_inf / max(c_inf, 1e-12),
    }


def _bdg_hyb_point(args: tuple[float, list[float]]) -> dict:
    jh, dis_raw = args
    l_arm = 4
    mu_val = 0.20
    dis = np.array(dis_raw, dtype=float)
    w_bare = [2, 2]
    w_cecc = [2, 1, 1, 2, 2, 1, 1, -2]
    r_target_x = np.diag([1.0, -1.0, -1.0])
    v_q, c_bulk, _ = idle_ground_covariance_and_basis(l_arm=l_arm, mu=mu_val, j_max=0.8, disorder=dis)
    o_cache = {
        g: evolve_single_bdg_braid(
            g, l_arm=l_arm, mu=mu_val, t_braid=200.0, n_steps=260,
            j_max=0.8, j_hyb_12=jh, j_hyb_23=1.37 * jh, disorder=dis,
        )
        for g in (1, 2, -2)
    }
    rb = evaluate_bdg_word_fidelity(w_bare, o_cache, v_q, c_bulk, r_target_x)["avg_infidelity"]
    rc = evaluate_bdg_word_fidelity(w_cecc, o_cache, v_q, c_bulk, r_target_x)["avg_infidelity"]
    return {"j_hyb": float(jh), "integrated_angle": float(jh * 200.0), "bare_infid": float(rb), "cecc_infid": float(rc)}


def compute_all_dense() -> None:
    t0 = time.perf_counter()
    n_workers = 4
    print(f"[DenseViz] Launching parallel dense physics sweeps ({n_workers} workers)...")

    # 1. Exact 5x5 matrices (Fig. 2b inset & Fig. 7a)
    f6g, f6e = rep.fibonacci_6anyon_generators()
    _, om_232 = magnus.first_order_magnus([2, 3, 2], f6g, f6e, symmetry="T-even")
    _, om_323 = magnus.first_order_magnus([3, 2, 3], f6g, f6e, symmetry="T-even")
    d_om_6a = om_232 - om_323

    p2, gext = build_twirl_groups_5d()
    psi_pp = np.array([0.0, 0.5, 0.5, 0.5, 0.5], dtype=np.complex128)
    rho0 = np.outer(psi_pp, psi_pp.conj())
    j_s3 = choi_from_unitary(expm(-1.0j * 0.05 * f6e[3]))
    rho_bare = apply_choi(rho0, j_s3, 5, 5)
    rho_p2 = apply_choi(rho0, twirl_choi(j_s3, p2, 5), 5, 5)
    rho_ext = apply_choi(rho0, twirl_choi(j_s3, gext, 5), 5, 5)

    # 2. Dense 90-pt Magnus truncation + 96-pt Ising X diamond norm & coupling-asymmetry sweep
    ig, ie_m = rep.ising_generators()
    fg, fe_m = rep.fibonacci_1q_generators()
    eps_100 = np.logspace(-4.0, -1.3, 90)
    trunc_ising, trunc_fib1q, trunc_fib6a = [], [], []
    w_is, om_is = magnus.first_order_magnus([1, 2, 1], ig, ie_m, symmetry="T-even")
    w_f1, om_f1 = magnus.first_order_magnus([1, 2, 1], fg, fe_m, symmetry="T-even")
    w_f6, om_f6 = magnus.first_order_magnus([2, 3, 2], f6g, f6e, symmetry="T-even")
    for ev in eps_100:
        trunc_ising.append(float(np.linalg.norm(magnus.noisy_braid_unitary([1, 2, 1], ig, ie_m, float(ev), "T-even") - w_is @ expm(-1.0j * ev * om_is), "fro")))
        trunc_fib1q.append(float(np.linalg.norm(magnus.noisy_braid_unitary([1, 2, 1], fg, fe_m, float(ev), "T-even") - w_f1 @ expm(-1.0j * ev * om_f1), "fro")))
        trunc_fib6a.append(float(np.linalg.norm(magnus.noisy_braid_unitary([2, 3, 2], f6g, f6e, float(ev), "T-even") - w_f6 @ expm(-1.0j * ev * om_f6), "fro")))

    u_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    u_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    u_h = (u_x + u_z) / np.sqrt(2.0)

    eps_is = np.logspace(-4.0, -1.4, 96)
    bare_is_dense, cecc_is_dense = [], []
    for ev in eps_is:
        ub = magnus.noisy_braid_unitary([2, 2], ig, ie_m, {1: float(ev), 2: float(1.37 * ev)}, "T-even")
        uc = magnus.noisy_braid_unitary([2, 1, 1, 2, 2, 1, 1, -2], ig, ie_m, {1: float(ev), 2: float(1.37 * ev)}, "T-even")
        bare_is_dense.append(float(rep.unitary_diamond_distance_2d(ub, u_x)))
        cecc_is_dense.append(float(rep.unitary_diamond_distance_2d(uc, u_x)))

    asym_ratios = np.logspace(-0.7, 0.7, 45)
    asym_bare, asym_cecc = [], []
    for r in asym_ratios:
        ev = 1e-3
        ub = magnus.noisy_braid_unitary([2, 2], ig, ie_m, {1: ev, 2: float(r * ev)}, "T-even")
        uc = magnus.noisy_braid_unitary([2, 1, 1, 2, 2, 1, 1, -2], ig, ie_m, {1: ev, 2: float(r * ev)}, "T-even")
        asym_bare.append(float(rep.unitary_diamond_distance_2d(ub, u_x)))
        asym_cecc.append(float(rep.unitary_diamond_distance_2d(uc, u_x)))

    # Dense 70-pt L=18 MITM crossover
    t3_mitm = json.loads((DATA_DIR / "tier3_mitm_pareto.json").read_text(encoding="utf-8"))
    g18 = t3_mitm["L18"]["gates"]["H"]
    w_std18 = g18["standard"]["word"]
    w_cecc18 = g18["best_cecc_at_eps_3e-2"]["word"]
    w_minom18 = g18["min_omega1_point"]["word"]
    u_std18_id = rep.eval_word(w_std18, fg)
    u_minom18_id = rep.eval_word(w_minom18, fg)
    eps_m18 = np.logspace(-3.0, np.log10(0.05), 70)
    mitm18_dense = {"eps": eps_m18.tolist(), "std_tot": [], "cecc_tot": [], "std_coh": [], "cecc_coh": []}
    for ev in eps_m18:
        emap = {1: float(ev), 2: float(1.37 * ev)}
        us = magnus.noisy_braid_unitary(w_std18, fg, fe_m, emap, "T-even")
        uc = magnus.noisy_braid_unitary(w_cecc18, fg, fe_m, emap, "T-even")
        um = magnus.noisy_braid_unitary(w_minom18, fg, fe_m, emap, "T-even")
        mitm18_dense["std_tot"].append(float(rep.unitary_diamond_distance_2d(us, u_h)))
        mitm18_dense["cecc_tot"].append(float(rep.unitary_diamond_distance_2d(uc, u_h)))
        mitm18_dense["std_coh"].append(float(rep.unitary_diamond_distance_2d(us, u_std18_id)))
        mitm18_dense["cecc_coh"].append(float(rep.unitary_diamond_distance_2d(um, u_minom18_id)))

    # 3. Parallel 32x32 (1,024-point!) exact Watrous SDP 2D Net-Gain Phase Map
    t_pd = time.perf_counter()
    n_grid = 32
    eps_pd = np.logspace(-3.0, -1.1, n_grid)
    p_pd = np.logspace(-5.0, -2.0, n_grid)
    row_jobs = [(ip, float(p), eps_pd.tolist(), 10) for ip, p in enumerate(p_pd)]
    err_b = np.zeros((n_grid, n_grid))
    err_h = np.zeros((n_grid, n_grid))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for ip, rb, rh in ex.map(_sdp_phase_row, row_jobs):
            err_b[ip, :] = rb
            err_h[ip, :] = rh
    gain_h = err_b / np.maximum(err_h, 1e-12)
    print(f"  [1/4] 32x32 (1,024-pt) exact Watrous SDP phase map done in {time.perf_counter()-t_pd:.1f}s (peak Hybrid={gain_h.max():.2f}x)", flush=True)

    # 4. Warm-started 30-cycle Hybrid SDP + 30-pt Theorem 5 SDP (fast single-process warm-start!)
    t_h = time.perf_counter()
    solve_err_l = _make_dpp_sdp_solver()
    j_target = coherent_leakage_error_channel_5d(eta=0.05, p_incoh=0.0)
    j_ideal = twirl_choi(j_target, gext, d=5)
    e_id = solve_err_l(j_ideal, eps_tol=1e-6)
    etw_dense = np.logspace(-4.0, np.log10(0.02), 30)
    th5_dense = []
    for etw in etw_dense:
        j_imp = imperfect_ext_arc_choi(j_target, eps_tw_coh=float(etw), p_tw_incoh=0.0, symmetry="T-even")
        e_imp = solve_err_l(j_imp, eps_tol=1e-5)
        th5_dense.append({"eps_tw": float(etw), "err_L_imp": e_imp, "bound": float(e_id + 28.8 * etw), "err_L_ideal": e_id})

    eps_coh, p_incoh = 0.03, 1e-4
    eta_cecc = 4.0 * (eps_coh ** 2)
    p_cecc = 1.0 - (1.0 - p_incoh) ** 3
    j_ch = {
        "bare": coherent_leakage_error_channel_5d(eps_coh, p_incoh=p_incoh),
        "ext_arc": imperfect_ext_arc_choi(coherent_leakage_error_channel_5d(eps_coh, p_incoh=p_incoh), eps_tw_coh=0.2 * eps_coh, p_tw_incoh=0.1 * p_incoh),
        "cecc_only": coherent_leakage_error_channel_5d(eta_cecc, p_incoh=p_cecc),
        "hybrid": imperfect_ext_arc_choi(coherent_leakage_error_channel_5d(eta_cecc, p_incoh=p_cecc), eps_tw_coh=eta_cecc, p_tw_incoh=0.1 * p_incoh),
    }
    hyb_30 = {k: [] for k in j_ch}
    for k, jc in j_ch.items():
        s_step = choi_to_superop(jc, 5, 5)
        s_cur = np.eye(25, dtype=np.complex128)
        for _ in range(30):
            s_cur = s_step @ s_cur
            hyb_30[k].append(solve_err_l(superop_to_choi(s_cur, 5, 5), eps_tol=1e-5))
    print(f"  [2/4] 30-cycle Hybrid SDP + 30-pt Thm 5 done in {time.perf_counter()-t_h:.1f}s", flush=True)

    # 5. Parallel Dense Kitaev BdG plateau (26 pts incl. all benchmark T_b) + 24-pt Hyb + 45-pt ULE
    t_b = time.perf_counter()
    rng = np.random.default_rng(202607)
    dis_samples = [rng.uniform(-0.08, 0.08, size=12).tolist() for _ in range(6)]
    tb_base = np.logspace(np.log10(10.0), np.log10(800.0), 22)
    tb_bm = np.array([10.0, 20.0, 40.0, 75.0, 120.0, 200.0, 320.0, 500.0, 800.0])
    tb_all = sorted(set(np.round(np.concatenate([tb_base, tb_bm]), 2).tolist()))
    jh_all = np.logspace(-4.5, -2.5, 24).tolist()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        bdg_plateau_dense = list(ex.map(_bdg_tb_point, [(tb, dis_samples) for tb in tb_all]))
        bdg_hyb_dense = list(ex.map(_bdg_hyb_point, [(jh, dis_samples[0]) for jh in jh_all]))

    gqp_dense = np.logspace(-6.0, -2.0, 45)
    ule_dense = []
    for gqp in gqp_dense:
        ub = simulate_ule_quasiparticle_poisoning([2, 2], eps_1=0.04, eps_2=1.37 * 0.04, gamma_qp_per_braid=float(gqp))
        uc = simulate_ule_quasiparticle_poisoning([2, 1, 1, 2, 2, 1, 1, -2], eps_1=0.04, eps_2=1.37 * 0.04, gamma_qp_per_braid=float(gqp))
        ule_dense.append({"gamma_qp": float(gqp), "bare_infid": ub["avg_logical_infidelity"], "cecc_infid": uc["avg_logical_infidelity"]})
    print(f"  [3/4] Dense BdG ({len(tb_all)} T_b, 24 hyb) + 45-pt ULE done in {time.perf_counter()-t_b:.1f}s", flush=True)

    # 6. Dense 1Q (25 pts) & 2Q (all 20 depths, exact model parameters from digital_hardware.py!)
    t_d = time.perf_counter()
    hw_ref = json.loads((DATA_DIR / "tier4_digital_hardware.json").read_text(encoding="utf-8"))
    hw_profiles = {
        k: v["params"]
        for k, v in hw_ref["digital_1q_zero_overhead_mitm"]["profiles"].items()
        if k in ("superconducting_xu2024", "trapped_ion_lo2026")
    }
    hw_1q_dense = simulate_digital_1q_fibonacci_hardware(hw_profiles, eps_coh_grid=np.linspace(0.005, 0.05, 25))
    hw_2q_dense = {}
    for prof_name, p2q, eps_c, ptw in (
        ("superconducting_2024_2025", 5e-3, 0.04, 8e-4),
        ("trapped_ion_2026", 1e-3, 0.03, 1.5e-4),
    ):
        j_b = coherent_leakage_error_channel_5d(eps_c, p_incoh=p2q)
        j_e = imperfect_ext_arc_choi(j_b, eps_tw_coh=0.2 * eps_c, p_tw_incoh=ptw)
        j_c = coherent_leakage_error_channel_5d(0.2 * eps_c, p_incoh=p2q)
        j_h = imperfect_ext_arc_choi(j_c, eps_tw_coh=0.1 * eps_c, p_tw_incoh=ptw)
        curves = {}
        for cname, jc in (("bare", j_b), ("ext_arc", j_e), ("cecc_zero_overhead", j_c), ("hybrid_zero_overhead", j_h)):
            s_st = choi_to_superop(jc, 5, 5)
            s_cu = np.eye(25, dtype=np.complex128)
            vals = []
            for _ in range(20):
                s_cu = s_st @ s_cu
                vals.append(solve_err_l(superop_to_choi(s_cu, 5, 5), eps_tol=1e-5))
            curves[cname] = vals
        hw_2q_dense[prof_name] = {"depths": list(range(1, 21)), "err_L_sdp": curves}
    print(f"  [4/4] Dense digital hardware sweeps done in {time.perf_counter()-t_d:.1f}s", flush=True)

    out = {
        "runtime_s": time.perf_counter() - t0,
        "abs_dOmega1_6a": np.abs(d_om_6a).tolist(),
        "rho_abs_6a": {
            "bare": np.abs(rho_bare).tolist(),
            "pauli_rc": np.abs(rho_p2).tolist(),
            "ext_arc": np.abs(rho_ext).tolist(),
        },
        "magnus_truncation": {
            "eps": eps_100.tolist(),
            "ising": trunc_ising,
            "fib1q": trunc_fib1q,
            "fib6a": trunc_fib6a,
        },
        "ising_x_dense": {
            "eps": eps_is.tolist(),
            "bare": bare_is_dense,
            "cecc": cecc_is_dense,
            "asym_ratios": asym_ratios.tolist(),
            "asym_bare": asym_bare,
            "asym_cecc": asym_cecc,
        },
        "mitm18_dense": mitm18_dense,
        "phase_diagram_32x32": {
            "depth_m": 10,
            "eps_grid": eps_pd.tolist(),
            "p_grid": p_pd.tolist(),
            "gain_hybrid": gain_h.tolist(),
            "err_L_bare": err_b.tolist(),
            "err_L_hybrid": err_h.tolist(),
        },
        "th5_dense": th5_dense,
        "hybrid_30_dense": {"cycles": list(range(1, 31)), **hyb_30},
        "bdg_plateau_dense": bdg_plateau_dense,
        "bdg_hyb_dense": bdg_hyb_dense,
        "ule_dense": ule_dense,
        "hw_1q_dense": hw_1q_dense,
        "hw_2q_dense": hw_2q_dense,
    }
    (DATA_DIR / "dense_viz_cache.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DenseViz] Saved data/dense_viz_cache.json in {out['runtime_s']:.1f}s total.", flush=True)


if __name__ == "__main__":
    compute_all_dense()
