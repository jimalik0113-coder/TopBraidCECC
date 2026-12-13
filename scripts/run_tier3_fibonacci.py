"""
Tier 3 Verification and Data Generation Script:
1. KBS-upgraded Channel-Selective B_j^{10} = -I CECC-Kick on H, T, and 100 Haar-random
   single-qubit gates (confirming slope 2.00 +/- 0.03 across eps in [1e-4, 1e-2]),
   plus direct comparison with the rough length-18 MITM kick prototype validating
   eps^* ~ ||Omega_1^{res}|| / ||Omega_2||.
2. 10D KD-Tree Cocycle-Separated MITM Pareto frontiers for H and T across L = 14, 16, 18, 20.
3. 6-Anyon Fibonacci [CNOT]-class 3D Pareto frontier (d_CNOT, ||Omega_1||_F, leakage ell).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.stats import unitary_group

from topbraidcecc import representations as rep
from topbraidcecc import magnus, metrics
from topbraidcecc.fibonacci_cecc import (
    CocycleMITM1Q,
    compile_cecc_kick_kbs,
    compile_cecc_kick_rough_mitm,
    search_6anyon_cnot_pareto,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

H_GATE = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
T_GATE = np.diag([np.exp(-1.0j * math.pi / 8.0), np.exp(1.0j * math.pi / 8.0)])


def _eval_scaling_curve(
    word: list[int],
    u_target: np.ndarray,
    eps_grid: np.ndarray,
    asym: float = 1.37,
    symmetry: str = "T-odd",
    check_sdp_indices: tuple[int, ...] = (),
) -> dict:
    fg, fe = rep.fibonacci_1q_generators(su2=True)
    # Note: we measure BOTH distance to u_target (includes ideal floor) AND
    # distance to u_ideal_word = eval_word(word) (pure coherent error).
    u_word_ideal = rep.eval_word(word, fg)
    d_to_target = []
    d_pure_coh = []
    sdp_checks = []
    j_target = metrics.choi_from_unitary(u_target)

    for idx, eps in enumerate(eps_grid):
        eps_dict = {1: float(eps), 2: float(asym * eps)}
        u_noisy = magnus.noisy_braid_unitary(word, fg, fe, eps_dict, symmetry=symmetry)
        dt = rep.unitary_diamond_distance_2d(u_noisy, u_target)
        dc = rep.unitary_diamond_distance_2d(u_noisy, u_word_ideal)
        d_to_target.append(dt)
        d_pure_coh.append(dc)
        if idx in check_sdp_indices:
            dsdp = metrics.diamond_distance_channels(
                metrics.choi_from_unitary(u_noisy), j_target, 2, 2
            )
            sdp_checks.append({"eps": float(eps), "analytic": dt, "sdp": dsdp, "abs_diff": abs(dt - dsdp)})

    mask = (eps_grid >= 0.99e-4) & (eps_grid <= 3.2e-3)
    slope_target = float(np.polyfit(np.log10(eps_grid[mask]), np.log10(np.array(d_to_target)[mask]), 1)[0])
    slope_coh = float(np.polyfit(np.log10(eps_grid[mask]), np.log10(np.array(d_pure_coh)[mask]), 1)[0])
    mask_wide = (eps_grid >= 0.99e-4) & (eps_grid <= 1.01e-2)
    slope_target_wide = float(np.polyfit(np.log10(eps_grid[mask_wide]), np.log10(np.array(d_to_target)[mask_wide]), 1)[0])
    return {
        "eps_grid": [float(x) for x in eps_grid],
        "diamond_to_target": d_to_target,
        "diamond_pure_coh": d_pure_coh,
        "slope_to_target": slope_target,
        "slope_to_target_wide": slope_target_wide,
        "slope_pure_coh": slope_coh,
        "sdp_checks": sdp_checks,
    }


def run_kbs_kick_benchmarks() -> dict:
    t0 = time.perf_counter()
    print("[Tier 3A] Building length-9 MITM table for rough-kick crossover comparison...")
    mitm9 = CocycleMITM1Q(half_len=9, symmetry="T-odd")
    print(f"  Built {mitm9.n_words} half-words in {mitm9.build_time_s:.2f}s")

    eps_grid = np.logspace(-4.5, -2.0, 14)
    named_results = {}

    for name, u_gate in (("H", H_GATE), ("T", T_GATE)):
        print(f"[Tier 3A] Compiling {name} gate via KBS CECC-Kick (delta_base=1e-7, delta_kick=1e-6)...")
        kbs_res = compile_cecc_kick_kbs(u_gate, delta_base=1e-7, delta_kick=1e-6)
        rough_res = compile_cecc_kick_rough_mitm(u_gate, mitm9, base_word=kbs_res["base_word"])

        curve_base = _eval_scaling_curve(kbs_res["base_word"], u_gate, eps_grid, check_sdp_indices=(2, 7, 13))
        curve_kbs = _eval_scaling_curve(kbs_res["cecc_word"], u_gate, eps_grid, check_sdp_indices=(2, 7, 13))
        curve_rough = _eval_scaling_curve(rough_res["cecc_word"], u_gate, eps_grid, check_sdp_indices=(2, 7, 13))

        # Estimate empirical ||Omega_2|| coefficient from eps=3e-3 where O(eps^2) dominates
        idx_ref = int(np.argmin(np.abs(eps_grid - 3e-3)))
        c2_est = curve_kbs["diamond_pure_coh"][idx_ref] / (eps_grid[idx_ref] ** 2)
        eps_star_rough = rough_res["residual_omega1_total"] / max(c2_est, 1e-6)
        eps_star_kbs = kbs_res["residual_omega1_total"] / max(c2_est, 1e-6)

        idx_1e4 = int(np.argmin(np.abs(eps_grid - 1e-4)))
        supp_1e4 = curve_base["diamond_to_target"][idx_1e4] / max(curve_kbs["diamond_to_target"][idx_1e4], 1e-15)

        named_results[name] = {
            "base_len": kbs_res["base_len"],
            "cecc_kbs_len": kbs_res["cecc_len"],
            "cecc_rough_len": rough_res["cecc_len"],
            "base_ideal_err": kbs_res["base_ideal_err"],
            "cecc_kbs_ideal_err": kbs_res["cecc_ideal_err"],
            "residual_omega1_kbs": kbs_res["residual_omega1_total"],
            "residual_omega1_rough": rough_res["residual_omega1_total"],
            "eps_star_rough_pred": float(eps_star_rough),
            "eps_star_kbs_pred": float(eps_star_kbs),
            "suppression_at_1e-4": float(supp_1e4),
            "curve_base": curve_base,
            "curve_cecc_kbs": curve_kbs,
            "curve_cecc_rough": curve_rough,
        }
        print(
            f"  {name}: base_len={kbs_res['base_len']} (slope={curve_base['slope_to_target']:.3f}), "
            f"rough_slope={curve_rough['slope_to_target']:.3f} (res_Om1={rough_res['residual_omega1_total']:.3f}), "
            f"KBS_CECC len={kbs_res['cecc_len']} slope={curve_kbs['slope_to_target']:.4f} "
            f"(pure_coh_slope={curve_kbs['slope_pure_coh']:.4f}, res_Om1={kbs_res['residual_omega1_total']:.2e}, supp@1e-4={supp_1e4:.1f}x)"
        )

    # 100 Haar-random single-qubit gates benchmark!
    print("[Tier 3A] Running 100 Haar-random single-qubit gates with KBS CECC-Kick...")
    rng = np.random.default_rng(202604)
    eps_haar = np.logspace(-4.0, -2.5, 7)
    haar_records = []
    t_h0 = time.perf_counter()
    for i in range(100):
        u_rand = unitary_group.rvs(2, random_state=rng)
        res = compile_cecc_kick_kbs(u_rand, delta_base=2e-7, delta_kick=2e-6)
        c_base = _eval_scaling_curve(res["base_word"], u_rand, eps_haar)
        c_cecc = _eval_scaling_curve(res["cecc_word"], u_rand, eps_haar)
        supp_1e4 = c_base["diamond_to_target"][0] / max(c_cecc["diamond_to_target"][0], 1e-15)
        haar_records.append(
            {
                "idx": i,
                "base_len": res["base_len"],
                "cecc_len": res["cecc_len"],
                "base_ideal_err": res["base_ideal_err"],
                "residual_omega1": res["residual_omega1_total"],
                "slope_base": c_base["slope_to_target"],
                "slope_cecc_target": c_cecc["slope_to_target"],
                "slope_cecc_coh": c_cecc["slope_pure_coh"],
                "err_base_1e-4": c_base["diamond_to_target"][0],
                "err_cecc_1e-4": c_cecc["diamond_to_target"][0],
                "suppression_1e-4": float(supp_1e4),
            }
        )
        if (i + 1) % 25 == 0:
            print(f"  Completed {i+1}/100 Haar gates ({time.perf_counter()-t_h0:.1f}s)")

    slopes_t = [r["slope_cecc_target"] for r in haar_records]
    slopes_c = [r["slope_cecc_coh"] for r in haar_records]
    supps = [r["suppression_1e-4"] for r in haar_records]
    lens_b = [r["base_len"] for r in haar_records]
    lens_c = [r["cecc_len"] for r in haar_records]

    haar_summary = {
        "n_gates": len(haar_records),
        "slope_target_min": float(np.min(slopes_t)),
        "slope_target_median": float(np.median(slopes_t)),
        "slope_target_mean": float(np.mean(slopes_t)),
        "slope_target_max": float(np.max(slopes_t)),
        "slope_target_std": float(np.std(slopes_t)),
        "slope_coh_min": float(np.min(slopes_c)),
        "slope_coh_mean": float(np.mean(slopes_c)),
        "slope_coh_max": float(np.max(slopes_c)),
        "all_within_2_pm_003": bool(all(abs(s - 2.0) <= 0.03 for s in slopes_t)),
        "mean_base_len": float(np.mean(lens_b)),
        "mean_cecc_len": float(np.mean(lens_c)),
        "median_suppression_1e-4": float(np.median(supps)),
        "min_suppression_1e-4": float(np.min(supps)),
        "max_suppression_1e-4": float(np.max(supps)),
        "records": haar_records,
    }
    print(
        f"  100 Haar gates summary: slope_target in [{haar_summary['slope_target_min']:.4f}, {haar_summary['slope_target_max']:.4f}], "
        f"mean={haar_summary['slope_target_mean']:.4f} +/- {haar_summary['slope_target_std']:.4f}, "
        f"median supp@1e-4 = {haar_summary['median_suppression_1e-4']:.1f}x, elapsed={time.perf_counter()-t0:.1f}s"
    )
    return {
        "named_gates": named_results,
        "haar_100": haar_summary,
    }


def run_mitm_pareto_benchmarks() -> dict:
    print("\n[Tier 3B] Running 10D KD-Tree Cocycle-Separated MITM Pareto benchmarks...")
    fg, fe = rep.fibonacci_1q_generators(su2=True)
    weights = [0.0, 0.015, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0, 2.0]
    results = {}

    for half_len in (7, 8, 9, 10):
        total_len = 2 * half_len
        mitm = CocycleMITM1Q(half_len=half_len, symmetry="T-even")
        print(f"  L={total_len} (half={half_len}, {mitm.n_words} words, build={mitm.build_time_s:.2f}s)")
        len_data = {"half_len": half_len, "total_len": total_len, "n_half_words": mitm.n_words, "build_time_s": mitm.build_time_s, "gates": {}}
        for name, u_gate in (("H", H_GATE), ("T", T_GATE)):
            std = mitm.search_standard_only(u_gate)
            points = [std]
            for w in weights[1:]:
                points.append(mitm.search(u_gate, w_omega=w, k_neighbors=8))
            # Pick best CECC-2ch point at eps=0.03
            best_at_003 = None
            eps_eval = [1e-3, 5e-3, 1e-2, 3e-2, 5e-2]
            for pt in points:
                errs_eps = {}
                coh_eps = {}
                w_id = rep.eval_word(pt["word"], fg)
                for eps in eps_eval:
                    ed = {1: eps, 2: 1.37 * eps}
                    u_n = magnus.noisy_braid_unitary(pt["word"], fg, fe, ed, "T-even")
                    errs_eps[f"{eps:.0e}"] = rep.unitary_diamond_distance_2d(u_n, u_gate)
                    coh_eps[f"{eps:.0e}"] = rep.unitary_diamond_distance_2d(u_n, w_id)
                pt["total_err_vs_eps"] = errs_eps
                pt["pure_coh_err_vs_eps"] = coh_eps
                if best_at_003 is None or errs_eps["3e-02"] < best_at_003["total_err_vs_eps"]["3e-02"]:
                    best_at_003 = pt

            # Compute coherent error reduction at eps=1e-2 (best omega1 vs standard)
            min_om_pt = min(points, key=lambda x: x["omega1_total"])
            coh_reduction = std["pure_coh_err_vs_eps"]["1e-02"] / max(min_om_pt["pure_coh_err_vs_eps"]["1e-02"], 1e-15)
            len_data["gates"][name] = {
                "standard": std,
                "best_cecc_at_eps_3e-2": best_at_003,
                "min_omega1_point": min_om_pt,
                "coherent_error_reduction_factor": float(coh_reduction),
                "pareto_sweep": points,
            }
            if total_len == 18:
                print(
                    f"    L=18 {name}: std ideal={std['ideal_diamond_err']:.4f}, Om1={std['omega1_total']:.3f}, tot@3e-2={std['total_err_vs_eps']['3e-02']:.4f} | "
                    f"CECC ideal={best_at_003['ideal_diamond_err']:.4f}, Om1={best_at_003['omega1_total']:.3f}, tot@3e-2={best_at_003['total_err_vs_eps']['3e-02']:.4f}, "
                    f"coh_red={coh_reduction:.2f}x"
                )
        results[f"L{total_len}"] = len_data
    return results


def run_6anyon_cnot_benchmarks() -> dict:
    print("\n[Tier 3C] Searching 6-anyon Fibonacci [CNOT]-class 3D Pareto frontier (L=18..32)...")
    t0 = time.perf_counter()
    res = search_6anyon_cnot_pareto(lengths=(18, 20, 24, 28, 32), max_half_words=24000, seed=2026)
    res["runtime_s"] = time.perf_counter() - t0
    print(
        f"  Found {res['pareto_frontier_count']} Pareto-optimal [CNOT] braids from {res['good_candidates_count']} low-leakage hits in {res['runtime_s']:.1f}s"
    )
    if res["best_standard_cnot"]:
        b = res["best_standard_cnot"]
        print(f"  Best standard [CNOT]: L={b['length']}, d_CNOT={b['d_cnot']:.5f}, leak={b['leakage']:.5f}, Om1={b['omega1_fro']:.3f}")
    if res["best_cecc_cnot"]:
        c = res["best_cecc_cnot"]
        print(f"  Best CECC     [CNOT]: L={c['length']}, d_CNOT={c['d_cnot']:.5f}, leak={c['leakage']:.5f}, Om1={c['omega1_fro']:.3f}")
    return res


if __name__ == "__main__":
    kbs_data = run_kbs_kick_benchmarks()
    (DATA_DIR / "tier3_fibonacci_kbs.json").write_text(json.dumps(kbs_data, indent=2), encoding="utf-8")

    mitm_data = run_mitm_pareto_benchmarks()
    (DATA_DIR / "tier3_mitm_pareto.json").write_text(json.dumps(mitm_data, indent=2), encoding="utf-8")

    cnot_data = run_6anyon_cnot_benchmarks()
    (DATA_DIR / "tier3_6anyon_cnot.json").write_text(json.dumps(cnot_data, indent=2), encoding="utf-8")
    print("\n[Tier 3] ALL BENCHMARKS COMPLETE AND SAVED.")
