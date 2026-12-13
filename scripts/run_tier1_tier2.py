"""
Tier 1 & Tier 2 Verification and Data Generation Script.

Generates:
  - data/tier1_algebra.json : Artin relations, Yang-Baxter symmetry breaking,
    semidirect cocycle accuracy, B_j^10 = -I, ribbon twist T_{q1} Z_5 phases,
    exact Ising V_4 mod-2 obstruction theorem, uniform 3-axis A_4 analysis.
  - data/tier2_ising.json   : Optimal BFS Ising words, 24-Clifford reachability
    matrix, Ising X diamond-norm scaling (analytic + Watrous SDP) & log-log slopes.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from topbraidcecc import representations as rep
from topbraidcecc import magnus, ising, metrics

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def run_tier1() -> dict:
    ig, ie = rep.ising_generators()
    fg, fe = rep.fibonacci_1q_generators(su2=True)
    f6g, f6e = rep.fibonacci_6anyon_generators()

    artin = {
        "ising_B3": rep.verify_artin_relations(ig, 2),
        "fibonacci_1q_B3": rep.verify_artin_relations(fg, 2),
        "fibonacci_6anyon_B6": rep.verify_artin_relations(f6g, 5),
    }

    # Yang-Baxter symmetry breaking across models & symmetries
    pi_c, pi_l = rep.projectors_6anyon()
    wa6, oma6 = magnus.first_order_magnus([2, 3, 2], f6g, f6e, "T-even")
    wb6, omb6 = magnus.first_order_magnus([3, 2, 3], f6g, f6e, "T-even")
    delta6 = oma6 - omb6

    _, oma6_odd = magnus.first_order_magnus([2, 3, 2], f6g, f6e, "T-odd")
    _, omb6_odd = magnus.first_order_magnus([3, 2, 3], f6g, f6e, "T-odd")
    delta6_odd = oma6_odd - omb6_odd

    yb_breaking = {
        "ising_T_even": magnus.yang_baxter_splitting(ig, ie, 1, "T-even"),
        "ising_T_odd": magnus.yang_baxter_splitting(ig, ie, 1, "T-odd"),
        "ising_uniform_Z": magnus.yang_baxter_splitting(ig, ie, 1, "uniform_Z"),
        "fib1q_T_even": magnus.yang_baxter_splitting(fg, fe, 1, "T-even"),
        "fib1q_T_odd": magnus.yang_baxter_splitting(fg, fe, 1, "T-odd"),
        "fib1q_uniform_Z": magnus.yang_baxter_splitting(fg, fe, 1, "uniform_Z"),
        "fib6a_232_vs_323_T_even": {
            "ideal_diff_fro": float(np.linalg.norm(wa6 - wb6, ord="fro")),
            "magnus_diff_fro": float(np.linalg.norm(delta6, ord="fro")),
            "cross_block_PiL_dOmega_PiC_fro": float(
                np.linalg.norm(pi_l @ delta6 @ pi_c, ord="fro")
            ),
            "comp_block_PiC_dOmega_PiC_fro": float(
                np.linalg.norm(pi_c @ delta6 @ pi_c, ord="fro")
            ),
        },
        "fib6a_232_vs_323_T_odd": {
            "ideal_diff_fro": float(np.linalg.norm(wa6 - wb6, ord="fro")),
            "magnus_diff_fro": float(np.linalg.norm(delta6_odd, ord="fro")),
            "cross_block_PiL_dOmega_PiC_fro": float(
                np.linalg.norm(pi_l @ delta6_odd @ pi_c, ord="fro")
            ),
        },
    }

    # Cocycle law & Magnus truncation checks
    w_left = [1, 2, -1, 2, 1]
    w_right = [2, 1, 1, -2, 1]
    w_dir, om_dir = magnus.first_order_magnus(w_left + w_right, fg, fe, "T-even")
    wl, oml = magnus.first_order_magnus(w_left, fg, fe, "T-even")
    wr, omr = magnus.first_order_magnus(w_right, fg, fe, "T-even")
    w_coc, om_coc = magnus.cocycle_compose(wr, omr, wl, oml)

    cocycle_check = {
        "unitary_err_fro": float(np.linalg.norm(w_dir - w_coc, ord="fro")),
        "omega1_err_fro": float(np.linalg.norm(om_dir - om_coc, ord="fro")),
        "truncation_residual_eps_1e-4": magnus.magnus_truncation_residual(
            w_left + w_right, fg, fe, 1e-4, "T-even"
        ),
        "truncation_residual_eps_1e-3": magnus.magnus_truncation_residual(
            w_left + w_right, fg, fe, 1e-3, "T-even"
        ),
    }

    # Fibonacci B_j^{10} = -I and channel-selective kicks
    b1_10_err = float(np.linalg.norm(np.linalg.matrix_power(fg[1], 10) + rep.I2, ord="fro"))
    b2_10_err = float(np.linalg.norm(np.linalg.matrix_power(fg[2], 10) + rep.I2, ord="fro"))
    c_test = [1, 2, 2, -1, 2, -1, 1]
    kick1 = c_test + [1] * 10 + rep.invert_word(c_test)
    kick2 = c_test + [2] * 10 + rep.invert_word(c_test)
    wk1, omk1 = magnus.multi_channel_magnus(kick1, fg, fe, channels=(1, 2), symmetry="T-odd")
    wk2, omk2 = magnus.multi_channel_magnus(kick2, fg, fe, channels=(1, 2), symmetry="T-odd")
    # Note Pauli vector norm = ||Omega_1||_F / sqrt(2) = ||v||_2
    fib_kicks = {
        "B1_pow10_plus_I_fro": b1_10_err,
        "B2_pow10_plus_I_fro": b2_10_err,
        "kick1_ideal_plus_I_fro": float(np.linalg.norm(wk1 + rep.I2, ord="fro")),
        "kick1_v1_norm": float(np.linalg.norm(rep.pauli_vector(omk1[1]))),
        "kick1_v2_norm": float(np.linalg.norm(rep.pauli_vector(omk1[2]))),
        "kick2_ideal_plus_I_fro": float(np.linalg.norm(wk2 + rep.I2, ord="fro")),
        "kick2_v1_norm": float(np.linalg.norm(rep.pauli_vector(omk2[1]))),
        "kick2_v2_norm": float(np.linalg.norm(rep.pauli_vector(omk2[2]))),
    }

    # 6-anyon Ribbon twist T_{q1} = (sigma_1 sigma_2)^3
    tq1 = rep.ribbon_twist_6anyon(f6g)
    diag_vals = np.diag(tq1)
    off_diag_fro = float(np.linalg.norm(tq1 - np.diag(diag_vals), ord="fro"))
    rel_phase = diag_vals[1] / diag_vals[0]
    roots_sum = abs(sum(rel_phase**k for k in range(5)))
    ribbon_twist = {
        "off_diag_fro": off_diag_fro,
        "nc_phase_over_pi": float(np.angle(diag_vals[0]) / np.pi),
        "comp_phases_over_pi": [float(np.angle(z) / np.pi) for z in diag_vals[1:]],
        "relative_phase_over_pi": float(np.angle(rel_phase) / np.pi),
        "order5_roots_sum_abs": float(roots_sum),
        "comp_uniformity_err": float(
            max(abs(diag_vals[k] - diag_vals[1]) for k in range(1, 5))
        ),
    }

    v4_theorem = ising.verify_v4_mod2_cocycle_theorem()
    a4_parity = ising.verify_ising_uniform_3axis_parity()

    return {
        "artin_relations": artin,
        "yang_baxter_breaking": yb_breaking,
        "cocycle_check": cocycle_check,
        "fibonacci_kicks": fib_kicks,
        "ribbon_twist_6anyon": ribbon_twist,
        "ising_v4_theorem": v4_theorem,
        "ising_a4_parity": a4_parity,
    }


def run_tier2() -> dict:
    ig, ie = rep.ising_generators()

    bfs_indep_even_allow_bt = ising.bfs_ising_optimal_words(
        max_len=10, mode="indep_T_even", forbid_backtracking=False
    )
    bfs_indep_even = ising.bfs_ising_optimal_words(
        max_len=10, mode="indep_T_even", forbid_backtracking=True
    )
    bfs_equal_even = ising.bfs_ising_optimal_words(
        max_len=8, mode="equal_T_even", forbid_backtracking=False
    )
    bfs_equal_even_reduced = ising.bfs_ising_optimal_words(
        max_len=8, mode="equal_T_even", forbid_backtracking=True
    )
    bfs_indep_odd = ising.bfs_ising_optimal_words(
        max_len=12, mode="indep_T_odd", forbid_backtracking=True
    )
    bfs_equal_odd = ising.bfs_ising_optimal_words(
        max_len=10, mode="equal_T_odd", forbid_backtracking=True
    )
    # Check uniform 3-axis up to length 12 (both reduced and allowing backtracking)
    bfs_uniform_3axis = ising.bfs_ising_optimal_words(
        max_len=12, mode="uniform_3axis", forbid_backtracking=False
    )

    # Verify exact Magnus = 0 for all found V_4 independent T-even words
    verified_words = {}
    for name, info in bfs_indep_even["gates"].items():
        w_mat, omegas = magnus.multi_channel_magnus(
            info["word"], ig, ie, channels=(1, 2), symmetry="T-even"
        )
        verified_words[name] = {
            "word": info["word"],
            "length": info["length"],
            "omega1_ch1_fro": float(np.linalg.norm(omegas[1], ord="fro")),
            "omega1_ch2_fro": float(np.linalg.norm(omegas[2], ord="fro")),
        }

    # Ising X gate diamond-norm scaling curve (asymmetric splitting eps1=eps, eps2=1.37*eps)
    w_bare_x = [2, 2]
    w_cecc_x = bfs_indep_even["gates"]["X"]["word"]
    u_ideal_x = rep.eval_word(w_bare_x, ig)
    # Check global phase match between bare and CECC ideal unitaries
    assert rep.unitary_diamond_distance_2d(rep.eval_word(w_cecc_x, ig), u_ideal_x) < 1e-14

    eps_grid = np.logspace(-4, -1.5, 16)
    bare_diamond_an = []
    cecc_diamond_an = []
    bare_diamond_sdp = []
    cecc_diamond_sdp = []
    suppression_ratios = []

    j_ideal = metrics.choi_from_unitary(u_ideal_x)
    for eps in eps_grid:
        eps_dict = {1: float(eps), 2: float(1.37 * eps)}
        u_b = magnus.noisy_braid_unitary(w_bare_x, ig, ie, eps_dict, "T-even")
        u_c = magnus.noisy_braid_unitary(w_cecc_x, ig, ie, eps_dict, "T-even")
        db_an = rep.unitary_diamond_distance_2d(u_b, u_ideal_x)
        dc_an = rep.unitary_diamond_distance_2d(u_c, u_ideal_x)
        db_sdp = metrics.diamond_distance_channels(
            metrics.choi_from_unitary(u_b), j_ideal, 2, 2
        )
        dc_sdp = metrics.diamond_distance_channels(
            metrics.choi_from_unitary(u_c), j_ideal, 2, 2
        )
        bare_diamond_an.append(db_an)
        cecc_diamond_an.append(dc_an)
        bare_diamond_sdp.append(db_sdp)
        cecc_diamond_sdp.append(dc_sdp)
        suppression_ratios.append(db_an / dc_an if dc_an > 0 else float("inf"))

    # Also test key benchmark points eps = 1e-2, 1e-3, 1e-4 explicitly
    benchmarks = {}
    for eps in (1e-2, 1e-3, 1e-4):
        eps_dict = {1: eps, 2: 1.37 * eps}
        u_b = magnus.noisy_braid_unitary(w_bare_x, ig, ie, eps_dict, "T-even")
        u_c = magnus.noisy_braid_unitary(w_cecc_x, ig, ie, eps_dict, "T-even")
        db = rep.unitary_diamond_distance_2d(u_b, u_ideal_x)
        dc = rep.unitary_diamond_distance_2d(u_c, u_ideal_x)
        db_s = metrics.diamond_distance_channels(metrics.choi_from_unitary(u_b), j_ideal, 2, 2)
        dc_s = metrics.diamond_distance_channels(metrics.choi_from_unitary(u_c), j_ideal, 2, 2)
        benchmarks[f"{eps:.0e}"] = {
            "bare_diamond": db,
            "cecc_diamond": dc,
            "bare_sdp": db_s,
            "cecc_sdp": dc_s,
            "sdp_max_abs_diff": max(abs(db - db_s), abs(dc - dc_s)),
            "suppression_factor": db / dc,
        }

    # Log-log slope on [1e-4, 1e-2]
    mask = eps_grid <= 1.01e-2
    slope_bare = float(np.polyfit(np.log10(eps_grid[mask]), np.log10(np.array(bare_diamond_an)[mask]), 1)[0])
    slope_cecc = float(np.polyfit(np.log10(eps_grid[mask]), np.log10(np.array(cecc_diamond_an)[mask]), 1)[0])
    max_sdp_err = float(
        max(
            max(abs(a - b) for a, b in zip(bare_diamond_an, bare_diamond_sdp)),
            max(abs(a - b) for a, b in zip(cecc_diamond_an, cecc_diamond_sdp)),
        )
    )

    # Full 24-Clifford reachability summary table for Fig. 3
    cliff24 = ising.enumerate_clifford_24()
    clifford_table = []
    for k, info in sorted(
        cliff24.items(), key=lambda kv: (not kv[1]["in_V4"], not kv[1]["in_A4"], kv[1]["min_len"], str(kv[1]["name"]))
    ):
        name = str(info["name"])
        clifford_table.append(
            {
                "name": name,
                "min_bare_len": int(info["min_len"]),
                "in_V4": bool(info["in_V4"]),
                "in_A4": bool(info["in_A4"]),
                "indep_T_even_len": bfs_indep_even["gates"][name]["length"] if name in bfs_indep_even["gates"] else None,
                "equal_T_even_len": bfs_equal_even["gates"][name]["length"] if name in bfs_equal_even["gates"] else None,
                "indep_T_odd_len": bfs_indep_odd["gates"][name]["length"] if name in bfs_indep_odd["gates"] else None,
                "uniform_3axis_allowed_mod2": bool(info["in_A4"]),
                "uniform_3axis_len_le12": bfs_uniform_3axis["gates"][name]["length"] if name in bfs_uniform_3axis["gates"] else None,
            }
        )

    return {
        "bfs_indep_T_even_allow_bt": bfs_indep_even_allow_bt,
        "bfs_indep_T_even": bfs_indep_even,
        "bfs_equal_T_even": bfs_equal_even,
        "bfs_equal_T_even_reduced": bfs_equal_even_reduced,
        "bfs_indep_T_odd": bfs_indep_odd,
        "bfs_equal_T_odd": bfs_equal_odd,
        "bfs_uniform_3axis": bfs_uniform_3axis,
        "verified_V4_indep_T_even": verified_words,
        "clifford_24_reachability": clifford_table,
        "ising_X_scaling": {
            "bare_word": w_bare_x,
            "cecc_word": w_cecc_x,
            "asymmetry_ratio": 1.37,
            "eps_grid": [float(x) for x in eps_grid],
            "bare_diamond_analytic": bare_diamond_an,
            "cecc_diamond_analytic": cecc_diamond_an,
            "bare_diamond_sdp": bare_diamond_sdp,
            "cecc_diamond_sdp": cecc_diamond_sdp,
            "suppression_ratios": suppression_ratios,
            "slope_bare": slope_bare,
            "slope_cecc": slope_cecc,
            "max_sdp_vs_analytic_err": max_sdp_err,
            "benchmarks": benchmarks,
        },
    }


if __name__ == "__main__":
    t1 = run_tier1()
    (DATA_DIR / "tier1_algebra.json").write_text(json.dumps(t1, indent=2), encoding="utf-8")
    print("=== TIER 1 SUMMARY ===")
    print("Artin max YB errs:", {k: v["max_yb_err"] for k, v in t1["artin_relations"].items()})
    print("YB breaking Ising T-even:", t1["yang_baxter_breaking"]["ising_T_even"]["magnus_diff_fro"])
    print("YB breaking Ising unif-Z:", t1["yang_baxter_breaking"]["ising_uniform_Z"]["magnus_diff_fro"])
    print("YB breaking Fib1Q T-even:", t1["yang_baxter_breaking"]["fib1q_T_even"]["magnus_diff_fro"])
    print("YB breaking Fib1Q unif-Z:", t1["yang_baxter_breaking"]["fib1q_uniform_Z"]["magnus_diff_fro"])
    print("YB breaking Fib6A cross :", t1["yang_baxter_breaking"]["fib6a_232_vs_323_T_even"]["cross_block_PiL_dOmega_PiC_fro"])
    print("Cocycle check:", t1["cocycle_check"])
    print("Fib kicks:", t1["fibonacci_kicks"])
    print("Ribbon twist:", t1["ribbon_twist_6anyon"])
    print("Ising V4 theorem holds:", t1["ising_v4_theorem"]["theorem_holds_all_finite_L"])

    t2 = run_tier2()
    (DATA_DIR / "tier2_ising.json").write_text(json.dumps(t2, indent=2), encoding="utf-8")
    print("\n=== TIER 2 SUMMARY ===")
    print("indep_T_even (allow bt):", {k: (v["length"], v["word"]) for k, v in t2["bfs_indep_T_even_allow_bt"]["gates"].items()})
    print("indep_T_even (reduced) :", {k: (v["length"], v["word"]) for k, v in t2["bfs_indep_T_even"]["gates"].items()})
    print("equal_T_even (allow bt):", {k: (v["length"], v["word"]) for k, v in t2["bfs_equal_T_even"]["gates"].items()})
    print("indep_T_odd  (reduced) :", {k: (v["length"], v["word"]) for k, v in t2["bfs_indep_T_odd"]["gates"].items()})
    print("uniform_3ax  (L<=12)   :", len(t2["bfs_uniform_3axis"]["gates"]), "gates, all in A4:", all(v["in_A4"] for v in t2["bfs_uniform_3axis"]["gates"].values()))
    sc = t2["ising_X_scaling"]
    print(f"Ising X slopes: bare={sc['slope_bare']:.4f}, cecc={sc['slope_cecc']:.4f}, max_SDP_diff={sc['max_sdp_vs_analytic_err']:.2e}")
    for k, b in sc["benchmarks"].items():
        print(f"  eps={k}: bare={b['bare_diamond']:.4e}, cecc={b['cecc_diamond']:.4e}, ratio={b['suppression_factor']:.1f}x")
