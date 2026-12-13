"""
Tier 4B Verification and Data Generation Script:
1. Microscopic Kitaev-Chain Y-Junction / Tetron Time-Dependent BdG Simulation
   (arm length L_arm = 4 -> 12 fermionic sites, 24 Majoranas) with random on-site
   disorder, finite-size hybridization splitting, and adiabatic ramp sweep
   T_b in [8, 600], comparing Bare Ising X ([2, 2]) vs CECC Ising X
   ([2, 1, 1, 2, 2, 1, 1, -2]).
2. 4D Many-Body Fock-Space Universal Lindblad Equation (ULE) quasiparticle
   poisoning sweep mapping the exact break-even poisoning threshold Gamma_qp^*.
3. Hardware-Realistic Digital Braiding Stress Tests (Superconducting Xu 2024 /
   Minev 2025 & Trapped-Ion Lo 2026) + D(S_3) Z_3 Ribbon-Twist Generalization.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from topbraidcecc.microscopic_bdg import (
    evaluate_bdg_word_fidelity,
    evolve_single_bdg_braid,
    idle_ground_covariance_and_basis,
    simulate_ule_quasiparticle_poisoning,
)
from topbraidcecc.digital_hardware import (
    simulate_digital_1q_fibonacci_hardware,
    simulate_digital_2q_hardware_comparison,
    verify_ds3_ribbon_twist_generalization,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def run_bdg_yjunction_suite() -> dict:
    t0 = time.perf_counter()
    print("[Tier 4B-1] Running Microscopic Kitaev-Chain Y-Junction BdG Plateau Sweep...")
    l_arm = 4  # 3 chains x 4 sites = 12 sites (24 Majorana modes)
    w_bare = [2, 2]
    w_cecc = [2, 1, 1, 2, 2, 1, 1, -2]
    # Target Bloch rotation for logical X gate: diag(1, -1, -1)
    r_target_x = np.diag([1.0, -1.0, -1.0])

    # Disorder ensemble (6 realizations of on-site disorder W = 0.08 + finite mu = 0.20)
    rng = np.random.default_rng(202607)
    n_disorder = 6
    disorder_samples = [rng.uniform(-0.08, 0.08, size=3 * l_arm) for _ in range(n_disorder)]
    mu_val = 0.20
    # Finite-size active-pair proximity hybridization during braiding (asymmetric 1:1.37)
    j_hyb_12 = 1.6e-4
    j_hyb_23 = 1.37 * 1.6e-4

    tb_grid = [10.0, 20.0, 40.0, 75.0, 120.0, 200.0, 320.0, 500.0, 800.0]
    plateau_records = []

    for tb in tb_grid:
        n_steps = max(80, int(tb * 1.5))
        # Cap n_steps at 360 for fast smooth integration (dt <= 2.2 at large adiabatic T_b where H varies slowly!)
        n_steps = min(n_steps, 320)
        bare_fids, cecc_fids, bare_z0, cecc_z0, bare_lk, cecc_lk, hyb_splits = [], [], [], [], [], [], []
        for dis in disorder_samples:
            v_q, c_bulk, de_hyb = idle_ground_covariance_and_basis(
                l_arm=l_arm, mu=mu_val, j_max=0.8, disorder=dis
            )
            hyb_splits.append(de_hyb)
            o_cache = {}
            for g in (1, 2, -2):
                o_cache[g] = evolve_single_bdg_braid(
                    g,
                    l_arm=l_arm,
                    mu=mu_val,
                    t_braid=tb,
                    n_steps=n_steps,
                    j_max=0.8,
                    j_hyb_12=j_hyb_12,
                    j_hyb_23=j_hyb_23,
                    disorder=dis,
                )
            rb = evaluate_bdg_word_fidelity(w_bare, o_cache, v_q, c_bulk, r_target_x)
            rc = evaluate_bdg_word_fidelity(w_cecc, o_cache, v_q, c_bulk, r_target_x)
            bare_fids.append(rb["avg_state_fidelity"])
            cecc_fids.append(rc["avg_state_fidelity"])
            bare_z0.append(rb["z0_readout_fidelity"])
            cecc_z0.append(rc["z0_readout_fidelity"])
            bare_lk.append(rb["bulk_leakage"])
            cecc_lk.append(rc["bulk_leakage"])

        b_inf = 1.0 - float(np.mean(bare_fids))
        c_inf = 1.0 - float(np.mean(cecc_fids))
        rec = {
            "T_b": tb,
            "bare_avg_fid_mean": float(np.mean(bare_fids)),
            "bare_avg_fid_std": float(np.std(bare_fids)),
            "cecc_avg_fid_mean": float(np.mean(cecc_fids)),
            "cecc_avg_fid_std": float(np.std(cecc_fids)),
            "bare_infid_mean": b_inf,
            "cecc_infid_mean": c_inf,
            "infid_reduction_factor": b_inf / max(c_inf, 1e-12),
            "bare_z0_mean": float(np.mean(bare_z0)),
            "cecc_z0_mean": float(np.mean(cecc_z0)),
            "bare_bulk_leakage": float(np.mean(bare_lk)),
            "cecc_bulk_leakage": float(np.mean(cecc_lk)),
            "mean_wire_hyb_splitting": float(np.mean(hyb_splits)),
        }
        plateau_records.append(rec)
        print(
            f"  T_b={tb:5.1f}: Bare infid={b_inf:.3e}, CECC infid={c_inf:.3e} "
            f"(gain={rec['infid_reduction_factor']:.2f}x, bulk_leak={rec['cecc_bulk_leakage']:.2e})"
        )

    # Also sweep hybridization splitting strength j_hyb at fixed adiabatic T_b = 200
    print("[Tier 4B-1] Sweeping microscopic hybridization strength at adiabatic T_b = 200...")
    hyb_grid = np.logspace(-4.5, -2.5, 9)
    hyb_sweep = []
    dis0 = disorder_samples[0]
    v_q0, c_bulk0, _ = idle_ground_covariance_and_basis(l_arm=l_arm, mu=mu_val, j_max=0.8, disorder=dis0)
    for jh in hyb_grid:
        o_cache = {
            g: evolve_single_bdg_braid(
                g,
                l_arm=l_arm,
                mu=mu_val,
                t_braid=200.0,
                n_steps=260,
                j_max=0.8,
                j_hyb_12=float(jh),
                j_hyb_23=float(1.37 * jh),
                disorder=dis0,
            )
            for g in (1, 2, -2)
        }
        rb = evaluate_bdg_word_fidelity(w_bare, o_cache, v_q0, c_bulk0, r_target_x)
        rc = evaluate_bdg_word_fidelity(w_cecc, o_cache, v_q0, c_bulk0, r_target_x)
        hyb_sweep.append(
            {
                "j_hyb": float(jh),
                "integrated_angle": float(jh * 200.0),
                "bare_infid": rb["avg_infidelity"],
                "cecc_infid": rc["avg_infidelity"],
                "gain": rb["avg_infidelity"] / max(rc["avg_infidelity"], 1e-12),
            }
        )

    # Open-system Universal Lindblad Equation (ULE) quasiparticle poisoning sweep!
    print("[Tier 4B-2] Running 4D Fock-space Universal Lindblad Equation (ULE) poisoning sweep...")
    eps_hyb_fixed = 0.04  # integrated coherent hybridization phase per braid (~4% splitting)
    gamma_qp_grid = np.logspace(-6.0, -2.0, 15)
    ule_sweep = []
    for gqp in gamma_qp_grid:
        ub = simulate_ule_quasiparticle_poisoning(
            w_bare, eps_1=eps_hyb_fixed, eps_2=1.37 * eps_hyb_fixed, gamma_qp_per_braid=float(gqp)
        )
        uc = simulate_ule_quasiparticle_poisoning(
            w_cecc, eps_1=eps_hyb_fixed, eps_2=1.37 * eps_hyb_fixed, gamma_qp_per_braid=float(gqp)
        )
        ule_sweep.append(
            {
                "gamma_qp_per_braid": float(gqp),
                "bare_infid": ub["avg_logical_infidelity"],
                "cecc_infid": uc["avg_logical_infidelity"],
                "bare_poison_prob": ub["odd_parity_poisoning_prob"],
                "cecc_poison_prob": uc["odd_parity_poisoning_prob"],
                "gain": ub["avg_logical_infidelity"] / max(uc["avg_logical_infidelity"], 1e-12),
            }
        )
    # Find crossover gamma_qp^* where CECC gain crosses 1.0
    breakeven = None
    for idx in range(len(ule_sweep) - 1):
        g0, g1 = ule_sweep[idx]["gain"], ule_sweep[idx + 1]["gain"]
        if g0 >= 1.0 and g1 < 1.0:
            # log-linear interpolation
            x0, x1 = np.log10(ule_sweep[idx]["gamma_qp_per_braid"]), np.log10(ule_sweep[idx + 1]["gamma_qp_per_braid"])
            frac = (0.0 - np.log10(g0)) / (np.log10(g1) - np.log10(g0))
            breakeven = float(10.0 ** (x0 + frac * (x1 - x0)))
            break
    print(f"  ULE poisoning sweep done: gain at Gamma_qp=1e-6 is {ule_sweep[0]['gain']:.1f}x, break-even Gamma_qp^* = {breakeven}")

    return {
        "model_params": {
            "l_arm": l_arm,
            "n_sites": 3 * l_arm,
            "bdg_dim": 6 * l_arm,
            "mu": mu_val,
            "disorder_W": 0.08,
            "n_disorder": n_disorder,
            "j_max": 0.8,
            "j_hyb_12": j_hyb_12,
            "j_hyb_23": j_hyb_23,
            "bare_word": w_bare,
            "cecc_word": w_cecc,
        },
        "tb_plateau_sweep": plateau_records,
        "hyb_strength_sweep": hyb_sweep,
        "ule_poisoning_sweep": {
            "eps_hyb_fixed": eps_hyb_fixed,
            "breakeven_gamma_qp": breakeven,
            "records": ule_sweep,
        },
        "runtime_s": time.perf_counter() - t0,
    }


def run_digital_hardware_suite() -> dict:
    t0 = time.perf_counter()
    print("\n[Tier 4B-3] Running Digital Superconducting (Xu 2024 / Minev 2025) & Trapped-Ion (Lo 2026) Stress Tests...")
    profiles_1q = {
        "superconducting_xu2024": {
            "label": "Superconducting (Xu 2024 / Minev 2025: p_step=5e-3, T1=2e-3)",
            "p_dep_per_braid": 5.0e-3,
            "gamma_t1_per_braid": 2.0e-3,
        },
        "trapped_ion_lo2026": {
            "label": "Trapped-Ion H2-class (Lo 2026: p_step=1e-3, T1=2e-4)",
            "p_dep_per_braid": 1.0e-3,
            "gamma_t1_per_braid": 2.0e-4,
        },
        "low_noise_future": {
            "label": "Near-threshold fault-tolerant (p_step=2e-4, T1=5e-5)",
            "p_dep_per_braid": 2.0e-4,
            "gamma_t1_per_braid": 5.0e-5,
        },
    }
    eps_grid = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
    dig_1q = simulate_digital_1q_fibonacci_hardware(profiles_1q, eps_grid)
    for pname, pres in dig_1q["profiles"].items():
        print(
            f"  1Q {pname}: gain at eps=0.03 is {pres['gain_ratio'][4]:.2f}x "
            f"(std={pres['diamond_std_sdp'][4]:.4f} vs cecc={pres['diamond_cecc_sdp'][4]:.4f})"
        )

    dig_2q = simulate_digital_2q_hardware_comparison(depths=(1, 2, 4, 6, 10, 15, 20))
    for rname, rres in dig_2q.items():
        eb = rres["err_L_sdp"]["bare"][-1]
        eh = rres["err_L_sdp"]["hybrid_zero_overhead"][-1]
        print(f"  2Q {rname} @ depth 20: Bare err_L={eb:.4f} vs Hybrid err_L={eh:.4f} ({eb/eh:.2f}x)")

    ds3 = verify_ds3_ribbon_twist_generalization(eta=0.05)
    print(
        f"  D(S_3) Z_3 ribbon-twist check: Bare={ds3['bare_leakage_coherence']:.3e}, "
        f"P3-RC={ds3['P3_rc_leakage_coherence']:.3e}, D(S_3) Ext-ARC={ds3['DS3_ribbon_ext_arc_coherence']:.3e}"
    )

    return {
        "digital_1q_zero_overhead_mitm": dig_1q,
        "digital_2q_hardware_regimes": dig_2q,
        "ds3_quantum_double_generalization": ds3,
        "runtime_s": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    bdg_data = run_bdg_yjunction_suite()
    (DATA_DIR / "tier4_bdg_yjunction.json").write_text(json.dumps(bdg_data, indent=2), encoding="utf-8")

    hw_data = run_digital_hardware_suite()
    (DATA_DIR / "tier4_digital_hardware.json").write_text(json.dumps(hw_data, indent=2), encoding="utf-8")
    print("\n[Tier 4B] ALL MICROSCOPIC & HARDWARE BENCHMARKS COMPLETE AND SAVED.")
