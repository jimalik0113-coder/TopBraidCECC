"""
Tier 4A Verification and Data Generation Script:
Six-Anyon Fibonacci Ribbon-Twist Extended Anyonic Randomized Compiling (Ext-ARC):
  - Single-cycle leakage coherence annihilation (Bare vs Pauli P_2-RC vs Ext-ARC)
  - 30-cycle depth scaling of trace distance, leakage population, coherence norm,
    and Watrous SDP composable logical gate error err_L
  - Imperfect-twirling perturbation verification (Theorem 5)
  - Hybrid CECC + Ext-ARC multi-cycle depth amplification
  - Full 2D (eps_coh, p_incoh) Watrous SDP Net-Gain Phase Diagram
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from topbraidcecc.ext_arc import (
    compute_net_gain_phase_diagram,
    simulate_hybrid_cecc_ext_arc,
    simulate_multi_cycle_ext_arc,
    imperfect_ext_arc_choi,
    coherent_leakage_error_channel_5d,
    twirl_choi,
    build_twirl_groups_5d,
)
from topbraidcecc import representations as rep
from topbraidcecc.metrics import composable_logical_gate_error, choi_from_unitary, choi_to_superop, trace_distance
from topbraidcecc.ext_arc import leakage_coherence_norm
from scipy.linalg import expm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def run_pure_sigma3_state_resolved(eta: float = 0.05, max_cycles: int = 30) -> dict:
    """State-resolved 30-cycle pure-sigma_3 coherent leakage test on |11>, |++>, and Pi_C/4."""
    _, f6e = rep.fibonacci_6anyon_generators()
    pi_c, pi_l = rep.projectors_6anyon()
    p2, gext = build_twirl_groups_5d()
    j_b = choi_from_unitary(expm(-1.0j * eta * f6e[3]))
    j_p2 = twirl_choi(j_b, p2, 5)
    j_ex = twirl_choi(j_b, gext, 5)

    sstep = {
        "bare": choi_to_superop(j_b, 5, 5),
        "pauli_rc": choi_to_superop(j_p2, 5, 5),
        "ext_arc": choi_to_superop(j_ex, 5, 5),
    }
    states = {
        "state_11": np.outer(np.array([0.0, 0.0, 0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 0.0, 1.0])),
        "state_plusplus": np.outer(np.array([0.0, 0.5, 0.5, 0.5, 0.5]), np.array([0.0, 0.5, 0.5, 0.5, 0.5])),
        "state_mixed_comp": pi_c / 4.0,
    }
    out = {"eta": eta, "cycles": list(range(1, max_cycles + 1)), "states": {}}
    for sname, rho0 in states.items():
        res = {k: {"trace_dist": [], "leakage_pop": [], "leakage_coh": []} for k in sstep}
        scur = {k: np.eye(25, dtype=np.complex128) for k in sstep}
        for _ in range(max_cycles):
            for k in sstep:
                scur[k] = sstep[k] @ scur[k]
                rm = (scur[k] @ rho0.ravel()).reshape(5, 5)
                res[k]["trace_dist"].append(trace_distance(rm, rho0))
                res[k]["leakage_pop"].append(float(np.real(np.trace(pi_l @ rm))))
                res[k]["leakage_coh"].append(leakage_coherence_norm(rm, pi_c, pi_l))
        out["states"][sname] = res
    return out


def run_ext_arc_suite() -> None:
    t0 = time.perf_counter()
    print("[Tier 4A] Running 30-cycle 6-anyon Ext-ARC simulation (eta = 0.05)...")
    mc = simulate_multi_cycle_ext_arc(eta=0.05, max_cycles=30, p_incoh=0.0)
    sc = mc["single_cycle_metrics"]
    print(
        f"  1-cycle leakage coherence ||Pi_L rho Pi_C||_F: "
        f"Bare={sc['bare']['plusplus_leakage_coherence_fro']:.3e}, "
        f"Pauli-RC={sc['pauli_rc']['plusplus_leakage_coherence_fro']:.3e}, "
        f"Ext-ARC={sc['ext_arc']['plusplus_leakage_coherence_fro']:.3e}"
    )
    ds = mc["depth_scaling"]
    td_b20 = ds["bare"]["trace_dist"][19]
    td_e20 = ds["ext_arc"]["trace_dist"][19]
    lk_b20 = ds["bare"]["leakage_pop"][19]
    lk_e20 = ds["ext_arc"]["leakage_pop"][19]
    print(
        f"  20-cycle comparison: trace_dist Bare={td_b20:.4f} vs Ext-ARC={td_e20:.4f} ({td_b20/td_e20:.2f}x); "
        f"leakage Bare={lk_b20:.4f} vs Ext-ARC={lk_e20:.4f} ({lk_b20/lk_e20:.2f}x)"
    )

    print("[Tier 4A] Verifying Theorem 5 imperfect-twirling perturbation bound...")
    _, g_ext = build_twirl_groups_5d()
    eye4 = np.eye(4, dtype=np.complex128)
    j_target = coherent_leakage_error_channel_5d(eta=0.05, p_incoh=0.0)
    j_ideal_tw = twirl_choi(j_target, g_ext, d=5)
    err_ideal_tw = composable_logical_gate_error(j_ideal_tw, eye4, [1, 2, 3, 4], 5)

    eps_tw_grid = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2]
    imperfect_sweep = []
    for etw in eps_tw_grid:
        j_imp = imperfect_ext_arc_choi(j_target, eps_tw_coh=etw, p_tw_incoh=0.0, symmetry="T-even")
        err_imp = composable_logical_gate_error(j_imp, eye4, [1, 2, 3, 4], 5)
        # Analytic Theorem 5 upper bound: err_ideal_tw + 2 * (mean_braids_both_sides) * ||H_j||_op * etw
        # mean |k| = 1.2 => 6*|k| = 7.2 braids per side => 14.4 braids total => 2 * 14.4 * etw = 28.8 * etw
        # (Wait: diamond norm of unitary error exp(-i theta H) with ||H||<=1 is <= 2*theta, so <= 2 * 14.4 * etw)
        bound_th5 = err_ideal_tw + 2.0 * 14.4 * etw
        imperfect_sweep.append(
            {
                "eps_tw": etw,
                "err_L_imperfect_sdp": err_imp,
                "err_L_ideal_twirl_sdp": err_ideal_tw,
                "theorem5_upper_bound": bound_th5,
                "bound_holds": bool(err_imp <= bound_th5 + 1e-9),
            }
        )
        print(f"    eps_tw={etw:.1e}: err_L_imp={err_imp:.4e} <= bound={bound_th5:.4e} (holds={err_imp <= bound_th5 + 1e-9})")

    print("[Tier 4A] Running Hybrid CECC + Ext-ARC 30-cycle depth amplification...")
    hybrid = simulate_hybrid_cecc_ext_arc(eps_coh=0.03, p_incoh=1e-4, cecc_c2_factor=4.0, max_cycles=30)
    h_err20_bare = hybrid["curves"]["bare"]["err_L_sdp"][hybrid["sdp_cycles"].index(20)]
    h_err20_hyb = hybrid["curves"]["hybrid_noisy_twirl"]["err_L_sdp"][hybrid["sdp_cycles"].index(20)]
    print(f"  20-cycle Hybrid SDP err_L: Bare={h_err20_bare:.4e} vs Hybrid(noisy twirl)={h_err20_hyb:.4e} ({h_err20_bare/h_err20_hyb:.1f}x)")

    ext_arc_out = {
        "multi_cycle": mc,
        "pure_sigma3_multi_cycle": run_pure_sigma3_state_resolved(eta=0.05, max_cycles=30),
        "imperfect_twirl_theorem5": imperfect_sweep,
        "hybrid_cecc_ext_arc": hybrid,
        "runtime_s": time.perf_counter() - t0,
    }
    (DATA_DIR / "tier4_ext_arc.json").write_text(json.dumps(ext_arc_out, indent=2), encoding="utf-8")

    print("[Tier 4A] Computing Watrous SDP 2D (eps_coh, p_incoh) Net-Gain Phase Diagram (9x9 grid, depth=10)...")
    t_pd = time.perf_counter()
    eps_pd = np.logspace(-3.0, -1.1, 9)
    p_pd = np.logspace(-5.0, -2.0, 9)
    pd_data = compute_net_gain_phase_diagram(eps_pd, p_pd, depth_m=10)
    pd_data["runtime_s"] = time.perf_counter() - t_pd
    (DATA_DIR / "tier4_phase_diagram.json").write_text(json.dumps(pd_data, indent=2), encoding="utf-8")
    print(
        f"  Phase diagram done in {pd_data['runtime_s']:.1f}s; "
        f"max Ext-ARC gain={np.max(pd_data['gain_ext_arc']):.2f}x, "
        f"max Hybrid gain={np.max(pd_data['gain_hybrid']):.2f}x"
    )


if __name__ == "__main__":
    run_ext_arc_suite()
