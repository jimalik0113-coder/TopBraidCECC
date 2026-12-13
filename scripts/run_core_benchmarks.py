"""
Generate and save core algebraic, non-compact Kronecker, mod-20 twirling,
non-unital channel reconciliation, and microscopic Model I vs. Model II Kitaev BdG
benchmark artifacts to data/core_benchmarks.json (seed=2026).

Covers:
  1. Theorem 1(2): Closed-form Mod-4 invariant Phi(v1,v2) + pure-algebra coset law
  2. Complete 9-regime Ising minimal braid-word length table (incl. B_4 L=4/2 & A_4 L=12)
  3. Theorem 2(a-c): B_1 B_2^{-1} minpoly, Poincare recurrence counterexample,
     24-translation (6D) & 48-translation (12D) exact zero-float Q(sqrt5) Kronecker
     density certificates + LP interior margins, Newton-Schulz commutator & noisy-anchor floor
  4. Theorem 3: Incoherent per-braid break-even floor p* for KBS vs. 10D MITM
  5. Propositions 3 & 4: Mod-20 (W,s) 24.72% trap, fixed-L sector synthesis tradeoff (L<=16,18),
     T_4 COMP/LEAK sign flip e^{-4i pi/5}, and n>=5 global Z_5 failure vs Z_5^n
  6. Theorems 4 & 5: 3-way non-Clifford classification, noisy easy-layer Wallman-Emerson sweep,
     6-digit multi-cycle channel reconciliation, and non-unital channel unitality boundary
  7. Proposition 5 & Sec. 6: Moving-frame Kitaev Model II Z_2={I,Z} (6,144 states, exact BdG signs)
     and 9-site Kitaev Y-junction BdG (tomography, mu-scaling, t!=Delta, 50-sample disorder,
     U-shaped T_b window, Hahn-echo vs. intrinsic Z, and dynamic capacitive crosstalk).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topbraidcecc import digital_hardware, ext_arc, fibonacci_cecc, ising, microscopic_bdg

DATA_DIR = ROOT / "data"


def main() -> None:
    t0 = time.perf_counter()
    print("[CoreBench] Computing all core theorem & microscopic benchmarks (seed=2026)...")

    out = {
        "seed": 2026,
        "thm1b_todd_mod4_obstruction": ising.verify_todd_mod4_obstruction_theorem(),
        "table1_complete_9_regime_ising": ising.verify_complete_9_regime_ising_table(),
        "prop5_kitaev_moving_frame_obstruction": ising.verify_kitaev_model2_moving_frame_obstruction(),
        "thm2_noncompact_teven_closures": fibonacci_cecc.verify_noncompact_teven_theorem2_closures(),
        "thm3_incoherent_breakeven": {
            "mitm_10d": fibonacci_cecc.theorem3_incoherent_break_even(1.5, 5.0, 18, 18),
            "kbs_1stage_palindromic": fibonacci_cecc.theorem3_incoherent_break_even(1.5, 5.7, 150, 434),
            "kbs_2stage_microkick": fibonacci_cecc.theorem3_incoherent_break_even(86.1, 3596.0, 362, 2160),
        },
        "prop4_t4_sign_flip": ext_arc.verify_4anyon_quadruple_ribbon_twist_t4(),
        "prop4_4anyon_b4_writhe": ext_arc.verify_4anyon_b4_writhe_structure(),
        "prop3_prop4_mod20_and_4n_global": ext_arc.verify_mod20_writhe_trap_and_4n_global_failure(),
        "prop3_mod20_sector_synthesis_tradeoff": ext_arc.verify_mod20_sector_synthesis_tradeoff((8, 9)),
        "thm4_thm5_reconciliation_and_noisy_easy": ext_arc.verify_non_clifford_noisy_easy_and_reconciliation(
            eta_hard=0.05
        ),
        "thm5_nonunital_reconciliation": ext_arc.verify_nonunital_reconciliation(eta=0.05, gamma_down=0.02),
        "appD_digital_crosstalk_and_t4_sensitivity": digital_hardware.simulate_digital_2q_crosstalk_and_t4_sensitivity(
            depth_m=20, seed=2026
        ),
        "sec6_kitaev_9site_model1_vs_model2": microscopic_bdg.simulate_kitaev_9site_model1_vs_model2_bdg(
            n_disorder=50, seed=2026
        ),
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "core_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"[CoreBench] Saved {out_path} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
