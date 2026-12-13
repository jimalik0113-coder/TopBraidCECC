"""
Generate and save extended algebraic, twirling, and microscopic numerical
benchmarks to data/extended_benchmarks.json:
  - 5D depolarizing full diamond norms (48/25 p full 5D, 19/10 p on V_C)
  - P_2 x Z_5 non-uniform Pauli-stochastic vs Cl_2 x Z_5 uniform DLE
  - Right-to-left minimal Ising word verification + Omega_2 L=6 vs L=8 tradeoff
  - 4D Clifford parity derivation of B_3 = +B_1 (even) vs B_1^{-1} (odd)
  - S_4 24-vertex 96-edge rational flow LP (24/24 feasible)
  - 12D conjugation identities + strict-interior LP certificate +
    KBS precision-budget & palindromic azimuthal Omega_2 suppression scan
  - Imperfect approximate writhe-compiled twirling bilinear bound
  - Garside fiber leakage-block sensitivity ||Pi_L Omega_1 Pi_C||_F on low-leakage [CNOT]
  - Multi-qubit 3n vs 4n fusion-tree scaling + exact 4-anyon T_4 twist
  - Full 8-anyon D(S_3) topological spin & modular S-matrix table
  - Kitaev tri-junction L_arm in {4,6,8,10} scaling + 4-waveform comparison
  - 1/f^alpha braid filter integrals + 4D parity Nathan-Rudner ULE (2021 Erratum) phase map.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topbraidcecc import (
    digital_hardware,
    ext_arc,
    fibonacci_cecc,
    ising,
    magnus,
    microscopic_bdg,
    representations,
)

DATA_DIR = ROOT / "data"


def main() -> None:
    t0 = time.perf_counter()
    print("[ExtBench] Computing extended mathematical & microscopic benchmarks...")

    g_ising, e_ising = representations.ising_generators()
    w18_cnot = [5, 3, -4, 3, -4, 5, -4, -3, 4, 3, 3, 5, -4, 3, 3, 4, -5, -3]
    w32_cnot = [
        -3, 4, 3, -5, 4, 5, 3, 4, 4, 3, -5, -5, 4, 4, -5, -5,
        -5, -3, -5, 4, 4, 4, -3, 5, -4, -3, -5, 3, -4, -4, -4, 3,
    ]

    # Dense 11x11 4D parity ULE phase map for smooth publication contouring in Fig. 9
    eps_ule_dense = [1e-3, 1.8e-3, 3e-3, 5.5e-3, 1e-2, 1.8e-2, 3e-2]
    gamma_ule_dense = [1e-6, 2.5e-6, 6e-6, 1.5e-5, 4e-5, 1e-4, 2.5e-4, 6e-4, 1.5e-3, 4e-3, 1e-2]

    out = {
        "depolarizing_diamond_norms_5d": ext_arc.verify_depolarizing_diamond_norms_5d(p=0.05),
        "pauli_vs_clifford_twirl": ext_arc.verify_pauli_vs_clifford_twirl_theorem(
            eta_leak=0.05, eta_z1=0.20
        ),
        "ising_minimal_words_omega2": ising.verify_ising_minimal_words_omega2(),
        "clifford_4d_parity_b3_sign": ising.verify_4d_clifford_parity_b3_sign(),
        "s4_rational_flow_lp": ising.verify_s4_rational_flow_lp(),
        "fibonacci_12d_lp_certificate": fibonacci_cecc.verify_12d_conjugation_identities_and_lp_certificate(),
        "kbs_precision_budget": fibonacci_cecc.scan_kbs_precision_budget_and_palindromic_split(),
        "imperfect_writhe_bilinear": ext_arc.verify_imperfect_writhe_bilinear_bound(),
        "garside_leak_L18_teven": fibonacci_cecc.garside_fiber_zero_cost_rewrite(
            w18_cnot, max_nodes=800, symmetry="T-even"
        ),
        "garside_leak_L18_todd": fibonacci_cecc.garside_fiber_zero_cost_rewrite(
            w18_cnot, max_nodes=800, symmetry="T-odd"
        ),
        "garside_leak_L32_teven": fibonacci_cecc.garside_fiber_zero_cost_rewrite(
            w32_cnot, max_nodes=800, symmetry="T-even"
        ),
        "multiqubit_3n_vs_4n": ext_arc.compute_multiqubit_3n_vs_4n_scaling(max_n=6),
        "four_anyon_t4_twist": ext_arc.verify_4anyon_quadruple_ribbon_twist_t4(),
        "ds3_full_8anyon": digital_hardware.compute_ds3_abg_spin_table(),
        "kitaev_tri_junction": microscopic_bdg.simulate_kitaev_tri_junction_scaling(
            l_arms=(4, 6, 8, 10), t_braid=120.0, n_steps=240
        ),
        "filter_1_over_f": magnus.compute_1_over_f_filter_integrals(
            [2, 2], [1, 1, 2, 2, 1, 1, 2, -2], g_ising, e_ising
        ),
        "ule_4d_phase_diagram": microscopic_bdg.simulate_ule_4d_parity_phase_diagram(
            eps_hyb_grid=eps_ule_dense,
            gamma_grid=gamma_ule_dense,
        ),
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "extended_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"[ExtBench] Saved {out_path} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
