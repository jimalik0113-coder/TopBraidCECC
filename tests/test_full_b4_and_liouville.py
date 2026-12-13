"""
Unit tests verifying full-B4 Ising, 25D Liouville, writhe-compiled twirling,
two-stage palindromic kick, Garside fiber, braid filter, BdG tomography, and D(S_3) theorems:
  1. Physical vs SU(2) Fibonacci 10th-power sign distinction (+I_2, +I_5 vs -I_2).
  2. Full 3-generator B_4 Ising mod-2 tangent automaton (48 -> 384 states, V_4 lock).
  3. 25D Liouville 4-block superoperator decomposition theorem (P_2xZ_2 fails on CL->LC, P_2xZ_5 kills all 3).
  4. Zero-Overhead Writhe-Compiled Twirling at L=16 (10/10 Z_10 sectors, scalar-on-V_C entanglement invariance).
  5. Second-order Magnus Omega_2 O(eps^3) truncation accuracy.
  6. Two-Stage Iterative Palindromic Micro-Kick length & Omega_2 reduction with slope 2.00.
  7. Constructive T-even Positive-Cone basis in R^6 + 12D mixed T-even/T-odd triangular decoupling.
  8. Garside equivalence fiber zero-cost rewriting on 6-anyon [CNOT] (||dU|| < 1e-13, dLeak < 1e-14).
  9. Discrete Braid Filter Function F(omega) high-pass scaling (omega^0 -> omega^2).
 10. Microscopic BdG single-step effective Magnus tomography (>99.9% axis alignment & T-even purity)
     and D(S_3) {A, B, G} closed fusion & topological spin table.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.linalg import expm

from topbraidcecc.representations import (
    I2,
    fibonacci_1q_generators,
    ising_generators,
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
    verify_liouville_four_block_theorem,
    verify_writhe_compiled_twirling_l16,
)
from topbraidcecc.fibonacci_cecc import (
    CocycleMITM1Q,
    compile_cecc_kick_kbs,
    compile_cecc_kick_two_stage,
    garside_fiber_zero_cost_rewrite,
    verify_teven_positive_cone_and_mixed_12d,
)
from topbraidcecc.microscopic_bdg import extract_bdg_effective_magnus
from topbraidcecc.digital_hardware import compute_ds3_abg_spin_table


def test_fibonacci_tenth_power_signs() -> None:
    res = verify_fibonacci_tenth_power_signs()
    assert res["phys_2d_B1_10_minus_plusI_fro"] < 1e-13
    assert res["phys_2d_B2_10_minus_plusI_fro"] < 1e-13
    assert res["su2_2d_B1_10_minus_minusI_fro"] < 1e-13
    assert res["su2_2d_B2_10_minus_minusI_fro"] < 1e-13
    assert res["phys_5d_max_Sj_10_minus_plusI_fro"] < 1e-13


def test_full_b4_3gen_ising_v4_obstruction() -> None:
    res = verify_b4_3gen_mod2_cocycle_theorem()
    assert res["b4_theorem_holds_all_finite_L"] is True
    assert res["b3_2gen_automaton"]["total_reachable_states"] == 48
    assert res["b4_3gen_automaton"]["total_reachable_states"] == 384
    assert res["b4_3gen_automaton"]["zero_indep_reachable_gates"] == 4
    assert res["b4_3gen_automaton"]["zero_equal_reachable_gates"] == 4
    # Exact 3-gen BFS at L<=8 must also only find V_4 gates!
    bfs3 = bfs_ising_optimal_words(max_len=8, mode="indep_T_even", forbid_backtracking=True, n_gens=3)
    assert all(info["in_V4"] for info in bfs3["gates"].values())
    assert bfs3["num_reachable_gates"] <= 4 and bfs3["num_reachable_gates"] >= 3
    bfs3_eq = bfs_ising_optimal_words(max_len=8, mode="equal_T_even", forbid_backtracking=True, n_gens=3)
    assert all(info["in_V4"] for info in bfs3_eq["gates"].values())
    assert bfs3_eq["num_reachable_gates"] == 4


def test_liouville_four_block_z2_vs_z5_theorem() -> None:
    res = verify_liouville_four_block_theorem(eta=0.05)
    # Bare & P2 fail on CC->LC
    assert res["bare"]["CC_to_LC"] > 5e-2
    assert res["P2"]["CC_to_LC"] > 1e-2
    # P2xZ2 kills CC->LC and LC->CC, yet FAILS on 2*theta flip block CL->LC!
    assert res["P2xZ2"]["CC_to_LC"] < 1e-15
    assert res["P2xZ2"]["LC_to_CC"] < 1e-15
    assert res["P2xZ2"]["CL_to_LC"] > 4e-4
    assert abs(res["P2xZ2"]["CL_to_LC"] - res["P2"]["CL_to_LC"]) < 1e-12
    # P2xZ5 annihilates ALL THREE cross-sector blocks while leaving LC->LC ~ 2.0
    assert res["P2xZ5"]["CC_to_LC"] < 1e-15
    assert res["P2xZ5"]["LC_to_CC"] < 1e-15
    assert res["P2xZ5"]["CL_to_LC"] < 1e-15
    assert 1.9 < res["P2xZ5"]["LC_to_LC"] < 2.05


def test_zero_overhead_writhe_compiled_twirling_l16() -> None:
    res = verify_writhe_compiled_twirling_l16()
    assert res["extra_braid_depth"] == 0
    assert res["writhe_factorization_err_fro"] < 1e-14
    assert res["bell_entanglement_phase_invariance_err"] < 1e-14
    assert res["num_z10_sectors_covered"] == 10
    assert res["z5_algebraic_phase_sum"] < 1e-14
    assert res["z2_algebraic_phase_sum"] < 1e-14
    assert res["max_5d_unit_phase_err"] < 1e-13
    assert res["min_d_op"] < 0.04


def test_second_order_magnus_and_two_stage_kick() -> None:
    fg, fe = fibonacci_1q_generators(su2=True)
    word = [1, 2, -1, 2, 1, -2, -1, 2]
    w_id, om1, om2 = second_order_magnus(word, fg, fe, symmetry="T-odd")
    eps = 1e-3
    w_noisy = noisy_braid_unitary(word, fg, fe, eps, symmetry="T-odd")
    err1 = float(np.linalg.norm(w_noisy - w_id @ expm(-1.0j * eps * om1), ord="fro"))
    err2 = float(
        np.linalg.norm(w_noisy - w_id @ expm(-1.0j * eps * om1 - 1.0j * (eps**2) * om2), ord="fro")
    )
    assert err2 < 1e-2 * err1  # O(eps^3) vs O(eps^2)

    # Compare Two-Stage Palindromic vs Single-Shot KBS on Hadamard
    h_gate = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    ss = compile_cecc_kick_kbs(h_gate, delta_base=1e-7, delta_kick=1e-6)
    _, _, om2_ss = second_order_magnus(ss["cecc_word"], fg, fe, symmetry="T-odd")
    mitm8 = CocycleMITM1Q(half_len=8, symmetry="T-odd")
    ts = compile_cecc_kick_two_stage(
        h_gate, mitm8=mitm8, base_word=ss["base_word"], target_res=5e-5, palindromic=True
    )
    assert ts["cecc_len"] < ss["cecc_len"]
    assert ts["cecc_omega2_fro"] < float(np.linalg.norm(om2_ss, ord="fro"))
    assert ts["residual_omega1_total"] < 5e-5
    assert ts["cecc_ideal_err"] < 1e-6
    eps_grid = np.logspace(-4, -3, 5)
    errs = [
        unitary_diamond_distance_2d(
            noisy_braid_unitary(ts["cecc_word"], fg, fe, {1: e, 2: 1.37 * e}, symmetry="T-odd"),
            h_gate,
        )
        for e in eps_grid
    ]
    slope = float(np.polyfit(np.log10(eps_grid), np.log10(errs), 1)[0])
    assert 1.95 < slope < 2.08


def test_teven_positive_cone_and_mixed_12d_decoupling() -> None:
    res = verify_teven_positive_cone_and_mixed_12d(n_random_targets=25, seed=2026)
    assert res["teven_cone_spans_R6"] is True
    assert res["mixed_12d_decoupling_verified"] is True
    assert res["pure_teven_max_todd_contamination"] < 1e-10
    assert res["max_pulse_ideal_err"] < 1e-13
    assert res["caratheodory_max_active_rays_observed"] <= 7


def test_garside_fiber_zero_cost_rewriting() -> None:
    # Seed 6-anyon braid containing adjacent YB & far-commutativity moves
    seed = [3, 4, 3, 5, 3, 4, 5, -3, 4, 5, 4, 3, 5, -4, 3, 4, 3, 5]
    res = garside_fiber_zero_cost_rewrite(seed, max_nodes=400, symmetry="T-even")
    assert res["fiber_explored_size"] > 10
    assert res["max_ideal_unitary_diff_fro"] < 1e-13
    assert res["leakage_diff"] < 1e-14
    assert res["fiber_max_to_min_ratio"] > 1.05


def test_discrete_braid_filter_function() -> None:
    ig, ie = ising_generators()
    omegas = np.logspace(-4, 0, 17)
    fb = discrete_braid_filter_function([2, 2], ig, ie, omegas, symmetry="T-even")
    fc = discrete_braid_filter_function([2, 1, 1, 2, 2, 1, 1, -2], ig, ie, omegas, symmetry="T-even")
    assert abs(fb["low_freq_slope"] - 0.0) < 1e-3
    assert abs(fc["low_freq_slope"] - 2.0) < 1e-2
    assert fc["F_dc"] < 1e-24
    assert fb["F_omega"][4] / fc["F_omega"][4] > 1e4


def test_bdg_effective_magnus_tomography() -> None:
    res = extract_bdg_effective_magnus(l_arm=4, mu=0.0, j_hyb_12=0.002, j_hyb_23=0.002, t_braid=100.0, n_steps=160)
    assert res["B1_Z_weight"] > 0.999
    assert res["B2_X_weight"] > 0.999
    assert res["B1_teven_purity"] > 0.999
    assert res["B2_teven_purity"] > 0.999


def test_ds3_abg_spin_table() -> None:
    res = compute_ds3_abg_spin_table()
    assert res["s_matrix_unitarity_err"] < 1e-14
    assert res["ABG_closed_subcategory"] is True
    assert res["G_x_G_fusion"] == ["A", "B", "G"]
    row_g = next(r for r in res["spin_table"] if r["anyon"] == "G")
    row_e = next(r for r in res["spin_table"] if r["anyon"] == "E")
    assert row_g["twist_order_q"] == 3
    assert row_e["twist_order_q"] == 2
