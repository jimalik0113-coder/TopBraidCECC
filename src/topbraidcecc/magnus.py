"""
First-order Magnus expansion, coherent error symmetry classes,
Yang-Baxter symmetry breaking diagnostics, and semidirect-product
tangent Lie group cocycle algebra G = SU(d) |x|_{Ad} su(d)^{(+)m}.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Sequence, Tuple
import numpy as np
from scipy.linalg import expm

from .representations import eval_word, pauli_vector

SymmetryType = Literal["T-even", "T-odd", "uniform_Z", "uniform_3axis"]


def step_error_hamiltonian(
    gen_idx: int,
    errs: Dict[int, np.ndarray],
    symmetry: SymmetryType = "T-even",
    channel: int | None = None,
) -> np.ndarray:
    """
    Return the local Hermitian error generator H_err(B_{gen_idx}) for a step.

    Parameters
    ----------
    gen_idx : int
        Signed braid generator index (+j or -j).
    errs : dict[int, ndarray]
        Mapping from positive generator index j -> H_j.
    symmetry : {"T-even", "T-odd", "uniform_Z", "uniform_3axis"}
        - "T-even": H_err(B_j^{+/-1}) = H_j
        - "T-odd":  H_err(B_j^{+/-1}) = sign(gen_idx) * H_j
        - "uniform_Z": H_err = Z (for 2D) or errs[1]
    channel : int or None
        If provided, only steps with abs(gen_idx) == channel contribute;
        other steps return the zero matrix.
    """
    j = abs(gen_idx)
    dim = next(iter(errs.values())).shape[0]
    if symmetry == "uniform_Z":
        if channel is not None and channel != 1:
            return np.zeros((dim, dim), dtype=np.complex128)
        # In 2D, Z = diag(1, -1) = errs[1]
        return errs[1].copy()

    if channel is not None and j != channel:
        return np.zeros((dim, dim), dtype=np.complex128)

    h = errs[j]
    if symmetry == "T-even":
        return h.copy()
    elif symmetry == "T-odd":
        return h.copy() if gen_idx > 0 else -h.copy()
    else:
        raise ValueError(f"Unsupported symmetry '{symmetry}' for single-matrix step error.")


def noisy_braid_unitary(
    word: Sequence[int],
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    epsilons: float | Dict[int, float],
    symmetry: SymmetryType = "T-even",
) -> np.ndarray:
    """
    Compute exact noisy unitary product:
        W_tilde = prod_{k=1}^L ( B_{g_k} exp(-i eps_{|g_k|} H_err(g_k)) )
    with right-to-left time ordering.
    """
    dim = next(iter(gens.values())).shape[0]
    w_tilde = np.eye(dim, dtype=np.complex128)
    for g in word:
        j = abs(g)
        eps = epsilons if isinstance(epsilons, (int, float)) else epsilons.get(j, 0.0)
        h_err = step_error_hamiltonian(g, errs, symmetry=symmetry)
        step = gens[g] @ expm(-1.0j * eps * h_err)
        w_tilde = step @ w_tilde
    return w_tilde


def first_order_magnus(
    word: Sequence[int],
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    symmetry: SymmetryType = "T-even",
    channel: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute ideal unitary W and first-order Magnus error generator
        Omega_1(W) = sum_{k=1}^L W_{k-1}^dag H_err(g_k) W_{k-1},
    where W_0 = I and W_k = B_{g_k} W_{k-1}.

    Returns (W, Omega_1).
    """
    dim = next(iter(gens.values())).shape[0]
    w = np.eye(dim, dtype=np.complex128)
    omega1 = np.zeros((dim, dim), dtype=np.complex128)
    for g in word:
        h_err = step_error_hamiltonian(g, errs, symmetry=symmetry, channel=channel)
        omega1 += w.conj().T @ h_err @ w
        w = gens[g] @ w
    omega1 = 0.5 * (omega1 + omega1.conj().T)
    return w, omega1


def multi_channel_magnus(
    word: Sequence[int],
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    channels: Sequence[int] = (1, 2),
    symmetry: SymmetryType = "T-even",
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """
    Compute (W, {c: Omega_1^{(c)}(W)}) across all specified independent channels.
    """
    dim = next(iter(gens.values())).shape[0]
    w = np.eye(dim, dtype=np.complex128)
    omegas = {c: np.zeros((dim, dim), dtype=np.complex128) for c in channels}
    for g in word:
        j = abs(g)
        if j in omegas:
            h_err = step_error_hamiltonian(g, errs, symmetry=symmetry, channel=j)
            omegas[j] += w.conj().T @ h_err @ w
        w = gens[g] @ w
    for c in omegas:
        omegas[c] = 0.5 * (omegas[c] + omegas[c].conj().T)
    return w, omegas


def tangent_element_2d(
    word: Sequence[int],
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    channels: Sequence[int] = (1, 2),
    symmetry: SymmetryType = "T-even",
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """
    Return the semidirect-product tangent Lie group element (W, {c: v^{(c)}})
    for a 2D representation, where Omega_1^{(c)} = sum_a v_a^{(c)} sigma_a.
    """
    w, omegas = multi_channel_magnus(word, gens, errs, channels=channels, symmetry=symmetry)
    vecs = {c: pauli_vector(om) for c, om in omegas.items()}
    return w, vecs


def cocycle_compose(
    w_right: np.ndarray,
    omega_right: np.ndarray,
    w_left: np.ndarray,
    omega_left: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Semidirect-product tangent Lie group multiplication for W = W_right W_left:
        (W_R, Omega_R) . (W_L, Omega_L) = (W_R W_L, Omega_L + W_L^dag Omega_R W_L).
    """
    w_tot = w_right @ w_left
    omega_tot = omega_left + w_left.conj().T @ omega_right @ w_left
    return w_tot, omega_tot


def magnus_truncation_residual(
    word: Sequence[int],
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    eps: float,
    symmetry: SymmetryType = "T-even",
) -> float:
    """
    Compute ||W_tilde - W exp(-i eps Omega_1(W))||_F to verify O(eps^2) scaling.
    """
    w_tilde = noisy_braid_unitary(word, gens, errs, eps, symmetry=symmetry)
    w, omega1 = first_order_magnus(word, gens, errs, symmetry=symmetry)
    approx = w @ expm(-1.0j * eps * omega1)
    return float(np.linalg.norm(w_tilde - approx, ord="fro"))


def yang_baxter_splitting(
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    i: int = 1,
    symmetry: SymmetryType = "T-even",
) -> Dict[str, float]:
    """
    Quantify ideal Yang-Baxter equivalence vs first-order Magnus symmetry breaking
    between word A = [i, i+1, i] and word B = [i+1, i, i+1].
    """
    word_a = [i, i + 1, i]
    word_b = [i + 1, i, i + 1]
    wa, oma = first_order_magnus(word_a, gens, errs, symmetry=symmetry)
    wb, omb = first_order_magnus(word_b, gens, errs, symmetry=symmetry)
    ideal_diff = float(np.linalg.norm(wa - wb, ord="fro"))
    delta_omega = oma - omb
    magnus_diff = float(np.linalg.norm(delta_omega, ord="fro"))
    return {
        "ideal_diff_fro": ideal_diff,
        "magnus_diff_fro": magnus_diff,
        "magnus_diff_op": float(np.linalg.norm(delta_omega, ord=2)),
    }


def second_order_magnus(
    word: Sequence[int],
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    symmetry: SymmetryType = "T-odd",
    weights: Dict[int, float] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact ideal unitary W and both first- and second-order discrete
    Magnus error generators (Omega_1, Omega_2) defined by
        W_tilde(eps) = W exp(-i eps Omega_1 - i eps^2 Omega_2 + O(eps^3)).

    Writing W_tilde = W prod_{k=1}^L exp(-i eps A_k) (right-to-left) with
    A_k = W_{k-1}^dag (w_{|g_k|} H_err(g_k)) W_{k-1}, BCH expansion yields
        Omega_1 = sum_{k=1}^L A_k,
        Omega_2 = (-i / 2) sum_{1 <= j < k <= L} [A_k, A_j],
    evaluated in O(L) time via prefix sums.
    """
    dim = next(iter(gens.values())).shape[0]
    w = np.eye(dim, dtype=np.complex128)
    omega1 = np.zeros((dim, dim), dtype=np.complex128)
    omega2 = np.zeros((dim, dim), dtype=np.complex128)
    for g in word:
        j = abs(g)
        wt = 1.0 if weights is None else float(weights.get(j, 1.0))
        h_err = wt * step_error_hamiltonian(g, errs, symmetry=symmetry)
        a_k = w.conj().T @ h_err @ w
        omega2 += (-0.5j) * (a_k @ omega1 - omega1 @ a_k)
        omega1 += a_k
        w = gens[g] @ w
    omega1 = 0.5 * (omega1 + omega1.conj().T)
    omega2 = 0.5 * (omega2 + omega2.conj().T)
    return w, omega1, omega2


def discrete_braid_filter_function(
    word: Sequence[int],
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    omegas: Sequence[float],
    symmetry: SymmetryType = "T-even",
    weights: Dict[int, float] | None = None,
) -> Dict[str, object]:
    """
    Compute the discrete braid filter function for time-correlated (e.g., 1/f^alpha)
    low-frequency noise with dimensionless angular frequency omega * tau_braid:
        F(omega) = || sum_{k=1}^L e^{i omega (k - 1)} W_{k-1}^dag H_err(g_k) W_{k-1} ||_F^2.

    At DC (omega -> 0), F(0) = ||Omega_1(W)||_F^2:
      - Bare / standard words satisfy F(omega) ~ F(0) * omega^0 (flat DC passband).
      - CECC Magnus-zero words satisfy F(0) = 0 and F(omega) ~ c_2 * omega^2
        (second-order high-pass filter suppressing 1/f^alpha low-frequency noise
        below a well-defined cutoff omega_c * tau_braid).
    """
    dim = next(iter(gens.values())).shape[0]
    w = np.eye(dim, dtype=np.complex128)
    a_steps: List[np.ndarray] = []
    for g in word:
        j = abs(g)
        wt = 1.0 if weights is None else float(weights.get(j, 1.0))
        h_err = wt * step_error_hamiltonian(g, errs, symmetry=symmetry)
        a_steps.append(w.conj().T @ h_err @ w)
        w = gens[g] @ w
    a_arr = np.asarray(a_steps, dtype=np.complex128)
    k_idx = np.arange(len(word), dtype=np.float64)
    om_arr = np.asarray(omegas, dtype=np.float64)
    f_vals = np.empty(len(om_arr), dtype=np.float64)
    for idx, om in enumerate(om_arr):
        phases = np.exp(1.0j * om * k_idx)
        s_mat = np.tensordot(phases, a_arr, axes=([0], [0]))
        f_vals[idx] = float(np.linalg.norm(s_mat, ord="fro") ** 2)

    # Low-frequency log-log slope over lowest 4 positive frequencies
    pos = (om_arr > 0) & (f_vals > 1e-30)
    slope = float("nan")
    if int(np.sum(pos)) >= 4:
        om_lo = om_arr[pos][:4]
        fv_lo = f_vals[pos][:4]
        slope = float(np.polyfit(np.log10(om_lo), np.log10(fv_lo), 1)[0])

    # Analytical dipole moment norm ||sum_{k=0}^{L-1} k A_k||_F^2 (coeff of omega^2 when F(0)=0)
    dipole_mat = np.tensordot(k_idx, a_arr, axes=([0], [0]))
    dipole_sq = float(np.linalg.norm(dipole_mat, ord="fro") ** 2)
    dc_sq = float(np.linalg.norm(np.sum(a_arr, axis=0), ord="fro") ** 2)

    return {
        "omegas": [float(x) for x in om_arr],
        "F_omega": [float(x) for x in f_vals],
        "low_freq_slope": slope,
        "F_dc": dc_sq,
        "omega2_coeff": dipole_sq,
        "word_length": len(word),
    }


def compute_1_over_f_filter_integrals(
    word_bare: Sequence[int],
    word_cecc: Sequence[int],
    gens: Dict[int, np.ndarray],
    errs: Dict[int, np.ndarray],
    symmetry: SymmetryType = "T-even",
    omega_ir: float = 1e-5,
    omega_uv_list: Sequence[float] = (1e-2, 1e-1, 0.2, 0.5),
    alphas: Sequence[float] = (0.8, 1.0, 1.2),
    n_quad: int = 2000,
) -> Dict[str, object]:
    """
    Section 3.2: Evaluate the two-channel independent discrete braid filter function
        F(w) = (1/2) sum_{c=1,2} || sum_{k in c} e^{i w (k + 0.5)} W_{k-1}^dag H_{g_k} W_{k-1} ||_F^2
    and integrate against colored 1/f^alpha noise spectra S(w) = 1 / w^alpha over
    [omega_ir, omega_uv] on a dense log-spaced quadrature grid.
    """
    def _channel_filter(word: Sequence[int], om_grid: np.ndarray) -> np.ndarray:
        dim = next(iter(gens.values())).shape[0]
        w_cur = np.eye(dim, dtype=np.complex128)
        ch_steps: Dict[int, List[Tuple[int, np.ndarray]]] = {1: [], 2: []}
        for k, g in enumerate(word):
            j = abs(g)
            h_err = step_error_hamiltonian(g, errs, symmetry=symmetry)
            if j in ch_steps:
                ch_steps[j].append((k, w_cur.conj().T @ h_err @ w_cur))
            w_cur = gens[g] @ w_cur
        f_tot = np.zeros(len(om_grid), dtype=np.float64)
        for ch in (1, 2):
            if not ch_steps[ch]:
                continue
            ks = np.array([p[0] + 0.5 for p in ch_steps[ch]], dtype=np.float64)
            mats = np.asarray([p[1] for p in ch_steps[ch]], dtype=np.complex128)
            # Vectorized evaluation: phases shape (n_om, n_steps)
            phases = np.exp(1.0j * np.outer(om_grid, ks))
            s_mats = np.tensordot(phases, mats, axes=([1], [0]))  # (n_om, dim, dim)
            f_tot += 0.5 * np.sum(np.abs(s_mats) ** 2, axis=(1, 2))
        return f_tot

    # Pointwise checkpoints
    chk_oms = np.array([1e-4, 1e-3, 1e-2, 1e-1, 0.2, 0.32], dtype=np.float64)
    fb_chk = _channel_filter(word_bare, chk_oms)
    fc_chk = _channel_filter(word_cecc, chk_oms)
    pointwise = {
        f"{w:g}": {
            "F_bare": float(fb),
            "F_cecc": float(fc),
            "suppression_ratio": float(fb / max(fc, 1e-30)),
        }
        for w, fb, fc in zip(chk_oms, fb_chk, fc_chk)
    }

    # Exact low-freq slope of CECC
    om_lo = np.geomspace(1e-5, 1e-3, 8)
    fc_lo = _channel_filter(word_cecc, om_lo)
    cecc_slope = float(np.polyfit(np.log10(om_lo), np.log10(fc_lo), 1)[0])

    # Integrated 1/f^alpha gains across omega_uv and alpha
    integrals: Dict[str, Dict[str, float]] = {}
    for alpha in alphas:
        row: Dict[str, float] = {}
        for w_uv in omega_uv_list:
            # Change of variable u = log(w): integral F(w) w^{-alpha} dw = integral F(e^u) e^{(1-alpha)u} du
            u_grid = np.linspace(np.log(omega_ir), np.log(w_uv), n_quad)
            w_grid = np.exp(u_grid)
            fb = _channel_filter(word_bare, w_grid)
            fc = _channel_filter(word_cecc, w_grid)
            weight = w_grid ** (1.0 - alpha)
            ib = float(np.trapezoid(fb * weight, u_grid))
            ic = float(np.trapezoid(fc * weight, u_grid))
            row[f"w_uv={w_uv:g}"] = ib / max(ic, 1e-30)
        integrals[f"alpha={alpha:g}"] = row

    return {
        "cecc_low_freq_slope": cecc_slope,
        "pointwise": pointwise,
        "integrals_1_over_f_alpha": integrals,
    }
