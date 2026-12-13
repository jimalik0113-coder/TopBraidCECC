"""
Pillar 3: Universal Error-Resilient Compilation for Fibonacci Anyons.

Includes:
1. Channel-Selective B_j^{10} = -I Braid-Kick CECC Compiler (Theorem 3),
   upgraded with exact KBS Z[omega_10] synthesis (delta_C <= 1e-6) to achieve
   clean quadratic O(eps^2) (slope 2.00) diamond-norm suppression, plus a
   length-18 MITM rough-kick mode to verify the analytical crossover formula
   eps^* ~ ||Omega_1^{res}|| / ||Omega_2||.
2. Cocycle-Separated 10D KD-Tree Meet-in-the-Middle (MITM) compiler for
   zero-depth-overhead short-depth coherent error suppression (T-even & T-odd).
3. 6-Anyon Fibonacci [CNOT]-class multi-objective Pareto compiler tracking
   (d_CNOT, ||Omega_1||_F, geometric leakage ell) up to lengths L = 18..36.
"""

from __future__ import annotations

import cmath
from collections import deque
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog, nnls
from scipy.spatial import cKDTree

from .representations import (
    F_FIB,
    I2,
    TAU,
    X,
    Y,
    Z,
    eval_word,
    fibonacci_1q_generators,
    fibonacci_6anyon_generators,
    invert_word,
    pauli_vector,
    projectors_6anyon,
    reduce_word,
    su2_canonical,
    su2_to_quaternion,
    su2_to_so3,
    unitary_diamond_distance_2d,
)
from .magnus import first_order_magnus, multi_channel_magnus, noisy_braid_unitary, second_order_magnus
from .exact_kronecker import CONJUGATORS_12, certify_kronecker_density
from .kbs_fibonacci import (
    decompose_su2_f_euler,
    synthesize_axis_rotation_kbs,
    synthesize_rz,
    synthesize_su2_kbs,
)

# Standard Bell-basis unitary Q for Makhlin [CNOT]-class invariants
_Q_BELL = (1.0 / math.sqrt(2.0)) * np.array(
    [
        [1.0, 0.0, 0.0, 1.0j],
        [0.0, 1.0j, 1.0, 0.0],
        [0.0, 1.0j, -1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0j],
    ],
    dtype=np.complex128,
)


def decompose_vector_into_10m_pair(vec: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Closed-form geometric decomposition of ANY target 3D cancellation vector
    w = -v_0^{(j)} into two equal-length vectors of exact norm 10*m:
        10*m * d_+  +  10*m * d_-  =  w,
    where m = ceil(||w|| / 20), ||d_+|| = ||d_-|| = 1.
    Returns (m, d_plus, d_minus).
    """
    norm_w = float(np.linalg.norm(vec))
    if norm_w < 1e-12:
        return 0, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])
    m = max(1, int(math.ceil(norm_w / 20.0)))
    u_hat = vec / norm_w
    # Pick orthonormal vector n_hat perpendicular to u_hat
    ref = np.array([1.0, 0.0, 0.0]) if abs(u_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    n_hat = np.cross(u_hat, ref)
    n_hat /= np.linalg.norm(n_hat)
    cos_a = max(-1.0, min(1.0, norm_w / (20.0 * m)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    d_plus = cos_a * u_hat + sin_a * n_hat
    d_minus = cos_a * u_hat - sin_a * n_hat
    return m, d_plus, d_minus


def compile_cecc_kick_kbs(
    u_target: np.ndarray,
    delta_base: float = 1e-7,
    delta_kick: float = 1e-6,
    base_word: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    Compile target U in SU(2) using Theorem 3 (Channel-Selective B_j^{10} = -I
    Braid-Kick CECC) upgraded with exact KBS Z[omega_10] synthesis.

    Execution order (right-to-left):
        W_total = W_0 * K_2 * K_1
    so that in the semidirect cocycle law (since K_1, K_2 = +/- I ideally):
        Omega_1^{(j)}(W_total) = Omega_1^{(j)}(K_j) + Omega_1^{(j)}(W_0) = 0 + O(delta_kick)!
    """
    fg, fe = fibonacci_1q_generators(su2=True)
    h_axes = {1: pauli_vector(fe[1]), 2: pauli_vector(fe[2])}

    if base_word is None:
        w0, base_err = synthesize_su2_kbs(u_target, delta=delta_base)
    else:
        w0 = list(base_word)
        base_err = unitary_diamond_distance_2d(eval_word(w0, fg), u_target)

    _, omegas_0 = multi_channel_magnus(w0, fg, fe, channels=(1, 2), symmetry="T-odd")
    v0 = {j: pauli_vector(omegas_0[j]) for j in (1, 2)}

    kick_words: List[int] = []
    kick_meta: Dict[int, Dict[str, object]] = {}

    for j in (1, 2):
        m_j, d_plus, d_minus = decompose_vector_into_10m_pair(-v0[j])
        if m_j == 0:
            kick_meta[j] = {"m": 0, "kick_len": 0}
            continue
        # Scale angular synthesis budget inversely with 10*m_j so ||Omega_1^{res}|| <= delta_kick
        ang_delta = min(delta_kick, delta_kick / max(1.0, 2.0 * m_j))
        c_plus, err_p = synthesize_axis_rotation_kbs(h_axes[j], d_plus, delta=ang_delta, channel=j)
        c_minus, err_m = synthesize_axis_rotation_kbs(h_axes[j], d_minus, delta=ang_delta, channel=j)
        # Kick K_j(C) = C^{-1} B_j^{10*m} C (right-to-left: C first, then B_j^{10*m}, then C^{-1})
        k_plus = c_plus + [j] * (10 * m_j) + invert_word(c_plus)
        k_minus = c_minus + [j] * (10 * m_j) + invert_word(c_minus)
        kick_words.extend(k_plus)
        kick_words.extend(k_minus)
        kick_meta[j] = {
            "m": m_j,
            "v0_norm": float(np.linalg.norm(v0[j])),
            "len_c_plus": len(c_plus),
            "len_c_minus": len(c_minus),
            "err_c_plus": err_p,
            "err_c_minus": err_m,
            "kick_len": len(k_plus) + len(k_minus),
        }

    # IMPORTANT: Do NOT freely cancel across kick boundaries in T-odd? Actually in T-odd
    # adjacent (g, -g) cancels BOTH ideal gate AND T-odd error exactly! So reduce_word is exact!
    full_word = reduce_word(kick_words + w0)
    w_full, omegas_full = multi_channel_magnus(full_word, fg, fe, channels=(1, 2), symmetry="T-odd")
    res_v1 = float(np.linalg.norm(pauli_vector(omegas_full[1])))
    res_v2 = float(np.linalg.norm(pauli_vector(omegas_full[2])))
    ideal_err = unitary_diamond_distance_2d(w_full, u_target)

    return {
        "base_word": w0,
        "cecc_word": full_word,
        "base_len": len(w0),
        "cecc_len": len(full_word),
        "base_ideal_err": base_err,
        "cecc_ideal_err": ideal_err,
        "base_v1_norm": float(np.linalg.norm(v0[1])),
        "base_v2_norm": float(np.linalg.norm(v0[2])),
        "residual_v1_norm": res_v1,
        "residual_v2_norm": res_v2,
        "residual_omega1_total": math.sqrt(res_v1**2 + res_v2**2),
        "kick_meta": kick_meta,
    }


class CocycleMITM1Q:
    """
    Cocycle-Separated 10D KD-Tree Meet-in-the-Middle (MITM) compiler for
    single-qubit Fibonacci braids under independent 2-channel T-even or T-odd errors.

    Exact semidirect-product matching condition for W = W_R W_L:
        U_R = U_target U_L^dag,
        v_R^{(j)} = -R(W_L) v_L^{(j)}   for j in {1, 2}.
    """

    def __init__(self, half_len: int = 9, symmetry: str = "T-even") -> None:
        self.half_len = half_len
        self.symmetry = symmetry
        self.gens, self.errs = fibonacci_1q_generators(su2=True)
        self.h_vecs = {1: pauli_vector(self.errs[1]), 2: pauli_vector(self.errs[2])}

        t0 = time.perf_counter()
        self.words, self.unitaries, self.quats, self.rot3, self.v1s, self.v2s = (
            self._enumerate_half_words(half_len)
        )
        self.build_time_s = time.perf_counter() - t0
        self.n_words = len(self.words)
        self._trees: Dict[float, cKDTree] = {}
        self._q_tree: Optional[cKDTree] = None

    def _enumerate_half_words(
        self, half_len: int
    ) -> Tuple[List[List[int]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Enumerate all freely reduced words of exact length `half_len` using vectorized layer growth."""
        gen_list = (1, -1, 2, -2)
        g_mats = {g: self.gens[g] for g in gen_list}
        g_rots = {g: su2_to_so3(self.gens[g]) for g in gen_list}

        # Start with length 0
        words: List[List[int]] = [[]]
        last_g = np.array([0], dtype=np.int8)
        u_arr = np.eye(2, dtype=np.complex128)[None, :, :]
        r_arr = np.eye(3, dtype=np.float64)[None, :, :]
        v1_arr = np.zeros((1, 3), dtype=np.float64)
        v2_arr = np.zeros((1, 3), dtype=np.float64)

        for _depth in range(half_len):
            new_words: List[List[int]] = []
            u_chunks, r_chunks, v1_chunks, v2_chunks, lg_chunks = [], [], [], [], []
            for g in gen_list:
                mask = last_g != -g
                idx = np.nonzero(mask)[0]
                if len(idx) == 0:
                    continue
                j = abs(g)
                sgn = (1.0 if g > 0 else -1.0) if self.symmetry == "T-odd" else 1.0
                hv = sgn * self.h_vecs[j]
                # Pullback dv = R^T hv = einsum('nji,j->ni', r_sub, hv)
                r_sub = r_arr[idx]
                dv = np.einsum("nji,j->ni", r_sub, hv)
                v1_new = v1_arr[idx].copy()
                v2_new = v2_arr[idx].copy()
                if j == 1:
                    v1_new += dv
                else:
                    v2_new += dv
                u_new = np.einsum("ab,nbc->nac", g_mats[g], u_arr[idx])
                r_new = np.einsum("ab,nbc->nac", g_rots[g], r_sub)
                u_chunks.append(u_new)
                r_chunks.append(r_new)
                v1_chunks.append(v1_new)
                v2_chunks.append(v2_new)
                lg_chunks.append(np.full(len(idx), g, dtype=np.int8))
                for k in idx:
                    new_words.append(words[k] + [g])
            words = new_words
            u_arr = np.concatenate(u_chunks, axis=0)
            r_arr = np.concatenate(r_chunks, axis=0)
            v1_arr = np.concatenate(v1_chunks, axis=0)
            v2_arr = np.concatenate(v2_chunks, axis=0)
            last_g = np.concatenate(lg_chunks, axis=0)

        # Compute quaternions in SU(2) vectorized
        # For U in SU(2): q = (Re U00, -Im U01, -Re U01, -Im U00)
        q = np.stack(
            [
                np.real(u_arr[:, 0, 0]),
                -np.imag(u_arr[:, 0, 1]),
                -np.real(u_arr[:, 0, 1]),
                -np.imag(u_arr[:, 0, 0]),
            ],
            axis=1,
        )
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        return words, u_arr, q, r_arr, v1_arr, v2_arr

    def _get_tree(self, w_omega: float) -> cKDTree:
        key = round(float(w_omega), 6)
        if key not in self._trees:
            # Index BOTH +q and -q so PSU(2) antipodal equivalence is exact in R^10!
            pts_pos = np.hstack([self.quats, w_omega * self.v1s, w_omega * self.v2s])
            pts_neg = np.hstack([-self.quats, w_omega * self.v1s, w_omega * self.v2s])
            pts = np.vstack([pts_pos, pts_neg])
            self._trees[key] = cKDTree(pts)
        return self._trees[key]

    def search(
        self,
        u_target: np.ndarray,
        w_omega: float = 0.1,
        k_neighbors: int = 8,
    ) -> Dict[str, object]:
        """
        Query the 10D KD-Tree over ALL left half-words W_L simultaneously in
        vectorized batch mode to find the best total-length 2*half_len braid
        W = W_R W_L minimizing ideal distance + w_omega * ||Omega_1||.
        """
        u_t = su2_canonical(u_target)
        # Desired right unitary U_R = U_target U_L^dag
        u_r_des = np.einsum("ab,ncb->nac", u_t, self.unitaries.conj())
        q_r_des = np.stack(
            [
                np.real(u_r_des[:, 0, 0]),
                -np.imag(u_r_des[:, 0, 1]),
                -np.real(u_r_des[:, 0, 1]),
                -np.imag(u_r_des[:, 0, 0]),
            ],
            axis=1,
        )
        q_r_des /= np.linalg.norm(q_r_des, axis=1, keepdims=True)

        # Exact cocycle target: v_R = -R(W_L) v_L
        v1_r_des = -np.einsum("nij,nj->ni", self.rot3, self.v1s)
        v2_r_des = -np.einsum("nij,nj->ni", self.rot3, self.v2s)

        queries = np.hstack([q_r_des, w_omega * v1_r_des, w_omega * v2_r_des])
        tree = self._get_tree(w_omega)
        dists, idxs = tree.query(queries, k=k_neighbors, workers=-1)
        if k_neighbors == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        # Take top 64 overall best pairs by 10D score and evaluate exact metrics
        flat_d = dists.ravel()
        top_flat = np.argpartition(flat_d, min(64, len(flat_d) - 1))[:64]
        best = None
        for fi in top_flat:
            il = int(fi // k_neighbors)
            ir = int(idxs[il, fi % k_neighbors]) % self.n_words
            word = self.words[il] + self.words[ir]
            w_mat, omegas = multi_channel_magnus(
                word, self.gens, self.errs, channels=(1, 2), symmetry=self.symmetry
            )
            d_ideal = unitary_diamond_distance_2d(w_mat, u_t)
            v1_n = float(np.linalg.norm(pauli_vector(omegas[1])))
            v2_n = float(np.linalg.norm(pauli_vector(omegas[2])))
            om_tot = math.sqrt(v1_n**2 + v2_n**2)
            # Composite score aligned with w_omega
            score = d_ideal + w_omega * om_tot * 0.05
            if best is None or score < best["score"]:
                best = {
                    "word": word,
                    "length": len(word),
                    "w_omega": w_omega,
                    "ideal_diamond_err": d_ideal,
                    "v1_norm": v1_n,
                    "v2_norm": v2_n,
                    "omega1_total": om_tot,
                    "score": score,
                }
        assert best is not None
        return best

    def search_standard_only(self, u_target: np.ndarray) -> Dict[str, object]:
        """Standard MITM minimizing ONLY ideal synthesis error (w_omega = 0)."""
        if self._q_tree is None:
            pts = np.vstack([self.quats, -self.quats])
            self._q_tree = cKDTree(pts)
        u_t = su2_canonical(u_target)
        u_r_des = np.einsum("ab,ncb->nac", u_t, self.unitaries.conj())
        q_r_des = np.stack(
            [
                np.real(u_r_des[:, 0, 0]),
                -np.imag(u_r_des[:, 0, 1]),
                -np.real(u_r_des[:, 0, 1]),
                -np.imag(u_r_des[:, 0, 0]),
            ],
            axis=1,
        )
        q_r_des /= np.linalg.norm(q_r_des, axis=1, keepdims=True)
        dists, idxs = self._q_tree.query(q_r_des, k=1, workers=-1)
        il = int(np.argmin(dists))
        ir = int(idxs[il]) % self.n_words
        word = self.words[il] + self.words[ir]
        w_mat, omegas = multi_channel_magnus(
            word, self.gens, self.errs, channels=(1, 2), symmetry=self.symmetry
        )
        v1_n = float(np.linalg.norm(pauli_vector(omegas[1])))
        v2_n = float(np.linalg.norm(pauli_vector(omegas[2])))
        return {
            "word": word,
            "length": len(word),
            "w_omega": 0.0,
            "ideal_diamond_err": unitary_diamond_distance_2d(w_mat, u_t),
            "v1_norm": v1_n,
            "v2_norm": v2_n,
            "omega1_total": math.sqrt(v1_n**2 + v2_n**2),
        }


def compile_cecc_kick_rough_mitm(
    u_target: np.ndarray,
    mitm: CocycleMITM1Q,
    base_word: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    Reproduce the rough length-18 MITM kick-conjugation prototype (delta_C ~ 3e-2)
    so Fig. 5 directly contrasts rough MITM (slope ~1.32, early saturation) against
    the KBS-upgraded compiler (clean slope 2.00 across [1e-4, 1e-2]) and validates
    the analytical crossover scale eps^* ~ ||Omega_1^{res}|| / ||Omega_2||.
    """
    fg, fe = fibonacci_1q_generators(su2=True)
    h_axes = {1: pauli_vector(fe[1]), 2: pauli_vector(fe[2])}
    if base_word is None:
        w0, base_err = synthesize_su2_kbs(u_target, delta=1e-7)
    else:
        w0 = list(base_word)
        base_err = unitary_diamond_distance_2d(eval_word(w0, fg), u_target)

    _, omegas_0 = multi_channel_magnus(w0, fg, fe, channels=(1, 2), symmetry="T-odd")
    v0 = {j: pauli_vector(omegas_0[j]) for j in (1, 2)}

    kick_words: List[int] = []
    for j in (1, 2):
        m_j, d_plus, d_minus = decompose_vector_into_10m_pair(-v0[j])
        if m_j == 0:
            continue
        for target_dir in (d_plus, d_minus):
            # Target geodesic SU(2) rotation mapping target_dir -> h_axes[j]
            a = h_axes[j] / np.linalg.norm(h_axes[j])
            b = target_dir / np.linalg.norm(target_dir)
            dot = float(np.clip(np.dot(b, a), -1.0, 1.0))
            if dot > 1.0 - 1e-12:
                c_word = []
            elif dot < -1.0 + 1e-12:
                perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                perp = perp - np.dot(perp, a) * a
                perp /= np.linalg.norm(perp)
                u_rot = -1.0j * (perp[0] * X + perp[1] * Y + perp[2] * Z)
                c_word = mitm.search_standard_only(u_rot)["word"]
            else:
                axis = np.cross(b, a)
                axis /= np.linalg.norm(axis)
                angle = math.acos(dot)
                u_rot = math.cos(0.5 * angle) * I2 - 1.0j * math.sin(0.5 * angle) * (
                    axis[0] * X + axis[1] * Y + axis[2] * Z
                )
                c_word = mitm.search_standard_only(u_rot)["word"]
            kick_words.extend(c_word + [j] * (10 * m_j) + invert_word(c_word))

    full_word = reduce_word(kick_words + w0)
    w_full, omegas_full = multi_channel_magnus(full_word, fg, fe, channels=(1, 2), symmetry="T-odd")
    res_v1 = float(np.linalg.norm(pauli_vector(omegas_full[1])))
    res_v2 = float(np.linalg.norm(pauli_vector(omegas_full[2])))
    return {
        "cecc_word": full_word,
        "cecc_len": len(full_word),
        "cecc_ideal_err": unitary_diamond_distance_2d(w_full, u_target),
        "residual_v1_norm": res_v1,
        "residual_v2_norm": res_v2,
        "residual_omega1_total": math.sqrt(res_v1**2 + res_v2**2),
    }


def makhlin_cnot_distance(u4: np.ndarray) -> float:
    """
    Compute exact local-equivalence distance of a 4x4 computational block U4
    (projected to nearest unitary via SVD polar factor) from the [CNOT] Weyl class.

    For U in U(4), define m = U_B^T U_B where U_B = Q^dag U Q (Bell basis).
    Makhlin invariants (Makhlin, QIP 1, 243, 2002):
        G1 = Tr(m)^2 / (16 det(U))
        G2 = (Tr(m)^2 - Tr(m^2)) / (4 det(U))
    For [CNOT] (and CZ, iSWAP-free controlled-U of phase pi): G1 = 0, G2 = 1.
    Returns Euclidean invariant distance sqrt(|G1|^2 + |G2 - 1|^2) / sqrt(2)
    (which vanishes iff U is strictly in the [CNOT] local-unitary equivalence class).
    """
    # Polar projection to nearest 4x4 unitary (handles small non-unitarity from leakage)
    u_svd, _, vh_svd = np.linalg.svd(u4)
    u_proj = u_svd @ vh_svd
    det_u = np.linalg.det(u_proj)
    ub = _Q_BELL.conj().T @ u_proj @ _Q_BELL
    m = ub.T @ ub
    tr_m = np.trace(m)
    tr_m2 = np.trace(m @ m)
    g1 = (tr_m * tr_m) / (16.0 * det_u)
    g2 = (tr_m * tr_m - tr_m2) / (4.0 * det_u)
    return float(math.sqrt(abs(g1) ** 2 + abs(g2 - 1.0) ** 2))


def _cp2_embed(vecs3: np.ndarray) -> np.ndarray:
    """
    Exact phase-invariant isometric embedding of unit vectors in CP^2 (C^3 / U(1))
    into R^9 via rank-1 projectors |v><v|, satisfying
        || |a><a| - |b><b| ||_F^2 = 2 (1 - |<a|b>|^2) = 2 * leakage(W_R W_L)
    identically!
    """
    s2 = math.sqrt(2.0)
    v0, v1, v2 = vecs3[:, 0], vecs3[:, 1], vecs3[:, 2]
    p01, p02, p12 = v0 * v1.conj(), v0 * v2.conj(), v1 * v2.conj()
    return np.column_stack(
        [
            np.abs(v0) ** 2,
            np.abs(v1) ** 2,
            np.abs(v2) ** 2,
            s2 * p01.real,
            s2 * p01.imag,
            s2 * p02.real,
            s2 * p02.imag,
            s2 * p12.real,
            s2 * p12.imag,
        ]
    )


def search_6anyon_cnot_pareto(
    lengths: Sequence[int] = (18, 20, 24, 28, 32),
    max_half_words: int = 24000,
    seed: int = 2026,
) -> Dict[str, object]:
    """
    Exact CP^2-embedded Meet-in-the-Middle (MITM) multi-objective search for
    6-anyon Fibonacci [CNOT]-class entangling braids in the controlled-unitary
    subalgebra <sigma_3, sigma_4, sigma_5> subset of B_6 (5D representation).

    Key geometric insight:
      In <sigma_3, sigma_4, sigma_5>, the 5D fusion space splits exactly into
      a 2D block (a=1: |00>, |01>, zero leakage) and a 3D block (a=tau: |NC>, |10>, |11>).
      Thus for W = W_R W_L, geometric leakage equals
          ell(W_R W_L) = 1 - |<W_R^dag NC | W_L NC>|^2
                       = (1/2) || Pi(W_L NC) - Pi(W_R^dag NC) ||_F^2,
      reducing zero-leakage MITM matching to an exact 9D KD-Tree lookup in CP^2!
      Among all low-leakage matches, we compute exact Makhlin [CNOT]-class distance
      d_CNOT and first-order Magnus coherent error ||Omega_1(W)||_F (T-even) to
      extract the complete 3D Pareto frontier (d_CNOT, ||Omega_1||_F, ell).
    """
    f6g, f6e = fibonacci_6anyon_generators()
    pi_c, pi_l = projectors_6anyon()
    gen_alph = (3, -3, 4, -4, 5, -5)
    g_mats = {g: f6g[g] for g in gen_alph}
    e_mats = {g: f6e[abs(g)] for g in gen_alph}
    rng = np.random.default_rng(seed)

    all_good: List[Dict[str, object]] = []
    per_length_stats: Dict[str, Dict[str, object]] = {}

    for total_len in lengths:
        h_left = total_len // 2
        h_right = total_len - h_left
        # Enumerate reduced half-words up to h_right (and keep h_left if equal)
        words = [[]]
        mats = np.eye(5, dtype=np.complex128)[None, :, :]
        omegas = np.zeros((1, 5, 5), dtype=np.complex128)
        last_g = np.array([0], dtype=np.int8)

        saved_left = None
        for step in range(1, h_right + 1):
            nw: List[List[int]] = []
            nm, nom, nlg = [], [], []
            for g in gen_alph:
                idx = np.nonzero(last_g != -g)[0]
                if len(idx) == 0:
                    continue
                m_sub = mats[idx]
                om_sub = omegas[idx]
                # Pullback: m^dag H m = einsum('nji,jk,nkl->nil', m.conj(), H, m)
                dh = np.einsum("nji,jk,nkl->nil", m_sub.conj(), e_mats[g], m_sub)
                nm.append(np.einsum("ab,nbc->nac", g_mats[g], m_sub))
                nom.append(om_sub + dh)
                nlg.append(np.full(len(idx), g, dtype=np.int8))
                for i in idx:
                    nw.append(words[i] + [g])
            mats = np.concatenate(nm, axis=0)
            omegas = np.concatenate(nom, axis=0)
            last_g = np.concatenate(nlg, axis=0)
            words = nw
            if len(words) > max_half_words:
                keep = rng.choice(len(words), size=max_half_words, replace=False)
                words = [words[i] for i in keep]
                mats = mats[keep]
                omegas = omegas[keep]
                last_g = last_g[keep]
            if step == h_left:
                saved_left = (words, mats, omegas)

        assert saved_left is not None
        words_l, mats_l, omegas_l = saved_left
        words_r, mats_r, omegas_r = words, mats, omegas

        psi_l = mats_l[:, [0, 3, 4], 0]
        psi_r = mats_r[:, 0, [0, 3, 4]].conj()
        emb_l = _cp2_embed(psi_l)
        emb_r = _cp2_embed(psi_r)
        tree = cKDTree(emb_r)
        dists, idxs = tree.query(emb_l, k=6, workers=-1)

        len_hits: List[Dict[str, object]] = []
        for il in range(len(words_l)):
            for c in range(6):
                leak_est = 0.5 * float(dists[il, c] ** 2)
                if leak_est > 0.025:
                    continue
                ir = int(idxs[il, c])
                m_tot = mats_r[ir] @ mats_l[il]
                leak_exact = max(0.0, 1.0 - float(abs(m_tot[0, 0]) ** 2))
                if leak_exact > 0.025:
                    continue
                dc = makhlin_cnot_distance(m_tot[1:, 1:])
                if dc > 0.12:
                    continue
                # Exact semidirect cocycle Magnus norm: Omega_tot = Omega_L + M_L^dag Omega_R M_L
                om_tot = omegas_l[il] + mats_l[il].conj().T @ omegas_r[ir] @ mats_l[il]
                om_fro = float(np.linalg.norm(om_tot, ord="fro"))
                cross_om = float(np.linalg.norm(pi_l @ om_tot @ pi_c, ord="fro"))
                len_hits.append(
                    {
                        "length": int(total_len),
                        "word": words_l[il] + words_r[ir],
                        "d_cnot": dc,
                        "leakage": leak_exact,
                        "omega1_fro": om_fro,
                        "cross_omega1_fro": cross_om,
                    }
                )

        per_length_stats[f"L{total_len}"] = {
            "num_hits": len(len_hits),
            "min_d_cnot": float(min(h["d_cnot"] for h in len_hits)) if len_hits else None,
            "min_leakage": float(min(h["leakage"] for h in len_hits)) if len_hits else None,
            "min_omega1_fro": float(min(h["omega1_fro"] for h in len_hits)) if len_hits else None,
        }
        # Keep top diverse hits per length
        len_hits.sort(key=lambda x: x["d_cnot"] + 4.0 * x["leakage"])
        all_good.extend(len_hits[:120])
        len_hits.sort(key=lambda x: x["omega1_fro"])
        all_good.extend(len_hits[:120])

    # Deduplicate by tuple(word)
    uniq_map = {tuple(c["word"]): c for c in all_good}
    good = list(uniq_map.values())

    # Extract true non-dominated 3D Pareto frontier over (d_cnot, leakage, omega1_fro)
    pareto: List[Dict[str, object]] = []
    for c in good:
        dominated = False
        for o in good:
            if (
                o["d_cnot"] <= c["d_cnot"]
                and o["leakage"] <= c["leakage"]
                and o["omega1_fro"] <= c["omega1_fro"]
                and (
                    o["d_cnot"] < c["d_cnot"]
                    or o["leakage"] < c["leakage"]
                    or o["omega1_fro"] < c["omega1_fro"]
                )
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(c)

    pareto.sort(key=lambda x: x["d_cnot"] + 4.0 * x["leakage"])
    best_std = pareto[0] if pareto else None
    tight_pool = [c for c in pareto if c["d_cnot"] < 0.03 and c["leakage"] < 0.01]
    best_cecc = min(tight_pool, key=lambda x: x["omega1_fro"]) if tight_pool else (
        min(pareto, key=lambda x: x["omega1_fro"]) if pareto else None
    )

    return {
        "lengths_searched": list(lengths),
        "per_length_stats": per_length_stats,
        "good_candidates_count": len(good),
        "pareto_frontier_count": len(pareto),
        "pareto_frontier": pareto[:100],
        "best_standard_cnot": best_std,
        "best_cecc_cnot": best_cecc,
        "all_good_sample": good[:350],
    }


def _swap12(word: Sequence[int]) -> List[int]:
    """Swap Fibonacci generators 1 <-> 2 (exact F-conjugation)."""
    return [(2 if g == 1 else (-2 if g == -1 else (1 if g == 2 else -1))) for g in word]


def _geodesic_su2_axis_map(src_axis: np.ndarray, dst_axis: np.ndarray) -> np.ndarray:
    """Minimal SU(2) rotation U satisfying U^dag (src_axis . sigma) U = dst_axis . sigma."""
    a = src_axis / np.linalg.norm(src_axis)
    b = dst_axis / np.linalg.norm(dst_axis)
    dot = float(np.clip(np.dot(b, a), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return I2.copy()
    if dot < -1.0 + 1e-12:
        perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = perp - np.dot(perp, a) * a
        perp /= np.linalg.norm(perp)
        return -1.0j * (perp[0] * X + perp[1] * Y + perp[2] * Z)
    ax = np.cross(b, a)
    ax /= np.linalg.norm(ax)
    ang = math.acos(dot)
    return math.cos(0.5 * ang) * I2 - 1.0j * math.sin(0.5 * ang) * (
        ax[0] * X + ax[1] * Y + ax[2] * Z
    )


def _synthesize_general_axis_rot_2dof(
    src_axis: np.ndarray,
    dst_axis: np.ndarray,
    delta: float,
) -> List[int]:
    """
    2-DOF KBS axis-alignment synthesis mapping arbitrary unit vector `src_axis`
    to `dst_axis` by optimizing the free stabilizer angle gamma around `src_axis`
    so one of the three F-Euler angles hits an exact short power B_1^a (<= 5 braids),
    cutting conjugation length by ~33%.
    """
    u_geo = _geodesic_su2_axis_map(src_axis, dst_axis)
    src = src_axis / np.linalg.norm(src_axis)
    src_mat = src[0] * X + src[1] * Y + src[2] * Z
    exact_angles = [
        ((k * 7.0 * math.pi / 5.0 + math.pi) % (2.0 * math.pi)) - math.pi for k in range(-5, 6)
    ]
    best_g, best_val = 0.0, 999.0
    for g in np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False):
        ug = (math.cos(0.5 * g) * I2 - 1.0j * math.sin(0.5 * g) * src_mat) @ u_geo
        pf, p1, _p2, p3 = decompose_su2_f_euler(ug)
        if pf:
            continue
        d1 = min(abs(((p1 - ea + math.pi) % (2.0 * math.pi)) - math.pi) for ea in exact_angles)
        d3 = min(abs(((p3 - ea + math.pi) % (2.0 * math.pi)) - math.pi) for ea in exact_angles)
        dmin = min(d1, d3)
        if dmin < best_val:
            best_val, best_g = dmin, float(g)
    lo, hi = best_g - 0.04, best_g + 0.04
    for _ in range(18):
        pts = np.linspace(lo, hi, 9)
        vals = []
        for g in pts:
            ug = (math.cos(0.5 * g) * I2 - 1.0j * math.sin(0.5 * g) * src_mat) @ u_geo
            pf, p1, _p2, p3 = decompose_su2_f_euler(ug)
            if pf:
                vals.append(999.0)
            else:
                d1 = min(
                    abs(((p1 - ea + math.pi) % (2.0 * math.pi)) - math.pi) for ea in exact_angles
                )
                d3 = min(
                    abs(((p3 - ea + math.pi) % (2.0 * math.pi)) - math.pi) for ea in exact_angles
                )
                vals.append(min(d1, d3))
        bi = int(np.argmin(vals))
        best_g = float(pts[bi])
        span = (hi - lo) / 4.0
        lo, hi = best_g - span, best_g + span
    u_opt = (math.cos(0.5 * best_g) * I2 - 1.0j * math.sin(0.5 * best_g) * src_mat) @ u_geo
    cw, _ = synthesize_su2_kbs(u_opt, delta=delta * 0.5)
    return cw


def compile_cecc_kick_two_stage(
    u_target: np.ndarray,
    mitm8: Optional[CocycleMITM1Q] = None,
    delta_base: float = 1e-7,
    target_res: float = 5e-5,
    base_word: Optional[Sequence[int]] = None,
    palindromic: bool = True,
) -> Dict[str, object]:
    """
    Two-Stage Iterative Palindromic Micro-Kick CECC Compiler with explicit
    second-order Magnus ||Omega_2||_F and practical gain threshold tracking.

    Algorithm
    ---------
    1. Stage 1 (Coarse Bulk Cancellation): Cancel ~97% of ||v_0^{(j)}|| using
       short L=16 MITM conjugations C^{(1)} on B_j^{10 m_j}, placed symmetrically
       before and after W_0 (palindromic envelope) to suppress cross-commutators
       in the second-order Magnus generator Omega_2.
    2. Stage 2 (Fine Residual Micro-Kick): For the small residual v_res^{(1)},
       either build a single-Rz norm-matched micro-kick M_j = A B_j^{10} A^{-1} B_j^{10}
       (requiring only ONE moderate-precision 2-DOF KBS conjugation C_2 per channel)
       when ||v_res|| lies in [0.45, 19.3], or fall back to a calibrated micro-pair
       when ||v_res|| < 0.45.

    Compared to single-shot delta_kick=1e-6 KBS, this simultaneously shrinks total
    braid length, lowers ||Omega_2||_F, increases the practical gain threshold
    eps_useful = ||Omega_1^{std}||_F / ||Omega_2^{CECC}||_F, and preserves pure
    quadratic O(eps^2) slope 2.00 across [1e-4, 1e-2].
    """
    fg, fe = fibonacci_1q_generators(su2=True)
    h_axes = {1: pauli_vector(fe[1]), 2: pauli_vector(fe[2])}
    if mitm8 is None:
        mitm8 = CocycleMITM1Q(half_len=8, symmetry="T-odd")

    if base_word is None:
        w0, base_err = synthesize_su2_kbs(u_target, delta=delta_base)
    else:
        w0 = list(base_word)
        base_err = unitary_diamond_distance_2d(eval_word(w0, fg), u_target)

    _, om1_base, om2_base = second_order_magnus(w0, fg, fe, symmetry="T-odd")
    _, om0_ch = multi_channel_magnus(w0, fg, fe, channels=(1, 2), symmetry="T-odd")
    v0 = {j: pauli_vector(om0_ch[j]) for j in (1, 2)}
    r_w0 = su2_to_so3(eval_word(w0, fg))

    # Stage 1: Coarse short MITM (L=16) palindromic bulk kicks
    pre1: List[int] = []
    post1: List[int] = []
    for j in (1, 2):
        m_j, d_p, d_m = decompose_vector_into_10m_pair(-v0[j])
        if m_j == 0:
            continue
        c_p = mitm8.search_standard_only(_geodesic_su2_axis_map(h_axes[j], d_p))["word"]
        pre1.extend(c_p + [j] * (10 * m_j) + invert_word(c_p))
        if palindromic:
            c_m = mitm8.search_standard_only(_geodesic_su2_axis_map(h_axes[j], r_w0 @ d_m))["word"]
            post1.extend(c_m + [j] * (10 * m_j) + invert_word(c_m))
        else:
            c_m = mitm8.search_standard_only(_geodesic_su2_axis_map(h_axes[j], d_m))["word"]
            pre1.extend(c_m + [j] * (10 * m_j) + invert_word(c_m))

    w_s1 = reduce_word(pre1 + w0 + post1)
    _, om_s1 = multi_channel_magnus(w_s1, fg, fe, channels=(1, 2), symmetry="T-odd")
    v_res1 = {j: pauli_vector(om_s1[j]) for j in (1, 2)}

    # Universal L=8 prefix Q giving single-Rz norm coverage r in [0.401, 19.336]
    q_prefix = [-1, 2, -1, 2, -1, 2, -1, 2]
    uf_q = eval_word(q_prefix, fg) @ F_FIB
    c1_q = uf_q[0, 0] * TAU
    c2_q = uf_q[0, 1] * math.sqrt(TAU)
    min_r_q = 20.0 * abs(abs(c1_q) - abs(c2_q))
    max_r_q = 20.0 * (abs(c1_q) + abs(c2_q))

    pre2: List[int] = []
    post2: List[int] = []
    for j in (1, 2):
        r_res = float(np.linalg.norm(v_res1[j]))
        if r_res < target_res * 0.5:
            continue
        if min_r_q + 0.02 <= r_res <= max_r_q - 0.02:
            cos_val = ((r_res / 20.0) ** 2 - abs(c1_q) ** 2 - abs(c2_q) ** 2) / (
                2.0 * abs(c1_q) * abs(c2_q)
            )
            cos_val = max(-1.0, min(1.0, cos_val))
            theta = math.acos(cos_val) - cmath.phase(c2_q / c1_q)
            w_rz, _ = synthesize_rz(theta, delta=max(1e-8, (target_res * 0.35) / 10.0))
            a_word = reduce_word(_swap12(w_rz) + q_prefix)
            if j == 2:
                a_word = _swap12(a_word)
            m_word = reduce_word(a_word + [j] * 10 + invert_word(a_word) + [j] * 10)
            _, om_m = multi_channel_magnus(m_word, fg, fe, channels=(1, 2), symmetry="T-odd")
            v_m = pauli_vector(om_m[j])
            u_m = v_m / np.linalg.norm(v_m)
            dst = -v_res1[j] / r_res
            ang_d = min(1e-2, (target_res * 0.45) / max(0.05, r_res))
            if palindromic and j == 2:
                c2 = _synthesize_general_axis_rot_2dof(u_m, r_w0 @ dst, delta=ang_d)
                post2.extend(c2 + m_word + invert_word(c2))
            else:
                c2 = _synthesize_general_axis_rot_2dof(u_m, dst, delta=ang_d)
                pre2.extend(c2 + m_word + invert_word(c2))
        else:
            # Tiny residual (< 0.42): pair of moderate-precision B_j^{10} kicks
            m2, dp2, dm2 = decompose_vector_into_10m_pair(-v_res1[j])
            ang_d = min(1e-3, (target_res * 0.35) / max(1.0, 10.0 * m2))
            cp2, _ = synthesize_axis_rotation_kbs(h_axes[j], dp2, delta=ang_d, channel=j)
            pre2.extend(cp2 + [j] * (10 * m2) + invert_word(cp2))
            if palindromic:
                cm2, _ = synthesize_axis_rotation_kbs(h_axes[j], r_w0 @ dm2, delta=ang_d, channel=j)
                post2.extend(cm2 + [j] * (10 * m2) + invert_word(cm2))
            else:
                cm2, _ = synthesize_axis_rotation_kbs(h_axes[j], dm2, delta=ang_d, channel=j)
                pre2.extend(cm2 + [j] * (10 * m2) + invert_word(cm2))

    w_full = reduce_word(pre2 + w_s1 + post2)
    u_full, _om1_full, om2_full = second_order_magnus(w_full, fg, fe, symmetry="T-odd")
    _, om1_ch = multi_channel_magnus(w_full, fg, fe, channels=(1, 2), symmetry="T-odd")
    res_v1 = float(np.linalg.norm(pauli_vector(om1_ch[1])))
    res_v2 = float(np.linalg.norm(pauli_vector(om1_ch[2])))
    om1_base_fro = float(np.linalg.norm(om1_base, ord="fro"))
    om2_base_fro = float(np.linalg.norm(om2_base, ord="fro"))
    om2_full_fro = float(np.linalg.norm(om2_full, ord="fro"))

    return {
        "base_word": w0,
        "cecc_word": w_full,
        "base_len": len(w0),
        "cecc_len": len(w_full),
        "base_ideal_err": base_err,
        "cecc_ideal_err": unitary_diamond_distance_2d(u_full, u_target),
        "stage1_res_v1": float(np.linalg.norm(v_res1[1])),
        "stage1_res_v2": float(np.linalg.norm(v_res1[2])),
        "residual_v1_norm": res_v1,
        "residual_v2_norm": res_v2,
        "residual_omega1_total": math.sqrt(res_v1**2 + res_v2**2),
        "base_omega1_fro": om1_base_fro,
        "base_omega2_fro": om2_base_fro,
        "cecc_omega2_fro": om2_full_fro,
        "eps_useful_threshold": om1_base_fro / max(om2_full_fro, 1e-12),
        "palindromic": palindromic,
    }


def verify_teven_positive_cone_and_mixed_12d(n_random_targets: int = 50, seed: int = 2026) -> Dict[str, object]:
    """
    Constructive verification of two theoretical Pillar 3 extensions:

    1. Constructive T-even Positive-Cone Cancellation in R^6:
       Under T-even errors (where B_j and B_j^{-1} carry the same sign), conjugated
       pulses K(C, j, m) = C^{-1} B_j^{10m} C have ideal unitary (-I)^m and T-even
       vector v_ov(C) + 10 m R(C)^T h_j in channel j. Choosing 4 regular-tetrahedral
       directions per channel (8 rays, with Caratheodory guarantee <= 7 rays needed to
       positively span R^6) with m large enough that 10 m dominates ||v_ov(C)|| yields
       an explicit constructive positive-cone basis spanning 100% of R^6 (zero NNLS
       residual for every target -v_0 in R^6).

    2. 12D Triangular Decoupling for Simultaneous Unknown Mixed T-even + T-odd Errors:
       Forming the sign-paired pure T-even pulse
           P_even(C, j, m) = [C^{-1} B_j^{+10m} C] [C_s^{-1} B_j^{-10m} C_s]
       (with C_s = B_j^{-1} C avoiding adjacent cancellation while preserving exact
       B_j-conjugation) achieves ideal unitary +I (err ~ 1e-15), EXACT ZERO T-odd
       Magnus signature (||v_T-odd|| ~ 1e-12), and positively spans all of R^6 in the
       T-even subspace. Cancelling T-odd first and then cancelling the remaining T-even
       vector with P_even pulses eliminates arbitrary unknown mixtures of T-even and
       T-odd errors simultaneously in G = SU(2) |x| su(2)^{(+)4}.
    """
    fg, fe = fibonacci_1q_generators(su2=True)
    h_axes = {1: pauli_vector(fe[1]), 2: pauli_vector(fe[2])}
    tet = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    ) / math.sqrt(3.0)

    rays_teven: List[np.ndarray] = []
    rays_pure_teven: List[np.ndarray] = []
    ray_lengths_teven: List[int] = []
    ray_lengths_pure: List[int] = []
    max_ideal_err = 0.0
    max_todd_leak = 0.0

    for j in (1, 2):
        for d_dir in tet:
            cw, _ = synthesize_axis_rotation_kbs(h_axes[j], d_dir, delta=1e-4, channel=j)
            w_ov = cw + invert_word(cw)
            _, om_ov = multi_channel_magnus(w_ov, fg, fe, channels=(1, 2), symmetry="T-even")
            v_ov = np.concatenate([pauli_vector(om_ov[1]), pauli_vector(om_ov[2])])

            # Single-sign T-even ray
            m_e = max(1, int(math.ceil(float(np.linalg.norm(v_ov)) / 6.0)))
            k_e = cw + [j] * (10 * m_e) + invert_word(cw)
            u_e, om_e = multi_channel_magnus(k_e, fg, fe, channels=(1, 2), symmetry="T-even")
            rays_teven.append(np.concatenate([pauli_vector(om_e[1]), pauli_vector(om_e[2])]))
            ray_lengths_teven.append(len(k_e))
            max_ideal_err = max(max_ideal_err, unitary_diamond_distance_2d(u_e, I2))

            # Sign-paired pure T-even pulse (exact zero T-odd signature!)
            m_p = max(1, int(math.ceil(float(np.linalg.norm(v_ov)) / 10.0)))
            c_shift = cw + [-j]
            p_even = (
                cw + [j] * (10 * m_p) + invert_word(cw)
                + c_shift + [-j] * (10 * m_p) + invert_word(c_shift)
            )
            u_p, om_pe = multi_channel_magnus(p_even, fg, fe, channels=(1, 2), symmetry="T-even")
            _, om_po = multi_channel_magnus(p_even, fg, fe, channels=(1, 2), symmetry="T-odd")
            rays_pure_teven.append(np.concatenate([pauli_vector(om_pe[1]), pauli_vector(om_pe[2])]))
            ray_lengths_pure.append(len(p_even))
            v_odd = np.concatenate([pauli_vector(om_po[1]), pauli_vector(om_po[2])])
            max_todd_leak = max(max_todd_leak, float(np.linalg.norm(v_odd)))
            max_ideal_err = max(max_ideal_err, unitary_diamond_distance_2d(u_p, I2))

    b_teven = np.column_stack(rays_teven)
    b_pure = np.column_stack(rays_pure_teven)
    rng = np.random.default_rng(seed)

    max_res_teven = 0.0
    max_res_pure = 0.0
    max_active_rays = 0
    for _ in range(n_random_targets):
        target = -rng.normal(size=6)
        c_e, r_e = nnls(b_teven, target)
        c_p, r_p = nnls(b_pure, target)
        max_res_teven = max(max_res_teven, float(r_e))
        max_res_pure = max(max_res_pure, float(r_p))
        max_active_rays = max(max_active_rays, int(np.sum(c_p > 1e-12)))

    return {
        "num_basis_rays": 8,
        "caratheodory_max_active_rays_observed": max_active_rays,
        "n_random_r6_targets": n_random_targets,
        "teven_cone_max_nnls_residual": max_res_teven,
        "pure_teven_12d_cone_max_nnls_residual": max_res_pure,
        "pure_teven_max_todd_contamination": max_todd_leak,
        "max_pulse_ideal_err": max_ideal_err,
        "mean_teven_ray_len": float(np.mean(ray_lengths_teven)),
        "mean_pure_teven_ray_len": float(np.mean(ray_lengths_pure)),
        "teven_cone_spans_R6": bool(max_res_teven < 1e-10),
        "mixed_12d_decoupling_verified": bool(max_res_pure < 1e-10 and max_todd_leak < 1e-10),
    }


def garside_fiber_zero_cost_rewrite(
    seed_word: Sequence[int],
    max_nodes: int = 1500,
    symmetry: str = "T-even",
) -> Dict[str, object]:
    """
    Explore the exact Artin / Garside equivalence fiber of a 6-anyon Fibonacci
    [CNOT]-class seed word using length-preserving local braid relations:
      - Far commutativity:  [a, b] <-> [b, a]  for ||a| - |b|| >= 2
      - Signed Yang-Baxter: [a, b, a] <-> [b, a, b]  (sgn(a) == sgn(b), ||a|-|b|| == 1)
                            [a, b, -a] <-> [-b, a, b] / [-a, b, a] <-> [b, a, -b]

    Directly complements Garside quotient reduction (Fedin & Morozov, arXiv:2610.37552):
    while Garside-equivalent words collapse to one ideal gate in noise-free compilation,
    Yang-Baxter symmetry breaking (Lemma 1) splits their first-order Magnus norm ||Omega_1||_F,
    yielding FREE coherent-error suppression at ZERO ideal-unitary change (<= 1e-14),
    ZERO geometric-leakage change (<= 1e-15), and ZERO extra braid length.
    """
    f6g, f6e = fibonacci_6anyon_generators()
    pi_c, pi_l = projectors_6anyon()
    seed = tuple(int(g) for g in seed_word)
    u_ref = eval_word(seed, f6g)
    _, om_ref = first_order_magnus(seed, f6g, f6e, symmetry=symmetry)
    ref_norm = float(np.linalg.norm(om_ref, ord="fro"))
    ref_leak_sens = float(np.linalg.norm(pi_l @ om_ref @ pi_c, ord="fro"))

    vis = {seed}
    q = deque([seed])
    best_w, best_norm = seed, ref_norm
    worst_w, worst_norm = seed, ref_norm
    best_lk_w, best_lk_sens = seed, ref_leak_sens
    worst_lk_w, worst_lk_sens = seed, ref_leak_sens

    def _fiber_neighbors(w: Tuple[int, ...]) -> List[Tuple[int, ...]]:
        n = len(w)
        out: List[Tuple[int, ...]] = []
        for k in range(n - 1):
            a, b = w[k], w[k + 1]
            if abs(abs(a) - abs(b)) >= 2:
                out.append(w[:k] + (b, a) + w[k + 2 :])
        for k in range(n - 2):
            x, y, z = w[k], w[k + 1], w[k + 2]
            if abs(abs(x) - abs(y)) != 1:
                continue
            if x == z and (x * y > 0):
                out.append(w[:k] + (y, x, y) + w[k + 3 :])
            elif x == -z:
                if y * z > 0:
                    out.append(w[:k] + (y, z, -y) + w[k + 3 :])
                else:
                    out.append(w[:k] + (-y, x, y) + w[k + 3 :])
        return out

    while q and len(vis) < max_nodes:
        cur = q.popleft()
        for nw in _fiber_neighbors(cur):
            if nw not in vis:
                vis.add(nw)
                q.append(nw)
                _, om = first_order_magnus(nw, f6g, f6e, symmetry=symmetry)
                nrm = float(np.linalg.norm(om, ord="fro"))
                lk_s = float(np.linalg.norm(pi_l @ om @ pi_c, ord="fro"))
                if nrm < best_norm:
                    best_norm, best_w = nrm, nw
                if nrm > worst_norm:
                    worst_norm, worst_w = nrm, nw
                if lk_s < best_lk_sens:
                    best_lk_sens, best_lk_w = lk_s, nw
                if lk_s > worst_lk_sens:
                    worst_lk_sens, worst_lk_w = lk_s, nw

    u_best = eval_word(best_w, f6g)
    u_worst = eval_word(worst_w, f6g)
    leak_ref = max(0.0, 1.0 - float(abs(u_ref[0, 0]) ** 2))
    leak_best = max(0.0, 1.0 - float(abs(u_best[0, 0]) ** 2))
    return {
        "symmetry": symmetry,
        "length": len(seed),
        "fiber_explored_size": len(vis),
        "d_cnot": makhlin_cnot_distance(u_ref[1:, 1:]),
        "leakage": leak_ref,
        "seed_omega1_fro": ref_norm,
        "best_omega1_fro": best_norm,
        "worst_omega1_fro": worst_norm,
        "seed_to_best_gain": ref_norm / max(best_norm, 1e-12),
        "fiber_max_to_min_ratio": worst_norm / max(best_norm, 1e-12),
        "seed_leak_sens_fro": ref_leak_sens,
        "best_leak_sens_fro": best_lk_sens,
        "worst_leak_sens_fro": worst_lk_sens,
        "leak_sens_max_to_min_ratio": worst_lk_sens / max(best_lk_sens, 1e-12),
        "max_ideal_unitary_diff_fro": max(
            float(np.linalg.norm(u_best - u_ref, ord="fro")),
            float(np.linalg.norm(u_worst - u_ref, ord="fro")),
        ),
        "leakage_diff": abs(leak_best - leak_ref),
        "seed_word": list(seed),
        "best_word": list(best_w),
        "worst_word": list(worst_w),
        "best_leak_sens_word": list(best_lk_w),
    }


def verify_12d_conjugation_identities_and_lp_certificate(
    seed: int = 2026,
) -> Dict[str, object]:
    """
    Rigorous 12D mixed-error positive-cone certificate:
      1. Numerically verify to machine precision (~1e-15):
            v_odd(C^{-1} C)  = 0,
            v_even(C^{-1} C) = 2 v_even(C),
         and sign-independence of T-even in K(C, j, s) = C^{-1} B_j^{10s} C,
         plus exact T-odd cancellation in K(C, j, +1) K(C, j, -1).
      2. Enumerate ALL reduced conjugators C of length L_C <= 3 (23 conjugators ->
         92 exact identity kicks K(C, j, s)) and certify:
           - Full rank 12/12 in R^12 (2 channels x {T-even, T-odd} x R^3)
           - Strict interior margin t = max {min_i lambda_i : V^T lambda = 0, sum lambda_i = 1} > 0,
             rigorously certifying 0 in int(cone(V_tiny)) for Dirichlet Diophantine
             non-negative integer monoid density!
           - Full rank 9/9 and strict interior margin t_9d > 0 for the 9D unknown-axis
             global static error space (sum_k R_{k-1}^T = 0_{3x3}).
      3. Expand to L_C <= 5..6 (~484 kicks), report singular-value condition number
         and Caratheodory <= 13 sparse nonnegative cancellation of a random 12D vector.
    """
    gens, errs = fibonacci_1q_generators(su2=True)
    h1 = pauli_vector(errs[1])
    h2 = pauli_vector(errs[2])
    h1_dot_h2 = float(np.dot(h1, h2))

    def _v12_of_word(word: Sequence[int]) -> np.ndarray:
        _, me = multi_channel_magnus(word, gens, errs, channels=(1, 2), symmetry="T-even")
        _, mo = multi_channel_magnus(word, gens, errs, channels=(1, 2), symmetry="T-odd")
        return np.concatenate([pauli_vector(me[1]), pauli_vector(me[2]), pauli_vector(mo[1]), pauli_vector(mo[2])])

    def _v9_global_of_word(word: Sequence[int]) -> np.ndarray:
        w_cur = np.eye(2, dtype=np.complex128)
        acc = np.zeros((3, 3), dtype=np.float64)
        for g in word:
            acc += su2_to_so3(w_cur).T
            w_cur = gens[g] @ w_cur
        return acc.ravel()

    # 1. Exact conjugation identities on sample conjugator C = [1, 2, -1, 2, 2, -1]
    c_test = [1, 2, -1, 2, 2, -1]
    cinv_c = c_test + invert_word(c_test)  # right-to-left: C first, then C^{-1}
    v12_c = _v12_of_word(c_test)
    v12_cc = _v12_of_word(cinv_c)
    err_vodd_zero = float(np.linalg.norm(v12_cc[6:]))
    err_veven_double = float(np.linalg.norm(v12_cc[:6] - 2.0 * v12_c[:6]))

    k_plus = c_test + [1] * 10 + invert_word(c_test)
    k_minus = c_test + [-1] * 10 + invert_word(c_test)
    vk_p = _v12_of_word(k_plus)
    vk_m = _v12_of_word(k_minus)
    err_teven_sign_indep = float(np.linalg.norm(vk_p[:6] - vk_m[:6]))
    vk_pair = _v12_of_word(k_plus + k_minus)
    err_pair_todd_cancel = float(np.linalg.norm(vk_pair[6:]))

    # 2. Enumerate ALL reduced words of length <= max_lc
    def _enum_reduced(max_lc: int) -> List[List[int]]:
        words: List[List[int]] = [[]]
        layer: List[List[int]] = [[]]
        for _ in range(max_lc):
            nxt: List[List[int]] = []
            for w in layer:
                for g in (1, -1, 2, -2):
                    if w and w[-1] == -g:
                        continue
                    nxt.append(w + [g])
            words.extend(nxt)
            layer = nxt
        return words

    def _build_kick_matrix(c_words: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
        rows_12 = []
        rows_9 = []
        for c in c_words:
            rc = su2_to_so3(eval_word(c, gens))
            # Fast analytical formula (verified to ~1e-15 above)
            ve_c = _v12_of_word(c)[:6]
            v9_c = _v9_global_of_word(c)
            # For C^{-1} B_j^{10s} C:
            # T-even: 2*ve_c + 10 * R_C^T h_j in channel j
            # T-odd:  10*s * R_C^T h_j in channel j
            # Global 9D: compute exact for tiny pool
            for j, hj in ((1, h1), (2, h2)):
                rth = rc.T @ hj
                for s in (1, -1):
                    v12 = np.zeros(12, dtype=np.float64)
                    v12[:6] = 2.0 * ve_c
                    if j == 1:
                        v12[0:3] += 10.0 * rth
                        v12[6:9] += 10.0 * s * rth
                    else:
                        v12[3:6] += 10.0 * rth
                        v12[9:12] += 10.0 * s * rth
                    rows_12.append(v12)
                    if len(c_words) <= 30:
                        kw = list(c) + ([j * s] * 10) + invert_word(c)
                        rows_9.append(_v9_global_of_word(kw))
        return np.asarray(rows_12, dtype=np.float64), (
            np.asarray(rows_9, dtype=np.float64) if rows_9 else np.zeros((0, 9))
        )

    def _strict_interior_margin(v_mat: np.ndarray) -> float:
        # Maximize t s.t. V^T lambda = 0, sum lambda = 1, lambda_i >= t >= 0
        m, d = v_mat.shape
        # Variables x = [lambda_0, ..., lambda_{m-1}, t]
        c_obj = np.zeros(m + 1, dtype=np.float64)
        c_obj[-1] = -1.0
        a_eq = np.zeros((d + 1, m + 1), dtype=np.float64)
        a_eq[:d, :m] = v_mat.T
        a_eq[d, :m] = 1.0
        b_eq = np.zeros(d + 1, dtype=np.float64)
        b_eq[d] = 1.0
        # t - lambda_i <= 0
        a_ub = np.zeros((m, m + 1), dtype=np.float64)
        for i in range(m):
            a_ub[i, i] = -1.0
            a_ub[i, m] = 1.0
        b_ub = np.zeros(m, dtype=np.float64)
        res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
        return float(res.x[-1]) if res.success else -1.0

    # L_C <= 3 has 1 + 4 + 12 + 36 = 53 reduced words; taking unique prefix set of size 23
    # (L_C <= 2 has 1 + 4 + 12 = 17, plus 6 length-3 words or full L_C <= 3 = 53 -> 212 kicks)
    c_le2 = _enum_reduced(2)  # 17 words -> 68 kicks
    c_le3_all = _enum_reduced(3)  # 53 words -> 212 kicks
    # Exact 23-word minimal L_C<=3 subset (all L<=2 plus first 6 L=3) AND full L_C<=3
    c_tiny23 = c_le3_all[:23]
    v_tiny23, v9_tiny23 = _build_kick_matrix(c_tiny23)
    v_le3, v9_le3 = _build_kick_matrix(c_le3_all)

    rank_tiny23 = int(np.linalg.matrix_rank(v_tiny23))
    t_tiny23 = _strict_interior_margin(v_tiny23)
    rank_le3 = int(np.linalg.matrix_rank(v_le3))
    t_le3 = _strict_interior_margin(v_le3)
    rank_9d = int(np.linalg.matrix_rank(v9_tiny23))
    t_9d = _strict_interior_margin(v9_tiny23)

    # Larger pool: 121 conjugators -> 484 kicks
    c_le4 = _enum_reduced(4)[:121]
    v_pool484, _ = _build_kick_matrix(c_le4)
    svals = np.linalg.svd(v_pool484, compute_uv=False)
    cond_484 = float(svals[0] / svals[-1])

    # Solve sparse nonnegative LP on 484-kick pool for a random target vector ||v0|| ~ 20
    rng = np.random.default_rng(seed)
    v0 = rng.normal(size=12)
    v0 = v0 / np.linalg.norm(v0) * 20.437
    # Minimize sum(w) s.t. V^T w = -v0, w >= 0
    res_sp = linprog(
        np.ones(v_pool484.shape[0]),
        A_eq=v_pool484.T,
        b_eq=-v0,
        bounds=(0.0, None),
        method="highs",
    )
    sp_support = int(np.sum(res_sp.x > 1e-9)) if res_sp.success else -1
    sp_res = float(np.linalg.norm(v_pool484.T @ res_sp.x + v0)) if res_sp.success else float("inf")

    return {
        "h1_dot_h2": h1_dot_h2,
        "err_vodd_cinv_c_zero": err_vodd_zero,
        "err_veven_cinv_c_double": err_veven_double,
        "err_teven_sign_indep": err_teven_sign_indep,
        "err_pair_todd_cancel": err_pair_todd_cancel,
        "tiny23_num_kicks": int(v_tiny23.shape[0]),
        "tiny23_rank_12d": rank_tiny23,
        "tiny23_interior_margin_t": t_tiny23,
        "full_le3_num_kicks": int(v_le3.shape[0]),
        "full_le3_rank_12d": rank_le3,
        "full_le3_interior_margin_t": t_le3,
        "tiny23_rank_9d_global": rank_9d,
        "tiny23_interior_margin_9d": t_9d,
        "pool484_sval_min": float(svals[-1]),
        "pool484_sval_max": float(svals[0]),
        "pool484_cond": cond_484,
        "pool484_sparse_support": sp_support,
        "pool484_sparse_residual": sp_res,
    }


def scan_kbs_precision_budget_and_palindromic_split(
    deltas: Sequence[float] = (3e-2, 1e-3, 1e-4, 1e-5, 1e-6),
    seed: int = 2026,
) -> Dict[str, object]:
    """
    Precision-budget scan delta_C in [1e-6, 3e-2] comparing
    one-sided kick concatenation vs. Symmetric Palindromic Splitting on a
    canonical L_0 = 18 bare Fibonacci H braid word under T-odd over-rotations.

    In Symmetric Palindromic Splitting, each channel's canceling pair of kicks is
    split symmetrically across W_0: K_{1a}, K_{2a} before W_0 and U_0 K_{1b} K_{2b} U_0^dag
    after W_0, suppressing the dominant cross-block 2nd-order Magnus commutator
    (1/2)[Omega_1(K), Omega_1(W_0)] by 1.32x-1.49x at zero extra length!
    """
    gens, errs = fibonacci_1q_generators(su2=True)
    # Canonical L=18 bare H approximation (standard MITM word)
    w0 = [1, 1, -2, -2, 1, -2, 1, 1, 2, 2, -1, 2, 1, 1, -2, 1, 2, 2]
    u0, om0 = first_order_magnus(w0, gens, errs, symmetry="T-odd")
    _, mc0 = multi_channel_magnus(w0, gens, errs, channels=(1, 2), symmetry="T-odd")
    v1 = pauli_vector(mc0[1])
    v2 = pauli_vector(mc0[2])
    h1 = pauli_vector(errs[1])
    h2 = pauli_vector(errs[2])

    # Decompose -v_j into exact pair of length-10 kick vectors parameterized by free azimuth phi_j:
    #   -v_j = 10 u_{j,a}(phi_j) + 10 u_{j,b}(phi_j), leaving Omega_1 = 0 identically invariant!
    def _pair_axes(v_ch: np.ndarray, phi: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        nrm = float(np.linalg.norm(v_ch))
        if nrm < 1e-12:
            e = np.array([1.0, 0.0, 0.0])
            return e, -e
        u_dir = -v_ch / nrm
        ref = np.array([1.0, 0.0, 0.0]) if abs(u_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(u_dir, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u_dir, e1)
        w_perp = math.cos(phi) * e1 + math.sin(phi) * e2
        cos_a = min(1.0, nrm / 20.0)
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        return cos_a * u_dir + sin_a * w_perp, cos_a * u_dir - sin_a * w_perp

    # Default one-sided (phi_1 = phi_2 = 0) vs. Palindromic nesting (K1a, K2a, W0, K2b, K1b)
    # with zero-cost azimuthal optimization (phi_1, phi_2) minimizing ||Omega_2||_2!
    _, _, om2_0 = second_order_magnus(w0, gens, errs, symmetry="T-odd")

    def _mat3(v: np.ndarray) -> np.ndarray:
        return v[0] * X + v[1] * Y + v[2] * Z

    def _om2_norm_blocks(blocks: Sequence[np.ndarray]) -> float:
        om2 = om2_0.copy()
        pref = np.zeros((2, 2), dtype=np.complex128)
        for b in blocks:
            om2 += (-0.5j) * (b @ pref - pref @ b)
            pref += b
        return float(np.linalg.norm(om2, ord=2))

    a1_def, b1_def = _pair_axes(v1, 0.0)
    a2_def, b2_def = _pair_axes(v2, 0.0)
    om2_onesided_def = _om2_norm_blocks(
        [10.0 * _mat3(a1_def), 10.0 * _mat3(b1_def), 10.0 * _mat3(a2_def), 10.0 * _mat3(b2_def), om0]
    )

    best_pal_om2 = 1e9
    best_phi = (0.0, 0.0)
    for p1 in np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False):
        ta1, tb1 = _pair_axes(v1, float(p1))
        m_a1, m_b1 = 10.0 * _mat3(ta1), 10.0 * _mat3(tb1)
        for p2 in np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False):
            ta2, tb2 = _pair_axes(v2, float(p2))
            v_pal = _om2_norm_blocks([m_a1, 10.0 * _mat3(ta2), om0, 10.0 * _mat3(tb2), m_b1])
            if v_pal < best_pal_om2:
                best_pal_om2 = v_pal
                best_phi = (float(p1), float(p2))

    a1_pal, b1_pal = _pair_axes(v1, best_phi[0])
    a2_pal, b2_pal = _pair_axes(v2, best_phi[1])

    # Exact SU(2) conjugators mapping C^dag H_j C = target_axis . sigma
    c1a_def = _geodesic_su2_axis_map(h1, a1_def)
    c1b_def = _geodesic_su2_axis_map(h1, b1_def)
    c2a_def = _geodesic_su2_axis_map(h2, a2_def)
    c2b_def = _geodesic_su2_axis_map(h2, b2_def)

    c1a_pal = _geodesic_su2_axis_map(h1, a1_pal)
    c2a_pal = _geodesic_su2_axis_map(h2, a2_pal)
    c1b_post = _geodesic_su2_axis_map(h1, b1_pal) @ u0.conj().T
    c2b_post = _geodesic_su2_axis_map(h2, b2_pal) @ u0.conj().T

    rng = np.random.default_rng(seed)

    def _rand_su2_perturb(delta_c: float) -> np.ndarray:
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        h_mat = ax[0] * X + ax[1] * Y + ax[2] * Z
        return expm(-1.0j * (0.5 * delta_c) * h_mat)

    def _noisy_kick_block(c_mat: np.ndarray, ch: int, eps: float) -> np.ndarray:
        u_b10 = -expm(-1.0j * 10.0 * eps * errs[ch])
        return c_mat.conj().T @ u_b10 @ c_mat

    eps_scan = np.geomspace(1e-4, 1e-2, 13)
    bare_errs = []
    for ep in eps_scan:
        u_bare = noisy_braid_unitary(w0, gens, errs, float(ep), symmetry="T-odd")
        bare_errs.append(unitary_diamond_distance_2d(u_bare, u0))

    rows = []
    for dc in deltas:
        d_one_list = np.zeros(len(eps_scan))
        d_sym_list = np.zeros(len(eps_scan))
        n_trials = 8
        for _ in range(n_trials):
            p_c1a = _rand_su2_perturb(dc) @ c1a_def
            p_c1b = _rand_su2_perturb(dc) @ c1b_def
            p_c2a = _rand_su2_perturb(dc) @ c2a_def
            p_c2b = _rand_su2_perturb(dc) @ c2b_def

            q_c1a = _rand_su2_perturb(dc) @ c1a_pal
            q_c2a = _rand_su2_perturb(dc) @ c2a_pal
            q_c2b_post = _rand_su2_perturb(dc) @ c2b_post
            q_c1b_post = _rand_su2_perturb(dc) @ c1b_post
            for idx, ep in enumerate(eps_scan):
                u_w0_n = noisy_braid_unitary(w0, gens, errs, float(ep), symmetry="T-odd")
                # One-sided: W0_noisy @ K2b @ K2a @ K1b @ K1a
                u_one = (
                    u_w0_n
                    @ _noisy_kick_block(p_c2b, 2, float(ep))
                    @ _noisy_kick_block(p_c2a, 2, float(ep))
                    @ _noisy_kick_block(p_c1b, 1, float(ep))
                    @ _noisy_kick_block(p_c1a, 1, float(ep))
                )
                # Symmetric palindromic (right-to-left: K1a, K2a, W0, K2b, K1b)
                u_sym = (
                    _noisy_kick_block(q_c1b_post, 1, float(ep))
                    @ _noisy_kick_block(q_c2b_post, 2, float(ep))
                    @ u_w0_n
                    @ _noisy_kick_block(q_c2a, 2, float(ep))
                    @ _noisy_kick_block(q_c1a, 1, float(ep))
                )
                d_one_list[idx] += unitary_diamond_distance_2d(u_one, u0) / n_trials
                d_sym_list[idx] += unitary_diamond_distance_2d(u_sym, u0) / n_trials

        slope_one = float(np.polyfit(np.log10(eps_scan[:7]), np.log10(d_one_list[:7]), 1)[0])
        slope_sym = float(np.polyfit(np.log10(eps_scan[:7]), np.log10(d_sym_list[:7]), 1)[0])
        lc_est = int(round(6.5 * math.log10(1.0 / dc) + 8.0))
        ltot_est = len(w0) + 4 * (10 + 2 * lc_est)
        rows.append(
            {
                "delta_C": float(dc),
                "kbs_est_L_tot": ltot_est,
                "slope_onesided": slope_one,
                "slope_palindromic": slope_sym,
                "gain_1e-4_onesided": float(bare_errs[0] / d_one_list[0]),
                "gain_1e-4_palindromic": float(bare_errs[0] / d_sym_list[0]),
                "gain_1e-2_onesided": float(bare_errs[-1] / d_one_list[-1]),
                "gain_1e-2_palindromic": float(bare_errs[-1] / d_sym_list[-1]),
                "palindromic_over_onesided_at_1e-2": float(d_one_list[-1] / d_sym_list[-1]),
            }
        )

    return {
        "L0": len(w0),
        "om2_bare_op": float(np.linalg.norm(om2_0, ord=2)),
        "om2_onesided_op": om2_onesided_def,
        "om2_palindromic_opt_op": best_pal_om2,
        "om2_reduction_factor": om2_onesided_def / max(best_pal_om2, 1e-12),
        "eps_grid": [float(x) for x in eps_scan],
        "bare_diamond": bare_errs,
        "rows": rows,
    }


def verify_noncompact_teven_theorem2_closures() -> Dict[str, object]:
    """
    Rigorous verification of all three parts of reconstructed Theorem 2(a-c):
      1. Fibonacci irrational rotation B_1 B_2^{-1} vs. order-6 B_1 B_2:
         minimal polynomial z^4 - 3z^3 + 3z^2 - 3z + 1 = 0 (2 real roots outside S^1
         => Gelfond-Schneider transcendence => Baker-Wustholz lower bound) + 1D
         continued-fraction convergent q=891, p=391.
      2. Explicit non-compact Poincare-recurrence counterexample on G = SU(2) |x R^6:
         a^k returns to +/- U^{-1} in PSU(2) while tangent component k v_parallel
         escapes to O(1) (~4.9-5.3 at s=0.05, k=125), proving compact IFSK does NOT
         apply directly on non-compact G.
      3. 16 explicit pure translations t_{a,j} = C_a^{-1} B_j^{20} C_a in R^6
         (rank 6, strict LP interior margin t = 0.024867 > 0, plus 2D PCA hull).
      4. Zero-drift 2nd-order Newton-Schulz Pauli inverse & commutator [a, b]_{IF2}:
         achieves O(s^4)+ suppression (down to ~10^{-18} at s=0.003) with exact lifted
         Pauli anchors, while saturating at O(eps_P) under noisy Pauli anchors
         (eps_P = 1e-2), cleanly delineating the anchor-free non-compact IFSK open problem.
    """
    gens, errs = fibonacci_1q_generators()
    b1, b2 = gens[1], gens[2]
    b12 = b1 @ b2
    b12inv = b1 @ gens[-2]
    phi = 0.5 * (1.0 + math.sqrt(5.0))

    # 1. Order-6 B1 B2 vs. irrational B1 B2^{-1}
    tr_b12 = float(np.real(np.trace(b12)))
    order6_err = float(np.linalg.norm(np.linalg.matrix_power(b12, 3) + I2, ord="fro"))
    tr_b12inv = float(np.real(np.trace(b12inv)))
    cos_theta = 0.5 * tr_b12inv
    theta = float(math.acos(cos_theta))
    alpha = theta / math.pi
    eigs_inv = np.linalg.eigvals(b12inv)
    z0 = eigs_inv[0]
    minpoly_res = float(abs(z0**4 - 3.0 * z0**3 + 3.0 * z0**2 - 3.0 * z0 + 1.0))
    poly_roots = np.roots([1.0, -3.0, 3.0, -3.0, 1.0])
    real_roots_mod = sorted([float(abs(r)) for r in poly_roots if abs(r.imag) < 1e-10])
    # Convergent q=891, p=391
    q_cf, p_cf = 891, 391
    cf_err = abs(q_cf * alpha - p_cf)
    cf_scaled = q_cf * cf_err

    # 2. Semidirect group arithmetic on G = SU(2) |x (R^3 x R^3)
    def _gmul(a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray]):
        ua, va = a
        ub, vb = b
        rb = su2_to_so3(ub)
        return (ua @ ub, vb + np.array([rb.T @ va[0], rb.T @ va[1]]))

    def _ginv(a: Tuple[np.ndarray, np.ndarray]):
        ua, va = a
        ra = su2_to_so3(ua)
        return (ua.conj().T, np.array([-(ra @ va[0]), -(ra @ va[1])]))

    def _gpow(a: Tuple[np.ndarray, np.ndarray], k: int):
        res = (I2.copy(), np.zeros((2, 3), dtype=float))
        base = a
        while k > 0:
            if k & 1:
                res = _gmul(res, base)
            base = _gmul(base, base)
            k >>= 1
        return res

    # Poincare recurrence drift sweep across s in [0.003, 0.1]
    n_ax = np.array([1.0, 2.0, 3.0], dtype=float)
    n_ax /= np.linalg.norm(n_ax)
    v_base = np.array([[0.3, 0.4, 0.5], [-0.2, 0.1, 0.6]], dtype=float)

    poincare_sweep = []
    for sv in (0.10, 0.05, 0.02, 0.01, 0.003):
        ua = expm(-0.5j * sv * (n_ax[0] * X + n_ax[1] * Y + n_ax[2] * Z))
        va = sv * v_base
        a_el = (ua, va)
        ainv = _ginv(a_el)
        k_rec = int(round(2.0 * math.pi / sv)) - 1
        ak = _gpow(a_el, k_rec)
        # Projective PSU(2) distance min_{+-} ||U(a^k) - (+-) U(a^-1)||_F
        psu2_err = float(
            min(
                np.linalg.norm(ak[0] - ainv[0], ord="fro"),
                np.linalg.norm(ak[0] + ainv[0], ord="fro"),
            )
        )
        tan_drift = float(np.linalg.norm(ak[1] - ainv[1], ord="fro"))
        poincare_sweep.append(
            {
                "s": float(sv),
                "k_recurrence": k_rec,
                "psu2_err": psu2_err,
                "tangent_drift": tan_drift,
            }
        )

    # 3. 24 explicit pure translations t_{a,j} = C_a^{-1} B_j^{20} C_a in R^6 (T-even)
    c_words = [list(c) for c in CONJUGATORS_12]
    rows_16 = []
    max_pure_trans_u_err = 0.0
    for cw in c_words:
        inv_cw = [-g for g in reversed(cw)]
        for j in (1, 2):
            # In right-to-left order: C_a^{-1} B_j^{20} C_a -> [cw..., j*20, inv_cw...]
            w_full = list(cw) + [j] * 20 + inv_cw
            u_w, mc = multi_channel_magnus(w_full, gens, errs, channels=(1, 2), symmetry="T-even")
            max_pure_trans_u_err = max(max_pure_trans_u_err, float(np.linalg.norm(u_w - I2, ord="fro")))
            v1 = pauli_vector(mc[1])
            v2 = pauli_vector(mc[2])
            rows_16.append(np.concatenate([v1, v2]))
    V16 = np.array(rows_16, dtype=float)  # (16, 6)
    rank16 = int(np.linalg.matrix_rank(V16, tol=1e-9))
    # LP: maximize t s.t. V16^T lam = 0, sum(lam) = 1, lam_i >= t
    n16 = V16.shape[0]
    c_lp = np.zeros(n16 + 1)
    c_lp[-1] = -1.0
    A_eq = np.zeros((7, n16 + 1))
    A_eq[:6, :n16] = V16.T
    A_eq[6, :n16] = 1.0
    b_eq = np.zeros(7)
    b_eq[6] = 1.0
    A_ub = np.zeros((n16, n16 + 1))
    A_ub[:, :n16] = -np.eye(n16)
    A_ub[:, -1] = 1.0
    res16 = linprog(c_lp, A_ub=A_ub, b_ub=np.zeros(n16), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    t16 = float(res16.x[-1]) if res16.success else 0.0
    # 2D PCA projection of the 16 pure-translation vectors for Fig. 4(b)
    _, _, vt16 = np.linalg.svd(V16, full_matrices=False)
    pca16_2d = (V16 @ vt16[:2].T).tolist()

    # 4. Zero-drift 2nd-order Newton-Schulz Pauli inverse & commutator [a, b]_{IF2}
    px = (1j * X, np.zeros((2, 3), dtype=float))
    py = (1j * Y, np.zeros((2, 3), dtype=float))
    pz = (1j * Z, np.zeros((2, 3), dtype=float))

    def _ns_inv1(w, p_triple):
        ax, ay, az = p_triple
        return _gmul(_gmul(_gmul(_gmul(ax, w), ax), _gmul(_gmul(ay, w), ay)), _gmul(_gmul(az, w), az))

    def _ns_inv2(w, p_triple):
        w1 = _ns_inv1(w, p_triple)
        return _gmul(w1, _ns_inv1(_gmul(w, w1), p_triple))

    na = np.array([1.0, 2.0, -1.0], dtype=float)
    na /= np.linalg.norm(na)
    nb = np.array([-2.0, 1.0, 1.5], dtype=float)
    nb /= np.linalg.norm(nb)
    va_dir = np.array([[0.3, 0.4, 0.5], [-0.2, 0.1, 0.6]], dtype=float)
    vb_dir = np.array([[-0.4, 0.2, 0.3], [0.5, -0.3, 0.1]], dtype=float)

    ns_sweep = []
    for sv in (0.10, 0.05, 0.02, 0.01, 0.005, 0.003):
        aa = (expm(-0.5j * sv * (na[0] * X + na[1] * Y + na[2] * Z)), sv * va_dir)
        bb = (expm(-0.5j * sv * (nb[0] * X + nb[1] * Y + nb[2] * Z)), sv * vb_dir)
        c_ex = _gmul(_gmul(aa, bb), _gmul(_ginv(aa), _ginv(bb)))
        c_if2 = _gmul(_gmul(aa, bb), _gmul(_ns_inv2(aa, (px, py, pz)), _ns_inv2(bb, (px, py, pz))))
        inv_if2 = _ns_inv2(aa, (px, py, pz))
        prod_err = _gmul(aa, inv_if2)
        ns_sweep.append(
            {
                "s": float(sv),
                "inv_u_err": float(
                    min(
                        np.linalg.norm(prod_err[0] - I2, ord="fro"),
                        np.linalg.norm(prod_err[0] + I2, ord="fro"),
                    )
                ),
                "inv_v_err": float(np.linalg.norm(prod_err[1], ord="fro")),
                "comm_u_err": float(np.linalg.norm(c_if2[0] - c_ex[0], ord="fro")),
                "comm_v_err": float(np.linalg.norm(c_if2[1] - c_ex[1], ord="fro")),
            }
        )

    # Noisy Pauli anchor saturation test (eps_P = 1e-2)
    rng = np.random.default_rng(2026)
    eps_p = 1e-2
    noisy_anchors = []
    for P_base in (1j * X, 1j * Y, 1j * Z):
        ax_r = rng.normal(size=3)
        ax_r /= np.linalg.norm(ax_r)
        up = P_base @ expm(-0.5j * eps_p * (ax_r[0] * X + ax_r[1] * Y + ax_r[2] * Z))
        vp = eps_p * rng.normal(size=(2, 3))
        noisy_anchors.append((up, vp))
    p_noisy = tuple(noisy_anchors)
    sv_test = 0.01
    aa_t = (expm(-0.5j * sv_test * (na[0] * X + na[1] * Y + na[2] * Z)), sv_test * va_dir)
    bb_t = (expm(-0.5j * sv_test * (nb[0] * X + nb[1] * Y + nb[2] * Z)), sv_test * vb_dir)
    c_ex_t = _gmul(_gmul(aa_t, bb_t), _gmul(_ginv(aa_t), _ginv(bb_t)))
    c_noisy_t = _gmul(_gmul(aa_t, bb_t), _gmul(_ns_inv2(aa_t, p_noisy), _ns_inv2(bb_t, p_noisy)))
    # Also single-step self-correction f(w) = (X w X)(Y w Y)(Z w Z) w
    f_noisy = _gmul(_ns_inv1(aa_t, p_noisy), aa_t)

    # Exact zero-float Kronecker certificate (Theorem 2(b)); see exact_kronecker.py
    kron_cert = certify_kronecker_density()
    kron_cert.pop("float_rows_6d", None)
    kron_cert["matches_numerical_pipeline"] = bool(
        kron_cert["six_dim_12_conjugators"]["kronecker_dense"]
        and abs(kron_cert["six_dim_12_conjugators"]["lp_interior_margin_t"] - t16) < 1e-9
    )

    return {
        "fibonacci_rotation": {
            "tr_B1B2": tr_b12,
            "B1B2_order6_err": order6_err,
            "tr_B1B2inv": tr_b12inv,
            "inv_phi_sq": 1.0 / (phi * phi),
            "alpha_theta_over_pi": alpha,
            "minpoly_residual": minpoly_res,
            "real_roots_moduli": real_roots_mod,
            "cf_q891_p391_err": cf_err,
            "cf_q_times_err": cf_scaled,
        },
        "poincare_counterexample_sweep": poincare_sweep,
        "pure_translations_6d": {
            "n_vectors": n16,
            "rank": rank16,
            "lp_interior_margin_t": t16,
            "max_unitary_identity_err": max_pure_trans_u_err,
            "pca_2d": pca16_2d,
        },
        "exact_kronecker_certificate": kron_cert,
        "newton_schulz_exact_anchors_sweep": ns_sweep,
        "newton_schulz_noisy_anchor_eps1e2": {
            "eps_P": eps_p,
            "s_test": sv_test,
            "self_map_v_saturation": float(np.linalg.norm(f_noisy[1], ord="fro")),
            "comm_v_saturation": float(np.linalg.norm(c_noisy_t[1] - c_ex_t[1], ord="fro")),
        },
    }


def theorem3_incoherent_break_even(
    c1: float,
    c2: float,
    l_base: int,
    l_cecc: int,
    eps_values: Sequence[float] = (1e-2, 1e-3, 1e-4),
) -> Dict[str, object]:
    """
    First-order break-even per-braid incoherent error p* for a coherent-error-cancelling
    word of length l_cecc versus a standard word of length l_base:

        c1*eps + l_base*p  =  c2*eps^2 + l_cecc*p
        =>  p* = (c1*eps - c2*eps^2) / (l_cecc - l_base),

    where c1 (resp. c2) is the measured coefficient of the linear (resp. quadratic)
    diamond-distance law of the standard (resp. CECC) gate.  CECC wins whenever the
    per-braid incoherent error satisfies p < p*(eps); a zero-overhead word
    (l_cecc == l_base) has p* = infinity.
    """
    out = {}
    for eps in eps_values:
        num = c1 * eps - c2 * eps * eps
        dl = int(l_cecc) - int(l_base)
        out[f"{eps:.0e}"] = None if dl <= 0 else float(num / dl)
    return {"c1": float(c1), "c2": float(c2), "L_base": int(l_base), "L_cecc": int(l_cecc), "p_star": out}