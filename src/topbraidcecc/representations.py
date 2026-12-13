"""
Exact braid group representations for non-Abelian anyons:
- Ising / Majorana 1-qubit encoding (3-strand B_3 on 4 Majoranas, 2D)
- Fibonacci 1-qubit encoding (3-strand B_3 on 3 tau-anyons, 2D)
- Fibonacci 2-qubit encoding (6-strand B_6 on 6 tau-anyons in total charge 1, 5D)

Conventions
-----------
Words are represented as sequences of non-zero integers, e.g. [1, 2, -1],
where positive j denotes generator B_j (or sigma_j) and -j denotes its inverse.
Time evolution runs right-to-left: for word = [g_1, g_2, ..., g_L], step k
applies g_k on the left of W_{k-1}, so W = B_{g_L} ... B_{g_2} B_{g_1}.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np
from scipy.linalg import expm

# Golden ratio and Fibonacci constants
PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
TAU: float = 1.0 / PHI  # (sqrt(5) - 1) / 2

# Pauli matrices
I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = (X, Y, Z)

# Fibonacci F-matrix F^{\tau}_{\tau\tau\tau}
F_FIB = np.array(
    [[TAU, math.sqrt(TAU)], [math.sqrt(TAU), -TAU]],
    dtype=np.complex128,
)

# Fibonacci R-symbols: R^{\mathbf{1}}_{\tau\tau} and R^{\tau}_{\tau\tau}
R_FIB_1: complex = np.exp(-4.0j * np.pi / 5.0)
R_FIB_TAU: complex = np.exp(3.0j * np.pi / 5.0)


def ising_generators() -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Return single-qubit Ising/Majorana braid generators and physical pairwise
    hybridization error Hamiltonians.

    B_1 = exp(-i (pi/4) Z),  H_1 = Z
    B_2 = exp(-i (pi/4) X),  H_2 = X
    """
    b1 = expm(-1.0j * (np.pi / 4.0) * Z)
    b2 = expm(-1.0j * (np.pi / 4.0) * X)
    gens = {1: b1, -1: b1.conj().T, 2: b2, -2: b2.conj().T}
    errs = {1: Z.copy(), 2: X.copy()}
    return gens, errs


def ising_b4_3gen_generators() -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Return the full 3-generator B_4 representation on a 4-Majorana even-parity
    qubit (gamma_1, gamma_2, gamma_3, gamma_4) with total parity (-i g1 g2)(-i g3 g4) = +1:
        B_1 = exp(-i (pi/4) (-i g1 g2)) = exp(-i (pi/4) Z),   H_1 = Z  (pair 1-2)
        B_2 = exp(-i (pi/4) (-i g2 g3)) = exp(-i (pi/4) X),   H_2 = X  (pair 2-3)
        B_3 = exp(-i (pi/4) (-i g3 g4)) = exp(-i (pi/4) Z),   H_3 = Z  (pair 3-4)
    Although B_3 acts identically to B_1 inside the even-parity logical sector,
    physically it exchanges the independent pair (gamma_3, gamma_4) and thus
    carries an independent hybridization error channel eps_3 H_3.
    """
    b1 = expm(-1.0j * (np.pi / 4.0) * Z)
    b2 = expm(-1.0j * (np.pi / 4.0) * X)
    b3 = b1.copy()
    gens = {1: b1, -1: b1.conj().T, 2: b2, -2: b2.conj().T, 3: b3, -3: b3.conj().T}
    errs = {1: Z.copy(), 2: X.copy(), 3: Z.copy()}
    return gens, errs


def verify_fibonacci_tenth_power_signs() -> Dict[str, float]:
    """
    Explicitly verify the exact 10th-power sign distinction between:
      - Physical Fibonacci representation rho_phys (R_1 = e^{-4i pi/5}, R_tau = e^{+3i pi/5}):
            rho_phys(B_1)^{10} = +I_2,  rho_phys(B_2)^{10} = +I_2,
            S_j^{10} = +I_5  for all j in {1..5} in the 5D 6-anyon fusion space.
      - SU(2)-normalized lift rho_SU2(B_j) = e^{+i pi/10} rho_phys(B_j):
            rho_SU2(B_1)^{10} = -I_2,   rho_SU2(B_2)^{10} = -I_2.
    Because the relative sign between V_C and |NC> is an observable in 5D,
    distinguishing rho_phys from rho_SU2 is algebraically essential.
    """
    g_phys, _ = fibonacci_1q_generators(su2=False)
    g_su2, _ = fibonacci_1q_generators(su2=True)
    f6g, _ = fibonacci_6anyon_generators()
    eye5 = np.eye(5, dtype=np.complex128)
    out: Dict[str, float] = {
        "phys_2d_B1_10_minus_plusI_fro": float(
            np.linalg.norm(np.linalg.matrix_power(g_phys[1], 10) - I2, ord="fro")
        ),
        "phys_2d_B2_10_minus_plusI_fro": float(
            np.linalg.norm(np.linalg.matrix_power(g_phys[2], 10) - I2, ord="fro")
        ),
        "su2_2d_B1_10_minus_minusI_fro": float(
            np.linalg.norm(np.linalg.matrix_power(g_su2[1], 10) + I2, ord="fro")
        ),
        "su2_2d_B2_10_minus_minusI_fro": float(
            np.linalg.norm(np.linalg.matrix_power(g_su2[2], 10) + I2, ord="fro")
        ),
    }
    max_5d = 0.0
    for j in range(1, 6):
        err = float(np.linalg.norm(np.linalg.matrix_power(f6g[j], 10) - eye5, ord="fro"))
        out[f"phys_5d_S{j}_10_minus_plusI_fro"] = err
        max_5d = max(max_5d, err)
    out["phys_5d_max_Sj_10_minus_plusI_fro"] = max_5d
    return out


def fibonacci_1q_generators(
    su2: bool = True,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Return single-qubit 3-anyon Fibonacci braid generators and error Hamiltonians.

    In U(2):
        sigma_1 = diag(e^{-4pi i/5}, e^{3pi i/5}) = e^{-i pi/10} exp(-i (7pi/10) Z)
        sigma_2 = F sigma_1 F
    In SU(2) (default, dropping scalar phase e^{-i pi/10}):
        B_1 = exp(-i (7pi/10) Z),   B_2 = F B_1 F
    satisfying B_1^{10} = B_2^{10} = -I (exact identity in PSU(2)) and
    B_1 B_2 B_1 = B_2 B_1 B_2.

    Error Hamiltonians aligned with local pair fusion charge:
        H_1 = Z,   H_2 = F Z F.
    """
    b1 = expm(-1.0j * (7.0 * np.pi / 10.0) * Z)
    if not su2:
        b1 = np.exp(-1.0j * np.pi / 10.0) * b1
    b2 = F_FIB @ b1 @ F_FIB
    gens = {1: b1, -1: b1.conj().T, 2: b2, -2: b2.conj().T}
    errs = {1: Z.copy(), 2: (F_FIB @ Z @ F_FIB)}
    return gens, errs


def fibonacci_6anyon_generators() -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Return exact 5D braid generators sigma_1..sigma_5 for 6 Fibonacci anyons
    in the total vacuum charge sector (dim = Fib(5) = 5).

    Basis ordering:
        0: |NC> = |(tau, 1), (tau, 1)>   (non-computational leakage state)
        1: |00> = |(1, tau), (1, tau)>   (computational basis)
        2: |01> = |(1, tau), (tau, tau)>
        3: |10> = |(tau, tau), (1, tau)>
        4: |11> = |(tau, tau), (tau, tau)>

    Projectors:
        Pi_L = |NC><NC|
        Pi_C = sum_{ab} |ab><ab|

    Local error Hamiltonians H_j are the Hermitian traceless-on-pairs
    generators of sigma_j (normalized to match the 1-qubit convention
    with eigenvalues +1 on fusion channel 1 and -1 on fusion channel tau
    within the two-anyon pair, i.e. log(sigma_j) affine-shifted to spectrum {+1, -1}).
    """
    # 2D U(2) single-qubit Fibonacci generators
    u2_gens, _ = fibonacci_1q_generators(su2=False)
    s1_2d = u2_gens[1]
    s2_2d = u2_gens[2]

    # Helper: block diag(scalar_NC, 4x4_C)
    def block5(nc_val: complex, mat4: np.ndarray) -> np.ndarray:
        m = np.zeros((5, 5), dtype=np.complex128)
        m[0, 0] = nc_val
        m[1:, 1:] = mat4
        return m

    sigma1 = block5(R_FIB_TAU, np.kron(s1_2d, I2))
    sigma2 = block5(R_FIB_TAU, np.kron(s2_2d, I2))
    sigma4 = block5(R_FIB_TAU, np.kron(I2, s1_2d))
    sigma5 = block5(R_FIB_TAU, np.kron(I2, s2_2d))

    # Construct sigma_3 by F-move on triple (4,5,6) -> b:
    # U_F = 1_NC (+) (I_2 (x) F_FIB)
    u_f = block5(1.0 + 0.0j, np.kron(I2, F_FIB))
    # In the rotated basis (a, c'; b):
    # |00> (a=1, c'=1) -> e=1 -> R_FIB_1
    # |01> (a=1, c'=tau) -> e=tau -> R_FIB_TAU
    # |10> (a=tau, c'=1) -> e=tau -> R_FIB_TAU
    # span{|NC>, |11>} (a=tau, c'=tau, b in {1, tau}) -> F diag(R_1, R_tau) F = s2_2d
    sigma3_rot = np.zeros((5, 5), dtype=np.complex128)
    sigma3_rot[1, 1] = R_FIB_1
    sigma3_rot[2, 2] = R_FIB_TAU
    sigma3_rot[3, 3] = R_FIB_TAU
    idx_2d = [0, 4]  # |NC> (b=1) and |11> (b=tau)
    sigma3_rot[np.ix_(idx_2d, idx_2d)] = s2_2d
    sigma3 = u_f @ sigma3_rot @ u_f

    gens: Dict[int, np.ndarray] = {}
    for j, mat in enumerate((sigma1, sigma2, sigma3, sigma4, sigma5), start=1):
        gens[j] = mat
        gens[-j] = mat.conj().T

    # Local pair-splitting error Hamiltonians H_j:
    # Since sigma_j = e^{-i pi/10} exp(-i (7pi/10) H_j), we can recover exact Hermitian H_j
    # with eigenvalues +1 (pair charge 1) and -1 (pair charge tau) via:
    # sigma_j has eigenvalues R_FIB_1 and R_FIB_TAU.
    # Linear map lambda -> +1 at R_FIB_1, -1 at R_FIB_TAU:
    # H_j = (2 * sigma_j - (R_FIB_1 + R_FIB_TAU) * I) / (R_FIB_1 - R_FIB_TAU)
    errs: Dict[int, np.ndarray] = {}
    eye5 = np.eye(5, dtype=np.complex128)
    for j in range(1, 6):
        h_j = (2.0 * gens[j] - (R_FIB_1 + R_FIB_TAU) * eye5) / (R_FIB_1 - R_FIB_TAU)
        h_j = 0.5 * (h_j + h_j.conj().T)  # enforce exact Hermiticity
        errs[j] = h_j

    return gens, errs


def projectors_6anyon() -> Tuple[np.ndarray, np.ndarray]:
    """Return (Pi_C, Pi_L) projectors for the 5D 6-anyon Fibonacci space."""
    pi_l = np.zeros((5, 5), dtype=np.complex128)
    pi_l[0, 0] = 1.0
    pi_c = np.eye(5, dtype=np.complex128) - pi_l
    return pi_c, pi_l


def ribbon_twist_6anyon(gens: Dict[int, np.ndarray] | None = None) -> np.ndarray:
    """
    Full 2*pi ribbon twist of the first three-anyon qubit T_{q1} = (sigma_1 sigma_2)^3.
    Diagonal in the 5D fusion basis:
        diag(e^{-2pi i/5}, e^{+2pi i/5}, e^{+2pi i/5}, e^{+2pi i/5}, e^{+2pi i/5}).
    """
    if gens is None:
        gens, _ = fibonacci_6anyon_generators()
    s12 = gens[1] @ gens[2]
    return s12 @ s12 @ s12


def pauli_2q_embedded_5d() -> List[Tuple[str, np.ndarray]]:
    """
    Embed the 16-element two-qubit Pauli group P_2 into the 5D fusion space
    as 1_NC (+) (P_1 (x) P_2).
    """
    labels = ("I", "X", "Y", "Z")
    mats = (I2, X, Y, Z)
    out: List[Tuple[str, np.ndarray]] = []
    for l1, m1 in zip(labels, mats):
        for l2, m2 in zip(labels, mats):
            u = np.zeros((5, 5), dtype=np.complex128)
            u[0, 0] = 1.0
            u[1:, 1:] = np.kron(m1, m2)
            out.append((f"{l1}{l2}", u))
    return out


def eval_word(word: Sequence[int], gens: Dict[int, np.ndarray]) -> np.ndarray:
    """
    Evaluate ideal unitary W = B_{g_L} ... B_{g_2} B_{g_1} (right-to-left).
    """
    dim = next(iter(gens.values())).shape[0]
    w = np.eye(dim, dtype=np.complex128)
    for g in word:
        w = gens[g] @ w
    return w


def invert_word(word: Sequence[int]) -> List[int]:
    """Return formal inverse braid word [-g_L, ..., -g_1]."""
    return [-g for g in reversed(word)]


def reduce_word(word: Sequence[int]) -> List[int]:
    """Freely reduce adjacent inverse pairs (g, -g)."""
    stack: List[int] = []
    for g in word:
        if stack and stack[-1] == -g:
            stack.pop()
        else:
            stack.append(g)
    return stack


def verify_artin_relations(gens: Dict[int, np.ndarray], n_gens: int) -> Dict[str, float]:
    """Verify unitarity, far-commutativity, and Yang-Baxter braid relations."""
    results: Dict[str, float] = {}
    dim = gens[1].shape[0]
    eye = np.eye(dim, dtype=np.complex128)

    max_unitary_err = 0.0
    for j in range(1, n_gens + 1):
        err = float(np.linalg.norm(gens[j].conj().T @ gens[j] - eye, ord="fro"))
        max_unitary_err = max(max_unitary_err, err)
    results["max_unitary_err"] = max_unitary_err

    max_far_err = 0.0
    for i in range(1, n_gens + 1):
        for j in range(i + 2, n_gens + 1):
            err = float(np.linalg.norm(gens[i] @ gens[j] - gens[j] @ gens[i], ord="fro"))
            max_far_err = max(max_far_err, err)
    results["max_far_comm_err"] = max_far_err

    max_yb_err = 0.0
    for i in range(1, n_gens):
        lhs = gens[i] @ gens[i + 1] @ gens[i]
        rhs = gens[i + 1] @ gens[i] @ gens[i + 1]
        err = float(np.linalg.norm(lhs - rhs, ord="fro"))
        results[f"yb_{i}_{i+1}_err"] = err
        max_yb_err = max(max_yb_err, err)
    results["max_yb_err"] = max_yb_err

    return results


def su2_to_so3(u: np.ndarray) -> np.ndarray:
    """
    Map U in U(2) to its adjoint rotation R in SO(3) defined by
        U sigma_b U^dag = sum_a R_{ab} sigma_a,
    equivalently R_{ab} = (1/2) Tr(sigma_a U sigma_b U^dag).
    Wait: for pullback Ad_{W^dag}(sigma_b) = W^dag sigma_b W,
    the matrix is R^T = su2_to_so3(W^dag).
    """
    r = np.zeros((3, 3), dtype=np.float64)
    for b, sb in enumerate(PAULIS):
        conj = u @ sb @ u.conj().T
        for a, sa in enumerate(PAULIS):
            r[a, b] = 0.5 * np.real(np.trace(sa @ conj))
    return r


def pauli_vector(h: np.ndarray) -> np.ndarray:
    """Decompose traceless 2x2 Hermitian matrix H = sum_a v_a sigma_a."""
    return np.array([0.5 * np.real(np.trace(h @ s)) for s in PAULIS], dtype=np.float64)


def su2_canonical(u: np.ndarray) -> np.ndarray:
    """Remove global phase to map U in U(2) to SU(2) with det = +1."""
    det = np.linalg.det(u)
    return u / np.sqrt(det)


def su2_to_quaternion(u: np.ndarray) -> np.ndarray:
    """
    Map U in SU(2) to unit quaternion q = (q0, qx, qy, qz) with
    U = q0 I - i (qx X + qy Y + qz Z), canonicalized to q0 >= 0
    (or first non-zero entry positive) to represent PSU(2).
    """
    u = su2_canonical(u)
    q = np.array(
        [
            np.real(u[0, 0]),
            -np.imag(u[0, 1]),
            -np.real(u[0, 1]),
            -np.imag(u[0, 0]),
        ],
        dtype=np.float64,
    )
    q /= np.linalg.norm(q)
    for val in q:
        if abs(val) > 1e-12:
            if val < 0:
                q = -q
            break
    return q


def psu2_distance(u: np.ndarray, v: np.ndarray) -> float:
    """
    Projective operator-norm / diamond-norm-compatible distance in PSU(2):
        d(U, V) = min_{phi} ||U - e^{i phi} V||_op = sqrt(2 - 2 * |Tr(U^dag V)| / 2).
    Note: for U, V in SU(2), ||U - V||_diamond / 2 = sin(theta/2) = sqrt(1 - |Tr(U^dag V)|^2 / 4).
    Here we provide standard spectral/operator projective distance
        sqrt(max(0, 2 - |Tr(U^dag V)|))
    and trace-fidelity distance sqrt(max(0, 1 - |Tr(U^dag V)|^2 / 4)).
    """
    tr = abs(np.trace(u.conj().T @ v)) / 2.0
    tr = min(1.0, float(tr))
    return math.sqrt(max(0.0, 2.0 * (1.0 - tr)))


def unitary_diamond_distance_2d(u: np.ndarray, v: np.ndarray) -> float:
    """
    Exact diamond distance ||U(.)U^dag - V(.)V^dag||_diamond for 2x2 unitaries,
    computed with ZERO catastrophic cancellation down to 1e-16:
        Let W = e^{-i phi} U^dag V where e^{i phi} = Tr(U^dag V) / |Tr(U^dag V)|
        (and normalized to SU(2) so W = cos(theta/2) I - i sin(theta/2) (n . sigma)
         with cos(theta/2) >= 0).
        Then ||U - V||_diamond = 2 sin(theta/2) = sqrt(2) * ||(W - W^dag) / 2||_F.
    """
    # Canonicalize both to SU(2) first so U^dag V in SU(2)
    u_su = su2_canonical(u)
    v_su = su2_canonical(v)
    w = u_su.conj().T @ v_su
    # Flip sign so Re(Tr(W)) >= 0 (selects shorter arc in PSU(2))
    if np.real(np.trace(w)) < 0.0:
        w = -w
    # For W in SU(2): W = c I - i s (n . sigma) => (W - W^dag)/2 = -i s (n . sigma)
    skew = 0.5 * (w - w.conj().T)
    val = math.sqrt(2.0) * float(np.linalg.norm(skew, ord="fro"))
    return min(2.0, val)
