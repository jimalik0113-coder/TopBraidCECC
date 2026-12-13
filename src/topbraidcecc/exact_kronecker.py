"""
Exact (zero floating-point) certification of high-dimensional Kronecker density
for the pure tangent translations t_{C,j} = C^{-1} B_j^{+-20} C of the Fibonacci
semidirect group G = SU(2) |x su(2)^{+m}  (Theorem 2(b)).

All Fibonacci data live in the degree-8 number field
    K = Q(sqrt5, s, st),   s = sin(3 pi/5) = sqrt((5+sqrt5)/8),
                           st = sqrt(tau),  tau = (sqrt5-1)/2,
with basis (1, sqrt5, s, s*sqrt5, st, st*sqrt5, s*st, s*st*sqrt5).  Arithmetic is
carried out with Python Fractions, so every rank below is an exact rational rank.

Certificate.  Let W be the (K_pool x d) matrix of translation vectors.  Choose d
independent rows A (d x d) and write the remaining rows as M A.  The group
Z<w_r> is dense in R^d iff there is no u != 0 with u . w_r in Z for every r.
Writing n = A u in Z^d, this requires (M n) in Z^{K_pool-d}.  All entries of M
turn out to lie in Q(sqrt5); the sqrt5-component of M n must therefore vanish,
and rank_Q(M_{sqrt5}) = d forces n = 0, i.e. u = 0: Kronecker density holds.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

import numpy as np
import sympy as sp

Q = Fraction


def _mul_table() -> List[List[List[Fraction]]]:
    def mul_s5(v):
        out = [Q(0)] * 8
        for c in (0, 1):
            for b in (0, 1):
                i0, i1 = 2 * b + 4 * c, 1 + 2 * b + 4 * c
                out[i1] += v[i0]
                out[i0] += 5 * v[i1]
        return out

    def add_v(u, v, scale=Q(1)):
        return [u[i] + scale * v[i] for i in range(8)]

    tbl = [[None] * 8 for _ in range(8)]
    for i in range(8):
        a1, b1, c1 = i & 1, (i >> 1) & 1, (i >> 2) & 1
        for j in range(8):
            a2, b2, c2 = j & 1, (j >> 1) & 1, (j >> 2) & 1
            v = [Q(0)] * 8
            v[(a1 ^ a2) + 2 * (b1 ^ b2) + 4 * (c1 ^ c2)] = Q(5 if (a1 and a2) else 1)
            if b1 and b2:  # s^2 = 5/8 + sqrt5/8
                v = add_v([x * Q(5, 8) for x in v], mul_s5(v), Q(1, 8))
            if c1 and c2:  # st^2 = tau = -1/2 + sqrt5/2
                v = add_v([x * Q(-1, 2) for x in v], mul_s5(v), Q(1, 2))
            tbl[i][j] = v
    return tbl


_TBL = _mul_table()


class K8:
    """Element of K = Q(sqrt5, s, sqrt(tau)) in the 8-dimensional Q-basis."""

    __slots__ = ("c",)

    def __init__(self, c):
        self.c = tuple(Q(x) for x in c)

    @staticmethod
    def rat(r) -> "K8":
        return K8([Q(r)] + [Q(0)] * 7)

    def __add__(self, o):
        return K8([self.c[i] + o.c[i] for i in range(8)])

    def __sub__(self, o):
        return K8([self.c[i] - o.c[i] for i in range(8)])

    def __neg__(self):
        return K8([-x for x in self.c])

    def __mul__(self, o):
        out = [Q(0)] * 8
        for i in range(8):
            ci = self.c[i]
            if ci == 0:
                continue
            for j in range(8):
                cj = o.c[j]
                if cj == 0:
                    continue
                p = ci * cj
                t = _TBL[i][j]
                for k in range(8):
                    if t[k]:
                        out[k] += p * t[k]
        return K8(out)

    def is_zero(self) -> bool:
        return all(x == 0 for x in self.c)

    def inv(self) -> "K8":
        m = sp.Matrix(
            8,
            8,
            lambda r, col: sp.Rational(
                sum(self.c[i] * _TBL[i][col][r] for i in range(8)).numerator,
                sum(self.c[i] * _TBL[i][col][r] for i in range(8)).denominator,
            ),
        )
        sol = m.LUsolve(sp.Matrix([1, 0, 0, 0, 0, 0, 0, 0]))
        return K8([Q(int(x.p), int(x.q)) for x in sol])

    def to_float(self) -> float:
        s5 = 5.0 ** 0.5
        tau = (s5 - 1.0) / 2.0
        st = tau ** 0.5
        s = ((5.0 + s5) / 8.0) ** 0.5
        bs = [1.0, s5, s, s * s5, st, st * s5, s * st, s * st * s5]
        return sum(float(self.c[i]) * bs[i] for i in range(8))


_ZERO = K8.rat(0)
_ONE = K8.rat(1)
_S = K8([0, 0, 1, 0, 0, 0, 0, 0])
_ST = K8([0, 0, 0, 0, 1, 0, 0, 0])
_TAU = K8([Q(-1, 2), Q(1, 2), 0, 0, 0, 0, 0, 0])


def _matmul(a, b):
    return [[sum((a[i][k] * b[k][j] for k in range(len(b))), _ZERO) for j in range(len(b[0]))] for i in range(len(a))]


def _matvec(a, v):
    return [sum((a[i][j] * v[j] for j in range(len(v))), _ZERO) for i in range(len(a))]


def _trans(a):
    return [[a[j][i] for j in range(len(a))] for i in range(len(a[0]))]


def _fibonacci_adjoint_data():
    c3 = -_TAU * K8.rat(Q(1, 2))  # cos(3 pi / 5)
    r1 = [[c3, _S, _ZERO], [-_S, c3, _ZERO], [_ZERO, _ZERO, _ONE]]
    a_f = _TAU * _TAU - _TAU
    b_f = K8.rat(2) * _TAU * _ST
    r_f = [[-a_f, _ZERO, b_f], [_ZERO, -_ONE, _ZERO], [b_f, _ZERO, a_f]]
    r2 = _matmul(_matmul(r_f, r1), r_f)
    h1 = [_ZERO, _ZERO, _ONE]
    h2 = _matvec(r_f, h1)
    return r1, r2, h1, h2


def _pure_translation(c_word: Sequence[int], j: int, sign: int, data) -> List[K8]:
    """12-vector (T-even ch1, ch2, T-odd ch1, ch2) of C^{-1} B_j^{20 sign} C."""
    r1, r2, h1, h2 = data
    r1t, r2t = _trans(r1), _trans(r2)
    eye = [[_ONE if i == k else _ZERO for k in range(3)] for i in range(3)]
    r = eye
    ve1 = [_ZERO] * 3
    ve2 = [_ZERO] * 3
    for g in c_word:
        rt = _trans(r)
        if abs(g) == 1:
            dv = _matvec(rt, h1)
            ve1 = [ve1[i] + dv[i] for i in range(3)]
            r = _matmul(r1 if g > 0 else r1t, r)
        else:
            dv = _matvec(rt, h2)
            ve2 = [ve2[i] + dv[i] for i in range(3)]
            r = _matmul(r2 if g > 0 else r2t, r)
    kvec = _matvec(_trans(r), h1 if j == 1 else h2)
    t20, t20s, t2 = K8.rat(20), K8.rat(20 * sign), K8.rat(2)
    e1 = [t2 * ve1[i] + (t20 * kvec[i] if j == 1 else _ZERO) for i in range(3)]
    e2 = [t2 * ve2[i] + (t20 * kvec[i] if j == 2 else _ZERO) for i in range(3)]
    o1 = [(t20s * kvec[i] if j == 1 else _ZERO) for i in range(3)]
    o2 = [(t20s * kvec[i] if j == 2 else _ZERO) for i in range(3)]
    return e1 + e2 + o1 + o2


def _pivot_and_inverse(rows: List[List[K8]], d: int):
    mat = [list(r) for r in rows]
    n = len(rows)
    piv, used = [], set()
    for col in range(d):
        p = next(r for r in range(n) if r not in used and not mat[r][col].is_zero())
        piv.append(p)
        used.add(p)
        inv_p = mat[p][col].inv()
        for r in range(n):
            if r not in used and not mat[r][col].is_zero():
                fac = mat[r][col] * inv_p
                mat[r] = [mat[r][k] - fac * mat[p][k] for k in range(d)]
    aug = [list(rows[i]) + [_ONE if a == b else _ZERO for b in range(d)] for a, i in enumerate(piv)]
    for col in range(d):
        p = next(r for r in range(col, d) if not aug[r][col].is_zero())
        aug[col], aug[p] = aug[p], aug[col]
        inv_p = aug[col][col].inv()
        aug[col] = [x * inv_p for x in aug[col]]
        for r in range(d):
            if r != col and not aug[r][col].is_zero():
                fac = aug[r][col]
                aug[r] = [aug[r][k] - fac * aug[col][k] for k in range(2 * d)]
    return piv, [row[d:] for row in aug]


# Twelve short conjugators (L_C <= 4).  The first eight use only positive powers and
# generate a 4/6-rank sublattice in the sqrt5 sector; the four inverse-containing
# words complete the exact rank to d.
CONJUGATORS_12: List[List[int]] = [
    [], [2], [2, 2], [1, 2], [2, 1, 2], [2, 2, 1], [1, 2, 2], [2, 1, 2, 2],
    [1, -2], [2, -1], [1, 1, -2], [2, 2, -1],
]


def _exact_gt_zero_qsqrt5(x: K8) -> bool:
    """Exact zero-float sign test for a + b*sqrt(5) > 0 (a, b in Q)."""
    a, b = x.c[0], x.c[1]
    if a > 0 and b >= 0:
        return True
    if a <= 0 and b <= 0:
        return False
    if a > 0 and b < 0:
        return a * a > 5 * b * b
    return 5 * b * b > a * a


def _certify(vectors: List[List[K8]], d: int) -> Dict[str, object]:
    piv, a_inv = _pivot_and_inverse(vectors, d)
    rest = [i for i in range(len(vectors)) if i not in piv]
    m_rest = _matmul([vectors[i] for i in rest], a_inv)
    outside = sum(1 for r in range(len(rest)) for j in range(d) for k in range(2, 8) if m_rest[r][j].c[k] != 0)
    b5 = sp.Matrix(
        [[sp.Rational(m_rest[r][j].c[1].numerator, m_rest[r][j].c[1].denominator) for j in range(d)] for r in range(len(rest))]
    )
    rank = int(b5.rank())
    return {
        "dimension": d,
        "n_translations": len(vectors),
        "entries_outside_Q_sqrt5": int(outside),
        "exact_rational_rank_sqrt5_part": rank,
        "kronecker_dense": bool(rank == d and outside == 0),
        "_piv": piv,
        "_rest": rest,
        "_m_rest": m_rest,
    }


def _certify_exact_symbolic_lp(
    vectors: List[List[K8]], piv: List[int], rest: List[int], m_rest: List[List[K8]], d: int
) -> Dict[str, object]:
    """
    Upgrade a numerical interior LP solution into a 100% zero-floating-point exact
    symbolic certificate over K: round the (K - d) non-pivot weights to exact positive
    rationals and solve lambda_piv = -M_rest^T lambda_rest exactly in Q(sqrt5), then
    certify strict positivity by exact integer algebra and sum_r lambda_r w_r == 0 in K.
    """
    from scipy.optimize import linprog

    w_flt = np.array([[x.to_float() for x in row] for row in vectors])
    k = len(vectors)
    c_obj = np.zeros(k + 1)
    c_obj[-1] = -1.0
    a_eq = np.vstack([np.hstack([w_flt.T, np.zeros((d, 1))]), np.hstack([np.ones((1, k)), np.zeros((1, 1))])])
    b_eq = np.zeros(d + 1)
    b_eq[-1] = 1.0
    a_ub = np.hstack([-np.eye(k), np.ones((k, 1))])
    res = linprog(c_obj, A_ub=a_ub, b_ub=np.zeros(k), A_eq=a_eq, b_eq=b_eq, bounds=[(0, None)] * (k + 1), method="highs")
    float_margin = float(-res.fun) if res.success else 0.0
    if not res.success:
        return {"lp_interior_margin_t": 0.0, "exact_symbolic_interior_certified": False}

    lam_flt = res.x[:k]
    lam_rest_q = [Q(max(1, round(float(lam_flt[idx]) * 10000)), 10000) for idx in rest]
    lam_exact: List[K8] = [_ZERO] * k
    for pos, idx in enumerate(rest):
        lam_exact[idx] = K8.rat(lam_rest_q[pos])
    for j in range(d):
        acc = _ZERO
        for pos in range(len(rest)):
            acc = acc - m_rest[pos][j] * K8.rat(lam_rest_q[pos])
        lam_exact[piv[j]] = acc

    outside_q5 = sum(1 for x in lam_exact for c in x.c[2:] if c != 0)
    all_pos = all(_exact_gt_zero_qsqrt5(x) for x in lam_exact)
    zero_mism = 0
    for col in range(d):
        tot = _ZERO
        for r in range(k):
            tot = tot + lam_exact[r] * vectors[r][col]
        if not tot.is_zero():
            zero_mism += 1
    tot_flt = sum(x.to_float() for x in lam_exact)
    sym_margin = min(x.to_float() / tot_flt for x in lam_exact) if tot_flt > 0 else 0.0
    return {
        "lp_interior_margin_t": float_margin,
        "exact_symbolic_margin_t": float(sym_margin),
        "exact_symbolic_outside_Q_sqrt5": int(outside_q5),
        "exact_symbolic_all_positive": bool(all_pos),
        "exact_symbolic_zero_mismatches": int(zero_mism),
        "exact_symbolic_interior_certified": bool(outside_q5 == 0 and all_pos and zero_mism == 0),
        "_lam_exact": lam_exact,
    }


def _certify_decoupled_1d_and_pell(
    vectors: List[List[K8]],
    piv: List[int],
    rest: List[int],
    m_rest: List[List[K8]],
    lam_exact: List[K8],
    d: int,
) -> Dict[str, object]:
    """
    Certify the two constructive O(||v|| + 1/delta) ingredients of Theorem 2(2):
      1. Exact integer decoupling of M_rest = M_rat + sqrt(5) M_sqrt5 into d independent
         1D inhomogeneous approximations m_i + z_i (D_0 sqrt(5)) via integer matrices
         C_1 = D_0 B^{-1} and C_2 = D_0 B^{-1} M_{rat,B} in Z^{d x d}.
      2. Exact Pell-convergent positive-zero approximation over ALL K symbolic weights
         lambda_r = (A_r + B_r sqrt(5)) / D_lam in Q(sqrt5)_{>0}, guaranteeing
         p_r = A_r q_n + B_r p_n > 0 for all r=1..K simultaneously with error O(1/q_n)
         (eliminating Caratheodory drop-out and Dirichlet lower-bound gaps).
    """
    import math as _math

    m_rat = sp.Matrix(
        [[sp.Rational(m_rest[r][j].c[0].numerator, m_rest[r][j].c[0].denominator) for j in range(d)] for r in range(len(rest))]
    )
    m_s5 = sp.Matrix(
        [[sp.Rational(m_rest[r][j].c[1].numerator, m_rest[r][j].c[1].denominator) for j in range(d)] for r in range(len(rest))]
    )
    _, ind_rows = m_s5.T.rref()
    ind_rows_l = list(ind_rows)
    if len(ind_rows_l) != d:
        return {"decoupled_1d_certified": False, "pell_positive_certified": False}

    b_mat = m_s5[ind_rows_l, :]
    mrat_b = m_rat[ind_rows_l, :]
    b_inv = b_mat.inv()
    b_inv_mrat = b_inv * mrat_b
    d0 = 1
    for x in list(b_inv) + list(b_inv_mrat):
        d0 = _math.lcm(d0, int(x.q))
    c1 = d0 * b_inv
    c2 = d0 * b_inv_mrat
    int_ok = all(x.q == 1 for x in c1) and all(x.q == 1 for x in c2)
    # Exact algebraic check: C_1 M_{sqrt5,B} = D_0 I_d and C_1 M_{rat,B} - C_2 = 0
    decouple_ok = int_ok and (c1 * b_mat == d0 * sp.eye(d)) and (c1 * mrat_b == c2)

    # Pell convergent positive-zero certificate on all K weights lambda_r = (A_r + B_r sqrt5) / D_lam
    k = len(vectors)
    d_lam = 1
    for x in lam_exact:
        d_lam = _math.lcm(d_lam, x.c[0].denominator, x.c[1].denominator)
    a_int = [int(x.c[0] * d_lam) for x in lam_exact]
    b_int = [int(x.c[1] * d_lam) for x in lam_exact]

    # Pell convergents of sqrt(5): p_n^2 - 5 q_n^2 = (-1)^n
    p_prev, q_prev = 2, 1
    p_curr, q_curr = 9, 4
    w_norms = [float(np.linalg.norm([v.to_float() for v in row])) for row in vectors]
    sum_b_w = sum(abs(b_int[r]) * w_norms[r] for r in range(k))
    eta_target = 1e-3
    while sum_b_w / (2.0 * _math.sqrt(5.0) * q_curr) >= eta_target / 2.0:
        p_prev, p_curr = p_curr, 4 * p_curr + p_prev
        q_prev, q_curr = q_curr, 4 * q_curr + q_prev
    p_vec = [a_int[r] * q_curr + b_int[r] * p_curr for r in range(k)]
    pell_all_pos = all(pv > 0 for pv in p_vec)
    # Exact analytical bound: sum_r p_r w_r = (p_n - q_n sqrt5) * sum_r B_r w_r
    pell_err_bound = sum_b_w / (2.0 * _math.sqrt(5.0) * q_curr)

    return {
        "decoupled_1d_certified": bool(decouple_ok),
        "decoupling_integer_D0": int(d0),
        "decoupling_independent_rows": ind_rows_l,
        "pell_denominator_D_lam": int(d_lam),
        "pell_convergent_qn": int(q_curr),
        "pell_all_positive_all_K": bool(pell_all_pos),
        "pell_min_pr": int(min(p_vec)),
        "pell_zero_residual_bound": float(pell_err_bound),
        "pell_positive_certified": bool(pell_all_pos and pell_err_bound < eta_target / 2.0),
    }


def certify_kronecker_density() -> Dict[str, object]:
    """Exact Q(sqrt5) Kronecker, zero-float symbolic LP, 1D decoupling, and Pell certificates."""
    data = _fibonacci_adjoint_data()
    t6_8 = [_pure_translation(c, j, 1, data)[:6] for c in CONJUGATORS_12[:8] for j in (1, 2)]
    t6_12 = [_pure_translation(c, j, 1, data)[:6] for c in CONJUGATORS_12 for j in (1, 2)]
    t12_12 = [_pure_translation(c, j, sg, data) for c in CONJUGATORS_12 for j in (1, 2) for sg in (1, -1)]

    certs = []
    for vecs, dim in ((t6_8, 6), (t6_12, 6), (t12_12, 12)):
        c = _certify(vecs, dim)
        piv, rest, m_rest = c.pop("_piv"), c.pop("_rest"), c.pop("_m_rest")
        lp_info = _certify_exact_symbolic_lp(vecs, piv, rest, m_rest, dim)
        lam_exact = lp_info.pop("_lam_exact", None)
        c.update(lp_info)
        if lam_exact is not None and c["kronecker_dense"]:
            c.update(_certify_decoupled_1d_and_pell(vecs, piv, rest, m_rest, lam_exact, dim))
        certs.append(c)
    cert6_8, cert6, cert12 = certs
    return {
        "number_field": "Q(sqrt5, sin(3pi/5), sqrt(tau)), degree 8",
        "conjugators": [list(c) for c in CONJUGATORS_12],
        "positive_only_8_conjugators": cert6_8,
        "six_dim_12_conjugators": cert6,
        "twelve_dim_12_conjugators": cert12,
        "float_rows_6d": [[x.to_float() for x in row] for row in t6_12],
    }
