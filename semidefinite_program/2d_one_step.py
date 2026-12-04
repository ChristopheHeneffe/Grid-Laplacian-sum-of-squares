# Certificate of the step in 2D (Theorem 7.1) : P = L_G - 2 L_D, kernel 1, x, y, K1 (checkerboard on the nodes of N2). Writes ../2d_one_step/certs/step_2d.json.
# SDP (B.5), then the exact stage of Appendix B. Needs numpy, scipy, networkx, cvxpy (Clarabel), python-flint.
import os
import sys
import json
import time
import itertools
import numpy as np
import scipy as sc
import cvxpy as cp
from fractions import Fraction
from flint import fmpq_mat, fmpq
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'preconditioner'))
from scheme2d import factorise_torus_2D, combine_edges

CERTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '2d_one_step', 'certs')


# ---- the matrix and the kernel
def checkerboard(x):
    if x%2 == 0:
        return 0
    if x%4 == 1:
        return 1
    return -1


def kernel(a, window):
    ones = [1 for p in window]
    x = [p[0] for p in window]
    y = [p[1] for p in window]
    K1 = [checkerboard(a[0] + p[0]) * checkerboard(a[1] + p[1]) for p in window]
    return [ones, x, y, K1]


def step_matrix():
    # P = L_G - 2 L_D on the 16-torus
    n_sqrt = 16
    A, D = factorise_torus_2D(n_sqrt, 0, 1, diag=False)
    P = combine_edges([(1, A), (-2, D)])
    return {'dim': 2, 'period': 2, 'w': 3, 'n_sqrt': n_sqrt, 'P': P, 'kernel': kernel}


# ---- the semidefinite program
# Local sums of squares (Section 6) for a matrix P that is periodic with respect to period*Z^dim : P = sum_a tau^a Q_[a] (B.1),
# with one local matrix Q_c = Phi_c^T H_c Phi_c for each class c of windows. Phi_c kills the kernel vectors on the window, so Q_c >= 0 if H_c >= 0.
class windows:
    def __init__(self, dim, period, w, kernel):
        self.dim = dim
        self.period = period
        self.classes = list(itertools.product(range(period), repeat=dim))
        self.class_idx = {}
        for i in range(len(self.classes)):
            self.class_idx[self.classes[i]] = i
        self.window = list(itertools.product(range(w), repeat=dim))
        self.window_idx = {}
        for i in range(len(self.window)):
            self.window_idx[self.window[i]] = i
        # offsets in a half space : the pair (u, u+o) and the pair (u+o, u) give the same equation
        self.offsets = []
        for o in itertools.product(range(-(w-1), w), repeat=dim):
            if o >= (0,) * dim:
                self.offsets.append(o)
        self.basis = {}
        for c in self.classes:
            self.basis[c] = local_basis(c, self.window, kernel)


def independent_vectors(vectors, nbr_max):
    # exact elimination : indices of the vectors that are independent of the previous ones
    basis = []
    kept = []
    for idx in range(len(vectors)):
        r = [Fraction(x) for x in vectors[idx]]
        for b, pivot in basis:
            f = r[pivot]
            if f != 0:
                for i in range(len(r)):
                    r[i] -= f * b[i]
        pivot = -1
        for i in range(len(r)):
            if r[i] != 0:
                pivot = i
                break
        if pivot == -1:
            continue
        p = r[pivot]
        for i in range(len(r)):
            r[i] = r[i] / p
        basis.append((r, pivot))
        kept.append(idx)
        if len(kept) == nbr_max:
            break
    return kept


def inverse(A):
    n = len(A)
    M = []
    for i in range(n):
        M.append([Fraction(x) for x in A[i]] + [Fraction(int(i == j)) for j in range(n)])
    for c in range(n):
        pivot = c
        while M[pivot][c] == 0:
            pivot += 1
        M[c], M[pivot] = M[pivot], M[c]
        p = M[c][c]
        for j in range(2*n):
            M[c][j] = M[c][j] / p
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                for j in range(2*n):
                    M[r][j] -= f * M[c][j]
    return [row[n:] for row in M]


def local_basis(a, window, kernel):
    # (B.2) : base points J (where the kernel vectors are independent), the other points S = W \ J, and Phi : Phi f = f|_S - B_S B_J^-1 f|_J
    n = len(window)
    vectors = kernel(a, window)
    cols = [[Fraction(x) for x in vectors[i]] for i in independent_vectors(vectors, len(vectors))]
    k = len(cols)
    # B : the columns form a basis of the kernel vectors restricted to the window
    B = [[cols[j][i] for j in range(k)] for i in range(n)]
    J = independent_vectors(B, k)
    S = [i for i in range(n) if i not in J]
    position = {}
    for t in range(len(S)):
        position[S[t]] = t

    # interpolation coefficients : coeffs[s] = row s of B B_J^-1
    inv = inverse([[B[J[r]][c] for r in range(k)] for c in range(k)])
    coeffs = {}
    for s in range(n):
        coeffs[s] = [sum(inv[i][j] * B[s][j] for j in range(k)) for i in range(k)]

    Phi = {}
    for i in range(n):
        row = {}
        if i in position:
            row[position[i]] = Fraction(1)
        for j in range(k):
            if i == J[j]:
                for s in S:
                    row[position[s]] = row.get(position[s], Fraction(0)) - coeffs[s][j]
        Phi[i] = {}
        for t, x in row.items():
            if x != 0:
                Phi[i][t] = x
    return J, S, Phi


def matrix_entries(edges, n_sqrt, dim):
    # P(u, o) = entry of the Laplacian of the edges at (u, u+o) on the torus of side n_sqrt
    diag = {}
    off = {}
    for (u, v), w in edges.items():
        diag[u] = diag.get(u, 0) + w
        diag[v] = diag.get(v, 0) + w
        off[(u, v)] = off.get((u, v), 0) - w
        off[(v, u)] = off.get((v, u), 0) - w

    def P(u, o):
        uu = tuple(x % n_sqrt for x in u)
        if all(x == 0 for x in o):
            return diag.get(uu, 0)
        return off.get((uu, tuple((u[i] + o[i]) % n_sqrt for i in range(dim))), 0)
    return P


def pair_sum_equations(setting, P):
    # one equation for every class u and every offset o : sum_p Q_[u-p][p, p+o] = P(u, u+o), in the entries (class, s, s') of the H_c
    equations = []
    for u in setting.classes:
        for o in setting.offsets:
            row = {}
            for p in setting.window:
                q = tuple(p[i] + o[i] for i in range(setting.dim))
                if q not in setting.window_idx:
                    continue
                a = tuple((u[i] - p[i]) % setting.period for i in range(setting.dim))
                J, S, Phi = setting.basis[a]
                i = setting.window_idx[p]
                j = setting.window_idx[q]
                for s, f in Phi[i].items():
                    for s2, f2 in Phi[j].items():
                        key = (setting.class_idx[a], min(s, s2), max(s, s2))
                        row[key] = row.get(key, 0) + f * f2
            non_zero = {}
            for key, x in row.items():
                if x != 0:
                    non_zero[key] = x
            equations.append((non_zero, P(u, o)))
    return equations


def numeric_system(setting, equations):
    sizes = [len(setting.basis[c][1]) for c in setting.classes]
    pairs = []
    for n in sizes:
        pairs.append([(a, b) for a in range(n) for b in range(a, n)])
    first = [0]
    for p in pairs:
        first.append(first[-1] + len(p))
    pair_idx = []
    for p in pairs:
        pair_idx.append({p[k]: k for k in range(len(p))})

    C = np.zeros((len(equations), first[-1]))
    b = np.zeros(len(equations))
    for r in range(len(equations)):
        row, rhs = equations[r]
        for (c, s, s2), x in row.items():
            C[r, first[c] + pair_idx[c][(s, s2)]] += float(x)
        b[r] = float(rhs)
    return sizes, pairs, first, C, b


def solve_sdp(setting, P):
    # the program (B.5) : max t  subject to the pair-sum equations and H_c >= t I for every class
    equations = pair_sum_equations(setting, P)
    sizes, pairs, first, C, b = numeric_system(setting, equations)
    h0 = np.linalg.lstsq(C, b, rcond=None)[0]
    residual = np.abs(C @ h0 - b).max()
    N = sc.linalg.null_space(C, rcond=1e-10)
    print("  system", C.shape, ", rank", C.shape[1] - N.shape[1], ", residual", residual, ", free parameters", N.shape[1], ", sizes of the H_c", sorted(set(sizes)))
    if residual > 1e-8:
        return None, None, None, (equations, sizes, pairs, first, C, b)

    z = cp.Variable(N.shape[1])
    t = cp.Variable()
    h = h0 + N @ z
    constraints = [t <= 1]
    for c in range(len(sizes)):
        n = sizes[c]
        if n == 0:
            continue
        idx = []
        for s in range(n):
            for s2 in range(n):
                idx.append(first[c] + pairs[c].index((min(s, s2), max(s, s2))))
        H = cp.reshape(h[idx], (n, n), order="C")
        constraints.append(H >> t * np.eye(n))
    problem = cp.Problem(cp.Maximize(t), constraints)
    problem.solve(solver=cp.CLARABEL)

    h_num = None
    if z.value is not None:
        h_num = h0 + N @ z.value
    margin = None
    if t.value is not None:
        margin = float(t.value)
    return problem, margin, h_num, (equations, sizes, pairs, first, C, b)


# ---- rounding, exact correction and exact LDL^T
# The SDP solution is rounded to dyadic rationals, the pair-sum equations are restored by an exact correction (rational row reduction with
# python-flint), and the H_c are checked positive definite by an exact LDL^T.
BITS = 40


def dyadic(x):
    return Fraction(round(x * 2**BITS), 2**BITS)


def ldl_positive(M):
    # exact LDL^T : True if all the pivots are positive, and the smallest pivot
    n = len(M)
    A = [list(row) for row in M]
    pivot_min = None
    for k in range(n):
        d = A[k][k]
        if d <= 0:
            return False, d
        if pivot_min is None or d < pivot_min:
            pivot_min = d
        for i in range(k+1, n):
            if A[i][k] != 0:
                f = A[i][k] / d
                for j in range(k+1, n):
                    A[i][j] -= f * A[k][j]
    return True, pivot_min


def certify(name):
    t0 = time.time()
    case = step_matrix()
    setting = windows(case['dim'], case['period'], case['w'], case['kernel'])
    P = matrix_entries(case['P'], case['n_sqrt'], case['dim'])
    problem, margin, h_num, (equations, sizes, pairs, first, C, b) = solve_sdp(setting, P)
    print(name, ": SDP", problem.status, ", margin", margin, "[{:.0f}s]".format(time.time() - t0))
    if margin is None or margin <= 0:
        print("SDP failed")
        sys.exit(1)

    keys = []
    for c in range(len(sizes)):
        for (s, s2) in pairs[c]:
            keys.append((c, s, s2))
    key_idx = {}
    for i in range(len(keys)):
        key_idx[keys[i]] = i
    h_tilde = [dyadic(float(x)) for x in h_num]
    rows = [row for row, rhs in equations]
    rhs = [Fraction(x) for row, x in equations]
    residual = []
    for i in range(len(rows)):
        residual.append(rhs[i] - sum(x * h_tilde[key_idx[key]] for key, x in rows[i].items()))
    print("   residual after rounding", max(abs(float(x)) for x in residual))

    # exact correction : row reduction of [C | residual]
    nbr_var = len(keys)
    nbr_eq = len(rows)
    C_aug = fmpq_mat(nbr_eq, nbr_var + 1)
    for i in range(nbr_eq):
        for key, x in rows[i].items():
            x = Fraction(x)
            C_aug[i, key_idx[key]] = fmpq(x.numerator, x.denominator)
        C_aug[i, nbr_var] = fmpq(residual[i].numerator, residual[i].denominator)
    C_rref, rank = C_aug.rref()
    dh = [Fraction(0) for i in range(nbr_var)]
    for i in range(rank):
        j = 0
        while C_rref[i, j] == 0:
            j += 1
        if j == nbr_var:
            print("inconsistent exact system")
            sys.exit(1)
        dh[j] = Fraction(int(C_rref[i, nbr_var].p), int(C_rref[i, nbr_var].q))
    print("   exact system :", nbr_eq, "equations, rank", rank, ",", nbr_var, "unknowns, largest correction", max(abs(float(x)) for x in dh))

    h = [h_tilde[i] + dh[i] for i in range(nbr_var)]
    for i in range(nbr_eq):
        if sum(Fraction(x) * h[key_idx[key]] for key, x in rows[i].items()) != rhs[i]:
            print("equation", i, "violated")
            sys.exit(1)
    print("   all the", nbr_eq, "pair-sum equations hold exactly")

    # exact H_c, positive definite, and Q_c = Phi_c^T H_c Phi_c (B.3)
    n_window = len(setting.window)
    Q = []
    pivot_min = None
    for ci in range(len(setting.classes)):
        J, S, Phi = setting.basis[setting.classes[ci]]
        n = len(S)
        H = [[Fraction(0) for j in range(n)] for i in range(n)]
        for (s, s2) in pairs[ci]:
            H[s][s2] = h[key_idx[(ci, s, s2)]]
            H[s2][s] = H[s][s2]
        ok, p = ldl_positive(H)
        if not ok:
            print("class", setting.classes[ci], ": H is not positive definite")
            sys.exit(1)
        if pivot_min is None or p < pivot_min:
            pivot_min = p

        Q_c = [[Fraction(0) for j in range(n_window)] for i in range(n_window)]
        for i in range(n_window):
            for j in range(n_window):
                for s, f in Phi[i].items():
                    for s2, f2 in Phi[j].items():
                        Q_c[i][j] += H[s][s2] * f * f2
        Q.append(Q_c)
    print("   exact LDL^T of the", len(setting.classes), "blocks H_c : positive definite, smallest pivot", float(pivot_min), "[{:.0f}s]".format(time.time() - t0))

    certificate = {'name': name, 'd': case['dim'], 'per': case['period'], 'window': case['w'],
                   'classes': [list(c) for c in setting.classes], 'base': [setting.basis[c][0] for c in setting.classes],
                   'Q': [[[str(x) for x in row] for row in Q_c] for Q_c in Q], 'margin': margin}
    os.makedirs(CERTS, exist_ok=True)
    with open(os.path.join(CERTS, 'step_' + name + '.json'), 'w') as f:
        json.dump(certificate, f)


certify('2d')
