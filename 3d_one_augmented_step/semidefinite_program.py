# The 10 certificates of Theorem 8.3 : SDP and exact stage. Needs numpy, scipy, networkx, cvxpy (Clarabel).
# About 30 s and 1.5 GB each. Writes exact_sos_certificates/level<j>.json.gz (Lambda_j M - A at the exact parameters of the level j) and
# exact_sos_certificates/box<i><k>.json.gz (Bernstein coefficient (i, k) of P on the box B_4), with the exact local matrices Q_c (Fractions as strings).
import os
import sys
import json
import gzip
import time
import itertools
import numpy as np
import scipy as sc
import cvxpy as cp
from math import comb
from fractions import Fraction
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'preconditioner'))
from scheme3d import factorise_torus_3D, combine_edges, P_edges, levels_3D

CERTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exact_sos_certificates')


# ---- the matrices : the constants Lambda_j, P = Lambda M - A at the levels 0..3, and the Bernstein coefficients of
# P(r_f, r_b) = (12 r_f + 10)(Lambda M - A) on the box B_4 (Theorem 8.3)
n_loc = 8
scale = Fraction(1)      # no factor on the kept fill of the third substep (the step of Theorem 8.1 has 4/3)
# Lambda_j, certified at the exact parameters of the levels j = 0..3
Lambda_levels = {0: Fraction(3357, 1000), 1: Fraction(27195, 10000), 2: Fraction(2669, 1000), 3: Fraction(26688, 10000)}
# Lambda_j for every j >= 4, certified on the box B_4 = [r_f-, r_f+] x [r_b-, r_b+], which contains the parameters of the level 4
Lambda_box = Fraction(26688, 10000)
box = (Fraction(27691, 100000), Fraction(27697, 100000), Fraction(8251, 100000), Fraction(8254, 100000))


def level_matrix(j, Lambda):
    # P = Lambda M - A at the exact parameters of the level j
    rf, rb, a = levels_3D(scale, j)[j]
    A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale)
    return P_edges(A, D, Lambda)


def P_matrix(Lambda, rf, rb):
    # P(r_f, r_b) = (12 r_f + 10)(Lambda M - A) of the proof of Theorem 8.3
    A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale)
    return combine_edges([(12 * Fraction(rf) + 10, P_edges(A, D, Lambda))])


def lagrange_coeffs(nodes, i):
    # monomial coefficients of the Lagrange basis polynomial i
    coeffs = [Fraction(1)]
    for j in range(len(nodes)):
        if j == i:
            continue
        den = nodes[i] - nodes[j]
        new = [Fraction(0) for k in range(len(coeffs) + 1)]
        for d in range(len(coeffs)):
            new[d+1] += coeffs[d] / den
            new[d] += -nodes[j] * coeffs[d] / den
        coeffs = new
    return coeffs


def monomial_matrices(Lambda):
    # P_ik with P(r_f, r_b) = sum P_ik r_f^i r_b^k, by interpolation at 3 x 2 points, then checked at two more points
    rfs = [Fraction(0), Fraction(1), Fraction(2)]
    rbs = [Fraction(0), Fraction(1)]
    values = {}
    for a in range(3):
        for b in range(2):
            values[(a, b)] = P_matrix(Lambda, rfs[a], rbs[b])
    P_ik = {}
    for i in range(3):
        for k in range(2):
            terms = []
            for a in range(3):
                for b in range(2):
                    terms.append((lagrange_coeffs(rfs, a)[i] * lagrange_coeffs(rbs, b)[k], values[(a, b)]))
            P_ik[(i, k)] = combine_edges(terms)

    for (rf, rb) in [(Fraction(3, 10), Fraction(1, 10)), (Fraction(151, 500), Fraction(499, 5000))]:
        terms = []
        for i in range(3):
            for k in range(2):
                terms.append((rf**i * rb**k, P_ik[(i, k)]))
        if P_matrix(Lambda, rf, rb) != combine_edges(terms):
            print("P is not a polynomial of degree (2, 1)")
            sys.exit(1)
    return P_ik


def bernstein_matrices(P_ik, f0, f1, b0, b1):
    # coefficients B[(i, k)] of the tensor Bernstein expansion on [f0, f1] x [b0, b1] (degrees 2, 1) of sum P_ik r_f^i r_b^k
    wf = f1 - f0
    wb = b1 - b0
    shifted = {}
    for i in range(3):
        for k in range(2):
            for i2 in range(i+1):
                for k2 in range(k+1):
                    x = comb(i, i2) * f0**(i - i2) * wf**i2 * comb(k, k2) * b0**(k - k2) * wb**k2
                    shifted.setdefault((i2, k2), []).append((x, P_ik[(i, k)]))
    for key in shifted:
        shifted[key] = combine_edges(shifted[key])

    B = {}
    for i in range(3):
        for k in range(2):
            terms = []
            for i2 in range(i+1):
                for k2 in range(k+1):
                    terms.append((Fraction(comb(i, i2), comb(2, i2)) * Fraction(comb(k, k2), comb(1, k2)), shifted[(i2, k2)]))
            B[(i, k)] = combine_edges(terms)
    return B


box_matrices = {}


def box_matrix(i, k):
    # the Bernstein coefficient (i, k) of P on the box, with Lambda = Lambda_box
    if len(box_matrices) == 0:
        box_matrices.update(bernstein_matrices(monomial_matrices(Lambda_box), *box))
    return box_matrices[(i, k)]


# ---- the semidefinite program
# Local sums of squares (Lemma 6.1) for a 3D matrix P that vanishes beyond a distance R, periodic with respect to (4Z)^3, with zero row sums (kernel = constants).
# P = sum_a tau^a Q_[a] (B.1), a in Z^3, Q_c = Phi^T H_c Phi (window w^3, base point = corner of the window), H_c >= t I.
# The SDP (B.5) maximises the margin t. Equations : for every class u (64) and offset o > 0 (lexicographic), sum_p Q_[u-p][p, p+o] = P(u, u+o);
# the equations of the offset 0 follow from the zero row sums of P and of the Q_c.
period = 4
classes_3D = list(itertools.product(range(period), repeat=3))
class_idx = {}
for c in range(len(classes_3D)):
    class_idx[classes_3D[c]] = c


def edge_key(u, v):
    if u < v:
        return (u, v)
    return (v, u)


def matrix_entries(edges, n_loc=8):
    # P(u, o) for u in the 64 classes and o != 0 in [-R, R]^3 : P(u, u+o) = -(weight of the edge u, u+o); checks the periodicity and the distance R beyond which P vanishes
    R = 0
    for (u, v), w in edges.items():
        for axis in range(3):
            R = max(R, abs(((v[axis] - u[axis] + n_loc//2) % n_loc) - n_loc//2))
    for gamma in itertools.product((0, 4), repeat=3):
        for (u, v), w in edges.items():
            u2 = tuple((u[axis] + gamma[axis]) % n_loc for axis in range(3))
            v2 = tuple((v[axis] + gamma[axis]) % n_loc for axis in range(3))
            if edges.get(edge_key(u2, v2), 0) != w:
                print("the matrix is not periodic for", gamma)
                sys.exit(1)

    P = {}
    for c in classes_3D:
        for o in itertools.product(range(-R, R+1), repeat=3):
            if o == (0, 0, 0):
                continue
            v = tuple((c[axis] + o[axis]) % n_loc for axis in range(3))
            P[(c, o)] = -edges.get(edge_key(c, v), Fraction(0))
    return P, R


def get_window(w):
    window = list(itertools.product(range(w), repeat=3))
    window_idx = {}
    for k in range(len(window)):
        window_idx[window[k]] = k
    # base point = index 0 = (0, 0, 0)
    S = list(range(1, len(window)))
    return window, window_idx, S


def pair_sum_equations(P, R, w):
    # rows = dicts {variable : integer coefficient}; the variables are the upper triangular entries of the 64 matrices H_c (size n_S = w^3 - 1)
    window, window_idx, S = get_window(w)
    n_S = len(S)
    pairs = [(a, b) for a in range(n_S) for b in range(a, n_S)]
    pair_idx = {}
    for k in range(len(pairs)):
        pair_idx[pairs[k]] = k
    n_pairs = len(pairs)

    def Q_entry(i, j):
        # entry (i, j) of Q = Phi^T H Phi as a combination of the entries of H (row 0 = base point)
        out = {}

        def add(a, b, x):
            k = pair_idx[(min(a, b), max(a, b))]
            out[k] = out.get(k, 0) + x

        if i != 0 and j != 0:
            add(i-1, j-1, 1)
        elif i == 0 and j != 0:
            for s in range(n_S):
                add(s, j-1, -1)
        elif j == 0 and i != 0:
            for s in range(n_S):
                add(i-1, s, -1)
        else:
            for s in range(n_S):
                for s2 in range(n_S):
                    add(s, s2, 1)
        return out

    Q_entries = {}
    rows = []
    rhs = []
    offsets = []
    for o in itertools.product(range(-R, R+1), repeat=3):
        if o != (0, 0, 0) and o > (0, 0, 0):
            offsets.append(o)
    for u in classes_3D:
        for o in offsets:
            row = {}
            for p in window:
                q = tuple(p[axis] + o[axis] for axis in range(3))
                if q not in window_idx:
                    continue
                ci = class_idx[tuple((u[axis] - p[axis]) % period for axis in range(3))]
                pq = (window_idx[p], window_idx[q])
                if pq not in Q_entries:
                    Q_entries[pq] = Q_entry(pq[0], pq[1])
                for k, x in Q_entries[pq].items():
                    variable = ci * n_pairs + k
                    row[variable] = row.get(variable, 0) + x
            non_zero = {}
            for variable, x in row.items():
                if x != 0:
                    non_zero[variable] = x
            rows.append(non_zero)
            rhs.append(P[(u, o)])
    return rows, rhs, n_pairs, pairs, n_S


def solve_sdp(edges, w=3):
    P, R = matrix_entries(edges)
    rows, rhs, n_pairs, pairs, n_S = pair_sum_equations(P, R, w)
    n_classes = len(classes_3D)
    nbr_var = n_classes * n_pairs
    print("  w =", w, ": P vanishes beyond distance", R, ",", len(rows), "equations,", nbr_var, "unknowns")

    r_idx = []
    c_idx = []
    values = []
    for i in range(len(rows)):
        for k, x in rows[i].items():
            r_idx.append(i)
            c_idx.append(k)
            values.append(float(x))
    C = sc.sparse.csr_matrix((values, (r_idx, c_idx)), shape=(len(rows), nbr_var))
    b = np.array([float(x) for x in rhs])

    h = cp.Variable(nbr_var)
    t = cp.Variable()
    constraints = [C @ h == b]
    for ci in range(n_classes):
        r_idx = []
        c_idx = []
        values = []
        for k in range(n_pairs):
            a, a2 = pairs[k]
            r_idx.append(a * n_S + a2)
            c_idx.append(ci * n_pairs + k)
            values.append(1.0)
            if a != a2:
                r_idx.append(a2 * n_S + a)
                c_idx.append(ci * n_pairs + k)
                values.append(1.0)
        to_matrix = sc.sparse.csr_matrix((values, (r_idx, c_idx)), shape=(n_S * n_S, nbr_var))
        constraints.append(cp.reshape(to_matrix @ h, (n_S, n_S), order='C') - t * np.eye(n_S) >> 0)
    problem = cp.Problem(cp.Maximize(t), constraints)
    problem.solve(solver=cp.CLARABEL)
    print("  SDP", problem.status, ", margin", t.value)

    margin = None
    if t.value is not None:
        margin = float(t.value)
    h_num = None
    if h.value is not None:
        h_num = h.value.copy()
    return problem.status, margin, h_num, (pairs, n_S, w, R)


# ---- the exact stage
# Exact stage of the 3D local certificate of a matrix whose kernel is the constants.
# H~ = dyadic rounding of the SDP solution. The residual of each pair equation (u, o), o > 0, is fixed by ONE edge perturbation
# delta (e_p - e_q)(e_p - e_q)^T of one local matrix (row sums stay 0, it changes only that equation; the equations of the offset 0 follow from
# the zero row sums). The local matrices Q_c (27x27) are checked by an exact LDL^T of the 26x26 block Q_c[S,S] (kernel = constants, so
# Q_c >= 0 if Q_c[S,S] > 0). No linear solve is needed, unlike the 2D certificates whose kernel contains the affine functions.
BITS = 40


def ldl_positive(M):
    n = len(M)
    A = [row[:] for row in M]
    pivots = []
    for k in range(n):
        d = A[k][k]
        if d <= 0:
            return False, d
        pivots.append(d)
        for i in range(k+1, n):
            if A[i][k] != 0:
                f = A[i][k] / d
                for j in range(k+1, n):
                    A[i][j] -= f * A[k][j]
    return True, min(pivots)


def make_exact(edges, h_num, meta):
    t0 = time.time()
    pairs, n_S, w, R = meta
    P, R_check = matrix_entries(edges)
    rows, rhs, n_pairs, pairs_check, n_S_check = pair_sum_equations(P, R, w)
    if R_check != R or pairs_check != pairs:
        print("the equations are not those of the SDP")
        sys.exit(1)
    window, window_idx, S = get_window(w)
    n_classes = len(classes_3D)

    h_tilde = [Fraction(round(float(x) * 2**BITS), 2**BITS) for x in h_num]
    residual = []
    for i in range(len(rows)):
        residual.append(rhs[i] - sum(x * h_tilde[k] for k, x in rows[i].items()))
    print("  residual after rounding to 2^-" + str(BITS), ":", max(abs(float(x)) for x in residual), "[{:.0f}s]".format(time.time() - t0))

    # Q_c = Phi^T H~_c Phi : H~_c on the points of S, and the base point (index 0) makes the row sums zero
    n_window = len(window)
    Q = []
    for ci in range(n_classes):
        H = [[Fraction(0) for j in range(n_S)] for i in range(n_S)]
        for k in range(n_pairs):
            a, a2 = pairs[k]
            H[a][a2] = h_tilde[ci * n_pairs + k]
            H[a2][a] = H[a][a2]
        Q_c = [[Fraction(0) for j in range(n_window)] for i in range(n_window)]
        for a in range(n_S):
            for a2 in range(n_S):
                Q_c[a+1][a2+1] = H[a][a2]
        for j in range(1, n_window):
            column_sum = sum(H[s][j-1] for s in range(n_S))
            Q_c[0][j] = -column_sum
            Q_c[j][0] = -column_sum
        Q_c[0][0] = sum(H[a][a2] for a in range(n_S) for a2 in range(n_S))
        Q.append(Q_c)

    # one edge perturbation per equation, in the class that has been perturbed the least
    load = [Fraction(0) for c in range(n_classes)]
    offsets = []
    for o in itertools.product(range(-R, R+1), repeat=3):
        if o != (0, 0, 0) and o > (0, 0, 0):
            offsets.append(o)
    equation = 0
    for u in classes_3D:
        for o in offsets:
            r = residual[equation]
            equation += 1
            if r == 0:
                continue
            best = None
            for p in window:
                q = tuple(p[axis] + o[axis] for axis in range(3))
                if q not in window_idx:
                    continue
                ci = class_idx[tuple((u[axis] - p[axis]) % period for axis in range(3))]
                if best is None or load[ci] < best[0]:
                    best = (load[ci], ci, window_idx[p], window_idx[q])
            l, ci, ip, iq = best
            delta = -r
            Q[ci][ip][ip] += delta
            Q[ci][iq][iq] += delta
            Q[ci][ip][iq] -= delta
            Q[ci][iq][ip] -= delta
            load[ci] += abs(delta)

    # all the equations, offset 0 included
    def P_full(u, o):
        if o == (0, 0, 0):
            total = Fraction(0)
            for o2 in itertools.product(range(-R, R+1), repeat=3):
                if o2 != (0, 0, 0):
                    total -= P[(u, o2)]
            return total
        return P[(u, o)]

    nbr_wrong = 0
    for u in classes_3D:
        for o in itertools.product(range(-R, R+1), repeat=3):
            total = Fraction(0)
            for p in window:
                q = tuple(p[axis] + o[axis] for axis in range(3))
                if q in window_idx:
                    total += Q[class_idx[tuple((u[axis] - p[axis]) % period for axis in range(3))]][window_idx[p]][window_idx[q]]
            if total != P_full(u, o):
                nbr_wrong += 1
    if nbr_wrong > 0:
        print(" ", nbr_wrong, "equations violated")
        sys.exit(1)
    print("  all the 64 x", (2*R+1)**3, "equations hold exactly [{:.0f}s]".format(time.time() - t0))

    pivot_min = None
    for ci in range(n_classes):
        for i in range(n_window):
            if sum(Q[ci][i]) != 0:
                print("class", classes_3D[ci], ": the row sums are not zero")
                sys.exit(1)
        ok, p = ldl_positive([row[1:] for row in Q[ci][1:]])
        if not ok:
            print("class", classes_3D[ci], ": H_c = Q_c[S,S] is not positive definite")
            sys.exit(1)
        if pivot_min is None or p < pivot_min:
            pivot_min = p
    print("  exact LDL^T : the 64 blocks H_c = Q_c[S,S] are positive definite, smallest pivot", float(pivot_min), ", largest load", float(max(load)), "[{:.0f}s]".format(time.time() - t0))
    return Q


# ---- the 10 certificates


def certify(name, edges, Lambda, meta):
    t0 = time.time()
    print(name, ": Lambda =", Lambda, ",", len(edges), "edges")
    status, margin, h_num, sdp_meta = solve_sdp(edges, 3)
    if status != 'optimal' or margin is None or margin <= 0:
        print("  SDP failed :", status, margin)
        sys.exit(1)
    Q = make_exact(edges, h_num, sdp_meta)

    certificate = dict(meta)
    certificate['Lambda'] = str(Lambda)
    certificate['margin'] = margin
    certificate['Q'] = [[[str(x) for x in row] for row in Q_c] for Q_c in Q]
    os.makedirs(CERTS, exist_ok=True)
    with gzip.open(os.path.join(CERTS, name + '.json.gz'), 'wt') as f:
        json.dump(certificate, f)
    print("  done", name, ": margin", margin, "[{:.0f}s]".format(time.time() - t0))


for j in range(4):
    certify('level' + str(j), level_matrix(j, Lambda_levels[j]), Lambda_levels[j], {'kind': 'level', 'j': j})
for i in range(3):
    for k in range(2):
        certify('box' + str(i) + str(k), box_matrix(i, k), Lambda_box, {'kind': 'box', 'i': i, 'k': k})
