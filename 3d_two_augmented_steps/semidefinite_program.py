# The 19 certificates of two augmented steps in 3D : SDP and exact stage, as for one augmented step. Needs numpy, scipy, networkx, scs.
# Writes exact_sos_certificates/level<j>.json.gz (Lambda_j M_2 - A at the exact parameters of the level j) and
# exact_sos_certificates/box<i><k>.json.gz (Bernstein coefficient (i, k) of P on the box B_4), with the exact local matrices Q_c (Fractions as strings).
# P has 512 classes and windows 5x5x5 (blocks H_c of size 124). The SDP uses the 48 symmetries of the cube (35 local matrices, 4680 equations instead
# of 186368), is solved by SCS, and starts each certificate from the solution of the previous one. About 70 min and 2.2 GB for the 19 certificates.
import os
import sys
import json
import gzip
import time
import itertools
import numpy as np
import scipy as sc
import scs
from math import comb
from fractions import Fraction
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'preconditioner'))
from scheme3d import factorise_torus_3D, combine_edges, P_edges, levels_3D

CERTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exact_sos_certificates')
EPS = 1e-9
MAX_ITERS = 100000


# ---- the matrices : the constants Lambda_j, P = Lambda M_2 - A at the levels 0..3, and the Bernstein coefficients of
# P(r_f, r_b) = (12 r_f + 10)^2 (12 d_f' + 10 a')(Lambda M_2 - A) on the box B_4
n_loc = 16
nbr_steps = 2
scale = Fraction(1)      # no factor on the kept fill of the third substep (the step of Theorem 8.1 has 4/3)
deg_f = 4
deg_b = 2
# Lambda_j of two augmented steps, at the exact parameters of the levels j = 0..3 (E_j/E_{j+2} = 9.12731, 7.25646, 7.12002, 7.11962, Lemma C.1)
Lambda_levels = {0: Fraction(9128, 1000), 1: Fraction(7257, 1000), 2: Fraction(71215, 10000), 3: Fraction(71215, 10000)}
# Lambda_j for every j >= 4, on the box B_4 = [r_f-, r_f+] x [r_b-, r_b+] of Theorem 8.3, which contains the parameters of the level 4
Lambda_box = Fraction(71215, 10000)
box = (Fraction(27691, 100000), Fraction(27697, 100000), Fraction(8251, 100000), Fraction(8254, 100000))


def level_matrix(j, Lambda):
    # P = Lambda M_2 - A at the exact parameters of the level j
    rf, rb, a = levels_3D(scale, j)[j]
    A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale, nbr_steps=nbr_steps)
    return P_edges(A, D, Lambda)


def denominator(rf, rb):
    # (12 r_f + 10)^2 (12 d_f' + 10 a'), with the weights a', d_f' of G_{j+1} of Proposition 8.2 in units of a_j
    rf = Fraction(rf)
    rb = Fraction(rb)
    w0 = rf + Fraction(1, 3)
    deg2 = 4 * w0 + 2
    w3 = 3 * w0 / deg2 + rb
    a_next = Fraction(1, 6) + 4 * w0**2 / deg2 + scale * w3 / 2
    df_next = w0**2 / deg2 + scale * w3 / 4
    return (12 * rf + 10)**2 * (12 * df_next + 10 * a_next)


def P_matrix(Lambda, rf, rb):
    # P(r_f, r_b) = (12 r_f + 10)^2 (12 d_f' + 10 a') (Lambda M_2 - A)
    A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale, nbr_steps=nbr_steps)
    return combine_edges([(denominator(rf, rb), P_edges(A, D, Lambda))])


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
    # P_ik with P(r_f, r_b) = sum P_ik r_f^i r_b^k, by interpolation at 5 x 3 points, then checked at two more points
    rfs = [Fraction(i) for i in range(deg_f+1)]
    rbs = [Fraction(k) for k in range(deg_b+1)]
    values = {}
    for a in range(deg_f+1):
        for b in range(deg_b+1):
            values[(a, b)] = P_matrix(Lambda, rfs[a], rbs[b])
    P_ik = {}
    for i in range(deg_f+1):
        for k in range(deg_b+1):
            terms = []
            for a in range(deg_f+1):
                for b in range(deg_b+1):
                    terms.append((lagrange_coeffs(rfs, a)[i] * lagrange_coeffs(rbs, b)[k], values[(a, b)]))
            P_ik[(i, k)] = combine_edges(terms)

    for (rf, rb) in [(Fraction(3, 10), Fraction(1, 10)), (Fraction(151, 500), Fraction(499, 5000))]:
        terms = []
        for i in range(deg_f+1):
            for k in range(deg_b+1):
                terms.append((rf**i * rb**k, P_ik[(i, k)]))
        if P_matrix(Lambda, rf, rb) != combine_edges(terms):
            print("P is not a polynomial of degree (4, 2)")
            sys.exit(1)
    return P_ik


def bernstein_matrices(P_ik, f0, f1, b0, b1):
    # coefficients B[(i, k)] of the tensor Bernstein expansion on [f0, f1] x [b0, b1] (degrees 4, 2) of sum P_ik r_f^i r_b^k
    wf = f1 - f0
    wb = b1 - b0
    shifted = {}
    for i in range(deg_f+1):
        for k in range(deg_b+1):
            for i2 in range(i+1):
                for k2 in range(k+1):
                    x = comb(i, i2) * f0**(i - i2) * wf**i2 * comb(k, k2) * b0**(k - k2) * wb**k2
                    shifted.setdefault((i2, k2), []).append((x, P_ik[(i, k)]))
    for key in shifted:
        shifted[key] = combine_edges(shifted[key])

    B = {}
    for i in range(deg_f+1):
        for k in range(deg_b+1):
            terms = []
            for i2 in range(i+1):
                for k2 in range(k+1):
                    terms.append((Fraction(comb(i, i2), comb(deg_f, i2)) * Fraction(comb(k, k2), comb(deg_b, k2)), shifted[(i2, k2)]))
            B[(i, k)] = combine_edges(terms)
    return B


box_matrices = {}


def box_matrix(i, k):
    # the Bernstein coefficient (i, k) of P on the box, with Lambda = Lambda_box
    if len(box_matrices) == 0:
        box_matrices.update(bernstein_matrices(monomial_matrices(Lambda_box), *box))
    return box_matrices[(i, k)]


# ---- the local sums of squares
# Local sums of squares (Lemma 6.1) for a 3D matrix P that vanishes beyond the distance w-1, periodic with respect to (8Z)^3, with zero row sums
# (kernel = constants). P = sum_a tau^a Q_[a] (B.1), a in Z^3, Q_c = Phi^T H_c Phi (window w^3, base point = corner of the window), H_c >= t I.
# The SDP (B.5) maximises the margin t. Equations : for every class u (512) and offset o > 0 (lexicographic), sum_p Q_[u-p][p, p+o] = P(u, u+o);
# the equations of the offset 0 follow from the zero row sums of P and of the Q_c.
period = 8
w = 5
c0 = (w-1)//2
classes_3D = list(itertools.product(range(period), repeat=3))
class_idx = {}
for c in range(len(classes_3D)):
    class_idx[classes_3D[c]] = c
offsets = []
for o in itertools.product(range(-(w-1), w), repeat=3):
    if o > (0, 0, 0):
        offsets.append(o)


def edge_key(u, v):
    if u < v:
        return (u, v)
    return (v, u)


def matrix_entries(edges, n_loc=n_loc):
    # P(u, o) for u in the 512 classes and o != 0 in [-R, R]^3 : P(u, u+o) = -(weight of the edge u, u+o); checks the periodicity and the distance R beyond which P vanishes
    R = 0
    for (u, v), x in edges.items():
        for axis in range(3):
            R = max(R, abs(((v[axis] - u[axis] + n_loc//2) % n_loc) - n_loc//2))
    if R > w-1:
        print("the matrix does not vanish beyond the distance", w-1)
        sys.exit(1)
    for gamma in itertools.product((0, period), repeat=3):
        for (u, v), x in edges.items():
            u2 = tuple((u[axis] + gamma[axis]) % n_loc for axis in range(3))
            v2 = tuple((v[axis] + gamma[axis]) % n_loc for axis in range(3))
            if edges.get(edge_key(u2, v2), 0) != x:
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


def Q_entry(i, j, n_S, pair_idx):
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


# ---- the symmetries
# A symmetry g of the cube that fixes the node 0 permutes the coordinates and changes their signs : g(x)[axis] = signs[axis] * x[perm[axis]].
# It maps the window of the anchor a to the window of the anchor g.a = g(a + c0) - c0, and the point p of W to pi_g(p) = g(p - c0) + c0
# (c0 = centre of W). If P is invariant under g, then Q_[g.a] = Pi_g Q_[a] Pi_g^T is again a solution, and the average over the symmetries is a
# symmetric solution. So the SDP looks for symmetric solutions only : one local matrix Q_r for each orbit of classes (r = its first class), and
# Q_c = average of Pi_h Q_r Pi_h^T over the symmetries h with h.r = c. The equations (u, o) and (g u, g o) are then the same : one equation for each orbit.
def apply_3D(g, x):
    perm, signs = g
    return tuple(signs[axis] * x[perm[axis]] for axis in range(3))


def symmetries_3D(edges):
    # the symmetries g that leave the matrix invariant : (u, v) -> (g u, g v) on the torus
    group = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            g = (perm, signs)
            if is_invariant(edges, g):
                group.append(g)
    return group


def is_invariant(edges, g):
    for (u, v), x in edges.items():
        gu = tuple(y % n_loc for y in apply_3D(g, u))
        gv = tuple(y % n_loc for y in apply_3D(g, v))
        if edges.get(edge_key(gu, gv), 0) != x:
            return False
    return True


def anchor_image(g, a):
    # g.a = g(a + c0) - c0, modulo the period
    x = apply_3D(g, tuple(a[axis] + c0 for axis in range(3)))
    return tuple((x[axis] - c0) % period for axis in range(3))


def window_image(g, p):
    # pi_g(p) = g(p - c0) + c0
    x = apply_3D(g, tuple(p[axis] - c0 for axis in range(3)))
    return tuple(x[axis] + c0 for axis in range(3))


def equation_image(g, u, o):
    # the equation (g u, g o), written with an offset > 0 : the equations (u, o) and (u + o, -o) are the same
    gu = apply_3D(g, u)
    go = apply_3D(g, o)
    if go < (0, 0, 0):
        gu = tuple(gu[axis] + go[axis] for axis in range(3))
        go = tuple(-go[axis] for axis in range(3))
    return (tuple(gu[axis] % period for axis in range(3)), go)


# ---- the semidefinite program
# The program (B.5) for symmetric solutions, given to SCS directly : x = (entries of the H_r, t), maximise t subject to the equations C h = b (zero
# cone) and H_r - t I >= 0 (cone of the positive semidefinite matrices : lower triangle by columns, entries off the diagonal times sqrt(2)).
# The equations depend on P only through b, so SCS keeps its factorisation and starts each certificate from the solution of the previous one
# (warm start). Through cvxpy, with b as a parameter, the same program needs more than 6 GB.
class symmetric_sdp:
    def __init__(self, edges):
        t0 = time.time()
        self.group = symmetries_3D(edges)
        self.window, self.window_idx, S = get_window(w)
        self.n_S = len(S)
        self.pairs = [(a, b) for a in range(self.n_S) for b in range(a, self.n_S)]
        pair_idx = {}
        for k in range(len(self.pairs)):
            pair_idx[self.pairs[k]] = k
        n_pairs = len(self.pairs)

        # orbits of classes : maps[c] = list of (orbit, inverse of pi_h) over the symmetries h with h.r = c
        self.orbits = []
        orbit_of = {}
        for c in classes_3D:
            if c in orbit_of:
                continue
            for g in self.group:
                orbit_of[anchor_image(g, c)] = len(self.orbits)
            self.orbits.append(c)
        self.maps = []
        for c in classes_3D:
            self.maps.append([])
        for ri in range(len(self.orbits)):
            for g in self.group:
                inverse = [0 for k in range(len(self.window))]
                for k in range(len(self.window)):
                    inverse[self.window_idx[window_image(g, self.window[k])]] = k
                self.maps[class_idx[anchor_image(g, self.orbits[ri])]].append((ri, inverse))

        # one equation (u, o) for each orbit of equations : the smallest of its images
        self.equations = []
        for u in classes_3D:
            for o in offsets:
                first = True
                for g in self.group:
                    if equation_image(g, u, o) < (u, o):
                        first = False
                        break
                if first:
                    self.equations.append((u, o))

        # the equations in the entries of the H_r : Q_[u-p][p, p+o] = average of Q_r[pi_h^-1 p, pi_h^-1 (p+o)]
        Q_entries = {}
        r_idx = []
        c_idx = []
        values = []
        for e in range(len(self.equations)):
            u, o = self.equations[e]
            row = {}
            for p in self.window:
                q = tuple(p[axis] + o[axis] for axis in range(3))
                if q not in self.window_idx:
                    continue
                ci = class_idx[tuple((u[axis] - p[axis]) % period for axis in range(3))]
                for ri, inverse in self.maps[ci]:
                    pq = (inverse[self.window_idx[p]], inverse[self.window_idx[q]])
                    if pq not in Q_entries:
                        Q_entries[pq] = Q_entry(pq[0], pq[1], self.n_S, pair_idx)
                    for k, x in Q_entries[pq].items():
                        variable = ri * n_pairs + k
                        row[variable] = row.get(variable, 0) + Fraction(x, len(self.maps[ci]))
            for variable, x in row.items():
                if x != 0:
                    r_idx.append(e)
                    c_idx.append(variable)
                    values.append(float(x))
        self.nbr_var = len(self.orbits) * n_pairs

        # the rows of H_r - t I : s = b - A x = H_r[i, j] - t (i = j) or sqrt(2) H_r[i, j] (i > j), with b = 0
        n_rows = len(self.equations)
        for ri in range(len(self.orbits)):
            for j in range(self.n_S):
                for i in range(j, self.n_S):
                    r_idx.append(n_rows)
                    c_idx.append(ri * n_pairs + pair_idx[(j, i)])
                    if i == j:
                        values.append(-1.0)
                        r_idx.append(n_rows)
                        c_idx.append(self.nbr_var)
                        values.append(1.0)
                    else:
                        values.append(-np.sqrt(2))
                    n_rows += 1
        self.A = sc.sparse.csc_matrix((values, (r_idx, c_idx)), shape=(n_rows, self.nbr_var + 1))
        self.c = np.zeros(self.nbr_var + 1)
        self.c[self.nbr_var] = -1
        self.cone = {'z': len(self.equations), 's': [self.n_S for ri in range(len(self.orbits))]}
        self.solver = None
        print("symmetric SDP :", len(self.group), "symmetries,", len(self.orbits), "orbits of classes,", len(self.equations), "equations (of", len(classes_3D) * len(offsets), "),", self.nbr_var, "unknowns [{:.0f}s]".format(time.time() - t0))


def solve_sdp(sdp, edges):
    # the SDP for the right-hand side of this matrix, from the previous solution; returns h_num for the 512 classes
    for g in sdp.group:
        if not is_invariant(edges, g):
            print("the matrix is not invariant under the symmetry", g)
            sys.exit(1)
    P, R = matrix_entries(edges)
    b = np.zeros(sdp.A.shape[0])
    for e in range(len(sdp.equations)):
        u, o = sdp.equations[e]
        b[e] = float(P.get((u, o), 0))
    if sdp.solver is None:
        sdp.solver = scs.SCS({'A': sdp.A, 'b': b, 'c': sdp.c}, sdp.cone, eps_abs=EPS, eps_rel=EPS, max_iters=MAX_ITERS, verbose=False)
    else:
        sdp.solver.update(b=b)
    solution = sdp.solver.solve()
    info = solution['info']
    margin = float(solution['x'][sdp.nbr_var])
    print("  SDP", info['status'], ", margin", margin, ", SCS iterations", info['iter'], ", solve time {:.0f}s".format(info['solve_time'] / 1000))
    h_value = solution['x'][:sdp.nbr_var]

    # Q_r = Phi^T H_r Phi (base point 0 : zero row sums)
    n_pairs = len(sdp.pairs)
    n_window = len(sdp.window)
    Q_orbits = []
    for ri in range(len(sdp.orbits)):
        H = np.zeros((sdp.n_S, sdp.n_S))
        for k in range(n_pairs):
            a, a2 = sdp.pairs[k]
            H[a, a2] = h_value[ri * n_pairs + k]
            H[a2, a] = H[a, a2]
        Q_r = np.zeros((n_window, n_window))
        Q_r[1:, 1:] = H
        Q_r[0, 1:] = -H.sum(axis=0)
        Q_r[1:, 0] = -H.sum(axis=1)
        Q_r[0, 0] = H.sum()
        Q_orbits.append(Q_r)

    # Q_c = average of the Q_r permuted, Q_c[i, j] = Q_r[pi_h^-1 i, pi_h^-1 j], and h_num = the entries of the blocks H_c = Q_c[S,S]
    h_num = np.zeros(len(classes_3D) * n_pairs)
    for ci in range(len(classes_3D)):
        Q_c = np.zeros((n_window, n_window))
        for ri, inverse in sdp.maps[ci]:
            Q_c += Q_orbits[ri][inverse, :][:, inverse]
        Q_c /= len(sdp.maps[ci])
        for k in range(n_pairs):
            a, a2 = sdp.pairs[k]
            h_num[ci * n_pairs + k] = Q_c[a+1, a2+1]
    return info['status'], margin, h_num


# ---- the exact stage
# Exact stage of the 3D local certificate of a matrix whose kernel is the constants, on the 512 classes.
# H~ = dyadic rounding of the SDP solution. The residual of each pair equation (u, o), o > 0, is fixed by ONE edge perturbation
# delta (e_p - e_q)(e_p - e_q)^T of one local matrix (row sums stay 0, it changes only that equation; the equations of the offset 0 follow from
# the zero row sums). The local matrices Q_c (125x125) are checked on the 124x124 block H_c = Q_c[S,S] (kernel = constants, so
# Q_c >= 0 if H_c > 0) : H_c = L L^T + E with a dyadic L and E diagonally dominant, computed exactly (an exact LDL^T would take 2 min per block).
# No linear solve is needed, unlike the 2D certificates whose kernel contains the affine functions.
BITS = 40


def positive_definite(H):
    # H = L L^T + E, with L = K / 2^50 the Cholesky factor of H - (lambda_min/2) I in floating point rounded to a dyadic lower triangular matrix,
    # and E = H - L L^T computed exactly. If the gap g = min_i (E_ii - sum_{j != i} |E_ij|) is positive, then E >= g I (Gershgorin) and
    # H >= L L^T + g I >= g I : H is positive definite and g is a lower bound on its smallest eigenvalue. The floating point only chooses L.
    n = len(H)
    H_float = np.array([[float(x) for x in row] for row in H])
    lambda_min = np.linalg.eigvalsh(H_float)[0]
    if lambda_min <= 0:
        return False, Fraction(0)
    try:
        L = np.linalg.cholesky(H_float - lambda_min / 2 * np.eye(n))
    except np.linalg.LinAlgError:
        return False, Fraction(0)
    K = [[int(round(L[i, j] * 2**50)) for j in range(i+1)] for i in range(n)]
    gap = None
    for i in range(n):
        off_diagonal = Fraction(0)
        for j in range(n):
            # (K K^T)_ij, K lower triangular
            s = 0
            for k in range(min(i, j) + 1):
                s += K[i][k] * K[j][k]
            E_ij = H[i][j] - Fraction(s, 2**100)
            if i == j:
                diagonal = E_ij
            else:
                off_diagonal += abs(E_ij)
        if gap is None or diagonal - off_diagonal < gap:
            gap = diagonal - off_diagonal
    return gap > 0, gap


def make_exact(edges, h_num):
    t0 = time.time()
    P, R = matrix_entries(edges)
    window, window_idx, S = get_window(w)
    n_S = len(S)
    pairs = [(a, b) for a in range(n_S) for b in range(a, n_S)]
    n_pairs = len(pairs)
    n_classes = len(classes_3D)
    n_window = len(window)

    # Q_c = Phi^T H~_c Phi : H~_c = dyadic rounding on the points of S, and the base point (index 0) makes the row sums zero
    Q = []
    for ci in range(n_classes):
        H = [[Fraction(0) for j in range(n_S)] for i in range(n_S)]
        for k in range(n_pairs):
            a, a2 = pairs[k]
            H[a][a2] = Fraction(round(float(h_num[ci * n_pairs + k]) * 2**BITS), 2**BITS)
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

    # pair sums of the rounded Q_c, and the residual of each equation (u, o), o > 0
    def pair_sum(u, o):
        total = Fraction(0)
        for p in window:
            q = tuple(p[axis] + o[axis] for axis in range(3))
            if q in window_idx:
                total += Q[class_idx[tuple((u[axis] - p[axis]) % period for axis in range(3))]][window_idx[p]][window_idx[q]]
        return total

    residual = []
    for u in classes_3D:
        for o in offsets:
            residual.append(P.get((u, o), Fraction(0)) - pair_sum(u, o))
    print("  residual after rounding to 2^-" + str(BITS), ":", max(abs(float(x)) for x in residual), "[{:.0f}s]".format(time.time() - t0))

    # one edge perturbation per equation, in the class that has been perturbed the least
    load = [Fraction(0) for c in range(n_classes)]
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
        return P.get((u, o), Fraction(0))

    nbr_wrong = 0
    for u in classes_3D:
        for o in itertools.product(range(-(w-1), w), repeat=3):
            if pair_sum(u, o) != P_full(u, o):
                nbr_wrong += 1
    if nbr_wrong > 0:
        print(" ", nbr_wrong, "equations violated")
        sys.exit(1)
    print("  all the", n_classes, "x", (2*w-1)**3, "equations hold exactly [{:.0f}s]".format(time.time() - t0))

    gap_min = None
    for ci in range(n_classes):
        for i in range(n_window):
            if sum(Q[ci][i]) != 0:
                print("class", classes_3D[ci], ": the row sums are not zero")
                sys.exit(1)
        ok, gap = positive_definite([row[1:] for row in Q[ci][1:]])
        if not ok:
            print("class", classes_3D[ci], ": H_c = Q_c[S,S] is not positive definite")
            sys.exit(1)
        if gap_min is None or gap < gap_min:
            gap_min = gap
    print("  H_c = L L^T + E, E diagonally dominant : the", n_classes, "blocks H_c = Q_c[S,S] are positive definite, smallest eigenvalue >=", float(gap_min), ", largest load", float(max(load)), "[{:.0f}s]".format(time.time() - t0))
    return Q


# ---- the 19 certificates


def certify(name, edges, Lambda, meta, sdp):
    t0 = time.time()
    print(name, ": Lambda =", Lambda, ",", len(edges), "edges")
    status, margin, h_num = solve_sdp(sdp, edges)
    # 'solved_inaccurate' : SCS stopped at MAX_ITERS; the exact stage decides
    if status not in ['solved', 'solved_inaccurate'] or not margin > 0:
        print("  SDP failed :", status, margin)
        sys.exit(1)
    Q = make_exact(edges, h_num)

    certificate = dict(meta)
    certificate['Lambda'] = str(Lambda)
    certificate['margin'] = margin
    certificate['Q'] = [[[str(x) for x in row] for row in Q_c] for Q_c in Q]
    os.makedirs(CERTS, exist_ok=True)
    with gzip.open(os.path.join(CERTS, name + '.json.gz'), 'wt') as f:
        json.dump(certificate, f)
    print("  done", name, ": margin", margin, "[{:.0f}s]".format(time.time() - t0))


# the box first (its 15 matrices are almost equal), then the levels 3, 2, 1, 0 : each SDP starts from the solution of the previous one
sdp = symmetric_sdp(box_matrix(0, 0))
for i in range(deg_f+1):
    for k in range(deg_b+1):
        certify('box' + str(i) + str(k), box_matrix(i, k), Lambda_box, {'kind': 'box', 'i': i, 'k': k}, sdp)
for j in [3, 2, 1, 0]:
    certify('level' + str(j), level_matrix(j, Lambda_levels[j]), Lambda_levels[j], {'kind': 'level', 'j': j}, sdp)
