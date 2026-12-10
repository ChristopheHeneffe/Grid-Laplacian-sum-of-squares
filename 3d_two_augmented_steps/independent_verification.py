# Independent exact verification of two augmented steps in 3D, as for one augmented step (Theorem 8.3). Fractions (numpy for two checks), about 10 min per certificate.
# It does not use semidefinite_program.py or cvxpy. For every certificate it rebuilds the matrix P from the exact construction and checks
#   (1) P vanishes beyond distance 4 and is periodic for the translations (8,0,0), (0,8,0), (0,0,8)
#   (2) every local matrix Q_c (125x125) is symmetric, has zero row sums, and its block H_c = Q_c[S,S] is positive definite (H_c = L L^T + E, E exact)
#   (3) the pair sums (B.4) : sum_{p in W, p+o in W} Q_[u-p][p, p+o] = P(u, u+o) for the 4096 nodes u of the torus and the 729 offsets o in
#       [-4,4]^3, i.e. P = sum_a tau^a Q_[a] (B.1) >= 0
# and : the formulas of Proposition 8.2 applied twice = the construction; the box contains the parameters of the level 4 and is invariant under the recursion;
# P is a polynomial of degree (4,2) and equals its Bernstein combination at random points of the box; the weights of D are positive and no removed edge
# touches N1 (M_2 <= L_Gj and lambda_min = 1); L_Gj - M_2 = L_D against the Cholesky columns of the construction.
import os
import sys
import json
import gzip
import math
import random
import itertools
import numpy as np
from math import comb
from fractions import Fraction
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'preconditioner'))
from scheme3d import factorise_torus_3D, combine_edges, P_edges, levels_3D, coarse_weights_3D, preconditioner_torus_3D, myLaplacian

HERE = os.path.dirname(os.path.abspath(__file__))
period = 8
classes_3D = list(itertools.product(range(period), repeat=3))
class_idx = {}
for c in range(len(classes_3D)):
    class_idx[classes_3D[c]] = c
window = list(itertools.product(range(5), repeat=3))
window_idx = {}
for k in range(len(window)):
    window_idx[window[k]] = k
offsets = list(itertools.product(range(-4, 5), repeat=3))


# The certified constants, the matrices at the levels 0..3 and on the box, their tensor Bernstein
# coefficients, and the invariance of the box under the recursion of Proposition 8.2 (exact interval arithmetic), as for one augmented step.
# P(r_f, r_b) = (12 r_f + 10)^2 (12 d_f' + 10 a')(Lambda M_2 - A) is a polynomial of degree <= 4 in r_f and <= 2 in r_b (12 r_f + 10 and 12 d_f' + 10 a'
# are the denominators 3 deg_2 of the two augmented steps, with the weights d_f', a' of G_{j+1} in units of a_j), checked exactly at extra points.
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
box_start = 4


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


def check_bernstein(P_ik, B, points):
    f0, f1, b0, b1 = box
    for (rf, rb) in points:
        mu_f = (rf - f0) / (f1 - f0)
        mu_b = (rb - b0) / (b1 - b0)
        terms_P = []
        terms_B = []
        for i in range(deg_f+1):
            for k in range(deg_b+1):
                terms_P.append((rf**i * rb**k, P_ik[(i, k)]))
                bernstein = comb(deg_f, i) * mu_f**i * (1 - mu_f)**(deg_f - i) * comb(deg_b, k) * mu_b**k * (1 - mu_b)**(deg_b - k)
                terms_B.append((bernstein, B[(i, k)]))
        if combine_edges(terms_P) != combine_edges(terms_B):
            return False
    return True


# exact interval arithmetic for one step of the recursion
class interval:
    def __init__(self, lo, hi=None):
        self.lo = Fraction(lo)
        if hi is None:
            self.hi = Fraction(lo)
        else:
            self.hi = Fraction(hi)

    def __add__(self, other):
        if not isinstance(other, interval):
            other = interval(other)
        return interval(self.lo + other.lo, self.hi + other.hi)

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        if not isinstance(other, interval):
            other = interval(other)
        products = [self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi]
        return interval(min(products), max(products))

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        # only used with positive denominators, checked in box_invariant
        if not isinstance(other, interval):
            other = interval(other)
        return self * interval(1 / other.hi, 1 / other.lo)


def box_invariant(N=5):
    # True if the recursion maps the box into itself : union of the interval images of an N x N subdivision
    f0, f1, b0, b1 = box
    for i in range(N):
        for k in range(N):
            rf = interval(f0 + (f1 - f0) * i / N, f0 + (f1 - f0) * (i+1) / N)
            rb = interval(b0 + (b1 - b0) * k / N, b0 + (b1 - b0) * (k+1) / N)
            w0 = rf + Fraction(1, 3)
            deg2 = 4 * w0 + 2
            if deg2.lo <= 0:
                return False
            w3 = 3 * w0 / deg2 + rb
            face_fill = w0 * w0 / deg2
            a_next = Fraction(1, 6) + 4 * face_fill + scale * w3 * Fraction(1, 2)
            if a_next.lo <= 0:
                return False
            rf_next = (face_fill + scale * w3 * Fraction(1, 4)) / a_next
            rb_next = (scale * w3 * Fraction(1, 8)) / a_next
            if rf_next.lo < f0 or rf_next.hi > f1 or rb_next.lo < b0 or rb_next.hi > b1:
                return False
    return True


def check(ok, message):
    if ok:
        print("  ok :", message)
    else:
        print("  FAILED :", message)
        sys.exit(1)


def edge_key(u, v):
    if u < v:
        return (u, v)
    return (v, u)


def matrix_entries(edges, name):
    R = 0
    for (u, v) in edges:
        for axis in range(3):
            R = max(R, abs(((v[axis] - u[axis] + n_loc//2) % n_loc) - n_loc//2))
    periodic = True
    for gamma in [(8, 0, 0), (0, 8, 0), (0, 0, 8)]:
        for (u, v), w in edges.items():
            u2 = tuple((u[axis] + gamma[axis]) % n_loc for axis in range(3))
            v2 = tuple((v[axis] + gamma[axis]) % n_loc for axis in range(3))
            if edges.get(edge_key(u2, v2), 0) != w:
                periodic = False
    check(R <= 4 and periodic, name + " : P vanishes beyond distance " + str(R) + " <= 4 and is periodic for (8,0,0), (0,8,0), (0,0,8)")

    P = {}
    for u in itertools.product(range(n_loc), repeat=3):
        total = Fraction(0)
        for o in offsets:
            if o == (0, 0, 0):
                continue
            v = tuple((u[axis] + o[axis]) % n_loc for axis in range(3))
            w = edges.get(edge_key(u, v), Fraction(0))
            P[(u, o)] = -w
            total += w
        P[(u, (0, 0, 0))] = total
    return P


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


def verify_certificate(name, meta, Lambda, edges):
    with gzip.open(os.path.join(HERE, 'exact_sos_certificates', name + '.json.gz'), 'rt') as f:
        certificate = json.load(f)
    same = Fraction(certificate['Lambda']) == Lambda
    for key, value in meta.items():
        if certificate[key] != value:
            same = False
    check(same, name + " : the certificate is the one of this matrix")
    Q = [[[Fraction(x) for x in row] for row in Q_c] for Q_c in certificate['Q']]
    P = matrix_entries(edges, name)

    ok = True
    gap_min = None
    for Q_c in Q:
        for i in range(len(window)):
            if sum(Q_c[i]) != 0:
                ok = False
            for j in range(len(window)):
                if Q_c[i][j] != Q_c[j][i]:
                    ok = False
        positive, gap = positive_definite([row[1:] for row in Q_c[1:]])
        if not positive:
            ok = False
        if gap_min is None or gap < gap_min:
            gap_min = gap
    check(ok, name + " : every Q_c is symmetric, has zero row sums, and its block H_c = Q_c[S,S] is positive definite (H_c = L L^T + E, E diagonally dominant, lambda_min(H_c) >= {:.2e})".format(float(gap_min)))

    # the pair sums (B.4) for every node of the torus and every offset : the pairs (p, p+o) of the window, then the sum
    window_pairs = {}
    for o in offsets:
        window_pairs[o] = []
        for p in window:
            q = tuple(p[axis] + o[axis] for axis in range(3))
            if q in window_idx:
                window_pairs[o].append((p, window_idx[p], window_idx[q]))
    nbr_wrong = 0
    for u in itertools.product(range(n_loc), repeat=3):
        for o in offsets:
            total = Fraction(0)
            for p, i, j in window_pairs[o]:
                total += Q[class_idx[((u[0] - p[0]) % period, (u[1] - p[1]) % period, (u[2] - p[2]) % period)]][i][j]
            if total != P[(u, o)]:
                nbr_wrong += 1
    check(nbr_wrong == 0, name + " : the pair sums (B.4) hold exactly, i.e. P = sum_a tau^a Q_[a], for all " + str(n_loc**3) + " nodes x " + str(len(offsets)) + " offsets (diagonal included)")


def lambda_min_check():
    # M_2 <= L_Gj and lambda_min(L_Gj, M_2) = 1 : D has only positive weights (so L_D >= 0 and M_2 <= L_Gj) and no edge of D touches a node
    # of N1 of the first augmented step, so e_v^T M_2 e_v = e_v^T L_Gj e_v there. Checked at the levels 0..3 and at the 4 corners of the box; for other
    # (r_f, r_b) >= 0 the weights of D are sums of products and quotients of positive weights of G_j, and the rule for the removed edges does not
    # depend on the parameters.
    points = []
    for j in range(4):
        rf, rb, a = levels_3D(scale, j)[j]
        points.append((rf, rb))
    f0, f1, b0, b1 = box
    points += [(f0, b0), (f0, b1), (f1, b0), (f1, b1)]
    positive = True
    away_from_N1 = True
    for rf, rb in points:
        A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale, nbr_steps=nbr_steps)
        for (u, v), w in D.items():
            if w <= 0:
                positive = False
            if sum(c%2 for c in u) == 1 or sum(c%2 for c in v) == 1:
                away_from_N1 = False
    check(positive and away_from_N1, "the weights of D are positive and no removed edge touches N1 (levels 0-3 and the 4 corners of the box) : M_2 <= L_Gj and lambda_min(L_Gj, M_2) = 1")


def family_checks():
    levels = levels_3D(scale, 6)
    ok = True
    for j in range(4):
        # two augmented steps from the level j, in units of a_j
        rf, rb, a = levels[j]
        A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale, nbr_steps=nbr_steps)
        weights = coarse_weights_3D(G, n_loc, 4)
        # G_{j+2} must have the form of G_j : axial edges, face and body diagonals, one weight for each
        if len(weights) != 3:
            ok = False
        for displacement in weights:
            if len(weights[displacement]) != 1:
                ok = False
        if not ok:
            break
        a2 = list(weights[(0, 0, 1)])[0]
        df2 = list(weights[(0, 1, 1)])[0]
        db2 = list(weights[(1, 1, 1)])[0]
        if (df2 / a2, db2 / a2, a * a2) != levels[j+2]:
            ok = False
    check(ok, "the formulas of Proposition 8.2 applied twice are the construction (two augmented steps on the 16^3 torus from the level j, j = 0..3)")

    rf, rb, a = levels_3D(scale, box_start)[box_start]
    f0, f1, b0, b1 = box
    check(f0 <= rf <= f1 and b0 <= rb <= b1 and box_invariant(),
          "the box [{:.5f},{:.5f}]x[{:.5f},{:.5f}] contains the parameters of the level {} and is mapped into itself (5x5 subboxes, interval arithmetic)".format(float(f0), float(f1), float(b0), float(b1), box_start))

    rnd = random.Random(1)
    P_ik = monomial_matrices(Lambda_box)
    B = bernstein_matrices(P_ik, *box)
    points = []
    for k in range(3):
        points.append((f0 + (f1 - f0) * Fraction(rnd.randint(0, 100), 100), b0 + (b1 - b0) * Fraction(rnd.randint(0, 100), 100)))
    check(check_bernstein(P_ik, B, points), "P = (12 r_f+10)^2 (12 d_f'+10 a')(Lambda M_2 - L_Gj) is a polynomial of degree (4,2) and equals its Bernstein combination at random points of the box")


def removed_edges_equal_difference():
    worst = 0
    for (rf, rb) in [(Fraction(0), Fraction(0)), (Fraction(3, 10), Fraction(1, 10)), (Fraction(1, 5), Fraction(1, 20))]:
        A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale, nbr_steps=nbr_steps)
        L_G, M, mapping = preconditioner_torus_3D(n_loc, rf, rb, scale, nbr_steps=nbr_steps)
        L_D = myLaplacian(D, mapping, n_loc**3)
        worst = max(worst, np.abs((L_G - M) - L_D).max())
    check(worst < 1e-12, "L_Gj - M_2 = L_D (removed edges exact, Cholesky columns of the construction in floating point) : largest difference {:.1e}".format(worst))


family_checks()
removed_edges_equal_difference()
lambda_min_check()
for j in range(4):
    verify_certificate('level' + str(j), {'kind': 'level', 'j': j}, Lambda_levels[j], level_matrix(j, Lambda_levels[j]))
    print("  => level", j, ": M_2 <= L_Gj <=", float(Lambda_levels[j]), "M_2")
for i in range(5):
    for k in range(3):
        verify_certificate('box' + str(i) + str(k), {'kind': 'box', 'i': i, 'k': k}, Lambda_box, box_matrix(i, k))
print("  => levels j >=", box_start, "(box, 15 Bernstein coefficients) : M_2 <= L_Gj <=", float(Lambda_box), "M_2")

# pairs of augmented steps from G_0 : the levels 0, 2, 4, ..., and Lambda_2b = Lambda_box for 2b >= 4
constant = max(Lambda_levels[0] / Lambda_box, Lambda_levels[0] * Lambda_levels[2] / Lambda_box**2)
print("\nall checks passed : kappa(L_G0, M_k) <= prod_(b<k/2) Lambda_2b <= {:.4f} * {:.5f}^k for every even k >= 2, exponent log_64({:.5f}) = {:.4f}".format(
    float(constant), math.sqrt(Lambda_box), math.sqrt(Lambda_box), math.log(float(Lambda_box), 64) / 2))
