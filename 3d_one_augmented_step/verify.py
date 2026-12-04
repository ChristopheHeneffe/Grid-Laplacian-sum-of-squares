# Independent exact verification of one augmented step in 3D, Theorem 8.3. Fractions (numpy for one check), about 40 s.
# It does not use semidefinite_program/ or cvxpy. For every certificate it rebuilds the matrix P from the exact construction and checks
#   (1) P vanishes beyond distance 2 and is periodic for the translations (4,0,0), (0,4,0), (0,0,4)
#   (2) every local matrix Q_c (27x27) is symmetric, has zero row sums, and its block H_c = Q_c[S,S] is positive definite (exact LDL^T)
#   (3) the pair sums (B.4) : sum_{p in W, p+o in W} Q_[u-p][p, p+o] = P(u, u+o) for the 512 nodes u of the torus and the 125 offsets o in
#       [-2,2]^3, i.e. P = sum_a tau^a Q_[a] (B.1) >= 0
# and : the formulas of Proposition 8.2 = the construction; the box contains the parameters of the level 4 and is invariant under the recursion
# (exact interval arithmetic); P is a polynomial of degree (2,1) and equals its Bernstein combination at random points of the box; the weights of D
# are positive and no removed edge touches N1 (M_j <= L_Gj and lambda_min = 1); L_Gj - M_j = L_D against the Cholesky columns of the construction.
import os
import sys
import json
import gzip
import math
import random
import itertools
import numpy as np
from fractions import Fraction
from family import n_loc, scale, Lambda_levels, Lambda_box, box, box_start, level_matrix, box_matrix, monomial_matrices, bernstein_matrices, check_bernstein, box_invariant
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'preconditioner'))
from scheme3d import factorise_torus_3D, coarse_weights_3D, levels_3D, preconditioner_torus_3D, myLaplacian

HERE = os.path.dirname(os.path.abspath(__file__))
period = 4
classes_3D = list(itertools.product(range(period), repeat=3))
class_idx = {}
for c in range(len(classes_3D)):
    class_idx[classes_3D[c]] = c
window = list(itertools.product(range(3), repeat=3))
window_idx = {}
for k in range(len(window)):
    window_idx[window[k]] = k
offsets = list(itertools.product(range(-2, 3), repeat=3))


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
    for gamma in [(4, 0, 0), (0, 4, 0), (0, 0, 4)]:
        for (u, v), w in edges.items():
            u2 = tuple((u[axis] + gamma[axis]) % n_loc for axis in range(3))
            v2 = tuple((v[axis] + gamma[axis]) % n_loc for axis in range(3))
            if edges.get(edge_key(u2, v2), 0) != w:
                periodic = False
    check(R <= 2 and periodic, name + " : P vanishes beyond distance " + str(R) + " <= 2 and is periodic for (4,0,0), (0,4,0), (0,0,4)")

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


def ldl_positive(M):
    n = len(M)
    A = [row[:] for row in M]
    for k in range(n):
        d = A[k][k]
        if d <= 0:
            return False
        for i in range(k+1, n):
            if A[i][k] != 0:
                f = A[i][k] / d
                for j in range(k+1, n):
                    A[i][j] -= f * A[k][j]
    return True


def verify_certificate(name, meta, Lambda, edges):
    with gzip.open(os.path.join(HERE, 'certs', name + '.json.gz'), 'rt') as f:
        certificate = json.load(f)
    same = Fraction(certificate['Lambda']) == Lambda
    for key, value in meta.items():
        if certificate[key] != value:
            same = False
    check(same, name + " : the certificate is the one of this matrix")
    Q = [[[Fraction(x) for x in row] for row in Q_c] for Q_c in certificate['Q']]
    P = matrix_entries(edges, name)

    ok = True
    for Q_c in Q:
        for i in range(27):
            if sum(Q_c[i]) != 0:
                ok = False
            for j in range(27):
                if Q_c[i][j] != Q_c[j][i]:
                    ok = False
        if not ldl_positive([row[1:] for row in Q_c[1:]]):
            ok = False
    check(ok, name + " : every Q_c is symmetric, has zero row sums, and its block H_c = Q_c[S,S] is positive definite (exact LDL^T)")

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
    check(nbr_wrong == 0, name + " : the pair sums (B.4) hold exactly, i.e. P = sum_a tau^a Q_[a], for all " + str(n_loc**3) + " nodes x 125 offsets (diagonal included)")


def lambda_min_check():
    # M_j <= L_Gj and lambda_min(L_Gj, M_j) = 1 : D has only positive weights (so L_D >= 0 and M_j <= L_Gj) and no edge of D touches a node
    # of N1, so e_v^T M_j e_v = e_v^T L_Gj e_v there. Checked at the levels 0..3 and at the 4 corners of the box; for other (r_f, r_b) >= 0 the weights of D
    # are sums of products and quotients of positive weights of G_j, and the rule for the removed edges does not depend on the parameters.
    points = []
    for j in range(4):
        rf, rb, a = levels_3D(scale, j)[j]
        points.append((rf, rb))
    f0, f1, b0, b1 = box
    points += [(f0, b0), (f0, b1), (f1, b0), (f1, b1)]
    positive = True
    away_from_N1 = True
    for rf, rb in points:
        A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale)
        for (u, v), w in D.items():
            if w <= 0:
                positive = False
            if sum(c%2 for c in u) == 1 or sum(c%2 for c in v) == 1:
                away_from_N1 = False
    check(positive and away_from_N1, "the weights of D are positive and no removed edge touches N1 (levels 0-3 and the 4 corners of the box) : M_j <= L_Gj and lambda_min(L_Gj, M_j) = 1")


def family_checks():
    levels = levels_3D(scale, 6)
    a = Fraction(1)
    df = Fraction(0)
    db = Fraction(0)
    ok = True
    for j in range(4):
        A, D, G = factorise_torus_3D(n_loc, a, df, db, scale)
        weights = coarse_weights_3D(G, n_loc)
        # G_{j+1} must have the form of G_j : axial edges, face and body diagonals, one weight for each
        if len(weights) != 3:
            ok = False
        for displacement in weights:
            if len(weights[displacement]) != 1:
                ok = False
        if not ok:
            break
        a = list(weights[(0, 0, 1)])[0]
        df = list(weights[(0, 1, 1)])[0]
        db = list(weights[(1, 1, 1)])[0]
        if (df / a, db / a, a) != levels[j+1]:
            ok = False
    check(ok, "the formulas of Proposition 8.2 are the construction (one augmented step on the 8^3 torus, j = 0..3)")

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
    check(check_bernstein(P_ik, B, points), "P = (12 r_f+10)(Lambda M_j - L_Gj) is a polynomial of degree (2,1) and equals its Bernstein combination at random points of the box")


def removed_edges_equal_difference():
    worst = 0
    for (rf, rb) in [(Fraction(0), Fraction(0)), (Fraction(3, 10), Fraction(1, 10)), (Fraction(1, 5), Fraction(1, 20))]:
        A, D, G = factorise_torus_3D(n_loc, 1, rf, rb, scale)
        L_G, M, mapping = preconditioner_torus_3D(n_loc, rf, rb, scale)
        L_D = myLaplacian(D, mapping, n_loc**3)
        worst = max(worst, np.abs((L_G - M) - L_D).max())
    check(worst < 1e-12, "L_Gj - M_j = L_D (removed edges exact, Cholesky columns of the construction in floating point) : largest difference {:.1e}".format(worst))


family_checks()
removed_edges_equal_difference()
lambda_min_check()
for j in range(4):
    verify_certificate('level' + str(j), {'kind': 'level', 'j': j}, Lambda_levels[j], level_matrix(j, Lambda_levels[j]))
    print("  => level", j, ": M_j <= L_Gj <=", float(Lambda_levels[j]), "M_j")
for i in range(3):
    for k in range(2):
        verify_certificate('box' + str(i) + str(k), {'kind': 'box', 'i': i, 'k': k}, Lambda_box, box_matrix(i, k))
print("  => levels j >=", box_start, "(box, 6 Bernstein coefficients) : M_j <= L_Gj <=", float(Lambda_box), "M_j")

product = Fraction(1)
for j in range(3):
    product *= Lambda_levels[j]
print("\nall checks passed : kappa(L_G0, M_k) <= prod_(j<k) Lambda_j <= {:.4f} * {}^k for every k >= 1 (Theorem 8.3), exponent log_64({}) = {:.4f}".format(
    float(product / Lambda_box**3), float(Lambda_box), float(Lambda_box), math.log(float(Lambda_box), 64)))
