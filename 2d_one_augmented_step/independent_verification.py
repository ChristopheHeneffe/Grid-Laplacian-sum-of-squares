# Independent exact verification of one augmented step in 2D, Theorem A.1. Pure Fractions, a few seconds.
# G(r) : axial edges of weight 1, kept diagonals of weight r. M = A - L_D is the preconditioner of one augmented step. For every r in [0, r*],
# r* = (sqrt5-1)/4, and in particular for every level r_j = F_{2j}/(2F_{2j+1}) :  M <= A <= Lambda(r) M, Lambda(r) = 2(1+r)/(1+2r), attained.
#   (0) the construction (../preconditioner) against an independent Schur-complement elimination of the matrix : A - M = L_D exactly (8-torus)
#   (1) A <= Lambda M  <=>  P(r) = A - 2(1+r) L_D >= 0 (L_D = R_0 + r R_1), and P(r) = P0 + r P1 + r^2 P2 with P2 <= 0 : concave in r, so P(0) >= 0 and P(r*) >= 0 suffice
#   (2) the certificates of P(0) and P(r*) : pair-sum identity, kernel 1, K1 (and K2 at r*), exact positive definiteness (in Q(sqrt5) at r*)
#   (3) r_j < r* for all j    (4) sharpness : P(r) K1 = 0, so the Rayleigh quotient of K1 is Lambda(r)    (5) lambda_min(A, M) = 1
import os
import sys
import json
import time
from fractions import Fraction
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'preconditioner'))
from scheme2d import factorise_torus_2D

HERE = os.path.dirname(os.path.abspath(__file__))
n_sqrt = 16


def check(ok, message):
    if ok:
        print("  ok :", message)
    else:
        print("  FAILED :", message)
        sys.exit(1)


# exact arithmetic in Q(sqrt5), written here so that the verification does not use semidefinite_program.py
def to_s5(x):
    if isinstance(x, s5):
        return x
    return s5(x, 0)


class s5:
    def __init__(self, a=0, b=0):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, other):
        other = to_s5(other)
        return s5(self.a + other.a, self.b + other.b)

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        other = to_s5(other)
        return s5(self.a - other.a, self.b - other.b)

    def __rsub__(self, other):
        return to_s5(other) - self

    def __neg__(self):
        return s5(-self.a, -self.b)

    def __mul__(self, other):
        other = to_s5(other)
        return s5(self.a * other.a + 5 * self.b * other.b, self.a * other.b + self.b * other.a)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = to_s5(other)
        n = other.a * other.a - 5 * other.b * other.b
        return self * s5(other.a / n, -other.b / n)

    def __eq__(self, other):
        other = to_s5(other)
        return self.a == other.a and self.b == other.b

    def sign(self):
        sign_a = (self.a > 0) - (self.a < 0)
        sign_b = (self.b > 0) - (self.b < 0)
        if sign_b == 0:
            return sign_a
        if sign_a == 0:
            return sign_b
        if sign_a == sign_b:
            return sign_a
        # opposite signs : compare a^2 with 5 b^2
        if self.a * self.a > 5 * self.b * self.b:
            return sign_a
        if self.a * self.a < 5 * self.b * self.b:
            return sign_b
        return 0

    def is_zero(self):
        return self.a == 0 and self.b == 0

    def __float__(self):
        return float(self.a) + float(self.b) * 5**0.5


zero = s5(0)
r_star = s5(Fraction(-1, 4), Fraction(1, 4))


def signed_distance(u, v, n=n_sqrt):
    return (((v[0] - u[0] + n//2)%n) - n//2, ((v[1] - u[1] + n//2)%n) - n//2)


def node_class(v, h):
    return ((v[0]//h)%2, (v[1]//h)%2)


def add_entry(L, i, j, w):
    try:
        L[i][j] += w
    except KeyError:
        L[i][j] = w


def schur_check(r, n=8):
    # Schur complements of the Laplacian matrix of G(r) on the n-torus, with the removed fill taken out of the matrix
    r = Fraction(r)
    nodes = [(x, y) for x in range(n) for y in range(n)]
    L_curr = {}
    for v in nodes:
        L_curr[v] = {}

    def add_edge_entries(u, v, w):
        add_entry(L_curr, u, u, w)
        add_entry(L_curr, v, v, w)
        add_entry(L_curr, u, v, -w)
        add_entry(L_curr, v, u, -w)

    for (x, y) in nodes:
        add_edge_entries((x, y), ((x+1)%n, y), Fraction(1))
        add_edge_entries((x, y), (x, (y+1)%n), Fraction(1))
        if x%2 == 1 and y%2 == 1 and r != 0:
            for dx in [1, -1]:
                for dy in [1, -1]:
                    add_edge_entries((x, y), ((x+dx)%n, (y+dy)%n), r)
    L_G = {}
    for v in L_curr:
        L_G[v] = dict(L_curr[v])
    M_factored = {}
    removed = {}
    non_positive_fill = []
    independent = True

    def factor(v):
        # Cholesky factorization
        row = L_curr.pop(v)
        a_ij = row[v]
        for i in row:
            if i != v:
                L_curr[i].pop(v, None)
        for i in row:
            for j in row:
                f = row[i] * row[j] / a_ij
                M_factored[(i, j)] = M_factored.get((i, j), Fraction(0)) + f
                if i != v and j != v:
                    add_entry(L_curr, i, j, -f)

    def remove(pairs):
        # the entries of these pairs are fill only : the edge is removed
        for (i, j) in pairs:
            f = -L_curr[i][j]
            if f <= 0:
                non_positive_fill.append((i, j))
            L_curr[i].pop(j)
            L_curr[j].pop(i)
            L_curr[i][i] -= f
            L_curr[j][j] -= f
            key = (min(i, j), max(i, j))
            removed[key] = removed.get(key, Fraction(0)) + f

    N1 = [v for v in nodes if sum(node_class(v, 1)) == 1]
    for v in N1:
        for u in L_curr[v]:
            if u != v and u in N1:
                independent = False
    for v in N1:
        factor(v)

    N2 = [v for v in nodes if node_class(v, 1) == (1, 1)]
    pairs = []
    for i in N2:
        for j in L_curr[i]:
            if j in N2 and i < j:
                pairs.append((i, j))
    remove(pairs)
    for v in N2:
        for u in L_curr[v]:
            if u != v and u in N2:
                independent = False
    for v in N2:
        factor(v)

    remaining = [v for v in nodes if node_class(v, 1) == (0, 0)]
    pairs = []
    for i in remaining:
        for j in list(L_curr[i]):
            if j != i and i < j:
                d = signed_distance(i, j, n)
                if d[0] == 0 or d[1] == 0:
                    continue
                if (node_class(i, 2) == (0, 0) and node_class(j, 2) == (1, 1)) or (node_class(i, 2) == (1, 1) and node_class(j, 2) == (0, 0)):
                    continue
                pairs.append((i, j))
    remove(pairs)

    # M = factored part + remaining graph,  A - M = L_removed  entry by entry
    L_D = {}
    for (u, v), w in removed.items():
        L_D[(u, u)] = L_D.get((u, u), Fraction(0)) + w
        L_D[(v, v)] = L_D.get((v, v), Fraction(0)) + w
        L_D[(u, v)] = L_D.get((u, v), Fraction(0)) - w
        L_D[(v, u)] = L_D.get((v, u), Fraction(0)) - w
    keys = set(M_factored) | set(L_D)
    for i in L_curr:
        for j in L_curr[i]:
            keys.add((i, j))
    for i in L_G:
        for j in L_G[i]:
            keys.add((i, j))
    for (i, j) in keys:
        a = L_G.get(i, {}).get(j, Fraction(0))
        m = M_factored.get((i, j), Fraction(0)) + L_curr.get(i, {}).get(j, Fraction(0))
        if a - m != L_D.get((i, j), Fraction(0)):
            return False, None
    return independent and len(non_positive_fill) == 0, removed


def check_construction():
    print("(0) the construction against a Schur-complement elimination of the matrix, A - M = L_D exactly (8-torus, r = 0, 1/4, 3/10)")
    for r in [Fraction(0), Fraction(1, 4), Fraction(3, 10)]:
        ok, removed = schur_check(r)
        A, D = factorise_torus_2D(8, r, 1)
        check(ok, "r = " + str(r) + " : the Schur-complement elimination gives A - M = L_D (the removed fill) entry by entry")
        check(ok and removed == D, "r = " + str(r) + " : the removed edges and weights of the elimination are those of the construction (" + str(len(D)) + " edges)")


def basis_matrices():
    A_r0, D_r0 = factorise_torus_2D(n_sqrt, 0, 1)
    A_r1, D_r1 = factorise_torus_2D(n_sqrt, 1, 1)
    keys = set(A_r0) | set(A_r1) | set(D_r0) | set(D_r1)
    L_ax = dict(A_r0)
    R_0 = dict(D_r0)
    L_dg = {}
    R_1 = {}
    for e in keys:
        L_dg[e] = A_r1.get(e, Fraction(0)) - A_r0.get(e, Fraction(0))
        R_1[e] = D_r1.get(e, Fraction(0)) - D_r0.get(e, Fraction(0))

    # affine dependence on r, checked at three more values
    affine = True
    for r in [Fraction(1, 4), Fraction(3, 10), Fraction(2, 7)]:
        A, D = factorise_torus_2D(n_sqrt, r, 1)
        for e in set(A) | keys:
            if A.get(e, 0) != L_ax.get(e, 0) + r * L_dg.get(e, 0):
                affine = False
        for e in set(D) | keys:
            if D.get(e, 0) != R_0.get(e, 0) + r * R_1.get(e, 0):
                affine = False
    check(affine, "A = L_ax + r L_dg and L_D = R_0 + r R_1 are affine in r (checked at r = 1/4, 3/10, 2/7)")
    return L_ax, L_dg, R_0, R_1


def P_weights(F, r):
    # edge weights of P(r) = A - 2(1+r) L_D, r a Fraction or in Q(sqrt5)
    L_ax, L_dg, R_0, R_1 = F
    weights = {}
    for e in set(L_ax) | set(L_dg) | set(R_0) | set(R_1):
        weights[e] = (r * L_dg.get(e, Fraction(0)) + L_ax.get(e, Fraction(0))) - (1 + r) * 2 * (r * R_1.get(e, Fraction(0)) + R_0.get(e, Fraction(0)))
    return weights


def matrix_entries(weights):
    diag = {}
    off = {}
    for (u, v), w in weights.items():
        diag[u] = diag.get(u, zero) + w
        diag[v] = diag.get(v, zero) + w
        off[(u, v)] = off.get((u, v), zero) - w
        off[(v, u)] = off.get((v, u), zero) - w

    def P(u, d):
        uu = (u[0] % n_sqrt, u[1] % n_sqrt)
        if d == (0, 0):
            return diag.get(uu, zero)
        return off.get((uu, ((u[0] + d[0]) % n_sqrt, (u[1] + d[1]) % n_sqrt)), zero)
    return P


def apply_matrix(weights, x):
    y = {}
    for (u, v), w in weights.items():
        d = w * (x(u) - x(v))
        y[u] = y.get(u, zero) + d
        y[v] = y.get(v, zero) - d
    return y


def checkerboard(x):
    if x%2 == 0:
        return 0
    if x%4 == 1:
        return 1
    return -1


def K1(v):
    return Fraction(checkerboard(v[0]) * checkerboard(v[1]))


K2_values = [[0, Fraction(-1, 4), -1, Fraction(-1, 4)],
             [Fraction(1, 4), 0, Fraction(-1, 4), 0],
             [1, Fraction(1, 4), 0, Fraction(1, 4)],
             [Fraction(1, 4), 0, Fraction(-1, 4), 0]]


def K2(v):
    return Fraction(K2_values[v[0]%4][v[1]%4])


def ones(v):
    return Fraction(1)


def class_of(a):
    # the class [a] of the node a : its representative modulo the lattice generated by (4,0), (0,4), (2,2)
    x = a[0]%4
    y = a[1]%4
    if x >= 2:
        x = x - 2
        y = (y - 2)%4
    return (x, y)


def invertible(M):
    n = len(M)
    M = [[Fraction(x) for x in row] for row in M]
    for c in range(n):
        pivot = c
        while pivot < n and M[pivot][c] == 0:
            pivot += 1
        if pivot == n:
            return False
        M[c], M[pivot] = M[pivot], M[c]
        for r in range(c+1, n):
            if M[r][c] != 0:
                f = M[r][c] / M[c][c]
                for j in range(n):
                    M[r][j] = M[r][j] - f * M[c][j]
    return True


def ldl_positive(M):
    n = len(M)
    A = [list(row) for row in M]
    pivot_min = None
    for k in range(n):
        d = A[k][k]
        if d.sign() <= 0:
            return False, None
        if pivot_min is None or float(d) < pivot_min:
            pivot_min = float(d)
        for i in range(k+1, n):
            if not A[i][k].is_zero():
                f = A[i][k] / d
                for j in range(k+1, n):
                    A[i][j] = A[i][j] - f * A[k][j]
    return True, pivot_min


def verify_certificate(path, weights, kernel, label):
    with open(path) as f:
        certificate = json.load(f)
    w = certificate['window']
    window = [(i, j) for i in range(w) for j in range(w)]
    window_idx = {}
    for k in range(len(window)):
        window_idx[window[k]] = k
    classes = [tuple(c) for c in certificate['classes']]
    class_idx = {}
    for k in range(len(classes)):
        class_idx[classes[k]] = k
    Q = [[[s5(Fraction(x[0]), Fraction(x[1])) for x in row] for row in Q_c] for Q_c in certificate['Q']]
    all_classes = set()
    for x in range(n_sqrt):
        for y in range(n_sqrt):
            all_classes.add(class_of((x, y)))
    check(len(classes) == 8 and set(classes) == all_classes, label + " : the 8 classes are all the residues modulo the lattice of (4,0), (0,4), (2,2)")

    P = matrix_entries(weights)
    R = 0
    for e in weights:
        d = signed_distance(e[0], e[1])
        R = max(R, abs(d[0]), abs(d[1]))
    check(R <= 2, label + " : P vanishes beyond distance " + str(R) + ", so every pair of nodes is in a " + str(w) + "x" + str(w) + " window")
    periodic = True
    for gamma in [(4, 0), (2, 2)]:
        for (u, v), x in weights.items():
            u2 = ((u[0] + gamma[0]) % n_sqrt, (u[1] + gamma[1]) % n_sqrt)
            v2 = ((v[0] + gamma[0]) % n_sqrt, (v[1] + gamma[1]) % n_sqrt)
            if not (weights.get((min(u2, v2), max(u2, v2)), zero) - x).is_zero():
                periodic = False
    check(periodic, label + " : the matrix is periodic for the translations (4,0) and (2,2)")

    # pair-sum identity for every node and every offset
    nbr_wrong = 0
    for ux in range(n_sqrt):
        for uy in range(n_sqrt):
            for ox in range(-(w-1), w):
                for oy in range(-(w-1), w):
                    total = zero
                    for p in window:
                        q = (p[0] + ox, p[1] + oy)
                        if q in window_idx:
                            total = total + Q[class_idx[class_of((ux - p[0], uy - p[1]))]][window_idx[p]][window_idx[q]]
                    if not (total - P((ux, uy), (ox, oy))).is_zero():
                        nbr_wrong += 1
    check(nbr_wrong == 0, label + " : the pair sums (B.4) hold exactly, i.e. P = sum_a tau^a Q_[a], for all " + str(n_sqrt**2) + " nodes x " + str((2*w-1)**2) + " offsets (diagonal included)")

    symmetric = True
    for c in range(8):
        for i in range(w*w):
            for j in range(w*w):
                if not (Q[c][i][j] - Q[c][j][i]).is_zero():
                    symmetric = False
    check(symmetric, label + " : every Q_c is symmetric")

    in_kernel = True
    for ax in range(n_sqrt):
        for ay in range(n_sqrt):
            Q_c = Q[class_idx[class_of((ax, ay))]]
            for K in kernel:
                vector = [Fraction(K((ax + p[0], ay + p[1]))) for p in window]
                for i in range(w*w):
                    total = zero
                    for j in range(w*w):
                        total = total + Q_c[i][j] * vector[j]
                    if not total.is_zero():
                        in_kernel = False
    check(in_kernel, label + " : Q_[a] annihilates the " + str(len(kernel)) + " kernel vectors on every window a+W (all " + str(n_sqrt**2) + " nodes a)")

    pivots = []
    all_positive = True
    invertible_kernel = True
    for c in range(len(classes)):
        J = certificate['base'][c]
        S = [i for i in range(w*w) if i not in J]
        vectors = [[Fraction(K((classes[c][0] + p[0], classes[c][1] + p[1]))) for p in window] for K in kernel]
        if not invertible([[vectors[k][b] for k in range(len(kernel))] for b in J]):
            invertible_kernel = False
        ok, p = ldl_positive([[Q[c][i][j] for j in S] for i in S])
        if ok:
            pivots.append(p)
        else:
            all_positive = False
    check(invertible_kernel, label + " : on every window, the kernel vectors are invertible on the base points")
    check(all_positive, label + " : every block H_c = Q_c[S,S] is positive definite (exact LDL^T in Q(sqrt5), smallest pivot {:.5f}), and Q_c = 0 on the kernel, so Q_c >= 0".format(min(pivots + [float("inf")])))


def fibonacci(n):
    a = 0
    b = 1
    for i in range(n):
        a, b = b, a + b
    return a


t0 = time.time()
check_construction()

print("(1) P(r) = P0 + r P1 + r^2 P2")
F = basis_matrices()
L_ax, L_dg, R_0, R_1 = F
P2 = {}
for e in R_1:
    if R_1[e] != 0:
        P2[e] = -2 * R_1[e]
diagonals = True
for e, x in P2.items():
    d = signed_distance(e[0], e[1])
    if abs(d[0]) != 2 or abs(d[1]) != 2 or x != Fraction(-1, 2):
        diagonals = False
check(diagonals and len(P2) == (n_sqrt//2)**2, "P2 = -2 R_1 = -(1/2) x (Laplacian of the " + str(len(P2)) + " removed (2,2) diagonals) : P2 <= 0, so P(r) is concave in r")
P1 = {}
P0 = {}
for e in set(L_dg) | set(R_0) | set(R_1):
    P1[e] = L_dg.get(e, Fraction(0)) - 2 * R_0.get(e, Fraction(0)) - 2 * R_1.get(e, Fraction(0))
for e in set(L_ax) | set(R_0):
    P0[e] = L_ax.get(e, Fraction(0)) - 2 * R_0.get(e, Fraction(0))
for name, K in [("1", ones), ("K1", K1)]:
    annihilated = True
    for P_k in [P0, P1, P2]:
        y = apply_matrix({e: s5(x) for e, x in P_k.items()}, K)
        for value in y.values():
            if not value.is_zero():
                annihilated = False
    check(annihilated, "P0, P1, P2 annihilate " + name + ", so P(r) " + name + " = 0 for every r")
P_zero = P_weights(F, Fraction(0))
P_star = P_weights(F, r_star)
y = apply_matrix(P_star, K2)
check(all(value.is_zero() for value in y.values()), "P(r*) K2 = 0 exactly in Q(sqrt5)")

print("(2) the local certificates")
verify_certificate(os.path.join(HERE, 'exact_sos_certificates', 'r0.json'), {e: s5(x) for e, x in P_zero.items()}, [ones, K1], "r = 0")
verify_certificate(os.path.join(HERE, 'exact_sos_certificates', 'rstar.json'), P_star, [ones, K1, K2], "r = r*")

print("(3) the levels r_j")
r = Fraction(0)
ok = True
for j in range(60):
    if r != Fraction(fibonacci(2*j), 2 * fibonacci(2*j+1)):
        ok = False
    g = 4 * r * r + 2 * r - 1
    if g != -Fraction(1, fibonacci(2*j+1)**2) or g >= 0:
        ok = False
    r = (2 * r + 1) / (4 * (1 + r))
check(ok, "r_j = F_{2j}/(2F_{2j+1}) and 4 r_j^2 + 2 r_j - 1 = -1/F_{2j+1}^2 < 0 for j < 60, and 4r^2+2r-1 increases on r > 0 with root r*, so r_j < r*")

print("(4) sharpness : Rayleigh quotient of K1 (P(r) K1 = 0, so K1^T A K1 = 2(1+r) K1^T L_D K1)")
levels = [Fraction(0), Fraction(1, 4), Fraction(3, 10), Fraction(4, 13), Fraction(21, 68)]
for j in range(len(levels)):
    A, D = factorise_torus_2D(n_sqrt, levels[j], 1)
    energy_A = Fraction(0)
    energy_D = Fraction(0)
    for (u, v), x in A.items():
        energy_A += x * (K1(u) - K1(v))**2
    for (u, v), x in D.items():
        energy_D += x * (K1(u) - K1(v))**2
    quotient = energy_A / (energy_A - energy_D)
    check(quotient == Fraction(fibonacci(2*j+3), fibonacci(2*j+2)) and quotient == 2 * (1 + levels[j]) / (1 + 2 * levels[j]),
          "j = " + str(j) + ", r = " + str(levels[j]) + " : K1^T A K1 / K1^T M K1 = " + str(quotient) + " = F_" + str(2*j+3) + "/F_" + str(2*j+2) + " = Lambda(r_j)")

print("(5) lambda_min(A, M) = 1")
A, D = factorise_torus_2D(n_sqrt, Fraction(1, 4), 1)
touched = set()
for (u, v) in D:
    touched.add(u)
    touched.add(v)
check(all(sum(c%2 for c in v) != 1 for v in touched), "no removed edge touches N1, so e_v^T M e_v = e_v^T A e_v there : lambda_min = 1 (M <= A since L_D >= 0)")

print("\nall checks passed [{:.0f}s] : for every r in [0, r*], M <= A <= Lambda(r) M with Lambda(r) = 2(1+r)/(1+2r), attained, so kappa_1(j) = F_(2j+3)/F_(2j+2)".format(time.time() - t0))
