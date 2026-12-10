# Independent exact verification of the step in 2D, Theorem 7.1 : L_G <= 2M on the infinite grid. Pure Fractions, 1 s.
# It does not use ../preconditioner : the removed graph D is rebuilt here by an exact Schur-complement elimination of the matrix.
#   (0) L_G - M = L_D entry by entry on the 8-torus; no removed edge touches N1, so lambda_min(L_G, M) = 1 once M <= L_G
#   (1) all the removed weights are positive, so M <= L_G
#   (2) L_G <= 2M  <=>  P = L_G - 2 L_D >= 0 (6.1) : the certificate (pair sums, kernel, exact positive definiteness)
#   (3) sharpness : energy per node of a linear function (L_G : 1 per axis, M : 1/2), and the checkerboard K1
import os
import sys
import json
import itertools
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
n_sqrt = 8


def check(ok, message):
    if ok:
        print("  ok :", message)
    else:
        print("  FAILED :", message)
        sys.exit(1)


def signed_distance(x, y):
    return (y - x + n_sqrt//2)%n_sqrt - n_sqrt//2


def nbr_odd(v):
    return sum(x%2 for x in v)


def add_entry(L, i, j, w):
    try:
        L[i][j] += w
    except KeyError:
        L[i][j] = w


def add_edge_entries(L, u, v, w):
    add_entry(L, u, u, w)
    add_entry(L, v, v, w)
    add_entry(L, u, v, -w)
    add_entry(L, v, u, -w)


def schur_elimination(dim):
    # Schur complements of the Laplacian matrix of the torus : substep m factors the nodes with m odd coordinates
    nodes = list(itertools.product(range(n_sqrt), repeat=dim))
    L_curr = {}
    for v in nodes:
        L_curr[v] = {}
    A = {}
    for v in nodes:
        for axis in range(dim):
            u = list(v)
            u[axis] = (u[axis] + 1)%n_sqrt
            u = tuple(u)
            add_edge_entries(L_curr, v, u, Fraction(1))
            A[(min(u, v), max(u, v))] = Fraction(1)
    L_G = {}
    for v in nodes:
        L_G[v] = dict(L_curr[v])

    M_factored = {}
    D = {}
    independent = True
    fills_positive = True
    for m in range(1, dim+1):
        factored = [v for v in nodes if nbr_odd(v) == m]
        L_before = {}
        for v in L_curr:
            L_before[v] = dict(L_curr[v])
        for v in factored:
            for u in L_curr[v]:
                if u != v and nbr_odd(u) == m:
                    independent = False

        # Cholesky factorization
        for v in factored:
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

        # the fill, kept or removed
        remaining = [v for v in nodes if nbr_odd(v) == 0 or nbr_odd(v) > m]
        fills = []
        for i in remaining:
            for j in list(L_curr[i]):
                if j != i and i < j:
                    f = L_before[i].get(j, Fraction(0)) - L_curr[i][j]
                    if f != 0:
                        if f < 0:
                            fills_positive = False
                        fills.append((i, j, f))
        for (i, j, f) in fills:
            ci = nbr_odd(i)
            cj = nbr_odd(j)
            if ci == cj and ci > m:
                keep = False
            elif ci == 0 and cj == 0:
                # a side of the coarse cell
                nbr_axes = 0
                for axis in range(dim):
                    if signed_distance(i[axis], j[axis]) != 0:
                        nbr_axes += 1
                keep = nbr_axes == 1
            else:
                keep = True

            if not keep:
                add_edge_entries(L_curr, i, j, -f)
                D[(i, j)] = D.get((i, j), Fraction(0)) + f
                if L_curr[i][j] == 0:
                    L_curr[i].pop(j)
                    L_curr[j].pop(i)

    check(independent and fills_positive, "(0) the nodes factored in a substep are independent and the fill weights are positive")

    # A - M = L_D entry by entry, M = factored part + remaining graph
    L_D = {}
    for (u, v), w in D.items():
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
    ok = True
    for (i, j) in keys:
        a = L_G.get(i, {}).get(j, Fraction(0))
        m = M_factored.get((i, j), Fraction(0)) + L_curr.get(i, {}).get(j, Fraction(0))
        if a - m != L_D.get((i, j), Fraction(0)):
            ok = False

    removed = {}
    for e, w in D.items():
        if w != 0:
            removed[e] = w
    return ok, A, removed


def combine(terms):
    edges = {}
    for coef, f in terms:
        for e, w in f.items():
            edges[e] = edges.get(e, Fraction(0)) + coef * w
    non_zero = {}
    for e, w in edges.items():
        if w != 0:
            non_zero[e] = w
    return non_zero


def matrix_entries(edges, dim):
    diag = {}
    off = {}
    for (u, v), w in edges.items():
        diag[u] = diag.get(u, Fraction(0)) + w
        diag[v] = diag.get(v, Fraction(0)) + w
        off[(u, v)] = off.get((u, v), Fraction(0)) - w
        off[(v, u)] = off.get((v, u), Fraction(0)) - w

    def P(u, o):
        uu = tuple(x % n_sqrt for x in u)
        if not any(o):
            return diag.get(uu, Fraction(0))
        return off.get((uu, tuple((u[i] + o[i]) % n_sqrt for i in range(dim))), Fraction(0))
    return P


def checkerboard(x):
    if x%2 == 0:
        return 0
    if x%4 == 1:
        return 1
    return -1


def kernel_vectors(dim, a, window):
    # 1, x, y and the checkerboard K1
    vectors = [[1 for p in window]]
    for axis in range(dim):
        vectors.append([p[axis] for p in window])
    vectors.append([checkerboard(a[0] + p[0]) * checkerboard(a[1] + p[1]) for p in window])
    return vectors


def independent_vectors(vectors):
    basis = []
    kept = []
    for v in vectors:
        r = [Fraction(x) for x in v]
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
        kept.append(v)
    return kept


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
                    M[r][j] -= f * M[c][j]
    return True


def ldl_positive(M):
    n = len(M)
    A = [list(row) for row in M]
    pivot_min = None
    for k in range(n):
        d = A[k][k]
        if d <= 0:
            return False, None
        if pivot_min is None or d < pivot_min:
            pivot_min = d
        for i in range(k+1, n):
            if A[i][k] != 0:
                f = A[i][k] / d
                for j in range(k+1, n):
                    A[i][j] -= f * A[k][j]
    return True, float(pivot_min)


def verify_certificate(path, edges, dim, label):
    with open(path) as f:
        certificate = json.load(f)
    w = certificate['window']
    period = certificate['per']
    window = list(itertools.product(range(w), repeat=dim))
    window_idx = {}
    for k in range(len(window)):
        window_idx[window[k]] = k
    classes = [tuple(c) for c in certificate['classes']]
    class_idx = {}
    for k in range(len(classes)):
        class_idx[classes[k]] = k
    Q = [[[Fraction(x) for x in row] for row in Q_c] for Q_c in certificate['Q']]
    check(set(classes) == set(itertools.product(range(period), repeat=dim)), label + " : the classes are all the residues modulo " + str(period))

    P = matrix_entries(edges, dim)
    R = 0
    for (u, v) in edges:
        for i in range(dim):
            R = max(R, abs(signed_distance(u[i], v[i])))
    check(R <= w-1, label + " : P vanishes beyond distance " + str(R) + ", so every pair of nodes is in a window")
    periodic = True
    for gamma in itertools.product((0, period), repeat=dim):
        for (u, v), x in edges.items():
            u2 = tuple((u[i] + gamma[i]) % n_sqrt for i in range(dim))
            v2 = tuple((v[i] + gamma[i]) % n_sqrt for i in range(dim))
            if edges.get((min(u2, v2), max(u2, v2)), Fraction(0)) != x:
                periodic = False
    check(periodic, label + " : the matrix is periodic with period " + str(period) + " in every coordinate")

    # pair-sum identity for every node and every offset
    nodes = list(itertools.product(range(n_sqrt), repeat=dim))
    offsets = list(itertools.product(range(-(w-1), w), repeat=dim))
    nbr_wrong = 0
    for u in nodes:
        for o in offsets:
            total = Fraction(0)
            for p in window:
                q = tuple(p[i] + o[i] for i in range(dim))
                if q in window_idx:
                    total += Q[class_idx[tuple((u[i] - p[i]) % period for i in range(dim))]][window_idx[p]][window_idx[q]]
            if total != P(u, o):
                nbr_wrong += 1
    check(nbr_wrong == 0, label + " : the pair sums (B.4) hold exactly, i.e. P = sum_a tau^a Q_[a], for all " + str(len(nodes)) + " nodes x " + str(len(offsets)) + " offsets (diagonal included)")

    symmetric = True
    for Q_c in Q:
        for i in range(len(window)):
            for j in range(len(window)):
                if Q_c[i][j] != Q_c[j][i]:
                    symmetric = False
    check(symmetric, label + " : every Q_c is symmetric")

    # kernel, for all the residues modulo 4 (the kernel vectors have period 4 up to sign)
    in_kernel = True
    nbr_vectors = 0
    for a in itertools.product(range(4), repeat=dim):
        Q_c = Q[class_idx[tuple(x % period for x in a)]]
        for vector in kernel_vectors(dim, a, window):
            nbr_vectors += 1
            for i in range(len(window)):
                if sum(Q_c[i][j] * vector[j] for j in range(len(window))) != 0:
                    in_kernel = False
    check(in_kernel, label + " : Q_[a] annihilates all the " + str(nbr_vectors) + " kernel vectors")

    # positive definite on the complement of the base points
    pivots = []
    invertible_kernel = True
    all_positive = True
    for c in range(len(classes)):
        J = certificate['base'][c]
        S = [i for i in range(len(window)) if i not in J]
        vectors = independent_vectors(kernel_vectors(dim, classes[c], window))
        if len(vectors) != len(J) or not invertible([[vectors[k][b] for k in range(len(vectors))] for b in J]):
            invertible_kernel = False
        ok, p = ldl_positive([[Q[c][i][j] for j in S] for i in S])
        if ok:
            pivots.append(p)
        else:
            all_positive = False
    check(invertible_kernel, label + " : on every window, the kernel vectors are invertible on the base points")
    check(all_positive, label + " : every block H_c = Q_c[S,S] is positive definite (exact LDL^T, smallest pivot {:.5f}), and Q_c = 0 on the kernel, so Q_c >= 0".format(min(pivots + [float("inf")])))


t0 = time.time()
print("\n=== Theorem 7.1 : step in 2D")
ok, A, D = schur_elimination(2)
check(ok, "(0) exact Schur-complement elimination on the 8-torus : L_G - M = L_D entry by entry; D has " + str(len(D)) + " edges, weights " + str(sorted(set(str(w) for w in D.values()))))
touched = set()
for (u, v) in D:
    touched.add(u)
    touched.add(v)
check(all(nbr_odd(v) != 1 for v in touched), "(0) no removed edge touches N1, so e_v^T M e_v = e_v^T L_G e_v there and lambda_min(L_G, M) = 1 once M <= L_G")
check(all(w > 0 for w in D.values()), "(1) all the removed weights are positive : M <= L_G")

for axis in range(2):
    energy_A = sum(w * signed_distance(u[axis], v[axis])**2 for (u, v), w in A.items()) / n_sqrt**2
    energy_D = sum(w * signed_distance(u[axis], v[axis])**2 for (u, v), w in D.items()) / n_sqrt**2
    check(energy_A == 1 and energy_A - energy_D == Fraction(1, 2), "(3) linear function along the axis " + str(axis) + " : energy per node 1 for L_G, 1/2 for M")
energy_A = Fraction(0)
energy_D = Fraction(0)
for (u, v), w in A.items():
    energy_A += w * (checkerboard(u[0]) * checkerboard(u[1]) - checkerboard(v[0]) * checkerboard(v[1]))**2
for (u, v), w in D.items():
    energy_D += w * (checkerboard(u[0]) * checkerboard(u[1]) - checkerboard(v[0]) * checkerboard(v[1]))**2
check(energy_A / (energy_A - energy_D) == 2, "(3) the checkerboard K1 has Rayleigh quotient 2")

verify_certificate(os.path.join(HERE, 'exact_sos_certificates', 'step_2d.json'), combine([(1, A), (-2, D)]), 2, "P = L_G - 2L_D")
print("  => Theorem 7.1 : M <= L_G <= 2 M, and 2 is the supremum : kappa(L_G, M) = 2 [{:.0f}s]".format(time.time() - t0))
print("\nall checks passed")
