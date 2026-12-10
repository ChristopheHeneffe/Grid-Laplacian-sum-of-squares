# The construction in 3D on the periodic grid (torus) with n_loc x n_loc x n_loc nodes, without reweighting.
# A step factors N1, N2, N3 (the nodes with 1, 2, 3 odd coordinates). With diag=True it is an augmented step : it keeps one face diagonal
# N0'-N2' per face and one body diagonal N0'-N3' per cube (' = sets of the next step). The kept fill of the third substep is multiplied
# by scale : 4/3 for the step of the paper (diag=False), 1 for its augmented steps. With nbr_steps=2, the second step acts on the nodes
# that remain (multiples of 2), as in 2D.
import itertools
import numpy as np
import networkx as nx
from fractions import Fraction


def edge_key(u, v):
    if u < v:
        return (u, v)
    return (v, u)


def add_weight(edges, u, v, w):
    try:
        edges[edge_key(u, v)] += w
    except KeyError:
        edges[edge_key(u, v)] = w


def add_graph_weight(G, u, v, w):
    try:
        G[u][v]['weight'] += w
    except KeyError:
        G.add_edge(u, v, weight=w)


def graph_to_edges(G):
    edges = {}
    for e in G.edges():
        edges[edge_key(e[0], e[1])] = G[e[0]][e[1]]['weight']
    return edges


def combine_edges(terms):
    # linear combination of edge weights : terms = [(coefficient, edges), ...]
    edges = {}
    for coef, f in terms:
        for e, w in f.items():
            add_weight(edges, e[0], e[1], coef * w)

    non_zero = {}
    for e, w in edges.items():
        if w != 0:
            non_zero[e] = w
    return non_zero


def torus_distance(x, y, n_loc):
    return abs((y - x + n_loc//2)%n_loc - n_loc//2)


def nbr_odd_3D(v, h):
    # number of odd coordinates m : v is in N_m
    return (v[0]//h)%2 + (v[1]//h)%2 + (v[2]//h)%2


def torus_3D(n_loc, a, df, db):
    # the graph G_j : axial weight a, every node with two odd coordinates has 4 face diagonals (weight df) to the even corners in the plane
    # of its odd axes, every node with three odd coordinates has 8 body diagonals (weight db)
    G = nx.Graph()
    for v in itertools.product(range(n_loc), repeat=3):
        for axis in range(3):
            u = list(v)
            u[axis] = (u[axis] + 1)%n_loc
            add_graph_weight(G, v, tuple(u), a)

    for v in itertools.product(range(n_loc), repeat=3):
        odd = []
        for axis in range(3):
            if v[axis]%2 == 1:
                odd.append(axis)

        if len(odd) == 2 and df != 0:
            for s0 in [1, -1]:
                for s1 in [1, -1]:
                    u = list(v)
                    u[odd[0]] = (u[odd[0]] + s0)%n_loc
                    u[odd[1]] = (u[odd[1]] + s1)%n_loc
                    add_graph_weight(G, v, tuple(u), df)

        if len(odd) == 3 and db != 0:
            for s in itertools.product([1, -1], repeat=3):
                u = ((v[0] + s[0])%n_loc, (v[1] + s[1])%n_loc, (v[2] + s[2])%n_loc)
                add_graph_weight(G, v, u, db)
    return G


def keep_edge_3D(e1, e2, h, n_loc, diag):
    c1 = nbr_odd_3D(e1, h)
    c2 = nbr_odd_3D(e2, h)
    if c1 > 0 or c2 > 0:
        return not (c1 == c2 and c1 >= 2)

    # two nodes of N0 : side, face diagonal or body diagonal of the coarse cube
    s = 0
    for axis in range(3):
        s += torus_distance(e1[axis], e2[axis], n_loc) // (2*h)
    if s == 1:
        return True
    if not diag:
        return False

    # sets N_0', N_2', N_3' of the next step
    sets = [nbr_odd_3D(e1, 2*h), nbr_odd_3D(e2, 2*h)]
    if s == 2:
        return 0 in sets and 2 in sets
    if s == 3:
        return 0 in sets and 3 in sets
    return False


def factorise_node_3D(G, D, e_idx, h, n_loc, scale, diag):
    a_ij = 0
    for e in G.neighbors(e_idx):
        a_ij += G[e_idx][e]['weight']

    # Schur complement : the kept fill is multiplied by scale, the rest of the fill goes to the removed edges D
    neighbours_edges_idx = list(G.neighbors(e_idx))
    for m in range(len(neighbours_edges_idx)):
        for l in range(m):
            e1 = neighbours_edges_idx[m]
            e2 = neighbours_edges_idx[l]
            w = G[e_idx][e1]['weight'] * G[e_idx][e2]['weight'] / a_ij
            if keep_edge_3D(e1, e2, h, n_loc, diag):
                add_graph_weight(G, e1, e2, w * scale)
                if scale != 1:
                    add_weight(D, e1, e2, w * (1 - scale))
            else:
                add_weight(D, e1, e2, w)
    G.remove_node(e_idx)


def factorise_torus_3D(n_loc, a, df, db, scale, diag=True, nbr_steps=1):
    # exact, nbr_steps augmented steps acting on G_j : returns the edges A of G_j, D = A - M as edges (removed fill and (1-scale) times the
    # kept fill of the third substep), and the graph G_{j+nbr_steps} that remains
    G = torus_3D(n_loc, Fraction(a), Fraction(df), Fraction(db))
    A = graph_to_edges(G)
    D = {}

    h = 1
    for k in range(nbr_steps):
        nodes = list(G.nodes())
        for substep in [1, 2, 3]:
            if substep == 3:
                s = Fraction(scale)
            else:
                s = 1
            for e_idx in nodes:
                if nbr_odd_3D(e_idx, h) == substep:
                    factorise_node_3D(G, D, e_idx, h, n_loc, s, diag)
        h = 2*h

    non_zero = {}
    for e, w in D.items():
        if w != 0:
            non_zero[e] = w
    return A, non_zero, G


def coarse_weights_3D(G, n_loc, h=2):
    # weights of the remaining graph : axial, face diagonal, body diagonal (displacements in units of h, 2 after one step, 4 after two)
    weights = {(0, 0, 1): set(), (0, 1, 1): set(), (1, 1, 1): set()}
    for e in G.edges():
        d = []
        for axis in range(3):
            d.append(torus_distance(e[0][axis], e[1][axis], n_loc) // h)
        d = tuple(sorted(d))
        if d not in weights:
            weights[d] = set()
        weights[d].add(G[e[0]][e[1]]['weight'])
    return weights


def P_edges(A, D, Lambda):
    # P = Lambda M - A = (Lambda - 1) A - Lambda L_D (6.1),  >= 0  <=>  A <= Lambda M
    return combine_edges([(Fraction(Lambda) - 1, A), (-Fraction(Lambda), D)])


def levels_3D(scale, nbr_levels):
    # exact parameters (r_f, r_b) of the levels j = 0..nbr_levels by the formulas of Proposition 8.2, and the absolute axial weight a_j
    scale = Fraction(scale)
    rf = Fraction(0)
    rb = Fraction(0)
    a = Fraction(1)
    levels = [(rf, rb, a)]
    for j in range(nbr_levels):
        w0 = rf + Fraction(1, 3)
        deg2 = 4 * w0 + 2
        w3 = 3 * w0 / deg2 + rb
        a_next = Fraction(1, 6) + 4 * w0**2 / deg2 + scale * w3 / 2
        df_next = w0**2 / deg2 + scale * w3 / 4
        db_next = scale * w3 / 8
        a = a * a_next
        rf = df_next / a_next
        rb = db_next / a_next
        levels.append((rf, rb, a))
    return levels


def myLaplacian(edges, mapping, n):
    L = np.zeros((n, n))
    for e, w in edges.items():
        L[mapping[e[0]], mapping[e[0]]] += float(w)
        L[mapping[e[1]], mapping[e[1]]] += float(w)
        L[mapping[e[0]], mapping[e[1]]] -= float(w)
        L[mapping[e[1]], mapping[e[0]]] -= float(w)
    return L


def preconditioner_torus_3D(n_loc, rf, rb, scale, diag=True, nbr_steps=1):
    # floating point, nbr_steps augmented steps acting on G_j : M = C_global L_H C_global^T with the Cholesky columns of the factored nodes
    G = torus_3D(n_loc, 1.0, float(rf), float(rb))
    n = n_loc**3
    mapping = {}
    for v in itertools.product(range(n_loc), repeat=3):
        mapping[v] = (v[0] * n_loc + v[1]) * n_loc + v[2]
    L_G = myLaplacian(graph_to_edges(G), mapping, n)

    C_global = np.eye(n)
    removed_nodes = []
    h = 1
    for k in range(nbr_steps):
        nodes = list(G.nodes())
        for substep in [1, 2, 3]:
            if substep == 3:
                s = float(scale)
            else:
                s = 1
            C = np.eye(n)
            for e_idx in nodes:
                if nbr_odd_3D(e_idx, h) == substep:
                    # Cholesky factorization
                    a_ij = 0
                    for e in G.neighbors(e_idx):
                        a_ij += G[e_idx][e]['weight']
                        C[mapping[e], mapping[e_idx]] = -G[e_idx][e]['weight']
                    C[mapping[e_idx], mapping[e_idx]] = a_ij
                    C[:, mapping[e_idx]] /= np.sqrt(a_ij)
                    removed_nodes.append(mapping[e_idx])
                    factorise_node_3D(G, {}, e_idx, h, n_loc, s, diag)
            C_global = C_global @ C
        h = 2*h

    L_H = myLaplacian(graph_to_edges(G), mapping, n)
    for removed_idx in removed_nodes:
        L_H[removed_idx, removed_idx] = 1
    M = C_global @ L_H @ C_global.T

    return L_G, M, mapping
