# The construction in 2D on the periodic grid (torus) with n_sqrt x n_sqrt nodes, without reweighting.
# An augmented step on the nodes that are multiples of h factors N1 (one odd coordinate) and removes the fill between two nodes of N2,
# then factors N2 (two odd coordinates), keeps the sides of the coarse cells and, with diag=True, the diagonal between N0 and N2 of the
# next step (the kept diagonal edges). With diag=False, it is a step.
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


def torus_distance(x, y, n_sqrt):
    return abs((y - x + n_sqrt//2)%n_sqrt - n_sqrt//2)


def node_class(v, h):
    return ((v[0]//h)%2, (v[1]//h)%2)


def torus_2D(n_sqrt, r):
    # axial edges of weight 1, and kept diagonals of weight r from the nodes with two odd coordinates
    G = nx.Graph()
    for i in range(n_sqrt):
        for j in range(n_sqrt):
            add_graph_weight(G, (i, j), ((i+1)%n_sqrt, j), Fraction(1))
            add_graph_weight(G, (i, j), (i, (j+1)%n_sqrt), Fraction(1))

    if r != 0:
        for i in range(1, n_sqrt, 2):
            for j in range(1, n_sqrt, 2):
                for di in [-1, 1]:
                    for dj in [-1, 1]:
                        add_graph_weight(G, (i, j), ((i+di)%n_sqrt, (j+dj)%n_sqrt), Fraction(r))
    return G


def keep_edge_2D(e1, e2, h, n_sqrt, substep, diag):
    if substep == 1:
        return not (node_class(e1, h) == (1, 1) and node_class(e2, h) == (1, 1))

    # sides of the coarse cells
    if torus_distance(e1[0], e2[0], n_sqrt) == 0 or torus_distance(e1[1], e2[1], n_sqrt) == 0:
        return True

    # diagonal between N0 and N2 of the next step
    classes = [node_class(e1, 2*h), node_class(e2, 2*h)]
    return diag and (0, 0) in classes and (1, 1) in classes


def factorise_node_2D(G, D, e_idx, h, n_sqrt, substep, diag):
    a_ij = 0
    for e in G.neighbors(e_idx):
        a_ij += G[e_idx][e]['weight']

    # Schur complement : the fill that is not kept goes to the removed edges D
    neighbours_edges_idx = list(G.neighbors(e_idx))
    for m in range(len(neighbours_edges_idx)):
        for l in range(m):
            e1 = neighbours_edges_idx[m]
            e2 = neighbours_edges_idx[l]
            w = G[e_idx][e1]['weight'] * G[e_idx][e2]['weight'] / a_ij
            if keep_edge_2D(e1, e2, h, n_sqrt, substep, diag):
                add_graph_weight(G, e1, e2, w)
            else:
                add_weight(D, e1, e2, w)
    G.remove_node(e_idx)


def in_substep_2D(v, h, substep):
    c = node_class(v, h)
    if substep == 1:
        return c[0] + c[1] == 1
    return c == (1, 1)


def factorise_torus_2D(n_sqrt, r, nbr_steps, diag=True):
    # exact : returns the edges A of the graph and the removed edges D, so that A - M = L_D
    G = torus_2D(n_sqrt, r)
    A = graph_to_edges(G)
    D = {}

    h = 1
    for k in range(nbr_steps):
        nodes = []
        for i in range(0, n_sqrt, h):
            for j in range(0, n_sqrt, h):
                nodes.append((i, j))

        for substep in [1, 2]:
            for e_idx in nodes:
                if in_substep_2D(e_idx, h, substep):
                    factorise_node_2D(G, D, e_idx, h, n_sqrt, substep, diag)
        h = 2*h

    return A, D


def myLaplacian(edges, mapping, n):
    L = np.zeros((n, n))
    for e, w in edges.items():
        L[mapping[e[0]], mapping[e[0]]] += float(w)
        L[mapping[e[1]], mapping[e[1]]] += float(w)
        L[mapping[e[0]], mapping[e[1]]] -= float(w)
        L[mapping[e[1]], mapping[e[0]]] -= float(w)
    return L


def preconditioner_torus_2D(n_sqrt, nbr_steps, diag=True):
    # floating point, from the grid : M = C_global L_H C_global^T with the Cholesky columns of the factored nodes
    G = torus_2D(n_sqrt, 0)
    for e in G.edges():
        G[e[0]][e[1]]['weight'] = float(G[e[0]][e[1]]['weight'])
    n = n_sqrt**2
    mapping = {}
    for i in range(n_sqrt):
        for j in range(n_sqrt):
            mapping[(i, j)] = i * n_sqrt + j
    L_G = myLaplacian(graph_to_edges(G), mapping, n)

    C_global = np.eye(n)
    removed_nodes = []
    h = 1
    for k in range(nbr_steps):
        nodes = []
        for i in range(0, n_sqrt, h):
            for j in range(0, n_sqrt, h):
                nodes.append((i, j))

        for substep in [1, 2]:
            C = np.eye(n)
            for e_idx in nodes:
                if in_substep_2D(e_idx, h, substep):
                    # Cholesky factorization
                    a_ij = 0
                    for e in G.neighbors(e_idx):
                        a_ij += G[e_idx][e]['weight']
                        C[mapping[e], mapping[e_idx]] = -G[e_idx][e]['weight']
                    C[mapping[e_idx], mapping[e_idx]] = a_ij
                    C[:, mapping[e_idx]] /= np.sqrt(a_ij)
                    removed_nodes.append(mapping[e_idx])
                    factorise_node_2D(G, {}, e_idx, h, n_sqrt, substep, diag)
            C_global = C_global @ C
        h = 2*h

    L_H = myLaplacian(graph_to_edges(G), mapping, n)
    for removed_idx in removed_nodes:
        L_H[removed_idx, removed_idx] = 1
    M = C_global @ L_H @ C_global.T

    return L_G, M, mapping
