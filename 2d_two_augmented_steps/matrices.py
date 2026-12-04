# Exact matrices of two augmented steps in 2D (Theorem 7.4), without reweighting :
#   P(r) = (19+16r)(L_ax + r L_dg) - 32(1+r)(R_0 + r R_1) = P0 + r P1 + r^2 P2,
# and its Bernstein coefficients on [0, 1/3] : B0 = P(0), B1 = P0 + P1/6, B2 = P(1/3). Edge weights on the torus of side n_sqrt (multiple of 8).
import os
import sys
from fractions import Fraction
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'preconditioner'))
from scheme2d import factorise_torus_2D, combine_edges


def basis_matrices(n_sqrt):
    # in units of a_j : A = L_ax + r L_dg and L_D = R_0 + r R_1, from the construction at r = 0 and r = 1
    A_r0, D_r0 = factorise_torus_2D(n_sqrt, 0, 2)
    A_r1, D_r1 = factorise_torus_2D(n_sqrt, 1, 2)
    L_ax = A_r0
    L_dg = combine_edges([(1, A_r1), (-1, A_r0)])
    R_0 = D_r0
    R_1 = combine_edges([(1, D_r1), (-1, D_r0)])
    return L_ax, L_dg, R_0, R_1


def get_matrix(name, n_sqrt=16):
    L_ax, L_dg, R_0, R_1 = basis_matrices(n_sqrt)
    P0 = combine_edges([(19, L_ax), (-32, R_0)])
    P1 = combine_edges([(16, L_ax), (19, L_dg), (-32, R_0), (-32, R_1)])
    P2 = combine_edges([(16, L_dg), (-32, R_1)])
    if name == 'B0':
        return P0
    if name == 'B1':
        return combine_edges([(1, P0), (Fraction(1, 6), P1)])
    if name == 'B2':
        return combine_edges([(1, P0), (Fraction(1, 3), P1), (Fraction(1, 9), P2)])
