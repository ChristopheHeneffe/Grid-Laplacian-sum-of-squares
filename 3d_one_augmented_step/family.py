# One augmented step in 3D (Theorem 8.3), without the factor 4/3 : the certified constants, the matrices at the levels 0..3
# and on the box, their tensor Bernstein coefficients, and the invariance of the box under the recursion of Proposition 8.2 (exact
# interval arithmetic). P(r_f, r_b) = (12 r_f + 10)(Lambda M - A) is a polynomial of degree <= 2 in r_f and <= 1 in r_b (3 deg_2 = 12 r_f + 10 is
# the denominator of the weights of the N2 substep, the weights of the N3 substep are affine in r_b), checked exactly at extra points.
import os
import sys
from math import comb
from fractions import Fraction
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'preconditioner'))
from scheme3d import factorise_torus_3D, combine_edges, P_edges, levels_3D

n_loc = 8
scale = Fraction(1)      # no factor on the kept fill of the third substep (the step of Theorem 8.1 has 4/3)
# Lambda_j, certified at the exact parameters of the levels j = 0..3
Lambda_levels = {0: Fraction(3357, 1000), 1: Fraction(27195, 10000), 2: Fraction(2669, 1000), 3: Fraction(26688, 10000)}
# Lambda_j for every j >= 4, certified on the box B_4 = [r_f-, r_f+] x [r_b-, r_b+], which contains the parameters of the level 4
Lambda_box = Fraction(26688, 10000)
box = (Fraction(27691, 100000), Fraction(27697, 100000), Fraction(8251, 100000), Fraction(8254, 100000))
box_start = 4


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


def check_bernstein(P_ik, B, points):
    f0, f1, b0, b1 = box
    for (rf, rb) in points:
        mu_f = (rf - f0) / (f1 - f0)
        mu_b = (rb - b0) / (b1 - b0)
        terms_P = []
        terms_B = []
        for i in range(3):
            for k in range(2):
                terms_P.append((rf**i * rb**k, P_ik[(i, k)]))
                bernstein = comb(2, i) * mu_f**i * (1 - mu_f)**(2 - i) * comb(1, k) * mu_b**k * (1 - mu_b)**(1 - k)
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
