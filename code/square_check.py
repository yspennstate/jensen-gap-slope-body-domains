"""Exact check of the flat-face example: K = [-1,1]^2, sites (2,1), (3,-1), (-5/2,0) with weights 1/4, 1/4, 1/2.

Prints the mean, the variance, the mean squared residual, the whole-plane value J = 9/4, the values of
f_0 = Q - dist(., K)^2/2 at the sites and at the mean, and checks that the fitted points (1,1) and (1,-1) lie outside
P_0 = conv{sites, (1,0), (-1,0), (2,-1)} while the gap of f_0 equals J.  All arithmetic is in rationals.
"""
from fractions import Fraction as Fr

X = [(Fr(2), Fr(1)), (Fr(3), Fr(-1)), (Fr(-5, 2), Fr(0))]
W = [Fr(1, 4), Fr(1, 4), Fr(1, 2)]


def proj(x):
    return tuple(max(Fr(-1), min(Fr(1), c)) for c in x)


def sq(u):
    return sum(c * c for c in u)


def sub(a, b):
    return tuple(p - q for p, q in zip(a, b))


p = tuple(sum(w * x[i] for w, x in zip(W, X)) for i in range(2))
V = sum(w * sq(sub(x, p)) for w, x in zip(W, X))
res = [sub(x, proj(x)) for x in X]
mres = tuple(sum(w * r[i] for w, r in zip(W, res)) for i in range(2))
D = sum(w * sq(r) for w, r in zip(W, res))
J = (V - D) / 2
f0 = lambda x: sq(x) / 2 - sq(sub(x, proj(x))) / 2
gap = sum(w * f0(x) for w, x in zip(W, X)) - f0(p)
print("mean", p, "variance", V, "mean residual", mres, "mean squared residual", D)
print("J =", J, "; f0 at sites", [f0(x) for x in X], "f0(mean)", f0(p), "gap of f0", gap)
assert p == (0, 0) and mres == (0, 0) and V == Fr(55, 8) and D == Fr(19, 8) and J == Fr(9, 4) and gap == J

# P_0 and the two fitted points: point-in-convex-polygon test by orientation against the hull edges
pts = X + [(Fr(1), Fr(0)), (Fr(-1), Fr(0)), (Fr(2), Fr(-1))]


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def hull(ps):
    ps = sorted(set(ps))
    lo, up = [], []
    for q in ps:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(ps):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return lo[:-1] + up[:-1]


Hh = hull(pts)
inside = lambda q: all(cross(Hh[i], Hh[(i + 1) % len(Hh)], q) >= 0 for i in range(len(Hh)))
print("hull of P_0:", Hh)
for foot in [(Fr(1), Fr(1)), (Fr(1), Fr(-1))]:
    print("fitted point", foot, "in P_0:", inside(foot))
    assert not inside(foot)
print("all exact checks passed")

# Upper bound on P_0 (so J_{P_0} = J although two fitted points lie outside it).  For admissible f on P_0 (f - Q concave, directed
# bound f(y) - f(x) <= h_K(y - x)), with m = (1,0), d = (-1,0), n = (1,0), R = 1:
#   (f(a+Rn) + f(b+Rn))/2 <= f(m+Rn) + |a-b|^2/8      quadratic Jensen on [a+Rn, b+Rn], midpoint m+Rn
#   f(x2) <= f(b+Rn) + R h_K(n),  f(m+Rn) <= f(m) + R h_K(n),  f(x3) <= f(d) + (3/2) R h_K(-n)
#   (f(m) + f(d))/2 <= f(p) + |m-d|^2/8                quadratic Jensen on [m, d], midpoint p
# Weights 1/4, 1/4, 1/2 give gap <= |m-d|^2/8 + (1/2)[|a-b|^2/8 + (3/2) R h_K(n) + (3/2) R h_K(-n)].
a, b_, m, d, n, R = (Fr(1), Fr(1)), (Fr(1), Fr(-1)), (Fr(1), Fr(0)), (Fr(-1), Fr(0)), (Fr(1), Fr(0)), Fr(1)
hK = lambda u: abs(u[0]) + abs(u[1])
add = lambda u, w, t=Fr(1): tuple(p_ + t * q for p_, q in zip(u, w))
assert add(a, n, R) == X[0] and add(b_, n, 2 * R) == X[1] and add(d, n, -Fr(3, 2) * R) == X[2]
assert tuple((u + w) / 2 for u, w in zip(m, d)) == p
for q in (m, d, add(m, n, R), add(b_, n, R)):          # every point the chain uses lies in P_0
    assert inside(q), q
ub = sq(sub(m, d)) / 8 + Fr(1, 2) * (sq(sub(a, b_)) / 8 + Fr(3, 2) * R * hK(n) + Fr(3, 2) * R * hK(tuple(-c for c in n)))
print("upper bound on P_0 from the chain:", ub)
assert ub == J
print("J_{P_0} = J = 9/4 with both fitted points of the right-hand atoms outside P_0")
