"""Numerical check of the lens example (Example 7.1): the gap 4 + 2^-12 on P against the whole-plane value 4.

K is the intersection of the closed disks of radius sqrt(10) about w0 = (2,-2) and -w0, z = (1,1),
P = [-5,5] x [-1/4,1/4], mu = (delta_{x+} + delta_{x-})/2 with x+- = (+-5,0), delta = 2^-12, and

    H(u) = |u|^2/2 + max{ h_K(u), z.u + delta b(u), -z.u + delta b(u) },   f = Q - H^*.

H - |u|^2/4 is convex, so u is the maximiser of x.u - H(u) as soon as x lies in the subdifferential of H at u, and
then grad f(x) = x - u.  No optimiser is used: each point is certified by exhibiting its maximiser.
  (1) whole-plane value J = 4 from the fitted translate 0;
  (2) f(0) = 0 and f(x+-) = 4 + delta, so the gap of f is 4 + delta;
  (3) on a 401 x 41 grid of P, grad f(x) lies in K.  Candidates for the maximiser: u = x - Pi_K(x) (support branch)
      and u = x -+ z (added branches), valid where that branch is active and b is locally constant; points where the
      support branch ties with an added branch at |u| >= 1/4 are certified by solving for the tie direction.
This script checks the example; the proof in the paper does not use it.
"""
import numpy as np
from scipy.optimize import brentq

R = np.sqrt(10.0)
w0 = np.array([2.0, -2.0])
z = np.array([1.0, 1.0])
delta = 1.0 / 4096
TOL = 1e-12


def inK(k, tol=1e-9):
    return np.linalg.norm(k - w0) <= R + tol and np.linalg.norm(k + w0) <= R + tol


def hK(u):
    n = np.linalg.norm(u)
    if n == 0:
        return 0.0
    c = [z, -z] + [ctr + R * u / n for ctr in (w0, -w0) if inK(ctr + R * u / n)]
    return max(float(k @ u) for k in c)


def s_of(n):
    """A point of F_K(n) (unique off the corners' normal cones)."""
    c = [z, -z] + [ctr + R * n for ctr in (w0, -w0) if inK(ctr + R * n)]
    return max(c, key=lambda k: float(k @ n))


def b(u):
    a = np.linalg.norm(u)
    if a <= 0.125:
        return 0.0
    if a >= 0.25:
        return 1.0
    t = 8 * a - 1
    return 3 * t * t - 2 * t ** 3


def H(u):
    return 0.5 * u @ u + max(hK(u), z @ u + delta * b(u), -z @ u + delta * b(u))


def projK(x):
    if inK(x):
        return x.copy()
    best = None
    for ctr, oth in ((w0, -w0), (-w0, w0)):
        k = ctr + R * (x - ctr) / np.linalg.norm(x - ctr)
        if np.linalg.norm(k - oth) <= R + 1e-12 and (best is None or np.linalg.norm(x - k) < np.linalg.norm(x - best)):
            best = k
    for k in (z, -z):
        if best is None or np.linalg.norm(x - k) < np.linalg.norm(x - best):
            best = k
    return best


def branches(u):
    return {"support": hK(u), "+z": z @ u + delta * b(u), "-z": -(z @ u) + delta * b(u)}


def certify_simple(x):
    """Return the branch whose candidate maximiser is valid at x, or None."""
    for name, u in (("support", x - projK(x)), ("+z", x - z), ("-z", x + z)):
        br = branches(u)
        others = max(t for k, t in br.items() if k != name)
        if 1 / 8 < np.linalg.norm(u) < 1 / 4 and not (name == "support" and br[name] > others + TOL):
            continue  # grad b is nonzero in the shell: only a strictly active support branch certifies there
        if br[name] >= others - TOL:
            return name
    return None


def certify_tie(x):
    """Tie of the support branch with the branch of w = +-z on the ray u = rho n, rho = delta/(h_K(n) - w.n).
    There the subdifferential of H is u + [w, s(n)], so x is certified iff x - u lies on that segment."""
    for w in (z, -z):
        def parts(th):
            n = np.array([np.cos(th), np.sin(th)])
            gap = hK(n) - w @ n
            if gap <= 0:
                return None
            rho = delta / gap
            y = x - rho * n
            d = s_of(n) - w
            return n, rho, y, d, (y - w)[0] * d[1] - (y - w)[1] * d[0]
        ths = np.linspace(-np.pi, np.pi, 4001)
        vals = [parts(t) for t in ths]
        for i in range(len(ths) - 1):
            a, c = vals[i], vals[i + 1]
            if a is None or c is None or np.sign(a[4]) == np.sign(c[4]):
                continue
            th = brentq(lambda t: parts(t)[4], ths[i], ths[i + 1], xtol=1e-15)
            n, rho, y, d, _ = parts(th)
            if np.linalg.norm(d) < 1e-14:
                continue
            t = float((y - w) @ d / (d @ d))
            u = rho * n
            third = (-w) @ u + delta * b(u)
            if -1e-9 <= t <= 1 + 1e-9 and rho >= 0.25 and third <= hK(u) + TOL:
                return float(np.linalg.norm(y - (w + t * d)))
    return None


if __name__ == "__main__":
    xp, xm = np.array([5.0, 0.0]), np.array([-5.0, 0.0])
    # (1) whole-plane value
    rp, rm = xp - projK(xp), xm - projK(xm)
    J = (25 - (rp @ rp + rm @ rm) / 2) / 2
    print(f"(1) Pi_K(x+-) = {projK(xp).tolist()}, {projK(xm).tolist()}; residuals cancel: {(rp + rm).tolist()}; J = {J:.12f}")
    # (2) the values of f
    up = np.array([4.0, -1.0])
    br = branches(up)
    assert br["+z"] > max(br["support"], br["-z"]) and np.allclose(up + z, xp)  # u = r+ is the maximiser at x+
    fp = 0.5 * xp @ xp - (xp @ up - H(up))
    print(f"(2) branches at r+ = {[round(float(t), 9) for t in br.values()]}; f(x+) = {fp:.12f}; 4 + delta = {4 + delta:.12f}; "
          f"H(0) = {H(np.zeros(2))}, so f(0) = 0; gap = {fp:.12f} (f(x-) = f(x+) by symmetry)")
    # (3) gradient in K on a grid of P
    counts, ties, fails, worst = {"support": 0, "+z": 0, "-z": 0}, 0, [], 0.0
    for x1 in np.linspace(-5, 5, 401):
        for x2 in np.linspace(-0.25, 0.25, 41):
            x = np.array([x1, x2])
            name = certify_simple(x)
            if name is not None:
                counts[name] += 1
                continue
            res = certify_tie(x)
            if res is None:
                fails.append(x)
            else:
                ties += 1
                worst = max(worst, res)
    print(f"(3) 401 x 41 grid of P: certified by candidate {counts}, as ties {ties} (largest segment residual "
          f"{worst:.1e}); uncertified {len(fails)}")
    for x in fails[:10]:
        print("    uncertified x =", x.round(5).tolist())
