# A domain test for the sharp Jensen gap of semiconcave functions with bounded slopes

Yitzchak Shmalo

For a convex body K, consider functions f with f - |x|^2/2 concave and with slopes bounded by the support
function h_K, and the largest Jensen gap of a probability measure mu with mean p, that is, the largest value of
the integral of f against mu minus f(p). On the whole space this largest gap is (V - m)/2, where V is the variance
of mu and m its least mean squared distance to a translate of K. We show that for strictly convex K, restricting
f to a compact convex domain P leaves the value unchanged exactly when the nearest points of the fitted translate
to the support of mu lie in P, and that this test fails to be necessary whenever the boundary of K contains a
segment. The bodies for which no domain changes the value are the bodies of constant width in the plane and the
Euclidean balls in higher dimensions; otherwise a measure with three atoms, or two when K does not have constant
width, shows the change.

## Contents

- `main.tex`, `main.pdf`: the paper. The source is self-contained (amsart, bibliography inline).
- `code/square_check.py`: exact rational check of Example 5.3 (the value 9/4, the upper bound, and the position of
  the fitted points). Output in `code/square_check.out`.
- `code/lens_check.py`: check of Example 7.1 (the gap 4 + 2^-12 on P against the whole-plane value 4, and a
  certificate on a 401 x 41 grid that the gradient lies in K). Needs NumPy. Output in `code/lens_check.out`. It is
  a check of the example and is not used in the proof.

`SHA256SUMS` lists the digests of these files.
