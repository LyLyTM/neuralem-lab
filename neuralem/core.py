"""Exact small-scale simulation of Neural EM conversion.

A single-layer network scoring inputs by distance under a soft-competition
loss  L(c) = -sum_i log sum_k K(||x_i - c_k||^2)  has gradient

    dL/dc_k = sum_i w_ik (c_k - x_i),   w_ik = -2 K'(d_ik) / sum_j K(d_ij)

so every stationary point with sum_i w_ik > 0 satisfies the direct update
c_k = sum_i w_ik x_i / sum_i w_ik.  The kernel decides what w is:

* exp kernel  K(d) = exp(-beta d):        w_ik = 2 beta r_ik  (responsibility)
* Cauchy      K(d) = (1 + beta d)^-p:     w_ik ~ K(d_ik)^((p+1)/p) / S_i
* triangular  K(d) = max(0, 1 - beta d):  w_ik = 2 beta / S_i if K > 0 else 0

Only the exponential kernel makes the gradient weights equal the soft
responsibilities r_ik = K_ik / S_i.  Rational kernels keep everything in
fractions.Fraction for one exact step; iterating exactly squares denominator
bit-length each step, so fixed points are studied in float and in closed
form on symmetric configurations.
"""
from fractions import Fraction as F
from itertools import product
import math


def dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kernel_values(point, centers, beta, kernel="cauchy", p=1):
    """Exact kernel values K(||x-c_k||^2) for rational kernels."""
    out = []
    for c in centers:
        d = dist2(point, c)
        if kernel == "cauchy":
            out.append(F(1) / (1 + beta * d) ** p)
        elif kernel == "triangular":
            out.append(max(F(0), 1 - beta * d))
        else:
            raise ValueError(kernel)
    return out


def responsibilities(points, centers, beta, kernel="cauchy", p=1):
    rows = []
    for x in points:
        ks = kernel_values(x, centers, beta, kernel, p)
        s = sum(ks)
        rows.append([k / s if s else F(0) for k in ks])
    return rows


def grad_weights(points, centers, beta, kernel="cauchy", p=1):
    """Exact w_ik up to the common positive factor 2*beta (cauchy p=1 and
    triangular).  For cauchy p>1 the weight K^((p+1)/p)/S is irrational in
    general, so only p=1 is exact; see grad_weight_exponent."""
    if kernel == "cauchy" and p != 1:
        raise ValueError("exact grad weights only for p=1")
    rows = []
    for x in points:
        ks = kernel_values(x, centers, beta, kernel, p)
        s = sum(ks)
        if kernel == "cauchy":
            rows.append([k * k / s if s else F(0) for k in ks])
        else:  # triangular: -K'(d) = beta inside support, 0 outside
            rows.append([(F(1) / s if k > 0 else F(0)) if s else F(0)
                         for k in ks])
    return rows


def grad_weight_exponent(p):
    """For K(d)=(1+beta d)^-p, -K'(d) = p*beta*K(d)^((p+1)/p)."""
    return F(p + 1, p)


def direct_update(points, centers, beta, kernel="cauchy", p=1, mode="grad"):
    """One exact M-step.  mode='grad' solves the stationarity equation for
    frozen weights; mode='resp' is the naive responsibility-weighted mean,
    which only coincides for the exponential kernel.  A center with zero
    total weight (dead cluster) is returned unchanged: every position is
    stationary for it."""
    if mode == "grad":
        w = grad_weights(points, centers, beta, kernel, p)
    elif mode == "resp":
        w = responsibilities(points, centers, beta, kernel, p)
    else:
        raise ValueError(mode)
    out = []
    for k, c in enumerate(centers):
        total = sum(w[i][k] for i in range(len(points)))
        if total == 0:
            out.append(tuple(c))
        else:
            out.append(tuple(
                sum(w[i][k] * points[i][j] for i in range(len(points))) / total
                for j in range(len(points[0]))))
    return out


def stationarity_residual(points, centers, beta, kernel="cauchy", p=1):
    """Exact sum_i w_ik (c_k - x_i) per center (proportional to gradient)."""
    w = grad_weights(points, centers, beta, kernel, p)
    return [tuple(sum(w[i][k] * (centers[k][j] - points[i][j])
                       for i in range(len(points)))
                  for j in range(len(points[0])))
            for k in range(len(centers))]


def hard_oracle(points, k):
    """Exhaustive exact hard k-means: minimum SSE and an assignment."""
    best = None
    for assign in product(range(k), repeat=len(points)):
        if len(set(assign)) < k:
            continue
        sse = F(0)
        for c in range(k):
            mem = [points[i] for i in range(len(points)) if assign[i] == c]
            mu = tuple(sum(m[j] for m in mem) / len(mem)
                       for j in range(len(points[0])))
            sse += sum(dist2(m, mu) for m in mem)
        if best is None or sse < best[0]:
            best = (sse, assign)
    return best


def symmetric_cauchy_fixed_c2(a, beta):
    """Points +-a, centers +-c, resp-weighted Cauchy (p=1) map
    c' = 2 beta a^2 c / (1 + beta (a^2 + c^2)).  Nonzero fixed points have
    c^2 = a^2 - 1/beta, existing iff beta a^2 > 1; c=0 is always fixed and
    its slope 2 beta a^2/(1+beta a^2) crosses 1 at the same threshold."""
    return a * a - F(1) / beta


def symmetric_cauchy_map(c, a, beta):
    return 2 * beta * a * a * c / (1 + beta * (a * a + c * c))


def weighted_median_interval(values, weights):
    """L1 (soft k-medians) stationarity: sum w_i sign(c - x_i) contains 0
    exactly on a closed interval; returns its endpoints (exact)."""
    pairs = sorted(zip(values, weights))
    total = sum(weights)
    lo = hi = None
    cum = F(0)
    for v, w in pairs:
        if cum <= total / 2 <= cum + w:
            if lo is None:
                lo = v
            hi = v
        cum += w
    return lo, hi


def spherical_direction(points, weights):
    """K-Attention key update: unit-norm center stationarity with Lagrange
    multiplier gives direction proportional to the weighted mean; returned
    unnormalized (exact), plus its squared norm."""
    dim = len(points[0])
    mean = tuple(sum(weights[i] * points[i][j] for i in range(len(points)))
                 for j in range(dim))
    return mean, sum(v * v for v in mean)


def kernel_regression(values, weights):
    """K-Attention value update: exact weighted mean of values."""
    return sum(w * v for v, w in zip(values, weights)) / sum(weights)


def weighted_covariance(points, weights):
    dim = len(points[0])
    total = sum(weights)
    return [[sum(weights[i] * points[i][a] * points[i][b]
                 for i in range(len(points))) / total
             for b in range(dim)] for a in range(dim)]


def line_cluster_eigen(cov):
    """Soft k-lines stationarity: direction is the top eigenvector of the
    weighted covariance.  Returns (trace, determinant, discriminant) of the
    2x2 case; eigenvalues are rational iff the discriminant is a square."""
    tr = cov[0][0] + cov[1][1]
    det = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0]
    return tr, det, tr * tr - 4 * det


def is_square_fraction(x):
    if x < 0:
        return False
    n, d = x.numerator, x.denominator
    rn, rd = math.isqrt(n), math.isqrt(d)
    return rn * rn == n and rd * rd == d


# ---- float dynamics: EM direct update vs gradient descent (exp kernel) ----

def _resp_float(points, centers, beta):
    rows = []
    for x in points:
        ds = [sum((x[j] - c[j]) ** 2 for j in range(len(x))) for c in centers]
        m = min(ds)
        es = [math.exp(-beta * (d - m)) for d in ds]
        s = sum(es)
        rows.append([e / s for e in es])
    return rows


def em_float(points, centers, beta, tol=1e-12, max_iter=10000):
    centers = [list(c) for c in centers]
    for it in range(1, max_iter + 1):
        r = _resp_float(points, centers, beta)
        new = []
        for k in range(len(centers)):
            w = sum(r[i][k] for i in range(len(points)))
            new.append([sum(r[i][k] * points[i][j] for i in range(len(points))) / w
                        for j in range(len(points[0]))])
        delta = max(abs(new[k][j] - centers[k][j])
                    for k in range(len(centers)) for j in range(len(points[0])))
        centers = new
        if delta < tol:
            return it, centers
    return -1, centers


def gd_float(points, centers, beta, eta, tol=1e-10, max_iter=200000):
    """Gradient descent on -sum log sum exp(-beta d).  Returns iteration
    count, or -1 on divergence (|c| > 1e6)."""
    centers = [list(c) for c in centers]
    for it in range(1, max_iter + 1):
        r = _resp_float(points, centers, beta)
        grad = [[sum(2 * beta * r[i][k] * (centers[k][j] - points[i][j])
                     for i in range(len(points)))
                 for j in range(len(points[0]))] for k in range(len(centers))]
        step = max(abs(eta * g) for row in grad for g in row)
        for k in range(len(centers)):
            for j in range(len(points[0])):
                centers[k][j] -= eta * grad[k][j]
        if max(abs(v) for c in centers for v in c) > 1e6:
            return -1, centers
        if step < tol:
            return it, centers
    return -2, centers


def loss_float(points, centers, beta):
    total = 0.0
    for x in points:
        ds = [sum((x[j] - c[j]) ** 2 for j in range(len(x))) for c in centers]
        m = min(ds)
        total += beta * m - math.log(sum(math.exp(-beta * (d - m)) for d in ds))
    return total
