"""Benchmark tables for neuralem-lab (stdlib only, exact where stated)."""
import math
import sys
from fractions import Fraction as F

sys.path.insert(0, ".")
from neuralem.core import (  # noqa: E402
    responsibilities, direct_update, hard_oracle, em_float, gd_float,
    loss_float, symmetric_cauchy_fixed_c2, weighted_median_interval,
    spherical_direction, kernel_regression, weighted_covariance,
    line_cluster_eigen, is_square_fraction,
)

PTS = [(F(0), F(0)), (F(1), F(0)), (F(0), F(1)),
       (F(4), F(4)), (F(5), F(4)), (F(4), F(5)), (F(2), F(2))]
CENS = [(F(0), F(0)), (F(5), F(5))]
PF = [(float(x), float(y)) for x, y in PTS]
CF = [[0.0, 0.0], [5.0, 5.0]]


def table(title):
    print(f"\n== {title} ==")


table("1. One exact step: resp-weighted vs grad-weighted (Cauchy p=1, beta=1)")
for mode in ("resp", "grad"):
    new = direct_update(PTS, CENS, F(1), mode=mode)
    print(mode, [(round(float(a), 4), round(float(b), 4)) for a, b in new])

table("2. Hard oracle (exact) vs soft fixed points by beta (exp kernel)")
sse, assign = hard_oracle(PTS, 2)
print("oracle SSE", sse, float(sse), "assign", assign)
for beta in (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 16, 64):
    it, cens = em_float(PF, CF, float(beta))
    hard = [0 if sum((x[j] - cens[0][j]) ** 2 for j in range(2))
            <= sum((x[j] - cens[1][j]) ** 2 for j in range(2)) else 1
            for x in PF]
    print(f"beta={beta:<6} EM iters={it:<4} centers="
          f"{[[round(v, 4) for v in c] for c in cens]} hard={hard}")

table("3. EM direct update vs gradient descent iterations (exp kernel)")
for beta in (0.25, 1.0, 4.0, 16.0):
    em_it, em_c = em_float(PF, CF, beta)
    row = [f"beta={beta} EM={em_it} loss={loss_float(PF, em_c, beta):.6f}"]
    for eta in (0.01, 0.05, 0.1, 0.2, 0.5):
        gd_it, _ = gd_float(PF, CF, beta, eta)
        row.append(f"GD eta={eta}:{'diverge' if gd_it < 0 else gd_it}")
    print("  ".join(row))

table("4. Symmetric bifurcation, points +-a (exact c^2 = a^2 - 1/beta)")
for a in (F(1), F(2), F(3)):
    for beta in (F(1, 16), F(1, 9), F(1, 4), F(1), F(4)):
        c2 = symmetric_cauchy_fixed_c2(a, beta)
        print(f"a={a} beta={beta} beta*a^2={float(beta * a * a):.3f} "
              f"c^2={c2} {'split' if c2 > 0 else 'collapsed only'}")

table("5. Dead cluster: triangular vs Cauchy (exact, center at (100,100))")
cens = [(F(0), F(0)), (F(100), F(100))]
print("triangular step:", direct_update(PTS, cens, F(1),
                                        kernel="triangular", mode="grad")[1])
new = direct_update(PTS, cens, F(1), mode="grad")[1]
print("cauchy step:    ", (round(float(new[0]), 4), round(float(new[1]), 4)))

table("6. L1 soft k-medians: stationarity interval (exact)")
print("values 0,1,10 w=1:", weighted_median_interval([F(0), F(1), F(10)],
                                                     [F(1)] * 3))
print("values 0,2   w=1:", weighted_median_interval([F(0), F(2)], [F(1)] * 2))

table("7. K-Attention: spherical key direction + value kernel regression")
pts = [(F(1), F(0)), (F(0), F(1)), (F(3, 5), F(4, 5))]
w = [F(1), F(1), F(2)]
direction, norm2 = spherical_direction(pts, w)
print("direction (unnormalized)", direction, "norm^2", norm2,
      "value", kernel_regression([F(10), F(20), F(30)], w))

table("8. Soft k-lines: eigenvalue discriminant rationality (exact)")
pts = [(F(2), F(0)), (F(0), F(1)), (F(1), F(1))]
cov = weighted_covariance(pts, [F(1)] * 3)
tr, det, disc = line_cluster_eigen(cov)
print("trace", tr, "det", det, "discriminant", disc,
      "rational eigenvalues:", is_square_fraction(disc))
