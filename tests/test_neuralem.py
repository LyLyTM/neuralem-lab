import math
import unittest
from fractions import Fraction as F

from neuralem.core import (
    dist2, responsibilities, grad_weights, grad_weight_exponent,
    direct_update, stationarity_residual, hard_oracle,
    symmetric_cauchy_fixed_c2, symmetric_cauchy_map,
    weighted_median_interval, spherical_direction, kernel_regression,
    weighted_covariance, line_cluster_eigen, is_square_fraction,
    em_float, gd_float, loss_float,
)

PTS = [(F(0), F(0)), (F(1), F(0)), (F(0), F(1)),
       (F(4), F(4)), (F(5), F(4)), (F(4), F(5)), (F(2), F(2))]
CENS = [(F(0), F(0)), (F(5), F(5))]
PF = [(float(x), float(y)) for x, y in PTS]
CF = [[0.0, 0.0], [5.0, 5.0]]


class TestExactWeights(unittest.TestCase):
    def test_responsibility_rows_sum_to_one(self):
        for row in responsibilities(PTS, CENS, F(1)):
            self.assertEqual(sum(row), 1)

    def test_grad_weights_are_kernel_squared_over_sum(self):
        w = grad_weights(PTS, CENS, F(1))
        r = responsibilities(PTS, CENS, F(1))
        # w_ik / r_ik = K_ik, so ratio of ratios is K_i0/K_i1 = r_i0/r_i1
        for i in range(len(PTS)):
            self.assertEqual(w[i][0] / w[i][1], (r[i][0] / r[i][1]) ** 2)

    def test_exponent_formula(self):
        self.assertEqual(grad_weight_exponent(1), 2)
        self.assertEqual(grad_weight_exponent(2), F(3, 2))
        self.assertEqual(grad_weight_exponent(3), F(4, 3))

    def test_resp_and_grad_updates_differ(self):
        resp = direct_update(PTS, CENS, F(1), mode="resp")
        grad = direct_update(PTS, CENS, F(1), mode="grad")
        self.assertNotEqual(resp, grad)
        # gradient weights concentrate more: centers move further inward
        self.assertLess(grad[0][0], resp[0][0])
        self.assertGreater(grad[1][0], resp[1][0])

    def test_direct_update_zeroes_frozen_residual(self):
        # After one grad-mode step, residual with weights frozen at the old
        # centers is exactly zero by construction of the weighted mean.
        w = grad_weights(PTS, CENS, F(1))
        new = direct_update(PTS, CENS, F(1), mode="grad")
        for k in range(2):
            for j in range(2):
                self.assertEqual(
                    sum(w[i][k] * (new[k][j] - PTS[i][j]) for i in range(len(PTS))),
                    0)

    def test_duplicate_centers_are_stationary_saddle(self):
        mean = tuple(sum(p[j] for p in PTS) / len(PTS) for j in range(2))
        self.assertEqual(mean, (F(16, 7), F(16, 7)))
        # resp-weighted (exp-kernel) update keeps duplicate centers at the
        # mean exactly, since r = 1/2 for every point...
        self.assertEqual(direct_update(PTS, [mean, mean], F(1), mode="resp"),
                         [mean, mean])
        # ...but Cauchy grad weights depend on distance, so the mean is NOT
        # stationary: residual is nonzero and the update moves inward.
        res = stationarity_residual(PTS, [mean, mean], F(1))
        self.assertNotEqual(res[0], (F(0), F(0)))
        moved = direct_update(PTS, [mean, mean], F(1), mode="grad")
        self.assertNotEqual(moved[0], mean)
        # ...but splitting them lowers the hard SSE oracle value 41/6
        sse, _ = hard_oracle(PTS, 2)
        self.assertLess(sse, sum(dist2(p, mean) for p in PTS))

    def test_dead_cluster_triangular_exact(self):
        cens = [(F(0), F(0)), (F(100), F(100))]
        new = direct_update(PTS, cens, F(1), kernel="triangular", mode="grad")
        self.assertEqual(new[1], (F(100), F(100)))  # zero weight, frozen
        r = responsibilities(PTS, cens, F(1), kernel="triangular")
        self.assertTrue(all(row[1] == 0 for row in r))

    def test_cauchy_far_center_still_moves(self):
        cens = [(F(0), F(0)), (F(100), F(100))]
        new = direct_update(PTS, cens, F(1), mode="grad")
        self.assertNotEqual(new[1], (F(100), F(100)))
        self.assertLess(new[1][0], 100)


class TestSymmetricBifurcation(unittest.TestCase):
    def test_fixed_point_formula(self):
        self.assertEqual(symmetric_cauchy_fixed_c2(F(2), F(1)), 3)
        self.assertEqual(symmetric_cauchy_fixed_c2(F(2), F(1, 4)), 0)
        self.assertLess(symmetric_cauchy_fixed_c2(F(2), F(1, 8)), 0)

    def test_map_fixed_at_sqrt3(self):
        c = math.sqrt(3)
        self.assertAlmostEqual(float(symmetric_cauchy_map(F(1732, 1000), F(2), F(1))),
                               c, places=2)

    def test_slope_at_zero_crosses_one_at_threshold(self):
        for beta, expect_gt in [(F(1, 8), False), (F(1, 4), None), (F(1), True)]:
            slope = 2 * beta * 4 / (1 + beta * 4)
            if expect_gt is None:
                self.assertEqual(slope, 1)
            elif expect_gt:
                self.assertGreater(slope, 1)
            else:
                self.assertLess(slope, 1)


class TestOracleAndLimits(unittest.TestCase):
    def test_hard_oracle(self):
        sse, assign = hard_oracle(PTS, 2)
        self.assertEqual(sse, F(41, 6))
        self.assertEqual(assign, (0, 0, 0, 1, 1, 1, 0))  # bridge -> cluster 0

    def test_soft_limit_recovers_hard_centers(self):
        _, cens = em_float(PF, CF, 64.0)
        self.assertAlmostEqual(cens[0][0], 0.75, places=9)
        self.assertAlmostEqual(cens[1][0], 13 / 3, places=9)

    def test_small_beta_collapses_to_global_mean(self):
        _, cens = em_float(PF, CF, 0.05)
        for c in cens:
            self.assertAlmostEqual(c[0], 16 / 7, places=6)
            self.assertAlmostEqual(c[1], 16 / 7, places=6)

    def test_em_beats_gd_and_gd_diverges(self):
        em_it, _ = em_float(PF, CF, 1.0)
        gd_it, _ = gd_float(PF, CF, 1.0, 0.05)
        self.assertLess(em_it, gd_it // 5)
        self.assertEqual(gd_float(PF, CF, 1.0, 0.5)[0], -1)
        self.assertEqual(gd_float(PF, CF, 16.0, 0.05)[0], -1)

    def test_em_and_gd_reach_same_loss(self):
        _, em_c = em_float(PF, CF, 1.0)
        _, gd_c = gd_float(PF, CF, 1.0, 0.05)
        self.assertAlmostEqual(loss_float(PF, em_c, 1.0),
                               loss_float(PF, gd_c, 1.0), places=6)


class TestGeometryVariants(unittest.TestCase):
    def test_weighted_median_interval(self):
        lo, hi = weighted_median_interval(
            [F(0), F(1), F(10)], [F(1), F(1), F(1)])
        self.assertEqual((lo, hi), (F(1), F(1)))
        lo, hi = weighted_median_interval(
            [F(0), F(2)], [F(1), F(1)])
        self.assertEqual((lo, hi), (F(0), F(2)))  # whole interval optimal

    def test_spherical_direction_and_value_regression(self):
        pts = [(F(1), F(0)), (F(0), F(1)), (F(3, 5), F(4, 5))]
        w = [F(1), F(1), F(2)]
        direction, norm2 = spherical_direction(pts, w)
        self.assertEqual(direction, (F(11, 5), F(13, 5)))
        self.assertEqual(norm2, F(290, 25))
        self.assertEqual(kernel_regression([F(10), F(20), F(30)], w), F(45, 2))

    def test_line_cluster_eigenvalue_irrational(self):
        pts = [(F(2), F(0)), (F(0), F(1)), (F(1), F(1))]
        cov = weighted_covariance(pts, [F(1), F(1), F(1)])
        tr, det, disc = line_cluster_eigen(cov)
        self.assertFalse(is_square_fraction(disc))  # no rational direct update
        self.assertGreater(disc, 0)

    def test_square_fraction(self):
        self.assertTrue(is_square_fraction(F(9, 4)))
        self.assertFalse(is_square_fraction(F(2)))
        self.assertFalse(is_square_fraction(F(-1)))


if __name__ == "__main__":
    unittest.main()
