"""Periodic steady state grid normalization tests."""
import unittest
from ahkab.utilities import check_step_and_points

class TestPSSPeriodGrid(unittest.TestCase):
    def test_adapted_grid_keeps_interval_count(self):
        # The adapted step can round the recomputed ratio below the integer.
        for period, requested in [(0.7, 0.03), (1.0, 0.3),
                                  (0.03, 0.004), (0.01, 0.006),
                                  (0.03, 0.013), (0.2, 0.03)]:
            with self.subTest(period=period, requested=requested):
                expected_intervals = int(period/requested)
                points, step = check_step_and_points(step=requested, period=period)
                self.assertEqual(points, expected_intervals + 1)
                self.assertAlmostEqual((points - 1) * step, period)

    def test_step_larger_than_period(self):
        points, step = check_step_and_points(step=2.0, period=1.0)
        self.assertEqual(points, 2)
        self.assertEqual(step, 1.0)

    def test_divisible_grid(self):
        self.assertEqual(check_step_and_points(step=0.2, period=1.0), (6, 0.2))
        self.assertEqual(check_step_and_points(points=5, period=1.0), (5, 0.25))
        self.assertEqual(check_step_and_points(step=1.0, period=100.0), (101, 1.0))
        self.assertEqual(check_step_and_points(step=1.0, points=100,
                                              period=100.0), (101, 1.0))
        self.assertEqual(check_step_and_points(step=1.0, period=100.0,
                                              default_points=101), (101, 1.0))
        self.assertEqual(check_step_and_points(points=101, period=100.0), (101, 1.0))
