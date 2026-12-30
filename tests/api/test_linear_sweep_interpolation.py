import unittest
import math

from ahkab.utilities import lin_axis_iterator


class TestLinearSweepInterpolation(unittest.TestCase):

    def test_exact_endpoints_and_consistent_access(self):
        for start, stop, count in ((0., 1., 101), (1., 0., 101),
                                   (1.e-6, 2.e-6, 37), (-5., 5., 100),
                                   (2., 2., 1)):
            with self.subTest(start=start, stop=stop, count=count):
                axis = lin_axis_iterator(start, stop, count)
                values = list(axis)
                self.assertEqual(values[0], start)
                self.assertEqual(values[-1], stop)
                self.assertEqual(values, [axis[i] for i in range(count)])

    def test_finite_interpolation_across_zero(self):
        for start, stop in ((-1.e308, 1.e308), (1.e308, -1.e308)):
            with self.subTest(start=start, stop=stop):
                axis = lin_axis_iterator(start, stop, 5)
                expected = [start, start / 2, 0., stop / 2, stop]
                self.assertEqual(list(axis), expected)
                self.assertTrue(all(math.isfinite(axis[i]) for i in range(5)))
                self.assertEqual([axis[i] for i in range(5)], expected)
