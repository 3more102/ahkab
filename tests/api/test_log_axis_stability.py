"""Log-sweep endpoint and numerical range regression tests."""
import unittest
import math
from ahkab.utilities import log_axis_iterator


class TestLogAxisStability(unittest.TestCase):
    def test_endpoints_and_access_consistent(self):
        for start, stop in ((1., 1000.), (1000., 1.), (1e-280, 1e280),
                            (1e280, 1e-280), (0.003, 19.7)):
            for count in (2, 3, 8, 101):
                with self.subTest(start=start, stop=stop, count=count):
                    axis = log_axis_iterator(start, stop, count)
                    values = list(axis)
                    self.assertEqual(len(values), count)
                    self.assertEqual(values[0], start)
                    self.assertEqual(values[-1], stop)
                    self.assertTrue(all(math.isfinite(x) and x > 0 for x in values))
                    self.assertEqual(values, [axis[i] for i in range(count)])
                    self.assertIsNone(axis[count])

    def test_constant_and_single_point(self):
        for count in (1, 2, 8):
            with self.subTest(count=count):
                axis = log_axis_iterator(0.7, 0.7, count)
                self.assertEqual(list(axis), [0.7] * count)

    def test_invalid_sweep(self):
        for start, stop, n in ((0, 2, 3), (-1, 2, 3), (1, float('inf'), 3),
                              (1, 2, 0), (1, 2, 1), (1, 2, 2.5)):
            with self.subTest(start=start, stop=stop, count=n):
                with self.assertRaises(ValueError):
                    log_axis_iterator(start, stop, n)


if __name__ == '__main__':
    unittest.main()
