"""Regression tests for the trapezoidal method's history contract."""
import unittest

import numpy as np

from ahkab.trap import get_df


class TrapezoidalHistoryTests(unittest.TestCase):
    def test_malformed_history_reports_value_error(self):
        row = (2., np.array([[4.]]), np.array([[4.]]))
        for history, predict in (([], False), ([row, row], True),
                                 ([row, (1.,), row], True),
                                 ([row, row, (0.,)], True)):
            with self.subTest(history=history, predict=predict), self.assertRaises(ValueError):
                get_df(history, .25, predict=predict)

    def test_quadratic_prediction_and_one_record_derivative(self):
        history = [(t, np.array([[t*t]]), np.array([[2*t]])) for t in (2., 1., 0.)]
        c1, c0, _, prediction, _ = get_df(history, .25)
        np.testing.assert_allclose(prediction, [[2.25**2]])
        np.testing.assert_allclose(c1 * prediction + c0, [[4.5]])
        self.assertIsNone(get_df(history[:1], .25, predict=False)[3])
