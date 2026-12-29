"""Regression tests for per-variable convergence diagnostics."""

import unittest

import numpy as np
from ahkab import options, utilities


class TestConvergenceDiagnostics(unittest.TestCase):
    def test_diagnostic_mask_covers_every_variable(self):
        for shape in ((4,), (4, 1), (1, 4)):
            x = np.ones(shape)
            dx = np.array([0, 0.5, 0, 0]).reshape(shape)
            residual = np.array([0, 0, 0.5, 0]).reshape(shape)
            self.assertEqual(utilities.custom_convergence_check(
                x, dx, residual, er=0, ea=0.25, eresiduum=0.25,
                debug=True), (False, [True, False, False, True]))

    def test_diagnostics_preserve_the_nondebug_decision(self):
        x = np.array([[1.0], [1.0]])
        dx = np.array([[0.25], [0]])
        residual = np.array([[0], [0.125]])
        # The normal decision uses inclusive tolerances.
        self.assertEqual(utilities.custom_convergence_check(
            x, dx, residual, er=0, ea=0.25, eresiduum=0.125,
            debug=False), (True, []))
        self.assertEqual(utilities.custom_convergence_check(
            x, dx, residual, er=0, ea=0.25, eresiduum=0.125,
            debug=True), (True, [True, True]))

    def test_top_level_passes_debug_to_both_variable_classes(self):
        x = np.ones((4, 1))
        dx = np.zeros((4, 1))
        residual = np.zeros((4, 1))
        residual[0, 0] = options.iea * 2
        residual[3, 0] = options.vea * 2
        self.assertEqual(utilities.convergence_check(
            x, dx, residual, 2, debug=False), (False, []))
        self.assertEqual(utilities.convergence_check(
            x, dx, residual, 2, debug=True),
            (False, [False, True, True, False]))
