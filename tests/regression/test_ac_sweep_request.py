"""AC sweep requests must generate the declared physical sample grid."""
import math
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np

import ahkab


class ACSweepRequest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = str(Path(scratch.name) / "out")
        self.circuit = ahkab.Circuit("RC frequency sweep")
        self.circuit.add_vsource("V1", "in", self.circuit.gnd, dc_value=0, ac_value=1)
        self.circuit.add_resistor("R1", "in", "out", 1000)
        self.circuit.add_capacitor("C1", "out", self.circuit.gnd, 1e-6)

    def run_ac(self, start, stop, points, sweep_type):
        analysis = ahkab.new_ac(start, stop, points, x0=None,
                                outfile=self.path, sweep_type=sweep_type)
        return ahkab.run(self.circuit, analysis)["ac"]

    def verify_response(self, result, expected_f):
        np.testing.assert_allclose(result.get_x(), expected_f, atol=1e-12)
        expected = 1 / (1 + 2j * math.pi * np.asarray(expected_f) * 1e-3)
        np.testing.assert_allclose(result["Vout"], expected, atol=2e-8)

    def test_none_selects_default_log_grid(self):
        self.verify_response(self.run_ac(10, 1000, 3, None), [10, 100, 1000])

    def test_one_exact_frequency_without_arithmetic_warning(self):
        for kind in ("LOG", "LIN"):
            with self.subTest(kind=kind), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                self.verify_response(self.run_ac(137, 137, 1, kind), [137])

    def test_invalid_requests_fail_without_creating_a_result(self):
        for start, stop, points in ((-100, -10, 3), (math.nan, 10, 3),
                                   (10, math.inf, 3), (100, 100, 0),
                                   (100, 100, -2), (10, 100, 2.5)):
            with self.subTest(start=start, stop=stop, points=points):
                with self.assertRaises(ValueError):
                    self.run_ac(start, stop, points, "LIN")
                self.assertFalse(Path(self.path + ".ac").exists())

    def test_integral_float_preserves_linear_sampling(self):
        self.verify_response(self.run_ac(10, 1000, 3.0, "lin"), [10, 505, 1000])


if __name__ == "__main__":
    unittest.main()
