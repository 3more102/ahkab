"""Check Ahkab's stamped diode conductance against its current law."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import ahkab
from ahkab import ac, constants


class DiodeJacobian(unittest.TestCase):
    def make_circuit(self, bias, area, **parameters):
        circuit = ahkab.Circuit("Diode Jacobian")
        circuit.add_vsource("V1", "n", circuit.gnd, dc_value=bias, ac_value=1)
        circuit.add_model("diode", "test", parameters)
        circuit.add_diode("D1", "n", circuit.gnd, "test",
                          Area=area, T=constants.Tref)
        return circuit

    def check_derivative(self, voltage, area, **parameters):
        diode = self.make_circuit(voltage, area, **parameters)[-1]
        delta = 1e-7
        expected = (diode.i(0, (voltage + delta,)) -
                    diode.i(0, (voltage - delta,))) / (2 * delta)
        self.assertGreater(expected, 0)
        self.assertTrue(math.isclose(diode.g(0, (voltage,), 0), expected, rel_tol=5e-8))
        _, stamp = diode.gstamp((voltage,), reduced=True)
        np.testing.assert_allclose(stamp, [expected], rtol=5e-8)

    def test_junction_conductance_matches_current(self):
        for name, voltage, area, parameters in (
                ("ordinary forward", 0.5, 1, {"IS": 1e-12}),
                ("reverse avalanche", -5.6, 2, {"IS": 1e-9, "BV": 5, "NBV": 2}),
                ("high injection", 0.63, 3, {"IS": 1e-12, "IKF": 1e-4}),
                ("recombination", 0.4, 2, {"IS": 1e-13, "ISR": 1e-8, "NR": 1.7})):
            with self.subTest(name=name):
                self.check_derivative(voltage, area, **parameters)

    def test_ac_current_matches_analytic_small_signal_conductance(self):
        voltage = 0.63
        area = 3
        saturation = 1e-12
        knee = 1e-4
        vt = constants.Vth(constants.Tref)
        forward = saturation * math.expm1(voltage / vt)
        expected = (area * saturation * math.exp(voltage / vt) / vt *
                    math.sqrt(knee / (knee + forward)) *
                    (1 - 0.5 * forward / (knee + forward)))
        circuit = self.make_circuit(voltage, area, IS=saturation, IKF=knee)
        with tempfile.TemporaryDirectory() as work:
            path = str(Path(work) / "result")
            # The ideal DC source fixes the junction voltage exactly.
            bias_point = np.array([[voltage], [0.0]])
            jacobian = ac._generate_J(bias_point, circuit, 2)
            solution = ac.ac_analysis(circuit, 10, 2, 100, sweep_type="LOG",
                                      J=jacobian, outfile=path, verbose=0)
            np.testing.assert_allclose(-solution["I(V1)"], expected, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
