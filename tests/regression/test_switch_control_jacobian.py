"""Check switch control transconductance against the terminal current."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import ahkab
from ahkab import ac
from ahkab.switch import switch_device, vswitch_model


class SwitchControlJacobian(unittest.TestCase):
    def test_control_slope_has_correct_sign_and_output_voltage_scaling(self):
        model = vswitch_model("switch", VT=1.0, VH=0.2, RON=10, ROFF=1000)
        for is_on, control in ((False, 1.19), (True, 0.81)):
            for voltage in (-2.0, 0.0, 0.5, 2.0):
                with self.subTest(is_on=is_on, voltage=voltage):
                    switch = switch_device(1, 0, 2, 0, model, ic=is_on)
                    delta = 1e-7
                    oracle = (switch.i(0, (voltage, control + delta)) -
                              switch.i(0, (voltage, control - delta))) / (2 * delta)
                    slope = switch.g(0, (voltage, control), 1)
                    self.assertEqual(switch.device.is_on, is_on)
                    np.testing.assert_allclose(slope, oracle, atol=1e-11, rtol=1e-7)

    def test_ac_control_excitation_matches_finite_difference_current(self):
        voltage, control = -2.0, 1.19
        circuit = ahkab.Circuit("Biased voltage-controlled switch")
        circuit.add_vsource("VOUT", "out", circuit.gnd, dc_value=voltage, ac_value=0)
        circuit.add_vsource("VIN", "control", circuit.gnd, dc_value=control, ac_value=1)
        switch = switch_device(circuit.nodes_dict["out"], 0, circuit.nodes_dict["control"], 0,
                               vswitch_model("s", VT=1.0, VH=0.2, RON=10, ROFF=1000),
                               ic=False, part_id="S1")
        circuit.append(switch)
        delta = 1e-7
        oracle = (switch.i(0, (voltage, control + delta)) -
                  switch.i(0, (voltage, control - delta))) / (2 * delta)
        bias_point = np.array([[voltage], [control], [0.0], [0.0]])
        jacobian = ac._generate_J(bias_point, circuit, 4)
        with tempfile.TemporaryDirectory() as work:
            result = ac.ac_analysis(circuit, 10, 2, 100, sweep_type="LOG",
                                    J=jacobian, outfile=str(Path(work) / "switch"), verbose=0)
            np.testing.assert_allclose(-result["I(VOUT)"], oracle, atol=1e-11, rtol=1e-7)


if __name__ == "__main__":
    unittest.main()
