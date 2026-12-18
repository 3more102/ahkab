"""AC phasors must not depend on the phase units of the result CSV."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import ahkab
from ahkab import options


class ACPhaseReadback(unittest.TestCase):
    def test_rc_phase_in_degrees_and_radians(self):
        original = options.ac_phase_in_deg
        self.addCleanup(setattr, options, "ac_phase_in_deg", original)
        resistance = 1000.0
        capacitance = 1e-6
        corner = 1 / (2 * np.pi * resistance * capacitance)
        circuit = ahkab.Circuit("RC low-pass with analytic complex transfer")
        circuit.add_vsource("V1", "in", circuit.gnd, dc_value=0, ac_value=1)
        circuit.add_resistor("R1", "in", "out", resistance)
        circuit.add_capacitor("C1", "out", circuit.gnd, capacitance)

        with tempfile.TemporaryDirectory() as work:
            for write_degrees in (False, True):
                options.ac_phase_in_deg = write_degrees
                path = Path(work) / ("degrees" if write_degrees else "radians")
                analysis = ahkab.new_ac(corner / 10, corner * 10, 3,
                                        x0=None, outfile=str(path))
                result = ahkab.run(circuit, analysis)["ac"]
                frequency = result.get_x()
                expected = 1 / (1 + 2j * np.pi * frequency * resistance * capacitance)
                out_row = result.variables.index("Vout")
                data = np.loadtxt(str(path) + ".ac", delimiter="\t")
                phase = data[:, 2 * out_row]
                np.testing.assert_allclose(
                    phase, np.angle(expected, deg=write_degrees), rtol=2e-7, atol=2e-7
                )
                for read_degrees in (False, True):
                    options.ac_phase_in_deg = read_degrees
                    for accessor in ("item", "array"):
                        with self.subTest(write_degrees=write_degrees,
                                          read_degrees=read_degrees, accessor=accessor):
                            actual = (result["Vout"] if accessor == "item"
                                      else result.asarray()[out_row])
                            np.testing.assert_allclose(actual, expected, atol=2e-8)


if __name__ == "__main__":
    unittest.main()
