"""Check passive operating-point reporting against wide Decimal arithmetic."""

from decimal import Decimal, localcontext
import math
import unittest

from ahkab.components.Resistor import Resistor
from ahkab.components.Capacitor import Capacitor


class PassiveOpEnergy(unittest.TestCase):
    def test_resistor_power_avoids_squaring_voltage_in_float(self):
        for resistance, voltage in ((1e300, 1e200), (1e-300, 1e-200),
                                    (-1e300, -1e200), (1e-323, 1e-10), (10, 3)):
            with self.subTest(resistance=resistance, voltage=voltage), localcontext() as ctx:
                ctx.prec = 80
                expected = float(Decimal(str(voltage)) ** 2 / Decimal.from_float(float(resistance)))
                _, info = Resistor("R1", 1, 0, resistance).get_op_info([[voltage]])
                self.assertTrue(math.isclose(info[-1], expected, rel_tol=1e-15))

    def test_capacitor_energy_avoids_squaring_voltage_in_float(self):
        for capacitance, voltage in ((1e-300, 1e200), (1e300, 1e-200),
                                     (1e-300, -1e200), (1.7e308, 1.25), (10, 3)):
            with self.subTest(capacitance=capacitance, voltage=voltage), localcontext() as ctx:
                ctx.prec = 80
                expected = float(Decimal(str(voltage)) ** 2 * Decimal(str(capacitance)) / 2)
                _, info = Capacitor("C1", 1, 0, capacitance).get_op_info([[voltage]])
                self.assertTrue(math.isclose(info[-1], expected, rel_tol=1e-15))


if __name__ == "__main__":
    unittest.main()
