import unittest
from ahkab.circuit import Circuit
from ahkab.netlist_parser import parse_elem_vsource, parse_elem_isource


class DampedSineNetlist(unittest.TestCase):
    def test_positional_phase_named_phase_and_optional_fields(self):
        for parser, kind in ((parse_elem_vsource, "v"), (parse_elem_isource, "i")):
            for arguments, expected in (("1 2 1 .25 0 90", 3),
                                        ("vo=1 va=2 freq=1 td=.25 theta=0 phase=90", 3),
                                        (f"1 2 1 {kind}dc=1", 1),
                                        (f"1 2 1 .25 0 {kind}dc=1", 1)):
                with self.subTest(kind=kind, arguments=arguments):
                    element, = parser(f"{kind}1 out 0 type=sin {arguments}", Circuit("test"))
                    wave = element._time_function
                    self.assertAlmostEqual(wave(wave.td), expected)
