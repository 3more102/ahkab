"""SFFM source cards must preserve their optional delay and require a carrier."""
import math
import unittest

from ahkab import Circuit, netlist_parser


class SffmNetlistDelayTests(unittest.TestCase):
    def sources(self):
        return (
            (netlist_parser.parse_elem_vsource, "v1", "vac"),
            (netlist_parser.parse_elem_isource, "i1", "iac"),
        )

    def test_positional_and_named_delay(self):
        for parse, name, ac in self.sources():
            for args in ("2 3 4 .2 7 1", "td=1 vo=2 va=3 fc=4 mdi=.2 fs=7"):
                with self.subTest(source=name, arguments=args):
                    elem, = parse(f"{name} n1 0 type=sffm {args} {ac}=2", Circuit("SFFM"))
                    func = elem._time_function
                    self.assertEqual(func.td, 1.0)
                    self.assertEqual(func(0.75), 2.0)
                    shifted = 0.05
                    expected = 2 + 3 * math.sin(
                        2 * math.pi * 4 * shifted + 0.2 * math.sin(2 * math.pi * 7 * shifted)
                    )
                    self.assertAlmostEqual(func(1.05), expected)
                    self.assertEqual(elem.abs_ac, 2.0)

    def test_omitted_delay_leaves_following_ac_or_comment(self):
        for parse, name, ac in self.sources():
            for suffix in (f"{ac}=2", "* inline comment", ""):
                with self.subTest(source=name, suffix=suffix):
                    elem, = parse(f"{name} n1 0 type=sffm 2 3 4 .2 7 {suffix}", Circuit("SFFM"))
                    self.assertEqual(elem._time_function.td, 0.0)
                    self.assertEqual(elem._time_function(0), 2.0)
                    if suffix.startswith(ac):
                        self.assertEqual(elem.abs_ac, 2.0)

    def test_missing_carrier_rejected_during_parse(self):
        for parse, name, _ in self.sources():
            with self.subTest(source=name):
                with self.assertRaises(netlist_parser.NetlistParseError):
                    parse(f"{name} n1 0 type=sffm vo=2 va=3 mdi=.2 fs=7", Circuit("SFFM"))
