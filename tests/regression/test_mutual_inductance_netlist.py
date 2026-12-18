"""Parse a coupled-coil netlist and check its AC transfer analytically."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import ahkab
from ahkab import netlist_parser


class MutualInductanceNetlist(unittest.TestCase):
    def parse(self, coupling):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "coil.ckt"
            path.write_text(
                "Loaded mutual inductors\n"
                "v1 in 0 type=vdc vdc=0 type=vac vac=1\n"
                "l1 in 0 2m\n"
                "l2 out 0 8m\n"
                "r1 out 0 50\n" + coupling + "\n.end\n",
                encoding="ascii",
            )
            circuit, _, _ = netlist_parser.parse_circuit(str(path))
            return circuit

    def test_inline_comment_preserves_coil_transfer_and_polarity(self):
        for coefficient, card in (
            (0.7, "k1 l1 l2 0.7 *"),  # Includes the single-token comment edge case.
            (-0.7, "k1 l1 l2 k=-0.7 * reverse dot marking"),
            (0.7, "k1 l1 l2 0.7"),
        ):
            with self.subTest(card=card), tempfile.TemporaryDirectory() as work:
                circuit = self.parse(card)
                analysis = ahkab.new_ac(1000, 5000, 3, x0=None,
                                        outfile=str(Path(work) / "transfer"))
                result = ahkab.run(circuit, analysis)["ac"]
                jw = 2j * np.pi * result.get_x()
                m = coefficient * np.sqrt(2e-3 * 8e-3)
                expected = jw * m / (jw * 2e-3 * (1 + jw * 8e-3 / 50) - (jw * m)**2 / 50)
                np.testing.assert_allclose(result["Vout"], expected, atol=5e-8)

    def test_invalid_tail_or_nonphysical_coefficient_is_rejected(self):
        for value in ("0.7 unexpected", "0.7 unexpected * attached comment", "1.01", "-1.1"):
            with self.subTest(value=value):
                with self.assertRaises(netlist_parser.NetlistParseError):
                    self.parse("k1 l1 l2 " + value)

    def test_api_refuses_nonphysical_coefficient(self):
        circuit = ahkab.Circuit("Mutual inductance")
        circuit.add_inductor("L1", "in", circuit.gnd, 2e-3)
        circuit.add_inductor("L2", "out", circuit.gnd, 8e-3)
        for k in (1.01, -1.1, float("nan")):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    circuit.add_inductor_coupling("K1", "L1", "L2", k)
        self.assertEqual(len(circuit), 2)


if __name__ == "__main__":
    unittest.main()
