"""Verify operating-point source power for a voltage-controlled current source."""
import unittest
import numpy as np
from ahkab import circuit, results


class TestVccsPower(unittest.TestCase):
    def test_vccs_bias_network_power_balance(self):
        values = {'0': 0, 'p': 3, 'm': 1, 'a': 7, 'b': 2}
        for n1, n2, sn1, sn2 in [
                ('p', 'm', 'a', 'b'),
                ('p', '0', 'a', 'b'),
                ('0', 'm', 'a', 'b'),
                ('p', 'm', 'a', '0'),
                ('p', 'm', '0', 'b'),
                ('p', 'm', 'b', 'a'),
                ('p', 'm', 'p', 'm')]:
            with self.subTest(ports=(n1, n2, sn1, sn2)):
                c = circuit.Circuit('Voltage-biased VCCS')
                node_names = ['p', 'm', 'a', 'b']
                for i, name in enumerate(node_names):
                    c.add_vsource('V%d' % i, name, c.gnd, dc_value=values[name])
                c.add_vccs('G1', n1, n2, sn1, sn2, .5)
                current = .5 * (values[sn1] - values[sn2])
                # Exact KCL at independently biased nodes: each ideal bias
                # source sinks the negative of the VCCS terminal current.
                branch = [-current * ((name == n1) - (name == n2))
                          for name in node_names]
                x = np.array([values[c.nodes_dict[i]] for i in
                              range(1, c.get_nodes_number())] + branch).reshape(-1, 1)
                op = results.op_solution(x, np.zeros_like(x), c, None)
                self.assertAlmostEqual(np.asarray(op.tot_power).item(), 0.0)


if __name__ == '__main__':
    unittest.main()
