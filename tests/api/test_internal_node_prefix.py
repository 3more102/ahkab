import unittest

import numpy as np
from ahkab import Circuit
from ahkab.results import op_solution


class TestInternalNodePrefix(unittest.TestCase):
    def test_prefix_only(self):
        c = Circuit('node names')
        for name in ('PRINT', 'VINT', 'JOINT', 'INPUT'):
            with self.subTest(name=name):
                idx = c.add_node(name)
                self.assertFalse(c.is_int_node_internal_only(idx))
        for name in ('INTnode', c.new_internal_node()):
            idx = c.add_node(name)
            self.assertTrue(c.is_int_node_internal_only(idx))

    def test_op_skip_metadata(self):
        c = Circuit('result nodes')
        c.add_resistor('R1', 'PRINT', '0', 1000)
        c.add_resistor('R2', 'VINT', '0', 1000)
        internal = c.new_internal_node()
        c.add_resistor('R3', internal, '0', 1000)
        values = np.zeros((3, 1))
        result = op_solution(values, values, c, None)
        self.assertEqual(result.skip_nodes_list,
                         [c.nodes_dict[internal] - 1])


if __name__ == '__main__':
    unittest.main()
