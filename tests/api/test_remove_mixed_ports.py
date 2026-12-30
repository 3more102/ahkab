"""Circuit removal must preserve ports of the remaining components."""
import unittest

from ahkab import Circuit


class TestRemoveMixedPorts(unittest.TestCase):

    def test_removed_vcvs_purges_orphan_control_and_output_nodes(self):
        c = Circuit('mixed linear nodes')
        c.add_resistor('R1', 'keep', c.gnd, 1000)
        c.add_vcvs('E1', 'out', c.gnd, 'control', c.gnd, 2)
        c.remove_elem('E1')
        self.assertEqual(c.nodes_dict, {0: '0', '0': 0, 1: 'keep', 'keep': 1})
        self.assertEqual([e.part_id for e in c], ['R1'])

    def test_linear_remove_preserves_remaining_control_nodes(self):
        c = Circuit('shared control node')
        c.add_resistor('R1', 'ctrl', c.gnd, 1000)
        c.add_vcvs('E1', 'out', c.gnd, 'ctrl', c.gnd, 2)
        before = c.nodes_dict.copy()
        c.remove_elem('R1')
        self.assertEqual(c.nodes_dict, before)
        self.assertEqual([e.part_id for e in c], ['E1'])

    def test_remaining_coupling_has_no_direct_port_fields(self):
        c = Circuit('inductor coupling')
        c.add_inductor('L1', 'one', c.gnd, 1e-3)
        c.add_inductor('L2', 'two', c.gnd, 2e-3)
        c.add_inductor_coupling('K1', 'L1', 'L2', 0.5)
        c.add_resistor('R1', 'orphan', c.gnd, 1000)
        before = c.nodes_dict.copy()
        orphan = before.pop('orphan')
        before.pop(orphan)
        c.remove_elem('R1')
        self.assertEqual(c.nodes_dict, before)
        self.assertEqual([e.part_id for e in c], ['L1', 'L2', 'K1'])

    def test_nonlinear_remaining_switch_control_preserved(self):
        c = Circuit('shared switch control')
        c.add_resistor('R1', 'ctrl', c.gnd, 1000)
        c.add_model('sw', 'model', {})
        c.add_switch('S1', 'out', c.gnd, 'ctrl', c.gnd, False, 'model')
        before = c.nodes_dict.copy()
        c.remove_elem('R1')
        self.assertEqual(c.nodes_dict, before)


if __name__ == '__main__':
    unittest.main()
