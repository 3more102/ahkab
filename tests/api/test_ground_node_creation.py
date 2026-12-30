import unittest

from ahkab import Circuit


class TestGroundNodeCreation(unittest.TestCase):
    def test_ground_is_idempotent(self):
        for first in ('create', 'add', 'element'):
            with self.subTest(first=first):
                circuit = Circuit('ground node')
                if first == 'create':
                    circuit.create_node('0')
                elif first == 'add':
                    circuit.add_node('0')
                else:
                    circuit.add_resistor('R1', 'n1', '0', 1000)
                before = dict(circuit.nodes_dict)
                self.assertEqual(circuit.create_node('0'), '0')
                self.assertEqual(circuit.nodes_dict, before)
                self.assertEqual(circuit.add_node('0'), 0)

    def test_duplicate_normal_node_rejected(self):
        circuit = Circuit('ordinary node')
        circuit.create_node('n1')
        with self.assertRaises(ValueError):
            circuit.create_node('n1')


if __name__ == '__main__':
    unittest.main()
