from ahkab import Circuit
from ahkab.utilities import check_circuit
import unittest

class TestDuplicatePartIds(unittest.TestCase):
    def test_duplicate_labels_ignore_ascii_case(self):
        for names in [('Rtest','rtest'), ('rTest','RtEST'), ('Rtest','Rtest')]:
            with self.subTest(names=names):
                circuit = Circuit('duplicate parts')
                for n in names:
                    circuit.add_resistor(n, 'n1', circuit.gnd, 1000)
                self.assertTrue(circuit.has_duplicate_elem())
                self.assertEqual(check_circuit(circuit), (False, 'duplicate elements found (check the names!)'))

    def test_distinct_ids_still_valid_and_lookup_remains_case_insensitive(self):
        circuit = Circuit('distinct parts')
        for n in ['R1','r2','Rthird']:
            circuit.add_resistor(n, 'n1', circuit.gnd, 1000)
        self.assertFalse(circuit.has_duplicate_elem())
        self.assertEqual(check_circuit(circuit), (True, ''))
        self.assertEqual(circuit.get_elem_by_name('rTHIRD').part_id, 'Rthird')

if __name__ == '__main__':
    unittest.main()
