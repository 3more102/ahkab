import unittest

from ahkab import Circuit
from ahkab.circuit import CircuitError


class TestModelParameterReuse(unittest.TestCase):
    def test_parameter_dictionary_can_be_reused(self):
        for kind, params in [('diode', {'IS': 1e-13}),
                             ('sw', {'RON': 1.0}),
                             ('mosq', {}), ('ekv', {})]:
            with self.subTest(kind=kind):
                c = Circuit('model reuse')
                original = params.copy()
                c.add_model(kind, 'first', params)
                c.add_model(kind, 'second', params)
                self.assertEqual(c.models['first'].name, 'first')
                self.assertEqual(c.models['second'].name, 'second')
                self.assertEqual(params, original)

    def test_rejected_type_does_not_mutate_input(self):
        c = Circuit('invalid model')
        params = {}
        with self.assertRaises(CircuitError):
            c.add_model('unknown', 'model', params)
        self.assertEqual(params, {})
        self.assertEqual(c.models, {})


if __name__ == '__main__':
    unittest.main()
