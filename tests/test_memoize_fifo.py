import unittest

from ahkab import options, utilities
from ahkab import diode


class TestMemoizeFIFO(unittest.TestCase):
    def setUp(self):
        previous = options.cache_len
        self.addCleanup(setattr, options, 'cache_len', previous)

    def test_recent_insertion_is_retained_and_oldest_evicted(self):
        options.cache_len = 2
        calls = []

        @utilities.memoize
        def calculate(value):
            calls.append(value)
            return value ** 2

        values = [1, 2, 3, 3, 2, 1]
        self.assertEqual([calculate(x) for x in values], [x*x for x in values])
        self.assertEqual(calls, [1, 2, 3, 1])

    def test_hits_do_not_reorder_fifo(self):
        options.cache_len = 2
        calls = []

        @utilities.memoize
        def calculate(value):
            calls.append(value)
            return value

        for value in (1, 2, 1, 3, 2, 1):
            calculate(value)
        self.assertEqual(calls, [1, 2, 3, 1])

    def test_zero_and_unbounded_capacity(self):
        for capacity, expected in ((0, [1, 2, 1]), (None, [1, 2])):
            with self.subTest(capacity=capacity):
                options.cache_len = capacity
                calls = []

                @utilities.memoize
                def calculate(value):
                    calls.append(value)
                    return value

                for value in (1, 2, 1):
                    self.assertEqual(calculate(value), value)
                self.assertEqual(calls, expected)

    def test_diode_recent_bias_uses_cached_current(self):
        options.cache_len = 2
        model = diode.diode_model('fifo_test')
        device = diode.diode('D1', 1, 0, model)
        original = model._get_i
        calls = []

        def counted(voltage):
            calls.append(voltage)
            return original(voltage)

        model._get_i = counted
        biases = (0.1, 0.2, 0.3, 0.3, 0.2)
        currents = [device.i(0, (voltage,)) for voltage in biases]
        self.assertEqual(currents[2], currents[3])
        self.assertEqual(currents[1], currents[4])
        self.assertEqual(calls, [0.1, 0.2, 0.3])


if __name__ == '__main__':
    unittest.main()
