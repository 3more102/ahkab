"""Periodic pulse delay is applied only before the first rising edge."""
import unittest

from ahkab.time_functions import pulse


class PulseDelayTest(unittest.TestCase):
    def test_first_delay_longer_than_period(self):
        f = pulse(-1, 3, td=10, tr=1, pw=2, tf=1, per=6)
        for t, expected in ((0,-1),(6,-1),(9.5,-1),(10,-1),(10.5,1),
                            (11,3),(12,3),(13.5,1),(14,-1),(16.5,1),(18,3)):
            with self.subTest(time=t):
                self.assertAlmostEqual(f(t), expected)

    def test_delayed_pulse_crosses_zero_epoch(self):
        f = pulse(0, 8, td=3, tr=1, pw=2, tf=1, per=5)
        for t, expected in ((2,0),(3.5,4),(4,8),(5,8),(6.5,4),(7,0),
                            (8.5,4),(10,8),(11.5,4),(12,0)):
            with self.subTest(time=t):
                self.assertAlmostEqual(f(t), expected)

    def test_zero_and_negative_delay(self):
        for delay in (0, -4):
            f = pulse(0, 4, td=delay, tr=1, pw=2, tf=1, per=5)
            for t, val in ((None,0),(-1,0),(0,.0),(.5,2),(1,4),(3.5,2),
                           (4,0),(5.5,2)):
                with self.subTest(delay=delay,time=t):
                    self.assertAlmostEqual(f(t),val)
