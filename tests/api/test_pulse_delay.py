"""Regression for the relationship between PULSE delay and repetition."""
from ahkab.time_functions import pulse


def test_delay_longer_than_period():
    waveform = pulse(v1=0, v2=2, td=2.5, tr=.25, pw=.25, tf=.25, per=1)
    times = [None, .625, 1.625, 2.625, 2.875, 3.125, 3.375, 3.625, 3.875]
    assert [waveform(t) for t in times] == [0, 0, 0, 1, 2, 1, 0, 1, 2]


def test_pulse_is_not_clipped_at_global_period_boundary():
    waveform = pulse(v1=0, v2=2, td=.75, tr=.125, pw=.25, tf=.125, per=1)
    assert [waveform(t) for t in [.8125, 1, 1.1875, 1.8125, 2]] == [1, 2, 1, 1, 2]


def test_zero_delay_retains_periodic_waveform():
    waveform = pulse(v1=0, v2=2, td=0, tr=.25, pw=.25, tf=.25, per=1)
    assert [waveform(t) for t in [0, .125, .375, .625, .875, 1.125]] == [0, 1, 2, 1, 0, 1]
