"""Analytical regression checks for SPICE FFT interval selection and THD."""
import numpy as np
import pytest

import ahkab
from ahkab.netlist_parser import parse_postproc


class Trace(object):
    tstart = 0.0
    tstop = 0.125

    def get_x(self):
        return np.linspace(self.tstart, self.tstop, 4097)

    def __getitem__(self, name):
        assert name.lower() == 'v1'
        t = self.get_x()
        return (1.0 + 2.0 * np.sin(2 * np.pi * 32 * t)
                + 0.5 * np.sin(2 * np.pi * 64 * t)
                + 0.25 * np.sin(2 * np.pi * 96 * t))


def test_netlist_interval_bounds_and_default_resolution():
    circuit = ahkab.Circuit('FFT options')
    spec, = parse_postproc(circuit, [('.fft v(1) start=31.25m stop=93.75m', 1)])
    assert spec['start'] == pytest.approx(0.03125)
    assert spec['stop'] == pytest.approx(0.09375)
    f, F, thd = ahkab.fourier.spicefft(spec.pop('label'), Trace(), **spec)
    assert len(f) == len(F) == 512
    assert f[1] == pytest.approx(16.0)
    assert f[np.argmax(abs(F[1:])) + 1] == pytest.approx(32.0)
    assert thd is None


def test_harmonic_bins_and_filtered_thd_use_original_fundamental():
    f, F, thd = ahkab.fourier.spicefft('v1', Trace(), freq=32,
                                       fmin=60, fmax=80)
    np.testing.assert_allclose(f, [0, 64], rtol=0.0, atol=1e-10)
    assert abs(F[1]) / abs(F[0]) == pytest.approx(0.25, abs=1e-9)
    assert thd == pytest.approx(0.25, abs=1e-9)


def test_harmonic_fft_rejects_interval_shorter_than_one_period():
    with pytest.raises(ValueError, match='one full period'):
        ahkab.fourier.spicefft('v1', Trace(), freq=32, stop=0.02)


def test_none_start_uses_default_without_alias():
    f, _, _ = ahkab.fourier.spicefft('v1', Trace(), start=None,
                                     stop=0.09375)
    assert f[1] == pytest.approx(1 / 0.09375)


def test_cli_reports_window_and_carrier_for_resistor_loaded_sine(tmpdir):
    import subprocess
    import sys

    netlist = tmpdir.join('fft.ckt')
    netlist.write(
        'FFT resistor-loaded sine\n'
        'v1 1 0 type=sin 0 2 32 0 0\n'
        'r1 1 0 1000\n'
        '.tran tstep=0.1m tstop=125m\n'
        '.fft v(1) start=31.25m stop=93.75m\n'
        '.end\n')
    output = tmpdir.join('fft')
    subprocess.check_output([sys.executable, '-m', 'ahkab', '-v', '0',
                             '-o', str(output), str(netlist)])
    listing = tmpdir.join('fft.lis').read()
    assert 'Start Frequency: 16 Hz' in listing
    assert 'Stop Frequency: 8176 Hz' in listing
    assert 'Normalization to carrier at 32 Hz:' in listing
