"""Pole-only PZ results must expose the same API as mixed results."""
import numpy as np
import pytest

import ahkab
from ahkab import dc_analysis, pz


def rc():
    circuit = ahkab.Circuit('Pole-only RC filter')
    circuit.add_vsource('V1', 'in', '0', dc_value=0)
    circuit.add_resistor('R1', 'in', 'out', 1000)
    circuit.add_capacitor('C1', 'out', '0', 1e-6)
    return circuit


def test_rc_public_api_reports_pole_with_no_zeros(tmpdir):
    out = str(tmpdir.join('rc'))
    result = ahkab.run(rc(), ahkab.new_pz(outfile=out, x0=None))['pz']
    assert list(result.keys()) == ['p0']
    assert result['p0'] == pytest.approx(-1000 / (2 * np.pi))
    assert result.units['p0'] == 'Hz'
    assert not len(result.zeros)
    assert len(list(result)) == 1
    assert tmpdir.join('rc.pz').read().splitlines()[0] == '#Re(p0)\tIm(p0)'
    np.testing.assert_allclose(np.loadtxt(out + '.pz'),
                               [-1000 / (2 * np.pi), 0])


def test_calculate_poles_reuses_supplied_matrix_and_output(tmpdir, monkeypatch):
    circuit = rc()
    mna, _ = dc_analysis.generate_mna_and_N(circuit)
    def must_not_rebuild(*args, **kwargs):
        raise AssertionError('known MNA was regenerated')
    monkeypatch.setattr(dc_analysis, 'generate_mna_and_N', must_not_rebuild)
    output = tmpdir.join('supplied.pz')
    result = pz.calculate_poles(circuit, MNA=mna, outfile=str(output))
    assert result.get('p0') == pytest.approx(-1000 / (2 * np.pi))
    assert output.check()


def test_memoryless_network_has_empty_mapping():
    circuit = ahkab.Circuit('No dynamic elements')
    circuit.add_vsource('V1', 'out', '0', dc_value=0)
    circuit.add_resistor('R1', 'out', '0', 1000)
    result = ahkab.run(circuit, ahkab.new_pz(x0=None))['pz']
    assert not list(result.keys())
    assert not list(result)
    assert result.get('p0') is None


def test_real_rc_pole_cli_creates_numeric_data(tmpdir):
    import subprocess
    import sys
    deck = tmpdir.join('rc.ckt')
    deck.write('RC pole-only\n'
               'v1 in 0 type=vdc vdc=0\n'
               'r1 in out 1k\n'
               'c1 out 0 1u\n'
               '.op\n'
               '.pz\n.end\n')
    output = tmpdir.join('rc')
    subprocess.check_output([sys.executable, '-m', 'ahkab', '-v', '0',
                             '-o', str(output), str(deck)],
                            stderr=subprocess.STDOUT)
    np.testing.assert_allclose(np.loadtxt(str(output) + '.pz'),
                               [-1000 / (2 * np.pi), 0])
