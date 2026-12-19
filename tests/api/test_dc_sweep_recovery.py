"""Verify public DC sweeps don't leave their source stale after failures."""
import numpy as np
import pytest

import ahkab
from ahkab import dc_analysis


def make_circuit():
    circuit = ahkab.Circuit('Ohmic source sweep')
    circuit.add_vsource('V1', 'out', circuit.gnd, dc_value=3)
    circuit.add_resistor('R1', 'out', circuit.gnd, 1000)
    return circuit


def sweep(circuit):
    return ahkab.run(circuit, ahkab.new_dc(0, 2, 3, 'V1'))['dc']


def test_all_failed_default_skip_returns_none_and_restores_source(monkeypatch):
    circuit = make_circuit()
    monkeypatch.setattr(ahkab.options, 'dc_sweep_skip_allowed', True)
    attempted = []

    def fail(circ, **kwargs):
        attempted.append(circ[0].dc_value)
        return None

    monkeypatch.setattr(dc_analysis, 'op_analysis', fail)
    assert sweep(circuit) is None
    assert attempted == [0, 1, 2]
    assert circuit[0].dc_value == 3


def test_exception_does_not_change_later_operating_point(monkeypatch):
    circuit = make_circuit()
    original_solver = dc_analysis.op_analysis

    def fail_after_first_sample(circ, **kwargs):
        if circ[0].dc_value == 1:
            raise RuntimeError('test solver error')
        return original_solver(circ, **kwargs)

    monkeypatch.setattr(dc_analysis, 'op_analysis', fail_after_first_sample)
    with pytest.raises(RuntimeError, match='test solver error'):
        sweep(circuit)
    assert circuit[0].dc_value == 3
    later = ahkab.run(circuit, ahkab.new_op())['op']
    assert later['Vout'][0] == pytest.approx(3)
    assert later['I(V1)'][0] == pytest.approx(-0.003)


def test_partial_sweep_keeps_last_valid_seed_and_honest_coordinates(
        monkeypatch, capsys):
    circuit = make_circuit()
    original_solver = dc_analysis.op_analysis
    monkeypatch.setattr(ahkab.options, 'dc_sweep_skip_allowed', True)
    successful = []

    def skip_middle(circ, **kwargs):
        if circ[0].dc_value == 1:
            assert kwargs['x0'] is successful[-1]
            return None
        if successful:
            assert kwargs['x0'] is successful[-1]
        result = original_solver(circ, **kwargs)
        successful.append(result)
        return result

    monkeypatch.setattr(dc_analysis, 'op_analysis', skip_middle)
    result = sweep(circuit)
    np.testing.assert_array_equal(result.get_x(), [0, 2])
    np.testing.assert_allclose(result['I(V1)'], [0, -0.002], atol=1e-10)
    assert 'Skipping sweep value: 1.0' in capsys.readouterr().out
    assert circuit[0].dc_value == 3


def test_disable_skip_reports_actual_failing_coordinate(monkeypatch, capsys):
    circuit = make_circuit()
    monkeypatch.setattr(ahkab.options, 'dc_sweep_skip_allowed', False)
    monkeypatch.setattr(dc_analysis, 'op_analysis', lambda *a, **k: None)
    assert sweep(circuit) is None
    assert 'Could not solve the circuit for sweep value: 0.0' in capsys.readouterr().out
    assert circuit[0].dc_value == 3


def test_singular_cli_sweep_has_no_phantom_rows(tmpdir):
    import subprocess
    import sys

    netlist = tmpdir.join('singular.ckt')
    netlist.write(
        'Singular parallel voltage-source sweep\n'
        'v1 out 0 type=vdc vdc=3\n'
        'v2 out 0 type=vdc vdc=3\n'
        'r1 out 0 1000\n'
        '.dc source=v1 start=0 stop=2 step=1\n'
        '.end\n')
    destination = tmpdir.join('result')
    output = subprocess.check_output(
        [sys.executable, '-m', 'ahkab', '-v', '0', '-o',
         str(destination), str(netlist)], stderr=subprocess.STDOUT).decode()
    assert [line for line in output.splitlines() if 'Skipping sweep' in line] == [
        'Skipping sweep value: 0.0', 'Skipping sweep value: 1.0',
        'Skipping sweep value: 2.0']
    assert not tmpdir.join('result.dc').check()
