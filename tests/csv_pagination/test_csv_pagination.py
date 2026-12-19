"""Regression coverage for paging simulator output by sample rather than line."""
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import ahkab
from ahkab import csvlib, time_functions


class TestCSVPagination(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'trace.tsv'

    def test_resume_uses_sample_rows_and_reports_partial_eof(self):
        self.path.write_text(
            '\n#T\tVOUT\n0\t10\n\n# comment\n1\t11 # sample\n'
            '2\t12\n3\t13\n4\t14\n# last comment\n', encoding='ascii')
        pos = 0
        for values, end in (([10, 11], False), ([12, 13], False), ([14], True)):
            data, headers, pos, eof = csvlib.load_csv(
                str(self.path), load_headers=['vout'], skip=pos, nsamples=2)
            np.testing.assert_array_equal(data, [values])
            self.assertEqual(headers, ['VOUT'])
            self.assertEqual(pos, values[-1] - 9)
            self.assertEqual(eof, end)

    def test_exact_boundary_and_eof_preserve_selected_shape(self):
        csvlib.write_csv(str(self.path), np.array([[0, 1], [20, 21]]), ['T', 'V'])
        data, headers, pos, eof = csvlib.load_csv(
            str(self.path), nsamples=2, load_headers=['V', 'T'])
        np.testing.assert_array_equal(data, [[20, 21], [0, 1]])
        self.assertEqual((headers, pos, eof), (['V', 'T'], 2, True))
        data, headers, pos, eof = csvlib.load_csv(
            str(self.path), skip=pos, nsamples=1, load_headers=['V', 'T'])
        self.assertEqual((data.shape, headers, pos, eof), ((2, 0), ['V', 'T'], 2, True))

    def test_page_does_not_parse_any_numeric_data_after_its_range(self):
        self.path.write_text('#T\tV\n0\t10\n1\t11\n2\tnot-a-number\n',
                             encoding='ascii')
        data, _, pos, eof = csvlib.load_csv(str(self.path), nsamples=2)
        np.testing.assert_array_equal(data, [[0, 1], [10, 11]])
        self.assertEqual((pos, eof), (2, False))
        with self.assertRaises(ValueError):
            csvlib.load_csv(str(self.path), skip=pos, nsamples=2)

    def test_page_reads_only_header_page_and_one_lookahead(self):
        class BoundedTrace(StringIO):
            def __next__(self):
                self.remaining -= 1
                if self.remaining < 0:
                    raise AssertionError("Read beyond requested rows and one lookahead")
                return super().__next__()

        fp = BoundedTrace('#T\tV\n' + ''.join('{}\t1\n'.format(i)
                                               for i in range(1000)))
        fp.remaining = 4     # header, two samples, one unparsed row
        with patch.object(csvlib, '_get_fp', return_value=fp):
            data, _, pos, eof = csvlib.load_csv(str(self.path), nsamples=2)
        self.assertTrue(fp.closed)
        self.assertEqual((fp.remaining, pos, eof), (0, 2, False))
        np.testing.assert_array_equal(data, [[0, 1], [1, 1]])

    def test_header_only_empty_and_zero_size(self):
        self.path.write_text('#T\tV\n# trailing comment\n', encoding='ascii')
        data, headers, pos, eof = csvlib.load_csv(str(self.path), nsamples=5)
        self.assertEqual((data.shape, headers, pos, eof), ((2, 0), ['T', 'V'], 0, True))
        csvlib.write_csv(str(self.path), np.array([[0], [1]]), ['T', 'V'])
        data, _, pos, eof = csvlib.load_csv(str(self.path), nsamples=0)
        self.assertEqual((data.shape, pos, eof), ((2, 0), 0, False))
        self.path.write_text('\n\n', encoding='ascii')
        with self.assertRaisesRegex(ValueError, 'header'):
            csvlib.get_headers(str(self.path))

    def test_paged_rc_transient_matches_full_simulation_output(self):
        circ = ahkab.Circuit('RC charging', filename=None)
        circ.add_vsource('V1', 'in', '0', dc_value=0.0,
                         function=time_functions.pulse(0, 1, 0, 0, 0.1, 0, 1))
        circ.add_resistor('R1', 'in', 'out', 1e3)
        circ.add_capacitor('C1', 'out', '0', 1e-6)
        analysis = ahkab.new_tran(0, 0.003, 0.0001, x0=None,
                                 outfile=str(self.path), method='TRAP')
        result = ahkab.run(circ, analysis)['tran']
        signal_names = ['VOUT', 'T']
        whole, _, end, _ = csvlib.load_csv(result.filename, load_headers=signal_names)
        pages = []
        pos = 0
        eof = False
        while not eof and len(pages) < end + 1:
            data, names, nxt, eof = csvlib.load_csv(
                result.filename, load_headers=signal_names, skip=pos, nsamples=7)
            self.assertEqual(names, signal_names)
            self.assertGreater(nxt, pos)
            pages.append(data)
            pos = nxt
        self.assertTrue(eof)
        self.assertEqual(pos, end)
        np.testing.assert_array_equal(np.concatenate(pages, axis=1), whole)
        self.assertGreater(end, 8)
        self.assertAlmostEqual(whole[0, -1], 1 - np.exp(-whole[1, -1] / 0.001), places=2)
