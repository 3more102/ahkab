"""CSV sample-indexed pagination tests for actual ahkab CSV files."""
import os
import tempfile
import unittest
import numpy as np
from ahkab import csvlib


class TestCSVLoading(unittest.TestCase):
    def test_paginated_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'wave.tsv')
            data = np.array([[0., 1., 2., 3., 4.], [2., 4., 6., 8., 10.]])
            csvlib.write_csv(path, data, ['t', 'v'])
            first, labels, pos, eof = csvlib.load_csv(path, ['v'], 2)
            np.testing.assert_array_equal(first, data[1:2, :2])
            self.assertEqual(labels, ['v'])
            self.assertEqual(pos, 2)
            self.assertFalse(eof)
            next_page, _, pos, eof = csvlib.load_csv(path, ['v'], 2, skip=pos)
            np.testing.assert_array_equal(next_page, data[1:2, 2:4])
            self.assertEqual(pos, 4)
            self.assertFalse(eof)
            last, _, pos, eof = csvlib.load_csv(path, ['v'], 2, skip=pos)
            np.testing.assert_array_equal(last, data[1:2, 4:])
            self.assertEqual(pos, 5)
            self.assertTrue(eof)
            empty, _, pos, eof = csvlib.load_csv(path, ['v'], 2, skip=pos)
            self.assertEqual(empty.shape, (1, 0))
            self.assertEqual(pos, 5)
            self.assertTrue(eof)

    def test_blank_and_comment_lines_are_not_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'wave.tsv')
            with open(path, 'w') as f:
                f.write('\n\n#t\tv\n1\t2\n# comment\n\n3\t4\n5\t6\n\n')
            data, labels, pos, eof = csvlib.load_csv(path, ['v', 't'], 3, skip=1)
            np.testing.assert_array_equal(data, [[4., 6.], [3., 5.]])
            self.assertEqual(labels, ['v', 't'])
            self.assertEqual(pos, 3)
            self.assertTrue(eof)

    def test_exact_eof_and_zero_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'wave.tsv')
            with open(path, 'w') as f:
                f.write('#t\tv\n1\t2\n3\t4\n')
            data, _, pos, eof = csvlib.load_csv(path, nsamples=0, skip=0)
            self.assertEqual(data.shape, (2, 0))
            self.assertEqual(pos, 0)
            self.assertFalse(eof)
            data, _, pos, eof = csvlib.load_csv(path, nsamples=2)
            np.testing.assert_array_equal(data, [[1., 3.], [2., 4.]])
            self.assertEqual(pos, 2)
            self.assertTrue(eof)
            data, _, pos, eof = csvlib.load_csv(path, nsamples=0, skip=2)
            self.assertEqual(data.shape, (2, 0))
            self.assertEqual(pos, 2)
            self.assertTrue(eof)

    def test_unbounded_and_uncommented_header(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'wave.tsv')
            with open(path, 'w') as f:
                f.write('t\tv\n1\t2\n3\t4\n5\t6\n')
            data, labels, pos, eof = csvlib.load_csv(path, skip=1)
            np.testing.assert_array_equal(data, [[3., 5.], [4., 6.]])
            self.assertEqual(labels, ['t', 'v'])
            self.assertEqual(pos, 3)
            self.assertTrue(eof)

    def test_header_only_and_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'wave.tsv')
            with open(path, 'w') as f:
                f.write('#t\tv\n')
            data, _, pos, eof = csvlib.load_csv(path)
            self.assertEqual(data.shape, (2, 0))
            self.assertEqual(pos, 0)
            self.assertTrue(eof)
            with open(path, 'w') as f:
                f.write('\n')
            with self.assertRaises(ValueError):
                csvlib.get_headers(path)


if __name__ == '__main__':
    unittest.main()
