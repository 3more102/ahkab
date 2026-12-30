"""Regression tests for CSV header writing and borrowed stdout streams."""
from __future__ import unicode_literals
import contextlib
import io
import os
import sys
import tempfile
import unittest

import numpy as np
from ahkab import csvlib


class CsvHeaderTests(unittest.TestCase):
    def test_file_header_and_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "signals.tsv")
            headers = ["T", "V(out)"]
            csvlib.write_headers(path, headers)
            with io.open(path, "r") as stream:
                self.assertEqual(stream.read(), "#T\tV(out)\n")
            self.assertEqual(headers, ["T", "V(out)"])
            samples = np.array([[0., 1., 2.], [2., 3., 4.]])
            csvlib.write_csv(path, samples, headers, append=True)
            self.assertEqual(csvlib.get_headers(path), headers)
            np.testing.assert_array_equal(csvlib.load_csv(path)[0], samples)

    def test_stdout_headers_and_csv_keep_stream_open(self):
        for alias in ("stdout", "-", None):
            for binary_buffer in (False, True):
                with self.subTest(alias=alias, binary_buffer=binary_buffer):
                    backing = io.BytesIO() if binary_buffer else None
                    stream = (io.TextIOWrapper(backing, encoding="utf-8")
                              if binary_buffer else io.StringIO())
                    with contextlib.redirect_stdout(stream):
                        try:
                            target = sys.stdout if alias is None else alias
                            csvlib.write_headers(target, ["#T", "V(out)"])
                            csvlib.write_csv(target, np.array([[0.], [1.]]),
                                             ["T", "V(out)"], append=True)
                            stream.flush()
                            self.assertFalse(stream.closed)
                            written = (backing.getvalue().decode("utf-8")
                                       if binary_buffer else stream.getvalue())
                            self.assertEqual(written.splitlines()[0], "#T\tV(out)")
                            self.assertEqual(written.count("#"), 1)
                            np.testing.assert_array_equal(
                                np.loadtxt(io.StringIO(written)), [0., 1.])
                        finally:
                            stream.close()
