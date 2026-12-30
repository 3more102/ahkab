"""Header writing must work for files and caller-owned output streams."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

from ahkab import csvlib


class TestWriteHeaders(unittest.TestCase):
    def test_file_headers_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'headers.tsv'
            for headers in (['T', 'V(out)'], ('T', 'I(R1)'),
                            ['#T', 'V(µ)']):
                with self.subTest(headers=headers):
                    original = list(headers)
                    csvlib.write_headers(str(path), headers)
                    expected = list(headers)
                    expected[0] = '#' + expected[0].lstrip('#')
                    self.assertEqual(path.read_bytes(),
                                     ('\t'.join(expected) + '\n').encode('utf8'))
                    self.assertEqual(list(headers), original)

    def test_stdout_aliases(self):
        original = sys.stdout
        try:
            for mode in ('stdout', '-', 'stream'):
                with self.subTest(mode=mode):
                    stream = io.StringIO()
                    sys.stdout = stream
                    csvlib.write_headers(stream if mode == 'stream' else mode,
                                         ('T', 'I(R1)'))
                    self.assertFalse(stream.closed)
                    self.assertEqual(stream.getvalue(), '#T\tI(R1)\n')
        finally:
            sys.stdout = original


if __name__ == '__main__':
    unittest.main()
