"""Negative matrix-removal indices should follow NumPy indexing."""
import unittest
import numpy as np
from ahkab import utilities


class NegativeRemovalTest(unittest.TestCase):
    def test_negative_last_row(self):
        matrix = np.arange(12).reshape(3, 4)
        np.testing.assert_array_equal(utilities.remove_row(matrix, -1), matrix[:-1])
        np.testing.assert_array_equal(
            utilities.remove_row_and_col(matrix, -1, None), matrix[:-1])

    def test_negative_last_column(self):
        matrix = np.arange(12).reshape(3, 4)
        np.testing.assert_array_equal(
            utilities.remove_row_and_col(matrix, None, -1), matrix[:, :-1])
        np.testing.assert_array_equal(
            utilities.remove_row_and_col(matrix, -1, -1), matrix[:-1, :-1])

    def test_all_valid_signed_indices(self):
        matrix = np.arange(12).reshape(3, 4) + 2j
        for row in range(-3, 3):
            with self.subTest(row=row):
                expected = np.delete(matrix, row, axis=0)
                np.testing.assert_array_equal(utilities.remove_row(matrix, row), expected)
                np.testing.assert_array_equal(
                    utilities.remove_row_and_col(matrix, row, None), expected)
            for col in range(-4, 4):
                with self.subTest(row=row, col=col):
                    np.testing.assert_array_equal(
                        utilities.remove_row_and_col(matrix, row, col),
                        np.delete(np.delete(matrix, row, axis=0), col, axis=1))
        for col in range(-4, 4):
            with self.subTest(col=col):
                np.testing.assert_array_equal(
                    utilities.remove_row_and_col(matrix, None, col),
                    np.delete(matrix, col, axis=1))
