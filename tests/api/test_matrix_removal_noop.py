import numpy as np
from ahkab.utilities import remove_row_and_col, remove_row


def test_no_removal_preserves_matrix():
    matrix = np.array([[2., 3., 5.], [7., 11., 13.]])
    assert remove_row_and_col(matrix, None, None) is matrix
    assert remove_row(matrix, None) is matrix


def test_individual_and_combined_removals():
    matrix = np.array([[2., 3., 5.], [7., 11., 13.]])
    np.testing.assert_array_equal(remove_row(matrix, 1), [[2., 3., 5.]])
    np.testing.assert_array_equal(remove_row_and_col(matrix, None, 1),
                                  [[2., 5.], [7., 13.]])
    np.testing.assert_array_equal(remove_row_and_col(matrix, 1, None),
                                  [[2., 3., 5.]])
    np.testing.assert_array_equal(remove_row_and_col(matrix, 1, 1),
                                  [[2., 5.]])
