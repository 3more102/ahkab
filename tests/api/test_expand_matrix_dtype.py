import numpy as np
from ahkab.utilities import expand_matrix


def test_large_integer_coefficients_preserved():
    matrix = np.array([[2**53+1, -(2**53+3)]], dtype=np.int64)
    expanded = expand_matrix(matrix, add_a_row=True, add_a_col=True)
    assert expanded.dtype == matrix.dtype
    assert expanded[0, 0].item() == 2**53+1
    assert expanded[0, 1].item() == -(2**53+3)
    np.testing.assert_array_equal(expanded[1], [0, 0, 0])


def test_array_dtype_and_shape_preserved():
    for dtype in (np.float32, np.complex64, np.int16, np.uint64, np.bool_):
        matrix = np.array([[1, 2], [3, 4]], dtype=dtype)
        for row, col in [(True, False), (False, True), (True, True)]:
            expanded = expand_matrix(matrix, row, col)
            assert expanded.dtype == matrix.dtype
            np.testing.assert_array_equal(expanded[:2, :2], matrix)
            assert expanded.shape == (2+row, 2+col)
            assert not expanded[2:, :].any()
            assert not expanded[:, 2:].any()
    assert expand_matrix(matrix) is matrix
