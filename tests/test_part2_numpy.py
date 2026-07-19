import numpy as np
import pytest

from src import assignment as a


@pytest.mark.numpy
def test_make_array():
    arr = a.make_array(0, 10, 2)
    assert isinstance(arr, np.ndarray)
    np.testing.assert_array_equal(arr, np.array([0, 2, 4, 6, 8]))


@pytest.mark.numpy
def test_array_stats():
    arr = np.array([1, 2, 3, 4, 5])
    stats = a.array_stats(arr)
    assert stats["mean"] == 3
    assert stats["median"] == 3
    assert round(stats["std"], 4) == round(float(np.std(arr)), 4)
    assert stats["min"] == 1
    assert stats["max"] == 5


@pytest.mark.numpy
def test_normalize_array():
    arr = np.array([0, 5, 10])
    norm = a.normalize_array(arr)
    np.testing.assert_allclose(norm, [0.0, 0.5, 1.0])


@pytest.mark.numpy
def test_slice_matrix():
    matrix = np.arange(16).reshape(4, 4)
    result = a.slice_matrix(matrix, slice(1, 3), slice(0, 2))
    np.testing.assert_array_equal(result, matrix[1:3, 0:2])
