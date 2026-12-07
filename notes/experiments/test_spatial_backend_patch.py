"""Optional tests for the local pynanoflann patch; run in the experiment venv."""

import gc

import numpy as np
import pynanoflann
import pytest
from scipy.spatial import cKDTree

from astribidem.kernel import arcsec_to_chord


@pytest.mark.parametrize("threads", [1, 4])
def test_nearest_queries_and_noncontiguous_input_lifetime(threads):
    rng = np.random.default_rng(33)
    data = rng.normal(size=(200, 6))[:, ::2]
    expected_data = data.copy()
    query = rng.normal(size=(30, 3))
    tree = pynanoflann.KDTree(leaf_size=16)
    tree.fit(data, n_thread_build=threads)
    del data
    gc.collect()
    expected_d, expected_i = cKDTree(expected_data).query(query, k=3)
    actual_d, actual_i = tree.kneighbors(query, n_neighbors=3, n_jobs=threads)
    np.testing.assert_array_equal(actual_i, expected_i)
    np.testing.assert_allclose(actual_d, expected_d, rtol=1e-14)


@pytest.mark.parametrize("radius", [0.001, 0.01, 0.1, 1.0, 3.0, 10.0])
@pytest.mark.parametrize("threads", [1, 4])
def test_double_radius_and_flat_query(radius, threads):
    chord = arcsec_to_chord(radius)
    data = np.array([[chord * (1 - 1e-9), 0.0, 0.0], [chord * (1 + 1e-9), 0.0, 0.0]])
    tree = pynanoflann.KDTree(leaf_size=16)
    tree.fit(data, n_thread_build=threads)
    query = np.zeros((2, 3))
    _, indices = tree.radius_neighbors(query, radius=chord, n_jobs=threads)
    assert [x.tolist() for x in indices] == [[0], [0]]
    rows, columns = tree.index.radius_neighbors_flat(query, chord**2, threads)
    np.testing.assert_array_equal(rows, [0, 1])
    np.testing.assert_array_equal(columns, [0, 0])


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_build_thread_validation(threads):
    tree = pynanoflann.KDTree()
    with pytest.raises(ValueError, match="positive integer"):
        tree.fit(np.zeros((1, 3)), n_thread_build=threads)


def test_refit_and_saved_index(tmp_path):
    data = np.random.default_rng(5).normal(size=(100, 3))
    tree = pynanoflann.KDTree(leaf_size=16)
    tree.fit(data, n_thread_build=4)
    filename = str(tmp_path / "index.bin")
    tree.save_index(filename)
    restored = pynanoflann.KDTree(leaf_size=16)
    restored.fit(data, index_path=filename)
    for a, b in zip(
        tree.kneighbors(data, n_neighbors=1),
        restored.kneighbors(data, n_neighbors=1),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    tree.fit(data + 10, n_thread_build=1)
    distances, _ = tree.kneighbors(data, n_neighbors=1)
    assert np.all(distances > 1)


def test_unfitted_native_object_destruction():
    tree = pynanoflann.nanoflann_ext.KDTree64(1, 16, "l2", 1.0)
    del tree
    gc.collect()
