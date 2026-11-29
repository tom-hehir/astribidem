"""SkyPositionTree contract tests against a brute-force O(n^2) oracle."""

from __future__ import annotations

import os
import pickle

import numpy as np
import pytest

from astribidem.sky_position_tree import (
    SkyPositionTree,
    arcsec_to_chord,
    available_cpu_count,
    chord_to_arcsec,
    radec_to_xyz,
    resolve_workers,
)


def _brute_force_pairs(xyz_a, xyz_b, radius_arcsec):
    """Every (i, j, sep) with sep <= radius, lexsorted by (i, j)."""
    chord = np.linalg.norm(xyz_a[:, None, :] - xyz_b[None, :, :], axis=-1)
    sep = chord_to_arcsec(chord)
    i, j = np.nonzero(sep <= radius_arcsec + 1e-12)
    return i.astype(np.int64), j.astype(np.int64), sep[i, j]


def _random_patch(rng, n, *, ra0=150.0, dec0=0.0, span=0.05):
    ra = rng.uniform(ra0, ra0 + span, n)
    dec = rng.uniform(dec0, dec0 + span, n)
    return ra, dec


@pytest.mark.parametrize("radius", [0.5, 1.0, 5.0])
def test_all_pairs_matches_brute_force(radius):
    rng = np.random.default_rng(7)
    ra_a, dec_a = _random_patch(rng, 400)
    ra_b, dec_b = _random_patch(rng, 300)
    a = SkyPositionTree(ra_a, dec_a)
    b = SkyPositionTree(ra_b, dec_b)

    i, j, sep = a.all_pairs(b, radius)
    oi, oj, osep = _brute_force_pairs(a.xyz, b.xyz, radius)

    np.testing.assert_array_equal(i, oi)
    np.testing.assert_array_equal(j, oj)
    np.testing.assert_allclose(sep, osep, rtol=0, atol=1e-9)
    # Deterministic lexsorted emission.
    assert np.all(np.lexsort((j, i)) == np.arange(len(i)))


def test_self_pairs_matches_brute_force():
    rng = np.random.default_rng(11)
    ra, dec = _random_patch(rng, 500, span=0.01)
    tree = SkyPositionTree(ra, dec)

    i, j, sep = tree.self_pairs(2.0)
    oi, oj, osep = _brute_force_pairs(tree.xyz, tree.xyz, 2.0)
    keep = oi < oj  # oracle emits both directions and identity pairs
    np.testing.assert_array_equal(i, oi[keep])
    np.testing.assert_array_equal(j, oj[keep])
    np.testing.assert_allclose(sep, osep[keep], rtol=0, atol=1e-9)
    assert np.all(i < j)


def test_self_pairs_includes_exact_duplicates():
    ra = np.array([10.0, 10.0, 11.0])
    dec = np.array([0.0, 0.0, 0.0])
    i, j, sep = SkyPositionTree(ra, dec).self_pairs(0.5)
    assert i.tolist() == [0]
    assert j.tolist() == [1]
    assert sep[0] == 0.0


def test_boundary_behaviour_is_consistent_across_paths():
    # A pair ~one arcsecond apart; probe radii straddling and pinning the
    # measured separation. Whatever the float rounding does exactly at the
    # bound, the all-pairs, k-truncated, and self-match paths must agree, and
    # the strict above/below cases must include/exclude respectively.
    ra = np.array([180.0])
    dec = np.array([0.0])
    partner_ra = np.array([180.0 + 1.0 / 3600.0])
    a = SkyPositionTree(ra, dec)
    b = SkyPositionTree(partner_ra, dec)
    both = SkyPositionTree(np.concatenate([ra, partner_ra]), np.zeros(2))

    _, _, sep = a.all_pairs(b, 2.0)
    sep0 = float(sep[0])

    for radius in (sep0 * (1 - 1e-9), sep0, sep0 * (1 + 1e-9)):
        n_full = len(a.all_pairs(b, radius)[0])
        n_k = len(a.all_pairs(b, radius, k=1)[0])
        n_self = len(both.self_pairs(radius)[0])
        assert n_full == n_k == n_self
    assert len(a.all_pairs(b, sep0 * (1 + 1e-9))[0]) == 1
    assert len(a.all_pairs(b, sep0 * (1 - 1e-9))[0]) == 0


@pytest.mark.parametrize("k", [1, 2])
def test_k_truncation_matches_brute_force(k):
    rng = np.random.default_rng(3)
    ra_a, dec_a = _random_patch(rng, 200, span=0.005)
    ra_b, dec_b = _random_patch(rng, 200, span=0.005)
    a = SkyPositionTree(ra_a, dec_a)
    b = SkyPositionTree(ra_b, dec_b)
    radius = 5.0

    i, j, sep = a.all_pairs(b, radius, k=k)
    oi, oj, osep = _brute_force_pairs(a.xyz, b.xyz, radius)
    for row in range(len(ra_a)):
        mine = sorted(sep[i == row])
        oracle = sorted(osep[oi == row])[:k]
        np.testing.assert_allclose(mine, oracle, rtol=0, atol=1e-9)


def test_chunked_join_is_bit_identical_to_serial():
    rng = np.random.default_rng(19)
    ra_a, dec_a = _random_patch(rng, 1000)
    ra_b, dec_b = _random_patch(rng, 800)
    a = SkyPositionTree(ra_a, dec_a)
    b = SkyPositionTree(ra_b, dec_b)

    serial = a.all_pairs(b, 3.0)
    chunks = list(a.all_pairs_chunks(b, 3.0, workers=4, chunk_rows=137))
    chunked = [np.concatenate([chunk[k] for chunk in chunks]) for k in range(3)]
    for s, c in zip(serial, chunked, strict=True):
        np.testing.assert_array_equal(s, c)


def test_empty_inputs():
    empty = SkyPositionTree(np.empty(0), np.empty(0))
    other = SkyPositionTree(np.array([1.0]), np.array([0.0]))
    i, j, sep = empty.all_pairs(other, 1.0)
    assert len(i) == len(j) == len(sep) == 0
    i, j, sep = empty.self_pairs(1.0)
    assert len(i) == 0


def test_validation_errors():
    tree = SkyPositionTree(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="k must be >= 1"):
        tree.all_pairs(tree, 1.0, k=0)
    with pytest.raises(ValueError, match="workers"):
        resolve_workers(0)


def _set_cpu_functions(monkeypatch, *, process=None, affinity=None, machine=None):
    """Replace the OS CPU-count functions; ``None`` removes or empties one."""
    for name, value in (
        ("process_cpu_count", process),
        ("sched_getaffinity", affinity),
    ):
        if value is None:
            monkeypatch.delattr(os, name, raising=False)
        else:
            monkeypatch.setattr(os, name, value, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: machine)


def test_available_cpu_count_prefers_process_cpu_count(monkeypatch):
    _set_cpu_functions(
        monkeypatch,
        process=lambda: 3,
        affinity=lambda pid: {0, 1, 2, 3, 4},
        machine=40,
    )
    assert available_cpu_count() == 3
    assert resolve_workers(-1) == 3


def test_available_cpu_count_falls_back_to_affinity_mask(monkeypatch):
    def affinity(pid):
        assert pid == 0
        return {2, 5, 7, 9}

    _set_cpu_functions(monkeypatch, affinity=affinity, machine=40)
    assert available_cpu_count() == 4
    assert resolve_workers(-1) == 4


def test_available_cpu_count_falls_back_to_cpu_count(monkeypatch):
    _set_cpu_functions(monkeypatch, machine=40)
    assert available_cpu_count() == 40
    assert resolve_workers(-1) == 40


@pytest.mark.parametrize("process", [None, lambda: None])
def test_available_cpu_count_is_at_least_one(monkeypatch, process):
    _set_cpu_functions(monkeypatch, process=process, machine=None)
    assert available_cpu_count() == 1
    assert resolve_workers(-1) == 1


@pytest.mark.parametrize("workers", [1, 2, 64])
def test_resolve_workers_keeps_positive_counts(monkeypatch, workers):
    _set_cpu_functions(monkeypatch, process=lambda: 3, machine=40)
    assert resolve_workers(workers) == workers


@pytest.mark.parametrize("workers", [0, -2, -40])
def test_resolve_workers_rejects_other_counts(workers):
    with pytest.raises(ValueError, match="workers must be >= 1 or -1"):
        resolve_workers(workers)


def test_radec_chord_roundtrip():
    sep = chord_to_arcsec(np.array([arcsec_to_chord(0.7)]))
    assert sep[0] == pytest.approx(0.7, abs=1e-12)
    xyz = radec_to_xyz(np.array([120.0]), np.array([-45.0]))
    assert np.linalg.norm(xyz[0]) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("radius", [0.0, -1.0, float("nan")])
def test_all_pairs_refuses_a_radius_that_is_not_positive_and_finite(radius):
    tree = SkyPositionTree(np.array([10.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="positive number of arcseconds"):
        tree.all_pairs(tree, radius)


def test_a_saved_tree_loads_with_the_same_queries_and_one_coordinate_buffer(tmp_path):
    rng = np.random.default_rng(3)
    original = SkyPositionTree(*_random_patch(rng, 500))
    partner = SkyPositionTree(*_random_patch(rng, 300))
    path = tmp_path / "tree.pkl"
    original.save(path)
    loaded = SkyPositionTree.load(path)
    np.testing.assert_array_equal(loaded.xyz, original.xyz)
    # Like a freshly built tree, the loaded one keeps its vectors once.
    assert np.shares_memory(loaded.xyz, loaded.tree.data)
    for found, expected in (
        (loaded.self_pairs(20.0), original.self_pairs(20.0)),
        (loaded.all_pairs(partner, 20.0), original.all_pairs(partner, 20.0)),
        (partner.all_pairs(loaded, 20.0), partner.all_pairs(original, 20.0)),
    ):
        for x, y in zip(found, expected, strict=True):
            np.testing.assert_array_equal(x, y)


def test_loading_something_other_than_a_tree_is_refused(tmp_path):
    path = tmp_path / "not-a-tree.pkl"
    path.write_bytes(pickle.dumps({"xyz": None}))
    with pytest.raises(TypeError, match="not a SkyPositionTree"):
        SkyPositionTree.load(path)
