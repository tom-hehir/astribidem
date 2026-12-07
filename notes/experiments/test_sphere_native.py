"""Optional geometric probes for the isolated sphere experiment."""

import gc

import hpgeom
import numpy as np
import pytest
import sphere_native

from astribidem.kernel import arcsec_to_chord, radec_to_xyz


@pytest.mark.parametrize("nside", [1024, 4096, 16384])
@pytest.mark.parametrize("nest", [True, False])
@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("fact", [1, 4])
def test_healpix_pixel_boundaries(nside, nest, grouped, fact):
    # Face seams, equatorial/polar regions and random pixels; perturb both sides
    # of actual HEALPix corners rather than merely testing random sky positions.
    rng = np.random.default_rng(512)
    pixels = [0, 12 * nside * nside - 1, *rng.integers(0, 12 * nside * nside, 12)]
    ra, dec = [], []
    for pixel in pixels:
        lon, lat = hpgeom.boundaries(nside, int(pixel), step=1, nest=nest)
        for dx in (-2e-6, 0, 2e-6):
            ra.extend((lon + dx) % 360)
            dec.extend(np.clip(lat + dx, -90, 90))
    xyz = radec_to_xyz(np.array(ra), np.array(dec))
    index = sphere_native.HPIndex(xyz, nside, nest)
    distance = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    for radius in (0.001, 0.01, 0.1, 1, 10):
        chord = arcsec_to_chord(radius)
        i, j = index.radius(xyz, chord, 4, grouped, fact)
        keep = np.linalg.norm(xyz[i] - xyz[j], axis=1) <= chord
        found = set(zip(i[keep], j[keep], strict=True))
        expected = set(zip(*np.nonzero(distance <= chord), strict=True))
        assert found == expected
        assert len(found) == np.count_nonzero(keep)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("k", [1, 7, 600])
def test_s2_knn(threads, k):
    rng = np.random.default_rng(492)
    xyz = rng.normal(size=(500, 3))
    xyz /= np.linalg.norm(xyz, axis=1)[:, None]
    xyz[1:4] = xyz[0]  # Distinct rows at coincident positions.
    query = xyz[:80].copy()
    index = sphere_native.S2Index(xyz)
    i, j = index.knn(query, k, threads)
    truth = np.linalg.norm(query[:, None] - xyz[None, :], axis=2)
    for row in range(len(query)):
        selected = j[i == row]
        assert len(selected) == min(k, len(xyz))
        assert len(set(selected)) == len(selected)
        np.testing.assert_allclose(
            np.sort(truth[row, selected]),
            np.sort(truth[row])[:k],
            rtol=1e-14,
            atol=1e-15,
        )


@pytest.mark.parametrize("kind", ["s2", "hp"])
def test_owned_coordinates_and_empty(kind):
    def factory(x):
        return (
            sphere_native.S2Index(x) if kind == "s2" else sphere_native.HPIndex(x, 4096)
        )

    def query(index, x):
        args = [x, arcsec_to_chord(1), 4]
        if kind == "hp":
            args.append(False)
        return index.radius(*args)

    xyz = radec_to_xyz(np.array([0.0, 0.0, 90.0]), np.array([0.0, 0.0, 0.0]))
    original = xyz.copy()
    index = factory(xyz)
    xyz[:] = 0
    del xyz
    gc.collect()
    i, j = query(index, original[:1])
    assert set(zip(i, j, strict=True)) == {(0, 0), (0, 1)}
    empty = np.empty((0, 3))
    assert len(query(factory(empty), original)[0]) == 0
    assert len(query(index, empty)[0]) == 0
