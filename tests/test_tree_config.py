"""Construction tuning must reach every tree without changing match results."""

import json
import pickle
from dataclasses import asdict

import numpy as np
import pytest

from astribidem import (
    EntitywiseCrossmatchConfig,
    KDTreeConfig,
    SkyPositionTree,
    SpatialLink,
    build_band,
    build_edges,
    build_edges_by_band,
    build_edges_from_trees,
    build_edges_from_trees_to_directory,
    build_edges_to_directory,
    crossmatch,
    match_hub_and_spoke,
    prepare_band_build,
    read_edges,
    resolve,
    sweep_boundaries,
    write_band_layout,
)
from astribidem import sky_position_tree as kernel_module


@pytest.mark.parametrize("leafsize", [1, 32])
@pytest.mark.parametrize("compact_nodes", [False, True])
@pytest.mark.parametrize("balanced_tree", [False, True])
def test_tuning_preserves_pairs_and_chunked_results(
    leafsize, compact_nodes, balanced_tree
):
    rng = np.random.default_rng(872)
    ra = (360 + rng.normal(0, 0.0001, 40)) % 360
    dec = rng.normal(0, 0.0001, 40)
    ra[1], dec[1] = ra[0], dec[0]  # distinct coincident rows
    baseline = SkyPositionTree(ra, dec)
    tuned = SkyPositionTree(
        ra,
        dec,
        tree_config=KDTreeConfig(leafsize, compact_nodes, balanced_tree),
    )
    assert np.shares_memory(tuned.xyz, tuned.tree.data)
    for expected, actual in zip(
        baseline.self_pairs(0.4), tuned.self_pairs(0.4), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    expected = baseline.all_pairs(baseline, 0.4)
    chunks = list(tuned.all_pairs_chunks(tuned, 0.4, workers=2, chunk_rows=7))
    for axis in range(3):
        np.testing.assert_array_equal(tuned.all_pairs(tuned, 0.4)[axis], expected[axis])
        np.testing.assert_array_equal(
            np.concatenate([c[axis] for c in chunks]), expected[axis]
        )


@pytest.mark.parametrize(
    "route",
    [
        "memory",
        "crossmatch",
        "streamed",
        "banded",
        "band_tasks",
        "hub",
        "trees",
        "streamed_trees",
    ],
)
def test_public_routes_propagate_config_and_preserve_outputs(
    tmp_path, monkeypatch, route
):
    surveys = {
        "a": (
            np.array([0.0, 0.0, 30.0, 150.0]),
            np.array([0.0, 0.0, 0.00001, 89.9999]),
        ),
        "b": (np.array([0.00001, 30.0, 150.0]), np.array([0.0, -0.00001, 89.9999])),
    }
    settings = dict(radius_arcsec=1.0, dedupe_radius_arcsec=0.1)
    mode = EntitywiseCrossmatchConfig()
    config = KDTreeConfig(leafsize=2, compact_nodes=False, balanced_tree=False)
    expected = crossmatch(surveys, mode=mode, **settings)
    hub_settings = dict(
        anchor="a",
        links={"b": SpatialLink(1.0)},
        coordinates=surveys,
        dedupe_radius_arcsec=0.1,
    )
    if route == "hub":
        expected = match_hub_and_spoke(**hub_settings)
    built = []
    original = kernel_module.cKDTree

    def make_tree(xyz, **kwargs):
        built.append(kwargs)
        return original(xyz, **kwargs)

    monkeypatch.setattr(kernel_module, "cKDTree", make_tree)
    if route in ("trees", "streamed_trees"):
        trees = {
            name: SkyPositionTree(*coords, tree_config=config)
            for name, coords in surveys.items()
        }
        if route == "trees":
            actual = resolve(build_edges_from_trees(trees, **settings), mode)
        else:
            directory = tmp_path / "edges"
            build_edges_from_trees_to_directory(
                trees, directory, chunk_rows=1, workers=2, **settings
            )
            actual = resolve(read_edges(directory), mode)
    elif route == "memory":
        actual = resolve(build_edges(surveys, tree_config=config, **settings), mode)
    elif route == "crossmatch":
        actual = crossmatch(surveys, mode=mode, tree_config=config, **settings)
    elif route == "hub":
        actual = match_hub_and_spoke(tree_config=config, **hub_settings)
    else:
        directory = tmp_path / "edges"
        if route == "streamed":
            build_edges_to_directory(
                surveys,
                directory,
                tree_config=config,
                chunk_rows=1,
                workers=2,
                **settings,
            )
        else:
            layout = tmp_path / "layout"
            write_band_layout(
                layout, {n: [c] for n, c in surveys.items()}, band_height_deg=1.0
            )
            if route == "banded":
                build_edges_by_band(layout, directory, tree_config=config, **settings)
            else:
                bands = prepare_band_build(
                    layout, directory, tree_config=config, **settings
                )
                plan = json.loads((directory / "band-build.json").read_text())
                assert plan["tree_config"] == asdict(config)
                for band in bands:
                    build_band(directory, band)
                sweep_boundaries(directory)
        actual = resolve(read_edges(directory), mode)
    assert built
    assert all(kwargs == asdict(config) for kwargs in built)
    assert actual.equals(expected, check_metadata=True)


@pytest.mark.parametrize("value", [0, -1])
def test_leafsize_must_be_positive(value):
    with pytest.raises(ValueError, match="leafsize"):
        KDTreeConfig(leafsize=value)


@pytest.mark.parametrize("value", [True, 1.5, "16"])
def test_leafsize_must_be_an_integer(value):
    with pytest.raises(TypeError, match="leafsize"):
        KDTreeConfig(leafsize=value)


@pytest.mark.parametrize("field", ["compact_nodes", "balanced_tree"])
def test_tree_switches_reject_truthy_strings(field):
    with pytest.raises(TypeError, match=field):
        KDTreeConfig(**{field: "false"})


def test_tree_config_rejects_untyped_mapping():
    with pytest.raises(TypeError, match="tree_config"):
        SkyPositionTree([], [], tree_config={"leafsize": 8})


@pytest.mark.parametrize("method", ["pickle", "save"])
def test_saved_tree_keeps_configuration_for_later_chunks(tmp_path, monkeypatch, method):
    config = KDTreeConfig(leafsize=2, compact_nodes=False, balanced_tree=False)
    tree = SkyPositionTree(np.linspace(0, 0.001, 12), np.zeros(12), tree_config=config)
    if method == "save":
        path = tmp_path / "tree.pkl"
        tree.save(path)
        restored = SkyPositionTree.load(path)
    else:
        restored = pickle.loads(pickle.dumps(tree))
    assert restored.tree_config == config
    assert np.shares_memory(restored.xyz, restored.tree.data)
    built = []
    original = kernel_module.cKDTree

    def make_tree(xyz, **kwargs):
        built.append(kwargs)
        return original(xyz, **kwargs)

    monkeypatch.setattr(kernel_module, "cKDTree", make_tree)
    expected = list(tree.all_pairs_chunks(tree, 0.2, chunk_rows=3))
    actual = list(restored.all_pairs_chunks(restored, 0.2, chunk_rows=3))
    assert built and all(kwargs == asdict(config) for kwargs in built)
    for left, right in zip(actual, expected, strict=True):
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(a, b)


def test_tree_state_from_before_configuration_support_uses_defaults():
    original = SkyPositionTree(np.array([0.0, 1.0]), np.zeros(2))
    restored = SkyPositionTree.__new__(SkyPositionTree)
    restored.__setstate__({"tree": original.tree})
    assert restored.tree_config == KDTreeConfig()
    assert len(list(restored.all_pairs_chunks(original, 1.0, chunk_rows=1))) == 2
