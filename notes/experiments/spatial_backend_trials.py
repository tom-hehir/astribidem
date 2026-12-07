"""Local CPU backend prototypes, correctness probes and complete edge timings.

Requires esutil 0.6.17 and locally patched pynanoflann 0.10.0. These are
experiment-only dependencies. No production backend is changed. See the
accompanying notes for patch installation and remaining correctness limits.
"""

import argparse
import gc
import json
import platform
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import esutil
import numpy as np
import pynanoflann
import scipy
from scipy.spatial import cKDTree
from scipy_tree_tuning import catalogues, signature

from astribidem import (
    CatalogKernel,
    EntitywiseCrossmatchConfig,
    KDTreeConfig,
    build_edges,
    resolve,
)
from astribidem import edges as edge_module
from astribidem.kernel import arcsec_to_chord, chord_to_arcsec, radec_to_xyz

BACKENDS = {
    "scipy": {"kind": "scipy"},
    "scipy-w4": {"kind": "scipy", "workers": 4},
    "scipy-w4-loose-chunks": {"kind": "scipy", "workers": 4, "loose_chunks": True},
    "scipy-loose": {"kind": "scipy", "compact_nodes": False, "balanced_tree": False},
    "nano-b1-q1": {"kind": "nano", "build_threads": 1, "query_threads": 1},
    "nano-b4-q1": {"kind": "nano", "build_threads": 4, "query_threads": 1},
    "nano-b4-q4": {"kind": "nano", "build_threads": 4, "query_threads": 4},
    "nano-flat-b1-q1": {
        "kind": "nano",
        "build_threads": 1,
        "query_threads": 1,
        "flat": True,
    },
    "nano-flat-b4-q1": {
        "kind": "nano",
        "build_threads": 4,
        "query_threads": 1,
        "flat": True,
    },
    "nano-flat-b4-q4": {
        "kind": "nano",
        "build_threads": 4,
        "query_threads": 4,
        "flat": True,
    },
    "htm10": {"kind": "htm", "depth": 10},
    "htm14": {"kind": "htm", "depth": 14},
}


def empty_pairs():
    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0)


class ChunkPrototypeKernel(CatalogKernel):
    """Experiment only: retain default main trees and use cheaper chunk trees."""

    def _make_tree(self, xyz):
        if len(xyz) < len(self.xyz):
            return cKDTree(xyz, leafsize=16, compact_nodes=False, balanced_tree=False)
        return super()._make_tree(xyz)


class PrototypeKernel:
    """Keep the public edge/policy code; replace only its geometric operations."""

    def __init__(self, ra, dec, *, config, name=None, tree_config=None):
        self.config = config
        self.ra, self.dec = np.asarray(ra, dtype=float), np.asarray(dec, dtype=float)
        self.xyz = radec_to_xyz(self.ra, self.dec, name=name)
        self.index = None
        if not len(self):
            return
        if config["kind"] == "nano":
            self.index = pynanoflann.KDTree(leaf_size=16)
            self.index.fit(self.xyz, n_thread_build=config["build_threads"])
        else:
            self.index = esutil.htm.Matcher(config["depth"], self.ra, self.dec)

    def __len__(self):
        return len(self.xyz)

    def all_pairs(self, other, radius_arcsec, *, workers=1):
        chunks = list(self.all_pairs_chunks(other, radius_arcsec, workers=workers))
        return tuple(np.concatenate([p[k] for p in chunks]) for k in range(3))

    def all_pairs_chunks(self, other, radius_arcsec, *, workers=1, chunk_rows=None):
        if not len(self) or not len(other):
            yield empty_pairs()
            return
        # Bound ragged Python/native result batches; not a global output bound.
        chunk_rows = chunk_rows or 25_000
        chord = arcsec_to_chord(radius_arcsec)
        for lo in range(0, len(self), chunk_rows):
            hi = min(lo + chunk_rows, len(self))
            if self.config.get("flat"):
                i, j = other.index.index.radius_neighbors_flat(
                    self.xyz[lo:hi],
                    np.nextafter(chord, np.inf) ** 2,
                    self.config["query_threads"],
                )
                i = i + lo
            elif self.config["kind"] == "nano":
                # nanoflann's radius predicate is strict. Enlarge candidates,
                # then enforce the inclusive chord predicate on original XYZ.
                _, neighbors = other.index.radius_neighbors(
                    self.xyz[lo:hi],
                    radius=np.nextafter(chord, np.inf),
                    n_jobs=self.config["query_threads"],
                )
                sizes = np.fromiter((len(x) for x in neighbors), dtype=np.int64)
                i = np.repeat(np.arange(lo, hi, dtype=np.int64), sizes)
                j = np.concatenate(neighbors)
            else:
                # Experimental guard against acos/cos rounding in native HTM.
                # This empirically tested margin is not a global error proof.
                i, j, _ = other.index.match(
                    self.ra[lo:hi],
                    self.dec[lo:hi],
                    (radius_arcsec + 0.05) / 3600,
                    maxmatch=0,
                )
                i = np.asarray(i, dtype=np.int64) + lo
                j = np.asarray(j, dtype=np.int64)
            distances = np.linalg.norm(self.xyz[i] - other.xyz[j], axis=1)
            keep = distances <= chord
            i, j, distances = i[keep], j[keep], distances[keep]
            order = np.lexsort((j, i))
            yield i[order], j[order], chord_to_arcsec(distances[order])

    def self_pairs(self, radius_arcsec):
        i, j, distances = self.all_pairs(self, radius_arcsec)
        keep = i < j
        return i[keep], j[keep], distances[keep]


@contextmanager
def backend(name):
    original = edge_module.CatalogKernel
    config = BACKENDS[name]
    if config["kind"] != "scipy":
        edge_module.CatalogKernel = lambda *args, **kw: PrototypeKernel(
            *args, config=config, **kw
        )
    elif config.get("loose_chunks"):
        edge_module.CatalogKernel = ChunkPrototypeKernel
    elif "compact_nodes" in config:
        edge_module.CatalogKernel = lambda *args, **kw: original(
            *args,
            **{
                **kw,
                "tree_config": KDTreeConfig(
                    compact_nodes=config["compact_nodes"],
                    balanced_tree=config["balanced_tree"],
                ),
            },
        )
    try:
        yield
    finally:
        edge_module.CatalogKernel = original


def assert_pairs(actual, expected):
    for k in (0, 1):
        np.testing.assert_array_equal(actual[k], expected[k])
    np.testing.assert_allclose(actual[2], expected[2], rtol=1e-13, atol=1e-10)


def assert_oracle(actual, expected, distances, radius, rounding, label):
    """Report ulp-scale cutoff differences separately; never hide larger errors."""
    chord = arcsec_to_chord(radius)
    ambiguous = np.abs(distances - chord) <= 8 * np.spacing(chord)
    actual_set = set(zip(actual[0], actual[1], strict=True))
    expected_set = set(zip(expected[0], expected[1], strict=True))
    difference = actual_set.symmetric_difference(expected_set)
    if difference:
        assert all(ambiguous[i, j] for i, j in difference), difference
        rounding.append({"case": label, "radius": radius, "pairs": len(difference)})
    assert len(actual_set) == len(actual[0]), "duplicate output pairs"
    np.testing.assert_allclose(
        actual[2],
        chord_to_arcsec(distances[actual[0], actual[1]]),
        rtol=1e-13,
        atol=1e-10,
    )
    filtered = []
    for pairs in (actual, expected):
        keep = ~ambiguous[pairs[0], pairs[1]]
        filtered.append(tuple(x[keep] for x in pairs))
    assert_pairs(*filtered)


def compare_edges(actual, expected):
    for a, b in zip(actual.surveys, expected.surveys, strict=True):
        for field in ("dropped_rows", "kept_rows", "disputed_rows"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    for names in expected.pairs:
        a, b = sorted(names)
        assert_pairs(actual.oriented_edges(a, b), expected.oriented_edges(a, b))


def correctness(names):
    rng = np.random.default_rng(420)
    cases = []
    for radius in [0.001, 0.01, 0.1, 1.0, 3.0, 10.0]:
        offsets = radius * np.array([0, 0, 0.5, 1 - 1e-9, 1, 1 + 1e-9, 1.5])
        cases.append(
            (
                "cutoff",
                (np.array([0.0]), np.array([0.0])),
                (offsets / 3600, np.zeros(len(offsets))),
                radius,
            )
        )
    for center in [(0.0, 0.0), (359.99999, 0.0), (120.0, 89.99999), (280.0, -89.99999)]:
        a = (
            (center[0] + rng.normal(0, 1e-4, 80)) % 360,
            np.clip(center[1] + rng.normal(0, 1e-5, 80), -90, 90),
        )
        b = tuple(x.copy() for x in a)
        for radius in [0.001, 0.1, 1.0]:
            cases.append(("wrap_poles_duplicates", a, b, radius))
    cases.extend(
        [
            (
                "empty_source",
                (np.array([]), np.array([])),
                (np.array([1.0]), np.array([2.0])),
                1.0,
            ),
            (
                "empty_target",
                (np.array([1.0]), np.array([2.0])),
                (np.array([]), np.array([])),
                1.0,
            ),
        ]
    )
    report = {}
    for name in names:
        failures = []
        rounding = []
        for label, a, b, radius in cases:
            ax, bx = radec_to_xyz(*a), radec_to_xyz(*b)
            distance = np.linalg.norm(ax[:, None] - bx[None, :], axis=2)
            i, j = np.nonzero(distance <= arcsec_to_chord(radius))
            oracle = i, j, chord_to_arcsec(distance[i, j])
            try:
                if BACKENDS[name]["kind"] == "scipy":
                    config = BACKENDS[name]
                    factory = (
                        ChunkPrototypeKernel
                        if config.get("loose_chunks")
                        else CatalogKernel
                    )
                    tree_config = KDTreeConfig(
                        compact_nodes=config.get("compact_nodes", True),
                        balanced_tree=config.get("balanced_tree", True),
                    )
                    ka, kb = (factory(*c, tree_config=tree_config) for c in (a, b))
                else:
                    ka, kb = (
                        PrototypeKernel(*c, config=BACKENDS[name]) for c in (a, b)
                    )
                actual = ka.all_pairs(kb, radius)
                assert_oracle(actual, oracle, distance, radius, rounding, label)
                self_dist = np.linalg.norm(ax[:, None] - ax[None, :], axis=2)
                si, sj = np.nonzero(np.triu(self_dist <= arcsec_to_chord(radius), 1))
                assert_oracle(
                    ka.self_pairs(radius),
                    (si, sj, chord_to_arcsec(self_dist[si, sj])),
                    self_dist,
                    radius,
                    rounding,
                    label + "_self",
                )
                parts = list(ka.all_pairs_chunks(kb, radius, chunk_rows=7))
                assert_pairs(
                    tuple(np.concatenate([p[k] for p in parts]) for k in range(3)),
                    actual,
                )
            except Exception as exc:
                failures.append(
                    {"case": label, "radius": radius, "error": str(exc)[:600]}
                )
        data = dict(zip(("a", "b"), catalogues("clusters", 250, 721), strict=True))
        expected = build_edges(data, radius_arcsec=1.0, dedupe_radius_arcsec=0.2)
        try:
            with backend(name):
                actual = build_edges(data, radius_arcsec=1.0, dedupe_radius_arcsec=0.2)
            compare_edges(actual, expected)
            expected_table = resolve(expected, EntitywiseCrossmatchConfig())
            actual_table = resolve(actual, EntitywiseCrossmatchConfig())
            assert actual_table.equals(expected_table, check_metadata=True)
        except Exception as exc:
            failures.append(
                {"case": "public_edges_and_resolution", "error": str(exc)[:600]}
            )
        report[name] = {
            "cases": len(cases) + 1,
            "failures": failures,
            "boundary_rounding": rounding,
        }
    return report


def run_trial(name, data, dedupe):
    gc.collect()
    with backend(name):
        start = time.perf_counter()
        settings, kernels = edge_module.prepare_edge_build(
            data, radius_arcsec=1.0, dedupe_radius_arcsec=dedupe
        )
        prepared = time.perf_counter()
        edges = edge_module.build_prepared_edges(
            settings, kernels, workers=BACKENDS[name].get("workers", 1)
        )
        finished = time.perf_counter()
    del kernels
    return edges, {
        "prepare_s": prepared - start,
        "search_and_dedupe_s": finished - prepared,
        "total_s": finished - start,
        "pairs": len(edges.oriented_edges("a", "b")[0]),
        "index_hash": signature(edges.oriented_edges("a", "b")[:2]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--shapes", nargs="+", default=["full_sky", "patch", "clusters"]
    )
    parser.add_argument(
        "--backends", nargs="+", choices=list(BACKENDS), default=list(BACKENDS)
    )
    parser.add_argument("--dedupe", type=float, default=0.2)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "esutil": version("esutil"),
        "pynanoflann": version("pynanoflann"),
        "settings": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "backend_configs": {n: BACKENDS[n] for n in args.backends},
        "correctness": correctness(args.backends),
        "trials": [],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["correctness"], indent=2), flush=True)
    if args.check_only:
        return
    valid = [n for n in args.backends if not report["correctness"][n]["failures"]]
    rng = np.random.default_rng(481)
    for shape in args.shapes:
        data = dict(zip(("a", "b"), catalogues(shape, args.rows, 721), strict=True))
        expected, _ = run_trial("scipy", data, args.dedupe)
        for name in valid:
            actual, _ = run_trial(name, data, args.dedupe)
            compare_edges(actual, expected)
        for repeat in range(args.repeats):
            for name in rng.permutation(valid):
                actual, timing = run_trial(str(name), data, args.dedupe)
                compare_edges(actual, expected)
                report["trials"].append(
                    {"backend": str(name), "shape": shape, "repeat": repeat, **timing}
                )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"{shape}: repeat {repeat + 1}/{args.repeats}", flush=True)


if __name__ == "__main__":
    main()
