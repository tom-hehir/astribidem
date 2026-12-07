"""Reproducible synthetic two-catalogue search benchmark; not a CI test.

Run from the checkout's Python environment. Results include coordinate
preparation, complete pair output, sorting and angular-distance conversion.
Hashing verifies identical outputs across configurations, outside timings.
"""

import argparse
import gc
import hashlib
import itertools
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy

from astribidem import CatalogKernel, KDTreeConfig, build_edges
from astribidem.kernel import radec_to_xyz, xyz_to_radec


def coordinates(shape, n, rng):
    if shape == "full_sky":
        return rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    if shape == "patch":
        return rng.uniform(175, 185, n), rng.uniform(-5, 5, n)
    if shape == "thin_band":
        return rng.uniform(0, 360, n), rng.normal(0, 0.01, n)
    centers = np.random.default_rng(91).uniform(-4, 4, (32, 2))
    groups = rng.integers(0, len(centers), n)
    points = centers[groups] + rng.normal(0, 0.02, (n, 2))
    background = rng.random(n) < 0.3
    points[background] = rng.uniform(-5, 5, (background.sum(), 2))
    return (points[:, 0] + 180) % 360, points[:, 1]


def catalogues(shape, n, seed):
    rng = np.random.default_rng(seed)
    a = coordinates(shape, n, rng)
    independent = radec_to_xyz(*coordinates(shape, n, rng))
    b = radec_to_xyz(*a)
    # Shared sources with small offsets, plus 20% unrelated sources.
    b += rng.normal(0, np.deg2rad(0.1 / 3600), b.shape)
    b /= np.linalg.norm(b, axis=1)[:, None]
    unrelated = rng.random(n) < 0.2
    b[unrelated] = independent[unrelated]
    b = xyz_to_radec(b)
    # One percent coincident rows, preserving original array size.
    for ra, dec in (a, b):
        count = n // 100
        ra[-count:], dec[-count:] = ra[:count], dec[:count]
    # Random row order is fixed across configurations.
    return tuple(
        tuple(col[order] for col in c)
        for c, order in ((a, rng.permutation(n)), (b, rng.permutation(n)))
    )


def signature(parts):
    digest = hashlib.sha256()
    for part in parts:
        digest.update(np.ascontiguousarray(part).view(np.uint8))
    return digest.hexdigest()


def trial(data, config, radius, dedupe, workers, chunk_rows):
    gc.collect()
    start = time.perf_counter()
    a, b = (CatalogKernel(*c, tree_config=config) for c in data)
    prepare = time.perf_counter() - start
    start = time.perf_counter()
    own = [k.self_pairs(dedupe) for k in (a, b)]
    self_search = time.perf_counter() - start
    start = time.perf_counter()
    if chunk_rows:
        chunks = list(
            a.all_pairs_chunks(b, radius, workers=workers, chunk_rows=chunk_rows)
        )
        pairs = tuple(np.concatenate([chunk[i] for chunk in chunks]) for i in range(3))
    else:
        pairs = a.all_pairs(b, radius, workers=workers)
    join = time.perf_counter() - start
    return {
        "prepare_s": prepare,
        "self_search_s": self_search,
        "join_s": join,
        "without_dedupe_s": prepare + join,
        "with_self_search_s": prepare + self_search + join,
        "nodes": [a.tree.size, b.tree.size],
        "pairs": len(pairs[0]),
        "self_pairs": [len(p[0]) for p in own],
        "sha256": [signature(p) for p in [*own, pairs]],
    }


def api_trial(data, config, radius, dedupe, workers, chunk_rows):
    """Time the real public edge build, including dedupe and active-row filtering."""
    if chunk_rows is not None:
        raise ValueError("--api uses build_edges, which has no chunk_rows argument")
    gc.collect()
    start = time.perf_counter()
    edges = build_edges(
        dict(zip(("a", "b"), data, strict=True)),
        radius_arcsec=radius,
        dedupe_radius_arcsec=dedupe,
        tree_config=config,
        workers=workers,
    )
    elapsed = time.perf_counter() - start
    parts = [edges.oriented_edges("a", "b")]
    parts.extend((s.dropped_rows, s.kept_rows, s.disputed_rows) for s in edges.surveys)
    return {
        "build_edges_s": elapsed,
        "pairs": len(parts[0][0]),
        "sha256": [signature(p) for p in parts],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--leafsizes", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument(
        "--shapes", nargs="+", default=["full_sky", "patch", "thin_band", "clusters"]
    )
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--dedupe", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--chunk-rows", type=int)
    parser.add_argument(
        "--api",
        action="store_true",
        help="time public build_edges instead of kernel stages",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_trial = api_trial if args.api else trial
    configs = [
        KDTreeConfig(*p)
        for p in itertools.product(args.leafsizes, [False, True], [False, True])
    ]
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "settings": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "results": [],
    }
    rng = np.random.default_rng(362)
    for shape in args.shapes:
        data = catalogues(shape, args.rows, 721)
        # Warm the same code path before collecting randomized trial order.
        expected = run_trial(
            data,
            KDTreeConfig(),
            args.radius,
            args.dedupe,
            args.workers,
            args.chunk_rows,
        )["sha256"]
        for repeat in range(args.repeats):
            for index in rng.permutation(len(configs)):
                config = configs[index]
                result = run_trial(
                    data,
                    config,
                    args.radius,
                    args.dedupe,
                    args.workers,
                    args.chunk_rows,
                )
                assert result["sha256"] == expected, (shape, config)
                report["results"].append(
                    {
                        "shape": shape,
                        "repeat": repeat,
                        "config": asdict(config),
                        **result,
                    }
                )
            print(f"{shape}: repeat {repeat + 1}/{args.repeats}", flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
