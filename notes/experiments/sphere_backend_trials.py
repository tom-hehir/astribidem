"""Experimental native S2 and HPGeom-backed sparse HEALPix joins.

Build sphere_native first; see sphere-backend-trials.md. Production code is
unchanged. Reuses the earlier edge-build timing and correctness harness.
"""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import spatial_backend_trials as trials
import sphere_native
from scipy_tree_tuning import catalogues
from sklearn.neighbors import BallTree

from astribidem.kernel import arcsec_to_chord, chord_to_arcsec, radec_to_xyz

ORIGINAL = trials.PrototypeKernel


class SphereKernel(ORIGINAL):
    def __init__(self, ra, dec, *, config, name=None, tree_config=None):
        if config["kind"] not in ("s2", "hp", "ball"):
            super().__init__(ra, dec, config=config, name=name, tree_config=tree_config)
            return
        self.config = config
        self.xyz = radec_to_xyz(ra, dec, name=name)
        if config["kind"] == "ball":
            self.latlon = np.ascontiguousarray(np.deg2rad(np.column_stack((dec, ra))))
            self.index = (
                BallTree(self.latlon, metric="haversine", leaf_size=40)
                if len(self)
                else None
            )
            return
        self.index = (
            sphere_native.S2Index(self.xyz)
            if config["kind"] == "s2"
            else sphere_native.HPIndex(
                self.xyz, config["nside"], config.get("nest", True)
            )
        )

    def all_pairs_chunks(self, other, radius_arcsec, *, workers=1, chunk_rows=None):
        if self.config["kind"] not in ("s2", "hp", "ball"):
            yield from super().all_pairs_chunks(
                other, radius_arcsec, workers=workers, chunk_rows=chunk_rows
            )
            return
        if not len(self) or not len(other):
            yield trials.empty_pairs()
            return
        chord = arcsec_to_chord(radius_arcsec)
        chunk_rows = chunk_rows or 25_000
        for lo in range(0, len(self), chunk_rows):
            if self.config["kind"] == "ball":
                neighbors = other.index.query_radius(
                    self.latlon[lo : lo + chunk_rows],
                    np.deg2rad(radius_arcsec / 3600) + 1e-12,
                )
                i = np.repeat(np.arange(len(neighbors)), [len(x) for x in neighbors])
                j = np.concatenate(neighbors)
            else:
                args = [
                    self.xyz[lo : lo + chunk_rows],
                    chord,
                    self.config["query_threads"],
                ]
                if self.config["kind"] == "hp":
                    args.append(self.config.get("grouped", False))
                    args.append(self.config.get("fact", 4))
                i, j = other.index.radius(*args)
            i += lo
            d = np.linalg.norm(self.xyz[i] - other.xyz[j], axis=1)
            keep = d <= chord
            i, j, d = i[keep], j[keep], d[keep]
            order = np.lexsort((j, i))
            yield i[order], j[order], chord_to_arcsec(d[order])


def register():
    trials.PrototypeKernel = SphereKernel
    trials.BACKENDS["ball-haversine"] = dict(kind="ball", query_threads=1, leafsize=40)
    for threads in (1, 4):
        trials.BACKENDS[f"s2-q{threads}"] = dict(kind="s2", query_threads=threads)
        for nside in (1024, 4096, 16384, 65536):
            for grouped in (False, True):
                name = f"hp{nside}-" + ("cell-" if grouped else "") + f"q{threads}"
                trials.BACKENDS[name] = dict(
                    kind="hp", query_threads=threads, nside=nside, grouped=grouped
                )
                trials.BACKENDS[name.replace("hp", "hp-ring")] = dict(
                    kind="hp",
                    query_threads=threads,
                    nside=nside,
                    grouped=grouped,
                    nest=False,
                )
                trials.BACKENDS[name.replace("hp", "hp-ring-f1")] = dict(
                    kind="hp",
                    query_threads=threads,
                    nside=nside,
                    grouped=grouped,
                    nest=False,
                    fact=1,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument(
        "--shapes", nargs="+", default=["full_sky", "patch", "clusters"]
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["scipy", "s2-q1", "s2-q4", "hp4096-q1", "hp4096-q4", "hp4096-cell-q4"],
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--real", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    register()
    correctness = trials.correctness(args.backends)
    print(json.dumps(correctness, indent=2), flush=True)
    if any(c["failures"] for c in correctness.values()):
        raise RuntimeError("Correctness checks failed; refusing to benchmark")
    report = {
        "status": "running",
        "date": "2026-12-07",
        "platform": platform.platform(),
        "versions": {
            "s2": "0.14.0",
            "abseil": "20250814.1",
            "hpgeom": "1.7.1",
            **{
                name: version(name)
                for name in (
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "pynanoflann",
                    "pybind11",
                )
            },
            "python": platform.python_version(),
        },
        "configs": {n: trials.BACKENDS[n] for n in args.backends},
        "correctness": correctness,
        "results": [],
        "radius_arcsec": 1.0,
        "dedupe_radius_arcsec": 0.2,
        "repeats": args.repeats,
    }
    if not args.check_only:
        datasets = {}
        if args.real:
            f = np.load(args.real)
            datasets["desi_dr1_legacy_dr9"] = dict(
                a=(f["a_ra"], f["a_dec"]), b=(f["b_ra"], f["b_dec"])
            )
        else:
            datasets = {
                s: dict(
                    zip(("a", "b"), catalogues(s, args.rows, 20261129), strict=True)
                )
                for s in args.shapes
            }
        rng = np.random.default_rng(794)
        for shape, data in datasets.items():
            oracle, _ = trials.run_trial("scipy", data, 0.2)
            for name in args.backends:
                warm, _ = trials.run_trial(name, data, 0.2)
                trials.compare_edges(warm, oracle)
            for repeat in range(args.repeats):
                for name in rng.permutation(args.backends):
                    actual, result = trials.run_trial(str(name), data, 0.2)
                    trials.compare_edges(actual, oracle)
                    result.update(
                        backend=str(name),
                        shape=shape,
                        repeat=repeat,
                        rows_a=len(data["a"][0]),
                        rows_b=len(data["b"][0]),
                    )
                    report["results"].append(result)
                    print(
                        shape,
                        name,
                        round(result["total_s"], 4),
                        result["pairs"],
                        flush=True,
                    )
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
