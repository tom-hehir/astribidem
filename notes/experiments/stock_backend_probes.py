"""Run in the experiment environment BEFORE applying the pynanoflann patch."""

import argparse
import json
from pathlib import Path

import esutil
import numpy as np
import pynanoflann

from astribidem.kernel import arcsec_to_chord


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if hasattr(pynanoflann.nanoflann_ext.KDTree64, "radius_neighbors_flat"):
        raise RuntimeError("Run this probe before installing the local patch")
    out = {"pynanoflann": [], "esutil_htm": []}
    for radius in [0.001, 0.01, 0.1, 1.0, 2.0, 3.0, 10.0]:
        chord = arcsec_to_chord(radius)
        tree = pynanoflann.KDTree(leaf_size=16)
        tree.fit(np.array([[chord * (1 - 1e-9), 0.0, 0.0]]))
        _, indices = tree.radius_neighbors(np.zeros((1, 3)), radius=chord)
        out["pynanoflann"].append(
            {
                "radius_arcsec": radius,
                "inside_found": bool(len(indices[0])),
                "squared_cutoff_relative_float32_error": float(
                    np.float64(np.float32(chord * chord)) / (chord * chord) - 1
                ),
            }
        )
        for scale in [0.5, 0.999999, 1.000001, 1.5]:
            matcher = esutil.htm.Matcher(
                10, np.array([radius * scale / 3600]), np.array([0.0])
            )
            i, _, distances = matcher.match(
                np.array([0.0]), np.array([0.0]), radius / 3600, maxmatch=0
            )
            out["esutil_htm"].append(
                {
                    "radius_arcsec": radius,
                    "actual_separation_arcsec": radius * scale,
                    "found": bool(len(i)),
                    "returned_arcsec": (distances * 3600).tolist(),
                }
            )
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
