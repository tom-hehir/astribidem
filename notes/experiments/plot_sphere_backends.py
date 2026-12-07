"""Plot medians from the retained sphere timing experiments."""

import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
BACKENDS = {
    "scipy": ("SciPy defaults", "#5c677d"),
    "nano-flat-b4-q4": ("nanoflann, 4 threads", "#c67c26"),
    "s2-q4": ("S2, 4 query threads", "#3275b2"),
    "hp-ring-f116384-q4": ("HEALPix RING, nside 16384, 4 query threads", "#25846b"),
    "ball-haversine": ("BallTree haversine, serial", "#9a669e"),
}


def main():
    real = json.loads((ROOT / "sphere-backends-real-final.json").read_text())
    synthetic = json.loads((ROOT / "sphere-backends-100k.json").read_text())
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.55]}
    )
    names = list(BACKENDS)
    values = [
        median(r["total_s"] for r in real["results"] if r["backend"] == n)
        for n in names
    ]
    axes[0].barh(np.arange(len(names)), values, color=[BACKENDS[n][1] for n in names])
    axes[0].set_yticks(
        np.arange(len(names)), [BACKENDS[n][0].replace(", ", "\n", 1) for n in names]
    )
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Complete edge-build time (seconds; lower is better)")
    axes[0].set_title("DESI DR1 × Legacy DR9\n41,186 × 276,223 rows; median of 5")
    for i, value in enumerate(values):
        axes[0].text(
            value + max(values) * 0.015, i, f"{value:.3f}", va="center", fontsize=9
        )
    axes[0].set_xlim(0, max(values) * 1.19)
    shapes = ["full_sky", "patch", "thin_band", "clusters"]
    width = 0.15
    for index, name in enumerate(names):
        vals = [
            median(
                r["total_s"]
                for r in synthetic["results"]
                if r["backend"] == name and r["shape"] == shape
            )
            for shape in shapes
        ]
        axes[1].bar(
            np.arange(4) + (index - 2) * width,
            vals,
            width,
            color=BACKENDS[name][1],
            label=BACKENDS[name][0],
        )
    axes[1].set_xticks(
        np.arange(4), ["Full sky", "10° patch", "Thin strip", "Clusters"]
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Complete edge-build time (seconds; log scale)")
    axes[1].set_title(
        "Synthetic catalogues, 100k rows each\nMedian of 3; log scale includes slower BallTree"
    )
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.6, 0.93),
        ncol=2,
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Construction + self-matching/deduplication + complete radius join", fontsize=13
    )
    fig.text(
        0.5,
        0.015,
        "1 arcsec matching; 0.2 arcsec deduplication. HEALPix uses conservative fact=1 coverage. Local CPU prototypes.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.80))
    for suffix in ("png", "svg"):
        fig.savefig(ROOT / ("sphere-backends-comparison." + suffix), dpi=170)


if __name__ == "__main__":
    main()
