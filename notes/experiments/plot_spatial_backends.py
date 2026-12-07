"""Render the paired 500k-row follow-up; matplotlib is optional tooling only."""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
data = json.loads((root / "spatial-backends-chunk-followup.json").read_text())
shapes = ["full_sky", "patch", "thin_band", "clusters"]
fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
for offset, backend, label, color in [
    (-0.17, "scipy-w4-loose-chunks", "SciPy with cheaper temporary trees", "#296f83"),
    (0.17, "nano-flat-b4-q4", "Patched nanoflann with flat output", "#c16b26"),
]:
    values = [
        statistics.median(
            t["total_s"]
            for t in data["trials"]
            if t["shape"] == s and t["backend"] == backend
        )
        for s in shapes
    ]
    bars = ax.barh(np.arange(4) + offset, values, height=0.3, label=label, color=color)
    ax.bar_label(bars, fmt="%.3f s", padding=4, fontsize=10)
ax.set_yticks(np.arange(4), ["Full sky", "Sky patch", "Thin strip", "Clustered field"])
ax.invert_yaxis()
ax.set_xlim(0, 1.1)
ax.set_xlabel("Complete edge build, median seconds (lower is better)")
ax.set_title(
    "Local prototypes: 500,000 rows per catalogue", loc="left", weight="bold", pad=60
)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    "1 arcsec match radius · 0.2 arcsec dedupe · 3 trials · ARM64 Mac\nSciPy requests 4 workers (2 chunks here); nanoflann uses 4 build/query threads",
    fontsize=9,
    y=-0.01,
)
fig.savefig(root / "spatial-backends-comparison.png", dpi=160, bbox_inches="tight")
fig.savefig(root / "spatial-backends-comparison.svg", bbox_inches="tight")
