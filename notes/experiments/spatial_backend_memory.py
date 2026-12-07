"""Fresh-process peak RSS probes; includes imports, data generation and edges."""

import argparse
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path

from spatial_backend_trials import catalogues, run_trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--child")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.child:
        data = dict(
            zip(("a", "b"), catalogues("clusters", args.rows, 721), strict=True)
        )
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        edges, timing = run_trial(args.child, data, 0.2)
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        factor = 1 if sys.platform == "darwin" else 1024
        print(
            json.dumps(
                {
                    "backend": args.child,
                    "rows": args.rows,
                    "peak_before_build_bytes": before * factor,
                    "peak_after_build_bytes": after * factor,
                    "pairs": len(edges.oriented_edges("a", "b")[0]),
                    **timing,
                }
            )
        )
        return
    results = []
    for name in ["scipy", "scipy-w4-loose-chunks", "nano-flat-b4-q4", "htm14"]:
        process = subprocess.run(
            [sys.executable, __file__, "--rows", str(args.rows), "--child", name],
            check=True,
            capture_output=True,
            text=True,
        )
        results.append(json.loads(process.stdout))
        print(name, "completed", flush=True)
    args.output.write_text(
        json.dumps(
            {
                "platform": platform.platform(),
                "shape": "clusters",
                "dedupe_arcsec": 0.2,
                "trials": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
