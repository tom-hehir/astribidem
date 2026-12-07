"""Fetch a bounded coordinate-only DESI DR1 / Legacy DR9 sky cutout.

Writes only to the explicitly supplied cache directory. Queries counts first;
refuses row overflow, downloads at most 25 MB total, validates the complete
response, and saves SQL, byte counts, hashes and row counts for reproduction.
"""

import argparse
import hashlib
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ENDPOINT = "https://datalab.noirlab.edu/tap/sync"
CAP = 25_000_000
TABLES = [
    ("a", "desi_dr1.zpix", "mean_fiber_ra", "mean_fiber_dec", 1.0),
    ("b", "ls_dr9.tractor", "ra", "dec", 1.001),
]


def request(sql, maxrec, cap):
    params = dict(
        REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=sql, MAXREC=maxrec
    )
    url = ENDPOINT + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=180) as response:
        data = response.read(cap + 1)
    if len(data) > cap:
        raise RuntimeError("Download byte limit exceeded; response not saved")
    if data.lstrip().startswith(b"<"):
        raise RuntimeError(data.decode()[:800])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if (args.cache / "coordinates.npz").exists():
        raise RuntimeError(
            "Cache already exists; reuse it rather than downloading again"
        )
    metadata = dict(
        date="2026-12-07",
        endpoint=ENDPOINT,
        center_deg=[180, 0],
        cap_bytes=CAP,
        tables=[],
    )
    counts = []
    for key, table, ra, dec, radius in TABLES:
        where = f"'t'=q3c_radial_query({ra},{dec},180.0,0.0,{radius:.3f})"
        sql = f"SELECT count(*) AS n FROM {table} WHERE {where}"
        count = int(request(sql, 2, 16000).decode().splitlines()[1])
        print(table, count, "rows", flush=True)
        counts.append((key, table, ra, dec, radius, where, count, sql))
    # Conservative planning estimate; actual streamed byte cap remains binding.
    if sum(x[6] for x in counts) * 64 > CAP:
        raise RuntimeError(
            "Coordinate text estimate exceeds cap; select a smaller field"
        )
    arrays = {}
    total = 0
    for key, table, ra, dec, radius, where, count, count_sql in counts:
        sql = f"SELECT {ra} AS ra,{dec} AS dec FROM {table} WHERE {where}"
        data = request(sql, count + 1, CAP - total)
        total += len(data)
        coords = np.loadtxt(io.BytesIO(data), delimiter=",", skiprows=1, ndmin=2)
        if coords.shape != (count, 2) or not np.isfinite(coords).all():
            raise RuntimeError("Unexpected rows, schema or nonfinite coordinates")
        arrays[key + "_ra"], arrays[key + "_dec"] = coords.T
        metadata["tables"].append(
            dict(
                key=key,
                table=table,
                columns=[ra, dec],
                cone_radius_deg=radius,
                count_sql=count_sql,
                sql=sql,
                rows=count,
                downloaded_bytes=len(data),
                csv_sha256=hashlib.sha256(data).hexdigest(),
            )
        )
        print(table, len(data), "downloaded bytes", flush=True)
    target = args.cache / "coordinates.npz"
    np.savez_compressed(target, **arrays)
    metadata.update(
        total_downloaded_bytes=total,
        stored_bytes=target.stat().st_size,
        coordinates_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    )
    (args.cache / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
