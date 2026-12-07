"""Exact spatial pair search over sky positions: ``SkyPositionTree``.

A ``SkyPositionTree`` holds one survey's positions as float64 Cartesian unit
vectors and a scipy cKDTree over them. Angular radii become chord lengths.
Every query is exact, because a missed pair would silently become a duplicate
entity. The trees guarantee:

- one ``SkyPositionTree`` per survey serves its dedupe self-match and every pair
  it takes part in; ``KDTreeConfig`` controls construction with unchanged
  defaults. Trees reference the coordinates rather than copy them;
- the boundary is inclusive: pairs at exactly the radius are emitted
  (separation <= r). scipy's ``query(distance_upper_bound=...)`` is exclusive
  at the bound, so the k-truncated path raises the bound by one ulp;
- output is deterministic: every emitting method sorts pairs by ``(i, j)``;
- separations are exact: float64 chord lengths converted by ``2 asin(d / 2)``.

``workers`` on ``all_pairs`` splits the query rows into chunks, each with its
own tree joined against the other survey's tree in a thread: the C join
releases the GIL but has no workers option. A minimum chunk size keeps small
inputs in one call. Chunks partition the rows in order and each is sorted, so
the result equals the one-call join bit for bit. ``all_pairs_chunks`` yields
the chunks in order with at most ``workers`` in flight.

There is no minimum-separation veto: the pair set must stay complete, because
removing a pair can turn a disputed component into a false clean one.
"""

from __future__ import annotations

import math
import os
import pickle
import warnings
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DEG_TO_RAD = math.pi / 180.0
_ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)


@dataclass(frozen=True)
class KDTreeConfig:
    """SciPy tree construction settings, shared by survey and chunk trees.

    ``leafsize`` sets the brute-force leaf threshold. ``compact_nodes``
    tightens node bounds to the data; ``balanced_tree`` uses median rather
    than midpoint splits. Disabling either may shorten construction at the
    cost of query speed. These settings tune performance, not the matching
    radius or association policy. Defaults preserve existing behaviour.
    """

    leafsize: int = 16
    compact_nodes: bool = True
    balanced_tree: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.leafsize, bool) or not isinstance(self.leafsize, Integral):
            raise TypeError("leafsize must be a positive integer")
        if self.leafsize < 1:
            raise ValueError("leafsize must be a positive integer")
        object.__setattr__(self, "leafsize", int(self.leafsize))
        for name in ("compact_nodes", "balanced_tree"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")


def resolve_tree_config(tree_config: KDTreeConfig | None) -> KDTreeConfig:
    """Validate the construction configuration, supplying the default."""
    if tree_config is None:
        return KDTreeConfig()
    if not isinstance(tree_config, KDTreeConfig):
        raise TypeError("tree_config must be a KDTreeConfig or None")
    return tree_config


def float64_coordinates(
    ra, dec, *, name: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """RA/Dec as float64 arrays: the first step for any received coordinates.

    Floating-point inputs less precise than float64 trigger a ``UserWarning``
    (naming the survey when ``name`` is given), because their rounding already
    limits positional accuracy and casting cannot restore it. Values that are
    already float64 pass through unchanged and without a warning.
    """
    converted = []
    for column, values in (("ra", ra), ("dec", dec)):
        values = np.asarray(values)
        if values.dtype.kind == "f" and values.dtype.itemsize < 8:
            where = f"survey {name!r}: " if name is not None else ""
            warnings.warn(
                f"{where}{column} is {8 * values.dtype.itemsize}-bit floating "
                "point, less precise than float64 (float32 RA is spaced up to "
                "0.11 arcsec apart near 360 deg). Matching computes in float64 "
                "but cannot restore the lost precision; pass float64 "
                "coordinates to avoid this.",
                UserWarning,
                stacklevel=3,
            )
        converted.append(values.astype(np.float64, copy=False))
    ra, dec = converted
    where = f"survey {name!r}: " if name is not None else ""
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise ValueError(f"{where}coordinates must be finite")
    if np.any((dec < -90.0) | (dec > 90.0)):
        raise ValueError(f"{where}declination must be between -90 and 90 degrees")
    return ra, dec


def radec_to_xyz(
    ra: np.ndarray, dec: np.ndarray, *, name: str | None = None
) -> np.ndarray:
    """Unit vectors on the sphere for degree-valued ``ra`` / ``dec``."""
    ra, dec = float64_coordinates(ra, dec, name=name)
    ra_rad = ra * DEG_TO_RAD
    dec_rad = dec * DEG_TO_RAD
    r_xy = np.cos(dec_rad)
    return np.stack(
        [r_xy * np.cos(ra_rad), r_xy * np.sin(ra_rad), np.sin(dec_rad)],
        axis=-1,
    )


def xyz_to_radec(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Degree-valued ``(ra, dec)`` for ``(n, 3)`` unit vectors."""
    xyz = np.asarray(xyz, dtype=np.float64)
    ra = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(xyz[..., 2], -1.0, 1.0)))
    return ra, dec


def check_match_radius(radius_arcsec: float, what: str = "matching radius") -> None:
    """Refuse a matching radius that is not a positive, finite number.

    A non-positive radius does not fail on its own: zero matches nothing, and a
    negative one becomes a negative chord that the tree treats as positive, so
    either would silently give a wrong match.

    Raises:
        ValueError: ``radius_arcsec`` is not a positive finite number.
    """
    if not (math.isfinite(radius_arcsec) and radius_arcsec > 0):
        raise ValueError(
            f"{what} must be a positive number of arcseconds, got {radius_arcsec!r}"
        )


def arcsec_to_chord(radius_arcsec: float) -> float:
    """Great-circle arcseconds to the unit-sphere chord length."""
    return 2.0 * math.sin(radius_arcsec * _ARCSEC_TO_RAD / 2.0)


def chord_to_arcsec(chord: np.ndarray) -> np.ndarray:
    """Unit-sphere chord lengths to great-circle arcseconds, exact float64."""
    half = np.clip(np.asarray(chord, dtype=np.float64) / 2.0, 0.0, 1.0)
    return 2.0 * np.arcsin(half) / _ARCSEC_TO_RAD


#: Chunks smaller than this are not worth their per-chunk tree build; the
#: chunk count is capped so no chunk falls below it (oversplitting makes the
#: chunked join slower than one-shot even fully threaded).
MIN_CHUNK_ROWS = 250_000


def available_cpu_count() -> int:
    """The number of CPUs this process may run on, at least 1.

    Unlike ``os.cpu_count()``, this honours the CPU affinity mask where the OS
    has one (Linux), such as the mask Slurm, ``taskset`` or a container sets;
    elsewhere it counts every CPU of the machine.
    """
    return os.process_cpu_count() or 1


def resolve_workers(workers: int) -> int:
    """Normalize a worker count: ``-1`` means every CPU available to the process.

    Otherwise ``workers`` must be >= 1. See ``available_cpu_count``.
    """
    if workers == -1:
        return available_cpu_count()
    if workers < 1:
        raise ValueError(
            f"workers must be >= 1 or -1 (every available CPU), got {workers}"
        )
    return workers


def _chunk_bounds(n: int, workers: int, chunk_rows: int | None) -> np.ndarray:
    """Chunk boundaries for the query side: ~one chunk per worker, floored."""
    if chunk_rows is None:
        chunk_rows = max(MIN_CHUNK_ROWS, -(-n // max(workers, 1)))
    elif chunk_rows < 1:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
    n_chunks = max(1, -(-n // chunk_rows))
    return np.linspace(0, n, n_chunks + 1).astype(np.int64)


class SkyPositionTree:
    """One survey's sky positions: unit vectors plus their KD-tree.

    Build one from RA/Dec in degrees, or restore a saved one with ``load``,
    which is much faster than building it again. ``chunk_tree_config`` tunes
    temporary source trees only; ``None`` inherits ``tree_config``.
    """

    def __init__(
        self,
        ra: np.ndarray,
        dec: np.ndarray,
        *,
        name: str | None = None,
        tree_config: KDTreeConfig | None = None,
        chunk_tree_config: KDTreeConfig | None = None,
    ) -> None:
        self.tree_config = resolve_tree_config(tree_config)
        self.chunk_tree_config = (
            self.tree_config
            if chunk_tree_config is None
            else resolve_tree_config(chunk_tree_config)
        )
        ra_shape, dec_shape = np.shape(ra), np.shape(dec)
        if len(ra_shape) != 1 or len(dec_shape) != 1 or ra_shape != dec_shape:
            where = f"survey {name!r}: " if name is not None else ""
            raise ValueError(f"{where}ra/dec must be aligned 1-D arrays")
        self.xyz = radec_to_xyz(ra, dec, name=name)
        self.tree = self._make_tree(self.xyz)

    def _make_tree(
        self, xyz: np.ndarray, *, tree_config: KDTreeConfig | None = None
    ) -> cKDTree:
        config = self.tree_config if tree_config is None else tree_config
        return cKDTree(
            xyz,
            leafsize=config.leafsize,
            compact_nodes=config.compact_nodes,
            balanced_tree=config.balanced_tree,
        )

    def __len__(self) -> int:
        return len(self.xyz)

    # Pickle the cKDTree and construction settings. Restoring ``xyz`` from
    # the tree keeps one shared coordinate buffer, as after construction.
    def __getstate__(self) -> dict:
        return {
            "tree": self.tree,
            "tree_config": self.tree_config,
            "chunk_tree_config": self.chunk_tree_config,
        }

    def __setstate__(self, state: dict) -> None:
        self.tree = state["tree"]
        self.xyz = self.tree.data
        self.tree_config = resolve_tree_config(state.get("tree_config"))
        chunk_config = state.get("chunk_tree_config")
        self.chunk_tree_config = (
            self.tree_config
            if chunk_config is None
            else resolve_tree_config(chunk_config)
        )

    def save(self, path: str | Path) -> None:
        """Write the tree to ``path``, for ``load`` to restore without rebuilding.

        The file is a pickle of 40 to 50 bytes per row. Unpickling can run
        arbitrary code, so load only files you saved yourself.
        """
        with open(path, "wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> SkyPositionTree:
        """A tree written by ``save``; queries give the same results as before.

        Raises:
            TypeError: ``path`` holds a pickle of something else.
        """
        with open(path, "rb") as file:
            tree = pickle.load(file)
        if not isinstance(tree, cls):
            raise TypeError(
                f"{path} holds a {type(tree).__name__}, not a {cls.__name__}"
            )
        return tree

    def self_pairs(
        self, radius_arcsec: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unique in-radius pairs ``i < j`` with identity structurally excluded.

        The dedupe primitive. Exactly-coincident rows (separation 0) are
        included, as dedupe requires.
        """
        chord = arcsec_to_chord(radius_arcsec)
        pairs = self.tree.query_pairs(chord, output_type="ndarray")
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        i = pairs[:, 0].astype(np.int64)
        j = pairs[:, 1].astype(np.int64)
        sep = chord_to_arcsec(np.linalg.norm(self.xyz[i] - self.xyz[j], axis=1))
        return i, j, sep

    def all_pairs(
        self,
        other: SkyPositionTree,
        radius_arcsec: float,
        k: int | None = None,
        *,
        workers: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """In-radius cross pairs ``(i, j, sep_arcsec)``; ``i`` indexes ``self``.

        ``k=None`` (the default) emits the complete all-pairs set via the
        dual-tree join — the load-bearing edge substrate. An explicit ``k``
        truncates to each ``i``-row's k nearest in-radius neighbours (k=1 for
        nearest policies, k=2 for uniqueness tests); truncation is only sound
        when aligned to a single known degenerate policy within the same run,
        so any persisted or shared edge product must never be built from it.

        ``workers`` (``-1`` = every CPU available to the process, ``1`` =
        serial one-shot) parallelizes the ``k=None`` join by chunking this
        tree's rows; output is bit-identical to the serial call.

        Raises:
            ValueError: ``radius_arcsec`` is not a positive finite number.
        """
        check_match_radius(radius_arcsec)
        chord = arcsec_to_chord(radius_arcsec)
        if k is None:
            parts = list(self._all_pairs_chunk_arrays(other, chord, workers, None))
            if len(parts) == 1:
                return parts[0]
            return tuple(  # type: ignore[return-value]
                np.concatenate([part[axis] for part in parts]) for axis in range(3)
            )

        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        # query's distance_upper_bound is exclusive at the bound; one ulp up
        # makes the boundary inclusive (<= r) like the all-pairs path.
        dist, idx = other.tree.query(
            self.xyz,
            k=k,
            distance_upper_bound=np.nextafter(chord, np.inf),
            workers=resolve_workers(workers),
        )
        dist = dist.reshape(len(self.xyz), k)
        idx = idx.reshape(len(self.xyz), k)
        found = np.isfinite(dist)
        i = np.broadcast_to(
            np.arange(len(self.xyz), dtype=np.int64)[:, None], idx.shape
        )[found]
        j = idx[found].astype(np.int64)
        sep = chord_to_arcsec(dist[found])
        order = np.lexsort((j, i))
        return i[order], j[order], sep[order]

    def all_pairs_chunks(
        self,
        other: SkyPositionTree,
        radius_arcsec: float,
        *,
        workers: int = 1,
        chunk_rows: int | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The complete ``all_pairs`` join as an ordered stream of chunks.

        Each chunk covers a contiguous slice of this tree's rows, and the
        chunks concatenate to exactly ``all_pairs(other, radius_arcsec)``. At
        most ``workers`` chunks are computed or buffered at once.
        """
        chord = arcsec_to_chord(radius_arcsec)
        yield from self._all_pairs_chunk_arrays(other, chord, workers, chunk_rows)

    def _all_pairs_chunk_arrays(
        self,
        other: SkyPositionTree,
        chord: float,
        workers: int,
        chunk_rows: int | None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        workers = resolve_workers(workers)
        bounds = _chunk_bounds(len(self.xyz), workers, chunk_rows)

        def join(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if lo == 0 and hi == len(self.xyz):
                sub_tree = self.tree  # single chunk: reuse the built tree
            else:
                sub_tree = self._make_tree(
                    self.xyz[lo:hi], tree_config=self.chunk_tree_config
                )
            m = sub_tree.sparse_distance_matrix(
                other.tree, max_distance=chord, output_type="ndarray"
            )
            m = m[np.lexsort((m["j"], m["i"]))]
            return (
                m["i"].astype(np.int64) + lo,
                m["j"].astype(np.int64),
                chord_to_arcsec(m["v"]),
            )

        spans = list(pairwise(bounds))
        if workers == 1 or len(spans) == 1:
            for lo, hi in spans:
                yield join(lo, hi)
            return

        with ThreadPoolExecutor(workers) as pool:
            pending = deque(pool.submit(join, lo, hi) for lo, hi in spans[:workers])
            for lo, hi in spans[workers:]:
                result = pending.popleft().result()
                pending.append(pool.submit(join, lo, hi))
                yield result
            while pending:
                yield pending.popleft().result()
