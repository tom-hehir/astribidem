# Spatial-search measurements and experiment archive

**Decision: retain SciPy and its defaults.** Read the
[concise conclusions](../spatial-search-summary.md) first. Main retains raw
JSON/CSV measurements, source/data manifests and charts as evidence for the
research notes. Executable experiments and native code are kept off main.

The frozen archive is commit
[`52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5`](https://github.com/tom-hehir/astribidem/tree/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5)
on branch `research/spatial-search-experiments`:

- [Code and reproduction guide](https://github.com/tom-hehir/astribidem/tree/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments).
- [SciPy configuration prerequisite](https://github.com/tom-hehir/astribidem/commit/6c0aaa9),
  a separate commit in the archive, plus the benchmark adapters, patches and tests.
- Original repository base: `e4e24d2`. The archive's production prerequisite
  passed all 469 tests at close-out; the isolated prototypes also had the
  separately recorded geometry and patch checks.

## Reproduction is tied to the archived revision

The archived experiments use **Python 3.12** and the old **CatalogKernel**
interface. Current main renamed that interface to **SkyPositionTree**,
changed tree preparation and serialization, and requires Python 3.13.
Consequently the old measurements are not benchmarks of the latest release.
Do not run those scripts against current main without porting and revalidation.
Historical class names and paths in the detailed reports refer to the archive.

Use a separate checkout of the archived commit, then follow the report's
isolated-environment instructions. For example:

```sh
git clone --branch research/spatial-search-experiments --single-branch \
  https://github.com/tom-hehir/astribidem.git astribidem-spatial-experiments
cd astribidem-spatial-experiments
git checkout 52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5
```

The archive includes all reproduction scripts, the pinned nanoflann patch,
S2/Abseil/HPGeom source manifests and CMake configuration. The shared sphere
runner requires the earlier patched nanoflann environment as well as its own
dependencies. No third-party source trees, native binaries, environments or
catalogue coordinates are committed.

Reuse the small local coordinate cache when available. The explicit fetch
script otherwise queries counts first, downloads only RA/Dec, caps responses
at 25 MB, and validates row counts and checksums. The recorded field downloaded
12.1 MB and occupies 4.35 MB compressed.

The JSON marked `interrupted` records the stopped HEALPix `fact=4` full-sky
run; it is not a completed three-repeat comparison. Retained raw evidence
also records the exact-cutoff floating-point ambiguity and all trial settings.
