# Local spatial-backend trials

Date: 2026-12-07. This is a first local evaluation, not a production backend
integration. The [decision summary](spatial-search-summary.md) gives the
short version; the [alternatives survey](spatial-search-alternatives.md)
retains the wider bibliography and mathematical comparison.

## Scope and unchanged production behaviour

The archived SciPy configuration prerequisite exposes leaf size, compaction
and balancing, with defaults `16, True, True`. It is not part of this
documentation-only main-branch change. The original experiment verified 88
relevant tests; all 469 tests passed when freezing the archive. See the
[artifact guide](experiments/README.md) for the old API/version context.

The first external candidates were pynanoflann (a direct CPU KD-tree with
parallel construction available underneath its wrapper) and `esutil.htm`
(an existing complete spherical matcher). Cosmokdtree was already excluded;
pykdtree's k-NN-only interface was less directly useful. S2 needs more wrapper
work and remains a subsequent experiment.

All extra dependencies and modified third-party sources live in an isolated
environment under `/private/tmp/astribidem-spatial-experiments`. Nothing was
sent upstream. Reproducible patches, runners and results are retained in this
[research archive](experiments/README.md). Main retains the reports, charts
and raw results. No upstream fork or backend integration is being pursued.

## Released-wrapper correctness findings

The [stock probe](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/stock_backend_probes.py) and its
[recorded output](experiments/spatial-backends-stock-correctness.json) establish:

- **Pynanoflann 0.10.0:** the C++ radius argument is `float`, including in
  the double-precision specialization. A point just inside the cutoff was
  missed at five of seven tested chord-radius scales corresponding to
  0.001–10 arcsec. Float64 input alone does not fix this narrowing.
- **Esutil 0.6.17:** the matching engine computes angular separation using
  `acos` of a trigonometric dot product. The probe returned zero for nonzero
  0.001-arcsec-scale separations and missed a point at 0.00999999 arcsec
  inside a 0.01-arcsec radius. Correcting returned distances alone cannot
  recover candidates discarded inside the native matcher.

These are specific wrapper/implementation findings. They do not show that
nanoflann's core metric or HTM's spherical partition is intrinsically wrong.

## The local pynanoflann patch

The [patch against the 0.10.0 sdist](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/pynanoflann-0.10.0-local.patch)
does the following:

1. Exposes `fit(..., n_thread_build=1)` and forwards the count to nanoflann.
   The existing core uses native C++ threads; no OpenMP dependency was needed.
2. Sets `SkipInitialBuildIndex`, so the existing explicit `buildIndex()`
   performs one construction. The released source constructs with the
   default automatic build and then calls `buildIndex()` again.
3. Uses `num_t` for radius arguments, retaining double precision in `KDTree64`.
4. Initializes the native index pointer, releases it before native refit,
   and retains a contiguous Python input buffer to avoid a temporary cast's
   lifetime problem.
5. Adds `radius_neighbors_flat`, returning flat int64 query/target indices
   directly from C++. Query batches release the GIL and can use native
   threads. Native distance sorting is disabled because the adapter sorts
   final row pairs anyway.

The first pilot used the existing Python ragged-result interface after
items 1–4. Its per-query result objects and conversion costs overwhelmed the
faster construction. Item 5 was added in response to that measurement. This
is therefore more work than simply exposing a build-thread option.

The adapter searches with a slightly enlarged candidate radius, computes
stable distances from original float64 XYZ, applies an inclusive final
cutoff and sorts pairs. Radius output is batched in groups of 25,000 query
rows. Native memory is proportional to each batch's emitted pairs, avoiding
a rectangular allocation padded to its most crowded row. A very crowded
batch can still have a large output; query-row chunking is not a byte limit.

The [20 optional patch tests](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/test_spatial_backend_patch.py)
passed. They cover build-thread validation, serial/parallel nearest-neighbour
agreement, radius precision and flat indices, contiguous input ownership,
refitting, saved-index restoration and destruction of an unfitted native
object. This is a local prototype, not a comprehensive audit of the wrapper's
other functions, concurrent mutation, allocation failures or all platforms.

## The HTM prototype

The experiment uses `esutil.htm.Matcher` with `maxmatch=0`, at depths 10
and 14. To avoid discarding tiny-separation candidates inside the native
matcher, it searches with an additional **0.05 arcsec** and then computes
and filters exact chord distances from the original coordinates.

The margin passed the local probes, but is an empirical guard, not a proven
global error bound for the HTM coverage and distance code. More rigorous
coverage validation or native numerical changes would be needed before
production adoption. Higher depth helped the crowded case, but did not
make this implementation competitive with the tested KD-tree paths.

## Correctness harness and a cutoff subtlety

The [runner](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/spatial_backend_trials.py) replaces only the kernel
factory inside the experiment process. It uses astribidem's existing
preparation, complete edge build, deduplication and filtering code. It also
checks a small resolved entity table. The override is restored after each
trial; no runtime backend-selection API was introduced.

Each backend has 21 correctness cases covering radii from 0.001 to 10 arcsec,
inside/outside cutoffs, coincident rows, empty inputs, RA wrap-around, both
poles, unique self-pairs, chunked output, dedupe outcomes and resolution.
The independent small-case oracle compares every XYZ pair by direct norm.
See [the final correctness report](experiments/spatial-backends-correctness.json).

There is one explicitly recorded near-boundary difference: SciPy includes
a constructed pair at radius 0.01 arcsec that the NumPy norm places one ulp
outside. The harness separately reports mismatches within eight ulps of the
chord cutoff and requires identical membership elsewhere. It does not claim
bit-for-bit cross-backend equivalence at that numerical boundary. The
prototype postfilter follows the direct-norm predicate; a production backend
must settle that convention explicitly. This issue was not changed in the
production SciPy kernel.

For the timing datasets, every result was checked against SciPy for **exact
ordered pair indices and dedupe outcome arrays**, with separations agreeing
to `rtol=1e-13, atol=1e-10 arcsec`. The small resolved entity tables matched
exactly, including metadata. Prototype nearest-k support was checked at the
native nanoflann level; the prototype adapter is not a complete replacement
for every `CatalogKernel` method or all streamed/banded interfaces.

## Timing method

Environment: ARM64 macOS, Python 3.12.12, NumPy 2.5.3, SciPy 1.18.1,
pynanoflann 0.10.0 plus the local patch, esutil 0.6.17. Exact platform strings
are saved with each result. The CPU model was unavailable in the sandbox.

Inputs use the same reproducible full-sky, ten-degree patch, thin equatorial
strip and clustered-field generator as the [SciPy tuning study](scipy-tree-tuning.md).
Catalogues share about 80% counterpart positions with small offsets and
contain 1% coincident rows. The match radius is 1 arcsec and dedupe radius
0.2 arcsec. Output counts are stored in the raw trials.

Each timing includes preparation of **both** catalogue indexes, coordinate
conversion, two self-searches, dedupe decisions, complete cross-pair search,
active-row filtering, output conversion and sorting. It excludes input
generation, hashing, comparisons, final association-policy resolution and
disk I/O. Three randomized-order repeats follow a warm-up. Reported totals
are medians; preparation and search medians need not sum to the median total.
Only one timing process ran at a time, on a non-isolated host.

SciPy uses leaf size 16 and both switches enabled unless named otherwise.
`scipy-loose` disables both switches for all trees. Nanoflann uses leaf size
16; `b4-q4` means four build threads and four query threads. `scipy-w4`
requests four workers, but at 500k rows its default minimum-chunk heuristic
produces **two 250k-row chunks**. Its self-searches and initial tree builds
remain serial. This measures the current workflows, not equal-thread scaling
of the underlying traversal algorithms.

## Results

At 100k rows per catalogue, median seconds for complete edge builds were:

| Backend | Full sky | Patch | Clusters |
| --- | ---: | ---: | ---: |
| SciPy, one worker | 0.189 | 0.140 | 0.141 |
| Patched nanoflann, ragged Python output, b4-q4 | 0.543 | 0.535 | 0.559 |
| Patched nanoflann, flat output, b1-q1 | 0.204 | 0.186 | 0.221 |
| Patched nanoflann, flat output, b4-q4 | 0.108 | 0.100 | 0.113 |
| HTM depth 10, padded candidates | 1.637 | 1.538 | 5.760 |
| HTM depth 14, padded candidates | 2.133 | 2.057 | 2.046 |

The flat-output change matters more to total time than exposing build
threads alone. Serial nanoflann still lost to SciPy in these cases.

The 500k-row follow-up included more competitive SciPy configurations:

| Backend | Full sky | Patch | Thin strip | Clusters |
| --- | ---: | ---: | ---: | ---: |
| SciPy, one worker | 1.196 | 0.848 | 1.011 | 0.955 |
| SciPy, four requested workers | 1.092 | 0.803 | 13.147 | 0.861 |
| SciPy, both switches off, one worker | 0.960 | 0.886 | 0.865 | 0.965 |
| Patched nanoflann, flat output, b1-q1 | 1.705 | 1.548 | 1.977 | 1.958 |
| Patched nanoflann, flat output, b4-q4 | 0.702 | 0.639 | 0.746 | 0.768 |

The unexpectedly slow threaded thin-strip case motivated an additional
experiment: keep main SciPy trees at the defaults, but construct temporary
chunk trees with compaction and balancing disabled. The change is isolated
to an experimental subclass, not the public configuration API.

| Paired follow-up, 500k rows | Full sky | Patch | Thin strip | Clusters |
| --- | ---: | ---: | ---: | ---: |
| SciPy, four requested workers, cheaper chunk trees | 0.900 | 0.744 | 0.700 | 0.784 |
| Patched nanoflann, flat output, b4-q4 | 0.664 | 0.603 | 0.733 | 0.730 |

![Paired prototype comparison](experiments/spatial-backends-comparison.png)

The SciPy chunk-only change repaired the regression and narrowed the gap.
Nanoflann was about 26% and 19% faster on full sky and patch in the paired
run; clustered results were closer, and SciPy was slightly faster on the
thin strip. Small differences should not be overinterpreted on this host.
The [separate chunk-configuration design](design/chunk-tree-configuration.md)
now has motivating evidence, while still needing real-catalogue evaluation.

## Reproduction and retained evidence

A [fresh-process memory probe](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/spatial_backend_memory.py) measured
the clustered 500k-row workload once per backend. Peak process RSS, including
imports, input generation and results, was approximately 257 MiB for serial
SciPy, 251 MiB for SciPy with cheaper chunk trees, 229 MiB for flat-output
nanoflann b4-q4, and 254 MiB for HTM depth 14. The input-generation/import peak
was already about 175 MiB. These are whole-process peaks, not standalone
tree-size measurements or guarantees for denser outputs. See
[raw memory results](experiments/spatial-backends-memory.json).

Use a separate Python 3.12 environment; do not add these packages to
astribidem's runtime dependencies. The exact source URLs and patch hash are
in [the source manifest](experiments/spatial-backends-sources.json).

These commands require the [frozen archive checkout](experiments/README.md).
They intentionally use Python 3.12 and the historical API.

```sh
uv venv /tmp/astribidem-spatial-experiments/venv --python 3.12
uv pip install --python /tmp/astribidem-spatial-experiments/venv/bin/python numpy==2.5.3 scipy==1.18.1 pyarrow==26.0.1 esutil==0.6.17 pynanoflann==0.10.0 pytest scikit-build-core pybind11 wheel cmake
uv pip install --python /tmp/astribidem-spatial-experiments/venv/bin/python --no-deps -e .
/tmp/astribidem-spatial-experiments/venv/bin/python notes/experiments/stock_backend_probes.py --output /tmp/stock-probes.json
```

Download and unpack the pynanoflann 0.10.0 sdist from the manifest into
`/tmp/astribidem-spatial-experiments/pynanoflann-0.10.0`. Verify its SHA-256,
then apply and install the patch:

```sh
patch -d /tmp/astribidem-spatial-experiments/pynanoflann-0.10.0 -p1 < notes/experiments/pynanoflann-0.10.0-local.patch
uv pip install --python /tmp/astribidem-spatial-experiments/venv/bin/python --reinstall-package pynanoflann --no-build-isolation /tmp/astribidem-spatial-experiments/pynanoflann-0.10.0
/tmp/astribidem-spatial-experiments/venv/bin/python -m pytest -q notes/experiments/test_spatial_backend_patch.py
/tmp/astribidem-spatial-experiments/venv/bin/python notes/experiments/spatial_backend_trials.py --check-only --output /tmp/correctness.json
/tmp/astribidem-spatial-experiments/venv/bin/python notes/experiments/spatial_backend_trials.py --rows 100000 --backends scipy nano-b1-q1 nano-b4-q1 nano-b4-q4 nano-flat-b1-q1 nano-flat-b4-q1 nano-flat-b4-q4 htm10 htm14 --output /tmp/backend-100k.json
/tmp/astribidem-spatial-experiments/venv/bin/python notes/experiments/spatial_backend_trials.py --rows 500000 --shapes full_sky patch thin_band clusters --backends scipy scipy-w4 scipy-loose nano-flat-b1-q1 nano-flat-b4-q4 --output /tmp/backend-500k.json
/tmp/astribidem-spatial-experiments/venv/bin/python notes/experiments/spatial_backend_trials.py --rows 500000 --shapes full_sky patch thin_band clusters --backends scipy-w4-loose-chunks nano-flat-b4-q4 --output /tmp/chunk-followup.json
```

Raw reports retain each trial, settings, versions, counts and index hashes:
[20k pilot](experiments/spatial-backends-pilot.json),
[100k comparison](experiments/spatial-backends-100k.json),
[500k comparison](experiments/spatial-backends-500k.json),
[chunk-only follow-up](experiments/spatial-backends-chunk-followup.json).
The optional [chart renderer](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/plot_spatial_backends.py) additionally
uses matplotlib; it is not required to run the experiments.

The memory probe can be reproduced with:

```sh
/tmp/astribidem-spatial-experiments/venv/bin/python notes/experiments/spatial_backend_memory.py --output /tmp/backend-memory.json
```

## Historical follow-ups if this research is reopened

**Close-out decision: do not adopt an alternative backend.** The prototypes
demonstrate plausible performance, not sufficient justification to switch.
The following are conditional research gaps, not an active work plan. If the
research is reopened, test real catalogue footprints and ordering, unequal sizes, larger
crowded outputs, radius overrides, nearest-k semantics, other CPUs and SciPy
versions, and actual worker utilisation. Resolve inclusive cutoff conventions
and prove or replace HTM's empirical padding if pursuing that implementation.
Any nanoflann fork also needs portable builds, ownership/concurrency review,
and adaptation to every public streamed/banded route. S2 and new HEALPix
joins were not benchmarked in this phase.

The subsequent [sphere-specific trials](sphere-backend-trials.md) now cover
S2, HEALPix, haversine BallTree and a bounded DESI DR1/Legacy DR9 sample,
including the SciPy and nanoflann controls. This report retains the earlier
phase's measurements and outstanding production requirements.
