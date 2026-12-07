# Sphere-specific backend trials

2026-12-07. Local CPU experiments, extending the [earlier KD-tree/HTM trials](spatial-backend-trials.md).
See the [decision summary](spatial-search-summary.md) for recommendations.
**Close-out decision: retain SciPy.** The measured gains do not justify a
backend switch, especially without evidence at the largest intended scales.
The adapters are archived; no new runtime dependency or backend selection is
introduced. See the [artifact guide](experiments/README.md) for the frozen
Python 3.12/CatalogKernel baseline, which predates current main.

## What was tested

| Implementation | Index and query | Scope of the local adapter |
| --- | --- | --- |
| S2 0.14.0 + Abseil 20250814.1 | `S2PointIndex<int64_t>` with `S2ClosestPointQuery` | Original float64 XYZ retained, complete radius candidates, native batches, flat NumPy row pairs, one or four query threads. Also exposes native nearest-k for separate correctness probes. |
| HPGeom 1.7.1 + custom C++ sparse index | HEALPix pixel → original row IDs, conservative cone coverage, exact chord filtering | RING and NESTED ordering, several `nside` values, one/four query threads; point queries and cached source-cell coverage. No nearest-k implementation. |
| scikit-learn 1.9.1 BallTree | Haversine metric on `(dec, ra)` radians; default leaf size 40 | Existing batched radius API, flattened result arrays, original-XYZ distance filtering. Serial. |
| SciPy | Existing default and earlier temporary-tree tuning prototype | Controls; default main trees stay leaf size 16, compact and balanced. |
| Patched pynanoflann 0.10.0 | Earlier flat-output prototype, four build/query threads | Existing local contender, not new production functionality. |

S2 uses hierarchical cube-face cells and a B-tree-backed point index. Unlike the
previous `pys2index` wrapper, this adapter does **not** replace positions with
cell centres. Construction is serial insertion into one index; query workers
share that immutable index and each own an independent query object. Its
[conservative distance option](https://github.com/google/s2geometry/blob/v0.14.0/src/s2/s2closest_point_query.h)
enlarges candidate bounds for floating-point error; final membership and
reported distances use astribidem's original XYZ/chord calculation.

HEALPix is not merely a map format: it can support a sparse exact spatial
matcher. This experiment stores **only occupied pixels**, with no dense
all-sky array. [HPGeom](https://hpgeom.readthedocs.io/en/latest/basic_interface.html)
supplies native pixel geometry and overlap coverage, while our C++ code supplies
row indexing, batching, exact filtering and threading. It calls `query_disc`
with overlap coverage (`fact=1` or `fact=4`), not just pixel-centre inclusion or an assumed
fixed eight-neighbour stencil. A candidate-only `1e-12` radian padding protects
coordinate conversion; this is an empirically tested margin, not a proof for
all possible floating-point inputs. The original chord predicate decides output.

The cached-cell variant queries around a source pixel's centre with radius
`search radius + max_pixrad`, conservatively covering all source positions in
that pixel, then filters individual point pairs. It caches candidate row lists
within each worker/batch. This reduces repeated coverage work in dense cells,
but increases false candidates and can use substantial memory in crowded cells.
The point variant covers each source position separately. RING geometry's cone
query path is substantially faster in these trials than NESTED's recursive
coverage; a hierarchical numbering is not automatically the fastest choice
for a small fixed-radius join.

The [BallTree API](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.BallTree.html)
already supplies radius and nearest-k searches. Its spherical metric is useful
for API fit, but trigonometric distance evaluation and this wrapper's ragged
radius output incur costs. The present adapter enlarges candidate angles by
`1e-12` radians and then filters by the same chord predicate as other adapters.
No claim is made that leaf size 40 is optimal for these workloads.

## Real catalogue sample and download budget

A local search covered project repositories, `/private/tmp`, project datasets,
Hugging Face caches and common download/document locations. It found tiny
regression fixtures and cached `EiffL/desi_legacysurvey_xmatch` Arrow files, but
not a suitable independent DESI DR1/Legacy coordinate sample. The latter are
already selected matched objects, unsuitable for measuring a fresh complete
join at the original source density. This was a targeted search, not proof that
no suitable cache exists anywhere on the laptop.

The new sample uses the public [NOIRLab Astro Data Lab DESI service](https://datalab.noirlab.edu/data/desi):

| Input | Field | Rows | Coordinate text transferred |
| --- | --- | ---: | ---: |
| `desi_dr1.zpix` | Mean fibre RA/Dec, cone radius 1° at (180°, 0°) | 41,186 | 1,541,487 bytes |
| `ls_dr9.tractor` | RA/Dec, same centre, radius 1.001° | 276,223 | 10,519,255 bytes |
| Total | Two float64 columns per catalogue | 317,409 | 12,060,742 bytes |

The compressed cache occupies **4,351,988 bytes** at
`.cache/spatial-search/desi-dr1-legacy-dr9/coordinates.npz` in this checkout.
This directory is ignored by Git, so the small cache can survive temporary-file
cleanup and be reused without another download.
Coordinates are not committed. Counts were queried before transfer; a two-degree
field was rejected (129,829 DESI and 1,064,101 Legacy rows). The fetch script
checks expected row count, finite coordinates, and a 25 MB total response cap.
It saves SQL and content hashes in the [manifest](experiments/desi-legacy-sample-manifest.json).
No spectra, images, full catalogue FITS files or other photometric columns were
downloaded. No random row subsampling was applied.

Legacy's extra 3.6 arcsec margin covers direct one-arcsecond matches for all
DESI sources in the field. It does not guarantee that a transitive deduplication
component cannot extend beyond the finite cutout. We benchmark exactly the
same finite input arrays for every backend. DESI mean fibre coordinates are
observed positions, not the original target coordinates. No survey/program,
redshift-quality or primary-object cuts were applied, so repeated observations
and close objects remain part of the deduplication workload. This dense field
is a realistic example, not representative of every DESI footprint region.

## Measurement and correctness contract

The timed operation is astribidem's real `prepare_edge_build` plus
`build_prepared_edges`, using a 1 arcsec match radius and 0.2 arcsec deduplication
radius. It includes conversion, construction of both indexes, within-catalogue
searches, deduplication, complete cross-catalogue search, distance calculation,
sorting and filtering. It excludes download, file loading, imports and final
association-policy resolution. The latter is checked on a small fixture.

Each completed main timing set has one untimed warmup per backend, then three
synthetic or five final real-field repetitions in a fixed random backend order, on this Apple ARM64 laptop. Timings are single-machine
medians. All variants are compared against SciPy for identical match indices
and retained/dropped/disputed rows, with distance tolerance `rtol=1e-13`,
`atol=1e-10` arcsec. Four threads describe query workers for S2/HEALPix and
build plus query workers for nanoflann; these are not equal resource profiles.
The 41k-row source sample does not trigger multiple SciPy source chunks, so
its temporary-tree override is effectively inactive here.

The inherited correctness harness exercises 21 cases per variant: separations
from 0.001 to 10 arcsec, just-inside/at/just-outside cutoffs, coincident rows,
poles, RA wraparound, empty inputs, self-pairs, chunking, and edge/policy parity.
It explicitly reports the previously observed one-ULP SciPy cutoff ambiguity;
that exception is not silently treated as exact membership agreement.
Additional native tests cover actual HEALPix pixel boundaries, S2 nearest-k,
coordinate ownership and empty indexes. These are research checks, not a
complete production floating-point correctness proof.

## Results

Results and chart are generated from the retained JSON files below. The first
NESTED-only HEALPix implementation was clearly slower; testing RING materially
changed that assessment. Both are retained to avoid attributing one
implementation's overhead to HEALPix in general.

The final real-field run uses **five** repetitions (synthetic runs use three):

| Backend | Build/conversion (s) | Search/dedupe/output (s) | Total (s) |
| --- | ---: | ---: | ---: |
| SciPy defaults | 0.0948 | 0.0815 | 0.1759 |
| Patched nanoflann, four build/query threads | 0.0308 | 0.0733 | 0.1040 |
| S2, serial build/four query threads | 0.0507 | 0.0806 | 0.1313 |
| HEALPix RING, nside 4096, fact=1, four query threads | 0.0278 | 0.1023 | 0.1301 |
| HEALPix RING, nside 16384, fact=1, four query threads | 0.0414 | 0.0922 | 0.1335 |
| BallTree haversine, serial | 0.1092 | 1.4610 | 1.5702 |

Columns are independently calculated medians, so components need not sum exactly
to the total. All produce **22,929 retained cross-catalogue pairs**, with the
same deduplication decisions. S2 and HEALPix improve total time by about 25–26%
over this SciPy baseline; nanoflann improves it by about 41%. S2 and HEALPix's
small difference is not a meaningful ranking. Their **serial** versions are
slower than SciPy here (S2 0.220 s; HEALPix nside 4096 0.268 s). This is not a
claim that the spherical structures intrinsically beat SciPy per core.

Construction is an important part of the improvement: S2's threaded search
phase roughly matches SciPy's, while HEALPix builds faster but searches more
slowly. Caching source-cell covers did not beat per-point queries on this field
(0.165 s versus 0.130 s at nside 4096). Larger `nside` trades more occupied-cell
storage/build work against fewer candidate point comparisons.

![Local complete-edge-build timings](experiments/sphere-backends-comparison.png)

### HEALPix coverage refinement trap

The first RING implementation used `fact=4`, refining overlap coverage at four
times the pixel resolution. It was reasonable on the equatorial real field
(about 0.155 s at nside 4096), but the 100k full-sky test at nside 16384 took
**47.858 s** for one complete edge build. That run was stopped; its
[partial JSON](experiments/sphere-backends-ring-fact4-partial.json) explicitly
records interruption and must not be treated as a three-repeat result.

Source inspection found a plausible cause in HPGeom's RING `query_disc`: when
an expanded test ring has no intersection, the refined path may start with
nearly a full longitude interval and trim it pixel by pixel through
`check_pixel_ring`. The cost can scale with ring length. This is a source-based
explanation, not a native profiler attribution or a claim of a geometry bug.

Using **`fact=1`** keeps conservative overlap coverage through the global
pixel-radius bound, returns more false candidates, and avoids that refinement
loop. Exact postfiltering preserves the output predicate. The completed
100k full-sky run takes about **0.127 s** at nside 16384 instead. This local
performance choice is not an upstream library modification.

### Larger synthetic catalogues

At **500k rows in each input**, medians of three complete edge builds (seconds):

| Backend | Full sky | 10° patch | Thin strip | Clusters |
| --- | ---: | ---: | ---: | ---: |
| SciPy defaults | 1.098 | 0.812 | 33.368 | 0.911 |
| SciPy, cheaper temporary trees, workers=4 | 0.884 | 0.728 | 0.700 | 0.768 |
| Patched nanoflann, four build/query threads | 0.643 | 0.568 | 0.681 | 0.698 |
| S2, four query threads | 0.751 | 0.714 | 0.755 | 0.853 |
| HEALPix RING/fact=1, nside 4096, four query threads | 0.722 | 0.693 | 0.706 | 2.145 |
| HEALPix RING/fact=1, nside 16384, four query threads | 0.730 | 0.679 | 0.748 | 0.825 |

The [raw results](experiments/sphere-backends-500k.json) preserve all repetitions,
phase timings, configurations and pair hashes. Nanoflann remains fastest in
this set. S2 and HEALPix are competitive with tuned SciPy, but neither wins
every shape. HEALPix's coarse grid becomes expensive in dense clusters; raising
`nside` substantially helps that case. It is not an adaptive-density tree.

The thin-strip default-SciPy slowdown reproduced across all three repetitions
(33.35–33.38 s), while the temporary-tree variant took about 0.70 s. This
distribution uses seed 20261129; the earlier KD-tree study used seed 721 and
showed a different severity/pattern. Preserve both as evidence that the
construction/traversal tradeoff is geometry-sensitive, not a universal speedup
factor. This experiment does not change the agreed SciPy defaults.

Native verification completed with **32 additional tests passing**, covering
HEALPix boundary probes in both orderings at `fact=1` and `fact=4`, original
coordinate ownership, empty indexes and S2 nearest-k at one/four query threads.
The 21-case shared harness also passed for every measured variant, subject to
its explicitly recorded SciPy one-ULP boundary ambiguity. All completed timing
trials matched SciPy's row decisions and pair indices.

## Fit to the complete public API

**S2 had the strongest non-KD-tree API fit among the prototypes.**
Its core supplies both complete-radius and nearest-k operations with spherical
bounds. The experimental binding demonstrates original coordinate retention,
flat batched results and shared-index query threads. Construction remains
serial. A production wrapper still needs full parameter/radius validation,
thread-count conventions, deterministic ordering/tie semantics, capped-k plus
radius behavior, serialization if desired, robust exception handling, memory
limits, wheel builds and the repository's full API tests. The prototype's
native nearest-k method is not wired into the public `CatalogKernel` interface.
This is a viable wrapper project, not a ready drop-in Python dependency.

**HEALPix is a viable performance approach, but requires more matcher code.**
The experiment demonstrates competitive construction plus exact fixed-radius
joins from native geometry primitives. Neither HPGeom nor our sparse-map
adapter supplies a complete nearest-k API. Supporting that needs expanding
cell coverage and a sound stopping bound against unvisited cells, or another
index alongside it. Very broad cones also need occupied-cell/range traversal
instead of enumerating huge numbers of empty pixels. Resolution choice,
clustering and cached-candidate memory need explicit handling. These costs
matter because one goal is simpler astribidem code through wrapping tested
external code, not merely a fast experimental loop.

HPGeom's C geometry is GPL-3.0-or-later; S2 and Abseil are Apache-2.0, and
scikit-learn is BSD-3-Clause. These are relevant dependency choices for this
MIT repository. This experiment downloads and links HPGeom outside the repo;
it does not vendor its sources or introduce a production dependency.
[CDS HEALPix](https://pypi.org/project/cdshealpix/) and
[Astropy HEALPix](https://github.com/astropy/astropy-healpix) provide BSD-licensed
geometry alternatives. Their Python APIs still do not by themselves provide
the complete row-indexed matcher tested here. They deserve native batching
experiments if HEALPix becomes a production contender; the HPGeom timings do
not establish their performance.

**BallTree is convenient but not competitive in these trials.** It already
has radius and nearest-k interfaces, but the direct spherical metric did not
produce a speed advantage over 3D chord searches. No need to prioritize a
backend integration on this evidence. A different leaf size or workload might
change the relative cost; this was not an exhaustive BallTree tuning study.

STILTS, Q3C/H3C, LSDB/HATS, zones and other deployment-specific approaches remain
in the [full survey](spatial-search-alternatives.md). They were not executed in
this experiment. S2, HEALPix and BallTree are the new non-KD-tree trials.

## Reproduction and retained artifacts

The following commands assume the [archived checkout](experiments/README.md),
not current main. Experiment dependencies were installed only in
`/private/tmp/astribidem-spatial-experiments/venv`; the production environment
and package metadata are unchanged. The earlier [nanoflann patch setup](spatial-backend-trials.md)
is needed because the shared timing harness imports its adapter and esutil.
Additional versions used here: HPGeom 1.7.1, scikit-learn 1.9.1, pybind11 3.1.0,
S2 0.14.0, Abseil 20250814.1. Apple Clang 21, C++17, CMake Release; no fast-math.

```bash
# Run using the isolated experiment Python, with cmake and pybind11 installed.
python notes/experiments/build_sphere_native.py /private/tmp/sphere-reproduction \
  --openssl-root /opt/homebrew/opt/openssl@3
export PYTHONPATH=/private/tmp/sphere-reproduction/build
python notes/experiments/sphere_backend_trials.py --rows 100000 --repeats 3 \
  --shapes full_sky patch thin_band clusters \
  --backends scipy nano-flat-b4-q4 s2-q4 hp-ring-f116384-q4 ball-haversine \
  --output /private/tmp/sphere-reproduction/results.json
python -m pytest notes/experiments/test_sphere_native.py

# Reuse the existing coordinates. Run the fetch script only if absent:
# python notes/experiments/fetch_sphere_sample.py .cache/spatial-search/desi-dr1-legacy-dr9
python notes/experiments/sphere_backend_trials.py \
  --real .cache/spatial-search/desi-dr1-legacy-dr9/coordinates.npz --repeats 5 \
  --backends scipy nano-flat-b4-q4 s2-q4 hp-ring-f116384-q4 ball-haversine \
  --output /private/tmp/sphere-reproduction/real.json
```

The source download script verifies pinned archive SHA-256 hashes from
[sphere-backends-sources.json](experiments/sphere-backends-sources.json).
The build output is outside the checkout; the checked-in C++ is the local
adapter, not copies of third-party implementations.

- [Native binding](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/sphere_native.cpp),
  [CMake configuration](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/sphere-native/CMakeLists.txt),
  [build script](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/build_sphere_native.py).
- [Benchmark adapters/runner](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/sphere_backend_trials.py),
  [additional geometric tests](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/test_sphere_native.py),
  [coordinate fetch script](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/fetch_sphere_sample.py).
- [20k pilot](experiments/sphere-backends-pilot.json),
  [initial real NESTED/RING comparison](experiments/sphere-backends-real.json),
  [RING fact=4 real comparison](experiments/sphere-backends-real-ring.json).
- [Completed 100k synthetic trials](experiments/sphere-backends-100k.json),
  [final real-field trials](experiments/sphere-backends-real-final.json),
  [chart generator](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/plot_sphere_backends.py).
