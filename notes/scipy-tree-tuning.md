# SciPy tree defaults and two-catalogue tuning

Evaluation: 2026-12-06. Tom identified **in-memory joins of two catalogues**
as the priority workload. These are local synthetic measurements, not
production-catalogue benchmarks or comparisons with alternative backends.

## Decision

Retain `leafsize=16, compact_nodes=True, balanced_tree=True` as the general
default for now. They are a robust starting point across the cases below,
but do not minimise elapsed time for every one-off join. Document explicit
alternatives and test actual catalogue samples at the intended tree size
before selecting a replacement global default.

- `leafsize=16` is a good starting value in this sweep. Compare 8 and 32
  when tuning; larger leaves did not provide a general improvement.
- Disabling balancing while retaining compaction improved one-off patch
  joins, but caused a large, repeatable regression on a larger thin strip.
  It is not a safe unconditional recommendation.
- Disabling both switches helped full-sky and thin-strip cases. It was
  slower than the default for the 500k-row patch without deduplication,
  so it is not a universal replacement either.
- Retaining compaction and balancing remains worth testing when trees
  serve several joins or many queries. That reuse case was not benchmarked
  here; this follows from amortising construction against query costs.

The [archived configuration guidance](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/docs/api-and-compatibility.md#choosing-settings-for-your-workload)
uses the experimental API. Production configuration is reviewed separately.
See the [artifact guide](experiments/README.md) before reproducing these runs.

## Why the settings interact

The [SciPy constructor documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html)
describes the construction/query tradeoff. The
[1.18.1 builder](https://github.com/scipy/scipy/blob/v1.18.1/scipy/spatial/ckdtree/src/build.cxx)
clarifies the mechanism: compaction recomputes occupied coordinate bounds
while constructing the tree, which affects the split axis and position.
Balancing uses median selection; disabling it uses a sliding midpoint.
Disabling either does not simply produce the same search with less build
work: the tree geometry changes.

Our points occupy a curved two-dimensional surface in XYZ. Footprint,
density and per-tree size can affect which splits are selected. There is
no reliable rule that compaction or balancing always improves traversal.
Likewise, fewer nodes do not guarantee a faster dual-tree join.

Leaf size trades node traversal and storage against brute-force distance
calculations. A pair of leaves can require comparisons across the product
of their populations; large leaves can therefore hurt a tiny-radius join
even when they accelerate construction. This workload differs from an
isolated k-nearest-neighbour lookup.

For a single join with dedupe disabled, the relevant objective is roughly
`prepare(A) + prepare(B) + complete_join(A, B) + output_processing`.
Deduplication adds two self-searches and graph/filter work. For several
catalogues sharing each kernel, additional joins change that balance.

## Method and reproducibility

The [runner](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments/scipy_tree_tuning.py) uses the installed astribidem
checkout, NumPy and SciPy; it is an exploratory script, not a timing test
in CI. There are no additional runtime dependencies. Retained artifacts:

- [Raw trials](experiments/scipy-tree-tuning-results.csv), including output
  counts, hashes, timings and kernel node counts where measured.
- [Environment and invocation settings](experiments/scipy-tree-tuning-environment.json).

Environment: macOS 27.2.1 ARM64, Python 3.12.12, NumPy 2.5.3, SciPy 1.18.1.
The sandbox did not expose the CPU model. This was not an isolated benchmark
machine; raw runs include timing variation. Tables report medians of three
trials per configuration, after a warm-up, with randomized configuration
order in each repeat. All runs used `workers=1`; there was no concurrent
benchmark process. Peak resident memory was not measured.

Each catalogue has the stated number of rows. Four footprints are used:

- `full_sky`: isotropic positions over the sphere.
- `patch`: uniform RA in [175, 185] degrees and Dec in [-5, 5] degrees.
- `thin_band`: uniform RA across the sky, Gaussian Dec with standard
  deviation 0.01 degrees around the equator.
- `clusters`: 70% of positions in 32 Gaussian clusters of standard
  deviation 0.02 degrees within a ten-degree field, 30% uniform background.

Catalogue B starts with perturbed counterparts to A (Gaussian XYZ offsets
with scale corresponding to 0.1 arcsec, then normalization), replacing 20%
with independent positions from the same distribution. Both catalogues have
1% coincident rows and independently shuffled row order. Fixed seeds make
all configurations see the same data. Match radius is 1 arcsec; enabled
deduplication uses 0.2 arcsec.

The 200k-row sweep covers leaf sizes 4, 8, 16, 32 and 64, and all four
combinations of the switches. It times `CatalogKernel` preparation, the
two self-searches and the complete cross join separately. Preparation
includes validation and RA/Dec conversion; it is not a pure tree-build
microbenchmark. Search times include output sorting and angular-distance
conversion. The sum excluding self-search is a diagnostic, not a separate
no-dedupe API measurement: the actual trial ran self-search before the join.

The 500k-row confirmation times complete public `build_edges` calls at
leaf size 16, with dedupe disabled and enabled. It includes active-row
filtering and dedupe decisions. It excludes subsequent association-policy
resolution, disk I/O and data generation. SHA-256 checks outside the timers
verify identical ordered pairs and distances across all configurations;
public-API trials also check identical dedupe outcome arrays.

Reproduce from the **archived checkout** described in the [artifact guide](experiments/README.md),
not current main:

```sh
.venv/bin/python notes/experiments/scipy_tree_tuning.py --output /tmp/tree-sweep.json
.venv/bin/python notes/experiments/scipy_tree_tuning.py --api --rows 500000 --leafsizes 16 --dedupe 0 --output /tmp/tree-api-no-dedupe.json
.venv/bin/python notes/experiments/scipy_tree_tuning.py --api --rows 500000 --leafsizes 16 --dedupe 0.2 --output /tmp/tree-api-dedupe.json
.venv/bin/python notes/experiments/scipy_tree_tuning.py --rows 500000 --shapes thin_band --leafsizes 16 --output /tmp/tree-thin-band.json
```

## Public edge-build results: 500k rows per catalogue

Median seconds. Column labels are `(compact_nodes, balanced_tree)`;
leaf size is 16 throughout. `T/T` is the current default.

| Footprint | Dedupe radius (arcsec) | T/T | T/F | F/F | F/T |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full sky | 0 | 1.060 | 0.874 | 0.719 | 0.957 |
| Patch | 0 | 0.770 | 0.637 | 0.840 | 0.864 |
| Thin band | 0 | 0.898 | 7.024 | 0.655 | 0.635 |
| Clusters | 0 | 0.818 | 0.703 | 0.753 | 1.104 |
| Full sky | 0.2 | 1.289 | 1.079 | 0.971 | 1.141 |
| Patch | 0.2 | 0.918 | 0.799 | 0.923 | 1.080 |
| Thin band | 0.2 | 1.232 | 7.289 | 0.890 | 0.837 |
| Clusters | 0.2 | 1.011 | 0.969 | 0.993 | 1.394 |

For the no-dedupe cases, turning both switches off reduced full-sky time by
about 32%. Keeping compaction and disabling balancing reduced patch time by
about 17%. The smaller clustered improvement with dedupe enabled is within
substantial trial variation; do not infer a firm ranking from it.

## The thin-strip counterexample

At 200k rows, `T/F` took 0.218 s for preparation plus join versus 0.230 s
for the default. At 500k rows, the public no-dedupe calls took 7.024 s
versus 0.898 s. The regression persisted with dedupe enabled and in a
separate kernel-stage rerun:

| Configuration | Prepare both kernels (s) | Both self-searches (s) | Cross join (s) |
| --- | ---: | ---: | ---: |
| T/T | 0.368 | 0.175 | 0.570 |
| T/F | 0.317 | 0.196 | 6.836 |
| F/F | 0.258 | 0.187 | 0.423 |
| F/T | 0.254 | 0.157 | 0.430 |

The problem is in the cross join, not construction or Python dedupe
processing. `T/F` also had fewer nodes than `F/F`, so node count alone
does not predict this result. The precise split/traversal geometry behind
the regression was not established; no claim is made that all thin bands
behave this way. Output hashes agree across configurations.

This is why a small random sample is insufficient for selecting defaults:
size and density change the resulting tree. Benchmark intended-size trees
and representative footprints before applying a setting broadly.

## Leaf size in isolation

Follow-up analysis on 2026-12-06 uses the already-recorded `sweep` trials;
no new measurements are implied by this section. Tom confirmed retaining
the existing defaults and requested an explanation of both construction
and query effects. Keep the two switches fixed when evaluating leaf size
so their effects are not conflated.

For the 200k-row full-sky case, with `compact_nodes=True` and
`balanced_tree=True`, median milliseconds are:

| Leaf size | Prepare both kernels | Complete cross join | Prepare + join | Both self-searches | Nodes per tree, approximately |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 177.7 | 244.4 | 423.1 | 141.7 | 131,178 |
| 8 | 165.3 | 190.5 | 356.9 | 89.8 | 65,535 |
| 16 | 154.7 | 191.8 | 346.5 | 79.0 | 32,767 |
| 32 | 143.2 | 260.7 | 404.0 | 106.7 | 16,383 |
| 64 | 132.4 | 380.5 | 514.3 | 189.3 | 8,191 |

Each timing column is the median of its own three observations; the median
total need not equal the sum of the median components. Preparation includes
RA/Dec conversion and validation as well as construction of both trees.
The join includes deterministic sorting and angular-distance conversion.
It follows the self-searches in these trials, as described in the method.
These are kernel-stage measurements, not complete `build_edges` timings.

From leaf size 16 to 64, preparation becomes about 14% faster, but the cross
join is about 98% slower and their total about 48% slower. Including the
self-search stage increases the total from 425.7 to 775.8 ms. The roughly
fourfold decrease in nodes does not yield a fourfold construction speedup:
the larger leaves only remove the last few subdivision levels, and
coordinate preparation is unaffected. Node counts are not total-memory
measurements; the point and index arrays still exist.

For the patch, leaf size 8 reduces median join time from 101.7 to 94.2 ms
versus leaf size 16, but increases preparation from 145.3 to 149.4 ms;
the median combined times are essentially equal at 244.5 and 244.6 ms.
There is no useful end-to-end improvement to infer from the query-only win.

Across the four 200k-row footprints and four fixed switch combinations,
the lowest median preparation-plus-join time was at leaf size 16 in 14
of the 16 comparisons. The two exceptions improved by less than 1%, which
does not establish an advantage given the trial variability. Some individual
trials, particularly the clustered leaf-size-8 case, were noisy. This is
evidence against promising a large gain over 16 on these cases, not proof
that 16 is optimal at other sizes, radii or workloads. The earlier 500k-row
confirmation held leaf size at 16 and cannot establish its optimum there.

The [SciPy sparse-distance traversal](https://github.com/scipy/scipy/blob/v1.18.1/scipy/spatial/ckdtree/src/sparse_distances.cxx)
first rejects node pairs using a minimum-distance bound, then loops over
both point sets when it reaches a surviving pair of leaves. That explains
why larger leaves can hurt sparse radius joins even while reducing tree
traversal. A pair of full leaves can involve `leafsize ** 2` point-pair
tests; this is not a quadratic scaling law for the entire join because the
number and geometry of visited leaf pairs also change. Smaller leaves have
the opposite overhead: more nodes, splits, bound checks and traversal.

## Remaining evidence needed

Real catalogue samples, unequal catalogue sizes, spatially ordered inputs,
other radii, repeated tree reuse, threaded/chunked joins, different SciPy
versions and different CPUs were not evaluated. These measurements justify
workload-specific tuning guidance, not a universal performance ranking.
