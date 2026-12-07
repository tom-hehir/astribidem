# Spatial-search decisions and shortlist

Updated 2026-12-07. Start here; retain the [full alternatives survey](spatial-search-alternatives.md),
[SciPy tuning study](scipy-tree-tuning.md), [local KD-tree/HTM trials](spatial-backend-trials.md)
and [sphere-specific trials](sphere-backend-trials.md)
for implementation details, sources and raw measurements.

## Settled decisions

- Target CPU, spatial-only, complete matching. Preserve deduplication,
  ambiguity policies, row identity, distances and current public outputs.
- Retain SciPy and `KDTreeConfig(16, True, True)` as the defaults. Configurable
  construction is implemented across the spatial build routes, including
  streamed and banded builds. [User guidance](../docs/api-and-compatibility.md#tree-construction-settings)
  documents the workload-dependent tradeoffs.
- Prioritise in-memory joins of two catalogues. Faster construction alone
  does not establish a faster complete edge build.
- Separate settings for temporary chunk trees belong in a later,
  independently reviewable PR. A local experiment now supports that idea;
  the public override remains unimplemented. See its [design](design/chunk-tree-configuration.md).
- Cosmokdtree is excluded because of padded radius-output allocations.
  GPU and probabilistic methods remain references, outside current scope.

## Shortlist after local experiments

| Option | Current decision |
| --- | --- |
| SciPy with optional temporary-tree tuning | Highest-priority small change. A local override removed a severe threaded thin-strip regression; retain inherited settings by default and review separately. |
| Locally patched pynanoflann | Leading alternative. Double-precision cutoffs, avoiding duplicate construction and flat C++ pair output make the four-thread prototype competitive. Now validated on one real field and larger synthetic cases; broader footprints and production wrapper requirements remain. |
| S2 point index with a narrow wrapper | Strongest non-KD-tree candidate for API coverage. A local native wrapper now preserves original positions, emits complete radius pairs and supports threaded queries; native nearest-k is also probed. Competitive timings, but a production Python wrapper still needs work. |
| HEALPix sparse cell index | Now demonstrated to be competitive with native HPGeom geometry plus custom matching code. RING with conservative fact=1 coverage avoids a severe refinement slowdown. Resolution matters; nearest-k and efficient broad-cone queries still need additional matcher work. |
| scikit-learn haversine BallTree | Easy existing radius/nearest-k interface, but substantially slower in the local trials. Deprioritise for performance. |
| `esutil.htm` | Deprioritise this implementation: markedly slower locally and its native small-angle distances/cutoffs required a workaround. This does not reject HTM as a mathematical approach. |

At 500k rows per catalogue in the latest run, patched nanoflann was fastest
across four synthetic distributions. S2 and HEALPix were competitive with
tuned SciPy, without winning every shape. HEALPix's coarse grid slowed down
in clusters; increasing its resolution helped. A severe default-SciPy
thin-strip slowdown also reinforces the separate temporary-tree configuration
proposal. These are synthetic, single-machine medians, not a universal ranking.

## Real-catalogue check

The new realistic sample contains **41,186 DESI DR1 rows × 276,223 Legacy DR9
rows** in a one-degree field, preserving local density and a target margin.
Only RA/Dec were downloaded: **12.1 MB**, compressed to **4.35 MB** in the local
Git-ignored cache (`.cache/spatial-search/desi-dr1-legacy-dr9`). All backends produce the same 22,929 retained pairs and
deduplication decisions. Median complete edge-build times are 0.176 s for
default SciPy, 0.104 s for patched nanoflann, 0.131 s for S2, 0.130–0.134 s
for the faster HEALPix variants and 1.570 s for BallTree. S2/HEALPix use four
query threads; their serial versions are slower than SciPy on this field.
See the [full report](sphere-backend-trials.md) for geometry, API gaps,
download provenance, synthetic comparisons and caveats.

## Next work

1. Use these results to choose whether nanoflann or S2 offers enough benefit
   to justify a maintained native wrapper. S2 is more complete than the
   custom HEALPix matcher; HEALPix remains useful algorithm research.
   Broader real footprints and memory/repeated-index tests remain follow-ups,
   not prerequisites for keeping SciPy as the default.
2. Prepare the separate chunk-configuration PR after the discussion settles.
3. If nanoflann retains a worthwhile advantage, turn the saved local patch
   into a maintained fork/backend with explicit cutoff, ownership, threading
   and packaging contracts. No upstream changes or production backend switch
   have been made.

Larger tools such as STILTS, Q3C/H3C, LSDB/HATS and AXS remain deployment-
dependent options in the full survey. GriSPy, snnpy, pykdtree and other
research implementations remain documented without entering this shortlist.
