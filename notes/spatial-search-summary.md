# Spatial-search research: conclusions and close-out

Closed 2026-12-07. **Retain SciPy's cKDTree and the existing defaults:**
`leafsize=16`, `compact_nodes=True`, `balanced_tree=True`. The measured
advantages of the alternatives do not justify switching backends or taking
on their implementation, packaging and maintenance costs.

## What this decision does—and does not—establish

The most important optimisation target is **large-scale CPU crossmatching**.
The experiments cover synthetic catalogues up to 500,000 rows per input and
one real field with 41,186 DESI DR1 rows and 276,223 Legacy DR9 rows. They do
not establish performance at the largest intended scales, across all sky
distributions, or under realistic memory pressure and large match outputs.

Some improvements were measurable. In the real-field experiment, median
complete edge-build times were 0.176 s for SciPy, 0.104 s for patched
nanoflann, 0.131 s for S2 and 0.130–0.134 s for the faster HEALPix variants.
These include construction, deduplication and complete radius matching, but
exclude I/O and final association resolution. The alternatives used four
query threads (nanoflann also used four build threads); serial S2 and HEALPix
were slower than SciPy here. These results support retaining the research,
not a general performance ranking or an adoption decision.

## Findings worth retaining

| Approach | Conclusion for this work |
| --- | --- |
| SciPy construction settings | Worth exposing and documenting, with unchanged defaults. Leaf size, compaction and balancing interact with geometry and index reuse; no setting won universally. |
| Separate temporary-tree settings | A useful independently reviewable proposal. A local override avoided severe thin-strip slowdowns. This is evidence for optional configuration, not a new universal default. |
| Patched pynanoflann | Strongest measured alternative overall in the latest trials, but it required precision, ownership, construction and flat-output changes beyond exposing build threads. Archive it; do not integrate now. |
| S2 | Best non-KD-tree fit to the required radius and nearest-k feature set. The native prototype is promising, but a supported Python wrapper still needs substantial work. Archive it. |
| HEALPix | Competitive fixed-radius matching is possible with compiled sparse-cell indexing. Resolution and coverage settings matter greatly; nearest-k and broad-cone handling need additional matcher code. Archive it. |
| BallTree / esutil HTM | Existing interfaces are useful, but the tested implementations were slower; HTM also needed a small-angle cutoff workaround. No integration justified. |
| Other approaches | Keep the full bibliography: pykdtree, HTM/S2/cube indexes, zones, cell joins, astronomy tools and database/distributed systems. Cosmokdtree remains excluded for its padded radius-output layout. GPU and probabilistic association are outside current scope. |

All completed timing comparisons agreed with SciPy on pair indices and
deduplication decisions. Tests record a one-ULP exact-cutoff ambiguity
explicitly. Correctness probes and these timings do not establish production
readiness or all-scale numerical/performance guarantees.

## Where the work is kept

- **On main:** this conclusion, the [full alternatives survey](spatial-search-alternatives.md),
  [SciPy tuning study](scipy-tree-tuning.md), [KD-tree/HTM trials](spatial-backend-trials.md),
  [sphere-specific trials](sphere-backend-trials.md), and their raw measurements/charts.
- **Experimental code:** the frozen [research archive](https://github.com/tom-hehir/astribidem/tree/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/notes/experiments)
  on `research/spatial-search-experiments`. It includes the benchmark runners,
  native wrappers, local nanoflann patch and the SciPy configuration prerequisite.
  See the [artifact guide](experiments/README.md) for reproduction and version boundaries.
- **Production configuration:** kept separate from the documentation and
  backend archive for independent review. The [temporary-tree design](design/chunk-tree-configuration.md)
  records the agreed additional override; neither a backend switch nor a
  changed default is part of this close-out.

Only RA/Dec were downloaded for the real field: **12.1 MB**, retained as a
**4.35 MB** Git-ignored cache at `.cache/spatial-search/desi-dr1-legacy-dr9`.
The [manifest](experiments/desi-legacy-sample-manifest.json) records SQL, counts,
checksums and the 25 MB transfer cap. Catalogue coordinates are not committed.

## When to reopen the research

Stop alternative-backend integration work here. Revisit it if representative
large-scale workloads expose a substantial limitation that SciPy tuning
cannot resolve. Any renewed comparison should include peak memory, dense
outputs, index reuse, worker scaling and the full matching pipeline, against
a tuned SciPy baseline. No further benchmark programme is implied by archiving
these experiments.
