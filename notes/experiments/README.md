# Archived spatial-search experiments

This directory on `research/spatial-search-experiments` preserves the local
SciPy tuning, nanoflann, HTM, S2, HEALPix and BallTree experiments completed
on 2026-12-07. It is a reference branch, not a proposed backend integration.

**Close-out decision: retain SciPy and its defaults.** The measured advantages
do not justify switching backends, and these experiments do not establish
performance at the largest intended catalogue scales. Read the
[current conclusions on main](https://github.com/tom-hehir/astribidem/blob/main/notes/spatial-search-summary.md).
The reports in this snapshot retain the experimental chronology, including
provisional rankings that preceded that decision.

## Frozen implementation context

The experiments were run against repository base `e4e24d2`, plus the SciPy
construction-configuration implementation saved in this branch's preceding
commit. That prerequisite is kept separate from the experimental adapters.
This snapshot intentionally retains `CatalogKernel` and Python 3.12 support:
current main subsequently renamed it to `SkyPositionTree`, changed tree
preparation APIs and raised the minimum Python version to 3.13. Do not apply
these benchmark adapters to current main without porting and revalidation.
No current-main production changes were reverted to create this archive.

## Contents and reproduction

- [SciPy tuning report](../scipy-tree-tuning.md): leaf size, compaction,
  balancing and synthetic geometry sensitivity.
- [KD-tree/HTM report](../spatial-backend-trials.md): released-wrapper failures,
  the pinned pynanoflann patch, isolated environment setup, correctness and
  timing commands, memory probes.
- [Sphere-specific report](../sphere-backend-trials.md): native S2/HEALPix
  build instructions, BallTree, real-field provenance and timing commands.
- [Wider alternatives survey](../spatial-search-alternatives.md): algorithms,
  implementations, API gaps and bibliography.

Use a separate checkout of this branch and a Python 3.12 environment for
reproduction. Follow the KD-tree/HTM report first: the shared sphere runner
imports the locally patched pynanoflann adapter and esutil. Then install the
sphere experiment dependencies in that same isolated environment:

```sh
uv pip install --python /tmp/astribidem-spatial-experiments/venv/bin/python \
  hpgeom==1.7.1 scikit-learn==1.9.1 pybind11==3.1.0 cmake matplotlib
```

The source manifests pin upstream archive URLs and SHA-256 checksums. The
native S2/HEALPix build script verifies these before compiling. Native
artifacts, downloaded third-party sources and Python environments are not
committed. The experiment code is not a supported runtime backend.

Raw JSON/CSV measurements, source/data manifests and rendered charts also
live on main as evidence accompanying the final notes. Its source-code links
point back to this frozen archive. No catalogue coordinates are committed.
The real-field sample uses 12.1 MB of coordinate-only downloads and compresses
to 4.35 MB. Reuse the Git-ignored local cache when present; the explicit fetch
script caps the transfer at 25 MB and records SQL, counts and checksums.

## Validation at archive time

The archived production prerequisite passed all **469 tests** at close-out.
The earlier isolated checks included 20 nanoflann patch tests, 32 native
sphere tests and the shared 21-case geometric/edge/policy harness for measured
variants. Raw reports record exact-cutoff floating-point ambiguities and the
interrupted slow HEALPix run explicitly. Timed runs matched the SciPy reference
for pair indices and deduplication decisions. These checks do not establish
production readiness, all-scale performance or universal numerical guarantees.
