# Separate construction settings for temporary query trees

Status: agreed as a separately reviewable production change. The research is
closed, with SciPy and its defaults retained. No override is implemented by
this documentation-only close-out. The configuration prerequisite is saved
in the [research archive](../experiments/README.md); current main uses
`SkyPositionTree` and must not receive the old API implementation unchanged.

## Motivation

The current complete-pair search partitions source rows and constructs a
temporary KD-tree for each chunk, joining each against one shared target
tree. Worker threads execute chunk construction and joining. Each temporary
tree serves one join and is discarded; a main tree can serve deduplication,
multiple chunks and multiple catalogue pairs. Their build/query tradeoffs
can therefore differ.

Chunks are input-row slices, not spatial partitions. A randomly ordered
chunk can cover the full footprint. Their optimum cannot be inferred from
benchmarks that apply the same settings to both sides of an unchunked join.

## Proposed interface

Add optional `chunk_tree_config: KDTreeConfig | None = None` alongside
`tree_config` at spatial preparation entry points. Reuse the existing
immutable configuration type; do not introduce separate scalar arguments.

- `None` inherits the main-tree configuration.
- Store the effective configuration on `SkyPositionTree`; apply it only when
  constructing a temporary source-chunk tree.
- Preserve the single-chunk fast path, which reuses the main tree.
- Self-pair searches and nearest-k queries continue using the main tree.
- Banded region trees are main trees within their region. Save the optional
  override in band plans so independently launched workers agree.
- No scientific result metadata or association policy changes.

## Evidence and review scope

Before adopting different defaults, hold target-tree settings fixed and
measure temporary construction, joining, sorting and complete wall time
over representative chunk sizes, input orderings, densities and worker
counts. A [local asymmetric experiment](../spatial-backend-trials.md) on
2026-12-07 kept main trees at their defaults and disabled both switches on
temporary trees. It repaired a large threaded thin-strip regression and
improved the other tested footprints. It is a motivating synthetic result,
not a general default recommendation; more chunk sizes and real inputs
remain to be tested. The experiment uses a subclass only and does not
implement the proposed public configuration argument.

The future PR should include inheritance and override propagation tests,
single-chunk reuse, pair/distance equality, streamed and band-plan coverage,
and documentation of when the override takes effect. Keep it independent
of the research notes and alternative-backend experiments. The existing
main-tree configuration change is its prerequisite; isolate the override
diff accordingly when preparing the PR.
