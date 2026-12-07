# Separate construction settings for temporary query trees

Status: implemented in this separate follow-up to the SciPy configuration
PR. The research is closed, with SciPy and its defaults retained. The override
is optional and inherits the main configuration by default. The experimental
backends remain in the [research archive](../experiments/README.md).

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

## Interface

Optional `chunk_tree_config: KDTreeConfig | None = None` alongside
`tree_config` is accepted at spatial preparation entry points. It reuses the existing
immutable configuration type.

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

The implementation includes inheritance and override propagation tests,
single-chunk reuse, pair/distance equality, streamed and band-plan coverage,
saved-tree compatibility, and documentation of when the override takes effect. It is independent
of the research notes and alternative-backend experiments. The existing
main-tree configuration change is its prerequisite; the stacked PR contains
only the override diff.
