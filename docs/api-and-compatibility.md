# API and compatibility

The first public version is `0.0.0a0`. During alpha development, signatures,
result schemas and matching behavior may change between releases. Pin an exact
version for a reproducible application. Changes will be recorded in
[the changelog](../CHANGELOG.md); there is no promise of deprecation shims
between alpha releases.

## Public entry points

Names explicitly exported from `astribidem` and `astribidem.audit` are the
supported alpha interface.

| Task | Entry points |
| --- | --- |
| Match positions | `crossmatch` with a mapping of names to `(ra, dec)` tuples |
| Choose association policy | `DegenerateCrossmatchConfig`, `EntitywiseCrossmatchConfig`, `EntitySelectionConfig`, `CrossmatchModeConfig` |
| Apply a pair policy to candidate pairs you found yourself | `one_to_one_pairs` (with `SkyPositionTree.all_pairs`) |
| Match shared identifiers | `match_uids`, `match_hub_and_spoke`, `UIDLink`, `SpatialLink` |
| Use results | `rows_to_ids`, `ids_to_rows`, `index_summary` |
| Reuse candidate searches | `build_edges`, `resolve`, `audit_edges`, `CandidateEdges`, `PairEdges`, `DedupeOutcome` |
| Audit candidate edges and sweep settings | `astribidem.audit`: `audit_edges` and its result dataclasses, `restrict_radius`, `build_edges_with_duplicates`, `deduplicate`; the `astribidem` command |
| Save candidate searches | `write_edges`, `read_edges`, `read_edges_metadata`, `build_edges_to_directory` |
| Build from trees you built or saved | `SkyPositionTree` (`save`, `load`), `build_edges_from_trees`, `build_edges_from_trees_to_directory` |
| Build and resolve catalogues larger than memory | `write_band_layout`, `as_chunks`, `build_edges_by_band`, `resolve_to_file` |
| Coordinate separate workers | `prepare_band_build`, `build_band`, `sweep_boundaries`, `read_segment`, `segment_names` |
| Search sky positions directly | `SkyPositionTree` |
| Tune tree construction | `KDTreeConfig` |
| Inspect the installed release | `__version__` |

The worker/segment and tree interfaces are advanced and may evolve during
alpha. Use the high-level functions unless you need their explicit controls.
Other module helpers,
underscore-prefixed names and intermediate files are implementation details.

## Coordinate and radius inputs

`crossmatch`, `build_edges` and `build_edges_to_directory` accept a mapping
of survey names to `(ra, dec)` tuples, always in degrees. Each pair contains
aligned one-dimensional array-like values; an ordinary tuple or compatible
`NamedTuple` works. Mapping order defines survey order, and array order defines
row positions.

Both radius arguments are required finite scalars: `radius_arcsec > 0` and
`dedupe_radius_arcsec >= 0`. Zero disables spatial deduplication. Optional
`radius_arcsec_overrides` maps survey pairs to positive radii;
`dedupe_radius_arcsec_overrides` maps survey names to nonnegative radii.
Defaults never accept dictionaries. Unknown names and duplicate unordered pair
overrides fail. Saved provenance records the expanded radii, so equivalent
settings have the same scientific metadata.

Banded builds use the same radius arguments. `match_hub_and_spoke` uses the
same dedupe default/overrides for spatial participants, while each `SpatialLink`
sets its matching radius. It takes the same `(ra, dec)` mapping as `crossmatch`
for spatial participants, and the same mapping of names to identifier arrays as
`match_uids` for UID participants.

Every matching call is self-contained. RA/Dec becomes XYZ at tree
construction, once per survey in an in-memory build or once per loaded region
in a banded build. Ordinary builds share each tree across deduplication and
all its pairs. Mixed builds reuse the hub and prepare one spatial spoke at a
time. Input arrays are not mutated, and no trees are retained across calls.
The in-memory entry points drop their input references after preparation;
arrays still referenced by the caller remain allocated. A tree retains XYZ
and its cKDTree, whose coordinate buffer shares the XYZ allocation. Resolution
uses row indices and separations and retains no coordinates or trees.

## Tree construction settings

Pass `tree_config=KDTreeConfig(...)` to tune SciPy tree construction. Omitting
it preserves the existing defaults:

```python
from astribidem import KDTreeConfig, build_edges

edges = build_edges(
    coordinates,
    radius_arcsec=1.0,
    dedupe_radius_arcsec=0.1,
    tree_config=KDTreeConfig(
        leafsize=16,
        compact_nodes=True,
        balanced_tree=True,
    ),
)
```

| Setting | Default | Effect |
| --- | --- | --- |
| `leafsize` | `16` | Positive integer threshold for brute-force leaf searches. Larger leaves can reduce tree overhead but require more point comparisons. |
| `compact_nodes` | `True` | Tightens node bounds to the data, spending construction time to improve pruning. |
| `balanced_tree` | `True` | Uses median splits instead of midpoint splits, spending construction time to balance the tree. |

Measure construction and all subsequent searches together. Disabling either
switch may reduce build time while increasing query time; no combination is
universally fastest. These options preserve exact matching and association
semantics. They do not enable parallel construction; `workers` retains its
existing query-execution meaning.

### Choosing settings for your workload

The defaults are a conservative starting point, not a claim that SciPy's
general-purpose choices minimise the time for our catalogue joins. For an
in-memory match of two catalogues, both trees are constructed for one cross
join, plus a self-search per catalogue if deduplication is enabled. This
gives construction cost more weight than repeated queries on a fixed index.

| Workload | Configurations to compare first |
| --- | --- |
| One join of broadly distributed sky positions | Start with `leafsize=16`; compare the defaults with `compact_nodes=False, balanced_tree=False`. Faster construction can outweigh less efficient queries. |
| One join over a sky patch or clustered fields | Compare the defaults with `compact_nodes=True, balanced_tree=False`. Compaction can help adapt splits to the occupied region while avoiding median-selection cost. |
| Thin strips, narrow bands or other unusual geometry | Compare all four combinations of the two switches. Their interaction can cause large regressions; even a winner at a smaller sample size may lose at the intended size. |
| Several joins sharing each tree, or repeated kernel queries | Include `compact_nodes=True, balanced_tree=True`: its extra construction work has more opportunities to pay back. Measure all queries, not one isolated lookup. |
| Streamed or threaded joins that build temporary chunk trees | Measure the actual `workers` and chunk size, including temporary construction. A configuration selected for one unchunked join may not transfer. |
| Large leaves suggested by build time or node-memory pressure | Try `leafsize=32` alongside `8` and `16`, and `64` only if useful. Lower tree overhead can be outweighed by more brute-force leaf-pair comparisons. |

For example, a candidate for a single sky-patch join is:

```python
tree_config = KDTreeConfig(leafsize=16, compact_nodes=True, balanced_tree=False)
```

These are settings to benchmark, not automatic prescriptions. Start with
`leafsize=16` and vary the two switches; then compare `8`, `16` and `32` for
the promising combinations. Test representative footprint, density, row
ordering, radius, catalogue-size ratio and dedupe settings. A random small
subsample reduces density and changes the tree, so it can mis-rank settings.
Use the intended per-tree size when practical. Compare repeated whole
`build_edges` calls in varied order, including construction, output sorting
and deduplication; also check identical pairs and distances.

Our [synthetic evaluation](../notes/scipy-tree-tuning.md) supports retaining
`16, True, True` as the general default while documenting alternatives for
single two-catalogue joins. It includes a substantial regression from
disabling balancing on one thin-strip workload. Results from these workloads
and this machine are not production-catalogue performance guarantees.

### Understanding leaf size

`leafsize` controls when recursive subdivision stops and a leaf is searched
by brute force. It changes performance and tree storage, not the matching
radius, positional precision or completeness. It is a stopping threshold,
not a requirement that every leaf contain exactly that many points;
unsplittable coincident points can also produce larger leaves.

**During construction**, larger leaves mean fewer splits, fewer allocated
nodes and less partitioning/bounds work. For a roughly balanced tree, node
count is of order `N / leafsize` and depth is of order
`log2(N / leafsize)`. Quadrupling leaf size removes roughly two levels,
not three quarters of the construction work: the upper levels still process
the catalogue. Coordinate conversion and storage remain unchanged. A large
reduction in node count therefore does not imply the same reduction in
build time or total memory.

**During search**, larger leaves reduce traversal overhead but leave more
point comparisons after a region survives pruning. Our complete cross join
compares pairs of trees. A surviving pair of leaves containing `a` and `b`
points can require `a * b` distance tests, even if almost none are within
the radius. This is particularly relevant to small-radius matching. The
square applies to one leaf pair, not to the overall runtime: larger leaves
also change how many leaf pairs are visited. Tiny leaves avoid some distance
work but can lose more time traversing a much larger tree.

In our 200k-row-per-catalogue full-sky experiment with both switches enabled,
changing leaf size from 16 to 64 reduced preparation time by about 14%, but
increased join time by about 98%; preparation plus join took about 48%
longer. Preparation includes coordinate conversion, while join time includes
pair sorting and separation conversion. Leaf size 8 gave slightly faster
patch queries but essentially the same preparation-plus-join time as 16.
See the [leaf-size measurements](../notes/scipy-tree-tuning.md#leaf-size-in-isolation)
for timings and limitations.

Leaf size is worth tuning, especially when current settings are poorly
matched to the workload or when node memory is significant. However, this
sweep found no convincing large gain from changing our default of 16 while
holding the other switches fixed. Select it using construction plus the
actual self-searches and cross joins. A build-only or query-only optimum
need not minimise a complete match, and the optimum for nearest-neighbour
queries need not suit complete radius joins.

### Scope of the configuration

The same optional argument is accepted by `crossmatch`, `build_edges`,
`build_edges_to_directory`, `match_hub_and_spoke`, `SkyPositionTree`,
`build_edges_by_band` and `prepare_band_build`. It applies to main trees and, by
default, temporary query-chunk trees. A band
plan saves the configuration so separately launched `build_band` workers
use the same settings. The temporary plan is removed by the boundary sweep.
Saved `SkyPositionTree` objects retain their configuration, including when
loaded trees subsequently create query chunks. Tree files saved before this
option existed load with the original defaults. With `build_edges_from_trees`
or `build_edges_from_trees_to_directory`, configure each tree at construction;
these functions use the existing trees without rebuilding them.
Construction settings do not enter scientific result metadata.

### Separate settings for temporary trees

The same construction entry points also accept
`chunk_tree_config: KDTreeConfig | None = None`. By default, temporary source
chunk trees inherit `tree_config`. Supply an override when their short lifetime
makes a different build/query tradeoff worthwhile:

```python
edges = build_edges(
    coordinates,
    radius_arcsec=1.0,
    dedupe_radius_arcsec=0.1,
    workers=4,
    tree_config=KDTreeConfig(),
    chunk_tree_config=KDTreeConfig(compact_nodes=False, balanced_tree=False),
)
```

The override affects only temporary source trees in complete-radius chunked
joins. The shared target tree, self-searches and nearest-k queries use the
main tree. If the query is a single full-length chunk, the existing main tree
is reused and the override has no effect. `workers=4` does not guarantee four
chunks for small inputs; streamed builds can set `chunk_rows` explicitly.

Saved trees retain both effective configurations. Band plans record the
optional override for separate workers; region trees remain main trees within
their region. Prebuilt-tree callers set the override when constructing their
`SkyPositionTree` objects. Omitting it preserves previous behaviour.

This is an optional performance control, not a recommendation to disable
compaction or balancing globally. Measure the complete join at representative
sizes, densities and chunk sizes. Row chunks can span the whole footprint;
they are not necessarily small spatial regions.

Coordinate copying remains disabled because trees own their XYZ buffers.
SciPy's `boxsize` describes Cartesian periodicity, not spherical geometry,
so it is not exposed. Query approximation and alternative distance metrics
would change our completeness or distance contract and are not construction
tuning options.

## Rows and ordering

All matchers return ordinary `pyarrow.Table` objects. `<survey>/row_index`
columns contain int64 input positions; null means absent membership. They are
meaningful only with the exact corresponding input order. Dedupe keeps the
lowest input row, not the lowest caller ID.

Spatial entities are ordered by their first present survey in input survey
order, then that survey's row. UID joins follow anchor order and append unseen
outer-join keys in remaining source/input order. Hub-and-spoke follows anchor
order. UID and hub-and-spoke results also contain a consecutive `entity_id`;
it is not a persistent identifier across independently rebuilt inputs.

`rows_to_ids` preserves Arrow types, null membership and schema metadata.
Each ID column is named `<survey>/id` unless `id_columns` gives another whole
column name (`{"s": "s/objid"}` writes column `s/objid`). It does not validate
caller IDs for uniqueness or scientific meaning. Supply one
ID per original input row in the same order. A saved row index alone cannot
identify a reordered catalogue: retain the source revision and row-order
provenance alongside it, or map to your own persistent IDs.

`ids_to_rows` is the inverse: it turns a match table's ID columns back into
row positions, given the same per-row IDs, which must then be unique and
non-null. It takes the same `id_columns`, so one mapping converts both ways
and match tables built elsewhere, with columns such as `key`, can be read; an
ID missing from the lookup raises instead of becoming null.

## Saved files

Index tables carry their matching settings, dedupe outcomes and summary in
Arrow schema metadata, which Parquet preserves. Saved edge `metadata.json`,
band `layout.json` and `band-build.json` hold the settings their readers need.

Saved files carry no format or package version, and readers do not check one.
A release that changes a saved layout says so in the changelog; rebuild the
files with that release rather than reading older ones.
