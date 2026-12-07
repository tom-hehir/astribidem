# Spatial search alternatives for spherical crossmatching

Status: research record, updated 2026-12-07. Retain SciPy's `cKDTree` as the
production backend. The evaluation covered alternative KD-tree implementations
and indexes exploiting the sphere. It is now closed: the measured gains do
not justify switching, and the largest intended scales remain untested.
Modifying SciPy's compiled builder was outside scope.

For the current decisions, start with the [concise summary](spatial-search-summary.md).
The [local backend trials](spatial-backend-trials.md) record the first
pynanoflann and HTM experiments, including changes beyond the originally
anticipated build-thread extension. The wider survey below remains useful
as a bibliography and record of the options considered.

The target is **CPU execution and spatial-only association**. GPU approaches
remain in the bibliography, outside the current evaluation shortlist.
Probabilistic source association is out of scope. Prefer wrapping tested
external search code when it preserves our public behaviour and reduces
maintenance; a novel algorithm alone is not a reason to build a new engine.

## What an external backend must replace

A backend need not implement astribidem's whole public API itself. The useful
boundary is candidate generation: complete radius pairs and reliable
distances, unique self-pairs for deduplication, plus the kernel's nearest-k
path. Astribidem can retain its deduplication rules, pair/entity policies,
UID combinations, row ordering and Arrow outputs. Existing `build_edges`
and `resolve` separate candidate generation from resolution already.

In particular, a nearest-only matcher cannot preserve ambiguity decisions
by returning just the best match. Nor is a fixed, generously chosen k a
guarantee of completeness. An adapter must also preserve coincident pairs,
inclusive cutoffs, original row identity, float64 accuracy, empty inputs and
bounded-memory chunked output. Native dual-tree/self-pair primitives are
performance advantages, not logical requirements: repeated complete radius
queries can provide the same candidate set, with `i < j` filtering for self
pairs. That conversion and its memory cost belong in the benchmark.

This distinction makes several existing tools technically usable without
making them attractive dependencies. Their storage/runtime conversion costs
and remaining wrapper code must be counted alongside search throughput.

## The workload and baseline

Astribidem needs complete radius joins between catalogues and unique
self-pairs for deduplication, as well as occasional nearest-neighbour
queries. A fast nearest-neighbour benchmark alone does not establish a good
replacement for the full edge build. Missing a neighbour can change an
ambiguous component into an apparently clean match.

The [current kernel](https://github.com/tom-hehir/astribidem/blob/52dc5f33d92fa58f36fa62de17a0b4fe8e44e1d5/src/astribidem/kernel.py) builds a SciPy `cKDTree`
over float64 Cartesian unit vectors and uses `query_pairs` and
`sparse_distance_matrix` for complete pair searches. For angular separation
`theta` in `[0, pi]`, the chord distance is exactly
`||u - v|| = 2 sin(theta / 2)`. Its monotonicity preserves both neighbour
ordering and radius membership. This already solves the spherical metric
problem without a tangent-plane or small-angle approximation.

An intrinsically spherical index can nevertheless improve the partitioning,
memory layout, construction or traversal. Three stored coordinates do not
make the catalogue a general three-dimensional distribution: the KD-tree
partitions points lying on a two-dimensional surface. Merely switching to
two coordinate columns does not guarantee a speedup, and ordinary Euclidean
distance in RA/Dec is incorrect across wrap-around and near the poles.

Historical comparisons matter:

- Tom previously compared SciPy and scikit-learn and preferred SciPy. This
  is historical context, not a current timed comparison.
- [Development provenance](provenance.md#kernel-choice) records that the
  SciPy dual-tree join beat the C HEALPix `smatch` engine by about ten times
  at production density in August 2026. It also records small-separation
  numerical and dependency advantages. This result concerns that engine
  and workload, not every possible HEALPix-based algorithm.

`KDTreeConfig` now exposes SciPy's `leafsize`, `compact_nodes` and
`balanced_tree` throughout the spatial build paths, with the existing
defaults `16`, `True`, `True`; see the
[API guide](../docs/api-and-compatibility.md#tree-construction-settings).
Benchmark combinations against total build and query cost before changing
defaults or backends. Preserve float64 coordinates and complete exact
searches throughout. Local alternative-backend measurements are now recorded
in the [December 7 trials](spatial-backend-trials.md).
The [SciPy tuning experiment](scipy-tree-tuning.md) evaluates the current
backend on synthetic two-catalogue joins. It retains the general defaults
and documents faster configurations for particular footprints, including
a counterexample to unconditionally disabling balancing.

## Why the mathematical approaches differ

All these exact methods avoid testing every possible point pair by cheaply
rejecting regions that cannot contain a match. Their main differences are
how they form those regions, how tightly they bound candidate distances,
and whether they traverse one query point or groups of points at a time.

| Approach | Why it could help | Tradeoff and implementation position |
| --- | --- | --- |
| XYZ KD-tree | Data-dependent subdivisions adapt to where sources lie; Cartesian box bounds and distances are cheap. SciPy's dual-tree join rejects whole groups of point pairs together. | Recursive partitioning costs build time. Other libraries may build faster but lose on repeated point queries or result conversion. SciPy is the established baseline. |
| S2 / spherical quadtrees | Predetermined spherical cells, hierarchical integer keys and spatial ordering; query caps can be bounded directly on the sphere. | Indexing and sorting still cost time. S2 is a substantial C++ geometry library, but its Python point-search coverage needs work; geometry primitives alone are not a fast catalogue join. |
| HTM | The same hierarchical pruning idea using spherical triangles. It avoids fitting partitions to each input catalogue and has existing astronomical cone-search implementations. | Triangle coverage, depth and candidate enumeration determine performance. `esutil.htm` already exposes complete matching, whereas `lsst.sphgeom` and `pynyhtm` mainly supply building blocks. |
| HEALPix cell joins | Equal-area hierarchical pixels; independent key assignment and grouping lend themselves to parallel work and repeated joins. Particularly natural for already pixel-organised data. | Equal area does not balance source counts. Resolution trades candidate comparisons against boundary/lookup work; complete overlap coverage is essential. Geometry libraries are mature, but a fast complete join still needs an implementation. |
| Metric ball trees | Triangle-inequality bounds exclude balls without depending on Cartesian coordinates. A haversine BallTree is a ready-made Python comparator. | Generic metric flexibility is unnecessary for a sphere that already has an exact cheap XYZ reduction. Bounds can overlap, and spherical metric evaluation can cost more. Benchmark rather than infer an advantage from two input columns. |
| Zones / sorted range joins | For known radii, declination bands and RA intervals turn matching into ordered scans with an exact final predicate. Potentially low build overhead and good batch locality. | Polar and wrap-around coverage must be correct; arbitrary nearest-k searches need more machinery. AXS supplies a distributed implementation, with Spark as an architectural dependency. |
| Sparse fixed-cutoff cell lists | Simple integer cell assignment and local comparisons can avoid recursive construction; hashing occupied cells can take expected linear time. | Density variation and multiple radii complicate tuning. This would currently involve more custom matching code, so it is an algorithm experiment rather than the first dependency choice. |
| Spherical Voronoi / Delaunay | Nearest-source regions explicitly solve the geometric nearest-neighbour problem for a static catalogue. | Complete radius joins need additional search machinery. SciPy provides geometry construction rather than a ready-made high-throughput matching engine. Low priority for our main workload. |

S2, HTM and HEALPix are closely related choices of spherical partition, not
three fundamentally different notions of distance. Original positions and
the final distance predicate determine accuracy. There is no established
winner here: the available join implementation, data layout, density and
index reuse may matter more than the cell shape.

## Structures specialised for the sphere

### Spherical quadtrees and S2

This is the most direct sphere-specific counterpart to the spatial hierarchy
of a KD-tree. [S2](https://s2geometry.io/devguide/s2cell_hierarchy.html) maps
six cube faces onto the sphere and recursively subdivides each into four
cells. Hierarchical cell IDs follow a Hilbert ordering. The geometry is
predetermined, rather than chosen by repeatedly finding data medians.

`S2PointIndex` and
[`S2ClosestPointQuery`](https://github.com/google/s2geometry/blob/master/src/s2/s2closest_point_query.h)
use this organisation for nearest-point and bounded-distance searches.
The query interface supports inclusive and conservative distance limits;
the latter admits extra candidates to account for distance error before a
final exact comparison. It is not limited to returning a fixed number of
neighbours. S2 itself uses chord-angle representations, so sphere-specific
indexing does not require evaluating inverse trigonometric functions for
every comparison.

Potential advantages over our baseline are the two-dimensional cell
hierarchy, spatial ordering and sphere-aware pruning. These are reasons to
benchmark it, not evidence that it is faster for our joins. Index insertion,
ordering and candidate enumeration still have costs.

[`pys2index`](https://pypi.org/project/pys2index/) provides a Python/NumPy
wrapper. Its released 0.1.5 binding exposes a single-nearest-neighbour
`query`, not the complete radius-query options of the C++ library. Thus an
existing Python interface exists, but does not yet establish a usable
replacement for our all-pairs path. First investigate binding coverage,
coordinate retention, precision and packaging; benchmark a complete radius
adapter only if those requirements can be met.

Source inspection of the current
[`pys2index` implementation](https://github.com/benbovy/pys2index/blob/main/include/pys2index/s2pointindex.hpp)
reveals that construction converts each input coordinate to an `S2CellId`,
then inserts `cell_id.ToPoint()`: the cell centre, rather than the original
position. Its pickle representation also stores only cell IDs. An adapter
for astribidem should insert the original float64 unit vector and preserve
it on serialization. Postfiltering original positions alone cannot recover
candidates already missed by searching displaced positions. This is a
wrapper choice, not a limitation of S2's point index.

S2 is a strong first choice for a general C++ spherical quadtree library,
but it is not the only implementation of this family. Rubin's
[`lsst.sphgeom`](https://github.com/lsst/sphgeom) provides `Q3cPixelization`
and `Mq3cPixelization`, with Python bindings, for cell IDs and region
coverage. A point store and matching engine would still be needed.
[`QLSC`](https://github.com/demitri/qlsc) offers Python quadrilateralized
spherical cube indexing and radial queries with in-memory or persistent
storage. [`Q3C`](https://github.com/segasai/q3c) provides spherical indexing
and joins in PostgreSQL. These are credible alternatives at different
integration levels; none has been benchmarked here against SciPy.

#### Scope of an S2 Python extension

The official S2
[`SWIG interface`](https://github.com/google/s2geometry/blob/master/src/python/s2_common.i)
does not currently bind `S2PointIndex`/`S2ClosestPointQuery`. Extending the
small pybind11-based `pys2index`, or writing a narrow NumPy-facing pybind11
adapter, is the more direct experiment. The C++ query algorithm already
exists; the work is exposing and adapting it:

- Preserve original float64 coordinates, optionally accepting our existing
  XYZ arrays directly; update serialization if supported.
- Expose nearest-k and complete radius searches using `FindClosestPoints`,
  a distance bound and no result-count cap for complete searches. Use
  conservative candidates and the agreed final chord-distance predicate
  to preserve boundary semantics.
- Batch queries in C++ and return flat NumPy index/distance arrays, with
  offsets or explicit source indices. Chunk the queries to bound result
  memory; avoid one Python call per source.
- Adapt unique self-pairs (`i < j`), coincident objects, empty results,
  deterministic ordering and existing chunked edge consumers.
- Retain GIL release, which the current wrapper already uses. For parallel
  query batches, use separate query objects over an immutable shared index
  and validate concurrency against the selected S2 version.
- Test against brute force and SciPy on tiny separations, boundaries, poles,
  wrap-around, duplicate coordinates and crowded fields; measure build,
  query, output conversion and peak memory separately.

Rough engineering estimate for an experienced C++/Python developer: **2–4
working days** for a locally built correctness/benchmark prototype; **1–3
weeks total** for a tested, chunked astribidem backend with query threading.
Portable binary wheels and release CI could add **1–2 weeks**, depending on
platforms and dependency/toolchain compatibility. These are planning
estimates, not measurements or commitments; upstream review time is excluded.
The current [build](https://github.com/benbovy/pys2index/blob/main/CMakeLists.txt)
requires S2, pybind11, xtensor and xtensor-python.

This estimate covers repeated point-to-index queries, not a new dual-tree
join. A C++ batch loop is not automatically equivalent in performance to
SciPy's dual-tree pair traversal. Nor does it deliver parallel construction:
the current wrapper inserts points serially, and
[`S2PointIndex`](https://github.com/google/s2geometry/blob/master/src/s2/s2point_index.h)
stores them in a B-tree multimap. Faster or parallel index construction is a
separate question to benchmark and, if necessary, design.

### Hierarchical Triangular Mesh

[HTM](https://arxiv.org/abs/cs/0701164) recursively subdivides spherical
triangles. A cone query traverses or covers triangles that could intersect
the search cap and then tests the original point positions. This is a
spherical spatial index, not a Cartesian tree with a different metric.

[`esutil.htm.Matcher`](https://github.com/esheldon/esutil/blob/master/esutil/htm/htm.py)
already offers Python catalogue matching, including variable radii and
`maxmatch=0` for all matches. The default is one match, which must be
overridden. This makes HTM a concrete candidate for an early comparison.
Check its small-angle arithmetic, inclusive boundary behaviour, memory use
and pair throughput before considering adoption.

Follow-up on 2026-12-07: the released matcher showed small-angle cutoff and
distance errors in local probes. Padded candidate queries plus XYZ filtering
passed the empirical checks, but were substantially slower than SciPy at
both tested HTM depths. Deprioritise this implementation; see the
[trial details](spatial-backend-trials.md), including the unproven padding bound.

`esutil` is a convenient ready-made Python matcher, not the definitive HTM
implementation. Other candidates include:

- [`lsst.sphgeom`](https://github.com/lsst/sphgeom): Rubin/LSST C++ spherical
  geometry with pybind11 bindings and `HtmPixelization`. A strong foundation
  for cell IDs, cap coverage and region predicates; it does not itself
  provide the catalogue radius-join interface we need.
- [`pynyhtm`](https://pypi.org/project/pynyhtm/): Cython bindings to
  `libtinyhtm`, useful for HTM geometry/indexing primitives. Evaluate its API
  coverage before treating it as a complete matcher replacement.
- [`catsHTM`](https://github.com/maayane/catsHTM): Python cone-search and
  crossmatching tools built around HTM-organised HDF5 catalogues. Relevant
  to persistent large-catalogue workflows; a larger architectural change
  than replacing our in-memory tree.

The immediate comparison is therefore `esutil` for an existing matcher,
and `sphgeom` for building a more customised spherical index. This is an
integration assessment, not a performance ranking.

### HEALPix and cell joins

HEALPix is a hierarchical, equal-area pixelisation of the sphere. It is a
partitioning scheme; constructing a point index and choosing a search or
join algorithm are additional decisions.

There is no geometric reason to exclude HEALPix from an exact matcher.
Pixel size controls candidate selection and workload, not positional
precision, provided original float64 positions are retained and final
distances are computed from them. In its NESTED ordering, HEALPix is itself
a hierarchy with four children per pixel. It belongs alongside S2 and HTM
in the sphere-specific shortlist, rather than only being a storage format.

Its predetermined geometry permits independent point-to-pixel assignment
and grouping by integer keys, avoiding data-dependent median splits.
This makes parallel construction of a cell index plausible, but neither
grouping nor a complete parallel matcher comes automatically from calling
a pixelisation library. Coarse pixels produce excess candidate pairs;
fine pixels increase lookup and boundary-coverage work. Equal area also
does not imply equal source populations. Adaptive subdivision or local
trees can help dense regions. Use sparse occupied-cell storage at fine
resolutions rather than allocating arrays for the entire sky.

A possible join groups points by pixel ID, enumerates potentially matching
pixel pairs, and filters their point pairs using the existing float64 chord
test. Work could be batched by occupied pixel, avoiding a Python cone-search
call per source. Hierarchical refinement could reduce comparisons in dense
regions. These are proposed implementations to compare with the historical
`smatch` result.

Completeness requires overlapping pixels, not just pixels whose centres
are inside the search cone. Both
[`healpy.query_disc(inclusive=True)`](https://healpy.readthedocs.io/en/latest/generated/healpy.query_disc.html)
and
[`astropy_healpix.HEALPix.cone_search_lonlat`](https://docs.astropy.org/projects/astropy-healpix/en/latest/api/astropy_healpix.HEALPix.html#astropy_healpix.HEALPix.cone_search_lonlat)
provide overlap queries. Neither matching only equal pixel IDs nor always
checking a fixed eight neighbours is sufficient without a coverage argument
for the chosen resolution and radius. Pixel IDs select candidates; they
must not replace original coordinates in the final distance calculation.

Useful implementations and reference matchers include:

- [`cdshealpix`](https://cds-astro.github.io/cds-healpix-python/api.html):
  Python bindings to the CDS Rust library. Coordinate hashing supports a
  thread-count parameter; cone coverage returns cells, not catalogue row
  matches. A batched point-store/join layer remains necessary.
- [`smatch`](https://github.com/esheldon/smatch): an existing Python/C
  HEALPix matcher with `maxmatch=0` for complete matches. This is the engine
  in our historical comparison, not a proxy for every HEALPix design.
- [TOPCAT/STILTS](https://www.star.bris.ac.uk/mbt/topcat/sun253/matchCriteria.html):
  a mature Java sky matcher using HEALPix, useful as an external reference.
  Its author's [performance report](https://www.star.bristol.ac.uk/mbt/papers/adassXXXII-P28.pdf)
  describes benefits from the CDS HEALPix library, hash tables and other
  implementation improvements. These do not predict performance against
  our SciPy baseline.
- [CDS X-Match](https://www.aspbooks.org/a/volumes/article_details/?paper_id=34671):
  its published architecture combines HEALPix, specialised KD-trees and a
  dedicated on-disk format. HEALPix and local trees are complementary here.
- [H3C](https://cdsarc.cds.unistra.fr/h3c/install.html): a PostgreSQL
  HEALPix index with cone-query and catalogue-join functions, analogous in
  deployment role to Q3C.

An initial in-memory HEALPix experiment should benchmark a sparse cell join
with conservative boundary coverage and the existing chord predicate. Do
not implement one Python cone-search call per catalogue row and assume
that measures the best achievable HEALPix throughput. Unbounded nearest-k
search additionally needs expansion or hierarchical pruning until no
unvisited region can contain a closer point.

### Spherical Voronoi and Delaunay structures

A spherical Voronoi diagram partitions the sphere into regions belonging
to the nearest catalogue point. With a suitable point-location structure,
a nearest-neighbour query becomes finding the containing region; the dual
Delaunay triangulation supports neighbourhood walks. This exploits the
spherical two-dimensional problem directly.

SciPy's
[`SphericalVoronoi`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.SphericalVoronoi.html)
constructs the geometry using a convex hull, but is not a ready-made fast
nearest-neighbour index. Its documentation reports empirical quadratic
construction scaling. A different construction and query implementation
would be needed for a serious large-catalogue comparison.

This family is especially relevant to a static catalogue receiving many
nearest-neighbour queries. For astribidem, additional range-search machinery
would be necessary: Delaunay adjacency alone is not the complete set of
pairs within an arbitrary radius. Coincident sources and other degeneracies
also need explicit handling.

### Ball trees with spherical distance

Scikit-learn's
[`BallTree`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.BallTree.html)
with the
[`haversine` metric](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.DistanceMetric.html)
is an existing Python option for spherical nearest-neighbour and radius
queries. Inputs are `[dec, ra]` in radians. It uses a generic metric-tree
algorithm, unlike the sphere-specific cell hierarchies above. It is useful
as a comparison, but fewer coordinate columns alone do not compensate
automatically for different distance and traversal costs.

## Other algorithms for our small fixed radii

### Zones and sorted range joins

The
[Zones algorithm](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/04/tr-2006-52.pdf)
was designed for spherical proximity queries and batch crossmatching.
Partition by declination, order points by RA within each zone, join only
relevant zones and RA intervals, then apply the exact distance predicate.
This can turn recursive searches into ordered scans and range joins.

Astribidem's [banded workflow](design/banded-edge-builds.md) already uses
the declination-margin idea, but still builds KD-trees within loaded
regions. Replacing the local search with a Zones-style join would be a
distinct experiment. It must handle RA wrap-around and polar caps. The
Zones paper explicitly corrects the simple `theta / cos(dec)` approximation;
it must not be used as an unqualified completeness bound.

This is attractive when radii are known and similar, especially when data
can already be read in spatial order. Widely differing radii and density
variation can erode its advantage.

### Sparse cell lists over unit vectors

Fixed-cutoff cell lists are another candidate, inspired by
[neighbour-list algorithms](https://docs.lammps.org/Developer_par_neigh.html)
used in particle simulations. They need no recursive tree construction.

A concrete prototype could reuse our XYZ vectors. Let `r` be the chord
cutoff and assign points to cubic cells of width `r`. In exact arithmetic,
points within distance `r` differ by at most one cell index on each axis,
so only the containing cell and its 26 neighbours need inspection. Retain
original coordinates and filter candidate pairs by chord distance. A real
implementation needs conservative treatment of floating-point cell-boundary
rounding.

Use a sparse hash or sorted occupied-cell keys, not a dense three-dimensional
array. The sphere occupies only a thin surface, and arcsecond-scale cells
make the surrounding empty volume enormous. Hash construction can take
expected linear time; sorting is another practical route. Search cost
depends on occupied-cell populations and candidate counts, and dense
clusters can still cause quadratic work. Multiple radii need an explicit
cell-size and stencil policy.

This is a fixed-radius optimisation rather than an intrinsically spherical
one. It is worth comparing with a spherical cell list because its candidate
coverage and distance calculation are particularly simple.

### Persistent spherical indexes and distributed layouts

[`Q3C`](https://github.com/segasai/q3c) is a PostgreSQL spherical index whose
`q3c_join` returns all pairs within a radius. It is relevant if catalogues
already live in a database and an index can be amortised across many jobs;
loading an array into a database solely for one match is a different cost.

HEALPix storage layouts and local search can also be combined. For example,
[`LSDB`](https://docs.lsdb.io/en/stable/reference/api/lsdb.Catalog.crossmatch.html)
aligns catalogue pixels and provides a KD-tree crossmatcher. This illustrates
a partitioning layer rather than eliminating KD-trees. Margin coverage and
complete-radius semantics must be checked: its documented default finds
k nearest neighbours. Changing the partition layout would also require
preserving astribidem's ownership and component-handover rules.

## Astronomy-specific algorithms and systems: wider bibliography

These are references for completeness, not a list of recommended replacement
dependencies. Several implement variants of the same few spatial ideas.
Published speedups involve different hardware, baselines, output semantics
and accuracy requirements; none is a measured speedup over astribidem.

| Name and source | Underlying method | Relevance or limitation |
| --- | --- | --- |
| [Zones](https://www.microsoft.com/en-us/research/wp-content/uploads/2006/04/tr-2006-52.pdf), Gray, Nieto-Santisteban & Szalay (2006); [AXS](https://arxiv.org/abs/1905.09034) (2019) | Declination bands and RA-ordered range joins; AXS extends Zones to distributed Spark execution. | A serious fixed-radius batch-join alternative; the geometry and ordering ideas do not require adopting Spark or SQL. |
| [SDSS `spherematch` / PyDL](https://pydl.readthedocs.io/en/latest/api/pydl.pydlutils.spheregroup.spherematch.html) | Spherical chunk assignment and local matching; a Python implementation of the SDSS utilities. | `maxmatch=0` returns all matches. Documentation explicitly says polar behaviour is not well tested. Useful historical comparator, with no established speed advantage here. |
| [C³](https://arxiv.org/abs/1611.04431), Riccio et al. (2017) | Python command-line matcher, sky-cell partitioning and multiprocessing; supports several matching-region shapes. | Concrete astronomy-specific software, but its grid geometry, full-sky edge cases and complete-pair throughput need inspection. |
| [zoneMatch / gridMatch](https://cse.hkust.edu.hk/catalac/papers/crossmatch_escience2013.pdf), Wang et al. (2013) | CPU/GPU declination-zone or two-dimensional RA/Dec-grid index probes. | Useful parallel cell-join designs. Their workload is repeated matching on a sky patch; do not assume the paper's simplifying assumptions cover poles and full-sky matching. |
| [STOMP](https://github.com/morriscb/astro-stomp) | Astronomy spherical pixelisation with `TreeMap`/`TreePixel` search structures; C++ and a Python wrapper. | A concrete sphere-oriented tree family worth tracking. The [TreeMap header](https://github.com/morriscb/astro-stomp/blob/master/stomp/stomp_tree_map.h) exposes nearest-k queries and angular pair counts. Verify row-pair enumeration, binding coverage and modern build compatibility; counting pairs is insufficient for our graph. |
| [3DT-CM](https://www.raa-journal.org/issues/all/2023/v23n10/202310/P020241029349196441523.pdf), Mu et al. (2023) | Unit-sphere XYZ embedding and a 3D KD-tree, with multithreaded construction and querying. | Same metric reduction as our kernel; the potentially useful contribution for us is the parallel implementation, not a different spherical distance structure. A supported Python interface has not been established here. |
| [HLC2](https://academic.oup.com/mnras/article/519/4/6381/6982913), Zhang et al. (2023) | HEALPix partitioning, boundary duplication and CPU/CUDA block matching. | The paper uses a small-angle distance approximation and discusses a completeness/performance tradeoff. This does not meet our exact complete-join requirement without further analysis or changes. [Source code](https://github.com/Melody888Evan/HLC2). |
| [Learned-index crossmatching](https://arxiv.org/abs/2504.10931), Lam et al. (2025) | HEALPix tiles with learned index models and search over transformed data. | A more recent research direction. Assess build/training amortisation, guaranteed complete range retrieval, available code and comparison against dual-tree joins before considering an experiment. |

Statistical association methods such as
[Nway](https://doi.org/10.1093/mnras/stx2651) and
[ARCHES probabilistic multi-catalogue matching](https://arxiv.org/abs/1609.00818)
answer the additional question of which candidates are likely to represent
the same source. They are worth tracking for scientific matching semantics,
but are explicitly outside astribidem's spatial-only scope. Nway's paper also
describes HEALPix hashing as a candidate-generation step, illustrating how
the two layers can be combined.

## Historical candidates recovered from ContrAst

On 2026-12-01, a search of ContrAst history recovered **GriSPy** and
**snnpy**, which Tom confirmed were likely the remembered tools. Tom recalls
neither being a strong candidate; retain them for completeness, without
promoting them into the benchmark shortlist on that basis.

In [ContrAst commit 0f6bcb32, 2025-07-22](https://github.com/PolymathicAI/ContrAst/blob/0f6bcb32090debe7afa10bed2154625a7c92a056/src/ContrAst/datasets/mmu/datapipe4.py#L396-L399),
the crossmatching function's comment says: "Other options include snnpy
(but the package is broken) or grispy." This records the assessment at the
time, not a verified claim about current package functionality.

- **[GriSPy](https://grispy.readthedocs.io/en/latest/)** (Grid Search in
  Python): regular-grid nearest-neighbour searches, including fixed-radius
  and shell queries, with Euclidean and spherical metrics. The
  [paper](https://arxiv.org/abs/1912.09585), by Chalela and six coauthors,
  appeared as a 2019 preprint and in *Astronomy and Computing* in 2021.
  This fits the astronomy-specific recollection.
- **[snnpy](https://pypi.org/project/snnpy/)**: implementation of SNN,
  a sorting-based exact fixed-radius Euclidean neighbour-search algorithm.
  The [2024 paper](https://doi.org/10.7717/peerj-cs.1929), *Fast and exact
  fixed-radius neighbor search based on sorting*, has two authors, Xinye
  Chen and Stefan Güttel. This fits the recent, few-author recollection;
  it is a general neighbour-search method rather than a sphere-specific
  astronomical index.

Follow-up source review on 2026-12-01 inspected the PyPI source distributions
of GriSPy **0.3.0** and snnpy **0.0.8**. Neither package was installed or
benchmarked. The findings below support retaining both as low-priority
references, while separating useful algorithmic ideas from implementation
fit:

- **GriSPy:** fixed-radius grid lookup is relevant to our workload and
  `bubble_neighbors` returns all neighbours. However, `_build_csr` in the
  [0.3.0 source](https://files.pythonhosted.org/packages/b2/32/3d5d78a75acf31d781f325bace333f2f1d88fcdbdd0b65f32c6fca798695/grispy-0.3.0.tar.gz)
  allocates offsets for all `N_cells ** dim` cells, including empty cells.
  At 1024 cells per axis in XYZ, the int64 offsets alone occupy about 8 GiB.
  This differs from a sparse occupied-cell index. Query gathering loops over
  centres and candidate cells in Python, and `n_jobs != 1` explicitly raises
  `NotImplementedError`. Its spherical distance functions also do not by
  themselves prove complete spherical pruning: candidate bounds use
  coordinate-wise `centre +/- radius`, which needs review for longitude
  convergence near the poles. Using XYZ avoids that coordinate issue but
  increases the full-grid memory burden. Prefer the sparse-cell-list idea
  over adopting this implementation without a compelling benchmark.
- **SNN:** centres the data, finds the first principal-component direction,
  sorts point projections onto it, then binary-searches the interval within
  the query radius before evaluating full Euclidean distances. This is a
  valid candidate bound in exact arithmetic, and fits our XYZ chord metric.
  However, on a broadly distributed sky it selects a spherical band rather
  than a small cap. For a uniform unit sphere, away from projection endpoints,
  a projection interval of width `2r` selects a fraction `r` of points,
  whereas a chord-radius cap selects `r**2 / 4`. This geometric calculation
  suggests weak selectivity for tiny radii; it is not a measured runtime
  result. Narrow or elongated footprints can behave differently.
- The [snnpy 0.0.8 source](https://files.pythonhosted.org/packages/7f/5a/3a95c549a23e557a7094c94f07d283abb5bc6bf2b4105ad58a700295b5a6/snnpy-0.0.8.tar.gz)
  computes squared distances as `||x||**2 + ||q||**2 - 2*x.dot(q)` after
  centring. Cancellation can degrade tiny separations, especially over
  broadly distributed unit vectors. Exact algorithmic search does not
  guarantee numerically reliable membership at our smallest cutoffs.
  Conservative filtering and stable coordinate-difference distances would
  need consideration. Its advertised sklearn comparisons do not establish
  superiority over SciPy's low-dimensional dual-tree catalogue joins.

Neither reviewed implementation supplies our full self-pair/dual-tree join
interface or establishes a ready-made parallel-construction improvement.
Their build costs might still be competitive on particular inputs, but
there is currently no evidence to prioritise integration over the existing
shortlist.

## KD-tree implementations to track

The attractions below are capabilities or project goals, not a performance
ranking for astribidem. Complete radius-pair enumeration, float64 behaviour
and end-to-end memory cost remain the adoption criteria.

| Implementation | Reason to track | Fit and next check |
| --- | --- | --- |
| [SciPy cKDTree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html) | Retained baseline; compiled self-pair and dual-tree joins. | Tune construction settings and measure reuse across survey joins. Construction has no workers option. |
| [pykdtree](https://github.com/storpipfugl/pykdtree) | Explicit focus on fast common low-dimensional, small-k workloads; OpenMP queries. | Its k-nearest interface does not directly supply our complete radius joins, and query threading does not parallelise construction. Useful nearest-neighbour benchmark. |
| [pynanoflann](https://pypi.org/project/pynanoflann/) / [nanoflann](https://github.com/jlblancoc/nanoflann) | Python access to a specialised compiled KD-tree, including radius queries; upstream nanoflann supports parallel single-tree builds. | Leading alternative after local trials, but needs more than thread exposure: double-precision radius arguments, avoiding duplicate construction and flat native pair output. Parallel prototype results are promising; serial results did not beat SciPy. |
| [cosmokdtree](https://github.com/oscarmonllor99/cosmokdtree) | Parallel single-tree construction, Python bindings and radius searches; astronomy-oriented. | Not shortlisted: Tom considers the padded radius-output allocation unsuitable for our workload. Retained as a reference. Its [paper](https://arxiv.org/html/2609.18316v1) also reports roughly twice SciPy's double-precision memory use in its tests. |
| [scikit-learn KDTree](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KDTree.html) | Established Python implementation with radius queries; useful comparison. | No parallel-build control in its constructor. Keep the historical SciPy preference separate from a fresh benchmark. |
| [CuPy KDTree](https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.spatial.KDTree.html) | GPU tree construction and queries through Python. | Needs suitable GPU hardware and transfer accounting. Its current [sparse-distance implementation](https://github.com/cupy/cupy/blob/main/cupyx/scipy/spatial/_kdtree.py) forms a dense distance matrix first; it is not SciPy's scalable sparse dual-tree join. |
| [torch_kdtree](https://github.com/Karbo123/torch_kdtree) | CUDA/PyTorch KD-tree; another GPU comparison. | Its advertised nearest-neighbour interface does not establish complete radius-pair support. Check float64, output representation and transfer costs. |
| [numba-kdtree](https://github.com/mortacious/numba-kdtree) | SciPy-derived tree usable inside Numba code, with radius queries. | Attractive if fusion with compiled postprocessing removes overhead; not evidence of a faster construction algorithm. Implements only a subset of SciPy's interface. |
| [libnabo / pynabo](https://github.com/norlab-ulaval/libnabo) | Low-dimensional k-NN focus and existing Python bindings. | Useful small-k comparator; verify complete radius support and current binding/build requirements before broader work. |
| [Pkd-tree](https://github.com/ucrparlay/Pkd-tree) / [PSI-Lib](https://github.com/ucrparlay/SpaceTreeLib) | Parallel construction, updates and queries; research into large-scale CPU spatial indexes. | Track PSI-Lib, the successor repository. C++ integration and Python exposure need assessment. Also contains other spatial-tree families worth comparing. |
| [CGAL Kd_tree](https://doc.cgal.org/latest/Spatial_searching/classCGAL_1_1Kd__tree.html) | Explicit `build<Parallel_tag>()` support and configurable tree policies. | The relevant capability is documented in C++; verify an appropriate Python binding and full pair-search path. Broader build/dependency cost may outweigh the benefit. |

CuPy's dense intermediate also illustrates why method names are insufficient:
adapters must preserve zero-distance pairs and distinguish them from absent
edges. A sparse matrix created from numerical zeros can lose that distinction.

### CPU shortlist: implementation findings

**Cosmokdtree is not currently suitable.** Tom excluded it from the shortlist
on 2026-12-06 because of its padded radius-output allocation. Review of its
[Python wrapper](https://github.com/oscarmonllor99/cosmokdtree/blob/main/src/cosmokdtree/kdtree.py),
[Fortran binding](https://github.com/oscarmonllor99/cosmokdtree/blob/main/src/cosmokdtree2py.f90)
and build instructions on 2026-12-06 found the core pieces: parallel
construction, batched k-NN and uncapped radius queries. The Python build
forces double precision and 64-bit integers; standalone Fortran defaults
must not be confused with those Python build flags.

However, the radius binding first allocates rectangular distance/index
outputs of shape `(number_of_queries, maximum_neighbours_in_batch)`, then
the Python wrapper returns sliced lists. One crowded query can therefore
inflate a whole batch's allocation. Chunking or a flat-array/offset binding
would be important. Tree pointers also require explicit lifetime management;
audit allocation/deallocation paths, including empty-query results. Unique
self-pair filtering, deterministic ordering and our chunk consumers need an
adapter. These observations are retained for completeness, rather than as
a proposal to integrate it.

**Pynanoflann needs a narrower extension than S2.** Source review of the
[0.10.0 release](https://pypi.org/project/pynanoflann/) confirms an existing
batched `radius_neighbors` interface. Its bundled nanoflann supports
`n_thread_build`, but the binding constructs `KDTreeSingleIndexAdaptorParams`
with only `leaf_max_size`, retaining one build thread. Exposing the build
thread count is a plausible small binding change; the complete-radius API
does not need inventing. Tom is open to maintaining our own fork of this
existing fork. Keep the initial patch narrow: expose and forward the build
thread count, retain the previous default, and test serial/parallel result
equivalence and lifetime/error handling. This need not wait for upstream
acceptance. Still validate cutoff semantics, output conversion, concurrency
and self-pair adaptation before treating it as interchangeable. No remote
fork has been created. A local patch and prototype were built and benchmarked
on 2026-12-07; they exposed additional wrapper precision, repeated-build and
output-conversion issues. The [complete trial record](spatial-backend-trials.md)
supersedes the earlier expectation that thread exposure alone might suffice.

**Pykdtree's limitation is the search interface.** Its emphasis on fast
low-dimensional small-k searches is attractive, but its public k-NN query
does not directly produce all neighbours within a radius. Adaptive repeated
k queries could recover all matches, at additional search/allocation cost;
that weakens the case for a simple, complete backend wrapper. Keep it as a
nearest-neighbour comparator or a candidate for a radius-interface extension.

## Can larger astronomy tools preserve our API?

The assessments below concern using these systems underneath astribidem.
None has been shown to replace our complete policy and output layer.

| Tool | Can it supply the spatial work? | Adoption assessment |
| --- | --- | --- |
| [TOPCAT / STILTS](https://www.star.bris.ac.uk/mbt/stilts/sun256/tmatch2.html) | STILTS explicitly supports all-match sky joins, so candidate generation is plausible. Preserve row IDs and separations, and adapt self joins. | A credible established comparator; use the command-line STILTS engine rather than the TOPCAT GUI. Java/process/table conversion adds overhead and deployment cost. Benchmark it if wrapping a larger engine might remove enough code. |
| [Q3C](https://github.com/segasai/q3c) / [H3C](https://cdsarc.cds.unistra.fr/h3c/index.html) | PostgreSQL spatial predicates/indexes can support complete candidate joins. Q3C uses cube indexing; H3C uses HEALPix. | Attractive for catalogues already in PostgreSQL with reusable indexes. Loading arbitrary arrays into a database per call is unlikely to simplify our current deployment. Verify each query's exact predicate and row/distance outputs. |
| [LSDB / HATS](https://docs.lsdb.io/en/stable/reference/api/lsdb.Catalog.crossmatch.html) | Spatial partitioning, margins and task execution are relevant. The documented built-in matcher returns k nearest neighbours, default one; that is insufficient for complete ambiguity graphs. A custom crossmatch algorithm is supported. | Potential replacement for part of our out-of-core infrastructure, not an automatic faster local search. A complete-radius plugin plus margin/ownership and component-resolution integration would still be necessary. |
| [AXS](https://arxiv.org/abs/1905.09034) | Distributed Zones-based catalogue joins are relevant to complete spatial candidate generation. | Worth considering if Spark becomes the execution platform. It is a larger platform change than a local Python search dependency; retention of all current policies still needs astribidem's layer. |
| [catsHTM](https://github.com/maayane/catsHTM) | Provides cone searches and catalogue crossmatching over its HTM-organised HDF5 catalogues. Complete pair-output semantics and callbacks need closer inspection before claiming compatibility. | Potentially useful for that persistent catalogue layout. For arbitrary in-memory coordinates, `esutil.htm` is a more direct HTM experiment. No evidence yet that catsHTM reduces our total code or conversion cost. |
| [CDS X-Match / astroquery](https://docs.astropy.org/projects/astroquery/en/latest/xmatch/xmatch.html) | A remote crossmatching service with a Python client, useful for service-supported catalogue workflows. | Does not supply an embedded local CPU engine. Service limits, transfers and remote execution prevent treating it as a general replacement for our local API. |

GriSPy, snnpy, PyDL, C³, STOMP and the research implementations remain
documented above. Their inclusion records relevant ideas, not demonstrated
API equivalence or speed. In particular, pair counts, nearest-only results,
approximate distances or undocumented Python coverage do not establish a
usable complete edge producer.

## Historical evaluation plan and evidence to retain

Update 2026-12-07: the [sphere-specific trials](sphere-backend-trials.md) now
exercise S2, HEALPix and haversine BallTree, including a bounded DESI DR1/Legacy
DR9 coordinate sample. S2 and a native HEALPix sparse index are competitive;
BallTree is slower. HEALPix's ordering/refinement settings materially affect
performance, and its matcher still lacks nearest-k. The [summary](spatial-search-summary.md)
records the decision to retain SciPy and close this evaluation. The sequence
below records the historical plan, including completed stages and conditional
follow-ups; it is not an ongoing benchmark or integration commitment:

1. Establish a tuned SciPy baseline and separate coordinate conversion,
   construction, pair traversal, distance output and sorting time.
2. Validate the local pynanoflann patch and SciPy chunk-tree experiment on
   real catalogues before preparing production changes. Cosmokdtree is
   outside the shortlist because of its radius-output memory layout.
3. If continuing sphere-specific experiments, prioritise S2's complete-radius
   Python path and a complete HEALPix cell join. `esutil.htm` was tested and
   deprioritised; retain the historical `smatch` result as a baseline for
   HEALPix implementation comparisons.
4. Consider a sparse cell-list or Zones prototype for the fixed-radius batch
   workload; compare both building from unsorted input and reusing an index.
   This is lower priority than reusing a suitable existing implementation.
5. Consider persistent database/distributed routes only if storage or
   deployment makes their setup costs worthwhile. Track PSI-Lib and
   spherical Voronoi/Delaunay as further research. Retain GPU references
   for completeness, outside the current CPU shortlist.

Record package versions and commits, hardware, precision, thread counts,
build flags, radius, density, input order, index reuse, peak memory and
emitted edge count. Include full-sky and small-footprint catalogues,
clustering, duplicates, empty inputs, RA wrap-around, polar caps and points
at or immediately around the cutoff. Compare complete pair sets against
the existing kernel and a brute-force oracle for small cases, then check
dedupe and resolved outputs.

Measure the whole operation, including ragged-result conversion, transfers
and deterministic pair sorting. Emitting `K` pairs already costs at least
proportional work in `K`; no index removes a genuinely large output.
Approximate or neighbour-capped searches cannot be the sole candidate
generator unless completeness is independently guaranteed.
