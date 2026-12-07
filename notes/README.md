# Development notes

Design proposals, implementation decisions, experiments and historical records.
These notes may describe older interfaces or ideas that were never implemented;
use the [documentation](../docs/README.md) for supported behavior.

## Designs

- [Temporary-tree configuration](design/chunk-tree-configuration.md): optional
  chunk-tree settings reserved for a separate future PR, with local evidence.
- [Banded edge builds](design/banded-edge-builds.md): design and alternatives for
  the implemented larger-than-memory spatial workflow.
- [Grouped UID/spatial matching](design/grouped-uid-spatial-matching.md): deferred
  proposal for matching representative objects across UID groups.

## Implementation and experiments

- [Spatial-search decision summary](spatial-search-summary.md): current
  close-out decision to retain SciPy, scale caveats and archived evidence.
- [Local backend trials](spatial-backend-trials.md): reproducible pynanoflann
  and HTM experiments, archived wrapper patches, correctness findings and raw results.
- [Sphere-specific backend trials](sphere-backend-trials.md): native S2 and
  HEALPix prototypes, haversine BallTree, and a small DESI DR1/Legacy DR9 sample.
- [Experiment archive and measurements](experiments/README.md): frozen code
  branch, reproduction/version boundaries and raw evidence retained on main.
- [SciPy tree tuning](scipy-tree-tuning.md): measured construction-setting
  tradeoffs for synthetic in-memory two-catalogue joins and default rationale.
- [Spatial search alternatives](spatial-search-alternatives.md): spherical
  indexes, KD-tree implementations and fixed-radius algorithms to compare
  against the retained SciPy baseline.
- [UID implementation decisions](uid-matching-implementation.md): algorithm and
  dependency choices, including comparisons with other join implementations.

## History

- [Development provenance](provenance.md): origins and extraction of the code.
- [Hub-and-spoke history](hub-and-spoke-history.md): original interface, migration
  and implementation validation.
