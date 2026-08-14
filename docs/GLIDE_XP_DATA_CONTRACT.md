# Glide XP / SEA supervision contract

Status: engineering contract implemented as `glide-xp-v1`; no full PDBbind XP
package has been exported or used for training yet.

## 1. Scientific boundary

This dataset must preserve three different evidence layers instead of merging
them into one apparent "interaction energy" table:

1. PDBbind supplies a native co-crystal pose and affinity metadata.
2. Glide supplies a pose-level GScore, additive ScoreTerms, descriptors and
   visualization data. Official `ScoreTerms` add up to the total GlideScore;
   that does not make the total score an atom-pair energy decomposition.
3. Desmond/SEA supplies frame-wise detected protein-ligand contacts, atom
   identities and geometry. These are interaction events, not Glide energy
   terms.

The official API supports frame-wise distances, angles and protein-ligand
interaction analyzers, including hydrogen bonds, salt bridges, pi interactions,
metals and water bridges. See the official
[Glide ScoreInfo/ScoreTerms API](https://learn.schrodinger.com/public/python_api/2026-2/api/schrodinger.glide.html)
and [Desmond analysis API](https://learn.schrodinger.com/public/python_api/2025-4/api/schrodinger.application.desmond.packages.analysis.html).

Consequences:

- `gscore` is always pose-scoped.
- An XP term is only atom/residue scoped if the source actually reports that
  attribution and the export records its source and scope.
- Missing geometry is `null`, never zero.
- `delta_gscore = child_gscore - parent_gscore`; a negative delta is better.
- MoLego's `xp_utility = -local_score_attribution`; a positive utility is more
  favorable. This transformation is only applied to explicit local
  attributions, never to the whole-pose GScore.

## 2. Package layout

```text
glide_xp_package/
  manifest.json
  complexes.parquet
  receptor_frames.parquet
  receptor_atoms.parquet
  ligand_states.parquet
  poses.parquet
  ligand_atoms.parquet
  xp_terms.parquet
  interaction_events.parquet
  opportunity_candidates.parquet     # optional
  frame_interaction_counts.parquet   # optional
  fragment_actions.parquet           # optional Stage 2 labels
```

The executable source of truth for all required columns is:

```bash
python scripts/export_glide_xp.py schema --output results/local_dev/glide_xp_schema.json
```

Stable IDs, not row numbers, join tables. Recommended examples are
`pdbbind:1abc`, `pdbbind:1abc:crystal`,
`pdbbind:1abc:crystal:native`, `A:ASP:42::OD1` and `map:7`.
Atom-map identities must survive parent/child fragment actions.
The manifest fixes coordinates to Angstrom, time to ps, direction to
`SITE_TO_SUPPORTING_PROTEIN`, action score deltas to `CHILD_MINUS_PARENT`, and
local utility to `NEGATIVE_LOCAL_SCORE_ATTRIBUTION`. It also records separate
protein-preparation, ligand-preparation, interaction-detector and XP protocol
IDs; changing any of those creates a new dataset version.

### Core tables

| Table | One row means | Essential use |
|---|---|---|
| `complexes` | one PDBbind complex/split | leakage-safe join |
| `receptor_frames` | one crystal or MD receptor conformation | exact coordinate frame |
| `receptor_atoms` | one protein atom in one frame | residue/atom location and role |
| `ligand_states` | one protonation/tautomer/stereo state | prevents state mixing |
| `poses` | one ligand pose in one receptor frame | GScore and pose provenance |
| `ligand_atoms` | one mapped ligand atom in one pose | Stage1 current-fragment features |
| `xp_terms` | one score term/descriptor | pose score decomposition or explicit attribution |
| `interaction_events` | one detected interaction instance | family, atoms, distance, direction and geometry |

`PoseMode` has three explicit meanings:

- `NATIVE_SCORE_IN_PLACE`: score the crystal pose without redocking; rank 0.
- `TRAJECTORY_SCORE_IN_PLACE`: score the ligand in an MD frame; rank 0.
- `XP_REDOCK`: an independently redocked pose; ranks start at 1.

An MD `receptor_frame` carries `trajectory_id`, `frame_index` and `time_ps`.
These fields are null for a crystal frame. Pose rank never substitutes for MD
frame index.

### Interaction events

Every event retains:

- `interaction_family`, subtype and favorable/penalty semantics;
- stable protein, ligand and optional mediator atom keys;
- protein residue and donor/acceptor roles;
- ligand-side chemical role required at the site;
- site coordinate and non-zero direction vector;
- distance/angle/centroid/plane/lateral geometry where applicable;
- detector, confidence and quality flags;
- references to related XP terms;
- optional attribution value plus explicit source, scope and units.

The current family vocabulary is direct hydrogen bond, salt bridge,
hydrophobic packing, pi stacking, cation-pi, metal coordination, halogen bond,
water bridge, steric clash and polar-exposure penalty.

`frame_interaction_counts` records one `(pose, family)` count even when the
count is zero. It supplies auditable category-level negatives and trajectory
QC; it is not a spatial negative by itself. Spatial unsatisfied/blocked labels
belong in `opportunity_candidates`.

### Fragment actions

One row is a complete parent-to-child graph action. It contains the attachment
maps, target opportunity IDs, formed child-event IDs, lost parent-event IDs,
explicit `[parent_event_id, child_event_id]` pairs for preserved interactions,
hard chemical/geometric validity, rejection codes, rank and the parent/child
GScore delta. Parent and child must both be retained as poses.

This table is Stage2 supervision. Stage1 evaluates interaction state for a
positioned fragment; Stage2 compares the parent and child states and learns
which executable action to choose. A pose-level action delta is not copied onto
each local Stage1 query.

## 3. Mapping the existing HSD17B13 workbook

The workbook
`data/contact/HSD17B13_interaction_residue_atom_dataset_20260811.xlsx` was
inspected read-only. Its README correctly states that residue-level labels come
from SEA trajectory analysis and that the Glide XP CSV contains aggregate XP
terms rather than a residue interaction list.

| Workbook sheet | Contract destination | Required additions |
|---|---|---|
| `Ligand_States` | `ligand_states`, `poses`, pose-level XP terms | atom maps, receptor frame IDs, full pose coordinates |
| `Molecule_Metadata` | manifest/trajectory QC | stable complex and trajectory IDs |
| `Interaction_Events` | `interaction_events` | stable protein/ligand atom keys, site XYZ, direction, complete role and mediator fields |
| `Frame_Interaction_Counts` | `frame_interaction_counts` | map names to the controlled family vocabulary |
| `Interaction_Pairs` | derived QC summary | do not replace frame-level source events |
| category/residue summaries | derived QC reports | never use as the only training source |

The workbook contains 228,158 event rows and 351,036 frame-family count rows
excluding headers. It is useful evidence for the schema, but it is one-target
trajectory dataset and must not determine PDBbind-wide thresholds by itself.

## 4. MoLego consumption

`GlideXPSupervisedDataset` overlays a validated native score-in-place package
on the existing immutable processed PDBbind shards:

- explicit events supervise cavity interaction family and required ligand role;
- site vectors supervise direction;
- available distance, angle cosine and lateral offset are independently masked;
- explicit local Glide-score attribution supervises XP utility with uncertainty;
- native ligand atom roles and coordinates supervise current-fragment
  satisfaction/blocked state;
- missing labels remain masked instead of being converted to zeros.

The baseline PDBbind geometry labels also produce weak family labels. Existing
EXP-010 shards have ligand coordinates but not ligand chemical-role features;
therefore fragment-state loss is masked for those legacy rows. A validated XP
package supplies the missing ligand atom features without rewriting the shards.

Enable an XP package only through configuration:

```yaml
data:
  glide_xp_package: data/processed/pdbbind_glide_xp_v1
  glide_xp_mapping_radius_A: 1.25
  glide_xp_require_coverage: true
```

The Stage1 checkpoint records which supervision capabilities were actually
seen. An output head existing in code is not evidence that it was trained or
calibrated.

## 5. Export and validation workflow

The repository intentionally does not pretend that ordinary Python can parse
licensed MAEGZ/Pose Viewer internals. In the matching Schrödinger environment,
an extractor should emit `manifest.json` plus one `<table>.jsonl` file per
table and preserve raw MAEGZ/CMS/trajectory evidence. Then run:

```bash
python scripts/export_glide_xp.py pack \
  --manifest export/manifest.json \
  --records-dir export/jsonl \
  --output-dir data/processed/pdbbind_glide_xp_v1

python scripts/export_glide_xp.py validate \
  --package-dir data/processed/pdbbind_glide_xp_v1
```

Parquet packing requires a pandas Parquet engine such as `pyarrow`; it is not
added to the CUDA training environment automatically. The validator rejects
dangling atoms/events/opportunities, invalid frame/rank semantics, inconsistent
additive score terms, inconsistent action deltas and pose-level GScore
masquerading as a pair attribution.

Full-PDBbind Glide SP is not a prerequisite. A cost-controlled order is:

1. native crystal pose score-in-place plus contact/geometry extraction;
2. a stratified pilot to measure preparation/scoring failure and coverage;
3. optional XP redocking top-K for pose augmentation/decoys;
4. optional selected MD frames, not every frame by default;
5. parent/child fragment counterfactuals for Stage2 after the action policy and
   sampling budget are approved.

Any full export, data smoke or training remains a separately registered EXP.
