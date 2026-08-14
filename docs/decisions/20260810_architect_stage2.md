# ADR: Architect as the TamGen-initialized Stage-2 planner

- Date: 2026-08-10
- Status: Accepted for engineering integration; scientific validation pending
- Evidence: EXP-007 and EXP-013

## Context

Stage 2 needs to consume frozen Stage-1 pocket memory, emit multiple molecular graph-edit candidates, preserve branch-local history, and leave hard chemistry rejection to the shared RDKit execution/evaluation environment. The earlier `tamgen_ar` adapter established that all 240 official TamGen decoder-layer tensors can be mapped exactly, but its scalar previous-action interface and atom-number pseudo fragment labels did not provide a sound structured action contract.

FragGPT-Interface was inspected but was not vendored because a sufficiently clear redistributable model/license/weight path was not available. The official Microsoft TamGen code is MIT-licensed and its Zenodo artifacts were checksum-audited in EXP-007.

## Decision

The new model is named `Architect` (`stage2_model.name=architect`). It:

- initializes only the 12-layer TamGen decoder backbone from exact-shape official tensors and freezes it;
- learns a Stage1-memory adapter, operation/intent/fragment/bond/replacement heads, and candidate scoring layers;
- uses a versioned 100-token fragment vocabulary with PAD/BOS and a manifest SHA256;
- enumerates and RDKit-validates complete graph edits for attach, close ring, replace atom, shared-edge fuse, spiro, and terminate;
- records explicit parent and fragment fusion edges under protocol schema 1.1;
- generates top-K candidates once per branch and keeps branch ancestry in local `DesignState` metadata;
- stores Stage 1 plus an Architect delta checkpoint, not a duplicate of official TamGen backbone weights.

Model selection and transport selection are independent:

- `stage2_model.name`: `architect` or `legacy_ar`
- `planner_backend.name`: `local_ar` or `openai_compatible`

The old mixed `planner_backend.name=tamgen_ar` setting is migrated with a deprecation warning. Provider conversation IDs are never required for branching; API branches are reconstructed from local ancestry.

## Consequences

EXP-013 proves engineering feasibility on two real PDBbind pockets: 240/240 official tensors loaded, frozen hashes unchanged after one adapter/head update, all six operations replayed, multiple executable branches were serialized, and the delta checkpoint reloaded. Its supervision and Stage 1 model are deliberately untrained fixtures, so it provides no molecular-quality, affinity, activity, or generalization claim.

Production/scientific use still requires a trained Stage-1 checkpoint, researcher-approved trajectory labels, calibrated branch selection, held-out evaluation, and a separately registered EXP. The current candidate generator uses bounded RDKit enumeration; very large molecules may require profiling or more aggressive pre-masking.
