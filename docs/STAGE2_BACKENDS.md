# Stage 2 planner backends

## Implemented boundary

MoLego Stage 2 separates the model architecture from its transport/backend:

- `architect`: the primary local structured model. Frozen Stage-1 node memory is
  projected into the official-shape, frozen TamGen decoder; learned heads emit
  operation, intent, fragment, bond, and replacement distributions. A bounded
  RDKit enumerator turns those distributions into complete executable actions
  and removes equivalent molecular outcomes before branch selection.
- `legacy_ar`: compatibility model for the pre-Architect local planner.
- `openai_compatible`: provider-neutral HTTP transport. It calls
  `/v1/responses` with strict structured output and `store=false`, with an
  optional `/v1/chat/completions` fallback. API keys are read only from an
  environment variable and are not stored in request records.

Branching is local: every branch is reconstructed from MoLego state and only
its ancestry is sent. Provider conversation IDs are not part of correctness.

Configuration uses `stage2_model.name=architect|legacy_ar` independently of
`planner_backend.name=local_ar|openai_compatible`. The former mixed
`planner_backend.name=tamgen_ar` setting is deprecated and migrated with a
warning.

## TamGen checkpoint status

`load_architect_backbone` reads the fairseq checkpoint through PyTorch's
weights-only unpickler, maps only exact-shape decoder tensors, and reports
loaded, unused, missing, and mismatched keys. EXP-007 downloaded both official
archives, matched their Zenodo MD5 checksums, and mapped all 240 decoder-layer
tensors. EXP-013 then verified the Architect path with unchanged frozen tensor
hashes, one adapter/head update, strict delta reload, and readable multi-branch
traces. The official token embedding and 3D encoder remain intentionally
unmapped; Architect's vocabulary and Stage-1 semantics are independent.

Upstream references:

- Code/license: <https://github.com/microsoft/TamGen> (MIT)
- Model paper: <https://www.nature.com/articles/s41467-024-53632-4>
- Official artifacts: <https://zenodo.org/records/13751391>

FragGPT-Interface is not vendored because the inspected repository did not
provide a sufficiently clear redistributable model/license/weight path. This is
an engineering selection, not a scientific performance claim.

## Pseudo supervision limitations

The legacy `PseudoTrajectoryBuilder` creates deterministic RDKit graph-growth labels and
checks exact canonical replay. Samples are marked `pseudo_supervision=true`,
`label_source=rdkit_deterministic_pseudo`, and `is_synthetic_route=false`.
These are not reaction routes. Disconnected and stereochemical molecules are
rejected until those semantics can be replayed without ambiguity.

Architect does not consume those atom-number-as-fragment labels. Its dedicated
`ArchitectStage2Dataset` accepts explicit graph-action fixtures, replays every
step through `MolecularActionExecutor`, and marks all current fixtures
`scientific_supervision=false`. Normal training refuses an untrained Stage-1
checkpoint; only an explicit engineering-smoke override can bypass that gate.

## Records and configuration

- Incremental trace: `generation_trace.jsonl`
- Atomic final record: `generation_trace.json`
- Architect model config: `configs/stage2_model/architect.yaml`
- Legacy model config: `configs/stage2_model/legacy_ar.yaml`
- Local backend config: `configs/planner_backend/default.yaml`
- API config: `configs/planner_backend/openai_compatible.yaml`
- Training settings: `configs/training/default.yaml`

EXP-013 is a formal engineering smoke, not a model-quality experiment. Real
training and provider calls require separately registered experiments.
