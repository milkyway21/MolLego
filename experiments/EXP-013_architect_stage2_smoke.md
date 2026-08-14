# EXP-013 Architect Stage-2 Engineering Smoke

## Objective

- Verify that Architect can use the official frozen TamGen decoder as a Stage-2 path.
- Verify two real PDBbind pocket tensors flow through Stage 1 into Architect, while curated executable fixtures cover attach, close ring, replace atom, fuse ring, spiro, and terminate.
- Success requires 240/240 decoder tensors mapped, unchanged backbone hash after one update, finite loss, gradients only outside Stage 1/backbone, at least two executable child branches, strict delta-checkpoint reload, and readable JSON/JSONL traces.
- This is an engineering smoke. It does not test molecular quality, affinity, activity, or scientific generalization.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-10 23:38 Asia/Shanghai
- End: 2026-08-10 23:44 Asia/Shanghai

## Code

- Repository: MolLego
- Branch: `main`
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; shared worktree contains the current implementation and prior user changes. `run_metadata.json` records `git_dirty=true`.

## Data

- Dataset: two bounded real pockets selected from local PDBbind v2020R1 structures reprocessed by the v2024 workflow
- Data version: same read-only source audited by EXP-006/008
- Data manifest: `data/README.md`
- Action labels: curated RDKit-executable engineering fixtures; `scientific_supervision=false`
- Access or privacy constraints: local licensed research data; raw files remain read-only

## Environment

- Operating system: Windows 11 + WSL2 Ubuntu
- Python: conda `molego` Python 3.12
- CUDA / accelerator: PyTorch 2.11+cu128, one RTX 5080
- Environment file: `environments/environment.yml`
- Hardware: local workstation, single GPU

## Configuration

- Config: `configs/experiments/exp_011_architect_stage2_smoke.yaml`
- Seed: 42
- Important overrides: untrained small Stage 1 explicitly allowed for engineering smoke; official-shape 12x768 TamGen decoder frozen; one adapter/head update

## Command

```bash
python scripts/run_architect_stage2_smoke.py --exp-id EXP-013
```

## Outputs

- Output path: `results/EXP-013/`
- Log path: `results/EXP-013/logs/`
- Checkpoint path: `results/EXP-013/checkpoints/architect_delta.pt`
- Trace: `results/EXP-013/generation_trace.jsonl` and `generation_trace.json`

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Engineering smoke | true | boolean | No scientific interpretation |
| Official decoder mapping | 240/240 | tensors | 0 missing, 0 shape mismatches |
| Backbone unchanged | true | SHA256 equality | `5cb91d...b3390c3` before and after |
| Finite engineering loss | 14.689364 | uncalibrated CE mixture | Random heads and untrained Stage 1; not a quality metric |
| Parameters receiving allowed gradients | 22 | parameter tensors | Backbone gradient count = 0 |
| Executable child branches | 12/12 | proposals with child state | 2 continued, 1 terminated, remaining dropped by bounded selector |
| Delta checkpoint reload | true | strict state roundtrip | Official backbone reloaded separately |

## Exceptions

- EXP IDs 011 and 012 were claimed concurrently by Stage4 runs after the initial Architect registrations. Their evidence was not touched; Architect was atomically reserved and run as EXP-013.
- Bounded candidate enumeration emitted RDKit diagnostics for rejected aromatic/valence combinations. These candidates were filtered, but the log noise motivated post-run scoped suppression and outcome deduplication.
- The post-run quality audit added legacy-config filtering, frozen-backbone hash verification in new delta checkpoints, equivalent-outcome deduplication, and safe legacy checkpoint loading. These changes passed the final 327-test regression but were not written into the already-created EXP evidence.

## Conclusion

- Observed facts: two real pockets (`2tpi`, 410 atoms; `4tln`, 446 atoms) flowed through Stage 1; all six actions replayed; all 240 official tensors loaded; one adapter/head update left the backbone bitwise hash unchanged; 12 readable branch records and a reloadable 2.38 MB delta checkpoint were produced.
- Objective answered: Yes, for engineering feasibility.
- Evidence boundary: engineering compatibility only

## Next Action

- Run scientific Stage-2 training only after a trained Stage-1 checkpoint and researcher-approved trajectory supervision are available.

## Related Records

- Related experiment: EXP-007 (official weight audit)
- Related research diary: `RESEARCH_DIARY.md#2026-08-10`
- Related decision: `docs/decisions/20260810_architect_stage2.md`
