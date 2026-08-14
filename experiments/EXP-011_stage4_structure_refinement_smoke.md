# EXP-011 Stage 4 Structure Refinement Smoke

## Objective

- Verify the Stage2 proposal -> Stage3 required-tool gate -> Stage4 terminal-refinement path end to end.
- Verify topology/stereochemistry preservation, finite coordinates, converged restrained MMFF94s relaxation, non-increasing same-force-field energy, bounded pose drift, and transcript persistence.
- Verify that TargetDiff is not called without a validated checkpoint. This is an engineering smoke, not a molecular-quality or binding-affinity experiment.

## Status

- Status: Failed
- Success flag: No

## Date

- Start: 2026-08-10 23:36 +08:00
- End: 2026-08-10 23:40 +08:00

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; the shared worktree contains Stage1/2/3 changes and the present Stage4 implementation. No commit is created.

## Data

- Dataset: synthetic bounded engineering fixture only
- Data version: N/A
- Data manifest: N/A
- Checksum: N/A
- Access or privacy constraints: none; `data/raw` is not read or modified

## Environment

- Operating system: Windows 11 + WSL2 Ubuntu
- Python: 3.12 (`molego` conda environment)
- CUDA / accelerator: not required; CPU RDKit smoke
- Environment file: `environments/environment.yml`
- Hardware: local workstation

## Configuration

- Config: `configs/experiments/exp_011_stage4_structure_refinement_smoke.yaml`
- Seed: 42
- Important overrides: TargetDiff disabled because no safely loaded validated model is available; MMFF94s; 50 ETKDGv3 reference conformers; 0.5 angstrom positional restraint; 2.0 angstrom maximum heavy-atom RMSD.

## Command

```bash
python scripts/run_stage4_smoke.py --exp-id EXP-011
```

## Outputs

- Output path: `results/EXP-011/`
- Log path: `results/EXP-011/logs/stage4_smoke.log`
- Primary evidence: `results/EXP-011/smoke_stage4.json`
- Metrics: `results/EXP-011/metrics.json`

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Terminal branches refined | 0 / 0 | accepted / total | runner decision bug prevented terminalization |
| Same-FF energy non-increasing | 0 | branches | Stage4 was not reached |
| Topology preserved | 0 | branches | Stage4 was not reached |
| TargetDiff calls | 0 | calls | no validated model loaded |

## Exceptions

- The scripted smoke planner filtered termination observations before returning `KEEP_TERMINATE`. Stage2 construction and Stage3 required tools succeeded for CCN, CCO and CCF, but all three active parents were consequently marked failed before Stage4. Evidence is preserved under `results/EXP-011/`.

## Conclusion

- Observed facts: Stage2 and Stage3 executed, but Stage4 was not reached because of a smoke-runner control-flow bug.
- Objective answered: No. A regression test was added before fixing the runner; retry in EXP-012.
- Evidence boundary: this smoke does not establish bioactivity, affinity, docking accuracy, or real-pose recovery.

## Next Action

- Retry the corrected bounded smoke as EXP-012.
- Validate and safely construct a DiffDynamic TargetDiff-base model in a compatible environment before enabling the optional diffusion proposal.

## Related Records

- Related experiment: EXP-007 (weight-loading safety precedent)
- Related research diary: `RESEARCH_DIARY.md#2026-08-10`
- Related issue / task: Stage4 structure repair
