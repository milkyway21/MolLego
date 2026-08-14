# EXP-014 Stage 4 Structure Refinement Stereo Smoke

## Objective

- Re-run the completed Stage2/3 -> Stage4 smoke after adding explicit 3D stereochemistry validation.
- Require 3/3 terminal branches to pass restrained MMFF94s checks and require an S-lactic-acid probe to retain its specified stereocenter.
- Confirm TargetDiff remains unused without a safely constructed validated model.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-10 23:52 +08:00
- End: 2026-08-10 23:50 +08:00

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; shared worktree plus Stage4 changes. No commit is created.

## Data

- Dataset: synthetic bounded engineering fixture and one chiral molecular probe
- Data version: N/A
- Data manifest: N/A
- Access or privacy constraints: none; `data/raw` is not read or modified

## Environment

- Operating system: Windows 11 + WSL2 Ubuntu
- Python: 3.12 (`molego` conda environment)
- CUDA / accelerator: not required; CPU RDKit smoke
- Environment file: `environments/environment.yml`
- Hardware: local workstation

## Configuration

- Config: `configs/experiments/exp_014_stage4_structure_refinement_smoke.yaml`
- Seed: 42
- Important overrides: MMFF94s; 50 ETKDGv3 references; TargetDiff disabled; S-lactic-acid stereo probe.

## Command

```bash
python scripts/run_stage4_smoke.py --exp-id EXP-014
```

## Outputs

- Output path: `results/EXP-014/`
- Log path: `results/EXP-014/logs/stage4_smoke.log`
- Primary evidence: `results/EXP-014/smoke_stage4.json`
- Metrics: `results/EXP-014/metrics.json`

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Terminal branches refined | 3 / 3 | accepted / total | CCN, CCO, CCF |
| MMFF94s converged | 3 / 3 | branches | RDKit status code 0 |
| Stereo probe preserved | true | boolean | one specified S stereocenter |
| Stereo probe energy delta | -14.3125 | kcal/mol | 25.3951 to 11.0826 |
| Same-FF energy non-increasing | 3 / 3 | branches | mean delta -1.3372 kcal/mol |
| Maximum terminal heavy-atom RMSD | 0.0708 | angstrom | below configured 2.0 limit |
| TargetDiff calls | 0 | calls | no validated model |

## Exceptions

- The first registration attempt used EXP-013 concurrently with an already-reserved Architect run. Stage4 stopped before molecular computation because the existing config snapshot could not be overwritten. This log was atomically reassigned to EXP-014; no `results/EXP-013` evidence was modified or removed.

## Conclusion

- Observed facts: all three terminal branches retained finite coordinates, graph/stereo and non-increasing MMFF94s energy; the separately embedded S-lactic-acid probe retained one specified stereocenter after a converged optimization.
- Objective answered: Yes for the bounded deterministic Stage4 path and explicit stereo check.
- Evidence boundary: engineering smoke only; no real-pose, affinity or bioactivity claim.

## Next Action

- Separate validated TargetDiff dependency/checkpoint experiment.
- Real-complex threshold calibration after Stage1–3 checkpoints exist.

## Related Records

- Related experiments: EXP-011, EXP-012
- Related research diary: `RESEARCH_DIARY.md#2026-08-10`
- Related issue / task: Stage4 structure repair
