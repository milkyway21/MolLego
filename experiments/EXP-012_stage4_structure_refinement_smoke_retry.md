# EXP-012 Stage 4 Structure Refinement Smoke Retry

## Objective

- Retry EXP-011 after fixing the scripted planner's missing termination decisions.
- Verify Stage2 proposal -> Stage3 required-tool gate -> Stage4 terminal refinement end to end for CCN, CCO and CCF.
- Success requires all branches to preserve topology/stereo, converge under restrained MMFF94s, retain finite coordinates, not increase same-force-field energy, remain within the pose-drift bound, and persist Stage4 evidence in the final transcript.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-10 23:42 +08:00
- End: 2026-08-10 23:42 +08:00

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; shared Stage1/2/3 changes and the present Stage4 implementation are uncommitted. No commit is created.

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

- Config: `configs/experiments/exp_012_stage4_structure_refinement_smoke.yaml`
- Seed: 42
- Important overrides: TargetDiff disabled without a validated backend; MMFF94s; 50 ETKDGv3 reference conformers; 0.5 angstrom positional restraint; 2.0 angstrom maximum heavy-atom RMSD.

## Command

```bash
python scripts/run_stage4_smoke.py --exp-id EXP-012
```

## Outputs

- Output path: `results/EXP-012/`
- Log path: `results/EXP-012/logs/stage4_smoke.log`
- Primary evidence: `results/EXP-012/smoke_stage4.json`
- Metrics: `results/EXP-012/metrics.json`

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Terminal branches refined | 3 / 3 | accepted / total | CCN, CCO and CCF |
| MMFF94s converged | 3 / 3 | branches | RDKit status code 0 |
| Same-FF energy non-increasing | 3 / 3 | branches | mean delta -1.3372 kcal/mol |
| Topology/stereo preserved | 3 / 3 | branches | exact protocol graph identity |
| Finite coordinates | 3 / 3 | branches | all xyz finite |
| Maximum heavy-atom RMSD | 0.0708 | angstrom | below configured 2.0 angstrom limit |
| TargetDiff calls | 0 | calls | no validated model loaded |

## Exceptions

- No exception in the retry. EXP-011 remains preserved as the failed runner-control-flow attempt.

## Conclusion

- Observed facts: all three Stage3-eligible terminal states were postprocessed before transcript finalization, accepted after converged MMFF94s minimization, and replayed with Stage4 evidence.
- Objective answered: Yes for the bounded engineering smoke.
- Evidence boundary: no bioactivity, affinity, docking accuracy, or real-pose recovery claim.

## Next Action

- Validate and safely construct a DiffDynamic TargetDiff-base model in a compatible environment before enabling optional diffusion.
- Calibrate thresholds on curated experimental protein-ligand complexes separately.

## Related Records

- Related experiment: EXP-011
- Related research diary: `RESEARCH_DIARY.md#2026-08-10`
- Related issue / task: Stage4 structure repair
