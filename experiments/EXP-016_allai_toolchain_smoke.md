# EXP-016 MoLego-AllAI Toolchain Smoke

## Objective

Verify in the existing unified `molego` conda environment that pinned Vina,
Meeko and Lilly Medchem Rules installations coexist with the validated cu128
PyTorch/RDKit baseline and support a non-scientific fixed-pose engineering
fixture. This EXP does not evaluate a real target, affinity, or molecule quality.

## Status

- Status: Failed
- Success flag: No

## Date

- Start: 2026-08-15
- End: 2026-08-15

## Code

- Repository: MolLego
- Branch: `feature/molego-allai`
- Baseline commit: `4a426547385337dd3b247da6543939a52b38dbee`
- Uncommitted changes at launch: Yes; AllAI implementation is under development

## Data

- Dataset: deterministic synthetic/non-scientific chemistry fixture
- Raw data: none; `data/raw/**` is not touched
- Scientific supervision/result: false

## Environment

- WSL2 Ubuntu, conda environment `/opt/miniconda3/envs/molego`
- Environment declaration: `environments/environment.yml`
- Existing torch/CUDA and RDKit versions must be unchanged by dependency install

## Configuration

- Config: `configs/experiments/exp_016_allai_toolchain_smoke.yaml`
- Seed: 42
- Vina mode: fixed coordinates via `score()` only; no docking/optimization

## Command

```bash
python scripts/run_allai_toolchain_smoke.py --exp-id EXP-016
```

## Outputs

- Output path: `results/EXP-016/`
- Evidence: `results/EXP-016/smoke_allai_toolchain.json`
- Environment snapshots: `results/EXP-016/environment_before.json` and
  `results/EXP-016/environment_after.json`

## Main Results

| Metric | Value | Definition |
|---|---:|---|
| torch build preserved | Yes | `2.11.0+cu128`, CUDA build `12.8` |
| RDKit preserved | Yes | `2026.03.4` |
| Meeko ligand PDBQT | Yes | Meeko `0.7.1`, output SHA-256 recorded |
| Vina fixed score | Yes | Finite `score()` value `0.536`; no docking call |
| Lilly invocation | Yes | Official `iwdemerit` returned success |
| dependency version aggregate | No | Lilly conda package was incorrectly queried as Python metadata |

## Exceptions

- The dependency install preceded the persisted formal before-snapshot. The
  exact pre-install torch/RDKit versions were observed interactively but not
  persisted; this EXP therefore checks them against explicit validated values.
- Failure is an evidence-adapter defect: `lilly-medchem-rules` is a conda-only
  package, so `importlib.metadata` returned null although `iwdemerit` ran.

## Conclusion

- Failed because the aggregate version check was false. Individual Meeko, Vina
  fixed-score and Lilly execution checks succeeded; no scientific conclusion.

## Next Action

- Retry the corrected conda metadata lookup under newly registered EXP-017.

## Related Records

- Related decision: `docs/decisions/20260815_molego_allai.md`
- Related research diary: `RESEARCH_DIARY.md#2026-08-15`
