# EXP-017 MoLego-AllAI Toolchain Smoke Retry

## Objective

Retry the deterministic, non-scientific AllAI toolchain smoke after fixing the
EXP-016 version detector to read the conda-only Lilly package metadata. Verify
Meeko ligand PDBQT preparation, Vina fixed-coordinate `score()` and the official
Lilly executable inside the existing unified `molego` environment.

## Status

- Status: Completed
- Success flag: Yes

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

- Existing WSL2 conda prefix: `/opt/miniconda3/envs/molego`
- No environment creation and no torch/CUDA replacement
- Expected torch: `2.11.0+cu128`; CUDA build: `12.8`; RDKit: `2026.03.4`

## Configuration

- Config: `configs/experiments/exp_017_allai_toolchain_smoke.yaml`
- Seed: 42
- Vina mode: fixed coordinates through `score()` only

## Command

```bash
python scripts/run_allai_toolchain_smoke.py --exp-id EXP-017
```

## Outputs

- Output path: `results/EXP-017/`
- Evidence: `results/EXP-017/smoke_allai_toolchain.json`
- Environment snapshots: `environment_before.json`, `environment_after.json`

## Main Results

| Metric | Value | Definition |
|---|---:|---|
| torch/CUDA build preserved | Yes | `2.11.0+cu128`; CUDA build `12.8` |
| RDKit preserved | Yes | `2026.03.4` |
| dependency versions | Yes | Vina 1.2.7, Meeko 0.7.1, Gemmi 0.7.5, Lilly 1.0.1 |
| Meeko ligand PDBQT | Yes | SHA-256 `12952822…029a948` |
| Vina fixed score | Yes | Finite fixture value `0.536`; `FIXED_SCORE` |
| Lilly invocation | Yes | Official `iwdemerit` component returned success |

## Exceptions

- This retries only the EXP-016 evidence-adapter defect. EXP-016 remains failed.
- The conda package exposes the official `iwdemerit` component, not the full
  multi-stage Lilly driver/query assets. The result proves executable
  compatibility only and is not a complete Lilly pipeline pass.

## Conclusion

- Completed. All seven engineering checks are true, including unchanged
  torch/CUDA/RDKit versions during the smoke. No scientific conclusion.

## Next Action

- Complete AllAI regression tests; register a separate EXP before any real
  target, provider, or full Lilly-pipeline run.

## Related Records

- Predecessor: `experiments/EXP-016_allai_toolchain_smoke.md`
- Related decision: `docs/decisions/20260815_molego_allai.md`
- Related research diary: `RESEARCH_DIARY.md#2026-08-15`
