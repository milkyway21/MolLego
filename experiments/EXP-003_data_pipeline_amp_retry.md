# EXP-003 Data Pipeline AMP Retry

## Objective

- Retry the exact Stage 1 mock GPU smoke after replacing `-1e9` mask values with dtype-safe minima.
- Success: dataset, collate and one-epoch AMP training all report true.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-10
- End: 2026-08-10 21:13

## Code

- Branch: main
- Commit: `84e7277` base with uncommitted Stage 1 implementation changes
- Uncommitted changes at launch: Yes

## Data

- Dataset: deterministic `MockPDBbindDataset`
- Data version: mock, seed 42

## Environment

- WSL2 Ubuntu; conda `molego`; PyTorch 2.11.0+cu128; RTX 5080

## Command

```bash
python scripts/run_data_smoke.py --mock --exp-id EXP-003
```

## Outputs

- Output: `results/EXP-003/`
- Smoke evidence: `results/EXP-003/smoke_data.json`

## Main Results

| Metric | Value |
|---|---:|
| dataset_ok | true |
| collate_ok | true |
| train_ok | true |
| one-epoch loss | 2.7214 |
| training time | 2.23 s |

## Exceptions

- None.

## Conclusion

- The dtype-safe masking fix restored the complete CUDA AMP Stage 1 mock path. This is an engineering smoke and does not measure scientific model quality.

## Next Action

- If successful, register EXP-004 for real PDBbind verification and bounded preprocessing smoke.
