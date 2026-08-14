# EXP-005 Real PDBbind Stage 1 Smoke Retry

## Objective

- Retry EXP-004 after replacing recursive WSL/NTFS scans with release-aware `os.scandir` indexing.
- Success requires 19,037 complete structures, at least one valid preprocessed real sample, and a finite CUDA forward loss.

## Status

- Status: Failed
- Success flag: No

## Date

- Start: 2026-08-10
- End: 2026-08-10 21:24

## Code and Data

- Branch: main; base commit `84e7277`; uncommitted Stage 1 implementation changes.
- Raw PDBbind root is read-only; smoke cache is `data/processed/pdbbind_stage1_v2_smoke_EXP-005/`.

## Command

```bash
python scripts/run_real_stage1_smoke.py --exp-id EXP-005 --max-samples 4
```

## Outputs

- `results/EXP-005/smoke_real_stage1.json`

## Main Results

| Metric | Value |
|---|---:|
| structure_ok | TBD |
| preprocess_ok | TBD |
| forward_ok | TBD |

## Exceptions and Conclusion

- Timed out before result creation because `_resolve_index` recursively scanned the release once for each legacy index candidate. No raw files were modified and no scientific result was produced.
