# EXP-004 Real PDBbind Stage 1 Smoke

## Objective

- Verify the extracted PDBbind v2020R1/v2024-reprocessed release.
- Preprocess four real complexes into a disposable versioned smoke cache.
- Collate and execute one small-model CUDA forward/loss pass.

## Status

- Status: Failed
- Success flag: No

## Date

- Start: 2026-08-10
- End: 2026-08-10 21:17

## Code

- Branch: main
- Commit: `84e7277` base with uncommitted Stage 1 changes
- Uncommitted changes at launch: Yes

## Data

- Raw root: `data/raw/pdbbind/` (read-only)
- Index: `index/index/INDEX_general_PL.2020R1.lst`
- Structures: `P-L/P-L/<year>/<pdb_id>/`
- Smoke cache: `data/processed/pdbbind_stage1_v2_smoke_EXP-004/`

## Environment

- WSL2 Ubuntu; conda `molego`; PyTorch 2.11.0+cu128; RTX 5080

## Command

```bash
python scripts/run_real_stage1_smoke.py --exp-id EXP-004 --max-samples 4
```

## Outputs

- `results/EXP-004/smoke_real_stage1.json`
- `data/processed/pdbbind_stage1_v2_smoke_EXP-004/`

## Main Results

| Metric | Value |
|---|---:|
| structure_ok | TBD |
| preprocess_ok | TBD |
| forward_ok | TBD |

## Exceptions

- The external command limit terminated the run after 124 seconds before a result JSON was written. Repeated `Path.rglob` traversal on the WSL-mounted NTFS release was the observed bottleneck.

## Conclusion

- No data or model conclusion; the run timed out during filesystem discovery. Raw data was not modified.
