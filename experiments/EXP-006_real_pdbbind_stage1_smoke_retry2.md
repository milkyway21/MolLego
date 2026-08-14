# EXP-006 Real PDBbind Stage 1 Smoke Retry 2

## Objective

- Verify direct resolution of the actual nested index and complete a four-complex preprocess/forward smoke.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-10
- End: 2026-08-10 21:27

## Code and Data

- Branch main; base `84e7277`; uncommitted Stage 1 changes.
- PDBbind raw is read-only; output cache: `data/processed/pdbbind_stage1_v2_smoke_EXP-006/`.

## Command

```bash
python scripts/run_real_stage1_smoke.py --exp-id EXP-006 --max-samples 4
```

## Results / Exceptions / Conclusion

- Structure inventory: 19,037 index entries and 19,037 protein directories.
- Preprocessing: 4 valid, 0 excluded, one shard using `stage1-cavity-v2`.
- CUDA FP16 forward: finite loss 3.7766 on tensors up to 256 protein atoms and 512 cavity points.
- No exception. This confirms engineering compatibility only; the model was randomly initialized and no scientific quality claim is made.
