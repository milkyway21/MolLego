# EXP-015 Stage 1 Training Timing

## Objective

Measure bounded, real-data CUDA forward/backward/optimizer and validation
latencies for the completed Pocket2Mol-style Stage 1 dataset, then estimate the
configured 50-epoch wall time. This is an engineering timing run, not model
training or a molecular-quality result.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-11
- End: 2026-08-11 00:56 +08:00

## Code and data

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; Stage 1 data/training fixes are present
- Dataset: `data/processed/PD9E98~1/`, produced by EXP-009/010
- Raw data policy: `data/raw/` remains read-only

## Configuration

- Config record: `configs/experiments/exp_015_stage1_training_timing.yaml`
- Model: configured Stage 1 InteractionWorldModel (512 hidden, 8 layers)
- Precision: configured BF16 autocast
- Timing: 5 warmup + 30 training + 10 validation batches
- Batching: complete-pocket atom/query budgets from `configs/data/default.yaml`

## Command

```bash
python scripts/run_stage1_timing.py --exp-id EXP-015 \
  --data-dir data/processed/PD9E98~1 \
  --warmup-steps 5 --train-steps 30 --validation-steps 10
```

## Outputs

- Output path: `results/EXP-015/`
- Primary evidence: `results/EXP-015/stage1_timing.json`

## Main Results

| Metric | Value |
|---|---:|
| Completion | Yes |
| Train / validation batches per epoch | 5,639 / 692 |
| Estimated seconds / epoch | 566.97 |
| Central estimate / 50 epochs | 7.87 h |
| Planning range / 50 epochs | 7.16–11.03 h |
| Train / validation data-only scan | 187.66 / 108.23 s |
| Train / validation compute-only estimate | 407.07 / 18.99 s |
| Peak CUDA allocated / reserved | 3.69 / 9.28 GB |
| `num_workers=1` central estimate | 8.07 h |

## Exceptions

- Attempt 1 multiplied a one-time validation worker startup cost by every
  validation batch; it is preserved as `stage1_timing_attempt1.json` and not
  used for the final estimate.
- Attempt 2 added validation warmup but did not yet scan a full data epoch; it
  is preserved as `stage1_timing_attempt2.json`.
- The primary evidence uses the configured four workers. A complete one-worker
  comparator is preserved as `stage1_timing_workers1.json`; it was slower, so
  the default worker count was not changed.
- The estimate uses a measured overlap lower bound and a serialized upper
  bound. It excludes interruptions and is not a guarantee of exact wall time.

## Next Action

Register a separate formal Stage 1 training EXP if the 7.16–11.03 hour planning
window is acceptable. Do not interpret benchmark losses from a randomly
initialized, briefly updated model as scientific evidence.

## Related Records

- Related experiments: EXP-008, EXP-009, EXP-010
- Related research diary: `RESEARCH_DIARY.md#2026-08-11`
