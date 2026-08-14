# EXP-002 Data Pipeline Smoke

> Verify PDBbindDataset + collate_variable_length + trainer.train_stage1 end-to-end on mock data.

## Objective

- Verify that PDBbindDataset (and MockPDBbindDataset) can be instantiated and produce correctly-shaped samples.
- Verify that collate_variable_length correctly pads variable-length pockets into batched tensors.
- Verify that MoLegoTrainer.train_stage1 can run 1 epoch on mock data without errors.
- Verify that CLI scripts (main.py train/infer) no longer have method-name mismatches.
- Success criteria: smoke_data.json with dataset_ok=true, collate_ok=true, train_ok=true.
- Failure criteria: any NotImplementedError, TypeError, or crash during the above steps.

## Status

- Status: Failed
- Success flag: No

## Date

- Start: 2026-08-02 (planned)
- End: 2026-08-10 21:11

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277` (base; uncommitted changes from M1 implementation)
- Uncommitted changes at launch: Yes (PDBbindDataset implementation, CLI fixes, smoke script)

## Data

- Dataset: MockPDBbindDataset (random pocket data, no PDBbind download required)
- Data version: N/A (mock)
- Data manifest: `data/README.md` (mock data noted)
- Checksum: N/A
- Access or privacy constraints: None

## Environment

- Operating system: WSL2 Ubuntu (Linux 6.x microsoft-standard-WSL2)
- Python: 3.12.13
- CUDA / accelerator: CUDA 12.8, RTX 5080 (sm_120)
- Environment file: `environments/environment.yml`
- Hardware: NVIDIA GeForce RTX 5080 16GB

## Configuration

- Config: inline defaults (small model for smoke)
- Seed: 42
- Important overrides: hidden_dim=64, num_layers=2, batch_size=4, epochs=1

## Command

```bash
# WSL environment
conda activate molego
cd /mnt/d/MolLego
python scripts/run_data_smoke.py --mock --exp-id EXP-002
```

## Outputs

- Output path: `results/EXP-002/`
- Log path: `results/EXP-002/logs/`
- Checkpoint path: `results/EXP-002/checkpoints/`
- Smoke output: `results/EXP-002/smoke_data.json`

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| dataset_ok | true | bool: MockDataset instantiates and __getitem__ works | Passed |
| collate_ok | true | bool: collate_variable_length produces correct shapes | Passed |
| train_ok | false | bool: train_stage1 runs 1 epoch without crash | FP16 overflow |
| sample_shapes | TBD | dict of tensor shapes from __getitem__(0) | |
| batch_shapes | TBD | dict of tensor shapes from collate output | |

## Exceptions

- `RuntimeError: value cannot be converted to type c10::Half without overflow` from padding mask value `-1e9` under AMP.

## Conclusion

- Data and collate contracts passed; Stage 1 AMP training failed. Evidence is retained in `results/EXP-002/smoke_data.json`.
- This experiment verifies the data pipeline, NOT model performance.
- Mock data is random; no scientific conclusions can be drawn from training metrics.

## Next Action

- Next experiment: EXP-003 mock AMP retry after dtype-safe mask fix.
- Prerequisite: FP16 regression test passes.

## Related Records

- Related experiment: EXP-001 (environment smoke, completed)
- Related research diary: `RESEARCH_DIARY.md#2026-08-02`
