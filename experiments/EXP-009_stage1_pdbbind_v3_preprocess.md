# EXP-009 Full PDBbind Stage 1 v3 Preprocessing

## Objective

- Materialize all indexed PDBbind complexes with Pocket2Mol-style complete-residue pocket10 selection.
- Record valid/excluded samples, split manifest, geometry distributions, elapsed time and disk usage.
- Success requires a complete non-overwritten v3 manifest and auditable exclusions; this experiment does not train a model.

## Status

- Status: Failed / Interrupted
- Success flag: No

## Date

- Start: 2026-08-10 22:48 +08:00
- End: 2026-08-10 23:05 +08:00

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; Pocket2Mol-v3 implementation and parallel Stage 2 work are present. No commit is created.

## Data

- Dataset: PDBbind v2020R1 structures reprocessed by v2024 workflow
- Expected index entries: 19,037
- Data manifest: `data/README.md`
- Raw data policy: read-only

## Environment

- Operating system: Windows 11 + WSL2 Ubuntu
- Python: 3.12 (`molego` conda environment)
- CUDA: not required for preprocessing
- Environment file: `environments/environment.yml`
- Hardware: local workstation

## Configuration

- Config: `configs/experiments/exp_009_stage1_pdbbind_v3_preprocess.yaml`
- Seed: 42
- Important overrides: complete residues; 10 Å cutoff; 2048-atom safety limit; 6 Å query radius; 2048 query cap; shard size 128

## Command

```bash
python scripts/main.py --exp-id EXP-009 preprocess-stage1 \
  --data-dir data/raw/pdbbind \
  --output-dir data/processed/pdbbind_stage1_v3
```

## Outputs

- Output path: `results/EXP-009/`
- Processed dataset: `data/processed/pdbbind_stage1_v3/`
- Primary evidence: `results/EXP-009/preprocess_stage1.json`
- Data summary: `data/processed/pdbbind_stage1_v3/dataset_summary.json`

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Valid / excluded | TBD | complexes | full index |
| Elapsed time | TBD | seconds | wall clock |
| Processed bytes | TBD | bytes | all v3 files |

## Exceptions

- The WSL process was interrupted after writing 36 valid shards (4,608 samples; 1,104,928,348 bytes). Windows/WSL reported `Operation canceled`.
- No final manifest, label schema, split manifest, exclusion file, or summary was written. All readable partial shards are retained and are not treated as a trainable dataset.

## Conclusion

- The experiment did not complete. A read-only validation found all 36 shards readable with 4,608 unique sample IDs and no duplicate IDs.
- Recovery is registered as EXP-010 using resumable preprocessing.

## Next Action

- Continue the preserved partial output under EXP-010, then run a separately registered real-v3 training-step timing calibration.

## Related Records

- Related experiment: EXP-008
- Related research diary: `RESEARCH_DIARY.md#2026-08-10`
