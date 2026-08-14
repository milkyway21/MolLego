# EXP-008 Stage 1 Pocket2Mol-v3 Smoke

## Objective

- Verify complete-residue pocket10 extraction on bounded real PDBbind samples.
- Verify v3 preprocessing shards and one finite CUDA FP16 Stage 1 forward.
- Success requires structure, preprocessing and forward checks to be true; this is not a model-quality experiment.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-10 22:40 +08:00
- End: 2026-08-10 22:43 +08:00

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; Stage 1 and parallel Stage 2 changes are present. No commit is created.

## Data

- Dataset: PDBbind v2020R1 structures reprocessed by v2024 workflow
- Data version: raw archives registered in `data/README.md`
- Data manifest: `data/README.md`
- Access or privacy constraints: licensed research dataset; raw files remain read-only

## Environment

- Operating system: Windows 11 + WSL2 Ubuntu
- Python: 3.12 (`molego` conda environment)
- CUDA / accelerator: PyTorch 2.11+cu128; RTX 5080
- Environment file: `environments/environment.yml`
- Hardware: local workstation

## Configuration

- Config: `configs/experiments/exp_008_stage1_pocket2mol_v3_smoke.yaml`
- Seed: 42
- Important overrides: 4 samples; complete residues; 2048-atom safety limit; 512 query points

## Command

```bash
python scripts/run_real_stage1_smoke.py --exp-id EXP-008 --max-samples 4
```

## Outputs

- Output path: `results/EXP-008/`
- Processed smoke data: `data/processed/pdbbind_stage1_v3_smoke_EXP-008/`
- Primary evidence: `results/EXP-008/smoke_real_stage1.json`

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Structure / preprocess / forward | true / true / true | boolean | engineering smoke |
| Valid samples | 4 / 4 | complexes | no exclusions |
| Pocket atoms | 392–487 | complete heavy atoms | 10 Å whole-residue selection |
| Pocket residues | 49–65 | complete residues | no residue truncation |
| Random-init loss | 3.1054 | composite Stage 1 loss | not a quality metric |

## Exceptions

- The PowerShell wrapper reached its 120-second timeout, while the WSL child process completed about seven seconds later and atomically wrote the result JSON and shard. The evidence files are complete and all three success flags are true.

## Conclusion

- Complete-residue pocket10 preprocessing and bounded CUDA FP16 forward are executable on real PDBbind samples.
- This answers only the engineering smoke objective and provides no trained-model performance conclusion.

## Next Action

- Register full PDBbind v3 preprocessing only if this smoke completes.

## Related Records

- Related experiment: EXP-006
- Related research diary: `RESEARCH_DIARY.md#2026-08-10`
