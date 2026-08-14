# EXP-007 TamGen Official Weight Smoke

## Objective

- Download the two artifacts required by the official TamGen README.
- Verify Zenodo MD5 checksums and inspect checkpoints without installing the
  historical fairseq environment or replacing the locked cu128 PyTorch stack.
- Measure exact tensor compatibility with `TamGenActionGenerator` and run a
  bounded native forward only when the evidence supports it.
- Success means the archives are authentic/readable and the compatibility
  boundary is quantified. It does not mean scientific reproduction.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-10 21:15 +08:00
- End: 2026-08-10 22:12 +08:00

## Code

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; Stage-2 integration and unrelated user
  changes were already present. No commit is created for this smoke.

## Data

- Dataset: TamGen official model artifacts
- Data version: Zenodo record 13751391
- Data manifest: `data/README.md`
- Expected checksums:
  - `checkpoints.zip`: `md5:5815d681256eabaf62fb3df0ef3dfb0e`
  - `gpt_model.zip`: `md5:17e7182c88be61d671c6b88423534586`
- Access or privacy constraints: public research artifacts; no private data

## Environment

- Operating system: Windows 11 + WSL2 Ubuntu
- Python: 3.12 (`molego` conda environment)
- CUDA / accelerator: locked PyTorch 2.11+cu128; RTX 5080
- Environment file: `environments/environment.yml`
- Hardware: local workstation; checkpoint inspection is CPU-first

## Configuration

- Config: `configs/experiments/exp_007_tamgen_official_weight_smoke.yaml`
- Seed: 42
- Important overrides: safe `torch.load(weights_only=True)` first; no fairseq
  installation; no official inference quality claim

## Command

```bash
python scripts/run_tamgen_weight_smoke.py --exp-id EXP-007
```

## Outputs

- Output path: `results/EXP-007/`
- Log path: `results/EXP-007/logs/`
- Checkpoint path: official files remain in `data/external/tamgen/`
- Primary evidence: `results/EXP-007/smoke_tamgen_weights.json`

## Main Results

| Metric | Value | Unit / definition | Notes |
|---|---:|---|---|
| Archive validity | 2 / 2 | both MD5 checks match | official Zenodo values |
| Checkpoint readability | 3 / 3 | `weights_only=True` safe load | two target + one GPT |
| Mapping coverage | 240 / 240 | official decoder-layer tensor keys | 92.741% of target-checkpoint tensor elements |
| Native forward | 2 / 2 | finite bounded forward | action `1x3x14`; fragment `1x3x200` |

## Exceptions

- The official target embedding is `962x768`, while the configured MoLego
  vocabulary embedding is `200x768`; this is retained as an explicit mismatch.
- The official 3D encoder and MoLego Stage-1 world model have distinct feature
  semantics. Action, fragment, geometry, and selection heads remain untrained.
- Download was renumbered from draft EXP-005 to EXP-007 after concurrent PDB
  experiments claimed EXP-005/006. No completed evidence was overwritten.

## Conclusion

- Observed facts: both official archives match Zenodo MD5; all three checkpoints
  load through a restricted allowlist; both target decoders map all 240 layer
  tensors exactly and produce finite bounded outputs on RTX 5080.
- Objective answered: Yes. Partial decoder transfer is technically feasible;
  direct end-to-end compatibility is false.
- Evidence boundary: engineering feasibility only

## Next Action

- Next experiment: a separately registered Stage-2 adapter/head training smoke
- Blocking issue: trained vocabulary bridge and MoLego-specific heads are absent

## Related Records

- Related experiment: EXP-003 through EXP-006
- Related research diary: `RESEARCH_DIARY.md#2026-08-10`
- Official sources: <https://github.com/microsoft/TamGen>,
  <https://zenodo.org/records/13751391>
- Numbering exception: initially drafted as EXP-005, but a concurrent real-PDB
  workflow registered EXP-005 and EXP-006 before this smoke launched. TamGen was
  therefore renumbered to the next free ID, EXP-007; no PDB evidence was moved.
