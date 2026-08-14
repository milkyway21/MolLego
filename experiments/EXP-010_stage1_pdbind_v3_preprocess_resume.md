# EXP-010 Resume PDBbind Stage 1 v3 Preprocessing

## Objective

Resume the interrupted EXP-009 preprocessing run from its validated partial
shards. Complete the versioned Pocket2Mol-style dataset without reprocessing
the 4,608 already materialized samples, then write the final manifest, schema,
splits, exclusions, summary, and formal evidence.

## Status

- Status: Completed
- Success flag: Yes

## Date

- Start: 2026-08-10 23:21 +08:00
- End: 2026-08-11 00:25 +08:00

## Code and data

- Repository: MolLego
- Branch: main
- Commit: `84e7277f8ef062d2a7e011feb7b456c30c88b800`
- Uncommitted changes at launch: Yes; resumable preprocessing implementation is
  present and no commit is created.
- Dataset: PDBbind v2020R1 structures reprocessed by the v2024 workflow
- Raw data policy: `data/raw/` is read-only
- Source experiment: EXP-009 (interrupted; partial output preserved)

## Configuration

- Config: `configs/experiments/exp_010_stage1_pdbind_v3_preprocess_resume.yaml`
- Pocket: complete residues within 10 Angstrom of any reference-ligand heavy
  atom; oversized complete pockets are excluded, never truncated
- Query field: ligand-atom union cavity field with 6 Angstrom query radius and
  2,048 point cap
- Shard size: 128

## Command

```bash
python scripts/main.py --exp-id EXP-010 preprocess-stage1 --resume \
  --data-dir data/raw/PDBBIND \
  --output-dir data/processed/PD9E98~1
```

## Outputs

- Output path: `results/EXP-010/`
- Primary evidence: `results/EXP-010/preprocess_stage1.json`
- Processed dataset: `data/processed/PD9E98~1/` (Windows/WSL short alias for
  the v3 output directory)

## Main Results

| Metric | Value | Notes |
|---|---:|---|
| Existing validated samples at launch | 4,608 | 36 shards, 128 each |
| Raw index entries | 19,037 | Before annotation-policy filtering |
| Loader-retained entries | 17,889 | 1,148 covalent/incomplete entries filtered |
| Final valid / excluded | 17,884 / 5 | Five RDKit SDF parse/sanitize failures |
| Final shards / bytes | 140 / 4,325,782,961 | Every shard validated during resume |
| Train / validation / test | 14,471 / 1,852 / 1,561 | Exact-sequence-group split; no overlap |
| Full resume elapsed time | 1,824.56 s | Archived pre-index-stat evidence; 30m24.6s |
| Metadata-only verification | 101.53 s | Reloaded 140 shards and rewrote metadata |

## Exceptions

- The source EXP-009 was interrupted by a WSL operation cancellation. This
  recovery run preserved and validated its partial shards before appending.
- The first EXP-010 command encountered the WSL/NTFS long-name negative-cache
  issue; its failed evidence is preserved as `preprocess_stage1_attempt1.json`.
  The uppercase raw path and NTFS 8.3 processed alias resolve the same physical
  directories without modifying raw data.
- Filter-reason counts overlap: 644 covalent + 541 incomplete annotations
  include 37 entries carrying both labels, yielding 1,148 unique exclusions.

## Next Action

Use EXP-015 for real-data training-step timing. Register a new experiment before
starting the 50-epoch Stage 1 training run.

## Related Records

- Related experiment: EXP-009
- Related research diary: `RESEARCH_DIARY.md#2026-08-10`
