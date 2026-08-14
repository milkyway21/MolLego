# Stage 1: Ligand-defined Interaction World Model

## What Stage 1 learns

Stage 1 receives a protein structure and a reference ligand with a reliable 3D
pose in the same coordinate frame. The reference ligand defines the region and
supervision. It is not an input to the protein-conditioned opportunity prior.
An optional current positioned fragment is passed only to the separate
fragment-state evaluator, which predicts which opportunities are satisfied or
blocked.

PDBbind supplies native poses and affinity metadata, not explicit interaction
annotations. MoLego derives auditable geometry-based weak labels and does not
require Glide redocking. A validated optional Glide XP/SEA overlay supplies
typed families, direction, geometry, local utility and current-fragment state;
see [`GLIDE_XP_DATA_CONTRACT.md`](GLIDE_XP_DATA_CONTRACT.md).

## Data flow

1. Resolve each native protein/SDF pair from the PDBbind index.
2. Exclude entries marked covalent or incomplete and reject ligands RDKit cannot sanitize.
3. Select complete protein residues whose closest heavy atom is within 10 Å
   of any reference-ligand heavy atom, without modifying raw files or
   truncating selected residues atom-by-atom.
4. Extract direct protein-ligand weak interactions and confidence values.
5. Build free-space query points, free radii, occupancy and ten complementary ligand-feature labels.
6. Store versioned shards, exclusion reasons and exact-sequence-grouped splits.
7. Train fixed-coordinate local protein attention and cavity occupancy,
   interaction role/family, anchor, direction and geometry heads.
8. When valid ligand atom roles exist, train the separate positioned-fragment
   state evaluator; missing legacy role features are masked.

The ten cavity channels are ligand donor, ligand acceptor, hydrophobic,
pi-stacking, ligand cation, ligand anion, both cation-pi directions, metal
coordination and halogen-bond donor.

## Inference outputs

`analyze-stage1` writes `pocket_context.json` and an English report with free
fragment anchors, typed interaction families, complementary ligand features,
direction/geometry, optional XP-derived utility, usable residues, current
fragment satisfaction state, a static entrance bottleneck, and optional
growth-side-only anchors/residues.

The entrance result is a static geometric constraint for one receptor
conformation, not a molecular-dynamics pathway or proof of binding.

## Commands

```bash
python scripts/setup_pdbbind.py --verify-only --data-dir data/raw/PDBBIND

# Register a formal EXP before full preprocessing.
python scripts/main.py preprocess-stage1 \
  --data-dir data/raw/PDBBIND \
  --output-dir data/processed/PD9E98~1

python scripts/main.py --exp-id EXP-XXX train \
  --stage 1 --data-dir data/processed/PD9E98~1

python scripts/main.py --exp-id EXP-XXX analyze-stage1 \
  --checkpoint results/EXP-XXX/checkpoints/stage1_best.pt \
  --protein-pdb target_protein.pdb \
  --reference-ligand target_ligand.sdf
```

Full preprocessing completed in EXP-010; EXP-015 measured an engineering
planning range of 7.16–11.03 hours for the configured 50 epochs on the local
RTX 5080. Formal training still requires a new EXP. Tests and smoke/timing runs
establish pipeline correctness and runtime only, not medicinal-chemistry
performance.
