"""
PDBbind v2020 解压 + 完整训练脚本。
下载完成后运行此脚本自动解压并启动训练。

用法：
  python scripts/extract_and_train.py
  python scripts/extract_and_train.py --stage 1
  python scripts/extract_and_train.py --stage 2
"""

import sys
import os
import tarfile
import argparse
import time
import logging
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "pdbbind"
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "pdbbind"


def extract_refined_set():
    """解压 refined set 的所有 tar.gz 文件。"""
    archives = sorted(RAW_DIR.glob("v2020-refined_*.tar.gz"))
    if not archives:
        logger.error(f"No archives found in {RAW_DIR}")
        return False

    logger.info(f"Found {len(archives)} archives to extract")
    for arch in archives:
        logger.info(f"Extracting {arch.name}...")
        try:
            with tarfile.open(arch, "r:gz") as tf:
                tf.extractall(DATA_DIR)
            logger.info(f"  Done: {arch.name}")
        except Exception as e:
            logger.error(f"  Failed: {arch.name} - {e}")
            return False

    # Check if files are in a subdirectory
    subdirs = [d for d in DATA_DIR.iterdir() if d.is_dir() and d.name.startswith("v2020")]
    if subdirs:
        # Move contents up
        for subdir in subdirs:
            for item in subdir.iterdir():
                target = DATA_DIR / item.name
                if not target.exists():
                    item.rename(target)
            try:
                subdir.rmdir()
            except:
                pass

    return True


def find_index_file():
    """查找 index 文件。"""
    candidates = [
        DATA_DIR / "index" / "INDEX_general_PL_data.2020",
        DATA_DIR / "index" / "INDEX_refined_set.2020",
        DATA_DIR / "INDEX_general_PL_data.2020",
        DATA_DIR / "INDEX_refined_set.2020",
    ]
    for c in candidates:
        if c.exists():
            return c

    # Search recursively
    for f in DATA_DIR.rglob("INDEX*"):
        if "2020" in f.name:
            return f
    return None


def count_pdb_dirs():
    """统计包含 PDB 和 SDF 文件的目录数。"""
    count = 0
    for d in DATA_DIR.iterdir():
        if d.is_dir() and len(d.name) == 4 and d.name[0].isdigit():
            has_pdb = any(d.glob("*.pdb"))
            has_sdf = any(d.glob("*.sdf")) or any(d.glob("*.mol2"))
            if has_pdb and has_sdf:
                count += 1
    return count


def create_index_if_missing():
    """如果没有 index 文件，从目录名生成一个。"""
    index_file = find_index_file()
    if index_file:
        logger.info(f"Index file found: {index_file}")
        return index_file

    logger.info("No index file found, creating from directory names...")
    index_dir = DATA_DIR / "index"
    index_dir.mkdir(exist_ok=True)
    index_file = index_dir / "INDEX_general_PL_data.2020"

    pdb_dirs = [d for d in DATA_DIR.iterdir()
                if d.is_dir() and len(d.name) == 4 and d.name[0].isdigit()]

    with open(index_file, "w") as f:
        f.write("# Auto-generated index from directory names\n")
        f.write("# PDB_ID  Resolution  Release_Year  Affinity  Ligand_Name\n")
        for d in sorted(pdb_dirs):
            f.write(f"{d.name}  --------  2020  0.00  UNK\n")

    logger.info(f"Created index with {len(pdb_dirs)} entries: {index_file}")
    return index_file


def run_training(stage=0, max_samples=None):
    """启动训练。"""
    import torch
    from torch.utils.data import DataLoader

    from molego.planner.fragment_vocab import FragmentVocabulary
    from molego.planner.fragment_database import build_comprehensive_vocab
    from molego.world_model.world_model import InteractionWorldModel
    from molego.planner.molecular_planner import MolecularPlanner
    from molego.constructor.diffusion_refiner import DiffusionGeometricRefiner
    from molego.constructor.constraint_engine import GeometryEnergyConstraintEngine
    from molego.scoring.scoring_system import MolecularScoringSystem
    from molego.affinity.surrogate_predictor import SurrogateAffinityPredictor
    from molego.training.trainer import MoLegoTrainer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # Vocab
    vocab = FragmentVocabulary()
    build_comprehensive_vocab(vocab, generate_conformers=False)
    logger.info(f"Vocabulary: {vocab.size} tokens")

    # Models
    hidden = 256 if device == "cuda" else 128
    layers = 4 if device == "cuda" else 2
    wm = InteractionWorldModel(hidden_dim=hidden, num_layers=layers, num_heads=8, max_atoms=512)
    planner = MolecularPlanner(hidden_dim=hidden, vocab_size=vocab.size, num_layers=layers, num_heads=8, max_atoms=30)
    refiner = DiffusionGeometricRefiner(hidden_dim=128, num_layers=2, num_heads=4)
    constraint = GeometryEnergyConstraintEngine()
    scoring = MolecularScoringSystem()
    affinity = SurrogateAffinityPredictor(hidden_dim=128, num_gnn_layers=2)

    output_dir = str(PROJECT_ROOT / "checkpoints" / "pdbbind")
    os.makedirs(output_dir, exist_ok=True)

    trainer = MoLegoTrainer(
        world_model=wm, planner=planner, refiner=refiner,
        constraint_engine=constraint, scoring_system=scoring,
        affinity_predictor=affinity, output_dir=output_dir,
        device=device, use_wandb=False, use_amp=(device == "cuda"),
    )

    t0 = time.time()

    # Stage 1
    if stage in (0, 1):
        logger.info("=" * 50)
        logger.info("Stage 1: Interaction World Model")
        logger.info("=" * 50)

        from molego.data.pdbbind_dataset import PDBbindDataset, collate_variable_length

        s1_ds = PDBbindDataset(
            data_dir=str(DATA_DIR), cutoff=10.0, max_atoms=512,
            max_samples=max_samples,
        )
        logger.info(f"Stage 1 dataset: {len(s1_ds)} samples")

        batch_size = 32 if device == "cuda" else 8
        s1_dl = DataLoader(s1_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_variable_length, num_workers=0)
        epochs = 10 if device == "cuda" else 3
        s1_result = trainer.train_stage1(s1_dl, epochs=epochs, lr=1e-3)
        logger.info(f"Stage 1 losses: {[round(l, 4) for l in s1_result['losses']]}")

    # Stage 2
    if stage in (0, 2):
        logger.info("=" * 50)
        logger.info("Stage 2: AR Molecular Planner")
        logger.info("=" * 50)

        from molego.data.stage2_dataset import build_stage2_dataset, collate_stage2

        s2_ds = build_stage2_dataset(
            data_dir=str(DATA_DIR), vocab=vocab,
            max_samples=max_samples, max_seq_len=32,
            pocket_cutoff=10.0, max_pocket_atoms=512,
        )
        logger.info(f"Stage 2 dataset: {len(s2_ds)} samples")

        batch_size = 16 if device == "cuda" else 4
        s2_dl = DataLoader(s2_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_stage2, num_workers=0)
        epochs = 10 if device == "cuda" else 3
        s2_result = trainer.train_stage2(s2_dl, epochs=epochs, lr=5e-4)
        logger.info(f"Stage 2 losses: {[round(l, 4) for l in s2_result['losses']]}")

    elapsed = time.time() - t0
    logger.info(f"\nTotal time: {elapsed:.1f}s")
    logger.info(f"Checkpoints: {output_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-only", action="store_true", help="Only extract, don't train")
    parser.add_argument("--stage", type=int, default=0, help="0=all, 1=Stage1, 2=Stage2")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples for debugging")
    args = parser.parse_args()

    # Step 1: Extract
    if not extract_refined_set():
        logger.error("Extraction failed")
        return

    # Step 2: Setup index
    create_index_if_missing()

    # Step 3: Verify
    n_dirs = count_pdb_dirs()
    logger.info(f"Found {n_dirs} protein-ligand directories")

    if args.extract_only:
        logger.info("Extraction complete. Run without --extract-only to start training.")
        return

    if n_dirs == 0:
        logger.error("No valid PDB directories found. Check extraction.")
        return

    # Step 4: Train
    run_training(stage=args.stage, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
