"""
MoLego 完整训练脚本 — PDBbind 数据。
Stage 1 → Stage 2 → Generation test。

用法：
  python scripts/run_full_training.py --data-dir data/raw/pdbbind
  python scripts/run_full_training.py --data-dir data/raw/pdbbind --stage 1 --exp-id EXP-001
"""

import sys
import os
import argparse
import time
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader

from molego.utils.paths import default_data_dir, resolve_checkpoint_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="MoLego Full Training")
    parser.add_argument("--data-dir", type=str, default=str(default_data_dir()), help="PDBbind data directory")
    parser.add_argument("--stage", type=int, default=0, help="0=all, 1=Stage1, 2=Stage2")
    parser.add_argument("--epochs-s1", type=int, default=10, help="Stage 1 epochs")
    parser.add_argument("--epochs-s2", type=int, default=10, help="Stage 2 epochs")
    parser.add_argument("--batch-s1", type=int, default=4, help="Stage 1 batch size")
    parser.add_argument("--batch-s2", type=int, default=2, help="Stage 2 batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--layers", type=int, default=4, help="Transformer layers")
    parser.add_argument("--heads", type=int, default=8, help="Attention heads")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto/cpu/cuda)")
    parser.add_argument("--exp-id", type=str, default=None, help="Experiment ID EXP-XXX")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (default: results/local_dev/checkpoints or results/EXP-XXX/checkpoints)",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples (for debugging)")
    args = parser.parse_args()
    if not args.output:
        args.output = str(resolve_checkpoint_dir(args.exp_id))

    # Device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    logger.info(f"Device: {device}")

    # Vocab
    from molego.planner.fragment_vocab import FragmentVocabulary
    from molego.planner.fragment_database import build_comprehensive_vocab

    vocab = FragmentVocabulary()
    build_comprehensive_vocab(vocab, generate_conformers=False)
    logger.info(f"Vocabulary: {vocab.size} tokens")

    # Models
    from molego.world_model.world_model import InteractionWorldModel
    from molego.planner.molecular_planner import MolecularPlanner
    from molego.constructor.diffusion_refiner import DiffusionGeometricRefiner
    from molego.constructor.constraint_engine import GeometryEnergyConstraintEngine
    from molego.scoring.scoring_system import MolecularScoringSystem
    from molego.affinity.surrogate_predictor import SurrogateAffinityPredictor

    wm = InteractionWorldModel(
        hidden_dim=args.hidden, num_layers=args.layers, num_heads=args.heads, max_atoms=512,
    )
    planner = MolecularPlanner(
        hidden_dim=args.hidden, vocab_size=vocab.size,
        num_layers=args.layers, num_heads=args.heads, max_atoms=30,
    )
    refiner = DiffusionGeometricRefiner(hidden_dim=128, num_layers=2, num_heads=4)
    constraint = GeometryEnergyConstraintEngine()
    scoring = MolecularScoringSystem()
    affinity = SurrogateAffinityPredictor(hidden_dim=128, num_gnn_layers=2)

    total_params = sum(p.numel() for p in wm.parameters()) + sum(p.numel() for p in planner.parameters())
    logger.info(f"Model params: WM={sum(p.numel() for p in wm.parameters()):,}, Planner={sum(p.numel() for p in planner.parameters()):,}")

    # Trainer
    from molego.training.trainer import MoLegoTrainer

    os.makedirs(args.output, exist_ok=True)
    trainer = MoLegoTrainer(
        world_model=wm, planner=planner, refiner=refiner,
        constraint_engine=constraint, scoring_system=scoring,
        affinity_predictor=affinity, output_dir=args.output,
        device=device, use_wandb=False, use_amp=(device == "cuda"),
    )

    t0 = time.time()

    # ── Stage 1 ──
    if args.stage in (0, 1):
        logger.info("=" * 50)
        logger.info("Stage 1: Interaction World Model")
        logger.info("=" * 50)

        from molego.data.pdbbind_dataset import PDBbindDataset, collate_variable_length

        s1_ds = PDBbindDataset(
            data_dir=args.data_dir,
            cutoff=10.0,
            max_atoms=512,
            max_samples=args.max_samples,
        )
        logger.info(f"Stage 1 dataset: {len(s1_ds)} samples")

        s1_dl = DataLoader(
            s1_ds, batch_size=args.batch_s1, shuffle=True,
            collate_fn=collate_variable_length, num_workers=0,
        )
        s1_result = trainer.train_stage1(s1_dl, epochs=args.epochs_s1, lr=args.lr)
        logger.info(f"Stage 1 losses: {[round(l, 4) for l in s1_result['losses']]}")

    # ── Stage 2 ──
    if args.stage in (0, 2):
        logger.info("=" * 50)
        logger.info("Stage 2: AR Molecular Planner")
        logger.info("=" * 50)

        from molego.data.stage2_dataset import build_stage2_dataset, collate_stage2

        s2_ds = build_stage2_dataset(
            data_dir=args.data_dir,
            vocab=vocab,
            max_samples=args.max_samples,
            max_seq_len=32,
            pocket_cutoff=10.0,
            max_pocket_atoms=512,
        )
        logger.info(f"Stage 2 dataset: {len(s2_ds)} samples")

        s2_dl = DataLoader(
            s2_ds, batch_size=args.batch_s2, shuffle=True,
            collate_fn=collate_stage2, num_workers=0,
        )
        s2_result = trainer.train_stage2(s2_dl, epochs=args.epochs_s2, lr=args.lr * 0.5)
        logger.info(f"Stage 2 losses: {[round(l, 4) for l in s2_result['losses']]}")

    # ── Generation Test ──
    if args.stage == 0:
        logger.info("=" * 50)
        logger.info("Generation Test")
        logger.info("=" * 50)

        wm.eval()
        planner.eval()

        # Use a sample pocket
        n_pocket = 64
        test_atom_types = torch.randint(0, 10, (1, n_pocket)).to(device)
        test_coords = torch.randn(1, n_pocket, 3).to(device) * 5.0
        test_features = torch.randn(1, n_pocket, 6).to(device)
        test_mask = torch.ones(1, n_pocket, dtype=torch.bool).to(device)

        with torch.no_grad():
            wm_out = wm(test_atom_types, test_coords, test_features, test_mask)
            memory = wm_out["node_features"]

        # Generate from each hotspot type
        for ht_name, ht_val in [("donor", 1), ("acceptor", 2), ("hydrophobic", 3)]:
            starter_id = vocab.get_starter_fragment_for_hotspot(ht_val)
            current_seq = [starter_id]
            hotspot_type = torch.tensor([ht_val], device=device)
            hotspot_intensity = torch.tensor([0.8], device=device)
            conf_energy = torch.tensor([0.5], device=device)
            interaction_score = torch.tensor([0.6], device=device)

            for step in range(8):
                seq_tensor = torch.tensor([current_seq], dtype=torch.long, device=device)
                prev_action = torch.tensor([2], device=device)
                with torch.no_grad():
                    out = planner(
                        memory, seq_tensor, hotspot_type, hotspot_intensity,
                        conf_energy, interaction_score, prev_action,
                    )
                frag_logits = out["fragment_logits"][0, -1, :]
                next_token = torch.softmax(frag_logits, dim=-1).argmax().item()
                current_seq.append(next_token)

            names = []
            for tid in current_seq:
                for n, t in vocab.tokens.items():
                    if t.token_id == tid:
                        names.append(n)
                        break
                else:
                    names.append(f"?{tid}")
            logger.info(f"  {ht_name}: {' → '.join(names)}")

    elapsed = time.time() - t0
    logger.info(f"\nTotal time: {elapsed:.1f}s")
    logger.info(f"Checkpoints: {args.output}/")


if __name__ == "__main__":
    main()
