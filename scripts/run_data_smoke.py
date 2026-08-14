#!/usr/bin/env python3
"""MoLego data pipeline smoke test.

Verifies that:
1. MockPDBbindDataset (or PDBbindDataset) can be instantiated.
2. __getitem__ returns correctly-shaped samples.
3. collate_variable_length produces correctly-shaped batches.
4. MoLegoTrainer.train_stage1 can run 1 epoch on mock data without errors.

Usage:
    python scripts/run_data_smoke.py --mock --exp-id EXP-002
    python scripts/run_data_smoke.py --data-dir data/raw/pdbbind --exp-id EXP-002
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

logging_setup_done = False


def setup_logging():
    global logging_setup_done
    if logging_setup_done:
        return
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging_setup_done = True


def run_smoke(
    use_mock: bool = True,
    data_dir: str = None,
    exp_id: str = None,
    output_dir: str = None,
):
    """Run the data pipeline smoke test."""
    import logging
    logger = logging.getLogger("data_smoke")

    setup_logging()

    from molego.data.pdbbind_dataset import (
        MockPDBbindDataset,
        PDBbindDataset,
        collate_variable_length,
    )

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "use_mock": use_mock,
        "exp_id": exp_id,
    }

    # ── Step 1: Dataset instantiation ──
    logger.info("=" * 50)
    logger.info("Step 1: Dataset instantiation")
    logger.info("=" * 50)

    try:
        if use_mock:
            dataset = MockPDBbindDataset(num_samples=20, max_atoms=64, seed=42)
        else:
            dataset = PDBbindDataset(
                data_dir=data_dir,
                cutoff=10.0,
                max_atoms=2048,
                max_samples=5,
                grid_padding=6.0,
            )
        results["dataset_ok"] = True
        logger.info(f"Dataset OK: {len(dataset)} samples")
    except Exception as e:
        logger.error(f"Dataset instantiation FAILED: {e}")
        results["dataset_ok"] = False
        results["dataset_error"] = str(e)
        return results

    # ── Step 2: __getitem__ ──
    logger.info("=" * 50)
    logger.info("Step 2: __getitem__ verification")
    logger.info("=" * 50)

    try:
        sample = dataset[0]
        sample_shapes = {}
        for k, v in sample.items():
            if isinstance(v, torch.Tensor):
                sample_shapes[k] = list(v.shape)
            else:
                sample_shapes[k] = str(type(v))
        results["sample_shapes"] = sample_shapes

        required_keys = {
            "atom_types",
            "coords",
            "features",
            "hotspot_labels",
            "interaction_type_labels",
            "intensity_labels",
            "residue_indices",
            "residue_metadata",
        }
        missing = required_keys - set(sample.keys())
        if missing:
            logger.error(f"Missing keys in sample: {missing}")
            results["getitem_ok"] = False
            results["getitem_error"] = f"Missing keys: {missing}"
        else:
            results["getitem_ok"] = True
            logger.info(f"Sample[0] OK: {sample_shapes}")
    except Exception as e:
        logger.error(f"__getitem__ FAILED: {e}")
        results["getitem_ok"] = False
        results["getitem_error"] = str(e)
        return results

    # ── Step 3: collate_variable_length ──
    logger.info("=" * 50)
    logger.info("Step 3: collate_variable_length verification")
    logger.info("=" * 50)

    try:
        batch_samples = [dataset[i] for i in range(min(4, len(dataset)))]
        batch = collate_variable_length(batch_samples)

        batch_shapes = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch_shapes[k] = list(v.shape)
            else:
                batch_shapes[k] = str(type(v))
        results["batch_shapes"] = batch_shapes
        results["collate_ok"] = True
        logger.info(f"Collate OK: {batch_shapes}")

        # Verify shapes
        B = len(batch_samples)
        N_max = batch["atom_types"].shape[1]
        assert batch["atom_types"].shape == (B, N_max), f"atom_types shape mismatch"
        assert batch["coords"].shape == (B, N_max, 3), f"coords shape mismatch"
        assert batch["features"].shape[2] == 6, f"feature dim mismatch"
        assert batch["mask"].shape == (B, N_max), f"mask shape mismatch"
        logger.info("Shape verification passed")
    except Exception as e:
        logger.error(f"Collate FAILED: {e}")
        results["collate_ok"] = False
        results["collate_error"] = str(e)
        return results

    # ── Step 4: train_stage1 smoke ──
    logger.info("=" * 50)
    logger.info("Step 4: train_stage1 smoke (1 epoch, small model)")
    logger.info("=" * 50)

    try:
        from torch.utils.data import DataLoader

        from molego.world_model.world_model import InteractionWorldModel
        from molego.planner.molecular_planner import MolecularPlanner
        from molego.constructor.diffusion_refiner import DiffusionGeometricRefiner
        from molego.constructor.constraint_engine import GeometryEnergyConstraintEngine
        from molego.scoring.scoring_system import MolecularScoringSystem
        from molego.affinity.surrogate_predictor import SurrogateAffinityPredictor
        from molego.training.trainer import MoLegoTrainer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {device}")

        # Small model for smoke
        wm = InteractionWorldModel(
            num_atom_types=100, hidden_dim=64, num_layers=2, num_heads=4,
            top_n_hotspots=5, num_fragment_types=50, max_atoms=512,
        )
        planner = MolecularPlanner(
            hidden_dim=64, vocab_size=200, num_layers=2, num_heads=4,
            max_atoms=30, max_steps=50,
        )
        refiner = DiffusionGeometricRefiner(
            hidden_dim=64, num_layers=2, num_heads=4,
            num_timesteps=100, refine_steps=2,
        )
        constraint = GeometryEnergyConstraintEngine()
        scoring = MolecularScoringSystem()
        affinity = SurrogateAffinityPredictor(hidden_dim=64, num_gnn_layers=2, num_heads=4)

        # Resolve output dir
        if output_dir:
            out_dir = output_dir
        elif exp_id:
            from molego.utils.paths import resolve_run_dir
            out_dir = str(resolve_run_dir(exp_id, create=True))
        else:
            out_dir = "results/local_dev"

        trainer = MoLegoTrainer(
            world_model=wm, planner=planner, refiner=refiner,
            constraint_engine=constraint, scoring_system=scoring,
            affinity_predictor=affinity, output_dir=out_dir,
            device=device, use_wandb=False, use_amp=(device == "cuda"),
        )

        dataloader = DataLoader(
            dataset, batch_size=4, shuffle=True,
            collate_fn=collate_variable_length, num_workers=0,
        )

        logger.info("Starting train_stage1 (1 epoch)...")
        t0 = time.time()
        result = trainer.train_stage1(dataloader, epochs=1, lr=1e-4)
        elapsed = time.time() - t0

        results["train_ok"] = True
        results["train_losses"] = result.get("losses", [])
        results["train_time_sec"] = round(elapsed, 2)
        logger.info(f"train_stage1 OK: losses={result.get('losses', [])}, time={elapsed:.1f}s")
    except Exception as e:
        logger.error(f"train_stage1 FAILED: {e}")
        traceback.print_exc()
        results["train_ok"] = False
        results["train_error"] = str(e)
        results["train_traceback"] = traceback.format_exc()

    return results


def main():
    parser = argparse.ArgumentParser(description="MoLego Data Pipeline Smoke Test")
    parser.add_argument("--mock", action="store_true", help="Use MockPDBbindDataset (no real data needed)")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to PDBbind data (if not --mock)")
    parser.add_argument("--exp-id", type=str, default=None, help="Experiment ID (EXP-XXX)")
    parser.add_argument("--output", type=str, default=None, help="Output directory for results")
    args = parser.parse_args()

    if not args.mock and not args.data_dir:
        print("Error: must specify --mock or --data-dir")
        sys.exit(1)

    setup_logging()
    import logging
    logger = logging.getLogger("data_smoke")

    logger.info(f"Starting data pipeline smoke test (mock={args.mock}, exp_id={args.exp_id})")

    results = run_smoke(
        use_mock=args.mock,
        data_dir=args.data_dir,
        exp_id=args.exp_id,
        output_dir=args.output,
    )

    # Determine output path
    if args.exp_id:
        out_base = Path("results") / args.exp_id
    else:
        out_base = Path("results/local_dev")
    out_base.mkdir(parents=True, exist_ok=True)
    out_file = out_base / "smoke_data.json"

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Results saved to {out_file}")

    # Print summary
    print("\n" + "=" * 50)
    print("SMOKE TEST SUMMARY")
    print("=" * 50)
    print(f"dataset_ok:  {results.get('dataset_ok', 'N/A')}")
    print(f"getitem_ok:  {results.get('getitem_ok', 'N/A')}")
    print(f"collate_ok:  {results.get('collate_ok', 'N/A')}")
    print(f"train_ok:    {results.get('train_ok', 'N/A')}")
    if "train_losses" in results:
        print(f"train_losses: {results['train_losses']}")
    if "train_time_sec" in results:
        print(f"train_time:  {results['train_time_sec']}s")

    all_ok = all([
        results.get("dataset_ok", False),
        results.get("getitem_ok", False),
        results.get("collate_ok", False),
        results.get("train_ok", False),
    ])
    print(f"\nALL CHECKS: {'PASSED' if all_ok else 'FAILED'}")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
