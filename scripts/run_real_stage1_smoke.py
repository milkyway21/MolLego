#!/usr/bin/env python3
"""Bounded real-PDBbind preprocessing and Stage 1 forward smoke."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import traceback

import torch

from molego.data.pdbbind_dataset import PDBbindDataset, collate_variable_length
from molego.data.stage1_preprocess import ProcessedStage1Dataset, Stage1Preprocessor
from molego.training.trainer import compute_stage1_loss
from molego.utils.paths import resolve_run_dir
from molego.world_model.world_model import InteractionWorldModel
from scripts.setup_pdbbind import verify_structure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--data-dir", default="data/raw/pdbbind")
    parser.add_argument("--max-samples", type=int, default=4)
    args = parser.parse_args()
    if args.max_samples < 1:
        raise ValueError("max_samples must be positive")
    run_dir = resolve_run_dir(args.exp_id, create=True)
    processed_dir = Path(
        f"data/processed/pdbbind_stage1_v3_smoke_{args.exp_id}"
    )
    result: dict[str, object] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "exp_id": args.exp_id,
        "max_samples": args.max_samples,
        "structure_ok": False,
        "preprocess_ok": False,
        "forward_ok": False,
    }
    try:
        structure = verify_structure(args.data_dir)
        result["structure"] = structure
        result["structure_ok"] = (
            structure["index_entries"] == 19037
            and structure["complete_complexes"] == 19037
        )
        dataset = PDBbindDataset(
            args.data_dir,
            max_samples=args.max_samples,
            max_atoms=2048,
            grid_padding=6.0,
            max_query_points=512,
        )
        summary = Stage1Preprocessor(
            dataset, processed_dir, shard_size=args.max_samples
        ).run()
        result["preprocess_summary"] = summary
        result["preprocess_ok"] = summary["valid_samples"] > 0

        processed = ProcessedStage1Dataset(processed_dir)
        samples = [processed[index] for index in range(min(2, len(processed)))]
        batch = collate_variable_length(samples)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = InteractionWorldModel(
            num_atom_types=100,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            top_n_hotspots=5,
            max_neighbors=16,
        ).to(device)
        model.eval()
        with torch.no_grad(), torch.autocast(
            device_type="cuda", enabled=device == "cuda", dtype=torch.float16
        ):
            output = model(
                batch["atom_types"].to(device),
                batch["coords"].to(device),
                batch["features"].to(device),
                batch["mask"].to(device),
                query_coords=batch["query_coords"].to(device),
                query_features=batch["query_features"].to(device),
                query_mask=batch["query_mask"].to(device),
            )
            loss, components = compute_stage1_loss(
                output,
                batch["hotspot_labels"].to(device),
                batch["intensity_labels"].to(device),
                interaction_target=batch["interaction_type_labels"].to(device),
                mask=batch["mask"].to(device),
                annotation_confidence=batch["annotation_confidence"].to(device),
                query_occupancy_target=batch["query_occupancy_labels"].to(device),
                query_interaction_target=batch["query_interaction_labels"].to(device),
                query_mask=batch["query_mask"].to(device),
            )
        result["loss"] = float(loss)
        result["loss_components"] = {
            name: float(value) for name, value in components.items()
        }
        result["batch_shapes"] = {
            key: list(value.shape)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }
        result["device"] = device
        result["forward_ok"] = bool(torch.isfinite(loss))
    except Exception as error:
        result["error"] = str(error)
        result["traceback"] = traceback.format_exc()
    output_path = run_dir / "smoke_real_stage1.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(
        0
        if result["structure_ok"]
        and result["preprocess_ok"]
        and result["forward_ok"]
        else 1
    )


if __name__ == "__main__":
    main()
