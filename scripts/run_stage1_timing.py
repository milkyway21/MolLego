#!/usr/bin/env python3
"""Benchmark real Stage 1 train/validation steps and estimate wall time."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import time
import traceback
from typing import Any

import torch
from torch.utils.data import DataLoader

from molego.data.pdbbind_dataset import collate_variable_length
from molego.data.stage1_preprocess import (
    PocketBudgetBatchSampler,
    ProcessedStage1Dataset,
)
from molego.training.trainer import compute_stage1_loss
from molego.utils.paths import resolve_run_dir
from molego.world_model.world_model import InteractionWorldModel
from scripts.main import _amp_dtype_from_precision, _stage_training_config, load_config


def estimate_training_seconds(
    *,
    train_batches: int,
    validation_batches: int,
    epochs: int,
    train_step_seconds: float,
    validation_step_seconds: float,
) -> float:
    """Estimate total wall time from measured end-to-end batch latencies."""

    return float(epochs) * (
        float(train_batches) * train_step_seconds
        + float(validation_batches) * validation_step_seconds
    )


def _move_targets(
    batch: dict[str, Any], device: torch.device
) -> dict[str, torch.Tensor | None]:
    interaction_target = batch.get("interaction_type_labels")
    if interaction_target is None:
        interaction_target = batch.get("interaction_labels")
    return {
        "hotspot": batch["hotspot_labels"].to(device, non_blocking=True),
        "intensity": batch["intensity_labels"].to(device, non_blocking=True),
        "interaction": (
            interaction_target.to(device, non_blocking=True)
            if interaction_target is not None
            else None
        ),
        "confidence": (
            batch["annotation_confidence"].to(device, non_blocking=True)
            if "annotation_confidence" in batch
            else None
        ),
        "query_occupancy": (
            batch["query_occupancy_labels"].to(device, non_blocking=True)
            if "query_occupancy_labels" in batch
            else None
        ),
        "query_interaction": (
            batch["query_interaction_labels"].to(device, non_blocking=True)
            if "query_interaction_labels" in batch
            else None
        ),
    }


def _forward_loss(
    model: InteractionWorldModel,
    batch: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    atom_types = batch["atom_types"].to(device, non_blocking=True)
    coords = batch["coords"].to(device, non_blocking=True)
    features = batch["features"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)
    query_coords = batch["query_coords"].to(device, non_blocking=True)
    query_features = batch["query_features"].to(device, non_blocking=True)
    query_mask = batch["query_mask"].to(device, non_blocking=True)
    targets = _move_targets(batch, device)
    with torch.autocast("cuda", dtype=amp_dtype):
        output = model(
            atom_types,
            coords,
            features,
            mask,
            query_coords=query_coords,
            query_features=query_features,
            query_mask=query_mask,
        )
        loss, _ = compute_stage1_loss(
            output,
            targets["hotspot"],
            targets["intensity"],
            interaction_target=targets["interaction"],
            mask=mask,
            annotation_confidence=targets["confidence"],
            query_occupancy_target=targets["query_occupancy"],
            query_interaction_target=targets["query_interaction"],
            query_mask=query_mask,
        )
    return loss


def _loader(
    dataset: ProcessedStage1Dataset,
    sampler: PocketBudgetBatchSampler,
    *,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_variable_length,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def _time_data_epoch(loader: DataLoader) -> dict[str, float | int]:
    """Measure one complete CPU load/collate/pin pass without GPU compute."""

    started = time.perf_counter()
    batches = 0
    samples = 0
    for batch in loader:
        batches += 1
        samples += int(batch["atom_types"].shape[0])
    return {
        "seconds": time.perf_counter() - started,
        "batches": batches,
        "samples": samples,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the formal Stage 1 timing benchmark")
    if min(args.train_steps, args.validation_steps, args.warmup_steps) < 1:
        raise ValueError("train, validation, and warmup steps must be positive")

    config = load_config(args.config)
    data_config = config["data"]
    stage_config = _stage_training_config(config["training"], 1)
    data_root = Path(args.data_dir)
    train_dataset = ProcessedStage1Dataset(data_root, split="train")
    validation_dataset = ProcessedStage1Dataset(data_root, split="validation")
    sampler_kwargs = {
        "max_samples": int(data_config["max_batch_samples"]),
        "max_atoms": int(data_config["max_batch_atoms"]),
        "max_queries": int(data_config["max_batch_queries"]),
        "seed": int(config.get("seed", 42)),
    }
    train_sampler = PocketBudgetBatchSampler(
        train_dataset, shuffle=True, **sampler_kwargs
    )
    validation_sampler = PocketBudgetBatchSampler(
        validation_dataset, shuffle=False, **sampler_kwargs
    )
    num_workers = (
        int(args.num_workers)
        if args.num_workers is not None
        else int(data_config.get("num_workers", 0))
    )
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    train_loader = _loader(train_dataset, train_sampler, num_workers=num_workers)
    validation_loader = _loader(
        validation_dataset, validation_sampler, num_workers=num_workers
    )

    device = torch.device("cuda")
    amp_dtype = _amp_dtype_from_precision(config.get("precision", "16-mixed"))
    model = InteractionWorldModel(**config["world_model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(stage_config["lr"]),
        weight_decay=float(stage_config.get("weight_decay", 0.01)),
    )
    gradient_clip = float(stage_config.get("gradient_clip", 1.0))
    train_iterator = iter(train_loader)
    torch.cuda.reset_peak_memory_stats()

    train_data_seconds: list[float] = []
    train_compute_seconds: list[float] = []
    train_losses: list[float] = []
    train_shapes: list[dict[str, int]] = []
    model.train()
    for step in range(args.warmup_steps + args.train_steps):
        data_started = time.perf_counter()
        batch = next(train_iterator)
        data_elapsed = time.perf_counter() - data_started
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        compute_started = time.perf_counter()
        loss = _forward_loss(model, batch, device=device, amp_dtype=amp_dtype)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        torch.cuda.synchronize()
        compute_elapsed = time.perf_counter() - compute_started
        if step >= args.warmup_steps:
            train_data_seconds.append(data_elapsed)
            train_compute_seconds.append(compute_elapsed)
            train_losses.append(float(loss.detach()))
            train_shapes.append(
                {
                    "samples": int(batch["atom_types"].shape[0]),
                    "padded_atoms": int(batch["atom_types"].shape[1]),
                    "padded_queries": int(batch["query_coords"].shape[1]),
                }
            )

    validation_iterator = iter(validation_loader)
    validation_data_seconds: list[float] = []
    validation_compute_seconds: list[float] = []
    validation_losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for step in range(args.warmup_steps + args.validation_steps):
            data_started = time.perf_counter()
            batch = next(validation_iterator)
            data_elapsed = time.perf_counter() - data_started
            torch.cuda.synchronize()
            compute_started = time.perf_counter()
            loss = _forward_loss(model, batch, device=device, amp_dtype=amp_dtype)
            torch.cuda.synchronize()
            compute_elapsed = time.perf_counter() - compute_started
            if step >= args.warmup_steps:
                validation_data_seconds.append(data_elapsed)
                validation_compute_seconds.append(compute_elapsed)
                validation_losses.append(float(loss))

    train_end_to_end = [
        data + compute
        for data, compute in zip(train_data_seconds, train_compute_seconds)
    ]
    validation_end_to_end = [
        data + compute
        for data, compute in zip(
            validation_data_seconds, validation_compute_seconds
        )
    ]
    del train_iterator
    del validation_iterator
    train_data_epoch = _time_data_epoch(train_loader)
    validation_data_epoch = _time_data_epoch(validation_loader)

    epochs = int(stage_config["epochs"])
    train_batches = int(train_data_epoch["batches"])
    validation_batches = int(validation_data_epoch["batches"])
    train_compute_epoch = train_batches * statistics.fmean(train_compute_seconds)
    validation_compute_epoch = (
        validation_batches * statistics.fmean(validation_compute_seconds)
    )
    lower_epoch_seconds = max(
        train_compute_epoch, float(train_data_epoch["seconds"])
    ) + max(validation_compute_epoch, float(validation_data_epoch["seconds"]))
    upper_epoch_seconds = (
        train_compute_epoch
        + float(train_data_epoch["seconds"])
        + validation_compute_epoch
        + float(validation_data_epoch["seconds"])
    )
    # DataLoader prefetch overlaps CPU I/O with CUDA compute, so the observed
    # wall time should be closer to the overlap lower bound than to the fully
    # serialized upper bound. Keep both bounds in the evidence.
    estimated_epoch_seconds = lower_epoch_seconds + 0.25 * (
        upper_epoch_seconds - lower_epoch_seconds
    )
    estimated_seconds = epochs * estimated_epoch_seconds
    return {
        "completed": True,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "exp_id": args.exp_id,
        "scientific_result": False,
        "purpose": "engineering wall-time estimate from randomly initialized Stage 1",
        "data_dir": str(data_root),
        "dataset": {
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "train_batches_per_epoch": train_batches,
            "validation_batches_per_epoch": validation_batches,
        },
        "configuration": {
            "epochs": epochs,
            "precision": str(config.get("precision")),
            "autocast_dtype": str(amp_dtype),
            "num_workers": num_workers,
            "train_steps_measured": args.train_steps,
            "validation_steps_measured": args.validation_steps,
            "warmup_steps": args.warmup_steps,
            "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "max_batch_samples": sampler_kwargs["max_samples"],
            "max_batch_atoms": sampler_kwargs["max_atoms"],
            "max_batch_queries": sampler_kwargs["max_queries"],
        },
        "timing_seconds": {
            "train_data_mean": statistics.fmean(train_data_seconds),
            "train_compute_mean": statistics.fmean(train_compute_seconds),
            "train_end_to_end_mean": statistics.fmean(train_end_to_end),
            "train_end_to_end_p10": _percentile(train_end_to_end, 0.1),
            "train_end_to_end_p90": _percentile(train_end_to_end, 0.9),
            "validation_data_mean": statistics.fmean(validation_data_seconds),
            "validation_compute_mean": statistics.fmean(validation_compute_seconds),
            "validation_end_to_end_mean": statistics.fmean(validation_end_to_end),
            "train_data_only_epoch": train_data_epoch,
            "validation_data_only_epoch": validation_data_epoch,
            "train_compute_only_epoch": train_compute_epoch,
            "validation_compute_only_epoch": validation_compute_epoch,
        },
        "estimate": {
            "seconds_per_epoch": estimated_epoch_seconds,
            "total_seconds": estimated_seconds,
            "total_hours": estimated_seconds / 3600.0,
            "overlap_lower_bound_hours": epochs * lower_epoch_seconds / 3600.0,
            "serialized_upper_bound_hours": epochs * upper_epoch_seconds / 3600.0,
            "planning_range_hours": [
                epochs * lower_epoch_seconds / 3600.0,
                epochs * upper_epoch_seconds * 1.1 / 3600.0,
            ],
            "scope": "50 epochs including validation; upper planning range adds 10% to the serialized bound for checkpoint I/O and runtime variation",
        },
        "observed": {
            "train_loss_min": min(train_losses),
            "train_loss_max": max(train_losses),
            "validation_loss_min": min(validation_losses),
            "validation_loss_max": max(validation_losses),
            "train_batch_shapes": train_shapes,
            "peak_cuda_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-dir", default="data/processed/PD9E98~1")
    parser.add_argument("--train-steps", type=int, default=30)
    parser.add_argument("--validation-steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override the configured DataLoader worker count",
    )
    args = parser.parse_args()
    run_dir = resolve_run_dir(args.exp_id, create=True)
    output_path = run_dir / "stage1_timing.json"
    try:
        result = run_benchmark(args)
        exit_code = 0
    except Exception as error:
        result = {
            "completed": False,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "exp_id": args.exp_id,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        exit_code = 1
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
