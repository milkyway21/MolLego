"""EXP runner for safe inspection and native TamGen weight feasibility."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import uuid
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from molego.planner.tamgen_ar import (
    TamGenActionGenerator,
    load_tamgen_checkpoint,
)


ROOT = Path(__file__).resolve().parents[1]


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _meter_safe_globals() -> list[type]:
    classes = []
    for name in ("TimeMeter", "StopwatchMeter", "AverageMeter"):
        meter = type(name, (), {})
        meter.__module__ = "fairseq.meters"
        classes.append(meter)
    return classes


def _safe_load(path: Path) -> dict[str, Any]:
    with torch.serialization.safe_globals([Namespace, *_meter_safe_globals()]):
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise RuntimeError(f"checkpoint has no model state: {path}")
    return checkpoint


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _checkpoint_summary(
    path: Path,
    model_config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    unsafe_globals = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    checkpoint = _safe_load(path)
    state = checkpoint["model"]
    args = checkpoint.get("args")
    tensor_state = {key: value for key, value in state.items() if isinstance(value, torch.Tensor)}
    decoder_layer_keys = {
        key for key in tensor_state if key.startswith("decoder.layers.")
    }
    model = TamGenActionGenerator(**model_config)
    report = load_tamgen_checkpoint(model, state)
    loaded = set(report.loaded_source_keys)
    loaded_elements = sum(tensor_state[key].numel() for key in loaded)
    source_elements = sum(value.numel() for value in tensor_state.values())
    decoder_loaded = len(loaded & decoder_layer_keys)

    model.eval().to(device)
    generator = torch.Generator(device="cpu").manual_seed(42)
    memory = torch.randn(1, 6, model_config["stage1_dim"], generator=generator).to(device)
    with torch.no_grad():
        output = model(
            memory=memory,
            seq_tokens=torch.tensor([[0, 6, 8]], device=device),
            hotspot_type=torch.tensor([2], device=device),
            hotspot_intensity=torch.tensor([0.7], device=device),
            current_conf_energy=torch.tensor([0.0], device=device),
            current_interaction_score=torch.tensor([0.0], device=device),
            prev_action_ids=torch.tensor([0], device=device),
        )
    forward_shapes = {
        key: list(output[key].shape)
        for key in ("action_logits", "fragment_logits", "adapted_memory")
    }
    finite = all(
        bool(torch.isfinite(output[key]).all().item())
        for key in ("action_logits", "fragment_logits", "adapted_memory")
    )
    summary = {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "unsafe_globals_reported": unsafe_globals,
        "safe_load": True,
        "architecture": {
            "arch": getattr(args, "arch", None),
            "encoder_layers": getattr(args, "encoder_layers", None),
            "encoder_embed_dim": getattr(args, "encoder_embed_dim", None),
            "decoder_layers": getattr(args, "decoder_layers", None),
            "decoder_embed_dim": getattr(args, "decoder_embed_dim", None),
            "decoder_ffn_embed_dim": getattr(args, "decoder_ffn_embed_dim", None),
            "decoder_attention_heads": getattr(args, "decoder_attention_heads", None),
        },
        "source_tensor_keys": len(tensor_state),
        "source_tensor_elements": source_elements,
        "loaded_tensor_keys": len(loaded),
        "loaded_tensor_elements": loaded_elements,
        "loaded_key_fraction": len(loaded) / max(1, len(tensor_state)),
        "loaded_element_fraction": loaded_elements / max(1, source_elements),
        "decoder_layer_keys": len(decoder_layer_keys),
        "decoder_layer_loaded": decoder_loaded,
        "decoder_layer_fraction": decoder_loaded / max(1, len(decoder_layer_keys)),
        "shape_mismatches": [
            {"key": key, "source": list(source), "target": list(target)}
            for key, source, target in report.shape_mismatches
        ],
        "unused_source_keys": list(report.unused_source_keys),
        "missing_model_keys": list(report.missing_model_keys),
        "forward_ok": finite,
        "forward_shapes": forward_shapes,
        "device": str(device),
    }
    del output, memory, model, checkpoint, state, tensor_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", required=True)
    args = parser.parse_args()
    if args.exp_id != "EXP-007":
        raise ValueError("this frozen runner is registered only for EXP-007")

    config_path = ROOT / "configs/experiments/exp_007_tamgen_official_weight_smoke.yaml"
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(config, dict):
        raise RuntimeError("invalid experiment configuration")
    output_dir = ROOT / str(config["output_dir"])
    if not (output_dir / "config.snapshot.yaml").is_file():
        raise RuntimeError("EXP-007 config snapshot is missing")
    artifact_root = ROOT / str(config["artifacts"]["root"])

    archive_results = {}
    for key in ("checkpoints_archive", "gpt_archive"):
        spec = config["artifacts"][key]
        path = artifact_root / spec["filename"]
        actual_md5 = _md5(path)
        archive_results[key] = {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "expected_bytes": int(spec["bytes"]),
            "md5": actual_md5,
            "expected_md5": str(spec["md5"]),
            "valid": (
                path.stat().st_size == int(spec["bytes"])
                and actual_md5.lower() == str(spec["md5"]).lower()
            ),
        }
    if not all(item["valid"] for item in archive_results.values()):
        raise RuntimeError("official archive checksum validation failed")

    official = artifact_root / "official"
    checkpoint_paths = (
        official / "checkpoints/crossdocked_model/checkpoint_best.pt",
        official / "checkpoints/crossdock_pdb_A10/checkpoint_best.pt",
    )
    gpt_path = official / "gpt_model/checkpoint_best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = dict(config["model"])
    target_summaries = [
        _checkpoint_summary(path, model_config, device)
        for path in checkpoint_paths
    ]

    gpt_unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(gpt_path)
    gpt = _safe_load(gpt_path)
    gpt_state = gpt["model"]
    gpt_args = gpt.get("args")
    gpt_summary = {
        "path": str(gpt_path.relative_to(ROOT)),
        "bytes": gpt_path.stat().st_size,
        "unsafe_globals_reported": gpt_unsafe,
        "safe_load": True,
        "source_tensor_keys": sum(
            isinstance(value, torch.Tensor) for value in gpt_state.values()
        ),
        "embedding_shape": list(gpt_state["decoder.embed_tokens.weight"].shape),
        "dict_lines": sum(
            1 for _ in (official / "gpt_model/dict.txt").open(encoding="utf-8")
        ),
        "decoder_layers": getattr(gpt_args, "decoder_layers", None),
        "decoder_embed_dim": getattr(gpt_args, "decoder_embed_dim", None),
    }
    del gpt, gpt_state
    gc.collect()

    decoder_complete = all(
        item["decoder_layer_fraction"] == 1.0 for item in target_summaries
    )
    forward_ok = all(item["forward_ok"] for item in target_summaries)
    payload = {
        "schema_version": "1.0",
        "experiment_id": args.exp_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "repository": config["source"]["repository"],
            "zenodo_record": config["source"]["zenodo_record"],
        },
        "archive_results": archive_results,
        "target_checkpoints": target_summaries,
        "gpt_checkpoint": gpt_summary,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "uncommitted_changes": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=ROOT, text=True
                ).strip()
            ),
        },
        "feasibility": {
            "archive_valid": True,
            "safe_checkpoint_readable": True,
            "official_decoder_layers_exactly_mapped": decoder_complete,
            "bounded_native_forward_ok": forward_ok,
            "partial_transfer_feasible": decoder_complete and forward_ok,
            "direct_end_to_end_compatible": False,
            "limitations": [
                "official target vocabulary has 962 embeddings while MoLego action/fragment vocabulary has 200",
                "official 3D encoder weights are not loaded into the distinct MoLego Stage-1 world model",
                "MoLego action, fragment, geometry, and selection heads remain randomly initialized",
                "forward finiteness is an engineering smoke and not a molecular-quality result",
            ],
        },
        "scientific_performance_claim": False,
    }
    _atomic_json(output_dir / "smoke_tamgen_weights.json", payload)
    _atomic_json(output_dir / "run_metadata.json", {
        "experiment_id": args.exp_id,
        "command": "python scripts/run_tamgen_weight_smoke.py --exp-id EXP-007",
        "config": str(config_path.relative_to(ROOT)),
        "output": "results/EXP-007/smoke_tamgen_weights.json",
        "status": "completed" if decoder_complete and forward_ok else "failed",
    })
    print(json.dumps(payload["feasibility"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
