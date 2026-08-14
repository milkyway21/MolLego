"""Formal engineering smoke for the TamGen-initialized Architect Stage-2 path."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from typing import Any

import torch
from omegaconf import OmegaConf
from rdkit import Chem

from molego.constructor.action_executor import MolecularActionExecutor, snapshot_from_mol
from molego.data.architect_stage2 import (
    ArchitectStage2Dataset,
    collate_architect_stage2,
)
from molego.data.pdbbind_dataset import PDBbindDataset
from molego.design.protocol import DesignState, PocketContext
from molego.planner.architect import (
    ARCHITECT_OPERATIONS,
    ArchitectPlanner,
    architect_backbone_sha256,
    load_architect_backbone,
)
from molego.planner.architect_backend import ArchitectPlannerBackend
from molego.planner.factory import build_architect_vocabulary
from molego.training.architect_stage2 import (
    ArchitectStage2Trainer,
    load_architect_delta_checkpoint,
    save_architect_delta_checkpoint,
)
from molego.world_model.world_model import InteractionWorldModel


ROOT = Path(__file__).resolve().parents[1]


def _atomic_json(path: Path, payload: Any) -> None:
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_fixture_records(
    pocket_samples: list[dict[str, Any]],
    vocabulary,
) -> list[dict[str, Any]]:
    """Bind two real pockets to curated executable actions covering all ops."""
    if len(pocket_samples) < 2:
        raise ValueError("Architect smoke requires two valid real pockets")
    butane = vocabulary.id_for_smiles("CCCC")
    cyclobutane = vocabulary.id_for_smiles("C1CCC1")
    common = lambda sample: {
        "sample_id": str(sample["sample_id"]),
        "atom_types": sample["atom_types"],
        "coords": sample["coords"],
        "features": sample["features"],
        "hotspot_type": 2,
        "hotspot_intensity": 0.7,
    }
    first = {
        **common(pocket_samples[0]),
        "initial_smiles": None,
        "actions": [
            {
                "chemical_action": "add_hydrophobic",
                "operation": "ATTACH_FRAGMENT",
                "fragment_id": butane,
                "fragment_smiles": "CCCC",
                "fragment_atom": 0,
                "bond_type": 1,
            },
            {
                "chemical_action": "close_ring",
                "operation": "CLOSE_RING",
                "parent_atom": 0,
                "secondary_atom": 3,
                "bond_type": 1,
            },
            {
                "chemical_action": "fuse_ring",
                "operation": "FUSE_RING",
                "fragment_id": cyclobutane,
                "fragment_smiles": "C1CCC1",
                "target_ring_atoms": [0, 1],
                "fragment_ring_atoms": [0, 1],
            },
            {"chemical_action": "terminate", "operation": "TERMINATE"},
        ],
    }
    second = {
        **common(pocket_samples[1]),
        "initial_smiles": "C1CCC1",
        "actions": [
            {
                "chemical_action": "spiro_connect",
                "operation": "SPIRO_CONNECT",
                "fragment_id": cyclobutane,
                "fragment_smiles": "C1CCC1",
                "parent_atom": 0,
                "fragment_atom": 0,
            },
            {
                "chemical_action": "replace_atom",
                "operation": "REPLACE_ATOM",
                "parent_atom": 1,
                "replacement_atomic_num": 7,
            },
            {"chemical_action": "terminate", "operation": "TERMINATE"},
        ],
    }
    return [first, second]


def _real_pocket_samples(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    dataset = PDBbindDataset(
        config["data"]["root"],
        cutoff=float(config["data"].get("pocket_cutoff", 10.0)),
        max_atoms=int(config["data"].get("max_pocket_atoms", 512)),
        max_samples=int(config["data"].get("scan_samples", 16)),
        max_query_points=int(config["data"].get("max_query_points", 512)),
    )
    samples: list[dict[str, Any]] = []
    exclusions: list[str] = []
    for index in range(len(dataset)):
        try:
            sample = dataset[index]
        except Exception as error:
            exclusions.append(f"index={index}:{type(error).__name__}:{error}")
            continue
        samples.append(sample)
        if len(samples) == 2:
            break
    if len(samples) < 2:
        raise RuntimeError("fewer than two valid PDBbind samples were found")
    return samples, exclusions


def _git_value(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
    ).strip()


def run(exp_id: str, config_path: Path) -> dict[str, Any]:
    if exp_id != "EXP-013":
        raise ValueError("this registered runner is pinned to EXP-013")
    output_dir = ROOT / "results" / exp_id
    reservation = output_dir / ".architect_reservation"
    if output_dir.exists():
        existing = set(output_dir.iterdir())
        if existing != {reservation} or reservation.read_text(
            encoding="utf-8"
        ).strip() != exp_id:
            raise FileExistsError(
                f"formal result directory already exists: {output_dir}"
            )
    else:
        output_dir.mkdir(parents=True)
    (output_dir / "checkpoints").mkdir()
    (output_dir / "logs").mkdir()
    started = datetime.now(timezone.utc).isoformat()
    started_timer = time.perf_counter()
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError("Architect EXP config must resolve to an object")
    OmegaConf.save(OmegaConf.create(config), output_dir / "config.snapshot.yaml")
    seed = int(config["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("EXP-013 requires CUDA")
    official_path = ROOT / config["official_checkpoint"]
    if not official_path.is_file():
        raise FileNotFoundError(official_path)

    try:
        samples, exclusions = _real_pocket_samples(config)
        vocabulary = build_architect_vocabulary()
        fixture_records = build_fixture_records(samples, vocabulary)
        dataset = ArchitectStage2Dataset(
            fixture_records,
            vocabulary=vocabulary,
            replacement_atomic_nums=config["architect"]["replacement_atomic_nums"],
        )
        covered_operations = sorted({
            action["operation"]
            for index in range(len(dataset))
            for action in dataset[index]["validated_actions"]
        })
        expected_operations = sorted(operation.value for operation in ARCHITECT_OPERATIONS)
        if covered_operations != expected_operations:
            raise RuntimeError("fixture replay does not cover every graph operation")
        batch = collate_architect_stage2([dataset[index] for index in range(len(dataset))])

        world_model = InteractionWorldModel(**config["stage1_model"])
        planner = ArchitectPlanner(vocab_size=len(vocabulary), **config["architect"])
        mapping = load_architect_backbone(planner, official_path, strict=True)
        if len(mapping.loaded_source_keys) != 240:
            raise RuntimeError(
                f"expected 240 official decoder tensors, got {len(mapping.loaded_source_keys)}"
            )
        backbone_before = architect_backbone_sha256(planner)
        trainable_probe_before = planner.operation_head.weight.detach().clone()
        trainer = ArchitectStage2Trainer(
            world_model=world_model,
            planner=planner,
            device=device,
            learning_rate=float(config["training"]["learning_rate"]),
            weight_decay=float(config["training"]["weight_decay"]),
            gradient_clip=float(config["training"]["gradient_clip"]),
            stage1_trained=False,
            allow_untrained_stage1=True,
        )
        train_metrics = trainer.train_batch(batch)
        backbone_after = architect_backbone_sha256(planner)
        trainable_changed = not torch.equal(
            trainable_probe_before.cpu(), planner.operation_head.weight.detach().cpu()
        )
        if backbone_before != backbone_after:
            raise RuntimeError("frozen TamGen backbone changed during training")
        if not trainable_changed or train_metrics["backbone_gradient_count"] != 0:
            raise RuntimeError("Architect gradient/update boundary failed")

        planner.eval()
        with torch.no_grad():
            first_memory = world_model(
                batch["atom_types"][0:1].to(device),
                batch["coords"][0:1].to(device),
                batch["features"][0:1].to(device),
                batch["mask"][0:1].to(device),
            )["node_features"]
        parent_state = DesignState(
            branch_id="B00",
            step=0,
            molecule=snapshot_from_mol(Chem.MolFromSmiles("C1CCC1")),
            pocket=PocketContext(pocket_id=str(samples[0]["sample_id"])),
        )
        backend = ArchitectPlannerBackend(
            planner=planner,
            vocabulary=vocabulary,
            runtime_context_provider=lambda state: {
                "memory": first_memory,
                "memory_key_padding_mask": (~batch["mask"][0:1]).to(device),
                "temperature": float(config["generation"]["temperature"]),
                "top_p": float(config["generation"]["top_p"]),
            },
            max_keep=int(config["generation"]["max_keep"]),
        )
        actions = backend.propose(
            parent_state,
            history=(),
            num_proposals=int(config["generation"]["num_proposals"]),
        )
        executor = MolecularActionExecutor()
        observations = [
            executor.execute(parent_state, action, f"B{index + 1:02d}")
            for index, action in enumerate(actions)
        ]
        successful = [
            observation for observation in observations
            if observation.child_state is not None
        ]
        if len({item.child_branch_id for item in successful}) < 2:
            raise RuntimeError("Architect did not produce two executable child branches")
        decisions = backend.decide(parent_state, observations, history=())
        trace_records = [
            {
                "trace_schema_version": "1.0",
                "architecture": "architect",
                "scientific_result": False,
                "proposal": action.to_dict(),
                "observation": observation.to_dict(),
                "decision": decision.to_dict(),
            }
            for action, observation, decision in zip(actions, observations, decisions)
        ]
        trace_jsonl = output_dir / "generation_trace.jsonl"
        with trace_jsonl.open("x", encoding="utf-8") as handle:
            for record in trace_records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        _atomic_json(output_dir / "generation_trace.json", trace_records)

        delta_path = output_dir / "checkpoints" / "architect_delta.pt"
        save_architect_delta_checkpoint(
            delta_path,
            world_model=world_model,
            planner=planner,
            vocabulary=vocabulary,
            stage1_trained=False,
            official_checkpoint_path=official_path,
            mapping_report=mapping,
            metadata={
                "experiment_id": exp_id,
                "scientific_supervision": False,
                "engineering_smoke": True,
            },
        )
        restored_planner = ArchitectPlanner(
            vocab_size=len(vocabulary), **config["architect"]
        )
        restored_mapping = load_architect_backbone(
            restored_planner, official_path, strict=True
        )
        restored_world_model = InteractionWorldModel(**config["stage1_model"])
        restore_report = load_architect_delta_checkpoint(
            delta_path,
            planner=restored_planner,
            vocabulary=vocabulary,
            world_model=restored_world_model,
        )
        checkpoint_reload_ok = (
            len(restored_mapping.loaded_source_keys) == 240
            and architect_backbone_sha256(restored_planner) == backbone_after
            and torch.equal(
                restored_planner.operation_head.weight.cpu(),
                planner.operation_head.weight.detach().cpu(),
            )
        )
        if not checkpoint_reload_ok:
            raise RuntimeError("Architect delta checkpoint roundtrip failed")

        smoke = {
            "experiment_id": exp_id,
            "completed": True,
            "scientific_result": False,
            "scientific_supervision": False,
            "stage1_trained": False,
            "engineering_smoke": True,
            "real_pocket_ids": [str(sample["sample_id"]) for sample in samples],
            "real_pocket_atom_counts": [int(sample["atom_types"].shape[0]) for sample in samples],
            "excluded_scan_entries": exclusions,
            "vocabulary_size": len(vocabulary),
            "vocabulary_hash": vocabulary.vocabulary_hash,
            "covered_operations": covered_operations,
            "fixture_replay_ok": covered_operations == expected_operations,
            "official_checkpoint": str(official_path.relative_to(ROOT)),
            "official_checkpoint_sha256": _sha256_file(official_path),
            "official_decoder_loaded": len(mapping.loaded_source_keys),
            "official_decoder_missing": len(mapping.missing_backbone_keys),
            "official_decoder_shape_mismatches": len(mapping.shape_mismatches),
            "backbone_sha256_before": backbone_before,
            "backbone_sha256_after": backbone_after,
            "backbone_unchanged": backbone_before == backbone_after,
            "trainable_probe_changed": trainable_changed,
            "train_metrics": train_metrics,
            "proposal_count": len(actions),
            "executable_child_branch_count": len(successful),
            "unique_child_branch_count": len({item.child_branch_id for item in successful}),
            "checkpoint_reload_ok": checkpoint_reload_ok,
            "checkpoint_restore": restore_report,
            "trace_records": len(trace_records),
            "elapsed_sec": time.perf_counter() - started_timer,
        }
        _atomic_json(output_dir / "smoke_architect_stage2.json", smoke)
        completed = True
        return smoke
    except Exception as error:
        completed = False
        failure = {
            "experiment_id": exp_id,
            "completed": False,
            "scientific_result": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_sec": time.perf_counter() - started_timer,
        }
        _atomic_json(output_dir / "smoke_architect_stage2.json", failure)
        raise
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        metadata = {
            "experiment_id": exp_id,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "completed": completed,
            "scientific_result": False,
            "git_branch": _git_value("branch", "--show-current"),
            "git_commit": _git_value("rev-parse", "HEAD"),
            "git_dirty": bool(_git_value("status", "--porcelain")),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        _atomic_json(output_dir / "run_metadata.json", metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", required=True)
    parser.add_argument(
        "--config",
        default="configs/experiments/exp_013_architect_stage2_smoke.yaml",
    )
    args = parser.parse_args()
    smoke = run(args.exp_id, ROOT / args.config)
    print(json.dumps(smoke, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
