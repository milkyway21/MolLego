"""Frozen-Stage1 training and delta checkpoints for Architect."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..planner.architect import ArchitectPlanner, architect_backbone_sha256
from ..planner.architect_vocab import ArchitectVocabulary
from ..planner.tamgen_ar import freeze_stage1


ARCHITECT_CHECKPOINT_SCHEMA_VERSION = "1.0"
IGNORE_INDEX = -100


def _masked_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor | None:
    if not bool((labels != IGNORE_INDEX).any()):
        return None
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def compute_architect_loss(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    loss_weights: Mapping[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute masked losses for Architect's structured action heads."""
    weights = {
        "operation": 1.0,
        "intent": 0.5,
        "fragment": 1.0,
        "bond_type": 0.25,
        "replacement": 0.25,
        **dict(loss_weights or {}),
    }
    pairs = {
        "operation": ("operation_logits", "operation_labels"),
        "intent": ("intent_logits", "intent_labels"),
        "fragment": ("fragment_logits", "fragment_labels"),
        "bond_type": ("bond_type_logits", "bond_type_labels"),
        "replacement": ("replacement_logits", "replacement_labels"),
    }
    components: dict[str, torch.Tensor] = {}
    total = output["operation_logits"].sum() * 0.0
    for name, (logit_key, label_key) in pairs.items():
        component = _masked_cross_entropy(output[logit_key], batch[label_key])
        if component is not None:
            components[name] = component
            total = total + float(weights[name]) * component
    return total, components


class ArchitectStage2Trainer:
    """Train Architect adapters and heads while keeping Stage 1/backbone frozen."""

    def __init__(
        self,
        *,
        world_model: nn.Module,
        planner: ArchitectPlanner,
        device: str | torch.device = "cuda",
        learning_rate: float = 5e-5,
        weight_decay: float = 0.01,
        gradient_clip: float = 1.0,
        stage1_trained: bool,
        allow_untrained_stage1: bool = False,
        loss_weights: Mapping[str, float] | None = None,
    ) -> None:
        if not stage1_trained and not allow_untrained_stage1:
            raise ValueError(
                "Architect training requires a trained Stage-1 checkpoint; "
                "set allow_untrained_stage1 only for an engineering smoke"
            )
        if learning_rate <= 0 or weight_decay < 0 or gradient_clip <= 0:
            raise ValueError("invalid Architect optimizer configuration")
        self.device = torch.device(device)
        self.world_model = freeze_stage1(world_model).to(self.device)
        self.planner = planner.to(self.device)
        self.planner.freeze_backbone()
        self.stage1_trained = bool(stage1_trained)
        self.allow_untrained_stage1 = bool(allow_untrained_stage1)
        self.gradient_clip = float(gradient_clip)
        self.loss_weights = dict(loss_weights or {})
        trainable = [
            parameter for parameter in self.planner.parameters()
            if parameter.requires_grad
        ]
        if not trainable:
            raise ValueError("Architect has no trainable adapter/head parameters")
        self.optimizer = torch.optim.AdamW(
            trainable, lr=learning_rate, weight_decay=weight_decay
        )

    def train_batch(self, batch: Mapping[str, Any]) -> dict[str, float | int]:
        """Run one verified update and report gradient boundary evidence."""
        self.planner.train()
        self.world_model.eval()
        self.optimizer.zero_grad(set_to_none=True)
        atom_types = batch["atom_types"].to(self.device)
        coords = batch["coords"].to(self.device)
        features = batch["features"].to(self.device)
        mask = batch["mask"].to(self.device)
        with torch.no_grad():
            memory = self.world_model(atom_types, coords, features, mask)[
                "node_features"
            ]
        tensor_batch = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        output = self.planner(
            memory=memory,
            fragment_tokens=tensor_batch["fragment_tokens"],
            operation_tokens=tensor_batch["operation_tokens"],
            intent_tokens=tensor_batch["intent_tokens"],
            hotspot_type=tensor_batch["hotspot_type"],
            hotspot_intensity=tensor_batch["hotspot_intensity"],
            memory_key_padding_mask=tensor_batch["memory_key_padding_mask"],
        )
        loss, components = compute_architect_loss(
            output, tensor_batch, loss_weights=self.loss_weights
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Architect loss is not finite")
        loss.backward()
        backbone_gradient_count = sum(
            parameter.grad is not None for parameter in self.planner.backbone.parameters()
        )
        updated_parameter_count = sum(
            parameter.grad is not None
            for parameter in self.planner.parameters()
            if parameter.requires_grad
        )
        nn.utils.clip_grad_norm_(
            [parameter for parameter in self.planner.parameters() if parameter.requires_grad],
            self.gradient_clip,
        )
        self.optimizer.step()
        return {
            "loss": float(loss.detach().cpu()),
            **{
                f"{name}_loss": float(value.detach().cpu())
                for name, value in components.items()
            },
            "updated_parameter_count": int(updated_parameter_count),
            "backbone_gradient_count": int(backbone_gradient_count),
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping_payload(report: Any) -> dict[str, Any] | None:
    if report is None:
        return None
    if is_dataclass(report):
        return asdict(report)
    if isinstance(report, Mapping):
        return dict(report)
    raise TypeError("mapping_report must be a dataclass or mapping")


def save_architect_delta_checkpoint(
    path: str | Path,
    *,
    world_model: nn.Module,
    planner: ArchitectPlanner,
    vocabulary: ArchitectVocabulary,
    stage1_trained: bool,
    official_checkpoint_path: str | Path | None,
    mapping_report: Any,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save Stage 1 plus Architect delta without duplicating official backbone."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    official = Path(official_checkpoint_path) if official_checkpoint_path else None
    payload = {
        "schema_version": ARCHITECT_CHECKPOINT_SCHEMA_VERSION,
        "architecture": "architect",
        "stage1_trained": bool(stage1_trained),
        "world_model": world_model.state_dict(),
        "architect_delta": {
            key: value
            for key, value in planner.state_dict().items()
            if not key.startswith("backbone.")
        },
        "architect_config": dict(planner.export_config),
        "vocabulary_manifest": vocabulary.to_manifest(),
        "official_backbone": {
            "path": str(official) if official is not None else None,
            "sha256": _sha256(official) if official is not None else None,
            "backbone_sha256": architect_backbone_sha256(planner),
            "mapping_report": _mapping_payload(mapping_report),
        },
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, destination)
    return destination


def load_architect_delta_checkpoint(
    path: str | Path,
    *,
    planner: ArchitectPlanner,
    vocabulary: ArchitectVocabulary,
    world_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Strictly restore a delta after the caller reconstructs its frozen backbone."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Architect checkpoint must contain a mapping")
    if checkpoint.get("schema_version") != ARCHITECT_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("unsupported Architect checkpoint schema")
    if checkpoint.get("architecture") != "architect":
        raise ValueError("checkpoint architecture is not Architect")
    manifest = checkpoint.get("vocabulary_manifest")
    if not isinstance(manifest, Mapping):
        raise ValueError("Architect checkpoint has no vocabulary manifest")
    saved_vocabulary = ArchitectVocabulary.from_manifest(manifest)
    if saved_vocabulary.vocabulary_hash != vocabulary.vocabulary_hash:
        raise ValueError("Architect checkpoint vocabulary does not match runtime")
    official_backbone = checkpoint.get("official_backbone")
    if isinstance(official_backbone, Mapping):
        expected_backbone_hash = official_backbone.get("backbone_sha256")
        if (
            expected_backbone_hash is not None
            and expected_backbone_hash != architect_backbone_sha256(planner)
        ):
            raise ValueError("Architect checkpoint frozen backbone does not match runtime")
    expected = {
        key for key in planner.state_dict() if not key.startswith("backbone.")
    }
    delta = checkpoint.get("architect_delta")
    if not isinstance(delta, Mapping) or set(delta) != expected:
        raise ValueError("Architect delta tensor keys are incompatible")
    planner.load_state_dict(delta, strict=False)
    planner.freeze_backbone()
    if world_model is not None:
        stage1_state = checkpoint.get("world_model")
        if not isinstance(stage1_state, Mapping):
            raise ValueError("Architect checkpoint has no Stage-1 state")
        world_model.load_state_dict(stage1_state, strict=True)
        freeze_stage1(world_model)
    return {
        "architecture": "architect",
        "schema_version": checkpoint["schema_version"],
        "stage1_trained": bool(checkpoint.get("stage1_trained", False)),
        "vocabulary_hash": saved_vocabulary.vocabulary_hash,
        "official_backbone": official_backbone,
        "metadata": checkpoint.get("metadata", {}),
    }
