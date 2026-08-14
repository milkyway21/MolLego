"""Stable model-selection boundary for Stage 2 architectures."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any
import warnings

import torch.nn as nn

from .architect import (
    ArchitectBackboneLoadReport,
    ArchitectPlanner,
    load_architect_backbone,
)
from .architect_vocab import ArchitectVocabulary
from .fragment_database import build_comprehensive_vocab
from .fragment_vocab import FragmentVocabulary
from .molecular_planner import MolecularPlanner


@dataclass(frozen=True)
class Stage2ModelBundle:
    """Stage-2 model plus architecture-specific immutable runtime assets."""

    architecture: str
    model: nn.Module
    vocabulary: ArchitectVocabulary | None = None
    backbone_report: ArchitectBackboneLoadReport | None = None


def build_architect_vocabulary() -> ArchitectVocabulary:
    """Build Architect's stable vocabulary from MoLego's current fragment DB."""
    source = FragmentVocabulary()
    build_comprehensive_vocab(source, generate_conformers=False)
    return ArchitectVocabulary.from_fragment_vocabulary(source)


def normalize_stage2_configuration(config: dict[str, Any]) -> dict[str, Any]:
    """Separate architecture from transport and migrate the old mixed setting."""
    normalized = deepcopy(config)
    backend = normalized.setdefault("planner_backend", {"name": "local_ar"})
    if backend.get("name") == "tamgen_ar":
        warnings.warn(
            "planner_backend=tamgen_ar is deprecated; use "
            "stage2_model=architect with planner_backend=local_ar",
            DeprecationWarning,
            stacklevel=2,
        )
        compatible_keys = {
            "stage1_dim", "memory_dim", "decoder_dim", "num_layers",
            "num_heads", "ffn_dim", "dropout", "num_hotspot_types",
            "max_sequence_length", "replacement_atomic_nums",
            "fragment_top_k", "candidate_pool_size",
        }
        normalized["stage2_model"] = {
            "name": "architect",
            "official_checkpoint_path": backend.get("checkpoint_path"),
            "checkpoint_strict": backend.get("checkpoint_strict", False),
            "model": {
                key: value for key, value in dict(backend.get("model", {})).items()
                if key in compatible_keys
            },
        }
        normalized["planner_backend"] = {
            key: value
            for key, value in backend.items()
            if key not in {"checkpoint_path", "checkpoint_strict", "model"}
        }
        normalized["planner_backend"]["name"] = "local_ar"
    normalized.setdefault("stage2_model", {"name": "legacy_ar"})
    return normalized


def build_stage2_model(
    stage2_config: dict[str, Any] | None,
    *,
    legacy_model_config: dict[str, Any] | None = None,
) -> Stage2ModelBundle:
    """Build Architect or the existing AR planner from an explicit model ID."""
    config = dict(stage2_config or {"name": "legacy_ar"})
    name = config.get("name", "legacy_ar")
    if name == "legacy_ar":
        return Stage2ModelBundle(
            architecture=name,
            model=MolecularPlanner(**dict(legacy_model_config or {})),
        )
    if name != "architect":
        raise ValueError(f"unsupported Stage-2 model: {name!r}")
    vocabulary = build_architect_vocabulary()
    model_config = dict(config.get("model", {}))
    configured_vocab_size = model_config.pop("vocab_size", len(vocabulary))
    if int(configured_vocab_size) != len(vocabulary):
        raise ValueError(
            "Architect vocab_size must match the hash-addressed runtime vocabulary"
        )
    model = ArchitectPlanner(vocab_size=len(vocabulary), **model_config)
    checkpoint_path = config.get("official_checkpoint_path")
    report = None
    if checkpoint_path:
        report = load_architect_backbone(
            model,
            checkpoint_path,
            strict=bool(config.get("checkpoint_strict", True)),
        )
    return Stage2ModelBundle(
        architecture=name,
        model=model,
        vocabulary=vocabulary,
        backbone_report=report,
    )
