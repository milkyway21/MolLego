"""Architect executable supervision, training, and delta checkpoint tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from molego.data.architect_stage2 import (
    ArchitectStage2Dataset,
    collate_architect_stage2,
)
from molego.planner.architect import ArchitectPlanner
from molego.planner.architect_vocab import ArchitectVocabulary
from molego.planner.fragment_database import build_comprehensive_vocab
from molego.planner.fragment_vocab import FragmentVocabulary
from molego.training.architect_stage2 import (
    ArchitectStage2Trainer,
    load_architect_delta_checkpoint,
    save_architect_delta_checkpoint,
)


def _vocab() -> ArchitectVocabulary:
    source = FragmentVocabulary()
    build_comprehensive_vocab(source, generate_conformers=False)
    return ArchitectVocabulary.from_fragment_vocabulary(source)


def _record(vocab: ArchitectVocabulary) -> dict:
    carbon = vocab.id_for_smiles("C")
    return {
        "sample_id": "fixture-1",
        "atom_types": torch.tensor([6, 7, 8]),
        "coords": torch.zeros(3, 3),
        "features": torch.zeros(3, 6),
        "initial_smiles": None,
        "hotspot_type": 2,
        "hotspot_intensity": 0.7,
        "actions": [
            {
                "chemical_action": "add_hydrophobic",
                "operation": "ATTACH_FRAGMENT",
                "fragment_id": carbon,
                "fragment_smiles": "C",
                "fragment_atom": 0,
                "bond_type": 1,
            },
            {
                "chemical_action": "terminate",
                "operation": "TERMINATE",
            },
        ],
    }


class _Stage1(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(6, 16)

    def forward(self, atom_types, coords, features, mask=None):
        return {"node_features": self.projection(features)}


def _model(vocab: ArchitectVocabulary) -> ArchitectPlanner:
    return ArchitectPlanner(
        stage1_dim=16,
        memory_dim=8,
        decoder_dim=32,
        vocab_size=len(vocab),
        num_layers=1,
        num_heads=4,
        ffn_dim=128,
        replacement_atomic_nums=(6, 7, 8),
    )


def test_architect_dataset_replays_actions_and_builds_shifted_histories() -> None:
    vocab = _vocab()
    sample = ArchitectStage2Dataset([_record(vocab)], vocabulary=vocab)[0]

    assert sample["scientific_supervision"] is False
    assert sample["label_source"] == "architect_executable_fixture"
    assert sample["replay_final_smiles"] == "C"
    assert sample["fragment_tokens"].tolist()[0] == vocab.bos_id
    assert sample["fragment_labels"].tolist()[1] == -100
    assert len(sample["validated_actions"]) == 2

    batch = collate_architect_stage2([sample, sample])
    assert batch["operation_tokens"].shape == (2, 2)
    assert batch["memory_key_padding_mask"].sum().item() == 0
    assert batch["scientific_supervision"] == [False, False]


def test_architect_dataset_rejects_non_executable_fixture() -> None:
    vocab = _vocab()
    record = _record(vocab)
    record["initial_smiles"] = "CC"
    record["actions"] = [{
        "chemical_action": "close_ring",
        "operation": "CLOSE_RING",
        "parent_atom": 0,
        "secondary_atom": 1,
    }]

    with pytest.raises(ValueError, match="not executable"):
        ArchitectStage2Dataset([record], vocabulary=vocab)


def test_architect_trainer_updates_only_non_backbone_parameters() -> None:
    vocab = _vocab()
    stage1 = _Stage1()
    model = _model(vocab)
    batch = collate_architect_stage2([
        ArchitectStage2Dataset([_record(vocab)], vocabulary=vocab)[0]
    ])
    trainer = ArchitectStage2Trainer(
        world_model=stage1,
        planner=model,
        device="cpu",
        learning_rate=1e-3,
        stage1_trained=False,
        allow_untrained_stage1=True,
    )
    backbone_before = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
        if key.startswith("backbone.")
    }

    metrics = trainer.train_batch(batch)

    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["updated_parameter_count"] > 0
    assert metrics["backbone_gradient_count"] == 0
    assert all(not parameter.requires_grad for parameter in stage1.parameters())
    assert all(
        torch.equal(value, model.state_dict()[key])
        for key, value in backbone_before.items()
    )


def test_architect_trainer_requires_trained_stage1_by_default() -> None:
    with pytest.raises(ValueError, match="trained Stage-1"):
        ArchitectStage2Trainer(
            world_model=_Stage1(),
            planner=_model(_vocab()),
            device="cpu",
            stage1_trained=False,
        )


def test_architect_delta_checkpoint_roundtrip_and_vocab_guard(
    tmp_path: Path,
) -> None:
    vocab = _vocab()
    source_model = _model(vocab)
    stage1 = _Stage1()
    path = tmp_path / "architect_delta.pt"
    save_architect_delta_checkpoint(
        path,
        world_model=stage1,
        planner=source_model,
        vocabulary=vocab,
        stage1_trained=False,
        official_checkpoint_path=None,
        mapping_report=None,
        metadata={"scientific_supervision": False},
    )
    restored = _model(vocab)
    restored.backbone.load_state_dict(source_model.backbone.state_dict())

    report = load_architect_delta_checkpoint(
        path,
        planner=restored,
        vocabulary=vocab,
        world_model=_Stage1(),
    )

    assert report["architecture"] == "architect"
    assert report["stage1_trained"] is False
    assert report["vocabulary_hash"] == vocab.vocabulary_hash
    for key, value in source_model.state_dict().items():
        if not key.startswith("backbone."):
            assert torch.equal(value, restored.state_dict()[key])

    manifest = vocab.to_manifest()
    manifest["tokens"][0]["name"] = "tampered"
    with pytest.raises(ValueError, match="vocabulary"):
        load_architect_delta_checkpoint(
            path,
            planner=_model(vocab),
            vocabulary=ArchitectVocabulary.from_manifest({
                **manifest,
                "vocabulary_hash": ArchitectVocabulary._compute_hash({
                    key: value for key, value in manifest.items()
                    if key != "vocabulary_hash"
                }),
            }),
        )


def test_architect_delta_checkpoint_rejects_wrong_frozen_backbone(
    tmp_path: Path,
) -> None:
    vocab = _vocab()
    source_model = _model(vocab)
    path = tmp_path / "architect_delta.pt"
    save_architect_delta_checkpoint(
        path,
        world_model=_Stage1(),
        planner=source_model,
        vocabulary=vocab,
        stage1_trained=False,
        official_checkpoint_path=None,
        mapping_report=None,
    )
    wrong_model = _model(vocab)

    with pytest.raises(ValueError, match="backbone"):
        load_architect_delta_checkpoint(
            path,
            planner=wrong_model,
            vocabulary=vocab,
        )
