"""Stage-2 action-level AR dataset backed by deterministic pseudo labels."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..core.fragment_token import ChemicalAction
from .dataset import PseudoTrajectoryBuilder


class Stage2DatasetV2(Dataset):
    """Join frozen Stage-1 pocket tensors with pseudo graph-growth labels."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        fragment_vocab_size: int = 200,
        builder: PseudoTrajectoryBuilder | None = None,
    ) -> None:
        if fragment_vocab_size < 119:
            raise ValueError("fragment_vocab_size must represent atomic numbers")
        self.records = list(records)
        self.fragment_vocab_size = fragment_vocab_size
        self.builder = builder or PseudoTrajectoryBuilder()
        self._action_ids = {action: index for index, action in enumerate(ChemicalAction)}
        if not self.records:
            raise ValueError("Stage2DatasetV2 requires at least one record")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        for key in ("smiles", "atom_types", "coords", "features"):
            if key not in record:
                raise KeyError(f"Stage-2 record is missing {key!r}")
        trajectory = self.builder.build(str(record["smiles"]))
        fragment_labels = torch.tensor(
            [step.atomic_num for step in trajectory.steps], dtype=torch.long
        )
        seq_tokens = torch.cat((torch.zeros(1, dtype=torch.long), fragment_labels[:-1]))
        action_labels = torch.tensor(
            [self._action_ids[step.chemical_action] for step in trajectory.steps],
            dtype=torch.long,
        )
        return {
            "sample_id": str(record.get("sample_id", index)),
            "atom_types": torch.as_tensor(record["atom_types"], dtype=torch.long),
            "coords": torch.as_tensor(record["coords"], dtype=torch.float32),
            "features": torch.as_tensor(record["features"], dtype=torch.float32),
            "seq_tokens": seq_tokens,
            "action_labels": action_labels,
            "fragment_labels": fragment_labels,
            "prev_actions": action_labels[0].clone().long(),
            "hotspot_type": torch.tensor(record.get("hotspot_type", 0), dtype=torch.long),
            "hotspot_intensity": torch.tensor(record.get("hotspot_intensity", 0.0), dtype=torch.float32),
            "conf_energy": torch.tensor(record.get("conf_energy", 0.0), dtype=torch.float32),
            "interaction_score": torch.tensor(record.get("interaction_score", 0.0), dtype=torch.float32),
            "pseudo_supervision": True,
            "label_source": trajectory.label_source,
            "trajectory": trajectory,
        }


def build_stage2_dataset(
    source: Sequence[Mapping[str, Any]] | str | Path,
    *,
    fragment_vocab_size: int = 200,
) -> Stage2DatasetV2:
    """Build from records or a read-only JSON/JSONL manifest."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.stat().st_size > 100_000_000:
            raise ValueError("Stage-2 manifest is too large")
        if path.suffix == ".jsonl":
            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line
            ]
        else:
            records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
            raise ValueError("Stage-2 manifest must contain a list of objects")
    else:
        records = list(source)
    return Stage2DatasetV2(records, fragment_vocab_size=fragment_vocab_size)


def collate_stage2(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad pocket and action sequences to the Stage2Trainer contract."""
    if not batch:
        raise ValueError("cannot collate an empty Stage-2 batch")
    batch_size = len(batch)
    max_atoms = max(item["atom_types"].shape[0] for item in batch)
    max_steps = max(item["seq_tokens"].shape[0] for item in batch)
    feature_dim = batch[0]["features"].shape[-1]
    atom_types = torch.zeros(batch_size, max_atoms, dtype=torch.long)
    coords = torch.zeros(batch_size, max_atoms, 3, dtype=torch.float32)
    features = torch.zeros(batch_size, max_atoms, feature_dim, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_atoms, dtype=torch.bool)
    seq_tokens = torch.zeros(batch_size, max_steps, dtype=torch.long)
    action_labels = torch.full((batch_size, max_steps), -100, dtype=torch.long)
    fragment_labels = torch.full((batch_size, max_steps), -100, dtype=torch.long)
    for row, item in enumerate(batch):
        atoms = item["atom_types"].shape[0]
        steps = item["seq_tokens"].shape[0]
        if item["features"].shape[-1] != feature_dim:
            raise ValueError("feature dimensions must match within a batch")
        atom_types[row, :atoms] = item["atom_types"]
        coords[row, :atoms] = item["coords"]
        features[row, :atoms] = item["features"]
        mask[row, :atoms] = True
        seq_tokens[row, :steps] = item["seq_tokens"]
        action_labels[row, :steps] = item["action_labels"]
        fragment_labels[row, :steps] = item["fragment_labels"]
    result: dict[str, Any] = {
        "sample_id": [item["sample_id"] for item in batch],
        "atom_types": atom_types,
        "coords": coords,
        "features": features,
        "mask": mask,
        "seq_tokens": seq_tokens,
        "action_labels": action_labels,
        "fragment_labels": fragment_labels,
        "pseudo_supervision": [item["pseudo_supervision"] for item in batch],
        "label_source": [item["label_source"] for item in batch],
        "trajectory": [item["trajectory"] for item in batch],
    }
    scalar_names = (
        "prev_actions", "hotspot_type", "hotspot_intensity",
        "conf_energy", "interaction_score",
    )
    result.update({
        name: torch.stack([item[name] for item in batch]) for name in scalar_names
    })
    return result
