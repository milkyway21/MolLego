"""Executable, explicitly non-scientific supervision for Architect Stage 2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

from rdkit import Chem
import torch
from torch.utils.data import Dataset

from ..constructor.action_executor import MolecularActionExecutor, snapshot_from_mol
from ..core.fragment_token import ChemicalAction
from ..design.protocol import (
    BuildStatus,
    DesignState,
    GraphOperation,
    InteractionStateDelta,
    MolecularAction,
    MoleculeSnapshot,
    PocketContext,
)
from ..planner.architect import ARCHITECT_ATTACH_INTENTS, ARCHITECT_OPERATIONS
from ..planner.architect_vocab import ArchitectVocabulary


ARCHITECT_FIXTURE_SCHEMA_VERSION = "1.0"
ARCHITECT_LABEL_SOURCE = "architect_executable_fixture"
IGNORE_INDEX = -100


class ArchitectStage2Dataset(Dataset):
    """Build shifted Architect targets only from actions that RDKit can replay."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        vocabulary: ArchitectVocabulary,
        replacement_atomic_nums: Sequence[int] = (6, 7, 8, 9, 15, 16, 17, 35, 53),
    ) -> None:
        if not records:
            raise ValueError("ArchitectStage2Dataset requires at least one record")
        self.vocabulary = vocabulary
        self.replacement_atomic_nums = tuple(int(value) for value in replacement_atomic_nums)
        self._samples = tuple(
            self._build_sample(record, index) for index, record in enumerate(records)
        )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._samples[index]

    def _build_sample(
        self, record: Mapping[str, Any], record_index: int
    ) -> dict[str, Any]:
        for key in ("atom_types", "coords", "features", "actions"):
            if key not in record:
                raise KeyError(f"Architect fixture is missing {key!r}")
        raw_actions = record["actions"]
        if not isinstance(raw_actions, Sequence) or isinstance(raw_actions, (str, bytes)):
            raise TypeError("Architect fixture actions must be a sequence")
        if not raw_actions:
            raise ValueError("Architect fixture requires at least one action")
        initial_smiles = record.get("initial_smiles")
        if initial_smiles:
            mol = Chem.MolFromSmiles(str(initial_smiles))
            if mol is None:
                raise ValueError("Architect fixture initial_smiles is invalid")
            molecule = snapshot_from_mol(mol)
        else:
            molecule = MoleculeSnapshot()
        state = DesignState(
            branch_id="FIXTURE_ROOT",
            step=0,
            molecule=molecule,
            pocket=PocketContext(pocket_id=str(record.get("sample_id", record_index))),
        )
        executor = MolecularActionExecutor()
        actions: list[MolecularAction] = []
        for step_index, raw_action in enumerate(raw_actions):
            if not isinstance(raw_action, Mapping):
                raise TypeError("Architect fixture action must be an object")
            action = self._action_from_fixture(raw_action, state.branch_id, step_index)
            observation = executor.execute(
                state, action, child_branch_id=f"FIXTURE_{step_index + 1}"
            )
            if observation.build_status not in {
                BuildStatus.SUCCESS, BuildStatus.TERMINATED
            } or observation.child_state is None:
                detail = "; ".join(observation.errors) or observation.build_status.value
                raise ValueError(
                    f"Architect fixture action {step_index} is not executable: {detail}"
                )
            actions.append(action)
            state = observation.child_state
            if observation.build_status == BuildStatus.TERMINATED and (
                step_index + 1 != len(raw_actions)
            ):
                raise ValueError("Architect fixture contains actions after TERMINATE")

        operation_labels = [ARCHITECT_OPERATIONS.index(action.operation) for action in actions]
        intent_labels = [
            ARCHITECT_ATTACH_INTENTS.index(action.chemical_action)
            if action.chemical_action in ARCHITECT_ATTACH_INTENTS else IGNORE_INDEX
            for action in actions
        ]
        fragment_labels = [
            int(action.fragment_id) if action.fragment_id is not None else IGNORE_INDEX
            for action in actions
        ]
        bond_labels = [
            action.bond_type - 1
            if action.operation in {
                GraphOperation.ATTACH_FRAGMENT, GraphOperation.CLOSE_RING
            } else IGNORE_INDEX
            for action in actions
        ]
        replacement_labels = [
            self.replacement_atomic_nums.index(action.replacement_atomic_num)
            if action.replacement_atomic_num in self.replacement_atomic_nums
            else IGNORE_INDEX
            for action in actions
        ]
        fragment_history = [
            self.vocabulary.pad_id if value == IGNORE_INDEX else value
            for value in fragment_labels[:-1]
        ]
        operation_history = operation_labels[:-1]
        intent_history = [
            len(ARCHITECT_ATTACH_INTENTS) if value == IGNORE_INDEX else value
            for value in intent_labels[:-1]
        ]
        return {
            "sample_id": str(record.get("sample_id", record_index)),
            "atom_types": torch.as_tensor(record["atom_types"], dtype=torch.long),
            "coords": torch.as_tensor(record["coords"], dtype=torch.float32),
            "features": torch.as_tensor(record["features"], dtype=torch.float32),
            "fragment_tokens": torch.tensor(
                [self.vocabulary.bos_id, *fragment_history], dtype=torch.long
            ),
            "operation_tokens": torch.tensor(
                [len(ARCHITECT_OPERATIONS), *operation_history], dtype=torch.long
            ),
            "intent_tokens": torch.tensor(
                [len(ARCHITECT_ATTACH_INTENTS), *intent_history], dtype=torch.long
            ),
            "operation_labels": torch.tensor(operation_labels, dtype=torch.long),
            "intent_labels": torch.tensor(intent_labels, dtype=torch.long),
            "fragment_labels": torch.tensor(fragment_labels, dtype=torch.long),
            "bond_type_labels": torch.tensor(bond_labels, dtype=torch.long),
            "replacement_labels": torch.tensor(replacement_labels, dtype=torch.long),
            "hotspot_type": torch.tensor(record.get("hotspot_type", 0), dtype=torch.long),
            "hotspot_intensity": torch.tensor(
                record.get("hotspot_intensity", 0.0), dtype=torch.float32
            ),
            "scientific_supervision": False,
            "label_source": ARCHITECT_LABEL_SOURCE,
            "validated_actions": tuple(action.to_dict() for action in actions),
            "replay_final_smiles": state.molecule.canonical_smiles,
        }

    def _action_from_fixture(
        self,
        raw: Mapping[str, Any],
        branch_id: str,
        step_index: int,
    ) -> MolecularAction:
        allowed = {
            "chemical_action", "operation", "target_hotspot_id", "parent_atom",
            "secondary_atom", "fragment_id", "fragment_smiles", "fragment_atom",
            "bond_type", "replacement_atomic_num", "target_ring_atoms",
            "fragment_ring_atoms", "expected_effects", "metadata",
            "target_opportunity_ids", "expected_interaction_delta",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown Architect fixture fields: {sorted(unknown)}")
        operation = GraphOperation(raw["operation"])
        chemical_action = ChemicalAction(raw["chemical_action"])
        fragment_smiles = raw.get("fragment_smiles")
        fragment_id = raw.get("fragment_id")
        if fragment_smiles is not None:
            expected_id = self.vocabulary.id_for_smiles(str(fragment_smiles))
            if fragment_id is None:
                fragment_id = expected_id
            elif int(fragment_id) != expected_id:
                raise ValueError("Architect fixture fragment ID/SMILES mismatch")
        if fragment_id is not None:
            self.vocabulary.token(int(fragment_id))
        return MolecularAction(
            proposal_id=f"FIXTURE_ACTION_{step_index}",
            branch_id=branch_id,
            chemical_action=chemical_action,
            operation=operation,
            target_hotspot_id=raw.get("target_hotspot_id"),
            parent_atom=raw.get("parent_atom"),
            secondary_atom=raw.get("secondary_atom"),
            fragment_id=str(fragment_id) if fragment_id is not None else None,
            fragment_smiles=str(fragment_smiles) if fragment_smiles is not None else None,
            fragment_atom=int(raw.get("fragment_atom", 0)),
            bond_type=int(raw.get("bond_type", 1)),
            replacement_atomic_num=raw.get("replacement_atomic_num"),
            target_ring_atoms=tuple(raw.get("target_ring_atoms", ())),
            fragment_ring_atoms=tuple(raw.get("fragment_ring_atoms", ())),
            expected_effects=tuple(raw.get("expected_effects", ())),
            target_opportunity_ids=tuple(raw.get("target_opportunity_ids", ())),
            expected_interaction_delta=(
                InteractionStateDelta.from_dict(raw["expected_interaction_delta"])
                if raw.get("expected_interaction_delta") is not None
                else None
            ),
            metadata=dict(raw.get("metadata", {})),
        )


def build_architect_stage2_dataset(
    source: Sequence[Mapping[str, Any]] | str | Path,
    *,
    vocabulary: ArchitectVocabulary,
    replacement_atomic_nums: Sequence[int] = (6, 7, 8, 9, 15, 16, 17, 35, 53),
) -> ArchitectStage2Dataset:
    """Load a bounded JSON/JSONL fixture manifest without modifying its source."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.stat().st_size > 100_000_000:
            raise ValueError("Architect fixture manifest is too large")
        text = path.read_text(encoding="utf-8")
        records = (
            [json.loads(line) for line in text.splitlines() if line.strip()]
            if path.suffix.lower() == ".jsonl"
            else json.loads(text)
        )
        if not isinstance(records, list) or not all(
            isinstance(record, dict) for record in records
        ):
            raise ValueError("Architect fixture manifest must be a list of objects")
    else:
        records = list(source)
    return ArchitectStage2Dataset(
        records,
        vocabulary=vocabulary,
        replacement_atomic_nums=replacement_atomic_nums,
    )


def collate_architect_stage2(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad executable Architect examples for frozen-Stage1 teacher forcing."""
    if not batch:
        raise ValueError("cannot collate an empty Architect batch")
    batch_size = len(batch)
    max_atoms = max(item["atom_types"].shape[0] for item in batch)
    max_steps = max(item["fragment_tokens"].shape[0] for item in batch)
    feature_dim = batch[0]["features"].shape[-1]
    atom_types = torch.zeros(batch_size, max_atoms, dtype=torch.long)
    coords = torch.zeros(batch_size, max_atoms, 3, dtype=torch.float32)
    features = torch.zeros(batch_size, max_atoms, feature_dim, dtype=torch.float32)
    atom_mask = torch.zeros(batch_size, max_atoms, dtype=torch.bool)
    fragment_tokens = torch.zeros(batch_size, max_steps, dtype=torch.long)
    operation_tokens = torch.full(
        (batch_size, max_steps), len(ARCHITECT_OPERATIONS), dtype=torch.long
    )
    intent_tokens = torch.full(
        (batch_size, max_steps), len(ARCHITECT_ATTACH_INTENTS), dtype=torch.long
    )
    label_names = (
        "operation_labels", "intent_labels", "fragment_labels",
        "bond_type_labels", "replacement_labels",
    )
    labels = {
        name: torch.full((batch_size, max_steps), IGNORE_INDEX, dtype=torch.long)
        for name in label_names
    }
    for row, item in enumerate(batch):
        atoms = item["atom_types"].shape[0]
        steps = item["fragment_tokens"].shape[0]
        if item["features"].shape[-1] != feature_dim:
            raise ValueError("Architect feature dimensions must match")
        atom_types[row, :atoms] = item["atom_types"]
        coords[row, :atoms] = item["coords"]
        features[row, :atoms] = item["features"]
        atom_mask[row, :atoms] = True
        fragment_tokens[row, :steps] = item["fragment_tokens"]
        operation_tokens[row, :steps] = item["operation_tokens"]
        intent_tokens[row, :steps] = item["intent_tokens"]
        for name in label_names:
            labels[name][row, :steps] = item[name]
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "atom_types": atom_types,
        "coords": coords,
        "features": features,
        "mask": atom_mask,
        "memory_key_padding_mask": ~atom_mask,
        "fragment_tokens": fragment_tokens,
        "operation_tokens": operation_tokens,
        "intent_tokens": intent_tokens,
        "hotspot_type": torch.stack([item["hotspot_type"] for item in batch]),
        "hotspot_intensity": torch.stack([
            item["hotspot_intensity"] for item in batch
        ]),
        "scientific_supervision": [
            item["scientific_supervision"] for item in batch
        ],
        "label_source": [item["label_source"] for item in batch],
        "validated_actions": [item["validated_actions"] for item in batch],
        "replay_final_smiles": [item["replay_final_smiles"] for item in batch],
        **labels,
    }
