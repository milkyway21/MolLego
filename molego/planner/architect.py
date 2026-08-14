"""Architect: TamGen-initialized branch-aware graph action planner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from argparse import Namespace
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, rdBase

from ..constructor.action_executor import MolecularActionExecutor
from ..core.fragment_token import ChemicalAction
from ..design.protocol import (
    BuildStatus,
    DesignState,
    GraphOperation,
    InteractionStateDelta,
    MolecularAction,
)
from .architect_vocab import ArchitectVocabulary
from .tamgen_ar import Stage1MemoryAdapter, TamGenDecoderLayer


ARCHITECT_OPERATIONS = (
    GraphOperation.ATTACH_FRAGMENT,
    GraphOperation.CLOSE_RING,
    GraphOperation.REPLACE_ATOM,
    GraphOperation.FUSE_RING,
    GraphOperation.SPIRO_CONNECT,
    GraphOperation.TERMINATE,
)
ARCHITECT_ATTACH_INTENTS = (
    ChemicalAction.ADD_DONOR,
    ChemicalAction.ADD_ACCEPTOR,
    ChemicalAction.EXTEND_LINKER,
    ChemicalAction.ADD_AROMATIC,
    ChemicalAction.FORM_AMIDE,
    ChemicalAction.ADD_HYDROPHOBIC,
    ChemicalAction.BRANCH,
    ChemicalAction.ADD_PI_STACKING,
    ChemicalAction.ADD_IONIC,
)
_OPERATION_ACTION = {
    GraphOperation.CLOSE_RING: ChemicalAction.CLOSE_RING,
    GraphOperation.REPLACE_ATOM: ChemicalAction.REPLACE_ATOM,
    GraphOperation.FUSE_RING: ChemicalAction.FUSE_RING,
    GraphOperation.SPIRO_CONNECT: ChemicalAction.SPIRO_CONNECT,
    GraphOperation.TERMINATE: ChemicalAction.TERMINATE,
}


@dataclass(frozen=True)
class ArchitectBackboneLoadReport:
    """Auditable result of mapping an official TamGen decoder into Architect."""

    loaded_source_keys: tuple[str, ...]
    missing_backbone_keys: tuple[str, ...]
    unused_source_keys: tuple[str, ...]
    shape_mismatches: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]


_OFFICIAL_LAYER_KEY_RE = re.compile(r"^decoder\.layers\.(\d+)\.(.+)$")


def _architect_backbone_key(source_key: str) -> str | None:
    match = _OFFICIAL_LAYER_KEY_RE.match(source_key)
    if match is None:
        return None
    layer, suffix = match.groups()
    replacements = (
        ("self_attn_layer_norm.", "norm1."),
        ("encoder_attn_layer_norm.", "norm2."),
        ("final_layer_norm.", "norm3."),
        ("encoder_attn.", "cross_attn."),
    )
    for source_prefix, target_prefix in replacements:
        if suffix.startswith(source_prefix):
            suffix = target_prefix + suffix[len(source_prefix):]
            break
    return f"backbone.{layer}.{suffix}"


def _unwrap_checkpoint_state(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("state_dict", "model"):
        nested = checkpoint.get(key)
        if isinstance(nested, Mapping):
            return _unwrap_checkpoint_state(nested)
    return checkpoint


def safe_load_official_tamgen_checkpoint(
    path: str | Path,
) -> Mapping[str, Any]:
    """Read the legacy fairseq artifact with PyTorch's weights-only unpickler."""
    meter_classes = []
    for name in ("TimeMeter", "StopwatchMeter", "AverageMeter"):
        meter = type(name, (), {})
        meter.__module__ = "fairseq.meters"
        meter_classes.append(meter)
    with torch.serialization.safe_globals([Namespace, *meter_classes]):
        checkpoint = torch.load(
            Path(path),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    if not isinstance(checkpoint, Mapping):
        raise RuntimeError("official TamGen checkpoint must contain a mapping")
    return checkpoint


def load_architect_backbone(
    model: "ArchitectPlanner",
    checkpoint: Mapping[str, Any] | str | Path,
    *,
    strict: bool = False,
) -> ArchitectBackboneLoadReport:
    """Load exact-shape official TamGen decoder tensors into frozen Architect layers.

    Unrelated encoder and vocabulary tensors are reported but deliberately ignored.
    Strict mode requires complete coverage of Architect's backbone and rejects shape
    mismatches, while still permitting those expected unrelated tensors.
    """
    if isinstance(checkpoint, (str, Path)):
        raw = safe_load_official_tamgen_checkpoint(checkpoint)
    else:
        raw = checkpoint
    source = _unwrap_checkpoint_state(raw)
    target = model.state_dict()
    backbone_keys = {key for key in target if key.startswith("backbone.")}
    converted: dict[str, torch.Tensor] = {}
    loaded: list[str] = []
    unused: list[str] = []
    mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for source_key, value in source.items():
        if not isinstance(source_key, str) or not isinstance(value, torch.Tensor):
            unused.append(str(source_key))
            continue
        normalized = source_key
        while normalized.startswith(("module.", "model.")):
            normalized = normalized.split(".", 1)[1]
        target_key = _architect_backbone_key(normalized)
        if target_key is None or target_key not in backbone_keys:
            unused.append(source_key)
            continue
        if tuple(value.shape) != tuple(target[target_key].shape):
            mismatches.append(
                (source_key, tuple(value.shape), tuple(target[target_key].shape))
            )
            continue
        converted[target_key] = value
        loaded.append(source_key)
    model.load_state_dict(converted, strict=False)
    model.freeze_backbone()
    report = ArchitectBackboneLoadReport(
        loaded_source_keys=tuple(sorted(loaded)),
        missing_backbone_keys=tuple(sorted(backbone_keys - set(converted))),
        unused_source_keys=tuple(sorted(unused)),
        shape_mismatches=tuple(sorted(mismatches)),
    )
    if strict and (report.missing_backbone_keys or report.shape_mismatches):
        raise RuntimeError("official TamGen decoder is incompatible with Architect")
    return report


@dataclass(frozen=True)
class ArchitectCandidate:
    """One complete, executable graph-edit candidate emitted by Architect."""

    chemical_action: ChemicalAction
    operation: GraphOperation
    fragment_id: int | None = None
    fragment_smiles: str | None = None
    parent_atom: int | None = None
    secondary_atom: int | None = None
    fragment_atom: int = 0
    bond_type: int = 1
    replacement_atomic_num: int | None = None
    target_ring_atoms: tuple[int, ...] = ()
    fragment_ring_atoms: tuple[int, ...] = ()
    model_score: float = 0.0
    target_opportunity_ids: tuple[str, ...] = ()
    expected_interaction_delta: InteractionStateDelta | None = None

    def to_action(
        self,
        proposal_id: str,
        branch_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        target_opportunity_ids: tuple[str, ...] | None = None,
    ) -> MolecularAction:
        return MolecularAction(
            proposal_id=proposal_id,
            branch_id=branch_id,
            chemical_action=self.chemical_action,
            operation=self.operation,
            parent_atom=self.parent_atom,
            secondary_atom=self.secondary_atom,
            fragment_id=(str(self.fragment_id) if self.fragment_id is not None else None),
            fragment_smiles=self.fragment_smiles,
            fragment_atom=self.fragment_atom,
            bond_type=self.bond_type,
            replacement_atomic_num=self.replacement_atomic_num,
            target_ring_atoms=self.target_ring_atoms,
            fragment_ring_atoms=self.fragment_ring_atoms,
            target_opportunity_ids=(
                self.target_opportunity_ids
                if target_opportunity_ids is None
                else target_opportunity_ids
            ),
            expected_interaction_delta=self.expected_interaction_delta,
            metadata=dict(metadata or {}),
        )

    def numeric_features(self) -> tuple[float, ...]:
        operation_id = ARCHITECT_OPERATIONS.index(self.operation)
        intent_id = (
            ARCHITECT_ATTACH_INTENTS.index(self.chemical_action)
            if self.chemical_action in ARCHITECT_ATTACH_INTENTS
            else -1
        )
        return (
            operation_id / max(1, len(ARCHITECT_OPERATIONS) - 1),
            max(intent_id, 0) / max(1, len(ARCHITECT_ATTACH_INTENTS) - 1),
            float(self.fragment_id or 0) / 256.0,
            float(self.parent_atom or 0) / 128.0,
            float(self.secondary_atom or 0) / 128.0,
            float(self.fragment_atom) / 64.0,
            float(self.bond_type) / 4.0,
            float(self.replacement_atomic_num or 0) / 118.0,
        )


class ArchitectCandidateEnumerator:
    """Enumerate graph edits and keep only actions executable by RDKit."""

    def __init__(self, vocabulary: ArchitectVocabulary) -> None:
        self.vocabulary = vocabulary
        self.executor = MolecularActionExecutor()

    def enumerate_candidates(
        self,
        state: DesignState,
        *,
        operations: Sequence[GraphOperation],
        fragment_ids: Sequence[int],
        bond_types: Sequence[int],
        replacement_atomic_nums: Sequence[int],
        attach_intent: ChemicalAction = ChemicalAction.ADD_HYDROPHOBIC,
        max_candidates: int = 512,
    ) -> tuple[ArchitectCandidate, ...]:
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        candidates: list[ArchitectCandidate] = []
        seen_outcomes: set[tuple[str, str | None]] = set()
        block_logs = rdBase.BlockLogs()
        try:
            for operation in operations:
                generated = self._for_operation(
                    state,
                    operation,
                    fragment_ids,
                    bond_types,
                    replacement_atomic_nums,
                    attach_intent,
                )
                for candidate in generated:
                    observation = self._execute(state, candidate)
                    if observation is None or observation.child_state is None:
                        continue
                    outcome = (
                        observation.build_status.value,
                        observation.child_state.molecule.canonical_smiles,
                    )
                    if outcome in seen_outcomes:
                        continue
                    seen_outcomes.add(outcome)
                    candidates.append(candidate)
                    if len(candidates) >= max_candidates:
                        return tuple(candidates)
        finally:
            del block_logs
        return tuple(candidates)

    def _for_operation(
        self,
        state: DesignState,
        operation: GraphOperation,
        fragment_ids: Sequence[int],
        bond_types: Sequence[int],
        replacement_atomic_nums: Sequence[int],
        attach_intent: ChemicalAction,
    ) -> list[ArchitectCandidate]:
        snapshot = state.molecule
        if operation == GraphOperation.ATTACH_FRAGMENT:
            parents: tuple[int | None, ...] = (
                (None,) if snapshot.is_empty else tuple(snapshot.attachment_atoms)
            )
            output = []
            for token_id in fragment_ids:
                token = self.vocabulary.token(token_id)
                fragment_atoms = token.attachment_atoms or (0,)
                for parent in parents:
                    for fragment_atom in fragment_atoms:
                        for bond_type in bond_types:
                            output.append(ArchitectCandidate(
                                chemical_action=attach_intent,
                                operation=operation,
                                fragment_id=token_id,
                                fragment_smiles=token.smiles,
                                parent_atom=parent,
                                fragment_atom=fragment_atom,
                                bond_type=bond_type,
                            ))
            return output
        if snapshot.is_empty:
            return []
        if operation == GraphOperation.CLOSE_RING:
            atoms = tuple(snapshot.attachment_atoms)
            bonded = {
                frozenset((begin, end)) for begin, end, _ in snapshot.bonds
            }
            return [
                ArchitectCandidate(
                    chemical_action=ChemicalAction.CLOSE_RING,
                    operation=operation,
                    parent_atom=first,
                    secondary_atom=second,
                    bond_type=bond_type,
                )
                for offset, first in enumerate(atoms)
                for second in atoms[offset + 1:]
                if frozenset((first, second)) not in bonded
                for bond_type in bond_types
            ]
        if operation == GraphOperation.REPLACE_ATOM:
            return [
                ArchitectCandidate(
                    chemical_action=ChemicalAction.REPLACE_ATOM,
                    operation=operation,
                    parent_atom=index,
                    replacement_atomic_num=atomic_num,
                )
                for index, current in enumerate(snapshot.atom_numbers)
                for atomic_num in replacement_atomic_nums
                if atomic_num != current
            ]
        if operation == GraphOperation.FUSE_RING:
            parent = Chem.MolFromSmiles(
                snapshot.atom_mapped_smiles or snapshot.canonical_smiles
            )
            if parent is None:
                return []
            parent_edges = tuple(
                (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
                for bond in parent.GetBonds()
                if bond.IsInRing()
            )
            return [
                ArchitectCandidate(
                    chemical_action=ChemicalAction.FUSE_RING,
                    operation=operation,
                    fragment_id=token_id,
                    fragment_smiles=token.smiles,
                    target_ring_atoms=parent_edge,
                    fragment_ring_atoms=fragment_edge,
                )
                for token_id in fragment_ids
                for token in (self.vocabulary.token(token_id),)
                for parent_edge in parent_edges
                for fragment_edge in token.fusion_edges
            ]
        if operation == GraphOperation.SPIRO_CONNECT:
            return [
                ArchitectCandidate(
                    chemical_action=ChemicalAction.SPIRO_CONNECT,
                    operation=operation,
                    fragment_id=token_id,
                    fragment_smiles=token.smiles,
                    parent_atom=parent_atom,
                    fragment_atom=fragment_atom,
                )
                for token_id in fragment_ids
                for token in (self.vocabulary.token(token_id),)
                for parent_atom in snapshot.attachment_atoms
                for fragment_atom in token.attachment_atoms
            ]
        if operation == GraphOperation.TERMINATE:
            return [ArchitectCandidate(
                chemical_action=ChemicalAction.TERMINATE,
                operation=operation,
            )]
        return []

    def _execute(self, state: DesignState, candidate: ArchitectCandidate):
        try:
            action = candidate.to_action("ARCH_VALIDATE", state.branch_id)
            observation = self.executor.execute(
                state, action, child_branch_id="ARCH_CHILD"
            )
        except Exception:
            return None
        if observation.build_status not in {
            BuildStatus.SUCCESS, BuildStatus.TERMINATED
        }:
            return None
        return observation


def architect_backbone_sha256(model: "ArchitectPlanner") -> str:
    """Hash frozen Architect backbone tensors in stable key order."""
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        if key.startswith("backbone."):
            digest.update(key.encode("utf-8"))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ArchitectPlanner(nn.Module):
    """Branch-aware graph planner initialized from a frozen TamGen decoder."""

    def __init__(
        self,
        *,
        stage1_dim: int = 512,
        memory_dim: int = 256,
        decoder_dim: int = 768,
        vocab_size: int = 100,
        num_layers: int = 12,
        num_heads: int = 12,
        ffn_dim: int = 3072,
        dropout: float = 0.1,
        num_hotspot_types: int = 8,
        max_sequence_length: int = 128,
        replacement_atomic_nums: Sequence[int] = (6, 7, 8, 9, 15, 16, 17, 35, 53),
        fragment_top_k: int = 12,
        candidate_pool_size: int = 512,
    ) -> None:
        super().__init__()
        if vocab_size < 3 or decoder_dim % num_heads:
            raise ValueError("invalid Architect vocabulary or decoder dimensions")
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.fragment_top_k = fragment_top_k
        self.candidate_pool_size = candidate_pool_size
        self.replacement_atomic_nums = tuple(int(value) for value in replacement_atomic_nums)
        self.export_config = {
            "stage1_dim": stage1_dim,
            "memory_dim": memory_dim,
            "decoder_dim": decoder_dim,
            "vocab_size": vocab_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "ffn_dim": ffn_dim,
            "dropout": dropout,
            "num_hotspot_types": num_hotspot_types,
            "max_sequence_length": max_sequence_length,
            "replacement_atomic_nums": list(self.replacement_atomic_nums),
            "fragment_top_k": fragment_top_k,
            "candidate_pool_size": candidate_pool_size,
        }
        self.operation_bos_id = len(ARCHITECT_OPERATIONS)
        self.intent_bos_id = len(ARCHITECT_ATTACH_INTENTS)
        self.memory_adapter = Stage1MemoryAdapter(stage1_dim, memory_dim)
        self.fragment_embedding = nn.Embedding(vocab_size, decoder_dim, padding_idx=0)
        self.operation_embedding = nn.Embedding(len(ARCHITECT_OPERATIONS) + 1, decoder_dim)
        self.intent_embedding = nn.Embedding(len(ARCHITECT_ATTACH_INTENTS) + 1, decoder_dim)
        self.hotspot_embedding = nn.Embedding(num_hotspot_types, decoder_dim)
        self.intensity_projection = nn.Linear(1, decoder_dim)
        self.register_buffer(
            "position_encoding",
            self._sinusoidal_positions(max_sequence_length, decoder_dim),
            persistent=False,
        )
        self.backbone = nn.ModuleList([
            TamGenDecoderLayer(decoder_dim, memory_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.operation_head = nn.Linear(decoder_dim, len(ARCHITECT_OPERATIONS))
        self.intent_head = nn.Linear(decoder_dim, len(ARCHITECT_ATTACH_INTENTS))
        self.fragment_head = nn.Linear(decoder_dim, vocab_size)
        self.bond_type_head = nn.Linear(decoder_dim, 4)
        self.replacement_head = nn.Linear(decoder_dim, len(self.replacement_atomic_nums))
        self.candidate_scorer = nn.Sequential(
            nn.Linear(decoder_dim + 8, decoder_dim // 2),
            nn.GELU(),
            nn.Linear(decoder_dim // 2, 1),
        )
        self.branch_head = nn.Sequential(
            nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.freeze_backbone()

    @staticmethod
    def _sinusoidal_positions(length: int, dimension: int) -> torch.Tensor:
        position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, dimension, 2, dtype=torch.float32)
            * (-math.log(10_000.0) / dimension)
        )
        encoding = torch.zeros(length, dimension, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale[: encoding[:, 1::2].shape[1]])
        return encoding

    def freeze_backbone(self) -> None:
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "ArchitectPlanner":
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(
        self,
        *,
        memory: torch.Tensor,
        fragment_tokens: torch.Tensor,
        operation_tokens: torch.Tensor,
        intent_tokens: torch.Tensor,
        hotspot_type: torch.Tensor,
        hotspot_intensity: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if fragment_tokens.ndim != 2 or fragment_tokens.shape[1] < 1:
            raise ValueError("Architect token sequences must have shape (B, T)")
        if not (
            operation_tokens.shape == fragment_tokens.shape
            and intent_tokens.shape == fragment_tokens.shape
        ):
            raise ValueError("Architect history tensor shapes must match")
        length = fragment_tokens.shape[1]
        if length > self.max_sequence_length:
            raise ValueError("Architect sequence exceeds configured maximum")
        adapted = self.memory_adapter(memory)
        hidden = (
            self.fragment_embedding(fragment_tokens)
            + self.operation_embedding(operation_tokens)
            + self.intent_embedding(intent_tokens)
        )
        hidden = hidden + self.position_encoding[:length].to(hidden.dtype)
        hidden = hidden + self.hotspot_embedding(hotspot_type).unsqueeze(1)
        hidden = hidden + self.intensity_projection(
            hotspot_intensity.unsqueeze(-1)
        ).unsqueeze(1)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=hidden.device),
            diagonal=1,
        )
        for layer in self.backbone:
            hidden = layer(
                hidden,
                adapted,
                causal_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        return {
            "operation_logits": self.operation_head(hidden),
            "intent_logits": self.intent_head(hidden),
            "fragment_logits": self.fragment_head(hidden),
            "bond_type_logits": self.bond_type_head(hidden),
            "replacement_logits": self.replacement_head(hidden),
            "decoded_features": hidden,
            "adapted_memory": adapted,
        }

    @torch.no_grad()
    def propose_candidates(
        self,
        *,
        memory: torch.Tensor,
        state: DesignState,
        vocabulary: ArchitectVocabulary,
        num_candidates: int,
        hotspot_type: int = 0,
        hotspot_intensity: float = 0.5,
        memory_key_padding_mask: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> tuple[ArchitectCandidate, ...]:
        if num_candidates < 1 or temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("invalid Architect decoding parameters")
        history = list(state.metadata.get("architect_history", []))
        fragment_tokens = [vocabulary.bos_id] + [
            int(item["fragment_id"]) if item.get("fragment_id") is not None else vocabulary.pad_id
            for item in history
        ]
        operation_tokens = [self.operation_bos_id] + [
            ARCHITECT_OPERATIONS.index(GraphOperation(item["operation"]))
            for item in history
        ]
        intent_tokens = [self.intent_bos_id] + [
            ARCHITECT_ATTACH_INTENTS.index(ChemicalAction(item["chemical_action"]))
            if ChemicalAction(item["chemical_action"]) in ARCHITECT_ATTACH_INTENTS
            else self.intent_bos_id
            for item in history
        ]
        device = memory.device
        output = self.forward(
            memory=memory,
            fragment_tokens=torch.tensor([fragment_tokens], device=device),
            operation_tokens=torch.tensor([operation_tokens], device=device),
            intent_tokens=torch.tensor([intent_tokens], device=device),
            hotspot_type=torch.tensor([hotspot_type], device=device),
            hotspot_intensity=torch.tensor([hotspot_intensity], device=device),
            memory_key_padding_mask=memory_key_padding_mask,
        )
        operation_scores = F.log_softmax(
            output["operation_logits"][0, -1] / temperature, dim=-1
        )
        intent_scores = F.log_softmax(output["intent_logits"][0, -1], dim=-1)
        fragment_scores = F.log_softmax(
            output["fragment_logits"][0, -1] / temperature, dim=-1
        )
        fragment_scores[:2] = -torch.inf
        bond_scores = F.log_softmax(output["bond_type_logits"][0, -1], dim=-1)
        replacement_scores = F.log_softmax(output["replacement_logits"][0, -1], dim=-1)
        fragment_ids = fragment_scores.topk(
            min(self.fragment_top_k, len(vocabulary) - 2)
        ).indices.tolist()
        operations = [
            ARCHITECT_OPERATIONS[index]
            for index in operation_scores.argsort(descending=True).tolist()
        ]
        attach_intent = ARCHITECT_ATTACH_INTENTS[int(intent_scores.argmax())]
        bond_types = tuple(int(index) + 1 for index in bond_scores.argsort(descending=True)[:2])
        replacement_atomic_nums = tuple(
            self.replacement_atomic_nums[int(index)]
            for index in replacement_scores.argsort(descending=True)[:3]
        )
        enumerated = ArchitectCandidateEnumerator(vocabulary).enumerate_candidates(
            state,
            operations=operations,
            fragment_ids=fragment_ids,
            bond_types=bond_types,
            replacement_atomic_nums=replacement_atomic_nums,
            attach_intent=attach_intent,
            max_candidates=self.candidate_pool_size,
        )
        if not enumerated:
            return ()
        context = output["decoded_features"][0, -1]
        feature_tensor = torch.tensor(
            [candidate.numeric_features() for candidate in enumerated],
            dtype=context.dtype,
            device=device,
        )
        learned_scores = self.candidate_scorer(torch.cat((
            context.expand(len(enumerated), -1), feature_tensor
        ), dim=-1)).squeeze(-1)
        priors = []
        for candidate in enumerated:
            score = operation_scores[ARCHITECT_OPERATIONS.index(candidate.operation)]
            if candidate.chemical_action in ARCHITECT_ATTACH_INTENTS:
                score = score + intent_scores[
                    ARCHITECT_ATTACH_INTENTS.index(candidate.chemical_action)
                ]
            if candidate.fragment_id is not None:
                score = score + fragment_scores[candidate.fragment_id]
            if candidate.operation in {
                GraphOperation.ATTACH_FRAGMENT, GraphOperation.CLOSE_RING
            }:
                score = score + bond_scores[candidate.bond_type - 1]
            if candidate.replacement_atomic_num is not None:
                score = score + replacement_scores[
                    self.replacement_atomic_nums.index(candidate.replacement_atomic_num)
                ]
            priors.append(score)
        scores = torch.stack(priors) + learned_scores
        ranked = scores.argsort(descending=True)
        probabilities = torch.softmax(scores[ranked], dim=0)
        cumulative = probabilities.cumsum(0)
        keep = cumulative <= top_p
        keep[0] = True
        selected = ranked[keep][:num_candidates]
        return tuple(
            replace(enumerated[int(index)], model_score=float(scores[int(index)].item()))
            for index in selected
        )
