"""Native PyTorch TamGen decoder integration for MoLego action planning."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.fragment_token import ChemicalAction
from .fragment_generator import (
    AttachmentPredictor,
    FragmentSelector,
    GeometryPredictor,
    InteractionScorePredictor,
)


class Stage1MemoryAdapter(nn.Module):
    """Project frozen Stage-1 residue memory to TamGen's memory width."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        if input_dim < 1 or output_dim < 1:
            raise ValueError("memory dimensions must be positive")
        self.projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        if memory.ndim != 3:
            raise ValueError("Stage-1 memory must have shape (B, S, H)")
        return self.projection(memory)


class TamGenDecoderLayer(nn.Module):
    """Pre-norm GELU decoder matching the published fairseq checkpoint layout."""

    def __init__(
        self,
        decoder_dim: int,
        memory_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            decoder_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            decoder_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
            kdim=memory_dim,
            vdim=memory_dim,
        )
        self.norm1 = nn.LayerNorm(decoder_dim)
        self.norm2 = nn.LayerNorm(decoder_dim)
        self.norm3 = nn.LayerNorm(decoder_dim)
        self.fc1 = nn.Linear(decoder_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, decoder_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        memory: torch.Tensor,
        causal_mask: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized = self.norm1(hidden)
        attended, _ = self.self_attn(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            need_weights=False,
        )
        hidden = hidden + self.dropout(attended)
        normalized = self.norm2(hidden)
        attended, _ = self.cross_attn(
            normalized,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        hidden = hidden + self.dropout(attended)
        normalized = self.norm3(hidden)
        hidden = hidden + self.dropout(self.fc2(F.gelu(self.fc1(normalized))))
        return hidden


class TamGenActionGenerator(nn.Module):
    """Official-shape TamGen decoder with MoLego action/fragment output heads."""

    def __init__(
        self,
        *,
        stage1_dim: int = 512,
        memory_dim: int | None = None,
        decoder_dim: int = 768,
        vocab_size: int = 200,
        num_layers: int = 12,
        num_heads: int = 12,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
        max_atoms: int = 30,
        num_hotspot_types: int = 8,
        max_sequence_length: int = 512,
    ) -> None:
        super().__init__()
        if decoder_dim % num_heads:
            raise ValueError("decoder_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        memory_dim = decoder_dim if memory_dim is None else memory_dim
        ffn_dim = decoder_dim * 4 if ffn_dim is None else ffn_dim
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.memory_adapter = Stage1MemoryAdapter(stage1_dim, memory_dim)
        self.seq_embedding = nn.Embedding(vocab_size, decoder_dim)
        self.register_buffer(
            "position_encoding",
            self._sinusoidal_positions(max_sequence_length, decoder_dim),
            persistent=False,
        )
        self.condition_projection = nn.Linear(3, decoder_dim)
        self.hotspot_embedding = nn.Embedding(num_hotspot_types, decoder_dim)
        self.decoder = nn.ModuleList([
            TamGenDecoderLayer(
                decoder_dim, memory_dim, num_heads, ffn_dim, dropout
            )
            for _ in range(num_layers)
        ])
        self.previous_action_embedding = nn.Embedding(
            len(ChemicalAction), decoder_dim
        )
        self.action_head = nn.Sequential(
            nn.Linear(decoder_dim, decoder_dim // 2),
            nn.GELU(),
            nn.Linear(decoder_dim // 2, len(ChemicalAction)),
        )
        self.memory_summary = nn.Linear(memory_dim, decoder_dim)
        self.fragment_selector = FragmentSelector(decoder_dim, vocab_size)
        self.attachment_predictor = AttachmentPredictor(decoder_dim)
        self.geometry_predictor = GeometryPredictor(decoder_dim, max_atoms)
        self.interaction_score_predictor = InteractionScorePredictor(decoder_dim)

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

    def forward(
        self,
        memory: torch.Tensor,
        seq_tokens: torch.Tensor,
        hotspot_type: torch.Tensor,
        hotspot_intensity: torch.Tensor,
        current_conf_energy: torch.Tensor,
        current_interaction_score: torch.Tensor,
        prev_action_ids: torch.Tensor,
        random_temperature: float = 1.0,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if seq_tokens.ndim != 2 or seq_tokens.shape[1] < 1:
            raise ValueError("seq_tokens must have shape (B, T) with T >= 1")
        if seq_tokens.shape[1] > self.max_sequence_length:
            raise ValueError("sequence exceeds configured maximum")
        if random_temperature <= 0:
            raise ValueError("random_temperature must be positive")
        adapted = self.memory_adapter(memory)
        length = seq_tokens.shape[1]
        hidden = self.seq_embedding(seq_tokens)
        hidden = hidden + self.position_encoding[:length].to(hidden.dtype)
        conditions = torch.stack((
            hotspot_intensity,
            current_conf_energy,
            current_interaction_score,
        ), dim=-1)
        hidden = hidden + self.condition_projection(conditions).unsqueeze(1)
        hidden = hidden + self.hotspot_embedding(hotspot_type).unsqueeze(1)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=hidden.device),
            diagonal=1,
        )
        for layer in self.decoder:
            hidden = layer(hidden, adapted, causal_mask, memory_key_padding_mask)

        action_features = hidden + self.previous_action_embedding(
            prev_action_ids
        ).unsqueeze(1)
        action_logits = self.action_head(action_features)
        pocket_summary = self.memory_summary(adapted.mean(dim=1))
        fragment_logits = torch.stack([
            self.fragment_selector(hidden[:, index], pocket_summary, prev_action_ids)
            for index in range(length)
        ], dim=1)
        if random_temperature != 1.0:
            fragment_logits = fragment_logits / random_temperature
        last_hidden = hidden[:, -1]
        site_logits, bond_logits = self.attachment_predictor(last_hidden)
        geometry = self.geometry_predictor(last_hidden)
        interaction = self.interaction_score_predictor(last_hidden)
        output = {
            "action_logits": action_logits,
            "fragment_logits": fragment_logits,
            "attachment_site_logits": site_logits,
            "bond_type_logits": bond_logits,
            **geometry,
            "interaction_improvement_score": interaction,
            "decoded_features": hidden,
            "adapted_memory": adapted,
        }
        output["geometry_pred"] = output["predicted_coords"]
        output["torsion_pred"] = output["torsion_predictions"]
        output["energy_pred"] = output["predicted_conf_energy"]
        output["interaction_improvement_pred"] = interaction
        return output

    @torch.no_grad()
    def generate_step(
        self,
        memory: torch.Tensor,
        current_seq: list[int],
        prev_action_id: int,
        hotspot_type: int = 0,
        hotspot_intensity: float = 0.5,
        current_energy: float = 0.0,
        current_score: float = 0.0,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> dict[str, Any]:
        if temperature <= 0 or not 0 < top_p <= 1 or top_k < 1:
            raise ValueError("invalid sampling parameters")
        device = memory.device
        output = self.forward(
            memory,
            torch.tensor([current_seq], device=device),
            torch.tensor([hotspot_type], device=device),
            torch.tensor([hotspot_intensity], device=device),
            torch.tensor([current_energy], device=device),
            torch.tensor([current_score], device=device),
            torch.tensor([prev_action_id], device=device),
        )
        probabilities = F.softmax(
            output["fragment_logits"][0, -1] / temperature, dim=-1
        )
        sorted_probabilities, sorted_indices = probabilities.sort(descending=True)
        keep = sorted_probabilities.cumsum(dim=0) <= top_p
        keep[0] = True
        kept_probabilities = sorted_probabilities[keep][:top_k]
        kept_indices = sorted_indices[keep][:top_k]
        kept_probabilities = kept_probabilities / kept_probabilities.sum()
        sampled = torch.multinomial(kept_probabilities, 1).item()
        action_id = output["action_logits"][0, -1].argmax().item()
        return {
            "action_id": action_id,
            "fragment_id": kept_indices[sampled].item(),
            "fragment_prob": kept_probabilities[sampled].item(),
            "bond_type": output["bond_type_logits"][0].argmax().item() + 1,
            "attachment_site": 0,
            "predicted_coords": output["predicted_coords"][0].detach(),
            "predicted_conf_energy": output["predicted_conf_energy"][0].item(),
            "predicted_strain_energy": output["predicted_strain_energy"][0].item(),
            "interaction_improvement": output[
                "interaction_improvement_score"
            ][0].item(),
        }


def freeze_stage1(module: nn.Module) -> nn.Module:
    """Freeze Stage 1 explicitly and retain evaluation behavior."""
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


@dataclass(frozen=True)
class TamGenCheckpointReport:
    loaded_source_keys: tuple[str, ...]
    missing_model_keys: tuple[str, ...]
    unused_source_keys: tuple[str, ...]
    shape_mismatches: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]


def _unwrap_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("state_dict", "model"):
        nested = checkpoint.get(key)
        if isinstance(nested, Mapping):
            return _unwrap_state_dict(nested)
    return checkpoint


_LAYER_KEY_RE = re.compile(r"^decoder\.layers\.(\d+)\.(.+)$")


def _target_key(source_key: str) -> str:
    if source_key == "decoder.embed_tokens.weight":
        return "seq_embedding.weight"
    match = _LAYER_KEY_RE.match(source_key)
    if match is None:
        return source_key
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
    return f"decoder.{layer}.{suffix}"


def load_tamgen_checkpoint(
    model: TamGenActionGenerator,
    checkpoint: Mapping[str, Any] | str | Path,
    *,
    strict: bool = False,
) -> TamGenCheckpointReport:
    """Load exact native tensors and exact-shape official decoder tensors."""
    if isinstance(checkpoint, (str, Path)):
        raw = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if not isinstance(raw, Mapping):
            raise RuntimeError("checkpoint must contain a mapping")
    else:
        raw = checkpoint
    source = _unwrap_state_dict(raw)
    target = model.state_dict()
    converted: dict[str, torch.Tensor] = {}
    loaded: list[str] = []
    unused: list[str] = []
    mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for source_key, value in source.items():
        if not isinstance(value, torch.Tensor):
            unused.append(source_key)
            continue
        normalized = source_key
        while normalized.startswith(("module.", "model.")):
            normalized = normalized.split(".", 1)[1]
        target_key = _target_key(normalized)
        if target_key not in target:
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
    report = TamGenCheckpointReport(
        loaded_source_keys=tuple(sorted(loaded)),
        missing_model_keys=tuple(sorted(set(target) - set(converted))),
        unused_source_keys=tuple(sorted(unused)),
        shape_mismatches=tuple(sorted(mismatches)),
    )
    if strict and (report.shape_mismatches or report.unused_source_keys):
        raise RuntimeError("TamGen checkpoint is incompatible with this configuration")
    return report
