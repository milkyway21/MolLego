"""Rotation-invariant sparse-neighbour encoder for fixed receptor pockets."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianSmearing(nn.Module):
    """Expand scalar distances in a fixed Gaussian radial basis."""

    def __init__(self, start: float, end: float, num_gaussians: int = 50) -> None:
        super().__init__()
        offsets = torch.linspace(start, end, num_gaussians)
        self.register_buffer("offsets", offsets)
        self.coeff = -0.5 / float(offsets[1] - offsets[0]) ** 2

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.coeff * (distance.unsqueeze(-1) - self.offsets) ** 2)


class RotationInvariantAttentionBlock(nn.Module):
    """Local distance-biased attention without moving receptor coordinates."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        edge_dim: int = 64,
        max_neighbors: int = 32,
        neighbor_radius: float = 8.0,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if max_neighbors < 1 or neighbor_radius <= 0:
            raise ValueError("invalid sparse-neighbour configuration")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.max_neighbors = max_neighbors
        self.neighbor_radius = float(neighbor_radius)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.distance_expansion = GaussianSmearing(0.0, 10.0, edge_dim)
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_attn_bias = nn.Linear(hidden_dim, num_heads)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, atom_count, hidden_dim = x.shape
        valid = (
            mask.bool()
            if mask is not None
            else torch.ones(
                batch_size, atom_count, dtype=torch.bool, device=x.device
            )
        )

        # The distance matrix is O(N^2), but edge embeddings are only O(NK),
        # avoiding the former B x N x N x H allocation.
        distances = torch.cdist(coords, coords).masked_fill(
            ~valid.unsqueeze(1), float("inf")
        )
        neighbor_count = min(self.max_neighbors, atom_count)
        neighbor_dist, neighbor_idx = torch.topk(
            distances, neighbor_count, dim=-1, largest=False
        )
        neighbor_valid = torch.gather(
            valid.unsqueeze(1).expand(-1, atom_count, -1), 2, neighbor_idx
        ) & (neighbor_dist <= self.neighbor_radius)
        radial = self.distance_expansion(
            neighbor_dist.masked_fill(~neighbor_valid, self.neighbor_radius)
        )
        edge_bias = self.edge_attn_bias(self.edge_encoder(radial)).permute(0, 1, 3, 2)

        residual = x
        normalized = self.norm1(x)
        q = self.q_proj(normalized).view(
            batch_size, atom_count, self.num_heads, self.head_dim
        )
        k = self.k_proj(normalized).view(
            batch_size, atom_count, self.num_heads, self.head_dim
        )
        v = self.v_proj(normalized).view(
            batch_size, atom_count, self.num_heads, self.head_dim
        )
        batch_idx = torch.arange(batch_size, device=x.device)[:, None, None]
        neighbor_k = k[batch_idx, neighbor_idx]
        neighbor_v = v[batch_idx, neighbor_idx]
        attention = (q.unsqueeze(2) * neighbor_k).sum(dim=-1).permute(0, 1, 3, 2)
        attention = attention / self.head_dim**0.5 + edge_bias
        attention = attention.masked_fill(
            ~neighbor_valid.unsqueeze(2), torch.finfo(attention.dtype).min
        )
        attention = F.softmax(attention, dim=-1)
        out = torch.einsum("bnhk,bnkhd->bnhd", attention, neighbor_v)
        out = self.out_proj(out.reshape(batch_size, atom_count, hidden_dim)) + residual
        out = self.scalar_mlp(self.norm2(out)) + out
        out = out * valid.unsqueeze(-1).to(out.dtype)
        return out, coords


class SE3PocketEncoder(nn.Module):
    """Encode protein-pocket atoms with invariant local geometric attention."""

    def __init__(
        self,
        num_atom_types: int = 100,
        hidden_dim: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        max_atoms: int = 512,
        max_neighbors: int = 32,
        neighbor_radius: float = 8.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_atoms = max_atoms
        self.atom_embedding = nn.Embedding(num_atom_types, hidden_dim)
        self.feature_mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [
                RotationInvariantAttentionBlock(
                    hidden_dim,
                    num_heads,
                    max_neighbors=max_neighbors,
                    neighbor_radius=neighbor_radius,
                )
                for _ in range(num_layers)
            ]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        atom_types: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        x = self.atom_embedding(atom_types) + self.feature_mlp(features)
        for layer in self.layers:
            x, _ = layer(x, coords, mask)
        if mask is None:
            pocket_embedding = x.mean(dim=1)
        else:
            weights = mask.unsqueeze(-1).to(x.dtype)
            pocket_embedding = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return {
            "pocket_embedding": pocket_embedding,
            "interaction_field": x,
            "coords": coords,
            "node_features": x,
        }
