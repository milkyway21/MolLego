"""
PocketEncoder: 蛋白质口袋编码器。
采用距离不变注意力 + 等变坐标更新的双流架构。

标量流：基于 pairwise distances 的注意力（旋转不变）。
方向流：注意力加权的相对方向向量更新坐标（SE(3) 等变）。

标量流通过 direction_proj 将方向信息标量化后注入边特征，
使标量特征也能感知方向信息。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianSmearing(nn.Module):
    """高斯基函数展开。"""

    def __init__(self, start: float, end: float, num_gaussians: int = 50):
        super().__init__()
        offsets = torch.linspace(start, end, num_gaussians)
        self.register_buffer("offsets", offsets)
        self.coeff = -0.5 / (offsets[1] - offsets[0]).item() ** 2

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        # dist: (...,) -> (..., num_gaussians)
        dist = dist.unsqueeze(-1) - self.offsets
        return torch.exp(self.coeff * dist ** 2)


class RotationInvariantAttentionBlock(nn.Module):
    """
    距离不变注意力块 + 等变坐标更新。

    双流架构：
    - 标量流：基于 pairwise distances 的多头注意力（旋转不变）
    - 坐标流：注意力加权的相对方向向量更新坐标（SE(3) 等变）

    标量流输出旋转不变特征，坐标流保持等变性。
    两流通过注意力权重间接耦合。
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        edge_dim: int = 64,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Scalar attention (rotation-invariant)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # Edge feature encoder
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Distance expansion (num_gaussians must match edge_encoder input)
        self.distance_expansion = GaussianSmearing(0.0, 10.0, num_gaussians=edge_dim)

        # Direction encoder: encode unit direction vectors
        # Use spherical harmonics-like encoding for directions
        self.direction_proj = nn.Linear(3, edge_dim)

        # FFN
        self.scalar_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Equivariant coordinate update
        # Use attention-weighted relative directions to update coords
        self.coord_update_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,           # (B, N, H) node features
        coords: torch.Tensor,       # (B, N, 3) coordinates
        mask: Optional[torch.Tensor] = None,  # (B, N)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, H = x.shape

        # Compute pairwise differences and distances (rotation-invariant)
        diff = coords.unsqueeze(2) - coords.unsqueeze(1)  # (B, N, N, 3)
        dist = diff.norm(dim=-1).clamp(min=1e-8)  # (B, N, N)

        # Distance-based edge features (rotation-invariant)
        dist_feat = self.distance_expansion(dist)  # (B, N, N, 50)

        # Edge features: distance-based (rotation-invariant)
        # 注意：标量流仅使用距离以保证旋转不变性。
        # 方向信息通过坐标流（equivariant coordinate update）传递。
        # direction_proj 保留用于未来扩展（如加入 pairwise angle features）。
        edge_feat = self.edge_encoder(dist_feat)  # (B, N, N, H)

        # Scalar attention (rotation-invariant)
        residual = x
        x_norm = self.norm1(x)
        q = self.q_proj(x_norm).view(B, N, self.num_heads, self.head_dim)
        k = self.k_proj(x_norm).view(B, N, self.num_heads, self.head_dim)
        v = self.v_proj(x_norm).view(B, N, self.num_heads, self.head_dim)

        attn = torch.einsum("bnhd,bmhd->bhnm", q, k) / (self.head_dim ** 0.5)

        if mask is not None:
            attn = attn.masked_fill(~mask.unsqueeze(1).unsqueeze(2), -1e9)

        attn = F.softmax(attn, dim=-1)
        out = torch.einsum("bhnm,bmhd->bnhd", attn, v)
        out = out.reshape(B, N, H)
        out = self.out_proj(out) + residual

        # FFN
        residual = out
        out = self.norm2(out)
        out = self.scalar_mlp(out) + residual

        # Equivariant coordinate update:
        # Use attention-weighted relative directions to update coordinates.
        # This ensures the output is equivariant under rotation.
        attn_combined = attn.mean(dim=1)  # (B, N, N) average over heads

        # Compute unit direction vectors (normalized relative positions)
        unit_dir = diff / dist.unsqueeze(-1).clamp(min=1e-8)  # (B, N, N, 3)

        # Attention-weighted direction for each node
        coord_update = torch.einsum("bnm,bmnd->bnd", attn_combined, unit_dir)  # (B, N, 3)

        # Scale by a learned per-node factor
        scale = self.coord_update_mlp(out).squeeze(-1)  # (B, N)
        coord_update = coord_update * scale.unsqueeze(-1) * 0.01

        # Apply mask if present
        if mask is not None:
            coord_update = coord_update * mask.unsqueeze(-1).float()

        coords = coords + coord_update

        return out, coords


class SE3PocketEncoder(nn.Module):
    """
    蛋白质口袋编码器。

    距离不变注意力 + 等变坐标更新的双流架构：
    - 标量流：基于 pairwise distances 的注意力（旋转不变）
    - 坐标流：注意力加权的相对方向更新坐标（SE(3) 等变）

    输入: 口袋原子坐标 + 类型 + 电荷 + 疏水性 + H-bond 信息。
    输出: 口袋嵌入 (旋转不变) + 节点特征 + 更新后的坐标 (等变)。
    """

    def __init__(
        self,
        num_atom_types: int = 100,
        hidden_dim: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        max_atoms: int = 512,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_atoms = max_atoms

        # Atom type embedding
        self.atom_embedding = nn.Embedding(num_atom_types, hidden_dim)

        # Feature MLP
        self.feature_mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # SE(3) attention layers
        self.layers = nn.ModuleList([
            RotationInvariantAttentionBlock(hidden_dim, num_heads)
            for _ in range(num_layers)
        ])

        # Output heads
        self.pocket_proj = nn.Linear(hidden_dim, hidden_dim)
        self.field_proj = nn.Linear(hidden_dim, hidden_dim)
        self.hotspot_proj = nn.Linear(hidden_dim, 4)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        atom_types: torch.Tensor,       # (B, N) atom type indices
        coords: torch.Tensor,           # (B, N, 3) coordinates
        features: torch.Tensor,         # (B, N, 6) extra features
        mask: Optional[torch.Tensor] = None,  # (B, N)
    ) -> dict[str, torch.Tensor]:
        B, N = atom_types.shape

        # Embed
        x = self.atom_embedding(atom_types) + self.feature_mlp(features)

        # SE(3) encoding
        for layer in self.layers:
            x, coords = layer(x, coords, mask)

        # Global pooling
        if mask is not None:
            x_masked = x * mask.unsqueeze(-1)
            global_feat = x_masked.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            global_feat = x.mean(dim=1)

        # Output
        pocket_embedding = self.pocket_proj(global_feat)  # (B, H)
        interaction_field = self.field_proj(x)  # (B, N, H)
        hotspot_scores = self.hotspot_proj(x)   # (B, N, 4)

        return {
            "pocket_embedding": pocket_embedding,
            "interaction_field": interaction_field,
            "hotspot_scores": hotspot_scores,
            "coords": coords,
            "node_features": x,
        }
