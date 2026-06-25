"""
MultiHotspotExplorationEngine: 多热点并行探索引擎。
基于相互作用场特征，精准识别口袋内所有有效相互作用位点。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.interaction_field import InteractionField, Hotspot, HotspotType


class HotspotScorer(nn.Module):
    """热点评分网络。"""

    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.score_net(features).squeeze(-1)


class FragmentMatcher(nn.Module):
    """热点-碎片匹配网络。"""

    def __init__(self, hidden_dim: int = 512, num_fragment_types: int = 50):
        super().__init__()
        self.match_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_fragment_types),
        )

    def forward(
        self,
        hotspot_features: torch.Tensor,   # (B, H)
        fragment_features: torch.Tensor,   # (F, H)
    ) -> torch.Tensor:
        B = hotspot_features.shape[0]
        F_ = fragment_features.shape[0]
        h_exp = hotspot_features.unsqueeze(1).expand(B, F_, -1)
        f_exp = fragment_features.unsqueeze(0).expand(B, F_, -1)
        combined = torch.cat([h_exp, f_exp], dim=-1)
        return self.match_net(combined)  # (B, F, num_types)


class MultiHotspotExplorationEngine(nn.Module):
    """
    多热点并行探索引擎。
    从 SE(3) 口袋编码器输出中识别 Top-N 热点，
    支持多卡并行探索。
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        top_n: int = 10,
        num_fragment_types: int = 50,
    ):
        super().__init__()
        self.top_n = top_n
        self.hidden_dim = hidden_dim

        self.hotspot_scorer = HotspotScorer(hidden_dim)
        self.fragment_matcher = FragmentMatcher(hidden_dim, num_fragment_types)

        # 热点聚类（用于去重）
        self.cluster_proj = nn.Linear(hidden_dim, hidden_dim // 4)

    def forward(
        self,
        node_features: torch.Tensor,    # (B, N, H)
        coords: torch.Tensor,           # (B, N, 3)
        interaction_field: InteractionField = None,
        mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        B, N, H = node_features.shape

        # 计算每个位点的热点分数
        scores = self.hotspot_scorer(node_features)  # (B, N)

        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)

        # Top-N 选择
        top_scores, top_indices = scores.topk(
            min(self.top_n, N), dim=1
        )  # (B, top_n)

        # 提取热点特征
        batch_idx = torch.arange(B).unsqueeze(1).expand_as(top_indices)
        hotspot_features = node_features[batch_idx, top_indices]  # (B, top_n, H)
        hotspot_coords = coords[batch_idx, top_indices]  # (B, top_n, 3)

        # 热点嵌入（用于后续聚类和匹配）
        hotspot_embeddings = self.cluster_proj(hotspot_features)  # (B, top_n, H//4)

        return {
            "hotspot_scores": top_scores,
            "hotspot_indices": top_indices,
            "hotspot_features": hotspot_features,
            "hotspot_coords": hotspot_coords,
            "hotspot_embeddings": hotspot_embeddings,
            "all_scores": scores,
        }

    def get_anchor_points(
        self,
        output: dict[str, torch.Tensor],
        fragment_vocab_features: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
    ) -> list[dict]:
        """获取多热点锚点信息，用于分子规划。"""
        scores = output["hotspot_scores"][batch_idx]
        indices = output["hotspot_indices"][batch_idx]
        features = output["hotspot_features"][batch_idx]
        coords = output["hotspot_coords"][batch_idx]

        anchors = []
        for i in range(scores.shape[0]):
            anchor = {
                "hotspot_idx": indices[i].item(),
                "score": scores[i].item(),
                "position": coords[i].detach(),
                "feature": features[i].detach(),
            }

            # 碎片匹配
            if fragment_vocab_features is not None:
                match_scores = self.fragment_matcher(
                    features[i].unsqueeze(0), fragment_vocab_features
                )
                anchor["matched_fragments"] = match_scores.squeeze(0)

            anchors.append(anchor)

        return anchors
