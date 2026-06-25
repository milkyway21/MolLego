"""
InteractionFieldAnalyzer: 相互作用场分析器。
实时解析口袋相互作用场的强度、分布与优先级。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.interaction_field import InteractionField, Hotspot, HotspotType


class InteractionFieldAnalyzer(nn.Module):
    """
    相互作用场分析器。
    输入: SE(3) 口袋编码器的输出。
    输出: 相互作用场特征、热点分布、优先级排序。
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        num_interaction_types: int = 7,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 相互作用强度预测
        self.intensity_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

        # 相互作用类型分类
        self.type_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_interaction_types),
        )

        # H-bond 供体/受体预测
        self.hbond_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 3),  # none, donor, acceptor
        )

        # 优先级评分
        self.priority_head = nn.Sequential(
            nn.Linear(hidden_dim + num_interaction_types, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,      # (B, N, H)
        hotspot_scores: torch.Tensor,      # (B, N, 4)
        mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        B, N, H = node_features.shape

        # 预测
        intensity = self.intensity_head(node_features).squeeze(-1)  # (B, N)
        interaction_types = self.type_head(node_features)  # (B, N, 7)
        hbond_logits = self.hbond_head(node_features)  # (B, N, 3)

        # 优先级
        priority_input = torch.cat([node_features, interaction_types], dim=-1)
        priority = self.priority_head(priority_input).squeeze(-1)  # (B, N)

        if mask is not None:
            intensity = intensity.masked_fill(~mask, 0.0)
            priority = priority.masked_fill(~mask, -1e9)

        return {
            "intensity": intensity,
            "interaction_types": interaction_types,
            "hbond_logits": hbond_logits,
            "priority": priority,
        }

    def build_interaction_field(
        self,
        output: dict[str, torch.Tensor],
        coords: torch.Tensor,
        batch_idx: int = 0,
    ) -> InteractionField:
        """从模型输出构建 InteractionField 对象。"""
        intensity = output["intensity"][batch_idx]
        interaction_types = output["interaction_types"][batch_idx]
        hbond_logits = output["hbond_logits"][batch_idx]
        coords_b = coords[batch_idx]

        hotspots = []
        for i in range(intensity.shape[0]):
            if intensity[i] < 0.1:
                continue

            itype_idx = interaction_types[i].argmax().item()
            type_map = {
                0: HotspotType.HBOND_DONOR,
                1: HotspotType.HBOND_ACCEPTOR,
                2: HotspotType.HYDROPHOBIC,
                3: HotspotType.PI_STACKING,
                4: HotspotType.IONIC,
                5: HotspotType.HALOGEN,
                6: HotspotType.METAL,
            }
            hbond_map = {0: "none", 1: "donor", 2: "acceptor"}

            hs = Hotspot(
                hotspot_id=i,
                hotspot_type=type_map.get(itype_idx, HotspotType.HYDROPHOBIC),
                position=coords_b[i].detach(),
                interaction_intensity=intensity[i].item(),
                h_bond_donor_acceptor=hbond_map.get(
                    hbond_logits[i].argmax().item(), "none"
                ),
            )
            hotspots.append(hs)

        field = InteractionField(
            field_intensity_map=intensity.detach(),
            hotspots=hotspots,
            h_bond_count=sum(
                1 for h in hotspots
                if h.hotspot_type in (HotspotType.HBOND_DONOR, HotspotType.HBOND_ACCEPTOR)
            ),
            hydrophobic_count=sum(
                1 for h in hotspots if h.hotspot_type == HotspotType.HYDROPHOBIC
            ),
            pi_stacking_count=sum(
                1 for h in hotspots if h.hotspot_type == HotspotType.PI_STACKING
            ),
            ionic_count=sum(
                1 for h in hotspots if h.hotspot_type == HotspotType.IONIC
            ),
        )
        return field
