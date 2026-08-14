"""
InteractionField: 蛋白质口袋相互作用场表示。
Hotspot: 相互作用热点定义。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import torch


class HotspotType(str, Enum):
    HBOND_DONOR = "hbond_donor"
    HBOND_ACCEPTOR = "hbond_acceptor"
    HYDROPHOBIC = "hydrophobic"
    PI_STACKING = "pi_stacking"
    IONIC = "ionic"
    CATION_PI = "cation_pi"
    METAL_OR_HALOGEN = "metal_or_halogen"


@dataclass
class Hotspot:
    """单个相互作用热点。"""
    hotspot_id: int = 0
    hotspot_type: HotspotType = HotspotType.HYDROPHOBIC
    position: Optional[torch.Tensor] = None      # (3,) SE(3) 坐标
    se3_feature: Optional[torch.Tensor] = None   # SE(3) 几何特征向量
    interaction_intensity: float = 0.0
    matched_fragment_types: list[str] = field(default_factory=list)
    h_bond_donor_acceptor: str = "none"  # "donor", "acceptor", "none"
    residue_info: str = ""

    def to_dict(self) -> dict:
        return {
            "hotspot_id": self.hotspot_id,
            "type": self.hotspot_type.value,
            "intensity": self.interaction_intensity,
            "h_bond": self.h_bond_donor_acceptor,
            "residue": self.residue_info,
        }


@dataclass
class InteractionField:
    """蛋白质口袋相互作用场。"""

    # === 场分布 ===
    field_intensity_map: Optional[torch.Tensor] = None   # (D, H, W) 或 (N,)
    field_type_map: Optional[torch.Tensor] = None        # (N,) 类型索引

    # === 热点集合 ===
    hotspots: list[Hotspot] = field(default_factory=list)

    # === 统计特征 ===
    h_bond_count: int = 0
    hydrophobic_count: int = 0
    pi_stacking_count: int = 0
    ionic_count: int = 0

    # === 优先级 ===
    priority_ranking: list[int] = field(default_factory=list)

    # === 口袋属性 ===
    pocket_volume: float = 0.0
    pocket_druggability: float = 0.0

    def get_top_hotspots(self, n: int = 10) -> list[Hotspot]:
        """返回强度最高的 N 个热点。"""
        sorted_hs = sorted(
            self.hotspots,
            key=lambda h: h.interaction_intensity,
            reverse=True,
        )
        return sorted_hs[:n]

    def get_hotspots_by_type(
        self, htype: HotspotType
    ) -> list[Hotspot]:
        return [h for h in self.hotspots if h.hotspot_type == htype]

    @property
    def num_hotspots(self) -> int:
        return len(self.hotspots)
