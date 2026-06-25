"""
MolecularGraphEncoder: 分子图 GNN 编码器。
将 MolecularGraph 编码为节点级和图级嵌入，供 planner 和 scoring 使用。

支持 SchNet-style 消息传递 + 邻居注意力。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.molecular_graph import MolecularGraph


class GaussianSmearing(nn.Module):
    """高斯径向基函数（距离编码）。"""

    def __init__(self, start: float = 0.0, stop: float = 5.0, num_gaussians: int = 50):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.register_buffer("offset", offset)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.coeff * (dist.unsqueeze(-1) - self.offset) ** 2)


class AtomEmbedding(nn.Module):
    """原子特征嵌入。"""

    def __init__(self, hidden_dim: int = 256, max_atomic_num: int = 100):
        super().__init__()
        self.atom_type_embed = nn.Embedding(max_atomic_num, hidden_dim)
        self.degree_embed = nn.Embedding(10, hidden_dim // 4)
        self.charge_embed = nn.Embedding(10, hidden_dim // 4)
        self.hybrid_embed = nn.Embedding(8, hidden_dim // 4)
        self.aromatic_embed = nn.Embedding(2, hidden_dim // 4)
        self.ring_embed = nn.Embedding(6, hidden_dim // 4)  # 环归属数 0-5

        self.proj = nn.Linear(hidden_dim + hidden_dim // 4 * 5, hidden_dim)

    def forward(
        self,
        atomic_nums: torch.Tensor,
        degrees: torch.Tensor,
        charges: torch.Tensor,
        hybridizations: torch.Tensor,
        is_aromatic: torch.Tensor,
        num_rings: torch.Tensor,
    ) -> torch.Tensor:
        x = self.atom_type_embed(atomic_nums)
        deg = self.degree_embed(degrees)
        chg = self.charge_embed(charges.clamp(0, 9))
        hyb = self.hybrid_embed(hybridizations.clamp(0, 7))
        ar = self.aromatic_embed(is_aromatic.clamp(0, 1))
        ring = self.ring_embed(num_rings.clamp(0, 5))
        return self.proj(torch.cat([x, deg, chg, hyb, ar, ring], dim=-1))


class InteractionLayer(nn.Module):
    """SchNet-style 消息传递层（含距离滤波 + 边类型嵌入）。"""

    def __init__(self, hidden_dim: int = 256, num_rbf: int = 50, cutoff: float = 5.0):
        super().__init__()
        self.cutoff = cutoff

        # 距离滤波
        self.rbf = GaussianSmearing(0.0, cutoff, num_rbf)
        self.filter_proj = nn.Sequential(
            nn.Linear(num_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 消息与更新
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,            # (N, H) 节点特征
        pos: torch.Tensor,          # (N, 3) 节点坐标
        edge_index: torch.Tensor,   # (2, E) 边索引
        edge_emb: Optional[torch.Tensor] = None,  # (E, H) 边类型嵌入
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]

        # 距离
        diff = pos[src] - pos[dst]
        dist = diff.norm(dim=-1)

        # 距离滤波
        rbf_features = self.rbf(dist)                     # (E, num_rbf)
        filter_weight = self.filter_proj(rbf_features)    # (E, H)

        # 注入边类型信息
        if edge_emb is not None:
            filter_weight = filter_weight + edge_emb

        # 距离截断
        cutoff_weight = 0.5 * (1 + torch.cos(dist * 3.14159 / self.cutoff))
        cutoff_weight = cutoff_weight.unsqueeze(-1)       # (E, 1)

        # 消息
        messages = x[src] * filter_weight * cutoff_weight  # (E, H)
        messages = self.message_mlp(messages)               # (E, H)

        # 聚合（scatter_add）
        N = x.shape[0]
        agg = torch.zeros(N, x.shape[-1], device=x.device)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(messages), messages)

        # 更新
        update = self.update_mlp(torch.cat([x, agg], dim=-1))
        return self.norm(x + update)


class AttentionPooling(nn.Module):
    """注意力池化层：节点特征 → 图级特征。"""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,       # (N, H)
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (N, H) 节点特征
            batch: (N,) batch 索引（用于 batched 图）

        Returns:
            (B, H) 图级特征
        """
        gate_logits = self.gate(x)  # (N, 1)

        if batch is None:
            weights = F.softmax(gate_logits, dim=0)  # (N, 1)
            return (x * weights).sum(dim=0, keepdim=True)  # (1, H)

        # Batched 版本
        B = batch.max().item() + 1
        out = torch.zeros(B, x.shape[-1], device=x.device)
        for b in range(B):
            mask = batch == b
            if mask.sum() == 0:
                continue
            xb = x[mask]
            gw = gate_logits[mask]
            w = F.softmax(gw, dim=0)
            out[b] = (xb * w).sum(dim=0)
        return out


class MolecularGraphEncoder(nn.Module):
    """
    分子图 GNN 编码器。

    输入 MolecularGraph，输出节点嵌入和图嵌入。
    用于 planner 的条件输入和 scoring 的分子表征。
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_rbf: int = 50,
        cutoff: float = 5.0,
        max_atomic_num: int = 100,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 原子嵌入
        self.atom_embedding = AtomEmbedding(hidden_dim, max_atomic_num)

        # 边类型嵌入
        self.bond_type_embed = nn.Embedding(5, hidden_dim // 4)  # 0-4 bond orders
        self.edge_proj = nn.Linear(hidden_dim // 4, hidden_dim)

        # 消息传递层
        self.interaction_layers = nn.ModuleList([
            InteractionLayer(hidden_dim, num_rbf, cutoff)
            for _ in range(num_layers)
        ])

        # 池化
        self.pooling = AttentionPooling(hidden_dim)

        # 输出投影
        self.node_output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.graph_output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        node_features: torch.Tensor,   # (N, 7) 原子特征矩阵
        pos: torch.Tensor,             # (N, 3) 坐标
        edge_index: torch.Tensor,      # (2, E) 边索引
        edge_attr: Optional[torch.Tensor] = None,  # (E,) 边类型
        batch: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        前向传播。

        Args:
            node_features: (N, 7) [atomic_num, degree, charge, hybrid, aromatic, num_rings, is_ring]
            pos: (N, 3) 原子坐标
            edge_index: (2, E) 边索引
            edge_attr: (E,) 键类型
            batch: (N,) batch 索引

        Returns:
            node_embeddings: (N, H) 节点嵌入
            graph_embedding: (B, H) 图嵌入
        """
        # 解包节点特征
        atomic_nums = node_features[:, 0].long()
        degrees = node_features[:, 1].long()
        charges = node_features[:, 2].long()
        hybridizations = node_features[:, 3].long()
        is_aromatic = node_features[:, 4].long()
        num_rings = node_features[:, 5].long()
        # is_in_ring = node_features[:, 6].long()  # 未使用

        # 原子嵌入
        x = self.atom_embedding(
            atomic_nums, degrees, charges,
            hybridizations, is_aromatic, num_rings,
        )

        # 边嵌入（加到消息传递中）
        edge_emb = None
        if edge_attr is not None:
            edge_emb = self.edge_proj(self.bond_type_embed(edge_attr.long()))

        # 消息传递
        for layer in self.interaction_layers:
            x = layer(x, pos, edge_index, edge_emb=edge_emb)

        # 输出
        node_emb = self.node_output(x)
        graph_emb = self.graph_output(self.pooling(node_emb, batch))

        return {
            "node_embeddings": node_emb,
            "graph_embedding": graph_emb,
        }

    @torch.no_grad()
    def encode_molecular_graph(
        self,
        mol_graph: MolecularGraph,
        device: str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """
        编码 MolecularGraph 对象。

        Args:
            mol_graph: 分子图
            device: 计算设备

        Returns:
            node_embeddings: (N, H)
            graph_embedding: (1, H)
        """
        if mol_graph.num_atoms == 0:
            H = self.hidden_dim
            return {
                "node_embeddings": torch.zeros(1, H, device=device),
                "graph_embedding": torch.zeros(1, H, device=device),
            }

        # 节点特征
        feats = mol_graph.get_node_features()
        node_feat = torch.tensor([
            [
                f["atomic_num"], f["degree"], f["formal_charge"],
                f["hybridization"], f["is_aromatic"], f["num_rings"], f["is_in_ring"],
            ]
            for f in feats
        ], dtype=torch.float, device=device)

        # 坐标
        positions = []
        for atom in mol_graph.atoms:
            if atom.position is not None:
                positions.append(atom.position)
            else:
                positions.append(torch.zeros(3))
        pos = torch.stack(positions).to(device)

        # 边
        edge_index, edge_attr_list = mol_graph.to_edge_index()
        ei = torch.tensor(edge_index, dtype=torch.long, device=device)
        ea = torch.tensor([e[0] for e in edge_attr_list], dtype=torch.long, device=device)

        return self.forward(node_feat, pos, ei, ea)
