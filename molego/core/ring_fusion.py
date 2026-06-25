"""
RingFusionEngine: 环融合操作引擎。
支持稠环（ortho-fusion）、螺环（spiro）、桥环（bridged）的构建。
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Any
from enum import Enum

from .molecular_graph import MolecularGraph, RingSystem


class FusionType(str, Enum):
    """环融合类型。"""
    ORTHO = "ortho"       # 稠环：共享一条边（2个原子）
    SPIRO = "spiro"       # 螺环：共享一个原子
    BRIDGED = "bridged"   # 桥环：共享多个不相邻原子


@dataclass
class FusionPlan:
    """环融合计划。"""
    fusion_type: FusionType
    target_ring_idx: int           # 目标已有环索引
    new_ring_atoms: list[int]      # 新环原子类型
    shared_atoms: list[int]        # 共享原子在目标环中的索引
    bond_orders: list[int] = None  # 新环内键级（默认全单键或芳香）
    aromatic: bool = False


# 常见环模板：(name, atom_types, default_aromatic, fusion_sites)
# fusion_sites: list of (idx_a, idx_b) — 每组是可选的共享边在模板中的位置
RING_TEMPLATES = {
    # 芳香环
    "benzene": ([6, 6, 6, 6, 6, 6], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
    "pyridine": ([6, 6, 7, 6, 6, 6], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
    "pyrimidine": ([6, 6, 7, 6, 7, 6], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
    "imidazole": ([6, 6, 7, 6, 7], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    "thiophene": ([6, 6, 16, 6, 6], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    "furan": ([6, 6, 8, 6, 6], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    "pyrrole": ([6, 6, 7, 6, 6], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    "oxazole": ([6, 6, 8, 6, 7], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    "thiazole": ([6, 6, 16, 6, 7], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    "triazole": ([6, 7, 7, 6, 7], True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),

    # 非芳香环
    "cyclopropane": ([6, 6, 6], False, [(0, 1), (1, 2), (2, 0)]),
    "cyclobutane": ([6, 6, 6, 6], False, [(0, 1), (1, 2), (2, 3), (3, 0)]),
    "cyclopentane": ([6, 6, 6, 6, 6], False, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    "cyclohexane": ([6, 6, 6, 6, 6, 6], False, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
    "piperidine": ([6, 6, 6, 6, 7, 6], False, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
    "piperazine": ([6, 6, 7, 6, 6, 7], False, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
    "morpholine": ([6, 6, 8, 6, 6, 7], False, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
    "pyrrolidine": ([6, 6, 7, 6, 6], False, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
    "oxetane": ([6, 6, 8, 6], False, [(0, 1), (1, 2), (2, 3), (3, 0)]),
    "azetidine": ([6, 6, 7, 6], False, [(0, 1), (1, 2), (2, 3), (3, 0)]),
}


class RingFusionEngine:
    """
    环融合引擎。

    在 MolecularGraph 上执行环融合操作：
    1. 稠环（ortho-fusion）：苯环 + 苯环 → 萘
    2. 螺环（spiro）：环己烷 + 环戊烷 → 螺[4.5]癸烷
    3. 桥环（bridged）：双环连接
    """

    def __init__(self):
        self.templates = RING_TEMPLATES

    def plan_fusion(
        self,
        graph: MolecularGraph,
        target_ring_idx: int,
        new_ring_name: str,
        fusion_type: FusionType = FusionType.ORTHO,
        shared_edge_idx: Optional[tuple[int, int]] = None,
    ) -> Optional[FusionPlan]:
        """
        规划环融合操作。

        Args:
            graph: 当前分子图
            target_ring_idx: 目标环索引
            new_ring_name: 新环模板名称（如 "benzene"）
            fusion_type: 融合类型
            shared_edge_idx: 共享边的两个原子索引

        Returns:
            FusionPlan 或 None
        """
        if new_ring_name not in self.templates:
            return None
        if target_ring_idx >= len(graph.ring_systems):
            return None

        target_ring = graph.ring_systems[target_ring_idx]
        template = self.templates[new_ring_name]
        # Handle both old 2-tuple and new 3-tuple formats
        if len(template) == 3:
            new_atoms, aromatic, fusion_sites = template
        else:
            new_atoms, aromatic = template
            fusion_sites = None

        if fusion_type == FusionType.ORTHO:
            # 稠环需要 2 个共享原子
            if shared_edge_idx is None:
                # 自动选择共享边：取目标环的第一条边
                atoms = target_ring.atom_indices
                if len(atoms) < 2:
                    return None
                shared_edge_idx = (atoms[0], atoms[1])

            # 验证共享边存在
            if graph.get_bond_between(shared_edge_idx[0], shared_edge_idx[1]) is None:
                return None

            return FusionPlan(
                fusion_type=fusion_type,
                target_ring_idx=target_ring_idx,
                new_ring_atoms=new_atoms,
                shared_atoms=list(shared_edge_idx),
                aromatic=aromatic,
            )

        elif fusion_type == FusionType.SPIRO:
            # 螺环需要 1 个共享原子
            shared_atom = shared_edge_idx[0] if shared_edge_idx else target_ring.atom_indices[0]

            return FusionPlan(
                fusion_type=fusion_type,
                target_ring_idx=target_ring_idx,
                new_ring_atoms=new_atoms,
                shared_atoms=[shared_atom],
                aromatic=aromatic,
            )

        return None

    def execute_fusion(
        self,
        graph: MolecularGraph,
        plan: FusionPlan,
    ) -> Optional[int]:
        """
        执行环融合操作。

        Returns:
            新环系统索引，失败返回 None
        """
        if plan.fusion_type == FusionType.ORTHO:
            return self._execute_ortho_fusion(graph, plan)
        elif plan.fusion_type == FusionType.SPIRO:
            return self._execute_spiro_fusion(graph, plan)
        elif plan.fusion_type == FusionType.BRIDGED:
            return self._execute_bridged_fusion(graph, plan)
        return None

    def _execute_ortho_fusion(
        self,
        graph: MolecularGraph,
        plan: FusionPlan,
    ) -> Optional[int]:
        """执行稠环融合。新环共享已有环的一条边。"""
        if len(plan.shared_atoms) < 2:
            return None

        shared_1, shared_2 = plan.shared_atoms[0], plan.shared_atoms[1]

        # 新环中非共享的原子
        # 完整环: shared_1 -> new_atoms -> shared_2 -> (back to shared_1)
        # 所以 new_ring_atoms 应该是完整环除去 2 个共享原子
        new_ring_size = len(plan.new_ring_atoms)
        if new_ring_size <= 2:
            return None

        # 非共享原子数
        non_shared_count = new_ring_size - 2
        non_shared_types = plan.new_ring_atoms[2:]  # 跳过前两个（由已有环提供）

        if len(non_shared_types) != non_shared_count:
            non_shared_types = [6] * non_shared_count  # 默认碳

        # 添加非共享原子
        new_atom_indices = []
        for atomic_num in non_shared_types:
            idx = graph.add_atom(
                atomic_num=atomic_num,
                is_aromatic=plan.aromatic,
            )
            new_atom_indices.append(idx)

        # 新环的完整原子序列: shared_1, new_atoms, shared_2
        full_ring_atoms = [shared_1] + new_atom_indices + [shared_2]

        # 添加新环内键
        bond_order = 4 if plan.aromatic else 1
        for i in range(len(full_ring_atoms) - 1):
            graph.add_bond(
                full_ring_atoms[i], full_ring_atoms[i + 1],
                bond_order, is_aromatic=plan.aromatic,
            )

        # 注册环系统
        new_ring_idx = len(graph.ring_systems)
        rs = RingSystem(
            ring_idx=new_ring_idx,
            atom_indices=full_ring_atoms,
            is_aromatic=plan.aromatic,
            ring_size=len(full_ring_atoms),
            fused_neighbors=[plan.target_ring_idx],
            shared_atoms={plan.target_ring_idx: [shared_1, shared_2]},
        )
        graph.ring_systems.append(rs)

        # 更新目标环
        target = graph.ring_systems[plan.target_ring_idx]
        target.fused_neighbors.append(new_ring_idx)
        target.shared_atoms[new_ring_idx] = [shared_1, shared_2]

        # 更新原子环归属
        for atom_idx in full_ring_atoms:
            if atom_idx < len(graph.atoms):
                if new_ring_idx not in graph.atoms[atom_idx].ring_membership:
                    graph.atoms[atom_idx].ring_membership.append(new_ring_idx)

        return new_ring_idx

    def _execute_spiro_fusion(
        self,
        graph: MolecularGraph,
        plan: FusionPlan,
    ) -> Optional[int]:
        """执行螺环融合。共享一个原子。"""
        if len(plan.shared_atoms) < 1:
            return None

        spiro_atom = plan.shared_atoms[0]

        # 添加新环原子（不含共享原子）
        new_atom_indices = []
        for atomic_num in plan.new_ring_atoms:
            idx = graph.add_atom(atomic_num=atomic_num, is_aromatic=plan.aromatic)
            new_atom_indices.append(idx)

        # 新环：spiro_atom + new_atoms
        ring_atoms = [spiro_atom] + new_atom_indices

        # 添加键（包括闭合）
        bond_order = 4 if plan.aromatic else 1
        for i in range(len(ring_atoms) - 1):
            graph.add_bond(ring_atoms[i], ring_atoms[i + 1], bond_order, is_aromatic=plan.aromatic)
        graph.add_bond(ring_atoms[-1], ring_atoms[0], bond_order, is_aromatic=plan.aromatic)

        # 注册环系统
        new_ring_idx = len(graph.ring_systems)
        rs = RingSystem(
            ring_idx=new_ring_idx,
            atom_indices=ring_atoms,
            is_aromatic=plan.aromatic,
            ring_size=len(ring_atoms),
            spiro_atom=spiro_atom,
        )
        graph.ring_systems.append(rs)

        for atom_idx in ring_atoms:
            if atom_idx < len(graph.atoms):
                if new_ring_idx not in graph.atoms[atom_idx].ring_membership:
                    graph.atoms[atom_idx].ring_membership.append(new_ring_idx)

        return new_ring_idx

    def _execute_bridged_fusion(
        self,
        graph: MolecularGraph,
        plan: FusionPlan,
    ) -> Optional[int]:
        """执行桥环融合（共享多个不相邻原子）。"""
        # 桥环与稠环类似，但共享原子不相邻
        if len(plan.shared_atoms) < 2:
            return None

        # 添加新环原子
        new_atom_indices = []
        for atomic_num in plan.new_ring_atoms:
            idx = graph.add_atom(atomic_num=atomic_num, is_aromatic=plan.aromatic)
            new_atom_indices.append(idx)

        # 桥环连接方式：通过桥连原子连接共享原子
        shared = plan.shared_atoms
        ring_atoms = [shared[0]] + new_atom_indices + [shared[1]]

        bond_order = 4 if plan.aromatic else 1
        for i in range(len(ring_atoms) - 1):
            graph.add_bond(ring_atoms[i], ring_atoms[i + 1], bond_order)

        new_ring_idx = len(graph.ring_systems)
        rs = RingSystem(
            ring_idx=new_ring_idx,
            atom_indices=ring_atoms,
            is_aromatic=plan.aromatic,
            ring_size=len(ring_atoms),
        )
        graph.ring_systems.append(rs)

        for atom_idx in ring_atoms:
            if atom_idx < len(graph.atoms):
                if new_ring_idx not in graph.atoms[atom_idx].ring_membership:
                    graph.atoms[atom_idx].ring_membership.append(new_ring_idx)

        return new_ring_idx

    @staticmethod
    def validate_fusion(
        graph: MolecularGraph,
        new_ring_idx: int,
    ) -> tuple[bool, list[str]]:
        """
        验证环融合的化学合理性。

        Returns:
            (is_valid, violations)
        """
        violations = []

        if new_ring_idx >= len(graph.ring_systems):
            return False, ["Ring system index out of range"]

        rs = graph.ring_systems[new_ring_idx]

        # 检查环大小
        if rs.ring_size < 3:
            violations.append(f"Ring too small: {rs.ring_size}")

        # 检查原子价态
        for atom_idx in rs.atom_indices:
            if atom_idx >= len(graph.atoms):
                continue
            atom = graph.atoms[atom_idx]
            max_valence = {6: 4, 7: 3, 8: 2, 16: 6}.get(atom.atomic_num, 4)

            # 计算当前价态
            current_valence = 0
            for bond in graph.bonds:
                if bond.begin == atom_idx or bond.end == atom_idx:
                    current_valence += bond.bond_order

            if current_valence > max_valence:
                violations.append(
                    f"Atom {atom_idx} (Z={atom.atomic_num}): "
                    f"valence {current_valence} > max {max_valence}"
                )

        # 检查芳香环连续性
        if rs.is_aromatic:
            for i in range(len(rs.atom_indices) - 1):
                bond = graph.get_bond_between(rs.atom_indices[i], rs.atom_indices[i + 1])
                if bond is None or not bond.is_aromatic:
                    violations.append(
                        f"Aromatic ring {new_ring_idx}: "
                        f"non-aromatic bond at {rs.atom_indices[i]}-{rs.atom_indices[i + 1]}"
                    )
                    break

        return len(violations) == 0, violations
