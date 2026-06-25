"""
MolecularValidationSystem: 分子验证系统。
对构建完成的分子进行最终物理约束校验。
"""

from __future__ import annotations
from typing import Optional
import torch

from .constraint_engine import (
    GeometryEnergyConstraintEngine,
    ConstraintConfig,
    ConstraintResult,
)
from ..core.molecular_state import MolecularState


class MolecularValidationSystem:
    """
    分子验证系统。
    整合约束引擎和额外验证逻辑。
    """

    def __init__(self, config: Optional[ConstraintConfig] = None):
        self.constraint_engine = GeometryEnergyConstraintEngine(config)

    def validate(
        self,
        state: MolecularState,
        atom_types: Optional[list[int]] = None,
        bonds: Optional[list[tuple[int, int, int]]] = None,
    ) -> ConstraintResult:
        """全面验证分子状态。"""
        if state.atom_positions is None:
            return ConstraintResult(is_valid=False, violations=["No atom positions"])

        coords = state.atom_positions
        if atom_types is None:
            atom_types = (
                state.atom_types.tolist()
                if state.atom_types is not None
                else [6] * coords.shape[0]
            )
        if bonds is None:
            bonds = self._infer_bonds(coords)

        result = self.constraint_engine.validate(
            atom_types=atom_types,
            coords=coords,
            bonds=bonds,
        )

        # 更新状态
        state.is_valid = result.is_valid
        state.constraint_violations = result.violations
        state.conformational_energy = result.conformational_energy
        state.strain_energy = result.strain_energy

        return result

    def _infer_bonds(
        self,
        coords: torch.Tensor,
        threshold: float = 1.6,
    ) -> list[tuple[int, int, 1]]:
        """从坐标推断键（简化版）。

        使用更严格的阈值 (1.6 Å) 来减少虚假键连接。
        典型 C-C 单键 ~1.54 Å，C=N ~1.27 Å，C=O ~1.23 Å。
        """
        bonds = []
        N = coords.shape[0]
        for i in range(N):
            for j in range(i + 1, N):
                dist = (coords[i] - coords[j]).norm().item()
                # 仅在合理键长范围内推断键（0.8 ~ 1.6 Å）
                if 0.8 < dist < threshold:
                    bonds.append((i, j, 1))
        return bonds

    def batch_validate(
        self,
        states: list[MolecularState],
    ) -> list[ConstraintResult]:
        """批量验证。"""
        return [self.validate(s) for s in states]
