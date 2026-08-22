"""
GeometryEnergyConstraintEngine: 几何/能量约束引擎。
MoLego "生成时实时硬约束" 核心卖点的核心体现。
实时强制每一步分子规划与构建符合 SE(3) 几何约束、真实化学规则。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import torch
import torch.nn as nn
import math
import logging

logger = logging.getLogger(__name__)


@dataclass
class ConstraintConfig:
    """约束配置。"""
    # 价态
    enforce_valence: bool = True
    # 杂化
    enforce_hybridization: bool = True
    # 键长
    min_bond_length: float = 0.8    # Å
    max_bond_length: float = 2.0    # Å
    # 键角
    min_bond_angle: float = 60.0    # 度
    max_bond_angle: float = 180.0   # 度
    # 空间碰撞
    steric_clash_threshold: float = 1.5  # Å
    # 芳香性
    enforce_aromaticity: bool = True
    # 环
    enforce_ring_validity: bool = True
    # 构象能量
    max_conformational_energy: float = 100.0  # kcal/mol
    # 应变能
    max_strain_energy: float = 50.0  # kcal/mol
    # 氢键
    h_bond_min_length: float = 2.5   # Å
    h_bond_max_length: float = 3.5   # Å
    h_bond_min_angle: float = 120.0  # 度
    h_bond_max_angle: float = 180.0  # 度
    # SE(3) 不变性
    enforce_se3_invariance: bool = True


@dataclass
class ConstraintResult:
    """约束校验结果。"""
    is_valid: bool = True
    violations: list[str] = field(default_factory=list)
    conformational_energy: float = 0.0
    strain_energy: float = 0.0
    passed_checks: int = 0
    total_checks: int = 0
    h_bond_angle_violations: int = 0
    aromaticity_violations: int = 0
    ring_validity_violations: int = 0


class ValenceChecker:
    """价态校验。"""
    MAX_VALENCES = {1: 1, 6: 4, 7: 3, 8: 2, 9: 1, 15: 5, 16: 6, 17: 1, 35: 1, 53: 1}

    @classmethod
    def check(cls, atom_types: list[int], bonds: list[tuple[int, int, int]]) -> list[str]:
        violations = []
        bond_counts = {}
        for a1, a2, order in bonds:
            # Protocol bond order 4 is an aromatic marker, not a numerical
            # valence contribution.  Count it as one graph edge here so fused
            # aromatic atoms with three aromatic neighbours are not rejected
            # as valence 4.5.  Exact aromatic valence and sanitize decisions
            # belong to RDKitStructureTool, which runs as the required Tier-0
            # gate before this coarse geometry checker.
            valence_order = 1 if order == 4 else order
            bond_counts[a1] = bond_counts.get(a1, 0.0) + valence_order
            bond_counts[a2] = bond_counts.get(a2, 0.0) + valence_order

        for i, atype in enumerate(atom_types):
            max_val = cls.MAX_VALENCES.get(atype, 4)
            current_val = bond_counts.get(i, 0)
            if current_val > max_val:
                violations.append(
                    f"Atom {i} (type {atype}): valence {current_val:g} > max {max_val}"
                )
        return violations


class BondLengthChecker:
    """键长校验。"""

    @classmethod
    def check(
        cls,
        coords: torch.Tensor,
        bonds: list[tuple[int, int, int]],
        min_len: float = 0.8,
        max_len: float = 2.0,
    ) -> list[str]:
        violations = []
        for a1, a2, _ in bonds:
            if a1 >= coords.shape[0] or a2 >= coords.shape[0]:
                continue
            dist = (coords[a1] - coords[a2]).norm().item()
            if dist < min_len:
                violations.append(f"Bond {a1}-{a2}: length {dist:.3f} < min {min_len}")
            elif dist > max_len:
                violations.append(f"Bond {a1}-{a2}: length {dist:.3f} > max {max_len}")
        return violations


class BondAngleChecker:
    """键角校验。"""

    @classmethod
    def check(
        cls,
        coords: torch.Tensor,
        angles: list[tuple[int, int, int]],  # (a, center, b)
        min_angle: float = 60.0,
        max_angle: float = 180.0,
    ) -> list[str]:
        violations = []
        for a, c, b in angles:
            if max(a, b, c) >= coords.shape[0]:
                continue
            v1 = coords[a] - coords[c]
            v2 = coords[b] - coords[c]
            cos_angle = torch.dot(v1, v2) / (v1.norm() * v2.norm() + 1e-8)
            angle = torch.acos(cos_angle.clamp(-1, 1)).item() * 180 / math.pi
            if angle < min_angle:
                violations.append(f"Angle {a}-{c}-{b}: {angle:.1f}° < min {min_angle}°")
            elif angle > max_angle:
                violations.append(f"Angle {a}-{c}-{b}: {angle:.1f}° > max {max_angle}°")
        return violations


class StericClashDetector:
    """空间碰撞检测。

    排除直接成键和通过中间原子成角的原子对（1-2, 1-3 邻居），
    仅检测非键原子对之间的空间碰撞。
    """

    @classmethod
    def check(
        cls,
        coords: torch.Tensor,
        threshold: float = 1.5,
        bonds: Optional[list[tuple[int, int, int]]] = None,
    ) -> list[str]:
        violations = []
        N = coords.shape[0]

        # Build exclusion set from bond topology
        bonded: set[tuple[int, int]] = set()
        adj: dict[int, set[int]] = {i: set() for i in range(N)}

        if bonds is not None:
            for a1, a2, _ in bonds:
                if a1 < N and a2 < N:
                    bonded.add((min(a1, a2), max(a1, a2)))
                    adj[a1].add(a2)
                    adj[a2].add(a1)

        # 1-3 neighbors (angle): two atoms sharing a common neighbor
        angle_neighbors: set[tuple[int, int]] = set()
        for center in range(N):
            neighbors = list(adj[center])
            for i in range(len(neighbors)):
                for j in range(i + 1, len(neighbors)):
                    a, b = neighbors[i], neighbors[j]
                    angle_neighbors.add((min(a, b), max(a, b)))

        for i in range(N):
            for j in range(i + 1, N):
                pair = (i, j)
                # Skip bonded pairs (1-2)
                if pair in bonded:
                    continue
                # Skip angle pairs (1-3)
                if pair in angle_neighbors:
                    continue
                dist = (coords[i] - coords[j]).norm().item()
                if dist < threshold:
                    violations.append(f"Clash: atoms {i}-{j} dist {dist:.3f} < {threshold}")
        return violations


class BondGeometryValidator:
    """
    成键几何校验器。
    当新碎片加入时，校验新形成键的键长是否在合理范围内。
    基于原子类型和键级查表校验。
    """

    # 典型键长 (Å) — (atomic_num_1, atomic_num_2, bond_order) -> (min, max, ideal)
    # bond_order: 1=single, 2=double, 3=triple, 4=aromatic
    BOND_LENGTH_TABLE: dict[tuple[int, int, int], tuple[float, float, float]] = {
        # C-C bonds
        (6, 6, 1): (1.45, 1.65, 1.54),   # C-C single
        (6, 6, 2): (1.28, 1.42, 1.34),   # C=C double
        (6, 6, 3): (1.15, 1.25, 1.20),   # C≡C triple
        (6, 6, 4): (1.35, 1.45, 1.40),   # C-C aromatic
        # C-N bonds
        (6, 7, 1): (1.40, 1.55, 1.47),   # C-N single
        (6, 7, 2): (1.22, 1.35, 1.27),   # C=N double
        (6, 7, 3): (1.13, 1.20, 1.16),   # C≡N triple
        (6, 7, 4): (1.30, 1.42, 1.35),   # C-N aromatic
        # C-O bonds
        (6, 8, 1): (1.35, 1.50, 1.43),   # C-O single
        (6, 8, 2): (1.18, 1.30, 1.23),   # C=O double
        # C-S bonds
        (6, 16, 1): (1.70, 1.90, 1.82),  # C-S single
        (6, 16, 2): (1.55, 1.70, 1.62),  # C=S double
        # C-F, C-Cl, C-Br, C-I
        (6, 9, 1): (1.30, 1.42, 1.36),   # C-F
        (6, 17, 1): (1.70, 1.85, 1.78),  # C-Cl
        (6, 35, 1): (1.85, 2.00, 1.93),  # C-Br
        (6, 53, 1): (2.05, 2.20, 2.13),  # C-I
        # N-N bonds
        (7, 7, 1): (1.35, 1.50, 1.45),   # N-N single
        (7, 7, 2): (1.20, 1.32, 1.25),   # N=N double
        (7, 7, 3): (1.08, 1.18, 1.13),   # N≡N triple
        # N-O bonds
        (7, 8, 1): (1.35, 1.50, 1.43),   # N-O single
        (7, 8, 2): (1.18, 1.30, 1.23),   # N=O double
        # O-O bonds
        (8, 8, 1): (1.40, 1.55, 1.48),   # O-O single
        # C-H bonds
        (6, 1, 1): (1.05, 1.15, 1.09),   # C-H
        # N-H bonds
        (7, 1, 1): (0.97, 1.07, 1.01),   # N-H
        # O-H bonds
        (8, 1, 1): (0.92, 1.02, 0.96),   # O-H
        # S-H bonds
        (16, 1, 1): (1.30, 1.40, 1.35),  # S-H
        # P-O bonds
        (15, 8, 1): (1.50, 1.65, 1.57),  # P-O single
        (15, 8, 2): (1.40, 1.55, 1.48),  # P=O double
    }

    # 默认键长范围（未知键型）
    DEFAULT_BOND_RANGE = (0.8, 2.2)

    @classmethod
    def get_expected_bond_length(
        cls,
        atom_type_1: int,
        atom_type_2: int,
        bond_order: int = 1,
    ) -> tuple[float, float, float]:
        """
        获取预期键长范围。

        Returns:
            (min_length, max_length, ideal_length) in Å
        """
        # Try both orderings
        key = (atom_type_1, atom_type_2, bond_order)
        if key in cls.BOND_LENGTH_TABLE:
            return cls.BOND_LENGTH_TABLE[key]

        key_rev = (atom_type_2, atom_type_1, bond_order)
        if key_rev in cls.BOND_LENGTH_TABLE:
            return cls.BOND_LENGTH_TABLE[key_rev]

        # Fallback: use default range
        return (cls.DEFAULT_BOND_RANGE[0], cls.DEFAULT_BOND_RANGE[1], 1.5)

    @classmethod
    def check_new_bond(
        cls,
        coords: torch.Tensor,
        atom_idx_1: int,
        atom_idx_2: int,
        atom_type_1: int,
        atom_type_2: int,
        bond_order: int = 1,
        tolerance: float = 0.15,
    ) -> list[str]:
        """
        校验新形成键的键长是否合理。

        Args:
            coords: (N, 3) 原子坐标
            atom_idx_1: 原子1索引
            atom_idx_2: 原子2索引
            atom_type_1: 原子1原子序数
            atom_type_2: 原子2原子序数
            bond_order: 键级 (1=single, 2=double, 3=triple, 4=aromatic)
            tolerance: 容差（Å），在理想键长基础上的浮动范围

        Returns:
            violations 列表
        """
        violations = []
        if max(atom_idx_1, atom_idx_2) >= coords.shape[0]:
            violations.append(
                f"Bond check: atom index {max(atom_idx_1, atom_idx_2)} out of range "
                f"(total atoms: {coords.shape[0]})"
            )
            return violations

        dist = (coords[atom_idx_1] - coords[atom_idx_2]).norm().item()
        min_len, max_len, ideal_len = cls.get_expected_bond_length(
            atom_type_1, atom_type_2, bond_order
        )

        # Apply tolerance
        effective_min = max(min_len - tolerance, 0.5)
        effective_max = max_len + tolerance

        if dist < effective_min:
            violations.append(
                f"New bond ({atom_idx_1})-({atom_idx_2}): length {dist:.3f}Å < "
                f"expected min {effective_min:.3f}Å "
                f"[{atom_type_1}-{atom_type_2}, order={bond_order}, ideal={ideal_len:.3f}Å]"
            )
        elif dist > effective_max:
            violations.append(
                f"New bond ({atom_idx_1})-({atom_idx_2}): length {dist:.3f}Å > "
                f"expected max {effective_max:.3f}Å "
                f"[{atom_type_1}-{atom_type_2}, order={bond_order}, ideal={ideal_len:.3f}Å]"
            )

        return violations

    @classmethod
    def validate_fragment_attachment(
        cls,
        existing_coords: torch.Tensor,
        fragment_coords: torch.Tensor,
        attachment_idx_existing: int,
        attachment_idx_fragment: int,
        existing_atom_type: int,
        fragment_atom_type: int,
        bond_order: int = 1,
    ) -> tuple[torch.Tensor, list[str]]:
        """
        校验碎片附着时的键长，并在必要时调整碎片坐标。

        Args:
            existing_coords: (N, 3) 已有分子坐标
            fragment_coords: (K, 3) 碎片坐标
            attachment_idx_existing: 已有分子上连接点索引
            attachment_idx_fragment: 碎片上连接点索引
            existing_atom_type: 已有连接点原子类型
            fragment_atom_type: 碎片连接点原子类型
            bond_order: 键级

        Returns:
            (adjusted_fragment_coords, violations)
        """
        violations = []
        _, _, ideal_len = cls.get_expected_bond_length(
            existing_atom_type, fragment_atom_type, bond_order
        )

        anchor_pos = existing_coords[attachment_idx_existing]
        frag_attach_pos = fragment_coords[attachment_idx_fragment]
        current_dist = (anchor_pos - frag_attach_pos).norm().item()

        if current_dist < 1e-6:
            # Fragment is at the same position as anchor — need to offset
            offset = torch.tensor([ideal_len, 0.0, 0.0], device=fragment_coords.device)
            fragment_coords = fragment_coords + offset
            violations.append(
                f"Fragment at anchor position, offset by {ideal_len:.3f}Å"
            )
        else:
            # Scale fragment positions to achieve ideal bond length
            direction = (frag_attach_pos - anchor_pos) / current_dist
            target_pos = anchor_pos + direction * ideal_len
            translation = target_pos - frag_attach_pos
            fragment_coords = fragment_coords + translation

        # Verify the result
        new_dist = (anchor_pos - fragment_coords[attachment_idx_fragment]).norm().item()
        min_len, max_len, _ = cls.get_expected_bond_length(
            existing_atom_type, fragment_atom_type, bond_order
        )
        if not (min_len - 0.1 <= new_dist <= max_len + 0.1):
            violations.append(
                f"Fragment attachment bond length {new_dist:.3f}Å outside expected "
                f"range [{min_len:.3f}, {max_len:.3f}]Å after adjustment"
            )

        return fragment_coords, violations


class ConformationalEnergyEstimator:
    """构象/应变能估算（简化力场）。

    包含:
    - 键伸缩 (bond stretching): harmonic
    - 键角弯曲 (angle bending): harmonic
    """

    # 理想键角（度）按中心原子杂化
    IDEAL_ANGLES = {
        # sp3: 109.5°
        3: 109.5,
        # sp2: 120°
        2: 120.0,
        # sp: 180°
        1: 180.0,
    }

    @classmethod
    def _infer_angles(
        cls,
        bonds: list[tuple[int, int, int]],
        n_atoms: int,
    ) -> list[tuple[int, int, int]]:
        """从键列表推导所有键角 (a, center, b)。"""
        # Build adjacency list
        adj: dict[int, list[int]] = {i: [] for i in range(n_atoms)}
        for a1, a2, _ in bonds:
            if a1 < n_atoms and a2 < n_atoms:
                adj[a1].append(a2)
                adj[a2].append(a1)

        angles = []
        for center in range(n_atoms):
            neighbors = adj[center]
            for i in range(len(neighbors)):
                for j in range(i + 1, len(neighbors)):
                    angles.append((neighbors[i], center, neighbors[j]))
        return angles

    @classmethod
    def estimate(
        cls,
        coords: torch.Tensor,
        bonds: list[tuple[int, int, int]],
        atom_types: Optional[list[int]] = None,
        k_bond: float = 300.0,     # kcal/mol/Å²
        k_angle: float = 50.0,     # kcal/mol/rad²
        bond_rest: float = 1.5,    # Å
        angle_rest: float = 109.5, # 度
    ) -> tuple[float, float]:
        """返回 (conformational_energy, strain_energy)。"""
        conf_energy = 0.0
        N = coords.shape[0]

        # 1. 键伸缩能
        bond_orders: dict[tuple[int, int], int] = {}
        for a1, a2, order in bonds:
            if max(a1, a2) >= N:
                continue
            bond_orders[(min(a1, a2), max(a1, a2))] = order
            dist = (coords[a1] - coords[a2]).norm().item()
            expected_length = bond_rest
            if atom_types is not None and max(a1, a2) < len(atom_types):
                _, _, expected_length = BondGeometryValidator.get_expected_bond_length(
                    atom_types[a1], atom_types[a2], order
                )
            else:
                expected_length = {
                    1: bond_rest,
                    2: 1.34,
                    3: 1.20,
                    4: 1.40,
                }.get(order, bond_rest)
            conf_energy += 0.5 * k_bond * (dist - expected_length) ** 2

        # 2. 键角弯曲能
        angles = cls._infer_angles(bonds, N)
        for a, c, b in angles:
            if max(a, b, c) >= N:
                continue
            v1 = coords[a] - coords[c]
            v2 = coords[b] - coords[c]
            n1, n2 = v1.norm(), v2.norm()
            if n1 < 1e-8 or n2 < 1e-8:
                continue
            cos_angle = torch.dot(v1, v2) / (n1 * n2 + 1e-8)
            angle_rad = torch.acos(cos_angle.clamp(-1, 1)).item()
            incident_orders = (
                bond_orders.get((min(a, c), max(a, c)), 1),
                bond_orders.get((min(b, c), max(b, c)), 1),
            )
            if 3 in incident_orders:
                expected_angle = 180.0
            elif any(order in {2, 4} for order in incident_orders):
                expected_angle = 120.0
            else:
                expected_angle = angle_rest
            expected_angle_rad = expected_angle * math.pi / 180.0
            conf_energy += 0.5 * k_angle * (
                angle_rad - expected_angle_rad
            ) ** 2

        # 简化应变能（环张力估算）
        strain_energy = max(0, conf_energy - 20.0)

        return conf_energy, strain_energy


class HBondAngleValidator:
    """氢键角度校验。验证供体-H...受体角度在 [120°, 180°] 范围内。"""

    @classmethod
    def check(
        cls,
        coords: torch.Tensor,
        h_bond_pairs: list[tuple[int, int]],
        donor_H_positions: Optional[torch.Tensor] = None,
        min_angle: float = 120.0,
        max_angle: float = 180.0,
    ) -> list[str]:
        """
        校验氢键角度。

        Args:
            coords: (N, 3) 原子坐标
            h_bond_pairs: [(donor_idx, acceptor_idx), ...] 氢键对
            donor_H_positions: (K, 3) 供体H原子坐标（如果已知）
            min_angle: 最小角度（度）
            max_angle: 最大角度（度）

        Returns:
            violations 列表
        """
        violations = []
        for donor, acceptor in h_bond_pairs:
            if max(donor, acceptor) >= coords.shape[0]:
                continue
            d_pos = coords[donor]
            a_pos = coords[acceptor]
            dist = (d_pos - a_pos).norm().item()

            if dist > 3.5 or dist < 1.5:
                violations.append(
                    f"H-bond {donor}-{acceptor}: dist {dist:.2f} outside H-bond range"
                )
                continue

            # Estimate angle using the donor-heavy-atom to acceptor direction
            # and a plausible H position
            # If donor_H_positions provided, use actual H; otherwise estimate
            if donor_H_positions is not None and donor < donor_H_positions.shape[0]:
                h_pos = donor_H_positions[donor]
            else:
                # Estimate H position: H is ~1.0Å from donor along D-A direction
                da_vec = a_pos - d_pos
                da_unit = da_vec / (da_vec.norm().clamp(min=1e-8))
                h_pos = d_pos + da_unit * 1.0  # approximate H position

            # Compute angle: donor-H...acceptor
            hd_vec = d_pos - h_pos  # H->D
            ha_vec = a_pos - h_pos  # H->A
            cos_angle = torch.dot(hd_vec, ha_vec) / (
                hd_vec.norm() * ha_vec.norm() + 1e-8
            )
            angle_deg = torch.acos(cos_angle.clamp(-1, 1)).item() * 180 / math.pi

            tolerance = 1e-4
            if angle_deg < min_angle - tolerance or angle_deg > max_angle + tolerance:
                violations.append(
                    f"H-bond angle {donor}-H...{acceptor}: {angle_deg:.1f}° "
                    f"not in [{min_angle}, {max_angle}]"
                )
        return violations


class AromaticityValidator:
    """芳香性校验。检查芳香环的电子数是否符合 4n+2 规则。"""

    # Hückel's rule: aromatic if pi-electron count = 4n+2 for n=0,1,2,...
    VALID_PI_COUNTS = {2, 6, 10, 14, 18}

    @classmethod
    def check(cls, ring_info: list[dict]) -> list[str]:
        """
        校验芳香环的电子数。

        Args:
            ring_info: list of dicts, each with keys:
                - "size": ring size (number of atoms)
                - "is_aromatic": bool
                - "pi_electrons": int (number of pi electrons)
                - "has_heteroatom": bool

        Returns:
            violations 列表
        """
        violations = []
        for i, ring in enumerate(ring_info):
            if not ring.get("is_aromatic", False):
                continue
            pi_count = ring.get("pi_electrons", 0)
            if pi_count not in cls.VALID_PI_COUNTS:
                violations.append(
                    f"Aromatic ring {i}: pi-electron count {pi_count} "
                    f"does not satisfy Hückel 4n+2 rule (valid: {cls.VALID_PI_COUNTS})"
                )
        return violations

    @classmethod
    def check_from_mol(cls, mol) -> list[str]:
        """
        从 RDKit 分子对象校验芳香性。

        pi 电子计数规则:
        - C (sp2, degree 3): 1 pi electron
        - N (sp2, degree 2, pyrrole-like): 2 pi electrons (lone pair in ring)
        - N (sp2, degree 3, pyridine-like): 1 pi electron (lone pair out of ring)
        - O, S in aromatic ring: 2 pi electrons (lone pair in ring)
        """
        violations = []
        try:
            from rdkit import Chem
            ri = mol.GetRingInfo()
            for ring_idx, ring_atoms in enumerate(ri.AtomRings()):
                atoms = [mol.GetAtomWithIdx(idx) for idx in ring_atoms]
                is_aromatic = all(a.GetIsAromatic() for a in atoms)
                if not is_aromatic:
                    continue
                pi_count = 0
                for atom in atoms:
                    anum = atom.GetAtomicNum()
                    if anum == 6:  # Carbon
                        pi_count += 1
                    elif anum == 7:  # Nitrogen
                        # Aromatic [nH] contributes its lone pair; pyridine-like
                        # aromatic n contributes one electron regardless of degree.
                        pi_count += 2 if atom.GetTotalNumHs() > 0 else 1
                    elif anum in (8, 16):  # O, S: lone pair in ring, 2 pi electrons
                        pi_count += 2
                    else:
                        pi_count += 1  # fallback
                if pi_count not in cls.VALID_PI_COUNTS:
                    violations.append(
                        f"Aromatic ring {ring_idx} ({[a.GetSymbol() for a in atoms]}): "
                        f"pi-electron count {pi_count} does not satisfy 4n+2 rule"
                    )
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"Aromaticity check failed: {e}")
        return violations


class RingValidityChecker:
    """环结构有效性校验。"""

    # Reasonable ring sizes in drug-like molecules
    MIN_RING_SIZE = 3
    MAX_RING_SIZE = 12
    MAX_FUSED_RING_SYSTEM_SIZE = 14  # max atoms in a fused ring system

    @classmethod
    def check(cls, ring_sizes: list[int], ring_types: Optional[list[str]] = None) -> list[str]:
        """
        校验环结构的有效性。

        Args:
            ring_sizes: 每个环的原子数
            ring_types: 每个环的类型（"aromatic", "aliphatic", "bridged", "spiro"）

        Returns:
            violations 列表
        """
        violations = []
        for i, size in enumerate(ring_sizes):
            if size < cls.MIN_RING_SIZE:
                violations.append(
                    f"Ring {i}: size {size} < minimum {cls.MIN_RING_SIZE}"
                )
            elif size > cls.MAX_RING_SIZE:
                violations.append(
                    f"Ring {i}: size {size} > maximum {cls.MAX_RING_SIZE}"
                )

        # Check for impossible small rings with certain constraints
        if ring_types:
            for i, (size, rtype) in enumerate(zip(ring_sizes, ring_types)):
                if rtype == "bridged" and size < 5:
                    violations.append(
                        f"Bridged ring {i}: size {size} too small for bridged system"
                    )
                if rtype == "spiro" and size < 3:
                    violations.append(
                        f"Spiro ring {i}: size {size} too small for spiro system"
                    )
        return violations

    @classmethod
    def check_from_mol(cls, mol) -> list[str]:
        """从 RDKit 分子对象校验环有效性。"""
        violations = []
        try:
            from rdkit import Chem
            ri = mol.GetRingInfo()
            ring_sizes = [len(ring) for ring in ri.AtomRings()]
            violations = cls.check(ring_sizes)

            # Check for overly strained small rings with heavy atoms
            for ring_idx, ring_atoms in enumerate(ri.AtomRings()):
                if len(ring_atoms) == 3:
                    # Cyclopropane: check if it has too many heavy substituents
                    heavy_count = sum(
                        1 for idx in ring_atoms
                        if mol.GetAtomWithIdx(idx).GetAtomicNum() > 1
                    )
                    if heavy_count < 3:
                        violations.append(
                            f"Ring {ring_idx}: cyclopropane with {heavy_count} heavy atoms"
                        )
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"Ring validity check failed: {e}")
        return violations


class GeometryEnergyConstraintEngine(nn.Module):
    """
    几何/能量约束引擎。
    实时强制每一步分子构建符合物理约束。
    非法结构在规划阶段直接 mask 屏蔽，拒绝生成后修复。
    """

    def __init__(self, config: Optional[ConstraintConfig] = None):
        super().__init__()
        self.config = config or ConstraintConfig()

        # 可学习的能量阈值（用于自适应约束）
        self.energy_threshold = nn.Parameter(
            torch.tensor(self.config.max_conformational_energy)
        )
        self.strain_threshold = nn.Parameter(
            torch.tensor(self.config.max_strain_energy)
        )

    def validate(
        self,
        atom_types: list[int],
        coords: torch.Tensor,
        bonds: list[tuple[int, int, int]],
        angles: Optional[list[tuple[int, int, int]]] = None,
        h_bond_pairs: Optional[list[tuple[int, int]]] = None,
        donor_H_positions: Optional[torch.Tensor] = None,
        ring_info: Optional[list[dict]] = None,
        ring_sizes: Optional[list[int]] = None,
    ) -> ConstraintResult:
        """
        全面约束校验。

        Args:
            atom_types: 原子类型列表
            coords: (N, 3) 原子坐标
            bonds: [(a1, a2, order), ...] 键列表
            angles: [(a, center, b), ...] 键角列表
            h_bond_pairs: [(donor, acceptor), ...] 氢键对
            donor_H_positions: (K, 3) 供体H原子坐标（用于氢键角度校验）
            ring_info: 芳香环信息列表（用于芳香性校验）
            ring_sizes: 环大小列表（用于环有效性校验）

        Returns:
            ConstraintResult 包含所有校验结果。
        """
        result = ConstraintResult()
        all_violations = []

        # 1. 价态
        if self.config.enforce_valence:
            v = ValenceChecker.check(atom_types, bonds)
            all_violations.extend(v)
            result.total_checks += 1
            if not v:
                result.passed_checks += 1

        # 2. 键长
        v = BondLengthChecker.check(
            coords, bonds, self.config.min_bond_length, self.config.max_bond_length
        )
        all_violations.extend(v)
        result.total_checks += 1
        if not v:
            result.passed_checks += 1

        # 3. 键角
        if angles:
            v = BondAngleChecker.check(
                coords, angles, self.config.min_bond_angle, self.config.max_bond_angle
            )
            all_violations.extend(v)
            result.total_checks += 1
            if not v:
                result.passed_checks += 1

        # 4. 空间碰撞
        v = StericClashDetector.check(coords, self.config.steric_clash_threshold, bonds=bonds)
        all_violations.extend(v)
        result.total_checks += 1
        if not v:
            result.passed_checks += 1

        # 5. 构象/应变能
        conf_energy, strain_energy = ConformationalEnergyEstimator.estimate(
            coords, bonds, atom_types=atom_types
        )
        result.conformational_energy = conf_energy
        result.strain_energy = strain_energy

        if conf_energy > self.energy_threshold.item():
            all_violations.append(
                f"Conf energy {conf_energy:.1f} > threshold {self.energy_threshold.item():.1f}"
            )
        result.total_checks += 1
        if conf_energy <= self.energy_threshold.item():
            result.passed_checks += 1

        if strain_energy > self.strain_threshold.item():
            all_violations.append(
                f"Strain energy {strain_energy:.1f} > threshold {self.strain_threshold.item():.1f}"
            )
        result.total_checks += 1
        if strain_energy <= self.strain_threshold.item():
            result.passed_checks += 1

        # 6. 氢键约束（距离 + 角度）
        if h_bond_pairs:
            # Distance check
            for donor, acceptor in h_bond_pairs:
                if max(donor, acceptor) >= coords.shape[0]:
                    continue
                dist = (coords[donor] - coords[acceptor]).norm().item()
                if not (self.config.h_bond_min_length <= dist <= self.config.h_bond_max_length):
                    all_violations.append(
                        f"H-bond {donor}-{acceptor}: dist {dist:.2f} not in "
                        f"[{self.config.h_bond_min_length}, {self.config.h_bond_max_length}]"
                    )
            result.total_checks += 1
            if not any("H-bond" in v for v in all_violations):
                result.passed_checks += 1

            # Angle check
            angle_violations = HBondAngleValidator.check(
                coords, h_bond_pairs, donor_H_positions,
                min_angle=self.config.h_bond_min_angle,
                max_angle=self.config.h_bond_max_angle,
            )
            all_violations.extend(angle_violations)
            result.h_bond_angle_violations = len(angle_violations)
            result.total_checks += 1
            if not angle_violations:
                result.passed_checks += 1

        # 7. 芳香性校验
        if self.config.enforce_aromaticity and ring_info is not None:
            aro_violations = AromaticityValidator.check(ring_info)
            all_violations.extend(aro_violations)
            result.aromaticity_violations = len(aro_violations)
            result.total_checks += 1
            if not aro_violations:
                result.passed_checks += 1

        # 8. 环有效性校验
        if self.config.enforce_ring_validity and ring_sizes is not None:
            ring_violations = RingValidityChecker.check(ring_sizes)
            all_violations.extend(ring_violations)
            result.ring_validity_violations = len(ring_violations)
            result.total_checks += 1
            if not ring_violations:
                result.passed_checks += 1

        result.violations = all_violations
        result.is_valid = len(all_violations) == 0
        return result

    def mask_invalid_actions(
        self,
        action_logits: torch.Tensor,
        current_state_valid: bool,
        energy_ok: bool,
    ) -> torch.Tensor:
        """对无效操作进行 mask，从源头拒绝非法生成。"""
        masked = action_logits.clone()
        if not current_state_valid or not energy_ok:
            # 当前状态或能量不允许继续扩展时，只允许最后一类 TERMINATE。
            # 使用 -inf 保证 softmax 后非法动作概率严格为零。
            masked[..., :-1] = float("-inf")
        return masked
