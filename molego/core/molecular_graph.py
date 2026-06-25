"""
MolecularGraph: 原子级分子图表示。
支持环系统追踪、环融合、螺环连接等复杂分子操作。

替代碎片 SMILES 字符串列表，提供真正的图结构编码。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any
from copy import deepcopy


@dataclass
class Atom:
    """原子节点。"""
    idx: int = 0
    atomic_num: int = 6          # 原子序数 (C=6, N=7, O=8, ...)
    formal_charge: int = 0
    hybridization: int = 3       # RDKit hybridization: SP=1, SP2=2, SP3=3
    is_aromatic: bool = False
    num_explicit_hs: int = 0
    degree: int = 0              # 连接度（动态更新）
    ring_membership: list[int] = field(default_factory=list)  # 所属环系统的索引
    position: Optional[Any] = None  # (3,) 坐标，运行时为 torch.Tensor


@dataclass
class Bond:
    """键边。"""
    begin: int = 0
    end: int = 0
    bond_order: int = 1          # 1=single, 2=double, 3=triple, 4=aromatic
    is_aromatic: bool = False
    in_ring: bool = False
    ring_indices: list[int] = field(default_factory=list)  # 所属环系统


@dataclass
class RingSystem:
    """环系统（支持稠环、螺环、桥环）。"""
    ring_idx: int = 0
    atom_indices: list[int] = field(default_factory=list)  # 构成环的原子索引
    is_aromatic: bool = False
    ring_size: int = 0
    # 稠环信息
    fused_neighbors: list[int] = field(default_factory=list)  # 与之稠合的其他环索引
    shared_atoms: dict[int, list[int]] = field(default_factory=dict)  # {neighbor_idx: [shared_atom_indices]}
    # 螺环信息
    spiro_atom: Optional[int] = None  # 螺环共享原子（只有一个原子共享）


class MolecularGraph:
    """
    原子级分子图。

    维护完整的原子-键图结构，追踪环系统及其融合关系。
    支持增量构建（逐步添加碎片、融合环）。
    """

    def __init__(self):
        self.atoms: list[Atom] = []
        self.bonds: list[Bond] = []
        self.ring_systems: list[RingSystem] = []

        # 邻接表：atom_idx -> [(neighbor_idx, bond_idx)]
        self._adj: dict[int, list[tuple[int, int]]] = {}

        # 原子索引 -> bonds 列表的快速查找
        self._atom_bonds: dict[int, list[int]] = {}

    @property
    def num_atoms(self) -> int:
        return len(self.atoms)

    @property
    def num_bonds(self) -> int:
        return len(self.bonds)

    @property
    def num_rings(self) -> int:
        return len(self.ring_systems)

    # ─── 原子操作 ───

    def add_atom(
        self,
        atomic_num: int,
        position: Optional[Any] = None,
        formal_charge: int = 0,
        hybridization: int = 3,
        is_aromatic: bool = False,
    ) -> int:
        """添加原子，返回原子索引。"""
        idx = len(self.atoms)
        atom = Atom(
            idx=idx,
            atomic_num=atomic_num,
            formal_charge=formal_charge,
            hybridization=hybridization,
            is_aromatic=is_aromatic,
            position=position,
        )
        self.atoms.append(atom)
        self._adj[idx] = []
        self._atom_bonds[idx] = []
        return idx

    # ─── 键操作 ───

    def add_bond(
        self,
        begin: int,
        end: int,
        bond_order: int = 1,
        is_aromatic: bool = False,
    ) -> int:
        """添加键，返回键索引。"""
        # 检查是否已存在键
        for existing_idx in self._atom_bonds.get(begin, []):
            b = self.bonds[existing_idx]
            if b.begin == end or b.end == end:
                # 更新键级
                b.bond_order = bond_order
                b.is_aromatic = is_aromatic
                return existing_idx

        bond_idx = len(self.bonds)
        bond = Bond(
            begin=begin,
            end=end,
            bond_order=bond_order,
            is_aromatic=is_aromatic,
        )
        self.bonds.append(bond)
        self._adj[begin].append((end, bond_idx))
        self._adj[end].append((begin, bond_idx))
        self._atom_bonds[begin].append(bond_idx)
        self._atom_bonds[end].append(bond_idx)

        # 更新原子度
        self.atoms[begin].degree += 1
        self.atoms[end].degree += 1

        return bond_idx

    def get_bond_between(self, atom_i: int, atom_j: int) -> Optional[Bond]:
        """获取两个原子之间的键。"""
        for bond_idx in self._atom_bonds.get(atom_i, []):
            b = self.bonds[bond_idx]
            if b.begin == atom_j or b.end == atom_j:
                return b
        return None

    def get_neighbors(self, atom_idx: int) -> list[int]:
        """获取原子的所有邻居。"""
        return [n for n, _ in self._adj.get(atom_idx, [])]

    # ─── 碎片添加 ───

    def add_fragment(
        self,
        atom_nums: list[int],
        positions: Optional[Any] = None,
        internal_bonds: Optional[list[tuple[int, int, int]]] = None,
        aromatic_atoms: Optional[list[bool]] = None,
        attachment_points: Optional[list[int]] = None,
    ) -> dict[int, int]:
        """
        添加一个碎片到图中。

        Args:
            atom_nums: 碎片内原子类型列表
            positions: (K, 3) 坐标
            internal_bonds: 碎片内键 [(local_i, local_j, order)]
            aromatic_atoms: 每个原子是否芳香
            attachment_points: 碎片内可连接的原子局部索引

        Returns:
            mapping: {local_idx: global_idx} 碎片局部索引到全局索引的映射
        """
        offset = len(self.atoms)
        mapping = {}

        for i, atomic_num in enumerate(atom_nums):
            pos = None
            if positions is not None:
                pos = positions[i]
            is_ar = False
            if aromatic_atoms is not None:
                is_ar = aromatic_atoms[i]

            global_idx = self.add_atom(
                atomic_num=atomic_num,
                position=pos,
                is_aromatic=is_ar,
            )
            mapping[i] = global_idx

        if internal_bonds:
            for local_i, local_j, order in internal_bonds:
                gi, gj = mapping[local_i], mapping[local_j]
                self.add_bond(gi, gj, order)

        return mapping

    # ─── 环系统操作 ───

    def detect_rings(self) -> list[RingSystem]:
        """
        使用 RDKit 检测环系统。

        Returns:
            检测到的环系统列表
        """
        rdkit_mol = self.to_rdkit_mol()
        if rdkit_mol is None:
            return self.ring_systems

        from rdkit import Chem

        ring_info = rdkit_mol.GetRingInfo()
        atom_rings = ring_info.AtomRings()

        # 清除旧环信息
        for atom in self.atoms:
            atom.ring_membership = []
        for bond in self.bonds:
            bond.in_ring = False
            bond.ring_indices = []

        self.ring_systems = []

        for ring_idx, ring_atoms in enumerate(atom_rings):
            rs = RingSystem(
                ring_idx=ring_idx,
                atom_indices=list(ring_atoms),
                ring_size=len(ring_atoms),
            )

            # 判断芳香性
            is_aromatic_ring = True
            for atom_idx in ring_atoms:
                atom = rdkit_mol.GetAtomWithIdx(atom_idx)
                if not atom.GetIsAromatic():
                    is_aromatic_ring = False
                # 映射到我们的原子索引（假设一致）
                if atom_idx < len(self.atoms):
                    self.atoms[atom_idx].ring_membership.append(ring_idx)

            rs.is_aromatic = is_aromatic_ring
            self.ring_systems.append(rs)

            # 标记环内键
            ring_atom_set = set(ring_atoms)
            for bond_idx, bond in enumerate(self.bonds):
                if bond.begin in ring_atom_set and bond.end in ring_atom_set:
                    bond.in_ring = True
                    if ring_idx not in bond.ring_indices:
                        bond.ring_indices.append(ring_idx)

        # 检测稠环关系
        self._detect_fusion()

        return self.ring_systems

    def _detect_fusion(self) -> None:
        """检测环系统之间的稠合关系。"""
        for i, rs_i in enumerate(self.ring_systems):
            for j, rs_j in enumerate(self.ring_systems):
                if j <= i:
                    continue
                set_i = set(rs_i.atom_indices)
                set_j = set(rs_j.atom_indices)
                shared = list(set_i & set_j)

                if len(shared) >= 2:
                    # 稠环：共享 >= 2 个原子
                    rs_i.fused_neighbors.append(j)
                    rs_j.fused_neighbors.append(i)
                    rs_i.shared_atoms[j] = shared
                    rs_j.shared_atoms[i] = shared
                elif len(shared) == 1:
                    # 螺环：共享 1 个原子
                    rs_i.spiro_atom = shared[0]

    # ─── 环融合操作 ───

    def fuse_ring(
        self,
        existing_ring_idx: int,
        new_ring_atoms: list[int],
        new_ring_positions: Optional[Any] = None,
        shared_edge: tuple[int, int] = None,
        aromatic: bool = True,
    ) -> Optional[int]:
        """
        将新环稠合到已有环上（共享一条边）。

        Args:
            existing_ring_idx: 已有环系统的索引
            new_ring_atoms: 新环的原子类型列表（不含共享原子）
            new_ring_positions: 新环原子的坐标
            shared_edge: 共享边的两个原子 (local_idx_1, local_idx_2) 在已有环中的索引
            aromatic: 新环是否芳香

        Returns:
            新环系统的索引，失败返回 None
        """
        if existing_ring_idx >= len(self.ring_systems):
            return None

        existing_ring = self.ring_systems[existing_ring_idx]
        if shared_edge is None:
            # 默认选择已有环的第一条边
            atoms = existing_ring.atom_indices
            if len(atoms) < 2:
                return None
            shared_edge = (atoms[0], atoms[1])

        shared_1, shared_2 = shared_edge

        # 验证共享边是一条键
        if self.get_bond_between(shared_1, shared_2) is None:
            return None

        # 添加新环的非共享原子
        new_atom_indices = []
        for atomic_num in new_ring_atoms:
            idx = self.add_atom(
                atomic_num=atomic_num,
                is_aromatic=aromatic,
            )
            new_atom_indices.append(idx)

        # 构建新环：shared_1 + new_atoms + shared_2 + 返回 shared_1
        new_ring_atoms_ordered = [shared_1] + new_atom_indices + [shared_2]

        # 添加新环内的键
        for i in range(len(new_ring_atoms_ordered) - 1):
            a, b = new_ring_atoms_ordered[i], new_ring_atoms_ordered[i + 1]
            bond_order = 4 if aromatic else 1  # 4=aromatic
            self.add_bond(a, b, bond_order, is_aromatic=aromatic)

        # 注册新环系统
        new_ring_idx = len(self.ring_systems)
        rs = RingSystem(
            ring_idx=new_ring_idx,
            atom_indices=new_ring_atoms_ordered,
            is_aromatic=aromatic,
            ring_size=len(new_ring_atoms_ordered),
            fused_neighbors=[existing_ring_idx],
            shared_atoms={existing_ring_idx: [shared_1, shared_2]},
        )
        self.ring_systems.append(rs)

        # 更新已有环的稠合信息
        existing_ring.fused_neighbors.append(new_ring_idx)
        existing_ring.shared_atoms[new_ring_idx] = [shared_1, shared_2]

        # 更新原子的环归属
        for atom_idx in new_ring_atoms_ordered:
            if atom_idx < len(self.atoms):
                if new_ring_idx not in self.atoms[atom_idx].ring_membership:
                    self.atoms[atom_idx].ring_membership.append(new_ring_idx)

        # 更新键的环归属
        for i in range(len(new_ring_atoms_ordered) - 1):
            bond = self.get_bond_between(new_ring_atoms_ordered[i], new_ring_atoms_ordered[i + 1])
            if bond:
                bond.in_ring = True
                if new_ring_idx not in bond.ring_indices:
                    bond.ring_indices.append(new_ring_idx)

        return new_ring_idx

    def add_spiro_ring(
        self,
        existing_ring_idx: int,
        new_ring_atoms: list[int],
        aromatic: bool = False,
    ) -> Optional[int]:
        """
        在已有环上添加螺环（共享一个原子）。

        Args:
            existing_ring_idx: 已有环索引
            new_ring_atoms: 新环原子类型（不含共享原子）
            aromatic: 是否芳香

        Returns:
            新环系统索引
        """
        if existing_ring_idx >= len(self.ring_systems):
            return None

        existing_ring = self.ring_systems[existing_ring_idx]
        if not existing_ring.atom_indices:
            return None

        # 共享原子：已有环的第一个原子
        spiro_atom = existing_ring.atom_indices[0]

        # 添加新环原子
        new_atom_indices = []
        for atomic_num in new_ring_atoms:
            idx = self.add_atom(atomic_num=atomic_num, is_aromatic=aromatic)
            new_atom_indices.append(idx)

        # 新环：spiro_atom + new_atoms
        new_ring_ordered = [spiro_atom] + new_atom_indices

        # 添加环内键
        for i in range(len(new_ring_ordered) - 1):
            self.add_bond(new_ring_ordered[i], new_ring_ordered[i + 1],
                          4 if aromatic else 1, is_aromatic=aromatic)
        # 闭合
        self.add_bond(new_ring_ordered[-1], new_ring_ordered[0],
                      4 if aromatic else 1, is_aromatic=aromatic)

        # 注册环系统
        new_ring_idx = len(self.ring_systems)
        rs = RingSystem(
            ring_idx=new_ring_idx,
            atom_indices=new_ring_ordered,
            is_aromatic=aromatic,
            ring_size=len(new_ring_ordered),
            spiro_atom=spiro_atom,
        )
        self.ring_systems.append(rs)

        for atom_idx in new_ring_ordered:
            if atom_idx < len(self.atoms):
                if new_ring_idx not in self.atoms[atom_idx].ring_membership:
                    self.atoms[atom_idx].ring_membership.append(new_ring_idx)

        return new_ring_idx

    # ─── 转换 ───

    def to_rdkit_mol(self):
        """转换为 RDKit Mol 对象。"""
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError:
            return None

        if not self.atoms:
            return None

        rw_mol = Chem.RWMol()

        # 添加原子
        for atom in self.atoms:
            rd_atom = Chem.Atom(atom.atomic_num)
            rd_atom.SetFormalCharge(atom.formal_charge)
            if atom.is_aromatic:
                rd_atom.SetIsAromatic(True)
            rw_mol.AddAtom(rd_atom)

        # 添加键
        for bond in self.bonds:
            bt = {
                1: Chem.BondType.SINGLE,
                2: Chem.BondType.DOUBLE,
                3: Chem.BondType.TRIPLE,
                4: Chem.BondType.AROMATIC,
            }.get(bond.bond_order, Chem.BondType.SINGLE)
            rw_mol.AddBond(bond.begin, bond.end, bt)

        try:
            mol = rw_mol.GetMol()
            Chem.SanitizeMol(mol)
            return mol
        except Exception:
            return None

    def to_smiles(self) -> Optional[str]:
        """转换为 SMILES 字符串。"""
        mol = self.to_rdkit_mol()
        if mol is None:
            return None
        from rdkit import Chem
        return Chem.MolToSmiles(mol)

    def to_edge_index(self):
        """
        转换为 PyG edge_index 格式。

        Returns:
            edge_index: (2, num_edges) list of [src, dst] pairs
            edge_attr: list of (bond_order, is_aromatic, in_ring) per edge
        """
        src, dst = [], []
        edge_attr = []
        for bond in self.bonds:
            src.extend([bond.begin, bond.end])
            dst.extend([bond.end, bond.begin])
            attr = (bond.bond_order, int(bond.is_aromatic), int(bond.in_ring))
            edge_attr.extend([attr, attr])
        return [src, dst], edge_attr

    def get_node_features(self) -> list[dict]:
        """
        获取节点特征（供 GNN encoder 使用）。

        Returns:
            每个原子的特征字典列表
        """
        features = []
        for atom in self.atoms:
            features.append({
                "atomic_num": atom.atomic_num,
                "degree": atom.degree,
                "formal_charge": atom.formal_charge,
                "hybridization": atom.hybridization,
                "is_aromatic": int(atom.is_aromatic),
                "num_rings": len(atom.ring_membership),
                "is_in_ring": int(len(atom.ring_membership) > 0),
            })
        return features

    def clone(self) -> MolecularGraph:
        """深拷贝。"""
        return deepcopy(self)

    # ─── RDKit 辅助 ───

    @classmethod
    def from_rdkit_mol(cls, mol) -> MolecularGraph:
        """从 RDKit Mol 对象构建。"""
        from rdkit import Chem

        graph = cls()
        atom_map = {}

        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 1:  # 跳过 H
                continue
            idx = graph.add_atom(
                atomic_num=atom.GetAtomicNum(),
                formal_charge=atom.GetFormalCharge(),
                hybridization=int(atom.GetHybridization()),
                is_aromatic=atom.GetIsAromatic(),
            )
            atom_map[atom.GetIdx()] = idx

        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if a1 in atom_map and a2 in atom_map:
                order = int(bond.GetBondTypeAsDouble())
                graph.add_bond(
                    atom_map[a1], atom_map[a2],
                    order,
                    is_aromatic=bond.GetIsAromatic(),
                )

        return graph

    @classmethod
    def from_smiles(cls, smiles: str) -> Optional[MolecularGraph]:
        """从 SMILES 构建。"""
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return cls.from_rdkit_mol(mol)
        except ImportError:
            return None
