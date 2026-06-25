"""
FragmentToken: 分子语言词汇系统的 token 定义。
ChemicalAction: 化学操作类型定义。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ChemicalAction(str, Enum):
    """化学操作类型 — AR 模块预测的 'chemical action'。"""
    ADD_DONOR = "add_donor"
    ADD_ACCEPTOR = "add_acceptor"
    EXTEND_LINKER = "extend_linker"
    CLOSE_RING = "close_ring"
    ADD_AROMATIC = "add_aromatic"
    FORM_AMIDE = "form_amide"
    ADD_HYDROPHOBIC = "add_hydrophobic"
    BRANCH = "branch"
    REPLACE_ATOM = "replace_atom"
    ADD_PI_STACKING = "add_pi_stacking"
    ADD_IONIC = "add_ionic"
    FUSE_RING = "fuse_ring"       # 稠环：共享一条边
    SPIRO_CONNECT = "spiro_connect"  # 螺环：共享一个原子
    TERMINATE = "terminate"


@dataclass
class FragmentToken:
    """分子语言词汇系统中的一个 token。"""

    # === 基本标识 ===
    token_id: int = 0
    name: str = ""                           # e.g. "benzene", "amide", "-OH"
    smiles: str = ""

    # === 拓扑 ===
    atom_topology: list[int] = field(default_factory=list)     # 原子类型列表
    bond_topology: list[list[int]] = field(default_factory=list)  # 邻接矩阵

    # === 3D 构象模板 ===
    # 使用 Any 避免模块导入时依赖 torch（Web 碎片库 / 仅数据结构场景）
    conformer_coords: Optional[Any] = None   # (K, 3) SE(3) 对齐坐标，运行时可为 torch.Tensor

    # === 连接点 ===
    attachment_points: list[int] = field(default_factory=list)
    attachment_bond_types: list[int] = field(default_factory=list)

    # === 药效团属性 ===
    pharmacophore: dict = field(default_factory=dict)
    # keys: "donor", "acceptor", "hydrophobic", "aromatic", "ionic"

    # === 杂化与价态 ===
    hybridization: list[int] = field(default_factory=list)
    valence_constraints: list[int] = field(default_factory=list)

    # === 能量 ===
    intrinsic_conformational_energy: float = 0.0
    strain_energy_threshold: float = 50.0   # kcal/mol

    # === 氢键 ===
    h_bond_type: str = "none"   # "donor", "acceptor", "both", "none"

    # === 随机采样 ===
    random_sampling_weight: float = 1.0

    # === 交互匹配 ===
    interaction_matching_types: list[str] = field(default_factory=list)
    # e.g. ["hydrogen_bond", "hydrophobic"]

    # === 化学操作关联 ===
    chemical_action_type: Optional[ChemicalAction] = None

    @property
    def num_atoms(self) -> int:
        return len(self.atom_topology)

    @property
    def is_h_bond_fragment(self) -> bool:
        return self.h_bond_type != "none"

    def generate_3d_conformer(self) -> bool:
        """
        使用 RDKit 从 SMILES 生成 3D 构象、原子类型、键信息和连接点。
        Returns True if successful, False otherwise.
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem, Descriptors
        except ImportError:
            return False

        mol = Chem.MolFromSmiles(self.smiles)
        if mol is None:
            return False

        mol = Chem.AddHs(mol)

        # Generate 3D conformer
        embed_result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        if embed_result == -1:
            # Try random coordinates as fallback
            AllChem.EmbedMolecule(mol, useRandomCoords=True)

        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass  # Use unoptimized coordinates

        # Extract atom topology (atomic numbers, excluding H for consistency)
        heavy_atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
        self.atom_topology = [a.GetAtomicNum() for a in heavy_atoms]

        # Extract hybridization
        self.hybridization = [
            int(a.GetHybridization()) for a in heavy_atoms
        ]

        # Extract valence constraints
        self.valence_constraints = [a.GetExplicitValence() for a in heavy_atoms]

        # Extract 3D coordinates (heavy atoms only)
        conf = mol.GetConformer()
        heavy_indices = [a.GetIdx() for a in heavy_atoms]
        coords = []
        for idx in heavy_indices:
            pos = conf.GetAtomPosition(idx)
            coords.append([pos.x, pos.y, pos.z])
        import torch

        self.conformer_coords = torch.tensor(coords, dtype=torch.float32)

        # Extract bond topology (adjacency matrix for heavy atoms)
        n = len(heavy_atoms)
        self.bond_topology = [[0] * n for _ in range(n)]
        heavy_idx_map = {a.GetIdx(): i for i, a in enumerate(heavy_atoms)}
        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if a1 in heavy_idx_map and a2 in heavy_idx_map:
                i, j = heavy_idx_map[a1], heavy_idx_map[a2]
                bond_order = int(bond.GetBondTypeAsDouble())
                self.bond_topology[i][j] = bond_order
                self.bond_topology[j][i] = bond_order

        # Identify attachment points (atoms with open valence or explicit dummy atoms)
        self.attachment_points = []
        self.attachment_bond_types = []
        for i, atom in enumerate(heavy_atoms):
            # Check for dummy atoms (R groups) or atoms with open valence
            if atom.GetAtomicNum() == 0:  # Dummy atom
                # Find the neighbor
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetAtomicNum() != 1:
                        neighbor_idx = heavy_idx_map.get(neighbor.GetIdx())
                        if neighbor_idx is not None:
                            self.attachment_points.append(neighbor_idx)
                            bond = mol.GetBondBetweenAtoms(
                                atom.GetIdx(), neighbor.GetIdx()
                            )
                            self.attachment_bond_types.append(
                                int(bond.GetBondTypeAsDouble()) if bond else 1
                            )
            else:
                # Check for atoms with open valence (e.g., -OH, -NH2 terminal)
                max_valence = {6: 4, 7: 3, 8: 2, 16: 6}.get(atom.GetAtomicNum(), 4)
                current_valence = atom.GetExplicitValence()
                if current_valence < max_valence:
                    # This atom could be an attachment point
                    # Only add if it's a terminal atom or has a good leaving group
                    if atom.GetDegree() <= 2:
                        self.attachment_points.append(i)
                        self.attachment_bond_types.append(1)  # default single bond

        # If no attachment points found, use the first heavy atom
        if not self.attachment_points and n > 0:
            self.attachment_points = [0]
            self.attachment_bond_types = [1]

        return True

    def get_bond_length_for_attachment(
        self,
        attachment_idx: int,
        target_atom_type: int,
        bond_order: int = 1,
    ) -> float:
        """
        获取连接点与目标原子之间的预期键长。

        Args:
            attachment_idx: 碎片内连接点索引
            target_atom_type: 目标原子的原子序数
            bond_order: 键级

        Returns:
            理想键长 (Å)
        """
        if attachment_idx >= len(self.atom_topology):
            return 1.5  # default

        source_type = self.atom_topology[attachment_idx]

        # Common bond lengths lookup
        BOND_LENGTHS = {
            (6, 6, 1): 1.54, (6, 6, 2): 1.34, (6, 6, 3): 1.20, (6, 6, 4): 1.40,
            (6, 7, 1): 1.47, (6, 7, 2): 1.27, (6, 7, 3): 1.16,
            (6, 8, 1): 1.43, (6, 8, 2): 1.23,
            (6, 16, 1): 1.82,
            (6, 9, 1): 1.36, (6, 17, 1): 1.78, (6, 35, 1): 1.93, (6, 53, 1): 2.13,
            (7, 7, 1): 1.45, (7, 7, 2): 1.25,
            (7, 8, 1): 1.43,
            (6, 1, 1): 1.09, (7, 1, 1): 1.01, (8, 1, 1): 0.96, (16, 1, 1): 1.35,
        }

        key = (source_type, target_atom_type, bond_order)
        if key in BOND_LENGTHS:
            return BOND_LENGTHS[key]
        key_rev = (target_atom_type, source_type, bond_order)
        if key_rev in BOND_LENGTHS:
            return BOND_LENGTHS[key_rev]
        return 1.5  # default

    def to_dict(self) -> dict:
        return {
            "token_id": self.token_id,
            "name": self.name,
            "smiles": self.smiles,
            "h_bond_type": self.h_bond_type,
            "chemical_action_type": (
                self.chemical_action_type.value
                if self.chemical_action_type else None
            ),
        }
