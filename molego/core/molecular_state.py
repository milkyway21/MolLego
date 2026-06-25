"""
MolecularState: 统一状态对象，贯穿整个系统。
所有模块（planner, diffusion, search, scoring, affinity, docking）共享同一状态。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any
import torch


@dataclass
class MolecularState:
    """MoLego 系统的统一状态对象。"""

    # === 分子语言序列 ===
    fragment_sequence: list[str] = field(default_factory=list)
    fragment_smiles: list[str] = field(default_factory=list)  # 每个碎片的 SMILES
    chemical_action_sequence: list[str] = field(default_factory=list)
    fragment_tokens: list[Any] = field(default_factory=list)  # FragmentToken 对象列表

    # === 原子级分子图（替代碎片 SMILES 列表）===
    molecular_graph: Optional[Any] = None  # MolecularGraph（延迟导入避免循环依赖）

    # === SE(3) 几何 ===
    atom_positions: Optional[torch.Tensor] = None      # (N, 3) 原子坐标
    atom_types: Optional[torch.Tensor] = None           # (N,) 原子类型
    bond_matrix: Optional[torch.Tensor] = None          # (N, N) 键矩阵

    # === 口袋信息 ===
    pocket_embedding: Optional[torch.Tensor] = None     # SE(3) 口袋嵌入
    pocket_atoms: Optional[torch.Tensor] = None         # (M, 3) 口袋原子坐标
    pocket_types: Optional[torch.Tensor] = None         # (M,) 口袋原子类型

    # === 热点信息 ===
    active_hotspot_idx: int = 0
    hotspot_assignments: list[int] = field(default_factory=list)

    # === 能量 ===
    conformational_energy: float = 0.0
    strain_energy: float = 0.0

    # === 交互评估 ===
    interaction_completion_score: float = 0.0
    interaction_coverage: float = 0.0
    hydrogen_bond_diversity: float = 0.0

    # === 亲和力 ===
    predicted_affinity: float = 0.0
    vinadock_score: Optional[float] = None

    # === 药物化学指标 ===
    qed: float = 0.0
    sa_score: float = 0.0

    # === 约束状态 ===
    is_valid: bool = True
    constraint_violations: list[str] = field(default_factory=list)

    # === 多样性 ===
    diversity_score: float = 0.0

    # === 生成历史 ===
    step_count: int = 0
    generation_history: list[dict] = field(default_factory=list)

    # === AR 序列状态（beam search 各分支独立）===
    seq_tokens: list[int] = field(default_factory=lambda: [0])  # BOS token
    prev_action_id: int = 0  # 上一步操作 ID

    def add_bond(
        self,
        atom_idx_1: int,
        atom_idx_2: int,
        bond_order: int = 1,
    ) -> bool:
        """
        添加一条键到 bond_matrix。

        Args:
            atom_idx_1: 原子1索引
            atom_idx_2: 原子2索引
            bond_order: 键级

        Returns:
            是否成功添加
        """
        if self.bond_matrix is None:
            return False
        n = self.bond_matrix.shape[0]
        if max(atom_idx_1, atom_idx_2) >= n:
            return False
        self.bond_matrix[atom_idx_1, atom_idx_2] = bond_order
        self.bond_matrix[atom_idx_2, atom_idx_1] = bond_order
        return True

    def get_bonds(self) -> list[tuple[int, int, int]]:
        """
        从 bond_matrix 提取所有键。

        Returns:
            [(atom_idx_1, atom_idx_2, bond_order), ...]
        """
        bonds = []
        if self.bond_matrix is None:
            return bonds
        n = self.bond_matrix.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                order = int(self.bond_matrix[i, j].item())
                if order > 0:
                    bonds.append((i, j, order))
        return bonds

    def append_fragment(
        self,
        fragment_positions: torch.Tensor,   # (K, 3) 碎片坐标
        fragment_atom_types: torch.Tensor,   # (K,) 碎片原子类型
        fragment_bonds: list[tuple[int, int, int]],  # 碎片内键 [(i, j, order)]
        attachment_bond: tuple[int, int, int],  # 连接键 (existing_idx, fragment_idx, order)
    ) -> None:
        """
        将新碎片追加到当前分子状态。

        Args:
            fragment_positions: 碎片原子坐标
            fragment_atom_types: 碎片原子类型
            fragment_bonds: 碎片内键列表
            attachment_bond: 与已有分子的连接键 (existing_atom_idx, fragment_atom_idx, bond_order)
        """
        existing_n = 0
        if self.atom_positions is not None:
            existing_n = self.atom_positions.shape[0]

        # Append positions
        if self.atom_positions is None:
            self.atom_positions = fragment_positions
        else:
            self.atom_positions = torch.cat(
                [self.atom_positions, fragment_positions], dim=0
            )

        # Append atom types
        if self.atom_types is None:
            self.atom_types = fragment_atom_types
        else:
            self.atom_types = torch.cat(
                [self.atom_types, fragment_atom_types], dim=0
            )

        # Expand bond matrix
        new_n = existing_n + fragment_positions.shape[0]
        new_bond_matrix = torch.zeros(new_n, new_n, dtype=torch.long)
        if self.bond_matrix is not None:
            new_bond_matrix[:existing_n, :existing_n] = self.bond_matrix
        self.bond_matrix = new_bond_matrix

        # Add fragment internal bonds (offset by existing_n)
        for i, j, order in fragment_bonds:
            self.add_bond(existing_n + i, existing_n + j, order)

        # Add attachment bond
        att_existing, att_fragment, att_order = attachment_bond
        self.add_bond(att_existing, existing_n + att_fragment, att_order)

    def clone(self) -> MolecularState:
        """深拷贝当前状态。"""
        import copy
        return copy.deepcopy(self)

    def to_dict(self) -> dict:
        """序列化为字典。"""
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, torch.Tensor):
                d[k] = v.detach().cpu().tolist()
            else:
                d[k] = v
        return d

    def to_smiles(self) -> Optional[str]:
        """组装完整 SMILES 字符串。

        优先使用 molecular_graph（图级表示，正确处理环融合），
        回退到碎片 SMILES 合并（CombineMols 拼接）。
        """
        # 优先：分子图表示
        if self.molecular_graph is not None:
            smiles = self.molecular_graph.to_smiles()
            if smiles is not None:
                return smiles

        # 回退：碎片 SMILES 拼接
        if not self.fragment_smiles:
            return None

        if len(self.fragment_smiles) == 1:
            return self.fragment_smiles[0]

        try:
            from rdkit import Chem

            combined = self.fragment_smiles[0]
            for frag_smiles in self.fragment_smiles[1:]:
                mol1 = Chem.MolFromSmiles(combined)
                mol2 = Chem.MolFromSmiles(frag_smiles)
                if mol1 is None or mol2 is None:
                    continue
                combined = Chem.MolToSmiles(Chem.CombineMols(mol1, mol2))

            final_mol = Chem.MolFromSmiles(combined)
            if final_mol is not None:
                return Chem.MolToSmiles(final_mol)
            return combined
        except ImportError:
            return ".".join(self.fragment_smiles)

    def to_rdkit_mol(self, embed_conformer: bool = True):
        """将当前状态转换为 RDKit Mol 对象。

        优先使用 molecular_graph 的 to_rdkit_mol()，保留正确的环信息。
        回退到 SMILES 重建。

        Args:
            embed_conformer: 是否生成 3D 构象

        Returns:
            RDKit Mol 对象，失败返回 None
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError:
            return None

        # 优先：从分子图转换
        if self.molecular_graph is not None:
            mol = self.molecular_graph.to_rdkit_mol()
            if mol is not None:
                mol = Chem.AddHs(mol)
                if embed_conformer and mol.GetNumConformers() == 0:
                    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
                    try:
                        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
                    except Exception:
                        pass
                return mol

        # 回退：从 SMILES
        smiles = self.to_smiles()
        if smiles is None:
            return None

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        mol = Chem.AddHs(mol)
        if embed_conformer:
            AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            try:
                AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
            except Exception:
                pass

        # 如果有 atom_positions，替换构象
        if self.atom_positions is not None and mol.GetNumConformers() > 0:
            conf = mol.GetConformer()
            n_atoms = min(self.atom_positions.shape[0], mol.GetNumAtoms())
            for i in range(n_atoms):
                pos = self.atom_positions[i]
                conf.SetAtomPosition(i, (pos[0].item(), pos[1].item(), pos[2].item()))

        return mol

    def add_fragment(
        self,
        fragment_smiles: str,
        action: str,
        fragment_positions: Optional[torch.Tensor] = None,
        fragment_atom_types: Optional[torch.Tensor] = None,
        fragment_bonds: Optional[list[tuple[int, int, int]]] = None,
        attachment_bond: Optional[tuple[int, int, int]] = None,
    ) -> None:
        """添加碎片到当前状态（统一入口）。

        如果提供 fragment_bonds 和 attachment_bond，则同时更新键矩阵（委托 append_fragment）。
        否则仅追加坐标和类型。

        Args:
            fragment_smiles: 碎片 SMILES
            action: 对应的化学操作名称
            fragment_positions: 碎片 3D 坐标 (K, 3)
            fragment_atom_types: 碎片原子类型 (K,)
            fragment_bonds: 碎片内键列表 [(i, j, order)]
            attachment_bond: 连接键 (existing_idx, fragment_idx, order)
        """
        self.fragment_smiles.append(fragment_smiles)
        self.chemical_action_sequence.append(action)
        self.step_count += 1

        # 完整模式：更新坐标、类型、键矩阵
        if (fragment_positions is not None and fragment_atom_types is not None
                and fragment_bonds is not None and attachment_bond is not None):
            self.append_fragment(
                fragment_positions, fragment_atom_types,
                fragment_bonds, attachment_bond,
            )
        else:
            # 简化模式：仅追加坐标和类型
            if fragment_positions is not None:
                if self.atom_positions is None:
                    self.atom_positions = fragment_positions
                else:
                    self.atom_positions = torch.cat(
                        [self.atom_positions, fragment_positions], dim=0
                    )

            if fragment_atom_types is not None:
                if self.atom_types is None:
                    self.atom_types = fragment_atom_types
                else:
                    self.atom_types = torch.cat(
                        [self.atom_types, fragment_atom_types], dim=0
                    )

        self.generation_history.append({
            "step": self.step_count,
            "action": action,
            "fragment_smiles": fragment_smiles,
        })

    def get_num_atoms(self) -> int:
        """获取当前分子的原子数。"""
        if self.atom_positions is not None:
            return self.atom_positions.shape[0]
        return 0

    def init_molecular_graph(self) -> None:
        """从当前 atom_positions / atom_types 初始化 MolecularGraph。"""
        if self.molecular_graph is not None:
            return
        try:
            from .molecular_graph import MolecularGraph
        except ImportError:
            return

        graph = MolecularGraph()
        if self.atom_types is not None:
            for i in range(self.atom_types.shape[0]):
                pos = None
                if self.atom_positions is not None:
                    pos = self.atom_positions[i]
                graph.add_atom(
                    atomic_num=int(self.atom_types[i].item()),
                    position=pos,
                )
            # 从 bond_matrix 恢复键
            if self.bond_matrix is not None:
                for i, j, order in self.get_bonds():
                    graph.add_bond(i, j, order)
        self.molecular_graph = graph

    def fuse_ring(
        self,
        target_ring_idx: int,
        new_ring_name: str,
        shared_edge: Optional[tuple[int, int]] = None,
        fusion_type: str = "ortho",
    ) -> bool:
        """
        环融合操作（稠环/螺环）。

        Args:
            target_ring_idx: 目标环系统索引
            new_ring_name: 新环模板名称（如 "benzene", "pyridine"）
            shared_edge: 共享边 (atom_i, atom_j) 的索引
            fusion_type: "ortho"（稠环）或 "spiro"（螺环）

        Returns:
            是否成功
        """
        # 确保 molecular_graph 存在
        if self.molecular_graph is None:
            self.init_molecular_graph()

        if self.molecular_graph is None:
            return False

        try:
            from .ring_fusion import RingFusionEngine, FusionType
        except ImportError:
            return False

        engine = RingFusionEngine()
        ft = FusionType.ORTHO if fusion_type == "ortho" else FusionType.SPIRO

        plan = engine.plan_fusion(
            self.molecular_graph,
            target_ring_idx,
            new_ring_name,
            fusion_type=ft,
            shared_edge_idx=shared_edge,
        )
        if plan is None:
            return False

        new_idx = engine.execute_fusion(self.molecular_graph, plan)
        if new_idx is None:
            return False

        is_valid, violations = engine.validate_fusion(self.molecular_graph, new_idx)
        if not is_valid:
            self.constraint_violations.extend(violations)

        # 同步更新 atom_positions 和 atom_types
        self._sync_from_graph()

        # 记录操作
        self.chemical_action_sequence.append(fusion_type)
        self.fragment_smiles.append(new_ring_name)
        self.step_count += 1
        self.generation_history.append({
            "step": self.step_count,
            "action": fusion_type,
            "ring_name": new_ring_name,
            "ring_idx": new_idx,
        })

        return True

    def _sync_from_graph(self) -> None:
        """从 molecular_graph 同步更新 atom_positions 和 atom_types。"""
        if self.molecular_graph is None:
            return

        graph = self.molecular_graph
        n = graph.num_atoms
        if n == 0:
            return

        # 原子类型
        types = [a.atomic_num for a in graph.atoms]
        self.atom_types = torch.tensor(types, dtype=torch.long)

        # 坐标
        positions = []
        for atom in graph.atoms:
            if atom.position is not None:
                positions.append(atom.position)
            else:
                positions.append(torch.zeros(3))
        self.atom_positions = torch.stack(positions)

        # 键矩阵
        n = len(graph.atoms)
        bm = torch.zeros(n, n, dtype=torch.long)
        for bond in graph.bonds:
            bm[bond.begin, bond.end] = bond.bond_order
            bm[bond.end, bond.begin] = bond.bond_order
        self.bond_matrix = bm

    def compute_composite_score(
        self,
        w_energy: float = 0.15,
        w_interaction: float = 0.35,
        w_coverage: float = 0.15,
        w_hbond: float = 0.10,
        w_qed: float = 0.10,
        w_sa: float = 0.05,
        w_diversity: float = 0.10,
    ) -> float:
        """加权综合评分。"""
        if not self.is_valid:
            return -1e9
        energy_penalty = max(0, self.conformational_energy - 50.0) * 0.1
        score = (
            w_interaction * self.interaction_completion_score
            + w_coverage * self.interaction_coverage
            + w_hbond * self.hydrogen_bond_diversity
            + w_qed * self.qed
            + w_sa * (1.0 - abs(self.sa_score - 0.5) * 2)
            + w_diversity * self.diversity_score
            - energy_penalty
        )
        return score
