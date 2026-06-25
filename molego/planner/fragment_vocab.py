"""
FragmentVocabulary: 分子语言词汇系统。
管理碎片词库，支持 BRICS / Murcko / 化学感知分解。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import torch

from ..core.fragment_token import FragmentToken, ChemicalAction


class FragmentVocabulary:
    """
    分子语言词汇数据库。
    管理所有碎片 token，支持按交互类型查询、随机采样。
    """

    def __init__(self):
        self.tokens: dict[str, FragmentToken] = {}
        self.tokens_by_action: dict[ChemicalAction, list[str]] = {
            a: [] for a in ChemicalAction
        }
        self.tokens_by_hbond: dict[str, list[str]] = {
            "donor": [], "acceptor": [], "both": [], "none": []
        }
        self._next_id = 0

    def add_token(self, token: FragmentToken) -> None:
        """添加碎片 token 到词库。"""
        token.token_id = self._next_id
        self._next_id += 1
        self.tokens[token.name] = token

        if token.chemical_action_type:
            self.tokens_by_action[token.chemical_action_type].append(token.name)

        self.tokens_by_hbond.get(token.h_bond_type, []).append(token.name)

    def get_token(self, name: str) -> Optional[FragmentToken]:
        return self.tokens.get(name)

    def find_token_by_smiles(self, smiles: str) -> Optional[FragmentToken]:
        """
        通过 SMILES 查找最匹配的词汇 token。
        支持 BRICS 碎片（含 [*] dummy atom）的匹配。

        匹配策略（优先级从高到低）：
        1. 去掉 dummy atom 后 canonical SMILES 精确匹配
        2. 去掉 dummy atom 后子结构匹配
        3. 碎片分类（环系统 / 功能团 / 链状）+ 特征匹配
        """
        try:
            from rdkit import Chem
        except ImportError:
            return None

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # ── 步骤 1: 精确匹配（去掉 dummy atom） ──
        core_mol = self._strip_dummy_atoms(mol)
        if core_mol:
            core_smiles = Chem.MolToSmiles(core_mol)
            for token in self.tokens.values():
                vmol = Chem.MolFromSmiles(token.smiles)
                if vmol and Chem.MolToSmiles(vmol) == core_smiles:
                    return token

            # ── 步骤 2: 子结构匹配（core vs token） ──
            best = None
            best_score = 0
            for token in self.tokens.values():
                vmol = Chem.MolFromSmiles(token.smiles)
                if vmol is None:
                    continue
                score = 0
                try:
                    if vmol.HasSubstructMatch(core_mol):
                        score += 3
                    if core_mol.HasSubstructMatch(vmol):
                        score += 2
                except Exception:
                    pass
                if score > best_score:
                    best_score = score
                    best = token
            if best and best_score >= 4:
                return best

        # ── 步骤 3: 分类匹配 ──
        frag_has_ring = mol.GetRingInfo().NumRings() > 0
        fg_detected = self._detect_functional_groups(mol)

        if frag_has_ring:
            return self._best_ring_match(mol, fg_detected)
        if fg_detected:
            return self._best_fg_match(mol, fg_detected)
        return self._best_chain_match(mol)

    def _detect_functional_groups(self, mol) -> list[str]:
        """检测分子中的功能团，按特异性从高到低返回。"""
        from rdkit import Chem
        patterns = [
            ('guanidine', Chem.MolFromSmarts('NC(=N)N')),
            ('sulfonamide', Chem.MolFromSmarts('S(=O)(=O)N')),
            ('urea', Chem.MolFromSmarts('NC(=O)N')),
            ('carbamate', Chem.MolFromSmarts('OC(=O)N')),
            ('thiourea', Chem.MolFromSmarts('NC(=S)N')),
            ('ester', Chem.MolFromSmarts('[#6]C(=O)O[#6]')),
            ('amide', Chem.MolFromSmarts('C(=O)N')),
            ('carboxyl', Chem.MolFromSmarts('[OX2H]C(=O)')),
            ('nitro', Chem.MolFromSmarts('[N+](=O)[O-]')),
            ('sulfonyl', Chem.MolFromSmarts('S(=O)(=O)')),
            ('cyano', Chem.MolFromSmarts('C#N')),
        ]
        found = []
        for name, pat in patterns:
            if pat and mol.HasSubstructMatch(pat):
                found.append(name)
        return found

    def _best_ring_match(self, mol, fg_detected: list[str]) -> Optional[FragmentToken]:
        """为含环碎片找最佳 token。"""
        from rdkit import Chem

        frag_aromatic = bool(mol.GetAromaticAtoms())
        frag_rings = len(mol.GetRingInfo().AtomRings())
        frag_heavy = mol.GetNumHeavyAtoms()
        frag_nN = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
        frag_nO = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
        frag_nS = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 16)

        # 从 brics_ 分类中优先找环 token
        ring_tokens = [
            t for t in self.tokens.values()
            if t.name.startswith(('brics_', 'aryl_', 'ring_', 'fused_'))
        ]

        best = None
        best_score = 0

        for token in ring_tokens:
            vmol = Chem.MolFromSmiles(token.smiles)
            if vmol is None:
                continue
            score = 0

            # 环数匹配
            v_rings = len(vmol.GetRingInfo().AtomRings())
            if v_rings == frag_rings:
                score += 20
            elif abs(v_rings - frag_rings) <= 1:
                score += 8

            # 芳香性匹配
            v_aromatic = bool(vmol.GetAromaticAtoms())
            if v_aromatic == frag_aromatic:
                score += 15

            # 杂原子匹配
            v_nN = sum(1 for a in vmol.GetAtoms() if a.GetAtomicNum() == 7)
            v_nO = sum(1 for a in vmol.GetAtoms() if a.GetAtomicNum() == 8)
            v_nS = sum(1 for a in vmol.GetAtoms() if a.GetAtomicNum() == 16)
            hetero_match = (
                (1 if v_nN > 0 else 0) == (1 if frag_nN > 0 else 0) and
                (1 if v_nO > 0 else 0) == (1 if frag_nO > 0 else 0) and
                (1 if v_nS > 0 else 0) == (1 if frag_nS > 0 else 0)
            )
            if hetero_match:
                score += 12

            # 重原子数相似
            v_heavy = vmol.GetNumHeavyAtoms()
            if abs(v_heavy - frag_heavy) <= 2:
                score += 8

            # 子结构匹配
            try:
                if vmol.HasSubstructMatch(mol) or mol.HasSubstructMatch(vmol):
                    score += 10
            except Exception:
                pass

            if score > best_score:
                best_score = score
                best = token

        return best

    def _best_fg_match(self, mol, fg_detected: list[str]) -> Optional[FragmentToken]:
        """为含功能团碎片找最佳 token。"""
        from rdkit import Chem

        # 优先从 brics_ / hbd_ / hba_ / polar_ 分类中找
        priority_prefixes = ['brics_', 'hbd_', 'hba_', 'polar_', 'linker_']
        candidates = [
            t for t in self.tokens.values()
            if any(t.name.startswith(p) for p in priority_prefixes)
        ]

        best = None
        best_score = 0

        for token in candidates:
            vmol = Chem.MolFromSmiles(token.smiles)
            if vmol is None:
                continue
            score = 0

            # 功能团匹配
            token_fg = self._detect_functional_groups(vmol)
            fg_overlap = len(set(fg_detected) & set(token_fg))
            score += fg_overlap * 25

            # 如果碎片有环但 token 没有（或反之），降分
            mol_has_ring = mol.GetRingInfo().NumRings() > 0
            v_has_ring = vmol.GetRingInfo().NumRings() > 0
            if mol_has_ring != v_has_ring:
                score -= 10

            # 重原子数相似
            v_heavy = vmol.GetNumHeavyAtoms()
            frag_heavy = mol.GetNumHeavyAtoms()
            if abs(v_heavy - frag_heavy) <= 2:
                score += 8

            # 子结构匹配
            try:
                if vmol.HasSubstructMatch(mol) or mol.HasSubstructMatch(vmol):
                    score += 10
            except Exception:
                pass

            if score > best_score:
                best_score = score
                best = token

        return best if best_score >= 15 else None

    def _best_chain_match(self, mol) -> Optional[FragmentToken]:
        """为链状碎片找最佳 token。"""
        from rdkit import Chem

        frag_heavy = mol.GetNumHeavyAtoms()

        # 先找 hydrophobic / linker
        candidates = [
            t for t in self.tokens.values()
            if t.name.startswith(('hydro_', 'linker_'))
        ]

        best = None
        best_score = 0

        for token in candidates:
            vmol = Chem.MolFromSmiles(token.smiles)
            if vmol is None:
                continue
            score = 0

            v_heavy = vmol.GetNumHeavyAtoms()
            if v_heavy == frag_heavy:
                score += 20
            elif abs(v_heavy - frag_heavy) <= 1:
                score += 10

            # 子结构匹配
            try:
                if vmol.HasSubstructMatch(mol) or mol.HasSubstructMatch(vmol):
                    score += 15
            except Exception:
                pass

            if score > best_score:
                best_score = score
                best = token

        return best if best_score >= 10 else None

    def _strip_dummy_atoms(self, mol):
        """
        去掉 BRICS dummy atom ([*])，返回核心结构分子。
        策略：先删除 dummy atom 及其键，再清理断键。
        """
        try:
            from rdkit import Chem
            # 找出所有 dummy atom 的 idx
            dummy_indices = [
                a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0
            ]
            if not dummy_indices:
                return mol

            em = Chem.EditableMol(mol)
            # 从后往前删除（避免 idx 偏移）
            for idx in sorted(dummy_indices, reverse=True):
                em.RemoveAtom(idx)
            mod = em.GetMol()
            Chem.SanitizeMol(mod)
            return mod
        except Exception:
            # fallback: 替换为 C
            try:
                from rdkit import Chem
                em = Chem.EditableMol(mol)
                for atom in mol.GetAtoms():
                    if atom.GetAtomicNum() == 0:
                        em.ReplaceAtom(atom.GetIdx(), Chem.Atom(6))
                mod = em.GetMol()
                Chem.SanitizeMol(mod)
                return mod
            except Exception:
                return mol

    def get_starter_fragment_for_hotspot(self, hotspot_type: int) -> int:
        """
        根据热点类型选择起始碎片的 token_id。

        热点类型编码：
            0 = none/unknown → 返回 BOS (0)
            1 = donor (HBD) → 返回一个供体碎片
            2 = acceptor (HBA) → 返回一个受体碎片
            3 = hydrophobic → 返回一个疏水碎片

        Returns:
            token_id (int)
        """
        # 按热点类型定义候选碎片名称（按优先级排序）
        hotspot_to_fragments = {
            1: [  # donor
                "hbd_hydroxyl", "hbd_primary_amino", "hbd_amide_nh",
                "hbd_carboxylic_acid_oh", "hbd_guanidine",
                "polar_hydroxyl", "polar_amide",
            ],
            2: [  # acceptor
                "hba_carbonyl", "hba_ether_oxygen", "hba_pyridine_n",
                "hba_sulfonyl", "hba_carboxylate",
                "polar_carbonyl", "polar_methoxy",
            ],
            3: [  # hydrophobic
                "hydro_methyl", "hydro_ethyl", "hydro_phenyl",
                "hydro_isopropyl", "hydro_cyclohexyl",
                "brics_benzene", "brics_cyclohexane",
            ],
        }

        if hotspot_type not in hotspot_to_fragments:
            return 0  # BOS

        for name in hotspot_to_fragments[hotspot_type]:
            token = self.get_token(name)
            if token is not None:
                return token.token_id

        return 0  # fallback to BOS

    def get_hotspot_type_for_fragment(self, token_id: int) -> int:
        """
        根据碎片 token_id 推断其对应的热点类型。

        Returns:
            hotspot_type: 0=none, 1=donor, 2=acceptor, 3=hydrophobic
        """
        # 找到 token
        token = None
        for t in self.tokens.values():
            if t.token_id == token_id:
                token = t
                break
        if token is None:
            return 0

        # 根据 h_bond_type 和 chemical_action_type 推断
        if token.h_bond_type in ("donor", "both"):
            return 1  # donor
        if token.h_bond_type == "acceptor":
            return 2  # acceptor
        if token.chemical_action_type is not None:
            action = token.chemical_action_type.value
            if action in ("add_donor",):
                return 1
            if action in ("add_acceptor",):
                return 2
            if action in ("add_hydrophobic", "add_aromatic"):
                return 3
        return 3  # 默认疏水

    def get_fragments_for_action(self, action: ChemicalAction) -> list[FragmentToken]:
        """获取与化学操作兼容的碎片列表。"""
        names = self.tokens_by_action.get(action, [])
        return [self.tokens[n] for n in names if n in self.tokens]

    def get_hbond_fragments(self, htype: str = "donor") -> list[FragmentToken]:
        """获取氢键相关碎片。"""
        names = self.tokens_by_htype(htype)
        return [self.tokens[n] for n in names if n in self.tokens]

    def tokens_by_htype(self, htype: str) -> list[str]:
        return self.tokens_by_hbond.get(htype, [])

    def sample_fragments(
        self,
        n: int = 10,
        action: Optional[ChemicalAction] = None,
        temperature: float = 1.0,
        top_p: float = 0.9,
    ) -> list[FragmentToken]:
        """按权重随机采样 n 个碎片。"""
        if action:
            candidates = self.get_fragments_for_action(action)
        else:
            candidates = list(self.tokens.values())

        if not candidates:
            return []

        weights = torch.tensor([t.random_sampling_weight for t in candidates])
        weights = weights / temperature
        probs = torch.softmax(weights, dim=0)

        # Top-p 采样
        sorted_probs, sorted_idx = probs.sort(descending=True)
        cumsum = sorted_probs.cumsum(dim=0)
        mask = cumsum <= top_p
        mask[0] = True
        filtered_idx = sorted_idx[mask]

        indices = filtered_idx[torch.multinomial(
            torch.ones(len(filtered_idx)), min(n, len(filtered_idx))
        )]

        return [candidates[i] for i in indices]

    @property
    def size(self) -> int:
        return len(self.tokens)

    def build_default_vocab(self) -> None:
        """构建默认碎片词汇库（完整版 — 覆盖药物化学全谱系碎片）。"""
        from .fragment_database import build_comprehensive_vocab
        total = build_comprehensive_vocab(self)
        print(f"[FragmentVocabulary] 已加载 {total} 个碎片，{self.size} 个唯一 token")

    def get_stats(self) -> dict:
        """获取碎片库统计信息。"""
        stats = {
            "total_tokens": self.size,
            "by_hbond": {k: len(v) for k, v in self.tokens_by_hbond.items()},
            "by_action": {k.value: len(v) for k, v in self.tokens_by_action.items()},
        }
        return stats
