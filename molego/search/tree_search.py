"""
TreeSearchEngine: 树搜索引擎。
Beam Search + MCTS + 随机探索策略。
在分阶段训练第三阶段逐步融入系统。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Callable
import math
import random
import torch

from ..core.molecular_state import MolecularState
from ..core.fragment_token import ChemicalAction


@dataclass
class SearchNode:
    """搜索树节点。"""
    state: MolecularState = field(default_factory=MolecularState)
    parent: Optional[SearchNode] = None
    children: list[SearchNode] = field(default_factory=list)
    visit_count: int = 0
    total_reward: float = 0.0
    depth: int = 0

    @property
    def avg_reward(self) -> float:
        if self.visit_count == 0:
            return float("-inf")
        return self.total_reward / self.visit_count

    def ucb_score(self, exploration: float = 1.41) -> float:
        """UCB1 分数。"""
        if self.visit_count == 0:
            return float("inf")
        if self.parent is None:
            return self.avg_reward
        return self.avg_reward + exploration * math.sqrt(
            math.log(self.parent.visit_count) / self.visit_count
        )


class TreeSearchEngine:
    """
    树搜索引擎。
    Beam Search + MCTS + 随机探索策略。
    支持多热点并行规划分支管理与跨位点连接。
    """

    def __init__(
        self,
        beam_width: int = 10,
        max_depth: int = 20,
        num_simulations: int = 100,
        exploration_constant: float = 1.41,
        epsilon_greedy: float = 0.1,
    ):
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.num_simulations = num_simulations
        self.exploration_constant = exploration_constant
        self.epsilon_greedy = epsilon_greedy

    def beam_search(
        self,
        initial_state: MolecularState,
        expand_fn: Optional[Callable] = None,
        score_fn: Optional[Callable] = None,
    ) -> list[MolecularState]:
        """
        Beam Search 搜索。

        Args:
            initial_state: 初始分子状态
            expand_fn: 扩展函数 (state) -> list[state]
            score_fn: 评分函数 (state) -> float

        Returns:
            Top-k 最优分子状态列表。
        """
        if score_fn is None:
            score_fn = lambda s: s.compute_composite_score()

        beam = [initial_state]
        best_states = []

        for depth in range(self.max_depth):
            candidates = []

            for state in beam:
                if not state.is_valid:
                    continue

                if expand_fn:
                    children = expand_fn(state)
                else:
                    children = self._default_expand(state)

                for child in children:
                    score = score_fn(child)
                    candidates.append((score, child))

            if not candidates:
                break

            # 排序并保留 top-k
            candidates.sort(key=lambda x: x[0], reverse=True)
            beam = [c[1] for c in candidates[:self.beam_width]]

            # 保留高分状态
            for score, state in candidates[:self.beam_width]:
                if state.step_count >= 3:
                    best_states.append(state.clone())

        # 将最终 beam 中的状态也加入候选
        for state in beam:
            if state.is_valid and state.step_count > 0:
                best_states.append(state.clone())

        best_states.sort(key=score_fn, reverse=True)
        return best_states[:self.beam_width]

    def mcts(
        self,
        initial_state: MolecularState,
        expand_fn: Optional[Callable] = None,
        score_fn: Optional[Callable] = None,
    ) -> MolecularState:
        """
        Monte Carlo Tree Search。

        Returns:
            最优分子状态。
        """
        if score_fn is None:
            score_fn = lambda s: s.compute_composite_score()

        root = SearchNode(state=initial_state)

        for _ in range(self.num_simulations):
            node = self._select(root)
            if not self._is_terminal(node):
                children = self._expand(node, expand_fn)
                if children:
                    # 回溯到实际模拟的子节点，而非其父节点
                    simulated_child = random.choice(children)
                    reward = self._simulate(simulated_child, score_fn)
                    self._backpropagate(simulated_child, reward)
                else:
                    reward = score_fn(node.state)
                    self._backpropagate(node, reward)
            else:
                reward = score_fn(node.state)
                self._backpropagate(node, reward)

        # 单人优化场景：返回平均奖励最高的子节点
        if root.children:
            best = max(root.children, key=lambda n: n.avg_reward)
            return best.state
        return initial_state

    def _select(self, node: SearchNode) -> SearchNode:
        """UCB1 选择。"""
        while node.children:
            if random.random() < self.epsilon_greedy:
                node = random.choice(node.children)
            else:
                node = max(node.children, key=lambda n: n.ucb_score(self.exploration_constant))
        return node

    def _expand(self, node: SearchNode, expand_fn=None) -> list[SearchNode]:
        """扩展节点。"""
        if expand_fn:
            children_states = expand_fn(node.state)
        else:
            children_states = self._default_expand(node.state)

        children = []
        for state in children_states:
            child = SearchNode(
                state=state,
                parent=node,
                depth=node.depth + 1,
            )
            node.children.append(child)
            children.append(child)
        return children

    def _simulate(self, node: SearchNode, score_fn) -> float:
        """随机模拟。"""
        state = node.state.clone()
        for _ in range(self.max_depth - node.depth):
            children = self._default_expand(state)
            if not children:
                break
            state = random.choice(children)
        return score_fn(state)

    def _backpropagate(self, node: SearchNode, reward: float) -> None:
        """回传更新。"""
        while node is not None:
            node.visit_count += 1
            node.total_reward += reward
            node = node.parent

    def _is_terminal(self, node: SearchNode) -> bool:
        return node.depth >= self.max_depth or not node.state.is_valid

    def _default_expand(self, state: MolecularState) -> list[MolecularState]:
        """默认扩展（基于化学操作和碎片的简化版扩展）。

        不依赖 planner 时的降级方案：
        从预定义的常见碎片库中选择碎片，
        模拟 add_donor / add_acceptor / extend_linker / add_aromatic 操作。
        """
        # 预定义的常见碎片 SMILES（药物化学常见基团）
        FRAGMENT_LIBRARY = {
            "add_donor": ["[OH]", "[NH2]", "[NH]", "C(=O)N"],
            "add_acceptor": ["C(=O)", "c1ccncc1", "C#N", "O"],
            "extend_linker": ["C", "CC", "CCC", "C1CC1"],
            "add_aromatic": ["c1ccccc1", "c1ccncc1", "c1ccoc1", "c1cncnc1"],
            "add_hydrophobic": ["C(C)C", "C(C)(C)C", "CC(C)C"],
            "branch": ["C(C)C", "C(CC)"],
            "close_ring": ["C1CCCC1", "C1CCNC1"],
        }

        actions = list(FRAGMENT_LIBRARY.keys())
        children = []

        # 生成 3 个不同操作的子状态
        for action_name in random.sample(actions, min(3, len(actions))):
            child = state.clone()

            # 随机选择碎片
            frags = FRAGMENT_LIBRARY[action_name]
            chosen_frag = random.choice(frags)

            # 添加碎片信息
            child.fragment_smiles.append(chosen_frag)
            child.chemical_action_sequence.append(action_name)
            child.step_count += 1

            # 模拟能量和评分变化
            energy_delta = random.gauss(2.0, 5.0)
            child.conformational_energy = max(0, state.conformational_energy + energy_delta)
            child.strain_energy = max(0, state.strain_energy + random.gauss(0.5, 2.0))

            # 交互完成度随操作类型变化
            if action_name in ("add_donor", "add_acceptor"):
                child.interaction_completion_score = min(1.0, state.interaction_completion_score + random.uniform(0.05, 0.15))
            elif action_name == "add_aromatic":
                child.interaction_completion_score = min(1.0, state.interaction_completion_score + random.uniform(0.02, 0.10))
            else:
                child.interaction_completion_score = min(1.0, state.interaction_completion_score + random.uniform(0.01, 0.08))

            # 如果有原子坐标，添加模拟碎片坐标
            if state.atom_positions is not None and state.atom_positions.shape[0] > 0:
                last_pos = state.atom_positions[-1]
                # 在连接方向上添加新原子（简化：随机方向）
                offset = torch.randn(3) * 0.5 + torch.tensor([1.5, 0.0, 0.0])
                new_atom = (last_pos + offset).unsqueeze(0)
                child.atom_positions = torch.cat([state.atom_positions, new_atom], dim=0)

                # 添加原子类型（默认碳）
                if state.atom_types is not None:
                    new_type = torch.tensor([6], dtype=state.atom_types.dtype)
                    child.atom_types = torch.cat([state.atom_types, new_type], dim=0)

            # 记录生成历史
            child.generation_history.append({
                "step": child.step_count,
                "action": action_name,
                "fragment_smiles": chosen_frag,
                "energy": child.conformational_energy,
            })

            children.append(child)

        return children
