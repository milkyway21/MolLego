"""
MolecularPlanner: 分子规划器（第二层）。
统一入口，整合 AR 生成器 + 化学操作系统 + 词汇系统 + 规划控制器。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

from .fragment_generator import LanguageGuidedFragmentGenerator
from .chemical_action import ChemicalActionSystem
from .fragment_vocab import FragmentVocabulary
from .planner_controller import InteractionPlanningController
from ..core.fragment_token import ChemicalAction
from ..core.molecular_state import MolecularState


class MolecularPlanner(nn.Module):
    """
    分子规划器 — MoLego 第二层。
    对应分阶段训练第二阶段的 Autoregressive Molecular Planner。
    负责高层药效团规划和未来相互作用策略。
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        vocab_size: int = 200,
        num_layers: int = 6,
        num_heads: int = 8,
        max_atoms: int = 30,
        max_steps: int = 50,
    ):
        super().__init__()
        self.max_steps = max_steps

        self.fragment_generator = LanguageGuidedFragmentGenerator(
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            num_layers=num_layers,
            num_heads=num_heads,
            max_atoms=max_atoms,
        )

        self.planning_controller = InteractionPlanningController(
            hidden_dim=hidden_dim,
        )

        # 化学操作系统（非神经网络）
        self.chemical_action_system = ChemicalActionSystem()

        # 碎片词汇系统（非神经网络）
        self.fragment_vocab = FragmentVocabulary()

    def forward(
        self,
        memory: torch.Tensor,
        seq_tokens: torch.Tensor,
        hotspot_type: torch.Tensor,
        hotspot_intensity: torch.Tensor,
        current_conf_energy: torch.Tensor,
        current_interaction_score: torch.Tensor,
        prev_action_ids: torch.Tensor,
        random_temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        return self.fragment_generator(
            memory, seq_tokens, hotspot_type, hotspot_intensity,
            current_conf_energy, current_interaction_score,
            prev_action_ids, random_temperature,
        )

    def get_planning_strategy(
        self,
        pocket_embedding: torch.Tensor,
        interaction_stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return self.planning_controller(pocket_embedding, interaction_stats)

    @torch.no_grad()
    def plan_molecule(
        self,
        world_model_output: dict[str, torch.Tensor],
        initial_state: MolecularState,
        temperature: float = 1.0,
        top_p: float = 0.9,
    ) -> MolecularState:
        """
        执行完整的分子规划流程。

        Args:
            world_model_output: 世界模型输出
            initial_state: 初始分子状态
            temperature: 采样温度
            top_p: Top-p 采样阈值

        Returns:
            规划后的分子状态
        """
        state = initial_state.clone()
        memory = world_model_output.get("node_features")
        if memory is None:
            memory = world_model_output.get("pocket_embedding", torch.zeros(1, 512)).unsqueeze(1)

        device = memory.device

        # 初始化序列（支持从已有状态继续）
        if state.seq_tokens and len(state.seq_tokens) > 1:
            current_seq = list(state.seq_tokens)
        else:
            current_seq = [0]  # BOS token

        prev_action_id = state.prev_action_id

        # 构建交互统计向量（用于规划控制器）
        interaction_stats = torch.zeros(1, 8, device=device)
        pocket_emb = world_model_output.get("pocket_embedding")
        if pocket_emb is None:
            pocket_emb = torch.zeros(1, memory.shape[-1], device=device)
        elif pocket_emb.dim() == 1:
            pocket_emb = pocket_emb.unsqueeze(0)

        for step in range(self.max_steps):
            # 获取热点信息
            hotspot_type = 0
            hotspot_intensity = 0.5
            if state.active_hotspot_idx < len(world_model_output.get("top_hotspot_features", [])):
                hotspot_intensity = 0.8

            # 规划控制器：获取当前策略
            interaction_stats[0, 0] = state.hydrogen_bond_diversity
            interaction_stats[0, 1] = state.interaction_coverage
            interaction_stats[0, 4] = state.conformational_energy
            interaction_stats[0, 5] = state.strain_energy
            strategy = self.planning_controller(pocket_emb, interaction_stats)
            # strategy["scoring_weights"] 可用于调整生成偏好

            # 单步生成
            result = self.fragment_generator.generate_step(
                memory=memory,
                current_seq=current_seq,
                prev_action_id=prev_action_id,
                hotspot_type=hotspot_type,
                hotspot_intensity=hotspot_intensity,
                current_energy=state.conformational_energy,
                current_score=state.interaction_completion_score,
                temperature=temperature,
                top_p=top_p,
            )

            action_id = result["action_id"]
            fragment_id = result["fragment_id"]

            # 检查终止
            action = list(ChemicalAction)[action_id]
            if action == ChemicalAction.TERMINATE:
                break

            # 更新状态
            current_seq.append(fragment_id)
            prev_action_id = action_id
            state.chemical_action_sequence.append(action.value)
            state.step_count += 1
            state.conformational_energy = result["predicted_conf_energy"]
            state.strain_energy = result["predicted_strain_energy"]
            state.interaction_completion_score = result["interaction_improvement"]

            state.generation_history.append({
                "step": step,
                "action": action.value,
                "fragment_id": fragment_id,
                "energy": result["predicted_conf_energy"],
                "improvement": result["interaction_improvement"],
            })

        # 保存序列状态（支持后续继续生成）
        state.seq_tokens = current_seq
        state.prev_action_id = prev_action_id

        return state
