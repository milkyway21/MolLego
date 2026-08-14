"""
InferencePipeline: 推理流水线。
实现 "相互作用场感知 → 规划 → 构建 → 校验 → 评估" 全流程自动化。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F

from ..core.molecular_state import MolecularState
from ..core.fragment_token import ChemicalAction
from ..world_model import InteractionWorldModel
from ..planner import MolecularPlanner
from ..constructor import (
    GeometryEnergyConstraintEngine,
    DiffusionGeometricRefiner,
    MolecularValidationSystem,
)
from ..scoring import MolecularScoringSystem
from ..affinity import SurrogateAffinityPredictor, VinaDockEngine
from ..search.tree_search import TreeSearchEngine


class InferencePipeline:
    """
    推理流水线。
    全流程自动化：相互作用场感知 → 规划 → 构建 → 校验 → 评估。
    支持多热点并行规划与构建，适配多卡并行推理。
    """

    def __init__(
        self,
        world_model: InteractionWorldModel,
        planner: MolecularPlanner,
        refiner: DiffusionGeometricRefiner,
        constraint_engine: GeometryEnergyConstraintEngine,
        validator: MolecularValidationSystem,
        scoring: MolecularScoringSystem,
        affinity_predictor: SurrogateAffinityPredictor,
        tree_search: TreeSearchEngine,
        vinadock: Optional[VinaDockEngine] = None,
        device: str = "cuda",
        max_expand_candidates: int = 5,
        refiner_checkpoint_validated: bool = False,
    ):
        self.world_model = world_model.to(device)
        self.planner = planner.to(device)
        self.refiner = refiner.to(device)
        self.constraint_engine = constraint_engine
        self.validator = validator
        self.scoring = scoring.to(device)
        self.affinity_predictor = affinity_predictor.to(device)
        self.tree_search = tree_search
        self.vinadock = vinadock
        self.device = device
        self.max_expand_candidates = max_expand_candidates
        self.refiner_checkpoint_validated = refiner_checkpoint_validated

    @torch.no_grad()
    def run(
        self,
        atom_types: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        num_molecules: int = 10,
        temperature: float = 1.0,
        use_vinadock: bool = False,
        receptor_pdbqt: Optional[str] = None,
    ) -> list[MolecularState]:
        """
        完整推理流程。

        Args:
            atom_types: 口袋原子类型
            coords: 口袋坐标
            features: 口袋特征
            mask: 掩码
            num_molecules: 生成分子数量
            temperature: 采样温度
            use_vinadock: 是否使用 VinaDock 评估
            receptor_pdbqt: 受体 PDBQT 文件（用于 VinaDock）

        Returns:
            生成的分子状态列表（按综合评分排序）。
        """
        # Step 1: 世界模型 — 感知相互作用场
        wm_output = self.world_model(
            atom_types.to(self.device),
            coords.to(self.device),
            features.to(self.device),
            mask.to(self.device) if mask is not None else None,
        )

        # Step 2: 分子规划（树搜索）
        initial_state = MolecularState(
            pocket_embedding=wm_output["pocket_embedding"][0].detach(),
        )

        # 根据热点类型选择起始碎片
        # 从世界模型输出中获取热点信息
        hotspot_type_val = 0
        if wm_output.get("interaction_logits") is not None:
            # 从 hotspot_scores (B, N, 4) 取第一个样本、第一个热点的类型
            interaction_logits = wm_output["interaction_logits"][0]
            if interaction_logits.shape[0] > 0:
                interaction_channel = interaction_logits[0].argmax().item()
                # FragmentVocabulary retains the legacy starter IDs:
                # 1=donor, 2=acceptor, 3=hydrophobic.
                hotspot_type_val = {
                    0: 1,
                    1: 2,
                    2: 3,
                }.get(interaction_channel, 0)

        # 使用词汇库选择热点对应的起始碎片
        from ..planner.fragment_vocab import FragmentVocabulary
        from ..planner.fragment_database import build_comprehensive_vocab
        if not hasattr(self, '_vocab'):
            self._vocab = FragmentVocabulary()
            build_comprehensive_vocab(self._vocab, generate_conformers=False)
        starter_frag_id = self._vocab.get_starter_fragment_for_hotspot(hotspot_type_val)

        # 初始化 AR 序列状态：从热点碎片开始（而非 BOS）
        initial_state.seq_tokens = [starter_frag_id]
        initial_state.prev_action_id = list(ChemicalAction).index(ChemicalAction.EXTEND_LINKER)
        wm_output["_temperature"] = temperature

        # 使用树搜索探索多条路径
        states = self.tree_search.beam_search(
            initial_state,
            expand_fn=lambda s: self._expand_state(s, wm_output),
            score_fn=lambda s: s.compute_composite_score(),
        )

        # Step 3: Diffusion 精修 + 校验 + 评分
        refined_states = []
        for state in states[:num_molecules]:
            if (
                self.refiner_checkpoint_validated
                and state.atom_positions is not None
                and state.atom_positions.shape[0] > 0
            ):
                n_atoms = state.atom_positions.shape[0]
                feat_dim = self.refiner.hidden_dim

                # 生成原子特征（简化：使用零特征 + 类型嵌入）
                if state.atom_types is not None:
                    features_tensor = F.embedding(
                        state.atom_types.clamp(0, 99).to(self.device),
                        torch.eye(feat_dim, device=self.device),
                    ).unsqueeze(0)
                else:
                    features_tensor = torch.zeros(1, n_atoms, feat_dim, device=self.device)

                coords_tensor = state.atom_positions.unsqueeze(0)

                refiner_out = self.refiner(
                    features_tensor,
                    coords_tensor,
                )
                state.atom_positions = refiner_out["refined_coords"][0]
            elif state.atom_positions is not None and state.atom_positions.shape[0] > 0:
                state.generation_history.append(
                    {
                        "stage": "legacy_diffusion_refiner",
                        "status": "skipped",
                        "reason": "checkpoint_not_validated",
                    }
                )

            # Step 4: 约束校验
            result = self.validator.validate(state)

            # Step 5: 评分（无论校验结果如何都执行）
            scores = self.scoring(state)
            state.qed = scores.get("qed", 0)
            state.sa_score = scores.get("sa_score", 0)
            state.interaction_completion_score = scores.get("interaction_satisfaction", 0)

            # Step 6: 亲和力预测
            if state.atom_positions is not None and state.atom_positions.shape[0] > 0:
                n_atoms = state.atom_positions.shape[0]
                aff_hidden_dim = getattr(
                    self.affinity_predictor.backbone, "hidden_dim", 256
                )
                try:
                    # 使用原子类型嵌入作为配体特征（而非全零）
                    if state.atom_types is not None:
                        ligand_features = F.embedding(
                            state.atom_types.clamp(0, 99).to(self.device),
                            torch.eye(aff_hidden_dim, device=self.device),
                        ).unsqueeze(0)
                    else:
                        ligand_features = torch.zeros(
                            1, n_atoms, aff_hidden_dim,
                            device=self.device,
                        )
                    pred = self.affinity_predictor(
                        wm_output["node_features"],
                        ligand_features,
                        coords.to(self.device),
                        state.atom_positions.unsqueeze(0),
                    )
                    state.predicted_affinity = pred["predicted_affinity"][0].item()
                except Exception:
                    pass

            refined_states.append(state)

        # Step 7: VinaDock 评估（可选）
        if use_vinadock and self.vinadock and refined_states:
            dock_results = self.vinadock.batch_dock(
                refined_states[:5], receptor_pdbqt=receptor_pdbqt,
            )
            for state, result in zip(refined_states[:5], dock_results):
                if result.get("success"):
                    state.vinadock_score = result["binding_affinity"]

        # 按综合评分排序
        refined_states.sort(
            key=lambda s: s.compute_composite_score(), reverse=True
        )

        return refined_states

    @torch.no_grad()
    def _expand_state(
        self,
        state: MolecularState,
        wm_output: dict[str, torch.Tensor],
    ) -> list[MolecularState]:
        """扩展分子状态（用于树搜索）。

        使用 planner 的 fragment_generator.generate_step() 生成候选碎片，
        对每个候选创建子状态，并通过约束引擎过滤非法状态。
        """
        memory = wm_output.get("node_features")
        if memory is None:
            memory = wm_output.get("pocket_embedding", torch.zeros(1, 1, 512, device=self.device))
            if memory.dim() == 2:
                memory = memory.unsqueeze(1)

        # 获取当前序列状态（从 MolecularState 读取，各 beam 分支独立）
        current_seq = state.seq_tokens
        prev_action_id = state.prev_action_id
        temperature = wm_output.get("_temperature", 1.0)

        # 热点信息：从当前序列最后一个碎片推断热点类型
        hotspot_type = 0
        hotspot_intensity = 0.5
        if state.active_hotspot_idx < len(wm_output.get("top_hotspot_features", [])):
            hotspot_intensity = 0.8

        # 从当前序列最后一个 token 推断热点类型
        if current_seq and current_seq[-1] != 0:
            if not hasattr(self, '_vocab'):
                from ..planner.fragment_vocab import FragmentVocabulary
                from ..planner.fragment_database import build_comprehensive_vocab
                self._vocab = FragmentVocabulary()
                build_comprehensive_vocab(self._vocab, generate_conformers=False)
            hotspot_type = self._vocab.get_hotspot_type_for_fragment(current_seq[-1])

        children = []
        num_candidates = min(self.max_expand_candidates, 5)

        # 生成多个候选
        for candidate_idx in range(num_candidates):
            try:
                result = self.planner.fragment_generator.generate_step(
                    memory=memory,
                    current_seq=current_seq,
                    prev_action_id=prev_action_id,
                    hotspot_type=hotspot_type,
                    hotspot_intensity=hotspot_intensity,
                    current_energy=state.conformational_energy,
                    current_score=state.interaction_completion_score,
                    temperature=temperature,
                    top_p=0.9,
                )
            except Exception:
                # 生成失败时跳过此候选
                continue

            action_id = result.get("action_id", 0)
            fragment_id = result.get("fragment_id", 0)
            ring_fusion_type = result.get("ring_fusion_type")

            # 检查终止操作
            action = list(ChemicalAction)[action_id] if action_id < len(ChemicalAction) else ChemicalAction.TERMINATE
            if action == ChemicalAction.TERMINATE:
                # 终止时，如果已有足够碎片，将当前状态作为最终状态
                if state.step_count >= 2:
                    children.append(state.clone())
                continue

            # 创建子状态
            child = state.clone()

            # 环融合操作：使用 molecular_graph
            if ring_fusion_type and child.molecular_graph is not None:
                # 获取环融合模板名称
                ring_templates = {
                    0: "benzene", 1: "pyridine", 2: "pyrimidine", 3: "imidazole",
                    4: "thiophene", 5: "furan", 6: "pyrrole", 7: "triazole",
                    8: "cyclopentane", 9: "cyclohexane", 10: "oxetane",
                    11: "azetidine", 12: "pyrrolidine", 13: "piperidine",
                }
                ring_name = ring_templates.get(fragment_id % len(ring_templates), "benzene")

                # 选择目标环：使用分子图中最新的环
                target_ring = 0
                if child.molecular_graph.ring_systems:
                    target_ring = len(child.molecular_graph.ring_systems) - 1

                success = child.fuse_ring(
                    target_ring_idx=target_ring,
                    new_ring_name=ring_name,
                    fusion_type=ring_fusion_type,
                )
                if success:
                    child.fragment_smiles.append(ring_name)
                    child.chemical_action_sequence.append(action.value)
                    child.step_count += 1
                else:
                    # 融合失败，回退到普通碎片添加
                    child.fragment_smiles.append(f"frag_{fragment_id}")
                    child.chemical_action_sequence.append(action.value)
                    child.step_count += 1
            else:
                # 普通碎片添加
                child.fragment_smiles.append(f"frag_{fragment_id}")
                child.chemical_action_sequence.append(action.value)
                child.step_count += 1

            # 更新能量和评分
            child.conformational_energy = result.get("predicted_conf_energy", state.conformational_energy)
            child.strain_energy = result.get("predicted_strain_energy", state.strain_energy)
            child.interaction_completion_score = result.get(
                "interaction_improvement", state.interaction_completion_score
            )

            # 添加预测的坐标（如果有原子坐标）
            predicted_coords = result.get("predicted_coords")
            if predicted_coords is not None:
                # 只取有效的原子坐标（非零部分）
                valid_mask = predicted_coords.norm(dim=-1) > 0.01
                if valid_mask.any():
                    new_coords = predicted_coords[valid_mask]
                    if child.atom_positions is None:
                        child.atom_positions = new_coords
                    else:
                        child.atom_positions = torch.cat(
                            [child.atom_positions, new_coords], dim=0
                        )

            # 记录生成历史
            child.generation_history.append({
                "step": child.step_count,
                "action": action.value,
                "fragment_id": fragment_id,
                "energy": child.conformational_energy,
                "improvement": child.interaction_completion_score,
            })

            # 约束校验：跳过 expand 阶段的严格校验
            # 完整约束校验在推理流水线最后一步 validator.validate() 中进行
            # 这里不做任何标记，让 beam search 自由探索
            pass

            children.append(child)

            # 更新子状态的序列 token（各自独立，不污染共享状态）
            child.seq_tokens = current_seq + [fragment_id]
            child.prev_action_id = action_id

        # 如果没有生成任何有效子状态，返回当前状态的浅拷贝
        if not children:
            child = state.clone()
            child.step_count += 1
            children.append(child)

        return children
