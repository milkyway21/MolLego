"""
训练流水线。
分三阶段模块化训练 + 轻量联合优化。
"""

from __future__ import annotations
from collections.abc import Mapping
from typing import Optional
from pathlib import Path
import logging
import copy
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

# Optional wandb import
try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False


class EarlyStopping:
    """早停机制。"""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: Optional[float] = None
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def _get_warmup_lr(
    base_lr: float,
    step: int,
    total_steps: int,
    warmup_ratio: float = 0.05,
) -> float:
    """线性 warmup 学习率。"""
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    return base_lr


def _masked_mean(values: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Average values over real atoms instead of padded positions."""

    if mask is None:
        return values.mean()
    valid = mask.bool()
    denominator = valid.sum().clamp_min(1).to(values.dtype)
    return values.masked_select(valid).sum() / denominator


def _weighted_masked_mean(
    values: torch.Tensor,
    mask: Optional[torch.Tensor],
    weights: Optional[torch.Tensor],
) -> torch.Tensor:
    valid = torch.ones_like(values, dtype=torch.bool) if mask is None else mask.bool()
    effective = valid.to(values.dtype)
    if weights is not None:
        effective = effective * weights.to(values.dtype)
    return (values * effective).sum() / effective.sum().clamp_min(1.0)


DEFAULT_STAGE1_LOSS_WEIGHTS: dict[str, float] = {
    "hotspot": 1.0,
    "intensity": 0.5,
    "interaction": 1.0,
    "query_occupancy": 1.0,
    "query_anchor": 0.5,
    "query_interaction": 1.0,
    "query_family": 1.0,
    "query_direction": 0.2,
    "query_geometry": 0.2,
    "query_xp_utility": 0.2,
    "state_satisfaction": 1.0,
    "state_interaction": 1.0,
    "state_blocked": 0.5,
    "state_score_delta": 0.2,
}


def _combined_mask(
    reference: torch.Tensor,
    *masks: Optional[torch.Tensor],
) -> torch.Tensor:
    result = torch.ones_like(reference, dtype=torch.bool)
    for mask in masks:
        if mask is not None:
            result &= mask.bool()
    return result


def _gaussian_nll(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    bounded_logvar = logvar.clamp(-10.0, 10.0)
    return 0.5 * (
        torch.exp(-bounded_logvar) * (target.float() - mean).square()
        + bounded_logvar
    )


def _state_supervision_mask(
    batch: Mapping[str, object],
    explicit_field: str,
    device: str,
    *,
    enabled: bool,
) -> Optional[torch.Tensor]:
    """Mask fragment-state labels when ligand chemistry features are absent."""

    if not enabled or "query_coords" not in batch:
        return None
    query_coords = batch["query_coords"]
    if not isinstance(query_coords, torch.Tensor):
        raise TypeError("query_coords must be a tensor")
    availability = batch.get("ligand_feature_available")
    if availability is None:
        ligand_features = batch.get("ligand_features")
        if not isinstance(ligand_features, torch.Tensor):
            return None
        availability_tensor = torch.ones(
            ligand_features.shape[0], dtype=torch.bool, device=device
        )
    elif isinstance(availability, torch.Tensor):
        availability_tensor = availability.to(device).bool()
    else:
        raise TypeError("ligand_feature_available must be a tensor")
    result = availability_tensor[:, None].expand(-1, query_coords.shape[1])
    explicit = batch.get(explicit_field)
    if explicit is not None:
        if not isinstance(explicit, torch.Tensor):
            raise TypeError(f"{explicit_field} must be a tensor")
        result = result & explicit.to(device).bool()
    return result


def compute_stage1_loss(
    output: dict[str, torch.Tensor],
    hotspot_target: torch.Tensor,
    intensity_target: torch.Tensor,
    interaction_target: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    annotation_confidence: Optional[torch.Tensor] = None,
    query_occupancy_target: Optional[torch.Tensor] = None,
    query_interaction_target: Optional[torch.Tensor] = None,
    query_family_target: Optional[torch.Tensor] = None,
    query_family_mask: Optional[torch.Tensor] = None,
    query_mask: Optional[torch.Tensor] = None,
    query_direction_target: Optional[torch.Tensor] = None,
    query_direction_mask: Optional[torch.Tensor] = None,
    query_geometry_target: Optional[torch.Tensor] = None,
    query_geometry_mask: Optional[torch.Tensor] = None,
    query_xp_utility_target: Optional[torch.Tensor] = None,
    query_xp_utility_mask: Optional[torch.Tensor] = None,
    state_satisfaction_target: Optional[torch.Tensor] = None,
    state_satisfaction_mask: Optional[torch.Tensor] = None,
    state_interaction_target: Optional[torch.Tensor] = None,
    state_interaction_mask: Optional[torch.Tensor] = None,
    state_blocked_target: Optional[torch.Tensor] = None,
    state_blocked_mask: Optional[torch.Tensor] = None,
    state_score_delta_target: Optional[torch.Tensor] = None,
    state_score_delta_mask: Optional[torch.Tensor] = None,
    loss_weights: Optional[Mapping[str, float]] = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute mask-aware Stage 1 losses for the shared output contract."""

    weights = dict(DEFAULT_STAGE1_LOSS_WEIGHTS)
    if loss_weights is not None:
        unknown = set(loss_weights) - set(weights)
        if unknown:
            raise ValueError(f"unknown Stage 1 loss weights: {sorted(unknown)}")
        weights.update({name: float(value) for name, value in loss_weights.items()})
    if any(not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("Stage 1 loss weights must be finite and non-negative")

    hotspot_logits = output["hotspot_logits"]
    valid_mask = (
        torch.ones_like(hotspot_logits, dtype=torch.bool)
        if mask is None
        else mask.bool()
    )
    atom_weights = None
    if annotation_confidence is not None:
        atom_weights = torch.where(
            hotspot_target > 0,
            annotation_confidence.clamp_min(0.05),
            torch.ones_like(annotation_confidence),
        )
    hotspot_loss = _weighted_masked_mean(
        nn.functional.binary_cross_entropy_with_logits(
            hotspot_logits,
            hotspot_target.float(),
            reduction="none",
        ),
        valid_mask,
        atom_weights,
    )
    intensity_loss = _weighted_masked_mean(
        nn.functional.mse_loss(
            output["intensity"], intensity_target.float(), reduction="none"
        ),
        valid_mask,
        atom_weights,
    )
    total = (
        weights["hotspot"] * hotspot_loss
        + weights["intensity"] * intensity_loss
    )
    components: dict[str, torch.Tensor] = {
        "hotspot": hotspot_loss,
        "intensity": intensity_loss,
    }
    if interaction_target is not None:
        interaction_values = nn.functional.binary_cross_entropy_with_logits(
                output["interaction_logits"],
                interaction_target.float(),
                reduction="none",
        )
        if atom_weights is not None:
            interaction_values = interaction_values * atom_weights.unsqueeze(-1)
        interaction_loss = _masked_mean(interaction_values.mean(dim=-1), valid_mask)
        total = total + weights["interaction"] * interaction_loss
        components["interaction"] = interaction_loss
    if query_occupancy_target is not None:
        occupancy_bce = nn.functional.binary_cross_entropy_with_logits(
            output["query_occupancy_logits"],
            query_occupancy_target.float(),
            reduction="none",
        )
        probability = output["query_occupancy_logits"].sigmoid()
        focal_factor = torch.where(
            query_occupancy_target > 0.5,
            (1.0 - probability).square(),
            probability.square(),
        )
        query_occupancy_loss = _masked_mean(occupancy_bce * focal_factor, query_mask)
        query_anchor_loss = _masked_mean(
            nn.functional.binary_cross_entropy_with_logits(
                output["query_anchor_logits"],
                query_occupancy_target.float(),
                reduction="none",
            ),
            query_mask,
        )
        total = (
            total
            + weights["query_occupancy"] * query_occupancy_loss
            + weights["query_anchor"] * query_anchor_loss
        )
        components["query_occupancy"] = query_occupancy_loss
        components["query_anchor"] = query_anchor_loss
    if query_interaction_target is not None:
        query_interaction_loss = _masked_mean(
            nn.functional.binary_cross_entropy_with_logits(
                output["query_interaction_logits"],
                query_interaction_target.float(),
                reduction="none",
            ).mean(dim=-1),
            query_mask,
        )
        total = total + weights["query_interaction"] * query_interaction_loss
        components["query_interaction"] = query_interaction_loss
    if query_family_target is not None:
        query_family_loss = _masked_mean(
            nn.functional.binary_cross_entropy_with_logits(
                output["query_family_logits"],
                query_family_target.float(),
                reduction="none",
            ).mean(dim=-1),
            _combined_mask(
                query_family_target[..., 0], query_mask, query_family_mask
            ),
        )
        total = total + weights["query_family"] * query_family_loss
        components["query_family"] = query_family_loss
    if query_direction_target is not None:
        target_norm = torch.linalg.vector_norm(query_direction_target, dim=-1)
        direction_mask = _combined_mask(
            target_norm, query_mask, query_direction_mask, target_norm > 1e-8
        )
        normalized_target = torch.nn.functional.normalize(
            query_direction_target.float(), dim=-1, eps=1e-8
        )
        normalized_prediction = torch.nn.functional.normalize(
            output["query_direction"].float(), dim=-1, eps=1e-8
        )
        direction_values = 1.0 - (
            normalized_prediction * normalized_target
        ).sum(dim=-1).clamp(-1.0, 1.0)
        direction_loss = _masked_mean(direction_values, direction_mask)
        total = total + weights["query_direction"] * direction_loss
        components["query_direction"] = direction_loss
    if query_geometry_target is not None:
        geometry_values = nn.functional.smooth_l1_loss(
            output["query_geometry"],
            query_geometry_target.float(),
            reduction="none",
        )
        geometry_mask = torch.ones_like(geometry_values, dtype=torch.bool)
        if query_mask is not None:
            geometry_mask &= query_mask.bool().unsqueeze(-1)
        if query_geometry_mask is not None:
            supplied_geometry_mask = query_geometry_mask.bool()
            if supplied_geometry_mask.ndim == geometry_values.ndim - 1:
                supplied_geometry_mask = supplied_geometry_mask.unsqueeze(-1)
            geometry_mask &= supplied_geometry_mask
        geometry_loss = _masked_mean(geometry_values, geometry_mask)
        total = total + weights["query_geometry"] * geometry_loss
        components["query_geometry"] = geometry_loss
    if query_xp_utility_target is not None:
        utility_mask = _combined_mask(
            query_xp_utility_target, query_mask, query_xp_utility_mask
        )
        utility_loss = _masked_mean(
            _gaussian_nll(
                output["query_xp_utility_mean"],
                output["query_xp_utility_logvar"],
                query_xp_utility_target,
            ),
            utility_mask,
        )
        total = total + weights["query_xp_utility"] * utility_loss
        components["query_xp_utility"] = utility_loss
    if state_satisfaction_target is not None:
        satisfaction_loss = _masked_mean(
            nn.functional.binary_cross_entropy_with_logits(
                output["state_satisfaction_logits"],
                state_satisfaction_target.float(),
                reduction="none",
            ),
            _combined_mask(
                state_satisfaction_target, query_mask, state_satisfaction_mask
            ),
        )
        total = total + weights["state_satisfaction"] * satisfaction_loss
        components["state_satisfaction"] = satisfaction_loss
    if state_interaction_target is not None:
        state_interaction_loss = _masked_mean(
            nn.functional.binary_cross_entropy_with_logits(
                output["state_interaction_logits"],
                state_interaction_target.float(),
                reduction="none",
            ).mean(dim=-1),
            _combined_mask(
                state_interaction_target[..., 0], query_mask, state_interaction_mask
            ),
        )
        total = total + weights["state_interaction"] * state_interaction_loss
        components["state_interaction"] = state_interaction_loss
    if state_blocked_target is not None:
        blocked_loss = _masked_mean(
            nn.functional.binary_cross_entropy_with_logits(
                output["state_blocked_logits"],
                state_blocked_target.float(),
                reduction="none",
            ),
            _combined_mask(state_blocked_target, query_mask, state_blocked_mask),
        )
        total = total + weights["state_blocked"] * blocked_loss
        components["state_blocked"] = blocked_loss
    if state_score_delta_target is not None:
        score_mask = _combined_mask(
            state_score_delta_target, query_mask, state_score_delta_mask
        )
        score_loss = _masked_mean(
            _gaussian_nll(
                output["state_score_delta_mean"],
                output["state_score_delta_logvar"],
                state_score_delta_target,
            ),
            score_mask,
        )
        total = total + weights["state_score_delta"] * score_loss
        components["state_score_delta"] = score_loss
    return total, components


class MoLegoTrainer:
    """
    MoLego 分阶段训练管理器。

    Stage 1: Interaction Foundation Model
        - Pocket Encoder
        - Interaction Field Analyzer
        - Hotspot Detector

    Stage 2: Autoregressive Molecular Planner
        - AR Planner
        - Chemical Action Predictor
        - Fragment Generator

    Stage 3: Diffusion Refiner + Joint Finetune
        - Diffusion Refiner
        - Geometric Denoiser
        - 轻量联合优化
    """

    def __init__(
        self,
        world_model: nn.Module,
        planner: nn.Module,
        refiner: nn.Module,
        constraint_engine: nn.Module,
        scoring_system: nn.Module,
        affinity_predictor: nn.Module,
        device: str = "cuda",
        learning_rate: float = 1e-4,
        output_dir: str = "./checkpoints",
        use_wandb: bool = False,
        wandb_project: str = "molego",
        grad_clip_norm: float = 1.0,
        use_amp: bool = False,
        warmup_ratio: float = 0.05,
        early_stopping_patience: int = 5,
        weight_decay: float = 0.01,
        amp_dtype: torch.dtype = torch.float16,
        stage1_loss_weights: Optional[Mapping[str, float]] = None,
    ):
        self.world_model = world_model.to(device)
        # Stage-wise training must not occupy accelerator memory with frozen,
        # inactive stages. Move each later module only when its stage starts.
        self.planner = planner
        self.refiner = refiner
        self.constraint_engine = constraint_engine
        self.scoring_system = scoring_system
        self.affinity_predictor = affinity_predictor
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_wandb = use_wandb and _HAS_WANDB
        self.wandb_project = wandb_project
        self.grad_clip_norm = grad_clip_norm
        self.use_amp = use_amp
        if amp_dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError("amp_dtype must be torch.float16 or torch.bfloat16")
        self.amp_dtype = amp_dtype
        self.warmup_ratio = warmup_ratio
        self.early_stopping_patience = early_stopping_patience
        self.weight_decay = weight_decay
        self.stage1_loss_weights = dict(DEFAULT_STAGE1_LOSS_WEIGHTS)
        if stage1_loss_weights is not None:
            unknown = set(stage1_loss_weights) - set(self.stage1_loss_weights)
            if unknown:
                raise ValueError(
                    f"unknown Stage 1 loss weights: {sorted(unknown)}"
                )
            self.stage1_loss_weights.update(
                {name: float(value) for name, value in stage1_loss_weights.items()}
            )
        if any(
            not math.isfinite(value) or value < 0
            for value in self.stage1_loss_weights.values()
        ):
            raise ValueError("Stage 1 loss weights must be finite and non-negative")

    def train_stage1(
        self,
        dataloader: DataLoader,
        epochs: int = 50,
        lr: float = 1e-4,
        val_dataloader: Optional[DataLoader] = None,
    ) -> dict:
        """
        Stage 1: 训练 Interaction Foundation Model。

        损失项:
        - hotspot CE: 热点检测交叉熵
        - intensity MSE: 相互作用强度回归
        - interaction_field MSE: 相互作用场特征回归
        - interaction_type CE: 相互作用类型分类（7类）
        - hbond CE: H-bond 供体/受体分类
        - geometry_feasibility BCE: 几何可行性
        - matching_score MSE: 交互匹配得分回归
        """
        optimizer = torch.optim.AdamW(
            list(self.world_model.parameters()),
            lr=lr, weight_decay=self.weight_decay,
        )
        total_steps = max(1, epochs * len(dataloader))
        warmup_steps = max(1, int(total_steps * self.warmup_ratio))

        def lr_multiplier(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
        scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype == torch.float16
        )
        early_stop = EarlyStopping(patience=self.early_stopping_patience)
        best_state = None

        if self.use_wandb:
            wandb.init(project=self.wandb_project, name="stage1", reinit=True)

        losses = []
        validation_losses: list[float] = []
        self._stage1_supervision_capabilities = {
            "interaction_family": False,
            "interaction_direction": False,
            "interaction_geometry": False,
            "xp_local_utility": False,
            "fragment_state": False,
            "fragment_score_delta": False,
        }
        global_step = 0
        for epoch in range(epochs):
            epoch_loss = 0.0
            loss_components = {
                "hotspot": 0.0, "intensity": 0.0, "interaction": 0.0, "field": 0.0,
                "hbond": 0.0, "geometry": 0.0, "matching": 0.0,
            }
            self.world_model.train()
            for batch in dataloader:
                optimizer.zero_grad()
                capability_fields = {
                    "interaction_family": "query_family_mask",
                    "interaction_direction": "query_direction_mask",
                    "interaction_geometry": "query_geometry_mask",
                    "xp_local_utility": "query_xp_utility_mask",
                    "fragment_state": "ligand_feature_available",
                    "fragment_score_delta": "state_score_delta_mask",
                }
                for capability, field_name in capability_fields.items():
                    value = batch.get(field_name)
                    if isinstance(value, torch.Tensor) and bool(value.any()):
                        self._stage1_supervision_capabilities[capability] = True

                atom_types = batch["atom_types"].to(self.device)
                coords = batch["coords"].to(self.device)
                features = batch["features"].to(self.device)
                mask = batch.get("mask")
                if mask is not None:
                    mask = mask.to(self.device)

                with torch.autocast(
                    "cuda", enabled=self.use_amp, dtype=self.amp_dtype
                ):
                    query_coords = batch.get("query_coords")
                    query_features = batch.get("query_features")
                    query_mask = batch.get("query_mask")
                    ligand_coords = batch.get("ligand_coords")
                    ligand_features = batch.get("ligand_features")
                    ligand_mask = batch.get("ligand_mask")
                    output = self.world_model(
                        atom_types,
                        coords,
                        features,
                        mask,
                        query_coords=query_coords.to(self.device) if query_coords is not None else None,
                        query_features=query_features.to(self.device) if query_features is not None else None,
                        query_mask=query_mask.to(self.device) if query_mask is not None else None,
                        ligand_coords=ligand_coords.to(self.device) if ligand_coords is not None else None,
                        ligand_features=ligand_features.to(self.device) if ligand_features is not None else None,
                        ligand_mask=ligand_mask.to(self.device) if ligand_mask is not None else None,
                    )

                    # 1. 热点检测 CE
                    interaction_target = batch.get("interaction_type_labels")
                    if interaction_target is None:
                        interaction_target = batch.get("interaction_labels")
                    if interaction_target is not None:
                        interaction_target = interaction_target.to(self.device)
                    query_interaction_target = (
                        batch["query_interaction_labels"].to(self.device)
                        if "query_interaction_labels" in batch
                        else None
                    )
                    has_state_output = "state_satisfaction_logits" in output
                    loss, core_components = compute_stage1_loss(
                        output,
                        batch["hotspot_labels"].to(self.device),
                        batch["intensity_labels"].to(self.device),
                        interaction_target=interaction_target,
                        mask=mask,
                        annotation_confidence=(
                            batch["annotation_confidence"].to(self.device)
                            if "annotation_confidence" in batch
                            else None
                        ),
                        query_occupancy_target=(
                            batch["query_occupancy_labels"].to(self.device)
                            if "query_occupancy_labels" in batch
                            else None
                        ),
                        query_interaction_target=query_interaction_target,
                        query_family_target=(
                            batch["query_family_labels"].to(self.device)
                            if "query_family_labels" in batch
                            else None
                        ),
                        query_family_mask=(
                            batch["query_family_mask"].to(self.device)
                            if "query_family_mask" in batch
                            else None
                        ),
                        query_mask=(
                            batch["query_mask"].to(self.device)
                            if "query_mask" in batch
                            else None
                        ),
                        query_direction_target=(
                            batch["query_direction_labels"].to(self.device)
                            if "query_direction_labels" in batch
                            else None
                        ),
                        query_direction_mask=(
                            batch["query_direction_mask"].to(self.device)
                            if "query_direction_mask" in batch
                            else None
                        ),
                        query_geometry_target=(
                            batch["query_geometry_labels"].to(self.device)
                            if "query_geometry_labels" in batch
                            else None
                        ),
                        query_geometry_mask=(
                            batch["query_geometry_mask"].to(self.device)
                            if "query_geometry_mask" in batch
                            else None
                        ),
                        query_xp_utility_target=(
                            batch["query_xp_utility_labels"].to(self.device)
                            if "query_xp_utility_labels" in batch
                            else None
                        ),
                        query_xp_utility_mask=(
                            batch["query_xp_utility_mask"].to(self.device)
                            if "query_xp_utility_mask" in batch
                            else None
                        ),
                        state_satisfaction_target=(
                            batch["state_satisfaction_labels"].to(self.device)
                            if has_state_output and "state_satisfaction_labels" in batch
                            else (
                                (query_interaction_target.amax(dim=-1) > 0).float()
                                if has_state_output and query_interaction_target is not None
                                else None
                            )
                        ),
                        state_satisfaction_mask=(
                            _state_supervision_mask(
                                batch,
                                "state_satisfaction_mask",
                                self.device,
                                enabled=has_state_output,
                            )
                        ),
                        state_interaction_target=(
                            batch["state_interaction_labels"].to(self.device)
                            if has_state_output and "state_interaction_labels" in batch
                            else (query_interaction_target if has_state_output else None)
                        ),
                        state_interaction_mask=(
                            _state_supervision_mask(
                                batch,
                                "state_interaction_mask",
                                self.device,
                                enabled=has_state_output,
                            )
                        ),
                        state_blocked_target=(
                            batch["state_blocked_labels"].to(self.device)
                            if has_state_output and "state_blocked_labels" in batch
                            else None
                        ),
                        state_blocked_mask=(
                            _state_supervision_mask(
                                batch,
                                "state_blocked_mask",
                                self.device,
                                enabled=has_state_output,
                            )
                        ),
                        state_score_delta_target=(
                            batch["state_score_delta_labels"].to(self.device)
                            if has_state_output and "state_score_delta_labels" in batch
                            else None
                        ),
                        state_score_delta_mask=(
                            _state_supervision_mask(
                                batch,
                                "state_score_delta_mask",
                                self.device,
                                enabled=has_state_output,
                            )
                        ),
                        loss_weights=self.stage1_loss_weights,
                    )
                    for name, value in core_components.items():
                        loss_components[name] = loss_components.get(name, 0.0) + value.item()

                    # 2. 强度 MSE

                    # 3. 相互作用场特征 MSE
                    if "interaction_field_target" in batch:
                        field_target = batch["interaction_field_target"].to(self.device)
                        field_loss = nn.functional.mse_loss(
                            output["interaction_field"], field_target,
                        )
                        loss = loss + 0.3 * field_loss
                        loss_components["field"] += field_loss.item()

                    # 4. 相互作用类型 CE
                    # 5. H-bond 供体/受体 CE
                    if "hbond_labels" in batch:
                        hbond_target = batch["hbond_labels"].to(self.device)
                        hbond_loss = nn.functional.cross_entropy(
                            output["hbond_logits"].view(-1, 3),
                            hbond_target.view(-1),
                        )
                        loss = loss + 0.2 * hbond_loss
                        loss_components["hbond"] += hbond_loss.item()

                    # 6. 几何可行性 BCE
                    if "geometry_feasibility" in batch:
                        geom_target = batch["geometry_feasibility"].float().to(self.device)
                        geom_pred = output["hotspot_logits"].mean(dim=-1).sigmoid()
                        if geom_pred.shape == geom_target.shape:
                            geom_loss = nn.functional.binary_cross_entropy(geom_pred, geom_target)
                            loss = loss + 0.1 * geom_loss
                            loss_components["geometry"] += geom_loss.item()

                    # 7. 交互匹配得分 MSE
                    if "matching_scores" in batch:
                        match_target = batch["matching_scores"].to(self.device)
                        match_pred = output["intensity"]
                        if match_pred.shape == match_target.shape:
                            match_loss = nn.functional.mse_loss(match_pred, match_target)
                            loss = loss + 0.2 * match_loss
                            loss_components["matching"] += match_loss.item()

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                global_step += 1
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            n_batches = max(1, len(dataloader))
            component_str = " | ".join(f"{k}={v/n_batches:.4f}" for k, v in loss_components.items())
            print(f"Stage 1 Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f} [{component_str}]")

            # Validation
            val_loss = None
            if val_dataloader is not None:
                val_loss = self._eval_stage1(val_dataloader)
                validation_losses.append(val_loss)
                print(f"  val_loss={val_loss:.4f}")
                previous_best = early_stop.best_loss
                should_stop = early_stop.step(val_loss)
                improved = previous_best is None or val_loss < previous_best - early_stop.min_delta
                if improved:
                    best_state = copy.deepcopy(self.world_model.state_dict())
                    self._save_stage1_checkpoint(
                        "best", epoch, optimizer, {"val_loss": val_loss}
                    )
                if should_stop:
                    print(f"Early stopping at epoch {epoch+1}")
                    if best_state is not None:
                        self.world_model.load_state_dict(best_state)
                    break
            elif best_state is None or avg_loss <= min(losses):
                best_state = copy.deepcopy(self.world_model.state_dict())

            if self.use_wandb:
                log_dict = {
                    "stage1/loss": avg_loss,
                    "stage1/lr": optimizer.param_groups[0]["lr"],
                    **{f"stage1/{k}": v / n_batches for k, v in loss_components.items()},
                }
                if val_loss is not None:
                    log_dict["stage1/val_loss"] = val_loss
                wandb.log(log_dict, step=epoch)

        self._save_stage1_checkpoint(
            "last", epoch, optimizer, {"train_loss": losses[-1]}
        )
        if val_dataloader is None:
            self._save_stage1_checkpoint(
                "best", epoch, optimizer, {"train_loss": min(losses)}
            )
        if self.use_wandb:
            wandb.finish()
        return {"losses": losses, "validation_losses": validation_losses}

    @torch.no_grad()
    def _eval_stage1(self, dataloader: DataLoader) -> float:
        """Stage 1 验证集评估。"""
        self.world_model.eval()
        total_loss = 0.0
        for batch in dataloader:
            atom_types = batch["atom_types"].to(self.device)
            coords = batch["coords"].to(self.device)
            features = batch["features"].to(self.device)
            mask = batch.get("mask")
            if mask is not None:
                mask = mask.to(self.device)

            with torch.autocast(
                "cuda", enabled=self.use_amp, dtype=self.amp_dtype
            ):
                output = self.world_model(
                    atom_types,
                    coords,
                    features,
                    mask,
                    query_coords=(batch["query_coords"].to(self.device) if "query_coords" in batch else None),
                    query_features=(batch["query_features"].to(self.device) if "query_features" in batch else None),
                    query_mask=(batch["query_mask"].to(self.device) if "query_mask" in batch else None),
                    ligand_coords=(batch["ligand_coords"].to(self.device) if "ligand_coords" in batch else None),
                    ligand_features=(batch["ligand_features"].to(self.device) if "ligand_features" in batch else None),
                    ligand_mask=(batch["ligand_mask"].to(self.device) if "ligand_mask" in batch else None),
                )

                interaction_target = batch.get("interaction_type_labels")
                if interaction_target is None:
                    interaction_target = batch.get("interaction_labels")
                if interaction_target is not None:
                    interaction_target = interaction_target.to(self.device)
                query_interaction_target = (
                    batch["query_interaction_labels"].to(self.device)
                    if "query_interaction_labels" in batch
                    else None
                )
                has_state_output = "state_satisfaction_logits" in output
                loss, _ = compute_stage1_loss(
                    output,
                    batch["hotspot_labels"].to(self.device),
                    batch["intensity_labels"].to(self.device),
                    interaction_target=interaction_target,
                    mask=mask,
                    annotation_confidence=(
                        batch["annotation_confidence"].to(self.device)
                        if "annotation_confidence" in batch
                        else None
                    ),
                    query_occupancy_target=(
                        batch["query_occupancy_labels"].to(self.device)
                        if "query_occupancy_labels" in batch
                        else None
                    ),
                    query_interaction_target=query_interaction_target,
                    query_family_target=(
                        batch["query_family_labels"].to(self.device)
                        if "query_family_labels" in batch
                        else None
                    ),
                    query_family_mask=(
                        batch["query_family_mask"].to(self.device)
                        if "query_family_mask" in batch
                        else None
                    ),
                    query_mask=(
                        batch["query_mask"].to(self.device)
                        if "query_mask" in batch
                        else None
                    ),
                    query_direction_target=(
                        batch["query_direction_labels"].to(self.device)
                        if "query_direction_labels" in batch
                        else None
                    ),
                    query_direction_mask=(
                        batch["query_direction_mask"].to(self.device)
                        if "query_direction_mask" in batch
                        else None
                    ),
                    query_geometry_target=(
                        batch["query_geometry_labels"].to(self.device)
                        if "query_geometry_labels" in batch
                        else None
                    ),
                    query_geometry_mask=(
                        batch["query_geometry_mask"].to(self.device)
                        if "query_geometry_mask" in batch
                        else None
                    ),
                    query_xp_utility_target=(
                        batch["query_xp_utility_labels"].to(self.device)
                        if "query_xp_utility_labels" in batch
                        else None
                    ),
                    query_xp_utility_mask=(
                        batch["query_xp_utility_mask"].to(self.device)
                        if "query_xp_utility_mask" in batch
                        else None
                    ),
                    state_satisfaction_target=(
                        batch["state_satisfaction_labels"].to(self.device)
                        if has_state_output and "state_satisfaction_labels" in batch
                        else (
                            (query_interaction_target.amax(dim=-1) > 0).float()
                            if has_state_output and query_interaction_target is not None
                            else None
                        )
                    ),
                    state_satisfaction_mask=(
                        _state_supervision_mask(
                            batch,
                            "state_satisfaction_mask",
                            self.device,
                            enabled=has_state_output,
                        )
                    ),
                    state_interaction_target=(
                        batch["state_interaction_labels"].to(self.device)
                        if has_state_output and "state_interaction_labels" in batch
                        else (query_interaction_target if has_state_output else None)
                    ),
                    state_interaction_mask=(
                        _state_supervision_mask(
                            batch,
                            "state_interaction_mask",
                            self.device,
                            enabled=has_state_output,
                        )
                    ),
                    state_blocked_target=(
                        batch["state_blocked_labels"].to(self.device)
                        if has_state_output and "state_blocked_labels" in batch
                        else None
                    ),
                    state_blocked_mask=(
                        _state_supervision_mask(
                            batch,
                            "state_blocked_mask",
                            self.device,
                            enabled=has_state_output,
                        )
                    ),
                    state_score_delta_target=(
                        batch["state_score_delta_labels"].to(self.device)
                        if has_state_output and "state_score_delta_labels" in batch
                        else None
                    ),
                    state_score_delta_mask=(
                        _state_supervision_mask(
                            batch,
                            "state_score_delta_mask",
                            self.device,
                            enabled=has_state_output,
                        )
                    ),
                    loss_weights=self.stage1_loss_weights,
                )
            total_loss += loss.item()

        self.world_model.train()
        return total_loss / max(1, len(dataloader))

    def train_stage2(
        self,
        dataloader: DataLoader,
        epochs: int = 30,
        lr: float = 5e-5,
        kl_weight: float = 0.01,
    ) -> dict:
        """
        Stage 2: 训练 Autoregressive Molecular Planner。
        Teacher forcing 方式训练。

        损失项:
        - action CE: 化学操作分类
        - fragment CE: 碎片分类
        - geometry MSE: 坐标预测回归
        - torsion MSE: 扭转角预测回归
        - energy MSE: 构象/应变能回归
        - interaction_improvement MSE: 交互改善得分回归
        - attachment_site CE: 附着点分类
        - bond_type CE: 键型分类
        - KL divergence: VAE 正则化
        """
        self.planner = self.planner.to(self.device)

        # 冻结世界模型
        for p in self.world_model.parameters():
            p.requires_grad = False

        # 收集 planner 子模块中需要优化的参数
        planner_params = list(self.planner.parameters())

        optimizer = torch.optim.AdamW(
            planner_params,
            lr=lr, weight_decay=0.01,
        )
        total_steps = epochs * len(dataloader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)
        scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype == torch.float16
        )

        if self.use_wandb:
            wandb.init(project=self.wandb_project, name="stage2", reinit=True)

        losses = []
        global_step = 0
        for epoch in range(epochs):
            epoch_loss = 0.0
            loss_components = {
                "action": 0.0, "fragment": 0.0, "geometry": 0.0,
                "torsion": 0.0, "energy": 0.0, "interaction": 0.0,
                "attachment": 0.0, "bond_type": 0.0, "kl": 0.0,
            }
            self.planner.train()
            for batch in dataloader:
                optimizer.zero_grad()

                # Warmup LR
                warmup_lr = _get_warmup_lr(lr, global_step, total_steps, self.warmup_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = warmup_lr

                # 世界模型前向（不计算梯度）
                with torch.no_grad():
                    wm_out = self.world_model(
                        batch["atom_types"].to(self.device),
                        batch["coords"].to(self.device),
                        batch["features"].to(self.device),
                        batch.get("mask", torch.ones(batch["atom_types"].shape[:2], dtype=torch.bool, device=self.device)).to(self.device) if "mask" in batch else None,
                    )

                memory = wm_out["node_features"]
                seq_tokens = batch["seq_tokens"].to(self.device)
                action_target = batch["action_labels"].to(self.device)
                fragment_target = batch["fragment_labels"].to(self.device)

                with torch.autocast(
                    "cuda", enabled=self.use_amp, dtype=self.amp_dtype
                ):
                    out = self.planner(
                        memory, seq_tokens,
                        batch["hotspot_type"].to(self.device),
                        batch["hotspot_intensity"].to(self.device),
                        batch["conf_energy"].to(self.device),
                        batch["interaction_score"].to(self.device),
                        batch["prev_actions"].to(self.device),
                    )

                    # 1. Teacher forcing 损失
                    action_loss = nn.functional.cross_entropy(
                        out["action_logits"].view(-1, out["action_logits"].shape[-1]),
                        action_target.view(-1),
                    )
                    fragment_loss = nn.functional.cross_entropy(
                        out["fragment_logits"].view(-1, out["fragment_logits"].shape[-1]),
                        fragment_target.view(-1),
                    )

                    loss = action_loss + fragment_loss
                    loss_components["action"] += action_loss.item()
                    loss_components["fragment"] += fragment_loss.item()

                    # 2-7. Conditional losses (unchanged logic)
                    if "geometry_target" in batch:
                        geom_target = batch["geometry_target"].to(self.device)
                        geom_pred = out.get("geometry_pred")
                        if geom_pred is not None and geom_pred.shape == geom_target.shape:
                            geom_loss = nn.functional.mse_loss(geom_pred, geom_target)
                            loss = loss + 0.5 * geom_loss
                            loss_components["geometry"] += geom_loss.item()

                    if "torsion_target" in batch:
                        torsion_target = batch["torsion_target"].to(self.device)
                        torsion_pred = out.get("torsion_pred")
                        if torsion_pred is not None and torsion_pred.shape == torsion_target.shape:
                            torsion_loss = nn.functional.mse_loss(torsion_pred, torsion_target)
                            loss = loss + 0.3 * torsion_loss
                            loss_components["torsion"] += torsion_loss.item()

                    if "energy_target" in batch:
                        energy_target = batch["energy_target"].to(self.device)
                        energy_pred = out.get("energy_pred")
                        if energy_pred is not None and energy_pred.shape == energy_target.shape:
                            energy_loss = nn.functional.mse_loss(energy_pred, energy_target)
                            loss = loss + 0.2 * energy_loss
                            loss_components["energy"] += energy_loss.item()

                    if "interaction_improvement_target" in batch:
                        ii_target = batch["interaction_improvement_target"].to(self.device)
                        ii_pred = out.get("interaction_improvement_pred")
                        if ii_pred is not None and ii_pred.shape == ii_target.shape:
                            ii_loss = nn.functional.mse_loss(ii_pred, ii_target)
                            loss = loss + 0.2 * ii_loss
                            loss_components["interaction"] += ii_loss.item()

                    if "attachment_site_labels" in batch:
                        as_target = batch["attachment_site_labels"].to(self.device)
                        as_pred = out.get("attachment_site_logits")
                        if as_pred is not None and as_pred.shape == as_target.shape:
                            as_loss = nn.functional.cross_entropy(
                                as_pred.view(-1, as_pred.shape[-1]), as_target.view(-1),
                            )
                            loss = loss + 0.3 * as_loss
                            loss_components["attachment"] += as_loss.item()

                    if "bond_type_labels" in batch:
                        bt_target = batch["bond_type_labels"].to(self.device)
                        bt_pred = out.get("bond_type_logits")
                        if bt_pred is not None and bt_pred.shape == bt_target.shape:
                            bt_loss = nn.functional.cross_entropy(
                                bt_pred.view(-1, bt_pred.shape[-1]), bt_target.view(-1),
                            )
                            loss = loss + 0.2 * bt_loss
                            loss_components["bond_type"] += bt_loss.item()

                    if "latent_mean" in out and "latent_logvar" in out:
                        kl_loss = -0.5 * torch.sum(
                            1 + out["latent_logvar"] - out["latent_mean"].pow(2) - out["latent_logvar"].exp()
                        ).mean()
                        loss = loss + kl_weight * kl_loss
                        loss_components["kl"] += kl_loss.item()

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.planner.parameters(), self.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                if global_step >= int(total_steps * self.warmup_ratio):
                    scheduler.step()
                global_step += 1
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            n_batches = max(1, len(dataloader))
            component_str = " | ".join(f"{k}={v/n_batches:.4f}" for k, v in loss_components.items())
            print(f"Stage 2 Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f} [{component_str}]")

            if self.use_wandb:
                wandb.log({
                    "stage2/loss": avg_loss,
                    **{f"stage2/{k}": v / n_batches for k, v in loss_components.items()},
                }, step=epoch)

        self._save_checkpoint("stage2", epoch)
        if self.use_wandb:
            wandb.finish()
        return {"losses": losses}

    def train_stage3(
        self,
        dataloader: DataLoader,
        epochs: int = 20,
        lr: float = 1e-5,
    ) -> dict:
        """
        Stage 3: 训练 Diffusion Refiner。

        损失项:
        - noise MSE: 噪声预测回归
        - torsion_correction MSE: 扭转角修正回归
        - coord_reconstruction MSE: 坐标重建回归
        """
        self.refiner = self.refiner.to(self.device)

        for p in self.world_model.parameters():
            p.requires_grad = False
        for p in self.planner.parameters():
            p.requires_grad = False

        optimizer = torch.optim.AdamW(
            list(self.refiner.parameters()),
            lr=lr, weight_decay=0.01,
        )
        scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype == torch.float16
        )

        if self.use_wandb:
            wandb.init(project=self.wandb_project, name="stage3", reinit=True)

        losses = []
        for epoch in range(epochs):
            epoch_loss = 0.0
            loss_components = {"noise": 0.0, "torsion": 0.0, "coord_recon": 0.0}
            self.refiner.train()
            for batch in dataloader:
                optimizer.zero_grad()

                features = batch["atom_features"].to(self.device)
                coords = batch["coords"].to(self.device)

                with torch.autocast(
                    "cuda", enabled=self.use_amp, dtype=self.amp_dtype
                ):
                    out = self.refiner(features, coords, use_full_diffusion=True)
                    loss = out["noise_loss"]
                    loss_components["noise"] += out["noise_loss"].item()

                    # 2. 扭转角修正 MSE
                    if "torsion_target" in batch and "torsion_corrections" in out:
                        torsion_target = batch["torsion_target"].to(self.device)
                        torsion_pred = out["torsion_corrections"]
                        if torsion_pred.shape == torsion_target.shape:
                            torsion_loss = nn.functional.mse_loss(torsion_pred, torsion_target)
                            loss = loss + 0.3 * torsion_loss
                            loss_components["torsion"] += torsion_loss.item()

                    # 3. 坐标重建 MSE
                    if "coord_target" in batch:
                        coord_target = batch["coord_target"].to(self.device)
                        coord_pred = out["refined_coords"]
                        if coord_pred.shape == coord_target.shape:
                            coord_loss = nn.functional.mse_loss(coord_pred, coord_target)
                            loss = loss + 0.5 * coord_loss
                            loss_components["coord_recon"] += coord_loss.item()

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.refiner.parameters(), self.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            n_batches = max(1, len(dataloader))
            component_str = " | ".join(f"{k}={v/n_batches:.4f}" for k, v in loss_components.items())
            print(f"Stage 3 Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f} [{component_str}]")

            if self.use_wandb:
                wandb.log({
                    "stage3/loss": avg_loss,
                    **{f"stage3/{k}": v / n_batches for k, v in loss_components.items()},
                }, step=epoch)

        self._save_checkpoint("stage3", epoch)
        if self.use_wandb:
            wandb.finish()
        return {"losses": losses}

    def train_joint_finetune(
        self,
        dataloader: DataLoader,
        epochs: int = 5,
        lr: float = 1e-6,
    ) -> dict:
        """
        联合微调阶段。
        解冻所有模块，以非常小的学习率联合优化所有阶段的损失。
        """
        self.planner = self.planner.to(self.device)
        self.refiner = self.refiner.to(self.device)

        # 解冻所有模块
        for p in self.world_model.parameters():
            p.requires_grad = True
        for p in self.planner.parameters():
            p.requires_grad = True
        for p in self.refiner.parameters():
            p.requires_grad = True

        all_params = (
            list(self.world_model.parameters())
            + list(self.planner.parameters())
            + list(self.refiner.parameters())
        )
        optimizer = torch.optim.AdamW(all_params, lr=lr, weight_decay=0.01)

        if self.use_wandb:
            wandb.init(project=self.wandb_project, name="joint_finetune", reinit=True)

        losses = []
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch in dataloader:
                optimizer.zero_grad()

                atom_types = batch["atom_types"].to(self.device)
                coords = batch["coords"].to(self.device)
                features = batch["features"].to(self.device)

                # Stage 1 losses (reduced weight)
                mask = batch.get("mask")
                if mask is not None:
                    mask = mask.to(self.device)
                wm_out = self.world_model(atom_types, coords, features, mask)
                s1_loss = torch.tensor(0.0, device=self.device)
                if "hotspot_labels" in batch:
                    interaction_target = batch.get("interaction_type_labels")
                    if interaction_target is None:
                        interaction_target = batch.get("interaction_labels")
                    if interaction_target is not None:
                        interaction_target = interaction_target.to(self.device)
                    core_loss, _ = compute_stage1_loss(
                        wm_out,
                        batch["hotspot_labels"].to(self.device),
                        batch["intensity_labels"].to(self.device),
                        interaction_target=interaction_target,
                        mask=mask,
                    )
                    s1_loss = s1_loss + 0.1 * core_loss

                # Stage 2 losses (reduced weight)
                s2_loss = torch.tensor(0.0, device=self.device)
                if "seq_tokens" in batch:
                    memory = wm_out["node_features"]
                    out = self.planner(
                        memory, batch["seq_tokens"].to(self.device),
                        batch["hotspot_type"].to(self.device),
                        batch["hotspot_intensity"].to(self.device),
                        batch["conf_energy"].to(self.device),
                        batch["interaction_score"].to(self.device),
                        batch["prev_actions"].to(self.device),
                    )
                    if "action_labels" in batch:
                        action_target = batch["action_labels"].to(self.device)
                        s2_loss = s2_loss + 0.1 * nn.functional.cross_entropy(
                            out["action_logits"].view(-1, out["action_logits"].shape[-1]),
                            action_target.view(-1),
                        )
                    if "fragment_labels" in batch:
                        fragment_target = batch["fragment_labels"].to(self.device)
                        s2_loss = s2_loss + 0.1 * nn.functional.cross_entropy(
                            out["fragment_logits"], fragment_target,
                        )

                # Stage 3 losses (reduced weight)
                s3_loss = torch.tensor(0.0, device=self.device)
                if "atom_features" in batch:
                    refiner_out = self.refiner(
                        batch["atom_features"].to(self.device), coords,
                        use_full_diffusion=True,
                    )
                    s3_loss = s3_loss + 0.05 * refiner_out["noise_loss"]

                loss = s1_loss + s2_loss + s3_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, self.grad_clip_norm)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            print(f"Joint Finetune Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")

            if self.use_wandb:
                wandb.log({"joint/loss": avg_loss}, step=epoch)

        self._save_checkpoint("joint_finetune", epoch)
        if self.use_wandb:
            wandb.finish()
        return {"losses": losses}

    def _save_checkpoint(self, stage: str, epoch: int) -> None:
        path = self.output_dir / f"{stage}_epoch{epoch}.pt"
        torch.save({
            "world_model": self.world_model.state_dict(),
            "planner": self.planner.state_dict(),
            "refiner": self.refiner.state_dict(),
        }, path)
        print(f"Checkpoint saved: {path}")

    def _save_stage1_checkpoint(
        self,
        name: str,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        metrics: dict[str, float],
    ) -> None:
        """Save only trained Stage 1 state plus its reproducibility contract."""

        from ..data.pocket_geometry import CAVITY_SCHEMA_VERSION

        path = self.output_dir / f"stage1_{name}.pt"
        torch.save(
            {
                "world_model": self.world_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "metrics": metrics,
                "schema_version": CAVITY_SCHEMA_VERSION,
                "supervision_capabilities": dict(
                    getattr(self, "_stage1_supervision_capabilities", {})
                ),
            },
            path,
        )
        print(f"Checkpoint saved: {path}")
