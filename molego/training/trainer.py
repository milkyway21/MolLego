"""
训练流水线。
分三阶段模块化训练 + 轻量联合优化。
"""

from __future__ import annotations
from typing import Optional
from pathlib import Path
import logging
import copy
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
    ):
        self.world_model = world_model.to(device)
        self.planner = planner.to(device)
        self.refiner = refiner.to(device)
        self.constraint_engine = constraint_engine
        self.scoring_system = scoring_system.to(device)
        self.affinity_predictor = affinity_predictor.to(device)
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_wandb = use_wandb and _HAS_WANDB
        self.wandb_project = wandb_project
        self.grad_clip_norm = grad_clip_norm
        self.use_amp = use_amp
        self.warmup_ratio = warmup_ratio
        self.early_stopping_patience = early_stopping_patience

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
            lr=lr, weight_decay=0.01,
        )
        total_steps = epochs * len(dataloader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        early_stop = EarlyStopping(patience=self.early_stopping_patience)
        best_state = None

        if self.use_wandb:
            wandb.init(project=self.wandb_project, name="stage1", reinit=True)

        losses = []
        global_step = 0
        for epoch in range(epochs):
            epoch_loss = 0.0
            loss_components = {
                "hotspot": 0.0, "intensity": 0.0, "field": 0.0,
                "itype": 0.0, "hbond": 0.0, "geometry": 0.0, "matching": 0.0,
            }
            self.world_model.train()
            for batch in dataloader:
                optimizer.zero_grad()

                # Warmup LR
                warmup_lr = _get_warmup_lr(lr, global_step, total_steps, self.warmup_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = warmup_lr

                atom_types = batch["atom_types"].to(self.device)
                coords = batch["coords"].to(self.device)
                features = batch["features"].to(self.device)
                mask = batch.get("mask")
                if mask is not None:
                    mask = mask.to(self.device)

                with torch.autocast("cuda", enabled=self.use_amp):
                    output = self.world_model(atom_types, coords, features, mask)

                    # 1. 热点检测 CE
                    hotspot_target = batch["hotspot_labels"].to(self.device)
                    hotspot_loss = nn.functional.cross_entropy(
                        output["hotspot_scores"].view(-1, 4),
                        hotspot_target.view(-1),
                    )

                    # 2. 强度 MSE
                    intensity_target = batch["intensity_labels"].to(self.device)
                    intensity_loss = nn.functional.mse_loss(
                        output["intensity"], intensity_target,
                    )

                    loss = hotspot_loss + 0.5 * intensity_loss
                    loss_components["hotspot"] += hotspot_loss.item()
                    loss_components["intensity"] += intensity_loss.item()

                    # 3. 相互作用场特征 MSE
                    if "interaction_field_target" in batch:
                        field_target = batch["interaction_field_target"].to(self.device)
                        field_loss = nn.functional.mse_loss(
                            output["interaction_field"], field_target,
                        )
                        loss = loss + 0.3 * field_loss
                        loss_components["field"] += field_loss.item()

                    # 4. 相互作用类型 CE
                    if "interaction_type_labels" in batch:
                        itype_target = batch["interaction_type_labels"].to(self.device)
                        itype_loss = nn.functional.cross_entropy(
                            output["interaction_types"].view(-1, output["interaction_types"].shape[-1]),
                            itype_target.view(-1),
                        )
                        loss = loss + 0.3 * itype_loss
                        loss_components["itype"] += itype_loss.item()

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
                        geom_pred = output["hotspot_scores"].mean(dim=-1).sigmoid()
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
                if global_step >= int(total_steps * self.warmup_ratio):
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
                print(f"  val_loss={val_loss:.4f}")
                if early_stop.step(val_loss):
                    print(f"Early stopping at epoch {epoch+1}")
                    if best_state is not None:
                        self.world_model.load_state_dict(best_state)
                    break

            if val_loss is None or (epoch == 0 or val_loss < early_stop.best_loss):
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

        self._save_checkpoint("stage1", epoch)
        if self.use_wandb:
            wandb.finish()
        return {"losses": losses}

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

            output = self.world_model(atom_types, coords, features, mask)

            hotspot_target = batch["hotspot_labels"].to(self.device)
            loss = nn.functional.cross_entropy(
                output["hotspot_scores"].view(-1, 4),
                hotspot_target.view(-1),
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
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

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

                with torch.autocast("cuda", enabled=self.use_amp):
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
        for p in self.world_model.parameters():
            p.requires_grad = False
        for p in self.planner.parameters():
            p.requires_grad = False

        optimizer = torch.optim.AdamW(
            list(self.refiner.parameters()),
            lr=lr, weight_decay=0.01,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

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

                with torch.autocast("cuda", enabled=self.use_amp):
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
                wm_out = self.world_model(atom_types, coords, features)
                s1_loss = torch.tensor(0.0, device=self.device)
                if "hotspot_labels" in batch:
                    hotspot_target = batch["hotspot_labels"].to(self.device)
                    s1_loss = s1_loss + 0.1 * nn.functional.cross_entropy(
                        wm_out["hotspot_scores"].view(-1, 4),
                        hotspot_target.view(-1),
                    )
                if "intensity_labels" in batch:
                    intensity_target = batch["intensity_labels"].to(self.device)
                    s1_loss = s1_loss + 0.05 * nn.functional.mse_loss(
                        wm_out["intensity"], intensity_target,
                    )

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
