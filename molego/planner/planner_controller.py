"""
InteractionPlanningController: 相互作用规划控制器。
统一协调各规划模块，基于交互完成度隐空间动态调整规划策略。
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn


class InteractionCompletionEncoder(nn.Module):
    """相互作用完成度隐空间编码器。"""

    def __init__(self, hidden_dim: int = 512, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim + 8, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, latent_dim * 2),  # mean + logvar
        )
        self.latent_dim = latent_dim

    def forward(
        self,
        pocket_embedding: torch.Tensor,    # (B, H)
        interaction_stats: torch.Tensor,   # (B, 8)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([pocket_embedding, interaction_stats], dim=-1)
        params = self.encoder(x)
        mean, logvar = params.chunk(2, dim=-1)
        std = torch.exp(0.5 * logvar)
        z = mean + std * torch.randn_like(std)
        return z, mean, logvar

    @staticmethod
    def kl_loss(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """KL 散度损失: KL(q(z|x) || p(z))，标准正态先验。"""
        return -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=-1).mean()


class PlanningStrategyHead(nn.Module):
    """规划策略决策网络。"""

    def __init__(self, latent_dim: int = 128, num_strategies: int = 5):
        super().__init__()
        self.strategy_net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, num_strategies),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.strategy_net(z)


class InteractionPlanningController(nn.Module):
    """
    相互作用规划控制器。
    统一协调各规划模块，基于交互完成度隐空间动态调整规划策略。
    适配分阶段训练各阶段需求。
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        latent_dim: int = 128,
        num_strategies: int = 5,
    ):
        super().__init__()

        self.completion_encoder = InteractionCompletionEncoder(hidden_dim, latent_dim)
        self.strategy_head = PlanningStrategyHead(latent_dim, num_strategies)

        # 策略权重生成
        self.weight_generator = nn.Sequential(
            nn.Linear(latent_dim + num_strategies, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 6),  # 6 个评分维度的权重
            nn.Softmax(dim=-1),
        )

    def forward(
        self,
        pocket_embedding: torch.Tensor,
        interaction_stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            pocket_embedding: (B, H) 口袋嵌入
            interaction_stats: (B, 8) 交互统计 [h_bond, hydrophobic, pi, ionic,
                              coverage, hbond_div, conf_energy, strain]

        Returns:
            latent: (B, latent_dim) 交互完成度隐向量
            strategy_logits: (B, num_strategies) 策略选择
            scoring_weights: (B, 6) 评分维度权重
        """
        z, mean, logvar = self.completion_encoder(pocket_embedding, interaction_stats)
        strategy_logits = self.strategy_head(z)

        strategy_probs = torch.softmax(strategy_logits, dim=-1)
        weight_input = torch.cat([z, strategy_probs], dim=-1)
        scoring_weights = self.weight_generator(weight_input)

        return {
            "latent": z,
            "latent_mean": mean,
            "latent_logvar": logvar,
            "strategy_logits": strategy_logits,
            "scoring_weights": scoring_weights,
        }

    def get_scoring_weights(
        self,
        pocket_embedding: torch.Tensor,
        interaction_stats: torch.Tensor,
    ) -> torch.Tensor:
        """获取当前状态的评分权重。"""
        out = self.forward(pocket_embedding, interaction_stats)
        return out["scoring_weights"]
