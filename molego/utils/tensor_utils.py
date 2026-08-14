"""张量工具函数。"""

from __future__ import annotations
import torch
import torch.nn.functional as F


def safe_log(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """安全取对数，避免 log(0)。"""
    return torch.log(x.clamp(min=eps))


def safe_softmax(logits: torch.Tensor, dim: int = -1, temperature: float = 1.0) -> torch.Tensor:
    """带温度的安全 softmax。"""
    scaled = logits / max(temperature, 1e-6)
    return F.softmax(scaled, dim=dim)


def top_p_filtering(
    logits: torch.Tensor,
    top_p: float = 0.9,
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """Top-p (nucleus) 过滤。将低于累积概率阈值的 token logits 设为 -inf。

    Args:
        logits: (..., vocab_size) 未归一化 logits
        top_p: 累积概率阈值
        min_tokens_to_keep: 最少保留的 token 数

    Returns:
        过滤后的 logits
    """
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # 移除累积概率超过阈值的 token
    sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
    sorted_mask[..., :min_tokens_to_keep] = False

    # 将被过滤的 token 设为 -inf
    sorted_logits[sorted_mask] = float("-inf")

    # 恢复原始顺序
    return sorted_logits.scatter(-1, sorted_indices, sorted_logits)


def top_k_filtering(
    logits: torch.Tensor,
    top_k: int = 50,
) -> torch.Tensor:
    """Top-k 过滤。只保留概率最高的 k 个 token。

    Args:
        logits: (..., vocab_size) 未归一化 logits
        top_k: 保留的 token 数

    Returns:
        过滤后的 logits
    """
    top_k = min(top_k, logits.size(-1))
    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    logits[indices_to_remove] = float("-inf")
    return logits


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """带掩码的均值计算。

    Args:
        tensor: 输入张量
        mask: bool 掩码 (True = 有效)
        dim: 聚合维度

    Returns:
        掩码均值
    """
    masked = tensor * mask.float()
    denom = mask.float().sum(dim=dim, keepdim=True).clamp(min=1.0)
    return masked.sum(dim=dim, keepdim=True) / denom


def masked_max(tensor: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """带掩码的最大值计算。"""
    fill_value = torch.finfo(tensor.dtype).min
    masked = tensor.masked_fill(~mask, fill_value)
    return masked.max(dim=dim, keepdim=True).values


def batched_index_select(
    input_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
) -> torch.Tensor:
    """批量索引选择，支持任意维度。

    Args:
        input_tensor: (B, N, ...) 输入张量
        dim: 选择维度
        index: (B, K) 索引

    Returns:
        (B, K, ...) 选择后的张量
    """
    if dim == 1 or dim == -2:
        return input_tensor.gather(
            dim, index.unsqueeze(-1).expand(-1, -1, input_tensor.shape[-1])
        )
    views = [input_tensor.shape[0]] + [1] * (dim - 1) + [-1] + [1] * (input_tensor.dim() - dim - 1)
    expand = list(input_tensor.shape)
    expand[dim] = -1
    index_expanded = index.view(views).expand(expand)
    return input_tensor.gather(dim, index_expanded)


def scatter_mean(
    src: torch.Tensor,
    index: torch.Tensor,
    dim_size: int,
    dim: int = 0,
) -> torch.Tensor:
    """Scatter mean 聚合。

    Args:
        src: 源张量
        index: 目标索引
        dim_size: 输出大小
        dim: 聚合维度

    Returns:
        聚合后的张量
    """
    if dim < 0:
        dim += src.dim()
    if dim != 0:
        moved = src.movedim(dim, 0)
        reduced = scatter_mean(moved, index, dim_size, dim=0)
        return reduced.movedim(0, dim)

    out = src.new_zeros((dim_size, *src.shape[1:]))
    count = src.new_zeros(dim_size)
    out.index_add_(0, index, src)
    count.index_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    count_shape = (dim_size,) + (1,) * (src.dim() - 1)
    return out / count.clamp(min=1).view(count_shape)
