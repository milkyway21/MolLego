"""SE(3) 几何工具函数。"""

from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def compute_bond_length(coords: torch.Tensor, idx1: int, idx2: int) -> float:
    """计算两个原子之间的键长。"""
    return (coords[idx1] - coords[idx2]).norm().item()


def compute_bond_angle(
    coords: torch.Tensor,
    idx_a: int,
    idx_center: int,
    idx_b: int,
) -> float:
    """计算键角 a-center-b（返回角度，单位：度）。"""
    v1 = coords[idx_a] - coords[idx_center]
    v2 = coords[idx_b] - coords[idx_center]
    cos_angle = torch.dot(v1, v2) / (v1.norm() * v2.norm() + 1e-8)
    return torch.acos(cos_angle.clamp(-1, 1)).item() * 180.0 / math.pi


def compute_dihedral_angle(
    coords: torch.Tensor,
    idx_a: int,
    idx_b: int,
    idx_c: int,
    idx_d: int,
) -> float:
    """计算二面角 a-b-c-d（返回角度，单位：度）。"""
    b1 = coords[idx_b] - coords[idx_a]
    b2 = coords[idx_c] - coords[idx_b]
    b3 = coords[idx_d] - coords[idx_c]

    n1 = torch.cross(b1, b2, dim=0)
    n2 = torch.cross(b2, b3, dim=0)
    b2_norm = b2 / (b2.norm() + 1e-8)

    m1 = torch.cross(n1, b2_norm, dim=0)
    x = torch.dot(m1, n2)
    y = torch.dot(n1, n2)
    return torch.atan2(x, y).item() * 180.0 / math.pi


def compute_pairwise_distances(coords: torch.Tensor) -> torch.Tensor:
    """计算所有原子对之间的距离矩阵。

    Args:
        coords: (N, 3) 原子坐标

    Returns:
        (N, N) 距离矩阵
    """
    diff = coords.unsqueeze(1) - coords.unsqueeze(0)  # (N, N, 3)
    return diff.norm(dim=-1)  # (N, N)


def align_coords_to_reference(
    coords: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    """使用 Kabsch 算法将 coords 对齐到 reference。

    Args:
        coords: (N, 3) 待对齐坐标
        reference: (N, 3) 参考坐标

    Returns:
        对齐后的坐标 (N, 3)
    """
    # Center both
    c_center = coords.mean(dim=0)
    r_center = reference.mean(dim=0)
    coords_c = coords - c_center
    ref_c = reference - r_center

    # SVD rotation
    H = coords_c.T @ ref_c
    U, _, Vt = torch.linalg.svd(H)
    d = torch.det(U @ Vt)
    sign_matrix = torch.eye(3, device=coords.device, dtype=coords.dtype)
    sign_matrix[-1, -1] = d
    # Row-vector convention: coords_c @ R ~= ref_c.
    R = U @ sign_matrix @ Vt

    aligned = (coords_c @ R) + r_center
    return aligned


def rotation_matrix_from_axis_angle(
    axis: torch.Tensor,
    angle: float,
) -> torch.Tensor:
    """从轴角表示法生成旋转矩阵 (Rodrigues' formula)。

    Args:
        axis: (3,) 旋转轴（单位向量）
        angle: 旋转角度（弧度）

    Returns:
        (3, 3) 旋转矩阵
    """
    axis = axis / (axis.norm() + 1e-8)
    K = torch.tensor([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ], device=axis.device, dtype=axis.dtype)
    I = torch.eye(3, device=axis.device, dtype=axis.dtype)
    R = I + torch.sin(torch.tensor(angle)) * K + (1 - torch.cos(torch.tensor(angle))) * (K @ K)
    return R


def se3_transform(
    coords: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    """SE(3) 变换: R @ coords + t。

    Args:
        coords: (..., 3) 坐标
        rotation: (3, 3) 旋转矩阵
        translation: (3,) 平移向量

    Returns:
        变换后的坐标
    """
    return coords @ rotation.T + translation


def clamp_coords_to_box(
    coords: torch.Tensor,
    box_min: float = -50.0,
    box_max: float = 50.0,
) -> torch.Tensor:
    """将坐标限制在边界盒内。"""
    return coords.clamp(box_min, box_max)
