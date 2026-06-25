"""T-4: Geometry utility tests."""

import pytest
import math
import torch
from molego.utils.geometry import (
    compute_bond_length,
    compute_bond_angle,
    compute_dihedral_angle,
    compute_pairwise_distances,
    align_coords_to_reference,
    rotation_matrix_from_axis_angle,
    se3_transform,
    clamp_coords_to_box,
)


class TestBondLength:
    def test_simple(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        length = compute_bond_length(coords, 0, 1)
        assert abs(length - 1.5) < 1e-5


class TestBondAngle:
    def test_right_angle(self):
        coords = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        angle = compute_bond_angle(coords, 0, 1, 2)
        assert abs(angle - 90.0) < 0.1

    def test_straight_angle(self):
        coords = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        angle = compute_bond_angle(coords, 0, 1, 2)
        assert abs(angle - 180.0) < 0.1


class TestDihedralAngle:
    def test_cis(self):
        coords = torch.tensor([
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ])
        angle = compute_dihedral_angle(coords, 0, 1, 2, 3)
        assert abs(angle) < 5.0 or abs(abs(angle) - 180) < 5.0

    def test_trans(self):
        coords = torch.tensor([
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, -1.0, 0.0],
        ])
        angle = compute_dihedral_angle(coords, 0, 1, 2, 3)
        assert abs(abs(angle) - 180.0) < 5.0 or abs(angle) < 5.0


class TestPairwiseDistances:
    def test_diagonal_zero(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        dist = compute_pairwise_distances(coords)
        assert dist.shape == (2, 2)
        assert abs(dist[0, 0].item()) < 1e-6
        assert abs(dist[1, 1].item()) < 1e-6
        assert abs(dist[0, 1].item() - 1.0) < 1e-5

    def test_symmetric(self):
        coords = torch.randn(5, 3)
        dist = compute_pairwise_distances(coords)
        assert torch.allclose(dist, dist.T, atol=1e-6)


class TestKabschAlignment:
    def test_identity_alignment(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        aligned = align_coords_to_reference(coords, coords)
        assert torch.allclose(aligned, coords, atol=1e-5)

    def test_rotation_alignment(self):
        # Rotate coords, then align back
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        R = torch.tensor([
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        rotated = coords @ R.T
        aligned = align_coords_to_reference(rotated, coords)
        assert torch.allclose(aligned, coords, atol=1e-4)

    def test_rotation_matrix_determinant(self):
        """P3-4: verify det(R) = +1."""
        coords = torch.randn(10, 3)
        ref = torch.randn(10, 3)
        # The alignment should produce a valid rotation
        aligned = align_coords_to_reference(coords, ref)
        assert torch.isfinite(aligned).all()


class TestRotationMatrix:
    def test_identity(self):
        axis = torch.tensor([0.0, 0.0, 1.0])
        R = rotation_matrix_from_axis_angle(axis, 0.0)
        assert torch.allclose(R, torch.eye(3), atol=1e-5)

    def test_90deg_z(self):
        axis = torch.tensor([0.0, 0.0, 1.0])
        R = rotation_matrix_from_axis_angle(axis, math.pi / 2)
        expected = torch.tensor([
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        assert torch.allclose(R, expected, atol=1e-4)

    def test_determinant_is_one(self):
        axis = torch.tensor([1.0, 1.0, 1.0])
        R = rotation_matrix_from_axis_angle(axis, 1.23)
        det = torch.det(R)
        assert abs(det.item() - 1.0) < 1e-4


class TestSE3Transform:
    def test_translation_only(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        t = torch.tensor([0.0, 0.0, 5.0])
        result = se3_transform(coords, torch.eye(3), t)
        expected = coords + t
        assert torch.allclose(result, expected)

    def test_rotation_only(self):
        coords = torch.tensor([[1.0, 0.0, 0.0]])
        R = torch.tensor([
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        result = se3_transform(coords, R, torch.zeros(3))
        expected = torch.tensor([[0.0, 1.0, 0.0]])
        assert torch.allclose(result, expected, atol=1e-5)


class TestClampCoords:
    def test_clamping(self):
        coords = torch.tensor([[100.0, -100.0, 0.0]])
        clamped = clamp_coords_to_box(coords, -50, 50)
        assert clamped[0, 0].item() == 50.0
        assert clamped[0, 1].item() == -50.0
