"""T-2: Diffusion refiner coordinate convergence tests."""

import pytest
import torch
from molego.constructor.diffusion_refiner import DiffusionGeometricRefiner


class TestDiffusionRefiner:
    @pytest.fixture
    def refiner(self):
        return DiffusionGeometricRefiner(
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            num_timesteps=100,
            refine_steps=5,
        )

    def test_refine_shape(self, refiner):
        B, N = 2, 8
        features = torch.randn(B, N, 64)
        noisy_coords = torch.randn(B, N, 3)
        mask = torch.ones(B, N, dtype=torch.bool)

        refined = refiner.refine(features, noisy_coords, mask=mask)
        assert refined.shape == (B, N, 3)

    def test_refine_is_finite(self, refiner):
        B, N = 1, 5
        features = torch.randn(B, N, 64)
        noisy_coords = torch.randn(B, N, 3)
        mask = torch.ones(B, N, dtype=torch.bool)

        refined = refiner.refine(features, noisy_coords, mask=mask)
        assert torch.isfinite(refined).all()

    def test_forward_training(self, refiner):
        B, N = 2, 6
        features = torch.randn(B, N, 64)
        initial_coords = torch.randn(B, N, 3)
        mask = torch.ones(B, N, dtype=torch.bool)

        out = refiner(features, initial_coords, mask=mask, use_full_diffusion=True)
        assert "noise_loss" in out
        assert "refined_coords" in out
        assert torch.isfinite(out["noise_loss"])

    def test_forward_inference(self, refiner):
        B, N = 1, 4
        features = torch.randn(B, N, 64)
        initial_coords = torch.randn(B, N, 3)
        mask = torch.ones(B, N, dtype=torch.bool)

        out = refiner(features, initial_coords, mask=mask, use_full_diffusion=False)
        assert "refined_coords" in out
        assert out["refined_coords"].shape == (B, N, 3)
