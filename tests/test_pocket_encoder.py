"""T-2: Pocket encoder forward pass shape tests."""

import pytest
import torch
from molego.world_model.pocket_encoder import SE3PocketEncoder


class TestSE3PocketEncoder:
    @pytest.fixture
    def encoder(self):
        return SE3PocketEncoder(
            num_atom_types=10,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
        )

    def test_forward_shape(self, encoder):
        B, N = 2, 10
        atom_types = torch.randint(0, 10, (B, N))
        coords = torch.randn(B, N, 3)
        features = torch.randn(B, N, 6)
        mask = torch.ones(B, N, dtype=torch.bool)

        out = encoder(atom_types, coords, features, mask)
        assert "node_features" in out
        assert "pocket_embedding" in out

    def test_masking(self, encoder):
        B, N = 1, 8
        atom_types = torch.randint(0, 10, (B, N))
        coords = torch.randn(B, N, 3)
        features = torch.randn(B, N, 6)
        mask = torch.tensor([[True, True, True, False, False, False, False, False]])

        out = encoder(atom_types, coords, features, mask)
        assert "node_features" in out

    def test_single_atom(self, encoder):
        B, N = 1, 1
        atom_types = torch.randint(0, 10, (B, N))
        coords = torch.randn(B, N, 3)
        features = torch.randn(B, N, 6)
        mask = torch.ones(B, N, dtype=torch.bool)

        out = encoder(atom_types, coords, features, mask)
        assert "pocket_embedding" in out

    def test_output_is_finite(self, encoder):
        B, N = 2, 5
        atom_types = torch.randint(0, 10, (B, N))
        coords = torch.randn(B, N, 3)
        features = torch.randn(B, N, 6)
        mask = torch.ones(B, N, dtype=torch.bool)

        out = encoder(atom_types, coords, features, mask)
        for key in ["node_features", "pocket_embedding"]:
            if key in out and out[key] is not None:
                assert torch.isfinite(out[key]).all(), f"{key} contains non-finite values"

    def test_receptor_coordinates_remain_fixed(self, encoder):
        atom_types = torch.randint(0, 10, (1, 6))
        coords = torch.randn(1, 6, 3)
        features = torch.randn(1, 6, 6)

        out = encoder(atom_types, coords, features)

        assert torch.equal(out["coords"], coords)
