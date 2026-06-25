"""T-2: Fragment generator forward pass + SwiGLU gradient flow tests."""

import pytest
import torch
from molego.planner.fragment_generator import (
    SwiGLUTransformerDecoderLayer,
    LanguageGuidedFragmentGenerator,
)


class TestSwiGLULayer:
    def test_forward_shape(self):
        layer = SwiGLUTransformerDecoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True)
        x = torch.randn(2, 5, 64)
        memory = torch.randn(2, 10, 64)
        out = layer(x, memory)
        assert out.shape == (2, 5, 64)

    def test_gradient_flows(self):
        layer = SwiGLUTransformerDecoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True)
        x = torch.randn(2, 5, 64, requires_grad=True)
        memory = torch.randn(2, 10, 64)
        out = layer(x, memory)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()


class TestFragmentGenerator:
    @pytest.fixture
    def generator(self):
        return LanguageGuidedFragmentGenerator(
            hidden_dim=64,
            vocab_size=50,
            num_layers=2,
            num_heads=4,
            max_atoms=20,
        )

    def test_forward_shape(self, generator):
        B, S, T = 2, 10, 5
        memory = torch.randn(B, S, 64)
        seq_tokens = torch.randint(0, 50, (B, T))
        hotspot_type = torch.zeros(B, dtype=torch.long)
        hotspot_intensity = torch.tensor([0.5, 0.8])
        current_conf_energy = torch.tensor([10.0, 20.0])
        current_interaction_score = torch.tensor([0.3, 0.7])
        prev_action_ids = torch.zeros(B, dtype=torch.long)

        out = generator(
            memory, seq_tokens, hotspot_type, hotspot_intensity,
            current_conf_energy, current_interaction_score,
            prev_action_ids,
        )
        assert "action_logits" in out
        assert "fragment_logits" in out
        assert out["action_logits"].shape[0] == B
        assert out["fragment_logits"].shape[0] == B

    def test_output_is_finite(self, generator):
        B, S, T = 1, 8, 3
        memory = torch.randn(B, S, 64)
        seq_tokens = torch.randint(0, 50, (B, T))
        out = generator(
            memory, seq_tokens,
            torch.zeros(B, dtype=torch.long),
            torch.tensor([0.5]),
            torch.tensor([10.0]),
            torch.tensor([0.3]),
            torch.zeros(B, dtype=torch.long),
        )
        assert torch.isfinite(out["action_logits"]).all()
        assert torch.isfinite(out["fragment_logits"]).all()
