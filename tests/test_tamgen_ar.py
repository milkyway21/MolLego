"""Native PyTorch TamGen-style action AR adapter tests."""

from __future__ import annotations

import pytest
import torch

from molego.planner.tamgen_ar import (
    TamGenActionGenerator,
    freeze_stage1,
    load_tamgen_checkpoint,
)


def _inputs():
    return {
        "memory": torch.randn(2, 5, 32),
        "seq_tokens": torch.tensor([[0, 6, 8], [0, 6, 7]]),
        "hotspot_type": torch.tensor([0, 2]),
        "hotspot_intensity": torch.tensor([0.2, 0.8]),
        "current_conf_energy": torch.tensor([0.0, 1.0]),
        "current_interaction_score": torch.tensor([0.1, 0.4]),
        "prev_action_ids": torch.tensor([0, 1]),
    }


def test_stage1_memory_projection_drives_action_ar_shapes():
    model = TamGenActionGenerator(
        stage1_dim=32,
        decoder_dim=64,
        memory_dim=32,
        vocab_size=128,
        num_layers=2,
        num_heads=4,
        max_atoms=12,
    )
    output = model(**_inputs())

    assert output["action_logits"].shape == (2, 3, 14)
    assert output["fragment_logits"].shape == (2, 3, 128)
    assert output["adapted_memory"].shape == (2, 5, 32)

    high_type = _inputs()
    high_type["hotspot_type"] = torch.tensor([6, 7])
    assert torch.isfinite(model(**high_type)["action_logits"]).all()


def test_freeze_stage1_is_explicit_and_sticky():
    encoder = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout())
    encoder.train()
    freeze_stage1(encoder)

    assert encoder.training is False
    assert all(parameter.requires_grad is False for parameter in encoder.parameters())


def test_checkpoint_mapper_loads_native_and_tamgen_embedding_alias():
    model = TamGenActionGenerator(
        stage1_dim=16, decoder_dim=32, vocab_size=128,
        num_layers=1, num_heads=4, max_atoms=8,
    )
    expected = torch.randn_like(model.seq_embedding.weight)
    report = load_tamgen_checkpoint(
        model,
        {"model": {"decoder.embed_tokens.weight": expected}},
    )

    assert "decoder.embed_tokens.weight" in report.loaded_source_keys
    assert torch.equal(model.seq_embedding.weight, expected)
    assert report.shape_mismatches == ()


def test_checkpoint_mapper_reports_shape_mismatch_without_silent_load():
    model = TamGenActionGenerator(
        stage1_dim=16, decoder_dim=32, vocab_size=128,
        num_layers=1, num_heads=4, max_atoms=8,
    )
    report = load_tamgen_checkpoint(
        model,
        {"decoder.embed_tokens.weight": torch.zeros(3, 3)},
    )
    assert report.shape_mismatches[0][0] == "decoder.embed_tokens.weight"
    with pytest.raises(RuntimeError, match="incompatible"):
        load_tamgen_checkpoint(
            model,
            {"decoder.embed_tokens.weight": torch.zeros(3, 3)},
            strict=True,
        )


def test_checkpoint_mapper_converts_official_decoder_layer_keys():
    model = TamGenActionGenerator(
        stage1_dim=16, memory_dim=8, decoder_dim=32, vocab_size=128,
        num_layers=1, num_heads=4, max_atoms=8,
    )
    source = {
        "decoder.layers.0.self_attn.in_proj_weight": torch.randn(96, 32),
        "decoder.layers.0.encoder_attn.k_proj_weight": torch.randn(32, 8),
        "decoder.layers.0.fc1.weight": torch.randn(128, 32),
        "decoder.layers.0.final_layer_norm.weight": torch.randn(32),
    }
    report = load_tamgen_checkpoint(model, source)

    assert set(report.loaded_source_keys) == set(source)
    assert torch.equal(
        model.decoder[0].self_attn.in_proj_weight,
        source["decoder.layers.0.self_attn.in_proj_weight"],
    )
    assert torch.equal(
        model.decoder[0].cross_attn.k_proj_weight,
        source["decoder.layers.0.encoder_attn.k_proj_weight"],
    )
