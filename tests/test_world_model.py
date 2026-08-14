"""Contract tests for the Interaction World Model outputs."""

from __future__ import annotations

import torch

from molego.core.interaction_types import InteractionFamily
from molego.data.interaction_annotations import NUM_INTERACTION_TYPES
from molego.world_model.world_model import InteractionWorldModel
from molego.world_model.interaction_analyzer import InteractionFieldAnalyzer
from molego.world_model.cavity_analyzer import CavityQueryAnalyzer


def test_world_model_emits_binary_hotspot_and_multilabel_interactions() -> None:
    model = InteractionWorldModel(
        num_atom_types=20,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        top_n_hotspots=3,
    )
    atom_types = torch.randint(0, 20, (2, 6))
    coords = torch.randn(2, 6, 3)
    features = torch.randn(2, 6, 6)
    mask = torch.tensor(
        [[True, True, True, True, False, False], [True] * 6], dtype=torch.bool
    )

    output = model(atom_types, coords, features, mask)

    assert output["hotspot_logits"].shape == (2, 6)
    assert output["interaction_logits"].shape == (2, 6, NUM_INTERACTION_TYPES)
    assert output["interaction_types"].shape == output["interaction_logits"].shape
    assert output["top_hotspot_indices"].shape == (2, 3)
    assert torch.isfinite(output["node_features"]).all()
    assert output["hotspot_logits"][0, 4] < -1e8


def test_world_model_emits_ligand_free_cavity_query_predictions() -> None:
    model = InteractionWorldModel(
        num_atom_types=20,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        top_n_hotspots=3,
    )
    atom_types = torch.randint(0, 20, (1, 6))
    coords = torch.randn(1, 6, 3)
    features = torch.randn(1, 6, 6)
    query_coords = torch.randn(1, 8, 3)
    query_features = torch.rand(1, 8, 1)
    query_mask = torch.tensor([[True] * 6 + [False, False]])

    output = model(
        atom_types,
        coords,
        features,
        query_coords=query_coords,
        query_features=query_features,
        query_mask=query_mask,
    )

    assert output["query_occupancy_logits"].shape == (1, 8)
    assert output["query_interaction_logits"].shape == (1, 8, 10)
    assert output["query_family_logits"].shape == (1, 8, len(InteractionFamily))
    assert output["query_anchor_logits"].shape == (1, 8)
    assert output["query_direction"].shape == (1, 8, 3)
    assert output["query_geometry"].shape == (1, 8, 3)
    assert output["query_xp_utility_mean"].shape == (1, 8)
    assert output["query_xp_utility_logvar"].shape == (1, 8)
    assert output["top_anchor_coords"].shape == (1, 3, 3)
    assert output["query_occupancy_logits"][0, 6] < -1e8


def test_cavity_opportunity_direction_is_rotation_equivariant() -> None:
    analyzer = CavityQueryAnalyzer(hidden_dim=16)
    protein_features = torch.randn(1, 4, 16)
    protein_coords = torch.tensor([[[1.0, 0.0, 0.0], [2.0, 1.0, 0.0],
                                    [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]])
    query_coords = torch.tensor([[[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]]])
    query_features = torch.ones(1, 2, 1)
    rotation = torch.tensor([[0.0, -1.0, 0.0],
                             [1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0]])

    original = analyzer(
        protein_features, protein_coords, query_coords, query_features
    )["query_direction"]
    rotated = analyzer(
        protein_features,
        protein_coords @ rotation.T,
        query_coords @ rotation.T,
        query_features,
    )["query_direction"]

    assert torch.allclose(rotated, original @ rotation.T, atol=1e-5)


def test_world_model_evaluates_current_fragment_state_when_ligand_is_present() -> None:
    model = InteractionWorldModel(
        num_atom_types=20,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        top_n_hotspots=3,
    )
    output = model(
        torch.randint(0, 20, (1, 6)),
        torch.randn(1, 6, 3),
        torch.randn(1, 6, 6),
        query_coords=torch.randn(1, 8, 3),
        query_features=torch.rand(1, 8, 1),
        ligand_coords=torch.randn(1, 3, 3),
        ligand_features=torch.rand(1, 3, 10),
        ligand_mask=torch.tensor([[True, True, False]]),
    )

    assert output["state_satisfaction_logits"].shape == (1, 8)
    assert output["state_interaction_logits"].shape == (1, 8, 10)
    assert output["state_blocked_logits"].shape == (1, 8)
    assert output["state_score_delta_mean"].shape == (1, 8)
    assert output["nearest_ligand_index"].max() < 2


def test_interaction_mask_is_safe_in_float16() -> None:
    analyzer = InteractionFieldAnalyzer(hidden_dim=16).half()

    output = analyzer(
        torch.randn(1, 3, 16, dtype=torch.float16),
        mask=torch.tensor([[True, True, False]]),
    )

    assert torch.isfinite(output["hotspot_logits"]).all()
    assert output["hotspot_logits"][0, 2] == torch.finfo(torch.float16).min
