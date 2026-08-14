"""Regression tests for mask-aware multi-label Stage 1 supervision."""

from __future__ import annotations

import torch

from molego.data.interaction_annotations import NUM_INTERACTION_TYPES
from molego.core.interaction_types import InteractionFamily
from molego.training.trainer import compute_stage1_loss
from molego.world_model.world_model import InteractionWorldModel


def test_stage1_loss_ignores_padded_atoms() -> None:
    output = {
        "hotspot_logits": torch.tensor([[0.0, 1.0, -9.0, 9.0]]),
        "interaction_logits": torch.zeros(1, 4, NUM_INTERACTION_TYPES),
        "intensity": torch.tensor([[0.5, 0.5, 0.0, 1.0]]),
    }
    hotspot_target = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    intensity_target = torch.tensor([[0.5, 0.5, 1.0, 0.0]])
    interaction_target = torch.zeros(1, 4, NUM_INTERACTION_TYPES)
    mask = torch.tensor([[True, True, False, False]])

    loss_a, components_a = compute_stage1_loss(
        output, hotspot_target, intensity_target, interaction_target, mask
    )
    loss_b, components_b = compute_stage1_loss(
        output,
        torch.tensor([[0.0, 1.0, 0.0, 1.0]]),
        torch.tensor([[0.5, 0.5, 0.0, 1.0]]),
        torch.ones_like(interaction_target),
        mask,
    )

    assert torch.allclose(loss_a, loss_b)
    assert torch.allclose(components_a["hotspot"], components_b["hotspot"])
    assert torch.allclose(components_a["interaction"], components_b["interaction"])


def test_stage1_loss_supervises_cavity_outputs_and_confidence() -> None:
    output = {
        "hotspot_logits": torch.zeros(1, 2),
        "interaction_logits": torch.zeros(1, 2, NUM_INTERACTION_TYPES),
        "intensity": torch.zeros(1, 2),
        "query_occupancy_logits": torch.tensor([[0.0, 9.0]], requires_grad=True),
        "query_anchor_logits": torch.tensor([[0.0, 9.0]], requires_grad=True),
        "query_interaction_logits": torch.zeros(1, 2, 10, requires_grad=True),
    }

    loss, components = compute_stage1_loss(
        output,
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        mask=torch.ones(1, 2, dtype=torch.bool),
        annotation_confidence=torch.tensor([[1.0, 0.0]]),
        query_occupancy_target=torch.tensor([[1.0, 0.0]]),
        query_interaction_target=torch.zeros(1, 2, 10),
        query_mask=torch.ones(1, 2, dtype=torch.bool),
    )

    loss.backward()
    assert {"query_occupancy", "query_anchor", "query_interaction"} <= components.keys()
    assert output["query_occupancy_logits"].grad is not None
    assert output["query_interaction_logits"].grad is not None


def test_stage1_objective_reaches_every_world_model_parameter() -> None:
    model = InteractionWorldModel(
        num_atom_types=20,
        hidden_dim=16,
        num_layers=1,
        num_heads=4,
        top_n_hotspots=2,
    )
    atom_types = torch.randint(0, 20, (1, 5))
    coords = torch.randn(1, 5, 3)
    features = torch.randn(1, 5, 6)
    query_coords = torch.randn(1, 6, 3)
    query_features = torch.rand(1, 6, 1)
    output = model(
        atom_types,
        coords,
        features,
        query_coords=query_coords,
        query_features=query_features,
        ligand_coords=torch.randn(1, 3, 3),
        ligand_features=torch.rand(1, 3, 10),
    )
    loss, _ = compute_stage1_loss(
        output,
        torch.randint(0, 2, (1, 5)).float(),
        torch.rand(1, 5),
        interaction_target=torch.randint(
            0, 2, (1, 5, NUM_INTERACTION_TYPES)
        ).float(),
        query_occupancy_target=torch.randint(0, 2, (1, 6)).float(),
        query_interaction_target=torch.randint(0, 2, (1, 6, 10)).float(),
        query_family_target=torch.randint(
            0, 2, (1, 6, len(InteractionFamily))
        ).float(),
        query_direction_target=torch.nn.functional.normalize(
            torch.randn(1, 6, 3), dim=-1
        ),
        query_geometry_target=torch.rand(1, 6, 3),
        query_xp_utility_target=torch.randn(1, 6),
        state_satisfaction_target=torch.randint(0, 2, (1, 6)).float(),
        state_interaction_target=torch.randint(0, 2, (1, 6, 10)).float(),
        state_blocked_target=torch.randint(0, 2, (1, 6)).float(),
        state_score_delta_target=torch.randn(1, 6),
    )

    loss.backward()

    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
    assert missing == []


def test_stage1_loss_masks_xp_geometry_and_fragment_state_targets() -> None:
    output = {
        "hotspot_logits": torch.zeros(1, 2),
        "interaction_logits": torch.zeros(1, 2, NUM_INTERACTION_TYPES),
        "intensity": torch.zeros(1, 2),
        "query_direction": torch.nn.functional.normalize(
            torch.tensor([[[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]]), dim=-1
        ),
        "query_geometry": torch.zeros(1, 2, 3, requires_grad=True),
        "query_xp_utility_mean": torch.zeros(1, 2, requires_grad=True),
        "query_xp_utility_logvar": torch.zeros(1, 2, requires_grad=True),
        "state_satisfaction_logits": torch.zeros(1, 2, requires_grad=True),
        "state_interaction_logits": torch.zeros(1, 2, 10, requires_grad=True),
        "state_blocked_logits": torch.zeros(1, 2, requires_grad=True),
        "state_score_delta_mean": torch.zeros(1, 2, requires_grad=True),
        "state_score_delta_logvar": torch.zeros(1, 2, requires_grad=True),
    }

    loss, components = compute_stage1_loss(
        output,
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        mask=torch.ones(1, 2, dtype=torch.bool),
        query_direction_target=torch.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
        ),
        query_geometry_target=torch.ones(1, 2, 3),
        query_geometry_mask=torch.tensor(
            [[[True, True, True], [False, False, False]]]
        ),
        query_xp_utility_target=torch.tensor([[-1.0, 99.0]]),
        query_xp_utility_mask=torch.tensor([[True, False]]),
        state_satisfaction_target=torch.tensor([[1.0, 0.0]]),
        state_satisfaction_mask=torch.tensor([[True, False]]),
        state_interaction_target=torch.zeros(1, 2, 10),
        state_interaction_mask=torch.tensor([[True, False]]),
        state_blocked_target=torch.tensor([[0.0, 1.0]]),
        state_blocked_mask=torch.tensor([[True, False]]),
        state_score_delta_target=torch.tensor([[-0.5, 99.0]]),
        state_score_delta_mask=torch.tensor([[True, False]]),
        query_mask=torch.ones(1, 2, dtype=torch.bool),
    )

    loss.backward()
    assert {
        "query_direction", "query_geometry", "query_xp_utility",
        "state_satisfaction", "state_interaction", "state_blocked",
        "state_score_delta",
    } <= components.keys()
    assert output["query_xp_utility_mean"].grad[0, 1] == 0
    assert torch.all(output["query_geometry"].grad[0, 1] == 0)
    assert output["state_satisfaction_logits"].grad[0, 1] == 0
    assert torch.all(output["state_interaction_logits"].grad[0, 1] == 0)
    assert output["state_blocked_logits"].grad[0, 1] == 0
    assert output["state_score_delta_mean"].grad[0, 1] == 0
