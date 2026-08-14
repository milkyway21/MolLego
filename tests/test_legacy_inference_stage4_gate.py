"""Legacy inference must not execute an unvalidated diffusion refiner."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from molego.core.molecular_state import MolecularState
from molego.inference.pipeline import InferencePipeline


class _World(torch.nn.Module):
    def forward(self, atom_types, coords, features, mask=None):
        return {
            "pocket_embedding": torch.zeros(1, 4),
            "node_features": torch.zeros(1, atom_types.shape[-1], 4),
        }


class _ExplodingRefiner(torch.nn.Module):
    hidden_dim = 100

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("unvalidated legacy refiner was executed")


class _TreeSearch:
    def __init__(self, state):
        self.state = state

    def beam_search(self, initial_state, expand_fn, score_fn):
        return [self.state]


class _Scoring(torch.nn.Module):
    def forward(self, state):
        return {"qed": 0.0, "sa_score": 0.0, "interaction_satisfaction": 0.0}


class _Affinity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SimpleNamespace(hidden_dim=4)

    def forward(self, *args, **kwargs):
        return {"predicted_affinity": torch.zeros(1)}


def test_legacy_pipeline_skips_diffusion_without_validated_checkpoint():
    state = MolecularState(
        atom_positions=torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        atom_types=torch.tensor([6, 6]),
    )
    refiner = _ExplodingRefiner()
    pipeline = InferencePipeline(
        world_model=_World(),
        planner=torch.nn.Identity(),
        refiner=refiner,
        constraint_engine=object(),
        validator=SimpleNamespace(validate=lambda candidate: SimpleNamespace()),
        scoring=_Scoring(),
        affinity_predictor=_Affinity(),
        tree_search=_TreeSearch(state),
        device="cpu",
    )

    output = pipeline.run(
        atom_types=torch.tensor([[6, 7]]),
        coords=torch.zeros(1, 2, 3),
        features=torch.zeros(1, 2, 6),
        num_molecules=1,
    )

    assert refiner.calls == 0
    assert torch.equal(output[0].atom_positions, state.atom_positions)
    assert output[0].generation_history[-1] == {
        "stage": "legacy_diffusion_refiner",
        "status": "skipped",
        "reason": "checkpoint_not_validated",
    }
