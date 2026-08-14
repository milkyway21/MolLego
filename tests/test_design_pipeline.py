"""World-model to design-episode integration test."""

from __future__ import annotations

import pytest
import torch

from molego.constructor.structure_refiner import Stage4RefinementConfig
from molego.core.fragment_token import ChemicalAction
from molego.design.evaluation import RDKitPropertiesTool, RDKitStructureTool
from molego.design.protocol import (
    BranchDecision,
    BranchDecisionType,
    BuildStatus,
    GraphOperation,
    MolecularAction,
)
from molego.inference.design_pipeline import (
    AutoregressiveDesignPipeline,
    pocket_context_from_world_model,
)
from molego.core.interaction_types import InteractionFamily, LigandRole
from molego.planner.backends import ScriptedPlannerBackend


class FakeWorldModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.last_atom_shape = None
        self.last_query_shape = None

    def forward(
        self, atom_types, coords, features, mask=None,
        query_coords=None, query_features=None, query_mask=None,
    ):
        self.last_atom_shape = atom_types.shape
        self.last_query_shape = None if query_coords is None else query_coords.shape
        batch, atoms = atom_types.shape
        interaction_types = torch.zeros(batch, atoms, 7)
        interaction_types[:, 1, 1] = 4.0
        return {
            "node_features": torch.randn(batch, atoms, 8),
            "pocket_embedding": torch.randn(batch, 8),
            "coords": coords,
            "interaction_types": interaction_types,
            "intensity": torch.tensor([[0.2, 0.9, 0.4]]),
            "priority": torch.tensor([[0.1, 0.7, 0.3]]),
            "top_hotspot_indices": torch.tensor([[1, 2]]),
        }


def _backend_factory(world_model_output):
    def propose(state, history, num_proposals):
        if state.step:
            return [
                MolecularAction(
                    proposal_id="P_TERM",
                    branch_id=state.branch_id,
                    chemical_action=ChemicalAction.TERMINATE,
                    operation=GraphOperation.TERMINATE,
                )
            ]
        return [
            MolecularAction(
                proposal_id="P_ADD",
                branch_id=state.branch_id,
                chemical_action=ChemicalAction.ADD_DONOR,
                operation=GraphOperation.ATTACH_FRAGMENT,
                target_hotspot_id="H1",
                parent_atom=1,
                fragment_smiles="N",
            )
        ]

    def decide(state, observations, history):
        return [
            BranchDecision(
                proposal_id=observation.proposal_id,
                decision=(
                    BranchDecisionType.KEEP_TERMINATE
                    if observation.build_status == BuildStatus.TERMINATED
                    else BranchDecisionType.KEEP_CONTINUE
                ),
            )
            for observation in observations
        ]

    return ScriptedPlannerBackend(propose, decide)


def test_world_model_output_drives_protocol_episode():
    world_model = FakeWorldModel()
    pipeline = AutoregressiveDesignPipeline(
        world_model=world_model,
        backend_factory=_backend_factory,
        evaluation_tools=[RDKitStructureTool(), RDKitPropertiesTool()],
        device="cpu",
        max_steps=3,
        max_active_branches=2,
        max_total_proposals=10,
        proposals_per_branch=2,
        stage4_config=Stage4RefinementConfig(
            reference_conformers=2,
            max_iterations=300,
        ),
    )

    episode = pipeline.run(
        atom_types=torch.tensor([6, 7, 8]),
        coords=torch.tensor(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]]
        ),
        features=torch.zeros(3, 6),
        initial_smiles="CC",
        pocket_id="P001",
        episode_id="E_PIPELINE",
        pocket_atom_numbers=torch.tensor([6, 7, 8]),
        query_coords=torch.tensor([[0.5, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        query_features=torch.ones(2, 1),
    )

    assert world_model.last_atom_shape == (1, 3)
    assert world_model.last_query_shape == (1, 2, 3)
    assert episode.initial_state.pocket.hotspots[0].hotspot_id == "H1"
    assert episode.initial_state.pocket.hotspots[0].hotspot_type == "HBOND_ACCEPTOR"
    assert episode.initial_state.pocket.hotspots[0].priority == pytest.approx(0.7)
    assert episode.initial_state.pocket.hotspots[0].metadata[
        "interaction_intensity"
    ] == pytest.approx(0.9)
    assert len(episode.terminal_states) == 1
    assert episode.terminal_states[0].molecule.canonical_smiles == "CCN"
    assert episode.terminal_states[0].metadata["stage4"]["accepted"] is True
    assert (
        episode.terminal_states[0].metadata["stage4"]["metrics"]["force_field"]
        == "MMFF94s"
    )
    assert "stage4_energy_kcal_mol" in episode.terminal_states[0].molecule.properties


def test_cavity_predictions_become_typed_stage1_opportunities() -> None:
    family_logits = torch.full((1, 2, len(InteractionFamily)), -4.0)
    family_logits[0, 1, list(InteractionFamily).index(InteractionFamily.DIRECT_HBOND)] = 4.0
    role_logits = torch.full((1, 2, 10), -4.0)
    role_logits[0, 1, 0] = 4.0
    context = pocket_context_from_world_model(
        {
            "top_anchor_indices": torch.tensor([[1]]),
            "query_coords": torch.tensor(
                [[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]]
            ),
            "query_input_features": torch.tensor([[[1.0], [1.8]]]),
            "query_anchor_logits": torch.tensor([[0.0, 3.0]]),
            "query_interaction_logits": role_logits,
            "query_family_logits": family_logits,
            "query_direction": torch.tensor(
                [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
            ),
            "query_geometry": torch.tensor(
                [[[2.0, 0.0, 0.0], [2.8, -0.95, 0.2]]]
            ),
            "query_xp_utility_mean": torch.tensor([[0.0, 1.2]]),
            "query_xp_utility_logvar": torch.tensor([[0.0, -1.0]]),
        },
        "P_TYPED",
    )

    opportunity = context.opportunities[0]
    assert opportunity.interaction_family == InteractionFamily.DIRECT_HBOND
    assert opportunity.required_ligand_role == LigandRole.HBOND_DONOR
    assert opportunity.position == (1.0, 2.0, 3.0)
    assert opportunity.direction == (0.0, 1.0, 0.0)
    assert opportunity.preferred_geometry["distance_A"] == pytest.approx(2.8)
    assert opportunity.expected_xp_utility_mean == pytest.approx(1.2)
    assert opportunity.free_radius_A == pytest.approx(1.8)
