from __future__ import annotations

import json

import pytest

from molego.design.allai_protocol import (
    DECISION_END,
    DECISION_START,
    AllAIDecisionResponse,
    AllAIDirective,
    AllAIProposalResponse,
    ObjectiveMode,
)
from molego.design.protocol import PlacementHint, ProtocolValidationError


def _action(index: int) -> dict:
    return {
        "schema_version": "1.3",
        "proposal_id": f"R01-P{index}",
        "branch_id": "B0000",
        "chemical_action": "add_hydrophobic",
        "operation": "ATTACH_FRAGMENT",
        "target_hotspot_id": None,
        "parent_atom": 0,
        "secondary_atom": None,
        "fragment_id": None,
        "fragment_smiles": "C",
        "fragment_atom": 0,
        "bond_type": 1,
        "replacement_atomic_num": None,
        "target_ring_atoms": [],
        "fragment_ring_atoms": [],
        "placement_mode": "HOTSPOT_ALIGNED",
        "placement_hint": {
            "target_residue_ids": ["A:ASP42"],
            "target_xyz": [1.0, 2.0, 3.0],
            "direction": [1.0, 0.0, 0.0],
            "dihedral_deg": None,
        },
        "expected_effects": ["occupy hydrophobic subpocket"],
        "target_opportunity_ids": [],
        "expected_interaction_delta": None,
        "metadata": {},
    }


def test_v13_placement_hint_round_trip():
    hint = PlacementHint(
        target_residue_ids=("A:ASP42",),
        target_xyz=(1.0, 2.0, 3.0),
        direction=(1.0, 0.0, 0.0),
        dihedral_deg=60.0,
    )

    assert PlacementHint.from_dict(hint.to_dict()) == hint


def test_proposal_requires_exact_sentinels_and_five_actions():
    payload = {
        "decision_start": DECISION_START,
        "round_index": 1,
        "actions": [_action(i) for i in range(5)],
        "decision_end": DECISION_END,
    }

    response = AllAIProposalResponse.from_json(json.dumps(payload))

    assert len(response.actions) == 5
    assert all(action.placement_hint is not None for action in response.actions)


@pytest.mark.parametrize("count", [0, 4, 6])
def test_proposal_rejects_non_five_action_count(count):
    payload = {
        "decision_start": DECISION_START,
        "round_index": 1,
        "actions": [_action(i) for i in range(count)],
        "decision_end": DECISION_END,
    }

    with pytest.raises(ProtocolValidationError, match="exactly 5"):
        AllAIProposalResponse.from_dict(payload)


def test_decision_contract_and_objective_enum():
    payload = {
        "decision_start": DECISION_START,
        "round_index": 4,
        "directive": "TERMINATE_SELECTED",
        "selected_proposal_id": "R04-P2",
        "reason": "best balanced candidate",
        "decision_end": DECISION_END,
    }

    response = AllAIDecisionResponse.from_dict(payload)

    assert response.directive == AllAIDirective.TERMINATE_SELECTED
    assert ObjectiveMode("reference_druglike") is ObjectiveMode.REFERENCE_DRUGLIKE


def test_bad_sentinel_is_rejected():
    payload = {
        "decision_start": "BEGIN",
        "round_index": 1,
        "actions": [_action(i) for i in range(5)],
        "decision_end": DECISION_END,
    }

    with pytest.raises(ProtocolValidationError, match="decision_start"):
        AllAIProposalResponse.from_dict(payload)


def test_proposal_action_requires_the_complete_strict_field_set():
    actions = [_action(i) for i in range(5)]
    actions[0].pop("metadata")
    payload = {
        "decision_start": DECISION_START,
        "round_index": 1,
        "actions": actions,
        "decision_end": DECISION_END,
    }

    with pytest.raises(ProtocolValidationError, match="fields mismatch"):
        AllAIProposalResponse.from_dict(payload)


def test_proposal_rejects_path_unsafe_identifier():
    actions = [_action(i) for i in range(5)]
    actions[0]["proposal_id"] = "../escape"
    payload = {
        "decision_start": DECISION_START,
        "round_index": 1,
        "actions": actions,
        "decision_end": DECISION_END,
    }

    with pytest.raises(ProtocolValidationError, match="path-safe"):
        AllAIProposalResponse.from_dict(payload)
