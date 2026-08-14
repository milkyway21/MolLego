"""Interchangeable planner backend contract tests."""

from __future__ import annotations

import json

import pytest
import torch
from rdkit import Chem

from molego.constructor.action_executor import snapshot_from_mol
from molego.core.fragment_token import ChemicalAction
from molego.design.protocol import (
    ActionObservation,
    BranchDecision,
    BranchDecisionType,
    BuildStatus,
    DesignState,
    GraphOperation,
    MolecularAction,
    PocketContext,
    Transition,
)
from molego.planner.backends import (
    APIPlannerBackend,
    LocalARPlannerBackend,
    PlannerBackendError,
)


def _state() -> DesignState:
    return DesignState(
        branch_id="B00",
        step=0,
        molecule=snapshot_from_mol(Chem.MolFromSmiles("CC")),
        pocket=PocketContext(pocket_id="P001"),
        metadata={"api_key": "secret", "nested": {"token": "also-secret"}},
    )


def _action_payload() -> dict:
    return MolecularAction(
        proposal_id="P00",
        branch_id="B00",
        chemical_action=ChemicalAction.ADD_DONOR,
        operation=GraphOperation.ATTACH_FRAGMENT,
        parent_atom=1,
        fragment_smiles="N",
    ).to_dict()


class FakeTransport:
    def __init__(self):
        self.requests = []

    def request(self, phase, payload):
        self.requests.append((phase, payload))
        if phase == "propose":
            return json.dumps({"actions": [_action_payload()]})
        return {
            "decisions": [
                {
                    "proposal_id": "P00",
                    "decision": "KEEP_CONTINUE",
                    "reason": "valid",
                }
            ]
        }


class TestAPIPlannerBackend:
    def test_validates_transport_output_and_redacts_sensitive_metadata(self):
        transport = FakeTransport()
        backend = APIPlannerBackend(transport=transport, max_retries=1)
        state = _state()
        backend.reset(state)

        actions = backend.propose(state, history=(), num_proposals=2)
        observation = ActionObservation(
            proposal_id="P00",
            parent_branch_id="B00",
            child_branch_id="B01",
            build_status=BuildStatus.SUCCESS,
            child_state=DesignState.from_dict(
                {**state.to_dict(), "branch_id": "B01", "parent_branch_id": "B00", "step": 1}
            ),
        )
        decisions = backend.decide(state, (observation,), history=())

        assert actions[0].fragment_smiles == "N"
        assert decisions[0].decision == BranchDecisionType.KEEP_CONTINUE
        serialized_request = json.dumps(transport.requests)
        assert "secret" not in serialized_request
        assert "[REDACTED]" in serialized_request

    def test_rejects_invalid_provider_payload_after_bounded_retries(self):
        class InvalidTransport:
            def __init__(self):
                self.calls = 0

            def request(self, phase, payload):
                self.calls += 1
                return {"actions": [{**_action_payload(), "unknown": True}]}

        transport = InvalidTransport()
        backend = APIPlannerBackend(transport=transport, max_retries=1)

        with pytest.raises(PlannerBackendError, match="invalid propose response"):
            backend.propose(_state(), history=(), num_proposals=1)

        assert transport.calls == 2

    def test_payload_history_excludes_sibling_branch(self):
        backend = APIPlannerBackend(transport=FakeTransport())
        parent = _state()
        first = MolecularAction.from_dict(_action_payload())
        second = MolecularAction.from_dict({
            **_action_payload(), "proposal_id": "P01",
        })
        child_one = DesignState.from_dict({
            **parent.to_dict(), "branch_id": "B01",
            "parent_branch_id": "B00", "step": 1,
        })
        child_two = DesignState.from_dict({
            **parent.to_dict(), "branch_id": "B02",
            "parent_branch_id": "B00", "step": 1,
        })
        observations = (
            ActionObservation("P00", "B00", "B01", BuildStatus.SUCCESS, child_one),
            ActionObservation("P01", "B00", "B02", BuildStatus.SUCCESS, child_two),
        )
        transition = Transition(
            step=0,
            parent_states=(parent,),
            proposals=(first, second),
            observations=observations,
            decisions=(
                BranchDecision("P00", BranchDecisionType.KEEP_CONTINUE),
                BranchDecision("P01", BranchDecisionType.KEEP_CONTINUE),
            ),
        )

        payload = backend._payload("propose", child_one, (transition,), {})
        serialized = json.dumps(payload)
        assert "B01" in serialized
        assert "B02" not in serialized
        assert "P01" not in serialized


class TestLocalARPlannerBackend:
    def test_adapts_legacy_generator_to_full_action(self):
        class FakeGenerator:
            def generate_step(self, **kwargs):
                return {
                    "action_id": list(ChemicalAction).index(ChemicalAction.ADD_DONOR),
                    "fragment_id": 5,
                    "attachment_site": 1,
                    "bond_type": 1,
                    "fragment_prob": 0.9,
                }

        class FakePlanner:
            fragment_generator = FakeGenerator()

        backend = LocalARPlannerBackend(
            planner=FakePlanner(),
            runtime_context_provider=lambda state: {
                "memory": torch.randn(1, 4, 8),
                "seq_tokens": [0],
                "prev_action_id": 0,
            },
            fragment_resolver=lambda token_id: "N" if token_id == 5 else None,
            max_keep=1,
        )

        actions = backend.propose(_state(), history=(), num_proposals=1)

        assert actions[0].operation == GraphOperation.ATTACH_FRAGMENT
        assert actions[0].parent_atom == 1
        assert actions[0].fragment_smiles == "N"
        assert actions[0].metadata["selection_calibrated"] is False

    def test_missing_attachment_prediction_uses_rdkit_attachment_atoms(self):
        class FakeGenerator:
            def generate_step(self, **kwargs):
                return {
                    "action_id": list(ChemicalAction).index(
                        ChemicalAction.ADD_DONOR
                    ),
                    "fragment_id": 5,
                    "fragment_prob": 0.9,
                }

        state = DesignState(
            branch_id="B00",
            step=0,
            molecule=snapshot_from_mol(Chem.MolFromSmiles("FC")),
            pocket=PocketContext(pocket_id="P001"),
        )
        backend = LocalARPlannerBackend(
            planner=FakeGenerator(),
            runtime_context_provider=lambda current: {
                "memory": torch.randn(1, 4, 8),
                "seq_tokens": [0],
                "prev_action_id": 0,
            },
            fragment_resolver=lambda token_id: "N" if token_id == 5 else None,
            max_keep=1,
        )

        actions = backend.propose(state, history=(), num_proposals=1)

        assert len(actions) == 1
        assert actions[0].parent_atom == 1

    def test_nonempty_molecule_without_attachment_atoms_rejects_attach_action(self):
        class FakeGenerator:
            def generate_step(self, **kwargs):
                return {
                    "action_id": list(ChemicalAction).index(
                        ChemicalAction.ADD_DONOR
                    ),
                    "fragment_id": 5,
                }

        state = DesignState(
            branch_id="B00",
            step=0,
            molecule=snapshot_from_mol(Chem.MolFromSmiles("FC(F)(F)F")),
            pocket=PocketContext(pocket_id="P001"),
        )
        backend = LocalARPlannerBackend(
            planner=FakeGenerator(),
            runtime_context_provider=lambda current: {
                "memory": torch.randn(1, 4, 8),
                "seq_tokens": [0],
                "prev_action_id": 0,
            },
            fragment_resolver=lambda token_id: "N" if token_id == 5 else None,
            max_keep=1,
        )

        assert backend.propose(state, history=(), num_proposals=1) == []

    def test_explicit_non_attachment_atom_is_rejected_without_modulo_rewrite(self):
        class FakeGenerator:
            def generate_step(self, **kwargs):
                return {
                    "action_id": list(ChemicalAction).index(
                        ChemicalAction.ADD_DONOR
                    ),
                    "fragment_id": 5,
                    "attachment_site": 0,
                }

        state = DesignState(
            branch_id="B00",
            step=0,
            molecule=snapshot_from_mol(Chem.MolFromSmiles("FC")),
            pocket=PocketContext(pocket_id="P001"),
        )
        backend = LocalARPlannerBackend(
            planner=FakeGenerator(),
            runtime_context_provider=lambda current: {
                "memory": torch.randn(1, 4, 8),
                "seq_tokens": [0],
                "prev_action_id": 0,
            },
            fragment_resolver=lambda token_id: "N" if token_id == 5 else None,
            max_keep=1,
        )

        assert backend.propose(state, history=(), num_proposals=1) == []
