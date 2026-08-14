"""Unified MoLego design protocol contract tests."""

from __future__ import annotations

import json

import pytest

from molego.design import ToolEvaluationOutcome
from molego.core.fragment_token import ChemicalAction
from molego.design.protocol import (
    ActionObservation,
    BranchDecision,
    BranchDecisionType,
    BuildStatus,
    DesignState,
    GraphOperation,
    HotspotSnapshot,
    InteractionFamily,
    InteractionOpportunitySnapshot,
    InteractionStateDelta,
    LigandRole,
    Measurement,
    MolecularAction,
    MoleculeSnapshot,
    PlacementMode,
    PocketContext,
    OpportunityStatus,
    ProtocolValidationError,
    ToolResult,
    ToolStatus,
    Transition,
    operation_for_action,
)


def _state() -> DesignState:
    return DesignState(
        branch_id="B00",
        step=0,
        molecule=MoleculeSnapshot(
            canonical_smiles="CC",
            atom_numbers=(6, 6),
            bonds=((0, 1, 1),),
            coordinates=((0.0, 0.0, 0.0), (1.5, 0.0, 0.0)),
            attachment_atoms=(1,),
            properties={"mw": 30.07},
        ),
        pocket=PocketContext(
            pocket_id="P001",
            hotspots=(
                HotspotSnapshot(
                    hotspot_id="H01",
                    hotspot_type="HBOND_ACCEPTOR",
                    position=(2.0, 0.0, 0.0),
                    priority=0.8,
                ),
            ),
        ),
    )


class TestProtocolSerialization:
    def test_design_state_json_round_trip(self):
        state = _state()

        payload = state.to_dict()
        encoded = json.dumps(payload)
        restored = DesignState.from_dict(json.loads(encoded))

        assert restored == state
        assert "tensor" not in encoded.lower()

    def test_v12_opportunity_and_action_delta_round_trip(self):
        opportunity = InteractionOpportunitySnapshot(
            opportunity_id="O01",
            interaction_family=InteractionFamily.DIRECT_HBOND,
            required_ligand_role=LigandRole.HBOND_DONOR,
            position=(2.0, 0.0, 0.0),
            direction=(1.0, 0.0, 0.0),
            probability=0.85,
            supporting_residues=("A:ASP42",),
            supporting_atoms=("A:ASP:42::OD1",),
            preferred_geometry={"distance_A": [2.6, 3.2]},
            expected_xp_utility_mean=-1.2,
            expected_xp_utility_std=0.3,
            status=OpportunityStatus.UNSATISFIED,
            free_radius_A=1.8,
            path_bottleneck_radius_A=1.5,
            evidence={"source": "GLIDE_XP", "pose_count": 4},
        )
        delta = InteractionStateDelta(
            formed_interaction_ids=("I01",),
            preserved_interaction_ids=("I00",),
            lost_interaction_ids=(),
            emergent_opportunity_ids=("O02",),
            expected_score_delta=-0.8,
            score_semantics="GLIDE_SCORE_DELTA",
            uncertainty=0.2,
        )
        action = MolecularAction(
            proposal_id="P01",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_DONOR,
            operation=GraphOperation.ATTACH_FRAGMENT,
            fragment_smiles="N",
            target_opportunity_ids=("O01",),
            expected_interaction_delta=delta,
        )
        state = DesignState(
            branch_id="B00",
            step=0,
            molecule=MoleculeSnapshot(),
            pocket=PocketContext(pocket_id="P001", opportunities=(opportunity,)),
        )

        restored_state = DesignState.from_dict(state.to_dict())
        restored_action = MolecularAction.from_dict(action.to_dict())

        assert restored_state == state
        assert restored_action == action
        assert restored_action.expected_interaction_delta == delta

    def test_v11_state_remains_readable_without_v12_fields(self):
        payload = _state().to_dict()
        payload["schema_version"] = "1.1"
        payload["pocket"].pop("opportunities")

        restored = DesignState.from_dict(payload)

        assert restored.schema_version == "1.1"
        assert restored.pocket.opportunities == ()
        assert "opportunities" not in restored.to_dict()["pocket"]

    def test_interaction_delta_rejects_same_id_as_formed_and_lost(self):
        shared_ids = ("I01",)

        with pytest.raises(ProtocolValidationError, match="must be disjoint"):
            InteractionStateDelta(
                formed_interaction_ids=shared_ids,
                lost_interaction_ids=shared_ids,
            )

    def test_observation_preserves_measurement_provenance(self):
        result = ToolResult(
            tool_name="rdkit_properties",
            tool_version="2026.03.4",
            tier=0,
            status=ToolStatus.SUCCESS,
            measurements={
                "mw": Measurement(value=44.1, unit="Da", is_surrogate=False)
            },
            duration_ms=2.5,
        )
        observation = ActionObservation(
            proposal_id="P00",
            parent_branch_id="B00",
            child_branch_id="B01",
            build_status=BuildStatus.SUCCESS,
            child_state=_state(),
            tool_results=(result,),
            deltas={"mw": 14.03},
        )

        restored = ActionObservation.from_dict(observation.to_dict())

        assert restored.tool_results[0].measurements["mw"].unit == "Da"
        assert restored.is_eligible

    def test_required_tool_rejection_is_ineligible_and_round_trips(self):
        result = ToolResult(
            tool_name="geometry_constraints",
            tool_version="1",
            tier=1,
            status=ToolStatus.SUCCESS,
            is_required=True,
            candidate_accepted=False,
            rejection_code="GEOMETRY_CONSTRAINT_VIOLATION",
            measurements={"violation_count": Measurement(value=1, unit="count")},
        )
        observation = ActionObservation(
            proposal_id="P00",
            parent_branch_id="B00",
            child_branch_id="B01",
            build_status=BuildStatus.SUCCESS,
            child_state=_state(),
            tool_results=(result,),
        )

        restored = ActionObservation.from_dict(observation.to_dict())

        assert not restored.hard_gates_passed
        assert not restored.is_eligible
        assert restored.tool_results[0].rejection_code == (
            "GEOMETRY_CONSTRAINT_VIOLATION"
        )

    def test_legacy_tool_result_defaults_to_candidate_accepted(self):
        payload = ToolResult(
            tool_name="legacy_tool",
            tool_version="1",
            tier=0,
            status=ToolStatus.SUCCESS,
            is_required=True,
        ).to_dict()
        payload.pop("candidate_accepted")
        payload.pop("rejection_code")

        restored = ToolResult.from_dict(payload)

        assert restored.candidate_accepted
        assert restored.rejection_code is None

    def test_rejected_tool_result_requires_rejection_code(self):
        with pytest.raises(ProtocolValidationError, match="rejection_code"):
            ToolResult(
                tool_name="geometry_constraints",
                tool_version="1",
                tier=1,
                status=ToolStatus.SUCCESS,
                candidate_accepted=False,
            )

    def test_accepting_tool_result_rejects_stale_rejection_code(self):
        with pytest.raises(ProtocolValidationError, match="rejection_code"):
            ToolResult(
                tool_name="geometry_constraints",
                tool_version="1",
                tier=1,
                status=ToolStatus.SUCCESS,
                candidate_accepted=True,
                rejection_code="STALE_REJECTION",
            )

    def test_tool_evaluation_outcome_is_public_contract(self):
        outcome = ToolEvaluationOutcome(
            measurements={"is_valid": Measurement(value=True)},
        )

        assert outcome.candidate_accepted

    def test_legacy_terminal_without_child_deserializes_but_is_not_eligible(self):
        observation = ActionObservation(
            proposal_id="P_TERM",
            parent_branch_id="B00",
            child_branch_id=None,
            build_status=BuildStatus.TERMINATED,
            child_state=None,
        )

        restored = ActionObservation.from_dict(observation.to_dict())

        assert restored.build_status == BuildStatus.TERMINATED
        assert not restored.is_terminal_eligible


class TestMolecularActionContract:
    @pytest.mark.parametrize("action", list(ChemicalAction))
    def test_every_legacy_action_has_an_operation(self, action):
        operation = operation_for_action(action)
        assert isinstance(operation, GraphOperation)

    def test_attach_action_validates_required_fragment(self):
        with pytest.raises(ProtocolValidationError, match="fragment_smiles"):
            MolecularAction(
                proposal_id="P00",
                branch_id="B00",
                chemical_action=ChemicalAction.ADD_DONOR,
                operation=GraphOperation.ATTACH_FRAGMENT,
            )

    def test_external_payload_rejects_unknown_fields(self):
        payload = {
            "proposal_id": "P00",
            "branch_id": "B00",
            "chemical_action": "add_donor",
            "operation": "ATTACH_FRAGMENT",
            "fragment_smiles": "N",
            "fragment_atom": 0,
            "shell_command": "Remove-Item -Recurse D:\\\\MolLego",
        }

        with pytest.raises(ProtocolValidationError, match="unknown fields"):
            MolecularAction.from_dict(payload)

    def test_terminate_has_no_graph_edit_payload(self):
        action = MolecularAction(
            proposal_id="P99",
            branch_id="B00",
            chemical_action=ChemicalAction.TERMINATE,
            operation=GraphOperation.TERMINATE,
        )
        assert MolecularAction.from_dict(action.to_dict()) == action

    def test_v12_fusion_requires_and_round_trips_explicit_fragment_edge(self):
        action = MolecularAction(
            proposal_id="P_FUSE",
            branch_id="B00",
            chemical_action=ChemicalAction.FUSE_RING,
            operation=GraphOperation.FUSE_RING,
            fragment_smiles="C1CCC1",
            target_ring_atoms=(0, 1),
            fragment_ring_atoms=(2, 3),
        )

        restored = MolecularAction.from_dict(action.to_dict())

        assert restored.fragment_ring_atoms == (2, 3)
        assert restored.schema_version == "1.2"

    def test_v11_fusion_rejects_implicit_fragment_edge(self):
        with pytest.raises(ProtocolValidationError, match="fragment_ring_atoms"):
            MolecularAction(
                proposal_id="P_FUSE",
                branch_id="B00",
                chemical_action=ChemicalAction.FUSE_RING,
                operation=GraphOperation.FUSE_RING,
                fragment_smiles="C1CCC1",
                target_ring_atoms=(0, 1),
            )

    def test_v10_fusion_remains_readable_without_explicit_fragment_edge(self):
        payload = {
            "schema_version": "1.0",
            "proposal_id": "P_FUSE_OLD",
            "branch_id": "B00",
            "chemical_action": "fuse_ring",
            "operation": "FUSE_RING",
            "fragment_smiles": "C1CCC1",
            "fragment_atom": 0,
            "target_ring_atoms": [0, 1],
        }

        restored = MolecularAction.from_dict(payload)

        assert restored.schema_version == "1.0"
        assert restored.fragment_ring_atoms == ()


class TestTransitionContract:
    def test_transition_round_trip(self):
        state = _state()
        action = MolecularAction(
            proposal_id="P00",
            branch_id="B00",
            chemical_action=ChemicalAction.ADD_HYDROPHOBIC,
            operation=GraphOperation.ATTACH_FRAGMENT,
            parent_atom=1,
            fragment_smiles="C",
            fragment_atom=0,
            bond_type=1,
            placement_mode=PlacementMode.TEMPLATE,
        )
        observation = ActionObservation(
            proposal_id="P00",
            parent_branch_id="B00",
            child_branch_id="B01",
            build_status=BuildStatus.SUCCESS,
            child_state=state,
        )
        decision = BranchDecision(
            proposal_id="P00",
            decision=BranchDecisionType.KEEP_CONTINUE,
            reason="best valid candidate",
        )
        transition = Transition(
            step=0,
            parent_states=(state,),
            proposals=(action,),
            observations=(observation,),
            decisions=(decision,),
        )

        restored = Transition.from_dict(transition.to_dict())

        assert restored == transition
