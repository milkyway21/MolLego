from __future__ import annotations

from dataclasses import replace
import json

import pytest

from molego.core.fragment_token import ChemicalAction
from molego.design.allai_episode import (
    AllAICandidateResult,
    AllAIEpisodeRunner,
)
from molego.design.allai_protocol import DECISION_END, DECISION_START
from molego.design.protocol import (
    BranchStatus,
    DesignState,
    MoleculeSnapshot,
    PocketContext,
    ProtocolValidationError,
)


class _MockTransport:
    def __init__(self):
        self.calls = []

    def request_structured(self, phase, prompt, schema, schema_name):
        round_index = 1 + sum(1 for item in self.calls if item[0] == "decide")
        self.calls.append((phase, prompt, schema_name))
        if phase == "propose":
            return {
                "decision_start": DECISION_START,
                "round_index": round_index,
                "actions": [_action(round_index, i) for i in range(5)],
                "decision_end": DECISION_END,
            }
        directive = "CONTINUE_SELECTED" if round_index < 4 else "TERMINATE_SELECTED"
        return {
            "decision_start": DECISION_START,
            "round_index": round_index,
            "directive": directive,
            "selected_proposal_id": f"R{round_index:02d}-P0",
            "reason": "mock selection",
            "decision_end": DECISION_END,
        }


def _action(round_index, index):
    return {
        "schema_version": "1.3",
        "proposal_id": f"R{round_index:02d}-P{index}",
        "branch_id": "B0000",
        "chemical_action": ChemicalAction.ADD_HYDROPHOBIC.value,
        "operation": "ATTACH_FRAGMENT",
        "target_hotspot_id": None,
        "parent_atom": None,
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
            "target_residue_ids": ["A:LEU1"],
            "target_xyz": [0.0, 0.0, 0.0],
            "direction": [1.0, 0.0, 0.0],
            "dihedral_deg": None,
        },
        "expected_effects": [],
        "target_opportunity_ids": [],
        "expected_interaction_delta": None,
        "metadata": {},
    }


def _initial_state():
    return DesignState(
        branch_id="B0000",
        step=0,
        molecule=MoleculeSnapshot(),
        pocket=PocketContext(pocket_id="fixture"),
        schema_version="1.3",
    )


def test_single_branch_runs_two_calls_per_round_and_stops_after_four(tmp_path):
    transport = _MockTransport()

    def evaluate(state, action, round_index):
        child = replace(
            state,
            step=round_index,
            molecule=MoleculeSnapshot(canonical_smiles="C", atom_numbers=(6,)),
        )
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=child,
            report={
                "qed": 0.4,
                "meeko": {
                    "output_path": "D:/private/compound.pdbqt",
                    "sha256": "private-fingerprint",
                    "status": "SUCCESS",
                },
                "pose_scoring": {
                    "artifact_refs": ["D:/private/receptor.pdbqt"],
                    "score": -7.2,
                },
                "error_message": "D:/private/internal-error.txt",
            },
        )

    result = AllAIEpisodeRunner(
        transport=transport,
        candidate_evaluator=evaluate,
        min_rounds=4,
        max_rounds=8,
        output_dir=tmp_path,
    ).run(
        initial_state=_initial_state(),
        prompt_context={
            "objective": {"mode": "reference_druglike"},
            "reference": {},
            "reference_interactions": [],
            "fragment_guidance": "carbon fragments",
            "pocket_residues": [{"residue_id": "A:LEU1"}],
        },
    )

    assert result.rounds_completed == 4
    assert result.final_state.status == BranchStatus.TERMINATED
    assert [phase for phase, _, _ in transport.calls] == [
        "propose", "decide", "propose", "decide",
        "propose", "decide", "propose", "decide",
    ]
    assert len(result.rounds) == 4
    assert (tmp_path / "round_01" / "proposal_response.json").is_file()
    assert (tmp_path / "round_01" / "decision_response.json").is_file()
    assert len((tmp_path / "generation_trace.jsonl").read_text().splitlines()) == 4
    decision_prompts = [
        prompt for phase, prompt, _ in transport.calls if phase == "decide"
    ]
    assert all("D:/private" not in prompt for prompt in decision_prompts)
    assert all("private-fingerprint" not in prompt for prompt in decision_prompts)
    assert all('"qed":0.4' in prompt for prompt in decision_prompts)
    round_record = json.loads(
        (tmp_path / "round_01" / "round.json").read_text(encoding="utf-8")
    )
    assert round_record["candidates"][0]["report"]["meeko"]["output_path"] == (
        "D:/private/compound.pdbqt"
    )


def test_early_terminate_is_overridden_until_minimum_round():
    class EarlyStop(_MockTransport):
        def request_structured(self, phase, prompt, schema, schema_name):
            response = super().request_structured(phase, prompt, schema, schema_name)
            if phase == "decide":
                response["directive"] = "TERMINATE_SELECTED"
            return response

    def evaluate(state, action, round_index):
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=replace(state, step=round_index),
            report={},
        )

    result = AllAIEpisodeRunner(
        transport=EarlyStop(),
        candidate_evaluator=evaluate,
        min_rounds=4,
        max_rounds=4,
    ).run(initial_state=_initial_state(), prompt_context={
        "objective": {}, "reference": {}, "reference_interactions": [],
        "fragment_guidance": "", "pocket_residues": [{"residue_id": "A:LEU1"}],
    })

    assert result.rounds_completed == 4


def test_unknown_target_residue_is_rejected_before_candidate_evaluation():
    called = False

    def evaluate(state, action, round_index):
        nonlocal called
        called = True
        raise AssertionError("invalid placement must not reach evaluation")

    with pytest.raises(ProtocolValidationError, match="unknown pocket residues"):
        AllAIEpisodeRunner(
            transport=_MockTransport(),
            candidate_evaluator=evaluate,
            min_rounds=4,
            max_rounds=4,
        ).run(initial_state=_initial_state(), prompt_context={
            "objective": {}, "reference": {}, "reference_interactions": [],
            "fragment_guidance": "",
            "pocket_residues": [{"residue_id": "A:ASP2"}],
        })

    assert called is False


def test_all_rejected_candidates_can_continue_current_until_round_four():
    class RejectingTransport(_MockTransport):
        def request_structured(self, phase, prompt, schema, schema_name):
            response = super().request_structured(phase, prompt, schema, schema_name)
            if phase == "decide":
                response["directive"] = (
                    "CONTINUE_CURRENT"
                    if response["round_index"] < 4
                    else "TERMINATE_CURRENT"
                )
                response["selected_proposal_id"] = None
            return response

    def evaluate(state, action, round_index):
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=False,
            state=None,
            report={"hard_rejected": True},
            rejection_codes=("FIXTURE_REJECTION",),
        )

    initial = _initial_state()
    result = AllAIEpisodeRunner(
        transport=RejectingTransport(),
        candidate_evaluator=evaluate,
        min_rounds=4,
        max_rounds=8,
    ).run(initial_state=initial, prompt_context={
        "objective": {}, "reference": {}, "reference_interactions": [],
        "fragment_guidance": "",
        "pocket_residues": [{"residue_id": "A:LEU1"}],
    })

    assert result.rounds_completed == 4
    assert result.final_state.molecule == initial.molecule
    assert result.status == "TERMINATED_CURRENT"


def test_terminal_ineligible_selection_keeps_growing_until_eligible():
    class AlwaysStop(_MockTransport):
        def request_structured(self, phase, prompt, schema, schema_name):
            response = super().request_structured(phase, prompt, schema, schema_name)
            if phase == "decide":
                response["directive"] = "TERMINATE_SELECTED"
            return response

    def evaluate(state, action, round_index):
        eligible = round_index >= 5
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=replace(
                state,
                step=round_index,
                metadata={"allai_terminal_gate": {"eligible": eligible}},
            ),
            report={"terminal_gate": {"eligible": eligible}},
        )

    result = AllAIEpisodeRunner(
        transport=AlwaysStop(),
        candidate_evaluator=evaluate,
        min_rounds=4,
        max_rounds=8,
        terminal_eligibility=lambda state: bool(
            state.metadata.get("allai_terminal_gate", {}).get("eligible")
        ),
    ).run(initial_state=_initial_state(), prompt_context={
        "objective": {}, "reference": {}, "reference_interactions": [],
        "fragment_guidance": "", "pocket_residues": [{"residue_id": "A:LEU1"}],
    })

    assert result.rounds_completed == 5
    assert result.status == "TERMINATED_SELECTED"
    assert any("terminal-ineligible" in warning for warning in result.warnings)


def test_max_rounds_without_terminal_eligible_molecule_is_failure():
    def evaluate(state, action, round_index):
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=replace(
                state,
                step=round_index,
                metadata={"allai_terminal_gate": {"eligible": False}},
            ),
            report={"terminal_gate": {"eligible": False}},
        )

    result = AllAIEpisodeRunner(
        transport=_MockTransport(),
        candidate_evaluator=evaluate,
        min_rounds=4,
        max_rounds=4,
        terminal_eligibility=lambda state: bool(
            state.metadata.get("allai_terminal_gate", {}).get("eligible")
        ),
    ).run(initial_state=_initial_state(), prompt_context={
        "objective": {}, "reference": {}, "reference_interactions": [],
        "fragment_guidance": "", "pocket_residues": [{"residue_id": "A:LEU1"}],
    })

    assert result.status == "NO_TERMINAL_ELIGIBLE_CANDIDATE"
    assert result.final_state.status == BranchStatus.FAILED
