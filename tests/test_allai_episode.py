from __future__ import annotations

from dataclasses import replace
import json

from molego.core.fragment_token import ChemicalAction
from molego.design.allai_episode import (
    AllAICandidateResult,
    AllAIEpisodeRunner,
)
from molego.design.allai_protocol import DECISION_END, DECISION_START
from molego.design.allai_protocol import AllAIProposalResponse
from molego.design.protocol import (
    BranchStatus,
    DesignState,
    MolecularAction,
    MoleculeSnapshot,
    PocketContext,
)
from molego.planner.openai_transport import StructuredProviderResponse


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


class _StatefulMockTransport(_MockTransport):
    def __init__(self):
        super().__init__()
        self.state_calls = []

    def request_structured_with_state(
        self,
        phase,
        prompt,
        schema,
        schema_name,
        *,
        previous_response_id=None,
        store=False,
    ):
        payload = self.request_structured(phase, prompt, schema, schema_name)
        response_id = f"resp-{len(self.state_calls) + 1}"
        self.state_calls.append((phase, previous_response_id, store, response_id))
        return StructuredProviderResponse(
            response_id=response_id,
            payload=payload,
            model="fixture",
            usage={},
        )


class _HistoryMockTransport(_MockTransport):
    def __init__(self):
        super().__init__()
        self.history_calls = []

    def request_structured_with_history(
        self, phase, prompt, schema, schema_name, *, history
    ):
        self.history_calls.append((phase, tuple(history)))
        return self.request_structured(phase, prompt, schema, schema_name)


class _LifecycleMockTransport(_MockTransport):
    def __init__(self):
        super().__init__()
        self.begin_calls = 0

    def begin_conversation(self):
        self.begin_calls += 1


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


def test_stateful_transport_chains_proposal_and_result_only_decision_context():
    transport = _StatefulMockTransport()

    def evaluate(state, action, round_index):
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=replace(state, step=round_index),
            report={"fixed_pose_vina": {"score": -7.0}},
        )

    AllAIEpisodeRunner(
        transport=transport,
        candidate_evaluator=evaluate,
        min_rounds=1,
        max_rounds=1,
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

    assert transport.state_calls == [
        ("propose", None, True, "resp-1"),
        ("decide", "resp-1", True, "resp-2"),
    ]
    assert "POCKET:" in transport.calls[0][1]
    assert "POCKET:" not in transport.calls[1][1]
    assert "GOAL:" not in transport.calls[1][1]


def test_decision_candidate_payload_has_smiles_and_no_atom_coordinates():
    action = MolecularAction.from_dict(_action(1, 0))
    state = replace(
        _initial_state(),
        molecule=MoleculeSnapshot(
            canonical_smiles="CCO",
            atom_numbers=(6, 6, 8),
            coordinates=((0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.8, 0.0, 0.0)),
        ),
        history_summary=("frag_a",),
    )
    payload = AllAICandidateResult(
        proposal_id="R01-P0",
        accepted=True,
        state=state,
        report={"fragment_interactions": []},
    ).to_decision_ai_dict(action)

    serialized = json.dumps(payload, ensure_ascii=False)
    assert payload["structure"]["canonical_smiles"] == "CCO"
    assert payload["structure"]["placed_fragments"] == ["frag_a"]
    assert "coordinates" not in serialized
    assert "target_xyz" not in serialized
    assert "direction" not in serialized


def test_fragment_catalog_id_is_authoritative_over_provider_smiles():
    action = _action(1, 0)
    action["fragment_id"] = "brics_benzene"
    action["fragment_smiles"] = "C"
    actions = []
    for index in range(5):
        item = dict(action)
        item["proposal_id"] = f"R01-P{index}"
        actions.append(item)
    proposal = AllAIEpisodeRunner._canonicalize_fragment_actions(
        AllAIProposalResponse.from_wire_dict({
            "decision_start": DECISION_START,
            "round_index": 1,
            "actions": actions,
            "decision_end": DECISION_END,
        }),
        {},
    )

    assert all(item.fragment_id == "brics_benzene" for item in proposal.actions)
    assert all(item.fragment_smiles == "c1ccccc1" for item in proposal.actions)


def test_local_growth_coordinates_are_reconstructed_from_growth_frame():
    actions = []
    for index in range(5):
        item = _action(2, index)
        item["placement_hint"] = {
            **item["placement_hint"],
            "target_xyz": [],
            "direction": [],
        }
        item["proposal_id"] = f"R02-P{index}"
        actions.append(item)
    proposal = AllAIEpisodeRunner._canonicalize_fragment_actions(
        AllAIProposalResponse.from_wire_dict({
            "decision_start": DECISION_START,
            "round_index": 2,
            "actions": actions,
            "decision_end": DECISION_END,
        }),
        {
            "phase": "MAIN_CHAIN",
            "growth_origin": [3.0, 4.0, 5.0],
            "growth_direction": [0.0, 1.0, 0.0],
            "pocket_residues": [{
                "residue_id": "A:LEU1",
                "centroid": [3.0, 4.0, 5.0],
            }],
        },
    )

    assert all(item.placement_hint is not None for item in proposal.actions)
    assert all(item.placement_hint.target_xyz == (3.0, 5.5, 5.0) for item in proposal.actions)
    assert all(item.placement_hint.direction == (0.0, 1.0, 0.0) for item in proposal.actions)


def test_client_managed_history_preserves_first_turn_for_result_only_decision():
    transport = _HistoryMockTransport()

    def evaluate(state, action, round_index):
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=replace(state, step=round_index),
            report={"fixed_pose_vina": {"score": -7.0}},
        )

    AllAIEpisodeRunner(
        transport=transport,
        candidate_evaluator=evaluate,
        min_rounds=1,
        max_rounds=1,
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

    assert transport.history_calls[0] == ("propose", ())
    phase, history = transport.history_calls[1]
    assert phase == "decide"
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert "POCKET:" in history[0]["content"]
    assert history[1]["role"] == "assistant"
    assert '"actions"' in history[1]["content"]
    assert "POCKET:" not in transport.calls[1][1]


def test_episode_starts_a_fresh_transport_conversation():
    transport = _LifecycleMockTransport()

    def evaluate(state, action, round_index):
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=replace(state, step=round_index),
            report={},
        )

    AllAIEpisodeRunner(
        transport=transport,
        candidate_evaluator=evaluate,
        min_rounds=1,
        max_rounds=1,
    ).run(
        initial_state=_initial_state(),
        prompt_context={
            "objective": {},
            "reference": {},
            "reference_interactions": [],
            "fragment_guidance": "",
            "pocket_residues": [{"residue_id": "A:LEU1"}],
        },
    )

    assert transport.begin_calls == 1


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
                "fixed_pose_vina": {
                    "score": -7.2,
                    "delta_vs_reference": -1.1,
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
    assert all("qed=0.40" not in prompt for prompt in decision_prompts[:2])
    assert all("qed=0.40" in prompt for prompt in decision_prompts[2:])
    assert all("SCOPE=LOCAL_DECISION" in prompt for prompt in decision_prompts)
    assert all("POCKET:" not in prompt for prompt in decision_prompts)
    assert all("GOAL:" not in prompt for prompt in decision_prompts)
    assert all("CURRENT:" not in prompt for prompt in decision_prompts)
    proposal_prompts = [
        prompt for phase, prompt, _ in transport.calls if phase == "propose"
    ]
    assert len(proposal_prompts[0]) <= 10_000
    assert "SCOPE=GLOBAL_INITIAL" in proposal_prompts[0]
    assert all(len(prompt) <= 3_000 for prompt in proposal_prompts[1:])
    assert "SCOPE=LOCAL_GROWTH" in proposal_prompts[1]
    assert "GROWTH:local_frame=attachment;radius=6.00A" in proposal_prompts[1]
    assert "CURRENT_EVIDENCE:" not in proposal_prompts[1]
    assert "CURRENT_EVIDENCE:vina=-7.20,dV=-1.10,qed=0.40" in proposal_prompts[2]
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

    result = AllAIEpisodeRunner(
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
    assert result.status == "PROTOCOL_ERROR"
    assert any("unknown pocket residues" in warning for warning in result.warnings)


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


def test_sidechain_phase_starts_after_main_terminal_and_is_bounded(tmp_path):
    class SidechainTransport:
        def __init__(self):
            self.calls = []

        def request_structured(self, phase, prompt, schema, schema_name):
            self.calls.append((phase, prompt))
            first_line = prompt.splitlines()[0]
            round_index = int(first_line.split("ROUND=")[1].split("|")[0])
            sidechain = "SCOPE=GLOBAL_SIDECHAIN_REVIEW" in first_line or "phase=SIDECHAIN" in prompt
            if phase == "propose":
                actions = []
                for index in range(5):
                    action = _action(round_index, index)
                    if sidechain:
                        action["metadata"] = {
                            "phase": "SIDECHAIN",
                            "sidechain_index": 1,
                        }
                    actions.append(action)
                return {
                    "decision_start": DECISION_START,
                    "round_index": round_index,
                    "actions": actions,
                    "decision_end": DECISION_END,
                }
            if sidechain:
                return {
                    "decision_start": DECISION_START,
                    "round_index": round_index,
                    "directive": "ADD_SIDECHAIN",
                    "selected_proposal_id": f"R{round_index:02d}-P0",
                    "reason": "add one accessible sidechain",
                    "decision_end": DECISION_END,
                }
            return {
                "decision_start": DECISION_START,
                "round_index": round_index,
                "directive": (
                    "TERMINATE_SELECTED" if round_index == 4 else "CONTINUE_SELECTED"
                ),
                "selected_proposal_id": f"R{round_index:02d}-P0",
                "reason": "main chain",
                "decision_end": DECISION_END,
            }

    transport = SidechainTransport()

    def evaluate(state, action, round_index):
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=replace(
                state,
                step=round_index,
                molecule=MoleculeSnapshot(canonical_smiles="CC", atom_numbers=(6, 6)),
            ),
            report={"terminal_gate": {"eligible": True}},
        )

    result = AllAIEpisodeRunner(
        transport=transport,
        candidate_evaluator=evaluate,
        min_rounds=4,
        max_rounds=4,
        sidechain_enabled=True,
        sidechain_max_additions=1,
        sidechain_max_attempts=1,
        output_dir=tmp_path,
        terminal_eligibility=lambda state: True,
    ).run(initial_state=_initial_state(), prompt_context={
        "objective": {},
        "reference": {},
        "reference_interactions": [],
        "fragment_guidance": "",
        "pocket_residues": [{"residue_id": "A:LEU1"}],
    })

    assert result.status == "BOUNDED_STOP"
    assert result.rounds_completed == 5
    assert result.rounds[-1].phase == "SIDECHAIN"
    assert (tmp_path / "sidechain_01" / "round.json").is_file()


def test_sidechain_all_rejected_candidates_are_recorded_and_retry_current(tmp_path):
    class RejectSidechainTransport:
        def request_structured(self, phase, prompt, schema, schema_name):
            first_line = prompt.splitlines()[0]
            round_index = int(first_line.split("ROUND=")[1].split("|")[0])
            sidechain = "SCOPE=GLOBAL_SIDECHAIN_REVIEW" in first_line or "phase=SIDECHAIN" in prompt
            if phase == "propose":
                actions = [_action(round_index, index) for index in range(5)]
                if sidechain:
                    for action in actions:
                        action["metadata"] = {
                            "phase": "SIDECHAIN",
                            "sidechain_index": 1,
                        }
                return {
                    "decision_start": DECISION_START,
                    "round_index": round_index,
                    "actions": actions,
                    "decision_end": DECISION_END,
                }
            if sidechain:
                return {
                    "decision_start": DECISION_START,
                    "round_index": round_index,
                    "directive": "CONTINUE_CURRENT",
                    "selected_proposal_id": None,
                    "reason": "all sidechain candidates blocked",
                    "decision_end": DECISION_END,
                }
            return {
                "decision_start": DECISION_START,
                "round_index": round_index,
                "directive": (
                    "TERMINATE_SELECTED" if round_index == 4 else "CONTINUE_SELECTED"
                ),
                "selected_proposal_id": f"R{round_index:02d}-P0",
                "reason": "main chain",
                "decision_end": DECISION_END,
            }

    def evaluate(state, action, round_index):
        if action.metadata.get("phase") == "SIDECHAIN":
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={"pocket_ingress": {"status": "REJECT"}},
                rejection_codes=("SIDECHAIN_INGRESS_BLOCKED",),
            )
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=replace(
                state,
                step=round_index,
                molecule=MoleculeSnapshot(canonical_smiles="CC", atom_numbers=(6, 6)),
            ),
            report={"terminal_gate": {"eligible": True}},
        )

    result = AllAIEpisodeRunner(
        transport=RejectSidechainTransport(),
        candidate_evaluator=evaluate,
        min_rounds=4,
        max_rounds=4,
        sidechain_enabled=True,
        sidechain_max_additions=2,
        sidechain_max_attempts=2,
        output_dir=tmp_path,
        terminal_eligibility=lambda state: True,
    ).run(initial_state=_initial_state(), prompt_context={
        "objective": {},
        "reference": {},
        "reference_interactions": [],
        "fragment_guidance": "",
        "pocket_residues": [{"residue_id": "A:LEU1"}],
    })

    assert result.status == "SIDECHAIN_NO_VALID_CANDIDATE"
    ledger = json.loads(
        (tmp_path / "all_stage3_rejected.json").read_text(encoding="utf-8")
    )
    assert len(ledger) == 2
    assert len(ledger[0]["candidates"]) == 5
    assert result.final_state.molecule.canonical_smiles == "CC"
