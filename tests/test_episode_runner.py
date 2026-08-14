"""End-to-end branching design episode tests."""

from __future__ import annotations

from dataclasses import replace

import pytest
from rdkit import Chem

from molego.constructor.action_executor import (
    MolecularActionExecutor,
    snapshot_from_mol,
)
from molego.core.fragment_token import ChemicalAction
from molego.design.episode import DesignEpisode, EpisodeRunner
from molego.design.evaluation import (
    EvaluationScheduler,
    EvaluationTool,
    RDKitPropertiesTool,
    RDKitStructureTool,
    ToolEvaluationOutcome,
)
from molego.design.protocol import (
    BranchDecision,
    BranchDecisionType,
    BuildStatus,
    DesignState,
    GraphOperation,
    MolecularAction,
    PocketContext,
    Measurement,
)
from molego.planner.backends import ScriptedPlannerBackend


def _initial_state() -> DesignState:
    return DesignState(
        branch_id="B00",
        step=0,
        molecule=snapshot_from_mol(Chem.MolFromSmiles("CC")),
        pocket=PocketContext(pocket_id="P001"),
    )


def _propose(state, history, num_proposals):
    if state.step > 0:
        return [
            MolecularAction(
                proposal_id=f"P_TERM_{state.branch_id}",
                branch_id=state.branch_id,
                chemical_action=ChemicalAction.TERMINATE,
                operation=GraphOperation.TERMINATE,
            )
        ]
    fragments = (
        (ChemicalAction.ADD_DONOR, "N"),
        (ChemicalAction.ADD_ACCEPTOR, "O"),
        (ChemicalAction.ADD_HYDROPHOBIC, "F"),
    )
    return [
        MolecularAction(
            proposal_id=f"P{index}",
            branch_id=state.branch_id,
            chemical_action=chemical_action,
            operation=GraphOperation.ATTACH_FRAGMENT,
            parent_atom=1,
            fragment_smiles=smiles,
        )
        for index, (chemical_action, smiles) in enumerate(fragments)
    ][:num_proposals]


def _decide(state, observations, history):
    decisions = []
    for observation in observations:
        if observation.build_status == BuildStatus.TERMINATED:
            decision = BranchDecisionType.KEEP_TERMINATE
        elif observation.is_eligible:
            decision = BranchDecisionType.KEEP_CONTINUE
        else:
            decision = BranchDecisionType.DROP
        decisions.append(
            BranchDecision(
                proposal_id=observation.proposal_id,
                decision=decision,
                reason="scripted test decision",
            )
        )
    return decisions


class TestEpisodeRunner:
    def test_terminal_states_are_postprocessed_before_transcript_is_finalized(
        self, tmp_path
    ):
        processed_branches = []

        def terminal_processor(state):
            processed_branches.append(state.branch_id)
            return replace(
                state,
                metadata={**state.metadata, "stage4": {"status": "refined"}},
            )

        episode = EpisodeRunner(
            planner=ScriptedPlannerBackend(_propose, _decide),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler([RDKitStructureTool()]),
            max_steps=3,
            max_active_branches=2,
            max_total_proposals=20,
            proposals_per_branch=3,
            output_dir=tmp_path,
            terminal_state_processor=terminal_processor,
        ).run(_initial_state(), episode_id="E_STAGE4")

        assert processed_branches == [
            state.branch_id for state in episode.terminal_states
        ]
        assert all(
            state.metadata["stage4"]["status"] == "refined"
            for state in episode.terminal_states
        )
        replayed = DesignEpisode.load_json(tmp_path / "generation_trace.json")
        assert replayed.terminal_states == episode.terminal_states

    def test_branching_episode_is_bounded_and_replayable(self, tmp_path):
        planner = ScriptedPlannerBackend(_propose, _decide)
        runner = EpisodeRunner(
            planner=planner,
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler(
                [RDKitStructureTool(), RDKitPropertiesTool()]
            ),
            max_steps=3,
            max_active_branches=2,
            max_total_proposals=20,
            proposals_per_branch=3,
            output_dir=tmp_path,
        )

        episode = runner.run(_initial_state(), episode_id="E_TEST")

        assert not episode.active_states
        assert len(episode.terminal_states) == 2
        assert len(episode.transitions) == 2
        smiles = {
            state.molecule.canonical_smiles for state in episode.terminal_states
        }
        assert len(smiles) == 2
        assert all(state.status.value == "TERMINATED" for state in episode.terminal_states)

        loaded = DesignEpisode.load_jsonl(tmp_path / "generation_trace.jsonl")
        assert loaded.episode_id == episode.episode_id
        assert loaded.transitions == episode.transitions
        assert loaded.terminal_states == episode.terminal_states

        final = DesignEpisode.load_json(tmp_path / "generation_trace.json")
        assert final == episode

    def test_transcript_rejects_path_ids_and_existing_evidence(self, tmp_path):
        def build_runner():
            return EpisodeRunner(
                planner=ScriptedPlannerBackend(_propose, _decide),
                executor=MolecularActionExecutor(),
                evaluator=EvaluationScheduler([RDKitStructureTool()]),
                max_steps=2,
                max_active_branches=1,
                max_total_proposals=4,
                proposals_per_branch=1,
                output_dir=tmp_path,
            )

        with pytest.raises(ValueError, match="episode_id"):
            build_runner().run(_initial_state(), episode_id="../escape")

        build_runner().run(_initial_state(), episode_id="E_ONCE")
        with pytest.raises(FileExistsError):
            build_runner().run(_initial_state(), episode_id="E_TWICE")

    def test_trace_readers_reject_unknown_records_and_overwrite(self, tmp_path):
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"record_type":"unexpected"}\n', encoding="utf-8")
        with pytest.raises(Exception, match="record_type"):
            DesignEpisode.load_jsonl(bad)

        final = tmp_path / "generation_trace.json"
        final.write_text("{}", encoding="utf-8")
        runner = EpisodeRunner(
            planner=ScriptedPlannerBackend(_propose, _decide),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler([RDKitStructureTool()]),
            max_steps=2,
            max_active_branches=1,
            max_total_proposals=4,
            proposals_per_branch=1,
            output_dir=tmp_path,
        )
        with pytest.raises(FileExistsError):
            runner.run(_initial_state(), episode_id="E_NO_OVERWRITE")

    def test_invalid_planner_keep_cannot_resurrect_failed_candidate(self):
        def propose_invalid(state, history, num_proposals):
            return [
                MolecularAction(
                    proposal_id="P_BAD",
                    branch_id=state.branch_id,
                    chemical_action=ChemicalAction.ADD_DONOR,
                    operation=GraphOperation.ATTACH_FRAGMENT,
                    parent_atom=99,
                    fragment_smiles="N",
                )
            ]

        def keep_invalid(state, observations, history):
            return [
                BranchDecision(
                    proposal_id="P_BAD",
                    decision=BranchDecisionType.KEEP_CONTINUE,
                )
            ]

        episode = EpisodeRunner(
            planner=ScriptedPlannerBackend(propose_invalid, keep_invalid),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler([RDKitStructureTool()]),
            max_steps=2,
            max_active_branches=2,
            max_total_proposals=5,
            proposals_per_branch=1,
        ).run(_initial_state(), episode_id="E_FAIL")

        assert not episode.active_states
        assert not episode.terminal_states
        assert episode.failed_states[0].branch_id == "B00"

    def test_three_proposals_with_one_hard_rejection_leave_two_branches(
        self,
        tmp_path,
    ):
        class RejectFluorineTool(EvaluationTool):
            name = "reject_fluorine"
            version = "test"
            tier = 0
            required = True

            def evaluate(self, parent_state, action, child_state):
                rejected = "F" in (child_state.molecule.canonical_smiles or "")
                return ToolEvaluationOutcome(
                    measurements={
                        "is_valid": Measurement(value=not rejected),
                    },
                    candidate_accepted=not rejected,
                    rejection_code=("TEST_HARD_REJECTION" if rejected else None),
                )

        seen_observations = []

        def keep_everything(state, observations, history):
            seen_observations.extend(observations)
            return [
                BranchDecision(
                    proposal_id=observation.proposal_id,
                    decision=BranchDecisionType.KEEP_CONTINUE,
                    reason="planner intentionally tries to keep every candidate",
                )
                for observation in observations
            ]

        episode = EpisodeRunner(
            planner=ScriptedPlannerBackend(_propose, keep_everything),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler([RejectFluorineTool()]),
            max_steps=1,
            max_active_branches=3,
            max_total_proposals=3,
            proposals_per_branch=3,
            output_dir=tmp_path,
        ).run(_initial_state(), episode_id="E_THREE_TO_TWO")

        assert len(seen_observations) == 3
        assert sum(observation.is_eligible for observation in seen_observations) == 2
        assert len(episode.terminal_states) == 2
        assert {
            state.molecule.canonical_smiles for state in episode.terminal_states
        } == {"CCN", "CCO"}
        rejected = next(
            observation
            for observation in episode.transitions[0].observations
            if observation.proposal_id == "P2"
        )
        assert rejected.tool_results[0].rejection_code == "TEST_HARD_REJECTION"
        replayed = DesignEpisode.load_json(tmp_path / "generation_trace.json")
        replayed_rejection = next(
            observation
            for observation in replayed.transitions[0].observations
            if observation.proposal_id == "P2"
        )
        assert replayed_rejection.tool_results[0].candidate_accepted is False

    def test_planner_can_drop_one_of_three_eligible_candidates(self):
        def choose_two(state, observations, history):
            return [
                BranchDecision(
                    proposal_id=observation.proposal_id,
                    decision=(
                        BranchDecisionType.DROP
                        if observation.proposal_id == "P2"
                        else BranchDecisionType.KEEP_CONTINUE
                    ),
                    reason="planner soft selection",
                )
                for observation in observations
            ]

        episode = EpisodeRunner(
            planner=ScriptedPlannerBackend(_propose, choose_two),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler([RDKitStructureTool()]),
            max_steps=1,
            max_active_branches=3,
            max_total_proposals=3,
            proposals_per_branch=3,
        ).run(_initial_state(), episode_id="E_PLANNER_TWO")

        assert all(
            observation.is_eligible
            for observation in episode.transitions[0].observations
        )
        assert len(episode.terminal_states) == 2
        assert {
            state.molecule.canonical_smiles for state in episode.terminal_states
        } == {"CCN", "CCO"}

    def test_keep_terminate_cannot_bypass_required_tool_failure(self):
        class RequiredFailureTool:
            name = "required_failure"
            version = "test"
            tier = 0
            required = True

            def evaluate(self, parent_state, action, child_state):
                raise RuntimeError("failure detail")

        def keep_terminated(state, observations, history):
            return [
                BranchDecision(
                    proposal_id=observation.proposal_id,
                    decision=BranchDecisionType.KEEP_TERMINATE,
                )
                for observation in observations
            ]

        episode = EpisodeRunner(
            planner=ScriptedPlannerBackend(_propose, keep_terminated),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler([RequiredFailureTool()]),
            max_steps=2,
            max_active_branches=1,
            max_total_proposals=3,
            proposals_per_branch=1,
        ).run(_initial_state(), episode_id="E_REQUIRED_FAIL")

        assert not episode.terminal_states
        assert episode.failed_states[0].branch_id == "B00"

    def test_terminate_action_cannot_bypass_required_tool_failure(self):
        class RequiredFailureTool:
            name = "required_failure"
            version = "test"
            tier = 0
            required = True

            def evaluate(self, parent_state, action, child_state):
                raise RuntimeError("failure detail")

        def propose_terminate(state, history, num_proposals):
            return [
                MolecularAction(
                    proposal_id="P_TERM",
                    branch_id=state.branch_id,
                    chemical_action=ChemicalAction.TERMINATE,
                    operation=GraphOperation.TERMINATE,
                )
            ]

        def keep_terminate(state, observations, history):
            return [
                BranchDecision(
                    proposal_id="P_TERM",
                    decision=BranchDecisionType.KEEP_TERMINATE,
                )
            ]

        episode = EpisodeRunner(
            planner=ScriptedPlannerBackend(propose_terminate, keep_terminate),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler([RequiredFailureTool()]),
            max_steps=2,
            max_active_branches=1,
            max_total_proposals=1,
            proposals_per_branch=1,
        ).run(_initial_state(), episode_id="E_TERM_GATE")

        assert not episode.terminal_states
        assert episode.failed_states[0].branch_id == "B00"

    def test_planner_failure_is_preserved_in_transition(self):
        def fail_propose(state, history, num_proposals):
            raise RuntimeError("provider-private detail")

        episode = EpisodeRunner(
            planner=ScriptedPlannerBackend(fail_propose, _decide),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler([RDKitStructureTool()]),
            max_steps=2,
            max_active_branches=1,
            max_total_proposals=2,
            proposals_per_branch=1,
        ).run(_initial_state(), episode_id="E_PLANNER_FAIL")

        assert episode.transitions[0].errors == (
            "planner propose failed for branch B00",
        )
        assert "provider-private detail" not in str(episode.to_dict())
