"""Planner backend exposing Architect candidates to the design protocol."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..design.protocol import (
    ActionObservation,
    BranchDecision,
    BranchDecisionType,
    DesignState,
    Transition,
)
from .architect import ArchitectPlanner
from .architect_vocab import ArchitectVocabulary


class ArchitectPlannerBackend:
    """Generate one structured top-K candidate set per active branch."""

    def __init__(
        self,
        planner: ArchitectPlanner,
        vocabulary: ArchitectVocabulary,
        runtime_context_provider: Callable[[DesignState], Mapping[str, Any]],
        max_keep: int = 2,
    ) -> None:
        if max_keep < 1:
            raise ValueError("max_keep must be positive")
        self.planner = planner
        self.vocabulary = vocabulary
        self.runtime_context_provider = runtime_context_provider
        self.max_keep = max_keep
        self._proposal_counter = 0
        self._scores: dict[str, float] = {}

    def reset(self, initial_state: DesignState) -> None:
        self._proposal_counter = 0
        self._scores.clear()

    def propose(
        self,
        state: DesignState,
        history: Sequence[Transition],
        num_proposals: int,
    ) -> list:
        runtime = dict(self.runtime_context_provider(state))
        if "memory" not in runtime:
            raise ValueError("Architect runtime context requires memory")
        runtime_target_opportunities = tuple(
            runtime.pop("target_opportunity_ids", ())
        )
        candidates = self.planner.propose_candidates(
            memory=runtime.pop("memory"),
            state=state,
            vocabulary=self.vocabulary,
            num_candidates=num_proposals,
            **runtime,
        )
        actions = []
        for rank, candidate in enumerate(candidates):
            proposal_id = (
                f"P_{state.branch_id}_{state.step}_{self._proposal_counter:04d}"
            )
            self._proposal_counter += 1
            metadata = {
                "architecture": "architect",
                "candidate_rank": rank,
                "model_score": float(candidate.model_score),
                "selection_calibrated": False,
                "vocabulary_hash": self.vocabulary.vocabulary_hash,
                "architect_step": {
                    "operation": candidate.operation.value,
                    "chemical_action": candidate.chemical_action.value,
                    "fragment_id": candidate.fragment_id,
                },
            }
            action = candidate.to_action(
                proposal_id,
                state.branch_id,
                metadata=metadata,
                target_opportunity_ids=(
                    candidate.target_opportunity_ids
                    or runtime_target_opportunities
                ),
            )
            self._scores[proposal_id] = float(candidate.model_score)
            actions.append(action)
        return actions

    def decide(
        self,
        state: DesignState,
        observations: Sequence[ActionObservation],
        history: Sequence[Transition],
    ) -> list[BranchDecision]:
        terminal = {
            observation.proposal_id
            for observation in observations
            if observation.is_terminal_eligible
        }
        eligible = [
            observation for observation in observations
            if observation.is_eligible and observation.proposal_id not in terminal
        ]
        eligible.sort(
            key=lambda observation: (
                -self._scores.get(observation.proposal_id, float("-inf")),
                observation.proposal_id,
            )
        )
        keep = {
            observation.proposal_id for observation in eligible[: self.max_keep]
        }
        decisions = []
        for observation in observations:
            if observation.proposal_id in terminal:
                decision = BranchDecisionType.KEEP_TERMINATE
            elif observation.proposal_id in keep:
                decision = BranchDecisionType.KEEP_CONTINUE
            else:
                decision = BranchDecisionType.DROP
            decisions.append(BranchDecision(
                proposal_id=observation.proposal_id,
                decision=decision,
                reason="uncalibrated Architect model-prior ranking after hard gates",
            ))
        return decisions

    def close(self) -> None:
        return None
