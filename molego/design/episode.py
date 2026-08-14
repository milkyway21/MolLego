"""Bounded branching episode runner and JSONL transcript support."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import uuid
from typing import Any, Mapping, Sequence

from ..constructor.action_executor import MolecularActionExecutor
from ..planner.backends import MolecularPlannerBackend
from .evaluation import EvaluationScheduler
from .protocol import (
    ActionObservation,
    BranchDecision,
    BranchDecisionType,
    BranchStatus,
    BuildStatus,
    DesignState,
    MolecularAction,
    ProtocolValidationError,
    Transition,
)


_EPISODE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


@dataclass(frozen=True)
class DesignEpisode:
    episode_id: str
    initial_state: DesignState
    transitions: tuple[Transition, ...]
    active_states: tuple[DesignState, ...]
    terminal_states: tuple[DesignState, ...]
    failed_states: tuple[DesignState, ...]
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "initial_state": self.initial_state.to_dict(),
            "transitions": [item.to_dict() for item in self.transitions],
            "active_states": [item.to_dict() for item in self.active_states],
            "terminal_states": [item.to_dict() for item in self.terminal_states],
            "failed_states": [item.to_dict() for item in self.failed_states],
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DesignEpisode:
        allowed = {
            "episode_id", "initial_state", "transitions", "active_states",
            "terminal_states", "failed_states", "status",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ProtocolValidationError(
                f"DesignEpisode contains unknown fields: {sorted(unknown)}"
            )
        try:
            return cls(
                episode_id=data["episode_id"],
                initial_state=DesignState.from_dict(data["initial_state"]),
                transitions=tuple(
                    Transition.from_dict(item) for item in data["transitions"]
                ),
                active_states=tuple(
                    DesignState.from_dict(item) for item in data["active_states"]
                ),
                terminal_states=tuple(
                    DesignState.from_dict(item) for item in data["terminal_states"]
                ),
                failed_states=tuple(
                    DesignState.from_dict(item) for item in data["failed_states"]
                ),
                status=data["status"],
            )
        except (KeyError, TypeError) as exc:
            raise ProtocolValidationError(f"invalid DesignEpisode: {exc}") from exc

    @classmethod
    def load_jsonl(cls, path: str | Path) -> DesignEpisode:
        path = Path(path)
        if path.stat().st_size > 100_000_000:
            raise ProtocolValidationError("episode transcript is too large")
        final: DesignEpisode | None = None
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ProtocolValidationError("invalid transcript JSON") from exc
                if not isinstance(record, dict) or "record_type" not in record:
                    raise ProtocolValidationError("invalid transcript record")
                record_type = record["record_type"]
                if record_type not in {"episode_start", "transition", "episode_end"}:
                    raise ProtocolValidationError(
                        f"unsupported transcript record_type: {record_type}"
                    )
                if record_type == "episode_end":
                    final = cls.from_dict(record["episode"])
        if final is None:
            raise ProtocolValidationError("transcript has no episode_end record")
        return final

    @classmethod
    def load_json(cls, path: str | Path) -> DesignEpisode:
        """Read and strictly validate an atomic final episode record."""
        path = Path(path)
        if path.stat().st_size > 100_000_000:
            raise ProtocolValidationError("episode record is too large")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ProtocolValidationError("invalid episode JSON") from exc
        if not isinstance(data, dict):
            raise ProtocolValidationError("episode record must be an object")
        return cls.from_dict(data)


class BranchManager:
    """Apply planner decisions while enforcing non-negotiable branch limits."""

    def __init__(self, max_active_branches: int, max_steps: int) -> None:
        if max_active_branches < 1 or max_steps < 1:
            raise ValueError("branch and step limits must be positive")
        self.max_active_branches = max_active_branches
        self.max_steps = max_steps
        self.active: dict[str, DesignState] = {}
        self.terminal: list[DesignState] = []
        self.failed: list[DesignState] = []
        self._branch_counter = 1

    def reset(self, initial_state: DesignState) -> None:
        self.active = {initial_state.branch_id: initial_state}
        self.terminal = []
        self.failed = []
        self._branch_counter = 1

    def allocate_branch_id(self) -> str:
        while True:
            candidate = f"B{self._branch_counter:04d}"
            self._branch_counter += 1
            if candidate not in self.active:
                return candidate

    def apply(
        self,
        parent_states: Sequence[DesignState],
        observations: Sequence[ActionObservation],
        decisions: Sequence[BranchDecision],
    ) -> None:
        known_ids = {obs.proposal_id for obs in observations}
        decision_map: dict[str, BranchDecision] = {}
        for decision in decisions:
            if decision.proposal_id not in known_ids:
                raise ProtocolValidationError("decision references unknown proposal")
            if decision.proposal_id in decision_map:
                raise ProtocolValidationError("duplicate branch decision")
            decision_map[decision.proposal_id] = decision

        next_active: dict[str, DesignState] = {}
        resolved_parents: set[str] = set()
        for observation in observations:
            decision = decision_map.get(observation.proposal_id)
            if decision is None or decision.decision == BranchDecisionType.DROP:
                continue
            child = observation.child_state
            if child is None:
                continue
            if decision.decision == BranchDecisionType.KEEP_TERMINATE:
                if not (
                    observation.is_terminal_eligible
                    or observation.is_eligible
                ):
                    continue
                self.terminal.append(replace(child, status=BranchStatus.TERMINATED))
                resolved_parents.add(observation.parent_branch_id)
                continue
            if not observation.is_eligible:
                continue
            if child.step >= self.max_steps:
                self.terminal.append(replace(child, status=BranchStatus.TERMINATED))
                resolved_parents.add(observation.parent_branch_id)
                continue
            if len(next_active) >= self.max_active_branches:
                continue
            next_active[child.branch_id] = child
            resolved_parents.add(observation.parent_branch_id)

        for parent in parent_states:
            if parent.branch_id not in resolved_parents:
                self.failed.append(replace(parent, status=BranchStatus.FAILED))
        self.active = next_active


class EpisodeRunner:
    """Run propose -> build -> evaluate -> decide until a bounded terminal state."""

    def __init__(
        self,
        planner: MolecularPlannerBackend,
        executor: MolecularActionExecutor,
        evaluator: EvaluationScheduler,
        max_steps: int,
        max_active_branches: int,
        max_total_proposals: int,
        proposals_per_branch: int,
        output_dir: str | Path | None = None,
        transcript_filename: str = "generation_trace.jsonl",
        terminal_state_processor: Callable[[DesignState], DesignState] | None = None,
    ) -> None:
        if max_total_proposals < 1 or proposals_per_branch < 1:
            raise ValueError("proposal limits must be positive")
        self.planner = planner
        self.executor = executor
        self.evaluator = evaluator
        self.max_total_proposals = max_total_proposals
        self.proposals_per_branch = proposals_per_branch
        self.manager = BranchManager(max_active_branches, max_steps)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        filename = Path(transcript_filename)
        if (
            filename.name != transcript_filename
            or filename.suffix != ".jsonl"
            or not _EPISODE_ID_RE.fullmatch(filename.stem)
        ):
            raise ValueError("transcript_filename must be a safe .jsonl basename")
        self.transcript_filename = transcript_filename
        self.terminal_state_processor = terminal_state_processor

    def run(self, initial_state: DesignState, episode_id: str) -> DesignEpisode:
        if not isinstance(episode_id, str) or not _EPISODE_ID_RE.fullmatch(
            episode_id
        ):
            raise ValueError("episode_id is invalid")
        transitions: list[Transition] = []
        total_proposals = 0
        transcript_path = self._start_transcript(episode_id, initial_state)
        self.manager.reset(initial_state)
        self.evaluator.reset()

        try:
            self.planner.reset(initial_state)
            while self.manager.active and total_proposals < self.max_total_proposals:
                parents = tuple(
                    self.manager.active[key] for key in sorted(self.manager.active)
                )
                proposals: list[MolecularAction] = []
                seen_ids: set[str] = set()
                transition_errors: list[str] = []
                history = tuple(transitions)
                for state in parents:
                    remaining = self.max_total_proposals - total_proposals - len(proposals)
                    if remaining <= 0:
                        break
                    requested = min(self.proposals_per_branch, remaining)
                    try:
                        proposed = list(
                            self.planner.propose(state, history, requested)
                        )
                    except Exception:
                        proposed = []
                        transition_errors.append(
                            f"planner propose failed for branch {state.branch_id}"
                        )
                    for action in proposed[:requested]:
                        try:
                            validated = MolecularAction.from_dict(action.to_dict())
                        except Exception:
                            transition_errors.append(
                                f"planner returned invalid action for branch "
                                f"{state.branch_id}"
                            )
                            continue
                        if validated.branch_id != state.branch_id:
                            transition_errors.append(
                                "planner action branch_id did not match request"
                            )
                            continue
                        if validated.proposal_id in seen_ids:
                            transition_errors.append(
                                "planner returned duplicate proposal_id"
                            )
                            continue
                        seen_ids.add(validated.proposal_id)
                        proposals.append(validated)

                observations: list[ActionObservation] = []
                candidates = []
                parents_by_id = {state.branch_id: state for state in parents}
                for action in proposals:
                    parent = parents_by_id[action.branch_id]
                    observation = self.executor.execute(
                        parent, action, self.manager.allocate_branch_id()
                    )
                    observations.append(observation)
                    candidates.append((parent, action, observation))
                evaluated = self.evaluator.evaluate_batch(candidates)

                decisions: list[BranchDecision] = []
                for state in parents:
                    branch_observations = tuple(
                        obs for obs in evaluated
                        if obs.parent_branch_id == state.branch_id
                    )
                    if not branch_observations:
                        continue
                    try:
                        proposed_decisions = list(
                            self.planner.decide(
                                state, branch_observations, history
                            )
                        )
                    except Exception:
                        transition_errors.append(
                            f"planner decide failed for branch {state.branch_id}"
                        )
                        proposed_decisions = [
                            BranchDecision(
                                proposal_id=obs.proposal_id,
                                decision=BranchDecisionType.DROP,
                                reason="planner decision failed",
                            )
                            for obs in branch_observations
                        ]
                    allowed = {obs.proposal_id for obs in branch_observations}
                    local_seen: set[str] = set()
                    for decision in proposed_decisions:
                        try:
                            validated = BranchDecision.from_dict(decision.to_dict())
                        except Exception:
                            transition_errors.append(
                                f"planner returned invalid decision for branch "
                                f"{state.branch_id}"
                            )
                            continue
                        if (
                            validated.proposal_id not in allowed
                            or validated.proposal_id in local_seen
                        ):
                            continue
                        local_seen.add(validated.proposal_id)
                        decisions.append(validated)

                transition = Transition(
                    step=len(transitions),
                    parent_states=parents,
                    proposals=tuple(proposals),
                    observations=tuple(evaluated),
                    decisions=tuple(decisions),
                    errors=tuple(transition_errors),
                )
                transitions.append(transition)
                self._append_transition(transcript_path, transition)
                self.manager.apply(parents, evaluated, decisions)
                total_proposals += len(proposals)

                if not proposals:
                    break
        finally:
            self.planner.close()

        terminal_states = self._process_terminal_states(self.manager.terminal)
        status = "COMPLETED" if terminal_states else "FAILED"
        episode = DesignEpisode(
            episode_id=episode_id,
            initial_state=initial_state,
            transitions=tuple(transitions),
            active_states=tuple(self.manager.active.values()),
            terminal_states=terminal_states,
            failed_states=tuple(self.manager.failed),
            status=status,
        )
        self._finish_transcript(transcript_path, episode)
        return episode

    def _process_terminal_states(
        self, states: Sequence[DesignState]
    ) -> tuple[DesignState, ...]:
        if self.terminal_state_processor is None:
            return tuple(states)
        processed: list[DesignState] = []
        for state in states:
            try:
                candidate = self.terminal_state_processor(state)
                self._validate_terminal_processing(state, candidate)
            except Exception:
                metadata = dict(state.metadata)
                metadata["terminal_postprocessing"] = {
                    "status": "failed",
                    "reason": "processor_error",
                }
                candidate = replace(state, metadata=metadata)
            processed.append(candidate)
        return tuple(processed)

    @staticmethod
    def _validate_terminal_processing(
        before: DesignState, after: DesignState
    ) -> None:
        if not isinstance(after, DesignState):
            raise TypeError("terminal processor must return DesignState")
        stable_state_fields = (
            "branch_id",
            "parent_branch_id",
            "step",
            "status",
            "pocket",
            "history_summary",
            "schema_version",
        )
        if any(getattr(before, name) != getattr(after, name) for name in stable_state_fields):
            raise ValueError("terminal processor changed protocol state identity")
        stable_molecule_fields = (
            "canonical_smiles",
            "atom_mapped_smiles",
            "atom_numbers",
            "bonds",
            "attachment_atoms",
        )
        if any(
            getattr(before.molecule, name) != getattr(after.molecule, name)
            for name in stable_molecule_fields
        ):
            raise ValueError("terminal processor changed molecular topology")

    def _start_transcript(self, episode_id, initial_state) -> Path | None:
        if self.output_dir is None:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / self.transcript_filename
        final_path = self.output_dir / "generation_trace.json"
        if final_path.exists():
            raise FileExistsError(final_path)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "record_type": "episode_start",
                "episode_id": episode_id,
                "initial_state": initial_state.to_dict(),
            }, ensure_ascii=False) + "\n")
        return path

    @staticmethod
    def _append_transition(path: Path | None, transition: Transition) -> None:
        if path is None:
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "record_type": "transition",
                "transition": transition.to_dict(),
            }, ensure_ascii=False) + "\n")

    @staticmethod
    def _finish_transcript(path: Path | None, episode: DesignEpisode) -> None:
        if path is None:
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "record_type": "episode_end",
                "episode": episode.to_dict(),
            }, ensure_ascii=False) + "\n")
        final_path = path.parent / "generation_trace.json"
        temporary_path = path.parent / f".{final_path.name}.{uuid.uuid4().hex}.tmp"
        try:
            with temporary_path.open("x", encoding="utf-8") as handle:
                json.dump(episode.to_dict(), handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary_path, final_path)
        finally:
            temporary_path.unlink(missing_ok=True)
