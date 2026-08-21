"""Single-branch, two-call-per-round MoLego-AllAI episode runtime."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Protocol

from ..planner.allai_prompt import (
    AllAIPromptRenderer,
    allai_decision_schema,
    allai_proposal_schema,
)
from .allai_protocol import (
    AllAIDecisionResponse,
    AllAIDirective,
    AllAIProposalResponse,
)
from .protocol import BranchStatus, DesignState, MolecularAction, ProtocolValidationError


class StructuredAITransport(Protocol):
    """Provider boundary used by AllAI without provider conversation state."""

    def request_structured(
        self,
        phase: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class AllAICandidateResult:
    proposal_id: str
    accepted: bool
    state: DesignState | None
    report: dict[str, Any]
    rejection_codes: tuple[str, ...] = ()

    def to_dict(self, action: MolecularAction) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "accepted": self.accepted,
            "rejection_codes": list(self.rejection_codes),
            "action": action.to_dict(),
            "reconstructed_structure": (
                self.state.molecule.to_dict() if self.state is not None else None
            ),
            "report": self.report,
        }

    def to_ai_dict(self, action: MolecularAction) -> dict[str, Any]:
        """Return the scientific report without local-only operational details."""

        return _ai_safe_payload(self.to_dict(action))


@dataclass(frozen=True)
class AllAIRoundRecord:
    round_index: int
    proposal: AllAIProposalResponse
    candidates: tuple[AllAICandidateResult, ...]
    decision: AllAIDecisionResponse
    selected_proposal_id: str | None

    def to_dict(self) -> dict[str, Any]:
        actions = {item.proposal_id: item for item in self.proposal.actions}
        return {
            "round_index": self.round_index,
            "proposal": self.proposal.to_dict(),
            "candidates": [
                item.to_dict(actions[item.proposal_id]) for item in self.candidates
            ],
            "decision": self.decision.to_dict(),
            "selected_proposal_id": self.selected_proposal_id,
        }


@dataclass(frozen=True)
class AllAIEpisodeResult:
    final_state: DesignState
    rounds: tuple[AllAIRoundRecord, ...]
    status: str
    warnings: tuple[str, ...] = ()

    @property
    def rounds_completed(self) -> int:
        return len(self.rounds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.3",
            "status": self.status,
            "rounds_completed": self.rounds_completed,
            "final_state": self.final_state.to_dict(),
            "rounds": [item.to_dict() for item in self.rounds],
            "warnings": list(self.warnings),
        }


CandidateEvaluator = Callable[
    [DesignState, MolecularAction, int], AllAICandidateResult
]
TerminalEligibility = Callable[[DesignState], bool]


class AllAIEpisodeRunner:
    """Run exactly one proposal and one decision call per successful round."""

    def __init__(
        self,
        *,
        transport: StructuredAITransport,
        candidate_evaluator: CandidateEvaluator,
        min_rounds: int = 4,
        max_rounds: int = 8,
        renderer: AllAIPromptRenderer | None = None,
        output_dir: str | Path | None = None,
        response_retries: int = 1,
        terminal_eligibility: TerminalEligibility | None = None,
    ) -> None:
        if not 1 <= min_rounds <= max_rounds <= 8:
            raise ValueError("round limits must satisfy 1 <= min <= max <= 8")
        if response_retries not in {0, 1}:
            raise ValueError("response_retries must be 0 or 1")
        self.transport = transport
        self.candidate_evaluator = candidate_evaluator
        self.min_rounds = min_rounds
        self.max_rounds = max_rounds
        self.renderer = renderer or AllAIPromptRenderer()
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.response_retries = response_retries
        self.terminal_eligibility = terminal_eligibility

    def run(
        self,
        *,
        initial_state: DesignState,
        prompt_context: Mapping[str, Any],
    ) -> AllAIEpisodeResult:
        if initial_state.schema_version != "1.3":
            raise ProtocolValidationError("AllAI initial state requires schema 1.3")
        current = initial_state
        branch_history: list[dict[str, Any]] = []
        rounds: list[AllAIRoundRecord] = []
        warnings: list[str] = []

        for round_index in range(1, self.max_rounds + 1):
            proposal_context = dict(prompt_context)
            proposal_context.update({
                "round_index": round_index,
                "current_state": current.to_dict(),
                "branch_history": list(branch_history),
            })
            proposal_prompt = self.renderer.render_proposal(proposal_context)
            proposal = self._request_proposal(proposal_prompt)
            if proposal.round_index != round_index:
                raise ProtocolValidationError("proposal round_index does not match request")
            if any(action.branch_id != current.branch_id for action in proposal.actions):
                raise ProtocolValidationError("proposal branch_id does not match current state")
            known_residues = {
                str(item.get("residue_id"))
                for item in prompt_context.get("pocket_residues", [])
                if isinstance(item, Mapping) and item.get("residue_id")
            }
            for action in proposal.actions:
                assert action.placement_hint is not None
                unknown = set(action.placement_hint.target_residue_ids) - known_residues
                if unknown:
                    raise ProtocolValidationError(
                        "proposal placement references unknown pocket residues: "
                        + ", ".join(sorted(unknown))
                    )

            candidates = tuple(
                self.candidate_evaluator(current, action, round_index)
                for action in proposal.actions
            )
            action_by_id = {item.proposal_id: item for item in proposal.actions}
            if any(item.proposal_id not in action_by_id for item in candidates):
                raise ProtocolValidationError("candidate result references unknown proposal")
            if len({item.proposal_id for item in candidates}) != 5:
                raise ProtocolValidationError("candidate evaluator must return five results")

            decision_context = dict(prompt_context)
            decision_context.update({
                "round_index": round_index,
                "min_rounds": self.min_rounds,
                "max_rounds": self.max_rounds,
                "current_state": current.to_dict(),
                "candidate_reports": [
                    item.to_ai_dict(action_by_id[item.proposal_id])
                    for item in candidates
                ],
                "branch_history": list(branch_history),
            })
            decision_prompt = self.renderer.render_decision(decision_context)
            decision = self._request_decision(decision_prompt)
            if decision.round_index != round_index:
                raise ProtocolValidationError("decision round_index does not match request")

            selected: AllAICandidateResult | None = None
            if decision.selected_proposal_id is not None:
                selected = next(
                    (
                        item for item in candidates
                        if item.proposal_id == decision.selected_proposal_id
                    ),
                    None,
                )
                if selected is None:
                    raise ProtocolValidationError(
                        "decision selected an unknown proposal"
                    )
                if not selected.accepted or selected.state is None:
                    raise ProtocolValidationError(
                        "decision selected a hard-rejected candidate"
                    )

            directive = decision.directive
            if round_index < self.min_rounds and directive in {
                AllAIDirective.TERMINATE_SELECTED,
                AllAIDirective.TERMINATE_CURRENT,
            }:
                warnings.append(
                    f"round {round_index}: early termination overridden by min_rounds"
                )
                if selected is None:
                    selected = next(
                        (item for item in candidates if item.accepted and item.state),
                        None,
                    )
                directive = (
                    AllAIDirective.CONTINUE_SELECTED
                    if selected is not None
                    else AllAIDirective.CONTINUE_CURRENT
                )

            if round_index >= self.min_rounds:
                if (
                    directive is AllAIDirective.TERMINATE_SELECTED
                    and selected is not None
                    and selected.state is not None
                    and not self._terminal_eligible(selected.state)
                ):
                    warnings.append(
                        f"round {round_index}: terminal-ineligible selected molecule; "
                        "termination overridden"
                    )
                    directive = AllAIDirective.CONTINUE_SELECTED
                elif (
                    directive is AllAIDirective.TERMINATE_CURRENT
                    and not self._terminal_eligible(current)
                ):
                    warnings.append(
                        f"round {round_index}: terminal-ineligible current molecule; "
                        "termination overridden"
                    )
                    directive = AllAIDirective.CONTINUE_CURRENT

            if directive is AllAIDirective.CONTINUE_SELECTED and selected is None:
                raise ProtocolValidationError(
                    "CONTINUE_SELECTED requires an accepted selected candidate"
                )

            selected_id = selected.proposal_id if selected is not None else None
            record = AllAIRoundRecord(
                round_index=round_index,
                proposal=proposal,
                candidates=candidates,
                decision=decision,
                selected_proposal_id=selected_id,
            )
            rounds.append(record)
            branch_history.append({
                "round_index": round_index,
                "selected_proposal_id": selected_id,
                "directive": directive.value,
                "parent_branch_id": current.parent_branch_id,
                "branch_id": current.branch_id,
            })
            self._write_round(round_index, proposal_prompt, decision_prompt, record)

            if directive is AllAIDirective.TERMINATE_CURRENT:
                current = replace(current, status=BranchStatus.TERMINATED)
                return self._finish(current, rounds, warnings, "TERMINATED_CURRENT")
            if directive is AllAIDirective.CONTINUE_CURRENT:
                if selected is not None:
                    raise ProtocolValidationError(
                        "CONTINUE_CURRENT must not select a candidate"
                    )
                if round_index == self.max_rounds:
                    if not self._terminal_eligible(current):
                        warnings.append(
                            "max_rounds reached without a terminal-eligible molecule"
                        )
                        current = replace(current, status=BranchStatus.FAILED)
                        return self._finish(
                            current,
                            rounds,
                            warnings,
                            "NO_TERMINAL_ELIGIBLE_CANDIDATE",
                        )
                    warnings.append("max_rounds reached; current molecule terminated")
                    current = replace(current, status=BranchStatus.TERMINATED)
                    return self._finish(current, rounds, warnings, "MAX_ROUNDS")
                continue
            assert selected is not None and selected.state is not None
            current = selected.state
            if directive is AllAIDirective.TERMINATE_SELECTED:
                current = replace(current, status=BranchStatus.TERMINATED)
                return self._finish(current, rounds, warnings, "TERMINATED_SELECTED")
            if round_index == self.max_rounds:
                if not self._terminal_eligible(current):
                    warnings.append(
                        "max_rounds reached without a terminal-eligible molecule"
                    )
                    current = replace(current, status=BranchStatus.FAILED)
                    return self._finish(
                        current,
                        rounds,
                        warnings,
                        "NO_TERMINAL_ELIGIBLE_CANDIDATE",
                    )
                warnings.append("max_rounds reached; selected current candidate terminated")
                current = replace(current, status=BranchStatus.TERMINATED)
                return self._finish(current, rounds, warnings, "MAX_ROUNDS")

        raise AssertionError("bounded AllAI loop ended unexpectedly")

    def _terminal_eligible(self, state: DesignState) -> bool:
        if self.terminal_eligibility is None:
            return True
        return bool(self.terminal_eligibility(state))

    def _request_proposal(self, prompt: str) -> AllAIProposalResponse:
        error: Exception | None = None
        for _ in range(self.response_retries + 1):
            raw = self.transport.request_structured(
                "propose", prompt, allai_proposal_schema(), "molego_allai_propose_v1"
            )
            try:
                return AllAIProposalResponse.from_dict(raw)
            except ProtocolValidationError as exc:
                error = exc
        assert error is not None
        raise error

    def _request_decision(self, prompt: str) -> AllAIDecisionResponse:
        error: Exception | None = None
        for _ in range(self.response_retries + 1):
            raw = self.transport.request_structured(
                "decide", prompt, allai_decision_schema(), "molego_allai_decide_v1"
            )
            try:
                return AllAIDecisionResponse.from_dict(raw)
            except ProtocolValidationError as exc:
                error = exc
        assert error is not None
        raise error

    def _write_round(
        self,
        round_index: int,
        proposal_prompt: str,
        decision_prompt: str,
        record: AllAIRoundRecord,
    ) -> None:
        if self.output_dir is None:
            return
        round_dir = self.output_dir / f"round_{round_index:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / "proposal_prompt.txt").write_text(
            proposal_prompt, encoding="utf-8"
        )
        (round_dir / "decision_prompt.txt").write_text(
            decision_prompt, encoding="utf-8"
        )
        (round_dir / "proposal_response.json").write_text(
            json.dumps(record.proposal.to_dict(), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        (round_dir / "decision_response.json").write_text(
            json.dumps(record.decision.to_dict(), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        (round_dir / "round.json").write_text(
            json.dumps(record.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with (self.output_dir / "generation_trace.jsonl").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(
                json.dumps(record.to_dict(), ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )

    def _finish(
        self,
        state: DesignState,
        rounds: list[AllAIRoundRecord],
        warnings: list[str],
        status: str,
    ) -> AllAIEpisodeResult:
        result = AllAIEpisodeResult(
            final_state=state,
            rounds=tuple(rounds),
            status=status,
            warnings=tuple(warnings),
        )
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "generation_trace.json").write_text(
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return result


_AI_LOCAL_ONLY_KEYS = {
    "artifact_refs",
    "command",
    "error_message",
    "output_path",
    "stderr",
    "stdout",
}


def _ai_safe_payload(value: Any) -> Any:
    """Recursively remove local paths, raw tool errors and file fingerprints."""

    if isinstance(value, Mapping):
        return {
            str(key): _ai_safe_payload(item)
            for key, item in value.items()
            if str(key) not in _AI_LOCAL_ONLY_KEYS
            and str(key) != "sha256"
            and not str(key).endswith("_sha256")
        }
    if isinstance(value, (list, tuple)):
        return [_ai_safe_payload(item) for item in value]
    return value
