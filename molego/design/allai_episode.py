"""Single-branch, two-call-per-round MoLego-AllAI episode runtime."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import hashlib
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
    """Minimum provider boundary; stateful transports are detected at runtime."""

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

    def to_decision_ai_dict(self, action: MolecularAction) -> dict[str, Any]:
        """Return the compact second-turn payload without absolute coordinates."""

        molecule = self.state.molecule if self.state is not None else None
        action_payload = {
            "proposal_id": action.proposal_id,
            "operation": action.operation.value,
            "chemical_action": action.chemical_action.value,
            "fragment_id": action.fragment_id,
            "fragment_smiles": action.fragment_smiles,
            "parent_atom": action.parent_atom,
            "secondary_atom": action.secondary_atom,
            "placement_mode": action.placement_mode.value,
            "target_residue_ids": (
                list(action.placement_hint.target_residue_ids)
                if action.placement_hint is not None else []
            ),
            "phase": action.metadata.get("phase", "MAIN_CHAIN"),
            "sidechain_index": action.metadata.get("sidechain_index"),
        }
        report = self.report if isinstance(self.report, Mapping) else {}
        fragment_interactions = _decision_interactions(
            report.get("fragment_interactions", [])
        )
        if not fragment_interactions:
            fragment_interactions = _decision_interactions(
                report.get("residue_interactions", [])
            )
        compact_report: dict[str, Any] = {
            "stage3_status": (
                report.get("stage3", {}).get("status")
                if isinstance(report.get("stage3"), Mapping) else None
            ),
            "stage3_failure": _compact_stage3_failure_for_decision(report),
            "pocket_ingress": _compact_ingress_for_decision(report.get("pocket_ingress")),
            "fragment_interactions": fragment_interactions,
            "residue_interactions": _decision_interactions(
                report.get("residue_interactions", [])
            ),
        }
        for key in (
            "qed", "sa", "fixed_pose_vina", "structure_energy", "lilly",
            "pains", "lipinski", "terminal_gate", "reference",
        ):
            if key in report:
                compact_report[key] = report[key]
        return {
            "proposal_id": self.proposal_id,
            "accepted": self.accepted,
            "rejection_codes": list(self.rejection_codes),
            "structure": {
                "canonical_smiles": molecule.canonical_smiles if molecule else None,
                "placed_fragments": list(self.state.history_summary[-20:])
                if self.state is not None else [],
            },
            "action": action_payload,
            "report": _ai_safe_payload(compact_report),
        }


@dataclass(frozen=True)
class AllAIRoundRecord:
    round_index: int
    proposal: AllAIProposalResponse
    candidates: tuple[AllAICandidateResult, ...]
    decision: AllAIDecisionResponse
    selected_proposal_id: str | None
    phase: str = "MAIN_CHAIN"

    def to_dict(self) -> dict[str, Any]:
        actions = {item.proposal_id: item for item in self.proposal.actions}
        return {
            "phase": self.phase,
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
        sidechain_enabled: bool = False,
        sidechain_max_additions: int = 8,
        sidechain_max_attempts: int = 8,
    ) -> None:
        if not 1 <= min_rounds <= max_rounds <= 8:
            raise ValueError("round limits must satisfy 1 <= min <= max <= 8")
        if response_retries not in {0, 1}:
            raise ValueError("response_retries must be 0 or 1")
        if not 1 <= sidechain_max_additions <= 8:
            raise ValueError("sidechain_max_additions must be in [1, 8]")
        if not sidechain_max_additions <= sidechain_max_attempts <= 8:
            raise ValueError("sidechain_max_attempts must cover sidechain additions")
        self.transport = transport
        self.candidate_evaluator = candidate_evaluator
        self.min_rounds = min_rounds
        self.max_rounds = max_rounds
        self.renderer = renderer or AllAIPromptRenderer()
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.response_retries = response_retries
        self.terminal_eligibility = terminal_eligibility
        self.sidechain_enabled = sidechain_enabled
        self.sidechain_max_additions = sidechain_max_additions
        self.sidechain_max_attempts = sidechain_max_attempts

    def run(
        self,
        *,
        initial_state: DesignState,
        prompt_context: Mapping[str, Any],
        resume_state: DesignState | None = None,
        resume_round_index: int = 0,
        resume_current_report: Mapping[str, Any] | None = None,
        resume_growth_origin: Sequence[float] = (),
        resume_growth_direction: Sequence[float] = (),
        resume_last_selected_action: str = "none",
    ) -> AllAIEpisodeResult:
        if initial_state.schema_version != "1.3":
            raise ProtocolValidationError("AllAI initial state requires schema 1.3")
        if resume_state is not None:
            if resume_state.schema_version != "1.3":
                raise ProtocolValidationError(
                    "AllAI resume state requires schema 1.3"
                )
            if not 1 <= resume_round_index < self.max_rounds:
                raise ProtocolValidationError(
                    "resume_round_index must be in [1, max_rounds-1]"
                )
        elif resume_round_index != 0:
            raise ProtocolValidationError(
                "resume_round_index requires resume_state"
            )
        begin_conversation = getattr(self.transport, "begin_conversation", None)
        if callable(begin_conversation):
            begin_conversation()
        current = resume_state or initial_state
        start_round = resume_round_index + 1 if resume_state is not None else 1
        branch_history: list[dict[str, Any]] = []
        rounds: list[AllAIRoundRecord] = []
        warnings: list[str] = []
        current_report: Mapping[str, Any] = dict(resume_current_report or {})
        growth_origin: list[float] = [float(value) for value in resume_growth_origin]
        growth_direction: list[float] = [float(value) for value in resume_growth_direction]
        last_selected_action = resume_last_selected_action
        conversation_response_id: str | None = None
        conversation_history: list[dict[str, str]] = []
        rejection_ledger: list[dict[str, Any]] = []
        main_candidate_success = resume_state is not None

        for round_index in range(start_round, self.max_rounds + 1):
            proposal_context = dict(prompt_context)
            proposal_context.update({
                "round_index": round_index,
                "current_state": current.to_dict(),
                "branch_history": list(branch_history),
                "prompt_scope": (
                    "GLOBAL_INITIAL" if round_index == 1 else "LOCAL_GROWTH"
                ),
                "current_report": current_report,
                "growth_origin": growth_origin,
                "growth_direction": growth_direction,
                "last_selected_action": last_selected_action,
            })
            proposal_prompt = self.renderer.render_proposal(proposal_context)
            try:
                proposal, conversation_response_id = self._request_proposal(
                    proposal_prompt,
                    expected_round_index=round_index,
                    expected_branch_id=current.branch_id,
                    previous_response_id=conversation_response_id,
                    conversation_history=conversation_history,
                )
            except ProtocolValidationError as exc:
                warnings.append(
                    f"round {round_index}: proposal protocol error; "
                    f"CONTINUE_CURRENT ({str(exc)[:240]})"
                )
                rejection_ledger.append({
                    "phase": "MAIN_CHAIN",
                    "round_index": round_index,
                    "protocol_error": str(exc)[:500],
                    "directive": AllAIDirective.CONTINUE_CURRENT.value,
                    "candidates": [],
                })
                self._write_rejection_ledger(rejection_ledger)
                if round_index == self.max_rounds:
                    current = replace(current, status=BranchStatus.TERMINATED)
                    return self._finish(current, rounds, warnings, "PROTOCOL_ERROR")
                continue
            proposal = self._canonicalize_fragment_actions(
                proposal, proposal_context
            )
            if proposal.round_index != round_index:
                error = "proposal round_index does not match request"
                warnings.append(
                    f"round {round_index}: {error}; CONTINUE_CURRENT"
                )
                rejection_ledger.append({
                    "phase": "MAIN_CHAIN",
                    "round_index": round_index,
                    "protocol_error": error,
                    "directive": AllAIDirective.CONTINUE_CURRENT.value,
                    "candidates": [],
                })
                self._write_rejection_ledger(rejection_ledger)
                if round_index == self.max_rounds:
                    current = replace(current, status=BranchStatus.TERMINATED)
                    return self._finish(current, rounds, warnings, "PROTOCOL_ERROR")
                continue
            if any(action.branch_id != current.branch_id for action in proposal.actions):
                error = "proposal branch_id does not match current state"
                warnings.append(
                    f"round {round_index}: {error}; CONTINUE_CURRENT"
                )
                rejection_ledger.append({
                    "phase": "MAIN_CHAIN",
                    "round_index": round_index,
                    "protocol_error": error,
                    "directive": AllAIDirective.CONTINUE_CURRENT.value,
                    "candidates": [],
                })
                self._write_rejection_ledger(rejection_ledger)
                if round_index == self.max_rounds:
                    current = replace(current, status=BranchStatus.TERMINATED)
                    return self._finish(current, rounds, warnings, "PROTOCOL_ERROR")
                continue
            known_residues = {
                str(item.get("residue_id"))
                for item in prompt_context.get("pocket_residues", [])
                if isinstance(item, Mapping) and item.get("residue_id")
            }
            try:
                for action in proposal.actions:
                    assert action.placement_hint is not None
                    unknown = set(action.placement_hint.target_residue_ids) - known_residues
                    if unknown:
                        raise ProtocolValidationError(
                            "proposal placement references unknown pocket residues: "
                            + ", ".join(sorted(unknown))
                        )
            except ProtocolValidationError as exc:
                warnings.append(
                    f"round {round_index}: proposal placement protocol error; "
                    f"CONTINUE_CURRENT ({str(exc)[:240]})"
                )
                rejection_ledger.append({
                    "phase": "MAIN_CHAIN",
                    "round_index": round_index,
                    "protocol_error": str(exc)[:500],
                    "directive": AllAIDirective.CONTINUE_CURRENT.value,
                    "candidates": [],
                })
                self._write_rejection_ledger(rejection_ledger)
                if round_index == self.max_rounds:
                    current = replace(current, status=BranchStatus.TERMINATED)
                    return self._finish(current, rounds, warnings, "PROTOCOL_ERROR")
                continue

            candidates = tuple(
                self._evaluate_candidate(current, action, round_index)
                for action in proposal.actions
            )
            main_candidate_success = any(
                item.accepted and item.state is not None for item in candidates
            )
            action_by_id = {item.proposal_id: item for item in proposal.actions}
            if any(item.proposal_id not in action_by_id for item in candidates):
                raise ProtocolValidationError("candidate result references unknown proposal")
            if len({item.proposal_id for item in candidates}) != 5:
                raise ProtocolValidationError("candidate evaluator must return five results")
            if all(not item.accepted for item in candidates):
                rejection_ledger.append(self._build_rejection_ledger_entry(
                    phase="MAIN_CHAIN",
                    round_index=round_index,
                    candidates=candidates,
                    action_by_id=action_by_id,
                    prior_ledger=rejection_ledger,
                ))

            # Deliberately whitelist the second-turn payload. The provider keeps
            # the first-turn conversation context, so pocket coordinates, goal,
            # and the pre-edit structure must not be repeated here.
            decision_context = {
                "round_index": round_index,
                "prompt_scope": "LOCAL_DECISION",
                "min_rounds": self.min_rounds,
                "max_rounds": self.max_rounds,
                "rejection_ledger": list(rejection_ledger),
                "candidate_reports": [
                    item.to_decision_ai_dict(action_by_id[item.proposal_id])
                    for item in candidates
                ],
            }
            decision_prompt = self.renderer.render_decision(decision_context)
            try:
                decision, conversation_response_id = self._request_decision(
                    decision_prompt,
                    previous_response_id=conversation_response_id,
                    conversation_history=conversation_history,
                )
            except ProtocolValidationError as exc:
                warnings.append(
                    f"round {round_index}: decision protocol error; "
                    f"CONTINUE_CURRENT ({str(exc)[:240]})"
                )
                decision = self._continue_current_decision(
                    round_index, f"protocol error: {str(exc)[:240]}"
                )
            if decision.round_index != round_index:
                warnings.append(
                    f"round {round_index}: decision round index mismatch; "
                    "CONTINUE_CURRENT"
                )
                decision = self._continue_current_decision(
                    round_index, "decision round_index does not match request"
                )
            elif decision.phase not in {None, "MAIN_CHAIN"}:
                warnings.append(
                    f"round {round_index}: decision phase mismatch; CONTINUE_CURRENT"
                )
                decision = self._continue_current_decision(
                    round_index, "decision phase does not match MAIN_CHAIN"
                )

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
                    warnings.append(
                        f"round {round_index}: decision selected an unknown proposal; "
                        "CONTINUE_CURRENT"
                    )
                    decision = replace(
                        decision,
                        directive=AllAIDirective.CONTINUE_CURRENT,
                        selected_proposal_id=None,
                        reason=(decision.reason + " [unknown proposal id]")[:2000],
                    )
                if selected is not None and (not selected.accepted or selected.state is None):
                    warnings.append(
                        f"round {round_index}: rejected proposal selection overridden"
                    )
                    selected = None
                    decision = replace(
                        decision,
                        directive=AllAIDirective.CONTINUE_CURRENT,
                        selected_proposal_id=None,
                        reason=(decision.reason + " [runtime rejected hard-gate selection]")[:2000],
                    )

            directive = decision.directive
            if directive in {
                AllAIDirective.ADD_SIDECHAIN,
                AllAIDirective.STOP_SIDECHAIN,
                AllAIDirective.BOUNDED_STOP,
            }:
                warnings.append(
                    f"round {round_index}: sidechain directive ignored during main chain"
                )
                directive = (
                    AllAIDirective.CONTINUE_SELECTED
                    if selected is not None
                    else AllAIDirective.CONTINUE_CURRENT
                )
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
                warnings.append(
                    f"round {round_index}: CONTINUE_SELECTED missing accepted candidate; "
                    "CONTINUE_CURRENT"
                )
                directive = AllAIDirective.CONTINUE_CURRENT
                decision = replace(
                    decision,
                    directive=directive,
                    selected_proposal_id=None,
                    reason=(decision.reason + " [missing accepted candidate]")[:2000],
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
            self._write_rejection_ledger(rejection_ledger)

            if directive is AllAIDirective.TERMINATE_CURRENT:
                if (
                    self.sidechain_enabled
                    and round_index >= self.min_rounds
                    and main_candidate_success
                ):
                    return self._run_sidechain(
                        current=replace(current, status=BranchStatus.ACTIVE),
                        prompt_context=prompt_context,
                        rounds=rounds,
                        warnings=warnings,
                        branch_history=branch_history,
                        current_report=current_report,
                        growth_origin=growth_origin,
                        growth_direction=growth_direction,
                        last_selected_action=last_selected_action,
                        conversation_response_id=conversation_response_id,
                        conversation_history=conversation_history,
                        rejection_ledger=rejection_ledger,
                        main_candidate_success=main_candidate_success,
                    )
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
                    if self.sidechain_enabled and main_candidate_success:
                        return self._run_sidechain(
                            current=replace(current, status=BranchStatus.ACTIVE),
                            prompt_context=prompt_context,
                            rounds=rounds,
                            warnings=warnings,
                            branch_history=branch_history,
                            current_report=current_report,
                            growth_origin=growth_origin,
                            growth_direction=growth_direction,
                            last_selected_action=last_selected_action,
                            conversation_response_id=conversation_response_id,
                            conversation_history=conversation_history,
                            rejection_ledger=rejection_ledger,
                            main_candidate_success=main_candidate_success,
                        )
                    warnings.append("max_rounds reached; current molecule terminated")
                    current = replace(current, status=BranchStatus.TERMINATED)
                    return self._finish(current, rounds, warnings, "MAX_ROUNDS")
                continue
            assert selected is not None and selected.state is not None
            selected_action = action_by_id[selected.proposal_id]
            current_report = selected.report
            assert selected_action.placement_hint is not None
            growth_origin = list(selected_action.placement_hint.target_xyz)
            growth_direction = list(selected_action.placement_hint.direction)
            last_selected_action = json.dumps({
                "proposal_id": selected_action.proposal_id,
                "operation": selected_action.operation.value,
                "fragment_smiles": selected_action.fragment_smiles,
                "parent_atom": selected_action.parent_atom,
                "target_residue_ids": list(
                    selected_action.placement_hint.target_residue_ids
                ),
                "phase": selected_action.metadata.get("phase", "MAIN_CHAIN"),
            }, ensure_ascii=False, separators=(",", ":"))
            current = selected.state
            if directive is AllAIDirective.TERMINATE_SELECTED:
                if (
                    self.sidechain_enabled
                    and round_index >= self.min_rounds
                    and main_candidate_success
                ):
                    return self._run_sidechain(
                        current=replace(current, status=BranchStatus.ACTIVE),
                        prompt_context=prompt_context,
                        rounds=rounds,
                        warnings=warnings,
                        branch_history=branch_history,
                        current_report=current_report,
                        growth_origin=growth_origin,
                        growth_direction=growth_direction,
                        last_selected_action=last_selected_action,
                        conversation_response_id=conversation_response_id,
                        conversation_history=conversation_history,
                        rejection_ledger=rejection_ledger,
                        main_candidate_success=main_candidate_success,
                    )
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
                if self.sidechain_enabled and main_candidate_success:
                    return self._run_sidechain(
                        current=replace(current, status=BranchStatus.ACTIVE),
                        prompt_context=prompt_context,
                        rounds=rounds,
                        warnings=warnings,
                        branch_history=branch_history,
                        current_report=current_report,
                        growth_origin=growth_origin,
                        growth_direction=growth_direction,
                        last_selected_action=last_selected_action,
                        conversation_response_id=conversation_response_id,
                        conversation_history=conversation_history,
                        rejection_ledger=rejection_ledger,
                        main_candidate_success=main_candidate_success,
                    )
                warnings.append("max_rounds reached; selected current candidate terminated")
                current = replace(current, status=BranchStatus.TERMINATED)
                return self._finish(current, rounds, warnings, "MAX_ROUNDS")

        raise AssertionError("bounded AllAI loop ended unexpectedly")

    def _run_sidechain(
        self,
        *,
        current: DesignState,
        prompt_context: Mapping[str, Any],
        rounds: list[AllAIRoundRecord],
        warnings: list[str],
        branch_history: list[dict[str, Any]],
        current_report: Mapping[str, Any],
        growth_origin: list[float],
        growth_direction: list[float],
        last_selected_action: str,
        conversation_response_id: str | None,
        conversation_history: list[dict[str, str]],
        rejection_ledger: list[dict[str, Any]],
        main_candidate_success: bool,
    ) -> AllAIEpisodeResult:
        """Run one-fragment-at-a-time sidechain decisions after main-chain stop."""

        if not main_candidate_success:
            warnings.append(
                "sidechain transition denied: no main-chain candidate passed all hard gates"
            )
            current = replace(current, status=BranchStatus.TERMINATED)
            return self._finish(current, rounds, warnings, "MAIN_CHAIN_NO_VALID_CANDIDATE")

        sidechain_round = 0
        sidechain_additions = 0
        while sidechain_round < self.sidechain_max_attempts:
            sidechain_round += 1
            proposal_context = dict(prompt_context)
            proposal_context.update({
                "round_index": sidechain_round,
                "phase": "SIDECHAIN",
                "sidechain_index": sidechain_additions + 1,
                "current_state": current.to_dict(),
                "branch_history": list(branch_history),
                "prompt_scope": (
                    "GLOBAL_SIDECHAIN_REVIEW"
                    if sidechain_round == 1 else "LOCAL_GROWTH"
                ),
                "current_report": current_report,
                "growth_origin": growth_origin,
                "growth_direction": growth_direction,
                "last_selected_action": last_selected_action,
                "rejection_ledger": list(rejection_ledger),
            })
            proposal_prompt = self.renderer.render_proposal(proposal_context)
            try:
                proposal, conversation_response_id = self._request_proposal(
                    proposal_prompt,
                    expected_round_index=sidechain_round,
                    expected_branch_id=current.branch_id,
                    previous_response_id=conversation_response_id,
                    conversation_history=conversation_history,
                )
            except ProtocolValidationError as exc:
                warnings.append(
                    f"sidechain round {sidechain_round}: proposal protocol error; "
                    f"CONTINUE_CURRENT ({str(exc)[:240]})"
                )
                rejection_ledger.append({
                    "phase": "SIDECHAIN",
                    "round_index": sidechain_round,
                    "protocol_error": str(exc)[:500],
                    "directive": AllAIDirective.CONTINUE_CURRENT.value,
                    "candidates": [],
                })
                self._write_rejection_ledger(rejection_ledger)
                continue
            proposal = self._canonicalize_fragment_actions(
                proposal, proposal_context
            )
            if proposal.round_index != sidechain_round:
                warnings.append(
                    f"sidechain round {sidechain_round}: proposal round index mismatch; "
                    "CONTINUE_CURRENT"
                )
                rejection_ledger.append({
                    "phase": "SIDECHAIN",
                    "round_index": sidechain_round,
                    "protocol_error": "proposal round_index does not match request",
                    "directive": AllAIDirective.CONTINUE_CURRENT.value,
                    "candidates": [],
                })
                self._write_rejection_ledger(rejection_ledger)
                continue
            if any(action.branch_id != current.branch_id for action in proposal.actions):
                warnings.append(
                    f"sidechain round {sidechain_round}: proposal branch mismatch; "
                    "CONTINUE_CURRENT"
                )
                rejection_ledger.append({
                    "phase": "SIDECHAIN",
                    "round_index": sidechain_round,
                    "protocol_error": "proposal branch_id does not match current state",
                    "directive": AllAIDirective.CONTINUE_CURRENT.value,
                    "candidates": [],
                })
                self._write_rejection_ledger(rejection_ledger)
                continue
            actions = []
            for action in proposal.actions:
                metadata = dict(action.metadata)
                metadata.setdefault("phase", "SIDECHAIN")
                metadata.setdefault("sidechain_index", sidechain_additions + 1)
                actions.append(replace(action, metadata=metadata))
            proposal = replace(proposal, actions=tuple(actions))
            known_residues = {
                str(item.get("residue_id"))
                for item in prompt_context.get("pocket_residues", [])
                if isinstance(item, Mapping) and item.get("residue_id")
            }
            try:
                for action in proposal.actions:
                    if action.metadata.get("phase") != "SIDECHAIN":
                        raise ProtocolValidationError(
                            "sidechain proposal action must declare phase SIDECHAIN"
                        )
                    if action.placement_hint is None:
                        raise ProtocolValidationError(
                            "sidechain action requires placement_hint"
                        )
                    unknown = set(action.placement_hint.target_residue_ids) - known_residues
                    if unknown:
                        raise ProtocolValidationError(
                            "proposal placement references unknown pocket residues: "
                            + ", ".join(sorted(unknown))
                        )
            except ProtocolValidationError as exc:
                warnings.append(
                    f"sidechain round {sidechain_round}: proposal placement protocol error; "
                    f"CONTINUE_CURRENT ({str(exc)[:240]})"
                )
                rejection_ledger.append({
                    "phase": "SIDECHAIN",
                    "round_index": sidechain_round,
                    "protocol_error": str(exc)[:500],
                    "directive": AllAIDirective.CONTINUE_CURRENT.value,
                    "candidates": [],
                })
                self._write_rejection_ledger(rejection_ledger)
                continue

            evaluation_round = self.max_rounds + sidechain_round
            candidates = tuple(
                self._evaluate_candidate(current, action, evaluation_round)
                for action in proposal.actions
            )
            action_by_id = {item.proposal_id: item for item in proposal.actions}
            if len({item.proposal_id for item in candidates}) != 5:
                raise ProtocolValidationError("candidate evaluator must return five results")
            if all(not item.accepted for item in candidates):
                rejection_ledger.append(self._build_rejection_ledger_entry(
                    phase="SIDECHAIN",
                    round_index=sidechain_round,
                    candidates=candidates,
                    action_by_id=action_by_id,
                    prior_ledger=rejection_ledger,
                ))

            decision_context = {
                "round_index": sidechain_round,
                "phase": "SIDECHAIN",
                "prompt_scope": (
                    "GLOBAL_SIDECHAIN_REVIEW" if sidechain_round == 1
                    else "LOCAL_DECISION"
                ),
                "min_rounds": self.min_rounds,
                "max_rounds": self.max_rounds,
                "candidate_reports": [
                    item.to_decision_ai_dict(action_by_id[item.proposal_id])
                    for item in candidates
                ],
                "rejection_ledger": list(rejection_ledger),
            }
            decision_prompt = self.renderer.render_decision(decision_context)
            try:
                decision, conversation_response_id = self._request_decision(
                    decision_prompt,
                    previous_response_id=conversation_response_id,
                    conversation_history=conversation_history,
                )
            except ProtocolValidationError as exc:
                warnings.append(
                    f"sidechain round {sidechain_round}: decision protocol error; "
                    f"CONTINUE_CURRENT ({str(exc)[:240]})"
                )
                decision = self._continue_current_decision(
                    sidechain_round, f"protocol error: {str(exc)[:240]}"
                )
            if decision.round_index != sidechain_round:
                warnings.append(
                    f"sidechain round {sidechain_round}: decision round index mismatch; "
                    "CONTINUE_CURRENT"
                )
                decision = self._continue_current_decision(
                    sidechain_round, "decision round_index does not match request"
                )
            elif decision.phase not in {None, "SIDECHAIN"}:
                warnings.append(
                    f"sidechain round {sidechain_round}: decision phase mismatch; "
                    "CONTINUE_CURRENT"
                )
                decision = self._continue_current_decision(
                    sidechain_round, "decision phase does not match SIDECHAIN"
                )
            elif decision.sidechain_index not in {
                None, sidechain_additions + 1
            }:
                warnings.append(
                    f"sidechain round {sidechain_round}: sidechain index mismatch; "
                    "CONTINUE_CURRENT"
                )
                decision = self._continue_current_decision(
                    sidechain_round, "decision sidechain_index does not match request"
                )
            selected = None
            if decision.selected_proposal_id is not None:
                selected = next(
                    (item for item in candidates
                     if item.proposal_id == decision.selected_proposal_id),
                    None,
                )
                if selected is None:
                    warnings.append(
                        f"sidechain round {sidechain_round}: decision selected an unknown "
                        "proposal; CONTINUE_CURRENT"
                    )
                    decision = replace(
                        decision,
                        directive=AllAIDirective.CONTINUE_CURRENT,
                        selected_proposal_id=None,
                        reason=(decision.reason + " [unknown proposal id]")[:2000],
                    )
                if selected is not None and (not selected.accepted or selected.state is None):
                    warnings.append(
                        f"sidechain round {sidechain_round}: rejected selection overridden"
                    )
                    selected = None
                    decision = replace(
                        decision,
                        directive=AllAIDirective.CONTINUE_CURRENT,
                        selected_proposal_id=None,
                        reason=(decision.reason + " [runtime rejected hard-gate selection]")[:2000],
                    )

            directive = decision.directive
            if all(not item.accepted for item in candidates) and directive is not AllAIDirective.CONTINUE_CURRENT:
                warnings.append(
                    f"sidechain round {sidechain_round}: all candidates rejected; "
                    "directive forced to CONTINUE_CURRENT"
                )
                directive = AllAIDirective.CONTINUE_CURRENT
                selected = None
                decision = replace(
                    decision,
                    directive=directive,
                    selected_proposal_id=None,
                    reason=(decision.reason + " [all candidates hard-rejected]")[:2000],
                )
            if directive is AllAIDirective.TERMINATE_SELECTED:
                directive = AllAIDirective.STOP_SIDECHAIN
            elif directive is AllAIDirective.TERMINATE_CURRENT:
                directive = AllAIDirective.STOP_SIDECHAIN
            elif (
                directive is AllAIDirective.BOUNDED_STOP
                and sidechain_additions < self.sidechain_max_additions
            ):
                warnings.append(
                    f"sidechain round {sidechain_round}: premature BOUNDED_STOP "
                    "overridden to CONTINUE_CURRENT"
                )
                directive = AllAIDirective.CONTINUE_CURRENT
            if directive in {AllAIDirective.CONTINUE_SELECTED, AllAIDirective.ADD_SIDECHAIN}:
                if selected is None:
                    directive = AllAIDirective.CONTINUE_CURRENT
                else:
                    selected_action = action_by_id[selected.proposal_id]
                    current = selected.state
                    current_report = selected.report
                    sidechain_additions += 1
                    assert selected_action.placement_hint is not None
                    growth_origin = list(selected_action.placement_hint.target_xyz)
                    growth_direction = list(selected_action.placement_hint.direction)
                    last_selected_action = json.dumps({
                        "proposal_id": selected_action.proposal_id,
                        "operation": selected_action.operation.value,
                        "fragment_smiles": selected_action.fragment_smiles,
                        "parent_atom": selected_action.parent_atom,
                        "target_residue_ids": list(
                            selected_action.placement_hint.target_residue_ids
                        ),
                        "phase": "SIDECHAIN",
                    }, ensure_ascii=False, separators=(",", ":"))
                    if sidechain_additions >= self.sidechain_max_additions:
                        directive = AllAIDirective.BOUNDED_STOP

            selected_id = selected.proposal_id if selected is not None else None
            record = AllAIRoundRecord(
                round_index=sidechain_round,
                proposal=proposal,
                candidates=candidates,
                decision=decision,
                selected_proposal_id=selected_id,
                phase="SIDECHAIN",
            )
            rounds.append(record)
            branch_history.append({
                "phase": "SIDECHAIN",
                "round_index": sidechain_round,
                "selected_proposal_id": selected_id,
                "directive": directive.value,
                "parent_branch_id": current.parent_branch_id,
                "branch_id": current.branch_id,
            })
            self._write_round(
                sidechain_round, proposal_prompt, decision_prompt, record,
                phase="SIDECHAIN",
            )
            self._write_rejection_ledger(rejection_ledger)

            if directive in {AllAIDirective.STOP_SIDECHAIN, AllAIDirective.BOUNDED_STOP}:
                current = replace(current, status=BranchStatus.TERMINATED)
                status = directive.value
                return self._finish(current, rounds, warnings, status)
            if directive is AllAIDirective.CONTINUE_CURRENT:
                if sidechain_round >= self.sidechain_max_attempts:
                    current = replace(current, status=BranchStatus.TERMINATED)
                    return self._finish(
                        current, rounds, warnings, "SIDECHAIN_NO_VALID_CANDIDATE"
                    )
                continue

        current = replace(current, status=BranchStatus.TERMINATED)
        return self._finish(current, rounds, warnings, "SIDECHAIN_NO_VALID_CANDIDATE")

    def _terminal_eligible(self, state: DesignState) -> bool:
        if self.terminal_eligibility is None:
            return True
        return bool(self.terminal_eligibility(state))

    def _evaluate_candidate(
        self,
        state: DesignState,
        action: MolecularAction,
        round_index: int,
    ) -> AllAICandidateResult:
        """Apply protocol-level fragment hard gates before construction."""

        catalog_status = action.metadata.get("fragment_catalog_status")
        if catalog_status in {"UNKNOWN_ID", "UNREGISTERED_SMILES"}:
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={
                    "error_code": "FRAGMENT_NOT_IN_CATALOG",
                    "stage3": {
                        "status": "NOT_RUN",
                        "reason": "fragment catalog validation failed",
                    },
                    "pocket_ingress": {
                        "status": "SKIPPED",
                        "reason_code": None,
                        "reason": "not_reached_before_stage3",
                    },
                },
                rejection_codes=("FRAGMENT_NOT_IN_CATALOG",),
            )
        return self.candidate_evaluator(state, action, round_index)

    @staticmethod
    def _continue_current_decision(
        round_index: int,
        reason: str,
    ) -> AllAIDecisionResponse:
        """Create the safe fallback directive used after protocol errors."""

        return AllAIDecisionResponse(
            round_index=round_index,
            directive=AllAIDirective.CONTINUE_CURRENT,
            selected_proposal_id=None,
            reason=reason[:2_000],
        )

    @staticmethod
    def _action_fingerprint(action: MolecularAction) -> str:
        """Hash the fragment/anchor/direction combination without raw pose data."""

        placement = action.placement_hint
        payload = {
            "fragment_id": action.fragment_id,
            "fragment_smiles": action.fragment_smiles,
            "parent_atom": action.parent_atom,
            "secondary_atom": action.secondary_atom,
            "target_residue_ids": (
                list(placement.target_residue_ids) if placement is not None else []
            ),
            "direction": (
                [round(float(value), 3) for value in placement.direction]
                if placement is not None else None
            ),
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:24]

    @classmethod
    def _build_rejection_ledger_entry(
        cls,
        *,
        phase: str,
        round_index: int,
        candidates: tuple[AllAICandidateResult, ...],
        action_by_id: Mapping[str, MolecularAction],
        prior_ledger: list[dict[str, Any]],
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for candidate in candidates:
            action = action_by_id[candidate.proposal_id]
            report = candidate.report if isinstance(candidate.report, Mapping) else {}
            ingress = report.get("pocket_ingress", {})
            ingress = ingress if isinstance(ingress, Mapping) else {}
            clash = report.get("pocket_clash", {})
            clash = clash if isinstance(clash, Mapping) else {}
            fingerprint = cls._action_fingerprint(action)
            duplicate_count = 1 + sum(
                1
                for previous in prior_ledger
                for previous_candidate in previous.get("candidates", [])
                if isinstance(previous_candidate, Mapping)
                and previous_candidate.get("fingerprint") == fingerprint
            )
            rows.append({
                "proposal_id": candidate.proposal_id,
                "rejection_codes": list(candidate.rejection_codes),
                "fragment_id": action.fragment_id,
                "fragment_smiles": action.fragment_smiles,
                "parent_atom": action.parent_atom,
                "secondary_atom": action.secondary_atom,
                "target_residue_ids": (
                    list(action.placement_hint.target_residue_ids)
                    if action.placement_hint is not None else []
                ),
                "fingerprint": fingerprint,
                "duplicate_count": duplicate_count,
                "stage3_status": (
                    report.get("stage3", {}).get("status")
                    if isinstance(report.get("stage3"), Mapping) else None
                ),
                "ingress_status": ingress.get("status"),
                "ingress_rejection_code": ingress.get("reason_code"),
                "blocked_at_distance_A": ingress.get("blocked_at_distance_A"),
                "minimum_clearance_A": ingress.get("minimum_clearance_A"),
                "blocking_residue": ingress.get("blocking_residue"),
                "pocket_clash_count": clash.get("clash_count"),
                "chemical_failure_codes": [
                    code for code in candidate.rejection_codes
                    if code not in {
                        "STAGE3_HARD_CONSTRAINT_REJECTED",
                        "STAGE3_POST_REPAIR_REJECTED",
                        "SIDECHAIN_INGRESS_BLOCKED",
                        "SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE",
                        "POCKET_CLASH_HARD_REJECTED",
                    }
                ],
            })
        return {
            "phase": phase,
            "round_index": round_index,
            "candidate_count": len(rows),
            "candidates": rows,
        }

    @staticmethod
    def _canonicalize_fragment_actions(
        proposal: AllAIProposalResponse,
        prompt_context: Mapping[str, Any],
    ) -> AllAIProposalResponse:
        """Resolve provider fragment IDs against the repository vocabulary.

        The provider may repeat a SMILES for readability, but the ID is the
        authority.  A mismatching SMILES is replaced by the catalog value;
        unknown IDs/unregistered SMILES are marked on the action so the
        pipeline can reject only that candidate without mutating the parent.
        """

        catalog = prompt_context.get("fragment_catalog", [])
        if not isinstance(catalog, (list, tuple)) or not catalog:
            try:
                from ..planner.fragment_database import build_allai_fragment_catalog

                catalog = build_allai_fragment_catalog(limit=48)
            except Exception:
                catalog = []
        by_id: dict[str, str] = {}
        by_smiles: dict[str, tuple[str, str]] = {}
        for item in catalog:
            if not isinstance(item, Mapping):
                continue
            fragment_id = item.get("fragment_id")
            smiles = item.get("smiles")
            if not isinstance(fragment_id, str) or not isinstance(smiles, str):
                continue
            by_id[fragment_id] = smiles
            by_smiles.setdefault(smiles, (fragment_id, smiles))
        phase = str(prompt_context.get("phase", "MAIN_CHAIN"))
        sidechain_index = prompt_context.get("sidechain_index")
        expected_sidechain_index = (
            int(sidechain_index)
            if isinstance(sidechain_index, int) and not isinstance(sidechain_index, bool)
            else None
        )
        known_residues = [
            item for item in prompt_context.get("pocket_residues", [])
            if isinstance(item, Mapping) and isinstance(item.get("residue_id"), str)
        ]
        growth_origin = _as_point(prompt_context.get("growth_origin"))
        growth_direction = _as_point(prompt_context.get("growth_direction"))
        reference_coordinates = [
            value for value in prompt_context.get("reference", {}).get("coordinates", [])
            if isinstance(value, (list, tuple)) and len(value) == 3
        ] if isinstance(prompt_context.get("reference"), Mapping) else []

        def fallback_origin() -> tuple[float, float, float]:
            if growth_origin is not None:
                return growth_origin
            if reference_coordinates:
                return tuple(
                    sum(float(value[axis]) for value in reference_coordinates)
                    / len(reference_coordinates)
                    for axis in range(3)
                )
            if known_residues:
                centroids = [
                    item.get("centroid") for item in known_residues
                    if isinstance(item.get("centroid"), (list, tuple))
                    and len(item.get("centroid")) == 3
                ]
                if centroids:
                    return tuple(
                        sum(float(value[axis]) for value in centroids)
                        / len(centroids)
                        for axis in range(3)
                    )
            return (0.0, 0.0, 0.0)

        def fallback_direction(values: tuple[float, float, float]) -> tuple[float, float, float]:
            norm = sum(float(value) * float(value) for value in values) ** 0.5
            if norm > 1.0e-8:
                return tuple(float(value) / norm for value in values)
            if growth_direction is not None:
                norm = sum(float(value) * float(value) for value in growth_direction) ** 0.5
                if norm > 1.0e-8:
                    return tuple(float(value) / norm for value in growth_direction)
            return (1.0, 0.0, 0.0)

        actions: list[MolecularAction] = []
        for action in proposal.actions:
            metadata = dict(action.metadata)
            metadata.setdefault("phase", phase)
            if phase == "SIDECHAIN" and expected_sidechain_index is not None:
                metadata["sidechain_index"] = expected_sidechain_index
            elif phase == "MAIN_CHAIN":
                metadata.setdefault("sidechain_index", 0)
            fragment_id = action.fragment_id
            fragment_smiles = action.fragment_smiles
            if fragment_id is not None:
                expected_smiles = by_id.get(str(fragment_id))
                if expected_smiles is None:
                    metadata["fragment_catalog_status"] = "UNKNOWN_ID"
                else:
                    if fragment_smiles != expected_smiles:
                        metadata["fragment_catalog_status"] = "RESOLVED"
                    fragment_smiles = expected_smiles
            elif isinstance(fragment_smiles, str):
                resolved = by_smiles.get(fragment_smiles)
                if resolved is None:
                    metadata["fragment_catalog_status"] = "UNREGISTERED_SMILES"
                else:
                    fragment_id, fragment_smiles = resolved
                    metadata["fragment_catalog_status"] = "RESOLVED"
            placement_hint = action.placement_hint
            if placement_hint is not None:
                target_ids = tuple(placement_hint.target_residue_ids)
                if not target_ids and known_residues:
                    origin = fallback_origin()
                    def residue_centroid(item: Mapping[str, Any]) -> tuple[float, float, float]:
                        centroid = _as_point(item.get("centroid"))
                        return centroid if centroid is not None else origin
                    target_ids = (
                        min(
                            known_residues,
                            key=lambda item: sum(
                                (residue_centroid(item)[axis] - origin[axis]) ** 2
                                for axis in range(3)
                            ),
                        )["residue_id"],
                    )
                target_xyz = tuple(float(value) for value in placement_hint.target_xyz)
                direction = fallback_direction(tuple(placement_hint.direction))
                if len(target_xyz) != 3 or all(abs(value) <= 1.0e-8 for value in target_xyz):
                    origin = fallback_origin()
                    target_xyz = tuple(origin[axis] + 1.5 * direction[axis] for axis in range(3))
                placement_hint = replace(
                    placement_hint,
                    target_residue_ids=target_ids,
                    target_xyz=target_xyz,
                    direction=direction,
                )
            actions.append(replace(
                action,
                fragment_id=fragment_id,
                fragment_smiles=fragment_smiles,
                placement_hint=placement_hint,
                metadata=metadata,
            ))
        return replace(proposal, actions=tuple(actions))

    def _request_payload(
        self,
        phase: str,
        prompt: str,
        schema: Mapping[str, Any],
        schema_name: str,
        previous_response_id: str | None,
        conversation_history: list[dict[str, str]],
    ) -> tuple[Mapping[str, Any], str | None]:
        history_request = getattr(
            self.transport, "request_structured_with_history", None
        )
        if callable(history_request):
            return (
                history_request(
                    phase,
                    prompt,
                    schema,
                    schema_name,
                    history=tuple(conversation_history),
                ),
                None,
            )
        stateful_request = getattr(
            self.transport, "request_structured_with_state", None
        )
        if callable(stateful_request):
            response = stateful_request(
                phase,
                prompt,
                schema,
                schema_name,
                previous_response_id=previous_response_id,
                store=True,
            )
            payload = getattr(response, "payload", None)
            response_id = getattr(response, "response_id", None)
            if not isinstance(payload, Mapping):
                raise ProtocolValidationError(
                    "stateful transport returned an invalid structured payload"
                )
            if not isinstance(response_id, str) or not response_id:
                raise ProtocolValidationError(
                    "stateful transport returned no conversation response id"
                )
            return payload, response_id
        return (
            self.transport.request_structured(
                phase, prompt, schema, schema_name
            ),
            None,
        )

    def _request_proposal(
        self,
        prompt: str,
        *,
        expected_round_index: int,
        expected_branch_id: str,
        previous_response_id: str | None,
        conversation_history: list[dict[str, str]],
    ) -> tuple[AllAIProposalResponse, str | None]:
        error: Exception | None = None
        for _ in range(self.response_retries + 1):
            raw, response_id = self._request_payload(
                "propose",
                prompt,
                allai_proposal_schema(
                    round_index=expected_round_index,
                    branch_id=expected_branch_id,
                ),
                "molego_allai_propose_v1",
                previous_response_id,
                conversation_history,
            )
            try:
                response = AllAIProposalResponse.from_wire_dict(raw)
                self._append_conversation_turn(conversation_history, prompt, raw)
                return response, response_id
            except ProtocolValidationError as exc:
                error = exc
        assert error is not None
        raise error

    def _request_decision(
        self,
        prompt: str,
        *,
        previous_response_id: str | None,
        conversation_history: list[dict[str, str]],
    ) -> tuple[AllAIDecisionResponse, str | None]:
        error: Exception | None = None
        for _ in range(self.response_retries + 1):
            raw, response_id = self._request_payload(
                "decide",
                prompt,
                allai_decision_schema(),
                "molego_allai_decide_v1",
                previous_response_id,
                conversation_history,
            )
            try:
                response = AllAIDecisionResponse.from_dict(raw)
                self._append_conversation_turn(conversation_history, prompt, raw)
                return response, response_id
            except ProtocolValidationError as exc:
                error = exc
        assert error is not None
        raise error

    @staticmethod
    def _append_conversation_turn(
        history: list[dict[str, str]],
        prompt: str,
        payload: Mapping[str, Any],
    ) -> None:
        history.extend((
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            },
        ))

    def _write_round(
        self,
        round_index: int,
        proposal_prompt: str,
        decision_prompt: str,
        record: AllAIRoundRecord,
        *,
        phase: str = "MAIN_CHAIN",
    ) -> None:
        if self.output_dir is None:
            return
        dirname = (
            f"round_{round_index:02d}"
            if phase == "MAIN_CHAIN"
            else f"sidechain_{round_index:02d}"
        )
        round_dir = self.output_dir / dirname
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

    def _write_rejection_ledger(self, ledger: list[dict[str, Any]]) -> None:
        if self.output_dir is None:
            return
        (self.output_dir / "all_stage3_rejected.json").write_text(
            json.dumps(ledger, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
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


def _as_point(value: Any) -> tuple[float, float, float] | None:
    """Return a finite 3-vector from prompt state, or ``None``."""

    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        point = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None
    if not all(abs(item) < float("inf") for item in point):
        return None
    return point


def _compact_stage3_failure_for_decision(report: Mapping[str, Any]) -> list[str]:
    stage3 = report.get("stage3", {})
    if not isinstance(stage3, Mapping):
        return []
    failures: list[str] = []
    for tool in stage3.get("tool_results", []):
        if not isinstance(tool, Mapping):
            continue
        details = tool.get("details", {})
        violations = details.get("violations", []) if isinstance(details, Mapping) else []
        if isinstance(violations, (list, tuple)):
            failures.extend(str(item)[:180] for item in violations[:2])
    return failures


def _decision_interactions(value: Any) -> list[dict[str, Any]]:
    """Keep only compact, close-contact interactions for the AI decision turn."""

    if not isinstance(value, (list, tuple)):
        return []
    output: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        distance = item.get("minimum_distance_A", item.get("distance_A"))
        score = item.get("geometry_score")
        try:
            if distance is None or float(distance) > 4.0:
                continue
            if score is not None and float(score) < 0.15:
                continue
        except (TypeError, ValueError):
            continue
        row = {
            key: item[key]
            for key in (
                "residue_id", "interaction_types", "minimum_distance_A",
                "distance_A", "geometry_score", "strong_geometric_support",
            )
            if key in item
        }
        if "geometry_score" in row:
            row["strong_geometric_support"] = (
                float(row["geometry_score"]) >= 0.20
            )
        output.append(row)
    return output


def _compact_ingress_for_decision(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {"status": "UNKNOWN"}
    return {
        key: value.get(key)
        for key in (
            "status", "reason_code", "blocked_at_distance_A",
            "minimum_clearance_A", "minimum_vdw_ratio",
            "blocking_pocket_atom_index", "blocking_residue",
        )
        if key in value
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
