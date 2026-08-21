"""Strict AI-facing envelopes for the MoLego-AllAI design branch."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import re
from typing import Any, Mapping

from .protocol import GraphOperation, MolecularAction, ProtocolValidationError


DECISION_START = "MOLEGO_ALLAI_DECISION_BEGIN_V1"
DECISION_END = "MOLEGO_ALLAI_DECISION_END_V1"
ALLAI_SCHEMA_VERSION = "1.3"
ALLAI_ACTION_FIELDS = {
    "schema_version", "proposal_id", "branch_id", "chemical_action", "operation",
    "target_hotspot_id", "parent_atom", "secondary_atom", "fragment_id",
    "fragment_smiles", "fragment_atom", "bond_type", "replacement_atomic_num",
    "target_ring_atoms", "fragment_ring_atoms", "placement_mode", "placement_hint",
    "expected_effects", "target_opportunity_ids", "expected_interaction_delta",
    "metadata",
}
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class ObjectiveMode(str, Enum):
    """Supported high-level design objectives."""

    REFERENCE_DRUGLIKE = "reference_druglike"
    HIGH_AFFINITY = "high_affinity"
    CUSTOM = "custom"


class AllAIDirective(str, Enum):
    """One single-branch control decision after candidate evaluation."""

    CONTINUE_SELECTED = "CONTINUE_SELECTED"
    CONTINUE_CURRENT = "CONTINUE_CURRENT"
    TERMINATE_SELECTED = "TERMINATE_SELECTED"
    TERMINATE_CURRENT = "TERMINATE_CURRENT"


def _strict_keys(data: Mapping[str, Any], expected: set[str], name: str) -> None:
    unknown = set(data) - expected
    missing = expected - set(data)
    if unknown or missing:
        raise ProtocolValidationError(
            f"{name} fields mismatch; missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )


def _validate_envelope(data: Mapping[str, Any], name: str) -> int:
    if data.get("decision_start") != DECISION_START:
        raise ProtocolValidationError(f"{name} decision_start is invalid")
    if data.get("decision_end") != DECISION_END:
        raise ProtocolValidationError(f"{name} decision_end is invalid")
    round_index = data.get("round_index")
    if not isinstance(round_index, int) or isinstance(round_index, bool):
        raise ProtocolValidationError(f"{name} round_index must be an integer")
    if not 1 <= round_index <= 8:
        raise ProtocolValidationError(f"{name} round_index must be in [1, 8]")
    return round_index


def _load_json(text: str, name: str) -> Mapping[str, Any]:
    if not isinstance(text, str) or len(text.encode("utf-8")) > 4_000_000:
        raise ProtocolValidationError(f"{name} response is missing or too large")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolValidationError(f"{name} response is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ProtocolValidationError(f"{name} response must be an object")
    return data


@dataclass(frozen=True)
class AllAIProposalResponse:
    """Exactly five one-step molecular edits proposed for one round."""

    round_index: int
    actions: tuple[MolecularAction, ...]

    @classmethod
    def from_json(cls, text: str) -> "AllAIProposalResponse":
        return cls.from_dict(_load_json(text, "proposal"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AllAIProposalResponse":
        _strict_keys(
            data,
            {"decision_start", "round_index", "actions", "decision_end"},
            "AllAIProposalResponse",
        )
        round_index = _validate_envelope(data, "proposal")
        raw_actions = data.get("actions")
        if not isinstance(raw_actions, list) or len(raw_actions) != 5:
            raise ProtocolValidationError("proposal must contain exactly 5 actions")
        actions_list: list[MolecularAction] = []
        for index, item in enumerate(raw_actions):
            if not isinstance(item, Mapping):
                raise ProtocolValidationError(
                    f"proposal action {index} must be an object"
                )
            _strict_keys(item, ALLAI_ACTION_FIELDS, f"proposal action {index}")
            actions_list.append(MolecularAction.from_dict(item))
        actions = tuple(actions_list)
        proposal_ids = [item.proposal_id for item in actions]
        if len(proposal_ids) != len(set(proposal_ids)):
            raise ProtocolValidationError("proposal ids must be unique")
        if any(not _SAFE_ID.fullmatch(item) for item in proposal_ids):
            raise ProtocolValidationError("proposal ids must be path-safe")
        branch_ids = {item.branch_id for item in actions}
        if len(branch_ids) != 1:
            raise ProtocolValidationError("all proposal actions must share one branch")
        for action in actions:
            if action.schema_version != ALLAI_SCHEMA_VERSION:
                raise ProtocolValidationError("AllAI actions require schema 1.3")
            if action.operation == GraphOperation.TERMINATE:
                raise ProtocolValidationError(
                    "proposal phase accepts molecular edits, not TERMINATE"
                )
            if action.placement_hint is None:
                raise ProtocolValidationError(
                    "every AllAI action requires placement_hint"
                )
        return cls(round_index=round_index, actions=actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_start": DECISION_START,
            "round_index": self.round_index,
            "actions": [item.to_dict() for item in self.actions],
            "decision_end": DECISION_END,
        }


@dataclass(frozen=True)
class AllAIDecisionResponse:
    """Selection or termination directive following deterministic evaluation."""

    round_index: int
    directive: AllAIDirective
    selected_proposal_id: str | None
    reason: str

    @classmethod
    def from_json(cls, text: str) -> "AllAIDecisionResponse":
        return cls.from_dict(_load_json(text, "decision"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AllAIDecisionResponse":
        _strict_keys(
            data,
            {
                "decision_start", "round_index", "directive",
                "selected_proposal_id", "reason", "decision_end",
            },
            "AllAIDecisionResponse",
        )
        round_index = _validate_envelope(data, "decision")
        try:
            directive = AllAIDirective(data["directive"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ProtocolValidationError("decision directive is invalid") from exc
        selected = data.get("selected_proposal_id")
        if directive in {
            AllAIDirective.CONTINUE_SELECTED,
            AllAIDirective.TERMINATE_SELECTED,
        }:
            if not isinstance(selected, str) or not selected or len(selected) > 128:
                raise ProtocolValidationError(
                    "selected directive requires selected_proposal_id"
                )
        elif selected is not None:
            raise ProtocolValidationError(
                "current-state directives must not select a proposal"
            )
        reason = data.get("reason")
        if not isinstance(reason, str) or len(reason) > 2_000:
            raise ProtocolValidationError("decision reason is invalid")
        return cls(
            round_index=round_index,
            directive=directive,
            selected_proposal_id=selected,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_start": DECISION_START,
            "round_index": self.round_index,
            "directive": self.directive.value,
            "selected_proposal_id": self.selected_proposal_id,
            "reason": self.reason,
            "decision_end": DECISION_END,
        }
