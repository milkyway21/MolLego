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
    ADD_SIDECHAIN = "ADD_SIDECHAIN"
    STOP_SIDECHAIN = "STOP_SIDECHAIN"
    BOUNDED_STOP = "BOUNDED_STOP"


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
    def from_wire_dict(cls, data: Mapping[str, Any]) -> "AllAIProposalResponse":
        """Convert fixed-edge AI fields into the internal action contract."""
        raw_actions = data.get("actions")
        if not isinstance(raw_actions, list):
            return cls.from_dict(data)
        normalized_actions: list[Any] = []
        for index, item in enumerate(raw_actions):
            if not isinstance(item, Mapping):
                normalized_actions.append(item)
                continue
            action = dict(item)
            edge_fields = {"target_ring_edge", "fragment_ring_edge"}
            present_edges = edge_fields.intersection(action)
            if present_edges:
                if present_edges != edge_fields:
                    raise ProtocolValidationError(
                        f"proposal action {index} must provide both ring edge objects"
                    )
                if {"target_ring_atoms", "fragment_ring_atoms"}.intersection(action):
                    raise ProtocolValidationError(
                        f"proposal action {index} mixes wire and internal ring fields"
                    )
                for wire_name, internal_name in (
                    ("target_ring_edge", "target_ring_atoms"),
                    ("fragment_ring_edge", "fragment_ring_atoms"),
                ):
                    edge = action.pop(wire_name)
                    if not isinstance(edge, Mapping):
                        raise ProtocolValidationError(
                            f"proposal action {index} {wire_name} must be an object"
                        )
                    _strict_keys(
                        edge,
                        {"atom_1", "atom_2"},
                        f"proposal action {index} {wire_name}",
                    )
                    action[internal_name] = [
                        edge[name]
                        for name in ("atom_1", "atom_2")
                        if edge[name] is not None
                    ]
            normalized_actions.append(action)
        normalized = dict(data)
        normalized["actions"] = normalized_actions
        return cls.from_dict(normalized)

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
    phase: str | None = None
    sidechain_index: int | None = None
    fragment_id: str | None = None
    attachment_atom: int | None = None
    stop_reason: str | None = None

    @classmethod
    def from_json(cls, text: str) -> "AllAIDecisionResponse":
        return cls.from_dict(_load_json(text, "decision"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AllAIDecisionResponse":
        required_keys = {
            "decision_start", "round_index", "directive",
            "selected_proposal_id", "reason", "decision_end",
        }
        optional_keys = {
            "phase", "sidechain_index", "fragment_id", "attachment_atom",
            "stop_reason",
        }
        unknown = set(data) - required_keys - optional_keys
        missing = required_keys - set(data)
        if unknown or missing:
            raise ProtocolValidationError(
                "AllAIDecisionResponse fields mismatch; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}"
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
            AllAIDirective.ADD_SIDECHAIN,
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
        phase = data.get("phase")
        if phase is not None and phase not in {"MAIN_CHAIN", "SIDECHAIN"}:
            raise ProtocolValidationError("decision phase is invalid")
        sidechain_index = data.get("sidechain_index")
        if sidechain_index is not None and (
            isinstance(sidechain_index, bool)
            or not isinstance(sidechain_index, int)
            or not 0 <= sidechain_index <= 8
        ):
            raise ProtocolValidationError("decision sidechain_index is invalid")
        fragment_id = data.get("fragment_id")
        if fragment_id is not None and (
            not isinstance(fragment_id, str)
            or not fragment_id
            or len(fragment_id) > 128
        ):
            raise ProtocolValidationError("decision fragment_id is invalid")
        attachment_atom = data.get("attachment_atom")
        if attachment_atom is not None and (
            isinstance(attachment_atom, bool)
            or not isinstance(attachment_atom, int)
            or attachment_atom < 0
        ):
            raise ProtocolValidationError("decision attachment_atom is invalid")
        stop_reason = data.get("stop_reason")
        if stop_reason is not None and (
            not isinstance(stop_reason, str) or len(stop_reason) > 500
        ):
            raise ProtocolValidationError("decision stop_reason is invalid")
        return cls(
            round_index=round_index,
            directive=directive,
            selected_proposal_id=selected,
            reason=reason,
            phase=phase,
            sidechain_index=sidechain_index,
            fragment_id=fragment_id,
            attachment_atom=attachment_atom,
            stop_reason=stop_reason,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "decision_start": DECISION_START,
            "round_index": self.round_index,
            "directive": self.directive.value,
            "selected_proposal_id": self.selected_proposal_id,
            "reason": self.reason,
            "decision_end": DECISION_END,
        }
        optional = {
            "phase": self.phase,
            "sidechain_index": self.sidechain_index,
            "fragment_id": self.fragment_id,
            "attachment_atom": self.attachment_atom,
            "stop_reason": self.stop_reason,
        }
        payload.update({
            key: value for key, value in optional.items() if value is not None
        })
        return payload
