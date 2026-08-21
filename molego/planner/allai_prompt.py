"""Deterministic prompts and strict JSON schemas for MoLego-AllAI."""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Mapping

from ..core.fragment_token import ChemicalAction
from ..design.allai_protocol import DECISION_END, DECISION_START
from ..design.protocol import GraphOperation, PlacementMode


_GEOMETRY_KEYS = {
    "xyz", "centroid", "coordinates", "target_xyz", "direction", "center", "size",
    "minimum_distance_A", "distance_A",
}


def _format_geometry(value: Any, parent_key: str | None = None) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _format_geometry(item, str(key))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        if parent_key in _GEOMETRY_KEYS:
            return [
                f"{float(item):.2f}"
                if isinstance(item, (int, float)) and not isinstance(item, bool)
                else _format_geometry(item, parent_key)
                for item in value
            ]
        return [_format_geometry(item, parent_key) for item in value]
    return value


def _nullable(kind: str) -> dict[str, Any]:
    return {"type": [kind, "null"]}


def allai_proposal_schema() -> dict[str, Any]:
    """Return the exact-five, one-action-per-candidate response schema."""

    placement = {
        "type": "object",
        "properties": {
            "target_residue_ids": {
                "type": "array", "minItems": 1, "maxItems": 20,
                "uniqueItems": True, "items": {"type": "string"},
            },
            "target_xyz": {
                "type": "array", "minItems": 3, "maxItems": 3,
                "items": {"type": "number"},
            },
            "direction": {
                "type": "array", "minItems": 3, "maxItems": 3,
                "items": {"type": "number"},
            },
            "dihedral_deg": {
                "type": ["number", "null"], "minimum": -180, "maximum": 180,
            },
        },
        "required": [
            "target_residue_ids", "target_xyz", "direction", "dihedral_deg"
        ],
        "additionalProperties": False,
    }
    action_properties: dict[str, Any] = {
        "schema_version": {"const": "1.3"},
        "proposal_id": {"type": "string"},
        "branch_id": {"type": "string"},
        "chemical_action": {
            "type": "string", "enum": [item.value for item in ChemicalAction]
        },
        "operation": {
            "type": "string",
            "enum": [
                item.value for item in GraphOperation
                if item is not GraphOperation.TERMINATE
            ],
        },
        "target_hotspot_id": _nullable("string"),
        "parent_atom": _nullable("integer"),
        "secondary_atom": _nullable("integer"),
        "fragment_id": _nullable("string"),
        "fragment_smiles": _nullable("string"),
        "fragment_atom": {"type": "integer", "minimum": 0},
        "bond_type": {"type": "integer", "enum": [1, 2, 3, 4]},
        "replacement_atomic_num": _nullable("integer"),
        "target_ring_atoms": {"type": "array", "items": {"type": "integer"}},
        "fragment_ring_atoms": {"type": "array", "items": {"type": "integer"}},
        "placement_mode": {
            "type": "string", "enum": [item.value for item in PlacementMode]
        },
        "placement_hint": placement,
        "expected_effects": {"type": "array", "items": {"type": "string"}},
        "target_opportunity_ids": {
            "type": "array", "items": {"type": "string"}
        },
        # This first AllAI contract deliberately keeps learned Stage-1 deltas
        # out of model-authored payloads. Deterministic evaluation populates
        # the actual interaction report after reconstruction.
        "expected_interaction_delta": {"type": "null"},
        "metadata": {
            "type": "object", "properties": {}, "additionalProperties": False,
        },
    }
    return {
        "type": "object",
        "properties": {
            "decision_start": {"const": DECISION_START},
            "round_index": {"type": "integer", "minimum": 1, "maximum": 8},
            "actions": {
                "type": "array", "minItems": 5, "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": action_properties,
                    "required": list(action_properties),
                    "additionalProperties": False,
                },
            },
            "decision_end": {"const": DECISION_END},
        },
        "required": ["decision_start", "round_index", "actions", "decision_end"],
        "additionalProperties": False,
    }


def allai_decision_schema() -> dict[str, Any]:
    """Return the strict single-branch post-evaluation decision schema."""

    return {
        "type": "object",
        "properties": {
            "decision_start": {"const": DECISION_START},
            "round_index": {"type": "integer", "minimum": 1, "maximum": 8},
            "directive": {
                "type": "string",
                "enum": [
                    "CONTINUE_SELECTED", "CONTINUE_CURRENT",
                    "TERMINATE_SELECTED", "TERMINATE_CURRENT",
                ],
            },
            "selected_proposal_id": _nullable("string"),
            "reason": {"type": "string", "maxLength": 2000},
            "decision_end": {"const": DECISION_END},
        },
        "required": [
            "decision_start", "round_index", "directive",
            "selected_proposal_id", "reason", "decision_end",
        ],
        "additionalProperties": False,
    }


class AllAIPromptRenderer:
    """Render complete branch-local context with the contract as the final line."""

    VERSION = "MoLego-AllAI-Prompt-V1"

    @staticmethod
    def _json(value: Any, *, geometry: bool = False) -> str:
        payload = _format_geometry(deepcopy(value)) if geometry else value
        return json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    def render_proposal(self, context: Mapping[str, Any]) -> str:
        lines = [
            f"PROMPT_VERSION: {self.VERSION}",
            "PHASE: PROPOSE",
            "TASK: propose exactly five distinct one-step molecular graph edits.",
            "REFERENCE_RULE: reference is learn-only and must not be copied; "
            "an exact canonical isomeric SMILES copy will be rejected.",
            "SCIENTIFIC_SCOPE: fixed-pose scores are ranking evidence, not measured affinity.",
            f"ROUND_INDEX: {context.get('round_index', '')}",
            f"BATCH_SEED: {context.get('batch_seed', '')}",
            f"EPISODE_ORDINAL: {context.get('episode_ordinal', '')}",
            f"OBJECTIVE_JSON: {self._json(context.get('objective', {}))}",
            f"REFERENCE_JSON: {self._json(context.get('reference', {}), geometry=True)}",
            "REFERENCE_INTERACTIONS_JSON: "
            f"{self._json(context.get('reference_interactions', [])[:15], geometry=True)}",
            f"CURRENT_STATE_JSON: {self._json(context.get('current_state', {}), geometry=True)}",
            f"FRAGMENT_GUIDANCE_TEXT: {context.get('fragment_guidance', '')}",
            "POCKET_RESIDUES_ALL_HEAVY_ATOMS_JSON: "
            f"{self._json(context.get('pocket_residues', []), geometry=True)}",
            f"BRANCH_HISTORY_JSON: {self._json(context.get('branch_history', []))}",
            "AVOID_CANONICAL_SMILES_JSON: "
            f"{self._json(context.get('avoid_canonical_smiles', []))}",
            "ACTION_RULES: one candidate equals one operation; preserve existing atom "
            "coordinates; shared-edge fusion is allowed only through FUSE_RING.",
            "STAGE3_RULE: every built candidate must pass Stage 3 hard constraints "
            "before scoring; target_xyz must form chemically reasonable "
            "new bonds to parent_atom and must avoid intramolecular clashes.",
            "STAGE4_POLICY: disabled; Stage 3 reconstructed coordinates go directly "
            "to Meeko and fixed-pose scoring.",
            "DIVERSITY_RULE: never return an exact canonical isomeric SMILES listed "
            "in AVOID_CANONICAL_SMILES_JSON.",
            "OUTPUT_CONTRACT_JSON:"
            f"{self._json(allai_proposal_schema())}",
        ]
        return "\n".join(lines)

    def render_decision(self, context: Mapping[str, Any]) -> str:
        lines = [
            f"PROMPT_VERSION: {self.VERSION}",
            "PHASE: DECIDE",
            "TASK: select one accepted candidate to continue/terminate; if all are "
            "rejected, continue or terminate the current molecule.",
            "REPORT_RULE: QED, SA, PAINS, Lilly, Lipinski and fixed-pose Vina delta "
            "are evidence only; do not claim experimental affinity.",
            f"ROUND_INDEX: {context.get('round_index', '')}",
            f"MIN_ROUNDS: {context.get('min_rounds', 4)}",
            f"MAX_ROUNDS: {context.get('max_rounds', 8)}",
            f"BATCH_SEED: {context.get('batch_seed', '')}",
            f"EPISODE_ORDINAL: {context.get('episode_ordinal', '')}",
            f"OBJECTIVE_JSON: {self._json(context.get('objective', {}))}",
            f"CURRENT_STATE_JSON: {self._json(context.get('current_state', {}), geometry=True)}",
            "CANDIDATE_REPORTS_JSON: "
            f"{self._json(context.get('candidate_reports', []), geometry=True)}",
            f"BRANCH_HISTORY_JSON: {self._json(context.get('branch_history', []))}",
            "TERMINATION_RULE: terminate only a molecule whose report has "
            "terminal_gate.eligible=true; otherwise select the best structurally "
            "accepted candidate and continue growing it.",
            "OUTPUT_CONTRACT_JSON:"
            f"{self._json(allai_decision_schema())}",
        ]
        return "\n".join(lines)
