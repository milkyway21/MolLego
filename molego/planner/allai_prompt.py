"""Deterministic prompts and strict JSON schemas for MoLego-AllAI."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from typing import Any, Mapping

from ..core.fragment_token import ChemicalAction
from ..design.allai_protocol import DECISION_END, DECISION_START
from ..design.protocol import GraphOperation, PlacementMode


_GEOMETRY_KEYS = {
    "xyz", "centroid", "coordinates", "target_xyz", "direction", "center", "size",
    "minimum_distance_A", "distance_A",
}
_GLOBAL_PROMPT_CHARS = 10_000
_LOCAL_PROMPT_CHARS = 3_000
_FORWARD_COSINE_MINIMUM = -0.5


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


def _coordinate_row(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [f"{float(item):.2f}" for item in value]


def _compact_pocket_rows(residues: Any) -> list[list[Any]]:
    """Encode complete residues without repeating field names for every atom."""

    if not isinstance(residues, (list, tuple)):
        return []
    rows: list[list[Any]] = []
    for residue in residues:
        if not isinstance(residue, Mapping):
            continue
        atom_rows = []
        atoms = residue.get("atoms", [])
        if isinstance(atoms, (list, tuple)):
            for atom in atoms:
                if not isinstance(atom, Mapping):
                    continue
                atom_rows.append([
                    str(atom.get("atom_name", "")),
                    str(atom.get("element", "")),
                    _coordinate_row(atom.get("xyz", [])),
                ])
        rows.append([
            str(residue.get("residue_id", "")),
            _coordinate_row(residue.get("centroid", [])),
            atom_rows,
        ])
    return rows


def _clip_text(value: Any, limit: int) -> str:
    text = str(value or "").replace("\r", " ").replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _distance(left: Any, right: Any) -> float:
    return math.sqrt(sum((float(left[i]) - float(right[i])) ** 2 for i in range(3)))


def _unit_vector(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    vector = tuple(float(item) for item in value)
    norm = math.sqrt(sum(item * item for item in vector))
    if norm <= 1e-8:
        return None
    return tuple(item / norm for item in vector)


def _local_polar_geometry(
    origin: Any,
    axis: tuple[float, float, float],
    point: Any,
) -> tuple[float, float, float] | None:
    """Return distance/theta/phi in a frame whose x-axis is ``axis``."""

    if not isinstance(origin, (list, tuple)) or len(origin) != 3:
        return None
    if not isinstance(point, (list, tuple)) or len(point) != 3:
        return None
    vector = [float(point[index]) - float(origin[index]) for index in range(3)]
    radius = math.sqrt(sum(item * item for item in vector))
    if radius <= 1.0e-8:
        return 0.0, 0.0, 0.0
    forward = axis
    reference = (0.0, 0.0, 1.0)
    if abs(sum(forward[index] * reference[index] for index in range(3))) > 0.90:
        reference = (0.0, 1.0, 0.0)
    side = (
        forward[1] * reference[2] - forward[2] * reference[1],
        forward[2] * reference[0] - forward[0] * reference[2],
        forward[0] * reference[1] - forward[1] * reference[0],
    )
    side_norm = math.sqrt(sum(item * item for item in side))
    side = tuple(item / side_norm for item in side)
    up = (
        side[1] * forward[2] - side[2] * forward[1],
        side[2] * forward[0] - side[0] * forward[2],
        side[0] * forward[1] - side[1] * forward[0],
    )
    cosine = max(-1.0, min(1.0, sum(vector[index] * forward[index] for index in range(3)) / radius))
    theta = math.degrees(math.acos(cosine))
    phi = math.degrees(math.atan2(
        sum(vector[index] * up[index] for index in range(3)),
        sum(vector[index] * side[index] for index in range(3)),
    ))
    return radius, theta, phi


def _interaction_map(context: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    output = {}
    for item in context.get("reference_interactions", []):
        if isinstance(item, Mapping) and item.get("residue_id"):
            output[str(item["residue_id"])] = item
    return output


def _reference_coordinates(context: Mapping[str, Any]) -> list[list[float]]:
    reference = context.get("reference", {})
    if not isinstance(reference, Mapping):
        return []
    structure = reference.get("structure", {})
    coordinates = (
        structure.get("coordinates", [])
        if isinstance(structure, Mapping)
        else []
    )
    if not coordinates:
        coordinates = reference.get("coordinates", [])
    return [list(item) for item in coordinates if isinstance(item, (list, tuple)) and len(item) == 3]


def _pocket_prompt_rows(
    context: Mapping[str, Any], scope: str
) -> list[str]:
    interactions = _interaction_map(context)
    local = scope not in {"GLOBAL_INITIAL", "GLOBAL_SIDECHAIN_REVIEW"}
    origin = context.get("growth_origin")
    axis = _unit_vector(context.get("growth_direction"))
    references = _reference_coordinates(context)
    ranked: list[tuple[bool, bool, float, str]] = []
    for residue in context.get("pocket_residues", []):
        if not isinstance(residue, Mapping) or not residue.get("residue_id"):
            continue
        residue_id = str(residue["residue_id"])
        candidates: list[tuple[float, Mapping[str, Any]]] = []
        for atom in residue.get("atoms", []):
            if not isinstance(atom, Mapping):
                continue
            xyz = atom.get("xyz")
            if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
                continue
            if local:
                if not isinstance(origin, (list, tuple)) or len(origin) != 3 or axis is None:
                    continue
                radius = _distance(xyz, origin)
                if radius > 6.0:
                    continue
                direction = _unit_vector([
                    float(xyz[i]) - float(origin[i]) for i in range(3)
                ])
                if direction is None:
                    cosine = 1.0
                else:
                    cosine = sum(direction[i] * axis[i] for i in range(3))
                if cosine < _FORWARD_COSINE_MINIMUM - 1e-3:
                    continue
                candidates.append((radius, atom))
            elif references or residue_id in interactions:
                radius = (
                    min(_distance(xyz, point) for point in references)
                    if references else 0.0
                )
                if radius <= 6.0 or residue_id in interactions:
                    candidates.append((radius, atom))
        if not candidates:
            continue
        candidates.sort(key=lambda item: item[0])
        interaction = interactions.get(residue_id, {})
        strong = bool(
            interaction.get("strong_geometric_support", interaction.get("strong", False))
        )
        roles = interaction.get("interaction_types", [])
        if not roles and interaction:
            roles = ["interaction"]
        role_text = "+".join(str(item) for item in roles) or "-"
        minimum = candidates[0][0]
        zone = "CONTACT4" if minimum <= 4.0 else ("GROW6" if local else "INNER6")
        if local:
            local_atoms: list[str] = []
            for _distance_value, atom in candidates[:2]:
                polar = _local_polar_geometry(origin, axis, atom.get("xyz"))
                if polar is None:
                    continue
                radius, theta, phi = polar
                local_atoms.append(
                    f"{atom.get('atom_name', '')}:{atom.get('element', '')}"
                    f"@r={radius:.2f},theta={theta:.1f},phi={phi:.1f}"
                )
            atom_text = ";".join(local_atoms)
            row = (
                f"{'!' if strong else '-'}|{zone}|{residue_id}|"
                f"r={minimum:.2f}|{role_text}|{atom_text}"
            )
        else:
            atom_text = ";".join(
                f"{atom.get('atom_name', '')}:{atom.get('element', '')}@"
                + ",".join(f"{float(value):.2f}" for value in atom["xyz"])
                for _distance_value, atom in candidates
            )
            row = (
                f"{'!' if strong else '-'}|{zone}|{residue_id}|d={minimum:.2f}|"
                f"{role_text}|{atom_text}"
            )
        ranked.append((not strong, not bool(interaction), minimum, row))
    ranked.sort(key=lambda item: item[:3])
    return [item[3] for item in ranked]


def _bounded_prompt(
    prefix: list[str], pocket_rows: list[str], suffix: list[str], budget: int
) -> str:
    lines = [*prefix, "POCKET:"]
    for row in pocket_rows:
        candidate = "\n".join([*lines, row, *suffix])
        if len(candidate) > budget:
            break
        lines.append(row)
    if lines[-1] == "POCKET:":
        lines.append("none")
    prompt = "\n".join([*lines, *suffix])
    if len(prompt) > budget:
        raise ValueError(f"rendered AllAI prompt exceeds {budget} characters")
    return prompt


def _format_number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "?"
    return f"{float(value):.2f}"


def _compact_molecule(
    value: Any, *, limit: int, include_coordinates: bool = True
) -> str:
    if not isinstance(value, Mapping):
        return "empty"
    molecule = value.get("structure", value)
    if not isinstance(molecule, Mapping):
        return "empty"
    smiles = molecule.get("canonical_smiles") or value.get("canonical_isomeric_smiles")
    atom_numbers = molecule.get("atom_numbers", [])
    attachments = molecule.get("attachment_atoms", [])
    text = f"smi={_clip_text(smiles, max(40, limit // 2))};att={','.join(str(item) for item in attachments)}"
    if include_coordinates:
        coordinates = molecule.get("coordinates", value.get("coordinates", []))
        if not atom_numbers and isinstance(coordinates, (list, tuple)):
            atom_numbers = ["?"] * len(coordinates)
        atoms = []
        if isinstance(atom_numbers, (list, tuple)) and isinstance(coordinates, (list, tuple)):
            for index, (atomic_number, xyz) in enumerate(zip(atom_numbers, coordinates)):
                if isinstance(xyz, (list, tuple)) and len(xyz) == 3:
                    atoms.append(
                        f"{index}:{atomic_number}@"
                        + ",".join(f"{float(item):.2f}" for item in xyz)
                    )
        text += f";atoms={';'.join(atoms)}"
    return _clip_text(text, limit)


def _compact_chemistry(report: Any, fixed_pose_score: Any = None) -> str:
    if not isinstance(report, Mapping):
        report = {}
    sa = report.get("sa", {})
    lipinski = report.get("lipinski", {})
    pains = report.get("pains", {})
    lilly = report.get("lilly", {})
    vina = report.get("fixed_pose_vina", {})
    if not isinstance(vina, Mapping):
        vina = {}
    score = vina.get("score", fixed_pose_score)
    delta = vina.get("delta_vs_reference")
    energy = report.get("structure_energy", {})
    composite = report.get("terminal_gate", {})
    composite_score = (
        composite.get("composite_score")
        if isinstance(composite, Mapping)
        else None
    )
    if isinstance(energy, Mapping):
        energy_value = energy.get(
            "energy", energy.get("strain", energy.get("total_energy"))
        )
    else:
        energy_value = energy
    return (
        f"vina={_format_number(score)},dV={_format_number(delta)},"
        f"qed={_format_number(report.get('qed'))},"
        f"sa={_format_number(sa.get('normalized_0_to_1_higher_better') if isinstance(sa, Mapping) else None)},"
        f"lip={lipinski.get('violation_count', '?') if isinstance(lipinski, Mapping) else '?'},"
        f"pains={pains.get('alert_count', '?') if isinstance(pains, Mapping) else '?'},"
        f"lilly={lilly.get('demerit_total', '?') if isinstance(lilly, Mapping) else '?'},"
        f"comp={_format_number(composite_score)},"
        f"E={_format_number(energy_value)}"
    )


def _compact_interactions(items: Any, *, limit: int, maximum: int) -> str:
    rows = []
    if isinstance(items, (list, tuple)):
        for item in items[:maximum]:
            if not isinstance(item, Mapping):
                continue
            residue = item.get("residue_id", "?")
            roles = item.get("interaction_types", [])
            role_text = "+".join(str(role) for role in roles) or "interaction"
            distance = item.get("minimum_distance_A", item.get("distance_A"))
            strong = item.get("strong_geometric_support", item.get("strong", False))
            rows.append(
                f"{'!' if strong else '-'}{residue}:{role_text}@{_format_number(distance)}"
            )
    return _clip_text(";".join(rows) or "none", limit)


def _compact_stage3_failure(report: Mapping[str, Any], *, limit: int) -> str:
    """Expose only actionable Stage3 violations, never the full tool payload."""

    stage3 = report.get("stage3", {})
    if not isinstance(stage3, Mapping):
        return ""
    tool_results = stage3.get("tool_results", [])
    if not isinstance(tool_results, (list, tuple)):
        return ""
    for tool in tool_results:
        if not isinstance(tool, Mapping) or tool.get("tool_name") != "geometry_constraints":
            continue
        details = tool.get("details", {})
        violations = details.get("violations", []) if isinstance(details, Mapping) else []
        if not isinstance(violations, (list, tuple)):
            return ""
        return _clip_text(
            ";".join(str(item) for item in violations[:2]),
            limit,
        )
    return ""


def _compact_candidate_line(
    value: Any, *, limit: int, include_metrics: bool = True
) -> str:
    """Keep only decision-relevant, reproducible candidate evidence."""

    if not isinstance(value, Mapping):
        return "invalid-candidate"
    report = value.get("report", {})
    if not isinstance(report, Mapping):
        report = {}
    structure = value.get("reconstructed_structure", value.get("structure", {}))
    if not isinstance(structure, Mapping):
        structure = {}
    smiles = (
        structure.get("canonical_isomeric_smiles")
        or structure.get("canonical_smiles")
        or "?"
    )
    rejection_codes = value.get("rejection_codes", [])
    if not isinstance(rejection_codes, (list, tuple)):
        rejection_codes = [rejection_codes]
    stage3_failure = _compact_stage3_failure(report, limit=95)
    if not stage3_failure and report.get("stage3_failure"):
        stage3_failure = _clip_text(
            ";".join(str(item) for item in report.get("stage3_failure", [])[:2]),
            95,
        )
    failure_text = f"|why={stage3_failure}" if stage3_failure else ""
    ingress = report.get("pocket_ingress", {})
    ingress_status = (
        ingress.get("status", "?") if isinstance(ingress, Mapping) else "?"
    )
    ingress_reason = (
        ingress.get("reason_code") if isinstance(ingress, Mapping) else None
    )
    ingress_text = f"|ingress={ingress_status}"
    if ingress_reason:
        ingress_text += f":{_clip_text(ingress_reason, 42)}"
    if isinstance(ingress, Mapping):
        blocked_at = ingress.get("blocked_at_distance_A")
        clearance = ingress.get("minimum_clearance_A")
        blocker = ingress.get("blocking_residue")
        if blocked_at is not None:
            ingress_text += f"|at={_format_number(blocked_at)}"
        if clearance is not None:
            ingress_text += f"|clear={_format_number(clearance)}"
        if blocker:
            ingress_text += f"|block={_clip_text(blocker, 28)}"
    line = (
        f"{_clip_text(value.get('proposal_id', '?'), 24)}|"
        f"ok={'Y' if value.get('accepted', False) else 'N'}|"
        f"reject={_clip_text(','.join(str(item) for item in rejection_codes) or '-', 45)}"
        f"{failure_text}|"
        f"smi={_clip_text(smiles, 55)}{ingress_text}|"
        f"int={_compact_interactions(report.get('fragment_interactions', report.get('residue_interactions', [])), limit=75, maximum=2)}"
    )
    if include_metrics:
        terminal = report.get("terminal_gate", {})
        terminal_eligible = (
            terminal.get("eligible", False) if isinstance(terminal, Mapping) else False
        )
        line += f"|{_compact_chemistry(report)}|terminal={'Y' if terminal_eligible else 'N'}"
    return _clip_text(line, limit)


def _fragment_catalog_lines(context: Mapping[str, Any], *, global_scope: bool) -> list[str]:
    """Return a compact structured fragment catalog for every proposal turn."""

    catalog = context.get("fragment_catalog", [])
    if not isinstance(catalog, (list, tuple)) or not catalog:
        try:
            from .fragment_database import build_allai_fragment_catalog

            catalog = build_allai_fragment_catalog(limit=48 if global_scope else 8)
        except Exception:
            catalog = []
    # Local turns are deliberately compact: the current molecule and retry
    # ledger grow over time, so retaining the full global catalog would make a
    # later proposal exceed the 3,000-character wire budget.
    maximum = 48 if global_scope else 8
    lines = []
    for item in catalog[:maximum]:
        if not isinstance(item, Mapping):
            continue
        lines.append(
            "{" + ";".join([
                f"id={_clip_text(item.get('fragment_id', item.get('name', '?')), 28)}",
                f"smi={_clip_text(item.get('smiles', '?'), 30)}",
                f"class={_clip_text(item.get('class', item.get('category', '?')), 18)}",
                f"role={_clip_text(item.get('role', '-'), 28)}",
                f"attach={_clip_text(item.get('attachment_atoms', '-'), 16)}",
                f"phase={_clip_text(item.get('allowed_phases', 'both'), 18)}",
                f"edge={_clip_text(item.get('shared_edge', 'no'), 8)}",
            ]) + "}"
        )
    return lines or ["none"]


def allai_proposal_schema(
    *,
    round_index: int | None = None,
    branch_id: str | None = None,
) -> dict[str, Any]:
    """Return the exact-five response schema, optionally pinned to one state."""

    placement = {
        "type": "object",
        "properties": {
            "target_residue_ids": {
                "type": "array", "items": {"type": "string"},
            },
            "target_xyz": {
                "type": "array", "items": {"type": "number"},
            },
            "direction": {
                "type": "array", "items": {"type": "number"},
            },
            "dihedral_deg": {"type": ["number", "null"]},
        },
        "required": [
            "target_residue_ids", "target_xyz", "direction", "dihedral_deg"
        ],
        "additionalProperties": False,
    }
    ring_edge = {
        "type": "object",
        "properties": {
            "atom_1": _nullable("integer"),
            "atom_2": _nullable("integer"),
        },
        "required": ["atom_1", "atom_2"],
        "additionalProperties": False,
    }
    action_properties: dict[str, Any] = {
        "schema_version": {"type": "string", "enum": ["1.3"]},
        "proposal_id": {"type": "string"},
        "branch_id": (
            {"type": "string", "enum": [branch_id]}
            if branch_id is not None
            else {"type": "string"}
        ),
        "chemical_action": {
            "type": "string", "enum": [item.value for item in ChemicalAction]
        },
        "operation": {
            "type": "string",
            "enum": [
                item.value for item in GraphOperation
                if item not in {
                    GraphOperation.PLACE_SCAFFOLD,
                    GraphOperation.TERMINATE,
                }
            ],
        },
        "target_hotspot_id": _nullable("string"),
        "parent_atom": _nullable("integer"),
        "secondary_atom": _nullable("integer"),
        "fragment_id": _nullable("string"),
        "fragment_smiles": _nullable("string"),
        "fragment_atom": {"type": "integer"},
        "bond_type": {"type": "integer", "enum": [1, 2, 3, 4]},
        "replacement_atomic_num": _nullable("integer"),
        "target_ring_edge": ring_edge,
        "fragment_ring_edge": ring_edge,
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
            "type": "object",
            "properties": {
                "phase": {"type": "string", "enum": ["MAIN_CHAIN", "SIDECHAIN"]},
                "sidechain_index": {"type": "integer"},
                "fragment_role": {"type": "string"},
            },
            # Responses/Codex strict JSON-schema mode requires every property
            # in an object to be listed as required.  The protocol parser still
            # treats these metadata values as optional for backwards
            # compatibility with offline/provider fixtures, but the wire
            # contract must be explicit for strict providers.
            "required": ["phase", "sidechain_index", "fragment_role"],
            "additionalProperties": False,
        },
    }
    return {
        "type": "object",
        "properties": {
            "decision_start": {"type": "string", "enum": [DECISION_START]},
            "round_index": (
                {"type": "integer", "enum": [round_index]}
                if round_index is not None
                else {"type": "integer"}
            ),
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": action_properties,
                    "required": list(action_properties),
                    "additionalProperties": False,
                },
            },
            "decision_end": {"type": "string", "enum": [DECISION_END]},
        },
        "required": ["decision_start", "round_index", "actions", "decision_end"],
        "additionalProperties": False,
    }


def allai_decision_schema() -> dict[str, Any]:
    """Return the strict single-branch post-evaluation decision schema."""

    return {
        "type": "object",
        "properties": {
            "decision_start": {"type": "string", "enum": [DECISION_START]},
            "round_index": {"type": "integer"},
            "directive": {
                "type": "string",
                "enum": [
                    "CONTINUE_SELECTED", "CONTINUE_CURRENT",
                    "TERMINATE_SELECTED", "TERMINATE_CURRENT",
                    "ADD_SIDECHAIN", "STOP_SIDECHAIN", "BOUNDED_STOP",
                ],
            },
            "selected_proposal_id": _nullable("string"),
            "reason": {"type": "string"},
            "phase": {"type": ["string", "null"]},
            "sidechain_index": _nullable("integer"),
            "fragment_id": _nullable("string"),
            "attachment_atom": _nullable("integer"),
            "stop_reason": _nullable("string"),
            "decision_end": {"type": "string", "enum": [DECISION_END]},
        },
        "required": [
            "decision_start", "round_index", "directive",
            "selected_proposal_id", "reason", "phase", "sidechain_index",
            "fragment_id", "attachment_atom", "stop_reason", "decision_end",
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
        round_index = int(context.get("round_index", 1))
        scope = str(context.get("prompt_scope") or (
            "GLOBAL_INITIAL" if round_index == 1 else "LOCAL_GROWTH"
        ))
        global_scope = scope in {"GLOBAL_INITIAL", "GLOBAL_SIDECHAIN_REVIEW"}
        budget = _GLOBAL_PROMPT_CHARS if global_scope else _LOCAL_PROMPT_CHARS
        objective = context.get("objective", {})
        if not isinstance(objective, Mapping):
            objective = {}
        objective_limit = 800 if global_scope else 180
        goal = _clip_text(
            "|".join(filter(None, (
                str(objective.get("mode", "")),
                str(objective.get("description", "")),
                str(objective.get("custom_requirements", "")),
            ))),
            objective_limit,
        )
        reference = context.get("reference", {})
        if not isinstance(reference, Mapping):
            reference = {}
        current_state = context.get("current_state", {})
        current_molecule = (
            current_state.get("molecule", {})
            if isinstance(current_state, Mapping)
            else {}
        )
        metrics_visible = round_index >= 3 or scope == "GLOBAL_SIDECHAIN_REVIEW"
        reference_pose_limit = 1_400 if global_scope else 120
        current_pose_limit = 600 if global_scope else 220
        prefix = [
            f"V={self.VERSION}|PHASE=PROPOSE|SCOPE={scope}|ROUND={round_index}|BUDGET={budget}",
            f"GOAL:{goal}",
            "REF_RULE:learn-only; never exact-copy; fixed-pose Vina is ranking evidence, not affinity.",
        ]
        if metrics_visible:
            prefix.append(
                "REF_BASELINE:"
                + _compact_chemistry(
                    context.get("reference_chemistry", {}),
                    reference.get("fixed_pose_score"),
                )
            )
        if global_scope:
            prefix.extend([
                "REF_POSE:" + _compact_molecule(
                    reference, limit=reference_pose_limit, include_coordinates=True
                ),
                "INTERACTIONS:" + _compact_interactions(
                    context.get("reference_interactions", []), limit=1_300, maximum=15
                ),
            ])
        prefix.extend([
            "CURRENT_BRANCH:" + _clip_text(
                current_state.get("branch_id", "B0000")
                if isinstance(current_state, Mapping) else "B0000",
                40,
            ),
            "CURRENT:" + _compact_molecule(
                current_molecule,
                limit=current_pose_limit,
                include_coordinates=global_scope,
            ),
            "CURRENT_INTERACTIONS:" + _compact_interactions(
                context.get("current_report", {}).get("residue_interactions", [])
                if isinstance(context.get("current_report", {}), Mapping) else [],
                limit=300 if global_scope else 90,
                maximum=4,
            ),
        ])
        if metrics_visible:
            interaction_index = next(
                index for index, item in enumerate(prefix)
                if item.startswith("CURRENT_INTERACTIONS:")
            )
            prefix.insert(
                interaction_index,
                "CURRENT_EVIDENCE:" + _compact_chemistry(context.get("current_report", {})),
            )
        if not global_scope:
            prefix.append(
                "GROWTH:local_frame=attachment;radius=6.00A;"
                "theta<=120deg(front240);BACK120_EXCLUDED;CONTACT4/GROW6;"
                "use_distance_and_angles_only."
            )
        prefix.append(
            "LAST:" + _clip_text(context.get("last_selected_action", "none"), 160 if global_scope else 90)
        )
        ledger = context.get("rejection_ledger", [])
        if isinstance(ledger, (list, tuple)) and ledger:
            retry_rows: list[str] = []
            for entry in ledger[-3:]:
                if not isinstance(entry, Mapping):
                    continue
                for candidate in entry.get("candidates", [])[:5]:
                    if not isinstance(candidate, Mapping):
                        continue
                    retry_rows.append(
                        f"{candidate.get('proposal_id', '?')}:{','.join(str(code) for code in candidate.get('rejection_codes', []))}"
                    )
            prefix.append("RETRY_AVOID:" + _clip_text(";".join(retry_rows), 320 if global_scope else 180))
        suffix = [
            "FRAG_GUIDANCE:" + _clip_text(
                context.get("fragment_guidance", ""), 260 if global_scope else 80
            ),
            "FRAGMENTS:" + "|".join(_fragment_catalog_lines(context, global_scope=global_scope)),
            "AVOID:" + _clip_text(
                ",".join(str(item) for item in context.get("avoid_canonical_smiles", [])),
                500 if global_scope else 100,
            ),
            "RULES: five candidates are mutually exclusive one-step edits; preserve placed atoms; "
            "reasonable bond geometry; empty current molecule: use ATTACH_FRAGMENT to place the first scaffold; "
            "the first-scaffold placement is centered on the requested cavity frame; "
            "FUSE_RING uses exactly two endpoints for each shared edge; "
            "Stage3/RDKit geometry then sidechain ingress and fixed-pose Vina tolerance gate "
            "(candidate <= reference+1.00 kcal/mol) plus composite-score gate; "
            "a blocked sidechain position is rejected and must be retried elsewhere.",
            "PROTOCOL: decision_start=MOLEGO_ALLAI_DECISION_BEGIN_V1; "
            "decision_end=MOLEGO_ALLAI_DECISION_END_V1; JSON only; "
            "decision envelope may carry phase, sidechain_index, fragment_id, "
            "attachment_atom and stop_reason.",
            "OUTPUT: return exactly five schema-valid distinct actions.",
        ]
        return _bounded_prompt(
            prefix,
            _pocket_prompt_rows(context, scope),
            suffix,
            budget,
        )

    def render_decision(self, context: Mapping[str, Any]) -> str:
        round_index = int(context.get("round_index", 1))
        scope = str(context.get("prompt_scope") or "LOCAL_DECISION")
        global_scope = scope == "GLOBAL_SIDECHAIN_REVIEW"
        budget = _GLOBAL_PROMPT_CHARS if global_scope else _LOCAL_PROMPT_CHARS
        lines = [
            f"V={self.VERSION}|PHASE=DECIDE|SCOPE={scope}|ROUND={round_index}|BUDGET={budget}",
            "EVIDENCE_RULE: deterministic gates are hard constraints; fixed-pose Vina must be <= reference+1.00 kcal/mol and composite score must be high; all are ranking evidence, not experimental affinity.",
            "CANDIDATES:",
        ]
        metrics_visible = round_index >= 3 or global_scope
        candidates = context.get("candidate_reports", [])
        if isinstance(candidates, (list, tuple)):
            lines.extend(
                _compact_candidate_line(
                    item,
                    limit=600 if global_scope else 285,
                    include_metrics=metrics_visible,
                )
                for item in candidates[:5]
            )
        if lines[-1] == "CANDIDATES:":
            lines.append("none")
        lines.extend([
            "RULE: select only accepted chemistry/geometry/ingress candidates; rejected candidates "
            "cannot be selected. A blocked sidechain must be retried at another position. TERMINATE only when terminal=Y and "
            f"round>={int(context.get('min_rounds', 4))}; otherwise continue the best accepted candidate/current.",
            "PROTOCOL: decision_start=MOLEGO_ALLAI_DECISION_BEGIN_V1; "
            "decision_end=MOLEGO_ALLAI_DECISION_END_V1; JSON only; "
            "decision envelope may carry phase, sidechain_index, fragment_id, "
            "attachment_atom and stop_reason.",
            "OUTPUT: return one schema-valid decision.",
        ])
        if str(context.get("phase", "MAIN_CHAIN")) == "SIDECHAIN":
            lines.insert(
                1,
                "SIDECHAIN_RULE: add at most one sidechain per step; use ADD_SIDECHAIN for an accepted candidate, "
                "CONTINUE_CURRENT after all five hard-gate failures, and STOP_SIDECHAIN only when no further useful "
                "position should be attempted.",
            )
        prompt = "\n".join(lines)
        if len(prompt) > budget:
            raise ValueError(f"rendered AllAI decision prompt exceeds {budget} characters")
        return prompt
