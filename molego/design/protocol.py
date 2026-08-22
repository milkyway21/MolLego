"""Versioned State/Action/Observation protocol for MoLego design episodes.

The objects in this module deliberately contain JSON data only. Tensor views,
RDKit molecules, model caches, and provider-specific session objects stay on
their respective side of the protocol boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping

from ..core.fragment_token import ChemicalAction
from ..core.interaction_types import (
    InteractionFamily,
    LigandRole,
    OpportunityStatus,
)


SCHEMA_VERSION = "1.3"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0", "1.1", "1.2", SCHEMA_VERSION})


def _require_supported_schema(version: str) -> None:
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ProtocolValidationError(f"unsupported schema_version: {version}")


class ProtocolValidationError(ValueError):
    """Raised when untrusted protocol data does not satisfy the contract."""


class GraphOperation(str, Enum):
    PLACE_SCAFFOLD = "PLACE_SCAFFOLD"
    ATTACH_FRAGMENT = "ATTACH_FRAGMENT"
    CLOSE_RING = "CLOSE_RING"
    REPLACE_ATOM = "REPLACE_ATOM"
    FUSE_RING = "FUSE_RING"
    SPIRO_CONNECT = "SPIRO_CONNECT"
    TERMINATE = "TERMINATE"


class PlacementMode(str, Enum):
    TEMPLATE = "TEMPLATE"
    HOTSPOT_ALIGNED = "HOTSPOT_ALIGNED"
    KEEP_INPUT_CONFORMER = "KEEP_INPUT_CONFORMER"


class BuildStatus(str, Enum):
    SUCCESS = "SUCCESS"
    INVALID_ACTION = "INVALID_ACTION"
    INVALID_STRUCTURE = "INVALID_STRUCTURE"
    EXECUTION_ERROR = "EXECUTION_ERROR"
    TERMINATED = "TERMINATED"


class ToolStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    SKIPPED_DEPENDENCY = "SKIPPED_DEPENDENCY"
    SKIPPED_BUDGET = "SKIPPED_BUDGET"


class BranchDecisionType(str, Enum):
    KEEP_CONTINUE = "KEEP_CONTINUE"
    KEEP_TERMINATE = "KEEP_TERMINATE"
    DROP = "DROP"


class BranchStatus(str, Enum):
    ACTIVE = "ACTIVE"
    TERMINATED = "TERMINATED"
    DROPPED = "DROPPED"
    FAILED = "FAILED"


_ATTACH_ACTIONS = {
    ChemicalAction.ADD_DONOR,
    ChemicalAction.ADD_ACCEPTOR,
    ChemicalAction.EXTEND_LINKER,
    ChemicalAction.ADD_AROMATIC,
    ChemicalAction.FORM_AMIDE,
    ChemicalAction.ADD_HYDROPHOBIC,
    ChemicalAction.BRANCH,
    ChemicalAction.ADD_PI_STACKING,
    ChemicalAction.ADD_IONIC,
}


def operation_for_action(action: ChemicalAction) -> GraphOperation:
    """Map legacy semantic action labels to executable graph operations."""
    if action in _ATTACH_ACTIONS:
        return GraphOperation.ATTACH_FRAGMENT
    return {
        ChemicalAction.CLOSE_RING: GraphOperation.CLOSE_RING,
        ChemicalAction.REPLACE_ATOM: GraphOperation.REPLACE_ATOM,
        ChemicalAction.FUSE_RING: GraphOperation.FUSE_RING,
        ChemicalAction.SPIRO_CONNECT: GraphOperation.SPIRO_CONNECT,
        ChemicalAction.TERMINATE: GraphOperation.TERMINATE,
    }[action]


def _strict_keys(data: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ProtocolValidationError(
            f"{name} contains unknown fields: {sorted(unknown)}"
        )


def _require_id(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ProtocolValidationError(f"{name} must be a non-empty string")


def _finite_number(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolValidationError(f"{name} must be numeric")
    if not math.isfinite(float(value)):
        raise ProtocolValidationError(f"{name} must be finite")


def _json_safe(value: Any, name: str, depth: int = 0) -> None:
    if depth > 8:
        raise ProtocolValidationError(f"{name} exceeds maximum nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        _finite_number(value, name)
        return
    if isinstance(value, (list, tuple)):
        if len(value) > 10_000:
            raise ProtocolValidationError(f"{name} is too large")
        for item in value:
            _json_safe(item, name, depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 1_000:
            raise ProtocolValidationError(f"{name} is too large")
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProtocolValidationError(f"{name} keys must be strings")
            _json_safe(item, name, depth + 1)
        return
    raise ProtocolValidationError(
        f"{name} contains non-JSON value {type(value).__name__}"
    )


@dataclass(frozen=True)
class HotspotSnapshot:
    hotspot_id: str
    hotspot_type: str
    position: tuple[float, float, float]
    priority: float
    is_satisfied: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_id(self.hotspot_id, "hotspot_id")
        allowed_types = {
            "HBOND_DONOR", "HBOND_ACCEPTOR", "HYDROPHOBIC", "PI_STACKING",
            "IONIC", "HALOGEN", "METAL", "CATION_PI", "METAL_OR_HALOGEN",
        }
        if self.hotspot_type not in allowed_types:
            raise ProtocolValidationError(
                f"unsupported hotspot_type: {self.hotspot_type}"
            )
        if len(self.position) != 3:
            raise ProtocolValidationError("hotspot position must have 3 values")
        for value in self.position:
            _finite_number(value, "hotspot position")
        _finite_number(self.priority, "hotspot priority")
        if not 0.0 <= float(self.priority) <= 1.0:
            raise ProtocolValidationError("hotspot priority must be in [0, 1]")
        _json_safe(self.metadata, "hotspot metadata")

    def to_dict(self) -> dict[str, Any]:
        return {
            "hotspot_id": self.hotspot_id,
            "hotspot_type": self.hotspot_type,
            "position": list(self.position),
            "priority": self.priority,
            "is_satisfied": self.is_satisfied,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HotspotSnapshot:
        allowed = {
            "hotspot_id", "hotspot_type", "position", "priority",
            "is_satisfied", "metadata",
        }
        _strict_keys(data, allowed, "HotspotSnapshot")
        try:
            return cls(
                hotspot_id=data["hotspot_id"],
                hotspot_type=data["hotspot_type"],
                position=tuple(data["position"]),
                priority=data["priority"],
                is_satisfied=data.get("is_satisfied", False),
                metadata=dict(data.get("metadata", {})),
            )
        except (KeyError, TypeError) as exc:
            raise ProtocolValidationError(f"invalid HotspotSnapshot: {exc}") from exc


@dataclass(frozen=True)
class InteractionOpportunitySnapshot:
    """Typed Stage-1 opportunity exposed to molecular planning."""

    opportunity_id: str
    interaction_family: InteractionFamily
    required_ligand_role: LigandRole
    position: tuple[float, float, float]
    direction: tuple[float, float, float]
    probability: float
    supporting_residues: tuple[str, ...] = ()
    supporting_atoms: tuple[str, ...] = ()
    preferred_geometry: dict[str, Any] = field(default_factory=dict)
    expected_xp_utility_mean: float | None = None
    expected_xp_utility_std: float | None = None
    status: OpportunityStatus = OpportunityStatus.UNSATISFIED
    free_radius_A: float | None = None
    path_bottleneck_radius_A: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_id(self.opportunity_id, "opportunity_id")
        if len(self.position) != 3 or len(self.direction) != 3:
            raise ProtocolValidationError("opportunity position and direction need 3 values")
        for value in (*self.position, *self.direction):
            _finite_number(value, "opportunity geometry")
        direction_norm = math.sqrt(sum(float(value) ** 2 for value in self.direction))
        if direction_norm <= 1e-8:
            raise ProtocolValidationError("opportunity direction must be non-zero")
        _finite_number(self.probability, "opportunity probability")
        if not 0.0 <= float(self.probability) <= 1.0:
            raise ProtocolValidationError("opportunity probability must be in [0, 1]")
        for name, values in (
            ("supporting_residue", self.supporting_residues),
            ("supporting_atom", self.supporting_atoms),
        ):
            if len(values) != len(set(values)):
                raise ProtocolValidationError(f"{name} values must be unique")
            for value in values:
                _require_id(value, name)
        for name, value in (
            ("expected_xp_utility_mean", self.expected_xp_utility_mean),
            ("expected_xp_utility_std", self.expected_xp_utility_std),
            ("free_radius_A", self.free_radius_A),
            ("path_bottleneck_radius_A", self.path_bottleneck_radius_A),
        ):
            if value is not None:
                _finite_number(value, name)
        if self.expected_xp_utility_std is not None and self.expected_xp_utility_std < 0:
            raise ProtocolValidationError("expected_xp_utility_std must be non-negative")
        if self.free_radius_A is not None and self.free_radius_A < 0:
            raise ProtocolValidationError("free_radius_A must be non-negative")
        if (
            self.path_bottleneck_radius_A is not None
            and self.path_bottleneck_radius_A < 0
        ):
            raise ProtocolValidationError(
                "path_bottleneck_radius_A must be non-negative"
            )
        _json_safe(self.preferred_geometry, "preferred_geometry")
        _json_safe(self.evidence, "opportunity evidence")

    def to_dict(self) -> dict[str, Any]:
        return {
            "opportunity_id": self.opportunity_id,
            "interaction_family": self.interaction_family.value,
            "required_ligand_role": self.required_ligand_role.value,
            "position": list(self.position),
            "direction": list(self.direction),
            "probability": self.probability,
            "supporting_residues": list(self.supporting_residues),
            "supporting_atoms": list(self.supporting_atoms),
            "preferred_geometry": self.preferred_geometry,
            "expected_xp_utility_mean": self.expected_xp_utility_mean,
            "expected_xp_utility_std": self.expected_xp_utility_std,
            "status": self.status.value,
            "free_radius_A": self.free_radius_A,
            "path_bottleneck_radius_A": self.path_bottleneck_radius_A,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any]
    ) -> "InteractionOpportunitySnapshot":
        allowed = {
            "opportunity_id", "interaction_family", "required_ligand_role",
            "position", "direction", "probability", "supporting_residues",
            "supporting_atoms", "preferred_geometry", "expected_xp_utility_mean",
            "expected_xp_utility_std", "status", "free_radius_A",
            "path_bottleneck_radius_A", "evidence",
        }
        _strict_keys(data, allowed, "InteractionOpportunitySnapshot")
        try:
            return cls(
                opportunity_id=data["opportunity_id"],
                interaction_family=InteractionFamily(data["interaction_family"]),
                required_ligand_role=LigandRole(data["required_ligand_role"]),
                position=tuple(data["position"]),
                direction=tuple(data["direction"]),
                probability=data["probability"],
                supporting_residues=tuple(data.get("supporting_residues", [])),
                supporting_atoms=tuple(data.get("supporting_atoms", [])),
                preferred_geometry=dict(data.get("preferred_geometry", {})),
                expected_xp_utility_mean=data.get("expected_xp_utility_mean"),
                expected_xp_utility_std=data.get("expected_xp_utility_std"),
                status=OpportunityStatus(
                    data.get("status", OpportunityStatus.UNSATISFIED.value)
                ),
                free_radius_A=data.get("free_radius_A"),
                path_bottleneck_radius_A=data.get("path_bottleneck_radius_A"),
                evidence=dict(data.get("evidence", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolValidationError(
                f"invalid InteractionOpportunitySnapshot: {exc}"
            ) from exc


@dataclass(frozen=True)
class InteractionStateDelta:
    """Predicted interaction changes caused by one molecular action."""

    formed_interaction_ids: tuple[str, ...] = ()
    preserved_interaction_ids: tuple[str, ...] = ()
    lost_interaction_ids: tuple[str, ...] = ()
    emergent_opportunity_ids: tuple[str, ...] = ()
    expected_score_delta: float | None = None
    score_semantics: str | None = None
    uncertainty: float | None = None

    def __post_init__(self) -> None:
        groups = (
            self.formed_interaction_ids,
            self.preserved_interaction_ids,
            self.lost_interaction_ids,
        )
        for values in (*groups, self.emergent_opportunity_ids):
            if len(values) != len(set(values)):
                raise ProtocolValidationError("interaction delta ids must be unique")
            for value in values:
                _require_id(value, "interaction delta id")
        if any(
            set(groups[left_index]) & set(groups[right_index])
            for left_index in range(len(groups))
            for right_index in range(left_index + 1, len(groups))
        ):
            raise ProtocolValidationError(
                "formed, preserved and lost interaction ids must be disjoint"
            )
        if self.expected_score_delta is not None:
            _finite_number(self.expected_score_delta, "expected_score_delta")
            if self.score_semantics != "GLIDE_SCORE_DELTA":
                raise ProtocolValidationError(
                    "expected_score_delta requires GLIDE_SCORE_DELTA semantics"
                )
        elif self.score_semantics is not None:
            raise ProtocolValidationError(
                "score_semantics requires an expected_score_delta"
            )
        if self.uncertainty is not None:
            _finite_number(self.uncertainty, "interaction delta uncertainty")
            if self.uncertainty < 0:
                raise ProtocolValidationError("uncertainty must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "formed_interaction_ids": list(self.formed_interaction_ids),
            "preserved_interaction_ids": list(self.preserved_interaction_ids),
            "lost_interaction_ids": list(self.lost_interaction_ids),
            "emergent_opportunity_ids": list(self.emergent_opportunity_ids),
            "expected_score_delta": self.expected_score_delta,
            "score_semantics": self.score_semantics,
            "uncertainty": self.uncertainty,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InteractionStateDelta":
        allowed = {
            "formed_interaction_ids", "preserved_interaction_ids",
            "lost_interaction_ids", "emergent_opportunity_ids",
            "expected_score_delta", "score_semantics", "uncertainty",
        }
        _strict_keys(data, allowed, "InteractionStateDelta")
        try:
            return cls(
                formed_interaction_ids=tuple(data.get("formed_interaction_ids", [])),
                preserved_interaction_ids=tuple(
                    data.get("preserved_interaction_ids", [])
                ),
                lost_interaction_ids=tuple(data.get("lost_interaction_ids", [])),
                emergent_opportunity_ids=tuple(
                    data.get("emergent_opportunity_ids", [])
                ),
                expected_score_delta=data.get("expected_score_delta"),
                score_semantics=data.get("score_semantics"),
                uncertainty=data.get("uncertainty"),
            )
        except TypeError as exc:
            raise ProtocolValidationError(f"invalid InteractionStateDelta: {exc}") from exc


@dataclass(frozen=True)
class PocketContext:
    pocket_id: str
    hotspots: tuple[HotspotSnapshot, ...] = ()
    opportunities: tuple[InteractionOpportunitySnapshot, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_id(self.pocket_id, "pocket_id")
        if len(self.hotspots) > 1_000:
            raise ProtocolValidationError("too many hotspots")
        ids = [hotspot.hotspot_id for hotspot in self.hotspots]
        if len(ids) != len(set(ids)):
            raise ProtocolValidationError("hotspot ids must be unique")
        opportunity_ids = [item.opportunity_id for item in self.opportunities]
        if len(opportunity_ids) != len(set(opportunity_ids)):
            raise ProtocolValidationError("opportunity ids must be unique")
        _json_safe(self.metadata, "pocket metadata")

    def to_dict(self, *, schema_version: str = SCHEMA_VERSION) -> dict[str, Any]:
        _require_supported_schema(schema_version)
        payload = {
            "pocket_id": self.pocket_id,
            "hotspots": [hotspot.to_dict() for hotspot in self.hotspots],
            "metadata": self.metadata,
        }
        if schema_version in {"1.2", "1.3"}:
            payload["opportunities"] = [
                opportunity.to_dict() for opportunity in self.opportunities
            ]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PocketContext:
        _strict_keys(
            data,
            {"pocket_id", "hotspots", "opportunities", "metadata"},
            "PocketContext",
        )
        try:
            return cls(
                pocket_id=data["pocket_id"],
                hotspots=tuple(
                    HotspotSnapshot.from_dict(item)
                    for item in data.get("hotspots", [])
                ),
                opportunities=tuple(
                    InteractionOpportunitySnapshot.from_dict(item)
                    for item in data.get("opportunities", [])
                ),
                metadata=dict(data.get("metadata", {})),
            )
        except (KeyError, TypeError) as exc:
            raise ProtocolValidationError(f"invalid PocketContext: {exc}") from exc


@dataclass(frozen=True)
class MoleculeSnapshot:
    canonical_smiles: str | None = None
    atom_mapped_smiles: str | None = None
    atom_numbers: tuple[int, ...] = ()
    bonds: tuple[tuple[int, int, int], ...] = ()
    coordinates: tuple[tuple[float, float, float], ...] = ()
    attachment_atoms: tuple[int, ...] = ()
    properties: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.canonical_smiles is not None:
            if not isinstance(self.canonical_smiles, str) or len(self.canonical_smiles) > 10_000:
                raise ProtocolValidationError("canonical_smiles is invalid")
        if self.atom_mapped_smiles is not None and (
            not isinstance(self.atom_mapped_smiles, str)
            or len(self.atom_mapped_smiles) > 20_000
        ):
            raise ProtocolValidationError("atom_mapped_smiles is invalid")
        if any(not isinstance(value, int) or value < 0 for value in self.atom_numbers):
            raise ProtocolValidationError("atom_numbers must be non-negative integers")
        n_atoms = len(self.atom_numbers)
        if self.coordinates and len(self.coordinates) != n_atoms:
            raise ProtocolValidationError("coordinates must match atom count")
        for coord in self.coordinates:
            if len(coord) != 3:
                raise ProtocolValidationError("each coordinate must have 3 values")
            for value in coord:
                _finite_number(value, "coordinate")
        for begin, end, order in self.bonds:
            if min(begin, end) < 0 or max(begin, end) >= n_atoms or begin == end:
                raise ProtocolValidationError("bond atom index is invalid")
            if order not in (1, 2, 3, 4):
                raise ProtocolValidationError("bond order must be 1, 2, 3, or 4")
        if any(index < 0 or index >= n_atoms for index in self.attachment_atoms):
            raise ProtocolValidationError("attachment atom index is invalid")
        for key, value in self.properties.items():
            if not isinstance(key, str):
                raise ProtocolValidationError("property names must be strings")
            _finite_number(value, f"property {key}")

    @property
    def is_empty(self) -> bool:
        return not self.atom_numbers

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_smiles": self.canonical_smiles,
            "atom_mapped_smiles": self.atom_mapped_smiles,
            "atom_numbers": list(self.atom_numbers),
            "bonds": [list(bond) for bond in self.bonds],
            "coordinates": [list(coord) for coord in self.coordinates],
            "attachment_atoms": list(self.attachment_atoms),
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MoleculeSnapshot:
        allowed = {
            "canonical_smiles", "atom_mapped_smiles", "atom_numbers", "bonds", "coordinates",
            "attachment_atoms", "properties",
        }
        _strict_keys(data, allowed, "MoleculeSnapshot")
        try:
            return cls(
                canonical_smiles=data.get("canonical_smiles"),
                atom_mapped_smiles=data.get("atom_mapped_smiles"),
                atom_numbers=tuple(data.get("atom_numbers", [])),
                bonds=tuple(tuple(bond) for bond in data.get("bonds", [])),
                coordinates=tuple(
                    tuple(coord) for coord in data.get("coordinates", [])
                ),
                attachment_atoms=tuple(data.get("attachment_atoms", [])),
                properties=dict(data.get("properties", {})),
            )
        except TypeError as exc:
            raise ProtocolValidationError(f"invalid MoleculeSnapshot: {exc}") from exc


@dataclass(frozen=True)
class DesignState:
    branch_id: str
    step: int
    molecule: MoleculeSnapshot
    pocket: PocketContext
    parent_branch_id: str | None = None
    status: BranchStatus = BranchStatus.ACTIVE
    history_summary: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_id(self.branch_id, "branch_id")
        if self.parent_branch_id is not None:
            _require_id(self.parent_branch_id, "parent_branch_id")
        if not isinstance(self.step, int) or self.step < 0:
            raise ProtocolValidationError("step must be a non-negative integer")
        if len(self.history_summary) > 1_000:
            raise ProtocolValidationError("history_summary is too large")
        _json_safe(self.metadata, "state metadata")
        _require_supported_schema(self.schema_version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "branch_id": self.branch_id,
            "parent_branch_id": self.parent_branch_id,
            "step": self.step,
            "status": self.status.value,
            "molecule": self.molecule.to_dict(),
            "pocket": self.pocket.to_dict(schema_version=self.schema_version),
            "history_summary": list(self.history_summary),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DesignState:
        allowed = {
            "schema_version", "branch_id", "parent_branch_id", "step", "status",
            "molecule", "pocket", "history_summary", "metadata",
        }
        _strict_keys(data, allowed, "DesignState")
        try:
            return cls(
                schema_version=data.get("schema_version", SCHEMA_VERSION),
                branch_id=data["branch_id"],
                parent_branch_id=data.get("parent_branch_id"),
                step=data["step"],
                status=BranchStatus(data.get("status", BranchStatus.ACTIVE.value)),
                molecule=MoleculeSnapshot.from_dict(data["molecule"]),
                pocket=PocketContext.from_dict(data["pocket"]),
                history_summary=tuple(data.get("history_summary", [])),
                metadata=dict(data.get("metadata", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolValidationError(f"invalid DesignState: {exc}") from exc


@dataclass(frozen=True)
class PlacementHint:
    """AI-supplied geometric intent for placing only newly created atoms."""

    target_residue_ids: tuple[str, ...]
    # Local-growth prompts intentionally omit absolute coordinates.  The
    # episode runner fills an empty vector from the previous growth origin and
    # direction before construction; the initial scaffold still supplies both
    # vectors explicitly.
    target_xyz: tuple[float, ...]
    direction: tuple[float, ...]
    dihedral_deg: float | None = None

    def __post_init__(self) -> None:
        # An empty residue list is allowed for the initial scaffold and for
        # local-growth wire placeholders.  The AllAI runner resolves it to a
        # known pocket residue before evaluation; keeping the wire contract
        # permissive is necessary because later prompts intentionally omit
        # absolute pocket coordinates.
        if len(self.target_residue_ids) > 20:
            raise ProtocolValidationError(
                "placement target_residue_ids must contain 0-20 residues"
            )
        if len(self.target_residue_ids) != len(set(self.target_residue_ids)):
            raise ProtocolValidationError("placement residue ids must be unique")
        for residue_id in self.target_residue_ids:
            _require_id(residue_id, "placement target_residue_id")
        if len(self.target_xyz) not in {0, 3} or len(self.direction) not in {0, 3}:
            raise ProtocolValidationError(
                "placement target_xyz and direction must have 0 or 3 values"
            )
        for value in (*self.target_xyz, *self.direction):
            _finite_number(value, "placement geometry")
        norm = math.sqrt(sum(float(value) ** 2 for value in self.direction))
        if self.direction and norm <= 1e-8:
            raise ProtocolValidationError("placement direction must be non-zero")
        if self.dihedral_deg is not None:
            _finite_number(self.dihedral_deg, "placement dihedral_deg")
            if not -180.0 <= float(self.dihedral_deg) <= 180.0:
                raise ProtocolValidationError(
                    "placement dihedral_deg must be in [-180, 180]"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_residue_ids": list(self.target_residue_ids),
            "target_xyz": list(self.target_xyz),
            "direction": list(self.direction),
            "dihedral_deg": self.dihedral_deg,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlacementHint":
        _strict_keys(
            data,
            {"target_residue_ids", "target_xyz", "direction", "dihedral_deg"},
            "PlacementHint",
        )
        try:
            return cls(
                target_residue_ids=tuple(data["target_residue_ids"]),
                target_xyz=tuple(data["target_xyz"]),
                direction=tuple(data["direction"]),
                dihedral_deg=data.get("dihedral_deg"),
            )
        except (KeyError, TypeError) as exc:
            raise ProtocolValidationError(f"invalid PlacementHint: {exc}") from exc


@dataclass(frozen=True)
class MolecularAction:
    proposal_id: str
    branch_id: str
    chemical_action: ChemicalAction
    operation: GraphOperation
    target_hotspot_id: str | None = None
    parent_atom: int | None = None
    secondary_atom: int | None = None
    fragment_id: str | None = None
    fragment_smiles: str | None = None
    fragment_atom: int = 0
    bond_type: int = 1
    replacement_atomic_num: int | None = None
    target_ring_atoms: tuple[int, ...] = ()
    fragment_ring_atoms: tuple[int, ...] = ()
    placement_mode: PlacementMode = PlacementMode.TEMPLATE
    placement_hint: PlacementHint | None = None
    expected_effects: tuple[str, ...] = ()
    target_opportunity_ids: tuple[str, ...] = ()
    expected_interaction_delta: InteractionStateDelta | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_id(self.proposal_id, "proposal_id")
        _require_id(self.branch_id, "branch_id")
        expected = operation_for_action(self.chemical_action)
        if self.operation != expected:
            raise ProtocolValidationError(
                f"{self.chemical_action.value} requires operation {expected.value}"
            )
        if self.target_hotspot_id is not None:
            _require_id(self.target_hotspot_id, "target_hotspot_id")
        if len(self.target_opportunity_ids) != len(set(self.target_opportunity_ids)):
            raise ProtocolValidationError("target_opportunity_ids must be unique")
        for opportunity_id in self.target_opportunity_ids:
            _require_id(opportunity_id, "target_opportunity_id")
        if self.bond_type not in (1, 2, 3, 4):
            raise ProtocolValidationError("bond_type must be 1, 2, 3, or 4")
        if not isinstance(self.fragment_atom, int) or self.fragment_atom < 0:
            raise ProtocolValidationError("fragment_atom must be non-negative")
        if self.operation == GraphOperation.ATTACH_FRAGMENT:
            if not self.fragment_smiles:
                raise ProtocolValidationError(
                    "fragment_smiles is required for ATTACH_FRAGMENT"
                )
        elif self.operation == GraphOperation.CLOSE_RING:
            if self.parent_atom is None or self.secondary_atom is None:
                raise ProtocolValidationError(
                    "CLOSE_RING requires parent_atom and secondary_atom"
                )
        elif self.operation == GraphOperation.REPLACE_ATOM:
            if self.parent_atom is None or self.replacement_atomic_num is None:
                raise ProtocolValidationError(
                    "REPLACE_ATOM requires parent_atom and replacement_atomic_num"
                )
        elif self.operation == GraphOperation.FUSE_RING:
            if not self.fragment_smiles or len(self.target_ring_atoms) != 2:
                raise ProtocolValidationError(
                    "FUSE_RING requires fragment_smiles and two target_ring_atoms"
                )
            if self.schema_version != "1.0" and len(self.fragment_ring_atoms) != 2:
                raise ProtocolValidationError(
                    "FUSE_RING requires two fragment_ring_atoms in schema 1.1+"
                )
        elif self.operation == GraphOperation.SPIRO_CONNECT:
            if self.parent_atom is None or not self.fragment_smiles:
                raise ProtocolValidationError(
                    "SPIRO_CONNECT requires parent_atom and fragment_smiles"
                )
        elif self.operation == GraphOperation.TERMINATE:
            if any(
                value is not None
                for value in (
                    self.parent_atom, self.secondary_atom, self.fragment_id,
                    self.fragment_smiles, self.replacement_atomic_num,
                )
            ):
                raise ProtocolValidationError(
                    "TERMINATE must not contain graph edit fields"
                )
        for index in (
            self.parent_atom,
            self.secondary_atom,
            *self.target_ring_atoms,
            *self.fragment_ring_atoms,
        ):
            if index is not None and (not isinstance(index, int) or index < 0):
                raise ProtocolValidationError("atom indices must be non-negative")
        _json_safe(self.metadata, "action metadata")
        phase = self.metadata.get("phase") if isinstance(self.metadata, Mapping) else None
        if phase is not None and phase not in {"MAIN_CHAIN", "SIDECHAIN"}:
            raise ProtocolValidationError("action metadata phase is invalid")
        sidechain_index = (
            self.metadata.get("sidechain_index")
            if isinstance(self.metadata, Mapping) else None
        )
        if sidechain_index is not None and (
            isinstance(sidechain_index, bool)
            or not isinstance(sidechain_index, int)
            or not 0 <= sidechain_index <= 8
        ):
            raise ProtocolValidationError("action metadata sidechain_index is invalid")
        _require_supported_schema(self.schema_version)
        if self.schema_version not in {"1.2", "1.3"} and (
            self.target_opportunity_ids or self.expected_interaction_delta is not None
        ):
            raise ProtocolValidationError(
                "typed opportunity fields require protocol schema 1.2+"
            )
        if self.placement_hint is not None and self.schema_version != "1.3":
            raise ProtocolValidationError(
                "placement_hint requires protocol schema 1.3"
            )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "proposal_id": self.proposal_id,
            "branch_id": self.branch_id,
            "chemical_action": self.chemical_action.value,
            "operation": self.operation.value,
            "target_hotspot_id": self.target_hotspot_id,
            "parent_atom": self.parent_atom,
            "secondary_atom": self.secondary_atom,
            "fragment_id": self.fragment_id,
            "fragment_smiles": self.fragment_smiles,
            "fragment_atom": self.fragment_atom,
            "bond_type": self.bond_type,
            "replacement_atomic_num": self.replacement_atomic_num,
            "target_ring_atoms": list(self.target_ring_atoms),
            "fragment_ring_atoms": list(self.fragment_ring_atoms),
            "placement_mode": self.placement_mode.value,
            "expected_effects": list(self.expected_effects),
            "metadata": self.metadata,
        }
        if self.schema_version in {"1.2", "1.3"}:
            payload["target_opportunity_ids"] = list(self.target_opportunity_ids)
            payload["expected_interaction_delta"] = (
                self.expected_interaction_delta.to_dict()
                if self.expected_interaction_delta is not None
                else None
            )
        if self.schema_version == "1.3":
            payload["placement_hint"] = (
                self.placement_hint.to_dict()
                if self.placement_hint is not None
                else None
            )
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MolecularAction:
        allowed = {
            "schema_version", "proposal_id", "branch_id", "chemical_action",
            "operation", "target_hotspot_id", "parent_atom", "secondary_atom",
            "fragment_id", "fragment_smiles", "fragment_atom", "bond_type",
            "replacement_atomic_num", "target_ring_atoms", "placement_mode",
            "fragment_ring_atoms", "expected_effects", "metadata",
            "target_opportunity_ids", "expected_interaction_delta",
            "placement_hint",
        }
        _strict_keys(data, allowed, "MolecularAction")
        try:
            return cls(
                schema_version=data.get("schema_version", SCHEMA_VERSION),
                proposal_id=data["proposal_id"],
                branch_id=data["branch_id"],
                chemical_action=ChemicalAction(data["chemical_action"]),
                operation=GraphOperation(data["operation"]),
                target_hotspot_id=data.get("target_hotspot_id"),
                parent_atom=data.get("parent_atom"),
                secondary_atom=data.get("secondary_atom"),
                fragment_id=data.get("fragment_id"),
                fragment_smiles=data.get("fragment_smiles"),
                fragment_atom=data.get("fragment_atom", 0),
                bond_type=data.get("bond_type", 1),
                replacement_atomic_num=data.get("replacement_atomic_num"),
                target_ring_atoms=tuple(data.get("target_ring_atoms", [])),
                fragment_ring_atoms=tuple(data.get("fragment_ring_atoms", [])),
                placement_mode=PlacementMode(
                    data.get("placement_mode", PlacementMode.TEMPLATE.value)
                ),
                placement_hint=(
                    PlacementHint.from_dict(data["placement_hint"])
                    if data.get("placement_hint") is not None
                    else None
                ),
                expected_effects=tuple(data.get("expected_effects", [])),
                target_opportunity_ids=tuple(data.get("target_opportunity_ids", [])),
                expected_interaction_delta=(
                    InteractionStateDelta.from_dict(data["expected_interaction_delta"])
                    if data.get("expected_interaction_delta") is not None
                    else None
                ),
                metadata=dict(data.get("metadata", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolValidationError(f"invalid MolecularAction: {exc}") from exc


@dataclass(frozen=True)
class Measurement:
    value: float | int | bool | str
    unit: str | None = None
    is_surrogate: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.value, float):
            _finite_number(self.value, "measurement value")
        elif not isinstance(self.value, (int, bool, str)):
            raise ProtocolValidationError("measurement value is not JSON scalar")
        if self.unit is not None and (
            not isinstance(self.unit, str) or len(self.unit) > 64
        ):
            raise ProtocolValidationError("measurement unit is invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "is_surrogate": self.is_surrogate,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Measurement:
        _strict_keys(data, {"value", "unit", "is_surrogate"}, "Measurement")
        try:
            return cls(
                value=data["value"],
                unit=data.get("unit"),
                is_surrogate=data.get("is_surrogate", False),
            )
        except (KeyError, TypeError) as exc:
            raise ProtocolValidationError(f"invalid Measurement: {exc}") from exc


@dataclass(frozen=True)
class ToolResult:
    tool_name: str
    tool_version: str
    tier: int
    status: ToolStatus
    is_required: bool = False
    candidate_accepted: bool = True
    rejection_code: str | None = None
    measurements: dict[str, Measurement] = field(default_factory=dict)
    duration_ms: float = 0.0
    artifact_refs: tuple[str, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_id(self.tool_name, "tool_name")
        _require_id(self.tool_version, "tool_version")
        if not isinstance(self.tier, int) or self.tier < 0 or self.tier > 9:
            raise ProtocolValidationError("tier must be an integer in [0, 9]")
        _finite_number(self.duration_ms, "duration_ms")
        if self.duration_ms < 0:
            raise ProtocolValidationError("duration_ms must be non-negative")
        if self.status == ToolStatus.FAILED and not self.error_code:
            raise ProtocolValidationError("failed tool result requires error_code")
        if not isinstance(self.candidate_accepted, bool):
            raise ProtocolValidationError("candidate_accepted must be a boolean")
        if not self.candidate_accepted and not self.rejection_code:
            raise ProtocolValidationError(
                "rejected tool result requires rejection_code"
            )
        if self.candidate_accepted and self.rejection_code is not None:
            raise ProtocolValidationError(
                "accepted tool result must not include rejection_code"
            )
        if self.rejection_code is not None and (
            not isinstance(self.rejection_code, str)
            or not self.rejection_code
            or len(self.rejection_code) > 128
        ):
            raise ProtocolValidationError("rejection_code is invalid")
        if self.error_message is not None and len(self.error_message) > 1_000:
            raise ProtocolValidationError("error_message is too long")
        for name, measurement in self.measurements.items():
            if not isinstance(name, str) or not name or len(name) > 128:
                raise ProtocolValidationError("measurement name is invalid")
            if not isinstance(measurement, Measurement):
                raise ProtocolValidationError(
                    "tool measurements must contain Measurement values"
                )
        for ref in self.artifact_refs:
            if not isinstance(ref, str) or len(ref) > 1_024:
                raise ProtocolValidationError("artifact reference is invalid")
        _json_safe(self.details, "tool result details")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "tier": self.tier,
            "status": self.status.value,
            "is_required": self.is_required,
            "candidate_accepted": self.candidate_accepted,
            "rejection_code": self.rejection_code,
            "measurements": {
                key: value.to_dict() for key, value in self.measurements.items()
            },
            "duration_ms": self.duration_ms,
            "artifact_refs": list(self.artifact_refs),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolResult:
        allowed = {
            "tool_name", "tool_version", "tier", "status", "is_required", "measurements",
            "candidate_accepted", "rejection_code", "duration_ms", "artifact_refs",
            "error_code", "error_message", "details",
        }
        _strict_keys(data, allowed, "ToolResult")
        try:
            return cls(
                tool_name=data["tool_name"],
                tool_version=data["tool_version"],
                tier=data["tier"],
                status=ToolStatus(data["status"]),
                is_required=data.get("is_required", False),
                candidate_accepted=data.get("candidate_accepted", True),
                rejection_code=data.get("rejection_code"),
                measurements={
                    key: Measurement.from_dict(value)
                    for key, value in data.get("measurements", {}).items()
                },
                duration_ms=data.get("duration_ms", 0.0),
                artifact_refs=tuple(data.get("artifact_refs", [])),
                error_code=data.get("error_code"),
                error_message=data.get("error_message"),
                details=dict(data.get("details", {})),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolValidationError(f"invalid ToolResult: {exc}") from exc


@dataclass(frozen=True)
class ActionObservation:
    proposal_id: str
    parent_branch_id: str
    child_branch_id: str | None
    build_status: BuildStatus
    child_state: DesignState | None = None
    tool_results: tuple[ToolResult, ...] = ()
    deltas: dict[str, float] = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_id(self.proposal_id, "proposal_id")
        _require_id(self.parent_branch_id, "parent_branch_id")
        if self.child_branch_id is not None:
            _require_id(self.child_branch_id, "child_branch_id")
        if self.build_status == BuildStatus.SUCCESS:
            if self.child_state is None or self.child_branch_id is None:
                raise ProtocolValidationError(
                    "successful observation requires child_state and child_branch_id"
                )
        for key, value in self.deltas.items():
            if not isinstance(key, str):
                raise ProtocolValidationError("delta names must be strings")
            _finite_number(value, f"delta {key}")
        _require_supported_schema(self.schema_version)

    @property
    def hard_gates_passed(self) -> bool:
        """Whether every required tool executed and accepted the candidate."""
        return all(
            not result.is_required
            or (
                result.status == ToolStatus.SUCCESS
                and result.candidate_accepted
            )
            for result in self.tool_results
        )

    @property
    def is_eligible(self) -> bool:
        return (
            self.build_status == BuildStatus.SUCCESS
            and self.child_state is not None
            and self.hard_gates_passed
        )

    @property
    def is_terminal_eligible(self) -> bool:
        """Whether a terminal proposal may enter the final result set."""
        return (
            self.build_status == BuildStatus.TERMINATED
            and self.child_state is not None
            and self.hard_gates_passed
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "proposal_id": self.proposal_id,
            "parent_branch_id": self.parent_branch_id,
            "child_branch_id": self.child_branch_id,
            "build_status": self.build_status.value,
            "child_state": self.child_state.to_dict() if self.child_state else None,
            "tool_results": [result.to_dict() for result in self.tool_results],
            "deltas": self.deltas,
            "errors": list(self.errors),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionObservation:
        allowed = {
            "schema_version", "proposal_id", "parent_branch_id",
            "child_branch_id", "build_status", "child_state", "tool_results",
            "deltas", "errors",
        }
        _strict_keys(data, allowed, "ActionObservation")
        try:
            child_data = data.get("child_state")
            return cls(
                schema_version=data.get("schema_version", SCHEMA_VERSION),
                proposal_id=data["proposal_id"],
                parent_branch_id=data["parent_branch_id"],
                child_branch_id=data.get("child_branch_id"),
                build_status=BuildStatus(data["build_status"]),
                child_state=(
                    DesignState.from_dict(child_data) if child_data is not None else None
                ),
                tool_results=tuple(
                    ToolResult.from_dict(item)
                    for item in data.get("tool_results", [])
                ),
                deltas=dict(data.get("deltas", {})),
                errors=tuple(data.get("errors", [])),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolValidationError(f"invalid ActionObservation: {exc}") from exc


@dataclass(frozen=True)
class BranchDecision:
    proposal_id: str
    decision: BranchDecisionType
    reason: str = ""

    def __post_init__(self) -> None:
        _require_id(self.proposal_id, "proposal_id")
        if not isinstance(self.reason, str) or len(self.reason) > 2_000:
            raise ProtocolValidationError("decision reason is invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "decision": self.decision.value,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BranchDecision:
        _strict_keys(data, {"proposal_id", "decision", "reason"}, "BranchDecision")
        try:
            return cls(
                proposal_id=data["proposal_id"],
                decision=BranchDecisionType(data["decision"]),
                reason=data.get("reason", ""),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolValidationError(f"invalid BranchDecision: {exc}") from exc


@dataclass(frozen=True)
class Transition:
    step: int
    parent_states: tuple[DesignState, ...]
    proposals: tuple[MolecularAction, ...]
    observations: tuple[ActionObservation, ...]
    decisions: tuple[BranchDecision, ...]
    errors: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.step, int) or self.step < 0:
            raise ProtocolValidationError("transition step must be non-negative")
        proposal_ids = [proposal.proposal_id for proposal in self.proposals]
        if len(proposal_ids) != len(set(proposal_ids)):
            raise ProtocolValidationError("proposal ids must be unique per transition")
        known = set(proposal_ids)
        if any(obs.proposal_id not in known for obs in self.observations):
            raise ProtocolValidationError("observation references unknown proposal")
        if any(dec.proposal_id not in known for dec in self.decisions):
            raise ProtocolValidationError("decision references unknown proposal")
        if any(
            not isinstance(error, str) or not error or len(error) > 1_000
            for error in self.errors
        ):
            raise ProtocolValidationError("transition errors are invalid")
        _require_supported_schema(self.schema_version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "step": self.step,
            "parent_states": [state.to_dict() for state in self.parent_states],
            "proposals": [proposal.to_dict() for proposal in self.proposals],
            "observations": [obs.to_dict() for obs in self.observations],
            "decisions": [decision.to_dict() for decision in self.decisions],
            "errors": list(self.errors),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Transition:
        allowed = {
            "schema_version", "step", "parent_states", "proposals",
            "observations", "decisions", "errors",
        }
        _strict_keys(data, allowed, "Transition")
        try:
            return cls(
                schema_version=data.get("schema_version", SCHEMA_VERSION),
                step=data["step"],
                parent_states=tuple(
                    DesignState.from_dict(item)
                    for item in data.get("parent_states", [])
                ),
                proposals=tuple(
                    MolecularAction.from_dict(item)
                    for item in data.get("proposals", [])
                ),
                observations=tuple(
                    ActionObservation.from_dict(item)
                    for item in data.get("observations", [])
                ),
                decisions=tuple(
                    BranchDecision.from_dict(item)
                    for item in data.get("decisions", [])
                ),
                errors=tuple(data.get("errors", [])),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolValidationError(f"invalid Transition: {exc}") from exc
