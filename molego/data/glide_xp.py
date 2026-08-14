"""Versioned normalized data contract for Glide XP supervision.

Glide scores, score terms, descriptors and detected interaction geometry have
different semantics. This module keeps them separate and validates external
exports before they enter MoLego preprocessing or training.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..core.interaction_types import (
    InteractionFamily,
    LigandRole,
    OpportunityStatus,
)


GLIDE_XP_SCHEMA_VERSION = "glide-xp-v1"


class GlideXPContractError(ValueError):
    """Raised when an external Glide XP package violates the v1 contract."""


class PoseMode(str, Enum):
    """How a pose entered the dataset."""

    NATIVE_SCORE_IN_PLACE = "NATIVE_SCORE_IN_PLACE"
    TRAJECTORY_SCORE_IN_PLACE = "TRAJECTORY_SCORE_IN_PLACE"
    XP_REDOCK = "XP_REDOCK"


_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "complexes": ("complex_id", "pdb_id", "split"),
    "receptor_frames": (
        "receptor_frame_id", "complex_id", "frame_source", "trajectory_id", "frame_index",
        "time_ps", "receptor_path", "receptor_sha256",
    ),
    "receptor_atoms": (
        "receptor_frame_id", "protein_atom_key", "mae_atom_index", "chain_id",
        "residue_name", "residue_number", "insertion_code", "atom_name",
        "element", "formal_charge", "is_hbond_donor", "is_hbond_acceptor",
        "is_aromatic", "is_hydrophobic", "is_metal", "x", "y", "z",
    ),
    "ligand_states": (
        "ligand_state_id", "complex_id", "parent_ligand_id",
        "atom_mapped_smiles", "formal_charge", "prep_state",
    ),
    "poses": (
        "pose_id", "receptor_frame_id", "ligand_state_id", "pose_mode",
        "pose_rank", "gscore", "emodel", "native_rmsd_A", "scoring_status",
        "error_message", "raw_pose_path",
    ),
    "ligand_atoms": (
        "pose_id", "ligand_atom_key", "atom_map", "mae_atom_index", "element",
        "formal_charge", "is_hbond_donor", "is_hbond_acceptor", "is_aromatic",
        "is_hydrophobic", "is_halogen", "x", "y", "z",
    ),
    "xp_terms": (
        "xp_term_id", "pose_id", "term_name", "value", "units", "scope",
        "kind", "is_additive_to_gscore", "ligand_atom_keys",
        "protein_atom_keys",
    ),
    "interaction_events": (
        "event_id", "pose_id", "interaction_family", "subtype", "favorability",
        "protein_atom_keys", "ligand_atom_keys", "mediator_atom_keys",
        "protein_residue_id", "protein_role", "required_ligand_role", "site_xyz",
        "direction_xyz", "distance_A", "donor_angle_deg", "acceptor_angle_deg",
        "centroid_distance_A", "plane_angle_deg", "lateral_offset_A",
        "is_observed", "detector", "confidence", "xp_term_refs",
        "attribution_value", "attribution_source", "attribution_scope",
        "attribution_units", "quality_flags",
    ),
    "opportunity_candidates": (
        "opportunity_id", "pose_id", "interaction_family",
        "required_ligand_role", "site_xyz", "direction_xyz", "candidate_status",
        "supporting_protein_atom_keys", "free_radius_A",
        "path_bottleneck_radius_A", "confidence", "quality_flags",
    ),
    "fragment_actions": (
        "action_id", "parent_pose_id", "child_pose_id", "operation", "fragment_id",
        "parent_atom_map", "fragment_atom_map", "bond_type",
        "target_opportunity_ids", "formed_event_ids", "preserved_event_pairs",
        "lost_event_ids", "delta_gscore", "chemical_valid", "geometric_valid",
        "rejection_codes", "label_rank",
    ),
    "frame_interaction_counts": (
        "pose_id", "interaction_family", "contact_count", "has_contact",
        "detector", "quality_flags",
    ),
}

_REQUIRED_TABLES = frozenset({
    "complexes", "receptor_frames", "receptor_atoms", "ligand_states", "poses",
    "ligand_atoms", "xp_terms", "interaction_events",
})


def required_table_columns() -> dict[str, tuple[str, ...]]:
    """Return a copy of the normalized Glide XP v1 table contract."""

    return dict(_TABLE_COLUMNS)


def required_table_names() -> frozenset[str]:
    """Return tables that every training-ready Glide XP package must contain."""

    return _REQUIRED_TABLES


@dataclass(frozen=True)
class GlideXPValidationReport:
    """Counts produced after a package passes all contract checks."""

    complex_count: int
    receptor_frame_count: int
    pose_count: int
    interaction_event_count: int
    fragment_action_count: int
    is_valid: bool = True


class GlideXPPackage:
    """An in-memory view of one normalized Glide XP v1 export."""

    def __init__(
        self,
        manifest: Mapping[str, Any],
        tables: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> None:
        self.manifest = dict(manifest)
        self.tables = {
            name: [dict(row) for row in rows]
            for name, rows in tables.items()
        }

    @classmethod
    def from_records(
        cls,
        manifest: Mapping[str, Any],
        tables: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> "GlideXPPackage":
        """Build a package from untrusted mappings without coercing values."""

        if not isinstance(manifest, Mapping) or not isinstance(tables, Mapping):
            raise GlideXPContractError("manifest and tables must be mappings")
        return cls(manifest, tables)

    @classmethod
    def from_directory(cls, root: str | Path) -> "GlideXPPackage":
        """Read ``manifest.json`` and normalized Parquet tables from ``root``."""

        root_path = Path(root)
        try:
            manifest = json.loads((root_path / "manifest.json").read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GlideXPContractError(f"cannot read manifest.json: {exc}") from exc
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - dependency boundary
            raise GlideXPContractError("pandas is required to read Glide XP Parquet") from exc
        tables: dict[str, list[dict[str, Any]]] = {}
        for name in _TABLE_COLUMNS:
            path = root_path / f"{name}.parquet"
            if not path.is_file():
                continue
            try:
                tables[name] = pd.read_parquet(path).to_dict(orient="records")
            except (ImportError, OSError, ValueError) as exc:
                raise GlideXPContractError(
                    f"cannot read {path.name}; install a pandas Parquet engine: {exc}"
                ) from exc
        return cls(manifest, tables)

    def to_directory(self, root: str | Path) -> None:
        """Write a new Parquet package without overwriting existing evidence."""

        root_path = Path(root)
        targets = [root_path / "manifest.json"] + [
            root_path / f"{name}.parquet" for name in self.tables
        ]
        if any(path.exists() for path in targets):
            raise FileExistsError("refusing to overwrite an existing Glide XP package")
        self.validate()
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - dependency boundary
            raise GlideXPContractError("pandas is required to write Glide XP Parquet") from exc
        root_path.mkdir(parents=True, exist_ok=True)
        (root_path / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        for name, rows in self.tables.items():
            try:
                pd.DataFrame(rows).to_parquet(root_path / f"{name}.parquet", index=False)
            except (ImportError, OSError, ValueError) as exc:
                raise GlideXPContractError(
                    f"cannot write {name}.parquet; install a pandas Parquet engine: {exc}"
                ) from exc

    def validate(self, *, score_tolerance: float = 1e-5) -> GlideXPValidationReport:
        """Validate identities, references and score/interaction semantics."""

        self._validate_manifest()
        missing_tables = sorted(_REQUIRED_TABLES - set(self.tables))
        if missing_tables:
            raise GlideXPContractError(f"missing required tables: {missing_tables}")
        self._validate_columns()

        complex_ids = self._unique_ids("complexes", "complex_id")
        frame_ids = self._unique_ids("receptor_frames", "receptor_frame_id")
        state_ids = self._unique_ids("ligand_states", "ligand_state_id")
        pose_ids = self._unique_ids("poses", "pose_id")
        term_ids = self._unique_ids("xp_terms", "xp_term_id")
        event_ids = self._unique_ids("interaction_events", "event_id")
        opportunity_ids: set[str] = set()
        if "opportunity_candidates" in self.tables:
            opportunity_ids = self._unique_ids(
                "opportunity_candidates", "opportunity_id"
            )
        if "fragment_actions" in self.tables:
            self._unique_ids("fragment_actions", "action_id")

        self._require_foreign_keys("receptor_frames", "complex_id", complex_ids)
        self._require_foreign_keys("ligand_states", "complex_id", complex_ids)
        self._require_foreign_keys("receptor_atoms", "receptor_frame_id", frame_ids)
        self._require_foreign_keys("poses", "receptor_frame_id", frame_ids)
        self._require_foreign_keys("poses", "ligand_state_id", state_ids)
        self._require_foreign_keys("ligand_atoms", "pose_id", pose_ids)
        self._require_foreign_keys("xp_terms", "pose_id", pose_ids)
        self._require_foreign_keys("interaction_events", "pose_id", pose_ids)

        self._validate_atom_identity(frame_ids, pose_ids)
        self._validate_pose_semantics()
        self._validate_frame_semantics()
        self._validate_term_atom_references()
        self._validate_additive_terms(score_tolerance)
        self._validate_interactions(term_ids)
        self._validate_opportunities(pose_ids)
        self._validate_frame_interaction_counts(pose_ids)
        self._validate_fragment_actions(
            pose_ids, event_ids, opportunity_ids, score_tolerance
        )
        return GlideXPValidationReport(
            complex_count=len(complex_ids),
            receptor_frame_count=len(frame_ids),
            pose_count=len(pose_ids),
            interaction_event_count=len(self.tables["interaction_events"]),
            fragment_action_count=len(self.tables.get("fragment_actions", ())),
        )

    def _validate_manifest(self) -> None:
        required = {
            "schema_version", "dataset_id", "source_dataset", "schrodinger_version",
            "glide_version", "force_field", "xp_protocol_id",
            "protein_preparation_protocol_id", "ligand_preparation_protocol_id",
            "interaction_detector_protocol_id",
            "top_k_redocked_poses", "frame_semantics",
            "coordinate_units", "time_units", "direction_convention",
            "delta_gscore_semantics", "local_utility_semantics",
        }
        missing = sorted(required - set(self.manifest))
        if missing:
            raise GlideXPContractError(f"manifest missing fields: {missing}")
        if self.manifest["schema_version"] != GLIDE_XP_SCHEMA_VERSION:
            raise GlideXPContractError("unsupported Glide XP schema_version")
        if self.manifest["frame_semantics"] != "receptor_conformation":
            raise GlideXPContractError(
                "frame_semantics must be 'receptor_conformation'; pose rank is separate"
            )
        exact_semantics = {
            "coordinate_units": "angstrom",
            "time_units": "ps",
            "direction_convention": "SITE_TO_SUPPORTING_PROTEIN",
            "delta_gscore_semantics": "CHILD_MINUS_PARENT",
            "local_utility_semantics": "NEGATIVE_LOCAL_SCORE_ATTRIBUTION",
        }
        for field, expected in exact_semantics.items():
            if self.manifest[field] != expected:
                raise GlideXPContractError(
                    f"manifest {field} must be {expected!r}"
                )
        top_k = self.manifest["top_k_redocked_poses"]
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise GlideXPContractError("top_k_redocked_poses must be a positive integer")

    def _validate_columns(self) -> None:
        for table, rows in self.tables.items():
            if table not in _TABLE_COLUMNS:
                raise GlideXPContractError(f"unknown normalized table: {table}")
            required = set(_TABLE_COLUMNS[table])
            for index, row in enumerate(rows):
                missing = sorted(required - set(row))
                if missing:
                    raise GlideXPContractError(
                        f"{table}[{index}] missing fields: {missing}"
                    )

    def _unique_ids(self, table: str, field: str) -> set[str]:
        values: list[str] = []
        for row in self.tables[table]:
            value = row[field]
            if not isinstance(value, str) or not value.strip():
                raise GlideXPContractError(f"{table}.{field} must be a non-empty string")
            values.append(value)
        if len(values) != len(set(values)):
            raise GlideXPContractError(f"{table}.{field} values must be unique")
        return set(values)

    def _require_foreign_keys(self, table: str, field: str, valid: set[str]) -> None:
        dangling = sorted({row[field] for row in self.tables[table]} - valid)
        if dangling:
            raise GlideXPContractError(f"{table}.{field} has dangling values: {dangling}")

    def _validate_pose_semantics(self) -> None:
        for row in self.tables["poses"]:
            try:
                mode = PoseMode(row["pose_mode"])
            except ValueError as exc:
                raise GlideXPContractError(f"unsupported pose_mode: {row['pose_mode']}") from exc
            rank = row["pose_rank"]
            if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
                raise GlideXPContractError("pose_rank must be a non-negative integer")
            if mode == PoseMode.NATIVE_SCORE_IN_PLACE and rank != 0:
                raise GlideXPContractError("native score-in-place pose_rank must be 0")
            if mode == PoseMode.TRAJECTORY_SCORE_IN_PLACE and rank != 0:
                raise GlideXPContractError(
                    "trajectory score-in-place pose_rank must be 0"
                )
            if mode == PoseMode.XP_REDOCK and rank < 1:
                raise GlideXPContractError("XP redocked pose_rank must start at 1")
            if row["scoring_status"] == "SUCCESS":
                _finite_number(row["gscore"], "poses.gscore")

    def _validate_atom_identity(
        self, frame_ids: set[str], pose_ids: set[str]
    ) -> None:
        receptor_keys: set[tuple[str, str]] = set()
        receptor_indices: set[tuple[str, int]] = set()
        frames_with_atoms: set[str] = set()
        for atom in self.tables["receptor_atoms"]:
            frame_id = str(atom["receptor_frame_id"])
            frames_with_atoms.add(frame_id)
            key = (frame_id, str(atom["protein_atom_key"]))
            index = (frame_id, int(atom["mae_atom_index"]))
            if key in receptor_keys or index in receptor_indices:
                raise GlideXPContractError(
                    "receptor atom keys and MAE indices must be unique within a frame"
                )
            receptor_keys.add(key)
            receptor_indices.add(index)
        if frames_with_atoms != frame_ids:
            raise GlideXPContractError(
                "every receptor frame must contain receptor atom rows"
            )

        ligand_keys: set[tuple[str, str]] = set()
        ligand_indices: set[tuple[str, int]] = set()
        ligand_maps: set[tuple[str, int]] = set()
        poses_with_atoms: set[str] = set()
        for atom in self.tables["ligand_atoms"]:
            pose_id = str(atom["pose_id"])
            poses_with_atoms.add(pose_id)
            key = (pose_id, str(atom["ligand_atom_key"]))
            index = (pose_id, int(atom["mae_atom_index"]))
            atom_map = atom["atom_map"]
            mapped = None if atom_map is None else (pose_id, int(atom_map))
            if key in ligand_keys or index in ligand_indices:
                raise GlideXPContractError(
                    "ligand atom keys and MAE indices must be unique within a pose"
                )
            if mapped is not None and mapped in ligand_maps:
                raise GlideXPContractError(
                    "non-null ligand atom maps must be unique within a pose"
                )
            ligand_keys.add(key)
            ligand_indices.add(index)
            if mapped is not None:
                ligand_maps.add(mapped)
        if poses_with_atoms != pose_ids:
            raise GlideXPContractError(
                "every pose must contain ligand atom rows"
            )

    def _validate_frame_semantics(self) -> None:
        for frame in self.tables["receptor_frames"]:
            index = frame["frame_index"]
            time_ps = frame["time_ps"]
            trajectory_id = frame["trajectory_id"]
            if index is None:
                if time_ps is not None or trajectory_id is not None:
                    raise GlideXPContractError(
                        "non-trajectory receptor frames require null trajectory fields"
                    )
                continue
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
            ):
                raise GlideXPContractError(
                    "receptor frame_index must be a non-negative integer"
                )
            if not isinstance(trajectory_id, str) or not trajectory_id.strip():
                raise GlideXPContractError(
                    "trajectory receptor frames require trajectory_id"
                )
            if time_ps is not None and not _is_nonnegative_number(time_ps):
                raise GlideXPContractError(
                    "receptor frame time_ps must be non-negative or null"
                )

    def _validate_additive_terms(self, tolerance: float) -> None:
        terms_by_pose: dict[str, list[Mapping[str, Any]]] = {}
        for term in self.tables["xp_terms"]:
            _finite_number(term["value"], "xp_terms.value")
            terms_by_pose.setdefault(term["pose_id"], []).append(term)
        for pose in self.tables["poses"]:
            if pose["scoring_status"] != "SUCCESS":
                continue
            additive = [
                term for term in terms_by_pose.get(pose["pose_id"], ())
                if term["is_additive_to_gscore"]
            ]
            if not additive:
                raise GlideXPContractError(
                    f"successful pose {pose['pose_id']} has no additive XP ScoreTerms"
                )
            observed = sum(float(term["value"]) for term in additive)
            expected = float(pose["gscore"])
            if not math.isclose(observed, expected, abs_tol=tolerance, rel_tol=0.0):
                raise GlideXPContractError(
                    f"additive XP terms for {pose['pose_id']} sum to {observed}, "
                    f"not GScore {expected}"
                )

    def _validate_term_atom_references(self) -> None:
        pose_to_frame = {
            row["pose_id"]: row["receptor_frame_id"] for row in self.tables["poses"]
        }
        protein_atoms = {
            (row["receptor_frame_id"], row["protein_atom_key"])
            for row in self.tables["receptor_atoms"]
        }
        ligand_atoms = {
            (row["pose_id"], row["ligand_atom_key"])
            for row in self.tables["ligand_atoms"]
        }
        for term in self.tables["xp_terms"]:
            if not isinstance(term["is_additive_to_gscore"], bool):
                raise GlideXPContractError(
                    "xp_terms.is_additive_to_gscore must be boolean"
                )
            pose_id = term["pose_id"]
            frame_id = pose_to_frame[pose_id]
            missing_ligand = [
                key for key in term["ligand_atom_keys"]
                if (pose_id, key) not in ligand_atoms
            ]
            missing_protein = [
                key for key in term["protein_atom_keys"]
                if (frame_id, key) not in protein_atoms
            ]
            if missing_ligand or missing_protein:
                raise GlideXPContractError(
                    "xp_terms contains dangling ligand/protein atom references"
                )
            if term["is_additive_to_gscore"] and (
                term["scope"] != "POSE"
                or term["ligand_atom_keys"]
                or term["protein_atom_keys"]
            ):
                raise GlideXPContractError(
                    "additive Glide ScoreTerms must remain pose-scoped"
                )

    def _validate_interactions(self, term_ids: set[str]) -> None:
        pose_to_frame = {
            row["pose_id"]: row["receptor_frame_id"] for row in self.tables["poses"]
        }
        protein_atoms = {
            (row["receptor_frame_id"], row["protein_atom_key"])
            for row in self.tables["receptor_atoms"]
        }
        ligand_atoms = {
            (row["pose_id"], row["ligand_atom_key"])
            for row in self.tables["ligand_atoms"]
        }
        term_to_pose = {
            row["xp_term_id"]: row["pose_id"] for row in self.tables["xp_terms"]
        }
        for event in self.tables["interaction_events"]:
            try:
                family = InteractionFamily(event["interaction_family"])
            except ValueError as exc:
                raise GlideXPContractError(
                    f"unsupported interaction_family: {event['interaction_family']}"
                ) from exc
            required_role = event["required_ligand_role"]
            if required_role not in (None, ""):
                try:
                    LigandRole(required_role)
                except ValueError as exc:
                    raise GlideXPContractError(
                        "interaction event has unsupported required_ligand_role"
                    ) from exc
            elif family not in {
                InteractionFamily.STERIC_CLASH,
                InteractionFamily.POLAR_EXPOSURE_PENALTY,
            }:
                raise GlideXPContractError(
                    "favorable interaction events require a ligand-side role"
                )
            pose_id = event["pose_id"]
            frame_id = pose_to_frame[pose_id]
            missing_protein = [
                key for key in event["protein_atom_keys"]
                if (frame_id, key) not in protein_atoms
            ]
            if missing_protein:
                raise GlideXPContractError(
                    f"interaction_events.protein_atom_keys are dangling: {missing_protein}"
                )
            missing_ligand = [
                key for key in event["ligand_atom_keys"]
                if (pose_id, key) not in ligand_atoms
            ]
            if missing_ligand:
                raise GlideXPContractError(
                    f"interaction_events.ligand_atom_keys are dangling: {missing_ligand}"
                )
            missing_terms = sorted(set(event["xp_term_refs"]) - term_ids)
            if missing_terms:
                raise GlideXPContractError(
                    f"interaction_events.xp_term_refs are dangling: {missing_terms}"
                )
            if any(term_to_pose[term_id] != pose_id for term_id in event["xp_term_refs"]):
                raise GlideXPContractError(
                    "interaction event references an XP term from a different pose"
                )
            _vector3(event["site_xyz"], "interaction_events.site_xyz")
            _nonzero_vector3(
                event["direction_xyz"], "interaction_events.direction_xyz"
            )
            _probability(event["confidence"], "interaction_events.confidence")
            if family == InteractionFamily.DIRECT_HBOND:
                distance = event["distance_A"]
                if distance is None or not _is_positive_number(distance):
                    raise GlideXPContractError(
                        "DIRECT_HBOND distance_A must be positive; use null when unknown"
                    )
                if not event["protein_role"] or not event["required_ligand_role"]:
                    raise GlideXPContractError("DIRECT_HBOND must preserve donor/acceptor roles")
            if (
                event["attribution_source"] == "GLIDE_GSCORE"
                and event["attribution_scope"] == "PAIR"
            ):
                raise GlideXPContractError(
                    "pose-level GScore cannot be represented as a pair attribution"
                )
            attribution = event["attribution_value"]
            attribution_metadata = (
                event["attribution_source"],
                event["attribution_scope"],
                event["attribution_units"],
            )
            if attribution is None:
                if any(value is not None for value in attribution_metadata):
                    raise GlideXPContractError(
                        "null interaction attribution requires null attribution metadata"
                    )
            else:
                _finite_number(
                    attribution, "interaction_events.attribution_value"
                )
                if any(
                    not isinstance(value, str) or not value.strip()
                    for value in attribution_metadata
                ):
                    raise GlideXPContractError(
                        "interaction attribution requires source, scope and units"
                    )

    def _validate_opportunities(self, pose_ids: set[str]) -> None:
        if "opportunity_candidates" not in self.tables:
            return
        self._require_foreign_keys(
            "opportunity_candidates", "pose_id", pose_ids
        )
        pose_to_frame = {
            row["pose_id"]: row["receptor_frame_id"] for row in self.tables["poses"]
        }
        protein_atoms = {
            (row["receptor_frame_id"], row["protein_atom_key"])
            for row in self.tables["receptor_atoms"]
        }
        for opportunity in self.tables["opportunity_candidates"]:
            try:
                InteractionFamily(opportunity["interaction_family"])
                LigandRole(opportunity["required_ligand_role"])
                OpportunityStatus(opportunity["candidate_status"])
            except ValueError as exc:
                raise GlideXPContractError(
                    "opportunity candidate has an unsupported family, role or status"
                ) from exc
            _vector3(opportunity["site_xyz"], "opportunity_candidates.site_xyz")
            _nonzero_vector3(
                opportunity["direction_xyz"],
                "opportunity_candidates.direction_xyz",
            )
            _probability(
                opportunity["confidence"], "opportunity_candidates.confidence"
            )
            for name in ("free_radius_A", "path_bottleneck_radius_A"):
                value = opportunity[name]
                if value is not None and not _is_nonnegative_number(value):
                    raise GlideXPContractError(
                        f"opportunity_candidates.{name} must be non-negative or null"
                    )
            frame_id = pose_to_frame[opportunity["pose_id"]]
            missing = [
                key for key in opportunity["supporting_protein_atom_keys"]
                if (frame_id, key) not in protein_atoms
            ]
            if missing:
                raise GlideXPContractError(
                    "opportunity_candidates.supporting_protein_atom_keys are "
                    f"dangling: {missing}"
                )

    def _validate_frame_interaction_counts(self, pose_ids: set[str]) -> None:
        table = self.tables.get("frame_interaction_counts")
        if table is None:
            return
        self._require_foreign_keys("frame_interaction_counts", "pose_id", pose_ids)
        observed_keys: set[tuple[str, str]] = set()
        for row in table:
            try:
                family = InteractionFamily(row["interaction_family"])
            except ValueError as exc:
                raise GlideXPContractError(
                    "frame_interaction_counts has unsupported interaction_family"
                ) from exc
            key = (str(row["pose_id"]), family.value)
            if key in observed_keys:
                raise GlideXPContractError(
                    "frame_interaction_counts must be unique per pose/family"
                )
            observed_keys.add(key)
            count = row["contact_count"]
            if (
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
            ):
                raise GlideXPContractError(
                    "frame_interaction_counts.contact_count must be non-negative integer"
                )
            if not isinstance(row["has_contact"], bool):
                raise GlideXPContractError(
                    "frame_interaction_counts.has_contact must be boolean"
                )
            if row["has_contact"] != (count > 0):
                raise GlideXPContractError(
                    "frame_interaction_counts.has_contact must equal contact_count > 0"
                )

    def _validate_fragment_actions(
        self,
        pose_ids: set[str],
        event_ids: set[str],
        opportunity_ids: set[str],
        score_tolerance: float,
    ) -> None:
        scores = {
            row["pose_id"]: float(row["gscore"])
            for row in self.tables["poses"]
            if row["scoring_status"] == "SUCCESS"
        }
        event_to_pose = {
            row["event_id"]: row["pose_id"]
            for row in self.tables["interaction_events"]
        }
        opportunity_to_pose = {
            row["opportunity_id"]: row["pose_id"]
            for row in self.tables.get("opportunity_candidates", ())
        }
        for action in self.tables.get("fragment_actions", ()):
            if action["parent_pose_id"] not in pose_ids:
                raise GlideXPContractError("fragment_actions.parent_pose_id is dangling")
            child = action["child_pose_id"]
            if child is not None and child not in pose_ids:
                raise GlideXPContractError("fragment_actions.child_pose_id is dangling")
            missing_opportunities = sorted(
                set(action["target_opportunity_ids"]) - opportunity_ids
            )
            if missing_opportunities:
                raise GlideXPContractError(
                    "fragment_actions.target_opportunity_ids are dangling: "
                    f"{missing_opportunities}"
                )
            if any(
                opportunity_to_pose[opportunity_id]
                != action["parent_pose_id"]
                for opportunity_id in action["target_opportunity_ids"]
            ):
                raise GlideXPContractError(
                    "fragment action target opportunities must belong to parent pose"
                )
            preserved_pairs = action["preserved_event_pairs"]
            if not isinstance(preserved_pairs, (list, tuple)) or any(
                not isinstance(pair, (list, tuple)) or len(pair) != 2
                for pair in preserved_pairs
            ):
                raise GlideXPContractError(
                    "fragment_actions.preserved_event_pairs must contain "
                    "[parent_event_id, child_event_id] pairs"
                )
            formed = action["formed_event_ids"]
            lost = action["lost_event_ids"]
            if len(formed) != len(set(formed)) or len(lost) != len(set(lost)):
                raise GlideXPContractError(
                    "fragment action formed/lost event IDs must be unique"
                )
            pair_event_ids = [event_id for pair in preserved_pairs for event_id in pair]
            missing_events = sorted(
                (set(formed) | set(lost) | set(pair_event_ids)) - event_ids
            )
            if missing_events:
                raise GlideXPContractError(
                    f"fragment_actions event references are dangling: {missing_events}"
                )
            if child is None and (formed or preserved_pairs):
                raise GlideXPContractError(
                    "fragment actions without a child pose cannot form/preserve events"
                )
            if child is not None:
                if any(event_to_pose[event_id] != child for event_id in formed):
                    raise GlideXPContractError(
                        "formed events must belong to the child pose"
                    )
                if any(
                    event_to_pose[parent_event] != action["parent_pose_id"]
                    or event_to_pose[child_event] != child
                    for parent_event, child_event in preserved_pairs
                ):
                    raise GlideXPContractError(
                        "preserved event pairs must map parent pose to child pose"
                    )
            if any(
                event_to_pose[event_id] != action["parent_pose_id"]
                for event_id in lost
            ):
                raise GlideXPContractError(
                    "lost events must belong to the parent pose"
                )
            delta = action["delta_gscore"]
            if delta is not None:
                _finite_number(delta, "fragment_actions.delta_gscore")
                if child in scores and action["parent_pose_id"] in scores:
                    expected = scores[child] - scores[action["parent_pose_id"]]
                    if not math.isclose(
                        float(delta), expected, abs_tol=score_tolerance, rel_tol=0.0
                    ):
                        raise GlideXPContractError(
                            "fragment_actions.delta_gscore must equal child GScore "
                            "minus parent GScore"
                        )


def _finite_number(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GlideXPContractError(f"{name} must be numeric")
    if not math.isfinite(float(value)):
        raise GlideXPContractError(f"{name} must be finite")


def _is_positive_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _is_nonnegative_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _probability(value: Any, name: str) -> None:
    _finite_number(value, name)
    if not 0.0 <= float(value) <= 1.0:
        raise GlideXPContractError(f"{name} must be in [0, 1]")


def _vector3(value: Any, name: str) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise GlideXPContractError(f"{name} must contain three coordinates")
    for component in value:
        _finite_number(component, name)


def _nonzero_vector3(value: Any, name: str) -> None:
    _vector3(value, name)
    if math.sqrt(sum(float(component) ** 2 for component in value)) <= 1e-8:
        raise GlideXPContractError(f"{name} must be non-zero")
