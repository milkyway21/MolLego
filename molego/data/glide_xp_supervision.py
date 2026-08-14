"""Project validated Glide XP evidence onto Stage 1 cavity queries."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch
from torch.utils.data import Dataset

from ..core.interaction_types import (
    InteractionFamily,
    LigandRole,
    OpportunityStatus,
)
from .glide_xp import GlideXPPackage, PoseMode
from .pocket_geometry import CAVITY_INTERACTION_TYPES


_ROLE_TO_CAVITY_CHANNEL: dict[LigandRole, str] = {
    LigandRole.HBOND_DONOR: "ligand_hbond_donor",
    LigandRole.HBOND_ACCEPTOR: "ligand_hbond_acceptor",
    LigandRole.HYDROPHOBIC: "hydrophobic",
    LigandRole.AROMATIC: "pi_stacking",
    LigandRole.CATION: "ligand_cation",
    LigandRole.ANION: "ligand_anion",
    LigandRole.METAL_COORDINATOR: "metal_coordination",
    LigandRole.HALOGEN_DONOR: "halogen_bond_donor",
    LigandRole.WATER_BRIDGE_DONOR: "ligand_hbond_donor",
    LigandRole.WATER_BRIDGE_ACCEPTOR: "ligand_hbond_acceptor",
}


class GlideXPSupervisedDataset(Dataset):
    """Overlay native score-in-place XP evidence without rewriting base shards.

    The wrapper keeps the processed PDBbind dataset and its ``entries`` intact,
    so the existing pocket-budget sampler still applies. Redocked poses require
    pose-expanded samples and are deliberately not folded into one native sample.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        package: GlideXPPackage,
        *,
        mapping_radius_A: float = 1.25,
        require_coverage: bool = False,
    ) -> None:
        if mapping_radius_A <= 0:
            raise ValueError("mapping_radius_A must be positive")
        package.validate()
        self.base_dataset = base_dataset
        self.package = package
        self.mapping_radius_A = float(mapping_radius_A)
        self.entries = getattr(base_dataset, "entries", None)
        if self.entries is None:
            raise TypeError("Glide XP overlay requires base_dataset.entries")

        frame_to_complex = {
            row["receptor_frame_id"]: row["complex_id"]
            for row in package.tables["receptor_frames"]
        }
        complex_to_pdb = {
            row["complex_id"]: str(row["pdb_id"]).lower()
            for row in package.tables["complexes"]
        }
        selected: dict[str, Mapping[str, Any]] = {}
        for pose in package.tables["poses"]:
            if pose["pose_mode"] != PoseMode.NATIVE_SCORE_IN_PLACE.value:
                continue
            pdb_id = complex_to_pdb[frame_to_complex[pose["receptor_frame_id"]]]
            if pdb_id in selected:
                raise ValueError(
                    f"multiple native score-in-place poses found for {pdb_id}"
                )
            selected[pdb_id] = pose
        self._pose_by_sample = selected
        self._events_by_pose = _group_rows(
            package.tables["interaction_events"], "pose_id"
        )
        self._opportunities_by_pose = _group_rows(
            package.tables.get("opportunity_candidates", ()), "pose_id"
        )
        self._ligand_atoms_by_pose = _group_rows(
            package.tables["ligand_atoms"], "pose_id"
        )

        sample_ids = {str(entry["sample_id"]).lower() for entry in self.entries}
        covered = sample_ids & set(self._pose_by_sample)
        self.coverage = {
            "base_samples": len(sample_ids),
            "covered_samples": len(covered),
            "coverage_fraction": len(covered) / max(1, len(sample_ids)),
        }
        if require_coverage and covered != sample_ids:
            missing = sorted(sample_ids - covered)
            raise ValueError(
                "Glide XP native-pose coverage is incomplete; missing "
                f"{len(missing)} sample(s): {missing[:5]}"
            )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = dict(self.base_dataset[index])
        sample_id = str(sample["sample_id"]).lower()
        pose = self._pose_by_sample.get(sample_id)
        return self._augment(sample, pose)

    def _augment(
        self,
        sample: dict[str, object],
        pose: Mapping[str, Any] | None,
    ) -> dict[str, object]:
        query_coords = sample.get("query_coords")
        if not isinstance(query_coords, torch.Tensor):
            raise TypeError("Glide XP overlay requires tensor query_coords")
        count = query_coords.shape[0]
        roles = sample.get("query_interaction_labels")
        if not isinstance(roles, torch.Tensor):
            raise TypeError("Glide XP overlay requires query_interaction_labels")
        roles = roles.clone()

        families = torch.zeros(count, len(InteractionFamily), dtype=torch.float32)
        family_mask = torch.zeros(count, dtype=torch.bool)
        directions = torch.zeros(count, 3, dtype=torch.float32)
        direction_weight = torch.zeros(count, dtype=torch.float32)
        geometry = torch.zeros(count, 3, dtype=torch.float32)
        geometry_weight = torch.zeros(count, 3, dtype=torch.float32)
        utility = torch.zeros(count, dtype=torch.float32)
        utility_weight = torch.zeros(count, dtype=torch.float32)
        satisfaction = torch.zeros(count, dtype=torch.float32)
        satisfaction_mask = torch.zeros(count, dtype=torch.bool)
        state_roles = torch.zeros_like(roles)
        state_role_mask = torch.zeros(count, dtype=torch.bool)
        blocked = torch.zeros(count, dtype=torch.float32)
        blocked_mask = torch.zeros(count, dtype=torch.bool)

        if pose is not None:
            pose_id = str(pose["pose_id"])
            ligand_atoms = sorted(
                self._ligand_atoms_by_pose.get(pose_id, ()),
                key=lambda row: (int(row["mae_atom_index"]), str(row["ligand_atom_key"])),
            )
            if not ligand_atoms:
                raise ValueError(
                    f"native Glide XP pose {pose_id} has no ligand atom rows"
                )
            sample["ligand_coords"] = torch.tensor(
                [[row["x"], row["y"], row["z"]] for row in ligand_atoms],
                dtype=torch.float32,
            )
            sample["ligand_features"] = _ligand_role_features(ligand_atoms)
            for event in self._events_by_pose.get(pose_id, ()):
                query_index = _nearest_query(
                    query_coords, event["site_xyz"], self.mapping_radius_A
                )
                if query_index is None:
                    continue
                confidence = max(float(event["confidence"]), 1e-6)
                family = InteractionFamily(event["interaction_family"])
                role = _optional_role(event.get("required_ligand_role"))
                _mark_opportunity(
                    query_index,
                    family,
                    role,
                    roles,
                    families,
                    family_mask,
                )
                _accumulate_direction(
                    query_index,
                    event["direction_xyz"],
                    confidence,
                    directions,
                    direction_weight,
                )
                _accumulate_geometry(
                    query_index, event, confidence, geometry, geometry_weight
                )
                attribution = event.get("attribution_value")
                if (
                    attribution is not None
                    and event.get("attribution_units") == "GLIDE_SCORE"
                    and event.get("attribution_scope") != "POSE"
                    and event.get("attribution_source") != "GLIDE_GSCORE"
                ):
                    utility[query_index] += -float(attribution) * confidence
                    utility_weight[query_index] += confidence
                observed = bool(event["is_observed"])
                satisfaction_mask[query_index] = True
                satisfaction[query_index] = max(
                    satisfaction[query_index], float(observed)
                )
                state_role_mask[query_index] = True
                if observed and role is not None:
                    state_roles[
                        query_index, _role_channel_index(role, family)
                    ] = 1.0
                blocked_mask[query_index] = True
                if family == InteractionFamily.STERIC_CLASH:
                    blocked[query_index] = 1.0

            for opportunity in self._opportunities_by_pose.get(pose_id, ()):
                query_index = _nearest_query(
                    query_coords,
                    opportunity["site_xyz"],
                    self.mapping_radius_A,
                )
                if query_index is None:
                    continue
                confidence = max(float(opportunity["confidence"]), 1e-6)
                family = InteractionFamily(opportunity["interaction_family"])
                role = LigandRole(opportunity["required_ligand_role"])
                _mark_opportunity(
                    query_index,
                    family,
                    role,
                    roles,
                    families,
                    family_mask,
                )
                _accumulate_direction(
                    query_index,
                    opportunity["direction_xyz"],
                    confidence,
                    directions,
                    direction_weight,
                )
                status = OpportunityStatus(opportunity["candidate_status"])
                if status != OpportunityStatus.UNKNOWN:
                    satisfaction_mask[query_index] = True
                    state_role_mask[query_index] = True
                    blocked_mask[query_index] = True
                    if status == OpportunityStatus.SATISFIED:
                        satisfaction[query_index] = 1.0
                        state_roles[
                            query_index, _role_channel_index(role, family)
                        ] = 1.0
                    elif status == OpportunityStatus.BLOCKED:
                        blocked[query_index] = 1.0

        direction_mask = direction_weight > 0
        if torch.any(direction_mask):
            normalized = torch.nn.functional.normalize(
                directions[direction_mask], dim=-1, eps=1e-8
            )
            nonzero = torch.linalg.vector_norm(normalized, dim=-1) > 1e-8
            directions[direction_mask] = normalized
            valid_indices = torch.nonzero(direction_mask).flatten()
            direction_mask[valid_indices[~nonzero]] = False
        geometry_mask = geometry_weight > 0
        geometry = geometry / geometry_weight.clamp_min(1e-8)
        utility_mask = utility_weight > 0
        utility = utility / utility_weight.clamp_min(1e-8)

        sample.update({
            "query_interaction_labels": roles,
            "query_family_labels": families,
            "query_family_mask": family_mask,
            "query_direction_labels": directions,
            "query_direction_mask": direction_mask,
            "query_geometry_labels": geometry,
            "query_geometry_mask": geometry_mask,
            "query_xp_utility_labels": utility,
            "query_xp_utility_mask": utility_mask,
            "state_satisfaction_labels": satisfaction,
            "state_satisfaction_mask": satisfaction_mask,
            "state_interaction_labels": state_roles,
            "state_interaction_mask": state_role_mask,
            "state_blocked_labels": blocked,
            "state_blocked_mask": blocked_mask,
            "glide_xp_supervision": {
                "available": pose is not None,
                "pose_id": None if pose is None else pose["pose_id"],
                "pose_mode": None if pose is None else pose["pose_mode"],
                "mapping_radius_A": self.mapping_radius_A,
                "utility_semantics": "NEGATIVE_LOCAL_GLIDE_SCORE_ATTRIBUTION",
            },
        })
        return sample


def _group_rows(
    rows: object, field: str
) -> dict[str, tuple[Mapping[str, Any], ...]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:  # type: ignore[union-attr]
        grouped.setdefault(str(row[field]), []).append(row)
    return {key: tuple(values) for key, values in grouped.items()}


def _ligand_role_features(
    atoms: list[Mapping[str, Any]],
) -> torch.Tensor:
    features = torch.zeros(len(atoms), len(CAVITY_INTERACTION_TYPES))
    for index, atom in enumerate(atoms):
        values = {
            "ligand_hbond_donor": bool(atom["is_hbond_donor"]),
            "ligand_hbond_acceptor": bool(atom["is_hbond_acceptor"]),
            "hydrophobic": bool(atom["is_hydrophobic"]),
            "pi_stacking": bool(atom["is_aromatic"]),
            "ligand_cation": float(atom["formal_charge"]) > 0,
            "ligand_anion": float(atom["formal_charge"]) < 0,
            "cation_pi_ligand_cation": float(atom["formal_charge"]) > 0,
            "cation_pi_ligand_aromatic": bool(atom["is_aromatic"]),
            "metal_coordination": (
                str(atom["element"]).upper() in {"N", "O", "S", "P"}
                and (bool(atom["is_hbond_donor"]) or bool(atom["is_hbond_acceptor"]))
            ),
            "halogen_bond_donor": bool(atom["is_halogen"]),
        }
        for role, present in values.items():
            features[index, CAVITY_INTERACTION_TYPES.index(role)] = float(present)
    return features


def _nearest_query(
    query_coords: torch.Tensor,
    site_xyz: object,
    radius_A: float,
) -> int | None:
    site = torch.as_tensor(site_xyz, dtype=query_coords.dtype, device=query_coords.device)
    distances = torch.linalg.vector_norm(query_coords - site, dim=-1)
    index = int(torch.argmin(distances).item())
    return index if float(distances[index]) <= radius_A else None


def _optional_role(value: object) -> LigandRole | None:
    if value is None or value == "":
        return None
    return LigandRole(str(value))


def _role_channel_index(
    role: LigandRole,
    family: InteractionFamily,
) -> int:
    if family == InteractionFamily.CATION_PI:
        if role == LigandRole.CATION:
            return CAVITY_INTERACTION_TYPES.index("cation_pi_ligand_cation")
        if role == LigandRole.AROMATIC:
            return CAVITY_INTERACTION_TYPES.index("cation_pi_ligand_aromatic")
    return CAVITY_INTERACTION_TYPES.index(_ROLE_TO_CAVITY_CHANNEL[role])


def _mark_opportunity(
    query_index: int,
    family: InteractionFamily,
    role: LigandRole | None,
    roles: torch.Tensor,
    families: torch.Tensor,
    family_mask: torch.Tensor,
) -> None:
    families[query_index, list(InteractionFamily).index(family)] = 1.0
    family_mask[query_index] = True
    if role is not None:
        roles[query_index, _role_channel_index(role, family)] = 1.0


def _accumulate_direction(
    query_index: int,
    value: object,
    weight: float,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    vector = torch.as_tensor(value, dtype=target.dtype, device=target.device)
    if float(torch.linalg.vector_norm(vector)) <= 1e-8:
        return
    target[query_index] += vector * weight
    weights[query_index] += weight


def _accumulate_geometry(
    query_index: int,
    event: Mapping[str, Any],
    weight: float,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    distance = event.get("distance_A")
    if distance is None:
        distance = event.get("centroid_distance_A")
    if distance is not None:
        target[query_index, 0] += float(distance) * weight
        weights[query_index, 0] += weight
    angle = event.get("donor_angle_deg")
    if angle is None:
        angle = event.get("plane_angle_deg")
    if angle is None:
        angle = event.get("acceptor_angle_deg")
    if angle is not None:
        target[query_index, 1] += math.cos(math.radians(float(angle))) * weight
        weights[query_index, 1] += weight
    lateral_offset = event.get("lateral_offset_A")
    if lateral_offset is not None:
        target[query_index, 2] += float(lateral_offset) * weight
        weights[query_index, 2] += weight
