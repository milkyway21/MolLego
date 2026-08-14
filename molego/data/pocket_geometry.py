"""Deterministic pocket free-space and static access-path geometry.

These utilities describe one fixed receptor conformation.  They do not model
protein flexibility or claim to recover a physical ligand binding pathway.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

import torch

from ..core.interaction_types import InteractionFamily
from .interaction_annotations import AtomRecord


CAVITY_SCHEMA_VERSION = "stage1-cavity-v3-pocket2mol10"
CAVITY_INTERACTION_TYPES: tuple[str, ...] = (
    "ligand_hbond_donor",
    "ligand_hbond_acceptor",
    "hydrophobic",
    "pi_stacking",
    "ligand_cation",
    "ligand_anion",
    "cation_pi_ligand_cation",
    "cation_pi_ligand_aromatic",
    "metal_coordination",
    "halogen_bond_donor",
)


VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "ZN": 1.39,
    "MG": 1.73,
    "CA": 1.94,
    "FE": 1.56,
    "MN": 1.61,
    "CU": 1.40,
    "CO": 1.52,
    "NI": 1.63,
}


@dataclass(frozen=True)
class CavityGrid:
    """Free query points around a reference ligand."""

    points: torch.Tensor
    free_radius: torch.Tensor
    native_occupancy: torch.Tensor
    boundary_mask: torch.Tensor
    bounds_min: torch.Tensor
    bounds_max: torch.Tensor
    spacing: float


@dataclass(frozen=True)
class AccessPath:
    """A maximin path and its static clearance profile."""

    indices: torch.Tensor
    points: torch.Tensor
    clearance_profile: torch.Tensor
    bottleneck_radius: float
    bottleneck_index: int


def _coords(atoms: Sequence[AtomRecord]) -> torch.Tensor:
    return torch.tensor([atom.coordinate for atom in atoms], dtype=torch.float32)


def build_ligand_role_features(
    ligand_atoms: Sequence[AtomRecord],
) -> torch.Tensor:
    """Encode ligand-side interaction roles in cavity target channel order."""

    features = torch.zeros(
        len(ligand_atoms), len(CAVITY_INTERACTION_TYPES), dtype=torch.float32
    )
    for atom_index, atom in enumerate(ligand_atoms):
        values = {
            "ligand_hbond_donor": atom.is_hbond_donor,
            "ligand_hbond_acceptor": atom.is_hbond_acceptor,
            "hydrophobic": atom.is_hydrophobic,
            "pi_stacking": atom.is_aromatic,
            "ligand_cation": atom.formal_charge > 0,
            "ligand_anion": atom.formal_charge < 0,
            "cation_pi_ligand_cation": atom.formal_charge > 0,
            "cation_pi_ligand_aromatic": atom.is_aromatic,
            "metal_coordination": (
                atom.element.upper() in {"N", "O", "S", "P"}
                and (atom.is_hbond_donor or atom.is_hbond_acceptor)
            ),
            "halogen_bond_donor": atom.is_halogen,
        }
        for role, is_present in values.items():
            features[atom_index, CAVITY_INTERACTION_TYPES.index(role)] = float(
                is_present
            )
    return features


def build_query_family_targets(
    ligand_role_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map observed ligand-role labels to weak interaction-family labels.

    PDBbind geometry labels do not distinguish water-mediated from direct
    hydrogen bonds, so the baseline maps donor/acceptor observations to
    ``DIRECT_HBOND``. A validated Glide XP overlay can replace these labels
    with explicit families, including water bridges and penalties.
    """

    if (
        ligand_role_targets.ndim != 2
        or ligand_role_targets.shape[-1] != len(CAVITY_INTERACTION_TYPES)
    ):
        raise ValueError(
            "ligand_role_targets must have shape (Q, CAVITY_INTERACTION_TYPES)"
        )
    families = torch.zeros(
        ligand_role_targets.shape[0],
        len(InteractionFamily),
        dtype=ligand_role_targets.dtype,
        device=ligand_role_targets.device,
    )
    mapping = {
        "ligand_hbond_donor": InteractionFamily.DIRECT_HBOND,
        "ligand_hbond_acceptor": InteractionFamily.DIRECT_HBOND,
        "hydrophobic": InteractionFamily.HYDROPHOBIC_PACKING,
        "pi_stacking": InteractionFamily.PI_STACKING,
        "ligand_cation": InteractionFamily.SALT_BRIDGE,
        "ligand_anion": InteractionFamily.SALT_BRIDGE,
        "cation_pi_ligand_cation": InteractionFamily.CATION_PI,
        "cation_pi_ligand_aromatic": InteractionFamily.CATION_PI,
        "metal_coordination": InteractionFamily.METAL_COORDINATION,
        "halogen_bond_donor": InteractionFamily.HALOGEN_BOND,
    }
    family_order = list(InteractionFamily)
    for role_name, family in mapping.items():
        present = ligand_role_targets[:, CAVITY_INTERACTION_TYPES.index(role_name)] > 0
        families[present, family_order.index(family)] = 1.0
    return families, ligand_role_targets.amax(dim=-1) > 0


def build_cavity_grid(
    protein_atoms: Sequence[AtomRecord],
    ligand_atoms: Sequence[AtomRecord],
    *,
    spacing: float = 1.0,
    padding: float = 4.0,
    min_clearance: float = 0.4,
    occupancy_radius: float = 0.75,
    max_points: int = 8192,
) -> CavityGrid:
    """Create free-space queries in the union of ligand-atom neighborhoods.

    ``padding`` is the exploration radius around every ligand atom, not a
    centroid radius or permission to keep every point in the ligand bounding
    box.  This produces a shape-adaptive field for elongated ligands and avoids
    training on unrelated box corners.
    """

    if not protein_atoms or not ligand_atoms:
        raise ValueError("protein_atoms and ligand_atoms must be non-empty")
    if spacing <= 0 or padding < 0 or min_clearance < 0 or occupancy_radius <= 0:
        raise ValueError("invalid cavity-grid geometry parameters")
    if max_points < 1:
        raise ValueError("max_points must be positive")

    protein_coords = _coords(protein_atoms)
    ligand_coords = _coords(ligand_atoms)
    offset_steps = math.ceil(padding / spacing)
    offset_axis = torch.arange(
        -offset_steps, offset_steps + 1, dtype=torch.float32
    ) * spacing
    offset_mesh = torch.meshgrid(offset_axis, offset_axis, offset_axis, indexing="ij")
    offsets = torch.stack(offset_mesh, dim=-1).reshape(-1, 3)
    offsets = offsets[torch.linalg.vector_norm(offsets, dim=1) <= padding + 1e-6]
    candidate_points = ligand_coords[:, None, :] + offsets[None, :, :]
    grid_indices = torch.round(candidate_points.reshape(-1, 3) / spacing).to(torch.long)
    points = torch.unique(grid_indices, dim=0).to(torch.float32) * spacing

    ligand_point_distances = torch.cdist(points, ligand_coords)
    ligand_distances = ligand_point_distances.min(dim=1).values
    support = ligand_distances <= padding
    points = points[support]
    ligand_point_distances = ligand_point_distances[support]
    ligand_distances = ligand_distances[support]
    if points.numel() == 0:
        raise ValueError("No query points fall inside the ligand-atom exploration domain")
    bounds_min = points.min(dim=0).values
    bounds_max = points.max(dim=0).values

    radii = torch.tensor(
        [VDW_RADII.get(atom.element.upper(), 1.70) for atom in protein_atoms],
        dtype=torch.float32,
    )
    surface_distances = torch.cdist(points, protein_coords) - radii.unsqueeze(0)
    free_radius = surface_distances.min(dim=1).values
    keep = free_radius >= min_clearance
    points = points[keep]
    free_radius = free_radius[keep]
    ligand_point_distances = ligand_point_distances[keep]
    ligand_distances = ligand_distances[keep]
    if points.numel() == 0:
        raise ValueError("No free cavity points remain after protein-volume exclusion")

    native_occupancy = torch.exp(
        -0.5 * (ligand_distances / float(occupancy_radius)).square()
    )
    boundary_tolerance = spacing * 0.51
    boundary_mask = ligand_distances >= max(0.0, padding - boundary_tolerance)
    if points.shape[0] > max_points:
        # Preserve native-ligand support, entrance boundary and unoccupied
        # exploration space before deterministically filling the remaining
        # budget.  This avoids a nearest-point-only crop when max_points binds.
        native_seeds = ligand_point_distances.argmin(dim=0)
        boundary_indices = torch.nonzero(boundary_mask).flatten()
        occupied_indices = torch.nonzero(native_occupancy >= 0.25).flatten()
        exploration_indices = torch.argsort(ligand_distances, descending=True)

        selected: list[int] = []
        seen: set[int] = set()

        def add(indices: torch.Tensor, budget: int) -> None:
            if budget <= 0 or indices.numel() == 0:
                return
            if indices.numel() > budget:
                positions = torch.linspace(
                    0, indices.numel() - 1, steps=budget, dtype=torch.float32
                ).round().to(torch.long)
                indices = indices[positions]
            for index in indices.tolist():
                if index not in seen and len(selected) < max_points:
                    seen.add(index)
                    selected.append(index)

        add(native_seeds, min(max_points, native_seeds.numel()))
        quarter = max(1, max_points // 4)
        add(boundary_indices, quarter)
        add(occupied_indices, quarter)
        add(exploration_indices, quarter)
        add(torch.arange(points.shape[0]), points.shape[0])
        order = torch.tensor(selected, dtype=torch.long)
        points = points[order]
        free_radius = free_radius[order]
        native_occupancy = native_occupancy[order]
        boundary_mask = boundary_mask[order]
    return CavityGrid(
        points=points,
        free_radius=free_radius,
        native_occupancy=native_occupancy,
        boundary_mask=boundary_mask,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        spacing=float(spacing),
    )


def compute_widest_path(
    points: torch.Tensor,
    clearance: torch.Tensor,
    *,
    start_index: int,
    boundary_mask: torch.Tensor,
    neighbor_radius: float,
) -> AccessPath:
    """Find the boundary path whose minimum clearance is maximal."""

    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("points must have shape (N, 3)")
    count = points.shape[0]
    if clearance.shape != (count,) or boundary_mask.shape != (count,):
        raise ValueError("clearance and boundary_mask must have shape (N,)")
    if not 0 <= start_index < count:
        raise IndexError("start_index is outside the point set")
    if neighbor_radius <= 0:
        raise ValueError("neighbor_radius must be positive")

    cell_size = float(neighbor_radius)
    cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for index, point in enumerate(points.tolist()):
        cell = tuple(math.floor(value / cell_size) for value in point)
        cells[cell].append(index)

    best = [-math.inf] * count
    parent = [-1] * count
    best[start_index] = float(clearance[start_index])
    queue: list[tuple[float, int]] = [(-best[start_index], start_index)]
    target = -1
    offsets = tuple(itertools.product((-1, 0, 1), repeat=3))
    while queue:
        negative_width, current = heapq.heappop(queue)
        width = -negative_width
        if width < best[current]:
            continue
        if current != start_index and bool(boundary_mask[current]):
            target = current
            break
        point = points[current]
        cell = tuple(math.floor(float(value) / cell_size) for value in point)
        for offset in offsets:
            adjacent_cell = tuple(cell[axis] + offset[axis] for axis in range(3))
            for neighbor in cells.get(adjacent_cell, ()):
                if neighbor == current:
                    continue
                if float(torch.linalg.vector_norm(points[neighbor] - point)) > neighbor_radius:
                    continue
                candidate = min(width, float(clearance[neighbor]))
                if candidate > best[neighbor]:
                    best[neighbor] = candidate
                    parent[neighbor] = current
                    heapq.heappush(queue, (-candidate, neighbor))
    if target < 0:
        raise ValueError("No connected path reaches the cavity boundary")

    path_indices: list[int] = []
    cursor = target
    while cursor >= 0:
        path_indices.append(cursor)
        if cursor == start_index:
            break
        cursor = parent[cursor]
    path_indices.reverse()
    index_tensor = torch.tensor(path_indices, dtype=torch.long)
    profile = clearance[index_tensor]
    local_bottleneck = int(torch.argmin(profile).item())
    return AccessPath(
        indices=index_tensor,
        points=points[index_tensor],
        clearance_profile=profile,
        bottleneck_radius=float(profile[local_bottleneck].item()),
        bottleneck_index=path_indices[local_bottleneck],
    )


def growth_side_mask(
    points: torch.Tensor,
    *,
    attachment_point: torch.Tensor,
    growth_vector: torch.Tensor,
    minimum_projection: float = 0.0,
) -> torch.Tensor:
    """Keep points on or ahead of a fragment's attachment-plane direction."""

    vector = growth_vector.to(dtype=points.dtype, device=points.device)
    norm = torch.linalg.vector_norm(vector)
    if float(norm) <= 1e-8:
        raise ValueError("growth_vector must be non-zero")
    direction = vector / norm
    origin = attachment_point.to(dtype=points.dtype, device=points.device)
    projection = (points - origin) @ direction
    return projection >= minimum_projection


def build_cavity_targets(
    points: torch.Tensor,
    ligand_atoms: Sequence[AtomRecord],
    *,
    interaction_pairs: Sequence[Mapping[str, object]] = (),
    label_radius: float = 1.0,
) -> torch.Tensor:
    """Map observed native-complex interactions onto nearby cavity points."""

    if label_radius <= 0:
        raise ValueError("label_radius must be positive")
    targets = torch.zeros(
        points.shape[0], len(CAVITY_INTERACTION_TYPES), dtype=torch.float32
    )
    if not ligand_atoms or points.shape[0] == 0:
        return targets
    ligand_coords = _coords(ligand_atoms).to(points.device)
    distances = torch.cdist(points, ligand_coords)
    interactions_by_ligand: dict[int, set[str]] = defaultdict(set)
    for pair in interaction_pairs:
        interactions_by_ligand[int(pair["ligand_atom_index"])].add(
            str(pair["interaction_type"])
        )
    for ligand_index, atom in enumerate(ligand_atoms):
        nearby = distances[:, ligand_index] <= label_radius
        if not torch.any(nearby):
            continue
        roles: list[str] = []
        observed = interactions_by_ligand.get(ligand_index, set())
        if "hbond_acceptor" in observed and atom.is_hbond_donor:
            roles.append("ligand_hbond_donor")
        if "hbond_donor" in observed and atom.is_hbond_acceptor:
            roles.append("ligand_hbond_acceptor")
        if "hydrophobic" in observed:
            roles.append("hydrophobic")
        if "pi_stacking" in observed:
            roles.append("pi_stacking")
        if "ionic" in observed and atom.formal_charge > 0:
            roles.append("ligand_cation")
        elif "ionic" in observed and atom.formal_charge < 0:
            roles.append("ligand_anion")
        if "cation_pi" in observed:
            if atom.formal_charge > 0:
                roles.append("cation_pi_ligand_cation")
            if atom.is_aromatic:
                roles.append("cation_pi_ligand_aromatic")
        if "metal_or_halogen" in observed:
            if atom.is_halogen:
                roles.append("halogen_bond_donor")
            elif atom.element.upper() in {"N", "O", "S", "P"}:
                roles.append("metal_coordination")
        for role in roles:
            targets[nearby, CAVITY_INTERACTION_TYPES.index(role)] = 1.0
    return targets
