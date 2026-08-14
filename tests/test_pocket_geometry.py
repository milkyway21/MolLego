"""Tests for Stage 1 cavity geometry and static access constraints."""

from __future__ import annotations

import torch

from molego.core.interaction_types import InteractionFamily
from molego.data.interaction_annotations import AtomRecord
from molego.data.pocket_geometry import (
    CAVITY_INTERACTION_TYPES,
    build_cavity_grid,
    build_cavity_targets,
    build_query_family_targets,
    compute_widest_path,
    growth_side_mask,
)


def test_cavity_grid_excludes_protein_volume_and_marks_native_occupancy() -> None:
    protein = [AtomRecord(coordinate=(0.0, 0.0, 0.0), element="C")]
    ligand = [AtomRecord(coordinate=(3.0, 0.0, 0.0), element="C")]

    grid = build_cavity_grid(
        protein,
        ligand,
        spacing=1.0,
        padding=1.0,
        min_clearance=0.25,
        occupancy_radius=0.6,
    )

    assert grid.points.shape[1] == 3
    assert torch.all(grid.free_radius >= 0.25)
    assert torch.any(grid.native_occupancy > 0.5)
    assert not torch.any(torch.linalg.vector_norm(grid.points, dim=-1) < 1.7)


def test_widest_path_maximizes_the_bottleneck_clearance() -> None:
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
        ]
    )
    clearance = torch.tensor([3.0, 1.0, 3.0, 2.0, 2.0])
    boundary_mask = torch.tensor([False, False, True, False, True])

    path = compute_widest_path(
        points,
        clearance,
        start_index=0,
        boundary_mask=boundary_mask,
        neighbor_radius=1.01,
    )

    assert path.indices.tolist() == [0, 3, 4]
    assert path.bottleneck_radius == 2.0
    assert path.bottleneck_index == 3


def test_growth_side_mask_removes_points_behind_attachment_vector() -> None:
    points = torch.tensor(
        [[-2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]
    )

    mask = growth_side_mask(
        points,
        attachment_point=torch.tensor([0.0, 0.0, 0.0]),
        growth_vector=torch.tensor([1.0, 0.0, 0.0]),
    )

    assert mask.tolist() == [False, True, True]


def test_cavity_targets_describe_required_ligand_features() -> None:
    ligand = [
        AtomRecord(
            coordinate=(1.0, 0.0, 0.0),
            element="N",
            is_hbond_donor=True,
            formal_charge=1,
        )
    ]
    points = torch.tensor([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])

    targets = build_cavity_targets(
        points,
        ligand,
        interaction_pairs=(
            {"ligand_atom_index": 0, "interaction_type": "hbond_acceptor"},
            {"ligand_atom_index": 0, "interaction_type": "ionic"},
        ),
        label_radius=0.75,
    )

    assert targets.shape == (2, len(CAVITY_INTERACTION_TYPES))
    assert targets[0, CAVITY_INTERACTION_TYPES.index("ligand_hbond_donor")] == 1
    assert targets[0, CAVITY_INTERACTION_TYPES.index("ligand_cation")] == 1
    assert targets[1].sum() == 0


def test_cavity_roles_map_to_weak_interaction_family_targets() -> None:
    roles = torch.zeros(2, len(CAVITY_INTERACTION_TYPES))
    roles[0, CAVITY_INTERACTION_TYPES.index("ligand_hbond_donor")] = 1
    roles[0, CAVITY_INTERACTION_TYPES.index("cation_pi_ligand_aromatic")] = 1

    families, mask = build_query_family_targets(roles)

    assert mask.tolist() == [True, False]
    assert families[
        0, list(InteractionFamily).index(InteractionFamily.DIRECT_HBOND)
    ] == 1
    assert families[
        0, list(InteractionFamily).index(InteractionFamily.CATION_PI)
    ] == 1


def test_cavity_point_limit_preserves_an_entrance_boundary() -> None:
    protein = [AtomRecord(coordinate=(20.0, 20.0, 20.0), element="C")]
    ligand = [AtomRecord(coordinate=(0.0, 0.0, 0.0), element="C")]

    grid = build_cavity_grid(
        protein, ligand, spacing=1.0, padding=3.0, max_points=32
    )

    assert grid.points.shape[0] == 32
    assert torch.any(grid.boundary_mask)


def test_cavity_grid_uses_union_of_ligand_atom_neighborhoods() -> None:
    protein = [AtomRecord(coordinate=(30.0, 30.0, 30.0), element="C")]
    ligand = [
        AtomRecord(coordinate=(-5.0, 0.0, 0.0), element="C"),
        AtomRecord(coordinate=(5.0, 0.0, 0.0), element="C"),
    ]

    grid = build_cavity_grid(
        protein,
        ligand,
        spacing=1.0,
        padding=2.0,
        max_points=512,
    )

    ligand_coords = torch.tensor([atom.coordinate for atom in ligand])
    nearest_ligand = torch.cdist(grid.points, ligand_coords).min(dim=1).values
    assert torch.all(nearest_ligand <= 2.0 + 1e-6)
    assert torch.any(torch.linalg.vector_norm(grid.points - ligand_coords[0], dim=1) < 0.1)
    assert torch.any(torch.linalg.vector_norm(grid.points - ligand_coords[1], dim=1) < 0.1)
    assert not torch.any(torch.linalg.vector_norm(grid.points, dim=1) < 0.1)


def test_cavity_downsampling_preserves_each_native_ligand_region() -> None:
    protein = [AtomRecord(coordinate=(30.0, 30.0, 30.0), element="C")]
    ligand = [
        AtomRecord(coordinate=(-5.0, 0.0, 0.0), element="C"),
        AtomRecord(coordinate=(5.0, 0.0, 0.0), element="C"),
    ]

    grid = build_cavity_grid(
        protein,
        ligand,
        spacing=1.0,
        padding=2.0,
        max_points=2,
    )

    ligand_coords = torch.tensor([atom.coordinate for atom in ligand])
    distances = torch.cdist(grid.points, ligand_coords)
    assert grid.points.shape[0] == 2
    assert torch.all(distances.min(dim=0).values < 0.1)
