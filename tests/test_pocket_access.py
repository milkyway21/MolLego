from __future__ import annotations

from molego.constructor.pocket_access import check_sidechain_ingress
from molego.constructor.structure_refiner import PocketGeometry


def _pocket(*coordinates: tuple[float, float, float]) -> PocketGeometry:
    return PocketGeometry(
        atom_numbers=tuple(6 for _ in coordinates),
        coordinates=coordinates,
    )


def test_sidechain_ingress_passes_when_outward_corridor_is_clear():
    report = check_sidechain_ingress(
        ligand_atom_numbers=(6, 6),
        ligand_coordinates=((0.0, 0.0, 0.0), (1.5, 0.0, 0.0)),
        pocket=_pocket((0.0, 4.0, 0.0)),
        parent_atom_count=1,
        attachment_atom=0,
        placement_direction=(1.0, 0.0, 0.0),
    )

    assert report.status == "PASS"
    assert report.reason_code is None
    assert report.sample_count > 0
    assert report.minimum_clearance_A is not None


def test_sidechain_ingress_rejects_blocked_outward_corridor_even_without_final_clash():
    # The final fragment is clear of the protein atom at x=-4.0, but moving
    # it outward along -x crosses that atom before leaving the pocket shell.
    report = check_sidechain_ingress(
        ligand_atom_numbers=(6, 6),
        ligand_coordinates=((0.0, 0.0, 0.0), (1.5, 0.0, 0.0)),
        pocket=_pocket((-4.0, 0.0, 0.0)),
        parent_atom_count=1,
        attachment_atom=0,
        placement_direction=(1.0, 0.0, 0.0),
    )

    assert report.status == "REJECT"
    assert report.reason_code == "SIDECHAIN_INGRESS_BLOCKED"
    assert report.blocked_at_distance_A is not None
    assert report.blocking_pocket_atom_index == 0


def test_sidechain_ingress_fails_closed_without_a_reliable_direction():
    report = check_sidechain_ingress(
        ligand_atom_numbers=(6, 6),
        ligand_coordinates=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        pocket=_pocket((0.0, 4.0, 0.0)),
        parent_atom_count=1,
        attachment_atom=0,
        placement_direction=(0.0, 0.0, 0.0),
    )

    assert report.status == "REJECT"
    assert report.reason_code == "SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE"
    assert report.sample_count == 0


def test_sidechain_ingress_fails_closed_when_pocket_is_empty():
    report = check_sidechain_ingress(
        ligand_atom_numbers=(6, 6),
        ligand_coordinates=((0.0, 0.0, 0.0), (1.5, 0.0, 0.0)),
        pocket=PocketGeometry(atom_numbers=(), coordinates=()),
        parent_atom_count=1,
        attachment_atom=0,
        placement_direction=(1.0, 0.0, 0.0),
    )

    assert report.status == "REJECT"
    assert report.reason_code == "SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE"
