"""Glide XP v1 package contract tests."""

from __future__ import annotations

import pytest

from molego.data.glide_xp import (
    GLIDE_XP_SCHEMA_VERSION,
    GlideXPContractError,
    GlideXPPackage,
    InteractionFamily,
    PoseMode,
    required_table_columns,
)
from scripts.export_glide_xp import build_schema_document


def _package_records() -> tuple[dict, dict[str, list[dict]]]:
    manifest = {
        "schema_version": GLIDE_XP_SCHEMA_VERSION,
        "dataset_id": "pdbbind-xp-pilot",
        "source_dataset": "PDBbind",
        "schrodinger_version": "2026-2",
        "glide_version": "2026-2",
        "force_field": "OPLS4",
        "protein_preparation_protocol_id": "prep-protein-v1",
        "ligand_preparation_protocol_id": "ligprep-v1",
        "interaction_detector_protocol_id": "glide-viz-plus-sea-v1",
        "xp_protocol_id": "xp-native-plus-top5-v1",
        "top_k_redocked_poses": 5,
        "frame_semantics": "receptor_conformation",
        "coordinate_units": "angstrom",
        "time_units": "ps",
        "direction_convention": "SITE_TO_SUPPORTING_PROTEIN",
        "delta_gscore_semantics": "CHILD_MINUS_PARENT",
        "local_utility_semantics": "NEGATIVE_LOCAL_SCORE_ATTRIBUTION",
    }
    tables = {
        "complexes": [{
            "complex_id": "pdbbind:1abc",
            "pdb_id": "1abc",
            "split": "train",
        }],
        "receptor_frames": [{
            "receptor_frame_id": "pdbbind:1abc:crystal",
            "complex_id": "pdbbind:1abc",
            "frame_source": "CRYSTAL",
            "trajectory_id": None,
            "frame_index": None,
            "time_ps": None,
            "receptor_path": "raw/1abc/receptor_prepared.maegz",
            "receptor_sha256": "a" * 64,
        }],
        "receptor_atoms": [{
            "receptor_frame_id": "pdbbind:1abc:crystal",
            "protein_atom_key": "A:ASP:42::OD1",
            "mae_atom_index": 101,
            "chain_id": "A",
            "residue_name": "ASP",
            "residue_number": 42,
            "insertion_code": "",
            "atom_name": "OD1",
            "element": "O",
            "formal_charge": -1,
            "is_hbond_donor": False,
            "is_hbond_acceptor": True,
            "is_aromatic": False,
            "is_hydrophobic": False,
            "is_metal": False,
            "x": 2.8,
            "y": 0.0,
            "z": 0.0,
        }],
        "ligand_states": [{
            "ligand_state_id": "pdbbind:1abc:lig:state0",
            "complex_id": "pdbbind:1abc",
            "parent_ligand_id": "pdbbind:1abc:lig",
            "atom_mapped_smiles": "[NH2:1]C",
            "formal_charge": 0,
            "prep_state": "NATIVE_PREPARED",
        }],
        "poses": [
            {
                "pose_id": "pdbbind:1abc:crystal:native",
                "receptor_frame_id": "pdbbind:1abc:crystal",
                "ligand_state_id": "pdbbind:1abc:lig:state0",
                "pose_mode": PoseMode.NATIVE_SCORE_IN_PLACE.value,
                "pose_rank": 0,
                "gscore": -7.0,
                "emodel": -40.0,
                "native_rmsd_A": 0.0,
                "scoring_status": "SUCCESS",
                "error_message": None,
                "raw_pose_path": "raw/1abc/native_score_in_place_pv.maegz",
            },
            {
                "pose_id": "pdbbind:1abc:crystal:xp:1",
                "receptor_frame_id": "pdbbind:1abc:crystal",
                "ligand_state_id": "pdbbind:1abc:lig:state0",
                "pose_mode": PoseMode.XP_REDOCK.value,
                "pose_rank": 1,
                "gscore": -6.5,
                "emodel": -35.0,
                "native_rmsd_A": 1.2,
                "scoring_status": "SUCCESS",
                "error_message": None,
                "raw_pose_path": "raw/1abc/xp_redock_top5_pv.maegz",
            },
        ],
        "ligand_atoms": [
            {
                "pose_id": pose_id,
                "ligand_atom_key": "map:1",
                "atom_map": 1,
                "mae_atom_index": 1,
                "element": "N",
                "formal_charge": 0,
                "is_hbond_donor": True,
                "is_hbond_acceptor": False,
                "is_aromatic": False,
                "is_hydrophobic": False,
                "is_halogen": False,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
            }
            for pose_id in (
                "pdbbind:1abc:crystal:native",
                "pdbbind:1abc:crystal:xp:1",
            )
        ],
        "xp_terms": [
            {
                "xp_term_id": "term:1",
                "pose_id": "pdbbind:1abc:crystal:native",
                "term_name": "ecoul",
                "value": -3.0,
                "units": "GLIDE_SCORE",
                "scope": "POSE",
                "kind": "SCORE_TERM",
                "is_additive_to_gscore": True,
                "ligand_atom_keys": [],
                "protein_atom_keys": [],
            },
            {
                "xp_term_id": "term:2",
                "pose_id": "pdbbind:1abc:crystal:native",
                "term_name": "hscore",
                "value": -4.0,
                "units": "GLIDE_SCORE",
                "scope": "POSE",
                "kind": "SCORE_TERM",
                "is_additive_to_gscore": True,
                "ligand_atom_keys": [],
                "protein_atom_keys": [],
            },
            {
                "xp_term_id": "term:3",
                "pose_id": "pdbbind:1abc:crystal:xp:1",
                "term_name": "ecoul",
                "value": -2.5,
                "units": "GLIDE_SCORE",
                "scope": "POSE",
                "kind": "SCORE_TERM",
                "is_additive_to_gscore": True,
                "ligand_atom_keys": [],
                "protein_atom_keys": [],
            },
            {
                "xp_term_id": "term:4",
                "pose_id": "pdbbind:1abc:crystal:xp:1",
                "term_name": "hscore",
                "value": -4.0,
                "units": "GLIDE_SCORE",
                "scope": "POSE",
                "kind": "SCORE_TERM",
                "is_additive_to_gscore": True,
                "ligand_atom_keys": [],
                "protein_atom_keys": [],
            },
        ],
        "interaction_events": [{
            "event_id": "event:1",
            "pose_id": "pdbbind:1abc:crystal:native",
            "interaction_family": InteractionFamily.DIRECT_HBOND.value,
            "subtype": "PROTEIN_ACCEPTOR_LIGAND_DONOR",
            "favorability": "FAVORABLE",
            "protein_atom_keys": ["A:ASP:42::OD1"],
            "ligand_atom_keys": ["map:1"],
            "mediator_atom_keys": [],
            "protein_residue_id": "A:ASP42",
            "protein_role": "HBOND_ACCEPTOR",
            "required_ligand_role": "HBOND_DONOR",
            "site_xyz": [0.0, 0.0, 0.0],
            "direction_xyz": [1.0, 0.0, 0.0],
            "distance_A": 2.8,
            "donor_angle_deg": 165.0,
            "acceptor_angle_deg": 120.0,
            "centroid_distance_A": None,
            "plane_angle_deg": None,
            "lateral_offset_A": None,
            "is_observed": True,
            "detector": "GLIDE_XP",
            "confidence": 0.9,
            "xp_term_refs": ["term:2"],
            "attribution_value": -1.2,
            "attribution_source": "XP_DESCRIPTOR",
            "attribution_scope": "LIGAND_ATOM",
            "attribution_units": "GLIDE_SCORE",
            "quality_flags": [],
        }],
    }
    return manifest, tables


def test_contract_exposes_required_normalized_tables_and_columns() -> None:
    columns = required_table_columns()

    assert "poses" in columns
    assert "pose_mode" in columns["poses"]
    assert "interaction_events" in columns
    assert "required_ligand_role" in columns["interaction_events"]
    assert "fragment_actions" in columns
    assert "frame_interaction_counts" in columns


def test_export_entry_exposes_machine_readable_contract() -> None:
    document = build_schema_document()

    assert document["schema_version"] == GLIDE_XP_SCHEMA_VERSION
    assert document["pose_policy"] == {
        "native": PoseMode.NATIVE_SCORE_IN_PLACE.value,
        "trajectory": PoseMode.TRAJECTORY_SCORE_IN_PLACE.value,
        "redocked": PoseMode.XP_REDOCK.value,
        "default_top_k": 5,
    }
    assert document["tables"]["xp_terms"]["required"]
    assert not document["tables"]["fragment_actions"]["required"]


def test_package_validates_stable_ids_additive_terms_and_frame_semantics() -> None:
    manifest, tables = _package_records()

    package = GlideXPPackage.from_records(manifest, tables)
    report = package.validate()

    assert report.is_valid
    assert report.pose_count == 2
    assert report.interaction_event_count == 1


def test_package_rejects_additive_terms_that_do_not_reproduce_gscore() -> None:
    manifest, tables = _package_records()
    tables["xp_terms"][1]["value"] = -2.0

    with pytest.raises(GlideXPContractError, match="additive XP terms"):
        GlideXPPackage.from_records(manifest, tables).validate()


def test_package_rejects_dangling_atom_reference() -> None:
    manifest, tables = _package_records()
    tables["interaction_events"][0]["protein_atom_keys"] = ["A:ASP:42::OD2"]

    with pytest.raises(GlideXPContractError, match="protein_atom_keys"):
        GlideXPPackage.from_records(manifest, tables).validate()


def test_package_rejects_pose_score_masquerading_as_pair_attribution() -> None:
    manifest, tables = _package_records()
    event = tables["interaction_events"][0]
    event["attribution_source"] = "GLIDE_GSCORE"
    event["attribution_scope"] = "PAIR"

    with pytest.raises(GlideXPContractError, match="pose-level GScore"):
        GlideXPPackage.from_records(manifest, tables).validate()


def test_package_rejects_zero_hbond_distance_instead_of_missing_value() -> None:
    manifest, tables = _package_records()
    tables["interaction_events"][0]["distance_A"] = 0.0

    with pytest.raises(GlideXPContractError, match="distance_A"):
        GlideXPPackage.from_records(manifest, tables).validate()


def test_package_rejects_cross_pose_term_references() -> None:
    manifest, tables = _package_records()
    tables["interaction_events"][0]["xp_term_refs"] = ["term:3"]

    with pytest.raises(GlideXPContractError, match="different pose"):
        GlideXPPackage.from_records(manifest, tables).validate()


def test_optional_opportunities_and_fragment_actions_keep_referential_integrity() -> None:
    manifest, tables = _package_records()
    tables["opportunity_candidates"] = [{
        "opportunity_id": "opp:1",
        "pose_id": "pdbbind:1abc:crystal:native",
        "interaction_family": InteractionFamily.DIRECT_HBOND.value,
        "required_ligand_role": "HBOND_DONOR",
        "site_xyz": [0.0, 0.0, 0.0],
        "direction_xyz": [1.0, 0.0, 0.0],
        "candidate_status": "SATISFIED",
        "supporting_protein_atom_keys": ["A:ASP:42::OD1"],
        "free_radius_A": 1.5,
        "path_bottleneck_radius_A": 1.2,
        "confidence": 0.8,
        "quality_flags": [],
    }]
    tables["fragment_actions"] = [{
        "action_id": "action:1",
        "parent_pose_id": "pdbbind:1abc:crystal:native",
        "child_pose_id": "pdbbind:1abc:crystal:xp:1",
        "operation": "ATTACH_FRAGMENT",
        "fragment_id": "frag:amine",
        "parent_atom_map": 1,
        "fragment_atom_map": 2,
        "bond_type": 1,
        "target_opportunity_ids": ["opp:1"],
        "formed_event_ids": [],
        "preserved_event_pairs": [],
        "lost_event_ids": [],
        "delta_gscore": 0.5,
        "chemical_valid": True,
        "geometric_valid": True,
        "rejection_codes": [],
        "label_rank": 1,
    }]

    report = GlideXPPackage.from_records(manifest, tables).validate()

    assert report.fragment_action_count == 1
    tables["fragment_actions"][0]["target_opportunity_ids"] = ["opp:missing"]
    with pytest.raises(GlideXPContractError, match="target_opportunity_ids"):
        GlideXPPackage.from_records(manifest, tables).validate()
