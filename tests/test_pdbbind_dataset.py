"""Tests for native-complex PDBbind loading and collation."""

from __future__ import annotations

import pytest
import torch

from molego.data.pdbbind_dataset import (
    OversizedPocketError,
    PDBbindDataset,
    build_stage1_sample,
    collate_variable_length,
    select_pocket2mol_residues,
)
from molego.data.interaction_annotations import AtomRecord, NUM_INTERACTION_TYPES


def _write_fixture_complex(root, pdb_id: str = "1abc", include_ligand: bool = True):
    index_dir = root / "index"
    complex_dir = root / pdb_id
    index_dir.mkdir(parents=True)
    complex_dir.mkdir(parents=True)
    (index_dir / "INDEX_refined_set.2020").write_text(
        f"{pdb_id} 1.0 0.0 0.0\n", encoding="ascii"
    )
    (complex_dir / f"{pdb_id}_protein.pdb").write_text(
        "".join(
            [
                "ATOM      1  NZ  LYS A  10       0.000   0.000   0.000  1.00 20.00           N  \n",
                "ATOM      2  OE1 GLU A  20       3.000   0.000   0.000  1.00 20.00           O  \n",
                "ATOM      3  CB  LEU A  30       4.000   0.000   0.000  1.00 20.00           C  \n",
            ]
        ),
        encoding="ascii",
    )
    if include_ligand:
        (complex_dir / f"{pdb_id}_ligand.sdf").write_text(
            """fixture
  MolLego  3D

  2  1  0  0  0  0            999 V2000
    1.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    4.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
""",
            encoding="ascii",
        )


def test_pdbbind_dataset_emits_native_interaction_contract(tmp_path) -> None:
    _write_fixture_complex(tmp_path)

    dataset = PDBbindDataset(tmp_path, max_atoms=32)
    sample = dataset[0]

    assert sample["sample_id"] == "1abc"
    assert dataset.index_statistics["raw_entries"] == 1
    assert dataset.index_statistics["filtered_entries"] == 0
    assert sample["coords"].shape[1] == 3
    assert sample["features"].shape[1] == 6
    assert sample["interaction_type_labels"].shape[1] == NUM_INTERACTION_TYPES
    assert sample["hotspot_labels"].dtype == torch.float32
    assert sample["residue_indices"].shape[0] == sample["coords"].shape[0]
    assert sample["residue_metadata"]
    assert sample["interaction_pairs"]
    assert sample["query_coords"].shape[1] == 3
    assert sample["query_features"].shape[1] == 1
    assert sample["query_occupancy_labels"].shape[0] == sample["query_coords"].shape[0]
    assert sample["query_interaction_labels"].shape[0] == sample["query_coords"].shape[0]
    assert sample["ligand_features"].shape == (2, 10)

    batch = collate_variable_length([sample, sample])
    assert batch["mask"].all()
    assert batch["interaction_type_labels"].shape[-1] == NUM_INTERACTION_TYPES
    assert batch["residue_indices"].shape[:2] == batch["mask"].shape
    assert batch["query_mask"].all()
    assert batch["query_coords"].shape[:2] == batch["query_mask"].shape
    assert batch["ligand_coords"].shape == (2, 2, 3)
    assert batch["ligand_features"].shape == (2, 2, 10)
    assert batch["ligand_mask"].all()
    assert batch["ligand_feature_available"].tolist() == [True, True]

    legacy = dict(sample)
    legacy.pop("ligand_features")
    legacy_batch = collate_variable_length([legacy])
    assert legacy_batch["ligand_feature_available"].tolist() == [False]


def test_pdbbind_dataset_rejects_missing_native_ligand(tmp_path) -> None:
    _write_fixture_complex(tmp_path, include_ligand=False)
    dataset = PDBbindDataset(tmp_path)

    with pytest.raises(FileNotFoundError, match="Native ligand file not found"):
        _ = dataset[0]


def test_pdbbind_dataset_rejects_invalid_geometry_limits(tmp_path) -> None:
    with pytest.raises(ValueError, match="max_atoms must be positive"):
        PDBbindDataset(tmp_path, max_atoms=0)

    with pytest.raises(ValueError, match="cutoff must be positive"):
        PDBbindDataset(tmp_path, cutoff=0.0)


def test_build_stage1_sample_supports_direct_reference_complex_analysis(tmp_path) -> None:
    _write_fixture_complex(tmp_path)

    sample = build_stage1_sample(
        tmp_path / "1abc" / "1abc_protein.pdb",
        tmp_path / "1abc" / "1abc_ligand.sdf",
        sample_id="target",
        max_atoms=32,
        max_query_points=64,
    )

    assert sample["sample_id"] == "target"
    assert sample["query_coords"].shape[0] <= 64
    assert sample["ligand_coords"].shape == (2, 3)


def test_pdbbind_dataset_discovers_current_pdbbind_nested_layout(tmp_path) -> None:
    """The released archives add P-L/P-L and index/index directory layers."""

    release_root = tmp_path / "P-L" / "P-L" / "1981-2000"
    _write_fixture_complex(release_root, pdb_id="1abc")
    generated_index = release_root / "index" / "INDEX_refined_set.2020"
    nested_index = tmp_path / "index" / "index" / "INDEX_general_PL.2020R1.lst"
    nested_index.parent.mkdir(parents=True)
    nested_index.write_text(generated_index.read_text(encoding="ascii"), encoding="ascii")
    generated_index.unlink()

    dataset = PDBbindDataset(tmp_path, max_atoms=32)

    assert len(dataset) == 1
    assert dataset[0]["sample_id"] == "1abc"
    assert dataset.complex_directories["1abc"].name == "1abc"


def test_pdbbind_dataset_rejects_duplicate_complex_directories(tmp_path) -> None:
    """Ambiguous duplicate PDB IDs must not silently select an arbitrary pose."""

    _write_fixture_complex(tmp_path / "release_a", pdb_id="1abc")
    duplicate = tmp_path / "release_b" / "1abc"
    duplicate.mkdir(parents=True)
    (duplicate / "1abc_protein.pdb").write_text("", encoding="ascii")

    with pytest.raises(ValueError, match="Duplicate complex directories"):
        PDBbindDataset(tmp_path / "release_a", index_file=None)._build_complex_index(
            search_root=tmp_path
        )


def test_pdbbind_dataset_excludes_flagged_covalent_and_incomplete_entries(tmp_path) -> None:
    index_path = tmp_path / "INDEX_general_PL.2020R1.lst"
    index_path.write_text(
        "1abc 2.0 2000 Kd=1nM // usable\n"
        "2abc 2.0 2000 Kd=1nM // covalent complex\n"
        "3abc 2.0 2000 Kd=1nM // incomplete ligand structure\n",
        encoding="ascii",
    )

    assert PDBbindDataset._load_index(index_path) == ["1abc"]
    statistics = PDBbindDataset._index_statistics(index_path)
    assert statistics["raw_entries"] == 3
    assert statistics["covalent_entries"] == 1
    assert statistics["incomplete_ligand_entries"] == 1
    assert statistics["filtered_entries"] == 2


def test_pocket2mol_selection_keeps_complete_residues() -> None:
    protein = [
        AtomRecord(
            coordinate=(9.5, 0.0, 0.0),
            element="C",
            atom_name="CA",
            residue_name="ALA",
            chain_id="A",
            residue_number=10,
        ),
        AtomRecord(
            coordinate=(14.0, 0.0, 0.0),
            element="C",
            atom_name="CB",
            residue_name="ALA",
            chain_id="A",
            residue_number=10,
        ),
        AtomRecord(
            coordinate=(10.1, 0.0, 0.0),
            element="C",
            atom_name="CA",
            residue_name="GLY",
            chain_id="A",
            residue_number=11,
        ),
    ]
    ligand = [AtomRecord(coordinate=(0.0, 0.0, 0.0), element="C")]

    selected = select_pocket2mol_residues(protein, ligand, cutoff=10.0)

    assert [atom.atom_name for atom in selected] == ["CA", "CB"]
    assert {atom.residue_number for atom in selected} == {10}


def test_pocket2mol_selection_rejects_oversized_complete_pocket() -> None:
    protein = [
        AtomRecord(
            coordinate=(1.0, 0.0, 0.0),
            element="C",
            atom_name="CA",
            residue_name="ALA",
            chain_id="A",
            residue_number=10,
        ),
        AtomRecord(
            coordinate=(12.0, 0.0, 0.0),
            element="C",
            atom_name="CB",
            residue_name="ALA",
            chain_id="A",
            residue_number=10,
        ),
    ]
    ligand = [AtomRecord(coordinate=(0.0, 0.0, 0.0), element="C")]

    with pytest.raises(OversizedPocketError, match="2 atoms exceeds safety limit 1"):
        select_pocket2mol_residues(
            protein,
            ligand,
            cutoff=10.0,
            max_atoms=1,
        )
