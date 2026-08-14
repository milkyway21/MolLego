"""Tests for native-complex interaction annotation contracts."""

from __future__ import annotations

import torch
import pytest

from molego.data.interaction_annotations import (
    INTERACTION_TYPES,
    AtomRecord,
    annotate_native_interactions,
    parse_protein_pdb,
)


def test_native_pose_annotation_is_multi_label_and_tracks_pairs() -> None:
    protein_atoms = [
        AtomRecord(
            coordinate=(0.0, 0.0, 0.0),
            element="N",
            atom_name="NZ",
            residue_name="LYS",
            chain_id="A",
            residue_number=10,
            is_hbond_donor=True,
            formal_charge=1,
        ),
        AtomRecord(
            coordinate=(4.0, 0.0, 0.0),
            element="C",
            atom_name="CZ",
            residue_name="PHE",
            chain_id="A",
            residue_number=11,
            is_aromatic=True,
            is_hydrophobic=True,
        ),
    ]
    ligand_atoms = [
        AtomRecord(
            coordinate=(3.0, 0.0, 0.0),
            element="O",
            is_hbond_acceptor=True,
            formal_charge=-1,
        ),
        AtomRecord(
            coordinate=(4.5, 0.0, 0.0),
            element="C",
            is_aromatic=True,
            is_hydrophobic=True,
        ),
    ]

    result = annotate_native_interactions(protein_atoms, ligand_atoms)

    assert result.interaction_labels.shape == (2, len(INTERACTION_TYPES))
    assert result.hotspot_labels.dtype == torch.float32
    assert result.hotspot_labels.tolist() == [1.0, 1.0]
    assert result.interaction_labels[0, INTERACTION_TYPES.index("ionic")] == 1
    assert result.interaction_labels[0, INTERACTION_TYPES.index("hbond_donor")] == 1
    assert result.interaction_labels[1, INTERACTION_TYPES.index("pi_stacking")] == 1
    assert len(result.pair_records) >= 3


def test_parse_protein_pdb_preserves_residue_metadata(tmp_path) -> None:
    pdb_path = tmp_path / "protein.pdb"
    pdb_path.write_text(
        "".join(
            [
                "ATOM      1  NZ  LYS A  10      1.000   2.000   3.000  1.00 20.00           N  \n",
                "ATOM      2  O   GLU A  20      4.000   5.000   6.000  1.00 20.00           O  \n",
                "ATOM      3  H   LYS A  10      1.000   2.000   4.000  1.00 20.00           H  \n",
                "HETATM    4  O   HOH A  30      7.000   8.000   9.000  1.00 20.00           O  \n",
            ]
        ),
        encoding="ascii",
    )

    atoms = parse_protein_pdb(pdb_path)

    assert len(atoms) == 2
    assert atoms[0].chain_id == "A"
    assert atoms[0].residue_name == "LYS"
    assert atoms[0].residue_number == 10
    assert atoms[1].atom_name == "O"


def test_rdkit_parser_keeps_neutral_amine_as_hbond_acceptor(tmp_path) -> None:
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.AddHs(Chem.MolFromSmiles("CN"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=7) == 0
    ligand_path = tmp_path / "amine.sdf"
    Chem.MolToMolFile(molecule, str(ligand_path))

    from molego.data.interaction_annotations import parse_ligand_file

    atoms = parse_ligand_file(ligand_path)

    nitrogen = next(atom for atom in atoms if atom.element == "N")
    assert nitrogen.is_hbond_donor
    assert nitrogen.is_hbond_acceptor


def test_invalid_sdf_is_rejected_instead_of_using_low_quality_fallback(tmp_path) -> None:
    pytest.importorskip("rdkit")
    from molego.data.interaction_annotations import parse_ligand_file

    ligand_path = tmp_path / "invalid.sdf"
    ligand_path.write_text("not an sdf", encoding="ascii")

    with pytest.raises(ValueError, match="RDKit could not parse"):
        parse_ligand_file(ligand_path)
