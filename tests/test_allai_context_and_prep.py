from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import AllChem

from molego.affinity.meeko_prep import (
    MeekoLigandPreparer,
    PreparationStatus,
    molecule_from_snapshot,
    receptor_contains_pocket_frame,
)
from molego.constructor.action_executor import snapshot_from_mol
from molego.design.protocol import MoleculeSnapshot
from molego.design.allai_context import (
    aggregate_interactions,
    build_allai_complex_context,
    targetdiff_protein_features,
)


def _snapshot(smiles: str):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    mol = Chem.RemoveHs(mol)
    conformer = mol.GetConformer()
    coordinates = tuple(
        (
            float(conformer.GetAtomPosition(index).x),
            float(conformer.GetAtomPosition(index).y),
            float(conformer.GetAtomPosition(index).z),
        )
        for index in range(mol.GetNumAtoms())
    )
    return snapshot_from_mol(mol, coordinates=coordinates)


def test_interactions_are_bounded_and_only_top_three_marked_strong():
    pairs = [
        {
            "protein_residue": f"A:LEU{index}",
            "interaction_type": "hydrophobic",
            "distance": 2.0 + index * 0.1,
            "confidence": 0.75,
        }
        for index in range(12)
    ]

    ranked = aggregate_interactions(pairs, limit=10)

    assert len(ranked) == 10
    assert sum(item["strong_geometric_support"] for item in ranked) == 3
    assert ranked[0]["residue_id"] == "A:LEU0"


def test_meeko_writes_ligand_pdbqt_from_fixed_snapshot(tmp_path):
    output = tmp_path / "ligand.pdbqt"

    result = MeekoLigandPreparer().prepare(_snapshot("CCO"), output)

    assert result.status == PreparationStatus.SUCCESS
    assert output.is_file()
    assert "ROOT" in output.read_text(encoding="utf-8")


def test_meeko_rebuild_preserves_branched_snapshot_atom_order_bonds_and_coordinates():
    coordinates = tuple(
        (float(index), float(index) + 0.25, float(index) - 0.5)
        for index in range(8)
    )
    snapshot = MoleculeSnapshot(
        canonical_smiles="OCc1ccccn1",
        atom_mapped_smiles=(
            "[cH:1]1[cH:2][cH:3][n:4][c:5]([CH2:7][OH:8])[cH:6]1"
        ),
        atom_numbers=(6, 6, 6, 7, 6, 6, 6, 8),
        bonds=(
            (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 4, 4),
            (4, 5, 4), (5, 0, 4), (6, 7, 1), (4, 6, 1),
        ),
        coordinates=coordinates,
    )

    rebuilt = molecule_from_snapshot(snapshot)

    assert tuple(atom.GetAtomicNum() for atom in rebuilt.GetAtoms()) == (
        snapshot.atom_numbers
    )
    rebuilt_bonds = {
        (
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
            4 if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble()),
        )
        for bond in rebuilt.GetBonds()
    }
    assert rebuilt_bonds == set(snapshot.bonds)
    conformer = rebuilt.GetConformer()
    assert tuple(
        tuple(float(value) for value in conformer.GetAtomPosition(index))
        for index in range(rebuilt.GetNumAtoms())
    ) == coordinates


def test_matching_frame_validation_uses_receptor_bounds(tmp_path):
    receptor = tmp_path / "receptor.pdbqt"
    receptor.write_text(
        "ATOM      1  C   REC A   1      -5.000  -5.000  -5.000  1.00  0.00     0.000 C\n"
        "ATOM      2  C   REC A   1       5.000   5.000   5.000  1.00  0.00     0.000 C\n",
        encoding="ascii",
    )

    assert receptor_contains_pocket_frame(receptor, ((0.0, 0.0, 0.0),))
    assert not receptor_contains_pocket_frame(receptor, ((20.0, 0.0, 0.0),))


def test_targetdiff_features_follow_27_dimension_repository_contract():
    features = targetdiff_protein_features([{
        "element": "C",
        "residue_name": "ALA",
        "atom_name": "CA",
    }])

    assert len(features) == 1
    assert len(features[0]) == 27
    assert features[0][1] == 1.0
    assert features[0][6] == 1.0
    assert features[0][-1] == 1.0


def test_allai_context_keeps_complete_residue_after_distance_selection(tmp_path):
    protein = tmp_path / "protein.pdb"
    ligand = tmp_path / "reference.sdf"
    protein.write_text(
        "ATOM      1  N   ALA A  10       0.000   0.000   0.000  1.00 20.00           N  \n"
        "ATOM      2  CB  ALA A  10      15.000   0.000   0.000  1.00 20.00           C  \n"
        "ATOM      3  CA  GLY A  20      30.000   0.000   0.000  1.00 20.00           C  \n",
        encoding="ascii",
    )
    ligand.write_text(
        """fixture
  MolLego  3D

  2  1  0  0  0  0            999 V2000
    1.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
""",
        encoding="ascii",
    )

    context = build_allai_complex_context(
        protein, ligand, pocket_id="fixture", cutoff=10.0
    )

    assert [item["residue_id"] for item in context.pocket_residues] == ["A:ALA10"]
    assert [
        atom["atom_name"] for atom in context.pocket_residues[0]["atoms"]
    ] == ["N", "CB"]
