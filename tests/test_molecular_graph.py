"""T-1: MolecularGraph tests."""

import pytest
import torch
from molego.core.molecular_graph import MolecularGraph


class TestMolecularGraphBasics:
    def test_empty_graph(self):
        g = MolecularGraph()
        assert g.num_atoms == 0
        assert g.num_bonds == 0

    def test_add_atoms(self):
        g = MolecularGraph()
        idx0 = g.add_atom(6)
        idx1 = g.add_atom(7)
        assert idx0 == 0
        assert idx1 == 1
        assert g.num_atoms == 2
        assert g.atoms[0].atomic_num == 6
        assert g.atoms[1].atomic_num == 7

    def test_add_bond(self):
        g = MolecularGraph()
        g.add_atom(6)
        g.add_atom(6)
        bi = g.add_bond(0, 1, 1)
        assert bi == 0
        assert g.num_bonds == 1
        assert g.atoms[0].degree == 1
        assert g.atoms[1].degree == 1

    def test_duplicate_bond_updates(self):
        g = MolecularGraph()
        g.add_atom(6)
        g.add_atom(6)
        g.add_bond(0, 1, 1)
        g.add_bond(0, 1, 2)  # update order
        assert g.num_bonds == 1
        assert g.bonds[0].bond_order == 2

    def test_get_bond_between(self):
        g = MolecularGraph()
        g.add_atom(6)
        g.add_atom(7)
        g.add_bond(0, 1, 1)
        bond = g.get_bond_between(0, 1)
        assert bond is not None
        assert bond.bond_order == 1
        assert g.get_bond_between(0, 2) is None

    def test_get_neighbors(self):
        g = MolecularGraph()
        g.add_atom(6)
        g.add_atom(6)
        g.add_atom(6)
        g.add_bond(0, 1)
        g.add_bond(0, 2)
        assert set(g.get_neighbors(0)) == {1, 2}
        assert g.get_neighbors(1) == [0]


class TestAddFragment:
    def test_fragment_with_bonds(self):
        g = MolecularGraph()
        mapping = g.add_fragment(
            atom_nums=[6, 6, 8],
            internal_bonds=[(0, 1, 1), (1, 2, 2)],
        )
        assert len(mapping) == 3
        assert g.num_atoms == 3
        assert g.num_bonds == 2
        assert g.atoms[mapping[0]].atomic_num == 6
        assert g.atoms[mapping[2]].atomic_num == 8


class TestClone:
    def test_clone_independence(self):
        g = MolecularGraph()
        g.add_atom(6)
        g.add_atom(7)
        g.add_bond(0, 1, 1)

        c = g.clone()
        c.add_atom(8)
        assert g.num_atoms == 2
        assert c.num_atoms == 3


class TestRdkitConversion:
    def test_to_smiles(self):
        g = MolecularGraph()
        g.add_atom(6)
        g.add_atom(6)
        g.add_bond(0, 1, 1)
        smiles = g.to_smiles()
        assert smiles is not None
        assert "C" in smiles

    def test_from_smiles(self):
        try:
            from rdkit import Chem
        except ImportError:
            pytest.skip("RDKit not available")

        g = MolecularGraph.from_smiles("CCO")
        assert g is not None
        assert g.num_atoms == 3

    def test_roundtrip_smiles(self):
        try:
            from rdkit import Chem
        except ImportError:
            pytest.skip("RDKit not available")

        g = MolecularGraph.from_smiles("c1ccccc1")
        assert g is not None
        smiles = g.to_smiles()
        assert smiles is not None


class TestEdgeIndex:
    def test_edge_index_format(self):
        g = MolecularGraph()
        g.add_atom(6)
        g.add_atom(7)
        g.add_bond(0, 1, 1)
        edge_index, edge_attr = g.to_edge_index()
        assert len(edge_index[0]) == 2  # bidirectional
        assert len(edge_attr) == 2
