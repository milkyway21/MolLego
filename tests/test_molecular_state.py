"""T-1: MolecularState tests."""

import pytest
import torch
from molego.core.molecular_state import MolecularState


class TestMolecularStateBasics:
    def test_default_state(self):
        state = MolecularState()
        assert state.step_count == 0
        assert state.is_valid
        assert state.atom_positions is None
        assert state.bond_matrix is None

    def test_clone_independence(self):
        state = MolecularState()
        state.conformational_energy = 42.0
        state.fragment_smiles.append("c1ccccc1")
        state.atom_positions = torch.randn(6, 3)

        clone = state.clone()
        assert clone.conformational_energy == 42.0
        assert clone.fragment_smiles == ["c1ccccc1"]

        # Modifying clone doesn't affect original
        clone.conformational_energy = 0.0
        assert state.conformational_energy == 42.0

    def test_clone_tensor_independence(self):
        state = MolecularState()
        state.atom_positions = torch.ones(3, 3)
        clone = state.clone()
        clone.atom_positions[0, 0] = 99.0
        assert state.atom_positions[0, 0].item() == 1.0


class TestBondMatrix:
    def test_add_bond(self):
        state = MolecularState()
        state.bond_matrix = torch.zeros(4, 4, dtype=torch.long)
        assert state.add_bond(0, 1, 1)
        assert state.bond_matrix[0, 1] == 1
        assert state.bond_matrix[1, 0] == 1

    def test_add_bond_no_matrix(self):
        state = MolecularState()
        assert not state.add_bond(0, 1)

    def test_add_bond_out_of_range(self):
        state = MolecularState()
        state.bond_matrix = torch.zeros(2, 2, dtype=torch.long)
        assert not state.add_bond(0, 5)

    def test_get_bonds(self):
        state = MolecularState()
        state.bond_matrix = torch.zeros(3, 3, dtype=torch.long)
        state.add_bond(0, 1, 1)
        state.add_bond(1, 2, 2)
        bonds = state.get_bonds()
        assert len(bonds) == 2
        assert (0, 1, 1) in bonds
        assert (1, 2, 2) in bonds


class TestAppendFragment:
    def test_append_to_empty(self):
        state = MolecularState()
        frag_pos = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        frag_types = torch.tensor([6, 7])
        frag_bonds = [(0, 1, 1)]
        att_bond = (0, 0, 1)  # dummy — no existing atoms

        state.append_fragment(frag_pos, frag_types, frag_bonds, att_bond)
        assert state.atom_positions.shape == (2, 3)
        assert state.atom_types.shape == (2,)
        assert state.bond_matrix.shape == (2, 2)

    def test_append_to_existing(self):
        state = MolecularState()
        state.atom_positions = torch.zeros(1, 3)
        state.atom_types = torch.tensor([6])
        state.bond_matrix = torch.zeros(1, 1, dtype=torch.long)

        frag_pos = torch.tensor([[1.5, 0.0, 0.0]])
        frag_types = torch.tensor([8])
        frag_bonds = []
        att_bond = (0, 0, 1)

        state.append_fragment(frag_pos, frag_types, frag_bonds, att_bond)
        assert state.atom_positions.shape == (2, 3)
        assert state.bond_matrix[0, 1] == 1


class TestAddFragment:
    def test_simple_mode(self):
        state = MolecularState()
        state.add_fragment("c1ccccc1", "add_aromatic")
        assert state.fragment_smiles == ["c1ccccc1"]
        assert state.step_count == 1

    def test_full_mode(self):
        state = MolecularState()
        state.atom_positions = torch.zeros(1, 3)
        state.atom_types = torch.tensor([6])
        state.bond_matrix = torch.zeros(1, 1, dtype=torch.long)

        frag_pos = torch.tensor([[1.5, 0.0, 0.0]])
        frag_types = torch.tensor([8])
        frag_bonds = []
        att_bond = (0, 0, 1)

        state.add_fragment(
            "O", "add_acceptor",
            fragment_positions=frag_pos,
            fragment_atom_types=frag_types,
            fragment_bonds=frag_bonds,
            attachment_bond=att_bond,
        )
        assert state.atom_positions.shape == (2, 3)
        assert state.step_count == 1


class TestCompositeScore:
    def test_invalid_state_returns_negative(self):
        state = MolecularState()
        state.is_valid = False
        assert state.compute_composite_score() == -1e9

    def test_valid_state_scoring(self):
        state = MolecularState()
        state.interaction_completion_score = 0.8
        state.qed = 0.7
        score = state.compute_composite_score()
        assert score > 0

    def test_energy_penalty(self):
        state1 = MolecularState()
        state1.conformational_energy = 10.0
        s1 = state1.compute_composite_score()

        state2 = MolecularState()
        state2.conformational_energy = 100.0
        s2 = state2.compute_composite_score()

        assert s1 > s2


class TestToDict:
    def test_basic_serialization(self):
        state = MolecularState()
        state.conformational_energy = 5.0
        state.fragment_smiles = ["CC"]
        d = state.to_dict()
        assert d["conformational_energy"] == 5.0
        assert d["fragment_smiles"] == ["CC"]

    def test_tensor_serialization(self):
        state = MolecularState()
        state.atom_positions = torch.tensor([[1.0, 2.0, 3.0]])
        d = state.to_dict()
        assert isinstance(d["atom_positions"], list)
