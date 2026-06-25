"""T-1: FragmentToken and ChemicalAction tests."""

import pytest
import torch
from molego.core.fragment_token import FragmentToken, ChemicalAction


class TestChemicalAction:
    def test_action_count(self):
        assert len(ChemicalAction) == 14

    def test_all_actions_have_values(self):
        for action in ChemicalAction:
            assert isinstance(action.value, str)
            assert len(action.value) > 0

    def test_terminate_exists(self):
        assert ChemicalAction.TERMINATE.value == "terminate"

    def test_action_is_string_enum(self):
        assert ChemicalAction.ADD_DONOR == "add_donor"
        assert str(ChemicalAction.ADD_DONOR) == "ChemicalAction.ADD_DONOR"


class TestFragmentToken:
    def test_default_token(self):
        token = FragmentToken()
        assert token.token_id == 0
        assert token.name == ""
        assert token.num_atoms == 0

    def test_bond_length_lookup(self):
        token = FragmentToken()
        token.atom_topology = [6, 6, 8]
        # C-C single bond
        length = token.get_bond_length_for_attachment(0, 6, 1)
        assert 1.4 < length < 1.6
        # C-O single bond
        length = token.get_bond_length_for_attachment(0, 8, 1)
        assert 1.3 < length < 1.5

    def test_bond_length_symmetric(self):
        token = FragmentToken()
        token.atom_topology = [6, 7]
        l1 = token.get_bond_length_for_attachment(0, 7, 1)
        l2 = token.get_bond_length_for_attachment(1, 6, 1)
        assert abs(l1 - l2) < 0.01

    def test_bond_length_default(self):
        token = FragmentToken()
        token.atom_topology = [6]
        # Unknown bond type
        length = token.get_bond_length_for_attachment(0, 99, 1)
        assert length == 1.5

    def test_to_dict(self):
        token = FragmentToken(token_id=5, name="benzene", smiles="c1ccccc1")
        token.chemical_action_type = ChemicalAction.ADD_AROMATIC
        d = token.to_dict()
        assert d["token_id"] == 5
        assert d["name"] == "benzene"
        assert d["chemical_action_type"] == "add_aromatic"

    def test_generate_3d_conformer(self):
        try:
            from rdkit import Chem
        except ImportError:
            pytest.skip("RDKit not available")

        token = FragmentToken(smiles="CCO")
        success = token.generate_3d_conformer()
        assert success
        assert len(token.atom_topology) == 3  # C, C, O
        assert token.conformer_coords is not None
        assert token.conformer_coords.shape[0] == 3
        assert token.conformer_coords.shape[1] == 3
        assert len(token.bond_topology) == 3

    def test_is_h_bond_fragment(self):
        token = FragmentToken(h_bond_type="donor")
        assert token.is_h_bond_fragment
        token2 = FragmentToken(h_bond_type="none")
        assert not token2.is_h_bond_fragment
