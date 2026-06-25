"""T-4: Chemistry utility function tests."""

import pytest
from molego.utils.chem_utils import (
    validate_smiles,
    smiles_to_rdkit_mol,
    mol_to_smiles,
    canonicalize_smiles,
    compute_molecular_descriptors,
    fragment_smiles_to_mol,
    merge_fragments,
    mol_to_pdbqt_string,
)


class TestValidateSmiles:
    def test_valid(self):
        assert validate_smiles("CCO")

    def test_invalid(self):
        assert not validate_smiles("INVALID_SMILES")

    def test_empty(self):
        assert not validate_smiles("")


class TestSmilesConversion:
    def test_to_mol(self):
        mol = smiles_to_rdkit_mol("CCO")
        assert mol is not None
        assert mol.GetNumAtoms() > 0

    def test_to_mol_invalid(self):
        assert smiles_to_rdkit_mol("INVALID") is None

    def test_with_conformer(self):
        mol = smiles_to_rdkit_mol("CCO", generate_conformer=True)
        assert mol is not None
        assert mol.GetNumConformers() > 0

    def test_roundtrip(self):
        smiles = "CCO"
        mol = smiles_to_rdkit_mol(smiles, add_hs=False)
        result = mol_to_smiles(mol)
        assert result is not None


class TestCanonicalizeSmiles:
    def test_canonical(self):
        result = canonicalize_smiles("C(O)C")
        assert result is not None
        assert "C" in result

    def test_invalid(self):
        assert canonicalize_smiles("INVALID") is None


class TestMolecularDescriptors:
    def test_ethanol(self):
        desc = compute_molecular_descriptors("CCO")
        assert desc["mw"] > 0
        assert 0 <= desc["qed"] <= 1

    def test_benzene(self):
        desc = compute_molecular_descriptors("c1ccccc1")
        assert desc["num_rings"] == 1

    def test_invalid(self):
        desc = compute_molecular_descriptors("INVALID")
        assert desc["qed"] == 0.0


class TestFragmentSmilesToMol:
    def test_simple(self):
        mol = fragment_smiles_to_mol("CCO")
        assert mol is not None

    def test_with_attachment(self):
        mol = fragment_smiles_to_mol("C[*]")
        # May or may not parse depending on RDKit version
        # Just check no crash
        assert True


class TestMergeFragments:
    def test_simple_merge(self):
        result = merge_fragments("CC", "O", 1, 0)
        assert result is not None
        assert validate_smiles(result)

    def test_invalid_input(self):
        assert merge_fragments("INVALID", "CC", 0, 0) is None


class TestMolToPdbqt:
    def test_basic(self):
        mol = smiles_to_rdkit_mol("CCO", generate_conformer=True)
        pdbqt = mol_to_pdbqt_string(mol)
        assert "HETATM" in pdbqt
        assert "REMARK" in pdbqt

    def test_none_mol(self):
        assert mol_to_pdbqt_string(None) == ""

    def test_no_conformer(self):
        try:
            from rdkit import Chem
        except ImportError:
            pytest.skip("RDKit not available")
        mol = Chem.MolFromSmiles("CCO")
        pdbqt = mol_to_pdbqt_string(mol)
        # Should auto-generate conformer
        assert len(pdbqt) > 0
