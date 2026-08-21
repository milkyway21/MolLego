from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import AllChem

from molego.constructor.action_executor import snapshot_from_mol
from molego.design.allai_metrics import (
    _extract_lilly_demerits,
    LillyRulesRunner,
    chemistry_report,
    compute_sa_scores,
    lipinski_report,
)


def _positioned(smiles: str):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()
    coords = tuple(
        tuple(float(value) for value in conf.GetAtomPosition(index))
        for index in range(mol.GetNumAtoms())
    )
    return mol, snapshot_from_mol(mol, coordinates=coords)


def test_sa_and_lipinski_are_explicitly_oriented():
    mol = Chem.MolFromSmiles("CCO")

    raw, normalized = compute_sa_scores(mol)
    lipinski = lipinski_report(mol)

    assert 1.0 <= raw <= 10.0
    assert normalized == (10.0 - raw) / 9.0
    assert set(lipinski["rules"]) == {
        "mw_le_500", "logp_le_5", "hbd_le_5", "hba_le_10"
    }


def test_chemistry_report_flags_exact_reference_copy_without_threshold():
    reference, snapshot = _positioned("CCO")

    report = chemistry_report(
        snapshot,
        reference_mol=reference,
        lilly_runner=LillyRulesRunner(executable="/definitely/missing/iwdemerit"),
    )

    assert report["reference"]["exact_canonical_copy"]
    assert report["reference"]["morgan_r2_2048_tanimoto"] == 1.0
    assert report["reference"]["similarity_policy"] == "report_only_no_threshold"
    assert report["lilly"]["status"] == "FAILED"
    assert "alert_count" in report["pains"]


def test_lilly_output_parser_reads_official_d_parenthesis_notation():
    assert _extract_lilly_demerits([
        "CC molecule : D(65) ester:C5",
        "Demerit total 20",
    ]) == [65.0, 20.0]
