from __future__ import annotations

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from molego.constructor.action_executor import snapshot_from_mol
from molego.design.allai_metrics import (
    AllAITerminalGateConfig,
    _extract_lilly_demerits,
    LillyRulesRunner,
    chemistry_report,
    compute_sa_scores,
    lipinski_report,
    terminal_gate_report,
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


def _terminal_candidate_report() -> dict:
    return {
        "full_structure": {"atom_numbers": [6, 6, 8]},
        "qed": 0.21,
        "sa": {"normalized_0_to_1_higher_better": 0.21},
        "fixed_pose_vina": {"score": -7.01, "reference_score": -7.0},
        "reference": {"exact_canonical_copy": False},
        "pains": {"alert_count": 0},
        "lipinski": {"violation_count": 0},
        "lilly": {"status": "SUCCESS", "demerit_total": 100},
    }


def test_terminal_gate_uses_strict_approved_boundaries() -> None:
    gate = terminal_gate_report(
        _terminal_candidate_report(), config=AllAITerminalGateConfig()
    )

    assert gate["eligible"] is True
    assert gate["failure_codes"] == []
    assert gate["checks"]["vina"]["operator"] == "<"
    assert gate["checks"]["qed"]["operator"] == ">"
    assert gate["checks"]["sa"]["operator"] == ">"
    assert gate["checks"]["lilly_demerit"]["operator"] == "<="


@pytest.mark.parametrize(
    ("mutation", "failure_code"),
    [
        (("full_structure", "atom_numbers", []), "EMPTY_FINAL_MOLECULE"),
        (("reference", "exact_canonical_copy", True), "EXACT_REFERENCE_COPY"),
        (("fixed_pose_vina", "score", -7.0), "VINA_NOT_BETTER_THAN_REFERENCE"),
        ((None, "qed", 0.2), "QED_BELOW_GATE"),
        (("sa", "normalized_0_to_1_higher_better", 0.2), "SA_BELOW_GATE"),
        (("pains", "alert_count", 1), "PAINS_ALERT"),
        (("lipinski", "violation_count", 1), "LIPINSKI_VIOLATION"),
        (("lilly", "status", "FAILED"), "LILLY_FAILED"),
        (("lilly", "demerit_total", 101), "LILLY_DEMERIT_EXCEEDED"),
    ],
)
def test_terminal_gate_fails_closed_with_stable_codes(mutation, failure_code) -> None:
    report = _terminal_candidate_report()
    section, key, value = mutation
    if section is None:
        report[key] = value
    else:
        report[section][key] = value

    gate = terminal_gate_report(report)

    assert gate["eligible"] is False
    assert failure_code in gate["failure_codes"]
    assert all(
        {"actual", "operator", "threshold", "pass"} <= set(check)
        for check in gate["checks"].values()
    )


def test_lilly_output_parser_reads_official_d_parenthesis_notation():
    assert _extract_lilly_demerits([
        "CC molecule : D(65) ester:C5",
        "Demerit total 20",
    ]) == [65.0, 20.0]
