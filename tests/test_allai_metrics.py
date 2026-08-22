from __future__ import annotations

from dataclasses import replace

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from molego.affinity.meeko_prep import molecule_from_snapshot
from molego.constructor.action_executor import snapshot_from_mol
from molego.design.allai_metrics import (
    AllAITerminalGateConfig,
    _extract_lilly_demerits,
    LillyRulesRunner,
    chemistry_report,
    compute_sa_scores,
    forcefield_energy_report,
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


def test_chemistry_report_restores_atom_map_order_before_using_coordinates():
    mol, snapshot = _positioned("CC(O)F")
    branch_reordered = replace(
        snapshot,
        atom_mapped_smiles="[CH3:1][CH:2]([F:4])[OH:3]",
    )

    report = chemistry_report(
        branch_reordered,
        reference_mol=mol,
        lilly_runner=LillyRulesRunner(executable="/definitely/missing/iwdemerit"),
    )
    expected = forcefield_energy_report(molecule_from_snapshot(branch_reordered))

    assert report["structure_energy"]["energy"] == pytest.approx(
        expected["energy"], abs=1.0e-8
    )


def _terminal_candidate_report() -> dict:
    return {
        "full_structure": {"atom_numbers": [6, 6, 8]},
        "qed": 0.80,
        "sa": {"normalized_0_to_1_higher_better": 0.80},
        "fixed_pose_vina": {"score": -7.01, "reference_score": -7.0},
        "reference": {"exact_canonical_copy": False},
        "pains": {"alert_count": 0},
        "lipinski": {"violation_count": 0},
        "lilly": {"status": "SUCCESS", "demerit_total": 100},
        "residue_interactions": [
            {"geometry_score": 0.30},
            {"geometry_score": 0.22},
        ],
    }


def test_terminal_gate_accepts_vina_up_to_one_kcal_worse_with_high_composite() -> None:
    gate = terminal_gate_report(
        _terminal_candidate_report(), config=AllAITerminalGateConfig()
    )

    assert gate["eligible"] is True
    assert gate["failure_codes"] == []
    assert gate["checks"]["vina"]["operator"] == "<="
    assert gate["checks"]["vina"]["threshold"] == pytest.approx(-6.0)
    assert gate["checks"]["vina"]["delta_vs_reference"] == pytest.approx(-0.01)
    assert gate["composite_score"] >= 0.55
    assert gate["checks"]["composite_score"]["pass"] is True
    assert gate["checks"]["qed"]["operator"] == ">"
    assert gate["checks"]["sa"]["operator"] == ">"
    assert gate["checks"]["lilly_demerit"]["operator"] == "<="


@pytest.mark.parametrize(
    ("mutation", "failure_code"),
    [
        (("full_structure", "atom_numbers", []), "EMPTY_FINAL_MOLECULE"),
        (("reference", "exact_canonical_copy", True), "EXACT_REFERENCE_COPY"),
        (("fixed_pose_vina", "score", -5.99), "VINA_ABOVE_REFERENCE_TOLERANCE"),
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


def test_terminal_gate_rejects_low_composite_even_when_vina_is_within_tolerance() -> None:
    report = _terminal_candidate_report()
    report["fixed_pose_vina"]["score"] = -6.5
    report["qed"] = 0.21
    report["sa"]["normalized_0_to_1_higher_better"] = 0.21
    report["residue_interactions"] = []

    gate = terminal_gate_report(report)

    assert gate["checks"]["vina"]["pass"] is True
    assert gate["checks"]["composite_score"]["pass"] is False
    assert "COMPOSITE_SCORE_BELOW_GATE" in gate["failure_codes"]
    assert gate["eligible"] is False


def test_lilly_output_parser_reads_official_d_parenthesis_notation():
    assert _extract_lilly_demerits([
        "CC molecule : D(65) ester:C5",
        "Demerit total 20",
    ]) == [65.0, 20.0]
