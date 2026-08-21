"""Auditable chemistry and medicinal-chemistry reports for AllAI candidates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, FilterCatalog, Lipinski, QED

from .allai_context import exact_reference_copy, reference_similarity
from .protocol import MoleculeSnapshot


def _extract_lilly_demerits(lines: list[str]) -> list[float]:
    values: list[float] = []
    for line in lines:
        patterns = (
            r"\bD\((-?\d+(?:\.\d+)?)\)",
            r"(?:demerit|Demerit)[^0-9-]*(-?\d+(?:\.\d+)?)",
        )
        for pattern in patterns:
            for match in re.findall(pattern, line):
                value = float(match)
                if math.isfinite(value):
                    values.append(value)
    return values


def _mol_from_snapshot(snapshot: MoleculeSnapshot) -> Chem.Mol:
    smiles = snapshot.atom_mapped_smiles or snapshot.canonical_smiles
    if not smiles:
        raise ValueError("candidate snapshot has no SMILES")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("candidate snapshot SMILES cannot be parsed")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    if mol.GetNumAtoms() != len(snapshot.atom_numbers):
        raise ValueError("candidate snapshot atom count mismatch")
    if snapshot.coordinates:
        if len(snapshot.coordinates) != mol.GetNumAtoms():
            raise ValueError("candidate coordinate count mismatch")
        conformer = Chem.Conformer(mol.GetNumAtoms())
        for index, coord in enumerate(snapshot.coordinates):
            conformer.SetAtomPosition(index, tuple(float(value) for value in coord))
        mol.RemoveAllConformers()
        mol.AddConformer(conformer, assignId=True)
    Chem.SanitizeMol(mol)
    return mol


def compute_sa_scores(mol: Chem.Mol) -> tuple[float, float]:
    """Return the official RDKit Contrib SA score and higher-is-better mapping."""

    try:
        from rdkit.Contrib.SA_Score import sascorer
    except ImportError as exc:
        raise RuntimeError("RDKit Contrib SA_Score is unavailable") from exc
    raw = float(sascorer.calculateScore(mol))
    normalized = max(0.0, min(1.0, (10.0 - raw) / 9.0))
    return raw, normalized


def lipinski_report(mol: Chem.Mol) -> dict[str, Any]:
    values = {
        "mw": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
    }
    rules = {
        "mw_le_500": values["mw"] <= 500.0,
        "logp_le_5": values["logp"] <= 5.0,
        "hbd_le_5": values["hbd"] <= 5,
        "hba_le_10": values["hba"] <= 10,
    }
    return {
        "values": values,
        "rules": rules,
        "violation_count": sum(not passed for passed in rules.values()),
    }


def pains_report(mol: Chem.Mol) -> dict[str, Any]:
    params = FilterCatalog.FilterCatalogParams()
    for catalog in (
        FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A,
        FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B,
        FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_C,
    ):
        params.AddCatalog(catalog)
    matches = FilterCatalog.FilterCatalog(params).GetMatches(mol)
    alerts = sorted({match.GetDescription() for match in matches})
    return {"alert_count": len(alerts), "alerts": alerts, "passed": not alerts}


def forcefield_energy_report(mol: Chem.Mol) -> dict[str, Any]:
    """Report current energy and same-force-field finite-reference strain."""

    if mol.GetNumConformers() == 0:
        return {
            "status": "FAILED", "error_code": "COORDINATES_MISSING",
            "force_field": None, "energy": None, "strain": None,
        }
    work = Chem.AddHs(Chem.Mol(mol), addCoords=True)
    force_field_name: str
    if AllChem.MMFFHasAllMoleculeParams(work):
        properties = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
        current_ff = AllChem.MMFFGetMoleculeForceField(work, properties)
        force_field_name = "MMFF94s"
    else:
        current_ff = AllChem.UFFGetMoleculeForceField(work)
        force_field_name = "UFF"
    if current_ff is None:
        return {
            "status": "FAILED", "error_code": "FORCE_FIELD_UNAVAILABLE",
            "force_field": force_field_name, "energy": None, "strain": None,
        }
    current_energy = float(current_ff.CalcEnergy())

    reference = Chem.Mol(work)
    reference.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    status = AllChem.EmbedMolecule(reference, params)
    if status != 0:
        return {
            "status": "PARTIAL", "force_field": force_field_name,
            "energy": current_energy, "strain": None,
            "reference_status": "EMBED_FAILED",
        }
    if force_field_name == "MMFF94s":
        ref_properties = AllChem.MMFFGetMoleculeProperties(
            reference, mmffVariant="MMFF94s"
        )
        AllChem.MMFFOptimizeMolecule(
            reference, mmffVariant="MMFF94s", maxIters=500
        )
        ref_ff = AllChem.MMFFGetMoleculeForceField(reference, ref_properties)
    else:
        AllChem.UFFOptimizeMolecule(reference, maxIters=500)
        ref_ff = AllChem.UFFGetMoleculeForceField(reference)
    if ref_ff is None:
        return {
            "status": "PARTIAL", "force_field": force_field_name,
            "energy": current_energy, "strain": None,
            "reference_status": "FORCE_FIELD_FAILED",
        }
    reference_energy = float(ref_ff.CalcEnergy())
    return {
        "status": "SUCCESS",
        "force_field": force_field_name,
        "energy": current_energy,
        "finite_reference_energy": reference_energy,
        "strain": current_energy - reference_energy,
        "unit": "kcal/mol",
        "comparison_policy": "same_force_field_only",
    }


@dataclass(frozen=True)
class LillyRulesRunner:
    """Invoke Lilly's official `iwdemerit` component and retain raw reasons."""

    executable: str | None = None
    timeout_seconds: float = 30.0

    def evaluate(self, mol: Chem.Mol) -> dict[str, Any]:
        executable = self.executable or shutil.which("iwdemerit")
        if not executable:
            return {
                "status": "BACKEND_UNAVAILABLE",
                "tool": "lilly_iwdemerit_component",
                "scope": "demerit_component_not_full_multistage_pipeline",
                "full_lilly_pipeline": False,
                "error_code": "BACKEND_UNAVAILABLE",
                "demerit_total": None,
                "reasons": [],
            }
        started = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(prefix="molego_lilly_") as tmp:
                root = Path(tmp)
                source = root / "candidate.smi"
                source.write_text(
                    f"{Chem.MolToSmiles(mol, isomericSmiles=True)} candidate\n",
                    encoding="utf-8",
                )
                stem = root / "candidate_rules"
                completed = subprocess.run(
                    [
                        executable,
                        "-i", "smi",
                        "-o", "smi",
                        "-S", str(stem),
                        "-k", "-t",
                        str(source),
                    ],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
                evidence: list[str] = []
                for path in sorted(root.iterdir()):
                    if path == source or not path.is_file():
                        continue
                    evidence.extend(
                        line.strip()
                        for line in path.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines()
                        if line.strip()
                    )
                evidence.extend(
                    line.strip()
                    for line in (completed.stdout + "\n" + completed.stderr).splitlines()
                    if line.strip()
                )
                if completed.returncode != 0:
                    return {
                        "status": "FAILED",
                        "tool": "lilly_iwdemerit_component",
                        "scope": "demerit_component_not_full_multistage_pipeline",
                        "full_lilly_pipeline": False,
                        "error_code": "LILLY_EXECUTION_FAILED",
                        "return_code": completed.returncode,
                        "demerit_total": None,
                        "reasons": evidence[:50],
                        "duration_ms": (time.perf_counter() - started) * 1_000.0,
                    }
                demerit_values = _extract_lilly_demerits(evidence)
                demerit_total = max(demerit_values) if demerit_values else 0.0
                return {
                    "status": "SUCCESS",
                    "tool": "lilly_iwdemerit_component",
                    "scope": "demerit_component_not_full_multistage_pipeline",
                    "full_lilly_pipeline": False,
                    "demerit_total": demerit_total,
                    "demerit_cutoff": 100.0,
                    "below_default_demerit_cutoff": demerit_total < 100.0,
                    "reasons": evidence[:50],
                    "duration_ms": (time.perf_counter() - started) * 1_000.0,
                }
        except Exception as exc:
            return {
                "status": "FAILED",
                "tool": "lilly_iwdemerit_component",
                "scope": "demerit_component_not_full_multistage_pipeline",
                "full_lilly_pipeline": False,
                "error_code": "LILLY_EXECUTION_FAILED",
                "demerit_total": None,
                "reasons": [],
                "error_message": str(exc)[:1_000],
                "duration_ms": (time.perf_counter() - started) * 1_000.0,
            }


def chemistry_report(
    snapshot: MoleculeSnapshot,
    *,
    reference_mol: Chem.Mol,
    lilly_runner: LillyRulesRunner | None = None,
) -> dict[str, Any]:
    """Compute report-only chemistry evidence and anti-copy provenance."""

    mol = _mol_from_snapshot(snapshot)
    sa_raw, sa_normalized = compute_sa_scores(mol)
    return {
        "canonical_isomeric_smiles": Chem.MolToSmiles(
            mol, canonical=True, isomericSmiles=True
        ),
        "qed": float(QED.qed(mol)),
        "sa": {
            "raw_1_to_10_lower_better": sa_raw,
            "normalized_0_to_1_higher_better": sa_normalized,
        },
        "reference": {
            "exact_canonical_copy": exact_reference_copy(mol, reference_mol),
            "morgan_r2_2048_tanimoto": reference_similarity(mol, reference_mol),
            "similarity_policy": "report_only_no_threshold",
        },
        "lipinski": lipinski_report(mol),
        "pains": pains_report(mol),
        "lilly": (lilly_runner or LillyRulesRunner()).evaluate(mol),
        "structure_energy": forcefield_energy_report(mol),
    }
