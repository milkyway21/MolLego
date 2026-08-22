"""Auditable chemistry and medicinal-chemistry reports for AllAI candidates."""

from __future__ import annotations

from collections.abc import Mapping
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

from ..constructor.action_executor import _mol_from_snapshot as _ordered_mol_from_snapshot
from .allai_context import exact_reference_copy, reference_similarity
from .protocol import MoleculeSnapshot


@dataclass(frozen=True, slots=True)
class AllAITerminalGateConfig:
    """Approved hard gates for accepting a completed AllAI molecule."""

    qed_min_exclusive: float = 0.2
    sa_min_exclusive: float = 0.2
    pains_max_alerts: int = 0
    lipinski_max_violations_exclusive: int = 1
    lilly_demerit_max_inclusive: float = 100.0
    vina_max_worsening: float = 1.0
    composite_min_inclusive: float = 0.55

    def __post_init__(self) -> None:
        if not 0.0 <= self.qed_min_exclusive <= 1.0:
            raise ValueError("qed_min_exclusive must be within [0, 1]")
        if not 0.0 <= self.sa_min_exclusive <= 1.0:
            raise ValueError("sa_min_exclusive must be within [0, 1]")
        if self.pains_max_alerts < 0:
            raise ValueError("pains_max_alerts cannot be negative")
        if self.lipinski_max_violations_exclusive < 1:
            raise ValueError("lipinski_max_violations_exclusive must be positive")
        if self.lilly_demerit_max_inclusive < 0:
            raise ValueError("lilly_demerit_max_inclusive cannot be negative")
        if not math.isfinite(self.vina_max_worsening) or self.vina_max_worsening < 0:
            raise ValueError("vina_max_worsening must be finite and non-negative")
        if (
            not math.isfinite(self.composite_min_inclusive)
            or not 0.0 <= self.composite_min_inclusive <= 1.0
        ):
            raise ValueError("composite_min_inclusive must be within [0, 1]")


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
    # SMILES branch traversal can differ from the snapshot's stable atom-map
    # order.  Reuse the constructor reconstruction path before pairing atoms
    # with coordinates, otherwise post-build energy and property evaluation can
    # silently assign coordinates to the wrong elements.
    mol = _ordered_mol_from_snapshot(snapshot)
    if tuple(atom.GetAtomicNum() for atom in mol.GetAtoms()) != snapshot.atom_numbers:
        raise ValueError("candidate snapshot atom order mismatch")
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


def terminal_gate_report(
    candidate_report: Mapping[str, Any],
    *,
    config: AllAITerminalGateConfig | None = None,
) -> dict[str, Any]:
    """Evaluate final-molecule gates without changing intermediate eligibility.

    The input is treated as provider/tool-edge data: missing, non-finite or
    incorrectly typed values fail closed and are preserved as ``None`` in the
    structured check evidence.
    """

    policy = config or AllAITerminalGateConfig()

    def section(name: str) -> Mapping[str, Any]:
        value = candidate_report.get(name)
        return value if isinstance(value, Mapping) else {}

    def number(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None

    def integer(value: object) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    structure = section("full_structure")
    atom_numbers = structure.get("atom_numbers")
    atom_count = len(atom_numbers) if isinstance(atom_numbers, (list, tuple)) else 0
    reference = section("reference")
    exact_copy = reference.get("exact_canonical_copy")
    exact_copy_value = exact_copy if isinstance(exact_copy, bool) else None
    vina = section("fixed_pose_vina")
    vina_score = number(vina.get("score"))
    reference_score = number(vina.get("reference_score"))
    qed = number(candidate_report.get("qed"))
    sa = number(section("sa").get("normalized_0_to_1_higher_better"))
    pains = integer(section("pains").get("alert_count"))
    lipinski = integer(section("lipinski").get("violation_count"))
    lilly = section("lilly")
    lilly_status = lilly.get("status") if isinstance(lilly.get("status"), str) else None
    lilly_demerit = number(lilly.get("demerit_total"))

    vina_delta = (
        vina_score - reference_score
        if vina_score is not None and reference_score is not None
        else None
    )
    vina_threshold = (
        reference_score + policy.vina_max_worsening
        if reference_score is not None
        else None
    )

    def unit_interval(value: float | None) -> float | None:
        if value is None:
            return None
        return max(0.0, min(1.0, value))

    # The fixed-pose score is used as a bounded ranking component.  A candidate
    # may be up to ``vina_max_worsening`` kcal/mol worse than the reference, but
    # any improvement is rewarded with the maximum component score.
    vina_component = None
    if vina_delta is not None:
        if policy.vina_max_worsening == 0.0:
            vina_component = 1.0 if vina_delta <= 0.0 else 0.0
        else:
            vina_component = unit_interval(
                1.0 - max(0.0, vina_delta) / policy.vina_max_worsening
            )

    interactions_value = candidate_report.get("residue_interactions")
    if isinstance(interactions_value, (list, tuple)):
        interaction_total = 0.0
        for item in interactions_value:
            if not isinstance(item, Mapping):
                continue
            geometry = number(item.get("geometry_score"))
            if geometry is not None:
                interaction_total += max(0.0, min(1.0, geometry))
        interaction_component = unit_interval(interaction_total / 4.0) or 0.0
    else:
        # A missing interaction annotation is neutral for the composite; the
        # deterministic geometry and chemistry gates still remain mandatory.
        interaction_component = 0.5

    composite_components = {
        "qed": unit_interval(qed),
        "sa": unit_interval(sa),
        "vina": vina_component,
        "interactions": interaction_component,
    }
    if all(value is not None for value in composite_components.values()):
        composite_score = (
            0.25 * float(composite_components["qed"])
            + 0.25 * float(composite_components["sa"])
            + 0.35 * float(composite_components["vina"])
            + 0.15 * float(composite_components["interactions"])
        )
    else:
        composite_score = None

    checks = {
        "nonempty": {
            "actual": atom_count,
            "operator": ">",
            "threshold": 0,
            "pass": atom_count > 0,
        },
        "reference_copy": {
            "actual": exact_copy_value,
            "operator": "==",
            "threshold": False,
            "pass": exact_copy_value is False,
        },
        "vina": {
            "actual": vina_score,
            "operator": "<=",
            "threshold": vina_threshold,
            "reference_score": reference_score,
            "tolerance": policy.vina_max_worsening,
            "delta_vs_reference": vina_delta,
            "pass": (
                vina_delta is not None
                and vina_delta <= policy.vina_max_worsening
            ),
        },
        "composite_score": {
            "actual": composite_score,
            "operator": ">=",
            "threshold": policy.composite_min_inclusive,
            "pass": (
                composite_score is not None
                and composite_score >= policy.composite_min_inclusive
            ),
        },
        "qed": {
            "actual": qed,
            "operator": ">",
            "threshold": policy.qed_min_exclusive,
            "pass": qed is not None and qed > policy.qed_min_exclusive,
        },
        "sa": {
            "actual": sa,
            "operator": ">",
            "threshold": policy.sa_min_exclusive,
            "pass": sa is not None and sa > policy.sa_min_exclusive,
        },
        "pains": {
            "actual": pains,
            "operator": "==",
            "threshold": policy.pains_max_alerts,
            "pass": pains is not None and pains == policy.pains_max_alerts,
        },
        "lipinski": {
            "actual": lipinski,
            "operator": "<",
            "threshold": policy.lipinski_max_violations_exclusive,
            "pass": (
                lipinski is not None
                and lipinski < policy.lipinski_max_violations_exclusive
            ),
        },
        "lilly_status": {
            "actual": lilly_status,
            "operator": "==",
            "threshold": "SUCCESS",
            "pass": lilly_status == "SUCCESS" and lilly_demerit is not None,
        },
        "lilly_demerit": {
            "actual": lilly_demerit,
            "operator": "<=",
            "threshold": policy.lilly_demerit_max_inclusive,
            "pass": (
                lilly_demerit is not None
                and lilly_demerit <= policy.lilly_demerit_max_inclusive
            ),
        },
    }
    failure_codes: list[str] = []
    failures = (
        (not checks["nonempty"]["pass"], "EMPTY_FINAL_MOLECULE"),
        (not checks["reference_copy"]["pass"], "EXACT_REFERENCE_COPY"),
        (not checks["vina"]["pass"], "VINA_ABOVE_REFERENCE_TOLERANCE"),
        (
            not checks["composite_score"]["pass"],
            (
                "COMPOSITE_SCORE_BELOW_GATE"
                if composite_score is not None
                else "COMPOSITE_SCORE_UNAVAILABLE"
            ),
        ),
        (not checks["qed"]["pass"], "QED_BELOW_GATE"),
        (not checks["sa"]["pass"], "SA_BELOW_GATE"),
        (not checks["pains"]["pass"], "PAINS_ALERT"),
        (not checks["lipinski"]["pass"], "LIPINSKI_VIOLATION"),
        (not checks["lilly_status"]["pass"], "LILLY_FAILED"),
        (
            lilly_demerit is not None
            and lilly_demerit > policy.lilly_demerit_max_inclusive,
            "LILLY_DEMERIT_EXCEEDED",
        ),
    )
    for failed, code in failures:
        if failed and code not in failure_codes:
            failure_codes.append(code)
    return {
        "eligible": all(bool(check["pass"]) for check in checks.values()),
        "composite_score": composite_score,
        "composite_components": composite_components,
        "policy": {
            "vina_max_worsening": policy.vina_max_worsening,
            "composite_min_inclusive": policy.composite_min_inclusive,
        },
        "checks": checks,
        "failure_codes": failure_codes,
    }
