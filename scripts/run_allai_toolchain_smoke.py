"""EXP runner for the MoLego-AllAI fixed-pose toolchain.

This uses a deterministic synthetic fixture. It validates executable wiring
only and must not be interpreted as docking accuracy or binding evidence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid
from typing import Any

from omegaconf import OmegaConf
from rdkit import Chem
from rdkit.Chem import AllChem
import rdkit
import torch

from molego.affinity.meeko_prep import MeekoLigandPreparer, PreparationStatus
from molego.affinity.pose_scoring import (
    PoseScoringRequest,
    ScoringMode,
    ScoringStatus,
    VinaFixedPoseBackend,
    frozen_box_from_coordinates,
)
from molego.constructor.action_executor import snapshot_from_mol
from molego.design.allai_metrics import LillyRulesRunner
from molego.utils.paths import resolve_run_dir


ROOT = Path(__file__).resolve().parents[1]


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _package_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _conda_package_version(package: str) -> str | None:
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix:
        return None
    matches = sorted((Path(prefix) / "conda-meta").glob(f"{package}-*.json"))
    for path in reversed(matches):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("name") == package and isinstance(payload.get("version"), str):
            return payload["version"]
    return None


def _environment_snapshot(capture: str) -> dict[str, Any]:
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "capture": capture,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "rdkit": rdkit.__version__,
        "vina": _package_version("vina"),
        "meeko": _package_version("meeko"),
        "gemmi": _package_version("gemmi"),
        "lilly_medchem_rules": _conda_package_version("lilly-medchem-rules"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
    }


def _fixture_snapshot():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError("fixture embedding failed")
    AllChem.UFFOptimizeMolecule(mol, maxIters=200)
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
    return mol, snapshot_from_mol(mol, coordinates=coordinates)


def _write_fixture_receptor(path: Path) -> None:
    """Write a minimal valid PDBQT receptor around the synthetic ligand."""

    lines = (
        "ATOM      1  C1  REC A   1       4.000   0.000   0.000  1.00  0.00     0.000 C",
        "ATOM      2  O1  REC A   1       0.000   4.000   0.000  1.00  0.00    -0.300 OA",
        "ATOM      3  N1  REC A   1       0.000   0.000   4.000  1.00  0.00    -0.200 NA",
        "END",
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _run(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    mol, snapshot = _fixture_snapshot()
    ligand_path = output_dir / "fixture_ligand.pdbqt"
    preparation = MeekoLigandPreparer().prepare(snapshot, ligand_path)

    receptor_path = output_dir / "fixture_receptor.pdbqt"
    _write_fixture_receptor(receptor_path)
    box = frozen_box_from_coordinates(snapshot.coordinates)
    scoring = VinaFixedPoseBackend().score(PoseScoringRequest(
        receptor_pdbqt=receptor_path,
        ligand_pdbqt=ligand_path,
        center=box.center,
        size=box.size,
        ligand_coordinates=snapshot.coordinates,
        mode=ScoringMode.FIXED_SCORE,
    )) if preparation.status is PreparationStatus.SUCCESS else None
    lilly = LillyRulesRunner().evaluate(mol)

    expected = config["environment"]
    dependencies = config["dependencies"]
    observed = _environment_snapshot("toolchain_execution")
    checks = {
        "torch_build_preserved": observed["torch"] == expected["expected_torch"],
        "torch_cuda_build_preserved": (
            observed["torch_cuda_build"] == expected["expected_torch_cuda"]
        ),
        "rdkit_preserved": observed["rdkit"] == expected["expected_rdkit"],
        "dependency_versions_match": all((
            observed["vina"] == dependencies["vina"],
            observed["meeko"] == dependencies["meeko"],
            observed["gemmi"] == dependencies["gemmi"],
            observed["lilly_medchem_rules"]
            == dependencies["lilly_medchem_rules"],
        )),
        "meeko_ligand_pdbqt": (
            preparation.status is PreparationStatus.SUCCESS
            and ligand_path.is_file()
        ),
        "vina_fixed_score": (
            scoring is not None
            and scoring.status is ScoringStatus.SUCCESS
            and scoring.mode is ScoringMode.FIXED_SCORE
            and scoring.score is not None
            and math.isfinite(scoring.score)
        ),
        "lilly_invocation": lilly.get("status") == "SUCCESS",
    }
    return {
        "schema_version": "1.0",
        "experiment_id": config["experiment_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "success": all(checks.values()),
        "checks": checks,
        "meeko": preparation.to_dict(),
        "vina": scoring.to_dict() if scoring is not None else None,
        "lilly": lilly,
        "fixture": {
            "smiles": "CCO",
            "seed": 42,
            "receptor_atoms": 3,
            "scoring_box": {"center": box.center, "size": box.size},
        },
        "scientific_result": False,
        "limitations": [
            "synthetic ligand and receptor",
            "Vina score() compatibility only; no docking or optimization",
            "no docking accuracy, binding affinity, activity, or molecule-quality claim",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", required=True)
    args = parser.parse_args()
    if args.exp_id not in {"EXP-016", "EXP-017"}:
        raise ValueError("this runner is registered only for EXP-016/EXP-017")

    suffix = args.exp_id[4:]
    config_path = (
        ROOT / "configs/experiments" / f"exp_{suffix}_allai_toolchain_smoke.yaml"
    )
    config_object = OmegaConf.load(config_path)
    config = OmegaConf.to_container(config_object, resolve=True)
    if not isinstance(config, dict) or config.get("experiment_id") != args.exp_id:
        raise RuntimeError(f"invalid {args.exp_id} configuration")

    output_dir = resolve_run_dir(args.exp_id, create=True)
    evidence_path = output_dir / "smoke_allai_toolchain.json"
    if evidence_path.exists():
        raise FileExistsError(evidence_path)
    OmegaConf.save(config_object, output_dir / "config.snapshot.yaml")
    before = _environment_snapshot("before_smoke_execution_after_dependency_install")
    _atomic_json(output_dir / "environment_before.json", before)

    status = "failed"
    smoke: dict[str, Any] | None = None
    try:
        smoke = _run(config, output_dir)
        _atomic_json(evidence_path, smoke)
        _atomic_json(output_dir / "metrics.json", smoke["checks"])
        status = "completed" if smoke["success"] else "failed"
    finally:
        after = _environment_snapshot("after_smoke_execution")
        _atomic_json(output_dir / "environment_after.json", after)
        metadata = {
            "experiment_id": args.exp_id,
            "command": f"python scripts/run_allai_toolchain_smoke.py --exp-id {args.exp_id}",
            "config": str(config_path.relative_to(ROOT)),
            "status": status,
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "uncommitted_changes": bool(subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()),
            "environment_unchanged_during_smoke": before == {
                **after,
                "captured_at": before["captured_at"],
                "capture": before["capture"],
            },
        }
        _atomic_json(output_dir / "run_metadata.json", metadata)
    if status != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
