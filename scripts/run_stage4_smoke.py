"""EXP runner for the Stage2/3 -> Stage4 terminal refinement path."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import uuid
from typing import Any

from omegaconf import OmegaConf

from molego.constructor.action_executor import MolecularActionExecutor, snapshot_from_mol
from molego.constructor.structure_refiner import (
    PocketGeometry,
    Stage4RefinementConfig,
    Stage4StructureRefiner,
)
from molego.core.fragment_token import ChemicalAction
from molego.design.episode import EpisodeRunner
from molego.design.evaluation import EvaluationScheduler, RDKitPropertiesTool, RDKitStructureTool
from molego.design.protocol import (
    BranchDecision,
    BranchDecisionType,
    BuildStatus,
    DesignState,
    GraphOperation,
    MolecularAction,
    PocketContext,
)
from molego.planner.backends import ScriptedPlannerBackend
from molego.utils.paths import resolve_run_dir
from rdkit import Chem
import rdkit
import torch


ROOT = Path(__file__).resolve().parents[1]


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _planner(fragment_smiles: tuple[str, ...]) -> ScriptedPlannerBackend:
    actions = (
        ChemicalAction.ADD_DONOR,
        ChemicalAction.ADD_ACCEPTOR,
        ChemicalAction.ADD_HYDROPHOBIC,
    )

    def propose(state, history, num_proposals):
        if state.step:
            return [
                MolecularAction(
                    proposal_id=f"P_TERM_{state.branch_id}",
                    branch_id=state.branch_id,
                    chemical_action=ChemicalAction.TERMINATE,
                    operation=GraphOperation.TERMINATE,
                )
            ]
        return [
            MolecularAction(
                proposal_id=f"P_STAGE2_{index}",
                branch_id=state.branch_id,
                chemical_action=actions[index],
                operation=GraphOperation.ATTACH_FRAGMENT,
                parent_atom=1,
                fragment_smiles=fragment,
            )
            for index, fragment in enumerate(fragment_smiles)
        ][:num_proposals]

    def decide(state, observations, history):
        return [
            BranchDecision(
                proposal_id=observation.proposal_id,
                decision=(
                    BranchDecisionType.KEEP_TERMINATE
                    if observation.build_status == BuildStatus.TERMINATED
                    else (
                        BranchDecisionType.KEEP_CONTINUE
                        if observation.is_eligible
                        else BranchDecisionType.DROP
                    )
                ),
                reason="bounded Stage4 engineering smoke",
            )
            for observation in observations
        ]

    return ScriptedPlannerBackend(propose, decide)


def _run(config: dict[str, Any], output_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    episode_config = config["episode"]
    stage4_config = Stage4RefinementConfig.from_mapping(config["stage4"])
    pocket_config = config["pocket"]
    pocket_geometry = PocketGeometry(
        atom_numbers=tuple(int(value) for value in pocket_config["atom_numbers"]),
        coordinates=tuple(
            tuple(float(value) for value in row)
            for row in pocket_config["coordinates"]
        ),
    )
    refiner = Stage4StructureRefiner(stage4_config, pocket=pocket_geometry)
    initial_mol = Chem.MolFromSmiles(str(episode_config["initial_smiles"]))
    if initial_mol is None:
        raise RuntimeError("invalid smoke initial molecule")
    initial_state = DesignState(
        branch_id="B00",
        step=0,
        molecule=snapshot_from_mol(initial_mol),
        pocket=PocketContext(pocket_id="STAGE4_SMOKE_POCKET"),
    )
    episode = EpisodeRunner(
        planner=_planner(tuple(str(item) for item in episode_config["fragments"])),
        executor=MolecularActionExecutor(),
        evaluator=EvaluationScheduler(
            [RDKitStructureTool(required=True), RDKitPropertiesTool(required=True)]
        ),
        max_steps=int(episode_config["max_steps"]),
        max_active_branches=int(episode_config["max_active_branches"]),
        max_total_proposals=int(episode_config["max_total_proposals"]),
        proposals_per_branch=int(episode_config["proposals_per_branch"]),
        output_dir=output_dir / "episodes" / str(episode_config["episode_id"]),
        terminal_state_processor=refiner.refine_state,
    ).run(initial_state, episode_id=str(episode_config["episode_id"]))

    branch_evidence = []
    for state in episode.terminal_states:
        stage4 = state.metadata["stage4"]
        metrics = stage4["metrics"]
        branch_evidence.append(
            {
                "branch_id": state.branch_id,
                "canonical_smiles": state.molecule.canonical_smiles,
                "stage4": stage4,
                "coordinates_finite": all(
                    all(float("-inf") < value < float("inf") for value in coordinate)
                    for coordinate in state.molecule.coordinates
                ),
            }
        )

    accepted = sum(bool(item["stage4"]["accepted"]) for item in branch_evidence)
    energy_non_increasing = sum(
        item["stage4"]["metrics"]["energy_after_kcal_mol"]
        <= item["stage4"]["metrics"]["energy_before_kcal_mol"]
        + stage4_config.energy_acceptance_tolerance
        for item in branch_evidence
    )
    topology_preserved = sum(
        bool(item["stage4"]["metrics"]["topology_preserved"])
        and bool(item["stage4"]["metrics"]["stereochemistry_preserved"])
        for item in branch_evidence
    )
    converged = sum(
        bool(item["stage4"]["metrics"]["force_field_converged"])
        for item in branch_evidence
    )
    targetdiff_used = sum(
        bool(item["stage4"]["diffusion"]["used"])
        for item in branch_evidence
    )
    stereo_probe_smiles = episode_config.get("stereo_probe_smiles")
    stereo_probe = None
    if stereo_probe_smiles:
        stereo_mol = Chem.MolFromSmiles(str(stereo_probe_smiles))
        if stereo_mol is None:
            raise RuntimeError("invalid stereo probe molecule")
        stereo_result = refiner.refine(snapshot_from_mol(stereo_mol))
        stereo_probe = {
            "canonical_smiles": stereo_result.refined_snapshot.canonical_smiles,
            "stage4": stereo_result.to_dict(),
        }
    terminal_count = len(branch_evidence)
    metrics_payload = {
        "terminal_branches": terminal_count,
        "stage4_accepted": accepted,
        "force_field_converged": converged,
        "energy_non_increasing": energy_non_increasing,
        "topology_and_stereo_preserved": topology_preserved,
        "finite_coordinate_branches": sum(
            bool(item["coordinates_finite"]) for item in branch_evidence
        ),
        "targetdiff_used": targetdiff_used,
        "stereo_probe_accepted": (
            bool(stereo_probe["stage4"]["accepted"])
            if stereo_probe is not None
            else None
        ),
        "stereo_probe_specified_centers": (
            int(stereo_probe["stage4"]["metrics"]["specified_stereocenters"])
            if stereo_probe is not None
            else 0
        ),
        "mean_energy_delta_kcal_mol": (
            sum(
                float(item["stage4"]["metrics"]["energy_delta_kcal_mol"])
                for item in branch_evidence
            )
            / max(terminal_count, 1)
        ),
        "max_heavy_atom_rmsd_angstrom": max(
            (
                float(item["stage4"]["metrics"]["heavy_atom_rmsd_angstrom"])
                for item in branch_evidence
            ),
            default=0.0,
        ),
    }
    success = (
        episode.status == "COMPLETED"
        and terminal_count == len(episode_config["fragments"])
        and accepted == terminal_count
        and converged == terminal_count
        and energy_non_increasing == terminal_count
        and topology_preserved == terminal_count
        and metrics_payload["finite_coordinate_branches"] == terminal_count
        and targetdiff_used == 0
        and (
            stereo_probe is None
            or (
                stereo_probe["stage4"]["accepted"]
                and stereo_probe["stage4"]["metrics"]["stereochemistry_preserved"]
                and stereo_probe["stage4"]["metrics"]["specified_stereocenters"] > 0
            )
        )
    )
    smoke_payload = {
        "schema_version": "1.0",
        "experiment_id": config["experiment_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "success": success,
        "episode_status": episode.status,
        "metrics": metrics_payload,
        "branches": branch_evidence,
        "stereo_probe": stereo_probe,
        "targetdiff_policy": {
            "enabled": stage4_config.targetdiff_enabled,
            "validated_backend_supplied": False,
            "expected_behavior": "force_field_only",
        },
        "scientific_performance_claim": False,
        "limitations": [
            "synthetic pocket and scripted Stage2 proposals",
            "no validated TargetDiff checkpoint was loaded",
            "MMFF strain reference is a finite ETKDGv3 ensemble, not a global minimum",
            "no binding affinity, docking accuracy, or bioactivity conclusion",
        ],
    }
    return smoke_payload, metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", required=True)
    args = parser.parse_args()
    if not args.exp_id.startswith("EXP-") or not args.exp_id[4:].isdigit():
        raise ValueError("exp-id must use EXP-XXX form")
    suffix = args.exp_id[4:]
    config_path = (
        ROOT
        / "configs/experiments"
        / f"exp_{suffix}_stage4_structure_refinement_smoke.yaml"
    )
    config_object = OmegaConf.load(config_path)
    config = OmegaConf.to_container(config_object, resolve=True)
    if not isinstance(config, dict) or config.get("experiment_id") != args.exp_id:
        raise RuntimeError(f"invalid {args.exp_id} configuration")
    output_dir = resolve_run_dir(args.exp_id, create=True)
    log_path = output_dir / "logs" / "stage4_smoke.log"
    if log_path.exists():
        raise FileExistsError(log_path)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
    )
    logger = logging.getLogger("stage4_smoke")
    snapshot_path = output_dir / "config.snapshot.yaml"
    if snapshot_path.exists():
        raise FileExistsError(snapshot_path)
    OmegaConf.save(config_object, snapshot_path)
    try:
        smoke_payload, metrics_payload = _run(config, output_dir)
        _atomic_json(output_dir / "smoke_stage4.json", smoke_payload)
        _atomic_json(output_dir / "metrics.json", metrics_payload)
        status = "completed" if smoke_payload["success"] else "failed"
        logger.info("Stage4 smoke status=%s metrics=%s", status, metrics_payload)
    except Exception:
        status = "failed"
        logger.exception("Stage4 smoke failed")
        raise
    finally:
        metadata = {
            "experiment_id": args.exp_id,
            "command": f"python scripts/run_stage4_smoke.py --exp-id {args.exp_id}",
            "config": str(config_path.relative_to(ROOT)),
            "status": status,
            "environment": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "rdkit": rdkit.__version__,
                "cuda_available": torch.cuda.is_available(),
                "git_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "uncommitted_changes": bool(
                    subprocess.check_output(
                        ["git", "status", "--porcelain"], cwd=ROOT, text=True
                    ).strip()
                ),
            },
        }
        _atomic_json(output_dir / "run_metadata.json", metadata)
    if status != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
