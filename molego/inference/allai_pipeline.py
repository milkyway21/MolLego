"""Integrated model-free MoLego-AllAI design path."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from rdkit import Chem

from ..affinity.meeko_prep import (
    MeekoLigandPreparer,
    MeekoReceptorPreparer,
    PreparationStatus,
    molecule_from_snapshot,
    receptor_contains_pocket_frame,
)
from ..affinity.pose_scoring import (
    PoseScoringRequest,
    ScoringStatus,
    frozen_box_from_coordinates,
    make_pose_scoring_backend,
)
from ..constructor.action_executor import MolecularActionExecutor
from ..constructor.constraint_engine import GeometryEnergyConstraintEngine
from ..constructor.structure_refiner import (
    PocketGeometry,
    Stage4RefinementConfig,
    Stage4StructureRefiner,
    TargetDiffRefinementBackend,
)
from ..data.interaction_annotations import (
    annotate_native_interactions,
    parse_ligand_file,
    parse_protein_pdb,
)
from ..design.allai_context import (
    aggregate_interactions,
    build_allai_complex_context,
    canonical_isomeric_smiles,
    exact_reference_copy,
    load_positioned_ligand,
    snapshot_from_positioned_mol,
    targetdiff_protein_features,
    write_clipped_pocket_pdb,
)
from ..design.allai_episode import (
    AllAICandidateResult,
    AllAIEpisodeResult,
    AllAIEpisodeRunner,
)
from ..design.allai_metrics import (
    AllAITerminalGateConfig,
    LillyRulesRunner,
    chemistry_report,
    terminal_gate_report,
)
from ..design.allai_protocol import DECISION_END, DECISION_START
from ..design.evaluation import (
    EvaluationScheduler,
    GeometryConstraintTool,
    RDKitStructureTool,
)
from ..design.protocol import DesignState, MoleculeSnapshot, PocketContext


_SAFE_PROPOSAL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


@dataclass(frozen=True)
class AllAIDesignConfig:
    min_rounds: int = 4
    max_rounds: int = 8
    pocket_cutoff_A: float = 10.0
    scoring_backend: str = "vina_fixed"
    stage4_enabled: bool = False
    targetdiff_enabled: bool = True
    reference_conformers: int = 20
    vina_box_padding_A: float = 12.0
    vina_box_minimum_size_A: float = 20.0
    response_retries: int = 1
    terminal_gate: AllAITerminalGateConfig = field(
        default_factory=AllAITerminalGateConfig
    )

    def __post_init__(self) -> None:
        if not 1 <= self.min_rounds <= self.max_rounds <= 8:
            raise ValueError("round limits must satisfy 1 <= min <= max <= 8")
        if self.pocket_cutoff_A <= 0:
            raise ValueError("pocket_cutoff_A must be positive")
        if self.reference_conformers < 0:
            raise ValueError("reference_conformers cannot be negative")
        if self.vina_box_padding_A <= 0 or self.vina_box_minimum_size_A <= 0:
            raise ValueError("Vina box padding and size must be positive")
        if self.response_retries not in {0, 1}:
            raise ValueError("response_retries must be 0 or 1")


class DeterministicAllAIMockTransport:
    """Non-scientific deterministic AI substitute used only for engineering tests."""

    def request_structured(self, phase, prompt, schema, schema_name):
        round_index = int(self._line(prompt, "ROUND_INDEX:"))
        if phase == "propose":
            state = json.loads(self._line(prompt, "CURRENT_STATE_JSON:"))
            residues = json.loads(
                self._line(prompt, "POCKET_RESIDUES_ALL_HEAVY_ATOMS_JSON:")
            )
            molecule = state.get("molecule", {})
            atom_numbers = molecule.get("atom_numbers", [])
            attachment_atoms = molecule.get("attachment_atoms", [])
            parent_atom = (
                int(attachment_atoms[0])
                if attachment_atoms
                else (0 if atom_numbers else None)
            )
            choices = (
                ("C", "add_hydrophobic", (1.0, 0.0, 0.0)),
                ("N", "add_donor", (0.0, 1.0, 0.0)),
                ("O", "add_acceptor", (0.0, 0.0, 1.0)),
                ("F", "add_hydrophobic", (-1.0, 0.0, 0.0)),
                ("C#N", "add_acceptor", (0.0, -1.0, 0.0)),
            )
            current_coordinates = molecule.get("coordinates", [])
            reference = json.loads(self._line(prompt, "REFERENCE_JSON:"))
            reference_coordinates = reference.get("coordinates", [])
            if parent_atom is not None and parent_atom < len(current_coordinates):
                origin = tuple(float(value) for value in current_coordinates[parent_atom])
            elif reference_coordinates:
                origin = tuple(
                    sum(float(coord[axis]) for coord in reference_coordinates)
                    / len(reference_coordinates)
                    for axis in range(3)
                )
            else:
                origin = (0.0, 0.0, 0.0)
            actions = []
            for index, (fragment, chemical_action, direction) in enumerate(choices):
                residue = residues[index % len(residues)] if residues else {
                    "residue_id": "POCKET:UNKNOWN0", "centroid": [float(index), 0.0, 0.0]
                }
                target = [
                    origin[axis] + 1.5 * direction[axis] for axis in range(3)
                ]
                actions.append({
                    "schema_version": "1.3",
                    "proposal_id": f"R{round_index:02d}-P{index}",
                    "branch_id": state["branch_id"],
                    "chemical_action": chemical_action,
                    "operation": "ATTACH_FRAGMENT",
                    "target_hotspot_id": None,
                    "parent_atom": parent_atom,
                    "secondary_atom": None,
                    "fragment_id": None,
                    "fragment_smiles": fragment,
                    "fragment_atom": 0,
                    "bond_type": 1,
                    "replacement_atomic_num": None,
                    "target_ring_atoms": [],
                    "fragment_ring_atoms": [],
                    "placement_mode": "HOTSPOT_ALIGNED",
                    "placement_hint": {
                        "target_residue_ids": [residue["residue_id"]],
                        "target_xyz": target,
                        "direction": list(direction),
                        "dihedral_deg": None,
                    },
                    "expected_effects": ["deterministic engineering fixture"],
                    "target_opportunity_ids": [],
                    "expected_interaction_delta": None,
                    "metadata": {},
                })
            return {
                "decision_start": DECISION_START,
                "round_index": round_index,
                "actions": actions,
                "decision_end": DECISION_END,
            }
        reports = json.loads(self._line(prompt, "CANDIDATE_REPORTS_JSON:"))
        selected = next((item for item in reports if item["accepted"]), None)
        if selected is None:
            directive = (
                "CONTINUE_CURRENT" if round_index < 4 else "TERMINATE_CURRENT"
            )
            selected_id = None
        else:
            directive = (
                "TERMINATE_SELECTED" if round_index >= 4 else "CONTINUE_SELECTED"
            )
            selected_id = selected["proposal_id"]
        return {
            "decision_start": DECISION_START,
            "round_index": round_index,
            "directive": directive,
            "selected_proposal_id": selected_id,
            "reason": "deterministic engineering fixture",
            "decision_end": DECISION_END,
        }

    @staticmethod
    def _line(prompt: str, prefix: str) -> str:
        for line in prompt.splitlines():
            if line.startswith(prefix):
                return line[len(prefix):].strip()
        raise ValueError(f"prompt line not found: {prefix}")


class AllAIDesignPipeline:
    """Compose pocket context, construction, refinement and evidence tools."""

    def __init__(
        self,
        *,
        transport,
        config: AllAIDesignConfig | None = None,
        stage4_config: Stage4RefinementConfig | None = None,
        targetdiff_backend: TargetDiffRefinementBackend | None = None,
        stage3_constraint_engine: GeometryEnergyConstraintEngine | None = None,
    ) -> None:
        self.transport = transport
        self.config = config or AllAIDesignConfig()
        self.stage4_config = stage4_config or Stage4RefinementConfig(
            targetdiff_enabled=self.config.targetdiff_enabled,
            reference_conformers=self.config.reference_conformers,
        )
        self.targetdiff_backend = targetdiff_backend
        self.executor = MolecularActionExecutor()
        self.stage3_evaluator = EvaluationScheduler((
            RDKitStructureTool(required=True),
            GeometryConstraintTool(stage3_constraint_engine, required=True),
        ))
        self.ligand_preparer = MeekoLigandPreparer()
        self.receptor_preparer = MeekoReceptorPreparer()
        self.scorer = make_pose_scoring_backend(self.config.scoring_backend)
        self.lilly = LillyRulesRunner()

    def run(
        self,
        *,
        protein_pdb: str | Path,
        reference_ligand: str | Path,
        episode_id: str,
        output_dir: str | Path,
        objective: Mapping[str, Any],
        fragment_guidance: str,
        seed_ligand: str | Path | None = None,
        receptor_pdbqt: str | Path | None = None,
        avoid_canonical_smiles: Sequence[str] = (),
        batch_seed: int | None = None,
        episode_ordinal: int = 1,
    ) -> AllAIEpisodeResult:
        if not _SAFE_PROPOSAL_ID.fullmatch(episode_id):
            raise ValueError("episode_id must be path-safe and at most 128 characters")
        if not isinstance(fragment_guidance, str) or len(fragment_guidance) > 20_000:
            raise ValueError("fragment_guidance must be text of at most 20000 characters")
        if "\x00" in fragment_guidance:
            raise ValueError("fragment_guidance must not contain NUL characters")
        if len(avoid_canonical_smiles) > 100:
            raise ValueError("avoid_canonical_smiles cannot contain more than 100 items")
        avoid_smiles = tuple(str(item).strip() for item in avoid_canonical_smiles)
        if any(not item or "\x00" in item or len(item) > 2_000 for item in avoid_smiles):
            raise ValueError("avoid_canonical_smiles contains an invalid SMILES string")
        if len(set(avoid_smiles)) != len(avoid_smiles):
            raise ValueError("avoid_canonical_smiles must be unique")
        if isinstance(episode_ordinal, bool) or not isinstance(episode_ordinal, int):
            raise ValueError("episode_ordinal must be an integer")
        if episode_ordinal < 1:
            raise ValueError("episode_ordinal must be positive")
        try:
            objective_text = json.dumps(objective, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("objective must be JSON serializable") from exc
        if len(objective_text.encode("utf-8")) > 50_000:
            raise ValueError("objective must be at most 50000 UTF-8 bytes")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        context = build_allai_complex_context(
            protein_pdb,
            reference_ligand,
            pocket_id=episode_id,
            cutoff=self.config.pocket_cutoff_A,
        )
        atom_metadata = context.sample.get("atom_metadata", [])
        clipped_pdb = write_clipped_pocket_pdb(
            atom_metadata, output / "pocket_complete_residue.pdb"
        )
        pocket_coordinates = tuple(
            tuple(float(value) for value in atom["coordinate"])
            for atom in atom_metadata
        )
        receptor_path, receptor_preparation = self._prepare_receptor(
            receptor_pdbqt, clipped_pdb, pocket_coordinates, output
        )
        box = frozen_box_from_coordinates(
            context.reference_snapshot.coordinates,
            padding=self.config.vina_box_padding_A,
            minimum_size=self.config.vina_box_minimum_size_A,
        )
        reference_prep = self.ligand_preparer.prepare(
            context.reference_snapshot, output / "reference.pdbqt"
        )
        if reference_prep.status is not PreparationStatus.SUCCESS:
            raise RuntimeError(
                f"reference Meeko preparation failed: {reference_prep.error_code}"
            )
        reference_score = self.scorer.score(PoseScoringRequest(
            receptor_pdbqt=receptor_path,
            ligand_pdbqt=reference_prep.output_path,
            center=box.center,
            size=box.size,
            ligand_coordinates=context.reference_snapshot.coordinates,
        ))
        if reference_score.status is not ScoringStatus.SUCCESS:
            raise RuntimeError(
                f"reference fixed-pose score failed: {reference_score.error_code}"
            )

        initial_snapshot = self._initial_snapshot(seed_ligand, context.reference_mol)
        initial_state = DesignState(
            branch_id="B0000",
            step=0,
            molecule=initial_snapshot,
            pocket=PocketContext(
                pocket_id=episode_id,
                metadata={
                    "selection": (
                        "complete_residue_within_"
                        f"{self.config.pocket_cutoff_A:.2f}A_of_reference"
                    ),
                    "residue_count": len(context.pocket_residues),
                    "atom_count": len(atom_metadata),
                },
            ),
            metadata={
                "design_mode": "allai",
                "reference_role": "learn_only_not_seed",
                "scoring_box": {
                    "center": list(box.center), "size": list(box.size)
                },
            },
            schema_version="1.3",
        )
        refiner: Stage4StructureRefiner | None = None
        if self.config.stage4_enabled:
            pocket_geometry = PocketGeometry(
                atom_numbers=tuple(
                    Chem.GetPeriodicTable().GetAtomicNumber(
                        str(atom["element"]).title()
                    )
                    for atom in atom_metadata
                ),
                coordinates=pocket_coordinates,
                features=targetdiff_protein_features(atom_metadata),
            )
            refiner = Stage4StructureRefiner(
                self.stage4_config,
                targetdiff_backend=self.targetdiff_backend,
                pocket=pocket_geometry,
            )

        def evaluate(state, action, round_index):
            try:
                candidate = self._evaluate_candidate(
                    state=state,
                    action=action,
                    round_index=round_index,
                    output=output,
                    refiner=refiner,
                    reference_mol=context.reference_mol,
                    reference_score=float(reference_score.score),
                    receptor_path=receptor_path,
                    box=box,
                    clipped_pdb=clipped_pdb,
                )
            except Exception as exc:
                self._persist_candidate_exception(
                    output,
                    round_index,
                    action.proposal_id,
                    exc,
                )
                candidate = AllAICandidateResult(
                    proposal_id=action.proposal_id,
                    accepted=False,
                    state=None,
                    report={
                        "error_code": "CANDIDATE_EVALUATION_ERROR",
                        "error_type": type(exc).__name__,
                    },
                    rejection_codes=("CANDIDATE_EVALUATION_ERROR",),
                )
            self._persist_candidate_result(
                output, round_index, action.proposal_id, candidate
            )
            return candidate

        prompt_context = context.prompt_context(
            objective=objective,
            fragment_guidance=fragment_guidance,
            reference_fixed_score=reference_score.score,
        )
        prompt_context.update({
            "avoid_canonical_smiles": list(avoid_smiles),
            "batch_seed": batch_seed,
            "episode_ordinal": episode_ordinal,
        })
        runner = AllAIEpisodeRunner(
            transport=self.transport,
            candidate_evaluator=evaluate,
            min_rounds=self.config.min_rounds,
            max_rounds=self.config.max_rounds,
            output_dir=output,
            response_retries=self.config.response_retries,
            terminal_eligibility=lambda state: bool(
                state.metadata.get("allai_terminal_gate", {}).get("eligible")
            ),
        )
        self.stage3_evaluator.reset()
        result = runner.run(
            initial_state=initial_state, prompt_context=prompt_context
        )
        (output / "run_metadata.json").write_text(
            json.dumps({
                "design_mode": "allai",
                "scientific_result": False,
                "reference_score": reference_score.to_dict(),
                "reference_preparation": reference_prep.to_dict(),
                "receptor_preparation": receptor_preparation,
                "scoring_box": {"center": box.center, "size": box.size},
                "batch": {
                    "seed": batch_seed,
                    "episode_ordinal": episode_ordinal,
                    "avoid_canonical_smiles": list(avoid_smiles),
                },
                "stage4": {
                    "enabled": self.config.stage4_enabled,
                    "status": "ENABLED" if self.config.stage4_enabled else "SKIPPED",
                    "reason": (
                        None
                        if self.config.stage4_enabled
                        else "disabled_by_run_policy"
                    ),
                    "called": self.config.stage4_enabled,
                },
                "targetdiff_policy": (
                    "validated_backend_else_rdkit_fallback"
                    if self.config.stage4_enabled
                    else "disabled_with_stage4"
                ),
                "targetdiff_backend_supplied": self.targetdiff_backend is not None,
                "stage3_policy": "required_post_build_structure_hard_gate",
                "input_sha256": {
                    "protein_pdb": _sha256(Path(protein_pdb)),
                    "reference_ligand": _sha256(Path(reference_ligand)),
                    "seed_ligand": (
                        _sha256(Path(seed_ligand)) if seed_ligand is not None else None
                    ),
                    "receptor_pdbqt": _sha256(receptor_path),
                    "clipped_pocket_pdb": _sha256(clipped_pdb),
                },
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return result

    def _prepare_receptor(
        self,
        supplied: str | Path | None,
        clipped_pdb: Path,
        pocket_coordinates,
        output: Path,
    ) -> tuple[Path, dict[str, Any]]:
        if supplied is not None:
            path = Path(supplied)
            if not path.is_file():
                raise FileNotFoundError(f"receptor PDBQT does not exist: {path}")
            if not receptor_contains_pocket_frame(path, pocket_coordinates):
                raise ValueError(
                    "supplied receptor PDBQT does not contain the clipped pocket frame"
                )
            return path, {
                "status": PreparationStatus.SUCCESS.value,
                "tool": "caller_supplied_receptor_pdbqt",
                "output_path": str(path),
                "sha256": _sha256(path),
                "frame_validation": "bounding_box_contains_clipped_pocket",
            }
        prepared = self.receptor_preparer.prepare(
            clipped_pdb, output / "receptor.pdbqt"
        )
        if prepared.status is not PreparationStatus.SUCCESS:
            raise RuntimeError(
                f"receptor Meeko preparation failed: {prepared.error_code}: "
                f"{prepared.error_message or ''}"
            )
        return prepared.output_path, prepared.to_dict()

    @staticmethod
    def _initial_snapshot(
        seed_ligand: str | Path | None,
        reference_mol: Chem.Mol,
    ) -> MoleculeSnapshot:
        if seed_ligand is None:
            return MoleculeSnapshot()
        seed = load_positioned_ligand(seed_ligand)
        if canonical_isomeric_smiles(seed) == canonical_isomeric_smiles(reference_mol):
            raise ValueError("seed ligand must not be an exact reference copy")
        return snapshot_from_positioned_mol(seed)

    def _evaluate_candidate(
        self,
        *,
        state,
        action,
        round_index,
        output,
        refiner,
        reference_mol,
        reference_score,
        receptor_path,
        box,
        clipped_pdb,
    ) -> AllAICandidateResult:
        if not _SAFE_PROPOSAL_ID.fullmatch(action.proposal_id):
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={"error": "unsafe proposal_id"},
                rejection_codes=("INVALID_PROPOSAL_ID",),
            )
        candidate_dir = output / f"round_{round_index:02d}" / action.proposal_id
        candidate_dir.mkdir(parents=True, exist_ok=True)
        built = self.executor.execute(state, action, child_branch_id=state.branch_id)
        if not built.is_eligible or built.child_state is None:
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={"build": built.to_dict()},
                rejection_codes=("STRUCTURE_BUILD_FAILED",),
            )
        stage3_observation = self.stage3_evaluator.evaluate(state, action, built)
        stage3_report = {
            "status": "PASSED" if stage3_observation.is_eligible else "REJECTED",
            "policy": "required_post_build_structure_hard_gate",
            "tool_results": [
                item.to_dict() for item in stage3_observation.tool_results
            ],
        }
        if not stage3_observation.is_eligible or stage3_observation.child_state is None:
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={"build": built.to_dict(), "stage3": stage3_report},
                rejection_codes=("STAGE3_HARD_CONSTRAINT_REJECTED",),
            )
        stage3_state = stage3_observation.child_state
        if not self.config.stage4_enabled:
            refinement_report = {
                "status": "SKIPPED",
                "reason": "disabled_by_run_policy",
                "called": False,
                "coordinate_source": "stage3",
            }
            refined_snapshot = stage3_state.molecule
        else:
            if refiner is None:
                raise RuntimeError("Stage 4 is enabled but no refiner was initialized")
            refinement = refiner.refine(stage3_state.molecule)
            refinement_report = refinement.to_dict()
            if not refinement.accepted:
                return AllAICandidateResult(
                    proposal_id=action.proposal_id,
                    accepted=False,
                    state=None,
                    report={
                        "stage3": stage3_report,
                        "refinement": refinement_report,
                    },
                    rejection_codes=("GEOMETRY_REFINEMENT_REJECTED",),
                )
            refined_snapshot = refinement.refined_snapshot
        candidate_state = replace(
            stage3_state,
            molecule=refined_snapshot,
            metadata={
                **stage3_state.metadata,
                "allai_refinement": refinement_report,
            },
            schema_version="1.3",
        )
        candidate_mol = molecule_from_snapshot(candidate_state.molecule)
        if exact_reference_copy(candidate_mol, reference_mol):
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={
                    "stage3": stage3_report,
                    "refinement": refinement_report,
                },
                rejection_codes=("EXACT_REFERENCE_COPY",),
            )
        sdf_path = candidate_dir / "candidate.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        writer.write(candidate_mol)
        writer.close()
        prep = self.ligand_preparer.prepare(
            candidate_state.molecule, candidate_dir / "candidate.pdbqt"
        )
        if prep.status is not PreparationStatus.SUCCESS:
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={
                    "stage3": stage3_report,
                    "meeko": prep.to_dict(),
                    "refinement": refinement_report,
                },
                rejection_codes=("MEEKO_PREPARATION_FAILED",),
            )
        score = self.scorer.score(PoseScoringRequest(
            receptor_pdbqt=receptor_path,
            ligand_pdbqt=prep.output_path,
            center=box.center,
            size=box.size,
            ligand_coordinates=candidate_state.molecule.coordinates,
        ))
        if score.status is not ScoringStatus.SUCCESS:
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={
                    "stage3": stage3_report,
                    "pose_scoring": score.to_dict(),
                    "meeko": prep.to_dict(),
                    "refinement": refinement_report,
                },
                rejection_codes=(score.error_code or "POSE_SCORE_FAILED",),
            )
        chemistry = chemistry_report(
            candidate_state.molecule,
            reference_mol=reference_mol,
            lilly_runner=self.lilly,
        )
        protein_atoms = parse_protein_pdb(clipped_pdb)
        ligand_atoms = parse_ligand_file(sdf_path)
        interactions = aggregate_interactions(
            annotate_native_interactions(protein_atoms, ligand_atoms).pair_records,
            limit=10,
        )
        report = {
            "full_structure": candidate_state.molecule.to_dict(),
            "qed": chemistry["qed"],
            "sa": chemistry["sa"],
            "fixed_pose_vina": {
                **score.to_dict(),
                "reference_score": reference_score,
                "delta_vs_reference": float(score.score) - reference_score,
                "delta_semantics": "candidate_minus_reference_same_frozen_box",
            },
            "residue_interactions": list(interactions),
            "structure_energy": chemistry["structure_energy"],
            "lilly": chemistry["lilly"],
            "pains": chemistry["pains"],
            "lipinski": chemistry["lipinski"],
            "reference": chemistry["reference"],
            "stage3": stage3_report,
            "refinement": refinement_report,
            "meeko": prep.to_dict(),
            "artifact_sha256": {
                "candidate_sdf": _sha256(sdf_path),
                "candidate_pdbqt": prep.sha256,
            },
        }
        terminal_gate = terminal_gate_report(
            report,
            config=self.config.terminal_gate,
        )
        report["terminal_gate"] = terminal_gate
        candidate_state = replace(
            candidate_state,
            metadata={
                **candidate_state.metadata,
                "allai_terminal_gate": terminal_gate,
            },
        )
        (candidate_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return AllAICandidateResult(
            proposal_id=action.proposal_id,
            accepted=True,
            state=candidate_state,
            report=report,
        )

    @staticmethod
    def _persist_candidate_result(
        output: Path,
        round_index: int,
        proposal_id: str,
        candidate: AllAICandidateResult,
    ) -> None:
        if not _SAFE_PROPOSAL_ID.fullmatch(proposal_id):
            return
        candidate_dir = output / f"round_{round_index:02d}" / proposal_id
        candidate_dir.mkdir(parents=True, exist_ok=True)
        (candidate_dir / "candidate_result.json").write_text(
            json.dumps({
                "proposal_id": proposal_id,
                "accepted": candidate.accepted,
                "rejection_codes": list(candidate.rejection_codes),
                "reconstructed_structure": (
                    candidate.state.molecule.to_dict()
                    if candidate.state is not None else None
                ),
                "report": candidate.report,
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _persist_candidate_exception(
        output: Path,
        round_index: int,
        proposal_id: str,
        exc: Exception,
    ) -> None:
        """Keep bounded diagnostic detail locally without exposing it to the AI."""

        if not _SAFE_PROPOSAL_ID.fullmatch(proposal_id):
            return
        candidate_dir = output / f"round_{round_index:02d}" / proposal_id
        candidate_dir.mkdir(parents=True, exist_ok=True)
        (candidate_dir / "candidate_exception.json").write_text(
            json.dumps(
                {
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:1_000],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
