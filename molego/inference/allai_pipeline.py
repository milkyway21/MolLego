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
    pocket_clash_metrics,
    resolve_initial_rigid_pose,
)
from ..constructor.pocket_access import check_sidechain_ingress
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


def _sdf_property_value(value: Any) -> str:
    """Serialize an evaluation value into a stable SDF string property."""

    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
    return str(value)


def _write_evaluated_sdf(
    output_path: Path,
    molecule: Chem.Mol,
    report: Mapping[str, Any],
) -> None:
    """Write a candidate SDF with the completed AllAI evaluation attached.

    SDF properties are deliberately limited to post-build chemistry, docking,
    interaction, hard-gate, and provenance summaries.  Prompts, credentials,
    tool command lines, and filesystem paths are never copied into the SDF.
    """

    vina = report.get("fixed_pose_vina")
    vina = vina if isinstance(vina, Mapping) else {}
    sa = report.get("sa")
    sa = sa if isinstance(sa, Mapping) else {}
    lipinski = report.get("lipinski")
    lipinski = lipinski if isinstance(lipinski, Mapping) else {}
    lipinski_values = lipinski.get("values")
    lipinski_values = (
        lipinski_values if isinstance(lipinski_values, Mapping) else {}
    )
    pains = report.get("pains")
    pains = pains if isinstance(pains, Mapping) else {}
    lilly = report.get("lilly")
    lilly = lilly if isinstance(lilly, Mapping) else {}
    energy = report.get("structure_energy")
    energy = energy if isinstance(energy, Mapping) else {}
    stage3 = report.get("stage3")
    stage3 = stage3 if isinstance(stage3, Mapping) else {}
    repair = report.get("stage3_repair")
    repair = repair if isinstance(repair, Mapping) else {}
    refinement = report.get("refinement")
    refinement = refinement if isinstance(refinement, Mapping) else {}
    ingress = report.get("pocket_ingress")
    ingress = ingress if isinstance(ingress, Mapping) else {}
    clash = report.get("pocket_clash")
    clash = clash if isinstance(clash, Mapping) else {}
    gate = report.get("terminal_gate")
    gate = gate if isinstance(gate, Mapping) else {}
    gate_checks = gate.get("checks")
    gate_checks = gate_checks if isinstance(gate_checks, Mapping) else {}
    composite_components = gate.get("composite_components")
    composite_components = (
        composite_components
        if isinstance(composite_components, Mapping)
        else {}
    )

    vina_json = {
        key: value
        for key, value in vina.items()
        if key not in {"artifact_refs", "error_message"}
    }
    evaluation_summary = {
        "qed": report.get("qed"),
        "sa": dict(sa),
        "fixed_pose_vina": vina_json,
        "structure_energy": dict(energy),
        "pains": dict(pains),
        "lipinski": dict(lipinski),
        "lilly": dict(lilly),
        "stage3": dict(stage3),
        "stage3_repair": dict(repair),
        "refinement": dict(refinement),
        "pocket_ingress": dict(ingress),
        "pocket_clash": dict(clash),
        "terminal_gate": dict(gate),
    }
    properties: dict[str, Any] = {
        "MOLEGO_PROPERTY_SCHEMA_VERSION": 1,
        "MOLEGO_CANONICAL_ISOMERIC_SMILES": Chem.MolToSmiles(
            molecule,
            canonical=True,
            isomericSmiles=True,
        ),
        "MOLEGO_QED": report.get("qed"),
        "MOLEGO_SA_RAW": sa.get("raw_1_to_10_lower_better"),
        "MOLEGO_SA_NORMALIZED": sa.get("normalized_0_to_1_higher_better"),
        "MOLEGO_MW": lipinski_values.get("mw"),
        "MOLEGO_LOGP": lipinski_values.get("logp"),
        "MOLEGO_HBD": lipinski_values.get("hbd"),
        "MOLEGO_HBA": lipinski_values.get("hba"),
        "MOLEGO_VINA_BACKEND": vina.get("backend"),
        "MOLEGO_VINA_STATUS": vina.get("status"),
        "MOLEGO_VINA_SCORE": vina.get("score"),
        "MOLEGO_VINA_REFERENCE_SCORE": vina.get("reference_score"),
        "MOLEGO_VINA_DELTA_VS_REFERENCE": vina.get("delta_vs_reference"),
        "MOLEGO_VINA_RAW_COMPONENTS_JSON": vina.get("raw_components", []),
        "MOLEGO_RESIDUE_INTERACTIONS_JSON": report.get(
            "residue_interactions", []
        ),
        "MOLEGO_FRAGMENT_INTERACTIONS_JSON": report.get(
            "fragment_interactions", []
        ),
        "MOLEGO_STRUCTURE_ENERGY": energy.get("energy"),
        "MOLEGO_STRUCTURE_STRAIN": energy.get("strain"),
        "MOLEGO_PAINS_ALERT_COUNT": pains.get("alert_count"),
        "MOLEGO_PAINS_PASSED": pains.get("passed"),
        "MOLEGO_LIPINSKI_VIOLATION_COUNT": lipinski.get("violation_count"),
        "MOLEGO_LILLY_STATUS": lilly.get("status"),
        "MOLEGO_LILLY_DEMERIT_TOTAL": lilly.get("demerit_total"),
        "MOLEGO_STAGE3_STATUS": stage3.get("status"),
        "MOLEGO_STAGE3_REPAIR_STATUS": repair.get("status"),
        "MOLEGO_REFINEMENT_STATUS": refinement.get("status"),
        "MOLEGO_POCKET_INGRESS_STATUS": ingress.get("status"),
        "MOLEGO_POCKET_INGRESS_REASON_CODE": ingress.get("reason_code"),
        "MOLEGO_POCKET_CLASH_COUNT": clash.get("clash_count"),
        "MOLEGO_POCKET_MIN_VDW_RATIO": clash.get("min_vdw_ratio"),
        "MOLEGO_TERMINAL_GATE_ELIGIBLE": gate.get("eligible"),
        "MOLEGO_COMPOSITE_SCORE": gate.get("composite_score"),
        "MOLEGO_COMPOSITE_COMPONENTS_JSON": composite_components,
        "MOLEGO_TERMINAL_GATE_FAILURE_CODES_JSON": gate.get(
            "failure_codes", []
        ),
        "MOLEGO_TERMINAL_GATE_CHECKS_JSON": gate_checks,
        "MOLEGO_EVALUATION_SUMMARY_JSON": evaluation_summary,
    }
    for name, value in properties.items():
        molecule.SetProp(name, _sdf_property_value(value))

    writer = Chem.SDWriter(str(output_path))
    try:
        writer.write(molecule)
    finally:
        writer.close()


@dataclass(frozen=True)
class AllAIDesignConfig:
    min_rounds: int = 4
    max_rounds: int = 8
    pocket_cutoff_A: float = 10.0
    scoring_backend: str = "vina_fixed"
    stage3_growth_repair_enabled: bool = True
    stage4_enabled: bool = False
    targetdiff_enabled: bool = True
    reference_conformers: int = 20
    vina_box_padding_A: float = 12.0
    vina_box_minimum_size_A: float = 20.0
    response_retries: int = 1
    sidechain_enabled: bool = True
    sidechain_ingress_enabled: bool = True
    sidechain_ingress_step_A: float = 0.50
    sidechain_ingress_max_distance_A: float = 6.00
    sidechain_ingress_clearance_A: float = 0.30
    sidechain_max_additions: int = 8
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
        if self.sidechain_ingress_step_A <= 0:
            raise ValueError("sidechain_ingress_step_A must be positive")
        if self.sidechain_ingress_max_distance_A < 0:
            raise ValueError("sidechain_ingress_max_distance_A cannot be negative")
        if self.sidechain_ingress_clearance_A < 0:
            raise ValueError("sidechain_ingress_clearance_A cannot be negative")
        if not 1 <= self.sidechain_max_additions <= 8:
            raise ValueError("sidechain_max_additions must be in [1, 8]")


class DeterministicAllAIMockTransport:
    """Non-scientific deterministic AI substitute used only for engineering tests."""

    def __init__(self) -> None:
        self._known_residue_ids: list[str] = []

    def request_structured(self, phase, prompt, schema, schema_name):
        round_match = re.search(r"(?:^|\|)ROUND=(\d+)(?:\||$)", prompt.splitlines()[0])
        if round_match is None:
            raise ValueError("compact AllAI prompt has no round index")
        round_index = int(round_match.group(1))
        if phase == "propose":
            current_text = self._line(prompt, "CURRENT:")
            current_coordinates = self._compact_coordinates(current_text)
            attachment_match = re.search(r"(?:^|;)att=([^;]*);", current_text)
            attachment_atoms = []
            if attachment_match is not None and attachment_match.group(1):
                attachment_atoms = [
                    int(item) for item in attachment_match.group(1).split(",")
                    if item.strip()
                ]
            parent_atom = (
                int(attachment_atoms[0])
                if attachment_atoms
                else (0 if current_coordinates else None)
            )
            choices = (
                ("C", "add_hydrophobic", (1.0, 0.0, 0.0)),
                ("N", "add_donor", (0.0, 1.0, 0.0)),
                ("O", "add_acceptor", (0.0, 0.0, 1.0)),
                ("F", "add_hydrophobic", (-1.0, 0.0, 0.0)),
                ("C#N", "add_acceptor", (0.0, -1.0, 0.0)),
            )
            reference_coordinates = self._compact_coordinates(
                self._line(prompt, "REF_POSE:")
            )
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
            visible_residues = []
            for line in prompt.splitlines():
                match = re.match(
                    r"^[!-]\|(?:INNER6|CONTACT4|GROW6)\|([^|]+)\|", line
                )
                if match is not None:
                    visible_residues.append(match.group(1))
            if visible_residues:
                self._known_residue_ids = visible_residues
            residue_ids = visible_residues or self._known_residue_ids
            branch_id = self._line(prompt, "CURRENT_BRANCH:")
            actions = []
            for index, (fragment, chemical_action, direction) in enumerate(choices):
                residue_id = (
                    residue_ids[index % len(residue_ids)]
                    if residue_ids else "POCKET:UNKNOWN0"
                )
                target = [
                    origin[axis] + 1.5 * direction[axis] for axis in range(3)
                ]
                actions.append({
                    "schema_version": "1.3",
                    "proposal_id": f"R{round_index:02d}-P{index}",
                    "branch_id": branch_id,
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
                        "target_residue_ids": [residue_id],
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
        selected_id = None
        in_candidates = False
        for line in prompt.splitlines():
            if line == "CANDIDATES:":
                in_candidates = True
                continue
            if in_candidates and line.startswith("RULE:"):
                break
            if in_candidates and "|ok=Y|" in line:
                selected_id = line.split("|", 1)[0]
                break
        if selected_id is None:
            directive = (
                "CONTINUE_CURRENT" if round_index < 4 else "TERMINATE_CURRENT"
            )
        else:
            directive = (
                "TERMINATE_SELECTED" if round_index >= 4 else "CONTINUE_SELECTED"
            )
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

    @staticmethod
    def _compact_coordinates(text: str) -> list[tuple[float, float, float]]:
        number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
        matches = re.findall(
            rf"(?:^|;)(?:atoms=)?(\d+):[^@;]+@({number}),({number}),({number})",
            text,
        )
        coordinates_by_index = {
            int(index): (float(x), float(y), float(z))
            for index, x, y, z in matches
        }
        return [
            coordinates_by_index[index] for index in sorted(coordinates_by_index)
        ]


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
        resume_state: DesignState | None = None,
        resume_molecule: MoleculeSnapshot | None = None,
        resume_round_index: int = 0,
        resume_current_report: Mapping[str, Any] | None = None,
        resume_growth_origin: Sequence[float] = (),
        resume_growth_direction: Sequence[float] = (),
        resume_last_selected_action: str = "none",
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
        if resume_state is not None and resume_molecule is not None:
            raise ValueError("resume_state and resume_molecule are mutually exclusive")
        try:
            objective_text = json.dumps(objective, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("objective must be JSON serializable") from exc
        if len(objective_text.encode("utf-8")) > 50_000:
            raise ValueError("objective must be at most 50000 UTF-8 bytes")
        output = Path(output_dir)
        if resume_state is None and resume_molecule is None:
            output.mkdir(parents=True, exist_ok=False)
        else:
            output.mkdir(parents=True, exist_ok=True)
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
        reference_chemistry = chemistry_report(
            context.reference_snapshot,
            reference_mol=context.reference_mol,
            lilly_runner=self.lilly,
        )

        initial_snapshot = self._initial_snapshot(seed_ligand, context.reference_mol)
        initial_state = DesignState(
            branch_id="main",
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
        if resume_molecule is not None:
            resume_state = replace(
                initial_state,
                step=max(0, int(resume_round_index)),
                molecule=resume_molecule,
            )
        pocket_geometry = PocketGeometry(
            atom_numbers=tuple(
                Chem.GetPeriodicTable().GetAtomicNumber(
                    str(atom["element"]).title()
                )
                for atom in atom_metadata
            ),
            coordinates=pocket_coordinates,
            features=targetdiff_protein_features(atom_metadata),
            residue_ids=tuple(
                f"{atom.get('chain_id', '')}:{atom.get('residue_name', '')}"
                f"{atom.get('residue_number', 0)}{atom.get('insertion_code', '')}"
                for atom in atom_metadata
            ),
        )
        refiner: Stage4StructureRefiner | None = None
        if self.config.stage4_enabled:
            refiner = Stage4StructureRefiner(
                self.stage4_config,
                targetdiff_backend=self.targetdiff_backend,
                pocket=pocket_geometry,
            )
        growth_repairer: Stage4StructureRefiner | None = None
        if self.config.stage3_growth_repair_enabled:
            growth_repairer = Stage4StructureRefiner(
                replace(
                    self.stage4_config,
                    enabled=True,
                    targetdiff_enabled=False,
                    reference_conformers=0,
                ),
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
                    growth_repairer=growth_repairer,
                    reference_mol=context.reference_mol,
                    reference_score=float(reference_score.score),
                    receptor_path=receptor_path,
                    box=box,
                    clipped_pdb=clipped_pdb,
                    pocket_geometry=pocket_geometry,
                    reference_coordinates=context.reference_snapshot.coordinates,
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
            "reference_chemistry": reference_chemistry,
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
            sidechain_enabled=self.config.sidechain_enabled,
            sidechain_max_additions=self.config.sidechain_max_additions,
            sidechain_max_attempts=self.config.sidechain_max_additions,
        )
        self.stage3_evaluator.reset()
        result = runner.run(
            initial_state=initial_state,
            prompt_context=prompt_context,
            resume_state=resume_state,
            resume_round_index=resume_round_index,
            resume_current_report=resume_current_report,
            resume_growth_origin=resume_growth_origin,
            resume_growth_direction=resume_growth_direction,
            resume_last_selected_action=resume_last_selected_action,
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
        pocket_geometry: PocketGeometry | None = None,
        reference_coordinates: Sequence[Sequence[float]] = (),
        growth_repairer=None,
    ) -> AllAICandidateResult:
        fragment_catalog_status = (
            action.metadata.get("fragment_catalog_status")
            if isinstance(action.metadata, Mapping)
            else None
        )
        if fragment_catalog_status in {
            "UNKNOWN_ID",
            "UNREGISTERED_SMILES",
        }:
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={
                    "error_code": "FRAGMENT_NOT_IN_CATALOG",
                    "stage3": {
                        "status": "NOT_RUN",
                        "reason": "fragment catalog validation failed",
                    },
                    "pocket_ingress": {
                        "status": "SKIPPED",
                        "reason_code": None,
                        "reason": "not_reached_before_stage3",
                    },
                },
                rejection_codes=("FRAGMENT_NOT_IN_CATALOG",),
            )
        if not _SAFE_PROPOSAL_ID.fullmatch(action.proposal_id):
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={
                    "error": "unsafe proposal_id",
                    "stage3": {
                        "status": "NOT_RUN",
                        "reason": "unsafe proposal id",
                    },
                    "pocket_ingress": {
                        "status": "SKIPPED",
                        "reason_code": None,
                        "reason": "not_reached_before_stage3",
                    },
                },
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
                report={
                    "build": built.to_dict(),
                    "stage3": {
                        "status": "NOT_RUN",
                        "reason": "structure build failed",
                    },
                    "pocket_ingress": {
                        "status": "SKIPPED",
                        "reason_code": None,
                        "reason": "not_reached_before_stage3",
                    },
                },
                rejection_codes=("STRUCTURE_BUILD_FAILED",),
            )
        placement_report: Mapping[str, Any] = {
            "adjusted": False,
            "strategy": "not_initial_scaffold",
        }
        if state.molecule.is_empty and pocket_geometry is not None:
            resolved_snapshot, placement_report = resolve_initial_rigid_pose(
                built.child_state.molecule,
                pocket_geometry,
                reference_coordinates,
            )
            if resolved_snapshot is not built.child_state.molecule:
                built = replace(
                    built,
                    child_state=replace(
                        built.child_state,
                        molecule=resolved_snapshot,
                    ),
                )
        stage3_repair_report: Mapping[str, Any] = {
            "status": "SKIPPED",
            "reason": "not_a_growth_edit",
            "called": False,
        }
        parent_atom_count = len(state.molecule.atom_numbers)
        child_atom_count = len(built.child_state.molecule.atom_numbers)
        if (
            growth_repairer is not None
            and parent_atom_count > 0
            and child_atom_count > parent_atom_count
        ):
            try:
                growth_repair = growth_repairer.repair_growth(
                    built.child_state.molecule,
                    fixed_atom_count=parent_atom_count,
                )
                stage3_repair_report = growth_repair.to_dict()
                if growth_repair.accepted:
                    built = replace(
                        built,
                        child_state=replace(
                            built.child_state,
                            molecule=growth_repair.refined_snapshot,
                        ),
                    )
            except Exception as exc:
                stage3_repair_report = {
                    "status": "FAILED",
                    "called": True,
                    "error": str(exc)[:500],
                }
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
                report={
                    "build": built.to_dict(),
                    "stage3_repair": dict(stage3_repair_report),
                    "stage3": stage3_report,
                    "pocket_ingress": {
                        "status": "SKIPPED",
                        "reason_code": None,
                        "reason": "not_reached_after_stage3_rejection",
                    },
                    "placement": dict(placement_report),
                },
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
                        "stage3_repair": dict(stage3_repair_report),
                        "stage3": stage3_report,
                        "pocket_ingress": {
                            "status": "SKIPPED",
                            "reason_code": None,
                            "reason": "not_reached_after_refinement_rejection",
                        },
                        "refinement": refinement_report,
                        "placement": dict(placement_report),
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
        if self.config.stage4_enabled:
            post_refinement_observation = self.stage3_evaluator.evaluate(
                state,
                action,
                replace(stage3_observation, child_state=candidate_state),
            )
            post_refinement_report = {
                "status": (
                    "PASSED"
                    if post_refinement_observation.is_eligible else "REJECTED"
                ),
                "policy": "revalidate_post_repair_coordinates",
                "tool_results": [
                    item.to_dict()
                    for item in post_refinement_observation.tool_results
                ],
            }
            stage3_report["post_refinement"] = post_refinement_report
            if (
                not post_refinement_observation.is_eligible
                or post_refinement_observation.child_state is None
            ):
                return AllAICandidateResult(
                    proposal_id=action.proposal_id,
                    accepted=False,
                    state=None,
                    report={
                        "stage3": stage3_report,
                        "pocket_ingress": {
                            "status": "SKIPPED",
                            "reason_code": None,
                            "reason": "not_reached_after_post_refinement_rejection",
                        },
                        "stage3_repair": dict(stage3_repair_report),
                        "refinement": refinement_report,
                        "placement": dict(placement_report),
                    },
                    rejection_codes=(
                        "STAGE3_POST_REPAIR_REJECTED",
                    ),
                )
            candidate_state = post_refinement_observation.child_state
        action_metadata = action.metadata if isinstance(action.metadata, Mapping) else {}
        is_sidechain = str(action_metadata.get("phase", "")).upper() == "SIDECHAIN"
        ingress_report: Mapping[str, Any] = {
            "status": "SKIPPED",
            "reason_code": None,
            "reason": "not_a_sidechain_candidate",
        }
        if is_sidechain and self.config.sidechain_ingress_enabled:
            placement_direction = None
            if action.placement_hint is not None:
                placement_direction = action.placement_hint.direction
            if pocket_geometry is None:
                ingress_report = {
                    "status": "REJECT",
                    "reason_code": "SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE",
                    "reason": "pocket geometry is unavailable",
                }
            else:
                ingress_report = check_sidechain_ingress(
                    ligand_atom_numbers=candidate_state.molecule.atom_numbers,
                    ligand_coordinates=candidate_state.molecule.coordinates,
                    pocket=pocket_geometry,
                    parent_atom_count=parent_atom_count,
                    attachment_atom=action.parent_atom,
                    placement_direction=placement_direction,
                    step_A=self.config.sidechain_ingress_step_A,
                    max_distance_A=self.config.sidechain_ingress_max_distance_A,
                    clearance_threshold_A=self.config.sidechain_ingress_clearance_A,
                ).to_dict()
            if ingress_report.get("status") != "PASS":
                return AllAICandidateResult(
                    proposal_id=action.proposal_id,
                    accepted=False,
                    state=None,
                    report={
                        "stage3_repair": dict(stage3_repair_report),
                        "stage3": stage3_report,
                        "refinement": refinement_report,
                        "placement": dict(placement_report),
                        "pocket_ingress": dict(ingress_report),
                    },
                    rejection_codes=(
                        str(ingress_report.get("reason_code"))
                        or "SIDECHAIN_INGRESS_GEOMETRY_UNAVAILABLE",
                    ),
                )
        pocket_clash_report: Mapping[str, Any] = {
            "clash_count": 0,
            "min_vdw_ratio": None,
            "overlap_penalty": 0.0,
            "ratio_threshold": 0.75,
        }
        if pocket_geometry is not None:
            pocket_clash_report = pocket_clash_metrics(
                candidate_state.molecule.atom_numbers,
                candidate_state.molecule.coordinates,
                pocket_geometry,
            )
            if int(pocket_clash_report["clash_count"]) > 0:
                return AllAICandidateResult(
                    proposal_id=action.proposal_id,
                    accepted=False,
                    state=None,
                    report={
                        "stage3_repair": dict(stage3_repair_report),
                        "stage3": stage3_report,
                        "refinement": refinement_report,
                        "placement": dict(placement_report),
                        "pocket_ingress": dict(ingress_report),
                        "pocket_clash": dict(pocket_clash_report),
                    },
                    rejection_codes=("POCKET_CLASH_HARD_REJECTED",),
                )
        candidate_mol = molecule_from_snapshot(candidate_state.molecule)
        if exact_reference_copy(candidate_mol, reference_mol):
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report={
                    "stage3_repair": dict(stage3_repair_report),
                    "stage3": stage3_report,
                    "refinement": refinement_report,
                    "placement": dict(placement_report),
                    "pocket_ingress": dict(ingress_report),
                    "pocket_clash": dict(pocket_clash_report),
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
            failure_report = {
                "stage3_repair": dict(stage3_repair_report),
                "stage3": stage3_report,
                "meeko": prep.to_dict(),
                "refinement": refinement_report,
                "placement": dict(placement_report),
                "pocket_ingress": dict(ingress_report),
                "pocket_clash": dict(pocket_clash_report),
            }
            _write_evaluated_sdf(sdf_path, candidate_mol, failure_report)
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report=failure_report,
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
            failure_report = {
                "stage3_repair": dict(stage3_repair_report),
                "stage3": stage3_report,
                "pose_scoring": score.to_dict(),
                "meeko": prep.to_dict(),
                "refinement": refinement_report,
                "placement": dict(placement_report),
                "pocket_ingress": dict(ingress_report),
                "pocket_clash": dict(pocket_clash_report),
            }
            _write_evaluated_sdf(sdf_path, candidate_mol, failure_report)
            return AllAICandidateResult(
                proposal_id=action.proposal_id,
                accepted=False,
                state=None,
                report=failure_report,
                rejection_codes=(score.error_code or "POSE_SCORE_FAILED",),
            )
        chemistry = chemistry_report(
            candidate_state.molecule,
            reference_mol=reference_mol,
            lilly_runner=self.lilly,
        )
        protein_atoms = parse_protein_pdb(clipped_pdb)
        ligand_atoms = parse_ligand_file(sdf_path)
        interaction_annotation = annotate_native_interactions(
            protein_atoms, ligand_atoms
        )
        pair_records = interaction_annotation.pair_records
        interactions = aggregate_interactions(pair_records, limit=10)
        added_atom_indices = set(range(parent_atom_count, child_atom_count))
        fragment_pairs = tuple(
            record
            for record in pair_records
            if isinstance(record.get("ligand_atom_index"), int)
            and int(record["ligand_atom_index"]) in added_atom_indices
            and float(record.get("distance", float("inf"))) <= 4.0
        )
        fragment_interactions = aggregate_interactions(
            fragment_pairs,
            limit=10,
            minimum_geometry_score=0.15,
            strong_score_threshold=0.20,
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
            "fragment_interactions": list(fragment_interactions),
            "pocket_ingress": dict(ingress_report),
            "structure_energy": chemistry["structure_energy"],
            "lilly": chemistry["lilly"],
            "pains": chemistry["pains"],
            "lipinski": chemistry["lipinski"],
            "reference": chemistry["reference"],
            "stage3_repair": dict(stage3_repair_report),
            "stage3": stage3_report,
            "refinement": refinement_report,
            "placement": dict(placement_report),
            "pocket_clash": dict(pocket_clash_report),
            "meeko": prep.to_dict(),
            "artifact_sha256": {
                # The SDF is rewritten below after all evaluation properties
                # have been attached, so its final hash is filled in after
                # that write rather than hashing the temporary tool-input SDF.
                "candidate_sdf": "",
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
        _write_evaluated_sdf(sdf_path, candidate_mol, report)
        report["artifact_sha256"]["candidate_sdf"] = _sha256(sdf_path)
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
