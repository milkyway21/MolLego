"""World-model-conditioned entry point for protocol design episodes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from rdkit import Chem

from ..constructor.action_executor import (
    MolecularActionExecutor,
    snapshot_from_mol,
)
from ..constructor.structure_refiner import (
    PocketGeometry,
    Stage4RefinementConfig,
    Stage4StructureRefiner,
    TargetDiffRefinementBackend,
)
from ..design.episode import DesignEpisode, EpisodeRunner
from ..design.evaluation import EvaluationScheduler, EvaluationTool
from ..design.protocol import (
    DesignState,
    HotspotSnapshot,
    InteractionOpportunitySnapshot,
    MoleculeSnapshot,
    PocketContext,
)
from ..core.interaction_types import (
    InteractionFamily,
    LigandRole,
    OpportunityStatus,
)
from ..planner.backends import LocalARPlannerBackend, MolecularPlannerBackend
from ..planner.architect_backend import ArchitectPlannerBackend
from ..planner.architect_vocab import ArchitectVocabulary


_INTERACTION_TYPES = (
    "HBOND_DONOR",
    "HBOND_ACCEPTOR",
    "HYDROPHOBIC",
    "PI_STACKING",
    "IONIC",
    "CATION_PI",
    "METAL_OR_HALOGEN",
)

_CAVITY_ROLES = (
    LigandRole.HBOND_DONOR,
    LigandRole.HBOND_ACCEPTOR,
    LigandRole.HYDROPHOBIC,
    LigandRole.AROMATIC,
    LigandRole.CATION,
    LigandRole.ANION,
    LigandRole.CATION,
    LigandRole.AROMATIC,
    LigandRole.METAL_COORDINATOR,
    LigandRole.HALOGEN_DONOR,
)

_ROLE_FAMILIES = (
    InteractionFamily.DIRECT_HBOND,
    InteractionFamily.DIRECT_HBOND,
    InteractionFamily.HYDROPHOBIC_PACKING,
    InteractionFamily.PI_STACKING,
    InteractionFamily.SALT_BRIDGE,
    InteractionFamily.SALT_BRIDGE,
    InteractionFamily.CATION_PI,
    InteractionFamily.CATION_PI,
    InteractionFamily.METAL_COORDINATION,
    InteractionFamily.HALOGEN_BOND,
)


def pocket_context_from_world_model(
    output: Mapping[str, torch.Tensor],
    pocket_id: str,
    supervision_capabilities: Mapping[str, bool] | None = None,
) -> PocketContext:
    """Serialize the first sample's learned pocket prior without tensors."""
    top_indices = output.get("top_hotspot_indices")
    interaction_types = output.get("interaction_types")
    coords = output.get("coords")
    intensity = output.get("intensity")
    priority_scores = output.get("priority")
    hotspots: list[HotspotSnapshot] = []
    if top_indices is not None and interaction_types is not None and coords is not None:
        indices = top_indices[0].detach().cpu().tolist()
        atom_count = interaction_types.shape[1]
        seen: set[int] = set()
        for raw_index in indices:
            index = int(raw_index)
            if index < 0 or index >= atom_count or index in seen:
                continue
            seen.add(index)
            type_index = int(interaction_types[0, index].argmax().item())
            hotspot_type = _INTERACTION_TYPES[type_index]
            position = tuple(
                float(value) for value in coords[0, index].detach().cpu().tolist()
            )
            score_source = (
                priority_scores if priority_scores is not None else intensity
            )
            if score_source is not None:
                priority = float(
                    score_source[0, index].detach().cpu().item()
                )
                priority = max(0.0, min(1.0, priority))
            else:
                priority = 1.0 / (len(hotspots) + 1)
            metadata: dict[str, Any] = {"pocket_atom_index": index}
            if intensity is not None:
                metadata["interaction_intensity"] = float(
                    intensity[0, index].detach().cpu().item()
                )
            hotspots.append(
                HotspotSnapshot(
                    hotspot_id=f"H{index}",
                    hotspot_type=hotspot_type,
                    position=position,
                    priority=priority,
                    metadata=metadata,
                )
            )
    opportunities: list[InteractionOpportunitySnapshot] = []
    anchor_indices = output.get("top_anchor_indices")
    query_coords = output.get("query_coords")
    role_logits = output.get("query_interaction_logits")
    family_logits = output.get("query_family_logits")
    directions = output.get("query_direction")
    if all(
        value is not None
        for value in (
            anchor_indices,
            query_coords,
            role_logits,
            family_logits,
            directions,
        )
    ):
        query_count = int(query_coords.shape[1])
        seen_queries: set[int] = set()
        for raw_index in anchor_indices[0].detach().cpu().tolist():
            index = int(raw_index)
            if index < 0 or index >= query_count or index in seen_queries:
                continue
            seen_queries.add(index)
            direction = directions[0, index].detach().cpu()
            if float(torch.linalg.vector_norm(direction)) <= 1e-8:
                continue
            direction = torch.nn.functional.normalize(direction, dim=0)
            role_index = int(role_logits[0, index].argmax().item())
            family_enabled = (
                supervision_capabilities is None
                or supervision_capabilities.get("interaction_family", False)
            )
            family = (
                list(InteractionFamily)[
                    int(family_logits[0, index].argmax().item())
                ]
                if family_enabled
                else _ROLE_FAMILIES[role_index]
            )
            anchor_logits = output.get("query_anchor_logits")
            probability = (
                float(anchor_logits[0, index].sigmoid().item())
                if anchor_logits is not None
                else 0.5
            )
            geometry = output.get("query_geometry")
            preferred_geometry: dict[str, Any] = {}
            if geometry is not None:
                values = geometry[0, index].detach().cpu().tolist()
                preferred_geometry = {
                    "distance_A": float(values[0]),
                    "alignment_cosine": float(values[1]),
                    "lateral_offset_A": float(values[2]),
                }
            utility_enabled = (
                supervision_capabilities is None
                or supervision_capabilities.get("xp_local_utility", False)
            )
            utility_mean = (
                output.get("query_xp_utility_mean") if utility_enabled else None
            )
            utility_logvar = (
                output.get("query_xp_utility_logvar") if utility_enabled else None
            )
            state_satisfaction = output.get("state_satisfaction_logits")
            state_blocked = output.get("state_blocked_logits")
            status = OpportunityStatus.UNSATISFIED
            if state_blocked is not None and float(
                state_blocked[0, index].sigmoid().item()
            ) >= 0.5:
                status = OpportunityStatus.BLOCKED
            elif state_satisfaction is not None and float(
                state_satisfaction[0, index].sigmoid().item()
            ) >= 0.5:
                status = OpportunityStatus.SATISFIED
            query_inputs = output.get("query_input_features")
            free_radius = (
                float(query_inputs[0, index, 0].item())
                if query_inputs is not None
                else None
            )
            opportunities.append(
                InteractionOpportunitySnapshot(
                    opportunity_id=f"O{index}",
                    interaction_family=family,
                    required_ligand_role=_CAVITY_ROLES[role_index],
                    position=tuple(
                        float(value)
                        for value in query_coords[0, index].detach().cpu().tolist()
                    ),
                    direction=tuple(float(value) for value in direction.tolist()),
                    probability=max(0.0, min(1.0, probability)),
                    preferred_geometry=preferred_geometry,
                    expected_xp_utility_mean=(
                        float(utility_mean[0, index].item())
                        if utility_mean is not None
                        else None
                    ),
                    expected_xp_utility_std=(
                        float(
                            torch.exp(0.5 * utility_logvar[0, index]).item()
                        )
                        if utility_logvar is not None
                        else None
                    ),
                    status=status,
                    free_radius_A=free_radius,
                    evidence={
                        "source": "stage1_model",
                        "calibrated": False,
                        "query_index": index,
                        "xp_utility_semantics": (
                            "NEGATIVE_LOCAL_SCORE_ATTRIBUTION"
                            if utility_mean is not None
                            else None
                        ),
                    },
                )
            )
    return PocketContext(
        pocket_id=pocket_id,
        hotspots=tuple(hotspots),
        opportunities=tuple(opportunities),
        metadata={"semantics": "ligand_defined_pocket_interaction_prior"},
    )


class AutoregressiveDesignPipeline:
    """Create a pocket context once, then run the shared design environment."""

    def __init__(
        self,
        world_model: torch.nn.Module,
        backend_factory: Callable[
            [Mapping[str, torch.Tensor]], MolecularPlannerBackend
        ],
        evaluation_tools: Sequence[EvaluationTool],
        device: str = "cuda",
        max_steps: int = 20,
        max_active_branches: int = 8,
        max_total_proposals: int = 200,
        proposals_per_branch: int = 3,
        tier_budgets: Mapping[int, int] | None = None,
        transcript_filename: str = "generation_trace.jsonl",
        stage4_config: Stage4RefinementConfig | None = None,
        stage4_targetdiff_backend: TargetDiffRefinementBackend | None = None,
    ) -> None:
        self.world_model = world_model.to(device)
        self.backend_factory = backend_factory
        self.evaluation_tools = tuple(evaluation_tools)
        self.device = device
        self.max_steps = max_steps
        self.max_active_branches = max_active_branches
        self.max_total_proposals = max_total_proposals
        self.proposals_per_branch = proposals_per_branch
        self.tier_budgets = dict(tier_budgets or {})
        self.transcript_filename = transcript_filename
        self.stage4_config = stage4_config or Stage4RefinementConfig()
        self.stage4_targetdiff_backend = stage4_targetdiff_backend

    @torch.no_grad()
    def run(
        self,
        atom_types: torch.Tensor,
        coords: torch.Tensor,
        features: torch.Tensor,
        initial_smiles: str | None,
        pocket_id: str,
        episode_id: str,
        mask: torch.Tensor | None = None,
        output_dir: str | Path | None = None,
        pocket_atom_numbers: torch.Tensor | None = None,
        pocket_refinement_features: torch.Tensor | None = None,
        query_coords: torch.Tensor | None = None,
        query_features: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
    ) -> DesignEpisode:
        atom_types, coords, features, mask = self._as_single_batch(
            atom_types, coords, features, mask
        )
        self.world_model.eval()
        model_kwargs: dict[str, torch.Tensor] = {}
        if query_coords is not None:
            if query_coords.dim() == 2:
                query_coords = query_coords.unsqueeze(0)
            if query_features is None:
                query_features = torch.zeros(
                    *query_coords.shape[:2], 1, dtype=features.dtype
                )
            elif query_features.dim() == 2:
                query_features = query_features.unsqueeze(0)
            if query_mask is not None and query_mask.dim() == 1:
                query_mask = query_mask.unsqueeze(0)
            if query_coords.shape[:1] != (1,) or query_coords.shape[-1] != 3:
                raise ValueError("query_coords must describe one pocket")
            if query_features.shape[:2] != query_coords.shape[:2]:
                raise ValueError("query feature shape is inconsistent")
            if query_mask is not None and query_mask.shape != query_coords.shape[:2]:
                raise ValueError("query mask shape is inconsistent")
            model_kwargs = {
                "query_coords": query_coords.to(self.device),
                "query_features": query_features.to(self.device),
            }
            if query_mask is not None:
                model_kwargs["query_mask"] = query_mask.to(self.device)
        output = self.world_model(
            atom_types.to(self.device),
            coords.to(self.device),
            features.to(self.device),
            mask.to(self.device) if mask is not None else None,
            **model_kwargs,
        )
        pocket = pocket_context_from_world_model(
            output,
            pocket_id,
            supervision_capabilities=getattr(
                self.world_model, "stage1_supervision_capabilities", None
            ),
        )
        if initial_smiles:
            mol = Chem.MolFromSmiles(initial_smiles)
            if mol is None:
                raise ValueError("initial_smiles cannot be parsed by RDKit")
            molecule = snapshot_from_mol(mol)
        else:
            molecule = MoleculeSnapshot()
        initial_state = DesignState(
            branch_id="B00",
            step=0,
            molecule=molecule,
            pocket=pocket,
            metadata={
                "seq_tokens": [0],
                "prev_action_id": 0,
                "world_model_feedback_calibrated": False,
            },
        )
        pocket_geometry = self._pocket_geometry(
            pocket_atom_numbers,
            coords,
            pocket_refinement_features if pocket_refinement_features is not None else features,
            mask,
        )
        stage4_refiner = Stage4StructureRefiner(
            self.stage4_config,
            targetdiff_backend=self.stage4_targetdiff_backend,
            pocket=pocket_geometry,
        )
        runner = EpisodeRunner(
            planner=self.backend_factory(output),
            executor=MolecularActionExecutor(),
            evaluator=EvaluationScheduler(
                self.evaluation_tools, tier_budgets=self.tier_budgets
            ),
            max_steps=self.max_steps,
            max_active_branches=self.max_active_branches,
            max_total_proposals=self.max_total_proposals,
            proposals_per_branch=self.proposals_per_branch,
            output_dir=output_dir,
            transcript_filename=self.transcript_filename,
            terminal_state_processor=stage4_refiner.refine_state,
        )
        return runner.run(initial_state, episode_id=episode_id)

    @staticmethod
    def _pocket_geometry(
        atom_numbers: torch.Tensor | None,
        coords: torch.Tensor,
        features: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> PocketGeometry | None:
        if atom_numbers is None:
            return None
        if atom_numbers.dim() == 1:
            atom_numbers = atom_numbers.unsqueeze(0)
        if features.dim() == 2:
            features = features.unsqueeze(0)
        if atom_numbers.shape != coords.shape[:2]:
            raise ValueError("pocket_atom_numbers shape is inconsistent")
        if features.shape[:2] != coords.shape[:2]:
            raise ValueError("pocket refinement feature shape is inconsistent")
        valid = (
            mask[0].detach().cpu().bool()
            if mask is not None
            else torch.ones(coords.shape[1], dtype=torch.bool)
        )
        numbers = atom_numbers[0].detach().cpu()[valid].tolist()
        positions = coords[0].detach().cpu()[valid].tolist()
        feature_rows = features[0].detach().cpu()[valid].tolist()
        return PocketGeometry(
            atom_numbers=tuple(int(value) for value in numbers),
            coordinates=tuple(
                tuple(float(value) for value in row) for row in positions
            ),
            features=tuple(
                tuple(float(value) for value in row) for row in feature_rows
            ),
        )

    @staticmethod
    def _as_single_batch(atom_types, coords, features, mask):
        if atom_types.dim() == 1:
            atom_types = atom_types.unsqueeze(0)
        if coords.dim() == 2:
            coords = coords.unsqueeze(0)
        if features.dim() == 2:
            features = features.unsqueeze(0)
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if atom_types.shape[0] != 1:
            raise ValueError("design protocol currently accepts one pocket per episode")
        if coords.shape[:2] != atom_types.shape or features.shape[:2] != atom_types.shape:
            raise ValueError("pocket tensor shapes are inconsistent")
        if mask is not None and mask.shape != atom_types.shape:
            raise ValueError("pocket mask shape is inconsistent")
        return atom_types, coords, features, mask


def make_local_ar_backend_factory(
    planner: Any,
    fragment_vocab: Any,
    temperature: float = 1.0,
    top_p: float = 0.9,
    max_keep: int = 2,
) -> Callable[[Mapping[str, torch.Tensor]], LocalARPlannerBackend]:
    """Bind cached world-model tensors to the legacy local AR adapter."""
    by_id = {
        token.token_id: token.smiles for token in fragment_vocab.tokens.values()
    }

    def factory(output: Mapping[str, torch.Tensor]) -> LocalARPlannerBackend:
        def runtime_context(state: DesignState) -> Mapping[str, Any]:
            hotspot_type = 0
            remaining = next(
                (
                    hotspot for hotspot in state.pocket.hotspots
                    if not hotspot.is_satisfied
                ),
                None,
            )
            if remaining is not None:
                hotspot_type = {
                    "HBOND_DONOR": 1,
                    "HBOND_ACCEPTOR": 2,
                    "HYDROPHOBIC": 3,
                    "PI_STACKING": 4,
                    "IONIC": 5,
                    "CATION_PI": 6,
                    "METAL_OR_HALOGEN": 7,
                }.get(remaining.hotspot_type, 0)
            return {
                "memory": output["node_features"],
                "seq_tokens": state.metadata.get("seq_tokens", [0]),
                "prev_action_id": state.metadata.get("prev_action_id", 0),
                "hotspot_type": hotspot_type,
                "hotspot_intensity": remaining.priority if remaining else 0.5,
                "current_energy": state.molecule.properties.get(
                    "conformational_energy", 0.0
                ),
                "current_score": state.molecule.properties.get(
                    "interaction_score", 0.0
                ),
                "temperature": temperature,
                "top_p": top_p,
            }

        return LocalARPlannerBackend(
            planner=planner,
            runtime_context_provider=runtime_context,
            fragment_resolver=by_id.get,
            max_keep=max_keep,
        )

    return factory


def make_architect_backend_factory(
    planner: Any,
    vocabulary: ArchitectVocabulary,
    temperature: float = 1.0,
    top_p: float = 0.9,
    max_keep: int = 2,
) -> Callable[[Mapping[str, torch.Tensor]], ArchitectPlannerBackend]:
    """Bind Stage-1 memory to Architect's structured multi-candidate backend."""

    def factory(output: Mapping[str, torch.Tensor]) -> ArchitectPlannerBackend:
        def runtime_context(state: DesignState) -> Mapping[str, Any]:
            remaining_opportunity = next(
                (
                    opportunity
                    for opportunity in state.pocket.opportunities
                    if opportunity.status == OpportunityStatus.UNSATISFIED
                ),
                None,
            )
            remaining = next(
                (
                    hotspot for hotspot in state.pocket.hotspots
                    if not hotspot.is_satisfied
                ),
                None,
            )
            hotspot_type = {
                "HBOND_DONOR": 1,
                "HBOND_ACCEPTOR": 2,
                "HYDROPHOBIC": 3,
                "PI_STACKING": 4,
                "IONIC": 5,
                "CATION_PI": 6,
                "METAL_OR_HALOGEN": 7,
            }.get(remaining.hotspot_type, 0) if remaining else 0
            if remaining_opportunity is not None:
                hotspot_type = {
                    LigandRole.HBOND_DONOR: 1,
                    LigandRole.HBOND_ACCEPTOR: 2,
                    LigandRole.HYDROPHOBIC: 3,
                    LigandRole.AROMATIC: 4,
                    LigandRole.CATION: 5,
                    LigandRole.ANION: 5,
                    LigandRole.METAL_COORDINATOR: 7,
                    LigandRole.HALOGEN_DONOR: 7,
                    LigandRole.WATER_BRIDGE_DONOR: 1,
                    LigandRole.WATER_BRIDGE_ACCEPTOR: 2,
                }[remaining_opportunity.required_ligand_role]
            return {
                "memory": output["node_features"],
                "hotspot_type": hotspot_type,
                "hotspot_intensity": (
                    remaining_opportunity.probability
                    if remaining_opportunity is not None
                    else (remaining.priority if remaining else 0.5)
                ),
                "target_opportunity_ids": (
                    (remaining_opportunity.opportunity_id,)
                    if remaining_opportunity is not None
                    else ()
                ),
                "temperature": temperature,
                "top_p": top_p,
            }

        return ArchitectPlannerBackend(
            planner=planner,
            vocabulary=vocabulary,
            runtime_context_provider=runtime_context,
            max_keep=max_keep,
        )

    return factory
