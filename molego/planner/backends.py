"""Interchangeable planner backends for two-phase molecular decisions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
from typing import Any, Protocol

import torch
import torch.nn as nn
from rdkit import Chem

from ..core.fragment_token import ChemicalAction
from ..design.protocol import (
    ActionObservation,
    BranchDecision,
    BranchDecisionType,
    BuildStatus,
    DesignState,
    GraphOperation,
    MolecularAction,
    ProtocolValidationError,
    ToolStatus,
    Transition,
    operation_for_action,
)


class PlannerBackendError(RuntimeError):
    """A planner backend failed without exposing provider internals."""


class MolecularPlannerBackend(Protocol):
    def reset(self, initial_state: DesignState) -> None: ...

    def propose(
        self,
        state: DesignState,
        history: Sequence[Transition],
        num_proposals: int,
    ) -> list[MolecularAction]: ...

    def decide(
        self,
        state: DesignState,
        observations: Sequence[ActionObservation],
        history: Sequence[Transition],
    ) -> list[BranchDecision]: ...

    def close(self) -> None: ...


class PlannerTransport(Protocol):
    def request(self, phase: str, payload: Mapping[str, Any]) -> Mapping[str, Any] | str: ...


_SENSITIVE_KEYS = {
    "api_key", "authorization", "credential", "credentials", "password",
    "secret", "session_token", "token",
}


def _redact_sensitive(value: Any) -> Any:
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            normalized = key.lower()
            if (
                normalized in _SENSITIVE_KEYS
                or normalized.endswith("_api_key")
                or normalized.endswith("_password")
                or normalized.endswith("_secret")
                or normalized.endswith("_token")
            ):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = _redact_sensitive(item)
        return redacted
    if isinstance(value, list):
        return [_redact_sensitive(item) for item in value]
    return value


class APIPlannerBackend:
    """Provider-neutral backend using an injected structured transport."""

    def __init__(
        self,
        transport: PlannerTransport,
        max_retries: int = 1,
        max_history: int = 50,
        max_response_chars: int = 1_000_000,
    ) -> None:
        if not 0 <= max_retries <= 3:
            raise ValueError("max_retries must be in [0, 3]")
        if not 0 <= max_history <= 1_000:
            raise ValueError("max_history must be in [0, 1000]")
        if not 1_024 <= max_response_chars <= 10_000_000:
            raise ValueError("max_response_chars is outside the safe range")
        self.transport = transport
        self.max_retries = max_retries
        self.max_history = max_history
        self.max_response_chars = max_response_chars
        self.initial_state: DesignState | None = None

    def reset(self, initial_state: DesignState) -> None:
        self.initial_state = initial_state

    def propose(self, state, history, num_proposals):
        if not 1 <= num_proposals <= 100:
            raise PlannerBackendError("num_proposals must be in [1, 100]")
        payload = self._payload(
            "propose", state, history,
            {"num_proposals": num_proposals},
        )

        def parse(data: Mapping[str, Any]) -> list[MolecularAction]:
            self._strict_envelope(data, {"actions"}, "propose")
            actions_data = data.get("actions")
            if not isinstance(actions_data, list):
                raise ProtocolValidationError("actions must be a list")
            if len(actions_data) > num_proposals:
                raise ProtocolValidationError("too many proposed actions")
            actions = [MolecularAction.from_dict(item) for item in actions_data]
            ids = [action.proposal_id for action in actions]
            if len(ids) != len(set(ids)):
                raise ProtocolValidationError("proposal ids must be unique")
            if any(action.branch_id != state.branch_id for action in actions):
                raise ProtocolValidationError("proposal branch_id mismatch")
            return actions

        return self._request_validated("propose", payload, parse)

    def decide(self, state, observations, history):
        payload = self._payload(
            "decide", state, history,
            {"observations": [obs.to_dict() for obs in observations]},
        )
        allowed_ids = {obs.proposal_id for obs in observations}

        def parse(data: Mapping[str, Any]) -> list[BranchDecision]:
            self._strict_envelope(data, {"decisions"}, "decide")
            decisions_data = data.get("decisions")
            if not isinstance(decisions_data, list):
                raise ProtocolValidationError("decisions must be a list")
            decisions = [BranchDecision.from_dict(item) for item in decisions_data]
            ids = [decision.proposal_id for decision in decisions]
            if len(ids) != len(set(ids)):
                raise ProtocolValidationError("decision ids must be unique")
            if any(identifier not in allowed_ids for identifier in ids):
                raise ProtocolValidationError("decision references unknown proposal")
            return decisions

        return self._request_validated("decide", payload, parse)

    def close(self) -> None:
        self.initial_state = None

    def _payload(self, phase, state, history, extra):
        payload = {
            "protocol_version": "1.0",
            "phase": phase,
            "initial_state": (
                self.initial_state.to_dict() if self.initial_state else None
            ),
            "current_state": state.to_dict(),
            "history": [
                transition.to_dict()
                for transition in self._branch_history(state, history)[-self.max_history:]
            ] if self.max_history else [],
            **extra,
        }
        return _redact_sensitive(payload)

    @staticmethod
    def _branch_history(state, history):
        """Keep only the ancestry of one local branch, never sibling context."""
        parent_by_child = {
            observation.child_branch_id: observation.parent_branch_id
            for transition in history
            for observation in transition.observations
            if observation.child_branch_id is not None
        }
        lineage = {state.branch_id}
        parent = state.parent_branch_id
        while parent is not None and parent not in lineage:
            lineage.add(parent)
            parent = parent_by_child.get(parent)
        filtered = []
        for transition in history:
            observations = tuple(
                observation for observation in transition.observations
                if observation.child_branch_id in lineage
            )
            proposal_ids = {item.proposal_id for item in observations}
            proposals = tuple(
                proposal for proposal in transition.proposals
                if proposal.proposal_id in proposal_ids
            )
            decisions = tuple(
                decision for decision in transition.decisions
                if decision.proposal_id in proposal_ids
            )
            parents = tuple(
                parent_state for parent_state in transition.parent_states
                if parent_state.branch_id in lineage
            )
            if observations or proposals or parents:
                filtered.append(Transition(
                    step=transition.step,
                    parent_states=parents,
                    proposals=proposals,
                    observations=observations,
                    decisions=decisions,
                    errors=transition.errors,
                ))
        return filtered

    def _request_validated(self, phase, payload, parser):
        for _ in range(self.max_retries + 1):
            try:
                response = self.transport.request(phase, payload)
                data = self._parse_response(response)
                return parser(data)
            except Exception:
                continue
        raise PlannerBackendError(f"invalid {phase} response after bounded retries")

    def _parse_response(self, response):
        if isinstance(response, str):
            if len(response) > self.max_response_chars:
                raise ProtocolValidationError("provider response is too large")
            data = json.loads(response)
        else:
            data = dict(response)
            if len(json.dumps(data)) > self.max_response_chars:
                raise ProtocolValidationError("provider response is too large")
        if not isinstance(data, dict):
            raise ProtocolValidationError("provider response must be an object")
        return data

    @staticmethod
    def _strict_envelope(data, allowed, phase):
        unknown = set(data) - allowed
        if unknown:
            raise ProtocolValidationError(
                f"{phase} response contains unknown fields: {sorted(unknown)}"
            )


class ObservationEncoder:
    """Convert named evidence into a fixed vector plus presence mask."""

    DEFAULT_METRICS = (
        "qed", "mw", "logp", "tpsa", "conformational_energy",
        "strain_energy", "interaction_score",
    )

    def __init__(self, metric_names: Sequence[str] | None = None) -> None:
        self.metric_names = tuple(metric_names or self.DEFAULT_METRICS)
        if len(self.metric_names) != len(set(self.metric_names)):
            raise ValueError("observation metric names must be unique")

    @property
    def output_dim(self) -> int:
        return 1 + 2 * len(self.metric_names)

    def encode(self, observation: ActionObservation) -> torch.Tensor:
        values: dict[str, float] = {}
        for result in observation.tool_results:
            if result.status != ToolStatus.SUCCESS:
                continue
            for name, measurement in result.measurements.items():
                if isinstance(measurement.value, bool):
                    values[name] = float(measurement.value)
                elif isinstance(measurement.value, (int, float)):
                    values[name] = float(measurement.value)
        numeric = [values.get(name, 0.0) for name in self.metric_names]
        present = [float(name in values) for name in self.metric_names]
        return torch.tensor(
            [float(observation.is_eligible), *numeric, *present],
            dtype=torch.float32,
        )


class CandidateSelectionHead(nn.Module):
    """Uncalibrated compatibility head reserved for Stage-2C training."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(input_dim, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.score(features).squeeze(-1)


class LocalARPlannerBackend:
    """Compatibility adapter for the current local autoregressive generator."""

    def __init__(
        self,
        planner: Any,
        runtime_context_provider: Callable[[DesignState], Mapping[str, Any]],
        fragment_resolver: Callable[[int], str | None],
        max_keep: int = 2,
        observation_encoder: ObservationEncoder | None = None,
        selection_head: CandidateSelectionHead | None = None,
    ) -> None:
        if max_keep < 1:
            raise ValueError("max_keep must be positive")
        self.planner = planner
        self.fragment_generator = getattr(planner, "fragment_generator", planner)
        if not callable(getattr(self.fragment_generator, "generate_step", None)):
            raise TypeError("local planner must expose generate_step")
        self.runtime_context_provider = runtime_context_provider
        self.fragment_resolver = fragment_resolver
        self.max_keep = max_keep
        self.encoder = observation_encoder or ObservationEncoder()
        self.selection_head = selection_head or CandidateSelectionHead(
            self.encoder.output_dim
        )
        self._proposal_counter = 0

    def reset(self, initial_state: DesignState) -> None:
        self._proposal_counter = 0

    def propose(self, state, history, num_proposals):
        runtime = dict(self.runtime_context_provider(state))
        required = {"memory", "seq_tokens", "prev_action_id"}
        if not required.issubset(runtime):
            raise PlannerBackendError("local runtime context is incomplete")
        proposals: list[MolecularAction] = []
        seen: set[tuple[Any, ...]] = set()
        max_attempts = max(num_proposals, num_proposals * 3)
        for _ in range(max_attempts):
            if len(proposals) >= num_proposals:
                break
            result = self.fragment_generator.generate_step(
                memory=runtime["memory"],
                current_seq=list(runtime["seq_tokens"]),
                prev_action_id=int(runtime["prev_action_id"]),
                hotspot_type=int(runtime.get("hotspot_type", 0)),
                hotspot_intensity=float(runtime.get("hotspot_intensity", 0.5)),
                current_energy=float(runtime.get("current_energy", 0.0)),
                current_score=float(runtime.get("current_score", 0.0)),
                temperature=float(runtime.get("temperature", 1.0)),
                top_p=float(runtime.get("top_p", 0.9)),
            )
            action = self._action_from_result(state, result)
            if action is None:
                continue
            key = (
                action.chemical_action, action.operation, action.parent_atom,
                action.secondary_atom, action.fragment_smiles,
                action.replacement_atomic_num, action.target_ring_atoms,
            )
            if key in seen:
                continue
            seen.add(key)
            proposals.append(action)
        return proposals

    def decide(self, state, observations, history):
        terminal_ids = {
            obs.proposal_id
            for obs in observations
            if obs.is_terminal_eligible
        }
        eligible = [obs for obs in observations if obs.is_eligible]
        if eligible:
            batch = torch.stack([self.encoder.encode(obs) for obs in eligible])
            with torch.no_grad():
                scores = self.selection_head(batch).tolist()
            ranked = sorted(
                zip(scores, range(len(eligible)), eligible),
                key=lambda item: (-item[0], item[1]),
            )
            keep_ids = {
                item[2].proposal_id for item in ranked[:self.max_keep]
            }
        else:
            keep_ids = set()

        decisions = []
        for observation in observations:
            if observation.proposal_id in terminal_ids:
                decision = BranchDecisionType.KEEP_TERMINATE
            elif observation.proposal_id in keep_ids:
                decision = BranchDecisionType.KEEP_CONTINUE
            else:
                decision = BranchDecisionType.DROP
            decisions.append(
                BranchDecision(
                    proposal_id=observation.proposal_id,
                    decision=decision,
                    reason="uncalibrated local compatibility selector",
                )
            )
        return decisions

    def close(self) -> None:
        return None

    def _action_from_result(self, state, result) -> MolecularAction | None:
        try:
            chemical_action = list(ChemicalAction)[int(result["action_id"])]
        except (IndexError, KeyError, TypeError, ValueError):
            return None
        operation = operation_for_action(chemical_action)
        fragment_id = int(result.get("fragment_id", 0))
        fragment_smiles = self.fragment_resolver(fragment_id)
        n_atoms = len(state.molecule.atom_numbers)
        raw_site = result.get("attachment_site")
        site = int(raw_site) if raw_site is not None else 0
        parent_atom = None if n_atoms == 0 else site % n_atoms
        bond_type = int(result.get("bond_type", 1))
        if bond_type not in (1, 2, 3, 4):
            bond_type = bond_type % 4 + 1
        secondary_atom = None
        replacement_atomic_num = None
        target_ring_atoms: tuple[int, ...] = ()

        if operation in {
            GraphOperation.ATTACH_FRAGMENT,
            GraphOperation.SPIRO_CONNECT,
        } and n_atoms:
            candidates = state.molecule.attachment_atoms
            if not candidates:
                return None
            if raw_site is None:
                parent_atom = candidates[0]
            elif site in candidates:
                parent_atom = site
            else:
                return None

        if operation == GraphOperation.CLOSE_RING:
            candidates = state.molecule.attachment_atoms
            if len(candidates) < 2:
                return None
            parent_atom, secondary_atom = candidates[:2]
        elif operation == GraphOperation.REPLACE_ATOM:
            if parent_atom is None or not fragment_smiles:
                return None
            fragment_mol = Chem.MolFromSmiles(fragment_smiles)
            if fragment_mol is None or not fragment_mol.GetNumAtoms():
                return None
            replacement_atomic_num = fragment_mol.GetAtomWithIdx(0).GetAtomicNum()
        elif operation == GraphOperation.FUSE_RING:
            if not fragment_smiles or not state.molecule.canonical_smiles:
                return None
            parent_mol = Chem.MolFromSmiles(state.molecule.canonical_smiles)
            rings = parent_mol.GetRingInfo().BondRings() if parent_mol else ()
            if not rings:
                return None
            bond = parent_mol.GetBondWithIdx(rings[0][0])
            target_ring_atoms = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        elif operation == GraphOperation.SPIRO_CONNECT:
            if parent_atom is None or not fragment_smiles:
                return None
        elif operation == GraphOperation.ATTACH_FRAGMENT and not fragment_smiles:
            return None

        proposal_id = (
            f"P_{state.branch_id}_{state.step}_{self._proposal_counter:04d}"
        )
        self._proposal_counter += 1
        target_hotspot = next(
            (
                hotspot.hotspot_id for hotspot in state.pocket.hotspots
                if not hotspot.is_satisfied
            ),
            None,
        )
        return MolecularAction(
            proposal_id=proposal_id,
            branch_id=state.branch_id,
            chemical_action=chemical_action,
            operation=operation,
            target_hotspot_id=target_hotspot,
            parent_atom=parent_atom,
            secondary_atom=secondary_atom,
            fragment_id=str(fragment_id) if fragment_smiles else None,
            fragment_smiles=fragment_smiles,
            fragment_atom=0,
            bond_type=bond_type,
            replacement_atomic_num=replacement_atomic_num,
            target_ring_atoms=target_ring_atoms,
            metadata={
                "fragment_probability": float(result.get("fragment_prob", 0.0)),
                "selection_calibrated": False,
            },
        )


class ScriptedPlannerBackend:
    """Deterministic backend for tests and non-scientific integration smoke."""

    def __init__(self, propose_fn: Callable, decide_fn: Callable) -> None:
        self.propose_fn = propose_fn
        self.decide_fn = decide_fn

    def reset(self, initial_state: DesignState) -> None:
        return None

    def propose(self, state, history, num_proposals):
        actions = list(self.propose_fn(state, history, num_proposals))
        return [MolecularAction.from_dict(action.to_dict()) for action in actions]

    def decide(self, state, observations, history):
        decisions = list(self.decide_fn(state, observations, history))
        return [BranchDecision.from_dict(decision.to_dict()) for decision in decisions]

    def close(self) -> None:
        return None
