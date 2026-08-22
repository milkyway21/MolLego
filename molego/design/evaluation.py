"""Tiered, source-preserving candidate evaluation tools."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Mapping, Protocol, Sequence

from rdkit import Chem, rdBase

from ..constructor.constraint_engine import GeometryEnergyConstraintEngine
from ..utils.chem_utils import compute_molecular_descriptors
from .protocol import (
    ActionObservation,
    BuildStatus,
    DesignState,
    Measurement,
    MolecularAction,
    MoleculeSnapshot,
    ToolResult,
    ToolStatus,
)


class ToolDependencyUnavailable(RuntimeError):
    """An optional evaluator cannot run in the current environment."""


@dataclass(frozen=True)
class ToolEvaluationOutcome:
    """Measurements plus a deterministic candidate-admission verdict."""

    measurements: Mapping[str, Measurement]
    candidate_accepted: bool = True
    rejection_code: str | None = None
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_accepted, bool):
            raise TypeError("candidate_accepted must be a boolean")
        if not self.candidate_accepted and not self.rejection_code:
            raise ValueError("rejected outcome requires rejection_code")
        if self.candidate_accepted and self.rejection_code is not None:
            raise ValueError("accepted outcome must not include rejection_code")
        if not isinstance(self.details, Mapping):
            raise TypeError("outcome details must be a mapping")


class EvaluationTool(Protocol):
    name: str
    version: str
    tier: int
    required: bool

    def evaluate(
        self,
        parent_state: DesignState,
        action: MolecularAction,
        child_state: DesignState,
    ) -> Mapping[str, Measurement] | ToolEvaluationOutcome: ...


class RDKitStructureTool:
    name = "rdkit_structure"
    version = rdBase.rdkitVersion
    tier = 0

    def __init__(self, required: bool = True) -> None:
        self.required = required

    def evaluate(self, parent_state, action, child_state):
        smiles = child_state.molecule.canonical_smiles
        mol = Chem.MolFromSmiles(smiles or "")
        if mol is None:
            raise ValueError("candidate cannot be parsed")
        Chem.SanitizeMol(mol)
        fragments = Chem.GetMolFrags(mol)
        return {
            "is_valid": Measurement(value=True),
            "num_atoms": Measurement(value=mol.GetNumAtoms(), unit="count"),
            "num_components": Measurement(value=len(fragments), unit="count"),
        }


class RDKitPropertiesTool:
    name = "rdkit_properties"
    version = rdBase.rdkitVersion
    tier = 0

    def __init__(self, required: bool = True) -> None:
        self.required = required

    _UNITS = {
        "mw": "Da",
        "logp": None,
        "qed": None,
        "hba": "count",
        "hbd": "count",
        "rotatable_bonds": "count",
        "tpsa": "A^2",
        "num_rings": "count",
    }

    def evaluate(self, parent_state, action, child_state):
        smiles = child_state.molecule.canonical_smiles
        if not smiles:
            raise ValueError("candidate has no SMILES")
        descriptors = compute_molecular_descriptors(smiles)
        return {
            name: Measurement(value=value, unit=self._UNITS.get(name))
            for name, value in descriptors.items()
        }


class GeometryConstraintTool:
    name = "geometry_constraints"
    version = "1"
    tier = 1

    def __init__(
        self,
        engine: GeometryEnergyConstraintEngine | None = None,
        required: bool = True,
    ) -> None:
        self.engine = engine or GeometryEnergyConstraintEngine()
        self.required = required

    def evaluate(self, parent_state, action, child_state):
        snapshot = child_state.molecule
        if not snapshot.coordinates:
            raise ToolDependencyUnavailable("candidate has no 3D coordinates")
        import torch

        result = self.engine.validate(
            atom_types=list(snapshot.atom_numbers),
            coords=torch.tensor(snapshot.coordinates, dtype=torch.float32),
            bonds=list(snapshot.bonds),
        )
        return ToolEvaluationOutcome(
            measurements={
                "is_valid": Measurement(value=result.is_valid),
                "conformational_energy": Measurement(
                    value=result.conformational_energy, unit="arb"
                ),
                "strain_energy": Measurement(
                    value=result.strain_energy, unit="arb"
                ),
                "violation_count": Measurement(
                    value=len(result.violations), unit="count"
                ),
            },
            candidate_accepted=result.is_valid,
            rejection_code=(
                None if result.is_valid else "GEOMETRY_CONSTRAINT_VIOLATION"
            ),
            details={
                "violations": list(result.violations),
                "passed_checks": result.passed_checks,
                "total_checks": result.total_checks,
            },
        )


class EvaluationScheduler:
    """Run configured tools in deterministic tier order with bounded budgets."""

    def __init__(
        self,
        tools: Sequence[EvaluationTool],
        tier_budgets: Mapping[int, int] | None = None,
    ) -> None:
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError("evaluation tool names must be unique")
        self.tools = tuple(sorted(tools, key=lambda tool: tool.tier))
        self.tier_budgets = dict(tier_budgets or {})
        if any(tier < 0 or budget < 0 for tier, budget in self.tier_budgets.items()):
            raise ValueError("tier budgets must be non-negative")
        self._tier_usage: dict[int, int] = {}

    def reset(self) -> None:
        """Reset per-episode tool budgets."""
        self._tier_usage = {}

    def evaluate(
        self,
        parent_state: DesignState,
        action: MolecularAction,
        observation: ActionObservation,
    ) -> ActionObservation:
        return self.evaluate_batch([(parent_state, action, observation)])[0]

    def evaluate_batch(
        self,
        candidates: Sequence[
            tuple[DesignState, MolecularAction, ActionObservation]
        ],
    ) -> list[ActionObservation]:
        output: list[ActionObservation] = []
        for parent, action, observation in candidates:
            results = list(observation.tool_results)
            required_failed = False
            if observation.build_status not in {
                BuildStatus.SUCCESS,
                BuildStatus.TERMINATED,
            }:
                output.append(observation)
                continue

            for tool in self.tools:
                budget = self.tier_budgets.get(tool.tier)
                used = self._tier_usage.get(tool.tier, 0)
                if required_failed:
                    results.append(self._skipped(tool, ToolStatus.SKIPPED_DEPENDENCY))
                    continue
                if budget is not None and used >= budget:
                    results.append(self._skipped(tool, ToolStatus.SKIPPED_BUDGET))
                    if tool.required:
                        required_failed = True
                    continue
                self._tier_usage[tool.tier] = used + 1
                result = self._run_tool(tool, parent, action, observation.child_state)
                results.append(result)
                if tool.required and (
                    result.status != ToolStatus.SUCCESS
                    or not result.candidate_accepted
                ):
                    required_failed = True

            updated = replace(observation, tool_results=tuple(results))
            updated = self._apply_property_evidence(parent, updated)
            output.append(updated)
        return output

    @staticmethod
    def _run_tool(tool, parent_state, action, child_state) -> ToolResult:
        start = perf_counter()
        try:
            raw_outcome = tool.evaluate(parent_state, action, child_state)
            if isinstance(raw_outcome, ToolEvaluationOutcome):
                measurements = dict(raw_outcome.measurements)
                candidate_accepted = raw_outcome.candidate_accepted
                rejection_code = raw_outcome.rejection_code
                details = dict(raw_outcome.details)
            else:
                measurements = dict(raw_outcome)
                candidate_accepted = True
                rejection_code = None
                details = {}
            return ToolResult(
                tool_name=tool.name,
                tool_version=tool.version,
                tier=tool.tier,
                status=ToolStatus.SUCCESS,
                is_required=tool.required,
                candidate_accepted=candidate_accepted,
                rejection_code=rejection_code,
                measurements=measurements,
                duration_ms=(perf_counter() - start) * 1000.0,
                details=details,
            )
        except ToolDependencyUnavailable:
            status = ToolStatus.SKIPPED_DEPENDENCY
            error_code = "DEPENDENCY_UNAVAILABLE"
            error_message = "tool dependency is unavailable"
        except Exception:
            status = ToolStatus.FAILED
            error_code = "TOOL_EXECUTION_FAILED"
            error_message = "tool evaluation failed"
        return ToolResult(
            tool_name=tool.name,
            tool_version=tool.version,
            tier=tool.tier,
            status=status,
            is_required=tool.required,
            duration_ms=(perf_counter() - start) * 1000.0,
            error_code=error_code,
            error_message=error_message,
        )

    @staticmethod
    def _skipped(tool, status: ToolStatus) -> ToolResult:
        code = (
            "EVALUATION_BUDGET_EXHAUSTED"
            if status == ToolStatus.SKIPPED_BUDGET
            else "REQUIRED_GATE_NOT_PASSED"
        )
        return ToolResult(
            tool_name=tool.name,
            tool_version=tool.version,
            tier=tool.tier,
            status=status,
            is_required=tool.required,
            error_code=code,
            error_message="tool was not executed",
        )

    @staticmethod
    def _apply_property_evidence(
        parent_state: DesignState,
        observation: ActionObservation,
    ) -> ActionObservation:
        if observation.child_state is None:
            return observation
        properties = dict(observation.child_state.molecule.properties)
        for result in observation.tool_results:
            if result.tool_name != RDKitPropertiesTool.name:
                continue
            if result.status != ToolStatus.SUCCESS:
                continue
            for name, measurement in result.measurements.items():
                if isinstance(measurement.value, bool) or not isinstance(
                    measurement.value, (int, float)
                ):
                    continue
                properties[name] = float(measurement.value)
        deltas = dict(observation.deltas)
        for name, value in properties.items():
            if name in parent_state.molecule.properties:
                deltas[name] = value - parent_state.molecule.properties[name]
        molecule = replace(observation.child_state.molecule, properties=properties)
        child = replace(observation.child_state, molecule=molecule)
        return replace(observation, child_state=child, deltas=deltas)
