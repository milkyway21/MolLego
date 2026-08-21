"""Tiered candidate evaluation tool tests."""

from __future__ import annotations

from dataclasses import dataclass, replace

from rdkit import Chem

from molego.core.fragment_token import ChemicalAction
from molego.constructor.constraint_engine import ConstraintResult
from molego.design.evaluation import (
    EvaluationScheduler,
    EvaluationTool,
    GeometryConstraintTool,
    RDKitPropertiesTool,
    ToolEvaluationOutcome,
    ToolDependencyUnavailable,
)
from molego.design.protocol import (
    ActionObservation,
    BuildStatus,
    DesignState,
    GraphOperation,
    Measurement,
    MolecularAction,
    MoleculeSnapshot,
    PocketContext,
    ToolStatus,
)


def _state(branch_id: str, smiles: str, properties=None) -> DesignState:
    mol = Chem.MolFromSmiles(smiles)
    snapshot = MoleculeSnapshot(
        canonical_smiles=Chem.MolToSmiles(mol),
        atom_numbers=tuple(a.GetAtomicNum() for a in mol.GetAtoms()),
        bonds=tuple(
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble()))
            for b in mol.GetBonds()
        ),
        properties=properties or {},
    )
    return DesignState(
        branch_id=branch_id,
        step=1 if branch_id != "B00" else 0,
        molecule=snapshot,
        pocket=PocketContext(pocket_id="P001"),
    )


def _action() -> MolecularAction:
    return MolecularAction(
        proposal_id="P00",
        branch_id="B00",
        chemical_action=ChemicalAction.ADD_DONOR,
        operation=GraphOperation.ATTACH_FRAGMENT,
        parent_atom=1,
        fragment_smiles="N",
    )


def _observation() -> ActionObservation:
    return ActionObservation(
        proposal_id="P00",
        parent_branch_id="B00",
        child_branch_id="B01",
        build_status=BuildStatus.SUCCESS,
        child_state=_state("B01", "CCN"),
    )


@dataclass
class FakeTool(EvaluationTool):
    name: str
    tier: int
    required: bool = False
    fail: bool = False
    unavailable: bool = False
    accept_candidate: bool = True
    version: str = "test"

    def evaluate(self, parent_state, action, child_state):
        if self.unavailable:
            raise ToolDependencyUnavailable("missing optional dependency")
        if self.fail:
            raise RuntimeError("internal tool detail")
        return ToolEvaluationOutcome(
            measurements={"score": Measurement(value=0.5, unit=None)},
            candidate_accepted=self.accept_candidate,
            rejection_code=(
                None if self.accept_candidate else "DETERMINISTIC_REJECTION"
            ),
        )


class TestEvaluationScheduler:
    def test_runs_tools_in_tier_order_and_preserves_provenance(self):
        scheduler = EvaluationScheduler(
            [FakeTool("slow", 1), FakeTool("fast", 0, required=True)]
        )

        result = scheduler.evaluate(_state("B00", "CC"), _action(), _observation())

        assert [tool.tool_name for tool in result.tool_results] == ["fast", "slow"]
        assert all(tool.status == ToolStatus.SUCCESS for tool in result.tool_results)
        assert result.is_eligible

    def test_required_failure_makes_candidate_ineligible_and_hides_exception(self):
        scheduler = EvaluationScheduler(
            [FakeTool("required", 0, required=True, fail=True)]
        )

        result = scheduler.evaluate(_state("B00", "CC"), _action(), _observation())

        tool = result.tool_results[0]
        assert tool.status == ToolStatus.FAILED
        assert tool.is_required
        assert tool.error_code == "TOOL_EXECUTION_FAILED"
        assert "internal tool detail" not in (tool.error_message or "")
        assert not result.is_eligible

    def test_malformed_tool_output_is_sanitized_as_execution_failure(self):
        class MalformedTool:
            name = "malformed"
            version = "test"
            tier = 0
            required = True

            def evaluate(self, parent_state, action, child_state):
                return {"score": "not-a-measurement"}

        scheduler = EvaluationScheduler([MalformedTool()])

        result = scheduler.evaluate(_state("B00", "CC"), _action(), _observation())

        tool = result.tool_results[0]
        assert tool.status == ToolStatus.FAILED
        assert tool.error_code == "TOOL_EXECUTION_FAILED"
        assert tool.error_message == "tool evaluation failed"
        assert not result.is_eligible

    def test_required_rejection_is_distinct_from_tool_failure(self):
        scheduler = EvaluationScheduler(
            [FakeTool("hard_gate", 0, required=True, accept_candidate=False)]
        )

        result = scheduler.evaluate(_state("B00", "CC"), _action(), _observation())

        tool = result.tool_results[0]
        assert tool.status == ToolStatus.SUCCESS
        assert not tool.candidate_accepted
        assert tool.rejection_code == "DETERMINISTIC_REJECTION"
        assert not result.is_eligible

    def test_required_rejection_skips_later_tier_tools(self):
        scheduler = EvaluationScheduler(
            [
                FakeTool(
                    "hard_gate",
                    0,
                    required=True,
                    accept_candidate=False,
                ),
                FakeTool("expensive", 2),
            ]
        )

        result = scheduler.evaluate(_state("B00", "CC"), _action(), _observation())

        assert result.tool_results[0].candidate_accepted is False
        assert result.tool_results[1].status == ToolStatus.SKIPPED_DEPENDENCY
        assert result.tool_results[1].error_code == "REQUIRED_GATE_NOT_PASSED"

    def test_optional_rejection_is_recorded_without_blocking_candidate(self):
        scheduler = EvaluationScheduler(
            [FakeTool("soft_gate", 1, required=False, accept_candidate=False)]
        )

        result = scheduler.evaluate(_state("B00", "CC"), _action(), _observation())

        assert not result.tool_results[0].candidate_accepted
        assert result.is_eligible

    def test_required_geometry_violation_rejects_candidate(self):
        class RejectingConstraintEngine:
            def validate(self, **kwargs):
                return ConstraintResult(
                    is_valid=False,
                    violations=["deterministic geometry violation"],
                    conformational_energy=12.0,
                    strain_energy=3.0,
                )

        child = _state("B01", "CCN")
        child = replace(
            child,
            molecule=replace(
                child.molecule,
                coordinates=(
                    (0.0, 0.0, 0.0),
                    (1.5, 0.0, 0.0),
                    (2.8, 0.0, 0.0),
                ),
            ),
        )
        observation = replace(_observation(), child_state=child)
        scheduler = EvaluationScheduler(
            [GeometryConstraintTool(RejectingConstraintEngine(), required=True)]
        )

        result = scheduler.evaluate(_state("B00", "CC"), _action(), observation)

        tool = result.tool_results[0]
        assert tool.status == ToolStatus.SUCCESS
        assert not tool.candidate_accepted
        assert tool.rejection_code == "GEOMETRY_CONSTRAINT_VIOLATION"
        assert tool.measurements["violation_count"].value == 1
        assert tool.details == {
            "violations": ["deterministic geometry violation"],
            "passed_checks": 0,
            "total_checks": 0,
        }
        assert not result.is_eligible

    def test_optional_dependency_is_explicit_but_not_fatal(self):
        scheduler = EvaluationScheduler(
            [FakeTool("optional", 1, unavailable=True)]
        )

        result = scheduler.evaluate(_state("B00", "CC"), _action(), _observation())

        assert result.tool_results[0].status == ToolStatus.SKIPPED_DEPENDENCY
        assert result.is_eligible

    def test_batch_budget_marks_expensive_tools_skipped(self):
        scheduler = EvaluationScheduler(
            [FakeTool("expensive", 2)], tier_budgets={2: 1}
        )
        parent = _state("B00", "CC")
        action1 = _action()
        action2 = MolecularAction.from_dict(
            {**action1.to_dict(), "proposal_id": "P01"}
        )
        obs1 = _observation()
        obs2 = ActionObservation.from_dict(
            {**obs1.to_dict(), "proposal_id": "P01", "child_branch_id": "B02"}
        )

        results = scheduler.evaluate_batch(
            [(parent, action1, obs1), (parent, action2, obs2)]
        )

        assert results[0].tool_results[0].status == ToolStatus.SUCCESS
        assert results[1].tool_results[0].status == ToolStatus.SKIPPED_BUDGET

    def test_budget_persists_for_episode_until_reset(self):
        scheduler = EvaluationScheduler(
            [FakeTool("expensive", 2)], tier_budgets={2: 1}
        )
        parent = _state("B00", "CC")

        first = scheduler.evaluate(parent, _action(), _observation())
        second = scheduler.evaluate(parent, _action(), _observation())
        scheduler.reset()
        after_reset = scheduler.evaluate(parent, _action(), _observation())

        assert first.tool_results[0].status == ToolStatus.SUCCESS
        assert second.tool_results[0].status == ToolStatus.SKIPPED_BUDGET
        assert after_reset.tool_results[0].status == ToolStatus.SUCCESS

    def test_rdkit_properties_update_child_state_and_deltas(self):
        parent = _state("B00", "CC", properties={"mw": 30.07})
        scheduler = EvaluationScheduler([RDKitPropertiesTool()])

        result = scheduler.evaluate(parent, _action(), _observation())

        measurements = result.tool_results[0].measurements
        assert measurements["mw"].unit == "Da"
        assert result.child_state.molecule.properties["mw"] > 30.07
        assert result.deltas["mw"] > 0
