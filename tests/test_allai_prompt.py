from __future__ import annotations

import json

from molego.design.allai_protocol import DECISION_END
from molego.planner.allai_prompt import AllAIPromptRenderer
from molego.planner.allai_prompt import allai_proposal_schema


def _context() -> dict:
    return {
        "round_index": 1,
        "objective": {
            "mode": "reference_druglike",
            "custom_requirements": "retain selectivity",
        },
        "reference": {
            "canonical_isomeric_smiles": "CCO",
            "coordinates": [[0.1234, 1.235, -2.0]],
            "fixed_pose_score": -5.2,
        },
        "reference_interactions": [
            {"residue_id": "A:ASP42", "score": 0.9, "strong": True}
        ],
        "current_state": {"branch_id": "B0000", "molecule": {}},
        "fragment_guidance": "amide, heteroaromatic; shared-edge fusion allowed",
        "pocket_residues": [
            {
                "residue_id": "A:ASP42",
                "centroid": [1.234, 2.345, 3.456],
                "atoms": [
                    {"atom_name": "OD1", "element": "O", "xyz": [1.111, 2.222, 3.333]},
                    {"atom_name": "OD2", "element": "O", "xyz": [1.444, 2.555, 3.666]},
                ],
            }
        ],
        "branch_history": [],
        "avoid_canonical_smiles": ["CCN", "CCF"],
        "batch_seed": 42,
        "episode_ordinal": 3,
    }


def test_proposal_prompt_contains_every_atom_two_decimals_and_contract_last():
    prompt = AllAIPromptRenderer().render_proposal(_context())

    assert '"atom_name":"OD1"' in prompt
    assert '"atom_name":"OD2"' in prompt
    assert "1.11" in prompt
    assert "3.67" in prompt
    assert "reference is learn-only and must not be copied" in prompt
    assert "Stage 3 hard constraints" in prompt
    assert "target_xyz must form chemically reasonable new bonds" in prompt
    assert 'AVOID_CANONICAL_SMILES_JSON: ["CCN","CCF"]' in prompt
    assert "STAGE4_POLICY: disabled" in prompt
    last_line = prompt.splitlines()[-1]
    assert last_line.startswith("OUTPUT_CONTRACT_JSON:")
    assert json.loads(last_line.split(":", 1)[1])["properties"]["decision_end"]["const"] == DECISION_END


def test_decision_prompt_keeps_contract_as_final_line():
    context = _context()
    context["candidate_reports"] = [
        {"proposal_id": f"R01-P{i}", "accepted": True} for i in range(5)
    ]

    prompt = AllAIPromptRenderer().render_decision(context)

    assert "CANDIDATE_REPORTS_JSON:" in prompt
    assert "terminal_gate.eligible=true" in prompt
    assert prompt.splitlines()[-1].startswith("OUTPUT_CONTRACT_JSON:")


def test_proposal_schema_keeps_unmeasured_fields_closed_for_strict_providers():
    action = allai_proposal_schema()["properties"]["actions"]["items"]

    assert action["properties"]["expected_interaction_delta"] == {"type": "null"}
    assert action["properties"]["metadata"]["additionalProperties"] is False
