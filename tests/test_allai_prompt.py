from __future__ import annotations

import json

from molego.design.allai_protocol import DECISION_END
from molego.planner.allai_prompt import AllAIPromptRenderer
from molego.planner.allai_prompt import allai_decision_schema, allai_proposal_schema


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
        "reference_chemistry": {
            "qed": 0.61,
            "sa": {"normalized_0_to_1_higher_better": 0.72},
            "lipinski": {"violation_count": 0},
            "pains": {"alert_count": 0},
            "lilly": {"status": "SUCCESS", "demerit_total": 0.0},
        },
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


def test_initial_proposal_prompt_contains_selected_inner_atoms_and_rules():
    prompt = AllAIPromptRenderer().render_proposal(_context())

    assert "A:ASP42" in prompt
    assert "OD1:O@1.11,2.22,3.33" in prompt
    assert "OD2:O@1.44,2.56,3.67" in prompt
    assert "REF_RULE:learn-only" in prompt
    assert "reasonable bond geometry" in prompt
    assert "Stage3/RDKit geometry" in prompt
    assert "empty current molecule: use ATTACH_FRAGMENT to place the first scaffold" in prompt
    assert "five candidates are mutually exclusive" in prompt
    assert "first-scaffold placement is centered on the requested cavity frame" in prompt
    assert "AVOID:CCN,CCF" in prompt
    assert "FRAGMENTS:" in prompt
    assert prompt.splitlines()[-1] == (
        "OUTPUT: return exactly five schema-valid distinct actions."
    )


def test_normal_decision_prompt_is_bounded_and_keeps_compact_candidate_evidence():
    context = _context()
    context["round_index"] = 3
    context["pocket_residues"].append({
        "residue_id": "A:POCKET_ONLY99",
        "centroid": [4.0, 0.0, 0.0],
        "atoms": [{"atom_name": "ZZ", "element": "C", "xyz": [4.0, 0.0, 0.0]}],
    })
    context["candidate_reports"] = [
        {
            "proposal_id": f"R01-P{i}",
            "accepted": True,
            "reconstructed_structure": {"canonical_smiles": f"CCN{i}"},
            "report": {
                "qed": 0.4 + i / 100,
                "sa": {"normalized_0_to_1_higher_better": 0.65},
                "fixed_pose_vina": {"score": -7.2 - i / 10, "delta_vs_reference": -1.1},
                "lipinski": {"violation_count": 0},
                "pains": {"alert_count": 0},
                "lilly": {"status": "SUCCESS", "demerit_total": 5.0},
                "residue_interactions": [{
                    "residue_id": "A:ASP42",
                    "interaction_types": ["hbond_acceptor"],
                    "minimum_distance_A": 3.1,
                    "strong_geometric_support": True,
                }],
                "private_padding": "x" * 10_000,
            },
        }
        for i in range(5)
    ]

    prompt = AllAIPromptRenderer().render_decision(context)

    assert len(prompt) <= 3_000
    assert "SCOPE=LOCAL_DECISION" in prompt
    assert "CANDIDATES:" in prompt
    assert "R01-P0" in prompt
    assert "vina=-7.20" in prompt
    assert "qed=0.40" in prompt
    assert "A:ASP42" in prompt
    assert "POCKET:" not in prompt
    assert "A:POCKET_ONLY99" not in prompt
    assert "ZZ:C@" not in prompt
    assert "GOAL:" not in prompt
    assert "CURRENT:" not in prompt
    assert "REF_BASELINE:" not in prompt
    assert "private_padding" not in prompt
    assert "OUTPUT_CONTRACT_JSON:" not in prompt
    assert prompt.endswith("OUTPUT: return one schema-valid decision.")


def test_rejected_candidate_exposes_compact_stage3_geometry_reason():
    context = _context()
    context["round_index"] = 2
    context["prompt_scope"] = "LOCAL_DECISION"
    context["candidate_reports"] = [{
        "proposal_id": "P006",
        "accepted": False,
        "rejection_codes": ["STAGE3_HARD_CONSTRAINT_REJECTED"],
        "report": {
            "stage3": {
                "tool_results": [{
                    "tool_name": "geometry_constraints",
                    "details": {
                        "violations": [
                            "Clash: atoms 6-20 dist 0.980 < 1.5",
                            "Strain energy 96.6 > threshold 50.0",
                        ],
                        "private_padding": "x" * 10_000,
                    },
                }],
            },
        },
    }]

    prompt = AllAIPromptRenderer().render_decision(context)

    assert len(prompt) <= 2_000
    assert "why=Clash: atoms 6-20 dist 0.980 < 1.5" in prompt
    assert "Strain energy 96.6 > threshold 50.0" in prompt
    assert "private_padding" not in prompt


def test_initial_prompt_counts_all_text_and_keeps_medicinal_chemistry_evidence():
    context = _context()
    context["objective"]["custom_requirements"] = "x" * 20_000

    prompt = AllAIPromptRenderer().render_proposal(context)

    assert len(prompt) <= 10_000
    assert "SCOPE=GLOBAL_INITIAL" in prompt
    assert "REF_BASELINE:" not in prompt
    assert "qed=0.61" not in prompt
    assert "vina=-5.20" not in prompt
    assert "INTERACTIONS:" in prompt
    assert "OUTPUT_CONTRACT_JSON:" not in prompt
    assert prompt.endswith("OUTPUT: return exactly five schema-valid distinct actions.")


def test_local_prompt_is_three_thousand_chars_and_uses_forward240_six_A_geometry():
    context = _context()
    context.update({
        "round_index": 2,
        "prompt_scope": "LOCAL_GROWTH",
        "growth_origin": [0.0, 0.0, 0.0],
        "growth_direction": [1.0, 0.0, 0.0],
        "current_state": {
            "branch_id": "B0000",
            "molecule": {
                "canonical_smiles": "CCN",
                "atom_numbers": [6, 6, 7],
                "coordinates": [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
                "bonds": [[0, 1, 1], [1, 2, 1]],
                "attachment_atoms": [2],
                "properties": {},
            },
        },
        "current_report": {
            "qed": 0.55,
            "sa": {"normalized_0_to_1_higher_better": 0.66},
            "fixed_pose_vina": {"score": -6.4, "delta_vs_reference": -1.2},
            "lipinski": {"violation_count": 0},
            "pains": {"alert_count": 0},
            "lilly": {"status": "SUCCESS", "demerit_total": 5.0},
            "residue_interactions": [],
        },
        "pocket_residues": [
            {
                "residue_id": "A:CONTACT4",
                "centroid": [2.0, 2.0, 0.0],
                "atoms": [{"atom_name": "O", "element": "O", "xyz": [2.0, 2.0, 0.0]}],
            },
            {
                "residue_id": "A:GROW6",
                "centroid": [5.0, 0.0, 0.0],
                "atoms": [{"atom_name": "N", "element": "N", "xyz": [5.5, 0.0, 0.0]}],
            },
            {
                "residue_id": "A:EDGE240",
                "centroid": [-2.5, 4.33, 0.0],
                "atoms": [{"atom_name": "S", "element": "S", "xyz": [-2.5, 4.33, 0.0]}],
            },
            {
                "residue_id": "A:BACK120",
                "centroid": [-5.0, 0.0, 0.0],
                "atoms": [{"atom_name": "C", "element": "C", "xyz": [-5.5, 0.0, 0.0]}],
            },
            {
                "residue_id": "A:BACK_CLOSE",
                "centroid": [-2.0, 0.0, 0.0],
                "atoms": [{"atom_name": "O", "element": "O", "xyz": [-2.0, 0.0, 0.0]}],
            },
            {
                "residue_id": "A:FAR4",
                "centroid": [8.0, 0.0, 0.0],
                "atoms": [{"atom_name": "C", "element": "C", "xyz": [8.0, 0.0, 0.0]}],
            },
        ],
    })

    prompt = AllAIPromptRenderer().render_proposal(context)

    assert len(prompt) <= 3_000
    assert "SCOPE=LOCAL_GROWTH" in prompt
    assert "A:CONTACT4" in prompt
    assert "A:GROW6" in prompt
    assert "A:EDGE240" in prompt
    assert "A:BACK120" not in prompt
    assert "A:BACK_CLOSE" not in prompt
    assert "A:FAR4" not in prompt
    assert "CONTACT4" in prompt
    assert "GROW6" in prompt
    assert "BACK120_EXCLUDED" in prompt
    assert "@r=" in prompt
    assert "@2.00,2.00,0.00" not in prompt
    assert "CURRENT_EVIDENCE:" not in prompt


def test_first_two_decision_rounds_hide_chemistry_metrics():
    context = _context()
    context["candidate_reports"] = [{
        "proposal_id": "R01-P0",
        "accepted": True,
        "structure": {"canonical_smiles": "CCN"},
        "report": {
            "qed": 0.5,
            "fixed_pose_vina": {"score": -7.0},
            "fragment_interactions": [],
        },
    }]
    prompt = AllAIPromptRenderer().render_decision(context)
    assert len(prompt) <= 3_000
    assert "qed=" not in prompt
    assert "vina=" not in prompt


def test_decision_payload_can_report_sidechain_ingress_failure():
    context = _context()
    context.update({
        "round_index": 3,
        "prompt_scope": "LOCAL_DECISION",
        "candidate_reports": [{
            "proposal_id": "SC-03",
            "accepted": False,
            "structure": {"canonical_smiles": "CCCO"},
            "report": {
                "pocket_ingress": {
                    "status": "REJECT",
                    "reason_code": "SIDECHAIN_INGRESS_BLOCKED",
                },
                "fragment_interactions": [],
            },
            "rejection_codes": ["SIDECHAIN_INGRESS_BLOCKED"],
        }],
    })
    prompt = AllAIPromptRenderer().render_decision(context)
    assert "SIDECHAIN_INGRESS_BLOCKED" in prompt
    assert "rejected candidates cannot be selected" in prompt


def test_proposal_prompt_carries_rejection_ledger_without_coordinates():
    context = _context()
    context.update({
        "round_index": 3,
        "prompt_scope": "LOCAL_GROWTH",
        "growth_origin": [0.0, 0.0, 0.0],
        "growth_direction": [1.0, 0.0, 0.0],
        "rejection_ledger": [{
            "phase": "SIDECHAIN",
            "round_index": 1,
            "candidates": [{
                "proposal_id": "SC-01",
                "rejection_codes": ["SIDECHAIN_INGRESS_BLOCKED"],
            }],
        }],
    })
    prompt = AllAIPromptRenderer().render_proposal(context)
    assert "RETRY_AVOID:SC-01:SIDECHAIN_INGRESS_BLOCKED" in prompt
    assert "target_xyz" not in prompt


def test_proposal_schema_keeps_unmeasured_fields_closed_for_strict_providers():
    action = allai_proposal_schema()["properties"]["actions"]["items"]

    assert action["properties"]["expected_interaction_delta"] == {"type": "null"}
    assert action["properties"]["metadata"]["additionalProperties"] is False
    operations = action["properties"]["operation"]["enum"]
    assert "ATTACH_FRAGMENT" in operations
    assert "PLACE_SCAFFOLD" not in operations
    assert "target_ring_atoms" not in action["properties"]
    assert "fragment_ring_atoms" not in action["properties"]
    for edge_name in ("target_ring_edge", "fragment_ring_edge"):
        edge = action["properties"][edge_name]
        assert edge["required"] == ["atom_1", "atom_2"]
        assert edge["additionalProperties"] is False


def test_proposal_schema_pins_round_and_current_branch_when_requested():
    schema = allai_proposal_schema(round_index=3, branch_id="B-current")
    action = schema["properties"]["actions"]["items"]

    assert schema["properties"]["round_index"]["enum"] == [3]
    assert action["properties"]["branch_id"]["enum"] == ["B-current"]


def test_wire_schemas_use_finetune_compatible_strict_subset():
    unsupported = {
        "minimum", "maximum", "multipleOf", "minItems", "maxItems",
        "uniqueItems", "minLength", "maxLength", "pattern", "format", "const",
    }

    def visit(value):
        if isinstance(value, dict):
            assert unsupported.isdisjoint(value)
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(allai_proposal_schema())
    visit(allai_decision_schema())
