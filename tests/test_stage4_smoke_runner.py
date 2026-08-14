"""Regression test for the registered Stage4 end-to-end smoke runner."""

from __future__ import annotations

from scripts.run_stage4_smoke import _run


def test_smoke_runner_terminates_stage3_eligible_branches(tmp_path):
    config = {
        "experiment_id": "EXP-TEST",
        "episode": {
            "episode_id": "stage4-test",
            "initial_smiles": "CC",
            "fragments": ["N", "O", "F"],
            "stereo_probe_smiles": "C[C@H](O)C(=O)O",
            "max_steps": 3,
            "max_active_branches": 3,
            "max_total_proposals": 12,
            "proposals_per_branch": 3,
        },
        "stage4": {
            "reference_conformers": 1,
            "random_seed": 42,
        },
        "pocket": {
            "atom_numbers": [6, 7],
            "coordinates": [[10.0, 10.0, 10.0], [12.0, 10.0, 10.0]],
        },
    }

    smoke, metrics = _run(config, tmp_path)

    assert smoke["success"] is True
    assert metrics["terminal_branches"] == 3
    assert metrics["stage4_accepted"] == 3
    assert metrics["stereo_probe_accepted"] is True
    assert metrics["stereo_probe_specified_centers"] == 1
