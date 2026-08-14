"""Tests for projecting validated Glide XP events onto Stage 1 queries."""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils.data import Dataset

from molego.core.interaction_types import InteractionFamily
from molego.data.glide_xp import GlideXPPackage
from molego.data.glide_xp_supervision import GlideXPSupervisedDataset
from molego.data.pocket_geometry import CAVITY_INTERACTION_TYPES
from tests.test_glide_xp_contract import _package_records


class _BaseDataset(Dataset):
    entries = [{"sample_id": "1abc", "pocket_atom_count": 1,
                "query_point_count": 2}]

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, object]:
        return {
            "sample_id": "1abc",
            "query_coords": torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
            "query_interaction_labels": torch.zeros(2, 10),
            "ligand_coords": torch.tensor([[0.0, 0.0, 0.0]]),
            "ligand_features": torch.zeros(1, 10),
        }


def test_xp_events_project_roles_families_geometry_and_local_utility() -> None:
    manifest, tables = _package_records()
    dataset = GlideXPSupervisedDataset(
        _BaseDataset(),
        GlideXPPackage.from_records(manifest, tables),
        mapping_radius_A=1.0,
        require_coverage=True,
    )

    sample = dataset[0]

    donor = CAVITY_INTERACTION_TYPES.index("ligand_hbond_donor")
    family = list(InteractionFamily).index(InteractionFamily.DIRECT_HBOND)
    assert sample["query_interaction_labels"][0, donor] == 1
    assert sample["query_family_labels"][0, family] == 1
    assert sample["query_family_mask"].tolist() == [True, False]
    assert sample["query_direction_labels"][0].tolist() == [1.0, 0.0, 0.0]
    assert sample["query_geometry_labels"][0, 0] == pytest.approx(2.8)
    assert sample["query_geometry_labels"][0, 1] == pytest.approx(
        math.cos(math.radians(165.0))
    )
    assert sample["query_geometry_mask"][0].tolist() == [True, True, False]
    assert sample["query_xp_utility_labels"][0] == pytest.approx(1.2)
    assert sample["query_xp_utility_mask"].tolist() == [True, False]
    assert sample["state_satisfaction_labels"].tolist() == [1.0, 0.0]
    assert sample["state_satisfaction_mask"].tolist() == [True, False]
    assert sample["ligand_features"][0, donor] == 1
    assert sample["glide_xp_supervision"]["pose_id"].endswith(":native")
    assert dataset.entries is _BaseDataset.entries


def test_xp_overlay_can_require_every_base_sample_to_have_a_native_pose() -> None:
    manifest, tables = _package_records()
    base = _BaseDataset()
    base.entries = [{**base.entries[0], "sample_id": "missing"}]

    with pytest.raises(ValueError, match="coverage"):
        GlideXPSupervisedDataset(
            base,
            GlideXPPackage.from_records(manifest, tables),
            require_coverage=True,
        )
