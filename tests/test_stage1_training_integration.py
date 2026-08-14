"""Small in-process Stage 1 training integration test."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from molego.data.pdbbind_dataset import MockPDBbindDataset, collate_variable_length
from molego.data.pocket_geometry import CAVITY_SCHEMA_VERSION
from molego.training.trainer import MoLegoTrainer
from molego.world_model.world_model import InteractionWorldModel


def test_stage1_training_consumes_native_annotation_contract(tmp_path) -> None:
    world_model = InteractionWorldModel(
        num_atom_types=20,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        top_n_hotspots=3,
    )
    trainer = MoLegoTrainer(
        world_model=world_model,
        planner=nn.Identity(),
        refiner=nn.Identity(),
        constraint_engine=nn.Identity(),
        scoring_system=nn.Identity(),
        affinity_predictor=nn.Identity(),
        device="cpu",
        output_dir=str(tmp_path),
        use_amp=False,
    )
    dataset = MockPDBbindDataset(num_samples=2, max_atoms=12, seed=7)
    dataloader = DataLoader(dataset, batch_size=2, collate_fn=collate_variable_length)
    batch = next(iter(dataloader))
    assert batch["ligand_coords"].shape[:2] == batch["ligand_mask"].shape
    assert batch["ligand_features"].shape[-1] == 10
    state_before = {
        name: parameter.detach().clone()
        for name, parameter in world_model.state_evaluator.named_parameters()
    }

    result = trainer.train_stage1(dataloader, epochs=1, lr=1e-3)

    assert len(result["losses"]) == 1
    assert torch.isfinite(torch.tensor(result["losses"])).all()
    assert any(
        not torch.equal(state_before[name], parameter.detach())
        for name, parameter in world_model.state_evaluator.named_parameters()
    )
    checkpoint_path = tmp_path / "stage1_last.pt"
    assert checkpoint_path.exists()
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    assert "world_model" in checkpoint
    assert "planner" not in checkpoint
    assert checkpoint["schema_version"] == CAVITY_SCHEMA_VERSION
    assert checkpoint["supervision_capabilities"]["fragment_state"] is True
    assert checkpoint["supervision_capabilities"]["xp_local_utility"] is False
