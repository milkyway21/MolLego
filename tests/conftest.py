"""Shared pytest fixtures for MoLego tests."""

import pytest
import torch


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def benzene_coords():
    """Regular hexagon benzene coordinates (Å)."""
    import math
    coords = []
    for i in range(6):
        angle = 2 * math.pi * i / 6
        coords.append([1.4 * math.cos(angle), 1.4 * math.sin(angle), 0.0])
    return torch.tensor(coords, dtype=torch.float32)


@pytest.fixture
def simple_mol():
    """Simple ethanol molecule as (coords, types, bonds)."""
    coords = torch.tensor([
        [0.0, 0.0, 0.0],    # C1
        [1.5, 0.0, 0.0],    # C2
        [2.5, 0.0, 0.0],    # O
    ], dtype=torch.float32)
    types = [6, 6, 8]
    bonds = [(0, 1, 1), (1, 2, 1)]
    return coords, types, bonds
