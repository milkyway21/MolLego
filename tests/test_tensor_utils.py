"""T-4: Tensor utility function boundary tests."""

import pytest
import torch
from molego.utils.tensor_utils import (
    safe_log,
    safe_softmax,
    top_p_filtering,
    top_k_filtering,
    masked_mean,
    masked_max,
    batched_index_select,
    scatter_mean,
)


class TestSafeLog:
    def test_positive(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        result = safe_log(x)
        assert torch.allclose(result, torch.log(x))

    def test_zero(self):
        x = torch.tensor([0.0])
        result = safe_log(x)
        assert torch.isfinite(result)

    def test_negative(self):
        x = torch.tensor([-1.0])
        result = safe_log(x)
        assert torch.isfinite(result)


class TestSafeSoftmax:
    def test_basic(self):
        logits = torch.tensor([1.0, 2.0, 3.0])
        result = safe_softmax(logits)
        assert abs(result.sum().item() - 1.0) < 1e-5

    def test_temperature(self):
        logits = torch.tensor([1.0, 2.0, 3.0])
        cold = safe_softmax(logits, temperature=0.1)
        hot = safe_softmax(logits, temperature=10.0)
        # Cold should be more peaked
        assert cold.max() > hot.max()


class TestTopPFiltering:
    def test_keeps_high_prob(self):
        logits = torch.tensor([10.0, 1.0, 1.0, 1.0])
        filtered = top_p_filtering(logits, top_p=0.9)
        assert filtered[0] != float("-inf")

    def test_removes_low_prob(self):
        logits = torch.tensor([10.0, -10.0, -10.0, -10.0])
        filtered = top_p_filtering(logits, top_p=0.9)
        assert filtered[1] == float("-inf")

    def test_min_tokens(self):
        logits = torch.tensor([10.0, -100.0])
        filtered = top_p_filtering(logits, top_p=0.5, min_tokens_to_keep=2)
        assert filtered[0] != float("-inf")
        assert filtered[1] != float("-inf")


class TestTopKFiltering:
    def test_basic(self):
        logits = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
        filtered = top_k_filtering(logits.clone(), top_k=2)
        assert filtered[1] != float("-inf")  # 5.0
        assert filtered[4] != float("-inf")  # 4.0
        assert filtered[0] == float("-inf")  # 1.0

    def test_k_larger_than_vocab(self):
        logits = torch.tensor([1.0, 2.0])
        filtered = top_k_filtering(logits.clone(), top_k=100)
        assert torch.isfinite(filtered).all()


class TestMaskedMean:
    def test_basic(self):
        tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])
        mask = torch.tensor([True, True, False, False])
        result = masked_mean(tensor, mask)
        assert abs(result.item() - 1.5) < 1e-5

    def test_all_masked(self):
        tensor = torch.tensor([1.0, 2.0])
        mask = torch.tensor([False, False])
        result = masked_mean(tensor, mask)
        assert result.item() == 0.0

    def test_batched(self):
        tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        mask = torch.tensor([[True, False], [True, True]])
        result = masked_mean(tensor, mask, dim=-1)
        assert result.shape == (2, 1)


class TestMaskedMax:
    def test_basic(self):
        tensor = torch.tensor([1.0, 5.0, 3.0])
        mask = torch.tensor([True, False, True])
        result = masked_max(tensor, mask)
        assert result.item() == 3.0


class TestScatterMean:
    def test_basic(self):
        src = torch.tensor([1.0, 2.0, 3.0])
        index = torch.tensor([0, 0, 1])
        result = scatter_mean(src, index, dim_size=2)
        assert abs(result[0].item() - 1.5) < 1e-5
        assert abs(result[1].item() - 3.0) < 1e-5

    def test_unused_index(self):
        src = torch.tensor([1.0, 2.0])
        index = torch.tensor([0, 2])
        result = scatter_mean(src, index, dim_size=3)
        assert result[1].item() == 0.0  # no elements for index 1


class TestBatchedIndexSelect:
    def test_dim1(self):
        x = torch.randn(2, 5, 3)
        idx = torch.tensor([[0, 2], [1, 3]])
        result = batched_index_select(x, 1, idx)
        assert result.shape == (2, 2, 3)
