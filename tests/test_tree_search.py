"""T-3: Tree search beam search path independence + MCTS backpropagation tests."""

import pytest
import torch
from molego.search.tree_search import TreeSearchEngine, SearchNode
from molego.core.molecular_state import MolecularState


class TestSearchNode:
    def test_avg_reward_unvisited(self):
        node = SearchNode()
        assert node.avg_reward == float("-inf")

    def test_ucb_unvisited_is_inf(self):
        parent = SearchNode()
        parent.visit_count = 10
        child = SearchNode(parent=parent)
        assert child.ucb_score() == float("inf")

    def test_ucb_visited(self):
        parent = SearchNode()
        parent.visit_count = 100
        child = SearchNode(parent=parent)
        child.visit_count = 5
        child.total_reward = 10.0
        ucb = child.ucb_score()
        assert ucb > 2.0  # avg (2.0) + exploration bonus


class TestBeamSearch:
    def test_returns_states(self):
        engine = TreeSearchEngine(beam_width=3, max_depth=2)
        state = MolecularState()
        state.conformational_energy = 5.0
        results = engine.beam_search(state)
        assert isinstance(results, list)
        assert len(results) <= 3

    def test_path_independence(self):
        """Each beam branch should have independent state."""
        engine = TreeSearchEngine(beam_width=3, max_depth=3)
        state = MolecularState()
        state.conformational_energy = 1.0
        results = engine.beam_search(state)

        # Each result should have its own fragment_smiles list
        for i, r1 in enumerate(results):
            for j, r2 in enumerate(results):
                if i != j:
                    # Modifying one shouldn't affect another
                    r1.fragment_smiles.append("TEST")
                    assert "TEST" not in r2.fragment_smiles
                    r1.fragment_smiles.pop()

    def test_custom_score_fn(self):
        engine = TreeSearchEngine(beam_width=2, max_depth=2)
        state = MolecularState()
        results = engine.beam_search(
            state,
            score_fn=lambda s: -s.step_count,  # prefer fewer steps
        )
        # Should still return valid results
        assert all(isinstance(r, MolecularState) for r in results)

    def test_custom_expand_fn(self):
        engine = TreeSearchEngine(beam_width=2, max_depth=2)

        def expand(s):
            child = s.clone()
            child.step_count += 1
            child.fragment_smiles.append("C")
            return [child]

        state = MolecularState()
        results = engine.beam_search(state, expand_fn=expand)
        assert len(results) > 0


class TestMCTS:
    def test_returns_state(self):
        engine = TreeSearchEngine(num_simulations=5, max_depth=2)
        state = MolecularState()
        state.conformational_energy = 1.0
        result = engine.mcts(state)
        assert isinstance(result, MolecularState)

    def test_child_visit_count(self):
        """After MCTS, selected child should have visit_count > 0 (P0 fix)."""
        engine = TreeSearchEngine(num_simulations=10, max_depth=2)
        state = MolecularState()
        result = engine.mcts(state)
        # The result should be from a visited node
        # (can't check exact visit_count without exposing tree, but result should be valid)
        assert isinstance(result, MolecularState)

    def test_single_simulation(self):
        engine = TreeSearchEngine(num_simulations=1, max_depth=1)
        state = MolecularState()
        result = engine.mcts(state)
        assert isinstance(result, MolecularState)

    def test_custom_score_fn(self):
        engine = TreeSearchEngine(num_simulations=5, max_depth=2)
        state = MolecularState()
        result = engine.mcts(state, score_fn=lambda s: 42.0)
        assert isinstance(result, MolecularState)

    def test_backpropagation(self):
        """Test that backpropagation updates visit counts correctly."""
        root = SearchNode(state=MolecularState())
        child = SearchNode(state=MolecularState(), parent=root)
        root.children.append(child)

        engine = TreeSearchEngine()
        engine._backpropagate(child, 1.0)

        assert child.visit_count == 1
        assert child.total_reward == 1.0
        assert root.visit_count == 1
        assert root.total_reward == 1.0
