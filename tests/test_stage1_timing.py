"""Unit tests for the formal Stage 1 timing estimator."""

from scripts.run_stage1_timing import estimate_training_seconds


def test_estimate_training_seconds_includes_train_and_validation() -> None:
    observed = estimate_training_seconds(
        train_batches=100,
        validation_batches=20,
        epochs=5,
        train_step_seconds=2.0,
        validation_step_seconds=0.5,
    )

    assert observed == 1050.0
