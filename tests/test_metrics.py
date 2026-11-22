from __future__ import annotations

import numpy as np
import pytest

from vesuvius_lab import metrics


def brute_force_auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 * P(tie), by enumerating every pair."""
    pos, neg = scores[positive], scores[~positive]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def test_roc_auc_basic_cases() -> None:
    truth = np.array([0, 0, 1, 1], dtype=bool)
    assert metrics.roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), truth) == 1.0
    assert metrics.roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), truth) == 0.0
    assert metrics.roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), truth) == 0.75
    assert metrics.roc_auc(np.full(4, 0.5), truth) == 0.5  # all tied: chance, not 0 or 1
    assert metrics.roc_auc(np.array([0.1, 0.2]), np.array([True, True])) is None
    assert metrics.roc_auc(np.array([0.1, 0.2]), np.array([False, False])) is None


def test_roc_auc_handles_ties_exactly() -> None:
    rng = np.random.default_rng(0)
    for _ in range(5):
        truth = rng.random(400) < 0.3
        # Quantized like a uint8 probability map: many ties.
        scores = np.round(rng.random(400) * 0.6 + truth * 0.25, 1).astype(np.float32)
        assert metrics.roc_auc(scores, truth) == pytest.approx(brute_force_auc(scores, truth), abs=1e-12)
    # Works on 2D maps and does not depend on pixel order.
    truth2d = rng.random((20, 30)) < 0.4
    scores2d = rng.random((20, 30)).astype(np.float32)
    permutation = rng.permutation(600)
    assert metrics.roc_auc(scores2d, truth2d) == pytest.approx(
        metrics.roc_auc(scores2d.ravel()[permutation], truth2d.ravel()[permutation]), abs=1e-12
    )


def test_threshold_metrics_on_a_known_confusion_matrix() -> None:
    #                 tp   tp   fn   fp   tn   tn   tn   fp
    scores = np.array([0.9, 0.6, 0.4, 0.7, 0.1, 0.2, 0.3, 0.5])
    truth = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    assert metrics.confusion(scores >= 0.5, truth) == (2, 2, 1, 3)
    assert metrics.balanced_accuracy(scores, truth, 0.5) == pytest.approx(0.5 * (2 / 3 + 3 / 5))
    assert metrics.dice(scores, truth, 0.5) == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))
    assert metrics.balanced_accuracy(scores, np.ones(8, dtype=bool), 0.5) is None
    assert metrics.dice(scores, np.zeros(8, dtype=bool), 0.5) is None

    best, threshold = metrics.best_dice(scores, truth, (0.5, 0.55, 0.8))
    # 0.5 -> 4/7; 0.55 -> tp 2, fp 1, fn 1 -> 4/6; 0.8 -> 2/4
    assert best == pytest.approx(4 / 6) and threshold == 0.55
    # Ties keep the first threshold: 0.3 gives tp 3, fp 3, fn 0 -> 6/9, the same Dice.
    assert metrics.best_dice(scores, truth, (0.3, 0.55))[1] == 0.3
    assert metrics.best_dice(scores, np.zeros(8, dtype=bool), (0.5,)) == (None, None)


def test_background_at_recall() -> None:
    ink = np.array([0.50, 0.60, 0.70, 0.80, 0.90])
    background = np.array([0.10, 0.20, 0.30, 0.55, 0.65, 0.75, 0.95, 0.05, 0.15, 0.25])
    scores = np.concatenate([ink, background])
    truth = np.concatenate([np.ones(5, dtype=bool), np.zeros(10, dtype=bool)])
    fraction, threshold = metrics.background_at_recall(scores, truth, recall=0.8)
    assert threshold == pytest.approx(np.quantile(ink, 0.2)) == pytest.approx(0.58)
    assert (ink >= threshold).mean() == 0.8  # the threshold keeps 80 % of the ink
    assert fraction == pytest.approx(3 / 10)  # 0.65, 0.75, 0.95
    assert metrics.background_at_recall(scores, np.ones(15, dtype=bool)) == (None, None)


def test_score_segment_only_counts_the_supervised_region() -> None:
    rng = np.random.default_rng(1)
    ink = np.zeros((40, 60), dtype=bool)
    ink[10:20, 10:40] = True
    region = np.zeros((40, 60), dtype=bool)
    region[5:30, 5:50] = True
    probability = np.where(ink, 0.7, 0.3).astype(np.float32) + rng.normal(0, 0.02, ink.shape).astype(np.float32)
    # Garbage outside the supervised region must not change the score.
    probability[~region] = rng.random((~region).sum()).astype(np.float32)

    scored = metrics.score_segment(probability, ink, region)
    assert scored["n_pixels"] == int(region.sum()) and scored["n_ink"] == int((ink & region).sum())
    assert scored["auc"] == pytest.approx(1.0)
    assert scored["bacc@0.5"] == pytest.approx(1.0)
    assert scored["dice_best"] == pytest.approx(1.0) and scored["dice_best_threshold"] is not None
    assert scored["bg_at_80_recall"] == pytest.approx(0.0)
    assert set(scored) == {
        "n_pixels", "n_ink", "auc", "bacc@0.5", "dice_best", "dice_best_threshold",
        "bg_at_80_recall", "threshold_at_80_recall",
    }

    # A model with no signal scores at chance.
    chance = metrics.score_segment(rng.random(ink.shape).astype(np.float32), ink, region)
    assert chance["auc"] == pytest.approx(0.5, abs=0.06)
    assert chance["bacc@0.5"] == pytest.approx(0.5, abs=0.06)
    assert chance["bg_at_80_recall"] == pytest.approx(0.8, abs=0.08)

    with pytest.raises(ValueError, match="shape mismatch"):
        metrics.score_segment(probability[:10], ink, region)


def test_reversed_depth_control_signature() -> None:
    """What the benchmark looks for: forward AUC high, reversed-depth AUC near 0.5."""
    rng = np.random.default_rng(2)
    ink = rng.random((64, 64)) < 0.25
    region = np.ones_like(ink)
    forward = np.where(ink, 0.65, 0.35) + rng.normal(0, 0.1, ink.shape)
    reverse = 0.4 + rng.normal(0, 0.1, ink.shape)
    assert metrics.score_segment(forward, ink, region)["auc"] > 0.95
    assert metrics.score_segment(reverse, ink, region)["auc"] == pytest.approx(0.5, abs=0.05)
    assert abs(metrics.pearson(forward, reverse, region)) < 0.1


def test_label_free_stats_and_pearson() -> None:
    probability = np.array([[0.2, 0.6], [0.8, 0.4]])
    region = np.array([[True, True], [True, False]])
    stats = metrics.label_free_stats(probability, region)
    assert stats["n_pixels"] == 3
    assert stats["mean"] == pytest.approx((0.2 + 0.6 + 0.8) / 3)
    assert stats["fraction_at_or_above_0.5"] == pytest.approx(2 / 3)
    assert metrics.label_free_stats(probability, np.zeros((2, 2), dtype=bool))["mean"] is None

    full = np.ones((2, 2), dtype=bool)
    assert metrics.pearson(probability, 2 * probability + 1, full) == pytest.approx(1.0)
    assert metrics.pearson(probability, -probability, full) == pytest.approx(-1.0)
    assert metrics.pearson(probability, np.full((2, 2), 0.5), full) is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_scores_are_rejected_everywhere(bad: float) -> None:
    # Regression for Codex BLOCKER: background=0, positive=NaN used to earn AUC 1.0!
    scores = np.array([0.0, bad], dtype=np.float32)
    truth = np.array([False, True], dtype=bool)
    region = np.array([True, True], dtype=bool)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.roc_auc(scores, truth)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.balanced_accuracy(scores, truth, 0.5)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.dice(scores, truth, 0.5)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.best_dice(scores, truth, (0.5,))
    with pytest.raises(ValueError, match="non-finite"):
        metrics.background_at_recall(scores, truth, 0.8)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.score_segment(scores, truth, region)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.label_free_stats(scores, region)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.pearson(scores, np.array([0.1, 0.2]), region)


def test_nonfinite_thresholds_and_numeric_masks_are_rejected() -> None:
    scores = np.array([0.2, 0.8], dtype=np.float32)
    truth = np.array([False, True], dtype=bool)
    region = np.array([True, True], dtype=bool)
    with pytest.raises(ValueError, match="must be finite"):
        metrics.balanced_accuracy(scores, truth, float("nan"))
    with pytest.raises(ValueError, match="must be finite"):
        metrics.dice(scores, truth, float("inf"))
    with pytest.raises(ValueError, match="must be finite"):
        metrics.score_segment(scores, truth, region, bacc_threshold=float("nan"))
    with pytest.raises(ValueError, match="must be finite"):
        metrics.score_segment(scores, truth, region, dice_thresholds=(0.5, float("nan")))
    with pytest.raises(ValueError, match="non-finite"):
        metrics.score_segment(scores, np.array([0.0, np.nan]), region)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.roc_auc(scores, np.array([0.0, np.nan]))
