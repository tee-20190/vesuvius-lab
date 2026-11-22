"""Pixel metrics for ink-probability maps against ink labels (NumPy only).

``score_segment`` produces the numbers the cross-scroll benchmark reports. All inputs are
restricted to an evaluation region first; a class with no pixels yields ``None`` rather than a
misleading 0 or 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _require_finite(values: np.ndarray, name: str = "scores") -> np.ndarray:
    arr = np.asarray(values)
    if arr.size and not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return arr


def roc_auc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Exact ROC AUC (Mann-Whitney U with average ranks for ties) over all given pixels."""
    scores = _require_finite(scores, "scores").ravel()
    positive = np.asarray(positive, dtype=bool).ravel()
    n_pos = int(positive.sum())
    n_neg = positive.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [scores.size]))
    # 1-based ranks start+1 .. end share their mean.
    mean_ranks = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    rank_sum = float(mean_ranks[positive[order]].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def confusion(predicted: np.ndarray, positive: np.ndarray) -> tuple[int, int, int, int]:
    """``(tp, fp, fn, tn)`` for boolean arrays."""
    predicted = np.asarray(predicted, dtype=bool)
    positive = np.asarray(positive, dtype=bool)
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    tn = int((~predicted & ~positive).sum())
    return tp, fp, fn, tn


def balanced_accuracy(scores: np.ndarray, positive: np.ndarray, threshold: float) -> float | None:
    scores = _require_finite(scores, "scores")
    tp, fp, fn, tn = confusion(scores >= threshold, positive)
    if tp + fn == 0 or tn + fp == 0:
        return None
    return 0.5 * (tp / (tp + fn) + tn / (tn + fp))


def dice(scores: np.ndarray, positive: np.ndarray, threshold: float) -> float | None:
    scores = _require_finite(scores, "scores")
    tp, fp, fn, _ = confusion(scores >= threshold, positive)
    if tp + fn == 0:
        return None
    return 2 * tp / (2 * tp + fp + fn)


def best_dice(
    scores: np.ndarray, positive: np.ndarray, thresholds: Sequence[float]
) -> tuple[float | None, float | None]:
    """Highest Dice over ``thresholds`` and the threshold that achieved it (first on ties)."""
    scores = _require_finite(scores, "scores")
    best: tuple[float | None, float | None] = (None, None)
    for threshold in thresholds:
        value = dice(scores, positive, threshold)
        if value is not None and (best[0] is None or value > best[0]):
            best = (value, float(threshold))
    return best


def background_at_recall(
    scores: np.ndarray, positive: np.ndarray, recall: float = 0.8
) -> tuple[float | None, float | None]:
    """Fraction of background at or above the threshold that keeps ``recall`` of the ink.

    Returns ``(background_fraction, threshold)``. Lower is better: it is the share of blank
    papyrus that would be painted as ink at a fixed ink recall.
    """
    scores = _require_finite(scores, "scores").ravel()
    positive = np.asarray(positive, dtype=bool).ravel()
    if not positive.any() or positive.all():
        return None, None
    threshold = float(np.quantile(scores[positive], 1.0 - recall))
    return float((scores[~positive] >= threshold).mean()), threshold


def score_segment(
    probability: np.ndarray,
    ink: np.ndarray,
    region: np.ndarray,
    *,
    bacc_threshold: float = 0.5,
    dice_thresholds: Sequence[float] = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7),
    bg_recall: float = 0.8,
) -> dict[str, Any]:
    """AUC, balanced accuracy, best Dice and background-at-recall inside ``region``."""
    region = np.asarray(region, dtype=bool)
    if probability.shape != ink.shape or probability.shape != region.shape:
        raise ValueError(
            f"shape mismatch: probability {probability.shape}, ink {ink.shape}, "
            f"region {region.shape}"
        )
    scores = _require_finite(np.asarray(probability)[region], "probability")
    positive = np.asarray(ink, dtype=bool)[region]
    dice_value, dice_threshold = best_dice(scores, positive, dice_thresholds)
    background, recall_threshold = background_at_recall(scores, positive, bg_recall)
    recall_pct = round(bg_recall * 100)
    return {
        "n_pixels": int(scores.size),
        "n_ink": int(positive.sum()),
        "auc": roc_auc(scores, positive),
        f"bacc@{bacc_threshold:g}": balanced_accuracy(scores, positive, bacc_threshold),
        "dice_best": dice_value,
        "dice_best_threshold": dice_threshold,
        f"bg_at_{recall_pct}_recall": background,
        f"threshold_at_{recall_pct}_recall": recall_threshold,
    }


def label_free_stats(probability: np.ndarray, region: np.ndarray) -> dict[str, Any]:
    """Summary of a probability map where there are no labels (qualitative tier, controls)."""
    values = _require_finite(np.asarray(probability)[np.asarray(region, dtype=bool)], "probability")
    if values.size == 0:
        return {"n_pixels": 0, "mean": None, "p99": None, "fraction_at_or_above_0.5": None}
    return {
        "n_pixels": int(values.size),
        "mean": float(values.mean()),
        "p99": float(np.quantile(values, 0.99)),
        "fraction_at_or_above_0.5": float((values >= 0.5).mean()),
    }


def pearson(a: np.ndarray, b: np.ndarray, region: np.ndarray) -> float | None:
    """Pearson correlation of two maps inside ``region`` (``None`` if either is constant)."""
    mask = np.asarray(region, dtype=bool)
    x = _require_finite(np.asarray(a)[mask], "a").astype(np.float64)
    y = _require_finite(np.asarray(b)[mask], "b").astype(np.float64)
    if x.size < 2 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])
