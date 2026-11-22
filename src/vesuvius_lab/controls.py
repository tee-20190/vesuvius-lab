"""Depth alignment and control construction for surface renders (NumPy only).

Three things a known-writing pilot needs besides the candidate render itself:

* **Depth alignment.** HerculeX fits the density ridge of a sheet; the published surface
  volumes the ink models were trained on are centred near the written face. :func:`face_fall`
  locates that face the way HerculeX does (``ink/model/input_stack.py``): the steepest fall of
  the mean CT profile along the normal, here refined to a fraction of a voxel. The 17-layer
  window is placed a pre-declared distance from it.
* **True off-sheet controls.** :func:`gap_offsets` follows the air gap beside a surface, on
  either side, wherever it is wide enough for the whole sampling window, and :func:`clearance` then verifies
  on the sampled stack itself that every layer of every pixel is at or below the tissue
  threshold. A pixel that fails is masked, never assumed clear.
* **Label-driven windows.** :func:`select_windows` picks known-text and blank-papyrus windows
  from the reference labels by a fixed rule, so no one chooses them by eye.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

FACE_SEARCH_BEFORE = 2  # HerculeX searches diff[middle - 2 : middle + 8]
FACE_SEARCH_AFTER = 8
PROFILE_STEP = 8  # HerculeX profiles every 8th column


# ------------------------------------------------------------------------------------------
# Depth alignment
# ------------------------------------------------------------------------------------------


def mean_profile(stack: np.ndarray, *, step: int = PROFILE_STEP) -> np.ndarray:
    """Mean raw value of each layer over columns the sheet covers in every layer.

    Same recipe as HerculeX ``profile_of``: every ``step``-th column, restricted to columns that
    are non-zero in all layers, or all sampled columns if there are none.
    """
    sample = stack[:, ::step, ::step].reshape(stack.shape[0], -1).astype(np.float64)
    covered = sample.min(axis=0) > 0
    return sample[:, covered].mean(axis=1) if covered.any() else sample.mean(axis=1)


class UnevaluableProfile(ValueError):
    """The CT survey cannot identify a falling sheet face."""


def face_fall(profile: np.ndarray, offsets: np.ndarray) -> dict[str, Any]:
    """Where the sheet's face is along the normal: the steepest fall of ``profile`` near the middle.

    ``offsets`` are the layers' positions along the normal, ascending by one voxel, with the
    mesh at the middle layer. The search covers the same layers as HerculeX ``face_layer_of``,
    and ``fall_offset_vox`` is its answer: the last layer before the steepest drop.

    ``face_position_vox`` refines that to a fraction of a voxel: the vertex of the parabola
    through the steepest drop and its two neighbours, each drop sitting half-way between its two
    layers. The whole-layer answer flips by a full voxel whenever two neighbouring drops are
    nearly equal (measured on the w040 reference: +1 in 160 of 200 half-sample bootstraps, 0 in
    31); the refined position moves by a few hundredths instead.
    """
    profile = np.asarray(profile, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    if profile.shape != offsets.shape or profile.size % 2 == 0:
        raise ValueError("profile and offsets must be equally long with an odd number of layers")
    if not np.allclose(np.diff(offsets), 1.0) or offsets[profile.size // 2] != 0.0:
        raise ValueError("offsets must ascend by one voxel and be 0 at the middle layer")
    middle = profile.size // 2
    low, high = middle - FACE_SEARCH_BEFORE, middle + FACE_SEARCH_AFTER
    if low < 1 or high > profile.size - 2:
        raise ValueError(f"a {profile.size}-layer profile is too short for the face search")
    steps = np.diff(profile)
    index = low + int(np.argmin(steps[low:high]))
    if not np.isfinite(profile).all() or steps[index] >= 0:
        raise UnevaluableProfile(
            "no finite, positive-contrast falling face in the CT search interval"
        )
    before, here, after = steps[index - 1], steps[index], steps[index + 1]
    curvature = before - 2.0 * here + after
    shift = float(np.clip(0.5 * (before - after) / curvature, -0.5, 0.5)) if curvature > 0 else 0.0
    return {
        "fall_offset_vox": float(offsets[index]),
        "face_position_vox": float(offsets[index] + 0.5 + shift),
        "fall_drop": float(-here),
        "peak_offset_vox": float(offsets[int(np.argmax(profile))]),
        "profile": [float(v) for v in profile],
    }


def window_offsets(center: float, depth: int, shifts: list[float]) -> list[list[float]]:
    """Layer offsets of each averaged window: ``depth`` layers one voxel apart about ``center + shift``."""
    if depth < 1 or depth % 2 == 0:
        raise ValueError(f"depth must be odd and positive, got {depth}")
    half = depth // 2
    return [[center + shift + layer for layer in range(-half, half + 1)] for shift in shifts]


# ------------------------------------------------------------------------------------------
# Air-gap controls
# ------------------------------------------------------------------------------------------


SIDES = ("positive", "negative")


@dataclass(frozen=True)
class GapField:
    """Where the control window is centred along each lattice node's normal, on each side."""

    offsets: np.ndarray  # [2, gh, gw] float: nearest clear centre on the positive / negative side
    ok: np.ndarray  # [2, gh, gw] bool: the node has a clear window on that side
    side: np.ndarray  # [gh - 1, gw - 1] int8: side each lattice cell uses (0, 1), or -1 for none
    info: dict[str, Any]


def _run_ending(below: np.ndarray) -> np.ndarray:
    """Length of the run of consecutive True values ending at each position along axis 0."""
    count = np.cumsum(below, axis=0, dtype=np.int64)
    reset = np.maximum.accumulate(np.where(below, 0, count), axis=0)
    return count - reset


def _corners(nodes: np.ndarray) -> np.ndarray:
    return np.stack([nodes[:-1, :-1], nodes[1:, :-1], nodes[:-1, 1:], nodes[1:, 1:]])


def gap_offsets(
    profiles: np.ndarray,
    valid: np.ndarray,
    offsets: np.ndarray,
    *,
    air_max: int,
    half_span: int,
    min_abs_offset: float,
    max_cell_spread: float,
    measured: np.ndarray | None = None,
) -> GapField:
    """Follow the air gap beside the sheet, cell by cell, on whichever side has one.

    ``profiles`` is ``[n, gh, gw]``: the CT along each lattice node's normal at ``offsets``
    (ascending by one voxel). A window centre is feasible at a node when every sample within
    ``half_span`` voxels of it is at or below ``air_max``. On each side of the sheet a node takes
    its feasible centre nearest the sheet, at least ``min_abs_offset`` voxels away, moved one voxel
    further into the gap if that is feasible too. A lattice cell
    can carry the control on a side when all four of its nodes have such a centre there and those
    centres lie within ``max_cell_spread`` voxels of each other, so the control never jumps from
    one gap to another inside a cell. A cell that qualifies on both sides uses the side whose
    windows lie nearer the sheet (ties: the positive side).
    """
    offsets = np.asarray(offsets, dtype=np.float64)
    if profiles.shape[0] != offsets.size or profiles.shape[1:] != valid.shape:
        raise ValueError("profiles must be [len(offsets), gh, gw] matching valid")
    if not np.allclose(np.diff(offsets), 1.0):
        raise ValueError("offsets must ascend by one voxel")
    span = 2 * half_span + 1
    below = (profiles <= air_max) & valid[None]
    if measured is not None:
        if measured.shape != profiles.shape:
            raise ValueError("one measured support bit is required per CT profile sample")
        below &= measured
    feasible = np.zeros_like(below)
    if offsets.size >= span:
        feasible[half_span : offsets.size - half_span] = _run_ending(below)[span - 1 :] >= span
    centres = np.zeros((2, *valid.shape))
    ok = np.zeros((2, *valid.shape), dtype=bool)
    steady = np.zeros((2, valid.shape[0] - 1, valid.shape[1] - 1), dtype=bool)
    distance = np.full(steady.shape, np.inf)
    for index, keep in enumerate((offsets >= min_abs_offset, offsets <= -min_abs_offset)):
        mask = feasible & keep[:, None, None]
        ok[index] = mask.any(axis=0)
        nearest = np.argmax(mask, axis=0) if index == 0 else offsets.size - 1 - np.argmax(mask[::-1], axis=0)
        # One voxel further into the gap when that centre is clear too: the nearest clear window
        # ends right at the sheet's edge, where the pixels between lattice nodes can still graze it.
        beyond = np.clip(nearest + (1 if index == 0 else -1), 0, offsets.size - 1)
        nearest = np.where(np.take_along_axis(mask, beyond[None], axis=0)[0], beyond, nearest)
        centres[index] = np.where(ok[index], offsets[nearest], 0.0)
        corners = _corners(centres[index])
        steady[index] = _corners(ok[index]).all(axis=0) & ((corners.max(axis=0) - corners.min(axis=0)) <= max_cell_spread)
        distance[index] = np.where(steady[index], np.abs(corners).mean(axis=0), np.inf)
    side = np.where(steady.any(axis=0), np.argmin(distance, axis=0), -1).astype(np.int8)
    used = np.concatenate([np.abs(_corners(centres[index]))[:, side == index].ravel() for index in range(2)])
    return GapField(
        offsets=centres,
        ok=ok,
        side=side,
        info={
            "air_max_u8": int(air_max),
            "window_half_span_vox": int(half_span),
            "max_cell_spread_vox": float(max_cell_spread),
            "lattice_nodes": int(valid.sum()),
            "nodes_with_any_clear_window": int(feasible.any(axis=0).sum()),
            "nodes_with_window": {name: int(ok[index].sum()) for index, name in enumerate(SIDES)},
            "lattice_cells": int(side.size),
            "cells_used": {name: int((side == index).sum()) for index, name in enumerate(SIDES)},
            "abs_offset_vox_percentiles_5_50_95": (
                [float(v) for v in np.percentile(used, (5, 50, 95))] if used.size else None
            ),
        },
    )


def clearance(
    layers: np.ndarray, valid: np.ndarray, air_max: int, *, measured: np.ndarray
) -> np.ndarray:
    """Pixels whose every sampled layer is at or below ``air_max`` (and that were sampled)."""
    if measured.shape != layers.shape:
        raise ValueError("one measured support bit is required per CT layer sample")
    return valid & measured.all(axis=0) & (layers.max(axis=0) <= air_max)


def _neighbourhood_count(mask: np.ndarray, radius: int) -> np.ndarray:
    """How many pixels of each ``(2 * radius + 1)``-square neighbourhood are set (outside is unset)."""
    padded = np.pad(mask.astype(np.int64), radius + 1)[:-1, :-1]
    total = padded.cumsum(axis=0).cumsum(axis=1)
    side = 2 * radius + 1
    return total[side:, side:] - total[:-side, side:] - total[side:, :-side] + total[:-side, :-side]


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pixels whose whole ``(2 * radius + 1)``-square neighbourhood is set (outside is unset)."""
    if radius <= 0:
        return mask.copy()
    return _neighbourhood_count(mask, radius) == (2 * radius + 1) ** 2


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pixels with a set pixel anywhere in their ``(2 * radius + 1)``-square neighbourhood."""
    if radius <= 0:
        return mask.copy()
    return _neighbourhood_count(mask, radius) > 0


def close_gaps(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fill holes up to ``2 * radius`` pixels wide without moving the mask's outline.

    For a mask rasterised from points that land about one pixel apart: the stray pixels no point
    rounded onto are filled, and nothing is added outside the area the points cover.
    """
    if radius <= 0:
        return mask.copy()
    grown = np.pad(dilate(mask, radius), radius, mode="edge")
    return erode(grown, radius)[radius:-radius, radius:-radius]


# ------------------------------------------------------------------------------------------
# Label-driven window selection
# ------------------------------------------------------------------------------------------


def _window_sums(mask: np.ndarray, size: int) -> np.ndarray:
    total = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    total[1:, 1:] = mask.cumsum(axis=0).cumsum(axis=1)
    return total[size:, size:] - total[:-size, size:] - total[size:, :-size] + total[:-size, :-size]


def _overlaps(row: int, col: int, size: int, box: tuple[int, int, int, int], margin: int) -> bool:
    r0, r1, c0, c1 = box
    return row < r1 + margin and row + size > r0 - margin and col < c1 + margin and col + size > c0 - margin


def select_windows(
    score: np.ndarray,
    allowed: np.ndarray,
    *,
    size: int,
    step: int,
    count: int,
    exclude: list[tuple[int, int, int, int]],
    margin: int,
    min_score: int = 1,
) -> list[dict[str, int]]:
    """The ``count`` best ``size``-pixel windows on a ``step`` lattice, greedily, without overlap.

    ``score`` is a per-pixel boolean map summed over each window; ``allowed`` is a per-pixel map
    that must hold everywhere in a chosen window. Windows may not come within ``margin`` pixels
    of any ``exclude`` box ``(r0, r1, c0, c1)`` or of an earlier choice. Ties go to the smaller
    row, then column, so the choice is reproducible.
    """
    if score.shape != allowed.shape:
        raise ValueError("score and allowed must have the same shape")
    if min(score.shape) < size:
        return []
    totals = _window_sums(score, size)[::step, ::step]
    full = _window_sums(allowed, size)[::step, ::step] == size * size
    order = np.argsort(-np.where(full, totals, -1), axis=None, kind="stable")
    chosen: list[dict[str, int]] = []
    taken = list(exclude)
    for flat in order:
        if len(chosen) == count:
            break
        gi, gj = np.unravel_index(int(flat), totals.shape)
        if not full[gi, gj] or totals[gi, gj] < min_score:
            break
        row, col = int(gi) * step, int(gj) * step
        if any(_overlaps(row, col, size, box, margin) for box in taken):
            continue
        chosen.append({"row": row, "col": col, "size": size, "score_px": int(totals[gi, gj])})
        taken.append((row, row + size, col, col + size))
    return chosen
