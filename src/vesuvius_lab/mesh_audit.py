"""3D geometry audit of tifxyz meshes: area and distortion over honest faces only (NumPy).

A face is one grid cell (four nodes, two triangles). It is counted only if all four nodes are
valid and none of its four edges is a seam jump. Blocks cut from one HerculeX piece overlap by
design, so each block counts only the faces it owns; faces that a different piece already
covers in 3D are reported as duplicate coverage and excluded as well.

Seam jumps are detected on the mesh as fitted. The mesh a render samples has been smoothed
upstream, which would smear a jump across several cells and hide it, so the seam mask of the
fitted mesh is passed on to the audit of its sampling mesh (same grid).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .tifxyz import QUALITY_LOCKED, Tifxyz

_PERCENTILES = (5, 50, 95)


@dataclass(frozen=True)
class FaceGeometry:
    """Per-cell arrays ``[H - 1, W - 1]`` of one mesh."""

    complete: np.ndarray  # all four nodes valid
    seam: np.ndarray  # touches an edge that jumps
    area: np.ndarray  # voxel^2 (two triangles); 0 where incomplete
    stretch_rows: np.ndarray  # mean row-edge length / stride
    stretch_cols: np.ndarray
    edges_within_10pct: np.ndarray  # all four edges within 10% of the stride
    centres: np.ndarray  # [3, H - 1, W - 1]


def _running_median(vectors: np.ndarray, mask: np.ndarray, half: int) -> np.ndarray:
    """Component-wise median of each vector's ``2 * half + 1`` neighbours along the last axis.

    ``vectors`` is ``[3, lines, n]`` and ``mask`` ``[lines, n]``; masked and out-of-range
    neighbours are left out. Where nothing is available the median is 0.
    """
    count = vectors.shape[-1]
    window = np.full((2 * half + 1, *vectors.shape), np.inf)
    present = np.zeros((2 * half + 1, *mask.shape), dtype=bool)
    for slot, shift in enumerate(range(-half, half + 1)):
        source = slice(max(0, shift), min(count, count + shift))
        target = slice(max(0, -shift), min(count, count - shift))
        present[slot][..., target] = mask[..., source]
        window[slot][..., target] = np.where(mask[..., source], vectors[..., source], np.inf)
    window.sort(axis=0)
    available = present.sum(axis=0)
    lower = np.broadcast_to(np.maximum(available - 1, 0) // 2, vectors.shape)[None]
    upper = np.broadcast_to(available // 2, vectors.shape)[None]
    upper = np.minimum(upper, 2 * half)
    median = 0.5 * (np.take_along_axis(window, lower, axis=0) + np.take_along_axis(window, upper, axis=0))[0]
    return np.where(available > 0, median, 0.0)


def seam_edges(
    mesh: Tifxyz,
    *,
    max_edge_deviation_vox: float,
    min_edge_ratio: float,
    max_edge_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Edges between neighbouring valid nodes that jump: ``(row_edges [H-1, W], col_edges [H, W-1])``.

    An edge jumps when its vector differs by more than ``max_edge_deviation_vox`` voxels from
    the median of the five consecutive edges around it on its grid line (a sheet that curves
    turns its edges gradually, a jump to another sheet does not), or when its length over the
    stride is outside ``[min_edge_ratio, max_edge_ratio]``. The median leaves the edges next to
    a jump unflagged, so only faces that actually span one are excluded.

    This sees abrupt jumps only. A surface that ramps from one sheet to the next over several
    cells has no outlying edge; registration against a reference mesh is what catches that.
    """
    points = np.asarray(mesh.xyz, dtype=np.float64)
    valid = np.asarray(mesh.valid, dtype=bool)
    out = []
    for axis in (1, 2):
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        first, second = tuple(first), tuple(second)
        step = np.moveaxis(points[second] - points[first], axis, -1)
        both = np.moveaxis(valid[first[1:]] & valid[second[1:]], axis - 1, -1)
        deviation = np.linalg.norm(step - _running_median(step, both, 2), axis=0)
        ratio = np.linalg.norm(step, axis=0) / mesh.stride
        seam = both & ((deviation > max_edge_deviation_vox) | (ratio < min_edge_ratio) | (ratio > max_edge_ratio))
        out.append(np.moveaxis(seam, -1, axis - 1))
    return out[0], out[1]


def face_geometry(mesh: Tifxyz, seam_rows: np.ndarray, seam_cols: np.ndarray) -> FaceGeometry:
    points = np.asarray(mesh.xyz, dtype=np.float64)
    valid = np.asarray(mesh.valid, dtype=bool)
    p00, p10 = points[:, :-1, :-1], points[:, 1:, :-1]
    p01, p11 = points[:, :-1, 1:], points[:, 1:, 1:]
    complete = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    seam = seam_rows[:, :-1] | seam_rows[:, 1:] | seam_cols[:-1, :] | seam_cols[1:, :]
    area = 0.5 * (
        np.linalg.norm(np.cross(p10 - p00, p01 - p00, axis=0), axis=0)
        + np.linalg.norm(np.cross(p10 - p11, p01 - p11, axis=0), axis=0)
    )
    edges = np.stack(
        [
            np.linalg.norm(p10 - p00, axis=0),
            np.linalg.norm(p11 - p01, axis=0),
            np.linalg.norm(p01 - p00, axis=0),
            np.linalg.norm(p11 - p10, axis=0),
        ]
    ) / mesh.stride
    return FaceGeometry(
        complete=complete,
        seam=seam & complete,
        area=np.where(complete, area, 0.0),
        stretch_rows=edges[:2].mean(axis=0),
        stretch_cols=edges[2:].mean(axis=0),
        edges_within_10pct=(np.abs(edges - 1.0) <= 0.1).all(axis=0),
        centres=0.25 * (p00 + p10 + p01 + p11),
    )


def owned_faces(mesh: Tifxyz) -> np.ndarray:
    """Faces a HerculeX block owns: those whose top-left node lies outside its overlap margins.

    ``meta["overlap"]`` is ``[top, bottom, left, right]`` in cells of the neighbouring blocks'
    mesh carried along each side. Assigning a face to the block that owns its top-left node
    counts every face of the uncut piece exactly once. A piece without the key owns all faces.
    """
    height, width = mesh.grid_shape
    top, bottom, left, right = (int(v) for v in mesh.meta.get("overlap", (0, 0, 0, 0)))
    if min(top, bottom, left, right) < 0 or top + bottom >= height or left + right >= width:
        raise ValueError(f"overlap {mesh.meta.get('overlap')!r} does not fit a {height}x{width} grid")
    owned = np.zeros((height - 1, width - 1), dtype=bool)
    owned[top : height - bottom, left : width - right] = True
    return owned


def source_id(mesh: Tifxyz) -> tuple[str, str, int]:
    """What a piece was cut from: blocks of one HerculeX piece share ``meta["source"]``."""
    return (
        str(mesh.meta.get("sample")),
        str(mesh.meta.get("scan")),
        int(mesh.meta.get("source", mesh.meta.get("piece", -1))),
    )


def _summary(values: np.ndarray) -> list[float] | None:
    return [float(v) for v in np.percentile(values, _PERCENTILES)] if values.size else None


def audit_mesh(
    mesh: Tifxyz,
    *,
    voxel_um: float,
    seam_rows: np.ndarray,
    seam_cols: np.ndarray,
    duplicate: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Area and distortion of one mesh over counted faces; returns ``(report, counted_mask)``.

    ``duplicate`` marks faces another source piece already covers (see :func:`covered_faces`).
    """
    faces = face_geometry(mesh, seam_rows, seam_cols)
    owned = owned_faces(mesh)
    duplicate = np.zeros_like(owned) if duplicate is None else duplicate
    counted = faces.complete & ~faces.seam & owned & ~duplicate
    cm2 = (voxel_um * 1e-4) ** 2
    report: dict[str, Any] = {
        "grid_shape": list(mesh.grid_shape),
        "stride_vox": mesh.stride,
        "faces": {
            "cells": int(faces.complete.size),
            "invalid": int((~faces.complete).sum()),
            "seam_jump": int(faces.seam.sum()),
            "outside_owned_block": int((faces.complete & ~owned).sum()),
            "duplicate_coverage": int((faces.complete & ~faces.seam & owned & duplicate).sum()),
            "counted": int(counted.sum()),
        },
        "area_cm2": {
            "counted": float(faces.area[counted].sum() * cm2),
            "excluded_seam_jump": float(faces.area[faces.seam & owned].sum() * cm2),
            "excluded_duplicate_coverage": float(
                faces.area[faces.complete & ~faces.seam & owned & duplicate].sum() * cm2
            ),
        },
        "distortion": {
            "percentiles": list(_PERCENTILES),
            "voxels_per_pixel_along_rows": _summary(faces.stretch_rows[counted]),
            "voxels_per_pixel_along_cols": _summary(faces.stretch_cols[counted]),
            "area_ratio": _summary(faces.area[counted] / mesh.stride**2),
            "share_all_edges_within_10pct": (
                float(faces.edges_within_10pct[counted].mean()) if counted.any() else None
            ),
        },
    }
    if mesh.quality is not None:
        locked = mesh.quality == QUALITY_LOCKED
        all_locked = locked[:-1, :-1] & locked[1:, :-1] & locked[:-1, 1:] & locked[1:, 1:]
        report["faces"]["counted_all_nodes_locked"] = int((counted & all_locked).sum())
        report["area_cm2"]["counted_all_nodes_locked"] = float(faces.area[counted & all_locked].sum() * cm2)
    return report, counted


def _cell_keys(points: np.ndarray, size: float) -> np.ndarray:
    cells = np.floor(points / size).astype(np.int64) + (1 << 20)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def covered_faces(centres: np.ndarray, others: np.ndarray, radius: float) -> np.ndarray:
    """Which of ``centres`` ``[N, 3]`` lie within ``radius`` voxels of any of ``others`` ``[M, 3]``.

    Exact for surfaces sampled no finer than ``radius`` (one point per hash cell), which holds
    for face centres one stride apart when ``radius`` is half a stride.
    """
    if len(centres) == 0 or len(others) == 0:
        return np.zeros(len(centres), dtype=bool)
    order = np.argsort(_cell_keys(others, radius), kind="stable")
    keys = _cell_keys(others, radius)[order]
    unique, first = np.unique(keys, return_index=True)
    representatives = others[order][first]
    found = np.zeros(len(centres), dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                shifted = centres + np.array([dx, dy, dz]) * radius
                wanted = _cell_keys(shifted, radius)
                slot = np.minimum(np.searchsorted(unique, wanted), len(unique) - 1)
                hit = unique[slot] == wanted
                distance = np.linalg.norm(representatives[slot] - centres, axis=1)
                found |= hit & (distance <= radius)
    return found


def duplicate_coverage(meshes: list[Tifxyz], counted: list[np.ndarray], radius: float) -> list[np.ndarray]:
    """Per-mesh masks of counted faces that an earlier mesh of a different source already covers.

    Meshes are taken in the order given, so a region two source pieces both cover stays counted
    for the first and is excluded for the second. Pairs whose bounding boxes are further apart
    than ``radius`` are skipped without comparing faces.
    """
    centres, boxes = [], []
    for mesh, mask in zip(meshes, counted):
        points = np.asarray(mesh.xyz, dtype=np.float64)
        centre = 0.25 * (points[:, :-1, :-1] + points[:, 1:, :-1] + points[:, :-1, 1:] + points[:, 1:, 1:])
        centres.append(centre)
        mine = centre[:, mask]
        boxes.append((mine.min(axis=1) - radius, mine.max(axis=1) + radius) if mine.size else None)
    masks = []
    for index, mesh in enumerate(meshes):
        mask = np.zeros(counted[index].shape, dtype=bool)
        if boxes[index] is not None:
            mine = centres[index][:, counted[index]].T
            flat = np.flatnonzero(counted[index])
            low, high = boxes[index]
            for earlier in range(index):
                if boxes[earlier] is None or source_id(meshes[earlier]) == source_id(mesh):
                    continue
                if (boxes[earlier][0] > high).any() or (boxes[earlier][1] < low).any():
                    continue
                theirs = centres[earlier][:, counted[earlier] & ~masks[earlier]].T
                hit = covered_faces(mine, theirs, radius)
                if hit.any():
                    mask.ravel()[flat[hit]] = True
        masks.append(mask)
    return masks


def window_area_cm2(points: np.ndarray, valid: np.ndarray, voxel_um: float) -> float:
    """3D area of a per-pixel surface patch ``[3, h, w]`` over pixels with four valid corners.

    The physical footprint of a render window: nominal pixel counts overstate or understate it
    wherever the mesh is stretched, which is how Sprint 3A's "4 cm^2" boxes came out at 3.8.
    """
    p = np.asarray(points, dtype=np.float64)
    complete = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    p00, p10, p01, p11 = p[:, :-1, :-1], p[:, 1:, :-1], p[:, :-1, 1:], p[:, 1:, 1:]
    area = 0.5 * (
        np.linalg.norm(np.cross(p10 - p00, p01 - p00, axis=0), axis=0)
        + np.linalg.norm(np.cross(p10 - p11, p01 - p11, axis=0), axis=0)
    )
    return float(area[complete].sum() * (voxel_um * 1e-4) ** 2)
