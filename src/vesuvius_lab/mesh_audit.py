"""3D geometry audit of tifxyz meshes over valid, seam-free, once-counted faces.

A face is one grid cell (four nodes, two triangles). It is counted only if all four nodes are
valid and none of its four edges is a seam jump. Blocks cut from one HerculeX piece overlap by
design, so each block counts only the faces it owns; faces that a different piece already
covers in 3D are reported as duplicate coverage and excluded as well.

Seam jumps are detected on the mesh as fitted. The mesh a render samples has been smoothed
upstream, which would smear a jump across several cells and hide it, so the seam mask of the
fitted mesh is passed on to the audit of its sampling mesh (same grid).
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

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
    support: FaceSupport | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Area and distortion of one mesh over counted faces; returns ``(report, counted_mask)``.

    ``duplicate`` marks faces another source piece already covers (see :func:`covered_faces`).
    """
    faces = face_geometry(mesh, seam_rows, seam_cols)
    owned = owned_faces(mesh)
    duplicate = np.zeros_like(owned) if duplicate is None else duplicate
    counted = faces.complete & ~faces.seam & owned & ~duplicate
    retained = (
        faces.area.copy() if support is None else (support.fraction * support.areas).sum(axis=2)
    )
    if support is not None:
        duplicate = counted & (retained == 0)
        counted &= ~duplicate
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
            "counted": float(retained[counted].sum() * cm2),
            "excluded_seam_jump": float(faces.area[faces.seam & owned].sum() * cm2),
            "excluded_duplicate_coverage": float(
                (faces.area[faces.complete & ~faces.seam & owned].sum() - retained[counted].sum())
                * cm2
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
        report["area_cm2"]["counted_all_nodes_locked"] = float(
            retained[counted & all_locked].sum() * cm2
        )
    return report, counted


def covered_faces(centres, others, radius):
    """Exact neighbour lookup, including every point in a crowded bucket."""
    if not len(others):
        return np.zeros(len(centres), bool)
    return cKDTree(others).query(centres)[0] <= radius


_UNIT = Polygon([(0, 0), (1, 0), (0, 1)])
_EPS = 1e-12


@dataclass
class FaceSupport:
    """Retained area of both triangles per grid cell, with exact partial polygons in barycentric coordinates."""

    fraction: np.ndarray
    areas: np.ndarray
    partial: dict

    def at(self, row, col):
        """Membership of piece-grid positions, with the last node assigned to the last cell."""
        h, w = self.fraction.shape[:2]
        i, j = (
            np.clip(np.floor(row).astype(int), 0, h - 1),
            np.clip(np.floor(col).astype(int), 0, w - 1),
        )
        u, v = col - j, row - i
        half = (u + v > 1).astype(int)
        retained = (self.fraction[i, j, half] > 0) & (u >= 0) & (v >= 0) & (u <= 1) & (v <= 1)
        partial = retained & (self.fraction[i, j, half] < 1)
        if partial.any():
            ids = np.ravel_multi_index((i[partial], j[partial], half[partial]), self.fraction.shape)
            order = np.argsort(ids, kind="stable")
            cells = ids[order]
            pixels = np.flatnonzero(partial)[order]
            boundaries = np.r_[0, np.flatnonzero(np.diff(cells)) + 1, len(cells)]
            for start, stop in itertools.pairwise(boundaries):
                select = pixels[start:stop]
                key = np.unravel_index(cells[start], self.fraction.shape)
                x, y = u.flat[select], v.flat[select]
                if key[2]:
                    x, y = 1 - x, 1 - y
                retained.flat[select] = shapely.intersects_xy(self.partial[key], x, y)
        return retained

    def window_area(self, origin, valid, stride):
        """Voxel squared in the panel's valid pixel quads, clipped against retained face polygons."""
        quads = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        if not quads.any():
            return 0.0
        y0, x0 = np.array(origin) / stride
        h, w = np.array(quads.shape) / stride
        footprint = shapely.box(x0, y0, x0 + w, y0 + h)
        if not quads.all():
            edges = np.diff(np.pad(quads.astype(np.int8), ((0, 0), (1, 1))), axis=1)
            row, left = np.nonzero(edges == 1)
            _, right = np.nonzero(edges == -1)
            footprint = shapely.union_all(
                shapely.box(
                    x0 + left / stride,
                    y0 + row / stride,
                    x0 + right / stride,
                    y0 + (row + 1) / stride,
                )
            )
        i, j, k = np.nonzero(self.fraction)
        inside = (i + 1 > y0) & (i < y0 + h) & (j + 1 > x0) & (j < x0 + w)
        total = 0.0
        for r, c, side in zip(i[inside], j[inside], k[inside]):
            local = self.partial.get((r, c, side), _UNIT)
            sign = 1 - 2 * side
            geom = affine_transform(local, [sign, 0, 0, sign, c + side, r + side])
            total += 2 * self.areas[r, c, side] * _safe_intersection(footprint, geom).area
        return float(total)


def _polygonal(geom):
    """Extract only polygonal components after repairing a degenerate GEOS geometry."""
    repaired = shapely.make_valid(geom)
    if repaired.geom_type in ("Polygon", "MultiPolygon"):
        return repaired
    if repaired.geom_type == "GeometryCollection":
        polys = [
            part
            for part in repaired.geoms
            if part.geom_type in ("Polygon", "MultiPolygon") and not part.is_empty
        ]
        return shapely.unary_union(polys) if polys else Polygon()
    return Polygon()


def _safe_intersection(a, b, grid_size: float = 1e-7):
    """Polygon intersection with a deterministic grid-snapped fallback on GEOS TopologyException."""
    try:
        return a.intersection(b)
    except shapely.errors.GEOSException:
        pa, pb = _polygonal(a), _polygonal(b)
        if pa.is_empty or pb.is_empty:
            return Polygon()
        return _polygonal(shapely.intersection(pa, pb, grid_size=grid_size))


def _safe_difference_union(base, clips, grid_size: float = 1e-7):
    """Subtract a list of clip geometries from ``base``, falling back cleanly on GEOS TopologyException."""
    try:
        return base.difference(shapely.union_all(clips))
    except shapely.errors.GEOSException:
        polys = [p for p in (_polygonal(c) for c in clips) if not p.is_empty]
        if not polys:
            return base
        return _polygonal(
            shapely.difference(
                base, shapely.union_all(polys, grid_size=grid_size), grid_size=grid_size
            )
        )


def _slab(vertices, distances, radius):
    """Clip a triangle in the target plane's coordinates to the two normal-distance halfspaces."""
    poly = list(zip(vertices, distances))
    for sign in (1, -1):
        output = []
        for (a, da), (b, db) in zip(poly, poly[1:] + poly[:1]):
            ina, inb = sign * da <= radius, sign * db <= radius
            if ina:
                output.append((a, da))
            if ina != inb:
                t = (sign * radius - da) / (db - da)
                output.append((a + t * (b - a), sign * radius))
        poly = output
    return Polygon([v for v, _ in poly]) if len(poly) >= 3 else Polygon()


def face_union(meshes, counted, radius, min_abs_normal_cosine):
    """Once-counted union of eligible 3-D triangles in deterministic priority order.

    Project earlier retained geometry orthogonally onto each later triangle. Only sections
    within the distance slab and normal tolerance participate. The tree is a broad phase;
    polygon clipping, including partial overlap, determines the retained area.
    """
    supports = [
        FaceSupport(np.zeros((*mask.shape, 2)), np.zeros((*mask.shape, 2)), {}) for mask in counted
    ]
    order = sorted(
        range(len(meshes)),
        key=lambda i: (
            source_id(meshes[i]),
            meshes[i].meta.get("piece", -1),
            hashlib.sha256(meshes[i].xyz.tobytes() + counted[i].tobytes()).digest(),
        ),
    )
    vertices, indices = [], []
    for index in order:
        xyz = meshes[index].xyz.transpose(1, 2, 0)
        r, c = np.nonzero(counted[index])
        p, q, t, b = xyz[r, c], xyz[r, c + 1], xyz[r + 1, c], xyz[r + 1, c + 1]
        vertices.append(
            np.stack([np.stack([p, q, t], axis=1), np.stack([b, t, q], axis=1)], axis=1).reshape(
                -1, 3, 3
            )
        )
        indices.extend((index, int(y), int(x), k) for y, x in zip(r, c) for k in (0, 1))
    if not indices:
        return supports
    tri = np.concatenate(vertices).astype(np.float64)
    base = tri[:, 0]
    u, v = tri[:, 1] - base, tri[:, 2] - base
    cross = np.cross(u, v)
    magnitude = np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(magnitude[:, None], 1e-30)
    dual = np.stack([np.cross(v, normal), np.cross(normal, u)], axis=1) / np.maximum(
        magnitude[:, None, None], 1e-30
    )
    centres = tri.mean(axis=1)
    extent = np.linalg.norm(tri - centres[:, None], axis=2).max(axis=1)
    max_extent = extent.max()
    tree = cKDTree(centres)
    fractions = np.ones(len(tri))
    partial = {}
    # The bulk rejection avoids polygon operations for disjoint neighbours on a regular sheet.
    for start in range(0, len(tri), 256):
        end = min(start + 256, len(tri))
        groups = tree.query_ball_point(centres[start:end], extent[start:end] + max_extent + radius)
        targets = np.repeat(np.arange(start, end), [len(group) for group in groups])
        sources = np.concatenate(groups).astype(int)
        parallel = np.abs((normal[targets] * normal[sources]).sum(axis=1)) >= min_abs_normal_cosine
        earlier = (sources < targets) & parallel
        targets, sources = targets[earlier], sources[earlier]
        delta = tri[sources] - base[targets, None]
        uv = delta @ dual[targets].transpose(0, 2, 1)
        dz = (delta * normal[targets, None]).sum(axis=2)
        keep = (
            (dz.min(1) <= radius)
            & (dz.max(1) >= -radius)
            & (uv.max(axis=1) > _EPS).all(1)
            & (uv.min(axis=1) < 1 - _EPS).all(1)
            & (uv.sum(2).min(1) < 1 - _EPS)
        )
        pairs = {}
        for target, src, coords, dist in zip(targets[keep], sources[keep], uv[keep], dz[keep]):
            pairs.setdefault(target, []).append((src, coords, dist))
        for target in range(start, end):
            if magnitude[target] <= _EPS:
                fractions[target] = 0
                continue
            clips = []
            for src, coords, dist in pairs.get(target, ()):
                if fractions[src] == 0:
                    continue
                shape = _slab(coords, dist, radius)
                if src in partial:
                    p, q, t = coords
                    x, y = q - p, t - p
                    other = affine_transform(partial[src], [x[0], y[0], x[1], y[1], *p])
                    shape = _safe_intersection(shape, other)
                if not shape.is_empty:
                    clips.append(shape)
            if clips:
                rest = _safe_difference_union(_UNIT, clips)
                fraction = 2 * rest.area
                if fraction <= _EPS:
                    fractions[target] = 0
                elif fraction < 1 - _EPS:
                    fractions[target], partial[target] = fraction, rest
    for n, (index, r, c, k) in enumerate(indices):
        support = supports[index]
        support.fraction[r, c, k] = fractions[n]
        support.areas[r, c, k] = magnitude[n] / 2
        if n in partial:
            support.partial[r, c, k] = partial[n]
    return supports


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
