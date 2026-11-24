"""Where to put the ink models' layer window on a fitted piece (NumPy and SciPy only).

An ink model reads a window of CT layers along the surface normal. On a published mesh the window
sits where the model was trained to find it. On a fitted piece somebody has to choose the depth,
and the known-writing sampling study compares the choices against labelled ink:

* ``per_piece_face``: one depth for the whole piece, from the face of its mean CT profile. This is
  what the Stage 1 runner does (``colab_stage1_herculex.calibrate_piece``).
* ``shift_+N``: that same window moved N voxels along the normal, for a sweep.
* ``per_column_face``: the face found per column, as HerculeX's own sampling finds it
  (:func:`face_position_map` mirrors ``sampling/fibre_faces.py`` and ``hx_face_depth``).
* ``published_depth``: the depth of the published mesh at every pixel (:func:`surface_offset_nodes`).
  It needs the answer, so it is not a method. It is the most any re-snapping of a fitted piece onto
  a surface prediction could recover without moving the piece sideways.

The functions here hold the arithmetic; ``scripts/colab_w040_sampling_study.py`` samples CT and
runs the models.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from scipy import ndimage

from . import flat_inference as fi
from . import registration, tifxyz

FACE_SEARCH_LAYERS = 8  # HerculeX sampling/fibre_faces.py: FACE_SEARCH
FACE_SMOOTHING = (0.7, 2.5, 2.5)  # same file, searched(): Gaussian sigmas over (layers, rows, cols)
_FLAT_CURVE = 1e-3  # hx_face_depth: below this the three falls are treated as collinear
_MIN_MEASURED_SHARE = 0.2  # of the smoothing kernel's weight, for a column's face to be estimated
_MIN_FALL = 1.0  # grey levels between neighbouring layers; less is smoothing leaking in, not a face
PER_PIECE, PER_COLUMN, PUBLISHED = "per_piece_face", "per_column_face", "published_depth"


def shift_name(shift: float) -> str:
    """The placement name of a whole-voxel shift of the per-piece window (0 is the window itself)."""
    return PER_PIECE if shift == 0 else f"shift_{int(shift):+d}"


def face_position_map(
    stack: np.ndarray,
    measured: np.ndarray,
    offsets: Sequence[float],
    *,
    search: int = FACE_SEARCH_LAYERS,
    sigmas: tuple[float, float, float] = FACE_SMOOTHING,
) -> np.ndarray:
    """Per column, where the sheet's face lies along the normal: its steepest fall, to a sub-voxel.

    ``stack`` is ``[L, h, w]`` with layer ``l`` at ``offsets[l]`` voxels from the mesh; the offsets
    ascend by one voxel and are 0 at the middle layer. As in HerculeX, the layers within
    ``search`` of the middle are smoothed (a little along the normal, more across the sheet), the
    steepest fall between neighbouring layers is found per column, and a parabola through that
    fall and its two neighbours places it within the voxel. Smoothing ignores columns that were
    not ``measured``. Returns the face position in voxels, NaN where a column was not measured or
    its steepest fall is under one grey level (HerculeX has no such floor; real CT always clears it).
    """
    offsets = np.asarray(offsets, dtype=np.float64)
    layers = stack.shape[0]
    middle = layers // 2
    if layers % 2 == 0 or offsets.shape != (layers,):
        raise ValueError("the stack needs an odd number of layers and one offset per layer")
    if not np.allclose(np.diff(offsets), 1.0) or offsets[middle] != 0.0:
        raise ValueError("offsets must ascend by one voxel and be 0 at the middle layer")
    pad = int(np.ceil(3 * sigmas[0]))
    low, high = middle - search - pad, middle + search + pad + 1
    if low < 0 or high > layers:
        raise ValueError(f"a {layers}-layer stack is too short to search {search} layers either side")
    complete = np.asarray(measured, dtype=bool)
    weight = complete.astype(np.float32)
    values = stack[low:high].astype(np.float32) * weight
    share = ndimage.gaussian_filter(weight, sigmas[1:], mode="constant")
    smoothed = ndimage.gaussian_filter(values, sigmas, mode=("nearest", "constant", "constant"))
    # A column at a corner of the block still has a quarter of the kernel on measured columns.
    supported = share > _MIN_MEASURED_SHARE
    smoothed = np.divide(smoothed, share, out=np.zeros_like(smoothed), where=supported)

    searched = smoothed[pad : pad + 2 * search + 1]
    falls = np.diff(searched, axis=0)
    steepest = np.clip(np.argmin(falls, axis=0), 1, falls.shape[0] - 2)

    def fall_at(index: np.ndarray) -> np.ndarray:
        return np.take_along_axis(falls, index[None], axis=0)[0]

    before, here, after = fall_at(steepest - 1), fall_at(steepest), fall_at(steepest + 1)
    curve = before - 2.0 * here + after
    bent = np.abs(curve) > _FLAT_CURVE
    within = np.where(bent, 0.5 * (before - after) / np.where(bent, curve, 1.0), 0.0)
    position = offsets[middle - search] + steepest + 0.5 + np.clip(within, -1.0, 1.0)
    return np.where(complete & supported & (here <= -_MIN_FALL), position, np.nan)


def surface_offset_nodes(
    piece: tifxyz.Tifxyz,
    reference: tifxyz.Tifxyz,
    *,
    reference_sign: int,
    max_abs_offset: float,
    index: registration.ProjectionGrid | None = None,
) -> np.ndarray:
    """Per piece node, how far it lies from the reference surface along the reference normal.

    ``reference_sign`` turns the reference's ``row x col`` normal into its declared layer
    direction, so the sign is that of the registration's offsets: a piece two voxels on the far
    side of the published mesh reads -2. NaN where the node has no perpendicular foot on the
    reference or lies further than ``max_abs_offset`` from it.
    """
    field = np.full(piece.grid_shape, np.nan)
    if not piece.valid.any():
        return field
    nodes = np.asarray(piece.xyz, dtype=np.float64)[:, piece.valid].T
    found = registration.project_points(nodes, reference, index=index)
    signed = ((nodes - found.foot) * found.normal).sum(axis=1) * reference_sign
    field[piece.valid] = np.where(found.ok & (np.abs(signed) <= max_abs_offset), signed, np.nan)
    return field


def node_field_to_pixels(
    field: np.ndarray,
    mesh: tifxyz.Tifxyz,
    rows: tuple[int, int],
    cols: tuple[int, int],
    *,
    pixel_convention: str,
) -> np.ndarray:
    """A node field at the render pixels of ``rows x cols``; NaN unless all four cell nodes hold a value."""
    offset = tifxyz.pixel_offset_of(pixel_convention)
    height, width = mesh.grid_shape
    row_cells = tifxyz.grid_cells(rows[0], rows[1], mesh.stride, height, offset)
    col_cells = tifxyz.grid_cells(cols[0], cols[1], mesh.stride, width, offset)
    known = np.isfinite(field)
    values = tifxyz.bilinear_nodes(np.where(known, field, 0.0), row_cells, col_cells)
    return np.where(tifxyz.cell_mask(known, row_cells, col_cells), values, np.nan)


def moved_surface(
    points: np.ndarray, normals: np.ndarray, valid: np.ndarray, centre: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The surface moved along its normals by ``centre`` voxels per pixel, and where that is defined."""
    defined = valid & np.isfinite(centre)
    distance = np.where(defined, centre, 0.0).astype(np.float32)
    return (points + distance[None] * normals).astype(np.float32), defined


def depth_statistics(values: np.ndarray) -> dict[str, Any] | None:
    """Percentiles of a set of depths or depth differences in voxels (None when there are none)."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    marks = np.percentile(values, (5, 25, 50, 75, 95))
    return {
        "pixels": int(values.size),
        **{f"p{p}": round(float(v), 3) for p, v in zip((5, 25, 50, 75, 95), marks, strict=True)},
        **{f"share_abs_le_{t}": round(float((np.abs(values) <= t).mean()), 4) for t in (1, 2, 3)},
    }


def depth_agreement(first: np.ndarray, second: np.ndarray) -> dict[str, Any] | None:
    """How two per-pixel depth choices compare where both exist: their difference and correlation."""
    both = np.isfinite(first) & np.isfinite(second)
    if int(both.sum()) < 2:
        return None
    a, b = first[both].astype(np.float64), second[both].astype(np.float64)
    spread = a.std() * b.std()
    return {
        "difference_vox": depth_statistics(a - b),
        "pearson_r": round(float(((a - a.mean()) * (b - b.mean())).mean() / spread), 4) if spread > 0 else None,
    }


def recovers_known_writing(row: dict[str, Any], rule: dict[str, float]) -> bool:
    """Whether one placement's scores meet the study's pre-stated reading (all three parts)."""
    recall, auc, reverse = row.get("recall@0.50"), row.get("auc"), row.get("reverse_auc")
    return bool(
        recall is not None
        and auc is not None
        and reverse is not None
        and recall >= rule["min_recall_at_0.50"]
        and auc >= rule["min_auc"]
        and reverse <= rule["max_reverse_auc"]
    )


# ------------------------------------------------------------------------------------------
# Reading beside the blank parts of a piece (the gap study)
# ------------------------------------------------------------------------------------------
#
# A fitted piece fills only part of its raster, and the Stage 1 read blanks more of it: cells its
# mesh lacks, columns CT did not reach, and cells the once-counted union gives to another piece.
# The detectors normalize each tile by order statistics over every voxel of the tile, blanks
# included (``flat_inference.robust_mad_normalize``, as upstream does). On a published segment
# blanks are rare. On a fitted piece a tile can be a third blank, and its statistics no longer
# describe the papyrus in it.


def measured_normalize(patch: np.ndarray, shown: np.ndarray) -> np.ndarray:
    """Upstream's tile normalization with its statistics taken over the sampled voxels only.

    ``patch`` is the raw ``[Z, H, W]`` tile and ``shown`` its ``[H, W]`` mask of sampled columns.
    The sampled voxels are normalized by ``flat_inference.robust_mad_normalize`` among themselves;
    every other voxel becomes 0, which is where that normalization puts the median. A tile with
    nothing blank comes out exactly as upstream normalizes it.
    """
    if patch.shape[1:] != shown.shape:
        raise ValueError(f"tile {patch.shape} and its mask {shown.shape} differ in size")
    out = np.zeros(patch.shape, dtype=np.float32)
    if shown.any():
        out[:, shown] = fi.robust_mad_normalize(patch[:, shown])
    return out


def predict_tiles(
    window: np.ndarray,
    shown: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
    *,
    patch_size: int,
    stride: int,
    batch_size: int = 8,
    workers: int = 1,
    normalize: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    parent_hw: tuple[int, int] | None = None,
    roi_bounds: tuple[int, int, int, int] | None = None,
    fetch_origin: tuple[int, int] = (0, 0),
) -> dict[str, np.ndarray]:
    """Forward and reversed-depth maps of a ``[Z, H, W]`` window, tile by tile.

    The schedule, the batches, the skipping of all-zero tiles and the Hann blend are those of
    ``flat_inference.sliding_window_predict``; with ``normalize`` left out so is every value.
    ``normalize(raw_tile, shown_tile)`` replaces the normalization, and a tile with nothing shown
    is then skipped as well. ``workers`` threads prepare the tiles; the result does not depend on it.
    """
    patch_size, stride, batch_size = int(patch_size), int(stride), int(batch_size)
    _, slab_h, slab_w = window.shape
    if shown.shape != (slab_h, slab_w):
        raise ValueError(f"window {window.shape} and its mask {shown.shape} differ in size")
    full_h, full_w = (int(v) for v in (parent_hw if parent_hw is not None else (slab_h, slab_w)))
    fetch_y0, fetch_x0 = (int(v) for v in fetch_origin)
    roi = fi.validate_roi_bounds((full_h, full_w), roi_bounds) if roi_bounds is not None else (0, full_h, 0, full_w)
    weights = (
        fi.hann_importance_map(patch_size) if stride < patch_size else np.ones((patch_size, patch_size), np.float32)
    )
    blends = {name: fi.BlendAccumulator((roi[1] - roi[0], roi[3] - roi[2]), weights) for name in ("forward", "reverse")}
    mask_layer = shown[None].astype(np.uint8)

    def prepare(origin: tuple[int, int]) -> np.ndarray | None:
        y0, x0 = origin
        extent = {"valid_h": min(patch_size, full_h - y0), "valid_w": min(patch_size, full_w - x0)}
        raw = fi.read_padded_patch(window, y0 - fetch_y0, x0 - fetch_x0, patch_size, **extent)
        if not raw.any():
            return None
        if normalize is None:
            return fi.robust_mad_normalize(raw)
        seen = fi.read_padded_patch(mask_layer, y0 - fetch_y0, x0 - fetch_x0, patch_size, **extent)[0] > 0
        return normalize(raw, seen) if seen.any() else None

    origins = fi.intersecting_tile_origins((full_h, full_w), patch_size, stride, roi)
    pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))
    for first in range(0, len(origins), batch_size):
        chunk = origins[first : first + batch_size]
        kept = [(origin, patch) for origin, patch in zip(chunk, pool.map(prepare, chunk), strict=True) if patch is not None]
        if not kept:
            continue
        batch = np.stack([patch for _, patch in kept])[:, None]
        for name, blend in blends.items():
            oriented = batch if name == "forward" else np.ascontiguousarray(batch[:, :, ::-1])
            tiles = np.asarray(predict(oriented))
            if tiles.shape != (len(kept), patch_size, patch_size) or not np.isfinite(tiles).all():
                raise ValueError(f"predict returned {tiles.shape} or non-finite values for {name}")
            for ((y0, x0), _), tile in zip(kept, tiles, strict=True):
                blend.add_clipped(
                    y0, x0, tile,
                    valid_h=min(patch_size, full_h - y0), valid_w=min(patch_size, full_w - x0), roi_bounds=roi,
                )
    pool.shutdown()
    return {name: blend.finalize() for name, blend in blends.items()}


def blank_distance(fed: np.ndarray) -> np.ndarray:
    """Pixels from each fed pixel of a raster to the nearest blank one; past the raster is blank."""
    return ndimage.distance_transform_edt(np.pad(fed, 1, constant_values=False))[1:-1, 1:-1].astype(np.float32)


def recall_by_distance(
    probability: np.ndarray, ink: np.ndarray, distance: np.ndarray, edges: Sequence[float], threshold: float = 0.5
) -> list[dict[str, Any]]:
    """Share of the labelled ink ``ink`` called at ``threshold``, in bands of ``distance``.

    ``edges`` are ascending band limits; a band holds ``low < distance <= high`` and the last is open.
    """
    rows = []
    limits = [*map(float, edges), float("inf")]
    for low, high in itertools.pairwise(limits):
        band = ink & (distance > low) & (distance <= high)
        count = int(band.sum())
        rows.append(
            {
                "from_px": low,
                "to_px": high if np.isfinite(high) else None,
                "ink_px": count,
                "recall": round(float((probability[band] >= threshold).mean()), 4) if count else None,
            }
        )
    return rows
