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

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import ndimage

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
