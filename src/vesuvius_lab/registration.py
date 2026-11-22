"""3D XYZ registration of fitted surfaces to a reference mesh (NumPy only).

Scoring a fitted mesh against ink labels needs to know, for every labelled pixel of the
reference canvas, whether a fitted surface passes through the same place on the same sheet, and
where on that fitted surface it lands. This module answers both by geometry alone:

* :func:`project_points` drops points onto a tifxyz grid surface (closest point on the
  piecewise-bilinear surface, by Gauss-Newton from the nearest cell);
* :func:`match_reference_nodes` does that for the reference mesh's nodes against one fitted
  piece, giving each node its landing place and its signed distance along the reference normal;
* :func:`window_mapping` turns node matches into a per-pixel map for a canvas window and keeps,
  where several pieces qualify, the one closest to the reference;
* :func:`winding_consistency` flags a piece that changes sheet inside the reference footprint.

Nothing here reads CT or labels, and nothing here moves a mesh: registration only measures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .tifxyz import (
    QUALITY_LOCKED,
    Tifxyz,
    bilinear_nodes,
    grid_cells,
    node_tangents,
    pixel_offset_of,
)

LATERAL_PER_DISTANCE = 0.1


@dataclass(frozen=True)
class Projection:
    """Closest points of ``N`` query points on one grid surface."""

    row: np.ndarray  # foot point, in grid rows (node units)
    col: np.ndarray
    foot: np.ndarray  # [N, 3] foot point (x, y, z)
    normal: np.ndarray  # [N, 3] unit ``dP/drow x dP/dcol`` of the surface at the foot
    distance: np.ndarray  # [N] |point - foot|
    lateral: np.ndarray  # [N] part of (point - foot) lying in the surface (0 at a true foot)
    ok: np.ndarray  # [N] foot lies inside a fully valid cell and is a true closest point


@dataclass
class ProjectionGrid:
    """Index of every valid four-corner cell. Reuse the reference index across fitted pieces."""

    cells: np.ndarray
    row: np.ndarray
    col: np.ndarray
    tree: cKDTree

    @classmethod
    def of(cls, mesh):
        xyz, valid = np.asarray(mesh.xyz, dtype=np.float64), mesh.valid
        cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        r, c = np.nonzero(cells)
        centres = (
            0.25 * (xyz[:, r, c] + xyz[:, r + 1, c] + xyz[:, r, c + 1] + xyz[:, r + 1, c + 1]).T
        )
        return cls(cells, r, c, cKDTree(centres))


def _evaluate(xyz: np.ndarray, row: np.ndarray, col: np.ndarray):
    """Bilinear position and both tangents at float grid coordinates."""
    height, width = xyz.shape[1:]
    i = np.clip(np.floor(row).astype(np.int64), 0, height - 2)
    j = np.clip(np.floor(col).astype(np.int64), 0, width - 2)
    fi = (row - i)[:, None]
    fj = (col - j)[:, None]
    p00, p10 = xyz[:, i, j].T, xyz[:, i + 1, j].T
    p01, p11 = xyz[:, i, j + 1].T, xyz[:, i + 1, j + 1].T
    position = (1 - fi) * ((1 - fj) * p00 + fj * p01) + fi * ((1 - fj) * p10 + fj * p11)
    along_rows = (1 - fj) * (p10 - p00) + fj * (p11 - p01)
    along_cols = (1 - fi) * (p01 - p00) + fi * (p11 - p10)
    return position, along_rows, along_cols, i, j


def project_points(
    points: np.ndarray,
    mesh: Tifxyz,
    *,
    index: ProjectionGrid | None = None,
    iterations: int = 20,
    lateral_tolerance: float = 0.5,
) -> Projection:
    """Closest point of each query on the mesh's piecewise-bilinear surface.

    Starts at the centre of the nearest fully valid cell and takes damped Gauss-Newton steps in
    grid coordinates. A query whose closest point falls off the mesh or into a hole is reported
    with ``ok = False``: its residual then lies along the surface by more than
    ``lateral_tolerance`` voxels plus ``LATERAL_PER_DISTANCE`` of its distance.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    xyz = np.asarray(mesh.xyz, dtype=np.float64)
    valid = np.asarray(mesh.valid, dtype=bool)
    height, width = valid.shape
    count = len(points)
    empty = Projection(
        row=np.zeros(count),
        col=np.zeros(count),
        foot=np.zeros((count, 3)),
        normal=np.zeros((count, 3)),
        distance=np.full(count, np.inf),
        lateral=np.full(count, np.inf),
        ok=np.zeros(count, dtype=bool),
    )
    if count == 0 or height < 2 or width < 2:
        return empty
    grid = index if index is not None else ProjectionGrid.of(mesh)
    cells = grid.cells
    if not grid.row.size:
        return empty
    seed = grid.tree.query(points)[1]
    row, col = grid.row[seed] + 0.5, grid.col[seed] + 0.5
    alive = np.ones(count, dtype=bool)
    for _ in range(iterations):
        position, along_rows, along_cols, i, j = _evaluate(xyz, row, col)
        alive &= cells[i, j]
        residual = points - position
        a11 = (along_rows * along_rows).sum(axis=1)
        a12 = (along_rows * along_cols).sum(axis=1)
        a22 = (along_cols * along_cols).sum(axis=1)
        g1 = (along_rows * residual).sum(axis=1)
        g2 = (along_cols * residual).sum(axis=1)
        det = a11 * a22 - a12 * a12
        safe = alive & (det > 1e-12)
        det = np.where(safe, det, 1.0)
        step_row = np.where(safe, np.clip((a22 * g1 - a12 * g2) / det, -1.0, 1.0), 0.0)
        step_col = np.where(safe, np.clip((a11 * g2 - a12 * g1) / det, -1.0, 1.0), 0.0)
        row = np.clip(row + step_row, 0.0, height - 1.0)
        col = np.clip(col + step_col, 0.0, width - 1.0)
    position, along_rows, along_cols, i, j = _evaluate(xyz, row, col)
    alive &= cells[i, j]
    normal = np.cross(along_rows, along_cols)
    length = np.linalg.norm(normal, axis=1)
    alive &= length > 1e-9
    normal = normal / np.where(length > 1e-9, length, 1.0)[:, None]
    residual = points - position
    signed = (residual * normal).sum(axis=1)
    lateral = np.linalg.norm(residual - signed[:, None] * normal, axis=1)
    distance = np.linalg.norm(residual, axis=1)
    # On the convex side of a grid line the closest point is the line itself, where the residual
    # leans off either cell's normal by up to half the fold angle; that lean grows with distance.
    ok = alive & (lateral <= lateral_tolerance + LATERAL_PER_DISTANCE * distance)
    return Projection(
        row=row, col=col, foot=position, normal=normal, distance=distance, lateral=lateral, ok=ok
    )


@dataclass(frozen=True)
class NodeMatch:
    """Where each reference node lands on one fitted piece (arrays on the reference grid)."""

    row: np.ndarray  # fitted-grid row of the landing point
    col: np.ndarray
    offset: np.ndarray  # (landing - reference node) . reference normal, in voxels
    cosine: np.ndarray  # fitted normal . reference normal at the landing point
    ok: np.ndarray  # landed on the piece, within the search distance and roughly parallel


def reference_normals(reference: Tifxyz, *, normal_convention: str, normal_sign: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals at the reference nodes, in the verified layer direction, with their mask."""
    t_row, t_col, known = node_tangents(reference.xyz, reference.valid)
    first, second = (t_row, t_col) if normal_convention == "row_cross_col" else (t_col, t_row)
    normal = np.cross(first, second, axis=0) * normal_sign
    length = np.linalg.norm(normal, axis=0)
    known = known & (length > 1e-9)
    return normal / np.where(length > 1e-9, length, 1.0), known


def match_reference_nodes(
    reference: Tifxyz,
    normals: np.ndarray,
    normals_known: np.ndarray,
    piece: Tifxyz,
    *,
    search_distance: float,
    min_abs_cosine: float,
    lateral_tolerance: float = 0.5,
) -> NodeMatch:
    """Project the reference nodes near ``piece`` onto it.

    Only nodes inside the piece's bounding box grown by ``search_distance`` are tried. A node
    matches when it has a true perpendicular foot on the piece no further than
    ``search_distance`` away, where the two surfaces are parallel to within ``min_abs_cosine``.
    """
    shape = reference.grid_shape
    row = np.zeros(shape)
    col = np.zeros(shape)
    offset = np.zeros(shape)
    cosine = np.zeros(shape)
    ok = np.zeros(shape, dtype=bool)
    if not piece.valid.any():
        return NodeMatch(row, col, offset, cosine, ok)
    points = np.asarray(piece.xyz, dtype=np.float64)[:, piece.valid]
    low = points.min(axis=1) - search_distance
    high = points.max(axis=1) + search_distance
    nodes = np.asarray(reference.xyz, dtype=np.float64)
    near = normals_known & ((nodes >= low[:, None, None]) & (nodes <= high[:, None, None])).all(axis=0)
    if not near.any():
        return NodeMatch(row, col, offset, cosine, ok)
    found = project_points(nodes[:, near].T, piece, lateral_tolerance=lateral_tolerance)
    axis = normals[:, near].T
    along = ((found.foot - nodes[:, near].T) * axis).sum(axis=1)
    alignment = (found.normal * axis).sum(axis=1)
    good = found.ok & (found.distance <= search_distance) & (np.abs(alignment) >= min_abs_cosine)
    row[near], col[near], offset[near], cosine[near], ok[near] = found.row, found.col, along, alignment, good
    return NodeMatch(row, col, offset, cosine, ok)


def continuous_cells(match: NodeMatch, max_spread: float) -> np.ndarray:
    """Reference nodes usable for interpolating a match: ``ok`` and locally continuous.

    A reference cell whose four landing points spread more than ``max_spread`` fitted-grid steps
    straddles a tear or a jump of the fitted piece; interpolating across it would invent a
    mapping. Returned as a per-cell mask ``[H - 1, W - 1]``.
    """
    ok = match.ok
    cells = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    for field in (match.row, match.col):
        corners = np.stack([field[:-1, :-1], field[1:, :-1], field[:-1, 1:], field[1:, 1:]])
        cells &= (corners.max(axis=0) - corners.min(axis=0)) <= max_spread
    return cells


@dataclass
class WindowMapping:
    """Per-pixel registration of one reference-canvas window against the fitted pieces."""

    owner: np.ndarray  # [h, w] index into the piece list, -1 where nothing qualifies
    row: np.ndarray  # [h, w] landing place on the owner, in fitted-grid steps
    col: np.ndarray
    offset: np.ndarray  # [h, w] signed distance along the reference normal (voxels)
    cosine: np.ndarray  # [h, w] fitted normal . reference normal
    sources: np.ndarray  # [h, w] number of distinct source pieces qualifying at this pixel


def window_mapping(
    reference: Tifxyz,
    matches: list[NodeMatch],
    source_ids: list[Any],
    rows: tuple[int, int],
    cols: tuple[int, int],
    *,
    pixel_convention: str,
    max_abs_offset: float,
    max_cell_spread: float,
    face_supports=None,
) -> WindowMapping:
    """Register every pixel of ``rows x cols`` to the qualifying piece closest to the reference.

    ``source_ids[k]`` names what piece ``k`` was cut from: blocks of one HerculeX piece share a
    source and overlap by design, so only distinct sources count as duplicate coverage.
    """
    if len(matches) != len(source_ids):
        raise ValueError("one source id per match is required")
    height, width = reference.grid_shape
    pixel_offset = pixel_offset_of(pixel_convention)
    row_cells = grid_cells(rows[0], rows[1], reference.stride, height, pixel_offset)
    col_cells = grid_cells(cols[0], cols[1], reference.stride, width, pixel_offset)
    shape = (rows[1] - rows[0], cols[1] - cols[0])
    best = WindowMapping(
        owner=np.full(shape, -1, dtype=np.int32),
        row=np.zeros(shape, dtype=np.float32),
        col=np.zeros(shape, dtype=np.float32),
        offset=np.full(shape, np.inf, dtype=np.float32),
        cosine=np.zeros(shape, dtype=np.float32),
        sources=np.zeros(shape, dtype=np.uint8),
    )
    seen: dict[Any, np.ndarray] = {}
    ci, cj = row_cells[0][:, None], col_cells[0][None, :]
    for index, match in enumerate(matches):
        cells = continuous_cells(match, max_cell_spread)
        inside = cells[ci, cj]
        if not inside.any():
            continue
        # float32 like the stored best, so two identical pieces compare equal and the first is kept
        offset = bilinear_nodes(match.offset, row_cells, col_cells).astype(np.float32)
        qualifies = inside & (np.abs(offset) <= max_abs_offset)
        if not qualifies.any():
            continue
        row = bilinear_nodes(match.row, row_cells, col_cells)
        col = bilinear_nodes(match.col, row_cells, col_cells)
        if face_supports is not None:
            qualifies[qualifies] = face_supports[index].at(row[qualifies], col[qualifies])
        seen[source_ids[index]] = seen.get(source_ids[index], np.zeros(shape, dtype=bool)) | qualifies
        better = qualifies & (np.abs(offset) < np.abs(best.offset))
        best.owner[better] = index
        best.row[better] = row[better]
        best.col[better] = col[better]
        best.offset[better] = offset[better]
        best.cosine[better] = bilinear_nodes(match.cosine, row_cells, col_cells)[better]
    for mask in seen.values():
        best.sources += mask.astype(np.uint8)
    best.offset[best.owner < 0] = 0.0
    return best


def node_cell_mask(match: NodeMatch, reference: Tifxyz, rows, cols, *, pixel_convention: str, max_cell_spread: float) -> np.ndarray:
    """Pixels of a canvas window lying in reference cells where ``match`` is continuous."""
    height, width = reference.grid_shape
    pixel_offset = pixel_offset_of(pixel_convention)
    row_cells = grid_cells(rows[0], rows[1], reference.stride, height, pixel_offset)
    col_cells = grid_cells(cols[0], cols[1], reference.stride, width, pixel_offset)
    cells = continuous_cells(match, max_cell_spread)
    return cells[row_cells[0][:, None], col_cells[0][None, :]]


def sample_image(image: np.ndarray, valid: np.ndarray, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear samples of ``image`` at float pixel coordinates, with their validity.

    A sample is valid only if all four surrounding pixels are valid and inside the image.
    """
    height, width = image.shape
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    inside = (y >= 0) & (x >= 0) & (y <= height - 1) & (x <= width - 1)
    i = np.clip(np.floor(y).astype(np.int64), 0, max(height - 2, 0))
    j = np.clip(np.floor(x).astype(np.int64), 0, max(width - 2, 0))
    i1 = np.minimum(i + 1, height - 1)
    j1 = np.minimum(j + 1, width - 1)
    fi = np.clip(y - i, 0.0, 1.0)
    fj = np.clip(x - j, 0.0, 1.0)
    ok = inside & valid[i, j] & valid[i1, j] & valid[i, j1] & valid[i1, j1]
    values = (1 - fi) * ((1 - fj) * image[i, j] + fj * image[i, j1]) + fi * (
        (1 - fj) * image[i1, j] + fj * image[i1, j1]
    )
    return np.where(ok, values, 0.0).astype(np.float32), ok


def fitted_winding_support(
    piece, reference, *, search_distance, min_abs_cosine, tolerance, median, index=None
):
    """Reverse-project fitted nodes so an off-sheet portion cannot disappear from the denominator.

    Only a tangential overhang at an outer reference edge or hole is outside the footprint.
    Every other valid fitted node counts, including unsupported normals and rejected landings.
    """
    normals, known = reference_normals(piece, normal_convention="row_cross_col")
    points = piece.xyz[:, piece.valid].T
    found = project_points(points, reference, index=index)
    r, c = found.row, found.col
    h, w = reference.grid_shape
    i, j = np.clip(np.floor(r).astype(int), 0, h - 2), np.clip(np.floor(c).astype(int), 0, w - 2)
    cells = (
        reference.valid[:-1, :-1]
        & reference.valid[1:, :-1]
        & reference.valid[:-1, 1:]
        & reference.valid[1:, 1:]
    )
    padded = np.pad(cells, 1)
    edge = (
        ((r - i < 1e-6) & ~padded[i, j + 1])
        | ((i + 1 - r < 1e-6) & ~padded[i + 2, j + 1])
        | ((c - j < 1e-6) & ~padded[i + 1, j])
        | ((j + 1 - c < 1e-6) & ~padded[i + 1, j + 2])
    )
    outside = edge & (found.lateral > 0.5 + LATERAL_PER_DISTANCE * found.distance)
    tested = ~outside
    cosine = (found.normal * normals[:, piece.valid].T).sum(axis=1)
    accepted = (
        tested
        & found.ok
        & known[piece.valid]
        & (found.distance <= search_distance)
        & (np.abs(cosine) >= min_abs_cosine)
    )
    offset = ((points - found.foot) * found.normal).sum(axis=1)
    consistent = (
        accepted & (np.abs(offset - median) <= tolerance)
        if median is not None
        else np.zeros_like(tested)
    )
    return {
        "fitted_nodes": len(points),
        "outside_reference_footprint": int(outside.sum()),
        "tested_fitted_nodes": int(tested.sum()),
        "accepted_fitted_nodes": int(accepted.sum()),
        "rejected_or_unmatched_fitted_nodes": int((tested & ~accepted).sum()),
        "consistent_fitted_nodes": int(consistent.sum()),
        "share_consistent_of_tested": float(consistent.sum() / tested.sum())
        if tested.any()
        else None,
    }


def locked_landings(mesh, row, col):
    """Test the four actual source nodes of each fractional grid landing."""
    h, w = mesh.grid_shape
    i, j = (
        np.clip(np.floor(row).astype(int), 0, h - 2),
        np.clip(np.floor(col).astype(int), 0, w - 2),
    )
    locked = mesh.quality == QUALITY_LOCKED
    return (
        (row >= 0)
        & (col >= 0)
        & (row <= h - 1)
        & (col <= w - 1)
        & locked[i, j]
        & locked[i + 1, j]
        & locked[i, j + 1]
        & locked[i + 1, j + 1]
    )


def winding_consistency(match: NodeMatch, tolerance: float) -> dict[str, Any]:
    """Whether one piece stays on one sheet across the reference footprint.

    Uses every reference node that landed on the piece within the search distance. A piece on a
    single sheet keeps a near-constant offset from the reference, whichever sheet that is; a
    piece that switches sheet has two offset populations. ``share_within_tolerance`` is the share
    of nodes within ``tolerance`` voxels of the piece's own median offset.
    """
    offsets = match.offset[match.ok]
    if offsets.size == 0:
        return {"nodes": 0, "median_offset_vox": None, "share_within_tolerance": None}
    median = float(np.median(offsets))
    return {
        "nodes": int(offsets.size),
        "median_offset_vox": median,
        "p05_offset_vox": float(np.percentile(offsets, 5)),
        "p95_offset_vox": float(np.percentile(offsets, 95)),
        "share_within_tolerance": float((np.abs(offsets - median) <= tolerance).mean()),
        "tolerance_vox": float(tolerance),
        "normal_agreement_sign": int(np.sign(np.median(match.cosine[match.ok]))),
    }


# ------------------------------------------------------------------------------------------
# Display orientation
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Dihedral:
    """One of the eight axis-aligned orientations: transpose first, then the flips."""

    transpose: bool
    flip_rows: bool
    flip_cols: bool

    def apply(self, image: np.ndarray) -> np.ndarray:
        out = np.swapaxes(image, -2, -1) if self.transpose else image
        if self.flip_rows:
            out = out[..., ::-1, :]
        if self.flip_cols:
            out = out[..., ::-1]
        return np.ascontiguousarray(out)

    def to_json(self) -> dict[str, bool]:
        return {"transpose": self.transpose, "flip_rows": self.flip_rows, "flip_cols": self.flip_cols}

    def map_points(self, y: np.ndarray, x: np.ndarray, shape_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Where pixel coordinates of the original ``shape_hw`` image land after :meth:`apply`."""
        height, width = shape_hw
        if self.transpose:
            y, x, height, width = x, y, width, height
        if self.flip_rows:
            y = (height - 1) - y
        if self.flip_cols:
            x = (width - 1) - x
        return y, x


def display_orientation(match: NodeMatch, reference_stride: float, piece_stride: float) -> Dihedral | None:
    """The orientation that makes a fitted piece read the way the reference canvas does.

    Fits the linear map from canvas pixels to fitted-piece pixels over the matched nodes and
    snaps it to the nearest axis-aligned orientation. This is display matching for blind review
    only (so a fitted panel is not mirrored or turned relative to the known-text control); it
    never changes what is sampled or scored. ``None`` if too few nodes matched.
    """
    ok = match.ok
    if int(ok.sum()) < 16:
        return None
    grid_rows, grid_cols = np.nonzero(ok)
    design = np.stack([grid_rows * reference_stride, grid_cols * reference_stride, np.ones(len(grid_rows))], axis=1)
    target = np.stack([match.row[ok] * piece_stride, match.col[ok] * piece_stride], axis=1)
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    jacobian = solution[:2].T  # d(piece row, piece col) / d(canvas row, canvas col)
    if abs(jacobian[0, 0]) + abs(jacobian[1, 1]) >= abs(jacobian[0, 1]) + abs(jacobian[1, 0]):
        return Dihedral(transpose=False, flip_rows=bool(jacobian[0, 0] < 0), flip_cols=bool(jacobian[1, 1] < 0))
    # piece row follows the canvas column and piece column the canvas row: transpose, then flip
    return Dihedral(transpose=True, flip_rows=bool(jacobian[1, 0] < 0), flip_cols=bool(jacobian[0, 1] < 0))
