"""tifxyz surface meshes: strict I/O, SHA-256 identity, normals and per-pixel geometry.

A tifxyz folder holds ``x.tif``, ``y.tif``, ``z.tif`` (float32 grids of level-0 voxel
coordinates), ``meta.json`` and, for HerculeX pieces, ``quality.npy``. Grid node ``(i, j)`` maps
to render pixel ``(i * stride, j * stride)`` with ``stride = 1 / meta["scale"]``; positions
between nodes are bilinear, as in ``ScrollPrize/villa`` VC3D and in HerculeX's column sampler.

Two rules keep a render tied to the mesh on disk (Sprint 3A lost this link):

* a mesh is rendered only through :func:`load_verified`, which re-reads the folder and checks
  every file against the SHA-256 recorded when it was written;
* nothing here smooths, bridges or extrapolates a mesh. Any such step happens upstream and its
  result is what gets written, hashed and reloaded.

NumPy and Pillow only, so every code path runs on the workstation's test suite.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .storage import sha256_file

QUALITY_UNKNOWN, QUALITY_LOCKED, QUALITY_INTERPOLATED = 0, 1, 2
QUALITY_CODES = (QUALITY_UNKNOWN, QUALITY_LOCKED, QUALITY_INTERPOLATED)
INVALID_COORDINATE = -1.0
COORDINATE_FILES = ("x.tif", "y.tif", "z.tif")
NORMAL_CONVENTIONS = ("row_cross_col", "col_cross_row")
_MAX_STRIDE_ERROR = 1e-4


class TifxyzError(ValueError):
    """A tifxyz folder is malformed, inconsistent, or does not match its recorded hashes."""


@dataclass(frozen=True)
class Tifxyz:
    """One surface grid. ``xyz`` is ``[3, H, W]`` float32 in ``(x, y, z)`` order."""

    xyz: np.ndarray
    valid: np.ndarray
    stride: float
    meta: dict[str, Any]
    quality: np.ndarray | None = None

    @property
    def grid_shape(self) -> tuple[int, int]:
        return int(self.xyz.shape[1]), int(self.xyz.shape[2])

    @property
    def pixel_shape(self) -> tuple[int, int]:
        """Render size with both end nodes included: ``(H - 1) * stride + 1`` per side."""
        height, width = self.grid_shape
        return round((height - 1) * self.stride) + 1, round((width - 1) * self.stride) + 1


@dataclass(frozen=True)
class VerifiedMesh:
    """A mesh re-read from disk whose files matched their recorded SHA-256 digests."""

    mesh: Tifxyz
    folder: Path
    file_sha256: dict[str, str]
    content_sha256: str


# ------------------------------------------------------------------------------------------
# Files
# ------------------------------------------------------------------------------------------


def read_float_tiff(path: Path) -> np.ndarray:
    """A single-channel 32-bit float TIFF as a float32 array."""
    with Image.open(path) as image:
        if image.mode != "F":
            raise TifxyzError(f"{path}: expected a 32-bit float TIFF, got Pillow mode {image.mode!r}")
        array = np.array(image, dtype=np.float32)
    if array.ndim != 2:
        raise TifxyzError(f"{path}: expected a 2D grid, got shape {array.shape}")
    return array


def write_float_tiff(path: Path, array: np.ndarray) -> None:
    """Write a 2D float32 grid as an uncompressed 32-bit float TIFF (bit-exact on reload)."""
    grid = np.ascontiguousarray(array, dtype=np.float32)
    if grid.ndim != 2:
        raise TifxyzError(f"{path}: expected a 2D grid, got shape {grid.shape}")
    Image.fromarray(grid).save(path, format="TIFF")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate JSON key among {sorted(keys)}")
    return dict(pairs)


def stride_of(meta: dict[str, Any]) -> float:
    """Voxels (and render pixels) between neighbouring grid nodes, from ``meta["scale"]``."""
    scale = meta.get("scale")
    if not isinstance(scale, list) or len(scale) != 2:
        raise TifxyzError(f"meta.json scale must be [sx, sy], got {scale!r}")
    sx, sy = float(scale[0]), float(scale[1])
    if not (sx > 0 and sy > 0) or abs(sx - sy) > 1e-9:
        raise TifxyzError(f"meta.json scale must be positive and isotropic, got {scale!r}")
    stride = 1.0 / sx
    nearest = round(stride)
    if nearest >= 1 and abs(stride - nearest) <= _MAX_STRIDE_ERROR * nearest:
        stride = float(nearest)
    recorded = meta.get("stride")
    if recorded is not None and abs(float(recorded) - stride) > _MAX_STRIDE_ERROR * stride:
        raise TifxyzError(f"meta.json stride {recorded!r} disagrees with 1/scale = {stride}")
    return stride


def validity_of(xyz: np.ndarray) -> np.ndarray:
    """Nodes that carry a position: finite and ``x > 0`` (both writers store -1 for none)."""
    return np.isfinite(xyz).all(axis=0) & (xyz[0] > 0)


def read_tifxyz(folder: Path, *, require_quality: bool = False) -> Tifxyz:
    """Read and cross-check one tifxyz folder. Raises :class:`TifxyzError` on any mismatch."""
    folder = Path(folder)
    try:
        # Upstream writers emit NaN for a statistic they could not compute; that is not a reason
        # to refuse a mesh, whose identity is its file hashes. Duplicate keys still are.
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except (OSError, ValueError) as exc:
        raise TifxyzError(f"{folder}: unreadable meta.json ({exc})") from exc
    if not isinstance(meta, dict):
        raise TifxyzError(f"{folder}: meta.json must be a JSON object")
    if meta.get("format") != "tifxyz":
        raise TifxyzError(f"{folder}: meta.json format is {meta.get('format')!r}, expected 'tifxyz'")
    planes = [read_float_tiff(folder / name) for name in COORDINATE_FILES]
    if len({plane.shape for plane in planes}) != 1:
        raise TifxyzError(f"{folder}: x/y/z grids differ in shape {[p.shape for p in planes]}")
    xyz = np.stack(planes)
    valid = validity_of(xyz)
    quality = None
    quality_path = folder / "quality.npy"
    if quality_path.is_file():
        quality = np.load(quality_path, allow_pickle=False)
        if quality.shape != valid.shape or quality.dtype != np.uint8:
            raise TifxyzError(
                f"{folder}: quality.npy is {quality.dtype}{quality.shape}, expected uint8{valid.shape}"
            )
        if not np.isin(quality, QUALITY_CODES).all():
            raise TifxyzError(f"{folder}: quality.npy holds codes outside {QUALITY_CODES}")
        if not np.array_equal(quality != QUALITY_UNKNOWN, valid):
            raise TifxyzError(f"{folder}: quality.npy disagrees with the grid's valid nodes")
    elif require_quality:
        raise TifxyzError(f"{folder}: quality.npy is required but missing")
    mask_path = folder / "valid.npy"
    if mask_path.is_file():
        mask = np.load(mask_path, allow_pickle=False)
        if mask.dtype != np.bool_ or not np.array_equal(mask, valid):
            raise TifxyzError(f"{folder}: valid.npy disagrees with the grid's valid nodes")
    return Tifxyz(xyz=xyz, valid=valid, stride=stride_of(meta), meta=meta, quality=quality)


def content_sha256(mesh: Tifxyz) -> str:
    """Encoding-independent digest of a mesh: shape, positions, validity and quality."""
    digest = hashlib.sha256()
    digest.update(json.dumps([list(mesh.xyz.shape), mesh.stride]).encode("ascii"))
    digest.update(np.ascontiguousarray(mesh.xyz, dtype="<f4").tobytes())
    digest.update(np.ascontiguousarray(mesh.valid, dtype=np.uint8).tobytes())
    if mesh.quality is not None:
        digest.update(b"quality")
        digest.update(np.ascontiguousarray(mesh.quality, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def folder_sha256(folder: Path) -> dict[str, str]:
    """SHA-256 of every file directly inside a tifxyz folder, by name."""
    return {path.name: sha256_file(path) for path in sorted(Path(folder).iterdir()) if path.is_file()}


def write_tifxyz(folder: Path, mesh: Tifxyz) -> dict[str, str]:
    """Write a mesh (grids, ``quality.npy``, ``valid.npy``, ``meta.json``); return file hashes.

    Invalid nodes are stored as -1 in all three grids, so the validity mask on disk and the
    one recomputed on reload are the same thing.
    """
    folder = Path(folder)
    if not np.array_equal(mesh.valid, validity_of(mesh.xyz)):
        raise TifxyzError("mesh.valid must equal the validity of its coordinates")
    if mesh.quality is not None and not np.array_equal(mesh.quality != QUALITY_UNKNOWN, mesh.valid):
        raise TifxyzError("mesh.quality must be non-zero exactly at valid nodes")
    folder.mkdir(parents=True, exist_ok=False)
    for axis, name in enumerate(COORDINATE_FILES):
        write_float_tiff(folder / name, np.where(mesh.valid, mesh.xyz[axis], INVALID_COORDINATE))
    np.save(folder / "valid.npy", mesh.valid.astype(np.bool_), allow_pickle=False)
    if mesh.quality is not None:
        np.save(folder / "quality.npy", mesh.quality.astype(np.uint8), allow_pickle=False)
    (folder / "meta.json").write_text(json.dumps(mesh.meta, indent=1, sort_keys=True), encoding="utf-8")
    return folder_sha256(folder)


def load_verified(folder: Path, expected_sha256: dict[str, str]) -> VerifiedMesh:
    """Re-read a mesh from disk, refusing it unless every file matches ``expected_sha256``.

    The file set must match as well: an extra or missing file is a mismatch.
    """
    folder = Path(folder)
    observed = folder_sha256(folder)
    problems = [
        f"{name}: recorded {expected_sha256.get(name, 'absent')!s:.12}, "
        f"on disk {observed.get(name, 'absent')!s:.12}"
        for name in sorted(set(expected_sha256) | set(observed))
        if expected_sha256.get(name) != observed.get(name)
    ]
    if problems:
        raise TifxyzError(f"{folder}: mesh on disk does not match its receipt: {'; '.join(problems)}")
    mesh = read_tifxyz(folder)
    return VerifiedMesh(
        mesh=mesh, folder=folder, file_sha256=observed, content_sha256=content_sha256(mesh)
    )


# ------------------------------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------------------------------


def node_tangents(xyz: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-node tangents ``dP/drow`` and ``dP/dcol`` in voxels per grid step, with their mask.

    A central difference where both neighbours are valid, else the one-sided difference that
    exists. A node with no valid neighbour along an axis has no tangent and is masked out.
    """
    points = np.asarray(xyz, dtype=np.float64)
    tangents = []
    known = np.asarray(valid, dtype=bool).copy()
    for axis in (1, 2):
        moved = np.moveaxis(points, axis, 1)
        mask = np.moveaxis(np.asarray(valid, dtype=bool), axis - 1, 0)
        ahead = np.zeros_like(moved)
        behind = np.zeros_like(moved)
        has_ahead = np.zeros_like(mask)
        has_behind = np.zeros_like(mask)
        ahead[:, :-1] = moved[:, 1:] - moved[:, :-1]
        behind[:, 1:] = moved[:, 1:] - moved[:, :-1]
        has_ahead[:-1] = mask[1:] & mask[:-1]
        has_behind[1:] = mask[1:] & mask[:-1]
        count = has_ahead.astype(np.float64) + has_behind.astype(np.float64)
        total = ahead * has_ahead + behind * has_behind
        tangent = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        tangents.append(np.moveaxis(tangent, 1, axis))
        known &= np.moveaxis(count > 0, 0, axis - 1)
    return tangents[0], tangents[1], known


PIXEL_OFFSETS = {"node": 0.0, "center": 0.5}


def pixel_offset_of(convention: str) -> float:
    """Where a render pixel sits on the grid: ``(pixel + offset) / stride`` grid steps.

    ``"center"`` (+0.5) is how VC3D rendered the published surface volumes: verified against
    the published w040 stack, where it gives r = 0.9999 and ``"node"`` gives r = 0.988.
    ``"node"`` (+0) is HerculeX's own convention, with a pixel on every grid node.
    """
    if convention not in PIXEL_OFFSETS:
        raise ValueError(f"pixel convention must be one of {sorted(PIXEL_OFFSETS)}, got {convention!r}")
    return PIXEL_OFFSETS[convention]


def grid_cells(
    start: int, stop: int, stride: float, nodes: int, pixel_offset: float = 0.0, step: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Grid cell and in-cell fraction of each pixel in ``[start, stop)`` along one axis."""
    position = (np.arange(start, stop, step, dtype=np.float64) + pixel_offset) / stride
    if position.size and (position[0] < 0 or position[-1] > nodes - 1 + 1e-9):
        raise ValueError(
            f"pixels [{start}, {stop}) leave the grid of {nodes} nodes at stride {stride}"
        )
    cell = np.clip(np.floor(position).astype(np.int64), 0, nodes - 2)
    return cell, position - cell


def bilinear_nodes(field: np.ndarray, rows, cols) -> np.ndarray:
    """Bilinear values of a ``[..., H, W]`` node field at the pixels of ``rows x cols``."""
    (ci, fi), (cj, fj) = rows, cols
    fi = fi[:, None]
    fj = fj[None, :]
    top = field[..., ci[:, None], cj[None, :]] * (1 - fj) + field[..., ci[:, None], cj[None, :] + 1] * fj
    low = (
        field[..., ci[:, None] + 1, cj[None, :]] * (1 - fj)
        + field[..., ci[:, None] + 1, cj[None, :] + 1] * fj
    )
    return top * (1 - fi) + low * fi


def cell_mask(node_mask: np.ndarray, rows, cols) -> np.ndarray:
    """Pixels whose grid cell has all four corner nodes set in ``node_mask``."""
    ci, cj = rows[0][:, None], cols[0][None, :]
    return node_mask[ci, cj] & node_mask[ci + 1, cj] & node_mask[ci, cj + 1] & node_mask[ci + 1, cj + 1]


def locked_pixels(mesh: Tifxyz, rows: tuple[int, int], cols: tuple[int, int], *, pixel_convention: str) -> np.ndarray:
    """Render pixels of ``rows x cols`` whose grid cell has all four nodes LOCKED by the fit.

    Everything else that renders sits on a cell with at least one node the fit interpolated or
    the sampling mesh bridged: still sampled from CT, but at a position the fit did not lock.
    """
    if mesh.quality is None:
        raise TifxyzError("the mesh carries no quality.npy")
    offset = pixel_offset_of(pixel_convention)
    height, width = mesh.grid_shape
    row_cells = grid_cells(rows[0], rows[1], mesh.stride, height, offset)
    col_cells = grid_cells(cols[0], cols[1], mesh.stride, width, offset)
    return cell_mask(mesh.quality == QUALITY_LOCKED, row_cells, col_cells)


@dataclass(frozen=True)
class SurfacePatch:
    """Per-pixel surface geometry of a rectangle of a mesh's render grid."""

    points: np.ndarray  # [3, h, w] float32, (x, y, z) voxels
    normals: np.ndarray  # [3, h, w] float32 unit vectors
    valid: np.ndarray  # [h, w] bool
    origin: tuple[int, int]  # (row0, col0) on the mesh's render grid


def pixel_surface(
    mesh: Tifxyz,
    rows: tuple[int, int],
    cols: tuple[int, int],
    *,
    normal_convention: str,
    pixel_convention: str,
    normal_sign: int = 1,
    step: int = 1,
) -> SurfacePatch:
    """Positions and unit normals at every render pixel of ``rows x cols`` (half-open ranges).

    Position and both tangents are bilinear between the four nodes of the pixel's grid cell;
    the normal is the normalized cross product of the interpolated tangents, the construction
    VC3D's ``grid_normal`` uses. ``normal_convention`` names the operand order
    (``row_cross_col`` is ``dP/drow x dP/dcol``), ``normal_sign`` flips the result and
    ``pixel_convention`` places pixels on the grid (see :func:`pixel_offset_of`). A pixel is
    valid only if all four nodes of its cell are valid and have tangents.
    """
    if normal_convention not in NORMAL_CONVENTIONS:
        raise ValueError(f"normal_convention must be one of {NORMAL_CONVENTIONS}")
    if normal_sign not in (1, -1):
        raise ValueError(f"normal_sign must be +1 or -1, got {normal_sign!r}")
    offset = pixel_offset_of(pixel_convention)
    height, width = mesh.grid_shape
    if height < 2 or width < 2:
        raise TifxyzError(f"a {height}x{width} grid has no cells to render")
    (r0, r1), (c0, c1) = rows, cols
    if not (0 <= r0 < r1 and 0 <= c0 < c1):
        raise ValueError(f"pixel range {rows} x {cols} is empty or negative")
    t_row, t_col, known = node_tangents(mesh.xyz, mesh.valid)
    row_cells = grid_cells(r0, r1, mesh.stride, height, offset, step)
    col_cells = grid_cells(c0, c1, mesh.stride, width, offset, step)
    valid = cell_mask(known, row_cells, col_cells)
    points = bilinear_nodes(np.asarray(mesh.xyz, dtype=np.float64), row_cells, col_cells)
    along_rows = bilinear_nodes(t_row, row_cells, col_cells)
    along_cols = bilinear_nodes(t_col, row_cells, col_cells)
    first, second = (along_rows, along_cols) if normal_convention == "row_cross_col" else (along_cols, along_rows)
    normals = np.cross(first, second, axis=0) * normal_sign
    length = np.linalg.norm(normals, axis=0)
    valid &= length > 1e-9
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 1e-9)
    return SurfacePatch(
        points=np.where(valid, points, 0.0).astype(np.float32),
        normals=np.where(valid, normals, 0.0).astype(np.float32),
        valid=valid,
        origin=(int(r0), int(c0)),
    )
