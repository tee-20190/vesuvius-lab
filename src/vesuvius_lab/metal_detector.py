"""Whole-scroll Stage-1 ink metal detector -> top-K VC3D-cc0c530 Grid A1 seeder.

Ingests arbitrary directories of coarse whole-scroll ``tifxyz`` wraps/pieces (from
``ScrollPrize/villa fit_spiral``, ``HerculeX Trace 1.5``, or multi-patch VC3D batches),
scores ``2x2 cm`` candidate windows from fast ``shift=0`` forward/reversed screening maps
(zero multi-shift autofocus / zero D4-TTA -> 20-50x faster than full Laser-Focus),
applies 3D spatial NMS (>= 15 mm separation) plus 3D KD-tree exclusion of already-read
meshes, and emits a turnkey ``VC3D-cc0c530`` Grid A1 ``140-175 gen`` growth protocol JSON
directly consumable by ``vesuvius_lab.surface_growth`` and ``colab_grow_runner.py``.

Pure NumPy/SciPy (zero top-level PyTorch import so lazy-torch contracts remain intact).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import ct_sampling as cs
from . import surface_growth as sg
from . import tifxyz
from . import villa_reader as vr

HOLDOUT_SCROLLS: frozenset[str] = frozenset({"PHERC1447", "PHERC0841"})
DEFAULT_TARGET_PIXEL_UM: float = 9.362
DEFAULT_WINDOW_MM: float = vr.WINDOW_MM  # 20.0 mm
DEFAULT_LATTICE_PX: int = vr.LATTICE_PX  # 512 px
DEFAULT_NMS_RADIUS_MM: float = 15.0
DEFAULT_EXCLUDE_RADIUS_MM: float = 15.0
DEFAULT_TOP_K: int = 12
DEFAULT_VC3D_GENERATIONS: int = 150
DEFAULT_VC3D_WEIGHT_PRESET: str = "balanced"
DEFAULT_MAX_CHUNK_PX: int = 4096
DEFAULT_CHUNK_OVERLAP_PX: int = 2136
DEFAULT_RENDER_BAND_PX: int = 2048
DEFAULT_STROKE_THRESHOLD: float = 0.60
DEFAULT_STROKE_MIN_PX: int = 25
DEFAULT_S3_PREFETCH_WORKERS: int = 32
MAX_S3_PREFETCH_WORKERS: int = 64
DEFAULT_S3_MAX_RETRIES: int = 4
MAX_S3_RETRIES: int = 10
DEFAULT_S3_BACKOFF_BASE: float = 0.25
DEFAULT_S3_LOOKAHEAD_CHUNKS: int = 2
MAX_S3_LOOKAHEAD_CHUNKS: int = 8
_RETRYABLE_VOLUME_ERROR_MARKERS: tuple[str, ...] = (
    "transport error",
    "http 408",
    "http 429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "timed out",
    "timeout",
    "connection reset",
    "temporarily unavailable",
)


@dataclass(frozen=True)
class PieceRef:
    """One discovered ``tifxyz`` surface piece on disk."""

    name: str
    path: Path
    rel_path: str


def validate_not_holdout(scroll: str) -> str:
    """Refuse sealed holdouts (PHerc1447, PHerc0841) at every screening & seeding entry point."""
    clean = str(scroll).strip()
    if clean.upper() in HOLDOUT_SCROLLS:
        raise ValueError(
            f"Refusing holdout scroll {clean!r}: PHerc1447 is permanently sealed and "
            "PHerc0841 is reserved strictly for final quantitative evaluation."
        )
    return clean


def _is_tifxyz_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "x.tif").is_file()
        and (path / "y.tif").is_file()
        and (path / "z.tif").is_file()
        and (path / "meta.json").is_file()
    )


def discover_tifxyz_pieces(
    roots: Sequence[Path | str],
    *,
    max_pieces: int | None = None,
) -> tuple[list[PieceRef], dict[str, Any]]:
    """Recursively discover all valid ``tifxyz`` piece folders under ``roots``.

    Supports flat VC3D patch directories, ``villa fit_spiral`` ``wNNN.tifxyz`` directories,
    nested ``HerculeX Trace 1.5`` output trees, or direct paths to individual ``tifxyz`` folders.
    Deduplicates resolved paths and disambiguates colliding basenames deterministically.
    """
    if isinstance(roots, (str, Path)):
        root_list = [Path(roots)]
    else:
        root_list = [Path(r) for r in roots]

    found_paths: list[tuple[Path, Path]] = []
    seen_resolved: set[Path] = set()
    missing_roots: list[str] = []

    for root in root_list:
        if not root.exists():
            missing_roots.append(str(root))
            continue
        r_res = root.resolve()
        if _is_tifxyz_dir(r_res):
            if r_res not in seen_resolved:
                seen_resolved.add(r_res)
                found_paths.append((r_res.parent, r_res))
            continue
        # Discover via meta.json files to handle arbitrary nesting cleanly and fast
        for meta_file in sorted(r_res.rglob("meta.json")):
            cand_dir = meta_file.parent
            if _is_tifxyz_dir(cand_dir):
                c_res = cand_dir.resolve()
                if c_res not in seen_resolved:
                    seen_resolved.add(c_res)
                    found_paths.append((r_res, c_res))

    found_paths.sort(key=lambda pair: (pair[1].name, str(pair[1])))

    # Disambiguate colliding piece basenames deterministically using relative parent prefix
    name_counts: dict[str, int] = {}
    for _, p in found_paths:
        name_counts[p.name] = name_counts.get(p.name, 0) + 1

    pieces: list[PieceRef] = []
    used_names: set[str] = set()
    for base_root, p in found_paths:
        try:
            rel = p.relative_to(base_root).as_posix()
        except ValueError:
            rel = p.name
        if name_counts[p.name] == 1 and p.name not in used_names:
            piece_name = p.name
        else:
            safe_rel = rel.replace("/", "__").replace("\\", "__")
            piece_name = safe_rel
            suffix = 2
            while piece_name in used_names:
                piece_name = f"{safe_rel}_{suffix}"
                suffix += 1
        used_names.add(piece_name)
        pieces.append(PieceRef(name=piece_name, path=p, rel_path=rel))

    total_found = len(pieces)
    if max_pieces is not None and int(max_pieces) > 0:
        pieces = pieces[: int(max_pieces)]

    summary = {
        "roots_requested": [str(r) for r in root_list],
        "missing_roots": missing_roots,
        "total_discovered": total_found,
        "selected_count": len(pieces),
    }
    return pieces, summary


def iter_piece_chunks(
    height: int,
    width: int,
    *,
    max_chunk_px: int = DEFAULT_MAX_CHUNK_PX,
    overlap_px: int = 2136,
) -> list[tuple[int, int, int, int]]:
    """Partition a ``(height, width)`` piece into overlapping spatial chunks for bounded RAM.

    Small pieces (``height <= max_chunk_px`` and ``width <= max_chunk_px``) yield a single
    ``(0, height, 0, width)`` chunk. Mega-wraps (e.g. ``fit_spiral`` ``20,000 x 25,000 px``)
    are split into tiles with at least ``overlap_px`` overlap so every ``2x2 cm`` candidate
    window fits completely inside at least one tile without OOM.
    """
    h, w = int(height), int(width)
    cap = max(256, int(max_chunk_px))
    ov = max(0, min(int(overlap_px), cap - 128))
    if h <= cap and w <= cap:
        return [(0, h, 0, w)]

    def _axis_spans(length: int) -> list[tuple[int, int]]:
        if length <= cap:
            return [(0, length)]
        step = max(128, cap - ov)
        spans: list[tuple[int, int]] = []
        pos = 0
        while pos < length:
            end = min(length, pos + cap)
            start = max(0, end - cap)
            if not spans or (start, end) != spans[-1]:
                spans.append((start, end))
            if end >= length:
                break
            pos += step
        return spans

    r_spans = _axis_spans(h)
    c_spans = _axis_spans(w)
    return [(r0, r1, c0, c1) for r0, r1 in r_spans for c0, c1 in c_spans]


def estimate_piece_area_cm2(mesh: tifxyz.Tifxyz, pixel_um: float = DEFAULT_TARGET_PIXEL_UM) -> float:
    """Fast approximate valid surface area in ``cm^2`` from valid grid node count & dynamic ``mesh.stride``."""
    n_valid = int(mesh.valid.sum())
    if n_valid == 0:
        return 0.0
    node_cm = float(mesh.stride) * float(pixel_um) / 10_000.0
    return round(n_valid * node_cm * node_cm, 4)


def iter_valid_piece_chunks(
    mesh: tifxyz.Tifxyz,
    *,
    max_chunk_px: int = DEFAULT_MAX_CHUNK_PX,
    overlap_px: int = 2136,
    min_chunk_valid: float = 0.15,
) -> tuple[list[tuple[int, int, int, int]], int]:
    """Partition ``mesh`` into bounded pixel chunks, skipping empty/sparse chunks in O(1) grid time.

    Designed for mega-sheets such as ``broekzak/herculex_sheets`` ``hx5`` (up to ``1.88M x 31k px``
    at ``stride=16``) as well as ``villa fit_spiral`` wraps (``stride=20``) and ``HerculeX Trace 1.5``
    pieces (``stride=8``). Returns ``(valid_chunks, skipped_sparse_count)``.
    """
    gh, gw = mesh.grid_shape
    if gh < 2 or gw < 2:
        return [], 0
    stride = float(mesh.stride)
    pix_h = max(1, math.floor((gh - 1) * stride))
    pix_w = max(1, math.floor((gw - 1) * stride))
    raw_chunks = iter_piece_chunks(pix_h, pix_w, max_chunk_px=max_chunk_px, overlap_px=overlap_px)

    min_vf = float(min_chunk_valid)
    kept: list[tuple[int, int, int, int]] = []
    skipped = 0
    for r0, r1, c0, c1 in raw_chunks:
        gi0 = max(0, math.floor(r0 / stride))
        gi1 = min(gh, math.ceil(r1 / stride) + 1)
        gj0 = max(0, math.floor(c0 / stride))
        gj1 = min(gw, math.ceil(c1 / stride) + 1)
        if gi1 - gi0 < 2 or gj1 - gj0 < 2:
            skipped += 1
            continue
        vf = float(mesh.valid[gi0:gi1, gj0:gj1].mean())
        if vf < min_vf:
            skipped += 1
            continue
        kept.append((r0, r1, c0, c1))
    return kept, skipped


def slice_submesh_for_pixel_box(
    mesh: tifxyz.Tifxyz,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
) -> tuple[tifxyz.Tifxyz, tuple[int, int], tuple[int, int]]:
    """Slice a minimal sub-mesh (with ``+-1`` node tangent halo) covering render pixels ``[r0, r1) x [c0, c1)``.

    Prevents allocating full-grid ``node_tangents`` on ``1.88M px`` mega-sheets while producing
    bit-identical surface points and unit normals inside ``[r0, r1) x [c0, c1)``.
    """
    gh, gw = mesh.grid_shape
    stride = float(mesh.stride)
    stride_int = round(stride)
    if abs(stride - stride_int) > 1e-4:
        raise ValueError(f"Non-integer mesh stride {stride} unsupported for pixel slicing")
    gi0 = max(0, math.floor(r0 / stride) - 1)
    gj0 = max(0, math.floor(c0 / stride) - 1)
    gi1 = min(gh, math.ceil(r1 / stride) + 2)
    gj1 = min(gw, math.ceil(c1 / stride) + 2)
    sub_mesh = tifxyz.Tifxyz(
        xyz=mesh.xyz[:, gi0:gi1, gj0:gj1],
        valid=mesh.valid[gi0:gi1, gj0:gj1],
        stride=stride,
        meta=mesh.meta,
        quality=mesh.quality[gi0:gi1, gj0:gj1] if mesh.quality is not None else None,
    )
    loc_r0 = int(r0) - gi0 * stride_int
    loc_r1 = int(r1) - gi0 * stride_int
    loc_c0 = int(c0) - gj0 * stride_int
    loc_c1 = int(c1) - gj0 * stride_int
    max_loc_r = (sub_mesh.grid_shape[0] - 1) * stride_int
    max_loc_c = (sub_mesh.grid_shape[1] - 1) * stride_int
    loc_r1 = min(loc_r1, max_loc_r)
    loc_c1 = min(loc_c1, max_loc_c)
    return sub_mesh, (loc_r0, loc_r1), (loc_c0, loc_c1)


def compute_shift0_render_offsets(
    *,
    pixel_um: float,
    target_pixel_um: float | None = None,
    model_depth: int = 17,
) -> list[int]:
    """Minimal shift=0 normal offsets needed to cover ``model_depth`` after optional scale matching."""
    half = int(model_depth) // 2
    dst_um = float(target_pixel_um) if target_pixel_um is not None else float(pixel_um)
    ratio = dst_um / float(pixel_um)
    need_half = half if abs(ratio - 1.0) <= 1e-4 else math.ceil(half * ratio) + 1
    return list(range(-need_half, need_half + 1))


def _box_chunks_from_spec(
    spec: cs.ArraySpec, low: Sequence[int], high: Sequence[int]
) -> list[cs.ChunkIndex]:
    """Compute in-bounds ``(cz, cy, cx)`` chunk indices intersecting half-open box ``[low, high)``."""
    grid = tuple(-(-s // c) for s, c in zip(spec.shape, spec.chunks, strict=True))
    spans = [
        range(max(a, 0) // c, min(-(-min(b, s) // c), g)) if min(b, s) > max(a, 0) else range(0)
        for a, b, s, c, g in zip(low, high, spec.shape, spec.chunks, grid, strict=True)
    ]
    return [(cz, cy, cx) for cz in spans[0] for cy in spans[1] for cx in spans[2]]


def _required_chunks_for_submesh(
    sub_mesh: tifxyz.Tifxyz,
    volume_spec: cs.ArraySpec,
    loc_r0: int,
    loc_r1: int,
    loc_c0: int,
    loc_c1: int,
    offsets: Sequence[int],
    *,
    tile: int = 256,
    max_box_voxels: int = cs.BLOCK_VOXEL_BUDGET,
    max_axis_span: int | None = None,
) -> list[cs.ChunkIndex]:
    """Fast O(grid_nodes) exact conservative planner of unique S3 Zarr chunks for a sub-mesh box.

    Mirrors ``ct_sampling._plan_surface_blocks(..., tile=tile)``:
    - Filters to 4-corner-valid grid cells (matching ``tifxyz.cell_mask``) so ``valid=False``
      wrap seams, tear gaps, and stray isolated nodes are skipped cleanly.
    - Recursively halves any tile whose 3D voxel AABB exceeds ``max_box_voxels``
      (``cs.BLOCK_VOXEL_BUDGET``) or whose single-axis voxel span exceeds ``max_axis_span``
      (default ``max(2 * tile, 512)``), preventing mega-sheet wrap-seam / tear discontinuities
      from exploding into multi-GB whole-scroll Cartesian chunk boxes while retaining 0
      unprefetched misses inside ``sample_layers`` on continuous surfaces.
    - Falls back to tight per-corner boxes on any single degenerate stretched grid cell whose
      own 4 corners still exceed ``max_box_voxels`` or ``max_axis_span``.
    """
    gh, gw = sub_mesh.grid_shape
    if gh < 2 or gw < 2 or loc_r1 <= loc_r0 or loc_c1 <= loc_c0:
        return []
    stride = float(sub_mesh.stride)
    if stride <= 0.0:
        return []

    pad = math.ceil(max((abs(float(o)) for o in offsets), default=0.0)) + 2
    tile_px = max(1, int(tile))
    budget = max(1, int(max_box_voxels))
    span_cap = max(2 * tile_px, 512) if max_axis_span is None else max(1, int(max_axis_span))
    unique: dict[cs.ChunkIndex, None] = {}
    xyz = sub_mesh.xyz
    node_ok = np.asarray(sub_mesh.valid, dtype=bool) & np.isfinite(xyz).all(axis=0)
    cell_ok = node_ok[:-1, :-1] & node_ok[1:, :-1] & node_ok[:-1, 1:] & node_ok[1:, 1:]
    if not cell_ok.any():
        return []

    def _plan_cells(ci0: int, ci1: int, cj0: int, cj1: int) -> None:
        if ci1 <= ci0 or cj1 <= cj0:
            return
        sub_cells = cell_ok[ci0:ci1, cj0:cj1]
        if not sub_cells.any():
            return
        n_mask = np.zeros((ci1 - ci0 + 1, cj1 - cj0 + 1), dtype=bool)
        n_mask[:-1, :-1] |= sub_cells
        n_mask[1:, :-1] |= sub_cells
        n_mask[:-1, 1:] |= sub_cells
        n_mask[1:, 1:] |= sub_cells
        pts = xyz[:, ci0 : ci1 + 1, cj0 : cj1 + 1][:, n_mask].astype(np.float64)
        # points are (x, y, z); Zarr chunks are indexed (z, y, x).
        low_zyx = [
            math.floor(float(pts[2].min())) - pad,
            math.floor(float(pts[1].min())) - pad,
            math.floor(float(pts[0].min())) - pad,
        ]
        high_zyx = [
            math.floor(float(pts[2].max())) + pad + 2,
            math.floor(float(pts[1].max())) + pad + 2,
            math.floor(float(pts[0].max())) + pad + 2,
        ]
        ext_z = max(0, high_zyx[0] - low_zyx[0])
        ext_y = max(0, high_zyx[1] - low_zyx[1])
        ext_x = max(0, high_zyx[2] - low_zyx[2])
        box_voxels = float(ext_z) * float(ext_y) * float(ext_x)
        if box_voxels > budget or max(ext_z, ext_y, ext_x) > span_cap:
            if ci1 - ci0 > 1 or cj1 - cj0 > 1:
                if ci1 - ci0 >= cj1 - cj0:
                    mid = (ci0 + ci1) // 2
                    _plan_cells(ci0, mid, cj0, cj1)
                    _plan_cells(mid, ci1, cj0, cj1)
                else:
                    mid = (cj0 + cj1) // 2
                    _plan_cells(ci0, ci1, cj0, mid)
                    _plan_cells(ci0, ci1, mid, cj1)
                return
            # Single stretched 1x1 cell still spanning > budget/span_cap across a bridged tear:
            # emit tight per-corner chunk boxes rather than a huge empty interior Cartesian box.
            for k in range(pts.shape[1]):
                c_low = [
                    math.floor(float(pts[2, k])) - pad,
                    math.floor(float(pts[1, k])) - pad,
                    math.floor(float(pts[0, k])) - pad,
                ]
                c_high = [
                    math.floor(float(pts[2, k])) + pad + 2,
                    math.floor(float(pts[1, k])) + pad + 2,
                    math.floor(float(pts[0, k])) + pad + 2,
                ]
                for idx in _box_chunks_from_spec(volume_spec, c_low, c_high):
                    unique[idx] = None
            return
        for idx in _box_chunks_from_spec(volume_spec, low_zyx, high_zyx):
            unique[idx] = None

    for y0 in range(int(loc_r0), int(loc_r1), tile_px):
        y1 = min(int(loc_r1), y0 + tile_px)
        ci0 = max(0, math.floor(y0 / stride))
        ci1 = min(gh - 1, math.floor((y1 - 1) / stride) + 1)
        if ci1 <= ci0:
            continue
        for x0 in range(int(loc_c0), int(loc_c1), tile_px):
            x1 = min(int(loc_c1), x0 + tile_px)
            cj0 = max(0, math.floor(x0 / stride))
            cj1 = min(gw - 1, math.floor((x1 - 1) / stride) + 1)
            if cj1 <= cj0:
                continue
            _plan_cells(ci0, ci1, cj0, cj1)
    return list(unique)


def required_chunks_for_mesh_box(
    mesh: tifxyz.Tifxyz,
    volume_spec: cs.ArraySpec,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    *,
    offsets: Sequence[int] | None = None,
    tile: int = 256,
) -> list[cs.ChunkIndex]:
    """Return unique in-bounds ``(cz, cy, cx)`` S3 Zarr chunks needed to render ``[r0, r1) x [c0, c1)``."""
    sub_mesh, loc_rows, loc_cols = slice_submesh_for_pixel_box(mesh, r0, r1, c0, c1)
    off = list(range(-8, 9)) if offsets is None else [int(v) for v in offsets]
    return _required_chunks_for_submesh(
        sub_mesh,
        volume_spec,
        loc_rows[0],
        loc_rows[1],
        loc_cols[0],
        loc_cols[1],
        off,
        tile=tile,
    )


def _is_retryable_s3_error(exc: BaseException) -> bool:
    """Distinguish transient S3/network errors from permanent corruption/auth/schema errors."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, cs.VolumeError):
        msg = str(exc).lower()
        return any(marker in msg for marker in _RETRYABLE_VOLUME_ERROR_MARKERS)
    return False


def _validate_s3_prefetch_params(
    *,
    max_workers: int,
    max_retries: int,
    backoff_base: float,
) -> tuple[int, int, float]:
    workers = int(max_workers)
    retries = int(max_retries)
    backoff = float(backoff_base)
    if workers < 1 or workers > MAX_S3_PREFETCH_WORKERS:
        raise ValueError(
            f"max_workers must be in [1, {MAX_S3_PREFETCH_WORKERS}], got {max_workers!r}"
        )
    if retries < 0 or retries > MAX_S3_RETRIES:
        raise ValueError(f"max_retries must be in [0, {MAX_S3_RETRIES}], got {max_retries!r}")
    if not math.isfinite(backoff) or backoff < 0.0:
        raise ValueError(f"backoff_base must be finite and >= 0.0, got {backoff_base!r}")
    return workers, retries, backoff


def prefetch_s3_zarr_chunks(
    volume: Any,
    chunk_indices: Sequence[cs.ChunkIndex],
    *,
    max_workers: int = DEFAULT_S3_PREFETCH_WORKERS,
    max_retries: int = DEFAULT_S3_MAX_RETRIES,
    backoff_base: float = DEFAULT_S3_BACKOFF_BASE,
    batch_size: int | None = None,
    disk_only: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Concurrently prefetch unique S3 Zarr chunks with bounded concurrency and retry isolation.

    Preserves deterministic deduplicated chunk ordering, validates concurrency bounds
    (``1 <= max_workers <= MAX_S3_PREFETCH_WORKERS``), retries transient S3/network errors with
    exponential backoff (isolating retries per chunk when a batch fails), and fails fast on
    permanent errors (e.g. chunk-size/SHA mismatch or HTTP 403). When ``disk_only=True`` and the
    volume fetcher supports ``warm_to_disk``, warms directly to local disk cache without evicting
    hot chunks from the volume's in-memory LRU cache.
    """
    eff_workers, eff_retries, eff_backoff = _validate_s3_prefetch_params(
        max_workers=max_workers,
        max_retries=max_retries,
        backoff_base=backoff_base,
    )
    if batch_size is not None and int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")

    t0 = time.perf_counter()
    spec = getattr(volume, "spec", None)
    grid = (
        tuple(-(-s // c) for s, c in zip(spec.shape, spec.chunks, strict=True))
        if isinstance(spec, cs.ArraySpec)
        else None
    )

    unique: list[cs.ChunkIndex] = []
    seen: set[cs.ChunkIndex] = set()
    for raw_idx in chunk_indices:
        idx = (int(raw_idx[0]), int(raw_idx[1]), int(raw_idx[2]))
        if idx in seen:
            continue
        if grid is not None and not (0 <= idx[0] < grid[0] and 0 <= idx[1] < grid[1] and 0 <= idx[2] < grid[2]):
            continue
        seen.add(idx)
        unique.append(idx)

    if not unique:
        return {
            "requested": len(chunk_indices),
            "unique_in_bounds": 0,
            "ram_hits": 0,
            "loaded": 0,
            "disk_warmed": 0,
            "batches": 0,
            "retries": 0,
            "workers": eff_workers,
            "disk_only": bool(disk_only),
            "seconds": round(time.perf_counter() - t0, 4),
        }

    # Disk-only lookahead warming (zero RAM LRU eviction while GPU/sampler uses active chunks)
    fetch_obj = getattr(volume, "_fetch", None)
    warm_disk = getattr(fetch_obj, "warm_to_disk", None)
    if disk_only and callable(warm_disk):
        cache_lock = getattr(volume, "_cache_lock", None)
        cache_map = getattr(volume, "_cache", None)
        if cache_lock is not None and cache_map is not None:
            with cache_lock:
                to_warm = [idx for idx in unique if idx not in cache_map]
                ram_hits = len(unique) - len(to_warm)
        else:
            to_warm = unique
            ram_hits = 0

        def _warm_one(idx: cs.ChunkIndex) -> tuple[int, int]:
            retries_used = 0
            for attempt in range(eff_retries + 1):
                try:
                    warm_disk(idx)
                    return 1, retries_used
                except Exception as exc:
                    if attempt < eff_retries and _is_retryable_s3_error(exc):
                        retries_used += 1
                        delay = min(30.0, eff_backoff * (2**attempt))
                        if delay > 0.0:
                            sleep(delay)
                        continue
                    raise
            return 0, retries_used  # pragma: no cover

        disk_warmed = 0
        total_retries = 0
        if to_warm:
            if eff_workers == 1 or len(to_warm) == 1:
                results = [_warm_one(idx) for idx in to_warm]
            else:
                with ThreadPoolExecutor(max_workers=min(eff_workers, len(to_warm))) as pool:
                    results = list(pool.map(_warm_one, to_warm))
            for w_cnt, r_cnt in results:
                disk_warmed += w_cnt
                total_retries += r_cnt
        return {
            "requested": len(chunk_indices),
            "unique_in_bounds": len(unique),
            "ram_hits": ram_hits,
            "loaded": 0,
            "disk_warmed": disk_warmed,
            "batches": 1 if to_warm else 0,
            "retries": total_retries,
            "workers": eff_workers,
            "disk_only": True,
            "seconds": round(time.perf_counter() - t0, 4),
        }

    prefetch_fn = getattr(volume, "prefetch_chunks", None)
    if not callable(prefetch_fn):
        return {
            "requested": len(chunk_indices),
            "unique_in_bounds": len(unique),
            "ram_hits": 0,
            "loaded": 0,
            "disk_warmed": 0,
            "batches": 0,
            "retries": 0,
            "workers": eff_workers,
            "disk_only": bool(disk_only),
            "seconds": round(time.perf_counter() - t0, 4),
        }

    if batch_size is None:
        batches = [unique]
    else:
        bs = int(batch_size)
        batches = [unique[i : i + bs] for i in range(0, len(unique), bs)]

    def _retry_single_chunk(idx: cs.ChunkIndex) -> tuple[dict[str, int], int]:
        retries_used = 0
        for attempt in range(eff_retries):
            delay = min(30.0, eff_backoff * (2**attempt))
            if delay > 0.0:
                sleep(delay)
            retries_used += 1
            try:
                res = prefetch_fn([idx], workers=1) or {}
                return res, retries_used
            except Exception as exc:
                if attempt + 1 < eff_retries and _is_retryable_s3_error(exc):
                    continue
                raise
        raise RuntimeError(f"Exhausted retries for chunk {idx}")  # pragma: no cover

    ram_hits = 0
    loaded = 0
    disk_warmed = 0
    total_retries = 0
    for batch in batches:
        try:
            res = prefetch_fn(batch, workers=min(eff_workers, len(batch))) or {}
            ram_hits += int(res.get("ram_hits", 0))
            loaded += int(res.get("loaded", 0))
            disk_warmed += int(res.get("disk_warmed", 0))
        except Exception as exc:
            if eff_retries <= 0 or not _is_retryable_s3_error(exc):
                raise
            # Isolate transient failure per chunk concurrently so 1 flaky chunk never stalls healthy siblings
            if eff_workers == 1 or len(batch) == 1:
                per_chunk = [_retry_single_chunk(idx) for idx in batch]
            else:
                with ThreadPoolExecutor(max_workers=min(eff_workers, len(batch))) as pool:
                    per_chunk = list(pool.map(_retry_single_chunk, batch))
            for sub_res, sub_retries in per_chunk:
                ram_hits += int(sub_res.get("ram_hits", 0))
                loaded += int(sub_res.get("loaded", 0))
                disk_warmed += int(sub_res.get("disk_warmed", 0))
                total_retries += sub_retries

    return {
        "requested": len(chunk_indices),
        "unique_in_bounds": len(unique),
        "ram_hits": ram_hits,
        "loaded": loaded,
        "disk_warmed": disk_warmed,
        "batches": len(batches),
        "retries": total_retries,
        "workers": eff_workers,
        "disk_only": False,
        "seconds": round(time.perf_counter() - t0, 4),
    }


def render_chunk_shift0(
    mesh: tifxyz.Tifxyz,
    volume: Any,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    *,
    axis: dict[str, Any] | None = None,
    normal_convention: str = "row_cross_col",
    pixel_convention: str = "center",
    offsets: Sequence[int] | None = None,
    tile: int = 256,
    band_px: int = DEFAULT_RENDER_BAND_PX,
    prefetch_workers: int | None = None,
    compute_workers: int | None = None,
    sampling_device: Any = None,
    prefetch_s3: bool = True,
    max_retries: int = DEFAULT_S3_MAX_RETRIES,
    backoff_base: float = DEFAULT_S3_BACKOFF_BASE,
) -> dict[str, Any]:
    """Render a bounded ``shift=0`` ``[L, h, w]`` CT stack on one mesh chunk (zero sweep halo).

    Chunks taller than ``band_px`` (e.g. ``12288x12288`` on High-RAM Blackwell) are evaluated in
    horizontal bands so transient ``pixel_surface`` float64 geometry and ``measured`` support masks
    stay bounded (~3.8 GB peak vs ~24 GB monolithic) with bit-identical results.

    When ``prefetch_s3=True`` (default), pre-computes required ``(cz, cy, cx)`` S3 Zarr chunks in
    O(grid_nodes) time and prefetches them in parallel (single full-chunk burst when fitting inside
    the volume's RAM cache, or overlapped next-band prefetching otherwise) with bounded concurrency
    and retry isolation.
    """
    sub_mesh, loc_rows, loc_cols = slice_submesh_for_pixel_box(mesh, r0, r1, c0, c1)
    if loc_rows[1] <= loc_rows[0] or loc_cols[1] <= loc_cols[0]:
        raise ValueError(f"Empty local pixel box {loc_rows} x {loc_cols} for chunk {(r0, r1, c0, c1)}")
    sign = int(vr.normal_sign(sub_mesh, axis)) if axis is not None else 1
    off = list(range(-8, 9)) if offsets is None else [int(v) for v in offsets]

    vol_workers = getattr(volume, "_workers", DEFAULT_S3_PREFETCH_WORKERS)
    eff_pw = (
        int(prefetch_workers)
        if prefetch_workers is not None
        else min(MAX_S3_PREFETCH_WORKERS, max(1, int(vol_workers)))
    )
    if prefetch_s3:
        _validate_s3_prefetch_params(
            max_workers=eff_pw, max_retries=max_retries, backoff_base=backoff_base
        )

    out_h = loc_rows[1] - loc_rows[0]
    out_w = loc_cols[1] - loc_cols[0]
    band = max(256, int(band_px))
    vol_spec = getattr(volume, "spec", None)
    can_prefetch = (
        bool(prefetch_s3)
        and isinstance(vol_spec, cs.ArraySpec)
        and callable(getattr(volume, "prefetch_chunks", None))
    )
    prefetch_stats: dict[str, Any] = {
        "enabled": can_prefetch,
        "unique_chunks": 0,
        "ram_hits": 0,
        "loaded": 0,
        "disk_warmed": 0,
        "retries": 0,
        "seconds": 0.0,
    }

    def _accum_stats(st: dict[str, Any]) -> None:
        prefetch_stats["unique_chunks"] += int(st.get("unique_in_bounds", 0))
        prefetch_stats["ram_hits"] += int(st.get("ram_hits", 0))
        prefetch_stats["loaded"] += int(st.get("loaded", 0))
        prefetch_stats["disk_warmed"] += int(st.get("disk_warmed", 0))
        prefetch_stats["retries"] += int(st.get("retries", 0))
        prefetch_stats["seconds"] = round(prefetch_stats["seconds"] + float(st.get("seconds", 0.0)), 4)

    if out_h <= band:
        if can_prefetch and isinstance(vol_spec, cs.ArraySpec):
            c_idx = _required_chunks_for_submesh(
                sub_mesh, vol_spec, loc_rows[0], loc_rows[1], loc_cols[0], loc_cols[1], off, tile=int(tile)
            )
            _accum_stats(
                prefetch_s3_zarr_chunks(
                    volume,
                    c_idx,
                    max_workers=eff_pw,
                    max_retries=max_retries,
                    backoff_base=backoff_base,
                )
            )
        ps = tifxyz.pixel_surface(
            sub_mesh,
            loc_rows,
            loc_cols,
            normal_convention=normal_convention,
            pixel_convention=pixel_convention,
            normal_sign=sign,
        )
        layers, measured = cs.sample_layers(
            volume,
            ps.points,
            ps.normals,
            ps.valid,
            off,
            tile=int(tile),
            with_support=True,
            prefetch_workers=eff_pw,
            device=sampling_device,
            compute_workers=compute_workers,
        )
        geometric = ps.valid
        good = geometric & measured.all(axis=0)
    else:
        layers = np.empty((len(off), out_h, out_w), dtype=np.uint8)
        geometric = np.empty((out_h, out_w), dtype=bool)
        good = np.empty((out_h, out_w), dtype=bool)
        band_spans = [(rel_r0, min(out_h, rel_r0 + band)) for rel_r0 in range(0, out_h, band)]
        band_chunks: list[list[cs.ChunkIndex]] = []
        whole_chunk_prefetched = False
        vol_cap = int(getattr(volume, "_max", 0))

        if can_prefetch and isinstance(vol_spec, cs.ArraySpec):
            all_unique: dict[cs.ChunkIndex, None] = {}
            for rel_r0, rel_r1 in band_spans:
                bc = _required_chunks_for_submesh(
                    sub_mesh,
                    vol_spec,
                    loc_rows[0] + rel_r0,
                    loc_rows[0] + rel_r1,
                    loc_cols[0],
                    loc_cols[1],
                    off,
                    tile=int(tile),
                )
                band_chunks.append(bc)
                for idx in bc:
                    all_unique[idx] = None
            if all_unique and (vol_cap <= 0 or len(all_unique) <= vol_cap):
                # Whole chunk fits inside RAM cache: download every missing S3 chunk in 1 parallel burst!
                _accum_stats(
                    prefetch_s3_zarr_chunks(
                        volume,
                        list(all_unique),
                        max_workers=eff_pw,
                        max_retries=max_retries,
                        backoff_base=backoff_base,
                    )
                )
                whole_chunk_prefetched = True

        if can_prefetch and not whole_chunk_prefetched and band_chunks:
            # Overlap band b+1's S3 chunk prefetching with band b's CPU sampling without evicting band b!
            has_disk_warm = callable(getattr(getattr(volume, "_fetch", None), "warm_to_disk", None))
            band_pool = ThreadPoolExecutor(max_workers=1)
            next_pf_fut: Future[dict[str, Any]] | None = None
            try:
                _accum_stats(
                    prefetch_s3_zarr_chunks(
                        volume,
                        band_chunks[0],
                        max_workers=eff_pw,
                        max_retries=max_retries,
                        backoff_base=backoff_base,
                    )
                )
                for b_idx, (rel_r0, rel_r1) in enumerate(band_spans):
                    if b_idx > 0:
                        if next_pf_fut is not None:
                            _accum_stats(next_pf_fut.result())
                            next_pf_fut = None
                        # Ensure band b's chunks are hot in RAM (instant if already warmed into RAM/SSD)
                        _accum_stats(
                            prefetch_s3_zarr_chunks(
                                volume,
                                band_chunks[b_idx],
                                max_workers=eff_pw,
                                max_retries=max_retries,
                                backoff_base=backoff_base,
                            )
                        )
                    if b_idx + 1 < len(band_spans):
                        cur_set = set(band_chunks[b_idx])
                        nxt_chunks = band_chunks[b_idx + 1]
                        fits_together = vol_cap <= 0 or len(cur_set.union(nxt_chunks)) <= vol_cap
                        if fits_together or has_disk_warm:
                            next_pf_fut = band_pool.submit(
                                prefetch_s3_zarr_chunks,
                                volume,
                                nxt_chunks,
                                max_workers=eff_pw,
                                max_retries=max_retries,
                                backoff_base=backoff_base,
                                disk_only=not fits_together,
                            )
                    ps = tifxyz.pixel_surface(
                        sub_mesh,
                        (loc_rows[0] + rel_r0, loc_rows[0] + rel_r1),
                        loc_cols,
                        normal_convention=normal_convention,
                        pixel_convention=pixel_convention,
                        normal_sign=sign,
                    )
                    b_layers, b_measured = cs.sample_layers(
                        volume,
                        ps.points,
                        ps.normals,
                        ps.valid,
                        off,
                        tile=int(tile),
                        with_support=True,
                        prefetch_workers=eff_pw,
                        device=sampling_device,
                        compute_workers=compute_workers,
                    )
                    layers[:, rel_r0:rel_r1, :] = b_layers
                    geometric[rel_r0:rel_r1, :] = ps.valid
                    good[rel_r0:rel_r1, :] = ps.valid & b_measured.all(axis=0)
            finally:
                if next_pf_fut is not None:
                    next_pf_fut.cancel()
                band_pool.shutdown(wait=True)
        else:
            for rel_r0, rel_r1 in band_spans:
                ps = tifxyz.pixel_surface(
                    sub_mesh,
                    (loc_rows[0] + rel_r0, loc_rows[0] + rel_r1),
                    loc_cols,
                    normal_convention=normal_convention,
                    pixel_convention=pixel_convention,
                    normal_sign=sign,
                )
                b_layers, b_measured = cs.sample_layers(
                    volume,
                    ps.points,
                    ps.normals,
                    ps.valid,
                    off,
                    tile=int(tile),
                    with_support=True,
                    prefetch_workers=eff_pw,
                    device=sampling_device,
                    compute_workers=compute_workers,
                )
                layers[:, rel_r0:rel_r1, :] = b_layers
                geometric[rel_r0:rel_r1, :] = ps.valid
                good[rel_r0:rel_r1, :] = ps.valid & b_measured.all(axis=0)

    villa_sub = vr.villa_valid_mask(sub_mesh)
    villa = villa_sub[loc_rows[0] : loc_rows[1], loc_cols[0] : loc_cols[1]] & good
    return {
        "stack": layers,
        "geometric": geometric,
        "good": good,
        "villa": villa,
        "sign": sign,
        "sub_mesh": sub_mesh,
        "offsets": off,
        "s3_prefetch": prefetch_stats,
    }


class ParallelChunkPrefetcher:
    """Deterministic multi-chunk S3 lookahead warmer + 1-slot render-ahead pipeline.

    Overlaps S3 Zarr chunk downloads for upcoming chunks ``[idx + 2 .. idx + 1 + lookahead]``
    and CPU ``render_chunk_shift0`` for chunk ``idx + 1`` while the caller runs GPU inference on
    chunk ``idx``. Always yields ``(r0, r1, c0, c1, rendered_dict)`` in exact input chunk order so
    scoring, NMS, and ``screened_chunks*.jsonl`` resume files stay bit-identical to synchronous runs.
    """

    def __init__(
        self,
        mesh: tifxyz.Tifxyz,
        volume: Any,
        pending_chunks: Sequence[tuple[int, int, int, int]],
        *,
        axis: dict[str, Any] | None = None,
        offsets: Sequence[int] | None = None,
        prefetch_workers: int = DEFAULT_S3_PREFETCH_WORKERS,
        compute_workers: int | None = None,
        s3_lookahead_chunks: int = DEFAULT_S3_LOOKAHEAD_CHUNKS,
        max_retries: int = DEFAULT_S3_MAX_RETRIES,
        backoff_base: float = DEFAULT_S3_BACKOFF_BASE,
        band_px: int = DEFAULT_RENDER_BAND_PX,
        tile: int = 256,
    ) -> None:
        eff_pw, eff_retries, eff_backoff = _validate_s3_prefetch_params(
            max_workers=prefetch_workers,
            max_retries=max_retries,
            backoff_base=backoff_base,
        )
        lookahead = int(s3_lookahead_chunks)
        if lookahead < 0 or lookahead > MAX_S3_LOOKAHEAD_CHUNKS:
            raise ValueError(
                f"s3_lookahead_chunks must be in [0, {MAX_S3_LOOKAHEAD_CHUNKS}], got {s3_lookahead_chunks!r}"
            )
        self._mesh = mesh
        self._volume = volume
        self._chunks = [tuple(int(v) for v in c) for c in pending_chunks]
        self._axis = axis
        self._offsets = list(range(-8, 9)) if offsets is None else [int(v) for v in offsets]
        self._prefetch_workers = eff_pw
        self._compute_workers = compute_workers
        self._lookahead = lookahead
        self._max_retries = eff_retries
        self._backoff_base = eff_backoff
        self._band_px = int(band_px)
        self._tile = int(tile)

    def _warm_lookahead_chunk(self, bounds: tuple[int, int, int, int]) -> dict[str, Any]:
        vol_spec = getattr(self._volume, "spec", None)
        if not isinstance(vol_spec, cs.ArraySpec):
            return {"unique_in_bounds": 0}
        r0, r1, c0, c1 = bounds
        indices = required_chunks_for_mesh_box(
            self._mesh, vol_spec, r0, r1, c0, c1, offsets=self._offsets, tile=self._tile
        )
        if not indices:
            return {"unique_in_bounds": 0}
        has_disk_warm = callable(getattr(getattr(self._volume, "_fetch", None), "warm_to_disk", None))
        # Cap background lookahead concurrency so warming never starves the active chunk's S3 threads
        warm_workers = max(1, min(self._prefetch_workers // 2, 16))
        if has_disk_warm:
            return prefetch_s3_zarr_chunks(
                self._volume,
                indices,
                max_workers=warm_workers,
                max_retries=self._max_retries,
                backoff_base=self._backoff_base,
                disk_only=True,
            )
        # Without a disk cache, avoid evicting the active render chunk from RAM LRU
        vol_cap = int(getattr(self._volume, "_max", 0))
        if vol_cap > 0 and len(indices) * 2 > vol_cap:
            return {"unique_in_bounds": 0}
        return prefetch_s3_zarr_chunks(
            self._volume,
            indices,
            max_workers=warm_workers,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            disk_only=False,
        )

    def _render_one(self, bounds: tuple[int, int, int, int]) -> dict[str, Any]:
        r0, r1, c0, c1 = bounds
        return render_chunk_shift0(
            self._mesh,
            self._volume,
            r0,
            r1,
            c0,
            c1,
            axis=self._axis,
            offsets=self._offsets,
            tile=self._tile,
            band_px=self._band_px,
            prefetch_workers=self._prefetch_workers,
            compute_workers=self._compute_workers,
            prefetch_s3=True,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
        )

    def __iter__(self) -> Iterator[tuple[int, int, int, int, dict[str, Any]]]:
        if not self._chunks:
            return
        if len(self._chunks) == 1:
            r0, r1, c0, c1 = self._chunks[0]
            yield r0, r1, c0, c1, self._render_one(self._chunks[0])
            return

        render_pool = ThreadPoolExecutor(max_workers=1)
        warm_pool = ThreadPoolExecutor(max_workers=1) if self._lookahead > 0 else None
        next_render: Future[dict[str, Any]] | None = None
        warm_futs: dict[int, Future[dict[str, Any]]] = {}
        next_warm_idx = 1

        def _schedule_lookahead(up_to_exclusive: int) -> None:
            nonlocal next_warm_idx
            if warm_pool is None:
                return
            limit = min(len(self._chunks), up_to_exclusive)
            while next_warm_idx < limit:
                warm_futs[next_warm_idx] = warm_pool.submit(
                    self._warm_lookahead_chunk, self._chunks[next_warm_idx]
                )
                next_warm_idx += 1

        try:
            next_render = render_pool.submit(self._render_one, self._chunks[0])
            _schedule_lookahead(1 + self._lookahead)
            for idx, bounds in enumerate(self._chunks):
                assert next_render is not None
                cur_rendered = next_render.result()
                next_render = None
                if idx + 1 < len(self._chunks):
                    # Drop finished lookahead handle for idx+1 (its errors surface cleanly if render retries fail)
                    wf = warm_futs.pop(idx + 1, None)
                    if wf is not None and wf.done():
                        wf.exception()
                    next_render = render_pool.submit(self._render_one, self._chunks[idx + 1])
                    _schedule_lookahead(idx + 2 + self._lookahead)
                r0, r1, c0, c1 = bounds
                yield r0, r1, c0, c1, cur_rendered
        finally:
            if next_render is not None:
                next_render.cancel()
            for wf in warm_futs.values():
                wf.cancel()
            render_pool.shutdown(wait=True)
            if warm_pool is not None:
                warm_pool.shutdown(wait=True)


def count_stroke_clusters(
    prob: np.ndarray,
    valid: np.ndarray,
    *,
    threshold: float = DEFAULT_STROKE_THRESHOLD,
    min_px: int = DEFAULT_STROKE_MIN_PX,
) -> tuple[int, int]:
    """Count coherent stroke-sized connected components (``prob >= threshold``, area ``>= min_px``)."""
    bw = (np.asarray(prob, dtype=np.float32) >= float(threshold)) & np.asarray(valid, dtype=bool)
    if not bw.any():
        return 0, 0
    labeled, n_raw = ndimage.label(bw, structure=np.ones((3, 3), dtype=np.int8))
    if n_raw == 0:
        return 0, 0
    sizes = np.bincount(labeled.ravel())[1:]
    keep = sizes >= max(1, int(min_px))
    return int(keep.sum()), int(sizes[keep].sum())


def compute_row_periodicity_score(
    prob: np.ndarray,
    valid: np.ndarray,
    *,
    prob_floor: float = 0.30,
    min_cycles: float = 2.0,
    max_cycles: float = 8.0,
    upright_angle_deg: float = 0.0,
) -> dict[str, float]:
    """Measure horizontal text-line periodicity in an upright-aligned ``2x2 cm`` window.

    Greek bookhand columns exhibit horizontal letter rows spaced ~2.5-10.0 mm apart
    (``2.0-8.0`` cycles per ``20 mm`` window). Projects excess ink ``relu(prob - prob_floor)``
    horizontally across valid pixels in each row, evaluates the rFFT power fraction in the
    ``[min_cycles, max_cycles]`` band, and gates smoothly by profile amplitude so blank/flat
    noise windows score ~0 while multi-line letter bands score strongly.
    """
    p = np.asarray(prob, dtype=np.float32)
    v = np.asarray(valid, dtype=bool)
    # Subsample huge windows to <= ~512 px before rotation/FFT (33x above 2-8 cycle text-line Nyquist)
    step = max(1, min(p.shape[0], p.shape[1]) // 512)
    if step > 1:
        p = p[::step, ::step]
        v = v[::step, ::step]
    ang = float(upright_angle_deg)
    if abs(ang) > 1e-3:
        p = ndimage.rotate(p, ang, reshape=False, order=1, mode="constant", cval=0.0).astype(np.float32)
        v = ndimage.rotate(v.astype(np.float32), ang, reshape=False, order=1, mode="constant", cval=0.0) > 0.5

    h, w = p.shape
    if h < 16 or w < 16 or not v.any():
        return {"score": 0.0, "band_power_ratio": 0.0, "profile_std": 0.0, "peak_cycles": 0.0}

    row_counts = v.sum(axis=1)
    good_rows = row_counts >= max(4, int(0.10 * w))
    if int(good_rows.sum()) < 16:
        return {"score": 0.0, "band_power_ratio": 0.0, "profile_std": 0.0, "peak_cycles": 0.0}

    excess = np.maximum(p - float(prob_floor), 0.0) * v
    row_sums = excess.sum(axis=1)
    prof = np.zeros(h, dtype=np.float64)
    prof[good_rows] = row_sums[good_rows] / np.maximum(row_counts[good_rows], 1)

    # Interpolate over any sparse invalid rows so FFT isn't corrupted by zero gaps
    if not good_rows.all():
        idx = np.arange(h, dtype=np.float64)
        prof = np.interp(idx, idx[good_rows], prof[good_rows])

    prof_std = float(np.std(prof))
    if prof_std < 1e-6:
        return {"score": 0.0, "band_power_ratio": 0.0, "profile_std": 0.0, "peak_cycles": 0.0}

    centered = prof - float(np.mean(prof))
    window_fn = np.hanning(h)
    spec = np.abs(np.fft.rfft(centered * window_fn)) ** 2
    if spec.size <= 2:
        return {"score": 0.0, "band_power_ratio": 0.0, "profile_std": round(prof_std, 6), "peak_cycles": 0.0}

    # Exclude DC (bin 0) and ultra-low drift (bin 1)
    ac_power = float(spec[1:].sum())
    if ac_power <= 1e-12:
        return {"score": 0.0, "band_power_ratio": 0.0, "profile_std": round(prof_std, 6), "peak_cycles": 0.0}

    freqs = np.arange(spec.size, dtype=np.float64)  # cycles across the full window height
    in_band = (freqs >= float(min_cycles)) & (freqs <= float(max_cycles))
    band_power = float(spec[in_band].sum()) if in_band.any() else 0.0
    band_ratio = band_power / ac_power
    peak_cycles = float(freqs[in_band][int(np.argmax(spec[in_band]))]) if in_band.any() and band_power > 0 else 0.0

    # Smooth amplitude gate (saturates around std ~ 0.04 on genuine ink bands; ~0 on blank noise)
    amp_gate = float(math.tanh(prof_std / 0.03))
    score = float(np.clip(band_ratio * amp_gate, 0.0, 1.0))
    return {
        "score": round(score, 5),
        "band_power_ratio": round(float(band_ratio), 5),
        "profile_std": round(prof_std, 6),
        "peak_cycles": round(peak_cycles, 2),
    }


def compute_ct_laminar_check(
    ct_stack: np.ndarray,
    valid: np.ndarray,
    *,
    offsets: list[int] | None = None,
) -> dict[str, Any]:
    """Fast purely physical CT papyrus/laminar check on a ``shift=0`` ``[Z, H, W]`` window stack.

    Verifies that a genuine papyrus density ridge sits near the center layer (not empty air,
    background mask, or severe off-sheet wrap drift). Never censors detector scores — returns
    raw physical measurements alongside a bounded ``ct_laminar_score in [0, 1]``.
    """
    if ct_stack.ndim != 3:
        raise ValueError(f"ct_stack must be 3D [Z, H, W], got {ct_stack.shape}")
    depth = int(ct_stack.shape[0])
    off = list(range(-(depth // 2), -(depth // 2) + depth)) if offsets is None else [int(v) for v in offsets]
    if len(off) != depth:
        raise ValueError(f"offsets length {len(off)} != ct_stack depth {depth}")

    v = np.asarray(valid, dtype=bool)
    valid_frac = float(v.mean()) if v.size else 0.0
    if not v.any():
        return {
            "evaluable": False,
            "valid_fraction": 0.0,
            "ct_laminar_score": 0.0,
            "peak_offset": None,
            "center_mean_ct": None,
            "gap_mean_ct": None,
            "prominence_sigma": None,
            "sheet_std_ct": None,
        }

    # Subsample spatially to <= ~256 px per side for millisecond stats on 2136x2136 windows
    step = max(2, min(v.shape[0], v.shape[1]) // 256)
    sub_v = v[::step, ::step]
    if not sub_v.any():
        sub_v = v
        sub_ct = ct_stack
    else:
        sub_ct = ct_stack[:, ::step, ::step]

    vals = sub_ct[:, sub_v].astype(np.float32)
    prof = vals.mean(axis=1)
    ct_std = float(vals.std())

    if ct_std < 1e-3 or float(prof.max()) < 5.0:
        return {
            "evaluable": False,
            "valid_fraction": round(valid_frac, 5),
            "ct_laminar_score": 0.0,
            "peak_offset": 0,
            "center_mean_ct": round(float(prof[depth // 2]), 3),
            "gap_mean_ct": round(float(prof.min()), 3),
            "prominence_sigma": 0.0,
            "sheet_std_ct": round(ct_std, 4),
        }

    pk_idx = int(np.argmax(prof))
    pk_off = int(off[pk_idx])
    center_idx = [k for k, o in enumerate(off) if -2 <= o <= 2]
    gap_idx = [k for k, o in enumerate(off) if 3 <= abs(o) <= 6]
    center_mean = float(prof[center_idx].mean()) if center_idx else float(prof[depth // 2])
    gap_mean = float(prof[gap_idx].mean()) if gap_idx else float(prof.min())
    prominence = (center_mean - gap_mean) / (ct_std + 1e-6)

    # Combine peak centering (peaks within +-3 vx of layer 0), prominence above air-gap, and valid coverage
    center_align = math.exp(-0.5 * (abs(pk_off) / 3.5) ** 2)
    prom_score = 1.0 / (1.0 + math.exp(-3.0 * (prominence - 0.10)))
    cov_score = min(1.0, valid_frac / 0.50)
    lam_score = float(np.clip(cov_score * (0.45 * center_align + 0.55 * prom_score), 0.0, 1.0))

    return {
        "evaluable": True,
        "valid_fraction": round(valid_frac, 5),
        "ct_laminar_score": round(lam_score, 5),
        "peak_offset": pk_off,
        "center_mean_ct": round(center_mean, 3),
        "gap_mean_ct": round(gap_mean, 3),
        "prominence_sigma": round(float(prominence), 5),
        "sheet_std_ct": round(ct_std, 4),
    }


def compute_window_composite_score(
    *,
    share_prim_50: float,
    share_ctrl_50: float,
    c60_prim: int,
    c60_ctrl: int,
    row_periodicity_prim: float,
    row_periodicity_ctrl: float,
    ct_laminar_score: float,
    ratio_eps: float = 5e-4,
) -> dict[str, float]:
    """Compute a transparent, non-arbitrary composite ranking score for one candidate window.

    Every individual component is returned un-censored so rankings can be audited directly:
    - ``ink_term``: ``log1p(100 * max(share_prim_50 - share_ctrl_50, 0))``
    - ``ratio_term``: ``min(log2(max(ratio_eff, 1.0)), 6.0) / 6.0`` (polarity selectivity)
    - ``cluster_term``: ``min(max(c60_prim - c60_ctrl, 0) / 10.0, 1.5)`` (coherent stroke excess)
    - ``band_term``: ``max(row_periodicity_prim - 0.5 * row_periodicity_ctrl, 0.0)`` (horizontal text rows)
    - ``ct_gate``: ``0.5 + 0.5 * ct_laminar_score`` (physical papyrus sheet weighting)
    """
    sp = max(0.0, float(share_prim_50))
    sc = max(0.0, float(share_ctrl_50))
    excess = sp - sc
    ratio_eff = (sp + float(ratio_eps)) / (sc + float(ratio_eps))

    ink_term = math.log1p(100.0 * max(excess, 0.0))
    ratio_term = min(math.log2(max(ratio_eff, 1.0)), 6.0) / 6.0
    cluster_term = min(max(int(c60_prim) - int(c60_ctrl), 0) / 10.0, 1.5)
    band_term = max(float(row_periodicity_prim) - 0.5 * float(row_periodicity_ctrl), 0.0)
    ct_gate = 0.5 + 0.5 * float(np.clip(ct_laminar_score, 0.0, 1.0))

    # Require positive polarity excess or positive stroke-cluster excess for non-zero ranking
    if excess <= 0.0 and int(c60_prim) <= int(c60_ctrl):
        composite = 0.0
    else:
        composite = ct_gate * (ink_term * (0.35 + 0.65 * ratio_term) + 0.45 * cluster_term + 0.60 * band_term)

    return {
        "composite_score": round(float(composite), 6),
        "excess_50": round(float(excess), 6),
        "ratio_eff": round(float(ratio_eff), 4),
        "ink_term": round(float(ink_term), 5),
        "ratio_term": round(float(ratio_term), 5),
        "cluster_term": round(float(cluster_term), 5),
        "band_term": round(float(band_term), 5),
        "ct_gate": round(float(ct_gate), 5),
    }


def extract_window_anchor_xyz(
    mesh: tifxyz.Tifxyz,
    row: int,
    col: int,
    window_px: int,
    *,
    prob_window: np.ndarray | None = None,
    valid_window: np.ndarray | None = None,
    prob_threshold: float = 0.50,
) -> dict[str, Any] | None:
    """Map a ``(row, col, window_px)`` window's ink hotspot centroid (or center) to 3D ``(x, y, z)``.

    Prefers the valid ink-weighted centroid (``prob >= prob_threshold``) clamped onto valid mesh
    coordinates so downstream ``VC3D-cc0c530`` growth centers the hero patch directly on the
    hottest letter band. Falls back to the geometric center of valid nodes inside the window.
    """
    gh, gw = mesh.grid_shape
    stride = float(mesh.stride)
    if gh < 2 or gw < 2 or stride <= 0.0:
        return None

    r_center = float(row) + 0.5 * float(window_px)
    c_center = float(col) + 0.5 * float(window_px)
    anchor_source = "window_center"

    if prob_window is not None and valid_window is not None:
        pw = np.asarray(prob_window, dtype=np.float32)
        vw = np.asarray(valid_window, dtype=bool)
        hot = (pw >= float(prob_threshold)) & vw
        if hot.any():
            rr, cc = np.nonzero(hot)
            wts = np.maximum(pw[hot] - float(prob_threshold) + 0.05, 0.05)
            r_center = float(row) + float(np.average(rr, weights=wts))
            c_center = float(col) + float(np.average(cc, weights=wts))
            anchor_source = "ink_centroid"
        elif vw.any():
            rr, cc = np.nonzero(vw)
            r_center = float(row) + float(rr.mean())
            c_center = float(col) + float(cc.mean())
            anchor_source = "valid_centroid"

    gi = r_center / stride
    gj = c_center / stride
    i0 = math.floor(gi)
    j0 = math.floor(gj)

    xyz_val: np.ndarray | None = None
    # Bilinear interpolation when all 4 cell corners are valid
    if 0 <= i0 < gh - 1 and 0 <= j0 < gw - 1:
        cell_valid = (
            bool(mesh.valid[i0, j0])
            and bool(mesh.valid[i0 + 1, j0])
            and bool(mesh.valid[i0, j0 + 1])
            and bool(mesh.valid[i0 + 1, j0 + 1])
        )
        if cell_valid:
            fi = gi - i0
            fj = gj - j0
            p00 = mesh.xyz[:, i0, j0].astype(np.float64)
            p10 = mesh.xyz[:, i0 + 1, j0].astype(np.float64)
            p01 = mesh.xyz[:, i0, j0 + 1].astype(np.float64)
            p11 = mesh.xyz[:, i0 + 1, j0 + 1].astype(np.float64)
            xyz_val = (
                (1.0 - fi) * (1.0 - fj) * p00
                + fi * (1.0 - fj) * p10
                + (1.0 - fi) * fj * p01
                + fi * fj * p11
            )

    # Fallback: nearest valid grid node inside the window (or full mesh)
    if xyz_val is None or not np.isfinite(xyz_val).all():
        r_lo = max(0, math.floor(row / stride))
        r_hi = min(gh, math.ceil((row + window_px) / stride) + 1)
        c_lo = max(0, math.floor(col / stride))
        c_hi = min(gw, math.ceil((col + window_px) / stride) + 1)
        sub_valid = mesh.valid[r_lo:r_hi, c_lo:c_hi]
        if sub_valid.any():
            vi, vj = np.nonzero(sub_valid)
            vi = vi + r_lo
            vj = vj + c_lo
        elif mesh.valid.any():
            vi, vj = np.nonzero(mesh.valid)
        else:
            return None
        d2 = (vi.astype(np.float64) - gi) ** 2 + (vj.astype(np.float64) - gj) ** 2
        best = int(np.argmin(d2))
        bi, bj = int(vi[best]), int(vj[best])
        xyz_val = mesh.xyz[:, bi, bj].astype(np.float64)
        anchor_source = f"{anchor_source}_snapped"

    if not np.isfinite(xyz_val).all():
        return None
    return {
        "xyz": [round(float(xyz_val[0]), 2), round(float(xyz_val[1]), 2), round(float(xyz_val[2]), 2)],
        "anchor_rc": [round(float(r_center), 1), round(float(c_center), 1)],
        "anchor_source": anchor_source,
    }


def _coarse_distance_to_invalid(
    valid: np.ndarray, *, downsample: int | None = None
) -> tuple[np.ndarray, int]:
    """Compute Euclidean distance (in fine px) to nearest invalid pixel/border once via 4x EDT.

    For masks >= 128 px per side, downsamples conservatively by ``4x`` (block-min: a coarse cell
    is valid only if all ``ds x ds`` fine pixels are valid), runs ``distance_transform_edt`` ONCE
    on the 1/16-area grid, and subtracts ``ds`` px so the distance is a strict lower bound on exact
    full-resolution EDT (zero border leakage). Returns ``(dist_coarse_px, ds)`` so thresholding
    happens on the tiny coarse grid before upsampling booleans (~100x faster than full-res EDT).
    """
    v = np.asarray(valid, dtype=bool)
    h, w = int(v.shape[0]), int(v.shape[1])
    if not v.any():
        return np.zeros((1, 1), dtype=np.float32), max(h, w, 1)
    if downsample is None:
        ds = 4 if min(h, w) >= 128 else 1
    else:
        ds = max(1, int(downsample))
    if ds == 1:
        padded = np.pad(v, 1, mode="constant", constant_values=False)
        return ndimage.distance_transform_edt(padded)[1:-1, 1:-1].astype(np.float32), 1

    pad_h = (-h) % ds
    pad_w = (-w) % ds
    if pad_h or pad_w:
        vp = np.pad(v, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    else:
        vp = v
    ch, cw = vp.shape[0] // ds, vp.shape[1] // ds
    coarse = vp.reshape(ch, ds, cw, ds).all(axis=(1, 3))
    padded = np.pad(coarse, 1, mode="constant", constant_values=False)
    dist_coarse = np.maximum(
        ndimage.distance_transform_edt(padded)[1:-1, 1:-1].astype(np.float32) * float(ds) - float(ds),
        0.0,
    )
    return dist_coarse, ds


def _threshold_coarse_distance(
    valid: np.ndarray, dist_coarse: np.ndarray, ds: int, margin_px: int
) -> np.ndarray:
    """Threshold a precomputed coarse EDT at ``margin_px`` and upsample booleans cheaply."""
    v = np.asarray(valid, dtype=bool)
    m = int(margin_px)
    if m <= 0 or not v.any():
        return v
    if ds == 1:
        return v & (dist_coarse >= float(m))
    h, w = int(v.shape[0]), int(v.shape[1])
    coarse_ok = dist_coarse >= float(m)
    ch, cw = coarse_ok.shape
    up = np.broadcast_to(coarse_ok[:, None, :, None], (ch, ds, cw, ds)).reshape(ch * ds, cw * ds)
    return v & up[:h, :w]


def _erode_interior_mask(valid: np.ndarray, margin_px: int, *, downsample: int | None = None) -> np.ndarray:
    """Return valid pixels at least ``margin_px`` Euclidean pixels inside any invalid pixel or border."""
    v = np.asarray(valid, dtype=bool)
    m = int(margin_px)
    if m <= 0 or not v.any():
        return v
    dist_coarse, ds = _coarse_distance_to_invalid(v, downsample=downsample)
    return _threshold_coarse_distance(v, dist_coarse, ds, m)


def score_piece_windows(
    *,
    piece_name: str,
    scroll: str,
    mesh: tifxyz.Tifxyz,
    ct_stack: np.ndarray,
    valid_mask: np.ndarray,
    prob_fwd: np.ndarray,
    prob_rev: np.ndarray,
    pixel_um: float = DEFAULT_TARGET_PIXEL_UM,
    row_offset: int = 0,
    col_offset: int = 0,
    window_px: int | None = None,
    lattice_px: int = DEFAULT_LATTICE_PX,
    primary_margin_px: int | None = None,
    secondary_margin_px: int | None = None,
    min_interior_share: float = vr.MIN_INTERIOR_SHARE,
    dual_polarity: bool = True,
    upright_angle_deg: float = 0.0,
    prob_threshold: float = vr.DEFAULT_THRESHOLD,
    stroke_threshold: float = DEFAULT_STROKE_THRESHOLD,
    stroke_min_px: int = DEFAULT_STROKE_MIN_PX,
    min_composite_score: float = 0.0,
    ct_offsets: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score every ``2x2 cm`` candidate window on a screened piece (or chunk) with zero autofocus.

    Uses ``villa_reader.window_sums`` integral-image screening to inspect every valid window on
    ``lattice_px``, evaluates both polarities when ``dual_polarity=True``, and computes stroke
    clusters (``c60``), upright horizontal row-periodicity, physical CT laminar score, composite
    ranking score, and exact 3D level-0 ``(x, y, z)`` anchor coordinates.
    """
    validate_not_holdout(scroll)
    h, w = int(valid_mask.shape[0]), int(valid_mask.shape[1])
    if prob_fwd.shape != (h, w) or prob_rev.shape != (h, w) or ct_stack.shape[1:] != (h, w):
        raise ValueError(
            f"Shape mismatch on {piece_name}: mask={(h, w)}, fwd={prob_fwd.shape}, "
            f"rev={prob_rev.shape}, ct={ct_stack.shape}"
        )

    win = int(window_px) if window_px is not None else round(DEFAULT_WINDOW_MM * 1000.0 / float(pixel_um))
    win = max(16, min(win, max(h, w)))
    lat = max(1, int(lattice_px))
    prim_m = int(vr.PRIMARY_MARGIN_PX) if primary_margin_px is None else int(primary_margin_px)
    sec_m = int(vr.SECONDARY_MARGIN_PX) if secondary_margin_px is None else int(secondary_margin_px)

    v_bool = np.asarray(valid_mask, dtype=bool)
    # Compute Euclidean distance transform ONCE on 4x-downsampled grid -> ~100x faster
    coarse_edt = _coarse_distance_to_invalid(v_bool) if (prim_m > 0 or sec_m > 0) else None
    inner_prim = (
        _threshold_coarse_distance(v_bool, coarse_edt[0], coarse_edt[1], prim_m)
        if (prim_m > 0 and coarse_edt is not None)
        else v_bool
    )
    sums, rows, cols = vr.window_sums(inner_prim, win, lat)
    used_margin = prim_m
    inner_use = inner_prim

    floor = float(min_interior_share) * win * win
    if not (sums.size and int((sums >= floor).sum()) > 0):
        inner_sec = (
            _threshold_coarse_distance(v_bool, coarse_edt[0], coarse_edt[1], sec_m)
            if (sec_m > 0 and coarse_edt is not None)
            else v_bool
        )
        sums, rows, cols = vr.window_sums(inner_sec, win, lat)
        used_margin = sec_m
        inner_use = inner_sec
        if not (sums.size and int((sums >= floor).sum()) > 0):
            # Final fallback for tiny synthetic/narrow strips: margin=0
            sums, rows, cols = vr.window_sums(v_bool, win, lat)
            used_margin = 0
            inner_use = v_bool

    if not sums.size:
        return [], {
            "piece": piece_name,
            "windows_evaluated": 0,
            "candidates_emitted": 0,
            "margin_px": used_margin,
            "window_px": win,
        }

    pf = np.asarray(prob_fwd, dtype=np.float32)
    pr = np.asarray(prob_rev, dtype=np.float32)
    zero_mat = np.zeros_like(sums)

    def _window_sums_if_any(mask_arr: np.ndarray) -> np.ndarray:
        if not mask_arr.any():
            return zero_mat
        mat, _, _ = vr.window_sums(mask_arr, win, lat)
        return mat

    pos_f = (pf >= float(prob_threshold)) & inner_use
    pos_r = (pr >= float(prob_threshold)) & inner_use
    sf_mat = _window_sums_if_any(pos_f)
    sr_mat = _window_sums_if_any(pos_r)
    # O(1) integral-image pre-screen for stroke_threshold skips ndimage.label on blank windows (bit-exact!)
    check_s60_f = sf_mat is not zero_mat or float(stroke_threshold) < float(prob_threshold)
    check_s60_r = sr_mat is not zero_mat or float(stroke_threshold) < float(prob_threshold)
    s60_f_mat = _window_sums_if_any((pf >= float(stroke_threshold)) & inner_use) if check_s60_f else zero_mat
    s60_r_mat = _window_sums_if_any((pr >= float(stroke_threshold)) & inner_use) if check_s60_r else zero_mat

    candidates: list[dict[str, Any]] = []
    windows_eval = 0

    for i, r_loc in enumerate(rows):
        for j, c_loc in enumerate(cols):
            k_px = int(sums[i, j])
            if k_px < floor:
                continue
            windows_eval += 1
            sf = int(sf_mat[i, j]) / k_px
            sr = int(sr_mat[i, j]) / k_px
            if dual_polarity and sr > sf:
                pol = "rev"
                sp, sc = sr, sf
                s60_prim_px, s60_ctrl_px = int(s60_r_mat[i, j]), int(s60_f_mat[i, j])
                p_prim_full, p_ctrl_full = pr, pf
            else:
                pol = "fwd"
                sp, sc = sf, sr
                s60_prim_px, s60_ctrl_px = int(s60_f_mat[i, j]), int(s60_r_mat[i, j])
                p_prim_full, p_ctrl_full = pf, pr

            # Exact O(1) fast path for completely blank windows (0 excess and impossible stroke clusters)
            if (sp - sc) <= 0.0 and s60_prim_px < int(stroke_min_px) and min_composite_score > 0.0:
                continue

            r0 = int(r_loc)
            c0 = int(c_loc)
            r1 = min(h, r0 + win)
            c1 = min(w, c0 + win)
            pw_prim = p_prim_full[r0:r1, c0:c1]
            pw_ctrl = p_ctrl_full[r0:r1, c0:c1]
            vw = inner_use[r0:r1, c0:c1]

            if s60_prim_px >= int(stroke_min_px):
                c60_prim, c60_prim_px = count_stroke_clusters(
                    pw_prim, vw, threshold=stroke_threshold, min_px=stroke_min_px
                )
            else:
                c60_prim, c60_prim_px = 0, 0
            if s60_ctrl_px >= int(stroke_min_px):
                c60_ctrl, c60_ctrl_px = count_stroke_clusters(
                    pw_ctrl, vw, threshold=stroke_threshold, min_px=stroke_min_px
                )
            else:
                c60_ctrl, c60_ctrl_px = 0, 0

            # Fast path for zero-score windows (guaranteed composite == 0.0)
            if (sp - sc) <= 0.0 and c60_prim <= c60_ctrl and min_composite_score > 0.0:
                continue

            band_prim = compute_row_periodicity_score(
                pw_prim, vw, upright_angle_deg=upright_angle_deg
            )
            band_ctrl = compute_row_periodicity_score(
                pw_ctrl, vw, upright_angle_deg=upright_angle_deg
            )
            ct_win = ct_stack[:, r0:r1, c0:c1]
            ct_check = compute_ct_laminar_check(ct_win, v_bool[r0:r1, c0:c1], offsets=ct_offsets)

            score_info = compute_window_composite_score(
                share_prim_50=sp,
                share_ctrl_50=sc,
                c60_prim=c60_prim,
                c60_ctrl=c60_ctrl,
                row_periodicity_prim=band_prim["score"],
                row_periodicity_ctrl=band_ctrl["score"],
                ct_laminar_score=float(ct_check["ct_laminar_score"]),
            )
            if score_info["composite_score"] < float(min_composite_score):
                continue

            global_r = int(row_offset) + r0
            global_c = int(col_offset) + c0
            anchor = extract_window_anchor_xyz(
                mesh,
                global_r,
                global_c,
                win,
                prob_window=pw_prim,
                valid_window=vw,
                prob_threshold=prob_threshold,
            )
            if anchor is None:
                continue

            ratio_raw: float | str | None = (
                None if (sp == 0.0 and sc == 0.0) else (round(sp / sc, 4) if sc > 0.0 else "inf")
            )
            candidates.append(
                {
                    "window_id": f"{piece_name}_r{global_r}_c{global_c}",
                    "piece": piece_name,
                    "scroll": scroll,
                    "row": global_r,
                    "col": global_c,
                    "window_px": win,
                    "margin_px": used_margin,
                    "interior_px": k_px,
                    "polarity": pol,
                    "share_fwd_50": round(sf, 6),
                    "share_rev_50": round(sr, 6),
                    "share_prim_50": round(sp, 6),
                    "share_ctrl_50": round(sc, 6),
                    "ratio_50_raw": ratio_raw,
                    "c60_prim": c60_prim,
                    "c60_prim_px": c60_prim_px,
                    "c60_ctrl": c60_ctrl,
                    "c60_ctrl_px": c60_ctrl_px,
                    "row_periodicity_prim": band_prim,
                    "row_periodicity_ctrl": band_ctrl,
                    "ct_laminar": ct_check,
                    "upright_angle_deg": round(float(upright_angle_deg), 3),
                    **score_info,
                    **anchor,
                }
            )

    candidates.sort(key=lambda c: (-float(c["composite_score"]), c["piece"], c["row"], c["col"]))
    stats = {
        "piece": piece_name,
        "windows_evaluated": windows_eval,
        "candidates_emitted": len(candidates),
        "margin_px": used_margin,
        "window_px": win,
    }
    return candidates, stats


def build_exclusion_kdtree(
    already_read_dirs: Sequence[Path | str] = (),
    *,
    extra_xyz: Sequence[Sequence[float]] = (),
    node_stride: int = 2,
) -> tuple[cKDTree | None, list[str], dict[str, Any]]:
    """Build a 3D KD-tree over all valid mesh nodes in ``already_read_dirs`` + ``extra_xyz``.

    Returns ``(kdtree_or_none, point_owner_names, audit_summary)``. Each indexed 3D point maps
    back to its owning mesh name so excluded candidates record exact ``nearest_prior_mesh``.
    """
    pieces, disc = discover_tifxyz_pieces(already_read_dirs) if already_read_dirs else ([], {"total_discovered": 0})
    step = max(1, int(node_stride))
    chunks_xyz: list[np.ndarray] = []
    owners: list[str] = []
    meshes_loaded = 0
    meshes_failed: list[str] = []

    for pref in pieces:
        try:
            mesh = tifxyz.read_tifxyz(pref.path)
        except (tifxyz.TifxyzError, OSError, ValueError) as exc:  # pragma: no cover - corrupted mesh fallback
            meshes_failed.append(f"{pref.name}: {exc}")
            continue
        valid_sub = mesh.valid[::step, ::step]
        if not valid_sub.any():
            valid_sub = mesh.valid
            xyz_sub = mesh.xyz
        else:
            xyz_sub = mesh.xyz[:, ::step, ::step]
        if not valid_sub.any():
            continue
        pts = np.stack([xyz_sub[0][valid_sub], xyz_sub[1][valid_sub], xyz_sub[2][valid_sub]], axis=1).astype(
            np.float64
        )
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        if pts.shape[0] == 0:
            continue
        chunks_xyz.append(pts)
        owners.extend([pref.name] * int(pts.shape[0]))
        meshes_loaded += 1

    if extra_xyz:
        ex_arr = np.asarray(extra_xyz, dtype=np.float64)
        if ex_arr.ndim == 2 and ex_arr.shape[1] == 3:
            finite = np.isfinite(ex_arr).all(axis=1)
            ex_arr = ex_arr[finite]
            if ex_arr.shape[0] > 0:
                chunks_xyz.append(ex_arr)
                owners.extend([f"explicit_exclude_{i}" for i in range(int(ex_arr.shape[0]))])

    if not chunks_xyz:
        return None, [], {
            "meshes_discovered": int(disc.get("total_discovered", 0)),
            "meshes_loaded": 0,
            "meshes_failed": meshes_failed,
            "nodes_indexed": 0,
            "node_stride": step,
        }

    all_pts = np.concatenate(chunks_xyz, axis=0)
    tree = cKDTree(all_pts)
    return tree, owners, {
        "meshes_discovered": int(disc.get("total_discovered", 0)),
        "meshes_loaded": meshes_loaded,
        "meshes_failed": meshes_failed,
        "nodes_indexed": int(all_pts.shape[0]),
        "node_stride": step,
    }


def select_topk_seeds_3d(
    candidates: Iterable[dict[str, Any]],
    *,
    pixel_um: float = DEFAULT_TARGET_PIXEL_UM,
    top_k: int = DEFAULT_TOP_K,
    nms_radius_mm: float = DEFAULT_NMS_RADIUS_MM,
    exclude_radius_mm: float = DEFAULT_EXCLUDE_RADIUS_MM,
    already_read_dirs: Sequence[Path | str] = (),
    extra_exclude_xyz: Sequence[Sequence[float]] = (),
    min_score: float = 0.0,
    node_stride: int = 2,
) -> dict[str, Any]:
    """Deduplicate, 3D-exclude already-read regions, and apply 3D spatial NMS for top-K seeds.

    Parameters
    ----------
    nms_radius_mm:
        Minimum 3D Euclidean separation between any two selected seeds (default ``15.0 mm``).
    exclude_radius_mm:
        Minimum 3D Euclidean clearance from any already-read mesh node (default ``15.0 mm``).
    """
    vox_per_mm = 1000.0 / float(pixel_um)
    nms_vox = max(0.0, float(nms_radius_mm)) * vox_per_mm
    excl_vox = max(0.0, float(exclude_radius_mm)) * vox_per_mm
    k_limit = max(1, int(top_k))

    # Deduplicate overlapping chunk evaluations of the exact same (piece, row, col)
    best_by_key: dict[tuple[str, int, int], dict[str, Any]] = {}
    for raw in candidates:
        cand = dict(raw)
        validate_not_holdout(str(cand.get("scroll", "")))
        key = (str(cand["piece"]), int(cand["row"]), int(cand["col"]))
        prev = best_by_key.get(key)
        if prev is None or float(cand["composite_score"]) > float(prev["composite_score"]):
            best_by_key[key] = cand

    ranked = sorted(
        best_by_key.values(),
        key=lambda c: (-float(c["composite_score"]), str(c["piece"]), int(c["row"]), int(c["col"])),
    )

    excl_tree, excl_owners, excl_summary = build_exclusion_kdtree(
        already_read_dirs, extra_xyz=extra_exclude_xyz, node_stride=node_stride
    )

    selected: list[dict[str, Any]] = []
    selected_xyz: list[np.ndarray] = []
    excluded_already_read: list[dict[str, Any]] = []
    suppressed_nms: list[dict[str, Any]] = []
    below_min_score = 0

    for cand in ranked:
        score = float(cand["composite_score"])
        if score <= float(min_score):
            below_min_score += 1
            continue
        xyz = np.asarray(cand["xyz"], dtype=np.float64)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            continue

        nearest_prior_mm: float | None = None
        nearest_prior_mesh: str | None = None
        if excl_tree is not None:
            dist_vox, idx = excl_tree.query(xyz)
            nearest_prior_mm = round(float(dist_vox) / vox_per_mm, 3)
            nearest_prior_mesh = excl_owners[int(idx)]
            if float(dist_vox) < excl_vox:
                excluded_already_read.append(
                    {
                        "window_id": cand["window_id"],
                        "composite_score": score,
                        "xyz": cand["xyz"],
                        "nearest_prior_mm": nearest_prior_mm,
                        "nearest_prior_mesh": nearest_prior_mesh,
                    }
                )
                continue

        # 3D spatial NMS against all already-selected hotter seeds
        too_close_to: str | None = None
        min_sel_mm: float | None = None
        for sel_item, sel_pt in zip(selected, selected_xyz):
            d_vox = float(np.linalg.norm(xyz - sel_pt))
            d_mm = d_vox / vox_per_mm
            if min_sel_mm is None or d_mm < min_sel_mm:
                min_sel_mm = d_mm
            if d_vox < nms_vox:
                too_close_to = str(sel_item["window_id"])
                break
        if too_close_to is not None:
            suppressed_nms.append(
                {
                    "window_id": cand["window_id"],
                    "composite_score": score,
                    "xyz": cand["xyz"],
                    "suppressed_by": too_close_to,
                    "distance_mm": round(float(min_sel_mm or 0.0), 3),
                }
            )
            continue

        rank = len(selected) + 1
        enriched = {
            **cand,
            "rank": rank,
            "nearest_prior_mm": nearest_prior_mm,
            "nearest_prior_mesh": nearest_prior_mesh,
            "min_selected_separation_mm": round(float(min_sel_mm), 3) if min_sel_mm is not None else None,
        }
        selected.append(enriched)
        selected_xyz.append(xyz)
        if len(selected) >= k_limit:
            break

    # Verify pairwise minimum 3D distance across final top-K seeds
    min_pair_mm: float | None = None
    for i in range(len(selected_xyz)):
        for j in range(i + 1, len(selected_xyz)):
            d_mm = float(np.linalg.norm(selected_xyz[i] - selected_xyz[j])) / vox_per_mm
            if min_pair_mm is None or d_mm < min_pair_mm:
                min_pair_mm = d_mm

    return {
        "pixel_um": float(pixel_um),
        "top_k_requested": k_limit,
        "nms_radius_mm": float(nms_radius_mm),
        "exclude_radius_mm": float(exclude_radius_mm),
        "candidates_unique": len(ranked),
        "selected_count": len(selected),
        "excluded_already_read_count": len(excluded_already_read),
        "suppressed_nms_count": len(suppressed_nms),
        "below_min_score_count": below_min_score,
        "min_pairwise_separation_mm": round(float(min_pair_mm), 3) if min_pair_mm is not None else None,
        "exclusion_index": excl_summary,
        "selected": selected,
        "excluded_already_read": excluded_already_read[:100],
        "suppressed_nms": suppressed_nms[:100],
    }


def emit_vc3d_growth_protocol(
    study_id: str,
    selected_seeds: Sequence[dict[str, Any]],
    *,
    generations: int = DEFAULT_VC3D_GENERATIONS,
    weight_preset: str = DEFAULT_VC3D_WEIGHT_PRESET,
    min_area_cm: float = 0.3,
    rng_seed: int = 1,
    max_parallel: int = 4,
    safe_bbox: dict[str, int] | None = None,
    seed_prefix: str = "md",
    standing: str | None = None,
) -> dict[str, Any]:
    """Emit a turnkey ``VC3D-cc0c530`` Grid A1 ``140-175 gen`` growth protocol JSON.

    Built directly through :func:`vesuvius_lab.surface_growth.build_growth_protocol` so every
    scroll passes First Letters prize-volume validation, pins the exact ``VC3D-cc0c530`` AppImage
    SHA-256, sets ``VC_GRID_CACHE_BYTES=8589934592`` / ``OPENBLAS_NUM_THREADS=1``, and attaches
    recalibrated Grid A1 Ceres weights plus per-seed 3D anchor coordinates and Z-envelopes.
    """
    gen = int(generations)
    if gen < 10 or gen > 300:
        raise ValueError(f"generations must be within [10, 300], got {gen}")
    if weight_preset not in sg.VC3D_WEIGHT_PRESETS:
        raise ValueError(
            f"Unknown weight_preset {weight_preset!r}; expected one of {sorted(sg.VC3D_WEIGHT_PRESETS)}"
        )
    if not selected_seeds:
        raise ValueError("Cannot emit VC3D growth protocol: selected_seeds is empty.")

    seeds_dict: dict[str, dict[str, Any]] = {}
    seed_params: dict[str, dict[str, Any]] = {}
    provenance_rows: list[dict[str, Any]] = []
    z_pad = gen * 20 + 600

    for idx, item in enumerate(selected_seeds, 1):
        scroll = validate_not_holdout(str(item["scroll"]))
        xyz = [float(v) for v in item["xyz"]]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"Seed #{idx} has invalid xyz: {xyz!r}")
        x_int, y_int, z_int = round(xyz[0]), round(xyz[1]), round(xyz[2])
        seed_name = f"{scroll}_{seed_prefix}{idx:02d}_z{z_int}_x{x_int}_y{y_int}_gen{gen}"
        seeds_dict[seed_name] = {
            "scroll": scroll,
            "xyz": [round(xyz[0], 2), round(xyz[1], 2), round(xyz[2], 2)],
        }
        sp: dict[str, Any] = {
            "seed_anchor_xyz": [round(xyz[0], 2), round(xyz[1], 2), round(xyz[2], 2)],
            "z_min": max(0, z_int - z_pad),
            "z_max": z_int + z_pad,
        }
        if safe_bbox is not None:
            sp["x_min"] = int(safe_bbox["x_min"])
            sp["x_max"] = int(safe_bbox["x_max"])
            sp["y_min"] = int(safe_bbox["y_min"])
            sp["y_max"] = int(safe_bbox["y_max"])
            sp["z_min"] = max(int(safe_bbox["z_min"]), sp["z_min"])
            sp["z_max"] = min(int(safe_bbox["z_max"]), sp["z_max"])
        seed_params[seed_name] = sp
        provenance_rows.append(
            {
                "seed": seed_name,
                "rank": int(item.get("rank", idx)),
                "scroll": scroll,
                "source_window_id": item.get("window_id"),
                "source_piece": item.get("piece"),
                "polarity": item.get("polarity"),
                "composite_score": item.get("composite_score"),
                "share_prim_50": item.get("share_prim_50"),
                "share_ctrl_50": item.get("share_ctrl_50"),
                "ratio_50_raw": item.get("ratio_50_raw"),
                "c60_prim": item.get("c60_prim"),
                "xyz": seeds_dict[seed_name]["xyz"],
                "nearest_prior_mm": item.get("nearest_prior_mm"),
            }
        )

    eff_standing = standing or (
        f"Whole-scroll metal-detector top-{len(seeds_dict)} VC3D-cc0c530 Grid A1 ({weight_preset}) "
        f"{gen}-gen targeted surface growth on First Letters eligible scrolls."
    )
    protocol = sg.build_growth_protocol(
        study_id,
        seeds_dict,
        generations=gen,
        min_area_cm=float(min_area_cm),
        rng_seed=int(rng_seed),
        standing=eff_standing,
        use_drift_resistant_params=True,
        loss_weights=sg.VC3D_WEIGHT_PRESETS[weight_preset],
        seed_params=seed_params,
        max_parallel=max(1, int(max_parallel)),
    )
    protocol["metal_detector_provenance"] = {
        "weight_preset": weight_preset,
        "generations": gen,
        "seeds_ranked": provenance_rows,
    }
    return protocol


def validate_vc3d_growth_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    """Validate that a protocol JSON satisfies pinned ``VC3D-cc0c530`` + First Letters contracts."""
    errors: list[str] = []
    app = protocol.get("appimage") or {}
    if app.get("sha256") != sg.VC3D_APPIMAGE_SHA256:
        errors.append(f"appimage.sha256 {app.get('sha256')!r} != pinned {sg.VC3D_APPIMAGE_SHA256!r}")
    if "VC3D-cc0c530" not in str(app.get("url", "")):
        errors.append(f"appimage.url does not reference VC3D-cc0c530: {app.get('url')!r}")

    grower = protocol.get("grower") or {}
    params = grower.get("params") or {}
    env = grower.get("env") or {}
    if str(env.get("VC_GRID_CACHE_BYTES")) != str(sg.VC3D_GRID_CACHE_BYTES):
        errors.append(f"VC_GRID_CACHE_BYTES={env.get('VC_GRID_CACHE_BYTES')!r} != {sg.VC3D_GRID_CACHE_BYTES}")
    if str(env.get("OPENBLAS_NUM_THREADS")) != str(sg.VC3D_OPENBLAS_NUM_THREADS):
        errors.append(f"OPENBLAS_NUM_THREADS={env.get('OPENBLAS_NUM_THREADS')!r} != {sg.VC3D_OPENBLAS_NUM_THREADS}")
    for key in ("normal_weight", "dist_weight", "straight_weight", "snap_weight", "sdir_weight"):
        if key not in params:
            errors.append(f"Missing VC3D loss weight {key!r} in grower.params")
    gen = int(params.get("generations") or 0)
    if gen < 10 or gen > 300:
        errors.append(f"Invalid generations={gen}")

    seeds = protocol.get("seeds") or {}
    xyz_map = seeds.get("xyz") or {}
    scroll_map = seeds.get("scroll") or {}
    scrolls_block = protocol.get("scrolls") or {}
    if not xyz_map:
        errors.append("No seeds in protocol.seeds.xyz")
    if set(xyz_map.keys()) != set(scroll_map.keys()):
        errors.append("seeds.xyz keys != seeds.scroll keys")

    for sname, scroll in scroll_map.items():
        try:
            validate_not_holdout(str(scroll))
            spec = sg.get_eligible_spec(str(scroll))
        except (ValueError, KeyError, RuntimeError) as exc:
            errors.append(f"Seed {sname}: {exc}")
            continue
        sb = scrolls_block.get(scroll) or {}
        if sb.get("volume") != spec.m7_s3_uri:
            errors.append(f"Scroll {scroll}: volume mismatch {sb.get('volume')!r} != {spec.m7_s3_uri!r}")
        if sb.get("normal_grids") != spec.normal_grids_s3_uri:
            errors.append(
                f"Scroll {scroll}: normal_grids mismatch {sb.get('normal_grids')!r} != {spec.normal_grids_s3_uri!r}"
            )
        coords = xyz_map.get(sname) or []
        if len(coords) != 3 or not all(math.isfinite(float(v)) for v in coords):
            errors.append(f"Seed {sname}: invalid xyz {coords!r}")

    if errors:
        raise ValueError("Invalid VC3D growth protocol: " + " | ".join(errors))
    return {
        "valid": True,
        "study": protocol.get("study"),
        "seed_count": len(xyz_map),
        "scrolls": sorted(scrolls_block.keys()),
        "generations": gen,
        "appimage_sha256": app.get("sha256"),
    }
