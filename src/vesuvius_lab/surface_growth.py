"""Track B VC3D surface-growing, inside-scroll seed picking, 3D overlap check, and batch assembly.

Covers all 17 First Letters eligible volumes (validated through ``vesuvius_lab.prizes``) so no
non-prize or higher-resolution rescan volume can ever be targeted. Streams level-5 masked CT
outlines and level-0 ``m7`` surface predictions over anonymous HTTPS with an atomic chunk cache
on ``D:``. Supports both published umbilicus axes and automatic level-5 outline-centroid axes,
plus 4-edge + extended-generation lead expansion around high-signal patches.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numcodecs
import numpy as np
from scipy.spatial import cKDTree

from . import prizes, tifxyz

S3_HTTPS = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
S3_BUCKET = "s3://vesuvius-challenge-open-data/"
M7_STAMP = "20260413222639"
VC3D_APPIMAGE_URL = (
    "https://github.com/ScrollPrize/villa/releases/download/vc3d-archive-latest-461875983/"
    "VC3D-cc0c530-2026-11-28-linux-x86_64.AppImage"
)
VC3D_APPIMAGE_SHA256 = "48e79e0d6d5b340ea029c59c0a81c242f9d7462518b4515eef8c132d8a6e7e12"
VC3D_GRID_CACHE_BYTES = 8589934592  # 8 GiB no-eviction knee for 200-gen patches (NormalGridVolume.cpp)
VC3D_OPENBLAS_NUM_THREADS = 1

LEVEL5_STRIDE = 32
CENTROID_STEP_SLICES = 16  # 512 level-0 voxels
CENTROID_MIN_PX = 1000
SEED_CUBE_HALF = 48
MAX_SURFACE_SHARE = 0.60

# Recalibrated anti-drift Ceres weights for VC3D cc0c530+ GrowPatch (PR #2486 / ff995b3 fixed the
# GrowPatch.cpp straightness bit-collision bug that silently dropped ~52% of all straightness terms
# and ~94% of diagonal straightness terms in c8f3ba4, plus the OpenMP LocalSolveConflicts race).
# With 16x diagonal stiffness restored:
# - Lower straight_weight (0.50 -> 0.30) to avoid over-stiffening genuine wrap curvature;
# - Lower snap_weight (0.40 -> 0.20) to avoid NormalConstraintPlane's 4-vx adjacent-wrap capture cliff;
# - Raise sdir_weight (1.0 -> 1.2) to resist shear onset before CauchyLoss(1.0) saturates;
# - Keep normal_weight=10.0 and dist_weight=1.5 (Track 3 Grid A1 / Grid B primary).
DEFAULT_VC3D_LOSS_WEIGHTS: dict[str, float] = {
    "normal_weight": 10.0,
    "dist_weight": 1.0,
    "straight_weight": 0.2,
    "snap_weight": 0.1,
    "sdir_weight": 1.0,
}
RECOMMENDED_VC3D_LOSS_WEIGHTS: dict[str, float] = {
    "normal_weight": 10.0,
    "dist_weight": 1.5,
    "straight_weight": 0.3,
    "snap_weight": 0.2,
    "sdir_weight": 1.2,
}
VC3D_WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    # Track 3 Grid A1 / Grid B balanced primary for fixed cc0c530+
    "balanced": dict(RECOMMENDED_VC3D_LOSS_WEIGHTS),
    # Track 3 Grid A2 for tightly compressed (<10 vx) wraps
    "compressed": {
        "normal_weight": 10.0,
        "dist_weight": 1.6,
        "straight_weight": 0.35,
        "snap_weight": 0.15,
        "sdir_weight": 1.5,
    },
    # Track 3 Grid A3 for tight high-curvature inner wraps near umbilicus
    "inner_wrap": {
        "normal_weight": 10.0,
        "dist_weight": 1.3,
        "straight_weight": 0.2,
        "snap_weight": 0.25,
        "sdir_weight": 1.2,
    },
    # Historical c8f3ba4 anti-drift weights (Grid A0 A/B control)
    "legacy_c8f3ba4": {
        "normal_weight": 10.0,
        "dist_weight": 1.5,
        "straight_weight": 0.5,
        "snap_weight": 0.4,
        "sdir_weight": 1.0,
    },
    "upstream_default": dict(DEFAULT_VC3D_LOSS_WEIGHTS),
}

# Zero-GPU post-growth geometric QC thresholds calibrated on PHerc0846B + 76 eligible patches
# (corr(area_ratio, Peak+-2) = -0.765, corr(bend_deg_med, Peak+-2) = -0.758).
GEOM_QC_MAX_AREA_RATIO = 1.15
GEOM_QC_MAX_STEP_P90 = 26.0
GEOM_QC_MAX_BEND_MED_DEG = 6.5
GEOM_QC_MAX_BEND_P90_DEG = 25.0


@dataclass(frozen=True)
class EligibleVolumeSpec:
    scroll: str
    volume_id: str
    scan_suffix: str
    pixel_um: float
    umbilicus_file: str | None = None
    masked_ct: bool = True

    @property
    def ct_zarr_name(self) -> str:
        tail = "-masked.zarr" if self.masked_ct else ".zarr"
        return f"{self.volume_id}-{self.scan_suffix}{tail}"

    @property
    def ct_s3_uri(self) -> str:
        return f"{S3_BUCKET}{self.scroll}/volumes/{self.ct_zarr_name}/0"

    @property
    def ct_https_base(self) -> str:
        return f"{S3_HTTPS}{self.scroll}/volumes/{self.ct_zarr_name}/"

    @property
    def m7_s3_uri(self) -> str:
        return (
            f"{S3_BUCKET}{self.scroll}/representations/predictions/surfaces/"
            f"{self.volume_id}-surface-{M7_STAMP}-surface-m7-L0-th0.2.zarr"
        )

    @property
    def m7_https_level0(self) -> str:
        return (
            f"{S3_HTTPS}{self.scroll}/representations/predictions/surfaces/"
            f"{self.volume_id}-surface-{M7_STAMP}-surface-m7-L0-th0.2.zarr/0/"
        )

    @property
    def normal_grids_s3_uri(self) -> str:
        return (
            f"{S3_BUCKET}{self.scroll}/representations/predictions/surfaces/"
            f"{self.volume_id}-surface-{M7_STAMP}-surface-m7-L0-th0.2.normal-grids"
        )

    @property
    def umbilicus_https_url(self) -> str | None:
        if not self.umbilicus_file:
            return None
        return f"{S3_HTTPS}{self.scroll}/representations/umbilicus/{self.umbilicus_file}"


ELIGIBLE_VOLUME_SPECS: dict[str, EligibleVolumeSpec] = {
    "PHerc0125": EligibleVolumeSpec(
        "PHerc0125", "20250821151825", "9.362um-1.2m-113keV", 9.362,
        "20250821151825-umbilicus-20260808111524.json",
    ),
    "PHerc0175A": EligibleVolumeSpec(
        "PHerc0175A", "20250521115057", "8.640um-1.2m-116keV", 8.640,
    ),
    "PHerc0175B": EligibleVolumeSpec(
        "PHerc0175B", "20250521125822", "8.640um-1.2m-116keV", 8.640,
    ),
    "PHerc0191": EligibleVolumeSpec(
        "PHerc0191", "20250821151635", "9.362um-1.2m-113keV", 9.362,
    ),
    "PHerc0257": EligibleVolumeSpec(
        "PHerc0257", "20250821151750", "9.362um-1.2m-113keV", 9.362,
    ),
    "PHerc0268": EligibleVolumeSpec(
        "PHerc0268", "20251110183117", "8.640um-1.2m-116keV", 8.640,
    ),
    "PHerc0358": EligibleVolumeSpec(
        "PHerc0358", "20250821151737", "9.362um-1.2m-113keV", 9.362,
        "20250821151737-umbilicus-20260922235631.json",
    ),
    "PHerc0483A": EligibleVolumeSpec(
        "PHerc0483A", "20250521140913", "8.640um-1.2m-116keV", 8.640,
    ),
    "PHerc0483B": EligibleVolumeSpec(
        "PHerc0483B", "20251124083638", "8.640um-1.2m-116keV", 8.640,
    ),
    "PHerc0490A": EligibleVolumeSpec(
        "PHerc0490A", "20250521151210", "8.640um-1.2m-116keV", 8.640,
    ),
    "PHerc0490B": EligibleVolumeSpec(
        "PHerc0490B", "20250521151215", "8.640um-1.2m-116keV", 8.640,
    ),
    "PHerc0800": EligibleVolumeSpec(
        "PHerc0800", "20250521135224", "8.640um-1.2m-116keV", 8.640,
        "20250521135224-umbilicus-20260924033751.json",
    ),
    "PHerc0813": EligibleVolumeSpec(
        "PHerc0813", "20250821151723", "9.362um-1.2m-113keV", 9.362,
        "20250821151723-umbilicus-20260924033203.json",
    ),
    "PHerc0826": EligibleVolumeSpec(
        "PHerc0826", "20250821151701", "9.362um-1.2m-113keV", 9.362,
        "20250821151701-umbilicus-20260808113303.json",
    ),
    "PHerc1203": EligibleVolumeSpec(
        "PHerc1203", "20250820131727", "9.362um-1.2m-113keV", 9.362,
        "20250820131727-umbilicus-20260924035533.json",
    ),
    "PHerc1218": EligibleVolumeSpec(
        "PHerc1218", "20250521120456", "8.640um-1.2m-116keV", 8.640,
    ),
    "PHerc1545": EligibleVolumeSpec(
        "PHerc1545", "20250821151648", "9.362um-1.2m-113keV", 9.362,
    ),
}


def get_eligible_spec(scroll: str) -> EligibleVolumeSpec:
    if scroll not in ELIGIBLE_VOLUME_SPECS:
        raise ValueError(
            f"{scroll!r} is not an eligible First Letters scroll "
            f"(known: {sorted(ELIGIBLE_VOLUME_SPECS)})"
        )
    spec = ELIGIBLE_VOLUME_SPECS[scroll]
    prizes.validate_prize_volume(spec.scroll, spec.volume_id, "first_letters")
    return spec


class HttpZarrReader:
    """Read-only Zarr v2 uint8 array over anonymous HTTPS with an atomic disk chunk cache."""

    def __init__(self, url: str, cache_dir: Path, *, timeout: int = 120) -> None:
        self.url = url.rstrip("/") + "/"
        self.cache_dir = Path(cache_dir)
        self.timeout = int(timeout)
        meta_path = self.cache_dir / ".zarray"
        if meta_path.is_file():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            raw = self._fetch_bytes(".zarray")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = meta_path.with_name(f".zarray.{os.getpid()}.{threading.get_ident()}.part")
            tmp.write_bytes(raw)
            try:
                tmp.replace(meta_path)
            except OSError:
                tmp.unlink(missing_ok=True)
            self.meta = json.loads(raw.decode("utf-8"))
        comp = self.meta.get("compressor")
        self.codec = numcodecs.get_codec(comp) if comp else None
        self.shape = np.asarray(self.meta["shape"], dtype=np.int64)
        self.chunks = np.asarray(self.meta["chunks"], dtype=np.int64)
        self.dtype = np.dtype(self.meta["dtype"])
        self._locks_guard = threading.Lock()
        self._chunk_locks: dict[tuple[int, int, int], threading.Lock] = {}

    def _chunk_lock(self, index: tuple[int, int, int]) -> threading.Lock:
        with self._locks_guard:
            lock = self._chunk_locks.get(index)
            if lock is None:
                lock = threading.Lock()
                self._chunk_locks[index] = lock
            return lock

    def _read_cached_bytes(self, path: Path) -> bytes | None:
        for attempt in range(5):
            try:
                return path.read_bytes()
            except FileNotFoundError:
                return None
            except PermissionError:
                if attempt == 4:
                    return None
                time.sleep(0.05 * (attempt + 1))
        return None

    def _fetch_bytes(self, rel: str) -> bytes:
        for attempt in range(5):
            try:
                with urllib.request.urlopen(self.url + rel, timeout=self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError:
                raise
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError(f"failed to fetch {self.url + rel}")

    def block(self, index: tuple[int, int, int]) -> np.ndarray:
        path = self.cache_dir.joinpath(*map(str, index))
        data: bytes | None = None
        if path.is_file():
            data = self._read_cached_bytes(path)
        if data is None:
            with self._chunk_lock(index):
                if path.is_file():
                    data = self._read_cached_bytes(path)
                if data is None:
                    sep = self.meta.get("dimension_separator", "/")
                    rel = sep.join(map(str, index))
                    try:
                        data = self._fetch_bytes(rel)
                    except urllib.error.HTTPError as err:
                        if err.code in (403, 404):
                            return np.zeros(tuple(int(v) for v in self.chunks), dtype=self.dtype)
                        raise
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
                    tmp.write_bytes(data)
                    try:
                        tmp.replace(path)
                    except OSError:
                        tmp.unlink(missing_ok=True)
        raw = self.codec.decode(data) if self.codec is not None else data
        return np.frombuffer(raw, dtype=self.dtype).reshape(tuple(int(v) for v in self.chunks))

    def read(self, lo: Any, hi: Any) -> np.ndarray:
        lo_arr = np.maximum(np.asarray(lo, dtype=np.int64), 0)
        hi_arr = np.minimum(np.asarray(hi, dtype=np.int64), self.shape)
        out_shape = tuple(int(v) for v in np.maximum(hi_arr - lo_arr, 0))
        out = np.zeros(out_shape, dtype=self.dtype)
        if (hi_arr <= lo_arr).any():
            return out
        c = self.chunks
        for cz in range(int(lo_arr[0] // c[0]), int((hi_arr[0] - 1) // c[0]) + 1):
            for cy in range(int(lo_arr[1] // c[1]), int((hi_arr[1] - 1) // c[1]) + 1):
                for cx in range(int(lo_arr[2] // c[2]), int((hi_arr[2] - 1) // c[2]) + 1):
                    blk = self.block((cz, cy, cx))
                    origin = np.array([cz, cy, cx], dtype=np.int64) * c
                    a = np.maximum(lo_arr, origin)
                    b = np.minimum(hi_arr, origin + c)
                    dst = tuple(slice(int(a[i] - lo_arr[i]), int(b[i] - lo_arr[i])) for i in range(3))
                    src = tuple(slice(int(a[i] - origin[i]), int(b[i] - origin[i])) for i in range(3))
                    out[dst] = blk[src]
        return out


def centroid_axis_from_level5(
    level5: np.ndarray,
    *,
    step_slices: int = CENTROID_STEP_SLICES,
    min_px: int = CENTROID_MIN_PX,
    stride: int = LEVEL5_STRIDE,
) -> list[dict[str, Any]]:
    """Estimate umbilicus-shaped control points from level-5 masked-CT slice centroids."""
    half = (stride - 1) / 2.0
    points: list[dict[str, Any]] = []
    for k in range(0, level5.shape[0], max(1, int(step_slices))):
        inside = np.argwhere(level5[k] > 0)
        if len(inside) < min_px:
            continue
        cy, cx = inside.mean(axis=0)
        points.append(
            {
                "x": round(float(cx) * stride + half, 1),
                "y": round(float(cy) * stride + half, 1),
                "z": round(float(k) * stride + half, 1),
                "outline_px": len(inside),
            }
        )
    return points


def radius_along_bearing(slice5: np.ndarray, cx: float, cy: float, bearing_deg: float) -> float:
    """Distance (level-5 px) from ``(cx, cy)`` to the last inside pixel before 3 px of outside."""
    dx = math.cos(math.radians(bearing_deg))
    dy = math.sin(math.radians(bearing_deg))
    last_inside, outside_run, t = 0.0, 0, 0.0
    h, w = slice5.shape
    while True:
        px, py = round(cx + t * dx), round(cy + t * dy)
        if not (0 <= py < h and 0 <= px < w):
            return last_inside
        if slice5[py, px] > 0:
            last_inside, outside_run = t, 0
        else:
            outside_run += 1
            if outside_run >= 6 and last_inside > 0:
                return last_inside
        t += 0.5


def ensure_axis_json(
    spec: EligibleVolumeSpec,
    level5: np.ndarray,
    cache_root: Path,
) -> tuple[Path, list[dict[str, Any]], str]:
    """Return ``(axis_json_path, control_points, axis_source)`` using published umbilicus or centroid."""
    cache_root.mkdir(parents=True, exist_ok=True)
    axis_path = cache_root / f"{spec.scroll}-umbilicus.json"
    if spec.umbilicus_https_url is not None:
        if not axis_path.is_file():
            with urllib.request.urlopen(spec.umbilicus_https_url, timeout=60) as resp:
                data = resp.read()
            tmp = axis_path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(axis_path)
        payload = json.loads(axis_path.read_text(encoding="utf-8"))
        return axis_path, sorted(payload["control_points"], key=lambda p: p["z"]), "published_umbilicus"
    points = centroid_axis_from_level5(level5)
    if len(points) < 2:
        # Relax threshold on very small/fragmentary scrolls so we still get a valid axis.
        points = centroid_axis_from_level5(level5, step_slices=8, min_px=100)
    payload = {
        "control_points": points,
        "metadata": {
            "source": "centroid of level-5 masked-CT outline (no published umbilicus)",
            "scroll": spec.scroll,
            "volume_id": spec.volume_id,
        },
    }
    axis_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return axis_path, sorted(points, key=lambda p: p["z"]), "level5_centroid"


def validate_seed_voxel(
    target_xyz: tuple[float, float, float],
    m7_reader: Any,
    ct0_reader: Any,
    *,
    half: int = SEED_CUBE_HALF,
    max_surface_share: float = MAX_SURFACE_SHARE,
    min_ct_nonzero_share: float = 0.5,
) -> dict[str, Any]:
    """Snap ``target_xyz`` (x, y, z) to the nearest non-saturated ``m7`` surface hit inside CT mask."""
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    center = np.rint([tz, ty, tx]).astype(int)
    block = m7_reader.read(center - half, center + half + 1)
    hits = np.argwhere(block >= 128)
    share = float(len(hits) / block.size) if block.size else 0.0
    result: dict[str, Any] = {
        "target_xyz": [round(tx, 1), round(ty, 1), round(tz, 1)],
        "surface_share_in_cube": round(share, 4),
    }
    if not len(hits):
        result["rejected"] = "no surface in cube"
        return result
    if share > max_surface_share:
        result["rejected"] = f"cube {share:.0%} surface (saturated)"
        return result
    lo = center - half
    zyx = hits + lo
    dists = np.linalg.norm(zyx - center, axis=1)
    k = int(np.argmin(dists))
    sz, sy, sx = (int(v) for v in zyx[k])
    hood = ct0_reader.read((sz - 4, sy - 4, sx - 4), (sz + 5, sy + 5, sx + 5))
    nonzero = float((hood > 0).mean()) if hood.size else 0.0
    result.update(
        {
            "candidate_xyz": [sx, sy, sz],
            "distance_to_target_voxels": round(float(dists[k]), 2),
            "ct_at_seed": int(hood[4, 4, 4]) if hood.shape == (9, 9, 9) else None,
            "ct_nonzero_share_9cube": round(nonzero, 4),
        }
    )
    if hood.shape != (9, 9, 9) or hood[4, 4, 4] == 0 or nonzero < min_ct_nonzero_share:
        result["rejected"] = "seed outside the scan's mask"
        return result
    result["xyz"] = [float(sx), float(sy), float(sz)]
    return result


def pick_scroll_seeds(
    scroll: str,
    *,
    cache_root: Path,
    z_fractions: tuple[float, ...] = (1.0 / 3.0, 2.0 / 3.0),
    radial_fractions: tuple[float, ...] = (0.35, 0.70),
    offset_deg: float = 0.0,
    max_turns: int = 6,
) -> dict[str, Any]:
    """Stream level-5 outline + m7 + level-0 CT checks to pick validated inside-scroll seeds."""
    spec = get_eligible_spec(scroll)
    ct5 = HttpZarrReader(spec.ct_https_base + "5/", cache_root / f"{scroll}-ct-L5")
    ct0 = HttpZarrReader(spec.ct_https_base + "0/", cache_root / f"{scroll}-ct-L0")
    m7 = HttpZarrReader(spec.m7_https_level0, cache_root / f"{scroll}-m7-L0")
    level5 = ct5.read((0, 0, 0), ct5.shape)
    axis_path, pts, axis_source = ensure_axis_json(spec, level5, cache_root)
    zs = np.array([p["z"] for p in pts], dtype=float)
    xs = np.array([p["x"] for p in pts], dtype=float)
    ys = np.array([p["y"] for p in pts], dtype=float)
    z_levels = [round((zs[0] + f * (zs[-1] - zs[0])) / 100.0) * 100 for f in z_fractions]

    outline: dict[str, Any] = {
        "scroll": scroll,
        "volume_id": spec.volume_id,
        "pixel_um": spec.pixel_um,
        "axis_source": axis_source,
        "axis_json": str(axis_path),
        "ct_level5": [int(v) for v in ct5.shape],
        "ct_level0": [int(v) for v in ct0.shape],
        "m7": [int(v) for v in m7.shape],
        "axis_z_range": [float(zs[0]), float(zs[-1])],
        "z_levels": z_levels,
        "level5_inside_share": round(float((level5 > 0).mean()), 4),
    }
    seeds: dict[str, dict[str, Any] | None] = {}
    attempts: list[dict[str, Any]] = []
    for i, z in enumerate(z_levels):
        ax = float(np.interp(z, zs, xs))
        ay = float(np.interp(z, zs, ys))
        slice5 = level5[min(round(z / LEVEL5_STRIDE), level5.shape[0] - 1)]
        axis_inside = bool(
            0 <= round(ay / LEVEL5_STRIDE) < slice5.shape[0]
            and 0 <= round(ax / LEVEL5_STRIDE) < slice5.shape[1]
            and slice5[round(ay / LEVEL5_STRIDE), round(ax / LEVEL5_STRIDE)] > 0
        )
        outline[f"axis_inside_z{z}"] = axis_inside
        for j, frac in enumerate(radial_fractions):
            name = f"{scroll}_z{z}_f{round(frac * 100)}"
            found = None
            for turn in range(max_turns):
                bearing = (offset_deg + 90 * i + 45 * j + 30 * turn) % 360
                r = radius_along_bearing(slice5, ax / LEVEL5_STRIDE, ay / LEVEL5_STRIDE, bearing) * LEVEL5_STRIDE
                tx = ax + frac * r * math.cos(math.radians(bearing))
                ty = ay + frac * r * math.sin(math.radians(bearing))
                checked = validate_seed_voxel((tx, ty, float(z)), m7, ct0)
                attempt = {
                    "seed": name,
                    "scroll": scroll,
                    "z": z,
                    "fraction": frac,
                    "bearing_deg": bearing,
                    "axis_xy": [round(ax, 1), round(ay, 1)],
                    "radius_voxels": round(r, 1),
                    **checked,
                }
                attempts.append(attempt)
                if "xyz" in checked:
                    found = attempt
                    break
            seeds[name] = found
    return {"outline": outline, "seeds": seeds, "attempts": attempts}


def pick_lead_expansion_seeds(
    patch_dir: Path,
    scroll: str,
    *,
    cache_root: Path,
    edge_inset_nodes: int = 8,
    edge_band_width: int = 8,
    max_edge_snap_voxels: float = 4.0,
    max_edge_surface_share: float = 0.42,
    extended_generations: int = 175,
    edge_generations: int = 75,
    step_size: float = 20.0,
    z_pad_extra: int = 600,
    safe_bbox: dict[str, int] | None = None,
    center_window_rc: tuple[int, int] | None = None,
    window_px: int = 2136,
    edge_mode: str = "cardinal",
) -> dict[str, Any]:
    """Generate 4 edge seeds around an existing lead patch plus a long-gen center seed.

    Reads the patch's ``tifxyz`` grid, selects the geometrically cleanest (lowest local step
    distortion) valid node near the center of each edge band (inset by ``edge_inset_nodes``),
    validates each point on ``m7`` + level-0 CT, adds an extended-generation continuous center
    seed (at the original seed point or centered on ``center_window_rc`` raster pixel coordinates),
    and emits per-seed anti-drift ``seed_params`` (``seed_anchor_xyz`` + Level-5 ``safe_bbox`` +
    local Z envelope). ``edge_mode`` supports ``"cardinal"`` (north/south/west/east) and
    ``"north_fan"`` (north_west/north_east/west/east for northward leap-frog expansions).
    """
    from . import ct_quality as cq

    spec = get_eligible_spec(scroll)
    if int(extended_generations) < 1 or int(edge_generations) < 1:
        raise ValueError("extended_generations and edge_generations must be >= 1")
    if edge_mode not in ("cardinal", "north_fan"):
        raise ValueError(f"Unsupported edge_mode {edge_mode!r}; expected 'cardinal' or 'north_fan'.")

    patch_dir = Path(patch_dir)
    cache_root = Path(cache_root)
    mesh = tifxyz.read_tifxyz(patch_dir)
    meta_path = patch_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    xyz = np.asarray(mesh.xyz, dtype=np.float64)
    x, y, z = xyz[0], xyz[1], xyz[2]
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x != -1) & (y != -1) & (z > 0)
    h, w = valid.shape
    inset_r = min(edge_inset_nodes, max(1, h // 6))
    inset_c = min(edge_inset_nodes, max(1, w // 6))

    # Per-node local step deviation from nominal step_size so cardinal edge seeds avoid buckled fringes.
    step_err = np.zeros((h, w), dtype=np.float64)
    if h > 1:
        dv = np.linalg.norm(xyz[:, 1:, :] - xyz[:, :-1, :], axis=0)
        v_pair = valid[1:, :] & valid[:-1, :]
        dv_err = np.where(v_pair, np.abs(dv - float(step_size)), 0.0)
        step_err[:-1, :] = np.maximum(step_err[:-1, :], dv_err)
        step_err[1:, :] = np.maximum(step_err[1:, :], dv_err)
    if w > 1:
        du = np.linalg.norm(xyz[:, :, 1:] - xyz[:, :, :-1], axis=0)
        u_pair = valid[:, 1:] & valid[:, :-1]
        du_err = np.where(u_pair, np.abs(du - float(step_size)), 0.0)
        step_err[:, :-1] = np.maximum(step_err[:, :-1], du_err)
        step_err[:, 1:] = np.maximum(step_err[:, 1:], du_err)

    ct0 = HttpZarrReader(spec.ct_https_base + "0/", cache_root / f"{scroll}-ct-L0")
    m7 = HttpZarrReader(spec.m7_https_level0, cache_root / f"{scroll}-m7-L0")
    if safe_bbox is None:
        ct5 = HttpZarrReader(spec.ct_https_base + "5/", cache_root / f"{scroll}-ct-L5")
        level5 = ct5.read((0, 0, 0), ct5.shape)
        bbox = cq.scroll_safe_bbox_from_level5(level5)
    else:
        bbox = {k: int(safe_bbox[k]) for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")}

    def _ranked_edge_candidates(
        mask_band: np.ndarray,
        target_rc: tuple[float, float],
        max_candidates: int = 8,
    ) -> list[tuple[int, int, float, tuple[float, float, float]]]:
        coords = np.argwhere(valid & mask_band)
        if not len(coords):
            return []
        rr = coords[:, 0].astype(np.float64)
        cc = coords[:, 1].astype(np.float64)
        errs = step_err[coords[:, 0], coords[:, 1]]
        dist_center = np.hypot(rr - target_rc[0], cc - target_rc[1])
        # Strongly favor undistorted nodes while breaking ties toward the band midpoint.
        rank_score = errs + 0.02 * dist_center
        order = np.argsort(rank_score)[:max_candidates]
        out: list[tuple[int, int, float, tuple[float, float, float]]] = []
        for idx in order:
            r, c = int(coords[idx, 0]), int(coords[idx, 1])
            out.append((r, c, float(errs[idx]), (float(x[r, c]), float(y[r, c]), float(z[r, c]))))
        return out

    def _make_seed_params(seed_xyz: Sequence[float], gens: int) -> dict[str, Any]:
        z_int = round(float(seed_xyz[2]))
        z_pad = int(gens) * round(float(step_size)) + int(z_pad_extra)
        return {
            "seed_anchor_xyz": [float(v) for v in seed_xyz],
            "x_min": int(bbox["x_min"]),
            "x_max": int(bbox["x_max"]),
            "y_min": int(bbox["y_min"]),
            "y_max": int(bbox["y_max"]),
            "z_min": max(int(bbox["z_min"]), z_int - z_pad),
            "z_max": min(int(bbox["z_max"]), z_int + z_pad),
        }

    band_r = min(max(3, int(edge_band_width)), max(3, h // 8))
    band_c = min(max(3, int(edge_band_width)), max(3, w // 8))
    if edge_mode == "cardinal":
        bands = {
            "north": np.zeros_like(valid),
            "south": np.zeros_like(valid),
            "west": np.zeros_like(valid),
            "east": np.zeros_like(valid),
        }
        bands["north"][inset_r : inset_r + band_r, w // 4 : (3 * w) // 4] = True
        bands["south"][max(0, h - inset_r - band_r) : max(1, h - inset_r), w // 4 : (3 * w) // 4] = True
        bands["west"][h // 4 : (3 * h) // 4, inset_c : inset_c + band_c] = True
        bands["east"][h // 4 : (3 * h) // 4, max(0, w - inset_c - band_c) : max(1, w - inset_c)] = True
        band_centers = {
            "north": (float(inset_r) + 0.5 * band_r, float(w) / 2.0),
            "south": (float(max(0, h - inset_r)) - 0.5 * band_r, float(w) / 2.0),
            "west": (float(h) / 2.0, float(inset_c) + 0.5 * band_c),
            "east": (float(h) / 2.0, float(max(0, w - inset_c)) - 0.5 * band_c),
        }
    else:
        # North-fanning expansion: two wide northern rim anchors + both upper flanks
        bands = {
            "north_west": np.zeros_like(valid),
            "north_east": np.zeros_like(valid),
            "west": np.zeros_like(valid),
            "east": np.zeros_like(valid),
        }
        bands["north_west"][inset_r : inset_r + band_r, w // 8 : w // 2] = True
        bands["north_east"][inset_r : inset_r + band_r, w // 2 : (7 * w) // 8] = True
        bands["west"][h // 5 : (2 * h) // 3, inset_c : inset_c + band_c] = True
        bands["east"][h // 5 : (2 * h) // 3, max(0, w - inset_c - band_c) : max(1, w - inset_c)] = True
        band_centers = {
            "north_west": (float(inset_r) + 0.5 * band_r, float(w) * 0.30),
            "north_east": (float(inset_r) + 0.5 * band_r, float(w) * 0.72),
            "west": (float(h) * 0.42, float(inset_c) + 0.5 * band_c),
            "east": (float(h) * 0.42, float(max(0, w - inset_c)) - 0.5 * band_c),
        }

    base_name = patch_dir.name
    seeds: dict[str, dict[str, Any] | None] = {}
    generations_by_seed: dict[str, int] = {}
    seed_params: dict[str, dict[str, Any]] = {}

    def _expected_cm2(gens: int) -> float:
        # Calibrated to VC3D c8f3ba4 clean output (~(2*g - 3)^2 quads at step_size).
        side_quads = max(1, 2 * int(gens) - 3)
        return round((side_quads * float(step_size) * spec.pixel_um * 1e-4) ** 2, 2)

    def _select_best_in_band(
        mask_band: np.ndarray,
        target_rc: tuple[float, float],
        seed_name: str,
        role: str,
        gens: int,
        *,
        max_candidates: int = 32,
    ) -> dict[str, Any] | None:
        cands = _ranked_edge_candidates(mask_band, target_rc, max_candidates=max_candidates)
        best_pass: tuple[float, int, float, dict[str, Any]] | None = None
        fallback: tuple[float, float, dict[str, Any]] | None = None
        for r, c, local_err, pt in cands:
            checked = validate_seed_voxel(pt, m7, ct0)
            if "xyz" not in checked:
                continue
            snap_dist = float(checked.get("distance_to_target_voxels", 0.0))
            surf_share = float(checked.get("surface_share_in_cube", 0.0))
            ct_val = int(checked.get("ct_at_seed", 0))
            entry = {
                "seed": seed_name,
                "scroll": scroll,
                "role": role,
                "generations": int(gens),
                "expected_area_cm2": _expected_cm2(int(gens)),
                "edge_grid_rc": [r, c],
                "edge_local_step_err": round(local_err, 2),
                **checked,
            }
            if snap_dist <= float(max_edge_snap_voxels) and surf_share <= float(max_edge_surface_share):
                if snap_dist <= 1.0 and ct_val >= 80:
                    return entry
                pass_key = (snap_dist, -ct_val, surf_share)
                if best_pass is None or pass_key < (best_pass[0], best_pass[1], best_pass[2]):
                    best_pass = (snap_dist, -ct_val, surf_share, entry)
                continue
            fb_key = (snap_dist, surf_share)
            if fallback is None or fb_key < (fallback[0], fallback[1]):
                fallback = (snap_dist, surf_share, entry)
        if best_pass is not None:
            return best_pass[3]
        if fallback is not None:
            return fallback[2]
        return None

    # 1. Extended-generation run from the target window center (if provided) or original seed
    if center_window_rc is not None:
        win_r, win_c = int(center_window_rc[0]), int(center_window_rc[1])
        scale_raw = meta.get("scale") or [1.0 / float(step_size), 1.0 / float(step_size)]
        sx_scale = float(scale_raw[0])
        sy_scale = float(scale_raw[1]) if len(scale_raw) > 1 else sx_scale
        tgt_r = float(np.clip((win_r + 0.5 * float(window_px)) * sy_scale, 2.0, max(2.0, h - 3.0)))
        tgt_c = float(np.clip((win_c + 0.5 * float(window_px)) * sx_scale, 2.0, max(2.0, w - 3.0)))
        r_lo, r_hi = max(0, round(tgt_r) - 6), min(h, round(tgt_r) + 7)
        c_lo, c_hi = max(0, round(tgt_c) - 6), min(w, round(tgt_c) + 7)
        win_band = np.zeros_like(valid)
        win_band[r_lo:r_hi, c_lo:c_hi] = True
        ext_name = f"{base_name}_r{win_r}_c{win_c}_gen{int(extended_generations)}"
        chosen_center = _select_best_in_band(
            win_band, (tgt_r, tgt_c), ext_name, "extended_window_center", int(extended_generations), max_candidates=40
        )
        if chosen_center is None:
            r0, c0 = round(tgt_r), round(tgt_c)
            pt = (float(x[r0, c0]), float(y[r0, c0]), float(z[r0, c0]))
            ext_checked = validate_seed_voxel(pt, m7, ct0)
            if "xyz" not in ext_checked:
                ext_checked["xyz"] = [float(pt[0]), float(pt[1]), float(pt[2])]
                ext_checked["note"] = "retained window-center mesh coordinate"
            chosen_center = {
                "seed": ext_name,
                "scroll": scroll,
                "role": "extended_window_center",
                "generations": int(extended_generations),
                "expected_area_cm2": _expected_cm2(int(extended_generations)),
                "edge_grid_rc": [r0, c0],
                **ext_checked,
            }
        chosen_center["target_window_rc"] = [win_r, win_c]
        seeds[ext_name] = chosen_center
        generations_by_seed[ext_name] = int(extended_generations)
        seed_params[ext_name] = _make_seed_params(chosen_center["xyz"], int(extended_generations))
    else:
        orig_seed = meta.get("seed")
        if orig_seed is None:
            coords = np.argwhere(valid)
            r, c = int(coords[len(coords) // 2, 0]), int(coords[len(coords) // 2, 1])
            orig_seed = [float(x[r, c]), float(y[r, c]), float(z[r, c])]
        ext_name = f"{base_name}_gen{int(extended_generations)}"
        ext_checked = validate_seed_voxel((orig_seed[0], orig_seed[1], orig_seed[2]), m7, ct0)
        if "xyz" not in ext_checked:
            # Preserve original valid seed directly if it came straight from meta.json
            ext_checked["xyz"] = [float(orig_seed[0]), float(orig_seed[1]), float(orig_seed[2])]
            ext_checked["note"] = "retained original lead meta.json seed"
        seeds[ext_name] = {
            "seed": ext_name,
            "scroll": scroll,
            "role": "extended_center",
            "generations": int(extended_generations),
            "expected_area_cm2": _expected_cm2(int(extended_generations)),
            **ext_checked,
        }
        generations_by_seed[ext_name] = int(extended_generations)
        seed_params[ext_name] = _make_seed_params(ext_checked["xyz"], int(extended_generations))

    # 2. Four edge seeds (lowest local step distortion + crisp on-sheet m7 snap)
    for direction, band in bands.items():
        name = f"{base_name}_edge_{direction}"
        chosen = _select_best_in_band(
            band, band_centers[direction], name, f"edge_{direction}", int(edge_generations), max_candidates=32
        )
        seeds[name] = chosen
        if chosen is not None:
            generations_by_seed[name] = int(edge_generations)
            seed_params[name] = _make_seed_params(chosen["xyz"], int(edge_generations))

    return {
        "lead_patch": str(patch_dir),
        "scroll": scroll,
        "volume_id": spec.volume_id,
        "pixel_um": spec.pixel_um,
        "safe_bbox": bbox,
        "edge_mode": edge_mode,
        "center_window_rc": list(center_window_rc) if center_window_rc is not None else None,
        "extended_generations": int(extended_generations),
        "edge_generations": int(edge_generations),
        "expected_center_area_cm2": _expected_cm2(int(extended_generations)),
        "expected_edge_area_cm2": _expected_cm2(int(edge_generations)),
        "seeds": seeds,
        "generations_by_seed": generations_by_seed,
        "seed_params": seed_params,
    }


def compute_patch_overlaps(
    new_patches: dict[str, Path],
    prior_patches: dict[str, Path],
    *,
    tolerance_voxels: float = 15.0,
    subsample: int = 2,
) -> dict[str, dict[str, Any]]:
    """3D nearest-neighbor overlap fraction between each new ``tifxyz`` patch and prior patches."""
    def _points(patch_dir: Path) -> np.ndarray:
        mesh = tifxyz.read_tifxyz(patch_dir)
        x, y, z = (np.asarray(arr, dtype=np.float32)[::subsample, ::subsample] for arr in mesh.xyz)
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x != -1) & (y != -1) & (z > 0)
        if not valid.any():
            return np.zeros((0, 3), dtype=np.float32)
        return np.column_stack([x[valid], y[valid], z[valid]])

    prior_trees: dict[str, cKDTree] = {}
    for pname, pdir in prior_patches.items():
        pts = _points(pdir)
        if len(pts):
            prior_trees[pname] = cKDTree(pts)

    report: dict[str, dict[str, Any]] = {}
    for name, ndir in new_patches.items():
        pts = _points(ndir)
        if not len(pts):
            report[name] = {"nodes_checked": 0, "max_overlap_share": 0.0, "overlaps": {}}
            continue
        hits: dict[str, float] = {}
        for pname, tree in prior_trees.items():
            if pname == name:
                continue
            dists, _ = tree.query(pts, distance_upper_bound=float(tolerance_voxels))
            share = float(np.isfinite(dists).mean())
            if share > 0.0:
                hits[pname] = round(share, 4)
        report[name] = {
            "nodes_checked": len(pts),
            "tolerance_voxels": float(tolerance_voxels),
            "max_overlap_share": max(hits.values(), default=0.0),
            "overlaps": hits,
        }
    return report


def assess_patch_geometry(
    patch_dir: Path,
    *,
    pixel_um: float,
    step_size: float = 20.0,
    max_area_ratio: float = GEOM_QC_MAX_AREA_RATIO,
    max_step_p90: float = GEOM_QC_MAX_STEP_P90,
    max_bend_med_deg: float = GEOM_QC_MAX_BEND_MED_DEG,
    max_bend_p90_deg: float = GEOM_QC_MAX_BEND_P90_DEG,
) -> dict[str, Any]:
    """Zero-GPU pre-read VC3D mesh drift/buckling QC from ``tifxyz`` geometry alone.

    Measures quad area stretch relative to nominal ``step_size``, adjacent step lengths,
    and inter-node normal bend angles. Buckled starburst patches inflate area by 20-40%
    and exhibit 30-58 deg local bends (strongly anti-correlated with ``Peak +-2``).
    """
    patch_dir = Path(patch_dir)
    mesh = tifxyz.read_tifxyz(patch_dir)
    xyz = np.asarray(mesh.xyz, dtype=np.float64)
    valid = np.asarray(mesh.valid, dtype=bool)
    meta_path = patch_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    dv = np.linalg.norm(xyz[:, 1:, :] - xyz[:, :-1, :], axis=0)
    du = np.linalg.norm(xyz[:, :, 1:] - xyz[:, :, :-1], axis=0)
    steps = np.concatenate([dv[valid[1:, :] & valid[:-1, :]], du[valid[:, 1:] & valid[:, :-1]]])

    t_r, t_c, known = tifxyz.node_tangents(xyz, valid)
    normals = np.cross(t_r, t_c, axis=0)
    nlen = np.linalg.norm(normals, axis=0)
    ok = known & (nlen > 1e-6)
    n_unit = np.divide(normals, nlen, out=np.zeros_like(normals), where=ok)
    abs_nz = np.abs(n_unit[2, ok]) if ok.any() else np.zeros(0, dtype=np.float64)
    dn_r = np.abs(np.sum(n_unit[:, 1:, :] * n_unit[:, :-1, :], axis=0))[ok[1:, :] & ok[:-1, :]]
    dn_c = np.abs(np.sum(n_unit[:, :, 1:] * n_unit[:, :, :-1], axis=0))[ok[:, 1:] & ok[:, :-1]]
    ang_deg = np.degrees(np.arccos(np.clip(np.concatenate([dn_r, dn_c]), -1.0, 1.0)))

    n_quads = int((valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]).sum())
    vox_cm = float(pixel_um) * 1e-4
    nom_cm2 = float(n_quads) * (float(step_size) * vox_cm) ** 2
    area_cm2 = float(meta.get("area_cm2", 0.0))
    if area_cm2 <= 0.0 and n_quads > 0:
        p00 = xyz[:, :-1, :-1]
        p10 = xyz[:, 1:, :-1]
        p01 = xyz[:, :-1, 1:]
        p11 = xyz[:, 1:, 1:]
        qmask = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        a1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p01 - p00, axis=0), axis=0)
        a2 = 0.5 * np.linalg.norm(np.cross(p10 - p11, p01 - p11, axis=0), axis=0)
        area_cm2 = float((a1[qmask] + a2[qmask]).sum()) * (vox_cm**2)

    area_ratio = area_cm2 / max(nom_cm2, 1e-9) if nom_cm2 > 0 else 0.0
    step_med = float(np.median(steps)) if steps.size else 0.0
    step_p90 = float(np.percentile(steps, 90)) if steps.size else 0.0
    step_std = float(np.std(steps)) if steps.size else 0.0
    abs_nz_med = float(np.median(abs_nz)) if abs_nz.size else 0.0
    bend_med = float(np.median(ang_deg)) if ang_deg.size else 0.0
    bend_p90 = float(np.percentile(ang_deg, 90)) if ang_deg.size else 0.0

    valid_coords = xyz[:, valid]
    if valid_coords.size:
        h, w = valid.shape
        if valid[h // 2, w // 2]:
            center_xyz = [round(float(xyz[i, h // 2, w // 2]), 1) for i in range(3)]
        else:
            center_xyz = [round(float(np.median(valid_coords[i])), 1) for i in range(3)]
        bbox_xyz = [
            [round(float(valid_coords[i].min()), 1) for i in range(3)],
            [round(float(valid_coords[i].max()), 1) for i in range(3)],
        ]
    else:
        center_xyz = None
        bbox_xyz = None

    qc_reasons: list[str] = []
    if n_quads == 0:
        qc_reasons.append("empty_mesh")
    if area_ratio > max_area_ratio:
        qc_reasons.append(f"area_ratio={area_ratio:.3f}>{max_area_ratio:.2f}")
    if step_p90 > max_step_p90:
        qc_reasons.append(f"step_p90={step_p90:.2f}>{max_step_p90:.1f}")
    if bend_med > max_bend_med_deg:
        qc_reasons.append(f"bend_med={bend_med:.2f}>{max_bend_med_deg:.1f}")
    if bend_p90 > max_bend_p90_deg:
        qc_reasons.append(f"bend_p90={bend_p90:.2f}>{max_bend_p90_deg:.1f}")

    return {
        "grid_shape": [int(v) for v in mesh.grid_shape],
        "valid_quads": n_quads,
        "area_cm2": round(area_cm2, 3),
        "nominal_area_cm2": round(nom_cm2, 3),
        "area_ratio": round(area_ratio, 4),
        "step_med": round(step_med, 2),
        "step_p90": round(step_p90, 2),
        "step_std": round(step_std, 2),
        "abs_nz_med": round(abs_nz_med, 4),
        "bend_deg_med": round(bend_med, 2),
        "bend_deg_p90": round(bend_p90, 2),
        "center_xyz": center_xyz,
        "bbox_xyz": bbox_xyz,
        "qc_pass": len(qc_reasons) == 0,
        "qc_reasons": qc_reasons,
    }


def discover_prior_patches(
    data_root: Path,
    *,
    scroll: str | None = None,
) -> dict[str, Path]:
    """Locate all prior eligible ``tifxyz`` patches on ``D:`` for 3D KD-tree deduplication."""
    data_root = Path(data_root)
    found: dict[str, Path] = {}

    def _infer_scroll(batch_name: str, patch_name: str) -> str | None:
        for sc in ELIGIBLE_VOLUME_SPECS:
            if patch_name.startswith(sc):
                return sc
        if "pherc1203" in batch_name.lower():
            return "PHerc1203"
        return None

    outputs = data_root / "outputs"
    if outputs.is_dir():
        growth_prefixes = (
            "eligible-growth-",
            "lead-expansion-",
            "lead-expand-",
            "deep-clean-",
            "scale-clean-",
        )
        skip_parts = {"pipeline_job_staging", "staging", "jobp"}
        for folder in sorted(outputs.iterdir()):
            if not folder.is_dir():
                continue
            if not folder.name.startswith(growth_prefixes) or "-gpu-read-" in folder.name:
                continue
            for xtif in sorted(folder.rglob("x.tif")):
                if skip_parts.intersection(part.lower() for part in xtif.parts):
                    continue
                pdir = xtif.parent
                sc = _infer_scroll(folder.name, pdir.name)
                if scroll is not None and sc != scroll:
                    continue
                found[f"{folder.name}/{pdir.name}"] = pdir

    org_1203 = data_root / "cache" / "pherc1203-auto-grown"
    if org_1203.is_dir() and (scroll is None or scroll == "PHerc1203"):
        for xtif in sorted(org_1203.rglob("x.tif")):
            pdir = xtif.parent
            found[f"pherc1203-auto-grown/{pdir.name}"] = pdir

    return found


def build_prior_patch_kdtree(
    prior_patches: dict[str, Path],
    *,
    subsample: int = 2,
) -> tuple[cKDTree | None, int, dict[str, int]]:
    """Build a unified 3D ``cKDTree`` over all valid nodes of ``prior_patches``."""
    clouds: list[np.ndarray] = []
    counts: dict[str, int] = {}
    step = max(1, int(subsample))
    for pname, pdir in sorted(prior_patches.items()):
        try:
            mesh = tifxyz.read_tifxyz(pdir)
        except (tifxyz.TifxyzError, OSError):
            counts[pname] = 0
            continue
        x, y, z = (np.asarray(arr, dtype=np.float32)[::step, ::step] for arr in mesh.xyz)
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x != -1) & (y != -1) & (z > 0)
        if not valid.any():
            counts[pname] = 0
            continue
        pts = np.column_stack([x[valid], y[valid], z[valid]])
        clouds.append(pts)
        counts[pname] = len(pts)
    if not clouds:
        return None, 0, counts
    all_pts = np.vstack(clouds)
    return cKDTree(all_pts), len(all_pts), counts


def _is_seed_separated_from_selected(
    candidate_xyz: np.ndarray,
    candidate_normal_xyz: np.ndarray,
    selected: list[tuple[np.ndarray, np.ndarray]],
    *,
    min_euclidean_voxels: float = 220.0,
    min_normal_wrap_voxels: float = 120.0,
    min_tangential_voxels: float = 1600.0,
) -> bool:
    """Anisotropic sheet-aware 3D seed spacing: permits distinct wraps >=120 vx apart, spaces same-sheet seeds >=1600 vx."""
    for prev_xyz, prev_n in selected:
        delta = candidate_xyz - prev_xyz
        euclid = float(np.linalg.norm(delta))
        if euclid < min_euclidean_voxels:
            return False
        # Evaluate normal separation using both local normals so curved wraps stay conservative
        d_norm_a = abs(float(np.dot(delta, candidate_normal_xyz)))
        d_norm_b = abs(float(np.dot(delta, prev_n)))
        d_norm = min(d_norm_a, d_norm_b)
        d_tang = math.sqrt(max(0.0, euclid * euclid - max(d_norm_a, d_norm_b) ** 2))
        if d_norm < min_normal_wrap_voxels and d_tang < min_tangential_voxels:
            return False
    return True


def load_planned_protocol_exclusions(
    protocol_paths: Sequence[Path],
    *,
    scroll: str | None = None,
) -> list[dict[str, Any]]:
    """Load planned (not-yet-grown) seed locations & generations from ``protocol.json`` files."""
    exclusions: list[dict[str, Any]] = []
    for proto_path in protocol_paths:
        p = Path(proto_path)
        data = json.loads(p.read_text(encoding="utf-8"))
        default_gens = int((data.get("grower") or {}).get("params", {}).get("generations", 75))
        seeds_block = data.get("seeds") or {}
        xyz_map = seeds_block.get("xyz") or {}
        scroll_map = seeds_block.get("scroll") or {}
        gen_map = seeds_block.get("generations") or {}
        for name, coords in xyz_map.items():
            sc = str(scroll_map.get(name, ""))
            if scroll is not None and sc != scroll:
                continue
            exclusions.append(
                {
                    "seed": name,
                    "scroll": sc,
                    "xyz": [float(v) for v in coords],
                    "generations": int(gen_map.get(name, default_gens)),
                    "protocol": str(p),
                }
            )
    return exclusions


def _is_seed_separated_from_planned(
    candidate_xyz: np.ndarray,
    candidate_normal_xyz: np.ndarray,
    planned_exclusions: list[dict[str, Any]],
    *,
    min_euclidean_voxels: float = 220.0,
    min_normal_wrap_voxels: float = 120.0,
    min_tangential_voxels: float = 1600.0,
    step_size: float = 20.0,
    tangential_pad_voxels: float = 400.0,
) -> bool:
    """Reject seeds colliding with planned (un-grown) patches or their expected tangential reach."""
    for item in planned_exclusions:
        prev_xyz = np.asarray(item["xyz"], dtype=np.float64)
        delta = candidate_xyz - prev_xyz
        euclid = float(np.linalg.norm(delta))
        if euclid < min_euclidean_voxels:
            return False
        d_norm = abs(float(np.dot(delta, candidate_normal_xyz)))
        d_tang = math.sqrt(max(0.0, euclid * euclid - d_norm * d_norm))
        tang_reach = max(
            float(min_tangential_voxels),
            float(item.get("generations", 75)) * float(step_size) + float(tangential_pad_voxels),
        )
        if d_norm < min_normal_wrap_voxels and d_tang < tang_reach:
            return False
    return True


def pick_ct_guided_seeds(
    scroll: str,
    *,
    cache_root: Path,
    prior_patches: dict[str, Path] | None = None,
    planned_protocols: Sequence[Path] | None = None,
    target_area_cm2: float = 200.0,
    generations: int = 75,
    max_seeds: int = 36,
    min_seed_quality: float = 78.0,
    fallback_min_seed_quality: float = 70.0,
    max_abs_nz: float = 0.42,
    min_m7_plan: float = 0.90,
    min_m7_nem: float = 0.78,
    max_m7_share: float = 0.35,
    prior_clearance_voxels: float = 120.0,
    min_seed_euclidean_voxels: float = 220.0,
    min_normal_wrap_voxels: float = 120.0,
    min_tangential_voxels: float = 1600.0,
    z_fractions: tuple[float, ...] = (0.14, 0.24, 0.34, 0.44, 0.54, 0.64, 0.74, 0.84),
    radial_fractions: tuple[float, ...] = (0.28, 0.52, 0.76),
    bearings_per_ring: tuple[int, ...] = (4, 5, 6),
    priority_z_range: tuple[float, float] | None = None,
    priority_z_bonus: float = 15.0,
    z_range: tuple[float, float] | None = None,
    seed_prefix: str = "ct",
    max_workers: int = 8,
    precomputed_scan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select CT-guided high-density clean laminar seeds deduplicated via 3D KD-tree against prior patches."""
    from . import ct_quality as cq

    spec = get_eligible_spec(scroll)
    cache_root = Path(cache_root)
    scan = precomputed_scan or cq.scan_scroll_ct_quality(
        scroll,
        cache_root=cache_root,
        include_m7=True,
        z_fractions=z_fractions,
        radial_fractions=radial_fractions,
        bearings_per_ring=bearings_per_ring,
        max_workers=max_workers,
    )
    safe_bbox = scan["safe_bbox"]

    prior_map = dict(prior_patches) if prior_patches is not None else {}
    prior_tree, prior_nodes, prior_counts = build_prior_patch_kdtree(prior_map, subsample=2)
    planned_paths = [Path(p) for p in (planned_protocols or [])]
    planned_exclusions = load_planned_protocol_exclusions(planned_paths, scroll=scroll)

    ct0 = HttpZarrReader(spec.ct_https_base + "0/", cache_root / f"{scroll}-ct-L0")
    m7 = HttpZarrReader(spec.m7_https_level0, cache_root / f"{scroll}-m7-L0")

    # Expected clean patch area for `generations` (step=20, 8-way square grid = (2*g+1)x(2*g+1) quads)
    per_patch_cm2 = ((2 * int(generations) + 1) * 20.0 * spec.pixel_um * 1e-4) ** 2
    needed_seeds = min(int(max_seeds), max(8, math.ceil(float(target_area_cm2) / max(per_patch_cm2, 0.5))))

    def _passes_tier(slab: dict[str, Any], min_q: float, nz_cap: float, plan_floor: float) -> bool:
        if slab.get("empty"):
            return False
        if float(slab.get("seed_quality_score", 0.0)) < min_q:
            return False
        if float(slab.get("abs_nz", 1.0)) > nz_cap:
            return False
        m7_plan = slab.get("m7_plan")
        m7_nem = slab.get("m7_nem")
        m7_sh = slab.get("m7_share")
        if m7_plan is not None and float(m7_plan) < plan_floor:
            return False
        if m7_nem is not None and float(m7_nem) < min_m7_nem:
            return False
        return not (m7_sh is not None and not 0.06 <= float(m7_sh) <= max_m7_share)

    def _slab_sort_key(slab: dict[str, Any]) -> tuple[float, float]:
        q = float(slab.get("seed_quality_score", 0.0))
        bonus = 0.0
        if priority_z_range is not None:
            z_val = float(slab["xyz"][2])
            if float(priority_z_range[0]) <= z_val <= float(priority_z_range[1]):
                bonus = float(priority_z_bonus)
        return (-(q + bonus), -q)

    raw_valid = [s for s in scan["slabs"] if not s.get("empty")]
    if z_range is not None:
        raw_valid = [
            s for s in raw_valid if float(z_range[0]) <= float(s["xyz"][2]) <= float(z_range[1])
        ]
    valid_slabs = sorted(raw_valid, key=_slab_sort_key)
    tier_specs = [
        ("tier1_strict", min_seed_quality, max_abs_nz, min_m7_plan),
        ("tier2_clean", fallback_min_seed_quality, min(0.55, max_abs_nz + 0.10), max(0.75, min_m7_plan - 0.10)),
    ]

    selected_seeds: dict[str, dict[str, Any]] = {}
    seed_params: dict[str, dict[str, Any]] = {}
    selected_geom: list[tuple[np.ndarray, np.ndarray]] = []
    rejected_prior_overlap = 0
    rejected_planned_overlap = 0
    rejected_mutual_spacing = 0
    rejected_voxel_snap = 0
    seen_slab_ids: set[int] = set()

    for tier_name, min_q, nz_cap, plan_floor in tier_specs:
        if len(selected_seeds) >= needed_seeds:
            break
        for idx, slab in enumerate(valid_slabs):
            if len(selected_seeds) >= needed_seeds:
                break
            if idx in seen_slab_ids or not _passes_tier(slab, min_q, nz_cap, plan_floor):
                continue
            seen_slab_ids.add(idx)

            tx, ty, tz = (float(v) for v in slab["xyz"])
            checked = validate_seed_voxel(
                (tx, ty, tz),
                m7,
                ct0,
                max_surface_share=max(0.45, max_m7_share + 0.08),
            )
            if "xyz" not in checked:
                rejected_voxel_snap += 1
                continue

            cand_xyz = np.array(checked["xyz"], dtype=np.float64)
            # Dominant normal from ct_quality is (nz, ny, nx) -> convert to (nx, ny, nz)
            n_zyx = slab.get("dominant_normal_zyx") or [0.0, 0.0, 1.0]
            cand_n_xyz = np.array([n_zyx[2], n_zyx[1], n_zyx[0]], dtype=np.float64)
            n_len = float(np.linalg.norm(cand_n_xyz))
            if n_len > 1e-6:
                cand_n_xyz /= n_len
            else:
                cand_n_xyz = np.array([1.0, 0.0, 0.0], dtype=np.float64)

            prior_dist = None
            if prior_tree is not None:
                dist, _ = prior_tree.query(cand_xyz)
                prior_dist = round(float(dist), 2)
                if float(dist) < float(prior_clearance_voxels):
                    rejected_prior_overlap += 1
                    continue

            if planned_exclusions and not _is_seed_separated_from_planned(
                cand_xyz,
                cand_n_xyz,
                planned_exclusions,
                min_euclidean_voxels=max(min_seed_euclidean_voxels, prior_clearance_voxels),
                min_normal_wrap_voxels=max(min_normal_wrap_voxels, prior_clearance_voxels),
                min_tangential_voxels=min_tangential_voxels,
            ):
                rejected_planned_overlap += 1
                continue

            if not _is_seed_separated_from_selected(
                cand_xyz,
                cand_n_xyz,
                selected_geom,
                min_euclidean_voxels=min_seed_euclidean_voxels,
                min_normal_wrap_voxels=min_normal_wrap_voxels,
                min_tangential_voxels=min_tangential_voxels,
            ):
                rejected_mutual_spacing += 1
                continue

            rank_i = len(selected_seeds) + 1
            z_int = round(float(cand_xyz[2]))
            rf_int = round(float(slab.get("radial_fraction", 0.5)) * 100)
            b_int = round(float(slab.get("bearing_deg", 0.0)))
            seed_name = f"{scroll}_{seed_prefix}{rank_i:02d}_z{z_int}_f{rf_int}_b{b_int}"

            # Per-seed anchor + safe 3D bounding box clamped to scroll Level-5 outline
            # plus a reasonable local Z envelope (+- (generations * 20 + 600) voxels) so
            # growth stays inside the verified laminar band.
            z_pad = int(generations) * 20 + 600
            sp = {
                "seed_anchor_xyz": [float(v) for v in checked["xyz"]],
                "x_min": int(safe_bbox["x_min"]),
                "x_max": int(safe_bbox["x_max"]),
                "y_min": int(safe_bbox["y_min"]),
                "y_max": int(safe_bbox["y_max"]),
                "z_min": max(int(safe_bbox["z_min"]), z_int - z_pad),
                "z_max": min(int(safe_bbox["z_max"]), z_int + z_pad),
            }
            in_priority_band = bool(
                priority_z_range is not None
                and float(priority_z_range[0]) <= float(cand_xyz[2]) <= float(priority_z_range[1])
            )
            selected_seeds[seed_name] = {
                "seed": seed_name,
                "scroll": scroll,
                "tier": tier_name,
                "in_priority_z_band": in_priority_band,
                "expected_area_cm2": round(per_patch_cm2, 2),
                "prior_nearest_voxels": prior_dist,
                "ct_laminar_score": slab["ct_laminar_score"],
                "m7_sheet_score": slab.get("m7_sheet_score"),
                "seed_quality_score": slab["seed_quality_score"],
                "abs_nz": slab["abs_nz"],
                "plan_med": slab["plan_med"],
                "m7_plan": slab.get("m7_plan"),
                "m7_nem": slab.get("m7_nem"),
                "radial_fraction": slab.get("radial_fraction"),
                "bearing_deg": slab.get("bearing_deg"),
                **checked,
            }
            seed_params[seed_name] = sp
            selected_geom.append((cand_xyz, cand_n_xyz))

    return {
        "scroll": scroll,
        "volume_id": spec.volume_id,
        "pixel_um": spec.pixel_um,
        "axis_source": scan["axis_source"],
        "axis_json": scan["axis_json"],
        "safe_bbox": safe_bbox,
        "generations": int(generations),
        "per_patch_expected_cm2": round(per_patch_cm2, 2),
        "target_area_cm2": round(float(target_area_cm2), 1),
        "expected_total_area_cm2": round(len(selected_seeds) * per_patch_cm2, 1),
        "priority_z_range": list(priority_z_range) if priority_z_range is not None else None,
        "prior_patches_checked": len(prior_counts),
        "prior_nodes_indexed": prior_nodes,
        "prior_clearance_voxels": float(prior_clearance_voxels),
        "planned_protocols_checked": [str(p) for p in planned_paths],
        "planned_seeds_excluded": len(planned_exclusions),
        "slabs_evaluated": len(scan["slabs"]),
        "slabs_valid": len(valid_slabs),
        "rejected_prior_overlap": rejected_prior_overlap,
        "rejected_planned_overlap": rejected_planned_overlap,
        "rejected_mutual_spacing": rejected_mutual_spacing,
        "rejected_voxel_snap": rejected_voxel_snap,
        "seeds": selected_seeds,
        "seed_params": seed_params,
    }


def partition_balanced_waves(
    items: Sequence[Any],
    max_per_wave: int,
) -> list[list[Any]]:
    """Split ``items`` in order into balanced waves of at most ``max_per_wave`` items each."""
    seq = list(items)
    if not seq:
        return []
    cap = int(max_per_wave)
    if cap <= 0 or len(seq) <= cap:
        return [seq]
    n_waves = math.ceil(len(seq) / cap)
    base, rem = divmod(len(seq), n_waves)
    waves: list[list[Any]] = []
    cursor = 0
    for idx in range(n_waves):
        size = base + (1 if idx < rem else 0)
        waves.append(seq[cursor : cursor + size])
        cursor += size
    return waves


def build_growth_protocol(
    study_id: str,
    seeds: dict[str, dict[str, Any] | None],
    *,
    generations: int = 75,
    generations_by_seed: dict[str, int] | None = None,
    min_area_cm: float = 0.3,
    rng_seed: int = 1,
    standing: str = "Exploratory search growth on First Letters eligible scrolls.",
    use_drift_resistant_params: bool = False,
    loss_weights: dict[str, float] | None = None,
    seed_params: dict[str, dict[str, Any]] | None = None,
    max_parallel: int | None = None,
) -> dict[str, Any]:
    """Assemble a ``protocol.json`` consumable by ``scripts/colab_pipeline/colab_grow_runner.py``."""
    scrolls_block: dict[str, dict[str, Any]] = {}
    xyz_map: dict[str, list[float]] = {}
    scroll_map: dict[str, str] = {}
    gen_map: dict[str, int] = {}
    per_seed_params_map: dict[str, dict[str, Any]] = {}

    for name, info in seeds.items():
        if not info or "xyz" not in info:
            continue
        scroll = str(info["scroll"])
        spec = get_eligible_spec(scroll)
        scrolls_block.setdefault(
            scroll,
            {
                "volume": spec.m7_s3_uri,
                "normal_grids": spec.normal_grids_s3_uri,
                "voxelsize": spec.pixel_um,
            },
        )
        xyz_map[name] = [float(v) for v in info["xyz"]]
        scroll_map[name] = scroll
        if generations_by_seed and name in generations_by_seed:
            gen_map[name] = int(generations_by_seed[name])
        if seed_params and name in seed_params:
            per_seed_params_map[name] = dict(seed_params[name])

    if not xyz_map:
        raise ValueError("Cannot build growth protocol: zero valid seeds provided.")

    voxelsizes = {v["voxelsize"] for v in scrolls_block.values()}
    default_vox = next(iter(voxelsizes)) if len(voxelsizes) == 1 else 9.362
    grower_params: dict[str, Any] = {
        "generations": int(generations),
        "min_area_cm": float(min_area_cm),
        "mode": "random_seed",
        "thread_limit": 1,
        "use_cuda": False,
        "voxelsize": float(default_vox),
    }
    if use_drift_resistant_params:
        grower_params.update(RECOMMENDED_VC3D_LOSS_WEIGHTS)
    if loss_weights:
        grower_params.update({str(k): float(v) for k, v in loss_weights.items()})

    grower_block: dict[str, Any] = {
        "rng_seed": int(rng_seed),
        "params": grower_params,
        "env": {
            "VC_GRID_CACHE_BYTES": str(VC3D_GRID_CACHE_BYTES),
            "OPENBLAS_NUM_THREADS": str(VC3D_OPENBLAS_NUM_THREADS),
        },
    }
    if max_parallel is not None:
        grower_block["max_parallel"] = max(1, int(max_parallel))

    protocol: dict[str, Any] = {
        "study": study_id,
        "standing": standing,
        "appimage": {
            "url": VC3D_APPIMAGE_URL,
            "sha256": VC3D_APPIMAGE_SHA256,
        },
        "grower": grower_block,
        "scrolls": scrolls_block,
        "seeds": {
            "xyz": xyz_map,
            "scroll": scroll_map,
        },
    }
    if gen_map:
        protocol["seeds"]["generations"] = gen_map
    if per_seed_params_map:
        protocol["seeds"]["params"] = per_seed_params_map
    return protocol


def upgrade_growth_protocol(
    protocol: dict[str, Any],
    *,
    weight_preset: str = "balanced",
    loss_weights: dict[str, float] | None = None,
    grid_cache_bytes: int = VC3D_GRID_CACHE_BYTES,
    openblas_num_threads: int = VC3D_OPENBLAS_NUM_THREADS,
    study_suffix: str | None = None,
) -> dict[str, Any]:
    """Return a copy of a growth protocol upgraded to pinned VC3D ``cc0c530`` + recalibrated weights.

    Validates every referenced scroll through :func:`get_eligible_spec` (enforcing prize-volume and
    holdout guards) while preserving all seed coordinates, generations, and per-seed bounding boxes.
    """
    if weight_preset not in VC3D_WEIGHT_PRESETS:
        raise ValueError(
            f"Unknown weight_preset {weight_preset!r}; expected one of {sorted(VC3D_WEIGHT_PRESETS)}."
        )

    upgraded: dict[str, Any] = json.loads(json.dumps(protocol))
    seeds_block = upgraded.get("seeds") or {}
    scroll_map = seeds_block.get("scroll") or {}
    scrolls_block = upgraded.get("scrolls") or {}
    referenced_scrolls = sorted(set(scrolls_block) | set(scroll_map.values()))
    if not referenced_scrolls:
        raise ValueError("Cannot upgrade growth protocol: no scrolls found.")
    for scroll in referenced_scrolls:
        spec = get_eligible_spec(str(scroll))
        # Ensure S3 paths/voxelsize remain locked to the eligible First Letters volume
        scrolls_block[scroll] = {
            "volume": spec.m7_s3_uri,
            "normal_grids": spec.normal_grids_s3_uri,
            "voxelsize": spec.pixel_um,
        }
    upgraded["scrolls"] = scrolls_block

    upgraded["appimage"] = {
        "url": VC3D_APPIMAGE_URL,
        "sha256": VC3D_APPIMAGE_SHA256,
    }
    grower = dict(upgraded.get("grower") or {})
    params = dict(grower.get("params") or {})
    params.update(VC3D_WEIGHT_PRESETS[weight_preset])
    if loss_weights:
        params.update({str(k): float(v) for k, v in loss_weights.items()})
    grower["params"] = params
    env_block = dict(grower.get("env") or {})
    env_block["VC_GRID_CACHE_BYTES"] = str(int(grid_cache_bytes))
    env_block["OPENBLAS_NUM_THREADS"] = str(int(openblas_num_threads))
    grower["env"] = env_block
    upgraded["grower"] = grower

    if study_suffix and upgraded.get("study") and not str(upgraded["study"]).endswith(study_suffix):
        upgraded["study"] = f"{upgraded['study']}{study_suffix}"
    return upgraded


def build_pipeline_job_tarball(
    job_dir: Path,
    patch_root: Path,
    scroll_of_patch: dict[str, str],
    axis_files: dict[str, Path],
    repo_root: Path,
    *,
    shifts: list[int] | None = None,
    min_gate1_diff: float = 0.0,
    min_gate1_ratio: float = 0.0,
    screen_results: dict[str, Any] | None = None,
    tarball_path: Path | None = None,
) -> dict[str, Any]:
    """Pack a self-contained ``jobp.tar.gz`` from repo source + meshes + axis files."""
    job_dir = Path(job_dir)
    if job_dir.exists():
        shutil.rmtree(job_dir)
    (job_dir / "meshes").mkdir(parents=True)

    pipe_src = Path(repo_root) / "scripts" / "colab_pipeline"
    shutil.copyfile(pipe_src / "job_pipeline.py", job_dir / "job_pipeline.py")
    shutil.copytree(
        Path(repo_root) / "src" / "vesuvius_lab",
        job_dir / "repo_src" / "vesuvius_lab",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    patches: list[dict[str, Any]] = []
    for patch in sorted(p for p in Path(patch_root).iterdir() if p.is_dir() and (p / "x.tif").is_file()):
        if patch.name not in scroll_of_patch:
            continue
        scroll = scroll_of_patch[patch.name]
        spec = get_eligible_spec(scroll)
        shutil.copytree(patch, job_dir / "meshes" / patch.name)
        umb_name = f"umbilicus-{scroll}.json"
        if not (job_dir / "meshes" / umb_name).is_file():
            shutil.copyfile(axis_files[scroll], job_dir / "meshes" / umb_name)
        entry: dict[str, Any] = {
            "name": patch.name,
            "scroll": scroll,
            "umbilicus": umb_name,
            "volume": spec.ct_s3_uri,
            "pixel_um": spec.pixel_um,
        }
        if shifts is not None:
            entry["shifts"] = [int(s) for s in shifts]
        if min_gate1_diff > 0.0:
            entry["min_gate1_diff"] = float(min_gate1_diff)
        if min_gate1_ratio > 0.0:
            entry["min_gate1_ratio"] = float(min_gate1_ratio)
        if screen_results is not None:
            info = screen_results.get(patch.name, {})
            s, t = info.get("statistics"), info.get("statistics_margin96")
            if s is None:
                entry["windows"], entry["ranked_at_margin"] = [], 384
            else:
                src, margin = (s, 384) if s["windows_ranked"] else (t, 96)
                entry["windows"] = src["best_windows"][:3] if src["windows_ranked"] else []
                entry["ranked_at_margin"] = margin
        patches.append(entry)

    patches.sort(key=lambda e: (not e.get("windows", [1]), e["name"]))
    (job_dir / "patches.json").write_text(json.dumps(patches, indent=1), encoding="utf-8")

    tarball = Path(tarball_path) if tarball_path is not None else job_dir.parent / "jobp.tar.gz"
    tarball.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball, "w:gz") as tar:
        tar.add(job_dir, arcname="jobp")
    h = hashlib.sha256()
    with tarball.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    return {
        "patches": len(patches),
        "tarball": str(tarball),
        "bytes": tarball.stat().st_size,
        "sha256": digest,
    }


def summarize_pipeline_output(
    out_dir: Path,
    patch_root: Path,
    scroll_of_patch: dict[str, str],
) -> dict[str, Any]:
    """Generate ``summary.json``, ``summary_table.md``, ``gates_summary.json``, and ``gates_table.md``."""
    out_dir = Path(out_dir)
    patch_root = Path(patch_root)
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))

    def _pct(v: Any) -> str:
        return "-" if v is None else f"{100.0 * float(v):.2f}%"

    def _num(v: Any) -> str:
        if v is None:
            return "-"
        return v if isinstance(v, str) else f"{float(v):.2f}"

    lines = [
        (
            "| Patch | Scroll | z range | Area cm^2 | CT support | Brighter | Peak +-2 | "
            "384 px: fwd | rev | ratio | 96 px: fwd | rev | ratio | Screen |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    pooled: dict[str, dict[str, list[int]]] = {}
    rows: dict[str, dict[str, Any]] = {}
    for name in sorted(results):
        info = results[name]
        scroll = scroll_of_patch.get(name, info.get("scroll", ""))
        meta_path = patch_root / name / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        bbox = meta.get("bbox")
        z_range = [round(bbox[0][2]), round(bbox[1][2])] if bbox else [0, 0]
        area_cm2 = round(float(meta.get("area_cm2", 0.0)), 2)
        render = info.get("render") or {}
        support = float(
            info.get("ct_support", render.get("good_px", 0) / max(render.get("geometric_px", 1), 1))
        )
        row: dict[str, Any] = {
            "scroll": scroll,
            "z_range": z_range,
            "area_cm2": area_cm2,
            "ct_support": round(support, 4),
        }
        g = info.get("geometry") or {}
        s, t = info.get("statistics"), info.get("statistics_margin96")
        if not s or not g.get("good_px"):
            row["excluded"] = info.get("excluded", "no measured CT")
            lines.append(
                f"| `{name}` | {scroll} | {z_range[0]}-{z_range[1]} | {area_cm2} | "
                f"{_pct(support)} | - | - | - | - | - | - | - | - | excluded |"
            )
            rows[name] = row
            continue
        row.update(
            {
                "brighter_share": g.get("share_contrast_gt_4"),
                "peak_share": g.get("share_peak_within_2"),
                "384": {
                    k: s[k]
                    for k in ("interior_px", "share_fwd", "share_rev", "ratio", "screen_pass", "windows_ranked")
                },
                "96": {
                    k: t[k]
                    for k in ("interior_px", "share_fwd", "share_rev", "ratio", "screen_pass", "windows_ranked")
                },
            }
        )
        passes = [m for m, st in (("384", s), ("96", t)) if st["screen_pass"]]
        lines.append(
            f"| `{name}` | {scroll} | {z_range[0]}-{z_range[1]} | {area_cm2} | {_pct(support)} | "
            f"{_pct(g.get('share_contrast_gt_4'))} | {_pct(g.get('share_peak_within_2'))} | "
            f"{_pct(s['share_fwd'])} | {_pct(s['share_rev'])} | {_num(s['ratio'])} | "
            f"{_pct(t['share_fwd'])} | {_pct(t['share_rev'])} | {_num(t['ratio'])} | "
            f"{'passes (' + ','.join(passes) + ')' if passes else 'fails'} |"
        )
        for m, st in (("384", s), ("96", t)):
            p = pooled.setdefault(scroll, {}).setdefault(m, [0, 0, 0])
            p[0] += int(st["interior_px"])
            p[1] += int(st["positive_px_fwd"])
            p[2] += int(st["positive_px_rev"])
        rows[name] = row

    pooled_out = {
        sc: {
            m: {
                "interior_px": v[0],
                "share_fwd": round(v[1] / max(v[0], 1), 6),
                "share_rev": round(v[2] / max(v[0], 1), 6),
                "ratio": round(v[1] / max(v[2], 1), 4),
            }
            for m, v in d.items()
        }
        for sc, d in pooled.items()
    }
    for sc, d in pooled_out.items():
        lines.append(
            f"| **pooled, {sc}** | {sc} | | | | | | {_pct(d['384']['share_fwd'])} | "
            f"{_pct(d['384']['share_rev'])} | {_num(d['384']['ratio'])} | "
            f"{_pct(d['96']['share_fwd'])} | {_pct(d['96']['share_rev'])} | {_num(d['96']['ratio'])} | |"
        )
    summary_payload = {"patches": rows, "pooled": pooled_out}
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=1), encoding="utf-8")
    (out_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    g1_dir, g2_dir = out_dir / "gate1", out_dir / "gate2"
    g1 = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(g1_dir.glob("*.json"))} if g1_dir.is_dir() else {}
    g2 = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(g2_dir.glob("*.json"))} if g2_dir.is_dir() else {}
    glines = [
        "| Window | Scroll | Margin | Screen fwd/rev | G1 shift | G1 peak | G1 rev max | Gate 1 | Argus fwd | Argus rev | Argus ratio | Gate 2 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    gsummary: dict[str, Any] = {"windows": len(g1), "gate1_pass": 0, "gate2_pass": 0, "rows": []}
    for label, r in sorted(g1.items(), key=lambda kv: -kv[1].get("difference", 0)):
        m = int(r["ranked_at_margin"])
        v = r["gate1"][str(m)]
        passed1 = bool(v.get("pass"))
        gsummary["gate1_pass"] += int(passed1)
        a = g2.get(label)
        passed2 = bool(a and a.get("pass"))
        gsummary["gate2_pass"] += int(passed2)
        glines.append(
            f"| `{label}` | {r.get('scroll', '')} | {m} | {_pct(r.get('share_fwd'))}/{_pct(r.get('share_rev'))} | "
            f"{v.get('forward_peak_shift', '-')} | {_pct(v.get('forward_peak_share'))} | {_pct(v.get('reversed_max_share'))} | "
            f"{'passes' if passed1 else 'fails'} | {_pct(a['share_fwd']) if a else '-'} | "
            f"{_pct(a['share_rev']) if a else '-'} | {_num(a['ratio']) if a else '-'} | "
            f"{'**passes**' if passed2 else ('fails' if a else '-')} |"
        )
        gsummary["rows"].append({"label": label, "margin": m, "gate1": v, "gate2": a})
    (out_dir / "gates_summary.json").write_text(json.dumps(gsummary, indent=1), encoding="utf-8")
    (out_dir / "gates_table.md").write_text("\n".join(glines) + "\n", encoding="utf-8")
    return {"summary": summary_payload, "gates": gsummary}


def campaign_status(data_root: Path) -> dict[str, Any]:
    """Summarize grow-and-read progress across all 17 First Letters eligible scrolls."""
    outputs = Path(data_root) / "outputs"
    per_scroll: dict[str, dict[str, Any]] = {
        scroll: {
            "scroll": scroll,
            "volume_id": spec.volume_id,
            "pixel_um": spec.pixel_um,
            "has_umbilicus": spec.umbilicus_file is not None,
            "batches": [],
            "patches_read": 0,
            "area_cm2_read": 0.0,
            "gate1_pass": 0,
            "gate2_pass": 0,
            "best_whole_ratio_384": None,
            "status": "UNTOUCHED",
        }
        for scroll, spec in sorted(ELIGIBLE_VOLUME_SPECS.items())
    }

    if outputs.is_dir():
        for folder in sorted(outputs.iterdir()):
            if not folder.is_dir():
                continue
            name = folder.name
            if not name.startswith(
                ("eligible-growth-", "pherc1203-grown-cpu-read-", "lead-expansion-")
            ):
                continue
            # Scan shallow summary/gates files inside known batch layouts.
            candidates = [
                folder,
                folder / "pipeline" / "out",
                folder / "read",
                *[p / "out" for p in folder.glob("pipeline_*") if p.is_dir()],
            ]
            seen_files: set[Path] = set()
            for sub in candidates:
                if not sub.is_dir():
                    continue
                sum_path = sub / "summary.json"
                if sum_path.is_file() and sum_path not in seen_files:
                    seen_files.add(sum_path)
                    try:
                        data = json.loads(sum_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    for patch in (data.get("patches") or {}).values():
                        sc = patch.get("scroll")
                        if sc not in per_scroll:
                            continue
                        row = per_scroll[sc]
                        if name not in row["batches"]:
                            row["batches"].append(name)
                        if not patch.get("excluded"):
                            row["patches_read"] += 1
                            row["area_cm2_read"] = round(
                                row["area_cm2_read"] + float(patch.get("area_cm2") or 0.0), 2
                            )
                            r384 = (patch.get("384") or {}).get("ratio")
                            if isinstance(r384, (int, float)):
                                cur = row["best_whole_ratio_384"]
                                row["best_whole_ratio_384"] = (
                                    round(float(r384), 3) if cur is None else max(cur, round(float(r384), 3))
                                )
                gates_path = sub / "gates_summary.json"
                if gates_path.is_file() and gates_path not in seen_files:
                    seen_files.add(gates_path)
                    try:
                        gdata = json.loads(gates_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    for grow in gdata.get("rows") or []:
                        label = str(grow.get("label") or "")
                        sc = None
                        for s_key in per_scroll:
                            if label.startswith(s_key):
                                sc = s_key
                                break
                        if sc is None and "pherc1203" in name.lower():
                            sc = "PHerc1203"
                        if sc is None:
                            continue
                        if (grow.get("gate1") or {}).get("pass"):
                            per_scroll[sc]["gate1_pass"] += 1
                        if (grow.get("gate2") or {}).get("pass"):
                            per_scroll[sc]["gate2_pass"] += 1

    # Also account for the 22 organizer PHerc1203 meshes + 9 Gate-2 passes from gates_table.md.
    org_1203_gates = outputs / "pherc1203-grown-cpu-read-20261126" / "gates_table.md"
    if org_1203_gates.is_file() and per_scroll["PHerc1203"]["gate2_pass"] == 0:
        text = org_1203_gates.read_text(encoding="utf-8")
        per_scroll["PHerc1203"]["gate2_pass"] += text.count("**passes**")
        if "pherc1203-grown-cpu-read-20261126" not in per_scroll["PHerc1203"]["batches"]:
            per_scroll["PHerc1203"]["batches"].insert(0, "pherc1203-grown-cpu-read-20261126")
            per_scroll["PHerc1203"]["patches_read"] += 22
            per_scroll["PHerc1203"]["area_cm2_read"] = round(
                per_scroll["PHerc1203"]["area_cm2_read"] + 123.0, 2
            )

    for row in per_scroll.values():
        if row["gate2_pass"] > 0:
            row["status"] = "GATE3_QUEUE"
        elif row["patches_read"] > 0:
            row["status"] = "SEARCHED_NULL"
        else:
            row["status"] = "UNTOUCHED"

    touched = sum(1 for r in per_scroll.values() if r["status"] != "UNTOUCHED")
    untouched = [s for s, r in per_scroll.items() if r["status"] == "UNTOUCHED"]
    total_g2 = sum(r["gate2_pass"] for r in per_scroll.values())
    return {
        "eligible_scrolls": len(per_scroll),
        "touched_scrolls": touched,
        "untouched_scrolls": untouched,
        "total_gate2_queued_windows": total_g2,
        "scrolls": per_scroll,
    }
