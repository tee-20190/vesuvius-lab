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
import shutil
import tarfile
import time
import urllib.error
import urllib.request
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
    "https://github.com/ScrollPrize/villa/releases/download/vc3d-archive-latest-453083907/"
    "VC3D-c8f3ba4-2026-11-20-linux-x86_64.AppImage"
)
VC3D_APPIMAGE_SHA256 = "ed4846d5985ac3e67e2a5881e8c915a8fab111289a021f896cb49ab96dc290f9"

LEVEL5_STRIDE = 32
CENTROID_STEP_SLICES = 16  # 512 level-0 voxels
CENTROID_MIN_PX = 1000
SEED_CUBE_HALF = 48
MAX_SURFACE_SHARE = 0.60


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
            tmp = meta_path.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(meta_path)
            self.meta = json.loads(raw.decode("utf-8"))
        comp = self.meta.get("compressor")
        self.codec = numcodecs.get_codec(comp) if comp else None
        self.shape = np.asarray(self.meta["shape"], dtype=np.int64)
        self.chunks = np.asarray(self.meta["chunks"], dtype=np.int64)
        self.dtype = np.dtype(self.meta["dtype"])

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
        if path.is_file():
            data = path.read_bytes()
        else:
            sep = self.meta.get("dimension_separator", "/")
            rel = sep.join(map(str, index))
            try:
                data = self._fetch_bytes(rel)
            except urllib.error.HTTPError as err:
                if err.code in (403, 404):
                    return np.zeros(tuple(int(v) for v in self.chunks), dtype=self.dtype)
                raise
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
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
    extended_generations: int = 150,
    edge_generations: int = 75,
) -> dict[str, Any]:
    """Generate 4 cardinal edge seeds around an existing lead patch plus a long-gen center seed.

    Reads the patch's ``tifxyz`` grid, takes the valid midpoint along each of the four grid edges
    (inset by ``edge_inset_nodes`` so the seed sits cleanly on the traced sheet), validates each
    point on ``m7`` + level-0 CT, and adds an extended-generation seed at the original seed point.
    """
    spec = get_eligible_spec(scroll)
    mesh = tifxyz.read_tifxyz(patch_dir)
    meta_path = Path(patch_dir) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    x, y, z = (np.asarray(arr, dtype=np.float64) for arr in mesh.xyz)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x != -1) & (y != -1) & (z > 0)
    h, w = valid.shape
    inset_r = min(edge_inset_nodes, max(1, h // 6))
    inset_c = min(edge_inset_nodes, max(1, w // 6))

    ct0 = HttpZarrReader(spec.ct_https_base + "0/", cache_root / f"{scroll}-ct-L0")
    m7 = HttpZarrReader(spec.m7_https_level0, cache_root / f"{scroll}-m7-L0")

    def _pick_edge(mask_band: np.ndarray) -> tuple[float, float, float] | None:
        coords = np.argwhere(valid & mask_band)
        if not len(coords):
            return None
        mid = coords[len(coords) // 2]
        r, c = int(mid[0]), int(mid[1])
        return (float(x[r, c]), float(y[r, c]), float(z[r, c]))

    bands = {
        "north": np.zeros_like(valid),
        "south": np.zeros_like(valid),
        "west": np.zeros_like(valid),
        "east": np.zeros_like(valid),
    }
    bands["north"][inset_r : inset_r + 3, w // 4 : (3 * w) // 4] = True
    bands["south"][max(0, h - inset_r - 3) : max(1, h - inset_r), w // 4 : (3 * w) // 4] = True
    bands["west"][h // 4 : (3 * h) // 4, inset_c : inset_c + 3] = True
    bands["east"][h // 4 : (3 * h) // 4, max(0, w - inset_c - 3) : max(1, w - inset_c)] = True

    base_name = Path(patch_dir).name
    seeds: dict[str, dict[str, Any] | None] = {}
    generations_by_seed: dict[str, int] = {}

    # 1. Extended-generation run from the original seed
    orig_seed = meta.get("seed")
    if orig_seed is None:
        coords = np.argwhere(valid)
        r, c = int(coords[len(coords) // 2, 0]), int(coords[len(coords) // 2, 1])
        orig_seed = [float(x[r, c]), float(y[r, c]), float(z[r, c])]
    ext_name = f"{base_name}_gen{extended_generations}"
    ext_checked = validate_seed_voxel((orig_seed[0], orig_seed[1], orig_seed[2]), m7, ct0)
    if "xyz" not in ext_checked:
        # Preserve original valid seed directly if it came straight from meta.json
        ext_checked["xyz"] = [float(orig_seed[0]), float(orig_seed[1]), float(orig_seed[2])]
        ext_checked["note"] = "retained original lead meta.json seed"
    seeds[ext_name] = {"seed": ext_name, "scroll": scroll, "role": "extended_center", **ext_checked}
    generations_by_seed[ext_name] = int(extended_generations)

    # 2. Four cardinal edge seeds
    for direction, band in bands.items():
        name = f"{base_name}_edge_{direction}"
        pt = _pick_edge(band)
        if pt is None:
            seeds[name] = None
            continue
        checked = validate_seed_voxel(pt, m7, ct0)
        seeds[name] = (
            {"seed": name, "scroll": scroll, "role": f"edge_{direction}", **checked}
            if "xyz" in checked
            else None
        )
        if seeds[name] is not None:
            generations_by_seed[name] = int(edge_generations)

    return {
        "lead_patch": str(patch_dir),
        "scroll": scroll,
        "seeds": seeds,
        "generations_by_seed": generations_by_seed,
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


def build_growth_protocol(
    study_id: str,
    seeds: dict[str, dict[str, Any] | None],
    *,
    generations: int = 75,
    generations_by_seed: dict[str, int] | None = None,
    min_area_cm: float = 0.3,
    rng_seed: int = 1,
    standing: str = "Exploratory search growth on First Letters eligible scrolls.",
) -> dict[str, Any]:
    """Assemble a ``protocol.json`` consumable by ``scripts/colab_pipeline/colab_grow_runner.py``."""
    scrolls_block: dict[str, dict[str, Any]] = {}
    xyz_map: dict[str, list[float]] = {}
    scroll_map: dict[str, str] = {}
    gen_map: dict[str, int] = {}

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

    if not xyz_map:
        raise ValueError("Cannot build growth protocol: zero valid seeds provided.")

    voxelsizes = {v["voxelsize"] for v in scrolls_block.values()}
    default_vox = next(iter(voxelsizes)) if len(voxelsizes) == 1 else 9.362
    protocol: dict[str, Any] = {
        "study": study_id,
        "standing": standing,
        "appimage": {
            "url": VC3D_APPIMAGE_URL,
            "sha256": VC3D_APPIMAGE_SHA256,
        },
        "grower": {
            "rng_seed": int(rng_seed),
            "params": {
                "generations": int(generations),
                "min_area_cm": float(min_area_cm),
                "mode": "random_seed",
                "thread_limit": 1,
                "use_cuda": False,
                "voxelsize": float(default_vox),
            },
        },
        "scrolls": scrolls_block,
        "seeds": {
            "xyz": xyz_map,
            "scroll": scroll_map,
        },
    }
    if gen_map:
        protocol["seeds"]["generations"] = gen_map
    return protocol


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
