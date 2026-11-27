"""Parity-verified flat ink inference, surface rendering, screening, and Gate 1/2 engine.

Matches ``ScrollPrize/villa@b29f310`` flat inference step for step (verified ``r = 0.999985`` on
the awarded PHerc0846B surface, 100% of 20.8M pixels within 2 grey levels):
- ``villa_valid_mask`` reproduces villa's 1-node central-difference normal footprint.
- ``normalize_robust`` / ``normalize_robust_torch`` reproduce 1/99 percentile clip + median/MAD.
- ``flat_read`` runs the exact 384-px / 50%-overlap Hann-blended schedule on CPU or CUDA GPU.
- ``torch`` is lazily imported only inside PyTorch-backed functions, keeping pure-NumPy tests
  and CLI commands fast and dependency-light.
- ``cached_cpu_torch_pythonpath`` locates the unpacked CPU PyTorch wheel cache on ``D:`` for
  subprocess execution without installing anything on ``C:`` or using ``sys.path.insert`` hacks.
"""

from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from . import ct_sampling as cs
from . import reader_pack, storage, stress_bench, tifxyz

S3_ANON = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}
OVERLAP = 0.5
DEFAULT_THRESHOLD = 0.5
PRIMARY_MARGIN_PX = 384
SECONDARY_MARGIN_PX = 96
WINDOW_MM = 20.0
LATTICE_PX = 512
MIN_INTERIOR_SHARE = 0.25
SCREEN_RATIO = 2.0
GATE2_RATIO = 2.0
READ_MARGIN_PX = 384
BAND_ROWS = 512

READER_V3_SHA256 = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
READER_V3_URL = (
    "https://huggingface.co/domenicor046/reader-v3/resolve/"
    "39f626e595304c35c6ef574ffc0b6cc1e0ed44cb/reader-v3.pth"
)
READER_V3_RELPATH = Path(
    "checkpoints/domenicor046--reader-v3/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth"
)

ARGUS_V3_IK_CLEAN_SHA256 = "6d1d0ebe25a4aabad7f434adb5cdc732fd1b1673c763e07a6969229e83617c60"
ARGUS_V3_IK_CLEAN_URL = (
    "https://huggingface.co/l1t-w1n/argus-v3-ik-clean/resolve/"
    "0fd2167bf2bf4aa7d0ed9951eb474df00f90988c/argus-v3-surface-ft_ik_clean_step12000.pth"
)
ARGUS_V3_IK_CLEAN_RELPATH = Path(
    "checkpoints/l1t-w1n--argus-v3-ik-clean/"
    "0fd2167bf2bf4aa7d0ed9951eb474df00f90988c/argus-v3-surface-ft_ik_clean_step12000.pth"
)

CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "reader_v3": {
        "sha256": READER_V3_SHA256,
        "url": READER_V3_URL,
        "relpath": READER_V3_RELPATH,
    },
    "argus_v3_ik_clean": {
        "sha256": ARGUS_V3_IK_CLEAN_SHA256,
        "url": ARGUS_V3_IK_CLEAN_URL,
        "relpath": ARGUS_V3_IK_CLEAN_RELPATH,
    },
}

WEIGHT_CONTAINERS = ("ema_model", "state_dict", "model_state_dict", "model")
ENCODER = "network.shared_encoder"
DECODER = "network.shared_decoder"

_CPU_TORCH_PACKAGES = (
    "torch",
    "sympy",
    "mpmath",
    "networkx",
    "jinja2",
    "markupsafe",
    "filelock",
    "setuptools",
)


# ------------------------------------------------------------------------------------------
# Cached CPU PyTorch discovery (D: cache, zero C: installation, zero sys.path.insert)
# ------------------------------------------------------------------------------------------


def find_cached_cpu_torch_paths(data_root: Path | None = None) -> list[Path]:
    """Locate unpacked CPU PyTorch + dependency directories in ``D:\\vesuvius_data\\cache\\uv_cpu_audit``."""
    env_override = os.environ.get("VESUVIUS_CPU_TORCH_CACHE")
    if env_override:
        archive_root = Path(env_override)
    else:
        root = Path(data_root) if data_root is not None else storage.load_storage_config().data_root
        archive_root = root / "cache" / "uv_cpu_audit" / "archive-v0"
    if not archive_root.is_dir():
        return []
    found: dict[str, Path] = {}
    for entry in sorted(archive_root.iterdir()):
        if not entry.is_dir():
            continue
        for pkg in _CPU_TORCH_PACKAGES:
            if pkg in found:
                continue
            if (entry / pkg / "__init__.py").is_file() or (entry / f"{pkg}.py").is_file():
                found[pkg] = entry
    if "torch" not in found:
        return []
    ordered = [found[pkg] for pkg in _CPU_TORCH_PACKAGES if pkg in found]
    # Preserve deterministic order and deduplicate paths
    unique: list[Path] = []
    for p in ordered:
        if p not in unique:
            unique.append(p)
    return unique


def cached_cpu_torch_pythonpath(
    *,
    data_root: Path | None = None,
    include_existing: bool = True,
    extra_paths: list[Path] | None = None,
) -> str:
    """Build a ``PYTHONPATH`` string exposing the cached CPU PyTorch on ``D:``."""
    parts: list[str] = [str(p) for p in find_cached_cpu_torch_paths(data_root)]
    if extra_paths:
        parts.extend(str(p) for p in extra_paths)
    if include_existing and os.environ.get("PYTHONPATH"):
        parts.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(parts)


def torch_subprocess_env(
    *,
    data_root: Path | None = None,
    extra_paths: list[Path] | None = None,
    omp_threads: int | None = None,
) -> dict[str, str]:
    """Return an ``os.environ`` copy wired with ``PYTHONPATH`` for local CPU PyTorch execution."""
    env = dict(os.environ)
    py_path = cached_cpu_torch_pythonpath(data_root=data_root, extra_paths=extra_paths)
    if py_path:
        env["PYTHONPATH"] = py_path
    if omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(int(omp_threads))
        env["MKL_NUM_THREADS"] = str(int(omp_threads))
    return env


# ------------------------------------------------------------------------------------------
# Villa b29f310 exact geometry mask & robust normalization (pure NumPy)
# ------------------------------------------------------------------------------------------


def villa_node_valid(mesh: tifxyz.Tifxyz) -> np.ndarray:
    """Node validity matching ``vesuvius.tifxyz_label_transfer.core.Surface``."""
    x, y, z = (np.asarray(p, dtype=np.float64) for p in mesh.xyz)
    return np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x != -1) & (y != -1) & (z > 0)


def _corners(position: np.ndarray, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    low = np.clip(np.floor(position).astype(np.int64), 0, nodes - 1)
    return low, np.minimum(low + 1, nodes - 1)


def _quad(valid: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    height, width = valid.shape
    r0, r1 = _corners(rows, height)
    c0, c1 = _corners(cols, width)
    top, bottom = valid[r0], valid[r1]
    return top[:, c0] & top[:, c1] & bottom[:, c0] & bottom[:, c1]


def villa_valid_mask(mesh: tifxyz.Tifxyz, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Exact ``villa@b29f310`` rendered pixel validity mask (position + 4-neighbor normal quads)."""
    valid = villa_node_valid(mesh)
    height, width = valid.shape
    stride = round(float(mesh.stride))
    out_h, out_w = shape or (height * stride, width * stride)
    rows = (np.arange(out_h, dtype=np.float64) + 0.5) * height / out_h
    cols = (np.arange(out_w, dtype=np.float64) + 0.5) * width / out_w
    mask = _quad(valid, rows, cols)
    normal_rows = np.clip(rows, 1.0, max(float(height - 3), 1.0))
    normal_cols = np.clip(cols, 1.0, max(float(width - 3), 1.0))
    for d_row, d_col in ((0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0)):
        mask &= _quad(valid, normal_rows + d_row, normal_cols + d_col)
    return mask


def normalize_robust(
    image: np.ndarray,
    *,
    percentile_lower: float = 1.0,
    percentile_upper: float = 99.0,
    clip_values: bool = True,
) -> np.ndarray:
    """Exact ``villa@b29f310`` robust normalization: 1/99 percentile clip + ``(x - med) / (1.4826 * MAD)``."""
    arr = np.asarray(image).astype(np.float32, copy=True)
    valid = arr.reshape(-1)
    if valid.size == 0:
        return arr
    std_preclip = float(np.std(valid))
    min_preclip = float(np.min(valid))
    max_preclip = float(np.max(valid))
    lower_val = upper_val = None
    if clip_values:
        lower_val = float(np.percentile(valid, percentile_lower))
        upper_val = float(np.percentile(valid, percentile_upper))
        np.clip(arr, lower_val, upper_val, out=arr)
        valid = arr.reshape(-1)
    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median)))
    scaled_mad = 1.4826 * mad
    if not np.isfinite(scaled_mad) or scaled_mad < 1e-6:
        span = (upper_val - lower_val) if (lower_val is not None and upper_val is not None) else (max_preclip - min_preclip)
        candidates = [
            c for c in (abs(std_preclip), abs(span) / 2.0) if np.isfinite(c) and c >= 1e-6
        ]
        scaled_mad = candidates[0] if candidates else 1.0
    arr -= median
    arr /= scaled_mad
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def hann_window_2d(patch: int) -> np.ndarray:
    """Floored 2D non-periodic Hann importance map matching ``villa@b29f310``."""
    if patch <= 1:
        return np.ones((max(patch, 1), max(patch, 1)), dtype=np.float32)
    n = np.arange(patch, dtype=np.float64)
    w1d = (0.5 * (1.0 - np.cos(2.0 * np.pi * n / (patch - 1)))).astype(np.float32)
    w = np.outer(w1d, w1d)
    w /= max(float(w.max()), float(np.finfo(np.float32).eps))
    return np.clip(w, 0.001, None).astype(np.float32)


def sliding_positions_1d(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    out = list(range(0, length - patch + 1, max(1, stride)))
    if out[-1] != length - patch:
        out.append(length - patch)
    return out


def select_layer_indices(depth: int, model_depth: int, direction: str) -> np.ndarray:
    idx = np.arange(depth, dtype=np.int64)
    if idx.size > model_depth:
        start = idx.size // 2 - model_depth // 2
        idx = idx[start : start + model_depth]
    if direction == "reverse":
        idx = idx[::-1]
    elif direction != "forward":
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    return idx


# ------------------------------------------------------------------------------------------
# Surface rendering & CT papyrus support checks (pure NumPy + tifxyz + ct_sampling)
# ------------------------------------------------------------------------------------------


def axis_from_control_points(points: list[dict[str, Any]]):
    pts = sorted(points, key=lambda p: p["z"])
    zs = np.array([p["z"] for p in pts], dtype=float)
    xs = np.array([p["x"] for p in pts], dtype=float)
    ys = np.array([p["y"] for p in pts], dtype=float)
    return lambda z: (np.interp(z, zs, xs), np.interp(z, zs, ys))


def normal_sign(mesh: tifxyz.Tifxyz, axis) -> int:
    """Return ``+1`` or ``-1`` so the majority of surface normals point toward the scroll axis."""
    stride = round(mesh.stride)
    rows, cols = (mesh.grid_shape[0] - 1) * stride, (mesh.grid_shape[1] - 1) * stride
    patch = tifxyz.pixel_surface(
        mesh, (0, rows), (0, cols),
        normal_convention="row_cross_col",
        pixel_convention="center",
        step=stride,
    )
    if not patch.valid.any():
        return 1
    p = patch.points[:, patch.valid].astype(np.float64)
    n = patch.normals[:, patch.valid].astype(np.float64)
    ax, ay = axis(p[2])
    towards = ((ax - p[0]) * n[0] + (ay - p[1]) * n[1]) > 0
    return 1 if float(towards.mean()) >= 0.5 else -1


def render_surface_stack(
    mesh: tifxyz.Tifxyz,
    volume: Any,
    axis,
    *,
    offsets: list[int] | None = None,
    band_rows: int = BAND_ROWS,
    tile: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Render an in-memory ``uint8 [Z, H, W]`` CT stack along ``offsets`` with geometric & CT masks."""
    off = list(range(-12, 13)) if offsets is None else [int(v) for v in offsets]
    stride = round(mesh.stride)
    height, width = mesh.grid_shape[0] * stride, mesh.grid_shape[1] * stride
    inside_r, inside_c = (mesh.grid_shape[0] - 1) * stride, (mesh.grid_shape[1] - 1) * stride
    sign = normal_sign(mesh, axis)
    stack = np.zeros((len(off), height, width), dtype=np.uint8)
    geometric = np.zeros((height, width), dtype=bool)
    good = np.zeros((height, width), dtype=bool)
    for r0 in range(0, inside_r, band_rows):
        r1 = min(r0 + band_rows, inside_r)
        patch = tifxyz.pixel_surface(
            mesh, (r0, r1), (0, inside_c),
            normal_convention="row_cross_col",
            pixel_convention="center",
            normal_sign=sign,
        )
        if not patch.valid.any():
            continue
        layers, measured = cs.sample_layers(
            volume, patch.points, patch.normals, patch.valid, off, tile=tile, with_support=True
        )
        stack[:, r0:r1, :inside_c] = layers
        geometric[r0:r1, :inside_c] = patch.valid
        good[r0:r1, :inside_c] = patch.valid & measured.all(axis=0)
    return stack, geometric, good, sign


def measure_ct_papyrus_support(
    stack: np.ndarray,
    good: np.ndarray,
    *,
    offsets: list[int] | None = None,
    pixel_um: float = 9.362,
    max_samples: int = 400_000,
) -> dict[str, Any]:
    """Measure surface-vs-off-surface CT contrast and 3-layer smoothed peak localization."""
    off = list(range(-12, 13)) if offsets is None else [int(v) for v in offsets]
    n = int(good.sum())
    if not n:
        return {"good_px": 0, "good_cm2": 0.0}
    rows, cols = np.nonzero(good)
    pick = np.linspace(0, n - 1, min(n, max_samples)).astype(int)
    r, c = rows[pick], cols[pick]
    layers = np.stack([stack[k][r, c].astype(np.float32) for k in range(len(off))])
    near_idx = [off.index(o) for o in (-1, 0, 1) if o in off]
    far_idx = [off.index(o) for o in (-12, -11, -10, 10, 11, 12) if o in off]
    near = layers[near_idx].mean(axis=0)
    far = layers[far_idx].mean(axis=0) if far_idx else np.zeros_like(near)
    win_offs = [o for o in range(-9, 10) if o in off]
    win_idx = [off.index(o) for o in win_offs]
    window = layers[win_idx]
    smooth = (window[:-2] + window[1:-1] + window[2:]) / 3.0
    centre_offs = np.array(win_offs[1:-1], dtype=np.int32)
    peak = centre_offs[np.argmax(smooth, axis=0)]
    return {
        "good_px": n,
        "good_cm2": round(n * (pixel_um * 1e-4) ** 2, 3),
        "sampled_px": len(pick),
        "share_contrast_gt_4": round(float(((near - far) > 4.0).mean()), 4),
        "share_peak_within_2": round(float((np.abs(peak) <= 2).mean()), 4),
        "mean_profile": {str(o): round(float(layers[k].mean()), 2) for k, o in enumerate(off)},
    }


# ------------------------------------------------------------------------------------------
# Screening statistics & Gate 1 / Gate 2 rules (pure NumPy)
# ------------------------------------------------------------------------------------------


def window_sums(mask: np.ndarray, panel: int, lattice: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = mask.shape
    rows = np.arange(0, max(height - panel, -1) + 1, lattice)
    cols = np.arange(0, max(width - panel, -1) + 1, lattice)
    if rows.size == 0 or cols.size == 0:
        return np.zeros((0, 0), np.int64), rows, cols
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    integral[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)
    top, left = rows[:, None], cols[None, :]
    sums = (
        integral[top + panel, left + panel]
        - integral[top, left + panel]
        - integral[top + panel, left]
        + integral[top, left]
    )
    return sums, rows, cols


def mesh_statistics(
    mesh: tifxyz.Tifxyz,
    forward: np.ndarray,
    reversed_: np.ndarray,
    good: np.ndarray,
    *,
    margin: int = PRIMARY_MARGIN_PX,
    pixel_um: float = 9.362,
    window_px: int | None = None,
    lattice_px: int = LATTICE_PX,
    threshold: float = DEFAULT_THRESHOLD,
    screen_ratio: float = SCREEN_RATIO,
    min_interior_share: float = MIN_INTERIOR_SHARE,
) -> dict[str, Any]:
    """Compute whole-patch interior fwd/rev shares, ratio, and ranked 2x2 cm windows."""
    surface = reader_pack.surface_pixels(mesh)
    if surface.shape != forward.shape:
        raise ValueError(f"surface {surface.shape} vs map {forward.shape}")
    win = round(WINDOW_MM * 1000.0 / pixel_um) if window_px is None else int(window_px)
    inner = stress_bench.interior(surface, margin)
    n = int(inner.sum())
    pos_f = (forward >= threshold) & inner
    pos_r = (reversed_ >= threshold) & inner
    cf, cr = int(pos_f.sum()), int(pos_r.sum())
    share_f = round(cf / n, 6) if n else None
    share_r = round(cr / n, 6) if n else None
    ratio: float | str | None = None if not n else (round(cf / cr, 4) if cr else ("inf" if cf else None))
    out: dict[str, Any] = {
        "margin_px": int(margin),
        "surface_px": int(surface.sum()),
        "surface_cm2": round(int(surface.sum()) * (pixel_um * 1e-4) ** 2, 3),
        "interior_px": n,
        "interior_cm2": round(n * (pixel_um * 1e-4) ** 2, 3),
        "interior_px_without_ct_at_every_layer": int((inner & ~good).sum()),
        "positive_px_fwd": cf,
        "positive_px_rev": cr,
        "share_fwd": share_f,
        "share_rev": share_r,
        "ratio": ratio,
        "screen_pass": bool(n) and (cr == 0 and cf > 0 or (cr > 0 and cf / cr >= screen_ratio)),
        "mean_probability_fwd": round(float(forward[inner].mean()), 6) if n else None,
        "mean_probability_rev": round(float(reversed_[inner].mean()), 6) if n else None,
    }
    sums, rows, cols = window_sums(inner, win, lattice_px)
    windows: list[dict[str, Any]] = []
    if sums.size:
        sf, _, _ = window_sums(pos_f, win, lattice_px)
        sr, _, _ = window_sums(pos_r, win, lattice_px)
        floor = min_interior_share * win * win
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                k = int(sums[i, j])
                if k < floor:
                    continue
                f, b = int(sf[i, j]) / k, int(sr[i, j]) / k
                windows.append(
                    {
                        "row": int(r),
                        "col": int(c),
                        "interior_px": k,
                        "share_fwd": round(f, 6),
                        "share_rev": round(b, 6),
                        "difference": round(f - b, 6),
                    }
                )
    windows.sort(key=lambda w: (-w["difference"], w["row"], w["col"]))
    out["windows_ranked"] = len(windows)
    out["window_px"] = win
    out["window_lattice_px"] = lattice_px
    out["window_min_interior_share"] = min_interior_share
    out["best_windows"] = windows[:10]
    return out


def evaluate_gate1(
    sweep_rows: list[dict[str, Any]],
    margin: int,
    *,
    max_abs_peak_shift: int = 2,
) -> dict[str, Any]:
    """Gate 1: forward depth-sweep peak lies within ``+-max_abs_peak_shift`` and beats max reversed."""
    fwd = [row.get(f"share_fwd_{margin}") for row in sweep_rows]
    rev = [row.get(f"share_rev_{margin}") for row in sweep_rows]
    if not sweep_rows or any(v is None for v in fwd + rev):
        return {"evaluable": False, "pass": False}
    best = int(np.argmax(fwd))
    peak_shift = int(sweep_rows[best]["shift"])
    peak_fwd = float(fwd[best])
    max_rev = float(max(rev))
    return {
        "evaluable": True,
        "forward_peak_shift": peak_shift,
        "forward_peak_share": peak_fwd,
        "reversed_max_share": max_rev,
        "pass": abs(peak_shift) <= max_abs_peak_shift and max_rev < peak_fwd,
    }


def evaluate_gate2(
    share_fwd: float | None,
    share_rev: float | None,
    *,
    min_ratio: float = GATE2_RATIO,
) -> dict[str, Any]:
    """Gate 2: independent verifier forward share >= ``min_ratio`` * reversed share."""
    if share_fwd is None or share_rev is None:
        return {"share_fwd": share_fwd, "share_rev": share_rev, "ratio": None, "pass": False}
    ratio: float | str | None = (
        share_fwd / share_rev if share_rev > 0 else ("inf" if share_fwd > 0 else None)
    )
    passed = bool(share_fwd > 0) and (share_rev == 0 or share_fwd / share_rev >= min_ratio)
    return {"share_fwd": share_fwd, "share_rev": share_rev, "ratio": ratio, "pass": passed}


# ------------------------------------------------------------------------------------------
# Self-contained Local3DStem2DUNet builder & flat_read (lazy torch import)
# ------------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def resolve_checkpoint(
    name: str,
    *,
    data_root: Path | None = None,
    download_dir: Path | None = None,
    allow_download: bool = False,
) -> tuple[Path, str]:
    """Locate a pinned checkpoint on ``D:`` (or download to ``download_dir`` if permitted)."""
    if name not in CHECKPOINT_SPECS:
        raise ValueError(f"Unknown checkpoint {name!r}; expected one of {sorted(CHECKPOINT_SPECS)}")
    spec = CHECKPOINT_SPECS[name]
    local_candidate: Path | None = None
    if data_root is not None:
        local_candidate = Path(data_root) / spec["relpath"]
    else:
        try:
            local_candidate = storage.load_storage_config().data_root / spec["relpath"]
        except FileNotFoundError:
            local_candidate = None
    if local_candidate is not None and local_candidate.is_file():
        return local_candidate, spec["sha256"]
    if download_dir is not None:
        dest = Path(download_dir) / f"{name}.pth"
        if dest.is_file():
            return dest, spec["sha256"]
        if allow_download:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(spec["url"], tmp)
            tmp.replace(dest)
            return dest, spec["sha256"]
    raise FileNotFoundError(
        f"Checkpoint {name!r} not found at {local_candidate}; pass download_dir + allow_download=True"
    )


def _clean_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    if state and all(str(k).startswith("module.") for k in state):
        return {str(k)[len("module.") :]: v for k, v in state.items()}
    return dict(state)


def _select_inference_weights(payload: Any) -> tuple[str, dict[str, Any]]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("checkpoint must be a non-empty mapping")
    for name in WEIGHT_CONTAINERS:
        if isinstance(payload.get(name), dict) and payload[name]:
            return name, payload[name]
    if all(hasattr(v, "shape") for v in payload.values()):
        return "<root>", payload
    raise ValueError(f"checkpoint has no model state; expected one of {WEIGHT_CONTAINERS}")


def _canonical_alias_target(key: str) -> str | None:
    candidate = str(key)
    changed = False
    if candidate.startswith(f"{DECODER}.encoder."):
        candidate = candidate.replace(f"{DECODER}.encoder.", f"{ENCODER}.", 1)
        changed = True
    if ".all_modules.0." in candidate:
        candidate = candidate.replace(".all_modules.0.", ".conv.", 1)
        changed = True
    elif ".all_modules.1." in candidate:
        candidate = candidate.replace(".all_modules.1.", ".norm.", 1)
        changed = True
    return candidate if changed else None


def _indices(state: dict[str, Any], prefix: str) -> list[int]:
    found = {int(k[len(prefix) :].split(".", 1)[0]) for k in state if k.startswith(prefix)}
    if found != set(range(len(found))):
        raise ValueError(f"checkpoint keys under {prefix!r} are not dense 0..n-1")
    return sorted(found)


def _build_ink_model(state: dict[str, Any], input_depth: int):
    import torch
    from torch import nn

    stages = _indices(state, f"{ENCODER}.stages.")
    features = [int(state[f"{ENCODER}.stages.{i}.blocks.0.conv1.conv.weight"].shape[0]) for i in stages]
    blocks = [len(_indices(state, f"{ENCODER}.stages.{i}.blocks.")) for i in stages]
    up = _indices(state, f"{DECODER}.transpconvs.")
    arch = {
        "stem_3d_channels": int(state["depth_fusion.features.0.weight"].shape[0]),
        "encoder_in_channels": int(state[f"{ENCODER}.stem.convs.0.conv.weight"].shape[1]),
        "stem_2d_channels": int(state[f"{ENCODER}.stem.convs.0.conv.weight"].shape[0]),
        "features_per_stage": features,
        "n_blocks_per_stage": blocks,
        "kernel_size": int(state[f"{ENCODER}.stem.convs.0.conv.weight"].shape[-1]),
        "strides": [1] + [int(state[f"{DECODER}.transpconvs.{i}.weight"].shape[-1]) for i in reversed(up)],
        "n_conv_per_stage_decoder": [len(_indices(state, f"{DECODER}.stages.{i}.convs.")) for i in up],
        "out_channels": int(state["network.task_heads.ink.weight"].shape[0]),
    }
    kernel = arch["kernel_size"]

    def has_bias(prefix: str) -> bool:
        return f"{prefix}.bias" in state

    class ConvNormAct(nn.Module):
        def __init__(self, cin, cout, k, *, stride=1, act=True, bias=True):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=bias)
            self.norm = nn.InstanceNorm2d(cout, affine=True, eps=1e-5)
            self.act = nn.LeakyReLU(0.01, inplace=True) if act else nn.Identity()

        def forward(self, x):
            return self.act(self.norm(self.conv(x)))

    class BasicBlockD(nn.Module):
        def __init__(self, prefix, cin, cout, stride):
            super().__init__()
            self.conv1 = ConvNormAct(cin, cout, kernel, stride=stride, bias=has_bias(f"{prefix}.conv1.conv"))
            self.conv2 = ConvNormAct(cout, cout, kernel, act=False, bias=has_bias(f"{prefix}.conv2.conv"))
            ops: list[nn.Module] = []
            if stride != 1:
                ops.append(nn.AvgPool2d(stride, stride))
            if cin != cout:
                idx = len(ops)
                ops.append(ConvNormAct(cin, cout, 1, act=False, bias=has_bias(f"{prefix}.skip.{idx}.conv")))
            self.skip = nn.Sequential(*ops) if ops else nn.Identity()
            self.nonlin2 = nn.LeakyReLU(0.01, inplace=True)

        def forward(self, x):
            return self.nonlin2(self.conv2(self.conv1(x)) + self.skip(x))

    class Stage(nn.Module):
        def __init__(self, prefix, cin, cout, n_blocks, stride):
            super().__init__()
            self.blocks = nn.Sequential(
                *[
                    BasicBlockD(
                        f"{prefix}.blocks.{j}",
                        cin if j == 0 else cout,
                        cout,
                        stride if j == 0 else 1,
                    )
                    for j in range(n_blocks)
                ]
            )

        def forward(self, x):
            return self.blocks(x)

    class Stem(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.convs = nn.Sequential(
                ConvNormAct(cin, cout, kernel, bias=has_bias(f"{ENCODER}.stem.convs.0.conv"))
            )

        def forward(self, x):
            return self.convs(x)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = Stem(arch["encoder_in_channels"], arch["stem_2d_channels"])
            channels = [arch["stem_2d_channels"], *features]
            self.stages = nn.ModuleList(
                Stage(f"{ENCODER}.stages.{i}", channels[i], features[i], blocks[i], arch["strides"][i])
                for i in range(len(features))
            )

        def forward(self, x):
            x = self.stem(x)
            skips = []
            for stage in self.stages:
                x = stage(x)
                skips.append(x)
            return skips

    class DecoderStage(nn.Module):
        def __init__(self, prefix, cin, cout, n_convs):
            super().__init__()
            self.convs = nn.Sequential(
                *[
                    ConvNormAct(
                        cin if j == 0 else cout,
                        cout,
                        kernel,
                        bias=has_bias(f"{prefix}.convs.{j}.conv"),
                    )
                    for j in range(n_convs)
                ]
            )

        def forward(self, x):
            return self.convs(x)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            n = len(features)
            self.transpconvs = nn.ModuleList(
                nn.ConvTranspose2d(
                    features[n - 1 - i],
                    features[n - 2 - i],
                    arch["strides"][n - 1 - i],
                    arch["strides"][n - 1 - i],
                    bias=has_bias(f"{DECODER}.transpconvs.{i}"),
                )
                for i in range(n - 1)
            )
            self.stages = nn.ModuleList(
                DecoderStage(
                    f"{DECODER}.stages.{i}",
                    2 * features[n - 2 - i],
                    features[n - 2 - i],
                    arch["n_conv_per_stage_decoder"][i],
                )
                for i in range(n - 1)
            )

        def forward(self, skips):
            x = skips[-1]
            for i, (up_op, stage) in enumerate(zip(self.transpconvs, self.stages)):
                x = stage(torch.cat((up_op(x), skips[-(i + 2)]), dim=1))
            return x

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_encoder = Encoder()
            self.shared_decoder = Decoder()
            self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(features[0], arch["out_channels"], 1)})

        def forward(self, x):
            return self.task_heads["ink"](self.shared_decoder(self.shared_encoder(x)))

    class LocalDepthFusionStem(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv3d(1, channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(channels, affine=True),
                nn.LeakyReLU(negative_slope=1e-2, inplace=True),
                nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(channels, affine=True),
                nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            )
            self.attention_logits = nn.Conv3d(channels, 1, kernel_size=1)

        def forward(self, image):
            feat = self.features(image)
            weights = torch.softmax(self.attention_logits(feat).float(), dim=2)
            attention = (feat * weights.to(feat.dtype)).sum(dim=2)
            return torch.cat([attention, feat.amax(dim=2)], dim=1)

    class Local3DStem2DUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = Network()
            self.input_depth = int(input_depth)
            self.depth_fusion = LocalDepthFusionStem(arch["stem_3d_channels"])

        def forward(self, image):
            if image.ndim != 5 or image.shape[1] != 1 or image.shape[2] != self.input_depth:
                raise ValueError(f"expected [B, 1, {self.input_depth}, Y, X], got {tuple(image.shape)}")
            return self.network(self.depth_fusion(image))

    return Local3DStem2DUNet(), arch


def load_flat_model(
    checkpoint: Path,
    expected_sha256: str | None = None,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load and verify a ``vesuvius_unet_3d_stem_2d`` checkpoint (lazy torch import)."""
    import torch

    path = Path(checkpoint)
    observed = _sha256_file(path)
    if expected_sha256 is not None and observed != expected_sha256:
        raise RuntimeError(f"checkpoint hash {observed} != pinned {expected_sha256}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    container, state = _select_inference_weights(payload)
    state = _clean_state_dict(state)
    config = payload["config"]
    crop_z, crop_y, crop_x = (int(v) for v in config["crop_size"])
    if crop_y != crop_x:
        raise ValueError(f"square patches only, got {config['crop_size']}")
    norm = config["image_normalization"]
    if norm.get("mode") != "robust_mad" or (norm.get("percentile_lower"), norm.get("percentile_upper")) != (1.0, 99.0):
        raise ValueError(f"expected robust_mad 1/99, got {norm}")
    model, arch = _build_ink_model(state, crop_z)

    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    if missing:
        raise ValueError(f"checkpoint missing {len(missing)} tensors, e.g. {missing[:5]}")
    unexplained = []
    aliases = 0
    for key in sorted(set(state) - set(expected)):
        target = _canonical_alias_target(key)
        if target in expected and state[key].dtype == state[target].dtype and state[key].shape == state[target].shape and bool(torch.equal(state[key], state[target])):
            aliases += 1
        else:
            unexplained.append(key)
    if unexplained:
        raise ValueError(f"checkpoint has {len(unexplained)} unexpected tensors, e.g. {unexplained[:5]}")
    model.load_state_dict({k: state[k].float() for k in expected}, strict=True)
    model = model.float().eval().to(device)
    return {
        "model": model,
        "patch": crop_y,
        "depth": crop_z,
        "container": container,
        "arch": arch,
        "sha256": observed,
        "step": payload.get("step"),
        "aliases_ignored": aliases,
    }


def load_reader_v3(checkpoint: Path, *, device: str = "cpu") -> dict[str, Any]:
    return load_flat_model(checkpoint, READER_V3_SHA256, device=device)


def load_argus_ik_clean(checkpoint: Path, *, device: str = "cpu") -> dict[str, Any]:
    return load_flat_model(checkpoint, ARGUS_V3_IK_CLEAN_SHA256, device=device)


def normalize_robust_torch(x):
    """Exact float64 PyTorch equivalent of ``normalize_robust`` for GPU execution."""
    import torch

    v = x.reshape(-1).double()
    std_pre = v.std(unbiased=False)
    q = torch.quantile(v, torch.tensor([0.01, 0.99], dtype=torch.float64, device=v.device))
    lo, hi = q[0], q[1]
    v = v.clamp(lo, hi)
    med = torch.quantile(v, 0.5)
    scaled = 1.4826 * torch.quantile((v - med).abs(), 0.5)
    if not torch.isfinite(scaled) or scaled < 1e-6:
        candidates = [c for c in (std_pre.abs(), (hi - lo).abs() / 2.0) if torch.isfinite(c) and c >= 1e-6]
        scaled = candidates[0] if candidates else torch.tensor(1.0, dtype=torch.float64, device=v.device)
    out = ((v - med) / scaled).float().reshape(x.shape)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def flat_read(
    stack: np.ndarray,
    mask: np.ndarray,
    reader: dict[str, Any],
    direction: str,
    *,
    batch: int = 2,
    log_every: int = 0,
    label: str = "",
    input_mask: np.ndarray | None = None,
    device: str = "cpu",
    workers: int = 0,
    gpu_normalize: bool = False,
    autocast_dtype: Any = None,
) -> dict[str, Any]:
    """Run ``villa@b29f310`` flat tiled inference on CPU or CUDA GPU."""
    import torch

    model, patch = reader["model"], int(reader["patch"])
    depth, height, width = stack.shape
    if mask.shape != (height, width):
        raise ValueError(f"mask {mask.shape} vs stack {stack.shape}")
    idx = select_layer_indices(depth, int(reader["depth"]), direction)
    if idx.size != int(reader["depth"]):
        raise ValueError(f"need {reader['depth']} layers, stack has {depth}")
    stride = max(1, round(patch * (1.0 - OVERLAP)))
    weight = hann_window_2d(patch)
    mask_f32 = mask.astype(np.float32)

    blocks: list[tuple[int, int, int, int]] = []
    for y0 in sliding_positions_1d(height, patch, stride):
        vh = min(patch, height - y0)
        for x0 in sliding_positions_1d(width, patch, stride):
            vw = min(patch, width - x0)
            if mask[y0 : y0 + vh, x0 : x0 + vw].any():
                blocks.append((y0, x0, vh, vw))

    prob_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    ascending = bool(np.all(np.diff(idx) == 1))
    reported_indices = idx.tolist()
    lo = int(idx.min())
    sub_stack = np.ascontiguousarray(stack[lo : int(idx.max()) + 1])
    rel_idx = idx - lo

    tick = time.perf_counter()
    run = skipped = 0
    pending: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []

    def flush() -> None:
        nonlocal run
        if not pending:
            return
        if gpu_normalize:
            images = torch.stack(
                [normalize_robust_torch(torch.from_numpy(p).to(device)) for p, _ in pending]
            )[:, None]
        else:
            images = torch.from_numpy(np.stack([p for p, _ in pending]))[:, None].to(device)
        amp = (
            torch.autocast("cuda", dtype=autocast_dtype)
            if (autocast_dtype is not None and str(device).startswith("cuda"))
            else nullcontext()
        )
        with torch.inference_mode(), amp:
            logits = model(images).float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite logits")
            probs = logits.sigmoid_()
            if probs.shape[-2:] != images.shape[-2:]:
                probs = torch.nn.functional.interpolate(
                    probs, size=images.shape[-2:], mode="bilinear", align_corners=False
                )
        probs_np = probs.cpu().numpy()[:, 0]
        for prob, (y0, x0, vh, vw) in zip(probs_np, (b for _, b in pending), strict=True):
            w = weight[:vh, :vw] * mask_f32[y0 : y0 + vh, x0 : x0 + vw]
            prob_sum[y0 : y0 + vh, x0 : x0 + vw] += prob[:vh, :vw] * w
            weight_sum[y0 : y0 + vh, x0 : x0 + vw] += w
        run += len(pending)
        pending.clear()

    def prepare(block: tuple[int, int, int, int]) -> np.ndarray | None:
        y0, x0, vh, vw = block
        raw = np.zeros((int(reader["depth"]), patch, patch), dtype=np.float32)
        if ascending:
            raw[:, :vh, :vw] = sub_stack[int(rel_idx[0]) : int(rel_idx[-1]) + 1, y0 : y0 + vh, x0 : x0 + vw]
        else:
            raw[:, :vh, :vw] = sub_stack[int(rel_idx[-1]) : int(rel_idx[0]) + 1, y0 : y0 + vh, x0 : x0 + vw][::-1]
        if input_mask is not None:
            raw[:, :vh, :vw] *= input_mask[y0 : y0 + vh, x0 : x0 + vw]
        if not raw.any():
            return None
        return raw if gpu_normalize else np.ascontiguousarray(normalize_robust(raw))

    def prepared_in_order():
        if workers <= 0:
            for block in blocks:
                yield block, prepare(block)
            return
        with ThreadPoolExecutor(workers) as pool:
            ahead: deque = deque()
            it = iter(blocks)
            for block in it:
                ahead.append((block, pool.submit(prepare, block)))
                if len(ahead) >= 4 * workers:
                    break
            for block in it:
                done_block, future = ahead.popleft()
                yield done_block, future.result()
                ahead.append((block, pool.submit(prepare, block)))
            while ahead:
                done_block, future = ahead.popleft()
                yield done_block, future.result()

    for n, (block, ready) in enumerate(prepared_in_order(), 1):
        if ready is None:
            skipped += 1
            continue
        pending.append((ready, block))
        if len(pending) >= batch:
            flush()
        if log_every and n % log_every == 0:
            el = time.perf_counter() - tick
            print(f"{label} {direction}: {n}/{len(blocks)} patches, {el:.0f}s", flush=True)
    flush()

    probability = prob_sum.copy()
    np.divide(probability, weight_sum, out=probability, where=weight_sum > 1e-6)
    np.clip(probability, 0.0, 1.0, out=probability)
    quantized = (probability * 255.0).astype(np.uint8)
    return {
        "uint8": quantized,
        "probability": probability,
        "weight_sum": weight_sum,
        "layer_indices": reported_indices,
        "patches_scheduled": len(blocks),
        "patches_run": run,
        "patches_skipped_empty": skipped,
        "stride": stride,
        "seconds": round(time.perf_counter() - tick, 1),
    }
