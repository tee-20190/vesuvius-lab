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
import math
import os
import time
import urllib.request
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage, special

from . import ct_sampling as cs
from . import reader_pack, storage, stress_bench, tifxyz

Image.MAX_IMAGE_PIXELS = None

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

READER_V4_SHA256 = "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"
READER_V4_URL = (
    "https://huggingface.co/domenicor046/reader-v4/resolve/"
    "56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth"
)
READER_V4_RELPATH = Path(
    "checkpoints/domenicor046--reader-v4/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth"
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
    "reader_v4": {
        "sha256": READER_V4_SHA256,
        "url": READER_V4_URL,
        "relpath": READER_V4_RELPATH,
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
    span = (
        (upper_val - lower_val)
        if (lower_val is not None and upper_val is not None)
        else (max_preclip - min_preclip)
    )
    # ScrollPrize/villa PR #2468: guard ~50%-constant edge/void tiles where MAD collapses below
    # 5% of span while std remains large, without ever shrinking scale below a usable MAD.
    use_mad = (
        np.isfinite(scaled_mad)
        and scaled_mad >= 1e-6
        and (
            scaled_mad >= 0.05 * abs(span)
            or not (np.isfinite(std_preclip) and abs(std_preclip) > scaled_mad)
        )
    )
    if not use_mad:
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


def _default_offsets(depth: int) -> list[int]:
    half = depth // 2
    return list(range(-half, -half + depth))


def _coarse_block_profiles(
    stack: np.ndarray,
    valid: np.ndarray,
    block_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-block mean CT depth profiles ``[Bh, Bw, Z]`` and valid support ``[Bh, Bw]``."""
    depth, height, width = stack.shape
    bp = max(1, int(block_px))
    bh = (height + bp - 1) // bp
    bw = (width + bp - 1) // bp
    profiles = np.zeros((bh, bw, depth), dtype=np.float32)
    support = np.zeros((bh, bw), dtype=np.float32)
    pad_w = bw * bp - width

    for bi in range(bh):
        r0 = bi * bp
        r1 = min(height, r0 + bp)
        rows_n = r1 - r0
        v_strip = np.asarray(valid[r0:r1], dtype=bool)
        if pad_w:
            v_strip = np.pad(v_strip, ((0, 0), (0, pad_w)), constant_values=False)
        v_blocks = v_strip.reshape(rows_n, bw, bp)
        counts = v_blocks.sum(axis=(0, 2), dtype=np.int64)
        # Actual (unpadded) pixel count per block in this strip
        col_widths = np.full(bw, bp, dtype=np.int64)
        if pad_w:
            col_widths[-1] = width - (bw - 1) * bp
        support[bi] = (counts / np.maximum(rows_n * col_widths, 1)).astype(np.float32)
        if not counts.any():
            continue
        v_f32 = v_blocks.astype(np.float32)
        denom = np.maximum(counts.astype(np.float32), 1.0)
        for k in range(depth):
            s_strip = np.asarray(stack[k, r0:r1], dtype=np.float32)
            if pad_w:
                s_strip = np.pad(s_strip, ((0, 0), (0, pad_w)), constant_values=0.0)
            s_blocks = s_strip.reshape(rows_n, bw, bp)
            sums = (s_blocks * v_f32).sum(axis=(0, 2))
            profiles[bi, :, k] = np.where(counts > 0, sums / denom, 0.0)
    return profiles, support


def _smooth_profile_depth(profiles: np.ndarray) -> np.ndarray:
    """3-tap ``[0.25, 0.5, 0.25]`` smoothing along the last (depth) axis with edge replication."""
    if profiles.shape[-1] < 3:
        return profiles.astype(np.float64, copy=True)
    p = profiles.astype(np.float64, copy=False)
    padded = np.pad(p, ((0, 0), (0, 0), (1, 1)), mode="edge")
    return 0.25 * padded[..., :-2] + 0.5 * padded[..., 1:-1] + 0.25 * padded[..., 2:]


def _upsample_block_field(coarse: np.ndarray, shape: tuple[int, int], block_px: int) -> np.ndarray:
    """Smoothly bilinearly upsample a ``[Bh, Bw]`` block-center field to ``(H, W)`` float32."""
    bh, bw = coarse.shape
    height, width = int(shape[0]), int(shape[1])
    bp = max(1, int(block_px))
    if bh == 1 and bw == 1:
        return np.full((height, width), float(coarse[0, 0]), dtype=np.float32)
    r_pos = np.clip((np.arange(height, dtype=np.float64) + 0.5) / bp - 0.5, 0.0, max(bh - 1, 0))
    c_pos = np.clip((np.arange(width, dtype=np.float64) + 0.5) / bp - 0.5, 0.0, max(bw - 1, 0))
    r0 = np.floor(r_pos).astype(np.int64)
    c0 = np.floor(c_pos).astype(np.int64)
    r1 = np.minimum(r0 + 1, bh - 1)
    c1 = np.minimum(c0 + 1, bw - 1)
    fr = (r_pos - r0)[:, None]
    fc = (c_pos - c0)[None, :]
    f = coarse.astype(np.float64, copy=False)
    top = f[r0[:, None], c0[None, :]] * (1.0 - fc) + f[r0[:, None], c1[None, :]] * fc
    bot = f[r1[:, None], c0[None, :]] * (1.0 - fc) + f[r1[:, None], c1[None, :]] * fc
    return (top * (1.0 - fr) + bot * fr).astype(np.float32)


def _neighbor_step_stats(field: np.ndarray, active: np.ndarray, max_step: float) -> dict[str, Any]:
    """Compute max/p99 4-neighbor jump magnitude and count of edges exceeding ``max_step``."""
    diffs: list[np.ndarray] = []
    if field.shape[0] > 1:
        v_mask = active[:-1, :] & active[1:, :]
        if v_mask.any():
            diffs.append(np.abs(field[1:, :] - field[:-1, :])[v_mask])
    if field.shape[1] > 1:
        h_mask = active[:, :-1] & active[:, 1:]
        if h_mask.any():
            diffs.append(np.abs(field[:, 1:] - field[:, :-1])[h_mask])
    if not diffs:
        return {"max_step": 0.0, "p99_step": 0.0, "edges": 0, "jump_edges": 0}
    all_d = np.concatenate(diffs)
    return {
        "max_step": float(all_d.max()),
        "p99_step": float(np.percentile(all_d, 99.0)),
        "edges": int(all_d.size),
        "jump_edges": int((all_d > max_step + 1e-3).sum()),
    }


def _project_lipschitz_2d(
    field: np.ndarray,
    active: np.ndarray,
    *,
    max_step: float,
    max_abs: float,
    iterations: int = 32,
) -> np.ndarray:
    """Alternating red-black projection enforcing ``|f[u]-f[v]| <= max_step`` and ``|f| <= max_abs``."""
    out = np.clip(field.astype(np.float64, copy=True), -max_abs, max_abs)
    bh, bw = out.shape
    if (bh <= 1 and bw <= 1) or not active.any():
        return out
    for _ in range(iterations):
        changed = False
        # 4 disjoint edge-pair phases: vertical even/odd, horizontal even/odd
        for start in (0, 1):
            if bh - start >= 2:
                a_idx = slice(start, bh - 1, 2)
                b_idx = slice(start + 1, bh, 2)
                m = active[a_idx, :] & active[b_idx, :]
                if m.any():
                    d = out[b_idx, :] - out[a_idx, :]
                    excess = np.abs(d) - max_step
                    bad = m & (excess > 1e-6)
                    if bad.any():
                        corr = 0.5 * np.sign(d) * np.where(bad, excess, 0.0)
                        out[a_idx, :] += corr
                        out[b_idx, :] -= corr
                        changed = True
            if bw - start >= 2:
                a_idx = slice(start, bw - 1, 2)
                b_idx = slice(start + 1, bw, 2)
                m = active[:, a_idx] & active[:, b_idx]
                if m.any():
                    d = out[:, b_idx] - out[:, a_idx]
                    excess = np.abs(d) - max_step
                    bad = m & (excess > 1e-6)
                    if bad.any():
                        corr = 0.5 * np.sign(d) * np.where(bad, excess, 0.0)
                        out[:, a_idx] += corr
                        out[:, b_idx] -= corr
                        changed = True
        np.clip(out, -max_abs, max_abs, out=out)
        if not changed:
            break
    return out


def flat_sheet_quality_metrics(
    stack: np.ndarray,
    good: np.ndarray,
    *,
    offsets: list[int] | None = None,
    pixel_um: float = 9.362,
    max_samples: int = 400_000,
    block_px: int = 64,
) -> dict[str, Any]:
    """Pre/post-read flat-sheet CT quality diagnostics extending ``measure_ct_papyrus_support``."""
    off = _default_offsets(stack.shape[0]) if offsets is None else [int(v) for v in offsets]
    base = measure_ct_papyrus_support(
        stack, good, offsets=off, pixel_um=pixel_um, max_samples=max_samples
    )
    n = int(base.get("good_px", 0))
    if not n:
        base.update(
            {
                "off_sheet_fraction": 1.0,
                "off_sheet_gt3_fraction": 1.0,
                "mean_abs_peak_offset_voxels": None,
                "median_peak_offset_voxels": None,
                "profile_peak_offset": None,
                "profile_peak_prominence": 0.0,
                "block_peak_std_voxels": None,
            }
        )
        return base

    rows, cols = np.nonzero(good)
    pick = np.linspace(0, n - 1, min(n, max_samples)).astype(int)
    r, c = rows[pick], cols[pick]
    layers = np.stack([stack[k][r, c].astype(np.float32) for k in range(len(off))])
    win_offs = [o for o in range(-9, 10) if o in off]
    win_idx = [off.index(o) for o in win_offs]
    window = layers[win_idx]
    smooth = (window[:-2] + window[1:-1] + window[2:]) / 3.0
    centre_offs = np.array(win_offs[1:-1], dtype=np.int32)
    peak = centre_offs[np.argmax(smooth, axis=0)]

    inner_offs = [o for o in range(-8, 9) if o in off]
    prof_vals = [float(base["mean_profile"][str(o)]) for o in inner_offs]
    prof_peak_off = inner_offs[int(np.argmax(prof_vals))] if prof_vals else None
    prof_prom = round(float(max(prof_vals) - min(prof_vals)), 2) if prof_vals else 0.0

    # Coarse block peak dispersion measures macro sheet drift/tilt
    profiles, support = _coarse_block_profiles(stack, good, block_px=block_px)
    prof_s = _smooth_profile_depth(profiles)
    inner_idx = [off.index(o) for o in inner_offs]
    block_std: float | None = None
    if inner_idx:
        sub_p = prof_s[:, :, inner_idx]
        prom = sub_p.max(axis=-1) - sub_p.min(axis=-1)
        ok_b = (support >= 0.25) & (prom >= 2.0)
        if int(ok_b.sum()) >= 2:
            b_peaks = np.array(inner_offs, dtype=np.float64)[np.argmax(sub_p, axis=-1)]
            block_std = round(float(np.std(b_peaks[ok_b])), 3)

    base.update(
        {
            "off_sheet_fraction": round(float((np.abs(peak) > 2).mean()), 4),
            "off_sheet_gt3_fraction": round(float((np.abs(peak) > 3).mean()), 4),
            "mean_abs_peak_offset_voxels": round(float(np.abs(peak).mean()), 3),
            "median_peak_offset_voxels": round(float(np.median(peak)), 2),
            "profile_peak_offset": int(prof_peak_off) if prof_peak_off is not None else None,
            "profile_peak_prominence": prof_prom,
            "block_peak_std_voxels": block_std,
        }
    )
    return base


def estimate_zpeak_offset_field(
    stack: np.ndarray,
    valid: np.ndarray,
    *,
    offsets: list[int] | None = None,
    max_shift: int = 4,
    target_peak_offset: float = 0.0,
    block_px: int = 64,
    min_block_support: float = 0.25,
    smooth_lambda: float = 0.35,
    anchor_lambda: float = 0.08,
    barrier_lambda: float = 1.5,
    max_block_step: float = 2.0,
    jump_penalty: float = 10.0,
    gaussian_sigma_blocks: float = 1.0,
    bp_iterations: int = 24,
) -> dict[str, Any]:
    """Solve a smooth, bounded, anti-wrap-jump CT z-peak offset field on a coarse block grid.

    Combines coarse-block CT profile aggregation, an explicit inter-wrap valley-crossing barrier
    penalty, 2D damped min-sum belief propagation with spatial smoothness, sub-voxel parabolic
    peak refinement, normalized Gaussian smoothing, and a red-black Lipschitz guard so the surface
    tracks drifted papyrus ridges smoothly without jumping onto neighboring wraps or fitting noise.
    """
    if stack.ndim != 3:
        raise ValueError(f"stack must be 3D [Z, H, W], got {stack.shape}")
    depth, height, width = stack.shape
    if valid.shape != (height, width):
        raise ValueError(f"valid {valid.shape} vs stack {stack.shape}")
    if max_shift < 0:
        raise ValueError(f"max_shift must be >= 0, got {max_shift}")
    if block_px < 1:
        raise ValueError(f"block_px must be >= 1, got {block_px}")

    off = _default_offsets(depth) if offsets is None else [int(v) for v in offsets]
    if len(off) != depth:
        raise ValueError(f"offsets length {len(off)} != stack depth {depth}")
    off_to_idx = {o: idx for idx, o in enumerate(off)}

    bp = int(block_px)
    bh = (height + bp - 1) // bp
    bw = (width + bp - 1) // bp
    params = {
        "max_shift": int(max_shift),
        "target_peak_offset": float(target_peak_offset),
        "block_px": bp,
        "min_block_support": float(min_block_support),
        "smooth_lambda": float(smooth_lambda),
        "anchor_lambda": float(anchor_lambda),
        "barrier_lambda": float(barrier_lambda),
        "max_block_step": float(max_block_step),
        "jump_penalty": float(jump_penalty),
        "gaussian_sigma_blocks": float(gaussian_sigma_blocks),
        "bp_iterations": int(bp_iterations),
    }

    if max_shift == 0 or not np.asarray(valid, dtype=bool).any():
        dz_c = np.zeros((bh, bw), dtype=np.float32)
        dz_f = np.zeros((height, width), dtype=np.float32)
        return {
            "dz_coarse": dz_c,
            "dz_full": dz_f,
            "block_support": np.zeros((bh, bw), dtype=np.float32),
            "block_confidence": np.zeros((bh, bw), dtype=np.float32),
            "params": params,
            "guard": {
                "valid_blocks": 0,
                "total_blocks": bh * bw,
                "mean_shift_voxels": 0.0,
                "mean_abs_shift_voxels": 0.0,
                "p95_abs_shift_voxels": 0.0,
                "max_abs_shift_voxels": 0.0,
                "max_neighbor_step_voxels": 0.0,
                "p99_neighbor_step_voxels": 0.0,
                "raw_wrap_jump_edges": 0,
                "post_guard_wrap_jump_edges": 0,
                "barrier_crossed_blocks": 0,
                "guard_passed": True,
            },
        }

    profiles, support = _coarse_block_profiles(stack, valid, block_px=bp)
    prof_s = _smooth_profile_depth(profiles)

    p_min = math.ceil(target_peak_offset - max_shift)
    p_max = math.floor(target_peak_offset + max_shift)
    p_vals = [o for o in off if p_min <= o <= p_max]
    if not p_vals:
        raise ValueError(
            f"No candidate offsets inside [{p_min}, {p_max}] for stack offsets [{off[0]}, {off[-1]}]"
        )
    p_idx = np.array([off_to_idx[o] for o in p_vals], dtype=np.int64)
    p_arr = np.array(p_vals, dtype=np.float64)
    dz_cands = p_arr - float(target_peak_offset)
    n_states = len(p_vals)

    # Local contrast window (search range + 2-voxel shoulder for baseline/prominence)
    win_lo = max(0, int(p_idx[0]) - 2)
    win_hi = min(depth - 1, int(p_idx[-1]) + 2)
    prof_win = prof_s[:, :, win_lo : win_hi + 1]
    win_min = prof_win.min(axis=-1)
    win_max = prof_win.max(axis=-1)
    rng_ct = win_max - win_min
    scale_ct = np.maximum(rng_ct, 4.0)

    active = support >= float(min_block_support)
    conf = np.where(active, np.clip((rng_ct - 1.0) / 4.0, 0.0, 1.0) * support, 0.0)

    # Zero-shift anchor index for inter-wrap valley-barrier calculation
    p0_off = round(target_peak_offset)
    p0_idx = off_to_idx.get(p0_off, int(p_idx[int(np.argmin(np.abs(dz_cands)))]))
    p0_val = prof_s[:, :, p0_idx]

    cand_vals = prof_s[:, :, p_idx]  # [Bh, Bw, K]
    norm_ridge = (cand_vals - win_min[:, :, None]) / scale_ct[:, :, None]

    # Inter-wrap valley barrier: how deep CT dips below p0 along the path from p0 to candidate p
    barriers = np.zeros((bh, bw, n_states), dtype=np.float64)
    for s_i, idx_s in enumerate(p_idx):
        lo_s, hi_s = (p0_idx, int(idx_s)) if p0_idx <= int(idx_s) else (int(idx_s), p0_idx)
        seg_min = prof_s[:, :, lo_s : hi_s + 1].min(axis=-1)
        barriers[:, :, s_i] = np.maximum(0.0, p0_val - seg_min)
    barrier_norm = barriers / scale_ct[:, :, None]

    anchor_term = float(anchor_lambda) * (dz_cands / max(float(max_shift), 1.0)) ** 2
    unary = (
        -conf[:, :, None] * norm_ridge
        + np.where(active, 1.0, 0.2)[:, :, None] * anchor_term[None, None, :]
        + float(barrier_lambda) * conf[:, :, None] * barrier_norm
    )

    # Pairwise smoothness + steep wrap-jump penalty
    delta_mat = np.abs(p_arr[:, None] - p_arr[None, :])
    over = np.maximum(0.0, delta_mat - float(max_block_step))
    pairwise = float(smooth_lambda) * (delta_mat**2) + float(jump_penalty) * (over**2)

    # 2D damped min-sum belief propagation on [Bh, Bw, K]
    msg_up = np.zeros((bh, bw, n_states), dtype=np.float64)     # message from (r+1, c) -> (r, c)
    msg_down = np.zeros((bh, bw, n_states), dtype=np.float64)   # message from (r-1, c) -> (r, c)
    msg_left = np.zeros((bh, bw, n_states), dtype=np.float64)   # message from (r, c+1) -> (r, c)
    msg_right = np.zeros((bh, bw, n_states), dtype=np.float64)  # message from (r, c-1) -> (r, c)

    if bh > 1 or bw > 1:
        for _ in range(max(1, int(bp_iterations))):
            if bh > 1:
                # From r-1 -> r (downward)
                src = unary[:-1] + msg_down[:-1] + msg_left[:-1] + msg_right[:-1]
                nxt = (src[:, :, :, None] + pairwise[None, None, :, :]).min(axis=2)
                nxt -= nxt.min(axis=-1, keepdims=True)
                msg_down[1:] = 0.5 * msg_down[1:] + 0.5 * nxt
                # From r+1 -> r (upward)
                src = unary[1:] + msg_up[1:] + msg_left[1:] + msg_right[1:]
                nxt = (src[:, :, :, None] + pairwise[None, None, :, :]).min(axis=2)
                nxt -= nxt.min(axis=-1, keepdims=True)
                msg_up[:-1] = 0.5 * msg_up[:-1] + 0.5 * nxt
            if bw > 1:
                # From c-1 -> c (rightward)
                src = unary[:, :-1] + msg_up[:, :-1] + msg_down[:, :-1] + msg_right[:, :-1]
                nxt = (src[:, :, :, None] + pairwise[None, None, :, :]).min(axis=2)
                nxt -= nxt.min(axis=-1, keepdims=True)
                msg_right[:, 1:] = 0.5 * msg_right[:, 1:] + 0.5 * nxt
                # From c+1 -> c (leftward)
                src = unary[:, 1:] + msg_up[:, 1:] + msg_down[:, 1:] + msg_left[:, 1:]
                nxt = (src[:, :, :, None] + pairwise[None, None, :, :]).min(axis=2)
                nxt -= nxt.min(axis=-1, keepdims=True)
                msg_left[:, :-1] = 0.5 * msg_left[:, :-1] + 0.5 * nxt

    belief = unary + msg_up + msg_down + msg_left + msg_right
    best_s = np.argmin(belief, axis=-1)
    chosen_idx = p_idx[best_s]
    chosen_p = p_arr[best_s]

    # Measure raw unsmoothed argmax jumps vs chosen barrier crossings for diagnostics
    raw_best_s = np.argmax(cand_vals, axis=-1)
    raw_dz = p_arr[raw_best_s] - float(target_peak_offset)
    raw_step_stats = _neighbor_step_stats(raw_dz, active, max_step=float(max_block_step))

    rr_b, cc_b = np.indices((bh, bw))
    chosen_barrier = barrier_norm[rr_b, cc_b, best_s]
    barrier_crossed = int((active & (conf > 0.1) & (chosen_barrier > 0.35)).sum())

    # Parabolic sub-voxel peak refinement where chosen_p is a strict interior local maximum
    sub = np.zeros((bh, bw), dtype=np.float64)
    interior_p = active & (conf > 0.1) & (chosen_idx > 0) & (chosen_idx < depth - 1)
    if interior_p.any():
        ir, ic = np.nonzero(interior_p)
        ik = chosen_idx[ir, ic]
        ym = prof_s[ir, ic, ik - 1]
        y0 = prof_s[ir, ic, ik]
        yp = prof_s[ir, ic, ik + 1]
        denom = ym - 2.0 * y0 + yp
        is_peak = (y0 >= ym) & (y0 >= yp) & (denom < -1e-6)
        delta_sub = np.where(is_peak, 0.5 * (ym - yp) / np.where(is_peak, denom, -1.0), 0.0)
        sub[ir, ic] = np.clip(delta_sub, -0.5, 0.5)

    dz_raw = np.clip((chosen_p + sub) - float(target_peak_offset), -float(max_shift), float(max_shift))
    dz_raw = np.where(active, dz_raw, 0.0)

    # Confidence-weighted normalized 2D Gaussian smooth across valid blocks
    if float(gaussian_sigma_blocks) > 0.0 and (bh > 1 or bw > 1):
        w_field = np.where(active, 0.2 + 0.8 * conf, 0.0)
        num = ndimage.gaussian_filter(dz_raw * w_field, sigma=float(gaussian_sigma_blocks), mode="nearest")
        den = ndimage.gaussian_filter(w_field, sigma=float(gaussian_sigma_blocks), mode="nearest")
        dz_smooth = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)
    else:
        dz_smooth = dz_raw

    # Hard anti-wrap-jump Lipschitz projection on active blocks
    dz_guarded = _project_lipschitz_2d(
        dz_smooth, active, max_step=float(max_block_step), max_abs=float(max_shift)
    )
    dz_coarse = dz_guarded.astype(np.float32)
    dz_full = _upsample_block_field(dz_coarse, (height, width), block_px=bp)

    post_step_stats = _neighbor_step_stats(dz_guarded, active, max_step=float(max_block_step))
    valid_vals = dz_guarded[active]
    max_abs_obs = float(np.abs(valid_vals).max()) if valid_vals.size else 0.0
    guard_passed = bool(
        post_step_stats["jump_edges"] == 0
        and post_step_stats["max_step"] <= float(max_block_step) + 1e-3
        and max_abs_obs <= float(max_shift) + 1e-3
    )
    guard = {
        "valid_blocks": int(active.sum()),
        "total_blocks": int(bh * bw),
        "mean_shift_voxels": round(float(valid_vals.mean()), 3) if valid_vals.size else 0.0,
        "mean_abs_shift_voxels": round(float(np.abs(valid_vals).mean()), 3) if valid_vals.size else 0.0,
        "p95_abs_shift_voxels": round(float(np.percentile(np.abs(valid_vals), 95.0)), 3) if valid_vals.size else 0.0,
        "max_abs_shift_voxels": round(max_abs_obs, 3),
        "max_neighbor_step_voxels": round(post_step_stats["max_step"], 4),
        "p99_neighbor_step_voxels": round(post_step_stats["p99_step"], 4),
        "raw_wrap_jump_edges": int(raw_step_stats["jump_edges"]),
        "post_guard_wrap_jump_edges": int(post_step_stats["jump_edges"]),
        "barrier_crossed_blocks": barrier_crossed,
        "guard_passed": guard_passed,
    }
    return {
        "dz_coarse": dz_coarse,
        "dz_full": dz_full,
        "block_support": support,
        "block_confidence": conf.astype(np.float32),
        "params": params,
        "guard": guard,
    }


VALID_Z_INTERP_MODES = ("linear", "cubic", "catmull_rom")


def _validate_z_interp(z_interp: str) -> str:
    mode = str(z_interp).strip().lower()
    if mode not in VALID_Z_INTERP_MODES:
        raise ValueError(f"Unsupported z_interp {z_interp!r}; expected one of {VALID_Z_INTERP_MODES}")
    return mode


def _eval_z_interp_scalar(
    strip: np.ndarray,
    coeffs: np.ndarray | None,
    pos_c: float,
    z_interp: str,
) -> np.ndarray:
    depth = strip.shape[0]
    i0 = math.floor(pos_c)
    frac = pos_c - i0
    if frac <= 1e-7 or depth == 1:
        return strip[min(i0, depth - 1)]
    if frac >= 1.0 - 1e-7:
        return strip[min(i0 + 1, depth - 1)]
    if z_interp == "linear":
        i1 = min(i0 + 1, depth - 1)
        return strip[i0] * (1.0 - frac) + strip[i1] * frac
    im1 = max(0, i0 - 1)
    ip1 = min(depth - 1, i0 + 1)
    ip2 = min(depth - 1, i0 + 2)
    t = float(frac)
    t2 = t * t
    t3 = t2 * t
    if z_interp == "catmull_rom":
        w_m1 = -0.5 * t + t2 - 0.5 * t3
        w_0 = 1.0 - 2.5 * t2 + 1.5 * t3
        w_p1 = 0.5 * t + 2.0 * t2 - 1.5 * t3
        w_p2 = -0.5 * t2 + 0.5 * t3
        return w_m1 * strip[im1] + w_0 * strip[i0] + w_p1 * strip[ip1] + w_p2 * strip[ip2]
    assert coeffs is not None
    omt = 1.0 - t
    b_m1 = (omt * omt * omt) / 6.0
    b_0 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    b_p1 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    b_p2 = t3 / 6.0
    return b_m1 * coeffs[im1] + b_0 * coeffs[i0] + b_p1 * coeffs[ip1] + b_p2 * coeffs[ip2]


def _eval_z_interp_field(
    strip: np.ndarray,
    coeffs: np.ndarray | None,
    pos_c: np.ndarray,
    z_interp: str,
) -> np.ndarray:
    depth, rows_n, width = strip.shape
    if depth == 1:
        return strip[0]
    i0 = np.floor(pos_c).astype(np.int64)
    t = (pos_c - i0).astype(np.float32)
    rr = np.arange(rows_n)[:, None]
    cc = np.arange(width)[None, :]
    if z_interp == "linear":
        i1 = np.minimum(i0 + 1, depth - 1)
        return strip[i0, rr, cc] * (1.0 - t) + strip[i1, rr, cc] * t
    im1 = np.maximum(i0 - 1, 0)
    ip1 = np.minimum(i0 + 1, depth - 1)
    ip2 = np.minimum(i0 + 2, depth - 1)
    t2 = t * t
    t3 = t2 * t
    if z_interp == "catmull_rom":
        w_m1 = -0.5 * t + t2 - 0.5 * t3
        w_0 = 1.0 - 2.5 * t2 + 1.5 * t3
        w_p1 = 0.5 * t + 2.0 * t2 - 1.5 * t3
        w_p2 = -0.5 * t2 + 0.5 * t3
        return (
            w_m1 * strip[im1, rr, cc]
            + w_0 * strip[i0, rr, cc]
            + w_p1 * strip[ip1, rr, cc]
            + w_p2 * strip[ip2, rr, cc]
        )
    assert coeffs is not None
    omt = 1.0 - t
    b_m1 = (omt * omt * omt) * (1.0 / 6.0)
    b_0 = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0)
    b_p1 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0)
    b_p2 = t3 * (1.0 / 6.0)
    return (
        b_m1 * coeffs[im1, rr, cc]
        + b_0 * coeffs[i0, rr, cc]
        + b_p1 * coeffs[ip1, rr, cc]
        + b_p2 * coeffs[ip2, rr, cc]
    )


def _resample_stack_along_z_offsets(
    stack: np.ndarray,
    in_offsets: list[int],
    out_offsets: list[int] | list[float],
    dz_full: np.ndarray | None = None,
    *,
    band_rows: int = BAND_ROWS,
    z_interp: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """Resample ``stack[Z, H, W]`` along depth at ``out_off + dz_full``.

    Supports ``z_interp="linear"`` (legacy default), ``"cubic"`` (order=3 B-spline along Z,
    preserving 99.1% of ``|dCT/dz|``), and ``"catmull_rom"`` (local 4-tap cubic convolution).
    Returns ``(resampled_uint8_stack, in_bounds_all_layers_mask)``.
    """
    interp_mode = _validate_z_interp(z_interp)
    depth, height, width = stack.shape
    if depth < 1:
        raise ValueError("stack must have depth >= 1")
    off0 = float(in_offsets[0])
    if depth > 1:
        steps = np.diff(in_offsets)
        if not np.all(steps == 1):
            raise ValueError(f"in_offsets must be contiguous unit-step integers, got {in_offsets}")
    out_z = len(out_offsets)
    out = np.zeros((out_z, height, width), dtype=np.uint8)
    in_bounds = np.ones((height, width), dtype=bool)
    max_idx = float(depth - 1)
    dz_arr = None if dz_full is None else np.asarray(dz_full, dtype=np.float32)

    for r0 in range(0, height, max(1, int(band_rows))):
        r1 = min(height, r0 + max(1, int(band_rows)))
        strip = np.asarray(stack[:, r0:r1, :], dtype=np.float32)
        coeffs = (
            ndimage.spline_filter1d(strip, order=3, axis=0, mode="nearest")
            if (interp_mode == "cubic" and depth > 1)
            else None
        )
        dz_strip = None if dz_arr is None else dz_arr[r0:r1]
        for k_out, o_val in enumerate(out_offsets):
            pos = (float(o_val) - off0) if dz_strip is None else ((float(o_val) - off0) + dz_strip)
            if dz_strip is None:
                if pos < 0.0 or pos > max_idx:
                    in_bounds[r0:r1] = False
                pos_c = min(max(pos, 0.0), max_idx)
                val = _eval_z_interp_scalar(strip, coeffs, pos_c, interp_mode)
            else:
                in_bounds[r0:r1] &= (pos >= -1e-5) & (pos <= max_idx + 1e-5)
                pos_c = np.clip(pos, 0.0, max_idx)
                val = _eval_z_interp_field(strip, coeffs, pos_c, interp_mode)
            out[k_out, r0:r1, :] = np.rint(np.clip(val, 0.0, 255.0)).astype(np.uint8)
    return out, in_bounds


def refine_surface_stack(
    stack: np.ndarray,
    good: np.ndarray,
    *,
    offsets: list[int] | None = None,
    out_offsets: list[int] | None = None,
    max_shift: int = 4,
    target_peak_offset: float = 0.0,
    block_px: int = 64,
    min_block_support: float = 0.25,
    smooth_lambda: float = 0.35,
    anchor_lambda: float = 0.08,
    barrier_lambda: float = 1.5,
    max_block_step: float = 2.0,
    jump_penalty: float = 10.0,
    gaussian_sigma_blocks: float = 1.0,
    bp_iterations: int = 24,
    band_rows: int = BAND_ROWS,
    pixel_um: float = 9.362,
    z_interp: str = "linear",
) -> dict[str, Any]:
    """Refine a rendered CT surface stack by snapping smoothly onto the local papyrus z-peak."""
    in_off = _default_offsets(stack.shape[0]) if offsets is None else [int(v) for v in offsets]
    dst_off = list(in_off) if out_offsets is None else [int(v) for v in out_offsets]
    pre_metrics = flat_sheet_quality_metrics(
        stack, good, offsets=in_off, pixel_um=pixel_um, block_px=block_px
    )
    est = estimate_zpeak_offset_field(
        stack,
        good,
        offsets=in_off,
        max_shift=max_shift,
        target_peak_offset=target_peak_offset,
        block_px=block_px,
        min_block_support=min_block_support,
        smooth_lambda=smooth_lambda,
        anchor_lambda=anchor_lambda,
        barrier_lambda=barrier_lambda,
        max_block_step=max_block_step,
        jump_penalty=jump_penalty,
        gaussian_sigma_blocks=gaussian_sigma_blocks,
        bp_iterations=bp_iterations,
    )
    if max_shift == 0 and dst_off == in_off:
        refined = np.asarray(stack, dtype=np.uint8).copy()
        in_bounds = np.ones(good.shape, dtype=bool)
    else:
        refined, in_bounds = _resample_stack_along_z_offsets(
            stack, in_off, dst_off, est["dz_full"], band_rows=band_rows, z_interp=z_interp
        )
    refined_good = np.asarray(good, dtype=bool) & in_bounds
    good_n = int(np.asarray(good, dtype=bool).sum())
    clamped_frac = (
        round(float((np.asarray(good, dtype=bool) & ~in_bounds).sum()) / good_n, 6) if good_n else 0.0
    )
    post_metrics = flat_sheet_quality_metrics(
        refined, good, offsets=dst_off, pixel_um=pixel_um, block_px=block_px
    )
    pre_pk = float(pre_metrics.get("share_peak_within_2") or 0.0)
    post_pk = float(post_metrics.get("share_peak_within_2") or 0.0)
    pre_ct = float(pre_metrics.get("share_contrast_gt_4") or 0.0)
    post_ct = float(post_metrics.get("share_contrast_gt_4") or 0.0)
    pre_off = float(pre_metrics.get("off_sheet_fraction") or 0.0)
    post_off = float(post_metrics.get("off_sheet_fraction") or 0.0)
    return {
        "stack": refined,
        "offsets": dst_off,
        "good": refined_good,
        "clamped_pixel_fraction": clamped_frac,
        "dz_coarse": est["dz_coarse"],
        "dz_full": est["dz_full"],
        "guard": est["guard"],
        "params": est["params"],
        "pre_metrics": pre_metrics,
        "post_metrics": post_metrics,
        "delta_peak_within_2": round(post_pk - pre_pk, 4),
        "delta_contrast_gt_4": round(post_ct - pre_ct, 4),
        "delta_off_sheet_fraction": round(post_off - pre_off, 4),
    }


# ------------------------------------------------------------------------------------------
# Voxel-size scale-matched resampling (exact physical pixel-center mapping & mask preservation)
# ------------------------------------------------------------------------------------------


def map_pixel_src_to_dst(
    row: Any,
    col: Any,
    src_um: float,
    dst_um: float,
) -> tuple[Any, Any]:
    """Map source pixel-center coordinates ``(row, col)`` at ``src_um`` to ``dst_um``."""
    ratio = float(src_um) / float(dst_um)
    return (row + 0.5) * ratio - 0.5, (col + 0.5) * ratio - 0.5


def map_pixel_dst_to_src(
    row: Any,
    col: Any,
    src_um: float,
    dst_um: float,
) -> tuple[Any, Any]:
    """Exact inverse: map destination pixel-center coordinates at ``dst_um`` back to ``src_um``."""
    ratio = float(dst_um) / float(src_um)
    return (row + 0.5) * ratio - 0.5, (col + 0.5) * ratio - 0.5


def scale_matched_shape(
    src_shape: tuple[int, int],
    src_um: float,
    dst_um: float,
    *,
    identity_rtol: float = 1e-6,
) -> tuple[tuple[int, int], tuple[float, float], bool]:
    """Return ``((H_dst, W_dst), (src_box_h, src_box_w), is_identity)`` for exact physical scaling."""
    src_f, dst_f = float(src_um), float(dst_um)
    if not (src_f > 0.0 and dst_f > 0.0):
        raise ValueError(f"voxel sizes must be positive, got src_um={src_um!r}, dst_um={dst_um!r}")
    h_src, w_src = int(src_shape[0]), int(src_shape[1])
    if abs(src_f - dst_f) <= identity_rtol * max(src_f, dst_f):
        return (h_src, w_src), (float(h_src), float(w_src)), True
    scale = src_f / dst_f
    h_dst = max(1, math.floor(h_src * scale + 1e-9))
    w_dst = max(1, math.floor(w_src * scale + 1e-9))
    inv_scale = dst_f / src_f
    box_h = min(float(h_src), h_dst * inv_scale)
    box_w = min(float(w_src), w_dst * inv_scale)
    return (h_dst, w_dst), (box_h, box_w), False


def resample_mask_to_voxel_size(
    mask: np.ndarray,
    src_um: float,
    dst_um: float,
    *,
    identity_rtol: float = 1e-6,
) -> np.ndarray:
    """Conservatively resample a 2D boolean mask from ``src_um`` to ``dst_um``.

    Preserves ``villa@b29f310`` validity boundaries: a destination pixel is valid only if its
    entire filter footprint in ``mask`` is valid (no invalid edge leakage). Exact identity when
    ``src_um == dst_um``.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2D, got {m.shape}")
    (h_dst, w_dst), (box_h, box_w), is_id = scale_matched_shape(
        m.shape, src_um, dst_um, identity_rtol=identity_rtol
    )
    if is_id:
        return m.copy()
    mode = Image.Resampling.BOX if float(dst_um) > float(src_um) else Image.Resampling.BILINEAR
    img = Image.fromarray(m.astype(np.float32), mode="F")
    resized = img.resize((w_dst, h_dst), resample=mode, box=(0.0, 0.0, box_w, box_h))
    return np.asarray(resized, dtype=np.float32) >= 0.999


def resample_surface_stack(
    stack: np.ndarray,
    *,
    src_um: float,
    dst_um: float,
    masks: dict[str, np.ndarray] | None = None,
    offsets: list[int] | None = None,
    out_offsets: list[int] | None = None,
    resample_depth: bool = True,
    identity_rtol: float = 1e-6,
    z_interp: str = "linear",
) -> dict[str, Any]:
    """Resample a ``uint8 [Z, H, W]`` surface stack and masks from ``src_um`` to ``dst_um``.

    Resamples both in-plane ``(Y, X)`` (anti-aliased bicubic with exact pixel-center physical box)
    and along the normal axis ``Z`` (preserving normal orientation and physical depth spacing
    ``k_dst * dst_um``). Returns bit-exact identity when ``src_um == dst_um`` and offsets match.
    """
    if stack.ndim != 3:
        raise ValueError(f"stack must be 3D [Z, H, W], got {stack.shape}")
    depth, h_src, w_src = stack.shape
    in_off = _default_offsets(depth) if offsets is None else [int(v) for v in offsets]
    dst_off = list(in_off) if out_offsets is None else [int(v) for v in out_offsets]
    (h_dst, w_dst), (box_h, box_w), is_id = scale_matched_shape(
        (h_src, w_src), src_um, dst_um, identity_rtol=identity_rtol
    )
    inv_scale = float(dst_um) / float(src_um)
    src_sampled_offsets = (
        [round(float(o) * inv_scale, 6) for o in dst_off] if (resample_depth and not is_id) else [float(o) for o in dst_off]
    )
    depth_in_bounds = all(in_off[0] - 1e-5 <= o <= in_off[-1] + 1e-5 for o in src_sampled_offsets)

    if is_id:
        if dst_off == in_off:
            z_stack = np.asarray(stack, dtype=np.uint8).copy()
        elif all(o in in_off for o in dst_off):
            idx = [in_off.index(o) for o in dst_off]
            z_stack = np.ascontiguousarray(stack[idx], dtype=np.uint8)
        else:
            z_stack, _ = _resample_stack_along_z_offsets(stack, in_off, dst_off)
        out_masks = {k: np.asarray(v, dtype=bool).copy() for k, v in (masks or {}).items()}
        return {
            "stack": z_stack,
            "masks": out_masks,
            "offsets": dst_off,
            "meta": {
                "src_um": float(src_um),
                "dst_um": float(dst_um),
                "scale_factor": 1.0,
                "src_shape": [h_src, w_src],
                "dst_shape": [h_dst, w_dst],
                "src_box_hw": [box_h, box_w],
                "out_offsets": dst_off,
                "src_sampled_offsets": src_sampled_offsets,
                "resample_depth": bool(resample_depth),
                "depth_in_bounds": bool(depth_in_bounds),
                "is_identity": True,
            },
        }

    # Step 1: depth resampling along normal axis (preserving normal orientation)
    if resample_depth and not is_id:
        z_stack, _ = _resample_stack_along_z_offsets(stack, in_off, src_sampled_offsets, z_interp=z_interp)
    elif dst_off != in_off:
        z_stack, _ = _resample_stack_along_z_offsets(stack, in_off, dst_off, z_interp=z_interp)
    else:
        z_stack = np.asarray(stack, dtype=np.uint8)

    # Step 2: in-plane (Y, X) scale-matched resampling
    if is_id:
        xy_stack = z_stack
    else:
        xy_stack = np.empty((z_stack.shape[0], h_dst, w_dst), dtype=np.uint8)
        crop_box = (0.0, 0.0, box_w, box_h)
        for k in range(z_stack.shape[0]):
            im = Image.fromarray(z_stack[k], mode="L")
            xy_stack[k] = np.asarray(
                im.resize((w_dst, h_dst), resample=Image.Resampling.BICUBIC, box=crop_box),
                dtype=np.uint8,
            )

    out_masks = {
        k: resample_mask_to_voxel_size(v, src_um, dst_um, identity_rtol=identity_rtol)
        for k, v in (masks or {}).items()
    }
    return {
        "stack": xy_stack,
        "masks": out_masks,
        "offsets": dst_off,
        "meta": {
            "src_um": float(src_um),
            "dst_um": float(dst_um),
            "scale_factor": round(float(src_um) / float(dst_um), 8),
            "src_shape": [h_src, w_src],
            "dst_shape": [h_dst, w_dst],
            "src_box_hw": [round(box_h, 6), round(box_w, 6)],
            "out_offsets": dst_off,
            "src_sampled_offsets": src_sampled_offsets,
            "resample_depth": bool(resample_depth),
            "depth_in_bounds": bool(depth_in_bounds),
            "is_identity": False,
        },
    }


def resample_map_to_source(
    prob_dst: np.ndarray,
    src_shape: tuple[int, int],
    *,
    src_um: float,
    dst_um: float,
    src_mask: np.ndarray | None = None,
    identity_rtol: float = 1e-6,
) -> np.ndarray:
    """Map a float probability raster at ``dst_um`` back onto native ``src_shape`` at ``src_um``."""
    arr = np.asarray(prob_dst, dtype=np.float32)
    h_src, w_src = int(src_shape[0]), int(src_shape[1])
    _, _, is_id = scale_matched_shape((h_src, w_src), src_um, dst_um, identity_rtol=identity_rtol)
    if is_id and arr.shape == (h_src, w_src):
        out = arr.copy()
    else:
        h_dst, w_dst = arr.shape
        r_dst, c_dst = map_pixel_src_to_dst(
            np.arange(h_src, dtype=np.float64),
            np.arange(w_src, dtype=np.float64),
            src_um,
            dst_um,
        )
        r_dst = np.clip(r_dst, 0.0, max(h_dst - 1, 0))
        c_dst = np.clip(c_dst, 0.0, max(w_dst - 1, 0))
        r0 = np.floor(r_dst).astype(np.int64)
        c0 = np.floor(c_dst).astype(np.int64)
        r1 = np.minimum(r0 + 1, h_dst - 1)
        c1 = np.minimum(c0 + 1, w_dst - 1)
        fr = (r_dst - r0).astype(np.float32)[:, None]
        fc = (c_dst - c0).astype(np.float32)[None, :]
        # Separable 1D-then-1D bilinear keeps peak RAM small for large rasters
        interp_c = arr[:, c0] * (1.0 - fc) + arr[:, c1] * fc
        out = (interp_c[r0, :] * (1.0 - fr) + interp_c[r1, :] * fr).astype(np.float32)
    np.clip(out, 0.0, 1.0, out=out)
    if src_mask is not None:
        out *= np.asarray(src_mask, dtype=bool)
    return out


# ------------------------------------------------------------------------------------------
# Local sheet curvature & umbilicus/centroid normal-orientation consistency
# ------------------------------------------------------------------------------------------


def is_published_umbilicus_payload(payload: dict[str, Any]) -> bool:
    """Return False when an umbilicus JSON was estimated from a level-5 outline centroid."""
    meta = payload.get("metadata")
    if isinstance(meta, dict):
        src = str(meta.get("source") or "").lower()
        if "centroid" in src or "no published umbilicus" in src:
            return False
    return bool(payload.get("control_points"))


def analyze_normal_consistency(
    mesh: tifxyz.Tifxyz,
    axis,
    *,
    sign: int | None = None,
    has_published_umbilicus: bool | None = None,
    uncertain_axis_threshold: float = 0.85,
    curvature_step: int | None = None,
) -> dict[str, Any]:
    """Assess normal orientation consistency against both scroll axis and local sheet curvature.

    Positive Weingarten mean curvature ``H > 0`` means the sheet is concave toward ``+normal``
    (the expected inner/recto side of a cylindrically rolled papyrus wrap).
    """
    eff_sign = normal_sign(mesh, axis) if sign is None else int(sign)
    if eff_sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {eff_sign!r}")

    xyz = np.asarray(mesh.xyz, dtype=np.float64)
    valid = np.asarray(mesh.valid, dtype=bool)
    gh, gw = valid.shape
    t_r, t_c, known = tifxyz.node_tangents(mesh.xyz, valid)
    n = np.cross(t_r, t_c, axis=0) * eff_sign
    n_len = np.linalg.norm(n, axis=0)
    n_ok = known & (n_len > 1e-9)
    n = np.divide(n, n_len, out=np.zeros_like(n), where=n_ok)

    if n_ok.any():
        px, py, pz = xyz[0, n_ok], xyz[1, n_ok], xyz[2, n_ok]
        nx, ny = n[0, n_ok], n[1, n_ok]
        ax, ay = axis(pz)
        dx, dy = ax - px, ay - py
        r_len = np.hypot(dx, dy)
        n_xy_len = np.hypot(nx, ny)
        dot_xy = dx * nx + dy * ny
        towards_frac = float((dot_xy > 0.0).mean())
        cos_ok = (r_len > 1e-6) & (n_xy_len > 1e-6)
        mean_cos = (
            float((dot_xy[cos_ok] / (r_len[cos_ok] * n_xy_len[cos_ok])).mean())
            if cos_ok.any()
            else 0.0
        )
    else:
        towards_frac = 0.0
        mean_cos = 0.0

    # Macro-scale finite-difference step captures scroll winding curvature rather than grid noise
    step = (
        int(curvature_step)
        if curvature_step is not None
        else max(2, min(12, min(gh, gw) // 16))
    )
    if gh <= 2 * step or gw <= 2 * step:
        step = max(1, min(gh - 1, gw - 1) // 2)

    h_vals = np.zeros(0, dtype=np.float64)
    if step >= 1 and gh > 2 * step and gw > 2 * step:
        sc = (slice(step, gh - step), slice(step, gw - step))
        valid2 = (
            n_ok[sc]
            & valid[: gh - 2 * step, step : gw - step]
            & valid[2 * step :, step : gw - step]
            & valid[step : gh - step, : gw - 2 * step]
            & valid[step : gh - step, 2 * step :]
            & valid[: gh - 2 * step, : gw - 2 * step]
            & valid[: gh - 2 * step, 2 * step :]
            & valid[2 * step :, : gw - 2 * step]
            & valid[2 * step :, 2 * step :]
        )
        # Compute macro tangents and second derivatives at the same stride
        tr_m = (xyz[:, 2 * step :, step : gw - step] - xyz[:, : gh - 2 * step, step : gw - step]) / (2.0 * step)
        tc_m = (xyz[:, step : gh - step, 2 * step :] - xyz[:, step : gh - step, : gw - 2 * step]) / (2.0 * step)
        p_rr = (
            xyz[:, 2 * step :, step : gw - step]
            - 2.0 * xyz[:, sc[0], sc[1]]
            + xyz[:, : gh - 2 * step, step : gw - step]
        ) / float(step * step)
        p_cc = (
            xyz[:, step : gh - step, 2 * step :]
            - 2.0 * xyz[:, sc[0], sc[1]]
            + xyz[:, step : gh - step, : gw - 2 * step]
        ) / float(step * step)
        p_rc = (
            xyz[:, 2 * step :, 2 * step :]
            - xyz[:, 2 * step :, : gw - 2 * step]
            - xyz[:, : gh - 2 * step, 2 * step :]
            + xyz[:, : gh - 2 * step, : gw - 2 * step]
        ) / float(4 * step * step)
        nc = n[:, sc[0], sc[1]]
        e_f = np.sum(tr_m * tr_m, axis=0)
        f_f = np.sum(tr_m * tc_m, axis=0)
        g_f = np.sum(tc_m * tc_m, axis=0)
        l_s = np.sum(p_rr * nc, axis=0)
        m_s = np.sum(p_rc * nc, axis=0)
        n_s = np.sum(p_cc * nc, axis=0)
        denom = 2.0 * (e_f * g_f - f_f * f_f)
        ok_h = valid2 & (denom > 1e-6)
        if ok_h.any():
            h_grid = np.divide(e_f * n_s - 2.0 * f_f * m_s + g_f * l_s, denom, out=np.zeros_like(denom), where=ok_h)
            h_vals = h_grid[ok_h]

    if h_vals.size:
        h_med = float(np.median(h_vals))
        lo_q, hi_q = np.percentile(h_vals, [10.0, 90.0])
        trimmed = h_vals[(h_vals >= lo_q) & (h_vals <= hi_q)]
        h_tmean = float(trimmed.mean()) if trimmed.size else h_med
        concave_frac = float((h_vals > 0.0).mean())
        r_eff: float | None = round(1.0 / (2.0 * abs(h_med)), 1) if abs(h_med) > 1e-8 else None
        if abs(h_med) < 5e-5 or 0.42 <= concave_frac <= 0.58:
            curv_pref = "flat_ambiguous"
        elif h_med > 0.0 and concave_frac > 0.58:
            curv_pref = "fwd"
        elif h_med < 0.0 and concave_frac < 0.42:
            curv_pref = "rev"
        else:
            curv_pref = "ambiguous"
    else:
        h_med = 0.0
        h_tmean = 0.0
        concave_frac = 0.5
        r_eff = None
        curv_pref = "ambiguous"

    reasons: list[str] = []
    if has_published_umbilicus is False:
        reasons.append("no_published_umbilicus")
    if towards_frac < float(uncertain_axis_threshold):
        reasons.append(f"axis_towards_fraction={towards_frac:.3f}<{uncertain_axis_threshold:.2f}")
    if curv_pref == "rev":
        reasons.append("curvature_prefers_reversed_normal")

    return {
        "normal_sign": eff_sign,
        "has_published_umbilicus": has_published_umbilicus,
        "axis_towards_fraction": round(towards_frac, 4),
        "axis_mean_cos": round(mean_cos, 4),
        "curvature_step_nodes": int(step),
        "curvature_nodes_evaluated": int(h_vals.size),
        "mean_curvature_median": round(h_med, 7),
        "mean_curvature_trimmed_mean": round(h_tmean, 7),
        "effective_radius_voxels": r_eff,
        "concave_towards_normal_fraction": round(concave_frac, 4),
        "curvature_preferred_polarity": curv_pref,
        "normal_uncertain": bool(reasons),
        "uncertainty_reasons": reasons,
    }


def verify_candidate_polarity(
    polarity: str,
    consistency: dict[str, Any] | None,
) -> dict[str, Any]:
    """Cross-check a candidate window's passing polarity against axis and local sheet curvature."""
    if polarity not in ("fwd", "rev"):
        raise ValueError(f"polarity must be 'fwd' or 'rev', got {polarity!r}")
    if not consistency:
        return {
            "candidate_polarity": polarity,
            "agrees_with_axis": polarity == "fwd",
            "agrees_with_curvature": None,
            "curvature_preferred_polarity": "unknown",
            "status": "unchecked",
        }
    curv_pref = str(consistency.get("curvature_preferred_polarity", "ambiguous"))
    agrees_axis = polarity == "fwd"
    agrees_curv: bool | None = (curv_pref == polarity) if curv_pref in ("fwd", "rev") else None

    if agrees_axis and agrees_curv is True:
        status = "consistent_both"
    elif (not agrees_axis) and agrees_curv is True:
        status = "curvature_flip_recovered"
    elif agrees_axis and agrees_curv is None:
        status = "consistent_axis_only"
    elif (not agrees_axis) and agrees_curv is None:
        status = "flat_axis_reversed"
    else:
        status = "axis_curvature_conflict"

    return {
        "candidate_polarity": polarity,
        "agrees_with_axis": agrees_axis,
        "agrees_with_curvature": agrees_curv,
        "curvature_preferred_polarity": curv_pref,
        "axis_towards_fraction": consistency.get("axis_towards_fraction"),
        "concave_towards_normal_fraction": consistency.get("concave_towards_normal_fraction"),
        "mean_curvature_median": consistency.get("mean_curvature_median"),
        "has_published_umbilicus": consistency.get("has_published_umbilicus"),
        "normal_uncertain": consistency.get("normal_uncertain"),
        "status": status,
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
    dual_polarity: bool = False,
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
    screen_fwd = bool(n) and (cr == 0 and cf > 0 or (cr > 0 and cf / cr >= screen_ratio))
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
        "screen_pass": screen_fwd,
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
    if dual_polarity:
        ratio_rev: float | str | None = (
            None if not n else (round(cr / cf, 4) if cf else ("inf" if cr else None))
        )
        screen_rev = bool(n) and (cf == 0 and cr > 0 or (cf > 0 and cr / cf >= screen_ratio))
        out["dominant_polarity"] = "fwd" if cf >= cr else "rev"
        out["ratio_rev"] = ratio_rev
        out["screen_pass_rev"] = screen_rev
        out["screen_pass_dual"] = bool(screen_fwd or screen_rev)
        win_rev = [
            {
                **w,
                "polarity": "rev",
                "primary_share": w["share_rev"],
                "control_share": w["share_fwd"],
                "excess": round(w["share_rev"] - w["share_fwd"], 6),
            }
            for w in sorted(windows, key=lambda w: (-(w["share_rev"] - w["share_fwd"]), w["row"], w["col"]))[:10]
        ]
        win_dual = []
        for w in windows:
            pol = "fwd" if w["share_fwd"] >= w["share_rev"] else "rev"
            prim = w["share_fwd"] if pol == "fwd" else w["share_rev"]
            ctrl = w["share_rev"] if pol == "fwd" else w["share_fwd"]
            win_dual.append(
                {
                    **w,
                    "polarity": pol,
                    "primary_share": prim,
                    "control_share": ctrl,
                    "excess": round(prim - ctrl, 6),
                }
            )
        win_dual.sort(key=lambda w: (-w["excess"], w["row"], w["col"]))
        out["best_windows_rev"] = win_rev
        out["best_windows_dual"] = win_dual[:10]
    return out


def format_shift_tag(shift: float) -> str:
    """Format an integer or sub-voxel shift into a clean, filesystem-safe tag (e.g. ``-2``, ``0``, ``+1``, ``-1p5``)."""
    val = float(shift)
    if abs(val) < 1e-6:
        return "0"
    if abs(val - round(val)) <= 1e-6:
        s_int = round(val)
        return f"+{s_int}" if s_int > 0 else str(s_int)
    sign = "+" if val > 0 else "-"
    mag = f"{abs(val):.4f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"{sign}{mag}"


def _canonical_shift_value(shift: float) -> int | float:
    val = float(shift)
    if abs(val - round(val)) <= 1e-6:
        return round(val)
    return round(val, 4)


def slice_stack_at_shift(
    stack: np.ndarray,
    offsets: list[int] | None,
    shift: float,
    *,
    model_depth: int = 17,
    band_rows: int = BAND_ROWS,
    z_interp: str = "linear",
) -> np.ndarray:
    """Extract a ``[model_depth, H, W]`` uint8 sub-stack centered at ``shift`` voxels along the normal.

    Preserves bit-exact zero-interpolation slicing for integer shifts (including ``villa@b29f310``
    parity at ``shift=0``) and supports ``z_interp="linear"|"cubic"|"catmull_rom"`` for fractional shifts.
    """
    interp_mode = _validate_z_interp(z_interp)
    if stack.ndim != 3:
        raise ValueError(f"stack must be 3D [Z, H, W], got {stack.shape}")
    depth = int(stack.shape[0])
    if model_depth < 1 or model_depth > depth:
        raise ValueError(f"model_depth={model_depth} incompatible with stack depth {depth}")
    in_off = _default_offsets(depth) if offsets is None else [int(v) for v in offsets]
    if len(in_off) != depth:
        raise ValueError(f"offsets length {len(in_off)} != stack depth {depth}")
    half = model_depth // 2
    rel_offs = list(range(-half, -half + model_depth))
    shift_f = float(shift)
    min_req = rel_offs[0] + shift_f
    max_req = rel_offs[-1] + shift_f
    if min_req < in_off[0] - 1e-5 or max_req > in_off[-1] + 1e-5:
        raise ValueError(
            f"shift {shift} requires offsets [{min_req:.2f}, {max_req:.2f}] outside stack [{in_off[0]}, {in_off[-1]}]"
        )
    if abs(shift_f - round(shift_f)) <= 1e-6:
        s_int = round(shift_f)
        if depth <= 1 or np.all(np.diff(in_off) == 1):
            start = in_off.index(rel_offs[0] + s_int)
            return stack[start : start + model_depth]
        idx = [in_off.index(o + s_int) for o in rel_offs]
        return np.ascontiguousarray(stack[idx], dtype=np.uint8)
    target_offs = [float(o) + shift_f for o in rel_offs]
    sub, _ = _resample_stack_along_z_offsets(
        stack, in_off, target_offs, band_rows=band_rows, z_interp=interp_mode
    )
    return sub


def compute_ct_microtopography_diagnostic(
    stack: np.ndarray,
    valid: np.ndarray,
    prob: np.ndarray,
    *,
    offsets: list[int] | None = None,
    ink_threshold: float = 0.60,
    blank_threshold: float = 0.20,
    excl_px: int = 10,
    ring_px: int = 45,
    min_pixels: int = 100,
) -> dict[str, Any]:
    """Purely physical, detector-free CT micro-topography check on high-prob ink vs local blank ring.

    Compares ink pixels (``prob >= ink_threshold``) against nearby blank papyrus
    (``prob <= blank_threshold`` at Euclidean distance ``(excl_px, ring_px]`` from ``prob >= 0.35``)
    to separate subtle carbon-ink micro-relief/crackle (e.g. ``PHerc0846B``: ``|d_core| <= 0.06``,
    ``roughness_d ~ +0.25``) from macro wrap-adhesion/air-gap-closure anomalies.
    """
    if stack.ndim != 3:
        raise ValueError(f"stack must be 3D [Z, H, W], got {stack.shape}")
    depth, height, width = stack.shape
    off = _default_offsets(depth) if offsets is None else [int(v) for v in offsets]
    if len(off) != depth:
        raise ValueError(f"offsets length {len(off)} != stack depth {depth}")
    v = np.asarray(valid, dtype=bool)
    p = np.asarray(prob, dtype=np.float32)
    if v.shape != (height, width) or p.shape != (height, width):
        raise ValueError(f"shape mismatch: stack={stack.shape}, valid={v.shape}, prob={p.shape}")

    ink = (p >= float(ink_threshold)) & v
    seed_mask = p >= 0.35
    if seed_mask.any():
        dist = ndimage.distance_transform_edt(~seed_mask)
        blank = (p <= float(blank_threshold)) & v & (dist > float(excl_px)) & (dist <= float(ring_px))
        if int(blank.sum()) < int(min_pixels):
            blank = (p <= float(blank_threshold)) & v & (dist > float(excl_px))
    else:
        blank = (p <= float(blank_threshold)) & v

    n_ink, n_blk = int(ink.sum()), int(blank.sum())
    if n_ink < int(min_pixels) or n_blk < int(min_pixels):
        return {
            "evaluable": False,
            "n_ink_px": n_ink,
            "n_blank_px": n_blk,
            "blk_peak_offset": None,
            "ct_dipole_core": None,
            "ct_dipole_recto": None,
            "roughness_d": None,
            "air_gap_closure_sigma": None,
            "delta_z_vx": None,
        }

    st_f = np.asarray(stack, dtype=np.float32)
    prof_ink = st_f[:, ink].mean(axis=1)
    prof_blk = st_f[:, blank].mean(axis=1)
    std_blk = st_f[:, blank].std(axis=1) + 1e-6
    d_prof = (prof_ink - prof_blk) / std_blk

    # Locate blank papyrus peak within inner offsets (fallback to full depth for short stacks)
    sm_blk = ndimage.uniform_filter1d(prof_blk, size=min(3, depth))
    lo_search = next((i for i, o in enumerate(off) if o >= -7), 0)
    hi_search = next((i for i in range(depth - 1, -1, -1) if off[i] <= 7), depth - 1)
    if hi_search < lo_search:
        lo_search, hi_search = 0, depth - 1
    pk_idx = int(np.argmax(sm_blk[lo_search : hi_search + 1]) + lo_search)
    pk_off = int(off[pk_idx])

    core_idx = [k for k, o in enumerate(off) if -2 <= (o - pk_off) <= 0]
    recto_idx = [k for k, o in enumerate(off) if 2 <= (o - pk_off) <= 4]
    gap_idx = [k for k, o in enumerate(off) if 2 <= (o - pk_off) <= 6]

    ct_dipole_core = round(float(np.mean(d_prof[core_idx])), 4) if core_idx else None
    ct_dipole_recto = round(float(np.mean(d_prof[recto_idx])), 4) if recto_idx else None
    if gap_idx:
        gap_k = gap_idx[int(np.argmin(prof_blk[gap_idx]))]
        air_gap_closure = round(float(d_prof[gap_k]), 4)
        air_gap_rel_off = int(off[gap_k] - pk_off)
    else:
        air_gap_closure = None
        air_gap_rel_off = None

    # Local 7x7 roughness std at blank surface peak layer
    s0 = st_f[pk_idx]
    lm = ndimage.uniform_filter(s0, size=7)
    lstd = np.sqrt(np.maximum(ndimage.uniform_filter(s0 * s0, size=7) - lm * lm, 0.0))
    rough_d = round(
        float((lstd[ink].mean() - lstd[blank].mean()) / (float(lstd[blank].std()) + 1e-6)),
        4,
    )

    # Pixel-wise 3-layer smoothed CT peak offset delta (ink - blank)
    if depth >= 5:
        sm3 = (st_f[:-2] + st_f[1:-1] + st_f[2:]) / 3.0
        off_mid = np.asarray(off[1:-1], dtype=np.float32)
        p_off = off_mid[np.argmax(sm3, axis=0)]
    else:
        off_arr = np.asarray(off, dtype=np.float32)
        p_off = off_arr[np.argmax(st_f, axis=0)]
    delta_z_vx = round(float(p_off[ink].mean() - p_off[blank].mean()), 4)

    dipole_by_rel = {
        str(int(off[k] - pk_off)): round(float(d_prof[k]), 4)
        for k in range(depth)
        if -4 <= (off[k] - pk_off) <= 4
    }
    return {
        "evaluable": True,
        "n_ink_px": n_ink,
        "n_blank_px": n_blk,
        "blk_peak_offset": pk_off,
        "ct_dipole_core": ct_dipole_core,
        "ct_dipole_recto": ct_dipole_recto,
        "roughness_d": rough_d,
        "air_gap_closure_sigma": air_gap_closure,
        "air_gap_rel_offset": air_gap_rel_off,
        "delta_z_vx": delta_z_vx,
        "dipole_by_rel_offset": dipole_by_rel,
    }


def fuse_probability_maps(
    prob_maps: Sequence[np.ndarray],
    *,
    method: str = "auto",
) -> tuple[np.ndarray, str]:
    """Fuse probability rasters across multiple checkpoints (median for >=3, mean for 2)."""
    if not prob_maps:
        raise ValueError("prob_maps must be non-empty")
    arrs = [np.asarray(p, dtype=np.float32) for p in prob_maps]
    shape0 = arrs[0].shape
    for idx, arr in enumerate(arrs[1:], 1):
        if arr.shape != shape0:
            raise ValueError(f"prob_maps[{idx}] shape {arr.shape} != {shape0}")
    m = str(method).strip().lower()
    if m == "auto":
        if len(arrs) == 1:
            return np.clip(arrs[0].copy(), 0.0, 1.0), "single"
        eff = "median" if len(arrs) >= 3 else "mean"
    elif m in ("median", "mean", "geom_mean"):
        eff = m
    else:
        raise ValueError(f"Unsupported fusion method {method!r}; expected auto, median, mean, or geom_mean")

    stacked = np.stack(arrs, axis=0)
    if eff == "median":
        fused = np.median(stacked, axis=0).astype(np.float32)
    elif eff == "mean":
        fused = np.mean(stacked, axis=0, dtype=np.float64).astype(np.float32)
    else:
        fused = np.power(np.prod(np.clip(stacked, 1e-6, 1.0), axis=0, dtype=np.float64), 1.0 / len(arrs)).astype(
            np.float32
        )
    np.clip(fused, 0.0, 1.0, out=fused)
    return fused, eff


def extract_window_crop(
    raster: np.ndarray,
    *,
    row: int,
    col: int,
    region_r0: int = 0,
    region_c0: int = 0,
    window_px: int = 2136,
    pad_value: float = 0,
) -> np.ndarray:
    """Extract an exact ``(window_px, window_px)`` window anchored at mesh ``(row, col)``."""
    arr = np.asarray(raster)
    if arr.ndim != 2:
        raise ValueError(f"raster must be 2D, got {arr.shape}")
    h, w = arr.shape
    win = int(window_px)
    out = np.full((win, win), pad_value, dtype=arr.dtype)
    rel_r0 = int(row) - int(region_r0)
    rel_c0 = int(col) - int(region_c0)
    src_r0 = max(0, rel_r0)
    src_c0 = max(0, rel_c0)
    src_r1 = min(h, rel_r0 + win)
    src_c1 = min(w, rel_c0 + win)
    if src_r1 <= src_r0 or src_c1 <= src_c0:
        return out
    dst_r0 = src_r0 - rel_r0
    dst_c0 = src_c0 - rel_c0
    out[dst_r0 : dst_r0 + (src_r1 - src_r0), dst_c0 : dst_c0 + (src_c1 - src_c0)] = arr[src_r0:src_r1, src_c0:src_c1]
    return out


def window_components_stats(
    prob: np.ndarray,
    mask: np.ndarray,
    *,
    threshold: float = 0.60,
    min_px: int = 500,
) -> dict[str, int]:
    """Count connected components above ``threshold`` with at least ``min_px`` pixels inside ``mask``."""
    binary = (np.asarray(prob) >= float(threshold)) & np.asarray(mask, dtype=bool)
    if not binary.any():
        return {"count": 0, "px": 0, "largest_px": 0}
    labeled, n = ndimage.label(binary)
    if n == 0:
        return {"count": 0, "px": 0, "largest_px": 0}
    sizes = np.bincount(labeled.ravel())[1:]
    big = sizes[sizes >= int(min_px)]
    if big.size == 0:
        return {"count": 0, "px": 0, "largest_px": 0}
    return {"count": int(big.size), "px": int(big.sum()), "largest_px": int(big.max())}


def _safe_ratio(a: float, b: float) -> float | str | None:
    if a <= 0.0 and b <= 0.0:
        return None
    if b <= 0.0:
        return "inf"
    return round(float(a / b), 4)


def window_probability_stats(
    prob: np.ndarray,
    mask: np.ndarray,
    *,
    thresholds: tuple[float, ...] = (0.35, 0.50, 0.60, 0.65),
    component_threshold: float = 0.60,
    component_min_px: int = 500,
) -> dict[str, Any]:
    """Compute un-censored per-window probability statistics inside ``mask``."""
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n == 0:
        out: dict[str, Any] = {
            "interior_px": 0,
            "mean": None,
            "p95": None,
            "p99": None,
            "max": None,
            "components_500px_ge_0p60": {"count": 0, "px": 0, "largest_px": 0},
        }
        for th in thresholds:
            tag = f"{th:.2f}".replace(".", "p")
            out[f"share_ge_{tag}"] = None
            out[f"positive_px_{tag}"] = 0
        return out
    vals = np.asarray(prob, dtype=np.float32)[m]
    out = {
        "interior_px": n,
        "mean": round(float(vals.mean()), 6),
        "p95": round(float(np.percentile(vals, 95)), 6),
        "p99": round(float(np.percentile(vals, 99)), 6),
        "max": round(float(vals.max()), 6),
        "components_500px_ge_0p60": window_components_stats(
            prob, m, threshold=component_threshold, min_px=component_min_px
        ),
    }
    for th in thresholds:
        tag = f"{th:.2f}".replace(".", "p")
        cnt = int((vals >= float(th)).sum())
        out[f"share_ge_{tag}"] = round(cnt / n, 6)
        out[f"positive_px_{tag}"] = cnt
    return out


def window_polarity_stats(
    prob_fwd: np.ndarray,
    prob_rev: np.ndarray,
    mask: np.ndarray,
    *,
    polarity: str = "fwd",
    component_threshold: float = 0.60,
    component_min_px: int = 500,
) -> dict[str, Any]:
    """Compute paired forward/reversed ``@0.35``/``@0.50``/``@0.60``/``@0.65`` & component stats."""
    if polarity not in ("fwd", "rev"):
        raise ValueError(f"polarity must be 'fwd' or 'rev', got {polarity!r}")
    sf = window_probability_stats(
        prob_fwd, mask, component_threshold=component_threshold, component_min_px=component_min_px
    )
    sr = window_probability_stats(
        prob_rev, mask, component_threshold=component_threshold, component_min_px=component_min_px
    )
    n = int(sf["interior_px"])
    if n == 0:
        return {"interior_px": 0, "polarity": polarity, "fwd": sf, "rev": sr}
    f35, r35 = float(sf["share_ge_0p35"]), float(sr["share_ge_0p35"])
    f50, r50 = float(sf["share_ge_0p50"]), float(sr["share_ge_0p50"])
    return {
        "interior_px": n,
        "polarity": polarity,
        "share_fwd@0.35": f35,
        "share_rev@0.35": r35,
        "ratio@0.35": _safe_ratio(f35, r35) if polarity == "fwd" else _safe_ratio(r35, f35),
        "share_fwd@0.50": f50,
        "share_rev@0.50": r50,
        "ratio@0.50": _safe_ratio(f50, r50) if polarity == "fwd" else _safe_ratio(r50, f50),
        "share_fwd@0.60": float(sf["share_ge_0p60"]),
        "share_rev@0.60": float(sr["share_ge_0p60"]),
        "share_fwd@0.65": float(sf["share_ge_0p65"]),
        "share_rev@0.65": float(sr["share_ge_0p65"]),
        "mean_fwd": sf["mean"],
        "mean_rev": sr["mean"],
        "p95_fwd": sf["p95"],
        "p99_fwd": sf["p99"],
        "max_fwd": sf["max"],
        "p95_rev": sr["p95"],
        "p99_rev": sr["p99"],
        "max_rev": sr["max"],
        "components_500px@0.60_fwd": sf["components_500px_ge_0p60"],
        "components_500px@0.60_rev": sr["components_500px_ge_0p60"],
    }


def select_optimal_shift(
    sweep_rows: list[dict[str, Any]],
    margin: int,
    *,
    polarity: str = "fwd",
    max_abs_shift: float | None = None,
    metric_prefix: str = "share",
) -> dict[str, Any]:
    """Select the peak-response depth shift from Gate-1 or fine-focus sweep rows."""
    if polarity not in ("fwd", "rev"):
        raise ValueError(f"polarity must be 'fwd' or 'rev', got {polarity!r}")
    opp = "rev" if polarity == "fwd" else "fwd"
    prim_key = f"{metric_prefix}_{polarity}_{margin}"
    ctrl_key = f"{metric_prefix}_{opp}_{margin}"
    candidates = [
        row
        for row in sweep_rows
        if row.get(prim_key) is not None
        and (max_abs_shift is None or abs(float(row["shift"])) <= float(max_abs_shift) + 1e-6)
    ]
    if not candidates:
        return {"evaluable": False, "polarity": polarity, "best_shift": 0}
    best_row = max(candidates, key=lambda r: (float(r[prim_key]), -abs(float(r["shift"]))))
    best_shift = _canonical_shift_value(best_row["shift"])
    best_share = float(best_row[prim_key])
    ctrl_at_best = float(best_row[ctrl_key]) if best_row.get(ctrl_key) is not None else None
    ctrl_vals = [float(r[ctrl_key]) for r in candidates if r.get(ctrl_key) is not None]
    ctrl_max = max(ctrl_vals) if ctrl_vals else None
    shift0_row = next((r for r in sweep_rows if abs(float(r["shift"])) < 1e-6 and r.get(prim_key) is not None), None)
    shift0_share = float(shift0_row[prim_key]) if shift0_row is not None else None
    return {
        "evaluable": True,
        "polarity": polarity,
        "best_shift": best_shift,
        "best_share": round(best_share, 6),
        "control_share_at_best_shift": round(ctrl_at_best, 6) if ctrl_at_best is not None else None,
        "control_max_share": round(ctrl_max, 6) if ctrl_max is not None else None,
        "shift0_share": round(shift0_share, 6) if shift0_share is not None else None,
        "gain_vs_shift0": round(best_share - shift0_share, 6) if shift0_share is not None else None,
        "ratio_at_best_shift": _safe_ratio(best_share, ctrl_at_best) if ctrl_at_best is not None else None,
    }


def evaluate_gate1(
    sweep_rows: list[dict[str, Any]],
    margin: int,
    *,
    max_abs_peak_shift: int = 2,
    polarity: str = "fwd",
) -> dict[str, Any]:
    """Gate 1: primary-polarity depth-sweep peak lies within ``+-max_abs_peak_shift`` and beats max opposite."""
    if polarity not in ("fwd", "rev"):
        raise ValueError(f"polarity must be 'fwd' or 'rev', got {polarity!r}")
    fwd = [row.get(f"share_fwd_{margin}") for row in sweep_rows]
    rev = [row.get(f"share_rev_{margin}") for row in sweep_rows]
    if not sweep_rows or any(v is None for v in fwd + rev):
        base = {"evaluable": False, "pass": False}
        if polarity == "rev":
            base["polarity"] = "rev"
        return base
    prim = fwd if polarity == "fwd" else rev
    ctrl = rev if polarity == "fwd" else fwd
    best = int(np.argmax(prim))
    peak_shift = _canonical_shift_value(sweep_rows[best]["shift"])
    peak_prim = float(prim[best])
    max_ctrl = float(max(ctrl))
    passed = abs(float(peak_shift)) <= float(max_abs_peak_shift) + 1e-6 and max_ctrl < peak_prim
    if polarity == "fwd":
        return {
            "evaluable": True,
            "forward_peak_shift": peak_shift,
            "forward_peak_share": peak_prim,
            "reversed_max_share": max_ctrl,
            "pass": passed,
        }
    return {
        "evaluable": True,
        "polarity": "rev",
        "forward_peak_shift": peak_shift,
        "forward_peak_share": peak_prim,
        "reversed_max_share": max_ctrl,
        "primary_peak_shift": peak_shift,
        "polarity_peak_shift": _canonical_shift_value(-float(peak_shift)),
        "primary_peak_share": peak_prim,
        "control_max_share": max_ctrl,
        "pass": passed,
    }


def evaluate_gate1_dual(
    sweep_rows: list[dict[str, Any]],
    margin: int,
    *,
    max_abs_peak_shift: int = 2,
) -> dict[str, Any]:
    """Evaluate Gate 1 symmetrically on both ``fwd/rev`` and ``rev/fwd`` polarities.

    Because ``peak_fwd <= max_fwd`` and ``peak_rev <= max_rev``, at most one polarity can ever
    pass Gate 1 on a given window. Returns backward-compatible top-level keys alongside explicit
    ``polarity``, ``fwd``, and ``rev`` evaluations.
    """
    g1_fwd = evaluate_gate1(sweep_rows, margin, max_abs_peak_shift=max_abs_peak_shift, polarity="fwd")
    g1_rev = evaluate_gate1(sweep_rows, margin, max_abs_peak_shift=max_abs_peak_shift, polarity="rev")
    if not g1_fwd.get("evaluable"):
        return {
            "evaluable": False,
            "pass": False,
            "polarity": "fwd",
            "fwd": g1_fwd,
            "rev": g1_rev,
        }
    if g1_fwd["pass"]:
        winning = "fwd"
    elif g1_rev["pass"]:
        winning = "rev"
    else:
        ex_f = float(g1_fwd["forward_peak_share"]) - float(g1_fwd["reversed_max_share"])
        ex_r = float(g1_rev["primary_peak_share"]) - float(g1_rev["control_max_share"])
        winning = "fwd" if ex_f >= ex_r else "rev"

    active = g1_fwd if winning == "fwd" else g1_rev
    peak_shift = _canonical_shift_value(active["forward_peak_shift"])
    peak_prim = float(active["forward_peak_share"])
    max_ctrl = float(active["reversed_max_share"])
    return {
        "evaluable": True,
        "polarity": winning,
        "forward_peak_shift": peak_shift,
        "forward_peak_share": peak_prim,
        "reversed_max_share": max_ctrl,
        "primary_peak_shift": peak_shift,
        "polarity_peak_shift": peak_shift if winning == "fwd" else _canonical_shift_value(-float(peak_shift)),
        "primary_peak_share": peak_prim,
        "control_max_share": max_ctrl,
        "pass": bool(active["pass"]),
        "fwd": g1_fwd,
        "rev": g1_rev,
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


def evaluate_gate2_dual(
    share_fwd: float | None,
    share_rev: float | None,
    *,
    polarity: str = "fwd",
    min_ratio: float = GATE2_RATIO,
) -> dict[str, Any]:
    """Evaluate Gate 2 symmetrically on both polarities, requiring pass on ``polarity``."""
    if polarity not in ("fwd", "rev"):
        raise ValueError(f"polarity must be 'fwd' or 'rev', got {polarity!r}")
    g2_fwd = evaluate_gate2(share_fwd, share_rev, min_ratio=min_ratio)
    g2_rev = evaluate_gate2(share_rev, share_fwd, min_ratio=min_ratio)
    active = g2_fwd if polarity == "fwd" else g2_rev
    prim = share_fwd if polarity == "fwd" else share_rev
    ctrl = share_rev if polarity == "fwd" else share_fwd
    return {
        "polarity": polarity,
        "share_fwd": share_fwd,
        "share_rev": share_rev,
        "primary_share": prim,
        "control_share": ctrl,
        "ratio": active["ratio"],
        "pass": bool(active["pass"]),
        "fwd": g2_fwd,
        "rev": g2_rev,
    }


def build_gates_summary(
    gate1_by_label: dict[str, dict[str, Any]],
    gate2_by_label: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build backward-compatible ``gates_summary.json`` payload with polarity & curvature metadata."""
    summary: dict[str, Any] = {
        "windows": len(gate1_by_label),
        "gate1_pass": 0,
        "gate2_pass": 0,
        "gate1_pass_fwd": 0,
        "gate1_pass_rev": 0,
        "gate2_pass_fwd": 0,
        "gate2_pass_rev": 0,
        "rows": [],
    }
    ordered = sorted(
        gate1_by_label.items(),
        key=lambda kv: (-float(kv[1].get("excess", kv[1].get("difference", 0.0))), kv[0]),
    )
    for label, g1_doc in ordered:
        margin = int(g1_doc["ranked_at_margin"])
        verdict = g1_doc["gate1"][str(margin)]
        polarity = str(verdict.get("polarity", g1_doc.get("polarity", "fwd")))
        passed1 = bool(verdict.get("pass"))
        summary["gate1_pass"] += int(passed1)
        if passed1:
            summary[f"gate1_pass_{polarity}"] += 1
        g2_doc = gate2_by_label.get(label)
        passed2 = bool(g2_doc and g2_doc.get("pass"))
        summary["gate2_pass"] += int(passed2)
        if passed2:
            g2_pol = str(g2_doc.get("polarity", polarity))
            summary[f"gate2_pass_{g2_pol}"] += 1
        row: dict[str, Any] = {
            "label": label,
            "margin": margin,
            "polarity": polarity,
            "gate1": verdict,
            "gate2": g2_doc,
        }
        if "best_shift" in g1_doc:
            row["best_shift"] = g1_doc["best_shift"]
        elif verdict.get("forward_peak_shift") is not None:
            row["best_shift"] = verdict["forward_peak_shift"]
        for opt_key in (
            "primary_model",
            "primary_model_sha256",
            "optimal_shift_map",
            "autofocus",
            "tta_mode",
            "window_stats_shift0",
            "window_stats_best_shift",
            "ct_microtopography",
            "upright_alignment",
        ):
            if opt_key in g1_doc:
                row[opt_key] = g1_doc[opt_key]
        if g2_doc:
            for g2_opt in ("crosschecks", "gate2_at_best_shift"):
                if g2_opt in g2_doc:
                    row[f"gate2_{g2_opt}" if not g2_opt.startswith("gate2_") else g2_opt] = g2_doc[g2_opt]
        if "polarity_verification" in g1_doc:
            row["polarity_verification"] = g1_doc["polarity_verification"]
        elif g2_doc and "polarity_verification" in g2_doc:
            row["polarity_verification"] = g2_doc["polarity_verification"]
        summary["rows"].append(row)
    return summary


# ------------------------------------------------------------------------------------------
# Self-contained Local3DStem2DUNet builder & flat_read (lazy torch import)
# ------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file streamed in 4 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


_sha256_file = sha256_file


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


def _select_inference_weights(
    payload: Any,
    *,
    prefer_container: str | None = None,
) -> tuple[str, dict[str, Any]]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("checkpoint must be a non-empty mapping")
    if prefer_container is not None:
        if isinstance(payload.get(prefer_container), dict) and payload[prefer_container]:
            return prefer_container, payload[prefer_container]
        raise ValueError(f"checkpoint missing requested weight container {prefer_container!r}")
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
    prefer_container: str | None = None,
) -> dict[str, Any]:
    """Load and verify a ``vesuvius_unet_3d_stem_2d`` checkpoint (lazy torch import)."""
    import torch

    path = Path(checkpoint)
    observed = sha256_file(path)
    if expected_sha256 is not None:
        expected_norm = str(expected_sha256).strip().lower()
        if observed != expected_norm:
            raise RuntimeError(f"checkpoint hash {observed} != pinned {expected_norm}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    container, state = _select_inference_weights(payload, prefer_container=prefer_container)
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


def load_reader_v4(checkpoint: Path, *, device: str = "cpu") -> dict[str, Any]:
    return load_flat_model(checkpoint, READER_V4_SHA256, device=device)


def load_argus_ik_clean(checkpoint: Path, *, device: str = "cpu") -> dict[str, Any]:
    return load_flat_model(checkpoint, ARGUS_V3_IK_CLEAN_SHA256, device=device)


def normalize_robust_torch(x):
    """Exact float64 PyTorch equivalent of ``normalize_robust`` (with PR #2468 guard) for GPU execution."""
    import torch

    v = x.reshape(-1).double()
    std_pre = v.std(unbiased=False)
    q = torch.quantile(v, torch.tensor([0.01, 0.99], dtype=torch.float64, device=v.device))
    lo, hi = q[0], q[1]
    span = (hi - lo).abs()
    v = v.clamp(lo, hi)
    med = torch.quantile(v, 0.5)
    scaled = 1.4826 * torch.quantile((v - med).abs(), 0.5)
    use_mad = (
        torch.isfinite(scaled)
        and (scaled >= 1e-6)
        and ((scaled >= 0.05 * span) or not (torch.isfinite(std_pre) and (std_pre.abs() > scaled)))
    )
    if not bool(use_mad):
        candidates = [c for c in (std_pre.abs(), span / 2.0) if torch.isfinite(c) and c >= 1e-6]
        scaled = candidates[0] if candidates else torch.tensor(1.0, dtype=torch.float64, device=v.device)
    out = ((v - med) / scaled).float().reshape(x.shape)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------------------------------
# Upright scroll-axis UV rotation before flat inference (ScrollPrize/villa PR #2664)
# ------------------------------------------------------------------------------------------


def _eval_upright_angles(
    z: np.ndarray,
    valid: np.ndarray,
    angles: np.ndarray,
    *,
    min_valid_grad: int = 50,
) -> list[tuple[float, float, float, float]]:
    zf = np.where(valid, z, 0.0).astype(np.float64, copy=False)
    vf = valid.astype(np.float64, copy=False)
    scored: list[tuple[float, float, float, float]] = []
    for raw_a in angles:
        angle = float(((float(raw_a) + 180.0) % 360.0) - 180.0)
        zr = ndimage.rotate(zf, angle, reshape=True, order=1, mode="constant", cval=0.0)
        vr = ndimage.rotate(vf, angle, reshape=True, order=1, mode="constant", cval=0.0) > 0.99
        gy, gx = np.gradient(np.where(vr, zr, np.nan))
        ok = np.isfinite(gy) & np.isfinite(gx)
        if int(ok.sum()) < int(min_valid_grad):
            continue
        down = float(np.median(gy[ok]))
        side = float(np.median(np.abs(gx[ok])))
        scored.append((down - 2.0 * side, angle, down, side))
    return scored


VALID_UPRIGHT_CONVENTIONS = ("pos_z_down", "neg_z_down")


def estimate_upright_angle(
    mesh: tifxyz.Tifxyz,
    *,
    step_deg: float = 1.0,
    min_valid_grad: int = 50,
    convention: str = "pos_z_down",
) -> dict[str, Any]:
    """Estimate in-plane angle (deg, for ``scipy.ndimage.rotate``) aligning scroll axis down rows.

    - ``convention="pos_z_down"`` (PR #2664 legacy default): makes ``+z`` run down rows.
    - ``convention="neg_z_down"``: makes ``-z`` run down rows (matching awarded ``PHerc0846B``
      native ``0°`` upright Greek text orientation).
    """
    conv = str(convention).strip().lower()
    if conv not in VALID_UPRIGHT_CONVENTIONS:
        raise ValueError(f"Unsupported upright convention {convention!r}; expected one of {VALID_UPRIGHT_CONVENTIONS}")
    step = float(step_deg)
    if step <= 0.0 or step > 90.0:
        raise ValueError(f"step_deg must be in (0, 90], got {step_deg!r}")
    z_raw = np.asarray(mesh.xyz[2], dtype=np.float64)
    z = -z_raw if conv == "neg_z_down" else z_raw
    valid = villa_node_valid(mesh)
    if int(valid.sum()) < max(16, int(min_valid_grad)):
        raise ValueError("too few valid grid points to estimate the surface orientation")

    max_side = max(z.shape)
    if max_side <= 128 or step >= 5.0:
        scored = _eval_upright_angles(z, valid, np.arange(-180.0, 180.0, step), min_valid_grad=min_valid_grad)
    else:
        ds = max(1, max_side // 96)
        coarse_step = max(step, 3.0)
        coarse = _eval_upright_angles(
            z[::ds, ::ds],
            valid[::ds, ::ds],
            np.arange(-180.0, 180.0, coarse_step),
            min_valid_grad=max(16, min_valid_grad // (ds * ds)),
        )
        if not coarse:
            coarse = _eval_upright_angles(z, valid, np.arange(-180.0, 180.0, 5.0), min_valid_grad=min_valid_grad)
        coarse.sort(key=lambda item: item[0], reverse=True)
        centers: list[float] = []
        for _, ang, _, _ in coarse:
            if all(abs(((ang - c + 180.0) % 360.0) - 180.0) >= 20.0 for c in centers):
                centers.append(ang)
            if len(centers) >= 2:
                break
        fine_set: set[float] = set()
        span_deg = max(8.0, 2.5 * coarse_step)
        n_half = math.ceil(span_deg / step)
        for c in centers:
            base = round(c / step) * step
            for k in range(-n_half, n_half + 1):
                a = ((base + k * step + 180.0) % 360.0) - 180.0
                fine_set.add(round(a, 6))
        scored = _eval_upright_angles(
            z, valid, np.array(sorted(fine_set), dtype=np.float64), min_valid_grad=min_valid_grad
        )

    if not scored:
        raise ValueError("too few valid grid points to estimate the surface orientation")
    _, best_angle, down, side = max(scored, key=lambda item: (item[0], -abs(item[1])))
    if abs(best_angle) < 1e-6 or abs(abs(best_angle) - 180.0) < 1e-6:
        best_angle = 180.0 if abs(abs(best_angle) - 180.0) < 1e-6 else 0.0
    rem90 = abs(best_angle) % 90.0
    off_90 = min(rem90, 90.0 - rem90)
    signed_dz_per_row = -down if conv == "neg_z_down" else down
    return {
        "angle_deg": round(float(best_angle), 4),
        "dz_per_row": round(float(signed_dz_per_row), 4),
        "abs_dz_per_col": round(float(side), 4),
        "off_90_deg": round(float(off_90), 2),
        "convention": conv,
        "is_identity": abs(float(best_angle)) < 1e-6,
    }


def upright_recto_handedness(
    mesh: tifxyz.Tifxyz,
    *,
    normal_sign: int = 1,
    polarity: str = "fwd",
    angle_deg: float = 0.0,
    normal_convention: str = "row_cross_col",
) -> dict[str, Any]:
    """Compute 3D viewing handedness ``det = (u_down x u_right) . n_ink`` of an upright mesh render.

    Matches right-handed recto-side viewing (``det = +1``, e.g. awarded ``PHerc0846B``) vs
    horizontally mirror-reversed verso-side viewing (``det = -1``, requiring pre-inference
    ``np.fliplr`` on the upright CT input stack and mask).

    Because in-plane rotation ``angle_deg`` is a proper ``SO(2)`` transform, ``u_down`` and
    ``u_right`` are rotated consistently with ``scipy.ndimage.rotate(..., angle_deg)`` and
    evaluated directly against ``n_ink = (normal_sign * pol_sign) * raw_normal``.
    """
    sign = int(normal_sign)
    if sign not in (-1, 1):
        raise ValueError(f"normal_sign must be -1 or +1, got {normal_sign!r}")
    pol_raw = str(polarity).strip().lower()
    if pol_raw in ("fwd", "forward"):
        pol_norm = "fwd"
        pol_sign = 1
    elif pol_raw in ("rev", "reverse"):
        pol_norm = "rev"
        pol_sign = -1
    else:
        raise ValueError(f"Unsupported polarity {polarity!r}; expected 'fwd'/'forward' or 'rev'/'reverse'")

    if normal_convention not in tifxyz.NORMAL_CONVENTIONS:
        raise ValueError(f"normal_convention must be one of {tifxyz.NORMAL_CONVENTIONS}")
    t_row, t_col, valid_n = tifxyz.node_tangents(mesh.xyz, mesh.valid)
    first, second = (t_row, t_col) if normal_convention == "row_cross_col" else (t_col, t_row)
    raw_n = np.cross(first, second, axis=0)
    ang = float(angle_deg)
    c = float(special.cosdg(ang))
    s = float(special.sindg(ang))
    # Forward rotate_stack_upright maps p_rot = R(ang) p_orig, so moving +1 along rotated
    # row/col corresponds to dp_orig = R(ang)^T e_row / e_col = (c, -s) / (s, c).
    u_down = c * t_row - s * t_col
    u_right = s * t_row + c * t_col

    mask = (
        np.asarray(valid_n, dtype=bool)
        & np.isfinite(u_down).all(axis=0)
        & np.isfinite(u_right).all(axis=0)
        & np.isfinite(raw_n).all(axis=0)
    )
    if not mask.any():
        raise ValueError("too few valid mesh tangent nodes to compute upright recto handedness")

    ud = u_down[:, mask].astype(np.float64, copy=False)
    ur = u_right[:, mask].astype(np.float64, copy=False)
    rn = raw_n[:, mask].astype(np.float64, copy=False)
    ud_norm = np.linalg.norm(ud, axis=0)
    ur_norm = np.linalg.norm(ur, axis=0)
    rn_norm = np.linalg.norm(rn, axis=0)
    good = (ud_norm > 1e-12) & (ur_norm > 1e-12) & (rn_norm > 1e-12)
    if not good.any():
        raise ValueError("degenerate zero-length mesh tangents while computing upright recto handedness")

    ud_hat = ud[:, good] / ud_norm[good]
    ur_hat = ur[:, good] / ur_norm[good]
    n_ink = (float(sign * pol_sign) * rn[:, good]) / rn_norm[good]
    cross = np.cross(ud_hat, ur_hat, axis=0)
    det_vals = np.einsum("ij,ij->j", cross, n_ink)
    det_med = float(np.median(det_vals))
    return {
        "handedness_det": round(det_med, 6),
        "needs_fliplr": bool(det_med < 0.0),
        "normal_sign": sign,
        "polarity": pol_norm,
        "angle_deg": round(ang, 4),
        "valid_nodes": int(det_vals.size),
    }


def rotate_stack_upright(
    stack: np.ndarray,
    angle_deg: float,
    *,
    masks: dict[str, np.ndarray] | None = None,
    order: int = 1,
    workers: int | None = None,
    flip_h: bool = False,
) -> dict[str, Any]:
    """Rotate a layers-first ``[Z, H, W]`` render (and optional masks) upright by ``angle_deg`` (PR #2664).

    Depth layer order is untouched so ``forward`` / ``reverse`` polarity keeps its exact meaning.
    Zero-padded canvas corners are masked out via the ``> 0.99`` rotated-support threshold.
    When ``flip_h=True``, applies a horizontal flip (``np.fliplr``) after rotation (so the combined
    transform is ``F o R``) to enforce right-handed recto-side viewing (``det = +1``) BEFORE inference.
    Executes GIL-free ``scipy.ndimage.rotate`` concurrently across depth slices when ``workers > 1``
    for bit-identical results at ~6-8x higher throughput on large mega-sheet chunks.
    """
    if stack.ndim != 3:
        raise ValueError(f"stack must be 3D [Z, H, W], got {stack.shape}")
    depth, height, width = stack.shape
    ang = float(angle_deg)
    do_flip = bool(flip_h)
    rot_masks: dict[str, np.ndarray] = {}
    if abs(ang) < 1e-6:
        out_id = np.ascontiguousarray(stack[:, :, ::-1]) if do_flip else stack
        if masks:
            for k, m in masks.items():
                m_bool = np.asarray(m, dtype=bool)
                rot_masks[k] = np.ascontiguousarray(m_bool[:, ::-1]) if do_flip else m_bool.copy()
        return {
            "stack": out_id,
            "masks": rot_masks,
            "meta": {
                "angle_deg": 0.0,
                "orig_shape": [int(height), int(width)],
                "rot_shape": [int(height), int(width)],
                "flip_h": do_flip,
                "is_identity": not do_flip,
            },
        }
    eff_order = int(order)
    if workers is None:
        eff_workers = min(8, os.cpu_count() or 1) if (depth > 1 and height * width >= 256 * 256) else 1
    else:
        eff_workers = max(1, int(workers))

    def _rot_layer(k: int) -> np.ndarray:
        return ndimage.rotate(stack[k], ang, reshape=True, order=eff_order, mode="constant", cval=0)

    first = _rot_layer(0)
    rh, rw = int(first.shape[0]), int(first.shape[1])
    out = np.empty((depth, rh, rw), dtype=stack.dtype)
    out[0] = first
    if depth > 1:
        if eff_workers <= 1 or depth <= 2:
            for k in range(1, depth):
                out[k] = _rot_layer(k)
        else:
            with ThreadPoolExecutor(max_workers=min(eff_workers, depth - 1)) as pool:
                for k, rot_slice in zip(range(1, depth), pool.map(_rot_layer, range(1, depth)), strict=True):
                    out[k] = rot_slice
    if masks:
        mask_items = list(masks.items())
        if eff_workers <= 1 or len(mask_items) <= 1:
            for mk, mv in mask_items:
                m_arr = np.asarray(mv, dtype=np.float32)
                m_rot = ndimage.rotate(m_arr, ang, reshape=True, order=1, mode="constant", cval=0.0)
                rot_masks[mk] = m_rot > 0.99
        else:
            def _rot_mask(item: tuple[str, np.ndarray]) -> tuple[str, np.ndarray]:
                mk, mv = item
                m_arr = np.asarray(mv, dtype=np.float32)
                m_rot = ndimage.rotate(m_arr, ang, reshape=True, order=1, mode="constant", cval=0.0)
                return mk, m_rot > 0.99

            with ThreadPoolExecutor(max_workers=min(eff_workers, len(mask_items))) as pool:
                for mk, m_bool in pool.map(_rot_mask, mask_items):
                    rot_masks[mk] = m_bool
    if do_flip:
        out = np.ascontiguousarray(out[:, :, ::-1])
        for mk in list(rot_masks.keys()):
            rot_masks[mk] = np.ascontiguousarray(rot_masks[mk][:, ::-1])
    return {
        "stack": out,
        "masks": rot_masks,
        "meta": {
            "angle_deg": round(ang, 4),
            "orig_shape": [int(height), int(width)],
            "rot_shape": [rh, rw],
            "flip_h": do_flip,
            "is_identity": False,
        },
    }


def rotate_map_from_upright(
    pred_rot: np.ndarray,
    orig_shape: tuple[int, int],
    angle_deg: float,
    *,
    orig_mask: np.ndarray | None = None,
    clip_prob: bool = True,
    pad_value: float = 0.0,
    flip_h: bool = False,
) -> np.ndarray:
    """Exact inverse of :func:`rotate_stack_upright` mapping upright predictions back to ``orig_shape``.

    When ``flip_h=True``, applies horizontal un-flip first before inverse rotation (``R^-1 o F^-1``),
    matching :func:`rotate_stack_upright`'s forward order ``F o R``.
    """
    arr = np.asarray(pred_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"pred_rot must be 2D, got {arr.shape}")
    if bool(flip_h):
        arr = np.ascontiguousarray(arr[:, ::-1])
    rh, rw = arr.shape
    h, w = int(orig_shape[0]), int(orig_shape[1])
    ang = float(angle_deg)
    if abs(ang) < 1e-6 and (rh, rw) == (h, w):
        out = arr.copy()
    else:
        c = float(special.cosdg(ang))
        s = float(special.sindg(ang))
        inv = np.array([[c, -s], [s, c]], dtype=np.float64)
        offset = (np.array([rh, rw], dtype=np.float64) - 1.0) / 2.0 - inv @ (
            (np.array([h, w], dtype=np.float64) - 1.0) / 2.0
        )
        out = ndimage.affine_transform(
            arr,
            inv,
            offset=offset,
            output_shape=(h, w),
            order=1,
            mode="constant",
            cval=float(pad_value),
        ).astype(np.float32)
    if clip_prob:
        np.clip(out, 0.0, 1.0, out=out)
    if orig_mask is not None:
        m = np.asarray(orig_mask, dtype=bool)
        if clip_prob:
            out *= m
        else:
            out = np.where(m, out, float(pad_value)).astype(np.float32)
    return out


def compute_upright_padded_crop_bounds(
    row: int,
    col: int,
    window_px: int,
    height: int,
    width: int,
    angle_deg: float,
    *,
    read_margin: int = READ_MARGIN_PX,
) -> tuple[int, int, int, int]:
    """Compute parent-mesh crop bounds ``(r0, r1, c0, c1)`` with ``~1.42x`` rotation halo (0 wedges)."""
    ang = float(angle_deg)
    win = int(window_px)
    if abs(ang) <= 1e-6:
        extra_half = 0
    else:
        c = abs(float(special.cosdg(ang)))
        s = abs(float(special.sindg(ang)))
        rot_span = math.ceil(win * (c + s))
        extra_half = math.ceil(0.5 * max(0, rot_span - win)) + 4
    halo = int(read_margin) + extra_half
    r0 = max(0, int(row) - halo)
    c0 = max(0, int(col) - halo)
    r1 = min(int(height), int(row) + win + halo)
    c1 = min(int(width), int(col) + win + halo)
    return r0, r1, c0, c1


def extract_upright_center_crop(
    arr_rot: np.ndarray,
    *,
    orig_shape: tuple[int, int],
    angle_deg: float,
    center_rc_in_orig: tuple[float, float],
    window_px: int,
    pad_value: float = 0,
    flip_h: bool = False,
) -> np.ndarray:
    """Extract an axis-aligned ``(window_px, window_px)`` crop centered at the rotated/flipped window center."""
    arr = np.asarray(arr_rot)
    if arr.ndim != 2:
        raise ValueError(f"arr_rot must be 2D, got {arr.shape}")
    rh, rw = arr.shape
    h, w = int(orig_shape[0]), int(orig_shape[1])
    ang = float(angle_deg)
    win = int(window_px)
    p_orig = np.array([float(center_rc_in_orig[0]), float(center_rc_in_orig[1])], dtype=np.float64)
    if abs(ang) <= 1e-6 and (rh, rw) == (h, w):
        p_rot = p_orig
    else:
        c = float(special.cosdg(ang))
        s = float(special.sindg(ang))
        fwd = np.array([[c, -s], [s, c]], dtype=np.float64)
        p_rot = (np.array([rh, rw], dtype=np.float64) - 1.0) / 2.0 + fwd @ (
            p_orig - (np.array([h, w], dtype=np.float64) - 1.0) / 2.0
        )
    if bool(flip_h):
        p_rot = np.array([p_rot[0], (rw - 1.0) - p_rot[1]], dtype=np.float64)
    r_start = round(float(p_rot[0]) - (win - 1) / 2.0)
    c_start = round(float(p_rot[1]) - (win - 1) / 2.0)
    return extract_window_crop(
        arr,
        row=r_start,
        col=c_start,
        region_r0=0,
        region_c0=0,
        window_px=win,
        pad_value=pad_value,
    )


# ------------------------------------------------------------------------------------------
# 8-way Dihedral (D4) Test-Time Augmentation & Sub-Voxel Local Depth Autofocus
# ------------------------------------------------------------------------------------------

D4_TRANSFORMS: tuple[tuple[int, bool], ...] = (
    (0, False),
    (1, False),
    (2, False),
    (3, False),
    (0, True),
    (1, True),
    (2, True),
    (3, True),
)

TTA_MODES: dict[str, tuple[tuple[int, bool], ...]] = {
    "off": ((0, False),),
    "flip2": ((0, False), (0, True)),
    "rot4": ((0, False), (1, False), (2, False), (3, False)),
    "d4": D4_TRANSFORMS,
}

DEFAULT_AUTOFOCUS_SHIFTS: tuple[float, ...] = (
    -3.0,
    -2.5,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
)


def resolve_tta_transforms(tta: bool | str = False) -> tuple[tuple[int, bool], ...]:
    """Resolve a TTA flag/mode into exact ``(k_rot90, flip_h)`` dihedral group transforms."""
    if isinstance(tta, bool):
        return TTA_MODES["d4"] if tta else TTA_MODES["off"]
    key = str(tta).strip().lower()
    aliases = {
        "": "off",
        "none": "off",
        "false": "off",
        "0": "off",
        "1": "off",
        "off": "off",
        "2": "flip2",
        "flip2": "flip2",
        "4": "rot4",
        "rot4": "rot4",
        "8": "d4",
        "on": "d4",
        "true": "d4",
        "d4": "d4",
    }
    if key not in aliases:
        raise ValueError(f"Unsupported tta mode {tta!r}; expected one of off, flip2, rot4, d4")
    return TTA_MODES[aliases[key]]


def apply_d4_transform_np(arr: np.ndarray, k_rot: int, flip_h: bool) -> np.ndarray:
    """Apply dihedral symmetry ``(k_rot, flip_h)`` on spatial axes ``(-2, -1)`` (depth axis invariant)."""
    out = np.rot90(arr, k=int(k_rot) % 4, axes=(-2, -1)) if (int(k_rot) % 4) else arr
    if flip_h:
        out = np.flip(out, axis=-1)
    return out


def invert_d4_transform_np(arr: np.ndarray, k_rot: int, flip_h: bool) -> np.ndarray:
    """Exact inverse of :func:`apply_d4_transform_np` on spatial axes ``(-2, -1)``."""
    out = np.flip(arr, axis=-1) if flip_h else arr
    k_inv = (-int(k_rot)) % 4
    if k_inv:
        out = np.rot90(out, k=k_inv, axes=(-2, -1))
    return out


def _apply_d4_transform_torch(x, k_rot: int, flip_h: bool):
    import torch

    out = torch.rot90(x, k=int(k_rot) % 4, dims=(-2, -1)) if (int(k_rot) % 4) else x
    if flip_h:
        out = torch.flip(out, dims=(-1,))
    return out


def _invert_d4_transform_torch(y, k_rot: int, flip_h: bool):
    import torch

    out = torch.flip(y, dims=(-1,)) if flip_h else y
    k_inv = (-int(k_rot)) % 4
    if k_inv:
        out = torch.rot90(out, k=k_inv, dims=(-2, -1))
    return out


def _coarse_block_focus_energies(
    prob_stack: np.ndarray,
    valid: np.ndarray,
    *,
    block_px: int,
    prob_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-block mean soft-ink focus energy ``[Bh, Bw, K]`` and valid support ``[Bh, Bw]``."""
    k_count, height, width = prob_stack.shape
    bp = max(1, int(block_px))
    bh = (height + bp - 1) // bp
    bw = (width + bp - 1) // bp
    energies = np.zeros((bh, bw, k_count), dtype=np.float32)
    support = np.zeros((bh, bw), dtype=np.float32)
    pad_w = bw * bp - width
    floor_f = float(prob_floor)

    for bi in range(bh):
        r0 = bi * bp
        r1 = min(height, r0 + bp)
        rows_n = r1 - r0
        v_strip = np.asarray(valid[r0:r1], dtype=bool)
        if pad_w:
            v_strip = np.pad(v_strip, ((0, 0), (0, pad_w)), constant_values=False)
        v_blocks = v_strip.reshape(rows_n, bw, bp)
        counts = v_blocks.sum(axis=(0, 2), dtype=np.int64)
        col_widths = np.full(bw, bp, dtype=np.int64)
        if pad_w:
            col_widths[-1] = width - (bw - 1) * bp
        support[bi] = (counts / np.maximum(rows_n * col_widths, 1)).astype(np.float32)
        if not counts.any():
            continue
        v_f32 = v_blocks.astype(np.float32)
        denom = np.maximum(counts.astype(np.float32), 1.0)
        for k in range(k_count):
            p_strip = np.maximum(np.asarray(prob_stack[k, r0:r1], dtype=np.float32) - floor_f, 0.0)
            if pad_w:
                p_strip = np.pad(p_strip, ((0, 0), (0, pad_w)), constant_values=0.0)
            p_blocks = p_strip.reshape(rows_n, bw, bp)
            sums = (p_blocks * v_f32).sum(axis=(0, 2))
            energies[bi, :, k] = np.where(counts > 0, sums / denom, 0.0)
    return energies, support


def solve_local_focus_shift_field(
    prob_stack: np.ndarray,
    valid: np.ndarray,
    shifts: list[float] | tuple[float, ...],
    *,
    block_px: int = 256,
    min_block_support: float = 0.25,
    prob_floor: float = 0.20,
    smooth_lambda: float = 0.08,
    anchor_lambda: float = 0.04,
    max_block_step: float = 1.0,
    jump_penalty: float = 8.0,
    gaussian_sigma_blocks: float = 0.55,
    bp_iterations: int = 24,
    anchor_shift: float | None = None,
) -> dict[str, Any]:
    """Solve a smooth, Lipschitz-bounded, anti-hallucination sub-voxel local focus shift field.

    Uses soft-ink energy ``relu(prob - prob_floor)`` aggregated over coarse spatial blocks,
    confidence-gated so blank papyrus blocks cleanly default to ``anchor_shift`` (zero noise
    inflation), regularized via 2D damped min-sum BP + parabolic sub-step refinement + normalized
    Gaussian smoothing + red-black Lipschitz projection + bilinear upsampling (zero tile seams).
    """
    if prob_stack.ndim != 3:
        raise ValueError(f"prob_stack must be 3D [K, H, W], got {prob_stack.shape}")
    k_count, height, width = prob_stack.shape
    if valid.shape != (height, width):
        raise ValueError(f"valid {valid.shape} vs prob_stack {prob_stack.shape}")
    if len(shifts) != k_count or k_count == 0:
        raise ValueError(f"shifts length {len(shifts)} incompatible with prob_stack depth {k_count}")

    order = np.argsort(np.asarray(shifts, dtype=np.float64))
    s_arr = np.asarray(shifts, dtype=np.float64)[order]
    p_ord = prob_stack[order] if not np.array_equal(order, np.arange(k_count)) else prob_stack
    s_min, s_max = float(s_arr[0]), float(s_arr[-1])
    bp = max(1, int(block_px))
    bh = (height + bp - 1) // bp
    bw = (width + bp - 1) // bp

    params = {
        "shifts": [_canonical_shift_value(float(v)) for v in s_arr],
        "block_px": bp,
        "min_block_support": float(min_block_support),
        "prob_floor": float(prob_floor),
        "smooth_lambda": float(smooth_lambda),
        "anchor_lambda": float(anchor_lambda),
        "max_block_step": float(max_block_step),
        "jump_penalty": float(jump_penalty),
        "gaussian_sigma_blocks": float(gaussian_sigma_blocks),
        "bp_iterations": int(bp_iterations),
    }

    v_mask = np.asarray(valid, dtype=bool)
    if k_count == 1 or not v_mask.any():
        val0 = float(s_arr[0]) if anchor_shift is None else float(np.clip(anchor_shift, s_min, s_max))
        sc = np.full((bh, bw), val0, dtype=np.float32)
        sf = np.full((height, width), val0, dtype=np.float32)
        return {
            "shift_coarse": sc,
            "shift_full": sf,
            "block_support": np.zeros((bh, bw), dtype=np.float32),
            "block_confidence": np.zeros((bh, bw), dtype=np.float32),
            "anchor_shift": _canonical_shift_value(val0),
            "params": params,
            "guard": {
                "valid_blocks": 0,
                "active_focus_blocks": 0,
                "total_blocks": bh * bw,
                "shift_min_voxels": round(val0, 4),
                "shift_max_voxels": round(val0, 4),
                "shift_mean_voxels": round(val0, 4),
                "shift_std_voxels": 0.0,
                "max_neighbor_step_voxels": 0.0,
                "p99_neighbor_step_voxels": 0.0,
                "post_guard_jump_edges": 0,
                "guard_passed": True,
            },
        }

    energies, support = _coarse_block_focus_energies(p_ord, v_mask, block_px=bp, prob_floor=prob_floor)
    active = support >= float(min_block_support)
    # Global anchor shift: shift maximizing total valid soft-ink energy (ties broken toward 0)
    if anchor_shift is None:
        w_sup = np.where(active, support, 0.0)
        tot_w = float(w_sup.sum())
        if tot_w > 0.0:
            global_e = (energies * w_sup[:, :, None]).sum(axis=(0, 1)) / tot_w
            best_g = max(range(k_count), key=lambda i: (float(global_e[i]), -abs(float(s_arr[i]))))
            eff_anchor = float(s_arr[best_g])
        else:
            eff_anchor = float(s_arr[int(np.argmin(np.abs(s_arr)))])
    else:
        eff_anchor = float(np.clip(anchor_shift, s_min, s_max))

    e_f64 = energies.astype(np.float64, copy=False)
    e_min = e_f64.min(axis=-1)
    e_max = e_f64.max(axis=-1)
    e_rng = e_max - e_min
    # Anti-noise-inflation gate: blank blocks (e_max ~ 0) get conf=0 and stay smoothly at eff_anchor
    conf = np.where(
        active,
        np.clip(e_max / 0.04, 0.0, 1.0) * np.clip(e_rng / 0.005, 0.0, 1.0) * support,
        0.0,
    )
    norm_e = (e_f64 - e_min[:, :, None]) / np.maximum(e_rng[:, :, None], 1e-4)
    span = max(s_max - s_min, 1.0)
    anchor_term = float(anchor_lambda) * ((s_arr - eff_anchor) / span) ** 2
    unary = -conf[:, :, None] * norm_e + np.where(active, 1.0, 0.25)[:, :, None] * anchor_term[None, None, :]

    delta_mat = np.abs(s_arr[:, None] - s_arr[None, :])
    over = np.maximum(0.0, delta_mat - float(max_block_step))
    pairwise = float(smooth_lambda) * (delta_mat**2) + float(jump_penalty) * (over**2)

    msg_up = np.zeros((bh, bw, k_count), dtype=np.float64)
    msg_down = np.zeros((bh, bw, k_count), dtype=np.float64)
    msg_left = np.zeros((bh, bw, k_count), dtype=np.float64)
    msg_right = np.zeros((bh, bw, k_count), dtype=np.float64)
    if bh > 1 or bw > 1:
        for _ in range(max(1, int(bp_iterations))):
            if bh > 1:
                src = unary[:-1] + msg_down[:-1] + msg_left[:-1] + msg_right[:-1]
                nxt = (src[:, :, :, None] + pairwise[None, None, :, :]).min(axis=2)
                nxt -= nxt.min(axis=-1, keepdims=True)
                msg_down[1:] = 0.5 * msg_down[1:] + 0.5 * nxt
                src = unary[1:] + msg_up[1:] + msg_left[1:] + msg_right[1:]
                nxt = (src[:, :, :, None] + pairwise[None, None, :, :]).min(axis=2)
                nxt -= nxt.min(axis=-1, keepdims=True)
                msg_up[:-1] = 0.5 * msg_up[:-1] + 0.5 * nxt
            if bw > 1:
                src = unary[:, :-1] + msg_up[:, :-1] + msg_down[:, :-1] + msg_right[:, :-1]
                nxt = (src[:, :, :, None] + pairwise[None, None, :, :]).min(axis=2)
                nxt -= nxt.min(axis=-1, keepdims=True)
                msg_right[:, 1:] = 0.5 * msg_right[:, 1:] + 0.5 * nxt
                src = unary[:, 1:] + msg_up[:, 1:] + msg_down[:, 1:] + msg_left[:, 1:]
                nxt = (src[:, :, :, None] + pairwise[None, None, :, :]).min(axis=2)
                nxt -= nxt.min(axis=-1, keepdims=True)
                msg_left[:, :-1] = 0.5 * msg_left[:, :-1] + 0.5 * nxt

    belief = unary + msg_up + msg_down + msg_left + msg_right
    best_k = np.argmin(belief, axis=-1)
    chosen_s = s_arr[best_k]

    # Parabolic sub-step refinement for interior local maxima with confident focus signal
    sub = np.zeros((bh, bw), dtype=np.float64)
    interior_k = active & (conf > 0.1) & (best_k > 0) & (best_k < k_count - 1)
    if interior_k.any():
        ir, ic = np.nonzero(interior_k)
        ik = best_k[ir, ic]
        ym = e_f64[ir, ic, ik - 1]
        y0 = e_f64[ir, ic, ik]
        yp = e_f64[ir, ic, ik + 1]
        step_lo = s_arr[ik] - s_arr[ik - 1]
        step_hi = s_arr[ik + 1] - s_arr[ik]
        step_avg = 0.5 * (step_lo + step_hi)
        denom = ym - 2.0 * y0 + yp
        is_peak = (y0 >= ym) & (y0 >= yp) & (denom < -1e-9)
        frac_sub = np.where(is_peak, 0.5 * (ym - yp) / np.where(is_peak, denom, -1.0), 0.0)
        sub[ir, ic] = np.clip(frac_sub, -0.5, 0.5) * step_avg

    raw_field = np.clip(chosen_s + sub, s_min, s_max)
    raw_field = np.where(active, raw_field, eff_anchor)

    # Confidence-weighted normalized Gaussian smoothing (blank blocks stay pinned near eff_anchor)
    if float(gaussian_sigma_blocks) > 0.0 and (bh > 1 or bw > 1):
        w_field = np.where(active, 0.15 + 0.85 * conf, 0.05)
        num = ndimage.gaussian_filter(raw_field * w_field, sigma=float(gaussian_sigma_blocks), mode="nearest")
        den = ndimage.gaussian_filter(w_field, sigma=float(gaussian_sigma_blocks), mode="nearest")
        smooth_field = np.divide(num, den, out=np.full_like(num, eff_anchor), where=den > 1e-6)
    else:
        smooth_field = raw_field

    # Hard Lipschitz projection centered on [s_min, s_max] midpoint (handles asymmetric bounds cleanly)
    mid = 0.5 * (s_min + s_max)
    half_span = 0.5 * (s_max - s_min)
    guarded_rel = _project_lipschitz_2d(
        smooth_field - mid, active, max_step=float(max_block_step), max_abs=half_span
    )
    guarded = np.clip(guarded_rel + mid, s_min, s_max)
    shift_coarse = guarded.astype(np.float32)
    shift_full = np.clip(_upsample_block_field(shift_coarse, (height, width), block_px=bp), s_min, s_max)

    step_stats = _neighbor_step_stats(guarded, active, max_step=float(max_block_step))
    act_vals = guarded[active]
    guard_passed = bool(
        step_stats["jump_edges"] == 0
        and step_stats["max_step"] <= float(max_block_step) + 1e-3
        and (not act_vals.size or (float(act_vals.min()) >= s_min - 1e-3 and float(act_vals.max()) <= s_max + 1e-3))
    )
    guard = {
        "valid_blocks": int(active.sum()),
        "active_focus_blocks": int((active & (conf > 0.1)).sum()),
        "total_blocks": int(bh * bw),
        "shift_min_voxels": round(float(act_vals.min()), 4) if act_vals.size else round(eff_anchor, 4),
        "shift_max_voxels": round(float(act_vals.max()), 4) if act_vals.size else round(eff_anchor, 4),
        "shift_mean_voxels": round(float(act_vals.mean()), 4) if act_vals.size else round(eff_anchor, 4),
        "shift_std_voxels": round(float(act_vals.std()), 4) if act_vals.size else 0.0,
        "max_neighbor_step_voxels": round(step_stats["max_step"], 4),
        "p99_neighbor_step_voxels": round(step_stats["p99_step"], 4),
        "post_guard_jump_edges": int(step_stats["jump_edges"]),
        "guard_passed": guard_passed,
    }
    return {
        "shift_coarse": shift_coarse,
        "shift_full": shift_full,
        "block_support": support,
        "block_confidence": conf.astype(np.float32),
        "anchor_shift": _canonical_shift_value(eff_anchor),
        "params": params,
        "guard": guard,
    }


def interpolate_prob_stack_at_shift_field(
    prob_stack: np.ndarray,
    shifts: list[float] | tuple[float, ...],
    shift_full: np.ndarray,
    *,
    band_rows: int = BAND_ROWS,
) -> np.ndarray:
    """Smoothly linearly interpolate ``prob_stack[K, H, W]`` along ``shifts`` at pixel-wise ``shift_full``."""
    k_count, height, width = prob_stack.shape
    if shift_full.shape != (height, width):
        raise ValueError(f"shift_full {shift_full.shape} vs prob_stack {prob_stack.shape}")
    order = np.argsort(np.asarray(shifts, dtype=np.float64))
    s_arr = np.asarray(shifts, dtype=np.float64)[order]
    p_ord = prob_stack[order] if not np.array_equal(order, np.arange(k_count)) else prob_stack
    if k_count == 1:
        return np.asarray(p_ord[0], dtype=np.float32).copy()

    out = np.zeros((height, width), dtype=np.float32)
    s_lo, s_hi = float(s_arr[0]), float(s_arr[-1])
    for r0 in range(0, height, max(1, int(band_rows))):
        r1 = min(height, r0 + max(1, int(band_rows)))
        sf = np.clip(np.asarray(shift_full[r0:r1], dtype=np.float64), s_lo, s_hi)
        idx_hi = np.clip(np.searchsorted(s_arr, sf, side="right"), 1, k_count - 1)
        idx_lo = idx_hi - 1
        s0 = s_arr[idx_lo]
        s1 = s_arr[idx_hi]
        frac = np.divide(sf - s0, s1 - s0, out=np.zeros_like(sf), where=(s1 - s0) > 1e-9).astype(np.float32)
        rr = np.arange(r1 - r0)[:, None]
        cc = np.arange(width)[None, :]
        strip = np.asarray(p_ord[:, r0:r1, :], dtype=np.float32)
        val = strip[idx_lo, rr, cc] * (1.0 - frac) + strip[idx_hi, rr, cc] * frac
        out[r0:r1] = np.clip(val, 0.0, 1.0)
    return out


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
    tta: bool | str = False,
    overlap: float = OVERLAP,
) -> dict[str, Any]:
    """Run ``villa@b29f310`` flat tiled inference on CPU or CUDA GPU (optional 8-way D4 TTA)."""
    import torch

    ov = float(overlap)
    if not (0.0 <= ov < 1.0):
        raise ValueError(f"overlap must be in [0.0, 1.0), got {overlap!r}")
    tta_transforms = resolve_tta_transforms(tta)
    model, patch = reader["model"], int(reader["patch"])
    depth, height, width = stack.shape
    if mask.shape != (height, width):
        raise ValueError(f"mask {mask.shape} vs stack {stack.shape}")
    idx = select_layer_indices(depth, int(reader["depth"]), direction)
    if idx.size != int(reader["depth"]):
        raise ValueError(f"need {reader['depth']} layers, stack has {depth}")
    stride = max(1, round(patch * (1.0 - ov)))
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
    is_identity_tta = len(tta_transforms) == 1 and tta_transforms[0] == (0, False)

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
            if is_identity_tta:
                logits = model(images).float()
                if not torch.isfinite(logits).all():
                    raise RuntimeError("non-finite logits")
                probs = logits.sigmoid_()
                if probs.shape[-2:] != images.shape[-2:]:
                    probs = torch.nn.functional.interpolate(
                        probs, size=images.shape[-2:], mode="bilinear", align_corners=False
                    )
            else:
                probs_acc = None
                for k_rot, flip_h in tta_transforms:
                    aug = _apply_d4_transform_torch(images, k_rot, flip_h)
                    logits = model(aug).float()
                    if not torch.isfinite(logits).all():
                        raise RuntimeError("non-finite logits")
                    p_view = logits.sigmoid_()
                    if p_view.shape[-2:] != aug.shape[-2:]:
                        p_view = torch.nn.functional.interpolate(
                            p_view, size=aug.shape[-2:], mode="bilinear", align_corners=False
                        )
                    p_view = _invert_d4_transform_torch(p_view, k_rot, flip_h)
                    probs_acc = p_view if probs_acc is None else (probs_acc + p_view)
                probs = probs_acc / float(len(tta_transforms))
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
        "overlap": round(ov, 6),
        "tta_views": len(tta_transforms),
        "seconds": round(time.perf_counter() - tick, 1),
    }


def read_stack_at_shift(
    stack: np.ndarray,
    mask: np.ndarray,
    reader: dict[str, Any],
    direction: str,
    *,
    shift: float = 0,
    offsets: list[int] | None = None,
    src_um: float = 9.362,
    dst_um: float = 9.362,
    mask_native: np.ndarray | None = None,
    is_identity: bool = True,
    batch: int = 2,
    log_every: int = 0,
    label: str = "",
    input_mask: np.ndarray | None = None,
    device: str = "cpu",
    workers: int = 0,
    gpu_normalize: bool = False,
    autocast_dtype: Any = None,
    tta: bool | str = False,
    upright_angle_deg: float = 0.0,
    z_interp: str = "linear",
    upright_order: int = 1,
    upright_flip_h: bool = False,
    return_upright: bool = False,
) -> dict[str, Any]:
    """Run ``flat_read`` at an integer or sub-voxel normal shift with optional upright rotation, flip, TTA & scale back-projection."""
    model_depth = int(reader.get("depth", 17))
    sub = slice_stack_at_shift(stack, offsets, shift, model_depth=model_depth, z_interp=z_interp)
    eff_input_mask = mask if input_mask is None else input_mask
    ang = float(upright_angle_deg)
    flip_h = bool(upright_flip_h)
    if abs(ang) > 1e-6 or flip_h:
        rot = rotate_stack_upright(
            sub,
            ang,
            masks={"mask": mask, "input_mask": eff_input_mask},
            order=int(upright_order),
            flip_h=flip_h,
        )
        run_sub = rot["stack"]
        run_mask = rot["masks"]["mask"]
        run_in_mask = rot["masks"]["input_mask"]
    else:
        run_sub = sub
        run_mask = mask
        run_in_mask = eff_input_mask
    flat_kw: dict[str, Any] = {
        "batch": batch,
        "log_every": log_every,
        "label": label,
        "input_mask": run_in_mask,
        "device": device,
        "workers": workers,
        "gpu_normalize": gpu_normalize,
        "autocast_dtype": autocast_dtype,
    }
    if tta is not False and str(tta).strip().lower() != "off":
        flat_kw["tta"] = tta
    res = flat_read(run_sub, run_mask, reader, direction, **flat_kw)
    prob_work = res["probability"]
    if abs(ang) > 1e-6 or flip_h:
        prob_back = rotate_map_from_upright(prob_work, mask.shape, ang, orig_mask=mask, flip_h=flip_h)
        res = {
            **res,
            "probability": prob_back,
            "uint8": (np.clip(prob_back, 0.0, 1.0) * 255.0).astype(np.uint8),
            "upright_angle_deg": round(ang, 4),
            "upright_flip_h": flip_h,
        }
    if not is_identity:
        if mask_native is None:
            raise ValueError("mask_native is required when is_identity=False")
        prob_native = resample_map_to_source(
            res["probability"],
            mask_native.shape,
            src_um=src_um,
            dst_um=dst_um,
            src_mask=mask_native,
        )
        res = {
            **res,
            "probability": prob_native,
            "uint8": (np.clip(prob_native, 0.0, 1.0) * 255.0).astype(np.uint8),
        }
    if return_upright:
        res["probability_upright"] = prob_work
        res["uint8_upright"] = (np.clip(prob_work, 0.0, 1.0) * 255.0).astype(np.uint8)
        res["upright_mask"] = np.asarray(run_mask, dtype=bool)
    res["shift"] = _canonical_shift_value(shift)
    return res


def _resample_float_field_to_source(
    field_dst: np.ndarray,
    src_shape: tuple[int, int],
    *,
    src_um: float,
    dst_um: float,
    is_identity: bool,
) -> np.ndarray:
    arr = np.asarray(field_dst, dtype=np.float32)
    h_src, w_src = int(src_shape[0]), int(src_shape[1])
    if is_identity and arr.shape == (h_src, w_src):
        return arr.copy()
    h_dst, w_dst = arr.shape
    r_dst, c_dst = map_pixel_src_to_dst(
        np.arange(h_src, dtype=np.float64),
        np.arange(w_src, dtype=np.float64),
        src_um,
        dst_um,
    )
    r_dst = np.clip(r_dst, 0.0, max(h_dst - 1, 0))
    c_dst = np.clip(c_dst, 0.0, max(w_dst - 1, 0))
    r0 = np.floor(r_dst).astype(np.int64)
    c0 = np.floor(c_dst).astype(np.int64)
    r1 = np.minimum(r0 + 1, h_dst - 1)
    c1 = np.minimum(c0 + 1, w_dst - 1)
    fr = (r_dst - r0).astype(np.float32)[:, None]
    fc = (c_dst - c0).astype(np.float32)[None, :]
    interp_c = arr[:, c0] * (1.0 - fc) + arr[:, c1] * fc
    return (interp_c[r0, :] * (1.0 - fr) + interp_c[r1, :] * fr).astype(np.float32)


def local_autofocus_read(
    stack: np.ndarray,
    mask: np.ndarray,
    reader: dict[str, Any],
    direction: str,
    *,
    shifts: list[float] | tuple[float, ...] = DEFAULT_AUTOFOCUS_SHIFTS,
    offsets: list[int] | None = None,
    mode: str = "surface_resample",
    block_px: int = 256,
    prob_floor: float = 0.20,
    smooth_lambda: float = 0.08,
    anchor_lambda: float = 0.04,
    max_block_step: float = 1.0,
    gaussian_sigma_blocks: float = 0.55,
    anchor_shift: float | None = None,
    tta: bool | str = False,
    evaluate_control: bool = True,
    independent_control: bool = False,
    src_um: float = 9.362,
    dst_um: float = 9.362,
    mask_native: np.ndarray | None = None,
    is_identity: bool = True,
    batch: int = 2,
    device: str = "cpu",
    workers: int = 0,
    gpu_normalize: bool = False,
    autocast_dtype: Any = None,
    upright_angle_deg: float = 0.0,
    z_interp: str = "linear",
    upright_order: int = 1,
    upright_flip_h: bool = False,
    direct_sample_fn: Callable[[np.ndarray, list[float]], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Two-stage sub-voxel local depth autofocus with optional upright rotation, recto flip, direct 3D Zarr & D4 TTA.

    Stage 1 sweeps ``shifts`` (non-TTA, using ``z_interp``) and solves a smooth, Lipschitz-bounded,
    confidence-gated continuous shift field ``shift_full[H, W]``.
    Stage 2 resamples the CT stack along ``target_offsets + shift_full`` via ``direct_sample_fn``
    (single-pass 3D Zarr sampling, zero double Z-interpolation) or ``z_interp`` (``"cubic"``,
    ``"catmull_rom"``, or legacy ``"linear"``), then runs a single inference pass with optional TTA.
    When ``independent_control=True``, the opposite-polarity control solves its own symmetric
    Stage-1 shift field and Stage-2 refocused render (eliminating forward-only DOF inflation).
    When ``upright_flip_h=True``, applies horizontal flip (``np.fliplr``) to the rotated input CT
    stack and mask BEFORE neural inference (and un-flips via ``R^-1 o F^-1`` when projecting back
    to native mesh coordinates) to enforce right-handed recto-side viewing (``det = +1``).
    Always returns upright probability maps (``probability_upright`` / ``control_probability_upright``)
    directly before inverse rotation (zero double XY rotation blur).
    """
    if mode not in ("surface_resample", "prob_blend"):
        raise ValueError(f"mode must be 'surface_resample' or 'prob_blend', got {mode!r}")
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    interp_mode = _validate_z_interp(z_interp)

    tick = time.perf_counter()
    in_off = _default_offsets(stack.shape[0]) if offsets is None else [int(v) for v in offsets]
    model_depth = int(reader.get("depth", 17))
    half = model_depth // 2
    target_offs = list(range(-half, -half + model_depth))
    shifts_sorted = sorted({_canonical_shift_value(float(s)) for s in shifts})
    tta_transforms = resolve_tta_transforms(tta)
    opp_direction = "reverse" if direction == "forward" else "forward"

    ang = float(upright_angle_deg)
    rot_order = int(upright_order)
    flip_h = bool(upright_flip_h)
    orig_dst_shape = (int(mask.shape[0]), int(mask.shape[1]))
    orig_dst_mask = np.asarray(mask, dtype=bool)
    if abs(ang) > 1e-6 or flip_h:
        rot_in = rotate_stack_upright(
            stack, ang, masks={"mask": orig_dst_mask}, order=rot_order, flip_h=flip_h
        )
        work_stack = rot_in["stack"]
        work_mask = rot_in["masks"]["mask"]
    else:
        work_stack = stack
        work_mask = orig_dst_mask

    m_bool = np.asarray(work_mask, dtype=bool)

    def _stage1_sweep(sweep_dir: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
        p_list: list[np.ndarray] = []
        summary: list[dict[str, Any]] = []
        for sh in shifts_sorted:
            sub = slice_stack_at_shift(
                work_stack, in_off, sh, model_depth=model_depth, z_interp=interp_mode
            )
            out = flat_read(
                sub,
                work_mask,
                reader,
                sweep_dir,
                batch=batch,
                log_every=0,
                input_mask=work_mask,
                device=device,
                workers=workers,
                gpu_normalize=gpu_normalize,
                autocast_dtype=autocast_dtype,
            )
            p_dst = out["probability"]
            p_list.append(p_dst)
            if m_bool.any():
                vals = p_dst[m_bool]
                summary.append(
                    {
                        "shift": sh,
                        "share_ge_0p35": round(float((vals >= 0.35).mean()), 6),
                        "share_ge_0p50": round(float((vals >= DEFAULT_THRESHOLD).mean()), 6),
                        "mean": round(float(vals.mean()), 6),
                        "max": round(float(vals.max()), 6),
                    }
                )
            else:
                summary.append(
                    {"shift": sh, "share_ge_0p35": None, "share_ge_0p50": None, "mean": None, "max": None}
                )
        return np.stack(p_list, axis=0), summary

    def _build_refocused_work_stack(
        shift_field_work: np.ndarray,
        pad_anchor: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if direct_sample_fn is None:
            return _resample_stack_along_z_offsets(
                work_stack, in_off, target_offs, dz_full=shift_field_work, z_interp=interp_mode
            )
        if abs(ang) > 1e-6 or flip_h:
            sf_dst = rotate_map_from_upright(
                shift_field_work,
                orig_dst_shape,
                ang,
                orig_mask=orig_dst_mask,
                clip_prob=False,
                pad_value=float(pad_anchor),
                flip_h=flip_h,
            )
        else:
            sf_dst = shift_field_work
        if is_identity:
            sf_native = sf_dst
            sample_offs = [float(o) for o in target_offs]
        else:
            if mask_native is None:
                raise ValueError("mask_native is required when is_identity=False with direct_sample_fn")
            inv_scale = float(dst_um) / float(src_um)
            sf_native = (
                _resample_float_field_to_source(
                    sf_dst, mask_native.shape, src_um=src_um, dst_um=dst_um, is_identity=False
                )
                * inv_scale
            )
            sample_offs = [float(o) * inv_scale for o in target_offs]
        direct_native, direct_bounds_native = direct_sample_fn(sf_native, sample_offs)
        if is_identity:
            direct_dst = direct_native
            direct_bounds_dst = np.asarray(direct_bounds_native, dtype=bool)
        else:
            rs_xy = resample_surface_stack(
                direct_native,
                src_um=src_um,
                dst_um=dst_um,
                masks={"in_bounds": np.asarray(direct_bounds_native, dtype=bool)},
                offsets=target_offs,
                out_offsets=target_offs,
                resample_depth=False,
            )
            direct_dst = rs_xy["stack"]
            direct_bounds_dst = rs_xy["masks"]["in_bounds"]
        if abs(ang) > 1e-6 or flip_h:
            rot_dir = rotate_stack_upright(
                direct_dst, ang, masks={"in_bounds": direct_bounds_dst}, order=rot_order, flip_h=flip_h
            )
            return rot_dir["stack"], rot_dir["masks"]["in_bounds"]
        return direct_dst, direct_bounds_dst

    # Stage 1: primary non-TTA sweep across shifts in working (upright dst) coordinates
    prob_stack, per_shift_summary = _stage1_sweep(direction)
    field_res = solve_local_focus_shift_field(
        prob_stack,
        m_bool,
        shifts_sorted,
        block_px=block_px,
        prob_floor=prob_floor,
        smooth_lambda=smooth_lambda,
        anchor_lambda=anchor_lambda,
        max_block_step=max_block_step,
        gaussian_sigma_blocks=gaussian_sigma_blocks,
        anchor_shift=anchor_shift,
    )
    shift_full_work = field_res["shift_full"]

    # Stage 2: direct 3D Zarr or cubic/linear resampling along shift_full_work + inference
    refocused_stack, in_bounds = _build_refocused_work_stack(
        shift_full_work, float(field_res["anchor_shift"])
    )
    refocused_ct_work = refocused_stack[half]

    flat_kw: dict[str, Any] = {
        "batch": batch,
        "log_every": 0,
        "input_mask": work_mask,
        "device": device,
        "workers": workers,
        "gpu_normalize": gpu_normalize,
        "autocast_dtype": autocast_dtype,
    }
    if len(tta_transforms) > 1:
        flat_kw["tta"] = tta

    if mode == "surface_resample":
        final_res = flat_read(refocused_stack, work_mask, reader, direction, **flat_kw)
        prob_work = final_res["probability"]
        eff_tta_views = int(final_res.get("tta_views", len(tta_transforms)))
    else:
        prob_work = interpolate_prob_stack_at_shift_field(prob_stack, shifts_sorted, shift_full_work)
        prob_work *= m_bool
        eff_tta_views = 1

    ctrl_prob_work: np.ndarray | None = None
    ctrl_field_res: dict[str, Any] | None = None
    ctrl_shift_full_work: np.ndarray | None = None
    if evaluate_control:
        if independent_control:
            ctrl_prob_stack, _ = _stage1_sweep(opp_direction)
            ctrl_field_res = solve_local_focus_shift_field(
                ctrl_prob_stack,
                m_bool,
                shifts_sorted,
                block_px=block_px,
                prob_floor=prob_floor,
                smooth_lambda=smooth_lambda,
                anchor_lambda=anchor_lambda,
                max_block_step=max_block_step,
                gaussian_sigma_blocks=gaussian_sigma_blocks,
                anchor_shift=None,
            )
            ctrl_shift_full_work = ctrl_field_res["shift_full"]
            if mode == "surface_resample":
                ctrl_refocused_stack, _ = _build_refocused_work_stack(
                    ctrl_shift_full_work, float(ctrl_field_res["anchor_shift"])
                )
                ctrl_res = flat_read(ctrl_refocused_stack, work_mask, reader, opp_direction, **flat_kw)
                ctrl_prob_work = ctrl_res["probability"]
            else:
                ctrl_prob_work = interpolate_prob_stack_at_shift_field(
                    ctrl_prob_stack, shifts_sorted, ctrl_shift_full_work
                )
                ctrl_prob_work *= m_bool
        else:
            ctrl_kw = flat_kw if mode == "surface_resample" else {k: v for k, v in flat_kw.items() if k != "tta"}
            ctrl_res = flat_read(refocused_stack, work_mask, reader, opp_direction, **ctrl_kw)
            ctrl_prob_work = ctrl_res["probability"]

    # Inverse-unflip & inverse-rotate back onto dst mesh grid when upright rotation/flip was applied
    if abs(ang) > 1e-6 or flip_h:
        prob_dst = rotate_map_from_upright(
            prob_work, orig_dst_shape, ang, orig_mask=orig_dst_mask, flip_h=flip_h
        )
        ctrl_prob_dst = (
            rotate_map_from_upright(
                ctrl_prob_work, orig_dst_shape, ang, orig_mask=orig_dst_mask, flip_h=flip_h
            )
            if ctrl_prob_work is not None
            else None
        )
        shift_full_dst = rotate_map_from_upright(
            shift_full_work,
            orig_dst_shape,
            ang,
            orig_mask=orig_dst_mask,
            clip_prob=False,
            pad_value=float(field_res["anchor_shift"]),
            flip_h=flip_h,
        )
        ctrl_shift_full_dst = (
            rotate_map_from_upright(
                ctrl_shift_full_work,
                orig_dst_shape,
                ang,
                orig_mask=orig_dst_mask,
                clip_prob=False,
                pad_value=float(ctrl_field_res["anchor_shift"]),
                flip_h=flip_h,
            )
            if (ctrl_shift_full_work is not None and ctrl_field_res is not None)
            else None
        )
        ct_f32_rot = rotate_map_from_upright(
            refocused_ct_work.astype(np.float32),
            orig_dst_shape,
            ang,
            orig_mask=orig_dst_mask,
            clip_prob=False,
            pad_value=0.0,
            flip_h=flip_h,
        )
        refocused_ct_dst = np.rint(np.clip(ct_f32_rot, 0.0, 255.0)).astype(np.uint8)
    else:
        prob_dst = prob_work
        ctrl_prob_dst = ctrl_prob_work
        shift_full_dst = shift_full_work
        ctrl_shift_full_dst = ctrl_shift_full_work
        refocused_ct_dst = refocused_ct_work

    # Map back to native source grid when src_um != dst_um
    if is_identity:
        prob_native = prob_dst
        ctrl_native = ctrl_prob_dst
        shift_full_native = shift_full_dst
        ctrl_shift_full_native = ctrl_shift_full_dst
        ct_native = refocused_ct_dst
    else:
        if mask_native is None:
            raise ValueError("mask_native is required when is_identity=False")
        prob_native = resample_map_to_source(
            prob_dst, mask_native.shape, src_um=src_um, dst_um=dst_um, src_mask=mask_native
        )
        ctrl_native = (
            resample_map_to_source(
                ctrl_prob_dst, mask_native.shape, src_um=src_um, dst_um=dst_um, src_mask=mask_native
            )
            if ctrl_prob_dst is not None
            else None
        )
        shift_full_native = _resample_float_field_to_source(
            shift_full_dst, mask_native.shape, src_um=src_um, dst_um=dst_um, is_identity=False
        )
        ctrl_shift_full_native = (
            _resample_float_field_to_source(
                ctrl_shift_full_dst, mask_native.shape, src_um=src_um, dst_um=dst_um, is_identity=False
            )
            if ctrl_shift_full_dst is not None
            else None
        )
        ct_f32 = _resample_float_field_to_source(
            refocused_ct_dst.astype(np.float32), mask_native.shape, src_um=src_um, dst_um=dst_um, is_identity=False
        )
        ct_native = np.rint(np.clip(ct_f32, 0.0, 255.0)).astype(np.uint8)

    out_dict: dict[str, Any] = {
        "probability": prob_native,
        "uint8": (np.clip(prob_native, 0.0, 1.0) * 255.0).astype(np.uint8),
        "control_probability": ctrl_native,
        "control_uint8": (np.clip(ctrl_native, 0.0, 1.0) * 255.0).astype(np.uint8) if ctrl_native is not None else None,
        "probability_upright": prob_work,
        "uint8_upright": (np.clip(prob_work, 0.0, 1.0) * 255.0).astype(np.uint8),
        "control_probability_upright": ctrl_prob_work,
        "control_uint8_upright": (
            (np.clip(ctrl_prob_work, 0.0, 1.0) * 255.0).astype(np.uint8) if ctrl_prob_work is not None else None
        ),
        "upright_mask": m_bool,
        "refocused_ct_center": ct_native,
        "refocused_ct_center_upright": refocused_ct_work,
        "shift_coarse": field_res["shift_coarse"],
        "shift_full": shift_full_native,
        "anchor_shift": field_res["anchor_shift"],
        "guard": field_res["guard"],
        "params": field_res["params"],
        "in_bounds_fraction": round(float(in_bounds[m_bool].mean()), 6) if m_bool.any() else 1.0,
        "per_shift_summary": per_shift_summary,
        "mode": mode,
        "direction": direction,
        "tta_views": eff_tta_views,
        "upright_angle_deg": round(ang, 4),
        "upright_order": rot_order,
        "upright_flip_h": flip_h,
        "z_interp": "direct" if direct_sample_fn is not None else interp_mode,
        "used_direct_sample": direct_sample_fn is not None,
        "independent_control": bool(independent_control and evaluate_control),
        "seconds": round(time.perf_counter() - tick, 1),
    }
    if ctrl_field_res is not None:
        out_dict["control_shift_full"] = ctrl_shift_full_native
        out_dict["control_anchor_shift"] = ctrl_field_res["anchor_shift"]
        out_dict["control_guard"] = ctrl_field_res["guard"]
    return out_dict


def sweep_window_focus(
    crop_stack: np.ndarray,
    region_mask: np.ndarray,
    reader: dict[str, Any],
    *,
    shifts: list[float] | tuple[float, ...] = (-3, -2, -1, 0, 1),
    offsets: list[int] | None = None,
    pixels_by_margin: dict[int, np.ndarray] | None = None,
    primary_margin: int = PRIMARY_MARGIN_PX,
    dual_polarity: bool = False,
    max_abs_peak_shift: int = 2,
    src_um: float = 9.362,
    dst_um: float = 9.362,
    region_mask_native: np.ndarray | None = None,
    is_identity: bool = True,
    device: str = "cpu",
    batch: int = 2,
    workers: int = 0,
    gpu_normalize: bool = False,
    autocast_dtype: Any = None,
    tta: bool | str = False,
    upright_angle_deg: float = 0.0,
    keep_all_maps: bool = False,
    z_interp: str = "linear",
    upright_order: int = 1,
    upright_flip_h: bool = False,
    upright_flip_h_reverse: bool | None = None,
) -> dict[str, Any]:
    """Sweep integer or sub-voxel normal shifts on a window crop and retain optimal-shift maps.

    Returns sweep metrics (``@0.50`` and ``@0.35`` per margin), Gate-1 verdict, exact ``best_shift``,
    paired ``window_stats_shift0`` / ``window_stats_best_shift``, and the optimal-shift probability
    maps without re-running inference.
    """
    native_mask = region_mask if region_mask_native is None else region_mask_native
    px_map = pixels_by_margin or {int(primary_margin): np.asarray(native_mask, dtype=bool)}
    margins = sorted(px_map.keys(), reverse=True)
    if int(primary_margin) not in px_map:
        primary_margin = margins[0]
    prim_px = px_map[int(primary_margin)]

    sweep_rows: list[dict[str, Any]] = []
    maps_by_shift: dict[int | float, dict[str, np.ndarray]] = {}
    best_by_pol: dict[str, tuple[float, int | float, dict[str, np.ndarray]]] = {}
    shift0_maps: dict[str, np.ndarray] | None = None
    flip_fwd = bool(upright_flip_h)
    flip_rev = flip_fwd if upright_flip_h_reverse is None else bool(upright_flip_h_reverse)

    for raw_shift in shifts:
        shift_val = _canonical_shift_value(raw_shift)
        row_entry: dict[str, Any] = {"shift": shift_val}
        pair_probs: dict[str, np.ndarray] = {}
        for direction, key in (("forward", "fwd"), ("reverse", "rev")):
            out = read_stack_at_shift(
                crop_stack,
                region_mask,
                reader,
                direction,
                shift=shift_val,
                offsets=offsets,
                src_um=src_um,
                dst_um=dst_um,
                mask_native=native_mask,
                is_identity=is_identity,
                device=device,
                batch=batch,
                workers=workers,
                gpu_normalize=gpu_normalize,
                autocast_dtype=autocast_dtype,
                tta=tta,
                upright_angle_deg=upright_angle_deg,
                z_interp=z_interp,
                upright_order=upright_order,
                upright_flip_h=flip_fwd if direction == "forward" else flip_rev,
            )
            prob = out["probability"]
            pair_probs[key] = prob
            for m, px in px_map.items():
                if px.any():
                    vals = prob[px]
                    row_entry[f"share_{key}_{m}"] = round(float((vals >= DEFAULT_THRESHOLD).mean()), 6)
                    row_entry[f"share_{key}_0p35_{m}"] = round(float((vals >= 0.35).mean()), 6)
                else:
                    row_entry[f"share_{key}_{m}"] = None
                    row_entry[f"share_{key}_0p35_{m}"] = None
        sweep_rows.append(row_entry)

        if abs(float(shift_val)) < 1e-6:
            shift0_maps = pair_probs
        if keep_all_maps:
            maps_by_shift[shift_val] = pair_probs
        for pol in ("fwd", "rev"):
            sc = row_entry.get(f"share_{pol}_{primary_margin}")
            score_val = float(sc) if sc is not None else -1.0
            prev = best_by_pol.get(pol)
            if prev is None or (score_val, -abs(float(shift_val))) > (prev[0], -abs(float(prev[1]))):
                best_by_pol[pol] = (score_val, shift_val, pair_probs)

    if dual_polarity:
        g1_evals = {
            str(m): evaluate_gate1_dual(sweep_rows, m, max_abs_peak_shift=max_abs_peak_shift)
            for m in margins
        }
        verdict = g1_evals[str(primary_margin)]
        winning_polarity = str(verdict.get("polarity", "fwd"))
    else:
        g1_evals = {
            str(m): evaluate_gate1(sweep_rows, m, max_abs_peak_shift=max_abs_peak_shift)
            for m in margins
        }
        verdict = g1_evals[str(primary_margin)]
        winning_polarity = "fwd"

    opt_info = select_optimal_shift(sweep_rows, primary_margin, polarity=winning_polarity)
    best_shift = opt_info["best_shift"] if opt_info.get("evaluable") else 0
    best_pair = best_by_pol[winning_polarity][2] if winning_polarity in best_by_pol else None
    stats_best = (
        window_polarity_stats(best_pair["fwd"], best_pair["rev"], prim_px, polarity=winning_polarity)
        if best_pair is not None
        else None
    )
    stats_shift0 = (
        window_polarity_stats(shift0_maps["fwd"], shift0_maps["rev"], prim_px, polarity=winning_polarity)
        if shift0_maps is not None
        else None
    )
    return {
        "sweep": sweep_rows,
        "gate1": g1_evals,
        "verdict": verdict,
        "polarity": winning_polarity,
        "best_shift": best_shift,
        "optimal_shift_info": opt_info,
        "window_stats_shift0": stats_shift0,
        "window_stats_best_shift": stats_best,
        "best_maps": best_pair,
        "shift0_maps": shift0_maps,
        "maps_by_shift": maps_by_shift if keep_all_maps else None,
    }
