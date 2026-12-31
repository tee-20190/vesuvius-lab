#!/usr/bin/env python3
"""0-CU MIT `scrollprize/stos` Benchmark & Jan 10 Execution Ladder.

Evaluates the official MIT-licensed `scrollprize/stos` 3D ink checkpoint
(`stos-25.57m-linear-fs4.pt` + upstream `model.py`) head-to-head against
Arm T (`reader-v3` + `reader-v4`) on non-holdout `PHerc0846B` (`PHerc0846B_apanta`)
and `PHerc0139` (`eval_clean`: `PHerc0139-w040` / `PHerc0139-w044`, strictly
separating `PHerc0139-w045` with `W045_SUPPORT_WARNING`).

Key invariants:
- Lazy torch import ONLY inside functions: importing this module never imports `torch`.
- Read-only on `D:\\`: if weights are missing in `--stos-dir`, prints an actionable
  preflight message pointing to `scripts/maintenance/post_chkdsk_offload_and_stos_fetch.ps1`
  and exits cleanly without writing anything.
- TOCTOU-free single in-memory checkpoint load: reads `.pt` bytes ONCE, verifies
  SHA-256 against `--expected-sha256` / `STOS_WEIGHTS_MANIFEST.json`, and loads
  via `torch.load(io.BytesIO(buf), map_location=device, weights_only=True)`.
- Enforces `HoldoutFirewall` (`assert_not_sealed`, `assert_outside_reserved_top_third`,
  `assert_inference_crop_legal <= 2.5 mm`) before any crop inference.
- Supports both `native` (128^3 stride-4 Gaussian-blended windows) and `up4`
  (`within_crop_sr`: legal `<= 2.5 mm` input sub-crops upsampled 4x inside the crop
  + optional `--cdf-match`, as allowed by the organizers' Dec 4-5 ruling on within-crop upsampling).
- Reports `score_3d_ink_predictions` (weighted AP, lift, centerline ROC-AUC/AP,
  recall @ 1/2/4/8% blank FPR), slab-thickness sweep (`+-1, +-2, +-3, +-4 vx` per
  @Paul's Dec 5 ruling), and cross-section bleed-through ratios (`-28 um` verso,
  `+48 um` next wrap).
- Exposes unit-tested Jan 10 execution-ladder hooks (`--print-ladder`,
  `IrSupervisionGateSpec`, `WiderCropCubicDistillHook`, `build_jan10_execution_ladder`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import io
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from vesuvius_lab import ink3d_dataset as ds
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_stage1_trainer as st1
from vesuvius_lab import tifxyz

DEFAULT_STOS_DIR = Path(r"D:\vesuvius_data\external\stos_20261205")
DEFAULT_WEIGHTS_FILENAME = "stos-25.57m-linear-fs4.pt"
DEFAULT_MODEL_FILENAME = "model.py"
DEFAULT_MANIFEST_FILENAME = "STOS_WEIGHTS_MANIFEST.json"
FETCH_SCRIPT_RELPATH = "scripts/maintenance/post_chkdsk_offload_and_stos_fetch.ps1"

DEFAULT_CACHED_ROI_SIDE: int = 96
DEFAULT_CACHED_UP4_STEP_VX: int = 31

DEFAULT_0846B_CT_URL = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0846B/volumes/"
    "20250804142305-9.362um-1.2m-113keV-masked.zarr/0"
)
DEFAULT_0846B_ZARR_CACHE = Path(r"D:\vesuvius_data\cache\ka3d_arm_t_smoke\zarr_0846b")
DEFAULT_0846B_AWARDED_DIR = Path(r"D:\vesuvius_data\cache\pherc0846b-awarded-20261124")
DEFAULT_0846B_BLOCK_ORIGIN_ZYX: tuple[int, int, int] = (6774, 3120, 3686)
DEFAULT_0846B_BLOCK_SHAPE_ZYX: tuple[int, int, int] = (256, 256, 256)
DEFAULT_0846B_UV_BBOX_RC: tuple[int, int, int, int] = (1000, 1300, 2700, 3020)

DEFAULT_0139_CT_URL = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/volumes/"
    "20250728140407-9.362um-1.2m-113keV-masked.zarr/0"
)
DEFAULT_0139_ZARR_CACHE = Path(r"D:\vesuvius_data\cache\stage1_reference\ct_L0")
DEFAULT_0139_W040_DIR = Path(r"D:\vesuvius_data\cache\ink3d_forensic_v1_1\PHerc0139-w040")
DEFAULT_0139_W040_CENTER_ZYX: tuple[int, int, int] = (3261, 2739, 2362)

DEFAULT_ARM_T_CHECKPOINT_DIRS: tuple[Path, ...] = (
    Path(r"D:\vesuvius_data\checkpoints\domenicor046--reader-v3"),
    Path(r"D:\vesuvius_data\checkpoints\domenicor046--reader-v4"),
)

W045_SEGMENT_ID = st1.W045_SEGMENT_ID
W045_SUPPORT_WARNING = st1.W045_SUPPORT_WARNING

STOS_MASK_TILE = 8
STOS_CATEGORIES: tuple[str, ...] = ("ink", "no_ink", "verso", "verso_fibre", "air")
STOS_CATEGORY_SHARES: dict[str, float] = {
    "ink": 0.50,
    "no_ink": 0.30,
    "verso": 0.10,
    "verso_fibre": 0.05,
    "air": 0.05,
}
STOS_PAPYRUS_THRESHOLD: float = 0.25

SLAB_HALF_WIDTHS_VX: tuple[int, ...] = (1, 2, 3, 4)
RECTO_SLAB_TAPS_UM: tuple[float, ...] = (-16.0, -8.0, 0.0, 8.0, 16.0)
VERSO_BLEED_CENTER_UM: float = -28.0
VERSO_BLEED_TAPS_UM: tuple[float, ...] = (-4.0, 0.0, 4.0)
WRAP_BLEED_CENTER_UM: float = 48.0
WRAP_BLEED_TAPS_UM: tuple[float, ...] = (-16.0, -8.0, 0.0, 8.0, 16.0)

# Canonical 2.4 um Herculaneum uint8 CT CDF knots (p0..p100 in 10% steps) for in-crop CDF matching.
DEFAULT_2P4UM_CDF_QUANTILES: tuple[float, ...] = (
    0.0,
    24.0,
    46.0,
    72.0,
    98.0,
    122.0,
    144.0,
    164.0,
    184.0,
    206.0,
    238.0,
)


@dataclass(frozen=True)
class BenchmarkTargetSpec:
    """Non-holdout benchmark target for `stos` vs Arm T evaluation."""

    target_id: str
    scroll: str
    group: str  # "known_answer", "eval_clean", or "eval_w045_diagnostic"
    volume_id: str
    pitch_um: float
    center_zyx: tuple[int, int, int]
    origin_zyx: tuple[int, int, int]
    shape_zyx: tuple[int, int, int] = (256, 256, 256)
    base_shift_um: float = 0.0
    recto_sign: int = 1
    support_warning: str | None = None


BENCHMARK_TARGETS: tuple[BenchmarkTargetSpec, ...] = (
    BenchmarkTargetSpec(
        target_id="PHerc0846B_apanta",
        scroll="PHerc0846B",
        group="known_answer",
        volume_id="20250804142305",
        pitch_um=9.362,
        center_zyx=(6902, 3248, 3814),
        origin_zyx=(6774, 3120, 3686),
        shape_zyx=(256, 256, 256),
        base_shift_um=0.0,
        recto_sign=1,
    ),
    BenchmarkTargetSpec(
        target_id="PHerc0139-w040",
        scroll="PHerc0139",
        group="eval_clean",
        volume_id="20250728140407",
        pitch_um=9.362,
        center_zyx=(3261, 2739, 2362),
        origin_zyx=(3165, 2643, 2266),
        shape_zyx=(192, 192, 192),
        base_shift_um=0.0,
        recto_sign=1,
    ),
    BenchmarkTargetSpec(
        target_id="PHerc0139-w044",
        scroll="PHerc0139",
        group="eval_clean",
        volume_id="20250728140407",
        pitch_um=9.362,
        center_zyx=(6397, 4064, 4450),
        origin_zyx=(6301, 3968, 4354),
        shape_zyx=(192, 192, 192),
        base_shift_um=4.0,
        recto_sign=1,
    ),
    BenchmarkTargetSpec(
        target_id=W045_SEGMENT_ID,
        scroll="PHerc0139",
        group="eval_w045_diagnostic",
        volume_id="20250728140407",
        pitch_um=9.362,
        center_zyx=(4800, 3200, 3200),
        origin_zyx=(4704, 3104, 3104),
        shape_zyx=(192, 192, 192),
        base_shift_um=0.0,
        recto_sign=1,
        support_warning=W045_SUPPORT_WARNING,
    ),
)


# ---------------------------------------------------------------------------
# Holdout firewall & preflight checks (zero torch, zero writes to D:\)
# ---------------------------------------------------------------------------


def validate_benchmark_target(
    scroll_id: str,
    z_lo: int,
    z_hi: int,
    *,
    crop_voxels: int | tuple[int, int, int],
    pitch_um: float,
    volume_id: str | None = None,
    halo_voxels: int = 0,
    firewall: fw.HoldoutFirewall | None = None,
    context: str = "eval_stos_baseline",
) -> dict[str, Any]:
    """Enforce `HoldoutFirewall` checks BEFORE any voxel I/O or inference.

    Enforces:
    1. `assert_not_sealed` (blocks `PHerc0841` unconditionally).
    2. `assert_outside_reserved_top_third` (blocks GP-13 top-third + 32-vx moat).
    3. `assert_inference_crop_legal` (`max_dim <= 256` AND `max_dim * pitch_um <= 2500 um`).
    """
    fwall = firewall or fw.HoldoutFirewall()
    fwall.assert_not_sealed(scroll_id, context=context)
    reserve = fwall.assert_outside_reserved_top_third(
        scroll_id,
        int(z_lo),
        int(z_hi),
        volume_id=volume_id,
        halo_voxels=int(halo_voxels),
        context=context,
    )
    fwall.assert_inference_crop_legal(crop_voxels, float(pitch_um))
    max_dim = max(int(v) for v in crop_voxels) if isinstance(crop_voxels, (tuple, list)) else int(crop_voxels)
    return {
        "allowed": True,
        "physical_parent": reserve["physical_parent"],
        "gp_volume": reserve["gp_volume"],
        "crop_max_voxels": max_dim,
        "crop_max_mm": round(max_dim * float(pitch_um) / 1000.0, 4),
        "holdout_manifest_sha256": fwall.manifest_sha256,
        "reserve_check": reserve,
    }


def preflight_stos_dir(
    stos_dir: Path,
    *,
    weights_filename: str = DEFAULT_WEIGHTS_FILENAME,
    model_filename: str = DEFAULT_MODEL_FILENAME,
    manifest_filename: str = DEFAULT_MANIFEST_FILENAME,
) -> dict[str, Any]:
    """Read-only check for `scrollprize/stos` weights and `model.py` (never touches or writes `D:\\`)."""
    root = Path(stos_dir)
    pt_path = root / weights_filename
    model_path = root / model_filename
    manifest_path = root / manifest_filename
    missing = [name for name, path in ((weights_filename, pt_path), (model_filename, model_path)) if not path.is_file()]
    if missing:
        msg = (
            f"[stos-preflight] Missing scrollprize/stos asset(s) in {root}: {', '.join(missing)}.\n"
            f"Run elevated 'chkdsk D: /f' first (confirm 'fsutil dirty query D:' reports NOT Dirty), "
            f"then fetch MIT scrollprize/stos weights with:\n"
            f"  powershell -ExecutionPolicy Bypass -File {FETCH_SCRIPT_RELPATH}\n"
            f"Exiting cleanly with zero writes to D:\\."
        )
        return {
            "ready": False,
            "stos_dir": str(root),
            "missing": missing,
            "manifest_present": manifest_path.is_file(),
            "fetch_script": FETCH_SCRIPT_RELPATH,
            "message": msg,
        }
    return {
        "ready": True,
        "stos_dir": str(root),
        "weights_path": str(pt_path),
        "model_path": str(model_path),
        "manifest_path": str(manifest_path) if manifest_path.is_file() else None,
        "manifest_present": manifest_path.is_file(),
        "missing": [],
        "fetch_script": FETCH_SCRIPT_RELPATH,
        "message": f"[stos-preflight] Ready: {pt_path} + {model_path}",
    }


def _extract_manifest_sha256(manifest_path: Path, weights_filename: str) -> str | None:
    """Parse expected SHA-256 for `weights_filename` from `STOS_WEIGHTS_MANIFEST.json`, if present."""
    if not manifest_path.is_file():
        return None
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    # Support common manifest layouts: {"files": {name: {"sha256": ...}}}, {name: {"sha256": ...}},
    # {"files": [{"name"|"filename": ..., "sha256": ...}]}, or flat {"sha256": ...}.
    files_obj = raw.get("files")
    if isinstance(files_obj, dict):
        entry = files_obj.get(weights_filename)
        if isinstance(entry, str) and entry.strip():
            return entry.strip().lower()
        if isinstance(entry, dict) and entry.get("sha256"):
            return str(entry["sha256"]).strip().lower()
    elif isinstance(files_obj, list):
        for item in files_obj:
            if not isinstance(item, dict):
                continue
            item_name = str(item.get("filename") or item.get("name") or "")
            if item_name == weights_filename and item.get("sha256"):
                return str(item["sha256"]).strip().lower()
    direct = raw.get(weights_filename)
    if isinstance(direct, str) and direct.strip():
        return direct.strip().lower()
    if isinstance(direct, dict) and direct.get("sha256"):
        return str(direct["sha256"]).strip().lower()
    if raw.get("filename") in (None, weights_filename) and raw.get("sha256"):
        return str(raw["sha256"]).strip().lower()
    return None


# ---------------------------------------------------------------------------
# TOCTOU-free in-memory checkpoint loader & upstream stos inference (lazy torch)
# ---------------------------------------------------------------------------


def _load_python_module_from_path(module_path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_stos_checkpoint(
    stos_dir: Path,
    *,
    weights_filename: str = DEFAULT_WEIGHTS_FILENAME,
    model_filename: str = DEFAULT_MODEL_FILENAME,
    manifest_filename: str = DEFAULT_MANIFEST_FILENAME,
    weights_key: str = "teacher",
    device: str = "cpu",
    expected_sha256: str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load `scrollprize/stos` model + checkpoint TOCTOU-free in memory ONCE (`weights_only=True`).

    Follows exact upstream `scrollprize/stos` conventions:
    `ckpt["settings"]`, `m.config_from_settings`, `m.stos(config)`, and
    `ckpt["teacher"]` with `"_orig_mod."` stripped.
    """
    import torch

    root = Path(stos_dir)
    pt_path = root / weights_filename
    model_path = root / model_filename
    manifest_path = root / manifest_filename
    if not pt_path.is_file():
        raise FileNotFoundError(f"Missing stos checkpoint: {pt_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing stos model definition: {model_path}")

    # Single read into memory: exact same bytes are hashed and passed to torch.load.
    buf = pt_path.read_bytes()
    observed_sha256 = hashlib.sha256(buf).hexdigest().lower()

    manifest_sha = _extract_manifest_sha256(manifest_path, weights_filename)
    explicit_sha = expected_sha256.strip().lower() if expected_sha256 else None
    if explicit_sha is not None and observed_sha256 != explicit_sha:
        raise ValueError(
            f"STOS checkpoint SHA-256 mismatch for {pt_path.name}: "
            f"observed {observed_sha256} != expected {explicit_sha}"
        )
    if manifest_sha is not None and observed_sha256 != manifest_sha:
        raise ValueError(
            f"STOS checkpoint SHA-256 mismatch against {manifest_filename} for {pt_path.name}: "
            f"observed {observed_sha256} != manifest {manifest_sha}"
        )

    mod_key = f"_stos_model_{hashlib.sha256(str(model_path.resolve()).encode('utf-8')).hexdigest()[:12]}"
    stos_mod = _load_python_module_from_path(model_path, mod_key)

    ckpt = torch.load(io.BytesIO(buf), map_location=device, weights_only=True)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected dict checkpoint in {pt_path}, got {type(ckpt).__name__}")
    if "settings" not in ckpt:
        raise ValueError(f"STOS checkpoint {pt_path} is missing 'settings'")
    if weights_key not in ckpt:
        raise ValueError(f"STOS checkpoint {pt_path} has no {weights_key!r} state dict")

    config = stos_mod.config_from_settings(ckpt["settings"])
    model = stos_mod.stos(config)
    raw_state = ckpt[weights_key]
    state = {str(k).removeprefix("_orig_mod."): v for k, v in raw_state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    meta = {
        "path": str(pt_path),
        "model_path": str(model_path),
        "sha256": observed_sha256,
        "sha256_verified": bool(explicit_sha is not None or manifest_sha is not None),
        "expected_sha256": explicit_sha,
        "manifest_sha256": manifest_sha,
        "weights_key": weights_key,
        "update": ckpt.get("update"),
        "settings": dict(ckpt["settings"]),
        "view_side": int(getattr(config, "view_side", 128)),
        "field_stride": int(getattr(config, "field_stride", 4)),
    }
    return model, stos_mod, meta


def tile_validity(raw_dhw: Any, tile: int = STOS_MASK_TILE) -> Any:
    """Exact upstream `scrollprize/stos` 8x8 XY non-zero tile validity mask."""
    from torch.nn import functional as F

    d, h, w = (int(v) for v in raw_dhw.shape)
    pad_h = (-h) % int(tile)
    pad_w = (-w) % int(tile)
    work = F.pad(raw_dhw, (0, pad_w, 0, pad_h), value=0) if (pad_h or pad_w) else raw_dhw
    _, hp, wp = work.shape
    holds = work.reshape(d, hp // tile, tile, wp // tile, tile).amax(dim=(2, 4)) != 0
    valid = holds.repeat_interleave(tile, dim=1).repeat_interleave(tile, dim=2)
    return valid[:, :h, :w] if (pad_h or pad_w) else valid


def _normalize_stos_ct(raw_t: Any, *, source_dtype: np.dtype[Any] | None = None) -> Any:
    import torch

    if raw_t.dtype == torch.uint8 or (source_dtype is not None and source_dtype == np.uint8):
        return raw_t.float() / 255.0
    if raw_t.dtype == torch.uint16 or (source_dtype is not None and source_dtype == np.uint16):
        return raw_t.float() / 65535.0
    flt = raw_t.float()
    if bool(flt.numel()) and float(flt.max().item()) > 2.0:
        return flt / 255.0
    return flt


def gaussian_window_3d(side: int, reach_side: int, *, output_stride: int = 1) -> np.ndarray:
    """Exact upstream `scrollprize/stos` 3D Gaussian blending window (`sigma = side / 8`)."""
    sigma = float(side) / 8.0
    centers = np.arange(reach_side, dtype=np.float32) * float(output_stride) + (output_stride - 1) / 2.0
    axis = centers - (float(side) - 1.0) / 2.0
    g = np.exp(-(axis**2) / (2.0 * sigma * sigma)).astype(np.float32)
    return (g[:, None, None] * g[None, :, None] * g[None, None, :]).astype(np.float32)


def shifted_field_logits(model: Any, stos_mod: Any, field_bcdhw: Any) -> Any:
    """Exact upstream `scrollprize/stos` stride-4 shifted field logit alignment."""
    b, c, d, h, w = field_bcdhw.shape
    flat_qc = field_bcdhw.permute(0, 2, 3, 4, 1).reshape(-1, c)
    logit_bdhw = stos_mod.ink_logits(model.ink, flat_qc).view(b, d, h, w)
    stride = int(model.config.field_stride)
    if stride == 1:
        return logit_bdhw
    a = (stride - 1) / (2.0 * stride)
    b_coef = 1.0 - a
    out = b_coef * logit_bdhw[:, :-1, :, :] + a * logit_bdhw[:, 1:, :, :]
    out = b_coef * out[:, :, :-1, :] + a * out[:, :, 1:, :]
    out = b_coef * out[:, :, :, :-1] + a * out[:, :, :, 1:]
    return out


def dense_window_logits(model: Any, stos_mod: Any, field_bcdhw: Any, side: int) -> Any:
    """Exact upstream `scrollprize/stos` dense (`output_stride=1`) trilinear window logits."""
    from torch.nn import functional as F

    b, c, d, h, w = field_bcdhw.shape
    reach_side = int(side) - int(model.config.field_stride) + 1
    flat_qc = field_bcdhw.permute(0, 2, 3, 4, 1).reshape(-1, c)
    logit_bdhw = stos_mod.ink_logits(model.ink, flat_qc).view(b, d, h, w)
    if (d, h, w) == (reach_side, reach_side, reach_side):
        return logit_bdhw
    return F.interpolate(
        logit_bdhw[:, None],
        size=(reach_side, reach_side, reach_side),
        mode="trilinear",
        align_corners=True,
    )[:, 0]


def cdf_match_in_crop(
    crop_zyx: np.ndarray,
    ref_quantiles: Sequence[float] = DEFAULT_2P4UM_CDF_QUANTILES,
) -> np.ndarray:
    """Strictly in-crop monotonic rank-quantile CDF match onto a 2.4 um reference distribution."""
    arr = np.asarray(crop_zyx, dtype=np.float32)
    nonzero = arr > 0.0
    if not bool(nonzero.any()):
        return arr.copy()
    ref_vals = np.asarray(ref_quantiles, dtype=np.float64)
    if ref_vals.size < 2:
        raise ValueError("ref_quantiles must have at least two entries")
    ref_probs = np.linspace(0.0, 1.0, ref_vals.size, dtype=np.float64)

    vals = arr[nonzero].astype(np.float64)
    src_probs = np.linspace(0.0, 1.0, ref_vals.size, dtype=np.float64)
    src_q = np.quantile(vals, src_probs)
    # Deduplicate flat source knots so np.interp stays strictly monotone.
    uniq_x, idx = np.unique(src_q, return_index=True)
    if uniq_x.size < 2:
        return arr.copy()
    mapped = np.interp(vals, uniq_x, np.interp(src_probs[idx], ref_probs, ref_vals))
    out = np.zeros_like(arr, dtype=np.float32)
    out[nonzero] = np.clip(mapped, 0.0, 255.0).astype(np.float32)
    return out


def _tile_starts(length: int, span: int, step: int) -> list[int]:
    if length <= span:
        return [0]
    starts = list(range(0, length - span + 1, max(1, int(step))))
    last = length - span
    if starts[-1] < last:
        starts.append(last)
    return starts


def _forward_stos_window(model: Any, ct_bdhw: Any, valid_bdhw: Any, spacing_ratio: float) -> Any:
    import torch

    sig = inspect.signature(model.forward)
    if len(sig.parameters) >= 3:
        spacing_v = torch.full(
            (ct_bdhw.shape[0],), float(spacing_ratio), dtype=torch.float64, device=ct_bdhw.device
        )
        return model(ct_bdhw, valid_bdhw, spacing_v)
    return model(ct_bdhw, valid_bdhw)


def predict_stos_native(
    model: Any,
    stos_mod: Any,
    ct_zyx: np.ndarray,
    *,
    pitch_um: float = 9.362,
    window_side: int | None = None,
    step: int | None = None,
    cdf_match: bool = False,
    cdf_ref_quantiles: Sequence[float] = DEFAULT_2P4UM_CDF_QUANTILES,
    spacing_ratio: float = 1.0,
    device: str = "cpu",
    use_bf16: bool = False,
    firewall: fw.HoldoutFirewall | None = None,
) -> np.ndarray:
    """Run `scrollprize/stos` in `native` mode (`128^3` stride-4 Gaussian-blended windows).

    Returns voxel-aligned float32 ink probabilities in `[0, 1]` matching `ct_zyx.shape`.
    """
    import torch
    from torch.nn import functional as F

    arr = np.asarray(ct_zyx)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT volume [D, H, W], got shape {arr.shape}")
    side = int(window_side if window_side is not None else model.config.view_side)
    fwall = firewall or fw.HoldoutFirewall()
    fwall.assert_inference_crop_legal(side, float(pitch_um))

    stride = int(model.config.field_stride)
    out_span = side // stride - 1 if stride > 1 else side
    if out_span <= 0:
        raise ValueError(f"window_side={side} too small for field_stride={stride}")

    d, h, w = (int(v) for v in arr.shape)
    if stride > 1:
        gd = max(out_span, math.ceil(d / stride))
        gh = max(out_span, math.ceil(h / stride))
        gw = max(out_span, math.ceil(w / stride))
        wd, wh, ww = (gd + 1) * stride, (gh + 1) * stride, (gw + 1) * stride
    else:
        gd, gh, gw = max(side, d), max(side, h), max(side, w)
        wd, wh, ww = gd, gh, gw
    work = np.pad(arr, ((0, wd - d), (0, wh - h), (0, ww - w)), mode="edge")

    step_g = max(1, (int(step) // stride) if step is not None else max(1, out_span // 2))
    zs = _tile_starts(gd, out_span, step_g)
    ys = _tile_starts(gh, out_span, step_g)
    xs = _tile_starts(gw, out_span, step_g)

    total = np.zeros((gd, gh, gw), dtype=np.float32)
    weight = np.zeros((gd, gh, gw), dtype=np.float32)
    win = gaussian_window_3d(side, out_span, output_stride=stride)

    dev = torch.device(device)
    use_amp = bool(use_bf16 and dev.type == "cuda")
    model.eval()
    with torch.no_grad():
        for gz in zs:
            rz = gz * stride
            for gy in ys:
                ry = gy * stride
                for gx in xs:
                    rx = gx * stride
                    crop_np = work[rz : rz + side, ry : ry + side, rx : rx + side]
                    if cdf_match:
                        crop_np = cdf_match_in_crop(crop_np, cdf_ref_quantiles)
                    raw_t = torch.from_numpy(np.ascontiguousarray(crop_np)).to(dev)
                    valid_t = tile_validity(raw_t, tile=STOS_MASK_TILE)
                    if not bool(valid_t.any()):
                        continue
                    ct_t = torch.where(
                        valid_t,
                        _normalize_stos_ct(raw_t, source_dtype=arr.dtype),
                        torch.zeros((), device=dev),
                    )
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        field_t = _forward_stos_window(model, ct_t[None], valid_t[None], spacing_ratio)
                    logit_np = shifted_field_logits(model, stos_mod, field_t.float())[0].cpu().numpy()

                    lim = out_span * stride
                    if stride > 1:
                        v_blk = (
                            valid_t[:lim, :lim, :lim]
                            .reshape(out_span, stride, out_span, stride, out_span, stride)
                            .any(dim=(1, 3, 5))
                            .cpu()
                            .numpy()
                        )
                    else:
                        v_blk = valid_t[:out_span, :out_span, :out_span].cpu().numpy()
                    w_blk = np.where(v_blk, win, 0.0)
                    total[gz : gz + out_span, gy : gy + out_span, gx : gx + out_span] += w_blk * logit_np
                    weight[gz : gz + out_span, gy : gy + out_span, gx : gx + out_span] += w_blk

    prob_g = np.zeros((gd, gh, gw), dtype=np.float32)
    seen = weight > 0.0
    prob_g[seen] = 1.0 / (1.0 + np.exp(-np.clip(total[seen] / weight[seen], -40.0, 40.0)))

    if stride == 1:
        return prob_g[:d, :h, :w].astype(np.float32)

    # Upsample stride-4 aligned grid back to exact native ROI voxels (D, H, W).
    prob_t = torch.from_numpy(prob_g[None, None])
    up = F.interpolate(
        prob_t, size=(gd * stride, gh * stride, gw * stride), mode="trilinear", align_corners=False
    )[0, 0]
    return up[:d, :h, :w].numpy().astype(np.float32)


def predict_stos_up4(
    model: Any,
    stos_mod: Any,
    ct_zyx: np.ndarray,
    *,
    pitch_um: float = 9.362,
    scale_factor: int = 4,
    window_side: int | None = None,
    step_vx: int | None = None,
    cdf_match: bool = False,
    cdf_ref_quantiles: Sequence[float] = DEFAULT_2P4UM_CDF_QUANTILES,
    device: str = "cpu",
    use_bf16: bool = False,
    firewall: fw.HoldoutFirewall | None = None,
) -> np.ndarray:
    """Run `scrollprize/stos` in `up4` (`within_crop_sr`) mode.

    Follows the organizers' Dec 4-5 ruling allowing within-crop upsampling (`msg:1578438378049900584`,
    `msg:1578802120885542923`): takes strictly legal `<= 2.5 mm` input sub-crops,
    upsamples 4x STRICTLY INSIDE each sub-crop (optionally applying `--cdf-match`),
    runs `stos` with stride-4 shifted alignment (`output_stride = field_stride = 4`),
    and Gaussian-blends directly onto the native `(D, H, W)` voxel grid.
    """
    import torch
    from torch.nn import functional as F

    arr = np.asarray(ct_zyx)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT volume [D, H, W], got shape {arr.shape}")
    side = int(window_side if window_side is not None else model.config.view_side)
    sf = int(scale_factor)
    if sf <= 0 or side % sf != 0:
        raise ValueError(f"window_side={side} must be divisible by scale_factor={sf}")
    sub_side = side // sf
    fwall = firewall or fw.HoldoutFirewall()
    fwall.assert_inference_crop_legal(sub_side, float(pitch_um))

    stride = int(model.config.field_stride)
    if stride != sf:
        raise ValueError(
            f"up4 within_crop_sr expects field_stride == scale_factor ({sf}), got field_stride={stride}"
        )
    out_span = sub_side - 1  # == side // field_stride - 1
    if out_span <= 0:
        raise ValueError(f"sub_side={sub_side} too small for shifted stride-{stride} output")

    d, h, w = (int(v) for v in arr.shape)
    work_d = max(sub_side, d + 1)
    work_h = max(sub_side, h + 1)
    work_w = max(sub_side, w + 1)
    work = np.pad(arr, ((0, work_d - d), (0, work_h - h), (0, work_w - w)), mode="edge")

    step = max(1, int(step_vx) if step_vx is not None else max(1, out_span // 2))
    zs = _tile_starts(d, out_span, step)
    ys = _tile_starts(h, out_span, step)
    xs = _tile_starts(w, out_span, step)

    total = np.zeros((work_d, work_h, work_w), dtype=np.float32)
    weight = np.zeros((work_d, work_h, work_w), dtype=np.float32)
    win = gaussian_window_3d(side, out_span, output_stride=stride)
    spacing_ratio = (float(pitch_um) / float(sf)) / 2.4

    dev = torch.device(device)
    use_amp = bool(use_bf16 and dev.type == "cuda")
    model.eval()
    with torch.no_grad():
        for z0 in zs:
            rz = min(z0, work_d - sub_side)
            for y0 in ys:
                ry = min(y0, work_h - sub_side)
                for x0 in xs:
                    rx = min(x0, work_w - sub_side)
                    sub_np = work[rz : rz + sub_side, ry : ry + sub_side, rx : rx + sub_side]
                    # Strictly within-crop 4x upsampling (zero external voxels!).
                    sub_t = torch.from_numpy(np.ascontiguousarray(sub_np, dtype=np.float32)).to(dev)
                    up_t = F.interpolate(
                        sub_t[None, None], size=(side, side, side), mode="trilinear", align_corners=False
                    )[0, 0]
                    if cdf_match:
                        up_np = cdf_match_in_crop(up_t.cpu().numpy(), cdf_ref_quantiles)
                        up_t = torch.from_numpy(up_np).to(dev)
                    valid_t = tile_validity(up_t, tile=STOS_MASK_TILE)
                    if not bool(valid_t.any()):
                        continue
                    ct_t = torch.where(
                        valid_t,
                        _normalize_stos_ct(up_t, source_dtype=arr.dtype),
                        torch.zeros((), device=dev),
                    )
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        field_t = _forward_stos_window(model, ct_t[None], valid_t[None], spacing_ratio)
                    logit_np = shifted_field_logits(model, stos_mod, field_t.float())[0].cpu().numpy()

                    lim = out_span * stride
                    v_blk = (
                        valid_t[:lim, :lim, :lim]
                        .reshape(out_span, stride, out_span, stride, out_span, stride)
                        .any(dim=(1, 3, 5))
                        .cpu()
                        .numpy()
                    )
                    w_blk = np.where(v_blk, win, 0.0)
                    total[rz : rz + out_span, ry : ry + out_span, rx : rx + out_span] += w_blk * logit_np
                    weight[rz : rz + out_span, ry : ry + out_span, rx : rx + out_span] += w_blk

    prob = np.zeros((work_d, work_h, work_w), dtype=np.float32)
    seen = weight > 0.0
    prob[seen] = 1.0 / (1.0 + np.exp(-np.clip(total[seen] / weight[seen], -40.0, 40.0)))
    return prob[:d, :h, :w].astype(np.float32)


def predict_stos_volume(
    model: Any,
    stos_mod: Any,
    ct_zyx: np.ndarray,
    *,
    mode: str = "up4",
    pitch_um: float = 9.362,
    step_vx: int | None = None,
    cdf_match: bool = False,
    device: str = "cpu",
    use_bf16: bool = False,
    firewall: fw.HoldoutFirewall | None = None,
) -> np.ndarray:
    """Dispatch `scrollprize/stos` 3D ink inference in `'native'` or `'up4'` (`within_crop_sr`) mode."""
    if mode == "native":
        return predict_stos_native(
            model,
            stos_mod,
            ct_zyx,
            pitch_um=pitch_um,
            step=step_vx,
            cdf_match=cdf_match,
            device=device,
            use_bf16=use_bf16,
            firewall=firewall,
        )
    if mode in ("up4", "within_crop_sr"):
        return predict_stos_up4(
            model,
            stos_mod,
            ct_zyx,
            pitch_um=pitch_um,
            step_vx=step_vx,
            cdf_match=cdf_match,
            device=device,
            use_bf16=use_bf16,
            firewall=firewall,
        )
    raise ValueError(f"Unsupported stos inference mode {mode!r}; expected 'native' or 'up4'")


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy scoring: slab-thickness sweep, cross-section bleed, Arm T diff
# ---------------------------------------------------------------------------


def _score_surface_projection(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    pixel_um: float,
    cl_scores: np.ndarray | None = None,
    cl_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels).ravel() > 0).astype(np.uint8)
    prim = fw.score_3d_ink_predictions(s, y, pixel_um=float(pixel_um))
    roc_auc = st1.compute_roc_auc_fast(s, y)
    cs = s if cl_scores is None else np.asarray(cl_scores, dtype=np.float64).ravel()
    cy = y if cl_labels is None else (np.asarray(cl_labels).ravel() > 0).astype(np.uint8)
    cl_auc = st1.compute_roc_auc_fast(cs, cy)
    cl_ap = fw.weighted_average_precision_tied(cs, cy)
    return {
        "primary": prim,
        "weighted_ap": prim["weighted_ap"],
        "ap_lift_over_constant": prim["ap_lift_over_constant"],
        "roc_auc": round(roc_auc, 5) if roc_auc is not None else None,
        "centerline_roc_auc": round(cl_auc, 5) if cl_auc is not None else None,
        "centerline_ap": round(cl_ap, 5) if cl_ap is not None else None,
        "equal_fpr_recall": st1.compute_recall_at_fpr(s, y),
    }


def run_slab_thickness_sweep(
    pred_zyx: np.ndarray,
    origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    *,
    pitch_um: float = 9.362,
    base_shift_um: float = 0.0,
    half_widths_vx: Sequence[int] = SLAB_HALF_WIDTHS_VX,
) -> dict[str, Any]:
    """Sweep slab half-widths (`+-1, +-2, +-3, +-4 vx` around recto) per @Paul's Dec 5 ruling."""
    cl_2d = st1.compute_centerline_mask_2d(ink_2d)
    cl_sup = np.array(sup_2d, copy=True)
    cl_sup[(ink_2d > 0) & (~cl_2d)] = 0

    by_half_width: dict[str, dict[str, Any]] = {}
    best_hw: int | None = None
    best_ap = -1.0
    for hw in half_widths_vx:
        hw_i = int(hw)
        if hw_i < 0:
            raise ValueError(f"Slab half-width must be non-negative, got {hw}")
        taps_um = tuple(float(k) * float(pitch_um) for k in range(-hw_i, hw_i + 1))
        s_vec, y_vec, eff_um = ds.evaluate_3d_volume_on_mesh_crop(
            pred_zyx,
            origin_zyx,
            mesh,
            ink_2d,
            sup_2d,
            pitch_um=pitch_um,
            slab_offsets_um=taps_um,
            normal_shift_um=base_shift_um,
        )
        cl_s, cl_y, _ = ds.evaluate_3d_volume_on_mesh_crop(
            pred_zyx,
            origin_zyx,
            mesh,
            cl_2d.astype(np.uint8) * 255,
            cl_sup,
            pitch_um=pitch_um,
            slab_offsets_um=taps_um,
            normal_shift_um=base_shift_um,
        )
        scored = _score_surface_projection(
            s_vec,
            y_vec,
            pixel_um=eff_um,
            cl_scores=(cl_s if cl_s.size else None),
            cl_labels=(cl_y if cl_y.size else None),
        )
        scored["half_width_vx"] = hw_i
        scored["half_width_um"] = round(hw_i * float(pitch_um), 3)
        scored["taps_um"] = [round(v, 3) for v in taps_um]
        key = f"pm{hw_i}vx"
        by_half_width[key] = scored
        ap = scored["weighted_ap"]
        if ap is not None and float(ap) > best_ap:
            best_ap = float(ap)
            best_hw = hw_i

    return {
        "half_widths_vx": [int(v) for v in half_widths_vx],
        "by_half_width": by_half_width,
        "recommended_half_width_vx": best_hw,
        "best_weighted_ap": round(best_ap, 5) if best_hw is not None else None,
    }


def compute_cross_section_bleed(
    pred_zyx: np.ndarray,
    origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    *,
    pitch_um: float = 9.362,
    base_shift_um: float = 0.0,
    recto_sign: int = 1,
    ct_zyx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure cross-section bleed-through at `-28 um` (verso) and `+48 um` (next wrap)."""
    if recto_sign not in (1, -1):
        raise ValueError(f"recto_sign must be +1 or -1, got {recto_sign!r}")
    recto_s, recto_y, _ = ds.evaluate_3d_volume_on_mesh_crop(
        pred_zyx,
        origin_zyx,
        mesh,
        ink_2d,
        sup_2d,
        pitch_um=pitch_um,
        slab_offsets_um=RECTO_SLAB_TAPS_UM,
        normal_shift_um=base_shift_um,
    )
    verso_s, verso_y, _ = ds.evaluate_3d_volume_on_mesh_crop(
        pred_zyx,
        origin_zyx,
        mesh,
        ink_2d,
        sup_2d,
        pitch_um=pitch_um,
        slab_offsets_um=VERSO_BLEED_TAPS_UM,
        normal_shift_um=base_shift_um + float(recto_sign) * VERSO_BLEED_CENTER_UM,
    )
    wrap_s, wrap_y, _ = ds.evaluate_3d_volume_on_mesh_crop(
        pred_zyx,
        origin_zyx,
        mesh,
        ink_2d,
        sup_2d,
        pitch_um=pitch_um,
        slab_offsets_um=WRAP_BLEED_TAPS_UM,
        normal_shift_um=base_shift_um + float(recto_sign) * WRAP_BLEED_CENTER_UM,
    )

    recto_mean = float(recto_s.mean()) if recto_s.size else None
    verso_mean = float(verso_s.mean()) if verso_s.size else None
    wrap_mean = float(wrap_s.mean()) if wrap_s.size else None
    recto_pos_mean = float(recto_s[recto_y > 0].mean()) if bool((recto_y > 0).any()) else None
    verso_pos_mean = float(verso_s[verso_y > 0].mean()) if bool((verso_y > 0).any()) else None
    wrap_pos_mean = float(wrap_s[wrap_y > 0].mean()) if bool((wrap_y > 0).any()) else None

    air_mean: float | None = None
    if ct_zyx is not None:
        air_mask = np.asarray(ct_zyx) < 45.0
        if bool(air_mask.any()):
            air_mean = float(np.asarray(pred_zyx)[air_mask].mean())

    def _ratio(num: float | None, den: float | None) -> float | None:
        if num is None or den is None or den <= 1e-6:
            return None
        return round(num / den, 5)

    return {
        "recto_0um_mean": round(recto_mean, 5) if recto_mean is not None else None,
        "recto_0um_ink_mean": round(recto_pos_mean, 5) if recto_pos_mean is not None else None,
        "verso_m28um_mean": round(verso_mean, 5) if verso_mean is not None else None,
        "verso_m28um_ink_mean": round(verso_pos_mean, 5) if verso_pos_mean is not None else None,
        "verso_bleed_ratio": _ratio(verso_mean, recto_mean),
        "verso_ink_bleed_ratio": _ratio(verso_pos_mean, recto_pos_mean),
        "verso_m28um_ap": fw.weighted_average_precision_tied(verso_s, verso_y),
        "wrap_p48um_mean": round(wrap_mean, 5) if wrap_mean is not None else None,
        "wrap_p48um_ink_mean": round(wrap_pos_mean, 5) if wrap_pos_mean is not None else None,
        "wrap_bleed_ratio": _ratio(wrap_mean, recto_mean),
        "wrap_ink_bleed_ratio": _ratio(wrap_pos_mean, recto_pos_mean),
        "wrap_p48um_ap": fw.weighted_average_precision_tied(wrap_s, wrap_y),
        "recto_minus_verso_mean": (
            round(recto_mean - verso_mean, 5) if (recto_mean is not None and verso_mean is not None) else None
        ),
        "recto_minus_wrap_mean": (
            round(recto_mean - wrap_mean, 5) if (recto_mean is not None and wrap_mean is not None) else None
        ),
        "air_mean": round(air_mean, 5) if air_mean is not None else None,
        "air_spill_ratio": _ratio(air_mean, recto_mean),
    }


def evaluate_prediction_on_target(
    pred_zyx: np.ndarray,
    origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    *,
    target_id: str,
    pitch_um: float = 9.362,
    base_shift_um: float = 0.0,
    recto_sign: int = 1,
    ct_zyx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full benchmark scorecard for one target: primary metrics, slab sweep, and bleed ratios."""
    cl_2d = st1.compute_centerline_mask_2d(ink_2d)
    cl_sup = np.array(sup_2d, copy=True)
    cl_sup[(ink_2d > 0) & (~cl_2d)] = 0

    s_vec, y_vec, eff_um = ds.evaluate_3d_volume_on_mesh_crop(
        pred_zyx,
        origin_zyx,
        mesh,
        ink_2d,
        sup_2d,
        pitch_um=pitch_um,
        slab_offsets_um=RECTO_SLAB_TAPS_UM,
        normal_shift_um=base_shift_um,
    )
    cl_s, cl_y, _ = ds.evaluate_3d_volume_on_mesh_crop(
        pred_zyx,
        origin_zyx,
        mesh,
        cl_2d.astype(np.uint8) * 255,
        cl_sup,
        pitch_um=pitch_um,
        slab_offsets_um=RECTO_SLAB_TAPS_UM,
        normal_shift_um=base_shift_um,
    )
    scorecard = _score_surface_projection(
        s_vec,
        y_vec,
        pixel_um=eff_um,
        cl_scores=(cl_s if cl_s.size else None),
        cl_labels=(cl_y if cl_y.size else None),
    )
    slab_sweep = run_slab_thickness_sweep(
        pred_zyx,
        origin_zyx,
        mesh,
        ink_2d,
        sup_2d,
        pitch_um=pitch_um,
        base_shift_um=base_shift_um,
    )
    bleed = compute_cross_section_bleed(
        pred_zyx,
        origin_zyx,
        mesh,
        ink_2d,
        sup_2d,
        pitch_um=pitch_um,
        base_shift_um=base_shift_um,
        recto_sign=recto_sign,
        ct_zyx=ct_zyx,
    )
    out: dict[str, Any] = {
        "target_id": target_id,
        **scorecard,
        "slab_sweep": slab_sweep,
        "cross_section_bleed": bleed,
    }
    if target_id == W045_SEGMENT_ID:
        out["support_warning"] = W045_SUPPORT_WARNING
    return out


def aggregate_benchmark_buckets(
    per_target: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Group per-target scorecards into `known_answer`, `eval_clean`, and isolated `eval_w045_diagnostic`."""
    known_ids = sorted(k for k in per_target if k.startswith("PHerc0846B"))
    clean_ids = sorted(
        k for k in per_target if k != W045_SEGMENT_ID and k not in known_ids
    )
    w045_ids = [W045_SEGMENT_ID] if W045_SEGMENT_ID in per_target else []

    def _mean_field(ids: Sequence[str], key: str, nested: str | None = None) -> float | None:
        vals: list[float] = []
        for tid in ids:
            rec = per_target[tid]
            val = rec.get(nested, {}).get(key) if nested else rec.get(key)
            if val is not None and math.isfinite(float(val)):
                vals.append(float(val))
        return round(float(np.mean(vals)), 5) if vals else None

    def _bucket(ids: Sequence[str], warning: str | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "targets": list(ids),
            "mean_weighted_ap": _mean_field(ids, "weighted_ap"),
            "mean_ap_lift": _mean_field(ids, "ap_lift_over_constant"),
            "mean_centerline_roc_auc": _mean_field(ids, "centerline_roc_auc"),
            "mean_centerline_ap": _mean_field(ids, "centerline_ap"),
            "mean_verso_bleed_ratio": _mean_field(ids, "verso_bleed_ratio", nested="cross_section_bleed"),
            "mean_wrap_bleed_ratio": _mean_field(ids, "wrap_bleed_ratio", nested="cross_section_bleed"),
        }
        if warning:
            rec["support_warning"] = warning
        return rec

    out: dict[str, Any] = {
        "known_answer": _bucket(known_ids),
        "eval_clean": _bucket(clean_ids),
        "per_target": {k: dict(v) for k, v in sorted(per_target.items())},
    }
    if w045_ids:
        out["eval_w045_diagnostic"] = _bucket(w045_ids, warning=W045_SUPPORT_WARNING)
    return out


def compare_stos_vs_arm_t(
    stos_buckets: Mapping[str, Any],
    arm_t_buckets: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute head-to-head deltas (`stos - arm_t`) on `known_answer` and `eval_clean`."""
    deltas: dict[str, Any] = {}
    for bucket_name in ("known_answer", "eval_clean"):
        s_b = stos_buckets.get(bucket_name) or {}
        t_b = arm_t_buckets.get(bucket_name) or {}
        bucket_diff: dict[str, float | None] = {}
        for metric in (
            "mean_weighted_ap",
            "mean_ap_lift",
            "mean_centerline_roc_auc",
            "mean_centerline_ap",
            "mean_verso_bleed_ratio",
            "mean_wrap_bleed_ratio",
        ):
            sv, tv = s_b.get(metric), t_b.get(metric)
            bucket_diff[f"delta_{metric}"] = (
                round(float(sv) - float(tv), 5) if (sv is not None and tv is not None) else None
            )
        deltas[bucket_name] = bucket_diff
    return deltas


# ---------------------------------------------------------------------------
# Jan 10 Execution-Ladder Hooks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IrSupervisionGateSpec:
    """Gated Test 1 (`<= 12 CU`): Optical-IR (`Frag1`) + `stos` sparse scribble class shares.

    Pre-registers exact category shares (`ink` 0.50, `no_ink:verso:verso_fibre:air`
    `30:10:5:5`, `papyrus_threshold=0.25`) and pass/kill bar before any GPU launch.
    """

    name: str = "gated_test_1_optical_ir_plus_stos_scribbles"
    max_cu_budget: float = 12.0
    ir_source_scroll: str = "Frag1"
    category_shares: dict[str, float] = field(default_factory=lambda: dict(STOS_CATEGORY_SHARES))
    papyrus_threshold: float = STOS_PAPYRUS_THRESHOLD
    min_clean_eval_ap_lift: float = 0.05
    min_centerline_roc_auc: float = 0.65
    max_verso_bleed_ratio: float = 0.50
    max_wrap_bleed_ratio: float = 0.35
    target_gate_date: str = "2026-12-18"

    def __post_init__(self) -> None:
        if not (0.0 < self.max_cu_budget <= 12.0):
            raise ValueError(f"Gated Test 1 CU budget must lie in (0, 12], got {self.max_cu_budget}")
        if tuple(self.category_shares.keys()) != STOS_CATEGORIES:
            raise ValueError(
                f"category_shares keys must be {STOS_CATEGORIES}, got {tuple(self.category_shares)}"
            )
        total = sum(float(v) for v in self.category_shares.values())
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"category_shares must sum to 1.0, got {total}")
        if any(float(v) <= 0.0 for v in self.category_shares.values()):
            raise ValueError("all category_shares must be strictly positive")
        if not (0.0 < self.papyrus_threshold < 1.0):
            raise ValueError(f"papyrus_threshold must lie in (0, 1), got {self.papyrus_threshold}")

    def compute_balanced_shares(self, present_categories: Sequence[str]) -> dict[str, float]:
        """Exact mirror of upstream `stos/data.py:balanced_category_targets`."""
        present_set = set(present_categories)
        unknown = present_set - set(STOS_CATEGORIES)
        if unknown:
            raise ValueError(f"Unknown stos scribble categories: {sorted(unknown)}")
        present = np.array([cat in present_set for cat in STOS_CATEGORIES], dtype=bool)
        if not present.any():
            raise ValueError("At least one scribble category must be present")
        base = np.array([self.category_shares[cat] for cat in STOS_CATEGORIES], dtype=np.float64)
        shares = base * present.astype(np.float64)
        ink_share = float(self.category_shares["ink"])
        if present[0] and present[1:].any():
            shares[0] = ink_share
            shares[1:] = (1.0 - ink_share) * shares[1:] / shares[1:].sum()
        shares = shares / shares.sum()
        return {cat: round(float(val), 6) for cat, val in zip(STOS_CATEGORIES, shares, strict=True)}

    def evaluate_gate(self, metrics: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate pre-registered pass/kill bar on clean cross-scroll metrics."""
        reasons: list[str] = []
        ap_lift = metrics.get("ap_lift_over_constant")
        cl_auc = metrics.get("centerline_roc_auc")
        verso_bleed = metrics.get("verso_bleed_ratio")
        wrap_bleed = metrics.get("wrap_bleed_ratio")
        cu_used = metrics.get("cu_spent", 0.0)

        if float(cu_used) > self.max_cu_budget:
            reasons.append(f"cu_spent {cu_used} > max_cu_budget {self.max_cu_budget}")
        if ap_lift is None or float(ap_lift) < self.min_clean_eval_ap_lift:
            reasons.append(f"ap_lift {ap_lift} < {self.min_clean_eval_ap_lift}")
        if cl_auc is None or float(cl_auc) < self.min_centerline_roc_auc:
            reasons.append(f"centerline_roc_auc {cl_auc} < {self.min_centerline_roc_auc}")
        if verso_bleed is not None and float(verso_bleed) > self.max_verso_bleed_ratio:
            reasons.append(f"verso_bleed_ratio {verso_bleed} > {self.max_verso_bleed_ratio}")
        if wrap_bleed is not None and float(wrap_bleed) > self.max_wrap_bleed_ratio:
            reasons.append(f"wrap_bleed_ratio {wrap_bleed} > {self.max_wrap_bleed_ratio}")

        passed = not reasons
        return {
            "gate": self.name,
            "passed": passed,
            "decision": "PASS" if passed else "KILL",
            "reasons": reasons,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_cu_budget": self.max_cu_budget,
            "ir_source_scroll": self.ir_source_scroll,
            "category_shares": dict(self.category_shares),
            "papyrus_threshold": self.papyrus_threshold,
            "pass_kill_bar": {
                "min_clean_eval_ap_lift": self.min_clean_eval_ap_lift,
                "min_centerline_roc_auc": self.min_centerline_roc_auc,
                "max_verso_bleed_ratio": self.max_verso_bleed_ratio,
                "max_wrap_bleed_ratio": self.max_wrap_bleed_ratio,
            },
            "target_gate_date": self.target_gate_date,
        }


@dataclass(frozen=True)
class WiderCropCubicDistillHook:
    """Gated Test 2 (`2.5D -> 3D` Distillation): wider training-only teacher + cubic sub-voxel sampler.

    Uses a training-only wider teacher crop (`384 px` > `2.5 mm`, legal during training under
    @Paul's Dec 4 inference-only `2.5 mm` ruling `msg:1578475723738448074`) while enforcing
    strictly legal student inference (`<= 256 px` and `<= 2.5 mm`) and differentiable
    4-tap Catmull-Rom cubic-spline sub-voxel normal sampling via
    `vesuvius_lab.ink3d_model.sample_3d_cubic_catmull_rom` (`fd3938dc`).
    """

    name: str = "gated_test_2_wider_crop_cubic_distillation"
    teacher_crop_px: int = 384
    student_crop_px: int = 256
    pitch_um: float = 9.362
    normal_offsets_vx: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
    target_gate_date: str = "2026-12-18"
    rule_citation: str = "Paul Dec 4 2026 (msg:1578475723738448074): 2.5 mm window applies to inference only"

    def __post_init__(self) -> None:
        if int(self.teacher_crop_px) <= int(self.student_crop_px):
            raise ValueError(
                f"teacher_crop_px ({self.teacher_crop_px}) must exceed student_crop_px ({self.student_crop_px})"
            )
        if not (math.isfinite(self.pitch_um) and self.pitch_um > 0.0):
            raise ValueError(f"pitch_um must be positive finite, got {self.pitch_um!r}")

    def validate(self, firewall: fw.HoldoutFirewall | None = None) -> dict[str, Any]:
        """Verify student crop obeys `HoldoutFirewall` inference legality (`<= 256 px` & `<= 2.5 mm`)."""
        fwall = firewall or fw.HoldoutFirewall()
        fwall.assert_inference_crop_legal(int(self.student_crop_px), float(self.pitch_um))
        teacher_mm = round(int(self.teacher_crop_px) * float(self.pitch_um) / 1000.0, 4)
        student_mm = round(int(self.student_crop_px) * float(self.pitch_um) / 1000.0, 4)
        return {
            "valid": True,
            "teacher_crop_px_train_only": int(self.teacher_crop_px),
            "teacher_crop_mm_train_only": teacher_mm,
            "student_crop_px_inference": int(self.student_crop_px),
            "student_crop_mm_inference": student_mm,
            "inference_within_2p5mm": student_mm <= 2.5 + 1e-6,
            "holdout_manifest_sha256": fwall.manifest_sha256,
        }

    def assert_inference_crop_legal(
        self, crop_px: int, firewall: fw.HoldoutFirewall | None = None
    ) -> None:
        """Refuse using the training-only wider teacher crop at inference time."""
        fwall = firewall or fw.HoldoutFirewall()
        fwall.assert_inference_crop_legal(int(crop_px), float(self.pitch_um))

    def crop_teacher_to_student_core(
        self, teacher_bcdhw: Any, *, target_side: int | None = None
    ) -> Any:
        """Center-crop a training-only wider teacher tensor `[B, C, D, H, W]` to the student core."""
        side = int(self.student_crop_px if target_side is None else target_side)
        _, _, d, h, w = teacher_bcdhw.shape
        if side > min(d, h, w):
            raise ValueError(f"target_side={side} exceeds teacher spatial shape {(d, h, w)}")
        z0 = (d - side) // 2
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        return teacher_bcdhw[:, :, z0 : z0 + side, y0 : y0 + side, x0 : x0 + side]

    def sample_along_normals_cubic(
        self,
        volume_bcdhw: Any,
        normal_xyz_b3dhw: Any,
        *,
        offsets_vx: Sequence[float] | None = None,
    ) -> Any:
        """Sample `[B, C, D, H, W]` at sub-voxel normal offsets via exact Catmull-Rom cubic splines.

        Uses `vesuvius_lab.ink3d_model.sample_3d_cubic_catmull_rom` (`fd3938dc`), lazily
        importing `torch` only when invoked.
        """
        import torch

        from vesuvius_lab import ink3d_model as m3d

        offs = tuple(float(v) for v in (self.normal_offsets_vx if offsets_vx is None else offsets_vx))
        if not offs:
            raise ValueError("offsets_vx must be non-empty")
        _, _, d, h, w = volume_bcdhw.shape
        zz, yy, xx = torch.meshgrid(
            torch.arange(d, device=volume_bcdhw.device, dtype=torch.float32),
            torch.arange(h, device=volume_bcdhw.device, dtype=torch.float32),
            torch.arange(w, device=volume_bcdhw.device, dtype=torch.float32),
            indexing="ij",
        )
        base_zyx = torch.stack((zz, yy, xx), dim=-1).unsqueeze(0)  # [1, D, H, W, 3]
        # normal_xyz is [B, 3, D, H, W] in (x, y, z) -> convert to (z, y, x) delta
        n_zyx = torch.stack(
            (normal_xyz_b3dhw[:, 2], normal_xyz_b3dhw[:, 1], normal_xyz_b3dhw[:, 0]), dim=-1
        ).float()
        samples = [
            m3d.sample_3d_cubic_catmull_rom(volume_bcdhw, base_zyx + off * n_zyx) for off in offs
        ]
        return torch.stack(samples, dim=1)  # [B, K, C, D, H, W]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "teacher_crop_px_train_only": int(self.teacher_crop_px),
            "teacher_crop_mm_train_only": round(int(self.teacher_crop_px) * float(self.pitch_um) / 1000.0, 4),
            "student_crop_px_inference": int(self.student_crop_px),
            "student_crop_mm_inference": round(int(self.student_crop_px) * float(self.pitch_um) / 1000.0, 4),
            "pitch_um": float(self.pitch_um),
            "normal_offsets_vx": [float(v) for v in self.normal_offsets_vx],
            "cubic_sampler": "vesuvius_lab.ink3d_model.sample_3d_cubic_catmull_rom",
            "rule_citation": self.rule_citation,
            "target_gate_date": self.target_gate_date,
        }


def build_jan10_execution_ladder() -> dict[str, Any]:
    """Build the complete JSON-serializable Jan 10 $150K 3D Ink Prize execution ladder."""
    ir_gate = IrSupervisionGateSpec()
    distill_hook = WiderCropCubicDistillHook()
    return {
        "schema": "vesuvius_jan10_execution_ladder/v1",
        "prize_deadline": "2027-01-10T23:59:00-08:00",
        "holdout_policy": {
            "sealed_scrolls": sorted(fw.SEALED_SCROLLS),
            "gp_holdout_manifest_sha256": fw.EXPECTED_HOLDOUT_MANIFEST_SHA256,
            "inference_max_crop_mm": fw.MAX_PRIZE_CROP_UM / 1000.0,
            "inference_max_crop_voxels": fw.MAX_PRIZE_CROP_VOXELS,
        },
        "stages": [
            {
                "stage": "stage_0_zero_cu_stos_benchmark",
                "target_date": "2026-12-07",
                "cu_budget": 0.0,
                "description": (
                    "Benchmark MIT scrollprize/stos (native + up4 within-crop SR + optional --cdf-match) "
                    "head-to-head against Arm T (reader-v3 + reader-v4) on PHerc0846B_apanta and "
                    "PHerc0139 eval_clean (w040/w044; w045 separated), with +-1..+-4 vx slab sweep "
                    "and -28 um / +48 um cross-section bleed ratios."
                ),
                "weights_dir_default": str(DEFAULT_STOS_DIR),
                "fetch_script": FETCH_SCRIPT_RELPATH,
            },
            {
                "stage": "stage_1_dec18_lift_gate",
                "target_date": "2026-12-18",
                "gated_test_1": ir_gate.to_dict(),
                "gated_test_2": distill_hook.to_dict(),
            },
            {
                "stage": "stage_2_dec28_scaled_run",
                "target_date": "2026-12-28",
                "description": (
                    "Scale ONLY arms passing the Dec 18 lift gate on clean non-GP + verified lower-2/3 "
                    "donors (zero GP-13 top-third overlap, PHerc0841 sealed)."
                ),
            },
            {
                "stage": "stage_3_jan08_reproducibility_dry_run",
                "target_date": "2027-01-08",
                "description": (
                    "Lock WEIGHTS.json, multiscale uint8 OME-Zarr z-ROI CLI output, Parquet/S3 "
                    "training manifest, and evidence-backed preferred slab thickness recommendation."
                ),
            },
        ],
    }


# ---------------------------------------------------------------------------
# Cached non-holdout target loaders & CLI
# ---------------------------------------------------------------------------


def validate_roi_side(
    roi_side: int,
    *,
    pitch_um: float = 9.362,
    firewall: fw.HoldoutFirewall | None = None,
) -> int:
    """Validate `--roi-side` strictly obeys `1 <= roi_side <= 256` and `<= 2.5 mm`."""
    side = int(roi_side)
    if side < 1:
        raise ValueError(f"--roi-side must be a positive integer, got {roi_side!r}")
    fwall = firewall or fw.HoldoutFirewall()
    fwall.assert_inference_crop_legal(side, float(pitch_um))
    return side


def resolve_up4_step_vx(up4_step_vx: int | None, *, run_cached_eval: bool) -> int | None:
    """Resolve `up4` sliding-window step (defaults to `31` non-overlapping on CPU for `--run-cached-eval`)."""
    if up4_step_vx is not None:
        step = int(up4_step_vx)
        if step < 1:
            raise ValueError(f"--up4-step-vx must be a positive integer, got {up4_step_vx!r}")
        return step
    if run_cached_eval:
        return DEFAULT_CACHED_UP4_STEP_VX
    return None


def resolve_arm_t_checkpoints(
    explicit: Sequence[Path] | None = None,
    *,
    default_dirs: Sequence[Path] = DEFAULT_ARM_T_CHECKPOINT_DIRS,
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Resolve and SHA-verify Paul-cleared Arm T checkpoints (`reader-v3`, `reader-v4`)."""
    from vesuvius_lab import ink3d_arm_t as arm_t

    paths: list[Path] = []
    if explicit:
        paths = [Path(p) for p in explicit]
    else:
        for ckpt_dir in default_dirs:
            found = sorted(ckpt_dir.rglob("*.pth")) if ckpt_dir.is_dir() else []
            if not found:
                raise FileNotFoundError(
                    f"Missing Arm T checkpoint (*.pth) under {ckpt_dir}; pass --arm-t-checkpoints explicitly."
                )
            paths.append(found[0])

    provenance = [arm_t.assert_arm_t_checkpoint_provenance(p) for p in paths]
    return paths, provenance


def _find_first_tifxyz_dir(parent: Path) -> Path:
    if not parent.is_dir():
        raise FileNotFoundError(f"Expected tifxyz parent directory at {parent}")
    for cand in sorted(parent.iterdir()):
        if cand.is_dir() and (cand / "x.tif").is_file():
            return cand
    raise FileNotFoundError(f"No tifxyz mesh directory (containing x.tif) found under {parent}")


def _find_first_tif_file(parent: Path) -> Path:
    if not parent.is_dir():
        raise FileNotFoundError(f"Expected reference TIFF directory at {parent}")
    for pattern in ("*.tif", "*.tiff"):
        matches = sorted(parent.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No reference *.tif* file found under {parent}")


def load_cached_0846b_apanta_target(
    *,
    roi_side: int = DEFAULT_CACHED_ROI_SIDE,
    ct_url: str = DEFAULT_0846B_CT_URL,
    zarr_cache_dir: Path = DEFAULT_0846B_ZARR_CACHE,
    awarded_dir: Path = DEFAULT_0846B_AWARDED_DIR,
    block_origin_zyx: tuple[int, int, int] = DEFAULT_0846B_BLOCK_ORIGIN_ZYX,
    block_shape_zyx: tuple[int, int, int] = DEFAULT_0846B_BLOCK_SHAPE_ZYX,
    uv_bbox_rc: tuple[int, int, int, int] = DEFAULT_0846B_UV_BBOX_RC,
    ink_threshold: float = 0.50,
    requested_blank_threshold: float = 0.15,
    firewall: fw.HoldoutFirewall | None = None,
) -> dict[str, Any]:
    """Load cached non-holdout `PHerc0846B_apanta` (`known_answer`, unseen by `stos`).

    Selects a surface-centered `roi_side^3` sub-cube inside the cached `256^3` block
    covering `uv_bbox_rc` with both high-confidence ink (`ref >= 0.50`) and clean blank
    papyrus (preferring `ref <= 0.15`, and transparently falling back to `0.26`/`0.28`
    when `reader-v3_raw.tif`'s papyrus baseline floor sits above `0.15`, excluding the
    ambiguous middle band from `sup_2d`).
    """
    import tifffile

    from vesuvius_lab import ink3d_orientation_audit as oa
    from vesuvius_lab import surface_growth as sg

    pitch_um = 9.362
    fwall = firewall or fw.HoldoutFirewall()
    side = validate_roi_side(roi_side, pitch_um=pitch_um, firewall=fwall)
    bz0, by0, bx0 = (int(v) for v in block_origin_zyx)
    bdz, bdy, bdx = (int(v) for v in block_shape_zyx)
    if side > min(bdz, bdy, bdx):
        raise ValueError(f"roi_side={side} exceeds cached block shape {block_shape_zyx}")

    # Firewall check BEFORE reading any CT voxel.
    validate_benchmark_target(
        "PHerc0846B",
        bz0,
        bz0 + bdz,
        crop_voxels=side,
        pitch_um=pitch_um,
        volume_id="20250804142305",
        firewall=fwall,
        context="eval_stos_baseline:load_cached_0846b_apanta_block",
    )

    mesh_dir = _find_first_tifxyz_dir(awarded_dir / "input")
    ref_path = _find_first_tif_file(awarded_dir / "output")
    mesh = tifxyz.read_tifxyz(mesh_dir)
    ref_raw = tifffile.imread(str(ref_path)).astype(np.float32)
    if float(ref_raw.max()) > 1.5:
        ref_img = ref_raw / 255.0
    else:
        ref_img = ref_raw

    r0, r1, c0, c1 = (int(v) for v in uv_bbox_rc)
    uv_mask = np.zeros(ref_img.shape, dtype=bool)
    uv_mask[r0:r1, c0:c1] = True
    ref_uv = ref_img[r0:r1, c0:c1]
    n_blank_at_req = int((ref_uv <= float(requested_blank_threshold)).sum())

    # Choose clean blank threshold transparently; exclude ambiguous (blank_thr, ink_thr) band.
    blank_thr = float(requested_blank_threshold)
    if n_blank_at_req < 500:
        for cand_thr in (0.26, 0.28, 0.30, 0.35):
            if int((ref_uv <= cand_thr).sum()) >= 500:
                blank_thr = cand_thr
                break

    ink_mask = (uv_mask & (ref_img >= float(ink_threshold))).astype(np.uint8) * 255
    sup_mask = (uv_mask & ((ref_img >= float(ink_threshold)) | (ref_img <= blank_thr))).astype(np.uint8)
    full_uv_sup_mask = uv_mask.astype(np.uint8)

    # Select deterministic surface-centered sub-cube maximizing min(n_pos, n_neg) inside cached block.
    stride = float(mesh.stride)
    gr0 = max(0, int(r0 / stride))
    gr1 = min(mesh.grid_shape[0], math.ceil(r1 / stride))
    gc0 = max(0, int(c0 / stride))
    gc1 = min(mesh.grid_shape[1], math.ceil(c1 / stride))
    dummy = np.zeros((side, side, side), dtype=np.float32)
    half = side // 2
    best_choice: tuple[int, tuple[int, int, int], int, int] | None = None
    for rg in range(gr0 + 1, max(gr0 + 2, gr1 - 1), 2):
        for cg in range(gc0 + 1, max(gc0 + 2, gc1 - 1), 2):
            if not bool(mesh.valid[rg, cg]):
                continue
            cx_m, cy_m, cz_m = (float(mesh.xyz[k, rg, cg]) for k in range(3))
            oz = int(np.clip(round(cz_m) - half, bz0, bz0 + bdz - side))
            oy = int(np.clip(round(cy_m) - half, by0, by0 + bdy - side))
            ox = int(np.clip(round(cx_m) - half, bx0, bx0 + bdx - side))
            _, y_v, _ = ds.evaluate_3d_volume_on_mesh_crop(
                dummy, (oz, oy, ox), mesh, ink_mask, sup_mask, pitch_um=pitch_um, slab_offsets_um=(0.0,)
            )
            n_pos_c = int((y_v > 0).sum())
            n_neg_c = int((y_v == 0).sum())
            score_c = min(n_pos_c, n_neg_c)
            if best_choice is None or score_c > best_choice[0]:
                best_choice = (score_c, (oz, oy, ox), n_pos_c, n_neg_c)
    if best_choice is None or best_choice[0] <= 0:
        raise RuntimeError(
            f"Could not find a {side}^3 PHerc0846B_apanta sub-cube with both ink and blank papyrus."
        )
    _, origin_zyx, n_pos, n_neg = best_choice

    # Re-validate exact sub-cube origin via HoldoutFirewall before reading CT.
    validate_benchmark_target(
        "PHerc0846B",
        origin_zyx[0],
        origin_zyx[0] + side,
        crop_voxels=side,
        pitch_um=pitch_um,
        volume_id="20250804142305",
        firewall=fwall,
        context="eval_stos_baseline:PHerc0846B_apanta",
    )

    _, y_full, _ = ds.evaluate_3d_volume_on_mesh_crop(
        dummy, origin_zyx, mesh, ink_mask, full_uv_sup_mask, pitch_um=pitch_um, slab_offsets_um=(0.0,)
    )
    _, y_req_blank, _ = ds.evaluate_3d_volume_on_mesh_crop(
        dummy,
        origin_zyx,
        mesh,
        (uv_mask & (ref_img <= float(requested_blank_threshold))).astype(np.uint8),
        full_uv_sup_mask,
        pitch_um=pitch_um,
        slab_offsets_um=(0.0,),
    )
    n_total_mesh = int(y_full.size)
    n_excluded = n_total_mesh - (n_pos + n_neg)

    reader = sg.HttpZarrReader(ct_url, cache_dir=zarr_cache_dir)
    z0, y0, x0 = origin_zyx
    ct_zyx = reader.read((z0, y0, x0), (z0 + side, y0 + side, x0 + side))
    geom_witness = oa.compute_mesh_geometric_inward_witness(
        mesh, volume_shape_zyx=tuple(int(v) for v in reader.shape)
    )
    recto_sign = int(geom_witness["sign_geom"])

    q_vals = np.percentile(ref_uv, [0, 5, 10, 25, 50, 75, 90, 95, 100])
    target_meta: dict[str, Any] = {
        "target_id": "PHerc0846B_apanta",
        "group": "known_answer",
        "scroll": "PHerc0846B",
        "volume_id": "20250804142305",
        "stos_in_domain_scroll": False,
        "label_source": "published_surface_reader_v3_raw_tif_proxy",
        "arm_t_overlap_caveat": (
            "Arm T ensembles stock reader-v3 + reader-v4, so agreement with the published "
            "reader-v3 surface map is an upper-bound reference proxy for Arm T rather than "
            "independent human pixel ground truth."
        ),
        "mesh_path": str(mesh_dir),
        "ref_ink_path": str(ref_path),
        "zarr_cache_dir": str(zarr_cache_dir),
        "uv_bbox_rc": [r0, r1, c0, c1],
        "origin_zyx": list(origin_zyx),
        "roi_shape_zyx": [side, side, side],
        "pitch_um": pitch_um,
        "recto_sign": recto_sign,
        "geom_witness": geom_witness,
        "ref_ink_threshold": float(ink_threshold),
        "ref_blank_threshold_requested": float(requested_blank_threshold),
        "ref_blank_threshold_used": float(blank_thr),
        "ref_blank_pixels_at_015_in_uv_bbox": n_blank_at_req,
        "ref_blank_pixels_at_015_in_subcube": int((y_req_blank > 0).sum()),
        "ref_uv_quantiles_p0_5_10_25_50_75_90_95_100": [round(float(v), 4) for v in q_vals],
        "n_total_mesh_px": n_total_mesh,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_excluded_ambiguous": n_excluded,
        "prevalence_in_sup": round(n_pos / max(1, n_pos + n_neg), 5),
    }
    return {
        "target_id": "PHerc0846B_apanta",
        "scroll": "PHerc0846B",
        "volume_id": "20250804142305",
        "pitch_um": pitch_um,
        "origin_zyx": origin_zyx,
        "ct_zyx": ct_zyx,
        "mesh": mesh,
        "ink_2d": ink_mask,
        "sup_2d": sup_mask,
        "aux_full_surface_sup_2d": full_uv_sup_mask,
        "base_shift_um": 0.0,
        "recto_sign": recto_sign,
        "target_metadata": target_meta,
    }


def load_cached_0139_w040_target(
    *,
    roi_side: int = DEFAULT_CACHED_ROI_SIDE,
    ct_url: str = DEFAULT_0139_CT_URL,
    zarr_cache_dir: Path = DEFAULT_0139_ZARR_CACHE,
    w040_dir: Path = DEFAULT_0139_W040_DIR,
    center_zyx: tuple[int, int, int] = DEFAULT_0139_W040_CENTER_ZYX,
    firewall: fw.HoldoutFirewall | None = None,
) -> dict[str, Any]:
    """Load cached non-holdout `PHerc0139-w040` (`eval_clean`, human labels; in-domain for `stos`)."""
    from vesuvius_lab import ink3d_orientation_audit as oa
    from vesuvius_lab import surface_growth as sg

    pitch_um = 9.362
    fwall = firewall or fw.HoldoutFirewall()
    side = validate_roi_side(roi_side, pitch_um=pitch_um, firewall=fwall)
    half = side // 2
    origin_zyx = (
        int(center_zyx[0]) - half,
        int(center_zyx[1]) - half,
        int(center_zyx[2]) - half,
    )

    # Firewall check BEFORE reading any CT voxel.
    validate_benchmark_target(
        "PHerc0139",
        origin_zyx[0],
        origin_zyx[0] + side,
        crop_voxels=side,
        pitch_um=pitch_um,
        volume_id="20250728140407",
        firewall=fwall,
        context="eval_stos_baseline:PHerc0139-w040",
    )

    mesh = tifxyz.read_tifxyz(w040_dir / "mesh")
    ink_2d = np.load(w040_dir / "ink_2d.npy")
    sup_2d = np.load(w040_dir / "sup_2d.npy")

    dummy = np.zeros((side, side, side), dtype=np.float32)
    _, y_v, _ = ds.evaluate_3d_volume_on_mesh_crop(
        dummy, origin_zyx, mesh, ink_2d, sup_2d, pitch_um=pitch_um, slab_offsets_um=(0.0,)
    )
    n_pos = int((y_v > 0).sum())
    n_neg = int((y_v == 0).sum())
    if n_pos <= 0 or n_neg <= 0:
        raise RuntimeError(
            f"PHerc0139-w040 {side}^3 cube at {origin_zyx} lacks both classes (n_pos={n_pos}, n_neg={n_neg})"
        )

    reader = sg.HttpZarrReader(ct_url, cache_dir=zarr_cache_dir)
    z0, y0, x0 = origin_zyx
    ct_zyx = reader.read((z0, y0, x0), (z0 + side, y0 + side, x0 + side))
    geom_witness = oa.compute_mesh_geometric_inward_witness(
        mesh, volume_shape_zyx=tuple(int(v) for v in reader.shape)
    )
    recto_sign = int(geom_witness["sign_geom"])

    target_meta: dict[str, Any] = {
        "target_id": "PHerc0139-w040",
        "group": "eval_clean",
        "scroll": "PHerc0139",
        "volume_id": "20250728140407",
        "stos_in_domain_scroll": True,
        "stos_domain_note": (
            "PHerc0139 was one of scrollprize/stos's 6 2.4 um training scrolls; results on "
            "PHerc0139-w040 measure in-domain transfer across scan resolution (2.4 um -> 9.362 um), "
            "NOT unseen-scroll generalization."
        ),
        "label_source": "human_ink_2d_and_sup_2d",
        "w040_dir": str(w040_dir),
        "zarr_cache_dir": str(zarr_cache_dir),
        "center_zyx": [int(v) for v in center_zyx],
        "origin_zyx": list(origin_zyx),
        "roi_shape_zyx": [side, side, side],
        "pitch_um": pitch_um,
        "recto_sign": recto_sign,
        "geom_witness": geom_witness,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_sup": n_pos + n_neg,
        "prevalence_in_sup": round(n_pos / max(1, n_pos + n_neg), 5),
    }
    return {
        "target_id": "PHerc0139-w040",
        "scroll": "PHerc0139",
        "volume_id": "20250728140407",
        "pitch_um": pitch_um,
        "origin_zyx": origin_zyx,
        "ct_zyx": ct_zyx,
        "mesh": mesh,
        "ink_2d": ink_2d,
        "sup_2d": sup_2d,
        "base_shift_um": 0.0,
        "recto_sign": recto_sign,
        "target_metadata": target_meta,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="0-CU MIT scrollprize/stos benchmark vs Arm T and Jan 10 execution ladder."
    )
    ap.add_argument(
        "--stos-dir",
        type=Path,
        default=DEFAULT_STOS_DIR,
        help=f"Directory holding {DEFAULT_WEIGHTS_FILENAME} and {DEFAULT_MODEL_FILENAME} (read-only).",
    )
    ap.add_argument(
        "--weights-filename",
        default=DEFAULT_WEIGHTS_FILENAME,
        help="Checkpoint filename inside --stos-dir.",
    )
    ap.add_argument(
        "--expected-sha256",
        default=None,
        help="Optional SHA-256 digest to enforce before torch.load(weights_only=True).",
    )
    ap.add_argument(
        "--mode",
        choices=("native", "up4", "both"),
        default="both",
        help="Inference mode: native (128^3 stride-4), up4 (within_crop_sr), or both.",
    )
    ap.add_argument(
        "--cdf-match",
        action="store_true",
        help="Apply strictly in-crop CDF matching to canonical 2.4 um reference quantiles.",
    )
    ap.add_argument(
        "--run-cached-eval",
        action="store_true",
        help=(
            "Run the 4-arm 0-CU head-to-head benchmark (stos_native, stos_up4, stos_up4_cdf, arm_t) "
            "on cached non-holdout PHerc0846B_apanta and PHerc0139-w040 sub-cubes."
        ),
    )
    ap.add_argument(
        "--roi-side",
        type=int,
        default=DEFAULT_CACHED_ROI_SIDE,
        help="Cubic ROI side in voxels for --run-cached-eval (default: 96; strictly <= 256 and <= 2.5 mm).",
    )
    ap.add_argument(
        "--up4-step-vx",
        type=int,
        default=None,
        help=(
            "Sliding-window step in native voxels for up4 mode "
            "(defaults to 31 non-overlapping on CPU when --run-cached-eval is active)."
        ),
    )
    ap.add_argument(
        "--arm-t-checkpoints",
        type=Path,
        nargs="*",
        default=None,
        help="Optional cleared Arm T checkpoints (reader-v3, reader-v4) for head-to-head comparison.",
    )
    ap.add_argument(
        "--device",
        default="cpu",
        help="Torch device (default: cpu for 0-CU evaluation).",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path for structured JSON benchmark summary (never on D:\\ if dirty).",
    )
    ap.add_argument(
        "--print-ladder",
        action="store_true",
        help="Print the Jan 10 execution ladder JSON and exit 0 (torch-free).",
    )
    return ap


def run_head_to_head_benchmark(
    model: Any,
    stos_mod: Any,
    targets: Sequence[Mapping[str, Any]],
    *,
    modes: Sequence[str] = ("native", "up4"),
    cdf_match: bool = False,
    step_vx: int | None = None,
    arm_specs: Sequence[tuple[str, str, bool]] | None = None,
    arm_t_predictor: Any | None = None,
    device: str = "cpu",
    use_bf16: bool = False,
    firewall: fw.HoldoutFirewall | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run `stos` (`native`/`up4`/`up4_cdf`) and optional Arm T head-to-head on validated target cubes.

    Each target dict provides: `target_id`, `scroll`, `volume_id`, `pitch_um`,
    `origin_zyx`, `ct_zyx`, `mesh` (`Tifxyz`), `ink_2d`, `sup_2d`, and optional
    `base_shift_um`, `recto_sign`, `target_metadata`, `aux_full_surface_sup_2d`.
    Every target passes `validate_benchmark_target` before any model forward pass.
    """
    fwall = firewall or fw.HoldoutFirewall()
    resolved_specs: list[tuple[str, str, bool]] = (
        [(str(name), str(mode), bool(cm)) for name, mode, cm in arm_specs]
        if arm_specs is not None
        else [(f"stos_{m}", str(m), bool(cdf_match)) for m in modes]
    )
    arm_per_target: dict[str, dict[str, dict[str, Any]]] = {name: {} for name, _, _ in resolved_specs}
    arm_wall_s: dict[str, dict[str, float]] = {name: {} for name, _, _ in resolved_specs}
    if arm_t_predictor is not None:
        arm_per_target["arm_t"] = {}
        arm_wall_s["arm_t"] = {}
    firewall_receipts: dict[str, dict[str, Any]] = {}
    target_metadata: dict[str, dict[str, Any]] = {}

    def _score_with_aux(
        pred: np.ndarray,
        origin: tuple[int, int, int],
        mesh: tifxyz.Tifxyz,
        ink_2d: np.ndarray,
        sup_2d: np.ndarray,
        *,
        tid: str,
        pitch_um: float,
        base_shift_um: float,
        recto_sign: int,
        ct: np.ndarray,
        aux_full_sup: np.ndarray | None,
        t_meta: Mapping[str, Any] | None,
        wall_s: float,
        extra_diag: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec = evaluate_prediction_on_target(
            pred,
            origin,
            mesh,
            ink_2d,
            sup_2d,
            target_id=tid,
            pitch_um=pitch_um,
            base_shift_um=base_shift_um,
            recto_sign=recto_sign,
            ct_zyx=ct,
        )
        rec["wall_s"] = round(float(wall_s), 3)
        if t_meta is not None and "stos_in_domain_scroll" in t_meta:
            rec["stos_in_domain_scroll"] = bool(t_meta["stos_in_domain_scroll"])
        if aux_full_sup is not None:
            s_full, y_full, eff_um = ds.evaluate_3d_volume_on_mesh_crop(
                pred,
                origin,
                mesh,
                ink_2d,
                aux_full_sup,
                pitch_um=pitch_um,
                slab_offsets_um=RECTO_SLAB_TAPS_UM,
                normal_shift_um=base_shift_um,
            )
            rec["full_surface_ref_ge_05"] = _score_surface_projection(
                s_full, y_full, pixel_um=eff_um
            )
        if extra_diag is not None:
            rec["arm_t_diag"] = dict(extra_diag)
        return rec

    for tgt in targets:
        tid = str(tgt["target_id"])
        scroll = str(tgt["scroll"])
        pitch_um = float(tgt.get("pitch_um", 9.362))
        origin = tuple(int(v) for v in tgt["origin_zyx"])
        ct = np.asarray(tgt["ct_zyx"])
        crop_limit = min(int(fw.MAX_PRIZE_CROP_VOXELS), int(max(ct.shape)))
        firewall_receipts[tid] = validate_benchmark_target(
            scroll,
            origin[0],
            origin[0] + int(ct.shape[0]),
            crop_voxels=crop_limit,
            pitch_um=pitch_um,
            volume_id=tgt.get("volume_id"),
            firewall=fwall,
            context=f"eval_stos_baseline:{tid}",
        )
        mesh = tgt["mesh"]
        ink_2d = np.asarray(tgt["ink_2d"])
        sup_2d = np.asarray(tgt["sup_2d"])
        aux_full_sup = (
            np.asarray(tgt["aux_full_surface_sup_2d"])
            if tgt.get("aux_full_surface_sup_2d") is not None
            else None
        )
        base_shift_um = float(tgt.get("base_shift_um", 0.0))
        recto_sign = int(tgt.get("recto_sign", 1))
        t_meta = tgt.get("target_metadata")
        if isinstance(t_meta, Mapping):
            target_metadata[tid] = dict(t_meta)

        for arm_name, mode, arm_cdf in resolved_specs:
            arm_step = step_vx if mode in ("up4", "within_crop_sr") else None
            if verbose:
                print(
                    f"[eval_stos_baseline] {tid} | {arm_name} (mode={mode}, cdf_match={arm_cdf}, step_vx={arm_step})...",
                    flush=True,
                )
            t_arm = time.perf_counter()
            pred = predict_stos_volume(
                model,
                stos_mod,
                ct,
                mode=mode,
                pitch_um=pitch_um,
                step_vx=arm_step,
                cdf_match=arm_cdf,
                device=device,
                use_bf16=use_bf16,
                firewall=fwall,
            )
            dt_arm = time.perf_counter() - t_arm
            arm_wall_s[arm_name][tid] = round(dt_arm, 3)
            rec = _score_with_aux(
                pred,
                origin,
                mesh,
                ink_2d,
                sup_2d,
                tid=tid,
                pitch_um=pitch_um,
                base_shift_um=base_shift_um,
                recto_sign=recto_sign,
                ct=ct,
                aux_full_sup=aux_full_sup,
                t_meta=t_meta if isinstance(t_meta, Mapping) else None,
                wall_s=dt_arm,
            )
            arm_per_target[arm_name][tid] = rec
            if verbose:
                print(
                    f"[eval_stos_baseline] {tid} | {arm_name} done in {dt_arm:.2f}s "
                    f"wAP={rec['weighted_ap']} lift={rec['ap_lift_over_constant']} "
                    f"clAUC={rec['centerline_roc_auc']}",
                    flush=True,
                )

        if arm_t_predictor is not None:
            from vesuvius_lab import ink3d_arm_t as arm_t

            if verbose:
                print(f"[eval_stos_baseline] {tid} | arm_t (reader-v3 + reader-v4)...", flush=True)
            t_arm = time.perf_counter()
            arm_t_out = arm_t.predict_volume_roi_arm_t(
                arm_t_predictor,
                ct,
                crop_size=min(256, int(min(ct.shape))),
                stride=min(128, int(min(ct.shape))),
            )
            if isinstance(arm_t_out, tuple):
                pred_t, arm_t_diag = arm_t_out
            else:
                pred_t, arm_t_diag = arm_t_out, None
            dt_arm = time.perf_counter() - t_arm
            arm_wall_s["arm_t"][tid] = round(dt_arm, 3)
            rec_t = _score_with_aux(
                pred_t,
                origin,
                mesh,
                ink_2d,
                sup_2d,
                tid=tid,
                pitch_um=pitch_um,
                base_shift_um=base_shift_um,
                recto_sign=recto_sign,
                ct=ct,
                aux_full_sup=aux_full_sup,
                t_meta=t_meta if isinstance(t_meta, Mapping) else None,
                wall_s=dt_arm,
                extra_diag=arm_t_diag if isinstance(arm_t_diag, Mapping) else None,
            )
            arm_per_target["arm_t"][tid] = rec_t
            if verbose:
                print(
                    f"[eval_stos_baseline] {tid} | arm_t done in {dt_arm:.2f}s "
                    f"wAP={rec_t['weighted_ap']} lift={rec_t['ap_lift_over_constant']} "
                    f"clAUC={rec_t['centerline_roc_auc']}",
                    flush=True,
                )

    arms = {name: aggregate_benchmark_buckets(res) for name, res in arm_per_target.items()}
    comparisons: dict[str, Any] = {}
    if "arm_t" in arms:
        for name, buckets in arms.items():
            if name != "arm_t":
                comparisons[f"{name}_minus_arm_t"] = compare_stos_vs_arm_t(buckets, arms["arm_t"])
    return {
        "firewall_receipts": firewall_receipts,
        "target_metadata": target_metadata,
        "arm_wall_s": arm_wall_s,
        "arms": arms,
        "head_to_head": comparisons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.print_ladder:
        print(json.dumps(build_jan10_execution_ladder(), indent=2))
        return 0

    firewall = fw.HoldoutFirewall()
    up4_step_vx = resolve_up4_step_vx(args.up4_step_vx, run_cached_eval=bool(args.run_cached_eval))
    if args.run_cached_eval:
        validate_roi_side(args.roi_side, pitch_um=9.362, firewall=firewall)

    preflight = preflight_stos_dir(args.stos_dir, weights_filename=args.weights_filename)
    if not preflight["ready"]:
        print(preflight["message"])
        return 0

    t0 = time.perf_counter()
    audited_targets = [
        {
            "target_id": spec.target_id,
            "group": spec.group,
            "firewall": validate_benchmark_target(
                spec.scroll,
                spec.origin_zyx[0],
                spec.origin_zyx[0] + spec.shape_zyx[0],
                crop_voxels=min(256, max(spec.shape_zyx)),
                pitch_um=spec.pitch_um,
                volume_id=spec.volume_id,
                firewall=firewall,
                context=f"eval_stos_baseline:{spec.target_id}",
            ),
            "support_warning": spec.support_warning,
        }
        for spec in BENCHMARK_TARGETS
    ]
    model, stos_mod, meta = load_stos_checkpoint(
        args.stos_dir,
        weights_filename=args.weights_filename,
        device=args.device,
        expected_sha256=args.expected_sha256,
    )
    param_count = int(sum(p.numel() for p in model.parameters()))
    checkpoint_summary = {
        **meta,
        "param_count": param_count,
        "has_ink_logits": hasattr(stos_mod, "ink_logits"),
    }

    if not args.run_cached_eval:
        summary = {
            "created_utc": datetime.now(UTC).isoformat(),
            "status": "checkpoint_loaded_and_audited",
            "mode": args.mode,
            "cdf_match": bool(args.cdf_match),
            "checkpoint": checkpoint_summary,
            "audited_targets": audited_targets,
            "arm_t_checkpoints": [str(p) for p in (args.arm_t_checkpoints or [])],
            "wall_s": round(time.perf_counter() - t0, 3),
        }
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    from vesuvius_lab import ink3d_arm_t as arm_t

    arm_t_paths, arm_t_provenance = resolve_arm_t_checkpoints(args.arm_t_checkpoints)
    arm_t_predictor = arm_t.ArmTPredictor(
        arm_t_paths,
        device=args.device,
        pitch_um=9.362,
        use_bf16=False,
    )
    print(
        f"[eval_stos_baseline] Loading cached non-holdout targets (roi_side={args.roi_side}, "
        f"up4_step_vx={up4_step_vx}, device={args.device})...",
        flush=True,
    )
    targets = [
        load_cached_0846b_apanta_target(roi_side=args.roi_side, firewall=firewall),
        load_cached_0139_w040_target(roi_side=args.roi_side, firewall=firewall),
    ]
    cached_arm_specs: tuple[tuple[str, str, bool], ...] = (
        ("stos_native", "native", False),
        ("stos_up4", "up4", False),
        ("stos_up4_cdf", "up4", True),
    )
    benchmark = run_head_to_head_benchmark(
        model,
        stos_mod,
        targets,
        step_vx=up4_step_vx,
        arm_specs=cached_arm_specs,
        arm_t_predictor=arm_t_predictor,
        device=args.device,
        use_bf16=False,
        firewall=firewall,
        verbose=True,
    )
    summary = {
        "schema": "vesuvius_stos_0cu_benchmark/v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "cached_eval_complete",
        "gpu_cu_spent": 0.0,
        "device": args.device,
        "roi_side": int(args.roi_side),
        "up4_step_vx": up4_step_vx,
        "checkpoint": checkpoint_summary,
        "arm_t_provenance": arm_t_provenance,
        "audited_targets": audited_targets,
        "benchmark": benchmark,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
