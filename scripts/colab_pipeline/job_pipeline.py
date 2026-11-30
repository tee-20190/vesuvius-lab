"""Single-GPU (or CPU) Colab pipeline: render -> optional z-peak refine -> scale match -> screen -> Gate 1 -> Gate 2.

Completely self-contained against ``vesuvius_lab.villa_reader`` (no external scratchpad paths).
Preserves the exact ``villa@b29f310`` legacy parity path by default while exposing native support
(via CLI flags, environment variables, ``custom_model.json`` / ``pipeline_config.json``, and
``patches.json`` overrides) for:
- Custom primary detector checkpoints (``--primary-checkpoint`` + mandatory SHA-256 verification
  via ``--primary-checkpoint-sha256``, ``ema_model`` weight loading, ``del ref`` + ``gc.collect()``
  memory hygiene, per-window ``@0.35``/``@0.50`` stats) alongside independent ``reader_v3`` and
  ``argus_v3_ik_clean`` Gate-2 cross-checks.
- Optimal Gate-1 peak-shift ``.tif`` probability map persistence (supporting integer and sub-voxel
  shifts such as ``-3, -2, -1, 0, +1``) cleanly saved alongside ``shift=0`` maps with exact
  ``best_shift``, polarity, relative map path, and SHA-256 metadata.
- 8-way dihedral test-time augmentation (``--tta`` / ``--tta-mode d4``) and two-stage sub-voxel
  local depth autofocus (``--local-autofocus pass|all``, default ``-3.0..+2.0`` in ``0.5 vx`` steps)
  with smooth continuous CT resampling, Lipschitz wrap-jump guard, and matched opposite-polarity
  controls on the exact same refocused surface.
- Regularized local CT z-peak surface snapping + pre/post flat-sheet quality & wrap-jump metrics.
- Voxel-size scale-matched resampling (e.g. ``8.640 um`` -> ``9.362 um`` or ``7.91 um``).
- Symmetric dual-polarity gating (``fwd/rev`` AND ``rev/fwd``) with local sheet curvature and
  umbilicus/centroid normal-orientation consistency verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import reader_pack, stress_bench, tifxyz
from vesuvius_lab import villa_reader as vr

JOB = Path(os.environ.get("VESUVIUS_JOB_DIR", "/content/jobp"))
OUT = JOB / "out"
MIN_SUPPORT = 0.5
DEFAULT_SHIFTS: list[int | float] = list(range(-4, 5))
MARGINS = (vr.PRIMARY_MARGIN_PX, vr.SECONDARY_MARGIN_PX)

status: dict[str, Any] = {"t0": time.time(), "events": []}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return float(raw.strip())


def _env_str(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def _parse_shifts_spec(raw: Any) -> list[int | float]:
    if raw is None:
        return list(DEFAULT_SHIFTS)
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            raise ValueError("shifts specification must be non-empty")
        return [vr._canonical_shift_value(float(p)) for p in parts]
    return [vr._canonical_shift_value(float(s)) for s in raw]


def _sanitize_slug(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label).strip()).strip("._-")
    return slug or "primary"


def _parse_checkpoint_spec(raw: Any) -> dict[str, Any]:
    """Parse a checkpoint spec from CLI string (``[label=]path[@sha256]`` or stock name) or JSON dict."""
    if isinstance(raw, dict):
        stock_name = raw.get("stock_model") or raw.get("model")
        if stock_name and str(stock_name).strip() in vr.CHECKPOINT_SPECS and not (
            raw.get("checkpoint_path") or raw.get("path")
        ):
            name = str(stock_name).strip()
            lbl = str(raw.get("label") or raw.get("checkpoint_label") or name)
            return {
                "stock_model": name,
                "path": None,
                "sha256": None,
                "label": lbl,
                "slug": _sanitize_slug(lbl),
                "weight_key": raw.get("weight_key"),
            }
        raw_path = raw.get("checkpoint_path") or raw.get("path")
        if not raw_path:
            raise ValueError(f"Checkpoint spec dict missing 'path'/'checkpoint_path': {raw!r}")
        p = Path(str(raw_path))
        sha_raw = raw.get("checkpoint_sha256") or raw.get("sha256")
        sha = str(sha_raw).strip().lower() if sha_raw else None
        lbl = str(raw.get("label") or raw.get("checkpoint_label") or p.stem)
        return {
            "stock_model": None,
            "path": p,
            "sha256": sha or None,
            "label": lbl,
            "slug": _sanitize_slug(lbl),
            "weight_key": raw.get("weight_key"),
        }
    text = str(raw).strip()
    if not text:
        raise ValueError("Empty checkpoint spec")
    label: str | None = None
    body = text
    if "=" in text:
        cand_lbl, cand_body = text.split("=", 1)
        if cand_lbl.strip() and not any(ch in cand_lbl for ch in ("/", "\\")):
            label = cand_lbl.strip()
            body = cand_body.strip()
    if body in vr.CHECKPOINT_SPECS:
        lbl = label or body
        return {
            "stock_model": body,
            "path": None,
            "sha256": None,
            "label": lbl,
            "slug": _sanitize_slug(lbl),
            "weight_key": None,
        }
    sha_val: str | None = None
    if "@" in body:
        path_part, sha_part = body.rsplit("@", 1)
        if len(sha_part.strip()) == 64 and all(c in "0123456789abcdefABCDEF" for c in sha_part.strip()):
            body = path_part.strip()
            sha_val = sha_part.strip().lower()
    p = Path(body)
    lbl = label or p.stem
    return {
        "stock_model": None,
        "path": p,
        "sha256": sha_val,
        "label": lbl,
        "slug": _sanitize_slug(lbl),
        "weight_key": None,
    }


def _collect_extra_checkpoint_specs(raw_items: Any) -> list[dict[str, Any]]:
    if not raw_items:
        return []
    if isinstance(raw_items, str):
        items = [s.strip() for s in raw_items.split(",") if s.strip()]
    elif isinstance(raw_items, (list, tuple)):
        items = list(raw_items)
    else:
        items = [raw_items]
    specs: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str) and "," in item and not Path(item).is_file():
            for part in item.split(","):
                if part.strip():
                    specs.append(_parse_checkpoint_spec(part.strip()))
        else:
            specs.append(_parse_checkpoint_spec(item))
    return specs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, default=JOB, help="Working job directory containing patches.json & meshes/.")
    parser.add_argument(
        "--primary-model",
        choices=sorted(vr.CHECKPOINT_SPECS),
        default=_env_str("VESUVIUS_PRIMARY_MODEL"),
        help="Optional pinned stock primary detector (e.g. 'reader_v4', 'reader_v3', 'argus_v3_ik_clean'); mutually exclusive with --primary-checkpoint.",
    )
    parser.add_argument(
        "--primary-checkpoint",
        type=Path,
        default=Path(_env_str("VESUVIUS_PRIMARY_CHECKPOINT")) if _env_str("VESUVIUS_PRIMARY_CHECKPOINT") else None,
        help="Optional custom primary detector .pth checkpoint (e.g. Track A step500 or v2; loads ema_model first).",
    )
    parser.add_argument(
        "--primary-checkpoint-sha256",
        default=_env_str("VESUVIUS_PRIMARY_CHECKPOINT_SHA256"),
        help="Pinned 64-hex SHA-256 digest for --primary-checkpoint (strictly verified before loading when provided).",
    )
    parser.add_argument(
        "--primary-label",
        default=_env_str("VESUVIUS_PRIMARY_LABEL"),
        help="Optional short model label for custom primary detector metadata and output map filenames.",
    )
    parser.add_argument(
        "--primary-weight-key",
        default=_env_str("VESUVIUS_PRIMARY_WEIGHT_KEY"),
        help="Optional explicit checkpoint weight key (e.g. 'ema_model'); defaults to ema_model-first auto-selection.",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="Repeatable checkpoint spec '[label=]path[@sha256]' (or stock name); first sets primary if unset, rest run single-pass multi-checkpoint fusion.",
    )
    parser.add_argument(
        "--extra-checkpoints",
        action="append",
        default=None,
        help="Additional checkpoints ('[label=]path[@sha256]' or comma-separated) evaluated on the same streamed CT stack for single-pass fusion.",
    )
    parser.add_argument(
        "--fusion-method",
        choices=("auto", "median", "mean", "geom_mean"),
        default=os.environ.get("VESUVIUS_FUSION_METHOD", "auto").strip().lower(),
        help="Multi-checkpoint fusion mode: 'auto' (median for >=3 models, mean for 2), 'median', 'mean', or 'geom_mean'.",
    )
    parser.add_argument(
        "--gate2-models",
        default=os.environ.get("VESUVIUS_GATE2_MODELS", "auto").strip(),
        help="Gate-2 cross-check models: 'auto' (argus in stock mode; reader_v3 + argus in custom mode) or comma-separated names.",
    )
    parser.add_argument(
        "--shifts",
        default=_env_str("VESUVIUS_SHIFTS"),
        help="Optional comma-separated Gate-1 depth shifts (supports integer & sub-voxel, e.g. '-3,-2,-1,0,1').",
    )
    parser.add_argument(
        "--save-optimal-shift-maps",
        choices=("pass", "all", "off"),
        default=os.environ.get("VESUVIUS_SAVE_OPTIMAL_SHIFT_MAPS", "pass").strip().lower(),
        help="Save per-window optimal Gate-1 peak-shift .tif maps alongside shift=0 maps ('pass', 'all', or 'off'; default: 'pass').",
    )
    parser.add_argument(
        "--render-patch-optimal-shift",
        choices=("off", "pass"),
        default=os.environ.get("VESUVIUS_RENDER_PATCH_OPTIMAL_SHIFT", "off").strip().lower(),
        help="When 'pass', also render full-patch optimal-shift .tif maps for patches with Gate-1 passes peaking at shift != 0.",
    )
    parser.add_argument(
        "--gate2-at-best-shift",
        action="store_true",
        default=_env_bool("VESUVIUS_GATE2_AT_BEST_SHIFT", False),
        help="Also score Gate-2 cross-check models at best_shift (when best_shift != 0) alongside official shift=0 Gate-2.",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        default=False,
        help="Shorthand for --tta-mode d4 (8-way dihedral TTA: 4 rotations x 2 flips).",
    )
    parser.add_argument(
        "--tta-mode",
        choices=("off", "flip2", "rot4", "d4"),
        default=os.environ.get("VESUVIUS_TTA_MODE", "off").strip().lower(),
        help="Test-time augmentation mode: off (legacy parity), flip2, rot4, or d4 (8-way dihedral).",
    )
    parser.add_argument(
        "--tta-scope",
        choices=("optimal", "all"),
        default=os.environ.get("VESUVIUS_TTA_SCOPE", "optimal").strip().lower(),
        help="Where to apply TTA: 'optimal' (optimal-shift & autofocus renders, default) or 'all' (also screen & Gate-2).",
    )
    parser.add_argument(
        "--local-autofocus",
        nargs="?",
        const="pass",
        choices=("off", "pass", "all"),
        default=os.environ.get("VESUVIUS_LOCAL_AUTOFOCUS", "off").strip().lower(),
        help="Sub-voxel local depth autofocus per window ('off', 'pass', or 'all'; bare --local-autofocus enables 'pass').",
    )
    parser.add_argument(
        "--autofocus-shifts",
        default=_env_str("VESUVIUS_AUTOFOCUS_SHIFTS"),
        help="Comma-separated sub-voxel autofocus shifts (default: -3.0..+2.0 in 0.5-voxel steps).",
    )
    parser.add_argument(
        "--autofocus-block-px",
        type=int,
        default=int(os.environ.get("VESUVIUS_AUTOFOCUS_BLOCK_PX", "256")),
        help="Coarse spatial region size in pixels for local depth autofocus (default: 256).",
    )
    parser.add_argument(
        "--autofocus-max-step",
        type=float,
        default=float(os.environ.get("VESUVIUS_AUTOFOCUS_MAX_STEP", "1.0")),
        help="Lipschitz max neighbor shift step in voxels per autofocus block (default: 1.0).",
    )
    parser.add_argument(
        "--autofocus-mode",
        choices=("surface_resample", "prob_blend"),
        default=os.environ.get("VESUVIUS_AUTOFOCUS_MODE", "surface_resample").strip().lower(),
        help="Local autofocus rendering mode: 'surface_resample' (genuine refocused CT + TTA, default) or 'prob_blend'.",
    )
    parser.add_argument(
        "--autofocus-independent-control",
        action="store_true",
        default=_env_bool("VESUVIUS_AUTOFOCUS_INDEPENDENT_CONTROL", False),
        help="Solve an independent symmetric shift field + refocused D4-TTA render for reversed controls (prevents forward-only DOF bias).",
    )
    parser.add_argument(
        "--z-interp",
        choices=("linear", "cubic", "catmull_rom", "direct"),
        default=os.environ.get("VESUVIUS_Z_INTERP", "linear").strip().lower(),
        help="Sub-voxel Z interpolation mode: 'linear' (legacy parity), 'cubic' (order=3 B-spline), 'catmull_rom', or 'direct' (Stage-1 cubic + Stage-2 single-pass 3D Zarr).",
    )
    parser.add_argument(
        "--upright-align",
        action="store_true",
        default=_env_bool("VESUVIUS_UPRIGHT_ALIGN", False),
        help="Rotate auto-grown renders upright along the scroll axis before flat inference and map predictions back (PR #2664).",
    )
    parser.add_argument(
        "--upright-order",
        type=int,
        choices=(1, 3),
        default=int(os.environ.get("VESUVIUS_UPRIGHT_ORDER", "1")),
        help="Interpolation order for upright CT stack rotation: 1 (bilinear, villa default) or 3 (bicubic).",
    )
    parser.add_argument(
        "--upright-convention",
        choices=("pos_z_down", "neg_z_down"),
        default=os.environ.get("VESUVIUS_UPRIGHT_CONVENTION", "pos_z_down").strip().lower(),
        help="Scroll-axis upright convention: 'pos_z_down' (PR #2664 legacy) or 'neg_z_down' (matching awarded PHerc0846B upright 0 deg).",
    )
    parser.add_argument(
        "--save-upright-maps",
        action="store_true",
        default=_env_bool("VESUVIUS_SAVE_UPRIGHT_MAPS", False),
        help="Save exact 2136x2136 upright center crops (0 black corner wedges) directly before inverse rotation.",
    )
    parser.add_argument(
        "--upright-recto-handed",
        action="store_true",
        default=_env_bool("VESUVIUS_UPRIGHT_RECTO_HANDED", False),
        help="Enforce right-handed recto-side viewing (det=+1): apply pre-inference horizontal flip (np.fliplr) to the upright CT input stack and mask whenever (u_down x u_right) . n_ink < 0.",
    )
    parser.add_argument(
        "--zpeak-refine",
        action="store_true",
        default=_env_bool("VESUVIUS_ZPEAK_REFINE", False),
        help="Enable regularized local CT z-peak surface snapping before inference (auto-disabled when --local-autofocus is active).",
    )
    parser.add_argument(
        "--allow-zpeak-with-autofocus",
        action="store_true",
        default=_env_bool("VESUVIUS_ALLOW_ZPEAK_WITH_AUTOFOCUS", False),
        help="Explicit opt-in to stack --zpeak-refine with --local-autofocus (not recommended; causes double Z-resampling).",
    )
    parser.add_argument(
        "--zpeak-max-shift",
        type=int,
        default=int(os.environ.get("VESUVIUS_ZPEAK_MAX_SHIFT", "4")),
        help="Bounded max z-peak snapping shift in voxels (default: 4).",
    )
    parser.add_argument(
        "--zpeak-target-offset",
        type=float,
        default=float(os.environ.get("VESUVIUS_ZPEAK_TARGET_OFFSET", "0.0")),
        help="Target peak offset in voxels after snapping (default: 0.0).",
    )
    parser.add_argument(
        "--zpeak-block-px",
        type=int,
        default=int(os.environ.get("VESUVIUS_ZPEAK_BLOCK_PX", "64")),
        help="Coarse aggregation block size in pixels for z-peak snapping (default: 64).",
    )
    parser.add_argument(
        "--target-pixel-um",
        type=float,
        default=_env_float("VESUVIUS_TARGET_PIXEL_UM"),
        help="Optional target detector voxel size in um (e.g. 9.362 or 7.91) for scale-matched resampling.",
    )
    parser.add_argument(
        "--dual-polarity",
        action="store_true",
        default=False,
        help="Shorthand for --dual-polarity-mode on (evaluate Gate 1 & Gate 2 symmetrically on fwd/rev and rev/fwd).",
    )
    parser.add_argument(
        "--dual-polarity-mode",
        choices=("off", "auto", "on"),
        default=os.environ.get("VESUVIUS_DUAL_POLARITY", "off").strip().lower(),
        help="Dual-polarity gating mode: off (legacy), auto (non-umbilicus / uncertain-normal patches), or on (all patches).",
    )
    parser.add_argument("--device", default="cuda", help="Inference device ('cuda' or 'cpu').")
    parser.add_argument("--batch", type=int, default=8, help="Tile batch size for flat_read.")
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    norm_argv: list[str] = []
    idx_arg = 0
    while idx_arg < len(raw_argv):
        tok = raw_argv[idx_arg]
        if (
            tok in ("--shifts", "--autofocus-shifts")
            and idx_arg + 1 < len(raw_argv)
            and raw_argv[idx_arg + 1].startswith("-")
            and len(raw_argv[idx_arg + 1]) > 1
            and (raw_argv[idx_arg + 1][1].isdigit() or raw_argv[idx_arg + 1][1] == ".")
        ):
            norm_argv.append(f"{tok}={raw_argv[idx_arg + 1]}")
            idx_arg += 2
            continue
        norm_argv.append(tok)
        idx_arg += 1
    args = parser.parse_args(norm_argv)
    if args.dual_polarity:
        args.dual_polarity_mode = "on"
    if args.tta:
        args.tta_mode = "d4"
    return args


def _normalize_dual_mode(value: Any, default_mode: str) -> str:
    if value is None:
        return default_mode
    if isinstance(value, bool):
        return "on" if value else "off"
    mode = str(value).strip().lower()
    if mode not in ("off", "auto", "on"):
        raise ValueError(f"dual_polarity mode must be 'off', 'auto', or 'on', got {value!r}")
    return mode


def resolve_runtime_config(args: argparse.Namespace, job_dir: Path) -> dict[str, Any]:
    """Resolve primary/Gate-2 model & pipeline config from CLI args + optional job JSON configs."""
    cfg_path = job_dir / "pipeline_config.json"
    file_cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    custom_path_json = job_dir / "custom_model.json"
    custom_cfg: dict[str, Any] = (
        json.loads(custom_path_json.read_text(encoding="utf-8")) if custom_path_json.is_file() else {}
    )

    primary_ckpt = args.primary_checkpoint
    if primary_ckpt is None:
        raw_ckpt = file_cfg.get("primary_checkpoint") or custom_cfg.get("checkpoint_path")
        if raw_ckpt:
            primary_ckpt = Path(str(raw_ckpt))

    raw_stock_primary = getattr(args, "primary_model", None) or file_cfg.get("primary_model")
    if raw_stock_primary is not None:
        raw_stock_primary = str(raw_stock_primary).strip()
        if not raw_stock_primary:
            raw_stock_primary = None

    # Optional repeatable --checkpoint entries: first populates primary if unset, rest join extra_checkpoints
    cli_ckpts = _collect_extra_checkpoint_specs(getattr(args, "checkpoint", None))
    promoted_primary_spec: dict[str, Any] | None = None
    extra_from_ckpt: list[dict[str, Any]] = []
    if cli_ckpts:
        if primary_ckpt is None and raw_stock_primary is None:
            promoted_primary_spec = cli_ckpts[0]
            if promoted_primary_spec["stock_model"] is not None:
                raw_stock_primary = promoted_primary_spec["stock_model"]
            else:
                primary_ckpt = promoted_primary_spec["path"]
            extra_from_ckpt = cli_ckpts[1:]
        else:
            extra_from_ckpt = cli_ckpts

    if raw_stock_primary is not None and primary_ckpt is not None:
        raise ValueError("Cannot specify both --primary-checkpoint and --primary-model")
    if raw_stock_primary is not None and raw_stock_primary not in vr.CHECKPOINT_SPECS:
        raise ValueError(
            f"Unknown primary_model {raw_stock_primary!r}; expected one of {sorted(vr.CHECKPOINT_SPECS)}"
        )
    stock_primary_model = raw_stock_primary or "reader_v3"

    primary_sha = args.primary_checkpoint_sha256
    if primary_sha is None and promoted_primary_spec is not None:
        primary_sha = promoted_primary_spec.get("sha256")
    if primary_sha is None:
        primary_sha = file_cfg.get("primary_checkpoint_sha256") or custom_cfg.get("checkpoint_sha256")
    if primary_sha is not None:
        primary_sha = str(primary_sha).strip().lower()
        if not primary_sha:
            primary_sha = None
    if primary_sha is not None and primary_ckpt is None:
        raise ValueError("--primary-checkpoint-sha256 was provided without --primary-checkpoint or custom_model.json")

    primary_label = (
        args.primary_label
        or (promoted_primary_spec.get("label") if promoted_primary_spec is not None else None)
        or file_cfg.get("primary_label")
        or custom_cfg.get("checkpoint_label")
    )
    if primary_ckpt is not None:
        primary_label = str(primary_label or Path(primary_ckpt).stem)
    else:
        primary_label = str(primary_label or stock_primary_model)

    primary_weight_key = (
        args.primary_weight_key
        or (promoted_primary_spec.get("weight_key") if promoted_primary_spec is not None else None)
        or file_cfg.get("primary_weight_key")
        or custom_cfg.get("weight_key")
    )

    extra_checkpoints = _collect_extra_checkpoint_specs(file_cfg.get("extra_checkpoints"))
    extra_checkpoints.extend(extra_from_ckpt)
    extra_checkpoints.extend(_collect_extra_checkpoint_specs(getattr(args, "extra_checkpoints", None)))

    fusion_method = str(file_cfg.get("fusion_method", getattr(args, "fusion_method", "auto"))).strip().lower()
    if getattr(args, "fusion_method", "auto") != "auto":
        fusion_method = str(args.fusion_method).strip().lower()
    if fusion_method not in ("auto", "median", "mean", "geom_mean"):
        raise ValueError(f"Unsupported fusion_method {fusion_method!r}")

    gate2_raw = args.gate2_models
    if gate2_raw == "auto" and file_cfg.get("gate2_models"):
        gate2_raw = str(file_cfg["gate2_models"])
    if gate2_raw == "auto":
        if primary_ckpt is not None:
            gate2_models = ["reader_v3", "argus_v3_ik_clean"]
        elif stock_primary_model == "argus_v3_ik_clean":
            gate2_models = ["reader_v3"]
        else:
            gate2_models = ["argus_v3_ik_clean"]
    else:
        gate2_models = [m.strip() for m in str(gate2_raw).split(",") if m.strip()]
    if not gate2_models:
        raise ValueError("gate2_models must name at least one verifier model")
    for m_name in gate2_models:
        if m_name not in vr.CHECKPOINT_SPECS:
            raise ValueError(f"Unknown Gate-2 model {m_name!r}; expected subset of {sorted(vr.CHECKPOINT_SPECS)}")

    save_opt_mode = str(file_cfg.get("save_optimal_shift_maps", args.save_optimal_shift_maps)).strip().lower()
    if args.save_optimal_shift_maps != "pass":
        save_opt_mode = args.save_optimal_shift_maps
    if save_opt_mode not in ("pass", "all", "off"):
        raise ValueError(f"save_optimal_shift_maps must be 'pass', 'all', or 'off', got {save_opt_mode!r}")

    render_patch_opt = str(file_cfg.get("render_patch_optimal_shift", args.render_patch_optimal_shift)).strip().lower()
    if args.render_patch_optimal_shift != "off":
        render_patch_opt = args.render_patch_optimal_shift
    if render_patch_opt not in ("off", "pass"):
        raise ValueError(f"render_patch_optimal_shift must be 'off' or 'pass', got {render_patch_opt!r}")

    gate2_at_best_shift = bool(args.gate2_at_best_shift or file_cfg.get("gate2_at_best_shift", False))
    default_shifts = _parse_shifts_spec(args.shifts if args.shifts is not None else file_cfg.get("shifts"))

    tta_mode = str(file_cfg.get("tta_mode", args.tta_mode)).strip().lower()
    if args.tta_mode != "off":
        tta_mode = args.tta_mode
    vr.resolve_tta_transforms(tta_mode)  # validate eagerly
    tta_scope = str(file_cfg.get("tta_scope", args.tta_scope)).strip().lower()
    if args.tta_scope != "optimal":
        tta_scope = args.tta_scope
    if tta_scope not in ("optimal", "all"):
        raise ValueError(f"tta_scope must be 'optimal' or 'all', got {tta_scope!r}")

    local_af = str(file_cfg.get("local_autofocus", args.local_autofocus)).strip().lower()
    if args.local_autofocus != "off":
        local_af = args.local_autofocus
    if local_af not in ("off", "pass", "all"):
        raise ValueError(f"local_autofocus must be 'off', 'pass', or 'all', got {local_af!r}")

    raw_af_shifts = args.autofocus_shifts if args.autofocus_shifts is not None else file_cfg.get("autofocus_shifts")
    autofocus_shifts = (
        _parse_shifts_spec(raw_af_shifts) if raw_af_shifts is not None else list(vr.DEFAULT_AUTOFOCUS_SHIFTS)
    )
    af_block_px = int(file_cfg.get("autofocus_block_px", args.autofocus_block_px))
    if args.autofocus_block_px != 256:
        af_block_px = int(args.autofocus_block_px)
    af_max_step = float(file_cfg.get("autofocus_max_step", args.autofocus_max_step))
    if abs(float(args.autofocus_max_step) - 1.0) > 1e-9:
        af_max_step = float(args.autofocus_max_step)
    af_mode = str(file_cfg.get("autofocus_mode", args.autofocus_mode)).strip().lower()
    if args.autofocus_mode != "surface_resample":
        af_mode = args.autofocus_mode
    if af_mode not in ("surface_resample", "prob_blend"):
        raise ValueError(f"autofocus_mode must be 'surface_resample' or 'prob_blend', got {af_mode!r}")

    upright_align = bool(getattr(args, "upright_align", False) or file_cfg.get("upright_align", False))
    upright_order = int(file_cfg.get("upright_order", getattr(args, "upright_order", 1)))
    if int(getattr(args, "upright_order", 1)) != 1:
        upright_order = int(args.upright_order)
    if upright_order not in (1, 3):
        raise ValueError(f"upright_order must be 1 or 3, got {upright_order!r}")
    upright_convention = str(
        file_cfg.get("upright_convention", getattr(args, "upright_convention", "pos_z_down"))
    ).strip().lower()
    if str(getattr(args, "upright_convention", "pos_z_down")).strip().lower() != "pos_z_down":
        upright_convention = str(args.upright_convention).strip().lower()
    if upright_convention not in vr.VALID_UPRIGHT_CONVENTIONS:
        raise ValueError(f"Unsupported upright_convention {upright_convention!r}")
    save_upright_maps = bool(getattr(args, "save_upright_maps", False) or file_cfg.get("save_upright_maps", False))
    upright_recto_handed = bool(
        getattr(args, "upright_recto_handed", False) or file_cfg.get("upright_recto_handed", False)
    )
    af_independent_ctrl = bool(
        getattr(args, "autofocus_independent_control", False)
        or file_cfg.get("autofocus_independent_control", False)
    )
    z_interp = str(file_cfg.get("z_interp", getattr(args, "z_interp", "linear"))).strip().lower()
    if str(getattr(args, "z_interp", "linear")).strip().lower() != "linear":
        z_interp = str(args.z_interp).strip().lower()
    if z_interp not in ("linear", "cubic", "catmull_rom", "direct"):
        raise ValueError(f"Unsupported z_interp {z_interp!r}")
    allow_zpeak_with_af = bool(
        getattr(args, "allow_zpeak_with_autofocus", False) or file_cfg.get("allow_zpeak_with_autofocus", False)
    )
    stock_slug_map = {"reader_v3": "reader-v3", "reader_v4": "reader-v4", "argus_v3_ik_clean": "argus-v3-ik-clean"}
    primary_slug = (
        stock_slug_map.get(primary_label, _sanitize_slug(primary_label))
        if primary_ckpt is None
        else _sanitize_slug(primary_label)
    )

    return {
        "primary_checkpoint": primary_ckpt,
        "primary_checkpoint_sha256": primary_sha,
        "stock_primary_model": stock_primary_model,
        "primary_label": primary_label,
        "primary_slug": primary_slug,
        "primary_weight_key": primary_weight_key,
        "is_custom_primary": primary_ckpt is not None,
        "extra_checkpoints": extra_checkpoints,
        "fusion_method": fusion_method,
        "gate2_models": gate2_models,
        "save_optimal_shift_maps": save_opt_mode,
        "render_patch_optimal_shift": render_patch_opt,
        "gate2_at_best_shift": gate2_at_best_shift,
        "default_shifts": default_shifts,
        "tta_mode": tta_mode,
        "tta_scope": tta_scope,
        "local_autofocus": local_af,
        "autofocus_shifts": autofocus_shifts,
        "autofocus_block_px": af_block_px,
        "autofocus_max_step": af_max_step,
        "autofocus_mode": af_mode,
        "autofocus_independent_control": af_independent_ctrl,
        "z_interp": z_interp,
        "upright_align": upright_align,
        "upright_order": upright_order,
        "upright_convention": upright_convention,
        "save_upright_maps": save_upright_maps,
        "upright_recto_handed": upright_recto_handed,
        "allow_zpeak_with_autofocus": allow_zpeak_with_af,
        "custom_model_json_path": custom_path_json if custom_path_json.is_file() else None,
        "pipeline_config_json_path": cfg_path if cfg_path.is_file() else None,
    }


def resolve_patch_options(
    patch_entry: dict[str, Any],
    args: argparse.Namespace,
    *,
    runtime_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge per-patch overrides from ``patches.json`` on top of CLI/env/config defaults."""
    base_shifts = (
        runtime_cfg["default_shifts"]
        if runtime_cfg is not None
        else _parse_shifts_spec(getattr(args, "shifts", None))
    )
    shifts = _parse_shifts_spec(patch_entry.get("shifts", base_shifts))
    pixel_um = float(patch_entry.get("pixel_um", 9.362))
    target_raw = patch_entry.get("target_pixel_um", args.target_pixel_um)
    target_pixel_um = float(target_raw) if target_raw is not None else None
    zpeak_refine = bool(patch_entry.get("zpeak_refine", args.zpeak_refine))
    zpeak_max_shift = int(patch_entry.get("zpeak_max_shift", args.zpeak_max_shift))
    zpeak_target_offset = float(patch_entry.get("zpeak_target_offset", args.zpeak_target_offset))
    zpeak_block_px = int(patch_entry.get("zpeak_block_px", args.zpeak_block_px))
    dual_mode = _normalize_dual_mode(patch_entry.get("dual_polarity"), args.dual_polarity_mode)
    default_save_opt = runtime_cfg["save_optimal_shift_maps"] if runtime_cfg is not None else getattr(args, "save_optimal_shift_maps", "pass")
    default_render_patch_opt = runtime_cfg["render_patch_optimal_shift"] if runtime_cfg is not None else getattr(args, "render_patch_optimal_shift", "off")
    default_g2_best = runtime_cfg["gate2_at_best_shift"] if runtime_cfg is not None else getattr(args, "gate2_at_best_shift", False)
    default_tta_mode = runtime_cfg["tta_mode"] if runtime_cfg is not None else getattr(args, "tta_mode", "off")
    default_tta_scope = runtime_cfg["tta_scope"] if runtime_cfg is not None else getattr(args, "tta_scope", "optimal")
    default_local_af = runtime_cfg["local_autofocus"] if runtime_cfg is not None else getattr(args, "local_autofocus", "off")
    default_af_shifts = (
        runtime_cfg["autofocus_shifts"]
        if runtime_cfg is not None
        else (
            _parse_shifts_spec(getattr(args, "autofocus_shifts", None))
            if getattr(args, "autofocus_shifts", None) is not None
            else list(vr.DEFAULT_AUTOFOCUS_SHIFTS)
        )
    )
    default_af_block = runtime_cfg["autofocus_block_px"] if runtime_cfg is not None else int(getattr(args, "autofocus_block_px", 256))
    default_af_step = runtime_cfg["autofocus_max_step"] if runtime_cfg is not None else float(getattr(args, "autofocus_max_step", 1.0))
    default_af_mode = runtime_cfg["autofocus_mode"] if runtime_cfg is not None else str(getattr(args, "autofocus_mode", "surface_resample"))
    default_upright = runtime_cfg["upright_align"] if runtime_cfg is not None else bool(getattr(args, "upright_align", False))
    default_upright_order = runtime_cfg["upright_order"] if runtime_cfg is not None else int(getattr(args, "upright_order", 1))
    default_upright_conv = runtime_cfg["upright_convention"] if runtime_cfg is not None else str(getattr(args, "upright_convention", "pos_z_down"))
    default_save_up = runtime_cfg["save_upright_maps"] if runtime_cfg is not None else bool(getattr(args, "save_upright_maps", False))
    default_recto_handed = (
        runtime_cfg["upright_recto_handed"]
        if runtime_cfg is not None
        else bool(getattr(args, "upright_recto_handed", False))
    )
    default_af_ind_ctrl = runtime_cfg["autofocus_independent_control"] if runtime_cfg is not None else bool(getattr(args, "autofocus_independent_control", False))
    default_z_interp = runtime_cfg["z_interp"] if runtime_cfg is not None else str(getattr(args, "z_interp", "linear"))
    default_allow_zp_af = runtime_cfg["allow_zpeak_with_autofocus"] if runtime_cfg is not None else bool(getattr(args, "allow_zpeak_with_autofocus", False))
    raw_p_tta = patch_entry.get("tta_mode", patch_entry.get("tta", default_tta_mode))
    tta_mode = "d4" if raw_p_tta is True else ("off" if raw_p_tta is False else str(raw_p_tta).strip().lower())
    raw_p_af = patch_entry.get("local_autofocus", default_local_af)
    local_af = "pass" if raw_p_af is True else ("off" if raw_p_af is False else str(raw_p_af).strip().lower())
    af_shifts = _parse_shifts_spec(patch_entry.get("autofocus_shifts", default_af_shifts))
    return {
        "shifts": shifts,
        "pixel_um": pixel_um,
        "target_pixel_um": target_pixel_um,
        "zpeak_refine": zpeak_refine,
        "zpeak_max_shift": zpeak_max_shift,
        "zpeak_target_offset": zpeak_target_offset,
        "zpeak_block_px": zpeak_block_px,
        "allow_zpeak_with_autofocus": bool(patch_entry.get("allow_zpeak_with_autofocus", default_allow_zp_af)),
        "dual_polarity_mode": dual_mode,
        "save_optimal_shift_maps": str(patch_entry.get("save_optimal_shift_maps", default_save_opt)).strip().lower(),
        "render_patch_optimal_shift": str(patch_entry.get("render_patch_optimal_shift", default_render_patch_opt)).strip().lower(),
        "gate2_at_best_shift": bool(patch_entry.get("gate2_at_best_shift", default_g2_best)),
        "tta_mode": tta_mode,
        "tta_scope": str(patch_entry.get("tta_scope", default_tta_scope)).strip().lower(),
        "local_autofocus": local_af,
        "autofocus_shifts": af_shifts,
        "autofocus_block_px": int(patch_entry.get("autofocus_block_px", default_af_block)),
        "autofocus_max_step": float(patch_entry.get("autofocus_max_step", default_af_step)),
        "autofocus_mode": str(patch_entry.get("autofocus_mode", default_af_mode)).strip().lower(),
        "autofocus_independent_control": bool(patch_entry.get("autofocus_independent_control", default_af_ind_ctrl)),
        "z_interp": str(patch_entry.get("z_interp", default_z_interp)).strip().lower(),
        "upright_align": bool(patch_entry.get("upright_align", default_upright)),
        "upright_order": int(patch_entry.get("upright_order", default_upright_order)),
        "upright_convention": str(patch_entry.get("upright_convention", default_upright_conv)).strip().lower(),
        "save_upright_maps": bool(patch_entry.get("save_upright_maps", default_save_up)),
        "upright_recto_handed": bool(patch_entry.get("upright_recto_handed", default_recto_handed)),
    }


def compute_render_offsets(
    shifts: list[float],
    *,
    pixel_um: float,
    target_pixel_um: float | None,
    zpeak_refine: bool,
    zpeak_max_shift: int,
    autofocus_shifts: list[float] | None = None,
) -> tuple[list[int], list[int]]:
    """Compute ``(render_offsets, working_offsets)`` with enough halo for z-peak, shifts, autofocus, & depth scaling."""
    all_shifts = list(shifts) + (list(autofocus_shifts) if autofocus_shifts else [])
    max_shift = math.ceil(max((abs(float(s)) for s in all_shifts), default=4.0))
    if target_pixel_um is not None and abs(target_pixel_um - pixel_um) > 1e-6 * max(target_pixel_um, pixel_um):
        inv_scale = float(target_pixel_um) / float(pixel_um)
    else:
        inv_scale = 1.0
    out_halo = max(12, math.ceil((8 + max_shift) * max(1.0, inv_scale)))
    render_halo = out_halo + (max(0, int(zpeak_max_shift)) if zpeak_refine else 0)
    return list(range(-render_halo, render_halo + 1)), list(range(-out_halo, out_halo + 1))


def note(**info: Any) -> None:
    status["events"].append({"t": round(time.time() - status["t0"], 1), **info})
    (OUT / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    print(json.dumps(info)[:400], flush=True)


def gpu_read(
    stack: np.ndarray,
    mask: np.ndarray,
    model: dict[str, Any],
    direction: str,
    workers: int,
    *,
    device: str = "cuda",
    batch: int = 8,
    tta: bool | str = False,
) -> dict[str, Any]:
    import torch

    use_cuda = str(device).startswith("cuda")
    kw: dict[str, Any] = {
        "log_every": 0,
        "input_mask": mask,
        "device": device,
        "workers": workers,
        "batch": batch,
        "gpu_normalize": use_cuda,
        "autocast_dtype": torch.float16 if use_cuda else None,
    }
    if tta is not False and str(tta).strip().lower() != "off":
        kw["tta"] = tta
    return vr.flat_read(stack, mask, model, direction, **kw)


def _read_at_scale(
    stack_dst: np.ndarray,
    mask_dst: np.ndarray,
    mask_native: np.ndarray,
    model: dict[str, Any],
    direction: str,
    workers: int,
    *,
    src_um: float,
    dst_um: float,
    is_identity: bool,
    device: str,
    batch: int,
    tta: bool | str = False,
    upright_angle_deg: float = 0.0,
    upright_order: int = 1,
    upright_flip_h: bool = False,
    pre_rotated_orig_shape: tuple[int, int] | None = None,
    pre_rotated_orig_mask: np.ndarray | None = None,
    return_upright: bool = False,
) -> dict[str, Any]:
    ang = float(upright_angle_deg)
    flip_h = bool(upright_flip_h)
    if pre_rotated_orig_shape is None:
        if abs(ang) > 1e-6 or flip_h:
            rot = vr.rotate_stack_upright(
                stack_dst, ang, masks={"mask": mask_dst}, order=int(upright_order), flip_h=flip_h
            )
            run_stack = rot["stack"]
            run_mask = rot["masks"]["mask"]
            back_shape: tuple[int, int] | None = (int(mask_dst.shape[0]), int(mask_dst.shape[1]))
            back_mask: np.ndarray | None = mask_dst
        else:
            run_stack = stack_dst
            run_mask = mask_dst
            back_shape = None
            back_mask = None
    else:
        if flip_h:
            run_stack = np.ascontiguousarray(stack_dst[:, :, ::-1])
            run_mask = np.ascontiguousarray(mask_dst[:, ::-1])
        else:
            run_stack = stack_dst
            run_mask = mask_dst
        back_shape = pre_rotated_orig_shape
        back_mask = pre_rotated_orig_mask

    res = gpu_read(run_stack, run_mask, model, direction, workers, device=device, batch=batch, tta=tta)
    prob_work = res["probability"]
    prob_dst = prob_work
    if (abs(ang) > 1e-6 or flip_h) and back_shape is not None:
        prob_dst = vr.rotate_map_from_upright(prob_dst, back_shape, ang, orig_mask=back_mask, flip_h=flip_h)
        res = {
            **res,
            "probability": prob_dst,
            "uint8": (np.clip(prob_dst, 0.0, 1.0) * 255.0).astype(np.uint8),
        }
    if not is_identity:
        prob_native = vr.resample_map_to_source(
            prob_dst,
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
        res = {
            **res,
            "probability_upright": prob_work,
            "uint8_upright": (np.clip(prob_work, 0.0, 1.0) * 255.0).astype(np.uint8),
        }
    return res


def _write_gates_summary(out_dir: Path) -> dict[str, Any]:
    g1_dir, g2_dir = out_dir / "gate1", out_dir / "gate2"
    g1_docs = (
        {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(g1_dir.glob("*.json"))}
        if g1_dir.is_dir()
        else {}
    )
    g2_docs = (
        {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(g2_dir.glob("*.json"))}
        if g2_dir.is_dir()
        else {}
    )
    summary = vr.build_gates_summary(g1_docs, g2_docs)
    (out_dir / "gates_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def _load_primary_and_gate2_models(
    runtime_cfg: dict[str, Any],
    *,
    job_dir: Path,
    device: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    loaded_stock: dict[str, dict[str, Any]] = {}

    def _get_stock(name: str) -> dict[str, Any]:
        if name not in loaded_stock:
            ckpt_path, ckpt_sha = vr.resolve_checkpoint(
                name, data_root=job_dir, download_dir=job_dir, allow_download=True
            )
            loaded_stock[name] = vr.load_flat_model(ckpt_path, ckpt_sha, device=device)
        return loaded_stock[name]

    if runtime_cfg["is_custom_primary"]:
        ckpt_path = Path(runtime_cfg["primary_checkpoint"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Custom primary checkpoint not found: {ckpt_path}")
        expected_sha = runtime_cfg["primary_checkpoint_sha256"]
        obs_sha = vr.sha256_file(ckpt_path)
        if expected_sha is not None and obs_sha != expected_sha:
            raise RuntimeError(
                f"Primary checkpoint SHA-256 mismatch for {ckpt_path}: actual={obs_sha} expected={expected_sha}"
            )
        load_kw: dict[str, Any] = {"device": device}
        if runtime_cfg.get("primary_weight_key"):
            load_kw["prefer_container"] = runtime_cfg["primary_weight_key"]
        primary_model = vr.load_flat_model(ckpt_path, expected_sha, **load_kw)
    else:
        primary_model = _get_stock(str(runtime_cfg.get("stock_primary_model", "reader_v3")))

    gate2_models: dict[str, dict[str, Any]] = {}
    for g2_name in runtime_cfg["gate2_models"]:
        gate2_models[g2_name] = _get_stock(g2_name)
    return primary_model, gate2_models


def _load_extra_models(
    runtime_cfg: dict[str, Any],
    *,
    job_dir: Path,
    device: str,
) -> list[dict[str, Any]]:
    """Load optional extra checkpoints for single-pass multi-checkpoint fusion on streamed CT."""
    loaded: list[dict[str, Any]] = []
    for spec in runtime_cfg.get("extra_checkpoints") or []:
        if spec.get("stock_model"):
            ckpt_path, ckpt_sha = vr.resolve_checkpoint(
                spec["stock_model"], data_root=job_dir, download_dir=job_dir, allow_download=True
            )
            model = vr.load_flat_model(ckpt_path, ckpt_sha, device=device)
        else:
            ckpt_path = Path(spec["path"])
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Extra checkpoint not found: {ckpt_path}")
            expected_sha = spec.get("sha256")
            obs_sha = vr.sha256_file(ckpt_path)
            if expected_sha is not None and obs_sha != expected_sha:
                raise RuntimeError(
                    f"Extra checkpoint SHA-256 mismatch for {ckpt_path}: actual={obs_sha} expected={expected_sha}"
                )
            load_kw: dict[str, Any] = {"device": device}
            if spec.get("weight_key"):
                load_kw["prefer_container"] = spec["weight_key"]
            model = vr.load_flat_model(ckpt_path, expected_sha, **load_kw)
        loaded.append(
            {
                "label": str(spec["label"]),
                "slug": str(spec["slug"]),
                "model": model,
            }
        )
    return loaded


def _make_direct_sample_fn(
    mesh: tifxyz.Tifxyz,
    volume: Any,
    sign: int,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
):
    """Build a single-pass direct 3D Zarr Stage-2 sampler along ``P + (offs + shift_full) * N``."""
    if not hasattr(volume, "read_box"):
        return None
    stride = round(mesh.stride)
    inside_r = (mesh.grid_shape[0] - 1) * stride
    inside_c = (mesh.grid_shape[1] - 1) * stride
    ir1 = min(int(r1), inside_r)
    ic1 = min(int(c1), inside_c)
    crop_h = int(r1) - int(r0)
    crop_w = int(c1) - int(c0)
    if ir1 <= r0 or ic1 <= c0:
        return None
    ps = tifxyz.pixel_surface(
        mesh,
        (int(r0), ir1),
        (int(c0), ic1),
        normal_convention="row_cross_col",
        pixel_convention="center",
        normal_sign=int(sign),
    )
    ph, pw = ir1 - int(r0), ic1 - int(c0)
    pts_f64 = ps.points.astype(np.float64)
    nrm_f64 = ps.normals.astype(np.float64)

    def _sample(shift_field_native: np.ndarray, sample_offs: list[float]) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((len(sample_offs), crop_h, crop_w), dtype=np.uint8)
        bounds = np.zeros((crop_h, crop_w), dtype=bool)
        if not ps.valid.any():
            return out, bounds
        sf_sub = np.asarray(shift_field_native[:ph, :pw], dtype=np.float64)
        shifted_pts = pts_f64 + sf_sub[None, :, :] * nrm_f64
        layers, measured = cs.sample_layers(
            volume, shifted_pts, ps.normals, ps.valid, sample_offs, tile=256, with_support=True
        )
        out[:, :ph, :pw] = layers
        bounds[:ph, :pw] = ps.valid & measured.all(axis=0)
        return out, bounds

    return _sample


def _eval_gate2_models(
    crop_dst: np.ndarray,
    dst_sweep_offsets: list[int],
    shift: float,
    region_dst: np.ndarray,
    region_native: np.ndarray,
    px: np.ndarray,
    gate2_models: dict[str, dict[str, Any]],
    *,
    dual_active: bool,
    winning_polarity: str,
    workers: int,
    pixel_um: float,
    dst_um: float,
    crop_is_id: bool,
    device: str,
    batch: int,
    tta: bool | str = False,
    upright_angle_deg: float = 0.0,
    upright_order: int = 1,
    upright_flip_h_by_dir: dict[str, bool] | None = None,
    z_interp: str = "linear",
    pre_rotated_orig_shape: tuple[int, int] | None = None,
    pre_rotated_orig_mask: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    for g2_name, g2_model in gate2_models.items():
        sub_crop = vr.slice_stack_at_shift(
            crop_dst,
            dst_sweep_offsets,
            shift,
            model_depth=int(g2_model.get("depth", 17)),
            z_interp=z_interp,
        )
        probs: dict[str, np.ndarray] = {}
        shares: dict[str, float | None] = {}
        for direction, key in (("forward", "fwd"), ("reverse", "rev")):
            dir_flip = bool(upright_flip_h_by_dir.get(direction, False)) if upright_flip_h_by_dir else False
            prob = _read_at_scale(
                sub_crop,
                region_dst,
                region_native,
                g2_model,
                direction,
                workers,
                src_um=pixel_um,
                dst_um=dst_um,
                is_identity=crop_is_id,
                device=device,
                batch=batch,
                tta=tta,
                upright_angle_deg=upright_angle_deg,
                upright_order=upright_order,
                upright_flip_h=dir_flip,
                pre_rotated_orig_shape=pre_rotated_orig_shape,
                pre_rotated_orig_mask=pre_rotated_orig_mask,
            )["probability"]
            probs[key] = prob
            shares[key] = float((prob[px] >= vr.DEFAULT_THRESHOLD).mean()) if px.any() else None
        if dual_active:
            g2_eval = vr.evaluate_gate2_dual(shares["fwd"], shares["rev"], polarity=winning_polarity)
        else:
            g2_eval = vr.evaluate_gate2(shares["fwd"], shares["rev"])
            g2_eval["polarity"] = "fwd"
        stats = vr.window_polarity_stats(probs["fwd"], probs["rev"], px, polarity=winning_polarity)
        checks[g2_name] = {
            "model": g2_name,
            "model_sha256": g2_model.get("sha256"),
            "shift": vr._canonical_shift_value(shift),
            **g2_eval,
            "window_stats": stats,
        }
    return checks


def main(argv: list[str] | None = None) -> None:
    import torch

    global JOB, OUT
    args = parse_args(argv)
    JOB = Path(args.job_dir)
    OUT = JOB / "out"
    device = str(args.device)
    use_cuda = device.startswith("cuda")
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    for sub in ("maps", "maps/optimal_shift", "maps/autofocus", "gate1", "gate2"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    runtime_cfg = resolve_runtime_config(args, JOB)
    if runtime_cfg["custom_model_json_path"] is not None:
        shutil.copyfile(runtime_cfg["custom_model_json_path"], OUT / "custom_model.json")
    if runtime_cfg["pipeline_config_json_path"] is not None:
        shutil.copyfile(runtime_cfg["pipeline_config_json_path"], OUT / "pipeline_config.json")

    primary_model, gate2_models = _load_primary_and_gate2_models(runtime_cfg, job_dir=JOB, device=device)
    extra_models = _load_extra_models(runtime_cfg, job_dir=JOB, device=device)
    primary_label = runtime_cfg["primary_label"]
    primary_slug = runtime_cfg["primary_slug"]
    fusion_method = runtime_cfg["fusion_method"]
    primary_gate2_name = runtime_cfg["gate2_models"][0]
    workers = max(2, os.cpu_count() or 4)
    note(
        stage="models",
        primary_model=primary_label,
        primary_container=primary_model.get("container"),
        primary_sha256=str(primary_model.get("sha256", ""))[:16],
        extra_models={m["label"]: str(m["model"].get("sha256", ""))[:12] for m in extra_models},
        fusion_method=fusion_method,
        gate2_models={k: str(m.get("sha256", ""))[:12] for k, m in gate2_models.items()},
        save_optimal_shift_maps=runtime_cfg["save_optimal_shift_maps"],
        render_patch_optimal_shift=runtime_cfg["render_patch_optimal_shift"],
        tta_mode=runtime_cfg["tta_mode"],
        tta_scope=runtime_cfg["tta_scope"],
        local_autofocus=runtime_cfg["local_autofocus"],
        autofocus_mode=runtime_cfg["autofocus_mode"],
        autofocus_block_px=runtime_cfg["autofocus_block_px"],
        autofocus_independent_control=runtime_cfg["autofocus_independent_control"],
        z_interp=runtime_cfg["z_interp"],
        upright_align=runtime_cfg["upright_align"],
        upright_order=runtime_cfg["upright_order"],
        upright_convention=runtime_cfg["upright_convention"],
        save_upright_maps=runtime_cfg["save_upright_maps"],
        upright_recto_handed=runtime_cfg["upright_recto_handed"],
        gpu=torch.cuda.get_device_name(0) if use_cuda else "cpu",
        cpus=os.cpu_count(),
        zpeak_refine=bool(args.zpeak_refine),
        target_pixel_um=args.target_pixel_um,
        dual_polarity_mode=args.dual_polarity_mode,
    )

    patches = json.loads((JOB / "patches.json").read_text(encoding="utf-8"))
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
    stock_eval_path = OUT / "stock_windows_primary_eval.json"
    stock_eval: dict[str, Any] = (
        json.loads(stock_eval_path.read_text(encoding="utf-8")) if stock_eval_path.is_file() else {}
    )
    volumes: dict[str, Any] = {}
    axes: dict[str, Any] = {}
    axis_published: dict[str, bool] = {}

    for p in patches:
        name = p["name"]
        if name in results:
            continue
        tick = time.perf_counter()
        opts = resolve_patch_options(p, args, runtime_cfg=runtime_cfg)
        shifts = opts["shifts"]
        tta_mode = opts["tta_mode"]
        tta_scope = opts["tta_scope"]
        tta_views = len(vr.resolve_tta_transforms(tta_mode))
        local_af = opts["local_autofocus"]
        af_shifts = opts["autofocus_shifts"]
        z_interp_req = opts["z_interp"]
        stage1_z_interp = "cubic" if z_interp_req == "direct" else z_interp_req
        upright_order = int(opts["upright_order"])
        upright_convention = opts["upright_convention"]
        save_upright_maps = bool(opts["save_upright_maps"])
        upright_recto_handed = bool(opts["upright_recto_handed"])
        af_ind_ctrl = bool(opts["autofocus_independent_control"])

        zpeak_requested = bool(opts["zpeak_refine"])
        zpeak_auto_disabled = (
            zpeak_requested and (local_af != "off") and not bool(opts["allow_zpeak_with_autofocus"])
        )
        effective_zpeak = zpeak_requested and not zpeak_auto_disabled
        if zpeak_auto_disabled:
            note(
                stage="zpeak_guard",
                patch=name,
                action="auto_disabled_zpeak_refine",
                reason="disabled_with_local_autofocus_to_prevent_double_z_resampling",
            )

        all_shifts = list(shifts) + (list(af_shifts) if local_af != "off" else [])
        max_shift = math.ceil(max((abs(float(s)) for s in all_shifts), default=4.0))
        pixel_um = opts["pixel_um"]
        dst_um = opts["target_pixel_um"] if opts["target_pixel_um"] is not None else pixel_um
        render_offsets, work_offsets = compute_render_offsets(
            shifts,
            pixel_um=pixel_um,
            target_pixel_um=opts["target_pixel_um"],
            zpeak_refine=effective_zpeak,
            zpeak_max_shift=opts["zpeak_max_shift"],
            autofocus_shifts=(af_shifts if local_af != "off" else None),
        )
        window_px = round(vr.WINDOW_MM * 1000.0 / pixel_um)

        if p["volume"] not in volumes:
            volumes[p["volume"]] = cs.open_s3_volume(
                p["volume"],
                vr.S3_ANON,
                cache_dir=Path("/content/ct_cache") / p["scroll"],
                max_cached_chunks=2048,
                prefetch_workers=32,
            )
        if p["umbilicus"] not in axes:
            umb_payload = json.loads((JOB / "meshes" / p["umbilicus"]).read_text(encoding="utf-8"))
            axes[p["umbilicus"]] = vr.axis_from_control_points(umb_payload["control_points"])
            axis_published[p["umbilicus"]] = vr.is_published_umbilicus_payload(umb_payload)

        mesh = tifxyz.read_tifxyz(JOB / "meshes" / name)
        stack, geometric, good, sign = vr.render_surface_stack(
            mesh, volumes[p["volume"]], axes[p["umbilicus"]], offsets=render_offsets
        )
        render_s = round(time.perf_counter() - tick, 1)
        support = float(good.sum()) / max(int(geometric.sum()), 1)
        consistency = vr.analyze_normal_consistency(
            mesh,
            axes[p["umbilicus"]],
            sign=sign,
            has_published_umbilicus=axis_published[p["umbilicus"]],
        )
        dual_mode = opts["dual_polarity_mode"]
        dual_active = (
            True
            if dual_mode == "on"
            else (bool(consistency["normal_uncertain"]) if dual_mode == "auto" else False)
        )
        if opts["upright_align"]:
            try:
                upright_info = vr.estimate_upright_angle(mesh, convention=upright_convention)
                upright_angle_deg = float(upright_info["angle_deg"])
                upright_meta: dict[str, Any] = {
                    "enabled": True,
                    "order": upright_order,
                    "save_upright_maps": save_upright_maps,
                    **upright_info,
                }
            except ValueError as exc:
                upright_angle_deg = 0.0
                upright_meta = {
                    "enabled": True,
                    "angle_deg": 0.0,
                    "convention": upright_convention,
                    "order": upright_order,
                    "save_upright_maps": save_upright_maps,
                    "is_identity": True,
                    "fallback_reason": str(exc),
                }
        else:
            upright_angle_deg = 0.0
            upright_meta = {
                "enabled": False,
                "angle_deg": 0.0,
                "convention": upright_convention,
                "order": upright_order,
                "save_upright_maps": save_upright_maps,
                "is_identity": True,
            }
        try:
            handed_fwd = vr.upright_recto_handedness(
                mesh, normal_sign=sign, polarity="fwd", angle_deg=upright_angle_deg
            )
            handed_rev = vr.upright_recto_handedness(
                mesh, normal_sign=sign, polarity="rev", angle_deg=upright_angle_deg
            )
        except ValueError as exc:
            handed_fwd = {
                "handedness_det": None,
                "needs_fliplr": False,
                "normal_sign": int(sign),
                "polarity": "fwd",
                "angle_deg": round(upright_angle_deg, 4),
                "fallback_reason": str(exc),
            }
            handed_rev = {
                "handedness_det": None,
                "needs_fliplr": False,
                "normal_sign": int(sign),
                "polarity": "rev",
                "angle_deg": round(upright_angle_deg, 4),
                "fallback_reason": str(exc),
            }
        flip_fwd = bool(upright_recto_handed and handed_fwd["needs_fliplr"])
        flip_rev = bool(upright_recto_handed and handed_rev["needs_fliplr"])
        flip_by_dir: dict[str, bool] = {
            "forward": flip_fwd,
            "fwd": flip_fwd,
            "reverse": flip_rev,
            "rev": flip_rev,
        }
        handed_by_pol: dict[str, dict[str, Any]] = {"fwd": handed_fwd, "rev": handed_rev}
        upright_meta["recto_handed_enabled"] = upright_recto_handed
        upright_meta["handedness_fwd"] = handed_fwd
        upright_meta["handedness_rev"] = handed_rev
        upright_meta["pre_inference_fliplr_fwd"] = flip_fwd
        upright_meta["pre_inference_fliplr_rev"] = flip_rev

        entry: dict[str, Any] = {
            "scroll": p["scroll"],
            "primary_model": primary_label,
            "primary_model_sha256": primary_model.get("sha256"),
            "primary_model_container": primary_model.get("container"),
            "gate2_model": primary_gate2_name,
            "gate2_models": list(gate2_models.keys()),
            "mesh_content_sha256": tifxyz.content_sha256(mesh),
            "grid": list(mesh.grid_shape),
            "pixel_um": pixel_um,
            "target_pixel_um": dst_um,
            "offsets": [work_offsets[0], work_offsets[-1]],
            "render_offsets": [render_offsets[0], render_offsets[-1]],
            "render": {
                "raster": list(stack.shape[1:]),
                "normal_sign": sign,
                "geometric_px": int(geometric.sum()),
                "good_px": int(good.sum()),
            },
            "ct_support": round(support, 4),
            "normal_consistency": consistency,
            "dual_polarity": {"mode": dual_mode, "active": dual_active},
            "tta": {"mode": tta_mode, "scope": tta_scope, "views": tta_views},
            "local_autofocus": {
                "mode": local_af,
                "autofocus_mode": opts["autofocus_mode"],
                "block_px": opts["autofocus_block_px"],
                "max_step": opts["autofocus_max_step"],
                "shifts": af_shifts,
                "z_interp": z_interp_req,
                "independent_control": af_ind_ctrl,
                "extra_models": [m["label"] for m in extra_models],
                "fusion_method": fusion_method,
            },
            "upright_alignment": upright_meta,
            "render_seconds": render_s,
            "route": "colab-gpu" if use_cuda else "cpu",
        }
        if p.get("source_tag") is not None:
            entry["source_tag"] = p["source_tag"]
        if support < MIN_SUPPORT:
            entry["excluded"] = f"CT measured on {support:.1%} of geometric pixels (< {MIN_SUPPORT:.0%})"
            results[name] = entry
            results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            note(stage="excluded", patch=name, support=round(support, 4))
            del stack, geometric, good
            gc.collect()
            continue

        # Pre-read flat-sheet CT quality metrics & optional regularized local z-peak refinement
        if effective_zpeak:
            ref = vr.refine_surface_stack(
                stack,
                good,
                offsets=render_offsets,
                out_offsets=work_offsets,
                max_shift=opts["zpeak_max_shift"],
                target_peak_offset=opts["zpeak_target_offset"],
                block_px=opts["zpeak_block_px"],
                pixel_um=pixel_um,
                z_interp=stage1_z_interp,
            )
            stack = ref["stack"]
            offsets = ref["offsets"]
            good = ref["good"]
            entry["geometry_pre_refine"] = ref["pre_metrics"]
            entry["geometry"] = ref["post_metrics"]
            entry["zpeak_refinement"] = {
                "enabled": True,
                "params": ref["params"],
                "guard": ref["guard"],
                "clamped_pixel_fraction": ref["clamped_pixel_fraction"],
                "delta_peak_within_2": ref["delta_peak_within_2"],
                "delta_contrast_gt_4": ref["delta_contrast_gt_4"],
                "delta_off_sheet_fraction": ref["delta_off_sheet_fraction"],
            }
            del ref
        else:
            offsets = render_offsets
            entry["geometry"] = vr.flat_sheet_quality_metrics(
                stack, good, offsets=offsets, pixel_um=pixel_um, block_px=opts["zpeak_block_px"]
            )
            if zpeak_auto_disabled:
                entry["zpeak_refinement"] = {
                    "enabled": False,
                    "requested": True,
                    "auto_disabled_reason": "disabled_with_local_autofocus_to_prevent_double_z_resampling",
                }
            else:
                entry["zpeak_refinement"] = {"enabled": False}

        centre = offsets.index(0)
        villa = vr.villa_valid_mask(mesh, stack.shape[1:])

        # Scale-matched resampling for whole-patch screening (bit-exact no-op when pixel_um == dst_um)
        screen_rs = vr.resample_surface_stack(
            stack,
            src_um=pixel_um,
            dst_um=dst_um,
            masks={"villa": villa},
            offsets=offsets,
            out_offsets=list(range(-8, 9)),
            resample_depth=True,
            z_interp=stage1_z_interp,
        )
        entry["scale_resampling"] = screen_rs["meta"]
        screen_stack_dst = screen_rs["stack"]
        screen_villa_dst = screen_rs["masks"]["villa"]
        is_scale_id = bool(screen_rs["meta"]["is_identity"])

        maps: dict[str, np.ndarray] = {}
        map_paths: dict[str, str] = {}
        map_sha256: dict[str, str] = {}
        screen_tta: bool | str = tta_mode if (tta_mode != "off" and tta_scope == "all") else False
        if abs(upright_angle_deg) > 1e-6:
            rot_screen = vr.rotate_stack_upright(
                screen_stack_dst, upright_angle_deg, masks={"villa": screen_villa_dst}, order=upright_order
            )
            run_screen_stack = rot_screen["stack"]
            run_screen_mask = rot_screen["masks"]["villa"]
            screen_back_shape: tuple[int, int] | None = (
                int(screen_villa_dst.shape[0]),
                int(screen_villa_dst.shape[1]),
            )
            screen_back_mask: np.ndarray | None = screen_villa_dst
        else:
            rot_screen = None
            run_screen_stack = screen_stack_dst
            run_screen_mask = screen_villa_dst
            screen_back_shape = None
            screen_back_mask = None
        for direction, label in (("forward", "forward"), ("reverse", "reversed")):
            res = _read_at_scale(
                run_screen_stack,
                run_screen_mask,
                villa,
                primary_model,
                direction,
                workers,
                src_um=pixel_um,
                dst_um=dst_um,
                is_identity=is_scale_id,
                device=device,
                batch=args.batch,
                tta=screen_tta,
                upright_angle_deg=upright_angle_deg,
                upright_order=upright_order,
                upright_flip_h=flip_by_dir[direction],
                pre_rotated_orig_shape=screen_back_shape,
                pre_rotated_orig_mask=screen_back_mask,
            )
            maps[label] = res["probability"]
            fname = f"{name}_{label}_{primary_slug}_raw.tif"
            out_tif = OUT / "maps" / fname
            tifffile.imwrite(out_tif, res["uint8"], compression="zlib")
            map_paths[label] = f"maps/{fname}"
            map_sha256[label] = vr.sha256_file(out_tif)
        del rot_screen, run_screen_stack, run_screen_mask
        entry["map_paths"] = map_paths
        entry["map_sha256"] = map_sha256

        entry["statistics"] = vr.mesh_statistics(
            mesh,
            maps["forward"],
            maps["reversed"],
            good,
            margin=vr.PRIMARY_MARGIN_PX,
            pixel_um=pixel_um,
            window_px=window_px,
            dual_polarity=dual_active,
        )
        entry["statistics_margin96"] = vr.mesh_statistics(
            mesh,
            maps["forward"],
            maps["reversed"],
            good,
            margin=vr.SECONDARY_MARGIN_PX,
            pixel_um=pixel_um,
            window_px=window_px,
            dual_polarity=dual_active,
        )

        small = [stack[centre][::4, ::4]] + [
            (np.clip(maps[k], 0, 1)[::4, ::4] * 255).astype(np.uint8) for k in ("forward", "reversed")
        ]
        gap = np.full((small[0].shape[0], 8), 255, dtype=np.uint8)
        Image.fromarray(np.concatenate([small[0], gap, small[1], gap, small[2]], axis=1)).save(
            OUT / "maps" / f"{name}_q4.png"
        )
        entry["read_seconds"] = round(time.perf_counter() - tick - render_s, 1)
        s, t = entry["statistics"], entry["statistics_margin96"]
        note(
            stage="read",
            patch=name,
            primary=primary_label,
            geometry=[entry["geometry"].get("share_contrast_gt_4"), entry["geometry"].get("share_peak_within_2")],
            r384=[s["share_fwd"], s["share_rev"], s["ratio"], s["screen_pass"]],
            r96=[t["share_fwd"], t["share_rev"], t["ratio"], t["screen_pass"]],
            dual_polarity=dual_active,
            scale_id=is_scale_id,
        )

        surface = reader_pack.surface_pixels(mesh)
        inners = {m: stress_bench.interior(surface, m) for m in MARGINS}
        height, width = villa.shape

        # Optional apples-to-apples re-scoring of tracked stock windows at shift=0 (@0.35/@0.50/etc.)
        tracked = list(p.get("stock_windows") or [])
        for sw in tracked:
            sw_label = str(sw["label"])
            r_sw, c_sw = int(sw["row"]), int(sw["col"])
            m_sw = int(sw.get("margin", vr.PRIMARY_MARGIN_PX))
            win_mask = np.zeros((height, width), dtype=bool)
            win_mask[r_sw : min(height, r_sw + window_px), c_sw : min(width, c_sw + window_px)] = True
            px_sw = win_mask & inners[m_sw] & good
            if not px_sw.any():
                continue
            pol_sw = str(sw.get("polarity", "fwd"))
            r1_sw, c1_sw = min(height, r_sw + window_px), min(width, c_sw + window_px)
            wstats_sw = vr.window_polarity_stats(
                maps["forward"][r_sw:r1_sw, c_sw:c1_sw],
                maps["reversed"][r_sw:r1_sw, c_sw:c1_sw],
                px_sw[r_sw:r1_sw, c_sw:c1_sw],
                polarity=pol_sw,
            )
            sf50 = float(wstats_sw["share_fwd@0.50"])
            sr50 = float(wstats_sw["share_rev@0.50"])
            g2_style = (
                vr.evaluate_gate2_dual(sf50, sr50, polarity=pol_sw)
                if dual_active
                else {**vr.evaluate_gate2(sf50, sr50), "polarity": "fwd"}
            )
            stock_eval[sw_label] = {
                "label": sw_label,
                "mesh": name,
                "scroll": p["scroll"],
                "primary_model": primary_label,
                "row": r_sw,
                "col": c_sw,
                "margin": m_sw,
                "stock_polarity": pol_sw,
                "stock_share_fwd": sw.get("share_fwd"),
                "stock_share_rev": sw.get("share_rev"),
                "stock_ratio": sw.get("ratio"),
                **wstats_sw,
                "primary_gate2_style": g2_style,
            }
        if tracked:
            stock_eval_path.write_text(json.dumps(stock_eval, indent=1), encoding="utf-8")

        if p.get("windows") is not None:
            chosen, margin = [dict(w) for w in p["windows"]], int(p.get("ranked_at_margin", vr.PRIMARY_MARGIN_PX))
            entry["gate_windows_from"] = "given"
        else:
            src, margin = (s, vr.PRIMARY_MARGIN_PX) if s["windows_ranked"] else (t, vr.SECONDARY_MARGIN_PX)
            if dual_active:
                raw_chosen = src.get("best_windows_dual", src["best_windows"])[:3] if src["windows_ranked"] else []
            else:
                raw_chosen = src["best_windows"][:3] if src["windows_ranked"] else []
            min_diff = float(p.get("min_gate1_diff", 0.0))
            min_ratio = float(p.get("min_gate1_ratio", 0.0))
            chosen = []
            skipped_g1 = []
            for w in raw_chosen:
                sf, sr = float(w["share_fwd"]), float(w["share_rev"])
                if dual_active:
                    prim = float(w.get("primary_share", max(sf, sr)))
                    ctrl = float(w.get("control_share", min(sf, sr)))
                    diff = float(w.get("excess", prim - ctrl))
                else:
                    prim, ctrl = sf, sr
                    diff = float(w["difference"])
                ratio_ok = (min_ratio <= 0.0) or (prim > 0 and (ctrl == 0 or prim / ctrl >= min_ratio))
                diff_ok = (min_diff <= 0.0) or (diff >= min_diff)
                if ratio_ok and diff_ok:
                    chosen.append(dict(w))
                else:
                    skipped_g1.append(
                        {"row": w["row"], "col": w["col"], "share_fwd": sf, "share_rev": sr, "difference": diff}
                    )
            if skipped_g1:
                entry["gate1_prefilter_skipped"] = skipped_g1
            if tracked:
                seen_rc = {(int(w["row"]), int(w["col"])) for w in chosen}
                for sw in tracked:
                    rc = (int(sw["row"]), int(sw["col"]))
                    if rc not in seen_rc:
                        seen_rc.add(rc)
                        ev = stock_eval.get(str(sw["label"]), {})
                        sf50 = float(ev.get("share_fwd@0.50", 0.0))
                        sr50 = float(ev.get("share_rev@0.50", 0.0))
                        chosen.append(
                            {
                                "row": rc[0],
                                "col": rc[1],
                                "share_fwd": sf50,
                                "share_rev": sr50,
                                "difference": sf50 - sr50,
                                "excess": abs(sf50 - sr50),
                                "from_stock_tracked": True,
                            }
                        )
                entry["gate_windows_from"] = "this_read_union_stock_tracked"
            else:
                entry["gate_windows_from"] = "this_read"

        dst_sweep_offsets = list(range(-(8 + max_shift), 8 + max_shift + 1))
        primary_depth = int(primary_model.get("depth", 17))
        opt_windows_meta: dict[str, Any] = {}
        af_windows_meta: dict[str, Any] = {}
        passing_window_shifts: list[tuple[float, int | float, str]] = []

        for w in chosen:
            label = f"{name}_r{w['row']}_c{w['col']}"
            g_tick = time.perf_counter()
            row, col = int(w["row"]), int(w["col"])
            if save_upright_maps and abs(upright_angle_deg) > 1e-6:
                r0, r1, c0, c1 = vr.compute_upright_padded_crop_bounds(
                    row, col, window_px, height, width, upright_angle_deg, read_margin=vr.READ_MARGIN_PX
                )
            else:
                r0, c0 = max(0, row - vr.READ_MARGIN_PX), max(0, col - vr.READ_MARGIN_PX)
                r1 = min(height, row + window_px + vr.READ_MARGIN_PX)
                c1 = min(width, col + window_px + vr.READ_MARGIN_PX)
            crop = np.ascontiguousarray(stack[:, r0:r1, c0:c1])
            region = villa[r0:r1, c0:c1]
            window = np.zeros_like(region)
            window[row - r0 : row - r0 + window_px, col - c0 : col - c0 + window_px] = True
            pixels = {m: window & inners[m][r0:r1, c0:c1] for m in MARGINS}

            # Fill shift=0 share_fwd/share_rev/difference if omitted in explicit patches.json windows
            if "share_fwd" not in w or "share_rev" not in w or "difference" not in w:
                px_m = pixels[margin]
                if px_m.any():
                    sf_w = float((maps["forward"][r0:r1, c0:c1][px_m] >= vr.DEFAULT_THRESHOLD).mean())
                    sr_w = float((maps["reversed"][r0:r1, c0:c1][px_m] >= vr.DEFAULT_THRESHOLD).mean())
                else:
                    sf_w, sr_w = 0.0, 0.0
                w.setdefault("share_fwd", round(sf_w, 6))
                w.setdefault("share_rev", round(sr_w, 6))
                w.setdefault("difference", round(sf_w - sr_w, 6))

            # Resample the window crop once across the full Gate-1 sweep halo (no-op when src_um == dst_um)
            crop_rs = vr.resample_surface_stack(
                crop,
                src_um=pixel_um,
                dst_um=dst_um,
                masks={"region": region},
                offsets=offsets,
                out_offsets=dst_sweep_offsets,
                resample_depth=True,
                z_interp=stage1_z_interp,
            )
            crop_dst = crop_rs["stack"]
            region_dst = crop_rs["masks"]["region"]
            crop_is_id = bool(crop_rs["meta"]["is_identity"])
            if abs(upright_angle_deg) > 1e-6:
                rot_crop = vr.rotate_stack_upright(
                    crop_dst, upright_angle_deg, masks={"region": region_dst}, order=upright_order
                )
                run_crop_dst = rot_crop["stack"]
                run_region_dst = rot_crop["masks"]["region"]
                crop_back_shape: tuple[int, int] | None = (
                    int(region_dst.shape[0]),
                    int(region_dst.shape[1]),
                )
                crop_back_mask: np.ndarray | None = region_dst
            else:
                rot_crop = None
                run_crop_dst = crop_dst
                run_region_dst = region_dst
                crop_back_shape = None
                crop_back_mask = None

            center_r_nat = (row - r0) + (window_px - 1) / 2.0
            center_c_nat = (col - c0) + (window_px - 1) / 2.0
            if crop_is_id:
                center_dst = (center_r_nat, center_c_nat)
                win_up_px = window_px
            else:
                center_dst = vr.map_pixel_src_to_dst(center_r_nat, center_c_nat, pixel_um, dst_um)
                win_up_px = round(window_px * pixel_um / dst_um)

            orig_dst_shape = (int(region_dst.shape[0]), int(region_dst.shape[1]))

            def _crop_upright_window(
                arr_rot: np.ndarray,
                *,
                pad_value: float = 0,
                flip_h: bool = False,
                _orig_shape: tuple[int, int] = orig_dst_shape,
                _angle_deg: float = upright_angle_deg,
                _center_rc: tuple[float, float] = center_dst,
                _win_px: int = win_up_px,
            ) -> np.ndarray:
                return vr.extract_upright_center_crop(
                    arr_rot,
                    orig_shape=_orig_shape,
                    angle_deg=_angle_deg,
                    center_rc_in_orig=_center_rc,
                    window_px=_win_px,
                    pad_value=pad_value,
                    flip_h=flip_h,
                )

            rows: list[dict[str, Any]] = []
            best_by_pol: dict[str, tuple[float, int | float, dict[str, np.ndarray], dict[str, np.ndarray] | None]] = {}
            shift0_probs: dict[str, np.ndarray] | None = None
            for shift in shifts:
                shift_val = vr._canonical_shift_value(shift)
                sub = vr.slice_stack_at_shift(
                    run_crop_dst,
                    dst_sweep_offsets,
                    shift_val,
                    model_depth=primary_depth,
                    z_interp=stage1_z_interp,
                )
                e: dict[str, Any] = {"shift": shift_val}
                pair_probs: dict[str, np.ndarray] = {}
                pair_up_probs: dict[str, np.ndarray] | None = {} if save_upright_maps else None
                for direction, key in (("forward", "fwd"), ("reverse", "rev")):
                    read_out = _read_at_scale(
                        sub,
                        run_region_dst,
                        region,
                        primary_model,
                        direction,
                        workers,
                        src_um=pixel_um,
                        dst_um=dst_um,
                        is_identity=crop_is_id,
                        device=device,
                        batch=args.batch,
                        tta=screen_tta,
                        upright_angle_deg=upright_angle_deg,
                        upright_order=upright_order,
                        upright_flip_h=flip_by_dir[direction],
                        pre_rotated_orig_shape=crop_back_shape,
                        pre_rotated_orig_mask=crop_back_mask,
                        return_upright=save_upright_maps,
                    )
                    prob = read_out["probability"]
                    pair_probs[key] = prob
                    if pair_up_probs is not None:
                        pair_up_probs[key] = read_out["probability_upright"]
                    for m, px in pixels.items():
                        if px.any():
                            vals = prob[px]
                            e[f"share_{key}_{m}"] = round(float((vals >= vr.DEFAULT_THRESHOLD).mean()), 6)
                            e[f"share_{key}_0p35_{m}"] = round(float((vals >= 0.35).mean()), 6)
                        else:
                            e[f"share_{key}_{m}"] = None
                            e[f"share_{key}_0p35_{m}"] = None
                rows.append(e)
                if abs(float(shift_val)) < 1e-6:
                    shift0_probs = pair_probs
                for pol in ("fwd", "rev"):
                    sc = e.get(f"share_{pol}_{margin}")
                    score_val = float(sc) if sc is not None else -1.0
                    prev = best_by_pol.get(pol)
                    if prev is None or (score_val, -abs(float(shift_val))) > (prev[0], -abs(float(prev[1]))):
                        best_by_pol[pol] = (score_val, shift_val, pair_probs, pair_up_probs)

            if dual_active:
                g1_evals = {str(m): vr.evaluate_gate1_dual(rows, m) for m in MARGINS}
                verdict = g1_evals[str(margin)]
                winning_polarity = str(verdict.get("polarity", "fwd"))
                diff_rank = float(w.get("excess", abs(float(w["difference"]))))
            else:
                g1_evals = {str(m): vr.evaluate_gate1(rows, m) for m in MARGINS}
                verdict = g1_evals[str(margin)]
                winning_polarity = "fwd"
                diff_rank = float(w["difference"])

            opt_info = vr.select_optimal_shift(rows, margin, polarity=winning_polarity)
            best_shift = (
                opt_info["best_shift"]
                if opt_info.get("evaluable")
                else verdict.get("forward_peak_shift", 0)
            )
            best_pair = best_by_pol[winning_polarity][2] if winning_polarity in best_by_pol else None
            best_up_pair = best_by_pol[winning_polarity][3] if winning_polarity in best_by_pol else None
            prim_px = pixels[margin]
            stats_shift0 = (
                vr.window_polarity_stats(shift0_probs["fwd"], shift0_probs["rev"], prim_px, polarity=winning_polarity)
                if shift0_probs is not None
                else None
            )
            stats_best = (
                vr.window_polarity_stats(best_pair["fwd"], best_pair["rev"], prim_px, polarity=winning_polarity)
                if best_pair is not None
                else None
            )

            ct_prob_for_diag: np.ndarray | None = None
            opt_map_meta: dict[str, Any] | None = None
            save_opt_mode = opts["save_optimal_shift_maps"]
            should_save_opt = (
                best_pair is not None
                and (save_opt_mode == "all" or (save_opt_mode == "pass" and bool(verdict.get("pass"))))
            )
            if should_save_opt and best_pair is not None:
                shift_tag = vr.format_shift_tag(best_shift)
                pol_label = "forward" if winning_polarity == "fwd" else "reversed"
                ctrl_label = "reversed" if winning_polarity == "fwd" else "forward"
                opt_pair = best_pair
                opt_up_pair = best_up_pair
                opt_tta_stats: dict[str, Any] | None = None
                if tta_mode != "off" and tta_scope == "optimal":
                    sub_best = vr.slice_stack_at_shift(
                        run_crop_dst,
                        dst_sweep_offsets,
                        best_shift,
                        model_depth=primary_depth,
                        z_interp=stage1_z_interp,
                    )
                    opt_pair = {}
                    opt_up_pair = {} if save_upright_maps else None
                    for direction, key in (("forward", "fwd"), ("reverse", "rev")):
                        r_opt = _read_at_scale(
                            sub_best,
                            run_region_dst,
                            region,
                            primary_model,
                            direction,
                            workers,
                            src_um=pixel_um,
                            dst_um=dst_um,
                            is_identity=crop_is_id,
                            device=device,
                            batch=args.batch,
                            tta=tta_mode,
                            upright_angle_deg=upright_angle_deg,
                            upright_order=upright_order,
                            upright_flip_h=flip_by_dir[direction],
                            pre_rotated_orig_shape=crop_back_shape,
                            pre_rotated_orig_mask=crop_back_mask,
                            return_upright=save_upright_maps,
                        )
                        opt_pair[key] = r_opt["probability"]
                        if opt_up_pair is not None:
                            opt_up_pair[key] = r_opt["probability_upright"]
                    opt_tta_stats = vr.window_polarity_stats(
                        opt_pair["fwd"], opt_pair["rev"], prim_px, polarity=winning_polarity
                    )
                prim_prob = opt_pair[winning_polarity]
                ctrl_prob = opt_pair["rev" if winning_polarity == "fwd" else "fwd"]
                ct_prob_for_diag = vr.extract_window_crop(
                    prim_prob,
                    row=row,
                    col=col,
                    region_r0=r0,
                    region_c0=c0,
                    window_px=window_px,
                    pad_value=0.0,
                )

                prim_crop = vr.extract_window_crop(
                    (np.clip(prim_prob, 0.0, 1.0) * 255.0).astype(np.uint8),
                    row=row,
                    col=col,
                    region_r0=r0,
                    region_c0=c0,
                    window_px=window_px,
                )
                ctrl_crop = vr.extract_window_crop(
                    (np.clip(ctrl_prob, 0.0, 1.0) * 255.0).astype(np.uint8),
                    row=row,
                    col=col,
                    region_r0=r0,
                    region_c0=c0,
                    window_px=window_px,
                )
                opt_tta_tag = f"_tta-{tta_mode}" if tta_mode != "off" else ""
                prim_fname = f"{label}_shift{shift_tag}_{pol_label}_{primary_slug}{opt_tta_tag}_raw.tif"
                ctrl_fname = f"{label}_shift{shift_tag}_{ctrl_label}_{primary_slug}{opt_tta_tag}_raw.tif"
                prim_out = OUT / "maps" / "optimal_shift" / prim_fname
                ctrl_out = OUT / "maps" / "optimal_shift" / ctrl_fname
                tifffile.imwrite(prim_out, prim_crop, compression="zlib")
                tifffile.imwrite(ctrl_out, ctrl_crop, compression="zlib")
                opt_map_meta = {
                    "best_shift": best_shift,
                    "shift_tag": shift_tag,
                    "polarity": winning_polarity,
                    "model": primary_label,
                    "model_sha256": primary_model.get("sha256"),
                    "tta_mode": tta_mode,
                    "tta_views": tta_views,
                    "primary_map_path": f"maps/optimal_shift/{prim_fname}",
                    "primary_map_sha256": vr.sha256_file(prim_out),
                    "control_map_path": f"maps/optimal_shift/{ctrl_fname}",
                    "control_map_sha256": vr.sha256_file(ctrl_out),
                    "shift0_primary_map_path": map_paths[pol_label],
                    "shift0_control_map_path": map_paths[ctrl_label],
                    "crop_origin": [row, col],
                    "window_px": window_px,
                    "is_window_crop": True,
                }
                if save_upright_maps and opt_up_pair is not None:
                    win_flip_opt = flip_by_dir[winning_polarity]
                    ctrl_pol_opt = "rev" if winning_polarity == "fwd" else "fwd"
                    ctrl_flip_opt = flip_by_dir[ctrl_pol_opt]
                    up_prim_opt = _crop_upright_window(
                        (np.clip(opt_up_pair[winning_polarity], 0.0, 1.0) * 255.0).astype(np.uint8),
                        flip_h=win_flip_opt,
                    )
                    up_ctrl_opt = _crop_upright_window(
                        (np.clip(opt_up_pair[ctrl_pol_opt], 0.0, 1.0) * 255.0).astype(np.uint8),
                        flip_h=ctrl_flip_opt,
                    )
                    opt_mask_src = (
                        np.ascontiguousarray(run_region_dst[:, ::-1]) if win_flip_opt else run_region_dst
                    )
                    up_mask_opt = _crop_upright_window(opt_mask_src.astype(np.uint8), flip_h=win_flip_opt) > 0
                    up_prim_fn = f"{label}_shift{shift_tag}_{pol_label}_{primary_slug}{opt_tta_tag}_upright_raw.tif"
                    up_ctrl_fn = f"{label}_shift{shift_tag}_{ctrl_label}_{primary_slug}{opt_tta_tag}_upright_raw.tif"
                    up_prim_out = OUT / "maps" / "optimal_shift" / up_prim_fn
                    up_ctrl_out = OUT / "maps" / "optimal_shift" / up_ctrl_fn
                    tifffile.imwrite(up_prim_out, up_prim_opt, compression="zlib")
                    tifffile.imwrite(up_ctrl_out, up_ctrl_opt, compression="zlib")
                    opt_map_meta.update(
                        {
                            "upright_primary_map_path": f"maps/optimal_shift/{up_prim_fn}",
                            "upright_primary_map_sha256": vr.sha256_file(up_prim_out),
                            "upright_control_map_path": f"maps/optimal_shift/{up_ctrl_fn}",
                            "upright_control_map_sha256": vr.sha256_file(up_ctrl_out),
                            "upright_angle_deg": round(upright_angle_deg, 4),
                            "upright_convention": upright_convention,
                            "upright_recto_handed": upright_recto_handed,
                            "upright_flip_h": win_flip_opt,
                            "upright_handedness_det": handed_by_pol[winning_polarity]["handedness_det"],
                            "upright_window_px": int(win_up_px),
                            "upright_valid_fraction": round(float(up_mask_opt.mean()), 6),
                            "upright_zero_wedge_px": int((~up_mask_opt).sum()),
                        }
                    )
                if opt_tta_stats is not None:
                    opt_map_meta["window_stats_tta"] = opt_tta_stats
                opt_windows_meta[label] = opt_map_meta

            autofocus_meta: dict[str, Any] | None = None
            should_autofocus = local_af == "all" or (local_af == "pass" and bool(verdict.get("pass")))
            if should_autofocus:
                pol_label = "forward" if winning_polarity == "fwd" else "reversed"
                ctrl_label = "reversed" if winning_polarity == "fwd" else "forward"
                af_dir = "forward" if winning_polarity == "fwd" else "reverse"
                af_flip_h = flip_by_dir[winning_polarity]
                af_tta: bool | str = tta_mode if tta_mode != "off" else False
                direct_fn = (
                    _make_direct_sample_fn(mesh, volumes[p["volume"]], sign, r0, r1, c0, c1)
                    if z_interp_req == "direct"
                    else None
                )
                af_res = vr.local_autofocus_read(
                    crop_dst,
                    region_dst,
                    primary_model,
                    af_dir,
                    shifts=af_shifts,
                    offsets=dst_sweep_offsets,
                    mode=opts["autofocus_mode"],
                    block_px=opts["autofocus_block_px"],
                    max_block_step=opts["autofocus_max_step"],
                    anchor_shift=best_shift,
                    tta=af_tta,
                    evaluate_control=True,
                    independent_control=af_ind_ctrl,
                    src_um=pixel_um,
                    dst_um=dst_um,
                    mask_native=region,
                    is_identity=crop_is_id,
                    batch=args.batch,
                    device=device,
                    workers=workers,
                    gpu_normalize=use_cuda,
                    autocast_dtype=torch.float16 if use_cuda else None,
                    upright_angle_deg=upright_angle_deg,
                    z_interp=stage1_z_interp,
                    upright_order=upright_order,
                    upright_flip_h=af_flip_h,
                    direct_sample_fn=direct_fn,
                )
                af_prim_prob_win = vr.extract_window_crop(
                    af_res["probability"],
                    row=row,
                    col=col,
                    region_r0=r0,
                    region_c0=c0,
                    window_px=window_px,
                    pad_value=0.0,
                )
                af_ctrl_prob_win = (
                    vr.extract_window_crop(
                        af_res["control_probability"],
                        row=row,
                        col=col,
                        region_r0=r0,
                        region_c0=c0,
                        window_px=window_px,
                        pad_value=0.0,
                    )
                    if af_res["control_probability"] is not None
                    else None
                )
                ct_prob_for_diag = af_prim_prob_win
                af_prim_crop = vr.extract_window_crop(
                    af_res["uint8"],
                    row=row,
                    col=col,
                    region_r0=r0,
                    region_c0=c0,
                    window_px=window_px,
                )
                af_ctrl_crop = (
                    vr.extract_window_crop(
                        af_res["control_uint8"],
                        row=row,
                        col=col,
                        region_r0=r0,
                        region_c0=c0,
                        window_px=window_px,
                    )
                    if af_res["control_uint8"] is not None
                    else None
                )
                af_shift_crop = vr.extract_window_crop(
                    af_res["shift_full"],
                    row=row,
                    col=col,
                    region_r0=r0,
                    region_c0=c0,
                    window_px=window_px,
                    pad_value=float(af_res["anchor_shift"]),
                )
                af_ct_crop = vr.extract_window_crop(
                    af_res["refocused_ct_center"],
                    row=row,
                    col=col,
                    region_r0=r0,
                    region_c0=c0,
                    window_px=window_px,
                )
                af_eff_tta = tta_mode if opts["autofocus_mode"] == "surface_resample" else "off"
                af_tta_tag = f"_tta-{af_eff_tta}" if af_eff_tta != "off" else ""
                af_prim_fname = f"{label}_autofocus_{pol_label}_{primary_slug}{af_tta_tag}_raw.tif"
                af_ctrl_fname = f"{label}_autofocus_{ctrl_label}_{primary_slug}{af_tta_tag}_raw.tif"
                af_field_fname = f"{label}_autofocus_shift_field.tif"
                af_ct_fname = f"{label}_autofocus_ct.png"
                af_prim_out = OUT / "maps" / "autofocus" / af_prim_fname
                af_ctrl_out = OUT / "maps" / "autofocus" / af_ctrl_fname
                af_field_out = OUT / "maps" / "autofocus" / af_field_fname
                af_ct_out = OUT / "maps" / "autofocus" / af_ct_fname
                tifffile.imwrite(af_prim_out, af_prim_crop, compression="zlib")
                if af_ctrl_crop is not None:
                    tifffile.imwrite(af_ctrl_out, af_ctrl_crop, compression="zlib")
                tifffile.imwrite(af_field_out, af_shift_crop.astype(np.float32), compression="zlib")
                Image.fromarray(af_ct_crop, mode="L").save(af_ct_out)

                if af_res["control_probability"] is not None:
                    af_fwd_p = af_res["probability"] if winning_polarity == "fwd" else af_res["control_probability"]
                    af_rev_p = af_res["control_probability"] if winning_polarity == "fwd" else af_res["probability"]
                    af_stats = vr.window_polarity_stats(af_fwd_p, af_rev_p, prim_px, polarity=winning_polarity)
                else:
                    af_stats = vr.window_probability_stats(af_res["probability"], prim_px)

                autofocus_meta = {
                    "mode": af_res["mode"],
                    "polarity": winning_polarity,
                    "anchor_shift": af_res["anchor_shift"],
                    "model": primary_label,
                    "model_sha256": primary_model.get("sha256"),
                    "tta_mode": af_eff_tta,
                    "tta_views": int(af_res["tta_views"]),
                    "z_interp": af_res["z_interp"],
                    "used_direct_sample": bool(af_res["used_direct_sample"]),
                    "independent_control": bool(af_res["independent_control"]),
                    "primary_map_path": f"maps/autofocus/{af_prim_fname}",
                    "primary_map_sha256": vr.sha256_file(af_prim_out),
                    "control_map_path": f"maps/autofocus/{af_ctrl_fname}" if af_ctrl_crop is not None else None,
                    "control_map_sha256": vr.sha256_file(af_ctrl_out) if af_ctrl_crop is not None else None,
                    "shift_field_path": f"maps/autofocus/{af_field_fname}",
                    "shift_field_sha256": vr.sha256_file(af_field_out),
                    "refocused_ct_png": f"maps/autofocus/{af_ct_fname}",
                    "guard": af_res["guard"],
                    "params": af_res["params"],
                    "in_bounds_fraction": af_res["in_bounds_fraction"],
                    "per_shift_summary": af_res["per_shift_summary"],
                    "window_stats_autofocus": af_stats,
                    "crop_origin": [row, col],
                    "window_px": window_px,
                    "is_window_crop": True,
                    "seconds": af_res["seconds"],
                }
                if "control_guard" in af_res:
                    autofocus_meta["control_anchor_shift"] = af_res["control_anchor_shift"]
                    autofocus_meta["control_guard"] = af_res["control_guard"]

                prim_up_prob_win: np.ndarray | None = None
                ctrl_up_prob_win: np.ndarray | None = None
                if save_upright_maps:
                    prim_up_prob_win = _crop_upright_window(
                        af_res["probability_upright"], pad_value=0.0, flip_h=af_flip_h
                    )
                    ctrl_up_prob_win = (
                        _crop_upright_window(
                            af_res["control_probability_upright"], pad_value=0.0, flip_h=af_flip_h
                        )
                        if af_res.get("control_probability_upright") is not None
                        else None
                    )
                    af_up_mask = (
                        _crop_upright_window(
                            af_res["upright_mask"].astype(np.uint8), pad_value=0, flip_h=af_flip_h
                        )
                        > 0
                    )
                    up_p_u8 = (np.clip(prim_up_prob_win, 0.0, 1.0) * 255.0).astype(np.uint8)
                    up_p_fn = f"{label}_autofocus_{pol_label}_{primary_slug}{af_tta_tag}_upright_raw.tif"
                    up_p_out = OUT / "maps" / "autofocus" / up_p_fn
                    tifffile.imwrite(up_p_out, up_p_u8, compression="zlib")
                    up_c_fn = f"{label}_autofocus_{ctrl_label}_{primary_slug}{af_tta_tag}_upright_raw.tif"
                    up_c_out = OUT / "maps" / "autofocus" / up_c_fn
                    if ctrl_up_prob_win is not None:
                        tifffile.imwrite(
                            up_c_out,
                            (np.clip(ctrl_up_prob_win, 0.0, 1.0) * 255.0).astype(np.uint8),
                            compression="zlib",
                        )
                    autofocus_meta.update(
                        {
                            "upright_primary_map_path": f"maps/autofocus/{up_p_fn}",
                            "upright_primary_map_sha256": vr.sha256_file(up_p_out),
                            "upright_control_map_path": (
                                f"maps/autofocus/{up_c_fn}" if ctrl_up_prob_win is not None else None
                            ),
                            "upright_control_map_sha256": (
                                vr.sha256_file(up_c_out) if ctrl_up_prob_win is not None else None
                            ),
                            "upright_angle_deg": round(upright_angle_deg, 4),
                            "upright_convention": upright_convention,
                            "upright_recto_handed": upright_recto_handed,
                            "upright_flip_h": af_flip_h,
                            "upright_handedness_det": handed_by_pol[winning_polarity]["handedness_det"],
                            "upright_window_px": int(win_up_px),
                            "upright_valid_fraction": round(float(af_up_mask.mean()), 6),
                            "upright_zero_wedge_px": int((~af_up_mask).sum()),
                        }
                    )

                # Single-pass multi-checkpoint autofocus + median/mean fusion on the exact same streamed CT
                if extra_models:
                    prim_nat_stack: list[np.ndarray] = [af_prim_prob_win]
                    ctrl_nat_stack: list[np.ndarray] = (
                        [af_ctrl_prob_win] if af_ctrl_prob_win is not None else []
                    )
                    prim_up_stack: list[np.ndarray] = (
                        [prim_up_prob_win] if prim_up_prob_win is not None else []
                    )
                    ctrl_up_stack: list[np.ndarray] = (
                        [ctrl_up_prob_win] if ctrl_up_prob_win is not None else []
                    )
                    prim_full_stack: list[np.ndarray] = [af_res["probability"]]
                    ctrl_full_stack: list[np.ndarray] = (
                        [af_res["control_probability"]] if af_res["control_probability"] is not None else []
                    )
                    multi_meta: dict[str, Any] = {
                        primary_label: {
                            "model": primary_label,
                            "model_sha256": primary_model.get("sha256"),
                            "primary_map_path": autofocus_meta["primary_map_path"],
                            "control_map_path": autofocus_meta["control_map_path"],
                            "upright_primary_map_path": autofocus_meta.get("upright_primary_map_path"),
                            "upright_control_map_path": autofocus_meta.get("upright_control_map_path"),
                            "window_stats_autofocus": af_stats,
                        }
                    }
                    model_labels_all = [primary_label]
                    for ex_item in extra_models:
                        ex_lbl = ex_item["label"]
                        ex_slug = ex_item["slug"]
                        ex_mod = ex_item["model"]
                        ex_res = vr.local_autofocus_read(
                            crop_dst,
                            region_dst,
                            ex_mod,
                            af_dir,
                            shifts=af_shifts,
                            offsets=dst_sweep_offsets,
                            mode=opts["autofocus_mode"],
                            block_px=opts["autofocus_block_px"],
                            max_block_step=opts["autofocus_max_step"],
                            anchor_shift=best_shift,
                            tta=af_tta,
                            evaluate_control=True,
                            independent_control=af_ind_ctrl,
                            src_um=pixel_um,
                            dst_um=dst_um,
                            mask_native=region,
                            is_identity=crop_is_id,
                            batch=args.batch,
                            device=device,
                            workers=workers,
                            gpu_normalize=use_cuda,
                            autocast_dtype=torch.float16 if use_cuda else None,
                            upright_angle_deg=upright_angle_deg,
                            z_interp=stage1_z_interp,
                            upright_order=upright_order,
                            upright_flip_h=af_flip_h,
                            direct_sample_fn=direct_fn,
                        )
                        ex_p_win = vr.extract_window_crop(
                            ex_res["probability"],
                            row=row,
                            col=col,
                            region_r0=r0,
                            region_c0=c0,
                            window_px=window_px,
                            pad_value=0.0,
                        )
                        ex_c_win = (
                            vr.extract_window_crop(
                                ex_res["control_probability"],
                                row=row,
                                col=col,
                                region_r0=r0,
                                region_c0=c0,
                                window_px=window_px,
                                pad_value=0.0,
                            )
                            if ex_res["control_probability"] is not None
                            else None
                        )
                        ex_p_fn = f"{label}_autofocus_{pol_label}_{ex_slug}{af_tta_tag}_raw.tif"
                        ex_c_fn = f"{label}_autofocus_{ctrl_label}_{ex_slug}{af_tta_tag}_raw.tif"
                        ex_p_out = OUT / "maps" / "autofocus" / ex_p_fn
                        ex_c_out = OUT / "maps" / "autofocus" / ex_c_fn
                        tifffile.imwrite(
                            ex_p_out,
                            (np.clip(ex_p_win, 0.0, 1.0) * 255.0).astype(np.uint8),
                            compression="zlib",
                        )
                        if ex_c_win is not None:
                            tifffile.imwrite(
                                ex_c_out,
                                (np.clip(ex_c_win, 0.0, 1.0) * 255.0).astype(np.uint8),
                                compression="zlib",
                            )
                        ex_entry: dict[str, Any] = {
                            "model": ex_lbl,
                            "model_sha256": ex_mod.get("sha256"),
                            "primary_map_path": f"maps/autofocus/{ex_p_fn}",
                            "primary_map_sha256": vr.sha256_file(ex_p_out),
                            "control_map_path": f"maps/autofocus/{ex_c_fn}" if ex_c_win is not None else None,
                            "control_map_sha256": vr.sha256_file(ex_c_out) if ex_c_win is not None else None,
                            "seconds": ex_res["seconds"],
                        }
                        if ex_res["control_probability"] is not None:
                            ef = ex_res["probability"] if winning_polarity == "fwd" else ex_res["control_probability"]
                            er = ex_res["control_probability"] if winning_polarity == "fwd" else ex_res["probability"]
                            ex_entry["window_stats_autofocus"] = vr.window_polarity_stats(
                                ef, er, prim_px, polarity=winning_polarity
                            )
                        prim_nat_stack.append(ex_p_win)
                        prim_full_stack.append(ex_res["probability"])
                        if ex_c_win is not None:
                            ctrl_nat_stack.append(ex_c_win)
                            ctrl_full_stack.append(ex_res["control_probability"])
                        if save_upright_maps:
                            ex_up_p = _crop_upright_window(
                                ex_res["probability_upright"], pad_value=0.0, flip_h=af_flip_h
                            )
                            ex_up_c = (
                                _crop_upright_window(
                                    ex_res["control_probability_upright"], pad_value=0.0, flip_h=af_flip_h
                                )
                                if ex_res.get("control_probability_upright") is not None
                                else None
                            )
                            ex_up_p_fn = f"{label}_autofocus_{pol_label}_{ex_slug}{af_tta_tag}_upright_raw.tif"
                            ex_up_c_fn = f"{label}_autofocus_{ctrl_label}_{ex_slug}{af_tta_tag}_upright_raw.tif"
                            ex_up_p_out = OUT / "maps" / "autofocus" / ex_up_p_fn
                            ex_up_c_out = OUT / "maps" / "autofocus" / ex_up_c_fn
                            tifffile.imwrite(
                                ex_up_p_out,
                                (np.clip(ex_up_p, 0.0, 1.0) * 255.0).astype(np.uint8),
                                compression="zlib",
                            )
                            if ex_up_c is not None:
                                tifffile.imwrite(
                                    ex_up_c_out,
                                    (np.clip(ex_up_c, 0.0, 1.0) * 255.0).astype(np.uint8),
                                    compression="zlib",
                                )
                            ex_entry["upright_primary_map_path"] = f"maps/autofocus/{ex_up_p_fn}"
                            ex_entry["upright_primary_map_sha256"] = vr.sha256_file(ex_up_p_out)
                            ex_entry["upright_control_map_path"] = (
                                f"maps/autofocus/{ex_up_c_fn}" if ex_up_c is not None else None
                            )
                            ex_entry["upright_control_map_sha256"] = (
                                vr.sha256_file(ex_up_c_out) if ex_up_c is not None else None
                            )
                            prim_up_stack.append(ex_up_p)
                            if ex_up_c is not None:
                                ctrl_up_stack.append(ex_up_c)
                        multi_meta[ex_lbl] = ex_entry
                        model_labels_all.append(ex_lbl)
                        del ex_res

                    fused_p_win, eff_fuse = vr.fuse_probability_maps(prim_nat_stack, method=fusion_method)
                    fused_c_win = (
                        vr.fuse_probability_maps(ctrl_nat_stack, method=fusion_method)[0]
                        if len(ctrl_nat_stack) == len(prim_nat_stack)
                        else None
                    )
                    fused_p_full, _ = vr.fuse_probability_maps(prim_full_stack, method=fusion_method)
                    fused_c_full = (
                        vr.fuse_probability_maps(ctrl_full_stack, method=fusion_method)[0]
                        if len(ctrl_full_stack) == len(prim_full_stack)
                        else None
                    )
                    ct_prob_for_diag = fused_p_win
                    fused_slug = f"fused-{eff_fuse}"
                    f_p_fn = f"{label}_autofocus_{pol_label}_{fused_slug}{af_tta_tag}_raw.tif"
                    f_c_fn = f"{label}_autofocus_{ctrl_label}_{fused_slug}{af_tta_tag}_raw.tif"
                    f_p_out = OUT / "maps" / "autofocus" / f_p_fn
                    f_c_out = OUT / "maps" / "autofocus" / f_c_fn
                    tifffile.imwrite(
                        f_p_out, (np.clip(fused_p_win, 0.0, 1.0) * 255.0).astype(np.uint8), compression="zlib"
                    )
                    if fused_c_win is not None:
                        tifffile.imwrite(
                            f_c_out, (np.clip(fused_c_win, 0.0, 1.0) * 255.0).astype(np.uint8), compression="zlib"
                        )
                    if fused_c_full is not None:
                        ff = fused_p_full if winning_polarity == "fwd" else fused_c_full
                        fr = fused_c_full if winning_polarity == "fwd" else fused_p_full
                        fused_stats = vr.window_polarity_stats(ff, fr, prim_px, polarity=winning_polarity)
                    else:
                        fused_stats = vr.window_probability_stats(fused_p_full, prim_px)

                    fused_meta: dict[str, Any] = {
                        "method": eff_fuse,
                        "models": model_labels_all,
                        "model": f"{fused_slug}({'+'.join(model_labels_all)})",
                        "primary_map_path": f"maps/autofocus/{f_p_fn}",
                        "primary_map_sha256": vr.sha256_file(f_p_out),
                        "control_map_path": f"maps/autofocus/{f_c_fn}" if fused_c_win is not None else None,
                        "control_map_sha256": vr.sha256_file(f_c_out) if fused_c_win is not None else None,
                        "window_stats_fused": fused_stats,
                    }
                    if save_upright_maps and len(prim_up_stack) == len(prim_nat_stack):
                        fused_up_p, _ = vr.fuse_probability_maps(prim_up_stack, method=fusion_method)
                        fused_up_c = (
                            vr.fuse_probability_maps(ctrl_up_stack, method=fusion_method)[0]
                            if len(ctrl_up_stack) == len(prim_up_stack)
                            else None
                        )
                        f_up_p_fn = f"{label}_autofocus_{pol_label}_{fused_slug}{af_tta_tag}_upright_raw.tif"
                        f_up_c_fn = f"{label}_autofocus_{ctrl_label}_{fused_slug}{af_tta_tag}_upright_raw.tif"
                        f_up_p_out = OUT / "maps" / "autofocus" / f_up_p_fn
                        f_up_c_out = OUT / "maps" / "autofocus" / f_up_c_fn
                        tifffile.imwrite(
                            f_up_p_out,
                            (np.clip(fused_up_p, 0.0, 1.0) * 255.0).astype(np.uint8),
                            compression="zlib",
                        )
                        if fused_up_c is not None:
                            tifffile.imwrite(
                                f_up_c_out,
                                (np.clip(fused_up_c, 0.0, 1.0) * 255.0).astype(np.uint8),
                                compression="zlib",
                            )
                        fused_meta.update(
                            {
                                "upright_primary_map_path": f"maps/autofocus/{f_up_p_fn}",
                                "upright_primary_map_sha256": vr.sha256_file(f_up_p_out),
                                "upright_control_map_path": (
                                    f"maps/autofocus/{f_up_c_fn}" if fused_up_c is not None else None
                                ),
                                "upright_control_map_sha256": (
                                    vr.sha256_file(f_up_c_out) if fused_up_c is not None else None
                                ),
                                "upright_angle_deg": round(upright_angle_deg, 4),
                                "upright_convention": upright_convention,
                                "upright_recto_handed": upright_recto_handed,
                                "upright_flip_h": af_flip_h,
                                "upright_handedness_det": handed_by_pol[winning_polarity]["handedness_det"],
                                "upright_window_px": int(win_up_px),
                                "upright_valid_fraction": autofocus_meta.get("upright_valid_fraction"),
                                "upright_zero_wedge_px": autofocus_meta.get("upright_zero_wedge_px"),
                            }
                        )
                    autofocus_meta["multi_checkpoint"] = multi_meta
                    autofocus_meta["fused"] = fused_meta

                af_windows_meta[label] = autofocus_meta
                note(
                    stage="autofocus",
                    window=label,
                    polarity=winning_polarity,
                    mode=af_res["mode"],
                    z_interp=af_res["z_interp"],
                    independent_control=bool(af_res["independent_control"]),
                    tta_views=int(af_res["tta_views"]),
                    guard_passed=bool(af_res["guard"].get("guard_passed")),
                    shift_range=[af_res["guard"].get("shift_min_voxels"), af_res["guard"].get("shift_max_voxels")],
                    share_prim_50=af_stats.get(f"share_{winning_polarity}@0.50") if isinstance(af_stats, dict) else None,
                    ratio_50=af_stats.get("ratio@0.50") if isinstance(af_stats, dict) else None,
                    fused_method=(autofocus_meta.get("fused") or {}).get("method"),
                    seconds=af_res["seconds"],
                )
                del af_res

            # 5-line physical CT micro-topography diagnostic in RAM (detector-free check)
            wr0 = row - r0
            wc0 = col - c0
            wr1 = min(crop.shape[1], wr0 + window_px)
            wc1 = min(crop.shape[2], wc0 + window_px)
            ct_win = crop[:, wr0:wr1, wc0:wc1]
            good_win = good[row : row + (wr1 - wr0), col : col + (wc1 - wc0)]
            if ct_prob_for_diag is None:
                pol_map = maps["forward" if winning_polarity == "fwd" else "reversed"]
                ct_prob_for_diag = pol_map[row : row + (wr1 - wr0), col : col + (wc1 - wc0)]
            else:
                ct_prob_for_diag = ct_prob_for_diag[: wr1 - wr0, : wc1 - wc0]
            ct_micro = vr.compute_ct_microtopography_diagnostic(ct_win, good_win, ct_prob_for_diag, offsets=offsets)
            if autofocus_meta is not None:
                autofocus_meta["ct_microtopography"] = ct_micro

            if verdict.get("pass"):
                passing_window_shifts.append((float(opt_info.get("best_share") or 0.0), best_shift, winning_polarity))

            pol_verif = vr.verify_candidate_polarity(winning_polarity, consistency)
            g1_result: dict[str, Any] = {
                "label": label,
                "mesh": name,
                "scroll": p["scroll"],
                "primary_model": primary_label,
                "primary_model_sha256": primary_model.get("sha256"),
                "tta_mode": tta_mode,
                "z_interp": z_interp_req,
                "upright_alignment": upright_meta,
                "row": row,
                "col": col,
                "ranked_at_margin": margin,
                "polarity": winning_polarity,
                "dual_polarity": dual_active,
                "polarity_verification": pol_verif,
                "difference": diff_rank,
                "signed_difference": float(w["difference"]),
                "share_fwd": w["share_fwd"],
                "share_rev": w["share_rev"],
                "region": [r0, r1, c0, c1],
                "normal_sign": sign,
                "shifts": shifts,
                "best_shift": best_shift,
                "optimal_shift": opt_info,
                "interior_px": {str(m): int(px.sum()) for m, px in pixels.items()},
                "sweep": rows,
                "gate1": g1_evals,
                "window_stats_shift0": stats_shift0,
                "window_stats_best_shift": stats_best,
                "ct_microtopography": ct_micro,
                "seconds": round(time.perf_counter() - g_tick, 1),
            }
            if opt_map_meta is not None:
                g1_result["optimal_shift_map"] = opt_map_meta
            if autofocus_meta is not None:
                g1_result["autofocus"] = autofocus_meta
            (OUT / "gate1" / f"{label}.json").write_text(json.dumps(g1_result, indent=1), encoding="utf-8")
            note(
                stage="gate1",
                window=label,
                margin=margin,
                polarity=winning_polarity,
                best_shift=best_shift,
                verdict=verdict,
                ct_roughness_d=ct_micro.get("roughness_d"),
                ct_air_gap_sigma=ct_micro.get("air_gap_closure_sigma"),
            )
            if not verdict.get("pass"):
                del crop, crop_rs, crop_dst, rot_crop, run_crop_dst, run_region_dst, best_by_pol, shift0_probs
                continue

            px = pixels[margin]
            g2_checks = _eval_gate2_models(
                run_crop_dst,
                dst_sweep_offsets,
                0,
                run_region_dst,
                region,
                px,
                gate2_models,
                dual_active=dual_active,
                winning_polarity=winning_polarity,
                workers=workers,
                pixel_um=pixel_um,
                dst_um=dst_um,
                crop_is_id=crop_is_id,
                device=device,
                batch=args.batch,
                tta=screen_tta,
                upright_angle_deg=upright_angle_deg,
                upright_order=upright_order,
                upright_flip_h_by_dir=flip_by_dir,
                z_interp=stage1_z_interp,
                pre_rotated_orig_shape=crop_back_shape,
                pre_rotated_orig_mask=crop_back_mask,
            )
            primary_g2 = g2_checks[primary_gate2_name]
            g2_result: dict[str, Any] = {
                "label": label,
                "mesh": name,
                "scroll": p["scroll"],
                "primary_model": primary_label,
                "primary_model_sha256": primary_model.get("sha256"),
                "gate2_model": primary_gate2_name,
                "gate2_models": list(gate2_models.keys()),
                "row": row,
                "col": col,
                "margin": margin,
                "interior_px": int(px.sum()),
                "dual_polarity": dual_active,
                "polarity_verification": pol_verif,
                "best_shift": best_shift,
                "polarity": primary_g2["polarity"],
                "share_fwd": primary_g2["share_fwd"],
                "share_rev": primary_g2["share_rev"],
                "ratio": primary_g2["ratio"],
                "pass": primary_g2["pass"],
                "crosschecks": g2_checks,
            }
            for extra_k in ("primary_share", "control_share", "fwd", "rev"):
                if extra_k in primary_g2:
                    g2_result[extra_k] = primary_g2[extra_k]

            if opts["gate2_at_best_shift"] and abs(float(best_shift)) > 1e-6:
                g2_result["gate2_at_best_shift"] = _eval_gate2_models(
                    run_crop_dst,
                    dst_sweep_offsets,
                    best_shift,
                    run_region_dst,
                    region,
                    px,
                    gate2_models,
                    dual_active=dual_active,
                    winning_polarity=winning_polarity,
                    workers=workers,
                    pixel_um=pixel_um,
                    dst_um=dst_um,
                    crop_is_id=crop_is_id,
                    device=device,
                    batch=args.batch,
                    tta=screen_tta,
                    upright_angle_deg=upright_angle_deg,
                    upright_order=upright_order,
                    upright_flip_h_by_dir=flip_by_dir,
                    z_interp=stage1_z_interp,
                    pre_rotated_orig_shape=crop_back_shape,
                    pre_rotated_orig_mask=crop_back_mask,
                )

            (OUT / "gate2" / f"{label}.json").write_text(json.dumps(g2_result, indent=1), encoding="utf-8")
            note(
                stage="gate2",
                window=label,
                gate2_model=primary_gate2_name,
                pass_flag=g2_result["pass"],
                ratio=g2_result["ratio"],
                crosschecks={k: {"ratio": v["ratio"], "pass": v["pass"]} for k, v in g2_checks.items()},
            )
            del crop, crop_rs, crop_dst, rot_crop, run_crop_dst, run_region_dst, best_by_pol, shift0_probs

        if opt_windows_meta:
            entry["optimal_shift_windows"] = opt_windows_meta
        if af_windows_meta:
            entry["autofocus_windows"] = af_windows_meta

        # Optional whole-patch optimal-shift render for patches passing Gate 1 at shift != 0
        if opts["render_patch_optimal_shift"] == "pass" and passing_window_shifts:
            passing_window_shifts.sort(key=lambda item: (-item[0], abs(float(item[1]))))
            _, patch_best_shift, patch_pol = passing_window_shifts[0]
            if abs(float(patch_best_shift)) > 1e-6:
                patch_rs = vr.resample_surface_stack(
                    stack,
                    src_um=pixel_um,
                    dst_um=dst_um,
                    masks={"villa": villa},
                    offsets=offsets,
                    out_offsets=dst_sweep_offsets,
                    resample_depth=True,
                    z_interp=stage1_z_interp,
                )
                sub_patch = vr.slice_stack_at_shift(
                    patch_rs["stack"],
                    dst_sweep_offsets,
                    patch_best_shift,
                    model_depth=primary_depth,
                    z_interp=stage1_z_interp,
                )
                patch_villa_dst = patch_rs["masks"]["villa"]
                if abs(upright_angle_deg) > 1e-6:
                    rot_patch = vr.rotate_stack_upright(
                        sub_patch, upright_angle_deg, masks={"villa": patch_villa_dst}, order=upright_order
                    )
                    run_sub_patch = rot_patch["stack"]
                    run_patch_mask = rot_patch["masks"]["villa"]
                    patch_back_shape: tuple[int, int] | None = (
                        int(patch_villa_dst.shape[0]),
                        int(patch_villa_dst.shape[1]),
                    )
                    patch_back_mask: np.ndarray | None = patch_villa_dst
                else:
                    rot_patch = None
                    run_sub_patch = sub_patch
                    run_patch_mask = patch_villa_dst
                    patch_back_shape = None
                    patch_back_mask = None
                shift_tag = vr.format_shift_tag(patch_best_shift)
                patch_tta: bool | str = tta_mode if tta_mode != "off" else False
                patch_tta_tag = f"_tta-{tta_mode}" if tta_mode != "off" else ""
                opt_patch_paths: dict[str, str] = {}
                opt_patch_sha: dict[str, str] = {}
                opt_patch_maps: dict[str, np.ndarray] = {}
                for direction, label in (("forward", "forward"), ("reverse", "reversed")):
                    res = _read_at_scale(
                        run_sub_patch,
                        run_patch_mask,
                        villa,
                        primary_model,
                        direction,
                        workers,
                        src_um=pixel_um,
                        dst_um=dst_um,
                        is_identity=bool(patch_rs["meta"]["is_identity"]),
                        device=device,
                        batch=args.batch,
                        tta=patch_tta,
                        upright_angle_deg=upright_angle_deg,
                        upright_order=upright_order,
                        upright_flip_h=flip_by_dir[direction],
                        pre_rotated_orig_shape=patch_back_shape,
                        pre_rotated_orig_mask=patch_back_mask,
                    )
                    opt_patch_maps[label] = res["probability"]
                    fname = f"{name}_shift{shift_tag}_{label}_{primary_slug}{patch_tta_tag}_raw.tif"
                    out_tif = OUT / "maps" / fname
                    tifffile.imwrite(out_tif, res["uint8"], compression="zlib")
                    opt_patch_paths[label] = f"maps/{fname}"
                    opt_patch_sha[label] = vr.sha256_file(out_tif)
                ct_sub = vr.slice_stack_at_shift(
                    stack, offsets, patch_best_shift, model_depth=1, z_interp=stage1_z_interp
                )[0]
                small_opt = [ct_sub[::4, ::4]] + [
                    (np.clip(opt_patch_maps[k], 0, 1)[::4, ::4] * 255).astype(np.uint8)
                    for k in ("forward", "reversed")
                ]
                gap_opt = np.full((small_opt[0].shape[0], 8), 255, dtype=np.uint8)
                q4_opt = f"{name}_shift{shift_tag}{patch_tta_tag}_q4.png"
                Image.fromarray(np.concatenate([small_opt[0], gap_opt, small_opt[1], gap_opt, small_opt[2]], axis=1)).save(
                    OUT / "maps" / q4_opt
                )
                entry["optimal_shift_patch_map"] = {
                    "best_shift": patch_best_shift,
                    "shift_tag": shift_tag,
                    "polarity": patch_pol,
                    "model": primary_label,
                    "tta_mode": tta_mode,
                    "tta_views": tta_views,
                    "map_paths": opt_patch_paths,
                    "map_sha256": opt_patch_sha,
                    "q4_preview": f"maps/{q4_opt}",
                }
                del patch_rs, sub_patch, rot_patch, run_sub_patch, run_patch_mask, opt_patch_maps

        entry["seconds"] = round(time.perf_counter() - tick, 1)
        results[name] = entry
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
        del stack, maps, screen_rs, screen_stack_dst, screen_villa_dst, villa, surface, inners
        gc.collect()

    gates_summary = _write_gates_summary(OUT)
    (OUT / "DONE").write_text("done", encoding="utf-8")
    note(
        stage="done",
        patches=len(results),
        gate1_pass=gates_summary["gate1_pass"],
        gate2_pass=gates_summary["gate2_pass"],
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        OUT.mkdir(parents=True, exist_ok=True)
        status["error"] = repr(error)
        status["traceback"] = traceback.format_exc()[-6000:]
        note(stage="failed")
        raise
