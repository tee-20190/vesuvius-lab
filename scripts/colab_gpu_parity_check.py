"""Lean 5-minute Real-GPU Parity Suite (Colab L4/Blackwell + CPU ``--dry-run``).

Zero labels required. Runs two strict parity checks on a real synchrotron CT crop:

1. **CT Trilinear Sampling Parity (`device="cuda"` vs `device="cpu"`):**
   Samples a curved, non-axis-aligned 24-layer patch on a real prize CT volume (default
   ``PHerc0846A`` `20250728152254`) through both `ct_sampling.sample_layers(..., device="cpu")`
   and `device="cuda"` with `with_support=True`, verifying `max_abs_diff <= 1`,
   `mismatches_per_million`, zero systematic truncation bias (`|mean_signed_diff| <= 0.005`),
   and bit-exact support-mask parity.

2. **Model Port Parity (Pinned Upstream Code vs `vesuvius_lab.diverse_models`):**
   Fetches the pinned upstream Python source files directly from the exact pinned Hugging Face
   revisions in `configs/models/diverse_ensemble_v1.json` —
   - ``hecate_9_6um`` (`scrollprize/hecate@9cb86e500e944b11a06a7020403cde5dffb5bcb2`)
   - ``ink_8um_v8in`` (`YoussefMoNader/ink-8um-v8in@d89166b41a3f5fad7749b3d7c0fdd1bd3695d844`)
   - ``studio_softloss_20261023`` (`paranke/vesuvius-studio-multiscroll-cpt-20261023@eb704f3d88ad98b0d6b66eaf4f86a8a30bd0b162`)
   — and compares BOTH exact fp32 tile-forward activations AND end-to-end sliding-window output
   maps against our `diverse_models.py` ports on the EXACT same real CT crop and verified SHA-256
   checkpoints.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import tempfile
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

try:
    import colab_blackwell_baseline as baseline

    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import deep_verify, diverse_models, hunt_state, storage
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_gpu_parity_check.py` from the repo root after "
        "`pip install --no-deps -e .`\n"
        f"({exc})"
    ) from exc

S3_OPTIONS = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}
DEFAULT_PARITY_MODELS = ("hecate_9_6um", "ink_8um_v8in", "studio_softloss_20261023")

# ------------------------------------------------------------------------------------------
# Pure-NumPy comparison & curved-patch helpers (100% CPU unit-testable, zero PyTorch)
# ------------------------------------------------------------------------------------------


def make_curved_ct_patch(
    shape_zyx: tuple[int, int, int],
    *,
    crop_px: int = 192,
    z_center: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth curved non-axis-aligned test patch inside ``shape_zyx``."""
    nz, ny, nx = (int(v) for v in shape_zyx)
    h = w = int(crop_px)
    zc = float(z_center if z_center is not None else nz // 2)
    zc = min(max(zc, 24.0), max(24.0, float(nz - 25)))
    yc = float(ny // 2) - 0.5 * h
    xc = float(nx // 2) - 0.5 * w
    yc = min(max(yc, 24.0), max(24.0, float(ny - h - 25)))
    xc = min(max(xc, 24.0), max(24.0, float(nx - w - 25)))

    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    x = xc + cc * 0.93 + 2.5 * np.sin(rr / 19.0) + 0.37
    y = yc + rr * 0.91 + 2.5 * np.cos(cc / 23.0) + 0.63
    z = zc + 3.5 * np.sin(cc / 31.0) * np.cos(rr / 29.0) + 0.04 * (rr - h / 2.0) + 0.19
    pts = np.stack([x, y, z], axis=0)

    dr = np.gradient(pts, axis=1)
    dc = np.gradient(pts, axis=2)
    n = np.cross(dc, dr, axis=0)
    norm = np.linalg.norm(n, axis=0, keepdims=True)
    n = n / np.where(norm > 1e-9, norm, 1.0)
    valid = np.ones((h, w), dtype=bool)
    return pts.astype(np.float32), n.astype(np.float32), valid


def compare_ct_cpu_cuda(
    stack_cpu: np.ndarray,
    sup_cpu: np.ndarray,
    stack_cuda: np.ndarray,
    sup_cuda: np.ndarray,
    *,
    max_mismatches_per_million: float = 100.0,
    max_abs_mean_signed_diff: float = 0.005,
) -> dict[str, Any]:
    """Compare CPU vs CUDA uint8 trilinear CT layer stacks and support masks."""
    a = np.asarray(stack_cpu, dtype=np.uint8)
    b = np.asarray(stack_cuda, dtype=np.uint8)
    sa = np.asarray(sup_cpu, dtype=bool)
    sb = np.asarray(sup_cuda, dtype=bool)
    if a.shape != b.shape or sa.shape != sb.shape or a.shape != sa.shape:
        raise ValueError(f"Shape mismatch: cpu={a.shape}/{sa.shape} cuda={b.shape}/{sb.shape}")

    support_exact = bool(np.array_equal(sa, sb))
    diff = b.astype(np.int16) - a.astype(np.int16)
    abs_diff = np.abs(diff)
    n_vox = int(a.size)
    n_mismatch = int((abs_diff > 0).sum())
    max_abs = int(abs_diff.max()) if n_vox else 0
    mismatches_per_m = float(n_mismatch * 1e6 / max(n_vox, 1))
    mean_signed = float(diff.mean()) if n_vox else 0.0
    passed = bool(
        support_exact
        and max_abs <= 1
        and mismatches_per_m <= float(max_mismatches_per_million)
        and abs(mean_signed) <= float(max_abs_mean_signed_diff)
    )
    return {
        "voxels": n_vox,
        "max_abs_diff": max_abs,
        "mismatch_voxels": n_mismatch,
        "mismatches_per_million": round(mismatches_per_m, 3),
        "mean_signed_diff": round(mean_signed, 6),
        "support_exact_match": support_exact,
        "measured_fraction": round(float(sa.mean()), 6) if n_vox else 0.0,
        "ct_parity_passed": passed,
    }


def compare_prob_maps(
    ref_prob: np.ndarray,
    port_prob: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    max_abs_tol: float = 2e-3,
    mean_abs_tol: float = 5e-4,
    min_corr: float = 0.999,
) -> dict[str, Any]:
    """Compare upstream reference probabilities vs our port output strictly over ``mask``."""
    r = np.asarray(ref_prob, dtype=np.float64)
    p = np.asarray(port_prob, dtype=np.float64)
    if r.shape != p.shape:
        raise ValueError(f"Probability map shape mismatch: ref={r.shape} vs port={p.shape}")
    m = np.ones(r.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if m.shape != r.shape:
        raise ValueError(f"Mask shape {m.shape} != map shape {r.shape}")
    n = int(m.sum())
    if n == 0:
        return {
            "evaluated_px": 0,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "p99_abs_diff": None,
            "pearson_corr": None,
            "parity_passed": False,
        }
    rv = r[m]
    pv = p[m]
    if not (np.isfinite(rv).all() and np.isfinite(pv).all()):
        return {
            "evaluated_px": n,
            "max_abs_diff": float("inf"),
            "mean_abs_diff": float("inf"),
            "p99_abs_diff": float("inf"),
            "pearson_corr": None,
            "parity_passed": False,
        }
    ad = np.abs(pv - rv)
    max_ad = float(ad.max())
    mean_ad = float(ad.mean())
    p99_ad = float(np.percentile(ad, 99))
    rc = rv - rv.mean()
    pc = pv - pv.mean()
    nr, np_ = float(np.linalg.norm(rc)), float(np.linalg.norm(pc))
    if nr < 1e-12 and np_ < 1e-12:
        corr = 1.0 if max_ad <= max_abs_tol else 0.0
    elif nr < 1e-12 or np_ < 1e-12:
        corr = 0.0
    else:
        corr = float(np.dot(rc, pc) / (nr * np_))
    passed = bool(
        max_ad <= float(max_abs_tol)
        and mean_ad <= float(mean_abs_tol)
        and corr >= float(min_corr)
    )
    return {
        "evaluated_px": n,
        "max_abs_diff": round(max_ad, 6),
        "mean_abs_diff": round(mean_ad, 6),
        "p99_abs_diff": round(p99_ad, 6),
        "pearson_corr": round(corr, 6),
        "ref_mean": round(float(rv.mean()), 6),
        "port_mean": round(float(pv.mean()), 6),
        "parity_passed": passed,
    }


def _load_py_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scroll", default="PHerc0846A", help="Real CT scroll for label-free parity crop")
    p.add_argument("--track", choices=("first_letters", "grand_prize"), default="first_letters")
    p.add_argument("--crop-px", type=int, default=192, help="Square crop size in pixels (default 192)")
    p.add_argument("--z-center", type=int, default=4350, help="Native Z center for real CT crop")
    p.add_argument("--models", default=",".join(DEFAULT_PARITY_MODELS))
    p.add_argument("--diverse-registry", type=Path, default=Path("configs/models/diverse_ensemble_v1.json"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--upstream-dir", type=Path, default=Path("/content/upstream_parity"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--prefetch-workers", type=int, default=8)
    p.add_argument("--min-free-gb", type=float, default=15.0)
    p.add_argument("--synthetic", action="store_true", help="Use offline synthetic CT volume instead of S3")
    p.add_argument("--dry-run", action="store_true", help="Validate plan locally with zero PyTorch or S3")
    p.add_argument("--zip", action="store_true")
    return p.parse_args(argv)


def build_parity_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate scroll target, pinned upstream revisions, and tolerances (zero PyTorch/S3)."""
    if int(args.crop_px) < 128:
        raise ValueError("--crop-px must be >= 128 to fit 128x128 Studio tiles")
    target = deep_verify.resolve_prize_scroll_target(args.scroll, track=args.track)
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    models = [m.strip() for m in str(args.models).split(",") if m.strip()]
    if not models:
        raise ValueError("--models must specify at least one model")

    upstream_pins: dict[str, dict[str, Any]] = {}
    for m in models:
        if m not in DEFAULT_PARITY_MODELS:
            raise ValueError(f"Unsupported parity model {m!r}; choose from {DEFAULT_PARITY_MODELS}")
        spec = diverse_models.get_model_spec(div_reg, m, allow_optional_verifiers=True)
        upstream_pins[m] = {
            "hf_repo": spec["hf_repo"],
            "revision": spec["revision"],
            "filename": spec["filename"],
            "sha256": spec["sha256"],
        }

    return {
        "mode": "gpu_parity_check_dry_run" if args.dry_run else "gpu_parity_check",
        "zero_labels_used": True,
        "target": target,
        "synthetic_ct": bool(args.synthetic),
        "crop_px": int(args.crop_px),
        "z_center": int(args.z_center),
        "models": models,
        "upstream_pins": upstream_pins,
        "tolerances": {
            "ct_max_abs_diff": 1,
            "ct_max_mismatches_per_million": 100.0,
            "ct_max_abs_mean_signed_diff": 0.005,
            "tile_forward_fp32_max_abs_diff": 1e-3,
            "tile_forward_fp32_min_corr": 0.9999,
            "sliding_window_fp32_max_abs_diff": 2e-3,
            "sliding_window_fp32_mean_abs_diff": 5e-4,
            "sliding_window_fp32_min_corr": 0.999,
        },
    }


def _verify_hecate_parity(
    spec: dict[str, Any],
    ckpt_path: Path,
    stack_24: np.ndarray,
    valid_2d: np.ndarray,
    upstream_dir: Path,
    device: Any,
) -> dict[str, Any]:
    import torch
    from huggingface_hub import hf_hub_download

    up_file = Path(
        hf_hub_download(
            repo_id=spec["hf_repo"],
            filename="hecate.py",
            revision=spec["revision"],
            cache_dir=str(upstream_dir / "hecate"),
        )
    )
    up_mod = _load_py_module("_upstream_hecate", up_file)
    up_model = up_mod.load_model(str(ckpt_path), device=device)
    port_model = diverse_models.load_hecate(ckpt_path, device=device)

    # 1. Exact fp32 tile-forward activation parity on 4 real 16x64x64 CT tiles
    sub16 = diverse_models.select_central_layers(stack_24, 16, reverse=False)
    tiles_np = np.stack(
        [sub16[:, y : y + 64, x : x + 64] for y in (0, 64) for x in (0, 64)], axis=0
    ).astype(np.float32) / 255.0
    tiles_t = torch.from_numpy(tiles_np[:, None, ...]).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        up_tile = torch.sigmoid(up_model(tiles_t).float()).cpu().numpy()[:, 0]
        port_tile = torch.sigmoid(port_model(tiles_t).float()).cpu().numpy()[:, 0]
    tile_res = compare_prob_maps(
        up_tile, port_tile, max_abs_tol=1e-3, mean_abs_tol=2e-4, min_corr=0.9999
    )

    # 2. Full sliding-window parity on native 9.6 um spacing (fp32)
    # Upstream scrollprize/hecate@9cb86e50/hecate.py:predict writes into a writable (H, W) uint8 ndarray
    sub16_u8 = np.ascontiguousarray(sub16, dtype=np.uint8)
    up_out = np.zeros(sub16_u8.shape[1:], dtype=np.uint8)
    up_mod.predict(
        up_model, sub16_u8, up_out, reverse=False, stride=32, batch_size=16, precision="fp32"
    )
    up_prob = up_out.astype(np.float32) / 255.0
    port_prob, port_cov = diverse_models.predict_hecate(
        port_model,
        sub16_u8,
        src_spacing_um=9.6,
        valid_mask=valid_2d,
        reverse=False,
        stride=32,
        batch_size=16,
        precision="fp32",
    )
    # Upstream hecate.predict quantizes probabilities to uint8 (step 1/255 ≈ 0.00392)
    win_res = compare_prob_maps(
        up_prob, port_prob, mask=port_cov, max_abs_tol=0.01, mean_abs_tol=0.004, min_corr=0.999
    )
    del up_model, port_model
    torch.cuda.empty_cache()
    return {
        "upstream_source": f"{spec['hf_repo']}@{spec['revision']}:hecate.py",
        "tile_forward_fp32": tile_res,
        "sliding_window_fp32": win_res,
        "parity_passed": bool(tile_res["parity_passed"] and win_res["parity_passed"]),
    }


def _verify_v8in_parity(
    spec: dict[str, Any],
    ckpt_path: Path,
    stack_24: np.ndarray,
    valid_2d: np.ndarray,
    upstream_dir: Path,
    device: Any,
) -> dict[str, Any]:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    snap_dir = Path(
        snapshot_download(
            repo_id=spec["hf_repo"],
            revision=spec["revision"],
            allow_patterns=["config.json", "ink8um/*.py"],
            cache_dir=str(upstream_dir / "v8in"),
        )
    )
    pkg_dir = snap_dir / "ink8um"
    pkg_spec = importlib.util.spec_from_file_location(
        "_upstream_ink8um", pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)]
    )
    assert pkg_spec is not None and pkg_spec.loader is not None
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    sys.modules["_upstream_ink8um"] = pkg_mod
    pkg_spec.loader.exec_module(pkg_mod)
    up_modeling = _load_py_module("_upstream_ink8um.modeling", pkg_dir / "modeling.py")
    up_inference = _load_py_module("_upstream_ink8um.inference", pkg_dir / "inference.py")

    cfg = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    up_model = up_modeling.InkDetector(**{k: v for k, v in cfg.items() if k != "architectures"}).to(device)
    up_model.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
    up_model.eval()
    port_model = diverse_models.load_v8in(ckpt_path, device=device)

    # 1. Exact fp32 tile-forward activation parity on 4 real 24x64x64 CT tiles
    # Upstream ink8um/inference.py:read_stack clips CT to [0, clip_max=200] before predict_stack.
    clip_max = int(cfg.get("clip_max", 200))
    sub24 = np.clip(stack_24, 0, clip_max).astype(np.uint8)
    tiles_np = np.stack(
        [sub24[:, y : y + 64, x : x + 64] for y in (0, 64) for x in (0, 64)], axis=0
    ).astype(np.float32) / 255.0
    tiles_t = torch.from_numpy(tiles_np).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        up_tile = torch.sigmoid(up_model(tiles_t).float()).cpu().numpy()[:, 0]
        port_tile = torch.sigmoid(port_model(tiles_t).float()).cpu().numpy()[:, 0]
    tile_res = compare_prob_maps(
        up_tile, port_tile, max_abs_tol=1e-3, mean_abs_tol=2e-4, min_corr=0.9999
    )

    # 2. Full sliding-window parity (upstream predict_stack expects clipped HxWx24 uint8 & count norm!)
    up_stack_hwd = np.ascontiguousarray(np.moveaxis(sub24, 0, -1), dtype=np.uint8)
    up_prob = up_inference.predict_stack(
        up_model, up_stack_hwd, reverse=False, stride=32, batch_size=16, num_workers=0
    )
    port_prob_cnt, port_cov = diverse_models.predict_v8in(
        port_model,
        stack_24,
        valid_mask=valid_2d,
        reverse=False,
        stride=32,
        batch_size=16,
        blend_norm="count",
    )
    win_res = compare_prob_maps(
        up_prob, port_prob_cnt, mask=port_cov, max_abs_tol=5e-3, mean_abs_tol=1e-3, min_corr=0.999
    )
    del up_model, port_model
    torch.cuda.empty_cache()
    return {
        "upstream_source": f"{spec['hf_repo']}@{spec['revision']}:ink8um/{{modeling,inference}}.py",
        "tile_forward_fp32": tile_res,
        "sliding_window_count_norm": win_res,
        "parity_passed": bool(tile_res["parity_passed"] and win_res["parity_passed"]),
    }


def _verify_studio_parity(
    spec: dict[str, Any],
    ckpt_path: Path,
    stack_24: np.ndarray,
    valid_2d: np.ndarray,
    upstream_dir: Path,
    device: Any,
) -> dict[str, Any]:
    import torch
    from huggingface_hub import hf_hub_download

    model_py = Path(
        hf_hub_download(
            repo_id=spec["hf_repo"],
            filename="model.py",
            revision=spec["revision"],
            cache_dir=str(upstream_dir / "studio"),
        )
    )
    infer_py = Path(
        hf_hub_download(
            repo_id=spec["hf_repo"],
            filename="inference.py",
            revision=spec["revision"],
            cache_dir=str(upstream_dir / "studio"),
        )
    )
    # Upstream inference.py does `from model import ...`; bind `model` cleanly in sys.modules during load
    prev_model_mod = sys.modules.get("model")
    try:
        up_model_mod = _load_py_module("model", model_py)
        _ = up_model_mod
        up_infer_mod = _load_py_module("_upstream_studio_infer", infer_py)
    finally:
        if prev_model_mod is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = prev_model_mod

    up_model = up_infer_mod.load_model(str(ckpt_path), device)
    port_model = diverse_models.load_studio_softloss(ckpt_path, device=device)

    # 1. Exact fp32 tile-forward activation parity on 2 real 16x128x128 CT tiles
    sub16 = diverse_models.select_central_layers(stack_24, 16, reverse=False)
    clipped = np.clip(sub16, 0, 200).astype(np.float32) / 255.0
    h, w = clipped.shape[1:]
    y1, x1 = max(0, h - 128), max(0, w - 128)
    tiles_np = np.stack([clipped[:, 0:128, 0:128], clipped[:, y1 : y1 + 128, x1 : x1 + 128]], axis=0)
    tiles_t = torch.from_numpy(tiles_np[:, None, ...]).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        up_tile = torch.sigmoid(up_model(tiles_t).float()).cpu().numpy()[:, 0]
        port_tile = torch.sigmoid(port_model(tiles_t).float()).cpu().numpy()[:, 0]
    tile_res = compare_prob_maps(
        up_tile, port_tile, max_abs_tol=1e-3, mean_abs_tol=2e-4, min_corr=0.9999
    )

    # 2. Full sliding-window parity (fp32, hann blend, stride=48)
    # Upstream inference.py:predict writes & returns a float32 .npy memmap (NOT a uint8 PNG!)
    sub16_u8 = np.ascontiguousarray(sub16, dtype=np.uint8)
    with tempfile.TemporaryDirectory(prefix="studio_par_") as tmpd:
        out_path = Path(tmpd) / "up_studio.npy"
        up_mem = up_infer_mod.predict(
            up_model,
            sub16_u8,
            str(out_path),
            device=str(device),
            batch_size=4,
            amp="fp32",
            stride=48,
            blend="hann",
        )
        up_prob = np.array(up_mem, dtype=np.float32, copy=True)
        del up_mem
    port_prob, port_cov = diverse_models.predict_studio_softloss(
        port_model,
        sub16_u8,
        valid_mask=valid_2d,
        reverse=False,
        stride=48,
        batch_size=4,
        precision="fp32",
    )
    win_res = compare_prob_maps(
        up_prob, port_prob, mask=port_cov, max_abs_tol=2e-3, mean_abs_tol=5e-4, min_corr=0.999
    )
    del up_model, port_model
    torch.cuda.empty_cache()
    return {
        "upstream_source": f"{spec['hf_repo']}@{spec['revision']}:{{model,inference}}.py",
        "tile_forward_fp32": tile_res,
        "sliding_window_fp32": win_res,
        "parity_passed": bool(tile_res["parity_passed"] and win_res["parity_passed"]),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_parity_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    baseline.check_workstation_guard()
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Real-GPU parity check requires a CUDA GPU.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    target = plan["target"]
    run_id = baseline.validate_run_id(
        args.run_id or f"gpu-parity-{target['sample_id']}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )
    out_root = args.out_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    upstream_dir = args.upstream_dir.resolve()
    baseline.check_target_free_space_before_mkdir([out_root, ckpt_dir, upstream_dir], args.min_free_gb)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    upstream_dir.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()

    print(
        f"[parity] START on {live_gpu} | scroll={target['sample_id']} ({target['volume_id']}) | "
        f"crop={args.crop_px}x{args.crop_px}x24 | models={plan['models']}",
        flush=True,
    )

    # Part (a): Real-GPU CT sampling CPU vs CUDA parity
    if args.synthetic:
        rng = np.random.default_rng(2026)
        synth_arr = rng.integers(30, 210, size=(128, 256, 256), dtype=np.uint8)
        spec_arr = cs.ArraySpec(synth_arr.shape, (64, 64, 64))

        def _synth_fetch(idx: tuple[int, int, int]) -> bytes:
            z0, y0, x0 = idx[0] * 64, idx[1] * 64, idx[2] * 64
            return np.ascontiguousarray(synth_arr[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64]).tobytes()

        ct = cs.ChunkedVolume(spec_arr, _synth_fetch, max_cached_chunks=64)
        pts, nrm, valid_2d = make_curved_ct_patch(synth_arr.shape, crop_px=args.crop_px, z_center=64)
    else:
        ct = cs.open_s3_volume(
            f"{target['uri'].rstrip('/')}/0",
            S3_OPTIONS,
            cache_dir=args.ct_cache_dir.resolve() / target["sample_id"],
            max_cached_chunks=256,
            prefetch_workers=args.prefetch_workers,
        )
        pts, nrm, valid_2d = make_curved_ct_patch(
            ct.spec.shape, crop_px=args.crop_px, z_center=args.z_center
        )

    offsets_24 = tuple(i - 11.5 for i in range(24))
    t0 = time.perf_counter()
    stack_cpu, sup_cpu = cs.sample_layers(
        ct, pts, nrm, valid_2d, offsets_24, tile=128, with_support=True, device="cpu"
    )
    cpu_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    stack_cuda, sup_cuda = cs.sample_layers(
        ct, pts, nrm, valid_2d, offsets_24, tile=128, with_support=True, device=device
    )
    cuda_s = time.perf_counter() - t1
    ct_io_stats = ct.stats()
    ct.close()

    ct_parity = compare_ct_cpu_cuda(stack_cpu, sup_cpu, stack_cuda, sup_cuda)
    ct_parity["cpu_seconds"] = round(cpu_s, 3)
    ct_parity["cuda_seconds"] = round(cuda_s, 3)
    ct_parity["speedup_x"] = round(cpu_s / max(cuda_s, 1e-6), 2)
    print(
        f"[parity] CT CPU vs CUDA: max_abs={ct_parity['max_abs_diff']} | "
        f"mismatches/M={ct_parity['mismatches_per_million']} | "
        f"support_exact={ct_parity['support_exact_match']} | pass={ct_parity['ct_parity_passed']}",
        flush=True,
    )

    # Part (b): Pinned upstream code vs our diverse_models.py ports on the exact same real CT crop
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    valid_crop = valid_2d & sup_cpu.all(axis=0)
    stack_crop = stack_cpu.copy()
    stack_crop[:, ~valid_crop] = 0

    checkpoint_sha256s: dict[str, str] = {}
    model_parity: dict[str, Any] = {}
    verifiers = {
        "hecate_9_6um": (_verify_hecate_parity, "hecate"),
        "ink_8um_v8in": (_verify_v8in_parity, "v8in"),
        "studio_softloss_20261023": (_verify_studio_parity, "studio_softloss"),
    }
    for mname in plan["models"]:
        spec = diverse_models.get_model_spec(div_reg, mname, allow_optional_verifiers=True)
        fn, sub = verifiers[mname]
        ckpt_path = diverse_models.fetch_verified_checkpoint(spec, ckpt_dir / sub)
        checkpoint_sha256s[mname] = str(spec["sha256"])
        t_m = time.perf_counter()
        res = fn(spec, ckpt_path, stack_crop, valid_crop, upstream_dir, device)
        res["wall_seconds"] = round(time.perf_counter() - t_m, 2)
        model_parity[mname] = res
        print(
            f"[parity] {mname:26s} | tile_max={res['tile_forward_fp32']['max_abs_diff']} | "
            f"pass={res['parity_passed']} ({res['wall_seconds']}s)",
            flush=True,
        )

    verdict_passed = bool(
        ct_parity["ct_parity_passed"] and all(r["parity_passed"] for r in model_parity.values())
    )
    provenance = hunt_state.collect_run_provenance(checkpoint_sha256s=checkpoint_sha256s)
    summary = {
        "run_id": run_id,
        "mode": "real_gpu_parity_check",
        "git_commit_sha": provenance["git_commit_sha"],
        "git_dirty": provenance["git_dirty"],
        "checkpoint_sha256s": provenance["checkpoint_sha256s"],
        "verdict_passed": verdict_passed,
        "gpu": live_gpu,
        "wall_seconds": round(time.perf_counter() - t_wall, 1),
        "finished_utc": datetime.now(UTC).isoformat(),
        "target": target,
        "synthetic_ct": bool(args.synthetic),
        "crop_shape_zyx": list(stack_crop.shape),
        "ct_io_stats": ct_io_stats,
        "ct_parity": ct_parity,
        "model_parity": model_parity,
    }
    hunt_state.atomic_write_json(run_dir / "parity_summary.json", summary)
    print(f"\n[parity] COMPLETE | verdict_passed={verdict_passed} | {run_dir / 'parity_summary.json'}", flush=True)

    if args.zip:
        zpath = out_root / f"{run_id}_parity.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            zf.write(run_dir / "parity_summary.json", f"{run_id}/parity_summary.json")
        print(f"ZIP: {zpath}", flush=True)
    return 0 if verdict_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
