"""Sprint 3: Programmatic 3D unwrapping & blind letter hunting on PHerc1203 (20250820131727, 9.362 um).

Runs on Google Colab Pro+ Blackwell (96 GB VRAM), streaming directly from AWS Open Data
(``s3://vesuvius-challenge-open-data``, us-east-1, anonymous). Strictly enforces:
1. Prize-volume guard: ``PHerc1203 / 20250820131727`` (``9.362 um``) ONLY; hard-blocks the
   non-prize ``2.403 um`` rescan ``20260319130212``.
2. Pinned Sprint 2 verified checkpoints (``argus_v3_ik_clean``, ``argus_v3``, ``reader_v3``)
   with SHA-256 verification and parity-validated pure-PyTorch inference (``colab_blackwell_baseline``).
3. Valley-walled L1 Lasagna-phase 3D wrap tracking + distinct-wrap deduplication + L0 isometric
   flattening (1.0 voxel = 9.362 um) + inward-oriented smooth unit normals.
4. Both normal orientations (``forward`` = inward, ``reverse`` = outward) with multi-Z offset
   averaging (``z_offsets = -2,0,2``) PLUS true off-sheet negative controls (``off_sheet_plus``
   at ``d in [+4..+20]`` and ``off_sheet_minus`` at ``d in [-20..-4]``, strictly excluding ``d=0``).
5. Unlabeled blinded-review archive (``<run_id>_blinded_review.zip``) with cryptographically
   random opaque IDs so letter hunting runs strictly blind before unsealing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import secrets
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

try:
    from vesuvius_lab import benchmark, catalog, metrics, unwrap
    from vesuvius_lab import flat_inference as fi
    from vesuvius_lab.storage import sha256_file
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "vesuvius_lab is not importable. Run: pip install --no-deps -e .\n" f"({exc})"
    ) from exc

SAMPLE_ID = "PHerc1203"
VOLUME_ID = "20250820131727"
FORBIDDEN_RESCAN_ID = "20260319130212"
PIXEL_SIZE_UM = 9.362

CT_L0_URI = catalog.PRIZE_ELIGIBLE_OME_ZARR_URLS[(SAMPLE_ID, VOLUME_ID)]
LASAGNA_COS_URI = (
    "s3://vesuvius-challenge-open-data/PHerc1203/representations/predictions/lasagna/"
    "20250820131727-lasagna-20260419180421/PHerc1203_cos.ome.zarr/"
)
UMBILICUS_S3_PATH = (
    "vesuvius-challenge-open-data/PHerc1203/representations/umbilicus/"
    "20250820131727-umbilicus-20260924035533.json"
)
S3_OPTIONS = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}


def load_baseline_module() -> ModuleType:
    """Import ``scripts/colab_blackwell_baseline.py`` cleanly by file path."""
    runner_path = Path(__file__).resolve().parent / "colab_blackwell_baseline.py"
    spec = importlib.util.spec_from_file_location("colab_blackwell_baseline", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load baseline runner from {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_prize_clean_uris(uris: list[str]) -> None:
    """Hard guard: validate PHerc1203 prize eligibility and forbid any 2.403 um rescan URI."""
    catalog.validate_prize_volume(SAMPLE_ID, VOLUME_ID, track="first_letters")
    for uri in uris:
        if FORBIDDEN_RESCAN_ID in uri:
            raise RuntimeError(f"FORBIDDEN non-prize 2.403 um volume detected in URI: {uri}")
        if VOLUME_ID not in uri:
            raise RuntimeError(f"URI does not belong to eligible volume {VOLUME_ID}: {uri}")


def fetch_ct_slab_sparse_chunks(
    ct_array,
    *,
    z_lo: int,
    z_hi: int,
    y_min: int,
    y_max: int,
    x_min: int,
    x_max: int,
    touched_xy_chunks: set[tuple[int, int]],
    chunk_size: int = 128,
    max_workers: int = 24,
) -> np.ndarray:
    """Stream ONLY the touched ``128^3`` L0 CT chunks in ``[z_lo:z_hi, y_min:y_max, x_min:x_max]``."""
    slab = np.zeros((z_hi - z_lo, y_max - y_min, x_max - x_min), dtype=np.uint8)
    z_chunks = range(z_lo // chunk_size, (z_hi - 1) // chunk_size + 1)
    tasks: list[tuple[int, int, int]] = [
        (cz, cy, cx) for cz in z_chunks for (cy, cx) in sorted(touched_xy_chunks)
    ]

    def _read_one(coord: tuple[int, int, int]) -> tuple[tuple[slice, slice, slice], np.ndarray]:
        cz, cy, cx = coord
        zs0 = max(z_lo, cz * chunk_size)
        zs1 = min(z_hi, (cz + 1) * chunk_size)
        ys0 = max(y_min, cy * chunk_size)
        ys1 = min(y_max, (cy + 1) * chunk_size)
        xs0 = max(x_min, cx * chunk_size)
        xs1 = min(x_max, (cx + 1) * chunk_size)
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                data = np.asarray(ct_array[zs0:zs1, ys0:ys1, xs0:xs1], dtype=np.uint8)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
        else:
            raise RuntimeError(f"failed reading CT chunk {coord}: {last_exc}") from last_exc
        dst = (
            slice(zs0 - z_lo, zs1 - z_lo),
            slice(ys0 - y_min, ys1 - y_min),
            slice(xs0 - x_min, xs1 - x_min),
        )
        return dst, data

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for dst, data in pool.map(_read_one, tasks):
            slab[dst] = data
    return slab


def sample_wrap_slab_gpu(
    ct_slab_t,
    xyz_sub: np.ndarray,
    normal_sub: np.ndarray,
    *,
    offsets: list[int],
    z_origin: int,
    y_origin: int,
    x_origin: int,
    device,
    u_chunk: int = 1024,
) -> np.ndarray:
    """Trilinearly sample ``len(offsets)`` normal layers for one Z-slab on GPU.

    ``ct_slab_t`` is float32 ``[1, 1, D, H, W]`` on ``device``.
    Returns uint8 array of shape ``(len(offsets), z_sub, width)``.
    """
    import torch
    import torch.nn.functional as F

    _, _, d_s, h_s, w_s = ct_slab_t.shape
    _, z_sub, width = xyz_sub.shape
    n_off = len(offsets)
    out = np.empty((n_off, z_sub, width), dtype=np.uint8)
    off_t = torch.tensor(offsets, dtype=torch.float32, device=device)[:, None, None]  # (L, 1, 1)

    with torch.inference_mode():
        for u0 in range(0, width, u_chunk):
            u1 = min(width, u0 + u_chunk)
            p_x = torch.from_numpy(xyz_sub[0, :, u0:u1]).to(device)[None]  # (1, Zs, Uc)
            p_y = torch.from_numpy(xyz_sub[1, :, u0:u1]).to(device)[None]
            p_z = torch.from_numpy(xyz_sub[2, :, u0:u1]).to(device)[None]
            n_x = torch.from_numpy(normal_sub[0, :, u0:u1]).to(device)[None]
            n_y = torch.from_numpy(normal_sub[1, :, u0:u1]).to(device)[None]
            n_z = torch.from_numpy(normal_sub[2, :, u0:u1]).to(device)[None]

            gx = p_x + off_t * n_x
            gy = p_y + off_t * n_y
            gz = p_z + off_t * n_z

            # Normalize to [-1, 1] for align_corners=True
            nx_g = 2.0 * (gx - x_origin) / max(1, w_s - 1) - 1.0
            ny_g = 2.0 * (gy - y_origin) / max(1, h_s - 1) - 1.0
            nz_g = 2.0 * (gz - z_origin) / max(1, d_s - 1) - 1.0
            grid = torch.stack([nx_g, ny_g, nz_g], dim=-1)[None]  # (1, L, Zs, Uc, 3)

            sampled = F.grid_sample(
                ct_slab_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True
            )[0, 0]  # (L, Zs, Uc)
            out[:, :, u0:u1] = torch.clamp(sampled.round(), 0.0, 255.0).to(torch.uint8).cpu().numpy()
    return out


def save_geometry_overlay_png(
    path: Path,
    ct_l1_array,
    wraps: list[unwrap.TrackedWrap],
    ux_l1: np.ndarray,
    uy_l1: np.ndarray,
    z0_coords: np.ndarray,
    *,
    y1_min: int,
    y1_max: int,
    x1_min: int,
    x1_max: int,
    check_zs: tuple[int, ...] = (12400, 13000, 13600, 14080),
) -> None:
    """Save a 2x2 L1 raw-CT verification overlay of all selected wraps across Z."""
    from PIL import Image, ImageDraw

    palette = [
        (255, 70, 70),
        (70, 255, 70),
        (70, 180, 255),
        (255, 220, 40),
        (255, 80, 255),
        (80, 255, 220),
        (255, 140, 40),
        (170, 255, 80),
        (150, 150, 255),
        (255, 160, 200),
        (200, 255, 150),
        (255, 200, 120),
    ]
    panels = []
    for z0_target in check_zs:
        zi = int(np.argmin(np.abs(z0_coords - z0_target)))
        z1 = round(float(z0_coords[zi]) / 2.0)
        ct_img = np.asarray(ct_l1_array[z1, y1_min:y1_max, x1_min:x1_max], dtype=np.uint8)
        rgb = Image.fromarray(ct_img).convert("RGB")
        dr = ImageDraw.Draw(rgb)
        for ci, w in enumerate(wraps):
            rr_l1 = w.r_surf_l0[zi] / 2.0
            xx = ux_l1[zi] + rr_l1 * np.cos(w.thetas) - x1_min
            yy = uy_l1[zi] + rr_l1 * np.sin(w.thetas) - y1_min
            pts = [(float(x), float(y)) for x, y in zip(xx, yy)]
            dr.line(pts, fill=palette[ci % len(palette)], width=2)
        ucx, ucy = float(ux_l1[zi] - x1_min), float(uy_l1[zi] - y1_min)
        dr.ellipse((ucx - 6, ucy - 6, ucx + 6, ucy + 6), outline=(255, 255, 0), width=2)
        dr.text(
            (12, 12),
            f"PHerc1203 20250820131727 L1 CT z0={round(float(z0_coords[zi]))} ({len(wraps)} wraps)",
            fill=(255, 255, 0),
        )
        panels.append(rgb.resize((760, 760), Image.Resampling.BILINEAR))

    sheet = Image.new("RGB", (1520, 1520))
    for i, im in enumerate(panels):
        sheet.paste(im, ((i % 2) * 760, (i // 2) * 760))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def shared_display_window(ct_slice: np.ndarray, fwd: np.ndarray, rev: np.ndarray) -> tuple[float, float]:
    """Symmetric display stretch from max(forward, reverse) so neither normal direction is biased."""
    papyrus = ct_slice > 0
    combined = np.maximum(fwd, rev)
    inside = combined[papyrus] if papyrus.any() else combined.ravel()
    low, high = float(np.median(inside)), float(np.quantile(inside, 0.995))
    if high <= low + 1e-6:
        low, high = 0.0, 1.0
    return low, high


def _stretch(image: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    return (np.clip((image.astype(np.float32) - low) / (high - low), 0.0, 1.0) * 255.0).astype(np.uint8)


def save_blinded_panels_symmetric(
    blinded_dir: Path,
    ct_slice: np.ndarray,
    maps: dict[str, np.ndarray],
    *,
    wrap_id: str,
    model_name: str,
    max_side: int = 2000,
) -> list[dict[str, Any]]:
    """Write unlabeled PNGs with opaque cryptographic IDs and a symmetric forward/reverse window."""
    from PIL import Image

    low, high = shared_display_window(ct_slice, maps["forward"], maps["reverse"])
    h, w = ct_slice.shape
    scale = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    blinded_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for cond, arr in sorted(maps.items()):
        token = secrets.token_hex(8)
        filename = f"panel_{token}.png"
        Image.fromarray(_stretch(arr, low, high)).resize(size, Image.Resampling.BOX).save(
            blinded_dir / filename
        )
        entries.append(
            {
                "opaque_id": token,
                "file": f"blinded/{filename}",
                "sample_id": SAMPLE_ID,
                "volume_id": VOLUME_ID,
                "wrap_id": wrap_id,
                "model": model_name,
                "condition": cond,
                "display_window": [low, high],
            }
        )
    return entries


def save_labeled_inspection_png(
    path: Path,
    ct_slice: np.ndarray,
    maps: dict[str, np.ndarray],
    *,
    wrap_id: str,
    model_name: str,
    max_side: int = 1800,
) -> None:
    """CT middle slice + Forward (+n) + Reverse (-n) + Off-sheet +12 + Off-sheet -12 with 1 cm bar."""
    from PIL import Image, ImageDraw

    low, high = shared_display_window(ct_slice, maps["forward"], maps["reverse"])
    papyrus = ct_slice > 0
    ct_vals = ct_slice[papyrus] if papyrus.any() else ct_slice.ravel()
    ct_lo, ct_hi = (float(v) for v in np.percentile(ct_vals, (1, 99)))

    h, w = ct_slice.shape
    scale = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    items = [
        (f"{wrap_id} | {model_name} | CT mid (d=0)", _stretch(ct_slice, ct_lo, ct_hi)),
        ("Forward (+n inward, z_off=-2,0,+2)", _stretch(maps["forward"], low, high)),
        ("Reverse (-n outward, z_off=-2,0,+2)", _stretch(maps["reverse"], low, high)),
        ("Off-sheet +12 control (d=+4..+20, off_sheet=True)", _stretch(maps["off_sheet_plus"], low, high)),
        ("Off-sheet -12 control (d=-20..-4, off_sheet=True)", _stretch(maps["off_sheet_minus"], low, high)),
    ]
    tiles = [(t, Image.fromarray(a).resize(size, Image.Resampling.BOX)) for t, a in items]
    title_h, gap = 22, 6
    canvas = Image.new("L", (size[0], len(tiles) * (size[1] + title_h + gap)), 0)
    draw = ImageDraw.Draw(canvas)
    for idx, (title, tile) in enumerate(tiles):
        y = idx * (size[1] + title_h + gap)
        draw.text((6, y + 4), title, fill=255)
        canvas.paste(tile, (0, y + title_h))
        if idx == 0:
            bar = max(1, round(10_000.0 / PIXEL_SIZE_UM * scale))
            bx, by = 14, y + title_h + size[1] - 24
            draw.rectangle((bx - 2, by - 2, bx + bar + 2, by + 8), fill=0)
            draw.rectangle((bx, by, bx + bar, by + 6), fill=255)
            draw.text((bx, by - 16), "1 cm", fill=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def best_4cm2_window_stats(prob: np.ndarray, papyrus: np.ndarray) -> dict[str, Any]:
    """Find the highest mean-probability 2 cm x 2 cm (2136x2136 px, clamped to H) box."""
    h, w = prob.shape
    side = round(20_000.0 / PIXEL_SIZE_UM)  # 2136 px = 2 cm
    bh = min(h, side)
    bw = min(w, side)
    # 16x downsampled integral scan for fast hotspot localization
    ds = 16
    p_ds = prob[::ds, ::ds].astype(np.float64)
    m_ds = papyrus[::ds, ::ds].astype(np.float64)
    kh, kw = max(1, bh // ds), max(1, bw // ds)
    cs_p = np.pad(p_ds, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    cs_m = np.pad(m_ds, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    win_p = cs_p[kh:, kw:] - cs_p[:-kh, kw:] - cs_p[kh:, :-kw] + cs_p[:-kh, :-kw]
    win_m = cs_m[kh:, kw:] - cs_m[:-kh, kw:] - cs_m[kh:, :-kw] + cs_m[:-kh, :-kw]
    valid = win_m >= 0.5 * (kh * kw)
    score = np.where(valid, win_p / np.maximum(win_m, 1.0), -1.0)
    by, bx = np.unravel_index(int(np.argmax(score)), score.shape)
    y0, x0 = int(by * ds), int(bx * ds)
    y1, x1 = min(h, y0 + bh), min(w, x0 + bw)
    sub = prob[y0:y1, x0:x1]
    sub_m = papyrus[y0:y1, x0:x1]
    vals = sub[sub_m] if sub_m.any() else sub.ravel()
    return {
        "box_yx": [y0, y1, x0, x1],
        "area_cm2": round(((y1 - y0) * PIXEL_SIZE_UM * 1e-4) * ((x1 - x0) * PIXEL_SIZE_UM * 1e-4), 2),
        "mean_prob": float(vals.mean()),
        "p99_prob": float(np.quantile(vals, 0.99)),
        "frac_gt_05": float((vals > 0.5).mean()),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/benchmarks/cross_scroll_v2/manifest.json"),
        help="frozen manifest supplying pinned checkpoint revisions and SHA-256 digests",
    )
    parser.add_argument("--models", default="argus_v3_ik_clean,argus_v3,reader_v3")
    parser.add_argument("--z-start", type=int, default=12160, help="L0 Z start (multiple of 128)")
    parser.add_argument("--z-end", type=int, default=14208, help="L0 Z end (multiple of 128)")
    parser.add_argument("--anchor-z", type=int, default=13200)
    parser.add_argument("--max-core-wraps", type=int, default=8)
    parser.add_argument("--max-north-wraps", type=int, default=4)
    parser.add_argument("--min-area-cm2", type=float, default=3.5)
    parser.add_argument("--z-offsets", default="-2,0,2")
    parser.add_argument("--off-shift", type=int, default=12)
    parser.add_argument("--tta", type=int, default=1, choices=fi.TTA_CHOICES)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/outputs_sprint3"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--min-free-gb", type=float, default=15.0)
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    tokens = list(sys.argv[1:] if argv is None else argv)
    for idx in range(len(tokens) - 2, -1, -1):
        if tokens[idx] == "--z-offsets":
            tokens[idx : idx + 2] = [f"--z-offsets={tokens[idx + 1]}"]
    args = parser.parse_args(tokens)
    args.models = [m for m in args.models.split(",") if m]
    args.z_offsets = [int(v) for v in args.z_offsets.split(",") if v.strip()]
    if args.z_start >= args.z_end or (args.z_end - args.z_start) < 256:
        parser.error("--z-end must exceed --z-start by at least 256")
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < 15.0:
        parser.error("--min-free-gb must be finite and >= 15.0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    assert_prize_clean_uris([CT_L0_URI, LASAGNA_COS_URI, UMBILICUS_S3_PATH])
    runner = load_baseline_module()
    manifest, freeze = benchmark.load_frozen_manifest(args.manifest)
    off_spec = unwrap.off_sheet_window_spec(input_depth=17, off_shift=args.off_shift)

    unknown = [m for m in args.models if m not in manifest["checkpoints"]]
    if unknown:
        raise SystemExit(f"unknown models {unknown}; manifest has {sorted(manifest['checkpoints'])}")
    all_off_lo, all_off_hi = off_spec["all_offsets"][0], off_spec["all_offsets"][-1]
    for z_off in args.z_offsets:
        if z_off - 8 < all_off_lo or z_off + 8 > all_off_hi:
            raise SystemExit(
                f"--z-offsets value {z_off} requires [{z_off - 8}..{z_off + 8}], outside [{all_off_lo}..{all_off_hi}]"
            )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "sample_id": SAMPLE_ID,
                    "volume_id": VOLUME_ID,
                    "prize_track": "first_letters",
                    "forbidden_rescan_blocked": FORBIDDEN_RESCAN_ID,
                    "ct_uri": CT_L0_URI,
                    "lasagna_cos_uri": LASAGNA_COS_URI,
                    "z_range_l0": [args.z_start, args.z_end],
                    "anchor_z0": args.anchor_z,
                    "models": args.models,
                    "checkpoint_freeze_digest": freeze["freeze_digest"],
                    "z_offsets": args.z_offsets,
                    "off_sheet_spec": off_spec,
                    "max_core_wraps": args.max_core_wraps,
                    "max_north_wraps": args.max_north_wraps,
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    runner.check_workstation_guard()
    run_id = runner.validate_run_id(
        args.run_id or f"pherc1203_sprint3-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )
    out_root = args.out_dir.resolve()
    ckpt_root = args.checkpoint_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    runner.check_target_free_space_before_mkdir([out_root, ckpt_root], args.min_free_gb)

    import s3fs
    import torch
    import zarr

    if not torch.cuda.is_available():
        raise SystemExit("Sprint 3 unwrapping & inference requires a CUDA GPU runtime.")
    device = torch.device("cuda")
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=False)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started_utc = datetime.now(UTC).isoformat()
    wall_start = time.perf_counter()

    # 1. Load pinned Sprint 2 checkpoints
    dummy_args = argparse.Namespace(patch_size=None, amp="auto", allow_unexpected_keys=False)
    checkpoints, models = {}, []
    for name in args.models:
        checkpoints[name] = runner.fetch_checkpoint(name, manifest["checkpoints"][name], ckpt_root)
        entry = runner.load_model(name, checkpoints[name], manifest, dummy_args, device)
        entry["batch_size"] = max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
        checkpoints[name]["model"] = entry["info"]
        models.append(entry)
        print(f"[model] {name}: patch={entry['patch_size']} amp={entry['info']['effective_amp']}", flush=True)

    # 2. Load umbilicus & stream L1 Lasagna cos across target Z range (step_z1=2 => 4 L0 slices!)
    fs = s3fs.S3FileSystem(**S3_OPTIONS)
    with fs.open(UMBILICUS_S3_PATH, "r") as fh:
        umb_pts = json.load(fh)["control_points"]

    z1_start, z1_end, step_z1 = args.z_start // 2, args.z_end // 2, 2
    z1_arr = np.arange(z1_start, z1_end, step_z1)
    z0_sampled = z1_arr.astype(np.float64) * 2.0
    ux_s_l0, uy_s_l0 = unwrap.interpolate_umbilicus(umb_pts, z0_sampled)
    ux_s_l1, uy_s_l1 = ux_s_l0 / 2.0, uy_s_l0 / 2.0

    r_max_l1 = 880  # covers up to 1760 L0 voxels (1.65 cm radius) for both core_360 and north_arc
    cos_l1 = zarr.open_array(LASAGNA_COS_URI.rstrip("/") + "/1", mode="r", storage_options=S3_OPTIONS)
    ct_l1 = zarr.open_array(CT_L0_URI.rstrip("/") + "/1", mode="r", storage_options=S3_OPTIONS)
    ct_l0 = zarr.open_array(CT_L0_URI.rstrip("/") + "/0", mode="r", storage_options=S3_OPTIONS)

    y1_min = max(0, int(np.floor(uy_s_l1.min() - r_max_l1 - 8)))
    y1_max = min(cos_l1.shape[1], int(np.ceil(uy_s_l1.max() + r_max_l1 + 8)))
    x1_min = max(0, int(np.floor(ux_s_l1.min() - r_max_l1 - 8)))
    x1_max = min(cos_l1.shape[2], int(np.ceil(ux_s_l1.max() + r_max_l1 + 8)))

    t0 = time.perf_counter()
    print(
        f"[lasagna] streaming L1 cos z1=[{z1_start}:{z1_end}:{step_z1}] "
        f"y1=[{y1_min}:{y1_max}] x1=[{x1_min}:{x1_max}]...",
        flush=True,
    )
    # Parallel slice-chunk fetch along Z in blocks of 32 slices (matches L1 32^3 chunks)
    n_z = len(z1_arr)
    cos_slab = np.empty((n_z, y1_max - y1_min, x1_max - x1_min), dtype=np.uint8)
    block = 16  # 16 sampled slices = 32 L1 slices = 1 Z chunk!
    z_blocks = [(i, min(n_z, i + block)) for i in range(0, n_z, block)]

    def _fetch_cos_block(span: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        i0, i1 = span
        zs_lo = int(z1_arr[i0])
        zs_hi = int(z1_arr[i1 - 1]) + 1
        arr = np.asarray(cos_l1[zs_lo:zs_hi:step_z1, y1_min:y1_max, x1_min:x1_max], dtype=np.uint8)
        return i0, i1, arr

    with ThreadPoolExecutor(max_workers=16) as pool:
        for i0, i1, arr in pool.map(_fetch_cos_block, z_blocks):
            cos_slab[i0:i1] = arr
    print(f"[lasagna] loaded {cos_slab.shape} in {time.perf_counter() - t0:.1f}s", flush=True)

    # 3. Track Zone 1 (core_360: full 360 deg inner/mid turns) & Zone 2 (north_arc: outer north turns)
    t1 = time.perf_counter()
    thetas_core = np.deg2rad(np.linspace(90.0, 450.0, 720, endpoint=False))
    core_wraps = unwrap.track_3d_polar_wraps(
        cos_slab,
        z0_coords=z0_sampled,
        ux_scale=ux_s_l1,
        uy_scale=uy_s_l1,
        y_origin=float(y1_min),
        x_origin=float(x1_min),
        scale_factor=2.0,
        thetas=thetas_core,
        r_min_scale=110.0,  # 220 L0 vx (skip innermost blank debris cavity)
        r_max_scale=520.0,  # 1040 L0 vx
        anchor_z0=float(args.anchor_z),
        zone="core360",
        pixel_size_um=PIXEL_SIZE_UM,
        valley_thresh=115.0,
        max_step_theta=3,
        max_step_z=2,
        smooth_sigma_z=2.5,
        smooth_sigma_theta=3.0,
        min_peak_sep_scale=7,
        min_median_sep_l0=16.0,
        is_full_circle=True,
    )
    core_filtered = [w for w in core_wraps if w.area_cm2 >= args.min_area_cm2 and w.valid_frac >= 0.85]
    # Pick well-spaced representative wraps across radius if more than max_core_wraps exist
    if len(core_filtered) > args.max_core_wraps:
        idxs = np.linspace(0, len(core_filtered) - 1, args.max_core_wraps).round().astype(int)
        core_selected = [core_filtered[i] for i in sorted(set(idxs.tolist()))]
    else:
        core_selected = core_filtered

    thetas_north = np.deg2rad(np.linspace(190.0, 350.0, 321))
    north_wraps = unwrap.track_3d_polar_wraps(
        cos_slab,
        z0_coords=z0_sampled,
        ux_scale=ux_s_l1,
        uy_scale=uy_s_l1,
        y_origin=float(y1_min),
        x_origin=float(x1_min),
        scale_factor=2.0,
        thetas=thetas_north,
        r_min_scale=460.0,  # 920 L0 vx
        r_max_scale=860.0,  # 1720 L0 vx
        anchor_z0=float(args.anchor_z),
        zone="north160",
        pixel_size_um=PIXEL_SIZE_UM,
        valley_thresh=115.0,
        max_step_theta=3,
        max_step_z=2,
        smooth_sigma_z=2.5,
        smooth_sigma_theta=3.0,
        min_peak_sep_scale=7,
        min_median_sep_l0=18.0,
        is_full_circle=False,
    )
    north_filtered = [
        w for w in north_wraps if w.area_cm2 >= args.min_area_cm2 and w.valid_frac >= 0.85
    ]
    north_filtered.sort(key=lambda w: w.mean_cos, reverse=True)
    north_selected = sorted(north_filtered[: args.max_north_wraps], key=lambda w: w.seed_r0_l0)

    selected_wraps = core_selected + north_selected
    if not selected_wraps:
        raise SystemExit("No wraps passed continuity and area filters; inspect L1 cos diagnostics.")
    print(
        f"[track] tracked {len(core_wraps)} core + {len(north_wraps)} north distinct wraps; "
        f"selected {len(selected_wraps)} ({len(core_selected)} core + {len(north_selected)} north) "
        f"in {time.perf_counter() - t1:.1f}s",
        flush=True,
    )
    for w in selected_wraps:
        print(
            f"  {w.wrap_id}: r0={w.seed_r0_l0:.0f} valid={w.valid_frac:.3f} "
            f"mean_cos={w.mean_cos:.1f} p10={w.p10_cos:.1f} arc={w.arc_l0:.0f}px area={w.area_cm2:.2f} cm^2",
            flush=True,
        )

    del cos_slab

    # Save L1 CT overlay verification PNG (pure geometry, safe to view before unsealing ink)
    save_geometry_overlay_png(
        run_dir / "geometry_verify" / "PHerc1203_wraps_on_L1_CT.png",
        ct_l1,
        selected_wraps,
        ux_s_l1,
        uy_s_l1,
        z0_sampled,
        y1_min=y1_min,
        y1_max=y1_max,
        x1_min=x1_min,
        x1_max=x1_max,
    )
    print("[verify] saved geometry_verify/PHerc1203_wraps_on_L1_CT.png", flush=True)

    # 4. Build L0 isometric grids & allocate 41-layer uint8 surface stacks (d = -20..+20)
    z0_full = np.arange(args.z_start, args.z_end, 1, dtype=np.float64)
    ux_full, uy_full = unwrap.interpolate_umbilicus(umb_pts, z0_full)
    all_offsets = off_spec["all_offsets"]
    n_off = len(all_offsets)

    grids: dict[str, dict[str, Any]] = {}
    stacks: dict[str, np.ndarray] = {}
    for w in selected_wraps:
        g = unwrap.build_isometric_surface_grid(
            w.r_surf_l0,
            z0_sampled=z0_sampled,
            thetas=w.thetas,
            z0_full=z0_full,
            ux_full_l0=ux_full,
            uy_full_l0=uy_full,
            normal_smooth_px=16.0,
        )
        grids[w.wrap_id] = g
        h_w, w_w = g["metrics"]["shape_hw"]
        stacks[w.wrap_id] = np.empty((n_off, h_w, w_w), dtype=np.uint8)

    # 5. Stream L0 CT in chunk-aligned 256-slice Z-slabs and sample ALL wraps simultaneously on GPU!
    z_slab_size = 256
    pad_l0 = max(abs(d) for d in all_offsets) + 4
    t_ct = time.perf_counter()
    for z_lo in range(args.z_start, args.z_end, z_slab_size):
        z_hi = min(args.z_end, z_lo + z_slab_size)
        i_lo = z_lo - args.z_start
        i_hi = z_hi - args.z_start
        z_fetch_lo = max(0, z_lo - pad_l0)
        z_fetch_hi = min(ct_l0.shape[0], z_hi + pad_l0)

        # Compute tight XY bounds and exact touched 128x128 chunks across all selected wraps
        touched_xy: set[tuple[int, int]] = set()
        ys_all, xs_all = [], []
        for w in selected_wraps:
            xyz_sub = grids[w.wrap_id]["xyz"][:, i_lo:i_hi, :]
            y_lo_w = max(0, int(np.floor(xyz_sub[1].min())) - pad_l0)
            y_hi_w = min(ct_l0.shape[1], int(np.ceil(xyz_sub[1].max())) + pad_l0 + 1)
            x_lo_w = max(0, int(np.floor(xyz_sub[0].min())) - pad_l0)
            x_hi_w = min(ct_l0.shape[2], int(np.ceil(xyz_sub[0].max())) + pad_l0 + 1)
            ys_all.extend([y_lo_w, y_hi_w])
            xs_all.extend([x_lo_w, x_hi_w])
            # Subsample surface coordinates every 8 px and expand by +/- pad_l0 to find touched chunks
            cy_min_s = np.clip((xyz_sub[1, ::8, ::8] - pad_l0).astype(np.int32) // 128, 0, ct_l0.shape[1] // 128)
            cy_max_s = np.clip((xyz_sub[1, ::8, ::8] + pad_l0).astype(np.int32) // 128, 0, ct_l0.shape[1] // 128)
            cx_min_s = np.clip((xyz_sub[0, ::8, ::8] - pad_l0).astype(np.int32) // 128, 0, ct_l0.shape[2] // 128)
            cx_max_s = np.clip((xyz_sub[0, ::8, ::8] + pad_l0).astype(np.int32) // 128, 0, ct_l0.shape[2] // 128)
            for dy in (0, 1):
                for dx in (0, 1):
                    cys = cy_min_s if dy == 0 else cy_max_s
                    cxs = cx_min_s if dx == 0 else cx_max_s
                    pairs = np.unique(np.stack([cys.ravel(), cxs.ravel()], axis=1), axis=0)
                    for py, px in pairs:
                        touched_xy.add((int(py), int(px)))

        y_min, y_max = min(ys_all), max(ys_all)
        x_min, x_max = min(xs_all), max(xs_all)
        tick = time.perf_counter()
        ct_slab = fetch_ct_slab_sparse_chunks(
            ct_l0,
            z_lo=z_fetch_lo,
            z_hi=z_fetch_hi,
            y_min=y_min,
            y_max=y_max,
            x_min=x_min,
            x_max=x_max,
            touched_xy_chunks=touched_xy,
            max_workers=12,
        )
        ct_t = torch.from_numpy(ct_slab).to(device=device, dtype=torch.float32)[None, None]
        for w in selected_wraps:
            g = grids[w.wrap_id]
            stacks[w.wrap_id][:, i_lo:i_hi, :] = sample_wrap_slab_gpu(
                ct_t,
                g["xyz"][:, i_lo:i_hi, :],
                g["normal"][:, i_lo:i_hi, :],
                offsets=all_offsets,
                z_origin=z_fetch_lo,
                y_origin=y_min,
                x_origin=x_min,
                device=device,
            )
        del ct_t, ct_slab
        torch.cuda.empty_cache()
        print(
            f"[ct-slab] z0=[{z_lo}:{z_hi}] chunks={len(touched_xy)} "
            f"sampled {len(selected_wraps)} wraps in {time.perf_counter() - tick:.1f}s",
            flush=True,
        )
    print(f"[ct-slab] total L0 CT streaming + trilinear sampling: {time.perf_counter() - t_ct:.1f}s", flush=True)

    # Free heavy xyz/normal arrays before inference (save compact downsampled geometry summaries)
    geom_metrics = {w.wrap_id: grids[w.wrap_id]["metrics"] for w in selected_wraps}
    del grids

    # 6. Run pinned Sprint 2 winners + true off-sheet negative controls + blinded panels!
    offset_to_idx = {d: i for i, d in enumerate(all_offsets)}
    idx_off_plus = [offset_to_idx[d] for d in off_spec["off_sheet_plus_offsets"]]
    idx_off_minus = [offset_to_idx[d] for d in off_spec["off_sheet_minus_offsets"]]
    mid_idx = offset_to_idx[0]

    wrap_records: list[dict[str, Any]] = []
    blinded_entries: list[dict[str, Any]] = []

    for w in selected_wraps:
        stack = stacks.pop(w.wrap_id)  # (41, H, W) uint8
        ct_mid = stack[mid_idx]
        papyrus = ct_mid > 0
        # Save CT middle-slice render for pure geometry / fiber inspection
        from PIL import Image as _PILImage

        ct_vals = ct_mid[papyrus] if papyrus.any() else ct_mid.ravel()
        ct_lo, ct_hi = (float(v) for v in np.percentile(ct_vals, (1, 99)))
        ct_sc = min(1.0, 1800 / max(ct_mid.shape))
        ct_sz = (max(1, round(ct_mid.shape[1] * ct_sc)), max(1, round(ct_mid.shape[0] * ct_sc)))
        (run_dir / "geometry_verify").mkdir(parents=True, exist_ok=True)
        _PILImage.fromarray(_stretch(ct_mid, ct_lo, ct_hi)).resize(
            ct_sz, _PILImage.Resampling.BOX
        ).save(run_dir / "geometry_verify" / f"CT_{w.wrap_id}.png")
        # Radial CT intensity profile across d = -20..+20 to verify sub-voxel sheet centering!
        mean_ct_profile = [float(stack[i][papyrus].mean()) if papyrus.any() else 0.0 for i in range(n_off)]
        center_slice = [(d, mean_ct_profile[offset_to_idx[d]]) for d in range(-5, 6)]
        peak_d = max(center_slice, key=lambda pair: pair[1])[0]

        for entry in models:
            t_inf = time.perf_counter()
            predict = runner.make_predict(entry, device, args.tta)
            common = {
                "patch_size": entry["patch_size"],
                "stride": entry["stride"],
                "batch_size": entry["batch_size"],
                "workers": args.workers,
            }
            sums: dict[str, np.ndarray] = {}
            for z_off in args.z_offsets:
                win_idxs = [offset_to_idx[d] for d in range(z_off - 8, z_off + 9)]
                res, _tiles = fi.sliding_window_predict(stack[win_idxs], predict, reverse=True, **common)
                for k, v in res.items():
                    sums[k] = sums[k] + v if k in sums else v
            maps: dict[str, np.ndarray] = {
                k: (v / len(args.z_offsets)).astype(np.float32) for k, v in sums.items()
            }
            # True off-sheet negative controls (d=0 strictly excluded)
            res_p, _ = fi.sliding_window_predict(stack[idx_off_plus], predict, reverse=False, **common)
            res_m, _ = fi.sliding_window_predict(stack[idx_off_minus], predict, reverse=False, **common)
            maps["off_sheet_plus"] = res_p["forward"]
            maps["off_sheet_minus"] = res_m["forward"]

            elapsed = time.perf_counter() - t_inf
            lf_stats = {k: metrics.label_free_stats(v, papyrus) for k, v in maps.items()}
            hot_fwd = best_4cm2_window_stats(maps["forward"], papyrus)
            hot_rev = best_4cm2_window_stats(maps["reverse"], papyrus)
            hot_off_p = best_4cm2_window_stats(maps["off_sheet_plus"], papyrus)
            hot_off_m = best_4cm2_window_stats(maps["off_sheet_minus"], papyrus)
            corrs = {
                "fwd_vs_rev": metrics.pearson(maps["forward"], maps["reverse"], papyrus),
                "fwd_vs_off_plus": metrics.pearson(maps["forward"], maps["off_sheet_plus"], papyrus),
                "fwd_vs_off_minus": metrics.pearson(maps["forward"], maps["off_sheet_minus"], papyrus),
                "rev_vs_off_plus": metrics.pearson(maps["reverse"], maps["off_sheet_plus"], papyrus),
                "rev_vs_off_minus": metrics.pearson(maps["reverse"], maps["off_sheet_minus"], papyrus),
            }

            stem = f"PHerc1203_{w.wrap_id}_{entry['name']}"
            # Save unlabeled blinded panels (symmetric forward/reverse stretch!)
            b_entries = save_blinded_panels_symmetric(
                run_dir / "blinded",
                ct_mid,
                maps,
                wrap_id=w.wrap_id,
                model_name=entry["name"],
                max_side=2000,
            )
            blinded_entries.extend(b_entries)
            # Save labeled archival inspection PNG + forward/reverse uint8 TIFFs
            save_labeled_inspection_png(
                run_dir / "png" / f"{stem}.png",
                ct_mid,
                maps,
                wrap_id=w.wrap_id,
                model_name=entry["name"],
                max_side=1800,
            )
            for cond_save in ("forward", "reverse", "off_sheet_plus", "off_sheet_minus"):
                runner.save_tiff(run_dir / "pred" / f"{stem}_{cond_save}.tif", maps[cond_save])

            rec = {
                "wrap_id": w.wrap_id,
                "zone": w.zone,
                "seed_r0_l0": w.seed_r0_l0,
                "valid_frac": w.valid_frac,
                "mean_cos": w.mean_cos,
                "area_cm2": w.area_cm2,
                "geometry": geom_metrics[w.wrap_id],
                "ct_radial_peak_d": peak_d,
                "ct_radial_profile": {str(d): round(v, 2) for d, v in zip(all_offsets, mean_ct_profile)},
                "model": entry["name"],
                "seconds": round(elapsed, 2),
                "label_free": lf_stats,
                "best_4cm2": {
                    "forward": hot_fwd,
                    "reverse": hot_rev,
                    "off_sheet_plus": hot_off_p,
                    "off_sheet_minus": hot_off_m,
                },
                "correlations": corrs,
            }
            wrap_records.append(rec)
            print(
                f"[done] {w.wrap_id} {entry['name']}: {elapsed:.1f}s | peak_d={peak_d:+d} | "
                f"4cm2 p99: fwd={hot_fwd['p99_prob']:.3f} rev={hot_rev['p99_prob']:.3f} "
                f"off+={hot_off_p['p99_prob']:.3f} off-={hot_off_m['p99_prob']:.3f}",
                flush=True,
            )
        del stack

    # 7. Write sealed blinded key, summary JSON, receipt, and FAT32-safe ZIP archives
    (run_dir / "blinded_key.json").write_text(
        json.dumps(
            {
                "note": "Keep sealed until blind review of blinded/*.png is complete.",
                "run_id": run_id,
                "sample_id": SAMPLE_ID,
                "volume_id": VOLUME_ID,
                "panels": blinded_entries,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    summary_path = run_dir / "wraps_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "sample_id": SAMPLE_ID,
                "volume_id": VOLUME_ID,
                "pixel_size_um": PIXEL_SIZE_UM,
                "z_range_l0": [args.z_start, args.z_end],
                "z_offsets": args.z_offsets,
                "off_sheet_spec": off_spec,
                "results": wrap_records,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    receipt = {
        "run_id": run_id,
        "sample_id": SAMPLE_ID,
        "volume_id": VOLUME_ID,
        "prize_track": "first_letters",
        "forbidden_rescan_blocked": FORBIDDEN_RESCAN_ID,
        "ct_uri": CT_L0_URI,
        "lasagna_cos_uri": LASAGNA_COS_URI,
        "umbilicus_path": UMBILICUS_S3_PATH,
        "repo_head": runner.repo_head(),
        "checkpoint_freeze_digest": freeze["freeze_digest"],
        "checkpoints": checkpoints,
        "off_sheet_spec": off_spec,
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - wall_start,
        "gpu": torch.cuda.get_device_name(0),
        "summary_sha256": sha256_file(summary_path),
    }
    (run_dir / "run_receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[out] {run_dir} (wall={receipt['wall_seconds']:.1f}s)", flush=True)
    if args.zip:
        b_zip = shutil.make_archive(
            str(run_dir.parent / f"{run_id}_blinded_review"), "zip", root_dir=run_dir / "blinded"
        )
        g_zip = shutil.make_archive(
            str(run_dir.parent / f"{run_id}_geometry_verify"),
            "zip",
            root_dir=run_dir / "geometry_verify",
        )
        full_zip = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        for zpath in (b_zip, g_zip, full_zip):
            zp = Path(zpath)
            mb = zp.stat().st_size / (1024**2)
            assert zp.stat().st_size < 4 * 1024**3, f"{zp.name} exceeds 4 GB FAT32 cap!"
            sha = hashlib.sha256(zp.read_bytes()).hexdigest()
            print(f"ARTIFACT: {zp} | {mb:.2f} MB | sha256={sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
