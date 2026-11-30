"""Colab GPU / local CPU Stage-1 whole-scroll metal detector -> top-K VC3D-cc0c530 seeder.

Streams arbitrary whole-scroll ``tifxyz`` wraps/pieces (``broekzak/herculex_sheets`` ``hx5``
mega-sheets up to ``1.88M px`` wide, ``HerculeX Trace 1.5`` ``pieces/``, ``ScrollPrize/villa``
``fit_spiral`` ``wNNN.tifxyz`` wraps, or multi-patch VC3D folders) directly against anonymous
public S3 OME-Zarr CT volumes.

Runs ultra-fast ``shift=0`` screening with ``argus_v2_step800`` (or any SHA-256-verified
checkpoint / stock model), configurable ``--batch 16..32``, upright ``neg_z_down`` alignment,
automatic ``8.64 -> 9.362 um`` scale matching, matched ``fwd`` + ``rev`` polarity scoring, and
ZERO multi-shift autofocus / ZERO D4-TTA (20-50x faster than full Laser-Focus).

Applies 3D KD-tree exclusion against already-read meshes + 3D spatial NMS (>= 15 mm separation)
and emits a validated, turnkey ``VC3D-cc0c530`` Grid A1 ``140-175 gen`` growth protocol JSON
targeting the top-K hottest 3D ``(x, y, z)`` coordinates across the scroll.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import metal_detector as md
from vesuvius_lab import surface_growth as sg
from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config overriding defaults.")
    parser.add_argument("--scroll", type=str, default=None, help="Target scroll ID (e.g. PHerc0257, PHerc1545).")
    parser.add_argument(
        "--pieces-dir",
        type=Path,
        action="append",
        default=None,
        help="Repeatable directory (or single tifxyz folder) containing coarse wraps/pieces to screen.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for rankings and VC3D protocol.")
    parser.add_argument(
        "--already-read-dir",
        type=Path,
        action="append",
        default=None,
        help="Repeatable directory of already-read tifxyz meshes to exclude in 3D via KD-tree.",
    )
    parser.add_argument("--umbilicus", type=Path, default=None, help="Optional umbilicus JSON for chunk normal sign.")
    parser.add_argument(
        "--volume",
        type=str,
        default=None,
        help="Optional S3 OME-Zarr CT URI (auto-resolved from eligible First Letters spec if omitted).",
    )
    parser.add_argument(
        "--pixel-um",
        type=float,
        default=None,
        help="Native CT voxel size in um (auto-resolved from eligible First Letters spec if omitted).",
    )
    parser.add_argument(
        "--target-pixel-um",
        type=float,
        default=md.DEFAULT_TARGET_PIXEL_UM,
        help="Detector target voxel size in um (default: 9.362; automatic scale-matching on 8.640 um scrolls).",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Custom detector checkpoint (e.g. argus_v2_step800.pth).")
    parser.add_argument("--checkpoint-sha256", type=str, default=None, help="Optional expected SHA-256 of --checkpoint.")
    parser.add_argument("--checkpoint-label", type=str, default=None, help="Display label for --checkpoint.")
    parser.add_argument("--weight-key", type=str, default=None, help="Optional weight container key (e.g. ema_model).")
    parser.add_argument(
        "--model",
        choices=sorted(vr.CHECKPOINT_SPECS),
        default="argus_v3_ik_clean",
        help="Stock model fallback when --checkpoint is omitted (default: argus_v3_ik_clean).",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Inference device ('cuda' or 'cpu').")
    parser.add_argument("--batch", type=int, default=24, help="GPU tile batch size (default: 24; 16-32 recommended).")
    parser.add_argument("--workers", type=int, default=max(2, os.cpu_count() or 4), help="CPU worker threads.")
    parser.add_argument(
        "--prefetch-workers",
        type=int,
        default=md.DEFAULT_S3_PREFETCH_WORKERS,
        help="S3 chunk prefetch worker threads (1..64; default: 32).",
    )
    parser.add_argument(
        "--s3-lookahead-chunks",
        type=int,
        default=md.DEFAULT_S3_LOOKAHEAD_CHUNKS,
        help="Upcoming spatial chunks whose S3 Zarr blocks are pre-warmed concurrently (0..8; default: 2).",
    )
    parser.add_argument(
        "--s3-max-retries",
        type=int,
        default=md.DEFAULT_S3_MAX_RETRIES,
        help="Retry cap per transient S3 chunk fetch failure (0..10; default: 4).",
    )
    parser.add_argument(
        "--s3-backoff-base",
        type=float,
        default=md.DEFAULT_S3_BACKOFF_BASE,
        help="Exponential backoff base seconds for transient S3 chunk retries (default: 0.25).",
    )
    parser.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"), help="Local S3 CT chunk cache dir.")
    parser.add_argument("--max-cached-chunks", type=int, default=2048, help="In-memory S3 chunk cache cap.")
    parser.add_argument(
        "--no-upright-align",
        action="store_true",
        default=False,
        help="Disable per-chunk upright rotation along the scroll axis (enabled by default).",
    )
    parser.add_argument(
        "--upright-convention",
        choices=vr.VALID_UPRIGHT_CONVENTIONS,
        default="neg_z_down",
        help="Scroll-axis upright convention (default: 'neg_z_down' matching Greek baselines).",
    )
    parser.add_argument("--upright-order", type=int, choices=(1, 3), default=1, help="CT upright rotation order (default: 1).")
    parser.add_argument(
        "--no-dual-polarity",
        action="store_true",
        default=False,
        help="Score forward polarity only instead of symmetric fwd/rev max (dual-polarity enabled by default).",
    )
    parser.add_argument("--max-chunk-px", type=int, default=md.DEFAULT_MAX_CHUNK_PX, help="Max spatial chunk size in px (default: 4096; 12288 recommended on High-RAM Blackwell).")
    parser.add_argument(
        "--chunk-overlap-px",
        type=int,
        default=None,
        help="Spatial overlap in px between adjacent chunks (default: 20 mm window_px ~2136; pass 512 or 1024 on large chunks for ~5x fewer pixels).",
    )
    parser.add_argument(
        "--tile-overlap",
        type=float,
        default=vr.OVERLAP,
        help="Sliding-tile overlap fraction in [0.0, 1.0) for vr.flat_read (default: 0.5; pass 0.125 for 3.1x faster Stage-1 beacon).",
    )
    parser.add_argument(
        "--prefetch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefetch next chunk's render_chunk_shift0 (S3 + pixel_surface) in a 1-chunk background thread while GPU runs flat_read (default: enabled).",
    )
    parser.add_argument("--min-chunk-valid", type=float, default=0.15, help="Skip sparse/empty mega-sheet chunks below this valid fraction.")
    parser.add_argument("--min-piece-cm2", type=float, default=0.5, help="Skip tiny pieces below this approximate area in cm^2.")
    parser.add_argument("--lattice-px", type=int, default=md.DEFAULT_LATTICE_PX, help="Window lattice stride in px (default: 512).")
    parser.add_argument("--max-pieces", type=int, default=None, help="Optional cap on number of pieces screened (smoke tests).")
    parser.add_argument("--top-k", type=int, default=md.DEFAULT_TOP_K, help="Number of top spatially disjoint 3D seeds to emit (default: 12).")
    parser.add_argument("--nms-radius-mm", type=float, default=md.DEFAULT_NMS_RADIUS_MM, help="3D NMS separation in mm (default: 15.0).")
    parser.add_argument("--exclude-radius-mm", type=float, default=md.DEFAULT_EXCLUDE_RADIUS_MM, help="3D exclusion radius from already-read meshes in mm (default: 15.0).")
    parser.add_argument("--min-score", type=float, default=0.05, help="Minimum composite score to retain a seed (default: 0.05).")
    parser.add_argument("--generations", type=int, default=md.DEFAULT_VC3D_GENERATIONS, help="VC3D-cc0c530 generations for emitted protocol (default: 150).")
    parser.add_argument(
        "--weight-preset",
        choices=sorted(sg.VC3D_WEIGHT_PRESETS),
        default=md.DEFAULT_VC3D_WEIGHT_PRESET,
        help="VC3D-cc0c530 Ceres weight preset (default: 'balanced' = Grid A1).",
    )
    parser.add_argument("--max-parallel", type=int, default=4, help="VC3D grower max_parallel in emitted protocol (default: 4).")
    parser.add_argument("--study-id", type=str, default=None, help="Study ID for emitted VC3D growth protocol.")
    parser.add_argument(
        "--skip-protocol",
        action="store_true",
        default=False,
        help="Skip VC3D First Letters protocol emission (e.g. for PHerc0846B calibration runs).",
    )
    return parser.parse_args(argv)


def _merge_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if args.config is not None:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    scroll = args.scroll or cfg.get("scroll")
    if not scroll:
        raise ValueError("--scroll is required (via CLI or --config)")
    scroll = md.validate_not_holdout(str(scroll))

    raw_pieces = args.pieces_dir or cfg.get("pieces_dir") or cfg.get("pieces_dirs")
    if not raw_pieces:
        raise ValueError("--pieces-dir is required (via CLI or --config)")
    pieces_dirs = [Path(p) for p in ([raw_pieces] if isinstance(raw_pieces, (str, Path)) else raw_pieces)]

    raw_out = args.out_dir or cfg.get("out_dir")
    if not raw_out:
        raise ValueError("--out-dir is required (via CLI or --config)")
    out_dir = Path(raw_out)

    raw_excl = args.already_read_dir or cfg.get("already_read_dir") or cfg.get("already_read_dirs") or []
    already_read_dirs = [Path(p) for p in ([raw_excl] if isinstance(raw_excl, (str, Path)) else raw_excl)]

    spec = sg.ELIGIBLE_VOLUME_SPECS.get(scroll)
    volume = args.volume or cfg.get("volume") or (spec.ct_s3_uri if spec is not None else None)
    if not volume:
        raise ValueError(f"--volume is required for non-First-Letters scroll {scroll!r}")
    pixel_um = (
        float(args.pixel_um)
        if args.pixel_um is not None
        else float(cfg.get("pixel_um", spec.pixel_um if spec is not None else md.DEFAULT_TARGET_PIXEL_UM))
    )
    target_pixel_um = float(cfg.get("target_pixel_um", args.target_pixel_um))

    raw_ckpt = args.checkpoint or cfg.get("checkpoint")
    checkpoint = Path(raw_ckpt) if raw_ckpt else None
    checkpoint_sha = args.checkpoint_sha256 or cfg.get("checkpoint_sha256")
    if checkpoint_sha is not None:
        checkpoint_sha = str(checkpoint_sha).strip().lower() or None
    checkpoint_label = args.checkpoint_label or cfg.get("checkpoint_label")
    weight_key = args.weight_key or cfg.get("weight_key")
    stock_model = str(cfg.get("model", args.model)).strip()
    if checkpoint is not None:
        model_label = str(checkpoint_label or checkpoint.stem)
    else:
        model_label = stock_model

    raw_umb = args.umbilicus or cfg.get("umbilicus")
    umbilicus = Path(raw_umb) if raw_umb else None

    upright_align = bool(cfg.get("upright_align", not args.no_upright_align))
    if args.no_upright_align:
        upright_align = False
    dual_polarity = bool(cfg.get("dual_polarity", not args.no_dual_polarity))
    if args.no_dual_polarity:
        dual_polarity = False

    raw_chunk_ov = args.chunk_overlap_px if args.chunk_overlap_px is not None else cfg.get("chunk_overlap_px")
    chunk_overlap_px = int(raw_chunk_ov) if raw_chunk_ov is not None else None
    if chunk_overlap_px is not None and chunk_overlap_px < 0:
        raise ValueError(f"--chunk-overlap-px must be >= 0, got {chunk_overlap_px}")

    tile_overlap = float(cfg.get("tile_overlap", args.tile_overlap))
    if args.tile_overlap != vr.OVERLAP:
        tile_overlap = float(args.tile_overlap)
    if not (0.0 <= tile_overlap < 1.0):
        raise ValueError(f"--tile-overlap must be in [0.0, 1.0), got {tile_overlap}")

    prefetch = bool(cfg.get("prefetch", args.prefetch))
    if not args.prefetch:
        prefetch = False

    prefetch_workers = int(cfg.get("prefetch_workers", args.prefetch_workers))
    if args.prefetch_workers != md.DEFAULT_S3_PREFETCH_WORKERS:
        prefetch_workers = int(args.prefetch_workers)
    s3_lookahead_chunks = int(cfg.get("s3_lookahead_chunks", args.s3_lookahead_chunks))
    if args.s3_lookahead_chunks != md.DEFAULT_S3_LOOKAHEAD_CHUNKS:
        s3_lookahead_chunks = int(args.s3_lookahead_chunks)
    s3_max_retries = int(cfg.get("s3_max_retries", args.s3_max_retries))
    if args.s3_max_retries != md.DEFAULT_S3_MAX_RETRIES:
        s3_max_retries = int(args.s3_max_retries)
    s3_backoff_base = float(cfg.get("s3_backoff_base", args.s3_backoff_base))
    if args.s3_backoff_base != md.DEFAULT_S3_BACKOFF_BASE:
        s3_backoff_base = float(args.s3_backoff_base)
    if not (1 <= prefetch_workers <= md.MAX_S3_PREFETCH_WORKERS):
        raise ValueError(
            f"--prefetch-workers must be in [1, {md.MAX_S3_PREFETCH_WORKERS}], got {prefetch_workers}"
        )
    if not (0 <= s3_lookahead_chunks <= md.MAX_S3_LOOKAHEAD_CHUNKS):
        raise ValueError(
            f"--s3-lookahead-chunks must be in [0, {md.MAX_S3_LOOKAHEAD_CHUNKS}], got {s3_lookahead_chunks}"
        )
    if not (0 <= s3_max_retries <= md.MAX_S3_RETRIES):
        raise ValueError(
            f"--s3-max-retries must be in [0, {md.MAX_S3_RETRIES}], got {s3_max_retries}"
        )
    if s3_backoff_base < 0.0:
        raise ValueError(f"--s3-backoff-base must be >= 0.0, got {s3_backoff_base}")

    return {
        "scroll": scroll,
        "pieces_dirs": pieces_dirs,
        "out_dir": out_dir,
        "already_read_dirs": already_read_dirs,
        "umbilicus": umbilicus,
        "volume": str(volume),
        "pixel_um": pixel_um,
        "target_pixel_um": target_pixel_um,
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha,
        "model_label": model_label,
        "weight_key": weight_key,
        "stock_model": stock_model,
        "device": str(cfg.get("device", args.device)),
        "batch": int(cfg.get("batch", args.batch)),
        "workers": int(cfg.get("workers", args.workers)),
        "prefetch_workers": prefetch_workers,
        "s3_lookahead_chunks": s3_lookahead_chunks,
        "s3_max_retries": s3_max_retries,
        "s3_backoff_base": s3_backoff_base,
        "ct_cache_dir": Path(cfg.get("ct_cache_dir", args.ct_cache_dir)),
        "max_cached_chunks": int(cfg.get("max_cached_chunks", args.max_cached_chunks)),
        "upright_align": upright_align,
        "upright_convention": str(cfg.get("upright_convention", args.upright_convention)).strip().lower(),
        "upright_order": int(cfg.get("upright_order", args.upright_order)),
        "dual_polarity": dual_polarity,
        "max_chunk_px": int(cfg.get("max_chunk_px", args.max_chunk_px)),
        "chunk_overlap_px": chunk_overlap_px,
        "tile_overlap": tile_overlap,
        "prefetch": prefetch,
        "min_chunk_valid": float(cfg.get("min_chunk_valid", args.min_chunk_valid)),
        "min_piece_cm2": float(cfg.get("min_piece_cm2", args.min_piece_cm2)),
        "lattice_px": int(cfg.get("lattice_px", args.lattice_px)),
        "max_pieces": cfg.get("max_pieces", args.max_pieces),
        "top_k": int(cfg.get("top_k", args.top_k)),
        "nms_radius_mm": float(cfg.get("nms_radius_mm", args.nms_radius_mm)),
        "exclude_radius_mm": float(cfg.get("exclude_radius_mm", args.exclude_radius_mm)),
        "min_score": float(cfg.get("min_score", args.min_score)),
        "generations": int(cfg.get("generations", args.generations)),
        "weight_preset": str(cfg.get("weight_preset", args.weight_preset)).strip(),
        "max_parallel": int(cfg.get("max_parallel", args.max_parallel)),
        "study_id": str(cfg.get("study_id") or args.study_id or f"metal-detector-{scroll.lower()}-gen{args.generations}"),
        "skip_protocol": bool(args.skip_protocol or cfg.get("skip_protocol", False)),
    }


def _load_model(cfg: dict[str, Any], *, cache_dir: Path) -> dict[str, Any]:
    device = cfg["device"]
    if cfg["checkpoint"] is not None:
        ckpt_path = Path(cfg["checkpoint"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        expected_sha = cfg["checkpoint_sha256"]
        actual_sha = _sha256_file(ckpt_path)
        if expected_sha is not None and actual_sha != expected_sha:
            raise RuntimeError(
                f"Checkpoint SHA-256 mismatch for {ckpt_path}: actual={actual_sha} expected={expected_sha}"
            )
        load_kw: dict[str, Any] = {"device": device}
        if cfg["weight_key"]:
            load_kw["prefer_container"] = cfg["weight_key"]
        return vr.load_flat_model(ckpt_path, expected_sha or actual_sha, **load_kw)
    ckpt_path, ckpt_sha = vr.resolve_checkpoint(
        cfg["stock_model"], data_root=cache_dir, download_dir=cache_dir, allow_download=True
    )
    return vr.load_flat_model(ckpt_path, ckpt_sha, device=device)


def _screen_single_chunk(
    *,
    piece_name: str,
    mesh: tifxyz.Tifxyz,
    volume: Any,
    axis: dict[str, Any] | None,
    model: dict[str, Any],
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    cfg: dict[str, Any],
    render_offsets: list[int],
    use_cuda: bool,
    autocast_dtype: Any,
    rendered: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t_chunk = time.perf_counter()
    pixel_um = float(cfg["pixel_um"])
    dst_um = float(cfg["target_pixel_um"])
    window_px = round(md.DEFAULT_WINDOW_MM * 1000.0 / pixel_um)

    if rendered is None:
        rendered = md.render_chunk_shift0(
            mesh,
            volume,
            r0,
            r1,
            c0,
            c1,
            axis=axis,
            offsets=render_offsets,
            prefetch_workers=cfg["prefetch_workers"],
            compute_workers=cfg["workers"],
            prefetch_s3=True,
            max_retries=cfg["s3_max_retries"],
            backoff_base=cfg["s3_backoff_base"],
        )
    stack_nat = rendered["stack"]
    villa_nat = rendered["villa"]
    good_nat = rendered["good"]
    sub_mesh = rendered["sub_mesh"]

    if not villa_nat.any():
        return [], {
            "piece": piece_name,
            "chunk": [r0, r1, c0, c1],
            "windows_evaluated": 0,
            "candidates_emitted": 0,
            "skipped_empty_render": True,
            "seconds": round(time.perf_counter() - t_chunk, 2),
        }

    model_depth = int(model.get("depth", 17))
    half = model_depth // 2
    dst_offsets = list(range(-half, -half + model_depth))

    # Scale-match (e.g. 8.640 -> 9.362 um with cubic Z; zero-cost identity no-op when src_um == dst_um)
    rs = vr.resample_surface_stack(
        stack_nat,
        src_um=pixel_um,
        dst_um=dst_um,
        masks={"villa": villa_nat},
        offsets=render_offsets,
        out_offsets=dst_offsets,
        resample_depth=True,
        z_interp="cubic",
    )
    stack_dst = rs["stack"]
    villa_dst = rs["masks"]["villa"]
    is_identity = bool(rs["meta"]["is_identity"])

    # Per-chunk upright alignment along scroll axis (crucial for spiraling 1.88M px mega-sheets)
    upright_angle_deg = 0.0
    if cfg["upright_align"]:
        try:
            up_info = vr.estimate_upright_angle(sub_mesh, convention=cfg["upright_convention"])
            upright_angle_deg = float(up_info["angle_deg"])
        except ValueError:
            upright_angle_deg = 0.0

    if abs(upright_angle_deg) > 1e-6:
        rot = vr.rotate_stack_upright(
            stack_dst,
            upright_angle_deg,
            masks={"villa": villa_dst},
            order=cfg["upright_order"],
            workers=cfg["workers"],
        )
        run_stack = rot["stack"]
        run_mask = rot["masks"]["villa"]
        back_shape: tuple[int, int] | None = (int(villa_dst.shape[0]), int(villa_dst.shape[1]))
        back_mask: np.ndarray | None = villa_dst
    else:
        run_stack = stack_dst
        run_mask = villa_dst
        back_shape = None
        back_mask = None

    probs: dict[str, np.ndarray] = {}
    for direction, key in (("forward", "fwd"), ("reverse", "rev")):
        out = vr.flat_read(
            run_stack,
            run_mask,
            model,
            direction,
            batch=cfg["batch"],
            log_every=0,
            input_mask=run_mask,
            device=cfg["device"],
            workers=cfg["workers"],
            gpu_normalize=use_cuda,
            autocast_dtype=autocast_dtype,
            overlap=cfg["tile_overlap"],
        )
        prob_work = out["probability"]
        if abs(upright_angle_deg) > 1e-6 and back_shape is not None:
            prob_dst = vr.rotate_map_from_upright(prob_work, back_shape, upright_angle_deg, orig_mask=back_mask)
        else:
            prob_dst = prob_work
        if not is_identity:
            prob_nat = vr.resample_map_to_source(
                prob_dst,
                villa_nat.shape,
                src_um=pixel_um,
                dst_um=dst_um,
                src_mask=villa_nat,
            )
        else:
            prob_nat = prob_dst
        probs[key] = prob_nat

    # Slice central shift=0 CT layers in native grid for fast physical CT laminar check
    ct_zero_idx = [render_offsets.index(o) for o in dst_offsets if o in render_offsets]
    ct_for_check = stack_nat[ct_zero_idx] if len(ct_zero_idx) == len(dst_offsets) else stack_nat
    ct_offs = dst_offsets if len(ct_zero_idx) == len(dst_offsets) else render_offsets

    cands, w_stats = md.score_piece_windows(
        piece_name=piece_name,
        scroll=cfg["scroll"],
        mesh=mesh,
        ct_stack=ct_for_check,
        valid_mask=good_nat & villa_nat,
        prob_fwd=probs["fwd"],
        prob_rev=probs["rev"],
        pixel_um=pixel_um,
        row_offset=r0,
        col_offset=c0,
        window_px=window_px,
        lattice_px=cfg["lattice_px"],
        dual_polarity=cfg["dual_polarity"],
        upright_angle_deg=upright_angle_deg,
        min_composite_score=1e-9,
        ct_offsets=ct_offs,
    )
    w_stats["chunk"] = [r0, r1, c0, c1]
    w_stats["upright_angle_deg"] = round(upright_angle_deg, 3)
    w_stats["normal_sign"] = int(rendered["sign"])
    w_stats["seconds"] = round(time.perf_counter() - t_chunk, 2)
    return cands, w_stats


def main(argv: list[str] | None = None) -> int:
    import torch

    args = _parse_args(argv)
    cfg = _merge_config(args)
    out_dir: Path = cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "status.json"
    chunks_jsonl = out_dir / "screened_chunks.jsonl"

    t0 = time.perf_counter()
    events: list[dict[str, Any]] = []

    def _note(stage: str, **info: Any) -> None:
        ev = {"t": round(time.perf_counter() - t0, 1), "stage": stage, **info}
        events.append(ev)
        print(json.dumps(ev), flush=True)
        log_path.write_text(json.dumps({"stage": stage, "events": events[-200:]}, indent=1), encoding="utf-8")

    use_cuda = str(cfg["device"]).startswith("cuda")
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    autocast_dtype = torch.float16 if use_cuda else None

    pieces, disc = md.discover_tifxyz_pieces(cfg["pieces_dirs"], max_pieces=cfg["max_pieces"])
    if not pieces:
        raise SystemExit(f"No valid tifxyz pieces discovered under {cfg['pieces_dirs']} ({disc})")

    model = _load_model(cfg, cache_dir=out_dir / "_ckpt_cache")
    model_depth = int(model.get("depth", 17))
    render_offsets = md.compute_shift0_render_offsets(
        pixel_um=cfg["pixel_um"], target_pixel_um=cfg["target_pixel_um"], model_depth=model_depth
    )

    axis = None
    if cfg["umbilicus"] is not None:
        umb_doc = json.loads(Path(cfg["umbilicus"]).read_text(encoding="utf-8"))
        axis = vr.axis_from_control_points(umb_doc["control_points"])

    volume = cs.open_s3_volume(
        cfg["volume"],
        vr.S3_ANON,
        cache_dir=cfg["ct_cache_dir"] / cfg["scroll"],
        max_cached_chunks=cfg["max_cached_chunks"],
        prefetch_workers=cfg["prefetch_workers"],
    )

    window_px = round(md.DEFAULT_WINDOW_MM * 1000.0 / float(cfg["pixel_um"]))
    eff_chunk_overlap = (
        int(cfg["chunk_overlap_px"]) if cfg["chunk_overlap_px"] is not None else int(window_px)
    )

    _note(
        "start",
        scroll=cfg["scroll"],
        volume=cfg["volume"],
        pixel_um=cfg["pixel_um"],
        target_pixel_um=cfg["target_pixel_um"],
        model=cfg["model_label"],
        model_sha256=str(model.get("sha256", ""))[:16],
        device=cfg["device"],
        batch=cfg["batch"],
        pieces_discovered=disc["total_discovered"],
        pieces_selected=len(pieces),
        upright_align=cfg["upright_align"],
        upright_convention=cfg["upright_convention"],
        dual_polarity=cfg["dual_polarity"],
        max_chunk_px=cfg["max_chunk_px"],
        chunk_overlap_px=eff_chunk_overlap,
        tile_overlap=cfg["tile_overlap"],
        prefetch=cfg["prefetch"],
        prefetch_workers=cfg["prefetch_workers"],
        s3_lookahead_chunks=cfg["s3_lookahead_chunks"],
        render_offsets=len(render_offsets),
    )

    # Resume support: load previously completed chunks from screened_chunks.jsonl
    completed_chunk_keys: set[str] = set()
    all_candidates: list[dict[str, Any]] = []
    if chunks_jsonl.is_file():
        for line in chunks_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            ckey = str(rec.get("chunk_key", ""))
            if ckey:
                completed_chunk_keys.add(ckey)
            all_candidates.extend(rec.get("candidates") or [])

    pieces_screened = 0
    pieces_skipped_small = 0
    chunks_screened = 0
    chunks_skipped_sparse = 0
    chunks_resumed = len(completed_chunk_keys)
    total_area_cm2 = 0.0
    total_windows_eval = 0

    for p_idx, pref in enumerate(pieces, 1):
        try:
            mesh = tifxyz.read_tifxyz(pref.path)
        except (tifxyz.TifxyzError, OSError, ValueError) as exc:
            _note("piece_error", piece=pref.name, error=str(exc))
            continue

        area_cm2 = md.estimate_piece_area_cm2(mesh, pixel_um=cfg["pixel_um"])
        if area_cm2 < float(cfg["min_piece_cm2"]):
            pieces_skipped_small += 1
            del mesh
            continue

        valid_chunks, n_sparse = md.iter_valid_piece_chunks(
            mesh,
            max_chunk_px=cfg["max_chunk_px"],
            overlap_px=eff_chunk_overlap,
            min_chunk_valid=cfg["min_chunk_valid"],
        )
        chunks_skipped_sparse += n_sparse
        if not valid_chunks:
            del mesh
            continue

        pieces_screened += 1
        total_area_cm2 += area_cm2
        piece_cands = 0

        pending_chunks = [
            (r0, r1, c0, c1)
            for (r0, r1, c0, c1) in valid_chunks
            if f"{pref.name}:{r0}:{r1}:{c0}:{c1}" not in completed_chunk_keys
        ]

        def _commit_chunk(
            r0: int,
            r1: int,
            c0: int,
            c1: int,
            rendered_chunk: dict[str, Any] | None,
            *,
            _piece_name: str = pref.name,
            _mesh: tifxyz.Tifxyz = mesh,
        ) -> None:
            nonlocal chunks_screened, total_windows_eval, piece_cands
            ckey = f"{_piece_name}:{r0}:{r1}:{c0}:{c1}"
            cands, cstats = _screen_single_chunk(
                piece_name=_piece_name,
                mesh=_mesh,
                volume=volume,
                axis=axis,
                model=model,
                r0=r0,
                r1=r1,
                c0=c0,
                c1=c1,
                cfg=cfg,
                render_offsets=render_offsets,
                use_cuda=use_cuda,
                autocast_dtype=autocast_dtype,
                rendered=rendered_chunk,
            )
            chunks_screened += 1
            total_windows_eval += int(cstats.get("windows_evaluated", 0))
            piece_cands += len(cands)
            all_candidates.extend(cands)
            with chunks_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"chunk_key": ckey, "stats": cstats, "candidates": cands}) + "\n")
            completed_chunk_keys.add(ckey)

            gc.collect()
            if use_cuda and hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        if cfg["prefetch"] and len(pending_chunks) > 1:
            prefetcher = md.ParallelChunkPrefetcher(
                mesh,
                volume,
                pending_chunks,
                axis=axis,
                offsets=render_offsets,
                prefetch_workers=cfg["prefetch_workers"],
                compute_workers=cfg["workers"],
                s3_lookahead_chunks=cfg["s3_lookahead_chunks"],
                max_retries=cfg["s3_max_retries"],
                backoff_base=cfg["s3_backoff_base"],
            )
            for r0, r1, c0, c1, cur_rendered in prefetcher:
                _commit_chunk(r0, r1, c0, c1, cur_rendered)
                del cur_rendered
        else:
            for r0, r1, c0, c1 in pending_chunks:
                _commit_chunk(r0, r1, c0, c1, None)

        _note(
            "piece_done",
            index=f"{p_idx}/{len(pieces)}",
            piece=pref.name,
            stride=mesh.stride,
            area_cm2=round(area_cm2, 2),
            chunks=len(valid_chunks),
            sparse_skipped=n_sparse,
            candidates=piece_cands,
        )
        del mesh
        gc.collect()

    # 3D exclusion of already-read meshes + 3D spatial NMS (>= 15 mm) -> top-K hottest 3D seeds
    selection = md.select_topk_seeds_3d(
        all_candidates,
        pixel_um=cfg["pixel_um"],
        top_k=cfg["top_k"],
        nms_radius_mm=cfg["nms_radius_mm"],
        exclude_radius_mm=cfg["exclude_radius_mm"],
        already_read_dirs=cfg["already_read_dirs"],
        min_score=cfg["min_score"],
    )

    # Deduplicate all candidates for full un-censored ranking log
    all_unique = sorted(
        {(c["piece"], c["row"], c["col"]): c for c in all_candidates}.values(),
        key=lambda c: (-float(c["composite_score"]), str(c["piece"]), int(c["row"]), int(c["col"])),
    )
    cands_path = out_dir / "metal_detector_candidates.json"
    cands_path.write_text(
        json.dumps(
            {
                "scroll": cfg["scroll"],
                "model": cfg["model_label"],
                "model_sha256": model.get("sha256"),
                "total_unique_candidates": len(all_unique),
                "candidates": all_unique,
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    protocol_path: Path | None = None
    protocol_sha: str | None = None
    protocol_validation: dict[str, Any] | None = None
    if (
        (not cfg["skip_protocol"])
        and selection["selected"]
        and cfg["scroll"] in sg.ELIGIBLE_VOLUME_SPECS
    ):
        protocol = md.emit_vc3d_growth_protocol(
            cfg["study_id"],
            selection["selected"],
            generations=cfg["generations"],
            weight_preset=cfg["weight_preset"],
            max_parallel=cfg["max_parallel"],
        )
        protocol_validation = md.validate_vc3d_growth_protocol(protocol)
        protocol_path = out_dir / "vc3d_growth_protocol.json"
        protocol_path.write_text(json.dumps(protocol, indent=1), encoding="utf-8")
        protocol_sha = _sha256_file(protocol_path)

    elapsed = round(time.perf_counter() - t0, 1)
    topk_report = {
        "schema": "vesuvius_metal_detector_topk_v1",
        "scroll": cfg["scroll"],
        "volume": cfg["volume"],
        "pixel_um": cfg["pixel_um"],
        "target_pixel_um": cfg["target_pixel_um"],
        "model": cfg["model_label"],
        "model_sha256": model.get("sha256"),
        "beacon_only_notice": (
            "Stage-1 coarse whole-scroll beacon ONLY (e.g. hx5/Trace 1.5/fit_spiral). "
            "Never claim First Letters from Stage-1 coarse wraps; regrow emitted 3D seeds "
            "programmatically with pinned VC3D-cc0c530 Grid A1 -> Laser-Focus -> Blind Review."
        ),
        "runtime": {
            "seconds": elapsed,
            "pieces_discovered": disc["total_discovered"],
            "pieces_screened": pieces_screened,
            "pieces_skipped_small": pieces_skipped_small,
            "chunks_screened": chunks_screened,
            "chunks_resumed": chunks_resumed,
            "chunks_skipped_sparse": chunks_skipped_sparse,
            "max_chunk_px": cfg["max_chunk_px"],
            "chunk_overlap_px": eff_chunk_overlap,
            "tile_overlap": cfg["tile_overlap"],
            "prefetch": cfg["prefetch"],
            "prefetch_workers": cfg["prefetch_workers"],
            "s3_lookahead_chunks": cfg["s3_lookahead_chunks"],
            "total_area_cm2": round(total_area_cm2, 2),
            "total_windows_evaluated": total_windows_eval,
            "cm2_per_min": round(total_area_cm2 / max(elapsed / 60.0, 1e-6), 2),
        },
        "selection": selection,
        "vc3d_protocol_path": str(protocol_path) if protocol_path is not None else None,
        "vc3d_protocol_sha256": protocol_sha,
        "vc3d_protocol_validation": protocol_validation,
    }
    topk_path = out_dir / "metal_detector_topk.json"
    topk_path.write_text(json.dumps(topk_report, indent=1), encoding="utf-8")
    (out_dir / "DONE").write_text("ok\n", encoding="utf-8")
    _note(
        "done",
        elapsed_s=elapsed,
        area_cm2=round(total_area_cm2, 2),
        selected=selection["selected_count"],
        excluded_already_read=selection["excluded_already_read_count"],
        suppressed_nms=selection["suppressed_nms_count"],
        protocol_sha256=protocol_sha[:16] if protocol_sha else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
