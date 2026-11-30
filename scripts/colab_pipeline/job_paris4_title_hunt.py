"""Colab GPU / CPU runner for the PHerc. Paris. 4 ($50k Title Prize) Physics Engine.

Streams published ``PHercParis4`` BM18 volumes directly from anonymous public AWS S3 OME-Zarr
(``s3://vesuvius-challenge-open-data/PHercParis4/``) and runs the Phase-1 physical Title Hunt:

- ``--mode macro_dual_energy``: Full-scroll ``74 keV`` (``20260310170716``) vs ``110 keV``
  (``20260310173927``) 3D phase-aligned K-edge metallic/*rubrica* scan.
- ``--mode micro_dual_energy``: Core *subscriptio* ``78 keV`` (``20260411134726``) vs ``137 keV``
  (``20260323153942``) on ``Z[42128:48770]`` via official S3 transforms + local 2D flow alignment.
- ``--mode native_1p1um_topo``: Native ``1.129 um`` (``20260608103018``, pyramid level 0..5)
  surface micro-topography / roughness + recto & flipped-normal verso sweep (plus optional
  thin-ink detector inference) across ``5753_0``, ``5753_-1..-7`` & ``20260701183124-w010-027``
  (``u in [0.50, 1.00]``).
- ``--mode native_2p4um_argus``: Native ``2.400 um`` (``20260411134726``, zero TPS warp, pyramid
  level ``0`` = ``2.400 um``, ``1`` = ``4.800 um`` 8x fewer S3 bytes, ``2`` = ``9.600 um`` 64x
  fewer S3 bytes) ``argus_v2`` thin-ink + recto/verso micro-topography sweep across ALL 9 wraps
  covering both the 98/106 upper-recto title zone (``Z[56000:75784]``) and centered bullseye
  (``Z[42128:56000]``).
- ``--mode all``: Runs the three core physical batteries sequentially.

Hard compliance guard: strictly refuses ANY sample except ``PHercParis4`` so ``2.400 um`` and
``1.129 um`` rescans can never touch First Letters, Grand Prize, or sealed holdout scrolls.
Zero top-level PyTorch import (lazy-loaded only if ``--thin-ink-checkpoint`` is passed).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import paris4_title_hunt as p4
from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr

DEFAULT_SEGMENTS: tuple[str, ...] = (
    "20260602225659-5753_0",
    "20260603005223-5753_-1",
    "20260603024952-5753_-2",
    "20260603042357-5753_-3",
    "20260603145540-5753_-4",
    "20260603190005-5753_-5",
    "20260603185441-5753_-6",
    "20260602204401-5753_-7",
    "20260701183124-w010-027",
)

VolumeOpener = Callable[[str, dict[str, Any]], cs.ChunkedVolume]


def _default_open_paris4_volume(volume_id: str, cfg: dict[str, Any]) -> cs.ChunkedVolume:
    p4.validate_paris4_only(cfg["scroll"], volume_id=volume_id)
    spec = p4.PARIS4_VOLUMES[volume_id]
    zarr_level = spec.validate_level(int(cfg.get("_active_zarr_level", 0)))
    uri = spec.s3_uri_at_level(zarr_level)
    p4.validate_paris4_only(cfg["scroll"], volume_id=volume_id, uri=uri)
    cache_subdir = volume_id if zarr_level == 0 else f"{volume_id}_L{zarr_level}"
    cache_dir = Path(cfg["ct_cache_dir"]) / cache_subdir if cfg.get("ct_cache_dir") else None
    return cs.open_s3_volume(
        uri,
        vr.S3_ANON,
        expected=spec.array_spec_at_level(zarr_level),
        cache_dir=cache_dir,
        prefetch_workers=int(cfg["prefetch_workers"]),
        max_cached_chunks=int(cfg["max_cached_chunks"]),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config overriding defaults.")
    parser.add_argument(
        "--scroll",
        type=str,
        default=p4.ALLOWED_SAMPLE_ID,
        help="Target scroll ID — strictly PHercParis4 ONLY (any other scroll is refused).",
    )
    parser.add_argument(
        "--mode",
        choices=("macro_dual_energy", "micro_dual_energy", "native_1p1um_topo", "native_2p4um_argus", "all"),
        default="native_1p1um_topo",
        help="Physical battery mode to execute.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for maps & receipts.")
    parser.add_argument(
        "--mesh-dir",
        type=Path,
        default=None,
        help="Optional directory holding local PHercParis4 tifxyz folders (auto-downloads from S3 if absent).",
    )
    parser.add_argument(
        "--segments",
        nargs="+",
        default=None,
        help="Segment IDs or local tifxyz folder paths to process (default: 5753_0..-7 + w010-027).",
    )
    parser.add_argument(
        "--mesh-space",
        choices=("20260411134726", "20260608103018"),
        default="20260411134726",
        help="Coordinate volume of input tifxyz meshes (default: 20260411134726 2.400 um).",
    )
    parser.add_argument(
        "--u-min",
        type=float,
        default=None,
        help="Optional normalized u_min override (default: 0.50 for w010-027, 0.0 otherwise).",
    )
    parser.add_argument(
        "--u-max",
        type=float,
        default=None,
        help="Optional normalized u_max override (default: 1.0).",
    )
    parser.add_argument("--v-min", type=float, default=0.0, help="Normalized v_min (default: 0.0).")
    parser.add_argument("--v-max", type=float, default=1.0, help="Normalized v_max (default: 1.0).")
    parser.add_argument("--z-min", type=int, default=None, help="Optional explicit Z min filter.")
    parser.add_argument("--z-max", type=int, default=None, help="Optional explicit Z max filter.")
    parser.add_argument(
        "--sides",
        nargs="+",
        choices=("recto", "verso"),
        default=["recto", "verso"],
        help="Papyrus sides to sweep in native_1p1um_topo (default: recto verso).",
    )
    parser.add_argument(
        "--z-half-layers",
        type=int,
        default=24,
        help="Half-thickness of native 1.129 um stack (+-N layers, default: 24; with layer_step=2.0 -> +-54.2 um).",
    )
    parser.add_argument(
        "--layer-step",
        type=float,
        default=2.0,
        help="Normal spacing in native 1.129 um voxels per layer (default: 2.0 -> +-54.2 um full papyrus coverage).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=1,
        help="Render pixel stride step (1 = native voxel spacing at selected --zarr-level).",
    )
    parser.add_argument(
        "--zarr-level",
        type=int,
        default=0,
        help=(
            "OME-Zarr pyramid level for native surface sweeps (0=full res, "
            "1=2x box-mean 8x fewer S3 bytes, 2=4x box-mean 64x fewer S3 bytes; default: 0)."
        ),
    )
    parser.add_argument(
        "--skip-topo-maps",
        action="store_true",
        default=False,
        help=(
            "Skip computing/exporting micro-topography PNGs in native surface sweeps "
            "(still exports raw_surface_linear and thin_ink_detector)."
        ),
    )
    parser.add_argument(
        "--max-chunk-px",
        type=int,
        default=2048,
        help="Max spatial render chunk size in pixels (default: 2048).",
    )
    parser.add_argument(
        "--max-chunks-per-segment",
        type=int,
        default=None,
        help="Optional cap on chunks processed per segment (smoke runs).",
    )
    parser.add_argument(
        "--slab-thickness",
        type=int,
        default=128,
        help="Z-slab thickness for macro 74 vs 110 keV scan (default: 128).",
    )
    parser.add_argument(
        "--xy-step",
        type=int,
        default=2,
        help="XY subsampling factor for macro 74 vs 110 keV scan (default: 2).",
    )
    parser.add_argument(
        "--fetch-tps",
        action="store_true",
        default=False,
        help="Fetch official S3 r2 Thin-Plate Spline inverse JSON for 2.4 -> 1.129 um mapping.",
    )
    parser.add_argument(
        "--transform-json",
        type=Path,
        default=None,
        help="Optional local path to official 20260608103018-to-20260411134726-r2 transform.json.",
    )
    parser.add_argument(
        "--no-2d-flow",
        action="store_true",
        default=False,
        help="Disable blockwise 2D phase-flow alignment in micro_dual_energy mode.",
    )
    parser.add_argument(
        "--write-tiff",
        action="store_true",
        default=True,
        help="Emit uncompressed TIFF alongside PNG for every blind linear map (default: True).",
    )
    parser.add_argument(
        "--no-tiff",
        action="store_true",
        default=False,
        help="Disable TIFF output (write linear PNG only).",
    )
    parser.add_argument(
        "--save-diagnostic-stretched",
        action="store_true",
        default=False,
        help="Save Roth & Nowak stretched raw layers into a separate diagnostics_NOT_FOR_BLIND/ dir.",
    )
    parser.add_argument(
        "--thin-ink-checkpoint",
        type=Path,
        default=None,
        help="Optional thin-ink detector checkpoint (scored on both recto & verso stacks via lazy torch).",
    )
    parser.add_argument("--checkpoint-sha256", type=str, default=None, help="Optional SHA-256 of --thin-ink-checkpoint.")
    parser.add_argument("--weight-key", type=str, default=None, help="Optional weight container key.")
    parser.add_argument("--detector-target-um", type=float, default=9.362, help="Detector target um/px (default: 9.362).")
    parser.add_argument(
        "--thin-slab-no-z-resample",
        action="store_true",
        default=False,
        help="Skip isotropic depth resampling in optional thin-ink detector (only for thin-slab detectors trained at native Z).",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Sampling/inference device ('cuda' or 'cpu').")
    parser.add_argument("--batch", type=int, default=8, help="Optional detector GPU tile batch size.")
    parser.add_argument("--prefetch-workers", type=int, default=32, help="S3 chunk prefetch worker threads.")
    parser.add_argument("--ct-cache-dir", type=Path, default=Path("/content/paris4_ct_cache"), help="Local S3 CT cache.")
    parser.add_argument("--max-cached-chunks", type=int, default=2048, help="In-memory S3 chunk cache cap.")
    return parser.parse_args(argv)


def _merge_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if args.config is not None:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    scroll = p4.validate_paris4_only(str(cfg.get("scroll", args.scroll)))
    raw_out = args.out_dir or cfg.get("out_dir")
    if not raw_out:
        raise ValueError("--out-dir is required (via CLI or --config)")

    raw_segs = args.segments if args.segments is not None else cfg.get("segments", list(DEFAULT_SEGMENTS))
    segments = [str(s) for s in ([raw_segs] if isinstance(raw_segs, (str, Path)) else raw_segs)]
    sides = list(dict.fromkeys(str(s).strip().lower() for s in (cfg.get("sides", args.sides))))
    if not sides:
        raise ValueError("At least one side ('recto' or 'verso') is required")
    for s in sides:
        if s not in ("recto", "verso"):
            raise ValueError(f"Invalid side {s!r}; expected 'recto' or 'verso'")

    mesh_space = str(cfg.get("mesh_space", args.mesh_space)).strip()
    p4.validate_paris4_only(scroll, volume_id=mesh_space)

    raw_ckpt = args.thin_ink_checkpoint or cfg.get("thin_ink_checkpoint")
    raw_tf = args.transform_json or cfg.get("transform_json")
    raw_mesh_dir = args.mesh_dir or cfg.get("mesh_dir")
    raw_cache = cfg.get("ct_cache_dir", args.ct_cache_dir)

    # Enforce PHercParis4-only isolation on ALL local paths & segment tokens up front
    if raw_mesh_dir:
        p4.validate_paris4_only(scroll, uri=str(raw_mesh_dir))
    if raw_tf:
        p4.validate_paris4_only(scroll, uri=str(raw_tf))
    for seg_tok in segments:
        p4.validate_paris4_only(scroll, uri=seg_tok)
    if raw_ckpt:
        p4.validate_thin_ink_checkpoint_firewall(
            raw_ckpt, expected_sha256=args.checkpoint_sha256 or cfg.get("checkpoint_sha256")
        )

    layer_step = float(cfg.get("layer_step", args.layer_step))
    if layer_step <= 0.0:
        raise ValueError(f"--layer-step must be > 0, got {layer_step}")

    mode = str(cfg.get("mode", args.mode)).strip()
    raw_zarr_level = cfg.get("zarr_level", args.zarr_level)
    if isinstance(raw_zarr_level, bool) or not isinstance(raw_zarr_level, (int, np.integer)):
        raise TypeError(f"--zarr-level must be an integer, got {type(raw_zarr_level).__name__}")
    zarr_level = int(raw_zarr_level)
    if zarr_level < 0:
        raise ValueError(f"--zarr-level must be >= 0, got {zarr_level}")
    if mode == "native_2p4um_argus":
        p4.PARIS4_VOLUMES["20260411134726"].validate_level(zarr_level)
    elif mode in ("native_1p1um_topo", "all"):
        p4.PARIS4_VOLUMES["20260608103018"].validate_level(zarr_level)

    return {
        "scroll": scroll,
        "mode": mode,
        "out_dir": Path(raw_out),
        "mesh_dir": Path(raw_mesh_dir) if raw_mesh_dir else None,
        "segments": segments,
        "mesh_space": mesh_space,
        "u_min": args.u_min if args.u_min is not None else cfg.get("u_min"),
        "u_max": args.u_max if args.u_max is not None else cfg.get("u_max"),
        "v_min": float(cfg.get("v_min", args.v_min)),
        "v_max": float(cfg.get("v_max", args.v_max)),
        "z_min": args.z_min if args.z_min is not None else cfg.get("z_min"),
        "z_max": args.z_max if args.z_max is not None else cfg.get("z_max"),
        "sides": sides,
        "z_half_layers": int(cfg.get("z_half_layers", args.z_half_layers)),
        "layer_step": layer_step,
        "step": max(1, int(cfg.get("step", args.step))),
        "zarr_level": zarr_level,
        "skip_topo_maps": bool(args.skip_topo_maps or cfg.get("skip_topo_maps", False)),
        "max_chunk_px": max(64, int(cfg.get("max_chunk_px", args.max_chunk_px))),
        "max_chunks_per_segment": cfg.get("max_chunks_per_segment", args.max_chunks_per_segment),
        "slab_thickness": max(16, int(cfg.get("slab_thickness", args.slab_thickness))),
        "xy_step": max(1, int(cfg.get("xy_step", args.xy_step))),
        "fetch_tps": bool(args.fetch_tps or cfg.get("fetch_tps", False)),
        "transform_json": Path(raw_tf) if raw_tf else None,
        "refine_2d_flow": bool(cfg.get("refine_2d_flow", not args.no_2d_flow)) and not args.no_2d_flow,
        "write_tiff": bool(cfg.get("write_tiff", args.write_tiff)) and not args.no_tiff,
        "save_diagnostic_stretched": bool(
            args.save_diagnostic_stretched or cfg.get("save_diagnostic_stretched", False)
        ),
        "thin_ink_checkpoint": Path(raw_ckpt) if raw_ckpt else None,
        "checkpoint_sha256": args.checkpoint_sha256 or cfg.get("checkpoint_sha256"),
        "weight_key": args.weight_key or cfg.get("weight_key"),
        "detector_target_um": float(cfg.get("detector_target_um", args.detector_target_um)),
        "thin_slab_no_z_resample": bool(
            args.thin_slab_no_z_resample or cfg.get("thin_slab_no_z_resample", False)
        ),
        "device": str(cfg.get("device", args.device)),
        "batch": int(cfg.get("batch", args.batch)),
        "prefetch_workers": int(cfg.get("prefetch_workers", args.prefetch_workers)),
        "ct_cache_dir": Path(raw_cache) if raw_cache else None,
        "max_cached_chunks": int(cfg.get("max_cached_chunks", args.max_cached_chunks)),
    }


def _resolve_segment_mesh_path(
    seg_token: str,
    cfg: dict[str, Any],
    *,
    download_root: Path,
) -> tuple[str, Path, p4.Paris4SegmentSpec | None]:
    """Resolve a segment ID or direct local tifxyz path, validating PHercParis4-only isolation."""
    scroll = p4.validate_paris4_only(str(cfg["scroll"]), uri=seg_token)
    cand_direct = Path(seg_token)
    if cand_direct.is_dir() and (cand_direct / "meta.json").is_file():
        p4.validate_paris4_only(scroll, uri=str(cand_direct.resolve()))
        spec = p4.PARIS4_TARGET_SEGMENTS.get(cand_direct.name)
        return cand_direct.name, cand_direct, spec

    mesh_dir = cfg.get("mesh_dir")
    mesh_space = str(cfg["mesh_space"])
    if mesh_dir is not None:
        p4.validate_paris4_only(scroll, uri=str(mesh_dir))
        for candidate in (
            Path(mesh_dir) / seg_token,
            Path(mesh_dir) / f"{seg_token}__{mesh_space}",
            Path(mesh_dir) / f"{seg_token}.tifxyz",
        ):
            if candidate.is_dir() and (candidate / "meta.json").is_file():
                p4.validate_paris4_only(scroll, uri=str(candidate.resolve()))
                spec = p4.PARIS4_TARGET_SEGMENTS.get(seg_token)
                return seg_token, candidate, spec

    spec = p4.PARIS4_TARGET_SEGMENTS.get(seg_token)
    if spec is None:
        raise FileNotFoundError(
            f"Segment {seg_token!r} not found locally and not in PARIS4_TARGET_SEGMENTS."
        )
    downloaded = p4.download_paris4_segment_mesh(
        seg_token, download_root, mesh_space=mesh_space
    )
    return seg_token, downloaded, spec


def _resolve_u_range(seg_id: str, spec: p4.Paris4SegmentSpec | None, cfg: dict[str, Any]) -> tuple[float, float]:
    default_u0, default_u1 = spec.default_u_range if spec is not None else (0.0, 1.0)
    if spec is None and "w010-027" in seg_id:
        default_u0, default_u1 = 0.50, 1.00
    u0 = float(cfg["u_min"]) if cfg["u_min"] is not None else default_u0
    u1 = float(cfg["u_max"]) if cfg["u_max"] is not None else default_u1
    return (u0, u1)


def _score_optional_thin_ink(
    stack_u8: np.ndarray,
    valid_mask: np.ndarray,
    *,
    offsets_vox: list[float],
    pixel_um: float,
    layer_voxel_um: float,
    reader: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score a native 1.129 um recto/verso stack with isotropic Z+XY physical resampling."""
    target_um = float(cfg["detector_target_um"])
    n_layers = int(stack_u8.shape[0])
    in_ch = int(reader.get("depth", 30))
    offs_um = np.asarray(offsets_vox, dtype=np.float64) * float(layer_voxel_um)
    src_z_step_um = float(np.median(np.diff(offs_um))) if n_layers > 1 else float(layer_voxel_um)
    src_z_min_um = float(offs_um[0]) if n_layers > 0 else 0.0
    src_z_max_um = float(offs_um[-1]) if n_layers > 0 else 0.0

    half = in_ch // 2
    out_z_steps = np.arange(-half, -half + in_ch, dtype=np.float64)
    target_z_um = out_z_steps * target_um
    depth_in_bounds = bool(
        target_z_um[0] >= src_z_min_um - 1e-4 and target_z_um[-1] <= src_z_max_um + 1e-4
    )
    no_z_resample = bool(cfg.get("thin_slab_no_z_resample", False))
    need_z_resample = (not no_z_resample) and (abs(src_z_step_um - target_um) / max(target_um, 1e-6) >= 0.05)

    if need_z_resample and n_layers > 1:
        # Map physical target Z coordinates (um) onto continuous stack layer indices
        out_idx = ((target_z_um - src_z_min_um) / max(src_z_step_um, 1e-9)).tolist()
        slab, _z_in = vr._resample_stack_along_z_offsets(
            stack_u8,
            list(range(n_layers)),
            out_idx,
            z_interp="cubic",
        )
    else:
        if n_layers >= in_ch:
            start = (n_layers - in_ch) // 2
            slab = stack_u8[start : start + in_ch]
        else:
            pad_before = (in_ch - n_layers) // 2
            pad_after = in_ch - n_layers - pad_before
            slab = np.pad(stack_u8, ((pad_before, pad_after), (0, 0), (0, 0)), mode="edge")

    resampled = vr.resample_surface_stack(
        slab,
        src_um=pixel_um,
        dst_um=target_um,
        masks={"valid": valid_mask},
        resample_depth=False,
        z_interp="cubic",
    )
    res_stack = resampled["stack"]
    res_mask = resampled["masks"]["valid"]
    out = vr.flat_read(
        res_stack,
        res_mask,
        reader,
        "forward",
        device=str(cfg["device"]),
        batch=int(cfg["batch"]),
    )
    prob_native = vr.resample_map_to_source(
        out["probability"],
        valid_mask.shape,
        src_um=pixel_um,
        dst_um=target_um,
        src_mask=valid_mask,
    )
    z_meta = {
        "src_z_step_um": round(src_z_step_um, 4),
        "src_z_span_um": [round(src_z_min_um, 3), round(src_z_max_um, 3)],
        "detector_target_um": round(target_um, 4),
        "required_z_span_um": [round(float(target_z_um[0]), 3), round(float(target_z_um[-1]), 3)],
        "depth_resampled": bool(need_z_resample),
        "depth_in_bounds": bool(depth_in_bounds),
        "depth_span_warning": (
            f"sampled Z span [{src_z_min_um:.1f}, {src_z_max_um:.1f}] um is narrower than "
            f"detector span [{target_z_um[0]:.1f}, {target_z_um[-1]:.1f}] um"
            if (need_z_resample and not depth_in_bounds)
            else None
        ),
    }
    return np.rint(np.clip(prob_native, 0.0, 1.0) * 255.0).astype(np.uint8), z_meta


def _run_macro_dual_energy(
    cfg: dict[str, Any],
    *,
    open_volume: VolumeOpener,
) -> dict[str, Any]:
    out_dir = Path(cfg["out_dir"]) / "macro_dual_energy"
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_74 = open_volume("20260310170716", cfg)
    vol_110 = open_volume("20260310173927", cfg)
    try:
        z_max = min(vol_74.spec.shape[0], vol_110.spec.shape[0])
        z_lo = max(0, int(cfg["z_min"])) if cfg["z_min"] is not None else 0
        z_hi = min(z_max, int(cfg["z_max"])) if cfg["z_max"] is not None else z_max
        slab_t = int(cfg["slab_thickness"])
        z_ranges = [
            (z0, min(z0 + slab_t, z_hi))
            for z0 in range(z_lo, z_hi, slab_t)
            if min(z0 + slab_t, z_hi) - z0 >= 8
        ]
        report = p4.scan_macro_dual_energy_slabs(
            vol_74,
            vol_110,
            z_ranges=z_ranges,
            slab_thickness=slab_t,
            xy_step=int(cfg["xy_step"]),
        )
    finally:
        vol_74.close()
        vol_110.close()

    report_path = out_dir / "macro_dual_energy_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "mode": "macro_dual_energy",
        "report_path": str(report_path),
        "volumes": ["20260310170716", "20260310173927"],
        "transforms": [p4.get_paris4_transform("20260310170716", "20260310173927").metadata()],
        "outputs": [],
        "num_slabs": report["num_slabs"],
        "top_hotspots": report["top_hotspots"][:10],
    }


def _run_micro_dual_energy(
    cfg: dict[str, Any],
    *,
    open_volume: VolumeOpener,
) -> dict[str, Any]:
    out_dir = Path(cfg["out_dir"]) / "micro_dual_energy"
    blind_dir = out_dir / "blind_maps"
    dl_dir = Path(cfg["out_dir"]) / "_mesh_cache"
    blind_dir.mkdir(parents=True, exist_ok=True)

    tf = p4.get_paris4_transform("20260411134726", "20260323153942")
    z_lo = int(cfg["z_min"]) if cfg["z_min"] is not None else p4.PARIS4_CORE_SUBSCRIPTIO_Z_RANGE_2P4UM[0]
    z_hi = int(cfg["z_max"]) if cfg["z_max"] is not None else p4.PARIS4_CORE_SUBSCRIPTIO_Z_RANGE_2P4UM[1]

    vol_78 = open_volume("20260411134726", cfg)
    vol_137 = open_volume("20260323153942", cfg)

    seg_reports: list[dict[str, Any]] = []
    exported_outputs: list[dict[str, Any]] = []
    pos_scores = p4.StreamingScoreAccumulator(seed=101)
    blank_scores = p4.StreamingScoreAccumulator(seed=102)
    target_scores = p4.StreamingScoreAccumulator(seed=103)
    sample_device = cfg["device"] if str(cfg["device"]).startswith("cuda") else None
    progress_path = out_dir / "chunk_progress.jsonl"

    try:
        with progress_path.open("w", encoding="utf-8") as progress_fh:
            for seg_token in cfg["segments"]:
                seg_id, mesh_path, spec = _resolve_segment_mesh_path(seg_token, cfg, download_root=dl_dir)
                mesh = tifxyz.read_tifxyz(mesh_path)
                u_range = _resolve_u_range(seg_id, spec, cfg)
                v_range = (float(cfg["v_min"]), float(cfg["v_max"]))
                bounds = p4.slice_mesh_uv_bounds(
                    mesh, u_range=u_range, v_range=v_range, z_range=(z_lo, z_hi)
                )
                if bounds is None:
                    seg_reports.append({"segment_id": seg_id, "skipped": True, "reason": "outside_137keV_z_slab"})
                    continue

                chunks = p4.iter_node_chunks(
                    bounds,
                    effective_stride=mesh.stride,
                    max_chunk_px=int(cfg["max_chunk_px"]),
                    step=int(cfg["step"]),
                )
                cap = cfg.get("max_chunks_per_segment")
                if cap is not None and int(cap) > 0:
                    chunks = chunks[: int(cap)]

                chunk_entries: list[dict[str, Any]] = []
                for idx, nb in enumerate(chunks):
                    res = p4.render_dual_energy_surface_chunk(
                        mesh,
                        vol_78,
                        vol_137,
                        transform_78_to_137=tf,
                        node_bounds=nb,
                        step=int(cfg["step"]),
                        refine_2d_flow=bool(cfg["refine_2d_flow"]),
                        device=sample_device,
                    )
                    sub = res["subtraction"]
                    valid = res["valid_mask"]
                    chunk_name = f"{seg_id}_chunk{idx:03d}"

                    if valid.any():
                        # O(1)-RAM exact moments + unbiased reservoir over ALL untruncated valid pixels
                        abs_z_vals = np.abs(sub["z_map"][valid])
                        if spec is not None and spec.role == "positive_control":
                            pos_scores.add(abs_z_vals)
                        else:
                            target_scores.add(abs_z_vals)
                            blank_scores.add(abs_z_vals)

                    for chan_key, map_key in (
                        ("de_fe_cu_78gt137", "fe_cu_blind_u8"),
                        ("de_hg_pb_kedge_137gt78", "hg_pb_kedge_blind_u8"),
                        ("de_abs_z", "abs_z_blind_u8"),
                    ):
                        meta = p4.export_blind_linear_map(
                            sub[map_key],
                            blind_dir,
                            mesh_name=chunk_name,
                            channel=chan_key,
                            pixel_um=res["pixel_um"],
                            volume_ids=("20260411134726", "20260323153942"),
                            side="recto",
                            write_tiff=bool(cfg["write_tiff"]),
                        )
                        exported_outputs.append(meta)

                    entry = {
                        "chunk_index": idx,
                        "node_bounds": list(nb),
                        "shape_hw": res["shape_hw"],
                        "pixel_um": res["pixel_um"],
                        "one_cm_px": res["one_cm_px"],
                        "flow_alignment": res["flow_alignment"],
                        "metrics": sub["metrics"],
                        "top_clusters": sub["clusters"][:5],
                    }
                    chunk_entries.append(entry)
                    progress_fh.write(
                        json.dumps(
                            {
                                "segment_id": seg_id,
                                "role": spec.role if spec is not None else "custom",
                                **entry,
                            }
                        )
                        + "\n"
                    )
                    progress_fh.flush()
                    del res, sub
                    gc.collect()

                seg_reports.append(
                    {
                        "segment_id": seg_id,
                        "role": spec.role if spec is not None else "custom",
                        "u_range": list(u_range),
                        "z_range_2p4um": [z_lo, z_hi],
                        "num_chunks": len(chunk_entries),
                        "chunks": chunk_entries,
                    }
                )
    finally:
        vol_78.close()
        vol_137.close()

    calibration = None
    if pos_scores and blank_scores:
        calibration = p4.calibrate_streaming_controls(
            pos_scores,
            blank_scores,
            target_acc=target_scores if target_scores else None,
        )

    report = {
        "sample_id": p4.ALLOWED_SAMPLE_ID,
        "mode": "micro_dual_energy",
        "volumes": ["20260411134726", "20260323153942"],
        "z_range_2p4um": [z_lo, z_hi],
        "transform": tf.metadata(),
        "calibration": calibration,
        "chunk_progress_jsonl": str(progress_path),
        "segments": seg_reports,
        "num_exported_maps": len(exported_outputs),
    }
    report_path = out_dir / "micro_dual_energy_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "mode": "micro_dual_energy",
        "report_path": str(report_path),
        "volumes": ["20260411134726", "20260323153942"],
        "transforms": [tf.metadata()],
        "outputs": exported_outputs,
        "calibration": calibration,
    }


def _summarize_thin_ink_prob(prob_u8: np.ndarray, valid_mask: np.ndarray) -> dict[str, Any]:
    """Summarize calibrated thin-ink probability map on valid pixels without thresholding away data."""
    valid = np.asarray(valid_mask, dtype=bool)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {
            "valid_px": 0,
            "prob_mean": 0.0,
            "prob_p95": 0.0,
            "prob_p99": 0.0,
            "prob_max": 0.0,
            "share_p_ge_05": 0.0,
            "share_p_ge_07": 0.0,
            "argmax_yx": None,
        }
    prob_f = prob_u8.astype(np.float32) / 255.0
    vals = prob_f[valid]
    masked_prob = np.where(valid, prob_f, -1.0)
    peak_y, peak_x = np.unravel_index(int(np.argmax(masked_prob)), masked_prob.shape)
    return {
        "valid_px": n_valid,
        "prob_mean": round(float(vals.mean()), 6),
        "prob_p95": round(float(np.percentile(vals, 95)), 6),
        "prob_p99": round(float(np.percentile(vals, 99)), 6),
        "prob_max": round(float(vals.max()), 6),
        "share_p_ge_05": round(float((vals >= 0.5).mean()), 6),
        "share_p_ge_07": round(float((vals >= 0.7).mean()), 6),
        "argmax_yx": [int(peak_y), int(peak_x)],
    }


def _run_native_surface_sweep(
    cfg: dict[str, Any],
    *,
    open_volume: VolumeOpener,
    mode_name: str,
    target_volume_id: str,
    default_z_range_2p4um: tuple[int, int],
) -> dict[str, Any]:
    p4.validate_paris4_only(cfg["scroll"], volume_id=target_volume_id)
    spec_vol = p4.PARIS4_VOLUMES[target_volume_id]
    zarr_level = spec_vol.validate_level(int(cfg.get("zarr_level", 0)))

    out_dir = Path(cfg["out_dir"]) / mode_name
    blind_dir = out_dir / "blind_maps"
    diag_dir = out_dir / "diagnostics_NOT_FOR_BLIND"
    dl_dir = Path(cfg["out_dir"]) / "_mesh_cache"
    blind_dir.mkdir(parents=True, exist_ok=True)
    if cfg["save_diagnostic_stretched"] and not cfg.get("skip_topo_maps", False):
        diag_dir.mkdir(parents=True, exist_ok=True)

    mesh_space = str(cfg["mesh_space"])
    p4.validate_paris4_only(cfg["scroll"], volume_id=mesh_space)
    tf: p4.VolumeTransform3D | None = None
    if mesh_space != target_volume_id:
        tf = p4.get_paris4_transform(
            mesh_space,
            target_volume_id,
            transform_json_path=cfg.get("transform_json"),
            fetch_tps=bool(cfg.get("fetch_tps")),
        )

    z_filter: tuple[int, int] | None = None
    if mesh_space == "20260411134726":
        z_lo = int(cfg["z_min"]) if cfg["z_min"] is not None else default_z_range_2p4um[0]
        z_hi = int(cfg["z_max"]) if cfg["z_max"] is not None else default_z_range_2p4um[1]
        z_filter = (z_lo, z_hi)
    elif cfg["z_min"] is not None or cfg["z_max"] is not None:
        shape_z = p4.PARIS4_VOLUMES[mesh_space].shape_zyx[0]
        z_filter = (
            int(cfg["z_min"]) if cfg["z_min"] is not None else 0,
            int(cfg["z_max"]) if cfg["z_max"] is not None else shape_z,
        )

    reader: dict[str, Any] | None = None
    if cfg.get("thin_ink_checkpoint") is not None:
        ckpt_path = Path(cfg["thin_ink_checkpoint"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Thin-ink checkpoint not found: {ckpt_path}")
        expected_sha = cfg.get("checkpoint_sha256")
        verified_sha = p4.validate_thin_ink_checkpoint_firewall(
            ckpt_path, expected_sha256=expected_sha
        )
        load_kw: dict[str, Any] = {"device": str(cfg["device"])}
        if cfg.get("weight_key"):
            load_kw["prefer_container"] = str(cfg["weight_key"])
        reader = vr.load_flat_model(ckpt_path, verified_sha, **load_kw)

    open_cfg = {**cfg, "_active_zarr_level": zarr_level}
    vol = open_volume(target_volume_id, open_cfg)
    seg_reports: list[dict[str, Any]] = []
    exported_outputs: list[dict[str, Any]] = []
    pos_scores_by_side: dict[str, p4.StreamingScoreAccumulator] = {
        "recto": p4.StreamingScoreAccumulator(seed=201),
        "verso": p4.StreamingScoreAccumulator(seed=202),
    }
    blank_scores_by_side: dict[str, p4.StreamingScoreAccumulator] = {
        "recto": p4.StreamingScoreAccumulator(seed=203),
        "verso": p4.StreamingScoreAccumulator(seed=204),
    }
    ink_pos_by_side: dict[str, p4.StreamingScoreAccumulator] = {
        "recto": p4.StreamingScoreAccumulator(seed=301),
        "verso": p4.StreamingScoreAccumulator(seed=302),
    }
    ink_blank_by_side: dict[str, p4.StreamingScoreAccumulator] = {
        "recto": p4.StreamingScoreAccumulator(seed=303),
        "verso": p4.StreamingScoreAccumulator(seed=304),
    }
    thin_ink_chunk_rank: list[dict[str, Any]] = []
    sample_device = cfg["device"] if str(cfg["device"]).startswith("cuda") else None
    layer_voxel_um = spec_vol.pixel_um_at_level(zarr_level)
    skip_topo = bool(cfg.get("skip_topo_maps", False))
    progress_path = out_dir / "chunk_progress.jsonl"
    t_start = time.perf_counter()

    try:
        with progress_path.open("w", encoding="utf-8") as progress_fh:
            for seg_token in cfg["segments"]:
                seg_id, mesh_path, spec = _resolve_segment_mesh_path(seg_token, cfg, download_root=dl_dir)
                mesh = tifxyz.read_tifxyz(mesh_path)
                u_range = _resolve_u_range(seg_id, spec, cfg)
                v_range = (float(cfg["v_min"]), float(cfg["v_max"]))
                bounds = p4.slice_mesh_uv_bounds(
                    mesh, u_range=u_range, v_range=v_range, z_range=z_filter
                )
                if bounds is None:
                    seg_reports.append(
                        {"segment_id": seg_id, "skipped": True, "reason": f"outside_{mode_name}_z_slab"}
                    )
                    continue

                pyramid_scale = float(1 << zarr_level)
                eff_stride = (
                    mesh.stride * (tf.affine.isotropic_scale if tf is not None else 1.0)
                ) / pyramid_scale
                chunks = p4.iter_node_chunks(
                    bounds,
                    effective_stride=eff_stride,
                    max_chunk_px=int(cfg["max_chunk_px"]),
                    step=int(cfg["step"]),
                )
                cap = cfg.get("max_chunks_per_segment")
                if cap is not None and int(cap) > 0:
                    chunks = chunks[: int(cap)]

                chunk_entries: list[dict[str, Any]] = []
                for idx, nb in enumerate(chunks):
                    side_metrics: dict[str, Any] = {}
                    first_side = cfg["sides"][0]
                    first_samp = p4.sample_native_surface_chunk(
                        mesh,
                        vol,
                        target_volume_id=target_volume_id,
                        mesh_volume_id=mesh_space,
                        zarr_level=zarr_level,
                        transform_to_target=tf,
                        node_bounds=nb,
                        side=first_side,
                        z_half_layers=int(cfg["z_half_layers"]),
                        layer_step=float(cfg["layer_step"]),
                        step=int(cfg["step"]),
                        device=sample_device,
                    )

                    for side in cfg["sides"]:
                        if side == first_side:
                            samp = first_samp
                        else:
                            # Symmetric offsets [-H..+H] along -normal are bit-exact Z-reversal of +normal;
                            # materialize contiguous copy so downstream torch.from_numpy never sees negative strides.
                            samp = {
                                **first_samp,
                                "stack": np.ascontiguousarray(first_samp["stack"][::-1]),
                                "side": side,
                                "normal_sign": -int(first_samp["normal_sign"]),
                                "normals": -first_samp["normals"],
                            }

                        valid = samp["valid"]
                        chunk_name = f"{seg_id}_chunk{idx:03d}"
                        topo_metrics: dict[str, Any] | None = None

                        if not skip_topo:
                            topo = p4.compute_microtopography_maps(
                                samp["stack"], valid, offsets=samp["offsets"]
                            )
                            topo_metrics = topo["metrics"]
                            if valid.any():
                                # O(1)-RAM exact moments + unbiased reservoir per side separately
                                tz = topo["topo_anomaly_z"][valid]
                                if spec is not None and spec.role == "positive_control":
                                    pos_scores_by_side[side].add(tz)
                                else:
                                    blank_scores_by_side[side].add(tz)

                            for chan_key, map_key in (
                                ("topo_anomaly", "topo_blind_u8"),
                                ("micro_relief", "relief_blind_u8"),
                                ("surface_roughness", "roughness_blind_u8"),
                                ("raw_surface_linear", "raw_surface_linear_u8"),
                            ):
                                meta = p4.export_blind_linear_map(
                                    topo[map_key],
                                    blind_dir,
                                    mesh_name=chunk_name,
                                    channel=chan_key,
                                    pixel_um=samp["pixel_um"],
                                    volume_ids=(target_volume_id,),
                                    side=side,
                                    write_tiff=bool(cfg["write_tiff"]),
                                )
                                exported_outputs.append(meta)

                            if cfg["save_diagnostic_stretched"]:
                                diag_path = diag_dir / f"{chunk_name}__{side}__DIAGNOSTIC_STRETCHED.png"
                                Image.fromarray(
                                    topo["raw_surface_diagnostic_stretched_u8"], mode="L"
                                ).save(diag_path, format="PNG")
                            del topo
                        else:
                            mid = int(samp["stack"].shape[0]) // 2
                            sl = samp["stack"][max(0, mid - 1) : min(samp["stack"].shape[0], mid + 2)]
                            raw_lin = np.where(
                                valid, np.rint(np.clip(sl.astype(np.float32).mean(axis=0), 0.0, 255.0)), 0
                            ).astype(np.uint8)
                            meta = p4.export_blind_linear_map(
                                raw_lin,
                                blind_dir,
                                mesh_name=chunk_name,
                                channel="raw_surface_linear",
                                pixel_um=samp["pixel_um"],
                                volume_ids=(target_volume_id,),
                                side=side,
                                write_tiff=bool(cfg["write_tiff"]),
                            )
                            exported_outputs.append(meta)

                        thin_ink_z_meta: dict[str, Any] | None = None
                        thin_ink_metrics: dict[str, Any] | None = None
                        if reader is not None and valid.any():
                            prob_u8, thin_ink_z_meta = _score_optional_thin_ink(
                                samp["stack"],
                                valid,
                                offsets_vox=samp["offsets"],
                                pixel_um=samp["pixel_um"],
                                layer_voxel_um=layer_voxel_um,
                                reader=reader,
                                cfg=cfg,
                            )
                            thin_ink_metrics = _summarize_thin_ink_prob(prob_u8, valid)
                            prob_vals = prob_u8[valid].astype(np.float32) / 255.0
                            if spec is not None and spec.role == "positive_control":
                                ink_pos_by_side[side].add(prob_vals)
                            else:
                                ink_blank_by_side[side].add(prob_vals)
                            thin_ink_chunk_rank.append(
                                {
                                    "segment_id": seg_id,
                                    "role": spec.role if spec is not None else "custom",
                                    "chunk_index": idx,
                                    "side": side,
                                    "node_bounds": list(nb),
                                    "shape_hw": samp["shape_hw"],
                                    "pixel_um": samp["pixel_um"],
                                    **thin_ink_metrics,
                                    "depth_in_bounds": thin_ink_z_meta["depth_in_bounds"],
                                }
                            )
                            meta = p4.export_blind_linear_map(
                                prob_u8,
                                blind_dir,
                                mesh_name=chunk_name,
                                channel="thin_ink_detector",
                                pixel_um=samp["pixel_um"],
                                volume_ids=(target_volume_id,),
                                side=side,
                                write_tiff=bool(cfg["write_tiff"]),
                            )
                            exported_outputs.append(meta)

                        side_metrics[side] = {
                            "normal_sign": samp["normal_sign"],
                            "shape_hw": samp["shape_hw"],
                            "pixel_um": samp["pixel_um"],
                            "one_cm_px": samp["one_cm_px"],
                            "metrics": topo_metrics,
                            "thin_ink_metrics": thin_ink_metrics,
                            "thin_ink_z_meta": thin_ink_z_meta,
                        }

                        ink_str = (
                            f" ink_p99={thin_ink_metrics['prob_p99']:.3f} "
                            f"ink_max={thin_ink_metrics['prob_max']:.3f} "
                            f"p>=0.5={thin_ink_metrics['share_p_ge_05']:.4f}"
                            if thin_ink_metrics is not None and "prob_p99" in thin_ink_metrics
                            else ""
                        )
                        topo_str = (
                            f" topo_p99={topo_metrics['topo_z_p99']:.2f}"
                            if topo_metrics is not None and "topo_z_p99" in topo_metrics
                            else f" valid_px={topo_metrics.get('valid_px', 0)}"
                            if topo_metrics is not None
                            else ""
                        )
                        print(
                            f"[paris4-title-hunt] {mode_name} L={zarr_level} {seg_id} "
                            f"chunk={idx + 1}/{len(chunks)} side={side} hw={samp['shape_hw']}"
                            f"{topo_str}{ink_str} elapsed={time.perf_counter() - t_start:.1f}s",
                            flush=True,
                        )

                    del first_samp
                    gc.collect()
                    chunk_entry = {"chunk_index": idx, "node_bounds": list(nb), "sides": side_metrics}
                    chunk_entries.append(chunk_entry)
                    progress_fh.write(
                        json.dumps(
                            {
                                "segment_id": seg_id,
                                "role": spec.role if spec is not None else "custom",
                                **chunk_entry,
                            }
                        )
                        + "\n"
                    )
                    progress_fh.flush()

                seg_reports.append(
                    {
                        "segment_id": seg_id,
                        "role": spec.role if spec is not None else "custom",
                        "u_range": list(u_range),
                        "z_filter": list(z_filter) if z_filter is not None else None,
                        "num_chunks": len(chunk_entries),
                        "chunks": chunk_entries,
                    }
                )
    finally:
        vol.close()

    calibration_by_side: dict[str, Any] = {}
    for side in cfg["sides"]:
        if pos_scores_by_side[side] and blank_scores_by_side[side]:
            calibration_by_side[side] = p4.calibrate_streaming_controls(
                pos_scores_by_side[side],
                blank_scores_by_side[side],
            )
    calibration = calibration_by_side if calibration_by_side else None

    thin_ink_cal_by_side: dict[str, Any] = {}
    for side in cfg["sides"]:
        if ink_pos_by_side[side] and ink_blank_by_side[side]:
            thin_ink_cal_by_side[side] = p4.calibrate_streaming_controls(
                ink_pos_by_side[side],
                ink_blank_by_side[side],
            )
    thin_ink_calibration = thin_ink_cal_by_side if thin_ink_cal_by_side else None

    thin_ink_chunk_rank.sort(
        key=lambda r: (r["share_p_ge_05"], r["prob_p99"], r["prob_max"]), reverse=True
    )

    z_half_um = round(float(cfg["z_half_layers"]) * float(cfg["layer_step"]) * layer_voxel_um, 3)
    report = {
        "sample_id": p4.ALLOWED_SAMPLE_ID,
        "mode": mode_name,
        "volume": target_volume_id,
        "zarr_level": zarr_level,
        "layer_voxel_um": round(layer_voxel_um, 6),
        "mesh_space": mesh_space,
        "sides": list(cfg["sides"]),
        "z_half_layers": int(cfg["z_half_layers"]),
        "layer_step": float(cfg["layer_step"]),
        "z_span_um": [-z_half_um, z_half_um],
        "step": int(cfg["step"]),
        "skip_topo_maps": skip_topo,
        "transform": tf.metadata() if tf is not None else None,
        "calibration": calibration,
        "thin_ink_calibration": thin_ink_calibration,
        "chunk_progress_jsonl": str(progress_path),
        "top_thin_ink_chunks": thin_ink_chunk_rank[:50],
        "segments": seg_reports,
        "num_exported_maps": len(exported_outputs),
    }
    report_path = out_dir / f"{mode_name}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "mode": mode_name,
        "report_path": str(report_path),
        "volumes": [target_volume_id],
        "transforms": [tf.metadata()] if tf is not None else [],
        "outputs": exported_outputs,
        "calibration": calibration,
        "thin_ink_calibration": thin_ink_calibration,
    }


def _run_native_1p1um_topo(
    cfg: dict[str, Any],
    *,
    open_volume: VolumeOpener,
) -> dict[str, Any]:
    return _run_native_surface_sweep(
        cfg,
        open_volume=open_volume,
        mode_name="native_1p1um_topo",
        target_volume_id="20260608103018",
        default_z_range_2p4um=p4.PARIS4_HIGHRES_Z_RANGE_2P4UM,
    )


def _run_native_2p4um_argus(
    cfg: dict[str, Any],
    *,
    open_volume: VolumeOpener,
) -> dict[str, Any]:
    return _run_native_surface_sweep(
        cfg,
        open_volume=open_volume,
        mode_name="native_2p4um_argus",
        target_volume_id="20260411134726",
        default_z_range_2p4um=p4.PARIS4_FULL_TITLE_Z_RANGE_2P4UM,
    )


def run_job(
    cfg: dict[str, Any],
    *,
    volume_opener: VolumeOpener | None = None,
) -> dict[str, Any]:
    """Execute one or all PHercParis4 physics batteries and emit a prize-compliant receipt."""
    t0 = time.perf_counter()
    p4.validate_paris4_only(cfg["scroll"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    opener = volume_opener if volume_opener is not None else _default_open_paris4_volume

    mode = str(cfg["mode"])
    modes = (
        ["macro_dual_energy", "micro_dual_energy", "native_1p1um_topo"]
        if mode == "all"
        else [mode]
    )

    stage_results: dict[str, Any] = {}
    all_vols: list[str] = []
    all_tfs: list[dict[str, Any]] = []
    all_outputs: list[dict[str, Any]] = []
    calibrations: dict[str, Any] = {}
    thin_ink_calibrations: dict[str, Any] = {}

    for sub_mode in modes:
        if sub_mode == "macro_dual_energy":
            res = _run_macro_dual_energy(cfg, open_volume=opener)
        elif sub_mode == "micro_dual_energy":
            res = _run_micro_dual_energy(cfg, open_volume=opener)
        elif sub_mode == "native_1p1um_topo":
            res = _run_native_1p1um_topo(cfg, open_volume=opener)
        elif sub_mode == "native_2p4um_argus":
            res = _run_native_2p4um_argus(cfg, open_volume=opener)
        else:
            raise ValueError(f"Unknown mode {sub_mode!r}")
        stage_results[sub_mode] = res
        for vid in res.get("volumes", []):
            if vid not in all_vols:
                all_vols.append(vid)
        all_tfs.extend(res.get("transforms", []))
        all_outputs.extend(res.get("outputs", []))
        if res.get("calibration") is not None:
            calibrations[sub_mode] = res["calibration"]
        if res.get("thin_ink_calibration") is not None:
            thin_ink_calibrations[sub_mode] = res["thin_ink_calibration"]

    extra_meta: dict[str, Any] = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "zarr_level": int(cfg.get("zarr_level", 0)),
        "stage_reports": {k: v["report_path"] for k, v in stage_results.items()},
    }
    if thin_ink_calibrations:
        extra_meta["thin_ink_calibrations"] = thin_ink_calibrations

    receipt = p4.build_paris4_provenance_receipt(
        mode=mode,
        volume_ids=all_vols,
        segments=cfg["segments"],
        transforms=all_tfs,
        outputs=all_outputs,
        calibration=calibrations if calibrations else None,
        extra=extra_meta,
    )
    receipt_path = out_dir / "paris4_provenance_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    (out_dir / "DONE").write_text(f"OK {receipt_path.name}\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = _merge_config(args)
    receipt = run_job(cfg)
    print(
        f"[paris4-title-hunt] mode={receipt['mode']} volumes={len(receipt['volumes'])} "
        f"outputs={len(receipt['outputs'])} wall={receipt['extra']['wall_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
