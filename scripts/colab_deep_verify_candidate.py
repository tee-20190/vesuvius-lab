"""Step 3B Candidate Deep-Zoom & Prize-Verification Runner (100% programmatic, prize-compliant).

Given a hot candidate HerculeX ``tifxyz`` piece surfaced by Step 3 hunting on an unread scroll:

  1. Validates scroll/volume eligibility via ``vesuvius_lab.catalog`` (hard-blocking non-prize
     2.4 um rescans) and strictly hashes every file of ``--tifxyz-dir`` via ``tifxyz.load_verified``.
  2. Resolves either explicit ``--roi u0,u1,v0,v1`` or auto-centers an exact ``4 cm^2`` ROI box
     using the scroll's exact voxel spacing.
  3. **Dense Depth Autofocus & Far Off-Sheet Negative Controls (INVARIANTS.md 5b):** sweeps
     ``--depth-shifts`` (default ``-6,-4,-2,-1,0,1,2,4,6``) plus ``--off-sheet-shifts``
     (default ``-20,20``) across BOTH ``+n`` and ``-n`` faces, producing a quantitative depth
     response curve, FWHM, face-asymmetry ratio, and on-to-off-sheet ratio.
  4. **Full Multi-Family Verification with Dihedral TTA (4x/8x):** runs up to 6 models across 4
     independent families — Family A (``argus_v3``, ``argus_v3_ik_clean``, ``reader_v3``),
     Family B (``ink_8um_v8in``), Family C (``hecate_9_6um``), and Family D
     (``studio_softloss_20261023``, strictly excluded from ``PHerc0841``) — on peak face,
     reversed face, and far off-sheet decoy.
  5. **Orthogonal CT Cross-Section Proof:** extracts ``U-depth`` and ``V-depth`` CT slices cutting
     through the top ink peaks showing the fitted mesh centerline (``dz=0``) vs physical papyrus
     sheet and air gaps.
  6. **Blinded Review Pack (INVARIANTS.md 5c):** exports anonymized, shuffled grayscale PNG panels
     sharing one identical mask footprint + separate sealed ``blind_key.json`` and SHA-256
     ``blind_commitment.json`` with zero leakage.

Locally on Windows, ``--dry-run`` validates prize eligibility, computes exact ``4 cm^2`` pixel
dimensions from voxel spacing, and prints the execution plan without importing PyTorch or S3.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    import colab_blackwell_baseline as baseline

    from vesuvius_lab import (
        benchmark,
        deep_verify,
        diverse_models,
        hunt_state,
        hunter,
        storage,
        tifxyz,
    )
    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import flat_inference as fi
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_deep_verify_candidate.py` from the repo root after "
        "`pip install --no-deps -e .`\n"
        f"({exc})"
    ) from exc

S3_OPTIONS = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}


def _normalize_dash_value_args(
    argv: list[str] | None, flags: tuple[str, ...]
) -> list[str]:
    """Rewrite ``['--face', '-n']`` -> ``['--face=-n']`` so argparse accepts leading-dash values."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in flags and i + 1 < len(tokens):
            out.append(f"{tok}={tokens[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scroll", required=True, help="Prize-eligible scroll ID (e.g. PHerc0846A, PHerc0175A)")
    p.add_argument("--track", choices=("first_letters", "grand_prize"), default="first_letters")
    p.add_argument("--tifxyz-dir", type=Path, required=True, help="Exported HerculeX tifxyz piece folder")
    p.add_argument("--face", choices=("+n", "-n"), required=True, help="Candidate normal polarity to verify")
    p.add_argument(
        "--normal-convention",
        choices=("col_cross_row", "row_cross_col"),
        default="col_cross_row",
        help="Normal cross-product order matching Step 3A hunter (default: col_cross_row)",
    )
    p.add_argument(
        "--pixel-convention",
        choices=("node", "center"),
        default="node",
        help="Pixel-grid alignment (default: node for HerculeX pieces)",
    )
    p.add_argument(
        "--roi",
        default=None,
        help="Optional explicit pixel ROI 'u0,u1,v0,v1' (row0,row1,col0,col1); auto-centered on peak 4 cm^2 box if omitted",
    )
    p.add_argument(
        "--hunt-summary",
        type=Path,
        default=None,
        help=(
            "Optional Step 3A hunt summary.json for strict custody binding "
            "(verifies scroll, volume, piece, face, mesh SHA-256, conventions, and locks ROI)"
        ),
    )
    p.add_argument(
        "--candidate-id",
        default=None,
        help="Optional candidate_id inside --hunt-summary when multiple hits share (piece, face)",
    )
    p.add_argument(
        "--expected-mesh-sha256",
        default=None,
        help="Optional expected SHA-256 content_sha256 of --tifxyz-dir; hard-fails on mismatch",
    )
    p.add_argument(
        "--require-locked-roi",
        action="store_true",
        help="Refuse silent ROI auto-centering; requires explicit --roi or --hunt-summary binding",
    )
    p.add_argument(
        "--positive-panel",
        type=Path,
        action="append",
        default=[],
        help="Optional unmarked known-writing probability panel (.npy/.tif/.png) for blinded review pack (repeatable)",
    )
    p.add_argument(
        "--blank-paper-panel",
        type=Path,
        action="append",
        default=[],
        help="Optional unmarked verified blank-papyrus probability panel (.npy/.tif/.png) for blinded review pack (repeatable)",
    )
    p.add_argument("--target-area-cm2", type=float, default=4.0, help="Target physical ROI area in cm^2 (default: 4.0)")
    p.add_argument(
        "--depth-shifts",
        default=",".join(str(s) for s in deep_verify.DEFAULT_ON_SHEET_SHIFTS),
        help="Comma-separated dense on-sheet depth shifts in voxels (default: -6,-4,-2,-1,0,1,2,4,6)",
    )
    p.add_argument(
        "--off-sheet-shifts",
        default=",".join(str(s) for s in deep_verify.DEFAULT_OFF_SHEET_SHIFTS),
        help="Comma-separated far off-sheet negative-control depth shifts in voxels (default: -20,20)",
    )
    p.add_argument(
        "--models",
        default=",".join(deep_verify.ALL_VERIFICATION_MODELS),
        help=(
            "Comma-separated verification models (default: all 6 across 4 families: "
            "argus_v3,argus_v3_ik_clean,reader_v3,hecate_9_6um,ink_8um_v8in,studio_softloss_20261023)"
        ),
    )
    p.add_argument(
        "--no-studio",
        action="store_true",
        help="Exclude studio_softloss_20261023 (run the core 5 MIT models only)",
    )
    p.add_argument(
        "--tta",
        type=int,
        choices=deep_verify.DIHEDRAL_TTA_CHOICES,
        default=4,
        help="Dihedral TTA factor for full multi-family ROI verification (1, 2, 4, or 8; default: 4)",
    )
    p.add_argument(
        "--sweep-all-models",
        action="store_true",
        help="Run all selected models (including v8in/studio) at every shift of the depth sweep",
    )
    p.add_argument("--hecate-stride", type=int, default=32)
    p.add_argument("--hecate-batch-size", type=int, default=32)
    p.add_argument("--v8in-stride", type=int, default=21)
    p.add_argument("--v8in-batch-size", type=int, default=32)
    p.add_argument("--studio-stride", type=int, default=48)
    p.add_argument("--studio-batch-size", type=int, default=8)
    p.add_argument("--panel-px", type=int, default=1024, help="Blinded panel square size in pixels")
    p.add_argument("--blind-seed", type=int, default=None, help="Optional RNG seed for blinded IDs (default: cryptographic)")
    p.add_argument("--diverse-registry", type=Path, default=Path("configs/models/diverse_ensemble_v1.json"))
    p.add_argument("--benchmark-manifest", type=Path, default=Path("configs/benchmarks/cross_scroll_v2/manifest.json"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument(
        "--prefetch-workers",
        type=int,
        default=cs.DEFAULT_PREFETCH_WORKERS,
        help=f"Concurrent S3 chunk prefetch worker threads (default: {cs.DEFAULT_PREFETCH_WORKERS})",
    )
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--min-free-gb", type=float, default=15.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--zip", action="store_true")
    return p.parse_args(
        _normalize_dash_value_args(argv, ("--face", "--depth-shifts", "--off-sheet-shifts"))
    )


def _make_unet_predict_tta(entry: dict[str, Any], device: Any, tta: int):
    """Wrap a Family A U-Net with dihedral TTA supporting 1, 2, 4, and 8."""
    import torch
    import torch.nn.functional as F

    model, amp_dtype = entry["model"], entry["amp_dtype"]
    use_autocast = bool(entry["info"]["autocast_enabled"])

    def forward(batch):
        logits = model(batch).float()
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"{entry['name']}: model produced non-finite logits")
        probs = logits.sigmoid_()
        if probs.shape[-2:] != batch.shape[-2:]:
            probs = F.interpolate(probs, size=batch.shape[-2:], mode="bilinear", align_corners=False)
        return probs

    def predict(batch: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(batch).to(device, non_blocking=device.type == "cuda")
        with torch.inference_mode(), torch.autocast(device.type, dtype=amp_dtype, enabled=use_autocast):
            out = deep_verify.dihedral_tta_average(forward, tensor, tta)[:, 0].float().cpu().numpy()
        if not np.isfinite(out).all():
            raise RuntimeError(f"{entry['name']}: non-finite probabilities after TTA average")
        return out

    return predict


def build_verification_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate all inputs and build the deterministic Step 3B plan (zero PyTorch, zero network)."""
    if int(args.prefetch_workers) < 1:
        raise ValueError("--prefetch-workers must be >= 1")
    target = deep_verify.resolve_prize_scroll_target(args.scroll, track=args.track)
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    bench_manifest, freeze = benchmark.load_frozen_manifest(args.benchmark_manifest)

    raw_models = [m.strip() for m in str(args.models).split(",") if m.strip()]
    if args.no_studio:
        raw_models = [m for m in raw_models if m != "studio_softloss_20261023"]
    models = deep_verify.validate_models_for_scroll(raw_models, target["sample_id"])

    # Verify every requested model is pinned in the registry / frozen manifest
    for m in models:
        diverse_models.get_model_spec(
            div_reg, m, allow_optional_verifiers=(target["sample_id"] != "PHerc0841")
        )
        if m in deep_verify.UNET_VERIFICATION_MODELS and m not in bench_manifest["checkpoints"]:
            raise ValueError(f"Family A checkpoint {m!r} missing from {args.benchmark_manifest}")

    on_shifts = deep_verify.parse_int_list(args.depth_shifts)
    off_shifts = deep_verify.parse_int_list(args.off_sheet_shifts)
    depth_plan = deep_verify.build_depth_sampling_plan(on_shifts, off_shifts, window_depth=24)
    target_box = deep_verify.compute_target_box_px(target["pixel_size_um"], args.target_area_cm2)
    roi_parsed = deep_verify.parse_roi_spec(args.roi) if args.roi is not None else None
    custody_binding: dict[str, Any] | None = None
    mesh_provenance: dict[str, Any] | None = None

    tifxyz_info: dict[str, Any] = {"folder": str(args.tifxyz_dir), "exists": args.tifxyz_dir.is_dir()}
    if args.tifxyz_dir.is_dir():
        verified = tifxyz.load_verified(args.tifxyz_dir, tifxyz.folder_sha256(args.tifxyz_dir))
        mesh = verified.mesh
        # Bug B fix: validate scroll/volume/spacing provenance in meta.json BEFORE prize_validated or S3!
        mesh_provenance = deep_verify.validate_mesh_target_provenance(mesh.meta, target)
        if args.expected_mesh_sha256 is not None:
            exp_sha = str(args.expected_mesh_sha256).strip().lower()
            if verified.content_sha256.lower() != exp_sha:
                raise ValueError(
                    f"Mesh content_sha256 mismatch: got {verified.content_sha256}, "
                    f"expected --expected-mesh-sha256 {exp_sha}"
                )
        if args.hunt_summary is not None:
            custody_binding = deep_verify.validate_hunt_handoff(
                args.hunt_summary,
                target=target,
                piece_name=args.tifxyz_dir.name,
                face=args.face,
                mesh_content_sha256=verified.content_sha256,
                normal_convention=args.normal_convention,
                pixel_convention=args.pixel_convention,
                explicit_roi=roi_parsed,
                candidate_id=args.candidate_id,
            )
            roi_parsed = tuple(int(v) for v in custody_binding["locked_roi"])
        h_px, w_px = mesh.pixel_shape
        if args.pixel_convention == "center":
            h_px, w_px = max(1, h_px - 1), max(1, w_px - 1)
        if roi_parsed is not None:
            roi_parsed = deep_verify.validate_roi_bounds((h_px, w_px), roi_parsed)
        tifxyz_info.update(
            {
                "piece": args.tifxyz_dir.name,
                "content_sha256": verified.content_sha256,
                "file_sha256": verified.file_sha256,
                "provenance": mesh_provenance,
                "grid_shape": list(mesh.grid_shape),
                "pixel_shape": [int(h_px), int(w_px)],
                "stride": float(mesh.stride),
                "valid_nodes": int(mesh.valid.sum()),
            }
        )
    elif args.expected_mesh_sha256 is not None or args.hunt_summary is not None:
        raise ValueError(
            f"Custody verification requires an existing --tifxyz-dir, not found: {args.tifxyz_dir}"
        )

    if args.require_locked_roi and roi_parsed is None:
        raise ValueError(
            "--require-locked-roi forbids silent ROI auto-centering; pass explicit --roi or --hunt-summary"
        )

    # Validate external blinded control panels up front (rejects missing files & colored overlays)
    ext_positive = [Path(p) for p in (args.positive_panel or [])]
    ext_blank = [Path(p) for p in (args.blank_paper_panel or [])]
    for ext_p in (*ext_positive, *ext_blank):
        deep_verify.load_external_blind_panel(ext_p)

    families = sorted(
        {
            diverse_models.get_model_spec(
                div_reg, m, allow_optional_verifiers=(target["sample_id"] != "PHerc0841")
            )["family"]
            for m in models
        }
    )

    return {
        "mode": "step3b_deep_verify_dry_run" if args.dry_run else "step3b_deep_verify",
        "prize_validated": True,
        "target": target,
        "benchmark_freeze_digest": freeze["freeze_digest"],
        "tifxyz": tifxyz_info,
        "custody_binding": custody_binding,
        "roi_locked": roi_parsed is not None,
        "face": args.face,
        "opposite_face": "-n" if args.face == "+n" else "+n",
        "normal_convention": args.normal_convention,
        "pixel_convention": args.pixel_convention,
        "target_box": target_box,
        "roi": list(roi_parsed) if roi_parsed is not None else "auto_center_on_peak",
        "external_blind_controls": {
            "positive_panels": [str(p) for p in ext_positive],
            "blank_paper_panels": [str(p) for p in ext_blank],
        },
        "models": models,
        "families": families,
        "tta": int(args.tta),
        "prefetch_workers": int(args.prefetch_workers),
        "depth_plan": {
            "window_depth": depth_plan["window_depth"],
            "on_sheet_shifts": depth_plan["on_sheet_shifts"],
            "off_sheet_shifts": depth_plan["off_sheet_shifts"],
            "is_single_contiguous_slab": depth_plan["is_single_contiguous_slab"],
            "total_layers_sampled": depth_plan["total_layers_sampled"],
            "num_bands": len(depth_plan["bands"]),
        },
        "blinded_panel_px": int(args.panel_px),
    }


def _extract_shift_window(
    band_stacks: list[np.ndarray],
    band_measured: list[np.ndarray],
    depth_plan: dict[str, Any],
    shift: int,
) -> tuple[np.ndarray, np.ndarray]:
    info = depth_plan["shift_slices"][int(shift)]
    b = int(info["band_index"])
    s0, s1 = int(info["start"]), int(info["stop"])
    return band_stacks[b][s0:s1], band_measured[b][s0:s1]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_verification_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    if not args.tifxyz_dir.is_dir():
        raise SystemExit(f"--tifxyz-dir does not exist: {args.tifxyz_dir}")

    baseline.check_workstation_guard()
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Step 3B deep verification requires a CUDA GPU.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)
    target = plan["target"]
    um = float(target["pixel_size_um"])
    models = list(plan["models"])
    print(
        f"[deep-verify] {target['sample_id']} ({target['volume_id']}, {um} um) | "
        f"piece={args.tifxyz_dir.name} face={args.face} | models={models} tta={args.tta} | GPU={live_gpu}",
        flush=True,
    )

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    piece_slug = args.tifxyz_dir.name
    run_id = baseline.validate_run_id(
        args.run_id
        or f"verify-{target['sample_id']}-{piece_slug}-{args.face.replace('+', 'pos').replace('-', 'neg')}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )
    out_root = args.out_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    ct_cache = args.ct_cache_dir.resolve() / target["sample_id"]
    baseline.check_target_free_space_before_mkdir([out_root, ckpt_dir, args.ct_cache_dir.resolve()], args.min_free_gb)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()

    # 1. Reload verified mesh & open prize CT volume
    verified_mesh = tifxyz.load_verified(args.tifxyz_dir, tifxyz.folder_sha256(args.tifxyz_dir))
    mesh = verified_mesh.mesh
    h_full, w_full = mesh.pixel_shape
    if args.pixel_convention == "center":
        h_full, w_full = max(1, h_full - 1), max(1, w_full - 1)
    normal_sign = 1 if args.face == "+n" else -1

    ct = cs.open_s3_volume(
        f"{target['uri'].rstrip('/')}/0",
        S3_OPTIONS,
        cache_dir=ct_cache,
        max_cached_chunks=1024,
        prefetch_workers=args.prefetch_workers,
    )
    print(
        f"[deep-verify] Opened prize CT {ct.spec.shape} ({um} um, "
        f"prefetch_workers={args.prefetch_workers})",
        flush=True,
    )

    # 2. Load all selected SHA-256-verified models
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    bench_manifest, _ = benchmark.load_frozen_manifest(args.benchmark_manifest)
    model_args = argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto")

    unet_models: dict[str, dict[str, Any]] = {}
    checkpoint_sha256s: dict[str, str] = {}
    for name in deep_verify.UNET_VERIFICATION_MODELS:
        if name not in models:
            continue
        ck_spec = bench_manifest["checkpoints"][name]
        ck = baseline.fetch_checkpoint(name, ck_spec, ckpt_dir)
        checkpoint_sha256s[name] = str(ck_spec.get("sha256") or deep_verify.sha256_file(ck))
        entry = baseline.load_model(name, ck, bench_manifest, model_args, device)
        entry["batch_size"] = max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict_t1"] = _make_unet_predict_tta(entry, device, tta=1)
        entry["predict_tta"] = _make_unet_predict_tta(entry, device, tta=int(args.tta))
        unet_models[name] = entry

    hecate_model = None
    if "hecate_9_6um" in models:
        spec = diverse_models.get_model_spec(div_reg, "hecate_9_6um")
        checkpoint_sha256s["hecate_9_6um"] = str(spec["sha256"])
        hecate_model = diverse_models.load_hecate(
            diverse_models.fetch_verified_checkpoint(spec, ckpt_dir / "hecate"), device=device
        )

    v8in_model = None
    if "ink_8um_v8in" in models:
        spec = diverse_models.get_model_spec(div_reg, "ink_8um_v8in")
        checkpoint_sha256s["ink_8um_v8in"] = str(spec["sha256"])
        v8in_model = diverse_models.load_v8in(
            diverse_models.fetch_verified_checkpoint(spec, ckpt_dir / "v8in"), device=device
        )

    studio_model = None
    if "studio_softloss_20261023" in models:
        spec = diverse_models.get_model_spec(
            div_reg, "studio_softloss_20261023", allow_optional_verifiers=True
        )
        checkpoint_sha256s["studio_softloss_20261023"] = str(spec["sha256"])
        studio_model = diverse_models.load_studio_softloss(
            diverse_models.fetch_verified_checkpoint(spec, ckpt_dir / "studio_softloss"), device=device
        )

    # 3. Resolve ROI (locked from --roi / --hunt-summary, or auto-centered on peak 4 cm^2 box)
    target_box = deep_verify.compute_target_box_px(um, args.target_area_cm2)
    roi_source = "explicit"
    auto_roi_info: dict[str, Any] | None = None
    if isinstance(plan["roi"], list):
        r0, r1, c0, c1 = deep_verify.validate_roi_bounds(
            (h_full, w_full), tuple(int(v) for v in plan["roi"])
        )
        roi_source = "hunt_summary_locked" if plan.get("custody_binding") else "explicit"
    elif h_full <= target_box["side_px"] and w_full <= target_box["side_px"]:
        r0, r1, c0, c1 = 0, h_full, 0, w_full
        roi_source = "full_piece_fits_target_box"
    else:
        print(
            f"[deep-verify] Auto-centering {args.target_area_cm2:.1f} cm^2 ({target_box['side_px']} px) "
            f"ROI on full piece ({h_full}x{w_full})...",
            flush=True,
        )
        full_patch = tifxyz.pixel_surface(
            mesh,
            (0, h_full),
            (0, w_full),
            normal_convention=args.normal_convention,
            pixel_convention=args.pixel_convention,
            normal_sign=normal_sign,
        )
        offsets_17 = tuple(i - 8.0 for i in range(17))
        io_before_auto = ct.stats()
        t_auto = time.perf_counter()
        full_stack, full_meas = cs.sample_layers(
            ct,
            full_patch.points,
            full_patch.normals,
            full_patch.valid,
            offsets_17,
            tile=256,
            with_support=True,
            prefetch_workers=args.prefetch_workers,
            device=device,
        )
        io_auto = ct.stats_delta(io_before_auto)
        print(
            f"[deep-verify] Auto-ROI CT sampled in {time.perf_counter() - t_auto:.1f}s "
            f"(hit={io_auto['cache_hit_rate']*100:.1f}%, s3={io_auto['remote_fetches']}ch @ "
            f"{io_auto['remote_chunks_per_sec']:.1f} ch/s, {io_auto['remote_mb_per_sec']:.1f} MB/s)",
            flush=True,
        )
        full_valid = full_patch.valid & full_meas.all(axis=0)
        full_stack[:, ~full_valid] = 0
        full_papyrus = hunter.papyrus_continuity_mask(full_stack[6:12], full_valid)
        screen_keys = [k for k in ("argus_v3", "argus_v3_ik_clean") if k in unet_models] or list(unet_models)[:1]
        if screen_keys:
            fwd_l, rev_l = [], []
            for k in screen_keys:
                entry = unet_models[k]
                maps, _ = fi.sliding_window_predict(
                    full_stack,
                    entry["predict_t1"],
                    patch_size=entry["patch_size"],
                    stride=entry["stride"],
                    batch_size=entry["batch_size"],
                    reverse=True,
                    workers=4,
                )
                fwd_l.append(maps["forward"])
                rev_l.append(maps["reverse"])
            u_f = np.mean(fwd_l, axis=0, dtype=np.float32)
            u_r = np.mean(rev_l, axis=0, dtype=np.float32)
            score_map = hunter.cross_architecture_consensus(
                {"unet": u_f}, opposite_maps={"unet": u_r}, valid=full_papyrus
            )["directional"]
        else:
            score_map = full_papyrus.astype(np.float32)
        auto_roi_info = deep_verify.auto_center_roi(
            score_map, full_papyrus, pixel_size_um=um, target_area_cm2=args.target_area_cm2
        )
        r0, r1, c0, c1 = auto_roi_info["roi"]
        roi_source = "auto_centered_peak"
        print(
            f"[deep-verify] Auto-centered ROI: rows=[{r0},{r1}) cols=[{c0},{c1}) "
            f"({r1-r0}x{c1-c0} px, {auto_roi_info['actual_area_cm2']:.3f} cm^2, "
            f"cov={auto_roi_info['papyrus_coverage']*100:.1f}%)",
            flush=True,
        )

    # 4. Sample ROI CT bands covering dense on-sheet + off-sheet shifts
    on_shifts = deep_verify.parse_int_list(args.depth_shifts)
    off_shifts = deep_verify.parse_int_list(args.off_sheet_shifts)
    depth_plan = deep_verify.build_depth_sampling_plan(on_shifts, off_shifts, window_depth=24)

    roi_patch = tifxyz.pixel_surface(
        mesh,
        (r0, r1),
        (c0, c1),
        normal_convention=args.normal_convention,
        pixel_convention=args.pixel_convention,
        normal_sign=normal_sign,
    )
    band_stacks: list[np.ndarray] = []
    band_measured: list[np.ndarray] = []
    for band in depth_plan["bands"]:
        print(
            f"[deep-verify] Sampling CT band {band['band_index']} "
            f"({band['num_layers']} layers, offsets [{band['min_offset_vox']:+.1f}..{band['max_offset_vox']:+.1f}])...",
            flush=True,
        )
        io_before_band = ct.stats()
        t_band = time.perf_counter()
        st, ms = cs.sample_layers(
            ct,
            roi_patch.points,
            roi_patch.normals,
            roi_patch.valid,
            band["offsets_vox"],
            tile=256,
            with_support=True,
            prefetch_workers=args.prefetch_workers,
            device=device,
        )
        io_band = ct.stats_delta(io_before_band)
        print(
            f"[deep-verify] Band {band['band_index']} CT sampled in {time.perf_counter() - t_band:.1f}s "
            f"(hit={io_band['cache_hit_rate']*100:.1f}%, s3={io_band['remote_fetches']}ch @ "
            f"{io_band['remote_chunks_per_sec']:.1f} ch/s, {io_band['remote_mb_per_sec']:.1f} MB/s)",
            flush=True,
        )
        st[:, ~roi_patch.valid] = 0
        band_stacks.append(st)
        band_measured.append(ms)

    # Nominal on-sheet papyrus mask (from dz=0 or shift closest to 0)
    ref_shift = 0 if 0 in depth_plan["shift_slices"] else min(on_shifts, key=abs)
    ref_sub24, ref_meas24 = _extract_shift_window(band_stacks, band_measured, depth_plan, ref_shift)
    roi_valid_ref = roi_patch.valid & ref_meas24.all(axis=0)
    roi_papyrus = hunter.papyrus_continuity_mask(ref_sub24[9:15], roi_valid_ref)
    if not roi_papyrus.any():
        roi_papyrus = roi_valid_ref.copy()
    print(
        f"[deep-verify] ROI ({r1-r0}x{c1-c0} px): valid={roi_valid_ref.mean()*100:.1f}%, "
        f"papyrus={roi_papyrus.mean()*100:.1f}%",
        flush=True,
    )

    def _run_models_on_sub24(
        sub24: np.ndarray,
        valid_2d: np.ndarray,
        eval_2d: np.ndarray,
        *,
        use_models: list[str],
        tta: int,
        run_opposite: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
        fwd_out: dict[str, np.ndarray] = {}
        opp_out: dict[str, np.ndarray] = {}
        sub24_clean = sub24.copy()
        sub24_clean[:, ~valid_2d] = 0
        sub17 = diverse_models.select_central_layers(sub24_clean, 17, reverse=False)
        pred_key = "predict_t1" if tta == 1 else "predict_tta"

        for mname in deep_verify.UNET_VERIFICATION_MODELS:
            if mname not in use_models or mname not in unet_models:
                continue
            entry = unet_models[mname]
            maps, _ = fi.sliding_window_predict(
                sub17,
                entry[pred_key],
                patch_size=entry["patch_size"],
                stride=entry["stride"],
                batch_size=entry["batch_size"],
                reverse=run_opposite,
                workers=4,
            )
            fwd_out[mname] = maps["forward"]
            if run_opposite:
                opp_out[mname] = maps["reverse"]

        common_support = np.asarray(valid_2d, dtype=bool).copy()
        if "hecate_9_6um" in use_models and hecate_model is not None:
            fwd_out["hecate_9_6um"], hc_cov_f = diverse_models.predict_hecate(
                hecate_model,
                sub24_clean,
                src_spacing_um=um,
                valid_mask=valid_2d,
                eval_mask=eval_2d,
                reverse=False,
                stride=args.hecate_stride,
                batch_size=args.hecate_batch_size,
                precision="bf16",
                tta=tta,
            )
            common_support &= np.asarray(hc_cov_f, dtype=bool)
            if run_opposite:
                opp_out["hecate_9_6um"], hc_cov_r = diverse_models.predict_hecate(
                    hecate_model,
                    sub24_clean,
                    src_spacing_um=um,
                    valid_mask=valid_2d,
                    eval_mask=eval_2d,
                    reverse=True,
                    stride=args.hecate_stride,
                    batch_size=args.hecate_batch_size,
                    precision="bf16",
                    tta=tta,
                )
                common_support &= np.asarray(hc_cov_r, dtype=bool)

        if "ink_8um_v8in" in use_models and v8in_model is not None:
            fwd_out["ink_8um_v8in"], v8_cov_f = diverse_models.predict_v8in(
                v8in_model,
                sub24_clean,
                valid_mask=valid_2d,
                eval_mask=eval_2d,
                reverse=False,
                stride=args.v8in_stride,
                batch_size=args.v8in_batch_size,
                tta=tta,
            )
            common_support &= np.asarray(v8_cov_f, dtype=bool)
            if run_opposite:
                opp_out["ink_8um_v8in"], v8_cov_r = diverse_models.predict_v8in(
                    v8in_model,
                    sub24_clean,
                    valid_mask=valid_2d,
                    eval_mask=eval_2d,
                    reverse=True,
                    stride=args.v8in_stride,
                    batch_size=args.v8in_batch_size,
                    tta=tta,
                )
                common_support &= np.asarray(v8_cov_r, dtype=bool)

        if "studio_softloss_20261023" in use_models and studio_model is not None:
            fwd_out["studio_softloss_20261023"], st_cov_f = diverse_models.predict_studio_softloss(
                studio_model,
                sub24_clean,
                valid_mask=valid_2d,
                eval_mask=eval_2d,
                reverse=False,
                stride=args.studio_stride,
                batch_size=args.studio_batch_size,
                precision="bf16",
                tta=tta,
            )
            common_support &= np.asarray(st_cov_f, dtype=bool)
            if run_opposite:
                opp_out["studio_softloss_20261023"], st_cov_r = diverse_models.predict_studio_softloss(
                    studio_model,
                    sub24_clean,
                    valid_mask=valid_2d,
                    eval_mask=eval_2d,
                    reverse=True,
                    stride=args.studio_stride,
                    batch_size=args.studio_batch_size,
                    precision="bf16",
                    tta=tta,
                )
                common_support &= np.asarray(st_cov_r, dtype=bool)
        return fwd_out, opp_out, common_support

    def _to_families(maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        u_keys = [k for k in deep_verify.UNET_VERIFICATION_MODELS if k in maps]
        if u_keys:
            out["unet"] = np.mean([maps[k] for k in u_keys], axis=0, dtype=np.float32)
        if "hecate_9_6um" in maps:
            out["hecate"] = hunter.calibrate_hecate(maps["hecate_9_6um"])
        if "ink_8um_v8in" in maps:
            out["v8in"] = maps["ink_8um_v8in"]
        if "studio_softloss_20261023" in maps:
            out["studio"] = maps["studio_softloss_20261023"]
        return out

    # 5. Capability (a): Dense Depth Autofocus & Far Off-Sheet Negative Controls
    sweep_models = (
        models
        if args.sweep_all_models
        else [m for m in ("argus_v3", "argus_v3_ik_clean", "reader_v3", "hecate_9_6um") if m in models]
    ) or models
    depth_curve: list[dict[str, Any]] = []
    print(
        f"\n[deep-verify] Running dense depth sweep over {depth_plan['all_shifts']} "
        f"(models={sweep_models}, tta=1)...",
        flush=True,
    )
    for shift in depth_plan["all_shifts"]:
        sub24, meas24 = _extract_shift_window(band_stacks, band_measured, depth_plan, shift)
        valid_s = roi_patch.valid & meas24.all(axis=0)
        is_off = shift in off_shifts
        f_maps, o_maps, sweep_support = _run_models_on_sub24(
            sub24, valid_s, roi_papyrus, use_models=sweep_models, tta=1, run_opposite=True
        )
        pt = deep_verify.summarize_depth_point(
            shift,
            is_off,
            ct_mid=sub24[12],
            valid_mask=sweep_support,
            papyrus_mask=roi_papyrus & sweep_support,
            face_maps=_to_families(f_maps),
            opp_maps=_to_families(o_maps),
        )
        depth_curve.append(pt)
        tag = "OFF" if is_off else "ON "
        print(
            f"  [dz={shift:+3d} {tag}] dir_fwd={pt['directional_mean_fwd']:.4f} "
            f"(>=0.30: {pt['directional_frac_ge_030_fwd']*100:5.2f}%) | "
            f"dir_opp={pt['directional_mean_opp']:.4f} | CT={pt['mean_ct']:5.1f} (air={pt['air_frac']*100:4.1f}%)",
            flush=True,
        )

    depth_analysis = deep_verify.analyze_depth_response(depth_curve)
    peak_shift = int(depth_analysis["peak_shift_vox"])
    off_pts = [p for p in depth_curve if p["is_off_sheet"]]
    best_off_pt = max(
        off_pts,
        key=lambda p: (int(p["valid_px"]) > 0, float(p["air_frac"]), -float(p["mean_ct"])),
    )
    best_off_shift = int(best_off_pt["shift_vox"])
    deep_verify.save_depth_curve_plot(
        run_dir / "visuals" / "depth_autofocus_curve.png", depth_curve, depth_analysis
    )
    (run_dir / "depth_curve.json").write_text(
        json.dumps({"analysis": depth_analysis, "curve": depth_curve}, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[deep-verify] Autofocus peak dz={peak_shift:+d} vox | face_ratio={depth_analysis['face_asymmetry_ratio']}x | "
        f"on/off={depth_analysis['on_to_off_sheet_ratio']}x | FWHM={depth_analysis['fwhm_vox']} vox | "
        f"off-sheet decoy dz={best_off_shift:+d} (air={best_off_pt['air_frac']*100:.1f}%)",
        flush=True,
    )

    # 6. Capability (b): Full Multi-Family Verification with Dihedral TTA at Peak + Reversed + Off-Sheet
    print(
        f"\n[deep-verify] Running FULL {len(models)}-model verification with {args.tta}x TTA "
        f"at peak dz={peak_shift:+d} (+ reversed face) and off-sheet dz={best_off_shift:+d}...",
        flush=True,
    )
    peak_sub24, peak_meas24 = _extract_shift_window(band_stacks, band_measured, depth_plan, peak_shift)
    peak_valid = roi_patch.valid & peak_meas24.all(axis=0)
    peak_papyrus = hunter.papyrus_continuity_mask(peak_sub24[9:15], peak_valid)
    if not peak_papyrus.any():
        peak_papyrus = roi_papyrus.copy()

    fwd_models, opp_models, peak_support = _run_models_on_sub24(
        peak_sub24, peak_valid, peak_papyrus, use_models=models, tta=int(args.tta), run_opposite=True
    )
    peak_papyrus = peak_papyrus & peak_support

    off_sub24, off_meas24 = _extract_shift_window(band_stacks, band_measured, depth_plan, best_off_shift)
    off_valid = roi_patch.valid & off_meas24.all(axis=0)
    off_models, _, off_support = _run_models_on_sub24(
        off_sub24, off_valid, peak_papyrus, use_models=models, tta=int(args.tta), run_opposite=False
    )
    if (peak_papyrus & off_support).any():
        peak_papyrus = peak_papyrus & off_support

    mm = deep_verify.compute_multimodel_summary(
        fwd_models, opp_models, off_models, peak_papyrus, pixel_size_um=um
    )
    cons_fwd = mm["arrays"]["consensus_fwd"]["directional"]
    cons_geom_fwd = mm["arrays"]["consensus_fwd"]["geom_consensus"]
    cons_opp = mm["arrays"]["consensus_opp"]["directional"]
    cons_geom_opp = mm["arrays"]["consensus_opp"]["geom_consensus"]
    cons_off = mm["arrays"]["consensus_off"]["geom_consensus"] if mm["arrays"]["consensus_off"] else None

    deep_verify.save_multimodel_contact_sheet(
        run_dir / "visuals" / "multimodel_contact_sheet.png",
        ct_mid=peak_sub24[12],
        valid=peak_papyrus,
        fwd_models=fwd_models,
        consensus_fwd=cons_fwd,
        consensus_opp=cons_opp,
        consensus_off=cons_off,
        pixel_size_um=um,
        panel_px=512,
    )
    renders_dir = run_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    for mname, arr in fwd_models.items():
        baseline.save_tiff(renders_dir / f"{piece_slug}_{mname}_peak_dz{peak_shift:+d}.tif", arr)
    baseline.save_tiff(renders_dir / f"{piece_slug}_consensus_directional_peak_dz{peak_shift:+d}.tif", cons_fwd)
    baseline.save_tiff(renders_dir / f"{piece_slug}_consensus_opposite_dz{peak_shift:+d}.tif", cons_opp)
    if cons_off is not None:
        baseline.save_tiff(renders_dir / f"{piece_slug}_consensus_offsheet_dz{best_off_shift:+d}.tif", cons_off)

    # 7. Capability (c): Orthogonal CT Cross-Section Proof through top ink peaks
    peak_band_idx = int(depth_plan["shift_slices"][peak_shift]["band_index"])
    peak_band = depth_plan["bands"][peak_band_idx]
    peaks = deep_verify.find_peak_ink_locations(cons_fwd, peak_papyrus, num_peaks=3, min_separation_px=128)
    cross_section_reports: list[dict[str, Any]] = []
    for pidx, pk in enumerate(peaks, start=1):
        sec = deep_verify.extract_orthogonal_cross_sections(
            band_stacks[peak_band_idx],
            peak_band["offsets_vox"],
            peak_row=pk["row"],
            peak_col=pk["col"],
            consensus_hw=cons_fwd,
            papyrus_mask=peak_papyrus,
        )
        png_name = f"ct_cross_section_peak{pidx}.png"
        deep_verify.save_cross_section_proof(
            run_dir / "visuals" / png_name,
            sec,
            peak_shift_vox=float(peak_shift),
            off_sheet_shifts=off_shifts,
        )
        cross_section_reports.append(
            {
                "peak_rank": pidx,
                "row": pk["row"],
                "col": pk["col"],
                "piece_row": int(r0 + pk["row"]),
                "piece_col": int(c0 + pk["col"]),
                "smoothed_signal": pk["smoothed_signal"],
                "sheet_ridge_vox": sec["sheet_ridge_vox"],
                "sheet_ridge_ct": sec["sheet_ridge_ct"],
                "air_gap_offsets_count": len(sec["air_gap_offsets_vox"]),
                "visual": f"visuals/{png_name}",
            }
        )

    # 8. Capability (d): Blinded Review Pack (INVARIANTS.md 5c — zero leakage)
    blind_panels: list[dict[str, Any]] = [
        {
            "condition": "real_peak_face",
            "model_or_ensemble": "multi_family_directional_consensus",
            "prob_map": cons_fwd,
            "extra": {"face": args.face, "shift_vox": peak_shift},
        },
        {
            "condition": "real_peak_face",
            "model_or_ensemble": "multi_family_geom_consensus",
            "prob_map": cons_geom_fwd,
            "extra": {"face": args.face, "shift_vox": peak_shift},
        },
        {
            "condition": "reversed_face",
            "model_or_ensemble": "multi_family_directional_consensus",
            "prob_map": cons_opp,
            "extra": {"face": plan["opposite_face"], "shift_vox": peak_shift},
        },
        {
            "condition": "reversed_face",
            "model_or_ensemble": "multi_family_geom_consensus",
            "prob_map": cons_geom_opp,
            "extra": {"face": plan["opposite_face"], "shift_vox": peak_shift},
        },
    ]
    if cons_off is not None:
        blind_panels.append(
            {
                "condition": "off_sheet_decoy",
                "model_or_ensemble": "multi_family_geom_consensus",
                "prob_map": cons_off,
                "extra": {"face": args.face, "shift_vox": best_off_shift},
            }
        )
    fam_fwd = mm["arrays"]["family_fwd"]
    fam_opp = mm["arrays"]["family_opp"]
    fam_off = mm["arrays"]["family_off"]
    for fam_name in sorted(fam_fwd):
        blind_panels.append(
            {
                "condition": "real_peak_face",
                "model_or_ensemble": f"family_{fam_name}",
                "prob_map": fam_fwd[fam_name],
                "extra": {"face": args.face, "shift_vox": peak_shift},
            }
        )
    if "unet" in fam_opp:
        blind_panels.append(
            {
                "condition": "reversed_face",
                "model_or_ensemble": "family_unet",
                "prob_map": fam_opp["unet"],
                "extra": {"face": plan["opposite_face"], "shift_vox": peak_shift},
            }
        )
    if "unet" in fam_off:
        blind_panels.append(
            {
                "condition": "off_sheet_decoy",
                "model_or_ensemble": "family_unet",
                "prob_map": fam_off["unet"],
                "extra": {"face": args.face, "shift_vox": best_off_shift},
            }
        )
    for pos_idx, pos_path in enumerate(args.positive_panel or [], start=1):
        blind_panels.append(
            {
                "condition": "known_writing_positive",
                "model_or_ensemble": f"external_positive_{pos_idx}",
                "prob_map": deep_verify.load_external_blind_panel(Path(pos_path)),
                "extra": {"source_file": Path(pos_path).name},
            }
        )
    for blk_idx, blk_path in enumerate(args.blank_paper_panel or [], start=1):
        blind_panels.append(
            {
                "condition": "verified_blank_paper",
                "model_or_ensemble": f"external_blank_paper_{blk_idx}",
                "prob_map": deep_verify.load_external_blind_panel(Path(blk_path)),
                "extra": {"source_file": Path(blk_path).name},
            }
        )

    blind_info = deep_verify.build_blinded_review_pack(
        run_dir,
        panels=blind_panels,
        shown_mask=peak_papyrus,
        pixel_size_um=um,
        panel_px=int(args.panel_px),
        seed=args.blind_seed,
        write_zip=True,
        metadata={
            "run_id": run_id,
            "scroll": target["sample_id"],
            "volume_id": target["volume_id"],
            "piece": piece_slug,
            "mesh_content_sha256": verified_mesh.content_sha256,
            "roi": [int(r0), int(r1), int(c0), int(c1)],
            "face": args.face,
            "peak_shift_vox": peak_shift,
            "off_sheet_shift_vox": best_off_shift,
        },
    )
    blind_check = deep_verify.verify_blinded_review_pack(
        Path(blind_info["bundle_zip"]),
        key_path=Path(blind_info["key_path"]),
        commitment_path=Path(blind_info["commitment_path"]),
    )
    assert blind_check["ok"]

    # 9. Write final summary.json (keeping blind_key strictly separate!)
    ct_io_summary = ct.stats()
    ct.close()
    provenance = hunt_state.collect_run_provenance(checkpoint_sha256s=checkpoint_sha256s)
    summary = {
        "run_id": run_id,
        "git_commit_sha": provenance["git_commit_sha"],
        "git_dirty": provenance["git_dirty"],
        "checkpoint_sha256s": provenance["checkpoint_sha256s"],
        "verdict_passed": False,  # Depth control automated; full verdict requires blind human review
        "depth_control_passed": bool(depth_analysis["depth_control_passed"]),
        "mode": "step3b_deep_verify",
        "gpu": live_gpu,
        "wall_seconds": round(time.perf_counter() - t_wall, 1),
        "finished_utc": datetime.now(UTC).isoformat(),
        "prefetch_workers": int(args.prefetch_workers),
        "ct_io_stats": ct_io_summary,
        "target": target,
        "custody_binding": plan.get("custody_binding"),
        "mesh": {
            "piece": piece_slug,
            "folder": str(args.tifxyz_dir),
            "content_sha256": verified_mesh.content_sha256,
            "file_sha256": verified_mesh.file_sha256,
            "provenance": plan["tifxyz"].get("provenance"),
            "grid_shape": list(mesh.grid_shape),
            "pixel_shape": [int(h_full), int(w_full)],
            "stride": float(mesh.stride),
        },
        "conventions": {
            "face": args.face,
            "opposite_face": plan["opposite_face"],
            "normal_convention": args.normal_convention,
            "pixel_convention": args.pixel_convention,
        },
        "roi": {
            "source": roi_source,
            "bounds": [int(r0), int(r1), int(c0), int(c1)],
            "height_px": int(r1 - r0),
            "width_px": int(c1 - c0),
            "actual_area_cm2": round(float((r1 - r0) * (c1 - c0) * (um * 1e-4) ** 2), 6),
            "target_box": target_box,
            "auto_center_details": auto_roi_info,
            "papyrus_coverage": round(float(peak_papyrus.mean()), 6),
        },
        "models_verified": models,
        "families_verified": mm["families_present"],
        "tta": int(args.tta),
        "depth_autofocus": depth_analysis,
        "off_sheet_decoy_shift_vox": best_off_shift,
        "multimodel_summary": {
            "models": mm["models"],
            "pairwise_corr_forward": mm["pairwise_corr_forward"],
            "consensus": mm["consensus"],
        },
        "cross_sections": cross_section_reports,
        "blinded_review": {
            "panel_count": blind_info["panel_count"],
            "bundle_zip": Path(blind_info["bundle_zip"]).name,
            "bundle_sha256": blind_info["bundle_sha256"],
            "manifest_sha256": blind_info["manifest_sha256"],
            "key_sha256": blind_info["key_sha256"],
            "key_file": "blind_key.json (SEALED — separate from blinded_review.zip)",
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 84, flush=True)
    print(
        f"STEP 3B DEEP VERIFY COMPLETE: {target['sample_id']} / {piece_slug} ({args.face}) "
        f"| peak dz={peak_shift:+d} | depth_pass={depth_analysis['depth_control_passed']}",
        flush=True,
    )
    print(
        f"  Consensus: dir={mm['consensus']['directional_forward']['mean']:.4f} "
        f"(opp={mm['consensus']['directional_opposite']['mean']:.4f}) | "
        f"strokes={mm['consensus']['stroke_components']} "
        f"(coherence={mm['consensus']['stroke_coherence']:.2f}) | "
        f"blinded_panels={blind_info['panel_count']}",
        flush=True,
    )
    if args.zip:
        # Standalone blinded review ZIP (ZERO key leakage!) beside the full verification ZIP
        blind_pub_zip = out_root / f"{run_id}_blinded_review.zip"
        shutil.copy2(Path(blind_info["bundle_zip"]), blind_pub_zip)

        zpath = out_root / f"{run_id}_deep_verify.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            for f in sorted(run_dir.rglob("*")):
                if f.is_file():
                    zf.write(f, f"{run_id}/{f.relative_to(run_dir).as_posix()}")
        print(f"ZIP (full):    {zpath} ({zpath.stat().st_size / 1e6:.2f} MB)", flush=True)
        print(f"ZIP (blinded): {blind_pub_zip} ({blind_pub_zip.stat().st_size / 1e6:.2f} MB)", flush=True)
    print("=" * 84, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
