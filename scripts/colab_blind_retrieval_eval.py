"""Blind Known-Writing Retrieval Benchmark Runner (Colab GPU + local CPU ``--dry-run``).

Runs the **EXACT** Step 3A/3B hunter **100% blind** (zero reference-mesh or ink-label input
during HerculeX unwrapping, Stage A 17-layer screening, or Stage B multi-family ranking), PLUS
runs a deterministic seeded sample of Stage A *rejected* pieces through Stage B to measure what
Stage A misses.

ONLY AFTER all blind unwrapping and candidate ranking finish does Phase 2 download the pinned
reference meshes & ink/supervision labels to compute:
  1. Stage A & Stage B survival of known-writing windows and pieces (+ miss rate from the
     seeded Stage A rejected sample).
  2. Verified blank-papyrus promotions per cm^2 searched (against BOTH ``supervised_blank_cm2``
     and honest ``locked_core_cm2`` / ``nominal_readable_cm2``).
  3. Per-model pixel AUC / recall / blank-FPR / air-FPR strictly over each model's own evaluated
     support mask, partitioned cleanly into **zero-exposure** vs **exposed** families.
  4. A **100% unmarked** grayscale blinded review pack (zero green outlines, identical mask
     footprint, separate sealed ``blind_key.json`` + SHA-256 ``blind_commitment.json``).

Default development target: ``PHerc0841 U5`` (``rows-0055-0067``, ``--z-center 15616``).
Sealed fresh holdout scroll ``PHerc1447`` is hard-blocked unless a verified ``--freeze-manifest``
is explicitly supplied.
"""

from __future__ import annotations

import argparse
import json
import os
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
    import colab_hunt_scroll as hunt_runner

    from vesuvius_lab import (
        benchmark,
        deep_verify,
        diverse_models,
        hunt_state,
        hunter,
        retrieval_eval,
        storage,
        tifxyz,
    )
    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import flat_inference as fi
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_blind_retrieval_eval.py` from the repo root after "
        "`pip install --no-deps -e .`\n"
        f"({exc})"
    ) from exc

S3_OPTIONS = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}


def _normalize_dash_value_args(argv: list[str] | None, flags: tuple[str, ...]) -> list[str]:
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
    p.add_argument(
        "--scroll",
        default="PHerc0841",
        help="Development or frozen-holdout scroll ID (default: PHerc0841; PHerc1447 requires --freeze-manifest)",
    )
    p.add_argument("--volume-id", default=None, help="Optional volume ID override")
    p.add_argument("--volume-uri", default=None, help="Optional S3 OME-Zarr URI override")
    p.add_argument("--pixel-size-um", type=float, default=None, help="Optional voxel spacing override")
    p.add_argument(
        "--z-center",
        type=int,
        default=None,
        help="Target native Z center for single HerculeX unit (default: 15616 on PHerc0841 U5)",
    )
    p.add_argument("--unit-rows", type=int, default=12)
    p.add_argument("--normal-convention", choices=("col_cross_row", "row_cross_col"), default="col_cross_row")
    p.add_argument("--benchmark-manifest", type=Path, default=Path("configs/benchmarks/cross_scroll_v2/manifest.json"))
    p.add_argument(
        "--freeze-manifest",
        type=Path,
        default=None,
        help="Required verified manifest with committed FREEZE.json when targeting sealed holdout scroll PHerc1447",
    )
    p.add_argument(
        "--eval-spec",
        type=Path,
        default=None,
        help="Pre-registered pass/fail spec JSON (auto-loads configs/evals/pherc0841_u5_blind_retrieval_spec.json on PHerc0841)",
    )
    p.add_argument(
        "--published-pred-dir",
        type=Path,
        default=None,
        help="Optional directory with archived published-surface forward TIFFs (e.g. Nov 22 cross_scroll_v2/pred) for dense D1 evaluation",
    )
    p.add_argument(
        "--z-range",
        default=None,
        help="Optional 'z0,z1' native voxel Z band for dense coverage evaluation (defaults to spec u5_z_range or 14208,17024 on PHerc0841)",
    )
    p.add_argument("--diverse-registry", type=Path, default=Path("configs/models/diverse_ensemble_v1.json"))
    p.add_argument("--herculex-root", type=Path, default=Path("/content/HerculeX"))
    p.add_argument("--herculex-data", type=Path, default=Path("/content/herculex_retrieval_data"))
    p.add_argument("--no-auto-fix-nvrtc", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--min-piece-area-cm2", type=float, default=1.0)
    p.add_argument(
        "--min-overlap-piece-area-cm2",
        type=float,
        default=0.10,
        help="Minimum piece area (cm^2) included in post-hoc 3D-bbox overlap discovery across the entire unit",
    )
    p.add_argument("--max-screen-pieces", type=int, default=80)
    p.add_argument("--top-k-deep", type=int, default=10)
    p.add_argument(
        "--rejected-sample-k",
        type=int,
        default=10,
        help="Seeded random sample size of Stage A rejected pieces sent to Stage B to measure misses",
    )
    p.add_argument("--rejected-seed", type=int, default=20261123)
    p.add_argument("--depth-shifts", default="-2,0,2")
    p.add_argument(
        "--include-v8in",
        action="store_true",
        help="Run zero-exposure ink_8um_v8in as a separate diagnostic (never mixed into primary Family A U-Net ranking)",
    )
    p.add_argument(
        "--include-hecate-diagnostic",
        action="store_true",
        help="Run hecate_9_6um strictly quarantined as exposed_dev_diagnostic_only (NEVER used in primary ranking)",
    )
    p.add_argument("--no-v8in", action="store_true", help="Deprecated no-op (v8in is diagnostic opt-in)")
    p.add_argument("--no-hecate", action="store_true", help="Deprecated no-op (hecate is quarantined opt-in)")
    p.add_argument(
        "--include-studio",
        action="store_true",
        help="Include studio_softloss_20261023 as separate diagnostic (strictly blocked on PHerc0841)",
    )
    p.add_argument("--v8in-stride", type=int, default=32)
    p.add_argument("--hecate-stride", type=int, default=32)
    p.add_argument("--hecate-batch-size", type=int, default=32)
    p.add_argument("--studio-stride", type=int, default=48)
    p.add_argument("--studio-batch-size", type=int, default=8)
    p.add_argument("--prefetch-workers", type=int, default=cs.DEFAULT_PREFETCH_WORKERS)
    p.add_argument("--panel-px", type=int, default=512)
    p.add_argument("--blind-seed", type=int, default=None)
    p.add_argument("--max-ref-distance-vox", type=float, default=8.0)
    p.add_argument("--min-free-gb", type=float, default=15.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--zip", action="store_true")
    return p.parse_args(_normalize_dash_value_args(argv, ("--depth-shifts",)))


def _parse_z_range(
    raw: str | None, eval_spec: dict[str, Any] | None, scroll_id: str
) -> tuple[float, float] | None:
    if raw:
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"--z-range must be 'z0,z1', got {raw!r}")
        z0, z1 = float(parts[0]), float(parts[1])
        if z0 >= z1:
            raise ValueError(f"--z-range requires z0 < z1, got {z0}, {z1}")
        return (z0, z1)
    if eval_spec is not None:
        zr = eval_spec.get("u5_z_range") or (eval_spec.get("target") or {}).get("u5_z_range")
        if isinstance(zr, list) and len(zr) == 2:
            return (float(zr[0]), float(zr[1]))
    if str(scroll_id) == "PHerc0841":
        return (14208.0, 17024.0)
    return None


def _resolve_eval_spec(args: argparse.Namespace, scroll_id: str) -> tuple[Path | None, dict[str, Any] | None, str | None]:
    spec_path = args.eval_spec
    if spec_path is None and str(scroll_id) == "PHerc0841":
        default_spec = Path("configs/evals/pherc0841_u5_blind_retrieval_spec.json")
        if default_spec.is_file():
            spec_path = default_spec
    if spec_path is None:
        return None, None, None
    spec, digest = retrieval_eval.load_and_verify_eval_spec(spec_path)
    return spec_path, spec, digest


def build_retrieval_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate target, exposure guards, blindness contract, and build plan (zero torch/S3)."""
    if int(args.prefetch_workers) < 1:
        raise ValueError("--prefetch-workers must be >= 1")
    if int(args.max_screen_pieces) < 1 or int(args.top_k_deep) < 1:
        raise ValueError("--max-screen-pieces and --top-k-deep must be >= 1")
    if int(args.rejected_sample_k) < 0:
        raise ValueError("--rejected-sample-k must be >= 0")

    target = retrieval_eval.resolve_retrieval_target(
        args.scroll,
        volume_id=args.volume_id,
        volume_uri=args.volume_uri,
        pixel_size_um=args.pixel_size_um,
        freeze_manifest_path=args.freeze_manifest,
    )
    z_center = args.z_center if args.z_center is not None else target.get("default_z_center")
    shifts = deep_verify.parse_int_list(args.depth_shifts)
    spec_path, eval_spec, spec_sha256 = _resolve_eval_spec(args, target["sample_id"])
    u5_z_range = _parse_z_range(args.z_range, eval_spec, target["sample_id"])

    # Primary ranking uses zero-exposure Family A U-Net ONLY (no geometric Hecate degradation!)
    primary_models = ["argus_v3", "argus_v3_ik_clean", "unet_family_mean"]
    diagnostic_models: list[str] = []
    if args.include_v8in and not args.no_v8in:
        diagnostic_models.append("ink_8um_v8in")
    if args.include_hecate_diagnostic and not args.no_hecate:
        diagnostic_models.append("hecate_9_6um")
    if args.include_studio:
        diagnostic_models.append("studio_softloss_20261023")

    all_models = [*primary_models, *diagnostic_models]
    exposures = retrieval_eval.classify_model_exposures(all_models, target["sample_id"])
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    for m in diagnostic_models:
        diverse_models.get_model_spec(
            div_reg, m, allow_optional_verifiers=(target["sample_id"] != "PHerc0841")
        )
    # Also verify primary Family A models exist in the diverse registry
    for m in ("argus_v3", "argus_v3_ik_clean"):
        diverse_models.get_model_spec(div_reg, m, allow_optional_verifiers=False)

    manifest_path = args.freeze_manifest if args.freeze_manifest is not None else args.benchmark_manifest
    ref_specs = (
        retrieval_eval.load_manifest_reference_specs(manifest_path, target["sample_id"])
        if manifest_path.is_file()
        else []
    )
    return {
        "mode": "blind_retrieval_eval_dry_run" if args.dry_run else "blind_retrieval_eval",
        "target": target,
        "z_center": z_center,
        "u5_z_range": list(u5_z_range) if u5_z_range is not None else None,
        "published_pred_dir": str(args.published_pred_dir) if args.published_pred_dir is not None else None,
        "unit_rows": int(args.unit_rows),
        "normal_convention": args.normal_convention,
        "pixel_convention": "node",
        "eval_spec": (
            {
                "path": str(spec_path),
                "spec_id": eval_spec.get("spec_id") if eval_spec else None,
                "sha256": spec_sha256,
            }
            if spec_path is not None
            else None
        ),
        "blind_contract": {
            "reference_used_during_unwrapping": False,
            "reference_used_during_stage_a": False,
            "reference_used_during_stage_b": False,
            "post_hoc_gt_projection_only": True,
            "pure_blind_top_n_separate_from_post_hoc_overlap": True,
            "opposite_back_face_scored_as_blank_control": True,
            "written_side_blank_fpr_measured_on_scroll": False,
            "primary_ranking_zero_exposure_unet_only": True,
            "blind_review_panels_unmarked_grayscale": True,
        },
        "stage_a_models": ["argus_v3", "argus_v3_ik_clean"],
        "primary_models": primary_models,
        "diagnostic_models": diagnostic_models,
        "quarantined_diagnostic_models": (
            {"hecate_9_6um": "exposed_dev_diagnostic_only"}
            if "hecate_9_6um" in diagnostic_models
            else {}
        ),
        "stage_b_models": all_models,
        "model_exposure": exposures,
        "depth_shifts_vox": shifts,
        "max_screen_pieces": int(args.max_screen_pieces),
        "min_overlap_piece_area_cm2": float(args.min_overlap_piece_area_cm2),
        "top_k_deep": int(args.top_k_deep),
        "rejected_sample_k": int(args.rejected_sample_k),
        "rejected_seed": int(args.rejected_seed),
        "prefetch_workers": int(args.prefetch_workers),
        "post_hoc_reference_segments": [s.get("long_id") or s.get("segment_id") for s in ref_specs],
        "resume": bool(args.resume),
    }


def _download_post_hoc_references(
    ref_specs: list[dict[str, Any]],
    cache_root: Path,
    *,
    target_volume_id: str | None = None,
    published_pred_dir: Path | None = None,
    expected_published_sha256s: dict[str, str] | None = None,
) -> list[retrieval_eval.ReferenceSegmentGT]:
    """Download post-hoc reference meshes & ink/supervision Zarr labels (called ONLY after blind hunt)."""
    import s3fs

    fs = s3fs.S3FileSystem(**S3_OPTIONS)
    cache_root.mkdir(parents=True, exist_ok=True)
    refs: list[retrieval_eval.ReferenceSegmentGT] = []
    for seg in ref_specs:
        long_id = str(seg.get("long_id") or seg["segment_id"])
        seg_short = str(seg.get("segment_id") or long_id.split("-", 1)[0])
        sample_id = str(seg["sample_id"])
        volume_id = str(seg.get("volume_id") or target_volume_id or "")
        mesh_dir = cache_root / long_id / "mesh"
        if not (mesh_dir / "meta.json").is_file():
            mesh_dir.mkdir(parents=True, exist_ok=True)
            s3_mesh_prefix = f"vesuvius-challenge-open-data/{sample_id}/segments/{long_id}/mesh"
            mesh_entries = fs.ls(s3_mesh_prefix, detail=True)
            s3_mesh_subdir = retrieval_eval.select_reference_mesh_subdir(mesh_entries, volume_id)
            for item in fs.ls(s3_mesh_subdir, detail=True):
                if item.get("type") != "file":
                    continue
                remote_path = str(item["name"])
                fname = remote_path.rsplit("/", 1)[-1]
                if fname:
                    fs.get_file(remote_path, str(mesh_dir / fname))
            if not (mesh_dir / "meta.json").is_file():
                raise RuntimeError(
                    f"Downloaded reference mesh dir {s3_mesh_subdir!r} is missing meta.json"
                )
        ref_mesh = tifxyz.read_tifxyz(mesh_dir)
        pub_preds = (
            retrieval_eval.load_published_predictions_dir(
                published_pred_dir,
                sample_id=sample_id,
                segment_short_id=seg_short,
                models=("argus_v3", "argus_v3_ik_clean"),
                expected_sha256s=expected_published_sha256s,
            )
            if published_pred_dir is not None
            else None
        )
        sv_shape = seg.get("surface_volume_shape_zyx")
        if isinstance(sv_shape, (list, tuple)) and len(sv_shape) == 3:
            native_hw = (int(sv_shape[1]), int(sv_shape[2]))
        elif pub_preds:
            first_pub = next(iter(pub_preds.values()))
            native_hw = (int(first_pub.shape[0]), int(first_pub.shape[1]))
        else:
            native_hw = ref_mesh.pixel_shape

        labels_info = seg.get("labels") or {}
        labels_uri = str(labels_info.get("uri", "")).rstrip("/")
        lvl = str((labels_info.get("inventory") or {}).get("level", "2"))
        ink_cache = cache_root / long_id / f"ink_L{lvl}.npy"
        sup_cache = cache_root / long_id / f"sup_L{lvl}.npy"
        if ink_cache.is_file() and sup_cache.is_file():
            ink_lvl = np.load(ink_cache)
            sup_lvl = np.load(sup_cache)
        else:
            ink_lvl = np.asarray(baseline.open_s3_array(f"{labels_uri}/inklabels.zarr", lvl)[:]) > 0
            sup_lvl = np.asarray(baseline.open_s3_array(f"{labels_uri}/supervision.zarr", lvl)[:]) > 0
            np.save(ink_cache, ink_lvl)
            np.save(sup_cache, sup_lvl)

        ink_hw = fi.resample_nearest(ink_lvl.astype(np.uint8), native_hw) > 0
        sup_hw = fi.resample_nearest(sup_lvl.astype(np.uint8), native_hw) > 0
        refs.append(
            retrieval_eval.ReferenceSegmentGT(
                segment_id=long_id,
                mesh=ref_mesh,
                ink_mask_hw=ink_hw,
                supervision_mask_hw=sup_hw,
                published_pred_hw=pub_preds,
            )
        )
    return refs


def _require_zarr_v3() -> str:
    """Fail fast before HerculeX if Zarr v3 is unavailable for sharded label reading."""
    import zarr

    ver = str(getattr(zarr, "__version__", "0"))
    try:
        major = int(ver.split(".", 1)[0])
    except ValueError:
        major = 0
    if major < 3:
        raise SystemExit(
            f"Blind retrieval requires zarr >= 3 for sharded Zarr v3 ink/supervision labels "
            f"(found zarr {ver}); install with `pip install 'zarr>=3'`."
        )
    return ver


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_retrieval_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    baseline.check_workstation_guard()
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")
    _require_zarr_v3()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Blind retrieval benchmark requires a CUDA GPU.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)
    target = plan["target"]
    um = float(target["pixel_size_um"])
    shifts = list(plan["depth_shifts_vox"])
    z_target = plan["z_center"]

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    run_id = baseline.validate_run_id(
        args.run_id or f"blind-retrieval-{target['sample_id']}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )
    out_root = args.out_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    baseline.check_target_free_space_before_mkdir(
        [out_root, ckpt_dir, args.herculex_data.resolve()], args.min_free_gb
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()

    print(
        f"[retrieval] BLIND PHASE START: {target['sample_id']} ({target['volume_id']}, {um} um) | "
        f"z_center={z_target} | models={plan['stage_b_models']} | GPU={live_gpu}",
        flush=True,
    )

    # ======================================================================================
    # PHASE 1: 100% BLIND UNWRAPPING, STAGE A SCREEN, REJECT SAMPLING, AND STAGE B RANKING
    # (Zero reference-mesh or label access anywhere in Phase 1!)
    # ======================================================================================
    ct = cs.open_s3_volume(
        f"{target['uri'].rstrip('/')}/0",
        S3_OPTIONS,
        cache_dir=args.ct_cache_dir.resolve() / target["sample_id"],
        max_cached_chunks=1024,
        prefetch_workers=args.prefetch_workers,
    )

    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    bench_manifest, _ = benchmark.load_frozen_manifest(args.benchmark_manifest)
    model_args = argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    unet_base_batch = 16 if vram_gb >= 20.0 else 8
    unet_workers = max(4, min(8, os.cpu_count() or 4))

    unet_models: dict[str, dict[str, Any]] = {}
    checkpoint_sha256s: dict[str, str] = {}
    for name in ("argus_v3", "argus_v3_ik_clean"):
        ck_spec = bench_manifest["checkpoints"][name]
        ck = baseline.fetch_checkpoint(name, ck_spec, ckpt_dir)
        checkpoint_sha256s[name] = str(ck_spec.get("sha256") or deep_verify.sha256_file(ck))
        entry = baseline.load_model(name, ck, bench_manifest, model_args, device)
        entry["batch_size"] = max(1, min(32, (unet_base_batch * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict"] = baseline.make_predict(entry, device, tta=1)
        unet_models[name] = entry

    v8in_model = None
    if "ink_8um_v8in" in plan["diagnostic_models"]:
        v8_spec = diverse_models.get_model_spec(div_reg, "ink_8um_v8in")
        v8_ck = diverse_models.fetch_verified_checkpoint(v8_spec, ckpt_dir / "v8in")
        checkpoint_sha256s["ink_8um_v8in"] = str(v8_spec["sha256"])
        v8in_model = diverse_models.load_v8in(v8_ck, device=device)

    hecate_model = None
    if "hecate_9_6um" in plan["diagnostic_models"]:
        hc_spec = diverse_models.get_model_spec(div_reg, "hecate_9_6um")
        hc_ck = diverse_models.fetch_verified_checkpoint(hc_spec, ckpt_dir / "hecate")
        checkpoint_sha256s["hecate_9_6um"] = str(hc_spec["sha256"])
        hecate_model = diverse_models.load_hecate(hc_ck, device=device)

    studio_model = None
    if "studio_softloss_20261023" in plan["diagnostic_models"]:
        st_spec = diverse_models.get_model_spec(
            div_reg,
            "studio_softloss_20261023",
            allow_optional_verifiers=(target["sample_id"] != "PHerc0841"),
        )
        st_ck = diverse_models.fetch_verified_checkpoint(st_spec, ckpt_dir / "studio_softloss")
        checkpoint_sha256s["studio_softloss_20261023"] = str(st_spec["sha256"])
        studio_model = diverse_models.load_studio_softloss(st_ck, device=device)

    stage_a_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "A",
            "scorer_version": 3,
            "scroll": target["sample_id"],
            "volume": target["volume_id"],
            "normal_convention": args.normal_convention,
            "pixel_convention": "node",
            "models": ["argus_v3", "argus_v3_ik_clean"],
        }
    )
    stage_b_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "B_retrieval_unet_primary",
            "scorer_version": 3,
            "scroll": target["sample_id"],
            "volume": target["volume_id"],
            "shifts": shifts,
            "primary_models": plan["primary_models"],
            "diagnostic_models": plan["diagnostic_models"],
        }
    )
    store = hunt_state.StageCheckpointStore(
        run_dir, stage_a_fingerprint=stage_a_fp, stage_b_fingerprint=stage_b_fp
    )
    unit_name, exported, _ = hunt_runner._run_herculex_unit(
        args, target, run_dir, z_target, args.herculex_data.resolve(), store
    )
    eligible = [
        e for e in exported if e.get("nominal_readable_cm2", e["approx_area_cm2"]) >= args.min_piece_area_cm2
    ][: args.max_screen_pieces]
    all_overlap_pool = [
        e
        for e in exported
        if e.get("nominal_readable_cm2", e["approx_area_cm2"]) >= args.min_overlap_piece_area_cm2
    ]

    max_shift = max(abs(s) for s in shifts)
    total_depth = 24 + 2 * max_shift
    offsets_all = tuple(i - (total_depth - 1) / 2.0 for i in range(total_depth))
    stage_a_start = max_shift + fi.center_window_start(24, 17)
    offsets_stage_a = offsets_all[stage_a_start : stage_a_start + 17]
    pap_a0 = 9 - fi.center_window_start(24, 17)
    pap_a1 = 15 - fi.center_window_start(24, 17)
    offsets_air_neg = tuple(i - 11.5 - 20.0 for i in range(24))
    offsets_air_pos = tuple(i - 11.5 + 20.0 for i in range(24))
    ref_pixel_shift = 0 if 0 in shifts else min(shifts, key=lambda s: (abs(s), s))

    def _sample_piece(entry: dict[str, Any], offsets: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray] | None:
        mesh = tifxyz.read_tifxyz(Path(entry["folder"]))
        h_px, w_px = mesh.pixel_shape
        patch = tifxyz.pixel_surface(
            mesh, (0, h_px), (0, w_px),
            normal_convention=args.normal_convention, pixel_convention="node", normal_sign=1,
        )
        if float(patch.valid.mean()) < 0.15:
            return None
        stack, measured = cs.sample_layers(
            ct, patch.points, patch.normals, patch.valid, offsets,
            tile=256, with_support=True, prefetch_workers=args.prefetch_workers, device=device,
        )
        valid = patch.valid & measured.all(axis=0)
        stack[:, ~valid] = 0
        return stack, valid

    def _run_unet_models(stack: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        sub17 = stack if stack.shape[0] == 17 else diverse_models.select_central_layers(stack, 17, reverse=False)
        fwd_m, rev_m = {}, {}
        for mname, entry in unet_models.items():
            maps, _ = fi.sliding_window_predict(
                sub17, entry["predict"], patch_size=entry["patch_size"], stride=entry["stride"],
                batch_size=entry["batch_size"], reverse=True, workers=unet_workers,
            )
            fwd_m[mname] = maps["forward"]
            rev_m[mname] = maps["reverse"]
        return fwd_m, rev_m

    def _run_primary_and_diagnostics_dual(
        sub24: np.ndarray, valid_mask: np.ndarray, eval_mask: np.ndarray
    ) -> dict[str, Any]:
        """Run zero-exposure Family A U-Net primary + optional quarantined diagnostics (never mixed!)."""
        fwd_u, rev_u = _run_unet_models(sub24)
        u_pos = np.mean(list(fwd_u.values()), axis=0, dtype=np.float32)
        u_neg = np.mean(list(rev_u.values()), axis=0, dtype=np.float32)
        # Primary ranking & blind panels strictly use zero-exposure Family A U-Net ONLY!
        fam_pos: dict[str, np.ndarray] = {"unet": u_pos}
        fam_neg: dict[str, np.ndarray] = {"unet": u_neg}
        model_fwd: dict[str, np.ndarray] = {**fwd_u, "unet_family_mean": u_pos}
        model_rev: dict[str, np.ndarray] = {**rev_u, "unet_family_mean": u_neg}
        supports_fwd: dict[str, np.ndarray] = {k: eval_mask.copy() for k in model_fwd}
        supports_rev: dict[str, np.ndarray] = {k: eval_mask.copy() for k in model_rev}

        # Optional separate diagnostics (never mixed into primary U-Net ranking or consensus!)
        if v8in_model is not None:
            v8_p, v8_cov_p = diverse_models.predict_v8in(
                v8in_model, sub24, valid_mask=valid_mask, eval_mask=eval_mask,
                reverse=False, stride=args.v8in_stride, batch_size=16,
            )
            v8_n, v8_cov_n = diverse_models.predict_v8in(
                v8in_model, sub24, valid_mask=valid_mask, eval_mask=eval_mask,
                reverse=True, stride=args.v8in_stride, batch_size=16,
            )
            model_fwd["ink_8um_v8in"], model_rev["ink_8um_v8in"] = v8_p, v8_n
            supports_fwd["ink_8um_v8in"] = np.asarray(v8_cov_p, dtype=bool) & eval_mask
            supports_rev["ink_8um_v8in"] = np.asarray(v8_cov_n, dtype=bool) & eval_mask

        if hecate_model is not None:
            hc_p_raw, hc_cov_p = diverse_models.predict_hecate(
                hecate_model, sub24, src_spacing_um=um, valid_mask=valid_mask, eval_mask=eval_mask,
                reverse=False, stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16",
            )
            hc_n_raw, hc_cov_n = diverse_models.predict_hecate(
                hecate_model, sub24, src_spacing_um=um, valid_mask=valid_mask, eval_mask=eval_mask,
                reverse=True, stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16",
            )
            model_fwd["hecate_9_6um"], model_rev["hecate_9_6um"] = hc_p_raw, hc_n_raw
            supports_fwd["hecate_9_6um"] = np.asarray(hc_cov_p, dtype=bool) & eval_mask
            supports_rev["hecate_9_6um"] = np.asarray(hc_cov_n, dtype=bool) & eval_mask

        if studio_model is not None:
            st_p, st_cov_p = diverse_models.predict_studio_softloss(
                studio_model, sub24, valid_mask=valid_mask, eval_mask=eval_mask,
                reverse=False, stride=args.studio_stride, batch_size=args.studio_batch_size, precision="bf16",
            )
            st_n, st_cov_n = diverse_models.predict_studio_softloss(
                studio_model, sub24, valid_mask=valid_mask, eval_mask=eval_mask,
                reverse=True, stride=args.studio_stride, batch_size=args.studio_batch_size, precision="bf16",
            )
            model_fwd["studio_softloss_20261023"], model_rev["studio_softloss_20261023"] = st_p, st_n
            supports_fwd["studio_softloss_20261023"] = np.asarray(st_cov_p, dtype=bool) & eval_mask
            supports_rev["studio_softloss_20261023"] = np.asarray(st_cov_n, dtype=bool) & eval_mask

        primary_support = eval_mask.copy()
        cons_pos = hunter.cross_architecture_consensus(
            fam_pos, opposite_maps=fam_neg, valid=primary_support
        )["directional"].astype(np.float32, copy=False)
        cons_neg = hunter.cross_architecture_consensus(
            fam_neg, opposite_maps=fam_pos, valid=primary_support
        )["directional"].astype(np.float32, copy=False)
        return {
            "fam_pos": fam_pos,
            "fam_neg": fam_neg,
            "model_fwd": model_fwd,
            "model_rev": model_rev,
            "supports_fwd": supports_fwd,
            "supports_rev": supports_rev,
            "common_support": primary_support,
            "cons_pos": cons_pos,
            "cons_neg": cons_neg,
        }

    # Stage A pure-blind screen on top max_screen_pieces
    screen_scores: list[dict[str, Any]] = []
    stage_a_windows: list[dict[str, Any]] = []
    screened_meta_by_piece: dict[str, dict[str, Any]] = {}
    stage_a_papyrus_by_piece: dict[str, np.ndarray] = {}
    skipped_stage_a_pieces: list[dict[str, Any]] = []
    for idx, entry in enumerate(eligible):
        pname = entry["piece"]
        sampled = _sample_piece(entry, offsets_stage_a)
        if sampled is None:
            skipped_stage_a_pieces.append({"piece": pname, "reason": "low_valid_surface"})
            continue
        stack17, valid17 = sampled
        papyrus = hunter.papyrus_continuity_mask(stack17[pap_a0:pap_a1], valid17)
        if float(papyrus.mean()) < 0.10:
            skipped_stage_a_pieces.append({"piece": pname, "reason": "low_papyrus_continuity"})
            continue
        screened_meta_by_piece[pname] = dict(entry)
        stage_a_papyrus_by_piece[pname] = papyrus
        fwd_u, rev_u = _run_unet_models(stack17)
        del stack17
        u_pos = np.mean(list(fwd_u.values()), axis=0, dtype=np.float32)
        u_neg = np.mean(list(rev_u.values()), axis=0, dtype=np.float32)
        c_pos = hunter.rank_piece_candidates(
            pname, "+n", {"unet": u_pos}, {"unet": u_neg}, papyrus,
            pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
        )
        c_neg = hunter.rank_piece_candidates(
            pname, "-n", {"unet": u_neg}, {"unet": u_pos}, papyrus,
            pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
        )
        best_a = max([c.score for c in (*c_pos, *c_neg)], default=0.0)
        screen_scores.append({"piece": pname, "stage_a_score": float(best_a)})
        for c in (*c_pos, *c_neg):
            d = c.to_dict()
            d["eval_support_px"] = int(papyrus[c.y0 : c.y0 + c.size_px, c.x0 : c.x0 + c.size_px].sum())
            stage_a_windows.append(d)
        print(f"  [Blind Stage A {idx+1}/{len(eligible)}] {pname:18s} | score={best_a:5.1f}", flush=True)

    screen_scores.sort(key=lambda r: (-r["stage_a_score"], r["piece"]))
    promoted_names = [r["piece"] for r in screen_scores[: args.top_k_deep]]
    reject_info = retrieval_eval.sample_stage_a_rejects(
        screen_scores, promoted_names, sample_k=args.rejected_sample_k, seed=args.rejected_seed
    )
    eval_queue = [
        *[(p, "promoted") for p in promoted_names],
        *[(p, "rejected_sample") for p in reject_info["sampled_pieces"]],
    ]

    entry_by_name = {e["piece"]: e for e in exported}
    stage_b_promoted_windows: list[dict[str, Any]] = []
    stage_b_rejected_windows: list[dict[str, Any]] = []
    stage_b_windows_by_piece: dict[str, list[dict[str, Any]]] = {}
    piece_maps_cache: dict[str, dict[str, Any]] = {}

    def _evaluate_piece_stage_b(pname: str, entry: dict[str, Any], bucket: str) -> list[dict[str, Any]]:
        """Run deterministic zero-exposure Family A U-Net 3-shift + clean-air Stage B on one piece."""
        sampled = _sample_piece(entry, offsets_all)
        if sampled is None:
            return []
        stack, valid = sampled
        air_candidates: list[tuple[int, np.ndarray, np.ndarray]] = []
        for a_shift, a_offsets in ((-20, offsets_air_neg), (20, offsets_air_pos)):
            a_sampled = _sample_piece(entry, a_offsets)
            if a_sampled is not None:
                air_candidates.append((a_shift, a_sampled[0], a_sampled[1]))
        air_sel = retrieval_eval.select_clean_air_stack(
            air_candidates, max_air_ct=72, min_air_px=1000
        )
        del air_candidates
        print(
            f"\n[retrieval] [Stage B ({bucket})] {unit_name}/{pname} | "
            f"air_shift={air_sel['shift_vox']} ({air_sel['clean_air_px']} clean 24-layer px)",
            flush=True,
        )

        shift_maps: dict[int, dict[str, Any]] = {}
        ref_model_fwd: dict[str, np.ndarray] = {}
        ref_model_rev: dict[str, np.ndarray] = {}
        ref_supports_fwd: dict[str, np.ndarray] = {}
        ref_supports_rev: dict[str, np.ndarray] = {}
        piece_hits: list[dict[str, Any]] = []

        for shift in shifts:
            z0 = max_shift + shift
            sub24 = stack[z0 : z0 + 24]
            papyrus_s = hunter.papyrus_continuity_mask(sub24[9:15], valid)
            if float(papyrus_s.mean()) < 0.05:
                continue

            res = _run_primary_and_diagnostics_dual(sub24, valid, papyrus_s)
            common_support = res["common_support"]
            # Store cached probability maps in float16 (~2x RAM reduction for ~120+ overlap pieces on L4)
            shift_maps[int(shift)] = {
                "cons_pos": res["cons_pos"].astype(np.float16, copy=False),
                "cons_neg": res["cons_neg"].astype(np.float16, copy=False),
                "common_support": common_support,
            }
            if int(shift) == ref_pixel_shift:
                ref_model_fwd = {k: v.astype(np.float16, copy=False) for k, v in res["model_fwd"].items()}
                ref_model_rev = {k: v.astype(np.float16, copy=False) for k, v in res["model_rev"].items()}
                ref_supports_fwd = res["supports_fwd"]
                ref_supports_rev = res["supports_rev"]

            for face, f_fwd, f_opp in (
                ("+n", res["fam_pos"], res["fam_neg"]),
                ("-n", res["fam_neg"], res["fam_pos"]),
            ):
                hits = hunter.rank_piece_candidates(
                    pname, f"{face}@dz{shift:+d}", f_fwd, f_opp, common_support,
                    pixel_size_um=um, target_area_cm2=1.0, max_candidates=6,
                )
                for h_cand in hits:
                    d = h_cand.to_dict()
                    d["unit"] = unit_name
                    d["bucket"] = bucket
                    d["depth_shift_vox"] = int(shift)
                    d["candidate_id"] = f"{unit_name}_{pname}_{face}_dz{shift:+d}_y{h_cand.y0}_x{h_cand.x0}"
                    piece_hits.append(d)

        del stack
        air_res = (
            _run_primary_and_diagnostics_dual(air_sel["stack"], air_sel["valid"], air_sel["air_mask"])
            if air_sel["found"] and air_sel["stack"] is not None and air_sel["valid"] is not None
            else None
        )
        if shift_maps:
            piece_maps_cache[pname] = {
                "bucket": bucket,
                "shift_maps": shift_maps,
                "model_fwd": ref_model_fwd,
                "model_rev": ref_model_rev,
                "model_supports_fwd": ref_supports_fwd,
                "model_supports_rev": ref_supports_rev,
                "air_shift_vox": air_sel["shift_vox"],
                "air_per_shift_clean_px": air_sel["per_shift_clean_air_px"],
                "air_model_fwd": (
                    {k: v.astype(np.float16, copy=False) for k, v in air_res["model_fwd"].items()}
                    if air_res is not None
                    else {}
                ),
                "air_model_rev": (
                    {k: v.astype(np.float16, copy=False) for k, v in air_res["model_rev"].items()}
                    if air_res is not None
                    else {}
                ),
                "air_supports_fwd": air_res["supports_fwd"] if air_res is not None else {},
                "air_supports_rev": air_res["supports_rev"] if air_res is not None else {},
                "air_common_support": (
                    air_res["common_support"] if air_res is not None else np.zeros_like(valid)
                ),
                "air_cons_pos": (
                    air_res["cons_pos"].astype(np.float16, copy=False) if air_res is not None else None
                ),
                "air_cons_neg": (
                    air_res["cons_neg"].astype(np.float16, copy=False) if air_res is not None else None
                ),
            }
        stage_b_windows_by_piece[pname] = piece_hits
        return piece_hits

    for pname, bucket in eval_queue:
        hits = _evaluate_piece_stage_b(pname, entry_by_name[pname], bucket)
        if bucket == "promoted":
            stage_b_promoted_windows.extend(hits)
        else:
            stage_b_rejected_windows.extend(hits)

    # ======================================================================================
    # PHASE 2: POST-HOC REFERENCE PROJECTION, FULL 3D-BBOX OVERLAP DISCOVERY, DENSE D1 TEST,
    #          PER-PATCH SPARSE P1 CHECK, R1 NEGATIVE CONTROLS, SPEC VERDICT, AND >=30-PANEL
    #          100% UNMARKED GRAYSCALE BLINDED REVIEW PACK
    # ======================================================================================
    _, eval_spec, spec_sha256 = _resolve_eval_spec(args, target["sample_id"])
    u5_z_range = _parse_z_range(args.z_range, eval_spec, target["sample_id"])
    expected_pub_shas = (
        ((eval_spec or {}).get("archived_published_predictions") or {}).get("files_sha256")
        if eval_spec is not None
        else None
    )
    manifest_path = args.freeze_manifest if args.freeze_manifest is not None else args.benchmark_manifest
    ref_specs = retrieval_eval.load_manifest_reference_specs(manifest_path, target["sample_id"])
    references = _download_post_hoc_references(
        ref_specs,
        run_dir / "post_hoc_refs",
        target_volume_id=target["volume_id"],
        published_pred_dir=args.published_pred_dir,
        expected_published_sha256s=expected_pub_shas,
    )

    # 2A. Project pure-blind screened pieces first (kept strictly separate from post-hoc overlap!)
    gt_by_piece: dict[str, dict[str, Any]] = {}
    published_prob_by_piece: dict[str, np.ndarray | None] = {}
    screened_pieces_report: list[dict[str, Any]] = []
    for pname, entry in screened_meta_by_piece.items():
        pmesh = tifxyz.read_tifxyz(Path(entry["folder"]))
        pgt = retrieval_eval.project_piece_to_reference_segments(
            pmesh,
            references,
            pixel_convention="node",
            normal_convention=args.normal_convention,
            max_distance_vox=args.max_ref_distance_vox,
        )
        gt_by_piece[pname] = pgt
        published_prob_by_piece[pname] = retrieval_eval.project_published_predictions_to_piece(
            pgt, references, model_key="unet_family_mean"
        )
        ink_px = int(pgt["ink"].sum())
        blank_px = int(pgt["blank_paper"].sum())
        screened_pieces_report.append(
            {
                **entry,
                "matched_segments": pgt["matched_segments"],
                "normal_alignment_cosine": pgt["normal_alignment_cosine"],
                "aligned_face": pgt["aligned_face"],
                "gt_matched_px": int(pgt["matched"].sum()),
                "gt_ink_px": ink_px,
                "gt_blank_px": blank_px,
                "has_known_writing": ink_px >= 200,
            }
        )

    # 2B. Post-hoc 3D-bbox discovery of EVERY HerculeX piece in the unit overlapping ANY valid
    #     reference segment surface (full ~22.24 cm^2 U5, NOT just the 2.21 cm^2 supervised patches!)
    bbox_pad_vox = max(16.0, float(args.max_ref_distance_vox))
    bbox_candidates = retrieval_eval.find_3d_bbox_overlapping_pieces(
        all_overlap_pool, references, max_distance_vox=bbox_pad_vox
    )
    print(
        f"\n[retrieval] Post-hoc 3D-bbox scan: {len(bbox_candidates)}/{len(all_overlap_pool)} pieces "
        f"(>= {args.min_overlap_piece_area_cm2} cm^2, pad={bbox_pad_vox:.0f} vox) overlap reference bboxes",
        flush=True,
    )
    overlapping_labeled_pieces: list[dict[str, Any]] = []
    for entry in bbox_candidates:
        pname = str(entry["piece"])
        if pname in gt_by_piece:
            pgt = gt_by_piece[pname]
        else:
            pmesh = tifxyz.read_tifxyz(Path(entry["folder"]))
            pgt = retrieval_eval.project_piece_to_reference_segments(
                pmesh,
                references,
                pixel_convention="node",
                normal_convention=args.normal_convention,
                max_distance_vox=args.max_ref_distance_vox,
            )
            gt_by_piece[pname] = pgt
            published_prob_by_piece[pname] = retrieval_eval.project_published_predictions_to_piece(
                pgt, references, model_key="unet_family_mean"
            )
        matched_px = int(pgt["matched"].sum())
        if matched_px < 500:
            continue
        if pname not in piece_maps_cache:
            _evaluate_piece_stage_b(pname, entry, "post_hoc_overlap_eval")
        if pname not in piece_maps_cache:
            continue
        ink_px = int(pgt["ink"].sum())
        blank_px = int(pgt["blank_paper"].sum())
        overlapping_labeled_pieces.append(
            {
                **entry,
                "in_pure_blind_top_n": pname in screened_meta_by_piece,
                "in_pure_blind_promoted": pname in promoted_names,
                "matched_segments": pgt["matched_segments"],
                "normal_alignment_cosine": pgt["normal_alignment_cosine"],
                "aligned_face": pgt["aligned_face"],
                "gt_matched_px": matched_px,
                "gt_supervised_px": int(pgt["supervised"].sum()),
                "gt_ink_px": ink_px,
                "gt_blank_px": blank_px,
                "has_known_writing": ink_px >= 200,
            }
        )

    ct_io_summary = ct.stats()
    ct.close()

    def _annotate_windows(
        windows: list[dict[str, Any]],
        *,
        use_stage_b_support: bool,
        mark_opposite_face_as_blank: bool = False,
    ) -> list[dict[str, Any]]:
        out_w: list[dict[str, Any]] = []
        for w in windows:
            pname = str(w["piece"])
            pgt = gt_by_piece[pname]
            eval_sup = stage_a_papyrus_by_piece.get(pname)
            if use_stage_b_support:
                cached = piece_maps_cache.get(pname)
                if cached is not None:
                    w_shift = int(w.get("depth_shift_vox", ref_pixel_shift))
                    s_blob = cached["shift_maps"].get(w_shift) or next(
                        iter(cached["shift_maps"].values())
                    )
                    eval_sup = s_blob["common_support"]
            if eval_sup is None:
                continue
            gt_cls = retrieval_eval.classify_candidate_window(
                int(w["y0"]),
                int(w["x0"]),
                int(w["size_px"]),
                piece_gt=pgt,
                eval_support_mask=eval_sup,
                published_prob_hw=published_prob_by_piece.get(pname),
            )
            face_base = str(w["face"]).split("@", 1)[0]
            if (
                mark_opposite_face_as_blank
                and pgt.get("normal_alignment_cosine") is not None
                and face_base != str(pgt["aligned_face"])
                and (gt_cls["supervised_px"] >= 1000 or gt_cls["matched_ref_px"] >= 1000)
            ):
                gt_cls = {
                    **gt_cls,
                    "category": "opposite_back_face_control",
                    "original_aligned_category": gt_cls["category"],
                }
            out_w.append({**w, "gt": gt_cls})
        return out_w

    stage_a_annotated = _annotate_windows(stage_a_windows, use_stage_b_support=False)
    stage_b_promoted_annotated = _annotate_windows(
        hunter.deduplicate_candidates_across_shifts(stage_b_promoted_windows, overlap_threshold=0.35),
        use_stage_b_support=True,
        mark_opposite_face_as_blank=True,
    )
    stage_b_rejected_annotated = _annotate_windows(
        hunter.deduplicate_candidates_across_shifts(stage_b_rejected_windows, overlap_threshold=0.35),
        use_stage_b_support=True,
        mark_opposite_face_as_blank=True,
    )

    # Pure-blind cohort pixel metrics (strictly Stage B pieces from Phase 1)
    pure_blind_cache = {
        p: piece_maps_cache[p]
        for p in (*promoted_names, *reject_info["sampled_pieces"])
        if p in piece_maps_cache
    }
    pure_blind_pixel_metrics = retrieval_eval.aggregate_aligned_pixel_metrics(
        plan["stage_b_models"], pure_blind_cache, gt_by_piece
    )
    pure_blind_report = retrieval_eval.summarize_blind_retrieval(
        scroll_id=target["sample_id"],
        models=plan["stage_b_models"],
        pixel_size_um=um,
        screened_pieces=screened_pieces_report,
        promoted_piece_names=promoted_names,
        stage_a_windows=stage_a_annotated,
        stage_b_promoted_windows=stage_b_promoted_annotated,
        rejected_sample_info=reject_info,
        rejected_sample_windows=stage_b_rejected_annotated,
        per_model_pixel_metrics=pure_blind_pixel_metrics,
    )

    # Full post-hoc overlapping-surface cohort metrics (strictly separate from pure_blind_top_n!)
    overlap_names = [str(p["piece"]) for p in overlapping_labeled_pieces]
    overlap_cache = {p: piece_maps_cache[p] for p in overlap_names if p in piece_maps_cache}
    overlap_pixel_metrics = retrieval_eval.aggregate_aligned_pixel_metrics(
        plan["stage_b_models"], overlap_cache, gt_by_piece
    )
    dense_report = retrieval_eval.evaluate_dense_herculex_vs_published(
        plan["primary_models"], references, overlap_cache, gt_by_piece, z_range=u5_z_range
    )
    per_patch_p1 = retrieval_eval.compute_per_patch_sparse_label_metrics(
        plan["primary_models"], references, overlap_cache, gt_by_piece, z_range=u5_z_range
    )

    overlap_raw_windows = [w for p in overlap_names for w in stage_b_windows_by_piece.get(p, [])]
    overlap_windows_annotated = _annotate_windows(
        hunter.deduplicate_candidates_across_shifts(overlap_raw_windows, overlap_threshold=0.35),
        use_stage_b_support=True,
        mark_opposite_face_as_blank=True,
    )

    # Enumerate ALL covered 1 cm^2 windows across overlapping pieces for unbiased R1 AUROC & FPR
    promotion_score_cut = 15.0
    enumerated_scored_windows: list[dict[str, Any]] = []
    covered_writing_total = 0
    covered_writing_promoted = 0
    opposite_face_windows_total = 0
    opposite_face_windows_promoted = 0
    px_cm2 = (um * 1e-4) ** 2
    overlap_sup_blank_cm2 = float(sum(int(p["gt_blank_px"]) for p in overlapping_labeled_pieces)) * px_cm2

    def _box_iou(a_y0: int, a_x0: int, a_sz: int, b_y0: int, b_x0: int, b_sz: int) -> float:
        iy0, ix0 = max(a_y0, b_y0), max(a_x0, b_x0)
        iy1, ix1 = min(a_y0 + a_sz, b_y0 + b_sz), min(a_x0 + a_sz, b_x0 + b_sz)
        inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
        union = a_sz * a_sz + b_sz * b_sz - inter
        return float(inter / union) if union > 0 else 0.0

    for p_rec in overlapping_labeled_pieces:
        pname = str(p_rec["piece"])
        pgt = gt_by_piece[pname]
        cached = overlap_cache[pname]
        s0 = cached["shift_maps"].get(ref_pixel_shift) or next(iter(cached["shift_maps"].values()))
        aligned_face = str(pgt["aligned_face"])
        opp_face = "-n" if aligned_face == "+n" else "+n"
        p_wins = [w for w in overlap_windows_annotated if str(w["piece"]) == pname]
        fwd_wins = [w for w in p_wins if str(w["face"]).split("@", 1)[0] == aligned_face]
        opp_wins = [w for w in p_wins if str(w["face"]).split("@", 1)[0] == opp_face]

        grid_wins = retrieval_eval.enumerate_covered_writing_windows(
            pgt,
            s0["common_support"],
            pixel_size_um=um,
            published_prob_hw=published_prob_by_piece.get(pname),
            target_area_cm2=1.0,
        )
        for gw in grid_wins:
            gy0, gx0, gsz = int(gw["y0"]), int(gw["x0"]), int(gw["size_px"])
            best_fwd = max(
                (
                    float(w["score"])
                    for w in fwd_wins
                    if _box_iou(gy0, gx0, gsz, int(w["y0"]), int(w["x0"]), int(w["size_px"])) >= 0.35
                ),
                default=0.0,
            )
            cat = str(gw["gt"]["category"])
            enumerated_scored_windows.append(
                {
                    "piece": pname,
                    "face": aligned_face,
                    "matched_segments": p_rec["matched_segments"],
                    **gw,
                    "score": best_fwd,
                }
            )
            if cat in ("known_writing", "published_writing_window"):
                covered_writing_total += 1
                if best_fwd >= promotion_score_cut:
                    covered_writing_promoted += 1
            if gw["gt"]["supervised_px"] >= 1000 or gw["gt"]["matched_ref_px"] >= 1000:
                best_opp = max(
                    (
                        float(w["score"])
                        for w in opp_wins
                        if _box_iou(gy0, gx0, gsz, int(w["y0"]), int(w["x0"]), int(w["size_px"])) >= 0.35
                    ),
                    default=0.0,
                )
                opposite_face_windows_total += 1
                if best_opp >= promotion_score_cut:
                    opposite_face_windows_promoted += 1
                enumerated_scored_windows.append(
                    {
                        "piece": pname,
                        "face": opp_face,
                        "matched_segments": p_rec["matched_segments"],
                        "y0": gy0,
                        "x0": gx0,
                        "size_px": gsz,
                        "score": best_opp,
                        "gt": {**gw["gt"], "category": "opposite_back_face_control"},
                    }
                )

    auroc_writing_vs_opposite = retrieval_eval.compute_window_auroc(
        enumerated_scored_windows,
        positive_categories=("known_writing", "published_writing_window"),
        negative_categories=("opposite_back_face_control",),
    )
    opposite_face_fpr = (
        round(opposite_face_windows_promoted / opposite_face_windows_total, 6)
        if opposite_face_windows_total > 0
        else None
    )
    writing_recall = (
        round(covered_writing_promoted / covered_writing_total, 6)
        if covered_writing_total > 0
        else None
    )
    measured_air_fpr = (
        (overlap_pixel_metrics.get("unet_family_mean") or {}).get("aligned_forward") or {}
    ).get("air_fpr")

    # Build >= 30 unmarked grayscale blind panels spanning ALL 3 overlapping U5 segments
    # (ZERO green overlays, EXACT winning shift, zero-exposure Family A U-Net directional maps,
    # identical pipeline on air, uniform gray=64 holes!)
    blind_panels: list[dict[str, Any]] = []
    used_air_boxes: set[tuple[str, int, int]] = set()
    used_win_keys: set[tuple[str, str, int, int]] = set()
    n_writing_panels = 0
    n_reversed_controls = 0
    n_air_controls = 0

    def _add_panel_triple(
        pname: str,
        face_str: str,
        y0: int,
        x0: int,
        sz: int,
        w_shift: int,
        cat: str,
        bucket_label: str,
        max_writing: int = 16,
        max_rev: int = 14,
        max_air: int = 10,
    ) -> None:
        nonlocal n_writing_panels, n_reversed_controls, n_air_controls
        cached = piece_maps_cache.get(pname)
        if cached is None:
            return
        wkey = (pname, face_str, y0, x0)
        if wkey in used_win_keys:
            return
        used_win_keys.add(wkey)
        s_blob = cached["shift_maps"].get(w_shift) or next(iter(cached["shift_maps"].values()))
        sl = (slice(y0, y0 + sz), slice(x0, x0 + sz))
        face_base = face_str.split("@", 1)[0]
        crop_mask = s_blob["common_support"][sl]
        cons_fwd = s_blob["cons_pos"] if face_base == "+n" else s_blob["cons_neg"]
        cons_opp = s_blob["cons_neg"] if face_base == "+n" else s_blob["cons_pos"]
        if n_writing_panels < max_writing:
            n_writing_panels += 1
            blind_panels.append(
                {
                    "condition": f"{bucket_label}_{cat}",
                    "model_or_ensemble": "unet_family_directional",
                    "prob_map": cons_fwd[sl],
                    "shown_mask": crop_mask,
                    "extra": {
                        "piece": pname,
                        "face": face_str,
                        "depth_shift_vox": w_shift,
                        "gt_category": cat,
                        "matched_segments": gt_by_piece.get(pname, {}).get("matched_segments", []),
                    },
                }
            )
        if n_reversed_controls < max_rev:
            n_reversed_controls += 1
            blind_panels.append(
                {
                    "condition": "reversed_face_control",
                    "model_or_ensemble": "unet_family_directional",
                    "prob_map": cons_opp[sl],
                    "shown_mask": crop_mask,
                    "extra": {
                        "piece": pname,
                        "face": f"opposite_of_{face_str}",
                        "depth_shift_vox": w_shift,
                        "matched_segments": gt_by_piece.get(pname, {}).get("matched_segments", []),
                    },
                }
            )
        if cached["air_cons_pos"] is not None and n_air_controls < max_air:
            air_hit = retrieval_eval.find_clean_air_crop(
                cached["air_common_support"],
                sz,
                preferred_y0=y0,
                preferred_x0=x0,
                preferred_mask=crop_mask,
                min_air_px=1000,
                min_coverage_frac=0.50,
            )
            if air_hit is not None:
                ay, ax, air_crop_mask = air_hit
                air_key = (pname, ay, ax)
                if air_key not in used_air_boxes:
                    used_air_boxes.add(air_key)
                    n_air_controls += 1
                    air_cons = (
                        cached["air_cons_pos"] if face_base == "+n" else cached["air_cons_neg"]
                    )
                    air_sl = (slice(ay, ay + sz), slice(ax, ax + sz))
                    blind_panels.append(
                        {
                            "condition": "measured_air_control",
                            "model_or_ensemble": "unet_family_directional",
                            "prob_map": air_cons[air_sl],
                            "shown_mask": air_crop_mask,
                            "extra": {
                                "piece": pname,
                                "air_shift_vox": cached["air_shift_vox"],
                                "air_y0": ay,
                                "air_x0": ax,
                                "air_px": int(air_crop_mask.sum()),
                            },
                        }
                    )

    def _interleave_by_segment(wins: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_seg: dict[str, list[dict[str, Any]]] = {}
        for w in wins:
            segs = gt_by_piece.get(str(w["piece"]), {}).get("matched_segments") or ["_other"]
            by_seg.setdefault(str(segs[0]), []).append(w)
        keys = sorted(by_seg)
        interleaved: list[dict[str, Any]] = []
        i = 0
        while True:
            added = False
            for k in keys:
                if i < len(by_seg[k]):
                    interleaved.append(by_seg[k][i])
                    added = True
            if not added:
                break
            i += 1
        return interleaved

    # First draw aligned writing candidates round-robin across ALL overlapping U5 segments
    aligned_overlap_wins = [
        w
        for w in overlap_windows_annotated
        if (w.get("gt") or {}).get("category") in ("known_writing", "published_writing_window")
    ]
    aligned_overlap_wins.sort(key=lambda r: (-float(r["score"]), str(r["piece"])))
    for w in _interleave_by_segment(aligned_overlap_wins):
        if n_writing_panels >= 16 and n_reversed_controls >= 14 and n_air_controls >= 10:
            break
        _add_panel_triple(
            str(w["piece"]),
            str(w["face"]),
            int(w["y0"]),
            int(w["x0"]),
            int(w["size_px"]),
            int(w.get("depth_shift_vox", ref_pixel_shift)),
            str(w["gt"]["category"]),
            "overlap_writing",
        )
    # Top up round-robin from enumerated writing windows across all 3 whole U5 segments (>=30 panels)
    if n_writing_panels < 16 or n_reversed_controls < 14:
        enum_writing = [
            w
            for w in enumerated_scored_windows
            if (w.get("gt") or {}).get("category") in ("known_writing", "published_writing_window")
        ]
        enum_writing.sort(key=lambda r: (-float(r["score"]), str(r["piece"])))
        for w in _interleave_by_segment(enum_writing):
            if n_writing_panels >= 16 and n_reversed_controls >= 14 and n_air_controls >= 10:
                break
            _add_panel_triple(
                str(w["piece"]),
                f"{w['face']}@dz{ref_pixel_shift:+d}",
                int(w["y0"]),
                int(w["x0"]),
                int(w["size_px"]),
                ref_pixel_shift,
                str(w["gt"]["category"]),
                "whole_u5_writing",
            )
    # Finally include pure-blind promoted / rejected-sample windows if still below quota
    for bucket_label, win_list in (
        ("promoted", stage_b_promoted_annotated),
        ("rejected_sample", stage_b_rejected_annotated),
    ):
        for w in win_list:
            if n_writing_panels >= 16 and n_reversed_controls >= 14 and n_air_controls >= 10:
                break
            _add_panel_triple(
                str(w["piece"]),
                str(w["face"]),
                int(w["y0"]),
                int(w["x0"]),
                int(w["size_px"]),
                int(w.get("depth_shift_vox", ref_pixel_shift)),
                str(w["gt"]["category"]),
                bucket_label,
            )

    null_gate = retrieval_eval.verify_ranker_null_gate(max_score=15.0, pixel_size_um=um)
    spec_verdict = (
        retrieval_eval.evaluate_spec_verdict(
            eval_spec,
            dense_metrics=dense_report,
            pixel_metrics=overlap_pixel_metrics,
            window_auroc_writing_vs_opposite=auroc_writing_vs_opposite["auroc"],
            opposite_face_false_promotion_rate=opposite_face_fpr,
            measured_air_fpr=measured_air_fpr,
            ranker_null_max_score=null_gate["max_null_score"],
            blind_panel_count=len(blind_panels),
            blind_reader_accuracy=None,
        )
        if eval_spec is not None
        else None
    )

    # Separate quarantined exposed diagnostics cleanly from primary zero-exposure Family A metrics
    quarantined_diagnostics: dict[str, Any] = {}
    primary_overlap_pixel_metrics: dict[str, Any] = {}
    for mname, mdata in overlap_pixel_metrics.items():
        if mname in plan["quarantined_diagnostic_models"]:
            quarantined_diagnostics[mname] = {
                "quarantine_status": plan["quarantined_diagnostic_models"][mname],
                "used_in_primary_ranking": False,
                "pixel_metrics": mdata,
            }
        else:
            primary_overlap_pixel_metrics[mname] = mdata

    all_overlapping_labeled_recall = {
        "total_exported_unit_pieces": len(exported),
        "overlap_bbox_candidates": len(bbox_candidates),
        "matched_reference_pieces": len(overlapping_labeled_pieces),
        "matched_supervised_pieces": sum(
            1 for p in overlapping_labeled_pieces if int(p["gt_supervised_px"]) >= 100
        ),
        "matched_pieces_found_in_pure_blind_top_n": sum(
            1 for p in overlapping_labeled_pieces if p["in_pure_blind_top_n"]
        ),
        "matched_pieces_promoted_in_pure_blind": sum(
            1 for p in overlapping_labeled_pieces if p["in_pure_blind_promoted"]
        ),
        "covered_writing_1cm2_total": covered_writing_total,
        "covered_writing_1cm2_promoted": covered_writing_promoted,
        "covered_writing_1cm2_shortlist_recall": writing_recall,
        "supervised_blank_cm2": round(overlap_sup_blank_cm2, 4),
        "written_side_blank_fpr_measured_on_scroll": False,
        "opposite_back_face_windows_evaluated": opposite_face_windows_total,
        "opposite_back_face_windows_promoted": opposite_face_windows_promoted,
        "opposite_face_false_promotion_rate": opposite_face_fpr,
        "measured_air_fpr_at_050": measured_air_fpr,
        "window_auroc_writing_vs_opposite_face": auroc_writing_vs_opposite,
        "dense_herculex_vs_published": dense_report,
        "sparse_per_patch_p1": per_patch_p1,
        "primary_zero_exposure_pixel_metrics": primary_overlap_pixel_metrics,
        "quarantined_diagnostics": quarantined_diagnostics,
    }

    blind_info = (
        retrieval_eval.build_retrieval_blind_pack(
            run_dir,
            panels=blind_panels,
            pixel_size_um=um,
            panel_px=int(args.panel_px),
            seed=args.blind_seed,
            metadata={"run_id": run_id, "scroll": target["sample_id"], "unit": unit_name},
        )
        if blind_panels
        else None
    )

    provenance = hunt_state.collect_run_provenance(checkpoint_sha256s=checkpoint_sha256s)
    full_summary = {
        "run_id": run_id,
        "git_commit_sha": provenance["git_commit_sha"],
        "git_dirty": provenance["git_dirty"],
        "checkpoint_sha256s": provenance["checkpoint_sha256s"],
        "eval_spec_sha256": spec_sha256,
        "written_side_blank_fpr_measured_on_scroll": False,
        "written_side_blank_disclaimer": (
            "PHerc0841 U5 has 0 strict-50% (and 0 >=10%-supervised) 1 cm^2 blank written-side "
            "windows; written-side blank FPR is NOT measured on PHerc0841. Matched opposite/back-face "
            "and measured 24-layer clean-air controls serve as negative controls."
        ),
        "verdict_passed": bool(spec_verdict["verdict_passed"]) if spec_verdict is not None else False,
        "automated_gates_passed": (
            bool(spec_verdict["automated_gates_passed"]) if spec_verdict is not None else False
        ),
        "branching_decision_key": (
            spec_verdict["branching_decision_key"] if spec_verdict is not None else None
        ),
        "spec_verdict": spec_verdict,
        "ranker_null_self_check": null_gate,
        "gpu": live_gpu,
        "wall_seconds": round(time.perf_counter() - t_wall, 1),
        "finished_utc": datetime.now(UTC).isoformat(),
        "unit": unit_name,
        "u5_z_range": list(u5_z_range) if u5_z_range is not None else None,
        "ct_io_stats": ct_io_summary,
        "stage_a_skipped_pieces": skipped_stage_a_pieces,
        "dense_herculex_vs_published": dense_report,
        "sparse_per_patch_p1": per_patch_p1,
        "pure_blind_top_n_survival": pure_blind_report,
        "all_overlapping_labeled_recall": all_overlapping_labeled_recall,
        "retrieval": pure_blind_report,
        "blinded_review": (
            {
                "panel_count": blind_info["panel_count"],
                "writing_panels": n_writing_panels,
                "reversed_face_controls": n_reversed_controls,
                "measured_air_controls": n_air_controls,
                "bundle_zip": Path(blind_info["bundle_zip"]).name,
                "bundle_sha256": blind_info["bundle_sha256"],
                "key_sha256": blind_info["key_sha256"],
                "key_file": "blind_key.json (SEALED — separate from blinded_review.zip)",
            }
            if blind_info
            else None
        ),
        "stage_b_promoted_windows": stage_b_promoted_annotated[:50],
        "stage_b_rejected_sample_windows": stage_b_rejected_annotated[:50],
        "overlap_labeled_windows": overlap_windows_annotated[:80],
    }
    hunt_state.atomic_write_json(run_dir / "retrieval_summary.json", full_summary)
    print("\n" + "=" * 84, flush=True)
    print(
        f"BLIND RETRIEVAL COMPLETE: {target['sample_id']} ({unit_name}) | "
        f"overlap pieces={len(overlapping_labeled_pieces)} | "
        f"whole_U5_cov={dense_report['whole_u5_sheet_coverage']} | "
        f"med_offset={dense_report['median_sheet_offset_vox']} vox | "
        f"window_AUROC_vs_opp={auroc_writing_vs_opposite['auroc']} | "
        f"opp_FPR={opposite_face_fpr} | panels={len(blind_panels)} | "
        f"branch={full_summary['branching_decision_key']}",
        flush=True,
    )
    if args.zip:
        if blind_info and blind_info.get("bundle_zip"):
            shutil.copy2(Path(blind_info["bundle_zip"]), out_root / f"{run_id}_blinded_review.zip")
        zpath = out_root / f"{run_id}_retrieval.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            for fname in ("retrieval_summary.json", "blind_commitment.json", "blind_key.json"):
                fp = run_dir / fname
                if fp.is_file():
                    zf.write(fp, f"{run_id}/{fname}")
        print(f"ZIP: {zpath} ({zpath.stat().st_size / 1e6:.2f} MB)", flush=True)
    print("=" * 84, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
