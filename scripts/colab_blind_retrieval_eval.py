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
    p.add_argument("--diverse-registry", type=Path, default=Path("configs/models/diverse_ensemble_v1.json"))
    p.add_argument("--herculex-root", type=Path, default=Path("/content/HerculeX"))
    p.add_argument("--herculex-data", type=Path, default=Path("/content/herculex_retrieval_data"))
    p.add_argument("--no-auto-fix-nvrtc", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--min-piece-area-cm2", type=float, default=1.0)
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
    p.add_argument("--no-v8in", action="store_true", help="Disable zero-exposure ink_8um_v8in in Stage B")
    p.add_argument("--no-hecate", action="store_true", help="Disable hecate_9_6um in Stage B")
    p.add_argument(
        "--include-studio",
        action="store_true",
        help="Include studio_softloss_20261023 in Stage B (strictly blocked on PHerc0841)",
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

    stage_b_models = ["argus_v3", "argus_v3_ik_clean"]
    if not args.no_v8in:
        stage_b_models.append("ink_8um_v8in")
    if not args.no_hecate:
        stage_b_models.append("hecate_9_6um")
    if args.include_studio:
        stage_b_models.append("studio_softloss_20261023")

    exposures = retrieval_eval.classify_model_exposures(stage_b_models, target["sample_id"])
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    for m in stage_b_models:
        diverse_models.get_model_spec(
            div_reg, m, allow_optional_verifiers=(target["sample_id"] != "PHerc0841")
        )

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
        "unit_rows": int(args.unit_rows),
        "normal_convention": args.normal_convention,
        "pixel_convention": "node",
        "blind_contract": {
            "reference_used_during_unwrapping": False,
            "reference_used_during_stage_a": False,
            "reference_used_during_stage_b": False,
            "post_hoc_gt_projection_only": True,
            "blind_review_panels_unmarked_grayscale": True,
        },
        "stage_a_models": ["argus_v3", "argus_v3_ik_clean"],
        "stage_b_models": stage_b_models,
        "model_exposure": exposures,
        "depth_shifts_vox": shifts,
        "max_screen_pieces": int(args.max_screen_pieces),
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
) -> list[retrieval_eval.ReferenceSegmentGT]:
    """Download post-hoc reference meshes & ink/supervision Zarr labels (called ONLY after blind hunt)."""
    import s3fs

    fs = s3fs.S3FileSystem(**S3_OPTIONS)
    cache_root.mkdir(parents=True, exist_ok=True)
    refs: list[retrieval_eval.ReferenceSegmentGT] = []
    for seg in ref_specs:
        long_id = str(seg.get("long_id") or seg["segment_id"])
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
    for name in ("argus_v3", "argus_v3_ik_clean"):
        ck = baseline.fetch_checkpoint(name, bench_manifest["checkpoints"][name], ckpt_dir)
        entry = baseline.load_model(name, ck, bench_manifest, model_args, device)
        entry["batch_size"] = max(1, min(32, (unet_base_batch * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict"] = baseline.make_predict(entry, device, tta=1)
        unet_models[name] = entry

    v8in_model = (
        diverse_models.load_v8in(
            diverse_models.fetch_verified_checkpoint(
                diverse_models.get_model_spec(div_reg, "ink_8um_v8in"), ckpt_dir / "v8in"
            ),
            device=device,
        )
        if not args.no_v8in
        else None
    )
    hecate_model = (
        diverse_models.load_hecate(
            diverse_models.fetch_verified_checkpoint(
                diverse_models.get_model_spec(div_reg, "hecate_9_6um"), ckpt_dir / "hecate"
            ),
            device=device,
        )
        if not args.no_hecate
        else None
    )
    studio_model = (
        diverse_models.load_studio_softloss(
            diverse_models.fetch_verified_checkpoint(
                diverse_models.get_model_spec(
                    div_reg,
                    "studio_softloss_20261023",
                    allow_optional_verifiers=(target["sample_id"] != "PHerc0841"),
                ),
                ckpt_dir / "studio_softloss",
            ),
            device=device,
        )
        if args.include_studio
        else None
    )

    stage_a_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "A",
            "scorer_version": 2,
            "scroll": target["sample_id"],
            "volume": target["volume_id"],
            "normal_convention": args.normal_convention,
            "pixel_convention": "node",
            "models": ["argus_v3", "argus_v3_ik_clean"],
        }
    )
    stage_b_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "B_retrieval",
            "scorer_version": 2,
            "scroll": target["sample_id"],
            "volume": target["volume_id"],
            "shifts": shifts,
            "models": plan["stage_b_models"],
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

    def _run_all_families_dual(
        sub24: np.ndarray, valid_mask: np.ndarray, eval_mask: np.ndarray
    ) -> dict[str, Any]:
        fwd_u, rev_u = _run_unet_models(sub24)
        u_pos = np.mean(list(fwd_u.values()), axis=0, dtype=np.float32)
        u_neg = np.mean(list(rev_u.values()), axis=0, dtype=np.float32)
        fam_pos: dict[str, np.ndarray] = {"unet": u_pos}
        fam_neg: dict[str, np.ndarray] = {"unet": u_neg}
        model_fwd: dict[str, np.ndarray] = dict(fwd_u)
        model_rev: dict[str, np.ndarray] = dict(rev_u)
        supports_fwd: dict[str, np.ndarray] = {k: eval_mask.copy() for k in fwd_u}
        supports_rev: dict[str, np.ndarray] = {k: eval_mask.copy() for k in rev_u}

        if v8in_model is not None:
            v8_p, v8_cov_p = diverse_models.predict_v8in(
                v8in_model, sub24, valid_mask=valid_mask, eval_mask=eval_mask,
                reverse=False, stride=args.v8in_stride, batch_size=16,
            )
            v8_n, v8_cov_n = diverse_models.predict_v8in(
                v8in_model, sub24, valid_mask=valid_mask, eval_mask=eval_mask,
                reverse=True, stride=args.v8in_stride, batch_size=16,
            )
            fam_pos["v8in"], fam_neg["v8in"] = v8_p, v8_n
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
            fam_pos["hecate"] = hunter.calibrate_hecate(hc_p_raw)
            fam_neg["hecate"] = hunter.calibrate_hecate(hc_n_raw)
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
            fam_pos["studio"], fam_neg["studio"] = st_p, st_n
            model_fwd["studio_softloss_20261023"], model_rev["studio_softloss_20261023"] = st_p, st_n
            supports_fwd["studio_softloss_20261023"] = np.asarray(st_cov_p, dtype=bool) & eval_mask
            supports_rev["studio_softloss_20261023"] = np.asarray(st_cov_n, dtype=bool) & eval_mask

        common_support = eval_mask.copy()
        for sm in (*supports_fwd.values(), *supports_rev.values()):
            common_support &= sm

        cons_pos = hunter.cross_architecture_consensus(
            fam_pos, opposite_maps=fam_neg, valid=common_support
        )["directional"].astype(np.float32, copy=False)
        cons_neg = hunter.cross_architecture_consensus(
            fam_neg, opposite_maps=fam_pos, valid=common_support
        )["directional"].astype(np.float32, copy=False)
        return {
            "fam_pos": fam_pos,
            "fam_neg": fam_neg,
            "model_fwd": model_fwd,
            "model_rev": model_rev,
            "supports_fwd": supports_fwd,
            "supports_rev": supports_rev,
            "common_support": common_support,
            "cons_pos": cons_pos,
            "cons_neg": cons_neg,
        }

    # Stage A blind screen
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

    # Stage B blind evaluation on BOTH promoted Top-K AND seeded Stage A rejected sample
    entry_by_name = {e["piece"]: e for e in eligible}
    stage_b_promoted_windows: list[dict[str, Any]] = []
    stage_b_rejected_windows: list[dict[str, Any]] = []
    # Retain per-shift directional consensus + support masks, plus shift=0 dual-face model maps
    piece_maps_cache: dict[str, dict[str, Any]] = {}

    for pname, bucket in eval_queue:
        entry = entry_by_name[pname]
        sampled = _sample_piece(entry, offsets_all)
        if sampled is None:
            continue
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
            f"\n[retrieval] [Blind Stage B ({bucket})] {unit_name}/{pname} | "
            f"air_shift={air_sel['shift_vox']} ({air_sel['clean_air_px']} clean 24-layer px)",
            flush=True,
        )

        shift_maps: dict[int, dict[str, Any]] = {}
        ref_model_fwd: dict[str, np.ndarray] = {}
        ref_model_rev: dict[str, np.ndarray] = {}
        ref_supports_fwd: dict[str, np.ndarray] = {}
        ref_supports_rev: dict[str, np.ndarray] = {}

        for shift in shifts:
            z0 = max_shift + shift
            sub24 = stack[z0 : z0 + 24]
            papyrus_s = hunter.papyrus_continuity_mask(sub24[9:15], valid)
            if float(papyrus_s.mean()) < 0.05:
                continue

            res = _run_all_families_dual(sub24, valid, papyrus_s)
            common_support = res["common_support"]
            shift_maps[int(shift)] = {
                "cons_pos": res["cons_pos"],
                "cons_neg": res["cons_neg"],
                "common_support": common_support,
            }
            if int(shift) == ref_pixel_shift:
                ref_model_fwd = res["model_fwd"]
                ref_model_rev = res["model_rev"]
                ref_supports_fwd = res["supports_fwd"]
                ref_supports_rev = res["supports_rev"]

            for face, f_fwd, f_opp in (
                ("+n", res["fam_pos"], res["fam_neg"]),
                ("-n", res["fam_neg"], res["fam_pos"]),
            ):
                hits = hunter.rank_piece_candidates(
                    pname, f"{face}@dz{shift:+d}", f_fwd, f_opp, common_support,
                    pixel_size_um=um, target_area_cm2=1.0, max_candidates=4,
                )
                for h_cand in hits:
                    d = h_cand.to_dict()
                    d["unit"] = unit_name
                    d["bucket"] = bucket
                    d["depth_shift_vox"] = int(shift)
                    d["candidate_id"] = f"{unit_name}_{pname}_{face}_dz{shift:+d}_y{h_cand.y0}_x{h_cand.x0}"
                    if bucket == "promoted":
                        stage_b_promoted_windows.append(d)
                    else:
                        stage_b_rejected_windows.append(d)

        del stack
        air_res = (
            _run_all_families_dual(air_sel["stack"], air_sel["valid"], air_sel["air_mask"])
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
                "air_model_fwd": air_res["model_fwd"] if air_res is not None else {},
                "air_model_rev": air_res["model_rev"] if air_res is not None else {},
                "air_supports_fwd": air_res["supports_fwd"] if air_res is not None else {},
                "air_supports_rev": air_res["supports_rev"] if air_res is not None else {},
                "air_common_support": (
                    air_res["common_support"] if air_res is not None else np.zeros_like(valid)
                ),
                "air_cons_pos": air_res["cons_pos"] if air_res is not None else None,
                "air_cons_neg": air_res["cons_neg"] if air_res is not None else None,
            }

    ct_io_summary = ct.stats()
    ct.close()

    # ======================================================================================
    # PHASE 2: POST-HOC GROUND-TRUTH PROJECTION, SUPPORT-AWARE SCORING & UNMARKED BLIND PACK
    # ======================================================================================
    manifest_path = args.freeze_manifest if args.freeze_manifest is not None else args.benchmark_manifest
    ref_specs = retrieval_eval.load_manifest_reference_specs(manifest_path, target["sample_id"])
    references = _download_post_hoc_references(
        ref_specs, run_dir / "post_hoc_refs", target_volume_id=target["volume_id"]
    )

    gt_by_piece: dict[str, dict[str, Any]] = {}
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
        ink_px = int(pgt["ink"].sum())
        blank_px = int(pgt["blank_paper"].sum())
        screened_pieces_report.append(
            {
                **entry,
                "matched_segments": pgt["matched_segments"],
                "normal_alignment_cosine": pgt["normal_alignment_cosine"],
                "aligned_face": pgt["aligned_face"],
                "gt_ink_px": ink_px,
                "gt_blank_px": blank_px,
                "has_known_writing": ink_px >= 200,
            }
        )

    def _annotate_windows(
        windows: list[dict[str, Any]], *, use_stage_b_support: bool
    ) -> list[dict[str, Any]]:
        out_w: list[dict[str, Any]] = []
        for w in windows:
            pname = str(w["piece"])
            pgt = gt_by_piece[pname]
            eval_sup = stage_a_papyrus_by_piece[pname]
            if use_stage_b_support:
                cached = piece_maps_cache.get(pname)
                if cached is not None:
                    w_shift = int(w.get("depth_shift_vox", ref_pixel_shift))
                    s_blob = cached["shift_maps"].get(w_shift)
                    if s_blob is not None:
                        eval_sup = s_blob["common_support"]
            gt_cls = retrieval_eval.classify_candidate_window(
                int(w["y0"]), int(w["x0"]), int(w["size_px"]), piece_gt=pgt, eval_support_mask=eval_sup
            )
            out_w.append({**w, "gt": gt_cls})
        return out_w

    stage_a_annotated = _annotate_windows(stage_a_windows, use_stage_b_support=False)
    stage_b_promoted_annotated = _annotate_windows(
        hunter.deduplicate_candidates_across_shifts(stage_b_promoted_windows, overlap_threshold=0.35),
        use_stage_b_support=True,
    )
    stage_b_rejected_annotated = _annotate_windows(
        hunter.deduplicate_candidates_across_shifts(stage_b_rejected_windows, overlap_threshold=0.35),
        use_stage_b_support=True,
    )

    # Aggregate pixel metrics after label-free geometric normal alignment (BOTH forward & reverse!)
    per_model_pixel_metrics = retrieval_eval.aggregate_aligned_pixel_metrics(
        plan["stage_b_models"], piece_maps_cache, gt_by_piece
    )

    report = retrieval_eval.summarize_blind_retrieval(
        scroll_id=target["sample_id"],
        models=plan["stage_b_models"],
        pixel_size_um=um,
        screened_pieces=screened_pieces_report,
        promoted_piece_names=promoted_names,
        stage_a_windows=stage_a_annotated,
        stage_b_promoted_windows=stage_b_promoted_annotated,
        rejected_sample_info=reject_info,
        rejected_sample_windows=stage_b_rejected_annotated,
        per_model_pixel_metrics=per_model_pixel_metrics,
    )

    # Build 100% unmarked grayscale blinded review pack (ZERO green overlays, EXACT winning shift,
    # IDENTICAL multi-family directional consensus on air, and uniform background_gray=64 holes!)
    blind_panels: list[dict[str, Any]] = []
    used_air_boxes: set[tuple[str, int, int]] = set()
    n_reversed_controls = 0
    n_air_controls = 0
    for bucket_label, win_list in (
        ("promoted", stage_b_promoted_annotated),
        ("rejected_sample", stage_b_rejected_annotated),
    ):
        for w in win_list[:12]:
            pname = str(w["piece"])
            cached = piece_maps_cache.get(pname)
            if cached is None:
                continue
            w_shift = int(w.get("depth_shift_vox", ref_pixel_shift))
            s_blob = cached["shift_maps"].get(w_shift) or next(iter(cached["shift_maps"].values()))
            y0, x0, sz = int(w["y0"]), int(w["x0"]), int(w["size_px"])
            sl = (slice(y0, y0 + sz), slice(x0, x0 + sz))
            cat = str(w["gt"]["category"])
            face_base = str(w["face"]).split("@", 1)[0]
            crop_mask = s_blob["common_support"][sl]
            cons_fwd = s_blob["cons_pos"] if face_base == "+n" else s_blob["cons_neg"]
            cons_opp = s_blob["cons_neg"] if face_base == "+n" else s_blob["cons_pos"]
            blind_panels.append(
                {
                    "condition": f"{bucket_label}_{cat}",
                    "model_or_ensemble": "multi_family_directional_consensus",
                    "prob_map": cons_fwd[sl],
                    "shown_mask": crop_mask,
                    "extra": {
                        "piece": pname,
                        "face": w["face"],
                        "depth_shift_vox": w_shift,
                        "gt_category": cat,
                    },
                }
            )
            if n_reversed_controls < 10:
                n_reversed_controls += 1
                blind_panels.append(
                    {
                        "condition": "reversed_face_control",
                        "model_or_ensemble": "multi_family_directional_consensus",
                        "prob_map": cons_opp[sl],
                        "shown_mask": crop_mask,
                        "extra": {
                            "piece": pname,
                            "face": f"opposite_of_{w['face']}",
                            "depth_shift_vox": w_shift,
                        },
                    }
                )
            if cached["air_cons_pos"] is not None and n_air_controls < 10:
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
                                "model_or_ensemble": "multi_family_directional_consensus",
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

    full_summary = {
        "run_id": run_id,
        "gpu": live_gpu,
        "wall_seconds": round(time.perf_counter() - t_wall, 1),
        "finished_utc": datetime.now(UTC).isoformat(),
        "unit": unit_name,
        "ct_io_stats": ct_io_summary,
        "stage_a_skipped_pieces": skipped_stage_a_pieces,
        "retrieval": report,
        "blinded_review": (
            {
                "panel_count": blind_info["panel_count"],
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
    }
    hunt_state.atomic_write_json(run_dir / "retrieval_summary.json", full_summary)
    print("\n" + "=" * 84, flush=True)
    print(
        f"BLIND RETRIEVAL COMPLETE: {target['sample_id']} ({unit_name}) | "
        f"Stage A writing recall={report['stage_a_survival']['stage_a_piece_recall']} | "
        f"Stage B writing={report['stage_b_retrieval']['known_writing_windows_promoted']} | "
        f"blank/cm2(sup)={report['stage_b_retrieval']['blank_promotions_per_cm2_supervised_blank']}",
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
