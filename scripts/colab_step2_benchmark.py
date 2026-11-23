"""Step 2 Blackwell benchmark: verify 3 genuinely independent ink model families.

Evaluates:
  * Family A (3D-stem 2D-decoder U-Net, 17x384x384): ``argus_v3``, ``argus_v3_ik_clean``, ``reader_v3``
  * Family B (Kinetics ResNet3D-50 + InstanceNorm3d, 24x64x64): ``ink_8um_v8in``
  * Family C (ResNet-152 3D + 3D Decoder + Depth Attention, 16x64x64 @ 9.6 um): ``hecate_9_6um``
  * Ensembles: mean-3-family, geometric-consensus, and directional-consensus (using reversed depth).

Benchmark targets:
  1. Never-seen ``PHerc0841`` holdout (all 3 segments in ``configs/benchmarks/cross_scroll_v2``).
  2. Optional real HerculeX raw-CT meshes + CT-verified air-gap controls from Step 1 (``PHerc0139 w040``),
     testing whether 3-family consensus improves fitted AUC and crushes ``argus_v3_ik_clean``'s 4.64%
     air-gap false-positive rate.

Locally on Windows, ``--dry-run`` verifies configs and prints the execution plan without importing torch.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    import colab_blackwell_baseline as baseline

    from vesuvius_lab import benchmark, diverse_models, hunter, metrics, storage
    from vesuvius_lab import flat_inference as fi
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_step2_benchmark.py` from the repo root after `pip install --no-deps -e .`\n"
        f"({exc})"
    ) from exc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--benchmark-manifest",
        type=Path,
        default=Path("configs/benchmarks/cross_scroll_v2/manifest.json"),
    )
    p.add_argument(
        "--diverse-registry",
        type=Path,
        default=Path("configs/models/diverse_ensemble_v1.json"),
    )
    p.add_argument(
        "--segments",
        default="all",
        help="Comma-separated segment_ids from cross_scroll_v2 or 'all'",
    )
    p.add_argument(
        "--w040-run-dir",
        type=Path,
        default=None,
        help="Optional path to extracted Step 1 w040 run dir (with meshes/fitted + meshes/sampling) to evaluate all 3 families on real HerculeX meshes + air gaps",
    )
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--v8in-stride", type=int, default=32)
    p.add_argument("--v8in-batch-size", type=int, default=32)
    p.add_argument("--hecate-stride", type=int, default=32)
    p.add_argument("--hecate-batch-size", type=int, default=64)
    p.add_argument("--min-free-gb", type=float, default=15.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--zip", action="store_true")
    return p.parse_args()


def score_segment_map(
    prob: np.ndarray,
    rev_prob: np.ndarray | None,
    ink: np.ndarray,
    supervised: np.ndarray,
    dist_to_ink: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    region = supervised if mask is None else (supervised & mask)
    pos = region & ink
    neg = region & ~ink
    far8 = neg & (dist_to_ink > 8.0)
    if not pos.any() or not neg.any():
        return {"supervised_px": int(region.sum()), "auc": None}
    y_true = ink[region]
    scores = prob[region]
    auc = float(metrics.roc_auc(scores, y_true))
    rev_auc = float(metrics.roc_auc(rev_prob[region], y_true)) if rev_prob is not None else None
    rec50 = float((prob[pos] >= 0.50).mean())
    fpr50 = float((prob[neg] >= 0.50).mean())
    far8_50 = float((prob[far8] >= 0.50).mean()) if far8.any() else None
    best_dice, best_t = 0.0, 0.50
    for t in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        tp = int((prob[pos] >= t).sum())
        fp = int((prob[neg] >= t).sum())
        fn = int((prob[pos] < t).sum())
        d = (2 * tp) / max(2 * tp + fp + fn, 1)
        if d > best_dice:
            best_dice, best_t = float(d), float(t)
    # Background FPR at 80% recall
    thresh80 = float(np.quantile(prob[pos], 0.20))
    bg80 = float((prob[neg] >= thresh80).mean())
    return {
        "supervised_px": int(region.sum()),
        "auc": auc,
        "reverse_auc": rev_auc,
        "forward_minus_reverse_auc": float(auc - rev_auc) if rev_auc is not None else None,
        "bacc@0.50": float(0.5 * (rec50 + (1.0 - fpr50))),
        "recall@0.50": rec50,
        "blank_fpr@0.50": fpr50,
        "far8_fpr@0.50": far8_50,
        "dice_best": best_dice,
        "dice_best_threshold": best_t,
        "bg_at_80_recall": bg80,
    }


def save_segment_comparison_png(
    out_path: Path,
    *,
    ct_mid: np.ndarray,
    ink: np.ndarray,
    supervised: np.ndarray,
    maps: dict[str, np.ndarray],
    panel_px: int = 768,
) -> str:
    """Save a visual comparison strip: CT+GT | argus_v3 | ik_clean | v8-in | Hecate | 3-Family Consensus."""
    h, w = ct_mid.shape
    scale = panel_px / max(h, w)
    tw, th = max(64, round(w * scale)), max(64, round(h * scale))

    def resize_rgb(rgb: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR))

    lo, hi = np.percentile(ct_mid[ct_mid > 0], (2, 98)) if (ct_mid > 0).any() else (0, 255)
    ct_u8 = np.rint(np.clip((ct_mid.astype(np.float32) - lo) / max(float(hi - lo), 1.0), 0, 1) * 255).astype(np.uint8)
    gt_rgb = np.stack([ct_u8, ct_u8, ct_u8], axis=-1)
    gt_rgb[supervised & ink] = (40, 235, 90)
    gt_rgb[supervised & ~ink] = (
        gt_rgb[supervised & ~ink].astype(np.float32) * 0.72 + np.array([35, 45, 90]) * 0.28
    ).astype(np.uint8)
    panels = [resize_rgb(gt_rgb)]

    for key in ("argus_v3", "argus_v3_ik_clean", "ink_8um_v8in", "hecate_9_6um", "ensemble_3fam_mean", "ensemble_3fam_dir"):
        if key not in maps:
            continue
        u8 = np.rint(np.clip(maps[key], 0.0, 1.0) * 255.0).astype(np.uint8)
        panels.append(resize_rgb(np.stack([u8, u8, u8], axis=-1)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(panels, axis=1)).save(out_path)
    return out_path.name


def main() -> int:
    args = parse_args()
    bench_manifest, _ = benchmark.load_frozen_manifest(args.benchmark_manifest)
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    segments = list(bench_manifest["tiers"]["quantitative_never_seen"]["segments"])
    if args.segments != "all":
        want = {s.strip() for s in args.segments.split(",") if s.strip()}
        segments = [s for s in segments if s["segment_id"] in want]
        if not segments:
            raise SystemExit(f"No segments matched --segments={args.segments!r}")

    plan = {
        "mode": "step2_diverse_benchmark_dry_run" if args.dry_run else "step2_diverse_benchmark",
        "benchmark_manifest": str(args.benchmark_manifest),
        "diverse_registry": str(args.diverse_registry),
        "models": list(div_reg["models"].keys()),
        "families": sorted({m["family"] for m in div_reg["models"].values()}),
        "segments": [
            {"sample_id": s["sample_id"], "segment_id": s["segment_id"], "shape": s["surface_volume_shape_zyx"], "um": s["pixel_size_um"]}
            for s in segments
        ],
        "w040_run_dir": str(args.w040_run_dir) if args.w040_run_dir else None,
        "v8in_stride": args.v8in_stride,
        "hecate_stride": args.hecate_stride,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    baseline.check_workstation_guard()
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Step 2 benchmark requires CUDA GPU.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)
    print(f"[step2] GPU: {live_gpu} | CUDA: {torch.version.cuda}", flush=True)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    run_id = baseline.validate_run_id(args.run_id or f"step2-diverse-{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    run_dir = (args.out_dir.resolve() / run_id).resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    baseline.check_target_free_space_before_mkdir([args.out_dir.resolve(), ckpt_dir], args.min_free_gb)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load all 5 models across the 3 independent families
    t0 = time.perf_counter()
    model_specs = div_reg["models"]
    model_args = argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto")
    unet_models: dict[str, dict[str, Any]] = {}
    for name in ("argus_v3", "argus_v3_ik_clean", "reader_v3"):
        ck = baseline.fetch_checkpoint(name, bench_manifest["checkpoints"][name], ckpt_dir)
        entry = baseline.load_model(name, ck, bench_manifest, model_args, device)
        entry["batch_size"] = max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict"] = baseline.make_predict(entry, device, tta=1)
        unet_models[name] = entry

    v8in_ck = diverse_models.fetch_verified_checkpoint(model_specs["ink_8um_v8in"], ckpt_dir / "v8in")
    v8in_model = diverse_models.load_v8in(v8in_ck, device=device)

    hecate_ck = diverse_models.fetch_verified_checkpoint(model_specs["hecate_9_6um"], ckpt_dir / "hecate")
    hecate_model = diverse_models.load_hecate(hecate_ck, device=device)
    print(f"[step2] Loaded all 5 models (3 independent families) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Evaluate on never-seen PHerc0841 segments
    seg_results: dict[str, Any] = {}
    visual_files: list[str] = []
    for seg in segments:
        sid = seg["segment_id"]
        t_seg = time.perf_counter()
        print(f"\n[step2] === Segment {seg['sample_id']}/{sid} ({seg['pixel_size_um']} um) ===", flush=True)
        sv = baseline.open_s3_array(f"{seg['surface_volume_uri'].rstrip('/')}/0")
        vol = np.asarray(sv[:], dtype=np.uint8)
        d_tot, h, w = vol.shape
        lbl_level = seg["labels"]["inventory"]["level"]
        lbl_uri = seg["labels"]["uri"].rstrip("/")
        ink_raw = np.asarray(baseline.open_s3_array(f"{lbl_uri}/inklabels.zarr/{lbl_level}")[:]) > 0
        sup_raw = np.asarray(baseline.open_s3_array(f"{lbl_uri}/supervision.zarr/{lbl_level}")[:]) > 0
        # Resample labels to native surface-volume grid using exact cross_scroll_v2 floor convention
        yi = (np.arange(h, dtype=np.int64) * ink_raw.shape[0]) // h
        xi = (np.arange(w, dtype=np.int64) * ink_raw.shape[1]) // w
        ink = ink_raw[np.ix_(yi, xi)]
        supervised = sup_raw[np.ix_(yi, xi)]
        ink = ink & supervised
        dist_to_ink = ndimage.distance_transform_edt(~ink)
        valid_vol = vol.max(axis=0) > 0
        ct_mid = vol[d_tot // 2]

        fwd_maps: dict[str, np.ndarray] = {}
        rev_maps: dict[str, np.ndarray] = {}

        # Family A (17-layer 3D U-Net family; sliding_window_predict computes forward+reverse in one pass)
        sub17 = diverse_models.select_central_layers(vol, 17, reverse=False)
        for name, entry in unet_models.items():
            t1 = time.perf_counter()
            maps, _ = fi.sliding_window_predict(
                sub17,
                entry["predict"],
                patch_size=entry["patch_size"],
                stride=entry["stride"],
                batch_size=entry["batch_size"],
                reverse=True,
                workers=4,
            )
            fwd_maps[name] = maps["forward"]
            rev_maps[name] = maps["reverse"]
            print(f"  {name:18s} done in {time.perf_counter()-t1:.1f}s", flush=True)

        # Family B (24-layer ResNet3D-50 v8-in; eval_mask=supervised is bit-for-bit exact on scored pixels)
        t1 = time.perf_counter()
        cov_maps: dict[str, np.ndarray] = {m: valid_vol.copy() for m in fwd_maps}
        fwd_maps["ink_8um_v8in"], v8_cov_f = diverse_models.predict_v8in(
            v8in_model,
            vol,
            valid_mask=valid_vol,
            eval_mask=supervised,
            reverse=False,
            stride=args.v8in_stride,
            batch_size=args.v8in_batch_size,
        )
        rev_maps["ink_8um_v8in"], v8_cov_r = diverse_models.predict_v8in(
            v8in_model,
            vol,
            valid_mask=valid_vol,
            eval_mask=supervised,
            reverse=True,
            stride=args.v8in_stride,
            batch_size=args.v8in_batch_size,
        )
        cov_maps["ink_8um_v8in"] = valid_vol & np.asarray(v8_cov_f, dtype=bool) & np.asarray(v8_cov_r, dtype=bool)
        print(f"  {'ink_8um_v8in':18s} done in {time.perf_counter()-t1:.1f}s", flush=True)

        # Family C (16-layer ResNet-152 3D Hecate 9.6um)
        t1 = time.perf_counter()
        fwd_maps["hecate_9_6um"], hc_cov_f = diverse_models.predict_hecate(
            hecate_model, vol, src_spacing_um=float(seg["pixel_size_um"]), valid_mask=valid_vol,
            reverse=False, stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16"
        )
        rev_maps["hecate_9_6um"], hc_cov_r = diverse_models.predict_hecate(
            hecate_model, vol, src_spacing_um=float(seg["pixel_size_um"]), valid_mask=valid_vol,
            reverse=True, stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16"
        )
        cov_maps["hecate_9_6um"] = valid_vol & np.asarray(hc_cov_f, dtype=bool) & np.asarray(hc_cov_r, dtype=bool)
        print(f"  {'hecate_9_6um':18s} done in {time.perf_counter()-t1:.1f}s", flush=True)

        # Build 3-family ensembles strictly over the intersection of all family support masks
        ens_valid = valid_vol & cov_maps["ink_8um_v8in"] & cov_maps["hecate_9_6um"]
        fam_fwd = {
            "unet": 0.5 * (fwd_maps["argus_v3"] + fwd_maps["argus_v3_ik_clean"]),
            "v8in": fwd_maps["ink_8um_v8in"],
            "hecate": fwd_maps["hecate_9_6um"],
        }
        fam_rev = {
            "unet": 0.5 * (rev_maps["argus_v3"] + rev_maps["argus_v3_ik_clean"]),
            "v8in": rev_maps["ink_8um_v8in"],
            "hecate": rev_maps["hecate_9_6um"],
        }
        cons_fwd = hunter.cross_architecture_consensus(fam_fwd, opposite_maps=fam_rev, valid=ens_valid)
        cons_rev = hunter.cross_architecture_consensus(fam_rev, opposite_maps=fam_fwd, valid=ens_valid)
        fwd_maps["ensemble_3fam_mean"] = cons_fwd["mean"]
        rev_maps["ensemble_3fam_mean"] = cons_rev["mean"]
        fwd_maps["ensemble_3fam_geom"] = cons_fwd["geom_consensus"]
        rev_maps["ensemble_3fam_geom"] = cons_rev["geom_consensus"]
        fwd_maps["ensemble_3fam_dir"] = cons_fwd["directional"]
        rev_maps["ensemble_3fam_dir"] = cons_rev["directional"]
        for ek in ("ensemble_3fam_mean", "ensemble_3fam_geom", "ensemble_3fam_dir"):
            cov_maps[ek] = ens_valid

        # Score every model and ensemble strictly over its own evaluated support mask
        scores_out = {}
        for mname, fwd_prob in fwd_maps.items():
            scores_out[mname] = score_segment_map(
                fwd_prob, rev_maps[mname], ink, supervised, dist_to_ink, mask=cov_maps[mname]
            )
            sc = scores_out[mname]
            print(
                f"    {mname:20s} | AUC={sc['auc']:.4f} (rev={sc['reverse_auc']:.4f}) | "
                f"Dice={sc['dice_best']:.4f}@{sc['dice_best_threshold']:.2f} | "
                f"bg@80%={sc['bg_at_80_recall']*100:.2f}% | far8@0.50={sc['far8_fpr@0.50']*100:.2f}%",
                flush=True,
            )

        # Cross-model Pearson correlation matrix on supervised pixels (proves genuine independence!)
        keys_corr = ["argus_v3", "argus_v3_ik_clean", "reader_v3", "ink_8um_v8in", "hecate_9_6um"]
        mat = np.stack([fwd_maps[k][supervised].astype(np.float64) for k in keys_corr], axis=0)
        corr_np = np.corrcoef(mat)
        corr_dict = {k: {k2: round(float(corr_np[i, j]), 4) for j, k2 in enumerate(keys_corr)} for i, k in enumerate(keys_corr)}

        vname = save_segment_comparison_png(
            run_dir / "visuals" / f"{seg['sample_id']}_{sid}_compare.png",
            ct_mid=ct_mid, ink=ink, supervised=supervised, maps=fwd_maps,
        )
        visual_files.append(vname)
        seg_results[sid] = {
            "sample_id": seg["sample_id"],
            "pixel_size_um": seg["pixel_size_um"],
            "shape_zyx": list(vol.shape),
            "elapsed_s": round(time.perf_counter() - t_seg, 1),
            "scores": scores_out,
            "pairwise_corr_supervised": corr_dict,
            "visual": vname,
        }

    # 3. Optional: evaluate all 3 families on Step 1 w040 HerculeX meshes + air-gap controls
    w040_out = None
    if args.w040_run_dir is not None and args.w040_run_dir.is_dir():
        w040_out = _eval_w040_fitted_and_airgap(
            args.w040_run_dir, unet_models, v8in_model, hecate_model, run_dir, args
        )

    # Aggregate mean AUC across all PHerc0841 segments
    all_keys = list(next(iter(seg_results.values()))["scores"].keys())
    mean_pherc0841 = {
        k: {
            "mean_auc": float(np.mean([seg_results[s]["scores"][k]["auc"] for s in seg_results])),
            "mean_dice_best": float(np.mean([seg_results[s]["scores"][k]["dice_best"] for s in seg_results])),
            "mean_bg_at_80_recall": float(np.mean([seg_results[s]["scores"][k]["bg_at_80_recall"] for s in seg_results])),
            "mean_far8_fpr@0.50": float(np.mean([seg_results[s]["scores"][k]["far8_fpr@0.50"] for s in seg_results])),
        }
        for k in all_keys
    }

    summary = {
        "run_id": run_id,
        "gpu": live_gpu,
        "cuda": torch.version.cuda,
        "finished_utc": datetime.now(UTC).isoformat(),
        "pherc0841_aggregate": mean_pherc0841,
        "pherc0841_segments": seg_results,
        "w040_herculex_diverse": w040_out,
        "visuals": visual_files,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 84, flush=True)
    print("STEP 2 AGGREGATE (NEVER-SEEN PHerc0841, 3 SEGMENTS):", flush=True)
    for k, m in mean_pherc0841.items():
        print(
            f"  {k:20s} | mean_AUC={m['mean_auc']:.4f} | mean_Dice={m['mean_dice_best']:.4f} | "
            f"mean_bg@80%={m['mean_bg_at_80_recall']*100:.2f}% | mean_far8@0.50={m['mean_far8_fpr@0.50']*100:.2f}%",
            flush=True,
        )
    if args.zip:
        zpath = run_dir.with_name(f"{run_id}_report.zip")
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            for f in sorted(run_dir.rglob("*")):
                if f.is_file():
                    zf.write(f, f"{run_id}/{f.relative_to(run_dir).as_posix()}")
        print(f"ZIP: {zpath} ({zpath.stat().st_size / 1e6:.2f} MB)", flush=True)
    print("=" * 84, flush=True)
    return 0


def _eval_w040_fitted_and_airgap(
    w040_dir: Path,
    unet_models: dict[str, Any],
    v8in_model: Any,
    hecate_model: Any,
    run_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Re-render Step 1's saved w040 HerculeX meshes with 24 layers and test all 3 families + air-gap controls."""
    import colab_stage1_herculex as s1

    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import mesh_audit, stage1, tifxyz
    from vesuvius_lab import registration as reg

    print("\n[step2] === Re-evaluating Step 1 w040 HerculeX meshes + air-gap controls (3 families) ===", flush=True)
    manifest, _ = stage1.load_sealed(Path("configs/stage1/herculex_pherc0139_w040_v6"))
    ref_spec, ct_spec = manifest["reference"], manifest["ct"]
    ref_mesh = tifxyz.load_verified(w040_dir / "reference" / "mesh", ref_spec["mesh"]["sha256"])
    canvas = tuple(ref_spec["labels"]["shape"])
    labels = {}
    for name in ("inklabels", "supervision"):
        uri = f"{ref_spec['labels']['uri']}/{name}.zarr/{ref_spec['labels']['level']}"
        labels[name] = np.asarray(baseline.open_s3_array(uri)[:]) > 0
    ct = cs.open_s3_volume(
        f"{ct_spec['uri']}/0", s1.S3_OPTIONS,
        expected=cs.ArraySpec(tuple(ct_spec["level_0"]["shape_zyx"]), tuple(ct_spec["level_0"]["chunks"])),
        expected_zarray_sha256=ct_spec["level_0"]["zarray_sha256"],
        cache_dir=Path("/content/ct_cache"), max_cached_chunks=1024,
    )
    conventions, crop = ref_spec["conventions"], ref_spec["crop"]
    r0, r1 = crop["rows"]
    c0, c1 = crop["cols"]
    supervised = labels["supervision"][r0:r1, c0:c1]
    ink = labels["inklabels"][r0:r1, c0:c1] & supervised
    pad = 128
    ink_ctx = labels["inklabels"][max(0, r0 - pad) : min(canvas[0], r1 + pad), max(0, c0 - pad) : min(canvas[1], c1 + pad)]
    dist_ctx = ndimage.distance_transform_edt(~ink_ctx)
    dist_to_ink = dist_ctx[r0 - max(0, r0 - pad) : r1 - max(0, r0 - pad), c0 - max(0, c0 - pad) : c1 - max(0, c0 - pad)]

    ref = {
        "mesh": ref_mesh, "ink": labels["inklabels"], "supervised": labels["supervision"], "ct": ct,
        "canvas_valid": stage1.canvas_validity(ref_mesh.mesh, canvas, conventions["pixel"]),
        "render_limits": stage1.render_limits(ref_mesh.mesh, canvas, conventions["pixel"]),
    }

    # Load all saved contributing meshes from w040_dir/meshes/{fitted,sampling}
    normals_ref, known_ref = reg.reference_normals(
        ref_mesh.mesh, normal_convention=conventions["normal"], normal_sign=conventions["normal_sign"]
    )
    reg_spec = manifest["registration"]
    ref_index = reg.ProjectionGrid.of(ref_mesh.mesh)
    pieces = []
    for sdir in sorted((w040_dir / "meshes" / "sampling").iterdir()):
        if not sdir.is_dir():
            continue
        pname = sdir.name
        fdir = w040_dir / "meshes" / "fitted" / pname
        sampling = tifxyz.load_verified(sdir, tifxyz.folder_sha256(sdir))
        fitted = tifxyz.load_verified(fdir, tifxyz.folder_sha256(fdir))
        found = reg.match_reference_nodes(
            ref_mesh.mesh, normals_ref, known_ref, sampling.mesh,
            search_distance=reg_spec["search_distance_vox"], min_abs_cosine=reg_spec["min_abs_normal_cosine"],
        )
        winding = reg.winding_consistency(found, reg_spec["winding_consistency_tolerance_vox"])
        median = winding["median_offset_vox"]
        if median is not None:
            median *= conventions["normal_sign"] * (1 if conventions["normal"] == "row_cross_col" else -1)
        winding.update(
            reg.fitted_winding_support(
                fitted.mesh, ref_mesh.mesh, index=ref_index,
                search_distance=reg_spec["search_distance_vox"], min_abs_cosine=reg_spec["min_abs_normal_cosine"],
                tolerance=reg_spec["winding_consistency_tolerance_vox"], median=median,
            )
        )
        cal = s1.calibrate_piece(sampling.mesh, ct, manifest)
        pieces.append({
            "name": pname, "fitted": fitted, "sampling": sampling,
            "source": mesh_audit.source_id(sampling.mesh), "match": found, "winding": winding, "calibration": cal,
        })

    s1.audit_pieces(pieces, manifest)
    mapping, keep = s1.register_crop(pieces, ref, manifest)

    # Render 24-layer stacks around each piece's calibrated depth center
    cand_settings = manifest["sampling"]["candidate"]
    render_tile = int(manifest["sampling"]["render_tile_px"])
    all_names = ["argus_v3", "argus_v3_ik_clean", "reader_v3", "ink_8um_v8in", "hecate_9_6um"]
    cand_fwd = {m: np.zeros(supervised.shape, dtype=np.float32) for m in all_names}
    cand_rev = {m: np.zeros(supervised.shape, dtype=np.float32) for m in all_names}
    cand_cov = {m: np.zeros(supervised.shape, dtype=bool) for m in all_names}
    covered = np.zeros(supervised.shape, dtype=bool)
    air_sources = []
    panel_px = int(manifest["controls"]["panel_px"])
    um = float(ct_spec["pixel_size_um"])

    def _infer_all_24(
        stack_24: np.ndarray, valid_2d: np.ndarray, eval_2d: np.ndarray | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        f_out, r_out, c_out = {}, {}, {}
        sub17 = diverse_models.select_central_layers(stack_24, 17, reverse=False)
        for mname, entry in unet_models.items():
            maps, _ = fi.sliding_window_predict(
                sub17,
                entry["predict"],
                patch_size=entry["patch_size"],
                stride=entry["stride"],
                batch_size=entry["batch_size"],
                reverse=True,
                workers=4,
            )
            f_out[mname] = maps["forward"]
            r_out[mname] = maps["reverse"]
            c_out[mname] = np.asarray(valid_2d, dtype=bool).copy()
        f_out["ink_8um_v8in"], v8_cov_f = diverse_models.predict_v8in(
            v8in_model,
            stack_24,
            valid_mask=valid_2d,
            eval_mask=eval_2d,
            reverse=False,
            stride=args.v8in_stride,
            batch_size=args.v8in_batch_size,
        )
        r_out["ink_8um_v8in"], v8_cov_r = diverse_models.predict_v8in(
            v8in_model,
            stack_24,
            valid_mask=valid_2d,
            eval_mask=eval_2d,
            reverse=True,
            stride=args.v8in_stride,
            batch_size=args.v8in_batch_size,
        )
        c_out["ink_8um_v8in"] = valid_2d & np.asarray(v8_cov_f, dtype=bool) & np.asarray(v8_cov_r, dtype=bool)
        f_out["hecate_9_6um"], hc_cov_f = diverse_models.predict_hecate(
            hecate_model, stack_24, src_spacing_um=um, valid_mask=valid_2d, eval_mask=eval_2d, reverse=False,
            stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16"
        )
        r_out["hecate_9_6um"], hc_cov_r = diverse_models.predict_hecate(
            hecate_model, stack_24, src_spacing_um=um, valid_mask=valid_2d, eval_mask=eval_2d, reverse=True,
            stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16"
        )
        c_out["hecate_9_6um"] = valid_2d & np.asarray(hc_cov_f, dtype=bool) & np.asarray(hc_cov_r, dtype=bool)
        return f_out, r_out, c_out

    for slot, idx in enumerate(keep):
        piece = pieces[idx]
        region = s1.candidate_region(piece, mapping, slot)
        if region is None or not piece["calibration"]["evaluable"]:
            continue
        mesh = piece["sampling"].mesh
        cal = piece["calibration"]
        patch = tifxyz.pixel_surface(
            mesh,
            region[0],
            region[1],
            normal_convention=cand_settings["normal_convention"],
            pixel_convention=cand_settings["pixel_convention"],
            normal_sign=int(cal["orientation"]["applied_sign"]),
        )
        center = float(cal["depth_alignment"]["window_center_vox"])
        offsets_24 = tuple(center + (i - 11.5) for i in range(24))
        stack_24, measured_24 = cs.sample_layers(
            ct, patch.points, patch.normals, patch.valid, offsets_24, tile=render_tile, with_support=True
        )
        stride = mesh.stride
        y, x = np.ogrid[region[0][0] : region[0][1], region[1][0] : region[1][1]]
        face_ok = piece["face_support"].at(*np.broadcast_arrays(y / stride, x / stride))
        valid = patch.valid & measured_24.all(axis=0) & face_ok
        stack_24[:, ~valid] = 0
        origin = (region[0][0], region[1][0])
        # Build exact piece-space mask of supervised w040 crop pixels owned by this piece
        mine_sup = (mapping.owner == slot) & supervised
        eval_piece = np.zeros(valid.shape, dtype=bool)
        if mine_sup.any():
            pr = np.rint(mapping.row[mine_sup] * stride - origin[0]).astype(np.int64)
            pc = np.rint(mapping.col[mine_sup] * stride - origin[1]).astype(np.int64)
            inb = (pr >= 0) & (pr < valid.shape[0]) & (pc >= 0) & (pc < valid.shape[1])
            eval_piece[pr[inb], pc[inb]] = True
            eval_piece = ndimage.binary_dilation(eval_piece, iterations=2)
        f_maps, r_maps, c_maps = _infer_all_24(stack_24, valid, eval_2d=eval_piece)
        for mname in all_names:
            mine, vals, ok_m = s1.to_canvas(f_maps[mname], c_maps[mname], origin, mapping, slot, stride)
            cand_fwd[mname][mine] = vals
            mine_r, vals_r, ok_r = s1.to_canvas(r_maps[mname], c_maps[mname], origin, mapping, slot, stride)
            cand_rev[mname][mine_r] = vals_r
            cand_cov[mname][mine] = ok_m & ok_r & piece["face_support"].at(mapping.row[mine], mapping.col[mine])
        mine_c, _, ok_c = s1.to_canvas(valid.astype(np.float32), valid, origin, mapping, slot, stride)
        ok_c &= piece["face_support"].at(mapping.row[mine_c], mapping.col[mine_c])
        covered[mine_c] = ok_c

        owned = s1.owned_pixels(mapping, slot, stride, origin, valid.shape)
        block_row, block_col = mesh.meta.get("block", (0, 0))
        for ty, tx in stage1.tiles_inside(valid.shape, panel_px):
            tv = stage1.extract_tile(valid, ty, tx, panel_px, False)
            if float(tv.mean()) < 0.5:
                continue
            py = int(block_row * stride) + ty + np.arange(panel_px, dtype=np.int64)
            px = int(block_col * stride) + tx + np.arange(panel_px, dtype=np.int64)
            air_sources.append({
                "source_id": piece["source"], "grid_pixels": (py[:, None] << 32) | px[None, :],
                "points": stage1.extract_tile(patch.points, ty, tx, panel_px, 0.0),
                "normals": stage1.extract_tile(patch.normals, ty, tx, panel_px, 0.0),
                "valid": tv, "owned": stage1.extract_tile(owned, ty, tx, panel_px, False),
            })

    # Air-gap controls with 24-layer stacks across ALL 3 families + consensus (strict support masks!)
    air_keys = [*all_names, "ensemble_3fam_mean", "ensemble_3fam_geom", "ensemble_3fam_dir"]
    air_acc = {k: {"n": 0, "ge50": 0, "ge30": 0, "sum": 0.0} for k in air_keys}
    claimed = (set(), set())
    source_grids: dict[Any, set[int]] = {}
    for src in air_sources[:6]:
        ctrl = s1.build_air_gap(ct, src["points"], src["normals"], src["valid"], manifest)
        # Re-sample 24 layers around the exact same 3D cleared air centres (ctrl["centres"] is [3, H, W])
        air_stack_24, air_meas = cs.sample_layers(
            ct,
            ctrl["centres"],
            src["normals"],
            ctrl["cleared"],
            tuple(i - 11.5 for i in range(24)),
            tile=render_tile,
            with_support=True,
        )
        air_valid = ctrl["cleared"] & air_meas.all(axis=0)
        air_stack_24[:, ~air_valid] = 0
        air_eval = ctrl["scored"] & air_valid & src["owned"]
        f_air, r_air, c_air_maps = _infer_all_24(air_stack_24, air_valid, eval_2d=air_eval)
        air_ens_valid = air_valid & c_air_maps["ink_8um_v8in"] & c_air_maps["hecate_9_6um"]
        fam_af = {"unet": 0.5 * (f_air["argus_v3"] + f_air["argus_v3_ik_clean"]), "v8in": f_air["ink_8um_v8in"], "hecate": f_air["hecate_9_6um"]}
        fam_ar = {"unet": 0.5 * (r_air["argus_v3"] + r_air["argus_v3_ik_clean"]), "v8in": r_air["ink_8um_v8in"], "hecate": r_air["hecate_9_6um"]}
        c_air = hunter.cross_architecture_consensus(fam_af, opposite_maps=fam_ar, valid=air_ens_valid)
        f_air["ensemble_3fam_mean"] = c_air["mean"]
        f_air["ensemble_3fam_geom"] = c_air["geom_consensus"]
        f_air["ensemble_3fam_dir"] = c_air["directional"]
        for ek in ("ensemble_3fam_mean", "ensemble_3fam_geom", "ensemble_3fam_dir"):
            c_air_maps[ek] = air_ens_valid
        unique = stage1.claim_air_pixels(
            src["points"], ctrl["centres"], ctrl["scored"] & air_valid & src["owned"], claimed,
            grid_pixels=src["grid_pixels"], claimed_grid=source_grids.setdefault(src["source_id"], set()),
        )
        for k in air_keys:
            vals = f_air[k][unique & c_air_maps[k]]
            air_acc[k]["n"] += int(vals.size)
            air_acc[k]["ge50"] += int((vals >= 0.50).sum())
            air_acc[k]["ge30"] += int((vals >= 0.30).sum())
            air_acc[k]["sum"] += float(vals.sum())

    # Ensembles on w040 fitted crop strictly over common model support
    ens_covered = covered & cand_cov["ink_8um_v8in"] & cand_cov["hecate_9_6um"]
    fam_wf = {"unet": 0.5 * (cand_fwd["argus_v3"] + cand_fwd["argus_v3_ik_clean"]), "v8in": cand_fwd["ink_8um_v8in"], "hecate": cand_fwd["hecate_9_6um"]}
    fam_wr = {"unet": 0.5 * (cand_rev["argus_v3"] + cand_rev["argus_v3_ik_clean"]), "v8in": cand_rev["ink_8um_v8in"], "hecate": cand_rev["hecate_9_6um"]}
    c_wf = hunter.cross_architecture_consensus(fam_wf, opposite_maps=fam_wr, valid=ens_covered)
    c_wr = hunter.cross_architecture_consensus(fam_wr, opposite_maps=fam_wf, valid=ens_covered)
    cand_fwd["ensemble_3fam_mean"], cand_rev["ensemble_3fam_mean"] = c_wf["mean"], c_wr["mean"]
    cand_fwd["ensemble_3fam_geom"], cand_rev["ensemble_3fam_geom"] = c_wf["geom_consensus"], c_wr["geom_consensus"]
    cand_fwd["ensemble_3fam_dir"], cand_rev["ensemble_3fam_dir"] = c_wf["directional"], c_wr["directional"]
    for ek in ("ensemble_3fam_mean", "ensemble_3fam_geom", "ensemble_3fam_dir"):
        cand_cov[ek] = ens_covered

    fitted_scores = {}
    for k in air_keys:
        sc = score_segment_map(cand_fwd[k], cand_rev[k], ink, supervised, dist_to_ink, mask=cand_cov[k])
        a = air_acc[k]
        sc["air_gap_px"] = a["n"]
        sc["air_gap_fpr@0.50"] = a["ge50"] / max(a["n"], 1)
        sc["air_gap_fpr@0.30"] = a["ge30"] / max(a["n"], 1)
        sc["air_gap_mean"] = a["sum"] / max(a["n"], 1)
        fitted_scores[k] = sc
        print(
            f"  w040 {k:20s} | fit_AUC={sc['auc']:.4f} (rev={sc['reverse_auc']:.4f}) | "
            f"Dice={sc['dice_best']:.4f} | air@0.50={sc['air_gap_fpr@0.50']*100:.3f}% | air@0.30={sc['air_gap_fpr@0.30']*100:.3f}%",
            flush=True,
        )

    return {"covered_supervised_frac": float((supervised & covered).mean() / max(float(supervised.mean()), 1e-8)), "scores": fitted_scores}


if __name__ == "__main__":
    raise SystemExit(main())
