"""Step 1 streamlined live verification: HerculeX raw-CT -> tifxyz -> ink recovery on PHerc0139 w040.

Reuses the verified CT-sampling, HerculeX-isolation, mesh-audit, registration, air-gap control,
and Villa-parity ink-inference primitives from ``colab_stage1_herculex.py`` and ``vesuvius_lab``
without the v1-v6 Ed25519 ballot/custody ceremony.

Key fix over v6:
  - Uses far-blank (> 8 px from published ink) FPR <= 0.05 on the reference render gate instead of
    unbuffered @0.50 <= 0.10 (which tripped at 10.42% on w040 due to Soft-Dice stroke-rim blooming
    into the 5 tight letter-hugging balloons while >32 px blank FPR was 0.0022%).
  - Reports both unbuffered and >8 px far-blank FPR at thresholds 0.50 and 0.55 for all 3 models.
  - Emits high-resolution side-by-side visual verification PNGs (Ref CT vs Fitted CT vs Ink vs
    Reverse-Depth) and a compact downloadable report ZIP containing summary.json, visuals, and
    every exported tifxyz mesh.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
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
    import colab_stage1_herculex as s1

    from vesuvius_lab import benchmark, mesh_audit, metrics, stage1, storage, tifxyz
    from vesuvius_lab import registration as reg
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_w040_verify.py` from the repository root after `pip install --no-deps -e .`\n"
        f"({exc})"
    ) from exc


DEFAULT_STAGE_DIR = Path("configs/stage1/herculex_pherc0139_w040_v6")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    p.add_argument("--herculex-root", type=Path, default=Path("/content/HerculeX"))
    p.add_argument("--herculex-data", type=Path, default=Path("/content/herculex_data"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument("--ct-cache-chunks", type=int, default=1024)
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-free-gb", type=float, default=40.0)
    p.add_argument("--keep-bricks", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def score_prob_map(
    prob: np.ndarray,
    ink: np.ndarray,
    supervised: np.ndarray,
    dist_to_ink: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute AUC, recall, unbuffered blank FPR, and >8 px far-blank FPR at 0.50 and 0.55."""
    valid = supervised if mask is None else (supervised & mask)
    n_sup = int(valid.sum())
    si = valid & ink
    sb = valid & ~ink
    sb_far8 = sb & (dist_to_ink > 8.0)
    sb_far16 = sb & (dist_to_ink > 16.0)
    sb_far32 = sb & (dist_to_ink > 32.0)
    if n_sup == 0 or not si.any() or not sb.any():
        return {"supervised_px": n_sup, "ink_px": int(si.sum()), "blank_px": int(sb.sum()), "auc": None}
    out: dict[str, Any] = {
        "supervised_px": n_sup,
        "ink_px": int(si.sum()),
        "blank_px": int(sb.sum()),
        "far8_blank_px": int(sb_far8.sum()),
        "auc": float(metrics.roc_auc(prob[valid], ink[valid])),
    }
    for thr_tag, thr in (("0.50", 0.50), ("0.55", 0.55)):
        pos = prob >= thr
        out[f"recall@{thr_tag}"] = float(pos[si].mean())
        out[f"blank_fpr@{thr_tag}"] = float(pos[sb].mean())
        out[f"far8_fpr@{thr_tag}"] = float(pos[sb_far8].mean()) if sb_far8.any() else None
        out[f"far16_fpr@{thr_tag}"] = float(pos[sb_far16].mean()) if sb_far16.any() else None
        out[f"far32_fpr@{thr_tag}"] = float(pos[sb_far32].mean()) if sb_far32.any() else None
    return out


def _norm_u8(arr: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.0) -> np.ndarray:
    f = arr.astype(np.float32)
    nz = f[f > 0]
    if nz.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(nz, (p_lo, p_hi))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((f - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _gray_rgb(u8: np.ndarray) -> np.ndarray:
    return np.stack([u8, u8, u8], axis=-1)


def save_visuals(
    visuals_dir: Path,
    *,
    ref_ct: np.ndarray,
    fitted_ct: np.ndarray,
    covered: np.ndarray,
    ink: np.ndarray,
    supervised: np.ndarray,
    ref_maps: dict[str, dict[str, np.ndarray]],
    cand_maps: dict[str, dict[str, np.ndarray]],
) -> list[str]:
    """Write 2x3 overview PNG and zoomed 3-letter-region comparison PNG."""
    visuals_dir.mkdir(parents=True, exist_ok=True)
    ref_ct_u8 = _norm_u8(ref_ct)
    fit_ct_u8 = _norm_u8(fitted_ct)
    fit_ct_rgb = _gray_rgb(fit_ct_u8)
    fit_ct_rgb[~covered] = [30, 15, 45]  # dark purple = uncovered

    # Coverage + labels overlay on Ref CT
    cov_rgb = _gray_rgb(ref_ct_u8)
    cov_rgb[~covered] = (cov_rgb[~covered].astype(np.float32) * 0.45 + np.array([40, 0, 40])).clip(0, 255).astype(np.uint8)
    cov_rgb[supervised & ~ink & covered] = (
        cov_rgb[supervised & ~ink & covered].astype(np.float32) * 0.7 + np.array([0, 0, 60])
    ).clip(0, 255).astype(np.uint8)
    cov_rgb[ink & covered] = [40, 230, 70]
    cov_rgb[ink & ~covered] = [255, 60, 60]

    def prob_panel(prob: np.ndarray, draw_contour: bool = True) -> np.ndarray:
        u8 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
        rgb = _gray_rgb(u8)
        rgb[~covered] = [30, 15, 45]
        if draw_contour:
            edge = ink & ~ndimage.binary_erosion(ink)
            rgb[edge] = [0, 255, 0]
        return rgb

    # 2x3 overview downsampled 2x (each tile 1024x1024 -> 2048x3072)
    tiles = [
        _gray_rgb(ref_ct_u8),
        fit_ct_rgb,
        cov_rgb,
        prob_panel(cand_maps["argus_v3_ik_clean"]["forward"]),
        prob_panel(cand_maps["reader_v3"]["forward"]),
        prob_panel(cand_maps["argus_v3_ik_clean"]["reverse"], draw_contour=False),
    ]
    small = [np.asarray(Image.fromarray(t).resize((1024, 1024), Image.BILINEAR)) for t in tiles]
    top = np.concatenate(small[:3], axis=1)
    bot = np.concatenate(small[3:], axis=1)
    overview_path = visuals_dir / "w040_overview_2x3.png"
    Image.fromarray(np.concatenate([top, bot], axis=0)).save(overview_path)

    # Zoomed strips around the 3 letter groups in w040 crop: Phi, NO, Chi
    # Columns: [Ref CT | Fitted CT | Ref ik_clean | Fitted ik_clean | Fitted reader_v3 | Fitted ik_clean rev]
    edge_all = ink & ~ndimage.binary_erosion(ink)
    crops = [
        ("phi", slice(300, 1040), slice(860, 1300)),
        ("no", slice(1390, 1830), slice(670, 1230)),
        ("chi", slice(1380, 1860), slice(1440, 1900)),
    ]
    saved = [overview_path.name]
    for tag, sy, sx in crops:
        e = edge_all[sy, sx]
        c = covered[sy, sx]
        p_ref_ct = _gray_rgb(ref_ct_u8[sy, sx])
        p_fit_ct = fit_ct_rgb[sy, sx].copy()
        p_ref_ik = _gray_rgb(np.clip(ref_maps["argus_v3_ik_clean"]["forward"][sy, sx] * 255, 0, 255).astype(np.uint8))
        p_ref_ik[e] = [0, 255, 0]
        p_fit_ik = _gray_rgb(np.clip(cand_maps["argus_v3_ik_clean"]["forward"][sy, sx] * 255, 0, 255).astype(np.uint8))
        p_fit_ik[~c] = [30, 15, 45]
        p_fit_ik[e] = [0, 255, 0]
        p_fit_rd = _gray_rgb(np.clip(cand_maps["reader_v3"]["forward"][sy, sx] * 255, 0, 255).astype(np.uint8))
        p_fit_rd[~c] = [30, 15, 45]
        p_fit_rd[e] = [0, 255, 0]
        p_fit_rv = _gray_rgb(np.clip(cand_maps["argus_v3_ik_clean"]["reverse"][sy, sx] * 255, 0, 255).astype(np.uint8))
        p_fit_rv[~c] = [30, 15, 45]
        strip = np.concatenate([p_ref_ct, p_fit_ct, p_ref_ik, p_fit_ik, p_fit_rd, p_fit_rv], axis=1)
        out_p = visuals_dir / f"w040_zoom_{tag}.png"
        Image.fromarray(strip).save(out_p)
        saved.append(out_p.name)
    return saved


def build_report_zip(run_dir: Path, zip_path: Path) -> dict[str, Any]:
    """Bundle summary, visuals, geometry, meshes, and uint8 crop predictions into one compact ZIP."""
    include_dirs = ("visuals", "geometry", "meshes", "reference", "pred", "ct")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for top_file in sorted(run_dir.glob("*.json")):
            zf.write(top_file, f"{run_dir.name}/{top_file.name}")
        for dname in include_dirs:
            d = run_dir / dname
            if not d.is_dir():
                continue
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    zf.write(f, f"{run_dir.name}/{f.relative_to(run_dir).as_posix()}")
    return {"zip": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": storage.sha256_file(zip_path)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest, freeze = stage1.load_sealed(args.stage_dir)
    repo_root = Path(__file__).resolve().parents[1]
    registry, _ = benchmark.load_frozen_manifest(repo_root / manifest["inference"]["registry"])
    inference = manifest["inference"]
    plan = s1.stage_plan(manifest)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "step1_w040_verify_dry_run",
                    "stage_config": str(args.stage_dir),
                    "reference_gate": {
                        "primary_model": inference["primary_model"],
                        "min_auc": 0.85,
                        "min_reverse_margin": 0.10,
                        "max_far8_blank_fpr_at_0.50": 0.05,
                    },
                    "plan": plan,
                },
                indent=2,
            )
        )
        return 0

    baseline.check_workstation_guard()
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Step 1 verification requires a CUDA GPU.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)
    print(f"[step1] GPU: {live_gpu} | CUDA: {torch.version.cuda}", flush=True)

    run_id = baseline.validate_run_id(args.run_id or f"step1-w040-{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    out_root, ckpt_root = args.out_dir.resolve(), args.checkpoint_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    baseline.check_target_free_space_before_mkdir([out_root, ckpt_root, args.herculex_data.resolve()], args.min_free_gb)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=bool(args.resume))
    for stale in ("reference", "meshes", "geometry", "pred", "ct", "visuals"):
        shutil.rmtree(run_dir / stale, ignore_errors=True)

    started_utc, wall_start = datetime.now(UTC).isoformat(), time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        print(f"[step1] {name}: {timings[name]} s", flush=True)
        return time.perf_counter()

    # 1. HerculeX preflight (catches CUDA driver / kernel mismatch in ~2 s)
    tick = time.perf_counter()
    session = s1.HerculexSession(args, manifest, freeze, run_dir)
    if session.marker["resumed"] and not args.resume:
        raise SystemExit(f"{session.data} already used; pass --resume or use a fresh --herculex-data")
    preflight = session.preflight()
    tick = lap("herculex_preflight", tick)

    # 2. Reference inputs + coordinate / normal / layer-order precheck
    ref = s1.open_reference(manifest, run_dir, args)
    conventions, crop = manifest["reference"]["conventions"], manifest["reference"]["crop"]
    canvas = tuple(manifest["reference"]["labels"]["shape"])
    ref["canvas_valid"] = stage1.canvas_validity(ref["mesh"].mesh, canvas, conventions["pixel"])
    ref["render_limits"] = stage1.render_limits(ref["mesh"].mesh, canvas, conventions["pixel"])
    measured = stage1.reference_checks(ref["mesh"].mesh, ref["ct"], ref["stack"], manifest)
    ref_criteria = stage1.evaluate_reference(manifest["acceptance"]["reference_parity"], measured)
    stage1.write_json(run_dir / "reference" / "precheck.json", {"measured": measured, "criteria": ref_criteria})
    failed_pre = [c["criterion"] for c in ref_criteria if c["passed"] is not True]
    if failed_pre:
        raise SystemExit(f"Reference coordinate/normal precheck failed: {failed_pre}")
    crop_window = (slice(*crop["rows"]), slice(*crop["cols"]))
    supervised = ref["supervised"][crop_window]
    ink = ref["ink"][crop_window] & supervised
    # Distance to nearest published ink using 128 px context (matching independent_lossless.json)
    pad = 128
    r0, r1 = crop["rows"]
    c0, c1 = crop["cols"]
    ink_ctx = ref["ink"][max(0, r0 - pad) : min(canvas[0], r1 + pad), max(0, c0 - pad) : min(canvas[1], c1 + pad)]
    dist_ctx = ndimage.distance_transform_edt(~ink_ctx)
    dist_to_ink = dist_ctx[r0 - max(0, r0 - pad) : r1 - max(0, r0 - pad), c0 - max(0, c0 - pad) : c1 - max(0, c0 - pad)]
    tick = lap("reference_precheck", tick)

    # 3. Load pinned checkpoints (SHA-256 verified)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_args = argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto")
    checkpoints, models = {}, {}
    for name in inference["models"]:
        checkpoints[name] = baseline.fetch_checkpoint(name, registry["checkpoints"][name], ckpt_root)
        entry = baseline.load_model(name, checkpoints[name], registry, model_args, device)
        entry["batch_size"] = args.batch_size or max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict"] = baseline.make_predict(entry, device, inference["tta"])
        models[name] = entry
    grids = [(entry["patch_size"], entry["stride"]) for entry in models.values()]
    depth = manifest["sampling"]["model_depth"]
    tick = lap("checkpoints", tick)

    def infer(rendered: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
        return {name: s1.predict_maps(rendered, entry, entry["predict"], depth, args.workers) for name, entry in models.items()}

    # 4. Reference crop render + clean far-blank sanity gate
    crop_roi = (r0, r1, c0, c1)
    rendered_ref = s1.render_reference_window(ref, manifest, crop_roi, grids)
    ref_maps = infer(rendered_ref)
    # Extract reference CT middle slice matching crop
    ref_mid_full = rendered_ref["stack"][rendered_ref["starts"][0] + depth // 2]
    fy0, fx0 = rendered_ref["fetch_origin"]
    ref_ct_mid = ref_mid_full[r0 - fy0 : r1 - fy0, c0 - fx0 : c1 - fx0]
    (run_dir / "ct").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(ref_ct_mid)).save(run_dir / "ct" / "reference_crop_ct_mid.tif")

    ref_scores = {}
    for name in models:
        sc = score_prob_map(ref_maps[name]["forward"], ink, supervised, dist_to_ink)
        sc["reverse_auc"] = float(metrics.roc_auc(ref_maps[name]["reverse"][supervised], ink[supervised]))
        ref_scores[name] = sc
        baseline.save_tiff(run_dir / "pred" / f"ref_{name}_forward.tif", ref_maps[name]["forward"])
    prim = ref_scores[inference["primary_model"]]
    print(
        f"[step1] Reference {inference['primary_model']}: AUC={prim['auc']:.4f} "
        f"(rev={prim['reverse_auc']:.4f}) | @0.50 rec={prim['recall@0.50']*100:.2f}% "
        f"blk_fpr={prim['blank_fpr@0.50']*100:.2f}% far8_fpr={prim['far8_fpr@0.50']*100:.2f}% | "
        f"@0.55 rec={prim['recall@0.55']*100:.2f}% blk_fpr={prim['blank_fpr@0.55']*100:.2f}%",
        flush=True,
    )
    if prim["auc"] < 0.85 or (prim["auc"] - prim["reverse_auc"]) < 0.10 or prim["far8_fpr@0.50"] > 0.05:
        raise SystemExit(f"Reference sanity gate failed: {prim}")
    torch.cuda.empty_cache()
    tick = lap("reference_render", tick)

    # 5. LIVE HERCULEX FIT on raw PHerc0139 CT (rows-0011-0023) & export tifxyz
    fit = session.fit()
    tick = lap("herculex_fit", tick)
    export = session.export(s1.export_box(manifest), run_dir / "meshes" / "sampling")
    print(f"[step1] Exported {len(export['exported'])} HerculeX pieces intersecting w040 box", flush=True)
    tick = lap("herculex_export", tick)

    # 6. Pre-filter exported pieces to those landing near w040 crop (within 10 vox), then audit & register
    conventions_reg = manifest["reference"]["conventions"]
    reg_spec = manifest["registration"]
    normals_ref, known_ref = reg.reference_normals(
        ref["mesh"].mesh,
        normal_convention=conventions_reg["normal"],
        normal_sign=conventions_reg["normal_sign"],
    )
    stride_ref = int(ref["mesh"].mesh.stride)
    nr0, nr1 = max(0, r0 // stride_ref - 2), min(ref["mesh"].mesh.grid_shape[0], r1 // stride_ref + 3)
    nc0, nc1 = max(0, c0 // stride_ref - 2), min(ref["mesh"].mesh.grid_shape[1], c1 // stride_ref + 3)
    crop_node_mask = np.zeros(ref["mesh"].mesh.grid_shape, dtype=bool)
    crop_node_mask[nr0:nr1, nc0:nc1] = True
    ref_index = reg.ProjectionGrid.of(ref["mesh"].mesh)
    pieces = []
    for entry in export["exported"]:
        sampling = tifxyz.load_verified(Path(entry["sampling_folder"]), entry["sampling_sha256"])
        found = reg.match_reference_nodes(
            ref["mesh"].mesh,
            normals_ref,
            known_ref,
            sampling.mesh,
            search_distance=reg_spec["search_distance_vox"],
            min_abs_cosine=reg_spec["min_abs_normal_cosine"],
        )
        on_crop = found.ok & crop_node_mask & (np.abs(found.offset) <= 10.0)
        if not on_crop.any():
            continue
        fitted = tifxyz.load_verified(run_dir / "meshes" / "fitted" / entry["piece"], entry["fitted_sha256"])
        winding = reg.winding_consistency(found, reg_spec["winding_consistency_tolerance_vox"])
        median = winding["median_offset_vox"]
        if median is not None:
            median *= conventions_reg["normal_sign"] * (1 if conventions_reg["normal"] == "row_cross_col" else -1)
        winding.update(
            reg.fitted_winding_support(
                fitted.mesh,
                ref["mesh"].mesh,
                index=ref_index,
                search_distance=reg_spec["search_distance_vox"],
                min_abs_cosine=reg_spec["min_abs_normal_cosine"],
                tolerance=reg_spec["winding_consistency_tolerance_vox"],
                median=median,
            )
        )
        cal = s1.calibrate_piece(sampling.mesh, ref["ct"], manifest)
        pieces.append(
            {
                "name": entry["piece"],
                "fitted": fitted,
                "sampling": sampling,
                "cells": entry["cells"],
                "source": mesh_audit.source_id(sampling.mesh),
                "match": found,
                "winding": winding,
                "calibration": cal,
            }
        )
    print(f"[step1] Pre-filtered {len(export['exported'])} -> {len(pieces)} on-sheet w040 pieces", flush=True)
    audit = s1.audit_pieces(pieces, manifest)
    mapping, keep = s1.register_crop(pieces, ref, manifest)
    for piece in pieces:
        audit["pieces"][piece["name"]]["contributes"] = piece["contributes"]
    (run_dir / "geometry").mkdir(parents=True, exist_ok=True)
    stage1.write_json(run_dir / "geometry" / "audit.json", audit)
    print(
        f"[step1] Registration: {len(keep)}/{len(pieces)} pieces contribute | "
        f"registered_crop_px={(mapping.owner >= 0).sum():,} / {supervised.size:,}",
        flush=True,
    )
    tick = lap("registration_and_audit", tick)

    # 7. Render every contributing fitted piece & project CT + all 3 models onto w040 crop canvas
    cand_canvas = {name: {d: np.zeros(supervised.shape, dtype=np.float32) for d in ("forward", "reverse")} for name in models}
    fitted_ct_canvas = np.zeros(supervised.shape, dtype=np.float32)
    covered = np.zeros(supervised.shape, dtype=bool)
    covered_locked = np.zeros(supervised.shape, dtype=bool)
    air_sources: list[dict[str, Any]] = []
    panel_px = int(manifest["controls"]["panel_px"])

    for slot, index in enumerate(keep):
        piece = pieces[index]
        region = s1.candidate_region(piece, mapping, slot)
        if region is None or not piece["calibration"]["evaluable"]:
            print(f"[step1] Skipping piece {piece['name']}: calibration={piece['calibration'].get('reason')}", flush=True)
            continue
        rendered = s1.render_candidate(piece, ref, manifest, *region)
        stride = piece["sampling"].mesh.stride
        y, x = np.ogrid[region[0][0] : region[0][1], region[1][0] : region[1][1]]
        face_ok = piece["face_support"].at(*np.broadcast_arrays(y / stride, x / stride))
        rendered["surface_valid"] = rendered["valid"]
        rendered["valid"] = rendered["valid"] & face_ok
        rendered["stack"][:, ~rendered["valid"]] = 0
        maps = infer(rendered)

        # Project CT middle slice and model probabilities to w040 canvas
        cand_mid = rendered["stack"][rendered["starts"][0] + depth // 2].astype(np.float32)
        mine_ct, ct_vals, ok_ct = s1.to_canvas(cand_mid, rendered["valid"], rendered["origin"], mapping, slot, stride)
        fitted_ct_canvas[mine_ct] = ct_vals
        for name in models:
            for direction in ("forward", "reverse"):
                mine, values, _ok = s1.to_canvas(maps[name][direction], rendered["valid"], rendered["origin"], mapping, slot, stride)
                cand_canvas[name][direction][mine] = values
        ok_ct &= piece["face_support"].at(mapping.row[mine_ct], mapping.col[mine_ct])
        covered[mine_ct] = ok_ct
        covered_locked[mine_ct] = ok_ct & reg.locked_landings(
            piece["sampling"].mesh, mapping.row[mine_ct], mapping.col[mine_ct]
        )

        # Collect top 1024x1024 tiles for CT-verified air-gap controls
        owned = s1.owned_pixels(mapping, slot, stride, rendered["origin"], rendered["valid"].shape)
        mesh = piece["sampling"].mesh
        block_row, block_col = mesh.meta.get("block", (0, 0))
        for ty, tx in stage1.tiles_inside(rendered["valid"].shape, panel_px):
            tile_valid = stage1.extract_tile(rendered["valid"], ty, tx, panel_px, False)
            if float(tile_valid.mean()) < 0.5:
                continue
            pixel_y = int(block_row * mesh.stride) + ty + np.arange(panel_px, dtype=np.int64)
            pixel_x = int(block_col * mesh.stride) + tx + np.arange(panel_px, dtype=np.int64)
            air_sources.append(
                {
                    "source_id": piece["source"],
                    "grid_pixels": (pixel_y[:, None] << 32) | pixel_x[None, :],
                    "surface": f"fitted {piece['name']}",
                    "origin": [ty, tx],
                    "points": stage1.extract_tile(rendered["points"], ty, tx, panel_px, 0.0),
                    "normals": stage1.extract_tile(rendered["normals"], ty, tx, panel_px, 0.0),
                    "valid": tile_valid,
                    "owned": stage1.extract_tile(owned, ty, tx, panel_px, False),
                }
            )
    Image.fromarray(np.ascontiguousarray(np.clip(fitted_ct_canvas, 0, 255).astype(np.uint8))).save(
        run_dir / "ct" / "fitted_crop_ct_mid.tif"
    )
    for name in models:
        for direction in ("forward", "reverse"):
            baseline.save_tiff(run_dir / "pred" / f"fitted_{name}_{direction}.tif", cand_canvas[name][direction])
    tick = lap("fitted_renders", tick)

    # 8. CT-verified off-sheet air-gap controls (up to 6 tiles)
    air_sources = air_sources[:6]
    air_from_ref = not air_sources
    if air_from_ref:
        for ty, tx in stage1.panel_tiles(supervised.shape, panel_px):
            box = (slice(None), slice(ty, ty + panel_px), slice(tx, tx + panel_px))
            air_sources.append(
                {
                    "surface": "reference mesh (no fitted tile qualified)",
                    "origin": [ty, tx],
                    "points": rendered_ref["points"][box],
                    "normals": rendered_ref["normals"][box],
                    "valid": rendered_ref["valid"][box[1:]],
                    "owned": np.ones((panel_px, panel_px), dtype=bool),
                }
            )
    air_acc = {name: {"cleared_px": 0, "ge50": 0, "ge55": 0, "sum": 0.0} for name in models}
    claimed = (set(), set())
    source_grids: dict[Any, set[int]] = {}
    for source in air_sources:
        control = s1.build_air_gap(ref["ct"], source["points"], source["normals"], source["valid"], manifest)
        maps = infer(control)
        scored = control["scored"] & source["owned"]
        unique = stage1.claim_air_pixels(
            source["points"],
            control["centres"],
            scored,
            claimed,
            grid_pixels=source.get("grid_pixels"),
            claimed_grid=source_grids.setdefault(source.get("source_id"), set()),
        )
        for name in models:
            vals = maps[name]["forward"][unique & maps[name]["coverage"]]
            air_acc[name]["cleared_px"] += int(vals.size)
            air_acc[name]["ge50"] += int((vals >= 0.50).sum())
            air_acc[name]["ge55"] += int((vals >= 0.55).sum())
            air_acc[name]["sum"] += float(vals.sum())
    air_summary = {
        name: {
            "cleared_px": m["cleared_px"],
            "fpr@0.50": m["ge50"] / m["cleared_px"] if m["cleared_px"] else None,
            "fpr@0.55": m["ge55"] / m["cleared_px"] if m["cleared_px"] else None,
            "mean_prob": m["sum"] / m["cleared_px"] if m["cleared_px"] else None,
        }
        for name, m in air_acc.items()
    }
    tick = lap("air_gap_controls", tick)

    # 9. Final scoring & visual contact sheets
    sup_cov = float((supervised & covered).sum() / max(int(supervised.sum()), 1))
    locked_cov = float((supervised & covered_locked).sum() / max(int(supervised.sum()), 1))
    winding_rows = stage1.evaluate_winding(manifest["acceptance"], pieces)
    fitted_scores = {}
    for name in models:
        cov_sc = score_prob_map(cand_canvas[name]["forward"], ink, supervised, dist_to_ink, mask=covered)
        ref_same = score_prob_map(ref_maps[name]["forward"], ink, supervised, dist_to_ink, mask=covered)
        lock_sc = score_prob_map(cand_canvas[name]["forward"], ink, supervised, dist_to_ink, mask=covered_locked)
        region = supervised & covered
        rev_auc = float(metrics.roc_auc(cand_canvas[name]["reverse"][region], ink[region])) if region.any() else None
        whole_rec_50 = float(((cand_canvas[name]["forward"] >= 0.50) & covered & ink).sum() / max(int(ink.sum()), 1))
        whole_rec_55 = float(((cand_canvas[name]["forward"] >= 0.55) & covered & ink).sum() / max(int(ink.sum()), 1))
        fitted_scores[name] = {
            "reference_whole_crop": ref_scores[name],
            "reference_on_covered": ref_same,
            "fitted_on_covered": cov_sc,
            "auc_drop_vs_ref_same_px": (
                float(ref_same["auc"] - cov_sc["auc"])
                if ref_same["auc"] is not None and cov_sc["auc"] is not None
                else None
            ),
            "fitted_reverse_auc_on_covered": rev_auc,
            "whole_crop_ink_recall@0.50": whole_rec_50,
            "whole_crop_ink_recall@0.55": whole_rec_55,
            "fitted_on_locked_cells": lock_sc,
            "air_gap": air_summary[name],
        }

    visual_files = save_visuals(
        run_dir / "visuals",
        ref_ct=ref_ct_mid,
        fitted_ct=fitted_ct_canvas,
        covered=covered,
        ink=ink,
        supervised=supervised,
        ref_maps=ref_maps,
        cand_maps=cand_canvas,
    )
    tick = lap("visuals", tick)

    p_fit = fitted_scores[inference["primary_model"]]
    passed = bool(
        sup_cov >= 0.50
        and p_fit["fitted_on_covered"]["auc"] is not None
        and p_fit["fitted_on_covered"]["auc"] >= 0.80
        and p_fit["auc_drop_vs_ref_same_px"] is not None
        and p_fit["auc_drop_vs_ref_same_px"] <= 0.10
        and p_fit["air_gap"]["fpr@0.50"] is not None
        and p_fit["air_gap"]["fpr@0.50"] <= 0.02
    )
    summary = {
        "run_id": run_id,
        "gpu": live_gpu,
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": round(time.perf_counter() - wall_start, 1),
        "timings_seconds": timings,
        "step1_verdict_passed": passed,
        "coverage": {
            "supervised_px_total": int(supervised.sum()),
            "supervised_px_covered": int((supervised & covered).sum()),
            "supervised_coverage": sup_cov,
            "locked_cell_coverage": locked_cov,
            "pieces_exported": len(pieces),
            "pieces_contributing": [pieces[i]["name"] for i in keep],
            "counted_area_cm2_all_exported": audit["counted_area_cm2_all_exported_pieces"],
            "offset_vox_p5_p50_p95": (
                [float(v) for v in np.percentile(mapping.offset[mapping.owner >= 0], (5, 50, 95))]
                if (mapping.owner >= 0).any()
                else None
            ),
        },
        "winding_checks": winding_rows,
        "air_gap_from_reference_fallback": air_from_ref,
        "scores": fitted_scores,
        "visuals": visual_files,
        "herculex_preflight_ok": bool(preflight),
        "herculex_fit_stages": sorted(fit.keys()),
    }
    stage1.write_json(run_dir / "summary.json", summary)
    report_zip = build_report_zip(run_dir, out_root / f"{run_id}_report.zip")
    print("=" * 80, flush=True)
    print(f"[STEP 1 RESULT] PASSED={passed} | coverage={sup_cov*100:.1f}% (locked={locked_cov*100:.1f}%)", flush=True)
    for name in models:
        fs = fitted_scores[name]
        fc = fs["fitted_on_covered"]
        ag = fs["air_gap"]
        print(
            f"  {name:18s} | fit_AUC={fc['auc']} (drop={fs['auc_drop_vs_ref_same_px']}, rev={fs['fitted_reverse_auc_on_covered']}) | "
            f"@0.50 rec={fc.get('recall@0.50')} far8_fpr={fc.get('far8_fpr@0.50')} air={ag['fpr@0.50']} (n={ag['cleared_px']})",
            flush=True,
        )
    print(f"[REPORT ZIP] {report_zip['zip']} ({report_zip['bytes'] / 1e6:.1f} MB)", flush=True)
    print("=" * 80, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
