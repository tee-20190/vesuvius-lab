"""Single-GPU (or CPU) Colab pipeline: render -> optional z-peak refine -> scale match -> screen -> Gate 1 -> Gate 2.

Completely self-contained against ``vesuvius_lab.villa_reader`` (no external scratchpad paths).
Preserves the exact ``villa@b29f310`` legacy parity path by default while exposing opt-in flags
and ``patches.json`` overrides for:
- Regularized local CT z-peak surface snapping + pre/post flat-sheet quality & wrap-jump metrics.
- Voxel-size scale-matched resampling (e.g. ``8.640 um`` -> ``9.362 um`` or ``7.91 um``).
- Symmetric dual-polarity gating (``fwd/rev`` AND ``rev/fwd``) with local sheet curvature and
  umbilicus/centroid normal-orientation consistency verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
DEFAULT_SHIFTS = list(range(-4, 5))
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, default=JOB, help="Working job directory containing patches.json & meshes/.")
    parser.add_argument(
        "--zpeak-refine",
        action="store_true",
        default=_env_bool("VESUVIUS_ZPEAK_REFINE", False),
        help="Enable regularized local CT z-peak surface snapping before inference.",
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
    args = parser.parse_args(argv)
    if args.dual_polarity:
        args.dual_polarity_mode = "on"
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


def resolve_patch_options(patch_entry: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Merge per-patch overrides from ``patches.json`` on top of CLI/env defaults."""
    shifts = [int(s) for s in patch_entry.get("shifts", DEFAULT_SHIFTS)]
    pixel_um = float(patch_entry.get("pixel_um", 9.362))
    target_raw = patch_entry.get("target_pixel_um", args.target_pixel_um)
    target_pixel_um = float(target_raw) if target_raw is not None else None
    zpeak_refine = bool(patch_entry.get("zpeak_refine", args.zpeak_refine))
    zpeak_max_shift = int(patch_entry.get("zpeak_max_shift", args.zpeak_max_shift))
    zpeak_target_offset = float(patch_entry.get("zpeak_target_offset", args.zpeak_target_offset))
    zpeak_block_px = int(patch_entry.get("zpeak_block_px", args.zpeak_block_px))
    dual_mode = _normalize_dual_mode(patch_entry.get("dual_polarity"), args.dual_polarity_mode)
    return {
        "shifts": shifts,
        "pixel_um": pixel_um,
        "target_pixel_um": target_pixel_um,
        "zpeak_refine": zpeak_refine,
        "zpeak_max_shift": zpeak_max_shift,
        "zpeak_target_offset": zpeak_target_offset,
        "zpeak_block_px": zpeak_block_px,
        "dual_polarity_mode": dual_mode,
    }


def compute_render_offsets(
    shifts: list[int],
    *,
    pixel_um: float,
    target_pixel_um: float | None,
    zpeak_refine: bool,
    zpeak_max_shift: int,
) -> tuple[list[int], list[int]]:
    """Compute ``(render_offsets, working_offsets)`` with enough halo for z-peak & depth scaling."""
    max_shift = max((abs(int(s)) for s in shifts), default=4)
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
) -> dict[str, Any]:
    import torch

    use_cuda = str(device).startswith("cuda")
    return vr.flat_read(
        stack,
        mask,
        model,
        direction,
        log_every=0,
        input_mask=mask,
        device=device,
        workers=workers,
        batch=batch,
        gpu_normalize=use_cuda,
        autocast_dtype=torch.float16 if use_cuda else None,
    )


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
) -> dict[str, Any]:
    res = gpu_read(stack_dst, mask_dst, model, direction, workers, device=device, batch=batch)
    if is_identity:
        return res
    prob_native = vr.resample_map_to_source(
        res["probability"],
        mask_native.shape,
        src_um=src_um,
        dst_um=dst_um,
        src_mask=mask_native,
    )
    return {
        **res,
        "probability": prob_native,
        "uint8": (np.clip(prob_native, 0.0, 1.0) * 255.0).astype(np.uint8),
    }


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
    for sub in ("maps", "gate1", "gate2"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    reader_path, reader_sha = vr.resolve_checkpoint(
        "reader_v3", data_root=JOB, download_dir=JOB, allow_download=True
    )
    argus_path, argus_sha = vr.resolve_checkpoint(
        "argus_v3_ik_clean", data_root=JOB, download_dir=JOB, allow_download=True
    )
    reader = vr.load_flat_model(reader_path, reader_sha, device=device)
    argus = vr.load_flat_model(argus_path, argus_sha, device=device)
    workers = max(2, os.cpu_count() or 4)
    note(
        stage="models",
        reader=reader["sha256"][:12],
        argus=argus["sha256"][:12],
        gpu=torch.cuda.get_device_name(0) if use_cuda else "cpu",
        cpus=os.cpu_count(),
        zpeak_refine=bool(args.zpeak_refine),
        target_pixel_um=args.target_pixel_um,
        dual_polarity_mode=args.dual_polarity_mode,
    )

    patches = json.loads((JOB / "patches.json").read_text(encoding="utf-8"))
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
    volumes: dict[str, Any] = {}
    axes: dict[str, Any] = {}
    axis_published: dict[str, bool] = {}

    for p in patches:
        name = p["name"]
        if name in results:
            continue
        tick = time.perf_counter()
        opts = resolve_patch_options(p, args)
        shifts = opts["shifts"]
        max_shift = max((abs(s) for s in shifts), default=4)
        pixel_um = opts["pixel_um"]
        dst_um = opts["target_pixel_um"] if opts["target_pixel_um"] is not None else pixel_um
        render_offsets, work_offsets = compute_render_offsets(
            shifts,
            pixel_um=pixel_um,
            target_pixel_um=opts["target_pixel_um"],
            zpeak_refine=opts["zpeak_refine"],
            zpeak_max_shift=opts["zpeak_max_shift"],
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

        entry: dict[str, Any] = {
            "scroll": p["scroll"],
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
            "render_seconds": render_s,
            "route": "colab-gpu" if use_cuda else "cpu",
        }
        if support < MIN_SUPPORT:
            entry["excluded"] = f"CT measured on {support:.1%} of geometric pixels (< {MIN_SUPPORT:.0%})"
            results[name] = entry
            results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            note(stage="excluded", patch=name, support=round(support, 4))
            continue

        # Pre-read flat-sheet CT quality metrics & optional regularized local z-peak refinement
        if opts["zpeak_refine"]:
            ref = vr.refine_surface_stack(
                stack,
                good,
                offsets=render_offsets,
                out_offsets=work_offsets,
                max_shift=opts["zpeak_max_shift"],
                target_peak_offset=opts["zpeak_target_offset"],
                block_px=opts["zpeak_block_px"],
                pixel_um=pixel_um,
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
        else:
            offsets = render_offsets
            entry["geometry"] = vr.flat_sheet_quality_metrics(
                stack, good, offsets=offsets, pixel_um=pixel_um, block_px=opts["zpeak_block_px"]
            )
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
        )
        entry["scale_resampling"] = screen_rs["meta"]
        screen_stack_dst = screen_rs["stack"]
        screen_villa_dst = screen_rs["masks"]["villa"]
        is_scale_id = bool(screen_rs["meta"]["is_identity"])

        maps: dict[str, np.ndarray] = {}
        for direction, label in (("forward", "forward"), ("reverse", "reversed")):
            res = _read_at_scale(
                screen_stack_dst,
                screen_villa_dst,
                villa,
                reader,
                direction,
                workers,
                src_um=pixel_um,
                dst_um=dst_um,
                is_identity=is_scale_id,
                device=device,
                batch=args.batch,
            )
            maps[label] = res["probability"]
            tifffile.imwrite(OUT / "maps" / f"{name}_{label}_reader-v3_raw.tif", res["uint8"], compression="zlib")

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
            geometry=[entry["geometry"].get("share_contrast_gt_4"), entry["geometry"].get("share_peak_within_2")],
            r384=[s["share_fwd"], s["share_rev"], s["ratio"], s["screen_pass"]],
            r96=[t["share_fwd"], t["share_rev"], t["ratio"], t["screen_pass"]],
            dual_polarity=dual_active,
            scale_id=is_scale_id,
        )

        if p.get("windows") is not None:
            chosen, margin = p["windows"], int(p["ranked_at_margin"])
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
                    chosen.append(w)
                else:
                    skipped_g1.append(
                        {"row": w["row"], "col": w["col"], "share_fwd": sf, "share_rev": sr, "difference": diff}
                    )
            if skipped_g1:
                entry["gate1_prefilter_skipped"] = skipped_g1
            entry["gate_windows_from"] = "this_read"

        surface = reader_pack.surface_pixels(mesh)
        inners = {m: stress_bench.interior(surface, m) for m in MARGINS}
        height, width = villa.shape
        dst_sweep_offsets = list(range(-(8 + max_shift), 8 + max_shift + 1))
        dst_sweep_centre = dst_sweep_offsets.index(0)

        for w in chosen:
            label = f"{name}_r{w['row']}_c{w['col']}"
            g_tick = time.perf_counter()
            row, col = int(w["row"]), int(w["col"])
            r0, c0 = max(0, row - vr.READ_MARGIN_PX), max(0, col - vr.READ_MARGIN_PX)
            r1 = min(height, row + window_px + vr.READ_MARGIN_PX)
            c1 = min(width, col + window_px + vr.READ_MARGIN_PX)
            crop = np.ascontiguousarray(stack[:, r0:r1, c0:c1])
            region = villa[r0:r1, c0:c1]
            window = np.zeros_like(region)
            window[row - r0 : row - r0 + window_px, col - c0 : col - c0 + window_px] = True
            pixels = {m: window & inners[m][r0:r1, c0:c1] for m in MARGINS}

            # Resample the window crop once across the full Gate-1 sweep halo (no-op when src_um == dst_um)
            crop_rs = vr.resample_surface_stack(
                crop,
                src_um=pixel_um,
                dst_um=dst_um,
                masks={"region": region},
                offsets=offsets,
                out_offsets=dst_sweep_offsets,
                resample_depth=True,
            )
            crop_dst = crop_rs["stack"]
            region_dst = crop_rs["masks"]["region"]
            crop_is_id = bool(crop_rs["meta"]["is_identity"])

            rows = []
            for shift in shifts:
                sub = crop_dst[dst_sweep_centre - 8 + shift : dst_sweep_centre + 8 + shift + 1]
                e: dict[str, Any] = {"shift": shift}
                for direction, key in (("forward", "fwd"), ("reverse", "rev")):
                    prob = _read_at_scale(
                        sub,
                        region_dst,
                        region,
                        reader,
                        direction,
                        workers,
                        src_um=pixel_um,
                        dst_um=dst_um,
                        is_identity=crop_is_id,
                        device=device,
                        batch=args.batch,
                    )["probability"]
                    for m, px in pixels.items():
                        e[f"share_{key}_{m}"] = (
                            round(float((prob[px] >= vr.DEFAULT_THRESHOLD).mean()), 6) if px.any() else None
                        )
                rows.append(e)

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

            pol_verif = vr.verify_candidate_polarity(winning_polarity, consistency)
            g1_result: dict[str, Any] = {
                "label": label,
                "mesh": name,
                "scroll": p["scroll"],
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
                "interior_px": {str(m): int(px.sum()) for m, px in pixels.items()},
                "sweep": rows,
                "gate1": g1_evals,
                "seconds": round(time.perf_counter() - g_tick, 1),
            }
            (OUT / "gate1" / f"{label}.json").write_text(json.dumps(g1_result, indent=1), encoding="utf-8")
            note(stage="gate1", window=label, margin=margin, polarity=winning_polarity, verdict=verdict)
            if not verdict.get("pass"):
                continue

            px = pixels[margin]
            center_crop = crop_dst[dst_sweep_centre - 8 : dst_sweep_centre + 9]
            shares: dict[str, float | None] = {}
            for direction, key in (("forward", "fwd"), ("reverse", "rev")):
                prob = _read_at_scale(
                    center_crop,
                    region_dst,
                    region,
                    argus,
                    direction,
                    workers,
                    src_um=pixel_um,
                    dst_um=dst_um,
                    is_identity=crop_is_id,
                    device=device,
                    batch=args.batch,
                )["probability"]
                shares[key] = float((prob[px] >= vr.DEFAULT_THRESHOLD).mean()) if px.any() else None

            if dual_active:
                g2_eval = vr.evaluate_gate2_dual(shares["fwd"], shares["rev"], polarity=winning_polarity)
            else:
                g2_eval = vr.evaluate_gate2(shares["fwd"], shares["rev"])
                g2_eval["polarity"] = "fwd"

            g2_result = {
                "label": label,
                "mesh": name,
                "scroll": p["scroll"],
                "row": row,
                "col": col,
                "margin": margin,
                "interior_px": int(px.sum()),
                "dual_polarity": dual_active,
                "polarity_verification": pol_verif,
                **g2_eval,
            }
            (OUT / "gate2" / f"{label}.json").write_text(json.dumps(g2_result, indent=1), encoding="utf-8")
            note(stage="gate2", window=label, **g2_eval)

        entry["seconds"] = round(time.perf_counter() - tick, 1)
        results[name] = entry
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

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
