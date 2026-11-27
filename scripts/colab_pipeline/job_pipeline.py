"""Single-GPU Colab pipeline: render -> CT support check -> reader-v3 screen -> Gate 1 -> Gate 2.

Completely self-contained against ``vesuvius_lab.villa_reader`` (no external scratchpad paths).
Supports standard ``-4..+4`` depth sweeps and extended ``-8..+8`` sweeps when configured in
``patches.json`` (automatically expanding rendered layer halo to cover ``max(|shift|) + 8``).
"""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import reader_pack, stress_bench, tifxyz
from vesuvius_lab import villa_reader as vr

JOB = Path(os.environ.get("VESUVIUS_JOB_DIR", "/content/jobp"))
OUT = JOB / "out"
MIN_SUPPORT = 0.5
DEFAULT_SHIFTS = list(range(-4, 5))
MARGINS = (vr.PRIMARY_MARGIN_PX, vr.SECONDARY_MARGIN_PX)

status: dict = {"t0": time.time(), "events": []}


def note(**info) -> None:
    status["events"].append({"t": round(time.time() - status["t0"], 1), **info})
    (OUT / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    print(json.dumps(info)[:400], flush=True)


def gpu_read(stack: np.ndarray, mask: np.ndarray, model: dict, direction: str, workers: int) -> dict:
    return vr.flat_read(
        stack, mask, model, direction,
        log_every=0,
        input_mask=mask,
        device="cuda",
        workers=workers,
        batch=8,
        gpu_normalize=True,
        autocast_dtype=torch.float16,
    )


def main() -> None:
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
    reader = vr.load_flat_model(reader_path, reader_sha, device="cuda")
    argus = vr.load_flat_model(argus_path, argus_sha, device="cuda")
    workers = max(2, os.cpu_count() or 4)
    note(
        stage="models",
        reader=reader["sha256"][:12],
        argus=argus["sha256"][:12],
        gpu=torch.cuda.get_device_name(0),
        cpus=os.cpu_count(),
    )

    patches = json.loads((JOB / "patches.json").read_text(encoding="utf-8"))
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
    volumes: dict = {}
    axes: dict = {}

    for p in patches:
        name = p["name"]
        if name in results:
            continue
        tick = time.perf_counter()
        shifts = [int(s) for s in p.get("shifts", DEFAULT_SHIFTS)]
        max_shift = max(abs(s) for s in shifts)
        halo = max(12, 8 + max_shift)
        offsets = list(range(-halo, halo + 1))
        centre = offsets.index(0)
        pixel_um = float(p.get("pixel_um", 9.362))
        window_px = round(vr.WINDOW_MM * 1000.0 / pixel_um)

        if p["volume"] not in volumes:
            volumes[p["volume"]] = cs.open_s3_volume(
                p["volume"], vr.S3_ANON,
                cache_dir=Path("/content/ct_cache") / p["scroll"],
                max_cached_chunks=2048,
                prefetch_workers=32,
            )
        if p["umbilicus"] not in axes:
            axes[p["umbilicus"]] = vr.axis_from_control_points(
                json.loads((JOB / "meshes" / p["umbilicus"]).read_text(encoding="utf-8"))["control_points"]
            )

        mesh = tifxyz.read_tifxyz(JOB / "meshes" / name)
        stack, geometric, good, sign = vr.render_surface_stack(
            mesh, volumes[p["volume"]], axes[p["umbilicus"]], offsets=offsets
        )
        render_s = round(time.perf_counter() - tick, 1)
        support = float(good.sum()) / max(int(geometric.sum()), 1)
        entry: dict = {
            "scroll": p["scroll"],
            "mesh_content_sha256": tifxyz.content_sha256(mesh),
            "grid": list(mesh.grid_shape),
            "offsets": [offsets[0], offsets[-1]],
            "render": {
                "raster": list(stack.shape[1:]),
                "normal_sign": sign,
                "geometric_px": int(geometric.sum()),
                "good_px": int(good.sum()),
            },
            "ct_support": round(support, 4),
            "render_seconds": render_s,
            "route": "colab-gpu",
        }
        if support < MIN_SUPPORT:
            entry["excluded"] = f"CT measured on {support:.1%} of geometric pixels (< {MIN_SUPPORT:.0%})"
            results[name] = entry
            results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            note(stage="excluded", patch=name, support=round(support, 4))
            continue

        entry["geometry"] = vr.measure_ct_papyrus_support(stack, good, offsets=offsets, pixel_um=pixel_um)
        villa = vr.villa_valid_mask(mesh, stack.shape[1:])
        center_stack = stack[centre - 8 : centre + 9]
        maps: dict[str, np.ndarray] = {}
        for direction, label in (("forward", "forward"), ("reverse", "reversed")):
            res = gpu_read(center_stack, villa, reader, direction, workers)
            maps[label] = res["probability"]
            tifffile.imwrite(OUT / "maps" / f"{name}_{label}_reader-v3_raw.tif", res["uint8"], compression="zlib")

        entry["statistics"] = vr.mesh_statistics(
            mesh, maps["forward"], maps["reversed"], good,
            margin=vr.PRIMARY_MARGIN_PX, pixel_um=pixel_um, window_px=window_px,
        )
        entry["statistics_margin96"] = vr.mesh_statistics(
            mesh, maps["forward"], maps["reversed"], good,
            margin=vr.SECONDARY_MARGIN_PX, pixel_um=pixel_um, window_px=window_px,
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
            stage="read", patch=name,
            geometry=[entry["geometry"].get("share_contrast_gt_4"), entry["geometry"].get("share_peak_within_2")],
            r384=[s["share_fwd"], s["share_rev"], s["ratio"], s["screen_pass"]],
            r96=[t["share_fwd"], t["share_rev"], t["ratio"], t["screen_pass"]],
        )

        if p.get("windows") is not None:
            chosen, margin = p["windows"], int(p["ranked_at_margin"])
            entry["gate_windows_from"] = "given"
        else:
            src, margin = (s, vr.PRIMARY_MARGIN_PX) if s["windows_ranked"] else (t, vr.SECONDARY_MARGIN_PX)
            raw_chosen = src["best_windows"][:3] if src["windows_ranked"] else []
            min_diff = float(p.get("min_gate1_diff", 0.0))
            min_ratio = float(p.get("min_gate1_ratio", 0.0))
            chosen = []
            skipped_g1 = []
            for w in raw_chosen:
                sf, sr = float(w["share_fwd"]), float(w["share_rev"])
                diff = float(w["difference"])
                ratio_ok = (min_ratio <= 0.0) or (sf > 0 and (sr == 0 or sf / sr >= min_ratio))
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

        for w in chosen:
            label = f"{name}_r{w['row']}_c{w['col']}"
            g_tick = time.perf_counter()
            row, col = int(w["row"]), int(w["col"])
            r0, c0 = max(0, row - vr.READ_MARGIN_PX), max(0, col - vr.READ_MARGIN_PX)
            r1, c1 = min(height, row + window_px + vr.READ_MARGIN_PX), min(width, col + window_px + vr.READ_MARGIN_PX)
            crop = np.ascontiguousarray(stack[:, r0:r1, c0:c1])
            region = villa[r0:r1, c0:c1]
            window = np.zeros_like(region)
            window[row - r0 : row - r0 + window_px, col - c0 : col - c0 + window_px] = True
            pixels = {m: window & inners[m][r0:r1, c0:c1] for m in MARGINS}

            rows = []
            for shift in shifts:
                sub = crop[centre - 8 + shift : centre + 8 + shift + 1]
                e: dict = {"shift": shift}
                for direction, key in (("forward", "fwd"), ("reverse", "rev")):
                    prob = gpu_read(sub, region, reader, direction, workers)["probability"]
                    for m, px in pixels.items():
                        e[f"share_{key}_{m}"] = (
                            round(float((prob[px] >= vr.DEFAULT_THRESHOLD).mean()), 6) if px.any() else None
                        )
                rows.append(e)

            g1_result = {
                "label": label, "mesh": name, "scroll": p["scroll"],
                "row": row, "col": col, "ranked_at_margin": margin,
                "difference": w["difference"], "share_fwd": w["share_fwd"], "share_rev": w["share_rev"],
                "region": [r0, r1, c0, c1], "normal_sign": sign, "shifts": shifts,
                "interior_px": {str(m): int(px.sum()) for m, px in pixels.items()},
                "sweep": rows,
                "gate1": {str(m): vr.evaluate_gate1(rows, m) for m in MARGINS},
                "seconds": round(time.perf_counter() - g_tick, 1),
            }
            (OUT / "gate1" / f"{label}.json").write_text(json.dumps(g1_result, indent=1), encoding="utf-8")
            verdict = g1_result["gate1"][str(margin)]
            note(stage="gate1", window=label, margin=margin, verdict=verdict)
            if not verdict.get("pass"):
                continue

            px = pixels[margin]
            center_crop = crop[centre - 8 : centre + 9]
            shares: dict[str, float | None] = {}
            for direction, key in (("forward", "fwd"), ("reverse", "rev")):
                prob = gpu_read(center_crop, region, argus, direction, workers)["probability"]
                shares[key] = float((prob[px] >= vr.DEFAULT_THRESHOLD).mean()) if px.any() else None
            g2_eval = vr.evaluate_gate2(shares["fwd"], shares["rev"])
            g2_result = {
                "label": label, "mesh": name, "scroll": p["scroll"],
                "row": row, "col": col, "margin": margin,
                "interior_px": int(px.sum()), **g2_eval,
            }
            (OUT / "gate2" / f"{label}.json").write_text(json.dumps(g2_result, indent=1), encoding="utf-8")
            note(stage="gate2", window=label, **g2_eval)

        entry["seconds"] = round(time.perf_counter() - tick, 1)
        results[name] = entry
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    (OUT / "DONE").write_text("done", encoding="utf-8")
    note(stage="done", patches=len(results))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        main()
    except BaseException as error:
        status["error"] = repr(error)
        status["traceback"] = traceback.format_exc()[-6000:]
        note(stage="failed")
        raise
