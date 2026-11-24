"""Step 3 First Letters Hunter: prize-compliant autonomous unwrapping + dual-face multi-family hunt.

Given any prize-eligible Herculaneum scroll (validated via ``vesuvius_lab.catalog`` so non-prize
2.4 um rescans are hard-blocked):

  1. Runs isolated HerculeX (``adambetka2/HerculeX@9f59e96`` inside its own locked Python 3.11
     interpreter) over one or more target z-bands (``--z-center`` or ``--z-centers``) directly
     from ``s3://vesuvius-challenge-open-data`` and exports every ``readable_mesh`` ``tifxyz``
     piece with SHA-256 hashes.
  2. Stage A (Fast Dual-Face Screen): renders CT surface stacks for every piece above
     ``--min-piece-area-cm2`` and screens BOTH normal polarities (``+n`` and ``-n``) with Family A
     (``argus_v3`` + ``argus_v3_ik_clean``).
  3. Stage B (Deep Multi-Family Consensus): takes the Top-K highest-contrast pieces from Stage A
     and runs genuinely independent Family C (``hecate_9_6um``, hole-safe masked resampling +
     calibrated) and optional Family B (``ink_8um_v8in``) across BOTH faces and requested depth
     shifts (e.g. ``-2,0,2``).
  4. Masks CT air voids per shift via ``papyrus_continuity_mask``, deduplicates overlapping
     cross-shift / cross-scale hits per ``(unit, piece, face)``, ranks distinct ``4 cm^2`` and
     ``1 cm^2`` candidates with honest ``actual_area_cm2``, and exports compact inspectable contact
     strips + top ``tifxyz`` meshes in one ZIP.
  5. Supports atomic per-stage checkpointing & ``--resume`` (HerculeX export, Stage A per piece,
     Stage B per piece + cached strips) so a transient Colab disconnect never wastes CU.

Locally on Windows, ``--dry-run`` verifies prize eligibility and prints the exact hunt plan
without importing PyTorch or hitting S3.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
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
        catalog,
        deep_verify,
        diverse_models,
        herculex_guard,
        hunt_state,
        hunter,
        storage,
        tifxyz,
    )
    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import flat_inference as fi
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_hunt_scroll.py` from the repo root after `pip install --no-deps -e .`\n"
        f"({exc})"
    ) from exc

S3_OPTIONS = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}

_HERCULEX_FIT_SNIPPET = r'''
import json, re, shutil, sys, time
from pathlib import Path
import numpy as np
import tifffile
from storage import data_roots as roots
from runner import stage_queue
from unwrapping.detection import detect_nodes, gpu_nodes, kernel_bindings
from unwrapping.level import run_levels
from sampling import column_sampling as sampler

req = json.loads(Path(sys.argv[1]).read_text())
sample, volume = req["sample"], req["volume"]
z_target = req.get("z_target")
out_root = Path(req["out_dir"])
min_cells = int(req.get("min_cells", 100))
cell_size = int(getattr(kernel_bindings, "CELL", 8))
rows_re = re.compile(r"^rows-(\d+)-(\d+)$")

class Fetched:
    def __init__(self, folder): self.folder = folder
    def result(self): return self.folder

def native_z_bounds(info):
    level = int(info.get("level", 1))
    scale = 2 ** level
    planes = info.get("planes") or info.get("cell_planes")
    if planes is not None and len(planes) == 2:
        step = float(cell_size * scale)
        return float(planes[0]) * step, float(planes[1]) * step
    rows = info.get("rows")
    if rows is not None and len(rows) == 2:
        step = float(128 * scale)
        return float(rows[0]) * step, float(rows[1]) * step
    m = rows_re.match(str(info.get("name", "")))
    if m:
        step = float(128 * scale)
        return float(int(m.group(1))) * step, float(int(m.group(2))) * step
    raise RuntimeError(f"Cannot compute native Z bounds for unit: {info!r}")

# Compile CUDA NVRTC kernel before downloading any bricks
gpu_nodes.gpu_library()

# Build unified list of BOTH existing finished units and pending jobs, selecting by exact native Z
pending = list(detect_nodes.jobs([sample], False, volume))
nodes_dir = roots.stage_folder(roots.scan_folder(sample, volume, route=roots.NODE_ROUTE), "nodes")
candidates = {}
for j in pending:
    name = j["out"].name
    candidates[name] = {
        "name": name,
        "level": int(j.get("level", 1)),
        "planes": [int(v) for v in j["planes"]],
        "rows": [int(v) for v in j["rows"]] if j.get("rows") is not None else None,
        "job": j,
        "done": False,
    }
if nodes_dir.is_dir():
    for p in sorted(nodes_dir.iterdir()):
        if not p.is_dir() or p.name.endswith(".building"):
            continue
        is_done = stage_queue.done(p, detect_nodes.METHOD, detect_nodes.SAME_OUTPUT)
        if not is_done:
            continue
        rec = stage_queue.record_of(p) or {}
        candidates[p.name] = {
            "name": p.name,
            "level": int(rec.get("level", 1)),
            "planes": rec.get("cell_planes") or rec.get("planes"),
            "rows": rec.get("rows"),
            "job": None,
            "done": True,
        }

if not candidates:
    raise RuntimeError(f"No HerculeX units found for {sample}:{volume}")

ordered = []
for info in candidates.values():
    z0, z1 = native_z_bounds(info)
    ordered.append((0.5 * (z0 + z1), info["name"], z0, z1, info))
ordered.sort(key=lambda t: (t[0], t[1]))

if z_target is None:
    mid, chosen_name, z0, z1, chosen = ordered[len(ordered) // 2]
else:
    mid, chosen_name, z0, z1, chosen = min(ordered, key=lambda t: (abs(t[0] - float(z_target)), t[1]))

if chosen["done"]:
    print(f"[hx-hunt] Reusing already-detected unit {chosen_name} (native Z [{z0:.0f}, {z1:.0f}], mid={mid:.0f})", flush=True)
else:
    job = chosen["job"]
    print(f"[hx-hunt] Fetching & detecting unit {chosen_name} (cell_planes={job['planes']}, native Z [{z0:.0f}, {z1:.0f}], mid={mid:.0f})", flush=True)
    t0 = time.perf_counter()
    folder = detect_nodes.fetch_chunk(job)
    if detect_nodes.detect_chunk(job, Fetched(folder)):
        raise RuntimeError(f"detect_chunk failed on {chosen_name}")
    shutil.rmtree(folder, ignore_errors=True)
    print(f"[hx-hunt] detect done in {time.perf_counter()-t0:.1f}s", flush=True)

pieces_out = Path(roots.LEVEL_ROUTE) / sample / volume / "pieces" / chosen_name
if not stage_queue.done(pieces_out, run_levels.METHOD, run_levels.SAME_OUTPUT):
    t0 = time.perf_counter()
    print(f"[hx-hunt] Fitting level pieces for {chosen_name}...", flush=True)
    run_levels.run([sample], band=False, volume=volume)
    print(f"[hx-hunt] pieces done in {time.perf_counter()-t0:.1f}s", flush=True)

# Export every readable_mesh tifxyz piece into out_root
out_root.mkdir(parents=True, exist_ok=True)
exported = []
for pdir in sorted(pieces_out.iterdir()):
    if not pdir.is_dir() or not (pdir / "meta.json").is_file():
        continue
    meta = json.loads((pdir / "meta.json").read_text())
    xyz, _ = sampler.load_surface(pdir)
    fitted_valid = xyz[0] > 0
    if int(fitted_valid.sum()) < min_cells:
        continue
    readable = sampler.readable_mesh(xyz, meta["stride"], sampler.MESH_SMOOTHING_CELLS, sampler.BRIDGE_CELLS)
    valid = readable[0] > 0
    fitted_q = np.load(pdir / "quality.npy")
    quality = np.where(valid, np.where(fitted_q == 1, 1, 2), 0).astype(np.uint8)
    tgt = out_root / pdir.name
    if tgt.exists():
        shutil.rmtree(tgt)
    tgt.mkdir(parents=True)
    for axis, letter in enumerate("xyz"):
        tifffile.imwrite(tgt / f"{letter}.tif", np.where(valid, readable[axis], -1).astype(np.float32))
    np.save(tgt / "quality.npy", quality)
    np.save(tgt / "valid.npy", valid)
    (tgt / "meta.json").write_text(json.dumps({**meta, "unit": chosen_name}, indent=2))
    exported.append({"piece": pdir.name, "valid_nodes": int(valid.sum()), "stride": meta["stride"]})

Path(req["report_path"]).write_text(
    json.dumps(
        {
            "ok": True,
            "unit": chosen_name,
            "native_z_bounds": [z0, z1],
            "native_z_center": mid,
            "exported_count": len(exported),
            "exported": exported,
        },
        indent=2,
    )
)
print(f"[hx-hunt] Exported {len(exported)} readable tifxyz pieces from {chosen_name}", flush=True)
'''


def resolve_scroll_target(sample_id: str, track: catalog.PrizeTrack = "first_letters") -> dict[str, Any]:
    """Resolve and strictly prize-validate a scroll sample_id to its official S3 OME-Zarr URI."""
    return deep_verify.resolve_prize_scroll_target(sample_id, track=track)


def _normalize_dash_value_args(
    argv: list[str] | None, flags: tuple[str, ...]
) -> list[str]:
    """Rewrite ``['--depth-shifts', '-2,0,2']`` -> ``['--depth-shifts=-2,0,2']`` for argparse."""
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
        required=True,
        help="Prize-eligible scroll ID, e.g. PHerc0846A, PHerc0175A, PHerc0800, PHerc0813, PHerc1203",
    )
    p.add_argument("--track", choices=("first_letters", "grand_prize"), default="first_letters")
    p.add_argument(
        "--z-center",
        type=int,
        default=None,
        help="Single target native Z slice center; selects the closest HerculeX rows-* unit (default: middle unit)",
    )
    p.add_argument(
        "--z-centers",
        default=None,
        help="Comma-separated native Z slice centers for multi-unit sweep in one invocation (e.g. '4350,7500,9980')",
    )
    p.add_argument("--unit-rows", type=int, default=12, help="HerculeX unit row count (12 ~= 3072 native Z slices)")
    p.add_argument(
        "--normal-convention",
        choices=("col_cross_row", "row_cross_col"),
        default="col_cross_row",
        help="Normal cross-product convention (recorded in summary.json so Step 3B --face matches identically)",
    )
    p.add_argument("--herculex-root", type=Path, default=Path("/content/HerculeX"))
    p.add_argument("--herculex-data", type=Path, default=Path("/content/herculex_hunt_data"))
    p.add_argument(
        "--no-auto-fix-nvrtc",
        action="store_true",
        help="Disable automatic system-libnvrtc symlink fallback on CUDA PTX version mismatch",
    )
    p.add_argument("--diverse-registry", type=Path, default=Path("configs/models/diverse_ensemble_v1.json"))
    p.add_argument("--benchmark-manifest", type=Path, default=Path("configs/benchmarks/cross_scroll_v2/manifest.json"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--min-piece-area-cm2", type=float, default=1.0)
    p.add_argument(
        "--max-screen-pieces",
        type=int,
        default=80,
        help="Maximum eligible pieces per HerculeX unit screened in Stage A (default: 80)",
    )
    p.add_argument(
        "--prefetch-workers",
        type=int,
        default=cs.DEFAULT_PREFETCH_WORKERS,
        help=f"Concurrent S3 chunk prefetch worker threads (default: {cs.DEFAULT_PREFETCH_WORKERS})",
    )
    p.add_argument("--top-k-deep", type=int, default=8, help="Top pieces from Stage A sent to full multi-family verification")
    p.add_argument("--depth-shifts", default="0", help="Comma-separated center-depth voxel shifts for Stage B (e.g. '-2,0,2' or '0')")
    p.add_argument("--include-v8in", action="store_true", help="Also run v8-in ResNet3D-50 as a 3rd opinion in Stage B")
    p.add_argument(
        "--include-studio",
        action="store_true",
        help=(
            "Also run studio_softloss_20261023 (4th independent 3D ResUNet family) during Stage B "
            "on top-K pieces (default off for speed; strictly blocked on PHerc0841)"
        ),
    )
    p.add_argument("--v8in-stride", type=int, default=32)
    p.add_argument("--hecate-stride", type=int, default=32)
    p.add_argument("--hecate-batch-size", type=int, default=32)
    p.add_argument("--studio-stride", type=int, default=48)
    p.add_argument("--studio-batch-size", type=int, default=8)
    p.add_argument("--top-n-export", type=int, default=25)
    p.add_argument("--min-free-gb", type=float, default=15.0)
    p.add_argument("--resume", action="store_true", help="Resume interrupted run skipping completed HerculeX/Stage A/Stage B work")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--zip", action="store_true")
    return p.parse_args(_normalize_dash_value_args(argv, ("--depth-shifts",)))


def _run_herculex_unit(
    args: argparse.Namespace,
    target: dict[str, Any],
    unit_dir: Path,
    z_target: int | None,
    hx_data_dir: Path,
    store: hunt_state.StageCheckpointStore,
) -> tuple[str, list[dict[str, Any]], bool]:
    """Run isolated HerculeX detect -> pieces -> readable_mesh export (with resume & NVRTC fallback)."""
    if args.resume:
        cached = store.load_unit_export_if_valid(
            sample_id=target["sample_id"],
            volume_id=target["volume_id"],
        )
        if cached is not None:
            unit_name, exported = cached
            print(f"[hunt] [RESUME] Reusing verified HerculeX export {unit_name} ({len(exported)} pieces)", flush=True)
            return unit_name, exported, True

    hx_root = args.herculex_root.resolve()
    hx_data = hx_data_dir.resolve()
    hx_data.mkdir(parents=True, exist_ok=True)
    hx_python = herculex_guard.interpreter_of(hx_root)
    declared = {
        "HERCULEX_LANE": "cuda",
        "HERCULEX_UNIT_ROWS": str(args.unit_rows),
        "HERCULEX_LIST_CT_BRICKS": "1",
        "HERCULEX_FETCH_CONNECTIONS": "32",
    }
    env, _ = herculex_guard.isolated_environment(os.environ, hx_data, declared, hx_root)
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    work_dir = unit_dir / "fit"
    work_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = unit_dir / "meshes" / "sampling"
    req_path = work_dir / "hunt_fit_request.json"
    rep_path = work_dir / "hunt_fit_report.json"
    rep_path.unlink(missing_ok=True)
    req_path.write_text(
        json.dumps(
            {
                "sample": target["sample_id"],
                "volume": target["volume_id"],
                "z_target": z_target,
                "out_dir": str(meshes_dir),
                "report_path": str(rep_path),
                "min_cells": 100,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    def _invoke() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(hx_python), "-", str(req_path)],
            input=_HERCULEX_FIT_SNIPPET,
            cwd=str(hx_root),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    proc = _invoke()
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.returncode != 0 and not args.no_auto_fix_nvrtc:
        err_text = (proc.stderr or "") + "\n" + (proc.stdout or "")
        if any(
            tok in err_text.lower()
            for tok in (
                "unsupported_ptx",
                "ptx",
                "nvrtc",
                "error 222",
                "refused the compiled kernel",
                "compiled kernel",
            )
        ):
            compat = hunt_state.align_herculex_nvrtc_to_system(hx_root)
            if compat.get("applied"):
                print(
                    f"[hunt] Detected CUDA/NVRTC PTX mismatch; aligned HerculeX venv libnvrtc -> "
                    f"{compat['system_nvrtc']} and retrying...",
                    flush=True,
                )
                rep_path.unlink(missing_ok=True)
                proc = _invoke()
                if proc.stdout:
                    print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", flush=True)
    if proc.returncode != 0 or not rep_path.is_file():
        raise RuntimeError(f"Isolated HerculeX hunt fit failed (rc={proc.returncode})")
    report = json.loads(rep_path.read_text(encoding="utf-8"))

    exported: list[dict[str, Any]] = []
    for pdir in sorted(meshes_dir.iterdir()):
        if not pdir.is_dir() or not (pdir / "meta.json").is_file():
            continue
        loaded = tifxyz.load_verified(pdir, tifxyz.folder_sha256(pdir))
        area = hunt_state.compute_piece_area_metrics(
            loaded.mesh, target["pixel_size_um"], piece_name=pdir.name
        )
        exported.append(
            {
                "piece": pdir.name,
                "unit": str(report["unit"]),
                "folder": str(pdir),
                "content_sha256": loaded.content_sha256,
                "source_piece_id": area["source_piece_id"],
                "stride": float(loaded.mesh.stride),
                "grid_shape": list(loaded.mesh.grid_shape),
                "valid_nodes": area["valid_nodes"],
                "locked_core_nodes": area["locked_core_nodes"],
                "locked_core_cm2": area["locked_core_cm2"],
                "nominal_readable_cm2": area["nominal_readable_cm2"],
                "xyz_owned_locked_quads_cm2": area["xyz_owned_locked_quads_cm2"],
                "herculex_recorded_core_cm2": area["herculex_recorded_core_cm2"],
                "approx_area_cm2": area["nominal_readable_cm2"],
            }
        )
    exported.sort(key=lambda e: (-e["locked_core_cm2"], -e["nominal_readable_cm2"], str(e["piece"])))
    store.save_unit_export(
        sample_id=target["sample_id"],
        volume_id=target["volume_id"],
        unit_name=str(report["unit"]),
        z_target=z_target,
        exported=exported,
    )
    return str(report["unit"]), exported, False


def build_hunt_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate target/arguments and construct the deterministic hunt plan (no torch, no S3)."""
    if int(args.prefetch_workers) < 1:
        raise ValueError("--prefetch-workers must be >= 1")
    if int(args.max_screen_pieces) < 1:
        raise ValueError("--max-screen-pieces must be >= 1")
    target = resolve_scroll_target(args.scroll, track=args.track)
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    shifts = deep_verify.parse_int_list(args.depth_shifts)
    z_targets = hunt_state.parse_z_centers(args.z_center, args.z_centers)
    if args.include_studio:
        deep_verify.validate_models_for_scroll(
            ["argus_v3", "studio_softloss_20261023"], target["sample_id"]
        )
        diverse_models.get_model_spec(
            div_reg,
            "studio_softloss_20261023",
            allow_optional_verifiers=(target["sample_id"] != "PHerc0841"),
        )
    stage_b_families = [
        "unet",
        "hecate",
        *(["v8in"] if args.include_v8in else []),
        *(["studio"] if args.include_studio else []),
    ]
    max_shift = max(abs(s) for s in shifts)
    return {
        "mode": "step3_hunt_dry_run" if args.dry_run else "step3_hunt",
        "prize_validated": True,
        "target": target,
        "z_center": z_targets[0] if len(z_targets) == 1 else None,
        "z_centers": z_targets,
        "unit_rows": int(args.unit_rows),
        "normal_convention": args.normal_convention,
        "pixel_convention": "node",
        "stage_a_layers": 17,
        "stage_b_layers": int(24 + 2 * max_shift),
        "stage_a_screen_models": ["argus_v3", "argus_v3_ik_clean"],
        "stage_b_deep_models": [
            "argus_v3",
            "argus_v3_ik_clean",
            "hecate_9_6um",
            *(["ink_8um_v8in"] if args.include_v8in else []),
            *(["studio_softloss_20261023"] if args.include_studio else []),
        ],
        "candidate_strip_panel_order": hunter.candidate_strip_panel_order(
            stage_b_families, has_opposite=True
        ),
        "faces": ["+n", "-n"],
        "depth_shifts_vox": shifts,
        "min_piece_area_cm2": float(args.min_piece_area_cm2),
        "max_screen_pieces": int(args.max_screen_pieces),
        "prefetch_workers": int(args.prefetch_workers),
        "top_k_deep": int(args.top_k_deep),
        "top_n_export": int(args.top_n_export),
        "resume": bool(args.resume),
    }


def _format_io_telemetry(io_delta: dict[str, Any]) -> str:
    hit_pct = float(io_delta.get("cache_hit_rate", 0.0)) * 100.0
    sample_s = float(io_delta.get("sample_seconds", 0.0))
    remote_n = int(io_delta.get("remote_fetches", 0))
    disk_n = int(io_delta.get("disk_hits", 0))
    ram_n = int(io_delta.get("prefetch_ram_hits", 0))
    ch_s = float(io_delta.get("remote_chunks_per_sec", 0.0))
    mb_s = float(io_delta.get("remote_mb_per_sec", 0.0))
    return (
        f"ct={sample_s:.1f}s hit={hit_pct:.1f}% "
        f"s3={remote_n}ch ({ch_s:.1f} ch/s, {mb_s:.1f} MB/s) disk={disk_n} ram={ram_n}"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_hunt_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    target = plan["target"]
    shifts = list(plan["depth_shifts_vox"])
    z_targets = list(plan["z_centers"])

    baseline.check_workstation_guard()
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Scroll hunter requires a CUDA GPU.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)
    print(
        f"[hunt] Target: {target['sample_id']} ({target['volume_id']}, {target['pixel_size_um']} um) | "
        f"z_centers={z_targets} | prefetch={args.prefetch_workers} | resume={args.resume} | GPU: {live_gpu}",
        flush=True,
    )

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    run_id = baseline.validate_run_id(
        args.run_id or f"hunt-{target['sample_id']}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )
    run_dir = (args.out_dir.resolve() / run_id).resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    baseline.check_target_free_space_before_mkdir(
        [args.out_dir.resolve(), ckpt_dir, args.herculex_data.resolve()], args.min_free_gb
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Open CT volume directly from official prize S3 OME-Zarr
    ct = cs.open_s3_volume(
        f"{target['uri'].rstrip('/')}/0",
        S3_OPTIONS,
        cache_dir=args.ct_cache_dir.resolve() / target["sample_id"],
        max_cached_chunks=1024,
        prefetch_workers=args.prefetch_workers,
    )
    print(
        f"[hunt] Opened prize CT {ct.spec.shape} ({target['pixel_size_um']} um, "
        f"prefetch_workers={args.prefetch_workers})",
        flush=True,
    )

    # 2. Load Family A (screen) + Family C (& optional B) checkpoints ONCE across all z-bands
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
        checkpoint_sha256s[name] = str(ck_spec.get("sha256") or "")
        entry = baseline.load_model(name, ck, bench_manifest, model_args, device)
        entry["batch_size"] = max(1, min(32, (unet_base_batch * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict"] = baseline.make_predict(entry, device, tta=1)
        unet_models[name] = entry

    v8in_model = None
    if args.include_v8in:
        v8_spec = diverse_models.get_model_spec(div_reg, "ink_8um_v8in")
        checkpoint_sha256s["ink_8um_v8in"] = str(v8_spec["sha256"])
        v8in_model = diverse_models.load_v8in(
            diverse_models.fetch_verified_checkpoint(v8_spec, ckpt_dir / "v8in"), device=device
        )
    hc_spec = diverse_models.get_model_spec(div_reg, "hecate_9_6um")
    checkpoint_sha256s["hecate_9_6um"] = str(hc_spec["sha256"])
    hecate_model = diverse_models.load_hecate(
        diverse_models.fetch_verified_checkpoint(hc_spec, ckpt_dir / "hecate"), device=device
    )
    studio_model = None
    if args.include_studio:
        st_spec = diverse_models.get_model_spec(
            div_reg,
            "studio_softloss_20261023",
            allow_optional_verifiers=(target["sample_id"] != "PHerc0841"),
        )
        checkpoint_sha256s["studio_softloss_20261023"] = str(st_spec["sha256"])
        studio_model = diverse_models.load_studio_softloss(
            diverse_models.fetch_verified_checkpoint(st_spec, ckpt_dir / "studio_softloss"),
            device=device,
        )

    unet_entries = list(unet_models.values())
    shared_unet_grid = (
        len({(e["patch_size"], e["stride"]) for e in unet_entries}) == 1
        and len(unet_entries) > 1
    )

    def _predict_unet_ensemble(batch: np.ndarray) -> np.ndarray:
        import torch.nn.functional as F

        tensor = torch.from_numpy(batch).to(device, non_blocking=True)
        total: Any = None
        with torch.inference_mode():
            for entry in unet_entries:
                use_amp = bool(entry["info"]["autocast_enabled"])
                with torch.autocast(device.type, dtype=entry["amp_dtype"], enabled=use_amp):
                    logits = entry["model"](tensor).float()
                    if not torch.isfinite(logits).all():
                        raise RuntimeError(f"{entry['name']}: model produced non-finite logits")
                    probs = logits.sigmoid_()
                    if probs.shape[-2:] != tensor.shape[-2:]:
                        probs = F.interpolate(
                            probs, size=tensor.shape[-2:], mode="bilinear", align_corners=False
                        )
                    total = probs if total is None else total + probs
        out = (total / float(len(unet_entries)))[:, 0].float().cpu().numpy()
        if not np.isfinite(out).all():
            raise RuntimeError("U-Net ensemble produced non-finite probabilities")
        return out

    def _run_unet_pair(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sub17 = (
            stack
            if stack.shape[0] == 17
            else diverse_models.select_central_layers(stack, 17, reverse=False)
        )
        if shared_unet_grid:
            first = unet_entries[0]
            maps, _ = fi.sliding_window_predict(
                sub17,
                _predict_unet_ensemble,
                patch_size=first["patch_size"],
                stride=first["stride"],
                batch_size=min(e["batch_size"] for e in unet_entries),
                reverse=True,
                workers=unet_workers,
            )
            return maps["forward"], maps["reverse"]
        pos_list, neg_list = [], []
        for entry in unet_entries:
            maps, _ = fi.sliding_window_predict(
                sub17,
                entry["predict"],
                patch_size=entry["patch_size"],
                stride=entry["stride"],
                batch_size=entry["batch_size"],
                reverse=True,
                workers=unet_workers,
            )
            pos_list.append(maps["forward"])
            neg_list.append(maps["reverse"])
        return np.mean(pos_list, axis=0, dtype=np.float32), np.mean(neg_list, axis=0, dtype=np.float32)

    um = float(target["pixel_size_um"])
    max_shift = max(abs(s) for s in shifts)
    total_depth = 24 + 2 * max_shift
    offsets_all = tuple(i - (total_depth - 1) / 2.0 for i in range(total_depth))
    # Stage A only needs the exact 17 central layers fed to Family A U-Nets (center_24[4:21])
    stage_a_start = max_shift + fi.center_window_start(24, 17)
    offsets_stage_a = offsets_all[stage_a_start : stage_a_start + 17]
    # Indices inside the 17-layer Stage A stack matching center_24[9:15] (central 6 papyrus layers)
    papyrus_a_start = 9 - fi.center_window_start(24, 17)
    papyrus_a_stop = 15 - fi.center_window_start(24, 17)

    stage_a_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "A",
            "scorer_version": hunter.RANKER_SCORER_VERSION,
            "support_rule_version": hunter.SUPPORT_RULE_VERSION,
            "scroll": target["sample_id"],
            "volume": target["volume_id"],
            "normal_convention": args.normal_convention,
            "pixel_convention": "node",
            "models": ["argus_v3", "argus_v3_ik_clean"],
        }
    )
    stage_b_fp = hunt_state.compute_stage_fingerprint(
        {
            "stage": "B",
            "scorer_version": hunter.RANKER_SCORER_VERSION,
            "support_rule_version": hunter.SUPPORT_RULE_VERSION,
            "scroll": target["sample_id"],
            "volume": target["volume_id"],
            "normal_convention": args.normal_convention,
            "pixel_convention": "node",
            "shifts": shifts,
            "include_v8in": bool(args.include_v8in),
            "include_studio": bool(args.include_studio),
            "hecate_stride": int(args.hecate_stride),
            "v8in_stride": int(args.v8in_stride),
            "studio_stride": int(args.studio_stride),
        }
    )

    def _sample_piece_stack(
        entry: dict[str, Any],
        offsets: tuple[float, ...],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
        mesh = tifxyz.read_tifxyz(Path(entry["folder"]))
        h_px, w_px = mesh.pixel_shape
        patch = tifxyz.pixel_surface(
            mesh,
            (0, h_px),
            (0, w_px),
            normal_convention=args.normal_convention,
            pixel_convention="node",
            normal_sign=1,
        )
        if float(patch.valid.mean()) < 0.15:
            return None
        io_before = ct.stats()
        t_io = time.perf_counter()
        stack, measured = cs.sample_layers(
            ct,
            patch.points,
            patch.normals,
            patch.valid,
            offsets,
            tile=256,
            with_support=True,
            prefetch_workers=args.prefetch_workers,
            device=device,
        )
        sample_s = time.perf_counter() - t_io
        io_delta = ct.stats_delta(io_before)
        io_delta["sample_seconds"] = round(sample_s, 3)
        valid = patch.valid & measured.all(axis=0)
        stack[:, ~valid] = 0
        return stack, valid, io_delta

    multi_band = len(z_targets) > 1
    seen_units: set[str] = set()
    unit_reports: list[dict[str, Any]] = []
    all_candidates_raw: list[dict[str, Any]] = []
    piece_folder_index: dict[tuple[str, str], Path] = {}

    for band_idx, z_target in enumerate(z_targets):
        band_tag = f"z{z_target}" if z_target is not None else "zmid"
        unit_dir = (run_dir / "units" / band_tag) if multi_band else run_dir
        hx_sub_data = (
            args.herculex_data.resolve() / f"{target['sample_id']}_{target['volume_id']}_{band_tag}"
            if multi_band
            else args.herculex_data.resolve()
        )
        store = hunt_state.StageCheckpointStore(
            unit_dir, stage_a_fingerprint=stage_a_fp, stage_b_fingerprint=stage_b_fp
        )
        print(f"\n[hunt] === Z-Band {band_idx+1}/{len(z_targets)} (z_target={z_target}) ===", flush=True)

        unit_name, exported, unit_resumed = _run_herculex_unit(
            args, target, unit_dir, z_target, hx_sub_data, store
        )
        if unit_name in seen_units:
            print(
                f"[hunt] z_target={z_target} resolved to already-processed unit {unit_name}; skipping duplicate.",
                flush=True,
            )
            continue
        seen_units.add(unit_name)
        for e in exported:
            piece_folder_index[(unit_name, e["piece"])] = Path(e["folder"])
            # Backfill locked_core_cm2 & source_piece_id cleanly if resuming an older unit inventory
            if "locked_core_cm2" not in e or "source_piece_id" not in e:
                m_backfill = tifxyz.read_tifxyz(Path(e["folder"]))
                a_bf = hunt_state.compute_piece_area_metrics(
                    m_backfill, target["pixel_size_um"], piece_name=e["piece"]
                )
                e.setdefault("source_piece_id", a_bf["source_piece_id"])
                e.setdefault("locked_core_nodes", a_bf["locked_core_nodes"])
                e.setdefault("locked_core_cm2", a_bf["locked_core_cm2"])
                e.setdefault("nominal_readable_cm2", a_bf["nominal_readable_cm2"])
                e.setdefault("xyz_owned_locked_quads_cm2", a_bf["xyz_owned_locked_quads_cm2"])
                e.setdefault("herculex_recorded_core_cm2", a_bf["herculex_recorded_core_cm2"])

        eligible_pieces = [
            e
            for e in exported
            if e.get("nominal_readable_cm2", e["approx_area_cm2"]) >= args.min_piece_area_cm2
        ][: args.max_screen_pieces]
        unit_unique_sources_exp = len({str(e["source_piece_id"]) for e in exported})
        unit_unique_sources_scr = len({str(e["source_piece_id"]) for e in eligible_pieces})
        unit_locked_exp_cm2 = round(sum(float(e["locked_core_cm2"]) for e in exported), 3)
        unit_nominal_exp_cm2 = round(sum(float(e["nominal_readable_cm2"]) for e in exported), 3)
        unit_locked_scr_cm2 = round(sum(float(e["locked_core_cm2"]) for e in eligible_pieces), 3)
        unit_nominal_scr_cm2 = round(sum(float(e["nominal_readable_cm2"]) for e in eligible_pieces), 3)
        print(
            f"[hunt] Unit {unit_name}: exported {len(exported)} blocks ({unit_unique_sources_exp} "
            f"unique source pieces, locked_core={unit_locked_exp_cm2:.1f} cm^2, "
            f"nominal={unit_nominal_exp_cm2:.1f} cm^2); screening top {len(eligible_pieces)} "
            f"({unit_unique_sources_scr} unique sources, locked_core={unit_locked_scr_cm2:.1f} cm^2)",
            flush=True,
        )

        # Stage A: Fast dual-face screen on all eligible pieces (per-piece resumable!)
        screen_scores: list[dict[str, Any]] = []
        cached_renders: dict[str, dict[str, Any]] = {}
        stage_a_resumed_count = 0

        for idx, entry in enumerate(eligible_pieces):
            pname = entry["piece"]
            mesh_sha = entry["content_sha256"]
            if args.resume:
                rec_a = store.load_stage_a(pname, mesh_sha)
                if rec_a is not None:
                    stage_a_resumed_count += 1
                    if not rec_a.get("skipped"):
                        screen_scores.append(
                            {
                                "piece": pname,
                                "area_cm2": entry["approx_area_cm2"],
                                "stage_a_score": float(rec_a["stage_a_score"]),
                            }
                        )
                    continue

            sampled = _sample_piece_stack(entry, offsets_stage_a)
            if sampled is None:
                store.save_stage_a(pname, mesh_sha, {"skipped": True, "reason": "low_valid_frac"})
                continue
            stack17, valid17, io_delta = sampled
            papyrus = hunter.papyrus_continuity_mask(
                stack17[papyrus_a_start:papyrus_a_stop], valid17
            )
            if float(papyrus.mean()) < 0.10:
                store.save_stage_a(
                    pname,
                    mesh_sha,
                    {"skipped": True, "reason": "low_papyrus_frac", "ct_io": io_delta},
                )
                print(
                    f"  [Stage A {idx+1}/{len(eligible_pieces)}] {pname:18s} | "
                    f"area={entry['approx_area_cm2']:5.2f} cm^2 | SKIP(low_papyrus) | "
                    f"{_format_io_telemetry(io_delta)}",
                    flush=True,
                )
                continue

            u_pos, u_neg = _run_unet_pair(stack17)
            del stack17
            c_pos = hunter.rank_piece_candidates(
                pname, "+n", {"unet": u_pos}, {"unet": u_neg}, papyrus,
                pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
            )
            c_neg = hunter.rank_piece_candidates(
                pname, "-n", {"unet": u_neg}, {"unet": u_pos}, papyrus,
                pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
            )
            best_a = max([c.score for c in (*c_pos, *c_neg)], default=0.0)
            store.save_stage_a(
                pname,
                mesh_sha,
                {
                    "skipped": False,
                    "area_cm2": entry["approx_area_cm2"],
                    "papyrus_frac": round(float(papyrus.mean()), 4),
                    "stage_a_score": float(best_a),
                    "ct_io": io_delta,
                },
            )
            screen_scores.append({"piece": pname, "area_cm2": entry["approx_area_cm2"], "stage_a_score": best_a})
            print(
                f"  [Stage A {idx+1}/{len(eligible_pieces)}] {pname:18s} | "
                f"area={entry['approx_area_cm2']:5.2f} cm^2 | screen_score={best_a:5.1f} | "
                f"{_format_io_telemetry(io_delta)}",
                flush=True,
            )
            # Retain only lightweight 2D U-Net maps (never 28-layer CT stacks) for Stage B shift=0 reuse
            cached_renders[pname] = {
                "valid17": valid17,
                "u_pos": u_pos,
                "u_neg": u_neg,
                "stage_a_score": best_a,
            }
            if len(cached_renders) > args.top_k_deep + 4:
                worst = min(cached_renders, key=lambda k: cached_renders[k]["stage_a_score"])
                del cached_renders[worst]

        if stage_a_resumed_count:
            print(f"[hunt] [RESUME] Restored {stage_a_resumed_count} Stage A piece checkpoints", flush=True)

        # Stage B: Deep multi-family verification on Top-K pieces (per-piece resumable!)
        screen_scores.sort(key=lambda r: -r["stage_a_score"])
        entry_by_name = {e["piece"]: e for e in eligible_pieces}
        deep_names = [r["piece"] for r in screen_scores[: args.top_k_deep] if r["piece"] in entry_by_name]
        stage_b_resumed_count = 0

        for pname in deep_names:
            entry = entry_by_name[pname]
            mesh_sha = entry["content_sha256"]
            if args.resume:
                cached_b = store.load_stage_b(pname, mesh_sha)
                if cached_b is not None:
                    stage_b_resumed_count += 1
                    all_candidates_raw.extend(cached_b)
                    print(f"[hunt] [RESUME] Reused Stage B checkpoint for {pname} ({len(cached_b)} hits)", flush=True)
                    continue

            sampled = _sample_piece_stack(entry, offsets_all)
            if sampled is None:
                store.save_stage_b(pname, mesh_sha, [])
                continue
            stack, valid, io_delta_b = sampled
            blob = cached_renders.get(pname)
            if blob is not None and np.array_equal(blob["valid17"], valid):
                u_pos_0, u_neg_0 = blob["u_pos"], blob["u_neg"]
                score_a = float(blob["stage_a_score"])
            else:
                u_pos_0, u_neg_0 = None, None
                score_a = next((r["stage_a_score"] for r in screen_scores if r["piece"] == pname), 0.0)
            print(
                f"\n[hunt] [Stage B Deep Multi-Family] {unit_name}/{pname} (screen={score_a:.1f}) | "
                f"{_format_io_telemetry(io_delta_b)}",
                flush=True,
            )
            stage_b_mesh = tifxyz.read_tifxyz(Path(entry["folder"]))
            piece_hits: list[dict[str, Any]] = []

            for shift in shifts:
                z_start = max_shift + shift
                sub24 = stack[z_start : z_start + 24]
                ct_mid_s = sub24[12]
                papyrus_s = hunter.papyrus_continuity_mask(sub24[9:15], valid)
                if float(papyrus_s.mean()) < 0.05:
                    continue

                if shift == 0 and u_pos_0 is not None and u_neg_0 is not None:
                    u_pos_s, u_neg_s = u_pos_0, u_neg_0
                else:
                    u_pos_s, u_neg_s = _run_unet_pair(sub24)

                hc_pos_raw, hc_cov_pos = diverse_models.predict_hecate(
                    hecate_model, sub24, src_spacing_um=um, valid_mask=valid, eval_mask=papyrus_s,
                    reverse=False, stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16",
                )
                hc_neg_raw, hc_cov_neg = diverse_models.predict_hecate(
                    hecate_model, sub24, src_spacing_um=um, valid_mask=valid, eval_mask=papyrus_s,
                    reverse=True, stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16",
                )
                hc_pos = hunter.calibrate_hecate(hc_pos_raw)
                hc_neg = hunter.calibrate_hecate(hc_neg_raw)
                stage_b_support = papyrus_s & np.asarray(hc_cov_pos, dtype=bool) & np.asarray(hc_cov_neg, dtype=bool)

                fam_pos = {"unet": u_pos_s, "hecate": hc_pos}
                fam_neg = {"unet": u_neg_s, "hecate": hc_neg}
                if v8in_model is not None:
                    v8_pos, v8_cov_pos = diverse_models.predict_v8in(
                        v8in_model, sub24, valid_mask=valid, eval_mask=papyrus_s,
                        reverse=False, stride=args.v8in_stride, batch_size=16,
                    )
                    v8_neg, v8_cov_neg = diverse_models.predict_v8in(
                        v8in_model, sub24, valid_mask=valid, eval_mask=papyrus_s,
                        reverse=True, stride=args.v8in_stride, batch_size=16,
                    )
                    fam_pos["v8in"] = v8_pos
                    fam_neg["v8in"] = v8_neg
                    stage_b_support &= np.asarray(v8_cov_pos, dtype=bool) & np.asarray(v8_cov_neg, dtype=bool)
                if studio_model is not None:
                    st_pos, st_cov_pos = diverse_models.predict_studio_softloss(
                        studio_model, sub24, valid_mask=valid, eval_mask=papyrus_s,
                        reverse=False, stride=args.studio_stride, batch_size=args.studio_batch_size,
                        precision="bf16",
                    )
                    st_neg, st_cov_neg = diverse_models.predict_studio_softloss(
                        studio_model, sub24, valid_mask=valid, eval_mask=papyrus_s,
                        reverse=True, stride=args.studio_stride, batch_size=args.studio_batch_size,
                        precision="bf16",
                    )
                    fam_pos["studio"] = st_pos
                    fam_neg["studio"] = st_neg
                    stage_b_support &= np.asarray(st_cov_pos, dtype=bool) & np.asarray(st_cov_neg, dtype=bool)
                if float(stage_b_support.mean()) < 0.05:
                    continue

                for face, f_fwd, f_opp in (("+n", fam_pos, fam_neg), ("-n", fam_neg, fam_pos)):
                    cons = hunter.cross_architecture_consensus(f_fwd, opposite_maps=f_opp, valid=stage_b_support)
                    opp_mean = np.mean(list(f_opp.values()), axis=0, dtype=np.float32)
                    for area_cm2 in (4.0, 1.0):
                        hits = hunter.rank_piece_candidates(
                            pname, f"{face}@dz{shift:+d}", f_fwd, f_opp, stage_b_support,
                            pixel_size_um=um, target_area_cm2=area_cm2, max_candidates=4,
                        )
                        for h_cand in hits:
                            d = h_cand.to_dict()
                            cid = f"{unit_name}_{pname}_{face}_dz{shift:+d}_{int(area_cm2)}cm2_y{h_cand.y0}_x{h_cand.x0}"
                            d["candidate_id"] = cid
                            d["unit"] = unit_name
                            d["depth_shift_vox"] = shift
                            d["normal_convention"] = args.normal_convention
                            d["mesh_content_sha256"] = mesh_sha
                            d["source_piece_id"] = entry["source_piece_id"]
                            d["locked_core_cm2"] = float(entry["locked_core_cm2"])
                            d["nominal_readable_cm2"] = float(entry["nominal_readable_cm2"])
                            y0, x0, sz = h_cand.y0, h_cand.x0, h_cand.size_px
                            # Record 3D window centroid in native CT voxels for sibling-block reconciliation
                            gs = float(stage_b_mesh.stride)
                            gh_m, gw_m = stage_b_mesh.grid_shape
                            gr0 = max(0, min(gh_m - 1, int(y0 // gs)))
                            gr1 = max(gr0 + 1, min(gh_m, int((y0 + sz) // gs) + 1))
                            gc0 = max(0, min(gw_m - 1, int(x0 // gs)))
                            gc1 = max(gc0 + 1, min(gw_m, int((x0 + sz) // gs) + 1))
                            sub_v = stage_b_mesh.valid[gr0:gr1, gc0:gc1]
                            if sub_v.any():
                                pts_sub = stage_b_mesh.xyz[:, gr0:gr1, gc0:gc1][:, sub_v]
                                d["centroid_xyz_vox"] = [round(float(v), 2) for v in pts_sub.mean(axis=1)]
                            else:
                                d["centroid_xyz_vox"] = None
                            sl = (slice(y0, y0 + sz), slice(x0, x0 + sz))
                            cached_strip = store.strip_cache_path(cid)
                            hunter.save_candidate_strip(
                                cached_strip,
                                ct_mid=ct_mid_s[sl],
                                valid=stage_b_support[sl],
                                family_maps={k: v[sl] for k, v in f_fwd.items()},
                                consensus=cons["directional"][sl],
                                opposite_mean=opp_mean[sl],
                                panel_px=512,
                            )
                            d["cached_strip_path"] = str(cached_strip)
                            piece_hits.append(d)

            store.save_stage_b(pname, mesh_sha, piece_hits)
            all_candidates_raw.extend(piece_hits)

        unit_reports.append(
            {
                "unit": unit_name,
                "z_target": z_target,
                "resumed_unit_export": unit_resumed,
                "stage_a_resumed_pieces": stage_a_resumed_count,
                "stage_b_resumed_pieces": stage_b_resumed_count,
                "pieces_exported_total": len(exported),
                "unique_source_pieces_exported": unit_unique_sources_exp,
                "exported_locked_core_cm2_total": unit_locked_exp_cm2,
                "exported_nominal_readable_cm2_total": unit_nominal_exp_cm2,
                "pieces_screened": len(screen_scores),
                "unique_source_pieces_screened": unit_unique_sources_scr,
                "screened_locked_core_cm2_total": unit_locked_scr_cm2,
                "screened_nominal_readable_cm2_total": unit_nominal_scr_cm2,
                "pieces_deep_verified": deep_names,
                "stage_a_ranking": screen_scores[:20],
            }
        )

    # 3. Cross-shift/scale deduplication & Top-N contact strip export across all z-bands
    deduped = hunter.deduplicate_candidates_across_shifts(all_candidates_raw, overlap_threshold=0.35)
    top_cands = deduped[: args.top_n_export]
    cands_dir = run_dir / "candidates"
    if cands_dir.exists():
        shutil.rmtree(cands_dir)
    cands_dir.mkdir(parents=True, exist_ok=True)
    exported_cands: list[dict[str, Any]] = []
    for rank, cand in enumerate(top_cands, start=1):
        c = dict(cand)
        src_strip = Path(c.pop("cached_strip_path"))
        fname = f"rank{rank:02d}_score{c['score']:05.1f}_{c['candidate_id']}.png"
        shutil.copy2(src_strip, cands_dir / fname)
        c["strip_png"] = fname
        exported_cands.append(c)

    ct_io_summary = ct.stats()
    ct.close()
    reconciled_3d = hunt_state.reconcile_candidates_in_3d(exported_cands, distance_vox=160.0)
    provenance = hunt_state.collect_run_provenance(checkpoint_sha256s=checkpoint_sha256s)
    summary = {
        "run_id": run_id,
        "git_commit_sha": provenance["git_commit_sha"],
        "git_dirty": provenance["git_dirty"],
        "checkpoint_sha256s": provenance["checkpoint_sha256s"],
        "verdict_passed": False,  # Exploratory hunt only; requires Step 3B + blind human review
        "gpu": live_gpu,
        "finished_utc": datetime.now(UTC).isoformat(),
        "target": target,
        "normal_convention": args.normal_convention,
        "pixel_convention": "node",
        "sampling_device": str(device),
        "stage_a_layers": 17,
        "stage_b_layers": int(total_depth),
        "prefetch_workers": int(args.prefetch_workers),
        "max_screen_pieces": int(args.max_screen_pieces),
        "ct_io_stats": ct_io_summary,
        "candidate_strip_panel_order": plan["candidate_strip_panel_order"],
        "herculex_unit": unit_reports[0]["unit"] if len(unit_reports) == 1 else None,
        "herculex_units": [u["unit"] for u in unit_reports],
        "unit_reports": unit_reports,
        "pieces_exported_total": sum(u["pieces_exported_total"] for u in unit_reports),
        "unique_source_pieces_exported": sum(u["unique_source_pieces_exported"] for u in unit_reports),
        "exported_locked_core_cm2_total": round(
            sum(u["exported_locked_core_cm2_total"] for u in unit_reports), 3
        ),
        "exported_nominal_readable_cm2_total": round(
            sum(u["exported_nominal_readable_cm2_total"] for u in unit_reports), 3
        ),
        "pieces_screened": sum(u["pieces_screened"] for u in unit_reports),
        "unique_source_pieces_screened": sum(u["unique_source_pieces_screened"] for u in unit_reports),
        "screened_locked_core_cm2_total": round(
            sum(u["screened_locked_core_cm2_total"] for u in unit_reports), 3
        ),
        "screened_nominal_readable_cm2_total": round(
            sum(u["screened_nominal_readable_cm2_total"] for u in unit_reports), 3
        ),
        "area_accounting_note": (
            "locked_core_cm2 counts owned non-overlap core nodes with quality==1; "
            "nominal_readable_cm2 counts all valid sampling nodes including programmatic infill "
            "and overlap margins. Sibling blocks sharing source_piece_id overlap in 3D and are "
            "reconciled in candidate_3d_reconciliation."
        ),
        "candidate_3d_reconciliation": reconciled_3d,
        "pieces_deep_verified": [
            f"{u['unit']}/{p}" if multi_band else p
            for u in unit_reports
            for p in u["pieces_deep_verified"]
        ],
        "raw_candidates_count": len(all_candidates_raw),
        "deduped_candidates_count": len(deduped),
        "stage_a_ranking": unit_reports[0]["stage_a_ranking"] if len(unit_reports) == 1 else None,
        "top_candidates": exported_cands,
    }
    hunt_state.atomic_write_json(run_dir / "summary.json", summary)

    print("\n" + "=" * 84, flush=True)
    print(
        f"HUNT COMPLETE: {target['sample_id']} units={[u['unit'] for u in unit_reports]} | "
        f"{len(exported_cands)} top distinct candidates exported (from {len(all_candidates_raw)} raw)",
        flush=True,
    )
    for rank, c in enumerate(exported_cands[:10], start=1):
        print(
            f"  #{rank:02d} score={c['score']:5.1f} | {c.get('unit',''):14s} {c['piece']:14s} "
            f"{c['face']:9s} {c.get('actual_area_cm2', c['target_area_cm2']):.2f}cm2 | "
            f"corr={c['cross_arch_corr']:.2f} | pol={c['polarity_margin_on_ink']:+.2f} | "
            f"strokes={c['stroke_components']:2d} | ink={c['ink_area_frac']*100:.1f}%",
            flush=True,
        )
    if args.zip:
        top_keys = {(c.get("unit", ""), c["piece"]) for c in exported_cands}
        zpath = run_dir.with_name(f"{run_id}_hunt.zip")
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            zf.write(run_dir / "summary.json", f"{run_id}/summary.json")
            for inv in sorted(run_dir.rglob("meshes/inventory.json")):
                zf.write(inv, f"{run_id}/{inv.relative_to(run_dir).as_posix()}")
            for f in sorted(cands_dir.glob("*.png")):
                zf.write(f, f"{run_id}/candidates/{f.name}")
            for key in sorted(top_keys):
                pdir = piece_folder_index.get(key)
                if pdir and pdir.is_dir():
                    rel_base = pdir.relative_to(run_dir).as_posix()
                    for f in sorted(pdir.rglob("*")):
                        if f.is_file():
                            zf.write(f, f"{run_id}/{rel_base}/{f.relative_to(pdir).as_posix()}")
        print(f"ZIP: {zpath} ({zpath.stat().st_size / 1e6:.2f} MB)", flush=True)
    print("=" * 84, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
