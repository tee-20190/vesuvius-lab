"""Step 3 First Letters Hunter: prize-compliant autonomous unwrapping + dual-face 3-family hunt.

Given any prize-eligible Herculaneum scroll (validated via ``vesuvius_lab.catalog`` so non-prize
2.4 um rescans are hard-blocked):

  1. Runs isolated HerculeX (``adambetka2/HerculeX@9f59e96`` inside its own locked Python 3.11
     interpreter) over a target z-band directly from ``s3://vesuvius-challenge-open-data`` and
     exports every ``readable_mesh`` ``tifxyz`` piece with SHA-256 hashes.
  2. Stage A (Fast Dual-Face Screen): renders 24-layer CT surface stacks for every piece above
     ``--min-piece-area-cm2`` and screens BOTH normal polarities (``+n`` and ``-n``) with Family A
     (``argus_v3`` + ``argus_v3_ik_clean``).
  3. Stage B (Deep 3-Family Consensus): takes the Top-K highest-contrast pieces from Stage A and
     runs genuinely independent Family B (``ink_8um_v8in`` ResNet3D-50) and Family C
     (``hecate_9_6um`` ResNet-152 3D + learned depth attention) across BOTH faces (``+n`` and ``-n``)
     and requested depth shifts (e.g., ``-2,0,2``).
  4. Masks dark CT voids via ``papyrus_continuity_mask``, ranks non-overlapping ``4 cm^2`` and
     ``1 cm^2`` candidates across both faces, and exports compact inspectable contact strips +
     top ``tifxyz`` meshes in one ZIP.

Locally on Windows, ``--dry-run`` verifies prize eligibility and prints the exact hunt plan
without importing PyTorch or hitting S3.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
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
        diverse_models,
        herculex_guard,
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
_UM_RE = re.compile(r"(\d+\.\d+)um")

_HERCULEX_FIT_SNIPPET = r'''
import json, shutil, sys, time
from pathlib import Path
import numpy as np
import tifffile
from storage import data_roots as roots
from runner import stage_queue
from unwrapping.detection import detect_nodes, gpu_nodes
from unwrapping.level import run_levels
from sampling import column_sampling as sampler

req = json.loads(Path(sys.argv[1]).read_text())
sample, volume = req["sample"], req["volume"]
z_target = req.get("z_target")
out_root = Path(req["out_dir"])
min_cells = int(req.get("min_cells", 100))

class Fetched:
    def __init__(self, folder): self.folder = folder
    def result(self): return self.folder

# Compile CUDA NVRTC kernel before downloading any bricks
gpu_nodes.gpu_library()

# Pick the single HerculeX rows-* unit matching z_target (or middle unit if omitted)
pending = list(detect_nodes.jobs([sample], False, volume))
nodes_dir = roots.stage_folder(roots.scan_folder(sample, volume, route=roots.NODE_ROUTE), "nodes")
existing = sorted(p.name for p in nodes_dir.iterdir() if p.is_dir() and not p.name.endswith(".building")) if nodes_dir.is_dir() else []

chosen_name = None
if existing:
    chosen_name = existing[0]
    print(f"[hx-hunt] Reusing already-detected unit {chosen_name}", flush=True)
else:
    if not pending:
        raise RuntimeError(f"No pending HerculeX units found for {sample}:{volume}")
    if z_target is None:
        job = pending[len(pending) // 2]
    else:
        # Each job has level-1 planes (half of native Z)
        z_lvl1 = z_target / 2.0
        job = min(pending, key=lambda j: abs(0.5 * (j["planes"][0] + j["planes"][1]) - z_lvl1))
    chosen_name = job["out"].name
    print(f"[hx-hunt] Fetching & detecting unit {chosen_name} (lvl1 planes={job['planes']})", flush=True)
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

Path(req["report_path"]).write_text(json.dumps({"ok": True, "unit": chosen_name, "exported_count": len(exported), "exported": exported}, indent=2))
print(f"[hx-hunt] Exported {len(exported)} readable tifxyz pieces from {chosen_name}", flush=True)
'''


def resolve_scroll_target(sample_id: str, track: catalog.PrizeTrack = "first_letters") -> dict[str, Any]:
    """Resolve and prize-validate a scroll sample_id to its official S3 OME-Zarr URL and voxel size."""
    eligible = (
        catalog.FIRST_LETTERS_ELIGIBLE_VOLUMES
        if track == "first_letters"
        else catalog.GRAND_PRIZE_ELIGIBLE_VOLUMES
    )
    if sample_id not in eligible:
        raise ValueError(
            f"{sample_id!r} is not in {track} eligible list. Eligible: {sorted(eligible)}"
        )
    volume_id = eligible[sample_id]
    catalog.validate_prize_volume(sample_id, volume_id, track)
    uri = catalog.PRIZE_ELIGIBLE_OME_ZARR_URLS[(sample_id, volume_id)]
    m = _UM_RE.search(uri)
    if not m:
        raise ValueError(f"Could not parse voxel spacing from URI: {uri}")
    return {
        "sample_id": sample_id,
        "volume_id": volume_id,
        "track": track,
        "uri": uri,
        "pixel_size_um": float(m.group(1)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scroll",
        required=True,
        help="Prize-eligible scroll ID, e.g. PHerc0257, PHerc1545, PHerc0268, PHerc0800, PHerc1203",
    )
    p.add_argument("--track", choices=("first_letters", "grand_prize"), default="first_letters")
    p.add_argument(
        "--z-center",
        type=int,
        default=None,
        help="Target native Z slice center; selects the closest HerculeX rows-* unit (default: middle unit)",
    )
    p.add_argument("--unit-rows", type=int, default=12, help="HerculeX unit row count (12 ~= 3072 native Z slices)")
    p.add_argument("--herculex-root", type=Path, default=Path("/content/HerculeX"))
    p.add_argument("--herculex-data", type=Path, default=Path("/content/herculex_hunt_data"))
    p.add_argument("--diverse-registry", type=Path, default=Path("configs/models/diverse_ensemble_v1.json"))
    p.add_argument("--benchmark-manifest", type=Path, default=Path("configs/benchmarks/cross_scroll_v2/manifest.json"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--min-piece-area-cm2", type=float, default=1.0)
    p.add_argument("--max-screen-pieces", type=int, default=40)
    p.add_argument("--top-k-deep", type=int, default=8, help="Top pieces from Stage A sent to full multi-family verification")
    p.add_argument("--depth-shifts", default="0", help="Comma-separated center-depth voxel shifts for Stage B (e.g. '-2,0,2' or '0')")
    p.add_argument("--include-v8in", action="store_true", help="Also run v8-in ResNet3D-50 as a 3rd opinion in Stage B (slower; default uses U-Net + calibrated Hecate)")
    p.add_argument("--v8in-stride", type=int, default=32)
    p.add_argument("--hecate-stride", type=int, default=32)
    p.add_argument("--hecate-batch-size", type=int, default=32)
    p.add_argument("--top-n-export", type=int, default=25)
    p.add_argument("--min-free-gb", type=float, default=15.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--zip", action="store_true")
    return p.parse_args()


def _run_herculex_unit(
    args: argparse.Namespace, target: dict[str, Any], run_dir: Path
) -> tuple[str, list[dict[str, Any]]]:
    """Run isolated HerculeX detect -> pieces -> readable_mesh export and verify every tifxyz."""
    hx_root = args.herculex_root.resolve()
    hx_data = args.herculex_data.resolve()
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

    work_dir = run_dir / "fit"
    work_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = run_dir / "meshes" / "sampling"
    req_path = work_dir / "hunt_fit_request.json"
    rep_path = work_dir / "hunt_fit_report.json"
    req_path.write_text(
        json.dumps(
            {
                "sample": target["sample_id"],
                "volume": target["volume_id"],
                "z_target": args.z_center,
                "out_dir": str(meshes_dir),
                "report_path": str(rep_path),
                "min_cells": 100,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(hx_python), "-", str(req_path)],
        input=_HERCULEX_FIT_SNIPPET,
        cwd=str(hx_root),
        env=env,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not rep_path.is_file():
        raise RuntimeError(f"Isolated HerculeX hunt fit failed (rc={proc.returncode})")
    report = json.loads(rep_path.read_text(encoding="utf-8"))

    exported: list[dict[str, Any]] = []
    px_cm2 = (target["pixel_size_um"] * 1e-4) ** 2
    for pdir in sorted(meshes_dir.iterdir()):
        if not pdir.is_dir() or not (pdir / "meta.json").is_file():
            continue
        loaded = tifxyz.load_verified(pdir, tifxyz.folder_sha256(pdir))
        valid_cells = int(loaded.mesh.valid.sum())
        approx_area_cm2 = float(valid_cells * (loaded.mesh.stride**2) * px_cm2)
        exported.append(
            {
                "piece": pdir.name,
                "folder": str(pdir),
                "content_sha256": loaded.content_sha256,
                "stride": float(loaded.mesh.stride),
                "grid_shape": list(loaded.mesh.grid_shape),
                "valid_nodes": valid_cells,
                "approx_area_cm2": round(approx_area_cm2, 3),
            }
        )
    exported.sort(key=lambda e: -e["approx_area_cm2"])
    (run_dir / "meshes" / "inventory.json").write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
    return str(report["unit"]), exported


def main() -> int:
    args = parse_args()
    target = resolve_scroll_target(args.scroll, track=args.track)
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    shifts = [int(s.strip()) for s in args.depth_shifts.split(",") if s.strip()]

    plan = {
        "mode": "step3_hunt_dry_run" if args.dry_run else "step3_hunt",
        "prize_validated": True,
        "target": target,
        "z_center": args.z_center,
        "unit_rows": args.unit_rows,
        "stage_a_screen_models": ["argus_v3", "argus_v3_ik_clean"],
        "stage_b_deep_models": [
            "argus_v3",
            "argus_v3_ik_clean",
            "hecate_9_6um",
            *(["ink_8um_v8in"] if args.include_v8in else []),
        ],
        "faces": ["+n", "-n"],
        "depth_shifts_vox": shifts,
        "min_piece_area_cm2": args.min_piece_area_cm2,
        "top_k_deep": args.top_k_deep,
        "top_n_export": args.top_n_export,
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
        raise SystemExit("Scroll hunter requires a CUDA GPU.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)
    print(f"[hunt] Target: {target['sample_id']} ({target['volume_id']}, {target['pixel_size_um']} um) | GPU: {live_gpu}", flush=True)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    run_id = baseline.validate_run_id(args.run_id or f"hunt-{target['sample_id']}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    run_dir = (args.out_dir.resolve() / run_id).resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    baseline.check_target_free_space_before_mkdir([args.out_dir.resolve(), ckpt_dir, args.herculex_data.resolve()], args.min_free_gb)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Open CT volume directly from official prize S3 OME-Zarr
    ct = cs.open_s3_volume(
        f"{target['uri'].rstrip('/')}/0",
        S3_OPTIONS,
        cache_dir=Path("/content/ct_cache") / target["sample_id"],
        max_cached_chunks=1024,
    )
    print(f"[hunt] Opened prize CT {ct.spec.shape} ({target['pixel_size_um']} um)", flush=True)

    # 2. Run isolated HerculeX on the selected unit and save every tifxyz mesh
    unit_name, exported = _run_herculex_unit(args, target, run_dir)
    eligible_pieces = [e for e in exported if e["approx_area_cm2"] >= args.min_piece_area_cm2][: args.max_screen_pieces]
    print(f"[hunt] Unit {unit_name}: exported {len(exported)} pieces; screening top {len(eligible_pieces)} (>= {args.min_piece_area_cm2} cm^2)", flush=True)

    # 3. Load Family A (screen) + Family B & C (deep) checkpoints
    bench_manifest, _ = benchmark.load_frozen_manifest(args.benchmark_manifest)
    model_specs = div_reg["models"]
    model_args = argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto")
    unet_models: dict[str, dict[str, Any]] = {}
    for name in ("argus_v3", "argus_v3_ik_clean"):
        ck = baseline.fetch_checkpoint(name, bench_manifest["checkpoints"][name], ckpt_dir)
        entry = baseline.load_model(name, ck, bench_manifest, model_args, device)
        entry["batch_size"] = max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict"] = baseline.make_predict(entry, device, tta=1)
        unet_models[name] = entry

    v8in_model = (
        diverse_models.load_v8in(
            diverse_models.fetch_verified_checkpoint(model_specs["ink_8um_v8in"], ckpt_dir / "v8in"),
            device=device,
        )
        if args.include_v8in
        else None
    )
    hecate_model = diverse_models.load_hecate(
        diverse_models.fetch_verified_checkpoint(model_specs["hecate_9_6um"], ckpt_dir / "hecate"), device=device
    )

    def _run_unet_pair(stack_24: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sub17 = diverse_models.select_central_layers(stack_24, 17, reverse=False)
        pos_list, neg_list = [], []
        for entry in unet_models.values():
            maps, _ = fi.sliding_window_predict(
                sub17,
                entry["predict"],
                patch_size=entry["patch_size"],
                stride=entry["stride"],
                batch_size=entry["batch_size"],
                reverse=True,
                workers=4,
            )
            pos_list.append(maps["forward"])
            neg_list.append(maps["reverse"])
        return np.mean(pos_list, axis=0, dtype=np.float32), np.mean(neg_list, axis=0, dtype=np.float32)

    um = target["pixel_size_um"]
    max_shift = max(abs(s) for s in shifts)
    total_depth = 24 + 2 * max_shift
    offsets_all = tuple(i - (total_depth - 1) / 2.0 for i in range(total_depth))

    # 4. Stage A: Fast dual-face screen on all eligible pieces using Family A
    screen_scores: list[dict[str, Any]] = []
    cached_renders: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(eligible_pieces):
        pname = entry["piece"]
        mesh = tifxyz.read_tifxyz(Path(entry["folder"]))
        h_px, w_px = mesh.pixel_shape
        patch = tifxyz.pixel_surface(
            mesh,
            (0, h_px),
            (0, w_px),
            normal_convention="col_cross_row",
            pixel_convention="grid_corners",
            normal_sign=1,
        )
        if float(patch.valid.mean()) < 0.15:
            continue
        stack, measured = cs.sample_layers(
            ct, patch.points, patch.normals, patch.valid, offsets_all, tile=512, with_support=True
        )
        valid = patch.valid & measured.all(axis=0)
        stack[:, ~valid] = 0
        ct_mid = stack[total_depth // 2]
        papyrus = hunter.papyrus_continuity_mask(ct_mid, valid)
        if float(papyrus.mean()) < 0.10:
            continue

        center_24 = stack[max_shift : max_shift + 24]
        u_pos, u_neg = _run_unet_pair(center_24)
        c_pos = hunter.rank_piece_candidates(
            pname, "+n", {"unet": u_pos}, {"unet": u_neg}, papyrus,
            pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
        )
        c_neg = hunter.rank_piece_candidates(
            pname, "-n", {"unet": u_neg}, {"unet": u_pos}, papyrus,
            pixel_size_um=um, target_area_cm2=1.0, max_candidates=2,
        )
        best_a = max([c.score for c in (*c_pos, *c_neg)], default=0.0)
        screen_scores.append({"piece": pname, "area_cm2": entry["approx_area_cm2"], "stage_a_score": best_a})
        print(f"  [Stage A {idx+1}/{len(eligible_pieces)}] {pname:18s} | area={entry['approx_area_cm2']:5.2f} cm^2 | screen_score={best_a:5.1f}", flush=True)
        cached_renders[pname] = {
            "entry": entry, "stack": stack, "valid": valid, "papyrus": papyrus,
            "ct_mid": ct_mid, "u_pos": u_pos, "u_neg": u_neg, "stage_a_score": best_a,
        }
        if len(cached_renders) > args.top_k_deep + 4:
            worst = min(cached_renders, key=lambda k: cached_renders[k]["stage_a_score"])
            del cached_renders[worst]

    # 5. Stage B: Deep 3-family verification on Top-K pieces across both faces & requested depth shifts
    screen_scores.sort(key=lambda r: -r["stage_a_score"])
    deep_names = [r["piece"] for r in screen_scores[: args.top_k_deep] if r["piece"] in cached_renders]
    all_candidates: list[dict[str, Any]] = []
    cand_arrays: dict[str, dict[str, Any]] = {}

    for pname in deep_names:
        blob = cached_renders[pname]
        stack = blob["stack"]
        valid = blob["valid"]
        papyrus = blob["papyrus"]
        ct_mid = blob["ct_mid"]
        print(f"\n[hunt] [Stage B Deep 3-Family] {pname} (screen={blob['stage_a_score']:.1f})", flush=True)

        for shift in shifts:
            z_start = max_shift + shift
            sub24 = stack[z_start : z_start + 24]
            if shift == 0:
                u_pos_s, u_neg_s = blob["u_pos"], blob["u_neg"]
            else:
                u_pos_s, u_neg_s = _run_unet_pair(sub24)
            hc_pos_raw, _ = diverse_models.predict_hecate(
                hecate_model, sub24, src_spacing_um=um, valid_mask=valid, eval_mask=papyrus,
                reverse=False, stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16",
            )
            hc_neg_raw, _ = diverse_models.predict_hecate(
                hecate_model, sub24, src_spacing_um=um, valid_mask=valid, eval_mask=papyrus,
                reverse=True, stride=args.hecate_stride, batch_size=args.hecate_batch_size, precision="bf16",
            )
            hc_pos = hunter.calibrate_hecate(hc_pos_raw)
            hc_neg = hunter.calibrate_hecate(hc_neg_raw)

            fam_pos = {"unet": u_pos_s, "hecate": hc_pos}
            fam_neg = {"unet": u_neg_s, "hecate": hc_neg}
            if v8in_model is not None:
                v8_pos, _ = diverse_models.predict_v8in(
                    v8in_model, sub24, valid_mask=valid, eval_mask=papyrus,
                    reverse=False, stride=args.v8in_stride, batch_size=16,
                )
                v8_neg, _ = diverse_models.predict_v8in(
                    v8in_model, sub24, valid_mask=valid, eval_mask=papyrus,
                    reverse=True, stride=args.v8in_stride, batch_size=16,
                )
                fam_pos["v8in"] = v8_pos
                fam_neg["v8in"] = v8_neg

            for face, f_fwd, f_opp in (("+n", fam_pos, fam_neg), ("-n", fam_neg, fam_pos)):
                cons = hunter.cross_architecture_consensus(f_fwd, opposite_maps=f_opp, valid=papyrus)
                opp_mean = np.mean(list(f_opp.values()), axis=0, dtype=np.float32)
                for area_cm2 in (4.0, 1.0):
                    hits = hunter.rank_piece_candidates(
                        pname, f"{face}@dz{shift:+d}", f_fwd, f_opp, papyrus,
                        pixel_size_um=um, target_area_cm2=area_cm2, max_candidates=4,
                    )
                    for h_cand in hits:
                        d = h_cand.to_dict()
                        cid = f"{pname}_{face}_dz{shift:+d}_{int(area_cm2)}cm2_y{h_cand.y0}_x{h_cand.x0}"
                        d["candidate_id"] = cid
                        d["depth_shift_vox"] = shift
                        all_candidates.append(d)
                        cand_arrays[cid] = {
                            "y0": h_cand.y0, "x0": h_cand.x0, "size": h_cand.size_px,
                            "ct_mid": ct_mid, "papyrus": papyrus,
                            "f_fwd": f_fwd, "cons": cons["directional"], "opp_mean": opp_mean,
                        }

    # 6. Export Top-N candidate contact strips & summary
    all_candidates.sort(key=lambda c: -c["score"])
    top_cands = all_candidates[: args.top_n_export]
    for rank, c in enumerate(top_cands, start=1):
        arrs = cand_arrays[c["candidate_id"]]
        y0, x0, sz = arrs["y0"], arrs["x0"], arrs["size"]
        sl = (slice(y0, y0 + sz), slice(x0, x0 + sz))
        fname = f"rank{rank:02d}_score{c['score']:05.1f}_{c['candidate_id']}.png"
        hunter.save_candidate_strip(
            run_dir / "candidates" / fname,
            ct_mid=arrs["ct_mid"][sl],
            valid=arrs["papyrus"][sl],
            family_maps={k: v[sl] for k, v in arrs["f_fwd"].items()},
            consensus=arrs["cons"][sl],
            opposite_mean=arrs["opp_mean"][sl],
            panel_px=512,
        )
        c["strip_png"] = fname

    summary = {
        "run_id": run_id,
        "gpu": live_gpu,
        "finished_utc": datetime.now(UTC).isoformat(),
        "target": target,
        "herculex_unit": unit_name,
        "pieces_exported_total": len(exported),
        "pieces_screened": len(screen_scores),
        "pieces_deep_verified": deep_names,
        "stage_a_ranking": screen_scores[:20],
        "top_candidates": top_cands,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 84, flush=True)
    print(f"HUNT COMPLETE: {target['sample_id']} unit={unit_name} | {len(top_cands)} top candidates exported", flush=True)
    for rank, c in enumerate(top_cands[:10], start=1):
        print(
            f"  #{rank:02d} score={c['score']:5.1f} | {c['piece']:16s} {c['face']:9s} {c['target_area_cm2']:.0f}cm2 | "
            f"corr={c['cross_arch_corr']:.2f} | pol={c['polarity_margin_on_ink']:+.2f} | "
            f"strokes={c['stroke_components']:2d} | ink={c['ink_area_frac']*100:.1f}%",
            flush=True,
        )
    if args.zip:
        top_piece_names = {c["piece"] for c in top_cands}
        zpath = run_dir.with_name(f"{run_id}_hunt.zip")
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            zf.write(run_dir / "summary.json", f"{run_id}/summary.json")
            zf.write(run_dir / "meshes" / "inventory.json", f"{run_id}/meshes/inventory.json")
            for f in sorted((run_dir / "candidates").glob("*.png")):
                zf.write(f, f"{run_id}/candidates/{f.name}")
            for pname in sorted(top_piece_names):
                pdir = run_dir / "meshes" / "sampling" / pname
                if pdir.is_dir():
                    for f in sorted(pdir.rglob("*")):
                        if f.is_file():
                            zf.write(f, f"{run_id}/meshes/sampling/{pname}/{f.relative_to(pdir).as_posix()}")
        print(f"ZIP: {zpath} ({zpath.stat().st_size / 1e6:.2f} MB)", flush=True)
    print("=" * 84, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
