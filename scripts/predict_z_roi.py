#!/usr/bin/env python3
"""Predict 3D ink over a z-ROI (default: the whole level-0 volume) with a Stage-1 `PairedFaceStudent3D` checkpoint.

Streams the CT from a local, HTTPS or anonymous S3 OME-Zarr v2 / Zarr v3 volume (`.vcd3d.zarr` needs the
`vc-delta3d` package), runs `<= 256^3` (`<= 2.5 mm`) crops with the checkpoint's frozen inference settings, and
writes `<out-dir>/zroi_pred.zarr` (uint8 OME-Zarr aligned with level 0) and `<out-dir>/ZROI_RUN_RECEIPT.json`.

    python scripts/predict_z_roi.py \
      --volume s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
      --checkpoint /content/stage1_baseline_v1/paired_face_ema.pth \
      --z-start 5600 --z-end 6100 --out-dir /content/zroi_0139

Tiling: `--strict-single-crop` (default, stride 192: every output voxel comes from exactly one crop) or
`--cosine-overlap-blend` (stride 160, overlapping crops averaged, held in memory over the ROI).
Tiles whose whole crop is at most `--air-max-u8` (default 16; -1 turns it off) get no forward pass and stay 0.
The CT volume and the checkpoint are the only inputs: no mesh, no transform. PHerc0841 is refused unless
`--locked-final-eval-0841` is passed for the one locked final evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_zroi_stream as zs


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and len(sha) == 40 else None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", required=True, help="CT volume: local path, https:// URL or s3:// URI (array or OME-Zarr group)")
    ap.add_argument("--level", default="0", help="group level to read when --volume is a group (default 0 = L0)")
    ap.add_argument("--checkpoint", type=Path, help="Stage-1 checkpoint (paired_face_{ema,soup,raw_final}.pth)")
    ap.add_argument("--checkpoint-sha256", default=None, help="refuse a checkpoint whose SHA-256 differs")
    ap.add_argument("--out-dir", type=Path, help="new or empty directory for zroi_pred.zarr and the receipt")
    for axis in ("z", "y", "x"):
        ap.add_argument(f"--{axis}-start", type=int, default=None, help=f"ROI {axis} start (default 0)")
        ap.add_argument(f"--{axis}-end", type=int, default=None, help=f"ROI {axis} end, exclusive (default: volume edge)")
    ap.add_argument("--scroll-id", default=None, help="scroll of the volume (default: from the manifest or the path)")
    ap.add_argument("--pitch-um", type=float, default=None, help="voxel pitch; required unless the volume is a GP volume")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--strict-single-crop", dest="strict", action="store_true", default=True)
    mode.add_argument("--cosine-overlap-blend", dest="strict", action="store_false")
    ap.add_argument("--stride", type=int, default=None, help="tile stride (default 192 strict, 160 blend)")
    ap.add_argument("--air-max-u8", type=int, default=zs.DEFAULT_AIR_MAX_U8, help="skip crops with max <= this; -1 = off")
    ap.add_argument("--device", default="auto", help="cuda, cpu or auto")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast (part of the frozen config)")
    ap.add_argument("--workers", type=int, default=16, help="parallel chunk fetches")
    ap.add_argument("--cache-gib", type=float, default=2.0, help="decoded-chunk cache size")
    ap.add_argument("--out-chunk", type=int, default=128, help="output chunk edge")
    ap.add_argument("--max-blend-gib", type=float, default=8.0, help="memory cap for --cosine-overlap-blend")
    ap.add_argument("--progress-every", type=int, default=50, help="log a progress line every N tiles (0 = off)")
    ap.add_argument("--locked-final-eval-0841", action="store_true", help="allow PHerc0841 for the locked final evaluation")
    ap.add_argument("--plan-only", action="store_true", help="open the volume, print the tile plan and stop")
    return ap


def _resolve_volume(args: argparse.Namespace, firewall: fw.HoldoutFirewall, vol: Any) -> dict[str, Any]:
    gp = zs.match_gp_volume(args.volume, firewall)
    scroll_id = args.scroll_id or (gp["scroll_id"] if gp else zs.infer_scroll_id(args.volume))
    if not scroll_id:
        raise SystemExit("cannot tell which scroll this volume is: pass --scroll-id")
    parent = firewall.resolve_physical_parent(scroll_id)
    if gp and parent != gp["scroll_id"]:
        raise SystemExit(f"--scroll-id {scroll_id} (parent {parent}) disagrees with the volume's scroll {gp['scroll_id']}")
    firewall.assert_not_sealed(
        parent, context="z-ROI inference", allow_locked_final_eval_0841=bool(args.locked_final_eval_0841)
    )
    if gp:
        if list(vol.shape) != gp["shape_zyx_L0"]:
            raise SystemExit(
                f"{args.volume} level {args.level!r} has shape {list(vol.shape)}, not the L0 shape {gp['shape_zyx_L0']}"
            )
        if args.pitch_um is not None and abs(float(args.pitch_um) - gp["pitch_um"]) > 1e-6:
            raise SystemExit(f"--pitch-um {args.pitch_um} disagrees with the manifest pitch {gp['pitch_um']}")
        pitch = gp["pitch_um"]
    elif args.pitch_um is None:
        raise SystemExit("not a Grand Prize volume in the holdout manifest: pass --pitch-um")
    else:
        pitch = float(args.pitch_um)
    return {"gp": gp, "scroll_id": scroll_id, "physical_parent": parent, "pitch_um": pitch}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    firewall = fw.HoldoutFirewall()
    vol = zs.open_volume(args.volume, level=args.level, cache_bytes=int(args.cache_gib * (1 << 30)), workers=args.workers)
    try:
        ident = _resolve_volume(args, firewall, vol)
        lo, hi = zs.zroi_box_from_args(
            vol.shape,
            z_start=args.z_start,
            z_end=args.z_end,
            y_start=args.y_start,
            y_end=args.y_end,
            x_start=args.x_start,
            x_end=args.x_end,
        )
        air = None if args.air_max_u8 is not None and args.air_max_u8 < 0 else args.air_max_u8

        if args.plan_only:
            stride = args.stride or (192 if args.strict else 160)
            roi = [b - a for a, b in zip(lo, hi)]
            print(
                json.dumps(
                    {
                        "volume": vol.describe(),
                        "scroll_id": ident["scroll_id"],
                        "pitch_um": ident["pitch_um"],
                        "roi_low_zyx": list(lo),
                        "roi_high_zyx": list(hi),
                        "tiles_total": zs.estimate_tiles(roi, 256, stride),
                        "stride": stride,
                        "reserved_third": zs.reserved_third_overlap(ident["gp"], lo[0], hi[0]),
                    },
                    indent=2,
                )
            )
            return 0

        if args.checkpoint is None or args.out_dir is None:
            raise SystemExit("--checkpoint and --out-dir are required unless --plan-only")
        out_dir = Path(args.out_dir)
        if out_dir.exists() and any(out_dir.iterdir()):
            raise SystemExit(f"{out_dir} is not empty; z-ROI outputs are never overwritten")
        out_dir.mkdir(parents=True, exist_ok=True)

        import torch

        from vesuvius_lab import ink3d_stage1_trainer as st1

        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        model, meta = st1.load_stage1_paired_face_checkpoint(
            args.checkpoint, device=device, expected_sha256=args.checkpoint_sha256
        )
        ckpt_cfg = meta.get("config") or {}
        crop = int(ckpt_cfg.get("crop_size_infer", 256))
        core = int(ckpt_cfg.get("core_size_infer", 192))
        stride = int(args.stride) if args.stride else (int(ckpt_cfg.get("stride_infer", 192)) if args.strict else 160)
        soft_gate = bool(ckpt_cfg.get("soft_gate_eval", False))
        frozen, frozen_sha = zs.frozen_inference_config(
            weights_sha256=meta["sha256"],
            model_kwargs=meta["model_kwargs"],
            crop_size=crop,
            core_size=core,
            stride=stride,
            taper_vx=16,
            strict_single_crop=bool(args.strict),
            apply_narrow_writeout=True,
            soft_gate=soft_gate,
            output_key="ink",
            use_bf16=bool(args.bf16),
            air_max_u8=air,
        )
        writer = zs.OmeZarrU8Writer(
            out_dir / zs.ZROI_OUTPUT_NAME,
            vol.shape,
            chunks=(args.out_chunk,) * 3,
            attrs={
                "roi_low_zyx": list(lo),
                "roi_high_zyx": list(hi),
                "source": args.volume,
                "frozen_config_sha256": frozen_sha,
            },
        )
        stats = zs.stream_predict_zroi(
            model,
            vol,
            writer,
            roi_low=lo,
            roi_high=hi,
            pitch_um=ident["pitch_um"],
            crop_size=crop,
            core_size=core,
            stride=stride,
            taper_vx=16,
            strict_single_crop=bool(args.strict),
            apply_narrow_writeout=True,
            soft_gate=soft_gate,
            output_key="ink",
            device=device,
            use_bf16=bool(args.bf16),
            air_max_u8=air,
            max_blend_bytes=int(args.max_blend_gib * (1 << 30)),
            progress_every=int(args.progress_every),
            log=lambda line: print(line, flush=True),
        )
        repo = Path(__file__).resolve().parents[1]
        src = repo / "src" / "vesuvius_lab"
        receipt = {
            "schema": zs.ZROI_RECEIPT_SCHEMA,
            "created_utc": datetime.now(UTC).isoformat(),
            "inputs": {
                "ct_volume": vol.describe(),
                "checkpoint": str(args.checkpoint),
                "meshes": [],
                "transforms": [],
            },
            "scroll_id": ident["scroll_id"],
            "physical_parent": ident["physical_parent"],
            "gp_volume": ident["gp"],
            "reserved_third": zs.reserved_third_overlap(ident["gp"], lo[0], hi[0]),
            "pitch_um": ident["pitch_um"],
            "firewall": {
                "holdout_manifest_sha256": firewall.manifest_sha256,
                "crop_legal": f"{crop}^3 voxels x {ident['pitch_um']} um = {crop * ident['pitch_um']:.1f} um <= 2500 um",
                "sealed_check": "passed" if not args.locked_final_eval_0841 else "PHerc0841 locked final evaluation",
            },
            "weights_sha256": meta["sha256"],
            "checkpoint_variant": meta.get("variant"),
            "checkpoint_step": meta.get("step"),
            "frozen_config": frozen,
            "frozen_config_sha256": frozen_sha,
            "device": device,
            **stats,
            "volume_io": vol.stats(),
            "output": writer.describe(),
            "code": {
                "git_commit": _git_commit(repo),
                "ink3d_zroi_stream_sha256": _file_sha256(src / "ink3d_zroi_stream.py"),
                "ink3d_paired_face_sha256": _file_sha256(src / "ink3d_paired_face.py"),
                "predict_z_roi_sha256": _file_sha256(Path(__file__).resolve()),
            },
            "platform": {"python": sys.version.split()[0], "machine": platform.machine(), "torch": torch.__version__},
            "run_wall_s": round(time.time() - t0, 3),
        }
        (out_dir / zs.ZROI_RECEIPT_NAME).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(
            f"[zroi] done: {stats['tiles_inferred']} inferred + {stats['tiles_skipped_air']} air of "
            f"{stats['tiles_total']} tiles, {stats['ms_per_inferred_tile']} ms/tile, wall {stats['wall_s']} s -> {out_dir}"
        )
        return 0
    finally:
        vol.close()


if __name__ == "__main__":
    raise SystemExit(main())
