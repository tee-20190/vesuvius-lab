#!/usr/bin/env python3
"""Predict 3D ink over a z-ROI (default: the whole level-0 volume) with a Stage-1 `PairedFaceStudent3D` checkpoint.

Streams the CT from a local, HTTPS or anonymous S3 OME-Zarr v2 / Zarr v3 volume (`.vcd3d.zarr` needs the
`vc-delta3d` package), runs `<= 256^3` (`<= 2.5 mm`) crops with the checkpoint's frozen inference settings, and
writes `<out-dir>/zroi_pred.zarr` (uint8 OME-Zarr voxel-aligned with the full-resolution CT array read, with its
OME axes and transforms) and `<out-dir>/ZROI_RUN_RECEIPT.json`. Both are written in a staging directory next to
`<out-dir>` and moved into place only after the receipt is written; a failed run leaves `<out-dir>` untouched and
keeps its partial output, with `ZROI_RUN_FAILED.json`, in `.<out-dir name>.failed-<time>-<pid>` beside it.

    python scripts/predict_z_roi.py \
      --volume s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
      --checkpoint /content/stage1_baseline_v1/paired_face_ema.pth \
      --z-start 5600 --z-end 6100 --out-dir /content/zroi_0139

Tiling: `--strict-single-crop` (default, stride 192: every output voxel comes from exactly one crop) or
`--cosine-overlap-blend` (stride 160, overlapping crops averaged, held in memory over the ROI).
Tiles whose whole crop is at most `--air-max-u8` (default 16; -1 turns it off) get no forward pass and stay 0.
The CT volume and the checkpoint are the only inputs: no mesh, no transform. PHerc0841 is refused unless
`--locked-final-eval-0841` is passed for the one locked final evaluation.

Voxel pitch: a Grand Prize volume's comes from the holdout manifest; any other volume's from the volume itself
(an OME scale in length units, else the `-<pitch>um` of its `.zarr` store name scaled by the OME scale of the level
read), else from `--pitch-um`. When the volume states a pitch, that pitch is used and `--pitch-um` is only checked
against it; anisotropic scales and a downsampled level of an OME group are refused. The whole tile plan (crop
legality, core, stride, blend memory) is checked before anything is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_zroi_stream as zs

FAILED_NAME = "ZROI_RUN_FAILED.json"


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
    ap.add_argument(
        "--level", default=None, help="group level to read when --volume is a group (default: its first OME dataset, else 0)"
    )
    ap.add_argument("--checkpoint", type=Path, help="Stage-1 checkpoint (paired_face_{ema,soup,raw_final}.pth)")
    ap.add_argument("--checkpoint-sha256", default=None, help="refuse a checkpoint whose SHA-256 differs")
    ap.add_argument("--out-dir", type=Path, help="new or empty directory for zroi_pred.zarr and the receipt")
    for axis in ("z", "y", "x"):
        ap.add_argument(f"--{axis}-start", type=int, default=None, help=f"ROI {axis} start (default 0)")
        ap.add_argument(f"--{axis}-end", type=int, default=None, help=f"ROI {axis} end, exclusive (default: volume edge)")
    ap.add_argument("--scroll-id", default=None, help="scroll of the volume (default: from the manifest or the path)")
    ap.add_argument(
        "--pitch-um",
        type=float,
        default=None,
        help="voxel pitch in um: required when the volume states none, else only checked against what it states",
    )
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
    ap.add_argument(
        "--plan-only", action="store_true", help="open the volume, check and print the tile plan (with --checkpoint: its)"
    )
    return ap


def _resolve_volume(args: argparse.Namespace, firewall: fw.HoldoutFirewall, vol: Any) -> dict[str, Any]:
    """Scroll, Grand Prize volume and voxel pitch of `vol`, cross-checked; refuses conflicts and sealed scrolls."""
    locked = bool(args.locked_final_eval_0841)
    path_scroll = zs.infer_scroll_id(args.volume)
    gp = zs.match_gp_volume(args.volume, firewall)
    # a copy of a Grand Prize volume kept elsewhere is still that volume: its level-0 shape gives it away
    same = [] if gp is not None else zs.match_gp_shape(vol.shape, firewall)
    # every scroll this volume is said to be, or looks like, is checked against the sealed list first
    named = {args.scroll_id, path_scroll, gp["scroll_id"] if gp else None, *(g["scroll_id"] for g in same)}
    for sid in sorted(s for s in named if s):
        firewall.assert_not_sealed(sid, context="z-ROI inference", allow_locked_final_eval_0841=locked)
    if args.scroll_id and path_scroll:
        a = firewall.resolve_physical_parent(args.scroll_id)
        b = firewall.resolve_physical_parent(path_scroll)
        if a != b:
            raise SystemExit(f"--scroll-id {args.scroll_id} (parent {a}) disagrees with {path_scroll} in the path (parent {b})")
    claimed = args.scroll_id or path_scroll
    if gp is None and same:
        if claimed:
            mine = [
                g
                for g in same
                if firewall.resolve_physical_parent(claimed) == firewall.resolve_physical_parent(g["scroll_id"])
            ]
        else:
            mine = same if len(same) == 1 else []
        if not mine:
            names = ", ".join(f"{g['scroll_id']} {g['listed_volume_id']}" for g in same)
            raise SystemExit(
                f"{args.volume} has the level-0 shape {list(vol.shape)} of Grand Prize volume {names}: a copy of a Grand "
                "Prize volume runs only as that volume (pass its --scroll-id)"
            )
        gp = mine[0]
    scroll_id = args.scroll_id or (gp["scroll_id"] if gp else path_scroll)
    if not scroll_id:
        raise SystemExit("cannot tell which scroll this volume is: pass --scroll-id")
    parent = firewall.resolve_physical_parent(scroll_id)
    if gp and parent != firewall.resolve_physical_parent(gp["scroll_id"]):
        raise SystemExit(f"--scroll-id {scroll_id} (parent {parent}) disagrees with the volume's scroll {gp['scroll_id']}")
    firewall.assert_not_sealed(parent, context="z-ROI inference", allow_locked_final_eval_0841=locked)
    ms = getattr(vol, "multiscales", None)
    if ms is not None and ms.get("level_index") not in (0, None):
        raise SystemExit(
            f"{args.volume} level {vol.level!r} is dataset {ms['level_index']} of the group's OME multiscales, a "
            "downsampled level: this CLI predicts on the full-resolution level (the group's first dataset)"
        )
    try:
        stated = zs.volume_pitch_from_metadata(vol)
    except zs.VolumeFormatError as exc:
        raise SystemExit(f"the volume's voxel scale cannot be used: {exc}") from exc
    if args.pitch_um is not None and not (math.isfinite(float(args.pitch_um)) and float(args.pitch_um) > 0):
        raise SystemExit(f"--pitch-um {args.pitch_um!r} is not a positive finite number")
    if gp:
        if list(vol.shape) != gp["shape_zyx_L0"]:
            raise SystemExit(
                f"{args.volume} level {vol.level!r} has shape {list(vol.shape)}, not the L0 shape {gp['shape_zyx_L0']}"
            )
        pitch, source = float(gp["pitch_um"]), "Grand Prize holdout manifest"
        if args.pitch_um is not None and abs(float(args.pitch_um) - pitch) > 1e-6:
            raise SystemExit(f"--pitch-um {args.pitch_um} disagrees with the manifest pitch {pitch}")
    elif stated is not None:
        # what the volume states is used for the crop legality check; --pitch-um only has to agree with it
        pitch, source = float(stated["pitch_um"]), str(stated["source"])
        if args.pitch_um is not None and not math.isclose(float(args.pitch_um), pitch, rel_tol=1e-3):
            raise SystemExit(f"--pitch-um {args.pitch_um} disagrees with the {pitch} um the volume states ({source})")
    elif args.pitch_um is not None:
        pitch, source = float(args.pitch_um), "--pitch-um"
    else:
        raise SystemExit(
            "the volume does not state its voxel pitch (no OME scale in length units, no '-<pitch>um' in its .zarr "
            "store name, or a level whose scale is unknown): pass --pitch-um"
        )
    if not (math.isfinite(pitch) and pitch > 0):
        raise SystemExit(f"voxel pitch {pitch!r} um is not a positive finite number")
    if stated is not None and not math.isclose(float(stated["pitch_um"]), pitch, rel_tol=1e-3):
        raise SystemExit(
            f"voxel pitch {pitch} um ({source}) disagrees with the {stated['pitch_um']} um the volume states "
            f"({stated['source']})"
        )
    return {
        "gp": gp,
        "scroll_id": scroll_id,
        "physical_parent": parent,
        "pitch_um": pitch,
        "pitch_source": source,
        "volume_stated_pitch": stated,
    }


def _keep_failed_run(staging: Path, out_dir: Path, stamp: str, exc: BaseException) -> None:
    """Keep a failed run's partial output beside `out_dir` (nothing is deleted), with what went wrong."""
    failed = out_dir.parent / f".{out_dir.name}.failed-{stamp}"
    note = {
        "failed_utc": datetime.now(UTC).isoformat(),
        "error": f"{type(exc).__name__}: {exc}",
        "out_dir": str(out_dir),
        "out_dir_untouched": True,
        "partial_output": zs.ZROI_OUTPUT_NAME,
    }
    try:
        (staging / FAILED_NAME).write_text(json.dumps(note, indent=2), encoding="utf-8")
        staging.rename(failed)
        print(f"[zroi] run failed: {out_dir} is untouched; partial output kept in {failed}", file=sys.stderr, flush=True)
    except OSError as err:
        print(f"[zroi] run failed: partial output left in {staging} ({err})", file=sys.stderr, flush=True)


def _publish(staging: Path, out_dir: Path) -> None:
    """Move a finished run (prediction and receipt together) into `out_dir` with one rename."""
    if out_dir.exists():
        if not out_dir.is_dir() or any(out_dir.iterdir()):
            raise SystemExit(f"{out_dir} was filled during the run; the finished output stays in {staging}")
        out_dir.rmdir()  # the empty directory given as --out-dir is replaced by the finished one
    try:
        staging.rename(out_dir)
    except OSError as exc:
        raise SystemExit(f"could not move the finished output from {staging} to {out_dir}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    if not args.plan_only and (args.checkpoint is None or args.out_dir is None):
        raise SystemExit("--checkpoint and --out-dir are required unless --plan-only")
    out_dir = None if args.out_dir is None else Path(args.out_dir)
    if (
        not args.plan_only
        and out_dir is not None
        and out_dir.exists()
        and (not out_dir.is_dir() or any(out_dir.iterdir()))
    ):
        raise SystemExit(f"{out_dir} is not empty; z-ROI outputs are never overwritten")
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

        model = meta = torch = None
        device = "cpu"
        ckpt_cfg: dict[str, Any] = {}
        if args.checkpoint is not None:
            import torch

            from vesuvius_lab import ink3d_stage1_trainer as st1

            if not args.plan_only:
                device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
            model, meta = st1.load_stage1_paired_face_checkpoint(
                args.checkpoint, device=device, expected_sha256=args.checkpoint_sha256
            )
            ckpt_cfg = meta.get("config") or {}
        crop = int(ckpt_cfg.get("crop_size_infer", 256))
        core = int(ckpt_cfg.get("core_size_infer", 192))
        stride = int(args.stride) if args.stride else (int(ckpt_cfg.get("stride_infer", 192)) if args.strict else 160)
        soft_gate = bool(ckpt_cfg.get("soft_gate_eval", False))

        # The whole plan is checked before anything is written: crop legality (<= 256 vx and <= 2.5 mm at this
        # pitch), core and stride, the strict partition, and the blend memory.
        try:
            plan = zs.plan_zroi(
                [b - a for a, b in zip(lo, hi)],
                crop_size=crop,
                core_size=core,
                stride=stride,
                taper_vx=16,
                strict_single_crop=bool(args.strict),
                pitch_um=ident["pitch_um"],
            )
        except fw.HoldoutViolationError:
            raise  # the prize crop limit and other firewall refusals keep their own type
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"tile plan refused: {exc}") from exc
        blend_bytes = None if args.strict else math.prod(plan["work"]) * 8
        if blend_bytes is not None and blend_bytes > int(args.max_blend_gib * (1 << 30)):
            raise SystemExit(
                f"overlap blending would hold {blend_bytes / 2**30:.1f} GiB > --max-blend-gib {args.max_blend_gib}: "
                "use strict single-crop tiling or a smaller ROI"
            )

        if args.plan_only:
            print(
                json.dumps(
                    {
                        "volume": vol.describe(),
                        "scroll_id": ident["scroll_id"],
                        "pitch_um": ident["pitch_um"],
                        "pitch_source": ident["pitch_source"],
                        "roi_low_zyx": list(lo),
                        "roi_high_zyx": list(hi),
                        "tiling_from": "checkpoint frozen config" if meta is not None else "defaults (no --checkpoint)",
                        "crop_size": crop,
                        "core_size": core,
                        "stride": stride,
                        "tiling": "strict_single_crop" if args.strict else "cosine_overlap_blend",
                        "tile_grid_zyx": [len(v) for v in plan["starts"]],
                        "tiles_total": plan["tiles_total"],
                        "max_crops_per_voxel": plan["max_crops_per_voxel"],
                        "blend_bytes": blend_bytes,
                        "reserved_third": zs.reserved_third_overlap(ident["gp"], lo[0], hi[0]),
                    },
                    indent=2,
                )
            )
            return 0

        assert model is not None and meta is not None and torch is not None and out_dir is not None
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
        # everything is written in a staging directory beside out_dir and moved into place once the receipt is
        # written: out_dir never holds a partial run, and a failed run keeps its output under a .failed name
        stamp = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
        staging = out_dir.parent / f".{out_dir.name}.staging-{stamp}"
        staging.mkdir(parents=True)
        try:
            writer = zs.OmeZarrU8Writer(
                staging / zs.ZROI_OUTPUT_NAME,
                vol.shape,
                chunks=(args.out_chunk,) * 3,
                attrs={
                    "roi_low_zyx": list(lo),
                    "roi_high_zyx": list(hi),
                    "source": args.volume,
                    "frozen_config_sha256": frozen_sha,
                },
                pitch_um=ident["pitch_um"],
                source_multiscales=getattr(vol, "multiscales", None),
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
                "pitch_source": ident["pitch_source"],
                "volume_stated_pitch": ident["volume_stated_pitch"],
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
                "output": {**writer.describe(), "path": str(out_dir / zs.ZROI_OUTPUT_NAME)},
                "output_alignment": (
                    f"voxel [z, y, x] of {zs.ZROI_OUTPUT_NAME}/0 is voxel [z, y, x] of {args.volume}"
                    + (f" (level {vol.level})" if getattr(vol, "level", None) else "")
                ),
                "publication": "written in a staging directory beside out_dir, then moved into place after this receipt",
                "code": {
                    "git_commit": _git_commit(repo),
                    "ink3d_zroi_stream_sha256": _file_sha256(src / "ink3d_zroi_stream.py"),
                    "ink3d_paired_face_sha256": _file_sha256(src / "ink3d_paired_face.py"),
                    "predict_z_roi_sha256": _file_sha256(Path(__file__).resolve()),
                },
                "platform": {"python": sys.version.split()[0], "machine": platform.machine(), "torch": torch.__version__},
                "run_wall_s": round(time.time() - t0, 3),
            }
            (staging / zs.ZROI_RECEIPT_NAME).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        except BaseException as exc:
            _keep_failed_run(staging, out_dir, stamp, exc)
            raise
        _publish(staging, out_dir)
        print(
            f"[zroi] done: {stats['tiles_inferred']} inferred + {stats['tiles_skipped_air']} air of "
            f"{stats['tiles_total']} tiles, {stats['ms_per_inferred_tile']} ms/tile, wall {stats['wall_s']} s -> {out_dir}"
        )
        return 0
    finally:
        vol.close()


if __name__ == "__main__":
    raise SystemExit(main())
