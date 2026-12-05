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
      --checkpoint weights/paired_face_ema.pth \
      --z-start 5600 --z-end 6100 --out-dir zroi_0139

Tiling: `--strict-single-crop` (default, stride 192: every output voxel comes from exactly one crop) or
`--cosine-overlap-blend` (stride 160, overlapping crops averaged, held in memory over the ROI).
Tiles whose whole crop is at most `--air-max-u8` (default 16; -1 turns it off) get no forward pass and stay 0.
The CT volume and the checkpoint are the only inputs: no mesh, no transform.

Any volume can be read; the CLI asks only for what a volume does not state about itself. Voxel pitch: a Grand
Prize volume's comes from the holdout manifest; any other volume's from the volume itself (an OME scale in length
units, else the `-<pitch>um` of its `.zarr` store name scaled by the OME scale of the level read), else from
`--pitch-um`. When the volume states a pitch, that pitch is used and `--pitch-um` is only checked against it;
anisotropic scales and a downsampled level of an OME group are refused. `--scroll-id` is optional: it only names
the scroll in the receipt. The whole tile plan (crop legality, core, stride, blend memory) is checked before
anything is written.

Submitted configuration: the checkpoint must be one of the weights listed in the WEIGHTS.json at the top of this
repository, and the run's frozen inference config (the checkpoint's own settings with `--stride`, the tiling mode,
`--bf16` and `--air-max-u8`) must hash to the `frozen_inference_config_sha256` listed with it; the receipt's
`submission_check` then says `verified`. A run that is not a submitted configuration is refused before anything is
written (an unlisted checkpoint before it is loaded), unless `--allow-unsubmitted-config` is passed; its receipt
then says so. `--weights-json` checks a run against another file instead: a run that matches it is never
`verified`, its receipt names the file, and the log warns. `--plan-only --checkpoint <weights>
--allow-unsubmitted-config` prints the hash a WEIGHTS.json entry records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_zroi_stream as zs

FAILED_NAME = "ZROI_RUN_FAILED.json"
WEIGHTS_JSON_NAME = "WEIGHTS.json"
# the lab's own checkout keeps a lab entry point beside this script; it is not part of the public release
LAB_ENTRY_POINT_NAME = "lab_predict_z_roi.py"
VERIFIED = "verified"
GIVEN_WEIGHTS_JSON_ONLY = "matches --weights-json, not the repository's WEIGHTS.json"
LISTED_ONLY = "checkpoint listed; its frozen inference config not compared yet"
NOT_SUBMITTED = "not the submitted configuration"
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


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


def default_weights_json() -> Path | None:
    """The WEIGHTS.json at the top of the repository this script is in (the public release has one), if any."""
    p = Path(__file__).resolve().parents[1] / WEIGHTS_JSON_NAME
    return p if p.is_file() else None


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def weights_json_for_run(given: Path | None) -> tuple[Path | None, bool]:
    """The WEIGHTS.json a run is checked against, and whether it is the repository's own: only that one can make a
    run `verified`. `given` (`--weights-json`) replaces it unless it is the same file."""
    repo = default_weights_json()
    if given is None:
        return repo, repo is not None
    if repo is not None and _same_file(Path(given), repo):
        return repo, True
    return Path(given), False


def read_weights_json(path: Path | None, *, repository: bool) -> dict[str, Any]:
    """WEIGHTS.json, read once: the bytes that are parsed are the bytes whose SHA-256 the receipt records."""
    manifest: dict[str, Any] = {
        "path": None if path is None else str(path),
        "repository": bool(repository),
        "sha256": None,
        "entries": None,
        "problem": None,
    }
    if path is None:
        manifest["problem"] = "there is no WEIGHTS.json to check this run against (this repository has none)"
        return manifest
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        manifest["problem"] = f"{path} cannot be read ({exc})"
        return manifest
    manifest["sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        manifest["problem"] = f"{path} cannot be read as JSON ({exc})"
        return manifest
    entries = doc.get("weights") if isinstance(doc, dict) else None
    if not isinstance(entries, list):
        manifest["problem"] = f"{path} has no 'weights' list"
    else:
        manifest["entries"] = entries
    return manifest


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
    ap.add_argument(
        "--scroll-id",
        default=None,
        help="optional: the scroll the volume comes from, recorded in the receipt (default: from the Grand Prize "
        "manifest or the path, else none)",
    )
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
    ap.add_argument(
        "--weights-json",
        type=Path,
        default=None,
        help="check the run against this file instead of the WEIGHTS.json at the top of this repository; a run that "
        "matches another file is not a verified submitted configuration, and its receipt says so",
    )
    ap.add_argument(
        "--allow-unsubmitted-config",
        action="store_true",
        help="run although the checkpoint or the frozen inference config is not a submitted one; the receipt says so",
    )
    ap.add_argument(
        "--plan-only", action="store_true", help="open the volume, check and print the tile plan (with --checkpoint: its)"
    )
    return ap


def _identify_volume(args: argparse.Namespace, firewall: fw.HoldoutFirewall, vol: Any) -> dict[str, Any]:
    """What `vol` is said to be: its scroll (as named, if at all) and its Grand Prize volume by location.

    Nothing about the scroll is required or refused: `--scroll-id` only names it. A volume kept elsewhere with a
    Grand Prize volume's level-0 shape is only noted, never taken to be that volume. A downsampled level is refused."""
    path_scrolls = zs.scroll_ids_in_path(args.volume)
    path_scroll = path_scrolls[0] if path_scrolls else None
    gp = zs.match_gp_volume(args.volume, firewall)
    if args.scroll_id:
        scroll_id, scroll_source = str(args.scroll_id), "--scroll-id"
    elif gp is not None:
        scroll_id, scroll_source = gp["scroll_id"], "Grand Prize holdout manifest (volume location)"
    elif path_scroll:
        scroll_id, scroll_source = path_scroll, "volume path"
    else:
        scroll_id, scroll_source = None, None
    named = {*path_scrolls, gp["scroll_id"] if gp else None}
    ms = getattr(vol, "multiscales", None)
    if ms is not None and ms.get("level_index") not in (0, None):
        raise SystemExit(
            f"{args.volume} level {vol.level!r} is dataset {ms['level_index']} of the group's OME multiscales, a "
            "downsampled level: this CLI predicts on the full-resolution level (the group's first dataset)"
        )
    return {
        "gp": gp,
        "gp_shape_match": [] if gp is not None else zs.match_gp_shape(vol.shape, firewall),
        "scroll_id": scroll_id,
        "scroll_id_source": scroll_source,
        "scroll_id_in_path": path_scroll,
        "other_scroll_names": sorted(s for s in named if s and s != scroll_id),
    }


def _as_gp_copy(ident: dict[str, Any], gp: dict[str, Any]) -> dict[str, Any]:
    """`ident` for a volume found by shape only that a volume check names as Grand Prize volume `gp` (a copy of it
    kept elsewhere): the run then uses that volume's manifest pitch and reports its reserved third."""
    out = {**ident, "gp": gp}
    if out["scroll_id"] is None:
        out["scroll_id"] = gp["scroll_id"]
        out["scroll_id_source"] = "Grand Prize holdout manifest (volume shape, named by the volume check)"
    elif gp["scroll_id"] != out["scroll_id"]:
        out["other_scroll_names"] = sorted({*out["other_scroll_names"], gp["scroll_id"]})
    return out


def _resolve_pitch(args: argparse.Namespace, vol: Any, gp: dict[str, Any] | None) -> dict[str, Any]:
    """The voxel pitch of `vol`: a Grand Prize volume's from the holdout manifest, else what the volume states, else
    `--pitch-um`. Refused are a pitch that contradicts what the volume or the manifest states, and a Grand Prize
    volume whose array has another shape."""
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
    return {"pitch_um": pitch, "pitch_source": source, "volume_stated_pitch": stated}


def check_submitted_config(
    manifest: dict[str, Any], *, weights_sha256: str, frozen_config_sha256: str | None, allow: bool
) -> dict[str, Any]:
    """Whether this run is a submitted configuration, and what was compared.

    `manifest` is a WEIGHTS.json as `read_weights_json` read it. The run matches it when its checkpoint is listed
    there and its frozen inference config hashes to a `frozen_inference_config_sha256` listed with that checkpoint.
    Only a match with the repository's own WEIGHTS.json is `verified`. `frozen_config_sha256=None` checks the
    listing only, before the checkpoint loads; its status then says so. A run that does not match is refused
    (`SystemExit`) unless `allow`; the returned record then says what differs."""
    where = manifest["path"]
    problem: str | None = manifest["problem"]
    names: list[str] = []
    listed: list[str] = []
    if problem is None:
        mine = [
            e
            for e in manifest["entries"]
            if isinstance(e, dict) and str(e.get("sha256", "")).strip().lower() == weights_sha256.lower()
        ]
        names = [str(e.get("name")) for e in mine]
        listed = [
            h
            for h in (str(e.get("frozen_inference_config_sha256", "")).strip().lower() for e in mine)
            if _SHA256_HEX.fullmatch(h)
        ]
        if not mine:
            problem = f"checkpoint SHA-256 {weights_sha256} is not one of the weights listed in {where}"
        elif not listed:
            problem = f"{where} lists this checkpoint without a frozen_inference_config_sha256"
        elif frozen_config_sha256 is not None and frozen_config_sha256 not in listed:
            problem = (
                f"this run's frozen inference config hashes to {frozen_config_sha256}, not to the "
                f"{' or '.join(listed)} listed for this checkpoint in {where}: the checkpoint's settings, "
                "--stride, the tiling mode, --bf16 or --air-max-u8 differ from the submitted run"
            )
    if problem is not None:
        status = NOT_SUBMITTED
    elif frozen_config_sha256 is None:
        status = LISTED_ONLY
    else:
        status = VERIFIED if manifest["repository"] else GIVEN_WEIGHTS_JSON_ONLY
    record = {
        "status": status,
        "checked_against": "the repository's WEIGHTS.json" if manifest["repository"] else "--weights-json",
        "weights_json": where,
        "weights_json_sha256": manifest["sha256"],
        "weights_sha256": weights_sha256,
        "listed_as": names,
        "submitted_frozen_config_sha256": listed,
        "run_frozen_config_sha256": frozen_config_sha256,
        "problem": problem,
        "run_anyway_flag": bool(allow) and problem is not None,
    }
    if problem is not None and not allow:
        raise SystemExit(
            f"{problem}. Nothing was written: --allow-unsubmitted-config runs a configuration that is not the "
            "submitted one, and its receipt says so"
        )
    return record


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


def main(argv: list[str] | None = None, *, volume_check: Callable[..., dict[str, Any] | None] | None = None) -> int:
    """Run the CLI on `argv`.

    `volume_check`, when given, is called with keyword arguments `args`, `vol`, `ident` (what `_identify_volume`
    found), `roi` (`(low, high)`) and `firewall` after the volume is opened and before its pitch is resolved, the
    checkpoint loads or anything is written. It may refuse the run by raising; what it returns is recorded as the
    receipt's `volume_policy`. When it names a Grand Prize volume (`gp_volume`) for a volume found by shape only, the
    run treats the volume as that one: its manifest pitch and its reserved third. The command line passes none.

    In a checkout with the lab's entry point beside this script (the lab's own; the release has none), a run is
    refused, imported or not, unless its `volume_check` is given and returns the lab policy's record (naming that
    entry point), so that the lab's holdout policy covers every run there."""
    args = build_parser().parse_args(argv)
    lab = lab_entry_point()
    use_lab = f"in this checkout, run {lab}: it applies the lab's holdout policy and then runs this CLI"
    if lab is not None and volume_check is None:
        raise SystemExit(use_lab)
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
    manifest_path, is_repository = weights_json_for_run(args.weights_json)
    manifest = read_weights_json(manifest_path, repository=is_repository)
    firewall = fw.HoldoutFirewall()
    vol = zs.open_volume(args.volume, level=args.level, cache_bytes=int(args.cache_gib * (1 << 30)), workers=args.workers)
    try:
        ident = _identify_volume(args, firewall, vol)
        lo, hi = zs.zroi_box_from_args(
            vol.shape,
            z_start=args.z_start,
            z_end=args.z_end,
            y_start=args.y_start,
            y_end=args.y_end,
            x_start=args.x_start,
            x_end=args.x_end,
        )
        policy = None
        if volume_check is not None:
            policy = volume_check(args=args, vol=vol, ident=ident, roi=(lo, hi), firewall=firewall)
            if lab is not None and not (
                isinstance(policy, dict) and Path(str(policy.get("entry_point", ""))).name == LAB_ENTRY_POINT_NAME
            ):
                raise SystemExit(f"the volume check did not return the lab policy's record; {use_lab}")
            named_gp = (policy or {}).get("gp_volume")
            if ident["gp"] is None and named_gp is not None:
                ident = _as_gp_copy(ident, named_gp)
        ident.update(_resolve_pitch(args, vol, ident["gp"]))
        air = None if args.air_max_u8 is not None and args.air_max_u8 < 0 else args.air_max_u8

        model = meta = torch = None
        device = "cpu"
        ckpt_cfg: dict[str, Any] = {}
        if args.checkpoint is not None:
            # An unlisted checkpoint is refused before it loads, and the loader must then read the very file that
            # was checked (same SHA-256); the frozen config hash is compared once it is loaded.
            expected_sha = args.checkpoint_sha256
            if not args.allow_unsubmitted_config:
                try:
                    listed_sha = fw.sha256_file(Path(args.checkpoint))
                except OSError as exc:
                    raise SystemExit(f"cannot read the checkpoint {args.checkpoint} to check it ({exc})") from exc
                check_submitted_config(manifest, weights_sha256=listed_sha, frozen_config_sha256=None, allow=False)
                expected_sha = expected_sha or listed_sha
            import torch

            from vesuvius_lab import ink3d_stage1_trainer as st1

            if not args.plan_only:
                device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
            model, meta = st1.load_stage1_paired_face_checkpoint(
                args.checkpoint, device=device, expected_sha256=expected_sha
            )
            ckpt_cfg = meta.get("config") or {}
        crop = int(ckpt_cfg.get("crop_size_infer", 256))
        core = int(ckpt_cfg.get("core_size_infer", 192))
        stride = int(args.stride) if args.stride else (int(ckpt_cfg.get("stride_infer", 192)) if args.strict else 160)
        soft_gate = bool(ckpt_cfg.get("soft_gate_eval", False))

        # The frozen inference config (the checkpoint and every setting that changes the output) and whether it is a
        # submitted one: checked before the plan and before anything is written.
        frozen: dict[str, Any] | None = None
        frozen_sha: str | None = None
        submission: dict[str, Any] | None = None
        if meta is not None:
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
            submission = check_submitted_config(
                manifest,
                weights_sha256=str(meta["sha256"]),
                frozen_config_sha256=frozen_sha,
                allow=bool(args.allow_unsubmitted_config),
            )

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
                        "scroll_id_source": ident["scroll_id_source"],
                        "scroll_id_in_path": ident["scroll_id_in_path"],
                        "other_scroll_names": ident["other_scroll_names"],
                        "gp_volume": ident["gp"],
                        "gp_volume_shape_match": ident["gp_shape_match"],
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
                        "frozen_config_sha256": frozen_sha,
                        "submission_check": submission,
                        "volume_policy": policy,
                    },
                    indent=2,
                )
            )
            return 0

        assert model is not None and meta is not None and torch is not None and out_dir is not None
        assert frozen is not None and frozen_sha is not None and submission is not None
        if submission["status"] == NOT_SUBMITTED:
            print(f"[zroi] WARNING: {NOT_SUBMITTED}: {submission['problem']}", file=sys.stderr, flush=True)
        elif submission["status"] != VERIFIED:
            print(
                f"[zroi] WARNING: not a verified submitted configuration: the run {submission['status']} "
                f"({submission['weights_json']})",
                file=sys.stderr,
                flush=True,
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
                "scroll_id_source": ident["scroll_id_source"],
                "scroll_id_in_path": ident["scroll_id_in_path"],
                "other_scroll_names": ident["other_scroll_names"],
                "gp_volume": ident["gp"],
                "gp_volume_shape_match": ident["gp_shape_match"],
                "reserved_third": zs.reserved_third_overlap(ident["gp"], lo[0], hi[0]),
                "pitch_um": ident["pitch_um"],
                "pitch_source": ident["pitch_source"],
                "volume_stated_pitch": ident["volume_stated_pitch"],
                "firewall": {
                    "holdout_manifest_sha256": firewall.manifest_sha256,
                    "crop_legal": f"{crop}^3 voxels x {ident['pitch_um']} um = {crop * ident['pitch_um']:.1f} um <= 2500 um",
                },
                "volume_policy": policy,
                "weights_sha256": meta["sha256"],
                "checkpoint_variant": meta.get("variant"),
                "checkpoint_step": meta.get("step"),
                "frozen_config": frozen,
                "frozen_config_sha256": frozen_sha,
                "submission_check": submission,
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


def lab_entry_point() -> Path | None:
    """The lab entry point beside this script in the lab's own checkout, if there is one (the release has none)."""
    p = Path(__file__).resolve().with_name(LAB_ENTRY_POINT_NAME)
    return p if p.is_file() else None


if __name__ == "__main__":
    raise SystemExit(main())
