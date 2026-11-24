"""Known-writing sampling study on PHerc0139 w040 (EXPLORATORY; no HerculeX needed).

The Stage 1 run of 2026-11-23 read 61% of the labelled ink through eight fitted HerculeX pieces,
against 89% on the published mesh over the same pixels. This study asks how much of that gap is
the depth at which the 17-layer model window sits on a fitted piece. It reads the same eight
pieces (archived, checked against the hashes in the study file) with the window placed four ways
(``vesuvius_lab.sampling_study``): once per piece as Stage 1 did, swept in whole voxels, per
column as HerculeX's own sampling finds the face, and at the published mesh's own depth.

Every placement is mapped onto the w040 crop by the Stage 1 registration and scored against the
labels on the pixels all placements cover, beside the published-mesh render on those pixels.

    # Colab, CUDA: the whole study
    python scripts/colab_w040_sampling_study.py --pieces-zip step1-w040-live_report.zip

    # Workstation, CPU: where each placement puts the window, with no model at all
    python scripts/colab_w040_sampling_study.py --geometry-only \
        --pieces-dir D:/vesuvius_data/outputs/step1-w040-live/step1-w040-live \
        --reference-cache D:/vesuvius_data/cache/stage1_reference

``--dry-run`` prints the plan without torch, S3 or a GPU. Development scroll: nothing here is a
frozen gate, and nothing here reads an unread or held-out scroll.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from scipy import ndimage

try:
    import colab_blackwell_baseline as baseline
    import colab_stage1_herculex as s1
    import colab_w040_verify as w040

    from vesuvius_lab import benchmark, metrics, sampling_study, stage1, storage, tifxyz
    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import registration as reg
    from vesuvius_lab.sampling_study import PER_COLUMN, PER_PIECE, PUBLISHED
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_w040_sampling_study.py` from the repository root after "
        f"`pip install --no-deps -e .`\n({exc})"
    ) from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = Path("configs/studies/w040_sampling_study/study.json")
NAMED = (PER_PIECE, PER_COLUMN, PUBLISHED)
DIRECTIONS = ("forward", "reverse")
OFFSET = "offset_from_published"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--pieces-zip", type=Path, default=None, help="report ZIP of step1-w040-live")
    source.add_argument("--pieces-dir", type=Path, default=None, help="its unpacked run folder")
    p.add_argument("--geometry-only", action="store_true", help="window depths only: CPU, no model, no torch")
    p.add_argument(
        "--reference-cache", type=Path, default=None,
        help="with --geometry-only: the workstation cache that scripts/stage1_reference_probe.py fills",
    )
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument("--ct-cache-chunks", type=int, default=1024)
    p.add_argument(
        "--sampling-device", choices=("cpu", "cuda"), default="cpu",
        help="where this study samples its own CT stacks; cpu repeats the 2026-11-23 sampling exactly, "
        "cuda is about ten times faster and agrees to a grey level (scripts/colab_gpu_parity_check.py)",
    )
    p.add_argument("--out-dir", type=Path, default=None, help="default: /content/outputs, or the data root's outputs with --geometry-only")
    p.add_argument("--run-id", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-free-gb", type=float, default=40.0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def load_study(path: Path) -> dict[str, Any]:
    study = benchmark.load_json_strict(path if path.is_absolute() else REPO_ROOT / path)
    shifts = study["sweep_shifts_vox"]
    if 0 not in shifts or any(not float(s).is_integer() for s in shifts) or sorted(shifts) != shifts:
        raise SystemExit("sweep_shifts_vox must be ascending whole voxels and include 0")
    if not set(study["models"]["sweep"]) <= set(study["models"]["named_placements"]):
        raise SystemExit("every sweep model must also run the named placements")
    return study


def placement_names(study: dict[str, Any]) -> list[str]:
    """Every placement once: the sweep in order (0 is ``per_piece_face``), then the two per-pixel ones."""
    return [sampling_study.shift_name(s) for s in study["sweep_shifts_vox"]] + [PER_COLUMN, PUBLISHED]


def models_for(name: str, study: dict[str, Any]) -> list[str]:
    return study["models"]["named_placements" if name in NAMED else "sweep"]


def unpack_pieces(archive: Path, study: dict[str, Any], target: Path) -> Path:
    """Unpack only the listed pieces' mesh files from the archived report ZIP."""
    digest = storage.sha256_file(archive)
    pinned = study["pieces_source"]["report_zip_sha256"]
    if digest != pinned:
        raise SystemExit(f"{archive} is {digest}, the study file pins {pinned}")
    wanted = set(study["pieces"])
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.is_dir() or len(parts) != 5 or parts[1] != "meshes" or parts[3] not in wanted:
                continue
            if parts[2] not in ("fitted", "sampling"):
                continue
            out = target.joinpath(*parts[1:])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(bundle.read(member))
    return target


def archived_pieces(study: dict[str, Any], source: Path) -> list[dict[str, Any]]:
    """The study's pieces as the export entries ``colab_stage1_herculex.load_pieces`` reloads and verifies."""
    entries = []
    for name, pins in sorted(study["pieces"].items()):
        fitted, sampling = source / "meshes" / "fitted" / name, source / "meshes" / "sampling" / name
        if not (fitted.is_dir() and sampling.is_dir()):
            raise SystemExit(f"archived piece {name} is missing under {source}")
        entries.append(
            {
                "piece": name,
                "fitted_folder": str(fitted),
                "fitted_sha256": pins["fitted_sha256"],
                "sampling_folder": str(sampling),
                "sampling_sha256": pins["sampling_sha256"],
                "cells": pins["cells"],
            }
        )
    return entries


def open_cached_reference(manifest: dict[str, Any], cache: Path, ct_chunks: int) -> dict[str, Any]:
    """The reference inputs from the workstation cache, each against the pin ``open_reference`` checks.

    The cache is the one ``scripts/stage1_reference_probe.py`` fills: the published mesh, the
    decoded label arrays, and disk caches for the CT and the published stack (missing chunks are
    fetched from S3 and added). Needs no ``zarr>=3``.
    """
    ref, ct_spec = manifest["reference"], manifest["ct"]
    mesh = tifxyz.load_verified(cache / "w040_mesh", ref["mesh"]["sha256"])
    if list(mesh.mesh.grid_shape) != ref["mesh"]["grid_shape"] or mesh.mesh.stride != ref["mesh"]["stride"]:
        raise SystemExit(f"cached reference mesh is {mesh.mesh.grid_shape} at stride {mesh.mesh.stride}, not as declared")
    labels, verified = {}, {}
    canvas = tuple(ref["labels"]["shape"])
    for name in ("inklabels", "supervision"):
        array = np.load(cache / f"w040_{name}_L0.npy", allow_pickle=False)
        digest = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
        if array.shape != canvas or array.dtype != np.uint8 or digest != ref["labels"][name]["decoded_uint8_sha256"]:
            raise SystemExit(f"cached {name}: {array.dtype}{array.shape} {digest} does not match the pin")
        labels[name] = array > 0
        verified[name] = {"decoded_uint8_sha256": digest, "nonzero_px": int(labels[name].sum())}
    crop = ref["crop"]
    window = (slice(*crop["rows"]), slice(*crop["cols"]))
    counted = {
        "supervised_px": int(labels["supervision"][window].sum()),
        "supervised_ink_px": int((labels["inklabels"] & labels["supervision"])[window].sum()),
    }
    if counted != {key: crop[key] for key in counted}:
        raise SystemExit(f"crop label counts {counted} differ from the declared {crop}")
    stack_pin, level = ref["surface_stack"], ct_spec["level_0"]
    stack = cs.open_s3_volume(
        stack_pin["uri"], s1.S3_OPTIONS, cache_dir=cache / "stack_L0", max_cached_chunks=512,
        expected=cs.ArraySpec(tuple(stack_pin["shape_zyx"]), tuple(stack_pin["chunks"])),
    )
    ct = cs.open_s3_volume(
        f"{ct_spec['uri']}/0", s1.S3_OPTIONS, cache_dir=cache / "ct_L0", max_cached_chunks=ct_chunks,
        expected=cs.ArraySpec(tuple(level["shape_zyx"]), tuple(level["chunks"])),
        expected_zarray_sha256=level["zarray_sha256"],
    )
    return {
        "mesh": mesh, "ink": labels["inklabels"], "supervised": labels["supervision"], "stack": stack, "ct": ct,
        "verified": {"mesh_sha256": mesh.file_sha256, "labels": verified, "crop_counts": counted, "from_cache": str(cache)},
    }


def crop_labels(ref: dict[str, Any], manifest: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Supervision, supervised ink and distance to any labelled ink on the scoring crop (as Step 1 scored)."""
    crop, canvas = manifest["reference"]["crop"], tuple(manifest["reference"]["labels"]["shape"])
    (r0, r1), (c0, c1) = crop["rows"], crop["cols"]
    window = (slice(r0, r1), slice(c0, c1))
    supervised = ref["supervised"][window]
    pad = 128
    top, left = max(0, r0 - pad), max(0, c0 - pad)
    context = ref["ink"][top : min(canvas[0], r1 + pad), left : min(canvas[1], c1 + pad)]
    distance = ndimage.distance_transform_edt(~context)[r0 - top : r1 - top, c0 - left : c1 - left]
    return supervised, ref["ink"][window] & supervised, distance


def piece_surface(piece: dict[str, Any], mapping: reg.WindowMapping, slot: int, manifest: dict[str, Any]) -> dict[str, Any]:
    """The whole saved block of a piece as Stage 1 renders it: oriented surface, face support, centre."""
    mesh = piece["sampling"].mesh
    rows, cols = s1.candidate_region(piece, mapping, slot)
    settings = manifest["sampling"]["candidate"]
    patch = tifxyz.pixel_surface(
        mesh, rows, cols, normal_convention=settings["normal_convention"], pixel_convention=settings["pixel_convention"]
    )
    y, x = np.ogrid[rows[0] : rows[1], cols[0] : cols[1]]
    return {
        "mesh": mesh,
        "rows": rows,
        "cols": cols,
        "origin": (int(rows[0]), int(cols[0])),
        "points": patch.points,
        "normals": patch.normals * np.float32(piece["calibration"]["orientation"]["applied_sign"]),
        "valid": patch.valid,
        "face_ok": piece["face_support"].at(*np.broadcast_arrays(y / mesh.stride, x / mesh.stride)),
        "centre": float(piece["calibration"]["depth_alignment"]["window_center_vox"]),
    }


def sweep_windows(
    surface: dict[str, Any], ct, manifest: dict[str, Any], study: dict[str, Any], device: str = "cpu"
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """The per-piece window at every whole-voxel shift, cut from one stack sampled once.

    At shift 0 the layers are the ones ``render_candidate`` samples, sample for sample.
    """
    sampling = manifest["sampling"]
    depth = sampling["model_depth"]
    shifts = [float(s) for s in study["sweep_shifts_vox"]]
    offsets, starts = stage1.stack_offsets(surface["centre"], depth, shifts)
    stack, measured = cs.sample_layers(
        ct, surface["points"], surface["normals"], surface["valid"], offsets,
        tile=sampling["render_tile_px"], with_support=True, device=device,
    )
    for shift, start in zip(shifts, starts, strict=True):
        valid = surface["valid"] & measured[start : start + depth].all(axis=0) & surface["face_ok"]
        window = stack[start : start + depth].copy()
        window[:, ~valid] = 0
        yield sampling_study.shift_name(shift), window, valid


def per_pixel_centres(
    surface: dict[str, Any], ref: dict[str, Any], ref_index: reg.ProjectionGrid, manifest: dict[str, Any], study: dict[str, Any],
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Window centre per pixel, in voxels along the oriented normal, for the two per-pixel placements."""
    sampling, conventions = manifest["sampling"], manifest["reference"]["conventions"]
    settings = sampling["candidate"]
    alignment = settings["depth_alignment"]
    survey = np.arange(alignment["survey_offsets_vox"][0], alignment["survey_offsets_vox"][1] + 1)
    block, measured = cs.sample_layers(
        ref["ct"], surface["points"], surface["normals"], surface["valid"], survey,
        tile=sampling["render_tile_px"], with_support=True, device=device,
    )
    rule = study["per_column_face"]
    face = sampling_study.face_position_map(
        block, surface["valid"] & measured.all(axis=0), survey,
        search=int(rule["search_layers"]), sigmas=tuple(rule["smoothing_sigma_layers_rows_cols"]),
    )
    sign = conventions["normal_sign"] * (1 if conventions["normal"] == "row_cross_col" else -1)
    offset = sampling_study.node_field_to_pixels(
        sampling_study.surface_offset_nodes(
            surface["mesh"], ref["mesh"].mesh, reference_sign=sign,
            max_abs_offset=float(study["published_depth"]["max_abs_offset_vox"]), index=ref_index,
        ),
        surface["mesh"], surface["rows"], surface["cols"], pixel_convention=settings["pixel_convention"],
    )
    return {
        PER_PIECE: np.full(surface["valid"].shape, surface["centre"], dtype=np.float32),
        PER_COLUMN: face + alignment["window_center_minus_face_vox"],
        # The published window is centred this far along the normal from the published mesh, and the
        # fitted surface is ``offset`` along that same normal from it.
        PUBLISHED: sampling["reference"]["window_center_vox"] - offset,
        OFFSET: offset,
    }


def centred_window(
    surface: dict[str, Any], centre: np.ndarray, ct, manifest: dict[str, Any], device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """A model window centred ``centre`` voxels along the normal at every pixel, sampled from CT."""
    sampling = manifest["sampling"]
    half = sampling["model_depth"] // 2
    points, defined = sampling_study.moved_surface(surface["points"], surface["normals"], surface["valid"], centre)
    stack, measured = cs.sample_layers(
        ct, points, surface["normals"], defined, list(range(-half, half + 1)),
        tile=sampling["render_tile_px"], with_support=True, device=device,
    )
    valid = defined & measured.all(axis=0) & surface["face_ok"]
    stack[:, ~valid] = 0
    return stack, valid


def window_depths(centre: dict[str, np.ndarray], mapping: reg.WindowMapping, on: np.ndarray) -> dict[str, Any]:
    """How the placements' window centres compare on the crop pixels ``on`` (voxels along the normal)."""
    return {
        "pixels_compared": int(on.sum()),
        "per_column_minus_per_piece_vox": sampling_study.depth_statistics((centre[PER_COLUMN] - centre[PER_PIECE])[on]),
        "published_minus_per_piece_vox": sampling_study.depth_statistics((centre[PUBLISHED] - centre[PER_PIECE])[on]),
        "per_column_against_published": sampling_study.depth_agreement(centre[PER_COLUMN][on], centre[PUBLISHED][on]),
        "piece_grid_offset_against_registration": sampling_study.depth_agreement(centre[OFFSET][on], mapping.offset[on]),
        "fitted_minus_published_surface_vox": sampling_study.depth_statistics(mapping.offset[on]),
    }


def score_row(forward: np.ndarray, reverse: np.ndarray, labels, region: np.ndarray) -> dict[str, Any]:
    supervised, ink, distance = labels
    row = w040.score_prob_map(forward, ink, supervised, distance, mask=region)
    scored = supervised & region
    row["reverse_auc"] = (
        float(metrics.roc_auc(reverse[scored], ink[scored])) if row.get("auc") is not None else None
    )
    return row


def build_report_zip(run_dir: Path, zip_path: Path) -> dict[str, Any]:
    """The summary, the saved probability maps and the window-depth maps in one small ZIP."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as bundle:
        bundle.write(run_dir / "summary.json", f"{run_dir.name}/summary.json")
        for folder in ("pred", "depth"):
            for path in sorted((run_dir / folder).rglob("*")):
                if path.is_file():
                    bundle.write(path, f"{run_dir.name}/{path.relative_to(run_dir).as_posix()}")
    return {"zip": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": storage.sha256_file(zip_path)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    study = load_study(args.study)
    manifest, _ = stage1.load_sealed(REPO_ROOT / study["stage_dir"])
    registry, _ = benchmark.load_frozen_manifest(REPO_ROOT / manifest["inference"]["registry"])
    inference, depth = manifest["inference"], manifest["sampling"]["model_depth"]
    primary = inference["primary_model"]
    names = placement_names(study)
    wanted = study["models"]["named_placements"]
    if primary not in study["models"]["sweep"] or not set(wanted) <= set(inference["models"]):
        raise SystemExit(f"study models must come from {inference['models']} and sweep the primary {primary}")
    geometry_only = bool(args.geometry_only)
    plan = {
        "mode": "w040_sampling_study_geometry_only" if geometry_only else "w040_sampling_study",
        "status": study["status"],
        "study_id": study["study_id"],
        "stage_config": study["stage_dir"],
        "pieces": sorted(study["pieces"]),
        "placements": names,
        "models": {} if geometry_only else {name: models_for(name, study) for name in names},
        "recovers_known_writing": study["recovers_known_writing"],
        "sampling_device": args.sampling_device,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if (args.pieces_zip is None) == (args.pieces_dir is None):
        raise SystemExit("pass exactly one of --pieces-zip and --pieces-dir")
    if args.reference_cache is not None and not geometry_only:
        raise SystemExit("--reference-cache is the workstation path and needs --geometry-only")
    if geometry_only and args.sampling_device != "cpu":
        raise SystemExit("--geometry-only runs without torch, so it samples on the CPU")

    torch = None
    if not geometry_only:
        baseline.check_workstation_guard()
    config = storage.load_storage_config()
    disk = storage.check_disk_guards(config)
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")
    if not geometry_only:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("The sampling study requires a CUDA GPU; --geometry-only needs none.")
    run_id = baseline.validate_run_id(args.run_id or f"w040-sampling-study-{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    out_root = (args.out_dir or (config.data_root / "outputs" if geometry_only else Path("/content/outputs"))).resolve()
    run_dir = (out_root / run_id).resolve()
    if not geometry_only:
        baseline.check_target_free_space_before_mkdir([out_root, args.checkpoint_dir.resolve()], args.min_free_gb)
    run_dir.mkdir(parents=True, exist_ok=False)
    started_utc, wall_start, timings = datetime.now(UTC).isoformat(), time.perf_counter(), {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        print(f"[study] {name}: {timings[name]} s", flush=True)
        return time.perf_counter()

    # 1. Reference inputs against their pins, and the coordinate / normal / layer-order precheck.
    tick = time.perf_counter()
    if args.reference_cache is not None:
        ref = open_cached_reference(manifest, args.reference_cache.resolve(), args.ct_cache_chunks)
    else:
        ref = s1.open_reference(manifest, run_dir, args)
    conventions, crop = manifest["reference"]["conventions"], manifest["reference"]["crop"]
    canvas = tuple(manifest["reference"]["labels"]["shape"])
    ref["canvas_valid"] = stage1.canvas_validity(ref["mesh"].mesh, canvas, conventions["pixel"])
    ref["render_limits"] = stage1.render_limits(ref["mesh"].mesh, canvas, conventions["pixel"])
    measured = stage1.reference_checks(ref["mesh"].mesh, ref["ct"], ref["stack"], manifest)
    criteria = stage1.evaluate_reference(manifest["acceptance"]["reference_parity"], measured)
    failed = [c["criterion"] for c in criteria if c["passed"] is not True]
    if failed:
        raise SystemExit(f"Reference coordinate/normal precheck failed: {failed}")
    labels = crop_labels(ref, manifest)
    supervised, ink, _ = labels
    tick = lap("reference_precheck", tick)

    models: dict[str, Any] = {}
    ref_maps: dict[str, Any] = {}
    live_gpu = None
    if not geometry_only:
        # 2. The pinned checkpoints, as Step 1 loaded them.
        device, live_gpu = torch.device("cuda"), torch.cuda.get_device_name(0)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ckpt_root = args.checkpoint_dir.resolve()
        ckpt_root.mkdir(parents=True, exist_ok=True)
        model_args = argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto")
        for name in wanted:
            record = baseline.fetch_checkpoint(name, registry["checkpoints"][name], ckpt_root)
            entry = baseline.load_model(name, record, registry, model_args, device)
            entry["batch_size"] = args.batch_size or max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
            entry["predict"] = baseline.make_predict(entry, device, inference["tta"])
            models[name] = entry
        tick = lap("checkpoints", tick)

        # 3. The published mesh on the crop: the reference every placement is read against.
        roi = (crop["rows"][0], crop["rows"][1], crop["cols"][0], crop["cols"][1])
        grids = [(entry["patch_size"], entry["stride"]) for entry in models.values()]
        rendered_ref = s1.render_reference_window(ref, manifest, roi, grids)
        ref_maps = {
            name: s1.predict_maps(rendered_ref, entry, entry["predict"], depth, args.workers)
            for name, entry in models.items()
        }
        gate = score_row(ref_maps[primary]["forward"], ref_maps[primary]["reverse"], labels, np.ones_like(supervised))
        # The Step 1 sanity gate on the published mesh. A crop with no blank further than 8 px from
        # ink has no far-blank rate to judge.
        if gate["auc"] is None or gate["auc"] < 0.85 or gate["auc"] - gate["reverse_auc"] < 0.10 or (
            gate["far8_fpr@0.50"] is not None and gate["far8_fpr@0.50"] > 0.05
        ):
            raise SystemExit(f"Reference sanity gate failed: {gate}")
        torch.cuda.empty_cache()
        tick = lap("reference_render", tick)

    def infer(stack: np.ndarray, valid: np.ndarray, model: str) -> dict[str, np.ndarray]:
        rendered = {"stack": stack, "starts": [0], "valid": valid}
        return s1.predict_maps(rendered, models[model], models[model]["predict"], depth, args.workers)

    # 4. The archived pieces: reloaded against their hashes, calibrated and registered as in Step 1.
    source = args.pieces_dir or unpack_pieces(args.pieces_zip, study, run_dir / "archive")
    pieces = s1.load_pieces({"exported": archived_pieces(study, Path(source))}, ref, manifest, run_dir)
    s1.audit_pieces(pieces, manifest)
    mapping, keep = s1.register_crop(pieces, ref, manifest)
    registered = mapping.owner >= 0
    print(f"[study] {len(keep)}/{len(pieces)} archived pieces register on the crop", flush=True)
    tick = lap("registration", tick)

    # 5. Every placement of every contributing piece, mapped onto the crop.
    shape = supervised.shape
    scored_names = [] if geometry_only else names
    probability = {
        name: {m: {d: np.zeros(shape, dtype=np.float32) for d in DIRECTIONS} for m in models_for(name, study)}
        for name in scored_names
    }
    covered = {name: np.zeros(shape, dtype=bool) for name in scored_names}
    centre = {name: np.full(shape, np.nan, dtype=np.float32) for name in (*NAMED, OFFSET)}
    ref_index = reg.ProjectionGrid.of(ref["mesh"].mesh)
    piece_notes: dict[str, Any] = {}

    def to_crop(image: np.ndarray, valid: np.ndarray, surface: dict[str, Any], slot: int):
        return s1.to_canvas(image, valid, surface["origin"], mapping, slot, surface["mesh"].stride)

    def place(name: str, stack: np.ndarray, valid: np.ndarray, surface: dict[str, Any], slot: int, piece) -> None:
        for model in models_for(name, study):
            maps = infer(stack, valid, model)
            for direction in DIRECTIONS:
                mine, values, ok = to_crop(maps[direction], valid, surface, slot)
                probability[name][model][direction][mine] = values
        covered[name][mine] = ok & piece["face_support"].at(mapping.row[mine], mapping.col[mine])

    for slot, index in enumerate(keep):
        piece = pieces[index]
        calibration = piece["calibration"]
        if not calibration["evaluable"]:
            piece_notes[piece["name"]] = {"skipped": calibration.get("reason")}
            continue
        surface = piece_surface(piece, mapping, slot, manifest)
        if not geometry_only:
            for name, stack, valid in sweep_windows(surface, ref["ct"], manifest, study, args.sampling_device):
                place(name, stack, valid, surface, slot, piece)
        centres = per_pixel_centres(surface, ref, ref_index, manifest, study, args.sampling_device)
        if not geometry_only:
            for name in (PER_COLUMN, PUBLISHED):
                stack, valid = centred_window(surface, centres[name], ref["ct"], manifest, args.sampling_device)
                place(name, stack, valid, surface, slot, piece)
        for name, image in centres.items():
            known = np.isfinite(image) & surface["valid"]
            mine, values, ok = to_crop(np.where(known, image, 0.0).astype(np.float32), known, surface, slot)
            centre[name][mine] = np.where(ok, values, np.nan)
        piece_notes[piece["name"]] = {
            "block_px": list(surface["valid"].shape),
            "registered_px": int((mapping.owner == slot).sum()),
            "per_piece_face_position_vox": calibration["depth_alignment"]["face_position_vox"],
            "per_piece_window_center_vox": surface["centre"],
            "per_column_face_found_share": float(np.isfinite(centres[PER_COLUMN])[surface["valid"]].mean()),
            "winding": {k: piece["winding"].get(k) for k in ("median_offset_vox", "share_within_tolerance")},
        }
        print(f"[study] {piece['name']}: placed", flush=True)
        if torch is not None:
            torch.cuda.empty_cache()
    tick = lap("placements", tick)

    summary: dict[str, Any] = {
        "run_id": run_id,
        **plan,
        "gpu": live_gpu,
        "platform": platform.platform(),
        "started_utc": started_utc,
        "pieces_registered": [pieces[i]["name"] for i in keep],  # the owner map numbers them in this order
        "piece_notes": piece_notes,
        "reference_inputs": ref.get("verified"),
    }
    best: dict[str, str] = {}
    if geometry_only:
        on = supervised & registered
        summary["pixels"] = {
            "supervised": int(supervised.sum()),
            "supervised_ink": int(ink.sum()),
            "supervised_registered": int(on.sum()),
            "note": "Registered means a fitted piece lies within the sealed same-winding offset; the full "
            "study also needs CT support and face support, so its covered count is a little lower.",
        }
    else:
        # 6. Scores on the pixels every placement covers, beside the published mesh on those pixels.
        common = supervised.copy()
        for name in names:
            common &= covered[name]
        rule = study["recovers_known_writing"]
        rows: dict[str, Any] = {}
        for name in names:
            rows[name] = {}
            for model in models_for(name, study):
                maps = probability[name][model]
                row = score_row(maps["forward"], maps["reverse"], labels, common)
                own = score_row(maps["forward"], maps["reverse"], labels, covered[name])
                row["on_its_own_covered_pixels"] = {
                    k: own.get(k) for k in ("supervised_px", "auc", "recall@0.50", "reverse_auc")
                }
                row["recovers_known_writing"] = sampling_study.recovers_known_writing(row, rule)
                rows[name][model] = row
        reference_rows = {
            model: score_row(ref_maps[model]["forward"], ref_maps[model]["reverse"], labels, common)
            for model in models
        }
        by_piece: dict[str, Any] = {}
        for slot, index in enumerate(keep):
            mine = common & (mapping.owner == slot)
            by_piece[pieces[index]["name"]] = {
                "published_mesh": score_row(ref_maps[primary]["forward"], ref_maps[primary]["reverse"], labels, mine),
                **{
                    name: score_row(probability[name][primary]["forward"], probability[name][primary]["reverse"], labels, mine)
                    for name in NAMED
                },
            }
        swept = [sampling_study.shift_name(s) for s in study["sweep_shifts_vox"]]
        scored = [name for name in swept if rows[name][primary].get("auc") is not None]
        home = swept.index(PER_PIECE)
        best = {
            key: max(scored, key=lambda name, key=key: (rows[name][primary][key], -abs(swept.index(name) - home)))
            for key in (("auc", "recall@0.50") if scored else ())
        }
        then = study["measured_2026_11_23"]
        now = rows[PER_PIECE][primary]["on_its_own_covered_pixels"]
        tolerance = then["reproduction_tolerance"]
        on = supervised & covered[PER_PIECE]
        summary.update(
            {
                "pixels": {
                    "supervised": int(supervised.sum()),
                    "supervised_ink": int(ink.sum()),
                    "scored_common": int(common.sum()),
                    "covered_by_placement": {name: int((supervised & covered[name]).sum()) for name in names},
                },
                "published_mesh_on_common_pixels": reference_rows,
                "placements_on_common_pixels": rows,
                "primary_model_by_piece_on_common_pixels": by_piece,
                "best_single_shift": best,
                "reproduces_2026_11_23": {
                    "then": then["per_piece_face_on_covered"],
                    "now": now,
                    "within_tolerance": all(
                        now.get(key) is not None
                        and abs(now[key] - then["per_piece_face_on_covered"][key]) <= tolerance[key]
                        for key in tolerance
                    ),
                    "note": then["source"] + ". " + study["pieces_source"]["caveat"],
                },
            }
        )
        for model, maps in ref_maps.items():
            baseline.save_tiff(run_dir / "pred" / f"published_mesh_{model}_forward.tif", maps["forward"])
        for name in dict.fromkeys([*NAMED, *best.values()]):
            baseline.save_tiff(run_dir / "pred" / f"{name}_{primary}_forward.tif", probability[name][primary]["forward"])
    summary["window_depths"] = window_depths(centre, mapping, on)
    tick = lap("scoring", tick)

    (run_dir / "depth").mkdir()
    masks = {"compared": on, "owner": mapping.owner.astype(np.int16)}
    if not geometry_only:
        masks["common"] = common
    np.savez_compressed(
        run_dir / "depth" / "window_centres.npz",
        **masks, **{name: values.astype(np.float16) for name, values in centre.items()},
    )
    summary.update(
        {
            "finished_utc": datetime.now(UTC).isoformat(),
            "wall_seconds": round(time.perf_counter() - wall_start, 1),
            "timings_seconds": timings,
        }
    )
    stage1.write_json(run_dir / "summary.json", summary)
    report = build_report_zip(run_dir, out_root / f"{run_id}_report.zip")

    print("=" * 96, flush=True)
    if not geometry_only:
        print(f"[SAMPLING STUDY, EXPLORATORY] {primary} on {int(common.sum()):,} common supervised pixels", flush=True)
        table = [("published mesh", reference_rows[primary])] + [(name, rows[name][primary]) for name in names]
        for name, row in table:
            mark = " <- recovers known writing" if row.get("recovers_known_writing") else ""
            print(
                f"  {name:18s} AUC={row.get('auc')} recall@0.50={row.get('recall@0.50')} "
                f"blank_fpr@0.50={row.get('blank_fpr@0.50')} reverse_AUC={row.get('reverse_auc')}{mark}",
                flush=True,
            )
        print(
            f"  best single shift: {best} | per-piece row reproduces 2026-11-23: "
            f"{summary['reproduces_2026_11_23']['within_tolerance']}",
            flush=True,
        )
    else:
        print(f"[SAMPLING STUDY, EXPLORATORY, GEOMETRY ONLY] {int(on.sum()):,} registered supervised pixels", flush=True)
    for key, value in summary["window_depths"].items():
        print(f"  {key}: {value}", flush=True)
    print(f"[REPORT ZIP] {report['zip']} ({report['bytes'] / 1e6:.1f} MB)", flush=True)
    print("=" * 96, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
