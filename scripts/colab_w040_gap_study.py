"""What blanking a fitted piece does to the read of known writing on PHerc0139 w040 (EXPLORATORY).

The Stage 1 runner zeroes a fitted piece's layer stack wherever the once-counted union of pieces
gives the area to another piece (``face_support``), before the detector runs. That mask exists to
count area once; on w040 it blanks 39 to 46% of what each piece's mesh covers. The detectors
normalize every tile by order statistics over all of its voxels, blanks included, so a tile that
is part blank no longer shows the papyrus the way the detector was trained to see it.

This study reads the same eight archived pieces at the Stage 1 depth four ways and the published
mesh three ways, with one detector, and scores them on the pixels the Stage 1 read covers:

    fitted                     blanked as Stage 1 does; upstream normalization (the 2026-11-23 read)
    fitted_measured            the same blanks; statistics over the sampled voxels only
    fitted_unblanked           everything the mesh and CT give is fed; upstream normalization
    fitted_unblanked_measured  both
    published_mesh             the reference read
    published_mesh_blanked     the reference stack read once per piece, blank everywhere but the
                               crop pixels that piece owns, and assembled by ownership
    published_mesh_blanked_measured   that, with statistics over the pixels left

The last two put the pieces' blanks on a perfect surface: if they lose what the fitted read
loses, the blanking is the cause and the fitted surface is not. Which piece's output is shown at
a crop pixel is the once-counted union's choice in every read.

    python scripts/colab_w040_gap_study.py --pieces-zip step1-w040-live_report.zip

``--dry-run`` prints the plan without torch, S3 or a GPU. Development scroll; nothing here is a
frozen gate.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

try:
    import colab_blackwell_baseline as baseline
    import colab_stage1_herculex as s1
    import colab_w040_sampling_study as sampling

    from vesuvius_lab import benchmark, sampling_study, stage1, storage
    from vesuvius_lab import ct_sampling as cs
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_w040_gap_study.py` from the repository root after "
        f"`pip install --no-deps -e .`\n({exc})"
    ) from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = Path("configs/studies/w040_gap_study/study.json")
FITTED, MEASURED, UNBLANKED, BOTH = "fitted", "fitted_measured", "fitted_unblanked", "fitted_unblanked_measured"
FITTED_READS = (FITTED, MEASURED, UNBLANKED, BOTH)
PUBLISHED, PUBLISHED_BLANKED, PUBLISHED_BLANKED_MEASURED = (
    "published_mesh", "published_mesh_blanked", "published_mesh_blanked_measured",
)
READS = (*FITTED_READS, PUBLISHED, PUBLISHED_BLANKED, PUBLISHED_BLANKED_MEASURED)
DIRECTIONS = ("forward", "reverse")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--pieces-zip", type=Path, default=None, help="report ZIP of step1-w040-live")
    source.add_argument("--pieces-dir", type=Path, default=None, help="its unpacked run folder")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument("--ct-cache-chunks", type=int, default=1024)
    p.add_argument("--sampling-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-free-gb", type=float, default=40.0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def load_gap_study(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The gap study and the sampling study it takes its pieces, pins and stage from."""
    gap = benchmark.load_json_strict(path if path.is_absolute() else REPO_ROOT / path)
    if list(gap["reads"]) != list(READS):
        raise SystemExit(f"the study must describe exactly the reads {list(READS)}")
    edges = gap["distance_bands_px"]
    if edges[0] != 0 or sorted(edges) != edges or len(set(edges)) != len(edges):
        raise SystemExit("distance_bands_px must ascend from 0")
    return gap, sampling.load_study(Path(gap["base_study"]))


def piece_window(surface: dict[str, Any], ct, manifest: dict[str, Any], device: str) -> tuple[np.ndarray, np.ndarray]:
    """The Stage 1 window of a piece, sample for sample, and where the mesh and CT gave it."""
    settings = manifest["sampling"]
    depth = settings["model_depth"]
    offsets, starts = stage1.stack_offsets(surface["centre"], depth, [0.0])
    stack, measured = cs.sample_layers(
        ct, surface["points"], surface["normals"], surface["valid"], offsets,
        tile=settings["render_tile_px"], with_support=True, device=device,
    )
    window = stack[starts[0] : starts[0] + depth]
    return window, surface["valid"] & measured[starts[0] : starts[0] + depth].all(axis=0)


def blanked(window: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = window.copy()
    out[:, ~keep] = 0
    return out


def band_table(maps: dict[str, np.ndarray], ink: np.ndarray, distance: np.ndarray, edges: list[float]) -> dict[str, Any]:
    """Recall of each read on the labelled ink ``ink``, by distance to the nearest blank."""
    known = ink & np.isfinite(distance)
    return {name: sampling_study.recall_by_distance(image, known, distance, edges) for name, image in maps.items()}


def build_report_zip(run_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as bundle:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file() and "archive" not in path.relative_to(run_dir).parts:
                bundle.write(path, f"{run_dir.name}/{path.relative_to(run_dir).as_posix()}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    gap, study = load_gap_study(args.study)
    manifest, _ = stage1.load_sealed(REPO_ROOT / study["stage_dir"])
    registry, _ = benchmark.load_frozen_manifest(REPO_ROOT / manifest["inference"]["registry"])
    inference, depth = manifest["inference"], manifest["sampling"]["model_depth"]
    model = gap["model"]
    if model not in inference["models"]:
        raise SystemExit(f"the study's model must be one of {inference['models']}")
    edges = [float(edge) for edge in gap["distance_bands_px"]]
    plan = {
        "mode": "w040_gap_study",
        "status": gap["status"],
        "study_id": gap["study_id"],
        "base_study": study["study_id"],
        "stage_config": study["stage_dir"],
        "pieces": sorted(study["pieces"]),
        "model": model,
        "reads": list(READS),
        "distance_bands_px": edges,
        "stated_before_the_run": gap["stated_before_the_run"],
        "sampling_device": args.sampling_device,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if (args.pieces_zip is None) == (args.pieces_dir is None):
        raise SystemExit("pass exactly one of --pieces-zip and --pieces-dir")

    baseline.check_workstation_guard()
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("The gap study requires a CUDA GPU.")
    run_id = baseline.validate_run_id(args.run_id or f"w040-gap-study-{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    out_root = args.out_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    baseline.check_target_free_space_before_mkdir([out_root, args.checkpoint_dir.resolve()], args.min_free_gb)
    run_dir.mkdir(parents=True, exist_ok=False)
    started_utc, wall_start, timings = datetime.now(UTC).isoformat(), time.perf_counter(), {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        print(f"[gaps] {name}: {timings[name]} s", flush=True)
        return time.perf_counter()

    # 1. Reference inputs against their pins, and the coordinate / normal / layer-order precheck.
    tick = time.perf_counter()
    ref = s1.open_reference(manifest, run_dir, args)
    conventions, crop = manifest["reference"]["conventions"], manifest["reference"]["crop"]
    canvas = tuple(manifest["reference"]["labels"]["shape"])
    ref["canvas_valid"] = stage1.canvas_validity(ref["mesh"].mesh, canvas, conventions["pixel"])
    ref["render_limits"] = stage1.render_limits(ref["mesh"].mesh, canvas, conventions["pixel"])
    criteria = stage1.evaluate_reference(
        manifest["acceptance"]["reference_parity"], stage1.reference_checks(ref["mesh"].mesh, ref["ct"], ref["stack"], manifest)
    )
    failed = [c["criterion"] for c in criteria if c["passed"] is not True]
    if failed:
        raise SystemExit(f"Reference coordinate/normal precheck failed: {failed}")
    labels = sampling.crop_labels(ref, manifest)
    supervised, ink, _ = labels
    tick = lap("reference_precheck", tick)

    # 2. The one pinned detector, as Step 1 loaded it.
    device = torch.device("cuda")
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
    record = baseline.fetch_checkpoint(model, registry["checkpoints"][model], ckpt_root)
    entry = baseline.load_model(
        model, record, registry, argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto"), device
    )
    entry["batch_size"] = args.batch_size or max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
    predict = baseline.make_predict(entry, device, inference["tta"])
    tiling = {
        "patch_size": entry["patch_size"], "stride": entry["stride"], "batch_size": entry["batch_size"], "workers": args.workers,
    }
    tick = lap("checkpoint", tick)

    # 3. The published mesh on the crop, by the frozen path.
    roi = (crop["rows"][0], crop["rows"][1], crop["cols"][0], crop["cols"][1])
    rendered_ref = s1.render_reference_window(ref, manifest, roi, [(entry["patch_size"], entry["stride"])])
    shape = supervised.shape
    probability = {name: {d: np.zeros(shape, dtype=np.float32) for d in DIRECTIONS} for name in READS}
    frozen = s1.predict_maps(rendered_ref, entry, predict, depth, args.workers)
    for direction in DIRECTIONS:
        probability[PUBLISHED][direction] = frozen[direction]
    gate = sampling.score_row(frozen["forward"], frozen["reverse"], labels, np.ones_like(supervised))
    if gate["auc"] is None or gate["auc"] < 0.85 or gate["auc"] - gate["reverse_auc"] < 0.10 or (
        gate["far8_fpr@0.50"] is not None and gate["far8_fpr@0.50"] > 0.05
    ):
        raise SystemExit(f"Reference sanity gate failed: {gate}")
    torch.cuda.empty_cache()
    tick = lap("reference_render", tick)

    # 4. The archived pieces: reloaded against their hashes, calibrated and registered as in Step 1.
    source = args.pieces_dir or sampling.unpack_pieces(args.pieces_zip, study, run_dir / "archive")
    pieces = s1.load_pieces({"exported": sampling.archived_pieces(study, Path(source))}, ref, manifest, run_dir)
    s1.audit_pieces(pieces, manifest)
    mapping, keep = s1.register_crop(pieces, ref, manifest)
    print(f"[gaps] {len(keep)}/{len(pieces)} archived pieces register on the crop", flush=True)
    tick = lap("registration", tick)

    # 5. Each piece's Stage 1 window, read four ways and laid onto the crop by the same ownership.
    covered = np.zeros(shape, dtype=bool)
    in_raster = np.full(shape, np.nan, dtype=np.float32)  # px to the nearest blank in the piece's own raster
    piece_notes: dict[str, Any] = {}
    for slot, index in enumerate(keep):
        piece = pieces[index]
        if not piece["calibration"]["evaluable"]:
            piece_notes[piece["name"]] = {"skipped": piece["calibration"].get("reason")}
            continue
        surface = sampling.piece_surface(piece, mapping, slot, manifest)
        window, sampled = piece_window(surface, ref["ct"], manifest, args.sampling_device)
        counted = sampled & surface["face_ok"]
        stride = surface["mesh"].stride
        stacks = {
            FITTED: (blanked(window, counted), counted, None),
            MEASURED: (blanked(window, counted), counted, sampling_study.measured_normalize),
            UNBLANKED: (blanked(window, sampled), sampled, None),
            BOTH: (blanked(window, sampled), sampled, sampling_study.measured_normalize),
        }
        for name, (stack, shown, normalize) in stacks.items():
            maps = sampling_study.predict_tiles(stack, shown, predict, normalize=normalize, **tiling)
            for direction in DIRECTIONS:
                mine, values, ok = s1.to_canvas(maps[direction], counted, surface["origin"], mapping, slot, stride)
                probability[name][direction][mine] = values
        covered[mine] = ok & piece["face_support"].at(mapping.row[mine], mapping.col[mine])
        mine, values, ok = s1.to_canvas(sampling_study.blank_distance(counted), counted, surface["origin"], mapping, slot, stride)
        in_raster[mine] = np.where(ok, values, np.nan)
        piece_notes[piece["name"]] = {
            "raster_px": int(sampled.size),
            "mesh_and_ct_share": round(float(sampled.mean()), 4),
            "blanked_by_the_union_share_of_that": round(float((sampled & ~counted).sum() / max(int(sampled.sum()), 1)), 4),
            "fed_to_the_stage1_read_share": round(float(counted.mean()), 4),
            "registered_px": int((mapping.owner == slot).sum()),
        }
        print(f"[gaps] {piece['name']}: read", flush=True)
        torch.cuda.empty_cache()
    tick = lap("fitted_reads", tick)

    # 6. The published stack read the way the pieces are: once per piece, with everything blank but
    #    the crop pixels that piece owns, and assembled by ownership. Same blanks, perfect surface.
    y0, x0 = rendered_ref["fetch_origin"]
    inner = (slice(roi[0] - y0, roi[1] - y0), slice(roi[2] - x0, roi[3] - x0))
    schedule = {"parent_hw": rendered_ref["parent_hw"], "roi_bounds": roi, "fetch_origin": (y0, x0)}
    for slot in range(len(keep)):
        mine = covered & (mapping.owner == slot)
        if not mine.any():
            continue
        kept = np.zeros(rendered_ref["stack"].shape[1:], dtype=bool)
        kept[inner] = mine
        for name, normalize in ((PUBLISHED_BLANKED, None), (PUBLISHED_BLANKED_MEASURED, sampling_study.measured_normalize)):
            for start in rendered_ref["starts"]:
                stack = blanked(rendered_ref["stack"][start : start + depth], kept)
                maps = sampling_study.predict_tiles(stack, kept, predict, normalize=normalize, **tiling, **schedule)
                for direction in DIRECTIONS:
                    probability[name][direction][mine] += maps[direction][mine] / len(rendered_ref["starts"])
        torch.cuda.empty_cache()
    on_crop = ndimage.distance_transform_edt(covered).astype(np.float32)  # px to the nearest uncovered crop pixel
    torch.cuda.empty_cache()
    tick = lap("blanked_reference_reads", tick)

    # 7. Scores on the pixels the Stage 1 read covers.
    common = supervised & covered
    rule = study["recovers_known_writing"]
    rows: dict[str, Any] = {}
    for name in READS:
        row = sampling.score_row(probability[name]["forward"], probability[name]["reverse"], labels, common)
        row["recovers_known_writing"] = sampling_study.recovers_known_writing(row, rule)
        rows[name] = row
    forward = {name: probability[name]["forward"] for name in READS}
    by_piece: dict[str, Any] = {}
    for slot, index in enumerate(keep):
        mine = common & (mapping.owner == slot)
        if not (mine & ink).any():
            continue
        by_piece[pieces[index]["name"]] = {
            "scores": {
                name: sampling.score_row(probability[name]["forward"], probability[name]["reverse"], labels, mine)
                for name in READS
            },
            "recall_by_px_to_nearest_blank_in_the_piece_raster": band_table(forward, mine & ink, in_raster, edges),
        }
    then = study["measured_2026_11_23"]
    tolerance = then["reproduction_tolerance"]
    summary: dict[str, Any] = {
        "run_id": run_id,
        **plan,
        "gpu": torch.cuda.get_device_name(0),
        "platform": platform.platform(),
        "started_utc": started_utc,
        "pieces_registered": [pieces[i]["name"] for i in keep],
        "piece_notes": piece_notes,
        "reference_inputs": ref.get("verified"),
        "pixels": {
            "supervised": int(supervised.sum()),
            "supervised_ink": int(ink.sum()),
            "scored_common": int(common.sum()),
            "crop_pixels_no_piece_covers": int((~covered).sum()),
        },
        "reads_on_common_pixels": rows,
        "by_piece_on_common_pixels": by_piece,
        "recall_by_px_to_nearest_blank_in_the_piece_raster": band_table(forward, common & ink, in_raster, edges),
        "recall_by_px_to_nearest_uncovered_crop_pixel": band_table(forward, common & ink, on_crop, edges),
        "reproduces_2026_11_23": {
            "then": then["per_piece_face_on_covered"],
            "now": {key: rows[FITTED].get(key) for key in ("supervised_px", "auc", "recall@0.50", "reverse_auc")},
            "within_tolerance": all(
                rows[FITTED].get(key) is not None and abs(rows[FITTED][key] - then["per_piece_face_on_covered"][key]) <= tolerance[key]
                for key in tolerance
            ),
        },
    }
    for name in READS:
        baseline.save_tiff(run_dir / "pred" / f"{name}_{model}_forward.tif", probability[name]["forward"])
    (run_dir / "masks").mkdir()
    np.savez_compressed(
        run_dir / "masks" / "gaps.npz",
        common=common, covered=covered, owner=mapping.owner.astype(np.int16),
        px_to_blank_in_piece_raster=in_raster.astype(np.float16), px_to_uncovered_crop_pixel=on_crop.astype(np.float16),
    )
    tick = lap("scoring", tick)
    summary.update(
        {
            "finished_utc": datetime.now(UTC).isoformat(),
            "wall_seconds": round(time.perf_counter() - wall_start, 1),
            "timings_seconds": timings,
        }
    )
    stage1.write_json(run_dir / "summary.json", summary)
    build_report_zip(run_dir, out_root / f"{run_id}_report.zip")

    print("=" * 96, flush=True)
    print(f"[GAP STUDY, EXPLORATORY] {model} on {int(common.sum()):,} common supervised pixels", flush=True)
    for name in READS:
        row = rows[name]
        mark = " <- recovers known writing" if row["recovers_known_writing"] else ""
        print(
            f"  {name:32s} AUC={row.get('auc')} recall@0.50={row.get('recall@0.50')} "
            f"blank_fpr@0.50={row.get('blank_fpr@0.50')} reverse_AUC={row.get('reverse_auc')}{mark}",
            flush=True,
        )
    print("  recall by pixels to the nearest blank in the piece's own raster:", flush=True)
    table = summary["recall_by_px_to_nearest_blank_in_the_piece_raster"]
    for position, band in enumerate(table[FITTED]):
        label = f"{band['from_px']:g}-{band['to_px']:g}" if band["to_px"] is not None else f">{band['from_px']:g}"
        cells = "  ".join(f"{name}={table[name][position]['recall']}" for name in READS)
        print(f"    {label:>8s} px, {band['ink_px']:,} ink px: {cells}", flush=True)
    print(f"  the Stage 1 row reproduces 2026-11-23: {summary['reproduces_2026_11_23']['within_tolerance']}", flush=True)
    print(f"[REPORT ZIP] {out_root / f'{run_id}_report.zip'}", flush=True)
    print("=" * 96, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
