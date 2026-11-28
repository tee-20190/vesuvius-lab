"""P1-01: how each detector's read of a flat surface stack changes under small perturbations (EXPLORATORY).

Every detector of the study reads every target as it is, turned, sheared, resampled without
turning, moved along depth and read backwards, and each read is scored in native coordinates on
one common interior support (``vesuvius_lab.stress_bench``). On windows that lie wholly on the
sheet it also reads phase-scrambled surrogates, beside the controls that say whether a quiet
read there means anything. The summary ends with Neon's four planning hypotheses against what
was measured, each with a block-bootstrap interval. That part is descriptive: this runner confirms
and denies nothing, and a run of it is not a registered run.

    python scripts/colab_p1_stress_audit.py --dry-run
    python scripts/colab_p1_stress_audit.py --census --out-dir /content/outputs
    python scripts/colab_p1_stress_audit.py --out-dir /content/outputs \\
        --without-arm rot_source_volume_coords_plus3p5_on_w040 ...

``--dry-run`` prints the plan without torch or data. ``--census`` reads labels and footprints
and writes what every detector could score and which z arms it can take, with no inference: run
it before a GPU is spent. An arm the spec declares and this runner does not build is refused
unless it is named with ``--without-arm``; nothing is skipped silently. Development scrolls only;
PHerc0841 and PHerc1447 are refused by the bench itself.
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

try:
    import colab_blackwell_baseline as baseline

    from vesuvius_lab import benchmark, stage1, storage
    from vesuvius_lab import diverse_models as dm
    from vesuvius_lab import flat_inference as fi
    from vesuvius_lab import stress_bench as sb
    from vesuvius_lab import villa_reader as vr
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_p1_stress_audit.py` from the repository root after "
        f"`pip install --no-deps -e .`\n({exc})"
    ) from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = Path("configs/studies/p1_stress_audit/study.json")
FAST_ARMS = [
    "baseline_0deg_tta1",
    "shift_0p25px_cubic_0deg_matched_mtf_control",
    "rot_stack_minus3p5_cubic",
    "rot_stack_plus3p5_cubic",
    "rot_stack_plus7p0_cubic",
    "z_shift_minus4",
    "z_shift_plus4",
    "reverse_depth",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    p.add_argument("--targets", default=None, help="comma-separated target ids (default: all)")
    p.add_argument("--models", default=None, help="comma-separated model names (default: the study's)")
    p.add_argument("--arms", default=None, help="comma-separated arm ids to keep (the identity always stays)")
    p.add_argument("--without-arm", action="append", default=[], help="an arm to leave out, by id; repeatable")
    p.add_argument("--skip-unbuilt", action="store_true", help="skip arms declared in the spec but not yet built")
    p.add_argument("--fast", action="store_true", help="core H1/H3/reverse arms + --skip-unbuilt + --report-all")
    p.add_argument("--report-all", action="store_true", help="warn instead of censoring metrics below support floors (e.g. PHerc0814)")
    p.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda", help="inference device (default: cuda; use cpu with D: cached torch)")
    p.add_argument("--data-root", type=Path, default=None, help="where a target's local files live")
    p.add_argument("--census-valid", action="append", default=[], metavar="TARGET=FILE.npy",
                   help="a boolean footprint raster to use in the census instead of reading the stack")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument(
        "--custom-unet",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="register a custom local Local3DStem2DUNet checkpoint for side-by-side P1-01 evaluation",
    )
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-free-gb", type=float, default=15.0)
    p.add_argument("--no-maps", action="store_true", help="do not save the native-grid maps")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--census", action="store_true")
    return p.parse_args(argv)


def _names(text: str | None) -> list[str] | None:
    return None if text is None else [part.strip() for part in text.split(",") if part.strip()]


def _repo(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


# ------------------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------------------


def open_target(target: dict[str, Any], data_root: Path | None, *, with_stack: bool = True) -> dict[str, Any]:
    """A target's raster, labels on its native grid, and a way to read a box of its stack.

    Labels reach the native grid by the benchmark's own rule (the pyramid level closest in shape,
    then ``flat_inference.resample_nearest``). The mapped counts must reproduce the study's
    ``expected_mapped_counts`` exactly, inside the target's ``roi`` when it has one.
    """
    source, roi = dict(target["source"]), target.get("roi")
    stack, ink, supervised = None, None, None
    if "stage1_manifest" in source:
        manifest, _ = stage1.load_sealed(_repo(source["stage1_manifest"]))
        reference = manifest["reference"]
        source = {
            "surface_volume_uri": reference["surface_stack"]["uri"],
            "labels_uri": reference["labels"]["uri"],
            "label_level": reference["labels"]["level"],
        }
        roi = {"rows": reference["crop"]["rows"], "cols": reference["crop"]["cols"]}
    elif "benchmark_manifest" in source:
        manifest, _ = benchmark.load_frozen_manifest(_repo(source["benchmark_manifest"]))
        segment = next(s for s in manifest["tiers"][source["tier"]]["segments"] if s["segment_id"] == source["segment_id"])
        source = {"surface_volume_uri": segment["surface_volume_uri"], "surface_volume_level": manifest["inference"]["surface_volume_level"]}
    if "stack_npy" in source:
        sb._require(data_root is not None, f"{target['id']}: --data-root is needed for its local files")
        path = data_root / source["stack_npy"]
        sb._require(path.is_file(), f"{target['id']}: its stack {path} is missing, so it cannot be read")
        stack = np.load(path, mmap_mode="r")
        for name in ("ink_npy", "supervision_npy"):
            if name in source:
                loaded = np.load(data_root / source[name]) > 0
                ink, supervised = (loaded, supervised) if name == "ink_npy" else (ink, loaded)
    else:
        if with_stack:
            stack = baseline.open_s3_array(source["surface_volume_uri"], str(source.get("surface_volume_level", "")))
        if "labels_uri" in source:
            level = str(source["label_level"])
            lbl_cache = (data_root / "cache" / "zarr_v3_labels") if data_root is not None else None
            ink_uri = f"{source['labels_uri'].rstrip('/')}/inklabels.zarr"
            sup_uri = f"{source['labels_uri'].rstrip('/')}/supervision.zarr"
            try:
                ink = np.asarray(baseline.open_s3_array(ink_uri, level)[:]) > 0
                supervised = np.asarray(baseline.open_s3_array(sup_uri, level)[:]) > 0
            except (KeyError, ValueError, OSError, NotImplementedError, RuntimeError):
                ink = sb.read_s3_zarr_array(ink_uri, level, cache_dir=lbl_cache) > 0
                supervised = sb.read_s3_zarr_array(sup_uri, level, cache_dir=lbl_cache) > 0
    raster = tuple(int(v) for v in (stack.shape[1:] if stack is not None else source["native_shape_yx"]))
    depth = int(stack.shape[0]) if stack is not None else source.get("depth")
    sb._require(
        "depth" not in source or depth == int(source["depth"]),
        f"{target['id']}: its stack is {depth} layers deep, the study says {source.get('depth')}",
    )
    if ink is not None:
        sb._require(supervised is not None, f"{target['id']}: labels need a supervision mask")
        ink, supervised = fi.resample_nearest(ink, raster), fi.resample_nearest(supervised, raster)
        ink = ink & supervised
        if roi is not None:
            inside = np.zeros(raster, dtype=bool)
            inside[slice(*roi["rows"]), slice(*roi["cols"])] = True
            ink, supervised = ink & inside, supervised & inside
        counted = {
            "supervised": int(supervised.sum()),
            "ink_in_supervision": int(ink.sum()),
            "blank_in_supervision": int((supervised & ~ink).sum()),
        }
        expected = target.get("expected_mapped_counts")
        sb._require(expected is not None, f"{target['id']}: a labelled target needs expected_mapped_counts")
        sb._require(counted == expected, f"{target['id']}: mapped labels give {counted}, the study expects {expected}")

    claim_mask = None
    if "claim_boxes_json" in source:
        sb._require(data_root is not None, f"{target['id']}: --data-root is needed for claim_boxes_json")
        cb_path = data_root / source["claim_boxes_json"]
        if cb_path.is_file():
            claim_mask = sb.load_claim_boxes_mask(cb_path, raster)

    def read(box: tuple[int, int, int, int]) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(stack[:, box[0] : box[1], box[2] : box[3]], dtype=np.uint8))

    return {
        "raster": raster, "depth": depth, "ink": ink, "supervised": supervised,
        "roi": roi, "claim_mask": claim_mask, "read": read,
    }


def crops_of(opened: dict[str, Any], perturbations, context_px: int, settings: sb.Settings, crops: dict[str, Any]) -> list[dict[str, Any]]:
    """The boxes to read: one per cluster of supervised area, or the region of interest / claim boxes of a label-free target."""
    raster = opened["raster"]
    if opened["supervised"] is not None:
        labels, boxes = sb.supervised_clusters(opened["supervised"], int(crops["merge_px"]))
        clusters = [(box, labels == index + 1) for index, box in enumerate(boxes)]
    elif opened.get("claim_mask") is not None:
        cm = opened["claim_mask"]
        ys, xs = np.nonzero(cm)
        box = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
        clusters = [(box, cm)]
    else:
        roi = opened["roi"] or {"rows": [0, raster[0]], "cols": [0, raster[1]]}
        clusters = [((roi["rows"][0], roi["rows"][1], roi["cols"][0], roi["cols"][1]), None)]
    out = []
    for box, member in clusters:
        bounds = sb.crop_box(box, raster, perturbations, context_px, settings, extra_px=int(crops["extra_pad_px"]))
        window = (slice(bounds[0], bounds[1]), slice(bounds[2], bounds[3]))
        region = None if member is None else member[window]
        if member is None and opened["roi"] is not None:
            region = np.zeros((bounds[1] - bounds[0], bounds[3] - bounds[2]), dtype=bool)
            region[box[0] - bounds[0] : box[1] - bounds[0], box[2] - bounds[2] : box[3] - bounds[2]] = True
        out.append({"bounds": bounds, "region": region, "ink": None if opened["ink"] is None else (opened["ink"] & member)[window]})
    return out


# ------------------------------------------------------------------------------------------
# Detectors
# ------------------------------------------------------------------------------------------


def _parse_custom_unets(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for raw in items:
        name, sep, path_text = raw.partition("=")
        sb._require(bool(sep and name.strip() and path_text.strip()), f"bad --custom-unet {raw!r}; expected NAME=PATH")
        out[name.strip()] = Path(path_text.strip()).resolve()
    return out


def _resolve_local_unet_record(
    name: str,
    spec: dict[str, Any],
    *,
    data_root: Path | None,
    checkpoint_dir: Path,
) -> dict[str, Any] | None:
    """Resolve an already-present pinned UNet checkpoint locally without requiring huggingface_hub."""
    candidates: list[Path] = []
    if data_root is not None and name in vr.CHECKPOINT_SPECS:
        candidates.append(Path(data_root) / vr.CHECKPOINT_SPECS[name]["relpath"])
    candidates.append(checkpoint_dir / name / str(spec["filename"]))
    for cand in candidates:
        if not cand.is_file():
            continue
        observed = baseline.sha256_file(cand)
        expected = spec.get("sha256")
        if expected is not None and observed != expected:
            raise RuntimeError(f"{name}: local checkpoint {cand} SHA-256 {observed} != pinned {expected}")
        return {
            "path": str(cand),
            "hf_repo": spec.get("hf_repo"),
            "filename": spec.get("filename"),
            "revision": spec.get("revision"),
            "sha256": observed,
            "sha256_verified_against_freeze": expected is not None,
            "size_bytes": cand.stat().st_size,
        }
    return None


def load_models(
    names: list[str],
    study: dict[str, Any],
    registry: dict[str, Any],
    args: argparse.Namespace,
    device,
    *,
    custom_unets: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Every checkpoint the plan needs, loaded once."""
    manifest, _ = benchmark.load_frozen_manifest(_repo(study["checkpoint_manifest"]))
    root = args.checkpoint_dir.resolve()
    custom = custom_unets or {}
    loaded: dict[str, Any] = {}
    for name in names:
        kind = study["models"][name]["kind"]
        if kind == "unet":
            if name in custom:
                path = custom[name]
                sb._require(path.is_file(), f"{name}: custom checkpoint {path} not found")
                record = {
                    "path": str(path),
                    "sha256": baseline.sha256_file(path),
                    "sha256_verified_against_freeze": False,
                    "size_bytes": path.stat().st_size,
                    "source": "custom_unet",
                }
            else:
                spec = manifest["checkpoints"][name]
                record = _resolve_local_unet_record(
                    name, spec, data_root=args.data_root, checkpoint_dir=root
                ) or baseline.fetch_checkpoint(name, spec, root)
            entry = baseline.load_model(name, record, manifest, argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto"), device)
            entry["record"] = record
            entry["batch_size"] = max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
            loaded[name] = entry
        elif kind != "reference":
            spec = dm.get_model_spec(registry, name, allow_optional_verifiers=study["allow_optional_verifiers"] is True)
            path = dm.fetch_verified_checkpoint(spec, root / name)
            loader = {"v8in": dm.load_v8in, "hecate": dm.load_hecate, "studio": dm.load_studio_softloss}[kind]
            loaded[name] = loader(path, device=device)
    return loaded


def detectors_for(row: dict[str, Any], study: dict[str, Any], loaded: dict[str, Any], args: argparse.Namespace, device) -> list[sb.Detector]:
    """The bench's adapters for one target, each checked against what the study says it reads."""
    out = []
    for entry in row["models"]:
        name, described = entry["model"], study["models"][entry["model"]]
        kind, context = described["kind"], int(described["context_px"])
        if kind == "reference":
            options = {key: described[key] for key in ("sigma_fine_px", "sigma_coarse_px", "threshold_sd", "slope") if key in described}
            out.append(sb.reference_texture_detector(name, context_px=context, layers=int(described["input_depth"]), **options))
            continue
        handle = loaded[name]
        if kind == "unet":
            sb._require(int(handle["input_depth"]) == int(described["input_depth"]), f"{name}: the checkpoint reads {handle['input_depth']} layers, the study says {described['input_depth']}")
            cache: dict[int, Any] = {}

            def batch_for(tta: int, handle=handle, cache=cache):
                if tta not in cache:
                    cache[tta] = baseline.make_predict(handle, device, tta)
                return cache[tta]

            out.append(sb.unet_detector(
                name, batch_for, patch_size=handle["patch_size"], stride=handle["stride"], batch_size=handle["batch_size"],
                context_px=context, input_depth=int(handle["input_depth"]), workers=args.workers,
            ))
            continue
        common = {"stride": int(described["stride"]), "batch_size": int(described["batch_size"]), "context_px": context}
        if kind == "v8in":
            detector = sb.v8in_detector(name, handle, **common)
        elif kind == "hecate":
            detector = sb.hecate_detector(name, handle, src_spacing_um=float(row["pixel_size_um"]), **common)
        else:
            detector = sb.studio_detector(name, handle, **common)
        out.append(detector)
    return out


# ------------------------------------------------------------------------------------------
# One target
# ------------------------------------------------------------------------------------------


def _slim(model: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in model.items() if key != "measured"}


def census_target(row, target, study, perturbations, settings, args, footprints) -> dict[str, Any]:
    """What each model could score on a target, and which z arms it can take, with no inference."""
    opened = open_target(target, args.data_root, with_stack=row["id"] not in footprints)
    contexts = {entry["model"]: int(entry["context_px"]) for entry in row["models"]}
    block = max(settings.block_px(row["pixel_size_um"]), max(contexts.values()))
    boxes = crops_of(opened, perturbations, max(contexts.values()), settings, study["crops"])
    reads: dict[str, list[dict[str, Any]]] = {name: [] for name in contexts}
    windows = {int(side): 0 for side in settings.window_px}
    for crop in boxes:
        bounds = crop["bounds"]
        if row["id"] in footprints:
            valid = footprints[row["id"]][bounds[0] : bounds[1], bounds[2] : bounds[3]]
        else:
            valid = opened["read"](bounds).max(axis=0) > 0
        region = valid if crop["region"] is None else crop["region"]
        for side in windows:
            windows[side] += len(sb.select_windows(valid, side, settings.max_windows))
        for name, context in contexts.items():
            reads[name].append(sb.census_crop(
                valid, region, perturbations, context, settings, ink=crop["ink"], block_px=block,
                origin=(bounds[0], bounds[2]), raster_width=opened["raster"][1],
            ))
    models: dict[str, Any] = {}
    for name, parts in reads.items():
        pooled = sb.pool(parts)
        counts = sb.support_counts(pooled, settings)
        enough, short = sb.evaluable(counts, settings)
        without: dict[str, int] = {}
        for part in parts:
            for arm, lost in part["without_context"].items():
                without[arm] = without.get(arm, 0) + lost
        models[name] = {
            "context_px": contexts[name],
            "upper_bound_on_the_support": counts,
            "interior_px": int(pooled["interior_px"]),
            "could_be_scored": enough,
            "short_of": short,
            "region_px_left_without_context_by_each_arm": without,
        }
    depth = opened["depth"] if opened["depth"] is not None else target["source"].get("depth")
    return {
        "role": row["role"],
        "raster": list(opened["raster"]),
        "depth": depth,
        "crops": [list(crop["bounds"]) for crop in boxes],
        "bootstrap_block_px": block,
        "on_sheet_windows_found": windows,
        "models": models,
        "z_arms": None if depth is None else sb.z_eligibility(study, list(contexts), perturbations, int(depth), row["pixel_size_um"]),
    }


def run_target(row, target, study, perturbations, settings, detectors, args, run_dir: Path, salt: int) -> dict[str, Any]:
    """Every read of one target, scored, with its scramble arm and its verdict."""
    opened = open_target(target, args.data_root)
    arms = [p for p in perturbations if p.reads(row["id"])]
    context = max(d.context_px for d in detectors)
    block = max(settings.block_px(row["pixel_size_um"]), context)
    reads: dict[str, list[dict[str, Any]]] = {d.name: [] for d in detectors}
    windows: dict[int, list[np.ndarray]] = {int(side): [] for side in settings.window_px}
    boxes = crops_of(opened, arms, context, settings, study["crops"])
    for index, crop in enumerate(boxes):
        bounds = crop["bounds"]
        stack = opened["read"](bounds)
        valid = stack.max(axis=0) > 0

        def keep(model: str, arm: str, probability: np.ndarray, index: int = index) -> None:
            if not args.no_maps:
                baseline.save_tiff(run_dir / "pred" / row["id"] / f"crop{index}" / f"{model}__{arm}.tif", probability)

        part = sb.run_crop(
            stack, valid, detectors, arms, settings, region=crop["region"], ink=crop["ink"], block_px=block,
            origin=(bounds[0], bounds[2]), raster_width=opened["raster"][1], on_map=keep,
            log=lambda line, index=index: print(f"[p1] {row['id']} crop {index}: {line}", flush=True),
        )
        for name, read in part.items():
            reads[name].append(read)
        for side, kept in windows.items():
            for top, left in sb.select_windows(valid, side, settings.max_windows - len(kept)):
                kept.append(stack[:, top : top + side, left : left + side].copy())
    models = {
        detector.name: sb.evaluate_model(reads[detector.name], arms, settings, salt=salt + 2 * position)
        for position, detector in enumerate(detectors)
    }
    for entry in row["models"]:
        models[entry["model"]]["seen_in_training"] = entry["seen_in_training"]
    scramble: dict[str, Any] = {}
    sides = sorted(windows)
    for side in sides:
        using = [d for d in detectors if sb.window_side_for(d, sides, settings) == side]
        if using and windows[side] and any(p.on_windows for p in arms):
            run = sb.run_windows(windows[side], using, arms, settings, log=lambda line: print(f"[p1] {row['id']}: {line}", flush=True))
            scramble[str(side)] = sb.scramble_arm_verdict(run, arms, study["reference_detector"], settings)
    return {
        "role": row["role"],
        "scroll": row["scroll"],
        "raster": list(opened["raster"]),
        "depth": opened["depth"],
        "crops": [list(crop["bounds"]) for crop in boxes],
        "bootstrap_block_px": block,
        "z_arms": sb.z_eligibility(study, [d.name for d in detectors], arms, int(opened["depth"]), row["pixel_size_um"]),
        "models": models,
        "scramble": scramble,
        "verdict": sb.target_verdict(models, reference=study["reference_detector"]),
    }


def print_hypotheses(hypotheses: dict[str, Any]) -> None:
    print("PLANNING HYPOTHESES: DESCRIPTIVE. Measured quantities beside the draft's thresholds; nothing is confirmed or denied.", flush=True)
    for name in sb.HYPOTHESES:
        rows = hypotheses[name]["rows"]
        print(f"  {name}: {len(rows)} rows", flush=True)
        for row in rows:
            where = " ".join(str(row[key]) for key in ("target", "model", "arm") if key in row)
            extra = f" [{row['decision']}, surrogate valid: {row['surrogate_valid']}]" if "decision" in row else ""
            print(f"    {where}: {row['what']} = {row['value']} {row['p05_p95']} (the draft asks for {row['the_draft_asks_for']}){extra}", flush=True)


def build_report_zip(run_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as bundle:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                bundle.write(path, f"{run_dir.name}/{path.relative_to(run_dir).as_posix()}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    study = sb.load_study(_repo(args.study))
    registry = dm.load_diverse_registry(_repo(study["registry"]))
    custom_unets = _parse_custom_unets(args.custom_unet)
    if custom_unets:
        import copy

        study = copy.deepcopy(study)
        registry = copy.deepcopy(registry)
        for cname in custom_unets:
            study["models"][cname] = {"kind": "unet", "context_px": 384, "input_depth": 17}
            study["training_exposure"]["models"][cname] = {
                "seen": [],
                "list_is_documented": False,
                "basis": "custom checkpoint supplied via --custom-unet",
            }
            registry.setdefault("models", {})[cname] = {"kind": "unet", "source": "custom_unet"}
    settings = sb.Settings.from_study(study)
    if args.report_all or args.fast:
        from dataclasses import replace

        settings = replace(settings, warn_only_floors=True)
    selected_arms = _names(args.arms)
    if args.fast and selected_arms is None:
        known_arms = {p["id"] for p in study["perturbations"]}
        selected_arms = [a for a in FAST_ARMS if a in known_arms]
    try:
        plan = sb.build_plan(
            study, registry, targets=_names(args.targets), models=_names(args.models),
            perturbations=selected_arms, without_arms=args.without_arm,
            skip_unbuilt=bool(args.skip_unbuilt or args.fast),
        )
    except sb.StressError as error:
        raise SystemExit(f"REFUSED: {error}") from error
    perturbations = sb.parse_perturbations(plan["perturbations"])
    plan["resampling_calibration"] = sb.resampling_calibration(perturbations, settings)["largest_gap_between_a_sham_and_any_turn_or_shear"]
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    by_id = {target["id"]: target for target in study["targets"]}
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")
    run_id = baseline.validate_run_id(args.run_id or f"p1-stress-{'census' if args.census else 'audit'}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    out_root = args.out_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    started_utc, wall_start = datetime.now(UTC).isoformat(), time.perf_counter()
    if args.census:
        footprints = {}
        for pair in args.census_valid:
            name, _, path = pair.partition("=")
            footprints[name] = np.load(path) > 0
        baseline.check_target_free_space_before_mkdir([out_root], args.min_free_gb)
        run_dir.mkdir(parents=True, exist_ok=False)
        census = {
            "run_id": run_id, **plan, "started_utc": started_utc,
            "targets_census": {
                row["id"]: census_target(row, by_id[row["id"]], study, [p for p in perturbations if p.reads(row["id"])], settings, args, footprints)
                for row in plan["targets"]
            },
        }
        stage1.write_json(run_dir / "census.json", census)
        for name, row in census["targets_census"].items():
            for model, counts in row["models"].items():
                print(f"[census] {name} {model}: {counts['upper_bound_on_the_support']} could_be_scored={counts['could_be_scored']} {counts['short_of']}", flush=True)
            print(f"[census] {name} z arms: {row['z_arms']}", flush=True)
        return 0
    if plan["not_built"]:
        raise SystemExit(
            "REFUSED: the study declares arms this runner does not build: "
            + "; ".join(f"{name} ({why})" for name, why in plan["not_built"].items())
            + ". Name each with --without-arm to run without it; nothing is skipped silently."
        )
    if args.device != "cpu":
        baseline.check_workstation_guard()
    import torch

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("The stress audit requires a CUDA GPU (or pass --device cpu to run on CPU).")
    baseline.check_target_free_space_before_mkdir([out_root, args.checkpoint_dir.resolve()], args.min_free_gb)
    run_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if use_cuda else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    args.checkpoint_dir.resolve().mkdir(parents=True, exist_ok=True)
    needed = sorted({entry["model"] for row in plan["targets"] for entry in row["models"]})
    loaded = load_models(needed, study, registry, args, device, custom_unets=custom_unets)
    targets: dict[str, Any] = {}
    for position, row in enumerate(plan["targets"]):
        tick = time.perf_counter()
        detectors = detectors_for(row, study, loaded, args, device)
        targets[row["id"]] = run_target(row, by_id[row["id"]], study, perturbations, settings, detectors, args, run_dir, salt=100 * position)
        targets[row["id"]]["seconds"] = round(time.perf_counter() - tick, 1)
        if use_cuda:
            torch.cuda.empty_cache()
    hypotheses = sb.describe_hypotheses(targets, study, perturbations, settings)
    model_receipts: dict[str, Any] = {}
    for name in needed:
        if name == study["reference_detector"]:
            model_receipts[name] = {"kind": "reference", "total_params": 0, "trainable_params": 0, "frozen_params": 0}
            continue
        handle = loaded.get(name)
        if isinstance(handle, dict) and "model" in handle:
            net = handle["model"]
            params = list(net.parameters()) if hasattr(net, "parameters") else []
            total_p = sum(int(p.numel()) for p in params)
            train_p = sum(int(p.numel()) for p in params if getattr(p, "requires_grad", False))
            model_receipts[name] = {
                "kind": study["models"][name]["kind"],
                "checkpoint_path": (handle.get("record") or {}).get("path"),
                "checkpoint_sha256": (handle.get("record") or {}).get("sha256"),
                "total_params": total_p,
                "trainable_params": train_p,
                "frozen_params": total_p - train_p,
                "info": handle.get("info"),
            }
        else:
            model_receipts[name] = {"kind": study["models"][name]["kind"]}
    summary = {
        "run_id": run_id,
        **plan,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "platform": platform.platform(),
        "started_utc": started_utc,
        "resampling_calibration_table": sb.resampling_calibration(perturbations, settings),
        "targets_measured": {name: {**result, "models": {model: _slim(row) for model, row in result["models"].items()}} for name, result in targets.items()},
        "standing": "EXPLORATORY and DESCRIPTIVE. No registered verdict: the registered P1-01 run is on hold.",
        "hypotheses": hypotheses,
        "finished_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": round(time.perf_counter() - wall_start, 1),
    }
    receipt = {
        "schema": "vesuvius_p1_benchmark_receipt_v1",
        "run_id": run_id,
        "started_utc": started_utc,
        "finished_utc": summary["finished_utc"],
        "wall_seconds": summary["wall_seconds"],
        "device": "cuda" if use_cuda else "cpu",
        "gpu": summary["gpu"],
        "seed": int(args.seed),
        "fast": bool(args.fast),
        "report_all": bool(args.report_all or args.fast),
        "skip_unbuilt": bool(args.skip_unbuilt or args.fast),
        "warn_only_floors": bool(settings.warn_only_floors),
        "refused_scrolls": plan["refused_scrolls"],
        "refused_volumes": plan["refused_volumes"],
        "models": model_receipts,
        "targets": [row["id"] for row in plan["targets"]],
        "arms": [p.id for p in perturbations],
        "summary_path": str(run_dir / "summary.json"),
    }
    stage1.write_json(run_dir / "summary.json", summary)
    stage1.write_json(run_dir / "benchmark_receipt.json", receipt)
    build_report_zip(run_dir, out_root / f"{run_id}_report.zip")
    print("=" * 96, flush=True)
    print(f"[P1-01 STRESS AUDIT, {sb.STATUS}, DESCRIPTIVE, NO REGISTERED VERDICT] {run_id}", flush=True)
    for name, result in targets.items():
        print(f"  {name} ({result['role']}): {result['verdict']}", flush=True)
        for model, row in result["models"].items():
            line = f"    {model} [{row.get('seen_in_training')}]: {row['status']} {'; '.join(row['why'])}"
            native = row["cells"].get(sb.identity_of(perturbations).id, {})
            if "auc" in native:
                line += f" identity AUC={native['auc']['value']}"
            print(line, flush=True)
    print_hypotheses(hypotheses)
    print(f"[REPORT ZIP] {out_root / f'{run_id}_report.zip'}", flush=True)
    print("=" * 96, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
