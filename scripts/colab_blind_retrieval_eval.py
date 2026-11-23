"""Blind Known-Writing Retrieval Benchmark Runner (Colab GPU + local CPU ``--dry-run``).

Runs the **EXACT** Step 3A/3B hunter **100% blind** (zero reference-mesh or ink-label input
during HerculeX unwrapping, Stage A 17-layer screening, or Stage B multi-family ranking), PLUS
runs a deterministic seeded sample of Stage A *rejected* pieces through Stage B to measure what
Stage A misses.

Preflight (BEFORE opening CT or running GPU):
  1. Verifies the sibling-frozen evaluation spec (``FREEZE.json``) and frozen reference manifest.
  2. Verifies code identity (``approved_code_sha256``, ``--expected-commit``, and clean committed
     git checkout on live runs).
  3. Verifies effective target, protocol settings, cohort ordering, geometry thresholds, all named
     reference segment identities, and all pinned archived comparator TIFF checksums.
  4. Enforces run-directory immutability via ``run_binding.json`` (refusing to overwrite a prior
     scored run or ``blind_key.json``) while permitting verified mesh-export reuse via
     ``--reuse-export-dir``.

ONLY AFTER all blind unwrapping and candidate ranking finish does Phase 2 download the pinned
reference meshes & ink/supervision Zarr labels and stream projections piece-by-piece into fixed
reference canvases (bounding peak host RAM) to compute:
  1. Dense D1 HerculeX-vs-published recovery across unique U5 reference pixels.
  2. Named-patch P1 sparse label metrics across all 5 U5 patches (unique reference pixels).
  3. R1 adversarial+positive ranker controls, independently labeled writing recall & AUROC (kept
     strictly separate from published-model proxy positives), pure-blind shortlist recovery at
     the actual hunt budget, opposite-face directionality FPR, and 24-layer clean-air FPR.
  4. A **100% unmarked** grayscale blinded review pack (eligible positive/negative truth classes
     only, per-segment quotas, deduplicated 3D physical locations, separate sealed ``blind_key.json``
     + SHA-256 ``blind_commitment.json``) ready for two committed independent readers (B1).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import colab_blackwell_baseline as baseline
    import colab_hunt_scroll as hunt_runner

    from vesuvius_lab import (
        benchmark,
        blind_review,
        deep_verify,
        diverse_models,
        hunt_state,
        hunter,
        metrics,
        registration,
        retrieval_eval,
        storage,
        tifxyz,
    )
    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import flat_inference as fi
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/colab_blind_retrieval_eval.py` from the repo root after "
        "`pip install --no-deps -e .`\n"
        f"({exc})"
    ) from exc

S3_OPTIONS = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}
DEFAULT_COHORT_SORT_ORDER = "locked_core_cm2_desc_then_nominal_desc_then_piece_asc"
DEFAULT_PHERC0841_V3_SPEC = Path("configs/evals/pherc0841_u5_v3/spec.json")
LEGACY_PHERC0841_V2_SPEC = Path("configs/evals/pherc0841_u5_blind_retrieval_spec.json")
_SCORED_RUN_SENTINELS = (
    "retrieval_summary.json",
    "blind_key.json",
    "blind_commitment.json",
    "blinded_review.zip",
)


def _normalize_dash_value_args(argv: list[str] | None, flags: tuple[str, ...]) -> list[str]:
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
        default="PHerc0841",
        help="Development or frozen-holdout scroll ID (default: PHerc0841; PHerc1447 requires target-specific --freeze-manifest and --eval-spec)",
    )
    p.add_argument("--volume-id", default=None, help="Optional volume ID override")
    p.add_argument("--volume-uri", default=None, help="Optional S3 OME-Zarr URI override")
    p.add_argument("--pixel-size-um", type=float, default=None, help="Optional voxel spacing override")
    p.add_argument(
        "--z-center",
        type=int,
        default=None,
        help="Target native Z center for single HerculeX unit (default: 15616 on PHerc0841 U5)",
    )
    p.add_argument("--unit-rows", type=int, default=12)
    p.add_argument("--normal-convention", choices=("col_cross_row", "row_cross_col"), default="col_cross_row")
    p.add_argument("--benchmark-manifest", type=Path, default=Path("configs/benchmarks/cross_scroll_v2/manifest.json"))
    p.add_argument(
        "--freeze-manifest",
        type=Path,
        default=None,
        help="Required verified target-specific manifest with committed FREEZE.json when targeting sealed holdout scroll PHerc1447",
    )
    p.add_argument(
        "--eval-spec",
        type=Path,
        default=None,
        help="Pre-registered frozen pass/fail spec JSON (auto-loads configs/evals/pherc0841_u5_v3/spec.json on PHerc0841)",
    )
    p.add_argument(
        "--expected-commit",
        default=None,
        help="Optional 40-hex git commit SHA required before opening CT",
    )
    p.add_argument(
        "--expected-spec-sha256",
        default=None,
        help="Optional 64-hex canonical SHA-256 required for --eval-spec",
    )
    p.add_argument(
        "--expected-freeze-digest",
        default=None,
        help="Optional 64-hex FREEZE.json digest required for --eval-spec",
    )
    p.add_argument(
        "--published-pred-dir",
        type=Path,
        default=None,
        help="Directory with archived published-surface forward TIFFs (REQUIRED when eval spec pins archived_published_predictions)",
    )
    p.add_argument(
        "--z-range",
        default=None,
        help="Optional 'z0,z1' native voxel Z band (must match frozen eval spec when a spec is active)",
    )
    p.add_argument(
        "--cohort-sort-order",
        choices=(
            DEFAULT_COHORT_SORT_ORDER,
            "nominal_readable_cm2_desc_then_locked_core_desc_then_piece_asc",
        ),
        default=DEFAULT_COHORT_SORT_ORDER,
        help="Deterministic blind Stage A piece ordering before taking Top-N",
    )
    p.add_argument("--diverse-registry", type=Path, default=Path("configs/models/diverse_ensemble_v1.json"))
    p.add_argument("--herculex-root", type=Path, default=Path("/content/HerculeX"))
    p.add_argument("--herculex-data", type=Path, default=Path("/content/herculex_retrieval_data"))
    p.add_argument(
        "--reuse-export-dir",
        type=Path,
        default=None,
        help="Optional independently verified HerculeX unit export directory (fit/unit_export_done.json + meshes/) to reuse in a fresh run_dir",
    )
    p.add_argument("--no-auto-fix-nvrtc", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    p.add_argument("--ct-cache-dir", type=Path, default=Path("/content/ct_cache"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--min-piece-area-cm2", type=float, default=1.0)
    p.add_argument(
        "--min-overlap-piece-area-cm2",
        type=float,
        default=0.10,
        help="Minimum piece area (cm^2) included in post-hoc 3D-bbox overlap discovery across the entire unit",
    )
    p.add_argument("--max-screen-pieces", type=int, default=80)
    p.add_argument("--top-k-deep", type=int, default=10)
    p.add_argument(
        "--rejected-sample-k",
        type=int,
        default=10,
        help="Seeded random sample size of Stage A rejected pieces sent to Stage B to measure misses",
    )
    p.add_argument("--rejected-seed", type=int, default=20261123)
    p.add_argument("--depth-shifts", default="-2,0,2")
    p.add_argument(
        "--include-v8in",
        action="store_true",
        help="Run zero-exposure ink_8um_v8in as a separate diagnostic (never mixed into primary Family A U-Net ranking)",
    )
    p.add_argument(
        "--include-hecate-diagnostic",
        action="store_true",
        help="Run hecate_9_6um strictly quarantined as exposed_dev_diagnostic_only (NEVER used in primary ranking)",
    )
    p.add_argument("--no-v8in", action="store_true", help="Deprecated no-op (v8in is diagnostic opt-in)")
    p.add_argument("--no-hecate", action="store_true", help="Deprecated no-op (hecate is quarantined opt-in)")
    p.add_argument(
        "--include-studio",
        action="store_true",
        help="Include studio_softloss_20261023 as separate diagnostic (strictly blocked on PHerc0841)",
    )
    p.add_argument("--v8in-stride", type=int, default=32)
    p.add_argument("--hecate-stride", type=int, default=32)
    p.add_argument("--hecate-batch-size", type=int, default=32)
    p.add_argument("--studio-stride", type=int, default=48)
    p.add_argument("--studio-batch-size", type=int, default=8)
    p.add_argument("--prefetch-workers", type=int, default=cs.DEFAULT_PREFETCH_WORKERS)
    p.add_argument("--panel-px", type=int, default=512)
    p.add_argument("--blind-seed", type=int, default=None)
    p.add_argument("--max-ref-distance-vox", type=float, default=8.0)
    p.add_argument("--max-cell-spread", type=float, default=4.0)
    p.add_argument("--min-free-gb", type=float, default=15.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--zip", action="store_true")
    return p.parse_args(_normalize_dash_value_args(argv, ("--depth-shifts",)))


def _parse_z_range(
    raw: str | None, eval_spec: dict[str, Any] | None, scroll_id: str
) -> tuple[float, float] | None:
    if raw:
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"--z-range must be 'z0,z1', got {raw!r}")
        z0, z1 = float(parts[0]), float(parts[1])
        if z0 >= z1:
            raise ValueError(f"--z-range requires z0 < z1, got {z0}, {z1}")
        return (z0, z1)
    if eval_spec is not None:
        zr = eval_spec.get("u5_z_range") or (eval_spec.get("target") or {}).get("u5_z_range")
        if isinstance(zr, list) and len(zr) == 2:
            return (float(zr[0]), float(zr[1]))
    if str(scroll_id) == "PHerc0841":
        return (14208.0, 17024.0)
    return None


def _resolve_eval_spec(
    args: argparse.Namespace, scroll_id: str
) -> tuple[Path | None, dict[str, Any] | None, str | None, str | None]:
    spec_path = args.eval_spec
    if spec_path is None and str(scroll_id) == "PHerc0841":
        if DEFAULT_PHERC0841_V3_SPEC.is_file():
            spec_path = DEFAULT_PHERC0841_V3_SPEC
        elif LEGACY_PHERC0841_V2_SPEC.is_file():
            spec_path = LEGACY_PHERC0841_V2_SPEC
    if spec_path is None:
        return None, None, None, None
    bundle = retrieval_eval.load_verified_eval_spec_bundle(spec_path, require_freeze=True)
    if (
        args.expected_spec_sha256
        and bundle["spec_sha256"].lower() != str(args.expected_spec_sha256).strip().lower()
    ):
        raise ValueError(
            f"eval_spec sha256 {bundle['spec_sha256']} != --expected-spec-sha256 {args.expected_spec_sha256}"
        )
    if (
        args.expected_freeze_digest
        and str(bundle["freeze_digest"] or "").lower()
        != str(args.expected_freeze_digest).strip().lower()
    ):
        raise ValueError(
            f"eval_spec freeze_digest {bundle['freeze_digest']} != "
            f"--expected-freeze-digest {args.expected_freeze_digest}"
        )
    return spec_path, bundle["spec"], bundle["spec_sha256"], bundle["freeze_digest"]


def _loaded_module_paths() -> dict[str, str]:
    return {
        "src/vesuvius_lab/benchmark.py": benchmark.__file__,
        "src/vesuvius_lab/blind_review.py": blind_review.__file__,
        "src/vesuvius_lab/ct_sampling.py": cs.__file__,
        "src/vesuvius_lab/deep_verify.py": deep_verify.__file__,
        "src/vesuvius_lab/diverse_models.py": diverse_models.__file__,
        "src/vesuvius_lab/flat_inference.py": fi.__file__,
        "src/vesuvius_lab/hunt_state.py": hunt_state.__file__,
        "src/vesuvius_lab/hunter.py": hunter.__file__,
        "src/vesuvius_lab/metrics.py": metrics.__file__,
        "src/vesuvius_lab/registration.py": registration.__file__,
        "src/vesuvius_lab/retrieval_eval.py": retrieval_eval.__file__,
        "src/vesuvius_lab/tifxyz.py": tifxyz.__file__,
        "scripts/colab_blackwell_baseline.py": baseline.__file__,
        "scripts/colab_blind_retrieval_eval.py": __file__,
        "scripts/colab_hunt_scroll.py": hunt_runner.__file__,
    }


def _sort_exported_pieces(
    exported: list[dict[str, Any]], sort_order: str
) -> list[dict[str, Any]]:
    rows = [dict(e) for e in exported]
    if sort_order == "nominal_readable_cm2_desc_then_locked_core_desc_then_piece_asc":
        rows.sort(
            key=lambda e: (
                -float(e.get("nominal_readable_cm2", e.get("approx_area_cm2", 0.0))),
                -float(e.get("locked_core_cm2", 0.0)),
                str(e["piece"]),
            )
        )
    else:
        rows.sort(
            key=lambda e: (
                -float(e.get("locked_core_cm2", 0.0)),
                -float(e.get("nominal_readable_cm2", e.get("approx_area_cm2", 0.0))),
                str(e["piece"]),
            )
        )
    return rows


def load_verified_reused_export(
    reuse_export_dir: Path,
    *,
    sample_id: str,
    volume_id: str,
    expected_unit: str | None = None,
    sort_order: str = DEFAULT_COHORT_SORT_ORDER,
) -> tuple[str, list[dict[str, Any]], str]:
    """Load and cryptographically verify an archived HerculeX unit export without sharing ``run_dir``."""
    root = Path(reuse_export_dir).resolve()
    marker = root / "fit" / "unit_export_done.json"
    if not marker.is_file():
        alt = root / "unit_export_done.json"
        if alt.is_file():
            marker = alt
        else:
            raise ValueError(f"Reused export marker unit_export_done.json not found under {root}")
    marker_sha = deep_verify.sha256_file(marker)
    data = benchmark.load_json_strict(marker)
    if (
        data.get("sample_id") != sample_id
        or data.get("volume_id") != volume_id
    ):
        raise ValueError(
            f"Reused export {marker} targets ({data.get('sample_id')}, {data.get('volume_id')}), "
            f"expected ({sample_id}, {volume_id})"
        )
    unit_name = str(data.get("unit") or "")
    if not unit_name or (expected_unit is not None and unit_name != str(expected_unit)):
        raise ValueError(
            f"Reused export {marker} unit={unit_name!r}, expected {expected_unit!r}"
        )
    pieces = data.get("pieces")
    if not isinstance(pieces, list) or not pieces:
        raise ValueError(f"Reused export {marker} lists no pieces")

    verified_pieces: list[dict[str, Any]] = []
    for entry in pieces:
        pname = str(entry.get("piece") or "")
        expected_sha = str(entry.get("content_sha256") or "").lower()
        if not pname or not expected_sha:
            raise ValueError(f"Reused export entry missing piece name or content_sha256: {entry}")
        candidates = [
            root / "meshes" / "sampling" / pname,
            root / "sampling" / pname,
            Path(str(entry.get("folder", ""))),
        ]
        pdir = next((c for c in candidates if c.is_dir() and (c / "meta.json").is_file()), None)
        if pdir is None:
            raise ValueError(f"Reused export piece folder for {pname!r} not found under {root}")
        loaded = tifxyz.load_verified(pdir, tifxyz.folder_sha256(pdir))
        if loaded.content_sha256.lower() != expected_sha:
            raise ValueError(
                f"Reused export mesh SHA-256 mismatch for {pname}: "
                f"got {loaded.content_sha256}, expected {expected_sha}"
            )
        verified_pieces.append({**entry, "folder": str(pdir.resolve())})
    return unit_name, _sort_exported_pieces(verified_pieces, sort_order), marker_sha


def guard_and_bind_run_dir(
    run_dir: Path, binding_payload: dict[str, Any], *, resume: bool
) -> Path:
    """Bind a scoring attempt immutably to its protocol & refuse overwriting scored runs."""
    run_dir = Path(run_dir).resolve()
    existing_sentinels = [name for name in _SCORED_RUN_SENTINELS if (run_dir / name).exists()]
    if existing_sentinels:
        raise ValueError(
            f"Refusing to overwrite completed/sealed scoring artifacts {existing_sentinels} "
            f"in {run_dir}; choose a fresh --run-id"
        )
    binding_path = run_dir / "run_binding.json"
    if binding_path.exists():
        if not resume:
            raise ValueError(
                f"{run_dir} already contains run_binding.json; pass --resume to continue the same "
                "bound run or choose a fresh --run-id"
            )
        prev = benchmark.load_json_strict(binding_path)
        if prev != binding_payload:
            raise ValueError(
                f"Cannot --resume {run_dir}: existing run_binding.json differs from current "
                "protocol/spec/code binding; use a fresh --run-id"
            )
        return binding_path
    run_dir.mkdir(parents=True, exist_ok=True)
    return hunt_state.atomic_write_json(binding_path, binding_payload)


def build_retrieval_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate frozen spec, manifest, code identity, comparators, and build plan (zero torch/S3)."""
    if int(args.prefetch_workers) < 1:
        raise ValueError("--prefetch-workers must be >= 1")
    if int(args.max_screen_pieces) < 1 or int(args.top_k_deep) < 1:
        raise ValueError("--max-screen-pieces and --top-k-deep must be >= 1")
    if int(args.rejected_sample_k) < 0:
        raise ValueError("--rejected-sample-k must be >= 0")

    spec_path, eval_spec, spec_sha256, eval_freeze_digest = _resolve_eval_spec(args, args.scroll)
    target = retrieval_eval.resolve_retrieval_target(
        args.scroll,
        volume_id=args.volume_id,
        volume_uri=args.volume_uri,
        pixel_size_um=args.pixel_size_um,
        freeze_manifest_path=args.freeze_manifest,
        eval_spec_path=spec_path,
    )
    z_center = args.z_center if args.z_center is not None else target.get("default_z_center")
    shifts = deep_verify.parse_int_list(args.depth_shifts)
    u5_z_range = _parse_z_range(args.z_range, eval_spec, target["sample_id"])

    # Primary ranking uses zero-exposure Family A U-Net ONLY (no geometric Hecate degradation!)
    primary_models = ["argus_v3", "argus_v3_ik_clean", "unet_family_mean"]
    diagnostic_models: list[str] = []
    if args.include_v8in and not args.no_v8in:
        diagnostic_models.append("ink_8um_v8in")
    if args.include_hecate_diagnostic and not args.no_hecate:
        diagnostic_models.append("hecate_9_6um")
    if args.include_studio:
        diagnostic_models.append("studio_softloss_20261023")

    all_models = [*primary_models, *diagnostic_models]
    exposures = retrieval_eval.classify_model_exposures(all_models, target["sample_id"])
    div_reg = diverse_models.load_diverse_registry(args.diverse_registry)
    for m in diagnostic_models:
        diverse_models.get_model_spec(
            div_reg, m, allow_optional_verifiers=(target["sample_id"] != "PHerc0841")
        )
    for m in ("argus_v3", "argus_v3_ik_clean"):
        diverse_models.get_model_spec(div_reg, m, allow_optional_verifiers=False)

    manifest_path = args.freeze_manifest if args.freeze_manifest is not None else args.benchmark_manifest
    if not manifest_path.is_file():
        raise ValueError(f"Frozen benchmark/reference manifest not found: {manifest_path}")
    _, manifest_freeze = benchmark.load_frozen_manifest(manifest_path)
    ref_specs = retrieval_eval.load_manifest_reference_specs(manifest_path, target["sample_id"])
    if not ref_specs:
        raise ValueError(
            f"Manifest {manifest_path} contains zero reference segments for {target['sample_id']}"
        )

    effective_settings = {
        "z_center": z_center,
        "unit_rows": int(args.unit_rows),
        "u5_z_range": list(u5_z_range) if u5_z_range is not None else None,
        "normal_convention": args.normal_convention,
        "pixel_convention": "node",
        "cohort_sort_order": args.cohort_sort_order,
        "max_ref_distance_vox": float(args.max_ref_distance_vox),
        "max_cell_spread": float(args.max_cell_spread),
        "min_piece_area_cm2": float(args.min_piece_area_cm2),
        "min_overlap_piece_area_cm2": float(args.min_overlap_piece_area_cm2),
        "max_screen_pieces": int(args.max_screen_pieces),
        "top_k_deep": int(args.top_k_deep),
        "rejected_sample_k": int(args.rejected_sample_k),
        "rejected_seed": int(args.rejected_seed),
        "depth_shifts_vox": shifts,
        "primary_models": primary_models,
        "diagnostic_models": diagnostic_models,
    }

    binding_checks: dict[str, Any] = {"verified_references": [], "verified_comparators": {}}
    code_identity: dict[str, Any] = {"git": None, "code_sha256": {}}
    if eval_spec is not None and spec_path is not None:
        binding_checks = retrieval_eval.validate_eval_spec_binding(
            eval_spec,
            target=target,
            effective_settings=effective_settings,
            manifest_freeze=manifest_freeze,
            ref_specs=ref_specs,
            published_pred_dir=args.published_pred_dir,
        )
        code_identity = retrieval_eval.verify_retrieval_code_identity(
            spec_path,
            eval_spec=eval_spec,
            expected_paths=_loaded_module_paths() if not args.dry_run else None,
            expected_commit=args.expected_commit,
            require_committed_git=(not args.dry_run),
        )
    elif args.expected_commit is not None:
        code_identity = retrieval_eval.verify_retrieval_code_identity(
            manifest_path,
            expected_paths=_loaded_module_paths() if not args.dry_run else None,
            expected_commit=args.expected_commit,
            require_committed_git=(not args.dry_run),
        )

    return {
        "mode": "blind_retrieval_eval_dry_run" if args.dry_run else "blind_retrieval_eval",
        "target": target,
        "z_center": z_center,
        "u5_z_range": list(u5_z_range) if u5_z_range is not None else None,
        "published_pred_dir": str(args.published_pred_dir) if args.published_pred_dir is not None else None,
        "reuse_export_dir": str(args.reuse_export_dir) if args.reuse_export_dir is not None else None,
        "unit_rows": int(args.unit_rows),
        "normal_convention": args.normal_convention,
        "pixel_convention": "node",
        "cohort_sort_order": args.cohort_sort_order,
        "max_ref_distance_vox": float(args.max_ref_distance_vox),
        "max_cell_spread": float(args.max_cell_spread),
        "manifest_path": str(manifest_path),
        "manifest_freeze_digest": manifest_freeze["freeze_digest"],
        "eval_spec": (
            {
                "path": str(spec_path),
                "spec_id": eval_spec.get("spec_id") if eval_spec else None,
                "sha256": spec_sha256,
                "freeze_digest": eval_freeze_digest,
            }
            if spec_path is not None
            else None
        ),
        "verified_references": binding_checks["verified_references"],
        "verified_comparators": binding_checks["verified_comparators"],
        "code_identity": {
            "git": code_identity.get("git"),
            "tracked_files_hashed": len(code_identity.get("code_sha256") or {}),
        },
        "blind_contract": {
            "reference_used_during_unwrapping": False,
            "reference_used_during_stage_a": False,
            "reference_used_during_stage_b": False,
            "post_hoc_gt_projection_only": True,
            "pure_blind_top_n_separate_from_post_hoc_overlap": True,
            "opposite_back_face_measures_direction_sensitivity_only": True,
            "written_side_blank_fpr_measured_on_scroll": False,
            "primary_ranking_zero_exposure_unet_only": True,
            "blind_review_panels_unmarked_grayscale": True,
            "streaming_reference_canvas_host_ram_bounded": True,
        },
        "stage_a_models": ["argus_v3", "argus_v3_ik_clean"],
        "primary_models": primary_models,
        "diagnostic_models": diagnostic_models,
        "quarantined_diagnostic_models": (
            {"hecate_9_6um": "exposed_dev_diagnostic_only"}
            if "hecate_9_6um" in diagnostic_models
            else {}
        ),
        "stage_b_models": all_models,
        "model_exposure": exposures,
        "depth_shifts_vox": shifts,
        "min_piece_area_cm2": float(args.min_piece_area_cm2),
        "max_screen_pieces": int(args.max_screen_pieces),
        "min_overlap_piece_area_cm2": float(args.min_overlap_piece_area_cm2),
        "top_k_deep": int(args.top_k_deep),
        "rejected_sample_k": int(args.rejected_sample_k),
        "rejected_seed": int(args.rejected_seed),
        "prefetch_workers": int(args.prefetch_workers),
        "post_hoc_reference_segments": [s.get("long_id") or s.get("segment_id") for s in ref_specs],
        "resume": bool(args.resume),
    }


def _download_post_hoc_references(
    ref_specs: list[dict[str, Any]],
    cache_root: Path,
    *,
    target_volume_id: str | None = None,
    published_pred_dir: Path | None = None,
    expected_published_sha256s: dict[str, str] | None = None,
) -> list[retrieval_eval.ReferenceSegmentGT]:
    """Download post-hoc reference meshes & ink/supervision Zarr labels (called ONLY after blind hunt)."""
    import s3fs

    fs = s3fs.S3FileSystem(**S3_OPTIONS)
    cache_root.mkdir(parents=True, exist_ok=True)
    refs: list[retrieval_eval.ReferenceSegmentGT] = []
    for seg in ref_specs:
        long_id = str(seg.get("long_id") or seg["segment_id"])
        seg_short = str(seg.get("segment_id") or long_id.split("-", 1)[0])
        sample_id = str(seg["sample_id"])
        volume_id = str(seg.get("volume_id") or target_volume_id or "")
        mesh_dir = cache_root / long_id / "mesh"
        if not (mesh_dir / "meta.json").is_file():
            mesh_dir.mkdir(parents=True, exist_ok=True)
            s3_mesh_prefix = f"vesuvius-challenge-open-data/{sample_id}/segments/{long_id}/mesh"
            mesh_entries = fs.ls(s3_mesh_prefix, detail=True)
            s3_mesh_subdir = retrieval_eval.select_reference_mesh_subdir(mesh_entries, volume_id)
            for item in fs.ls(s3_mesh_subdir, detail=True):
                if item.get("type") != "file":
                    continue
                remote_path = str(item["name"])
                fname = remote_path.rsplit("/", 1)[-1]
                if fname:
                    fs.get_file(remote_path, str(mesh_dir / fname))
            if not (mesh_dir / "meta.json").is_file():
                raise RuntimeError(
                    f"Downloaded reference mesh dir {s3_mesh_subdir!r} is missing meta.json"
                )
        ref_mesh = tifxyz.read_tifxyz(mesh_dir)
        pub_preds = (
            retrieval_eval.load_published_predictions_dir(
                published_pred_dir,
                sample_id=sample_id,
                segment_short_id=seg_short,
                models=("argus_v3", "argus_v3_ik_clean"),
                expected_sha256s=expected_published_sha256s,
            )
            if published_pred_dir is not None
            else None
        )
        sv_shape = seg.get("surface_volume_shape_zyx")
        if isinstance(sv_shape, (list, tuple)) and len(sv_shape) == 3:
            native_hw = (int(sv_shape[1]), int(sv_shape[2]))
        elif pub_preds:
            first_pub = next(iter(pub_preds.values()))
            native_hw = (int(first_pub.shape[0]), int(first_pub.shape[1]))
        else:
            native_hw = ref_mesh.pixel_shape

        labels_info = seg.get("labels") or {}
        labels_uri = str(labels_info.get("uri", "")).rstrip("/")
        lvl = str((labels_info.get("inventory") or {}).get("level", "2"))
        ink_cache = cache_root / long_id / f"ink_L{lvl}.npy"
        sup_cache = cache_root / long_id / f"sup_L{lvl}.npy"
        if ink_cache.is_file() and sup_cache.is_file():
            ink_lvl = np.load(ink_cache)
            sup_lvl = np.load(sup_cache)
        else:
            ink_lvl = np.asarray(baseline.open_s3_array(f"{labels_uri}/inklabels.zarr", lvl)[:]) > 0
            sup_lvl = np.asarray(baseline.open_s3_array(f"{labels_uri}/supervision.zarr", lvl)[:]) > 0
            np.save(ink_cache, ink_lvl)
            np.save(sup_cache, sup_lvl)

        ink_hw = fi.resample_nearest(ink_lvl.astype(np.uint8), native_hw) > 0
        sup_hw = fi.resample_nearest(sup_lvl.astype(np.uint8), native_hw) > 0
        refs.append(
            retrieval_eval.ReferenceSegmentGT(
                segment_id=long_id,
                mesh=ref_mesh,
                ink_mask_hw=ink_hw,
                supervision_mask_hw=sup_hw,
                published_pred_hw=pub_preds,
            )
        )
    return refs


def _require_zarr_v3() -> str:
    """Fail fast before HerculeX if Zarr v3 is unavailable for sharded label reading."""
    import zarr

    ver = str(getattr(zarr, "__version__", "0"))
    try:
        major = int(ver.split(".", 1)[0])
    except ValueError:
        major = 0
    if major < 3:
        raise SystemExit(
            f"Blind retrieval requires zarr >= 3 for sharded Zarr v3 ink/supervision labels "
            f"(found zarr {ver}); install with `pip install 'zarr>=3'`."
        )
    return ver


def _window_centroid_xyz(
    mesh: tifxyz.Tifxyz, y0: int, x0: int, sz: int
) -> list[float] | None:
    gs = float(mesh.stride)
    gh_m, gw_m = mesh.grid_shape
    gr0 = max(0, min(gh_m - 1, int(y0 // gs)))
    gr1 = max(gr0 + 1, min(gh_m, int((y0 + sz) // gs) + 1))
    gc0 = max(0, min(gw_m - 1, int(x0 // gs)))
    gc1 = max(gc0 + 1, min(gw_m, int((x0 + sz) // gs) + 1))
    sub_v = mesh.valid[gr0:gr1, gc0:gc1]
    if not sub_v.any():
        return None
    pts = mesh.xyz[:, gr0:gr1, gc0:gc1][:, sub_v]
    return [round(float(v), 2) for v in pts.mean(axis=1)]


def _resize_crop_for_panel(prob_crop: np.ndarray, mask_crop: np.ndarray, panel_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Shrink candidate window crops immediately to ``panel_px x panel_px`` (~256 KB) to bound RAM."""
    p = np.asarray(prob_crop, dtype=np.float32)
    m = np.asarray(mask_crop, dtype=bool)
    if p.shape == (panel_px, panel_px):
        return np.clip(p, 0.0, 1.0).astype(np.float16), m.copy()
    p_rs = np.asarray(
        Image.fromarray(p, mode="F").resize((panel_px, panel_px), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    m_rs = (
        np.asarray(
            Image.fromarray(m.astype(np.uint8) * 255, mode="L").resize(
                (panel_px, panel_px), Image.Resampling.NEAREST
            )
        )
        > 0
    )
    return np.clip(p_rs, 0.0, 1.0).astype(np.float16), m_rs


def _box_iou(a_y0: int, a_x0: int, a_sz: int, b_y0: int, b_x0: int, b_sz: int) -> float:
    iy0, ix0 = max(a_y0, b_y0), max(a_x0, b_x0)
    iy1, ix1 = min(a_y0 + a_sz, b_y0 + b_sz), min(a_x0 + a_sz, b_x0 + b_sz)
    inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
    union = a_sz * a_sz + b_sz * b_sz - inter
    return float(inter / union) if union > 0 else 0.0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_retrieval_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    baseline.check_workstation_guard()
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")
    _require_zarr_v3()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Blind retrieval benchmark requires a CUDA GPU.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)
    target = plan["target"]
    um = float(target["pixel_size_um"])
    shifts = list(plan["depth_shifts_vox"])
    z_target = plan["z_center"]

    # Run deterministic CPU adversarial+positive ranker control self-check BEFORE opening CT!
    null_gate = retrieval_eval.verify_ranker_null_gate(max_score=15.0, pixel_size_um=um)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    run_id = baseline.validate_run_id(
        args.run_id or f"blind-retrieval-{target['sample_id']}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )
    out_root = args.out_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    ckpt_dir = args.checkpoint_dir.resolve()
    baseline.check_target_free_space_before_mkdir(
        [out_root, ckpt_dir, args.herculex_data.resolve()], args.min_free_gb
    )

    _spec_path, eval_spec, spec_sha256, eval_freeze_digest = _resolve_eval_spec(
        args, target["sample_id"]
    )
    u5_z_range = _parse_z_range(args.z_range, eval_spec, target["sample_id"])
    expected_unit = (eval_spec.get("target") or {}).get("unit") if eval_spec else None

    reused_export_info: tuple[str, list[dict[str, Any]], str] | None = None
    if args.reuse_export_dir is not None:
        reused_export_info = load_verified_reused_export(
            args.reuse_export_dir,
            sample_id=target["sample_id"],
            volume_id=target["volume_id"],
            expected_unit=expected_unit,
            sort_order=args.cohort_sort_order,
        )

    binding_payload = {
        "schema": "blind_retrieval_run_binding_v1",
        "scroll_id": target["sample_id"],
        "volume_id": target["volume_id"],
        "z_center": z_target,
        "u5_z_range": list(u5_z_range) if u5_z_range is not None else None,
        "eval_spec_id": eval_spec.get("spec_id") if eval_spec else None,
        "eval_spec_sha256": spec_sha256,
        "eval_freeze_digest": eval_freeze_digest,
        "manifest_freeze_digest": plan["manifest_freeze_digest"],
        "git_commit_sha": (plan["code_identity"].get("git") or {}).get("head"),
        "cohort_sort_order": args.cohort_sort_order,
        "max_ref_distance_vox": float(args.max_ref_distance_vox),
        "max_cell_spread": float(args.max_cell_spread),
        "min_piece_area_cm2": float(args.min_piece_area_cm2),
        "min_overlap_piece_area_cm2": float(args.min_overlap_piece_area_cm2),
        "max_screen_pieces": int(args.max_screen_pieces),
        "top_k_deep": int(args.top_k_deep),
        "rejected_sample_k": int(args.rejected_sample_k),
        "rejected_seed": int(args.rejected_seed),
        "depth_shifts_vox": shifts,
        "primary_models": plan["primary_models"],
        "diagnostic_models": plan["diagnostic_models"],
        "verified_comparators": plan["verified_comparators"],
        "reused_export_marker_sha256": reused_export_info[2] if reused_export_info else None,
    }
    guard_and_bind_run_dir(run_dir, binding_payload, resume=bool(args.resume))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()

    print(
        f"[retrieval] BLIND PHASE START: {target['sample_id']} ({target['volume_id']}, {um} um) | "
        f"z_center={z_target} | models={plan['stage_b_models']} | GPU={live_gpu} | "
        f"ranker_ctrl_ok={null_gate['passed']}",
        flush=True,
    )

    # ======================================================================================
    # PHASE 1: 100% BLIND UNWRAPPING, STAGE A SCREEN, REJECT SAMPLING, AND STAGE B RANKING
    # (Zero reference-mesh or label access anywhere in Phase 1!)
    # ======================================================================================
    ct = cs.open_s3_volume(
        f"{target['uri'].rstrip('/')}/0",
        S3_OPTIONS,
        cache_dir=args.ct_cache_dir.resolve() / target["sample_id"],
        max_cached_chunks=1024,
        prefetch_workers=args.prefetch_workers,
    )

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
        checkpoint_sha256s[name] = str(ck_spec.get("sha256") or deep_verify.sha256_file(ck))
        entry = baseline.load_model(name, ck, bench_manifest, model_args, device)
        entry["batch_size"] = max(1, min(32, (unet_base_batch * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict"] = baseline.make_predict(entry, device, tta=1)
        unet_models[name] = entry

    v8in_model = None
    if "ink_8um_v8in" in plan["diagnostic_models"]:
        v8_spec = diverse_models.get_model_spec(div_reg, "ink_8um_v8in")
        v8_ck = diverse_models.fetch_verified_checkpoint(v8_spec, ckpt_dir / "v8in")
        checkpoint_sha256s["ink_8um_v8in"] = str(v8_spec["sha256"])
        v8in_model = diverse_models.load_v8in(v8_ck, device=device)

    hecate_model = None
    if "hecate_9_6um" in plan["diagnostic_models"]:
        hc_spec = diverse_models.get_model_spec(div_reg, "hecate_9_6um")
        hc_ck = diverse_models.fetch_verified_checkpoint(hc_spec, ckpt_dir / "hecate")
        checkpoint_sha256s["hecate_9_6um"] = str(hc_spec["sha256"])
        hecate_model = diverse_models.load_hecate(hc_ck, device=device)

    studio_model = None
    if "studio_softloss_20261023" in plan["diagnostic_models"]:
        st_spec = diverse_models.get_model_spec(
            div_reg,
            "studio_softloss_20261023",
            allow_optional_verifiers=(target["sample_id"] != "PHerc0841"),
        )
        st_ck = diverse_models.fetch_verified_checkpoint(st_spec, ckpt_dir / "studio_softloss")
        checkpoint_sha256s["studio_softloss_20261023"] = str(st_spec["sha256"])
        studio_model = diverse_models.load_studio_softloss(st_ck, device=device)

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
            "stage": "B_retrieval_unet_primary",
            "scorer_version": hunter.RANKER_SCORER_VERSION,
            "support_rule_version": hunter.SUPPORT_RULE_VERSION,
            "scroll": target["sample_id"],
            "volume": target["volume_id"],
            "shifts": shifts,
            "primary_models": plan["primary_models"],
            "diagnostic_models": plan["diagnostic_models"],
        }
    )
    store = hunt_state.StageCheckpointStore(
        run_dir, stage_a_fingerprint=stage_a_fp, stage_b_fingerprint=stage_b_fp
    )
    if reused_export_info is not None:
        unit_name, exported, _ = reused_export_info
        print(
            f"[retrieval] Reusing verified HerculeX export: unit={unit_name} ({len(exported)} pieces, "
            f"order={args.cohort_sort_order})",
            flush=True,
        )
    else:
        unit_name, exported_raw, _ = hunt_runner._run_herculex_unit(
            args, target, run_dir, z_target, args.herculex_data.resolve(), store
        )
        exported = _sort_exported_pieces(exported_raw, args.cohort_sort_order)

    eligible = [
        e for e in exported if e.get("nominal_readable_cm2", e["approx_area_cm2"]) >= args.min_piece_area_cm2
    ][: args.max_screen_pieces]
    all_overlap_pool = [
        e
        for e in exported
        if e.get("nominal_readable_cm2", e["approx_area_cm2"]) >= args.min_overlap_piece_area_cm2
    ]

    max_shift = max(abs(s) for s in shifts)
    total_depth = 24 + 2 * max_shift
    offsets_all = tuple(i - (total_depth - 1) / 2.0 for i in range(total_depth))
    stage_a_start = max_shift + fi.center_window_start(24, 17)
    offsets_stage_a = offsets_all[stage_a_start : stage_a_start + 17]
    pap_a0 = 9 - fi.center_window_start(24, 17)
    pap_a1 = 15 - fi.center_window_start(24, 17)
    offsets_air_neg = tuple(i - 11.5 - 20.0 for i in range(24))
    offsets_air_pos = tuple(i - 11.5 + 20.0 for i in range(24))
    ref_pixel_shift = 0 if 0 in shifts else min(shifts, key=lambda s: (abs(s), s))

    def _sample_piece(entry: dict[str, Any], offsets: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray] | None:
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
        valid = patch.valid & measured.all(axis=0)
        stack[:, ~valid] = 0
        return stack, valid

    def _run_unet_models(stack: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        sub17 = stack if stack.shape[0] == 17 else diverse_models.select_central_layers(stack, 17, reverse=False)
        fwd_m, rev_m = {}, {}
        for mname, entry in unet_models.items():
            maps, _ = fi.sliding_window_predict(
                sub17,
                entry["predict"],
                patch_size=entry["patch_size"],
                stride=entry["stride"],
                batch_size=entry["batch_size"],
                reverse=True,
                workers=unet_workers,
            )
            fwd_m[mname] = maps["forward"]
            rev_m[mname] = maps["reverse"]
        return fwd_m, rev_m

    def _run_primary_and_diagnostics_dual(
        sub24: np.ndarray, valid_mask: np.ndarray, eval_mask: np.ndarray
    ) -> dict[str, Any]:
        """Run zero-exposure Family A U-Net primary + optional quarantined diagnostics (never mixed!)."""
        fwd_u, rev_u = _run_unet_models(sub24)
        u_pos = np.mean(list(fwd_u.values()), axis=0, dtype=np.float32)
        u_neg = np.mean(list(rev_u.values()), axis=0, dtype=np.float32)
        fam_pos: dict[str, np.ndarray] = {"unet": u_pos}
        fam_neg: dict[str, np.ndarray] = {"unet": u_neg}
        model_fwd: dict[str, np.ndarray] = {**fwd_u, "unet_family_mean": u_pos}
        model_rev: dict[str, np.ndarray] = {**rev_u, "unet_family_mean": u_neg}
        supports_fwd: dict[str, np.ndarray] = {k: eval_mask.copy() for k in model_fwd}
        supports_rev: dict[str, np.ndarray] = {k: eval_mask.copy() for k in model_rev}

        if v8in_model is not None:
            v8_p, v8_cov_p = diverse_models.predict_v8in(
                v8in_model,
                sub24,
                valid_mask=valid_mask,
                eval_mask=eval_mask,
                reverse=False,
                stride=args.v8in_stride,
                batch_size=16,
            )
            v8_n, v8_cov_n = diverse_models.predict_v8in(
                v8in_model,
                sub24,
                valid_mask=valid_mask,
                eval_mask=eval_mask,
                reverse=True,
                stride=args.v8in_stride,
                batch_size=16,
            )
            model_fwd["ink_8um_v8in"], model_rev["ink_8um_v8in"] = v8_p, v8_n
            supports_fwd["ink_8um_v8in"] = np.asarray(v8_cov_p, dtype=bool) & eval_mask
            supports_rev["ink_8um_v8in"] = np.asarray(v8_cov_n, dtype=bool) & eval_mask

        if hecate_model is not None:
            hc_p_raw, hc_cov_p = diverse_models.predict_hecate(
                hecate_model,
                sub24,
                src_spacing_um=um,
                valid_mask=valid_mask,
                eval_mask=eval_mask,
                reverse=False,
                stride=args.hecate_stride,
                batch_size=args.hecate_batch_size,
                precision="bf16",
            )
            hc_n_raw, hc_cov_n = diverse_models.predict_hecate(
                hecate_model,
                sub24,
                src_spacing_um=um,
                valid_mask=valid_mask,
                eval_mask=eval_mask,
                reverse=True,
                stride=args.hecate_stride,
                batch_size=args.hecate_batch_size,
                precision="bf16",
            )
            model_fwd["hecate_9_6um"], model_rev["hecate_9_6um"] = hc_p_raw, hc_n_raw
            supports_fwd["hecate_9_6um"] = np.asarray(hc_cov_p, dtype=bool) & eval_mask
            supports_rev["hecate_9_6um"] = np.asarray(hc_cov_n, dtype=bool) & eval_mask

        if studio_model is not None:
            st_p, st_cov_p = diverse_models.predict_studio_softloss(
                studio_model,
                sub24,
                valid_mask=valid_mask,
                eval_mask=eval_mask,
                reverse=False,
                stride=args.studio_stride,
                batch_size=args.studio_batch_size,
                precision="bf16",
            )
            st_n, st_cov_n = diverse_models.predict_studio_softloss(
                studio_model,
                sub24,
                valid_mask=valid_mask,
                eval_mask=eval_mask,
                reverse=True,
                stride=args.studio_stride,
                batch_size=args.studio_batch_size,
                precision="bf16",
            )
            model_fwd["studio_softloss_20261023"], model_rev["studio_softloss_20261023"] = st_p, st_n
            supports_fwd["studio_softloss_20261023"] = np.asarray(st_cov_p, dtype=bool) & eval_mask
            supports_rev["studio_softloss_20261023"] = np.asarray(st_cov_n, dtype=bool) & eval_mask

        primary_support = eval_mask.copy()
        cons_pos = hunter.cross_architecture_consensus(
            fam_pos, opposite_maps=fam_neg, valid=primary_support
        )["directional"].astype(np.float32, copy=False)
        cons_neg = hunter.cross_architecture_consensus(
            fam_neg, opposite_maps=fam_pos, valid=primary_support
        )["directional"].astype(np.float32, copy=False)
        return {
            "fam_pos": fam_pos,
            "fam_neg": fam_neg,
            "model_fwd": model_fwd,
            "model_rev": model_rev,
            "supports_fwd": supports_fwd,
            "supports_rev": supports_rev,
            "common_support": primary_support,
            "cons_pos": cons_pos,
            "cons_neg": cons_neg,
        }

    # Stage A pure-blind screen on top max_screen_pieces
    screen_scores: list[dict[str, Any]] = []
    stage_a_windows: list[dict[str, Any]] = []
    screened_meta_by_piece: dict[str, dict[str, Any]] = {}
    stage_a_papyrus_by_piece: dict[str, np.ndarray] = {}
    skipped_stage_a_pieces: list[dict[str, Any]] = []
    for idx, entry in enumerate(eligible):
        pname = entry["piece"]
        sampled = _sample_piece(entry, offsets_stage_a)
        if sampled is None:
            skipped_stage_a_pieces.append({"piece": pname, "reason": "low_valid_surface"})
            continue
        stack17, valid17 = sampled
        papyrus = hunter.papyrus_continuity_mask(stack17[pap_a0:pap_a1], valid17)
        if float(papyrus.mean()) < 0.10:
            skipped_stage_a_pieces.append({"piece": pname, "reason": "low_papyrus_continuity"})
            continue
        screened_meta_by_piece[pname] = dict(entry)
        stage_a_papyrus_by_piece[pname] = papyrus
        fwd_u, rev_u = _run_unet_models(stack17)
        del stack17
        u_pos = np.mean(list(fwd_u.values()), axis=0, dtype=np.float32)
        u_neg = np.mean(list(rev_u.values()), axis=0, dtype=np.float32)
        c_pos = hunter.rank_piece_candidates(
            pname,
            "+n",
            {"unet": u_pos},
            {"unet": u_neg},
            papyrus,
            pixel_size_um=um,
            target_area_cm2=1.0,
            max_candidates=2,
        )
        c_neg = hunter.rank_piece_candidates(
            pname,
            "-n",
            {"unet": u_neg},
            {"unet": u_pos},
            papyrus,
            pixel_size_um=um,
            target_area_cm2=1.0,
            max_candidates=2,
        )
        best_a = max([c.score for c in (*c_pos, *c_neg)], default=0.0)
        screen_scores.append({"piece": pname, "stage_a_score": float(best_a)})
        for c in (*c_pos, *c_neg):
            d = c.to_dict()
            d["eval_support_px"] = int(papyrus[c.y0 : c.y0 + c.size_px, c.x0 : c.x0 + c.size_px].sum())
            stage_a_windows.append(d)
        print(f"  [Blind Stage A {idx+1}/{len(eligible)}] {pname:18s} | score={best_a:5.1f}", flush=True)

    screen_scores.sort(key=lambda r: (-r["stage_a_score"], r["piece"]))
    promoted_names = [r["piece"] for r in screen_scores[: args.top_k_deep]]
    reject_info = retrieval_eval.sample_stage_a_rejects(
        screen_scores, promoted_names, sample_k=args.rejected_sample_k, seed=args.rejected_seed
    )
    eval_queue = [
        *[(p, "promoted") for p in promoted_names],
        *[(p, "rejected_sample") for p in reject_info["sampled_pieces"]],
    ]

    entry_by_name = {e["piece"]: e for e in exported}
    stage_b_promoted_windows: list[dict[str, Any]] = []
    stage_b_rejected_windows: list[dict[str, Any]] = []
    stage_b_windows_by_piece: dict[str, list[dict[str, Any]]] = {}
    # Bounded pure-blind cache holds ONLY promoted + rejected_sample pieces (<= 20 pieces!)
    pure_blind_maps_cache: dict[str, dict[str, Any]] = {}

    def _run_piece_stage_b(
        pname: str, entry: dict[str, Any], bucket: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Run deterministic zero-exposure Family A U-Net 3-shift + clean-air Stage B on one piece."""
        sampled = _sample_piece(entry, offsets_all)
        if sampled is None:
            return [], None
        stack, valid = sampled
        air_candidates: list[tuple[int, np.ndarray, np.ndarray]] = []
        for a_shift, a_offsets in ((-20, offsets_air_neg), (20, offsets_air_pos)):
            a_sampled = _sample_piece(entry, a_offsets)
            if a_sampled is not None:
                air_candidates.append((a_shift, a_sampled[0], a_sampled[1]))
        air_sel = retrieval_eval.select_clean_air_stack(
            air_candidates, max_air_ct=72, min_air_px=1000
        )
        del air_candidates
        print(
            f"\n[retrieval] [Stage B ({bucket})] {unit_name}/{pname} | "
            f"air_shift={air_sel['shift_vox']} ({air_sel['clean_air_px']} clean 24-layer px)",
            flush=True,
        )

        shift_maps: dict[int, dict[str, Any]] = {}
        ref_model_fwd: dict[str, np.ndarray] = {}
        ref_model_rev: dict[str, np.ndarray] = {}
        ref_supports_fwd: dict[str, np.ndarray] = {}
        ref_supports_rev: dict[str, np.ndarray] = {}
        piece_hits: list[dict[str, Any]] = []

        for shift in shifts:
            z0 = max_shift + shift
            sub24 = stack[z0 : z0 + 24]
            papyrus_s = hunter.papyrus_continuity_mask(sub24[9:15], valid)
            if float(papyrus_s.mean()) < 0.05:
                continue

            res = _run_primary_and_diagnostics_dual(sub24, valid, papyrus_s)
            common_support = res["common_support"]
            shift_maps[int(shift)] = {
                "cons_pos": res["cons_pos"].astype(np.float16, copy=False),
                "cons_neg": res["cons_neg"].astype(np.float16, copy=False),
                "common_support": common_support,
            }
            if int(shift) == ref_pixel_shift:
                ref_model_fwd = {k: v.astype(np.float16, copy=False) for k, v in res["model_fwd"].items()}
                ref_model_rev = {k: v.astype(np.float16, copy=False) for k, v in res["model_rev"].items()}
                ref_supports_fwd = res["supports_fwd"]
                ref_supports_rev = res["supports_rev"]

            for face, f_fwd, f_opp in (
                ("+n", res["fam_pos"], res["fam_neg"]),
                ("-n", res["fam_neg"], res["fam_pos"]),
            ):
                hits = hunter.rank_piece_candidates(
                    pname,
                    f"{face}@dz{shift:+d}",
                    f_fwd,
                    f_opp,
                    common_support,
                    pixel_size_um=um,
                    target_area_cm2=1.0,
                    max_candidates=6,
                )
                for h_cand in hits:
                    d = h_cand.to_dict()
                    d["unit"] = unit_name
                    d["bucket"] = bucket
                    d["depth_shift_vox"] = int(shift)
                    d["candidate_id"] = f"{unit_name}_{pname}_{face}_dz{shift:+d}_y{h_cand.y0}_x{h_cand.x0}"
                    piece_hits.append(d)

        del stack
        air_res = (
            _run_primary_and_diagnostics_dual(air_sel["stack"], air_sel["valid"], air_sel["air_mask"])
            if air_sel["found"] and air_sel["stack"] is not None and air_sel["valid"] is not None
            else None
        )
        pmaps = (
            {
                "bucket": bucket,
                "shift_maps": shift_maps,
                "model_fwd": ref_model_fwd,
                "model_rev": ref_model_rev,
                "model_supports_fwd": ref_supports_fwd,
                "model_supports_rev": ref_supports_rev,
                "air_shift_vox": air_sel["shift_vox"],
                "air_per_shift_clean_px": air_sel["per_shift_clean_air_px"],
                "air_model_fwd": (
                    {k: v.astype(np.float16, copy=False) for k, v in air_res["model_fwd"].items()}
                    if air_res is not None
                    else {}
                ),
                "air_model_rev": (
                    {k: v.astype(np.float16, copy=False) for k, v in air_res["model_rev"].items()}
                    if air_res is not None
                    else {}
                ),
                "air_supports_fwd": air_res["supports_fwd"] if air_res is not None else {},
                "air_supports_rev": air_res["supports_rev"] if air_res is not None else {},
                "air_common_support": (
                    air_res["common_support"] if air_res is not None else np.zeros_like(valid)
                ),
                "air_cons_pos": (
                    air_res["cons_pos"].astype(np.float16, copy=False) if air_res is not None else None
                ),
                "air_cons_neg": (
                    air_res["cons_neg"].astype(np.float16, copy=False) if air_res is not None else None
                ),
            }
            if shift_maps
            else None
        )
        stage_b_windows_by_piece[pname] = piece_hits
        return piece_hits, pmaps

    for pname, bucket in eval_queue:
        hits, pmaps = _run_piece_stage_b(pname, entry_by_name[pname], bucket)
        if pmaps is not None:
            pure_blind_maps_cache[pname] = pmaps
        if bucket == "promoted":
            stage_b_promoted_windows.extend(hits)
        else:
            stage_b_rejected_windows.extend(hits)

    # ======================================================================================
    # PHASE 2: STREAMING POST-HOC REFERENCE PROJECTION, BOUNDED HOST RAM, D1, NAMED-PATCH P1,
    #          R1 (SEPARATE HUMAN LABELS VS PROXY + BLIND SHORTLIST), AND VERIFIABLE B1 PACK
    # ======================================================================================
    expected_pub_shas = (
        ((eval_spec or {}).get("archived_published_predictions") or {}).get("files_sha256")
        if eval_spec is not None
        else None
    )
    manifest_path = args.freeze_manifest if args.freeze_manifest is not None else args.benchmark_manifest
    ref_specs = retrieval_eval.load_manifest_reference_specs(manifest_path, target["sample_id"])
    references = _download_post_hoc_references(
        ref_specs,
        run_dir / "post_hoc_refs",
        target_volume_id=target["volume_id"],
        published_pred_dir=args.published_pred_dir,
        expected_published_sha256s=expected_pub_shas,
    )

    def _annotate_piece_windows(
        windows: list[dict[str, Any]],
        *,
        pgt: dict[str, Any] | None,
        pub_prob: np.ndarray | None,
        eval_sup_by_shift: dict[int, np.ndarray] | None = None,
        fallback_sup: np.ndarray | None = None,
        mark_opposite_face_as_blank: bool = False,
    ) -> list[dict[str, Any]]:
        out_w: list[dict[str, Any]] = []
        for w in windows:
            w_shift = int(w.get("depth_shift_vox", ref_pixel_shift))
            eval_sup = (
                (eval_sup_by_shift or {}).get(w_shift)
                or (next(iter(eval_sup_by_shift.values())) if eval_sup_by_shift else None)
                or fallback_sup
            )
            if eval_sup is None:
                continue
            if pgt is None:
                sz = int(w["size_px"])
                ev_px = int(eval_sup[int(w["y0"]) : int(w["y0"]) + sz, int(w["x0"]) : int(w["x0"]) + sz].sum())
                gt_cls = {
                    "category": "unsupervised_or_off_reference",
                    "label_source": "unsupervised",
                    "window_px": sz * sz,
                    "evaluated_px": ev_px,
                    "matched_ref_px": 0,
                    "supervised_px": 0,
                    "ink_px": 0,
                    "blank_paper_px": 0,
                    "published_hi_px": 0,
                    "ink_frac_of_supervised": 0.0,
                    "supervised_coverage": 0.0,
                    "supervised_frac_of_window": 0.0,
                }
            else:
                gt_cls = retrieval_eval.classify_candidate_window(
                    int(w["y0"]),
                    int(w["x0"]),
                    int(w["size_px"]),
                    piece_gt=pgt,
                    eval_support_mask=eval_sup,
                    published_prob_hw=pub_prob,
                )
                face_base = str(w["face"]).split("@", 1)[0]
                if (
                    mark_opposite_face_as_blank
                    and pgt.get("normal_alignment_cosine") is not None
                    and face_base != str(pgt["aligned_face"])
                    and (gt_cls["supervised_px"] >= 1000 or gt_cls["matched_ref_px"] >= 1000)
                ):
                    gt_cls = {
                        **gt_cls,
                        "category": "opposite_back_face_control",
                        "label_source": "opposite_face_layer_reversal",
                        "original_aligned_category": gt_cls["category"],
                    }
            out_w.append({**w, "gt": gt_cls})
        return out_w

    # 2A. Project pure-blind screened pieces one-by-one (releasing non-matching projections immediately!)
    screened_pieces_report: list[dict[str, Any]] = []
    stage_a_annotated: list[dict[str, Any]] = []
    stage_b_promoted_annotated: list[dict[str, Any]] = []
    stage_b_rejected_annotated: list[dict[str, Any]] = []
    pure_blind_gt_cache: dict[str, dict[str, Any]] = {}

    stage_a_by_piece: dict[str, list[dict[str, Any]]] = {}
    for w in stage_a_windows:
        stage_a_by_piece.setdefault(str(w["piece"]), []).append(w)
    promoted_dedup = hunter.deduplicate_candidates_across_shifts(stage_b_promoted_windows, overlap_threshold=0.35)
    rejected_dedup = hunter.deduplicate_candidates_across_shifts(stage_b_rejected_windows, overlap_threshold=0.35)
    prom_by_piece: dict[str, list[dict[str, Any]]] = {}
    for w in promoted_dedup:
        prom_by_piece.setdefault(str(w["piece"]), []).append(w)
    rej_by_piece: dict[str, list[dict[str, Any]]] = {}
    for w in rejected_dedup:
        rej_by_piece.setdefault(str(w["piece"]), []).append(w)

    for pname, entry in screened_meta_by_piece.items():
        pmesh = tifxyz.read_tifxyz(Path(entry["folder"]))
        pgt = retrieval_eval.project_piece_to_reference_segments(
            pmesh,
            references,
            pixel_convention="node",
            normal_convention=args.normal_convention,
            max_distance_vox=args.max_ref_distance_vox,
            max_cell_spread=args.max_cell_spread,
            min_matched_px=1,
        )
        pub_prob = (
            retrieval_eval.project_published_predictions_to_piece(
                pgt, references, model_key="unet_family_mean"
            )
            if pgt is not None
            else None
        )
        stage_a_annotated.extend(
            _annotate_piece_windows(
                stage_a_by_piece.get(pname, []),
                pgt=pgt,
                pub_prob=pub_prob,
                fallback_sup=stage_a_papyrus_by_piece.get(pname),
            )
        )
        cached_pb = pure_blind_maps_cache.get(pname)
        shift_sups = (
            {s: blob["common_support"] for s, blob in cached_pb["shift_maps"].items()}
            if cached_pb is not None
            else None
        )
        if pname in prom_by_piece:
            stage_b_promoted_annotated.extend(
                _annotate_piece_windows(
                    prom_by_piece[pname],
                    pgt=pgt,
                    pub_prob=pub_prob,
                    eval_sup_by_shift=shift_sups,
                    mark_opposite_face_as_blank=True,
                )
            )
        if pname in rej_by_piece:
            stage_b_rejected_annotated.extend(
                _annotate_piece_windows(
                    rej_by_piece[pname],
                    pgt=pgt,
                    pub_prob=pub_prob,
                    eval_sup_by_shift=shift_sups,
                    mark_opposite_face_as_blank=True,
                )
            )
        ink_px = int(pgt["ink"].sum()) if pgt is not None else 0
        sup_px = int(pgt["supervised"].sum()) if pgt is not None else 0
        blank_px = int(pgt["blank_paper"].sum()) if pgt is not None else 0
        matched_px = int(pgt["matched"].sum()) if pgt is not None else 0
        screened_pieces_report.append(
            {
                **entry,
                "matched_segments": pgt["matched_segments"] if pgt is not None else [],
                "normal_alignment_cosine": pgt["normal_alignment_cosine"] if pgt is not None else None,
                "aligned_face": pgt["aligned_face"] if pgt is not None else "+n",
                "gt_matched_px": matched_px,
                "gt_supervised_px": sup_px,
                "gt_ink_px": ink_px,
                "gt_blank_px": blank_px,
                "has_known_writing": ink_px >= 200 and sup_px >= 1000,
            }
        )
        if pgt is not None and pname in pure_blind_maps_cache:
            pure_blind_gt_cache[pname] = pgt
        del pgt, pub_prob
    stage_a_papyrus_by_piece.clear()

    pure_blind_pixel_metrics = retrieval_eval.aggregate_aligned_pixel_metrics(
        plan["stage_b_models"], pure_blind_maps_cache, pure_blind_gt_cache
    )
    pure_blind_report = retrieval_eval.summarize_blind_retrieval(
        scroll_id=target["sample_id"],
        models=plan["stage_b_models"],
        pixel_size_um=um,
        screened_pieces=screened_pieces_report,
        promoted_piece_names=promoted_names,
        stage_a_windows=stage_a_annotated,
        stage_b_promoted_windows=stage_b_promoted_annotated,
        rejected_sample_info=reject_info,
        rejected_sample_windows=stage_b_rejected_annotated,
        per_model_pixel_metrics=pure_blind_pixel_metrics,
    )
    pure_blind_gt_cache.clear()

    # 2B. Streaming Post-hoc 3D-bbox discovery & bounded-RAM D1/P1/R1/B1 accumulation
    bbox_pad_vox = max(16.0, float(args.max_ref_distance_vox))
    bbox_candidates = retrieval_eval.find_3d_bbox_overlapping_pieces(
        all_overlap_pool, references, max_distance_vox=bbox_pad_vox
    )
    bbox_candidates.sort(key=lambda e: str(e["piece"]))
    print(
        f"\n[retrieval] Streaming post-hoc 3D-bbox scan: {len(bbox_candidates)}/{len(all_overlap_pool)} pieces "
        f"(>= {args.min_overlap_piece_area_cm2} cm^2, pad={bbox_pad_vox:.0f} vox) overlap reference bboxes",
        flush=True,
    )

    streaming_primary = retrieval_eval.StreamingReferenceEvaluator(
        plan["primary_models"], references, z_range=u5_z_range
    )
    streaming_diagnostics = (
        retrieval_eval.StreamingReferenceEvaluator(
            plan["diagnostic_models"], references, z_range=u5_z_range
        )
        if plan["diagnostic_models"]
        else None
    )

    promotion_score_cut = 15.0
    panel_px = int(args.panel_px)
    overlapping_labeled_pieces: list[dict[str, Any]] = []
    overlap_windows_annotated: list[dict[str, Any]] = []
    enumerated_scored_windows: list[dict[str, Any]] = []
    # Compact (~256 KB each!) pre-resized candidate panel pool for eligible writing windows ONLY
    eligible_panel_triples: list[dict[str, Any]] = []

    labeled_writing_total = 0
    labeled_writing_promoted = 0
    proxy_writing_total = 0
    proxy_writing_promoted = 0
    opposite_face_windows_total = 0
    opposite_face_windows_promoted = 0
    rejected_below_500_count = 0

    for entry in bbox_candidates:
        pname = str(entry["piece"])
        pmesh = tifxyz.read_tifxyz(Path(entry["folder"]))
        # Coarse node-level early exit + min_matched_px=500 releases non-overlapping projections immediately!
        pgt = retrieval_eval.project_piece_to_reference_segments(
            pmesh,
            references,
            pixel_convention="node",
            normal_convention=args.normal_convention,
            max_distance_vox=args.max_ref_distance_vox,
            max_cell_spread=args.max_cell_spread,
            min_matched_px=500,
        )
        if pgt is None:
            rejected_below_500_count += 1
            continue

        if pname in pure_blind_maps_cache:
            pmaps = pure_blind_maps_cache.pop(pname)
            p_raw_hits = stage_b_windows_by_piece.get(pname, [])
        else:
            p_raw_hits, pmaps = _run_piece_stage_b(pname, entry, "post_hoc_overlap_eval")
        if pmaps is None:
            del pgt
            continue

        pub_prob = retrieval_eval.project_published_predictions_to_piece(
            pgt, references, model_key="unet_family_mean"
        )
        streaming_primary.add_piece(pname, pmaps, pgt)
        if streaming_diagnostics is not None:
            streaming_diagnostics.add_piece(pname, pmaps, pgt)

        matched_px = int(pgt["matched"].sum())
        sup_px = int(pgt["supervised"].sum())
        ink_px = int(pgt["ink"].sum())
        blank_px = int(pgt["blank_paper"].sum())
        p_rec = {
            **entry,
            "in_pure_blind_top_n": pname in screened_meta_by_piece,
            "in_pure_blind_promoted": pname in promoted_names,
            "matched_segments": pgt["matched_segments"],
            "normal_alignment_cosine": pgt["normal_alignment_cosine"],
            "aligned_face": pgt["aligned_face"],
            "gt_matched_px": matched_px,
            "gt_supervised_px": sup_px,
            "gt_ink_px": ink_px,
            "gt_blank_px": blank_px,
            "has_known_writing": ink_px >= 200 and sup_px >= 1000,
        }
        overlapping_labeled_pieces.append(p_rec)

        shift_sups = {s: blob["common_support"] for s, blob in pmaps["shift_maps"].items()}
        p_dedup = hunter.deduplicate_candidates_across_shifts(p_raw_hits, overlap_threshold=0.35)
        p_ann = _annotate_piece_windows(
            p_dedup,
            pgt=pgt,
            pub_prob=pub_prob,
            eval_sup_by_shift=shift_sups,
            mark_opposite_face_as_blank=True,
        )
        overlap_windows_annotated.extend(p_ann)

        s0 = pmaps["shift_maps"].get(ref_pixel_shift) or next(iter(pmaps["shift_maps"].values()))
        aligned_face = str(pgt["aligned_face"])
        opp_face = "-n" if aligned_face == "+n" else "+n"
        fwd_wins = [w for w in p_ann if str(w["face"]).split("@", 1)[0] == aligned_face]
        opp_wins = [w for w in p_ann if str(w["face"]).split("@", 1)[0] == opp_face]

        grid_wins = retrieval_eval.enumerate_covered_writing_windows(
            pgt,
            s0["common_support"],
            pixel_size_um=um,
            published_prob_hw=pub_prob,
            target_area_cm2=1.0,
        )
        piece_panel_candidates: list[dict[str, Any]] = []
        for w in fwd_wins:
            w_cat = str((w.get("gt") or {}).get("category", ""))
            if w_cat in retrieval_eval.B1_ELIGIBLE_POSITIVE_CLASSES:
                piece_panel_candidates.append(
                    {
                        "y0": int(w["y0"]),
                        "x0": int(w["x0"]),
                        "size_px": int(w["size_px"]),
                        "face": str(w["face"]),
                        "depth_shift_vox": int(w.get("depth_shift_vox", ref_pixel_shift)),
                        "score": float(w["score"]),
                        "truth_subclass": w_cat,
                        "label_source": str(w["gt"].get("label_source", "unknown")),
                        "source_bucket": "overlap_writing",
                        "gt": dict(w["gt"]),
                    }
                )

        for gw in grid_wins:
            gy0, gx0, gsz = int(gw["y0"]), int(gw["x0"]), int(gw["size_px"])
            best_fwd = max(
                (
                    float(w["score"])
                    for w in fwd_wins
                    if _box_iou(gy0, gx0, gsz, int(w["y0"]), int(w["x0"]), int(w["size_px"])) >= 0.35
                ),
                default=0.0,
            )
            cat = str(gw["gt"]["category"])
            enumerated_scored_windows.append(
                {
                    "piece": pname,
                    "face": aligned_face,
                    "matched_segments": p_rec["matched_segments"],
                    **gw,
                    "labeled_support": {
                        "window_px": gw["gt"]["window_px"],
                        "evaluated_px": gw["gt"]["evaluated_px"],
                        "matched_ref_px": gw["gt"]["matched_ref_px"],
                        "supervised_px": gw["gt"]["supervised_px"],
                        "supervised_frac_of_window": gw["gt"]["supervised_frac_of_window"],
                        "ink_px": gw["gt"]["ink_px"],
                        "blank_paper_px": gw["gt"]["blank_paper_px"],
                        "published_hi_px": gw["gt"]["published_hi_px"],
                        "label_source": gw["gt"]["label_source"],
                    },
                    "score": best_fwd,
                }
            )
            if cat == "known_writing":
                labeled_writing_total += 1
                if best_fwd >= promotion_score_cut:
                    labeled_writing_promoted += 1
            elif cat == "published_writing_window":
                proxy_writing_total += 1
                if best_fwd >= promotion_score_cut:
                    proxy_writing_promoted += 1

            if cat in retrieval_eval.B1_ELIGIBLE_POSITIVE_CLASSES:
                piece_panel_candidates.append(
                    {
                        "y0": gy0,
                        "x0": gx0,
                        "size_px": gsz,
                        "face": f"{aligned_face}@dz{ref_pixel_shift:+d}",
                        "depth_shift_vox": ref_pixel_shift,
                        "score": best_fwd,
                        "truth_subclass": cat,
                        "label_source": str(gw["gt"].get("label_source", "unknown")),
                        "source_bucket": "whole_u5_writing",
                        "gt": dict(gw["gt"]),
                    }
                )

            if gw["gt"]["supervised_px"] >= 1000 or gw["gt"]["matched_ref_px"] >= 1000:
                best_opp = max(
                    (
                        float(w["score"])
                        for w in opp_wins
                        if _box_iou(gy0, gx0, gsz, int(w["y0"]), int(w["x0"]), int(w["size_px"])) >= 0.35
                    ),
                    default=0.0,
                )
                opposite_face_windows_total += 1
                if best_opp >= promotion_score_cut:
                    opposite_face_windows_promoted += 1
                enumerated_scored_windows.append(
                    {
                        "piece": pname,
                        "face": opp_face,
                        "matched_segments": p_rec["matched_segments"],
                        "y0": gy0,
                        "x0": gx0,
                        "size_px": gsz,
                        "score": best_opp,
                        "gt": {
                            **gw["gt"],
                            "category": "opposite_back_face_control",
                            "label_source": "opposite_face_layer_reversal",
                        },
                        "labeled_support": {
                            "window_px": gw["gt"]["window_px"],
                            "evaluated_px": gw["gt"]["evaluated_px"],
                            "matched_ref_px": gw["gt"]["matched_ref_px"],
                            "supervised_px": gw["gt"]["supervised_px"],
                            "supervised_frac_of_window": gw["gt"]["supervised_frac_of_window"],
                            "ink_px": gw["gt"]["ink_px"],
                            "blank_paper_px": gw["gt"]["blank_paper_px"],
                            "published_hi_px": gw["gt"]["published_hi_px"],
                            "label_source": "opposite_face_layer_reversal",
                        },
                    }
                )

        # Extract compact 512x512 panel crops for eligible aligned writing candidates BEFORE releasing pmaps!
        piece_panel_candidates.sort(
            key=lambda c: (0 if c["truth_subclass"] == "known_writing" else 1, -float(c["score"]))
        )
        kept_piece_boxes: list[tuple[int, int, int]] = []
        for cand in piece_panel_candidates:
            if len(kept_piece_boxes) >= 6:
                break
            cy0, cx0, csz = cand["y0"], cand["x0"], cand["size_px"]
            if any(_box_iou(cy0, cx0, csz, py0, px0, psz) >= 0.35 for py0, px0, psz in kept_piece_boxes):
                continue
            kept_piece_boxes.append((cy0, cx0, csz))
            w_shift = int(cand["depth_shift_vox"])
            s_blob = pmaps["shift_maps"].get(w_shift) or s0
            sl = (slice(cy0, cy0 + csz), slice(cx0, cx0 + csz))
            crop_mask = s_blob["common_support"][sl]
            cons_fwd = s_blob["cons_pos"] if aligned_face == "+n" else s_blob["cons_neg"]
            cons_opp = s_blob["cons_neg"] if aligned_face == "+n" else s_blob["cons_pos"]
            fwd_p_rs, mask_rs = _resize_crop_for_panel(cons_fwd[sl], crop_mask, panel_px)
            opp_p_rs, _ = _resize_crop_for_panel(cons_opp[sl], crop_mask, panel_px)

            air_crop_payload = None
            if pmaps["air_cons_pos"] is not None:
                air_hit = retrieval_eval.find_clean_air_crop(
                    pmaps["air_common_support"],
                    csz,
                    preferred_y0=cy0,
                    preferred_x0=cx0,
                    preferred_mask=crop_mask,
                    min_air_px=1000,
                    min_coverage_frac=0.50,
                )
                if air_hit is not None:
                    ay, ax, air_cmask = air_hit
                    air_cons = pmaps["air_cons_pos"] if aligned_face == "+n" else pmaps["air_cons_neg"]
                    air_sl = (slice(ay, ay + csz), slice(ax, ax + csz))
                    air_p_rs, air_m_rs = _resize_crop_for_panel(air_cons[air_sl], air_cmask, panel_px)
                    air_crop_payload = {
                        "prob_map": air_p_rs,
                        "shown_mask": air_m_rs,
                        "air_shift_vox": pmaps["air_shift_vox"],
                        "air_y0": ay,
                        "air_x0": ax,
                        "air_px": int(air_cmask.sum()),
                    }

            centroid_xyz = _window_centroid_xyz(pmesh, cy0, cx0, csz)
            primary_seg = p_rec["matched_segments"][0] if p_rec["matched_segments"] else "_unassigned"
            eligible_panel_triples.append(
                {
                    "piece": pname,
                    "face": cand["face"],
                    "y0": cy0,
                    "x0": cx0,
                    "size_px": csz,
                    "depth_shift_vox": w_shift,
                    "score": float(cand["score"]),
                    "truth_subclass": cand["truth_subclass"],
                    "label_source": cand["label_source"],
                    "source_bucket": cand["source_bucket"],
                    "primary_segment_id": primary_seg,
                    "matched_segments": list(p_rec["matched_segments"]),
                    "centroid_xyz_vox": centroid_xyz,
                    "fwd_prob": fwd_p_rs,
                    "opp_prob": opp_p_rs,
                    "shown_mask": mask_rs,
                    "air_crop": air_crop_payload,
                }
            )

        # Immediately release all full-resolution piece arrays so host RAM stays strictly bounded!
        del pgt, pub_prob, pmaps
        gc.collect()

    pure_blind_maps_cache.clear()
    ct_io_summary = ct.stats()
    ct.close()

    # Finalize unique-reference-pixel D1 & named-patch P1 from streaming canvases
    dense_report = streaming_primary.dense_report()
    per_patch_p1 = streaming_primary.per_patch_report()
    primary_air = streaming_primary.air_metrics()
    diag_air = streaming_diagnostics.air_metrics() if streaming_diagnostics is not None else {}
    diag_p1 = streaming_diagnostics.per_patch_report() if streaming_diagnostics is not None else None

    # R1: Keep independently labeled human inklabels STRICTLY SEPARATE from published-model proxies!
    auroc_labeled_vs_opposite = retrieval_eval.compute_window_auroc(
        enumerated_scored_windows,
        positive_categories=("known_writing",),
        negative_categories=("opposite_back_face_control",),
    )
    auroc_proxy_vs_opposite = retrieval_eval.compute_window_auroc(
        enumerated_scored_windows,
        positive_categories=("published_writing_window",),
        negative_categories=("opposite_back_face_control",),
    )
    opposite_face_fpr = (
        round(opposite_face_windows_promoted / opposite_face_windows_total, 6)
        if opposite_face_windows_total > 0
        else None
    )
    labeled_writing_recall = (
        round(labeled_writing_promoted / labeled_writing_total, 6)
        if labeled_writing_total > 0
        else None
    )
    proxy_writing_recall = (
        round(proxy_writing_promoted / proxy_writing_total, 6)
        if proxy_writing_total > 0
        else None
    )
    unet_air = (primary_air.get("unet_family_mean") or {}).get("aligned_forward") or {}
    measured_air_fpr = unet_air.get("air_fpr")
    measured_air_px = int(unet_air.get("evaluated_air_px") or 0)

    # Pure-blind shortlist metrics at the actual frozen Top-N -> Top-K hunt budget
    screened_labeled_pieces = [
        str(p["piece"]) for p in screened_pieces_report if bool(p.get("has_known_writing"))
    ]
    promoted_set = set(promoted_names)
    shortlist_labeled_pieces = [p for p in screened_labeled_pieces if p in promoted_set]
    shortlist_labeled_windows_promoted = sum(
        1
        for w in stage_b_promoted_annotated
        if (w.get("gt") or {}).get("category") == "known_writing"
        and float(w.get("score", 0.0)) >= promotion_score_cut
    )
    blind_shortlist_metrics = {
        "max_screen_pieces": int(args.max_screen_pieces),
        "top_k_deep": int(args.top_k_deep),
        "promotion_score_cut": promotion_score_cut,
        "screened_labeled_writing_pieces": len(screened_labeled_pieces),
        "screened_labeled_writing_piece_ids": screened_labeled_pieces,
        "shortlist_labeled_writing_pieces_promoted": len(shortlist_labeled_pieces),
        "shortlist_labeled_writing_piece_ids": shortlist_labeled_pieces,
        "shortlist_labeled_piece_recall": (
            round(len(shortlist_labeled_pieces) / len(screened_labeled_pieces), 6)
            if screened_labeled_pieces
            else None
        ),
        "shortlist_labeled_writing_windows_promoted_at_cutoff": shortlist_labeled_windows_promoted,
    }

    # Build >= 30 unmarked grayscale blind panels STRICTLY from eligible truth classes (ZERO
    # fallback to unsupervised or opposite-face candidates!), interleaved across named segments,
    # with 3D physical-location deduplication (>= 400 vox separation) for positive writing panels.
    def _interleave_triples(triples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_seg: dict[str, list[dict[str, Any]]] = {}
        for t in triples:
            by_seg.setdefault(str(t["primary_segment_id"]), []).append(t)
        for seg_list in by_seg.values():
            seg_list.sort(
                key=lambda r: (
                    0 if r["truth_subclass"] == "known_writing" else 1,
                    -float(r["score"]),
                    str(r["piece"]),
                )
            )
        keys = sorted(by_seg)
        inter: list[dict[str, Any]] = []
        i = 0
        while True:
            added = False
            for k in keys:
                if i < len(by_seg[k]):
                    inter.append(by_seg[k][i])
                    added = True
            if not added:
                break
            i += 1
        return inter

    blind_panels: list[dict[str, Any]] = []
    used_air_boxes: set[tuple[str, int, int]] = set()
    accepted_pos_centroids: list[np.ndarray] = []
    unique_pos_locations: set[str] = set()
    per_segment_panel_counts: dict[str, dict[str, int]] = {}
    n_pos_panels = 0
    n_labeled_pos_panels = 0
    n_proxy_pos_panels = 0
    n_rev_controls = 0
    n_air_controls = 0
    max_writing, max_rev, max_air = 16, 14, 10
    min_3d_sep_vox = 400.0

    def _record_seg(seg_id: str, is_pos: bool) -> None:
        b = per_segment_panel_counts.setdefault(seg_id, {"total": 0, "positive": 0, "negative": 0})
        b["total"] += 1
        b["positive" if is_pos else "negative"] += 1

    for cand in _interleave_triples(eligible_panel_triples):
        if n_pos_panels >= max_writing and n_rev_controls >= max_rev and n_air_controls >= max_air:
            break
        c_xyz = cand["centroid_xyz_vox"]
        if c_xyz is not None:
            c_vec = np.asarray(c_xyz, dtype=np.float64)
            if any(float(np.linalg.norm(c_vec - prev)) < min_3d_sep_vox for prev in accepted_pos_centroids):
                continue
            loc_id = f"xyz_{round(c_xyz[0]/500)*500}_{round(c_xyz[1]/500)*500}_{round(c_xyz[2]/500)*500}"
        else:
            c_vec = None
            loc_id = f"{cand['piece']}:{cand['y0']}:{cand['x0']}"

        seg_id = str(cand["primary_segment_id"])
        subclass = str(cand["truth_subclass"])
        if subclass not in retrieval_eval.B1_ELIGIBLE_POSITIVE_CLASSES:
            continue

        if n_pos_panels < max_writing:
            if c_vec is not None:
                accepted_pos_centroids.append(c_vec)
            unique_pos_locations.add(loc_id)
            n_pos_panels += 1
            if subclass == "known_writing":
                n_labeled_pos_panels += 1
            else:
                n_proxy_pos_panels += 1
            _record_seg(seg_id, True)
            blind_panels.append(
                {
                    "condition": f"{cand['source_bucket']}_{subclass}",
                    "model_or_ensemble": "unet_family_directional",
                    "prob_map": cand["fwd_prob"].astype(np.float32),
                    "shown_mask": cand["shown_mask"],
                    "extra": {
                        "piece": cand["piece"],
                        "face": cand["face"],
                        "y0": cand["y0"],
                        "x0": cand["x0"],
                        "depth_shift_vox": cand["depth_shift_vox"],
                        "truth_class": "positive_writing",
                        "truth_subclass": subclass,
                        "gt_category": subclass,
                        "label_source": cand["label_source"],
                        "primary_segment_id": seg_id,
                        "matched_segments": cand["matched_segments"],
                        "centroid_xyz_vox": c_xyz,
                        "physical_location_id": loc_id,
                    },
                }
            )
        if n_rev_controls < max_rev:
            n_rev_controls += 1
            _record_seg(seg_id, False)
            blind_panels.append(
                {
                    "condition": "reversed_face_control",
                    "model_or_ensemble": "unet_family_directional",
                    "prob_map": cand["opp_prob"].astype(np.float32),
                    "shown_mask": cand["shown_mask"],
                    "extra": {
                        "piece": cand["piece"],
                        "face": f"opposite_of_{cand['face']}",
                        "y0": cand["y0"],
                        "x0": cand["x0"],
                        "depth_shift_vox": cand["depth_shift_vox"],
                        "truth_class": "negative_control",
                        "truth_subclass": "reversed_face_control",
                        "label_source": "opposite_face_layer_reversal",
                        "primary_segment_id": seg_id,
                        "matched_segments": cand["matched_segments"],
                        "centroid_xyz_vox": c_xyz,
                        "physical_location_id": f"rev_{loc_id}",
                    },
                }
            )
        air_c = cand["air_crop"]
        if air_c is not None and n_air_controls < max_air:
            air_key = (cand["piece"], int(air_c["air_y0"]), int(air_c["air_x0"]))
            if air_key not in used_air_boxes:
                used_air_boxes.add(air_key)
                n_air_controls += 1
                _record_seg(seg_id, False)
                blind_panels.append(
                    {
                        "condition": "measured_air_control",
                        "model_or_ensemble": "unet_family_directional",
                        "prob_map": air_c["prob_map"].astype(np.float32),
                        "shown_mask": air_c["shown_mask"],
                        "extra": {
                            "piece": cand["piece"],
                            "air_shift_vox": air_c["air_shift_vox"],
                            "air_y0": air_c["air_y0"],
                            "air_x0": air_c["air_x0"],
                            "air_px": air_c["air_px"],
                            "truth_class": "negative_control",
                            "truth_subclass": "measured_air_control",
                            "label_source": "measured_24layer_clean_air",
                            "primary_segment_id": seg_id,
                            "matched_segments": cand["matched_segments"],
                        },
                    }
                )

    blind_panel_summary = {
        "panel_count": len(blind_panels),
        "positive_panel_count": n_pos_panels,
        "labeled_positive_panel_count": n_labeled_pos_panels,
        "published_proxy_positive_panel_count": n_proxy_pos_panels,
        "negative_panel_count": n_rev_controls + n_air_controls,
        "reversed_face_controls": n_rev_controls,
        "measured_air_controls": n_air_controls,
        "unique_positive_physical_locations": len(unique_pos_locations),
        "per_segment_counts": per_segment_panel_counts,
    }

    spec_verdict = (
        retrieval_eval.evaluate_spec_verdict(
            eval_spec,
            dense_metrics=dense_report,
            per_patch_metrics=per_patch_p1,
            window_auroc_writing_vs_opposite=auroc_labeled_vs_opposite["auroc"],
            labeled_writing_windows_total=labeled_writing_total,
            labeled_writing_windows_promoted=labeled_writing_promoted,
            opposite_face_windows_total=opposite_face_windows_total,
            opposite_face_false_promotion_rate=opposite_face_fpr,
            blind_shortlist_metrics=blind_shortlist_metrics,
            measured_air_fpr=measured_air_fpr,
            measured_air_px=measured_air_px,
            ranker_null_result=null_gate,
            blind_panel_summary=blind_panel_summary,
            b1_verified_review=None,
            run_valid=True,
        )
        if eval_spec is not None
        else None
    )

    # Separate quarantined exposed diagnostics cleanly from primary zero-exposure Family A metrics
    quarantined_diagnostics: dict[str, Any] = {}
    optional_zero_exposure_diagnostics: dict[str, Any] = {}
    if diag_p1 is not None:
        for mname in plan["diagnostic_models"]:
            diag_entry = {
                "pooled_u5_unique_ref_pixels": (diag_p1.get("pooled_u5_unique_ref_pixels") or {}).get(mname),
                "air_metrics": diag_air.get(mname),
            }
            if mname in plan["quarantined_diagnostic_models"]:
                quarantined_diagnostics[mname] = {
                    "quarantine_status": plan["quarantined_diagnostic_models"][mname],
                    "used_in_primary_ranking": False,
                    **diag_entry,
                }
            else:
                optional_zero_exposure_diagnostics[mname] = diag_entry

    px_cm2 = (um * 1e-4) ** 2
    overlap_sup_blank_cm2 = float(sum(int(p["gt_blank_px"]) for p in overlapping_labeled_pieces)) * px_cm2
    all_overlapping_labeled_recall = {
        "total_exported_unit_pieces": len(exported),
        "overlap_bbox_candidates": len(bbox_candidates),
        "overlap_bbox_rejected_below_500px": rejected_below_500_count,
        "matched_reference_pieces": len(overlapping_labeled_pieces),
        "matched_supervised_pieces": sum(
            1 for p in overlapping_labeled_pieces if int(p["gt_supervised_px"]) >= 100
        ),
        "matched_pieces_found_in_pure_blind_top_n": sum(
            1 for p in overlapping_labeled_pieces if p["in_pure_blind_top_n"]
        ),
        "matched_pieces_promoted_in_pure_blind": sum(
            1 for p in overlapping_labeled_pieces if p["in_pure_blind_promoted"]
        ),
        "labeled_writing_1cm2_total": labeled_writing_total,
        "labeled_writing_1cm2_promoted_at_15": labeled_writing_promoted,
        "labeled_writing_1cm2_promotion_recall": labeled_writing_recall,
        "published_proxy_writing_1cm2_total": proxy_writing_total,
        "published_proxy_writing_1cm2_promoted_at_15": proxy_writing_promoted,
        "published_proxy_writing_1cm2_promotion_recall": proxy_writing_recall,
        "supervised_blank_cm2": round(overlap_sup_blank_cm2, 4),
        "written_side_blank_fpr_measured_on_scroll": False,
        "opposite_back_face_windows_evaluated": opposite_face_windows_total,
        "opposite_back_face_windows_promoted": opposite_face_windows_promoted,
        "opposite_face_false_promotion_rate": opposite_face_fpr,
        "measured_air_fpr_at_050": measured_air_fpr,
        "measured_air_px": measured_air_px,
        "window_auroc_labeled_writing_vs_opposite_face": auroc_labeled_vs_opposite,
        "window_auroc_published_proxy_vs_opposite_face": auroc_proxy_vs_opposite,
        "blind_shortlist_metrics": blind_shortlist_metrics,
        "dense_herculex_vs_published": dense_report,
        "sparse_per_patch_p1": per_patch_p1,
        "primary_zero_exposure_pixel_metrics": {
            m: {
                "pooled_u5_unique_ref_pixels": (per_patch_p1.get("pooled_u5_unique_ref_pixels") or {}).get(m),
                "air_metrics": primary_air.get(m),
            }
            for m in plan["primary_models"]
        },
        "optional_zero_exposure_diagnostics": optional_zero_exposure_diagnostics,
        "quarantined_diagnostics": quarantined_diagnostics,
    }

    blind_info = (
        retrieval_eval.build_retrieval_blind_pack(
            run_dir,
            panels=blind_panels,
            pixel_size_um=um,
            panel_px=panel_px,
            seed=args.blind_seed,
            metadata={"run_id": run_id, "scroll": target["sample_id"], "unit": unit_name},
        )
        if blind_panels
        else None
    )

    provenance = hunt_state.collect_run_provenance(checkpoint_sha256s=checkpoint_sha256s)
    full_summary = {
        "run_id": run_id,
        "git_commit_sha": provenance["git_commit_sha"],
        "git_dirty": provenance["git_dirty"],
        "checkpoint_sha256s": provenance["checkpoint_sha256s"],
        "eval_spec_id": eval_spec.get("spec_id") if eval_spec else None,
        "eval_spec_sha256": spec_sha256,
        "eval_freeze_digest": eval_freeze_digest,
        "manifest_freeze_digest": plan["manifest_freeze_digest"],
        "verified_comparators": plan["verified_comparators"],
        "reused_export_marker_sha256": reused_export_info[2] if reused_export_info else None,
        "cohort_sort_order": args.cohort_sort_order,
        "max_ref_distance_vox": float(args.max_ref_distance_vox),
        "max_cell_spread": float(args.max_cell_spread),
        "written_side_blank_fpr_measured_on_scroll": False,
        "written_side_blank_disclaimer": (
            "PHerc0841 U5 has 0 strict-50% (and 0 >=10%-supervised) 1 cm^2 blank written-side "
            "windows; written-side blank FPR is NOT measured on PHerc0841. Matched opposite-face "
            "layer reversals measure direction sensitivity and 24-layer clean air provides off-sheet controls."
        ),
        "run_valid": bool(spec_verdict["run_valid"]) if spec_verdict is not None else False,
        "verdict_passed": bool(spec_verdict["verdict_passed"]) if spec_verdict is not None else False,
        "automated_gates_passed": (
            bool(spec_verdict["automated_gates_passed"]) if spec_verdict is not None else False
        ),
        "branching_decision_key": (
            spec_verdict["branching_decision_key"] if spec_verdict is not None else None
        ),
        "spec_verdict": spec_verdict,
        "ranker_null_self_check": null_gate,
        "gpu": live_gpu,
        "wall_seconds": round(time.perf_counter() - t_wall, 1),
        "finished_utc": datetime.now(UTC).isoformat(),
        "unit": unit_name,
        "u5_z_range": list(u5_z_range) if u5_z_range is not None else None,
        "ct_io_stats": ct_io_summary,
        "stage_a_skipped_pieces": skipped_stage_a_pieces,
        "dense_herculex_vs_published": dense_report,
        "sparse_per_patch_p1": per_patch_p1,
        "pure_blind_top_n_survival": pure_blind_report,
        "all_overlapping_labeled_recall": all_overlapping_labeled_recall,
        "retrieval": pure_blind_report,
        "blinded_review": (
            {
                **blind_panel_summary,
                "bundle_zip": Path(blind_info["bundle_zip"]).name,
                "bundle_sha256": blind_info["bundle_sha256"],
                "key_sha256": blind_info["key_sha256"],
                "key_file": "blind_key.json (SEALED — separate from blinded_review.zip)",
            }
            if blind_info
            else None
        ),
        "stage_b_promoted_windows": stage_b_promoted_annotated[:50],
        "stage_b_rejected_sample_windows": stage_b_rejected_annotated[:50],
        "overlap_labeled_windows": overlap_windows_annotated[:80],
    }
    hunt_state.atomic_write_json(run_dir / "retrieval_summary.json", full_summary)
    print("\n" + "=" * 84, flush=True)
    print(
        f"BLIND RETRIEVAL COMPLETE: {target['sample_id']} ({unit_name}) | "
        f"overlap pieces={len(overlapping_labeled_pieces)} (rejected<500px={rejected_below_500_count}) | "
        f"whole_U5_cov={dense_report['whole_u5_sheet_coverage']} | "
        f"med_offset={dense_report['median_sheet_offset_vox']} vox | "
        f"labeled_AUROC_vs_opp={auroc_labeled_vs_opposite['auroc']} | "
        f"labeled_rec@15={labeled_writing_recall} | opp_FPR={opposite_face_fpr} | "
        f"panels={len(blind_panels)} (uniq_pos={len(unique_pos_locations)}) | "
        f"branch={full_summary['branching_decision_key']}",
        flush=True,
    )
    if args.zip:
        if blind_info and blind_info.get("bundle_zip"):
            shutil.copy2(Path(blind_info["bundle_zip"]), out_root / f"{run_id}_blinded_review.zip")
        zpath = out_root / f"{run_id}_retrieval.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            for fname in ("run_binding.json", "retrieval_summary.json", "blind_commitment.json", "blind_key.json"):
                fp = run_dir / fname
                if fp.is_file():
                    zf.write(fp, f"{run_id}/{fname}")
        print(f"ZIP: {zpath} ({zpath.stat().st_size / 1e6:.2f} MB)", flush=True)
    print("=" * 84, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
