"""Blind known-writing retrieval evaluation harness (NumPy / SciPy / Pillow only, zero PyTorch).

Measures end-to-end blind retrieval performance of the actual Step 3A/3B hunter on a
development band containing BOTH known writing and matched verified blank papyrus in the SAME
HerculeX unit (default dev target: ``PHerc0841 U5 rows-0055-0067``, ``z_center=15616``):

1. **Strict Blindness:** Unwrapping, Stage A screening, and Stage B ranking NEVER see reference
   meshes or ink labels. Ground-truth labels are loaded and projected ONLY post-hoc.
2. **Stage A Miss-Rate Audit:** Draws a reproducible seeded random sample of Stage A *rejected*
   pieces to run through Stage B so we directly measure what Stage A drops.
3. **Honest Exposure & Support Accounting:**
   - Tracks per-model / per-family training & teacher exposure on the target scroll (e.g.
     separating zero-exposure Family A/B from exposed-teacher ``hecate_9_6um`` on ``PHerc0841``
     and hard-blocking directly trained ``studio_softloss_20261023`` on ``PHerc0841``).
   - Hard-guards sealed holdout scroll ``PHerc1447`` unless a verified ``FREEZE.json`` is passed.
   - Tracks every model's own evaluated support mask explicitly (never discarding Hecate/model
     support masks when computing pixel AUC, recall, blank-paper FPR, or air FPR).
   - Reports BOTH ``locked_core_cm2`` and ``nominal_readable_cm2`` alongside
     ``blank_promotions_per_cm2`` searched.
4. **100% Unmarked Blinded Review Pack:** Exports anonymized, shuffled grayscale panels (zero
   green label outlines, zero text, identical footprint mask) mixing promoted known writing,
   matched verified blank papyrus, reversed faces, measured air controls, and rejected-sample
   writing for fresh independent human/model readers.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from filelock import FileLock
from scipy import ndimage

from . import benchmark, blind_review, deep_verify, hunter, metrics, registration, tifxyz

SEALED_HOLDOUT_SCROLLS = frozenset({"PHerc1447"})
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

RETRIEVAL_CODE_FILES: tuple[str, ...] = (
    "src/vesuvius_lab/benchmark.py",
    "src/vesuvius_lab/blind_review.py",
    "src/vesuvius_lab/ct_sampling.py",
    "src/vesuvius_lab/deep_verify.py",
    "src/vesuvius_lab/diverse_models.py",
    "src/vesuvius_lab/flat_inference.py",
    "src/vesuvius_lab/hunt_state.py",
    "src/vesuvius_lab/hunter.py",
    "src/vesuvius_lab/metrics.py",
    "src/vesuvius_lab/registration.py",
    "src/vesuvius_lab/retrieval_eval.py",
    "src/vesuvius_lab/tifxyz.py",
    "scripts/colab_blackwell_baseline.py",
    "scripts/colab_blind_retrieval_eval.py",
    "scripts/colab_hunt_scroll.py",
)

B1_RESPONSE_SCHEMA = "retrieval_b1_response_v1"
B1_ROSTER_NAME = "declared_roster.json"
B1_BALLOT_NAME = "pre_unseal_ballot.json"
B1_LOCK_NAME = "b1_ledger.lock"
B1_DEFAULT_MIN_READERS = 2
B1_ELIGIBLE_POSITIVE_CLASSES = ("known_writing", "published_writing_window")
B1_ELIGIBLE_NEGATIVE_CLASSES = ("reversed_face_control", "measured_air_control")

DEV_RETRIEVAL_TARGETS: dict[str, dict[str, Any]] = {
    "PHerc0841": {
        "sample_id": "PHerc0841",
        "volume_id": "20250821151531",
        "uri": "s3://vesuvius-challenge-open-data/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/",
        "pixel_size_um": 9.366,
        "default_z_center": 15616,
        "recommended_unit": "rows-0055-0067",
    },
    "PHerc1447": {
        "sample_id": "PHerc1447",
        "volume_id": "20250521151220",
        "uri": "s3://vesuvius-challenge-open-data/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/",
        "pixel_size_um": 8.640,
        "default_z_center": 12800,
        "recommended_unit": "rows-0044-0056",
    },
    "PHerc0306B": {
        "sample_id": "PHerc0306B",
        "volume_id": "20250521133212",
        "uri": "s3://vesuvius-challenge-open-data/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/",
        "pixel_size_um": 8.640,
        "default_z_center": 9984,
        "recommended_unit": "rows-0033-0045",
    },
}


def resolve_retrieval_target(
    scroll_id: str,
    *,
    volume_id: str | None = None,
    volume_uri: str | None = None,
    pixel_size_um: float | None = None,
    freeze_manifest_path: Path | None = None,
    eval_spec_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve a blind-retrieval dev or frozen-holdout target and enforce sealed holdout guards."""
    holdout = guard_sealed_holdout_scroll(
        scroll_id,
        freeze_manifest_path=freeze_manifest_path,
        eval_spec_path=eval_spec_path,
    )
    sid = str(scroll_id).strip()
    base = dict(DEV_RETRIEVAL_TARGETS.get(sid) or {})
    if not base and not (volume_id and volume_uri and pixel_size_um):
        raise ValueError(
            f"Unknown retrieval scroll {sid!r}; use one of {sorted(DEV_RETRIEVAL_TARGETS)} "
            "or pass --volume-id, --volume-uri, and --pixel-size-um"
        )
    resolved = {
        "sample_id": sid,
        "volume_id": str(volume_id or base["volume_id"]),
        "uri": str(volume_uri or base["uri"]),
        "pixel_size_um": float(pixel_size_um if pixel_size_um is not None else base["pixel_size_um"]),
        "default_z_center": base.get("default_z_center"),
        "recommended_unit": base.get("recommended_unit"),
        "sealed_holdout": holdout["sealed_holdout"],
        "freeze_digest": holdout["freeze_digest"],
    }
    return resolved

# Verified training & teacher exposure matrix (2026-11-23 recon audit #67)
MODEL_SCROLL_EXPOSURE: dict[str, dict[str, str]] = {
    "PHerc0841": {
        "argus_v3": "zero_exposure",
        "argus_v3_ik_clean": "zero_exposure",
        "unet_family_mean": "zero_exposure",
        "reader_v3": "zero_exposure",
        "ink_8um_v8in": "zero_exposure",
        "hecate_9_6um": "exposed_dev_diagnostic_only",
        "studio_softloss_20261023": "exposed_direct_training_blocked",
    },
    "PHerc0139": {
        "argus_v3": "exposed_direct_training",
        "argus_v3_ik_clean": "exposed_direct_training",
        "unet_family_mean": "exposed_direct_training",
        "reader_v3": "exposed_direct_training",
        "ink_8um_v8in": "exposed_direct_training",
        "hecate_9_6um": "exposed_direct_and_teacher",
        "studio_softloss_20261023": "exposed_direct_training",
    },
    "PHerc1447": {
        "argus_v3": "zero_exposure",
        "argus_v3_ik_clean": "zero_exposure",
        "unet_family_mean": "zero_exposure",
        "reader_v3": "zero_exposure",
        "ink_8um_v8in": "zero_exposure",
        "hecate_9_6um": "none_documented_predates_release",
        "studio_softloss_20261023": "zero_exposure",
    },
    "PHerc0306B": {
        "argus_v3": "zero_exposure",
        "argus_v3_ik_clean": "zero_exposure",
        "unet_family_mean": "zero_exposure",
        "reader_v3": "zero_exposure",
        "ink_8um_v8in": "zero_exposure",
        "hecate_9_6um": "none_documented_predates_release",
        "studio_softloss_20261023": "zero_exposure",
    },
}

FAMILY_MODELS: dict[str, tuple[str, ...]] = {
    "unet": ("argus_v3", "argus_v3_ik_clean", "unet_family_mean", "reader_v3"),
    "v8in": ("ink_8um_v8in",),
    "hecate": ("hecate_9_6um",),
    "studio": ("studio_softloss_20261023",),
}


def guard_sealed_holdout_scroll(
    scroll_id: str,
    *,
    freeze_manifest_path: Path | None = None,
    eval_spec_path: Path | None = None,
) -> dict[str, Any]:
    """Prevent accidental or unbound evaluation on sealed holdout scrolls (e.g. ``PHerc1447``).

    Requires:
      1. A verified target-specific ``--freeze-manifest`` containing at least one named reference
         segment for ``scroll_id`` (rejecting unrelated manifests such as ``cross_scroll_v2``).
      2. A verified sibling-frozen ``--eval-spec`` targeting ``scroll_id`` with an explicit
         ``prior_exposure_disclosure`` record.
    """
    sid = str(scroll_id).strip()
    if sid in SEALED_HOLDOUT_SCROLLS:
        if freeze_manifest_path is None:
            raise ValueError(
                f"{sid} is a sealed holdout scroll reserved for cross_scroll_v3; "
                "refusing evaluation without a committed, target-specific --freeze-manifest"
            )
        manifest, freeze = benchmark.load_frozen_manifest(Path(freeze_manifest_path))
        holdout_samples = set((freeze.get("sealed") or {}).get("holdout_samples") or [])
        ref_specs = load_manifest_reference_specs(Path(freeze_manifest_path), sid)
        if sid not in holdout_samples or not ref_specs:
            raise ValueError(
                f"Freeze manifest {freeze_manifest_path} (benchmark_id={manifest.get('benchmark_id')!r}) "
                f"contains zero named reference segments for sealed holdout {sid}; "
                "require a committed target-specific v3 manifest before any holdout data access"
            )
        if eval_spec_path is None:
            raise ValueError(
                f"{sid} is a sealed holdout scroll; refusing evaluation without a committed, "
                "frozen target-specific --eval-spec"
            )
        spec, spec_sha = load_and_verify_eval_spec(Path(eval_spec_path), require_freeze=True)
        spec_scroll = str((spec.get("target") or {}).get("scroll_id") or "")
        if spec_scroll != sid:
            raise ValueError(
                f"Evaluation spec {eval_spec_path} targets {spec_scroll!r}, not sealed holdout {sid!r}"
            )
        disclosure = spec.get("prior_exposure_disclosure")
        if not disclosure:
            raise ValueError(
                f"Sealed holdout spec {eval_spec_path} for {sid} must include a non-empty "
                "'prior_exposure_disclosure' recording prior recon history"
            )
        return {
            "scroll_id": sid,
            "sealed_holdout": True,
            "freeze_digest": freeze["freeze_digest"],
            "eval_spec_sha256": spec_sha,
            "reference_count": len(ref_specs),
        }
    return {"scroll_id": sid, "sealed_holdout": False, "freeze_digest": None}


def classify_model_exposures(
    models: Sequence[str], scroll_id: str
) -> dict[str, Any]:
    """Classify each model's training/teacher exposure on ``scroll_id`` and enforce blocks."""
    composite_members: dict[str, tuple[str, ...]] = {
        "unet_family_mean": ("argus_v3", "argus_v3_ik_clean"),
    }
    base_to_validate: list[str] = []
    ordered_models: list[str] = []
    for raw in models:
        name = str(raw).strip()
        if not name or name in ordered_models:
            continue
        ordered_models.append(name)
        if name in composite_members:
            base_to_validate.extend(composite_members[name])
        else:
            base_to_validate.append(name)
    deep_verify.validate_models_for_scroll(base_to_validate, scroll_id)
    validated = ordered_models
    table = MODEL_SCROLL_EXPOSURE.get(str(scroll_id), {})
    per_model = {m: table.get(m, "unknown") for m in validated}
    zero_exp = [m for m, status in per_model.items() if status == "zero_exposure"]
    exposed = [m for m, status in per_model.items() if status.startswith("exposed")]
    zero_exp_families = sorted(
        {
            fam
            for fam, fam_models in FAMILY_MODELS.items()
            if any(m in zero_exp for m in fam_models)
            and not any(m in exposed for m in fam_models if m in per_model)
        }
    )
    exposed_families = sorted(
        {
            fam
            for fam, fam_models in FAMILY_MODELS.items()
            if any(m in exposed for m in fam_models)
        }
    )
    return {
        "scroll_id": str(scroll_id),
        "per_model": per_model,
        "zero_exposure_models": zero_exp,
        "exposed_models": exposed,
        "zero_exposure_families": zero_exp_families,
        "exposed_families": exposed_families,
        "disclosure": (
            f"On {scroll_id}, report zero-exposure models {zero_exp} separately from "
            f"exposed models {exposed}; never claim zero-shot transfer for exposed models."
            if exposed
            else f"No documented training/teacher exposure among {validated} on {scroll_id}."
        ),
    }


def sample_stage_a_rejects(
    screen_scores: Sequence[dict[str, Any]],
    promoted_pieces: Sequence[str],
    *,
    sample_k: int = 10,
    seed: int = 20261123,
) -> dict[str, Any]:
    """Deterministically sample Stage A rejected pieces to measure what the first screen misses."""
    if int(sample_k) < 0:
        raise ValueError("sample_k must be >= 0")
    promoted_set = {str(p) for p in promoted_pieces}
    ranked = sorted(screen_scores, key=lambda r: (-float(r["stage_a_score"]), str(r["piece"])))
    rejected_rows = [
        {"rank": idx + 1, **row}
        for idx, row in enumerate(ranked)
        if str(row["piece"]) not in promoted_set
    ]
    # Sort by piece name before RNG draw so tie-order cannot perturb sampling reproducibility
    pool_sorted = sorted(rejected_rows, key=lambda r: str(r["piece"]))
    n_pool = len(pool_sorted)
    take = min(int(sample_k), n_pool)
    if take == 0:
        return {
            "seed": int(seed),
            "rejected_pool_count": n_pool,
            "sampled_count": 0,
            "sampling_weight": None,
            "sampled_pieces": [],
            "sampled_rows": [],
        }
    rng = np.random.default_rng(int(seed))
    chosen_idx = sorted(int(i) for i in rng.choice(n_pool, size=take, replace=False))
    chosen = [pool_sorted[i] for i in chosen_idx]
    chosen.sort(key=lambda r: int(r["rank"]))
    return {
        "seed": int(seed),
        "rejected_pool_count": n_pool,
        "sampled_count": take,
        "sampling_weight": round(float(n_pool / take), 6),
        "sampled_pieces": [str(r["piece"]) for r in chosen],
        "sampled_rows": chosen,
    }


def _reference_valid_and_z(mesh: tifxyz.Tifxyz, shape_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Compute native-grid valid surface mask and Z voxel coordinates for a reference mesh.

    Supports published surface-volume grids whose shape ``(gh * stride, gw * stride)`` extends
    up to ``stride - 1`` padding pixels past ``mesh.pixel_shape`` (e.g. PHerc0841 ``4220x4760`` vs
    ``4201x4741``) by evaluating ``grid_cells`` strictly over the covered interior
    ``(min(h, pixel_shape[0]), min(w, pixel_shape[1]))`` and leaving trailing padding invalid.
    """
    h_px, w_px = int(shape_hw[0]), int(shape_hw[1])
    gh, gw = mesh.grid_shape
    max_h, max_w = mesh.pixel_shape
    h_cov, w_cov = min(h_px, max_h), min(w_px, max_w)
    valid_hw = np.zeros((h_px, w_px), dtype=bool)
    z_hw = np.full((h_px, w_px), np.nan, dtype=np.float32)
    if h_cov <= 0 or w_cov <= 0:
        return valid_hw, z_hw
    px_off = tifxyz.pixel_offset_of("node")
    row_cells = tifxyz.grid_cells(0, h_cov, mesh.stride, gh, px_off)
    col_cells = tifxyz.grid_cells(0, w_cov, mesh.stride, gw, px_off)
    v = np.asarray(mesh.valid, dtype=bool)
    cells = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
    valid_sub = cells[row_cells[0][:, None], col_cells[0][None, :]]
    z_grid = np.where(v, np.asarray(mesh.xyz[2], dtype=np.float32), 0.0)
    z_sub = tifxyz.bilinear_nodes(z_grid, row_cells, col_cells).astype(np.float32)
    z_sub[~valid_sub] = np.nan
    valid_hw[:h_cov, :w_cov] = valid_sub
    z_hw[:h_cov, :w_cov] = z_sub
    return valid_hw, z_hw


@dataclass
class ReferenceSegmentGT:
    """Post-hoc ground-truth reference mesh, masks, and optional published predictions (never used blind)."""

    segment_id: str
    mesh: tifxyz.Tifxyz
    ink_mask_hw: np.ndarray
    supervision_mask_hw: np.ndarray
    published_pred_hw: dict[str, np.ndarray] | None = None
    grid: registration.ProjectionGrid | None = None
    bbox_min: np.ndarray | None = None
    bbox_max: np.ndarray | None = None
    valid_surface_hw: np.ndarray | None = None
    z_coords_hw: np.ndarray | None = None
    patch_labels_hw: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.ink_mask_hw = np.asarray(self.ink_mask_hw, dtype=bool)
        self.supervision_mask_hw = np.asarray(self.supervision_mask_hw, dtype=bool)
        if self.ink_mask_hw.shape != self.supervision_mask_hw.shape:
            raise ValueError(
                f"{self.segment_id}: ink_mask {self.ink_mask_hw.shape} != "
                f"supervision_mask {self.supervision_mask_hw.shape}"
            )
        if self.published_pred_hw is not None:
            for k, arr in self.published_pred_hw.items():
                if np.asarray(arr).shape != self.supervision_mask_hw.shape:
                    raise ValueError(
                        f"{self.segment_id}: published_pred_hw[{k!r}] shape {np.asarray(arr).shape} "
                        f"!= native shape {self.supervision_mask_hw.shape}"
                    )
        if self.grid is None:
            self.grid = registration.ProjectionGrid.of(self.mesh)
        pts = np.asarray(self.mesh.xyz, dtype=np.float64)[:, self.mesh.valid]
        if pts.size:
            self.bbox_min = pts.min(axis=1)
            self.bbox_max = pts.max(axis=1)
        if self.valid_surface_hw is None or self.z_coords_hw is None:
            self.valid_surface_hw, self.z_coords_hw = _reference_valid_and_z(
                self.mesh, self.supervision_mask_hw.shape
            )
        if self.patch_labels_hw is None:
            labeled, _ = ndimage.label(self.supervision_mask_hw)
            self.patch_labels_hw = labeled.astype(np.int16)


def select_reference_mesh_subdir(
    entries: Sequence[str | dict[str, Any]], volume_id: str
) -> str:
    """Select the exact ``*-on-<volume_id>-*.tifxyz`` mesh directory from an S3 ``mesh/`` listing.

    On AWS Open Data, segment ``mesh/`` folders contain nested subdirectories for multiple scan
    resolutions (e.g. ``9.366um.tifxyz``, ``2.403um.tifxyz``, ``intermediate/``). Rejects flat
    ambiguities or missing volume matches before downloading files.
    """
    needle = f"-on-{str(volume_id).strip()}-"
    matches: list[str] = []
    for entry in entries:
        raw_path = entry["name"] if isinstance(entry, dict) else str(entry)
        clean = raw_path.rstrip("/")
        leaf = clean.rsplit("/", 1)[-1]
        if needle in leaf and leaf.endswith(".tifxyz"):
            matches.append(clean)
    matches = sorted(set(matches))
    if not matches:
        raise ValueError(
            f"No reference .tifxyz directory matching {needle!r} found in mesh listing: "
            f"{[e['name'] if isinstance(e, dict) else str(e) for e in entries]}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous reference .tifxyz directories matching {needle!r}: {matches}"
        )
    return matches[0]


def select_clean_air_stack(
    candidates: Sequence[tuple[int, np.ndarray, np.ndarray]],
    *,
    max_air_ct: int = 72,
    min_air_px: int = 1000,
) -> dict[str, Any]:
    """Select the off-sheet candidate (e.g. ``-20`` vs ``+20`` vox) with the most full-depth clean air.

    A pixel qualifies as clean air ONLY if ``valid`` is True AND **every** depth layer in the
    stack satisfies ``stack[:, y, x] <= max_air_ct`` — preventing adjacent wraps on tightly wound
    scrolls from clipping outer layers of an off-sheet control stack.
    """
    best_shift: int | None = None
    best_stack: np.ndarray | None = None
    best_valid: np.ndarray | None = None
    best_mask: np.ndarray | None = None
    best_px = 0
    per_shift_px: dict[int, int] = {}

    for shift_vox, stack, valid in candidates:
        stk = np.asarray(stack)
        val = np.asarray(valid, dtype=bool)
        if stk.ndim != 3 or stk.shape[1:] != val.shape:
            raise ValueError(
                f"Air stack shape {stk.shape} incompatible with valid mask {val.shape}"
            )
        clean_mask = val & (stk <= int(max_air_ct)).all(axis=0)
        n_px = int(clean_mask.sum())
        per_shift_px[int(shift_vox)] = n_px
        if n_px > best_px:
            best_px = n_px
            best_shift = int(shift_vox)
            best_stack = stk
            best_valid = val
            best_mask = clean_mask

    if best_px < int(min_air_px) or best_mask is None:
        empty_shape = (
            best_valid.shape
            if best_valid is not None
            else (np.asarray(candidates[0][2]).shape if candidates else (0, 0))
        )
        return {
            "found": False,
            "shift_vox": None,
            "stack": None,
            "valid": None,
            "air_mask": np.zeros(empty_shape, dtype=bool),
            "clean_air_px": 0,
            "per_shift_clean_air_px": per_shift_px,
        }

    return {
        "found": True,
        "shift_vox": best_shift,
        "stack": best_stack,
        "valid": best_valid,
        "air_mask": best_mask,
        "clean_air_px": best_px,
        "per_shift_clean_air_px": per_shift_px,
    }


def find_clean_air_crop(
    air_support: np.ndarray,
    size_px: int,
    *,
    preferred_y0: int = 0,
    preferred_x0: int = 0,
    preferred_mask: np.ndarray | None = None,
    min_air_px: int = 1000,
    min_coverage_frac: float = 0.50,
) -> tuple[int, int, np.ndarray] | None:
    """Locate a dense ``size_px x size_px`` clean-air crop avoiding sparse mask-silhouette tells."""
    sup = np.asarray(air_support, dtype=bool)
    h, w = sup.shape
    sz = int(size_px)
    if sz <= 0 or h < sz or w < sz:
        return None
    if 0 <= preferred_y0 <= h - sz and 0 <= preferred_x0 <= w - sz:
        pref_air = sup[preferred_y0 : preferred_y0 + sz, preferred_x0 : preferred_x0 + sz]
        if preferred_mask is not None and preferred_mask.shape == (sz, sz):
            pref_m = np.asarray(preferred_mask, dtype=bool)
            pref_air = pref_air & pref_m
            target_px = max(1, int(pref_m.sum()))
        else:
            target_px = sz * sz
        if int(pref_air.sum()) >= max(int(min_air_px), round(0.85 * target_px)):
            return int(preferred_y0), int(preferred_x0), pref_air

    ii = (
        np.pad(sup.astype(np.int32), ((1, 0), (1, 0)), mode="constant")
        .cumsum(axis=0)
        .cumsum(axis=1)
    )
    box_sums = ii[sz:, sz:] - ii[:-sz, sz:] - ii[sz:, :-sz] + ii[:-sz, :-sz]
    flat = int(np.argmax(box_sums))
    best_px = int(box_sums.ravel()[flat])
    if best_px < max(int(min_air_px), round(float(min_coverage_frac) * sz * sz)):
        return None
    by, bx = np.unravel_index(flat, box_sums.shape)
    by, bx = int(by), int(bx)
    return by, bx, sup[by : by + sz, bx : bx + sz]


def project_piece_to_reference_segments(
    piece_mesh: tifxyz.Tifxyz,
    references: Sequence[ReferenceSegmentGT],
    *,
    pixel_convention: str = "node",
    normal_convention: str = "col_cross_row",
    max_distance_vox: float = 8.0,
    max_cell_spread: float = 4.0,
    min_matched_px: int = 0,
) -> dict[str, Any] | None:
    """Post-hoc project a blind HerculeX piece onto reference meshes to map ink, blank & normal sign.

    Computes label-free geometric normal alignment (``mean(dot(piece_normal, ref_normal))`` using
    the same ``normal_convention`` on both surfaces) so downstream pixel AUC evaluation can orient
    blind HerculeX pieces consistently to the reference writing face without ever inspecting labels.

    When ``min_matched_px > 0``, performs coarse node-level 3D projection BEFORE allocating any
    full-resolution ``(h_px, w_px)`` raster arrays; pieces with zero overlapping cells or fewer
    than ``min_matched_px`` matched raster pixels immediately return ``None`` with zero raster RAM
    retained (bounding host memory across thousands of bbox candidates).
    """
    h_px, w_px = piece_mesh.pixel_shape
    if pixel_convention == "center":
        h_px, w_px = max(1, h_px - 1), max(1, w_px - 1)
    min_req = max(0, int(min_matched_px))

    def _empty_result() -> dict[str, Any] | None:
        if min_req > 0:
            return None
        return {
            "matched": np.zeros((h_px, w_px), dtype=bool),
            "supervised": np.zeros((h_px, w_px), dtype=bool),
            "ink": np.zeros((h_px, w_px), dtype=bool),
            "blank_paper": np.zeros((h_px, w_px), dtype=bool),
            "ref_segment_idx": np.full((h_px, w_px), -1, dtype=np.int16),
            "ref_row_px": np.zeros((h_px, w_px), dtype=np.int32),
            "ref_col_px": np.zeros((h_px, w_px), dtype=np.int32),
            "ref_patch_id": np.zeros((h_px, w_px), dtype=np.int16),
            "distance_vox": np.full((h_px, w_px), np.inf, dtype=np.float32),
            "matched_segments": [],
            "median_distance_vox": None,
            "normal_alignment_cosine": None,
            "aligned_face": "+n",
        }

    p_valid = np.asarray(piece_mesh.valid, dtype=bool)
    if not p_valid.any() or not references:
        return _empty_result()

    p_pts = np.asarray(piece_mesh.xyz, dtype=np.float64)[:, p_valid]
    p_min, p_max = p_pts.min(axis=1), p_pts.max(axis=1)
    gh, gw = piece_mesh.grid_shape

    # Phase A (coarse grid-node projection): 256x smaller than pixel rasters; rejects non-overlapping
    # pieces before any full-resolution (h_px, w_px) allocation occurs.
    coarse_hits: list[tuple[int, ReferenceSegmentGT, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for r_idx, ref in enumerate(references):
        if ref.bbox_min is None or ref.bbox_max is None:
            continue
        if np.any(p_max + max_distance_vox < ref.bbox_min) or np.any(
            p_min - max_distance_vox > ref.bbox_max
        ):
            continue

        proj = registration.project_points(p_pts.T, ref.mesh, index=ref.grid)
        good_nodes = proj.ok & (proj.distance <= float(max_distance_vox))
        if not good_nodes.any():
            continue
        node_ok = np.zeros((gh, gw), dtype=bool)
        node_row = np.zeros((gh, gw), dtype=np.float64)
        node_col = np.zeros((gh, gw), dtype=np.float64)
        node_dist = np.full((gh, gw), np.inf, dtype=np.float64)
        node_ok[p_valid] = good_nodes
        node_row[p_valid] = proj.row
        node_col[p_valid] = proj.col
        node_dist[p_valid] = proj.distance

        cells = node_ok[:-1, :-1] & node_ok[1:, :-1] & node_ok[:-1, 1:] & node_ok[1:, 1:]
        for field in (node_row, node_col):
            corners = np.stack(
                [field[:-1, :-1], field[1:, :-1], field[:-1, 1:], field[1:, 1:]], axis=0
            )
            cells &= (corners.max(axis=0) - corners.min(axis=0)) <= float(max_cell_spread)
        if not cells.any():
            continue
        coarse_hits.append((r_idx, ref, proj, good_nodes, node_row, node_col, node_dist, cells))

    if not coarse_hits:
        return _empty_result()

    # Phase B (pixel rasterization): allocate only for pieces with >=1 valid projected mesh cell.
    matched = np.zeros((h_px, w_px), dtype=bool)
    supervised = np.zeros((h_px, w_px), dtype=bool)
    ink = np.zeros((h_px, w_px), dtype=bool)
    best_dist = np.full((h_px, w_px), np.inf, dtype=np.float32)
    ref_segment_idx = np.full((h_px, w_px), -1, dtype=np.int16)
    ref_row_px = np.zeros((h_px, w_px), dtype=np.int32)
    ref_col_px = np.zeros((h_px, w_px), dtype=np.int32)
    ref_patch_id = np.zeros((h_px, w_px), dtype=np.int16)
    matched_segments: list[str] = []

    p_norms_all, p_norms_ok = registration.reference_normals(
        piece_mesh, normal_convention=normal_convention, normal_sign=1
    )
    ref_conv_sign = -1.0 if normal_convention == "col_cross_row" else 1.0
    p_norms_valid = p_norms_all[:, p_valid].T  # [N, 3]
    p_norms_known = p_norms_ok[p_valid]  # [N]

    px_off = tifxyz.pixel_offset_of(pixel_convention)
    row_cells = tifxyz.grid_cells(0, h_px, piece_mesh.stride, gh, px_off)
    col_cells = tifxyz.grid_cells(0, w_px, piece_mesh.stride, gw, px_off)
    ci, cj = row_cells[0][:, None], col_cells[0][None, :]
    align_dots: list[np.ndarray] = []

    for r_idx, ref, proj, good_nodes, node_row, node_col, node_dist, cells in coarse_hits:
        inside = cells[ci, cj]
        if not inside.any():
            continue

        px_dist = tifxyz.bilinear_nodes(node_dist, row_cells, col_cells).astype(np.float32)
        px_row = tifxyz.bilinear_nodes(node_row, row_cells, col_cells) * float(ref.mesh.stride)
        px_col = tifxyz.bilinear_nodes(node_col, row_cells, col_cells) * float(ref.mesh.stride)

        ref_h, ref_w = ref.supervision_mask_hw.shape
        ry = np.rint(px_row).astype(np.int64)
        rx = np.rint(px_col).astype(np.int64)
        in_bounds = inside & (ry >= 0) & (ry < ref_h) & (rx >= 0) & (rx < ref_w)
        better = in_bounds & (px_dist < best_dist)
        if not better.any():
            continue

        matched_segments.append(ref.segment_id)
        dot_mask = good_nodes & p_norms_known
        if dot_mask.any():
            ref_n = proj.normal[dot_mask] * ref_conv_sign
            dots = (p_norms_valid[dot_mask] * ref_n).sum(axis=1)
            align_dots.append(dots)
        best_dist[better] = px_dist[better]
        matched[better] = True
        ry_b, rx_b = ry[better], rx[better]
        ref_segment_idx[better] = int(r_idx)
        ref_row_px[better] = ry_b.astype(np.int32)
        ref_col_px[better] = rx_b.astype(np.int32)
        supervised[better] = ref.supervision_mask_hw[ry_b, rx_b]
        ink[better] = ref.supervision_mask_hw[ry_b, rx_b] & ref.ink_mask_hw[ry_b, rx_b]
        if ref.patch_labels_hw is not None:
            ref_patch_id[better] = ref.patch_labels_hw[ry_b, rx_b]

    if min_req > 0 and int(matched.sum()) < min_req:
        return None

    blank_paper = supervised & ~ink
    median_dist = float(np.median(best_dist[matched])) if matched.any() else None
    if align_dots:
        all_dots = np.concatenate(align_dots)
        mean_cos = float(np.mean(all_dots))
        aligned_face = "+n" if mean_cos >= 0.0 else "-n"
    else:
        mean_cos = None
        aligned_face = "+n"
    return {
        "matched": matched,
        "supervised": supervised,
        "ink": ink,
        "blank_paper": blank_paper,
        "ref_segment_idx": ref_segment_idx,
        "ref_row_px": ref_row_px,
        "ref_col_px": ref_col_px,
        "ref_patch_id": ref_patch_id,
        "distance_vox": best_dist,
        "matched_segments": matched_segments,
        "median_distance_vox": round(median_dist, 4) if median_dist is not None else None,
        "normal_alignment_cosine": round(mean_cos, 6) if mean_cos is not None else None,
        "aligned_face": aligned_face,
    }


def project_published_predictions_to_piece(
    piece_gt: dict[str, Any],
    references: Sequence[ReferenceSegmentGT],
    *,
    model_key: str = "unet_family_mean",
) -> np.ndarray | None:
    """Project archived published-surface predictions onto a piece's native ``(H, W)`` grid."""
    seg_idx = piece_gt.get("ref_segment_idx")
    if seg_idx is None:
        return None
    out = np.full(seg_idx.shape, np.nan, dtype=np.float32)
    any_loaded = False
    for r_idx, ref in enumerate(references):
        pub_dict = ref.published_pred_hw or {}
        pmap = (
            pub_dict.get(model_key)
            if model_key in pub_dict
            else pub_dict.get("argus_v3_ik_clean")
            if "argus_v3_ik_clean" in pub_dict
            else pub_dict.get("argus_v3")
        )
        if pmap is None:
            continue
        sel = seg_idx == r_idx
        if sel.any():
            out[sel] = np.asarray(pmap, dtype=np.float32)[
                piece_gt["ref_row_px"][sel], piece_gt["ref_col_px"][sel]
            ]
            any_loaded = True
    return out if any_loaded else None


def classify_candidate_window(
    y0: int,
    x0: int,
    size_px: int,
    *,
    piece_gt: dict[str, Any],
    eval_support_mask: np.ndarray,
    published_prob_hw: np.ndarray | None = None,
    min_supervised_px: int = 1000,
    min_ink_px: int = 200,
    min_ink_frac_of_supervised: float = 0.005,
    published_ink_threshold: float = 0.50,
    min_published_hi_px: int = 500,
    min_published_hi_frac: float = 0.02,
) -> dict[str, Any]:
    """Post-hoc classify one candidate window strictly over its evaluated support mask."""
    sl = (slice(int(y0), int(y0) + int(size_px)), slice(int(x0), int(x0) + int(size_px)))
    sup = np.asarray(eval_support_mask[sl], dtype=bool)
    gt_matched = np.asarray(piece_gt["matched"][sl], dtype=bool) & sup
    gt_supervised = np.asarray(piece_gt["supervised"][sl], dtype=bool) & sup
    gt_ink = np.asarray(piece_gt["ink"][sl], dtype=bool) & sup
    gt_blank = np.asarray(piece_gt["blank_paper"][sl], dtype=bool) & sup

    window_px = int(sup.size)
    eval_px = int(sup.sum())
    matched_px = int(gt_matched.sum())
    sup_px = int(gt_supervised.sum())
    ink_px = int(gt_ink.sum())
    blank_px = int(gt_blank.sum())
    ink_frac = float(ink_px / sup_px) if sup_px > 0 else 0.0
    sup_cov = float(sup_px / eval_px) if eval_px > 0 else 0.0

    pub_hi_px = 0
    if published_prob_hw is not None and matched_px > 0:
        p_sl = np.asarray(published_prob_hw[sl], dtype=np.float32)
        pub_ok = gt_matched & np.isfinite(p_sl)
        if pub_ok.any():
            pub_hi_px = int((p_sl[pub_ok] >= float(published_ink_threshold)).sum())

    ink_cut = max(int(min_ink_px), round(float(min_ink_frac_of_supervised) * sup_px))
    if sup_px >= int(min_supervised_px):
        label_source = "human_inklabels"
        if ink_px >= ink_cut:
            category = "known_writing"
        elif ink_px == 0:
            category = "verified_blank_papyrus"
        else:
            category = "borderline_trace_ink"
    elif (
        published_prob_hw is not None
        and matched_px >= int(min_supervised_px)
        and pub_hi_px >= max(int(min_published_hi_px), round(float(min_published_hi_frac) * matched_px))
    ):
        label_source = "published_model_proxy"
        category = "published_writing_window"
    else:
        label_source = "unsupervised"
        category = "unsupervised_or_off_reference"

    return {
        "category": category,
        "label_source": label_source,
        "window_px": window_px,
        "evaluated_px": eval_px,
        "matched_ref_px": matched_px,
        "supervised_px": sup_px,
        "ink_px": ink_px,
        "blank_paper_px": blank_px,
        "published_hi_px": pub_hi_px,
        "ink_frac_of_supervised": round(ink_frac, 6),
        "supervised_coverage": round(sup_cov, 6),
        "supervised_frac_of_window": round(float(sup_px / max(window_px, 1)), 6),
    }


def compute_pixel_support_metrics(
    prob_map: np.ndarray,
    eval_support_mask: np.ndarray,
    *,
    ink_mask: np.ndarray,
    blank_mask: np.ndarray,
    air_prob_map: np.ndarray | None = None,
    air_support_mask: np.ndarray | None = None,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute pixel ROC-AUC, ink recall, blank-paper FPR, and air FPR with exact denominators.

    Every metric is computed strictly on pixels where ``eval_support_mask`` is True (and
    ``air_support_mask`` for air), recording exact pixel counts so no model support mask is ever
    silently discarded.
    """
    prob = np.asarray(prob_map, dtype=np.float32)
    sup = np.asarray(eval_support_mask, dtype=bool)
    ink = np.asarray(ink_mask, dtype=bool) & sup
    blank = np.asarray(blank_mask, dtype=bool) & sup & ~ink
    scored = ink | blank

    ink_n = int(ink.sum())
    blank_n = int(blank.sum())
    scored_n = int(scored.sum())
    thr = float(threshold)
    auc = metrics.roc_auc(prob[scored], ink[scored]) if scored_n > 0 else None
    ink_hits = int((prob[ink] >= thr).sum()) if ink_n > 0 else 0
    blank_hits = int((prob[blank] >= thr).sum()) if blank_n > 0 else 0

    air_n = 0
    air_hits = 0
    air_fpr: float | None = None
    if air_prob_map is not None and air_support_mask is not None:
        a_sup = np.asarray(air_support_mask, dtype=bool)
        air_n = int(a_sup.sum())
        if air_n > 0:
            air_hits = int((np.asarray(air_prob_map, dtype=np.float32)[a_sup] >= thr).sum())
            air_fpr = round(float(air_hits / air_n), 6)

    return {
        "threshold": thr,
        "evaluated_px": int(sup.sum()),
        "evaluated_supervised_px": scored_n,
        "evaluated_ink_px": ink_n,
        "evaluated_blank_px": blank_n,
        "ink_hits": ink_hits,
        "blank_hits": blank_hits,
        "auc": round(float(auc), 6) if auc is not None else None,
        "recall": round(float(ink_hits / ink_n), 6) if ink_n > 0 else None,
        "blank_fpr": round(float(blank_hits / blank_n), 6) if blank_n > 0 else None,
        "evaluated_air_px": air_n,
        "air_hits": air_hits,
        "air_fpr": air_fpr,
    }


def aggregate_aligned_pixel_metrics(
    models: Sequence[str],
    piece_maps_cache: dict[str, dict[str, Any]],
    gt_by_piece: dict[str, dict[str, Any]],
    *,
    threshold: float = 0.50,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-model pixel metrics after label-free geometric normal alignment.

    Each blind HerculeX piece has arbitrary normal polarity (``+n`` vs ``-n``). Using ONLY the
    label-free geometric ``aligned_face`` from :func:`project_piece_to_reference_segments`,
    orients each piece to the reference writing face and reports BOTH ``aligned_forward`` and
    ``aligned_reverse`` (negative control) metrics strictly over each model's own support mask.
    """
    out: dict[str, dict[str, Any]] = {}
    for mname in models:
        fwd_p, fwd_s, rev_p, rev_s = [], [], [], []
        ink_list, blank_list = [], []
        air_fwd_p, air_fwd_s, air_rev_p, air_rev_s = [], [], [], []
        aligned_pieces = 0
        flipped_pieces = 0

        for pname, cached in piece_maps_cache.items():
            if mname not in cached.get("model_fwd", {}) or mname not in cached.get("model_rev", {}):
                continue
            pgt = gt_by_piece.get(pname)
            if pgt is None:
                continue
            aligned_face = str(pgt.get("aligned_face", "+n"))
            has_geom = pgt.get("normal_alignment_cosine") is not None
            is_flipped = aligned_face == "-n"
            if has_geom:
                aligned_pieces += 1
                if is_flipped:
                    flipped_pieces += 1
                pf = cached["model_rev"][mname] if is_flipped else cached["model_fwd"][mname]
                sf = (
                    cached["model_supports_rev"][mname]
                    if is_flipped
                    else cached["model_supports_fwd"][mname]
                )
                pr = cached["model_fwd"][mname] if is_flipped else cached["model_rev"][mname]
                sr = (
                    cached["model_supports_fwd"][mname]
                    if is_flipped
                    else cached["model_supports_rev"][mname]
                )
                fwd_p.append(np.asarray(pf, dtype=np.float32).ravel())
                fwd_s.append(np.asarray(sf, dtype=bool).ravel())
                rev_p.append(np.asarray(pr, dtype=np.float32).ravel())
                rev_s.append(np.asarray(sr, dtype=bool).ravel())
                ink_list.append(np.asarray(pgt["ink"], dtype=bool).ravel())
                blank_list.append(np.asarray(pgt["blank_paper"], dtype=bool).ravel())

            air_mf = cached.get("air_model_fwd", {})
            air_mr = cached.get("air_model_rev", {})
            if mname in air_mf and mname in air_mr:
                apf = air_mr[mname] if is_flipped else air_mf[mname]
                asf = (
                    cached["air_supports_rev"][mname]
                    if is_flipped
                    else cached["air_supports_fwd"][mname]
                )
                apr = air_mf[mname] if is_flipped else air_mr[mname]
                asr = (
                    cached["air_supports_fwd"][mname]
                    if is_flipped
                    else cached["air_supports_rev"][mname]
                )
                air_fwd_p.append(np.asarray(apf, dtype=np.float32).ravel())
                air_fwd_s.append(np.asarray(asf, dtype=bool).ravel())
                air_rev_p.append(np.asarray(apr, dtype=np.float32).ravel())
                air_rev_s.append(np.asarray(asr, dtype=bool).ravel())

        if fwd_p:
            ink_cat = np.concatenate(ink_list)
            blank_cat = np.concatenate(blank_list)
            out[mname] = {
                "aligned_pieces": aligned_pieces,
                "normal_flipped_pieces": flipped_pieces,
                "aligned_forward": compute_pixel_support_metrics(
                    np.concatenate(fwd_p),
                    np.concatenate(fwd_s),
                    ink_mask=ink_cat,
                    blank_mask=blank_cat,
                    air_prob_map=np.concatenate(air_fwd_p) if air_fwd_p else None,
                    air_support_mask=np.concatenate(air_fwd_s) if air_fwd_s else None,
                    threshold=threshold,
                ),
                "aligned_reverse": compute_pixel_support_metrics(
                    np.concatenate(rev_p),
                    np.concatenate(rev_s),
                    ink_mask=ink_cat,
                    blank_mask=blank_cat,
                    air_prob_map=np.concatenate(air_rev_p) if air_rev_p else None,
                    air_support_mask=np.concatenate(air_rev_s) if air_rev_s else None,
                    threshold=threshold,
                ),
            }
    return out


def summarize_blind_retrieval(
    *,
    scroll_id: str,
    models: Sequence[str],
    pixel_size_um: float,
    screened_pieces: Sequence[dict[str, Any]],
    promoted_piece_names: Sequence[str],
    stage_a_windows: Sequence[dict[str, Any]],
    stage_b_promoted_windows: Sequence[dict[str, Any]],
    rejected_sample_info: dict[str, Any],
    rejected_sample_windows: Sequence[dict[str, Any]],
    per_model_pixel_metrics: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble the complete blind known-writing retrieval & false-alarm report."""
    exposures = classify_model_exposures(models, scroll_id)
    px_cm2 = (float(pixel_size_um) * 1e-4) ** 2
    promoted_set = {str(p) for p in promoted_piece_names}

    locked_core_cm2 = float(sum(float(p.get("locked_core_cm2", 0.0)) for p in screened_pieces))
    nominal_cm2 = float(
        sum(float(p.get("nominal_readable_cm2", p.get("approx_area_cm2", 0.0))) for p in screened_pieces)
    )
    unique_sources = len({str(p.get("source_piece_id", p.get("piece", ""))) for p in screened_pieces})

    sup_ink_px_total = int(sum(int(p.get("gt_ink_px", 0)) for p in screened_pieces))
    sup_blank_px_total = int(sum(int(p.get("gt_blank_px", 0)) for p in screened_pieces))
    sup_ink_cm2 = sup_ink_px_total * px_cm2
    sup_blank_cm2 = sup_blank_px_total * px_cm2

    pieces_with_writing = [
        str(p["piece"]) for p in screened_pieces if bool(p.get("has_known_writing"))
    ]
    pieces_with_writing_promoted = [p for p in pieces_with_writing if p in promoted_set]
    stage_a_piece_recall = (
        round(len(pieces_with_writing_promoted) / len(pieces_with_writing), 6)
        if pieces_with_writing
        else None
    )

    def _count_cats(windows: Sequence[dict[str, Any]]) -> dict[str, int]:
        counts = {
            "known_writing": 0,
            "verified_blank_papyrus": 0,
            "borderline_trace_ink": 0,
            "unsupervised_or_off_reference": 0,
        }
        for w in windows:
            cat = str((w.get("gt") or {}).get("category", "unsupervised_or_off_reference"))
            counts[cat] = counts.get(cat, 0) + 1
        return counts

    stage_a_cats = _count_cats(stage_a_windows)
    stage_b_cats = _count_cats(stage_b_promoted_windows)
    rej_cats = _count_cats(rejected_sample_windows)

    rej_pieces_with_writing = sorted(
        {
            str(w["piece"])
            for w in rejected_sample_windows
            if (w.get("gt") or {}).get("category") == "known_writing"
        }
    )
    weight = rejected_sample_info.get("sampling_weight")
    est_missed_writing_pieces = (
        round(float(len(rej_pieces_with_writing) * float(weight)), 2)
        if weight is not None
        else None
    )

    blank_promoted = stage_b_cats["verified_blank_papyrus"]
    blank_per_cm2_sup_blank = (
        round(blank_promoted / sup_blank_cm2, 4) if sup_blank_cm2 > 1e-6 else None
    )
    blank_per_cm2_locked = (
        round(blank_promoted / locked_core_cm2, 4) if locked_core_cm2 > 1e-6 else None
    )
    blank_per_cm2_nominal = round(blank_promoted / nominal_cm2, 4) if nominal_cm2 > 1e-6 else None

    # Partition per-model pixel metrics cleanly by exposure status
    pixel_by_exposure: dict[str, dict[str, Any]] = {"zero_exposure": {}, "exposed": {}, "other": {}}
    for mname, mdata in (per_model_pixel_metrics or {}).items():
        status = exposures["per_model"].get(mname, "unknown")
        if status == "zero_exposure":
            pixel_by_exposure["zero_exposure"][mname] = mdata
        elif status.startswith("exposed"):
            pixel_by_exposure["exposed"][mname] = mdata
        else:
            pixel_by_exposure["other"][mname] = mdata

    return {
        "scroll_id": str(scroll_id),
        "blind_protocol": {
            "reference_used_during_unwrapping": False,
            "reference_used_during_stage_a": False,
            "reference_used_during_stage_b": False,
            "post_hoc_gt_projection_only": True,
        },
        "model_exposure": exposures,
        "area_accounting": {
            "pieces_screened": len(screened_pieces),
            "unique_source_pieces_screened": unique_sources,
            "screened_locked_core_cm2": round(locked_core_cm2, 4),
            "screened_nominal_readable_cm2": round(nominal_cm2, 4),
            "supervised_ink_px": sup_ink_px_total,
            "supervised_blank_px": sup_blank_px_total,
            "supervised_ink_cm2": round(sup_ink_cm2, 4),
            "supervised_blank_cm2": round(sup_blank_cm2, 4),
        },
        "stage_a_survival": {
            "pieces_with_known_writing_total": len(pieces_with_writing),
            "pieces_with_known_writing_promoted": len(pieces_with_writing_promoted),
            "stage_a_piece_recall": stage_a_piece_recall,
            "known_writing_pieces_promoted_ids": pieces_with_writing_promoted,
            "known_writing_pieces_missed_ids": [
                p for p in pieces_with_writing if p not in promoted_set
            ],
            "window_counts": stage_a_cats,
        },
        "stage_a_rejected_sample_audit": {
            "seed": rejected_sample_info.get("seed"),
            "rejected_pool_count": rejected_sample_info.get("rejected_pool_count", 0),
            "sampled_count": rejected_sample_info.get("sampled_count", 0),
            "sampling_weight": weight,
            "sampled_pieces": rejected_sample_info.get("sampled_pieces", []),
            "window_counts": rej_cats,
            "known_writing_pieces_found_in_rejected_sample": rej_pieces_with_writing,
            "estimated_total_missed_known_writing_pieces": est_missed_writing_pieces,
        },
        "stage_b_retrieval": {
            "total_promoted_windows": len(stage_b_promoted_windows),
            "window_counts": stage_b_cats,
            "known_writing_windows_promoted": stage_b_cats["known_writing"],
            "blank_papyrus_windows_promoted": blank_promoted,
            "blank_promotions_per_cm2_supervised_blank": blank_per_cm2_sup_blank,
            "blank_promotions_per_cm2_screened_locked_core": blank_per_cm2_locked,
            "blank_promotions_per_cm2_screened_nominal": blank_per_cm2_nominal,
        },
        "pixel_metrics_by_exposure": pixel_by_exposure,
    }


def build_retrieval_blind_pack(
    out_dir: Path,
    *,
    panels: Sequence[dict[str, Any]],
    pixel_size_um: float,
    panel_px: int = 512,
    shared_mask: np.ndarray | None = None,
    seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export 100% unmarked grayscale blinded panels for fresh independent readers.

    Rejects any panel with 3-channel/color overlays (zero green ink outlines!), forwards optional
    per-panel ``shown_mask`` footprints so HerculeX holes render uniformly as ``background_gray=64``
    instead of black ``0`` telltales, and verifies the resulting ZIP with
    :func:`vesuvius_lab.deep_verify.verify_blinded_review_pack`.
    """
    validated_panels: list[dict[str, Any]] = []
    for spec in panels:
        arr = np.asarray(spec["prob_map"])
        if arr.ndim != 2:
            raise ValueError(
                f"Blinded retrieval panel must be unmarked 2D float map, got shape {arr.shape}"
            )
        prob = np.clip(arr.astype(np.float32), 0.0, 1.0)
        if not np.isfinite(prob).all():
            raise ValueError("Blinded retrieval panel contains non-finite values")
        item: dict[str, Any] = {
            "condition": str(spec["condition"]),
            "model_or_ensemble": str(spec.get("model_or_ensemble", "unknown")),
            "prob_map": prob,
            "extra": dict(spec.get("extra") or {}),
        }
        if spec.get("shown_mask") is not None:
            sm = np.asarray(spec["shown_mask"], dtype=bool)
            if sm.shape != prob.shape:
                raise ValueError(f"Panel shown_mask shape {sm.shape} != prob_map shape {prob.shape}")
            item["shown_mask"] = sm
        validated_panels.append(item)
    base_mask = (
        np.asarray(shared_mask, dtype=bool)
        if shared_mask is not None
        else np.ones((int(panel_px), int(panel_px)), dtype=bool)
    )
    pack = deep_verify.build_blinded_review_pack(
        out_dir,
        panels=validated_panels,
        shown_mask=base_mask,
        pixel_size_um=pixel_size_um,
        panel_px=int(panel_px),
        seed=seed,
        write_zip=True,
        metadata=metadata,
    )
    check = deep_verify.verify_blinded_review_pack(
        Path(pack["bundle_zip"]),
        key_path=Path(pack["key_path"]),
        commitment_path=Path(pack["commitment_path"]),
    )
    if not check["ok"]:
        raise RuntimeError(f"Blinded retrieval review pack verification failed: {check}")
    return pack


def load_manifest_reference_specs(
    manifest_path: Path, scroll_id: str
) -> list[dict[str, Any]]:
    """Extract pinned post-hoc reference segment URIs for ``scroll_id`` from a benchmark manifest."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for tier in (data.get("tiers") or {}).values():
        for seg in tier.get("segments") or []:
            if str(seg.get("sample_id")) == str(scroll_id):
                out.append(dict(seg))
    return out


def load_verified_eval_spec_bundle(
    spec_path: Path, *, require_freeze: bool = True
) -> dict[str, Any]:
    """Load an evaluation spec JSON strictly and verify its sibling ``FREEZE.json`` seal."""
    p = Path(spec_path)
    if not p.is_file():
        raise ValueError(f"Pre-registered evaluation spec not found: {p}")
    raw = p.read_bytes()
    raw_digest = hashlib.sha256(raw).hexdigest()
    spec = benchmark.load_json_strict(p)
    if not isinstance(spec, dict):
        raise TypeError(f"Evaluation spec {p} must be a JSON object")
    canon_digest = benchmark.canonical_sha256(spec)

    verified = False
    freeze_obj: dict[str, Any] | None = None
    freeze_digest: str | None = None
    freeze_file = p.parent / "FREEZE.json"
    if freeze_file.is_file():
        freeze = benchmark.load_json_strict(freeze_file)
        if not isinstance(freeze, dict):
            raise ValueError(f"{freeze_file} must be a JSON object")
        files_map = freeze.get("files") if isinstance(freeze.get("files"), dict) else {}
        expected = files_map.get(p.name) or freeze.get("spec_sha256")
        if expected is None:
            raise ValueError(f"{freeze_file} does not contain a digest entry for {p.name!r}")
        canon_mode = str(freeze.get("canonicalization", "json:")).lower()
        actual = raw_digest if canon_mode == "raw_bytes" else canon_digest
        if actual != str(expected).lower():
            raise ValueError(
                f"Evaluation spec FREEZE.json mismatch for {p.name}: got {actual}, expected {expected}"
            )
        if "freeze_digest" in freeze and files_map:
            recorded_fd = str(freeze["freeze_digest"]).lower()
            body_without_fd = {k: v for k, v in freeze.items() if k != "freeze_digest"}
            expected_files_fd = benchmark.canonical_sha256(files_map)
            expected_body_fd = benchmark.canonical_sha256(body_without_fd)
            if recorded_fd not in (expected_files_fd, expected_body_fd):
                raise ValueError(
                    f"FREEZE.json internal freeze_digest mismatch: "
                    f"got {freeze['freeze_digest']}, expected {expected_body_fd} (or legacy {expected_files_fd})"
                )
            freeze_digest = recorded_fd
        else:
            freeze_digest = benchmark.canonical_sha256(files_map) if files_map else canon_digest
        if "eval_spec_id" in freeze and str(freeze["eval_spec_id"]) != str(spec.get("spec_id")):
            raise ValueError(
                f"FREEZE.json eval_spec_id={freeze['eval_spec_id']!r} != spec_id={spec.get('spec_id')!r}"
            )
        freeze_obj = freeze
        verified = True

    sha_file = p.with_suffix(".sha256")
    if sha_file.is_file():
        expected_raw = sha_file.read_text(encoding="ascii").strip().split()[0].lower()
        if raw_digest != expected_raw and canon_digest != expected_raw:
            raise ValueError(
                f"Evaluation spec SHA-256 mismatch for {p}: got {raw_digest} (canon {canon_digest}), "
                f"expected {expected_raw}"
            )
        verified = True

    if require_freeze and not verified:
        raise ValueError(
            f"Evaluation spec {p} requires a sibling FREEZE.json or .sha256 seal"
        )
    return {
        "spec": spec,
        "spec_sha256": canon_digest,
        "freeze": freeze_obj,
        "freeze_digest": freeze_digest,
        "verified": verified,
    }


def load_and_verify_eval_spec(
    spec_path: Path, *, require_freeze: bool = False
) -> tuple[dict[str, Any], str]:
    """Load a pre-registered validation spec JSON and verify its ``FREEZE.json`` / ``.sha256`` seal."""
    bundle = load_verified_eval_spec_bundle(spec_path, require_freeze=require_freeze)
    return bundle["spec"], bundle["spec_sha256"]


def build_eval_spec_freeze(spec_path: Path) -> dict[str, Any]:
    """Build a deterministic canonical ``FREEZE.json`` payload sealing an evaluation spec file."""
    p = Path(spec_path)
    spec = benchmark.load_json_strict(p)
    if not isinstance(spec, dict) or not spec.get("spec_id"):
        raise ValueError(f"{p}: spec must be a JSON object with non-empty 'spec_id'")
    spec_sha = benchmark.canonical_sha256(spec)
    target = spec.get("target") or {}
    model_contract = spec.get("model_exposure_contract") or {}
    archived = spec.get("archived_published_predictions") or {}
    body: dict[str, Any] = {
        "algorithm": "sha256",
        "canonicalization": "json: sort_keys, separators=(',', ':'), ensure_ascii",
        "eval_spec_id": str(spec["spec_id"]),
        "files": {p.name: spec_sha},
        "freeze_format": 1,
        "sealed": {
            "target_scroll": target.get("scroll_id"),
            "target_volume_id": target.get("volume_id"),
            "target_unit": target.get("unit"),
            "u5_z_range": spec.get("u5_z_range") or target.get("u5_z_range"),
            "primary_models": model_contract.get("primary_models") or [],
            "archived_published_metrics_sha256": archived.get("source_metrics_sha256"),
            "approved_code_files": len(spec.get("approved_code_sha256") or {}),
        },
    }
    return {**body, "freeze_digest": benchmark.canonical_sha256(body)}


def retrieval_code_digests(
    repo_root: str | Path, files: Sequence[str] = RETRIEVAL_CODE_FILES
) -> dict[str, str]:
    """LF-normalized SHA-256 digests of every required retrieval evaluation/ranker/runner file."""
    root = Path(repo_root).resolve()
    digests: dict[str, str] = {}
    missing: list[str] = []
    for rel in files:
        fp = root / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        digests[rel] = hashlib.sha256(fp.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if missing:
        raise ValueError(f"Missing required retrieval evaluator files under {root}: {missing}")
    return digests


def git_eval_spec_state(spec_path: str | Path) -> dict[str, Any]:
    """Report whether BOTH the sealed eval spec + ``FREEZE.json`` and repo code are committed."""
    sp = Path(spec_path).resolve()
    spec_dir = sp.parent

    def _git(cwd: Path, *args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(cwd), *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    head = _git(spec_dir, "rev-parse", "HEAD")
    top_level = _git(spec_dir, "rev-parse", "--show-toplevel")
    if head is None or top_level is None:
        return {
            "state": "unknown",
            "head": None,
            "top_level": None,
            "spec_clean": False,
            "repo_clean": False,
            "detail": "not a git checkout (or git missing)",
        }
    resolved_top = str(Path(top_level).resolve())
    spec_status = _git(spec_dir, "status", "--porcelain", "--", sp.name, "FREEZE.json")
    tracked = _git(spec_dir, "ls-files", "--", sp.name, "FREEZE.json")
    repo_status = _git(Path(top_level), "status", "--porcelain")
    if spec_status is None or tracked is None or repo_status is None:
        return {
            "state": "unknown",
            "head": head,
            "top_level": resolved_top,
            "spec_clean": False,
            "repo_clean": False,
            "detail": "git status failed",
        }
    tracked_names = {Path(line).name for line in tracked.splitlines() if line.strip()}
    untracked = {sp.name, "FREEZE.json"} - tracked_names
    spec_clean = not bool(spec_status or untracked)
    repo_clean = not bool(repo_status)
    if not spec_clean or not repo_clean:
        details: list[str] = []
        if untracked:
            details.append(f"untracked seal files: {sorted(untracked)}")
        if spec_status:
            details.append(f"spec dir dirty: {spec_status}")
        if repo_status:
            details.append(f"repo working tree dirty: {repo_status}")
        return {
            "state": "dirty",
            "head": head,
            "top_level": resolved_top,
            "spec_clean": spec_clean,
            "repo_clean": repo_clean,
            "detail": "; ".join(details),
        }
    return {
        "state": "committed",
        "head": head,
        "top_level": resolved_top,
        "spec_clean": True,
        "repo_clean": True,
        "detail": "",
    }


def verify_retrieval_code_identity(
    spec_path: Path,
    *,
    eval_spec: dict[str, Any] | None = None,
    expected_paths: dict[str, str | Path] | None = None,
    expected_commit: str | None = None,
    require_committed_git: bool = False,
) -> dict[str, Any]:
    """Verify executing code identity, git commit cleanliness, and pinned ``approved_code_sha256``."""
    git_state = git_eval_spec_state(spec_path)
    top_str = git_state.get("top_level")
    code_digests: dict[str, str] = {}
    if top_str:
        top = Path(top_str).resolve()
        if expected_paths:
            mismatches: list[str] = []
            for rel, actual in sorted(expected_paths.items()):
                exp = (top / rel).resolve()
                act = Path(actual).resolve()
                if not exp.is_file():
                    mismatches.append(f"{rel}: expected tracked file missing at {exp}")
                elif act != exp:
                    mismatches.append(f"{rel}: loaded from {act}, expected {exp}")
            if mismatches:
                raise ValueError(
                    f"Executing evaluator code does not match checkout {top}: {'; '.join(mismatches)}"
                )
        if all((top / rel).is_file() for rel in RETRIEVAL_CODE_FILES):
            code_digests = retrieval_code_digests(top)

    if expected_commit is not None:
        exp_c = str(expected_commit).strip().lower()
        if not _HEX40_RE.fullmatch(exp_c):
            raise ValueError(f"--expected-commit must be 40 lowercase hex chars, got {expected_commit!r}")
        if str(git_state.get("head") or "").lower() != exp_c:
            raise ValueError(
                f"Git HEAD {git_state.get('head')!r} != --expected-commit {exp_c!r}"
            )

    pinned_code = (eval_spec or {}).get("approved_code_sha256")
    if isinstance(pinned_code, dict) and pinned_code:
        if not code_digests:
            raise ValueError(
                "Evaluation spec pins 'approved_code_sha256' but repository source files could not be verified"
            )
        bad_files: list[str] = []
        for rel, exp_sha in sorted(pinned_code.items()):
            got = code_digests.get(rel)
            if got is None and top_str and (Path(top_str) / rel).is_file():
                got = hashlib.sha256((Path(top_str) / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if got != str(exp_sha).lower():
                bad_files.append(f"{rel}: got {got}, expected {exp_sha}")
        if bad_files:
            raise ValueError(
                "Approved code identity mismatch against frozen eval spec: " + "; ".join(bad_files)
            )

    if require_committed_git and git_state.get("state") != "committed":
        raise ValueError(
            f"Registered evaluation requires a clean committed checkout & tracked freeze "
            f"(got state={git_state.get('state')!r}: {git_state.get('detail')})"
        )
    return {"git": git_state, "code_sha256": code_digests}


def verify_published_comparators_preflight(
    eval_spec: dict[str, Any], published_pred_dir: Path | None
) -> dict[str, str]:
    """Verify all frozen published comparator TIFF checksums BEFORE opening CT or running GPU."""
    archived = eval_spec.get("archived_published_predictions")
    if not isinstance(archived, dict):
        return {}
    files_sha = archived.get("files_sha256")
    if not isinstance(files_sha, dict) or not files_sha:
        return {}
    if published_pred_dir is None:
        raise ValueError(
            "Frozen evaluation spec requires archived published comparators "
            f"({len(files_sha)} pinned TIFFs); pass --published-pred-dir before running"
        )
    pred_root = Path(published_pred_dir)
    if not pred_root.is_dir():
        raise ValueError(f"--published-pred-dir does not exist or is not a directory: {pred_root}")

    verified: dict[str, str] = {}
    problems: list[str] = []
    for fname, expected_sha in sorted(files_sha.items()):
        fp = pred_root / fname
        if not fp.is_file():
            problems.append(f"missing pinned comparator TIFF {fp}")
            continue
        got = deep_verify.sha256_file(fp)
        if got != str(expected_sha).lower():
            problems.append(f"{fname}: SHA-256 mismatch (got {got}, expected {expected_sha})")
        else:
            verified[fname] = got

    expected_metrics_sha = archived.get("source_metrics_sha256")
    if expected_metrics_sha:
        for candidate in (pred_root / "metrics.json", pred_root.parent / "metrics.json"):
            if candidate.is_file():
                got_m = deep_verify.sha256_file(candidate)
                if got_m != str(expected_metrics_sha).lower():
                    problems.append(
                        f"{candidate}: archived metrics.json SHA-256 mismatch "
                        f"(got {got_m}, expected {expected_metrics_sha})"
                    )
                else:
                    verified["metrics.json"] = got_m
                break

    if problems:
        raise ValueError(
            "Published comparator preflight verification failed:\n  - " + "\n  - ".join(problems)
        )
    return verified


def validate_eval_spec_binding(
    eval_spec: dict[str, Any],
    *,
    target: dict[str, Any],
    effective_settings: dict[str, Any],
    manifest_freeze: dict[str, Any] | None,
    ref_specs: Sequence[dict[str, Any]],
    published_pred_dir: Path | None,
) -> dict[str, Any]:
    """Verify effective target, settings, reference segment identities, and comparators match spec."""
    problems: list[str] = []
    sp_target = eval_spec.get("target") or {}
    if sp_target.get("scroll_id") and str(target.get("sample_id")) != str(sp_target["scroll_id"]):
        problems.append(
            f"scroll_id {target.get('sample_id')!r} != frozen spec {sp_target['scroll_id']!r}"
        )
    if sp_target.get("volume_id") and str(target.get("volume_id")) != str(sp_target["volume_id"]):
        problems.append(
            f"volume_id {target.get('volume_id')!r} != frozen spec {sp_target['volume_id']!r}"
        )
    if (
        sp_target.get("pixel_size_um") is not None
        and abs(float(target["pixel_size_um"]) - float(sp_target["pixel_size_um"])) > 1e-6
    ):
        problems.append(
            f"pixel_size_um {target['pixel_size_um']} != frozen spec {sp_target['pixel_size_um']}"
        )
    if (
        sp_target.get("z_center") is not None
        and effective_settings.get("z_center") is not None
        and int(effective_settings["z_center"]) != int(sp_target["z_center"])
    ):
        problems.append(
            f"z_center {effective_settings['z_center']} != frozen spec {sp_target['z_center']}"
        )
    if (
        sp_target.get("unit_rows") is not None
        and int(effective_settings["unit_rows"]) != int(sp_target["unit_rows"])
    ):
        problems.append(
            f"unit_rows {effective_settings['unit_rows']} != frozen spec {sp_target['unit_rows']}"
        )
    sp_z_range = eval_spec.get("u5_z_range") or sp_target.get("u5_z_range")
    if isinstance(sp_z_range, list) and len(sp_z_range) == 2:
        eff_zr = effective_settings.get("u5_z_range")
        if eff_zr is None or [float(eff_zr[0]), float(eff_zr[1])] != [
            float(sp_z_range[0]),
            float(sp_z_range[1]),
        ]:
            problems.append(f"u5_z_range {eff_zr} != frozen spec {sp_z_range}")

    # Protocol parameter binding (geometry, cohort order, shortlist budgets, conventions, models)
    proto = eval_spec.get("protocol") or {}
    for key in (
        "normal_convention",
        "pixel_convention",
        "cohort_sort_order",
        "max_screen_pieces",
        "top_k_deep",
        "rejected_sample_k",
        "rejected_seed",
        "depth_shifts_vox",
    ):
        if key in proto and effective_settings.get(key) != proto[key]:
            problems.append(
                f"protocol.{key} {effective_settings.get(key)!r} != frozen spec {proto[key]!r}"
            )
    for fkey in (
        "max_ref_distance_vox",
        "max_cell_spread",
        "min_piece_area_cm2",
        "min_overlap_piece_area_cm2",
    ):
        if (
            fkey in proto
            and effective_settings.get(fkey) is not None
            and abs(float(effective_settings[fkey]) - float(proto[fkey])) > 1e-6
        ):
            problems.append(
                f"protocol.{fkey} {effective_settings[fkey]} != frozen spec {proto[fkey]}"
            )

    sp_primary = (eval_spec.get("model_exposure_contract") or {}).get("primary_models")
    if sp_primary and list(effective_settings.get("primary_models") or []) != list(sp_primary):
        problems.append(
            f"primary_models {effective_settings.get('primary_models')} != frozen spec {sp_primary}"
        )

    # Manifest freeze digest binding (when pinned by spec)
    ref_man = eval_spec.get("reference_manifest") or {}
    if ref_man.get("freeze_digest"):
        got_fd = (manifest_freeze or {}).get("freeze_digest")
        if str(got_fd).lower() != str(ref_man["freeze_digest"]).lower():
            problems.append(
                f"reference manifest freeze_digest {got_fd!r} != frozen spec {ref_man['freeze_digest']!r}"
            )

    # Named reference segment identity binding
    expected_segs = (
        eval_spec.get("reference_segments")
        or (eval_spec.get("u5_feasibility_grounding") or {}).get("segments")
        or []
    )
    by_long_id = {str(s.get("long_id") or s.get("segment_id")): s for s in ref_specs}
    verified_refs: list[dict[str, Any]] = []
    for exp in expected_segs:
        lid = str(exp.get("long_id") or exp.get("segment_id"))
        found = by_long_id.get(lid)
        if found is None:
            problems.append(f"required reference segment {lid!r} missing from frozen manifest")
            continue
        if exp.get("segment_id") and str(found.get("segment_id")) != str(exp["segment_id"]):
            problems.append(
                f"reference {lid}: segment_id {found.get('segment_id')!r} != {exp['segment_id']!r}"
            )
        if sp_target.get("volume_id") and str(found.get("volume_id")) != str(sp_target["volume_id"]):
            problems.append(
                f"reference {lid}: volume_id {found.get('volume_id')!r} != {sp_target['volume_id']!r}"
            )
        if exp.get("native_hw"):
            sv_shape = found.get("surface_volume_shape_zyx")
            if not (isinstance(sv_shape, list) and len(sv_shape) == 3 and sv_shape[1:] == list(exp["native_hw"])):
                problems.append(
                    f"reference {lid}: native shape {sv_shape} != frozen spec {exp['native_hw']}"
                )
        labels = found.get("labels") or {}
        if not labels.get("uri") or not (labels.get("inventory") or {}).get("level"):
            problems.append(f"reference {lid}: missing pinned label URI or inventory level")
        verified_refs.append(
            {
                "long_id": lid,
                "segment_id": str(found.get("segment_id")),
                "volume_id": str(found.get("volume_id")),
                "label_level": str((labels.get("inventory") or {}).get("level", "")),
                "inklabels_level_sha256": (
                    (labels.get("inventory") or {})
                    .get(f"inklabels_level_{(labels.get('inventory') or {}).get('level', '')}", {})
                    .get("sha256")
                ),
                "supervision_level_sha256": (
                    (labels.get("inventory") or {})
                    .get(f"supervision_level_{(labels.get('inventory') or {}).get('level', '')}", {})
                    .get("sha256")
                ),
            }
        )

    if problems:
        raise ValueError(
            "Run configuration violates frozen evaluation spec:\n  - " + "\n  - ".join(problems)
        )

    verified_comparators = verify_published_comparators_preflight(eval_spec, published_pred_dir)
    return {
        "verified_references": verified_refs,
        "verified_comparators": verified_comparators,
    }


def find_3d_bbox_overlapping_pieces(
    exported_entries: Sequence[dict[str, Any]],
    references: Sequence[ReferenceSegmentGT],
    *,
    max_distance_vox: float = 8.0,
) -> list[dict[str, Any]]:
    """Post-hoc discover EVERY exported HerculeX piece whose 3D bbox overlaps a reference segment.

    Closes the top-N area screening blind spot (e.g. screening only 80 of 895+ pieces) while
    remaining strictly separate from the pure-blind Stage A shortlist.
    """
    ref_boxes = [
        (ref.segment_id, ref.bbox_min - float(max_distance_vox), ref.bbox_max + float(max_distance_vox))
        for ref in references
        if ref.bbox_min is not None and ref.bbox_max is not None
    ]
    if not ref_boxes:
        return []
    hits: list[dict[str, Any]] = []
    for entry in exported_entries:
        folder = Path(str(entry["folder"]))
        if not (folder / "meta.json").is_file():
            continue
        mesh = tifxyz.read_tifxyz(folder)
        if not mesh.valid.any():
            continue
        pts = np.asarray(mesh.xyz, dtype=np.float64)[:, mesh.valid]
        p_min, p_max = pts.min(axis=1), pts.max(axis=1)
        matched_ids = [
            seg_id
            for seg_id, r_min, r_max in ref_boxes
            if not (np.any(p_max < r_min) or np.any(p_min > r_max))
        ]
        if matched_ids:
            hits.append({**entry, "bbox_overlapping_segments": matched_ids})
    return hits


def enumerate_covered_writing_windows(
    piece_gt: dict[str, Any],
    eval_support_mask: np.ndarray,
    *,
    pixel_size_um: float,
    published_prob_hw: np.ndarray | None = None,
    target_area_cm2: float = 1.0,
    stride_frac: float = 0.5,
    min_coverage: float = 0.40,
) -> list[dict[str, Any]]:
    """Enumerate all candidate-grid windows on a piece classified by post-hoc ground truth."""
    sup = np.asarray(eval_support_mask, dtype=bool)
    h, w = sup.shape
    ideal_win = hunter.physical_window_px(target_area_cm2, pixel_size_um)
    win = min(ideal_win, h, w)
    if win < 64:
        return []
    stride = max(32, round(win * stride_frac))
    ys = list(range(0, max(1, h - win + 1), stride))
    if ys[-1] != h - win:
        ys.append(h - win)
    xs = list(range(0, max(1, w - win + 1), stride))
    if xs[-1] != w - win:
        xs.append(w - win)
    out: list[dict[str, Any]] = []
    for y0 in ys:
        for x0 in xs:
            if float(sup[y0 : y0 + win, x0 : x0 + win].mean()) < min_coverage:
                continue
            gt_cls = classify_candidate_window(
                y0,
                x0,
                win,
                piece_gt=piece_gt,
                eval_support_mask=sup,
                published_prob_hw=published_prob_hw,
            )
            out.append({"y0": int(y0), "x0": int(x0), "size_px": int(win), "gt": gt_cls})
    return out


def compute_window_auroc(
    windows: Sequence[dict[str, Any]],
    *,
    positive_categories: Sequence[str] = ("known_writing",),
    negative_categories: Sequence[str] = ("verified_blank_papyrus",),
) -> dict[str, Any]:
    """Compute ROC-AUC of candidate window ``score`` separating known writing vs verified blank."""
    pos_set = set(positive_categories)
    neg_set = set(negative_categories)
    scores: list[float] = []
    labels: list[bool] = []
    pos_n = 0
    neg_n = 0
    for w in windows:
        cat = str((w.get("gt") or {}).get("category", ""))
        if cat in pos_set:
            scores.append(float(w.get("score", 0.0)))
            labels.append(True)
            pos_n += 1
        elif cat in neg_set:
            scores.append(float(w.get("score", 0.0)))
            labels.append(False)
            neg_n += 1
    auc = (
        metrics.roc_auc(np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=bool))
        if (pos_n > 0 and neg_n > 0)
        else None
    )
    return {
        "auroc": round(float(auc), 6) if auc is not None else None,
        "positive_windows": pos_n,
        "negative_windows": neg_n,
    }


def load_published_predictions_dir(
    pred_dir: Path,
    *,
    sample_id: str,
    segment_short_id: str,
    models: Sequence[str] = ("argus_v3", "argus_v3_ik_clean"),
    expected_sha256s: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Load archived published-surface forward predictions (``uint8 / 255.0``) & verify SHA-256."""
    import tifffile

    root = Path(pred_dir)
    out: dict[str, np.ndarray] = {}
    for m in models:
        fname = f"{sample_id}_{segment_short_id}_{m}_forward.tif"
        fp = root / fname
        if not fp.is_file():
            raise ValueError(f"Archived published prediction not found: {fp}")
        if expected_sha256s and fname in expected_sha256s:
            got_sha = deep_verify.sha256_file(fp)
            if got_sha != str(expected_sha256s[fname]).lower():
                raise ValueError(
                    f"Published prediction SHA-256 mismatch for {fname}: "
                    f"got {got_sha}, expected {expected_sha256s[fname]}"
                )
        arr = tifffile.imread(fp)
        if arr.dtype == np.uint8:
            prob = arr.astype(np.float32) / 255.0
        else:
            prob = np.clip(arr.astype(np.float32), 0.0, 1.0)
        out[str(m)] = prob
    if "argus_v3" in out and "argus_v3_ik_clean" in out:
        out["unet_family_mean"] = (0.5 * (out["argus_v3"] + out["argus_v3_ik_clean"])).astype(
            np.float32
        )
    return out


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 16 or b.size != a.size:
        return None
    va = a.astype(np.float64) - float(np.mean(a))
    vb = b.astype(np.float64) - float(np.mean(b))
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _patch_canonical_key(segment_id: str, patch_id: int) -> str:
    """Canonical short patch identifier matching recon & spec (e.g. ``20260220213127_p2``)."""
    short = str(segment_id).split("-", 1)[0]
    return f"{short}_p{int(patch_id)}"


class StreamingReferenceEvaluator:
    """Memory-bounded unique-reference-pixel evaluator for dense D1, per-patch P1, and clean air.

    Maintains fixed per-reference-segment canvases (O(reference area), independent of the number of
    candidate HerculeX pieces scanned). For every reference pixel ``(ry, rx)`` and model ``m``,
    retains strictly ONE geometrically selected HerculeX observation: the pixel with the smallest
    3D sheet offset ``distance_vox`` (breaking exact ties deterministically by ascending piece name).
    Both D1 (dense HerculeX vs archived published renders) and P1 (per-patch & pooled sparse labels)
    read from these exact same unique-reference-pixel canvases, eliminating overlapping-piece pixel
    duplication and bounding peak host RAM.
    """

    def __init__(
        self,
        models: Sequence[str],
        references: Sequence[ReferenceSegmentGT],
        *,
        z_range: tuple[float, float] | None = None,
        ink_threshold: float = 0.50,
        bg_threshold: float = 0.20,
        air_threshold: float = 0.50,
    ) -> None:
        self.models = [str(m) for m in models]
        self.references = list(references)
        self.z_range = (float(z_range[0]), float(z_range[1])) if z_range is not None else None
        self.ink_threshold = float(ink_threshold)
        self.bg_threshold = float(bg_threshold)
        self.air_threshold = float(air_threshold)

        self._piece_names: list[str] = []
        self._seg_state: list[dict[str, Any]] = []
        for ref in self.references:
            h_ref, w_ref = ref.supervision_mask_hw.shape
            valid_u5 = np.asarray(ref.valid_surface_hw, dtype=bool).copy()
            if self.z_range is not None and ref.z_coords_hw is not None:
                z0, z1 = self.z_range
                valid_u5 &= (
                    np.isfinite(ref.z_coords_hw)
                    & (ref.z_coords_hw >= z0)
                    & (ref.z_coords_hw <= z1)
                )
            self._seg_state.append(
                {
                    "ref": ref,
                    "h_ref": h_ref,
                    "w_ref": w_ref,
                    "valid_u5": valid_u5,
                    "sup_u5": valid_u5 & ref.supervision_mask_hw,
                    "best_dist_m": {
                        m: np.full((h_ref, w_ref), np.inf, dtype=np.float32) for m in self.models
                    },
                    "best_piece_m": {
                        m: np.full((h_ref, w_ref), -1, dtype=np.int32) for m in self.models
                    },
                    "hx_fwd_canvas": {
                        m: np.zeros((h_ref, w_ref), dtype=np.float16) for m in self.models
                    },
                    "hx_rev_canvas": {
                        m: np.zeros((h_ref, w_ref), dtype=np.float16) for m in self.models
                    },
                    "hx_cov_canvas": {
                        m: np.zeros((h_ref, w_ref), dtype=bool) for m in self.models
                    },
                }
            )
        self._air_counts: dict[str, dict[str, int]] = {
            m: {"fwd_n": 0, "fwd_hits": 0, "rev_n": 0, "rev_hits": 0} for m in self.models
        }
        self._pieces_added = 0

    def add_piece(
        self,
        piece_name: str,
        piece_maps: dict[str, Any],
        piece_gt: dict[str, Any],
    ) -> None:
        """Stream one piece's aligned predictions & air counts into the fixed reference canvases."""
        pname = str(piece_name)
        piece_idx = len(self._piece_names)
        self._piece_names.append(pname)
        self._pieces_added += 1

        is_flipped = str(piece_gt.get("aligned_face", "+n")) == "-n"
        air_mf = piece_maps.get("air_model_fwd") or {}
        air_mr = piece_maps.get("air_model_rev") or {}
        thr = self.air_threshold
        for m in self.models:
            if m in air_mf and m in air_mr:
                apf = air_mr[m] if is_flipped else air_mf[m]
                asf = (
                    piece_maps["air_supports_rev"][m]
                    if is_flipped
                    else piece_maps["air_supports_fwd"][m]
                )
                apr = air_mf[m] if is_flipped else air_mr[m]
                asr = (
                    piece_maps["air_supports_fwd"][m]
                    if is_flipped
                    else piece_maps["air_supports_rev"][m]
                )
                asf_b = np.asarray(asf, dtype=bool)
                asr_b = np.asarray(asr, dtype=bool)
                if asf_b.any():
                    self._air_counts[m]["fwd_n"] += int(asf_b.sum())
                    self._air_counts[m]["fwd_hits"] += int(
                        (np.asarray(apf, dtype=np.float32)[asf_b] >= thr).sum()
                    )
                if asr_b.any():
                    self._air_counts[m]["rev_n"] += int(asr_b.sum())
                    self._air_counts[m]["rev_hits"] += int(
                        (np.asarray(apr, dtype=np.float32)[asr_b] >= thr).sum()
                    )

        if piece_gt.get("normal_alignment_cosine") is None:
            return
        seg_idx_map = piece_gt.get("ref_segment_idx")
        if seg_idx_map is None:
            return
        p_dist = np.asarray(piece_gt["distance_vox"], dtype=np.float32)
        ry = np.asarray(piece_gt["ref_row_px"], dtype=np.int64)
        rx = np.asarray(piece_gt["ref_col_px"], dtype=np.int64)

        for r_idx, st in enumerate(self._seg_state):
            hit = np.asarray(seg_idx_map == r_idx, dtype=bool)
            if not hit.any():
                continue
            w_ref = st["w_ref"]
            for m in self.models:
                if m not in piece_maps.get("model_fwd", {}) or m not in piece_maps.get("model_rev", {}):
                    continue
                pf = piece_maps["model_rev"][m] if is_flipped else piece_maps["model_fwd"][m]
                sf = (
                    piece_maps["model_supports_rev"][m]
                    if is_flipped
                    else piece_maps["model_supports_fwd"][m]
                )
                pr = piece_maps["model_fwd"][m] if is_flipped else piece_maps["model_rev"][m]
                sr = (
                    piece_maps["model_supports_fwd"][m]
                    if is_flipped
                    else piece_maps["model_supports_rev"][m]
                )
                ok = hit & np.asarray(sf, dtype=bool) & np.asarray(sr, dtype=bool)
                if not ok.any():
                    continue
                yy, xx = ry[ok], rx[ok]
                dd = p_dist[ok]
                order = np.argsort(dd, kind="mergesort")
                yy_s, xx_s, dd_s = yy[order], xx[order], dd[order]
                flat = yy_s * w_ref + xx_s
                _, first_idx = np.unique(flat, return_index=True)
                yy_u, xx_u, dd_u = yy_s[first_idx], xx_s[first_idx], dd_s[first_idx]
                vf_u = np.asarray(pf, dtype=np.float16)[ok][order][first_idx]
                vr_u = np.asarray(pr, dtype=np.float16)[ok][order][first_idx]

                cur_d = st["best_dist_m"][m][yy_u, xx_u]
                cur_p = st["best_piece_m"][m][yy_u, xx_u]
                better = dd_u < cur_d
                tied = (dd_u == cur_d) & (cur_p >= 0)
                if tied.any():
                    tie_wins = np.array(
                        [pname < self._piece_names[int(p_i)] for p_i in cur_p[tied]],
                        dtype=bool,
                    )
                    better[tied] = tie_wins
                if not better.any():
                    continue
                by, bx, bd = yy_u[better], xx_u[better], dd_u[better]
                st["hx_fwd_canvas"][m][by, bx] = vf_u[better]
                st["hx_rev_canvas"][m][by, bx] = vr_u[better]
                st["hx_cov_canvas"][m][by, bx] = True
                st["best_dist_m"][m][by, bx] = bd
                st["best_piece_m"][m][by, bx] = piece_idx

    def air_metrics(self) -> dict[str, dict[str, Any]]:
        """Streaming clean-air FPR & pixel support denominators per model."""
        out: dict[str, dict[str, Any]] = {}
        for m, c in self._air_counts.items():
            fn, fh = c["fwd_n"], c["fwd_hits"]
            rn, rh = c["rev_n"], c["rev_hits"]
            out[m] = {
                "aligned_forward": {
                    "evaluated_air_px": fn,
                    "air_hits": fh,
                    "air_fpr": round(float(fh / fn), 6) if fn > 0 else None,
                },
                "aligned_reverse": {
                    "evaluated_air_px": rn,
                    "air_hits": rh,
                    "air_fpr": round(float(rh / rn), 6) if rn > 0 else None,
                },
            }
        return out

    def dense_report(self) -> dict[str, Any]:
        """Compute D1 dense HerculeX-vs-published metrics across all unique U5 reference pixels."""
        per_segment: dict[str, Any] = {}
        pooled_valid_u5_px = 0
        pooled_covered_u5_px = 0
        pooled_sup_u5_px = 0
        pooled_sup_covered_u5_px = 0
        pooled_offsets: list[np.ndarray] = []
        pooled_pairs: dict[str, dict[str, list[np.ndarray]]] = {
            m: {"pub": [], "hx_fwd": [], "hx_rev": []} for m in self.models
        }
        missing_comparators_by_seg: dict[str, list[str]] = {}
        missing_comparator_models: set[str] = set()

        for st in self._seg_state:
            ref: ReferenceSegmentGT = st["ref"]
            valid_u5 = st["valid_u5"]
            sup_u5 = st["sup_u5"]
            any_cov = np.zeros((st["h_ref"], st["w_ref"]), dtype=bool)
            for cov_mask in st["hx_cov_canvas"].values():
                any_cov |= cov_mask
            best_dist = (
                np.minimum.reduce(list(st["best_dist_m"].values()))
                if st["best_dist_m"]
                else np.full((st["h_ref"], st["w_ref"]), np.inf, dtype=np.float32)
            )
            cov_u5 = valid_u5 & any_cov
            sup_cov_u5 = sup_u5 & any_cov

            n_val = int(valid_u5.sum())
            n_cov = int(cov_u5.sum())
            n_sup = int(sup_u5.sum())
            n_sup_cov = int(sup_cov_u5.sum())
            pooled_valid_u5_px += n_val
            pooled_covered_u5_px += n_cov
            pooled_sup_u5_px += n_sup
            pooled_sup_covered_u5_px += n_sup_cov

            dists_u5 = best_dist[cov_u5 & np.isfinite(best_dist)]
            if dists_u5.size:
                pooled_offsets.append(dists_u5)

            seg_models_out: dict[str, Any] = {}
            pub_map_dict = ref.published_pred_hw or {}
            seg_missing: list[str] = []
            for m in self.models:
                if m not in pub_map_dict:
                    seg_missing.append(m)
                    missing_comparator_models.add(m)
                    continue
                eval_m = valid_u5 & st["hx_cov_canvas"][m]
                if not eval_m.any():
                    continue
                pv = np.asarray(pub_map_dict[m], dtype=np.float32)[eval_m]
                hf = st["hx_fwd_canvas"][m][eval_m].astype(np.float32)
                hr = st["hx_rev_canvas"][m][eval_m].astype(np.float32)
                pooled_pairs[m]["pub"].append(pv)
                pooled_pairs[m]["hx_fwd"].append(hf)
                pooled_pairs[m]["hx_rev"].append(hr)
                seg_models_out[m] = _dense_agreement_stats(
                    pv, hf, hr, ink_threshold=self.ink_threshold, bg_threshold=self.bg_threshold
                )
            if seg_missing:
                missing_comparators_by_seg[ref.segment_id] = seg_missing

            per_segment[ref.segment_id] = {
                "u5_valid_px": n_val,
                "u5_covered_px": n_cov,
                "u5_sheet_coverage": round(n_cov / n_val, 6) if n_val > 0 else None,
                "u5_supervised_px": n_sup,
                "u5_supervised_covered_px": n_sup_cov,
                "u5_supervised_coverage": round(n_sup_cov / n_sup, 6) if n_sup > 0 else None,
                "median_sheet_offset_vox": round(float(np.median(dists_u5)), 4) if dists_u5.size else None,
                "p90_sheet_offset_vox": round(float(np.percentile(dists_u5, 90)), 4) if dists_u5.size else None,
                "models": seg_models_out,
            }

        all_off = np.concatenate(pooled_offsets) if pooled_offsets else np.array([], dtype=np.float32)
        agg_models: dict[str, Any] = {}
        for m in self.models:
            if pooled_pairs[m]["pub"]:
                agg_models[m] = _dense_agreement_stats(
                    np.concatenate(pooled_pairs[m]["pub"]),
                    np.concatenate(pooled_pairs[m]["hx_fwd"]),
                    np.concatenate(pooled_pairs[m]["hx_rev"]),
                    ink_threshold=self.ink_threshold,
                    bg_threshold=self.bg_threshold,
                )

        return {
            "z_range": list(self.z_range) if self.z_range is not None else None,
            "pieces_evaluated": self._pieces_added,
            "whole_u5_valid_px": pooled_valid_u5_px,
            "whole_u5_covered_px": pooled_covered_u5_px,
            "whole_u5_sheet_coverage": (
                round(pooled_covered_u5_px / pooled_valid_u5_px, 6) if pooled_valid_u5_px > 0 else None
            ),
            "u5_supervised_px": pooled_sup_u5_px,
            "u5_supervised_covered_px": pooled_sup_covered_u5_px,
            "u5_supervised_coverage": (
                round(pooled_sup_covered_u5_px / pooled_sup_u5_px, 6) if pooled_sup_u5_px > 0 else None
            ),
            "median_sheet_offset_vox": round(float(np.median(all_off)), 4) if all_off.size else None,
            "p90_sheet_offset_vox": round(float(np.percentile(all_off, 90)), 4) if all_off.size else None,
            "comparators_complete": len(missing_comparator_models) == 0,
            "missing_comparator_models": sorted(missing_comparator_models),
            "missing_comparators_by_segment": missing_comparators_by_seg,
            "models": agg_models,
            "per_segment": per_segment,
        }

    def per_patch_report(self) -> dict[str, Any]:
        """Compute unique-reference-pixel P1 metrics per named supervised patch & pooled U5."""
        patches_out: list[dict[str, Any]] = []
        patches_by_key: dict[str, dict[str, Any]] = {}
        pooled_sup_total_px = 0
        pooled_sup_cov_any_px = 0
        pooled_by_model: dict[str, dict[str, list[np.ndarray]]] = {
            m: {"fwd": [], "rev": [], "ink": []} for m in self.models
        }
        pooled_cov_by_model: dict[str, int] = {m: 0 for m in self.models}

        for st in self._seg_state:
            ref: ReferenceSegmentGT = st["ref"]
            if ref.patch_labels_hw is None:
                continue
            valid_u5 = st["valid_u5"]
            n_patches = int(ref.patch_labels_hw.max())
            for pid in range(1, n_patches + 1):
                pmask_u5 = valid_u5 & (ref.patch_labels_hw == pid)
                total_px = int(pmask_u5.sum())
                if total_px == 0:
                    continue
                ink_u5 = pmask_u5 & ref.ink_mask_hw
                ink_total = int(ink_u5.sum())
                blank_total = total_px - ink_total
                pooled_sup_total_px += total_px

                any_cov = np.zeros(pmask_u5.shape, dtype=bool)
                model_res: dict[str, Any] = {}
                for m in self.models:
                    eval_m = pmask_u5 & st["hx_cov_canvas"][m]
                    any_cov |= eval_m
                    ev_n = int(eval_m.sum())
                    pooled_cov_by_model[m] += ev_n
                    if ev_n > 0:
                        pf = st["hx_fwd_canvas"][m][eval_m].astype(np.float32)
                        pr = st["hx_rev_canvas"][m][eval_m].astype(np.float32)
                        y_ink = ref.ink_mask_hw[eval_m]
                        ev_ink = int(y_ink.sum())
                        ev_blank = ev_n - ev_ink
                        pooled_by_model[m]["fwd"].append(pf)
                        pooled_by_model[m]["rev"].append(pr)
                        pooled_by_model[m]["ink"].append(y_ink)
                        f_auc = metrics.roc_auc(pf, y_ink) if (ev_ink > 0 and ev_blank > 0) else None
                        r_auc = metrics.roc_auc(pr, y_ink) if (ev_ink > 0 and ev_blank > 0) else None
                    else:
                        ev_ink = 0
                        ev_blank = 0
                        f_auc = None
                        r_auc = None
                    model_res[m] = {
                        "evaluated_px": ev_n,
                        "evaluated_ref_px": ev_n,
                        "evaluated_ink_px": ev_ink,
                        "evaluated_blank_px": ev_blank,
                        "patch_coverage": round(ev_n / total_px, 6),
                        "aligned_forward_auc": round(float(f_auc), 6) if f_auc is not None else None,
                        "aligned_reverse_auc": round(float(r_auc), 6) if r_auc is not None else None,
                        "forward_minus_reverse_auc": (
                            round(float(f_auc) - float(r_auc), 6)
                            if (f_auc is not None and r_auc is not None)
                            else None
                        ),
                    }
                covered_ref_px = int(any_cov.sum())
                pooled_sup_cov_any_px += covered_ref_px
                pkey = _patch_canonical_key(ref.segment_id, pid)
                rec = {
                    "patch_key": pkey,
                    "segment_id": ref.segment_id,
                    "patch_id": pid,
                    "u5_supervised_px": total_px,
                    "u5_ink_px": ink_total,
                    "u5_blank_px": blank_total,
                    "u5_covered_ref_px": covered_ref_px,
                    "patch_coverage": round(covered_ref_px / total_px, 6),
                    "models": model_res,
                }
                patches_out.append(rec)
                patches_by_key[pkey] = rec

        pooled_models_out: dict[str, Any] = {}
        for m in self.models:
            if pooled_by_model[m]["fwd"]:
                pf_all = np.concatenate(pooled_by_model[m]["fwd"])
                pr_all = np.concatenate(pooled_by_model[m]["rev"])
                y_all = np.concatenate(pooled_by_model[m]["ink"])
                ev_n = int(y_all.size)
                ev_ink = int(y_all.sum())
                ev_blank = ev_n - ev_ink
                f_auc = metrics.roc_auc(pf_all, y_all) if (ev_ink > 0 and ev_blank > 0) else None
                r_auc = metrics.roc_auc(pr_all, y_all) if (ev_ink > 0 and ev_blank > 0) else None
            else:
                ev_n = ev_ink = ev_blank = 0
                f_auc = r_auc = None
            pooled_models_out[m] = {
                "evaluated_ref_px": ev_n,
                "evaluated_ink_px": ev_ink,
                "evaluated_blank_px": ev_blank,
                "u5_supervised_coverage": (
                    round(pooled_cov_by_model[m] / pooled_sup_total_px, 6)
                    if pooled_sup_total_px > 0
                    else None
                ),
                "aligned_forward_auc": round(float(f_auc), 6) if f_auc is not None else None,
                "aligned_reverse_auc": round(float(r_auc), 6) if r_auc is not None else None,
                "forward_minus_reverse_auc": (
                    round(float(f_auc) - float(r_auc), 6)
                    if (f_auc is not None and r_auc is not None)
                    else None
                ),
            }

        return {
            "z_range": list(self.z_range) if self.z_range is not None else None,
            "unique_reference_pixel_selection": "closest_piece_distance_vox_tiebreak_piece_name",
            "patch_count": len(patches_out),
            "u5_supervised_px": pooled_sup_total_px,
            "u5_supervised_covered_px": pooled_sup_cov_any_px,
            "u5_supervised_coverage": (
                round(pooled_sup_cov_any_px / pooled_sup_total_px, 6)
                if pooled_sup_total_px > 0
                else None
            ),
            "pooled_u5_unique_ref_pixels": pooled_models_out,
            "patches": patches_out,
            "patches_by_key": patches_by_key,
        }


def evaluate_dense_herculex_vs_published(
    models: Sequence[str],
    references: Sequence[ReferenceSegmentGT],
    piece_maps_cache: dict[str, dict[str, Any]],
    gt_by_piece: dict[str, dict[str, Any]],
    *,
    z_range: tuple[float, float] | None = None,
    ink_threshold: float = 0.50,
    bg_threshold: float = 0.20,
) -> dict[str, Any]:
    """Dense main validation: compare raw HerculeX U-Net predictions against archived published renders."""
    ev = StreamingReferenceEvaluator(
        models,
        references,
        z_range=z_range,
        ink_threshold=ink_threshold,
        bg_threshold=bg_threshold,
    )
    for pname in sorted(piece_maps_cache):
        pgt = gt_by_piece.get(pname)
        if pgt is not None:
            ev.add_piece(pname, piece_maps_cache[pname], pgt)
    return ev.dense_report()


def _dense_agreement_stats(
    pub: np.ndarray,
    hx_fwd: np.ndarray,
    hx_rev: np.ndarray,
    *,
    ink_threshold: float = 0.50,
    bg_threshold: float = 0.20,
) -> dict[str, Any]:
    r_fwd = _pearson_r(pub, hx_fwd)
    r_rev = _pearson_r(pub, hx_rev)
    r_delta = round(r_fwd - r_rev, 6) if (r_fwd is not None and r_rev is not None) else None
    pub_hi = pub >= float(ink_threshold)
    hx_hi = hx_fwd >= float(ink_threshold)
    inter = int((pub_hi & hx_hi).sum())
    n_pub_hi = int(pub_hi.sum())
    n_hx_hi = int(hx_hi.sum())
    dice = round(float(2 * inter / (n_pub_hi + n_hx_hi)), 6) if (n_pub_hi + n_hx_hi) > 0 else None
    rec = round(float(inter / n_pub_hi), 6) if n_pub_hi > 0 else None
    margin_on_hi = (
        round(float(np.mean(hx_fwd[pub_hi]) - np.mean(hx_rev[pub_hi])), 6) if n_pub_hi > 0 else None
    )
    proxy_mask = pub_hi | (pub < float(bg_threshold))
    proxy_auc_f = (
        metrics.roc_auc(hx_fwd[proxy_mask], pub_hi[proxy_mask])
        if (n_pub_hi > 0 and int((pub < float(bg_threshold)).sum()) > 0)
        else None
    )
    proxy_auc_r = (
        metrics.roc_auc(hx_rev[proxy_mask], pub_hi[proxy_mask])
        if (n_pub_hi > 0 and int((pub < float(bg_threshold)).sum()) > 0)
        else None
    )
    return {
        "evaluated_px": int(pub.size),
        "published_hi_px": n_pub_hi,
        "dense_pearson_corr_forward": round(r_fwd, 6) if r_fwd is not None else None,
        "dense_pearson_corr_reverse": round(r_rev, 6) if r_rev is not None else None,
        "dense_corr_forward_minus_reverse": r_delta,
        "high_prob_ink_agreement_dice": dice,
        "high_prob_ink_recall_at_050": rec,
        "aligned_forward_vs_reverse_mean_margin": margin_on_hi,
        "dense_proxy_auc_forward": round(float(proxy_auc_f), 6) if proxy_auc_f is not None else None,
        "dense_proxy_auc_reverse": round(float(proxy_auc_r), 6) if proxy_auc_r is not None else None,
    }


def compute_per_patch_sparse_label_metrics(
    models: Sequence[str],
    references: Sequence[ReferenceSegmentGT],
    piece_maps_cache: dict[str, dict[str, Any]],
    gt_by_piece: dict[str, dict[str, Any]],
    *,
    z_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compute unique-reference-pixel per-patch AUC, fwd-rev AUC, and coverage inside ``z_range``."""
    ev = StreamingReferenceEvaluator(models, references, z_range=z_range)
    for pname in sorted(piece_maps_cache):
        pgt = gt_by_piece.get(pname)
        if pgt is not None:
            ev.add_piece(pname, piece_maps_cache[pname], pgt)
    return ev.per_patch_report()


def verify_ranker_null_gate(
    *,
    max_score: float = 15.0,
    min_positive_score: float = 30.0,
    max_positive_reverse_score: float = 5.0,
    pixel_size_um: float = 9.366,
) -> dict[str, Any]:
    """Run deterministic adversarial null + positive controls on live ``hunter``.

    Adversarial negative controls (ALL must score ``< max_score``):
      1. Two-face random blobs (isotropic & elongated)
      2. Single-sided solid recto-fiber clouds (#96 blocks & smooth Gaussian sigma=35)
      3. One-sided parallel fibers (horizontal 5x40, narrow 4x25, 45-deg rotated 4x35) & crossed H+V
      4. One-sided curved crackle networks (zero-crossings sigma=30 in [0.25, 0.75], sigma=45,
         and broken curved crackle arcs)

    Known-writing positive control (prevents degenerate all-zero rankers):
      5. BCE-smoothed [0.25, 0.75] synthetic Greek text (forward >= ``min_positive_score``,
         reversed face < ``max_positive_reverse_score``).
    """
    h = w = 1152
    mask = np.ones((h, w), dtype=bool)

    def _best(name: str, fwd: np.ndarray, opp: np.ndarray, face: str = "+n") -> float:
        hits = hunter.rank_piece_candidates(
            name,
            face,
            {"unet": fwd},
            {"unet": opp},
            mask,
            pixel_size_um=pixel_size_um,
            target_area_cm2=1.0,
            max_candidates=2,
        )
        return max([c.score for c in hits], default=0.0)

    def _blob(rng: np.random.Generator, sy: float, sx: float, fr: float, pk: float, base: float = 0.0) -> np.ndarray:
        z = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), (sy, sx))
        z = (z - z.mean()) / max(float(z.std()), 1e-6)
        t = float(np.quantile(z, 1.0 - fr))
        return (base + (pk - base) / (1.0 + np.exp(-(z - t) / 0.25))).astype(np.float32)

    # 1. Two-face random blobs
    max_blob = 0.0
    for idx, (sy, sx, frac, peak) in enumerate(((12, 12, 0.08, 0.95), (5, 40, 0.08, 0.95))):
        rng = np.random.default_rng(idx)
        fwd, opp = _blob(rng, sy, sx, frac, peak), _blob(rng, sy, sx, frac, peak)
        max_blob = max(max_blob, _best("null_blob", fwd, opp, "+n"), _best("null_blob", opp, fwd, "-n"))

    # 2. Single-sided solid recto-fiber clouds (#96 blocks + smooth Gaussian sigma=35)
    cloud_fwd = np.full((h, w), 0.04, dtype=np.float32)
    cloud_opp = np.full((h, w), 0.03, dtype=np.float32)
    for ry0, ry1, rx0, rx1 in (
        (60, 320, 80, 340),
        (80, 300, 450, 700),
        (120, 360, 780, 1020),
        (450, 710, 120, 390),
        (480, 740, 500, 760),
        (800, 1020, 200, 500),
    ):
        cloud_fwd[ry0:ry1, rx0:rx1] = 0.86
    smooth_cloud = _blob(np.random.default_rng(7), 35.0, 35.0, 0.15, 0.90, base=0.10)
    max_cloud = max(
        _best("cloud_null", cloud_fwd, cloud_opp, "-n"),
        _best("smooth_cloud", smooth_cloud, np.full((h, w), 0.10, dtype=np.float32), "+n"),
    )

    # 3. One-sided elongated fibers (0 deg, narrow, 45 deg rotated, and crossed H+V)
    fiber_scores: dict[str, float] = {}
    flat_18 = np.full((h, w), 0.18, dtype=np.float32)
    fiber_scores["parallel_5x40"] = _best(
        "fiber_5x40", _blob(np.random.default_rng(0), 5.0, 40.0, 0.08, 0.85, base=0.18), flat_18
    )
    fiber_scores["parallel_4x25"] = _best(
        "fiber_4x25", _blob(np.random.default_rng(1), 4.0, 25.0, 0.06, 0.80, base=0.18), flat_18
    )
    z_rot_src = ndimage.gaussian_filter(
        np.random.default_rng(10).standard_normal((1600, 1600)).astype(np.float32), (4.0, 35.0)
    )
    z_rot = ndimage.rotate(z_rot_src, 45.0, reshape=False)[224 : 224 + h, 224 : 224 + w]
    z_rot = (z_rot - z_rot.mean()) / max(float(z_rot.std()), 1e-6)
    t_rot = float(np.quantile(z_rot, 0.92))
    fwd_rot = (0.18 + 0.67 / (1.0 + np.exp(-(z_rot - t_rot) / 0.25))).astype(np.float32)
    fiber_scores["rotated_45_4x35"] = _best("fiber_rot45", fwd_rot, flat_18)

    fh = _blob(np.random.default_rng(21), 4.0, 35.0, 0.04, 1.0, base=0.0)
    fv = _blob(np.random.default_rng(22), 35.0, 4.0, 0.04, 1.0, base=0.0)
    fiber_scores["crossed_hv"] = _best(
        "fiber_crossed", (0.18 + 0.67 * np.maximum(fh, fv)).astype(np.float32), flat_18
    )
    max_fiber = max(fiber_scores.values())

    # 4. One-sided curved crackle networks (zero-crossing contours + broken curved arcs)
    crackle_scores: dict[str, float] = {}
    flat_25 = np.full((h, w), 0.25, dtype=np.float32)
    for label, seed, sig, q_frac, lo, amp in (
        ("zero_cross_s30_seed1", 1, 30.0, 0.10, 0.25, 0.50),
        ("zero_cross_s45_seed2", 2, 45.0, 0.07, 0.20, 0.65),
    ):
        zc = ndimage.gaussian_filter(
            np.random.default_rng(seed).standard_normal((h, w)).astype(np.float32), sig
        )
        ac = np.abs((zc - zc.mean()) / max(float(zc.std()), 1e-6))
        qc = float(np.quantile(ac, q_frac))
        lines = 1.0 / (1.0 + np.exp(np.clip((ac - qc) / max(0.25 * qc, 1e-6), -50.0, 50.0)))
        crackle_scores[label] = _best(
            label,
            (lo + amp * lines).astype(np.float32),
            np.full((h, w), lo, dtype=np.float32),
        )
    z1 = ndimage.gaussian_filter(np.random.default_rng(4).standard_normal((h, w)).astype(np.float32), 30.0)
    z2 = ndimage.gaussian_filter(np.random.default_rng(5).standard_normal((h, w)).astype(np.float32), 50.0)
    a1 = np.abs((z1 - z1.mean()) / max(float(z1.std()), 1e-6))
    q1 = float(np.quantile(a1, 0.14))
    broken = (1.0 / (1.0 + np.exp(np.clip((a1 - q1) / max(0.25 * q1, 1e-6), -50.0, 50.0)))) * (z2 > 0)
    crackle_scores["broken_curved_arcs_s30"] = _best(
        "broken_crackle", (0.25 + 0.50 * broken).astype(np.float32), flat_25
    )
    max_crackle = max(crackle_scores.values())

    # 5. Known-writing positive control (BCE-smoothed [0.25, 0.75]-regime synthetic Greek letters)
    greek = np.zeros((h, w), dtype=bool)
    for row in range(5):
        for col in range(5):
            y0 = 100 + row * 190
            x0 = 100 + col * 190
            greek[y0 : y0 + 110, x0 : x0 + 18] = True
            greek[y0 : y0 + 18, x0 : x0 + 85] = True
            greek[y0 + 46 : y0 + 64, x0 : x0 + 68] = True
            greek[y0 + 92 : y0 + 110, x0 : x0 + 85] = True
    halo = ndimage.gaussian_filter(greek.astype(np.float32), sigma=6.0)
    pos_fwd = np.clip(
        0.18 + 0.68 * np.clip(halo / max(float(halo.max()), 1e-6), 0.0, 1.0), 0.0, 1.0
    ).astype(np.float32)
    pos_opp = np.full((h, w), 0.18, dtype=np.float32)
    pos_fwd_score = _best("pos_greek_bce", pos_fwd, pos_opp, "+n")
    pos_rev_score = _best("pos_greek_bce_rev", pos_opp, pos_fwd, "-n")

    max_overall = max(max_blob, max_cloud, max_fiber, max_crackle)
    null_ok = bool(max_overall < float(max_score))
    positive_ok = bool(
        pos_fwd_score >= float(min_positive_score)
        and pos_rev_score < float(max_positive_reverse_score)
    )
    return {
        "max_two_face_blob_score": round(float(max_blob), 4),
        "max_single_sided_cloud_score": round(float(max_cloud), 4),
        "max_one_sided_fiber_score": round(float(max_fiber), 4),
        "one_sided_fiber_scores": {k: round(float(v), 4) for k, v in fiber_scores.items()},
        "max_one_sided_crackle_score": round(float(max_crackle), 4),
        "one_sided_crackle_scores": {k: round(float(v), 4) for k, v in crackle_scores.items()},
        "max_null_score": round(float(max_overall), 4),
        "threshold": float(max_score),
        "positive_control_forward_score": round(float(pos_fwd_score), 4),
        "positive_control_reverse_score": round(float(pos_rev_score), 4),
        "min_positive_score": float(min_positive_score),
        "max_positive_reverse_score": float(max_positive_reverse_score),
        "null_passed": null_ok,
        "positive_control_passed": positive_ok,
        "passed": bool(null_ok and positive_ok),
    }


# ------------------------------------------------------------------------------------------
# Verifiable Dual-Reader B1 Ledger & Scoring Protocol
# ------------------------------------------------------------------------------------------


def _read_retrieval_bundle_manifest(bundle_zip: Path) -> tuple[str, dict[str, Any], list[str]]:
    import zipfile

    check = deep_verify.verify_blinded_review_pack(bundle_zip)
    bundle_sha = str(check["bundle_sha256"])
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    panel_ids = [str(e["panel_id"]) for e in manifest.get("panels") or []]
    return bundle_sha, manifest, panel_ids


def _validate_b1_response_bytes(
    raw: bytes, *, expected_bundle_sha256: str, expected_panel_ids: Sequence[str]
) -> tuple[dict[str, Any], str, str]:
    """Validate one blind reader's response JSON strictly against the bundle manifest."""
    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=benchmark._reject_duplicate_keys,
            parse_constant=benchmark._reject_constant,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid B1 response JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise TypeError("B1 response must be a JSON object")
    if obj.get("schema") != B1_RESPONSE_SCHEMA:
        raise ValueError(f"B1 response schema must be {B1_RESPONSE_SCHEMA!r}, got {obj.get('schema')!r}")
    if str(obj.get("bundle_sha256") or "").lower() != str(expected_bundle_sha256).lower():
        raise ValueError(
            f"B1 response bundle_sha256={obj.get('bundle_sha256')!r} != bundle {expected_bundle_sha256!r}"
        )
    if obj.get("independent") is not True:
        raise ValueError("B1 response must declare independent=true")
    reviewer_raw = obj.get("reviewer")
    if not isinstance(reviewer_raw, str) or not reviewer_raw.strip():
        raise ValueError("B1 response must include a non-empty string 'reviewer'")
    reader_id = blind_review._reader_id(reviewer_raw)
    if not reader_id:
        raise ValueError("B1 response 'reviewer' normalizes to empty string")
    panels = obj.get("panels")
    if not isinstance(panels, list):
        raise TypeError("B1 response 'panels' must be a list")

    seen: set[str] = set()
    problems: list[str] = []
    for idx, entry in enumerate(panels):
        if not isinstance(entry, dict):
            problems.append(f"panels[{idx}] is not an object")
            continue
        pid = entry.get("panel_id")
        sc = entry.get("score")
        if not isinstance(pid, str) or not pid:
            problems.append(f"panels[{idx}] missing string panel_id")
            continue
        if pid in seen:
            problems.append(f"duplicate panel_id {pid!r}")
        seen.add(pid)
        if type(sc) is not int or sc not in (0, 1, 2, 3):
            problems.append(f"panel {pid!r}: score must be integer in {{0,1,2,3}}, got {sc!r}")
    expected_set = set(expected_panel_ids)
    missing = sorted(expected_set - seen)
    extra = sorted(seen - expected_set)
    if missing:
        problems.append(f"missing {len(missing)} panel_id(s): {missing[:5]}")
    if extra:
        problems.append(f"unexpected {len(extra)} panel_id(s): {extra[:5]}")
    if problems:
        raise ValueError("B1 response validation failed: " + "; ".join(problems))
    return obj, reader_id, hashlib.sha256(raw).hexdigest()


def declare_b1_roster(
    bundle_zip: Path,
    readers: Sequence[str],
    *,
    ledger_dir: Path,
    min_readers: int = B1_DEFAULT_MIN_READERS,
) -> dict[str, Any]:
    """Immutably declare the independent B1 reader roster bound to ``bundle_sha256``."""
    bundle_sha, _, panel_ids = _read_retrieval_bundle_manifest(Path(bundle_zip))
    norm = [blind_review._reader_id(str(r)) for r in readers]
    if any(not r for r in norm):
        raise ValueError("Reader IDs must be non-empty")
    if len(set(norm)) != len(norm):
        raise ValueError("Reader IDs must be distinct after normalization")
    if len(norm) < int(min_readers):
        raise ValueError(f"Declare at least {int(min_readers)} distinct independent readers")

    ledger = Path(ledger_dir)
    ledger.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "retrieval_b1_roster_v1",
        "bundle_sha256": bundle_sha,
        "panel_count": len(panel_ids),
        "readers": sorted(norm),
    }
    raw = benchmark.canonical_json_bytes(payload)
    with FileLock(str(ledger / B1_LOCK_NAME)):
        roster_path = ledger / B1_ROSTER_NAME
        if not roster_path.exists() and any(ledger.glob("*.response.json")):
            raise ValueError("B1 responses already exist in ledger before roster declaration")
        blind_review.write_immutable(roster_path, raw)
    return {
        "bundle_sha256": bundle_sha,
        "declared_readers": sorted(norm),
        "roster_path": str(roster_path),
        "declared_roster_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _load_b1_roster(ledger: Path, bundle_sha: str) -> tuple[list[str], str]:
    roster_path = ledger / B1_ROSTER_NAME
    if not roster_path.is_file():
        raise ValueError(f"Declare the B1 reader roster first ({roster_path} missing)")
    raw = roster_path.read_bytes()
    obj = json.loads(raw.decode("utf-8"))
    if str(obj.get("bundle_sha256") or "").lower() != bundle_sha.lower():
        raise ValueError("B1 declared roster belongs to a different bundle_sha256")
    readers = obj.get("readers")
    if not isinstance(readers, list) or len(readers) < B1_DEFAULT_MIN_READERS:
        raise ValueError("Invalid B1 declared roster")
    return [str(r) for r in readers], hashlib.sha256(raw).hexdigest()


def _b1_response_snapshot(ledger: Path, reader_id: str) -> Path:
    return ledger / f"{benchmark.canonical_sha256(reader_id)}.response.json"


def commit_b1_response(
    bundle_zip: Path,
    response_path: Path,
    *,
    ledger_dir: Path,
) -> dict[str, Any]:
    """Validate and immutably commit one declared reader's blind B1 response before unsealing."""
    bundle_sha, _, panel_ids = _read_retrieval_bundle_manifest(Path(bundle_zip))
    raw = Path(response_path).read_bytes()
    _, reader_id, resp_sha = _validate_b1_response_bytes(
        raw, expected_bundle_sha256=bundle_sha, expected_panel_ids=panel_ids
    )
    ledger = Path(ledger_dir)
    if not ledger.is_dir():
        raise ValueError("Declare the B1 reader roster before committing responses")
    with FileLock(str(ledger / B1_LOCK_NAME)):
        declared, roster_sha = _load_b1_roster(ledger, bundle_sha)
        if reader_id not in declared:
            raise ValueError(f"Reader {reader_id!r} is not on the declared B1 roster {declared}")
        snap = _b1_response_snapshot(ledger, reader_id)
        if (ledger / B1_BALLOT_NAME).exists() and not snap.exists():
            raise ValueError("B1 ballot is already sealed; no new reader response can be added")
        blind_review.write_immutable(snap, raw)
        binding = benchmark.canonical_json_bytes(
            {
                "bundle_sha256": bundle_sha,
                "declared_roster_sha256": roster_sha,
                "reader_id": reader_id,
                "response_sha256": resp_sha,
            }
        )
        blind_review.write_immutable(snap.with_suffix(".commit.json"), binding)
    return {
        "bundle_sha256": bundle_sha,
        "reader_id": reader_id,
        "response_sha256": resp_sha,
        "declared_roster_sha256": roster_sha,
        "committed_file": str(snap),
    }


def seal_b1_ballot(bundle_zip: Path, *, ledger_dir: Path) -> dict[str, Any]:
    """Seal the B1 ballot once every declared reader has committed, before opening ``blind_key.json``."""
    bundle_sha, _, panel_ids = _read_retrieval_bundle_manifest(Path(bundle_zip))
    ledger = Path(ledger_dir)
    with FileLock(str(ledger / B1_LOCK_NAME)):
        declared, roster_sha = _load_b1_roster(ledger, bundle_sha)
        hashes: dict[str, str] = {}
        for reader in declared:
            snap = _b1_response_snapshot(ledger, reader)
            if not snap.is_file():
                raise ValueError(f"Declared B1 reader {reader!r} has not committed a response")
            raw = snap.read_bytes()
            _, rid, rsha = _validate_b1_response_bytes(
                raw, expected_bundle_sha256=bundle_sha, expected_panel_ids=panel_ids
            )
            if rid != reader:
                raise ValueError(f"Committed response filed under {reader!r} belongs to {rid!r}")
            expected_bind = benchmark.canonical_json_bytes(
                {
                    "bundle_sha256": bundle_sha,
                    "declared_roster_sha256": roster_sha,
                    "reader_id": reader,
                    "response_sha256": rsha,
                }
            )
            if snap.with_suffix(".commit.json").read_bytes() != expected_bind:
                raise ValueError(f"Committed B1 binding mismatch for reader {reader!r}")
            hashes[reader] = rsha
        existing = sorted(p.name for p in ledger.glob("*.response.json"))
        expected_files = sorted(_b1_response_snapshot(ledger, r).name for r in declared)
        if existing != expected_files:
            raise ValueError("B1 ledger contains responses from undeclared readers")
        payload = {
            "schema": "retrieval_b1_pre_unseal_ballot_v1",
            "bundle_sha256": bundle_sha,
            "panel_count": len(panel_ids),
            "declared_roster_sha256": roster_sha,
            "response_sha256": dict(sorted(hashes.items())),
        }
        raw_ballot = benchmark.canonical_json_bytes(payload)
        ballot_path = ledger / B1_BALLOT_NAME
        blind_review.write_immutable(ballot_path, raw_ballot)
    return {
        "bundle_sha256": bundle_sha,
        "declared_roster_sha256": roster_sha,
        "pre_unseal_sha256": hashlib.sha256(raw_ballot).hexdigest(),
        "ballot_path": str(ballot_path),
        "declared_readers": sorted(declared),
        "response_sha256": payload["response_sha256"],
    }


def score_committed_b1_review(
    bundle_zip: Path,
    *,
    key_path: Path,
    commitment_path: Path,
    ledger_dir: Path,
    eval_spec: dict[str, Any],
) -> dict[str, Any]:
    """Verify the sealed B1 ballot & commitment, open ``blind_key.json``, and score every reader."""
    b_zip = Path(bundle_zip)
    k_path = Path(key_path)
    c_path = Path(commitment_path)
    ledger = Path(ledger_dir)

    check = deep_verify.verify_blinded_review_pack(b_zip, key_path=k_path, commitment_path=c_path)
    bundle_sha = str(check["bundle_sha256"])
    key_sha = deep_verify.sha256_file(k_path)
    comm_sha = deep_verify.sha256_file(c_path)
    _, _, panel_ids = _read_retrieval_bundle_manifest(b_zip)

    ballot_path = ledger / B1_BALLOT_NAME
    if not ballot_path.is_file():
        raise ValueError(
            f"Pre-unseal ballot {ballot_path} not found; run seal_b1_ballot before scoring blind_key.json"
        )
    raw_ballot = ballot_path.read_bytes()
    ballot = json.loads(raw_ballot.decode("utf-8"))
    pre_unseal_sha = hashlib.sha256(raw_ballot).hexdigest()
    declared, roster_sha = _load_b1_roster(ledger, bundle_sha)
    if (
        str(ballot.get("bundle_sha256") or "").lower() != bundle_sha.lower()
        or str(ballot.get("declared_roster_sha256") or "").lower() != roster_sha.lower()
    ):
        raise ValueError("Pre-unseal ballot does not match bundle_sha256 or declared roster")

    b1_cfg = (eval_spec.get("pass_fail_criteria") or {}).get("B1_fresh_dual_blind_readers") or {}
    min_readers = int(b1_cfg.get("min_readers", B1_DEFAULT_MIN_READERS))
    min_panels = int(b1_cfg.get("min_panels", 30))
    pos_cut = int(b1_cfg.get("positive_score_threshold", 2))
    min_acc = float(b1_cfg.get("min_discrimination_accuracy", 0.80))
    min_bacc = float(b1_cfg.get("min_balanced_accuracy", min_acc))
    elig_pos = set(b1_cfg.get("eligible_positive_truth_classes") or B1_ELIGIBLE_POSITIVE_CLASSES)
    elig_neg = set(b1_cfg.get("eligible_negative_truth_classes") or B1_ELIGIBLE_NEGATIVE_CLASSES)

    if len(declared) < min_readers:
        raise ValueError(f"Declared B1 roster has {len(declared)} readers, spec requires >= {min_readers}")

    key_data = benchmark.load_json_strict(k_path)
    key_panels = key_data.get("panels") or []
    truth_by_pid: dict[str, bool] = {}
    subclass_by_pid: dict[str, str] = {}
    per_segment_counts: dict[str, dict[str, int]] = {}
    unique_pos_locs: set[str] = set()
    n_pos = n_neg = n_labeled_pos = 0

    for entry in key_panels:
        pid = str(entry["panel_id"])
        extra = entry.get("extra") or {}
        subclass = str(extra.get("truth_subclass") or extra.get("gt_category") or entry.get("condition") or "")
        if subclass in elig_pos:
            is_pos = True
            n_pos += 1
            if subclass == "known_writing":
                n_labeled_pos += 1
            loc_key = str(
                extra.get("physical_location_id")
                or f"{extra.get('piece', pid)}:{extra.get('y0', 0)}:{extra.get('x0', 0)}"
            )
            unique_pos_locs.add(loc_key)
        elif subclass in elig_neg:
            is_pos = False
            n_neg += 1
        else:
            raise ValueError(
                f"Panel {pid!r} has ineligible truth subclass {subclass!r}; "
                f"allowed positives={sorted(elig_pos)}, negatives={sorted(elig_neg)}"
            )
        truth_by_pid[pid] = is_pos
        subclass_by_pid[pid] = subclass
        segs = extra.get("matched_segments") or []
        seg_name = str(extra.get("primary_segment_id") or (segs[0] if segs else "_unassigned"))
        bucket = per_segment_counts.setdefault(seg_name, {"total": 0, "positive": 0, "negative": 0})
        bucket["total"] += 1
        bucket["positive" if is_pos else "negative"] += 1

    ballot_hashes = ballot.get("response_sha256") or {}
    if sorted(ballot_hashes) != sorted(declared):
        raise ValueError("Pre-unseal ballot readers do not match declared roster")

    readers_out: dict[str, Any] = {}
    pred_vecs: list[list[bool]] = []
    passing_readers = 0
    for reader in sorted(declared):
        snap = _b1_response_snapshot(ledger, reader)
        raw = snap.read_bytes()
        resp, rid, rsha = _validate_b1_response_bytes(
            raw, expected_bundle_sha256=bundle_sha, expected_panel_ids=panel_ids
        )
        if rid != reader or rsha != str(ballot_hashes[reader]).lower():
            raise ValueError(f"Committed response digest mismatch for reader {reader!r}")
        scores_map = {str(p["panel_id"]): int(p["score"]) for p in resp["panels"]}
        tp = tn = fp = fn = 0
        preds: list[bool] = []
        for pid in sorted(panel_ids):
            y_true = truth_by_pid[pid]
            y_pred = scores_map[pid] >= pos_cut
            preds.append(y_pred)
            if y_true and y_pred:
                tp += 1
            elif not y_true and not y_pred:
                tn += 1
            elif not y_true and y_pred:
                fp += 1
            else:
                fn += 1
        pred_vecs.append(preds)
        total = tp + tn + fp + fn
        acc = float((tp + tn) / total) if total > 0 else 0.0
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        bacc = 0.5 * (tpr + tnr)
        r_passed = bool(acc >= min_acc and bacc >= min_bacc)
        if r_passed:
            passing_readers += 1
        readers_out[reader] = {
            "reader_id": reader,
            "independent": True,
            "complete": True,
            "response_sha256": rsha,
            "positive_score_threshold": pos_cut,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": round(acc, 6),
            "balanced_accuracy": round(bacc, 6),
            "positive_tpr": round(tpr, 6),
            "negative_tnr": round(tnr, 6),
            "passed": r_passed,
        }

    inter_agreement: float | None = None
    if len(pred_vecs) >= 2:
        pairs = []
        for i in range(len(pred_vecs)):
            for j in range(i + 1, len(pred_vecs)):
                eq = sum(1 for a, b in zip(pred_vecs[i], pred_vecs[j]) if a == b)
                pairs.append(eq / max(1, len(pred_vecs[i])))
        inter_agreement = round(float(np.mean(pairs)), 6)

    all_passed = passing_readers == len(declared) and passing_readers >= min_readers
    mean_acc = round(float(np.mean([r["accuracy"] for r in readers_out.values()])), 6)
    min_reader_acc = round(float(min(r["accuracy"] for r in readers_out.values())), 6)
    return {
        "verified": True,
        "scored_utc": datetime.now(UTC).isoformat(),
        "bundle_sha256": bundle_sha,
        "key_sha256": key_sha,
        "commitment_sha256": comm_sha,
        "declared_roster_sha256": roster_sha,
        "pre_unseal_sha256": pre_unseal_sha,
        "panel_count": len(panel_ids),
        "min_panels": min_panels,
        "positive_panel_count": n_pos,
        "labeled_positive_panel_count": n_labeled_pos,
        "negative_panel_count": n_neg,
        "unique_positive_physical_locations": len(unique_pos_locs),
        "per_segment_counts": per_segment_counts,
        "score_conversion_rule": f"score >= {pos_cut} -> positive_writing; score < {pos_cut} -> negative_control",
        "min_readers": min_readers,
        "reader_count": len(declared),
        "passing_readers": passing_readers,
        "all_readers_passed": all_passed,
        "mean_reader_accuracy": mean_acc,
        "min_reader_accuracy": min_reader_acc,
        "inter_reader_agreement": inter_agreement,
        "readers": readers_out,
        "passed": bool(all_passed and len(panel_ids) >= min_panels),
    }


def _verify_b1_review_record(
    b1_review: Any, *, min_readers: int, min_acc: float, min_bacc: float
) -> tuple[bool, list[str], dict[str, Any]]:
    """Strictly verify a committed dual-reader B1 review object (rejecting unbound scalars)."""
    if not isinstance(b1_review, dict):
        return False, ["b1_verified_review must be a verified dict from score_committed_b1_review"], {}
    problems: list[str] = []
    if b1_review.get("verified") is not True:
        problems.append("b1_verified_review.verified is not True")
    for hkey in ("bundle_sha256", "key_sha256", "declared_roster_sha256", "pre_unseal_sha256"):
        val = str(b1_review.get(hkey) or "").lower()
        if not _HEX64_RE.fullmatch(val):
            problems.append(f"b1_verified_review.{hkey} is not a valid 64-hex SHA-256")
    readers = b1_review.get("readers")
    if not isinstance(readers, dict) or len(readers) < min_readers:
        problems.append(
            f"b1_verified_review requires >= {min_readers} distinct committed reader records"
        )
        return False, problems, {}
    norm_ids = [blind_review._reader_id(str(k)) for k in readers]
    if len(set(norm_ids)) != len(norm_ids):
        problems.append("b1_verified_review reader IDs are not distinct after normalization")
    passing = 0
    for rid, rrec in sorted(readers.items()):
        if not isinstance(rrec, dict):
            problems.append(f"reader {rid!r} record is not a dict")
            continue
        if rrec.get("independent") is not True or rrec.get("complete") is not True:
            problems.append(f"reader {rid!r} is not marked independent and complete")
            continue
        if not _HEX64_RE.fullmatch(str(rrec.get("response_sha256") or "").lower()):
            problems.append(f"reader {rid!r} missing 64-hex response_sha256")
            continue
        acc = rrec.get("accuracy")
        bacc = rrec.get("balanced_accuracy")
        if acc is None or bacc is None:
            problems.append(f"reader {rid!r} missing accuracy or balanced_accuracy")
            continue
        if float(acc) >= min_acc and float(bacc) >= min_bacc:
            passing += 1
    if problems:
        return False, problems, {}
    return (
        True,
        [],
        {
            "reader_count": len(readers),
            "passing_readers": passing,
            "all_readers_passed": passing == len(readers) and passing >= min_readers,
            "mean_reader_accuracy": b1_review.get("mean_reader_accuracy"),
            "min_reader_accuracy": b1_review.get("min_reader_accuracy"),
            "inter_reader_agreement": b1_review.get("inter_reader_agreement"),
            "bundle_sha256": b1_review.get("bundle_sha256"),
            "pre_unseal_sha256": b1_review.get("pre_unseal_sha256"),
        },
    )


def evaluate_spec_verdict(
    spec: dict[str, Any],
    *,
    dense_metrics: dict[str, Any] | None,
    per_patch_metrics: dict[str, Any] | None = None,
    pixel_metrics: dict[str, dict[str, Any]] | None = None,
    window_auroc_writing_vs_opposite: float | None = None,
    labeled_writing_windows_total: int | None = None,
    labeled_writing_windows_promoted: int | None = None,
    opposite_face_windows_total: int | None = None,
    opposite_face_false_promotion_rate: float | None = None,
    blind_shortlist_metrics: dict[str, Any] | None = None,
    measured_air_fpr: float | None = None,
    measured_air_px: int | None = None,
    ranker_null_result: dict[str, Any] | None = None,
    blind_panel_summary: dict[str, Any] | None = None,
    b1_verified_review: dict[str, Any] | None = None,
    run_valid: bool = True,
    invalid_reasons: Sequence[str] = (),
) -> dict[str, Any]:
    """Evaluate pre-registered D1/P1/R1/B1 gates and the explicit decision rule.

    Enforces:
      - ``INVALID_OR_INCOMPLETE_RUN`` whenever required comparators, per-patch inputs, ranker
        control suite results, or run bindings are missing/invalid (never conflated with
        ``SURFACE_BOTTLENECK``).
      - ``P1`` on ALL named U5 supervised patches using unique geometrically selected reference
        pixels (missing patch or undefined AUC fails P1).
      - ``R1`` on independently labeled ``known_writing`` (separate from proxy positives),
        requiring minimum window counts, actual promotion recall at the cutoff, pure-blind
        shortlist recovery at the frozen hunt budget, clean-air support + FPR, and adversarial
        plus positive ranker controls.
      - ``B1`` strictly from two distinct committed independent reader records bound to
        ``bundle_sha256`` before key reveal (never from an unbound scalar float).
    """
    crit = spec["pass_fail_criteria"]
    d1_cfg = crit["D1_dense_herculex_vs_published_u5"]
    p1_cfg = crit["P1_sparse_u5_label_check"]
    r1_cfg = crit["R1_ranker_and_negative_controls"]
    b1_cfg = crit["B1_fresh_dual_blind_readers"]
    branches = spec.get("branching_decisions") or {}

    inv_reasons: list[str] = [str(r) for r in invalid_reasons]
    if not run_valid and not inv_reasons:
        inv_reasons.append("run_valid=False")

    dm = dense_metrics or {}
    if dense_metrics is None:
        inv_reasons.append("missing dense_metrics")
    else:
        missing_comp = list(dm.get("missing_comparator_models") or [])
        checked_missing = [m for m in d1_cfg["models_checked"] if m in missing_comp]
        if checked_missing or dm.get("comparators_complete") is False:
            inv_reasons.append(
                f"missing required archived published comparators for D1: {checked_missing or missing_comp}"
            )
        elif int(dm.get("whole_u5_covered_px", 0)) > 0 and not any(
            m in (dm.get("models") or {}) for m in d1_cfg["models_checked"]
        ):
            inv_reasons.append(
                "dense_metrics has covered U5 pixels but zero comparator model correlations (missing comparators)"
            )

    if per_patch_metrics is None or not isinstance(per_patch_metrics.get("patches"), list):
        inv_reasons.append("missing per_patch_metrics for P1 named-patch evaluation")

    if not isinstance(ranker_null_result, dict) or not all(
        k in ranker_null_result
        for k in (
            "max_null_score",
            "max_one_sided_crackle_score",
            "max_one_sided_fiber_score",
            "positive_control_forward_score",
            "positive_control_reverse_score",
        )
    ):
        inv_reasons.append(
            "missing complete ranker_null_result control suite (one-sided fibers, curved crackle, positive control)"
        )

    # Gate D1: Dense HerculeX-vs-published recovery across whole U5 segments (~22.24 cm^2)
    cov_whole = dm.get("whole_u5_sheet_coverage")
    med_off = dm.get("median_sheet_offset_vox")
    d1_models: dict[str, Any] = {}
    d1_model_oks: list[bool] = []
    for mname in d1_cfg["models_checked"]:
        md = (dm.get("models") or {}).get(mname) or {}
        rf = md.get("dense_pearson_corr_forward")
        rd = md.get("dense_corr_forward_minus_reverse")
        ok = (
            rf is not None
            and rd is not None
            and float(rf) >= float(d1_cfg["min_dense_pearson_corr_forward"])
            and float(rd) >= float(d1_cfg["min_dense_corr_forward_minus_reverse"])
        )
        d1_models[mname] = {
            "dense_pearson_corr_forward": rf,
            "dense_pearson_corr_reverse": md.get("dense_pearson_corr_reverse"),
            "dense_corr_forward_minus_reverse": rd,
            "high_prob_ink_agreement_dice": md.get("high_prob_ink_agreement_dice"),
            "passed": bool(ok),
        }
        d1_model_oks.append(bool(ok))
    d1_cov_ok = cov_whole is not None and float(cov_whole) >= float(d1_cfg["min_whole_u5_sheet_coverage"])
    d1_off_ok = med_off is not None and float(med_off) <= float(d1_cfg["max_median_sheet_offset_vox"])
    d1_passed = bool(d1_cov_ok and d1_off_ok and d1_model_oks and all(d1_model_oks))

    # Gate P1: Named-patch AND unique-reference-pixel pooled U5 sparse label check
    ppm = per_patch_metrics or {}
    sup_cov = ppm.get("u5_supervised_coverage", dm.get("u5_supervised_coverage"))
    p1_cov_ok = sup_cov is not None and float(sup_cov) >= float(p1_cfg["min_u5_supervised_coverage"])
    pooled_unique = ppm.get("pooled_u5_unique_ref_pixels") or {}

    p1_pooled_models: dict[str, Any] = {}
    p1_pooled_oks: list[bool] = []
    for mname in p1_cfg["models_checked"]:
        pm_u = pooled_unique.get(mname) or {}
        fwd_auc = pm_u.get("aligned_forward_auc")
        rev_auc = pm_u.get("aligned_reverse_auc")
        delta = pm_u.get("forward_minus_reverse_auc")
        if delta is None and fwd_auc is not None and rev_auc is not None:
            delta = round(float(fwd_auc) - float(rev_auc), 6)
        ok = (
            fwd_auc is not None
            and delta is not None
            and float(fwd_auc) >= float(p1_cfg["min_aligned_forward_auc"])
            and float(delta) >= float(p1_cfg["min_forward_minus_reverse_auc"])
        )
        p1_pooled_models[mname] = {
            "evaluated_ref_px": pm_u.get("evaluated_ref_px", 0),
            "aligned_forward_auc": fwd_auc,
            "aligned_reverse_auc": rev_auc,
            "forward_minus_reverse_auc": delta,
            "passed": bool(ok),
        }
        p1_pooled_oks.append(bool(ok))

    patches_list = list(ppm.get("patches") or [])
    by_key: dict[str, dict[str, Any]] = {}
    for p_entry in patches_list:
        pk = str(
            p_entry.get("patch_key")
            or _patch_canonical_key(str(p_entry.get("segment_id", "")), int(p_entry.get("patch_id", 0)))
        )
        by_key[pk] = p_entry

    required_patches = list(p1_cfg.get("required_patches") or sorted(by_key))
    min_patch_cov = float(p1_cfg.get("min_per_patch_coverage", p1_cfg["min_u5_supervised_coverage"]))
    min_patch_auc = float(p1_cfg.get("min_per_patch_forward_auc", p1_cfg["min_aligned_forward_auc"]))
    min_patch_delta = float(
        p1_cfg.get("min_per_patch_forward_minus_reverse_auc", p1_cfg["min_forward_minus_reverse_auc"])
    )

    p1_patches_eval: dict[str, Any] = {}
    p1_patch_oks: list[bool] = []
    for pkey in required_patches:
        prec = by_key.get(pkey)
        if prec is None:
            p1_patches_eval[pkey] = {
                "present": False,
                "passed": False,
                "reason": "missing_required_patch",
            }
            p1_patch_oks.append(False)
            continue
        p_models_eval: dict[str, Any] = {}
        p_model_oks: list[bool] = []
        for mname in p1_cfg["models_checked"]:
            md = (prec.get("models") or {}).get(mname) or {}
            pcov = md.get("patch_coverage", prec.get("patch_coverage"))
            f_auc = md.get("aligned_forward_auc")
            r_auc = md.get("aligned_reverse_auc")
            d_auc = md.get("forward_minus_reverse_auc")
            reasons: list[str] = []
            if pcov is None or float(pcov) < min_patch_cov:
                reasons.append("coverage_below_threshold")
            if f_auc is None or r_auc is None or d_auc is None:
                reasons.append("undefined_auc")
            else:
                if float(f_auc) < min_patch_auc:
                    reasons.append("forward_auc_below_threshold")
                if float(d_auc) < min_patch_delta:
                    reasons.append("directionality_delta_below_threshold")
            m_ok = len(reasons) == 0
            p_models_eval[mname] = {
                "evaluated_ref_px": md.get("evaluated_ref_px", md.get("evaluated_px", 0)),
                "patch_coverage": pcov,
                "aligned_forward_auc": f_auc,
                "aligned_reverse_auc": r_auc,
                "forward_minus_reverse_auc": d_auc,
                "passed": m_ok,
                "failure_reasons": reasons,
            }
            p_model_oks.append(m_ok)
        patch_ok = bool(p_model_oks and all(p_model_oks))
        p1_patches_eval[pkey] = {
            "present": True,
            "u5_supervised_px": prec.get("u5_supervised_px"),
            "u5_covered_ref_px": prec.get("u5_covered_ref_px"),
            "patch_coverage": prec.get("patch_coverage"),
            "models": p_models_eval,
            "passed": patch_ok,
        }
        p1_patch_oks.append(patch_ok)

    p1_passed = bool(
        p1_cov_ok
        and p1_pooled_oks
        and all(p1_pooled_oks)
        and bool(required_patches)
        and p1_patch_oks
        and all(p1_patch_oks)
    )

    # Gate R1: Adversarial+positive controls, independently labeled writing recall & AUROC,
    # pure-blind shortlist recovery at hunt budget, opposite-face FPR, and measured clean-air FPR.
    rnr = ranker_null_result or {}
    max_null_score = rnr.get("max_null_score")
    pos_ctrl_fwd = rnr.get("positive_control_forward_score")
    pos_ctrl_rev = rnr.get("positive_control_reverse_score")
    min_pos_ctrl = float(r1_cfg.get("min_positive_control_score", 30.0))
    max_pos_ctrl_rev = float(r1_cfg.get("max_positive_control_reverse_score", 5.0))

    min_lab_wins = int(r1_cfg.get("min_labeled_writing_windows", 5))
    min_opp_wins = int(r1_cfg.get("min_opposite_face_windows", 5))
    min_lab_recall = float(r1_cfg.get("min_labeled_writing_promotion_recall", 0.50))
    min_air_px = int(r1_cfg.get("min_measured_air_px", 10000))

    lab_tot = int(labeled_writing_windows_total or 0)
    lab_prom = int(labeled_writing_windows_promoted or 0)
    opp_tot = int(opposite_face_windows_total or 0)
    lab_recall = round(float(lab_prom / lab_tot), 6) if lab_tot > 0 else None

    bs = blind_shortlist_metrics or {}
    min_bs_screened = int(r1_cfg.get("min_blind_screened_labeled_pieces", 1))
    min_bs_win_prom = int(r1_cfg.get("min_blind_shortlist_labeled_windows_promoted", 1))
    min_bs_piece_rec = float(r1_cfg.get("min_blind_shortlist_labeled_piece_recall", 0.50))
    bs_screened_pieces = int(bs.get("screened_labeled_writing_pieces", 0))
    bs_prom_pieces = int(bs.get("shortlist_labeled_writing_pieces_promoted", 0))
    bs_prom_windows = int(bs.get("shortlist_labeled_writing_windows_promoted_at_cutoff", 0))
    bs_piece_recall = (
        round(float(bs_prom_pieces / bs_screened_pieces), 6) if bs_screened_pieces > 0 else None
    )

    air_px_eff = measured_air_px
    if air_px_eff is None and pixel_metrics:
        air_px_eff = (
            (pixel_metrics.get("unet_family_mean") or {}).get("aligned_forward") or {}
        ).get("evaluated_air_px")

    r1_sub = {
        "ranker_null_ok": (
            max_null_score is not None
            and float(max_null_score) < float(r1_cfg["max_ranker_null_score"])
        ),
        "ranker_positive_control_ok": (
            pos_ctrl_fwd is not None
            and pos_ctrl_rev is not None
            and float(pos_ctrl_fwd) >= min_pos_ctrl
            and float(pos_ctrl_rev) < max_pos_ctrl_rev
        ),
        "labeled_window_support_ok": lab_tot >= min_lab_wins and opp_tot >= min_opp_wins,
        "window_auroc_vs_opposite_ok": (
            window_auroc_writing_vs_opposite is not None
            and float(window_auroc_writing_vs_opposite)
            >= float(r1_cfg["min_window_auroc_writing_vs_opposite_face"])
        ),
        "labeled_writing_promotion_recall_ok": (
            lab_tot >= min_lab_wins
            and lab_prom >= 1
            and lab_recall is not None
            and float(lab_recall) >= min_lab_recall
        ),
        "opposite_face_fpr_ok": (
            opposite_face_false_promotion_rate is not None
            and opp_tot >= min_opp_wins
            and float(opposite_face_false_promotion_rate)
            <= float(r1_cfg["max_opposite_face_false_promotion_rate"])
        ),
        "air_fpr_ok": (
            measured_air_fpr is not None
            and air_px_eff is not None
            and int(air_px_eff) >= min_air_px
            and float(measured_air_fpr) <= float(r1_cfg["max_measured_air_fpr_at_050"])
        ),
        "blind_shortlist_recovery_ok": (
            bs_screened_pieces >= min_bs_screened
            and bs_prom_windows >= min_bs_win_prom
            and bs_piece_recall is not None
            and float(bs_piece_recall) >= min_bs_piece_rec
        ),
    }
    r1_passed = all(r1_sub.values())

    # Gate B1: Verifiable dual committed blind readers (strictly NO unbound scalar accuracy!)
    min_panels = int(b1_cfg["min_panels"])
    min_readers = int(b1_cfg.get("min_readers", B1_DEFAULT_MIN_READERS))
    min_acc = float(b1_cfg["min_discrimination_accuracy"])
    min_bacc = float(b1_cfg.get("min_balanced_accuracy", min_acc))
    min_pos_panels = int(b1_cfg.get("min_positive_panels", 10))
    min_neg_panels = int(b1_cfg.get("min_negative_panels", 10))
    min_lab_pos_panels = int(b1_cfg.get("min_labeled_positive_panels", 1))
    min_unique_locs = int(b1_cfg.get("min_unique_positive_locations", min_pos_panels))
    req_segs = list(b1_cfg.get("required_segments") or [])
    min_per_seg = int(b1_cfg.get("min_panels_per_segment", 2))

    ps = blind_panel_summary if isinstance(blind_panel_summary, dict) else {}
    b1_dict = b1_verified_review if isinstance(b1_verified_review, dict) else {}
    panel_count = int(ps.get("panel_count", b1_dict.get("panel_count", 0)))
    pos_panels = int(ps.get("positive_panel_count", b1_dict.get("positive_panel_count", 0)))
    neg_panels = int(ps.get("negative_panel_count", b1_dict.get("negative_panel_count", 0)))
    lab_pos_panels = int(
        ps.get("labeled_positive_panel_count", b1_dict.get("labeled_positive_panel_count", 0))
    )
    uniq_pos_locs = int(
        ps.get(
            "unique_positive_physical_locations",
            b1_dict.get("unique_positive_physical_locations", 0),
        )
    )
    seg_counts = ps.get("per_segment_counts") or b1_dict.get("per_segment_counts") or {}
    seg_quota_ok = all(
        int((seg_counts.get(s) or {}).get("total", 0)) >= min_per_seg for s in req_segs
    )
    panels_sufficient = bool(
        panel_count >= min_panels
        and pos_panels >= min_pos_panels
        and neg_panels >= min_neg_panels
        and lab_pos_panels >= min_lab_pos_panels
        and uniq_pos_locs >= min_unique_locs
        and seg_quota_ok
    )

    b1_reader_summary: dict[str, Any] = {}
    if b1_verified_review is None:
        if panels_sufficient:
            b1_status = "pending_dual_blind_review"
            b1_passed: bool | None = None
        else:
            b1_status = "insufficient_panels"
            b1_passed = False
    else:
        b1_ok_struct, b1_probs, b1_reader_summary = _verify_b1_review_record(
            b1_verified_review, min_readers=min_readers, min_acc=min_acc, min_bacc=min_bacc
        )
        if not b1_ok_struct:
            inv_reasons.extend(b1_probs)
            b1_status = "invalid_review_record"
            b1_passed = False
        else:
            b1_passed = bool(panels_sufficient and b1_reader_summary["all_readers_passed"])
            b1_status = "passed" if b1_passed else "failed"

    run_is_valid = len(inv_reasons) == 0
    automated_passed = bool(run_is_valid and d1_passed and p1_passed and r1_passed)
    verdict_passed = bool(automated_passed and b1_passed is True)

    if not run_is_valid:
        b_key = "INVALID_OR_INCOMPLETE_RUN"
    elif not (d1_passed and p1_passed):
        b_key = "SURFACE_BOTTLENECK"
    elif not r1_passed:
        b_key = "RANKER_BOTTLENECK"
    elif b1_status == "insufficient_panels":
        b_key = "INVALID_OR_INCOMPLETE_RUN"
        inv_reasons.append("blind review pack did not meet frozen panel/segment/location quotas")
        run_is_valid = False
        automated_passed = False
    elif b1_passed is False:
        b_key = "BLIND_LEGIBILITY_FAIL"
    elif b1_passed is True:
        b_key = "FULL_PASS_FREEZE_PHERC1447"
    else:
        b_key = "PENDING_B1_DUAL_BLIND_REVIEW"

    return {
        "spec_id": spec.get("spec_id"),
        "run_valid": run_is_valid,
        "invalid_reasons": inv_reasons,
        "written_side_blank_fpr_measured_on_scroll": False,
        "written_side_blank_disclaimer": (
            "PHerc0841 U5 contains 0 strict-50% (and 0 >=10%-supervised) 1 cm^2 blank written-side "
            "windows; false alarms on blank written-side papyrus are NOT measured on PHerc0841. "
            "The opposite-face control flips the same sampled layers (measuring normal-direction "
            "sensitivity), and 24-layer clean air provides off-sheet negative controls."
        ),
        "D1": {
            "passed": d1_passed,
            "whole_u5_sheet_coverage": cov_whole,
            "median_sheet_offset_vox": med_off,
            "coverage_ok": d1_cov_ok,
            "offset_ok": d1_off_ok,
            "models": d1_models,
        },
        "P1": {
            "passed": p1_passed,
            "u5_supervised_coverage": sup_cov,
            "coverage_ok": p1_cov_ok,
            "required_patches": required_patches,
            "pooled_u5_unique_ref_pixels": p1_pooled_models,
            "patches": p1_patches_eval,
        },
        "R1": {
            "passed": r1_passed,
            "window_auroc_labeled_writing_vs_opposite_face": window_auroc_writing_vs_opposite,
            "labeled_writing_windows_total": lab_tot,
            "labeled_writing_windows_promoted": lab_prom,
            "labeled_writing_promotion_recall_at_cutoff": lab_recall,
            "opposite_face_windows_total": opp_tot,
            "opposite_face_false_promotion_rate": opposite_face_false_promotion_rate,
            "measured_air_fpr_at_050": measured_air_fpr,
            "measured_air_px": air_px_eff,
            "ranker_null_max_score": (
                round(float(max_null_score), 4) if max_null_score is not None else None
            ),
            "ranker_positive_control_forward_score": pos_ctrl_fwd,
            "ranker_positive_control_reverse_score": pos_ctrl_rev,
            "blind_shortlist": {
                "screened_labeled_writing_pieces": bs_screened_pieces,
                "shortlist_labeled_writing_pieces_promoted": bs_prom_pieces,
                "shortlist_labeled_piece_recall": bs_piece_recall,
                "shortlist_labeled_writing_windows_promoted_at_cutoff": bs_prom_windows,
            },
            "checks": r1_sub,
        },
        "B1": {
            "status": b1_status,
            "passed": b1_passed,
            "panel_count": panel_count,
            "min_panels": min_panels,
            "positive_panel_count": pos_panels,
            "labeled_positive_panel_count": lab_pos_panels,
            "negative_panel_count": neg_panels,
            "unique_positive_physical_locations": uniq_pos_locs,
            "per_segment_counts": seg_counts,
            "panels_sufficient": panels_sufficient,
            "min_readers": min_readers,
            **b1_reader_summary,
        },
        "automated_gates_passed": automated_passed,
        "verdict_passed": verdict_passed,
        "branching_decision_key": b_key,
        "branching_action": branches.get(
            b_key,
            (
                "Run is invalid or incomplete; inspect invalid_reasons and re-run with verified frozen inputs."
                if b_key == "INVALID_OR_INCOMPLETE_RUN"
                else "Commit two independent blind readers' responses against blinded_review.zip before unsealing blind_key.json."
            ),
        ),
    }


def finalize_retrieval_b1_verdict(
    bundle_zip: Path,
    *,
    key_path: Path,
    commitment_path: Path,
    ledger_dir: Path,
    eval_spec_path: Path,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """Score committed B1 readers and optionally re-evaluate the full D1/P1/R1/B1 spec verdict."""
    spec_bundle = load_verified_eval_spec_bundle(Path(eval_spec_path), require_freeze=True)
    eval_spec = spec_bundle["spec"]
    b1_result = score_committed_b1_review(
        bundle_zip,
        key_path=key_path,
        commitment_path=commitment_path,
        ledger_dir=ledger_dir,
        eval_spec=eval_spec,
    )
    out: dict[str, Any] = {
        "eval_spec_id": eval_spec.get("spec_id"),
        "eval_spec_sha256": spec_bundle["spec_sha256"],
        "eval_freeze_digest": spec_bundle["freeze_digest"],
        "b1_review": b1_result,
    }
    if summary_path is not None:
        summary = benchmark.load_json_strict(Path(summary_path))
        if str(summary.get("eval_spec_sha256") or "").lower() != spec_bundle["spec_sha256"].lower():
            raise ValueError(
                f"Summary {summary_path} eval_spec_sha256={summary.get('eval_spec_sha256')!r} "
                f"!= frozen spec {spec_bundle['spec_sha256']!r}"
            )
        blinded_meta = summary.get("blinded_review") or {}
        if str(blinded_meta.get("bundle_sha256") or "").lower() != b1_result["bundle_sha256"].lower():
            raise ValueError(
                f"Summary {summary_path} bundle_sha256={blinded_meta.get('bundle_sha256')!r} "
                f"!= scored bundle {b1_result['bundle_sha256']!r}"
            )
        if str(blinded_meta.get("key_sha256") or "").lower() != b1_result["key_sha256"].lower():
            raise ValueError(
                f"Summary {summary_path} key_sha256={blinded_meta.get('key_sha256')!r} "
                f"!= scored key {b1_result['key_sha256']!r}"
            )
        prev_v = summary.get("spec_verdict") or {}
        prev_r1 = prev_v.get("R1") or {}
        final_verdict = evaluate_spec_verdict(
            eval_spec,
            dense_metrics=summary.get("dense_herculex_vs_published"),
            per_patch_metrics=summary.get("sparse_per_patch_p1"),
            pixel_metrics=(summary.get("all_overlapping_labeled_recall") or {}).get(
                "primary_zero_exposure_pixel_metrics"
            ),
            window_auroc_writing_vs_opposite=prev_r1.get(
                "window_auroc_labeled_writing_vs_opposite_face"
            ),
            labeled_writing_windows_total=prev_r1.get("labeled_writing_windows_total"),
            labeled_writing_windows_promoted=prev_r1.get("labeled_writing_windows_promoted"),
            opposite_face_windows_total=prev_r1.get("opposite_face_windows_total"),
            opposite_face_false_promotion_rate=prev_r1.get("opposite_face_false_promotion_rate"),
            blind_shortlist_metrics=prev_r1.get("blind_shortlist"),
            measured_air_fpr=prev_r1.get("measured_air_fpr_at_050"),
            measured_air_px=prev_r1.get("measured_air_px"),
            ranker_null_result=summary.get("ranker_null_self_check"),
            blind_panel_summary=blinded_meta,
            b1_verified_review=b1_result,
            run_valid=bool(prev_v.get("run_valid", True)),
            invalid_reasons=list(prev_v.get("invalid_reasons") or []),
        )
        out["run_id"] = summary.get("run_id")
        out["final_spec_verdict"] = final_verdict
    return out
