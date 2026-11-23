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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from . import benchmark, deep_verify, hunter, metrics, registration, tifxyz

SEALED_HOLDOUT_SCROLLS = frozenset({"PHerc1447"})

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
) -> dict[str, Any]:
    """Resolve a blind-retrieval dev or frozen-holdout target and enforce sealed holdout guards."""
    holdout = guard_sealed_holdout_scroll(scroll_id, freeze_manifest_path=freeze_manifest_path)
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
    scroll_id: str, *, freeze_manifest_path: Path | None = None
) -> dict[str, Any]:
    """Prevent accidental development evaluation on sealed holdout scrolls (e.g. ``PHerc1447``)."""
    sid = str(scroll_id).strip()
    if sid in SEALED_HOLDOUT_SCROLLS:
        if freeze_manifest_path is None:
            raise ValueError(
                f"{sid} is a sealed fresh holdout scroll reserved for cross_scroll_v3; "
                "refusing evaluation without a committed, verified --freeze-manifest"
            )
        _, freeze = benchmark.load_frozen_manifest(Path(freeze_manifest_path))
        return {"scroll_id": sid, "sealed_holdout": True, "freeze_digest": freeze["freeze_digest"]}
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
) -> dict[str, Any]:
    """Post-hoc project a blind HerculeX piece onto reference meshes to map ink, blank & normal sign.

    Computes label-free geometric normal alignment (``mean(dot(piece_normal, ref_normal))`` using
    the same ``normal_convention`` on both surfaces) so downstream pixel AUC evaluation can orient
    blind HerculeX pieces consistently to the reference writing face without ever inspecting labels.
    """
    h_px, w_px = piece_mesh.pixel_shape
    if pixel_convention == "center":
        h_px, w_px = max(1, h_px - 1), max(1, w_px - 1)
    matched = np.zeros((h_px, w_px), dtype=bool)
    supervised = np.zeros((h_px, w_px), dtype=bool)
    ink = np.zeros((h_px, w_px), dtype=bool)
    best_dist = np.full((h_px, w_px), np.inf, dtype=np.float32)
    ref_segment_idx = np.full((h_px, w_px), -1, dtype=np.int16)
    ref_row_px = np.zeros((h_px, w_px), dtype=np.int32)
    ref_col_px = np.zeros((h_px, w_px), dtype=np.int32)
    ref_patch_id = np.zeros((h_px, w_px), dtype=np.int16)
    matched_segments: list[str] = []

    p_valid = np.asarray(piece_mesh.valid, dtype=bool)
    if not p_valid.any() or not references:
        return {
            "matched": matched,
            "supervised": supervised,
            "ink": ink,
            "blank_paper": np.zeros((h_px, w_px), dtype=bool),
            "ref_segment_idx": ref_segment_idx,
            "ref_row_px": ref_row_px,
            "ref_col_px": ref_col_px,
            "ref_patch_id": ref_patch_id,
            "distance_vox": best_dist,
            "matched_segments": matched_segments,
            "median_distance_vox": None,
            "normal_alignment_cosine": None,
            "aligned_face": "+n",
        }

    p_pts = np.asarray(piece_mesh.xyz, dtype=np.float64)[:, p_valid]
    # Compute piece unit normals with the SAME convention as ref (proj.normal is row_cross_col;
    # dot(piece_cc, ref_cc) == dot(-piece_rc, -ref_rc) == dot(piece_rc, ref_rc)!)
    p_norms_all, p_norms_ok = registration.reference_normals(
        piece_mesh, normal_convention=normal_convention, normal_sign=1
    )
    ref_conv_sign = -1.0 if normal_convention == "col_cross_row" else 1.0
    p_norms_valid = p_norms_all[:, p_valid].T  # [N, 3]
    p_norms_known = p_norms_ok[p_valid]  # [N]

    p_min, p_max = p_pts.min(axis=1), p_pts.max(axis=1)
    gh, gw = piece_mesh.grid_shape
    px_off = tifxyz.pixel_offset_of(pixel_convention)
    row_cells = tifxyz.grid_cells(0, h_px, piece_mesh.stride, gh, px_off)
    col_cells = tifxyz.grid_cells(0, w_px, piece_mesh.stride, gw, px_off)
    ci, cj = row_cells[0][:, None], col_cells[0][None, :]
    align_dots: list[np.ndarray] = []

    for r_idx, ref in enumerate(references):
        if ref.bbox_min is None or ref.bbox_max is None:
            continue
        # Fast 3D bounding-box pre-filter
        if np.any(p_max + max_distance_vox < ref.bbox_min) or np.any(
            p_min - max_distance_vox > ref.bbox_max
        ):
            continue

        proj = registration.project_points(p_pts.T, ref.mesh, index=ref.grid)
        node_ok = np.zeros((gh, gw), dtype=bool)
        node_row = np.zeros((gh, gw), dtype=np.float64)
        node_col = np.zeros((gh, gw), dtype=np.float64)
        node_dist = np.full((gh, gw), np.inf, dtype=np.float64)

        good_nodes = proj.ok & (proj.distance <= float(max_distance_vox))
        if not good_nodes.any():
            continue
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
        category = "published_writing_window"
    else:
        category = "unsupervised_or_off_reference"

    return {
        "category": category,
        "window_px": window_px,
        "evaluated_px": eval_px,
        "matched_ref_px": matched_px,
        "supervised_px": sup_px,
        "ink_px": ink_px,
        "blank_paper_px": blank_px,
        "published_hi_px": pub_hi_px,
        "ink_frac_of_supervised": round(ink_frac, 6),
        "supervised_coverage": round(sup_cov, 6),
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


def load_and_verify_eval_spec(
    spec_path: Path, *, require_freeze: bool = False
) -> tuple[dict[str, Any], str]:
    """Load a pre-registered validation spec JSON and verify its ``FREEZE.json`` / ``.sha256`` seal.

    Verifies canonical JSON SHA-256 (immune to Windows/Linux CRLF-vs-LF differences) when
    ``FREEZE.json`` is present alongside ``spec_path``, and verifies raw-bytes SHA-256 if a
    legacy ``.sha256`` sidecar is present. Returns ``(spec_dict, canonical_sha256)``.
    """
    p = Path(spec_path)
    if not p.is_file():
        raise ValueError(f"Pre-registered evaluation spec not found: {p}")
    raw = p.read_bytes()
    raw_digest = hashlib.sha256(raw).hexdigest()
    spec = json.loads(raw.decode("utf-8"))
    canon_digest = benchmark.canonical_sha256(spec)

    verified = False
    freeze_file = p.parent / "FREEZE.json"
    if freeze_file.is_file():
        freeze = json.loads(freeze_file.read_text(encoding="utf-8"))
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
            expected_fd = benchmark.canonical_sha256(files_map)
            if str(freeze["freeze_digest"]).lower() != expected_fd:
                raise ValueError(
                    f"FREEZE.json internal freeze_digest mismatch: "
                    f"got {freeze['freeze_digest']}, expected {expected_fd}"
                )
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
    return spec, canon_digest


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
    """Dense main validation: compare raw HerculeX U-Net predictions against archived published renders.

    Projects every overlapping HerculeX piece's aligned-forward & aligned-reverse probability maps
    onto the exact same physical pixels of each reference segment (keeping the closest-to-sheet
    piece per reference pixel when sibling blocks overlap) across the entire valid ``z_range`` band.
    """
    per_segment: dict[str, Any] = {}
    pooled_valid_u5_px = 0
    pooled_covered_u5_px = 0
    pooled_sup_u5_px = 0
    pooled_sup_covered_u5_px = 0
    pooled_offsets: list[np.ndarray] = []
    pooled_pairs: dict[str, dict[str, list[np.ndarray]]] = {
        str(m): {"pub": [], "hx_fwd": [], "hx_rev": []} for m in models
    }

    for r_idx, ref in enumerate(references):
        h_ref, w_ref = ref.supervision_mask_hw.shape
        valid_u5 = np.asarray(ref.valid_surface_hw, dtype=bool).copy()
        if z_range is not None and ref.z_coords_hw is not None:
            z0, z1 = float(z_range[0]), float(z_range[1])
            valid_u5 &= np.isfinite(ref.z_coords_hw) & (ref.z_coords_hw >= z0) & (ref.z_coords_hw <= z1)
        sup_u5 = valid_u5 & ref.supervision_mask_hw

        # Track closest-to-sheet HerculeX piece independently per model (avoiding cross-model overwrite!)
        best_dist_m = {str(m): np.full((h_ref, w_ref), np.inf, dtype=np.float32) for m in models}
        hx_fwd_canvas = {str(m): np.zeros((h_ref, w_ref), dtype=np.float32) for m in models}
        hx_rev_canvas = {str(m): np.zeros((h_ref, w_ref), dtype=np.float32) for m in models}
        hx_cov_canvas = {str(m): np.zeros((h_ref, w_ref), dtype=bool) for m in models}

        for pname, cached in piece_maps_cache.items():
            pgt = gt_by_piece.get(pname)
            if pgt is None or pgt.get("normal_alignment_cosine") is None:
                continue
            seg_idx_map = pgt.get("ref_segment_idx")
            if seg_idx_map is None:
                continue
            hit = np.asarray(seg_idx_map == r_idx, dtype=bool)
            if not hit.any():
                continue
            is_flipped = str(pgt.get("aligned_face", "+n")) == "-n"
            p_dist = np.asarray(pgt["distance_vox"], dtype=np.float32)
            ry = np.asarray(pgt["ref_row_px"], dtype=np.int64)
            rx = np.asarray(pgt["ref_col_px"], dtype=np.int64)

            for m in models:
                m_str = str(m)
                if m_str not in cached.get("model_fwd", {}) or m_str not in cached.get("model_rev", {}):
                    continue
                pf = cached["model_rev"][m_str] if is_flipped else cached["model_fwd"][m_str]
                sf = (
                    cached["model_supports_rev"][m_str]
                    if is_flipped
                    else cached["model_supports_fwd"][m_str]
                )
                pr = cached["model_fwd"][m_str] if is_flipped else cached["model_rev"][m_str]
                sr = (
                    cached["model_supports_fwd"][m_str]
                    if is_flipped
                    else cached["model_supports_rev"][m_str]
                )
                ok = hit & np.asarray(sf, dtype=bool) & np.asarray(sr, dtype=bool)
                if not ok.any():
                    continue
                yy, xx = ry[ok], rx[ok]
                dd = p_dist[ok]
                # Deduplicate duplicate landings within this piece by keeping the exact minimum distance
                order = np.argsort(dd, kind="mergesort")
                yy_s, xx_s, dd_s = yy[order], xx[order], dd[order]
                flat = yy_s * w_ref + xx_s
                _, first_idx = np.unique(flat, return_index=True)
                yy_u, xx_u, dd_u = yy_s[first_idx], xx_s[first_idx], dd_s[first_idx]
                vf_u = np.asarray(pf, dtype=np.float32)[ok][order][first_idx]
                vr_u = np.asarray(pr, dtype=np.float32)[ok][order][first_idx]

                better = dd_u < best_dist_m[m_str][yy_u, xx_u]
                if not better.any():
                    continue
                by, bx, bd = yy_u[better], xx_u[better], dd_u[better]
                hx_fwd_canvas[m_str][by, bx] = vf_u[better]
                hx_rev_canvas[m_str][by, bx] = vr_u[better]
                hx_cov_canvas[m_str][by, bx] = True
                best_dist_m[m_str][by, bx] = bd

        any_cov = np.zeros((h_ref, w_ref), dtype=bool)
        for cov_mask in hx_cov_canvas.values():
            any_cov |= cov_mask
        best_dist = (
            np.minimum.reduce(list(best_dist_m.values()))
            if best_dist_m
            else np.full((h_ref, w_ref), np.inf, dtype=np.float32)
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
        for m in models:
            m_str = str(m)
            if m_str not in pub_map_dict:
                continue
            eval_m = valid_u5 & hx_cov_canvas[m_str]
            if not eval_m.any():
                continue
            pv = np.asarray(pub_map_dict[m_str], dtype=np.float32)[eval_m]
            hf = hx_fwd_canvas[m_str][eval_m]
            hr = hx_rev_canvas[m_str][eval_m]
            pooled_pairs[m_str]["pub"].append(pv)
            pooled_pairs[m_str]["hx_fwd"].append(hf)
            pooled_pairs[m_str]["hx_rev"].append(hr)
            seg_models_out[m_str] = _dense_agreement_stats(
                pv, hf, hr, ink_threshold=ink_threshold, bg_threshold=bg_threshold
            )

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
    for m in models:
        m_str = str(m)
        if pooled_pairs[m_str]["pub"]:
            agg_models[m_str] = _dense_agreement_stats(
                np.concatenate(pooled_pairs[m_str]["pub"]),
                np.concatenate(pooled_pairs[m_str]["hx_fwd"]),
                np.concatenate(pooled_pairs[m_str]["hx_rev"]),
                ink_threshold=ink_threshold,
                bg_threshold=bg_threshold,
            )

    return {
        "z_range": list(z_range) if z_range is not None else None,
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
        "models": agg_models,
        "per_segment": per_segment,
    }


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
    """Compute per-supervised-patch AUC, fwd-minus-rev AUC, and HerculeX coverage inside ``z_range``."""
    patches_out: list[dict[str, Any]] = []
    for r_idx, ref in enumerate(references):
        if ref.patch_labels_hw is None:
            continue
        valid_u5 = np.asarray(ref.valid_surface_hw, dtype=bool).copy()
        if z_range is not None and ref.z_coords_hw is not None:
            valid_u5 &= (
                np.isfinite(ref.z_coords_hw)
                & (ref.z_coords_hw >= float(z_range[0]))
                & (ref.z_coords_hw <= float(z_range[1]))
            )
        n_patches = int(ref.patch_labels_hw.max())
        for pid in range(1, n_patches + 1):
            pmask_u5 = valid_u5 & (ref.patch_labels_hw == pid)
            total_px = int(pmask_u5.sum())
            if total_px == 0:
                continue
            ink_total = int((pmask_u5 & ref.ink_mask_hw).sum())
            model_res: dict[str, Any] = {}
            covered_mask = np.zeros(pmask_u5.shape, dtype=bool)
            for m in models:
                m_str = str(m)
                fp_list, rp_list, ink_list, blk_list = [], [], [], []
                for pname, cached in piece_maps_cache.items():
                    if m_str not in cached.get("model_fwd", {}) or m_str not in cached.get("model_rev", {}):
                        continue
                    pgt = gt_by_piece.get(pname)
                    if pgt is None or pgt.get("normal_alignment_cosine") is None:
                        continue
                    sel = (pgt["ref_segment_idx"] == r_idx) & (pgt["ref_patch_id"] == pid)
                    if not sel.any():
                        continue
                    is_flip = str(pgt["aligned_face"]) == "-n"
                    pf = cached["model_rev"][m_str] if is_flip else cached["model_fwd"][m_str]
                    sf = cached["model_supports_rev"][m_str] if is_flip else cached["model_supports_fwd"][m_str]
                    pr = cached["model_fwd"][m_str] if is_flip else cached["model_rev"][m_str]
                    sr = cached["model_supports_fwd"][m_str] if is_flip else cached["model_supports_rev"][m_str]
                    ok = sel & np.asarray(sf, dtype=bool) & np.asarray(sr, dtype=bool)
                    if not ok.any():
                        continue
                    ry_ok = pgt["ref_row_px"][ok]
                    rx_ok = pgt["ref_col_px"][ok]
                    in_u5 = pmask_u5[ry_ok, rx_ok]
                    if not in_u5.any():
                        continue
                    covered_mask[ry_ok[in_u5], rx_ok[in_u5]] = True
                    fp_list.append(np.asarray(pf, dtype=np.float32)[ok][in_u5])
                    rp_list.append(np.asarray(pr, dtype=np.float32)[ok][in_u5])
                    ink_list.append(pgt["ink"][ok][in_u5])
                    blk_list.append(pgt["blank_paper"][ok][in_u5])
                if fp_list:
                    ink_c = np.concatenate(ink_list)
                    blk_c = np.concatenate(blk_list)
                    sup_c = ink_c | blk_c
                    f_auc = metrics.roc_auc(np.concatenate(fp_list)[sup_c], ink_c[sup_c]) if sup_c.any() else None
                    r_auc = metrics.roc_auc(np.concatenate(rp_list)[sup_c], ink_c[sup_c]) if sup_c.any() else None
                    model_res[m_str] = {
                        "evaluated_px": int(sup_c.sum()),
                        "aligned_forward_auc": round(float(f_auc), 6) if f_auc is not None else None,
                        "aligned_reverse_auc": round(float(r_auc), 6) if r_auc is not None else None,
                        "forward_minus_reverse_auc": (
                            round(float(f_auc) - float(r_auc), 6)
                            if (f_auc is not None and r_auc is not None)
                            else None
                        ),
                    }
            covered_ref_px = int(covered_mask.sum())
            patches_out.append(
                {
                    "segment_id": ref.segment_id,
                    "patch_id": pid,
                    "u5_supervised_px": total_px,
                    "u5_ink_px": ink_total,
                    "u5_covered_ref_px": covered_ref_px,
                    "patch_coverage": round(covered_ref_px / total_px, 6),
                    "models": model_res,
                }
            )
    return {"patches": patches_out, "patch_count": len(patches_out)}


def verify_ranker_null_gate(
    *, max_score: float = 15.0, pixel_size_um: float = 9.366
) -> dict[str, Any]:
    """Run deterministic null checks (two-face blobs + #96 single-sided clouds) on live ``hunter``."""
    h = w = 1152
    mask = np.ones((h, w), dtype=bool)
    max_blob = 0.0
    for idx, (sy, sx, frac, peak) in enumerate(((12, 12, 0.08, 0.95), (5, 40, 0.08, 0.95))):
        rng = np.random.default_rng(idx)

        def _draw(
            r: np.random.Generator,
            sig_y: float = sy,
            sig_x: float = sx,
            fr: float = frac,
            pk: float = peak,
        ) -> np.ndarray:
            z = ndimage.gaussian_filter(r.standard_normal((h, w)).astype(np.float32), (sig_y, sig_x))
            z = (z - z.mean()) / max(float(z.std()), 1e-6)
            t = float(np.quantile(z, 1.0 - fr))
            return (pk / (1.0 + np.exp(-(z - t) / 0.25))).astype(np.float32)

        fwd, opp = _draw(rng), _draw(rng)
        pos = hunter.rank_piece_candidates(
            "null", "+n", {"unet": fwd}, {"unet": opp}, mask,
            pixel_size_um=pixel_size_um, target_area_cm2=1.0, max_candidates=2,
        )
        neg = hunter.rank_piece_candidates(
            "null", "-n", {"unet": opp}, {"unet": fwd}, mask,
            pixel_size_um=pixel_size_um, target_area_cm2=1.0, max_candidates=2,
        )
        max_blob = max(max_blob, max([c.score for c in (*pos, *neg)], default=0.0))

    # Single-sided 120-300 px solid recto-fiber cloud null (#96 piece-9000026)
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
    cloud_hits = hunter.rank_piece_candidates(
        "cloud_null", "-n", {"unet": cloud_fwd}, {"unet": cloud_opp}, mask,
        pixel_size_um=pixel_size_um, target_area_cm2=1.0, max_candidates=2,
    )
    max_cloud = max([c.score for c in cloud_hits], default=0.0)
    max_overall = max(max_blob, max_cloud)
    return {
        "max_two_face_blob_score": round(float(max_blob), 4),
        "max_single_sided_cloud_score": round(float(max_cloud), 4),
        "max_null_score": round(float(max_overall), 4),
        "threshold": float(max_score),
        "passed": bool(max_overall < float(max_score)),
    }


def evaluate_spec_verdict(
    spec: dict[str, Any],
    *,
    dense_metrics: dict[str, Any] | None,
    pixel_metrics: dict[str, dict[str, Any]],
    window_auroc_writing_vs_opposite: float | None,
    opposite_face_false_promotion_rate: float | None,
    measured_air_fpr: float | None,
    ranker_null_max_score: float,
    blind_panel_count: int = 0,
    blind_reader_accuracy: float | None = None,
) -> dict[str, Any]:
    """Evaluate pre-registered D1/P1/R1/B1 gates and the explicit 3-way branching decision rule."""
    crit = spec["pass_fail_criteria"]
    d1_cfg = crit["D1_dense_herculex_vs_published_u5"]
    p1_cfg = crit["P1_sparse_u5_label_check"]
    r1_cfg = crit["R1_ranker_and_negative_controls"]
    b1_cfg = crit["B1_fresh_dual_blind_readers"]
    branches = spec.get("branching_decisions") or {}

    # Gate D1: Dense HerculeX-vs-published recovery across whole U5 segments (~22.24 cm^2)
    dm = dense_metrics or {}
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

    # Gate P1: Sparse label check (~2.21 cm^2, 5 patches, ~11-13 letters in U5)
    sup_cov = dm.get("u5_supervised_coverage")
    p1_cov_ok = sup_cov is not None and float(sup_cov) >= float(p1_cfg["min_u5_supervised_coverage"])
    p1_models: dict[str, Any] = {}
    p1_checks: list[bool] = []
    for mname in p1_cfg["models_checked"]:
        mdata = pixel_metrics.get(mname) or {}
        fwd_auc = (mdata.get("aligned_forward") or {}).get("auc")
        rev_auc = (mdata.get("aligned_reverse") or {}).get("auc")
        delta = (
            round(float(fwd_auc) - float(rev_auc), 6)
            if (fwd_auc is not None and rev_auc is not None)
            else None
        )
        ok = (
            fwd_auc is not None
            and delta is not None
            and float(fwd_auc) >= float(p1_cfg["min_aligned_forward_auc"])
            and float(delta) >= float(p1_cfg["min_forward_minus_reverse_auc"])
        )
        p1_models[mname] = {
            "aligned_forward_auc": fwd_auc,
            "aligned_reverse_auc": rev_auc,
            "forward_minus_reverse_auc": delta,
            "passed": bool(ok),
        }
        p1_checks.append(bool(ok))
    p1_passed = bool(p1_cov_ok and p1_checks and all(p1_checks))

    # Gate R1: Ranker & negative-control sanity (back face + clean air + null suites)
    r1_sub = {
        "ranker_null_ok": float(ranker_null_max_score) < float(r1_cfg["max_ranker_null_score"]),
        "window_auroc_vs_opposite_ok": (
            window_auroc_writing_vs_opposite is not None
            and float(window_auroc_writing_vs_opposite)
            >= float(r1_cfg["min_window_auroc_writing_vs_opposite_face"])
        ),
        "opposite_face_fpr_ok": (
            opposite_face_false_promotion_rate is not None
            and float(opposite_face_false_promotion_rate)
            <= float(r1_cfg["max_opposite_face_false_promotion_rate"])
        ),
        "air_fpr_ok": (
            measured_air_fpr is not None
            and float(measured_air_fpr) <= float(r1_cfg["max_measured_air_fpr_at_050"])
        ),
    }
    r1_passed = all(r1_sub.values())

    # Gate B1: Fresh dual isolated blind readers (>= 30 unmarked grayscale panels)
    min_panels = int(b1_cfg["min_panels"])
    panels_sufficient = int(blind_panel_count) >= min_panels
    if blind_reader_accuracy is None:
        b1_status = "pending_dual_blind_review"
        b1_passed: bool | None = None
    else:
        b1_passed = bool(
            panels_sufficient
            and float(blind_reader_accuracy) >= float(b1_cfg["min_discrimination_accuracy"])
        )
        b1_status = "passed" if b1_passed else "failed"

    automated_passed = bool(d1_passed and p1_passed and r1_passed)
    verdict_passed = bool(automated_passed and b1_passed is True)

    if not (d1_passed and p1_passed):
        b_key = "SURFACE_BOTTLENECK"
    elif not r1_passed:
        b_key = "RANKER_BOTTLENECK"
    elif b1_passed is False:
        b_key = "BLIND_LEGIBILITY_FAIL"
    elif b1_passed is True:
        b_key = "FULL_PASS_FREEZE_PHERC1447"
    else:
        b_key = "PENDING_B1_DUAL_BLIND_REVIEW"

    return {
        "spec_id": spec.get("spec_id"),
        "written_side_blank_fpr_measured_on_scroll": False,
        "written_side_blank_disclaimer": (
            "PHerc0841 U5 contains 0 strict-50% (and 0 >=10%-supervised) 1 cm^2 blank written-side "
            "windows; false alarms on blank written-side papyrus are NOT measured on PHerc0841. "
            "Matched opposite/back-face and measured 24-layer clean-air controls serve as negatives."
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
            "models": p1_models,
        },
        "R1": {
            "passed": r1_passed,
            "window_auroc_writing_vs_opposite_face": window_auroc_writing_vs_opposite,
            "opposite_face_false_promotion_rate": opposite_face_false_promotion_rate,
            "measured_air_fpr_at_050": measured_air_fpr,
            "ranker_null_max_score": round(float(ranker_null_max_score), 4),
            "checks": r1_sub,
        },
        "B1": {
            "status": b1_status,
            "passed": b1_passed,
            "panel_count": int(blind_panel_count),
            "min_panels": min_panels,
            "panels_sufficient": panels_sufficient,
            "dual_blind_reader_accuracy": blind_reader_accuracy,
        },
        "automated_gates_passed": automated_passed,
        "verdict_passed": verdict_passed,
        "branching_decision_key": b_key,
        "branching_action": branches.get(
            b_key,
            "Run two fresh isolated blind readers on >=30 unmarked panels in blinded_review.zip before opening blind_key.json.",
        ),
    }
