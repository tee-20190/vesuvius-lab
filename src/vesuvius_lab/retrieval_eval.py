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

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import benchmark, deep_verify, metrics, registration, tifxyz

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
        "reader_v3": "zero_exposure",
        "ink_8um_v8in": "zero_exposure",
        "hecate_9_6um": "exposed_bucket_and_3d_teacher",
        "studio_softloss_20261023": "exposed_direct_training_blocked",
    },
    "PHerc0139": {
        "argus_v3": "exposed_direct_training",
        "argus_v3_ik_clean": "exposed_direct_training",
        "reader_v3": "exposed_direct_training",
        "ink_8um_v8in": "exposed_direct_training",
        "hecate_9_6um": "exposed_direct_and_teacher",
        "studio_softloss_20261023": "exposed_direct_training",
    },
    "PHerc1447": {
        "argus_v3": "zero_exposure",
        "argus_v3_ik_clean": "zero_exposure",
        "reader_v3": "zero_exposure",
        "ink_8um_v8in": "zero_exposure",
        "hecate_9_6um": "none_documented_predates_release",
        "studio_softloss_20261023": "zero_exposure",
    },
    "PHerc0306B": {
        "argus_v3": "zero_exposure",
        "argus_v3_ik_clean": "zero_exposure",
        "reader_v3": "zero_exposure",
        "ink_8um_v8in": "zero_exposure",
        "hecate_9_6um": "none_documented_predates_release",
        "studio_softloss_20261023": "zero_exposure",
    },
}

FAMILY_MODELS: dict[str, tuple[str, ...]] = {
    "unet": ("argus_v3", "argus_v3_ik_clean", "reader_v3"),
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
    validated = deep_verify.validate_models_for_scroll(models, scroll_id)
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


@dataclass
class ReferenceSegmentGT:
    """Post-hoc ground-truth reference mesh + native-grid ink/supervision masks (never used blind)."""

    segment_id: str
    mesh: tifxyz.Tifxyz
    ink_mask_hw: np.ndarray
    supervision_mask_hw: np.ndarray
    grid: registration.ProjectionGrid | None = None
    bbox_min: np.ndarray | None = None
    bbox_max: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.ink_mask_hw = np.asarray(self.ink_mask_hw, dtype=bool)
        self.supervision_mask_hw = np.asarray(self.supervision_mask_hw, dtype=bool)
        if self.ink_mask_hw.shape != self.supervision_mask_hw.shape:
            raise ValueError(
                f"{self.segment_id}: ink_mask {self.ink_mask_hw.shape} != "
                f"supervision_mask {self.supervision_mask_hw.shape}"
            )
        if self.grid is None:
            self.grid = registration.ProjectionGrid.of(self.mesh)
        pts = np.asarray(self.mesh.xyz, dtype=np.float64)[:, self.mesh.valid]
        if pts.size:
            self.bbox_min = pts.min(axis=1)
            self.bbox_max = pts.max(axis=1)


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
    matched_segments: list[str] = []

    p_valid = np.asarray(piece_mesh.valid, dtype=bool)
    if not p_valid.any() or not references:
        return {
            "matched": matched,
            "supervised": supervised,
            "ink": ink,
            "blank_paper": np.zeros((h_px, w_px), dtype=bool),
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

    for ref in references:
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
        ry = np.floor(px_row).astype(np.int64)
        rx = np.floor(px_col).astype(np.int64)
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
        supervised[better] = ref.supervision_mask_hw[ry_b, rx_b]
        ink[better] = ref.supervision_mask_hw[ry_b, rx_b] & ref.ink_mask_hw[ry_b, rx_b]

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
        "matched_segments": matched_segments,
        "median_distance_vox": round(median_dist, 4) if median_dist is not None else None,
        "normal_alignment_cosine": round(mean_cos, 6) if mean_cos is not None else None,
        "aligned_face": aligned_face,
    }


def classify_candidate_window(
    y0: int,
    x0: int,
    size_px: int,
    *,
    piece_gt: dict[str, Any],
    eval_support_mask: np.ndarray,
    min_supervised_px: int = 1000,
    min_ink_px: int = 200,
    min_ink_frac_of_supervised: float = 0.005,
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

    ink_cut = max(int(min_ink_px), round(float(min_ink_frac_of_supervised) * sup_px))
    if sup_px < int(min_supervised_px):
        category = "unsupervised_or_off_reference"
    elif ink_px >= ink_cut:
        category = "known_writing"
    elif ink_px == 0:
        category = "verified_blank_papyrus"
    else:
        category = "borderline_trace_ink"

    return {
        "category": category,
        "window_px": window_px,
        "evaluated_px": eval_px,
        "matched_ref_px": matched_px,
        "supervised_px": sup_px,
        "ink_px": ink_px,
        "blank_paper_px": blank_px,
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
