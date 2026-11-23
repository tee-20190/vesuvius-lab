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


def project_piece_to_reference_segments(
    piece_mesh: tifxyz.Tifxyz,
    references: Sequence[ReferenceSegmentGT],
    *,
    pixel_convention: str = "node",
    max_distance_vox: float = 8.0,
    max_cell_spread: float = 4.0,
) -> dict[str, Any]:
    """Post-hoc project a blind HerculeX piece onto reference meshes to map ink & blank papyrus."""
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
        }

    p_pts = np.asarray(piece_mesh.xyz, dtype=np.float64)[:, p_valid]
    p_min, p_max = p_pts.min(axis=1), p_pts.max(axis=1)
    gh, gw = piece_mesh.grid_shape
    px_off = tifxyz.pixel_offset_of(pixel_convention)
    row_cells = tifxyz.grid_cells(0, h_px, piece_mesh.stride, gh, px_off)
    col_cells = tifxyz.grid_cells(0, w_px, piece_mesh.stride, gw, px_off)
    ci, cj = row_cells[0][:, None], col_cells[0][None, :]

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
        best_dist[better] = px_dist[better]
        matched[better] = True
        ry_b, rx_b = ry[better], rx[better]
        supervised[better] = ref.supervision_mask_hw[ry_b, rx_b]
        ink[better] = ref.supervision_mask_hw[ry_b, rx_b] & ref.ink_mask_hw[ry_b, rx_b]

    blank_paper = supervised & ~ink
    median_dist = float(np.median(best_dist[matched])) if matched.any() else None
    return {
        "matched": matched,
        "supervised": supervised,
        "ink": ink,
        "blank_paper": blank_paper,
        "matched_segments": matched_segments,
        "median_distance_vox": round(median_dist, 4) if median_dist is not None else None,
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
    seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export 100% unmarked grayscale blinded panels for fresh independent readers.

    Rejects any panel with 3-channel/color overlays (zero green ink outlines!), enforces one
    identical square footprint mask across all panels, and verifies the resulting ZIP with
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
        validated_panels.append(
            {
                "condition": str(spec["condition"]),
                "model_or_ensemble": str(spec.get("model_or_ensemble", "unknown")),
                "prob_map": prob,
                "extra": dict(spec.get("extra") or {}),
            }
        )
    shared_mask = np.ones((int(panel_px), int(panel_px)), dtype=bool)
    pack = deep_verify.build_blinded_review_pack(
        out_dir,
        panels=validated_panels,
        shown_mask=shared_mask,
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
