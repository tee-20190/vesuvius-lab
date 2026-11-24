"""Inference-free coverage ceiling for a retrieval evaluation (NumPy and SciPy only).

A registered retrieval run counts a reference pixel as covered when a fitted piece lands on it
within the frozen tolerance AND the models produced a prediction there. This module runs the
evaluator's own projection (``project_piece_to_reference_segments``) and its own
unique-reference-pixel canvases (``StreamingReferenceEvaluator``) with model support set to its
maximum, so every coverage figure under ``"ceiling"`` is an upper bound on what the registered
run can report. No CT, no weights and no predictions are read: a ceiling below a frozen floor
settles the run's outcome before any GPU time is spent.

Two diagnostics sit beside the bound. They describe the surface and the metric; they never gate.

* The evaluator fills its canvases by rounding each piece pixel to one reference pixel. Where a
  piece's raster is rotated against, or coarser than, the reference raster, that leaves holes
  inside areas the piece really covers. ``"splat_holes"`` closes the covered canvas
  morphologically to show how much coverage the rounding costs.
* ``"node_profile"`` asks the opposite question on the reference's own grid nodes: how far away
  is the nearest fitted surface, signed along the reference normal? It uses no raster at all, so
  it is an independent check on the closed coverage, and it says whether the fitted surfaces are
  missing or merely offset.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from scipy import ndimage

from . import registration, retrieval_eval
from .tifxyz import Tifxyz

GEOMETRY_MODEL = "geometry_only"
PROFILE_THRESHOLDS_VOX = (2.0, 3.0, 5.0, 8.0, 12.0, 16.0)
PROFILE_MIN_ABS_COSINE = 0.5
CLOSING_SIZES_PX = (3, 5)
CLOSED_KEY = "closed_3px"  # the hole-free count the decision rule reads
REACHABLE = "FLOORS_REACHABLE"
UNREACHABLE_AS_COUNTED = "FLOORS_UNREACHABLE_AS_COUNTED"
UNREACHABLE = "FLOORS_UNREACHABLE"


def _piece_area_cm2(entry: dict[str, Any]) -> float:
    """The area the runner filters on (``colab_blind_retrieval_eval.main``: ``all_overlap_pool``)."""
    return float(entry.get("nominal_readable_cm2", entry["approx_area_cm2"]))


def _near_a_reference(mesh: Tifxyz, boxes: Sequence[tuple[np.ndarray, np.ndarray]]) -> bool:
    """The box test of ``retrieval_eval.find_3d_bbox_overlapping_pieces``, on a mesh in memory."""
    points = np.asarray(mesh.xyz, dtype=np.float64)[:, mesh.valid]
    low, high = points.min(axis=1), points.max(axis=1)
    return any(not (np.any(high < r_low) or np.any(low > r_high)) for r_low, r_high in boxes)


def _full_support_maps(shape: tuple[int, int]) -> dict[str, Any]:
    """Piece maps that claim a prediction on every pixel: the most a model could support."""
    zeros = np.zeros(shape, dtype=np.float16)
    ones = np.ones(shape, dtype=bool)
    return {
        "model_fwd": {GEOMETRY_MODEL: zeros},
        "model_rev": {GEOMETRY_MODEL: zeros},
        "model_supports_fwd": {GEOMETRY_MODEL: ones},
        "model_supports_rev": {GEOMETRY_MODEL: ones},
    }


def _fraction(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator > 0 else None


class _NodeProfile:
    """Distance from every reference node to the nearest fitted surface, over all pieces."""

    def __init__(
        self,
        references: Sequence[retrieval_eval.ReferenceSegmentGT],
        *,
        normal_convention: str,
        search_vox: float,
    ) -> None:
        self.search_vox = float(search_vox)
        self.states: list[dict[str, Any]] = []
        for ref in references:
            normals, known = registration.reference_normals(
                ref.mesh, normal_convention=normal_convention
            )
            shape = ref.mesh.grid_shape
            self.states.append(
                {
                    "nodes": np.asarray(ref.mesh.xyz, dtype=np.float64),
                    "normals": normals,
                    "known": known,
                    "distance": np.full(shape, np.inf),
                    "signed": np.full(shape, np.nan),
                }
            )

    def add_piece(self, mesh: Tifxyz) -> None:
        points = np.asarray(mesh.xyz, dtype=np.float64)[:, mesh.valid]
        low = points.min(axis=1) - self.search_vox
        high = points.max(axis=1) + self.search_vox
        index: registration.ProjectionGrid | None = None
        for state in self.states:
            nodes = state["nodes"]
            near = state["known"] & (
                (nodes >= low[:, None, None]) & (nodes <= high[:, None, None])
            ).all(axis=0)
            if not near.any():
                continue
            if index is None:
                index = registration.ProjectionGrid.of(mesh)
            queries = nodes[:, near].T
            found = registration.project_points(queries, mesh, index=index)
            axis = state["normals"][:, near].T
            signed = ((found.foot - queries) * axis).sum(axis=1)
            cosine = (found.normal * axis).sum(axis=1)
            good = (
                found.ok
                & (found.distance <= self.search_vox)
                & (np.abs(cosine) >= PROFILE_MIN_ABS_COSINE)
            )
            distance = np.where(good, found.distance, np.inf)
            better = distance < state["distance"][near]
            where = np.flatnonzero(near.ravel())[better]
            state["distance"].flat[where] = distance[better]
            state["signed"].flat[where] = signed[better]

    def summary(
        self, evaluator: retrieval_eval.StreamingReferenceEvaluator
    ) -> dict[str, Any]:
        thresholds = [t for t in PROFILE_THRESHOLDS_VOX if t <= self.search_vox]
        pooled = {"whole": [], "supervised": [], "signed": []}
        patches: dict[str, dict[str, Any]] = {}
        segments: dict[str, Any] = {}
        for state, seg in zip(self.states, evaluator._seg_state, strict=True):
            ref = seg["ref"]
            stride = float(ref.mesh.stride)
            height, width = ref.mesh.grid_shape
            rows = np.rint(np.arange(height) * stride).astype(np.int64)
            cols = np.rint(np.arange(width) * stride).astype(np.int64)
            inside = (rows < seg["h_ref"])[:, None] & (cols < seg["w_ref"])[None, :]
            r = np.minimum(rows, seg["h_ref"] - 1)[:, None]
            c = np.minimum(cols, seg["w_ref"] - 1)[None, :]
            whole = inside & state["known"] & seg["valid_u5"][r, c]
            supervised = whole & ref.supervision_mask_hw[r, c]
            patch_ids = ref.patch_labels_hw[r, c] if ref.patch_labels_hw is not None else None
            distance = state["distance"]
            pooled["whole"].append(distance[whole])
            pooled["supervised"].append(distance[supervised])
            reached = whole & (distance <= self.search_vox)
            pooled["signed"].append(state["signed"][reached])
            segments[ref.segment_id] = {
                "u5_nodes": int(whole.sum()),
                "u5_supervised_nodes": int(supervised.sum()),
                "coverage_within_vox": _within(distance[whole], thresholds),
                "signed_offset_vox": _percentiles(state["signed"][reached]),
            }
            if patch_ids is None:
                continue
            for patch_id in np.unique(patch_ids[supervised]):
                if patch_id <= 0:
                    continue
                key = retrieval_eval._patch_canonical_key(ref.segment_id, int(patch_id))
                members = supervised & (patch_ids == patch_id)
                patches[key] = {
                    "nodes": int(members.sum()),
                    "coverage_within_vox": _within(distance[members], thresholds),
                }
        whole_all = np.concatenate(pooled["whole"]) if pooled["whole"] else np.array([])
        sup_all = np.concatenate(pooled["supervised"]) if pooled["supervised"] else np.array([])
        signed_all = np.concatenate(pooled["signed"]) if pooled["signed"] else np.array([])
        return {
            "definition": (
                "per reference grid node inside the z range: distance to the closest point on "
                "any candidate piece with a true perpendicular foot and |cos(normals)| >= "
                f"{PROFILE_MIN_ABS_COSINE}; searched out to {self.search_vox} voxels"
            ),
            "search_vox": self.search_vox,
            "u5_nodes": int(whole_all.size),
            "u5_supervised_nodes": int(sup_all.size),
            "whole_u5_coverage_within_vox": _within(whole_all, thresholds),
            "supervised_u5_coverage_within_vox": _within(sup_all, thresholds),
            "signed_offset_vox": _percentiles(signed_all),
            "per_segment": segments,
            "per_patch": patches,
        }


def _within(distance: np.ndarray, thresholds: Sequence[float]) -> dict[str, float | None]:
    return {
        f"{t:g}": _fraction(int((distance <= t).sum()), int(distance.size)) for t in thresholds
    }


def _percentiles(values: np.ndarray) -> dict[str, float] | None:
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    marks = np.percentile(values, [5, 25, 50, 75, 95])
    return {f"p{p}": round(float(v), 3) for p, v in zip((5, 25, 50, 75, 95), marks, strict=True)}


def _splat_hole_report(evaluator: retrieval_eval.StreamingReferenceEvaluator) -> dict[str, Any]:
    """Coverage after closing the evaluator's covered canvases (never smaller than the splat)."""
    totals = {"valid": 0, "supervised": 0, "splat": 0, "splat_supervised": 0}
    closed_totals = {size: {"whole": 0, "supervised": 0} for size in CLOSING_SIZES_PX}
    patches: dict[str, dict[str, Any]] = {}
    for seg in evaluator._seg_state:
        ref = seg["ref"]
        valid, supervised = seg["valid_u5"], seg["sup_u5"]
        covered = seg["hx_cov_canvas"][GEOMETRY_MODEL]
        totals["valid"] += int(valid.sum())
        totals["supervised"] += int(supervised.sum())
        totals["splat"] += int((covered & valid).sum())
        totals["splat_supervised"] += int((covered & supervised).sum())
        closed_by_size: dict[int, np.ndarray] = {}
        for size in CLOSING_SIZES_PX:
            closed = covered | ndimage.binary_closing(covered, structure=np.ones((size, size), bool))
            closed_by_size[size] = closed
            closed_totals[size]["whole"] += int((closed & valid).sum())
            closed_totals[size]["supervised"] += int((closed & supervised).sum())
        if ref.patch_labels_hw is None:
            continue
        for patch_id in range(1, int(ref.patch_labels_hw.max()) + 1):
            members = valid & (ref.patch_labels_hw == patch_id)
            count = int(members.sum())
            if count == 0:
                continue
            key = retrieval_eval._patch_canonical_key(ref.segment_id, patch_id)
            patches[key] = {
                "splat": _fraction(int((covered & members).sum()), count),
                **{
                    f"closed_{size}px": _fraction(int((closed_by_size[size] & members).sum()), count)
                    for size in CLOSING_SIZES_PX
                },
            }
    report: dict[str, Any] = {
        "definition": (
            "coverage of the same canvases after a square morphological closing; fills the "
            "single-pixel holes that rounding piece pixels onto the reference raster leaves"
        ),
        "whole_u5": {"splat": _fraction(totals["splat"], totals["valid"])},
        "supervised_u5": {"splat": _fraction(totals["splat_supervised"], totals["supervised"])},
        "per_patch": patches,
    }
    for size in CLOSING_SIZES_PX:
        report["whole_u5"][f"closed_{size}px"] = _fraction(
            closed_totals[size]["whole"], totals["valid"]
        )
        report["supervised_u5"][f"closed_{size}px"] = _fraction(
            closed_totals[size]["supervised"], totals["supervised"]
        )
    return report


def geometry_ceiling(
    pieces: Iterable[tuple[dict[str, Any], Tifxyz]],
    references: Sequence[retrieval_eval.ReferenceSegmentGT],
    *,
    z_range: tuple[float, float] | None,
    max_distance_vox: float,
    max_cell_spread: float,
    normal_convention: str,
    pixel_convention: str,
    min_piece_area_cm2: float,
    min_matched_px: int,
    bbox_pad_vox: float,
    profile_search_vox: float | None = 16.0,
    progress: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Coverage the frozen evaluator would report if every matched pixel had a prediction.

    ``pieces`` yields ``(export entry, mesh)`` in any order: the unique-reference-pixel rule
    breaks ties by piece name, so the result does not depend on it. Returns the report and keeps
    the evaluator under ``"_evaluator"`` for callers that want the canvases.
    """
    evaluator = retrieval_eval.StreamingReferenceEvaluator(
        [GEOMETRY_MODEL], references, z_range=z_range
    )
    boxes = [
        (ref.bbox_min - float(bbox_pad_vox), ref.bbox_max + float(bbox_pad_vox))
        for ref in references
        if ref.bbox_min is not None and ref.bbox_max is not None
    ]
    profile = (
        _NodeProfile(references, normal_convention=normal_convention, search_vox=profile_search_vox)
        if profile_search_vox is not None
        else None
    )
    counts = {
        "listed": 0,
        "below_min_area": 0,
        "no_valid_nodes": 0,
        "outside_reference_boxes": 0,
        "below_min_matched_px": 0,
        "without_normal_alignment": 0,
        "streamed": 0,
    }
    records: list[dict[str, Any]] = []
    for entry, mesh in pieces:
        name = str(entry["piece"])
        counts["listed"] += 1
        if progress is not None:
            progress(counts["listed"], name)
        if _piece_area_cm2(entry) < float(min_piece_area_cm2):
            counts["below_min_area"] += 1
            continue
        if not mesh.valid.any():
            counts["no_valid_nodes"] += 1
            continue
        if not _near_a_reference(mesh, boxes):
            counts["outside_reference_boxes"] += 1
            continue
        if profile is not None:
            profile.add_piece(mesh)
        matched = retrieval_eval.project_piece_to_reference_segments(
            mesh,
            references,
            pixel_convention=pixel_convention,
            normal_convention=normal_convention,
            max_distance_vox=float(max_distance_vox),
            max_cell_spread=float(max_cell_spread),
            min_matched_px=int(min_matched_px),
        )
        if matched is None:
            counts["below_min_matched_px"] += 1
            continue
        if matched.get("normal_alignment_cosine") is None:
            counts["without_normal_alignment"] += 1
        else:
            counts["streamed"] += 1
        evaluator.add_piece(name, _full_support_maps(matched["matched"].shape), matched)
        records.append(
            {
                "piece": name,
                "nominal_readable_cm2": entry.get("nominal_readable_cm2"),
                "locked_core_cm2": entry.get("locked_core_cm2"),
                "matched_px": int(matched["matched"].sum()),
                "supervised_px": int(matched["supervised"].sum()),
                "ink_px": int(matched["ink"].sum()),
                "median_distance_vox": matched["median_distance_vox"],
                "normal_alignment_cosine": matched["normal_alignment_cosine"],
                "aligned_face": matched["aligned_face"],
                "matched_segments": list(matched["matched_segments"]),
            }
        )

    dense = evaluator.dense_report()
    patches = evaluator.per_patch_report()
    ceiling = {
        "whole_u5_valid_px": dense["whole_u5_valid_px"],
        "whole_u5_covered_px": dense["whole_u5_covered_px"],
        "whole_u5_sheet_coverage": dense["whole_u5_sheet_coverage"],
        "u5_supervised_px": patches["u5_supervised_px"],
        "u5_supervised_covered_px": patches["u5_supervised_covered_px"],
        "u5_supervised_coverage": patches["u5_supervised_coverage"],
        "median_sheet_offset_vox": dense["median_sheet_offset_vox"],
        "p90_sheet_offset_vox": dense["p90_sheet_offset_vox"],
        "per_segment": {
            seg_id: {
                key: seg[key]
                for key in (
                    "u5_valid_px",
                    "u5_covered_px",
                    "u5_sheet_coverage",
                    "u5_supervised_px",
                    "u5_supervised_covered_px",
                    "u5_supervised_coverage",
                    "median_sheet_offset_vox",
                    "p90_sheet_offset_vox",
                )
            }
            for seg_id, seg in dense["per_segment"].items()
        },
        "per_patch": {
            key: {
                "u5_supervised_px": rec["u5_supervised_px"],
                "u5_ink_px": rec["u5_ink_px"],
                "u5_covered_ref_px": rec["u5_covered_ref_px"],
                "patch_coverage": rec["patch_coverage"],
            }
            for key, rec in patches["patches_by_key"].items()
        },
    }
    return {
        "pieces": counts,
        "ceiling": ceiling,
        "splat_holes": _splat_hole_report(evaluator),
        "node_profile": profile.summary(evaluator) if profile is not None else None,
        "piece_records": sorted(records, key=lambda r: r["piece"]),
        "_evaluator": evaluator,
    }


def judge_floors(report: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Compare a :func:`geometry_ceiling` report with the coverage floors of a frozen spec.

    Only coverage is judged: it can only fall when real model support replaces full support. The
    median sheet offset is reported but is not monotone, so it is not part of this rule.

    Three outcomes. ``FLOORS_REACHABLE``: every ceiling, counted as the evaluator counts, is at
    or above its floor. ``FLOORS_UNREACHABLE``: some floor is out of reach even after the
    rounding holes are closed, so the surface itself falls short.
    ``FLOORS_UNREACHABLE_AS_COUNTED``: the evaluator's count falls short but the closed count
    does not, so what stops the run is the coverage metric, not the surface.
    """
    criteria = spec["pass_fail_criteria"]
    dense = criteria["D1_dense_herculex_vs_published_u5"]
    sparse = criteria["P1_sparse_u5_label_check"]
    patch_floor = float(sparse.get("min_per_patch_coverage", sparse["min_u5_supervised_coverage"]))
    ceiling, holes = report["ceiling"], report["splat_holes"]
    checks: list[dict[str, Any]] = [
        {
            "gate": "D1.min_whole_u5_sheet_coverage",
            "floor": float(dense["min_whole_u5_sheet_coverage"]),
            "ceiling": ceiling["whole_u5_sheet_coverage"],
            "closed": holes["whole_u5"][CLOSED_KEY],
        },
        {
            "gate": "P1.min_u5_supervised_coverage",
            "floor": float(sparse["min_u5_supervised_coverage"]),
            "ceiling": ceiling["u5_supervised_coverage"],
            "closed": holes["supervised_u5"][CLOSED_KEY],
        },
    ]
    per_patch = ceiling.get("per_patch") or {}
    for key in sparse.get("required_patches") or sorted(per_patch):
        checks.append(
            {
                "gate": f"P1.min_per_patch_coverage[{key}]",
                "floor": patch_floor,
                "ceiling": (per_patch.get(key) or {}).get("patch_coverage"),
                "closed": (holes["per_patch"].get(key) or {}).get(CLOSED_KEY),
            }
        )
    for check in checks:
        for count, flag in (("ceiling", "reachable"), ("closed", "reachable_closed")):
            check[flag] = check[count] is not None and check[count] >= check["floor"]
    if all(check["reachable"] for check in checks):
        verdict = REACHABLE
    elif all(check["reachable_closed"] for check in checks):
        verdict = UNREACHABLE_AS_COUNTED
    else:
        verdict = UNREACHABLE
    return {
        "verdict": verdict,
        "checks": checks,
        "unreachable": [check["gate"] for check in checks if not check["reachable"]],
        "unreachable_closed": [check["gate"] for check in checks if not check["reachable_closed"]],
    }
