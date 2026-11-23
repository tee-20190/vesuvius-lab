"""Stage 1 (HerculeX known-writing pilot): sealed config, reference pre-checks, scoring, acceptance.

The stage directory holds ``manifest.json`` (inputs, settings and acceptance tolerances, declared
before any candidate output exists) and ``FREEZE.json`` (its canonical SHA-256). The runner reads
the manifest only through :func:`load_sealed` and requires the seal to be committed.

Everything here is NumPy and standard library, so it runs in the workstation's test suite; the
Colab runner (``scripts/colab_stage1_herculex.py``) only adds I/O, HerculeX and PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from . import benchmark, controls, metrics, tifxyz
from . import ct_sampling as cs
from .herculex_guard import REDIRECTING_VARIABLES

MANIFEST_NAME = benchmark.MANIFEST_FILENAME
FREEZE_NAME = benchmark.FREEZE_FILENAME
FREEZE_FORMAT = 1
BRICK = 128  # voxels per HerculeX brick side
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

STAGE1_CODE_FILES: tuple[str, ...] = (
    "src/vesuvius_lab/blind_review.py",
    "src/vesuvius_lab/cli.py",
    "src/vesuvius_lab/controls.py",
    "src/vesuvius_lab/ct_sampling.py",
    "src/vesuvius_lab/herculex_driver.py",
    "src/vesuvius_lab/herculex_guard.py",
    "src/vesuvius_lab/mesh_audit.py",
    "src/vesuvius_lab/registration.py",
    "src/vesuvius_lab/stage1.py",
    "src/vesuvius_lab/tifxyz.py",
    "scripts/colab_stage1_herculex.py",
)
_REQUIRED = (
    "stage_id", "manifest_format", "herculex", "ct", "reference", "inference", "sampling",
    "registration", "geometry_audit", "controls", "blind_review", "acceptance", "outputs",
)


class Stage1Error(RuntimeError):
    """The Stage 1 configuration is inconsistent, unsealed, or a pre-check failed."""


# ------------------------------------------------------------------------------------------
# HerculeX's unit arithmetic, recomputed so the config cannot carry a wrong unit
# ------------------------------------------------------------------------------------------


def unit_plan(height: int, unit_rows: int, cell: int) -> list[tuple[int, int, int, int]]:
    """``(first_row, last_row, low_plane, high_plane)`` of every ``rows-*`` unit of a level.

    The same arithmetic as ``unwrapping/detection/detect_nodes.py::chunks`` at 9f59e96: units of
    ``unit_rows`` brick rows sharing one row with their neighbour, each owning the cell planes
    between the middles of its shared rows.
    """
    edge, per_row = 2, BRICK // cell
    seam = per_row // 2
    rows, top = -(-height // BRICK), -(-height // cell) - edge
    planned, first = [], 0
    while True:
        last = min(rows, first + unit_rows)
        low = edge if first == 0 else first * per_row + seam
        high = top if last == rows else (last - 1) * per_row + seam
        if min(high, top) > min(low, top):
            planned.append((first, last, min(low, top), min(high, top)))
        if last == rows:
            return planned
        first = last - 1


def default_band(height: int, unit_rows: int) -> tuple[int, int]:
    """Brick rows of the clean-cache ``--band`` unit (no atlas: the middle of the scan)."""
    rows = -(-height // BRICK)
    first = max(0, int(rows / 2 - unit_rows / 2))
    return first, min(rows, first + unit_rows)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Stage1Error(message)


def validate_manifest(manifest: Any) -> None:
    """Structural and arithmetic checks every consumer relies on. Raises :class:`Stage1Error`."""
    _require(isinstance(manifest, dict), "manifest must be a JSON object")
    _require(
        type(manifest.get("manifest_format")) is int and manifest["manifest_format"] in (1, 2, 3, 4, 5, 6),
        "unsupported Stage 1 manifest format",
    )
    missing = [key for key in _REQUIRED if key not in manifest]
    _require(not missing, f"manifest is missing required keys: {missing}")
    hx, ct, ref = manifest["herculex"], manifest["ct"], manifest["reference"]
    _require(bool(_HEX40.fullmatch(str(hx.get("commit")))), "herculex.commit must be 40 lowercase hex characters")
    _require(bool(_HEX64.fullmatch(str(hx.get("uv_lock_sha256")))), "herculex.uv_lock_sha256 must be 64 hex characters")

    constants, unit = hx["expected_constants"], hx["work_unit"]
    scale = 2 ** int(unit["level"])
    _require(unit["level"] == constants["sheet_level"], "work_unit.level must equal HerculeX's sheet level")
    _require(unit["level_shape_zyx"] == ct["level_1"]["shape_zyx"] and unit["level"] == 1,
             "work_unit.level_shape_zyx must be the CT level-1 shape")
    plan = unit_plan(unit["level_shape_zyx"][0], constants["unit_rows"], constants["cell"])
    match = [p for p in plan if [p[0], p[1]] == unit["rows"]]
    _require(len(match) == 1, f"work_unit.rows {unit['rows']} is not a unit HerculeX would cut: {plan}")
    first, last, low, high = match[0]
    _require(unit["name"] == f"rows-{first:04d}-{last:04d}", f"work_unit.name must be rows-{first:04d}-{last:04d}")
    _require(unit["cell_planes"] == [low, high], f"work_unit.cell_planes must be {[low, high]}")
    _require(unit["fetched_native_z"] == [first * BRICK * scale, last * BRICK * scale],
             "work_unit.fetched_native_z does not follow from its rows")
    _require(unit["owned_native_z"] == [low * constants["cell"] * scale, high * constants["cell"] * scale],
             "work_unit.owned_native_z does not follow from its cell planes")
    band = default_band(unit["level_shape_zyx"][0], constants["unit_rows"])
    _require(list(band) != unit["rows"], "the work unit must not be the default band")

    crop = ref["crop"]
    (r0, r1), (c0, c1) = crop["rows"], crop["cols"]
    canvas = ref["labels"]["shape"]
    _require(0 <= r0 < r1 <= canvas[0] and 0 <= c0 < c1 <= canvas[1], "reference crop lies outside the label canvas")
    _require(ref["surface_stack"]["shape_zyx"][1:] == canvas, "surface stack and labels must share one canvas")
    z_low, z_high = crop["mesh_xyz_bounds"][0][2], crop["mesh_xyz_bounds"][1][2]
    _require(unit["owned_native_z"][0] <= z_low and z_high <= unit["owned_native_z"][1],
             "the reference crop's z range must lie inside the work unit's owned interval")
    _require(not (band[0] * BRICK * scale <= z_low and z_high <= band[1] * BRICK * scale),
             "the default band would also cover the crop; the forbidden-band rationale no longer holds")
    _require(ref["conventions"]["pixel"] in tifxyz.PIXEL_OFFSETS, "reference.conventions.pixel is not a known convention")
    _require(ref["conventions"]["normal"] in tifxyz.NORMAL_CONVENTIONS, "reference.conventions.normal is unknown")
    _require(ref["mesh"]["grid_shape"][0] * ref["mesh"]["stride"] == canvas[0]
             and ref["mesh"]["grid_shape"][1] * ref["mesh"]["stride"] == canvas[1],
             "reference mesh grid times stride must give the label canvas")
    for name, digest in ref["mesh"]["sha256"].items():
        _require(bool(_HEX64.fullmatch(str(digest))), f"reference.mesh.sha256[{name}] must be 64 hex characters")

    env = hx["environment"]
    moved = sorted(set(env) & {"HERCULEX_DATA", *REDIRECTING_VARIABLES})
    _require(not moved, f"herculex.environment may not set {moved}")
    _require(env.get("HERCULEX_UNIT_ROWS") == str(constants["unit_rows"]), "HERCULEX_UNIT_ROWS must equal unit_rows")
    _require(hx["sampling_mesh"] == {"cells": constants["mesh_smoothing_cells"], "reach": constants["bridge_cells"]},
             "herculex.sampling_mesh must be HerculeX's own sampling settings")
    _require(hx["min_free_gib"]["before_fetch"] >= constants["detect_floor_gib"]
             and hx["min_free_gib"]["before_fit_and_export"] * 2**30 >= constants["sampling_floor_bytes"],
             "herculex.min_free_gib must not undercut HerculeX's own floors")

    inference, acceptance = manifest["inference"], manifest["acceptance"]
    models = inference["models"]
    _require(len(set(models)) == len(models) and set(models) <= set(inference["checkpoint_sha256"]),
             "inference.models must be distinct and each have a pinned checkpoint SHA-256")
    _require(inference["primary_model"] in models and acceptance["gating_model"] == inference["primary_model"],
             "acceptance.gating_model must be inference.primary_model, one of inference.models")
    _require(bool(_HEX64.fullmatch(str(inference["registry_freeze_digest"]))), "registry_freeze_digest must be 64 hex")
    _require(acceptance.get("declared_before_any_candidate_output") is True,
             "acceptance must be declared before any candidate output")

    sampling, air = manifest["sampling"], manifest["controls"]["air_gap"]
    shifts = sampling["depth_shifts_vox"]
    _require(sampling["model_depth"] % 2 == 1, "sampling.model_depth must be odd")
    _require(shifts == sorted(set(shifts)) and 0.0 in shifts and all(float(s).is_integer() for s in shifts),
             "sampling.depth_shifts_vox must be distinct ascending whole voxels including 0")
    span = air_gap_half_span(manifest)
    _require(air["min_abs_offset_vox"] + span <= air["profile_reach_vox"],
             "the air-gap profile reach is too short for the sampling window")
    _require(manifest["controls"]["panel_px"] == manifest["blind_review"]["panel_px"], "controls and blind_review panel_px differ")
    selection = manifest["controls"]["window_selection"]
    _require(int(selection["lattice_px"]) >= 1 and int(selection["min_separation_px"]) >= 0,
             "controls.window_selection needs lattice_px >= 1 and min_separation_px >= 0")
    for kind in ("known_text_positive", "blank_papyrus"):
        spec = manifest["controls"][kind]
        _require(int(spec["count"]) >= 0 and int(spec["masked_count"]) >= 0,
                 f"controls.{kind} needs count >= 0 and masked_count >= 0")
    _require(0.0 <= float(manifest["blind_review"]["min_shown_fraction_per_candidate_panel"]) <= 1.0,
             "blind_review.min_shown_fraction_per_candidate_panel must lie in [0, 1]")
    _require(int(sampling["candidate"]["depth_alignment"]["profile_lattice_px"]) >= 1,
             "sampling.candidate.depth_alignment.profile_lattice_px must be >= 1")
    _require(set(manifest["blind_review"]["models_in_bundle"]) <= set(models), "models_in_bundle must be inference models")
    _require(acceptance["coverage"]["supervised_px"] == crop["supervised_px"], "acceptance.coverage.supervised_px must equal the crop's")

    if manifest["manifest_format"] >= 2:
        review = manifest["blind_review"]
        readers = review["reader_criteria"]
        _require(
            isinstance(review["min_independent_readers"], int)
            and review["min_independent_readers"] >= 2,
            "at least two independent readers are required",
        )
        _require(
            readers["primary_model"] == inference["primary_model"]
            and set(readers["companion_models"]) == set(models) - {inference["primary_model"]}
            and set(review["models_in_bundle"]) == set(models),
            "reader model roles disagree",
        )
        loc = readers["localization"]
        if manifest["manifest_format"] == 2:
            _require(
                all(0 < loc[k] <= 1 for k in ("min_ink_recall", "min_precision", "min_iou"))
                and loc["min_enrichment"] > 1
                and 0 < loc["max_box_union_area"] < 1,
                "invalid localization thresholds",
            )
        else:
            _validate_localization_review(manifest)
        _require(
            acceptance["same_winding"]["require_fitted_support"] is True,
            "fitted support must gate winding",
        )
        _require(
            acceptance["candidate_calibration"]["require_all_contributing_pieces"] is True,
            "all contributing pieces must have an evaluable raw CT calibration",
        )
        uri = ct["uri"].removeprefix("s3://vesuvius-challenge-open-data/")
        _require(
            uri.startswith(ct["sample_id"] + "/volumes/")
            and ct["http_source_level_1"]
            == f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{uri}/1",
            "CT URI and canonical level-1 source disagree",
        )
        counts = ct["unit_brick_inventory"]
        slots = (last - first) * int(
            np.prod(
                [
                    -(-s // c)
                    for s, c in zip(ct["level_1"]["shape_zyx"][1:], ct["level_1"]["chunks"][1:])
                ]
            )
        )
        _require(
            counts["present"] > 0
            and counts["absent"] >= 0
            and counts["present"] + counts["absent"] == slots
            and all(bool(_HEX64.fullmatch(counts[k])) for k in ("sha256", "content_sha256")),
            "invalid level-1 inventory",
        )
        _require(hx["sampling_mesh"]["reach"] <= 8, "bridge cap exceeds eight grid steps")


V5_LOCALIZATION_KEYS = {"min_ink_recall", "min_informedness", "max_displacement_p", "max_box_union_area"}
V5_NULL = "toroidal_display_pixel_displacements_of_the_same_union"
V5_NEGATIVES = "eligible_displayed_pixels_without_any_ink_label"
# v6: the displacement rule is gated on the translation-robust rank of the same score field.
V6_LOCALIZATION_SCORER = "translation_robust_displacement_rank_v6"
V6_ALIGNMENT_KEYS = ("radius", "neighbourhood", "threshold", "rank", "gate", "reported")


def _validate_localization_review(manifest: dict[str, Any]) -> None:
    """Check the versioned per-panel rule, aggregation and donor guard."""
    review = manifest["blind_review"]
    loc = review["reader_criteria"]["localization"]
    if manifest["manifest_format"] >= 4:
        _require(review.get("localization_footprint") == "half_open_display_pixel_centres",
                 "v4 and later require the exact display-pixel footprint")
    if manifest["manifest_format"] >= 5:
        _require(set(loc) == V5_LOCALIZATION_KEYS,
                 "v5 and later localization names exactly recall, informedness, displacement rank and the area cap")
        _require(
            0 < loc["min_ink_recall"] <= 1
            and 0 < loc["min_informedness"] <= 1
            and 0 < loc["max_displacement_p"] < 1
            and 0 < loc["max_box_union_area"] < 1,
            "invalid v5 or later localization thresholds",
        )
        _require(
            review.get("localization_null") == V5_NULL and review.get("localization_negatives") == V5_NEGATIVES,
            "v5 and later name their displacement null and their presumptive negatives",
        )
    else:
        area_threshold = "recall_per_area_gt" if manifest["manifest_format"] == 4 else "min_recall_per_area"
        _require(
            set(loc) == {"min_ink_recall", "min_precision", "min_iou", area_threshold, "max_box_union_area"},
            "localization names exactly recall, precision, IoU, recall per area and the area cap",
        )
        _require(
            all(0 < loc[k] <= 1 for k in ("min_ink_recall", "min_precision", "min_iou"))
            and 0 < loc["max_box_union_area"] < 1
            and loc[area_threshold] > 1 / loc["max_box_union_area"] >= 1,
            "invalid localization thresholds (recall per area must exceed one over the area cap)",
        )
    if manifest["manifest_format"] >= 6:
        alignment = review.get("localization_alignment")
        _require(
            review.get("localization_scorer") == V6_LOCALIZATION_SCORER
            and isinstance(alignment, dict)
            and set(alignment) == set(V6_ALIGNMENT_KEYS)
            and all(isinstance(alignment[k], str) and alignment[k].strip() for k in V6_ALIGNMENT_KEYS),
            "v6 names its translation-robust localization scorer and declares its alignment rule",
        )
    else:
        _require("localization_scorer" not in review and "localization_alignment" not in review,
                 "only v6 and later declare a translation-robust localization scorer")
    agg = review["reader_criteria"]["localization_aggregation"]
    _require(
        all(type(agg.get(k)) is int for k in ("share_numerator", "share_denominator", "tolerated_failures"))
        and 0 < agg["share_numerator"] <= agg["share_denominator"]
        and agg["tolerated_failures"] in (0, 1)
        and agg.get("strict_area_cap") is True,
        "invalid localization aggregation",
    )
    guard = manifest["controls"]["window_selection"]["masked_known_text_donor"]
    _require(
        type(guard.get("min_shown_supervised_ink_px")) is int
        and type(guard.get("min_shown_supervised_blank_px")) is int
        and guard["min_shown_supervised_ink_px"] >= 1
        and guard["min_shown_supervised_blank_px"] >= 1
        and 0 <= guard.get("min_shown_ink_share_of_window", -1) <= 1,
        "the masked known-text donor guard must keep supervised ink and blank shown",
    )
    _require(bool(_HEX64.fullmatch(str(review.get("instructions_sha256")))), "blind_review.instructions_sha256 must be 64 hex")
    if manifest["manifest_format"] >= 5:
        anchor = review.get("external_anchor")
        _require(
            isinstance(anchor, dict)
            and all(isinstance(anchor.get(k), str) and anchor[k].strip()
                    for k in ("issuance", "pre_unseal", "channel", "auditor_checks", "limits")),
            "v5 and later declare their external anchor procedure before the run",
        )


def air_gap_half_span(manifest: dict[str, Any]) -> int:
    """Voxels either side of an air-gap window centre that must be clear of tissue."""
    sampling = manifest["sampling"]
    reach = sampling["model_depth"] // 2 + max(abs(s) for s in sampling["depth_shifts_vox"])
    return int(reach + manifest["controls"]["air_gap"]["guard_vox"])


# ------------------------------------------------------------------------------------------
# Seal
# ------------------------------------------------------------------------------------------


def _seal_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    hx, ct, ref, accept = manifest["herculex"], manifest["ct"], manifest["reference"], manifest["acceptance"]
    summary = {
        "herculex_commit": hx["commit"],
        "ct": f"{ct['sample_id']}:{ct['volume_id']}",
        "work_unit": hx["work_unit"]["name"],
        "reference_segment": ref["segment"],
        "reference_crop": ref["crop"],
        "checkpoints": {name: manifest["inference"]["checkpoint_sha256"][name] for name in manifest["inference"]["models"]},
        "gating_model": accept["gating_model"],
        "min_supervised_coverage": accept["coverage"]["min_supervised_coverage"],
        "min_auc_on_covered": accept["ink"]["min_auc_on_covered"],
        "air_gap_max_fraction": accept["false_positive"]["air_gap_max_fraction"],
    }
    if manifest["manifest_format"] >= 3:  # earlier seals keep their exact summary
        review = manifest["blind_review"]
        summary["reader_localization"] = {
            **review["reader_criteria"]["localization"],
            "aggregation": review["reader_criteria"]["localization_aggregation"],
        }
        summary["reader_instructions_sha256"] = review["instructions_sha256"]
        if manifest["manifest_format"] >= 4:
            summary["reader_localization"]["footprint"] = review["localization_footprint"]
        if manifest["manifest_format"] >= 5:
            summary["reader_localization"]["null"] = review["localization_null"]
            summary["reader_localization"]["negatives"] = review["localization_negatives"]
            summary["external_anchor_channel"] = review["external_anchor"]["channel"]
        if manifest["manifest_format"] >= 6:
            summary["reader_localization"]["scorer"] = review["localization_scorer"]
            summary["reader_localization"]["alignment"] = review["localization_alignment"]
    return summary


def build_freeze(stage_dir: str | Path) -> dict[str, Any]:
    """The freeze payload of a stage directory. Deterministic: no clocks, no paths."""
    stage_dir = Path(stage_dir)
    files = {
        name: benchmark.canonical_sha256(benchmark.load_json_strict(stage_dir / name))
        for name in benchmark.sealed_files(stage_dir)
    }
    try:
        manifest = benchmark.load_json_strict(stage_dir / MANIFEST_NAME)
    except benchmark.FreezeError as exc:
        raise Stage1Error(str(exc)) from exc
    validate_manifest(manifest)
    body: dict[str, Any] = {
        "freeze_format": FREEZE_FORMAT,
        "stage_id": manifest["stage_id"],
        "algorithm": "sha256",
        "canonicalization": "json: sort_keys, separators=(',', ':'), ensure_ascii",
        "files": files,
        "sealed": _seal_summary(manifest),
    }
    return {**body, "freeze_digest": benchmark.canonical_sha256(body)}


def write_freeze(stage_dir: str | Path, *, force: bool = False) -> Path:
    """Write ``FREEZE.json``; refuses to replace one unless ``force`` (declare a new version instead)."""
    out_path = Path(stage_dir) / FREEZE_NAME
    payload = build_freeze(stage_dir)
    if out_path.exists() and not force:
        raise Stage1Error(
            f"{out_path} already exists. Tolerances declared for a stage are changed by declaring "
            "a new stage version (..._v2), not by re-freezing this one."
        )
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return out_path


def verify_freeze(stage_dir: str | Path) -> dict[str, Any]:
    """Strictly verify a stage directory against its ``FREEZE.json`` and return the freeze."""
    stage_dir = Path(stage_dir)
    freeze_path = stage_dir / FREEZE_NAME
    if not freeze_path.is_file():
        raise Stage1Error(f"{freeze_path} not found: this stage is not sealed and must not be run")
    try:
        recorded = benchmark.load_json_strict(freeze_path)
        expected = build_freeze(stage_dir)
    except benchmark.FreezeError as exc:
        raise Stage1Error(str(exc)) from exc
    if recorded != expected:
        differing = sorted(key for key in set(recorded) | set(expected) if recorded.get(key) != expected.get(key))
        raise Stage1Error(
            f"FREEZE verification failed for {stage_dir}: {differing} differ from a fresh freeze "
            "(the manifest or the freeze was edited after sealing)"
        )
    return recorded


def load_sealed(stage_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the seal, then return ``(manifest, freeze)``. The only sanctioned way to read it."""
    stage_dir = benchmark.resolve_benchmark_dir(stage_dir)
    freeze = verify_freeze(stage_dir)
    return benchmark.load_json_strict(stage_dir / MANIFEST_NAME), freeze


def code_file_digests(repo_root: str | Path) -> dict[str, str]:
    """LF-normalized SHA-256 of every Stage 1 code file plus the seven parity-bound files."""
    root = Path(repo_root).resolve()
    digests = dict(benchmark.code_file_digests(root))
    missing = [rel for rel in STAGE1_CODE_FILES if not (root / rel).is_file()]
    if missing:
        raise Stage1Error(f"missing Stage 1 code files under {root}: {missing}")
    for rel in STAGE1_CODE_FILES:
        digests[rel] = hashlib.sha256((root / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return digests


# ------------------------------------------------------------------------------------------
# Orientation rule and reference pre-checks
# ------------------------------------------------------------------------------------------


def volume_centre_xy(shape_zyx: tuple[int, int, int]) -> tuple[float, float]:
    return (shape_zyx[2] - 1) / 2.0, (shape_zyx[1] - 1) / 2.0


def inward_statistics(points: np.ndarray, normals: np.ndarray, valid: np.ndarray, centre_xy) -> dict[str, Any]:
    """How a normal field relates to the scan's axis: share and sign of pixels facing the centre."""
    if not valid.any():
        return {"pixels": 0, "share_inward": None, "mean_cosine": None, "sign": 0}
    inward = np.stack([centre_xy[0] - points[0], centre_xy[1] - points[1]]).astype(np.float64)
    inward /= np.maximum(np.linalg.norm(inward, axis=0), 1e-9)
    cosine = (normals[:2] * inward).sum(axis=0)[valid]
    return {
        "pixels": int(valid.sum()),
        "share_inward": float((cosine > 0).mean()),
        "mean_cosine": float(cosine.mean()),
        "sign": 1 if cosine.sum() >= 0 else -1,
    }


def patch_origins(crop: dict[str, Any], stride: int, patches: int, vertices: int) -> list[tuple[int, int]]:
    """Top-left nodes of ``patches`` vertex blocks spread evenly over the crop, by a fixed rule."""
    side = round(patches**0.5)
    if side * side != patches:
        raise Stage1Error(f"reference_parity.patches must be a square number, got {patches}")
    out = []
    for axis_range in (crop["rows"], crop["cols"]):
        low = -(-axis_range[0] // stride) + 1
        high = (axis_range[1] - 1) // stride - vertices
        if high < low:
            raise Stage1Error("the crop is too small for the reference parity patches")
        out.append([round(low + (high - low) * (k + 0.5) / side) for k in range(side)])
    return [(i, j) for i in out[0] for j in out[1]]


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def reference_checks(
    mesh: tifxyz.Tifxyz,
    ct: cs.ChunkedVolume,
    stack: cs.ChunkedVolume,
    manifest: dict[str, Any],
    *,
    exact_step: int = 4,
) -> dict[str, Any]:
    """Coordinate, normal-sign and layer-order pre-check on the published reference only.

    Compares raw CT sampled along the reference mesh's normals with the published surface stack:
    the handoff's vertex check (+-0.5 voxel against layers 13 and 14, pixels on the nodes), the
    exact-convention check (all layers, pixels at their centres), HerculeX's face rule applied to
    the reference, and the orientation rule applied to the reference. Returns measurements; the
    tolerances are applied by :func:`evaluate_reference`.
    """
    ref = manifest["reference"]
    conventions, crop = ref["conventions"], ref["crop"]
    parity = manifest["acceptance"]["reference_parity"]
    stride = int(mesh.stride)
    layers = ref["surface_stack"]["shape_zyx"][0]
    centre_layer = (layers - 1) / 2.0
    lower, upper = parity["handoff_vertex_check"]["layers"]
    vertex_offsets = parity["handoff_vertex_check"]["offsets_vox"]
    survey = manifest["sampling"]["candidate"]["depth_alignment"]["survey_offsets_vox"]
    survey_offsets = np.arange(survey[0], survey[1] + 1, dtype=np.float64)
    kwargs = {"normal_convention": conventions["normal"], "normal_sign": conventions["normal_sign"]}

    ours_vertex, theirs_vertex, ours_all, theirs_all = [], [], [], []
    origins = patch_origins(crop, stride, parity["patches"], parity["patch_vertices"])
    for i0, j0 in origins:
        rows = (i0 * stride, (i0 + parity["patch_vertices"] - 1) * stride + 1)
        cols = (j0 * stride, (j0 + parity["patch_vertices"] - 1) * stride + 1)
        box = stack.read_box((0, rows[0], cols[0]), (layers, rows[1], cols[1]))

        on_nodes = tifxyz.pixel_surface(mesh, rows, cols, pixel_convention="node", **kwargs)
        at = (slice(None), slice(None, None, stride), slice(None, None, stride))
        if not on_nodes.valid[at[1:]].all():
            raise Stage1Error(f"reference parity patch at node {(i0, j0)} is not fully valid")
        sampled = cs.sample_layers(ct, on_nodes.points[at], on_nodes.normals[at], on_nodes.valid[at[1:]], vertex_offsets, tile=64)
        ours_vertex.append(sampled.reshape(2, -1))
        theirs_vertex.append(box[[lower, upper]][at].reshape(2, -1))

        centred = tifxyz.pixel_surface(mesh, rows, cols, pixel_convention=conventions["pixel"], **kwargs)
        sub = (slice(None), slice(None, None, exact_step), slice(None, None, exact_step))
        points, normals, valid = centred.points[sub], centred.normals[sub], centred.valid[sub[1:]]
        published = np.arange(layers) - centre_layer
        ours_all.append(cs.sample_layers(ct, points, normals, valid, published, tile=64).reshape(layers, -1))
        theirs_all.append(box[sub].reshape(layers, -1))

    ours_vertex, theirs_vertex = np.concatenate(ours_vertex, axis=1), np.concatenate(theirs_vertex, axis=1)
    ours_all, theirs_all = np.concatenate(ours_all, axis=1).astype(np.float64), np.concatenate(theirs_all, axis=1).astype(np.float64)

    # The face position is taken over the whole crop on an even lattice: where the published mesh
    # sits relative to the sheet's face varies by about a voxel from place to place.
    whole = tifxyz.pixel_surface(mesh, tuple(crop["rows"]), tuple(crop["cols"]), pixel_convention=conventions["pixel"], **kwargs)
    lattice = int(parity["face_lattice_px"])
    even = (slice(None), slice(lattice // 2, None, lattice), slice(lattice // 2, None, lattice))
    columns = cs.sample_layers(ct, whole.points[even], whole.normals[even], whole.valid[even[1:]], survey_offsets, tile=1)
    profile = controls.mean_profile(columns, step=1)

    step = 40
    coarse = (slice(None), slice(None, None, step), slice(None, None, step))
    centre = volume_centre_xy(ct.spec.shape)
    return {
        "patch_origin_nodes": [list(origin) for origin in origins],
        "handoff_vertex_check": {
            "vertices": int(ours_vertex.shape[1]),
            "matching_r": _pearson(ours_vertex, theirs_vertex),
            "reversed_r": _pearson(ours_vertex, theirs_vertex[::-1]),
        },
        "exact_convention_check": {
            "pixels": int(ours_all.shape[1]),
            "forward_r": _pearson(ours_all, theirs_all),
            "reversed_r": _pearson(ours_all, theirs_all[::-1]),
            "mean_abs_diff_gray": float(np.abs(ours_all - theirs_all).mean()),
        },
        "face_fall": {**controls.face_fall(profile, survey_offsets), "columns": int(whole.valid[even[1:]].sum())},
        "orientation_rule_on_reference": {
            "axis_xy": list(centre),
            **inward_statistics(whole.points[coarse], whole.normals[coarse], whole.valid[coarse[1:]], centre),
        },
        "crop_valid_fraction": float(whole.valid.mean()),
    }


# ------------------------------------------------------------------------------------------
# Scoring on the reference canvas
# ------------------------------------------------------------------------------------------


def _fraction(mask: np.ndarray, region: np.ndarray) -> float | None:
    return float(mask[region].mean()) if region.any() else None


def score_crop(
    *,
    reference_probability: np.ndarray,
    candidate_probability: np.ndarray | None,
    covered: np.ndarray | None,
    ink: np.ndarray,
    supervised: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Pixel metrics over the supervised pixels of the scoring crop.

    ``covered`` marks canvas pixels registered to a fitted piece and rendered there. Fitted
    scores are taken over supervised covered pixels only, next to the coverage itself and to the
    reference render's score on those same pixels. Ink that is not covered counts as missed in
    ``ink_recall_whole_crop``.
    """
    supervised = supervised.astype(bool)
    positive = ink.astype(bool) & supervised
    blank = supervised & ~positive
    total, total_ink = int(supervised.sum()), int(positive.sum())
    out: dict[str, Any] = {
        "supervised_px": total,
        "supervised_ink_px": total_ink,
        "reference": {
            "auc": metrics.roc_auc(reference_probability[supervised], positive[supervised]),
            "ink_recall": _fraction(reference_probability >= threshold, positive),
            "blank_fraction_at_or_above_threshold": _fraction(reference_probability >= threshold, blank),
        },
        "candidate": None,
    }
    if candidate_probability is None or covered is None:
        return out
    region = supervised & covered
    n_region = int(region.sum())
    hit = (candidate_probability >= threshold) & region
    auc = metrics.roc_auc(candidate_probability[region], positive[region]) if n_region else None
    same = metrics.roc_auc(reference_probability[region], positive[region]) if n_region else None
    out["candidate"] = {
        "covered_supervised_px": n_region,
        "missing_supervised_px": total - n_region,
        "supervised_coverage": n_region / total if total else None,
        "covered_supervised_ink_px": int((positive & region).sum()),
        "auc_on_covered": auc,
        "reference_auc_on_same_pixels": same,
        "auc_drop_vs_reference_on_same_pixels": (same - auc) if auc is not None and same is not None else None,
        "ink_recall_on_covered": _fraction(hit, positive & region),
        "ink_recall_whole_crop": float((hit & positive).sum() / total_ink) if total_ink else None,
        "blank_fraction_at_or_above_threshold": _fraction(hit, blank & region),
    }
    return out


# ------------------------------------------------------------------------------------------
# Pre-declared acceptance
# ------------------------------------------------------------------------------------------


def _criterion(name: str, value: Any, passed: bool | None, rule: str, *, gating: bool = True) -> dict[str, Any]:
    return {"criterion": name, "value": value, "rule": rule, "passed": passed, "gating": gating}


def _at_least(value: float | None, bound: float) -> bool | None:
    return None if value is None else bool(value >= bound)


def _at_most(value: float | None, bound: float) -> bool | None:
    return None if value is None else bool(value <= bound)


def evaluate_reference(parity: dict[str, Any], measured: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply the pre-declared reference-parity tolerances to :func:`reference_checks` output."""
    vertex, exact = measured["handoff_vertex_check"], measured["exact_convention_check"]
    spec_vertex, spec_exact = parity["handoff_vertex_check"], parity["exact_convention_check"]
    margin = (
        None
        if vertex["matching_r"] is None or vertex["reversed_r"] is None
        else vertex["matching_r"] - vertex["reversed_r"]
    )
    fall = measured["face_fall"]["face_position_vox"]
    expected = parity["face_position_vox"]
    orientation = measured["orientation_rule_on_reference"]
    return [
        _criterion("reference_vertex_matching_order", vertex["matching_r"],
                   _at_least(vertex["matching_r"], spec_vertex["min_matching_r"]),
                   f"r of CT at +-0.5 voxel against published layers 13/14 >= {spec_vertex['min_matching_r']}"),
        _criterion("reference_vertex_order_margin", margin, _at_least(margin, spec_vertex["min_margin_over_reversed"]),
                   f"matching r exceeds reversed r by >= {spec_vertex['min_margin_over_reversed']}"),
        _criterion("reference_exact_forward", exact["forward_r"], _at_least(exact["forward_r"], spec_exact["min_forward_r"]),
                   f"r of all layers at pixel centres >= {spec_exact['min_forward_r']}"),
        _criterion("reference_exact_reversed", exact["reversed_r"], _at_most(exact["reversed_r"], spec_exact["max_reversed_r"]),
                   f"the same with layers reversed <= {spec_exact['max_reversed_r']}"),
        _criterion("reference_exact_gray_difference", exact["mean_abs_diff_gray"],
                   _at_most(exact["mean_abs_diff_gray"], spec_exact["max_mean_abs_diff_gray"]),
                   f"mean absolute difference <= {spec_exact['max_mean_abs_diff_gray']} gray levels"),
        _criterion("reference_face_position", fall, bool(abs(fall - expected["expected"]) <= expected["tolerance"]),
                   f"face position on the reference within {expected['tolerance']} of {expected['expected']} voxels"),
        _criterion("orientation_rule_on_reference", orientation["share_inward"],
                   None if orientation["share_inward"] is None
                   else bool(orientation["sign"] == 1 and orientation["share_inward"] >= parity["orientation_rule_min_share_inward"]),
                   f"reference normals face the scan centre at >= {parity['orientation_rule_min_share_inward']} of pixels"),
    ]


def evaluate_reference_render(acceptance: dict[str, Any], model: str, scores: dict[str, Any]) -> list[dict[str, Any]]:
    """The tolerances that need only the reference mesh's own render: applied before the fit."""
    gating = model == acceptance["gating_model"]
    ref_spec, fp = acceptance["reference_render"], acceptance["false_positive"]
    reference, reverse = scores["reference"], scores.get("reference_reverse_auc")
    margin = None if reference["auc"] is None or reverse is None else reference["auc"] - reverse
    return [
        _criterion(f"{model}:reference_render_auc", reference["auc"], _at_least(reference["auc"], ref_spec["min_auc"]),
                   f"reference-mesh render AUC over all supervised pixels >= {ref_spec['min_auc']}", gating=gating),
        _criterion(f"{model}:reference_layer_order", margin, _at_least(margin, ref_spec["min_auc_margin_over_reversed_depth"]),
                   f"forward AUC exceeds reversed-depth AUC by >= {ref_spec['min_auc_margin_over_reversed_depth']}", gating=gating),
        _criterion(f"{model}:blank_false_positive_reference", reference["blank_fraction_at_or_above_threshold"],
                   _at_most(reference["blank_fraction_at_or_above_threshold"], fp["blank_reference_max_fraction"]),
                   f"supervised blank pixels at or above {fp['threshold']} <= {fp['blank_reference_max_fraction']}", gating=gating),
    ]


def claim_air_pixels(surface, centres, eligible, claimed, *, grid_pixels=None, claimed_grid=None):
    """Assign a rasterized native-voxel footprint to one evaluated pixel in stable panel order.

    Both the fitted surface anchor and the sampled air centre must be new. Coordinates in
    this scan fit in 21 signed bits per axis. Row-major order breaks ties within a panel.
    """
    take = np.zeros(eligible.size, dtype=bool)
    indices = np.flatnonzero(eligible)

    def keys(points):
        xyz = np.floor(points.reshape(3, -1)[:, indices].astype(np.float64) + 0.5).astype(np.int64)
        if np.any(np.abs(xyz) >= (1 << 20)):
            raise ValueError("physical coordinate exceeds the voxel key range")
        x, y, z = xyz + (1 << 20)
        return ((x << 42) | (y << 21) | z).tolist()

    anchors, air = claimed
    for pixel, anchor, centre in zip(indices, keys(surface), keys(centres)):
        grid_pixel = None if grid_pixels is None else int(grid_pixels.flat[pixel])
        if grid_pixel is not None and grid_pixel in claimed_grid:
            continue
        if anchor not in anchors and centre not in air:
            if grid_pixel is not None:
                claimed_grid.add(grid_pixel)
            anchors.add(anchor)
            air.add(centre)
            take[pixel] = True
    return take.reshape(eligible.shape)


def evaluate_model(acceptance: dict[str, Any], model: str, scores: dict[str, Any], air_gap: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Apply the pre-declared pixel tolerances to one model's measurements."""
    gating = model == acceptance["gating_model"]
    cov, ink, fp = (acceptance[key] for key in ("coverage", "ink", "false_positive"))
    candidate = scores.get("candidate") or {}
    rows = [
        *evaluate_reference_render(acceptance, model, scores),
        _criterion(f"{model}:supervised_coverage", candidate.get("supervised_coverage"),
                   _at_least(candidate.get("supervised_coverage"), cov["min_supervised_coverage"]),
                   f"registered supervised pixels / {cov['supervised_px']} >= {cov['min_supervised_coverage']}", gating=gating),
        _criterion(f"{model}:fitted_auc_on_covered", candidate.get("auc_on_covered"),
                   _at_least(candidate.get("auc_on_covered"), ink["min_auc_on_covered"]),
                   f"fitted-mesh render AUC over registered supervised pixels >= {ink['min_auc_on_covered']}", gating=gating),
        _criterion(f"{model}:fitted_auc_drop", candidate.get("auc_drop_vs_reference_on_same_pixels"),
                   _at_most(candidate.get("auc_drop_vs_reference_on_same_pixels"), ink["max_auc_drop_vs_reference_on_same_pixels"]),
                   f"reference AUC minus fitted AUC on the same pixels <= {ink['max_auc_drop_vs_reference_on_same_pixels']}", gating=gating),
        _criterion(f"{model}:ink_recall_whole_crop", candidate.get("ink_recall_whole_crop"),
                   _at_least(candidate.get("ink_recall_whole_crop"), ink["min_ink_recall_whole_crop_at_0.5"]),
                   f"supervised ink registered and at or above {fp['threshold']}, over all of it, >= {ink['min_ink_recall_whole_crop_at_0.5']}", gating=gating),
        _criterion(f"{model}:blank_false_positive_fitted", candidate.get("blank_fraction_at_or_above_threshold"),
                   _at_most(candidate.get("blank_fraction_at_or_above_threshold"), fp["blank_candidate_max_fraction"]),
                   f"registered supervised blank pixels at or above {fp['threshold']} <= {fp['blank_candidate_max_fraction']}", gating=gating),
    ]
    cleared = (air_gap or {}).get("cleared_px")
    enough = cleared is not None and cleared >= fp["air_gap_min_cleared_px"]
    fraction = (air_gap or {}).get("fraction_at_or_above_threshold") if enough else None
    rows.append(_criterion(f"{model}:air_gap_cleared_area", cleared, bool(enough),
                           f"verified-clear air-gap pixels >= {fp['air_gap_min_cleared_px']}", gating=gating))
    rows.append(_criterion(f"{model}:air_gap_false_positive", fraction, _at_most(fraction, fp["air_gap_max_fraction"]),
                           f"verified-clear air-gap pixels at or above {fp['threshold']} <= {fp['air_gap_max_fraction']}", gating=gating))
    return rows


def evaluate_calibration(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    """A flat or unmeasured registered piece cannot disappear from the stage decision."""
    used = [piece for piece in pieces if piece["contributes"]]
    evaluated = sum(piece["calibration"]["evaluable"] is True for piece in used)
    return _criterion(
        "candidate_raw_ct_face_calibration",
        {"evaluable": evaluated, "contributing": len(used)},
        True if used and evaluated == len(used) else None,
        "every contributing piece must have a supported face from its pre-registration CT survey",
    )


def evaluate_winding(acceptance: dict[str, Any], pieces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same-winding agreement over the fitted pieces that contribute registered pixels."""
    spec = acceptance["same_winding"]
    used = [p for p in pieces if p.get("contributes") and p["winding"]["nodes"]]
    if not used:
        return [
            _criterion("same_winding_consistency", None, None, "no fitted piece contributes registered pixels"),
            _criterion("same_winding_offset", None, None, "no fitted piece contributes registered pixels"),
        ]
    weights = np.array([p["winding"]["nodes"] for p in used], dtype=np.float64)
    shares = np.array([p["winding"]["share_within_tolerance"] for p in used])
    consistency = float((weights * shares).sum() / weights.sum())
    worst = float(max(abs(p["winding"]["median_offset_vox"]) for p in used))
    checks = [
        _criterion(
            "same_winding_consistency",
            consistency,
            consistency >= spec["min_consistency_of_contributing_pieces"],
            f"node-weighted share within tolerance of each piece's own median offset >= {spec['min_consistency_of_contributing_pieces']}",
        ),
        _criterion(
            "same_winding_offset",
            worst,
            worst <= spec["max_abs_median_offset_vox"],
            f"largest |median offset| of a contributing piece <= {spec['max_abs_median_offset_vox']} voxels",
        ),
    ]
    if spec.get("require_fitted_support"):
        tested = sum(p["winding"]["tested_fitted_nodes"] for p in used)
        good = sum(p["winding"]["consistent_fitted_nodes"] for p in used)
        share = good / tested if tested else None
        checks.append(
            _criterion(
                "same_winding_fitted_support",
                share,
                _at_least(share, spec["min_consistency_of_contributing_pieces"]),
                "consistent fitted nodes / all fitted nodes in the reference footprint",
            )
        )
    return checks


def summarize(criteria: list[dict[str, Any]]) -> dict[str, Any]:
    gating = [c for c in criteria if c["gating"]]
    return {
        "criteria": criteria,
        "all_gating_criteria_passed": bool(gating) and all(c["passed"] is True for c in gating),
        "failed_gating_criteria": [c["criterion"] for c in gating if c["passed"] is False],
        "unevaluable_gating_criteria": [c["criterion"] for c in gating if c["passed"] is None],
    }


# ------------------------------------------------------------------------------------------
# Sampling windows, canvas validity, panels and archives
# ------------------------------------------------------------------------------------------


def parse_json_bytes(raw):
    """Strict JSON from the same immutable bytes whose SHA-256 the receipt records."""
    return json.loads(
        raw,
        object_pairs_hook=benchmark._reject_duplicate_keys,
        parse_constant=benchmark._reject_constant,
    )


@contextmanager
def private_output(path):
    """Exclusively create a 0600 file and discard it if writing or closing fails."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


def create_run_signer(path):
    """Create an exclusive run-private Ed25519 seed outside the run archive."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    with private_output(path) as f:
        f.write(key.private_bytes_raw())
        f.flush()
        os.fsync(f.fileno())
    return key.public_key().public_bytes_raw().hex()


def load_run_signer(path, public_key=None):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    try:
        key = Ed25519PrivateKey.from_private_bytes(Path(path).read_bytes())
    except (ValueError, OSError) as exc:
        raise Stage1Error(
            f"cannot load decision signer {path}: {exc}. Put the run's one signer file in its custody folder."
        ) from exc
    if public_key is not None and key.public_key().public_bytes_raw().hex() != public_key:
        raise Stage1Error("decision signer differs from the public bundle")
    return key


def sign_artifact(payload, signer):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    # Advance retains the verified key in memory through signing, even if its file is replaced.
    key = signer if isinstance(signer, Ed25519PrivateKey) else load_run_signer(signer)
    return {
        **payload,
        "signature": {
            "algorithm": "Ed25519",
            "public_key": key.public_key().public_bytes_raw().hex(),
            "value": key.sign(benchmark.canonical_json_bytes(payload)).hex(),
        },
    }


def verify_signature(artifact, public_key):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    signature = artifact.get("signature") if isinstance(artifact, dict) else None
    try:
        if (
            not isinstance(signature, dict)
            or signature.get("algorithm") != "Ed25519"
            or signature.get("public_key") != public_key
        ):
            raise ValueError("signer differs from the public bundle")
        payload = {k: v for k, v in artifact.items() if k != "signature"}
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key)).verify(
            bytes.fromhex(signature["value"]), benchmark.canonical_json_bytes(payload)
        )
    except (KeyError, TypeError, ValueError, InvalidSignature) as exc:
        raise Stage1Error("invalid Ed25519 artifact signature") from exc


def verify_pixel_receipt(path, manifest, freeze, bundle, commitment):
    """Authenticate the run, its key and metrics, then independently apply the sealed pixel gates."""
    receipt_bytes = Path(path).read_bytes()
    receipt = parse_json_bytes(receipt_bytes)
    public = bundle["manifest"]["decision_public_key"]
    verify_signature(receipt, public)
    for field in ("stage_id", "freeze_digest"):
        _require(
            receipt.get(field) == freeze[field] == commitment.get(field),
            f"pixel receipt {field} mismatch",
        )
    _require(
        receipt["run_id"] == commitment["run_id"]
        and receipt["seal_verified_before_any_candidate_output"] is True
        and receipt["repo_head"] == receipt["expected_commit"]
        and receipt["expected_freeze_digest"] == freeze["freeze_digest"],
        "pixel receipt run or prospective seal mismatch",
    )
    _require(
        receipt["blinded_bundle"]["key_sha256"] == commitment["key_sha256"]
        and receipt["blinded_bundle"]["bundle_sha256"] == bundle["sha256"],
        "pixel receipt bundle/key mismatch",
    )
    metrics_path = Path(path).with_name("metrics.json")
    metrics_bytes = metrics_path.read_bytes()
    data = parse_json_bytes(metrics_bytes)
    _require(
        hashlib.sha256(metrics_bytes).hexdigest() == receipt["metrics_sha256"]
        and all(data[k] == receipt[k] for k in ("stage_id", "freeze_digest", "run_id")),
        "pixel metrics binding mismatch",
    )
    accept = manifest["acceptance"]
    criteria = evaluate_reference(accept["reference_parity"], data["reference_precheck"])
    criteria.append(evaluate_calibration(data["pieces"]))
    criteria += evaluate_winding(accept, data["pieces"])
    for model in manifest["inference"]["models"]:
        criteria += evaluate_model(
            accept, model, data["scores"][model], data["air_gap"]["pooled"][model]
        )
    result = summarize(criteria)
    _require(
        receipt["acceptance"] == {k: v for k, v in result.items() if k != "criteria"},
        "pixel gate summary mismatch",
    )
    return receipt, result, hashlib.sha256(receipt_bytes).hexdigest()


def stack_offsets(center: float, depth: int, shifts: list[float]) -> tuple[list[float], list[int]]:
    """One contiguous stack holding every depth-shifted model window, and where each starts.

    The windows are ``depth`` layers one voxel apart about ``center + shift``. Because the
    shifts are whole voxels they are slices of a single stack, which is sampled once:
    ``stack[start : start + depth]`` is the window of the shift at the same index.
    """
    if depth % 2 == 0 or not shifts or any(not float(s).is_integer() for s in shifts):
        raise Stage1Error("depth must be odd and shifts whole voxels")
    half, low, high = depth // 2, min(shifts), max(shifts)
    offsets = [center + low - half + k for k in range(int(high - low) + depth)]
    return offsets, [int(s - low) for s in shifts]


def render_limits(mesh: tifxyz.Tifxyz, canvas_hw: tuple[int, int], pixel_convention: str) -> tuple[int, int]:
    """Rows and columns of the canvas that still lie on the mesh grid (the rest cannot be rendered)."""
    offset = tifxyz.pixel_offset_of(pixel_convention)
    height, width = mesh.grid_shape
    return (
        min(canvas_hw[0], int(np.floor((height - 1) * mesh.stride - offset)) + 1),
        min(canvas_hw[1], int(np.floor((width - 1) * mesh.stride - offset)) + 1),
    )


def canvas_validity(mesh: tifxyz.Tifxyz, canvas_hw: tuple[int, int], pixel_convention: str) -> np.ndarray:
    """Which canvas pixels the reference mesh can render (four valid nodes with tangents)."""
    _, _, known = tifxyz.node_tangents(mesh.xyz, mesh.valid)
    offset = tifxyz.pixel_offset_of(pixel_convention)
    height, width = mesh.grid_shape
    rows, cols = render_limits(mesh, canvas_hw, pixel_convention)
    out = np.zeros(canvas_hw, dtype=bool)
    out[:rows, :cols] = tifxyz.cell_mask(
        known,
        tifxyz.grid_cells(0, rows, mesh.stride, height, offset),
        tifxyz.grid_cells(0, cols, mesh.stride, width, offset),
    )
    return out


def extract_tile(image: np.ndarray, y0: int, x0: int, size: int, fill: Any) -> np.ndarray:
    """The ``size`` square at ``(y0, x0)`` of ``[..., H, W]``, padded with ``fill`` past the edges."""
    out = np.full((*image.shape[:-2], size, size), fill, dtype=image.dtype)
    part = image[..., y0 : y0 + size, x0 : x0 + size]
    out[..., : part.shape[-2], : part.shape[-1]] = part
    return out


def panel_tiles(shape_hw: tuple[int, int], panel: int) -> list[tuple[int, int]]:
    """Top-left corners of the whole ``panel``-pixel tiles of an image (no partial tiles)."""
    return [
        (y, x)
        for y in range(0, shape_hw[0] - panel + 1, panel)
        for x in range(0, shape_hw[1] - panel + 1, panel)
    ]


def tiles_inside(shape_hw: tuple[int, int], panel: int) -> list[tuple[int, int]]:
    """Top-left corners of the whole ``panel``-pixel tiles of a grid centred in an image.

    Along an axis of ``n`` pixels there are ``n // panel`` tiles, with the remainder split evenly
    before and after them, so no tile overhangs the image and none overlaps another. An axis
    shorter than one panel gets a single tile at 0, which then overhangs.
    """
    origins = []
    for length in shape_hw:
        count = length // panel
        first = (length - count * panel) // 2
        origins.append([first + k * panel for k in range(count)] if count else [0])
    return [(y, x) for y in origins[0] for x in origins[1]]


def jsonable(value: Any) -> Any:
    """Plain JSON types from NumPy scalars, arrays, tuples and paths.

    A non-finite float becomes the string ``"nan"`` / ``"inf"`` / ``"-inf"``: visible in the
    file, and never a reason for the last step of a long run to fail to write its receipt.
    """
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else str(number)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload: Any) -> Path:
    """Write a report as strict JSON (no NaN tokens), creating its folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, allow_nan=False), encoding="utf-8")
    return path


def zip_in_parts(folder: Path, out_prefix: Path, max_bytes: int, *,
                 on_part_closed: Callable[[Path], None] | None = None) -> list[Path]:
    """Archive ``folder`` as ``<out_prefix>.partNN.zip`` files of at most ``max_bytes`` each.

    Stored, not compressed, so part sizes are known in advance. The data drive is FAT32: a
    single file may not exceed 4 GiB, and one larger than ``max_bytes`` is refused here.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise Stage1Error(f"archive source directory missing: {folder}")
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    parts: list[list[Path]] = [[]]
    used = 0
    for path in files:
        size = path.stat().st_size + 2 * len(path.relative_to(folder).as_posix()) + 128
        if size > max_bytes:
            raise Stage1Error(f"{path} ({path.stat().st_size} bytes) does not fit one archive part of {max_bytes}")
        if used + size > max_bytes and parts[-1]:
            parts.append([])
            used = 0
        parts[-1].append(path)
        used += size
    written = []
    for index, members in enumerate(parts):
        if not members:
            continue
        out = Path(f"{out_prefix}.part{index + 1:02d}.zip")
        out.parent.mkdir(parents=True, exist_ok=True)
        # Publish only closed parts. A write/close failure cannot leave a truncated final ZIP.
        with TemporaryDirectory(dir=out.parent) as temp:
            pending = Path(temp) / out.name
            with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                for path in members:
                    archive.write(path, path.relative_to(folder).as_posix())
            pending.replace(out)
            written.append(out)
            if on_part_closed is not None:
                on_part_closed(out)
    return written
