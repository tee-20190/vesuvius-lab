"""Step 3B candidate deep-zoom & prize-verification primitives (pure NumPy / SciPy / Pillow).

Provides zero-PyTorch, fully CPU-testable verification tools used by
``scripts/colab_deep_verify_candidate.py`` (and shared prize-target resolution for
``scripts/colab_hunt_scroll.py``):

1. **Prize-validated scroll resolution & exact physical ROI geometry** (exact ``4 cm^2``
   pixel side length from voxel spacing, ROI validation, integral-image peak auto-centering).
2. **Dihedral TTA (1x / 2x / 4x / 8x)** duck-typed for both ``np.ndarray`` and ``torch.Tensor``.
3. **Dense depth autofocus & far off-sheet negative controls** (``INVARIANTS.md`` 5b): plans
   contiguous CT depth slabs covering dense on-sheet sweeps (default ``-6,-4,-2,-1,0,1,2,4,6``)
   plus far off-sheet controls (``-20,+20``) across both ``+n`` and ``-n`` faces, summarizes the
   quantitative depth-response curve, measures FWHM / face asymmetry / on-to-off ratio, and plots
   the depth curve directly with Pillow.
4. **Orthogonal CT cross-section proof**: extracts ``U-depth`` and ``V-depth`` CT slices cutting
   right through top ink peaks, overlaying the fitted mesh centerline (``dz=0``), autofocused peak
   depth, off-sheet depths, and aligned 1D directional consensus profile.
5. **5-model multi-family summary & blinded review pack** (``INVARIANTS.md`` 5c): exports
   identically sized, identically masked, identically contrast-mapped anonymized PNG panels under
   cryptographically random IDs plus a separate sealed ``blind_key.json`` and SHA-256
   ``blind_commitment.json`` with zero leakage.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import secrets
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import blind_review, catalog, hunter
from . import flat_inference as fi
from .storage import sha256_file

DIHEDRAL_TTA_CHOICES = (1, 2, 4, 8)
DEFAULT_ON_SHEET_SHIFTS = (-6, -4, -2, -1, 0, 1, 2, 4, 6)
DEFAULT_OFF_SHEET_SHIFTS = (-20, 20)
ALL_VERIFICATION_MODELS = (
    "argus_v3",
    "argus_v3_ik_clean",
    "reader_v3",
    "hecate_9_6um",
    "ink_8um_v8in",
    "studio_softloss_20261023",
)
CORE_FIVE_MODELS = (
    "argus_v3",
    "argus_v3_ik_clean",
    "reader_v3",
    "hecate_9_6um",
    "ink_8um_v8in",
)
UNET_VERIFICATION_MODELS = ("argus_v3", "argus_v3_ik_clean", "reader_v3")
PHERC0841_EXCLUDED_MODELS = frozenset({"studio_softloss_20261023"})
BLIND_PACK_FORMAT = "vesuvius-lab step3b blinded review pack"
BLIND_PACK_VERSION = 1
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_UM_RE = re.compile(r"(\d+\.\d+)um")

BLIND_PACK_INSTRUCTIONS = """\
Blind review of candidate ink-detection panels (Step 3B verification).

Every PNG in panels/ is one square grayscale panel rendered at the identical pixel scale,
identical display mapping ([0.0, 1.0] -> [0, 255]), and identical footprint mask (dark gray
background = masked area). You are not told which scroll, face polarity, depth shift, or
model produced any panel. Some panels are reversed-face or far off-sheet negative controls
that contain no writing at all.

Score EVERY panel listed in manifest.json on a 0-3 scale without assuming any Greek word:
  0 = blank / noise / non-letter texture
  1 = isolated stroke or ambiguous blob
  2 = probable multi-stroke letter cluster
  3 = coherent multi-letter sequence / line of writing

Return a JSON verdict listing each panel_id, integer score (0..3), tight normalized bounding
boxes [x0, y0, x1, y1] for any score >= 1, and brief visual notes. Do not open blind_key.json
before all independent reviewers have committed their verdicts.
"""


# ------------------------------------------------------------------------------------------
# Prize target resolution & exact physical ROI geometry
# ------------------------------------------------------------------------------------------


def resolve_prize_scroll_target(
    sample_id: str, track: catalog.PrizeTrack = "first_letters"
) -> dict[str, Any]:
    """Resolve and strictly prize-validate a scroll to its official S3 OME-Zarr URI & spacing."""
    volume_id = catalog.eligible_volume_id(sample_id, track)
    if volume_id is None:
        # Delegate to validate_prize_volume for the detailed prize-rule error message.
        catalog.validate_prize_volume(sample_id, "__invalid__", track)
        raise AssertionError("unreachable")
    uri = catalog.PRIZE_ELIGIBLE_OME_ZARR_URLS.get((sample_id, volume_id))
    if uri is None:
        raise ValueError(f"{sample_id}/{volume_id}: no pinned official OME-Zarr URI on record")
    catalog.validate_prize_uri(sample_id, volume_id, uri, track)
    match = _UM_RE.search(uri)
    if not match:
        raise ValueError(f"Could not parse voxel spacing from URI: {uri}")
    return {
        "sample_id": sample_id,
        "volume_id": volume_id,
        "track": track,
        "uri": uri,
        "pixel_size_um": float(match.group(1)),
    }


def validate_models_for_scroll(models: Sequence[str], sample_id: str) -> list[str]:
    """Validate model list against known models and cross-scroll training-leakage guards."""
    chosen: list[str] = []
    seen: set[str] = set()
    for raw in models:
        name = str(raw).strip()
        if not name:
            continue
        if name not in ALL_VERIFICATION_MODELS:
            raise ValueError(
                f"Unknown verification model {name!r}; expected subset of {list(ALL_VERIFICATION_MODELS)}"
            )
        if name not in seen:
            seen.add(name)
            chosen.append(name)
    if not chosen:
        raise ValueError("At least one verification model must be selected")
    if str(sample_id) == "PHerc0841":
        blocked = [m for m in chosen if m in PHERC0841_EXCLUDED_MODELS]
        if blocked:
            raise ValueError(
                f"Refusing to score PHerc0841 with {blocked}: trained on PHerc0841 "
                "(strictly excluded from cross_scroll_v2 / PHerc0841 evaluation)."
            )
    return chosen


def compute_target_box_px(pixel_size_um: float, target_area_cm2: float = 4.0) -> dict[str, Any]:
    """Compute exact square pixel dimensions for a physical target area (default ``4.0 cm^2``)."""
    um = float(pixel_size_um)
    area = float(target_area_cm2)
    if not (math.isfinite(um) and um > 0.0):
        raise ValueError(f"pixel_size_um must be finite and positive, got {pixel_size_um!r}")
    if not (math.isfinite(area) and area > 0.0):
        raise ValueError(f"target_area_cm2 must be finite and positive, got {target_area_cm2!r}")
    side_cm = math.sqrt(area)
    side_um = side_cm * 1e4
    side_px = max(64, round(side_um / um))
    actual_area_cm2 = float((side_px * um * 1e-4) ** 2)
    return {
        "target_area_cm2": area,
        "side_cm": round(side_cm, 6),
        "side_um": round(side_um, 2),
        "side_px": int(side_px),
        "pixel_size_um": um,
        "actual_area_cm2": round(actual_area_cm2, 6),
    }


def validate_mesh_target_provenance(
    meta: dict[str, Any],
    target: dict[str, Any],
    *,
    require_metadata: bool = False,
    max_spacing_rel_diff: float = 0.05,
) -> dict[str, Any]:
    """Verify ``tifxyz/meta.json`` belongs to the requested scroll & volume before touching S3.

    Hard-rejects any mismatch in ``sample``/``sample_id``/``scroll`` or ``scan``/``volume_id``/
    ``volume`` (and ``voxel_um`` when present) so a mesh from one scroll can never be verified
    under another scroll's CT volume or prize label.
    """
    mesh_sample = (
        meta.get("sample")
        or meta.get("sample_id")
        or meta.get("scroll")
        or meta.get("scroll_id")
    )
    mesh_volume = (
        meta.get("scan")
        or meta.get("volume_id")
        or meta.get("volume")
        or meta.get("scan_id")
    )
    mesh_um = meta.get("voxel_um") if meta.get("voxel_um") is not None else meta.get("pixel_size_um")

    if require_metadata and (not mesh_sample or not mesh_volume):
        raise ValueError(
            "tifxyz meta.json is missing required scroll/volume provenance fields "
            f"(sample={mesh_sample!r}, scan={mesh_volume!r})"
        )
    if mesh_sample is not None and str(mesh_sample).strip() != str(target["sample_id"]).strip():
        raise ValueError(
            f"Mesh scroll mismatch: tifxyz meta.json belongs to scroll {mesh_sample!r}, "
            f"not requested --scroll {target['sample_id']!r}"
        )
    if mesh_volume is not None and str(mesh_volume).strip() != str(target["volume_id"]).strip():
        raise ValueError(
            f"Mesh volume/scan mismatch: tifxyz meta.json belongs to volume {mesh_volume!r}, "
            f"not target volume {target['volume_id']!r} ({target['sample_id']})"
        )
    if mesh_um is not None:
        m_um = float(mesh_um)
        t_um = float(target["pixel_size_um"])
        if t_um > 0 and abs(m_um - t_um) / t_um > float(max_spacing_rel_diff):
            raise ValueError(
                f"Mesh voxel spacing mismatch: meta.json voxel_um={m_um} differs from "
                f"target pixel_size_um={t_um} by > {max_spacing_rel_diff*100:.1f}%"
            )
    return {
        "mesh_sample": str(mesh_sample) if mesh_sample is not None else None,
        "mesh_volume": str(mesh_volume) if mesh_volume is not None else None,
        "mesh_voxel_um": float(mesh_um) if mesh_um is not None else None,
        "provenance_present": bool(mesh_sample is not None or mesh_volume is not None),
        "matched": True,
    }


def validate_hunt_handoff(
    hunt_summary_path: Path,
    *,
    target: dict[str, Any],
    piece_name: str,
    face: str,
    mesh_content_sha256: str,
    normal_convention: str,
    pixel_convention: str,
    explicit_roi: tuple[int, int, int, int] | None = None,
    candidate_id: str | None = None,
) -> dict[str, Any]:
    """Bind Step 3B verification strictly to a Step 3A hunt ``summary.json`` custody record."""
    summary_path = Path(hunt_summary_path)
    if not summary_path.is_file():
        raise ValueError(f"--hunt-summary file not found: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    s_target = summary.get("target") or {}
    if s_target.get("sample_id") != target["sample_id"]:
        raise ValueError(
            f"Hunt summary scroll {s_target.get('sample_id')!r} != requested {target['sample_id']!r}"
        )
    if s_target.get("volume_id") != target["volume_id"]:
        raise ValueError(
            f"Hunt summary volume {s_target.get('volume_id')!r} != target {target['volume_id']!r}"
        )
    if summary.get("normal_convention") and summary["normal_convention"] != normal_convention:
        raise ValueError(
            f"Hunt summary normal_convention {summary['normal_convention']!r} != {normal_convention!r}"
        )
    if summary.get("pixel_convention") and summary["pixel_convention"] != pixel_convention:
        raise ValueError(
            f"Hunt summary pixel_convention {summary['pixel_convention']!r} != {pixel_convention!r}"
        )

    cands = list(summary.get("top_candidates") or [])
    matched: list[dict[str, Any]] = []
    for c in cands:
        c_face = str(c.get("face", "")).split("@", 1)[0]
        if str(c.get("piece")) != str(piece_name):
            continue
        if c_face != face:
            continue
        if candidate_id is not None and str(c.get("candidate_id")) != str(candidate_id):
            continue
        matched.append(c)
    if not matched:
        raise ValueError(
            f"No hunt candidate matching piece={piece_name!r}, face={face!r}"
            + (f", candidate_id={candidate_id!r}" if candidate_id else "")
            + f" in {summary_path}"
        )
    if len(matched) > 1 and candidate_id is None:
        if explicit_roi is not None:
            by_roi = [
                c
                for c in matched
                if (
                    int(c["y0"]),
                    int(c["y0"]) + int(c["size_px"]),
                    int(c["x0"]),
                    int(c["x0"]) + int(c["size_px"]),
                )
                == explicit_roi
            ]
            if len(by_roi) == 1:
                matched = by_roi
        if len(matched) > 1:
            ids = [str(c.get("candidate_id")) for c in matched]
            raise ValueError(
                f"Multiple hunt candidates match ({piece_name}, {face}): {ids}; pass --candidate-id"
            )
    cand = matched[0]

    expected_shas: set[str] = set()
    if cand.get("mesh_content_sha256"):
        expected_shas.add(str(cand["mesh_content_sha256"]))
    else:
        for inv_path in sorted(summary_path.parent.rglob("meshes/inventory.json")):
            try:
                inv_rows = json.loads(inv_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for row in inv_rows if isinstance(inv_rows, list) else []:
                if (
                    isinstance(row, dict)
                    and str(row.get("piece")) == str(piece_name)
                    and row.get("content_sha256")
                ):
                    expected_shas.add(str(row["content_sha256"]))
    if expected_shas and mesh_content_sha256 not in expected_shas:
        raise ValueError(
            f"Mesh content_sha256 {mesh_content_sha256} does not match hunt record "
            f"{sorted(expected_shas)} for {piece_name}"
        )

    locked_roi = (
        int(cand["y0"]),
        int(cand["y0"]) + int(cand["size_px"]),
        int(cand["x0"]),
        int(cand["x0"]) + int(cand["size_px"]),
    )
    if explicit_roi is not None and explicit_roi != locked_roi:
        raise ValueError(
            f"Explicit --roi {explicit_roi} disagrees with hunt candidate ROI {locked_roi} "
            f"for {cand.get('candidate_id')!r}"
        )
    return {
        "hunt_summary": str(summary_path),
        "hunt_run_id": summary.get("run_id"),
        "candidate_id": cand.get("candidate_id"),
        "piece": piece_name,
        "face": face,
        "locked_roi": list(locked_roi),
        "mesh_sha256_checked": bool(expected_shas),
        "mesh_content_sha256": mesh_content_sha256,
    }


def load_external_blind_panel(path: Path) -> np.ndarray:
    """Load an unmarked external 2D probability map (`.npy`, `.tif/.tiff`, or grayscale `.png`).

    Strictly refuses color/overlay RGB images (e.g., green ink label outlines) so blinded review
    packs can never accidentally embed annotated diagnostic panels.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"External blind panel file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p)
    elif suffix in (".tif", ".tiff"):
        import tifffile

        arr = tifffile.imread(p)
    else:
        with Image.open(p) as im:
            arr = np.asarray(im)

    arr = np.asarray(arr)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] in (3, 4):
            rgb = arr[:, :, :3]
            if not (
                np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
                and np.array_equal(rgb[:, :, 1], rgb[:, :, 2])
            ):
                raise ValueError(
                    f"External blind panel {p} contains color/overlay pixels (R!=G or G!=B); "
                    "only unmarked grayscale or float probability maps are permitted"
                )
            arr = rgb[:, :, 0]
        else:
            raise ValueError(f"External blind panel {p} must be 2D grayscale, got shape {arr.shape}")
    if arr.ndim != 2:
        raise ValueError(f"External blind panel {p} must be 2D, got shape {arr.shape}")
    out = arr.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError(f"External blind panel {p} contains non-finite values")
    if arr.dtype == np.uint16:
        out = out / 65535.0
    elif arr.dtype == np.uint8:
        out = out / 255.0
    elif float(out.max()) > 1.0 + 1e-4:
        if float(out.max()) <= 255.0:
            out = out / 255.0
        elif float(out.max()) <= 65535.0:
            out = out / 65535.0
        else:
            raise ValueError(
                f"External blind panel {p} values exceed expected [0, 1] or uint8/16 range"
            )
    return np.clip(out, 0.0, 1.0)


def parse_roi_spec(spec: str) -> tuple[int, int, int, int]:
    """Parse ``'u0,u1,v0,v1'`` (``row0,row1,col0,col1``) into four validated pixel bounds."""
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"--roi must have exactly 4 comma-separated ints (u0,u1,v0,v1), got {spec!r}")
    try:
        u0, u1, v0, v1 = (int(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"--roi values must be integers, got {spec!r}") from exc
    if u0 < 0 or v0 < 0 or u1 <= u0 or v1 <= v0:
        raise ValueError(f"--roi must satisfy 0 <= u0 < u1 and 0 <= v0 < v1, got {(u0, u1, v0, v1)}")
    return u0, u1, v0, v1


def validate_roi_bounds(
    shape_hw: tuple[int, int], roi: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """Validate ``(r0, r1, c0, c1)`` lies strictly within piece pixel dimensions ``shape_hw``."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    r0, r1, c0, c1 = (int(v) for v in roi)
    if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
        raise ValueError(f"ROI {(r0, r1, c0, c1)} lies outside piece pixel grid {(h, w)}")
    return r0, r1, c0, c1


def auto_center_roi(
    score_map: np.ndarray,
    valid_mask: np.ndarray,
    *,
    pixel_size_um: float,
    target_area_cm2: float = 4.0,
    min_coverage: float = 0.40,
) -> dict[str, Any]:
    """Find the highest-signal ``target_area_cm2`` box inside ``score_map`` via exact 2D sums.

    If the piece is narrower than the ideal square side along either axis, the box is clamped to
    the piece's dimension along that axis and ``clamped_to_piece`` is marked ``True``.
    """
    scores = np.clip(np.asarray(score_map, dtype=np.float64), 0.0, 1.0)
    mask = np.asarray(valid_mask, dtype=bool)
    if scores.ndim != 2 or scores.shape != mask.shape:
        raise ValueError(f"score_map {scores.shape} and valid_mask {mask.shape} must be matching 2D arrays")
    h, w = scores.shape
    box = compute_target_box_px(pixel_size_um, target_area_cm2)
    ideal_side = box["side_px"]
    win_h = min(ideal_side, h)
    win_w = min(ideal_side, w)
    clamped = (win_h < ideal_side) or (win_w < ideal_side)

    sig_masked = np.where(mask, scores, 0.0)
    sig_int = np.pad(sig_masked.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    cov_int = np.pad(mask.astype(np.int64).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    win_sig = (
        sig_int[win_h:, win_w:]
        - sig_int[:-win_h, win_w:]
        - sig_int[win_h:, :-win_w]
        + sig_int[:-win_h, :-win_w]
    )
    win_cov = (
        cov_int[win_h:, win_w:]
        - cov_int[:-win_h, win_w:]
        - cov_int[win_h:, :-win_w]
        + cov_int[:-win_h, :-win_w]
    ) / float(win_h * win_w)

    eligible = win_cov >= float(min_coverage)
    if eligible.any():
        # Mean signal on valid pixels weighted by sqrt(coverage) prefers dense text on intact papyrus.
        mean_sig = np.divide(win_sig, np.maximum(win_cov * win_h * win_w, 1.0))
        objective = np.where(eligible, mean_sig * np.sqrt(win_cov), -1.0)
    else:
        # Fallback: maximize coverage, breaking ties by total signal.
        objective = win_cov + 1e-6 * (win_sig / float(win_h * win_w))

    flat_best = int(np.argmax(objective))
    r0, c0 = np.unravel_index(flat_best, objective.shape)
    r0, c0 = int(r0), int(c0)
    r1, c1 = r0 + win_h, c0 + win_w
    cov_best = float(win_cov[r0, c0])
    valid_px = max(int(mask[r0:r1, c0:c1].sum()), 1)
    mean_best = float(win_sig[r0, c0] / valid_px)
    px_cm2 = (float(pixel_size_um) * 1e-4) ** 2
    return {
        "roi": [r0, r1, c0, c1],
        "height_px": int(win_h),
        "width_px": int(win_w),
        "ideal_side_px": int(ideal_side),
        "actual_area_cm2": round(float(win_h * win_w * px_cm2), 6),
        "papyrus_coverage": round(cov_best, 6),
        "peak_mean_signal": round(mean_best, 6),
        "clamped_to_piece": bool(clamped),
    }


def parse_int_list(text: str, *, allow_empty: bool = False, sort_values: bool = True) -> list[int]:
    """Parse comma-separated unique integers (e.g., ``'-6,-4,-2,-1,0,1,2,4,6'``)."""
    raw = [tok.strip() for tok in str(text).split(",") if tok.strip()]
    if not raw:
        if allow_empty:
            return []
        raise ValueError("Expected at least one integer")
    out: list[int] = []
    seen: set[int] = set()
    for tok in raw:
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid integer token {tok!r} in {text!r}") from exc
        if val in seen:
            raise ValueError(f"Duplicate integer {val} in {text!r}")
        seen.add(val)
        out.append(val)
    return sorted(out) if sort_values else out


# ------------------------------------------------------------------------------------------
# Dihedral TTA (1x / 2x / 4x / 8x) — duck-typed for NumPy and PyTorch
# ------------------------------------------------------------------------------------------


def dihedral_tta_indices(tta: int) -> tuple[int, ...]:
    """Return D4 variant indices for ``tta`` in ``(1, 2, 4, 8)``.

    * ``1``: identity ``(0,)``
    * ``2``: identity + horizontal flip ``(0, 1)`` (matches ``flat_inference``)
    * ``4``: C4 rotational subgroup ``(0, 2, 4, 6)`` (0, 90, 180, 270 deg)
    * ``8``: full D4 dihedral group ``(0, 1, 2, 3, 4, 5, 6, 7)``
    """
    n = int(tta)
    if n == 1:
        return (0,)
    if n == 2:
        return (0, 1)
    if n == 4:
        return (0, 2, 4, 6)
    if n == 8:
        return (0, 1, 2, 3, 4, 5, 6, 7)
    raise ValueError(f"tta must be one of {DIHEDRAL_TTA_CHOICES}, got {tta!r}")


def dihedral_tta_average(predict: Callable[[Any], Any], batch: Any, tta: int) -> Any:
    """Mean of ``predict`` over ``tta`` dihedral variants of a square ``[..., Y, X]`` batch."""
    indices = dihedral_tta_indices(tta)
    if len(indices) == 1:
        return predict(batch)
    total = None
    for idx in indices:
        aug = fi.tta_apply(batch, idx)
        if not isinstance(aug, np.ndarray) and hasattr(aug, "contiguous"):
            aug = aug.contiguous()
        restored = fi.tta_invert(predict(aug), idx)
        total = restored if total is None else total + restored
    return total / len(indices)


# ------------------------------------------------------------------------------------------
# Dense depth autofocus & far off-sheet negative-control planning and analysis
# ------------------------------------------------------------------------------------------


def build_depth_sampling_plan(
    on_sheet_shifts: Sequence[int] = DEFAULT_ON_SHEET_SHIFTS,
    off_sheet_shifts: Sequence[int] = DEFAULT_OFF_SHEET_SHIFTS,
    *,
    window_depth: int = 24,
    max_contiguous_layers: int = 128,
) -> dict[str, Any]:
    """Plan exact normal-offset sampling bands covering every on-sheet and off-sheet shift.

    Every shift ``s`` needs ``window_depth`` layers at ``s + (i - (window_depth - 1) / 2.0)``
    for ``i in range(window_depth)``. When all shifts fit inside ``max_contiguous_layers``, a
    single contiguous slab is returned (ideal for orthogonal CT cross-sections); otherwise shifts
    are grouped into minimal contiguous bands.
    """
    on_sorted = sorted({int(s) for s in on_sheet_shifts})
    off_sorted = sorted({int(s) for s in off_sheet_shifts})
    if not on_sorted:
        raise ValueError("on_sheet_shifts must not be empty")
    if not off_sorted:
        raise ValueError("off_sheet_shifts must not be empty")
    overlap = sorted(set(on_sorted) & set(off_sorted))
    if overlap:
        raise ValueError(f"off_sheet_shifts overlap on_sheet_shifts at {overlap}")
    if window_depth < 16 or window_depth % 2 != 0:
        raise ValueError(f"window_depth must be an even integer >= 16, got {window_depth}")

    all_shifts = sorted(on_sorted + off_sorted)
    half = (window_depth - 1) / 2.0
    total_span = (all_shifts[-1] - all_shifts[0]) + window_depth

    bands: list[dict[str, Any]] = []
    shift_slices: dict[int, dict[str, Any]] = {}

    if total_span <= max_contiguous_layers:
        grouped = [all_shifts]
    else:
        grouped = []
        current = [all_shifts[0]]
        for s in all_shifts[1:]:
            if (s - current[0]) + window_depth <= max_contiguous_layers:
                current.append(s)
            else:
                grouped.append(current)
                current = [s]
        grouped.append(current)

    for band_idx, group in enumerate(grouped):
        s_min, s_max = group[0], group[-1]
        n_layers = (s_max - s_min) + window_depth
        offsets = [float(s_min - half + i) for i in range(n_layers)]
        bands.append(
            {
                "band_index": band_idx,
                "shifts": list(group),
                "num_layers": int(n_layers),
                "min_offset_vox": offsets[0],
                "max_offset_vox": offsets[-1],
                "offsets_vox": offsets,
            }
        )
        for s in group:
            start = s - s_min
            shift_slices[s] = {
                "band_index": band_idx,
                "start": int(start),
                "stop": int(start + window_depth),
                "center_offset_vox": float(s),
                "is_off_sheet": s in off_sorted,
            }

    return {
        "window_depth": int(window_depth),
        "on_sheet_shifts": on_sorted,
        "off_sheet_shifts": off_sorted,
        "all_shifts": all_shifts,
        "is_single_contiguous_slab": len(bands) == 1,
        "total_layers_sampled": sum(b["num_layers"] for b in bands),
        "bands": bands,
        "shift_slices": shift_slices,
    }


def summarize_depth_point(
    shift_vox: int,
    is_off_sheet: bool,
    *,
    ct_mid: np.ndarray,
    valid_mask: np.ndarray,
    papyrus_mask: np.ndarray,
    face_maps: dict[str, np.ndarray],
    opp_maps: dict[str, np.ndarray],
    air_max_u8: int = 72,
) -> dict[str, Any]:
    """Compute quantitative ink + CT statistics at one depth shift across both faces."""
    mask = np.asarray(papyrus_mask, dtype=bool) & np.asarray(valid_mask, dtype=bool)
    ct = np.asarray(ct_mid, dtype=np.float32)
    if not mask.any():
        return {
            "shift_vox": int(shift_vox),
            "is_off_sheet": bool(is_off_sheet),
            "valid_px": 0,
            "mean_ct": 0.0,
            "p10_ct": 0.0,
            "p90_ct": 0.0,
            "air_frac": 0.0,
            "directional_mean_fwd": 0.0,
            "directional_p95_fwd": 0.0,
            "directional_frac_ge_030_fwd": 0.0,
            "directional_frac_ge_050_fwd": 0.0,
            "directional_mean_opp": 0.0,
            "directional_frac_ge_030_opp": 0.0,
            "geom_mean_fwd": 0.0,
            "geom_mean_opp": 0.0,
            "raw_geom_margin": 0.0,
            "active_raw_face_margin": 0.0,
            "face_margin_mean": 0.0,
            "cross_arch_corr_fwd": 0.0,
            "family_means_fwd": {k: 0.0 for k in sorted(face_maps)},
            "family_means_opp": {k: 0.0 for k in sorted(opp_maps)},
        }

    cons_fwd = hunter.cross_architecture_consensus(face_maps, opposite_maps=opp_maps, valid=mask)
    cons_opp = hunter.cross_architecture_consensus(opp_maps, opposite_maps=face_maps, valid=mask)
    dfwd = cons_fwd["directional"][mask]
    dopp = cons_opp["directional"][mask]
    gfwd = cons_fwd["geom_consensus"][mask]
    gopp = cons_opp["geom_consensus"][mask]
    ct_vals = ct[mask]
    active_fwd = dfwd >= 0.30
    active_raw_margin = float((gfwd[active_fwd] - gopp[active_fwd]).mean()) if active_fwd.any() else 0.0
    raw_geom_margin = float(gfwd.mean() - gopp.mean())

    names = sorted(face_maps)
    corr = hunter._mean_pairwise_corr([face_maps[k] for k in names], mask)
    return {
        "shift_vox": int(shift_vox),
        "is_off_sheet": bool(is_off_sheet),
        "valid_px": int(mask.sum()),
        "mean_ct": round(float(ct_vals.mean()), 3),
        "p10_ct": round(float(np.percentile(ct_vals, 10)), 3),
        "p90_ct": round(float(np.percentile(ct_vals, 90)), 3),
        "air_frac": round(float((ct_vals <= float(air_max_u8)).mean()), 6),
        "directional_mean_fwd": round(float(dfwd.mean()), 6),
        "directional_p95_fwd": round(float(np.percentile(dfwd, 95)), 6),
        "directional_frac_ge_030_fwd": round(float(active_fwd.mean()), 6),
        "directional_frac_ge_050_fwd": round(float((dfwd >= 0.50).mean()), 6),
        "directional_mean_opp": round(float(dopp.mean()), 6),
        "directional_frac_ge_030_opp": round(float((dopp >= 0.30).mean()), 6),
        "geom_mean_fwd": round(float(gfwd.mean()), 6),
        "geom_mean_opp": round(float(gopp.mean()), 6),
        "raw_geom_margin": round(raw_geom_margin, 6),
        "active_raw_face_margin": round(active_raw_margin, 6),
        "face_margin_mean": round(float(dfwd.mean() - dopp.mean()), 6),
        "cross_arch_corr_fwd": round(float(corr), 6),
        "family_means_fwd": {k: round(float(face_maps[k][mask].mean()), 6) for k in names},
        "family_means_opp": {k: round(float(opp_maps[k][mask].mean()), 6) for k in sorted(opp_maps)},
    }


def _compute_curve_fwhm(shifts: list[int], values: list[float], peak_idx: int) -> dict[str, Any]:
    """Linearly interpolated FWHM around ``peak_idx`` on a sorted depth curve."""
    peak_val = float(values[peak_idx])
    if peak_val <= 0.0:
        return {"fwhm_vox": None, "left_half_vox": None, "right_half_vox": None}
    half_val = 0.5 * peak_val

    left_vox: float | None = None
    for i in range(peak_idx, 0, -1):
        v_hi, v_lo = values[i], values[i - 1]
        if v_lo <= half_val <= v_hi and v_hi > v_lo:
            t = (v_hi - half_val) / (v_hi - v_lo)
            left_vox = float(shifts[i] - t * (shifts[i] - shifts[i - 1]))
            break

    right_vox: float | None = None
    for i in range(peak_idx, len(shifts) - 1):
        v_hi, v_lo = values[i], values[i + 1]
        if v_lo <= half_val <= v_hi and v_hi > v_lo:
            t = (v_hi - half_val) / (v_hi - v_lo)
            right_vox = float(shifts[i] + t * (shifts[i + 1] - shifts[i]))
            break

    fwhm = (
        round(float(right_vox - left_vox), 3)
        if (left_vox is not None and right_vox is not None)
        else None
    )
    return {
        "fwhm_vox": fwhm,
        "left_half_vox": round(left_vox, 3) if left_vox is not None else None,
        "right_half_vox": round(right_vox, 3) if right_vox is not None else None,
    }


def analyze_depth_response(
    curve: Sequence[dict[str, Any]],
    *,
    min_on_to_off_ratio: float = 2.0,
    min_face_asymmetry_ratio: float = 1.5,
    min_peak_directional: float = 0.01,
    min_stroke_frac: float = 0.002,
    min_raw_face_margin: float = 0.08,
    min_control_px: int = 1000,
    max_sharp_fwhm_vox: float = 12.0,
    min_air_frac_for_verified_air: float = 0.50,
) -> dict[str, Any]:
    """Analyze dense depth sweep + far off-sheet negative controls for surface localization.

    Enforces four hard scientific guards against false passes:
    1. **Measured control support:** off-sheet shifts with ``valid_px < min_control_px`` are
       excluded from control ratios; missing off-sheet controls NEVER pass.
    2. **Real stroke signal & raw face contrast:** requires ``directional_frac_ge_030_fwd >=
       min_stroke_frac`` AND non-trivial raw forward-vs-reverse contrast on active pixels
       (rejects flat constant fields like ``0.50`` vs ``0.49``).
    3. **Off-sheet collapse:** requires ``>= min_on_to_off_ratio`` collapse on verified CT air
       (or measured off-sheet controls if no shift lands in open air).
    4. **Sharp interior surface peak:** requires ``peak_is_interior`` AND
       ``fwhm_vox <= max_sharp_fwhm_vox`` so flat boundary peaks never pass.
    """
    on_pts = sorted((p for p in curve if not p.get("is_off_sheet")), key=lambda p: int(p["shift_vox"]))
    off_pts = sorted((p for p in curve if p.get("is_off_sheet")), key=lambda p: int(p["shift_vox"]))
    if not on_pts:
        raise ValueError("Depth curve contains no on-sheet points")

    peak_idx = max(range(len(on_pts)), key=lambda i: float(on_pts[i]["directional_mean_fwd"]))
    peak = on_pts[peak_idx]
    peak_shift = int(peak["shift_vox"])
    peak_val = float(peak["directional_mean_fwd"])
    peak_valid_px = int(peak.get("valid_px", 0))
    peak_stroke_frac = float(peak.get("directional_frac_ge_030_fwd", 0.0))
    opp_val = float(peak["directional_mean_opp"])
    face_margin = peak_val - opp_val
    face_ratio = peak_val / max(opp_val, 1e-6)
    raw_face_margin = (
        float(peak["active_raw_face_margin"])
        if "active_raw_face_margin" in peak
        else float(peak.get("geom_mean_fwd", 0.0)) - float(peak.get("geom_mean_opp", 0.0))
    )

    min_px = int(min_control_px)
    measured_off_pts = [p for p in off_pts if int(p.get("valid_px", 0)) >= min_px]
    unmeasured_off_pts = [p for p in off_pts if p not in measured_off_pts]
    if measured_off_pts:
        off_vals = [float(p["directional_mean_fwd"]) for p in measured_off_pts]
        off_mean = float(np.mean(off_vals))
        off_max = float(max(off_vals))
        off_min = float(min(off_vals))
        on_to_off_mean = peak_val / max(off_mean, 1e-6)
        on_to_off_worst = peak_val / max(off_max, 1e-6)
    else:
        off_mean = off_max = off_min = None
        on_to_off_mean = on_to_off_worst = None

    air_thr = float(min_air_frac_for_verified_air)
    verified_air_pts = [p for p in measured_off_pts if float(p.get("air_frac", 0.0)) >= air_thr]
    adjacent_wrap_pts = [p for p in measured_off_pts if p not in verified_air_pts]
    if verified_air_pts:
        off_air_mean = float(np.mean([float(p["directional_mean_fwd"]) for p in verified_air_pts]))
        on_to_off_air = peak_val / max(off_air_mean, 1e-6)
    else:
        off_air_mean = None
        on_to_off_air = None
    effective_on_to_off = on_to_off_air if on_to_off_air is not None else on_to_off_mean

    # Compute FWHM using ONLY measured points (valid_px >= min_px) so unmeasured out-of-bounds
    # on-sheet or off-sheet edges can never fake an interior peak or artificially narrow FWHM.
    all_measured = sorted(
        (p for p in curve if int(p.get("valid_px", 0)) >= min_px),
        key=lambda p: int(p["shift_vox"]),
    )
    all_shifts = [int(p["shift_vox"]) for p in all_measured]
    all_vals = [float(p["directional_mean_fwd"]) for p in all_measured]
    if peak_shift in all_shifts:
        peak_all_idx = all_shifts.index(peak_shift)
        fwhm_info = _compute_curve_fwhm(all_shifts, all_vals, peak_all_idx)
    else:
        fwhm_info = {"fwhm_vox": None, "left_half_vox": None, "right_half_vox": None}
    fwhm_vox = fwhm_info["fwhm_vox"]

    measured_on_pts = [p for p in on_pts if int(p.get("valid_px", 0)) >= min_px]
    peak_is_interior = (
        len(measured_on_pts) >= 3
        and int(measured_on_pts[0]["shift_vox"]) < peak_shift < int(measured_on_pts[-1]["shift_vox"])
    )
    peak_has_support = peak_valid_px >= min_px
    has_measured_off_sheet_control = len(measured_off_pts) > 0
    signal_above_floor = peak_val >= float(min_peak_directional)
    has_stroke_signal = peak_stroke_frac >= float(min_stroke_frac)
    raw_face_contrast_ok = raw_face_margin >= float(min_raw_face_margin)
    collapses_off_sheet_raw = (
        has_measured_off_sheet_control
        and on_to_off_mean is not None
        and on_to_off_mean >= float(min_on_to_off_ratio)
    )
    collapses_off_sheet_air = (
        (on_to_off_air >= float(min_on_to_off_ratio)) if on_to_off_air is not None else None
    )
    collapses_off_sheet = (
        bool(collapses_off_sheet_air)
        if collapses_off_sheet_air is not None
        else bool(collapses_off_sheet_raw)
    )
    face_asymmetric = (
        face_margin > 0.0
        and face_ratio >= float(min_face_asymmetry_ratio)
        and raw_face_contrast_ok
    )
    sharp_surface_peak = (
        peak_is_interior and fwhm_vox is not None and fwhm_vox <= float(max_sharp_fwhm_vox)
    )
    depth_passed = bool(
        peak_has_support
        and signal_above_floor
        and has_stroke_signal
        and raw_face_contrast_ok
        and has_measured_off_sheet_control
        and collapses_off_sheet
        and face_asymmetric
        and sharp_surface_peak
    )

    return {
        "peak_shift_vox": peak_shift,
        "peak_valid_px": peak_valid_px,
        "peak_directional_mean": round(peak_val, 6),
        "peak_directional_frac_ge_030": round(peak_stroke_frac, 6),
        "peak_geom_mean": round(float(peak["geom_mean_fwd"]), 6),
        "peak_raw_face_margin": round(raw_face_margin, 6),
        "opposite_face_at_peak": round(opp_val, 6),
        "face_margin_at_peak": round(face_margin, 6),
        "face_asymmetry_ratio": round(face_ratio, 3),
        "min_control_px": min_px,
        "measured_off_sheet_shifts": [int(p["shift_vox"]) for p in measured_off_pts],
        "unmeasured_off_sheet_shifts": [int(p["shift_vox"]) for p in unmeasured_off_pts],
        "off_sheet_mean_directional": round(off_mean, 6) if off_mean is not None else None,
        "off_sheet_max_directional": round(off_max, 6) if off_max is not None else None,
        "off_sheet_min_directional": round(off_min, 6) if off_min is not None else None,
        "off_sheet_air_mean_directional": round(off_air_mean, 6) if off_air_mean is not None else None,
        "verified_air_off_sheet_shifts": [int(p["shift_vox"]) for p in verified_air_pts],
        "adjacent_wrap_off_sheet_shifts": [int(p["shift_vox"]) for p in adjacent_wrap_pts],
        "on_to_off_sheet_ratio": round(on_to_off_mean, 3) if on_to_off_mean is not None else None,
        "on_to_off_sheet_air_ratio": round(on_to_off_air, 3) if on_to_off_air is not None else None,
        "effective_on_to_off_sheet_ratio": (
            round(effective_on_to_off, 3) if effective_on_to_off is not None else None
        ),
        "on_to_off_sheet_worst_ratio": round(on_to_off_worst, 3) if on_to_off_worst is not None else None,
        **fwhm_info,
        "peak_is_interior": bool(peak_is_interior),
        "checks": {
            "peak_has_support": bool(peak_has_support),
            "signal_above_floor": bool(signal_above_floor),
            "has_stroke_signal": bool(has_stroke_signal),
            "raw_face_contrast_ok": bool(raw_face_contrast_ok),
            "has_measured_off_sheet_control": bool(has_measured_off_sheet_control),
            "collapses_off_sheet": bool(collapses_off_sheet),
            "collapses_off_sheet_raw": bool(collapses_off_sheet_raw),
            "collapses_off_sheet_air": collapses_off_sheet_air,
            "face_asymmetric": bool(face_asymmetric),
            "sharp_surface_peak": bool(sharp_surface_peak),
        },
        "depth_control_passed": depth_passed,
    }


def save_depth_curve_plot(
    out_path: Path,
    curve: Sequence[dict[str, Any]],
    analysis: dict[str, Any],
    *,
    width: int = 960,
    height: int = 440,
) -> Path:
    """Render a clean pure-Pillow plot of the depth-response curve + opposite face + CT profile."""
    pts = sorted(curve, key=lambda p: int(p["shift_vox"]))
    img = Image.new("RGB", (width, height), (18, 20, 26))
    draw = ImageDraw.Draw(img)

    pad_l, pad_r, pad_t, pad_b = 70, 30, 52, 58
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(90, 96, 112), width=1)

    shifts = [int(p["shift_vox"]) for p in pts]
    s_min, s_max = min(shifts), max(shifts)
    s_span = max(s_max - s_min, 1)
    max_y = max(
        0.05,
        max(float(p["directional_mean_fwd"]) for p in pts),
        max(float(p["directional_mean_opp"]) for p in pts),
    ) * 1.15

    def to_xy(shift_val: float, y_val: float, y_scale: float = max_y) -> tuple[int, int]:
        x = pad_l + round((shift_val - s_min) / s_span * pw)
        y = pad_t + ph - round(min(max(y_val / max(y_scale, 1e-6), 0.0), 1.0) * ph)
        return int(x), int(y)

    # Vertical reference guides: dz=0 (cyan) and peak_shift (yellow)
    if s_min <= 0 <= s_max:
        x0, _ = to_xy(0.0, 0.0)
        draw.line([(x0, pad_t), (x0, pad_t + ph)], fill=(60, 175, 210), width=1)
    peak_shift = analysis.get("peak_shift_vox")
    if peak_shift is not None and s_min <= peak_shift <= s_max:
        xp, _ = to_xy(float(peak_shift), 0.0)
        draw.line([(xp, pad_t), (xp, pad_t + ph)], fill=(240, 210, 60), width=2)

    # Draw subtle CT intensity curve (scaled 0..255)
    ct_pts = [to_xy(float(p["shift_vox"]), float(p["mean_ct"]), 255.0) for p in pts]
    if len(ct_pts) >= 2:
        draw.line(ct_pts, fill=(85, 115, 145), width=2)

    # Opposite face curve (coral/red) and requested face curve (bright green)
    opp_pts = [to_xy(float(p["shift_vox"]), float(p["directional_mean_opp"])) for p in pts]
    fwd_pts = [to_xy(float(p["shift_vox"]), float(p["directional_mean_fwd"])) for p in pts]
    if len(opp_pts) >= 2:
        draw.line(opp_pts, fill=(235, 95, 85), width=2)
    if len(fwd_pts) >= 2:
        draw.line(fwd_pts, fill=(75, 235, 125), width=3)

    for p, (xf, yf), (xo, yo) in zip(pts, fwd_pts, opp_pts):
        r = 5 if p.get("is_off_sheet") else 4
        col_f = (220, 90, 230) if p.get("is_off_sheet") else (75, 235, 125)
        draw.ellipse([xf - r, yf - r, xf + r, yf + r], fill=col_f)
        draw.ellipse([xo - 3, yo - 3, xo + 3, yo + 3], fill=(235, 95, 85))
        draw.text((xf - 10, pad_t + ph + 8), f"{int(p['shift_vox']):+d}", fill=(190, 196, 210))

    # Y-axis ticks & header summary
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yt = pad_t + ph - round(frac * ph)
        draw.line([(pad_l - 5, yt), (pad_l, yt)], fill=(140, 145, 160), width=1)
        draw.text((8, yt - 6), f"{frac * max_y:.3f}", fill=(180, 186, 200))

    ratio = analysis.get("on_to_off_sheet_ratio")
    air_ratio = analysis.get("on_to_off_sheet_air_ratio")
    fwhm = analysis.get("fwhm_vox")
    ratio_str = f"{ratio:.2f}x" if ratio is not None else "NA"
    if air_ratio is not None and (ratio is None or abs(air_ratio - ratio) > 0.05):
        ratio_str += f" (air={air_ratio:.2f}x)"
    header = (
        f"Depth Autofocus | peak={peak_shift:+d} vox (dir={analysis['peak_directional_mean']:.4f}) | "
        f"face={analysis['face_asymmetry_ratio']:.2f}x | on/off={ratio_str} | "
        f"FWHM={f'{fwhm:.1f}' if fwhm is not None else 'NA'} vox | pass={analysis['depth_control_passed']}"
    )
    draw.text((16, 12), header, fill=(235, 240, 248))
    draw.text(
        (16, 30),
        "Green=requested face | Red=reversed face | Purple dot=off-sheet control | Blue=mean CT | Yellow=peak | Cyan=dz=0",
        fill=(165, 174, 192),
    )
    draw.text((pad_l + pw // 2 - 60, height - 22), "Depth shift along normal (voxels)", fill=(200, 206, 218))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


# ------------------------------------------------------------------------------------------
# Orthogonal CT cross-section proof (U-depth & V-depth through top ink peaks)
# ------------------------------------------------------------------------------------------


def find_peak_ink_locations(
    consensus_hw: np.ndarray,
    valid_mask: np.ndarray,
    *,
    num_peaks: int = 3,
    min_separation_px: int = 128,
    smoothing_sigma: float = 8.0,
) -> list[dict[str, Any]]:
    """Locate up to ``num_peaks`` well-separated smoothed ink consensus peaks."""
    arr = np.clip(np.asarray(consensus_hw, dtype=np.float32), 0.0, 1.0)
    mask = np.asarray(valid_mask, dtype=bool)
    if arr.ndim != 2 or arr.shape != mask.shape:
        raise ValueError("consensus_hw and valid_mask must be matching 2D arrays")
    h, w = arr.shape
    if not mask.any():
        return [{"row": h // 2, "col": w // 2, "smoothed_signal": 0.0}]

    masked = np.where(mask, arr, 0.0)
    smooth = ndimage.gaussian_filter(masked, sigma=float(smoothing_sigma)) if smoothing_sigma > 0 else masked
    work = np.where(mask, smooth, -1.0)
    peaks: list[dict[str, Any]] = []
    rad = max(1, int(min_separation_px))

    for _ in range(max(1, int(num_peaks))):
        flat = int(np.argmax(work))
        val = float(work.ravel()[flat])
        if val < 0.0:
            break
        r, c = np.unravel_index(flat, work.shape)
        r, c = int(r), int(c)
        peaks.append({"row": r, "col": c, "smoothed_signal": round(val, 6)})
        r0, r1 = max(0, r - rad), min(h, r + rad + 1)
        c0, c1 = max(0, c - rad), min(w, c + rad + 1)
        yy, xx = np.ogrid[r0:r1, c0:c1]
        disk = (yy - r) ** 2 + (xx - c) ** 2 <= rad**2
        work[r0:r1, c0:c1][disk] = -1.0
        if val == 0.0:
            break
    return peaks or [{"row": h // 2, "col": w // 2, "smoothed_signal": 0.0}]


def extract_orthogonal_cross_sections(
    stack_zyx: np.ndarray,
    offsets_vox: Sequence[float],
    *,
    peak_row: int,
    peak_col: int,
    consensus_hw: np.ndarray | None = None,
    papyrus_mask: np.ndarray | None = None,
    air_max_u8: int = 72,
) -> dict[str, Any]:
    """Extract U-depth (row cut) and V-depth (col cut) CT cross-sections + local CT depth profiles."""
    vol = np.asarray(stack_zyx, dtype=np.uint8)
    offsets = np.asarray(list(offsets_vox), dtype=np.float64)
    if vol.ndim != 3 or vol.shape[0] != offsets.size:
        raise ValueError(f"stack_zyx {vol.shape} must have depth matching len(offsets_vox)={offsets.size}")
    d, h, w = vol.shape
    r = int(np.clip(peak_row, 0, h - 1))
    c = int(np.clip(peak_col, 0, w - 1))

    u_section = np.ascontiguousarray(vol[:, r, :])  # [D, W]
    v_section = np.ascontiguousarray(vol[:, :, c])  # [D, H]

    if consensus_hw is not None:
        cons = np.clip(np.asarray(consensus_hw, dtype=np.float32), 0.0, 1.0)
        u_ink = cons[r, :].copy()
        v_ink = cons[:, c].copy()
    else:
        u_ink = np.zeros(w, dtype=np.float32)
        v_ink = np.zeros(h, dtype=np.float32)

    # Local 17x17 CT profile around the peak and ROI-wide mean CT profile
    pr0, pr1 = max(0, r - 8), min(h, r + 9)
    pc0, pc1 = max(0, c - 8), min(w, c + 9)
    local_prof = vol[:, pr0:pr1, pc0:pc1].mean(axis=(1, 2), dtype=np.float64)
    if papyrus_mask is not None and np.asarray(papyrus_mask, dtype=bool).any():
        pm = np.asarray(papyrus_mask, dtype=bool)
        roi_prof = np.array([vol[z][pm].mean(dtype=np.float64) for z in range(d)], dtype=np.float64)
    else:
        roi_prof = vol.mean(axis=(1, 2), dtype=np.float64)

    near_center = np.abs(offsets) <= 8.0
    if near_center.any():
        near_idx = np.where(near_center)[0]
        ridge_idx = int(near_idx[int(np.argmax(roi_prof[near_idx]))])
    else:
        ridge_idx = int(np.argmax(roi_prof))

    return {
        "peak_row": r,
        "peak_col": c,
        "offsets_vox": [float(v) for v in offsets],
        "u_section": u_section,
        "v_section": v_section,
        "u_ink_profile": u_ink,
        "v_ink_profile": v_ink,
        "local_ct_profile": [round(float(v), 3) for v in local_prof],
        "roi_ct_profile": [round(float(v), 3) for v in roi_prof],
        "sheet_ridge_vox": float(offsets[ridge_idx]),
        "sheet_ridge_ct": round(float(roi_prof[ridge_idx]), 3),
        "air_gap_offsets_vox": [float(offsets[i]) for i in range(d) if roi_prof[i] <= float(air_max_u8)],
    }


def _offset_to_row(offset_vox: float, offsets: np.ndarray, out_h: int) -> int | None:
    if offsets.size < 2:
        return None
    lo, hi = float(offsets[0]), float(offsets[-1])
    if offset_vox < lo or offset_vox > hi:
        return None
    frac = (offset_vox - lo) / max(hi - lo, 1e-6)
    return int(np.clip(round(frac * (out_h - 1)), 0, out_h - 1))


def save_cross_section_proof(
    out_path: Path,
    section_data: dict[str, Any],
    *,
    peak_shift_vox: float = 0.0,
    off_sheet_shifts: Sequence[int] = DEFAULT_OFF_SHEET_SHIFTS,
    target_width: int = 1024,
    depth_scale: int = 4,
) -> Path:
    """Render stacked U-depth and V-depth CT cross-sections with centerline, peak, and ink strip."""
    offsets = np.asarray(section_data["offsets_vox"], dtype=np.float64)
    d = offsets.size
    out_h = max(64, d * max(1, int(depth_scale)))
    out_w = max(128, int(target_width))
    bar_h = 26
    header_h = 24

    def _render_one(
        sec: np.ndarray, ink_1d: np.ndarray, intersect_idx: int, axis_len: int, title: str
    ) -> np.ndarray:
        nz = sec[sec > 0]
        lo, hi = np.percentile(nz, (2, 98)) if nz.size else (0.0, 255.0)
        norm = np.clip((sec.astype(np.float32) - lo) / max(float(hi - lo), 1.0), 0.0, 1.0)
        u8 = np.rint(norm * 255.0).astype(np.uint8)
        resized = np.asarray(
            Image.fromarray(u8).resize((out_w, out_h), Image.Resampling.BILINEAR)
        )
        rgb = np.stack([resized, resized, resized], axis=-1)

        # Draw horizontal depth markers: off-sheet (magenta dashed), dz=0 (cyan), peak_shift (yellow)
        for off in off_sheet_shifts:
            y = _offset_to_row(float(off), offsets, out_h)
            if y is not None:
                for x in range(0, out_w, 10):
                    rgb[y, x : min(out_w, x + 5)] = (225, 70, 225)
        y0 = _offset_to_row(0.0, offsets, out_h)
        if y0 is not None:
            rgb[y0, :] = (40, 215, 245)
        yp = _offset_to_row(float(peak_shift_vox), offsets, out_h)
        if yp is not None:
            rgb[yp, :] = (250, 220, 45)

        # Vertical tick marking the orthogonal intersection coordinate
        x_int = int(np.clip(round(intersect_idx / max(axis_len - 1, 1) * (out_w - 1)), 0, out_w - 1))
        rgb[::4, x_int] = (245, 75, 75)

        # Bottom 1D consensus ink bar aligned horizontally pixel-for-pixel
        ink_row = np.asarray(
            Image.fromarray(np.rint(np.clip(ink_1d, 0.0, 1.0) * 255.0).astype(np.uint8)[None, :]).resize(
                (out_w, bar_h), Image.Resampling.BILINEAR
            )
        )
        bar_rgb = np.zeros((bar_h, out_w, 3), dtype=np.uint8)
        bar_rgb[:, :, 1] = ink_row
        bar_rgb[:, :, 0] = (ink_row // 4).astype(np.uint8)
        bar_rgb[:, x_int] = (245, 75, 75)

        hdr = Image.new("RGB", (out_w, header_h), (20, 22, 28))
        ImageDraw.Draw(hdr).text((8, 5), title, fill=(230, 236, 245))
        return np.concatenate([np.asarray(hdr), rgb, bar_rgb], axis=0)

    r_pk, c_pk = int(section_data["peak_row"]), int(section_data["peak_col"])
    u_sec = section_data["u_section"]
    v_sec = section_data["v_section"]
    top = _render_one(
        u_sec,
        section_data["u_ink_profile"],
        c_pk,
        u_sec.shape[1],
        (
            f"U-depth cross-section (row={r_pk}, cross col={c_pk}) | "
            f"Cyan=mesh dz=0 | Yellow=peak dz={peak_shift_vox:+.1f} | Magenta=off-sheet | Green bar=ink"
        ),
    )
    bot = _render_one(
        v_sec,
        section_data["v_ink_profile"],
        r_pk,
        v_sec.shape[1],
        (
            f"V-depth cross-section (col={c_pk}, cross row={r_pk}) | "
            f"ridge={section_data['sheet_ridge_vox']:+.1f} vox (CT={section_data['sheet_ridge_ct']:.1f})"
        ),
    )
    sep = np.full((8, out_w, 3), 36, dtype=np.uint8)
    canvas = np.concatenate([top, sep, bot], axis=0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)
    return out_path


# ------------------------------------------------------------------------------------------
# 5-model multi-family summary & inspection contact sheet
# ------------------------------------------------------------------------------------------


def compute_multimodel_summary(
    fwd_models: dict[str, np.ndarray],
    opp_models: dict[str, np.ndarray],
    off_models: dict[str, np.ndarray] | None,
    papyrus_mask: np.ndarray,
    *,
    pixel_size_um: float,
) -> dict[str, Any]:
    """Compute per-model metrics, 3-family aggregates, consensus stats, and pairwise correlations."""
    mask = np.asarray(papyrus_mask, dtype=bool)
    names = sorted(fwd_models)
    if not names:
        raise ValueError("fwd_models must not be empty")

    # Build family-level maps (matching hunter conventions, calibrating Hecate via sqrt(p))
    unet_keys = [k for k in UNET_VERIFICATION_MODELS if k in fwd_models]
    fam_fwd: dict[str, np.ndarray] = {}
    fam_opp: dict[str, np.ndarray] = {}
    fam_off: dict[str, np.ndarray] = {}
    if unet_keys:
        fam_fwd["unet"] = np.mean([fwd_models[k] for k in unet_keys], axis=0, dtype=np.float32)
        fam_opp["unet"] = np.mean([opp_models[k] for k in unet_keys], axis=0, dtype=np.float32)
        if off_models is not None and all(k in off_models for k in unet_keys):
            fam_off["unet"] = np.mean([off_models[k] for k in unet_keys], axis=0, dtype=np.float32)
    if "hecate_9_6um" in fwd_models:
        fam_fwd["hecate"] = hunter.calibrate_hecate(fwd_models["hecate_9_6um"])
        fam_opp["hecate"] = hunter.calibrate_hecate(opp_models["hecate_9_6um"])
        if off_models is not None and "hecate_9_6um" in off_models:
            fam_off["hecate"] = hunter.calibrate_hecate(off_models["hecate_9_6um"])
    if "ink_8um_v8in" in fwd_models:
        fam_fwd["v8in"] = np.asarray(fwd_models["ink_8um_v8in"], dtype=np.float32)
        fam_opp["v8in"] = np.asarray(opp_models["ink_8um_v8in"], dtype=np.float32)
        if off_models is not None and "ink_8um_v8in" in off_models:
            fam_off["v8in"] = np.asarray(off_models["ink_8um_v8in"], dtype=np.float32)
    if "studio_softloss_20261023" in fwd_models:
        fam_fwd["studio"] = np.asarray(fwd_models["studio_softloss_20261023"], dtype=np.float32)
        fam_opp["studio"] = np.asarray(opp_models["studio_softloss_20261023"], dtype=np.float32)
        if off_models is not None and "studio_softloss_20261023" in off_models:
            fam_off["studio"] = np.asarray(off_models["studio_softloss_20261023"], dtype=np.float32)

    cons_fwd = hunter.cross_architecture_consensus(fam_fwd, opposite_maps=fam_opp, valid=mask)
    cons_opp = hunter.cross_architecture_consensus(fam_opp, opposite_maps=fam_fwd, valid=mask)
    cons_off = (
        hunter.cross_architecture_consensus(fam_off, opposite_maps=None, valid=mask)
        if fam_off
        else None
    )

    def _stats(arr: np.ndarray) -> dict[str, float]:
        if not mask.any():
            return {"mean": 0.0, "p95": 0.0, "frac_ge_030": 0.0, "frac_ge_050": 0.0}
        v = np.asarray(arr, dtype=np.float32)[mask]
        return {
            "mean": round(float(v.mean()), 6),
            "p95": round(float(np.percentile(v, 95)), 6),
            "frac_ge_030": round(float((v >= 0.30).mean()), 6),
            "frac_ge_050": round(float((v >= 0.50).mean()), 6),
        }

    per_model: dict[str, Any] = {}
    for k in names:
        rec: dict[str, Any] = {
            "forward": _stats(fwd_models[k]),
            "opposite": _stats(opp_models[k]),
        }
        if off_models is not None and k in off_models:
            rec["off_sheet"] = _stats(off_models[k])
        per_model[k] = rec

    # Full NxN pairwise Pearson correlation on masked pixels
    corr_matrix: dict[str, dict[str, float]] = {}
    if int(mask.sum()) >= 64:
        vecs = {k: np.asarray(fwd_models[k], dtype=np.float64)[mask] for k in names}
        centered = {k: v - v.mean() for k, v in vecs.items()}
        norms = {k: float(np.linalg.norm(v)) for k, v in centered.items()}
        for k1 in names:
            corr_matrix[k1] = {}
            for k2 in names:
                if k1 == k2:
                    corr_matrix[k1][k2] = 1.0
                elif norms[k1] < 1e-8 or norms[k2] < 1e-8:
                    corr_matrix[k1][k2] = 0.0
                else:
                    corr_matrix[k1][k2] = round(
                        float(np.dot(centered[k1], centered[k2]) / (norms[k1] * norms[k2])), 4
                    )
    else:
        corr_matrix = {k1: {k2: (1.0 if k1 == k2 else 0.0) for k2 in names} for k1 in names}

    # Stroke coherence on directional consensus >= 0.28
    ink_bin = mask & (cons_fwd["directional"] >= 0.28)
    coherence, n_comp = hunter._stroke_coherence_score(ink_bin, pixel_size_um)

    return {
        "models": per_model,
        "families_present": sorted(fam_fwd),
        "pairwise_corr_forward": corr_matrix,
        "consensus": {
            "directional_forward": _stats(cons_fwd["directional"]),
            "geom_forward": _stats(cons_fwd["geom_consensus"]),
            "directional_opposite": _stats(cons_opp["directional"]),
            "geom_off_sheet": _stats(cons_off["geom_consensus"]) if cons_off is not None else None,
            "stroke_coherence": round(float(coherence), 6),
            "stroke_components": int(n_comp),
            "ink_area_frac_at_028": round(float(ink_bin.sum() / max(int(mask.sum()), 1)), 6),
        },
        "arrays": {
            "family_fwd": fam_fwd,
            "family_opp": fam_opp,
            "family_off": fam_off,
            "consensus_fwd": cons_fwd,
            "consensus_opp": cons_opp,
            "consensus_off": cons_off,
        },
    }


def save_multimodel_contact_sheet(
    out_path: Path,
    *,
    ct_mid: np.ndarray,
    valid: np.ndarray,
    fwd_models: dict[str, np.ndarray],
    consensus_fwd: np.ndarray,
    consensus_opp: np.ndarray,
    consensus_off: np.ndarray | None = None,
    pixel_size_um: float | None = None,
    panel_px: int = 512,
) -> Path:
    """Save a labeled inspection grid showing CT (with 1 cm scale bar), every model, and controls."""
    ct_panel = hunter._to_u8_panel(ct_mid, valid, panel_px, is_ct=True).copy()
    if pixel_size_um is not None and pixel_size_um > 0:
        native_w = max(1, int(ct_mid.shape[1]))
        bar_px = round((10000.0 / float(pixel_size_um)) * (panel_px / float(native_w)))
        bar_px = max(8, min(panel_px - 24, bar_px))
        y_bar = panel_px - 18
        ct_panel[y_bar - 2 : y_bar + 4, 12 : 12 + bar_px] = (0, 0, 0)
        ct_panel[y_bar : y_bar + 2, 12 : 12 + bar_px] = (255, 255, 255)
    ct_title = (
        f"CT mid (1 cm bar, {pixel_size_um:.3f} um/px)"
        if pixel_size_um is not None
        else "CT mid"
    )
    tiles: list[tuple[str, np.ndarray]] = [(ct_title, ct_panel)]
    for name in ALL_VERIFICATION_MODELS:
        if name in fwd_models:
            arr = hunter.calibrate_hecate(fwd_models[name]) if name == "hecate_9_6um" else fwd_models[name]
            label = f"{name} (cal)" if name == "hecate_9_6um" else name
            tiles.append((label, hunter._to_u8_panel(arr, valid, panel_px)))
    tiles.append(("Multi-Fam Dir Consensus", hunter._to_u8_panel(consensus_fwd, valid, panel_px)))
    tiles.append(("Reversed Face", hunter._to_u8_panel(consensus_opp, valid, panel_px)))
    if consensus_off is not None:
        tiles.append(("Off-Sheet Decoy", hunter._to_u8_panel(consensus_off, valid, panel_px)))

    hdr_h = 24
    rendered: list[np.ndarray] = []
    for title, panel in tiles:
        hdr = Image.new("RGB", (panel_px, hdr_h), (20, 22, 28))
        ImageDraw.Draw(hdr).text((8, 5), title, fill=(232, 238, 246))
        rendered.append(np.concatenate([np.asarray(hdr), panel], axis=0))

    cols = 3
    rows = math.ceil(len(rendered) / cols)
    blank = np.full_like(rendered[0], 18)
    while len(rendered) < rows * cols:
        rendered.append(blank)
    grid_rows = [
        np.concatenate(rendered[r * cols : (r + 1) * cols], axis=1) for r in range(rows)
    ]
    grid = np.concatenate(grid_rows, axis=0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_path)
    return out_path


# ------------------------------------------------------------------------------------------
# Blinded Review Pack (INVARIANTS.md 5c: zero leakage, identical masks, sealed key)
# ------------------------------------------------------------------------------------------


def _resize_prob_and_mask(
    prob: np.ndarray, shown: np.ndarray, panel_px: int
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(prob, dtype=np.float32)
    m = np.asarray(shown, dtype=bool)
    if p.shape != m.shape:
        raise ValueError(f"prob shape {p.shape} != shown shape {m.shape}")
    if p.shape == (panel_px, panel_px):
        return p, m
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
    return np.clip(p_rs, 0.0, 1.0), m_rs


def _png_bytes_gray(img_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def build_blinded_review_pack(
    out_dir: Path,
    *,
    panels: Sequence[dict[str, Any]],
    shown_mask: np.ndarray,
    pixel_size_um: float,
    panel_px: int = 1024,
    low: float = 0.0,
    high: float = 1.0,
    background_gray: int = 64,
    seed: int | None = None,
    write_zip: bool = True,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export anonymized, shuffled blinded panels + separate sealed ``blind_key.json``.

    Every panel shares the exact same ``shown_mask``, pixel dimensions, and linear display
    mapping ``[low, high] -> [0, 255]`` with masked pixels filled to ``background_gray``.
    No condition, scroll, face, depth, or model metadata ever enters ``blinded_review/`` or
    ``blinded_review.zip``.
    """
    if not panels:
        raise ValueError("panels must contain at least one panel")
    out_dir = Path(out_dir)
    review_dir = out_dir / "blinded_review"
    panels_dir = review_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed) if seed is not None else None
    used_ids: set[str] = set()

    def _next_id() -> str:
        while True:
            pid = (
                rng.bytes(8).hex()
                if rng is not None
                else secrets.token_hex(8)
            )
            if pid not in used_ids:
                used_ids.add(pid)
                return pid

    rendered_records: list[tuple[str, bytes, dict[str, Any]]] = []
    # Pre-resize the shared display mask once so even external panels (with different native
    # dimensions) receive the EXACT same pixel footprint & mask silhouette after resizing!
    shared_mask_u8 = (
        np.asarray(
            Image.fromarray(np.asarray(shown_mask, dtype=bool).astype(np.uint8) * 255, mode="L").resize(
                (panel_px, panel_px), Image.Resampling.NEAREST
            )
        )
        > 0
    )
    for spec in panels:
        pid = _next_id()
        prob = np.asarray(spec["prob_map"], dtype=np.float32)
        if prob.shape == (panel_px, panel_px):
            prob_rs = np.clip(prob, 0.0, 1.0)
        else:
            prob_rs = np.clip(
                np.asarray(
                    Image.fromarray(prob, mode="F").resize(
                        (panel_px, panel_px), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                ),
                0.0,
                1.0,
            )
        if spec.get("shown_mask") is not None:
            _, mask_rs = _resize_prob_and_mask(prob, spec["shown_mask"], panel_px)
            mask_rs = mask_rs & shared_mask_u8
        else:
            mask_rs = shared_mask_u8
        gray = blind_review.render_panel(
            prob_rs, mask_rs, low=low, high=high, background=background_gray
        )
        png_bytes = _png_bytes_gray(gray)
        key_entry = {
            "panel_id": pid,
            "file": f"panels/{pid}.png",
            "sha256": hashlib.sha256(png_bytes).hexdigest(),
            "condition": str(spec["condition"]),
            "model_or_ensemble": str(spec.get("model_or_ensemble", "unknown")),
            "extra": dict(spec.get("extra") or {}),
        }
        rendered_records.append((pid, png_bytes, key_entry))

    # Order strictly by random opaque panel_id (no trace of original input order!)
    rendered_records.sort(key=lambda item: item[0])

    manifest_panels: list[dict[str, str]] = []
    zip_files: dict[str, bytes] = {}
    key_entries: list[dict[str, Any]] = []
    for pid, png_bytes, key_entry in rendered_records:
        rel = f"panels/{pid}.png"
        (panels_dir / f"{pid}.png").write_bytes(png_bytes)
        zip_files[rel] = png_bytes
        manifest_panels.append({"panel_id": pid, "file": rel, "sha256": key_entry["sha256"]})
        key_entries.append(key_entry)

    manifest = {
        "format": BLIND_PACK_FORMAT,
        "version": BLIND_PACK_VERSION,
        "panel_size_px": [int(panel_px), int(panel_px)],
        "pixel_size_um": float(pixel_size_um),
        "display": {"low": float(low), "high": float(high), "background_gray": int(background_gray)},
        "panel_count": len(manifest_panels),
        "scores": [0, 1, 2, 3],
        "panels": manifest_panels,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    readme_bytes = BLIND_PACK_INSTRUCTIONS.encode("utf-8")
    (review_dir / "manifest.json").write_bytes(manifest_bytes)
    (review_dir / "README.txt").write_bytes(readme_bytes)
    zip_files["manifest.json"] = manifest_bytes
    zip_files["README.txt"] = readme_bytes

    bundle_zip_path: Path | None = None
    bundle_sha256: str | None = None
    if write_zip:
        bundle_zip_path = out_dir / "blinded_review.zip"
        with zipfile.ZipFile(bundle_zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for name in sorted(zip_files):
                zf.writestr(zipfile.ZipInfo(name, date_time=_ZIP_TIME), zip_files[name])
        bundle_sha256 = sha256_file(bundle_zip_path)

    key_payload = {
        "note": "SEALED BLIND KEY. Do NOT share with blind reviewers until all verdicts are committed.",
        "format": BLIND_PACK_FORMAT,
        "version": BLIND_PACK_VERSION,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "bundle_sha256": bundle_sha256,
        "panel_count": len(key_entries),
        "metadata": dict(metadata or {}),
        "panels": key_entries,
    }
    key_path = out_dir / "blind_key.json"
    key_path.write_text(json.dumps(key_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    commitment = {
        "format": BLIND_PACK_FORMAT,
        "version": BLIND_PACK_VERSION,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "bundle_sha256": bundle_sha256,
        "key_sha256": sha256_file(key_path),
        "panel_count": len(key_entries),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    commitment_path = out_dir / "blind_commitment.json"
    commitment_path.write_text(json.dumps(commitment, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "review_dir": str(review_dir),
        "bundle_zip": str(bundle_zip_path) if bundle_zip_path else None,
        "key_path": str(key_path),
        "commitment_path": str(commitment_path),
        "panel_count": len(key_entries),
        "manifest_sha256": commitment["manifest_sha256"],
        "bundle_sha256": bundle_sha256,
        "key_sha256": commitment["key_sha256"],
    }


def verify_blinded_review_pack(
    bundle_zip: Path,
    *,
    key_path: Path | None = None,
    commitment_path: Path | None = None,
) -> dict[str, Any]:
    """Verify a Step 3B blinded review ZIP has zero key leakage and intact SHA-256 hashes."""
    bundle_zip = Path(bundle_zip)
    raw_zip = bundle_zip.read_bytes()
    bundle_sha = hashlib.sha256(raw_zip).hexdigest()
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Blinded review zip contains duplicate filenames")
        if "manifest.json" not in names or "README.txt" not in names:
            raise ValueError("Blinded review zip must contain manifest.json and README.txt")
        if any("key" in n.lower() for n in names):
            raise ValueError(f"Key-like file leaked into blinded zip: {names}")
        manifest_bytes = zf.read("manifest.json")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if manifest.get("format") != BLIND_PACK_FORMAT or manifest.get("version") != BLIND_PACK_VERSION:
            raise ValueError("Unsupported blinded review pack format or version")
        entries = manifest.get("panels") or []
        expected_files = {"manifest.json", "README.txt"} | {e["file"] for e in entries}
        if set(names) != expected_files:
            raise ValueError(f"Unexpected files in blinded zip: {sorted(set(names) ^ expected_files)}")
        forbidden = (
            "pherc",
            "off_sheet",
            "reversed",
            "decoy",
            "real_peak",
            "positive",
            "blank_paper",
            "known_writing",
            "argus",
            "hecate",
            "v8in",
            "studio",
        )
        manifest_lower = manifest_bytes.decode("utf-8").lower()
        for word in forbidden:
            if word in manifest_lower:
                raise ValueError(f"Forbidden leakage token {word!r} found in blinded manifest")
        shapes: set[tuple[int, int]] = set()
        for e in entries:
            data = zf.read(e["file"])
            if hashlib.sha256(data).hexdigest() != e["sha256"]:
                raise ValueError(f"SHA-256 mismatch on panel {e['panel_id']}")
            with Image.open(io.BytesIO(data)) as im:
                if im.mode != "L":
                    raise ValueError(f"Panel {e['panel_id']} must be grayscale mode 'L', got {im.mode!r}")
                shapes.add(im.size)
        if len(shapes) != 1:
            raise ValueError(f"Blinded panels do not share identical dimensions: {shapes}")

    if key_path is not None:
        key = json.loads(Path(key_path).read_text(encoding="utf-8"))
        if key.get("bundle_sha256") != bundle_sha:
            raise ValueError("blind_key.json bundle_sha256 does not match blinded_review.zip")
        key_ids = sorted(e["panel_id"] for e in key.get("panels") or [])
        man_ids = sorted(e["panel_id"] for e in entries)
        if key_ids != man_ids:
            raise ValueError("blind_key.json panel_ids do not match blinded manifest")
    if commitment_path is not None:
        comm = json.loads(Path(commitment_path).read_text(encoding="utf-8"))
        if comm.get("bundle_sha256") != bundle_sha:
            raise ValueError("blind_commitment.json bundle_sha256 mismatch")
        if key_path is not None and comm.get("key_sha256") != sha256_file(Path(key_path)):
            raise ValueError("blind_commitment.json key_sha256 mismatch")

    return {
        "ok": True,
        "bundle_sha256": bundle_sha,
        "panel_count": len(entries),
        "panel_size": list(next(iter(shapes))),
    }
