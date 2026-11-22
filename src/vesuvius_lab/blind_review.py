"""Blinded review bundles and strict 1-to-1 verdict validation (NumPy, Pillow, standard library).

The bundle a blind reader receives is one zip holding equally sized, equally scaled, equally
mapped grayscale panels under random ids, a manifest of those ids, and the scoring instructions.
What each panel is lives in a separate key file that never enters the bundle. A commitment file
records the SHA-256 of both, so the key can be shown later to be the one written with the bundle.

A reader's verdict is accepted only if it scores every panel id of the manifest exactly once in
the fixed schema; only then is the key opened (:func:`unseal_and_score`).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import secrets
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .benchmark import canonical_sha256, load_json_strict
from .storage import sha256_file

BUNDLE_FORMAT = "vesuvius-lab blinded review bundle"
BUNDLE_VERSION = 1
PANEL_TYPES = ("candidate", "known_text_positive", "blank_papyrus", "air_gap")
SCORES = (0, 1, 2, 3)
VERDICT_PANEL_KEYS = ("panel_id", "score", "stroke_regions_norm_xyxy", "notes")
VERDICT_TOP_KEYS = ("bundle_sha256", "reviewer", "panels")
MANIFEST_NAME = "manifest.json"
README_NAME = "README.txt"
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)

INSTRUCTIONS = """\
Blind review of ink-detection panels.

Every PNG in panels/ is one square panel at the same pixel scale and the same brightness
mapping. Brighter means the model saw more ink signal; areas of one flat dark gray were not
rendered. You are not told what any panel is, and some contain no writing at all.

For EVERY panel listed in manifest.json give exactly one entry:

  {
    "panel_id": "<exact manifest id>",
    "score": 0,
    "stroke_regions_norm_xyxy": [[0.12, 0.34, 0.56, 0.48]],
    "notes": "..."
  }

score   0 = blank / noise
        1 = isolated stroke or ambiguous blob
        2 = probable multi-stroke cluster
        3 = coherent multi-letter line / text

stroke_regions_norm_xyxy lists boxes [x0, y0, x1, y1] around what you scored, as fractions of
the panel width (x) and height (y) with the origin at the top-left. Give at least one box for a
score of 1 or more, and none for a score of 0.

Return one JSON file:

  {"bundle_sha256": "<SHA-256 of this zip>", "reviewer": "<who you are>", "panels": [ ... ]}

Do not ask for, open, or infer the key before your verdict has been validated.
"""


class VerdictError(ValueError):
    """A verdict or bundle failed validation; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


# ------------------------------------------------------------------------------------------
# Panels and bundle
# ------------------------------------------------------------------------------------------


def new_panel_id() -> str:
    """A random id that cannot be derived from anything in the run."""
    return secrets.token_hex(8)


def render_panel(
    probability: np.ndarray, shown: np.ndarray, *, low: float, high: float, background: int
) -> np.ndarray:
    """One display mapping for every panel: linear ``[low, high]`` to ``[0, 255]``.

    Pixels outside ``shown`` (not rendered, or masked by a control's own verification) get the
    fixed ``background`` gray, identically for every panel type.
    """
    if not (math.isfinite(low) and math.isfinite(high) and high > low):
        raise ValueError(f"display window must be finite with high > low, got {(low, high)}")
    if probability.shape != shown.shape:
        raise ValueError("probability and shown must have the same shape")
    values = np.asarray(probability, dtype=np.float64)
    if not np.isfinite(values[shown]).all():
        raise ValueError("panel contains non-finite probabilities")
    scaled = np.clip((np.where(shown, values, low) - low) / (high - low), 0.0, 1.0)
    image = np.rint(scaled * 255.0).astype(np.uint8)
    image[~shown] = background
    return image


def _png_bytes(image: np.ndarray) -> bytes:
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("a panel must be a 2D uint8 image")
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def write_bundle(
    bundle_path: Path,
    panels: list[tuple[str, np.ndarray]],
    *,
    bundle_id: str,
    pixel_size_um: float,
) -> dict[str, Any]:
    """Write the reader's zip. Returns ``{"sha256", "manifest"}``.

    Entries are stored sorted by id with fixed timestamps, so the zip is a function of its
    panels. Every panel must have the same shape; ids must be unique.
    """
    if not panels:
        raise ValueError("a blinded bundle needs at least one panel")
    ids = [panel_id for panel_id, _ in panels]
    if len(set(ids)) != len(ids):
        raise ValueError("panel ids must be unique")
    shapes = {image.shape for _, image in panels}
    if len(shapes) != 1:
        raise ValueError(f"all panels must share one shape, got {sorted(shapes)}")
    files: dict[str, bytes] = {}
    entries = []
    for panel_id, image in sorted(panels, key=lambda item: item[0]):
        name = f"panels/{panel_id}.png"
        files[name] = _png_bytes(image)
        entries.append({"panel_id": panel_id, "file": name, "sha256": hashlib.sha256(files[name]).hexdigest()})
    height, width = next(iter(shapes))
    manifest = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "bundle_id": bundle_id,
        "panel_size_px": [int(height), int(width)],
        "pixel_size_um": float(pixel_size_um),
        "panel_count": len(entries),
        "panels": entries,
        "verdict_panel_keys": list(VERDICT_PANEL_KEYS),
        "scores": list(SCORES),
    }
    files[MANIFEST_NAME] = json.dumps(manifest, indent=1, sort_keys=True).encode("utf-8")
    files[README_NAME] = INSTRUCTIONS.encode("utf-8")
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            archive.writestr(zipfile.ZipInfo(name, date_time=_ZIP_TIME), files[name])
    return {"sha256": sha256_file(bundle_path), "manifest": manifest}


def read_bundle(bundle_path: Path) -> dict[str, Any]:
    """Read and verify a bundle: exact file set, panel hashes, and no key material inside."""
    problems: list[str] = []
    try:
        with zipfile.ZipFile(bundle_path) as archive:
            names = archive.namelist()
            payload = {name: archive.read(name) for name in names}
    except (OSError, zipfile.BadZipFile) as exc:
        raise VerdictError([f"{bundle_path}: not a readable zip ({exc})"]) from exc
    if len(set(names)) != len(names):
        problems.append("bundle holds duplicate file names")
    if MANIFEST_NAME not in payload:
        raise VerdictError([f"{bundle_path}: no {MANIFEST_NAME}"])
    try:
        manifest = json.loads(payload[MANIFEST_NAME])
    except ValueError as exc:
        raise VerdictError([f"{bundle_path}: {MANIFEST_NAME} is not JSON ({exc})"]) from exc
    if manifest.get("format") != BUNDLE_FORMAT or manifest.get("version") != BUNDLE_VERSION:
        problems.append(f"unsupported bundle format {manifest.get('format')!r} v{manifest.get('version')!r}")
    entries = manifest.get("panels")
    if not isinstance(entries, list) or not entries:
        raise VerdictError([*problems, "manifest lists no panels"])
    ids = [entry.get("panel_id") for entry in entries]
    if len(set(ids)) != len(ids):
        problems.append("manifest panel ids are not unique")
    expected = {MANIFEST_NAME, README_NAME} | {entry.get("file") for entry in entries}
    for name in sorted(set(names) - expected):
        problems.append(f"bundle holds an unlisted file: {name}")
    for entry in entries:
        data = payload.get(entry.get("file"))
        if data is None:
            problems.append(f"panel {entry.get('panel_id')}: file missing from bundle")
        elif hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            problems.append(f"panel {entry.get('panel_id')}: image does not match its manifest hash")
    if problems:
        raise VerdictError(problems)
    return {"sha256": sha256_file(Path(bundle_path)), "manifest": manifest, "panel_ids": ids}


def write_key(
    key_path: Path,
    commitment_path: Path,
    *,
    bundle: dict[str, Any],
    entries: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the sealed key and the public commitment to it. The key must cover every panel."""
    listed = [entry["panel_id"] for entry in bundle["manifest"]["panels"]]
    keyed = [entry.get("panel_id") for entry in entries]
    if sorted(listed) != sorted(keyed):
        raise ValueError("the key must describe exactly the bundle's panels")
    for entry in entries:
        if entry.get("panel_type") not in PANEL_TYPES:
            raise ValueError(f"panel {entry.get('panel_id')}: unknown panel_type {entry.get('panel_type')!r}")
    key = {
        "note": "Sealed. Open only after every blind verdict has passed verdict-validate.",
        "bundle_sha256": bundle["sha256"],
        "bundle_id": bundle["manifest"]["bundle_id"],
        "panels": sorted(entries, key=lambda entry: entry["panel_id"]),
        **(extra or {}),
    }
    key_path = Path(key_path)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, indent=1, sort_keys=True, allow_nan=False), encoding="utf-8")
    commitment = {
        "bundle_sha256": bundle["sha256"],
        "bundle_id": bundle["manifest"]["bundle_id"],
        "key_sha256": sha256_file(key_path),
        "panel_count": len(listed),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    Path(commitment_path).write_text(json.dumps(commitment, indent=1, sort_keys=True), encoding="utf-8")
    return commitment


# ------------------------------------------------------------------------------------------
# Verdict validation
# ------------------------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_regions(regions: Any, where: str, problems: list[str]) -> int:
    if not isinstance(regions, list):
        problems.append(f"{where}: stroke_regions_norm_xyxy must be a list")
        return 0
    for index, box in enumerate(regions):
        if not (isinstance(box, list) and len(box) == 4 and all(_is_number(v) for v in box)):
            problems.append(f"{where}: region {index} must be four finite numbers [x0, y0, x1, y1]")
            continue
        x0, y0, x1, y1 = box
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            problems.append(f"{where}: region {index} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return len(regions)


def check_verdict(verdict: Any, bundle: dict[str, Any]) -> list[str]:
    """Every reason ``verdict`` is not a complete, well-formed scoring of ``bundle``."""
    problems: list[str] = []
    if not isinstance(verdict, dict):
        return ["verdict must be a JSON object"]
    if sorted(verdict) != sorted(VERDICT_TOP_KEYS):
        problems.append(f"verdict keys must be exactly {list(VERDICT_TOP_KEYS)}, got {sorted(verdict)}")
    if verdict.get("bundle_sha256") != bundle["sha256"]:
        problems.append(
            f"bundle_sha256 {verdict.get('bundle_sha256')!r} is not this bundle's {bundle['sha256']}"
        )
    if not (isinstance(verdict.get("reviewer"), str) and verdict["reviewer"].strip()):
        problems.append("reviewer must be a non-empty string")
    panels = verdict.get("panels")
    if not isinstance(panels, list):
        return [*problems, "panels must be a list"]
    expected = set(bundle["panel_ids"])
    seen: dict[str, int] = {}
    for index, entry in enumerate(panels):
        where = f"panels[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{where}: must be an object")
            continue
        if sorted(entry) != sorted(VERDICT_PANEL_KEYS):
            problems.append(f"{where}: keys must be exactly {list(VERDICT_PANEL_KEYS)}, got {sorted(entry)}")
        panel_id = entry.get("panel_id")
        if not isinstance(panel_id, str):
            problems.append(f"{where}: panel_id must be a string")
        else:
            where = f"panel {panel_id}"
            seen[panel_id] = seen.get(panel_id, 0) + 1
            if panel_id not in expected:
                problems.append(f"{where}: not a panel of this bundle")
        score = entry.get("score")
        if isinstance(score, bool) or not isinstance(score, int) or score not in SCORES:
            problems.append(f"{where}: score must be an integer in {list(SCORES)}, got {score!r}")
            score = None
        regions = _check_regions(entry.get("stroke_regions_norm_xyxy"), where, problems)
        if score == 0 and regions:
            problems.append(f"{where}: a score of 0 must list no stroke regions")
        if score is not None and score >= 1 and not regions:
            problems.append(f"{where}: a score of {score} must list at least one stroke region")
        if not isinstance(entry.get("notes"), str):
            problems.append(f"{where}: notes must be a string")
    for panel_id in sorted(pid for pid, n in seen.items() if n > 1):
        problems.append(f"panel {panel_id}: scored {seen[panel_id]} times")
    missing = sorted(expected - set(seen))
    if missing:
        problems.append(f"{len(missing)} panel(s) have no verdict, e.g. {missing[:5]}")
    return problems


def validate_verdict(bundle_path: Path, verdict_path: Path) -> dict[str, Any]:
    """Validate a verdict file 1-to-1 against a bundle; returns the validation receipt.

    Raises :class:`VerdictError` listing every problem. Reads the bundle and the verdict only.
    """
    bundle = read_bundle(bundle_path)
    try:
        verdict = load_json_strict(Path(verdict_path))
    except Exception as exc:
        raise VerdictError([f"{verdict_path}: {exc}"]) from exc
    problems = check_verdict(verdict, bundle)
    if problems:
        raise VerdictError(problems)
    return {
        "validated": True,
        "bundle_sha256": bundle["sha256"],
        "bundle_id": bundle["manifest"].get("bundle_id"),
        "panel_count": len(bundle["panel_ids"]),
        "verdict_sha256": sha256_file(Path(verdict_path)),
        "verdict_canonical_sha256": canonical_sha256(verdict),
        "reviewer": verdict["reviewer"],
        "validated_utc": datetime.now(UTC).isoformat(),
    }


# ------------------------------------------------------------------------------------------
# Unsealing and scoring (after validation only)
# ------------------------------------------------------------------------------------------


def label_grid(ink: np.ndarray, blank: np.ndarray, cells: int) -> dict[str, Any]:
    """Labelled-ink and labelled-blank pixel counts on a ``cells x cells`` grid over a panel."""
    if ink.shape != blank.shape:
        raise ValueError("ink and blank maps must have the same shape")
    height, width = ink.shape
    rows = np.minimum((np.arange(height) * cells) // height, cells - 1)
    cols = np.minimum((np.arange(width) * cells) // width, cells - 1)
    index = rows[:, None] * cells + cols[None, :]
    return {
        "cells": int(cells),
        "ink_px": np.bincount(index[ink], minlength=cells * cells).reshape(cells, cells).tolist(),
        "blank_px": np.bincount(index[blank], minlength=cells * cells).reshape(cells, cells).tolist(),
    }


def localization(regions: list[list[float]], grid: dict[str, Any]) -> dict[str, Any]:
    """How a reader's boxes fall on the labelled cells of one panel.

    A cell is marked when its centre lies inside any box. ``ink_recall`` is the share of labelled
    ink pixels in marked cells; ``blank_marked_share`` the share of labelled-blank pixels in
    marked cells (boxes are coarse, so blank pixels between strokes are expected inside them).
    """
    cells = int(grid["cells"])
    centre = (np.arange(cells) + 0.5) / cells
    marked = np.zeros((cells, cells), dtype=bool)
    for x0, y0, x1, y1 in regions:
        marked |= ((centre >= y0) & (centre <= y1))[:, None] & ((centre >= x0) & (centre <= x1))[None, :]
    ink = np.asarray(grid["ink_px"], dtype=np.float64)
    blank = np.asarray(grid["blank_px"], dtype=np.float64)
    return {
        "marked_cell_share": float(marked.mean()),
        "labelled_ink_px": int(ink.sum()),
        "labelled_blank_px": int(blank.sum()),
        "ink_recall": float(ink[marked].sum() / ink.sum()) if ink.sum() > 0 else None,
        "blank_marked_share": float(blank[marked].sum() / blank.sum()) if blank.sum() > 0 else None,
    }


def score_verdict(key: dict[str, Any], verdict: dict[str, Any], criteria: dict[str, Any]) -> dict[str, Any]:
    """Per-type reader results and the pre-declared reader criteria. Call only after validation."""
    by_id = {entry["panel_id"]: entry for entry in verdict["panels"]}
    rows = []
    for panel in key["panels"]:
        entry = by_id[panel["panel_id"]]
        row = {
            "panel_id": panel["panel_id"],
            "panel_type": panel["panel_type"],
            "model": panel.get("model"),
            "score": entry["score"],
            "regions": len(entry["stroke_regions_norm_xyxy"]),
        }
        if panel.get("label_grid"):
            row["localization"] = localization(entry["stroke_regions_norm_xyxy"], panel["label_grid"])
        rows.append(row)
    summary: dict[str, Any] = {}
    for panel_type in PANEL_TYPES:
        scores = [row["score"] for row in rows if row["panel_type"] == panel_type]
        recalls = [
            row["localization"]["ink_recall"]
            for row in rows
            if row["panel_type"] == panel_type
            and row.get("localization")
            and row["localization"]["ink_recall"] is not None
            and row["score"] >= criteria["text_score_min"]
        ]
        summary[panel_type] = {
            "panels": len(scores),
            "score_counts": {str(s): scores.count(s) for s in SCORES},
            "share_scored_text": (
                sum(s >= criteria["text_score_min"] for s in scores) / len(scores) if scores else None
            ),
            "median_ink_recall_of_text_panels": float(np.median(recalls)) if recalls else None,
        }

    def share(panel_type: str) -> float | None:
        return summary[panel_type]["share_scored_text"]

    checks = []

    def check(name: str, value: Any, passed: bool | None, rule: str, gating: bool = True) -> None:
        checks.append({"criterion": name, "value": value, "rule": rule, "passed": passed, "gating": gating})

    positive = share("known_text_positive")
    check(
        "reader_finds_known_text",
        positive,
        None if positive is None else positive >= criteria["positive_min_share_text"],
        f"share of known-text panels scored >= {criteria['text_score_min']} must be >= "
        f"{criteria['positive_min_share_text']} (else this reader's verdict is void)",
    )
    air = share("air_gap")
    check(
        "air_gap_false_positive",
        air,
        None if air is None else air <= criteria["air_gap_max_share_text"],
        f"share of air-gap panels scored >= {criteria['text_score_min']} must be <= "
        f"{criteria['air_gap_max_share_text']}",
    )
    blank = share("blank_papyrus")
    check(
        "blank_papyrus_false_positive",
        blank,
        None if blank is None else blank <= criteria["blank_max_share_text"],
        f"share of blank-papyrus panels scored >= {criteria['text_score_min']} should be <= "
        f"{criteria['blank_max_share_text']} (advisory: these windows carry no labelled ink but "
        "are mostly unlabelled, so a breach is investigated rather than counted as a failure)",
        gating=False,
    )
    candidate = share("candidate")
    recall = summary["candidate"]["median_ink_recall_of_text_panels"]
    check(
        "reader_finds_text_on_fitted_mesh",
        candidate,
        None if candidate is None else candidate >= criteria["candidate_min_share_text"],
        f"share of fitted-mesh panels scored >= {criteria['text_score_min']} must be >= "
        f"{criteria['candidate_min_share_text']}",
    )
    check(
        "reader_locates_labelled_strokes_on_fitted_mesh",
        recall,
        None if recall is None else recall >= criteria["candidate_min_median_ink_recall"],
        "median share of labelled ink inside the reader's boxes, over fitted-mesh panels scored as "
        f"text, must be >= {criteria['candidate_min_median_ink_recall']}",
    )
    gating = [c for c in checks if c["gating"]]
    return {
        "reviewer": verdict["reviewer"],
        "panels": rows,
        "by_type": summary,
        "criteria": checks,
        "all_gating_criteria_passed": all(c["passed"] is True for c in gating),
        "unevaluable_gating_criteria": [c["criterion"] for c in gating if c["passed"] is None],
    }


def unseal_and_score(
    bundle_path: Path,
    verdict_path: Path,
    key_path: Path,
    commitment_path: Path,
    criteria: dict[str, Any],
) -> dict[str, Any]:
    """Validate first; only a valid verdict opens the key. Then check the key and score.

    The key file is not read at all unless validation passes, and it must be the key the
    commitment recorded for this bundle.
    """
    receipt = validate_verdict(bundle_path, verdict_path)
    commitment = load_json_strict(Path(commitment_path))
    problems = []
    if commitment.get("bundle_sha256") != receipt["bundle_sha256"]:
        problems.append("commitment was written for a different bundle")
    if commitment.get("key_sha256") != sha256_file(Path(key_path)):
        problems.append("key file does not match the SHA-256 committed when the bundle was written")
    if problems:
        raise VerdictError(problems)
    key = load_json_strict(Path(key_path))
    if key.get("bundle_sha256") != receipt["bundle_sha256"]:
        raise VerdictError(["key was written for a different bundle"])
    verdict = load_json_strict(Path(verdict_path))
    return {"validation": receipt, "result": score_verdict(key, verdict, criteria)}
