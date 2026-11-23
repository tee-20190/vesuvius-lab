"""Blinded review bundles and the two-reader Stage 1 advance decision.

The bundle a blind reader receives is one zip holding equally sized, equally scaled, equally
mapped grayscale panels under random ids, a manifest of those ids, and the scoring instructions.
What each panel is lives in a separate key file that never enters the bundle. A commitment file
records the SHA-256 of both, so the key can be shown later to be the one written with the bundle.

Each verdict must score every panel ID exactly once. Opening the key requires the full committed
roster of independent readers and a verified pixel receipt for the same stage and freeze.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import secrets
import unicodedata
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from filelock import FileLock
from PIL import Image

from . import benchmark, stage1
from .benchmark import canonical_sha256, load_json_strict
from .herculex_driver import durable_write
from .storage import sha256_file

BUNDLE_FORMAT = "vesuvius-lab blinded review bundle"
BUNDLE_VERSION = 3
PANEL_TYPES = ("candidate", "known_text_positive", "blank_papyrus", "air_gap")
SCORES = (0, 1, 2, 3)
VERDICT_PANEL_KEYS = ("panel_id", "score", "stroke_regions_norm_xyxy", "notes")
VERDICT_TOP_KEYS = ("bundle_sha256", "stage_binding_sha256", "independent", "reviewer", "panels")
MANIFEST_NAME = "manifest.json"
README_NAME = "README.txt"
DECLARED_ROSTER_NAME = "declared_roster.json"
MIN_DECLARED_READERS = 2
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)

INSTRUCTIONS = """\
Blind review of ink-detection panels.

Every PNG in panels/ is one square panel at the same pixel scale and the same brightness
mapping. Brighter means the model saw more ink signal; areas of one flat dark gray were not
rendered. You are not told what any panel is, and some contain no writing at all.

For EVERY panel listed in manifest.json give exactly one entry:

  {
    "panel_id": "<exact manifest id>",
    "score": 2,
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

Keep the boxes tight. Draw one box around each stroke cluster, word or line of writing you
scored, and use as many boxes as that takes. Leave out empty background and the gaps between
lines. Do not draw one loose box around most of the panel: boxes are scored on how closely they
enclose the writing, so loose boxes count against them.

Return one JSON file:

  {"bundle_sha256": "<SHA-256 of this zip>", "stage_binding_sha256": "<copy from manifest>",
   "reviewer": "<your independent reader ID>", "independent": true, "panels": [ ... ]}

Set independent to true only if you reviewed the panels independently, without access to the key
or other readers' judgments. Use the reader ID the issuing team gave you. Send your final file to
the issuing team: it is committed unchanged under that ID before the key is opened, and a
committed verdict cannot be replaced. A draft can be checked for format without committing it.

The issuing team opens the key after every reader on the declared roster has committed.
"""


def instructions_sha256() -> str:
    """SHA-256 of the README every bundle carries; the stage seal pins it."""
    return hashlib.sha256(INSTRUCTIONS.encode("utf-8")).hexdigest()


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
    binding: dict[str, str],
    public_key: str,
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
        "stage_binding_sha256": canonical_sha256(binding),
        "decision_public_key": public_key,
        "instructions_sha256": instructions_sha256(),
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
    with zipfile.ZipFile(bundle_path, "x", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            archive.writestr(zipfile.ZipInfo(name, date_time=_ZIP_TIME), files[name])
    return {"sha256": sha256_file(bundle_path), "manifest": manifest}


def read_bundle(bundle_path: Path) -> dict[str, Any]:
    """Read and verify a bundle: exact file set, panel hashes, and no key material inside."""
    problems: list[str] = []
    try:
        raw = Path(bundle_path).read_bytes()
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            names = archive.namelist()
            payload = {name: archive.read(name) for name in names}
    except (OSError, zipfile.BadZipFile) as exc:
        raise VerdictError([f"{bundle_path}: not a readable zip ({exc})"]) from exc
    if len(set(names)) != len(names):
        problems.append("bundle holds duplicate file names")
    if MANIFEST_NAME not in payload:
        raise VerdictError([f"{bundle_path}: no {MANIFEST_NAME}"])
    try:
        manifest = stage1.parse_json_bytes(payload[MANIFEST_NAME])
    except ValueError as exc:
        raise VerdictError([f"{bundle_path}: {MANIFEST_NAME} is not JSON ({exc})"]) from exc
    if not isinstance(manifest, dict):
        raise VerdictError(["bundle manifest must be an object"])
    if manifest.get("format") != BUNDLE_FORMAT or manifest.get("version") != BUNDLE_VERSION:
        problems.append(f"unsupported bundle format {manifest.get('format')!r} v{manifest.get('version')!r}")
    entries = manifest.get("panels")
    if not isinstance(entries, list) or not entries:
        raise VerdictError([*problems, "manifest lists no panels"])
    if not all(
        isinstance(entry, dict)
        and isinstance(entry.get("panel_id"), str)
        and entry.get("file") == f"panels/{entry['panel_id']}.png"
        for entry in entries
    ):
        raise VerdictError(["invalid public panel entry"])
    if manifest.get("panel_count") != len(entries) or any(
        not isinstance(manifest.get(k), str) or not stage1._HEX64.fullmatch(manifest[k])
        for k in ("stage_binding_sha256", "decision_public_key", "instructions_sha256")
    ):
        raise VerdictError(
            ["invalid public panel count, stage binding, decision public key or instructions hash"]
        )
    readme = payload.get(README_NAME)
    if readme is None or hashlib.sha256(readme).hexdigest() != manifest["instructions_sha256"]:
        problems.append(f"{README_NAME} does not match the instructions hash in the manifest")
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
    return {"sha256": hashlib.sha256(raw).hexdigest(), "manifest": manifest, "panel_ids": ids}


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
    binding = {k: (extra or {}).get(k) for k in ("stage_id", "freeze_digest")}
    if canonical_sha256(binding) != bundle["manifest"]["stage_binding_sha256"]:
        raise VerdictError(["key stage/freeze binding differs from the bundle"])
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
        **binding,
        "run_id": key["run_id"],
        "decision_public_key": bundle["manifest"]["decision_public_key"],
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
    if verdict.get("independent") is not True:
        problems.append("the reader must attest independent review")
    if verdict.get("stage_binding_sha256") != bundle["manifest"]["stage_binding_sha256"]:
        problems.append("verdict stage/freeze binding mismatch")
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


def _validated(bundle, raw):
    try:
        verdict = stage1.parse_json_bytes(raw)
    except ValueError as exc:
        raise VerdictError([f"invalid verdict JSON: {exc}"]) from exc
    problems = check_verdict(verdict, bundle)
    if problems:
        raise VerdictError(problems)
    receipt = {
        "validated": True,
        "bundle_sha256": bundle["sha256"],
        "bundle_id": bundle["manifest"]["bundle_id"],
        "stage_binding_sha256": bundle["manifest"]["stage_binding_sha256"],
        "panel_count": len(bundle["panel_ids"]),
        "verdict_sha256": hashlib.sha256(raw).hexdigest(),
        "verdict_canonical_sha256": canonical_sha256(verdict),
        "reviewer": verdict["reviewer"],
    }
    return verdict, receipt


def validate_verdict(bundle_path, verdict_path):
    """Check a verdict against its bundle. Read-only: nothing is written, nothing is committed."""
    receipt = _validated(read_bundle(bundle_path), Path(verdict_path).read_bytes())[1]
    return {**receipt, "committed": False}


def _reader_id(name):
    return unicodedata.normalize("NFKC", name).strip().casefold()


def _ledger(pixel_path, bundle):
    """Keep the review ledger with the issuing run receipt across public ZIP transfers."""
    return Path(pixel_path).resolve().parent / ("reader-commits-" + bundle["sha256"])


def _custody_run(pixel_path, bundle):
    receipt = stage1.parse_json_bytes(Path(pixel_path).read_bytes())
    stage1.verify_signature(receipt, bundle["manifest"]["decision_public_key"])
    binding = {k: receipt[k] for k in ("stage_id", "freeze_digest")}
    if (
        receipt["blinded_bundle"]["bundle_sha256"] != bundle["sha256"]
        or canonical_sha256(binding) != bundle["manifest"]["stage_binding_sha256"]
    ):
        raise VerdictError(["the signed run receipt belongs to a different bundle, stage or freeze"])
    return receipt["run_id"]


def _signer_path(signer_path, pixel_path, run_id):
    path = signer_path or Path(pixel_path).resolve().parent.parent / (run_id + "_decision_signer.key")
    return Path(path).resolve()


def write_immutable(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise VerdictError([f"immutable commitment differs: {path.name}"])
    else:
        durable_write(path, raw)


def _roster_payload(bundle, run_id, readers):
    return {
        "run_id": run_id,
        "bundle_sha256": bundle["sha256"],
        "stage_binding_sha256": bundle["manifest"]["stage_binding_sha256"],
        "readers": sorted(readers),
    }


def declare_roster(bundle_path, readers, *, pixel_path, signer_path=None):
    """Name the independent readers once, before any verdict is committed.

    Only these normalized IDs can ever commit, and unsealing needs exactly these verdicts, so a
    stray or test verdict can neither join the roster nor stand in for a declared reader.
    Declaring the same roster again is a no-op; a different one is refused.
    """
    bundle = read_bundle(bundle_path)
    names = [_reader_id(str(name)) for name in readers]
    problems = []
    if any(not name for name in names):
        problems.append("reader IDs must be non-empty")
    if len(set(names)) != len(names):
        problems.append("reader IDs must be distinct after normalization (NFKC, trimmed, casefolded)")
    if len(set(names)) < MIN_DECLARED_READERS:
        problems.append(f"declare at least {MIN_DECLARED_READERS} independent readers")
    if problems:
        raise VerdictError(problems)
    run_id = _custody_run(pixel_path, bundle)
    signer_path = _signer_path(signer_path, pixel_path, run_id)
    signer = stage1.load_run_signer(signer_path, bundle["manifest"]["decision_public_key"])
    authority = signer_path.parent / ("reader-roster-" + bundle["sha256"] + ".json")
    payload = _roster_payload(bundle, run_id, names)
    ledger = _ledger(pixel_path, bundle)
    ledger.mkdir(mode=0o700, exist_ok=True)
    with FileLock(str(ledger / "review.lock")), FileLock(str(authority) + ".lock"):
        path = ledger / DECLARED_ROSTER_NAME
        if not path.exists() and any(ledger.glob("*.verdict")):
            raise VerdictError(["verdicts were committed before any roster was declared"])
        # Pin the same bytes in private signer custody and in the issuing run. Copying either
        # the public ZIP or the public receipt cannot make the custodian sign a second roster.
        existing = authority if authority.exists() else path
        if existing.exists():
            raw = existing.read_bytes()
            signed = stage1.parse_json_bytes(raw)
            stage1.verify_signature(signed, bundle["manifest"]["decision_public_key"])
            if signed != {**payload, "signature": signed["signature"]}:
                raise VerdictError(["immutable reader declaration differs"])
        else:
            raw = benchmark.canonical_json_bytes(stage1.sign_artifact(payload, signer))
        write_immutable(authority, raw)
        write_immutable(path, raw)
    return {
        "bundle_sha256": bundle["sha256"], "declared_readers": sorted(names),
        "roster_file": str(path), "custody_declaration": str(authority),
    }


def _declared_roster(ledger, bundle, run_id):
    path = ledger / DECLARED_ROSTER_NAME
    if not path.is_file():
        raise VerdictError(["declare the reader roster first (verdict-roster)"])
    raw = path.read_bytes()
    declared = stage1.parse_json_bytes(raw)
    stage1.verify_signature(declared, bundle["manifest"]["decision_public_key"])
    readers = declared.get("readers")
    if (
        not isinstance(readers, list)
        or declared != {**_roster_payload(bundle, run_id, readers), "signature": declared["signature"]}
    ):
        raise VerdictError(["the declared roster does not belong to this run and bundle"])
    return readers, hashlib.sha256(raw).hexdigest()


def _vote_binding(verdict_hash, declaration_hash):
    return benchmark.canonical_json_bytes({
        "verdict_sha256": verdict_hash, "declared_roster_sha256": declaration_hash,
    })


def commit_verdict(bundle_path, verdict_path, *, pixel_path):
    """Persist the exact validated bytes once under a declared reader's ID, before unsealing."""
    bundle = read_bundle(bundle_path)
    raw = Path(verdict_path).read_bytes()
    verdict, receipt = _validated(bundle, raw)
    run_id = _custody_run(pixel_path, bundle)
    ledger = _ledger(pixel_path, bundle)
    if not ledger.is_dir():
        raise VerdictError(["declare the reader roster first (verdict-roster)"])
    reader = _reader_id(verdict["reviewer"])
    with FileLock(str(ledger / "review.lock")):
        declared, declaration_hash = _declared_roster(ledger, bundle, run_id)
        if reader not in declared:
            raise VerdictError([f"reviewer {verdict['reviewer']!r} is not on the declared roster"])
        snapshot = ledger / (canonical_sha256(reader) + ".verdict")
        if (ledger / "roster.json").exists() and not snapshot.exists():
            raise VerdictError(["reader roster already sealed"])
        write_immutable(snapshot, raw)
        binding = _vote_binding(receipt["verdict_sha256"], declaration_hash)
        write_immutable(snapshot.with_suffix(".commit.json"), binding)
    return {
        **receipt, "declared_roster_sha256": declaration_hash,
        "committed": True, "committed_file": str(snapshot),
    }


# ------------------------------------------------------------------------------------------
# Unsealing and scoring (after validation only)
# ------------------------------------------------------------------------------------------


def encode_label_pixels(ink: np.ndarray, blank: np.ndarray) -> str:
    """Losslessly store both display-pixel count maps in the private JSON key."""
    if ink.ndim != 2 or ink.shape != blank.shape:
        raise ValueError("ink and blank maps must have the same 2D shape")
    buffer = io.BytesIO()
    np.savez_compressed(buffer, ink=ink, blank=blank)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_label_pixels(encoded: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(io.BytesIO(base64.b64decode(encoded, validate=True)), allow_pickle=False) as maps:
        return maps["ink"], maps["blank"]


def localization(regions: list[list[float]], pixels: str) -> dict[str, Any]:
    """Count ink, blank and area on the union of display-pixel centres in half-open boxes."""
    ink, blank = decode_label_pixels(pixels)
    height, width = ink.shape
    marked = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in regions:
        # Pixel i has normalized centre (i + 0.5) / size. Include lower edges, exclude upper.
        left, right = math.ceil(x0 * width - 0.5), math.ceil(x1 * width - 0.5)
        top, bottom = math.ceil(y0 * height - 0.5), math.ceil(y1 * height - 0.5)
        marked[top:bottom, left:right] = True
    ink_total, blank_total = int(ink.sum()), int(blank.sum())
    tp, fp = int(ink[marked].sum()), int(blank[marked].sum())
    precision = tp / (tp + fp) if tp + fp else None
    prevalence = ink_total / (ink_total + blank_total) if ink_total and blank_total else None
    area = float(np.count_nonzero(marked) / marked.size)
    recall = tp / ink_total if ink_total else None
    return {
        "box_union_area": area,
        "precision": precision,
        "iou": tp / (ink_total + fp) if ink_total else None,
        "enrichment": float(precision / prevalence)
        if precision is not None and prevalence is not None
        else None,
        "recall_per_area": recall / area if recall is not None and area > 0 else None,
        "labelled_ink_px": ink_total,
        "labelled_blank_px": blank_total,
        "ink_recall": recall,
        "blank_marked_share": fp / blank_total if blank_total else None,
    }


def localized_required(called: int, aggregation: dict[str, Any] | None) -> int:
    """How many of ``called`` panels must localize: all of them without an aggregation rule.

    With one, at least ``ceil(share * n)``, but ``tolerated_failures`` panels are always
    excused once two or more were called, and a lone called panel must localize itself.
    """
    if called <= 0:
        return 0
    if aggregation is None:
        return called
    share = -(-aggregation["share_numerator"] * called // aggregation["share_denominator"])
    return max(1, min(called - int(aggregation["tolerated_failures"]), share))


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
        if panel.get("label_pixels"):
            row["localization"] = localization(entry["stroke_regions_norm_xyxy"], panel["label_pixels"])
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
    if "localization" in criteria:
        bounds = criteria["localization"]
        aggregation = criteria.get("localization_aggregation")
        minima = sorted(key.removeprefix("min_") for key in bounds if key.startswith("min_"))
        cap = bounds["max_box_union_area"]
        for kind in ("known_text_positive", "candidate"):
            called = [
                r
                for r in rows
                if r["panel_type"] == kind and r["score"] >= criteria["text_score_min"]
            ]
            passed, frame_wide = [], 0
            for r in called:
                loc = r.get("localization") or {}
                area = loc.get("box_union_area")
                specific = (
                    area is not None
                    and area <= cap
                    and loc["labelled_ink_px"] > 0
                    and loc["labelled_blank_px"] > 0
                    and all(loc.get(k) is not None and loc[k] >= bounds["min_" + k] for k in minima)
                    and (
                        "recall_per_area_gt" not in bounds
                        or (loc["recall_per_area"] is not None and loc["recall_per_area"] > bounds["recall_per_area_gt"])
                    )
                )
                r["localized"] = bool(specific)
                passed.append(bool(specific))
                frame_wide += area is not None and area > cap
            need = localized_required(len(called), aggregation)
            strict = aggregation is None or aggregation.get("strict_area_cap", True)
            check(
                kind + "_spatial_localization",
                {"called": len(called), "localized": sum(passed), "required": need,
                 "over_area_cap": frame_wide},
                (sum(passed) >= need and not (strict and frame_wide)) if called else None,
                (f"of the primary {kind} panels called text, at least {need} must meet "
                 f"the sealed localization thresholds and the union area cap {cap}; any panel "
                 "called text over the cap fails outright")
                if aggregation is not None
                else "every panel called text must meet all localization minima and the union box-area cap",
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
    bundle_path, verdict_paths, key_path, commitment_path, manifest, freeze, pixel_path, *, signer_path=None
):
    """Freeze the complete roster and verify public evidence before the first read of the key."""
    bundle = read_bundle(bundle_path)
    binding = {k: freeze[k] for k in ("stage_id", "freeze_digest")}
    review = manifest["blind_review"]
    pinned = review.get("instructions_sha256")
    if pinned is not None and bundle["manifest"].get("instructions_sha256") != pinned:
        raise VerdictError(["the bundle's reader instructions are not the sealed ones"])
    paths = [verdict_paths] if isinstance(verdict_paths, (Path, str)) else verdict_paths
    if len(paths) < max(2, review["min_independent_readers"]):
        raise VerdictError(
            ["at least two distinct independently committed readers are required before unsealing"]
        )
    if (
        manifest["stage_id"] != binding["stage_id"]
        or canonical_sha256(binding) != bundle["manifest"]["stage_binding_sha256"]
        or canonical_sha256(manifest) != freeze["files"]["manifest.json"]
        or canonical_sha256({k: v for k, v in freeze.items() if k != "freeze_digest"})
        != binding["freeze_digest"]
    ):
        raise VerdictError(["bundle stage/freeze binding mismatch"])
    commitment = load_json_strict(Path(commitment_path))
    if (
        any(commitment.get(k) != v for k, v in binding.items())
        or commitment.get("bundle_sha256") != bundle["sha256"]
        or commitment.get("bundle_id") != bundle["manifest"]["bundle_id"]
        or commitment.get("decision_public_key") != bundle["manifest"]["decision_public_key"]
        or commitment.get("panel_count") != len(bundle["panel_ids"])
    ):
        raise VerdictError(["commitment belongs to a different bundle, stage or freeze"])
    receipt, pixel, receipt_hash = stage1.verify_pixel_receipt(
        pixel_path, manifest, freeze, bundle, commitment
    )
    signer_path = _signer_path(signer_path, pixel_path, receipt["run_id"])
    signer = stage1.load_run_signer(signer_path, bundle["manifest"]["decision_public_key"])
    ledger = _ledger(pixel_path, bundle)
    if not ledger.is_dir():
        raise VerdictError(["declare the roster and commit every reader's verdict first"])
    votes, roster = {}, {}
    with FileLock(str(ledger / "review.lock")):
        declared, declaration_hash = _declared_roster(ledger, bundle, receipt["run_id"])
        if len(declared) < max(2, review["min_independent_readers"]):
            raise VerdictError(["the declared roster names too few independent readers"])
        for path in paths:
            raw = Path(path).read_bytes()
            vote, valid = _validated(bundle, raw)
            reader = _reader_id(vote["reviewer"])
            if reader not in declared:
                raise VerdictError([f"reviewer {vote['reviewer']!r} is not on the declared roster"])
            snapshot = ledger / (canonical_sha256(reader) + ".verdict")
            if reader in roster or not snapshot.is_file() or snapshot.read_bytes() != raw:
                raise VerdictError(
                    ["expected distinct declared readers with matching immutable verdict files"]
                )
            expected_binding = _vote_binding(valid["verdict_sha256"], declaration_hash)
            if snapshot.with_suffix(".commit.json").read_bytes() != expected_binding:
                raise VerdictError(["committed verdict or declared roster SHA-256 mismatch"])
            votes[reader], roster[reader] = vote, valid["verdict_sha256"]
        committed = sorted(path.name for path in ledger.glob("*.verdict"))
        expected = sorted(canonical_sha256(reader) + ".verdict" for reader in declared)
        if sorted(roster) != sorted(declared) or committed != expected:
            raise VerdictError(["supply exactly one committed verdict per declared reader"])
        roster_bytes = benchmark.canonical_json_bytes(
            {"bundle_sha256": bundle["sha256"], **binding, "declared_roster_sha256": declaration_hash,
             "readers": roster}
        )
        # The issuing run remembers its roster even if the public ZIP is copied to another directory.
        run_roster = Path(pixel_path).resolve().with_name("blind_unseal_roster.json")
        with FileLock(str(run_roster) + ".lock"):
            write_immutable(run_roster, roster_bytes)
            write_immutable(ledger / "roster.json", roster_bytes)
    raw = Path(key_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != commitment["key_sha256"]:
        raise VerdictError(["key file does not match the SHA-256 committed for the bundle"])
    key = stage1.parse_json_bytes(raw)
    if any(
        key.get(k) != commitment[k] for k in (*binding, "bundle_id", "bundle_sha256", "run_id")
    ) or sorted(p["panel_id"] for p in key["panels"]) != sorted(bundle["panel_ids"]):
        raise VerdictError(["key stage/freeze, run, bundle or panels mismatch"])
    criteria = review["reader_criteria"]
    primary = criteria["primary_model"]
    models = [primary, *criteria["companion_models"]]
    if any(
        p.get("model") not in models or p.get("panel_type") not in PANEL_TYPES
        for p in key["panels"]
    ):
        raise VerdictError(["undeclared model or panel type in the key"])
    readers = {}
    for reader, vote in sorted(votes.items()):
        scores = {
            model: score_verdict(
                {"panels": [p for p in key["panels"] if p["model"] == model]}, vote, criteria
            )
            for model in models
        }
        readers[reader] = {
            "verdict_sha256": roster[reader],
            "by_model": scores,
            "passed": scores[primary]["all_gating_criteria_passed"],
        }
    passed = sum(r["passed"] for r in readers.values())
    decision = {
        **binding,
        "schema": "stage1-advance-v4",
        "run_id": receipt["run_id"],
        "bundle_sha256": bundle["sha256"],
        "key_sha256": commitment["key_sha256"],
        "pixel_receipt_sha256": receipt_hash,
        "decision_public_key": bundle["manifest"]["decision_public_key"],
        "metrics_sha256": receipt["metrics_sha256"],
        "pixel_gates": pixel,
        "readers": readers,
        "declared_readers": sorted(declared),
        "declared_roster_sha256": declaration_hash,
        "roster_sha256": hashlib.sha256(roster_bytes).hexdigest(),
        "primary_model": primary,
        "passing_readers": passed,
        "required_readers": review["min_independent_readers"],
        "advance": pixel["all_gating_criteria_passed"]
        and passed >= review["min_independent_readers"],
    }
    return stage1.sign_artifact(decision, signer)
