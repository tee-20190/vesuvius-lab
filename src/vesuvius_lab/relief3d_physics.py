"""First-principles CT physics, single-pass geometric augmentation, and audit harnesses for Relief3D.

Pure NumPy/SciPy + cryptography (zero PyTorch dependency so CPU tests run cleanly without CUDA wheels on C:).
Implements the physics and experimental safeguards reconciled from:
- Direct PHerc0139 w040 CT micro-physics (even AUC 0.607 & odd roughness AUC 0.591, 16x filter-scale spread).
- Astra's Phase 1 signed quarantine audit (Ed25519 pinned key + ledger/release digest, strict boolean validation,
  positive exact asset/stage admission, all-29 w040 exclusions, PHerc0841/1447/prize exclusion, IAAFT).
- Soul's (GPT-6 Pro) first-principles review (single-pass sampling, filter-specific noise floors,
  dual-face transformation consistency, neighboring-wrap ablation, context-intervention audit).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from scipy import ndimage

from . import prizes

_SCROLL_RE = re.compile(r"pherc[\s._-]*(paris[\s._-]*)?0*(\d+)([a-z]\d?)?(?![a-z0-9])", re.IGNORECASE)

# Independently pinned Ed25519 audit public key and signed Phase 1 release digests (Astra 2026-11-25).
PINNED_AUDIT_PUBLIC_KEY_PEM: bytes = (
    b"-----BEGIN PUBLIC KEY-----\n"
    b"MCowBQYDK2VwAyEAoNgojoh8RRYMfDXiNTX7FgoMB8RaBjM6Bd4PqXYoNVM=\n"
    b"-----END PUBLIC KEY-----\n"
)
PINNED_AUDIT_KEY_SPKI_SHA256: str = "acef6000289d2986c6063ee0b8d37618da5b0d0997317151310c471c9f0852fa"
PINNED_AUDIT_LEDGER_SHA256: str = "c155823c93c9a010a805ce1ad5c15a8dcc53ed574e647af42e69c288636703f3"
PINNED_AUDIT_RELEASE_SUMS_SHA256: str = "93e3762bbc95b34eaf73f35125b765c21025e3c1c24b15fd6b6a0be3f7476afd"

# Scrolls that may NEVER enter Relief3D training (Stage A or Stage B).
PERMANENTLY_PROTECTED_SCROLLS: frozenset[str] = frozenset(
    {
        "PHerc1447",   # Strictly sealed Grand Prize holdout
        "PHerc0841",   # One-shot frozen quantitative benchmark holdout
        "PHerc0343",   # Claimed First Letters OOD anchor
        "PHerc0343P",  # Detached fragment of PHerc0343 (quarantined to keep 0343 zero-shot)
        "PHerc0211",   # Claimed First Letters OOD anchor (Grand Prize eligible)
        "PHerc0306B",  # Claimed First Letters OOD anchor
        "PHerc0846A",  # Awarded First Letters OOD control
        "PHerc0846B",  # Awarded First Letters OOD control
        *prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES.keys(),
        *prizes.GRAND_PRIZE_ELIGIBLE_VOLUMES.keys(),
    }
)

# Whole physical scrolls held out during Stage A ablations (only eligible in separately versioned Stage B refit).
STAGE_A_DEV_HOLDOUT_SCROLLS: frozenset[str] = frozenset({"PHerc0009B", "PHerc0814"})

# Signed Stage A w040 exclusion set on PHerc0139 (w040 stress mesh + all 13 neighboring meshes <= 60 native vox,
# covering all 29 signed w040 exclusion rows across AWS [10], Reader v2 [9], and official HF ink_9um [10]).
STAGE_A_W040_EXCLUDED_PHERC0139_MESHES: frozenset[str] = frozenset(
    {
        "20250831000000-w040_2025083102",  # 0.00 vox (stress mesh)
        "20260108000000-w041_2026010816",  # 0.49 vox
        "20260302000000-w039_2026030210",  # 1.33 vox
        "20260206000000-w042_2026020613",  # 2.51 vox
        "20260112000000-w043_2026011217",  # 3.81 vox
        "20260115000000-w044_2026011522",  # 10.98 vox
        "20260317000000-w035_2026031718",  # 23.06 vox
        "20260126000000-w045_2026012619",  # 26.70 vox
        "20260219000001-w048_2026021912",  # 27.49 vox
        "20260219000000-w033_2026021913",  # 32.52 vox
        "20260302000001-w050_2026030220",  # 39.43 vox
        "20260203000000-w032_2026020303",  # 43.81 vox
        "20260130000000-w031_2026013019",  # 51.12 vox
        "20260227000000-w052_2026022705",  # 53.65 vox
    }
)
STAGE_A_W040_EXCLUDED_PHERC0139_SEGMENT_IDS: frozenset[str] = frozenset(
    m.split("-", 1)[0] for m in STAGE_A_W040_EXCLUDED_PHERC0139_MESHES
)
# Known HF ink/ & ink_9um aliases that map to excluded <= 60 vox PHerc0139 meshes (w045 -> w029_202601261946,
# w031 -> w030_202601301912). Note: bare w029/w030 are NOT blanket-blocked because 20250108000004-w029 (72.95 vox)
# and 20250108000005-w030 (60.85 vox) are distinct meshes; those still require positive signed-ledger admission.
STAGE_A_W040_EXCLUDED_PHERC0139_ALIASES: frozenset[str] = frozenset(
    {
        "w029_202601261946",
        "pherc0139-w029",
        "w030_202601301912",
    }
)
_STAGE_A_W040_WRAP_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])w0*(?:31|32|33|35|39|40|41|42|43|44|45|48|50|52)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


class TrainingGuardError(ValueError):
    """Raised when a protected, sealed, unadmitted, tampered, or Stage-A excluded asset attempts to enter training."""


def require_strict_bool(value: Any, *, field_name: str) -> bool:
    """Require an exact Python bool (rejects strings like 'false', ints like 1/0, None)."""
    if type(value) is not bool:
        raise TrainingGuardError(
            f"Field {field_name!r} must be an exact JSON boolean (True/False), "
            f"got {type(value).__name__}: {value!r}"
        )
    return value


def normalize_scroll_key(name: str) -> str:
    """Canonical scroll key without zero-padding or punctuation: PHerc0841 -> '841'."""
    if not isinstance(name, str) or not name.strip():
        raise TrainingGuardError(f"Unrecognized scroll identifier (default deny): {name!r}")
    match = _SCROLL_RE.search(name)
    if match is None:
        raise TrainingGuardError(f"Unrecognized scroll identifier (default deny): {name!r}")
    prefix = "PARIS" if match.group(1) else ""
    suffix = (match.group(3) or "").upper()
    return f"{prefix}{int(match.group(2))}{suffix}"


_PROTECTED_KEYS: frozenset[str] = frozenset(normalize_scroll_key(s) for s in PERMANENTLY_PROTECTED_SCROLLS)
_STAGE_A_DEV_KEYS: frozenset[str] = frozenset(normalize_scroll_key(s) for s in STAGE_A_DEV_HOLDOUT_SCROLLS)


def is_stage_a_w040_excluded_pherc0139_segment(segment: str) -> bool:
    """Return True if ``segment`` identifies PHerc0139 w040 or any of its 13 signed <= 60 vox neighbors."""
    seg_low = str(segment).strip().lower()
    if not seg_low:
        return True
    if seg_low in {m.lower() for m in STAGE_A_W040_EXCLUDED_PHERC0139_MESHES}:
        return True
    for seg_id in STAGE_A_W040_EXCLUDED_PHERC0139_SEGMENT_IDS:
        if seg_id in seg_low:
            return True
    for alias in STAGE_A_W040_EXCLUDED_PHERC0139_ALIASES:
        if alias in seg_low:
            return True
    return _STAGE_A_W040_WRAP_TOKEN_RE.search(seg_low) is not None


def assert_scroll_allowed_for_training(
    scroll: str,
    *,
    stage: str = "A",
    segment: str | None = None,
) -> None:
    """Enforce zero-leakage deny rules (protected scrolls, Stage A dev holdouts, all 29 w040 exclusions).

    Note: passing this deny check NEVER admits a real asset by itself; real data loading and fitted
    transforms MUST also pass positive exact-asset admission via ``assert_asset_admitted``.
    """
    if stage not in ("A", "B"):
        raise TrainingGuardError(f"stage must be 'A' or 'B', got {stage!r}")
    key = normalize_scroll_key(scroll)
    if key in _PROTECTED_KEYS:
        raise TrainingGuardError(
            f"Scroll {scroll!r} (key={key}) is permanently protected/sealed/prize-eligible and refused for training."
        )
    if stage == "A":
        if key in _STAGE_A_DEV_KEYS:
            raise TrainingGuardError(
                f"Scroll {scroll!r} is a Stage A held-out dev scroll; excluded from training and transfer fitting."
            )
        if key == "139":
            if segment is None or not str(segment).strip():
                raise TrainingGuardError(
                    "PHerc0139 requires an explicit segment/mesh identifier in Stage A (w040 buffer enforcement)."
                )
            if is_stage_a_w040_excluded_pherc0139_segment(segment):
                raise TrainingGuardError(
                    f"Segment {segment!r} on {scroll!r} is excluded under the signed Stage A w040 <= 60 vox buffer."
                )


# ------------------------------------------------------------------------------------------
# Signed Ed25519 corpus ledger verification & positive exact asset/stage admission
# ------------------------------------------------------------------------------------------


def _ed25519_spki_sha256(public_key: Ed25519PublicKey) -> str:
    der = public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(der).hexdigest()


def _load_json_strict_bytes(raw: bytes, *, source: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise TrainingGuardError(f"Non-standard JSON constant {token!r} in {source}")

    try:
        return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingGuardError(f"Invalid JSON in {source}: {exc}") from exc


@dataclass(frozen=True)
class VerifiedCorpusLedger:
    """Cryptographically verified corpus ledger receipt produced exclusively by ``verify_signed_corpus_ledger``."""

    ledger_path: Path
    ledger_sha256: str
    key_spki_sha256: str
    release_sums_sha256: str | None
    verdict: str
    training_enabled: bool
    admitted_training_assets: tuple[dict[str, Any], ...]
    stage_a_excluded_meshes: frozenset[tuple[str, str]]
    clean_release_blockers: tuple[str, ...]


def verify_signed_corpus_ledger(
    ledger_path: Path | str,
    *,
    expected_key_spki_sha256: str = PINNED_AUDIT_KEY_SPKI_SHA256,
    expected_ledger_sha256: str = PINNED_AUDIT_LEDGER_SHA256,
    expected_release_sums_sha256: str | None = PINNED_AUDIT_RELEASE_SUMS_SHA256,
    public_key_pem: bytes | None = None,
    require_release_manifest: bool = True,
) -> VerifiedCorpusLedger:
    """Verify Ed25519 signatures, independently pinned key/ledger/release digests, and strict boolean fields."""
    req_manifest = require_strict_bool(require_release_manifest, field_name="require_release_manifest")
    path = Path(ledger_path)
    if not path.is_file():
        raise TrainingGuardError(f"Signed corpus ledger not found: {path}")
    sig_path = Path(f"{path}.sig")
    if not sig_path.is_file():
        raise TrainingGuardError(f"Detached Ed25519 ledger signature missing: {sig_path}")

    key_bytes = PINNED_AUDIT_PUBLIC_KEY_PEM if public_key_pem is None else bytes(public_key_pem)
    try:
        pub = serialization.load_pem_public_key(key_bytes)
    except Exception as exc:
        raise TrainingGuardError(f"Failed to parse pinned Ed25519 public key: {exc}") from exc
    if not isinstance(pub, Ed25519PublicKey):
        raise TrainingGuardError("Pinned audit public key must be Ed25519.")

    spki_sha = _ed25519_spki_sha256(pub)
    if not isinstance(expected_key_spki_sha256, str) or spki_sha != expected_key_spki_sha256.strip().lower():
        raise TrainingGuardError(
            f"Ed25519 public key SPKI SHA-256 mismatch: got {spki_sha}, expected {expected_key_spki_sha256!r}"
        )

    # If a sibling AUDIT_PUBLIC_KEY.pem exists, confirm it also matches the independently pinned key.
    sibling_key = path.parent / "AUDIT_PUBLIC_KEY.pem"
    if sibling_key.is_file():
        try:
            sib_pub = serialization.load_pem_public_key(sibling_key.read_bytes())
        except Exception as exc:
            raise TrainingGuardError(f"Invalid sibling AUDIT_PUBLIC_KEY.pem: {exc}") from exc
        if not isinstance(sib_pub, Ed25519PublicKey) or _ed25519_spki_sha256(sib_pub) != spki_sha:
            raise TrainingGuardError("Sibling AUDIT_PUBLIC_KEY.pem does not match independently pinned Ed25519 key.")

    ledger_bytes = path.read_bytes()
    ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()
    if not isinstance(expected_ledger_sha256, str) or ledger_sha != expected_ledger_sha256.strip().lower():
        raise TrainingGuardError(
            f"Ledger SHA-256 mismatch: got {ledger_sha}, expected {expected_ledger_sha256!r}"
        )

    sig_bytes = sig_path.read_bytes()
    if len(sig_bytes) != 64:
        raise TrainingGuardError(f"Ed25519 signature must be 64 bytes, got {len(sig_bytes)}")
    try:
        pub.verify(sig_bytes, ledger_bytes)
    except InvalidSignature as exc:
        raise TrainingGuardError(f"Invalid Ed25519 signature for {path.name}") from exc

    sums_sha: str | None = None
    if req_manifest:
        if not isinstance(expected_release_sums_sha256, str) or len(expected_release_sums_sha256.strip()) != 64:
            raise TrainingGuardError("Pinned release SHA256SUMS digest is required when require_release_manifest=True.")
        sums_path = path.parent / "SHA256SUMS"
        sums_sig_path = path.parent / "SHA256SUMS.sig"
        if not sums_path.is_file() or not sums_sig_path.is_file():
            raise TrainingGuardError(f"Signed release manifest SHA256SUMS(.sig) missing beside {path}")
        sums_bytes = sums_path.read_bytes()
        sums_sha = hashlib.sha256(sums_bytes).hexdigest()
        if sums_sha != expected_release_sums_sha256.strip().lower():
            raise TrainingGuardError(
                f"Release SHA256SUMS digest mismatch: got {sums_sha}, expected {expected_release_sums_sha256!r}"
            )
        sums_sig_bytes = sums_sig_path.read_bytes()
        if len(sums_sig_bytes) != 64:
            raise TrainingGuardError(f"SHA256SUMS.sig must be 64 bytes, got {len(sums_sig_bytes)}")
        try:
            pub.verify(sums_sig_bytes, sums_bytes)
        except InvalidSignature as exc:
            raise TrainingGuardError("Invalid Ed25519 signature for release SHA256SUMS") from exc
        indexed_ledger_digest = None
        for line in sums_bytes.decode("utf-8").splitlines():
            m = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            if m and m.group(2) == path.name:
                indexed_ledger_digest = m.group(1)
                break
        if indexed_ledger_digest != ledger_sha:
            raise TrainingGuardError(
                f"Release SHA256SUMS does not certify {path.name} with verified ledger digest {ledger_sha}"
            )

    data = _load_json_strict_bytes(ledger_bytes, source=str(path))
    if not isinstance(data, dict):
        raise TrainingGuardError("Signed corpus ledger JSON root must be an object.")

    training_enabled = require_strict_bool(data.get("training_enabled"), field_name="training_enabled")
    admitted_raw = data.get("admitted_training_assets")
    if not isinstance(admitted_raw, list):
        raise TrainingGuardError("Signed corpus ledger must contain list field 'admitted_training_assets'.")
    if not training_enabled and len(admitted_raw) > 0:
        raise TrainingGuardError(
            "Inconsistent signed ledger: training_enabled is False but admitted_training_assets is non-empty."
        )

    admitted_clean: list[dict[str, Any]] = []
    for idx, entry in enumerate(admitted_raw):
        if not isinstance(entry, dict):
            raise TrainingGuardError(f"admitted_training_assets[{idx}] must be an object.")
        if "admitted" in entry:
            admitted_flag = require_strict_bool(entry["admitted"], field_name=f"admitted_training_assets[{idx}].admitted")
            if not admitted_flag:
                raise TrainingGuardError(f"admitted_training_assets[{idx}] has admitted=False.")
        admitted_clean.append(dict(entry))

    # Validate candidate_rows strict booleans and extract all signed Stage A w040 exclusions.
    stage_a_excluded: set[tuple[str, str]] = set()
    cand_groups = data.get("candidate_rows")
    if isinstance(cand_groups, dict):
        for src_name, rows in cand_groups.items():
            if not isinstance(rows, list):
                continue
            for r_idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                if "admitted" in row:
                    require_strict_bool(row["admitted"], field_name=f"candidate_rows.{src_name}[{r_idx}].admitted")
                if row.get("w040_screen") == "SAMPLED_PAIR_WITHIN_60" or row.get("stage_A_disposition") == "EXCLUDE_W040_BUFFER":
                    sample_raw = row.get("sample")
                    if isinstance(sample_raw, str):
                        skey = normalize_scroll_key(sample_raw)
                        for id_field in ("mesh", "segment", "label_uri", "surface_key"):
                            val = row.get(id_field)
                            if isinstance(val, str) and val.strip():
                                stage_a_excluded.add((skey, val.strip().lower()))

    blockers_raw = data.get("clean_release_blockers") or []
    blockers = tuple(str(b) for b in blockers_raw) if isinstance(blockers_raw, list) else ()
    verdict = str(data.get("verdict", "UNKNOWN"))

    return VerifiedCorpusLedger(
        ledger_path=path,
        ledger_sha256=ledger_sha,
        key_spki_sha256=spki_sha,
        release_sums_sha256=sums_sha,
        verdict=verdict,
        training_enabled=training_enabled,
        admitted_training_assets=tuple(admitted_clean),
        stage_a_excluded_meshes=frozenset(stage_a_excluded),
        clean_release_blockers=blockers,
    )


def assert_asset_admitted(
    ledger: VerifiedCorpusLedger | None,
    *,
    scroll: str,
    stage: str,
    asset_id: str,
    segment: str | None = None,
    volume: str | None = None,
    mode: str = "registered",
) -> dict[str, Any]:
    """Fail-closed positive asset & stage admission gate for ALL real-data training and fitted transforms.

    Enforces:
    1. Permanent scroll quarantine, Stage A dev holdouts (PHerc0009B/PHerc0814), and all 29 signed w040 exclusions.
    2. Verified Ed25519-signed corpus ledger (no raw dict or unverified path).
    3. Exact ``training_enabled is True`` boolean for BOTH ``registered`` and ``exploratory_ablation`` real runs.
    4. Exact positive match on (scroll, stage, asset_id[, segment][, volume]) in ``admitted_training_assets``.
    """
    if mode not in ("registered", "exploratory_ablation"):
        raise TrainingGuardError(f"Unsupported real-data admission mode: {mode!r}")
    if stage not in ("A", "B"):
        raise TrainingGuardError(f"stage must be 'A' or 'B', got {stage!r}")
    if not isinstance(asset_id, str) or not asset_id.strip():
        raise TrainingGuardError("Exact non-empty asset_id is required for positive real-data admission.")

    seg_check = segment if (isinstance(segment, str) and segment.strip()) else asset_id
    assert_scroll_allowed_for_training(scroll, stage=stage, segment=seg_check)
    scroll_key = normalize_scroll_key(scroll)

    if not isinstance(ledger, VerifiedCorpusLedger):
        raise TrainingGuardError(
            "Positive asset admission requires a VerifiedCorpusLedger verified via verify_signed_corpus_ledger()."
        )
    if require_strict_bool(ledger.training_enabled, field_name="training_enabled") is not True:
        raise TrainingGuardError(
            f"REFUSED ({mode}): Verified ledger {ledger.ledger_path} has training_enabled=False "
            f"(verdict={ledger.verdict}, blockers={list(ledger.clean_release_blockers)})."
        )

    asset_norm = asset_id.strip()
    seg_norm = segment.strip() if isinstance(segment, str) and segment.strip() else None
    if volume is not None:
        if not isinstance(volume, str) or not volume.strip():
            raise TrainingGuardError(f"Explicit volume must be a non-empty string when provided, got {volume!r}")
        vol_norm: str | None = volume.strip()
    else:
        vol_norm = None

    if stage == "A":
        for probe in (asset_norm.lower(), seg_norm.lower() if seg_norm else None):
            if probe and (scroll_key, probe) in ledger.stage_a_excluded_meshes:
                raise TrainingGuardError(
                    f"REFUSED: ({scroll!r}, {probe!r}) is in the signed ledger's Stage A w040 exclusion set."
                )

    for entry in ledger.admitted_training_assets:
        entry_admitted = require_strict_bool(entry.get("admitted", True), field_name="admitted_training_assets.admitted")
        if entry_admitted is not True:
            continue
        entry_sample = entry.get("sample") or entry.get("scroll")
        if not isinstance(entry_sample, str):
            continue
        if normalize_scroll_key(entry_sample) != scroll_key:
            continue
        stages = entry.get("stages")
        if not isinstance(stages, (list, tuple)) or stage not in stages:
            continue
        allowed_modes = entry.get("allowed_modes", ("registered", "exploratory_ablation"))
        if not isinstance(allowed_modes, (list, tuple)) or mode not in allowed_modes:
            continue

        entry_ids = {
            str(entry[k]).strip()
            for k in ("asset_id", "mesh", "label_uri")
            if isinstance(entry.get(k), str) and str(entry[k]).strip()
        }
        if asset_norm not in entry_ids:
            continue
        if seg_norm is not None:
            entry_segs = {
                str(entry[k]).strip()
                for k in ("mesh", "segment", "asset_id")
                if isinstance(entry.get(k), str) and str(entry[k]).strip()
            }
            if entry_segs and seg_norm not in entry_segs:
                continue
        entry_vol = entry.get("volume")
        entry_vol_clean = entry_vol.strip() if isinstance(entry_vol, str) and entry_vol.strip() else None
        entry_uri = str(entry.get("label_uri") or "").strip()
        if vol_norm is not None:
            # Always reject conflicting (or unverified) non-empty CT volume IDs, even on exact URI match.
            if entry_vol_clean is None or vol_norm != entry_vol_clean:
                continue
        elif entry_vol_clean is not None and asset_norm != entry_uri:
            continue
        return dict(entry)

    raise TrainingGuardError(
        f"REFUSED ({mode}): Asset scroll={scroll!r}, stage={stage!r}, asset_id={asset_id!r}, "
        f"segment={segment!r}, volume={volume!r} is NOT positively admitted in verified ledger "
        f"{ledger.ledger_path} (sha256={ledger.ledger_sha256[:12]})."
    )


# ------------------------------------------------------------------------------------------
# Empirically anchored physical feature basis (filter-specific noise floors)
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicalNormConfig:
    """Filter-specific noise floors calibrated on PHerc0139 w040 (raw=48.9, Dn=17.2, Dnn=14.0)."""

    raw_sigma_floor: float = 15.0
    dn_sigma_floor: float = 6.0
    dnn_sigma_floor: float = 5.0
    smooth_sigma_z: float = 0.8
    smooth_sigma_xy: float = 1.0
    support_center: float = 40.0
    support_width: float = 18.0
    clip_sigma: float = 5.0


def robust_floor_normalize(
    field: np.ndarray,
    *,
    sigma_floor: float,
    valid: np.ndarray | None = None,
    clip_sigma: float = 5.0,
) -> np.ndarray:
    """Normalize a 3D field with an explicit noise floor so air voids cannot explode."""
    arr = np.asarray(field, dtype=np.float32)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        if mask.ndim == 2:
            sample = arr[:, mask]
        else:
            sample = arr[mask]
    else:
        sample = arr
    if sample.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    med = float(np.median(sample))
    mad_sigma = float(1.4826 * np.median(np.abs(sample - med)))
    scale = max(mad_sigma, float(sigma_floor))
    out = (arr - med) / scale
    if clip_sigma > 0:
        np.clip(out, -float(clip_sigma), float(clip_sigma), out=out)
    return out.astype(np.float32, copy=False)


def build_physical_channels(
    stack: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    include_derivatives: bool = False,
    norm: PhysicalNormConfig = PhysicalNormConfig(),
) -> np.ndarray:
    """Convert uint8/float32 CT slab [Z, H, W] into physical input channels [C, Z, H, W].

    Always preserves raw floor-normalized intensity and soft interface support.
    When ``include_derivatives=True`` (ablation E3), appends smoothed signed normal
    derivatives ``D_n`` and ``D_nn`` with filter-specific noise floors (Soul §1C).
    """
    arr = np.asarray(stack, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT slab [Z, H, W], got shape {arr.shape}")
    raw_ch = robust_floor_normalize(
        arr, sigma_floor=norm.raw_sigma_floor, valid=valid, clip_sigma=norm.clip_sigma
    )
    # Soft interface/material proximity in [0, 1]; never hard-clips air-side ink fringes.
    support_ch = 1.0 / (1.0 + np.exp(-(arr - norm.support_center) / max(norm.support_width, 1e-3)))
    if valid is not None:
        v2d = np.asarray(valid, dtype=bool)
        raw_ch = np.where(v2d[None, :, :], raw_ch, 0.0)
        support_ch = np.where(v2d[None, :, :], support_ch, 0.0)
    channels = [raw_ch.astype(np.float32), support_ch.astype(np.float32)]

    if include_derivatives:
        sm = ndimage.gaussian_filter(
            arr, sigma=(norm.smooth_sigma_z, norm.smooth_sigma_xy, norm.smooth_sigma_xy), mode="nearest"
        )
        dn = np.gradient(sm, axis=0)
        dnn = np.gradient(dn, axis=0)
        dn_ch = robust_floor_normalize(
            dn, sigma_floor=norm.dn_sigma_floor, valid=valid, clip_sigma=norm.clip_sigma
        )
        dnn_ch = robust_floor_normalize(
            dnn, sigma_floor=norm.dnn_sigma_floor, valid=valid, clip_sigma=norm.clip_sigma
        )
        if valid is not None:
            v2d = np.asarray(valid, dtype=bool)
            dn_ch = np.where(v2d[None, :, :], dn_ch, 0.0)
            dnn_ch = np.where(v2d[None, :, :], dnn_ch, 0.0)
        channels.extend([dn_ch.astype(np.float32), dnn_ch.astype(np.float32)])

    return np.stack(channels, axis=0)


# ------------------------------------------------------------------------------------------
# Single-pass composed 3D geometric sampler (rotation + shear + scale + smooth Z drift)
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GeometricPerturbationSpec:
    """Parameters of a single-pass composed extraction transform."""

    angle_deg: float = 0.0
    shear_deg: float = 0.0
    scale_y: float = 1.0
    scale_x: float = 1.0
    shift_y: float = 0.0
    shift_x: float = 0.0
    z_shift_global: float = 0.0
    z_warp_grid: np.ndarray | None = None  # Low-freq smooth control grid, e.g. (4, 4), in voxels
    order: int = 1


def smooth_z_drift_field(
    shape_hw: tuple[int, int],
    *,
    z_shift_global: float = 0.0,
    z_warp_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Build a smooth 2D normal-drift field d(u, v) in voxels (substrate drift, not crust noise)."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    field = np.full((h, w), float(z_shift_global), dtype=np.float32)
    if z_warp_grid is not None:
        grid = np.asarray(z_warp_grid, dtype=np.float32)
        if grid.ndim != 2 or min(grid.shape) < 2:
            raise ValueError(f"z_warp_grid must be 2D with shape >= (2, 2), got {grid.shape}")
        gy = np.linspace(0.0, grid.shape[0] - 1, h, dtype=np.float32)
        gx = np.linspace(0.0, grid.shape[1] - 1, w, dtype=np.float32)
        yy, xx = np.meshgrid(gy, gx, indexing="ij")
        field = field + ndimage.map_coordinates(grid, [yy, xx], order=3, mode="nearest").astype(np.float32)
    return field


def sample_single_pass_patch(
    slab: np.ndarray,
    *,
    out_shape_zhw: tuple[int, int, int],
    center_yx: tuple[float, float] | None = None,
    spec: GeometricPerturbationSpec = GeometricPerturbationSpec(),
    ink: np.ndarray | None = None,
    supervision: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    base_delta_z: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract a 3D training/eval patch in ONE composed lookup (zero cascaded resampling blur).

    For sampling shift ``d(u, v)`` where ``X_d(u, v, z) = X(u', v', z + d(u, v))``, the signed
    physical interface offset obeys exact equivariance ``delta_z_out = delta_z_in - d(u, v)``
    (Soul §3E). Voxels whose source coordinates fall outside ``slab`` or ``valid`` are marked
    invalid in ``out_valid`` rather than silently treated as valid papyrus.
    """
    vol = np.asarray(slab, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D slab [Z, H, W], got {vol.shape}")
    in_z, in_h, in_w = vol.shape
    out_z, out_h, out_w = (int(v) for v in out_shape_zhw)
    if out_z > in_z:
        raise ValueError(f"Requested output depth {out_z} exceeds source halo depth {in_z}")

    cy_in, cx_in = (
        ((in_h - 1) / 2.0, (in_w - 1) / 2.0) if center_yx is None else (float(center_yx[0]), float(center_yx[1]))
    )
    cy_out, cx_out = (out_h - 1) / 2.0, (out_w - 1) / 2.0

    # Target -> source 2D inverse affine around patch center
    rad = math.radians(float(spec.angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    shear = np.array([[1.0, 0.0], [math.tan(math.radians(float(spec.shear_deg))), 1.0]], dtype=np.float64)
    scale = np.array([[float(spec.scale_y), 0.0], [0.0, float(spec.scale_x)]], dtype=np.float64)
    fwd_mat = rot @ shear @ scale
    inv_mat = np.linalg.inv(fwd_mat)

    oy = np.arange(out_h, dtype=np.float64) - cy_out
    ox = np.arange(out_w, dtype=np.float64) - cx_out
    yy, xx = np.meshgrid(oy, ox, indexing="ij")
    src_y = inv_mat[0, 0] * yy + inv_mat[0, 1] * xx + cy_in + float(spec.shift_y)
    src_x = inv_mat[1, 0] * yy + inv_mat[1, 1] * xx + cx_in + float(spec.shift_x)

    # Smooth Z drift d(u, v)
    drift_z = smooth_z_drift_field((out_h, out_w), z_shift_global=spec.z_shift_global, z_warp_grid=spec.z_warp_grid)
    z_center_in = (in_z - 1) / 2.0
    z_rel_out = np.arange(out_z, dtype=np.float64) - (out_z - 1) / 2.0
    src_z = z_center_in + z_rel_out[:, None, None] + drift_z[None, :, :]

    # Strict geometric bounds check (never silently pad outside Z halo or XY bounds)
    in_bounds_xy = (src_y >= 0.0) & (src_y <= in_h - 1.0) & (src_x >= 0.0) & (src_x <= in_w - 1.0)
    in_bounds_z = (src_z[0] >= 0.0) & (src_z[-1] <= in_z - 1.0)
    out_valid = in_bounds_xy & in_bounds_z

    if valid is not None:
        v_src = np.asarray(valid, dtype=np.float32)
        v_samp = ndimage.map_coordinates(v_src, [src_y, src_x], order=1, mode="constant", cval=0.0)
        out_valid &= v_samp >= 0.999

    coords_3d = np.array(
        [
            src_z,
            np.broadcast_to(src_y[None, :, :], (out_z, out_h, out_w)),
            np.broadcast_to(src_x[None, :, :], (out_z, out_h, out_w)),
        ],
        dtype=np.float64,
    )
    warped_vol = ndimage.map_coordinates(vol, coords_3d, order=int(spec.order), mode="constant", cval=0.0).astype(
        np.float32
    )
    warped_vol[:, ~out_valid] = 0.0

    # Exact delta_z equivariance: delta_z_d = delta_z_in - d(u, v)
    if base_delta_z is None:
        dz_in_warped = np.zeros((out_h, out_w), dtype=np.float32)
    else:
        dz_in_warped = ndimage.map_coordinates(
            np.asarray(base_delta_z, dtype=np.float32), [src_y, src_x], order=1, mode="nearest"
        ).astype(np.float32)
    delta_z_target = (dz_in_warped - drift_z).astype(np.float32)

    result: dict[str, Any] = {
        "slab": warped_vol,
        "valid": out_valid,
        "delta_z": delta_z_target,
        "drift_z": drift_z,
        "jacobian_inv": inv_mat.astype(np.float32),
    }
    if ink is not None:
        ink_arr = np.asarray(ink, dtype=np.float32)
        if ink_arr.shape != (in_h, in_w):
            raise ValueError(f"Expected 2D ink mask of shape {(in_h, in_w)}, got {ink_arr.shape}")
        ink_w = ndimage.map_coordinates(ink_arr, [src_y, src_x], order=0, mode="constant", cval=0.0)
        result["ink"] = (ink_w > 0.5) & out_valid
    if supervision is not None:
        sup_arr = np.asarray(supervision, dtype=np.float32)
        if sup_arr.shape != (in_h, in_w):
            raise ValueError(f"Expected 2D supervision mask of shape {(in_h, in_w)}, got {sup_arr.shape}")
        sup_w = ndimage.map_coordinates(sup_arr, [src_y, src_x], order=0, mode="constant", cval=0.0)
        result["supervision"] = (sup_w > 0.5) & out_valid
    return result


# ------------------------------------------------------------------------------------------
# Transformation-consistent dual-face reversal (Soul §2A — NO blanket rev -> 0!)
# ------------------------------------------------------------------------------------------


def reverse_depth_consistent(
    slab: np.ndarray,
    *,
    delta_z: np.ndarray,
    ink_front: np.ndarray,
    sup_front: np.ndarray,
    ink_back: np.ndarray | None = None,
    sup_back: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Depth-reversal transform ``(RX)(u, v, z) = X(u, v, -z)`` preserving physical semantics.

    Swaps front/back face labels and negates ``delta_z`` rather than assigning blanket ``y = 0``
    to the reversed stack. Unknown opposite-face pixels stay masked (``sup = False``).
    """
    h, w = ink_front.shape
    ib = np.zeros((h, w), dtype=bool) if ink_back is None else np.asarray(ink_back, dtype=bool).copy()
    sb = np.zeros((h, w), dtype=bool) if sup_back is None else np.asarray(sup_back, dtype=bool).copy()
    return {
        "slab": np.ascontiguousarray(slab[::-1]),
        "delta_z": -np.asarray(delta_z, dtype=np.float32),
        "ink_front": ib,
        "sup_front": sb,
        "ink_back": np.asarray(ink_front, dtype=bool).copy(),
        "sup_back": np.asarray(sup_front, dtype=bool).copy(),
    }


# ------------------------------------------------------------------------------------------
# Evaluation-only diagnostics: Multivariate Common-Phase IAAFT, Wrap Ablation, Context Swap
# ------------------------------------------------------------------------------------------


def multivariate_common_phase_iaaft(
    slab: np.ndarray,
    *,
    seed: int,
    iterations: int = 10,
) -> tuple[np.ndarray, dict[str, float]]:
    """Stationary interior multivariate common-phase IAAFT surrogate (EVALUATION ONLY).

    Applies one Hermitian-symmetric random phase increment ``F'_z(k) = F_z(k) exp(i phi(k))``
    shared across all Z slices, then alternates per-slice exact rank-matching with common-phase
    spectral projection. Preserves exact per-Z marginal histograms (zero_share, median, MAD,
    p01, p99) and cross-depth phase relationships while destroying coherent letter geometry.
    """
    vol = np.asarray(slab, dtype=np.float64)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D slab [Z, H, W], got {vol.shape}")
    z_dim, h, w = vol.shape
    rng = np.random.default_rng(int(seed))
    noise_f = np.fft.rfft2(rng.standard_normal((h, w)))
    u = noise_f / np.maximum(np.abs(noise_f), 1e-12)
    u[0, 0] = 1.0 + 0.0j
    if h % 2 == 0:
        u[h // 2, 0] = 1.0 + 0.0j
    if w % 2 == 0:
        u[0, w // 2] = 1.0 + 0.0j
    if h % 2 == 0 and w % 2 == 0:
        u[h // 2, w // 2] = 1.0 + 0.0j

    orig_f = np.fft.rfft2(vol, axes=(-2, -1))
    sur = np.fft.irfft2(orig_f * u[None, :, :], s=(h, w), axes=(-2, -1))

    sorted_vals = np.sort(vol.reshape(z_dim, -1), axis=1)
    row_idx = np.arange(z_dim)[:, None]
    for _ in range(max(int(iterations), 0)):
        flat = sur.reshape(z_dim, -1)
        order = np.argsort(flat, axis=1, kind="stable")
        matched = np.empty_like(flat)
        matched[row_idx, order] = sorted_vals
        sur_m = matched.reshape(z_dim, h, w)
        fm = np.fft.rfft2(sur_m, axes=(-2, -1))
        cross = np.sum(np.conj(orig_f) * fm, axis=0)
        u_proj = cross / np.maximum(np.abs(cross), 1e-12)
        u_proj[0, 0] = 1.0 + 0.0j
        if h % 2 == 0:
            u_proj[h // 2, 0] = np.sign(u_proj[h // 2, 0].real) or 1.0
        if w % 2 == 0:
            u_proj[0, w // 2] = np.sign(u_proj[0, w // 2].real) or 1.0
        if h % 2 == 0 and w % 2 == 0:
            u_proj[h // 2, w // 2] = np.sign(u_proj[h // 2, w // 2].real) or 1.0
        sur = np.fft.irfft2(orig_f * u_proj[None, :, :], s=(h, w), axes=(-2, -1))

    if iterations > 0:
        flat = sur.reshape(z_dim, -1)
        order = np.argsort(flat, axis=1, kind="stable")
        matched = np.empty_like(flat)
        matched[row_idx, order] = sorted_vals
        sur = matched.reshape(z_dim, h, w)

    sur_f = np.abs(np.fft.rfft2(sur, axes=(-2, -1)))
    orig_mag = np.abs(orig_f)
    rel_amp_err = float(np.linalg.norm(sur_f - orig_mag) / max(float(np.linalg.norm(orig_mag)), 1e-12))
    corr_mid = float(np.corrcoef(vol[z_dim // 2].ravel(), sur[z_dim // 2].ravel())[0, 1]) if vol.std() > 0 else 0.0
    out = sur.astype(np.float32)
    return out, {
        "rel_amplitude_error": round(rel_amp_err, 6),
        "mid_slice_pearson_r": round(corr_mid, 6),
        "zero_share_orig": round(float(np.mean(vol == 0)), 6),
        "zero_share_surrogate": round(float(np.mean(out == 0)), 6),
        "neg_share_surrogate": round(float(np.mean(out < 0)), 6),
    }


def ablate_neighbor_wraps(
    slab: np.ndarray,
    *,
    keep_half_width: int = 4,
    mode: str = "roll_xy",
    seed: int = 0,
) -> np.ndarray:
    """Hold central target-sheet planes ``[zc - w, zc + w]`` bit-exact while perturbing outer wraps.

    Used to test Soul's neighboring-wrap association audit (§5): a detector whose center-sheet
    prediction shifts strongly under outer-wrap perturbation is leaking adjacent-wrap ink.
    """
    arr = np.asarray(slab).copy()
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D slab [Z, H, W], got {arr.shape}")
    z_dim, h, w = arr.shape
    zc = z_dim // 2
    lo, hi = max(0, zc - int(keep_half_width)), min(z_dim - 1, zc + int(keep_half_width))
    rng = np.random.default_rng(int(seed))
    dy = int(rng.integers(max(1, h // 4), max(2, 3 * h // 4)))
    dx = int(rng.integers(max(1, w // 4), max(2, 3 * w // 4)))
    for z in range(z_dim):
        if lo <= z <= hi:
            continue
        if mode == "roll_xy":
            arr[z] = np.roll(np.roll(arr[z], dy, axis=0), dx, axis=1)
        elif mode == "slice_median":
            arr[z] = np.median(arr[z])
        else:
            raise ValueError(f"Unknown wrap ablation mode: {mode!r}")
    return arr


def context_intervention_patch(
    target_slab: np.ndarray,
    exterior_slab: np.ndarray,
    *,
    center_box_px: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold central ``center_box_px`` CT evidence bit-exact while swapping distant context.

    Returns ``(mixed_slab, center_mask)`` for auditing contextual letter hallucination (Soul §2F/§4D).
    """
    a = np.asarray(target_slab)
    b = np.asarray(exterior_slab)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Expected equal 3D shapes, got {a.shape} vs {b.shape}")
    _, h, w = a.shape
    box = min(int(center_box_px), h, w)
    y0, x0 = (h - box) // 2, (w - box) // 2
    mask = np.zeros((h, w), dtype=bool)
    mask[y0 : y0 + box, x0 : x0 + box] = True
    mixed = b.copy()
    mixed[:, mask] = a[:, mask]
    return mixed, mask


# ------------------------------------------------------------------------------------------
# Conservative 3D continuous-surface + context-envelope clearance check (Astra Blocker #2)
# ------------------------------------------------------------------------------------------


def conservative_context_clearance(
    candidate_pts_xyz: np.ndarray,
    protected_pts_xyz: np.ndarray,
    *,
    max_quad_half_diag_vox: float = 15.0,
    context_radius_vox: float = 275.0,
    z_halo_vox: float = 15.0,
    registration_uncertainty_vox: float = 30.0,
) -> dict[str, Any]:
    """Conservative 3D envelope clearance between a candidate donor mesh and a protected surface.

    Distinguishes a simple nearest-node exclusion screen from conservative continuous-surface
    clearance that accounts for quad interpolation span, rotated input context radius
    (e.g., 384 px tile -> ~272 vox diagonal half-width), Z-halo depth, and cross-scan
    registration uncertainty (e.g., 30 native px per Reader-v2 alignment tolerance).
    """
    from scipy.spatial import cKDTree

    cand = np.asarray(candidate_pts_xyz, dtype=np.float32).reshape(-1, 3)
    prot = np.asarray(protected_pts_xyz, dtype=np.float32).reshape(-1, 3)
    if cand.size == 0 or prot.size == 0:
        raise ValueError("Candidate and protected point sets must be non-empty")

    required_margin = float(
        2.0 * max_quad_half_diag_vox + context_radius_vox + z_halo_vox + registration_uncertainty_vox
    )
    tree = cKDTree(prot)
    dists, _ = tree.query(cand, k=1, workers=-1)
    min_d = float(dists.min())
    return {
        "min_node_distance_vox": round(min_d, 3),
        "p05_node_distance_vox": round(float(np.percentile(dists, 5)), 3),
        "required_conservative_margin_vox": round(required_margin, 3),
        "share_within_conservative_margin": round(float((dists <= required_margin).mean()), 6),
        "conservative_envelope_clear": bool(min_d > required_margin),
        "components_vox": {
            "two_sided_quad_half_diag": round(2.0 * max_quad_half_diag_vox, 3),
            "context_radius": round(float(context_radius_vox), 3),
            "z_halo": round(float(z_halo_vox), 3),
            "registration_uncertainty": round(float(registration_uncertainty_vox), 3),
        },
    }
