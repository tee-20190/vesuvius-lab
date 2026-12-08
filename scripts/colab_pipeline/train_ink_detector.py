"""Track A Cross-Scroll Ink Detector Trainer with Hard-Negative Mining & Anti-Silent-Drift Receipts.

Production PyTorch fine-tuning / training script for Google Colab Pro+ (L4 / A100) and local CPU
smoke-testing (via ``D:\\vesuvius_data`` cached CPU PyTorch + ``vesuvius-lab torch-env``).

Key capabilities:
- Drop-in ``Local3DStem2DUNet`` (``vesuvius_unet_3d_stem_2d``) training & checkpoint export 100%
  compatible with ``vesuvius_lab.villa_reader.load_flat_model`` (``weights_only=True`` safe).
- Programmatic holdout / rescan / eligible-scroll guards that ALWAYS refuse:
    * ``PHerc1447`` (sealed holdout) and ``PHerc0841`` (final quantitative evaluation holdout)
    * ``PHerc0846A`` / ``PHerc0846B`` in training (keeps ``PHerc0846B`` strictly unseen for eval)
    * ``2.4 um`` non-prize rescans (``20260319130212``, ``20260319102732``) & non-native CT inputs
    * ANY First Letters eligible scroll in positive training labels
- Hard-negative mining directly from Wave-1 (and pluggable Wave-2+) blind-rejected Gate-2 FP
  windows (``PHerc1203`` + ``PHerc0813``) with mesh-disjoint train/val splits and online top-k
  hard-example mining (OHEM) loss.
- Reversed-depth suppression & polarity-contrast margin loss so symmetric papyrus cracks/fibers
  and depth-agnostic artifacts are penalized directly.
- Multi-scale physical voxel augmentation (``7.91-9.36 um``), continuous single-pass affine
  rotation/shear + D4 dihedral, z-jitter, and z-snapped surface slab augmentation.
- Mandatory machine-readable ``training_receipt.json`` logging resolved hyperparameters,
  trainable/frozen parameter inventories, post-step weight-update proof (zero accidental freezing),
  dataset manifest SHA-256, init & exported checkpoint SHA-256, and raw un-censored cross-scroll
  evaluation against stock ``reader_v3`` and ``argus_v3_ik_clean``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import diverse_models as dm
from vesuvius_lab import flat_inference as fi
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import metrics, prizes, storage, tifxyz
from vesuvius_lab import models_3d as m3
from vesuvius_lab import stress_bench as sb
from vesuvius_lab import surface_growth as sg
from vesuvius_lab import villa_reader as vr

REPO_ROOT = Path(__file__).resolve().parents[2]
S3_ANON = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}
PHERC0846B_VOLUME_URI = (
    "s3://vesuvius-challenge-open-data/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0"
)

# Holdout-clean external checkpoint specs (automatically defer to villa_reader.CHECKPOINT_SPECS when present)
READER_V4_SHA256 = "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"
READER_V4_URL = (
    "https://huggingface.co/domenicor046/reader-v4/resolve/"
    "56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth"
)
READER_V4_RELPATH = Path(
    "checkpoints/domenicor046--reader-v4/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth"
)

V8IN_SHA256 = "3b94548d7f9ba9f99bc4b0ad8cafcec6d42585c06304e1bd11e47b5d0f88c4cd"
V8IN_URL = (
    "https://huggingface.co/YoussefMoNader/ink-8um-v8in/resolve/"
    "d89166b41a3f5fad7749b3d7c0fdd1bd3695d844/model.safetensors"
)
V8IN_RELPATH = Path(
    "checkpoints/YoussefMoNader--ink-8um-v8in/d89166b41a3f5fad7749b3d7c0fdd1bd3695d844/model.safetensors"
)

EXTRA_CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "reader_v4": {
        "family": "unet",
        "sha256": READER_V4_SHA256,
        "url": READER_V4_URL,
        "relpath": READER_V4_RELPATH,
        "filename": "reader-v4.pth",
    },
    "ink_8um_v8in": {
        "family": "v8in",
        "sha256": V8IN_SHA256,
        "url": V8IN_URL,
        "relpath": V8IN_RELPATH,
        "filename": "ink-8um-v8in-model.safetensors",
    },
}

# ------------------------------------------------------------------------------------------
# Non-negotiable holdout, rescan, and eligibility guards
# ------------------------------------------------------------------------------------------

FORBIDDEN_EVERYWHERE_SCROLLS: dict[str, str] = {
    "PHerc1447": "sealed holdout — zero reads, zero training, zero evaluation",
    "PHerc0841": "reserved strictly for final quantitative evaluation — zero tuning/training/selection",
}

FORBIDDEN_TRAINING_SCROLLS: dict[str, str] = {
    "PHerc0846A": "awarded First Letters scroll — excluded from training",
    "PHerc0846B": "unseen known-answer evaluation anchor — zero training overlap",
}

FORBIDDEN_RESCAN_VOLUMES: dict[str, str] = {
    "20260319130212": "PHerc1203 2.4 um non-prize rescan",
    "20260319102732": "PHerc0846A 2.4 um non-prize rescan",
}

FORBIDDEN_CT_RES_PATTERNS = (
    re.compile(r"(?<![0-9])2\.40?[0-9]?um", re.IGNORECASE),
    re.compile(r"(?<![0-9])2\.39[0-9]?um", re.IGNORECASE),
    re.compile(r"(?<![0-9])2\.215um", re.IGNORECASE),
    re.compile(r"(?<![0-9])1\.129um", re.IGNORECASE),
)

_POOLABLE_2P4UM_PATTERN = re.compile(r"(?<![0-9])2\.(?:40?[0-9]?|39[0-9]?)um", re.IGNORECASE)
_NEVER_POOLABLE_CT_RES_PATTERNS = (
    re.compile(r"(?<![0-9])2\.215um", re.IGNORECASE),
    re.compile(r"(?<![0-9])1\.129um", re.IGNORECASE),
)

# Non-prize, already-read scrolls permitted to materialize ~9.6 um isotropic stacks
# from public 2.4 um OME-Zarrs via exact villa level2-zmean4-21slice-v1 pooling
# (XY pyramid level 2 + centered 4x Z mean-pooling).
POOLED_ISOTROPIC_DONOR_SCROLLS: frozenset[str] = frozenset(
    {"PHercParis4", "PHerc1667", "PHerc0139", "PHerc0814", "PHerc0009B"}
)
POOLED_ISOTROPIC_DONOR_KEYS: frozenset[str] = frozenset(
    k for k in (sb.scroll_key(s) for s in POOLED_ISOTROPIC_DONOR_SCROLLS) if k is not None
)

FIRST_LETTERS_ELIGIBLE_KEYS: frozenset[str] = frozenset(
    k for k in (sb.scroll_key(s) for s in prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES) if k is not None
)
GRAND_PRIZE_ELIGIBLE_KEYS: frozenset[str] = frozenset(
    k for k in (sb.scroll_key(s) for s in prizes.GRAND_PRIZE_ELIGIBLE_VOLUMES) if k is not None
)

# Additional protected OOD / zero-shot / Grand Prize anchors from CLEAN_TRAIN_CORPUS_v1
PROTECTED_ANCHOR_SCROLLS: dict[str, str] = {
    "PHerc0211": "Grand Prize / OOD anchor — excluded from positive training",
    "PHerc0306B": "OOD evaluation anchor — excluded from positive training",
    "PHerc0343": "zero-shot evaluation anchor — excluded from positive training",
    "PHerc0343P": "fragment of PHerc0343 protected family — excluded from positive training",
}

# Promoted / high-priority blind-review leads that must NEVER be admitted as hard negatives
PROTECTED_LEAD_PATCH_PATTERNS: dict[str, str] = {
    "PHerc0813_ct17": "Wave-6 2-family PROMOTE_TO_FORMAL_CANDIDATE (2+2) — NEVER admit as hard negative",
    "PHerc0826_ct17": "Wave-6/8/9 promoted spotlight (2+2) — NEVER admit as hard negative",
    "PHerc0826_sc26": "Wave-9/10 spotlight lead (1+2, 14/15 Gate-2) — NEVER admit as hard negative",
    "PHerc0191_hero02": "Wave-11 2-family PROMOTE_TO_FORMAL_CANDIDATE (2+2) — NEVER admit as hard negative",
    "PHerc0257_hero01": "Wave-12 Cluster A 2-family PROMOTE_TO_FORMAL_CANDIDATE (2+2) — NEVER admit as hard negative",
    "PHerc0257_sc09": "Wave-12 Cluster A 2-family PROMOTE_TO_FORMAL_CANDIDATE (2+2) — NEVER admit as hard negative",
}

DEFAULT_MIN_HARDNEG_DISTANCE_MM = 3.0

# Anchor Wave-1 validation meshes so multi-pack v2 runs stay comparable with v1
DEFAULT_HARDNEG_VAL_MESHES: frozenset[str] = frozenset(
    {
        "auto_grown_20251005230830031",
        "PHerc0813_z6800_f70",
    }
)


def _matches_patch_pattern(texts: Sequence[str], pattern: str) -> bool:
    needle = str(pattern).strip().lower()
    if not needle:
        return False
    return any(needle in str(txt).lower() for txt in texts if txt)


class TrainingGuardError(ValueError):
    """Raised when a dataset, scroll, volume, or training configuration violates project guards."""


def validate_checkpoint_firewall(
    checkpoint_spec: str,
    *,
    extra_texts: Sequence[str] = (),
    expected_sha256: str | None = None,
) -> None:
    """Hard Holdout Checkpoint Firewall — refuses PHerc0841 / PHerc1447-trained checkpoints & contaminated DinoVol everywhere."""
    try:
        sb.validate_checkpoint_firewall(
            checkpoint_spec,
            extra_texts=extra_texts,
            expected_sha256=expected_sha256,
        )
    except sb.StressError as exc:
        raise TrainingGuardError(str(exc)) from exc
    try:
        m3.validate_dinovol_backbone_firewall(
            checkpoint_spec,
            expected_sha256=expected_sha256,
            extra_texts=extra_texts,
        )
    except ValueError as exc:
        raise TrainingGuardError(str(exc)) from exc


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


_HOLDOUT_FIREWALL: fw.HoldoutFirewall | None = None
_VOLUME_ID_RE = re.compile(r"(?<!\d)(\d{14})(?!\d)")


def _get_holdout_firewall() -> fw.HoldoutFirewall:
    global _HOLDOUT_FIREWALL
    if _HOLDOUT_FIREWALL is None:
        _HOLDOUT_FIREWALL = fw.HoldoutFirewall()
    return _HOLDOUT_FIREWALL


def validate_source_guards(
    *,
    scroll: str,
    role: str,
    surface_volume_uri: str = "",
    labels_uri: str = "",
    extra_texts: Sequence[str] = (),
    excluded_hardneg_scrolls: frozenset[str] = frozenset(),
    excluded_patches: Sequence[str] = (),
    scan_type: str = "",
    surface_volume_level: str = "0",
    z_pool_factor: int = 1,
    z_target_slices: int | None = None,
    z_lo: int | None = None,
    z_hi: int | None = None,
    volume_id: str | None = None,
    halo_voxels: int = 0,
) -> None:
    """Enforce holdout, rescan, unseen-anchor, protected-lead, and First Letters overlap guards.

    Wired directly to ``vesuvius_lab.ink3d_firewall.HoldoutFirewall`` so sealed scrolls,
    whole-scroll blind control exclusions, and GP top-third z-bounds (when ``z_lo``/``z_hi`` are
    provided) cannot bypass the central firewall.

    ``role`` must be one of ``"positive_train"``, ``"positive_val"``, ``"hard_neg_train"``,
    ``"hard_neg_val"``, or ``"unseen_eval_anchor"``.
    """
    valid_roles = {"positive_train", "positive_val", "hard_neg_train", "hard_neg_val", "unseen_eval_anchor"}
    if role not in valid_roles:
        raise TrainingGuardError(f"unknown source role {role!r}; expected one of {sorted(valid_roles)}")

    all_texts = [scroll, surface_volume_uri, labels_uri, *extra_texts]
    named_keys: set[str] = set()
    for txt in all_texts:
        if txt:
            named_keys |= sb.scrolls_named(str(txt))
    primary_key = sb.scroll_key(scroll)
    if primary_key is None:
        raise TrainingGuardError(f"cannot parse canonical scroll id from {scroll!r}")
    named_keys.add(primary_key)

    firewall = _get_holdout_firewall()
    fw_sealed_by_key = {sb.scroll_key(s): s for s in fw.SEALED_SCROLLS if sb.scroll_key(s)}
    fw_whole_excl_by_key = {
        sb.scroll_key(s): s for s in fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS if sb.scroll_key(s)
    }
    fw_gp_by_key = {sb.scroll_key(s): s for s in firewall.gp_volumes if sb.scroll_key(s)}

    # 1. Refused everywhere (PHerc1447, PHerc0841) + ink3d_firewall.assert_not_sealed
    forbidden_everywhere = {sb.scroll_key(k): (k, v) for k, v in FORBIDDEN_EVERYWHERE_SCROLLS.items()}
    for key in sorted(named_keys):
        if key in fw_sealed_by_key:
            canon_sealed = fw_sealed_by_key[key]
            try:
                firewall.assert_not_sealed(canon_sealed, context=f"train_ink_detector ({role})")
            except fw.HoldoutViolationError as exc:
                if key in forbidden_everywhere:
                    name, reason = forbidden_everywhere[key]
                    raise TrainingGuardError(
                        f"REFUSED ({role}): {name} is forbidden everywhere ({reason}; {exc})"
                    ) from exc
                raise TrainingGuardError(f"REFUSED ({role}): {exc}") from exc
        if key in forbidden_everywhere:
            name, reason = forbidden_everywhere[key]
            raise TrainingGuardError(f"REFUSED ({role}): {name} is forbidden everywhere ({reason})")
    try:
        firewall.assert_not_sealed(scroll, context=f"train_ink_detector ({role})")
    except fw.HoldoutViolationError as exc:
        raise TrainingGuardError(f"REFUSED ({role}): {exc}") from exc

    # 2. Refused 2.4 um rescan volume IDs anywhere in URIs/metadata
    for txt in all_texts:
        for vol_id, reason in FORBIDDEN_RESCAN_VOLUMES.items():
            if vol_id in str(txt):
                raise TrainingGuardError(f"REFUSED ({role}): volume {vol_id} ({reason}) detected in {txt!r}")

    # 3. Refused higher-resolution CT surface-volume inputs (2.4 um / 2.215 um / 1.129 um),
    # with one strictly guarded exception: exact villa 4x isotropic pooling (level 2 XY + 4x Z mean-pool)
    # on explicitly allowlisted non-prize, already-read 2.4 um donor scrolls.
    if surface_volume_uri:
        for pat in _NEVER_POOLABLE_CT_RES_PATTERNS:
            if pat.search(surface_volume_uri):
                raise TrainingGuardError(
                    f"REFUSED ({role}): high-res non-native CT surface_volume_uri {surface_volume_uri!r} is forbidden"
                )
        if _POOLABLE_2P4UM_PATTERN.search(surface_volume_uri):
            valid_pooled_2p4 = (
                role in {"positive_train", "positive_val"}
                and str(scan_type).strip().lower() == "pooled"
                and str(surface_volume_level).strip() == "2"
                and int(z_pool_factor) == 4
                and (z_target_slices is None or (17 <= int(z_target_slices) <= 27))
                and primary_key in POOLED_ISOTROPIC_DONOR_KEYS
                and named_keys.issubset(POOLED_ISOTROPIC_DONOR_KEYS)
                and not (named_keys & FIRST_LETTERS_ELIGIBLE_KEYS)
                and not (named_keys & GRAND_PRIZE_ELIGIBLE_KEYS)
            )
            if not valid_pooled_2p4:
                raise TrainingGuardError(
                    f"REFUSED ({role}): high-res non-native CT surface_volume_uri {surface_volume_uri!r} is forbidden "
                    f"(only allowlisted non-prize scrolls with scan_type='pooled', surface_volume_level='2', "
                    f"z_pool_factor=4, and 17<=z_target_slices<=27 may pool 2.4 um OME-Zarrs to ~9.6 um isotropic)"
                )

    # 4. PHerc0846A / PHerc0846B strictly excluded from training (positive or hard-negative)
    if role in {"positive_train", "hard_neg_train"}:
        forbidden_train = {sb.scroll_key(k): (k, v) for k, v in FORBIDDEN_TRAINING_SCROLLS.items()}
        for key in sorted(named_keys):
            if key in forbidden_train:
                name, reason = forbidden_train[key]
                raise TrainingGuardError(f"REFUSED ({role}): {name} cannot appear in training ({reason})")

    # 5. ZERO positive training overlap with ANY First Letters / Grand Prize eligible scroll or protected anchor
    if role == "positive_train":
        hit = sorted(named_keys & FIRST_LETTERS_ELIGIBLE_KEYS)
        if hit:
            raise TrainingGuardError(
                f"REFUSED ({role}): First Letters eligible scroll(s) {hit} cannot be used for positive training"
            )
        gp_hit = sorted(named_keys & GRAND_PRIZE_ELIGIBLE_KEYS)
        if gp_hit:
            raise TrainingGuardError(
                f"REFUSED ({role}): Grand Prize eligible scroll(s) {gp_hit} cannot be used for positive training"
            )
        protected_anchors = {sb.scroll_key(k): (k, v) for k, v in PROTECTED_ANCHOR_SCROLLS.items()}
        for key in sorted(named_keys):
            if key in protected_anchors:
                name, reason = protected_anchors[key]
                raise TrainingGuardError(f"REFUSED ({role}): {name} cannot be used for positive training ({reason})")

    # 5b. ink3d_firewall WHOLE_SCROLL_CONTROL_EXCLUSIONS enforced across ALL training roles (incl. hard_neg_train)
    if role in {"positive_train", "hard_neg_train"}:
        for key in sorted(named_keys):
            if key in fw_whole_excl_by_key:
                canon_excl = fw_whole_excl_by_key[key]
                raise TrainingGuardError(
                    f"REFUSED ({role}): {canon_excl} is in ink3d_firewall.WHOLE_SCROLL_CONTROL_EXCLUSIONS "
                    "(cannot appear in training or hard-negative mining)"
                )

    # 5c. GP-13 top-third reserve & canonical volume enforcement via ink3d_firewall when z_lo/z_hi are provided
    if z_lo is not None or z_hi is not None:
        if z_lo is None or z_hi is None:
            raise TrainingGuardError(f"REFUSED ({role}): both z_lo and z_hi must be provided together")
        resolved_vol = str(volume_id).strip() if volume_id is not None and str(volume_id).strip() else None
        if resolved_vol is None and surface_volume_uri:
            m_vid = _VOLUME_ID_RE.search(surface_volume_uri)
            if m_vid is not None:
                resolved_vol = m_vid.group(1)
        canon_primary = fw_gp_by_key.get(primary_key, scroll)
        try:
            if role in {"positive_train", "hard_neg_train"}:
                firewall.assert_training_box_allowed(
                    canon_primary,
                    int(z_lo),
                    int(z_hi),
                    volume_id=resolved_vol,
                    allow_gp_lower=(role == "hard_neg_train"),
                    allow_pherc1447_lower=False,
                    halo_voxels=int(halo_voxels),
                )
            elif canon_primary in firewall.gp_volumes:
                eff_vol = resolved_vol or firewall.gp_volumes[canon_primary].listed_volume_id
                firewall.assert_outside_reserved_top_third(
                    canon_primary,
                    int(z_lo),
                    int(z_hi),
                    volume_id=eff_vol,
                    halo_voxels=int(halo_voxels),
                    context=f"train_ink_detector ({role})",
                )
        except fw.HoldoutViolationError as exc:
            raise TrainingGuardError(f"REFUSED ({role}): {exc}") from exc

    # 6. Optional leave-scroll-out exclusion for hard negatives (e.g. before formal prize submission)
    if role == "hard_neg_train" and excluded_hardneg_scrolls:
        excluded_keys = {sb.scroll_key(s) for s in excluded_hardneg_scrolls if sb.scroll_key(s)}
        hit = sorted(named_keys & excluded_keys)
        if hit:
            raise TrainingGuardError(
                f"REFUSED ({role}): scroll(s) {hit} excluded via --exclude-hardneg-scrolls"
            )

    # 7. Promoted/spotlight leads and explicit --exclude-patch guards are NEVER admitted as hard negatives
    if role in {"hard_neg_train", "hard_neg_val"}:
        for pat, reason in PROTECTED_LEAD_PATCH_PATTERNS.items():
            if _matches_patch_pattern(all_texts, pat):
                raise TrainingGuardError(
                    f"REFUSED ({role}): protected lead patch {pat!r} cannot be admitted as hard negative ({reason})"
                )
        for pat in excluded_patches:
            if _matches_patch_pattern(all_texts, pat):
                raise TrainingGuardError(
                    f"REFUSED ({role}): patch pattern {pat!r} excluded via --exclude-patch"
                )


# ------------------------------------------------------------------------------------------
# Curated open labeled dev training segments & Wave-1 hard-negative manifest
# ------------------------------------------------------------------------------------------

DEFAULT_OPEN_LABELED_SEGMENTS: list[dict[str, Any]] = [
    # PHerc0139 (9.362 um, 28 layers): 6 training segments (4 native + 2 transferred) + w040 held out for val
    {
        "id": "PHerc0139-w035",
        "scroll": "PHerc0139",
        "split": "train",
        "pixel_size_um": 9.362,
        "scan_type": "native9",
        "label_registration": "native",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260317000000-w035_2026031718/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260317000000-w035_2026031718/ink-labels/9.362um-volume-20250728140407/20260918",
        "label_level": "0",
    },
    {
        "id": "PHerc0139-w039",
        "scroll": "PHerc0139",
        "split": "train",
        "pixel_size_um": 9.362,
        "scan_type": "native9",
        "label_registration": "native",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260302000000-w039_2026030210/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260302000000-w039_2026030210/ink-labels/9.362um-volume-20250728140407/20260918",
        "label_level": "0",
    },
    {
        "id": "PHerc0139-w041",
        "scroll": "PHerc0139",
        "split": "train",
        "pixel_size_um": 9.362,
        "scan_type": "native9",
        "label_registration": "native",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260108000000-w041_2026010816/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260108000000-w041_2026010816/ink-labels/9.362um-volume-20250728140407/20260918",
        "label_level": "0",
    },
    {
        "id": "PHerc0139-w044",
        "scroll": "PHerc0139",
        "split": "train",
        "pixel_size_um": 9.362,
        "scan_type": "native9",
        "label_registration": "native",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260115000000-w044_2026011522/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260115000000-w044_2026011522/ink-labels/9.362um-volume-20250728140407/20260918",
        "label_level": "0",
    },
    {
        "id": "PHerc0139-w030",
        "scroll": "PHerc0139",
        "split": "train",
        "pixel_size_um": 9.362,
        "scan_type": "native9",
        "label_registration": "transferred",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20250108000005-w030_2025010818/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20250108000005-w030_2025010818/ink-labels/2.399um-volume-20260102150214/20260918",
        "label_level": "2",
    },
    {
        "id": "PHerc0139-w043",
        "scroll": "PHerc0139",
        "split": "train",
        "pixel_size_um": 9.362,
        "scan_type": "native9",
        "label_registration": "transferred",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260112000000-w043_2026011217/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260112000000-w043_2026011217/ink-labels/2.399um-volume-20260102150214/20260918",
        "label_level": "2",
    },
    {
        "id": "PHerc0139-w040",
        "scroll": "PHerc0139",
        "split": "val",
        "pixel_size_um": 9.362,
        "scan_type": "native9",
        "label_registration": "native",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20250831000000-w040_2025083102/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0139/segments/20250831000000-w040_2025083102/ink-labels/9.362um-volume-20250728140407/20260918",
        "label_level": "0",
        "roi": {"rows": [768, 2816], "cols": [1280, 3328]},
    },
    # PHerc0009B (8.64 um, 31 layers): uses official validation.zarr split (train = sup & ~val, val = sup & val)
    {
        "id": "PHerc0009B-20250919125754",
        "scroll": "PHerc0009B",
        "split": "spatial_validation_mask",
        "pixel_size_um": 8.64,
        "scan_type": "native9",
        "label_registration": "transferred",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/surface-volumes/8.64um-1.2m-116keV-volume-20250521125136.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918",
        "label_level": "2",
    },
    # PHerc0814 (9.362 um, 28 layers): held out for dev evaluation (keeps clean cross-scroll val check)
    {
        "id": "PHerc0814-20260226000000",
        "scroll": "PHerc0814",
        "split": "val",
        "pixel_size_um": 9.362,
        "scan_type": "native9",
        "label_registration": "transferred",
        "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0814/segments/20260226000000-46527_2um_try2/surface-volumes/9.362um-1.2m-113keV-volume-20250804134230.zarr",
        "surface_volume_level": "0",
        "labels_uri": "s3://vesuvius-challenge-open-data/PHerc0814/segments/20260226000000-46527_2um_try2/ink-labels/2.399um-volume-20260309142202/20260918",
        "label_level": "2",
    },
]


def resolve_segment_scan_type(spec: dict[str, Any]) -> str:
    """Resolve ``scan_type`` (``"native9"`` vs ``"pooled"``) explicitly without silent drift."""
    explicit = str(spec.get("scan_type") or "").strip().lower()
    if explicit:
        if explicit not in {"native9", "pooled"}:
            raise TrainingGuardError(
                f"segment {spec.get('id')!r} has invalid scan_type {explicit!r}; expected 'native9' or 'pooled'"
            )
        return explicit
    uri = str(spec.get("surface_volume_uri") or "").lower()
    pooled_tokens = ("pooled", "zmean", "downsampled", "9.6um", "2to9", "4x")
    if any(tok in uri for tok in pooled_tokens):
        return "pooled"
    return "native9"


def _parse_label_shift_yx(spec: dict[str, Any]) -> tuple[int, int]:
    """Parse optional integer ``label_shift_yx: [dy, dx]`` offset (bounded to +-32 px)."""
    raw = spec.get("label_shift_yx")
    if raw is None:
        return (0, 0)
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise TrainingGuardError(f"segment {spec.get('id')!r}: label_shift_yx must be a 2-element [dy, dx] list")
    dy, dx = raw[0], raw[1]
    if isinstance(dy, bool) or isinstance(dx, bool) or not isinstance(dy, int) or not isinstance(dx, int):
        raise TrainingGuardError(f"segment {spec.get('id')!r}: label_shift_yx entries must be integers (got {raw!r})")
    if abs(dy) > 32 or abs(dx) > 32:
        raise TrainingGuardError(f"segment {spec.get('id')!r}: label_shift_yx {raw!r} exceeds +-32 px bound")
    return (dy, dx)


def _parse_z_pool_spec(spec: dict[str, Any]) -> tuple[int, int | None]:
    """Parse & validate ``z_pool_factor`` (1 or 4) and ``z_target_slices`` (17..27 when pooling)."""
    raw_factor = spec.get("z_pool_factor", 1)
    if isinstance(raw_factor, bool) or not isinstance(raw_factor, int) or raw_factor not in (1, 4):
        raise TrainingGuardError(f"segment {spec.get('id')!r}: z_pool_factor must be 1 or 4 (got {raw_factor!r})")
    raw_target = spec.get("z_target_slices")
    if raw_factor == 1:
        if raw_target is not None and (
            isinstance(raw_target, bool) or not isinstance(raw_target, int) or raw_target < 17
        ):
            raise TrainingGuardError(
                f"segment {spec.get('id')!r}: invalid z_target_slices {raw_target!r} for z_pool_factor=1"
            )
        return (1, raw_target)
    target = 21 if raw_target is None else raw_target
    if isinstance(target, bool) or not isinstance(target, int) or not (17 <= target <= 27):
        raise TrainingGuardError(
            f"segment {spec.get('id')!r}: z_target_slices must be an int in [17, 27] when z_pool_factor=4 (got {target!r})"
        )
    return (4, target)


def load_pooled_donor_manifest(path: Path) -> list[dict[str, Any]]:
    """Load & guard-verify clean pooled 2.4->9.6 um donor segments (e.g. PHerc1667 / PHercParis4).

    Strictly validates every entry through ``validate_source_guards`` (refusing PHerc1447, PHerc0841,
    PHerc0846A/B, raw non-pooled 2.4 um / 2.215 um / 1.129 um surface volumes, and all First Letters /
    Grand Prize / protected anchor scrolls) and defaults ``scan_type="pooled"`` so PR #2512 ScanTransfer
    fires deterministically on them.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise TrainingGuardError(f"--pooled-donor-manifest {path} must be a non-empty JSON list of segments")
    verified: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TrainingGuardError(f"pooled donor entry #{idx} must be a JSON object")
        entry = copy.deepcopy(item)
        scroll = str(entry.get("scroll") or "")
        sv_uri = str(entry.get("surface_volume_uri") or "")
        lbl_uri = str(entry.get("labels_uri") or "")
        split = str(entry.get("split") or "train")
        sv_level = str(entry.get("surface_volume_level", "0"))
        z_pool_factor, z_target_slices = _parse_z_pool_spec(entry)
        shift_dy, shift_dx = _parse_label_shift_yx(entry)
        entry["split"] = split
        entry["surface_volume_level"] = sv_level
        entry["z_pool_factor"] = z_pool_factor
        if z_target_slices is not None:
            entry["z_target_slices"] = z_target_slices
        if shift_dy != 0 or shift_dx != 0:
            entry["label_shift_yx"] = [shift_dy, shift_dx]
        entry["scan_type"] = str(entry.get("scan_type") or "pooled").strip().lower()
        resolve_segment_scan_type(entry)
        if z_pool_factor == 4:
            pixel_um = float(entry.get("pixel_size_um", 9.6))
            if not math.isfinite(pixel_um) or pixel_um < 7.0:
                raise TrainingGuardError(
                    f"pooled donor entry #{idx} ({entry.get('id')!r}): pixel_size_um must reflect pooled ~9.6 um pitch (>= 7.0, got {pixel_um!r})"
                )
            entry["pixel_size_um"] = pixel_um
        if split in ("train", "spatial_validation_mask"):
            validate_source_guards(
                scroll=scroll,
                role="positive_train",
                surface_volume_uri=sv_uri,
                labels_uri=lbl_uri,
                extra_texts=[str(entry.get("id") or "")],
                scan_type=entry["scan_type"],
                surface_volume_level=sv_level,
                z_pool_factor=z_pool_factor,
                z_target_slices=z_target_slices,
            )
        if split in ("val", "spatial_validation_mask"):
            validate_source_guards(
                scroll=scroll,
                role="positive_val",
                surface_volume_uri=sv_uri,
                labels_uri=lbl_uri,
                extra_texts=[str(entry.get("id") or "")],
                scan_type=entry["scan_type"],
                surface_volume_level=sv_level,
                z_pool_factor=z_pool_factor,
                z_target_slices=z_target_slices,
            )
        verified.append(entry)
    return verified

# Wave-1 confirmed blank hard negatives (blind-rejected 0/12 by 2 calibrated model families: Claude + Codex).
# Disjoint mesh-level split:
#   train = 3 meshes / 8 windows (PHerc1203: 165041633, 231446965; PHerc0813: z11800_f70)
#   val   = 2 disjoint meshes / 4 windows spanning BOTH scrolls (PHerc1203: 230830031; PHerc0813: z6800_f70)
DEFAULT_WAVE1_HARD_NEGATIVES: list[dict[str, Any]] = [
    # --- Train split (PHerc1203, 6 windows) ---
    {
        "source_id": "20250925165041633_r512_c0",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20250925165041633",
        "split": "train",
        "row": 512,
        "col": 0,
        "window_px": 2136,
        "margin_px": 96,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20250925165041633",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 0.0,
    },
    {
        "source_id": "20250925165041633_r512_c512",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20250925165041633",
        "split": "train",
        "row": 512,
        "col": 512,
        "window_px": 2136,
        "margin_px": 96,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20250925165041633",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 0.0,
    },
    {
        "source_id": "20250925165041633_r0_c512",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20250925165041633",
        "split": "train",
        "row": 0,
        "col": 512,
        "window_px": 2136,
        "margin_px": 96,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20250925165041633",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 0.0,
    },
    {
        "source_id": "20251005231446965_r2048_c0",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20251005231446965",
        "split": "train",
        "row": 2048,
        "col": 0,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20251005231446965",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 1.0,
    },
    {
        "source_id": "20251005231446965_r2048_c512",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20251005231446965",
        "split": "train",
        "row": 2048,
        "col": 512,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20251005231446965",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 1.0,
    },
    {
        "source_id": "20251005231446965_r2048_c1024",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20251005231446965",
        "split": "train",
        "row": 2048,
        "col": 1024,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20251005231446965",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 1.0,
    },
    # --- Train split (PHerc0813, 2 windows) ---
    {
        "source_id": "PHerc0813_z11800_f70_r0_c0",
        "scroll": "PHerc0813",
        "mesh": "PHerc0813_z11800_f70",
        "split": "train",
        "row": 0,
        "col": 0,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/0",
        "local_mesh_relpath": "outputs/eligible-growth-batch2-pherc0813-pherc0358-20261127/colab_out/patches/PHerc0813_z11800_f70",
        "local_umbilicus_relpath": "cache/growth2-inputs/PHerc0813-umbilicus.json",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 1.0,
    },
    {
        "source_id": "PHerc0813_z11800_f70_r512_c0",
        "scroll": "PHerc0813",
        "mesh": "PHerc0813_z11800_f70",
        "split": "train",
        "row": 512,
        "col": 0,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/0",
        "local_mesh_relpath": "outputs/eligible-growth-batch2-pherc0813-pherc0358-20261127/colab_out/patches/PHerc0813_z11800_f70",
        "local_umbilicus_relpath": "cache/growth2-inputs/PHerc0813-umbilicus.json",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 1.0,
    },
    # --- Held-out validation split (disjoint meshes on BOTH PHerc1203 & PHerc0813, 4 windows) ---
    {
        "source_id": "20251005230830031_r2048_c0",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20251005230830031",
        "split": "val",
        "row": 2048,
        "col": 0,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20251005230830031",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 0.5,
    },
    {
        "source_id": "20251005230830031_r1536_c0",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20251005230830031",
        "split": "val",
        "row": 1536,
        "col": 0,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20251005230830031",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 0.5,
    },
    {
        "source_id": "20251005230830031_r512_c0",
        "scroll": "PHerc1203",
        "mesh": "auto_grown_20251005230830031",
        "split": "val",
        "row": 512,
        "col": 0,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0",
        "s3_mesh_uri": "s3://vesuvius-challenge-open-data/PHerc1203/segments/raw/auto_grown_20251005230830031",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 1.0,
    },
    {
        "source_id": "PHerc0813_z6800_f70_r512_c512",
        "scroll": "PHerc0813",
        "mesh": "PHerc0813_z6800_f70",
        "split": "val",
        "row": 512,
        "col": 512,
        "window_px": 2136,
        "margin_px": 384,
        "pixel_size_um": 9.362,
        "volume_uri": "s3://vesuvius-challenge-open-data/PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/0",
        "local_mesh_relpath": "outputs/eligible-growth-batch2-pherc0813-pherc0358-20261127/colab_out/patches/PHerc0813_z6800_f70",
        "local_umbilicus_relpath": "cache/growth2-inputs/PHerc0813-umbilicus.json",
        "blind_pack_id": "fast_triage_20261127",
        "blind_decision": "REJECT_EXPLORATORY",
        "blind_mean_score": 0.5,
    },
]


def resolve_hardneg_volume_metadata(scroll: str) -> dict[str, Any]:
    """Resolve authoritative First Letters CT volume URI, voxel spacing, and umbilicus URL for a scroll."""
    skey = sb.scroll_key(scroll)
    if skey is None:
        raise TrainingGuardError(f"cannot parse scroll id for hard-negative volume lookup: {scroll!r}")
    spec = next((v for k, v in sg.ELIGIBLE_VOLUME_SPECS.items() if sb.scroll_key(k) == skey), None)
    if spec is None:
        raise TrainingGuardError(
            f"Unknown scroll {scroll!r} for hard-negative volume resolution; "
            "register it in surface_growth.ELIGIBLE_VOLUME_SPECS or pass volume_uri/pixel_size_um explicitly."
        )
    prizes.validate_prize_volume(spec.scroll, spec.volume_id, track="first_letters")
    return {
        "scroll": spec.scroll,
        "volume_uri": spec.ct_s3_uri,
        "pixel_size_um": float(spec.pixel_um),
        "umbilicus_https_url": spec.umbilicus_https_url,
    }


def load_blind_rejected_hard_negatives(
    key_path: Path,
    scored_verdict_path: Path,
    *,
    max_allowed_vote: int = 1,
    val_meshes: frozenset[str] = frozenset(),
    excluded_scrolls: frozenset[str] = frozenset(),
    excluded_patches: Sequence[str] = (),
    audit_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract verified blank hard negatives from any Fast Blind Triage ``key.json`` + ``scored_verdict.json``.

    Enforces:
    - >= 2 calibrated distinct model families (and verifies calibrated reader count).
    - ``decision == "REJECT_EXPLORATORY"``, ``families_ge2 == []``, ``families_eq3 == []``,
      and EVERY calibrated reader voted with ``score <= max_allowed_vote`` (capped at ``<= 1``).
    - Strict protected-lead guards (``PHerc0813_ct17``, ``PHerc0826_ct17``) plus user ``--exclude-patch``,
      holdout seals (``PHerc1447``, ``PHerc0841``), unseen-anchor seals (``PHerc0846A/B``), and ``2.4 um``
      rescan guards via ``validate_source_guards``.
    - Authoritative CT ``volume_uri``, ``pixel_size_um``, and ``umbilicus_https_url`` from
      ``surface_growth.ELIGIBLE_VOLUME_SPECS`` + ``prizes.validate_prize_volume``.
    """
    if int(max_allowed_vote) > 1 or int(max_allowed_vote) < 0:
        raise TrainingGuardError(
            f"max_allowed_vote must be in [0, 1] for hard-negative mining (got {max_allowed_vote!r}); "
            "windows with any reader score >= 2 can never be admitted as negatives."
        )
    key_p = Path(key_path)
    verdict_p = Path(scored_verdict_path)
    key_doc = json.loads(key_p.read_text(encoding="utf-8"))
    verdict_doc = json.loads(verdict_p.read_text(encoding="utf-8"))
    if key_doc.get("pack_id") != verdict_doc.get("pack_id"):
        raise TrainingGuardError(
            f"pack_id mismatch: key={key_doc.get('pack_id')!r} vs verdict={verdict_doc.get('pack_id')!r}"
        )
    calibrated_count = int(verdict_doc.get("calibrated_reader_count", 0))
    calibrated_families = list(verdict_doc.get("calibrated_families", []))
    if calibrated_count < 2 or len(set(calibrated_families)) < 2:
        raise TrainingGuardError(
            f"blind pack {key_doc.get('pack_id')!r} lacks >=2 calibrated model families; refusing hard-negative mining"
        )
    if "readers" in verdict_doc:
        cal_readers = [r for r in (verdict_doc.get("readers") or []) if r.get("calibrated") is True]
        if len(cal_readers) < 2:
            raise TrainingGuardError(
                f"blind pack {key_doc.get('pack_id')!r} has <2 calibrated readers in verdict['readers']; refusing"
            )

    # Index candidate_forward panel metadata from the first reader slot (identical metadata across slots)
    first_slot = next(iter(key_doc["readers"].values()))
    panel_meta_by_sid: dict[str, dict[str, Any]] = {}
    for meta in first_slot["panels"].values():
        if meta.get("category") == "candidate_forward":
            panel_meta_by_sid[str(meta["source_id"])] = meta

    entries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    excluded_keys = {sb.scroll_key(s) for s in excluded_scrolls if sb.scroll_key(s)}
    norm_excluded_patches = tuple(p.strip() for p in excluded_patches if str(p).strip())

    for sid, cand in sorted((verdict_doc.get("candidates") or {}).items()):
        decision = str(cand.get("decision") or "")
        families_ge2 = list(cand.get("families_ge2") or [])
        families_eq3 = list(cand.get("families_eq3") or [])
        votes = list(cand.get("votes") or [])
        vote_scores = [int(v["score"]) for v in votes if "score" in v]

        if decision != "REJECT_EXPLORATORY":
            skipped.append({"source_id": sid, "reason": f"decision={decision}", "scores": vote_scores})
            continue
        if families_ge2 or families_eq3:
            skipped.append(
                {
                    "source_id": sid,
                    "reason": f"families_ge2={families_ge2}",
                    "scores": vote_scores,
                }
            )
            continue
        if len(vote_scores) < calibrated_count:
            skipped.append(
                {
                    "source_id": sid,
                    "reason": f"incomplete_votes({len(vote_scores)}<{calibrated_count})",
                    "scores": vote_scores,
                }
            )
            continue
        max_vote = max(vote_scores)
        if max_vote > int(max_allowed_vote):
            skipped.append(
                {
                    "source_id": sid,
                    "reason": f"max_score={max_vote}>{int(max_allowed_vote)}",
                    "scores": vote_scores,
                }
            )
            continue

        meta = panel_meta_by_sid.get(sid)
        if meta is None:
            skipped.append({"source_id": sid, "reason": "missing_candidate_forward_panel_meta", "scores": vote_scores})
            continue
        scroll = str(meta.get("scroll") or "")
        mesh = str(meta.get("mesh") or "")
        if sb.scroll_key(scroll) in excluded_keys:
            skipped.append({"source_id": sid, "reason": f"excluded_scroll={scroll}", "scores": vote_scores})
            continue

        # Explicit user --exclude-patch skips matching windows cleanly before guard validation
        matched_user_pat = next((pat for pat in norm_excluded_patches if _matches_patch_pattern([sid, mesh], pat)), None)
        if matched_user_pat is not None:
            skipped.append(
                {"source_id": sid, "reason": f"excluded_patch={matched_user_pat}", "scores": vote_scores}
            )
            continue

        split = "val" if mesh in val_meshes else "train"
        role = "hard_neg_val" if split == "val" else "hard_neg_train"
        vol_meta = resolve_hardneg_volume_metadata(scroll)
        validate_source_guards(
            scroll=vol_meta["scroll"],
            role=role,
            surface_volume_uri=vol_meta["volume_uri"],
            extra_texts=[sid, mesh],
            excluded_patches=norm_excluded_patches,
        )
        raw_polarity = str(meta.get("polarity") or "").strip().lower()
        note_text = str(meta.get("note") or "")
        if raw_polarity in {"fwd", "rev"}:
            polarity = raw_polarity
        elif "[polarity=rev]" in note_text.lower() or "pol=rev" in note_text.lower():
            polarity = "rev"
        else:
            polarity = "fwd"
        margin_px = 96 if mesh == "auto_grown_20250925165041633" else 384
        entries.append(
            {
                "source_id": sid,
                "scroll": vol_meta["scroll"],
                "mesh": mesh,
                "split": split,
                "row": int(meta["row"]),
                "col": int(meta["col"]),
                "window_px": int(meta.get("window_px", 2136)),
                "margin_px": margin_px,
                "polarity": polarity,
                "pixel_size_um": float(vol_meta["pixel_size_um"]),
                "volume_uri": str(vol_meta["volume_uri"]),
                "umbilicus_https_url": vol_meta["umbilicus_https_url"],
                "blind_pack_id": str(key_doc["pack_id"]),
                "blind_decision": decision,
                "blind_mean_score": float(cand.get("mean_score", 0.0)),
                "blind_max_score": int(max_vote),
                "blind_scores": vote_scores,
            }
        )

    # Explicit post-condition safety invariant: protected leads & score>=2 windows NEVER admitted
    for item in entries:
        assert item["blind_decision"] == "REJECT_EXPLORATORY"
        assert int(item["blind_max_score"]) <= 1
        for pat in (*PROTECTED_LEAD_PATCH_PATTERNS, *norm_excluded_patches):
            assert not _matches_patch_pattern([item["source_id"], item["mesh"]], pat), (
                f"Invariant violation: protected/excluded patch {pat!r} admitted as {item['source_id']!r}"
            )

    if audit_out is not None:
        audit_out.update(
            {
                "pack_id": str(key_doc["pack_id"]),
                "key_path": str(key_p),
                "verdict_path": str(verdict_p),
                "key_sha256": _sha256_file(key_p),
                "verdict_sha256": _sha256_file(verdict_p),
                "calibrated_reader_count": calibrated_count,
                "calibrated_families": sorted(set(calibrated_families)),
                "admitted_count": len(entries),
                "skipped_count": len(skipped),
                "skipped_candidates": skipped,
            }
        )
    return entries


def validate_hardneg_split_disjointness(
    entries: Sequence[dict[str, Any]],
    *,
    excluded_patches: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify strict mesh-disjoint train/val split and protected-lead absence across hard-neg entries."""
    train_meshes: set[str] = set()
    val_meshes: set[str] = set()
    train_by_scroll: dict[str, int] = {}
    val_by_scroll: dict[str, int] = {}
    for item in entries:
        sid = str(item.get("source_id", ""))
        mesh = str(item.get("mesh", ""))
        scroll = str(item.get("scroll", ""))
        split = str(item.get("split", "train"))
        if split not in {"train", "val"}:
            raise TrainingGuardError(f"hard-negative {sid!r} has invalid split {split!r}; expected 'train' or 'val'")
        for pat in PROTECTED_LEAD_PATCH_PATTERNS:
            if _matches_patch_pattern([sid, mesh], pat):
                raise TrainingGuardError(
                    f"REFUSED: protected lead patch {pat!r} present in hard-negative manifest ({sid!r})"
                )
        for pat in excluded_patches:
            if _matches_patch_pattern([sid, mesh], pat):
                raise TrainingGuardError(
                    f"REFUSED: excluded patch pattern {pat!r} present in hard-negative manifest ({sid!r})"
                )
        if split == "val":
            val_meshes.add(mesh)
            val_by_scroll[scroll] = val_by_scroll.get(scroll, 0) + 1
        else:
            train_meshes.add(mesh)
            train_by_scroll[scroll] = train_by_scroll.get(scroll, 0) + 1

    overlap = sorted(train_meshes & val_meshes)
    if overlap:
        raise TrainingGuardError(
            f"Hard-negative train/val split is NOT mesh-disjoint! Overlapping mesh(es): {overlap}"
        )
    all_meshes = train_meshes | val_meshes
    if len(all_meshes) >= 2 and (not train_meshes or not val_meshes):
        raise TrainingGuardError(
            f"Hard-negative split must populate both train and val when >=2 meshes exist "
            f"(got train_meshes={sorted(train_meshes)}, val_meshes={sorted(val_meshes)})"
        )
    return {
        "total_windows": len(entries),
        "total_unique_meshes": len(all_meshes),
        "train_window_count": sum(train_by_scroll.values()),
        "val_window_count": sum(val_by_scroll.values()),
        "train_mesh_count": len(train_meshes),
        "val_mesh_count": len(val_meshes),
        "train_meshes": sorted(train_meshes),
        "val_meshes": sorted(val_meshes),
        "train_windows_by_scroll": dict(sorted(train_by_scroll.items())),
        "val_windows_by_scroll": dict(sorted(val_by_scroll.items())),
        "mesh_disjoint": True,
    }


def assign_mesh_disjoint_hardneg_splits(
    entries: list[dict[str, Any]],
    *,
    val_meshes: frozenset[str] = frozenset(),
    val_frac: float = 0.25,
    anchor_val_meshes: frozenset[str] = DEFAULT_HARDNEG_VAL_MESHES,
    excluded_patches: Sequence[str] = (),
) -> dict[str, Any]:
    """Deterministically assign strictly mesh-disjoint train/val splits across hard-negative entries.

    If ``val_meshes`` is non-empty, those exact meshes are assigned to ``"val"`` and all others to
    ``"train"``. Otherwise, for every scroll with ``>= 2`` unique meshes, holds out
    ``max(1, min(n - 1, round(n * val_frac)))`` meshes — prioritizing ``anchor_val_meshes`` (keeping
    Wave-1 validation meshes anchored for apples-to-apples comparisons) and picking additional
    disjoint meshes deterministically in sorted mesh-name order. Single-mesh scrolls stay in
    ``"train"`` unless every scroll has only 1 mesh and ``>= 2`` total meshes exist.
    """
    if not (0.0 < float(val_frac) < 1.0):
        raise TrainingGuardError(f"val_frac must lie in (0, 1), got {val_frac!r}")
    if not entries:
        return {
            "total_windows": 0,
            "total_unique_meshes": 0,
            "train_window_count": 0,
            "val_window_count": 0,
            "train_mesh_count": 0,
            "val_mesh_count": 0,
            "train_meshes": [],
            "val_meshes": [],
            "train_windows_by_scroll": {},
            "val_windows_by_scroll": {},
            "mesh_disjoint": True,
        }

    meshes_by_scroll: dict[str, set[str]] = {}
    all_meshes: set[str] = set()
    for item in entries:
        mesh = str(item["mesh"])
        scroll = str(item["scroll"])
        meshes_by_scroll.setdefault(scroll, set()).add(mesh)
        all_meshes.add(mesh)

    if val_meshes:
        chosen_val = set(val_meshes) & all_meshes
        unknown = sorted(set(val_meshes) - all_meshes)
        if unknown:
            raise TrainingGuardError(f"--hard-neg-val-meshes referenced unknown mesh(es): {unknown}")
    else:
        chosen_val = set()
        for scroll in sorted(meshes_by_scroll):
            s_meshes = sorted(meshes_by_scroll[scroll])
            if len(s_meshes) < 2:
                continue
            target_val = max(1, min(len(s_meshes) - 1, round(len(s_meshes) * float(val_frac))))
            s_val = [m for m in s_meshes if m in anchor_val_meshes]
            # Never hold out all meshes of a scroll
            s_val = s_val[: len(s_meshes) - 1]
            remaining = [m for m in s_meshes if m not in s_val]
            while len(s_val) < target_val and len(remaining) > 1:
                s_val.append(remaining.pop())
            chosen_val.update(s_val)
        if len(all_meshes) >= 2 and not chosen_val:
            chosen_val.add(max(all_meshes))

    for item in entries:
        item["split"] = "val" if str(item["mesh"]) in chosen_val else "train"
        role = "hard_neg_val" if item["split"] == "val" else "hard_neg_train"
        validate_source_guards(
            scroll=str(item["scroll"]),
            role=role,
            surface_volume_uri=str(item.get("volume_uri", "")),
            extra_texts=[str(item.get("source_id", "")), str(item.get("mesh", ""))],
            excluded_patches=excluded_patches,
        )

    return validate_hardneg_split_disjointness(entries, excluded_patches=excluded_patches)


def load_multi_pack_blind_hard_negatives(
    blind_pairs: Sequence[tuple[Path, Path]],
    *,
    base_entries: Sequence[dict[str, Any]] = (),
    val_meshes: frozenset[str] = frozenset(),
    val_frac: float = 0.25,
    excluded_scrolls: frozenset[str] = frozenset(),
    excluded_patches: Sequence[str] = (),
    max_allowed_vote: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ingest and combine multiple Fast Blind Triage packs into one mesh-disjoint hard-neg manifest."""
    combined: list[dict[str, Any]] = [copy.deepcopy(item) for item in base_entries]
    seen_sids: set[str] = {str(item["source_id"]) for item in combined}
    pack_audits: list[dict[str, Any]] = []

    for kp, vp in blind_pairs:
        pack_audit: dict[str, Any] = {}
        mined = load_blind_rejected_hard_negatives(
            kp,
            vp,
            max_allowed_vote=max_allowed_vote,
            val_meshes=val_meshes,
            excluded_scrolls=excluded_scrolls,
            excluded_patches=excluded_patches,
            audit_out=pack_audit,
        )
        added = 0
        for item in mined:
            sid = str(item["source_id"])
            if sid not in seen_sids:
                combined.append(item)
                seen_sids.add(sid)
                added += 1
        pack_audit["unique_added_count"] = added
        pack_audits.append(pack_audit)

    split_audit = assign_mesh_disjoint_hardneg_splits(
        combined,
        val_meshes=val_meshes,
        val_frac=val_frac,
        excluded_patches=excluded_patches,
    )
    split_audit["blind_packs_ingested"] = pack_audits
    split_audit["excluded_patch_patterns"] = sorted(
        {*PROTECTED_LEAD_PATCH_PATTERNS.keys(), *(p.strip() for p in excluded_patches if str(p).strip())}
    )
    return combined, split_audit


# ------------------------------------------------------------------------------------------
# Hard >= 3.0 mm 3D KD-Tree Hard-Negative Spatial Exclusion Guard (First Letters Compliance)
# ------------------------------------------------------------------------------------------


def _is_tifxyz_dir(folder: Path) -> bool:
    return (
        folder.is_dir()
        and (folder / "meta.json").is_file()
        and all((folder / fname).is_file() for fname in tifxyz.COORDINATE_FILES)
    )


def _infer_scroll_from_mesh_path(mesh_dir: Path) -> str | None:
    """Resolve canonical scroll key from mesh folder name, parent folders, or ``meta.json``."""
    for candidate in (mesh_dir.name, mesh_dir.parent.name, str(mesh_dir)):
        skey = sb.scroll_key(candidate)
        if skey is not None:
            return skey
    meta_path = mesh_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        if isinstance(meta, dict):
            for key in ("scroll", "scroll_id", "volume", "volume_id", "source"):
                val = meta.get(key)
                if val:
                    skey = sb.scroll_key(str(val))
                    if skey is not None:
                        return skey
    return None


def resolve_scroll_pixel_size_um(scroll: str, explicit_um: float | None = None) -> float:
    """Resolve scroll-specific physical voxel spacing in microns (e.g. 9.362 vs 8.640 um)."""
    if explicit_um is not None:
        val = float(explicit_um)
        if not math.isfinite(val) or val <= 0.0:
            raise TrainingGuardError(f"pixel_size_um for {scroll!r} must be finite and > 0, got {explicit_um!r}")
        return val
    raw = str(scroll or "").strip()
    skey = sb.scroll_key(raw)
    if skey is None and re.fullmatch(r"\d+[A-Za-z]?", raw):
        skey = sb.scroll_key(f"PHerc{raw}")
    if skey is None:
        raise TrainingGuardError(f"cannot parse canonical scroll id for voxel spacing lookup: {scroll!r}")
    spec = next((v for k, v in sg.ELIGIBLE_VOLUME_SPECS.items() if sb.scroll_key(k) == skey), None)
    if spec is not None:
        return float(spec.pixel_um)
    open_spec = next(
        (s for s in DEFAULT_OPEN_LABELED_SEGMENTS if sb.scroll_key(str(s.get("scroll", ""))) == skey),
        None,
    )
    if open_spec is not None and open_spec.get("pixel_size_um") is not None:
        return float(open_spec["pixel_size_um"])
    raise TrainingGuardError(
        f"Unknown physical voxel spacing for scroll {scroll!r}; pass explicit pixel_size_um or register in ELIGIBLE_VOLUME_SPECS."
    )


def discover_tifxyz_meshes(roots: Sequence[Path], *, max_depth: int = 4) -> list[dict[str, Any]]:
    """Discover all valid ``tifxyz`` folders under ``roots`` with canonical scroll IDs."""
    found: dict[tuple[str, str], dict[str, Any]] = {}

    def _walk(folder: Path, depth: int) -> None:
        if _is_tifxyz_dir(folder):
            skey = _infer_scroll_from_mesh_path(folder)
            if skey is None:
                raise TrainingGuardError(
                    f"Cannot determine scroll ID for protected tifxyz mesh {folder}; "
                    "include canonical scroll prefix (e.g. PHerc0826_...) in folder or parent name."
                )
            key = (skey, folder.name)
            if key not in found:
                found[key] = {
                    "scroll_key": skey,
                    "mesh_name": folder.name,
                    "path": folder.resolve(),
                }
            return
        if depth >= max_depth or not folder.is_dir():
            return
        for child in sorted(folder.iterdir()):
            if child.is_dir():
                _walk(child, depth + 1)

    for raw_root in roots:
        root = Path(raw_root).resolve()
        if not root.exists():
            raise FileNotFoundError(f"--protected-meshes-dir path not found: {root}")
        _walk(root, 0)
    return [found[k] for k in sorted(found)]


def _extract_mesh_xyz_voxels(
    mesh_dir: Path,
    *,
    row: int | None = None,
    col: int | None = None,
    window_px: int | None = None,
    context_pad_px: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(window_xyz_vx [Nw, 3], full_mesh_xyz_vx [Nm, 3])`` float64 valid 3D coordinates."""
    mesh = tifxyz.read_tifxyz(mesh_dir)
    valid = np.asarray(mesh.valid, dtype=bool)
    if not valid.any():
        empty = np.zeros((0, 3), dtype=np.float64)
        return empty, empty
    xyz = np.asarray(mesh.xyz, dtype=np.float64)
    full_pts = np.stack([xyz[0, valid], xyz[1, valid], xyz[2, valid]], axis=1)
    if row is None or col is None or window_px is None or int(window_px) <= 0:
        return full_pts, full_pts
    gh, gw = valid.shape
    stride = max(float(mesh.stride), 1e-6)
    pad = max(0, int(context_pad_px))
    g_r0 = max(0, math.floor((int(row) - pad) / stride))
    g_r1 = min(gh, math.ceil((int(row) + int(window_px) + pad) / stride) + 1)
    g_c0 = max(0, math.floor((int(col) - pad) / stride))
    g_c1 = min(gw, math.ceil((int(col) + int(window_px) + pad) / stride) + 1)
    sub_valid = valid[g_r0:g_r1, g_c0:g_c1]
    if not sub_valid.any():
        return full_pts, full_pts
    sub_xyz = xyz[:, g_r0:g_r1, g_c0:g_c1]
    win_pts = np.stack([sub_xyz[0, sub_valid], sub_xyz[1, sub_valid], sub_xyz[2, sub_valid]], axis=1)
    return win_pts, full_pts


def _resolve_hn_mesh_path_for_guard(
    spec: dict[str, Any],
    *,
    hard_neg_meshes_dir: Path | None = None,
    data_root: Path | None = None,
    extra_mesh_dirs: Sequence[Path] = (),
    mesh_index: dict[str, Path] | None = None,
) -> Path | None:
    mesh_name = str(spec.get("mesh") or "")
    for direct_key in ("mesh_dir", "local_mesh_path"):
        if spec.get(direct_key):
            cand = Path(str(spec[direct_key]))
            if _is_tifxyz_dir(cand):
                return cand.resolve()
    if hard_neg_meshes_dir is not None:
        cand = Path(hard_neg_meshes_dir) / mesh_name
        if _is_tifxyz_dir(cand):
            return cand.resolve()
    if data_root is not None and spec.get("local_mesh_relpath"):
        cand = Path(data_root) / str(spec["local_mesh_relpath"])
        if _is_tifxyz_dir(cand):
            return cand.resolve()
    for extra in extra_mesh_dirs:
        cand = Path(extra) / mesh_name
        if _is_tifxyz_dir(cand):
            return cand.resolve()
    if mesh_index is not None and mesh_name in mesh_index:
        return mesh_index[mesh_name]
    return None


def audit_hardneg_3d_exclusion(
    entries: Sequence[dict[str, Any]],
    protected_meshes_dirs: Sequence[Path],
    *,
    min_distance_mm: float = DEFAULT_MIN_HARDNEG_DISTANCE_MM,
    hard_neg_meshes_dir: Path | None = None,
    data_root: Path | None = None,
    extra_mesh_dirs: Sequence[Path] = (),
    context_pad_px: int = 384,
) -> dict[str, Any]:
    """Compute exact 3D Euclidean KD-tree distances (mm) from every HN window to same-scroll protected meshes.

    Uses scroll-specific physical voxel spacing (e.g., ``9.362 um`` on PHerc0826/PHerc0813 vs
    ``8.640 um`` on PHerc0175A/PHerc0483B/PHerc1218). Takes the conservative minimum of the
    context-padded window region and its parent mesh so neither edge halos nor adjacent tiles on
    a ``< min_distance_mm`` mesh can slip into training. Fails closed if a same-scroll HN mesh
    cannot be located on disk for 3D verification.
    """
    thresh_mm = float(min_distance_mm)
    if not math.isfinite(thresh_mm) or thresh_mm < 0.0:
        raise TrainingGuardError(
            f"--min-hardneg-distance-mm must be finite and >= 0.0, got {min_distance_mm!r}"
        )
    if not protected_meshes_dirs:
        return {
            "enabled": False,
            "min_distance_mm_threshold": thresh_mm,
            "protected_meshes_by_scroll": {},
            "windows": {},
            "violations": [],
            "passed": True,
        }

    protected_discovered = discover_tifxyz_meshes(protected_meshes_dirs)
    if not protected_discovered:
        raise TrainingGuardError(
            f"--protected-meshes-dir {[str(p) for p in protected_meshes_dirs]} yielded 0 valid tifxyz meshes; "
            "refusing to silently bypass 3D spatial exclusion guard."
        )

    # Index any HN meshes present recursively inside hard_neg_meshes_dir / extra_mesh_dirs
    hn_search_roots = [
        *([] if hard_neg_meshes_dir is None else [Path(hard_neg_meshes_dir)]),
        *(Path(p) for p in extra_mesh_dirs),
    ]
    hn_mesh_index: dict[str, Path] = {}
    for root in hn_search_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("meta.json")):
            parent = p.parent
            if _is_tifxyz_dir(parent) and parent.name not in hn_mesh_index:
                hn_mesh_index[parent.name] = parent.resolve()

    # Build one 3D KD-tree (in mm) per canonical scroll over all protected lead meshes on that scroll
    prot_by_scroll_pts: dict[str, list[np.ndarray]] = {}
    prot_by_scroll_names: dict[str, list[str]] = {}
    prot_by_scroll_ids: dict[str, list[np.ndarray]] = {}
    prot_by_scroll_um: dict[str, float] = {}
    for item in protected_discovered:
        skey = item["scroll_key"]
        pixel_um = resolve_scroll_pixel_size_um(skey)
        _wpts, full_vx = _extract_mesh_xyz_voxels(item["path"])
        if full_vx.shape[0] == 0:
            raise TrainingGuardError(f"Protected mesh {item['path']} has 0 valid 3D nodes")
        pts_mm = full_vx * (pixel_um * 1e-3)
        mesh_idx = len(prot_by_scroll_names.setdefault(skey, []))
        prot_by_scroll_names[skey].append(item["mesh_name"])
        prot_by_scroll_pts.setdefault(skey, []).append(pts_mm)
        prot_by_scroll_ids.setdefault(skey, []).append(np.full(pts_mm.shape[0], mesh_idx, dtype=np.int32))
        prot_by_scroll_um[skey] = pixel_um

    trees_by_scroll: dict[str, tuple[cKDTree, list[str], np.ndarray, float]] = {}
    for skey in sorted(prot_by_scroll_pts):
        all_pts = np.concatenate(prot_by_scroll_pts[skey], axis=0)
        all_ids = np.concatenate(prot_by_scroll_ids[skey], axis=0)
        trees_by_scroll[skey] = (cKDTree(all_pts), prot_by_scroll_names[skey], all_ids, prot_by_scroll_um[skey])

    windows_report: dict[str, dict[str, Any]] = {}
    violations: list[dict[str, Any]] = []

    for spec in entries:
        sid = str(spec.get("source_id") or spec.get("mesh") or "")
        scroll = str(spec.get("scroll") or "")
        mesh_name = str(spec.get("mesh") or "")
        skey = sb.scroll_key(scroll)
        if skey is None:
            raise TrainingGuardError(f"cannot parse scroll ID {scroll!r} for hard-negative {sid!r}")

        if skey not in trees_by_scroll:
            pixel_um = resolve_scroll_pixel_size_um(scroll, spec.get("pixel_size_um"))
            windows_report[sid] = {
                "scroll": scroll,
                "scroll_key": skey,
                "mesh": mesh_name,
                "split": str(spec.get("split", "train")),
                "pixel_size_um": pixel_um,
                "min_distance_mm": None,
                "min_distance_vx": None,
                "window_min_distance_mm": None,
                "mesh_min_distance_mm": None,
                "nearest_protected_mesh": None,
                "frac_within_threshold": 0.0,
                "passed": True,
                "note": "no_protected_meshes_for_scroll",
            }
            continue

        tree, prot_names, prot_ids, scroll_um = trees_by_scroll[skey]
        pixel_um = resolve_scroll_pixel_size_um(scroll, spec.get("pixel_size_um") or scroll_um)
        mesh_path = _resolve_hn_mesh_path_for_guard(
            spec,
            hard_neg_meshes_dir=hard_neg_meshes_dir,
            data_root=data_root,
            extra_mesh_dirs=extra_mesh_dirs,
            mesh_index=hn_mesh_index,
        )
        if mesh_path is None:
            row_entry = {
                "scroll": scroll,
                "scroll_key": skey,
                "mesh": mesh_name,
                "split": str(spec.get("split", "train")),
                "pixel_size_um": pixel_um,
                "min_distance_mm": None,
                "min_distance_vx": None,
                "nearest_protected_mesh": None,
                "passed": False,
                "reason": "missing_hn_mesh_for_3d_distance_check",
            }
            windows_report[sid] = row_entry
            violations.append({"source_id": sid, **row_entry})
            continue

        win_vx, full_vx = _extract_mesh_xyz_voxels(
            mesh_path,
            row=spec.get("row"),
            col=spec.get("col"),
            window_px=spec.get("window_px"),
            context_pad_px=context_pad_px,
        )
        if full_vx.shape[0] == 0:
            row_entry = {
                "scroll": scroll,
                "scroll_key": skey,
                "mesh": mesh_name,
                "split": str(spec.get("split", "train")),
                "pixel_size_um": pixel_um,
                "min_distance_mm": None,
                "min_distance_vx": None,
                "nearest_protected_mesh": None,
                "passed": False,
                "reason": "empty_hn_mesh_3d_nodes",
            }
            windows_report[sid] = row_entry
            violations.append({"source_id": sid, **row_entry})
            continue

        mm_per_vx = pixel_um * 1e-3
        win_dists, win_idx = tree.query(win_vx * mm_per_vx, k=1)
        full_dists, full_idx = tree.query(full_vx * mm_per_vx, k=1)

        win_arg = int(np.argmin(win_dists))
        full_arg = int(np.argmin(full_dists))
        win_min_mm = float(win_dists[win_arg])
        full_min_mm = float(full_dists[full_arg])

        if full_min_mm <= win_min_mm:
            eff_min_mm = full_min_mm
            nearest_mesh = prot_names[int(prot_ids[int(full_idx[full_arg])])]
            frac_within = float((full_dists < thresh_mm).mean())
        else:
            eff_min_mm = win_min_mm
            nearest_mesh = prot_names[int(prot_ids[int(win_idx[win_arg])])]
            frac_within = float((win_dists < thresh_mm).mean())

        passed = bool(eff_min_mm >= thresh_mm)
        row_entry = {
            "scroll": scroll,
            "scroll_key": skey,
            "mesh": mesh_name,
            "split": str(spec.get("split", "train")),
            "pixel_size_um": round(pixel_um, 4),
            "min_distance_mm": round(eff_min_mm, 4),
            "min_distance_vx": round(eff_min_mm / mm_per_vx, 2),
            "window_min_distance_mm": round(win_min_mm, 4),
            "mesh_min_distance_mm": round(full_min_mm, 4),
            "nearest_protected_mesh": nearest_mesh,
            "frac_within_threshold": round(frac_within, 4),
            "passed": passed,
        }
        windows_report[sid] = row_entry
        if not passed:
            violations.append(
                {
                    "source_id": sid,
                    "reason": f"distance<{thresh_mm:.2f}mm",
                    **row_entry,
                }
            )

    return {
        "enabled": True,
        "min_distance_mm_threshold": thresh_mm,
        "protected_meshes_by_scroll": {k: sorted(v) for k, v in sorted(prot_by_scroll_names.items())},
        "windows": windows_report,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def enforce_hardneg_3d_exclusion(
    entries: Sequence[dict[str, Any]],
    protected_meshes_dirs: Sequence[Path],
    *,
    min_distance_mm: float = DEFAULT_MIN_HARDNEG_DISTANCE_MM,
    hard_neg_meshes_dir: Path | None = None,
    data_root: Path | None = None,
    extra_mesh_dirs: Sequence[Path] = (),
    context_pad_px: int = 384,
) -> dict[str, Any]:
    """Run :func:`audit_hardneg_3d_exclusion` and raise ``TrainingGuardError`` on any violation."""
    audit = audit_hardneg_3d_exclusion(
        entries,
        protected_meshes_dirs,
        min_distance_mm=min_distance_mm,
        hard_neg_meshes_dir=hard_neg_meshes_dir,
        data_root=data_root,
        extra_mesh_dirs=extra_mesh_dirs,
        context_pad_px=context_pad_px,
    )
    if not audit["passed"]:
        details = "; ".join(
            (
                f"{v['source_id']} ({v['mesh']}: {v['min_distance_mm']} mm < {audit['min_distance_mm_threshold']} mm "
                f"from {v['nearest_protected_mesh']})"
                if v.get("min_distance_mm") is not None
                else f"{v['source_id']} ({v['mesh']}: {v.get('reason')})"
            )
            for v in audit["violations"]
        )
        raise TrainingGuardError(
            f"REFUSED: {len(audit['violations'])} hard-negative window(s) failed >= "
            f"{audit['min_distance_mm_threshold']:.2f} mm 3D KD-tree exclusion guard: {details}"
        )
    return audit


# ------------------------------------------------------------------------------------------
# Physics-driven cross-scroll augmentation (scale 7.91-9.36 um, affine, z-jitter, z-snap)
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AugConfig:
    patch_size: int = 384
    input_depth: int = 17
    scale_min_um: float = 7.91
    scale_max_um: float = 9.362
    scale_prob: float = 0.75
    rot_deg: float = 15.0
    shear_deg: float = 4.0
    affine_prob: float = 0.75
    d4_prob: float = 1.0
    z_jitter: int = 3
    z_jitter_prob: float = 1.0
    z_snap_prob: float = 0.35
    z_snap_max_shift: int = 3
    gain_range: tuple[float, float] = (0.92, 1.08)
    bias_range: tuple[float, float] = (-6.0, 6.0)
    noise_std_max: float = 3.0
    photometric_prob: float = 0.5
    scan_transfer_prob: float = 0.0
    scan_transfer_kernel: str = "builtin:pooled_to_native_pherc0814"
    scan_transfer_noise_amp: float = 0.5
    scan_transfer_sigma_xy: float = 4.0
    scan_transfer_sigma_z: float = 1.5
    scan_transfer_skip_native: bool = True
    native_psf_blur_prob: float = 0.0
    native_psf_sigma_z: float = 0.8
    native_psf_sigma_xy: float = 0.6
    native_psf_noise_amp: float = 0.25
    z_resample_order: int = 1
    norm_mode: str = "robust_mad"  # "robust_mad" (UNet/Full3D/DinoVol) | "v8in_clip200" (resnet3d50_v8in)
    pos_boundary_ignore_px: int = 0
    canonical_z_center: bool = False


# Exact 5x9x9 least-squares 3D PSF kernel (ScrollPrize/villa PR #2512: PHerc0814 pooled 2.4um -> native 9.362um)
POOLED_TO_NATIVE_PHERC0814_KERNEL_5X9X9: tuple[tuple[tuple[float, ...], ...], ...] = (
    (
        (0.022304, -0.041544, 0.015526, -0.017404, 0.016963, -0.024973, -0.010299, 0.036926, -0.036084),
        (-0.037390, 0.050696, -0.013878, 0.021779, -0.028384, 0.040975, -0.006657, -0.044822, 0.050266),
        (-0.003713, -0.009052, 0.012185, -0.025355, 0.002018, -0.052736, 0.039705, 0.019242, -0.046197),
        (0.011232, -0.006958, -0.034656, 0.027481, 0.008969, 0.044907, -0.055606, 0.000143, 0.030277),
        (0.006136, 0.015732, 0.008764, -0.028408, -0.013252, 0.015631, 0.021223, -0.011140, -0.015899),
        (-0.012017, -0.027245, 0.011201, 0.025647, 0.025329, -0.032911, 0.015346, -0.026464, 0.016364),
        (0.028049, 0.007784, -0.002345, -0.040138, -0.000960, 0.009654, -0.024607, 0.025269, -0.011235),
        (-0.033783, 0.002959, -0.005949, 0.021572, -0.006040, 0.006388, 0.006752, -0.010316, 0.006578),
        (-0.004040, 0.017031, -0.026747, 0.025821, -0.031151, 0.011907, -0.002024, -0.003876, -0.009812),
    ),
    (
        (-0.017321, 0.029023, -0.006403, 0.038614, -0.069809, 0.057336, -0.012498, -0.024113, 0.019137),
        (0.024265, -0.024703, -0.000001, -0.060008, 0.091130, -0.071029, 0.030519, 0.007697, -0.020703),
        (-0.006313, 0.006890, 0.007396, 0.045144, -0.061448, 0.059290, -0.036487, 0.012313, 0.013522),
        (-0.026124, 0.032345, -0.035478, 0.020808, 0.061158, -0.035630, 0.028884, 0.005212, -0.020303),
        (0.033598, -0.055548, 0.088472, -0.018966, 0.080684, -0.005772, 0.017606, -0.011535, 0.026046),
        (-0.037370, 0.051741, -0.034697, 0.075897, -0.038871, 0.092109, -0.042361, 0.006092, -0.016178),
        (0.031305, -0.034218, 0.041082, -0.049548, 0.044396, -0.023204, -0.000744, 0.024392, -0.016564),
        (0.006195, -0.008322, -0.020527, 0.005306, -0.040180, 0.026083, 0.009480, -0.027736, 0.025617),
        (-0.001111, -0.013064, 0.046610, -0.053002, 0.068914, -0.045718, -0.003722, 0.016301, -0.011706),
    ),
    (
        (0.027509, -0.016220, -0.014300, 0.009199, 0.028364, -0.013444, 0.022975, -0.011571, 0.008479),
        (-0.042056, 0.033514, -0.013413, 0.024874, -0.029092, 0.009299, -0.027875, 0.013620, -0.012437),
        (0.047590, -0.071494, 0.032837, -0.029550, 0.018538, 0.002769, 0.018695, -0.013422, 0.010532),
        (-0.030195, 0.035787, 0.012968, 0.055665, -0.038096, 0.092877, -0.066200, 0.012108, 0.006411),
        (-0.006683, 0.026899, -0.005226, 0.038552, 0.147575, -0.030543, 0.050444, 0.020736, -0.021475),
        (0.025867, -0.037214, 0.033942, 0.033977, 0.039806, 0.059755, 0.002282, -0.004054, 0.005676),
        (-0.018248, 0.008896, -0.012585, 0.026280, -0.026804, 0.033544, -0.010462, -0.016487, 0.011460),
        (0.005609, -0.010251, 0.008632, -0.001244, 0.009513, -0.031550, -0.000832, 0.041095, -0.036962),
        (-0.000841, 0.008393, -0.027074, 0.029185, -0.050568, 0.050069, -0.031222, -0.001955, 0.003301),
    ),
    (
        (-0.003387, -0.012929, 0.021333, -0.021335, 0.020940, -0.016227, 0.008356, -0.006416, 0.005956),
        (0.003691, 0.002030, 0.010059, -0.032516, 0.034671, -0.011227, -0.006107, 0.004268, 0.002064),
        (-0.026683, 0.070023, -0.043432, 0.042754, -0.059433, 0.055489, -0.010416, -0.014915, -0.001593),
        (0.066793, -0.114158, 0.024531, 0.045359, 0.044475, -0.065827, 0.051879, -0.000498, 0.001868),
        (-0.054642, 0.078651, 0.031247, 0.013649, 0.058150, 0.074951, -0.015486, -0.012927, 0.013573),
        (0.020506, -0.057455, -0.004027, 0.045659, 0.061074, -0.009998, 0.065004, -0.017952, -0.003659),
        (0.010591, 0.006992, 0.041397, -0.040726, 0.022224, 0.012190, -0.011679, -0.005498, 0.003151),
        (-0.038515, 0.021409, -0.024305, -0.012643, 0.043615, -0.010708, -0.031934, 0.032211, -0.011223),
        (0.011092, 0.018697, -0.027380, 0.037741, -0.058958, 0.025344, 0.012576, -0.009725, 0.002781),
    ),
    (
        (-0.013127, 0.005402, -0.009433, 0.009890, 0.003104, -0.000495, -0.011225, 0.008499, -0.015558),
        (0.000466, 0.007327, 0.003527, 0.018523, -0.016845, 0.019342, -0.040312, 0.045090, -0.010945),
        (0.016129, -0.040956, 0.007546, -0.024182, 0.005522, -0.025644, 0.051994, -0.051493, 0.017572),
        (-0.043165, 0.062271, -0.012138, -0.004832, 0.016400, 0.017033, -0.042057, 0.012931, -0.015870),
        (0.033273, -0.035752, 0.002376, 0.015570, 0.031871, 0.012222, 0.018494, 0.015662, -0.012157),
        (-0.035051, 0.043556, -0.037601, 0.049341, -0.005107, 0.078229, -0.036658, 0.019338, 0.007209),
        (0.000005, -0.002443, -0.022159, -0.006883, -0.003952, 0.011654, 0.009370, -0.002702, -0.031030),
        (0.026479, -0.019197, 0.021216, 0.009540, -0.034586, 0.033758, -0.007123, -0.018532, 0.032194),
        (-0.021356, 0.003426, 0.001634, -0.032860, 0.053319, -0.049783, 0.004753, 0.036619, -0.040616),
    ),
)
BUILTIN_SCAN_TRANSFER_KERNELS: dict[str, tuple[tuple[tuple[float, ...], ...], ...]] = {
    "pooled_to_native_pherc0814": POOLED_TO_NATIVE_PHERC0814_KERNEL_5X9X9,
}


def load_scan_transfer_kernel(spec: str) -> np.ndarray:
    """Load a 3D odd-shaped ScanTransfer PSF kernel from ``builtin:<name>``, ``.json``, or ``.npz``."""
    raw = str(spec or "").strip()
    if raw.startswith("builtin:"):
        name = raw[len("builtin:") :].strip()
        if name not in BUILTIN_SCAN_TRANSFER_KERNELS:
            raise TrainingGuardError(
                f"unknown builtin ScanTransfer kernel {name!r}; available: {sorted(BUILTIN_SCAN_TRANSFER_KERNELS)}"
            )
        kernel = np.asarray(BUILTIN_SCAN_TRANSFER_KERNELS[name], dtype=np.float32)
    else:
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"ScanTransfer kernel not found: {path}")
        if path.suffix.lower() == ".npz":
            kernel = np.asarray(np.load(path)["kernel"], dtype=np.float32)
        else:
            kernel = np.asarray(json.loads(path.read_text(encoding="utf-8"))["kernel"], dtype=np.float32)
    if kernel.ndim != 3 or any(size % 2 == 0 for size in kernel.shape):
        raise TrainingGuardError(f"ScanTransfer kernel must be 3D with odd sizes, got {kernel.shape}")
    return kernel


class ScanTransfer:
    """PR #2512 pooled-to-native 3D PSF + smooth 3D random-field batch augmentation (skipping native9)."""

    def __init__(
        self,
        kernel: np.ndarray,
        *,
        probability: float = 0.5,
        noise_amplitude: float = 0.5,
        noise_sigma_xy: float = 4.0,
        noise_sigma_z: float = 1.5,
        device: Any = None,
        generator: Any = None,
    ) -> None:
        import torch

        prob = float(probability)
        if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
            raise TrainingGuardError(f"ScanTransfer probability must lie in [0, 1], got {probability!r}")
        k = torch.as_tensor(np.asarray(kernel, dtype=np.float32), device=device)
        if k.ndim != 3 or any(int(s) % 2 == 0 for s in k.shape):
            raise TrainingGuardError(f"ScanTransfer kernel must be 3D with odd sizes, got {tuple(k.shape)}")
        self.kernel = k[None, None]
        kz, ky, kx = (int(s) for s in k.shape)
        self.pad = (kx // 2, kx // 2, ky // 2, ky // 2, kz // 2, kz // 2)
        self.p = prob
        self.amp = float(noise_amplitude)
        self.gxy = self._gauss1d(float(noise_sigma_xy), device)
        self.gz = self._gauss1d(float(noise_sigma_z), device)
        self.generator = generator
        self.last_applied_count = 0

    @staticmethod
    def _gauss1d(sigma: float, device: Any):
        import torch

        sig = max(float(sigma), 1e-3)
        radius = max(1, math.ceil(3.0 * sig))
        x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / sig) ** 2)
        return k / k.sum()

    def _smooth_noise(self, shape: tuple[int, ...], device: Any):
        import torch
        import torch.nn.functional as F

        noise = torch.randn(shape, device=device, generator=self.generator)
        for dim, g in ((2, self.gz), (3, self.gxy), (4, self.gxy)):
            k = g.view([1, 1] + [len(g) if d == dim else 1 for d in (2, 3, 4)])
            pad = [0, 0, 0, 0, 0, 0]
            pad[(4 - dim) * 2] = pad[(4 - dim) * 2 + 1] = len(g) // 2
            noise = F.conv3d(F.pad(noise, pad, mode="replicate"), k)
        return noise / (noise.flatten(1).std(1).view(-1, 1, 1, 1, 1) + 1e-6)

    def __call__(self, image, eligible=None):
        """Apply ScanTransfer to eligible samples in ``(B, 1, Z, Y, X)``."""
        import torch
        import torch.nn.functional as F

        self.last_applied_count = 0
        if self.p <= 0.0:
            return image
        if image.ndim != 5 or image.shape[1] != 1:
            raise ValueError(f"ScanTransfer expects (B, 1, Z, Y, X), got {tuple(image.shape)}")
        with torch.no_grad():
            selected = torch.rand(image.shape[0], device=image.device, generator=self.generator) < self.p
            if eligible is not None:
                selected = selected & eligible.to(device=image.device, dtype=torch.bool).view(-1)
            n_sel = int(selected.sum().item())
            if n_sel == 0:
                return image
            x = image[selected].float()
            mean = x.flatten(1).mean(1).view(-1, 1, 1, 1, 1)
            std = x.flatten(1).std(1).view(-1, 1, 1, 1, 1) + 1e-6
            y = F.conv3d(F.pad(x, self.pad, mode="replicate"), self.kernel.to(device=x.device))
            y = (y - y.flatten(1).mean(1).view(-1, 1, 1, 1, 1)) / (y.flatten(1).std(1).view(-1, 1, 1, 1, 1) + 1e-6)
            y = y * std + mean
            if self.amp > 0.0:
                y = y + self.amp * std * self._smooth_noise(tuple(y.shape), y.device)
            out = image.clone()
            out[selected] = y.to(image.dtype)
            self.last_applied_count = n_sel
            return out


class Native3DPSFBlur:
    """Anisotropic 3D Gaussian PSF + correlated noise domain randomization for ALL scans (including native9).

    Simulates synchrotron beamline / detector PSF variation across native 8.64-9.362 um scrolls
    without requiring pooled 2.4 um donors. Preserves per-sample robust-normalized mean & std.
    """

    def __init__(
        self,
        *,
        probability: float = 0.0,
        max_sigma_z: float = 0.8,
        max_sigma_xy: float = 0.6,
        noise_amplitude: float = 0.25,
        noise_sigma_xy: float = 3.5,
        noise_sigma_z: float = 1.2,
        device: Any = None,
        generator: Any = None,
    ) -> None:
        prob = float(probability)
        if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
            raise TrainingGuardError(f"Native3DPSFBlur probability must lie in [0, 1], got {probability!r}")
        if float(max_sigma_z) < 0.0 or float(max_sigma_xy) < 0.0 or float(noise_amplitude) < 0.0:
            raise TrainingGuardError(
                f"Native3DPSFBlur sigmas and noise_amplitude must be >= 0, got "
                f"sigma_z={max_sigma_z!r}, sigma_xy={max_sigma_xy!r}, noise_amp={noise_amplitude!r}"
            )
        self.p = prob
        self.max_sigma_z = float(max_sigma_z)
        self.max_sigma_xy = float(max_sigma_xy)
        self.amp = float(noise_amplitude)
        self.gxy_noise = ScanTransfer._gauss1d(float(noise_sigma_xy), device)
        self.gz_noise = ScanTransfer._gauss1d(float(noise_sigma_z), device)
        self.generator = generator
        self.last_applied_count = 0

    def _smooth_noise(self, shape: tuple[int, ...], device: Any):
        import torch
        import torch.nn.functional as F

        noise = torch.randn(shape, device=device, generator=self.generator)
        for dim, g in ((2, self.gz_noise.to(device)), (3, self.gxy_noise.to(device)), (4, self.gxy_noise.to(device))):
            k = g.view([1, 1] + [len(g) if d == dim else 1 for d in (2, 3, 4)])
            pad = [0, 0, 0, 0, 0, 0]
            pad[(4 - dim) * 2] = pad[(4 - dim) * 2 + 1] = len(g) // 2
            noise = F.conv3d(F.pad(noise, pad, mode="replicate"), k)
        return noise / (noise.flatten(1).std(1).view(-1, 1, 1, 1, 1) + 1e-6)

    def __call__(self, image):
        import torch
        import torch.nn.functional as F

        self.last_applied_count = 0
        if self.p <= 0.0:
            return image
        if image.ndim != 5 or image.shape[1] != 1:
            raise ValueError(f"Native3DPSFBlur expects (B, 1, Z, Y, X), got {tuple(image.shape)}")
        with torch.no_grad():
            selected = torch.rand(image.shape[0], device=image.device, generator=self.generator) < self.p
            n_sel = int(selected.sum().item())
            if n_sel == 0:
                return image
            out = image.clone()
            indices = torch.nonzero(selected, as_tuple=False).view(-1).tolist()
            for idx in indices:
                x = image[idx : idx + 1].float()
                mean = x.flatten(1).mean(1).view(-1, 1, 1, 1, 1)
                std = x.flatten(1).std(1).view(-1, 1, 1, 1, 1) + 1e-6
                y = x
                u_z = float(torch.rand(1, device=image.device, generator=self.generator).item())
                u_xy = float(torch.rand(1, device=image.device, generator=self.generator).item())
                if self.max_sigma_z > 0.0:
                    lo_z = min(0.3, self.max_sigma_z)
                    sz = lo_z + u_z * (self.max_sigma_z - lo_z)
                    gz = ScanTransfer._gauss1d(sz, x.device)
                    pz = len(gz) // 2
                    y = F.conv3d(F.pad(y, (0, 0, 0, 0, pz, pz), mode="replicate"), gz.view(1, 1, -1, 1, 1))
                if self.max_sigma_xy > 0.0:
                    lo_xy = min(0.2, self.max_sigma_xy)
                    sxy = lo_xy + u_xy * (self.max_sigma_xy - lo_xy)
                    gxy = ScanTransfer._gauss1d(sxy, x.device)
                    pxy = len(gxy) // 2
                    y = F.conv3d(F.pad(y, (0, 0, pxy, pxy, 0, 0), mode="replicate"), gxy.view(1, 1, 1, -1, 1))
                    y = F.conv3d(F.pad(y, (pxy, pxy, 0, 0, 0, 0), mode="replicate"), gxy.view(1, 1, 1, 1, -1))
                y = (y - y.flatten(1).mean(1).view(-1, 1, 1, 1, 1)) / (y.flatten(1).std(1).view(-1, 1, 1, 1, 1) + 1e-6)
                y = y * std + mean
                if self.amp > 0.0:
                    y = y + self.amp * std * self._smooth_noise(tuple(y.shape), x.device)
                out[idx : idx + 1] = y.to(image.dtype)
            self.last_applied_count = n_sel
            return out


def extract_centerline_mask(ink_mask: np.ndarray, *, width_px: int = 3) -> np.ndarray:
    """Extract a ``width_px``-wide medial centreline strictly inside ``ink_mask`` (pure SciPy/NumPy).

    Uses strict 3x3 EDT local maxima (no ``dist <= 1.5`` perimeter-ring bloat), preserving thin
    1-2 px strokes while keeping thick strokes to a true ``width_px`` medial spine.
    """
    ink = np.asarray(ink_mask, dtype=bool)
    if not ink.any():
        return np.zeros_like(ink, dtype=bool)
    dist = ndimage.distance_transform_edt(ink)
    local_max = dist >= (ndimage.maximum_filter(dist, size=3) - 1e-6)
    ridge = ink & local_max
    if not ridge.any():
        ridge = ink.copy()
    radius = max(0, (int(width_px) - 1) // 2)
    if radius > 0:
        ridge = ndimage.binary_dilation(ridge, structure=np.ones((3, 3), dtype=bool), iterations=radius) & ink
    return ridge


def build_certain_blank_mask(
    ink_labels: np.ndarray,
    supervision_mask: np.ndarray,
    *,
    margin_px: int = 16,
) -> np.ndarray:
    """Return verified blank papyrus pixels ``sup & (~ink) & (EDT(~ink) >= margin_px)`` (ScribblePU)."""
    ink2d = np.asarray(ink_labels, dtype=bool)
    sup2d = np.asarray(supervision_mask, dtype=bool)
    if ink2d.shape != sup2d.shape:
        raise ValueError(f"Shape mismatch: ink {ink2d.shape} vs supervision {sup2d.shape}")
    if ink2d.any():
        far = ndimage.distance_transform_edt(~ink2d) >= float(margin_px)
    else:
        far = np.ones_like(ink2d, dtype=bool)
    return sup2d & (~ink2d) & far


def build_ring_negative_mask(
    ink_labels: np.ndarray,
    supervision_mask: np.ndarray,
    *,
    gap_px: int = 2,
    shell_px: int = 6,
) -> np.ndarray:
    """Return a 2D ring shell of supervised non-ink pixels at ``gap_px <= EDT(~ink) <= shell_px``."""
    ink2d = np.asarray(ink_labels, dtype=bool)
    sup2d = np.asarray(supervision_mask, dtype=bool)
    if not ink2d.any():
        return np.zeros_like(ink2d, dtype=bool)
    dist = ndimage.distance_transform_edt(~ink2d)
    return sup2d & (~ink2d) & (dist >= float(gap_px)) & (dist <= float(shell_px))


def apply_pos_boundary_ignore_mask(
    ink_labels: np.ndarray,
    supervision_mask: np.ndarray,
    *,
    ignore_px: int = 12,
) -> np.ndarray:
    """Exclude ambiguous brush-bloom boundary band (``<= ignore_px``) while NEVER erasing thin strokes.

    - Outside strokes: blank pixels with ``0 < EDT(~ink) <= ignore_px`` are ignored.
    - Inside strokes: wide components (``max_EDT > ignore_px``, i.e. width ``> 2 * ignore_px``) keep their
      interior core ``EDT(ink) > ignore_px``; thin components (``max_EDT <= ignore_px``) fall back cleanly
      to their inner medial core ``EDT(ink) >= max(1.0, 0.5 * max_EDT)`` so thin strokes are never eroded away.
    """
    ign = int(ignore_px)
    ink2d = np.asarray(ink_labels, dtype=bool)
    sup2d = np.asarray(supervision_mask, dtype=bool)
    if ign <= 0 or not ink2d.any() or not sup2d.any():
        return sup2d

    dist_out = ndimage.distance_transform_edt(~ink2d)
    outer_ignore = (~ink2d) & (dist_out <= float(ign))

    dist_in = ndimage.distance_transform_edt(ink2d)
    labeled, n_comp = ndimage.label(ink2d)
    ink_keep = np.zeros_like(ink2d, dtype=bool)
    if n_comp > 0:
        slices = ndimage.find_objects(labeled)
        for comp_id, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            comp = labeled[sl] == comp_id
            d_sub = dist_in[sl]
            r_max = float(d_sub[comp].max())
            if r_max > float(ign):
                keep_sub = comp & (d_sub > float(ign))
            else:
                keep_sub = comp & (d_sub >= max(1.0, 0.5 * r_max))
            if not keep_sub.any():
                keep_sub = comp
            ink_keep[sl] |= keep_sub

    inner_ignore = ink2d & (~ink_keep)
    eff_sup = sup2d & (~outer_ignore) & (~inner_ignore)
    if not eff_sup.any():
        fallback = sup2d & ink_keep
        return fallback if fallback.any() else sup2d
    return eff_sup


def compute_canonical_z_peak_offset(
    stack_zyx: np.ndarray,
    valid_hw: np.ndarray | None = None,
    *,
    target_offset: int = -2,
    max_applied_shift: int = 2,
    search_radius: int = 5,
    max_pixels: int = 16384,
) -> int:
    """Label-free canonical VC3D papyrus-peak registration shift clamped to ``[-max_applied_shift, +max_applied_shift]``.

    Locates the bright papyrus core peak ``pk_idx`` within ``center +/- search_radius`` (zero-copy on
    uint8 mmap) and returns ``clamp((pk_idx - center) - target_offset, -max_applied_shift, +max_applied_shift)``.
    Default ``target_offset = -2`` matches the VC3D recto-surface convention (papyrus core sits ~2 slices
    below the ink mesh, preserving pretrained ``ink_8um_v8in``'s Z operating point and preventing >2-slice
    edge truncation on 21-slice pooled donors).
    """
    st = np.asarray(stack_zyx)
    z_depth = int(st.shape[0])
    if z_depth < 5:
        return 0
    if valid_hw is not None:
        val = np.asarray(valid_hw, dtype=bool)
        ys, xs = np.nonzero(val)
    else:
        ys = np.arange(0, st.shape[1], max(1, st.shape[1] // 64), dtype=np.int64)
        xs = np.arange(0, st.shape[2], max(1, st.shape[2] // 64), dtype=np.int64)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        ys, xs = gy.ravel(), gx.ravel()
    if ys.size == 0:
        return 0
    if ys.size > int(max_pixels):
        step = max(1, ys.size // int(max_pixels))
        ys, xs = ys[::step], xs[::step]
    prof = st[:, ys, xs].astype(np.float32).mean(axis=1)
    sm = ndimage.uniform_filter1d(prof, size=min(3, z_depth))
    center = z_depth // 2
    rad = max(1, int(search_radius))
    lo = max(0, center - rad)
    hi = min(z_depth - 1, center + rad)
    pk_idx = int(np.argmax(sm[lo : hi + 1]) + lo)
    raw_shift = int(pk_idx - center) - int(target_offset)
    lim = max(0, int(max_applied_shift))
    return max(-lim, min(lim, raw_shift))


def shift_stack_z_canonical(stack_zyx: np.ndarray, offset: int) -> np.ndarray:
    """Shift a ``[Z, H, W]`` stack so slice ``center + offset`` moves to ``center`` (edge-clamped)."""
    off = int(offset)
    if off == 0:
        return stack_zyx
    z_depth = int(stack_zyx.shape[0])
    idx = np.clip(np.arange(z_depth, dtype=np.int64) + off, 0, z_depth - 1)
    return stack_zyx[idx]


def compute_v8in_scroll_norm_stats(
    stack_zyx: np.ndarray,
    valid_hw: np.ndarray | None = None,
    *,
    clip_max: int = 200,
    in_depth: int = 24,
    max_pixels: int = 16384,
) -> tuple[float, float]:
    """Compute label-free scroll/volume reference ``(mean, std)`` in ``v8in`` ``[0, clip_max]/255`` space."""
    st = np.asarray(stack_zyx)
    z_depth = int(st.shape[0])
    if z_depth > int(in_depth):
        z0 = (z_depth - int(in_depth)) // 2
        z_sl = slice(z0, z0 + int(in_depth))
    else:
        z_sl = slice(0, z_depth)
    if valid_hw is not None:
        val = np.asarray(valid_hw, dtype=bool)
        ys, xs = np.nonzero(val)
    else:
        ys = np.arange(0, st.shape[1], max(1, st.shape[1] // 64), dtype=np.int64)
        xs = np.arange(0, st.shape[2], max(1, st.shape[2] // 64), dtype=np.int64)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        ys, xs = gy.ravel(), gx.ravel()
    if ys.size == 0:
        return 0.0, 1.0
    if ys.size > int(max_pixels):
        step = max(1, ys.size // int(max_pixels))
        ys, xs = ys[::step], xs[::step]
    vals = np.clip(st[z_sl, ys, xs].astype(np.float32), 0.0, float(clip_max)) / 255.0
    mu = float(vals.mean())
    sd = float(vals.std())
    return mu, sd


def resolve_z_jitter_config(
    z_jitter: int | None,
    z_jitter_max: int | None,
    z_jitter_prob: float = 1.0,
) -> tuple[int, float]:
    """Resolve and validate ``(z_jitter_max, z_jitter_prob)`` without silent flag drift."""
    if z_jitter is not None and z_jitter_max is not None and int(z_jitter) != int(z_jitter_max):
        raise TrainingGuardError(
            f"conflicting Z-jitter flags: --z-jitter={z_jitter} vs --z-jitter-max={z_jitter_max}"
        )
    resolved_max = 3 if (z_jitter is None and z_jitter_max is None) else int(
        z_jitter_max if z_jitter_max is not None else z_jitter
    )
    if resolved_max < 0:
        raise TrainingGuardError(f"z_jitter_max must be >= 0 (got {resolved_max!r})")
    prob = float(z_jitter_prob)
    if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
        raise TrainingGuardError(f"--z-jitter-prob must lie in [0.0, 1.0] (got {z_jitter_prob!r})")
    return resolved_max, prob


def compute_local_z_peak_offset(slab: np.ndarray, *, max_shift: int = 3) -> int:
    """Estimate the 3-layer smoothed CT papyrus peak offset relative to the slab center."""
    depth = slab.shape[0]
    if depth < 5:
        return 0
    # Subsample spatially for speed; ignore zero-masked columns
    sub = slab[:, ::4, ::4].astype(np.float32)
    valid = sub.max(axis=0) > 0
    if not valid.any():
        return 0
    profile = sub[:, valid].mean(axis=1)
    smooth = (profile[:-2] + profile[1:-1] + profile[2:]) / 3.0
    center_idx = (depth - 2) // 2
    lo = max(0, center_idx - int(max_shift))
    hi = min(smooth.size - 1, center_idx + int(max_shift))
    best = lo + int(np.argmax(smooth[lo : hi + 1]))
    return int(best - center_idx)


def _resample_z_catmull_rom(slab: np.ndarray, new_z: int) -> np.ndarray:
    """Vectorized 4-tap Catmull-Rom cubic resampling along axis 0 (Z) with replicate edge clamping.

    Preserves exact integer endpoints, reproduces constant/linear depth profiles identically,
    eliminates linear half-integer Z-blur, and runs >15x faster than 3D ``scipy.ndimage.zoom(order=3)``.
    """
    arr = np.asarray(slab, dtype=np.float32)
    z_in = int(arr.shape[0])
    target_z = int(new_z)
    if target_z == z_in:
        return arr
    if target_z <= 1:
        coords = np.array([0.5 * float(z_in - 1)], dtype=np.float32)
    else:
        coords = np.linspace(0.0, float(z_in - 1), target_z, dtype=np.float32)
    i0 = np.floor(coords).astype(np.int32)
    t = (coords - i0)[:, None, None]
    im1 = np.clip(i0 - 1, 0, z_in - 1)
    i0_c = np.clip(i0, 0, z_in - 1)
    i1 = np.clip(i0 + 1, 0, z_in - 1)
    i2 = np.clip(i0 + 2, 0, z_in - 1)
    t2 = t * t
    t3 = t2 * t
    w_m1 = 0.5 * (-t + 2.0 * t2 - t3)
    w_0 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
    w_1 = 0.5 * (t + 4.0 * t2 - 3.0 * t3)
    w_2 = 0.5 * (-t2 + t3)
    return w_m1 * arr[im1] + w_0 * arr[i0_c] + w_1 * arr[i1] + w_2 * arr[i2]


def _resample_slab_scale(
    slab: np.ndarray,
    masks: list[np.ndarray],
    scale_factor: float,
    *,
    resample_z: bool = True,
    order: int = 1,
    min_z: int = 17,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Resample ``slab`` ([Z, H, W]) and 2D binary ``masks`` by isotropic physical ``scale_factor``.

    ``order=3`` uses vectorized NumPy 4-tap Catmull-Rom cubic along Z + Pillow SIMD bilinear along XY
    (zero linear-Z blur, ~14-24x faster than 3D ``scipy.ndimage.zoom(order=3)``). ``order=1`` retains
    exact legacy ``scipy.ndimage.zoom`` behavior.
    """
    ord_int = int(order)
    if ord_int not in (1, 3):
        raise TrainingGuardError(f"z_resample_order must be 1 or 3, got {order!r}")
    if abs(scale_factor - 1.0) < 1e-3:
        return slab, masks
    z_in, h_in, w_in = slab.shape
    new_h = max(16, round(h_in * scale_factor))
    new_w = max(16, round(w_in * scale_factor))
    new_z = max(int(min_z), round(z_in * scale_factor)) if resample_z else z_in
    if ord_int == 3:
        from PIL import Image

        z_cubic = _resample_z_catmull_rom(slab, new_z)
        z_u8 = np.clip(np.rint(z_cubic), 0.0, 255.0).astype(np.uint8)
        if (new_h, new_w) == (h_in, w_in):
            slab_out = z_u8
            masks_out = [np.asarray(m, dtype=bool).copy() for m in masks]
        else:
            slab_out = np.empty((new_z, new_h, new_w), dtype=np.uint8)
            for zi in range(new_z):
                slab_out[zi] = np.asarray(
                    Image.fromarray(z_u8[zi], mode="L").resize((new_w, new_h), Image.Resampling.BILINEAR)
                )
            masks_out = [
                np.asarray(
                    Image.fromarray(np.asarray(m, dtype=np.uint8) * 255, mode="L").resize(
                        (new_w, new_h), Image.Resampling.NEAREST
                    )
                )
                > 0
                for m in masks
            ]
        return slab_out, masks_out

    zoom_factors = (new_z / z_in, new_h / h_in, new_w / w_in)
    slab_out = ndimage.zoom(slab.astype(np.float32), zoom_factors, order=1, mode="nearest")
    slab_out = np.clip(np.rint(slab_out), 0.0, 255.0).astype(np.uint8)
    mask_zoom = (new_h / h_in, new_w / w_in)
    masks_out = [
        (ndimage.zoom(m.astype(np.uint8), mask_zoom, order=0, mode="constant", cval=0) > 0)
        for m in masks
    ]
    return slab_out, masks_out


def _center_crop_or_pad(
    slab: np.ndarray,
    masks: list[np.ndarray],
    target_hw: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Center-crop or zero-pad ``[Z, H, W]`` and 2D masks to exact ``(target_hw, target_hw)``."""
    z, h, w = slab.shape
    out_slab = np.zeros((z, target_hw, target_hw), dtype=slab.dtype)
    out_masks = [np.zeros((target_hw, target_hw), dtype=bool) for _ in masks]
    src_r0 = max(0, (h - target_hw) // 2)
    src_c0 = max(0, (w - target_hw) // 2)
    dst_r0 = max(0, (target_hw - h) // 2)
    dst_c0 = max(0, (target_hw - w) // 2)
    copy_h = min(h, target_hw)
    copy_w = min(w, target_hw)
    out_slab[:, dst_r0 : dst_r0 + copy_h, dst_c0 : dst_c0 + copy_w] = slab[
        :, src_r0 : src_r0 + copy_h, src_c0 : src_c0 + copy_w
    ]
    for dst_m, src_m in zip(out_masks, masks, strict=True):
        dst_m[dst_r0 : dst_r0 + copy_h, dst_c0 : dst_c0 + copy_w] = src_m[
            src_r0 : src_r0 + copy_h, src_c0 : src_c0 + copy_w
        ]
    return out_slab, out_masks


def augment_training_sample(
    slab_zyx: np.ndarray,
    ink_yx: np.ndarray,
    sup_yx: np.ndarray,
    valid_yx: np.ndarray,
    *,
    src_pixel_um: float,
    cfg: AugConfig,
    rng: np.random.Generator,
    canonical_z_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply cross-scroll voxel-scale, single-pass affine, D4, z-snap/z-jitter, and robust_mad norm.

    Input ``slab_zyx`` should be an oversized crop (e.g., ``>= patch_size * 1.35``) of ``uint8 [Z, H, W]``
    with ``Z >= cfg.input_depth``. Returns ``(norm_patch [1, input_depth, P, P], ink [P, P], sup [P, P], valid [P, P])``.
    """
    slab = np.asarray(slab_zyx, dtype=np.uint8)
    masks = [
        np.asarray(ink_yx, dtype=bool),
        np.asarray(sup_yx, dtype=bool),
        np.asarray(valid_yx, dtype=bool),
    ]

    # 1. Multi-scale physical voxel spacing augmentation (7.91 - 9.362 um)
    if rng.random() < cfg.scale_prob and cfg.scale_max_um > cfg.scale_min_um:
        target_um = float(rng.uniform(cfg.scale_min_um, cfg.scale_max_um))
        scale_factor = float(src_pixel_um) / target_um
        slab, masks = _resample_slab_scale(
            slab,
            masks,
            scale_factor,
            resample_z=(slab.shape[0] >= cfg.input_depth + 4),
            order=int(cfg.z_resample_order),
            min_z=int(cfg.input_depth),
        )

    # 2. Single-pass continuous small-angle rotation + shear about crop center
    if rng.random() < cfg.affine_prob and (cfg.rot_deg > 0 or cfg.shear_deg > 0):
        angle = math.radians(float(rng.uniform(-cfg.rot_deg, cfg.rot_deg)))
        shear = math.tan(math.radians(float(rng.uniform(-cfg.shear_deg, cfg.shear_deg))))
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=np.float64)
        sh = np.array([[1.0, 0.0], [shear, 1.0]], dtype=np.float64)
        mat = rot @ sh
        centre = np.array([(slab.shape[1] - 1) / 2.0, (slab.shape[2] - 1) / 2.0], dtype=np.float64)
        offset = centre - mat @ centre
        warped_slab = np.empty_like(slab)
        for z_idx in range(slab.shape[0]):
            plane = ndimage.affine_transform(
                slab[z_idx].astype(np.float32), mat, offset=offset, order=1, mode="constant", cval=0.0
            )
            warped_slab[z_idx] = np.clip(np.rint(plane), 0.0, 255.0).astype(np.uint8)
        slab = warped_slab
        masks = [
            ndimage.affine_transform(m.astype(np.uint8), mat, offset=offset, order=0, mode="constant", cval=0) > 0
            for m in masks
        ]

    # 2b. Optional positive brush-bloom boundary ignore band computed on oversize crop (before final crop!)
    if int(getattr(cfg, "pos_boundary_ignore_px", 0)) > 0:
        masks[1] = apply_pos_boundary_ignore_mask(
            masks[0], masks[1], ignore_px=int(cfg.pos_boundary_ignore_px)
        )

    # 3. Center crop/pad to target patch_size
    slab, masks = _center_crop_or_pad(slab, masks, cfg.patch_size)
    ink_m, sup_m, valid_m = masks

    # 4. Full D4 dihedral augmentation
    if rng.random() < cfg.d4_prob:
        k = int(rng.integers(0, 4))
        if k:
            slab = np.rot90(slab, k, axes=(1, 2))
            ink_m = np.rot90(ink_m, k)
            sup_m = np.rot90(sup_m, k)
            valid_m = np.rot90(valid_m, k)
        if rng.random() < 0.5:
            slab = slab[:, :, ::-1]
            ink_m = ink_m[:, ::-1]
            sup_m = sup_m[:, ::-1]
            valid_m = valid_m[:, ::-1]

    # 5. Depth selection: optional label-free canonical papyrus-peak centering, then resample shorter
    #    pooled donor stacks cleanly along Z when depth < cfg.input_depth, then z-snap + z-jitter.
    if bool(getattr(cfg, "canonical_z_center", False)) and int(canonical_z_offset) != 0:
        slab = shift_stack_z_canonical(slab, int(canonical_z_offset))
    depth = slab.shape[0]
    if depth < cfg.input_depth:
        if int(cfg.z_resample_order) == 3:
            z_rs = _resample_z_catmull_rom(slab, int(cfg.input_depth))
        else:
            z_rs = ndimage.zoom(slab.astype(np.float32), (float(cfg.input_depth) / float(depth), 1.0, 1.0), order=1, mode="nearest")
        slab = np.clip(np.rint(z_rs), 0.0, 255.0).astype(np.uint8)
        depth = slab.shape[0]
    lo_off, hi_off = fi.feasible_offset_range(depth, cfg.input_depth)
    z_offset = 0
    if rng.random() < cfg.z_snap_prob:
        z_offset += compute_local_z_peak_offset(slab, max_shift=cfg.z_snap_max_shift)
    if cfg.z_jitter > 0 and cfg.z_jitter_prob > 0.0 and rng.random() < cfg.z_jitter_prob:
        if cfg.z_jitter_prob < 1.0:
            # Sample an explicit non-zero shift in [-z_jitter..-1, +1..+z_jitter] so z_jitter_prob
            # directly controls the fraction of defocused/shifted tiles vs exact-center tiles.
            mag = int(rng.integers(1, cfg.z_jitter + 1))
            sign = -1 if int(rng.integers(0, 2)) == 0 else 1
            z_offset += sign * mag
        else:
            z_offset += int(rng.integers(-cfg.z_jitter, cfg.z_jitter + 1))
    z_offset = max(lo_off, min(hi_off, z_offset))
    z_indices = fi.select_layer_indices(depth, cfg.input_depth, offset=z_offset, direction="forward")
    sub = np.ascontiguousarray(slab[z_indices]).astype(np.float32)

    # 6. Mild CT photometric jitter (strictly before normalization)
    if rng.random() < cfg.photometric_prob:
        gain = float(rng.uniform(*cfg.gain_range))
        bias = float(rng.uniform(*cfg.bias_range))
        sigma = float(rng.uniform(0.0, cfg.noise_std_max))
        nz = sub > 0.0
        sub = sub * gain + bias
        if sigma > 0.0:
            sub += rng.normal(0.0, sigma, size=sub.shape).astype(np.float32)
        sub = np.where(nz, np.clip(sub, 0.0, 255.0), 0.0)

    # 7. Exact input normalization matching target model interface
    norm_mode = str(getattr(cfg, "norm_mode", "robust_mad")).strip().lower()
    if norm_mode == "v8in_clip200":
        # Exact YoussefMoNader/ink-8um-v8in preprocessing: clip [0, 200] -> float / 255.0 (before in-model InstanceNorm3d)
        norm = (np.clip(sub, 0.0, 200.0) / 255.0).astype(np.float32)
    elif norm_mode == "robust_mad":
        norm = vr.normalize_robust(sub)
    else:
        raise TrainingGuardError(f"unsupported AugConfig.norm_mode {norm_mode!r}")
    valid_m = valid_m & (slab[z_indices].max(axis=0) > 0)
    sup_m = sup_m & valid_m
    ink_m = ink_m & sup_m
    return (
        np.ascontiguousarray(norm[None], dtype=np.float32),
        np.ascontiguousarray(ink_m, dtype=np.float32),
        np.ascontiguousarray(sup_m, dtype=np.float32),
        np.ascontiguousarray(valid_m, dtype=np.float32),
    )


# ------------------------------------------------------------------------------------------
# Data loading & caching (S3 streaming with disk cache + synthetic smoke generator)
# ------------------------------------------------------------------------------------------


@dataclass
class LabeledVolume:
    seg_id: str
    scroll: str
    pixel_size_um: float
    stack: np.ndarray  # uint8 [Z, H, W]
    ink: np.ndarray  # bool [H, W]
    supervision: np.ndarray  # bool [H, W]
    valid: np.ndarray  # bool [H, W]
    ink_coords: np.ndarray  # int32 [N, 2] subsampled centers
    blank_coords: np.ndarray  # int32 [M, 2] subsampled centers
    scan_type: str = "native9"  # "native9" (native 8.6-9.4 um) or "pooled" (pooled 2.4->9.6 um)
    canonical_z_offset: int = 0
    v8in_ref_mean: float = 0.0
    v8in_ref_std: float = 0.0


@dataclass
class HardNegWindow:
    source_id: str
    scroll: str
    mesh: str
    split: str
    pixel_size_um: float
    row: int
    col: int
    window_px: int
    margin_px: int
    stack: np.ndarray  # uint8 [Z, H, W] (full mesh or cropped region)
    valid: np.ndarray  # bool [H, W]
    origin_rc: tuple[int, int]  # offset of stack relative to full mesh
    sample_coords: np.ndarray  # int32 [K, 2] interior centers inside stack
    polarity: str = "fwd"  # "fwd" or "rev" (firing polarity in blind pack)
    blind_pack_id: str = ""  # source blind pack id (for wave-subset reporting)
    canonical_z_offset: int = 0
    v8in_ref_mean: float = 0.0
    v8in_ref_std: float = 0.0


def _subsample_coords(mask: np.ndarray, *, max_points: int = 200_000, step: int = 4) -> np.ndarray:
    ys, xs = np.nonzero(mask[::step, ::step])
    if ys.size == 0:
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return np.zeros((0, 2), dtype=np.int32)
        coords = np.column_stack([ys, xs]).astype(np.int32)
    else:
        coords = np.column_stack([ys * step, xs * step]).astype(np.int32)
    if coords.shape[0] > max_points:
        pick = np.linspace(0, coords.shape[0] - 1, max_points).astype(int)
        coords = coords[pick]
    return coords


def _shift_mask_2d(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Apply a non-wrapping zero-padded 2D integer pixel shift ``(dy, dx)``."""
    if dy == 0 and dx == 0:
        return mask
    h, w = mask.shape
    out = np.zeros_like(mask)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return out


def _read_and_pool_surface_crop(
    sv_arr: Any,
    *,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    z_pool_factor: int,
    z_target_slices: int | None,
    sup_crop: np.ndarray | None = None,
    pad: int = 512,
    row_strip: int = 1024,
) -> np.ndarray:
    """Read ``sv_arr[:, r0:r1, c0:c1]`` cleanly, with strip-chunked 4x Z mean-pooling when requested.

    Matches ``villa``'s ``prepare_9um_isotropic_input`` (``level2-zmean4-21slice-v1``): selects the
    centered ``z_target_slices * z_pool_factor`` Z planes, computes float32 means over every
    ``z_pool_factor`` consecutive planes, and applies NumPy half-to-even rounding to ``uint8``.
    Reads ``row_strip`` rows across all needed Z planes at once so ``[109, 128, 128]`` Zarr chunks
    are fetched from S3 at most once, while skipping empty diagonal corners ``> pad`` px away from
    any supervised pixel.
    """
    crop_h = r1 - r0
    crop_w = c1 - c0
    if z_pool_factor == 1:
        return np.ascontiguousarray(np.asarray(sv_arr[:, r0:r1, c0:c1], dtype=np.uint8))

    total_z = int(sv_arr.shape[0])
    target_z = int(21 if z_target_slices is None else z_target_slices)
    need_z = target_z * int(z_pool_factor)
    if total_z < need_z:
        raise TrainingGuardError(
            f"surface volume depth {total_z} < required {need_z} for {z_pool_factor}x Z pooling to {target_z} slices"
        )
    z_start = (total_z - need_z) // 2
    z_end = z_start + need_z
    out = np.zeros((target_z, crop_h, crop_w), dtype=np.uint8)

    for ry in range(0, crop_h, row_strip):
        ry1 = min(crop_h, ry + row_strip)
        sc0, sc1 = 0, crop_w
        if sup_crop is not None:
            sup_band = sup_crop[max(0, ry - pad) : min(crop_h, ry1 + pad), :]
            active_cols = np.flatnonzero(sup_band.any(axis=0))
            if active_cols.size == 0:
                continue
            sc0 = max(0, int(active_cols[0]) - pad)
            sc1 = min(crop_w, int(active_cols[-1]) + 1 + pad)
        raw_strip = np.asarray(sv_arr[z_start:z_end, r0 + ry : r0 + ry1, c0 + sc0 : c0 + sc1], dtype=np.uint8)
        for zi in range(target_z):
            grp = raw_strip[zi * z_pool_factor : (zi + 1) * z_pool_factor].astype(np.float32)
            out[zi, ry:ry1, sc0:sc1] = np.clip(np.rint(grp.mean(axis=0)), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(out)


def _load_or_cache_labeled_segment(
    spec: dict[str, Any],
    *,
    cache_dir: Path,
    role_train: bool,
    role_val: bool,
) -> tuple[LabeledVolume | None, LabeledVolume | None]:
    """Load an open labeled segment from S3 (caching its tight supervised crop under ``cache_dir``)."""
    seg_id = str(spec["id"])
    scroll = str(spec["scroll"])
    sv_uri = str(spec["surface_volume_uri"])
    lbl_uri = str(spec["labels_uri"])
    split = str(spec.get("split", "train"))
    sv_level = str(spec.get("surface_volume_level", "0"))
    lbl_level = str(spec.get("label_level", "0"))
    scan_type = resolve_segment_scan_type(spec)
    z_pool_factor, z_target_slices = _parse_z_pool_spec(spec)
    shift_dy, shift_dx = _parse_label_shift_yx(spec)
    if role_train:
        validate_source_guards(
            scroll=scroll,
            role="positive_train",
            surface_volume_uri=sv_uri,
            labels_uri=lbl_uri,
            extra_texts=[seg_id],
            scan_type=scan_type,
            surface_volume_level=sv_level,
            z_pool_factor=z_pool_factor,
            z_target_slices=z_target_slices,
        )
    if role_val:
        validate_source_guards(
            scroll=scroll,
            role="positive_val",
            surface_volume_uri=sv_uri,
            labels_uri=lbl_uri,
            extra_texts=[seg_id],
            scan_type=scan_type,
            surface_volume_level=sv_level,
            z_pool_factor=z_pool_factor,
            z_target_slices=z_target_slices,
        )

    seg_cache = cache_dir / "labeled" / seg_id
    seg_cache.mkdir(parents=True, exist_ok=True)
    meta_file = seg_cache / "meta.json"
    stack_file = seg_cache / "stack.npy"
    ink_file = seg_cache / "ink.npy"
    sup_file = seg_cache / "sup.npy"
    val_file = seg_cache / "val_mask.npy"

    expected_cache_cfg = {
        "sv_uri": sv_uri,
        "sv_level": sv_level,
        "lbl_uri": lbl_uri,
        "lbl_level": lbl_level,
        "z_pool_factor": z_pool_factor,
        "z_target_slices": z_target_slices,
        "label_shift_yx": [shift_dy, shift_dx],
    }
    cache_valid = False
    if meta_file.is_file() and stack_file.is_file() and ink_file.is_file() and sup_file.is_file():
        try:
            cached_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_meta = {}
        if "cache_cfg" in cached_meta:
            cache_valid = cached_meta["cache_cfg"] == expected_cache_cfg
        else:
            # Backwards compatibility for legacy native caches written before cache_cfg existed
            cache_valid = (z_pool_factor == 1) and (shift_dy == 0) and (shift_dx == 0)

    if cache_valid:
        stack = np.load(stack_file, mmap_mode="r")
        ink = np.load(ink_file) > 0
        sup = np.load(sup_file) > 0
        val_mask = (np.load(val_file) > 0) if val_file.is_file() else None
    else:
        import zarr

        sv_arr = zarr.open_array(f"{sv_uri.rstrip('/')}/{sv_level}", mode="r", storage_options=S3_ANON)
        _, full_h, full_w = (int(v) for v in sv_arr.shape)
        lbl_cache = cache_dir / "zarr_v3_labels"
        ink_raw = sb.read_s3_zarr_array(f"{lbl_uri.rstrip('/')}/inklabels.zarr", lbl_level, cache_dir=lbl_cache) > 0
        sup_raw = sb.read_s3_zarr_array(f"{lbl_uri.rstrip('/')}/supervision.zarr", lbl_level, cache_dir=lbl_cache) > 0
        ink_full = _shift_mask_2d(fi.resample_nearest(ink_raw, (full_h, full_w)), shift_dy, shift_dx)
        sup_full = _shift_mask_2d(fi.resample_nearest(sup_raw, (full_h, full_w)), shift_dy, shift_dx)
        ink_full = ink_full & sup_full

        val_full = None
        if split == "spatial_validation_mask":
            try:
                val_raw = sb.read_s3_zarr_array(f"{lbl_uri.rstrip('/')}/validation.zarr", lbl_level, cache_dir=lbl_cache) > 0
                val_full = _shift_mask_2d(fi.resample_nearest(val_raw, (full_h, full_w)), shift_dy, shift_dx) & sup_full
            except (sb.StressError, KeyError, ValueError, OSError):
                val_full = None

        roi = spec.get("roi")
        if roi is not None:
            r0, r1 = int(roi["rows"][0]), int(roi["rows"][1])
            c0, c1 = int(roi["cols"][0]), int(roi["cols"][1])
            inside = np.zeros((full_h, full_w), dtype=bool)
            inside[r0:r1, c0:c1] = True
            sup_full &= inside
            ink_full &= inside
            if val_full is not None:
                val_full &= inside

        ys, xs = np.nonzero(sup_full)
        if ys.size == 0:
            raise TrainingGuardError(f"{seg_id}: zero supervised pixels found")
        pad = 512
        r0, r1 = max(0, int(ys.min()) - pad), min(full_h, int(ys.max()) + 1 + pad)
        c0, c1 = max(0, int(xs.min()) - pad), min(full_w, int(xs.max()) + 1 + pad)
        ink = np.ascontiguousarray(ink_full[r0:r1, c0:c1])
        sup = np.ascontiguousarray(sup_full[r0:r1, c0:c1])
        val_mask = np.ascontiguousarray(val_full[r0:r1, c0:c1]) if val_full is not None else None
        stack_arr = _read_and_pool_surface_crop(
            sv_arr,
            r0=r0,
            r1=r1,
            c0=c0,
            c1=c1,
            z_pool_factor=z_pool_factor,
            z_target_slices=z_target_slices,
            sup_crop=sup,
            pad=pad,
        )
        np.save(stack_file, stack_arr)
        np.save(ink_file, ink.astype(np.uint8))
        np.save(sup_file, sup.astype(np.uint8))
        if val_mask is not None:
            np.save(val_file, val_mask.astype(np.uint8))
        meta_file.write_text(
            json.dumps(
                {
                    "seg_id": seg_id,
                    "scroll": scroll,
                    "crop_bounds": [r0, r1, c0, c1],
                    "shape": list(stack_arr.shape),
                    "cache_cfg": expected_cache_cfg,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        stack = np.load(stack_file, mmap_mode="r")

    valid = np.zeros(stack.shape[1:], dtype=bool)
    for zi in range(int(stack.shape[0])):
        valid |= stack[zi] > 0
    pixel_um = float(spec.get("pixel_size_um", 9.6 if z_pool_factor == 4 else 9.362))

    def _pack(sub_sup: np.ndarray, tag: str) -> LabeledVolume | None:
        sub_sup = sub_sup & valid
        sub_ink = ink & sub_sup
        if not sub_ink.any() or not (sub_sup & ~sub_ink).any():
            return None
        return LabeledVolume(
            seg_id=f"{seg_id}{tag}",
            scroll=scroll,
            pixel_size_um=pixel_um,
            stack=stack,
            ink=sub_ink,
            supervision=sub_sup,
            valid=valid,
            ink_coords=_subsample_coords(sub_ink),
            blank_coords=_subsample_coords(sub_sup & ~sub_ink),
            scan_type=scan_type,
        )

    if split == "spatial_validation_mask":
        if val_mask is None or not (val_mask & ink).any():
            # Deterministic 80/20 spatial block fallback (bottom 20% rows held out)
            ys = np.nonzero(sup)[0]
            cut = int(np.percentile(ys, 80))
            val_mask = np.zeros_like(sup)
            val_mask[cut:, :] = True
            val_mask &= sup
        tr_vol = _pack(sup & ~val_mask, ":train") if role_train else None
        va_vol = _pack(sup & val_mask, ":val") if role_val else None
        return tr_vol, va_vol
    if split == "train":
        return (_pack(sup, "") if role_train else None), None
    if split == "val":
        return None, (_pack(sup, "") if role_val else None)
    raise TrainingGuardError(f"{seg_id}: unknown split {split!r}")


def _resolve_or_render_hardneg_stack(
    spec: dict[str, Any],
    *,
    data_root: Path | None,
    cache_dir: Path,
    hard_neg_stacks_dir: Path | None = None,
    hard_neg_meshes_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate a pre-rendered ``[25, H, W]`` stack for a hard-negative mesh, or render & cache from S3."""
    mesh_name = str(spec["mesh"])
    scroll = str(spec["scroll"])
    candidates: list[Path] = []
    if hard_neg_stacks_dir is not None:
        candidates.append(Path(hard_neg_stacks_dir) / f"{mesh_name}.npy")
    if data_root is not None:
        candidates.append(Path(data_root) / "cache" / "pherc1203-grown-stacks" / f"{mesh_name}.npy")
        candidates.append(Path(data_root) / "outputs" / "detector-ml-20261127" / "hardneg_stacks" / f"{mesh_name}.npy")
    cached_stack = cache_dir / "hardneg_stacks" / f"{mesh_name}.npy"
    cached_valid = cache_dir / "hardneg_stacks" / f"{mesh_name}.valid.npy"
    candidates.append(cached_stack)

    for cand in candidates:
        if cand.is_file():
            stack = np.load(cand, mmap_mode="r")
            v_cand = cand.with_suffix(".valid.npy")
            valid = (np.load(v_cand) > 0) if v_cand.is_file() else (np.asarray(stack.max(axis=0) > 0, dtype=bool))
            return stack, valid

    # Need to render from tifxyz mesh + S3 CT volume
    mesh_dir: Path | None = None
    if hard_neg_meshes_dir is not None and (Path(hard_neg_meshes_dir) / mesh_name).is_dir():
        mesh_dir = Path(hard_neg_meshes_dir) / mesh_name
    elif data_root is not None and spec.get("local_mesh_relpath"):
        cand_m = Path(data_root) / str(spec["local_mesh_relpath"])
        if cand_m.is_dir():
            mesh_dir = cand_m
    if mesh_dir is None and spec.get("s3_mesh_uri"):
        import s3fs

        mesh_dir = cache_dir / "hardneg_meshes" / mesh_name
        mesh_dir.mkdir(parents=True, exist_ok=True)
        fs = s3fs.S3FileSystem(**S3_ANON)
        s3_prefix = str(spec["s3_mesh_uri"]).removeprefix("s3://").rstrip("/")
        for fname in ("x.tif", "y.tif", "z.tif", "meta.json"):
            dst = mesh_dir / fname
            if not dst.is_file():
                dst.write_bytes(bytes(fs.cat(f"{s3_prefix}/{fname}")))
    if mesh_dir is None or not mesh_dir.is_dir():
        raise FileNotFoundError(
            f"Hard-negative mesh {mesh_name!r} ({scroll}) not found locally or on S3. "
            "Pass --hard-neg-stacks-dir or --hard-neg-meshes-dir."
        )

    vol_uri = str(spec.get("volume_uri") or "")
    umb_url = spec.get("umbilicus_https_url")
    if not vol_uri:
        vol_meta = resolve_hardneg_volume_metadata(scroll)
        vol_uri = str(vol_meta["volume_uri"])
        if umb_url is None:
            umb_url = vol_meta["umbilicus_https_url"]
    elif umb_url is None:
        skey = sb.scroll_key(scroll)
        vspec = next((v for k, v in sg.ELIGIBLE_VOLUME_SPECS.items() if sb.scroll_key(k) == skey), None)
        if vspec is not None:
            umb_url = vspec.umbilicus_https_url
    validate_source_guards(scroll=scroll, role="hard_neg_val", surface_volume_uri=vol_uri)
    mesh = tifxyz.read_tifxyz(mesh_dir)

    # Resolve scroll umbilicus axis (bundled -> local data_root -> cached/fetched official URL -> volume XY center)
    umb_path: Path | None = None
    cached_umb = cache_dir / "umbilicus" / f"{scroll}-umbilicus.json"
    if hard_neg_meshes_dir is not None and (Path(hard_neg_meshes_dir) / f"{scroll}-umbilicus.json").is_file():
        umb_path = Path(hard_neg_meshes_dir) / f"{scroll}-umbilicus.json"
    elif data_root is not None and spec.get("local_umbilicus_relpath"):
        cand_u = Path(data_root) / str(spec["local_umbilicus_relpath"])
        if cand_u.is_file():
            umb_path = cand_u
    elif cached_umb.is_file():
        umb_path = cached_umb
    elif umb_url:
        cached_umb.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(str(umb_url), timeout=30) as resp:
            payload = resp.read()
        tmp_u = cached_umb.with_suffix(".json.tmp")
        tmp_u.write_bytes(payload)
        tmp_u.replace(cached_umb)
        umb_path = cached_umb
    if umb_path is not None:
        axis = vr.axis_from_control_points(json.loads(umb_path.read_text(encoding="utf-8"))["control_points"])
    else:
        # Only for scrolls that genuinely lack a published umbilicus file (e.g. PHerc0175A, PHerc0191)
        import zarr

        vol_meta_z = zarr.open_array(vol_uri, mode="r", storage_options=S3_ANON)
        cx, cy = vol_meta_z.shape[2] / 2.0, vol_meta_z.shape[1] / 2.0
        axis = lambda z, cx=cx, cy=cy: (np.full_like(z, cx, dtype=float), np.full_like(z, cy, dtype=float))

    ct_cache = (
        (Path(data_root) / "cache" / "growth2-inputs" / f"{scroll}-ct-L0")
        if (data_root is not None and (Path(data_root) / "cache" / "growth2-inputs" / f"{scroll}-ct-L0").is_dir())
        else (cache_dir / "ct_cache" / scroll)
    )
    volume = cs.open_s3_volume(vol_uri, S3_ANON, cache_dir=ct_cache, max_cached_chunks=1024, prefetch_workers=16)
    stack_arr, _geom, good, _sign = vr.render_surface_stack(mesh, volume, axis, offsets=list(range(-12, 13)))
    valid_mask = vr.villa_valid_mask(mesh, stack_arr.shape[1:]) & good
    cached_stack.parent.mkdir(parents=True, exist_ok=True)
    np.save(cached_stack, stack_arr)
    np.save(cached_valid, valid_mask.astype(np.uint8))
    return np.load(cached_stack, mmap_mode="r"), valid_mask


def load_hard_negative_windows(
    specs: Sequence[dict[str, Any]],
    *,
    data_root: Path | None,
    cache_dir: Path,
    hard_neg_stacks_dir: Path | None = None,
    hard_neg_meshes_dir: Path | None = None,
    excluded_scrolls: frozenset[str] = frozenset(),
    excluded_patches: Sequence[str] = (),
) -> tuple[list[HardNegWindow], list[HardNegWindow]]:
    """Load and validate train/val hard-negative windows, sharing memory-mapped mesh stacks."""
    stack_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    train_windows: list[HardNegWindow] = []
    val_windows: list[HardNegWindow] = []
    excluded_keys = {sb.scroll_key(s) for s in excluded_scrolls if sb.scroll_key(s)}

    for spec in specs:
        scroll = str(spec["scroll"])
        split = str(spec.get("split", "train"))
        if split == "train" and sb.scroll_key(scroll) in excluded_keys:
            continue
        role = "hard_neg_val" if split == "val" else "hard_neg_train"
        validate_source_guards(
            scroll=scroll,
            role=role,
            surface_volume_uri=str(spec.get("volume_uri", "")),
            extra_texts=[str(spec.get("source_id", "")), str(spec.get("mesh", ""))],
            excluded_hardneg_scrolls=excluded_scrolls,
            excluded_patches=excluded_patches,
        )
        mesh_name = str(spec["mesh"])
        if mesh_name not in stack_cache:
            stack_cache[mesh_name] = _resolve_or_render_hardneg_stack(
                spec,
                data_root=data_root,
                cache_dir=cache_dir,
                hard_neg_stacks_dir=hard_neg_stacks_dir,
                hard_neg_meshes_dir=hard_neg_meshes_dir,
            )
        stack, valid = stack_cache[mesh_name]
        h, w = stack.shape[1:]
        row, col = int(spec["row"]), int(spec["col"])
        win_px = int(spec.get("window_px", 2136))
        margin_px = int(spec.get("margin_px", 384))
        polarity = str(spec.get("polarity", "fwd")).strip().lower()
        if polarity not in {"fwd", "rev"}:
            raise TrainingGuardError(f"hard-negative {spec.get('source_id')!r} has invalid polarity {polarity!r}")
        inner = sb.interior(valid, min(margin_px, 128))
        win_mask = np.zeros((h, w), dtype=bool)
        win_mask[max(0, row) : min(h, row + win_px), max(0, col) : min(w, col + win_px)] = True
        eligible = win_mask & inner
        if not eligible.any():
            eligible = win_mask & sb.interior(valid, min(margin_px, 96))
        if not eligible.any():
            eligible = win_mask & valid
        item = HardNegWindow(
            source_id=str(spec["source_id"]),
            scroll=scroll,
            mesh=mesh_name,
            split=split,
            pixel_size_um=float(spec.get("pixel_size_um", 9.362)),
            row=row,
            col=col,
            window_px=win_px,
            margin_px=margin_px,
            stack=stack,
            valid=valid,
            origin_rc=(0, 0),
            sample_coords=_subsample_coords(eligible, max_points=100_000, step=8),
            polarity=polarity,
            blind_pack_id=str(spec.get("blind_pack_id") or ""),
        )
        if split == "val":
            val_windows.append(item)
        else:
            train_windows.append(item)

    # Final mesh-disjointness assertion across loaded train/val windows
    tr_meshes = {w.mesh for w in train_windows}
    va_meshes = {w.mesh for w in val_windows}
    if not tr_meshes.isdisjoint(va_meshes):
        raise TrainingGuardError(
            f"Loaded hard-negative train/val windows share mesh(es): {sorted(tr_meshes & va_meshes)}"
        )
    return train_windows, val_windows


def build_synthetic_smoke_data(
    seed: int = 0,
    *,
    hw: int = 256,
) -> tuple[list[LabeledVolume], list[LabeledVolume], list[HardNegWindow], list[HardNegWindow]]:
    """Deterministic synthetic 25-layer stacks for offline CPU smoke tests & unit tests."""
    rng = np.random.default_rng(int(seed))
    depth, height, width = 25, int(hw), int(hw)
    yy, xx = np.indices((height, width))
    layers = np.arange(depth, dtype=np.float32)[:, None, None]

    def _make_labeled(seg_id: str, scroll: str, pixel_um: float, ink_shift: int, scan_type: str = "native9") -> LabeledVolume:
        fibre = ndimage.gaussian_filter(rng.normal(size=(height, width)), (1.5, 5.0))
        ink = np.zeros((height, width), dtype=bool)
        for frac_r in (0.30, 0.50, 0.70):
            r = round(height * frac_r)
            for frac_c in (0.30, 0.50, 0.70):
                c = round(width * frac_c) + ink_shift
                rad = max(6, round(height * 0.045))
                ink[(yy - r) ** 2 + (xx - c) ** 2 <= rad**2] = True
        margin = max(16, height // 8)
        sup = np.zeros((height, width), dtype=bool)
        sup[margin : height - margin, margin : width - margin] = True
        valid = np.ones((height, width), dtype=bool)
        # Directional micro-relief: brighter on later layers where ink sits
        base = 115.0 + 12.0 * fibre / max(float(fibre.std()), 1e-6) + rng.normal(0.0, 3.0, size=(depth, height, width))
        signal = 42.0 * ((layers >= 12) & (layers <= 16)) * ink[None]
        stack = np.clip(np.rint(base + signal), 1, 255).astype(np.uint8)
        return LabeledVolume(
            seg_id=seg_id,
            scroll=scroll,
            pixel_size_um=pixel_um,
            stack=stack,
            ink=ink & sup,
            supervision=sup,
            valid=valid,
            ink_coords=_subsample_coords(ink & sup, step=2),
            blank_coords=_subsample_coords(sup & ~ink, step=2),
            scan_type=scan_type,
        )

    def _make_hardneg(sid: str, scroll: str, mesh: str, split: str) -> HardNegWindow:
        # Symmetric crease artifact (same forward and reversed) — should be suppressed!
        fibre = ndimage.gaussian_filter(rng.normal(size=(height, width)), (2.0, 8.0))
        crease = np.exp(-0.5 * ((layers - 12.0) / 2.5) ** 2) * (np.abs(yy - height // 2) < max(6, height // 24))[None] * 28.0
        base = 110.0 + 15.0 * fibre / max(float(fibre.std()), 1e-6) + rng.normal(0.0, 3.5, size=(depth, height, width))
        stack = np.clip(np.rint(base + crease), 1, 255).astype(np.uint8)
        valid = np.ones((height, width), dtype=bool)
        return HardNegWindow(
            source_id=sid,
            scroll=scroll,
            mesh=mesh,
            split=split,
            pixel_size_um=9.362,
            row=0,
            col=0,
            window_px=height,
            margin_px=max(8, height // 10),
            stack=stack,
            valid=valid,
            origin_rc=(0, 0),
            sample_coords=_subsample_coords(valid, step=4),
        )

    tr_lbl = [
        _make_labeled("PHerc0139-synth-train", "PHerc0139", 9.362, 0, scan_type="native9"),
        _make_labeled("PHerc0009B-synth-train", "PHerc0009B", 8.64, 4, scan_type="pooled"),
    ]
    va_lbl = [_make_labeled("PHerc0814-synth-val", "PHerc0814", 9.362, -4, scan_type="native9")]
    tr_hn = [_make_hardneg("synth_1203_tr", "PHerc1203", "synth_mesh_1", "train")]
    va_hn = [_make_hardneg("synth_0813_va", "PHerc0813", "synth_mesh_2", "val")]
    return tr_lbl, va_lbl, tr_hn, va_hn


# ------------------------------------------------------------------------------------------
# Patch sampling & composite cross-scroll hard-negative / polarity loss
# ------------------------------------------------------------------------------------------


def _extract_centered_crop(
    stack: np.ndarray,
    arrays_2d: Sequence[np.ndarray],
    center_rc: tuple[int, int],
    crop_hw: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract a ``[Z, crop_hw, crop_hw]`` crop centered at ``center_rc`` with zero padding at borders."""
    depth, h, w = stack.shape
    r0 = int(center_rc[0]) - crop_hw // 2
    c0 = int(center_rc[1]) - crop_hw // 2
    r1, c1 = r0 + crop_hw, c0 + crop_hw
    sr0, sr1 = max(0, r0), min(h, r1)
    sc0, sc1 = max(0, c0), min(w, c1)
    dr0, dc0 = sr0 - r0, sc0 - c0
    dr1, dc1 = dr0 + (sr1 - sr0), dc0 + (sc1 - sc0)

    out_stack = np.zeros((depth, crop_hw, crop_hw), dtype=np.uint8)
    out_stack[:, dr0:dr1, dc0:dc1] = stack[:, sr0:sr1, sc0:sc1]
    out_2d: list[np.ndarray] = []
    for arr in arrays_2d:
        buf = np.zeros((crop_hw, crop_hw), dtype=bool)
        buf[dr0:dr1, dc0:dc1] = arr[sr0:sr1, sc0:sc1]
        out_2d.append(buf)
    return out_stack, out_2d


def parse_scroll_sample_weights(
    spec: str = "",
    *,
    pherc0009b_weight: float | None = None,
) -> dict[str, float]:
    """Parse ``--scroll-sample-weights`` (``SCROLL=WEIGHT,...``) and optional ``--pherc0009b-weight``.

    Returns canonical scroll-name -> non-negative weight mapping. Raises ``TrainingGuardError`` on
    malformed entries, negative/non-finite weights, or conflicting ``PHerc0009B`` overrides.
    """
    weights: dict[str, float] = {}
    keys_seen: dict[str, str] = {}
    for raw_part in str(spec or "").split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "=" not in part:
            raise TrainingGuardError(
                f"malformed --scroll-sample-weights entry {part!r}; expected SCROLL=WEIGHT (e.g. PHerc0009B=0.25)"
            )
        raw_scroll, raw_val = part.split("=", 1)
        scroll = raw_scroll.strip()
        skey = sb.scroll_key(scroll)
        if skey is None:
            raise TrainingGuardError(f"cannot parse scroll name {scroll!r} in --scroll-sample-weights")
        try:
            val = float(raw_val.strip())
        except ValueError as exc:
            raise TrainingGuardError(f"non-numeric weight {raw_val!r} for {scroll!r}") from exc
        if not math.isfinite(val) or val < 0.0:
            raise TrainingGuardError(f"weight for {scroll!r} must be finite and >= 0 (got {val!r})")
        if skey in keys_seen:
            raise TrainingGuardError(f"duplicate scroll {scroll!r} in --scroll-sample-weights")
        keys_seen[skey] = scroll
        weights[scroll] = val

    if pherc0009b_weight is not None:
        w09 = float(pherc0009b_weight)
        if not math.isfinite(w09) or w09 < 0.0:
            raise TrainingGuardError(f"--pherc0009b-weight must be finite and >= 0 (got {pherc0009b_weight!r})")
        k09 = sb.scroll_key("PHerc0009B")
        assert k09 is not None
        if k09 in keys_seen:
            existing_name = keys_seen[k09]
            if not math.isclose(weights[existing_name], w09, rel_tol=1e-9, abs_tol=1e-12):
                raise TrainingGuardError(
                    f"conflicting PHerc0009B weights: --scroll-sample-weights sets {weights[existing_name]} "
                    f"while --pherc0009b-weight sets {w09}"
                )
        else:
            weights["PHerc0009B"] = w09
    return weights


def resolve_scroll_sample_probs(
    scroll_names: Sequence[str],
    scroll_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Resolve normalized sampling probabilities over ``scroll_names`` from optional per-scroll weights."""
    if not scroll_names:
        raise TrainingGuardError("cannot resolve scroll sampling probabilities over empty scroll list")
    weights_by_key: dict[str, float] = {}
    for name, val in (scroll_weights or {}).items():
        skey = sb.scroll_key(name)
        if skey is None:
            raise TrainingGuardError(f"cannot parse scroll name {name!r} in scroll_weights")
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise TrainingGuardError(f"invalid weight {val!r} for {name!r}")
        weights_by_key[skey] = fval

    raw = []
    for scroll in scroll_names:
        skey = sb.scroll_key(scroll)
        raw.append(weights_by_key.get(skey, 1.0) if skey is not None else 1.0)
    total = float(sum(raw))
    if total <= 0.0 or not math.isfinite(total):
        raise TrainingGuardError(
            f"scroll sampling weights sum to {total} across {list(scroll_names)}; at least one scroll must have weight > 0"
        )
    return {scroll: float(w) / total for scroll, w in zip(scroll_names, raw, strict=True)}


def _plan_labeled_sample_jobs(
    volumes: Sequence[LabeledVolume],
    batch_size: int,
    *,
    aug_cfg: AugConfig,
    rng: np.random.Generator,
    ink_center_prob: float = 0.70,
    scroll_weights: dict[str, float] | None = None,
    scroll_draw_counts: dict[str, int] | None = None,
) -> list[tuple[LabeledVolume, tuple[int, int], int]]:
    """Draw deterministic per-sample crop locations and child RNG seeds on the main thread."""
    by_scroll: dict[str, list[LabeledVolume]] = {}
    for vol in volumes:
        by_scroll.setdefault(vol.scroll, []).append(vol)
    scroll_names = sorted(by_scroll)
    prob_map = resolve_scroll_sample_probs(scroll_names, scroll_weights)
    probs = np.asarray([prob_map[s] for s in scroll_names], dtype=np.float64)
    probs = probs / probs.sum()

    jobs: list[tuple[LabeledVolume, tuple[int, int], int]] = []
    jitter = aug_cfg.patch_size // 4
    for _ in range(int(batch_size)):
        scroll = scroll_names[int(rng.choice(len(scroll_names), p=probs))]
        if scroll_draw_counts is not None:
            scroll_draw_counts[scroll] = scroll_draw_counts.get(scroll, 0) + 1
        vol = by_scroll[scroll][int(rng.integers(0, len(by_scroll[scroll])))]
        use_ink = (rng.random() < ink_center_prob) and vol.ink_coords.shape[0] > 0
        pool = vol.ink_coords if use_ink else vol.blank_coords
        if pool.shape[0] == 0:
            pool = vol.ink_coords if vol.ink_coords.shape[0] > 0 else np.array([[vol.stack.shape[1] // 2, vol.stack.shape[2] // 2]])
        center = pool[int(rng.integers(0, pool.shape[0]))]
        cr = int(center[0]) + int(rng.integers(-jitter, jitter + 1))
        cc = int(center[1]) + int(rng.integers(-jitter, jitter + 1))
        child_seed = int(rng.integers(0, 2**63 - 1))
        jobs.append((vol, (cr, cc), child_seed))
    return jobs


def _execute_labeled_sample_job(
    job: tuple[LabeledVolume, tuple[int, int], int],
    *,
    aug_cfg: AugConfig,
    oversize: int,
    compute_pu_masks: bool,
    brier_centerline_px: int,
    brier_blank_margin_px: int,
    compute_ring_masks: bool,
    compute_fiber_targets: bool,
) -> dict[str, Any]:
    vol, center_rc, child_seed = job
    sample_rng = np.random.default_rng(child_seed)
    slab, [ink_c, sup_c, val_c] = _extract_centered_crop(
        vol.stack, [vol.ink, vol.supervision, vol.valid], center_rc, oversize
    )
    x_p, ink_p, sup_p, val_p = augment_training_sample(
        slab,
        ink_c,
        sup_c,
        val_c,
        src_pixel_um=vol.pixel_size_um,
        cfg=aug_cfg,
        rng=sample_rng,
        canonical_z_offset=int(getattr(vol, "canonical_z_offset", 0)),
    )
    item: dict[str, Any] = {
        "image": x_p,
        "ink": ink_p,
        "supervision": sup_p,
        "valid": val_p,
        "is_native": str(vol.scan_type).lower() == "native9",
        "v8in_ref_mean": float(getattr(vol, "v8in_ref_mean", 0.0)),
        "v8in_ref_std": float(getattr(vol, "v8in_ref_std", 0.0)),
    }
    if compute_pu_masks:
        ink_b = ink_p > 0.5
        sup_b = sup_p > 0.5
        item["centerline"] = extract_centerline_mask(ink_b, width_px=brier_centerline_px).astype(np.float32)
        item["certain_blank"] = build_certain_blank_mask(ink_b, sup_b, margin_px=brier_blank_margin_px).astype(np.float32)
    if compute_ring_masks:
        item["ring_neg"] = build_ring_negative_mask(ink_p > 0.5, sup_p > 0.5).astype(np.float32)
    if compute_fiber_targets:
        item["aux_fiber"] = m3.compute_orthogonal_fiber_targets(x_p[0], val_p > 0.5)
    return item


def _collate_labeled_items(
    items: Sequence[dict[str, Any]],
    *,
    compute_pu_masks: bool,
    compute_ring_masks: bool,
    compute_fiber_targets: bool,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "image": np.stack([it["image"] for it in items], axis=0),
        "ink": np.stack([it["ink"] for it in items], axis=0),
        "supervision": np.stack([it["supervision"] for it in items], axis=0),
        "valid": np.stack([it["valid"] for it in items], axis=0),
        "is_native": np.asarray([it["is_native"] for it in items], dtype=bool),
        "v8in_ref_mean": np.asarray([it["v8in_ref_mean"] for it in items], dtype=np.float32),
        "v8in_ref_std": np.asarray([it["v8in_ref_std"] for it in items], dtype=np.float32),
    }
    if compute_pu_masks:
        out["centerline"] = np.stack([it["centerline"] for it in items], axis=0)
        out["certain_blank"] = np.stack([it["certain_blank"] for it in items], axis=0)
    if compute_ring_masks:
        out["ring_neg"] = np.stack([it["ring_neg"] for it in items], axis=0)
    if compute_fiber_targets:
        out["aux_fiber"] = np.stack([it["aux_fiber"] for it in items], axis=0)
    return out


def sample_labeled_batch(
    volumes: Sequence[LabeledVolume],
    batch_size: int,
    *,
    aug_cfg: AugConfig,
    rng: np.random.Generator,
    ink_center_prob: float = 0.70,
    scroll_weights: dict[str, float] | None = None,
    scroll_draw_counts: dict[str, int] | None = None,
    compute_pu_masks: bool = False,
    brier_centerline_px: int = 3,
    brier_blank_margin_px: int = 16,
    compute_ring_masks: bool = False,
    compute_fiber_targets: bool = False,
    executor: ThreadPoolExecutor | None = None,
) -> dict[str, np.ndarray]:
    """Sample a scroll-weighted (default scroll-balanced) batch of augmented labeled training tiles.

    Uses deterministic per-sample child RNG seeds so ``executor=None`` and multi-threaded
    ``ThreadPoolExecutor`` produce bit-for-bit identical outputs.
    """
    oversize = math.ceil(aug_cfg.patch_size * 1.40)
    jobs = _plan_labeled_sample_jobs(
        volumes,
        batch_size,
        aug_cfg=aug_cfg,
        rng=rng,
        ink_center_prob=ink_center_prob,
        scroll_weights=scroll_weights,
        scroll_draw_counts=scroll_draw_counts,
    )

    def _run_job(job: tuple[LabeledVolume, tuple[int, int], int]) -> dict[str, Any]:
        return _execute_labeled_sample_job(
            job,
            aug_cfg=aug_cfg,
            oversize=oversize,
            compute_pu_masks=compute_pu_masks,
            brier_centerline_px=brier_centerline_px,
            brier_blank_margin_px=brier_blank_margin_px,
            compute_ring_masks=compute_ring_masks,
            compute_fiber_targets=compute_fiber_targets,
        )

    if executor is not None and len(jobs) > 1:
        items = list(executor.map(_run_job, jobs))
    else:
        items = [_run_job(j) for j in jobs]
    return _collate_labeled_items(
        items,
        compute_pu_masks=compute_pu_masks,
        compute_ring_masks=compute_ring_masks,
        compute_fiber_targets=compute_fiber_targets,
    )


def _plan_hardneg_sample_jobs(
    windows: Sequence[HardNegWindow],
    batch_size: int,
    *,
    rng: np.random.Generator,
    scroll_draw_counts: dict[str, int] | None = None,
) -> list[tuple[HardNegWindow, tuple[int, int], int]]:
    by_scroll: dict[str, list[HardNegWindow]] = {}
    for win in windows:
        by_scroll.setdefault(win.scroll, []).append(win)
    scroll_names = sorted(by_scroll)

    jobs: list[tuple[HardNegWindow, tuple[int, int], int]] = []
    for _ in range(int(batch_size)):
        scroll = scroll_names[int(rng.integers(0, len(scroll_names)))]
        if scroll_draw_counts is not None:
            scroll_draw_counts[scroll] = scroll_draw_counts.get(scroll, 0) + 1
        win = by_scroll[scroll][int(rng.integers(0, len(by_scroll[scroll])))]
        if win.sample_coords.shape[0] > 0:
            center = win.sample_coords[int(rng.integers(0, win.sample_coords.shape[0]))]
            cr, cc = int(center[0]), int(center[1])
        else:
            cr = win.row + win.window_px // 2
            cc = win.col + win.window_px // 2
        child_seed = int(rng.integers(0, 2**63 - 1))
        jobs.append((win, (cr, cc), child_seed))
    return jobs


def _execute_hardneg_sample_job(
    job: tuple[HardNegWindow, tuple[int, int], int],
    *,
    aug_cfg: AugConfig,
    oversize: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    win, center_rc, child_seed = job
    sample_rng = np.random.default_rng(child_seed)
    zeros = np.zeros(win.valid.shape, dtype=bool)
    slab, [_ink_c, _sup_c, val_c] = _extract_centered_crop(
        win.stack, [zeros, zeros, win.valid], center_rc, oversize
    )
    if win.polarity == "rev":
        slab = np.ascontiguousarray(slab[::-1])
    x_p, _ink_p, _sup_p, val_p = augment_training_sample(
        slab,
        _ink_c,
        _sup_c,
        val_c,
        src_pixel_um=win.pixel_size_um,
        cfg=aug_cfg,
        rng=sample_rng,
        canonical_z_offset=int(getattr(win, "canonical_z_offset", 0)),
    )
    return x_p, val_p, float(getattr(win, "v8in_ref_mean", 0.0)), float(getattr(win, "v8in_ref_std", 0.0))


def sample_hardneg_batch(
    windows: Sequence[HardNegWindow],
    batch_size: int,
    *,
    aug_cfg: AugConfig,
    rng: np.random.Generator,
    scroll_draw_counts: dict[str, int] | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> dict[str, np.ndarray]:
    """Sample a scroll-balanced batch of augmented hard-negative blank tiles.

    For windows whose blind-rejected false positive occurred on the reversed z-orientation
    (``polarity == "rev"``), the extracted slab is flipped along z so the firing orientation
    receives the primary OHEM hard-negative loss while the opposite orientation still receives
    reversed-depth suppression. Deterministic across ``executor=None`` and ``ThreadPoolExecutor``.
    """
    oversize = math.ceil(aug_cfg.patch_size * 1.40)
    jobs = _plan_hardneg_sample_jobs(
        windows,
        batch_size,
        rng=rng,
        scroll_draw_counts=scroll_draw_counts,
    )

    def _run_job(job: tuple[HardNegWindow, tuple[int, int], int]) -> tuple[np.ndarray, np.ndarray, float, float]:
        return _execute_hardneg_sample_job(job, aug_cfg=aug_cfg, oversize=oversize)

    if executor is not None and len(jobs) > 1:
        pairs = list(executor.map(_run_job, jobs))
    else:
        pairs = [_run_job(j) for j in jobs]
    return {
        "image": np.stack([p[0] for p in pairs], axis=0),
        "valid": np.stack([p[1] for p in pairs], axis=0),
        "v8in_ref_mean": np.asarray([p[2] for p in pairs], dtype=np.float32),
        "v8in_ref_std": np.asarray([p[3] for p in pairs], dtype=np.float32),
    }


def _plan_blank_donor_jobs(
    labeled_jobs: Sequence[tuple[LabeledVolume, tuple[int, int], int]],
    volumes: Sequence[LabeledVolume],
    *,
    aug_cfg: AugConfig,
    rng: np.random.Generator,
) -> list[tuple[LabeledVolume, tuple[int, int], int]]:
    """Draw deterministic same-scroll verified-blank donor crop specs for H1 outer-context replacement."""
    by_scroll: dict[str, list[LabeledVolume]] = {}
    for vol in volumes:
        by_scroll.setdefault(vol.scroll, []).append(vol)
    half = aug_cfg.patch_size // 2
    donor_jobs: list[tuple[LabeledVolume, tuple[int, int], int]] = []
    for src_vol, _src_rc, _src_seed in labeled_jobs:
        same_scroll = [v for v in by_scroll.get(src_vol.scroll, []) if v.blank_coords.shape[0] > 0]
        if src_vol.blank_coords.shape[0] > 0:
            dvol = src_vol if (len(same_scroll) <= 1 or rng.random() < 0.7) else same_scroll[int(rng.integers(0, len(same_scroll)))]
        elif same_scroll:
            dvol = same_scroll[int(rng.integers(0, len(same_scroll)))]
        else:
            with_blank = [v for v in volumes if v.blank_coords.shape[0] > 0]
            dvol = with_blank[int(rng.integers(0, len(with_blank)))] if with_blank else src_vol
        # Pick the candidate with lowest ink density inside patch_size among up to 5 draws (fast O(1) slice sum)
        best_rc: tuple[int, int] | None = None
        best_ink = float("inf")
        n_cand = min(5, max(1, int(dvol.blank_coords.shape[0])))
        h_v, w_v = dvol.ink.shape
        for _ in range(n_cand):
            if dvol.blank_coords.shape[0] > 0:
                pt = dvol.blank_coords[int(rng.integers(0, dvol.blank_coords.shape[0]))]
                cr, cc = int(pt[0]), int(pt[1])
            else:
                cr, cc = h_v // 2, w_v // 2
            r0, r1 = max(0, cr - half), min(h_v, cr + half)
            c0, c1 = max(0, cc - half), min(w_v, cc + half)
            ink_cnt = int(dvol.ink[r0:r1, c0:c1].sum())
            if ink_cnt < best_ink:
                best_ink = ink_cnt
                best_rc = (cr, cc)
                if ink_cnt == 0:
                    break
        assert best_rc is not None
        donor_jobs.append((dvol, best_rc, int(rng.integers(0, 2**63 - 1))))
    return donor_jobs


def _execute_blank_donor_job(
    job: tuple[LabeledVolume, tuple[int, int], int],
    *,
    aug_cfg: AugConfig,
    oversize: int,
) -> np.ndarray:
    vol, center_rc, child_seed = job
    sample_rng = np.random.default_rng(child_seed)
    slab, [ink_c, sup_c, val_c] = _extract_centered_crop(
        vol.stack, [vol.ink, vol.supervision, vol.valid], center_rc, oversize
    )
    x_p, _ink_p, _sup_p, _val_p = augment_training_sample(
        slab,
        ink_c,
        sup_c,
        val_c,
        src_pixel_um=vol.pixel_size_um,
        cfg=aug_cfg,
        rng=sample_rng,
        canonical_z_offset=int(getattr(vol, "canonical_z_offset", 0)),
    )
    return x_p


def build_protected_core_alt_context(
    x_sup,
    x_donor,
    *,
    core_size: int = 128,
    feather_px: int = 16,
):
    """Replace ONLY the outer surround of already-normalized ``x_sup`` with ``x_donor``.

    Preserves the central ``core_size x core_size`` slab **bit-for-bit** (enforced via
    ``torch.equal``) and applies a smooth cosine feather band strictly OUTSIDE the protected
    core so post-MAD normalization statistics of the central slab are never perturbed.
    """
    import torch

    if x_sup.ndim != 5 or x_donor.shape != x_sup.shape:
        raise ValueError(f"expected matching [B, 1, D, H, W] tensors, got {tuple(x_sup.shape)} vs {tuple(x_donor.shape)}")
    h, w = int(x_sup.shape[-2]), int(x_sup.shape[-1])
    c = int(core_size)
    f = max(0, int(feather_px))
    if c <= 0 or c > h or c > w:
        raise ValueError(f"invalid core_size={c} for spatial size {(h, w)}")
    r0 = (h - c) // 2
    r1 = r0 + c
    c0 = (w - c) // 2
    c1 = c0 + c

    ys = torch.arange(h, device=x_sup.device, dtype=torch.float32)[:, None]
    xs = torch.arange(w, device=x_sup.device, dtype=torch.float32)[None, :]
    dy = torch.clamp(torch.maximum(float(r0) - ys, ys - float(r1 - 1)), min=0.0)
    dx = torch.clamp(torch.maximum(float(c0) - xs, xs - float(c1 - 1)), min=0.0)
    dist = torch.maximum(dy, dx)  # 0 inside exact [r0:r1, c0:c1] core; >= 1 outside
    if f > 0:
        t = torch.clamp(dist / float(f), 0.0, 1.0)
        keep_w = 0.5 * (1.0 + torch.cos(math.pi * t))
    else:
        keep_w = (dist <= 0.0).float()
    keep_w = keep_w.to(dtype=x_sup.dtype)[None, None, None, :, :]

    x_alt = x_sup * keep_w + x_donor * (1.0 - keep_w)
    # Explicitly copy the central core to eliminate any floating-point rounding difference
    x_alt = x_alt.clone()
    x_alt[..., r0:r1, c0:c1] = x_sup[..., r0:r1, c0:c1]
    if not bool(torch.equal(x_sup[..., r0:r1, c0:c1], x_alt[..., r0:r1, c0:c1])):
        raise RuntimeError("protected-core invariant violated: central slab differs between x_sup and x_alt")
    return x_alt


def _sample_training_step_microbatches(
    *,
    tr_labeled: Sequence[LabeledVolume],
    tr_hardneg: Sequence[HardNegWindow],
    batch_size: int,
    hn_batch_size: int,
    grad_accum: int,
    use_hn: bool,
    aug_cfg: AugConfig,
    step_rng: np.random.Generator,
    scroll_weights: dict[str, float] | None,
    compute_pu_masks: bool,
    brier_centerline_px: int,
    brier_blank_margin_px: int,
    compute_ring_masks: bool,
    compute_fiber_targets: bool,
    sample_blank_donors: bool = False,
    executor: ThreadPoolExecutor | None = None,
) -> tuple[list[tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]], dict[str, int], dict[str, int]]:
    """Sample all ``grad_accum`` micro-batches for one optimizer step in one parallel fan-out.

    Draws all job specs sequentially from ``step_rng`` first so ``executor=None`` and
    multi-threaded ``ThreadPoolExecutor`` produce bit-for-bit identical micro-batches and
    scroll draw histograms.
    """
    oversize = math.ceil(aug_cfg.patch_size * 1.40)
    lbl_counts: dict[str, int] = {}
    hn_counts: dict[str, int] = {}
    all_tasks: list[tuple[str, Any]] = []
    micro_slices: list[tuple[int, int, int, int, int, int]] = []

    for _ in range(int(grad_accum)):
        l_start = len(all_tasks)
        l_jobs = _plan_labeled_sample_jobs(
            tr_labeled,
            batch_size,
            aug_cfg=aug_cfg,
            rng=step_rng,
            scroll_weights=scroll_weights,
            scroll_draw_counts=lbl_counts,
        )
        for job in l_jobs:
            all_tasks.append(("lbl", job))
        l_end = len(all_tasks)

        d_start = len(all_tasks)
        if sample_blank_donors:
            d_jobs = _plan_blank_donor_jobs(l_jobs, tr_labeled, aug_cfg=aug_cfg, rng=step_rng)
            for job in d_jobs:
                all_tasks.append(("donor", job))
        d_end = len(all_tasks)

        h_start = len(all_tasks)
        if use_hn:
            h_jobs = _plan_hardneg_sample_jobs(
                tr_hardneg,
                hn_batch_size,
                rng=step_rng,
                scroll_draw_counts=hn_counts,
            )
            for job in h_jobs:
                all_tasks.append(("hn", job))
        h_end = len(all_tasks)
        micro_slices.append((l_start, l_end, d_start, d_end, h_start, h_end))

    def _run_any(task: tuple[str, Any]) -> Any:
        kind, job = task
        if kind == "lbl":
            return _execute_labeled_sample_job(
                job,
                aug_cfg=aug_cfg,
                oversize=oversize,
                compute_pu_masks=compute_pu_masks,
                brier_centerline_px=brier_centerline_px,
                brier_blank_margin_px=brier_blank_margin_px,
                compute_ring_masks=compute_ring_masks,
                compute_fiber_targets=compute_fiber_targets,
            )
        if kind == "donor":
            return _execute_blank_donor_job(job, aug_cfg=aug_cfg, oversize=oversize)
        return _execute_hardneg_sample_job(job, aug_cfg=aug_cfg, oversize=oversize)

    if executor is not None and len(all_tasks) > 1:
        raw_results = list(executor.map(_run_any, all_tasks))
    else:
        raw_results = [_run_any(t) for t in all_tasks]

    micro_batches: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]] = []
    for l_start, l_end, d_start, d_end, h_start, h_end in micro_slices:
        sup_b = _collate_labeled_items(
            raw_results[l_start:l_end],
            compute_pu_masks=compute_pu_masks,
            compute_ring_masks=compute_ring_masks,
            compute_fiber_targets=compute_fiber_targets,
        )
        if d_end > d_start:
            sup_b["blank_donor_image"] = np.stack(raw_results[d_start:d_end], axis=0)
        if h_end > h_start:
            hpairs = raw_results[h_start:h_end]
            hn_b: dict[str, np.ndarray] | None = {
                "image": np.stack([p[0] for p in hpairs], axis=0),
                "valid": np.stack([p[1] for p in hpairs], axis=0),
                "v8in_ref_mean": np.asarray([p[2] for p in hpairs], dtype=np.float32),
                "v8in_ref_std": np.asarray([p[3] for p in hpairs], dtype=np.float32),
            }
        else:
            hn_b = None
        micro_batches.append((sup_b, hn_b))
    return micro_batches, lbl_counts, hn_counts


@dataclass(frozen=True)
class LossConfig:
    loss_mode: str = "bce_dice"  # "bce_dice" | "brier_nnpu" | "hybrid_nnpu"
    bce_label_smoothing: float = 0.25
    dice_weight: float = 0.5
    dynamic_bg_weight: float = 0.0  # Prodigle w_bg = 1 + dynamic_bg_weight * p.detach() (e.g. 4.0)
    ring_neg_weight: float = 0.0  # HercUeNet extra weight on 2-6 px ring shell outside strokes
    brier_alpha: float = 7.0
    brier_rho: float = 0.96
    brier_y_lo: float = 0.25
    brier_y_hi: float = 0.82
    brier_w_blank: float = 1.0 / 6.0
    brier_min_pos_px: int = 30
    brier_min_unlabeled_px: int = 50
    brier_pi_u_cap: float = 0.55
    brier_pi_tot_cap: float = 0.65
    brier_batch_neg_risk: bool = True
    brier_centerline_px: int = 3
    brier_blank_margin_px: int = 16
    brier_loss_weight: float = 1.0
    hybrid_bce_weight: float = 0.25
    align_nnpu_targets: bool = True
    hard_neg_weight: float = 0.8
    hard_neg_ohem_frac: float = 0.15
    hard_neg_target: float = 0.05
    rev_suppression_weight: float = 0.4
    rev_target: float = 0.05
    polarity_margin_weight: float = 0.3
    polarity_margin: float = 1.5
    aux_fiber_weight: float = 0.0
    l2sp_weight: float = 1e-4


def compute_brier_nnpu_loss(
    logits,
    pos_mask,
    valid_mask,
    *,
    certain_blank_mask=None,
    hn_logits=None,
    hn_valid_mask=None,
    cfg: LossConfig,
) -> tuple[Any, dict[str, float]]:
    """No-Ascent ``VillaBrierNNPULoss`` (DomRusso2/scribble-pu) with optional blind-rejected blank anchors."""
    import torch

    if not (0.0 < float(cfg.brier_pi_u_cap) <= 1.0):
        raise TrainingGuardError(f"brier_pi_u_cap must lie in (0, 1], got {cfg.brier_pi_u_cap!r}")
    if not (0.0 < float(cfg.brier_pi_tot_cap) <= 1.0):
        raise TrainingGuardError(f"brier_pi_tot_cap must lie in (0, 1], got {cfg.brier_pi_tot_cap!r}")

    logits_f = logits[:, 0].float() if logits.ndim == 4 else logits.float()
    valid = valid_mask > 0.5
    pos = (pos_mask > 0.5) & valid
    cb = ((certain_blank_mask > 0.5) & valid) if certain_blank_mask is not None else torch.zeros_like(pos)
    unlabeled = valid & (~pos) & (~cb)

    p = torch.sigmoid(logits_f)
    l_pos = (p - float(cfg.brier_y_hi)).pow(2)
    l_neg = (p - float(cfg.brier_y_lo)).pow(2)
    eff_alpha = max(1.05, float(cfg.brier_alpha) * float(cfg.brier_rho))

    losses = []
    n_clamped = 0
    n_pi_capped = 0
    neg_risks: list[float] = []
    pis: list[float] = []
    pis_raw: list[float] = []

    if cfg.brier_batch_neg_risk:
        n_p = float(pos.sum().item())
        n_u = float(unlabeled.sum().item())
        if n_p >= cfg.brier_min_pos_px and n_u >= cfg.brier_min_unlabeled_px:
            n_v = n_p + n_u
            frac_u = n_u / n_v
            raw_pi_u = max(0.0, (eff_alpha - 1.0) * n_p / n_u)
            pi_u = min(float(cfg.brier_pi_u_cap), raw_pi_u)
            if raw_pi_u > float(cfg.brier_pi_u_cap):
                n_pi_capped = 1
            pi_tot = min(float(cfg.brier_pi_tot_cap), max(0.01, eff_alpha * n_p / n_v))
            r_neg = l_neg[unlabeled].mean() - pi_u * l_neg[pos].mean()
            if float(r_neg.item()) < 0.0:
                n_clamped = 1
            neg_risks.append(float(r_neg.item()))
            pis.append(pi_u)
            pis_raw.append(raw_pi_u)
            losses.append(pi_tot * l_pos[pos].mean() + frac_u * torch.clamp(r_neg, min=0.0))
    else:
        for i in range(p.shape[0]):
            pi_m, ui_m = pos[i], unlabeled[i]
            n_p, n_u = float(pi_m.sum().item()), float(ui_m.sum().item())
            if n_p < cfg.brier_min_pos_px or n_u < cfg.brier_min_unlabeled_px:
                continue
            n_v = n_p + n_u
            frac_u = n_u / n_v
            raw_pi_u = max(0.0, (eff_alpha - 1.0) * n_p / n_u)
            pi_u = min(float(cfg.brier_pi_u_cap), raw_pi_u)
            if raw_pi_u > float(cfg.brier_pi_u_cap):
                n_pi_capped += 1
            pi_tot = min(float(cfg.brier_pi_tot_cap), max(0.01, eff_alpha * n_p / n_v))
            r_neg = l_neg[i][ui_m].mean() - pi_u * l_neg[i][pi_m].mean()
            if float(r_neg.item()) < 0.0:
                n_clamped += 1
            neg_risks.append(float(r_neg.item()))
            pis.append(pi_u)
            pis_raw.append(raw_pi_u)
            losses.append(pi_tot * l_pos[i][pi_m].mean() + frac_u * torch.clamp(r_neg, min=0.0))

    pu_loss = torch.stack(losses).mean() if losses else (logits_f.sum() * 0.0)

    blank_terms = []
    if cb.any():
        blank_terms.append(l_neg[cb].mean())
    if hn_logits is not None and hn_valid_mask is not None:
        hn_f = hn_logits[:, 0].float() if hn_logits.ndim == 4 else hn_logits.float()
        hn_m = hn_valid_mask > 0.5
        if hn_m.any():
            hn_p = torch.sigmoid(hn_f)
            blank_terms.append((hn_p[hn_m] - float(cfg.brier_y_lo)).pow(2).mean())

    w_blank = float(cfg.brier_w_blank)
    if blank_terms and w_blank > 0.0:
        blank_loss = sum(blank_terms) / float(len(blank_terms))
        total = (1.0 - w_blank) * pu_loss + w_blank * blank_loss
    else:
        blank_loss = logits_f.new_tensor(0.0)
        total = pu_loss

    aux = {
        "loss_brier_nnpu": float(total.detach().item()),
        "brier_clamped_frac": float(n_clamped / max(len(losses), 1)),
        "brier_neg_risk": float(sum(neg_risks) / len(neg_risks)) if neg_risks else 0.0,
        "brier_pi_u": float(sum(pis) / len(pis)) if pis else 0.0,
        "brier_pi_u_raw": float(sum(pis_raw) / len(pis_raw)) if pis_raw else 0.0,
        "brier_pi_u_capped_frac": float(n_pi_capped / max(len(pis_raw), 1)),
        "brier_blank_loss": float(blank_loss.detach().item()),
    }
    return total, aux


def compute_composite_loss(
    logits_sup_fwd,
    ink_target,
    sup_mask,
    *,
    logits_sup_rev=None,
    logits_hn_fwd=None,
    hn_valid_mask=None,
    logits_hn_rev=None,
    centerline_target=None,
    certain_blank_mask=None,
    ring_neg_mask=None,
    aux_fiber_logits=None,
    aux_fiber_target=None,
    valid_mask=None,
    model=None,
    init_params: dict[str, Any] | None = None,
    cfg: LossConfig,
) -> tuple[Any, dict[str, float]]:
    """Compute composite supervised (BCE+Dice or Brier-nnPU) + dynamic hard-neg + rev + polarity + aux fiber + L2-SP loss."""
    import torch
    import torch.nn.functional as F

    eps = 1e-6
    mode = str(cfg.loss_mode).strip().lower()
    if mode not in {"bce_dice", "brier_nnpu", "hybrid_nnpu"}:
        raise TrainingGuardError(f"unsupported loss_mode {cfg.loss_mode!r}")
    if float(cfg.brier_loss_weight) <= 0.0:
        raise TrainingGuardError(f"brier_loss_weight must be > 0, got {cfg.brier_loss_weight!r}")
    if float(cfg.hybrid_bce_weight) < 0.0:
        raise TrainingGuardError(f"hybrid_bce_weight must be >= 0, got {cfg.hybrid_bce_weight!r}")
    if float(cfg.aux_fiber_weight) < 0.0:
        raise TrainingGuardError(f"aux_fiber_weight must be >= 0, got {cfg.aux_fiber_weight!r}")

    logits_f = logits_sup_fwd[:, 0].float()
    mask = sup_mask.float()
    mask_sum = mask.sum().clamp_min(1.0)
    y_raw = ink_target.float()
    smooth = float(cfg.bce_label_smoothing)
    y_smooth = y_raw * (1.0 - smooth) + 0.5 * smooth
    probs_f = torch.sigmoid(logits_f)

    # 1. Supervised masked BCE (with optional Prodigle dynamic hard-neg weight w_bg = 1 + k*p.detach() & ring negs)
    bce_map = F.binary_cross_entropy_with_logits(logits_f, y_smooth, reduction="none")
    if cfg.dynamic_bg_weight > 0.0 or (cfg.ring_neg_weight > 0.0 and ring_neg_mask is not None):
        bg_mask = (y_raw <= 0.5) & (mask > 0.5)
        pix_weight = torch.ones_like(logits_f)
        if cfg.dynamic_bg_weight > 0.0:
            pix_weight = pix_weight + float(cfg.dynamic_bg_weight) * probs_f.detach() * bg_mask.float()
        if cfg.ring_neg_weight > 0.0 and ring_neg_mask is not None:
            pix_weight = pix_weight + float(cfg.ring_neg_weight) * (ring_neg_mask.float() * bg_mask.float())
        loss_sup_bce = (bce_map * pix_weight * mask).sum() / (pix_weight * mask).sum().clamp_min(1.0)
    else:
        loss_sup_bce = (bce_map * mask).sum() / mask_sum

    inter = (probs_f * y_raw * mask).sum()
    denom = ((probs_f + y_raw) * mask).sum()
    loss_sup_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

    use_nnpu = mode in {"brier_nnpu", "hybrid_nnpu"}
    align_targets = bool(use_nnpu and cfg.align_nnpu_targets)
    eff_hn_target = float(cfg.brier_y_lo) if align_targets else float(cfg.hard_neg_target)
    eff_rev_target = float(cfg.brier_y_lo) if align_targets else float(cfg.rev_target)
    r_hinge_floor = max(0.35, float(cfg.brier_y_lo) + 0.10) if align_targets else 0.35

    parts: dict[str, float] = {
        "loss_sup_bce": float(loss_sup_bce.detach().item()),
        "loss_sup_dice": float(loss_sup_dice.detach().item()),
        "loss_brier_nnpu": 0.0,
        "loss_hardneg": 0.0,
        "loss_rev": 0.0,
        "loss_pol": 0.0,
        "loss_aux_fiber": 0.0,
        "loss_l2sp": 0.0,
        "eff_hard_neg_target": eff_hn_target,
        "eff_rev_target": eff_rev_target,
    }

    if mode == "bce_dice":
        total = loss_sup_bce + cfg.dice_weight * loss_sup_dice
    else:
        pos_tgt = centerline_target if centerline_target is not None else y_raw
        nnpu_loss, nnpu_aux = compute_brier_nnpu_loss(
            logits_sup_fwd,
            pos_tgt,
            sup_mask,
            certain_blank_mask=certain_blank_mask,
            hn_logits=logits_hn_fwd,
            hn_valid_mask=hn_valid_mask,
            cfg=cfg,
        )
        parts.update(nnpu_aux)
        brier_w = float(cfg.brier_loss_weight)
        if mode == "brier_nnpu":
            total = brier_w * nnpu_loss
        else:
            total = brier_w * nnpu_loss + float(cfg.hybrid_bce_weight) * (loss_sup_bce + cfg.dice_weight * loss_sup_dice)

    # 2. Hard-negative OHEM + full-patch suppression loss (aligned to brier_y_lo in nnPU modes to prevent target clash)
    if logits_hn_fwd is not None and hn_valid_mask is not None and cfg.hard_neg_weight > 0.0:
        hn_logits = logits_hn_fwd[:, 0].float()
        hn_mask = hn_valid_mask.float()
        hn_target = torch.full_like(hn_logits, eff_hn_target)
        hn_bce_map = F.binary_cross_entropy_with_logits(hn_logits, hn_target, reduction="none")
        hn_valid_bool = hn_mask > 0.5
        if hn_valid_bool.any():
            valid_losses = hn_bce_map[hn_valid_bool]
            full_mean = valid_losses.mean()
            k = max(1, math.ceil(valid_losses.numel() * float(cfg.hard_neg_ohem_frac)))
            ohem_mean = torch.topk(valid_losses, k=k, sorted=False).values.mean()
            loss_hn = 0.5 * full_mean + 0.5 * ohem_mean
        else:
            loss_hn = hn_logits.sum() * 0.0
        total = total + cfg.hard_neg_weight * loss_hn
        parts["loss_hardneg"] = float(loss_hn.detach().item())

    # 3. Reversed-depth suppression loss (penalize firing on z-reversed slabs)
    if cfg.rev_suppression_weight > 0.0 and (logits_sup_rev is not None or logits_hn_rev is not None):
        rev_terms = []
        if logits_sup_rev is not None:
            r_log = logits_sup_rev[:, 0].float()
            r_tgt = torch.full_like(r_log, eff_rev_target)
            r_bce = (F.binary_cross_entropy_with_logits(r_log, r_tgt, reduction="none") * mask).sum() / mask_sum
            r_hinge = (F.relu(torch.sigmoid(r_log) - r_hinge_floor).pow(2) * mask).sum() / mask_sum
            rev_terms.append(r_bce + 2.0 * r_hinge)
        if logits_hn_rev is not None and hn_valid_mask is not None:
            hr_log = logits_hn_rev[:, 0].float()
            hr_mask = hn_valid_mask.float()
            hr_sum = hr_mask.sum().clamp_min(1.0)
            hr_tgt = torch.full_like(hr_log, eff_rev_target)
            hr_bce = (F.binary_cross_entropy_with_logits(hr_log, hr_tgt, reduction="none") * hr_mask).sum() / hr_sum
            rev_terms.append(hr_bce)
        loss_rev = sum(rev_terms) / max(len(rev_terms), 1)
        total = total + cfg.rev_suppression_weight * loss_rev
        parts["loss_rev"] = float(loss_rev.detach().item())

    # 4. Polarity-contrast margin loss (centerline-targeted in nnPU modes to avoid stroke-halo bloat)
    if logits_sup_rev is not None and cfg.polarity_margin_weight > 0.0:
        pol_pos_ref = centerline_target.float() if (use_nnpu and centerline_target is not None) else y_raw
        ink_only = (pol_pos_ref > 0.5) & (mask > 0.5)
        if ink_only.any():
            r_log = logits_sup_rev[:, 0].float()
            margin_hinge = F.relu(float(cfg.polarity_margin) - (logits_f[ink_only] - r_log[ink_only]))
            loss_pol = margin_hinge.mean()
        else:
            loss_pol = logits_f.sum() * 0.0
        total = total + cfg.polarity_margin_weight * loss_pol
        parts["loss_pol"] = float(loss_pol.detach().item())

    # 5. Optional auxiliary papyrus-fiber factorization loss (2-ch ortho2 BCE or 4-class fiber_ink_4class CE)
    if aux_fiber_logits is not None and aux_fiber_target is not None and float(cfg.aux_fiber_weight) > 0.0:
        fib_logits = aux_fiber_logits.float()
        fib_tgt = aux_fiber_target.float()
        if int(fib_logits.shape[1]) == 4:
            cls_target = m3.build_fiber_ink_4class_targets(fib_tgt, y_raw.unsqueeze(1), mask.unsqueeze(1))
            if (cls_target != -100).any():
                loss_aux_fiber = F.cross_entropy(
                    fib_logits, cls_target, ignore_index=-100, label_smoothing=0.05
                )
            else:
                loss_aux_fiber = fib_logits.sum() * 0.0
        else:
            fib_mask = (valid_mask.float() if valid_mask is not None else mask).unsqueeze(1).expand_as(fib_logits)
            fib_bce = F.binary_cross_entropy_with_logits(fib_logits, fib_tgt, reduction="none")
            loss_aux_fiber = (fib_bce * fib_mask).sum() / fib_mask.sum().clamp_min(1.0)
        total = total + float(cfg.aux_fiber_weight) * loss_aux_fiber
        parts["loss_aux_fiber"] = float(loss_aux_fiber.detach().item())

    # 6. Anchor L2-SP weight regularization toward initialization checkpoint:
    # Standard 0.5 * alpha * ||w - w_0||_2^2 so per-weight gradient is alpha * (w - w_0),
    # matching weight-decay scale without vanishing by 1 / 34.5M.
    if model is not None and init_params and cfg.l2sp_weight > 0.0:
        sq_diff = logits_f.new_tensor(0.0)
        for name, param in model.named_parameters():
            if param.requires_grad and name in init_params:
                ref = init_params[name]
                sq_diff = sq_diff + (param.float() - ref).pow(2).sum()
        loss_l2sp = 0.5 * sq_diff
        total = total + cfg.l2sp_weight * loss_l2sp
        parts["loss_l2sp"] = float((cfg.l2sp_weight * loss_l2sp).detach().item())

    parts["loss_total"] = float(total.detach().item())
    if not math.isfinite(parts["loss_total"]):
        raise RuntimeError(f"non-finite training loss encountered: {parts} (eps={eps})")
    return total, parts


def compute_negative_suppression_loss(
    *,
    sup_mask=None,
    logits_sup_rev=None,
    logits_hn_fwd=None,
    hn_valid_mask=None,
    logits_hn_rev=None,
    cfg: LossConfig,
) -> tuple[Any | None, dict[str, float]]:
    """Compute strictly negative-suppression loss (OHEM+mean HN BCE + reversed-Z BCE/hinge; ZERO Dice on HN).

    Matches terms 2 & 3 of :func:`compute_composite_loss` identically so ``--grad-project-hn`` can
    backpropagate negative suppression separately and project out any component opposing ``g_pos``.
    """
    import torch
    import torch.nn.functional as F

    mode = str(cfg.loss_mode).strip().lower()
    use_nnpu = mode in {"brier_nnpu", "hybrid_nnpu"}
    align_targets = bool(use_nnpu and cfg.align_nnpu_targets)
    eff_hn_target = float(cfg.brier_y_lo) if align_targets else float(cfg.hard_neg_target)
    eff_rev_target = float(cfg.brier_y_lo) if align_targets else float(cfg.rev_target)
    r_hinge_floor = max(0.35, float(cfg.brier_y_lo) + 0.10) if align_targets else 0.35

    total = None
    parts: dict[str, float] = {"loss_hardneg": 0.0, "loss_rev": 0.0}

    if logits_hn_fwd is not None and hn_valid_mask is not None and float(cfg.hard_neg_weight) > 0.0:
        hn_logits = logits_hn_fwd[:, 0].float()
        hn_valid_bool = hn_valid_mask.float() > 0.5
        if hn_valid_bool.any():
            hn_target = torch.full_like(hn_logits, eff_hn_target)
            valid_losses = F.binary_cross_entropy_with_logits(hn_logits, hn_target, reduction="none")[hn_valid_bool]
            full_mean = valid_losses.mean()
            k = max(1, math.ceil(valid_losses.numel() * float(cfg.hard_neg_ohem_frac)))
            ohem_mean = torch.topk(valid_losses, k=k, sorted=False).values.mean()
            loss_hn = 0.5 * full_mean + 0.5 * ohem_mean
        else:
            loss_hn = hn_logits.sum() * 0.0
        term = float(cfg.hard_neg_weight) * loss_hn
        total = term if total is None else (total + term)
        parts["loss_hardneg"] = float(loss_hn.detach().item())

    if float(cfg.rev_suppression_weight) > 0.0 and (logits_sup_rev is not None or logits_hn_rev is not None):
        rev_terms = []
        if logits_sup_rev is not None and sup_mask is not None:
            mask = sup_mask.float()
            mask_sum = mask.sum().clamp_min(1.0)
            r_log = logits_sup_rev[:, 0].float()
            r_tgt = torch.full_like(r_log, eff_rev_target)
            r_bce = (F.binary_cross_entropy_with_logits(r_log, r_tgt, reduction="none") * mask).sum() / mask_sum
            r_hinge = (F.relu(torch.sigmoid(r_log) - r_hinge_floor).pow(2) * mask).sum() / mask_sum
            rev_terms.append(r_bce + 2.0 * r_hinge)
        if logits_hn_rev is not None and hn_valid_mask is not None:
            hr_log = logits_hn_rev[:, 0].float()
            hr_mask = hn_valid_mask.float()
            hr_sum = hr_mask.sum().clamp_min(1.0)
            hr_tgt = torch.full_like(hr_log, eff_rev_target)
            hr_bce = (F.binary_cross_entropy_with_logits(hr_log, hr_tgt, reduction="none") * hr_mask).sum() / hr_sum
            rev_terms.append(hr_bce)
        if rev_terms:
            loss_rev = sum(rev_terms) / float(len(rev_terms))
            term = float(cfg.rev_suppression_weight) * loss_rev
            total = term if total is None else (total + term)
            parts["loss_rev"] = float(loss_rev.detach().item())

    return total, parts


def _masked_bce_dice_pair(logits_4d, y_raw, mask, *, cfg: LossConfig):
    import torch
    import torch.nn.functional as F

    lf = logits_4d[:, 0].float()
    m = mask.float()
    msum = m.sum().clamp_min(1.0)
    yr = y_raw.float()
    smooth = float(cfg.bce_label_smoothing)
    ys = yr * (1.0 - smooth) + 0.5 * smooth
    pf = torch.sigmoid(lf)
    bce_map = F.binary_cross_entropy_with_logits(lf, ys, reduction="none")
    if float(cfg.dynamic_bg_weight) > 0.0:
        bg_mask = (yr <= 0.5) & (m > 0.5)
        pix_w = 1.0 + float(cfg.dynamic_bg_weight) * pf.detach() * bg_mask.float()
        loss_bce = (bce_map * pix_w * m).sum() / (pix_w * m).sum().clamp_min(1.0)
    else:
        loss_bce = (bce_map * m).sum() / msum
    inter = (pf * yr * m).sum()
    denom = ((pf + yr) * m).sum()
    loss_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return loss_bce + float(cfg.dice_weight) * loss_dice, loss_bce, loss_dice


def compute_coupled_h1_supervised_loss(
    *,
    z_fused,
    z_local,
    z_context,
    ink_target,
    sup_mask,
    z_alt=None,
    z_context_alt=None,
    logits_sup_rev=None,
    ring_neg_mask=None,
    model=None,
    init_params: dict[str, Any] | None = None,
    cfg: LossConfig,
    aux_branch_weight: float = 0.5,
    alt_context_weight: float = 1.0,
    consistency_weight: float = 0.2,
    decouple_branches: bool = False,
) -> tuple[Any, dict[str, float]]:
    """Compute coupled H1 supervised loss on central ``core x core`` logits.

    Implements the convergent GPT-6 Pro H1 objective:
      ``L1 = B(z, Y; M) + w_aux*(B(a, Y; M) + B(b, Y; M)) + w_alt*B(z', Y; M) + w_cons*<|sig(z)-sig(z')|>_M``
    plus polarity-margin contrast and L2-SP regularization (on warm-started ``context.*`` only).
    When ``decouple_branches=True``, trains ``a`` and ``b`` independently with zero fused-logit gradient.
    """
    import torch

    core = int(z_fused.shape[-1])
    y_c = m3.coupled_h1_center_crop(ink_target, core)
    m_c = m3.coupled_h1_center_crop(sup_mask, core)
    r_c = m3.coupled_h1_center_crop(ring_neg_mask, core) if ring_neg_mask is not None else None

    if decouple_branches:
        loss_loc, bce_loc, dice_loc = _masked_bce_dice_pair(z_local, y_c, m_c, cfg=cfg)
        loss_ctx, bce_ctx, dice_ctx = _masked_bce_dice_pair(z_context, y_c, m_c, cfg=cfg)
        total = loss_loc + loss_ctx
        parts: dict[str, float] = {
            "loss_sup_bce": float(0.5 * (bce_loc.detach().item() + bce_ctx.detach().item())),
            "loss_sup_dice": float(0.5 * (dice_loc.detach().item() + dice_ctx.detach().item())),
            "loss_brier_nnpu": 0.0,
            "loss_hardneg": 0.0,
            "loss_rev": 0.0,
            "loss_pol": 0.0,
            "loss_aux_fiber": 0.0,
            "loss_l2sp": 0.0,
            "loss_h1_local": float(loss_loc.detach().item()),
            "loss_h1_context": float(loss_ctx.detach().item()),
            "loss_h1_alt": 0.0,
            "loss_h1_cons": 0.0,
        }
        if z_context_alt is not None and (alt_context_weight > 0.0 or consistency_weight > 0.0):
            loss_alt, _, _ = _masked_bce_dice_pair(z_context_alt, y_c, m_c, cfg=cfg)
            m_f = m_c.float()
            cons = ((torch.sigmoid(z_context[:, 0].float()) - torch.sigmoid(z_context_alt[:, 0].float())).abs() * m_f).sum() / m_f.sum().clamp_min(1.0)
            if alt_context_weight > 0.0:
                total = total + float(alt_context_weight) * loss_alt
                parts["loss_h1_alt"] = float(loss_alt.detach().item())
            if consistency_weight > 0.0:
                total = total + float(consistency_weight) * cons
                parts["loss_h1_cons"] = float(cons.detach().item())
        if model is not None and init_params and cfg.l2sp_weight > 0.0:
            sq_diff = z_local.new_tensor(0.0)
            for name, param in model.named_parameters():
                if param.requires_grad and name in init_params:
                    sq_diff = sq_diff + (param.float() - init_params[name]).pow(2).sum()
            loss_l2sp = 0.5 * sq_diff
            total = total + cfg.l2sp_weight * loss_l2sp
            parts["loss_l2sp"] = float((cfg.l2sp_weight * loss_l2sp).detach().item())
        parts["loss_total"] = float(total.detach().item())
        if not math.isfinite(parts["loss_total"]):
            raise RuntimeError(f"non-finite decoupled H1 training loss: {parts}")
        return total, parts

    # Coupled mode: fused z via standard composite loss (sup BCE+Dice + polarity margin + L2-SP)
    total, parts = compute_composite_loss(
        z_fused,
        y_c,
        m_c,
        logits_sup_rev=logits_sup_rev,
        ring_neg_mask=r_c,
        model=model,
        init_params=init_params,
        cfg=cfg,
    )
    parts["loss_h1_local"] = 0.0
    parts["loss_h1_context"] = 0.0
    parts["loss_h1_alt"] = 0.0
    parts["loss_h1_cons"] = 0.0

    if float(aux_branch_weight) > 0.0:
        loss_loc, _, _ = _masked_bce_dice_pair(z_local, y_c, m_c, cfg=cfg)
        loss_ctx, _, _ = _masked_bce_dice_pair(z_context, y_c, m_c, cfg=cfg)
        total = total + float(aux_branch_weight) * (loss_loc + loss_ctx)
        parts["loss_h1_local"] = float(loss_loc.detach().item())
        parts["loss_h1_context"] = float(loss_ctx.detach().item())

    if z_alt is not None:
        if float(alt_context_weight) > 0.0:
            loss_alt, _, _ = _masked_bce_dice_pair(z_alt, y_c, m_c, cfg=cfg)
            total = total + float(alt_context_weight) * loss_alt
            parts["loss_h1_alt"] = float(loss_alt.detach().item())
        if float(consistency_weight) > 0.0:
            m_f = m_c.float()
            cons = (
                (torch.sigmoid(z_fused[:, 0].float()) - torch.sigmoid(z_alt[:, 0].float())).abs() * m_f
            ).sum() / m_f.sum().clamp_min(1.0)
            total = total + float(consistency_weight) * cons
            parts["loss_h1_cons"] = float(cons.detach().item())

    parts["loss_total"] = float(total.detach().item())
    if not math.isfinite(parts["loss_total"]):
        raise RuntimeError(f"non-finite coupled H1 training loss: {parts}")
    return total, parts


def compute_coupled_h1_negative_loss(
    *,
    sup_mask_core=None,
    logits_sup_rev_core=None,
    hn_branches: dict[str, Any] | None = None,
    hn_valid_mask=None,
    logits_hn_rev=None,
    cfg: LossConfig,
    aux_hn_branch_weight: float = 0.25,
    decouple_branches: bool = False,
) -> tuple[Any | None, dict[str, float]]:
    """Compute PCGrad-compatible negative suppression for ``coupled_h1`` (OHEM+mean HN BCE + rev; ZERO Dice)."""
    z_hn = hn_branches["logits"] if (hn_branches is not None and not decouple_branches) else None
    total, parts = compute_negative_suppression_loss(
        sup_mask=sup_mask_core,
        logits_sup_rev=logits_sup_rev_core,
        logits_hn_fwd=z_hn,
        hn_valid_mask=hn_valid_mask,
        logits_hn_rev=logits_hn_rev,
        cfg=cfg,
    )
    if hn_branches is not None and hn_valid_mask is not None and float(cfg.hard_neg_weight) > 0.0:
        br_w = 1.0 if decouple_branches else float(aux_hn_branch_weight)
        if br_w > 0.0:
            cfg_hn_only = LossConfig(**{**asdict(cfg), "rev_suppression_weight": 0.0})
            loc_loss, _ = compute_negative_suppression_loss(
                logits_hn_fwd=hn_branches["local_logits"],
                hn_valid_mask=hn_valid_mask,
                cfg=cfg_hn_only,
            )
            ctx_loss, _ = compute_negative_suppression_loss(
                logits_hn_fwd=hn_branches["context_logits"],
                hn_valid_mask=hn_valid_mask,
                cfg=cfg_hn_only,
            )
            br_term = None
            if loc_loss is not None:
                br_term = br_w * loc_loss
            if ctx_loss is not None:
                br_term = (br_w * ctx_loss) if br_term is None else (br_term + br_w * ctx_loss)
            if br_term is not None:
                total = br_term if total is None else (total + br_term)
                parts["loss_hardneg"] = float(parts["loss_hardneg"] + br_term.detach().item() / max(float(cfg.hard_neg_weight), 1e-6))
    return total, parts


def project_conflicting_negative_gradients(
    trainable_params: Sequence[Any],
    pos_grads: Sequence[Any | None],
    neg_grads: Sequence[Any | None],
    *,
    hn_budget: float = 0.35,
) -> dict[str, Any]:
    """Apply exact Q4 PCGrad orthogonal projection + norm budget cap and assign combined ``p.grad``.

    Computes ``g_neg_perp = g_neg - (min(0, <g_neg, g_pos>) / ||g_pos||^2) * g_pos`` globally over
    shared trainable parameters, then caps ``||g_neg_perp|| <= hn_budget * ||g_pos||`` before setting
    ``p.grad = g_pos + g_neg_final``. Scale-invariant under FP16 ``GradScaler``; passes non-finite
    gradients through cleanly so ``step_optimizer_with_amp`` detects and skips overflows.
    """
    import torch

    if len(trainable_params) != len(pos_grads) or len(trainable_params) != len(neg_grads):
        raise ValueError("trainable_params, pos_grads, and neg_grads must have equal length")

    norm_pos_sq = 0.0
    norm_neg_sq = 0.0
    dot_pn = 0.0
    nonfinite = False

    for gp, gn in zip(pos_grads, neg_grads, strict=True):
        if gp is not None:
            gpf = gp.float()
            psq = float(torch.dot(gpf.reshape(-1), gpf.reshape(-1)).item())
            if not math.isfinite(psq):
                nonfinite = True
            norm_pos_sq += psq
        if gn is not None:
            gnf = gn.float()
            nsq = float(torch.dot(gnf.reshape(-1), gnf.reshape(-1)).item())
            if not math.isfinite(nsq):
                nonfinite = True
            norm_neg_sq += nsq
        if gp is not None and gn is not None:
            d = float(torch.dot(gp.float().reshape(-1), gn.float().reshape(-1)).item())
            if not math.isfinite(d):
                nonfinite = True
            dot_pn += d

    if nonfinite:
        for p, gp, gn in zip(trainable_params, pos_grads, neg_grads, strict=True):
            if gp is not None and gn is not None:
                p.grad = (gp + gn).to(dtype=p.dtype)
            elif gp is not None:
                p.grad = gp.to(dtype=p.dtype)
            elif gn is not None:
                p.grad = gn.to(dtype=p.dtype)
            else:
                p.grad = None
        return {
            "nonfinite": True,
            "projected": False,
            "budget_clipped": False,
            "cos_before": None,
            "cos_after": None,
            "norm_pos": None,
            "norm_neg_raw": None,
            "norm_neg_final": None,
        }

    norm_pos = math.sqrt(max(norm_pos_sq, 0.0))
    norm_neg = math.sqrt(max(norm_neg_sq, 0.0))
    cos_before = (dot_pn / (norm_pos * norm_neg)) if (norm_pos > 1e-12 and norm_neg > 1e-12) else 0.0

    # Exact Q4 projection: remove negative projection along g_pos when <g_neg, g_pos> < 0
    projected = bool(dot_pn < 0.0 and norm_pos_sq > 1e-18)
    proj_coeff = (dot_pn / norm_pos_sq) if projected else 0.0

    # Compute exact norm of g_neg_perp algebraically: ||g_neg - proj_coeff * g_pos||^2 = ||g_neg||^2 - dot^2/||g_pos||^2
    if projected:
        norm_perp_sq = max(0.0, norm_neg_sq - (dot_pn * dot_pn) / norm_pos_sq)
    else:
        norm_perp_sq = norm_neg_sq
    norm_perp = math.sqrt(norm_perp_sq)

    budget = float(hn_budget)
    budget_clipped = False
    neg_scale = 1.0
    if budget >= 0.0 and norm_pos > 1e-12 and norm_perp > (budget * norm_pos):
        neg_scale = (budget * norm_pos) / max(norm_perp, 1e-12)
        budget_clipped = True
    elif budget == 0.0:
        neg_scale = 0.0
        budget_clipped = bool(norm_perp > 0.0)

    # Write combined p.grad = g_pos + neg_scale * (g_neg - proj_coeff * g_pos)
    pos_coeff = 1.0 - (neg_scale * proj_coeff)
    for p, gp, gn in zip(trainable_params, pos_grads, neg_grads, strict=True):
        if gp is not None and gn is not None:
            comb = gp.float().mul(pos_coeff).add(gn.float(), alpha=neg_scale)
            p.grad = comb.to(dtype=p.dtype)
        elif gp is not None:
            p.grad = gp.float().mul(pos_coeff).to(dtype=p.dtype)
        elif gn is not None:
            p.grad = gn.float().mul(neg_scale).to(dtype=p.dtype)
        else:
            p.grad = None

    norm_neg_final = norm_perp * neg_scale
    cos_after = 0.0 if projected else cos_before
    return {
        "nonfinite": False,
        "projected": projected,
        "budget_clipped": budget_clipped,
        "cos_before": float(cos_before),
        "cos_after": float(cos_after),
        "norm_pos": float(norm_pos),
        "norm_neg_raw": float(norm_neg),
        "norm_neg_final": float(norm_neg_final),
    }


# ------------------------------------------------------------------------------------------
# Model loading, parameter inventory, EMA, and villa_reader drop-in export
# ------------------------------------------------------------------------------------------


def _resolve_extra_checkpoint(
    spec_name: str,
    *,
    data_root: Path | None,
    download_dir: Path | None,
    allow_download: bool,
) -> tuple[Path, str]:
    """Resolve & SHA-256-verify an extra holdout-clean checkpoint (e.g. reader_v4, ink_8um_v8in)."""
    meta = EXTRA_CHECKPOINT_SPECS[spec_name]
    expected_sha = str(meta["sha256"]).lower()
    relpath = Path(meta["relpath"])
    fname = str(meta["filename"])

    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(Path(data_root) / relpath)
        candidates.append(Path(data_root) / "checkpoints" / fname)
        candidates.append(Path(data_root) / "cache" / "diverse_models" / fname)
    if download_dir is not None:
        candidates.append(Path(download_dir) / fname)

    for cand in candidates:
        if cand.is_file():
            got = _sha256_file(cand)
            if got != expected_sha:
                raise TrainingGuardError(
                    f"SHA-256 mismatch for cached {spec_name!r} at {cand}: got {got}, expected {expected_sha}"
                )
            return cand.resolve(), expected_sha

    if not allow_download:
        raise FileNotFoundError(
            f"Checkpoint {spec_name!r} not found locally (checked {[str(c) for c in candidates]}); "
            "pass --allow-download to fetch and SHA-256-verify from Hugging Face."
        )
    dst_dir = Path(download_dir) if download_dir is not None else (Path(data_root) / "checkpoints" if data_root else Path("."))
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / fname
    tmp = dst.with_suffix(dst.suffix + ".part")
    url = str(meta["url"])
    print(f"[ckpt] downloading {spec_name} from {url} -> {dst}", flush=True)
    with urllib.request.urlopen(url, timeout=180) as resp, tmp.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1 << 20)
    got = _sha256_file(tmp)
    if got != expected_sha:
        tmp.unlink(missing_ok=True)
        raise TrainingGuardError(f"Downloaded {spec_name!r} SHA-256 mismatch: got {got}, expected {expected_sha}")
    tmp.replace(dst)
    return dst.resolve(), expected_sha


MODEL_TYPE_V8IN = "resnet3d50_v8in"
_V8IN_WEIGHT_CONTAINERS = ("ema_model", "model")


def set_v8in_grad_checkpointing(model: Any, enabled: bool) -> None:
    """Toggle gradient checkpointing on ``V8InDetector.backbone`` without altering state_dict keys."""
    import types

    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    bb = model.backbone
    bb.grad_checkpointing = bool(enabled)
    if not hasattr(bb, "_orig_v8in_forward"):
        bb._orig_v8in_forward = bb.forward

    def _ckpt_forward(self, x):
        if not (self.grad_checkpointing and self.training):
            return self._orig_v8in_forward(x)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        if not x.requires_grad:
            x1 = self.layer1(x)
            x2 = self.layer2(x1)
            x3 = self.layer3(x2)
            x4 = self.layer4(x3)
            return [x1, x2, x3, x4]
        x1 = grad_checkpoint(self.layer1, x, use_reentrant=False)
        x2 = grad_checkpoint(self.layer2, x1, use_reentrant=False)
        x3 = grad_checkpoint(self.layer3, x2, use_reentrant=False)
        x4 = grad_checkpoint(self.layer4, x3, use_reentrant=False)
        return [x1, x2, x3, x4]

    bb.forward = types.MethodType(_ckpt_forward, bb)


def set_v8in_scroll_norm(model: Any, enabled: bool, *, sd_floor: float = 0.12) -> None:
    """Non-invasively replace ``V8InDetector.normalization`` with scroll-ref / ``sd_floor`` norm.

    Preserves 100% of ``state_dict`` parameter keys (reuses exact ``normalization.weight`` & ``bias``)
    and leaves frozen ``vesuvius_lab.diverse_models`` completely untouched. When a caller enters
    :func:`v8in_scroll_norm_context`, normalizes tiles by scroll-level ``(ref_mean, clamp(ref_std, sd_floor))``;
    otherwise falls back to per-tile ``sd_floor``-clamped InstanceNorm so flat ``0.08``-std tiles are
    never noise-amplified.
    """
    import types

    import torch

    floor_val = float(sd_floor)
    if not math.isfinite(floor_val) or floor_val <= 0.0:
        raise TrainingGuardError(f"--v8in-scroll-norm-sd-floor must be > 0 (got {sd_floor!r})")

    norm_mod = model.normalization
    if not hasattr(norm_mod, "_orig_v8in_norm_forward"):
        norm_mod._orig_v8in_norm_forward = norm_mod.forward
    model._v8in_scroll_norm_enabled = bool(enabled)
    model._v8in_scroll_norm_sd_floor = floor_val
    norm_mod._v8in_scroll_norm_sd_floor = floor_val
    norm_mod._v8in_scroll_ref = None

    if not enabled:
        norm_mod.forward = norm_mod._orig_v8in_norm_forward
        return

    def _scroll_norm_forward(self, x):
        floor = float(getattr(self, "_v8in_scroll_norm_sd_floor", 0.12))
        ref = getattr(self, "_v8in_scroll_ref", None)
        xf = x.float()
        if ref is not None:
            ref_mu, ref_sd = ref
            if torch.is_tensor(ref_mu):
                mu = ref_mu.to(device=xf.device, dtype=torch.float32).reshape(-1, 1, 1, 1, 1)
                sd = ref_sd.to(device=xf.device, dtype=torch.float32).reshape(-1, 1, 1, 1, 1).clamp_min(floor)
            else:
                mu = xf.new_tensor(float(ref_mu)).reshape(1, 1, 1, 1, 1)
                sd = xf.new_tensor(max(float(ref_sd), floor)).reshape(1, 1, 1, 1, 1)
        else:
            mu = xf.mean(dim=(2, 3, 4), keepdim=True)
            sd = torch.sqrt(xf.var(dim=(2, 3, 4), unbiased=False, keepdim=True) + float(self.eps)).clamp_min(floor)
        y = (xf - mu) / sd
        if self.weight is not None:
            y = y * self.weight.float().reshape(1, -1, 1, 1, 1)
        if self.bias is not None:
            y = y + self.bias.float().reshape(1, -1, 1, 1, 1)
        return y.to(dtype=x.dtype)

    norm_mod.forward = types.MethodType(_scroll_norm_forward, norm_mod)


@contextmanager
def v8in_scroll_norm_context(model: Any, ref_mean: Any | None, ref_std: Any | None):
    """Attach scroll-level reference stats ``(ref_mean, ref_std)`` onto ``model`` for the scope of a call."""
    if not bool(getattr(model, "_v8in_scroll_norm_enabled", False)) or ref_mean is None or ref_std is None:
        yield
        return
    norm_mod = model.normalization
    prev = getattr(norm_mod, "_v8in_scroll_ref", None)
    norm_mod._v8in_scroll_ref = (ref_mean, ref_std)
    try:
        yield
    finally:
        norm_mod._v8in_scroll_ref = prev


def freeze_batchnorm_stats(model: Any) -> int:
    """Set every ``BatchNorm{1,2,3}d`` / ``SyncBatchNorm`` layer to ``.eval()`` so running stats stay frozen.

    Preserves ``InstanceNorm3d`` per-tile contrast normalization and keeps BN affine ``weight``/``bias``
    trainable while preventing small-batch or hard-negative running-stat drift across scrolls.
    """
    from torch import nn

    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    count = 0
    for mod in model.modules():
        if isinstance(mod, bn_types):
            mod.eval()
            count += 1
    return count


def _extract_v8in_state_from_pth(
    payload: Any,
    *,
    prefer_container: str | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("v8in .pth checkpoint must be a non-empty mapping")
    cfg = payload.get("config")
    if isinstance(cfg, dict):
        mtype = cfg.get("model_type")
        if mtype is not None and mtype != MODEL_TYPE_V8IN:
            raise ValueError(f"expected model_type={MODEL_TYPE_V8IN!r}, got {mtype!r}")
    if prefer_container is not None:
        sub = payload.get(prefer_container)
        if isinstance(sub, dict) and sub:
            return prefer_container, sub, dict(cfg) if isinstance(cfg, dict) else {}
        raise ValueError(f"v8in checkpoint missing requested container {prefer_container!r}")
    for name in _V8IN_WEIGHT_CONTAINERS:
        sub = payload.get(name)
        if isinstance(sub, dict) and sub:
            return name, sub, dict(cfg) if isinstance(cfg, dict) else {}
    raise ValueError(f"v8in checkpoint has no model state; expected one of {_V8IN_WEIGHT_CONTAINERS}")


def load_v8in_checkpoint(
    ckpt_path: str | Path,
    device: Any = "cuda",
    *,
    trainable: bool = False,
    prefer_container: str | None = None,
    expected_sha256: str | None = None,
    grad_checkpointing: bool = False,
):
    """Load ``YoussefMoNader/ink-8um-v8in`` ``.safetensors`` or exported ``resnet3d50_v8in`` ``.pth`` strictly."""
    import torch

    path = Path(ckpt_path)
    if expected_sha256 is not None:
        dm.verify_sha256(path, expected_sha256)

    model = dm._build_v8in_module()
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
        loaded_cfg: dict[str, Any] = {}
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        _container, raw_state, loaded_cfg = _extract_v8in_state_from_pth(payload, prefer_container=prefer_container)
        state = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_state.items()}
    model.load_state_dict(state, strict=True)
    img_norm = loaded_cfg.get("image_normalization") if isinstance(loaded_cfg, dict) else None
    if isinstance(img_norm, dict) and bool(img_norm.get("v8in_scroll_norm", False)):
        set_v8in_scroll_norm(
            model,
            True,
            sd_floor=float(img_norm.get("v8in_scroll_norm_sd_floor", 0.12)),
        )
    if grad_checkpointing:
        set_v8in_grad_checkpointing(model, True)
    if trainable:
        return model.float().requires_grad_(True).train().to(device)
    return model.float().requires_grad_(False).eval().to(device)


def export_v8in_checkpoint(
    model: Any,
    export_path: str | Path,
    *,
    step: int,
    training_meta: dict[str, Any] | None = None,
    ema_state: dict[str, Any] | None = None,
    verify_reload: bool = True,
    v8in_scroll_norm: bool = False,
    v8in_scroll_norm_sd_floor: float = 0.12,
    canonical_z_center: bool = False,
    canonical_z_target_offset: int = -2,
) -> dict[str, Any]:
    """Export a ``weights_only=True``-safe ``resnet3d50_v8in`` ``.pth`` checkpoint and self-verify reload."""
    import torch

    out_path = Path(export_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_state = {
        k: (v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    cfg: dict[str, Any] = {
        "model_type": MODEL_TYPE_V8IN,
        "in_depth": int(getattr(model, "in_depth", 24)),
        "tile_size": int(getattr(model, "tile_size", 64)),
        "clip_max": int(getattr(model, "clip_max", 200)),
        "stride": 21,
        "input_upsample_depth": int(getattr(model, "input_upsample_depth", 96)),
        "input_upsample_hw": int(getattr(model, "input_upsample_hw", 256)),
        "image_normalization": {
            "mode": "v8in_clip200",
            "clip_max": int(getattr(model, "clip_max", 200)),
            "divisor": 255.0,
            "v8in_scroll_norm": bool(v8in_scroll_norm),
            "v8in_scroll_norm_sd_floor": float(v8in_scroll_norm_sd_floor),
            "canonical_z_center": bool(canonical_z_center),
            "canonical_z_target_offset": int(canonical_z_target_offset),
        },
    }
    if training_meta is not None:
        cfg["vesuvius_lab_training"] = json.loads(json.dumps(training_meta, default=str))

    payload: dict[str, Any] = {
        "model": model_state,
        "config": cfg,
        "step": int(step),
    }
    if ema_state is not None:
        payload["ema_model"] = {
            k: (v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu())
            for k, v in ema_state.items()
        }

    tmp = out_path.with_suffix(".pth.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    digest = _sha256_file(out_path)

    reload_info: dict[str, Any] = {"verified": False}
    if verify_reload:
        reloaded = load_v8in_checkpoint(out_path, device="cpu", trainable=False, expected_sha256=digest)
        reload_info = {
            "verified": True,
            "container": "ema_model" if ema_state is not None else "model",
            "patch": int(reloaded.tile_size),
            "depth": int(reloaded.in_depth),
            "aliases_ignored": 0,
            "family": "v8in",
            "arch": {
                "family": MODEL_TYPE_V8IN,
                "in_depth": int(reloaded.in_depth),
                "tile_size": int(reloaded.tile_size),
            },
        }
    return {
        "path": str(out_path),
        "sha256": digest,
        "size_bytes": out_path.stat().st_size,
        "v8in_reload": reload_info,
        "villa_reader_reload": reload_info,
    }


def load_init_checkpoint(
    init_spec: str,
    *,
    data_root: Path | None,
    download_dir: Path | None,
    allow_download: bool,
    device: str,
    allow_v8in: bool = False,
    trainable_v8in: bool = False,
) -> dict[str, Any]:
    """Load holdout-clean ``argus_v3_ik_clean`` / ``reader_v3`` / ``reader_v4`` / ``ink_8um_v8in`` / custom ``.pth``."""
    validate_checkpoint_firewall(init_spec)

    import torch

    # Orthogonal cross-family v8-in (ResNet3D-50 + InstanceNorm3d) for fine-tuning or Pareto eval
    if init_spec == "ink_8um_v8in" or str(init_spec).startswith("v8in:"):
        if not allow_v8in:
            raise TrainingGuardError(
                f"checkpoint {init_spec!r} is a ResNet3D-50 v8-in model (pass --arch resnet3d50_v8in or --pareto-eval-only)"
            )
        if init_spec == "ink_8um_v8in":
            ckpt_path, expected_sha = _resolve_extra_checkpoint(
                "ink_8um_v8in", data_root=data_root, download_dir=download_dir, allow_download=allow_download
            )
        else:
            ckpt_path = Path(str(init_spec)[len("v8in:") :]).resolve()
            validate_checkpoint_firewall(str(ckpt_path))
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"v8in checkpoint not found: {ckpt_path}")
            expected_sha = _sha256_file(ckpt_path)
            validate_checkpoint_firewall(str(ckpt_path), expected_sha256=expected_sha)
        raw_cfg_v8: dict[str, Any] = {"model_type": MODEL_TYPE_V8IN}
        container_v8 = "safetensors"
        step_v8 = None
        if ckpt_path.suffix.lower() != ".safetensors":
            payload_v8 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(payload_v8, dict):
                if isinstance(payload_v8.get("config"), dict):
                    raw_cfg_v8 = copy.deepcopy(payload_v8["config"])
                    cfg_meta_texts = [
                        str(raw_cfg_v8.get(k))
                        for k in ("description", "init_checkpoint", "hf_repo", "source_repo", "out_dir")
                        if raw_cfg_v8.get(k)
                    ]
                    validate_checkpoint_firewall(str(ckpt_path), extra_texts=cfg_meta_texts, expected_sha256=expected_sha)
                container_v8 = "ema_model" if isinstance(payload_v8.get("ema_model"), dict) else "model"
                step_v8 = payload_v8.get("step")
        model = load_v8in_checkpoint(ckpt_path, device=device, trainable=trainable_v8in, expected_sha256=expected_sha)
        img_norm_v8 = raw_cfg_v8.get("image_normalization") if isinstance(raw_cfg_v8, dict) else None
        return {
            "model": model,
            "family": "v8in",
            "container": container_v8,
            "patch": int(model.tile_size),
            "depth": int(model.in_depth),
            "stride": 21,
            "sha256": expected_sha,
            "aliases_ignored": 0,
            "arch": {"family": MODEL_TYPE_V8IN, "in_depth": int(model.in_depth), "tile_size": int(model.tile_size)},
            "checkpoint_path": str(ckpt_path),
            "raw_config": raw_cfg_v8,
            "step": step_v8,
            "v8in_scroll_norm": bool(img_norm_v8.get("v8in_scroll_norm", False)) if isinstance(img_norm_v8, dict) else False,
            "v8in_scroll_norm_sd_floor": float(img_norm_v8.get("v8in_scroll_norm_sd_floor", 0.12)) if isinstance(img_norm_v8, dict) else 0.12,
            "canonical_z_center": bool(img_norm_v8.get("canonical_z_center", False)) if isinstance(img_norm_v8, dict) else False,
            "canonical_z_target_offset": int(img_norm_v8.get("canonical_z_target_offset", -2)) if isinstance(img_norm_v8, dict) else -2,
        }

    if init_spec in vr.CHECKPOINT_SPECS:
        ckpt_path, expected_sha = vr.resolve_checkpoint(
            init_spec, data_root=data_root, download_dir=download_dir, allow_download=allow_download
        )
    elif init_spec in EXTRA_CHECKPOINT_SPECS:
        ckpt_path, expected_sha = _resolve_extra_checkpoint(
            init_spec, data_root=data_root, download_dir=download_dir, allow_download=allow_download
        )
    else:
        ckpt_path = Path(init_spec).resolve()
        validate_checkpoint_firewall(str(ckpt_path))
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"init checkpoint not found: {ckpt_path}")
        expected_sha = None

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw_cfg = copy.deepcopy(payload.get("config", {}))
    # Scan loaded checkpoint config metadata against holdout checkpoint firewall (PHerc0841 / PHerc1447 / blocked slugs)
    if isinstance(raw_cfg, dict):
        cfg_meta_texts = [
            str(raw_cfg.get(k))
            for k in ("description", "init_checkpoint", "hf_repo", "source_repo", "out_dir")
            if raw_cfg.get(k)
        ]
        validate_checkpoint_firewall(str(ckpt_path), extra_texts=cfg_meta_texts)

    if isinstance(raw_cfg, dict) and raw_cfg.get("model_type") == MODEL_TYPE_V8IN:
        if not allow_v8in:
            raise TrainingGuardError(
                f"checkpoint {ckpt_path} is {MODEL_TYPE_V8IN}; pass --arch {MODEL_TYPE_V8IN} or --pareto-eval-only"
            )
        digest = _sha256_file(ckpt_path)
        if expected_sha is not None and digest != expected_sha.lower():
            raise TrainingGuardError(f"SHA-256 mismatch for {ckpt_path}: got {digest}, expected {expected_sha}")
        validate_checkpoint_firewall(str(ckpt_path), expected_sha256=digest)
        model = load_v8in_checkpoint(ckpt_path, device=device, trainable=trainable_v8in, expected_sha256=digest)
        container_v8 = "ema_model" if isinstance(payload.get("ema_model"), dict) else "model"
        img_norm_v8 = raw_cfg.get("image_normalization") if isinstance(raw_cfg, dict) else None
        return {
            "model": model,
            "family": "v8in",
            "container": container_v8,
            "patch": int(model.tile_size),
            "depth": int(model.in_depth),
            "stride": 21,
            "sha256": digest,
            "aliases_ignored": 0,
            "arch": {"family": MODEL_TYPE_V8IN, "in_depth": int(model.in_depth), "tile_size": int(model.tile_size)},
            "checkpoint_path": str(ckpt_path),
            "raw_config": raw_cfg,
            "step": payload.get("step"),
            "v8in_scroll_norm": bool(img_norm_v8.get("v8in_scroll_norm", False)) if isinstance(img_norm_v8, dict) else False,
            "v8in_scroll_norm_sd_floor": float(img_norm_v8.get("v8in_scroll_norm_sd_floor", 0.12)) if isinstance(img_norm_v8, dict) else 0.12,
            "canonical_z_center": bool(img_norm_v8.get("canonical_z_center", False)) if isinstance(img_norm_v8, dict) else False,
            "canonical_z_target_offset": int(img_norm_v8.get("canonical_z_target_offset", -2)) if isinstance(img_norm_v8, dict) else -2,
        }

    if isinstance(raw_cfg, dict) and raw_cfg.get("model_type") in m3.FULL3D_MODEL_TYPES:
        digest = _sha256_file(ckpt_path)
        if expected_sha is not None and digest != expected_sha.lower():
            raise TrainingGuardError(f"SHA-256 mismatch for {ckpt_path}: got {digest}, expected {expected_sha}")
        validate_checkpoint_firewall(str(ckpt_path), expected_sha256=digest)
        loaded = m3.load_full3d_model(
            ckpt_path,
            expected_sha256=digest,
            device=device,
            backbone_cache_dir=download_dir,
            allow_backbone_download=allow_download,
        )
        loaded["checkpoint_path"] = str(ckpt_path)
        loaded["raw_config"] = raw_cfg
        loaded["step"] = payload.get("step")
        img_norm_f3d = raw_cfg.get("image_normalization") if isinstance(raw_cfg, dict) else None
        loaded["canonical_z_center"] = bool(img_norm_f3d.get("canonical_z_center", False)) if isinstance(img_norm_f3d, dict) else False
        loaded["canonical_z_target_offset"] = int(img_norm_f3d.get("canonical_z_target_offset", -2)) if isinstance(img_norm_f3d, dict) else -2
        return loaded

    loaded = vr.load_flat_model(ckpt_path, expected_sha, device=device)
    validate_checkpoint_firewall(str(ckpt_path), expected_sha256=loaded["sha256"])
    loaded["family"] = "unet"
    loaded["checkpoint_path"] = str(ckpt_path)
    loaded["raw_config"] = raw_cfg
    loaded["step"] = payload.get("step")
    img_norm_u = raw_cfg.get("image_normalization") if isinstance(raw_cfg, dict) else None
    loaded["canonical_z_center"] = bool(img_norm_u.get("canonical_z_center", False)) if isinstance(img_norm_u, dict) else False
    loaded["canonical_z_target_offset"] = int(img_norm_u.get("canonical_z_target_offset", -2)) if isinstance(img_norm_u, dict) else -2
    return loaded


def collect_parameter_audit(model) -> dict[str, Any]:
    """Collect exact trainable/frozen parameter counts, names, and module-group breakdown."""
    trainable_names: list[str] = []
    frozen_names: list[str] = []
    trainable_params = 0
    frozen_params = 0
    group_counts: dict[str, dict[str, int]] = {}
    for name, p in model.named_parameters():
        n = int(p.numel())
        prefix = ".".join(name.split(".")[:2]) if "." in name else name
        grp = group_counts.setdefault(prefix, {"trainable": 0, "frozen": 0})
        if p.requires_grad:
            trainable_names.append(name)
            trainable_params += n
            grp["trainable"] += n
        else:
            frozen_names.append(name)
            frozen_params += n
            grp["frozen"] += n
    return {
        "total_param_count": trainable_params + frozen_params,
        "trainable_param_count": trainable_params,
        "frozen_param_count": frozen_params,
        "trainable_tensor_count": len(trainable_names),
        "frozen_tensor_count": len(frozen_names),
        "trainable_param_groups": group_counts,
        "trainable_param_names": trainable_names,
        "frozen_param_names": frozen_names,
    }


def compute_weight_update_proof(model, initial_cpu_state: dict[str, Any]) -> dict[str, Any]:
    """Verify mathematically which trainable parameters changed after optimizer steps."""
    updated = 0
    unchanged: list[str] = []
    total_sq = 0.0
    per_group_sq: dict[str, float] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad or name not in initial_cpu_state:
            continue
        diff = p.detach().float().cpu() - initial_cpu_state[name]
        sq = float(diff.pow(2).sum().item())
        total_sq += sq
        prefix = ".".join(name.split(".")[:2]) if "." in name else name
        per_group_sq[prefix] = per_group_sq.get(prefix, 0.0) + sq
        if sq > 0.0:
            updated += 1
        else:
            unchanged.append(name)
    total_trainable = updated + len(unchanged)
    return {
        "updated_trainable_tensors": updated,
        "total_trainable_tensors": total_trainable,
        "unchanged_trainable_tensors": unchanged,
        "all_trainable_updated": len(unchanged) == 0 and total_trainable > 0,
        "total_param_delta_l2": round(math.sqrt(total_sq), 8),
        "per_module_delta_l2": {k: round(math.sqrt(v), 8) for k, v in sorted(per_group_sq.items())},
    }


def export_villa_compatible_checkpoint(
    model,
    export_path: Path,
    *,
    step: int,
    base_config: dict[str, Any],
    training_meta: dict[str, Any],
    ema_state: dict[str, Any] | None = None,
    verify_reload: bool = True,
    canonical_z_center: bool = False,
    canonical_z_target_offset: int = -2,
) -> dict[str, Any]:
    """Export a ``villa_reader.load_flat_model`` drop-in checkpoint and self-verify reload."""
    import torch

    export_path = Path(export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    model_state = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}

    # Build strictly weights_only=True-safe minimal config matching villa_reader contract.
    # Strip stale upstream fields (e.g. reader_v3's 60 KB upstream datasets/optimizer/loss config)
    # so exported checkpoints carry only accurate inference specs and vesuvius_lab_training provenance.
    cfg: dict[str, Any] = {
        "model_type": "vesuvius_unet_3d_stem_2d",
        "crop_size": [17, 384, 384],
        "image_normalization": {
            "mode": "robust_mad",
            "percentile_lower": 1.0,
            "percentile_upper": 99.0,
            "canonical_z_center": bool(canonical_z_center),
            "canonical_z_target_offset": int(canonical_z_target_offset),
        },
        "mixed_precision": str((base_config or {}).get("mixed_precision", "fp16")),
    }
    if isinstance(base_config, dict):
        if isinstance(base_config.get("model_config"), dict):
            cfg["model_config"] = copy.deepcopy(base_config["model_config"])
        if isinstance(base_config.get("description"), str):
            cfg["init_checkpoint_description"] = base_config["description"]
    # Ensure pure-JSON primitives only, then attach training provenance
    cfg = json.loads(json.dumps(cfg, default=str))
    cfg["vesuvius_lab_training"] = json.loads(json.dumps(training_meta, default=str))

    payload: dict[str, Any] = {
        "model": model_state,
        "config": cfg,
        "step": int(step),
    }
    if ema_state is not None:
        payload["ema_model"] = {k: v.detach().float().cpu() for k, v in ema_state.items()}

    tmp = export_path.with_suffix(".pth.tmp")
    torch.save(payload, tmp)
    tmp.replace(export_path)
    digest = _sha256_file(export_path)

    reload_info: dict[str, Any] = {"verified": False}
    if verify_reload:
        reloaded = vr.load_flat_model(export_path, expected_sha256=digest, device="cpu")
        reload_info = {
            "verified": True,
            "container": reloaded["container"],
            "patch": reloaded["patch"],
            "depth": reloaded["depth"],
            "aliases_ignored": reloaded["aliases_ignored"],
            "arch": reloaded["arch"],
        }
    return {
        "path": str(export_path),
        "sha256": digest,
        "size_bytes": export_path.stat().st_size,
        "villa_reader_reload": reload_info,
    }


# ------------------------------------------------------------------------------------------
# Post-train cross-scroll evaluation (PHerc0846B + dev val + held-out Wave-1 hard negatives)
# ------------------------------------------------------------------------------------------


def resolve_v8in_batch_size(
    eval_batch_size: int,
    v8in_batch_size: int | None = None,
    *,
    use_cuda: bool,
    total_vram_gb: float | None = None,
) -> int:
    """Resolve safe ResNet3D-50 ``ink_8um_v8in`` tile batch size across T4/L4/A100/H100/CPU.

    ``ink_8um_v8in`` upsamples ``24x64x64 -> 96x256x256`` in 3D, using ~22.07 GiB at ``bs=32``
    (overflowing L4 22.03 GiB VRAM by ~40 MB) vs ~11 GiB at ``bs=16``. Explicit ``--v8in-batch-size``
    is always honored verbatim; otherwise auto-caps cleanly by GPU VRAM while running full speed on A100/H100.
    """
    if v8in_batch_size is not None:
        val = int(v8in_batch_size)
        if val < 1:
            raise TrainingGuardError(f"--v8in-batch-size must be >= 1 (got {v8in_batch_size!r})")
        return val
    base = max(1, int(eval_batch_size))
    if not use_cuda:
        return min(base, 4)
    vram = total_vram_gb
    if vram is None:
        try:
            import torch

            if torch.cuda.is_available():
                vram = float(torch.cuda.get_device_properties(0).total_memory) / float(1024**3)
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
            vram = None
    if vram is None:
        return min(base, 16)
    if vram < 18.0:  # Tesla T4 (15-16 GiB)
        return min(base, 8)
    if vram < 32.0:  # NVIDIA L4 (22-24 GiB)
        return min(base, 16)
    return base  # A100 (40/80 GiB) / H100 (80 GiB)


def _wrap_detector_with_preprocessing(
    base_det: sb.Detector,
    *,
    model: Any,
    v8in_scroll_norm: bool = False,
    canonical_z_center: bool = False,
    canonical_z_target_offset: int = -2,
) -> sb.Detector:
    """Wrap a ``stress_bench.Detector`` with label-free canonical Z centering and/or ``v8in`` scroll-norm."""
    if not v8in_scroll_norm and not canonical_z_center:
        return base_det

    def _predict_wrapped(stack, valid, *, reverse=False, eval_hw=None, tta=1):
        val_b = np.asarray(valid, dtype=bool)
        st_in = stack
        val_in = val_b
        ev_in = eval_hw
        crop_box: tuple[int, int, int, int] | None = None

        z_off = (
            compute_canonical_z_peak_offset(
                st_in, val_in, target_offset=int(canonical_z_target_offset), max_applied_shift=2
            )
            if canonical_z_center
            else 0
        )
        if z_off != 0:
            h, w = int(st_in.shape[1]), int(st_in.shape[2])
            if ev_in is not None:
                ev_b = np.asarray(ev_in, dtype=bool)
                ys, xs = np.nonzero(ev_b)
                if ys.size == 0:
                    return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=bool)
                pad = int(base_det.context_px)
                r0, r1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
                c0, c1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
                st_sub = st_in[:, r0:r1, c0:c1]
                val_sub = val_in[r0:r1, c0:c1]
                ev_sub = ev_b[r0:r1, c0:c1]
                crop_box = (r0, r1, c0, c1)
                st_work = shift_stack_z_canonical(st_sub, z_off)
                val_work = val_sub
                ev_work = ev_sub
            else:
                st_work = shift_stack_z_canonical(st_in, z_off)
                val_work = val_in
                ev_work = None
        else:
            st_work = st_in
            val_work = val_in
            ev_work = ev_in

        if v8in_scroll_norm:
            ref_mu, ref_sd = compute_v8in_scroll_norm_stats(
                st_in, val_in, clip_max=int(getattr(model, "clip_max", 200)), in_depth=int(getattr(model, "in_depth", 24))
            )
            ctx = v8in_scroll_norm_context(model, ref_mu, ref_sd)
        else:
            ctx = nullcontext()

        with ctx:
            prob_sub, cov_sub = base_det.predict(st_work, val_work, reverse=reverse, eval_hw=ev_work, tta=tta)

        if crop_box is None:
            return prob_sub, cov_sub
        r0, r1, c0, c1 = crop_box
        h, w = int(st_in.shape[1]), int(st_in.shape[2])
        prob_full = np.zeros((h, w), dtype=np.float32)
        cov_full = np.zeros((h, w), dtype=bool)
        prob_full[r0:r1, c0:c1] = prob_sub
        cov_full[r0:r1, c0:c1] = cov_sub
        return prob_full, cov_full

    return sb.Detector(
        base_det.name,
        base_det.kind,
        base_det.context_px,
        _predict_wrapped,
        base_det.layer_span,
    )


def _make_detector_from_reader(
    name: str,
    reader: dict[str, Any],
    *,
    device: str,
    batch_size: int = 4,
    v8in_batch_size: int | None = None,
    branch: str = "fused",
) -> sb.Detector:
    import torch

    canon_z = bool(reader.get("canonical_z_center", False))
    canon_z_target = int(reader.get("canonical_z_target_offset", -2))

    if reader.get("family") == "v8in":
        use_cuda = str(device).startswith("cuda")
        model = reader["model"]
        tile = int(reader.get("patch", getattr(model, "tile_size", 64)))
        stride = int(reader.get("stride", 21))
        v8_bs = resolve_v8in_batch_size(batch_size, v8in_batch_size, use_cuda=use_cuda)
        use_sn = bool(reader.get("v8in_scroll_norm", getattr(model, "_v8in_scroll_norm_enabled", False)))
        if use_sn and not bool(getattr(model, "_v8in_scroll_norm_enabled", False)):
            set_v8in_scroll_norm(
                model,
                True,
                sd_floor=float(reader.get("v8in_scroll_norm_sd_floor", 0.12)),
            )
        base_det = sb.v8in_detector(name, model, stride=stride, batch_size=v8_bs, context_px=tile)
        return _wrap_detector_with_preprocessing(
            base_det,
            model=model,
            v8in_scroll_norm=use_sn,
            canonical_z_center=canon_z,
            canonical_z_target_offset=canon_z_target,
        )

    model = reader["model"]
    patch_size = int(reader["patch"])
    depth = int(reader["depth"])
    is_coupled_h1 = reader.get("family") == m3.MODEL_TYPE_COUPLED_H1
    use_cuda = str(device).startswith("cuda")
    use_bf16 = bool(
        use_cuda
        and reader.get("family") in m3.FULL3D_MODEL_TYPES
        and detect_native_bf16_support(use_cuda)
    )
    infer_dtype = torch.bfloat16 if use_bf16 else torch.float16

    def predict_batch(batch_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(batch_np).to(device, non_blocking=use_cuda)
        amp = torch.autocast("cuda", dtype=infer_dtype) if use_cuda else nullcontext()
        with torch.inference_mode(), amp:
            logits = (model(x, branch=branch) if is_coupled_h1 else model(x)).float()
            probs = torch.sigmoid(logits)[:, 0]
        return probs.cpu().numpy()

    base_det = sb.unet_detector(
        name,
        lambda _tta: predict_batch,
        patch_size=patch_size,
        stride=max(1, patch_size // 2),
        batch_size=batch_size,
        context_px=patch_size,
        input_depth=depth,
        workers=2,
    )
    return _wrap_detector_with_preprocessing(
        base_det,
        model=model,
        v8in_scroll_norm=False,
        canonical_z_center=canon_z,
        canonical_z_target_offset=canon_z_target,
    )


def evaluate_reader_on_suite(
    name: str,
    reader: dict[str, Any],
    *,
    device: str,
    val_labeled: Sequence[LabeledVolume],
    val_hardneg: Sequence[HardNegWindow],
    pherc0846b_stack_path: Path | None = None,
    pherc0846b_claim_boxes_path: Path | None = None,
    batch_size: int = 4,
    v8in_batch_size: int | None = None,
    hn_maps_out: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run raw un-censored evaluation of one ``villa_reader`` model on dev val, hard-neg val, and PHerc0846B."""
    det = _make_detector_from_reader(
        name, reader, device=device, batch_size=batch_size, v8in_batch_size=v8in_batch_size
    )
    report: dict[str, Any] = {"model": name, "labeled_val": {}, "hard_neg_val": {}, "pherc0846b_anchor": None}

    # 1. Held-out open labeled dev validation segments
    aucs = []
    for vol in val_labeled:
        validate_source_guards(scroll=vol.scroll, role="positive_val")
        wanted = sb.grow(vol.supervision, 8)
        fwd, cov_f = det.predict(vol.stack, vol.valid, reverse=False, eval_hw=wanted, tta=1)
        rev, cov_r = det.predict(vol.stack, vol.valid, reverse=True, eval_hw=wanted, tta=1)
        scored = vol.supervision & cov_f & cov_r
        if not scored.any():
            report["labeled_val"][vol.seg_id] = {"evaluable": False, "scored_px": 0}
            continue
        f_v = fwd[scored]
        r_v = rev[scored]
        y = vol.ink[scored]
        auc_f = metrics.roc_auc(f_v, y) if (y.any() and not y.all()) else None
        auc_r = metrics.roc_auc(r_v, y) if (y.any() and not y.all()) else None
        if auc_f is not None:
            aucs.append(float(auc_f))
        recall50 = float((f_v[y] >= 0.50).mean()) if y.any() else None
        fpr50 = float((f_v[~y] >= 0.50).mean()) if (~y).any() else None
        bacc50 = (0.5 * (recall50 + (1.0 - fpr50))) if (recall50 is not None and fpr50 is not None) else None
        bg80 = metrics.background_at_recall(f_v, y, 0.80)[0] if (y.any() and not y.all()) else None
        rec_at_05 = sb.recall_at_blank_rate(f_v[y], f_v[~y], 0.05) if (y.any() and not y.all()) else None
        pos_f = float((f_v >= 0.50).mean())
        pos_r = float((r_v >= 0.50).mean())
        report["labeled_val"][vol.seg_id] = {
            "scroll": vol.scroll,
            "pixel_size_um": vol.pixel_size_um,
            "scored_px": int(scored.sum()),
            "ink_px": int(y.sum()),
            "blank_px": int((~y).sum()),
            "roc_auc": round(float(auc_f), 6) if auc_f is not None else None,
            "reverse_depth_auc": round(float(auc_r), 6) if auc_r is not None else None,
            "bacc@0.50": round(float(bacc50), 6) if bacc50 is not None else None,
            "recall@0.50": round(float(recall50), 6) if recall50 is not None else None,
            "blank_fpr@0.50": round(float(fpr50), 6) if fpr50 is not None else None,
            "bg_at_80_oracle": round(float(bg80), 6) if bg80 is not None else None,
            "recall_at_0.05_blank_rate": round(float(rec_at_05), 6) if rec_at_05 is not None else None,
            "positive_rate@0.50_fwd": round(pos_f, 6),
            "positive_rate@0.50_rev": round(pos_r, 6),
            "fwd_rev_ratio@0.50": round(pos_f / pos_r, 4) if pos_r > 0 else ("inf" if pos_f > 0 else None),
        }
    report["labeled_val_macro_auc"] = round(float(np.mean(aucs)), 6) if aucs else None

    # 2. Held-out hard-negative windows (disjoint meshes, with Wave-1 & Wave-4+6 subsets)
    hn_rows: dict[str, Any] = {}
    hn_rates_50 = []
    hn_g2_passes = 0
    w1_rates_50: list[float] = []
    w1_g2_passes = 0
    w46_rates_50: list[float] = []
    w46_g2_passes = 0
    for win in val_hardneg:
        win_stack = win.stack[::-1] if win.polarity == "rev" else win.stack
        row_metrics = sb.evaluate_hard_negative_window(
            win_stack,
            win.valid,
            det,
            row=win.row,
            col=win.col,
            window_px=win.window_px,
            margin_px=win.margin_px,
            scroll=win.scroll,
            return_maps=(hn_maps_out is not None),
        )
        if hn_maps_out is not None and "_maps" in row_metrics:
            hn_maps_out[win.source_id] = {
                **row_metrics.pop("_maps"),
                "scroll": win.scroll,
                "mesh": win.mesh,
                "polarity": win.polarity,
                "blind_pack_id": win.blind_pack_id or "",
            }
        hn_rows[win.source_id] = {
            "scroll": win.scroll,
            "mesh": win.mesh,
            "polarity": win.polarity,
            "blind_pack_id": win.blind_pack_id or None,
            **row_metrics,
        }
        rate = row_metrics.get("positive_rate@0.50")
        passed_g2 = bool(row_metrics.get("gate2_style_pass"))
        if rate is not None:
            hn_rates_50.append(float(rate))
        if passed_g2:
            hn_g2_passes += 1
        if win.blind_pack_id == "fast_triage_20261127":
            if rate is not None:
                w1_rates_50.append(float(rate))
            if passed_g2:
                w1_g2_passes += 1
        elif win.blind_pack_id:
            if rate is not None:
                w46_rates_50.append(float(rate))
            if passed_g2:
                w46_g2_passes += 1
    report["hard_neg_val"] = {
        "windows": hn_rows,
        "count": len(hn_rows),
        "mean_positive_rate@0.50": round(float(np.mean(hn_rates_50)), 6) if hn_rates_50 else None,
        "max_positive_rate@0.50": round(float(np.max(hn_rates_50)), 6) if hn_rates_50 else None,
        "gate2_style_false_passes": hn_g2_passes,
        "wave1_subset": {
            "count": len(w1_rates_50),
            "mean_positive_rate@0.50": round(float(np.mean(w1_rates_50)), 6) if w1_rates_50 else None,
            "max_positive_rate@0.50": round(float(np.max(w1_rates_50)), 6) if w1_rates_50 else None,
            "gate2_style_false_passes": w1_g2_passes,
        },
        "wave46_subset": {
            "count": len(w46_rates_50),
            "mean_positive_rate@0.50": round(float(np.mean(w46_rates_50)), 6) if w46_rates_50 else None,
            "max_positive_rate@0.50": round(float(np.max(w46_rates_50)), 6) if w46_rates_50 else None,
            "gate2_style_false_passes": w46_g2_passes,
        },
    }

    # 3. Unseen PHerc0846B awarded anchor (claim boxes — strictly never trained on!)
    if pherc0846b_stack_path is not None and pherc0846b_stack_path.is_file():
        validate_source_guards(scroll="PHerc0846B", role="unseen_eval_anchor")
        st = np.load(pherc0846b_stack_path, mmap_mode="r")
        valid_path = pherc0846b_stack_path.with_suffix(".valid.npy")
        valid_0846 = (np.load(valid_path) > 0) if valid_path.is_file() else (np.asarray(st.max(axis=0) > 0, dtype=bool))
        if pherc0846b_claim_boxes_path is not None and pherc0846b_claim_boxes_path.is_file():
            region = sb.load_claim_boxes_mask(pherc0846b_claim_boxes_path, st.shape[1:]) & valid_0846
        else:
            region = sb.interior(valid_0846, 384)
        wanted = sb.grow(region, 8)
        ys, xs = np.nonzero(wanted)
        pad = int(det.context_px)
        r0, r1 = max(0, int(ys.min()) - pad), min(st.shape[1], int(ys.max()) + 1 + pad)
        c0, c1 = max(0, int(xs.min()) - pad), min(st.shape[2], int(xs.max()) + 1 + pad)
        crop = np.ascontiguousarray(st[:, r0:r1, c0:c1])
        c_val = valid_0846[r0:r1, c0:c1]
        c_reg = region[r0:r1, c0:c1]
        c_want = wanted[r0:r1, c0:c1]
        fwd, cov_f = det.predict(crop, c_val, reverse=False, eval_hw=c_want, tta=1)
        rev, cov_r = det.predict(crop, c_val, reverse=True, eval_hw=c_want, tta=1)
        scored = c_reg & cov_f & cov_r
        f_v, r_v = fwd[scored], rev[scored]
        f50, r50 = float((f_v >= 0.50).mean()), float((r_v >= 0.50).mean())
        f65, r65 = float((f_v >= 0.65).mean()), float((r_v >= 0.65).mean())
        report["pherc0846b_anchor"] = {
            "claim_box_px": int(scored.sum()),
            "positive_rate@0.50_fwd": round(f50, 6),
            "positive_rate@0.50_rev": round(r50, 6),
            "fwd_rev_ratio@0.50": round(f50 / r50, 4) if r50 > 0 else ("inf" if f50 > 0 else None),
            "positive_rate@0.65_fwd": round(f65, 6),
            "positive_rate@0.65_rev": round(r65, 6),
            "fwd_rev_ratio@0.65": round(f65 / r65, 4) if r65 > 0 else ("inf" if f65 > 0 else None),
            "mean_prob_fwd": round(float(f_v.mean()), 6),
            "mean_prob_rev": round(float(r_v.mean()), 6),
        }
    return report


def evaluate_blank_surround_causal_probe(
    name: str,
    reader: dict[str, Any],
    *,
    device: str,
    val_labeled: Sequence[LabeledVolume],
    core_size: int = 128,
    feather_px: int = 16,
    max_crops_per_vol: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the H1 causal protected-core blank-surround probe + identity-paste seam control on held-out val targets.

    Works on BOTH ``coupled_h1`` and baseline ``local3d_2d_unet`` models for apples-to-apples comparison.
    Normalization (``normalize_robust``) runs BEFORE surround replacement and ``torch.equal`` asserts
    bit-identity of the central ``core_size x core_size`` slab entering all 3 conditions.
    """
    import torch

    if reader.get("family") == "v8in":
        return {"model": name, "supported": False, "reason": "v8in uses 64px tiles (no 384->128 surround)"}

    model = reader["model"]
    patch_size = int(reader["patch"])
    depth = int(reader["depth"])
    eff_core = min(int(core_size), patch_size)
    canon_z = bool(reader.get("canonical_z_center", False))
    canon_z_target = int(reader.get("canonical_z_target_offset", -2))
    is_coupled = reader.get("family") == m3.MODEL_TYPE_COUPLED_H1
    use_cuda = str(device).startswith("cuda")
    use_bf16 = bool(
        use_cuda and reader.get("family") in m3.FULL3D_MODEL_TYPES and detect_native_bf16_support(use_cuda)
    )
    infer_dtype = torch.bfloat16 if use_bf16 else torch.float16

    rng = np.random.default_rng(int(seed) + 9137)
    per_vol: dict[str, Any] = {}
    all_tp_orig_p: list[np.ndarray] = []
    all_tp_blank_p: list[np.ndarray] = []
    all_id_diffs: list[float] = []

    def _prep_slab(stack_zyx: np.ndarray, valid_hw: np.ndarray, center_rc: tuple[int, int], z_off: int) -> np.ndarray:
        slab, _ = _extract_centered_crop(stack_zyx, [valid_hw], center_rc, patch_size)
        z_tot = int(slab.shape[0])
        c0 = max(0, min(z_tot - depth, (z_tot - depth) // 2 + int(z_off)))
        sub = slab[c0 : c0 + depth]
        norm = vr.normalize_robust(sub).astype(np.float32, copy=False)
        return norm[None, ...]  # [1, D, H, W]

    model.eval()
    for vol in val_labeled:
        if vol.ink_coords.shape[0] == 0:
            continue
        h_v, w_v = vol.ink.shape
        half = patch_size // 2
        z_off = (
            compute_canonical_z_peak_offset(vol.stack, vol.valid, target_offset=canon_z_target, max_applied_shift=2)
            if canon_z
            else 0
        )
        # Prefer interior positive ink coords so the full patch sits inside the volume
        ic = vol.ink_coords
        inside = (ic[:, 0] >= half) & (ic[:, 0] < h_v - half) & (ic[:, 1] >= half) & (ic[:, 1] < w_v - half)
        pool = ic[inside] if inside.any() else ic
        n_pick = min(int(max_crops_per_vol), int(pool.shape[0]))
        if n_pick <= 0:
            continue
        idx = np.linspace(0, pool.shape[0] - 1, num=n_pick, dtype=int)
        chosen_pos = pool[idx]

        # Build matched same-volume verified-blank donors (lowest ink count across candidate blank coords)
        x_orig_list, x_donor_list, y_core_list, m_core_list = [], [], [], []
        for pt in chosen_pos:
            cr, cc = int(pt[0]), int(pt[1])
            slab_x = _prep_slab(vol.stack, vol.valid, (cr, cc), z_off)
            _, [ink_c, sup_c] = _extract_centered_crop(vol.stack, [vol.ink, vol.supervision], (cr, cc), patch_size)
            # Pick blank donor from same volume
            best_rc = (h_v // 2, w_v // 2)
            best_ink = float("inf")
            b_pool = vol.blank_coords
            for _ in range(min(8, max(1, int(b_pool.shape[0])))):
                if b_pool.shape[0] > 0:
                    bp = b_pool[int(rng.integers(0, b_pool.shape[0]))]
                    br, bc = int(bp[0]), int(bp[1])
                else:
                    br, bc = h_v // 2, w_v // 2
                r0, r1 = max(0, br - half), min(h_v, br + half)
                c0, c1 = max(0, bc - half), min(w_v, bc + half)
                icnt = int(vol.ink[r0:r1, c0:c1].sum())
                if icnt < best_ink:
                    best_ink = icnt
                    best_rc = (br, bc)
                    if icnt == 0:
                        break
            donor_x = _prep_slab(vol.stack, vol.valid, best_rc, z_off)
            x_orig_list.append(slab_x)
            x_donor_list.append(donor_x)
            r0 = (patch_size - eff_core) // 2
            c0 = (patch_size - eff_core) // 2
            y_core_list.append(ink_c[r0 : r0 + eff_core, c0 : c0 + eff_core])
            m_core_list.append(sup_c[r0 : r0 + eff_core, c0 : c0 + eff_core])

        x_orig_t = torch.from_numpy(np.stack(x_orig_list, axis=0)).to(device)
        x_donor_t = torch.from_numpy(np.stack(x_donor_list, axis=0)).to(device)
        x_id_t = build_protected_core_alt_context(x_orig_t, x_orig_t, core_size=eff_core, feather_px=feather_px)
        x_blank_t = build_protected_core_alt_context(x_orig_t, x_donor_t, core_size=eff_core, feather_px=feather_px)

        amp = torch.autocast("cuda", dtype=infer_dtype) if use_cuda else nullcontext()
        with torch.inference_mode(), amp:
            if is_coupled:
                p_orig = torch.sigmoid(model(x_orig_t, center_only=True).float())[:, 0].cpu().numpy()
                p_id = torch.sigmoid(model(x_id_t, center_only=True).float())[:, 0].cpu().numpy()
                p_blank = torch.sigmoid(model(x_blank_t, center_only=True).float())[:, 0].cpu().numpy()
            else:
                p_orig = torch.sigmoid(m3.coupled_h1_center_crop(model(x_orig_t).float(), eff_core))[:, 0].cpu().numpy()
                p_id = torch.sigmoid(m3.coupled_h1_center_crop(model(x_id_t).float(), eff_core))[:, 0].cpu().numpy()
                p_blank = torch.sigmoid(m3.coupled_h1_center_crop(model(x_blank_t).float(), eff_core))[:, 0].cpu().numpy()

        y_arr = np.stack(y_core_list, axis=0).astype(bool)
        m_arr = np.stack(m_core_list, axis=0).astype(bool)
        pos_mask = y_arr & m_arr
        tp_orig = pos_mask & (p_orig >= 0.50)
        id_max_diff = float(np.max(np.abs(p_orig - p_id)))
        all_id_diffs.append(id_max_diff)
        if tp_orig.any():
            po = p_orig[tp_orig]
            pb = p_blank[tp_orig]
            all_tp_orig_p.append(po)
            all_tp_blank_p.append(pb)
            ret = float((pb >= 0.50).mean())
            med_abs = float(np.median(np.abs(pb - po)))
            mean_delta = float(np.mean(pb - po))
        else:
            ret = med_abs = mean_delta = None
        per_vol[vol.seg_id] = {
            "crops": int(n_pick),
            "tp_orig_px": int(tp_orig.sum()),
            "tp_retention_frac": round(ret, 6) if ret is not None else None,
            "median_tp_prob_abs_shift": round(med_abs, 6) if med_abs is not None else None,
            "mean_tp_prob_delta": round(mean_delta, 6) if mean_delta is not None else None,
            "identity_control_max_abs_diff": round(id_max_diff, 8),
        }

    if all_tp_orig_p:
        po_all = np.concatenate(all_tp_orig_p)
        pb_all = np.concatenate(all_tp_blank_p)
        pooled_ret = round(float((pb_all >= 0.50).mean()), 6)
        pooled_med_abs = round(float(np.median(np.abs(pb_all - po_all))), 6)
        pooled_mean_delta = round(float(np.mean(pb_all - po_all)), 6)
        total_tp = int(po_all.size)
    else:
        pooled_ret = pooled_med_abs = pooled_mean_delta = None
        total_tp = 0

    return {
        "model": name,
        "supported": True,
        "core_size": eff_core,
        "feather_px": int(feather_px),
        "total_tp_orig_px": total_tp,
        "pooled_tp_retention_frac": pooled_ret,
        "pooled_median_tp_prob_abs_shift": pooled_med_abs,
        "pooled_mean_tp_prob_delta": pooled_mean_delta,
        "identity_control_max_abs_diff": round(max(all_id_diffs), 8) if all_id_diffs else None,
        "passes_h1_causal_gate": bool(
            pooled_ret is not None
            and pooled_med_abs is not None
            and pooled_ret >= 0.95
            and pooled_med_abs <= 0.05
            and (max(all_id_diffs) < 1e-4 if all_id_diffs else True)
        ),
        "per_volume": per_vol,
    }


def evaluate_coupled_h1_branch_diagnostics(
    reader: dict[str, Any],
    *,
    device: str,
    val_labeled: Sequence[LabeledVolume],
    val_hardneg: Sequence[HardNegWindow],
    batch_size: int = 8,
) -> dict[str, Any]:
    """Audit standalone ``local`` (a-only), ``context`` (b-only), and error correlation ``rho(a, b)`` on ``coupled_h1``."""
    if reader.get("family") != m3.MODEL_TYPE_COUPLED_H1:
        return {}

    det_loc = _make_detector_from_reader("local_only", reader, device=device, batch_size=batch_size, branch="local")
    det_ctx = _make_detector_from_reader("context_only", reader, device=device, batch_size=batch_size, branch="context")

    loc_aucs: list[float] = []
    ctx_aucs: list[float] = []
    err_loc_all: list[np.ndarray] = []
    err_ctx_all: list[np.ndarray] = []
    per_vol: dict[str, Any] = {}

    for vol in val_labeled:
        wanted = sb.grow(vol.supervision, 8)
        p_loc, cov_l = det_loc.predict(vol.stack, vol.valid, reverse=False, eval_hw=wanted, tta=1)
        p_ctx, cov_c = det_ctx.predict(vol.stack, vol.valid, reverse=False, eval_hw=wanted, tta=1)
        scored = vol.supervision & cov_l & cov_c
        if not scored.any():
            continue
        y = vol.ink[scored]
        pl = p_loc[scored]
        pc = p_ctx[scored]
        auc_l = metrics.roc_auc(pl, y) if (y.any() and not y.all()) else None
        auc_c = metrics.roc_auc(pc, y) if (y.any() and not y.all()) else None
        if auc_l is not None:
            loc_aucs.append(float(auc_l))
        if auc_c is not None:
            ctx_aucs.append(float(auc_c))
        el = pl - y.astype(np.float32)
        ec = pc - y.astype(np.float32)
        err_loc_all.append(el)
        err_ctx_all.append(ec)
        rho_v = (
            float(np.corrcoef(el, ec)[0, 1])
            if (el.size > 2 and float(np.std(el)) > 1e-8 and float(np.std(ec)) > 1e-8)
            else None
        )
        per_vol[vol.seg_id] = {
            "local_roc_auc": round(float(auc_l), 6) if auc_l is not None else None,
            "context_roc_auc": round(float(auc_c), 6) if auc_c is not None else None,
            "local_prob_std": round(float(np.std(pl)), 6),
            "context_prob_std": round(float(np.std(pc)), 6),
            "error_corr_rho": round(rho_v, 6) if rho_v is not None else None,
        }

    pooled_rho = None
    if err_loc_all:
        el_cat = np.concatenate(err_loc_all)
        ec_cat = np.concatenate(err_ctx_all)
        if el_cat.size > 2 and float(np.std(el_cat)) > 1e-8 and float(np.std(ec_cat)) > 1e-8:
            pooled_rho = round(float(np.corrcoef(el_cat, ec_cat)[0, 1]), 6)

    # Also score standalone local & context on val_hardneg to detect trivial constant-gate collapse
    hn_loc_fp = 0
    hn_ctx_fp = 0
    hn_loc_rates: list[float] = []
    hn_ctx_rates: list[float] = []
    hn_per_win: dict[str, Any] = {}
    for win in val_hardneg:
        w_st = win.stack[::-1] if win.polarity == "rev" else win.stack
        rl = sb.evaluate_hard_negative_window(
            w_st, win.valid, det_loc, row=win.row, col=win.col, window_px=win.window_px, margin_px=win.margin_px, scroll=win.scroll
        )
        rc = sb.evaluate_hard_negative_window(
            w_st, win.valid, det_ctx, row=win.row, col=win.col, window_px=win.window_px, margin_px=win.margin_px, scroll=win.scroll
        )
        lr50 = rl.get("positive_rate@0.50")
        cr50 = rc.get("positive_rate@0.50")
        if lr50 is not None:
            hn_loc_rates.append(float(lr50))
        if cr50 is not None:
            hn_ctx_rates.append(float(cr50))
        if rl.get("gate2_style_pass"):
            hn_loc_fp += 1
        if rc.get("gate2_style_pass"):
            hn_ctx_fp += 1
        hn_per_win[win.source_id] = {
            "local_rate@0.50": lr50,
            "local_g2_fp": bool(rl.get("gate2_style_pass")),
            "context_rate@0.50": cr50,
            "context_g2_fp": bool(rc.get("gate2_style_pass")),
        }

    return {
        "local_macro_auc": round(float(np.mean(loc_aucs)), 6) if loc_aucs else None,
        "context_macro_auc": round(float(np.mean(ctx_aucs)), 6) if ctx_aucs else None,
        "pooled_error_corr_rho": pooled_rho,
        "local_hard_neg_g2_fp": hn_loc_fp,
        "local_hard_neg_mean@0.50": round(float(np.mean(hn_loc_rates)), 6) if hn_loc_rates else None,
        "context_hard_neg_g2_fp": hn_ctx_fp,
        "context_hard_neg_mean@0.50": round(float(np.mean(hn_ctx_rates)), 6) if hn_ctx_rates else None,
        "per_volume": per_vol,
        "per_hard_neg_window": hn_per_win,
    }


# ------------------------------------------------------------------------------------------
# CLI & main training loop
# ------------------------------------------------------------------------------------------


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=False, capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _parse_int_tuple(raw: str, flag_name: str) -> tuple[int, ...]:
    """Parse a comma-separated tuple of positive integers from CLI flags (e.g. ``32,64,128,256,384``)."""
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    if not parts:
        raise TrainingGuardError(f"{flag_name} must specify at least one positive integer, got {raw!r}")
    out: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise TrainingGuardError(f"{flag_name} contains non-integer value {part!r}") from exc
        if val <= 0:
            raise TrainingGuardError(f"{flag_name} values must be > 0, got {val}")
        out.append(val)
    return tuple(out)


def _parse_nonneg_int_tuple(raw: str, flag_name: str) -> tuple[int, ...]:
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    if not parts:
        return ()
    out: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise TrainingGuardError(f"{flag_name} contains non-integer value {part!r}") from exc
        if val < 0:
            raise TrainingGuardError(f"{flag_name} values must be >= 0, got {val}")
        out.append(val)
    return tuple(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--arch",
        choices=(
            "local3d_2d_unet",
            m3.MODEL_TYPE_FULL3D_GN_RESUNET,
            m3.MODEL_TYPE_DINOVOL_FULL3D,
            m3.MODEL_TYPE_COUPLED_H1,
            MODEL_TYPE_V8IN,
        ),
        default="local3d_2d_unet",
        help="detector architecture: 2.5D Local3DStem2DUNet, Full-3D GroupNorm ResUNet, DinoVol-Full3D, Coupled-H1 (Local3D x 2.5D Context), or pretrained ResNet3D-50 v8-in",
    )
    p.add_argument("--h1-core-size", type=int, default=128, help="central supervised & tiled-block core side for --arch coupled_h1 (default: 128)")
    p.add_argument("--h1-local-widths", default="16,24,32", help="3 comma-separated Conv3d widths for --arch coupled_h1 local branch (default: 16,24,32)")
    p.add_argument("--h1-lr-local", type=float, default=3e-4, help="differential learning rate for fresh Local3D branch in --arch coupled_h1 (default: 3e-4)")
    p.add_argument("--h1-aux-branch-weight", type=float, default=0.5, help="auxiliary branch supervision weight on B(a)+B(b) in --arch coupled_h1 (default: 0.5)")
    p.add_argument("--h1-alt-context-weight", type=float, default=1.0, help="blank-surround protected-core supervision weight B(z') in --arch coupled_h1 (default: 1.0)")
    p.add_argument("--h1-consistency-weight", type=float, default=0.2, help="probability consistency weight |sig(z)-sig(z')| in --arch coupled_h1 (default: 0.2)")
    p.add_argument("--h1-feather-px", type=int, default=16, help="outer cosine feather width strictly outside protected core in --arch coupled_h1 (default: 16)")
    p.add_argument("--h1-decouple-branches", action="store_true", help="ablation: train local and context branches with independent BCE (zero fused-logit gradient)")
    p.add_argument("--h1-skip-causal-probe", action="store_true", help="skip post-train causal blank-surround probe & branch diagnostics for --arch coupled_h1")
    p.add_argument("--run-causal-probe", action="store_true", help="in --pareto-eval-only, run causal protected-core blank-surround probe on all supported checkpoints")
    p.add_argument(
        "--init-checkpoint",
        default="argus_v3_ik_clean",
        help="argus_v3_ik_clean | reader_v3 | reader_v4 | ink_8um_v8in | scratch | v8in:/path | /path/to.pth",
    )
    p.add_argument(
        "--freeze-bn-stats",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="freeze internal BatchNorm running stats in .eval() mode during fine-tuning (default: True for resnet3d50_v8in, False otherwise)",
    )
    p.add_argument("--full3d-widths", default="32,64,128,256,384", help="comma-separated channel widths for Full-3D architectures")
    p.add_argument("--full3d-blocks", default="2,2,3,4,3", help="comma-separated ResBlock3D counts per stage for Full-3D architectures")
    p.add_argument(
        "--dinovol-backbone",
        default=m3.DINOVOL_V2_PS8_PARIS4_SPEC,
        help=(
            f"holdout-clean DinoVol v2 backbone preset ({m3.DINOVOL_V2_PS8_PARIS4_SPEC} | "
            f"{m3.DINOVOL_V2_PS8_SUPCON3CLASS_SPEC} | mock) or local .pt path for --arch dinovol_full3d"
        ),
    )
    p.add_argument(
        "--dinovol-freeze",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="freeze base DinoVol 3D ViT weights during training (default: True; LoRA adapters stay trainable if --dinovol-lora-rank > 0)",
    )
    p.add_argument(
        "--dinovol-lora-rank",
        type=int,
        default=0,
        help="LoRA rank on top DinoVol ViT blocks' QKV/proj projections (0=pure frozen ViT, 8 or 16 recommended for Blackwell)",
    )
    p.add_argument("--dinovol-lora-alpha", type=float, default=16.0, help="LoRA scaling alpha (default: 16.0)")
    p.add_argument("--dinovol-lora-blocks", type=int, default=6, help="number of top DinoVol ViT blocks adapted with LoRA (default: 6)")
    p.add_argument("--dinovol-fusion-dim", type=int, default=256, help="3D DinoVol adapter projection channels (default: 256)")
    p.add_argument(
        "--dinovol-fusion-stages",
        default="",
        help="comma-separated CNN encoder stage indices (0-based) to inject DinoVol features (default: top 3 stages)",
    )
    p.add_argument(
        "--dinovol-tap-blocks",
        default="",
        help="comma-separated DinoVol ViT block indices (0-based) to tap for multi-scale fusion (default: 11,17,23)",
    )
    p.add_argument("--grad-checkpointing", action="store_true", help="enable activation checkpointing on Full-3D/DinoVol stages (saves GPU VRAM)")
    p.add_argument("--out-dir", type=Path, required=True, help="output directory (MUST be on D: locally or /content on Colab)")
    p.add_argument("--run-id", default=None)
    p.add_argument("--data-root", type=Path, default=None, help="local D:\\vesuvius_data root (optional on Colab)")
    p.add_argument("--cache-dir", type=Path, default=None, help="training slab/label cache dir (default: <out-dir>/cache)")
    p.add_argument("--train-manifest", type=Path, default=None, help="optional custom JSON list of labeled training/val segments")
    p.add_argument(
        "--pooled-donor-manifest",
        type=Path,
        default=None,
        help="optional JSON manifest of holdout-clean pooled 2.4->9.6 um donor segments (e.g. PHerc1667/Paris4; tagged scan_type='pooled')",
    )
    p.add_argument("--hard-neg-manifest", type=Path, default=None, help="optional custom JSON list of hard-negative windows")
    p.add_argument("--blind-key", type=Path, action="append", default=[], help="fast_blind key.json to mine rejected hard negatives")
    p.add_argument("--blind-verdict", type=Path, action="append", default=[], help="matching scored_verdict.json (paired with --blind-key)")
    p.add_argument("--hard-neg-stacks-dir", type=Path, default=None, help="dir of pre-rendered <mesh>.npy hard-negative stacks")
    p.add_argument("--hard-neg-meshes-dir", type=Path, default=None, help="dir of tifxyz meshes + <scroll>-umbilicus.json")
    p.add_argument("--hard-neg-meshes-tar", type=Path, default=None, help="tar.gz bundle of tifxyz meshes + umbilicus JSONs (for Colab)")
    p.add_argument(
        "--protected-meshes-dir",
        type=Path,
        action="append",
        default=[],
        help="directory(s) containing protected lead tifxyz meshes (e.g. PHerc0826_ct17, PHerc0826_sc26, PHerc0813_ct17) for >=3.0 mm 3D KD-tree HN exclusion",
    )
    p.add_argument(
        "--min-hardneg-distance-mm",
        type=float,
        default=DEFAULT_MIN_HARDNEG_DISTANCE_MM,
        help=f"minimum 3D Euclidean distance in mm from any HN window to same-scroll protected lead meshes (default: {DEFAULT_MIN_HARDNEG_DISTANCE_MM})",
    )
    p.add_argument("--exclude-hardneg-scrolls", default="", help="comma-separated scrolls to exclude from hard-neg training")
    p.add_argument(
        "--exclude-patch",
        action="append",
        default=[],
        help="patch/mesh substring(s) to exclude from hard-negative mining (repeatable; PHerc0813_ct17 & PHerc0826_ct17 always protected)",
    )
    p.add_argument(
        "--hard-neg-val-meshes",
        default="",
        help="comma-separated explicit mesh names to hold out for mesh-disjoint hard-negative validation",
    )
    p.add_argument(
        "--hard-neg-val-frac",
        type=float,
        default=0.25,
        help="fraction of meshes per multi-mesh scroll held out for hard-negative validation when auto-splitting (default: 0.25)",
    )
    p.add_argument(
        "--pherc0009b-weight",
        type=float,
        default=None,
        help="relative sampling weight for PHerc0009B vs native PHerc0139 (e.g. 0.25 -> 20%% PHerc0009B / 80%% PHerc0139)",
    )
    p.add_argument(
        "--scroll-sample-weights",
        default="",
        help="comma-separated SCROLL=WEIGHT pairs for labeled batch sampling (e.g. PHerc0139=1.0,PHerc0009B=0.25)",
    )
    p.add_argument(
        "--native-labels-only",
        action="store_true",
        help="restrict positive training segments to native-resolution labels only (excludes transferred 2.4um-mapped labels from train)",
    )
    p.add_argument("--pherc0846b-stack", type=Path, default=None, help="optional unseen PHerc0846B 25-layer .npy for post-train/Pareto eval")
    p.add_argument("--pherc0846b-claim-boxes", type=Path, default=None, help="optional PHerc0846B claim boxes JSON")
    p.add_argument("--pherc0846b-mesh-dir", type=Path, default=None, help="optional PHerc0846B awarded tifxyz dir (renders anchor from S3 on Colab)")
    p.add_argument("--pherc0846b-mesh-tar", type=Path, default=None, help="optional <1 MB tar.gz containing PHerc0846B awarded mesh + umbilicus + claim boxes")

    # Fast GPU/CPU Pareto evaluation mode
    p.add_argument("--pareto-eval-only", action="store_true", help="run head-to-head EMA Pareto evaluation across checkpoints (no training)")
    p.add_argument(
        "--eval-checkpoint",
        action="append",
        default=[],
        help=(
            "checkpoint to evaluate in --pareto-eval-only mode: NAME=SPEC or NAME=PATH::SHA256 "
            "(repeatable; SPEC may be reader_v3, reader_v4, argus_v3_ik_clean, ink_8um_v8in, v8in:<path>, or .pth path)"
        ),
    )
    p.add_argument(
        "--eval-product",
        action="append",
        default=[],
        help="cross-family product consensus pair A*B to score in --pareto-eval-only (e.g. argus_v2_step800*ink_8um_v8in)",
    )
    p.add_argument("--eval-batch-size", type=int, default=None, help="inference tile batch size for Pareto eval (default: 16 CUDA / 4 CPU)")
    p.add_argument(
        "--v8in-batch-size",
        type=int,
        default=None,
        help="optional ResNet3D-50 ink_8um_v8in tile batch size override (default: VRAM-safe cap <=16 on L4 / <=8 on T4 / eval-batch-size on A100/H100)",
    )
    p.add_argument(
        "--v8in-eval-stride",
        type=int,
        default=None,
        help="optional tile stride override for ResNet3D-50 v8-in eval (default: 21; e.g. 42 for 4x faster periodic eval while keeping exact stride=21 for Pareto eval)",
    )
    p.add_argument(
        "--v8in-scroll-norm",
        action="store_true",
        help="replace per-tile v8in InstanceNorm3d with label-free scroll-level reference stats + sd_floor in both train and eval (non-invasive hook)",
    )
    p.add_argument(
        "--v8in-scroll-norm-sd-floor",
        type=float,
        default=0.12,
        help="minimum standard-deviation floor for --v8in-scroll-norm (default: 0.12, preventing flat-tile noise amplification on HN scrolls)",
    )
    p.add_argument("--eval-val-segments", default="", help="comma-separated subset of labeled val segment IDs for Pareto eval (default: all val segments)")
    p.add_argument("--save-pareto-panels", action="store_true", help="save 0.5x linear grayscale PHerc0846B inspection PNGs during Pareto eval")

    # Optimization & schedule
    p.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    p.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="CPU worker threads for parallel slab augmentation + 1-step async prefetch (0=synchronous single-thread; e.g. 8 on Colab)",
    )
    p.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--momentum", type=float, default=0.99, help="SGD momentum (used when --optimizer sgd)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=4, help="labeled positive/blank micro-batch size")
    p.add_argument("--hard-neg-batch-size", type=int, default=2, help="hard-negative micro-batch size per step")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--patch-size", type=int, default=384)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", choices=("bf16", "fp16", "off"), default="bf16")
    p.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay (0 disables EMA)")
    p.add_argument("--freeze-prefix", action="append", default=[], help="explicitly freeze parameter prefixes (default: NONE)")
    p.add_argument("--seed", type=int, default=42)

    # Loss hyperparameters
    p.add_argument("--loss-mode", choices=("bce_dice", "brier_nnpu", "hybrid_nnpu"), default="bce_dice")
    p.add_argument("--bce-label-smoothing", type=float, default=0.25)
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--dynamic-bg-weight", type=float, default=0.0, help="Prodigle dynamic bg BCE weight k in w_bg=1+k*p.detach() (0=off, 4.0=Prodigle)")
    p.add_argument("--ring-neg-weight", type=float, default=0.0, help="extra BCE weight on 2-6px ring shell around ink strokes (0=off)")
    p.add_argument(
        "--pos-boundary-ignore-px",
        type=int,
        default=0,
        help="brush-bloom boundary ignore radius in px around positive strokes (0=off; e.g. 12 removes -0.97 ring collision without eroding thin strokes)",
    )
    p.add_argument(
        "--grad-project-hn",
        action="store_true",
        help="enable exact Q4 PCGrad orthogonal projection of negative-suppression gradients onto positive supervised gradients + norm budget cap",
    )
    p.add_argument(
        "--grad-hn-budget",
        type=float,
        default=0.35,
        help="max projected negative gradient norm relative to ||g_pos|| when --grad-project-hn is enabled (default: 0.35)",
    )
    p.add_argument("--brier-alpha", type=float, default=7.0, help="VillaBrierNNPULoss positive prior scale alpha (7.0-14.5)")
    p.add_argument("--brier-rho", type=float, default=0.96, help="VillaBrierNNPULoss centerline coverage rho")
    p.add_argument("--brier-y-lo", type=float, default=0.25, help="VillaBrierNNPULoss negative target floor y_lo")
    p.add_argument("--brier-y-hi", type=float, default=0.82, help="VillaBrierNNPULoss positive target ceiling y_hi")
    p.add_argument("--brier-w-blank", type=float, default=1.0 / 6.0, help="VillaBrierNNPULoss certain-blank anchor weight")
    p.add_argument("--brier-blank-margin-px", type=int, default=16, help="EDT(~ink) margin in px for certain-blank anchors")
    p.add_argument("--brier-centerline-px", type=int, default=3, help="medial centerline width in px for PU positive spines")
    p.add_argument("--brier-pi-u-cap", type=float, default=0.55)
    p.add_argument("--brier-pi-tot-cap", type=float, default=0.65)
    p.add_argument("--brier-loss-weight", type=float, default=1.0, help="multiplier on VillaBrierNNPULoss term (default: 1.0)")
    p.add_argument("--hybrid-bce-weight", type=float, default=0.25, help="auxiliary BCE+Dice weight when --loss-mode hybrid_nnpu (recommend <=0.05)")
    p.add_argument(
        "--no-align-nnpu-targets",
        action="store_true",
        help="disable default target alignment (eff_hn_target=eff_rev_target=brier_y_lo in brier_nnpu/hybrid_nnpu modes)",
    )
    p.add_argument("--hard-neg-weight", type=float, default=0.8)
    p.add_argument("--hard-neg-ohem-frac", type=float, default=0.15)
    p.add_argument("--hard-neg-target", type=float, default=0.05)
    p.add_argument("--rev-suppression-weight", type=float, default=0.4)
    p.add_argument("--rev-target", type=float, default=0.05)
    p.add_argument("--polarity-margin-weight", type=float, default=0.3)
    p.add_argument("--polarity-margin", type=float, default=1.5)
    p.add_argument(
        "--aux-fiber-weight",
        type=float,
        default=0.0,
        help="weight on optional auxiliary papyrus-fiber factorization head (default: 0.0; requires full3d_gn_resunet or dinovol_full3d)",
    )
    p.add_argument(
        "--aux-fiber-mode",
        choices=("ortho2", "fiber_ink_4class"),
        default="ortho2",
        help="auxiliary fiber head formulation: 2-ch orthogonal fiber BCE (ortho2) or 4-class bg/v-fiber/h-fiber/ink CE (fiber_ink_4class)",
    )
    p.add_argument("--l2sp-weight", type=float, default=1e-4)

    # Augmentation hyperparameters
    p.add_argument("--scale-min-um", type=float, default=7.91)
    p.add_argument("--scale-max-um", type=float, default=9.362)
    p.add_argument("--scale-prob", type=float, default=0.75)
    p.add_argument("--rot-deg", type=float, default=15.0)
    p.add_argument("--shear-deg", type=float, default=4.0)
    p.add_argument("--z-jitter", type=int, default=None, help="max Z-layer shift jitter in voxels (default: 3)")
    p.add_argument("--z-jitter-max", type=int, default=None, help="max Z-layer shift jitter in voxels (e.g. 1 or 2; alias for --z-jitter)")
    p.add_argument(
        "--z-jitter-prob",
        type=float,
        default=1.0,
        help="probability of applying Z-layer shift jitter (0.0-1.0, default: 1.0; e.g. 0.5 for 50%% shifted / 50%% centered)",
    )
    p.add_argument("--z-snap-prob", type=float, default=0.35)
    p.add_argument(
        "--canonical-z-center",
        action="store_true",
        help="label-free blank-surface papyrus peak registration aligning inter-scroll Z-spread to --canonical-z-target-offset (default -2) in both train and eval",
    )
    p.add_argument(
        "--canonical-z-target-offset",
        type=int,
        default=-2,
        help="target canonical papyrus-core Z offset relative to stack center (default: -2 matching VC3D recto convention; applied shift clamped to [-2, +2])",
    )
    p.add_argument("--z-resample-order", type=int, choices=(1, 3), default=1, help="spline order for 3D scale resampling (1=linear, 3=cubic)")
    p.add_argument("--scan-transfer-prob", type=float, default=0.0, help="PR #2512 ScanTransfer probability (0=off, 0.5=PR #2512)")
    p.add_argument("--scan-transfer-kernel", default="builtin:pooled_to_native_pherc0814", help="3D PSF kernel spec (builtin:name, .json, or .npz)")
    p.add_argument("--scan-transfer-noise-amp", type=float, default=0.5, help="ScanTransfer smooth 3D Gaussian random-field amplitude")
    p.add_argument("--scan-transfer-sigma-xy", type=float, default=4.0, help="ScanTransfer smooth field XY sigma")
    p.add_argument("--scan-transfer-sigma-z", type=float, default=1.5, help="ScanTransfer smooth field Z sigma")
    p.add_argument(
        "--no-scan-transfer-skip-native",
        action="store_true",
        help="disable default skip_datasets=['native9'] guard in ScanTransfer (for ablations only)",
    )
    p.add_argument(
        "--scan-transfer-apply-all",
        action="store_true",
        help="apply ScanTransfer across ALL training segments including native9 (alias for --no-scan-transfer-skip-native)",
    )
    p.add_argument(
        "--native-psf-blur-prob",
        type=float,
        default=0.0,
        help="anisotropic 3D Gaussian PSF + correlated noise probability on ALL scans including native9 (0=off, e.g. 0.35)",
    )
    p.add_argument("--native-psf-sigma-z", type=float, default=0.8, help="max Z sigma for Native3DPSFBlur")
    p.add_argument("--native-psf-sigma-xy", type=float, default=0.6, help="max XY sigma for Native3DPSFBlur")
    p.add_argument("--native-psf-noise-amp", type=float, default=0.25, help="correlated 3D noise amplitude for Native3DPSFBlur")

    # Logging, eval, and smoke-test switches
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--allow-download", action="store_true", help="allow downloading stock checkpoints (e.g. on Colab)")
    p.add_argument("--skip-post-eval", action="store_true")
    p.add_argument("--compare-baselines", action="store_true", help="also score stock reader_v3 & argus_v3_ik_clean post-train")
    p.add_argument("--smoke-test", action="store_true", help="fast 3-step end-to-end verification (real fwd/bwd/update/export/receipt)")
    p.add_argument("--synthetic-smoke", action="store_true", help="use deterministic synthetic stacks (offline CPU smoke/unit test)")
    return p.parse_args(argv)


def detect_native_bf16_support(use_cuda: bool, cuda_module: Any | None = None) -> bool:
    """Return True iff CUDA is enabled and hardware supports native (non-emulated) bf16.

    PyTorch >= 2.3 defaults ``torch.cuda.is_bf16_supported()`` to ``including_emulation=True``,
    which returns True on pre-Ampere GPUs such as Tesla T4 (``sm_75``). Explicitly pass
    ``including_emulation=False`` with a safe ``TypeError`` fallback for older PyTorch builds.
    """
    if not use_cuda:
        return False
    if cuda_module is None:
        import torch

        cuda_module = torch.cuda
    fn = getattr(cuda_module, "is_bf16_supported", None)
    if fn is None:
        return False
    try:
        return bool(fn(including_emulation=False))
    except TypeError:
        return bool(fn())


def resolve_amp_runtime(
    requested_amp: str,
    *,
    use_cuda: bool,
    bf16_supported: bool,
) -> tuple[bool, str, bool]:
    """Resolve effective mixed-precision mode cleanly, falling back from bf16 -> fp16 on pre-Ampere GPUs (e.g. T4)."""
    req = str(requested_amp).strip().lower()
    if not use_cuda or req == "off":
        return False, "fp32", False
    if req == "bf16":
        if bf16_supported:
            return True, "bf16", False
        print(
            "[amp] WARNING: --amp bf16 requested on CUDA GPU without native bf16 support "
            "(e.g. T4 sm_75); falling back cleanly to fp16 + GradScaler.",
            flush=True,
        )
        return True, "fp16", True
    if req == "fp16":
        return True, "fp16", True
    raise ValueError(f"unsupported --amp mode {requested_amp!r}")


def step_optimizer_with_amp(
    optimizer,
    trainable_params: Sequence[Any],
    *,
    grad_clip: float,
    scaler: Any | None,
    use_grad_scaler: bool,
    step_idx: int,
    consecutive_overflows: int,
    max_consecutive_overflows: int = 10,
) -> tuple[bool, float, int]:
    """Unscale, clip gradients, step optimizer, and tolerate normal FP16 GradScaler overflows.

    Returns ``(stepped, grad_norm, new_consecutive_overflows)``. When ``use_grad_scaler`` is True and
    unscaled gradients overflow to ``inf``/``nan``, ``scaler.step`` + ``scaler.update`` cleanly skips
    the update and halves the loss scale (caller must skip EMA update when ``stepped is False``),
    aborting only if consecutive skips hit ``max_consecutive_overflows`` or loss scale drops ``< 1.0``.
    Under ``bf16``/``fp32``, non-finite gradients still fail fast immediately.
    """
    import torch

    if scaler is not None and use_grad_scaler:
        scaler.unscale_(optimizer)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(grad_clip)).item())

    if scaler is not None and use_grad_scaler:
        prev_scale = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        new_scale = float(scaler.get_scale())
        overflowed = (not math.isfinite(grad_norm)) or (new_scale < prev_scale)
        if overflowed:
            next_consec = consecutive_overflows + 1
            print(
                f"[amp] step {step_idx}: FP16 GradScaler overflow skipped "
                f"(grad_norm={grad_norm}, scale {prev_scale:g} -> {new_scale:g}, "
                f"consecutive={next_consec}/{max_consecutive_overflows})",
                flush=True,
            )
            if next_consec >= max_consecutive_overflows or new_scale < 1.0:
                raise RuntimeError(
                    f"FP16 GradScaler overflow abort at step {step_idx}: "
                    f"consecutive_overflows={next_consec}, scale={new_scale}"
                )
            return False, grad_norm, next_consec
        return True, grad_norm, 0

    if not math.isfinite(grad_norm):
        raise RuntimeError(f"non-finite grad_norm={grad_norm} at step {step_idx}")
    optimizer.step()
    return True, grad_norm, 0


def _label_registration_for(seg_id: str, reg_by_id: dict[str, str], *, default: str = "synthetic") -> str:
    """Resolve ``label_registration`` for segment IDs including ``spatial_validation_mask`` ``:train``/``:val`` suffixes."""
    base_id = str(seg_id).split(":", 1)[0]
    return reg_by_id.get(seg_id, reg_by_id.get(base_id, default))


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full or smoke training, self-verify export, run eval, and write ``training_receipt.json``."""
    import torch

    started_utc = datetime.now(UTC).isoformat()
    wall_start = time.perf_counter()

    # Check Windows disk guard if local storage config is available
    try:
        disk = storage.check_disk_guards(storage.load_storage_config())
        if not disk["ok"]:
            raise RuntimeError(f"Disk guard tripped (refusing execution): {disk}")
    except FileNotFoundError:
        pass

    # Apply smoke-test overrides cleanly and record exact resolved values in the receipt
    steps = 3 if args.smoke_test and args.steps == 2000 else int(args.steps)
    warmup_steps = min(1, steps) if args.smoke_test else int(args.warmup_steps)
    batch_size = 1 if args.smoke_test else int(args.batch_size)
    hn_batch_size = 1 if args.smoke_test else int(args.hard_neg_batch_size)
    grad_accum = 1 if args.smoke_test else int(args.grad_accum)
    patch_size = 128 if (args.smoke_test and args.patch_size == 384) else int(args.patch_size)
    ema_decay = 0.0 if args.smoke_test else float(args.ema_decay)
    log_every = 1 if args.smoke_test else max(1, int(args.log_every))
    eval_every = 0 if args.smoke_test else max(0, int(args.eval_every))

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
    device_str = "cuda" if use_cuda else "cpu"
    device = torch.device(device_str)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    run_id = args.run_id or f"train-hardneg-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    run_dir = (Path(args.out_dir).resolve() / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (Path(args.out_dir).resolve() / "train_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or scratch-build model and enforce zero accidental freezing
    arch = str(getattr(args, "arch", "local3d_2d_unet")).strip().lower()
    grad_checkpointing = bool(getattr(args, "grad_checkpointing", False))
    aux_fiber_weight = float(getattr(args, "aux_fiber_weight", 0.0))
    aux_fiber_mode = str(getattr(args, "aux_fiber_mode", "ortho2")).strip().lower()
    if aux_fiber_weight < 0.0:
        raise TrainingGuardError(f"--aux-fiber-weight must be >= 0.0, got {aux_fiber_weight!r}")
    if aux_fiber_weight > 0.0 and arch not in {m3.MODEL_TYPE_FULL3D_GN_RESUNET, m3.MODEL_TYPE_DINOVOL_FULL3D}:
        raise TrainingGuardError("--aux-fiber-weight > 0 requires --arch full3d_gn_resunet or dinovol_full3d")
    aux_fiber_channels = 0 if aux_fiber_weight <= 0.0 else (4 if aux_fiber_mode == "fiber_ink_4class" else 2)

    is_scratch_init = False
    h1_warm_context_only = False
    h1_core_size = int(getattr(args, "h1_core_size", 128))
    h1_local_widths = _parse_int_tuple(str(getattr(args, "h1_local_widths", "16,24,32")), "--h1-local-widths")
    h1_lr_local = float(getattr(args, "h1_lr_local", 3e-4))
    h1_aux_branch_weight = float(getattr(args, "h1_aux_branch_weight", 0.5))
    h1_alt_context_weight = float(getattr(args, "h1_alt_context_weight", 1.0))
    h1_consistency_weight = float(getattr(args, "h1_consistency_weight", 0.2))
    h1_feather_px = int(getattr(args, "h1_feather_px", 16))
    h1_decouple_branches = bool(getattr(args, "h1_decouple_branches", False))
    h1_skip_causal_probe = bool(getattr(args, "h1_skip_causal_probe", False))
    if arch == m3.MODEL_TYPE_COUPLED_H1:
        if len(h1_local_widths) != 3:
            raise TrainingGuardError(f"--h1-local-widths must have exactly 3 positive ints, got {h1_local_widths!r}")
        if args.synthetic_smoke and h1_core_size > patch_size:
            h1_core_size = max(16, (patch_size // 2) // 4 * 4)
        if h1_core_size < 16 or h1_core_size % 4 != 0 or h1_core_size > patch_size:
            raise TrainingGuardError(
                f"--h1-core-size must be >= 16, divisible by 4, and <= patch_size ({patch_size}), got {h1_core_size}"
            )
        if not math.isfinite(h1_lr_local) or h1_lr_local <= 0.0:
            raise TrainingGuardError(f"--h1-lr-local must be finite and > 0, got {h1_lr_local!r}")
        if h1_aux_branch_weight < 0.0 or h1_alt_context_weight < 0.0 or h1_consistency_weight < 0.0 or h1_feather_px < 0:
            raise TrainingGuardError("all --h1-* weights and --h1-feather-px must be >= 0")

    dinovol_backbone_path: Path | None = None
    dinovol_backbone_audit: dict[str, Any] | None = None
    effective_init_spec = str(args.init_checkpoint)
    if arch == m3.MODEL_TYPE_FULL3D_GN_RESUNET:
        if effective_init_spec in {"scratch", "argus_v3_ik_clean"}:
            is_scratch_init = True
            effective_init_spec = "scratch"
            widths = _parse_int_tuple(str(getattr(args, "full3d_widths", "32,64,128,256,384")), "--full3d-widths")
            blocks = _parse_int_tuple(str(getattr(args, "full3d_blocks", "2,2,3,4,3")), "--full3d-blocks")
            f3d_cfg = m3.Full3DResUNetConfig.from_dict(
                {
                    "input_depth": 17,
                    "widths": widths,
                    "blocks_per_stage": blocks,
                    "aux_fiber_channels": aux_fiber_channels,
                    "grad_checkpointing": grad_checkpointing,
                }
            )
            model = m3.build_full3d_gn_resunet(f3d_cfg).to(device)
            loaded_init: dict[str, Any] = {
                "model": model,
                "family": m3.MODEL_TYPE_FULL3D_GN_RESUNET,
                "container": "scratch",
                "patch": int(patch_size),
                "depth": int(f3d_cfg.input_depth),
                "sha256": None,
                "aliases_ignored": 0,
                "arch": f3d_cfg.to_dict(),
                "checkpoint_path": None,
                "raw_config": {"model_type": m3.MODEL_TYPE_FULL3D_GN_RESUNET, "arch": f3d_cfg.to_dict()},
                "step": 0,
            }
        else:
            if effective_init_spec in vr.CHECKPOINT_SPECS or effective_init_spec in EXTRA_CHECKPOINT_SPECS:
                raise TrainingGuardError(
                    f"--arch {m3.MODEL_TYPE_FULL3D_GN_RESUNET} cannot initialize from 2.5D/v8in stock checkpoint "
                    f"{effective_init_spec!r}; pass --init-checkpoint scratch or a full3d_gn_resunet .pth path."
                )
            loaded_init = load_init_checkpoint(
                effective_init_spec,
                data_root=args.data_root,
                download_dir=cache_dir / "checkpoints",
                allow_download=bool(args.allow_download),
                device=device_str,
            )
            if loaded_init.get("family") != m3.MODEL_TYPE_FULL3D_GN_RESUNET:
                raise TrainingGuardError(
                    f"--arch {m3.MODEL_TYPE_FULL3D_GN_RESUNET} received checkpoint of incompatible family "
                    f"{loaded_init.get('family')!r}: {effective_init_spec}"
                )
            model = loaded_init["model"]
            model.grad_checkpointing = grad_checkpointing
            if aux_fiber_weight > 0.0 and getattr(model.depth_collapse, "fiber_head_3d", None) is None:
                raise TrainingGuardError(
                    "Resumed full3d_gn_resunet checkpoint has aux_fiber_channels=0; cannot enable --aux-fiber-weight > 0"
                )
    elif arch == m3.MODEL_TYPE_DINOVOL_FULL3D:
        if effective_init_spec in {"scratch", "argus_v3_ik_clean"}:
            is_scratch_init = True
            effective_init_spec = "scratch"
            widths = _parse_int_tuple(str(getattr(args, "full3d_widths", "32,64,128,256,384")), "--full3d-widths")
            blocks = _parse_int_tuple(str(getattr(args, "full3d_blocks", "2,2,3,4,3")), "--full3d-blocks")
            raw_dino_spec = str(getattr(args, "dinovol_backbone", m3.DINOVOL_V2_PS8_PARIS4_SPEC)).strip()
            if args.synthetic_smoke and raw_dino_spec == m3.DINOVOL_V2_PS8_PARIS4_SPEC and not bool(args.allow_download):
                raw_dino_spec = "mock"
            validate_checkpoint_firewall(raw_dino_spec)
            dino_freeze = bool(getattr(args, "dinovol_freeze", True))
            dino_lora_rank = int(getattr(args, "dinovol_lora_rank", 0))
            dino_lora_alpha = float(getattr(args, "dinovol_lora_alpha", 16.0))
            dino_lora_blocks = int(getattr(args, "dinovol_lora_blocks", 6))
            dino_fusion_dim = int(getattr(args, "dinovol_fusion_dim", 256))
            raw_fstages = _parse_nonneg_int_tuple(
                str(getattr(args, "dinovol_fusion_stages", "") or ""), "--dinovol-fusion-stages"
            )
            raw_taps = _parse_nonneg_int_tuple(
                str(getattr(args, "dinovol_tap_blocks", "") or ""), "--dinovol-tap-blocks"
            )
            try:
                bb_path, bb_sha, bb_preset = m3.resolve_dinovol_backbone_path(
                    raw_dino_spec,
                    cache_dir=cache_dir / "checkpoints",
                    allow_download=bool(args.allow_download),
                )
            except ValueError as exc:
                raise TrainingGuardError(str(exc)) from exc

            if bb_path is None:
                tiny_bb = m3.DinoVolBackboneConfig.tiny_mock(
                    freeze_backbone=dino_freeze,
                    lora_rank=dino_lora_rank,
                    lora_num_blocks=min(2, dino_lora_blocks),
                )
                bb_dict = tiny_bb.to_dict()
                bb_dict["lora_alpha"] = dino_lora_alpha
                bb_dict["grad_checkpointing"] = grad_checkpointing
                if raw_taps:
                    bb_dict["tap_blocks"] = list(raw_taps)
                dino_cfg = m3.DinoVolBackboneConfig.from_dict(bb_dict)
                eff_fusion_dim = min(dino_fusion_dim, max(16, widths[-1]))
            else:
                base_arch = dict((bb_preset or m3.APPROVED_DINOVOL_BACKBONES[m3.DINOVOL_V2_PS8_PARIS4_SPEC])["arch"])
                base_arch.update(
                    {
                        "freeze_backbone": dino_freeze,
                        "lora_rank": dino_lora_rank,
                        "lora_alpha": dino_lora_alpha,
                        "lora_num_blocks": dino_lora_blocks,
                        "grad_checkpointing": grad_checkpointing,
                        "backbone_spec": raw_dino_spec,
                        "backbone_repo": bb_preset["repo_id"] if bb_preset else None,
                        "backbone_filename": bb_preset["filename"] if bb_preset else bb_path.name,
                        "backbone_sha256": bb_sha,
                    }
                )
                if raw_taps:
                    base_arch["tap_blocks"] = list(raw_taps)
                dino_cfg = m3.DinoVolBackboneConfig.from_dict(base_arch)
                eff_fusion_dim = dino_fusion_dim

            unet_cfg = m3.Full3DResUNetConfig.from_dict(
                {
                    "input_depth": 17,
                    "widths": widths,
                    "blocks_per_stage": blocks,
                    "aux_fiber_channels": aux_fiber_channels,
                    "grad_checkpointing": grad_checkpointing,
                }
            )
            df_dict: dict[str, Any] = {
                "unet": unet_cfg.to_dict(),
                "dinovol": dino_cfg.to_dict(),
                "fusion_dim": eff_fusion_dim,
            }
            if raw_fstages:
                df_dict["fusion_stages"] = list(raw_fstages)
            df_cfg = m3.DinoVolFull3DConfig.from_dict(df_dict)
            model = m3.build_dinovol_full3d_resunet(df_cfg)
            if bb_path is not None:
                try:
                    dinovol_backbone_audit = m3.load_dinovol_pretrained_weights(
                        model.dinovol, bb_path, expected_sha256=bb_sha
                    )
                except ValueError as exc:
                    raise TrainingGuardError(str(exc)) from exc
                dinovol_backbone_path = bb_path
            model = model.to(device)
            loaded_init = {
                "model": model,
                "family": m3.MODEL_TYPE_DINOVOL_FULL3D,
                "container": "dinovol_pretrained" if bb_path is not None else "dinovol_mock",
                "patch": int(patch_size),
                "depth": int(df_cfg.unet.input_depth),
                "sha256": bb_sha,
                "aliases_ignored": 0,
                "arch": df_cfg.to_dict(),
                "checkpoint_path": str(bb_path) if bb_path is not None else None,
                "raw_config": {"model_type": m3.MODEL_TYPE_DINOVOL_FULL3D, "arch": df_cfg.to_dict()},
                "step": 0,
            }
        else:
            if effective_init_spec in vr.CHECKPOINT_SPECS or effective_init_spec in EXTRA_CHECKPOINT_SPECS:
                raise TrainingGuardError(
                    f"--arch {m3.MODEL_TYPE_DINOVOL_FULL3D} cannot initialize from 2.5D/v8in stock checkpoint "
                    f"{effective_init_spec!r}; pass --init-checkpoint scratch or a dinovol_full3d .pth path."
                )
            loaded_init = load_init_checkpoint(
                effective_init_spec,
                data_root=args.data_root,
                download_dir=cache_dir / "checkpoints",
                allow_download=bool(args.allow_download),
                device=device_str,
            )
            if loaded_init.get("family") != m3.MODEL_TYPE_DINOVOL_FULL3D:
                raise TrainingGuardError(
                    f"--arch {m3.MODEL_TYPE_DINOVOL_FULL3D} received checkpoint of incompatible family "
                    f"{loaded_init.get('family')!r}: {effective_init_spec}"
                )
            model = loaded_init["model"]
            model.grad_checkpointing = grad_checkpointing
            model.dinovol.grad_checkpointing = grad_checkpointing
            bb_info = loaded_init.get("dinovol_backbone_info")
            if isinstance(bb_info, dict) and bb_info.get("path"):
                dinovol_backbone_path = Path(bb_info["path"])
                dinovol_backbone_audit = bb_info
            if aux_fiber_weight > 0.0 and getattr(model.depth_collapse, "fiber_head_3d", None) is None:
                raise TrainingGuardError(
                    "Resumed dinovol_full3d checkpoint has aux_fiber_channels=0; cannot enable --aux-fiber-weight > 0"
                )
    elif arch == m3.MODEL_TYPE_COUPLED_H1:
        if effective_init_spec == "scratch":
            is_scratch_init = True
            h1_cfg = m3.CoupledH1Config(
                input_depth=17,
                core_size=h1_core_size,
                context_kind="scratch_context1",
                local_widths=(h1_local_widths[0], h1_local_widths[1], h1_local_widths[2]),
                grad_checkpointing=grad_checkpointing,
            )
            model = m3.build_coupled_h1_model(h1_cfg).to(device)
            loaded_init = {
                "model": model,
                "family": m3.MODEL_TYPE_COUPLED_H1,
                "container": "scratch",
                "patch": int(patch_size),
                "depth": int(h1_cfg.input_depth),
                "sha256": None,
                "aliases_ignored": 0,
                "arch": h1_cfg.to_dict(),
                "checkpoint_path": None,
                "raw_config": {"model_type": m3.MODEL_TYPE_COUPLED_H1, "arch": h1_cfg.to_dict()},
                "step": 0,
            }
        else:
            loaded_ctx = load_init_checkpoint(
                effective_init_spec,
                data_root=args.data_root,
                download_dir=cache_dir / "checkpoints",
                allow_download=bool(args.allow_download),
                device=device_str,
            )
            if loaded_ctx.get("family") == m3.MODEL_TYPE_COUPLED_H1:
                model = loaded_ctx["model"]
                model.grad_checkpointing = grad_checkpointing
                h1_core_size = int(model.core_size)
                loaded_init = loaded_ctx
            elif loaded_ctx.get("family") == "unet":
                h1_warm_context_only = True
                h1_cfg = m3.CoupledH1Config(
                    input_depth=int(loaded_ctx["depth"]),
                    core_size=h1_core_size,
                    context_kind="villa_unet",
                    context_arch=copy.deepcopy(loaded_ctx["arch"]) if isinstance(loaded_ctx.get("arch"), dict) else None,
                    local_widths=(h1_local_widths[0], h1_local_widths[1], h1_local_widths[2]),
                    grad_checkpointing=grad_checkpointing,
                )
                model = m3.build_coupled_h1_model(h1_cfg, context_module=loaded_ctx["model"]).to(device)
                loaded_init = {
                    "model": model,
                    "family": m3.MODEL_TYPE_COUPLED_H1,
                    "container": f"warm_context:{loaded_ctx['container']}",
                    "patch": int(patch_size),
                    "depth": int(h1_cfg.input_depth),
                    "sha256": loaded_ctx["sha256"],
                    "aliases_ignored": int(loaded_ctx.get("aliases_ignored", 0)),
                    "arch": h1_cfg.to_dict(),
                    "checkpoint_path": loaded_ctx.get("checkpoint_path"),
                    "raw_config": {"model_type": m3.MODEL_TYPE_COUPLED_H1, "arch": h1_cfg.to_dict()},
                    "step": int(loaded_ctx.get("step") or 0),
                }
            else:
                raise TrainingGuardError(
                    f"--arch {m3.MODEL_TYPE_COUPLED_H1} requires --init-checkpoint scratch, a coupled_h1 .pth, "
                    f"or a 2.5D villa_unet checkpoint (got family={loaded_ctx.get('family')!r}: {effective_init_spec})"
                )
    elif arch == MODEL_TYPE_V8IN:
        if effective_init_spec == "argus_v3_ik_clean":
            effective_init_spec = "ink_8um_v8in"
        if effective_init_spec == "scratch":
            if not args.synthetic_smoke:
                raise TrainingGuardError(
                    "--arch resnet3d50_v8in requires pretrained --init-checkpoint ink_8um_v8in (or v8in:<path> / .pth); "
                    "'scratch' is restricted to --synthetic-smoke offline unit tests."
                )
            is_scratch_init = True
            model = dm._build_v8in_module().float().train().to(device)
            if grad_checkpointing:
                set_v8in_grad_checkpointing(model, True)
            loaded_init = {
                "model": model,
                "family": "v8in",
                "container": "scratch",
                "patch": int(model.tile_size),
                "depth": int(model.in_depth),
                "stride": 21,
                "sha256": None,
                "aliases_ignored": 0,
                "arch": {"family": MODEL_TYPE_V8IN, "in_depth": int(model.in_depth), "tile_size": int(model.tile_size)},
                "checkpoint_path": None,
                "raw_config": {"model_type": MODEL_TYPE_V8IN},
                "step": 0,
            }
        else:
            loaded_init = load_init_checkpoint(
                effective_init_spec,
                data_root=args.data_root,
                download_dir=cache_dir / "checkpoints",
                allow_download=bool(args.allow_download),
                device=device_str,
                allow_v8in=True,
                trainable_v8in=True,
            )
            if loaded_init.get("family") != "v8in":
                raise TrainingGuardError(
                    f"--arch {MODEL_TYPE_V8IN} received checkpoint of incompatible family "
                    f"{loaded_init.get('family')!r}: {effective_init_spec}"
                )
            model = loaded_init["model"]
            set_v8in_grad_checkpointing(model, grad_checkpointing)
        if int(patch_size) != int(model.tile_size):
            raise TrainingGuardError(
                f"--arch {MODEL_TYPE_V8IN} requires --patch-size {int(model.tile_size)} "
                f"(matches pretrained 64x64->256x256 ResNet3D-50 interface), got --patch-size {patch_size}"
            )
    else:
        if effective_init_spec == "scratch":
            raise TrainingGuardError(
                "--init-checkpoint scratch is only supported with --arch full3d_gn_resunet, dinovol_full3d, "
                "or resnet3d50_v8in --synthetic-smoke"
            )
        loaded_init = load_init_checkpoint(
            effective_init_spec,
            data_root=args.data_root,
            download_dir=cache_dir / "checkpoints",
            allow_download=bool(args.allow_download),
            device=device_str,
        )
        if loaded_init.get("family") in m3.FULL3D_MODEL_TYPES:
            raise TrainingGuardError(
                f"Checkpoint {effective_init_spec!r} is {loaded_init.get('family')}; pass --arch {loaded_init.get('family')} to resume it."
            )
        model = loaded_init["model"]

    raw_freeze_bn = getattr(args, "freeze_bn_stats", None)
    freeze_bn_stats = (arch == MODEL_TYPE_V8IN) if raw_freeze_bn is None else bool(raw_freeze_bn)
    bn_layers_frozen_count = 0

    pos_boundary_ignore_px = int(getattr(args, "pos_boundary_ignore_px", 0) or 0)
    if pos_boundary_ignore_px < 0:
        raise TrainingGuardError(f"--pos-boundary-ignore-px must be >= 0 (got {pos_boundary_ignore_px!r})")
    grad_project_hn = bool(getattr(args, "grad_project_hn", False))
    grad_hn_budget = float(getattr(args, "grad_hn_budget", 0.35))
    if not math.isfinite(grad_hn_budget) or grad_hn_budget < 0.0:
        raise TrainingGuardError(f"--grad-hn-budget must be finite and >= 0 (got {grad_hn_budget!r})")
    v8in_scroll_norm = bool(getattr(args, "v8in_scroll_norm", False))
    v8in_scroll_norm_sd_floor = float(getattr(args, "v8in_scroll_norm_sd_floor", 0.12))
    if not math.isfinite(v8in_scroll_norm_sd_floor) or v8in_scroll_norm_sd_floor <= 0.0:
        raise TrainingGuardError(f"--v8in-scroll-norm-sd-floor must be finite and > 0 (got {v8in_scroll_norm_sd_floor!r})")
    if v8in_scroll_norm and loaded_init.get("family") != "v8in":
        raise TrainingGuardError("--v8in-scroll-norm is only supported with --arch resnet3d50_v8in")
    canonical_z_center = bool(getattr(args, "canonical_z_center", False))
    canonical_z_target_offset = int(getattr(args, "canonical_z_target_offset", -2))
    raw_v8_stride = getattr(args, "v8in_eval_stride", None)
    v8in_eval_stride = int(raw_v8_stride) if raw_v8_stride is not None else int(loaded_init.get("stride", 21))
    if v8in_eval_stride < 1:
        raise TrainingGuardError(f"--v8in-eval-stride must be >= 1 (got {raw_v8_stride!r})")
    if loaded_init.get("family") == "v8in":
        set_v8in_scroll_norm(model, v8in_scroll_norm, sd_floor=v8in_scroll_norm_sd_floor)

    freeze_prefixes = tuple(p.strip() for p in args.freeze_prefix if p.strip())
    if arch == m3.MODEL_TYPE_DINOVOL_FULL3D:
        model.apply_freeze_policy()
        if freeze_prefixes:
            for name, p in model.named_parameters():
                if any(name.startswith(pref) for pref in freeze_prefixes):
                    p.requires_grad = False
    else:
        for name, p in model.named_parameters():
            p.requires_grad = not any(name.startswith(pref) for pref in freeze_prefixes)
    param_audit = collect_parameter_audit(model)
    if param_audit["trainable_param_count"] == 0:
        raise TrainingGuardError("zero trainable parameters after applying freeze policy")

    effective_l2sp_weight = 0.0 if is_scratch_init else float(args.l2sp_weight)
    initial_cpu_state = {name: p.detach().float().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    init_params_dev = (
        {
            name: tensor.to(device)
            for name, tensor in initial_cpu_state.items()
            if (not h1_warm_context_only) or name.startswith("context.")
        }
        if effective_l2sp_weight > 0.0
        else None
    )

    def _export_ckpt(
        target_path: Path,
        *,
        step_num: int,
        training_meta: dict[str, Any],
        ema_dict: dict[str, Any] | None,
        verify_reload: bool,
    ) -> dict[str, Any]:
        if loaded_init.get("family") in m3.FULL3D_MODEL_TYPES:
            return m3.export_full3d_checkpoint(
                model,
                target_path,
                step=step_num,
                patch_size=patch_size,
                training_meta=training_meta,
                ema_state=ema_dict,
                verify_reload=verify_reload,
                dinovol_backbone_path=dinovol_backbone_path,
                canonical_z_center=canonical_z_center,
                canonical_z_target_offset=canonical_z_target_offset,
            )
        if loaded_init.get("family") == "v8in":
            return export_v8in_checkpoint(
                model,
                target_path,
                step=step_num,
                training_meta=training_meta,
                ema_state=ema_dict,
                verify_reload=verify_reload,
                v8in_scroll_norm=v8in_scroll_norm,
                v8in_scroll_norm_sd_floor=v8in_scroll_norm_sd_floor,
                canonical_z_center=canonical_z_center,
                canonical_z_target_offset=canonical_z_target_offset,
            )
        return export_villa_compatible_checkpoint(
            model,
            target_path,
            step=step_num,
            base_config=loaded_init["raw_config"],
            training_meta=training_meta,
            ema_state=ema_dict,
            verify_reload=verify_reload,
            canonical_z_center=canonical_z_center,
            canonical_z_target_offset=canonical_z_target_offset,
        )

    # 2. Assemble and guard datasets
    excluded_hn_scrolls = frozenset(s.strip() for s in str(args.exclude_hardneg_scrolls).split(",") if s.strip())
    excluded_hn_keys = {sb.scroll_key(s) for s in excluded_hn_scrolls if sb.scroll_key(s)}
    excluded_patches = tuple(p.strip() for p in (getattr(args, "exclude_patch", None) or []) if str(p).strip())
    explicit_hn_val_meshes = frozenset(
        m.strip() for m in str(getattr(args, "hard_neg_val_meshes", "") or "").split(",") if m.strip()
    )
    hn_val_frac = float(getattr(args, "hard_neg_val_frac", 0.25))
    protected_meshes_dirs = [Path(p) for p in (getattr(args, "protected_meshes_dir", None) or [])]
    min_hardneg_distance_mm = float(getattr(args, "min_hardneg_distance_mm", DEFAULT_MIN_HARDNEG_DISTANCE_MM))
    scroll_sample_weights = parse_scroll_sample_weights(
        str(getattr(args, "scroll_sample_weights", "") or ""),
        pherc0009b_weight=getattr(args, "pherc0009b_weight", None),
    )

    extracted_tar_dir: Path | None = None
    hard_neg_meshes_dir: Path | None = args.hard_neg_meshes_dir
    hard_neg_split_audit: dict[str, Any] = {}
    if args.synthetic_smoke:
        smoke_hw = max(128, patch_size * 2)
        tr_labeled, va_labeled, tr_hardneg, va_hardneg = build_synthetic_smoke_data(seed=args.seed, hw=smoke_hw)
        if excluded_hn_keys:
            tr_hardneg = [w for w in tr_hardneg if sb.scroll_key(w.scroll) not in excluded_hn_keys]
        labeled_specs_manifest = [
            {"id": v.seg_id, "scroll": v.scroll, "split": "train", "scan_type": v.scan_type} for v in tr_labeled
        ] + [
            {"id": v.seg_id, "scroll": v.scroll, "split": "val", "scan_type": v.scan_type} for v in va_labeled
        ]
        hardneg_specs_manifest = [
            {
                "source_id": w.source_id,
                "scroll": w.scroll,
                "mesh": w.mesh,
                "split": w.split,
                "row": w.row,
                "col": w.col,
                "window_px": w.window_px,
                "pixel_size_um": w.pixel_size_um,
            }
            for w in (*tr_hardneg, *va_hardneg)
        ]
        for v in tr_labeled:
            validate_source_guards(scroll=v.scroll, role="positive_train")
        for v in va_labeled:
            validate_source_guards(scroll=v.scroll, role="positive_val")
        for w in tr_hardneg:
            validate_source_guards(
                scroll=w.scroll,
                role="hard_neg_train",
                extra_texts=[w.source_id, w.mesh],
                excluded_hardneg_scrolls=excluded_hn_scrolls,
                excluded_patches=excluded_patches,
            )
        for w in va_hardneg:
            validate_source_guards(
                scroll=w.scroll,
                role="hard_neg_val",
                extra_texts=[w.source_id, w.mesh],
                excluded_patches=excluded_patches,
            )
        hard_neg_split_audit = validate_hardneg_split_disjointness(
            hardneg_specs_manifest, excluded_patches=excluded_patches
        )
        hard_neg_split_audit["blind_packs_ingested"] = []
        hard_neg_split_audit["excluded_patch_patterns"] = sorted(
            {*PROTECTED_LEAD_PATCH_PATTERNS.keys(), *excluded_patches}
        )
    else:
        if args.hard_neg_meshes_tar is not None:
            tar_path = Path(args.hard_neg_meshes_tar).resolve()
            if not tar_path.is_file():
                raise FileNotFoundError(f"--hard-neg-meshes-tar not found: {tar_path}")
            extract_dir = cache_dir / "hardneg_meshes_tar"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "r:*") as tf:
                tf.extractall(extract_dir, filter="data")
            hard_neg_meshes_dir = extract_dir
            extracted_tar_dir = extract_dir

        labeled_specs_manifest = (
            json.loads(Path(args.train_manifest).read_text(encoding="utf-8"))
            if args.train_manifest is not None
            else copy.deepcopy(DEFAULT_OPEN_LABELED_SEGMENTS)
        )
        if getattr(args, "pooled_donor_manifest", None) is not None:
            donor_specs = load_pooled_donor_manifest(Path(args.pooled_donor_manifest))
            seen_seg_ids = {str(s["id"]) for s in labeled_specs_manifest if "id" in s}
            for dspec in donor_specs:
                if str(dspec["id"]) in seen_seg_ids:
                    raise TrainingGuardError(
                        f"duplicate segment id {dspec['id']!r} between train manifest and --pooled-donor-manifest"
                    )
                seen_seg_ids.add(str(dspec["id"]))
                labeled_specs_manifest.append(dspec)

        if args.blind_key or args.blind_verdict:
            if len(args.blind_key) != len(args.blind_verdict):
                raise TrainingGuardError("--blind-key and --blind-verdict must be passed in matching pairs")

            def _resolve_blind_path(raw_p: Path) -> Path:
                if raw_p.is_file():
                    return raw_p
                if hard_neg_meshes_dir is not None and (Path(hard_neg_meshes_dir) / raw_p).is_file():
                    return Path(hard_neg_meshes_dir) / raw_p
                return raw_p

            blind_pairs = [
                (_resolve_blind_path(kp), _resolve_blind_path(vp))
                for kp, vp in zip(args.blind_key, args.blind_verdict, strict=True)
            ]
            base_hn = (
                json.loads(Path(args.hard_neg_manifest).read_text(encoding="utf-8"))
                if args.hard_neg_manifest is not None
                else []
            )
            hardneg_specs_manifest, hard_neg_split_audit = load_multi_pack_blind_hard_negatives(
                blind_pairs,
                base_entries=base_hn,
                val_meshes=explicit_hn_val_meshes,
                val_frac=hn_val_frac,
                excluded_scrolls=excluded_hn_scrolls,
                excluded_patches=excluded_patches,
            )
        else:
            raw_hn_manifest = (
                json.loads(Path(args.hard_neg_manifest).read_text(encoding="utf-8"))
                if args.hard_neg_manifest is not None
                else copy.deepcopy(DEFAULT_WAVE1_HARD_NEGATIVES)
            )
            excluded_train_by_scroll: list[str] = []
            hardneg_specs_manifest = []
            for entry in raw_hn_manifest:
                skey = sb.scroll_key(str(entry.get("scroll", "")))
                if str(entry.get("split", "train")) == "train" and skey in excluded_hn_keys:
                    excluded_train_by_scroll.append(str(entry.get("source_id") or entry.get("mesh") or ""))
                    continue
                hardneg_specs_manifest.append(entry)
            if explicit_hn_val_meshes:
                hard_neg_split_audit = assign_mesh_disjoint_hardneg_splits(
                    hardneg_specs_manifest,
                    val_meshes=explicit_hn_val_meshes,
                    val_frac=hn_val_frac,
                    excluded_patches=excluded_patches,
                )
            else:
                hard_neg_split_audit = validate_hardneg_split_disjointness(
                    hardneg_specs_manifest, excluded_patches=excluded_patches
                )
            hard_neg_split_audit["blind_packs_ingested"] = []
            hard_neg_split_audit["excluded_patch_patterns"] = sorted(
                {*PROTECTED_LEAD_PATCH_PATTERNS.keys(), *excluded_patches}
            )
            hard_neg_split_audit["excluded_train_windows_by_scroll"] = sorted(excluded_train_by_scroll)

        # Enforce hard >= 3.0 mm 3D KD-tree spatial exclusion BEFORE loading stacks or training!
        hard_neg_3d_distance_audit = enforce_hardneg_3d_exclusion(
            hardneg_specs_manifest,
            protected_meshes_dirs,
            min_distance_mm=min_hardneg_distance_mm,
            hard_neg_meshes_dir=hard_neg_meshes_dir,
            data_root=args.data_root,
        )

        tr_labeled, va_labeled = [], []
        for spec in labeled_specs_manifest:
            split = str(spec.get("split", "train"))
            is_native = str(spec.get("label_registration", "native")).lower() == "native"
            allow_train = (not args.native_labels_only) or is_native
            role_train = (split in ("train", "spatial_validation_mask")) and allow_train
            role_val = split in ("val", "spatial_validation_mask")
            if not (role_train or role_val):
                continue
            t_vol, v_vol = _load_or_cache_labeled_segment(
                spec,
                cache_dir=cache_dir,
                role_train=role_train,
                role_val=role_val,
            )
            if t_vol is not None:
                tr_labeled.append(t_vol)
            if v_vol is not None:
                va_labeled.append(v_vol)

        tr_hardneg, va_hardneg = load_hard_negative_windows(
            hardneg_specs_manifest,
            data_root=args.data_root,
            cache_dir=cache_dir,
            hard_neg_stacks_dir=args.hard_neg_stacks_dir,
            hard_neg_meshes_dir=hard_neg_meshes_dir,
            excluded_scrolls=excluded_hn_scrolls,
            excluded_patches=excluded_patches,
        )

    if args.synthetic_smoke:
        hard_neg_3d_distance_audit = enforce_hardneg_3d_exclusion(
            hardneg_specs_manifest,
            protected_meshes_dirs,
            min_distance_mm=min_hardneg_distance_mm,
            hard_neg_meshes_dir=hard_neg_meshes_dir,
            data_root=args.data_root,
        )

    if not tr_labeled:
        raise TrainingGuardError("no labeled training segments resolved")

    labeled_train_scrolls = sorted({v.scroll for v in tr_labeled})
    labeled_scroll_sampling_probs = resolve_scroll_sample_probs(labeled_train_scrolls, scroll_sample_weights)

    reg_by_id = {str(spec["id"]): str(spec.get("label_registration", "unknown")) for spec in labeled_specs_manifest if "id" in spec}
    spec_by_id = {str(spec["id"]): spec for spec in labeled_specs_manifest if "id" in spec}

    def _spec_field(seg_id: str, field: str, default: Any) -> Any:
        base_id = seg_id.rsplit(":", 1)[0] if ":" in seg_id else seg_id
        spec = spec_by_id.get(seg_id) or spec_by_id.get(base_id) or {}
        return spec.get(field, default)

    dataset_manifest = {
        "synthetic_smoke": bool(args.synthetic_smoke),
        "native_labels_only": bool(args.native_labels_only),
        "positive_train_segments": [
            {
                "id": v.seg_id,
                "scroll": v.scroll,
                "pixel_size_um": v.pixel_size_um,
                "scan_type": v.scan_type,
                "label_registration": _label_registration_for(v.seg_id, reg_by_id),
                "z_pool_factor": int(_spec_field(v.seg_id, "z_pool_factor", 1)),
                "label_shift_yx": list(_spec_field(v.seg_id, "label_shift_yx", [0, 0])),
            }
            for v in tr_labeled
        ],
        "positive_val_segments": [
            {
                "id": v.seg_id,
                "scroll": v.scroll,
                "pixel_size_um": v.pixel_size_um,
                "scan_type": v.scan_type,
                "label_registration": _label_registration_for(v.seg_id, reg_by_id),
                "z_pool_factor": int(_spec_field(v.seg_id, "z_pool_factor", 1)),
                "label_shift_yx": list(_spec_field(v.seg_id, "label_shift_yx", [0, 0])),
            }
            for v in va_labeled
        ],
        "hard_neg_train_windows": [
            {
                "source_id": w.source_id,
                "scroll": w.scroll,
                "mesh": w.mesh,
                "row": w.row,
                "col": w.col,
                "window_px": w.window_px,
                "polarity": w.polarity,
            }
            for w in tr_hardneg
        ],
        "hard_neg_val_windows": [
            {
                "source_id": w.source_id,
                "scroll": w.scroll,
                "mesh": w.mesh,
                "row": w.row,
                "col": w.col,
                "window_px": w.window_px,
                "polarity": w.polarity,
            }
            for w in va_hardneg
        ],
        "hard_neg_split_audit": hard_neg_split_audit,
        "hard_neg_3d_distance_audit": hard_neg_3d_distance_audit,
        "min_hardneg_distance_mm": min_hardneg_distance_mm,
        "excluded_hardneg_scrolls": sorted(excluded_hn_scrolls),
        "excluded_patches": list(excluded_patches),
    }
    dataset_manifest_sha256 = _canonical_sha256(dataset_manifest)

    canonical_z_offsets_audit: dict[str, int] = {}
    v8in_scroll_norm_stats_audit: dict[str, dict[str, float]] = {}
    if canonical_z_center or v8in_scroll_norm:
        v8_clip = int(getattr(model, "clip_max", 200))
        v8_depth = int(getattr(model, "in_depth", 24))
        for vol in (*tr_labeled, *va_labeled):
            if canonical_z_center:
                vol.canonical_z_offset = compute_canonical_z_peak_offset(
                    vol.stack, vol.valid, target_offset=canonical_z_target_offset, max_applied_shift=2
                )
                canonical_z_offsets_audit[f"labeled:{vol.seg_id}"] = int(vol.canonical_z_offset)
            if v8in_scroll_norm:
                mu_v, sd_v = compute_v8in_scroll_norm_stats(
                    vol.stack, vol.valid, clip_max=v8_clip, in_depth=v8_depth
                )
                vol.v8in_ref_mean = mu_v
                vol.v8in_ref_std = sd_v
                v8in_scroll_norm_stats_audit[f"labeled:{vol.seg_id}"] = {
                    "mean": round(mu_v, 6),
                    "std": round(sd_v, 6),
                    "eff_std": round(max(sd_v, v8in_scroll_norm_sd_floor), 6),
                }
        for win in (*tr_hardneg, *va_hardneg):
            w_st = win.stack[::-1] if win.polarity == "rev" else win.stack
            if canonical_z_center:
                win.canonical_z_offset = compute_canonical_z_peak_offset(
                    w_st, win.valid, target_offset=canonical_z_target_offset, max_applied_shift=2
                )
                canonical_z_offsets_audit[f"hn:{win.source_id}"] = int(win.canonical_z_offset)
            if v8in_scroll_norm:
                mu_w, sd_w = compute_v8in_scroll_norm_stats(
                    w_st, win.valid, clip_max=v8_clip, in_depth=v8_depth
                )
                win.v8in_ref_mean = mu_w
                win.v8in_ref_std = sd_w
                v8in_scroll_norm_stats_audit[f"hn:{win.source_id}"] = {
                    "mean": round(mu_w, 6),
                    "std": round(sd_w, 6),
                    "eff_std": round(max(sd_w, v8in_scroll_norm_sd_floor), 6),
                }

    # 3. Optimizer, AMP, EMA, augmentation & loss configs
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if arch == m3.MODEL_TYPE_COUPLED_H1:
        local_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("local.")]
        context_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("local.")]
        opt_param_groups: list[dict[str, Any]] = []
        if context_params:
            opt_param_groups.append({"params": context_params, "lr": float(args.lr), "base_lr": float(args.lr), "name": "context"})
        if local_params:
            opt_param_groups.append({"params": local_params, "lr": float(h1_lr_local), "base_lr": float(h1_lr_local), "name": "local"})
    else:
        opt_param_groups = [{"params": trainable_params, "lr": float(args.lr), "base_lr": float(args.lr), "name": "all"}]

    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(opt_param_groups, lr=float(args.lr), weight_decay=float(args.weight_decay))
    else:
        optimizer = torch.optim.SGD(
            opt_param_groups,
            lr=float(args.lr),
            momentum=float(args.momentum),
            weight_decay=float(args.weight_decay),
            nesterov=True,
        )

    bf16_ok = detect_native_bf16_support(use_cuda)
    amp_enabled, resolved_amp, use_grad_scaler = resolve_amp_runtime(
        args.amp, use_cuda=use_cuda, bf16_supported=bf16_ok
    )
    amp_dtype = torch.bfloat16 if resolved_amp == "bf16" else (torch.float16 if resolved_amp == "fp16" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if use_cuda else None

    use_slim_dinovol_ema = bool(
        arch == m3.MODEL_TYPE_DINOVOL_FULL3D
        and getattr(model, "dinovol_config", None) is not None
        and model.dinovol_config.freeze_backbone
        and dinovol_backbone_path is not None
    )
    ema_state: dict[str, Any] | None = (
        {
            k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
            for k, v in model.state_dict().items()
            if (not use_slim_dinovol_ema) or (not m3.is_dinovol_frozen_base_key(k))
        }
        if ema_decay > 0.0
        else None
    )

    z_jitter_max, z_jitter_prob = resolve_z_jitter_config(
        getattr(args, "z_jitter", None),
        getattr(args, "z_jitter_max", None),
        float(getattr(args, "z_jitter_prob", 1.0)),
    )
    scan_transfer_prob = float(getattr(args, "scan_transfer_prob", 0.0))
    scan_transfer_skip_native = not (
        bool(getattr(args, "no_scan_transfer_skip_native", False))
        or bool(getattr(args, "scan_transfer_apply_all", False))
    )
    native_psf_blur_prob = float(getattr(args, "native_psf_blur_prob", 0.0))
    input_norm_mode = "v8in_clip200" if loaded_init.get("family") == "v8in" else "robust_mad"
    aug_cfg = AugConfig(
        patch_size=patch_size,
        input_depth=int(loaded_init["depth"]),
        scale_min_um=float(args.scale_min_um),
        scale_max_um=float(args.scale_max_um),
        scale_prob=float(args.scale_prob),
        rot_deg=float(args.rot_deg),
        shear_deg=float(args.shear_deg),
        z_jitter=z_jitter_max,
        z_jitter_prob=z_jitter_prob,
        z_snap_prob=float(args.z_snap_prob),
        scan_transfer_prob=scan_transfer_prob,
        scan_transfer_kernel=str(getattr(args, "scan_transfer_kernel", "builtin:pooled_to_native_pherc0814")),
        scan_transfer_noise_amp=float(getattr(args, "scan_transfer_noise_amp", 0.5)),
        scan_transfer_sigma_xy=float(getattr(args, "scan_transfer_sigma_xy", 4.0)),
        scan_transfer_sigma_z=float(getattr(args, "scan_transfer_sigma_z", 1.5)),
        scan_transfer_skip_native=scan_transfer_skip_native,
        native_psf_blur_prob=native_psf_blur_prob,
        native_psf_sigma_z=float(getattr(args, "native_psf_sigma_z", 0.8)),
        native_psf_sigma_xy=float(getattr(args, "native_psf_sigma_xy", 0.6)),
        native_psf_noise_amp=float(getattr(args, "native_psf_noise_amp", 0.25)),
        z_resample_order=int(getattr(args, "z_resample_order", 1)),
        norm_mode=input_norm_mode,
        pos_boundary_ignore_px=pos_boundary_ignore_px,
        canonical_z_center=canonical_z_center,
    )
    loss_cfg = LossConfig(
        loss_mode=str(getattr(args, "loss_mode", "bce_dice")),
        bce_label_smoothing=float(args.bce_label_smoothing),
        dice_weight=float(args.dice_weight),
        dynamic_bg_weight=float(getattr(args, "dynamic_bg_weight", 0.0)),
        ring_neg_weight=float(getattr(args, "ring_neg_weight", 0.0)),
        brier_alpha=float(getattr(args, "brier_alpha", 7.0)),
        brier_rho=float(getattr(args, "brier_rho", 0.96)),
        brier_y_lo=float(getattr(args, "brier_y_lo", 0.25)),
        brier_y_hi=float(getattr(args, "brier_y_hi", 0.82)),
        brier_w_blank=float(getattr(args, "brier_w_blank", 1.0 / 6.0)),
        brier_pi_u_cap=float(getattr(args, "brier_pi_u_cap", 0.55)),
        brier_pi_tot_cap=float(getattr(args, "brier_pi_tot_cap", 0.65)),
        brier_centerline_px=int(getattr(args, "brier_centerline_px", 3)),
        brier_blank_margin_px=int(getattr(args, "brier_blank_margin_px", 16)),
        brier_loss_weight=float(getattr(args, "brier_loss_weight", 1.0)),
        hybrid_bce_weight=float(getattr(args, "hybrid_bce_weight", 0.25)),
        align_nnpu_targets=not bool(getattr(args, "no_align_nnpu_targets", False)),
        hard_neg_weight=float(args.hard_neg_weight),
        hard_neg_ohem_frac=float(args.hard_neg_ohem_frac),
        hard_neg_target=float(args.hard_neg_target),
        rev_suppression_weight=float(args.rev_suppression_weight),
        rev_target=float(args.rev_target),
        polarity_margin_weight=float(args.polarity_margin_weight),
        polarity_margin=float(args.polarity_margin),
        aux_fiber_weight=aux_fiber_weight,
        l2sp_weight=effective_l2sp_weight,
    )

    scan_transfer_op: ScanTransfer | None = None
    scan_transfer_warning: str | None = None
    if aug_cfg.scan_transfer_prob > 0.0:
        n_eligible_vols = sum(
            1 for v in tr_labeled if (not aug_cfg.scan_transfer_skip_native) or (str(v.scan_type).lower() != "native9")
        )
        if n_eligible_vols == 0:
            scan_transfer_warning = (
                "WARNING: scan_transfer_prob > 0 but 0 training segments are eligible "
                "(all segments are scan_type='native9' with scan_transfer_skip_native=True). "
                "Pass --scan-transfer-apply-all, --pooled-donor-manifest, or --native-psf-blur-prob > 0."
            )
            print(f"[aug] {scan_transfer_warning}", flush=True)
        st_gen = torch.Generator(device=device_str)
        st_gen.manual_seed(int(args.seed) + 1009)
        scan_transfer_op = ScanTransfer(
            load_scan_transfer_kernel(aug_cfg.scan_transfer_kernel),
            probability=aug_cfg.scan_transfer_prob,
            noise_amplitude=aug_cfg.scan_transfer_noise_amp,
            noise_sigma_xy=aug_cfg.scan_transfer_sigma_xy,
            noise_sigma_z=aug_cfg.scan_transfer_sigma_z,
            device=device,
            generator=st_gen,
        )

    native_psf_op: Native3DPSFBlur | None = None
    if aug_cfg.native_psf_blur_prob > 0.0:
        psf_gen = torch.Generator(device=device_str)
        psf_gen.manual_seed(int(args.seed) + 2027)
        native_psf_op = Native3DPSFBlur(
            probability=aug_cfg.native_psf_blur_prob,
            max_sigma_z=aug_cfg.native_psf_sigma_z,
            max_sigma_xy=aug_cfg.native_psf_sigma_xy,
            noise_amplitude=aug_cfg.native_psf_noise_amp,
            device=device,
            generator=psf_gen,
        )

    use_pu_masks = loss_cfg.loss_mode in {"brier_nnpu", "hybrid_nnpu"}
    use_ring_masks = loss_cfg.ring_neg_weight > 0.0
    use_aux_fiber = loss_cfg.aux_fiber_weight > 0.0
    use_coupled_h1 = arch == m3.MODEL_TYPE_COUPLED_H1
    use_h1_alt_context = bool(use_coupled_h1 and (h1_alt_context_weight > 0.0 or h1_consistency_weight > 0.0))
    use_hn = bool(tr_hardneg) and hn_batch_size > 0 and (loss_cfg.hard_neg_weight > 0.0 or use_pu_masks)
    num_workers = int(getattr(args, "num_workers", 0))
    if num_workers < 0:
        raise TrainingGuardError(f"--num-workers must be >= 0, got {num_workers!r}")
    scan_transfer_eligible_samples = 0
    scan_transfer_applied_samples = 0
    native_psf_blur_applied_samples = 0

    rng = np.random.default_rng(int(args.seed))
    step_seeds = [int(rng.integers(0, 2**63 - 1)) for _ in range(steps)]
    history: list[dict[str, Any]] = []
    periodic_evals: list[dict[str, Any]] = []
    periodic_checkpoints: list[dict[str, Any]] = []
    labeled_scroll_draw_counts: dict[str, int] = {}
    hardneg_scroll_draw_counts: dict[str, int] = {}
    amp_overflow_skips = 0
    consecutive_overflows = 0
    max_consecutive_overflows_seen = 0
    loss_cfg_pos = (
        LossConfig(**{**asdict(loss_cfg), "hard_neg_weight": 0.0, "rev_suppression_weight": 0.0})
        if grad_project_hn
        else loss_cfg
    )
    grad_proj_cos_before_vals: list[float] = []
    grad_proj_cos_after_vals: list[float] = []
    grad_proj_projected_steps = 0
    grad_proj_clipped_steps = 0
    grad_proj_total_steps = 0
    model.train()
    if freeze_bn_stats:
        bn_layers_frozen_count = freeze_batchnorm_stats(model)

    with ExitStack() as pool_stack:
        sample_pool: ThreadPoolExecutor | None = None
        prefetch_pool: ThreadPoolExecutor | None = None
        if num_workers > 0:
            sample_pool = pool_stack.enter_context(ThreadPoolExecutor(max_workers=num_workers))
            prefetch_pool = pool_stack.enter_context(ThreadPoolExecutor(max_workers=1))

        def _fetch_step(step_seed: int):
            return _sample_training_step_microbatches(
                tr_labeled=tr_labeled,
                tr_hardneg=tr_hardneg,
                batch_size=batch_size,
                hn_batch_size=hn_batch_size,
                grad_accum=grad_accum,
                use_hn=use_hn,
                aug_cfg=aug_cfg,
                step_rng=np.random.default_rng(step_seed),
                scroll_weights=scroll_sample_weights,
                compute_pu_masks=use_pu_masks,
                brier_centerline_px=loss_cfg.brier_centerline_px,
                brier_blank_margin_px=loss_cfg.brier_blank_margin_px,
                compute_ring_masks=use_ring_masks,
                compute_fiber_targets=use_aux_fiber,
                sample_blank_donors=use_h1_alt_context,
                executor=sample_pool,
            )

        next_step_future = prefetch_pool.submit(_fetch_step, step_seeds[0]) if (prefetch_pool is not None and steps > 0) else None

        for step in range(steps):
            if next_step_future is not None:
                micro_batches, lbl_delta, hn_delta = next_step_future.result()
                next_step_future = (
                    prefetch_pool.submit(_fetch_step, step_seeds[step + 1])
                    if (prefetch_pool is not None and step + 1 < steps)
                    else None
                )
            else:
                micro_batches, lbl_delta, hn_delta = _fetch_step(step_seeds[step])

            for sk, cnt in lbl_delta.items():
                labeled_scroll_draw_counts[sk] = labeled_scroll_draw_counts.get(sk, 0) + cnt
            for sk, cnt in hn_delta.items():
                hardneg_scroll_draw_counts[sk] = hardneg_scroll_draw_counts.get(sk, 0) + cnt

            lr_mult = _lr_multiplier(step, steps, warmup_steps, float(args.min_lr_ratio))
            lr_now = float(args.lr) * lr_mult
            for group in optimizer.param_groups:
                group["lr"] = float(group.get("base_lr", args.lr)) * lr_mult
            optimizer.zero_grad(set_to_none=True)

            step_parts: dict[str, float] = {}
            pos_grad_accum: list[Any | None] | None = ([None] * len(trainable_params)) if grad_project_hn else None
            neg_grad_accum: list[Any | None] | None = ([None] * len(trainable_params)) if grad_project_hn else None

            for sup_batch, hn_batch in micro_batches:
                x_sup = torch.from_numpy(sup_batch["image"]).to(device, non_blocking=use_cuda)
                x_donor = (
                    torch.from_numpy(sup_batch["blank_donor_image"]).to(device, non_blocking=use_cuda)
                    if (use_h1_alt_context and "blank_donor_image" in sup_batch)
                    else None
                )
                if scan_transfer_op is not None:
                    is_native = sup_batch["is_native"]
                    elig_np = (~is_native) if aug_cfg.scan_transfer_skip_native else np.ones_like(is_native, dtype=bool)
                    elig_t = torch.from_numpy(elig_np).to(device)
                    scan_transfer_eligible_samples += int(elig_np.sum())
                    x_sup = scan_transfer_op(x_sup, eligible=elig_t)
                    scan_transfer_applied_samples += int(scan_transfer_op.last_applied_count)
                    if x_donor is not None:
                        x_donor = scan_transfer_op(x_donor, eligible=elig_t)
                if native_psf_op is not None:
                    x_sup = native_psf_op(x_sup)
                    native_psf_blur_applied_samples += int(native_psf_op.last_applied_count)
                    if x_donor is not None:
                        x_donor = native_psf_op(x_donor)
                if input_norm_mode == "v8in_clip200" and (scan_transfer_op is not None or native_psf_op is not None):
                    x_sup = x_sup.clamp(0.0, 200.0 / 255.0)
                x_sup_alt = (
                    build_protected_core_alt_context(
                        x_sup, x_donor, core_size=h1_core_size, feather_px=h1_feather_px
                    )
                    if x_donor is not None
                    else None
                )
                y_ink = torch.from_numpy(sup_batch["ink"]).to(device, non_blocking=use_cuda)
                y_sup = torch.from_numpy(sup_batch["supervision"]).to(device, non_blocking=use_cuda)
                y_val = (
                    torch.from_numpy(sup_batch["valid"]).to(device, non_blocking=use_cuda)
                    if use_aux_fiber
                    else None
                )
                y_cline = (
                    torch.from_numpy(sup_batch["centerline"]).to(device, non_blocking=use_cuda)
                    if use_pu_masks
                    else None
                )
                y_cblank = (
                    torch.from_numpy(sup_batch["certain_blank"]).to(device, non_blocking=use_cuda)
                    if use_pu_masks
                    else None
                )
                y_ring = (
                    torch.from_numpy(sup_batch["ring_neg"]).to(device, non_blocking=use_cuda)
                    if use_ring_masks
                    else None
                )
                y_fiber = (
                    torch.from_numpy(sup_batch["aux_fiber"]).to(device, non_blocking=use_cuda)
                    if use_aux_fiber
                    else None
                )

                sup_ref_mu = (
                    torch.from_numpy(sup_batch["v8in_ref_mean"]).to(device, non_blocking=use_cuda)
                    if v8in_scroll_norm
                    else None
                )
                sup_ref_sd = (
                    torch.from_numpy(sup_batch["v8in_ref_std"]).to(device, non_blocking=use_cuda)
                    if v8in_scroll_norm
                    else None
                )

                if hn_batch is not None:
                    x_hn = torch.from_numpy(hn_batch["image"]).to(device, non_blocking=use_cuda)
                    m_hn = torch.from_numpy(hn_batch["valid"]).to(device, non_blocking=use_cuda)
                    hn_ref_mu = (
                        torch.from_numpy(hn_batch["v8in_ref_mean"]).to(device, non_blocking=use_cuda)
                        if v8in_scroll_norm
                        else None
                    )
                    hn_ref_sd = (
                        torch.from_numpy(hn_batch["v8in_ref_std"]).to(device, non_blocking=use_cuda)
                        if v8in_scroll_norm
                        else None
                    )
                else:
                    x_hn = m_hn = hn_ref_mu = hn_ref_sd = None

                amp_ctx = torch.autocast("cuda", dtype=amp_dtype) if amp_enabled else nullcontext()
                if use_coupled_h1 and grad_project_hn:
                    assert pos_grad_accum is not None and neg_grad_accum is not None
                    # Sub-pass A: Coupled H1 central-core supervision + blank-surround X' reuse of `a` (un-detached!)
                    with amp_ctx:
                        h1_out = model(x_sup, return_branches=True, center_only=True)
                        z_sup = h1_out["logits"]
                        a_sup = h1_out["local_logits"]
                        b_sup = h1_out["context_logits"]
                        if x_sup_alt is not None:
                            bc_alt = m3.coupled_h1_center_crop(model.forward_context(x_sup_alt), h1_core_size).float()
                            z_sup_alt = m3.coupled_h1_fuse_logits(a_sup, bc_alt)
                        else:
                            bc_alt = z_sup_alt = None
                        logits_sup_rev_pos = (
                            model(torch.flip(x_sup, dims=[2]), center_only=True)
                            if (loss_cfg.polarity_margin_weight > 0.0 and not h1_decouple_branches)
                            else None
                        )
                        loss_pos, parts = compute_coupled_h1_supervised_loss(
                            z_fused=z_sup,
                            z_local=a_sup,
                            z_context=b_sup,
                            ink_target=y_ink,
                            sup_mask=y_sup,
                            z_alt=z_sup_alt,
                            z_context_alt=bc_alt,
                            logits_sup_rev=logits_sup_rev_pos,
                            ring_neg_mask=y_ring,
                            model=model,
                            init_params=init_params_dev,
                            cfg=loss_cfg_pos,
                            aux_branch_weight=h1_aux_branch_weight,
                            alt_context_weight=h1_alt_context_weight,
                            consistency_weight=h1_consistency_weight,
                            decouple_branches=h1_decouple_branches,
                        )
                        scaled_pos = loss_pos / float(grad_accum)
                    if scaler is not None and use_grad_scaler:
                        scaler.scale(scaled_pos).backward()
                    else:
                        scaled_pos.backward()
                    for pi, p in enumerate(trainable_params):
                        if p.grad is not None:
                            gf = p.grad.detach().float()
                            pos_grad_accum[pi] = gf.clone() if pos_grad_accum[pi] is None else (pos_grad_accum[pi] + gf)
                    optimizer.zero_grad(set_to_none=True)

                    # Sub-pass B: PCGrad negative suppression on full-tile HN + rev
                    want_neg_hn = x_hn is not None and float(loss_cfg.hard_neg_weight) > 0.0
                    want_neg_rev = float(loss_cfg.rev_suppression_weight) > 0.0
                    if want_neg_hn or want_neg_rev:
                        with amp_ctx:
                            logits_sup_rev_neg = (
                                model(torch.flip(x_sup, dims=[2]), center_only=True) if want_neg_rev else None
                            )
                            hn_branches = (
                                model(x_hn, return_branches=True, center_only=False)
                                if (x_hn is not None and want_neg_hn)
                                else None
                            )
                            logits_hn_rev = (
                                model(torch.flip(x_hn, dims=[2]), center_only=False)
                                if (x_hn is not None and want_neg_rev)
                                else None
                            )
                            loss_neg, neg_parts = compute_coupled_h1_negative_loss(
                                sup_mask_core=m3.coupled_h1_center_crop(y_sup, h1_core_size),
                                logits_sup_rev_core=logits_sup_rev_neg,
                                hn_branches=hn_branches,
                                hn_valid_mask=m_hn,
                                logits_hn_rev=logits_hn_rev,
                                cfg=loss_cfg,
                                decouple_branches=h1_decouple_branches,
                            )
                        if loss_neg is not None:
                            scaled_neg = loss_neg / float(grad_accum)
                            if scaler is not None and use_grad_scaler:
                                scaler.scale(scaled_neg).backward()
                            else:
                                scaled_neg.backward()
                            for pi, p in enumerate(trainable_params):
                                if p.grad is not None:
                                    gf = p.grad.detach().float()
                                    neg_grad_accum[pi] = gf.clone() if neg_grad_accum[pi] is None else (neg_grad_accum[pi] + gf)
                            optimizer.zero_grad(set_to_none=True)
                            parts["loss_hardneg"] = neg_parts["loss_hardneg"]
                            parts["loss_rev"] = neg_parts["loss_rev"]
                            parts["loss_total"] = float(parts["loss_total"] + float(loss_neg.detach().item()))
                elif use_coupled_h1:
                    with amp_ctx:
                        h1_out = model(x_sup, return_branches=True, center_only=True)
                        z_sup = h1_out["logits"]
                        a_sup = h1_out["local_logits"]
                        b_sup = h1_out["context_logits"]
                        if x_sup_alt is not None:
                            bc_alt = m3.coupled_h1_center_crop(model.forward_context(x_sup_alt), h1_core_size).float()
                            z_sup_alt = m3.coupled_h1_fuse_logits(a_sup, bc_alt)
                        else:
                            bc_alt = z_sup_alt = None
                        need_sup_rev = (loss_cfg.rev_suppression_weight > 0.0) or (
                            loss_cfg.polarity_margin_weight > 0.0 and not h1_decouple_branches
                        )
                        logits_sup_rev = model(torch.flip(x_sup, dims=[2]), center_only=True) if need_sup_rev else None
                        loss_sup, parts = compute_coupled_h1_supervised_loss(
                            z_fused=z_sup,
                            z_local=a_sup,
                            z_context=b_sup,
                            ink_target=y_ink,
                            sup_mask=y_sup,
                            z_alt=z_sup_alt,
                            z_context_alt=bc_alt,
                            logits_sup_rev=logits_sup_rev if not h1_decouple_branches else None,
                            ring_neg_mask=y_ring,
                            model=model,
                            init_params=init_params_dev,
                            cfg=LossConfig(**{**asdict(loss_cfg), "hard_neg_weight": 0.0, "rev_suppression_weight": 0.0}),
                            aux_branch_weight=h1_aux_branch_weight,
                            alt_context_weight=h1_alt_context_weight,
                            consistency_weight=h1_consistency_weight,
                            decouple_branches=h1_decouple_branches,
                        )
                        hn_branches = (
                            model(x_hn, return_branches=True, center_only=False)
                            if (x_hn is not None and float(loss_cfg.hard_neg_weight) > 0.0)
                            else None
                        )
                        logits_hn_rev = (
                            model(torch.flip(x_hn, dims=[2]), center_only=False)
                            if (x_hn is not None and float(loss_cfg.rev_suppression_weight) > 0.0)
                            else None
                        )
                        loss_neg, neg_parts = compute_coupled_h1_negative_loss(
                            sup_mask_core=m3.coupled_h1_center_crop(y_sup, h1_core_size),
                            logits_sup_rev_core=logits_sup_rev if float(loss_cfg.rev_suppression_weight) > 0.0 else None,
                            hn_branches=hn_branches,
                            hn_valid_mask=m_hn,
                            logits_hn_rev=logits_hn_rev,
                            cfg=loss_cfg,
                            decouple_branches=h1_decouple_branches,
                        )
                        total_loss = loss_sup if loss_neg is None else (loss_sup + loss_neg)
                        parts["loss_hardneg"] = neg_parts["loss_hardneg"]
                        parts["loss_rev"] = neg_parts["loss_rev"]
                        parts["loss_total"] = float(total_loss.detach().item())
                        scaled_loss = total_loss / float(grad_accum)
                    if scaler is not None and use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                elif grad_project_hn:
                    assert pos_grad_accum is not None and neg_grad_accum is not None
                    # Sub-pass A: Supervised positive/blank (+ polarity margin + aux fiber + L2-SP)
                    with amp_ctx, v8in_scroll_norm_context(model, sup_ref_mu, sup_ref_sd):
                        if use_aux_fiber:
                            aux_sup = model(x_sup, return_aux=True)
                            logits_sup_fwd = aux_sup["logits"]
                            aux_fiber_logits = aux_sup["fiber_logits"]
                        else:
                            logits_sup_fwd = model(x_sup)
                            aux_fiber_logits = None
                        logits_sup_rev_pos = (
                            model(torch.flip(x_sup, dims=[2]))
                            if loss_cfg.polarity_margin_weight > 0.0
                            else None
                        )
                        loss_pos, parts = compute_composite_loss(
                            logits_sup_fwd,
                            y_ink,
                            y_sup,
                            logits_sup_rev=logits_sup_rev_pos,
                            logits_hn_fwd=None,
                            hn_valid_mask=None,
                            logits_hn_rev=None,
                            centerline_target=y_cline,
                            certain_blank_mask=y_cblank,
                            ring_neg_mask=y_ring,
                            aux_fiber_logits=aux_fiber_logits,
                            aux_fiber_target=y_fiber,
                            valid_mask=y_val,
                            model=model,
                            init_params=init_params_dev,
                            cfg=loss_cfg_pos,
                        )
                        scaled_pos = loss_pos / float(grad_accum)
                    if scaler is not None and use_grad_scaler:
                        scaler.scale(scaled_pos).backward()
                    else:
                        scaled_pos.backward()
                    for pi, p in enumerate(trainable_params):
                        if p.grad is not None:
                            gf = p.grad.detach().float()
                            pos_grad_accum[pi] = gf.clone() if pos_grad_accum[pi] is None else (pos_grad_accum[pi] + gf)
                    optimizer.zero_grad(set_to_none=True)

                    # Sub-pass B: Negative suppression (HN OHEM+mean BCE + reversed-Z suppression; ZERO Dice on HN!)
                    want_neg_hn = x_hn is not None and float(loss_cfg.hard_neg_weight) > 0.0
                    want_neg_rev = float(loss_cfg.rev_suppression_weight) > 0.0
                    if want_neg_hn or want_neg_rev:
                        with amp_ctx:
                            if want_neg_rev:
                                with v8in_scroll_norm_context(model, sup_ref_mu, sup_ref_sd):
                                    logits_sup_rev_neg = model(torch.flip(x_sup, dims=[2]))
                            else:
                                logits_sup_rev_neg = None
                            if x_hn is not None and (want_neg_hn or want_neg_rev):
                                with v8in_scroll_norm_context(model, hn_ref_mu, hn_ref_sd):
                                    logits_hn_fwd = model(x_hn) if want_neg_hn else None
                                    logits_hn_rev = model(torch.flip(x_hn, dims=[2])) if want_neg_rev else None
                            else:
                                logits_hn_fwd = logits_hn_rev = None
                            loss_neg, neg_parts = compute_negative_suppression_loss(
                                sup_mask=y_sup,
                                logits_sup_rev=logits_sup_rev_neg,
                                logits_hn_fwd=logits_hn_fwd,
                                hn_valid_mask=m_hn,
                                logits_hn_rev=logits_hn_rev,
                                cfg=loss_cfg,
                            )
                        if loss_neg is not None:
                            scaled_neg = loss_neg / float(grad_accum)
                            if scaler is not None and use_grad_scaler:
                                scaler.scale(scaled_neg).backward()
                            else:
                                scaled_neg.backward()
                            for pi, p in enumerate(trainable_params):
                                if p.grad is not None:
                                    gf = p.grad.detach().float()
                                    neg_grad_accum[pi] = gf.clone() if neg_grad_accum[pi] is None else (neg_grad_accum[pi] + gf)
                            optimizer.zero_grad(set_to_none=True)
                            parts["loss_hardneg"] = neg_parts["loss_hardneg"]
                            parts["loss_rev"] = neg_parts["loss_rev"]
                            parts["loss_total"] = float(parts["loss_total"] + float(loss_neg.detach().item()))
                else:
                    with amp_ctx:
                        with v8in_scroll_norm_context(model, sup_ref_mu, sup_ref_sd):
                            if use_aux_fiber:
                                aux_sup = model(x_sup, return_aux=True)
                                logits_sup_fwd = aux_sup["logits"]
                                aux_fiber_logits = aux_sup["fiber_logits"]
                            else:
                                logits_sup_fwd = model(x_sup)
                                aux_fiber_logits = None
                            logits_sup_rev = (
                                model(torch.flip(x_sup, dims=[2]))
                                if (loss_cfg.rev_suppression_weight > 0.0 or loss_cfg.polarity_margin_weight > 0.0)
                                else None
                            )
                        with v8in_scroll_norm_context(model, hn_ref_mu, hn_ref_sd):
                            logits_hn_fwd = model(x_hn) if x_hn is not None else None
                            logits_hn_rev = (
                                model(torch.flip(x_hn, dims=[2]))
                                if (x_hn is not None and loss_cfg.rev_suppression_weight > 0.0)
                                else None
                            )
                        loss, parts = compute_composite_loss(
                            logits_sup_fwd,
                            y_ink,
                            y_sup,
                            logits_sup_rev=logits_sup_rev,
                            logits_hn_fwd=logits_hn_fwd,
                            hn_valid_mask=m_hn,
                            logits_hn_rev=logits_hn_rev,
                            centerline_target=y_cline,
                            certain_blank_mask=y_cblank,
                            ring_neg_mask=y_ring,
                            aux_fiber_logits=aux_fiber_logits,
                            aux_fiber_target=y_fiber,
                            valid_mask=y_val,
                            model=model,
                            init_params=init_params_dev,
                            cfg=loss_cfg,
                        )
                        scaled_loss = loss / float(grad_accum)

                    if scaler is not None and use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                for k, v in parts.items():
                    step_parts[k] = step_parts.get(k, 0.0) + v / float(grad_accum)

            if grad_project_hn:
                assert pos_grad_accum is not None and neg_grad_accum is not None
                proj_stats = project_conflicting_negative_gradients(
                    trainable_params,
                    pos_grad_accum,
                    neg_grad_accum,
                    hn_budget=grad_hn_budget,
                )
                pos_grad_accum = None
                neg_grad_accum = None
                if not proj_stats["nonfinite"]:
                    grad_proj_total_steps += 1
                    grad_proj_cos_before_vals.append(float(proj_stats["cos_before"]))
                    grad_proj_cos_after_vals.append(float(proj_stats["cos_after"]))
                    if proj_stats["projected"]:
                        grad_proj_projected_steps += 1
                    if proj_stats["budget_clipped"]:
                        grad_proj_clipped_steps += 1
                    step_parts["grad_cos_pos_neg"] = float(proj_stats["cos_before"])
                    step_parts["grad_projected"] = 1.0 if proj_stats["projected"] else 0.0
                    step_parts["grad_budget_clipped"] = 1.0 if proj_stats["budget_clipped"] else 0.0

            stepped, grad_norm, consecutive_overflows = step_optimizer_with_amp(
                optimizer,
                trainable_params,
                grad_clip=float(args.grad_clip),
                scaler=scaler,
                use_grad_scaler=use_grad_scaler,
                step_idx=step + 1,
                consecutive_overflows=consecutive_overflows,
            )
            if not stepped:
                amp_overflow_skips += 1
                max_consecutive_overflows_seen = max(max_consecutive_overflows_seen, consecutive_overflows)

            if stepped and ema_state is not None:
                with torch.no_grad():
                    cur_sd = model.state_dict()
                    for k, ema_val in ema_state.items():
                        if ema_val.is_floating_point():
                            ema_val.mul_(ema_decay).add_(cur_sd[k].detach().float(), alpha=1.0 - ema_decay)
                        else:
                            ema_val.copy_(cur_sd[k].detach())

            if (step + 1) % log_every == 0 or (step + 1) == steps:
                row = {
                    "step": step + 1,
                    "lr": round(lr_now, 8),
                    "stepped": stepped,
                    "grad_norm": round(grad_norm, 6) if math.isfinite(grad_norm) else None,
                    **{k: round(v, 6) for k, v in step_parts.items()},
                }
                history.append(row)
                gnorm_str = f"{grad_norm:.3f}" if math.isfinite(grad_norm) else "inf(skipped)"
                proj_str = (
                    f" cos={row['grad_cos_pos_neg']:.3f} proj={int(row.get('grad_projected', 0))}"
                    f" clip={int(row.get('grad_budget_clipped', 0))}"
                    if "grad_cos_pos_neg" in row
                    else ""
                )
                print(
                    f"[train] step {step + 1}/{steps} lr={lr_now:.2e} "
                    f"total={row['loss_total']:.4f} bce={row['loss_sup_bce']:.4f} "
                    f"dice={row['loss_sup_dice']:.4f} hn={row['loss_hardneg']:.4f} "
                    f"rev={row['loss_rev']:.4f} pol={row['loss_pol']:.4f} gnorm={gnorm_str}{proj_str}",
                    flush=True,
                )

            if eval_every > 0 and (step + 1) % eval_every == 0 and (step + 1) < steps:
                ckpt_step_path = run_dir / f"checkpoint_step{step + 1}.pth"
                step_export = _export_ckpt(
                    ckpt_step_path,
                    step_num=step + 1,
                    training_meta={
                        "run_id": run_id,
                        "arch": arch,
                        "init_checkpoint": effective_init_spec,
                        "init_checkpoint_sha256": loaded_init["sha256"],
                        "dataset_manifest_sha256": dataset_manifest_sha256,
                    },
                    ema_dict=ema_state,
                    verify_reload=False,
                )
                periodic_checkpoints.append(
                    {
                        "step": step + 1,
                        "filename": ckpt_step_path.name,
                        "path": str(ckpt_step_path),
                        "sha256": step_export["sha256"],
                        "size_bytes": step_export["size_bytes"],
                        "has_ema_model": ema_state is not None,
                    }
                )
                if not args.skip_post_eval:
                    model.eval()
                    periodic_reader = {
                        "model": model,
                        "family": loaded_init.get("family", "unet"),
                        "patch": patch_size if args.synthetic_smoke else int(loaded_init["patch"]),
                        "depth": int(loaded_init["depth"]),
                        "stride": v8in_eval_stride if loaded_init.get("family") == "v8in" else int(loaded_init.get("stride", 21)),
                        "v8in_scroll_norm": v8in_scroll_norm,
                        "v8in_scroll_norm_sd_floor": v8in_scroll_norm_sd_floor,
                        "canonical_z_center": canonical_z_center,
                        "canonical_z_target_offset": canonical_z_target_offset,
                    }
                    pe = evaluate_reader_on_suite(
                        f"step_{step + 1}",
                        periodic_reader,
                        device=device_str,
                        val_labeled=va_labeled,
                        val_hardneg=va_hardneg,
                        pherc0846b_stack_path=None,
                        pherc0846b_claim_boxes_path=None,
                        batch_size=8 if use_cuda else 4,
                        v8in_batch_size=getattr(args, "v8in_batch_size", None),
                    )
                    model.train()
                    if freeze_bn_stats:
                        bn_layers_frozen_count = freeze_batchnorm_stats(model)
                    periodic_evals.append(
                        {
                            "step": step + 1,
                            "eval_container": "model",
                            "has_ema_model": ema_state is not None,
                            "checkpoint_path": str(ckpt_step_path),
                            "checkpoint_sha256": step_export["sha256"],
                            "labeled_val_macro_auc": pe.get("labeled_val_macro_auc"),
                            "hard_neg_val": pe.get("hard_neg_val"),
                        }
                    )
                    print(
                        f"[eval] step {step + 1}/{steps} macro_auc={pe.get('labeled_val_macro_auc')} "
                        f"hn_rate@0.50={pe.get('hard_neg_val', {}).get('mean_positive_rate@0.50')} "
                        f"hn_g2_fp={pe.get('hard_neg_val', {}).get('gate2_style_false_passes')} ckpt={ckpt_step_path.name}",
                        flush=True,
                    )

    # 4. Mathematical weight-update proof (anti-silent-freeze check)
    weight_proof = compute_weight_update_proof(model, initial_cpu_state)
    if args.smoke_test and not weight_proof["all_trainable_updated"]:
        raise RuntimeError(
            f"SMOKE TEST FAILED: {len(weight_proof['unchanged_trainable_tensors'])} trainable tensors did not update: "
            f"{weight_proof['unchanged_trainable_tensors'][:5]}"
        )

    # 5. Export drop-in checkpoint + self-verify reload
    hyperparameters = {
        "arch": arch,
        "grad_checkpointing": grad_checkpointing,
        "num_workers": num_workers,
        "optimizer": args.optimizer,
        "lr": float(args.lr),
        "min_lr_ratio": float(args.min_lr_ratio),
        "weight_decay": float(args.weight_decay),
        "momentum": float(args.momentum) if args.optimizer == "sgd" else None,
        "scheduler": "linear_warmup_cosine",
        "warmup_steps": warmup_steps,
        "total_steps": steps,
        "eval_every": eval_every,
        "batch_size": batch_size,
        "hard_neg_batch_size": hn_batch_size,
        "grad_accum": grad_accum,
        "effective_labeled_batch_size": batch_size * grad_accum,
        "effective_hard_neg_batch_size": hn_batch_size * grad_accum,
        "patch_size": patch_size,
        "input_depth": int(loaded_init["depth"]),
        "grad_clip": float(args.grad_clip),
        "requested_mixed_precision": str(args.amp),
        "mixed_precision": resolved_amp,
        "native_bf16_supported": bool(bf16_ok),
        "use_grad_scaler": bool(use_grad_scaler),
        "ema_decay": ema_decay,
        "seed": int(args.seed),
        "freeze_prefixes": list(freeze_prefixes),
        "freeze_bn_stats": bool(freeze_bn_stats),
        "bn_layers_frozen_count": int(bn_layers_frozen_count),
        "input_norm_mode": input_norm_mode,
        "pos_boundary_ignore_px": int(pos_boundary_ignore_px),
        "grad_project_hn": bool(grad_project_hn),
        "grad_hn_budget": float(grad_hn_budget),
        "v8in_scroll_norm": bool(v8in_scroll_norm),
        "v8in_scroll_norm_sd_floor": float(v8in_scroll_norm_sd_floor),
        "canonical_z_center": bool(canonical_z_center),
        "canonical_z_target_offset": int(canonical_z_target_offset),
        "v8in_eval_stride": int(v8in_eval_stride),
        "pherc0009b_weight": getattr(args, "pherc0009b_weight", None),
        "scroll_sample_weights": scroll_sample_weights,
        "labeled_scroll_sampling_probs": {k: round(v, 6) for k, v in sorted(labeled_scroll_sampling_probs.items())},
        "aux_fiber_mode": aux_fiber_mode,
        "aux_fiber_channels": aux_fiber_channels,
        "dinovol": (
            loaded_init["arch"].get("dinovol")
            if arch == m3.MODEL_TYPE_DINOVOL_FULL3D and isinstance(loaded_init.get("arch"), dict)
            else None
        ),
        "coupled_h1": (
            {
                "core_size": int(h1_core_size),
                "local_widths": [int(w) for w in h1_local_widths],
                "lr_context": float(args.lr),
                "lr_local": float(h1_lr_local),
                "aux_branch_weight": float(h1_aux_branch_weight),
                "alt_context_weight": float(h1_alt_context_weight),
                "consistency_weight": float(h1_consistency_weight),
                "feather_px": int(h1_feather_px),
                "decouple_branches": bool(h1_decouple_branches),
                "warm_context_only_l2sp": bool(h1_warm_context_only),
                "context_kind": (
                    loaded_init["arch"].get("context_kind")
                    if isinstance(loaded_init.get("arch"), dict)
                    else None
                ),
            }
            if use_coupled_h1
            else None
        ),
        "loss": asdict(loss_cfg),
        "augmentation": {**asdict(aug_cfg), "z_jitter_max": aug_cfg.z_jitter},
    }

    export_path = run_dir / "final_model.pth"
    export_report = _export_ckpt(
        export_path,
        step_num=steps,
        training_meta={
            "run_id": run_id,
            "arch": arch,
            "init_checkpoint": effective_init_spec,
            "init_checkpoint_sha256": loaded_init["sha256"],
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "hyperparameters": hyperparameters,
        },
        ema_dict=ema_state,
        verify_reload=True,
    )
    if eval_every > 0 and steps % eval_every == 0:
        final_step_path = run_dir / f"checkpoint_step{steps}.pth"
        tmp_step = final_step_path.with_suffix(".pth.tmp")
        shutil.copy2(export_path, tmp_step)
        tmp_step.replace(final_step_path)
        periodic_checkpoints.append(
            {
                "step": steps,
                "filename": final_step_path.name,
                "path": str(final_step_path),
                "sha256": export_report["sha256"],
                "size_bytes": export_report["size_bytes"],
                "has_ema_model": ema_state is not None,
            }
        )

    # 6. Post-train cross-scroll evaluation (raw un-censored metrics)
    eval_comparison: dict[str, Any] = {}
    if not args.skip_post_eval:
        p0846_stack = args.pherc0846b_stack
        p0846_cb = args.pherc0846b_claim_boxes
        if p0846_cb is None and extracted_tar_dir is not None:
            tar_cb = extracted_tar_dir / "PHerc0846B_awarded_claim_boxes.json"
            if tar_cb.is_file():
                p0846_cb = tar_cb
        if p0846_stack is None and args.data_root is not None and not args.synthetic_smoke:
            cand_st = Path(args.data_root) / "cache" / "p1_stress" / "PHerc0846B_awarded_surface_stack.npy"
            cand_cb = Path(args.data_root) / "cache" / "p1_stress" / "PHerc0846B_awarded_claim_boxes.json"
            if cand_st.is_file():
                p0846_stack = cand_st
                if p0846_cb is None and cand_cb.is_file():
                    p0846_cb = cand_cb

        eval_batch = 8 if use_cuda else 4
        if loaded_init.get("family") in m3.FULL3D_MODEL_TYPES:
            trained_reader = m3.load_full3d_model(
                export_path,
                expected_sha256=export_report["sha256"],
                device=device_str,
                backbone_path=dinovol_backbone_path,
                backbone_cache_dir=cache_dir / "checkpoints",
            )
        elif loaded_init.get("family") == "v8in":
            v8_reloaded = load_v8in_checkpoint(
                export_path, device=device_str, trainable=False, expected_sha256=export_report["sha256"]
            )
            trained_reader = {
                "model": v8_reloaded,
                "family": "v8in",
                "container": "ema_model" if ema_state is not None else "model",
                "patch": int(v8_reloaded.tile_size),
                "depth": int(v8_reloaded.in_depth),
                "stride": v8in_eval_stride,
                "sha256": export_report["sha256"],
                "v8in_scroll_norm": v8in_scroll_norm,
                "v8in_scroll_norm_sd_floor": v8in_scroll_norm_sd_floor,
                "canonical_z_center": canonical_z_center,
                "canonical_z_target_offset": canonical_z_target_offset,
            }
        else:
            trained_reader = vr.load_flat_model(
                export_path, expected_sha256=export_report["sha256"], device=device_str
            )
            trained_reader["family"] = "unet"
            trained_reader["canonical_z_center"] = canonical_z_center
            trained_reader["canonical_z_target_offset"] = canonical_z_target_offset
        if args.synthetic_smoke and trained_reader.get("family") != "v8in":
            trained_reader["patch"] = patch_size
        eval_comparison["trained"] = evaluate_reader_on_suite(
            "trained",
            trained_reader,
            device=device_str,
            val_labeled=va_labeled,
            val_hardneg=va_hardneg,
            pherc0846b_stack_path=p0846_stack,
            pherc0846b_claim_boxes_path=p0846_cb,
            batch_size=eval_batch,
            v8in_batch_size=getattr(args, "v8in_batch_size", None),
        )
        if use_coupled_h1 and not h1_skip_causal_probe:
            eval_comparison["trained"]["coupled_h1_branch_diagnostics"] = evaluate_coupled_h1_branch_diagnostics(
                trained_reader,
                device=device_str,
                val_labeled=va_labeled,
                val_hardneg=va_hardneg,
                batch_size=eval_batch,
            )
            eval_comparison["trained"]["blank_surround_causal_probe"] = evaluate_blank_surround_causal_probe(
                "trained",
                trained_reader,
                device=device_str,
                val_labeled=va_labeled,
                core_size=h1_core_size,
                feather_px=h1_feather_px,
                max_crops_per_vol=4 if args.synthetic_smoke else 16,
                seed=int(args.seed),
            )
        if args.compare_baselines:
            for base_name in ("reader_v3", "argus_v3_ik_clean"):
                b_loaded = load_init_checkpoint(
                    base_name,
                    data_root=args.data_root,
                    download_dir=cache_dir / "checkpoints",
                    allow_download=bool(args.allow_download),
                    device=device_str,
                )
                if args.synthetic_smoke:
                    b_loaded["patch"] = patch_size
                eval_comparison[base_name] = evaluate_reader_on_suite(
                    base_name,
                    b_loaded,
                    device=device_str,
                    val_labeled=va_labeled,
                    val_hardneg=va_hardneg,
                    pherc0846b_stack_path=p0846_stack,
                    pherc0846b_claim_boxes_path=p0846_cb,
                    batch_size=eval_batch,
                )
        (run_dir / "eval_comparison.json").write_text(json.dumps(eval_comparison, indent=2), encoding="utf-8")

    # 7. Emit mandatory anti-silent-drift training_receipt.json + SHA256SUMS.json
    finished_utc = datetime.now(UTC).isoformat()
    receipt: dict[str, Any] = {
        "schema": "vesuvius_training_receipt_v1",
        "run_id": run_id,
        "smoke_test": bool(args.smoke_test),
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wall_seconds": round(time.perf_counter() - wall_start, 2),
        "git_commit": _git_head(),
        "environment": {
            "device": device_str,
            "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "hyperparameters": hyperparameters,
        "model_audit": {
            "arch": arch,
            "init_checkpoint": effective_init_spec,
            "init_checkpoint_path": loaded_init["checkpoint_path"],
            "init_checkpoint_sha256": loaded_init["sha256"],
            "init_checkpoint_container": loaded_init["container"],
            "init_checkpoint_aliases_ignored": loaded_init["aliases_ignored"],
            "init_checkpoint_arch": loaded_init["arch"],
            "dinovol_backbone_audit": dinovol_backbone_audit,
            "exported_checkpoint": export_report,
            "periodic_checkpoints": periodic_checkpoints,
            "parameters": param_audit,
            "weight_update_proof": weight_proof,
        },
        "dataset_manifest": {
            "manifest_sha256": dataset_manifest_sha256,
            "holdout_guards": {
                "refused_everywhere_scrolls": sorted(FORBIDDEN_EVERYWHERE_SCROLLS),
                "refused_training_scrolls": sorted(FORBIDDEN_TRAINING_SCROLLS),
                "refused_positive_anchor_scrolls": sorted(PROTECTED_ANCHOR_SCROLLS),
                "refused_rescan_volumes": sorted(FORBIDDEN_RESCAN_VOLUMES),
                "protected_lead_patch_patterns": sorted(PROTECTED_LEAD_PATCH_PATTERNS),
                "excluded_patch_patterns": list(excluded_patches),
                "excluded_hardneg_scrolls": sorted(excluded_hn_scrolls),
                "min_hardneg_distance_mm": min_hardneg_distance_mm,
                "hardneg_3d_exclusion_enabled": bool(hard_neg_3d_distance_audit.get("enabled", False)),
                "hardneg_3d_exclusion_passed": bool(hard_neg_3d_distance_audit.get("passed", True)),
                "checkpoint_firewall_patterns": sorted(
                    {*sb.FORBIDDEN_CHECKPOINT_PATTERNS, *m3.FORBIDDEN_DINOVOL_PATTERNS}
                ),
                "first_letters_positive_overlap_blocked": True,
                "guards_passed": True,
            },
            **dataset_manifest,
        },
        "training_stats": {
            "amp_overflow_skips": amp_overflow_skips,
            "max_consecutive_amp_overflows": max_consecutive_overflows_seen,
            "scan_transfer_eligible_samples": scan_transfer_eligible_samples,
            "scan_transfer_applied_samples": scan_transfer_applied_samples,
            "scan_transfer_warning": scan_transfer_warning,
            "native_psf_blur_applied_samples": native_psf_blur_applied_samples,
            "labeled_samples_by_scroll": dict(sorted(labeled_scroll_draw_counts.items())),
            "hard_neg_samples_by_scroll": dict(sorted(hardneg_scroll_draw_counts.items())),
            "canonical_z_offsets": canonical_z_offsets_audit,
            "v8in_scroll_norm_stats": v8in_scroll_norm_stats_audit,
            "grad_projection_summary": (
                {
                    "enabled": True,
                    "hn_budget": float(grad_hn_budget),
                    "steps_measured": int(grad_proj_total_steps),
                    "projected_steps": int(grad_proj_projected_steps),
                    "budget_clipped_steps": int(grad_proj_clipped_steps),
                    "projected_step_frac": round(grad_proj_projected_steps / max(1, grad_proj_total_steps), 4),
                    "budget_clipped_step_frac": round(grad_proj_clipped_steps / max(1, grad_proj_total_steps), 4),
                    "mean_cos_before": round(float(np.mean(grad_proj_cos_before_vals)), 5) if grad_proj_cos_before_vals else None,
                    "mean_cos_after": round(float(np.mean(grad_proj_cos_after_vals)), 5) if grad_proj_cos_after_vals else None,
                }
                if grad_project_hn
                else {"enabled": False}
            ),
        },
        "training_history": history,
        "periodic_evals": periodic_evals,
        "raw_metrics": eval_comparison,
    }
    receipt_path = run_dir / "training_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    sha_sums = {
        "final_model.pth": export_report["sha256"],
        **{pc["filename"]: pc["sha256"] for pc in periodic_checkpoints},
        "training_receipt.json": _sha256_file(receipt_path),
    }
    if (run_dir / "eval_comparison.json").is_file():
        sha_sums["eval_comparison.json"] = _sha256_file(run_dir / "eval_comparison.json")
    (run_dir / "SHA256SUMS.json").write_text(json.dumps(sha_sums, indent=2), encoding="utf-8")
    print(
        f"[done] run_id={run_id} wall={receipt['wall_seconds']}s "
        f"updated={weight_proof['updated_trainable_tensors']}/{weight_proof['total_trainable_tensors']} "
        f"delta_l2={weight_proof['total_param_delta_l2']} receipt={receipt_path}",
        flush=True,
    )
    return receipt


# ------------------------------------------------------------------------------------------
# Fast Colab GPU / Local CPU Head-to-Head Checkpoint Pareto Evaluation (--pareto-eval-only)
# ------------------------------------------------------------------------------------------


def parse_eval_checkpoint_specs(raw_specs: Sequence[str]) -> list[dict[str, Any]]:
    """Parse ``--eval-checkpoint`` entries of form ``NAME=SPEC`` or ``NAME=PATH::SHA256``."""
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_specs:
        text = str(raw).strip()
        if not text:
            continue
        if "=" not in text:
            raise TrainingGuardError(
                f"malformed --eval-checkpoint {text!r}; expected NAME=SPEC or NAME=PATH::SHA256"
            )
        name, rhs = text.split("=", 1)
        name = name.strip()
        rhs = rhs.strip()
        if not name or not rhs:
            raise TrainingGuardError(f"empty name or spec in --eval-checkpoint {text!r}")
        if name in seen:
            raise TrainingGuardError(f"duplicate checkpoint name {name!r} in --eval-checkpoint")
        seen.add(name)
        expected_sha: str | None = None
        if "::" in rhs:
            spec_str, sha_part = rhs.rsplit("::", 1)
            spec_str = spec_str.strip()
            expected_sha = sha_part.strip().lower()
            if len(expected_sha) != 64 or any(ch not in "0123456789abcdef" for ch in expected_sha):
                raise TrainingGuardError(f"invalid SHA-256 digest {sha_part!r} for --eval-checkpoint {name!r}")
        else:
            spec_str = rhs
        validate_checkpoint_firewall(spec_str, extra_texts=[name], expected_sha256=expected_sha)
        parsed.append({"name": name, "spec": spec_str, "expected_sha256": expected_sha})
    if not parsed:
        raise TrainingGuardError("--pareto-eval-only requires at least one --eval-checkpoint NAME=SPEC entry")
    return parsed


def parse_eval_product_specs(
    raw_specs: Sequence[str],
    available_names: set[str],
) -> list[tuple[str, str]]:
    """Parse ``--eval-product A*B`` pairs referencing evaluated model names."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_specs:
        text = str(raw).strip()
        if not text:
            continue
        if "*" not in text:
            raise TrainingGuardError(f"malformed --eval-product {text!r}; expected MODEL_A*MODEL_B")
        left, right = (part.strip() for part in text.split("*", 1))
        if not left or not right or left == right:
            raise TrainingGuardError(f"invalid --eval-product pair {text!r}; must name two distinct models")
        for m in (left, right):
            if m not in available_names:
                raise TrainingGuardError(
                    f"--eval-product {text!r} references unknown model {m!r}; available: {sorted(available_names)}"
                )
        if (left, right) not in seen:
            seen.add((left, right))
            pairs.append((left, right))
    return pairs


def _save_pareto_panel_png(prob_map: np.ndarray, out_path: Path, scale: float = 0.5) -> None:
    from PIL import Image

    arr = np.clip(np.rint(np.nan_to_num(prob_map, nan=0.0) * 255.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    if scale != 1.0:
        w, h = img.size
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _resolve_or_render_pherc0846b_anchor(
    *,
    stack_path: Path | None,
    claim_boxes_path: Path | None,
    mesh_dir: Path | None,
    mesh_tar: Path | None,
    data_root: Path | None,
    cache_dir: Path,
    extracted_hn_tar_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, Any]] | None] | None:
    """Resolve unseen PHerc0846B anchor stack, valid mask, and claim boxes (never used in training)."""
    validate_source_guards(scroll="PHerc0846B", role="unseen_eval_anchor")

    anchor_extract_dir: Path | None = None
    if mesh_tar is not None:
        tar_p = Path(mesh_tar).resolve()
        if not tar_p.is_file():
            raise FileNotFoundError(f"--pherc0846b-mesh-tar not found: {tar_p}")
        anchor_extract_dir = cache_dir / "pherc0846b_mesh_tar"
        anchor_extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_p, "r:*") as tf:
            tf.extractall(anchor_extract_dir, filter="data")

    # Resolve claim boxes JSON
    cb_candidates: list[Path] = []
    if claim_boxes_path is not None:
        cb_candidates.append(Path(claim_boxes_path))
    if anchor_extract_dir is not None:
        cb_candidates.append(anchor_extract_dir / "PHerc0846B_awarded_claim_boxes.json")
    if extracted_hn_tar_dir is not None:
        cb_candidates.append(extracted_hn_tar_dir / "PHerc0846B_awarded_claim_boxes.json")
    if data_root is not None:
        cb_candidates.append(Path(data_root) / "cache" / "p1_stress" / "PHerc0846B_awarded_claim_boxes.json")
    cb_found = next((p for p in cb_candidates if p.is_file()), None)
    claim_boxes = json.loads(cb_found.read_text(encoding="utf-8")).get("boxes") if cb_found is not None else None

    # Resolve stack: explicit path -> local data_root -> cached render -> render from mesh + S3
    st_candidates: list[Path] = []
    if stack_path is not None:
        st_candidates.append(Path(stack_path))
    if data_root is not None:
        st_candidates.append(Path(data_root) / "cache" / "p1_stress" / "PHerc0846B_awarded_surface_stack.npy")
    cached_st = cache_dir / "pherc0846b_anchor" / "PHerc0846B_awarded_surface_stack.npy"
    cached_va = cache_dir / "pherc0846b_anchor" / "PHerc0846B_awarded_surface_stack.valid.npy"
    st_candidates.append(cached_st)

    for cand in st_candidates:
        if cand.is_file():
            st = np.load(cand, mmap_mode="r")
            va_p = cand.with_suffix(".valid.npy")
            va = (np.load(va_p) > 0) if va_p.is_file() else (np.asarray(st.max(axis=0) > 0, dtype=bool))
            return st, va, claim_boxes

    # Render from PHerc0846B awarded tifxyz + umbilicus + S3 CT
    resolved_mesh: Path | None = None
    mesh_cands: list[Path] = []
    if mesh_dir is not None:
        mesh_cands.append(Path(mesh_dir))
    if anchor_extract_dir is not None:
        mesh_cands.append(anchor_extract_dir / "PHerc0846B_awarded_mesh")
        mesh_cands.append(anchor_extract_dir)
    for mc in mesh_cands:
        if mc.is_dir() and (mc / "x.tif").is_file():
            resolved_mesh = mc
            break
    if resolved_mesh is None:
        return None

    umb_cands: list[Path] = []
    if anchor_extract_dir is not None:
        umb_cands.append(anchor_extract_dir / "PHerc0846B-umbilicus.json")
    if mesh_dir is not None:
        umb_cands.append(Path(mesh_dir).parent / "PHerc0846B-umbilicus.json")
    if data_root is not None:
        umb_cands.append(Path(data_root) / "cache" / "growth2-inputs" / "PHerc0846B-umbilicus.json")
    umb_found = next((p for p in umb_cands if p.is_file()), None)
    if umb_found is None:
        raise FileNotFoundError("PHerc0846B-umbilicus.json not found beside PHerc0846B awarded mesh")

    validate_source_guards(scroll="PHerc0846B", role="unseen_eval_anchor", surface_volume_uri=PHERC0846B_VOLUME_URI)
    mesh = tifxyz.read_tifxyz(resolved_mesh)
    axis = vr.axis_from_control_points(json.loads(umb_found.read_text(encoding="utf-8"))["control_points"])
    ct_cache = cache_dir / "ct_cache" / "PHerc0846B"
    volume = cs.open_s3_volume(
        PHERC0846B_VOLUME_URI, S3_ANON, cache_dir=ct_cache, max_cached_chunks=1024, prefetch_workers=16
    )
    print("[pareto] rendering unseen PHerc0846B awarded anchor 25-layer stack from S3...", flush=True)
    stack_arr, _geom, good, _sign = vr.render_surface_stack(mesh, volume, axis, offsets=list(range(-12, 13)))
    valid_mask = vr.villa_valid_mask(mesh, stack_arr.shape[1:]) & good
    cached_st.parent.mkdir(parents=True, exist_ok=True)
    np.save(cached_st, stack_arr)
    np.save(cached_va, valid_mask.astype(np.uint8))
    return np.load(cached_st, mmap_mode="r"), valid_mask, claim_boxes


def _evaluate_pherc0846b_anchor_detailed(
    name: str,
    reader: dict[str, Any],
    det: sb.Detector,
    stack: np.ndarray,
    valid: np.ndarray,
    claim_boxes: dict[str, dict[str, Any]] | None,
    *,
    device: str,
    panel_dir: Path | None = None,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]]:
    """Evaluate one model on unseen PHerc0846B (claim boxes, per-box stats, Gate-1 core sweep, Gate-2)."""
    import torch

    t0 = time.perf_counter()
    h, w = valid.shape
    if claim_boxes:
        union_boxes = np.zeros((h, w), dtype=bool)
        for b in claim_boxes.values():
            r0_b, r1_b = int(b["rows"][0]), int(b["rows"][1])
            c0_b, c1_b = int(b["cols"][0]), int(b["cols"][1])
            union_boxes[r0_b:r1_b, c0_b:c1_b] = True
        region = union_boxes & valid
    else:
        region = sb.interior(valid, min(384, min(h, w) // 8))
    ys, xs = np.nonzero(region)
    pad = int(det.context_px)
    r0, r1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    c0, c1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)

    crop = np.ascontiguousarray(stack[:, r0:r1, c0:c1])
    c_val = valid[r0:r1, c0:c1]
    c_reg = region[r0:r1, c0:c1]
    c_want = sb.grow(c_reg, 8)

    fwd_map, cov_f = det.predict(crop, c_val, reverse=False, eval_hw=c_want, tta=1)
    rev_map, cov_r = det.predict(crop, c_val, reverse=True, eval_hw=c_want, tta=1)
    scored = c_reg & np.asarray(cov_f, dtype=bool) & np.asarray(cov_r, dtype=bool)
    fv = np.clip(np.asarray(fwd_map, dtype=np.float32)[scored], 0.0, 1.0)
    rv = np.clip(np.asarray(rev_map, dtype=np.float32)[scored], 0.0, 1.0)
    f35, f50, f65 = float((fv >= 0.35).mean()), float((fv >= 0.50).mean()), float((fv >= 0.65).mean())
    r35, r50, r65 = float((rv >= 0.35).mean()), float((rv >= 0.50).mean()), float((rv >= 0.65).mean())

    def _rat(num: float, den: float) -> float | str | None:
        return round(num / den, 4) if den > 0.0 else ("inf" if num > 0.0 else None)

    summary: dict[str, Any] = {
        "scored_px": int(scored.sum()),
        "positive_rate@0.35_fwd": round(f35, 6),
        "positive_rate@0.50_fwd": round(f50, 6),
        "positive_rate@0.65_fwd": round(f65, 6),
        "positive_rate@0.35_rev": round(r35, 6),
        "positive_rate@0.50_rev": round(r50, 6),
        "positive_rate@0.65_rev": round(r65, 6),
        "fwd_rev_ratio@0.35": _rat(f35, r35),
        "fwd_rev_ratio@0.50": _rat(f50, r50),
        "fwd_rev_ratio@0.65": _rat(f65, r65),
        "mean_prob_fwd": round(float(fv.mean()), 6),
        "mean_prob_rev": round(float(rv.mean()), 6),
        "p95_prob_fwd": round(float(np.percentile(fv, 95)), 6),
        "p99_prob_fwd": round(float(np.percentile(fv, 99)), 6),
        "max_prob_fwd": round(float(fv.max()), 6),
        "gate2_claim_boxes_pass": bool(f50 > 0.0 and (r50 == 0.0 or f50 / r50 >= 2.0)),
    }

    per_box: dict[str, Any] = {}
    for bname, b in (claim_boxes or {}).items():
        br0, br1 = int(b["rows"][0]) - r0, int(b["rows"][1]) - r0
        bc0, bc1 = int(b["cols"][0]) - c0, int(b["cols"][1]) - c0
        bmask = np.zeros_like(scored)
        bmask[max(0, br0) : min(scored.shape[0], br1), max(0, bc0) : min(scored.shape[1], bc1)] = True
        bm = bmask & scored
        if not bm.any():
            continue
        bf = np.clip(np.asarray(fwd_map, dtype=np.float32)[bm], 0.0, 1.0)
        br = np.clip(np.asarray(rev_map, dtype=np.float32)[bm], 0.0, 1.0)
        bf50, br50 = float((bf >= 0.50).mean()), float((br >= 0.50).mean())
        per_box[bname] = {
            "px": int(bm.sum()),
            "fwd@0.35": round(float((bf >= 0.35).mean()), 6),
            "fwd@0.50": round(bf50, 6),
            "fwd@0.65": round(float((bf >= 0.65).mean()), 6),
            "rev@0.50": round(br50, 6),
            "ratio@0.50": _rat(bf50, br50),
            "mean_fwd": round(float(bf.mean()), 6),
            "p99_fwd": round(float(np.percentile(bf, 99)), 6),
            "gate2_pass": bool(bf50 > 0.0 and (br50 == 0.0 or bf50 / br50 >= 2.0)),
        }
    summary["per_box"] = per_box

    if panel_dir is not None and h >= 4250 and w >= 4250:
        mr0, mr1 = max(0, 2600 - r0), min(fwd_map.shape[0], 4250 - r0)
        mc0, mc1 = max(0, 2650 - c0), min(fwd_map.shape[1], 4250 - c0)
        _save_pareto_panel_png(fwd_map[mr0:mr1, mc0:mc1], panel_dir / f"{name}_magenta_orange_blue_fwd.png", scale=0.5)
        _save_pareto_panel_png(rev_map[mr0:mr1, mc0:mc1], panel_dir / f"{name}_magenta_orange_blue_rev.png", scale=0.5)
        yr0, yr1 = max(0, 840 - r0), min(fwd_map.shape[0], 1960 - r0)
        yc0, yc1 = max(0, 1640 - c0), min(fwd_map.shape[1], 4060 - c0)
        _save_pareto_panel_png(fwd_map[yr0:yr1, yc0:yc1], panel_dir / f"{name}_yellow_green_fwd.png", scale=0.5)

    # Fast Gate-1 depth sweep (-4..+4) on the 384x384 magenta core for 17-layer UNet / Full-3D / DinoVol-Full3D models
    if reader.get("family", "unet") in {"unet", *m3.FULL3D_MODEL_TYPES} and h >= 3100 and w >= 3500 and stack.shape[0] >= 25:
        gr0, gr1, gc0, gc1 = 2680, 3064, 3080, 3464
        gstack = np.ascontiguousarray(stack[:, gr0:gr1, gc0:gc1])
        model = reader["model"]
        model.eval()
        use_cuda = str(device).startswith("cuda")
        use_bf16 = bool(
            use_cuda
            and reader.get("family") in m3.FULL3D_MODEL_TYPES
            and detect_native_bf16_support(use_cuda)
        )
        sweep_dtype = torch.bfloat16 if use_bf16 else torch.float16
        sweep_rows = []
        for sh in range(-4, 5):
            lo = 4 + sh
            hi = lo + int(reader["depth"])
            if lo < 0 or hi > gstack.shape[0]:
                continue
            sub_f = vr.normalize_robust(gstack[lo:hi]).astype(np.float32)
            sub_r = vr.normalize_robust(gstack[lo:hi][::-1].copy()).astype(np.float32)
            x_pair = torch.from_numpy(np.stack([sub_f[None], sub_r[None]], axis=0)).to(device)
            amp = torch.autocast("cuda", dtype=sweep_dtype) if use_cuda else nullcontext()
            with torch.inference_mode(), amp:
                probs = torch.sigmoid(model(x_pair).float())[:, 0].cpu().numpy()
            pf = probs[0, 48:-48, 48:-48]
            pr = probs[1, 48:-48, 48:-48]
            sweep_rows.append(
                {
                    "shift": sh,
                    "share_fwd_384": round(float((pf >= 0.50).mean()), 6),
                    "share_rev_384": round(float((pr >= 0.50).mean()), 6),
                }
            )
        summary["gate1_magenta_core"] = {
            "region": [gr0, gr1, gc0, gc1],
            "sweep": sweep_rows,
            "gate1": vr.evaluate_gate1(sweep_rows, margin=384),
        }

    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    return summary, (
        np.clip(np.asarray(fwd_map, dtype=np.float32), 0.0, 1.0),
        np.clip(np.asarray(rev_map, dtype=np.float32), 0.0, 1.0),
        scored,
        (r0, r1, c0, c1),
    )


def _attach_consensus_stroke_preservation(
    pherc0846b_by_model: dict[str, dict[str, Any]],
    maps_by_model: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]],
    claim_boxes: dict[str, dict[str, Any]] | None,
) -> None:
    """Attach stroke-preservation AUC/recall vs reader_v3 & argus consensus when both baselines are present."""
    if "reader_v3" not in maps_by_model or "argus_v3_ik_clean" not in maps_by_model:
        return
    r3_map, _r3_rev, r3_scored, (r0, r1, c0, c1) = maps_by_model["reader_v3"]
    ag_map, _ag_rev, ag_scored, (ar0, ar1, ac0, ac1) = maps_by_model["argus_v3_ik_clean"]
    if (r0, r1, c0, c1) != (ar0, ar1, ac0, ac1):
        return
    base_scored = r3_scored & ag_scored

    def _safe_auc(vals: np.ndarray, labels: np.ndarray) -> float | None:
        return round(float(metrics.roc_auc(vals, labels)), 6) if (labels.any() and not labels.all()) else None

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
        if a.std() <= 0 or b.std() <= 0:
            return None
        return round(float(np.corrcoef(a, b)[0, 1]), 6)

    for mname, (fmap, _rmap, mscored, (mr0, mr1, mc0, mc1)) in maps_by_model.items():
        # Align onto intersection bounding box if context_px differed (e.g. 64-px v8in vs 384-px UNet)
        ir0, ir1 = max(r0, mr0), min(r1, mr1)
        ic0, ic1 = max(c0, mc0), min(c1, mc1)
        if ir1 <= ir0 or ic1 <= ic0:
            continue
        r3_sub = r3_map[ir0 - r0 : ir1 - r0, ic0 - c0 : ic1 - c0]
        ag_sub = ag_map[ir0 - r0 : ir1 - r0, ic0 - c0 : ic1 - c0]
        m_sub = fmap[ir0 - mr0 : ir1 - mr0, ic0 - mc0 : ic1 - mc0]
        scored = base_scored[ir0 - r0 : ir1 - r0, ic0 - c0 : ic1 - c0] & mscored[
            ir0 - mr0 : ir1 - mr0, ic0 - mc0 : ic1 - mc0
        ]
        if not scored.any():
            continue
        ref_r3 = (r3_sub >= 0.50) & scored
        ref_cons = (r3_sub >= 0.50) & (ag_sub >= 0.50) & scored
        y_r3 = ref_r3[scored]
        y_cons = ref_cons[scored]
        r3_v = r3_sub[scored].astype(np.float64)
        ag_v = ag_sub[scored].astype(np.float64)
        mv = np.clip(m_sub[scored].astype(np.float32), 0.0, 1.0)
        entry = pherc0846b_by_model[mname]
        entry["stroke_preservation"] = {
            "vs_reader_v3_ge_0p50": {
                "ref_px": int(y_r3.sum()),
                "roc_auc": _safe_auc(mv, y_r3),
                "recall@0.50": round(float((mv[y_r3] >= 0.50).mean()), 6) if y_r3.any() else None,
                "recall@0.35": round(float((mv[y_r3] >= 0.35).mean()), 6) if y_r3.any() else None,
                "blank_fpr@0.50": round(float((mv[~y_r3] >= 0.50).mean()), 6) if (~y_r3).any() else None,
                "pearson_r": _safe_corr(mv, r3_v),
            },
            "vs_consensus_r3_and_argus_ge_0p50": {
                "ref_px": int(y_cons.sum()),
                "roc_auc": _safe_auc(mv, y_cons),
                "recall@0.50": round(float((mv[y_cons] >= 0.50).mean()), 6) if y_cons.any() else None,
                "recall@0.35": round(float((mv[y_cons] >= 0.35).mean()), 6) if y_cons.any() else None,
                "blank_fpr@0.50": round(float((mv[~y_cons] >= 0.50).mean()), 6) if (~y_cons).any() else None,
                "pearson_r_vs_argus": _safe_corr(mv, ag_v),
            },
        }
        for bname, b in (claim_boxes or {}).items():
            if bname not in entry.get("per_box", {}):
                continue
            br0, br1 = int(b["rows"][0]) - ir0, int(b["rows"][1]) - ir0
            bc0, bc1 = int(b["cols"][0]) - ic0, int(b["cols"][1]) - ic0
            bmask = np.zeros_like(scored)
            bmask[max(0, br0) : min(scored.shape[0], br1), max(0, bc0) : min(scored.shape[1], bc1)] = True
            bm = bmask & scored
            if not bm.any():
                continue
            by_cons = ref_cons[bm]
            bmv = np.clip(m_sub[bm].astype(np.float32), 0.0, 1.0)
            entry["per_box"][bname]["consensus_stroke_auc"] = _safe_auc(bmv, by_cons)
            entry["per_box"][bname]["consensus_stroke_recall@0.50"] = (
                round(float((bmv[by_cons] >= 0.50).mean()), 6) if by_cons.any() else None
            )
            entry["per_box"][bname]["consensus_stroke_recall@0.35"] = (
                round(float((bmv[by_cons] >= 0.35).mean()), 6) if by_cons.any() else None
            )


def _evaluate_cross_family_product(
    left: str,
    right: str,
    *,
    anchor_maps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]],
    hn_maps_by_model: dict[str, dict[str, dict[str, Any]]],
    claim_boxes: dict[str, dict[str, Any]] | None,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]] | None]:
    """Evaluate geometric-mean consensus ``sqrt(p_A * p_B)`` on PHerc0846B & disjoint HN val windows."""

    def _rat(num: float, den: float) -> float | str | None:
        return round(num / den, 4) if den > 0.0 else ("inf" if num > 0.0 else None)

    anchor_summary: dict[str, Any] | None = None
    prod_anchor_bundle = None
    if left in anchor_maps and right in anchor_maps:
        lf, lr, lsc, (lr0, lr1, lc0, lc1) = anchor_maps[left]
        rf, rr, rsc, (rr0, rr1, rc0, rc1) = anchor_maps[right]
        ir0, ir1 = max(lr0, rr0), min(lr1, rr1)
        ic0, ic1 = max(lc0, rc0), min(lc1, rc1)
        if ir1 > ir0 and ic1 > ic0:
            lf_s = lf[ir0 - lr0 : ir1 - lr0, ic0 - lc0 : ic1 - lc0]
            lr_s = lr[ir0 - lr0 : ir1 - lr0, ic0 - lc0 : ic1 - lc0]
            rf_s = rf[ir0 - rr0 : ir1 - rr0, ic0 - rc0 : ic1 - rc0]
            rr_s = rr[ir0 - rr0 : ir1 - rr0, ic0 - rc0 : ic1 - rc0]
            scored = lsc[ir0 - lr0 : ir1 - lr0, ic0 - lc0 : ic1 - lc0] & rsc[
                ir0 - rr0 : ir1 - rr0, ic0 - rc0 : ic1 - rc0
            ]
            if scored.any():
                gf = np.sqrt(np.clip(lf_s * rf_s, 0.0, 1.0)).astype(np.float32)
                gr = np.sqrt(np.clip(lr_s * rr_s, 0.0, 1.0)).astype(np.float32)
                fv, rv = gf[scored], gr[scored]
                f35, f50, f65 = float((fv >= 0.35).mean()), float((fv >= 0.50).mean()), float((fv >= 0.65).mean())
                r35, r50, r65 = float((rv >= 0.35).mean()), float((rv >= 0.50).mean()), float((rv >= 0.65).mean())
                anchor_summary = {
                    "fusion": "geometric_mean_sqrt_pA_pB",
                    "scored_px": int(scored.sum()),
                    "positive_rate@0.35_fwd": round(f35, 6),
                    "positive_rate@0.50_fwd": round(f50, 6),
                    "positive_rate@0.65_fwd": round(f65, 6),
                    "positive_rate@0.35_rev": round(r35, 6),
                    "positive_rate@0.50_rev": round(r50, 6),
                    "positive_rate@0.65_rev": round(r65, 6),
                    "fwd_rev_ratio@0.35": _rat(f35, r35),
                    "fwd_rev_ratio@0.50": _rat(f50, r50),
                    "fwd_rev_ratio@0.65": _rat(f65, r65),
                    "mean_prob_fwd": round(float(fv.mean()), 6),
                    "mean_prob_rev": round(float(rv.mean()), 6),
                    "gate2_claim_boxes_pass": bool(f50 > 0.0 and (r50 == 0.0 or f50 / r50 >= 2.0)),
                    "per_box": {},
                }
                for bname, b in (claim_boxes or {}).items():
                    br0, br1 = int(b["rows"][0]) - ir0, int(b["rows"][1]) - ir0
                    bc0, bc1 = int(b["cols"][0]) - ic0, int(b["cols"][1]) - ic0
                    bmask = np.zeros_like(scored)
                    bmask[max(0, br0) : min(scored.shape[0], br1), max(0, bc0) : min(scored.shape[1], bc1)] = True
                    bm = bmask & scored
                    if bm.any():
                        bf, br = gf[bm], gr[bm]
                        bf50, br50 = float((bf >= 0.50).mean()), float((br >= 0.50).mean())
                        anchor_summary["per_box"][bname] = {
                            "px": int(bm.sum()),
                            "fwd@0.50": round(bf50, 6),
                            "rev@0.50": round(br50, 6),
                            "ratio@0.50": _rat(bf50, br50),
                            "gate2_pass": bool(bf50 > 0.0 and (br50 == 0.0 or bf50 / br50 >= 2.0)),
                        }
                prod_anchor_bundle = (gf, gr, scored, (ir0, ir1, ic0, ic1))

    # Disjoint hard-negative val product consensus
    hn_rows: dict[str, Any] = {}
    all_r50, w1_r50, w46_r50 = [], [], []
    all_g2 = w1_g2 = w46_g2 = 0
    l_hn = hn_maps_by_model.get(left, {})
    r_hn = hn_maps_by_model.get(right, {})
    for sid in sorted(set(l_hn) & set(r_hn)):
        lm, rm = l_hn[sid], r_hn[sid]
        lr0, lr1, lc0, lc1 = lm["crop_bounds"]
        rr0, rr1, rc0, rc1 = rm["crop_bounds"]
        ir0, ir1 = max(lr0, rr0), min(lr1, rr1)
        ic0, ic1 = max(lc0, rc0), min(lc1, rc1)
        if ir1 <= ir0 or ic1 <= ic0:
            continue
        sc = lm["scored"][ir0 - lr0 : ir1 - lr0, ic0 - lc0 : ic1 - lc0] & rm["scored"][
            ir0 - rr0 : ir1 - rr0, ic0 - rc0 : ic1 - rc0
        ]
        if not sc.any():
            continue
        pf = np.sqrt(
            np.clip(
                lm["fwd"][ir0 - lr0 : ir1 - lr0, ic0 - lc0 : ic1 - lc0][sc]
                * rm["fwd"][ir0 - rr0 : ir1 - rr0, ic0 - rc0 : ic1 - rc0][sc],
                0.0,
                1.0,
            )
        )
        pr = np.sqrt(
            np.clip(
                lm["rev"][ir0 - lr0 : ir1 - lr0, ic0 - lc0 : ic1 - lc0][sc]
                * rm["rev"][ir0 - rr0 : ir1 - rr0, ic0 - rc0 : ic1 - rc0][sc],
                0.0,
                1.0,
            )
        )
        f50, r50 = float((pf >= 0.50).mean()), float((pr >= 0.50).mean())
        g2 = bool(f50 > 0.0 and (r50 == 0.0 or f50 / r50 >= 2.0))
        hn_rows[sid] = {
            "scroll": lm["scroll"],
            "mesh": lm["mesh"],
            "interior_px": int(sc.sum()),
            "positive_rate@0.50": round(f50, 6),
            "reversed_positive_rate@0.50": round(r50, 6),
            "fwd_rev_ratio@0.50": _rat(f50, r50),
            "gate2_style_pass": g2,
        }
        all_r50.append(f50)
        all_g2 += int(g2)
        if lm["blind_pack_id"] == "fast_triage_20261127":
            w1_r50.append(f50)
            w1_g2 += int(g2)
        elif lm["blind_pack_id"]:
            w46_r50.append(f50)
            w46_g2 += int(g2)

    out = {
        "members": [left, right],
        "fusion": "geometric_mean_sqrt_pA_pB",
        "container": "product",
        "pherc0846b_anchor": anchor_summary,
        "hard_neg_val": {
            "windows": hn_rows,
            "count": len(hn_rows),
            "mean_positive_rate@0.50": round(float(np.mean(all_r50)), 6) if all_r50 else None,
            "max_positive_rate@0.50": round(float(np.max(all_r50)), 6) if all_r50 else None,
            "gate2_style_false_passes": all_g2,
            "wave1_subset": {
                "count": len(w1_r50),
                "mean_positive_rate@0.50": round(float(np.mean(w1_r50)), 6) if w1_r50 else None,
                "max_positive_rate@0.50": round(float(np.max(w1_r50)), 6) if w1_r50 else None,
                "gate2_style_false_passes": w1_g2,
            },
            "wave46_subset": {
                "count": len(w46_r50),
                "mean_positive_rate@0.50": round(float(np.mean(w46_r50)), 6) if w46_r50 else None,
                "max_positive_rate@0.50": round(float(np.max(w46_r50)), 6) if w46_r50 else None,
                "gate2_style_false_passes": w46_g2,
            },
        },
        "labeled_val": {},
        "labeled_val_macro_auc": None,
    }
    return out, prod_anchor_bundle


def _format_pareto_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Track A Checkpoint Pareto Evaluation (`{report['run_id']}`)",
        "",
        f"- **Generated UTC:** `{report['created_utc']}`",
        f"- **Device:** `{report['environment']['device']}` (`{report['environment'].get('gpu_name') or 'CPU'}`)",
        "- **Holdout integrity:** `PHerc1447` sealed (0 reads), `PHerc0841` untouched (0 reads), `PHerc0846B` strictly unseen anchor",
        "",
    ]
    model_order = list(report["models"].keys())
    has_0846 = any(report["models"][m].get("pherc0846b_anchor") for m in model_order)
    if has_0846:
        lines.extend(
            [
                "## 1. Unseen `PHerc0846B` Awarded Anchor & Disjoint Hard-Negative Validation",
                "",
                "| Model | Container | 0846B fwd@0.50 | 0846B rev@0.50 | 0846B ratio | 0846B Cons-AUC | 0846B Rec@0.50/@0.35 | 0846B G1/G2 | All HN mean@0.50 (G2 FP) | W1 (G2 FP) | W4+6 (G2 FP) |",
                "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        for m in model_order:
            md = report["models"][m]
            r846 = md.get("pherc0846b_anchor") or {}
            sp = (r846.get("stroke_preservation") or {}).get("vs_consensus_r3_and_argus_ge_0p50") or {}
            g1 = (r846.get("gate1_magenta_core") or {}).get("gate1")
            if g1:
                sh_s = f"{g1['forward_peak_shift']:+d}" if g1.get("forward_peak_shift") is not None else "?"
                g1_s = f"{'PASS' if g1['pass'] else 'FAIL'}({sh_s})"
            else:
                g1_s = "n/a"
            g2_s = "PASS" if r846.get("gate2_claim_boxes_pass") else "FAIL"
            hn = md.get("hard_neg_val") or {}
            w1 = hn.get("wave1_subset") or {}
            w46 = hn.get("wave46_subset") or {}
            cons_auc = f"{sp['roc_auc']:.4f}" if sp.get("roc_auc") is not None else "n/a"
            rec_s = (
                f"{sp['recall@0.50']:.4f} / {sp['recall@0.35']:.4f}"
                if (sp.get("recall@0.50") is not None and sp.get("recall@0.35") is not None)
                else "n/a"
            )
            hn_m = f"{hn['mean_positive_rate@0.50']:.6f}" if hn.get("mean_positive_rate@0.50") is not None else "n/a"
            w1_m = f"{w1['mean_positive_rate@0.50']:.6f}" if w1.get("mean_positive_rate@0.50") is not None else "n/a"
            w46_m = f"{w46['mean_positive_rate@0.50']:.6f}" if w46.get("mean_positive_rate@0.50") is not None else "n/a"
            lines.append(
                f"| `{m}` | `{md['container']}` | {r846.get('positive_rate@0.50_fwd', 0.0):.4f} | "
                f"{r846.get('positive_rate@0.50_rev', 0.0):.4f} | {r846.get('fwd_rev_ratio@0.50')} | "
                f"{cons_auc} | {rec_s} | {g1_s} / {g2_s} | "
                f"{hn_m} ({hn.get('gate2_style_false_passes', 0)}/{hn.get('count', 0)}) | "
                f"{w1_m} ({w1.get('gate2_style_false_passes', 0)}/{w1.get('count', 0)}) | "
                f"{w46_m} ({w46.get('gate2_style_false_passes', 0)}/{w46.get('count', 0)}) |"
            )
        lines.append("")

    # Open labeled val segments table
    seg_ids = sorted({sid for m in model_order for sid in (report["models"][m].get("labeled_val") or {})})
    if seg_ids:
        lines.extend(
            [
                "## 2. Open Labeled Validation Targets (Un-Censored Raw Metrics)",
                "",
                "| Target | Model | ROC AUC | Rev AUC | Rec@5%FPR | Blank FPR@0.50 | Rec@0.50 | Pos@0.50 fwd / rev |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sid in seg_ids:
            for m in model_order:
                row = (report["models"][m].get("labeled_val") or {}).get(sid)
                if not row or row.get("roc_auc") is None:
                    continue
                rec5 = f"{row['recall_at_0.05_blank_rate']:.4f}" if row.get("recall_at_0.05_blank_rate") is not None else "n/a"
                rev_auc = f"{row['reverse_depth_auc']:.4f}" if row.get("reverse_depth_auc") is not None else "n/a"
                bfpr = f"{row['blank_fpr@0.50']:.4f}" if row.get("blank_fpr@0.50") is not None else "n/a"
                rec50 = f"{row['recall@0.50']:.4f}" if row.get("recall@0.50") is not None else "n/a"
                lines.append(
                    f"| `{sid}` | `{m}` | {row['roc_auc']:.4f} | {rev_auc} | "
                    f"{rec5} | {bfpr} | {rec50} | "
                    f"{row['positive_rate@0.50_fwd']:.4f} / {row['positive_rate@0.50_rev']:.4f} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_pareto_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Execute fast GPU (or local CPU) head-to-head EMA Pareto evaluation across checkpoints."""
    import torch

    started_utc = datetime.now(UTC).isoformat()
    wall_start = time.perf_counter()

    try:
        disk = storage.check_disk_guards(storage.load_storage_config())
        if not disk["ok"]:
            raise RuntimeError(f"Disk guard tripped (refusing execution): {disk}")
    except FileNotFoundError:
        pass

    ckpt_specs = parse_eval_checkpoint_specs(getattr(args, "eval_checkpoint", None) or [])
    product_pairs = parse_eval_product_specs(
        getattr(args, "eval_product", None) or [],
        {item["name"] for item in ckpt_specs},
    )
    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
    device_str = "cuda" if use_cuda else "cpu"
    eval_batch = int(args.eval_batch_size) if args.eval_batch_size is not None else (16 if use_cuda else 4)
    v8in_batch = resolve_v8in_batch_size(eval_batch, getattr(args, "v8in_batch_size", None), use_cuda=use_cuda)

    run_id = args.run_id or f"pareto-eval-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    run_dir = (Path(args.out_dir).resolve() / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (Path(args.out_dir).resolve() / "eval_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    excluded_hn_scrolls = frozenset(s.strip() for s in str(args.exclude_hardneg_scrolls).split(",") if s.strip())
    excluded_patches = tuple(p.strip() for p in (getattr(args, "exclude_patch", None) or []) if str(p).strip())
    explicit_hn_val_meshes = frozenset(
        m.strip() for m in str(getattr(args, "hard_neg_val_meshes", "") or "").split(",") if m.strip()
    )
    hn_val_frac = float(getattr(args, "hard_neg_val_frac", 0.25))
    wanted_val_segs = {s.strip() for s in str(getattr(args, "eval_val_segments", "") or "").split(",") if s.strip()}
    protected_meshes_dirs = [Path(p) for p in (getattr(args, "protected_meshes_dir", None) or [])]
    min_hardneg_distance_mm = float(getattr(args, "min_hardneg_distance_mm", DEFAULT_MIN_HARDNEG_DISTANCE_MM))

    extracted_tar_dir: Path | None = None
    hard_neg_split_audit: dict[str, Any] = {}
    hard_neg_3d_distance_audit: dict[str, Any] = {
        "enabled": False,
        "min_distance_mm_threshold": min_hardneg_distance_mm,
        "protected_meshes_by_scroll": {},
        "windows": {},
        "violations": [],
        "passed": True,
    }
    anchor_bundle: tuple[np.ndarray, np.ndarray, dict[str, dict[str, Any]] | None] | None = None

    if args.synthetic_smoke:
        patch_size = 64 if args.patch_size == 384 else int(args.patch_size)
        smoke_hw = max(128, patch_size * 2)
        _tr_lbl, va_labeled, _tr_hn, va_hardneg = build_synthetic_smoke_data(seed=args.seed, hw=smoke_hw)
        hard_neg_split_audit = {"synthetic_smoke": True, "val_window_count": len(va_hardneg), "mesh_disjoint": True}
        # Synthesize a tiny PHerc0846B-like anchor stack for offline unit testing
        anchor_bundle = (va_labeled[0].stack, va_labeled[0].valid, None)
    else:
        patch_size = int(args.patch_size)
        hard_neg_meshes_dir = args.hard_neg_meshes_dir
        if args.hard_neg_meshes_tar is not None:
            tar_path = Path(args.hard_neg_meshes_tar).resolve()
            if not tar_path.is_file():
                raise FileNotFoundError(f"--hard-neg-meshes-tar not found: {tar_path}")
            extract_dir = cache_dir / "hardneg_meshes_tar"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "r:*") as tf:
                tf.extractall(extract_dir, filter="data")
            hard_neg_meshes_dir = extract_dir
            extracted_tar_dir = extract_dir

        labeled_specs_manifest = (
            json.loads(Path(args.train_manifest).read_text(encoding="utf-8"))
            if args.train_manifest is not None
            else copy.deepcopy(DEFAULT_OPEN_LABELED_SEGMENTS)
        )
        va_labeled = []
        for spec in labeled_specs_manifest:
            if str(spec.get("split", "train")) not in ("val", "spatial_validation_mask"):
                continue
            if wanted_val_segs and str(spec["id"]) not in wanted_val_segs:
                continue
            _t_vol, v_vol = _load_or_cache_labeled_segment(
                spec, cache_dir=cache_dir, role_train=False, role_val=True
            )
            if v_vol is not None:
                va_labeled.append(v_vol)

        if args.blind_key or args.blind_verdict:
            if len(args.blind_key) != len(args.blind_verdict):
                raise TrainingGuardError("--blind-key and --blind-verdict must be passed in matching pairs")

            def _resolve_blind_p(raw_p: Path) -> Path:
                if raw_p.is_file():
                    return raw_p
                if hard_neg_meshes_dir is not None and (Path(hard_neg_meshes_dir) / raw_p).is_file():
                    return Path(hard_neg_meshes_dir) / raw_p
                return raw_p

            blind_pairs = [
                (_resolve_blind_p(kp), _resolve_blind_p(vp))
                for kp, vp in zip(args.blind_key, args.blind_verdict, strict=True)
            ]
            hardneg_specs_manifest, hard_neg_split_audit = load_multi_pack_blind_hard_negatives(
                blind_pairs,
                val_meshes=explicit_hn_val_meshes,
                val_frac=hn_val_frac,
                excluded_scrolls=excluded_hn_scrolls,
                excluded_patches=excluded_patches,
            )
        else:
            hardneg_specs_manifest = (
                json.loads(Path(args.hard_neg_manifest).read_text(encoding="utf-8"))
                if args.hard_neg_manifest is not None
                else copy.deepcopy(DEFAULT_WAVE1_HARD_NEGATIVES)
            )
            hard_neg_split_audit = validate_hardneg_split_disjointness(
                hardneg_specs_manifest, excluded_patches=excluded_patches
            )

        # Load ONLY validation-split hard-negative windows for Pareto evaluation (disjoint meshes)
        val_hn_specs = [s for s in hardneg_specs_manifest if str(s.get("split", "train")) == "val"]
        hard_neg_3d_distance_audit = enforce_hardneg_3d_exclusion(
            val_hn_specs,
            protected_meshes_dirs,
            min_distance_mm=min_hardneg_distance_mm,
            hard_neg_meshes_dir=hard_neg_meshes_dir,
            data_root=args.data_root,
        )
        _tr_hn, va_hardneg = load_hard_negative_windows(
            val_hn_specs,
            data_root=args.data_root,
            cache_dir=cache_dir,
            hard_neg_stacks_dir=args.hard_neg_stacks_dir,
            hard_neg_meshes_dir=hard_neg_meshes_dir,
            excluded_scrolls=excluded_hn_scrolls,
            excluded_patches=excluded_patches,
        )

        anchor_bundle = _resolve_or_render_pherc0846b_anchor(
            stack_path=args.pherc0846b_stack,
            claim_boxes_path=args.pherc0846b_claim_boxes,
            mesh_dir=getattr(args, "pherc0846b_mesh_dir", None),
            mesh_tar=getattr(args, "pherc0846b_mesh_tar", None),
            data_root=args.data_root,
            cache_dir=cache_dir,
            extracted_hn_tar_dir=extracted_tar_dir,
        )

    panel_dir = (run_dir / "pherc0846b_panels") if bool(getattr(args, "save_pareto_panels", False)) else None
    models_out: dict[str, Any] = {}
    anchor_maps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]] = {}
    pherc0846b_by_model: dict[str, dict[str, Any]] = {}
    hn_maps_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    product_members = {m for pair in product_pairs for m in pair}

    for item in ckpt_specs:
        mname = item["name"]
        loaded = load_init_checkpoint(
            item["spec"],
            data_root=args.data_root,
            download_dir=cache_dir / "checkpoints",
            allow_download=bool(args.allow_download),
            device=device_str,
            allow_v8in=True,
        )
        if item["expected_sha256"] is not None and loaded["sha256"].lower() != item["expected_sha256"]:
            raise TrainingGuardError(
                f"SHA-256 mismatch for {mname!r}: observed {loaded['sha256']} != expected {item['expected_sha256']}"
            )
        if args.synthetic_smoke and loaded.get("family", "unet") in {"unet", *m3.FULL3D_MODEL_TYPES}:
            loaded["patch"] = patch_size
        if getattr(args, "v8in_eval_stride", None) is not None and loaded.get("family") == "v8in":
            v8_s = int(args.v8in_eval_stride)
            if v8_s < 1:
                raise TrainingGuardError(f"--v8in-eval-stride must be >= 1 (got {args.v8in_eval_stride!r})")
            loaded["stride"] = v8_s

        t_m = time.perf_counter()
        hn_maps_curr: dict[str, dict[str, Any]] | None = {} if mname in product_members else None
        suite = evaluate_reader_on_suite(
            mname,
            loaded,
            device=device_str,
            val_labeled=va_labeled,
            val_hardneg=va_hardneg,
            pherc0846b_stack_path=None,
            pherc0846b_claim_boxes_path=None,
            batch_size=eval_batch,
            v8in_batch_size=v8in_batch,
            hn_maps_out=hn_maps_curr,
        )
        if hn_maps_curr is not None:
            hn_maps_by_model[mname] = hn_maps_curr
        anchor_summary = None
        if anchor_bundle is not None:
            st_a, va_a, cb_a = anchor_bundle
            det = _make_detector_from_reader(
                mname, loaded, device=device_str, batch_size=eval_batch, v8in_batch_size=v8in_batch
            )
            anchor_summary, map_bundle = _evaluate_pherc0846b_anchor_detailed(
                mname, loaded, det, st_a, va_a, cb_a, device=device_str, panel_dir=panel_dir
            )
            anchor_summary["container"] = loaded["container"]
            anchor_summary["checkpoint_sha256"] = loaded["sha256"]
            pherc0846b_by_model[mname] = anchor_summary
            anchor_maps[mname] = map_bundle

        h1_branch_diag = (
            evaluate_coupled_h1_branch_diagnostics(
                loaded,
                device=device_str,
                val_labeled=va_labeled,
                val_hardneg=va_hardneg,
                batch_size=eval_batch,
            )
            if (loaded.get("family") == m3.MODEL_TYPE_COUPLED_H1 and not bool(getattr(args, "h1_skip_causal_probe", False)))
            else None
        )
        causal_probe = (
            evaluate_blank_surround_causal_probe(
                mname,
                loaded,
                device=device_str,
                val_labeled=va_labeled,
                core_size=int(getattr(loaded["model"], "core_size", getattr(args, "h1_core_size", 128))),
                feather_px=int(getattr(args, "h1_feather_px", 16)),
                max_crops_per_vol=4 if args.synthetic_smoke else 16,
                seed=int(args.seed),
            )
            if (bool(getattr(args, "run_causal_probe", False)) or loaded.get("family") == m3.MODEL_TYPE_COUPLED_H1)
            and not bool(getattr(args, "h1_skip_causal_probe", False))
            else None
        )

        models_out[mname] = {
            "spec": item["spec"],
            "family": loaded.get("family", "unet"),
            "checkpoint_path": loaded["checkpoint_path"],
            "checkpoint_sha256": loaded["sha256"],
            "container": loaded["container"],
            "step": loaded.get("step"),
            "stride": loaded.get("stride"),
            "v8in_scroll_norm": bool(loaded.get("v8in_scroll_norm", False)),
            "canonical_z_center": bool(loaded.get("canonical_z_center", False)),
            "canonical_z_target_offset": int(loaded.get("canonical_z_target_offset", -2)),
            "aliases_ignored": loaded["aliases_ignored"],
            "wall_seconds": round(time.perf_counter() - t_m, 2),
            "labeled_val": suite["labeled_val"],
            "labeled_val_macro_auc": suite["labeled_val_macro_auc"],
            "hard_neg_val": suite["hard_neg_val"],
            "pherc0846b_anchor": anchor_summary,
            "coupled_h1_branch_diagnostics": h1_branch_diag,
            "blank_surround_causal_probe": causal_probe,
        }
        print(
            f"[pareto] {mname:18s} ({loaded['container']:11s}) macro_auc={suite['labeled_val_macro_auc']} "
            f"hn_all={suite['hard_neg_val'].get('mean_positive_rate@0.50')} "
            f"hn_g2_fp={suite['hard_neg_val'].get('gate2_style_false_passes')}/{suite['hard_neg_val'].get('count')} "
            f"0846b_fwd50={anchor_summary['positive_rate@0.50_fwd'] if anchor_summary else None} "
            f"dt={models_out[mname]['wall_seconds']}s",
            flush=True,
        )
        del loaded
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    products_out: dict[str, Any] = {}
    for left, right in product_pairs:
        pname = f"{left}*{right}"
        prod_summary, prod_bundle = _evaluate_cross_family_product(
            left,
            right,
            anchor_maps=anchor_maps,
            hn_maps_by_model=hn_maps_by_model,
            claim_boxes=anchor_bundle[2] if anchor_bundle is not None else None,
        )
        products_out[pname] = prod_summary
        models_out[pname] = prod_summary
        if prod_bundle is not None and prod_summary.get("pherc0846b_anchor") is not None:
            pherc0846b_by_model[pname] = prod_summary["pherc0846b_anchor"]
            anchor_maps[pname] = prod_bundle

    if anchor_bundle is not None:
        _attach_consensus_stroke_preservation(pherc0846b_by_model, anchor_maps, anchor_bundle[2])

    finished_utc = datetime.now(UTC).isoformat()
    report: dict[str, Any] = {
        "schema": "vesuvius_checkpoint_pareto_eval_v2",
        "run_id": run_id,
        "started_utc": started_utc,
        "created_utc": finished_utc,
        "wall_seconds": round(time.perf_counter() - wall_start, 2),
        "git_commit": _git_head(),
        "environment": {
            "device": device_str,
            "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "eval_batch_size": eval_batch,
            "v8in_batch_size": v8in_batch,
        },
        "holdout_guards": {
            "pherc1447_touched": False,
            "pherc0841_touched": False,
            "pherc0846b_role": "unseen_eval_anchor",
            "protected_lead_patch_patterns": sorted(PROTECTED_LEAD_PATCH_PATTERNS),
            "min_hardneg_distance_mm": min_hardneg_distance_mm,
            "hardneg_3d_exclusion_enabled": bool(hard_neg_3d_distance_audit.get("enabled", False)),
            "hardneg_3d_exclusion_passed": bool(hard_neg_3d_distance_audit.get("passed", True)),
            "checkpoint_firewall_patterns": sorted(
                {*sb.FORBIDDEN_CHECKPOINT_PATTERNS, *m3.FORBIDDEN_DINOVOL_PATTERNS}
            ),
            "censoring_disabled_report_all": True,
        },
        "hard_neg_split_audit": hard_neg_split_audit,
        "hard_neg_3d_distance_audit": hard_neg_3d_distance_audit,
        "models": models_out,
        "products": products_out,
    }
    json_path = run_dir / "checkpoint_pareto_eval.json"
    md_path = run_dir / "checkpoint_pareto_eval.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_format_pareto_markdown(report), encoding="utf-8")
    sums = {
        "checkpoint_pareto_eval.json": _sha256_file(json_path),
        "checkpoint_pareto_eval.md": _sha256_file(md_path),
    }
    (run_dir / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2), encoding="utf-8")
    print(f"[pareto done] run_id={run_id} wall={report['wall_seconds']}s json={json_path}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if getattr(args, "pareto_eval_only", False):
        run_pareto_eval(args)
    else:
        run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
