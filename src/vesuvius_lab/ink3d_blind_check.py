"""Blind visual check packager for 3D ink checkpoints (the Phase 1B gate's blind panel read).

Given one or more ``PairedFaceStudent3D`` checkpoints (``paired_face_{raw_final,ema,soup}.pth``) and,
optionally, the Arm T baseline (cleared reader-v3 + reader-v4, teacher in the crop), this module:

1. Plans one cubic ROI per target (default 640^3, centred on the target, kept inside the volume).
   Before any mesh or CT is opened it checks the target's identity: the scroll and volume named by
   its CT URL must be the ones it declares, sealed scrolls (PHerc0841) are refused, and on a Grand
   Prize scroll only the canonical L0 volume is accepted. Before any CT voxel is read it refuses an
   ROI whose fetched z range (rounded out to whole zarr chunks, which the reader caches) does not stay
   at or below ``z_holdout_min - 32`` (``HoldoutFirewall.assert_outside_reserved_top_third``).
2. Predicts a 3D ink volume on that ROI: ``predict_z_roi_paired_face`` for a checkpoint arm (every
   output voxel from exactly one <= 256^3 crop; an ROI no larger than the crop is one forward pass),
   ``predict_volume_roi_arm_t`` for Arm T.
3. Projects three thin slabs of the volume onto the target's surface mesh. Offsets run along
   n_recto, the unit normal pointing out of the papyrus through its recto face; centres and taps are
   those of ``evaluate_stage1_paired_face``'s anti-bleed scorecard:

       recto_0um          centre   0 um, taps -16 -8 0 8 16 um   (the written face)
       verso_bleed_m28um  centre -28 um, taps  -4  0 4 um        (through the sheet)
       wrap_bleed_p48um   centre +48 um, taps -16 -8 0 8 16 um   (across the gap, next wrap)

   A slab value is the max over its taps of trilinear samples. The recto sign is the whole-mesh
   geometric witness (the Stage 1 bank signer's rule) unless overridden; the key marks a target
   ``contested`` when any decisive witness disagrees with the sign used (overridden or not), because
   then the bleed slabs may sample other depths (the recto slab does not depend on the sign). The
   panel window is one square of render pixels (default >= 512 px, ~4.8 mm at 9.362 um) on the sheet
   nearest the target centre where every tap of every slab lands inside the ROI under either sign, at
   least an edge margin from its faces (no less than the shell a checkpoint's own tiled inference
   never writes); every arm of a target uses the same window, and every target the same window size,
   so panel dimensions say nothing about the target.
4. Writes each (arm, target) as three slab panels plus a seamless matched null control (continuous
   Z-reversed volume projection onto the same surface patch, zero tile cuts or seams; hard-seamed
   tile-shuffled controls are banned per MAIN-043): linear grayscale (uint8 = round(255 p), no
   per-panel stretch), integer nearest upscale (default 1x at >= 512 px), uncompressed PNG (file size
   depends on dimensions only), no labels, in an independent random order in each reader slot under
   ``C:\\vesuvius_readers\\<pack_id>\\`` (each reader slot capped at 50 MB). ANSWER_KEY.json, the run
   receipt, the float maps and labelled contact sheets go to a keyholder folder outside the readers
   tree (``D:\\vesuvius_data\\outputs\\<pack_id>\\``), so no reader can open the key. The key is
   written and renamed into place before the reader folders are.
5. Scores returned verdicts against the key (:func:`score_blind_pack`). Descriptive only: per-arm
   means by slab and target group, seamless control false calls, recto-minus-bleed contrasts and
   paired arm differences on matched targets, the input to the "Phase 1B must be visibly sharper than
   Arm T" stop rule, with the readers, model families and targets each number rests on. The decision
   stays with the owner.

Torch is imported lazily (checkpoint and Arm T arms only), so importing this module stays torch-free.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import platform
import re
import secrets
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_orientation_audit as oa
from vesuvius_lab import tifxyz

KEY_SCHEMA = "vesuvius_ink3d_blind_check_key/v2"
RECEIPT_SCHEMA = "vesuvius_ink3d_blind_check_receipt/v2"
VERDICT_SCHEMA = "vesuvius_ink3d_blind_check_verdict/v2"
SCORE_SCHEMA = "vesuvius_ink3d_blind_check_score/v2"
PLAN_SCHEMA = "vesuvius_ink3d_blind_check_plan/v2"

S3_HTTPS = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
CT_URL_PATTERN = re.compile(
    re.escape(S3_HTTPS) + r"/(?P<scroll>[A-Za-z0-9_.-]+)/volumes/(?P<volume>\d{14})-[A-Za-z0-9_.-]+\.zarr/0"
)
OPEN_DATA_PATH = re.compile(r"vesuvius-challenge-open-data/(?P<scroll>[A-Za-z0-9_.-]+)/")
DEFAULT_READERS_ROOT = Path(r"C:\vesuvius_readers")
NORMAL_CONVENTION = "row_cross_col"
PIXEL_CONVENTION = "center"
MAX_READER_PACK_BYTES = 50 * 1024 * 1024  # per reader slot: each blind-reader folder stays under 50 MB
MIN_LEGIBLE_PANEL_PX = 512  # MAIN-043: >= 512 px (~4.8 mm at 9.362 um) for legible multi-letter Greek span
DEFAULT_PANEL_PX = 512
DEFAULT_ROI_SIZE = 640  # 512 + 2*32 = 576 <= 640, tiled legally via <= 256^3 crops
DEFAULT_DISPLAY_SCALE = 1
DISPLAY_FLIPS = ("none", "vertical", "horizontal", "both")
PLAIN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
PANEL_UID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
WINDOWS_RESERVED_NAMES = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))})
MIN_NAME_CHARS = 3  # arm and target names: long enough that the leak check can look for every one of them
MAX_UID_CHARS = 120  # <arm>__<target>__<kind>, the float map file name in the keyholder folder
MAX_KEY_PATH_CHARS = 240  # stay clear of the Windows 260-character path limit
BLIND_OPT_IN_SCROLLS = frozenset({"PHerc0306B"})  # blind controls: rendered only on explicit opt-in, in their own group
STAGING_SUFFIX = ".partial"
MIN_CONTROL_TILES_PER_SIDE = 3  # a shuffled control has at least 3 x 3 tiles, every one moved
DEFAULT_SNAP_TOLERANCE_VX = 24.0
DEFAULT_MAX_SNAP_VX = 128.0
DECISIVE_WITNESS_MARGIN = 0.05  # the orientation witness's own margin for a decisive radial fraction
ARM_T_NAME = "arm_t"
ARM_T_INCUMBENT = {
    "models": ("reader-v3", "reader-v4"),
    "ensemble_mode": "mean",
    "four_way": True,
    "crop_size": 256,
    "stride": 128,
    "s_stride": 4,
}

KNOWN_ANSWER = "known_answer"
TRANSFER_LOWER23 = "transfer_lower23"
EVAL_CLEAN = "eval_clean"
BLIND_OPT_IN = "blind_opt_in"
TARGET_GROUPS = (KNOWN_ANSWER, TRANSFER_LOWER23, EVAL_CLEAN, BLIND_OPT_IN)
DEFAULT_GROUPS = (KNOWN_ANSWER, TRANSFER_LOWER23)


@dataclass(frozen=True)
class SlabSpec:
    """A thin slab: ``center_um`` along n_recto, sampled at ``center_um + tap`` for each tap, reduced by max."""

    name: str
    center_um: float
    taps_um: tuple[float, ...]


SLABS: tuple[SlabSpec, ...] = (
    SlabSpec("recto_0um", 0.0, (-16.0, -8.0, 0.0, 8.0, 16.0)),
    SlabSpec("verso_bleed_m28um", -28.0, (-4.0, 0.0, 4.0)),
    SlabSpec("wrap_bleed_p48um", 48.0, (-16.0, -8.0, 0.0, 8.0, 16.0)),
)
RECTO_SLAB = SLABS[0].name
BLEED_SLABS = tuple(s.name for s in SLABS[1:])
CONTROL_KIND = "control_seamless_null"
BANNED_CONTROL_KINDS = frozenset({"control_tile_shuffled"})
DEFAULT_CONTROL_METHOD = "seamless_z_reversed_null"
PANEL_KINDS = (*(s.name for s in SLABS), CONTROL_KIND)

SCORE_RUBRIC = {
    0: "nothing ink-like: blank, uniform haze, speckle or fibre texture only",
    1: "diffuse blobs or fragments with no stroke structure",
    2: "stroke-like structure: segments, arcs or junctions of fairly even width that could be parts of letters",
    3: "clear letter forms or unmistakable letter parts: several joined strokes making a recognisable shape",
}
SHARPNESS_RUBRIC = {
    0: "nothing to judge: no structure visible",
    1: "very soft: glow or haze, edges spread over many pixels",
    2: "moderate: structure visible but edges soft, ragged or doubled",
    3: "crisp: thin strokes with clean, well-defined edges",
}


class PlanError(RuntimeError):
    """A target cannot be rendered (missing mesh, no surface in the ROI, no fully covered window)."""


class TargetIntegrityError(PlanError):
    """A frozen known-answer target does not match its approved mesh or location. Never skipped."""


def _windows_safe(value: str) -> bool:
    """No trailing dot (Windows strips it, so ``a.`` and ``a`` name one folder) and no device stem (``NUL``, ``COM1.x``)."""
    return not value.endswith(".") and value.split(".")[0].upper() not in WINDOWS_RESERVED_NAMES


def check_plain_name(value: str, what: str, *, min_chars: int = 1) -> str:
    """Refuse a name that could leave its folder or hide a path: letters, digits, ``_ . -``, 1-64 characters.

    Also refuses ``..``, a trailing dot and Windows device names, and names shorter than ``min_chars``.
    """
    if (
        not isinstance(value, str)
        or PLAIN_NAME.fullmatch(value) is None
        or ".." in value
        or not _windows_safe(value)
        or len(value) < int(min_chars)
    ):
        raise ValueError(
            f"{what} must be a plain name of {min_chars}-64 characters ({PLAIN_NAME.pattern}; no '..', "
            f"trailing dot or Windows device name), got {value!r}"
        )
    return value


def check_panel_uid(uid: str) -> str:
    """A panel uid (``<arm>__<target>__<kind>``) names a float map file: plain characters, at most ``MAX_UID_CHARS``."""
    if not isinstance(uid, str) or PANEL_UID.fullmatch(uid) is None or ".." in uid or not _windows_safe(uid):
        raise ValueError(f"panel uid {uid!r} is not a plain file name")
    if len(uid) > MAX_UID_CHARS:
        raise ValueError(f"panel uid {uid!r} has {len(uid)} characters (limit {MAX_UID_CHARS}): shorten the arm or target name")
    return uid


# ------------------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BlindTarget:
    """One surface region to render. ``mesh`` is a tifxyz folder, relative to the data root unless absolute.

    The region is centred on ``center_zyx`` (L0 voxels) or on the mesh point at render pixel
    ``center_uv_rc``. ``base_shift_um`` moves the surface along the raw mesh normal before the slab
    offsets, as ``normal_snap_um`` does in the Stage 1 evaluator. A known-answer target pins its mesh
    by ``expected_mesh_sha256`` (``tifxyz.content_sha256``), so a replaced mesh cannot keep its label.
    """

    name: str
    group: str
    scroll: str
    volume_id: str
    pitch_um: float
    ct_url: str
    mesh: str
    center_zyx: tuple[int, int, int] | None = None
    center_uv_rc: tuple[int, int] | None = None
    mesh_url: str = ""
    base_shift_um: float = 0.0
    display_flip: str = "none"
    note: str = ""
    expected_mesh_sha256: str = ""

    def __post_init__(self) -> None:
        check_plain_name(self.name, "target name", min_chars=MIN_NAME_CHARS)
        if self.group not in TARGET_GROUPS:
            raise ValueError(f"{self.name}: group must be one of {TARGET_GROUPS}, got {self.group!r}")
        if (self.center_zyx is None) == (self.center_uv_rc is None):
            raise ValueError(f"{self.name}: give exactly one of center_zyx and center_uv_rc")
        if self.display_flip not in DISPLAY_FLIPS:
            raise ValueError(f"{self.name}: display_flip must be one of {DISPLAY_FLIPS}")
        if not self.pitch_um > 0:
            raise ValueError(f"{self.name}: pitch_um must be positive")


def _transfer_target(
    scroll: str, volume_id: str, pitch_um: float, zarr_dir: str, batch: str, patch: str, seed_xyz: tuple[int, int, int]
) -> BlindTarget:
    x, y, z = seed_xyz
    return BlindTarget(
        name=f"{scroll}_lower23",
        group=TRANSFER_LOWER23,
        scroll=scroll,
        volume_id=volume_id,
        pitch_um=pitch_um,
        ct_url=f"{S3_HTTPS}/{scroll}/volumes/{zarr_dir}/0",
        mesh=f"outputs/{batch}/colab_out/patches/{patch}",
        center_zyx=(z, y, x),
        note=f"lower-2/3 VC3D grown patch {patch} (grown on the canonical volume), centred on its seed",
    )


TARGETS: tuple[BlindTarget, ...] = (
    BlindTarget(
        name="PHerc0846B_apanta",
        group=KNOWN_ANSWER,
        scroll="PHerc0846B",
        volume_id="20250804142305",
        pitch_um=9.362,
        ct_url=f"{S3_HTTPS}/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0",
        mesh="cache/pherc0846b-awarded-20261124/input/PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750",
        center_zyx=(6902, 3248, 3814),
        note="awarded 'apanta' line; centre of the Stage 0 known-answer cube (origin 6774,3120,3686)",
        expected_mesh_sha256="8ca3b8f2af858f864b8c5f080b7a36e5f6d20b441cf305ea8b40ef79e548423d",
    ),
    BlindTarget(
        name="PHerc0211_crop1711",
        group=KNOWN_ANSWER,
        scroll="PHerc0211",
        volume_id="20250821151803",
        pitch_um=9.362,
        ct_url=f"{S3_HTTPS}/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0",
        mesh="cache/ka3d_known_answers/pherc0211_crop1711",
        mesh_url=(
            f"{S3_HTTPS}/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/"
            "20261028201525-on-20250821151803-9.362um.tifxyz"
        ),
        center_zyx=(8386, 3578, 3211),
        note="crop1711 lines 1-3; centre of the Stage 0 known-answer cube (origin 8258,3450,3083), lower 2/3",
        expected_mesh_sha256="9b2c46547e98afc1acbfea6c5d457f15ccb6d851afeb6842c62f785970942e32",
    ),
    _transfer_target(
        "PHerc0268", "20251110183117", 8.64, "20251110183117-8.640um-1.2m-116keV-masked.zarr",
        "eligible-growth-batch6-pherc0268-pherc0800-20261127", "PHerc0268_z5500_f70", (8245, 8225, 5497),
    ),
    _transfer_target(
        "PHerc0800", "20250521135224", 8.64, "20250521135224-8.640um-1.2m-116keV-masked.zarr",
        "eligible-growth-batch6-pherc0268-pherc0800-20261127", "PHerc0800_z8800_f70", (3638, 3256, 8800),
    ),
    _transfer_target(
        "PHerc1218", "20250521120456", 8.64, "20250521120456-8.640um-1.2m-116keV-masked.zarr",
        "eligible-growth-batch3-pherc0125-pherc1218-20261127", "PHerc1218_z7700_f70", (2864, 3035, 7700),
    ),
    _transfer_target(
        "PHerc0125", "20250821151825", 9.362, "20250821151825-9.362um-1.2m-113keV-masked.zarr",
        "eligible-growth-batch3-pherc0125-pherc1218-20261127", "PHerc0125_z8200_f70", (5182, 5163, 8199),
    ),
    _transfer_target(
        "PHerc0813", "20250821151723", 9.362, "20250821151723-9.362um-1.2m-113keV-masked.zarr",
        "eligible-growth-batch2-pherc0813-pherc0358-20261127", "PHerc0813_z6800_f70", (5423, 6182, 6800),
    ),
    BlindTarget(
        name="PHerc0139_w040",
        group=EVAL_CLEAN,
        scroll="PHerc0139",
        volume_id="20250728140407",
        pitch_um=9.362,
        ct_url=f"{S3_HTTPS}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        mesh="cache/ink3d_blind_check/meshes/PHerc0139_w040",
        mesh_url=(
            f"{S3_HTTPS}/PHerc0139/segments/20250831000000-w040_2025083102/mesh/"
            "20250831000000-on-20250728140407-9.362um-t2.tifxyz"
        ),
        center_zyx=(3261, 2739, 2362),
        note="centre of the Stage 1 bank eval crop at origin 3165,2643,2266 (192^3, normal_snap 0 um)",
    ),
    BlindTarget(
        name="PHerc0139_w044",
        group=EVAL_CLEAN,
        scroll="PHerc0139",
        volume_id="20250728140407",
        pitch_um=9.362,
        ct_url=f"{S3_HTTPS}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        mesh="cache/ink3d_blind_check/meshes/PHerc0139_w044",
        mesh_url=(
            f"{S3_HTTPS}/PHerc0139/segments/20260115000000-w044_2026011522/mesh/"
            "20260115000000-on-20250728140407-9.362um-t2.tifxyz"
        ),
        center_zyx=(6397, 4064, 4450),
        base_shift_um=4.0,
        note="centre of the Stage 1 bank eval crop at origin 6301,3968,4354 (192^3, normal_snap +4 um)",
    ),
    BlindTarget(
        name="PHerc0306B_line1",
        group=BLIND_OPT_IN,
        scroll="PHerc0306B",
        volume_id="20250521133212",
        pitch_um=8.64,
        ct_url=f"{S3_HTTPS}/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0",
        mesh="cache/ink3d_blind_check/meshes/PHerc0306B_line1",
        mesh_url=(
            f"{S3_HTTPS}/PHerc0306B/segments/20261028110559-w074own_touchup_V5Rc/mesh/"
            "20261028110559-on-20250521133212-8.64um.tifxyz"
        ),
        center_uv_rc=(2530, 3190),
        display_flip="vertical",
        note="line 1 of the published surface (rows 2300:2760); blind control, rendered only on explicit opt-in",
    ),
)
TARGETS_BY_NAME: dict[str, BlindTarget] = {t.name: t for t in TARGETS}


def select_targets(
    *,
    groups: Sequence[str] = DEFAULT_GROUPS,
    names: Sequence[str] | None = None,
    include_pherc0306b: bool = False,
) -> list[BlindTarget]:
    """The default targets of ``groups`` (or exactly ``names``). PHerc0306B needs ``include_pherc0306b``."""
    unknown_groups = sorted(set(groups) - set(TARGET_GROUPS))
    if unknown_groups:
        raise ValueError(f"unknown target groups {unknown_groups}; choose from {TARGET_GROUPS}")
    if names:
        missing = sorted(set(names) - set(TARGETS_BY_NAME))
        if missing:
            raise ValueError(f"unknown targets {missing}; choose from {sorted(TARGETS_BY_NAME)}")
        chosen = [TARGETS_BY_NAME[n] for n in dict.fromkeys(names)]
    else:
        chosen = [t for t in TARGETS if t.group in groups]
        if include_pherc0306b and not any(t.group == BLIND_OPT_IN for t in chosen):
            chosen += [t for t in TARGETS if t.group == BLIND_OPT_IN]
    for t in chosen:
        if t.scroll == "PHerc0306B" and not include_pherc0306b:
            raise ValueError("PHerc0306B is a blind control: pass include_pherc0306b=True (--include-pherc0306b) to render it")
    if not chosen:
        raise ValueError("no targets selected")
    return chosen


def apply_target_overrides(
    targets: Sequence[BlindTarget],
    *,
    meshes: Mapping[str, str] | None = None,
    centers_zyx: Mapping[str, tuple[int, int, int]] | None = None,
) -> list[BlindTarget]:
    """Replace the mesh folder or the centre of named targets (names must be among ``targets``).

    A known-answer target's centre is frozen; its mesh may be given from another folder, but planning
    still refuses any mesh whose content differs from the pinned one.
    """
    names = {t.name for t in targets}
    for label, mapping in (("mesh", meshes), ("center", centers_zyx)):
        stray = sorted(set(mapping or {}) - names)
        if stray:
            raise ValueError(f"{label} override for targets that are not selected: {stray}")
    frozen = sorted(t.name for t in targets if t.group == KNOWN_ANSWER and centers_zyx and t.name in centers_zyx)
    if frozen:
        raise ValueError(f"known-answer targets are frozen; their centre cannot be moved: {frozen}")
    out = []
    for t in targets:
        if meshes and t.name in meshes:
            t = replace(t, mesh=str(meshes[t.name]))
        if centers_zyx and t.name in centers_zyx:
            t = replace(t, center_zyx=tuple(int(v) for v in centers_zyx[t.name]), center_uv_rc=None)
        out.append(t)
    return out


# ------------------------------------------------------------------------------------------
# Inputs: CT and meshes
# ------------------------------------------------------------------------------------------


class CtSource(Protocol):
    """A read-only L0 volume: ``shape`` (z, y, x) and ``read(lo, hi)`` of a half-open box.

    It must also declare what it reads: ``url`` (the array it fetches from) and ``chunks`` (z, y, x), the
    blocks it fetches and caches whole. Planning refuses a source that does not, since the reserve
    check has to cover every slice the reader will fetch. A reader that fetches exactly the box it is
    asked for declares chunks of 1.
    """

    shape: Any
    url: str
    chunks: Any

    def read(self, lo: Any, hi: Any) -> np.ndarray: ...


def ct_cache_dir(target: BlindTarget, data_root: Path | str) -> Path:
    """The disk chunk cache of the target's CT: keyed by the full L0 URL, so two arrays never share one."""
    tag = hashlib.sha256(target.ct_url.rstrip("/").encode("utf-8")).hexdigest()[:12]
    return Path(data_root) / "cache" / "ink3d_blind_check" / "zarr" / f"{target.scroll}_{target.volume_id}_L0_{tag}"


def open_http_ct(target: BlindTarget, data_root: Path) -> CtSource:
    """The target's L0 zarr over anonymous HTTPS, with a disk chunk cache under the data root."""
    from vesuvius_lab.surface_growth import HttpZarrReader

    return HttpZarrReader(target.ct_url, ct_cache_dir(target, data_root))


def check_ct_source(target: BlindTarget, ct: Any) -> dict[str, Any]:
    """The opened CT source must read the target's own URL and declare its fetch chunks. Reads no voxels."""
    context = f"ink3d blind check target {target.name}"
    url = getattr(ct, "url", None)
    if not isinstance(url, str) or url.rstrip("/") != target.ct_url.rstrip("/"):
        raise fw.HoldoutViolationError(f"{context}: the CT source reads {url!r}, not the target's CT {target.ct_url!r}")
    try:
        chunks = tuple(int(v) for v in getattr(ct, "chunks", None))
    except TypeError:
        chunks = ()
    if len(chunks) != 3 or min(chunks) < 1:
        raise fw.HoldoutViolationError(
            f"{context}: the CT source declares no (z, y, x) fetch chunks, so the slices it would fetch cannot be checked"
        )
    shape = tuple(int(v) for v in ct.shape)
    if len(shape) != 3 or min(shape) < 1:
        raise fw.HoldoutViolationError(f"{context}: the CT source has shape {shape}, not a 3D volume")
    return {"ct_source_url": url.rstrip("/"), "fetch_chunks_zyx": list(chunks), "ct_shape_zyx": list(shape)}


def check_mesh_provenance(target: BlindTarget, mesh: tifxyz.Tifxyz, firewall: fw.HoldoutFirewall) -> dict[str, Any]:
    """Refuse a mesh whose own metadata says it was grown on another volume or scroll.

    VC3D growth records ``target_volume`` (it starts with the volume id) and the open-data path of its
    normal grids (it names the scroll). A mesh without either is ``not_recorded``; a known-answer
    target is pinned by content instead.
    """
    meta = mesh.meta if isinstance(mesh.meta, dict) else {}
    out: dict[str, Any] = {"status": "not_recorded", "mesh_target_volume": None, "mesh_scroll": None}
    target_volume = str(meta.get("target_volume") or "")
    if target_volume:
        out["mesh_target_volume"] = target_volume
        found = re.match(r"\d{14}", target_volume)
        if found and found.group(0) != str(target.volume_id):
            raise TargetIntegrityError(
                f"{target.name}: the mesh was grown on volume {found.group(0)}, not the target's volume {target.volume_id}"
            )
    params = meta.get("vc_gsfs_params") if isinstance(meta.get("vc_gsfs_params"), dict) else {}
    grid = OPEN_DATA_PATH.search(str(params.get("normal_grid_path") or ""))
    if grid:
        scroll = grid.group("scroll")
        out["mesh_scroll"] = scroll
        if firewall.resolve_physical_parent(scroll) != firewall.resolve_record_parent(target.scroll, volume_id=target.volume_id):
            raise TargetIntegrityError(f"{target.name}: the mesh was grown on {scroll}, not on {target.scroll}")
    if out["mesh_target_volume"] or out["mesh_scroll"]:
        out["status"] = "matches_target"
    return out


def resolve_mesh_path(target: BlindTarget, data_root: Path) -> Path:
    path = Path(target.mesh)
    return path if path.is_absolute() else Path(data_root) / path


def load_target_mesh(target: BlindTarget, data_root: Path, *, allow_download: bool = True) -> tuple[tifxyz.Tifxyz, Path]:
    """Read the target's tifxyz mesh, downloading it from ``mesh_url`` into its folder if absent."""
    folder = resolve_mesh_path(target, data_root)
    if not (folder / "meta.json").is_file():
        if not (target.mesh_url and allow_download):
            raise PlanError(f"{target.name}: mesh folder {folder} is missing and there is no URL to fetch it from")
        from vesuvius_lab import ink3d_dataset as ds

        ds._download_http_tifxyz(target.mesh_url, folder)
    return tifxyz.read_tifxyz(folder), folder


def _canonical_l0_url(firewall: fw.HoldoutFirewall, parent: str) -> str:
    for entry in firewall.raw_manifest.get("volumes") or []:
        if str(entry.get("scroll_id")) == parent:
            return str(entry["s3_base"]).rstrip("/") + "/0"
    raise fw.HoldoutViolationError(f"{parent} has no s3_base in the holdout manifest")


def check_known_answer_record(target: BlindTarget) -> None:
    """A built-in target keeps its group; a built-in known-answer target is frozen but for its mesh folder.

    Every known-answer target pins its mesh by content, and a target that is not built in may not
    reuse a built-in known-answer pin, so no other region can be rendered under a frozen label.
    """
    builtin = TARGETS_BY_NAME.get(target.name)
    if builtin is not None and target.group != builtin.group:
        raise TargetIntegrityError(f"{target.name}: a built-in target stays in its group {builtin.group!r}, got {target.group!r}")
    builtin_pins = {t.expected_mesh_sha256 for t in TARGETS if t.group == KNOWN_ANSWER and t.expected_mesh_sha256}
    if builtin is None and target.expected_mesh_sha256 in builtin_pins:
        raise TargetIntegrityError(f"{target.name}: reuses a built-in known-answer mesh pin under another name")
    if target.group != KNOWN_ANSWER:
        return
    if not target.expected_mesh_sha256:
        raise TargetIntegrityError(f"{target.name}: a known-answer target must pin its mesh (expected_mesh_sha256)")
    if builtin is not None and replace(target, mesh=builtin.mesh) != builtin:
        raise TargetIntegrityError(
            f"{target.name}: a built-in known-answer target is frozen; only its mesh folder may change (its content stays pinned)"
        )


def check_target_identity(
    target: BlindTarget, firewall: fw.HoldoutFirewall, *, allow_blind_opt_in: bool = False
) -> dict[str, Any]:
    """Bind the target to the volume it will actually read. Runs before any mesh or CT is opened.

    The CT URL must be an open-data L0 array whose scroll and volume resolve to the same physical
    parent as the target's declared scroll and volume; sealed scrolls are refused under any of those
    names; on a Grand Prize scroll the URL, volume and pitch must be the manifest's canonical ones; a
    blind control (PHerc0306B, under any of those names) needs ``allow_blind_opt_in`` and must stay in
    the blind opt-in group; known-answer records are checked by :func:`check_known_answer_record`.
    """
    context = f"ink3d blind check target {target.name}"
    if target.group == BLIND_OPT_IN and not allow_blind_opt_in:
        raise fw.HoldoutViolationError(f"{context}: {target.scroll} is a blind control, rendered only on explicit opt-in")
    check_known_answer_record(target)
    firewall.assert_not_sealed(target.scroll, context=context)
    parent = firewall.resolve_record_parent(target.scroll, volume_id=target.volume_id)
    firewall.assert_not_sealed(parent, context=context)
    match = CT_URL_PATTERN.fullmatch(target.ct_url)
    if match is None:
        raise fw.HoldoutViolationError(
            f"{context}: CT {target.ct_url!r} is not an open-data L0 array (<bucket>/<scroll>/volumes/<volume>-*.zarr/0)"
        )
    url_scroll, url_volume = match.group("scroll"), match.group("volume")
    firewall.assert_not_sealed(url_scroll, context=context)
    url_parent = firewall.resolve_record_parent(url_scroll, volume_id=url_volume)
    firewall.assert_not_sealed(url_parent, context=context)
    blind = sorted({target.scroll, parent, url_scroll, url_parent} & BLIND_OPT_IN_SCROLLS)
    if blind and not allow_blind_opt_in:
        raise fw.HoldoutViolationError(f"{context}: {blind} is a blind control, rendered only on explicit opt-in")
    if blind and target.group != BLIND_OPT_IN:
        raise fw.HoldoutViolationError(f"{context}: {blind} is a blind control and stays in the {BLIND_OPT_IN!r} group")
    if parent in firewall.gp_volumes:
        spec = firewall.gp_volumes[parent]
        if str(target.volume_id) != spec.listed_volume_id:
            raise fw.HoldoutViolationError(
                f"NON-CANONICAL GP VOLUME VIOLATION in {context}: {parent} volume {target.volume_id!r} "
                f"is not the canonical {spec.listed_volume_id!r}"
            )
        if abs(spec.pitch_um - float(target.pitch_um)) > 1e-6:
            raise fw.HoldoutViolationError(
                f"{context}: pitch {target.pitch_um} um disagrees with the canonical {spec.pitch_um} um of {parent}"
            )
        canonical = _canonical_l0_url(firewall, parent)
        if target.ct_url.rstrip("/") != canonical:
            raise fw.HoldoutViolationError(f"{context}: CT {target.ct_url!r} is not the canonical L0 array {canonical!r}")
    if url_volume != str(target.volume_id) or url_parent != parent:
        raise fw.HoldoutViolationError(
            f"{context}: the CT URL names {url_scroll}/{url_volume} (parent {url_parent}), "
            f"not the declared {target.scroll}/{target.volume_id} (parent {parent})"
        )
    return {
        "scroll": target.scroll,
        "volume_id": target.volume_id,
        "physical_parent": parent,
        "ct_url_scroll": url_scroll,
        "ct_url_volume_id": url_volume,
        "gp_volume": parent in firewall.gp_volumes,
        "sealed_check": "passed",
    }


def fetched_z_range(z0: int, z1: int, chunk_z: int | None, depth: int | None = None) -> tuple[int, int]:
    """The z slices a chunked reader actually fetches (and caches) for ``[z0, z1)``: rounded out to whole chunks."""
    if not chunk_z or int(chunk_z) <= 1:
        return int(z0), int(z1)
    cz = int(chunk_z)
    lo = (int(z0) // cz) * cz
    hi = -(-int(z1) // cz) * cz
    if depth is not None:
        hi = min(hi, int(depth))
    return lo, hi


def check_target_firewall(
    target: BlindTarget,
    roi_origin_zyx: tuple[int, int, int],
    roi_size: int,
    firewall: fw.HoldoutFirewall,
    *,
    ct_shape_zyx: tuple[int, int, int] | None = None,
    ct_chunks_zyx: Sequence[int] | None = None,
    allow_blind_opt_in: bool = False,
) -> dict[str, Any]:
    """The identity check, then the reserve check on every slice the CT read will fetch. Runs before any CT voxel is read.

    The predictors pad by edge replication, never by reading more, so the box read is the ROI. A
    chunked reader fetches (and caches on disk) whole chunks, so ``[z0, z0 + roi_size)`` is rounded out
    to the chunk grid (``ct_chunks_zyx``) before it is checked with no halo and the 32-voxel moat: the
    last fetched slice must stay below ``z_holdout_min - 32``.
    """
    context = f"ink3d blind check target {target.name}"
    record = check_target_identity(target, firewall, allow_blind_opt_in=allow_blind_opt_in)
    z0 = int(roi_origin_zyx[0])
    chunk_z = int(ct_chunks_zyx[0]) if ct_chunks_zyx is not None else None
    depth = int(ct_shape_zyx[0]) if ct_shape_zyx is not None else None
    f0, f1 = fetched_z_range(z0, z0 + int(roi_size), chunk_z, depth)
    reserve = firewall.assert_outside_reserved_top_third(target.scroll, f0, f1, volume_id=target.volume_id, context=context)
    if record["gp_volume"] and ct_shape_zyx is not None:
        spec = firewall.gp_volumes[record["physical_parent"]]
        if tuple(int(v) for v in ct_shape_zyx) != tuple(spec.shape_zyx_l0):
            raise fw.HoldoutViolationError(
                f"{context}: CT shape {tuple(ct_shape_zyx)} is not the canonical L0 shape {spec.shape_zyx_l0}"
            )
    record.update(reserve)
    record.update(
        {
            "roi_z_half_open": [z0, z0 + int(roi_size)],
            "fetched_z_half_open": [f0, f1],
            "fetch_chunk_z": chunk_z,
            "manifest_sha256": firewall.manifest_sha256,
        }
    )
    return record


# ------------------------------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------------------------------


def roi_origin_for(center_zyx: Sequence[float], roi_size: int, volume_shape_zyx: Sequence[int]) -> tuple[int, int, int]:
    """Origin of a ``roi_size`` cube centred on ``center_zyx``, shifted (never shrunk) to stay inside the volume."""
    origin = []
    for c, n in zip(center_zyx, volume_shape_zyx, strict=True):
        if int(n) < roi_size:
            raise PlanError(f"volume axis of {n} voxels is smaller than the {roi_size}-voxel ROI")
        o = round(float(c)) - roi_size // 2
        origin.append(min(max(o, 0), int(n) - roi_size))
    return origin[0], origin[1], origin[2]


def slab_shifts_um(slab: SlabSpec, recto_sign: int, base_shift_um: float = 0.0) -> list[float]:
    """Signed offsets along the raw ``row_cross_col`` normal for each tap, as the Stage 1 evaluator forms them."""
    if recto_sign not in (1, -1):
        raise ValueError(f"recto_sign must be +1 or -1, got {recto_sign!r}")
    return [float(base_shift_um) + recto_sign * float(slab.center_um) + float(tap) for tap in slab.taps_um]


def _tap_coords(points: np.ndarray, normals: np.ndarray, shift_um: float, pitch_um: float, origin_zyx) -> np.ndarray:
    s_vx = float(shift_um) / float(pitch_um)
    oz, oy, ox = (float(v) for v in origin_zyx)
    return np.stack(
        [
            points[2] + s_vx * normals[2] - oz,
            points[1] + s_vx * normals[1] - oy,
            points[0] + s_vx * normals[0] - ox,
        ]
    )


def _inside(coords: np.ndarray, shape_zyx: Sequence[int], margin: float) -> np.ndarray:
    ok = np.ones(coords.shape[1:], dtype=bool)
    for axis in range(3):
        ok &= (coords[axis] >= margin) & (coords[axis] <= int(shape_zyx[axis]) - 1 - margin)
    return ok


def slab_coverage(
    points: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    slab: SlabSpec,
    *,
    recto_sign: int,
    pitch_um: float,
    roi_origin_zyx: Sequence[int],
    roi_shape_zyx: Sequence[int],
    base_shift_um: float = 0.0,
    edge_margin_vx: float = 0.0,
) -> np.ndarray:
    """Pixels where every tap of ``slab`` lands inside the ROI, at least ``edge_margin_vx`` from its faces."""
    covered = np.asarray(valid, dtype=bool).copy()
    for shift in slab_shifts_um(slab, recto_sign, base_shift_um):
        coords = _tap_coords(points, normals, shift, pitch_um, roi_origin_zyx)
        covered &= _inside(coords, roi_shape_zyx, edge_margin_vx)
    return covered


def sample_slab(
    volume_zyx: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    slab: SlabSpec,
    *,
    recto_sign: int,
    pitch_um: float,
    roi_origin_zyx: Sequence[int],
    base_shift_um: float = 0.0,
    edge_margin_vx: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Max over the slab's taps of trilinear samples of ``volume_zyx``; 0 where any tap leaves the ROI."""
    vol = np.asarray(volume_zyx, dtype=np.float32)
    covered = np.asarray(valid, dtype=bool).copy()
    best = np.full(covered.shape, -np.inf, dtype=np.float32)
    for shift in slab_shifts_um(slab, recto_sign, base_shift_um):
        coords = _tap_coords(points, normals, shift, pitch_um, roi_origin_zyx)
        covered &= _inside(coords, vol.shape, edge_margin_vx)
        values = ndimage.map_coordinates(
            vol, coords.reshape(3, -1), order=1, mode="nearest", prefilter=False
        ).reshape(covered.shape)
        best = np.maximum(best, values.astype(np.float32))
    return np.where(covered, best, 0.0).astype(np.float32), covered


def choose_window(cover: np.ndarray, size: int, anchor_rc: tuple[float, float]) -> tuple[int, int] | None:
    """Top-left of the ``size`` x ``size`` window fully inside ``cover`` whose centre is nearest ``anchor_rc``."""
    h, w = cover.shape
    if size <= 0 or h < size or w < size:
        return None
    integral = np.zeros((h + 1, w + 1), dtype=np.int64)
    integral[1:, 1:] = np.cumsum(np.cumsum(cover.astype(np.int64), axis=0), axis=1)
    sums = integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
    rows, cols = np.nonzero(sums == size * size)
    if rows.size == 0:
        return None
    half = (size - 1) / 2.0
    d2 = (rows + half - float(anchor_rc[0])) ** 2 + (cols + half - float(anchor_rc[1])) ** 2
    pick = int(np.lexsort((cols, rows, d2))[0])
    return int(rows[pick]), int(cols[pick])


def _pixel_span(node_lo: int, node_hi: int, stride: float) -> tuple[int, int]:
    """Render pixels (``center`` convention) whose positions fall between grid nodes ``node_lo`` and ``node_hi``."""
    start = math.ceil(node_lo * stride - 0.5)
    stop = math.floor(node_hi * stride - 0.5) + 1
    return max(0, start), stop


@dataclass
class TargetPlan:
    """Everything fixed per target before any prediction: ROI, firewall record, recto sign and panel window."""

    target: BlindTarget
    mesh_path: str
    mesh_content_sha256: str
    mesh_provenance: dict[str, Any]
    mesh_grid_shape: tuple[int, int]
    mesh_stride: float
    volume_shape_zyx: tuple[int, int, int]
    center_zyx: tuple[float, float, float]
    requested_center_zyx: tuple[float, float, float]
    snap_distance_vx: float
    roi_origin_zyx: tuple[int, int, int]
    roi_size: int
    firewall: dict[str, Any]
    recto_sign: int
    recto_sign_source: str
    recto_sign_status: str
    recto_sign_notes: list[str]
    witness_whole_mesh: dict[str, Any]
    witness_local: dict[str, Any] | None
    window_rc: tuple[int, int]
    panel_px: int
    anchor_rc: tuple[float, float]
    anchor_distance_vx: float
    edge_margin_vx: int
    points: np.ndarray = field(repr=False)
    normals: np.ndarray = field(repr=False)
    warnings: list[str] = field(default_factory=list)
    # The full covered patch, kept so the window can be re-chosen at a smaller common size.
    patch_rc0: tuple[int, int] = (0, 0)
    patch_points: np.ndarray | None = field(default=None, repr=False)
    patch_normals: np.ndarray | None = field(default=None, repr=False)
    cover: np.ndarray | None = field(default=None, repr=False)

    def summary(self) -> dict[str, Any]:
        t = self.target
        return {
            "name": t.name,
            "group": t.group,
            "scroll": t.scroll,
            "volume_id": t.volume_id,
            "pitch_um": t.pitch_um,
            "ct_url": t.ct_url,
            "note": t.note,
            "mesh_path": self.mesh_path,
            "mesh_url": t.mesh_url,
            "mesh_content_sha256": self.mesh_content_sha256,
            "mesh_provenance": self.mesh_provenance,
            "mesh_grid_shape": list(self.mesh_grid_shape),
            "mesh_stride": self.mesh_stride,
            "volume_shape_zyx": list(self.volume_shape_zyx),
            "center_zyx": [round(float(v), 2) for v in self.center_zyx],
            "requested_center_zyx": [round(float(v), 2) for v in self.requested_center_zyx],
            "surface_distance_from_requested_centre_vx": round(self.snap_distance_vx, 2),
            "center_uv_rc": list(t.center_uv_rc) if t.center_uv_rc is not None else None,
            "roi_origin_zyx": list(self.roi_origin_zyx),
            "roi_size": self.roi_size,
            "firewall": self.firewall,
            "recto_sign": self.recto_sign,
            "recto_sign_source": self.recto_sign_source,
            "recto_sign_status": self.recto_sign_status,
            "recto_sign_notes": list(self.recto_sign_notes),
            "witness_whole_mesh": self.witness_whole_mesh,
            "witness_local": self.witness_local,
            "base_shift_um": t.base_shift_um,
            "window_rc": list(self.window_rc),
            "panel_px": self.panel_px,
            "panel_mm": round(self.panel_px * t.pitch_um / 1000.0, 3),
            "anchor_rc": [round(float(v), 1) for v in self.anchor_rc],
            "anchor_distance_vx": round(self.anchor_distance_vx, 2),
            "edge_margin_vx": self.edge_margin_vx,
            "display_flip": t.display_flip,
            "warnings": list(self.warnings),
        }


def _target_center_zyx(target: BlindTarget, mesh: tifxyz.Tifxyz) -> tuple[float, float, float]:
    if target.center_zyx is not None:
        return tuple(float(v) for v in target.center_zyx)  # type: ignore[return-value]
    r, c = (int(v) for v in target.center_uv_rc)  # type: ignore[union-attr]
    pix_h, pix_w = mesh.pixel_shape
    if not (0 <= r < pix_h - 1 and 0 <= c < pix_w - 1):
        raise PlanError(f"{target.name}: centre pixel {(r, c)} is outside the mesh render grid {(pix_h, pix_w)}")
    patch = tifxyz.pixel_surface(
        mesh, (r, r + 1), (c, c + 1), normal_convention=NORMAL_CONVENTION, pixel_convention=PIXEL_CONVENTION
    )
    if not bool(patch.valid[0, 0]):
        raise PlanError(f"{target.name}: the mesh has no surface at centre pixel {(r, c)}")
    x, y, z = (float(v) for v in patch.points[:, 0, 0])
    return z, y, x


def snap_center_to_surface(
    mesh: tifxyz.Tifxyz, center_zyx: Sequence[float], tolerance_vx: float
) -> tuple[tuple[float, float, float], float, bool]:
    """``center_zyx``, or the nearest valid mesh node when the surface passes farther than ``tolerance_vx`` from it."""
    x, y, z = (np.asarray(a, dtype=np.float64) for a in mesh.xyz)
    cz, cy, cx = (float(v) for v in center_zyx)
    d2 = np.where(mesh.valid, (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2, np.inf)
    r, c = np.unravel_index(int(np.argmin(d2)), d2.shape)
    dist = float(np.sqrt(d2[r, c]))
    if not math.isfinite(dist):
        raise PlanError("the mesh has no valid node")
    if dist <= tolerance_vx:
        return (cz, cy, cx), dist, False
    return (float(z[r, c]), float(y[r, c]), float(x[r, c])), dist, True


def _surface_component(
    mesh: tifxyz.Tifxyz, roi_origin: Sequence[int], roi_size: int, margin: float, center_zyx: Sequence[float]
) -> tuple[np.ndarray, int, int, int, int]:
    """Grid nodes of the mesh sheet through the ROI that passes nearest the target centre, and their node bbox."""
    lo = np.asarray(roi_origin, dtype=np.float64) + margin
    hi = np.asarray(roi_origin, dtype=np.float64) + roi_size - 1 - margin
    x, y, z = mesh.xyz
    inside = mesh.valid & (z >= lo[0]) & (z <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (x >= lo[2]) & (x <= hi[2])
    if not inside.any():
        raise PlanError("no mesh node lies inside the ROI")
    labels, _ = ndimage.label(inside, structure=np.ones((3, 3), dtype=bool))
    rs, cs = np.nonzero(inside)
    cz, cy, cx = (float(v) for v in center_zyx)
    d2 = (z[rs, cs] - cz) ** 2 + (y[rs, cs] - cy) ** 2 + (x[rs, cs] - cx) ** 2
    nearest = int(np.argmin(d2))
    comp = labels == labels[rs[nearest], cs[nearest]]
    crs, ccs = np.nonzero(comp)
    gh, gw = mesh.grid_shape
    return comp, max(0, int(crs.min()) - 1), min(gh - 1, int(crs.max()) + 1), max(0, int(ccs.min()) - 1), min(gw - 1, int(ccs.max()) + 1)


def _decisive(fraction: float) -> bool:
    return abs(float(fraction) - 0.5) >= DECISIVE_WITNESS_MARGIN


def classify_recto_sign(
    sign: int, whole: Mapping[str, Any], local: Mapping[str, Any] | None
) -> tuple[str, list[str]]:
    """``consistent`` when no decisive witness (radial or curvature, whole mesh or local) disagrees with ``sign``.

    Otherwise ``contested``, with one note per disagreeing witness. A missing local witness also makes
    the sign contested. A witness is decisive when its inward fraction is at least
    ``DECISIVE_WITNESS_MARGIN`` from one half (the orientation witness's own margin for the radial vote).
    """
    notes: list[str] = []
    for scope, w in (("whole-mesh", whole), ("local", local)):
        if w is None:
            notes.append(f"{scope} witness unavailable")
            continue
        if _decisive(w["radial_inward_frac"]) and int(w["sign_radial"]) != sign:
            notes.append(f"{scope} radial witness says {int(w['sign_radial']):+d} (inward fraction {w['radial_inward_frac']})")
        if int(w.get("sign_curv", 0)) != 0 and _decisive(w["curv_inward_frac"]) and int(w["sign_curv"]) != sign:
            notes.append(
                f"{scope} curvature witness says {int(w['sign_curv']):+d} "
                f"(inward fraction {w['curv_inward_frac']}, {w['n_curved_nodes']} nodes)"
            )
    return ("contested" if notes else "consistent"), notes


def _component_pixels(comp: np.ndarray, stride: float, rows: tuple[int, int], cols: tuple[int, int]) -> np.ndarray:
    """Render pixels of ``rows x cols`` whose grid cell touches ``comp`` (at least one corner node in it).

    With the pixel's own validity (all four corners valid) this keeps the cells of the selected sheet,
    including those that run past the ROI box, and drops every other sheet: a cell cannot touch two
    components, since its corners are grid neighbours.
    """
    gh, gw = comp.shape
    offset = tifxyz.pixel_offset_of(PIXEL_CONVENTION)
    rcell, _ = tifxyz.grid_cells(rows[0], rows[1], stride, gh, offset)
    ccell, _ = tifxyz.grid_cells(cols[0], cols[1], stride, gw, offset)
    cell_in = comp[:-1, :-1] | comp[1:, :-1] | comp[:-1, 1:] | comp[1:, 1:]
    return cell_in[rcell[:, None], ccell[None, :]]


def rewindow_plan(plan: TargetPlan, size: int) -> TargetPlan:
    """The same plan with its window re-chosen at ``size`` px, nearest the same anchor (used to give every target one size)."""
    if size == plan.panel_px:
        return plan
    if plan.cover is None or plan.patch_points is None or plan.patch_normals is None:
        raise PlanError(f"{plan.target.name}: the plan keeps no patch to re-window")
    pr, pc = plan.patch_rc0
    window = choose_window(plan.cover, size, (plan.anchor_rc[0] - pr, plan.anchor_rc[1] - pc))
    if window is None:
        raise PlanError(f"{plan.target.name}: no fully covered {size} px window")
    wr, wc = window
    return replace(
        plan,
        window_rc=(pr + wr, pc + wc),
        panel_px=int(size),
        points=np.ascontiguousarray(plan.patch_points[:, wr : wr + size, wc : wc + size]),
        normals=np.ascontiguousarray(plan.patch_normals[:, wr : wr + size, wc : wc + size]),
        warnings=[*plan.warnings, f"panel set to {size} px (from {plan.panel_px}) so every target's panels share one size"],
    )


def plan_target(
    target: BlindTarget,
    mesh: tifxyz.Tifxyz,
    *,
    mesh_path: Path | str,
    ct_shape_zyx: Sequence[int],
    firewall: fw.HoldoutFirewall,
    roi_size: int = DEFAULT_ROI_SIZE,
    panel_px: int = DEFAULT_PANEL_PX,
    block_px: int = 32,
    edge_margin_vx: int = 8,
    recto_sign_override: int | None = None,
    snap_tolerance_vx: float = DEFAULT_SNAP_TOLERANCE_VX,
    max_snap_vx: float = DEFAULT_MAX_SNAP_VX,
    ct_chunks_zyx: Sequence[int] | None = None,
    allow_blind_opt_in: bool = False,
    allow_subletter_panel_px: bool = False,
) -> TargetPlan:
    """Fix the ROI (firewall-checked), recto sign and panel window of one target. Reads no CT voxels.

    The ROI is centred on the target's centre, or on the nearest mesh node when the surface passes
    farther than ``snap_tolerance_vx`` from that centre (so the cube always holds the sheet); a node
    farther than ``max_snap_vx`` is refused (always, for a known-answer target). A known-answer target's
    mesh must match its pinned content hash, and no mesh may say it was grown on another volume. The
    window lies on the sheet nearest the centre, and every tap of every slab stays inside the ROI
    (less ``edge_margin_vx``) under either recto sign, so the window does not depend on the sign. The
    sign's status comes from the witnesses whether or not the sign was overridden.
    """
    if roi_size < 32 or roi_size % 16:
        raise ValueError(f"roi_size must be a multiple of 16 and >= 32, got {roi_size}")
    if not allow_subletter_panel_px and panel_px < MIN_LEGIBLE_PANEL_PX:
        raise ValueError(
            f"panel_px={panel_px} is below MIN_LEGIBLE_PANEL_PX={MIN_LEGIBLE_PANEL_PX} (MAIN-043: "
            "sub-letter panels are unreadable); pass allow_subletter_panel_px=True only for synthetic tests"
        )
    min_px = MIN_LEGIBLE_PANEL_PX if not allow_subletter_panel_px else max(block_px, 16)
    if block_px <= 0 or panel_px < min_px or panel_px % block_px:
        raise ValueError(
            f"panel_px={panel_px} must be a multiple of block_px={block_px} and at least {min_px} px"
        )
    shape = tuple(int(v) for v in ct_shape_zyx)
    check_target_identity(target, firewall, allow_blind_opt_in=allow_blind_opt_in)
    mesh_sha = tifxyz.content_sha256(mesh)
    if target.expected_mesh_sha256 and mesh_sha != target.expected_mesh_sha256:
        raise TargetIntegrityError(
            f"{target.name}: mesh content {mesh_sha[:16]} is not the pinned known-answer mesh "
            f"{target.expected_mesh_sha256[:16]} ({mesh_path})"
        )
    provenance = check_mesh_provenance(target, mesh, firewall)
    requested = _target_center_zyx(target, mesh)
    center, snap_distance, snapped = snap_center_to_surface(mesh, requested, snap_tolerance_vx)
    if snapped and snap_distance > max_snap_vx:
        error = TargetIntegrityError if target.group == KNOWN_ANSWER else PlanError
        raise error(
            f"{target.name}: the nearest surface node is {snap_distance:.0f} vx from the requested centre "
            f"(limit {max_snap_vx:.0f} vx)"
        )
    origin = roi_origin_for(center, roi_size, shape)
    record = check_target_firewall(
        target, origin, roi_size, firewall, ct_shape_zyx=shape, ct_chunks_zyx=ct_chunks_zyx, allow_blind_opt_in=allow_blind_opt_in
    )
    warnings: list[str] = []
    if snapped:
        warnings.append(
            f"centre moved {snap_distance:.0f} vx onto the nearest surface node "
            f"(requested zyx {tuple(round(v) for v in requested)})"
        )

    whole = oa.compute_mesh_geometric_inward_witness(mesh, volume_shape_zyx=shape)
    comp, gr0, gr1, gc0, gc1 = _surface_component(mesh, origin, roi_size, edge_margin_vx, center)
    local: dict[str, Any] | None
    try:
        sub = tifxyz.Tifxyz(
            xyz=mesh.xyz[:, gr0 : gr1 + 1, gc0 : gc1 + 1],
            valid=mesh.valid[gr0 : gr1 + 1, gc0 : gc1 + 1] & comp[gr0 : gr1 + 1, gc0 : gc1 + 1],
            stride=mesh.stride,
            meta={},
        )
        local = oa.compute_mesh_geometric_inward_witness(sub, volume_shape_zyx=shape)
    except ValueError as exc:
        local = None
        warnings.append(f"local orientation witness unavailable: {exc}")
    if recto_sign_override is not None:
        if recto_sign_override not in (1, -1):
            raise ValueError(f"recto sign override must be +1 or -1, got {recto_sign_override!r}")
        sign, source = int(recto_sign_override), "override"
    else:
        sign, source = int(whole["sign_geom"]), "geometric_witness_whole_mesh"
        if local is not None and _decisive(local["radial_inward_frac"]) and int(local["sign_radial"]) != sign:
            raise PlanError(
                f"{target.name}: the local radial witness says {int(local['sign_radial']):+d} "
                f"(inward fraction {local['radial_inward_frac']}) against the whole-mesh recto sign {sign:+d}; "
                f"check the sheet and pass --recto-sign {target.name}=+1 or -1"
            )
    status, sign_notes = classify_recto_sign(sign, whole, local)
    if status == "contested":
        warnings.append(f"recto sign {sign:+d} ({source}) contested: " + "; ".join(sign_notes))

    r0, r1 = _pixel_span(gr0, gr1, mesh.stride)
    c0, c1 = _pixel_span(gc0, gc1, mesh.stride)
    if r1 - r0 < min_px or c1 - c0 < min_px:
        raise PlanError(f"{target.name}: the surface inside the ROI spans only {r1 - r0} x {c1 - c0} render pixels")
    patch = tifxyz.pixel_surface(
        mesh, (r0, r1), (c0, c1), normal_convention=NORMAL_CONVENTION, pixel_convention=PIXEL_CONVENTION, normal_sign=1
    )
    roi_shape = (roi_size, roi_size, roi_size)
    cover = np.asarray(patch.valid, dtype=bool) & _component_pixels(comp, mesh.stride, (r0, r1), (c0, c1))
    for slab in SLABS:
        for either_sign in (sign, -sign):
            cover &= slab_coverage(
                patch.points,
                patch.normals,
                patch.valid,
                slab,
                recto_sign=either_sign,
                pitch_um=target.pitch_um,
                roi_origin_zyx=origin,
                roi_shape_zyx=roi_shape,
                base_shift_um=target.base_shift_um,
                edge_margin_vx=edge_margin_vx,
            )
    if not cover.any():
        raise PlanError(f"{target.name}: no render pixel has all slab taps inside the ROI")
    pts = patch.points.astype(np.float64)
    d2 = (pts[2] - center[0]) ** 2 + (pts[1] - center[1]) ** 2 + (pts[0] - center[2]) ** 2
    d2 = np.where(cover, d2, np.inf)
    ar, ac = np.unravel_index(int(np.argmin(d2)), d2.shape)
    anchor_distance = float(np.sqrt(d2[ar, ac]))

    size, window = panel_px, None
    while size >= min_px:
        window = choose_window(cover, size, (float(ar), float(ac)))
        if window is not None:
            break
        size -= block_px
    if window is None:
        raise PlanError(
            f"{target.name}: no window of {min_px}..{panel_px} px is fully covered by all three slabs inside the ROI"
        )
    if size < panel_px:
        warnings.append(f"panel shrunk from {panel_px} to {size} px to fit inside the ROI")
    wr, wc = window
    return TargetPlan(
        target=target,
        mesh_path=str(mesh_path),
        mesh_content_sha256=mesh_sha,
        mesh_provenance=provenance,
        mesh_grid_shape=mesh.grid_shape,
        mesh_stride=float(mesh.stride),
        volume_shape_zyx=shape,  # type: ignore[arg-type]
        center_zyx=center,
        requested_center_zyx=requested,
        snap_distance_vx=snap_distance,
        roi_origin_zyx=origin,
        roi_size=int(roi_size),
        firewall=record,
        recto_sign=sign,
        recto_sign_source=source,
        recto_sign_status=status,
        recto_sign_notes=sign_notes,
        witness_whole_mesh=whole,
        witness_local=local,
        window_rc=(r0 + wr, c0 + wc),
        panel_px=int(size),
        anchor_rc=(float(r0 + ar), float(c0 + ac)),
        anchor_distance_vx=anchor_distance,
        edge_margin_vx=int(edge_margin_vx),
        points=np.ascontiguousarray(patch.points[:, wr : wr + size, wc : wc + size]),
        normals=np.ascontiguousarray(patch.normals[:, wr : wr + size, wc : wc + size]),
        warnings=warnings,
        patch_rc0=(r0, c0),
        patch_points=patch.points,
        patch_normals=patch.normals,
        cover=cover,
    )


# ------------------------------------------------------------------------------------------
# Predictor arms
# ------------------------------------------------------------------------------------------


class PredictorArm(Protocol):
    """A 3D ink predictor for one ROI: ``predict(ct_zyx, pitch_um)`` returns probabilities of the same shape."""

    name: str
    kind: str

    def describe(self) -> dict[str, Any]: ...

    def predict(self, ct_zyx: np.ndarray, pitch_um: float) -> np.ndarray: ...


def assert_checkpoint_not_banned(path: Path | str, sha256: str) -> None:
    """Refuse a checkpoint whose path names a banned $150K asset or whose SHA-256 is on the ban list."""
    low = str(path).lower()
    for token in fw.BANNED_150K_CHECKPOINT_TOKENS:
        if token in low:
            raise fw.HoldoutViolationError(f"BANNED $150K CHECKPOINT: {path} matches forbidden token {token!r}")
    if str(sha256).lower() in fw.BANNED_150K_CHECKPOINT_SHAS:
        raise fw.HoldoutViolationError(f"BANNED $150K CHECKPOINT SHA: {path} ({str(sha256)[:12]})")


PAIRED_FACE_CACHE_VERSION = "paired_face_v1"


class PairedFaceArm:
    """A Stage 1 ``PairedFaceStudent3D`` checkpoint run through ``predict_z_roi_paired_face`` (``ink`` output).

    With ``cache_dir`` each predicted volume is kept as float32 (with its forward-pass count) in one
    ``.npz`` file, keyed by the checkpoint SHA, every setting that decides the output, device type, torch
    version, pitch and CT bytes, so a render that stops part-way resumes without repeating finished
    forward passes, and a hit returns exactly what the miss computed.
    """

    kind = "paired_face"

    def __init__(
        self,
        path: Path | str,
        *,
        name: str | None = None,
        device: str = "cpu",
        crop_size: int | None = None,
        core_size: int | None = None,
        stride: int | None = None,
        soft_gate: bool | None = None,
        use_bf16: bool = False,
        cache_dir: Path | str | None = None,
    ) -> None:
        from vesuvius_lab import ink3d_stage1_trainer as s1

        self.path = Path(path)
        sha = fw.sha256_file(self.path)
        assert_checkpoint_not_banned(self.path, sha)
        self.model, self.meta = s1.load_stage1_paired_face_checkpoint(self.path, device=device, expected_sha256=sha)
        cfg = self.meta.get("config") if isinstance(self.meta.get("config"), dict) else {}
        self.name = check_plain_name(str(name or self.meta.get("variant") or self.path.stem), "arm name", min_chars=MIN_NAME_CHARS)
        if self.name.lower() == ARM_T_NAME:
            raise ValueError(f"the arm name {ARM_T_NAME!r} is reserved for the Arm T baseline")
        self.device = str(device)
        self.crop_size = int(crop_size or cfg.get("crop_size_infer") or 256)
        self.core_size = int(core_size or cfg.get("core_size_infer") or 192)
        self.stride = int(stride or cfg.get("stride_infer") or 192)
        # The checkpoint's own tiled inference never writes a voxel within (crop - core) / 2 of a crop
        # face, so panels keep their taps at least that far inside the ROI (render_blind_pack).
        self.context_margin_vx = max(0, (self.crop_size - min(self.core_size, self.crop_size)) // 2)
        self.soft_gate = bool(cfg.get("soft_gate_eval", False) if soft_gate is None else soft_gate)
        self.use_bf16 = bool(use_bf16)
        self.settings_source = "override" if any(v is not None for v in (crop_size, core_size, stride, soft_gate)) else "checkpoint_config"
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_events: list[dict[str, Any]] = []
        self.last_effective: dict[str, int] = {}
        self._forward_calls = 0
        self.model.register_forward_hook(self._count_forward)

    def _count_forward(self, *_: Any) -> None:
        self._forward_calls += 1

    def effective(self, shape_zyx: Sequence[int]) -> dict[str, int]:
        """Crop settings for an ROI: the crop is clamped to the ROI; an ROI no larger than the crop is one crop."""
        crop = min(self.crop_size, int(min(shape_zyx)))
        if crop >= int(max(shape_zyx)):
            return {"crop_size": crop, "core_size": crop, "stride": crop}
        core = min(self.core_size, crop)
        if (crop - core) % 2:
            core -= 1
        return {"crop_size": crop, "core_size": core, "stride": min(self.stride, core)}

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "path": str(self.path),
            "sha256": self.meta["sha256"],
            "schema": self.meta.get("schema"),
            "variant": self.meta.get("variant"),
            "step": self.meta.get("step"),
            "model_kwargs": self.meta.get("model_kwargs"),
            "device": self.device,
            "inference": {
                "crop_size": self.crop_size,
                "core_size": self.core_size,
                "stride": self.stride,
                "soft_gate": self.soft_gate,
                "use_bf16": self.use_bf16,
                "output_key": "ink",
                "apply_narrow_writeout": True,
                "strict_single_crop": True,
                "settings_source": self.settings_source,
                "context_margin_vx": self.context_margin_vx,
                "last_effective": self.last_effective,
            },
            "cache_dir": str(self.cache_dir) if self.cache_dir else None,
            "cache_version": PAIRED_FACE_CACHE_VERSION,
            "cache_events": self.cache_events,
        }

    def _cache_ident(self, ct_zyx: np.ndarray, pitch_um: float, eff: Mapping[str, int]) -> dict[str, Any]:
        import torch

        return {
            "version": PAIRED_FACE_CACHE_VERSION,
            "checkpoint_sha256": self.meta["sha256"],
            "inference": {
                **{k: int(v) for k, v in eff.items()},
                "soft_gate": self.soft_gate,
                "use_bf16": self.use_bf16,
                "output_key": "ink",
                "apply_narrow_writeout": True,
                "strict_single_crop": True,
                "output_dtype": "float32",
            },
            "device_type": "cuda" if "cuda" in self.device else "cpu",
            "torch": str(torch.__version__),
            "pitch_um": round(float(pitch_um), 4),
            "ct_shape": list(ct_zyx.shape),
            "ct_dtype": str(ct_zyx.dtype),
            "ct_sha256": hashlib.sha256(np.ascontiguousarray(ct_zyx).tobytes()).hexdigest(),
        }

    def _cache_path(self, ident: Mapping[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(json.dumps(ident, sort_keys=True).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{PAIRED_FACE_CACHE_VERSION}_{digest[:32]}.npz"

    @staticmethod
    def _read_cache(cache: Path, ident: Mapping[str, Any], shape: Sequence[int]) -> tuple[np.ndarray, int] | None:
        """The cached volume and its forward-pass count, or None when the file does not hold this ident."""
        try:
            with np.load(cache, allow_pickle=False) as npz:
                if str(npz["ident"]) != json.dumps(ident, sort_keys=True):
                    return None
                vol = np.ascontiguousarray(npz["volume"])
                passes = int(npz["forward_passes"])
        except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile):
            return None
        if vol.shape != tuple(shape) or vol.dtype != np.float32:
            return None
        return vol, passes

    def predict(self, ct_zyx: np.ndarray, pitch_um: float) -> np.ndarray:
        from vesuvius_lab import ink3d_paired_face as pf

        eff = self.effective(ct_zyx.shape)
        ident = self._cache_ident(ct_zyx, pitch_um, eff) if self.cache_dir is not None else {}
        cache = self._cache_path(ident) if ident else None
        if cache is not None and cache.is_file():
            hit = self._read_cache(cache, ident, ct_zyx.shape)
            if hit is not None:
                vol, passes = hit
                self.last_effective = {**eff, "forward_passes": passes}
                self.cache_events.append({"cache": str(cache), "hit": True, "ct_sha256": ident["ct_sha256"]})
                return vol
        before = self._forward_calls
        out = pf.predict_z_roi_paired_face(
            self.model,
            ct_zyx,
            crop_size=eff["crop_size"],
            core_size=eff["core_size"],
            stride=eff["stride"],
            pitch_um=float(pitch_um),
            output_key="ink",
            apply_narrow_writeout=True,
            soft_gate=self.soft_gate,
            strict_single_crop=True,
            device=self.device,
            use_bf16=self.use_bf16,
        )
        vol32 = np.ascontiguousarray(np.asarray(out, dtype=np.float32))
        passes = self._forward_calls - before
        self.last_effective = {**eff, "forward_passes": passes}
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + f".{os.getpid()}.part.npz")
            np.savez(tmp, volume=vol32, forward_passes=np.int64(passes), ident=np.array(json.dumps(ident, sort_keys=True)))
            tmp.replace(cache)
            self.cache_events.append({"cache": str(cache), "hit": False, "ct_sha256": ident["ct_sha256"]})
        return vol32


ARM_T_CACHE_VERSION = "arm_t_v2"


def _tile_count(length: int, crop: int, stride: int) -> int:
    """Crops along one axis, as ``ink3d_arm_t._tile_starts`` places them (an axis shorter than the crop is padded to it)."""
    extra = max(int(length), int(crop)) - int(crop)
    if extra == 0:
        return 1
    return extra // int(stride) + 1 + (1 if extra % int(stride) else 0)


class ArmTArm:
    """The Arm T baseline (cleared reader-v3 + reader-v4 in the crop) with an optional on-disk volume cache.

    Defaults are those of ``job_ka3d_arm_t.py``: four-way det=+1 polarity, mean ensemble, 256 crops at
    stride 128, reader-v3 + reader-v4. Only that incumbent configuration may be named ``arm_t``, and it
    is described as ``incumbent`` (the scorer's default baseline) only while no ROI has clamped its crop.
    Volumes are cached as float32, keyed by the model SHAs, every inference setting (bf16 and slab batch
    included), device type, pitch and CT bytes, so a cache hit returns exactly what a miss computed. One
    predictor is held at a time; a pitch change releases it before the next is built (the predictor
    uses the pitch only for its 2.5 mm crop budget check).
    """

    kind = "arm_t"

    def __init__(
        self,
        checkpoint_paths: Sequence[Path | str],
        *,
        name: str | None = None,
        device: str = "cpu",
        ensemble_mode: str = "mean",
        four_way: bool = True,
        crop_size: int = 256,
        stride: int = 128,
        s_stride: int = 4,
        slab_batch_size: int = 16,
        use_bf16: bool | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        from vesuvius_lab import ink3d_arm_t as arm_t

        self.paths = [Path(p) for p in checkpoint_paths]
        if not self.paths:
            raise ValueError("Arm T needs at least one cleared checkpoint")
        self.provenance = [arm_t.assert_arm_t_checkpoint_provenance(p) for p in self.paths]
        self.device = str(device)
        self.ensemble_mode = str(ensemble_mode)
        self.four_way = bool(four_way)
        self.crop_size = int(crop_size)
        self.stride = int(stride)
        self.s_stride = int(s_stride)
        self.slab_batch_size = int(slab_batch_size)
        self.use_bf16 = bool("cuda" in self.device if use_bf16 is None else use_bf16)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._predictor: Any = None
        self._predictor_pitch: float | None = None
        self.predictor_builds = 0
        self.effective_crops: set[int] = set()
        self.last_effective: dict[str, int] = {}
        self.cache_events: list[dict[str, Any]] = []
        self.incumbent = self._is_incumbent()
        default_name = ARM_T_NAME if self.incumbent else f"{ARM_T_NAME}_variant"
        self.name = check_plain_name(str(name or default_name), "arm name", min_chars=MIN_NAME_CHARS)
        if self.name.lower() == ARM_T_NAME and not self.incumbent:
            raise ValueError(f"only the incumbent Arm T configuration {ARM_T_INCUMBENT} may be named {ARM_T_NAME!r}")

    def _is_incumbent(self) -> bool:
        return (
            tuple(sorted(n for n, _ in self.provenance)) == tuple(ARM_T_INCUMBENT["models"])
            and self.ensemble_mode == ARM_T_INCUMBENT["ensemble_mode"]
            and self.four_way == ARM_T_INCUMBENT["four_way"]
            and self.crop_size == ARM_T_INCUMBENT["crop_size"]
            and self.stride == ARM_T_INCUMBENT["stride"]
            and self.s_stride == ARM_T_INCUMBENT["s_stride"]
        )

    def _inference(self) -> dict[str, Any]:
        """The settings that decide the output (the cache key)."""
        return {
            "ensemble_mode": self.ensemble_mode,
            "four_way": self.four_way,
            "crop_size": self.crop_size,
            "stride": self.stride,
            "s_stride": self.s_stride,
            "slab_batch_size": self.slab_batch_size,
            "use_bf16": self.use_bf16,
            "output_dtype": "float32",
        }

    def describe(self) -> dict[str, Any]:
        clamped = sorted(c for c in self.effective_crops if c != self.crop_size)
        return {
            "kind": self.kind,
            "incumbent": bool(self.incumbent and not clamped),
            "incumbent_configuration": self.incumbent,
            "clamped_crop_sizes": clamped,
            "models": [{"name": n, "sha256": s, "path": str(p)} for (n, s), p in zip(self.provenance, self.paths, strict=True)],
            "device": self.device,
            "inference": self._inference(),
            "last_effective": self.last_effective,
            "predictor_builds": self.predictor_builds,
            "cache_dir": str(self.cache_dir) if self.cache_dir else None,
            "cache_version": ARM_T_CACHE_VERSION,
            "cache_events": self.cache_events,
        }

    def _cache_path(self, ct_zyx: np.ndarray, pitch_um: float) -> Path | None:
        if self.cache_dir is None:
            return None
        ident = {
            "version": ARM_T_CACHE_VERSION,
            "models": sorted(s for _, s in self.provenance),
            "inference": self._inference(),
            "device_type": "cuda" if "cuda" in self.device else "cpu",
            "pitch_um": round(float(pitch_um), 4),
            "ct_shape": list(ct_zyx.shape),
            "ct_dtype": str(ct_zyx.dtype),
            "ct_sha256": hashlib.sha256(np.ascontiguousarray(ct_zyx).tobytes()).hexdigest(),
        }
        digest = hashlib.sha256(json.dumps(ident, sort_keys=True).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{ARM_T_CACHE_VERSION}_{digest[:32]}.npy"

    def _note_effective(self, shape_zyx: Sequence[int]) -> None:
        crop = min(self.crop_size, int(max(shape_zyx)))
        crops = 1
        for n in shape_zyx:
            crops *= _tile_count(int(n), crop, self.stride)
        self.last_effective = {"crop_size": crop, "stride": self.stride, "crops": crops}
        self.effective_crops.add(crop)

    def release(self) -> None:
        """Drop the loaded predictor (and, on CUDA, its cached blocks)."""
        if self._predictor is None:
            return
        self._predictor = None
        self._predictor_pitch = None
        import gc

        gc.collect()
        if "cuda" in self.device:
            import torch

            torch.cuda.empty_cache()

    def predict(self, ct_zyx: np.ndarray, pitch_um: float) -> np.ndarray:
        cache = self._cache_path(ct_zyx, pitch_um)
        if cache is not None and cache.is_file():
            vol = np.load(cache, allow_pickle=False)
            if vol.shape == ct_zyx.shape and vol.dtype == np.float32:
                self.cache_events.append({"cache": str(cache), "hit": True})
                self._note_effective(ct_zyx.shape)
                return vol
        from vesuvius_lab import ink3d_arm_t as arm_t

        pitch = round(float(pitch_um), 4)
        if self._predictor is None or self._predictor_pitch != pitch:
            self.release()
            self._predictor = arm_t.ArmTPredictor(
                self.paths,
                device=self.device,
                pitch_um=float(pitch_um),
                four_way=self.four_way,
                ensemble_mode=self.ensemble_mode,
                s_stride=self.s_stride,
                slab_batch_size=self.slab_batch_size,
                use_bf16=self.use_bf16,
            )
            self._predictor_pitch = pitch
            self.predictor_builds += 1
        vol, _ = arm_t.predict_volume_roi_arm_t(self._predictor, ct_zyx, crop_size=self.crop_size, stride=self.stride)
        vol32 = np.ascontiguousarray(np.asarray(vol, dtype=np.float32))
        self._note_effective(ct_zyx.shape)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + f".{os.getpid()}.part.npy")
            np.save(tmp, vol32, allow_pickle=False)
            tmp.replace(cache)
            self.cache_events.append({"cache": str(cache), "hit": False})
        return vol32


# ------------------------------------------------------------------------------------------
# Panels
# ------------------------------------------------------------------------------------------


@dataclass
class Panel:
    uid: str
    arm: str
    target: str
    group: str
    kind: str
    native_u8: np.ndarray = field(repr=False)
    display_u8: np.ndarray = field(repr=False)
    float_map: np.ndarray | None = field(default=None, repr=False)
    control_method: str | None = None
    control_identical_to_source: bool | None = None
    stats: dict[str, float] = field(default_factory=dict)


def to_linear_u8(prob: np.ndarray) -> np.ndarray:
    """``round(255 * clip(p, 0, 1))``, NaN as 0: the same mapping for every panel, no stretch."""
    p = np.nan_to_num(np.asarray(prob, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return np.round(np.clip(p, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_display_flip(image: np.ndarray, flip: str) -> np.ndarray:
    if flip not in DISPLAY_FLIPS:
        raise ValueError(f"display flip must be one of {DISPLAY_FLIPS}")
    if flip in ("vertical", "both"):
        image = image[::-1]
    if flip in ("horizontal", "both"):
        image = image[:, ::-1]
    return np.ascontiguousarray(image)


def upscale_nearest(image: np.ndarray, factor: int) -> np.ndarray:
    if factor < 1:
        raise ValueError(f"display scale must be >= 1, got {factor}")
    return np.ascontiguousarray(np.repeat(np.repeat(image, factor, axis=0), factor, axis=1))


def _tiles(image: np.ndarray, block_px: int) -> np.ndarray:
    h, w = image.shape
    return image.reshape(h // block_px, block_px, w // block_px, block_px).transpose(0, 2, 1, 3).reshape(-1, block_px, block_px)


def derange_tiles(*_args: Any, **_kwargs: Any) -> tuple[np.ndarray, list[int]]:
    """Refused: hard-seamed tile-shuffled controls are banned (MAIN-043)."""
    raise ValueError(
        "Hard-seamed tile-shuffled controls are banned (MAIN-043); use seamless matched null/control regions."
    )


def _panel_stats(u8: np.ndarray) -> dict[str, float]:
    p = u8.astype(np.float32) / 255.0
    return {
        "mean": round(float(p.mean()), 5),
        "p99": round(float(np.percentile(p, 99.0)), 5),
        "frac_ge_0p5": round(float((u8 >= 128).mean()), 5),
    }


def build_target_panels(
    arm_name: str,
    plan: TargetPlan,
    slab_maps: Mapping[str, np.ndarray],
    *,
    block_px: int | None = None,
    display_scale: int = DEFAULT_DISPLAY_SCALE,
    rng: np.random.Generator | None = None,
    control_method: str = DEFAULT_CONTROL_METHOD,
) -> list[Panel]:
    """The three slab panels of one (arm, target) plus a seamless matched null control panel."""
    del block_px, rng
    if any(k in BANNED_CONTROL_KINDS for k in slab_maps):
        raise ValueError(
            "Hard-seamed tile-shuffled controls are banned (MAIN-043); use seamless matched null/control regions."
        )
    if control_method in BANNED_CONTROL_KINDS or "tile_shuf" in str(control_method).lower():
        raise ValueError(
            f"control_method={control_method!r} is banned (MAIN-043); use a seamless null control method."
        )
    if CONTROL_KIND not in slab_maps:
        raise KeyError(
            f"slab_maps must include seamless control map {CONTROL_KIND!r} (tile-shuffled controls are banned)"
        )
    t = plan.target
    panels: list[Panel] = []
    recto_native: np.ndarray | None = None
    for slab in SLABS:
        fmap = np.asarray(slab_maps[slab.name], dtype=np.float32)
        native = apply_display_flip(to_linear_u8(fmap), t.display_flip)
        if slab.name == RECTO_SLAB:
            recto_native = native
        panels.append(
            Panel(
                uid=f"{arm_name}__{t.name}__{slab.name}",
                arm=arm_name,
                target=t.name,
                group=t.group,
                kind=slab.name,
                native_u8=native,
                display_u8=upscale_nearest(native, display_scale),
                float_map=fmap,
                stats=_panel_stats(native),
            )
        )
    assert recto_native is not None
    ctrl_fmap = np.asarray(slab_maps[CONTROL_KIND], dtype=np.float32)
    if ctrl_fmap.shape != recto_native.shape:
        raise ValueError(
            f"seamless control shape {ctrl_fmap.shape} does not match recto panel shape {recto_native.shape}"
        )
    ctrl_native = apply_display_flip(to_linear_u8(ctrl_fmap), t.display_flip)
    panels.append(
        Panel(
            uid=f"{arm_name}__{t.name}__{CONTROL_KIND}",
            arm=arm_name,
            target=t.name,
            group=t.group,
            kind=CONTROL_KIND,
            native_u8=ctrl_native,
            display_u8=upscale_nearest(ctrl_native, display_scale),
            float_map=ctrl_fmap,
            control_method=str(control_method),
            control_identical_to_source=bool(np.array_equal(ctrl_native, recto_native)),
            stats=_panel_stats(ctrl_native),
        )
    )
    return panels


def render_arm_on_target(arm: PredictorArm, plan: TargetPlan, ct_zyx: np.ndarray) -> dict[str, np.ndarray]:
    """Predict the ROI with ``arm``, sample the three slabs, and sample a seamless Z-reversed null control."""
    vol = np.asarray(arm.predict(ct_zyx, plan.target.pitch_um), dtype=np.float32)
    if vol.shape != ct_zyx.shape:
        raise RuntimeError(f"{arm.name} returned {vol.shape} for a CT ROI of {ct_zyx.shape}")
    bad = int(vol.size - np.count_nonzero(np.isfinite(vol)))
    if bad:
        raise RuntimeError(f"{arm.name} on {plan.target.name}: the prediction has {bad} non-finite voxels")
    valid = np.ones(plan.points.shape[1:], dtype=bool)
    out: dict[str, np.ndarray] = {}
    for slab in SLABS:
        values, covered = sample_slab(
            vol,
            plan.points,
            plan.normals,
            valid,
            slab,
            recto_sign=plan.recto_sign,
            pitch_um=plan.target.pitch_um,
            roi_origin_zyx=plan.roi_origin_zyx,
            base_shift_um=plan.target.base_shift_um,
            edge_margin_vx=plan.edge_margin_vx,
        )
        if not covered.all():
            raise RuntimeError(f"{plan.target.name}/{slab.name}: the planned window left the ROI ({int((~covered).sum())} px)")
        out[slab.name] = values
    null_vol = np.ascontiguousarray(vol[::-1])
    null_values, null_covered = sample_slab(
        null_vol,
        plan.points,
        plan.normals,
        valid,
        SLABS[0],
        recto_sign=plan.recto_sign,
        pitch_um=plan.target.pitch_um,
        roi_origin_zyx=plan.roi_origin_zyx,
        base_shift_um=plan.target.base_shift_um,
        edge_margin_vx=plan.edge_margin_vx,
    )
    if not null_covered.all():
        raise RuntimeError(
            f"{plan.target.name}/{CONTROL_KIND}: the planned window left the ROI ({int((~null_covered).sum())} px)"
        )
    out[CONTROL_KIND] = null_values
    return out


# ------------------------------------------------------------------------------------------
# Pack
# ------------------------------------------------------------------------------------------


def _png_bytes(image: np.ndarray) -> bytes:
    """Uncompressed (stored) PNG: the file size depends on the dimensions only, never on the content."""
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError(f"panels must be 2D uint8, got {image.dtype}{image.shape}")
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG", compress_level=0)
    return buf.getvalue()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _reader_readme(pack_id: str, slot: str, n: int, panel_mm: float) -> str:
    span = f"about {panel_mm:.1f} mm"
    score = "\n".join(f"  {k} = {v}" for k, v in SCORE_RUBRIC.items())
    sharp = "\n".join(f"  {k} = {v}" for k, v in SHARPNESS_RUBRIC.items())
    return f"""INK DETECTION BLIND CHECK: {pack_id} ({slot})
============================================================
panels/ holds {n} PNG images. Each is a linear grayscale ink-probability map of a small square of
papyrus surface, {span} across: white = high ink probability, black = none. No panel is contrast
stretched, so brightness compares across panels.

The panels may come from more than one detector and come from different depths in and near the
papyrus, and the set includes negative controls. A panel may show only part of a letter, and panels may be
mirrored or rotated. Judge only what each panel shows.

Give every panel two integer ratings.

score (ink structure):
{score}

sharpness:
{sharp}

Copy verdict_template.json to verdict.json in this folder and fill it in: set reader_id and
model_family, give every panel a score and a sharpness, and for any panel scored 2 or 3 describe
the strokes (and any letters you can name) in "letters" and "notes". Keep assignment_id as it is.
Do NOT open any file outside this folder, and judge by eye: do not compute pixel statistics,
file sizes or histograms.
"""


def _reader_prompt(reader_dir: Path, n: int) -> str:
    return (
        f"You are an independent blind visual reader rating {n} grayscale ink-probability panels in "
        f"`{reader_dir.as_posix()}/panels/`. Do NOT read any file outside `{reader_dir.as_posix()}`. Read "
        f"`README.txt` and `verdict_template.json` there, look at every PNG (do not compute pixel statistics "
        f"or compare histograms to guess which panels are controls), and write your ratings to "
        f"`{reader_dir.as_posix()}/verdict.json`. Be strict about fibre texture and pareidolia: score 3 only "
        f"for clear letter forms or unmistakable letter parts, and rate sharpness on the edges you actually see."
    )


def _contact_sheet(target: str, panels: Sequence[Panel], arms: Sequence[str]) -> Image.Image:
    by_key = {(p.arm, p.kind): p for p in panels}
    cell = max(p.display_u8.shape[0] for p in panels)
    gap, label_w, header_h = 6, 150, 18
    width = label_w + len(PANEL_KINDS) * (cell + gap)
    height = header_h + len(arms) * (cell + gap) + 16
    sheet = Image.new("L", (width, height), 64)
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 2), target, fill=255)
    for j, kind in enumerate(PANEL_KINDS):
        draw.text((label_w + j * (cell + gap), header_h - 2), kind, fill=255)
    for i, arm in enumerate(arms):
        y = header_h + 14 + i * (cell + gap)
        draw.text((4, y + cell // 2 - 6), arm, fill=255)
        for j, kind in enumerate(PANEL_KINDS):
            p = by_key.get((arm, kind))
            if p is not None:
                sheet.paste(Image.fromarray(p.display_u8), (label_w + j * (cell + gap), y))
    return sheet


def reader_text_leaks(text: str, tokens: Sequence[str], *, min_len: int = 3) -> list[str]:
    """The ``tokens`` (names of arms, targets, scrolls, groups, slabs) that appear as whole words in ``text``.

    Tokens shorter than ``min_len`` are skipped: in prose they would match ordinary words. Arm and
    target names are at least ``MIN_NAME_CHARS`` long, so none of them is skipped at the default; the
    pack id and slot names are checked with ``min_len=1``.
    """
    found = []
    for token in sorted({str(t) for t in tokens if len(str(t)) >= int(min_len)}):
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(token) + r"(?![A-Za-z0-9])", text, flags=re.IGNORECASE):
            found.append(token)
    return found


def _staging_path(path: Path) -> Path:
    return path.with_name(path.name + STAGING_SUFFIX)


def check_pack_layout(
    pack_id: str, reader_slots: Sequence[str], readers_root: Path | str, key_dir: Path | str
) -> tuple[Path, Path]:
    """Check the pack id, reader slots and the two output folders before any work. Returns ``(pack_root, key_dir)``.

    Slots are plain names, unique ignoring case; the keyholder folder lies outside the readers tree
    (and the reverse); neither folder, nor a ``.partial`` folder a failed attempt left, may exist yet.
    """
    check_plain_name(pack_id, "pack id")
    slots = list(reader_slots)
    if not slots or len({str(s).lower() for s in slots}) != len(slots):
        raise ValueError(f"reader slots must be unique (ignoring case) and non-empty, got {slots}")
    for slot in slots:
        check_plain_name(slot, "reader slot")
    pack_root = Path(readers_root) / pack_id
    key_dir = Path(key_dir)
    if _is_within(key_dir, Path(readers_root)) or _is_within(pack_root, key_dir):
        raise ValueError(f"the key folder {key_dir} must lie outside the readers tree {readers_root} (and vice versa)")
    for path in (pack_root, key_dir, _staging_path(pack_root), _staging_path(key_dir)):
        if path.exists():
            raise FileExistsError(
                f"{path} already exists: choose a new pack id (packs are never overwritten; a {STAGING_SUFFIX} "
                "folder is a failed earlier attempt, kept for inspection)"
            )
    return pack_root, key_dir


def check_key_path_length(key_dir: Path | str, uid: str) -> None:
    """The longest file the keyholder folder gets for a panel (its float map) must stay under the Windows path limit."""
    longest = str(_staging_path(Path(key_dir)) / "maps" / f"{uid}.npy")
    if len(longest) > MAX_KEY_PATH_CHARS:
        raise ValueError(
            f"the float map path {longest!r} has {len(longest)} characters (limit {MAX_KEY_PATH_CHARS}): "
            "use a shorter pack id, key root, arm or target name"
        )


def _rename_into_place(src: Path, dst: Path, tries: int = 8) -> None:
    """``src.rename(dst)``, retried briefly: on Windows a scanner can hold a just-written file for a moment."""
    for attempt in range(tries):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.25 * (attempt + 1))


def write_blind_pack(
    panels: Sequence[Panel],
    *,
    pack_id: str,
    readers_root: Path | str,
    key_dir: Path | str,
    reader_slots: Sequence[str] = ("reader_a", "reader_b"),
    rng: np.random.Generator,
    panel_mm: Mapping[str, float],
    key_extra: Mapping[str, Any],
    max_reader_bytes: int = MAX_READER_PACK_BYTES,
    secret_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Write the keyholder folder, then the reader slots (independent random panel order each). Never overwrites.

    Every check runs and the key is serialised before the first folder is made. Both folders are
    written under a ``.partial`` name and renamed into place at the end, the keyholder folder first, so
    a reader folder never appears without its key. A failed attempt leaves only ``.partial`` folders:
    they are kept for inspection (never deleted) and block reuse of the pack id. Every panel must have
    the same display size. Reader-facing text (README, PROMPT, template) may not name any arm, target,
    group, slab or ``secret_tokens`` entry, so an operator-chosen pack id or slot name cannot unblind a
    reader. Each slot gets a random ``assignment_id`` that its verdict must carry.
    """
    if not panels:
        raise ValueError("no panels to write")
    pack_root, key_dir = check_pack_layout(pack_id, reader_slots, readers_root, key_dir)
    uids = [p.uid for p in panels]
    if len(set(uids)) != len(uids):
        raise ValueError("panel uids must be unique")
    for uid in uids:
        check_panel_uid(uid)
        check_key_path_length(key_dir, uid)
    for p in panels:
        if p.kind in BANNED_CONTROL_KINDS:
            raise ValueError(
                f"panel {p.uid!r} uses banned control kind {p.kind!r} (MAIN-043: hard-seamed tile-shuffled controls are banned)"
            )
    shapes = {p.display_u8.shape for p in panels}
    if len(shapes) != 1:
        raise ValueError(f"every panel must have one display size (sizes would group panels by target), got {sorted(shapes)}")

    encoded = [_png_bytes(p.display_u8) for p in panels]
    per_slot_png_bytes = sum(len(b) for b in encoded)
    if per_slot_png_bytes > max_reader_bytes:
        raise ValueError(
            f"each reader slot folder would hold {per_slot_png_bytes / 1e6:.1f} MB > "
            f"{max_reader_bytes / 1e6:.0f} MB per-slot cap"
        )
    digests = [_sha256_bytes(b) for b in encoded]
    n = len(panels)
    width = max(2, len(str(n)))
    mm = float(np.mean([float(panel_mm[t]) for t in sorted({p.target for p in panels})]))
    tokens = {
        *secret_tokens,
        *(t for p in panels for t in (p.arm, p.target, p.group, p.kind)),
        *PANEL_KINDS,
        *BANNED_CONTROL_KINDS,
    }

    # Compose every reader-facing text and the whole key first: a leak or an unserialisable value
    # refuses the pack before anything is written.
    slot_plans = []
    readers: dict[str, Any] = {}
    for slot in reader_slots:
        rdir = pack_root / slot
        order = rng.permutation(n)
        pids = [f"p{i:0{width}d}" for i in range(1, n + 1)]
        assignment_id = secrets.token_hex(8)
        template = {
            "schema": VERDICT_SCHEMA,
            "pack_id": pack_id,
            "reader_slot": slot,
            "assignment_id": assignment_id,
            "reader_id": "REPLACE_WITH_MODEL_AND_SESSION_ID",
            "model_family": "REPLACE_WITH_claude_OR_codex_OR_gemini",
            "panels": {pid: {"score": None, "sharpness": None, "letters": "", "notes": ""} for pid in pids},
        }
        texts = {
            "verdict_template.json": json.dumps(template, indent=2),
            "README.txt": _reader_readme(pack_id, slot, n, mm),
            "PROMPT.txt": _reader_prompt(rdir, n),
        }
        leaks = sorted({tok for text in texts.values() for tok in reader_text_leaks(text, sorted(tokens))})
        if leaks:
            raise ValueError(f"reader-facing text for slot {slot!r} would name {leaks}: choose a neutral pack id and slot names")
        mapping: dict[str, dict[str, Any]] = {}
        for pid, src in zip(pids, order, strict=True):
            panel = panels[int(src)]
            mapping[pid] = {
                "uid": panel.uid,
                "arm": panel.arm,
                "target": panel.target,
                "group": panel.group,
                "kind": panel.kind,
                "png_sha256": digests[int(src)],
            }
        readers[slot] = {"reader_dir": str(rdir), "assignment_id": assignment_id, "panels": mapping}
        slot_plans.append((slot, pids, order, texts))

    panel_entries: dict[str, Any] = {}
    for panel, digest in zip(panels, digests, strict=True):
        panel_entries[panel.uid] = {
            "arm": panel.arm,
            "target": panel.target,
            "group": panel.group,
            "kind": panel.kind,
            "native_px": list(panel.native_u8.shape),
            "display_px": list(panel.display_u8.shape),
            "png_sha256": digest,
            "float_map": f"maps/{panel.uid}.npy" if panel.float_map is not None else None,
            "control_method": panel.control_method,
            "control_identical_to_source": panel.control_identical_to_source,
            "stats": panel.stats,
        }
    counts: dict[str, int] = {}
    for p in panels:
        counts[p.kind] = counts.get(p.kind, 0) + 1
    key = {
        "schema": KEY_SCHEMA,
        "pack_id": pack_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "readers_root": str(pack_root),
        "key_dir": str(key_dir),
        "panel_count": n,
        "counts_by_kind": counts,
        "slabs": [asdict(s) for s in SLABS],
        "slab_reduce": "max over taps of trilinear (order 1) samples; offsets along the raw row_cross_col normal = base_shift + recto_sign * centre + tap",
        "normal_convention": NORMAL_CONVENTION,
        "pixel_convention": PIXEL_CONVENTION,
        "panel_value_mapping": "uint8 = round(255 * clip(p, 0, 1)); integer nearest upscale; no per-panel stretch; stored (uncompressed) PNG",
        "panel_display_px": list(next(iter(shapes))),
        "readme_panel_mm": round(mm, 3),
        "rubric": {"score": SCORE_RUBRIC, "sharpness": SHARPNESS_RUBRIC},
        **dict(key_extra),
        "panels": panel_entries,
        "readers": readers,
    }
    key_text = json.dumps(key, indent=2, default=_json_default)

    key_stage, readers_stage = _staging_path(key_dir), _staging_path(pack_root)
    (key_stage / "maps").mkdir(parents=True, exist_ok=False)
    for panel in panels:
        if panel.float_map is not None:
            np.save(key_stage / "maps" / f"{panel.uid}.npy", panel.float_map.astype(np.float32), allow_pickle=False)
    sheets_dir = key_stage / "contact_sheets"
    sheets_dir.mkdir(exist_ok=False)
    arms = sorted({p.arm for p in panels})
    for target in sorted({p.target for p in panels}):
        _contact_sheet(target, [p for p in panels if p.target == target], arms).save(sheets_dir / f"{target}.png")
    (key_stage / "ANSWER_KEY.json").write_text(key_text, encoding="utf-8")

    for slot, pids, order, texts in slot_plans:
        pdir = readers_stage / slot / "panels"
        pdir.mkdir(parents=True, exist_ok=False)
        for pid, src in zip(pids, order, strict=True):
            (pdir / f"{pid}.png").write_bytes(encoded[int(src)])
        for fname, text in texts.items():
            (readers_stage / slot / fname).write_text(text, encoding="utf-8")
    for slot, info in readers.items():
        for pid, entry in info["panels"].items():
            if _sha256_bytes((readers_stage / slot / "panels" / f"{pid}.png").read_bytes()) != entry["png_sha256"]:
                raise RuntimeError(f"{slot}/{pid}.png does not match the key after writing")
    slot_bytes: dict[str, int] = {}
    for slot in reader_slots:
        sbytes = sum(f.stat().st_size for f in (readers_stage / slot).rglob("*") if f.is_file())
        slot_bytes[slot] = sbytes
        if sbytes > max_reader_bytes:
            raise ValueError(
                f"reader slot folder {slot!r} holds {sbytes / 1e6:.1f} MB > "
                f"{max_reader_bytes / 1e6:.0f} MB per-slot cap"
            )
    reader_bytes = sum(slot_bytes.values())

    _rename_into_place(key_stage, key_dir)
    _rename_into_place(readers_stage, pack_root)
    return {
        "pack_id": pack_id,
        "readers_root": str(pack_root),
        "reader_dirs": {slot: info["reader_dir"] for slot, info in readers.items()},
        "key_path": str(key_dir / "ANSWER_KEY.json"),
        "key_dir": str(key_dir),
        "panel_count": n,
        "counts_by_kind": counts,
        "reader_bytes": reader_bytes,
        "reader_slot_bytes": slot_bytes,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


# ------------------------------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------------------------------


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def default_pack_id() -> str:
    return "ink3d_blind_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def plan_targets(
    targets: Sequence[BlindTarget],
    *,
    data_root: Path,
    firewall: fw.HoldoutFirewall,
    roi_size: int = DEFAULT_ROI_SIZE,
    panel_px: int = DEFAULT_PANEL_PX,
    block_px: int = 32,
    edge_margin_vx: int = 8,
    recto_sign_overrides: Mapping[str, int] | None = None,
    ct_opener: Callable[[BlindTarget, Path], CtSource] = open_http_ct,
    mesh_loader: Callable[[BlindTarget, Path], tuple[tifxyz.Tifxyz, Path]] = load_target_mesh,
    skip_unavailable: bool = False,
    allow_blind_opt_in: bool = False,
    allow_subletter_panel_px: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[list[tuple[TargetPlan, CtSource]], list[dict[str, Any]]]:
    """Plan every target before any inference.

    Each target's identity (CT URL, sealed scrolls, canonical GP volume, blind opt-in, known-answer
    record) is checked before its mesh or CT is opened, and the opened CT source must read that URL and
    declare its fetch chunks. Firewall violations and integrity failures always raise, and so does
    any failure of a known-answer target (a pack never silently loses its positive controls); any
    other failure raises unless ``skip_unavailable`` records it and moves on. Finally every plan is
    re-windowed to the smallest planned panel size, so all targets' panels share one size.
    """
    if not allow_subletter_panel_px and panel_px < MIN_LEGIBLE_PANEL_PX:
        raise ValueError(
            f"panel_px={panel_px} is below MIN_LEGIBLE_PANEL_PX={MIN_LEGIBLE_PANEL_PX} (MAIN-043: "
            "sub-letter panels are unreadable); pass allow_subletter_panel_px=True only for synthetic tests"
        )
    overrides = dict(recto_sign_overrides or {})
    stray = sorted(set(overrides) - {t.name for t in targets})
    if stray:
        raise ValueError(f"recto sign overrides for targets that are not selected: {stray}")
    if len({t.name.lower() for t in targets}) != len(targets):
        raise ValueError("target names must be unique (ignoring case)")
    for target in targets:
        check_target_identity(target, firewall, allow_blind_opt_in=allow_blind_opt_in)
    planned: list[tuple[TargetPlan, CtSource]] = []
    skipped: list[dict[str, Any]] = []
    for target in targets:
        try:
            mesh, mesh_path = mesh_loader(target, data_root)
            ct = ct_opener(target, data_root)
            source = check_ct_source(target, ct)
            plan = plan_target(
                target,
                mesh,
                mesh_path=mesh_path,
                ct_shape_zyx=tuple(source["ct_shape_zyx"]),
                firewall=firewall,
                roi_size=roi_size,
                panel_px=panel_px,
                block_px=block_px,
                edge_margin_vx=edge_margin_vx,
                recto_sign_override=overrides.get(target.name),
                ct_chunks_zyx=tuple(source["fetch_chunks_zyx"]),
                allow_blind_opt_in=allow_blind_opt_in,
                allow_subletter_panel_px=allow_subletter_panel_px,
            )
            plan.firewall.update(source)
        except (fw.HoldoutViolationError, TargetIntegrityError):
            raise
        except Exception as exc:
            if not skip_unavailable or target.group == KNOWN_ANSWER:
                raise PlanError(f"{target.name}: {type(exc).__name__}: {exc}") from exc
            skipped.append({"target": target.name, "group": target.group, "reason": f"{type(exc).__name__}: {exc}"})
            log(f"[plan] SKIP {target.name}: {exc}")
            continue
        planned.append((plan, ct))
    if planned:
        common = min(plan.panel_px for plan, _ in planned)
        planned = [(rewindow_plan(plan, common), ct) for plan, ct in planned]
    for plan, _ in planned:
        warn = f" warnings={plan.warnings}" if plan.warnings else ""
        log(
            f"[plan] {plan.target.name}: roi_origin={plan.roi_origin_zyx} size={plan.roi_size} recto_sign={plan.recto_sign:+d} "
            f"({plan.recto_sign_status}) window={plan.window_rc} {plan.panel_px}px anchor_dist={plan.anchor_distance_vx:.1f}vx{warn}"
        )
    return planned, skipped


def render_blind_pack(
    arms: Sequence[PredictorArm],
    targets: Sequence[BlindTarget],
    *,
    data_root: Path | str,
    readers_root: Path | str = DEFAULT_READERS_ROOT,
    key_root: Path | str | None = None,
    pack_id: str | None = None,
    roi_size: int = DEFAULT_ROI_SIZE,
    panel_px: int = DEFAULT_PANEL_PX,
    block_px: int = 32,
    display_scale: int = DEFAULT_DISPLAY_SCALE,
    edge_margin_vx: int = 8,
    reader_slots: Sequence[str] = ("reader_a", "reader_b"),
    recto_sign_overrides: Mapping[str, int] | None = None,
    seed: int | None = None,
    firewall: fw.HoldoutFirewall | None = None,
    ct_opener: Callable[[BlindTarget, Path], CtSource] = open_http_ct,
    mesh_loader: Callable[[BlindTarget, Path], tuple[tifxyz.Tifxyz, Path]] = load_target_mesh,
    skip_unavailable: bool = False,
    allow_blind_opt_in: bool = False,
    allow_subletter_panel_px: bool = False,
    argv: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Plan, predict, project and write one blind pack. Returns the pack summary (paths, counts, receipt).

    Every name, output path and reader-facing token is checked before any target is planned or any
    arm is run. The edge margin is raised to the largest ``context_margin_vx`` among the arms (the
    shell near a crop face that a checkpoint's own tiled inference never writes), so no panel samples
    it. Only the incumbent Arm T configuration may carry the name ``arm_t`` (the scorer's default
    baseline). A blind opt-in target (PHerc0306B) needs ``allow_blind_opt_in``.
    """
    t_start = time.perf_counter()
    if not allow_subletter_panel_px and panel_px < MIN_LEGIBLE_PANEL_PX:
        raise ValueError(
            f"panel_px={panel_px} is below MIN_LEGIBLE_PANEL_PX={MIN_LEGIBLE_PANEL_PX} (MAIN-043: "
            "sub-letter panels are unreadable); pass allow_subletter_panel_px=True only for synthetic tests"
        )
    if not arms:
        raise ValueError("at least one predictor arm is needed")
    if not targets:
        raise ValueError("at least one target is needed")
    names = [a.name for a in arms]
    for name in names:
        check_plain_name(name, "arm name", min_chars=MIN_NAME_CHARS)
    if len({n.lower() for n in names}) != len(names) or any("__" in n for n in names):
        raise ValueError(f"arm names must be unique (ignoring case) and free of '__': {names}")
    for arm in arms:
        desc = arm.describe()
        if arm.name.lower() == ARM_T_NAME and not (getattr(arm, "kind", None) == ArmTArm.kind and desc.get("incumbent") is True):
            raise ValueError(f"only the incumbent Arm T arm may be named {ARM_T_NAME!r} (it is the default baseline)")
    data_root = Path(data_root)
    key_root = Path(key_root) if key_root is not None else data_root / "outputs"
    pack_id = pack_id or default_pack_id()
    _, key_dir = check_pack_layout(pack_id, reader_slots, readers_root, key_root / pack_id)
    for arm in arms:
        for t in targets:
            for kind in PANEL_KINDS:
                check_key_path_length(key_dir, check_panel_uid(f"{arm.name}__{t.name}__{kind}"))
    firewall = firewall or fw.HoldoutFirewall()
    # Refuse names that would unblind a reader before any work (write_blind_pack checks the final texts too).
    early_tokens = {
        *names,
        *(getattr(a, "kind", "") for a in arms),
        *(
            tok
            for t in targets
            for tok in (
                t.name,
                t.group,
                t.scroll,
                t.volume_id,
                Path(t.mesh).name,
                firewall.resolve_record_parent(t.scroll, volume_id=t.volume_id),
            )
        ),
        *PANEL_KINDS,
    }
    named = reader_text_leaks(" ".join([pack_id, *reader_slots]), sorted(tok for tok in early_tokens if tok), min_len=1)
    if named:
        raise ValueError(f"the pack id or reader slot names would show readers {named}: choose neutral names")
    context_margins = {a.name: int(getattr(a, "context_margin_vx", 0) or 0) for a in arms}
    margin = max([int(edge_margin_vx), *context_margins.values()])
    if margin > int(edge_margin_vx):
        log(
            f"[plan] edge margin raised from {edge_margin_vx} to {margin} vx: the checkpoints never write a voxel "
            f"that close to a crop face in their own tiled inference ({context_margins})"
        )
    seed = int(secrets.randbits(63)) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    settings = {
        "roi_size": roi_size,
        "panel_px_max": panel_px,
        "block_px": block_px,
        "display_scale": display_scale,
        "edge_margin_vx_requested": int(edge_margin_vx),
        "edge_margin_vx": margin,
        "arm_context_margins_vx": context_margins,
        "reader_slots": list(reader_slots),
        "allow_subletter_panel_px": bool(allow_subletter_panel_px),
        "control_kind": CONTROL_KIND,
        "control_method": DEFAULT_CONTROL_METHOD,
    }

    planned, skipped = plan_targets(
        targets,
        data_root=data_root,
        firewall=firewall,
        roi_size=roi_size,
        panel_px=panel_px,
        block_px=block_px,
        edge_margin_vx=margin,
        recto_sign_overrides=recto_sign_overrides,
        ct_opener=ct_opener,
        mesh_loader=mesh_loader,
        skip_unavailable=skip_unavailable,
        allow_blind_opt_in=allow_blind_opt_in,
        allow_subletter_panel_px=allow_subletter_panel_px,
        log=log,
    )
    if not planned:
        raise PlanError("no target could be planned")

    panels: list[Panel] = []
    timings: list[dict[str, Any]] = []
    target_records: dict[str, Any] = {}
    # Grouped by pitch (stable), so Arm T rebuilds its predictor as rarely as possible; panel order is
    # randomised per reader anyway.
    for plan, ct in sorted(planned, key=lambda pc: pc[0].target.pitch_um):
        t = plan.target
        o = plan.roi_origin_zyx
        hi = tuple(v + plan.roi_size for v in o)
        t0 = time.perf_counter()
        ct_roi = np.ascontiguousarray(ct.read(o, hi))
        if ct_roi.shape != (plan.roi_size,) * 3:
            raise RuntimeError(f"{t.name}: CT read returned {ct_roi.shape}, expected {(plan.roi_size,) * 3}")
        ct_s = time.perf_counter() - t0
        record = plan.summary()
        record["ct_roi_sha256"] = hashlib.sha256(ct_roi.tobytes()).hexdigest()
        record["ct_roi_dtype"] = str(ct_roi.dtype)
        record["ct_nonzero_frac"] = round(float((ct_roi > 0).mean()), 4)
        if record["ct_nonzero_frac"] < 0.05:
            record["warnings"].append(f"CT ROI is {100 * (1 - record['ct_nonzero_frac']):.0f}% zero (masked or outside the scroll)")
        log(f"[ct] {t.name}: read {ct_roi.shape} in {ct_s:.1f}s nonzero={record['ct_nonzero_frac']}")
        for arm in arms:
            t1 = time.perf_counter()
            slab_maps = render_arm_on_target(arm, plan, ct_roi)
            dt = time.perf_counter() - t1
            timings.append({"target": t.name, "arm": arm.name, "seconds": round(dt, 2)})
            stats = {k: round(float(v.mean()), 5) for k, v in slab_maps.items()}
            log(f"[arm] {arm.name} on {t.name}: {dt:.1f}s slab means {stats}")
            eff = dict(getattr(arm, "last_effective", None) or {})
            if eff:
                record.setdefault("arm_inference", {})[arm.name] = eff
            crops = int(eff.get("forward_passes", eff.get("crops", 1)))
            if crops > 1:
                seam = (
                    f"{arm.name} tiled the {plan.roi_size}^3 ROI in {crops} crops of {eff.get('crop_size')}^3 "
                    "(crop-legal <= 256^3 tiling; inspect contact sheets for any crop boundary artifacts)"
                )
                record["warnings"].append(seam)
                log(f"[warn] {seam}")
            panels.extend(
                build_target_panels(
                    arm.name,
                    plan,
                    slab_maps,
                    block_px=block_px,
                    display_scale=display_scale,
                    rng=rng,
                    control_method=DEFAULT_CONTROL_METHOD,
                )
            )
        target_records[t.name] = record
        del ct_roi
    for arm in arms:
        release = getattr(arm, "release", None)
        if callable(release):
            release()

    arm_descriptions = {a.name: a.describe() for a in arms}
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "pack_id": pack_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "argv": list(argv) if argv is not None else None,
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "host": platform.node(),
        "platform": platform.platform(),
        "data_root": str(data_root),
        "seed": seed,
        "settings": settings,
        "skipped_targets": skipped,
        "timings": timings,
        "arms": arm_descriptions,
        "targets": {
            name: {
                k: rec.get(k)
                for k in (
                    "group",
                    "roi_origin_zyx",
                    "roi_size",
                    "recto_sign",
                    "recto_sign_source",
                    "recto_sign_status",
                    "recto_sign_notes",
                    "witness_whole_mesh",
                    "witness_local",
                    "mesh_content_sha256",
                    "mesh_provenance",
                    "edge_margin_vx",
                    "panel_px",
                    "ct_roi_sha256",
                    "arm_inference",
                    "warnings",
                )
            }
            for name, rec in target_records.items()
        },
    }
    json.dumps(receipt, default=_json_default)  # an unserialisable receipt fails here, before the pack is written
    key_extra = {
        "seed": seed,
        "settings": settings,
        "arms": arm_descriptions,
        "targets": target_records,
        "skipped_targets": skipped,
        "holdout_manifest_sha256": firewall.manifest_sha256,
    }
    secret_tokens = {
        tok
        for plan, _ in planned
        for tok in (
            plan.target.scroll,
            plan.target.volume_id,
            plan.firewall.get("physical_parent", ""),
            Path(plan.mesh_path).name,
            Path(plan.target.mesh).name,
        )
    } | {getattr(a, "kind", "") for a in arms}
    result = write_blind_pack(
        panels,
        pack_id=pack_id,
        readers_root=readers_root,
        key_dir=key_dir,
        reader_slots=reader_slots,
        rng=rng,
        panel_mm={name: rec["panel_mm"] for name, rec in target_records.items()},
        key_extra=key_extra,
        secret_tokens=sorted(t for t in secret_tokens if t),
    )
    receipt["outputs"] = result
    receipt["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    receipt_path = key_dir / "RUN_RECEIPT.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, default=_json_default), encoding="utf-8")
    result["receipt_path"] = str(receipt_path)
    result["skipped_targets"] = skipped
    result["elapsed_s"] = receipt["elapsed_s"]
    return result


# ------------------------------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------------------------------

MEASURES = ("score", "sharpness")
PLACEHOLDER_PREFIX = "REPLACE_WITH"
CONTROL_NOTE = (
    "Negative controls are seamless matched null regions (continuous Z-reversed volume projections "
    "or matched blank-sheet regions with zero tile cuts or seams). Controls identical to their "
    "source panel (e.g. uniform predictions) are excluded from control false-call counts."
)


def _rating(value: Any, what: str, pid: str, slot: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1, 2, 3):
        raise ValueError(f"{slot}/{pid}: {what} must be an integer 0-3 or null, got {value!r}")
    return int(value)


def _mean(values: Sequence[float]) -> float | None:
    return round(float(np.mean(values)), 4) if values else None


def _cell(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Means of one table cell, with the targets each mean actually rests on."""
    out: dict[str, Any] = {"n": len(rows), "targets_in_pack": sorted({r["target"] for r in rows})}
    for measure, count_key in (("score", "n_scored"), ("sharpness", "n_sharpness_rated")):
        rated = [r for r in rows if r[measure] is not None]
        out[count_key] = len(rated)
        out[f"{measure}_mean"] = _mean([r[measure] for r in rated])
        out[f"{measure}_targets"] = sorted({r["target"] for r in rated})
    return out


def _usable(row: Mapping[str, Any]) -> bool:
    """Whether a row enters the per-slab tables.

    A bleed slab says which side it looked at only when the target's recto sign is ``consistent``
    with every decisive witness; a control whose shuffle left it identical to its source (a uniform
    panel) is no control.
    """
    if row["kind"] in BLEED_SLABS and row["sign_status"] != "consistent":
        return False
    return not (row["kind"] == CONTROL_KIND and row["control_identical_to_source"])


def _recto_minus_bleed(rows: Sequence[dict[str, Any]], measure: str, *, sign_status: str = "consistent") -> dict[str, Any]:
    """Per target, the recto rating minus the mean of that target's rated bleed panels; then over targets.

    Only targets whose recto sign has ``sign_status`` count. A wrong sign moves both bleed slabs to other
    depths (+24..+32 and -64..-32 um instead of -32..-24 and +32..+64 um), so pooling the two does not
    make the contrast independent of the sign: contested targets are reported apart, and that table is
    conditional on the chosen sign.
    """
    per: dict[str, dict[str, list[int]]] = {}
    for r in rows:
        if r[measure] is None or r["sign_status"] != sign_status:
            continue
        side = "recto" if r["kind"] == RECTO_SLAB else "bleed" if r["kind"] in BLEED_SLABS else None
        if side is not None:
            per.setdefault(r["target"], {"recto": [], "bleed": []})[side].append(r[measure])
    diffs = {t: float(np.mean(v["recto"]) - np.mean(v["bleed"])) for t, v in per.items() if v["recto"] and v["bleed"]}
    values = list(diffs.values())
    return {
        "sign_status": sign_status,
        "n_targets": len(values),
        "targets": sorted(diffs),
        "mean_recto_minus_bleed": _mean(values),
        "recto_higher": sum(d > 0 for d in values),
        "ties": sum(d == 0 for d in values),
        "bleed_higher": sum(d < 0 for d in values),
    }


def _paired(rows: Sequence[dict[str, Any]], arm_a: str, arm_b: str, groups: set[str] | None) -> dict[str, Any]:
    """Recto ratings of ``arm_a`` minus ``arm_b``, target by target, on the targets where this reader rated both."""
    rec: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        if r["kind"] == RECTO_SLAB and (groups is None or r["group"] in groups):
            rec[(r["arm"], r["target"])] = r
    both = sorted({t for (a, t) in rec if a == arm_a} & {t for (a, t) in rec if a == arm_b})
    out: dict[str, Any] = {"targets_in_pack": both}
    for measure in ("sharpness", "score"):
        matched = [t for t in both if rec[(arm_a, t)][measure] is not None and rec[(arm_b, t)][measure] is not None]
        diffs = [rec[(arm_a, t)][measure] - rec[(arm_b, t)][measure] for t in matched]
        out[measure] = {
            "n_matched": len(diffs),
            "matched_targets": matched,
            "mean_diff": _mean(diffs),
            "a_better": sum(d > 0 for d in diffs),
            "ties": sum(d == 0 for d in diffs),
            "b_better": sum(d < 0 for d in diffs),
        }
    return out


def _controls(rows: Sequence[dict[str, Any]], arm: str) -> dict[str, Any]:
    """False calls on one arm's seamless null controls (controls identical to their source are left out)."""
    ctrl = [r for r in rows if r["arm"] == arm and r["kind"] == CONTROL_KIND]
    used = [r for r in ctrl if not r["control_identical_to_source"]]
    scores = [r["score"] for r in used if r["score"] is not None]
    sharp = [r["sharpness"] for r in used if r["sharpness"] is not None]
    return {
        "n": len(used),
        "n_excluded_identical_to_source": len(ctrl) - len(used),
        "n_scored": len(scores),
        "n_sharpness_rated": len(sharp),
        "score_ge2": sum(s >= 2 for s in scores),
        "score_3": sum(s == 3 for s in scores),
        "sharpness_ge2": sum(s >= 2 for s in sharp),
        "sharpness_3": sum(s == 3 for s in sharp),
    }


def _summarize_rows(rows: Sequence[dict[str, Any]], arms: Sequence[str], groups: Sequence[str]) -> dict[str, Any]:
    usable = [r for r in rows if _usable(r)]
    by_arm_kind = {a: {k: _cell([r for r in usable if r["arm"] == a and r["kind"] == k]) for k in PANEL_KINDS} for a in arms}
    by_arm_group = {
        a: {
            g: {k: _cell([r for r in usable if r["arm"] == a and r["group"] == g and r["kind"] == k]) for k in PANEL_KINDS}
            for g in groups
        }
        for a in arms
    }
    contrast = {
        a: {
            scope: {
                m: _recto_minus_bleed([r for r in rows if r["arm"] == a and (scope == "all" or r["group"] == scope)], m)
                for m in MEASURES
            }
            for scope in ("all", *groups)
        }
        for a in arms
    }
    contested = {
        a: {m: _recto_minus_bleed([r for r in rows if r["arm"] == a], m, sign_status="contested") for m in MEASURES}
        for a in arms
    }
    pairs = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1 :]:
            pairs[f"{a}_vs_{b}"] = {
                "arm_a": a,
                "arm_b": b,
                **{scope: _paired(rows, a, b, None if scope == "all" else {scope}) for scope in ("all", *groups)},
            }
    return {
        "bleed_tables_leave_out_targets": sorted({r["target"] for r in rows if r["sign_status"] != "consistent"}),
        "by_arm_kind": by_arm_kind,
        "by_arm_group_kind": by_arm_group,
        "controls": {a: _controls(rows, a) for a in arms},
        "controls_note": CONTROL_NOTE,
        "recto_vs_bleed": contrast,
        "recto_vs_bleed_contested_sign_conditional": contested,
        "paired_recto": pairs,
    }


def default_baseline_arm(key: Mapping[str, Any]) -> str | None:
    """The pack's incumbent Arm T arm (kind ``arm_t`` described as ``incumbent``), when there is exactly one."""
    found = [
        name
        for name, desc in (key.get("arms") or {}).items()
        if isinstance(desc, dict) and desc.get("kind") == ArmTArm.kind and desc.get("incumbent") is True
    ]
    return found[0] if len(found) == 1 else None


def _recto_targets(key: Mapping[str, Any], arm: str, scope: str) -> set[str]:
    return {
        p["target"]
        for p in key["panels"].values()
        if p["arm"] == arm and p["kind"] == RECTO_SLAB and (scope == "all" or p["group"] == scope)
    }


def _filled(value: Any, what: str, vpath: Path | str) -> str:
    text = str(value or "").strip()
    if not text or text.upper().startswith(PLACEHOLDER_PREFIX):
        raise ValueError(f"{vpath}: {what} is not filled in (got {value!r})")
    return text


def score_blind_pack(
    key_path: Path | str,
    verdict_paths: Sequence[Path | str],
    *,
    baseline_arm: str | None = None,
) -> dict[str, Any]:
    """Join verdicts to the key and summarise them. Descriptive only: no pass/fail is decided here.

    Each verdict must name this pack, one of its reader slots (once) and that slot's assignment id, and
    must fill in its reader id and model family. The baseline defaults to the incumbent Arm T arm.
    Every summary names the targets and readers it rests on; the report lists the expected, supplied
    and missing reader slots, the readers' model families and any target the pack skipped.
    """
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    if key.get("schema") != KEY_SCHEMA:
        raise ValueError(
            f"{key_path} is a {key.get('schema')!r} key, not {KEY_SCHEMA}: earlier packs do not bind every verdict "
            "to its slot, so render a new pack"
        )
    banned_kinds = sorted(
        {
            str(p.get("kind"))
            for p in (key.get("panels") or {}).values()
            if isinstance(p, Mapping) and str(p.get("kind")) in BANNED_CONTROL_KINDS
        }
        | {
            str(p.get("kind"))
            for info in (key.get("readers") or {}).values()
            if isinstance(info, Mapping)
            for p in (info.get("panels") or {}).values()
            if isinstance(p, Mapping) and str(p.get("kind")) in BANNED_CONTROL_KINDS
        }
    )
    if banned_kinds:
        raise ValueError(
            f"{key_path} contains banned control kind(s) {banned_kinds} (MAIN-043: hard-seamed "
            "tile-shuffled controls are banned; render a new pack with seamless null controls)"
        )
    if not verdict_paths:
        raise ValueError("give at least one verdict")
    for slot, info in key["readers"].items():
        if not str(info.get("assignment_id") or "").strip():
            raise ValueError(f"{key_path}: reader slot {slot!r} has no assignment id")
    arms = sorted(key.get("arms") or {p["arm"] for p in key["panels"].values()})
    groups = sorted({p["group"] for p in key["panels"].values()})
    baseline_source = "given"
    if baseline_arm is None:
        baseline_arm = default_baseline_arm(key)
        baseline_source = "incumbent_arm_t" if baseline_arm is not None else "none"
    if baseline_arm is not None and baseline_arm not in arms:
        raise ValueError(f"baseline arm {baseline_arm!r} is not in the pack (arms: {arms})")
    sign_status = {name: str(rec.get("recto_sign_status", "unknown")) for name, rec in (key.get("targets") or {}).items()}
    skipped = list(key.get("skipped_targets") or [])

    readers_out: list[dict[str, Any]] = []
    seen_slots: set[str] = set()
    for vpath in verdict_paths:
        verdict = json.loads(Path(vpath).read_text(encoding="utf-8"))
        if not isinstance(verdict, dict) or verdict.get("schema") != VERDICT_SCHEMA:
            raise ValueError(f"{vpath} is not a {VERDICT_SCHEMA} verdict")
        slot = str(verdict.get("reader_slot"))
        if verdict.get("pack_id") != key["pack_id"]:
            raise ValueError(f"{vpath}: pack_id {verdict.get('pack_id')!r} is not {key['pack_id']!r}")
        if slot not in key["readers"]:
            raise ValueError(f"{vpath}: reader slot {slot!r} is not in the key")
        if slot in seen_slots:
            raise ValueError(f"{vpath}: reader slot {slot!r} given twice")
        if verdict.get("assignment_id") != key["readers"][slot]["assignment_id"]:
            raise ValueError(
                f"{vpath}: assignment_id does not match reader slot {slot!r} of this pack "
                "(a verdict copied from another pack or slot?)"
            )
        reader_id = _filled(verdict.get("reader_id"), "reader_id", vpath)
        family = _filled(verdict.get("model_family"), "model_family", vpath).lower()
        seen_slots.add(slot)
        key_panels = key["readers"][slot]["panels"]
        given = verdict.get("panels") or {}
        if not isinstance(given, dict):
            raise TypeError(f"{vpath}: panels must be an object keyed by panel id")
        rows = []
        missing = []
        for pid, info in key_panels.items():
            entry = given.get(pid) or {}
            if not isinstance(entry, dict):
                raise TypeError(f"{slot}/{pid}: a panel verdict must be an object")
            score = _rating(entry.get("score"), "score", pid, slot)
            sharp = _rating(entry.get("sharpness"), "sharpness", pid, slot)
            if score is None or sharp is None:
                missing.append(pid)
            panel = key["panels"].get(info["uid"]) or {}
            rows.append(
                {
                    "pid": pid,
                    **{k: info[k] for k in ("uid", "arm", "target", "group", "kind")},
                    "sign_status": sign_status.get(info["target"], "unknown"),
                    "control_identical_to_source": bool(panel.get("control_identical_to_source")),
                    "score": score,
                    "sharpness": sharp,
                    "letters": str(entry.get("letters") or ""),
                    "notes": str(entry.get("notes") or ""),
                }
            )
        readers_out.append(
            {
                "reader_slot": slot,
                "reader_id": reader_id,
                "model_family": family,
                "verdict_path": str(vpath),
                "assignment_id_checked": True,
                "n_panels": len(key_panels),
                "missing_panels": missing,
                "unknown_panel_ids": sorted(set(given) - set(key_panels)),
                "summary": _summarize_rows(rows, arms, groups),
                "rows": rows,
            }
        )

    expected_slots = sorted(key["readers"])
    families = {rd["reader_slot"]: rd["model_family"] for rd in readers_out}
    coverage = {
        "readers_expected": expected_slots,
        "readers_supplied": sorted(seen_slots),
        "missing_slots": sorted(set(expected_slots) - seen_slots),
        "model_families": families,
        "distinct_model_families": sorted(set(families.values())),
        "skipped_targets": skipped,
    }
    stop_rule: dict[str, Any] | None = None
    if baseline_arm is not None:
        stop_rule = {
            "baseline_arm": baseline_arm,
            "baseline_source": baseline_source,
            "question": "Is each candidate arm's recto panel visibly sharper than the baseline's on the same targets?",
            "decision": "not made here: the owner applies the stop rule",
            **coverage,
            "arms": {},
        }
        for arm in arms:
            if arm == baseline_arm:
                continue
            per_scope: dict[str, Any] = {}
            for scope in ("all", *groups):
                in_pack = sorted(_recto_targets(key, arm, scope) & _recto_targets(key, baseline_arm, scope))
                per_reader = {
                    rd["reader_slot"]: _paired(rd["rows"], arm, baseline_arm, None if scope == "all" else {scope})
                    for rd in readers_out
                }
                per_scope[scope] = {
                    "targets_in_pack": in_pack,
                    "recto_sharpness_minus_baseline": {slot: p["sharpness"] for slot, p in per_reader.items()},
                    "recto_score_minus_baseline": {slot: p["score"] for slot, p in per_reader.items()},
                    "readers_rating_every_target": {
                        m: sorted(slot for slot, p in per_reader.items() if in_pack and p[m]["n_matched"] == len(in_pack))
                        for m in ("sharpness", "score")
                    },
                }
            stop_rule["arms"][arm] = per_scope
    return {
        "schema": SCORE_SCHEMA,
        "pack_id": key["pack_id"],
        "key_path": str(key_path),
        "created_utc": datetime.now(UTC).isoformat(),
        "arms": arms,
        "groups": groups,
        "baseline_arm": baseline_arm,
        "target_recto_sign_status": sign_status,
        **coverage,
        "controls_note": CONTROL_NOTE,
        "readers": readers_out,
        "stop_rule_inputs": stop_rule,
    }
