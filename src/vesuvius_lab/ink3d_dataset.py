"""Real S3/HTTPS donor crop cache builder, UV->XYZ 3D target rasterizer, and mesh-slab evaluator.

Pure NumPy/SciPy/numcodecs/httpx (zero torch import, zero s3fs dependency).
Every training crop is validated through `vesuvius_lab.ink3d_firewall.HoldoutFirewall`
BEFORE reading a single CT voxel:
- 0 GP-13 parents in V1 pilot training (`allow_gp_lower=False`)
- PHerc1447 100% SEALED
- PHerc0841 untouched in scratch arms
- Eval parents (`PHerc0139`, `PHerc0172`, `PHerc0306B`) strictly disjoint from training donors.

Supports both Zarr v2 raw uint8 CT volumes (via `vesuvius_lab.ct_sampling.ChunkedVolume`) and
Zarr v3 `sharding_indexed` + Blosc/Zstd 2D label arrays (`inklabels.zarr`, `supervision.zarr`)
without requiring a Zarr v3 runtime upgrade.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from vesuvius_lab import ct_sampling, tifxyz
from vesuvius_lab import ink3d_firewall as fw

S3_PUBLIC_HTTPS_ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
PILOT_EVAL_PARENTS: frozenset[str] = frozenset({"PHerc0139", "PHerc0172", "PHerc0306B"})


@dataclass(frozen=True)
class DonorSegmentSpec:
    segment_id: str
    scroll: str
    split: str  # "train", "eval", or "val_same_scroll"
    volume_id: str
    pitch_um: float
    volume_uri: str
    tifxyz_uri: str
    labels_uri: str
    label_level: str
    row_frac: tuple[float, float] = (0.0, 1.0)
    label_shift_yx: tuple[int, int] = (0, 0)


def shift_mask_2d(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Apply a non-wrapping zero-padded 2D integer pixel shift `(dy, dx)` matching train_ink_detector."""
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


# Live-verified HTTP 200 non-superseded donor & eval segments (0 GP-13 parents, 0 PHerc1447/0841)
PILOT_V1_SEGMENTS: tuple[DonorSegmentSpec, ...] = (
    # --- Native survey-resolution training donors ---
    DonorSegmentSpec(
        segment_id="PHerc0814-20260226000000",
        scroll="PHerc0814",
        split="train",
        volume_id="20250804134230",
        pitch_um=9.362,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0814/segments/20260226000000-46527_2um_try2/mesh/20260226000000-on-20250804134230-9.362um-t2.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0814/segments/20260226000000-46527_2um_try2/ink-labels/2.399um-volume-20260309142202/20260918",
        label_level="2",
    ),
    DonorSegmentSpec(
        segment_id="PHerc0009B-20250919125754",
        scroll="PHerc0009B",
        split="train",
        volume_id="20250521125136",
        pitch_um=8.640,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/mesh/20250919125754-on-20250521125136-8.64um.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918",
        label_level="2",
    ),
    # --- Near-survey (7.91 um) rolled training donors (official catalog identities, zero HF misfile) ---
    DonorSegmentSpec(
        segment_id="PHercParis4-20231012184424",
        scroll="PHercParis4",
        split="train",
        volume_id="20230205180739",
        pitch_um=7.910,
        volume_uri="https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr/0",
        tifxyz_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231012184424/mesh/20231012184424-on-20230205180739-7.91um.tifxyz",
        labels_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918",
        label_level="2",
    ),
    DonorSegmentSpec(
        segment_id="PHercParis4-20231007101619",
        scroll="PHercParis4",
        split="train",
        volume_id="20230205180739",
        pitch_um=7.910,
        volume_uri="https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr/0",
        tifxyz_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231007101619/mesh/20231007101619-on-20230205180739-7.91um.tifxyz",
        labels_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231007101619/ink-labels/2.4um-volume-20260411134726/20260918",
        label_level="2",
    ),
    DonorSegmentSpec(
        segment_id="PHerc1667-20240304144031",
        scroll="PHerc1667",
        split="train",
        volume_id="20231117161658",
        pitch_um=7.910,
        volume_uri="https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0",
        tifxyz_uri="https://data.aws.ash2txt.org/samples/PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/mesh/20240304144031-on-20231117161658-7.91um.tifxyz",
        labels_uri="https://data.aws.ash2txt.org/samples/PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/ink-labels/2.399um-volume-20251217075048/20260918",
        label_level="2",
    ),
    # --- Strictly parent-disjoint held-out native 9.362 um evaluation scroll (PHerc0139) ---
    DonorSegmentSpec(
        segment_id="PHerc0139-w040",
        scroll="PHerc0139",
        split="eval",
        volume_id="20250728140407",
        pitch_um=9.362,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20250831000000-w040_2025083102/mesh/20250831000000-on-20250728140407-9.362um-t2.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20250831000000-w040_2025083102/ink-labels/9.362um-volume-20250728140407/20260918",
        label_level="0",
    ),
    DonorSegmentSpec(
        segment_id="PHerc0139-w044",
        scroll="PHerc0139",
        split="eval",
        volume_id="20250728140407",
        pitch_um=9.362,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20260115000000-w044_2026011522/mesh/20260115000000-on-20250728140407-9.362um-t2.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20260115000000-w044_2026011522/ink-labels/9.362um-volume-20250728140407/20260918",
        label_level="0",
    ),
)

# Live-verified HTTP 200 V1.1 registry: 7 train segments (4 scrolls), 1 spatially-disjoint same-scroll
# val split (PHerc0814 rows [0.80, 1.0] vs train [0.0, 0.68], >=2.4 mm buffer), and 3 cross-scroll eval
# segments (PHerc0139 w040/w044/w045, all verified sheet-aligned).
PILOT_V1_1_SEGMENTS: tuple[DonorSegmentSpec, ...] = (
    # --- Native & near-survey training donors (7 segments across 4 non-GP parent scrolls) ---
    DonorSegmentSpec(
        segment_id="PHerc0814-20260226000000",
        scroll="PHerc0814",
        split="train",
        volume_id="20250804134230",
        pitch_um=9.362,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0814/segments/20260226000000-46527_2um_try2/mesh/20260226000000-on-20250804134230-9.362um-t2.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0814/segments/20260226000000-46527_2um_try2/ink-labels/2.399um-volume-20260309142202/20260918",
        label_level="2",
        row_frac=(0.0, 0.68),
    ),
    DonorSegmentSpec(
        segment_id="PHerc0009B-20250919125754",
        scroll="PHerc0009B",
        split="train",
        volume_id="20250521125136",
        pitch_um=8.640,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/mesh/20250919125754-on-20250521125136-8.64um.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918",
        label_level="2",
    ),
    DonorSegmentSpec(
        segment_id="PHercParis4-20231012184424",
        scroll="PHercParis4",
        split="train",
        volume_id="20230205180739",
        pitch_um=7.910,
        volume_uri="https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr/0",
        tifxyz_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231012184424/mesh/20231012184424-on-20230205180739-7.91um.tifxyz",
        labels_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231012184424/ink-labels/2.4um-volume-20260411134726/20260918",
        label_level="2",
    ),
    DonorSegmentSpec(
        segment_id="PHercParis4-20231007101619",
        scroll="PHercParis4",
        split="train",
        volume_id="20230205180739",
        pitch_um=7.910,
        volume_uri="https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr/0",
        tifxyz_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231007101619/mesh/20231007101619-on-20230205180739-7.91um.tifxyz",
        labels_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231007101619/ink-labels/2.4um-volume-20260411134726/20260918",
        label_level="2",
    ),
    DonorSegmentSpec(
        segment_id="PHercParis4-20231210121321",
        scroll="PHercParis4",
        split="train",
        volume_id="20230205180739",
        pitch_um=7.910,
        volume_uri="https://data.aws.ash2txt.org/samples/PHercParis4/volumes/20230205180739-7.910um-54keV-masked.zarr/0",
        tifxyz_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231210121321/mesh/20231210121321-on-20230205180739-7.91um.tifxyz",
        labels_uri="https://data.aws.ash2txt.org/samples/PHercParis4/segments/20231210121321/ink-labels/2.4um-volume-20260411134726/20260918",
        label_level="2",
    ),
    DonorSegmentSpec(
        segment_id="PHerc1667-20240304144031",
        scroll="PHerc1667",
        split="train",
        volume_id="20231117161658",
        pitch_um=7.910,
        volume_uri="https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0",
        tifxyz_uri="https://data.aws.ash2txt.org/samples/PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/mesh/20240304144031-on-20231117161658-7.91um.tifxyz",
        labels_uri="https://data.aws.ash2txt.org/samples/PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/ink-labels/2.399um-volume-20251217075048/20260918",
        label_level="2",
    ),
    DonorSegmentSpec(
        segment_id="PHerc1667-20240304161941",
        scroll="PHerc1667",
        split="train",
        volume_id="20231117161658",
        pitch_um=7.910,
        volume_uri="https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0",
        tifxyz_uri="https://data.aws.ash2txt.org/samples/PHerc1667/segments/20240304161941-w023_20240304161941_flatboi/mesh/20240304161941-on-20231117161658-7.91um.tifxyz",
        labels_uri="https://data.aws.ash2txt.org/samples/PHerc1667/segments/20240304161941-w023_20240304161941_flatboi/ink-labels/2.399um-volume-20251217075048/20260918",
        label_level="2",
    ),
    # --- Spatially-disjoint same-scroll held-out validation (PHerc0814 rows [0.80, 1.0]) ---
    DonorSegmentSpec(
        segment_id="PHerc0814-20260226000000-val",
        scroll="PHerc0814",
        split="val_same_scroll",
        volume_id="20250804134230",
        pitch_um=9.362,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0814/segments/20260226000000-46527_2um_try2/mesh/20260226000000-on-20250804134230-9.362um-t2.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0814/segments/20260226000000-46527_2um_try2/ink-labels/2.399um-volume-20260309142202/20260918",
        label_level="2",
        row_frac=(0.80, 1.0),
    ),
    # --- Strictly parent-disjoint held-out native 9.362 um evaluation scroll (PHerc0139) ---
    DonorSegmentSpec(
        segment_id="PHerc0139-w040",
        scroll="PHerc0139",
        split="eval",
        volume_id="20250728140407",
        pitch_um=9.362,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20250831000000-w040_2025083102/mesh/20250831000000-on-20250728140407-9.362um-t2.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20250831000000-w040_2025083102/ink-labels/9.362um-volume-20250728140407/20260918",
        label_level="0",
    ),
    DonorSegmentSpec(
        segment_id="PHerc0139-w044",
        scroll="PHerc0139",
        split="eval",
        volume_id="20250728140407",
        pitch_um=9.362,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20260115000000-w044_2026011522/mesh/20260115000000-on-20250728140407-9.362um-t2.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20260115000000-w044_2026011522/ink-labels/9.362um-volume-20250728140407/20260918",
        label_level="0",
    ),
    DonorSegmentSpec(
        segment_id="PHerc0139-w045",
        scroll="PHerc0139",
        split="eval",
        volume_id="20250728140407",
        pitch_um=9.362,
        volume_uri="s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        tifxyz_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20260126000000-w045_2026012619/mesh/20260126000000-on-20250728140407-9.362um-t2.tifxyz",
        labels_uri="s3://vesuvius-challenge-open-data/PHerc0139/segments/20260126000000-w045_2026012619/ink-labels/2.399um-volume-20260102150214/20260918",
        label_level="2",
    ),
)

# V2.0 aligned registry: applies model-free CT-to-CT high-pass NCC verified `label_shift_yx` per mesh:
# - PHerc0814 uses `-t2.tifxyz` (matching `-t2.zarr`, train-only rows [0.25..0.55] NCC +0.7534 at [0,0] vs -0.0990 at [-8,-7]) -> (0, 0).
# - PHerc0009B uses non-t2 `8.64um.tifxyz` vs `2.401um` non-t2 labels (shape 6340x5130, NCC -0.0357 -> +0.5297 at [-5,-8]) -> (-5, -8).
# - PHerc0139 w040/w044 native & Paris4/1667 -> (0, 0).
PILOT_V2_0_SEGMENTS: tuple[DonorSegmentSpec, ...] = tuple(
    DonorSegmentSpec(
        segment_id=s.segment_id,
        scroll=s.scroll,
        split=s.split,
        volume_id=s.volume_id,
        pitch_um=s.pitch_um,
        volume_uri=s.volume_uri,
        tifxyz_uri=s.tifxyz_uri,
        labels_uri=s.labels_uri,
        label_level=s.label_level,
        row_frac=s.row_frac,
        label_shift_yx=((-5, -8) if s.scroll == "PHerc0009B" else (0, 0)),
    )
    for s in PILOT_V1_1_SEGMENTS
)


def uri_to_https(uri: str) -> str:
    """Resolve `s3://vesuvius-challenge-open-data/...` or `https://...` to a public HTTPS URL."""
    clean = uri.rstrip("/")
    if clean.startswith(("https://", "http://")):
        return clean
    if clean.startswith("s3://vesuvius-challenge-open-data/"):
        rel = clean.removeprefix("s3://vesuvius-challenge-open-data/")
        return f"{S3_PUBLIC_HTTPS_ROOT}/{rel}"
    raise ValueError(f"Unsupported public data URI (expected https:// or s3://vesuvius-challenge-open-data/): {uri!r}")


def validate_segment_registry(
    segments: tuple[DonorSegmentSpec, ...] = PILOT_V1_SEGMENTS,
    firewall: fw.HoldoutFirewall | None = None,
) -> dict[str, Any]:
    """Audit every segment in the registry against HoldoutFirewall before any network I/O."""
    fwall = firewall or fw.HoldoutFirewall()
    train_parents: set[str] = set()
    eval_parents: set[str] = set()
    val_same_parents: set[str] = set()
    train_row_ranges: dict[tuple[str, str], list[tuple[float, float]]] = {}
    val_same_row_ranges: dict[tuple[str, str], list[tuple[float, float]]] = {}

    for seg in segments:
        fwall.assert_not_sealed(seg.scroll, context=f"registry:{seg.segment_id}")
        uri_to_https(seg.volume_uri)
        uri_to_https(seg.tifxyz_uri)
        uri_to_https(seg.labels_uri)
        lo, hi = seg.row_frac
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError(f"Invalid row_frac={seg.row_frac!r} on {seg.segment_id}")
        if seg.split == "train":
            fwall.assert_training_box_allowed(
                seg.scroll,
                0,
                96,
                volume_id=seg.volume_id,
                allow_gp_lower=False,
                eval_parents=PILOT_EVAL_PARENTS,
            )
            train_parents.add(seg.scroll)
            train_row_ranges.setdefault((seg.scroll, seg.tifxyz_uri), []).append((lo, hi))
        elif seg.split == "eval":
            eval_parents.add(seg.scroll)
        elif seg.split == "val_same_scroll":
            # Same-scroll validation is diagnostic only; must never touch sealed/GP/eval parents
            fwall.assert_training_box_allowed(
                seg.scroll,
                0,
                96,
                volume_id=seg.volume_id,
                allow_gp_lower=False,
                eval_parents=PILOT_EVAL_PARENTS,
            )
            val_same_parents.add(seg.scroll)
            val_same_row_ranges.setdefault((seg.scroll, seg.tifxyz_uri), []).append((lo, hi))
        else:
            raise ValueError(f"Unknown split {seg.split!r} on {seg.segment_id}")

    overlap = train_parents & eval_parents
    if overlap:
        raise fw.HoldoutViolationError(f"Train/eval parent overlap detected: {sorted(overlap)}")

    # Verify same-scroll val row_frac intervals are strictly disjoint from train intervals with >=0.05 gap
    for key, val_ranges in val_same_row_ranges.items():
        for vlo, vhi in val_ranges:
            for tlo, thi in train_row_ranges.get(key, []):
                if not (vlo >= thi + 0.05 or tlo >= vhi + 0.05):
                    raise fw.HoldoutViolationError(
                        f"Same-scroll train/val row_frac overlap or <0.05 buffer on {key[0]}: "
                        f"train={(tlo, thi)} vs val={(vlo, vhi)}"
                    )

    return {
        "valid": True,
        "train_segments": sum(1 for s in segments if s.split == "train"),
        "val_same_scroll_segments": sum(1 for s in segments if s.split == "val_same_scroll"),
        "eval_segments": sum(1 for s in segments if s.split == "eval"),
        "train_parents": sorted(train_parents),
        "val_same_scroll_parents": sorted(val_same_parents),
        "eval_parents": sorted(eval_parents),
        "holdout_manifest_sha256": fwall.manifest_sha256,
    }


def _interp_mesh_and_normals(
    mesh: tifxyz.Tifxyz,
    rows_px: np.ndarray,
    cols_px: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly interpolate 3D XYZ coordinates and unit normals at arbitrary render pixel coords.

    Returns:
        pts_xyz: float32 `(..., 3)` in `(x, y, z)` L0 voxel coordinates.
        nrm_xyz: float32 `(..., 3)` unit normals `normalize(dS/dr x dS/dc)`.
        valid: bool `(...)` mask where all 4 surrounding grid nodes are valid.
    """
    gh, gw = mesh.grid_shape
    stride = float(mesh.stride)
    gr = np.asarray(rows_px, dtype=np.float64) / stride
    gc = np.asarray(cols_px, dtype=np.float64) / stride

    r0 = np.floor(gr).astype(np.int64)
    c0 = np.floor(gc).astype(np.int64)
    fr = gr - r0
    fc = gc - c0

    in_bounds = (r0 >= 0) & (r0 < gh - 1) & (c0 >= 0) & (c0 < gw - 1)
    r0c = np.clip(r0, 0, max(0, gh - 2))
    c0c = np.clip(c0, 0, max(0, gw - 2))

    v00 = mesh.valid[r0c, c0c]
    v01 = mesh.valid[r0c, c0c + 1]
    v10 = mesh.valid[r0c + 1, c0c]
    v11 = mesh.valid[r0c + 1, c0c + 1]
    valid = in_bounds & v00 & v01 & v10 & v11

    w00 = ((1.0 - fr) * (1.0 - fc))[..., None]
    w01 = ((1.0 - fr) * fc)[..., None]
    w10 = (fr * (1.0 - fc))[..., None]
    w11 = (fr * fc)[..., None]

    xyz_hw3 = np.moveaxis(mesh.xyz, 0, -1).astype(np.float64)  # [gh, gw, 3]
    p00 = xyz_hw3[r0c, c0c]
    p01 = xyz_hw3[r0c, c0c + 1]
    p10 = xyz_hw3[r0c + 1, c0c]
    p11 = xyz_hw3[r0c + 1, c0c + 1]

    pts = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11

    dr = (1.0 - fc)[..., None] * (p10 - p00) + fc[..., None] * (p11 - p01)
    dc = (1.0 - fr)[..., None] * (p01 - p00) + fr[..., None] * (p11 - p10)
    raw_n = np.cross(dr, dc)
    nnorm = np.linalg.norm(raw_n, axis=-1, keepdims=True)
    good_n = nnorm[..., 0] > 1e-8
    nrm = np.divide(raw_n, np.maximum(nnorm, 1e-8))
    valid = valid & good_n
    return pts.astype(np.float32), nrm.astype(np.float32), valid


def rasterize_mesh_crop_targets(
    mesh: tifxyz.Tifxyz,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    crop_origin_zyx: tuple[int, int, int],
    *,
    crop_size: int = 96,
    pitch_um: float = 9.362,
    normal_oriented: bool = False,
    recto_sigma_um: float = 12.0,
    recto_trunc_um: float = 30.0,
    ink_sigma_um: float = 8.0,
    ink_trunc_um: float = 18.0,
    void_margin_um: float = 55.0,
    normal_offset_um: float = 0.0,
    ct_zyx: np.ndarray | None = None,
    air_only_recto_void: bool = False,
) -> dict[str, np.ndarray]:
    """Rasterize 2D UV surface mesh + ink/supervision labels into an axis-aligned 3D CT crop.

    V2.0 fixes:
    - `normal_offset_um`: shifts mesh nodes along their local unit normal (`pts + (offset/pitch)*nrm`)
      to snap onto the model-free CT density peak before KD-tree distance/target rasterization.
    - `air_only_recto_void`: when True with `ct_zyx`, supervises `recto=0` strictly on CT-confirmed
      air/inter-wrap void (`ct < air_p25` or immediate low-CT flank `18 < d <= 45 um`) and leaves
      unlabeled distant bright papyrus wraps ignored (`recto_mask=0`), eliminating the `1/N_wraps`
      multi-wrap Bayes ceiling discovered in V1.1 forensics.
    """
    z0, y0, x0 = (int(v) for v in crop_origin_zyx)
    d = h = w = int(crop_size)
    halo_vx = max(4.0, (void_margin_um + abs(float(normal_offset_um)) + 10.0) / float(pitch_um))

    def _zeros_f() -> np.ndarray:
        return np.zeros((d, h, w), dtype=np.float32)

    def _empty_targets() -> dict[str, np.ndarray]:
        return {
            "ink": _zeros_f(),
            "ink_mask": _zeros_f(),
            "recto": _zeros_f(),
            "recto_mask": _zeros_f(),
            "normal_xyz": np.zeros((3, d, h, w), dtype=np.float32),
            "normal_signed_mask": _zeros_f(),
            "normal_unsigned_mask": _zeros_f(),
            "ir": _zeros_f(),
            "ir_mask": _zeros_f(),
            "adj_blank_mask": _zeros_f(),
            "q_teacher": _zeros_f(),
            "teacher_weight": _zeros_f(),
            "teacher_mask": _zeros_f(),
        }

    mx, my, mz = mesh.xyz[0], mesh.xyz[1], mesh.xyz[2]
    near = (
        mesh.valid
        & (mx >= x0 - halo_vx)
        & (mx <= x0 + w + halo_vx)
        & (my >= y0 - halo_vx)
        & (my <= y0 + h + halo_vx)
        & (mz >= z0 - halo_vx)
        & (mz <= z0 + d + halo_vx)
    )
    if not np.any(near):
        return _empty_targets()

    stride = float(mesh.stride)
    lh, lw = ink_2d.shape
    pix_h, pix_w = mesh.pixel_shape
    scale_r = lh / max(1.0, float(pix_h))
    scale_c = lw / max(1.0, float(pix_w))

    # Dilate coarse grid hit mask by 1 cell and interpolate per connected component so multi-wrap
    # curved meshes never allocate giant empty UV bounding boxes spanning unrelated scroll turns.
    near_dil = ndimage.binary_dilation(near, structure=np.ones((3, 3), dtype=bool))
    comp_lbl, n_comp = ndimage.label(near_dil, structure=np.ones((3, 3), dtype=bool))
    pts_parts: list[np.ndarray] = []
    nrm_parts: list[np.ndarray] = []
    rr_parts: list[np.ndarray] = []
    cc_parts: list[np.ndarray] = []
    for cid in range(1, n_comp + 1):
        crs, ccs = np.nonzero(comp_lbl == cid)
        r_px_lo = max(0, math.floor(int(crs.min()) * stride))
        r_px_hi = min(pix_h - 1, math.ceil(int(crs.max()) * stride))
        c_px_lo = max(0, math.floor(int(ccs.min()) * stride))
        c_px_hi = min(pix_w - 1, math.ceil(int(ccs.max()) * stride))
        rr = np.arange(r_px_lo, r_px_hi + 1, 1, dtype=np.float64)
        cc = np.arange(c_px_lo, c_px_hi + 1, 1, dtype=np.float64)
        rr_g, cc_g = np.meshgrid(rr, cc, indexing="ij")
        pts_xyz, nrm_xyz, valid_uv = _interp_mesh_and_normals(mesh, rr_g, cc_g)
        in_halo = (
            valid_uv
            & (pts_xyz[..., 0] >= x0 - halo_vx)
            & (pts_xyz[..., 0] <= x0 + w + halo_vx)
            & (pts_xyz[..., 1] >= y0 - halo_vx)
            & (pts_xyz[..., 1] <= y0 + h + halo_vx)
            & (pts_xyz[..., 2] >= z0 - halo_vx)
            & (pts_xyz[..., 2] <= z0 + d + halo_vx)
        )
        if np.any(in_halo):
            pts_parts.append(pts_xyz[in_halo])
            nrm_parts.append(nrm_xyz[in_halo])
            rr_parts.append(rr_g[in_halo])
            cc_parts.append(cc_g[in_halo])

    if not pts_parts:
        return _empty_targets()

    pts_f = np.concatenate(pts_parts, axis=0)
    nrm_f = np.concatenate(nrm_parts, axis=0)
    rr_f = np.concatenate(rr_parts, axis=0)
    cc_f = np.concatenate(cc_parts, axis=0)
    if abs(float(normal_offset_um)) > 1e-6:
        pts_f = pts_f + (float(normal_offset_um) / float(pitch_um)) * nrm_f
    lr_idx = np.clip(np.round(rr_f * scale_r).astype(np.int64), 0, lh - 1)
    lc_idx = np.clip(np.round(cc_f * scale_c).astype(np.int64), 0, lw - 1)
    ink_f = (ink_2d[lr_idx, lc_idx] > 0).astype(np.float32)
    sup_f = (sup_2d[lr_idx, lc_idx] > 0).astype(np.float32)

    tree = cKDTree(pts_f)
    # Bounded 3D sub-box + exact distance_upper_bound skips empty air outside every supervision band!
    max_cutoff_um = max(float(recto_trunc_um), float(ink_trunc_um), float(void_margin_um), 45.0)
    max_cutoff_vx = max_cutoff_um / float(pitch_um) + 1.0
    pad_vx = math.ceil(max_cutoff_vx)
    bx0 = max(0, math.floor(float(pts_f[:, 0].min()) - x0) - pad_vx)
    bx1 = min(w, math.ceil(float(pts_f[:, 0].max()) - x0) + pad_vx + 1)
    by0 = max(0, math.floor(float(pts_f[:, 1].min()) - y0) - pad_vx)
    by1 = min(h, math.ceil(float(pts_f[:, 1].max()) - y0) + pad_vx + 1)
    bz0 = max(0, math.floor(float(pts_f[:, 2].min()) - z0) - pad_vx)
    bz1 = min(d, math.ceil(float(pts_f[:, 2].max()) - z0) + pad_vx + 1)

    n_tot = d * h * w
    dists_um = np.full(n_tot, np.inf, dtype=np.float32)
    abs_d_um = np.full(n_tot, np.inf, dtype=np.float32)
    in_proj = np.zeros(n_tot, dtype=bool)
    nn_ink = np.zeros(n_tot, dtype=np.float32)
    nn_sup = np.zeros(n_tot, dtype=np.float32)
    n_nn = np.zeros((n_tot, 3), dtype=np.float32)

    if bz1 > bz0 and by1 > by0 and bx1 > bx0:
        zz, yy, xx = np.meshgrid(
            np.arange(z0 + bz0, z0 + bz1, dtype=np.float32),
            np.arange(y0 + by0, y0 + by1, dtype=np.float32),
            np.arange(x0 + bx0, x0 + bx1, dtype=np.float32),
            indexing="ij",
        )
        q_sub = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        dists_vx_sub, nn_idx_sub = tree.query(q_sub, k=1, distance_upper_bound=max_cutoff_vx, workers=-1)
        hit = np.isfinite(dists_vx_sub) & (nn_idx_sub < len(pts_f))
        if np.any(hit):
            lz = (zz.ravel()[hit] - z0).astype(np.int64)
            ly = (yy.ravel()[hit] - y0).astype(np.int64)
            lx = (xx.ravel()[hit] - x0).astype(np.int64)
            flat_idx = lz * (h * w) + ly * w + lx
            h_idx = nn_idx_sub[hit]
            h_dists_um = (dists_vx_sub[hit] * float(pitch_um)).astype(np.float32)
            h_delta = q_sub[hit] - pts_f[h_idx]
            h_nrm = nrm_f[h_idx]
            h_abs_d_um = np.abs(np.sum(h_delta * h_nrm, axis=1) * float(pitch_um)).astype(np.float32)
            h_tang_sq = np.maximum(h_dists_um**2 - h_abs_d_um**2, 0.0)
            dists_um[flat_idx] = h_dists_um
            abs_d_um[flat_idx] = h_abs_d_um
            in_proj[flat_idx] = h_tang_sq <= (0.85 * float(pitch_um)) ** 2
            nn_ink[flat_idx] = ink_f[h_idx]
            nn_sup[flat_idx] = sup_f[h_idx]
            n_nn[flat_idx] = h_nrm

    # Bound tangential distance so voxels floating past mesh borders/holes don't get recto=1.0
    in_recto_band = in_proj & (dists_um <= recto_trunc_um)
    in_recto_core = in_proj & (dists_um <= 18.0)
    in_ink_band = in_proj & (dists_um <= ink_trunc_um) & (nn_sup > 0.5)

    recto = np.where(in_recto_core, 1.0, 0.0).astype(np.float32)
    if air_only_recto_void and ct_zyx is not None:
        ct_flat = np.asarray(ct_zyx, dtype=np.float32).ravel()
        if ct_flat.size != d * h * w:
            raise ValueError(f"ct_zyx shape {ct_zyx.shape} does not match crop_size={crop_size}")
        air_p25 = float(np.clip(np.percentile(ct_flat, 25.0), 20.0, 85.0))
        flank_p45 = float(np.clip(np.percentile(ct_flat, 45.0), 30.0, 105.0))
        in_air_void = (ct_flat < air_p25) & (dists_um > 18.0)
        in_flank_void = in_proj & (dists_um > 18.0) & (dists_um <= 45.0) & (ct_flat < flank_p45)
        recto_mask = (in_recto_core | in_air_void | in_flank_void).astype(np.float32)
    else:
        recto_mask = (in_recto_core | (dists_um >= void_margin_um)).astype(np.float32)

    ink_val = np.where(in_ink_band, nn_ink, 0.0).astype(np.float32)
    safe_d = np.where(in_ink_band, abs_d_um, 0.0)
    ink_mask = np.where(
        in_ink_band, np.exp(-0.5 * (safe_d / max(1.0, ink_sigma_um + 2.0)) ** 2), 0.0
    ).astype(np.float32)

    n_grid = np.moveaxis(n_nn.reshape(d, h, w, 3), -1, 0).astype(np.float32)
    n_band = in_recto_band.reshape(d, h, w).astype(np.float32)

    return {
        "ink": ink_val.reshape(d, h, w),
        "ink_mask": ink_mask.reshape(d, h, w),
        "recto": recto.reshape(d, h, w),
        "recto_mask": recto_mask.reshape(d, h, w),
        "normal_xyz": n_grid,
        "normal_signed_mask": n_band if normal_oriented else _zeros_f(),
        "normal_unsigned_mask": _zeros_f() if normal_oriented else n_band,
        "ir": _zeros_f(),
        "ir_mask": _zeros_f(),
        "adj_blank_mask": _zeros_f(),
        "q_teacher": _zeros_f(),
        "teacher_weight": _zeros_f(),
        "teacher_mask": _zeros_f(),
    }


def sample_3d_predictions_on_mesh_slab(
    pred_zyx: np.ndarray,
    crop_origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    rows_px: np.ndarray,
    cols_px: np.ndarray,
    *,
    pitch_um: float = 9.362,
    slab_offsets_um: tuple[float, ...] = (-16.0, -8.0, 0.0, 8.0, 16.0),
    normal_shift_um: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample immutable 3D probability volume trilinearly at S(u) + (d + normal_shift)*n(u)."""
    z0, y0, x0 = (float(v) for v in crop_origin_zyx)
    d_vol, h_vol, w_vol = pred_zyx.shape
    pts_xyz, nrm_xyz, valid_uv = _interp_mesh_and_normals(mesh, rows_px, cols_px)

    best = np.full(pts_xyz.shape[:-1], -np.inf, dtype=np.float32)
    any_in = np.zeros(pts_xyz.shape[:-1], dtype=bool)
    vol_f = np.asarray(pred_zyx, dtype=np.float32)

    for off_um in slab_offsets_um:
        off_vx = (float(off_um) + float(normal_shift_um)) / float(pitch_um)
        p = pts_xyz + off_vx * nrm_xyz
        lx = p[..., 0] - x0
        ly = p[..., 1] - y0
        lz = p[..., 2] - z0
        in_box = (
            valid_uv
            & (lz >= 0.0)
            & (lz <= d_vol - 1.0)
            & (ly >= 0.0)
            & (ly <= h_vol - 1.0)
            & (lx >= 0.0)
            & (lx <= w_vol - 1.0)
        )
        if not np.any(in_box):
            continue
        coords = np.stack([lz[in_box], ly[in_box], lx[in_box]], axis=0)
        vals = ndimage.map_coordinates(vol_f, coords, order=1, mode="nearest")
        best[in_box] = np.maximum(best[in_box], vals.astype(np.float32))
        any_in |= in_box

    best = np.where(any_in, best, 0.0).astype(np.float32)
    return best, any_in


def evaluate_3d_volume_on_mesh_crop(
    pred_zyx: np.ndarray,
    crop_origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    *,
    pitch_um: float = 9.362,
    slab_offsets_um: tuple[float, ...] = (-16.0, -8.0, 0.0, 8.0, 16.0),
    normal_shift_um: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample a 3D prediction cube onto the 2D UV surface mesh slab per DESIGN_3D_INK_V1.md §6.

    Restricts evaluation to supervised 2D UV label pixels `(sup_2d > 0)` whose mesh points fall
    inside the 3D crop bounding box. Returns `(scores_1d, labels_1d, effective_label_pixel_um)`.
    """
    z0, y0, x0 = (int(v) for v in crop_origin_zyx)
    d, h, w = pred_zyx.shape
    halo_vx = max(4.0, (max(abs(v) for v in slab_offsets_um) + abs(normal_shift_um) + 16.0) / float(pitch_um))

    mx, my, mz = mesh.xyz[0], mesh.xyz[1], mesh.xyz[2]
    near = (
        mesh.valid
        & (mx >= x0 - halo_vx)
        & (mx <= x0 + w + halo_vx)
        & (my >= y0 - halo_vx)
        & (my <= y0 + h + halo_vx)
        & (mz >= z0 - halo_vx)
        & (mz <= z0 + d + halo_vx)
    )
    rs, cs_idx = np.nonzero(near)
    lh, lw = ink_2d.shape
    pix_h, pix_w = mesh.pixel_shape
    eff_pixel_um = float(pitch_um) * math.sqrt((pix_h / max(1.0, float(lh))) * (pix_w / max(1.0, float(lw))))
    if rs.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.uint8), eff_pixel_um

    stride = float(mesh.stride)
    scale_r = lh / max(1.0, float(pix_h))
    scale_c = lw / max(1.0, float(pix_w))

    gr_min = max(0, int(rs.min()) - 1)
    gr_max = min(mesh.grid_shape[0] - 1, int(rs.max()) + 1)
    gc_min = max(0, int(cs_idx.min()) - 1)
    gc_max = min(mesh.grid_shape[1] - 1, int(cs_idx.max()) + 1)

    lr_lo = max(0, math.floor(gr_min * stride * scale_r))
    lr_hi = min(lh - 1, math.ceil(gr_max * stride * scale_r))
    lc_lo = max(0, math.floor(gc_min * stride * scale_c))
    lc_hi = min(lw - 1, math.ceil(gc_max * stride * scale_c))

    l_rows = np.arange(lr_lo, lr_hi + 1, dtype=np.int64)
    l_cols = np.arange(lc_lo, lc_hi + 1, dtype=np.int64)
    lr_g, lc_g = np.meshgrid(l_rows, l_cols, indexing="ij")

    # Map each 2D label pixel directly to render pixel coords on the mesh
    inv_sr = float(pix_h) / max(1.0, float(lh))
    inv_sc = float(pix_w) / max(1.0, float(lw))
    rr_px = lr_g.astype(np.float64) * inv_sr
    cc_px = lc_g.astype(np.float64) * inv_sc

    scores_2d, valid_2d = sample_3d_predictions_on_mesh_slab(
        pred_zyx,
        crop_origin_zyx,
        mesh,
        rr_px,
        cc_px,
        pitch_um=pitch_um,
        slab_offsets_um=slab_offsets_um,
        normal_shift_um=normal_shift_um,
    )
    sup_sub = sup_2d[lr_lo : lr_hi + 1, lc_lo : lc_hi + 1] > 0
    ink_sub = ink_2d[lr_lo : lr_hi + 1, lc_lo : lc_hi + 1] > 0
    keep = valid_2d & sup_sub
    return scores_2d[keep].astype(np.float64), ink_sub[keep].astype(np.uint8), eff_pixel_um


def verify_uv_xyz_uv_roundtrip(*, crop_size: int = 32, pitch_um: float = 9.362) -> dict[str, Any]:
    """DESIGN_3D_INK_V1.md §4 round-trip geometry self-check: UV -> 3D raster -> UV slab."""
    gh, gw = 10, 10
    stride = 4.0
    gi, gj = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(gi, 16.0), gj * stride, gi * stride], axis=0)
    mesh = tifxyz.Tifxyz(
        xyz=xyz, valid=np.ones((gh, gw), dtype=bool), stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]}
    )

    pix_h, pix_w = mesh.pixel_shape
    ink_2d = np.zeros((pix_h, pix_w), dtype=np.uint8)
    sup_2d = np.ones((pix_h, pix_w), dtype=np.uint8)
    ink_2d[12:20, 12:20] = 255

    targs = rasterize_mesh_crop_targets(mesh, ink_2d, sup_2d, (0, 0, 0), crop_size=crop_size, pitch_um=pitch_um)
    rr, cc = np.meshgrid(np.arange(4, pix_h - 4), np.arange(4, pix_w - 4), indexing="ij")
    g0, val0 = sample_3d_predictions_on_mesh_slab(targs["ink"], (0, 0, 0), mesh, rr, cc, pitch_um=pitch_um)
    gt0 = ink_2d[4 : pix_h - 4, 4 : pix_w - 4] > 0

    g1, val1 = sample_3d_predictions_on_mesh_slab(
        targs["ink"], (0, 0, 0), mesh, rr, cc, pitch_um=pitch_um, normal_shift_um=120.0
    )
    sc = fw.score_3d_ink_predictions(
        g0[val0],
        gt0[val0],
        pixel_um=pitch_um,
        adjacent_blank_scores=g1[val0 & val1 & gt0],
        target_stroke_scores=g0[val0 & val1 & gt0],
    )
    return {
        "weighted_ap": sc["weighted_ap"],
        "bleed_ratio": (sc["bleed"] or {}).get("bleed_ratio_g1_over_g0"),
        "passed": sc["weighted_ap"] == 1.0 and ((sc["bleed"] or {}).get("bleed_ratio_g1_over_g0") == 0.0),
    }


def decode_zarr_v3_sharded_2d_buffer(
    buf: bytes,
    *,
    shard_shape: tuple[int, int],
    inner_shape: tuple[int, int],
    index_location: str = "end",
    inner_codec: str = "blosc",
    has_crc32c: bool = True,
) -> np.ndarray:
    """Decode one Zarr v3 `sharding_indexed` 2D uint8 shard buffer (Zarr 2 & 3 compatible)."""
    sh_h, sh_w = shard_shape
    in_h, in_w = inner_shape
    n_in_y = sh_h // in_h
    n_in_x = sh_w // in_w
    idx_bytes = n_in_y * n_in_x * 16
    crc_bytes = 4 if has_crc32c else 0

    if index_location == "end":
        idx_off = len(buf) - crc_bytes - idx_bytes
    elif index_location == "start":
        idx_off = 0
    else:
        raise ValueError(f"Unsupported Zarr v3 shard index_location: {index_location!r}")

    blosc_codec = None
    if inner_codec == "blosc":
        from numcodecs import Blosc

        blosc_codec = Blosc()

    out = np.zeros((sh_h, sh_w), dtype=np.uint8)
    for iy in range(n_in_y):
        for ix in range(n_in_x):
            pos = idx_off + (iy * n_in_x + ix) * 16
            off, nbytes = struct.unpack_from("<QQ", buf, pos)
            if off == 0xFFFFFFFFFFFFFFFF and nbytes == 0xFFFFFFFFFFFFFFFF:
                continue
            chunk_bytes = buf[off : off + nbytes]
            raw = blosc_codec.decode(chunk_bytes) if blosc_codec is not None else chunk_bytes
            tile = np.frombuffer(raw, dtype=np.uint8).reshape(in_h, in_w)
            y0, x0 = iy * in_h, ix * in_w
            out[y0 : y0 + in_h, x0 : x0 + in_w] = tile
    return out


def read_http_zarr_v3_2d(array_uri: str) -> np.ndarray:
    """Read a 2D uint8 Zarr v3 `sharding_indexed` label array over HTTPS with retry/backoff."""
    base_url = uri_to_https(array_uri)
    fetcher = ct_sampling._HttpS3ChunkFetcher(base_url, max_connections=16, max_retries=4)
    try:
        meta_raw = fetcher.fetch_relative("zarr.json", allow_404=False)
        assert meta_raw is not None
        meta = json.loads(meta_raw.decode("utf-8"))
        if meta.get("zarr_format") != 3 or meta.get("data_type") != "uint8":
            raise ValueError(f"Unsupported Zarr v3 label metadata at {array_uri}: {meta}")
        h, w = (int(v) for v in meta["shape"])
        sh_h, sh_w = (int(v) for v in meta["chunk_grid"]["configuration"]["chunk_shape"])

        codecs = meta.get("codecs", [])
        if not codecs or codecs[0].get("name") != "sharding_indexed":
            raise ValueError(f"Expected sharding_indexed codec at {array_uri}, got {codecs}")
        scfg = codecs[0]["configuration"]
        in_h, in_w = (int(v) for v in scfg["chunk_shape"])
        idx_loc = str(scfg.get("index_location", "end"))
        inner_names = [c.get("name") for c in scfg.get("codecs", [])]
        inner_codec = "blosc" if "blosc" in inner_names else "bytes"
        idx_names = [c.get("name") for c in scfg.get("index_codecs", [])]
        has_crc = "crc32c" in idx_names

        out = np.zeros((h, w), dtype=np.uint8)
        n_sh_y = math.ceil(h / sh_h)
        n_sh_x = math.ceil(w / sh_w)
        for sy in range(n_sh_y):
            for sx in range(n_sh_x):
                buf = fetcher.fetch_relative(f"c/{sy}/{sx}", allow_404=True)
                if buf is None:
                    continue
                shard = decode_zarr_v3_sharded_2d_buffer(
                    buf,
                    shard_shape=(sh_h, sh_w),
                    inner_shape=(in_h, in_w),
                    index_location=idx_loc,
                    inner_codec=inner_codec,
                    has_crc32c=has_crc,
                )
                y0, x0 = sy * sh_h, sx * sh_w
                y1, x1 = min(h, y0 + sh_h), min(w, x0 + sh_w)
                out[y0:y1, x0:x1] = shard[: y1 - y0, : x1 - x0]
        return out
    finally:
        fetcher.close()


def _open_http_ct_volume(volume_uri: str) -> tuple[ct_sampling.ChunkedVolume, ct_sampling._HttpS3ChunkFetcher]:
    """Open a raw uncompressed uint8 Zarr v2 CT volume over pooled HTTPS."""
    base_url = uri_to_https(volume_uri)
    fetcher = ct_sampling._HttpS3ChunkFetcher(base_url, max_connections=32, max_retries=4)
    zarray_raw = fetcher.fetch_relative(".zarray", allow_404=False)
    assert zarray_raw is not None
    spec = ct_sampling.parse_zarray(zarray_raw)
    vol = ct_sampling.ChunkedVolume(spec, fetcher, max_cached_chunks=128, workers=16)
    return vol, fetcher


def _download_http_tifxyz(tifxyz_uri: str, local_dir: Path) -> tifxyz.Tifxyz:
    """Download x.tif, y.tif, z.tif, meta.json over HTTPS into `local_dir` and load via `tifxyz`."""
    local_dir.mkdir(parents=True, exist_ok=True)
    fetcher = ct_sampling._HttpS3ChunkFetcher(uri_to_https(tifxyz_uri), max_connections=8, max_retries=4)
    try:
        for fn in ("x.tif", "y.tif", "z.tif", "meta.json"):
            dst = local_dir / fn
            if not dst.is_file():
                payload = fetcher.fetch_relative(fn, allow_404=False)
                assert payload is not None
                dst.write_bytes(payload)
    finally:
        fetcher.close()
    return tifxyz.read_tifxyz(local_dir)


def _read_ct_crop_clamped(
    vol: ct_sampling.ChunkedVolume, origin_zyx: tuple[int, int, int], crop_size: int
) -> np.ndarray:
    """Read `[z0:z0+C, y0:y0+C, x0:x0+C]` from `ChunkedVolume` with edge padding if touching bounds."""
    z0, y0, x0 = origin_zyx
    nz, ny, nx = vol.spec.shape
    za, zb = max(0, z0), min(nz, z0 + crop_size)
    ya, yb = max(0, y0), min(ny, y0 + crop_size)
    xa, xb = max(0, x0), min(nx, x0 + crop_size)
    sub = vol.read_box((za, ya, xa), (zb, yb, xb))
    pad = (
        (za - z0, (z0 + crop_size) - zb),
        (ya - y0, (y0 + crop_size) - yb),
        (xa - x0, (x0 + crop_size) - xb),
    )
    if any(a > 0 or b > 0 for a, b in pad):
        sub = np.pad(sub, pad, mode="edge")
    return sub


NORMAL_PROFILE_OFFSETS_UM: tuple[int, ...] = (-60, -40, -24, -12, 0, 12, 24, 40, 60)
NORMAL_SNAP_OFFSETS_UM: tuple[int, ...] = tuple(range(-48, 52, 4))


def audit_crop_normal_profile(
    ct_zyx: np.ndarray,
    crop_origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    *,
    pitch_um: float = 9.362,
    offsets_um: tuple[int, ...] = NORMAL_PROFILE_OFFSETS_UM,
    base_normal_offset_um: float = 0.0,
) -> dict[str, Any]:
    """Measure raw CT intensity profile along the local mesh normal inside a crop (strictly model-free / zero ink labels).

    Detects dead-air / grossly misaligned mesh crops (`air_gap_rejected=True` when `d=0` sits in
    dark air `<45` while a bright papyrus peak `>= d0 + 35` sits `>= 40 um` away).
    When `base_normal_offset_um` is set, probes offsets relative to the snapped surface `pts + (base/pitch)*nrm`.
    """
    z0, y0, x0 = (int(v) for v in crop_origin_zyx)
    d, h, w = ct_zyx.shape
    max_probe_um = max(abs(float(base_normal_offset_um) + float(o)) for o in offsets_um)
    margin_vx = max(2.0, max_probe_um / float(pitch_um))
    mx, my, mz = mesh.xyz[0], mesh.xyz[1], mesh.xyz[2]
    inside = (
        mesh.valid
        & (mx >= x0 + margin_vx)
        & (mx <= x0 + w - 1 - margin_vx)
        & (my >= y0 + margin_vx)
        & (my <= y0 + h - 1 - margin_vx)
        & (mz >= z0 + margin_vx)
        & (mz <= z0 + d - 1 - margin_vx)
    )
    rs, cs = np.nonzero(inside)
    if rs.size == 0:
        return {
            "n_probe_nodes": 0,
            "d0_ct_mean": None,
            "peak_offset_um": None,
            "peak_ct_mean": None,
            "sheet_contrast": None,
            "air_gap_rejected": False,
            "profile_um": {},
        }
    stride = float(mesh.stride)
    step = max(1, rs.size // 64)
    pts, nrm, ok = _interp_mesh_and_normals(mesh, rs[::step] * stride, cs[::step] * stride)
    pts, nrm = pts[ok], nrm[ok]
    if len(pts) == 0:
        return {
            "n_probe_nodes": 0,
            "d0_ct_mean": None,
            "peak_offset_um": None,
            "peak_ct_mean": None,
            "sheet_contrast": None,
            "air_gap_rejected": False,
            "profile_um": {},
        }
    if abs(float(base_normal_offset_um)) > 1e-6:
        pts = pts + (float(base_normal_offset_um) / float(pitch_um)) * nrm
    vol_f = np.asarray(ct_zyx, dtype=np.float32)
    prof: dict[int, float] = {}
    for off in offsets_um:
        q = pts + (float(off) / float(pitch_um)) * nrm
        vals = ndimage.map_coordinates(
            vol_f, [q[:, 2] - z0, q[:, 1] - y0, q[:, 0] - x0], order=1, mode="nearest"
        )
        prof[int(off)] = round(float(np.mean(vals)), 2)

    d0_v = prof.get(0, 0.0)
    peak_o = max(prof, key=lambda k: (prof[k], -abs(k)))
    peak_v = prof[peak_o]
    min_v = min(prof.values())
    air_rejected = bool(d0_v < 45.0 and (peak_v - d0_v) > 35.0 and abs(peak_o) >= 40)
    return {
        "n_probe_nodes": len(pts),
        "d0_ct_mean": d0_v,
        "peak_offset_um": int(peak_o),
        "peak_ct_mean": peak_v,
        "sheet_contrast": round(peak_v - min_v, 2),
        "air_gap_rejected": air_rejected,
        "profile_um": {str(k): v for k, v in prof.items()},
    }


def _boxes_overlap_3d(
    orig_a: tuple[int, int, int], size_a: int, orig_b: tuple[int, int, int], size_b: int
) -> bool:
    return all(
        (orig_a[k] < orig_b[k] + size_b) and (orig_b[k] < orig_a[k] + size_a)
        for k in range(3)
    )


def build_s3_crop_bank(
    cache_root: Path,
    *,
    segments: tuple[DonorSegmentSpec, ...] = PILOT_V1_SEGMENTS,
    crops_per_train_segment: int = 24,
    crops_per_eval_segment: int = 8,
    crop_size_train: int = 96,
    crop_size_eval: int = 128,
    seed: int = 20261201,
    firewall: fw.HoldoutFirewall | None = None,
    reject_air_gap_blocks: bool = True,
    snap_to_ct_peak: bool = False,
    max_snap_um: float = 35.0,
    air_only_recto_void: bool = False,
    max_attempts_per_kind: int | None = None,
    require_post_snap_aligned_frac: float = 0.90,
    save_compact_u8: bool = False,
) -> dict[str, Any]:
    """Stream and cache balanced firewall-verified real 3D CT + target crops/blocks over HTTPS/S3."""
    fwall = firewall or fw.HoldoutFirewall()
    validate_segment_registry(segments, fwall)
    cache_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    records: list[dict[str, Any]] = []
    train_boxes_by_vol: dict[tuple[str, str], list[tuple[tuple[int, int, int], int]]] = {}
    segment_normal_audits: dict[str, dict[str, Any]] = {}
    manifest_hasher = hashlib.sha256()

    # Always process train segments first so val_same_scroll can assert strict 3D box disjointness
    ordered_segments = sorted(segments, key=lambda s: 0 if s.split == "train" else 1)

    for seg in ordered_segments:
        seg_dir = cache_root / seg.split / seg.segment_id
        mesh = _download_http_tifxyz(seg.tifxyz_uri, seg_dir / "mesh")
        ink_2d_raw = read_http_zarr_v3_2d(f"{seg.labels_uri}/inklabels.zarr/{seg.label_level}")
        sup_2d_raw = read_http_zarr_v3_2d(f"{seg.labels_uri}/supervision.zarr/{seg.label_level}")
        if ink_2d_raw.shape != sup_2d_raw.shape:
            raise ValueError(f"{seg.segment_id}: inklabels shape {ink_2d_raw.shape} != supervision shape {sup_2d_raw.shape}")

        lh, lw = ink_2d_raw.shape
        pix_h, pix_w = mesh.pixel_shape
        scale_r = lh / max(1.0, float(pix_h))
        scale_c = lw / max(1.0, float(pix_w))
        dy_mesh, dx_mesh = int(seg.label_shift_yx[0]), int(seg.label_shift_yx[1])
        dy_lbl = round(dy_mesh * scale_r)
        dx_lbl = round(dx_mesh * scale_c)
        ink_2d = shift_mask_2d(ink_2d_raw, dy_lbl, dx_lbl)
        sup_2d_shifted = shift_mask_2d(sup_2d_raw, dy_lbl, dx_lbl)

        r_lo = max(0, round(seg.row_frac[0] * lh))
        r_hi = min(lh, round(seg.row_frac[1] * lh))
        sup_2d = np.zeros_like(sup_2d_shifted)
        sup_2d[r_lo:r_hi, :] = sup_2d_shifted[r_lo:r_hi, :]

        eval_surface_refs: dict[str, str] = {}
        if seg.split in ("eval", "val_same_scroll"):
            ink_npy = seg_dir / "ink_2d.npy"
            sup_npy = seg_dir / "sup_2d.npy"
            np.save(ink_npy, ink_2d, allow_pickle=False)
            np.save(sup_npy, sup_2d, allow_pickle=False)
            eval_surface_refs = {
                "mesh_dir": str((seg_dir / "mesh").relative_to(cache_root).as_posix()),
                "ink_2d_path": str(ink_npy.relative_to(cache_root).as_posix()),
                "sup_2d_path": str(sup_npy.relative_to(cache_root).as_posix()),
            }

        inv_sr = pix_h / max(1.0, float(lh))
        inv_sc = pix_w / max(1.0, float(lw))

        pos_rc = np.argwhere((ink_2d > 0) & (sup_2d > 0))
        blk_rc = np.argwhere((ink_2d == 0) & (sup_2d > 0))
        n_want = crops_per_train_segment if seg.split == "train" else crops_per_eval_segment
        csize = crop_size_train if seg.split == "train" else crop_size_eval
        fwall.assert_inference_crop_legal(csize, seg.pitch_um)

        n_pos_target = min(len(pos_rc), (n_want + 1) // 2)
        n_blk_target = min(len(blk_rc), n_want - n_pos_target)

        ct_vol, ct_fetcher = _open_http_ct_volume(seg.volume_uri)
        seg_d0_vals: list[float] = []
        seg_pre_offsets: list[int] = []
        seg_post_offsets: list[int] = []
        seg_rejected_air = 0
        seg_rejected_drift = 0
        seg_rejected_overlap = 0
        probe_offsets = NORMAL_SNAP_OFFSETS_UM if snap_to_ct_peak else NORMAL_PROFILE_OFFSETS_UM
        try:
            nz, ny, nx = ct_vol.spec.shape
            c_idx = 0
            for kind, pool, target_cnt in (("ink", pos_rc, n_pos_target), ("blank", blk_rc, n_blk_target)):
                if target_cnt <= 0 or len(pool) == 0:
                    continue
                order = rng.permutation(len(pool))
                attempt_cap = (
                    int(max_attempts_per_kind)
                    if max_attempts_per_kind is not None
                    else max(64, int(target_cnt) * 12)
                )
                collected = 0
                attempts = 0
                for idx in order:
                    if collected >= target_cnt or attempts >= attempt_cap:
                        break
                    attempts += 1
                    lr, lc = int(pool[idx, 0]), int(pool[idx, 1])
                    pr = np.array([lr * inv_sr], dtype=np.float64)
                    pc = np.array([lc * inv_sc], dtype=np.float64)
                    pts, _, ok = _interp_mesh_and_normals(mesh, pr, pc)
                    if not bool(ok[0]):
                        continue
                    cx, cy, cz = (float(pts[0, 0]), float(pts[0, 1]), float(pts[0, 2]))
                    z0 = max(0, min(nz - csize, round(cz - csize / 2.0)))
                    y0 = max(0, min(ny - csize, round(cy - csize / 2.0)))
                    x0 = max(0, min(nx - csize, round(cx - csize / 2.0)))

                    if seg.split == "train":
                        fwall.assert_training_box_allowed(
                            seg.scroll,
                            z0,
                            z0 + csize,
                            volume_id=seg.volume_id,
                            allow_gp_lower=False,
                            eval_parents=PILOT_EVAL_PARENTS,
                        )
                    elif seg.split == "val_same_scroll":
                        existing = train_boxes_by_vol.get((seg.scroll, seg.volume_id), [])
                        if any(_boxes_overlap_3d((z0, y0, x0), csize, bo, bs) for bo, bs in existing):
                            seg_rejected_overlap += 1
                            continue

                    ct_u8 = _read_ct_crop_clamped(ct_vol, (z0, y0, x0), csize)
                    norm_audit = audit_crop_normal_profile(
                        ct_u8, (z0, y0, x0), mesh, pitch_um=seg.pitch_um, offsets_um=probe_offsets
                    )
                    if reject_air_gap_blocks and norm_audit["air_gap_rejected"]:
                        seg_rejected_air += 1
                        continue

                    snap_um = 0.0
                    post_audit = norm_audit
                    if snap_to_ct_peak:
                        raw_peak = norm_audit["peak_offset_um"]
                        if raw_peak is None or abs(float(raw_peak)) > float(max_snap_um):
                            seg_rejected_drift += 1
                            continue
                        snap_um = float(raw_peak)
                        post_audit = audit_crop_normal_profile(
                            ct_u8,
                            (z0, y0, x0),
                            mesh,
                            pitch_um=seg.pitch_um,
                            offsets_um=(-24, -12, 0, 12, 24),
                            base_normal_offset_um=snap_um,
                        )

                    targets = rasterize_mesh_crop_targets(
                        mesh,
                        ink_2d,
                        sup_2d,
                        (z0, y0, x0),
                        crop_size=csize,
                        pitch_um=seg.pitch_um,
                        normal_offset_um=snap_um,
                        ct_zyx=ct_u8,
                        air_only_recto_void=air_only_recto_void,
                    )
                    if int((targets["ink_mask"] > 0.05).sum()) == 0:
                        continue

                    if norm_audit["d0_ct_mean"] is not None:
                        seg_d0_vals.append(float(post_audit["d0_ct_mean"] or norm_audit["d0_ct_mean"]))
                        seg_pre_offsets.append(int(norm_audit["peak_offset_um"]))
                        if post_audit["peak_offset_um"] is not None:
                            seg_post_offsets.append(int(post_audit["peak_offset_um"]))

                    out_npz = seg_dir / f"crop_{c_idx:03d}_{kind}.npz"
                    out_npz.parent.mkdir(parents=True, exist_ok=True)
                    if save_compact_u8:
                        from vesuvius_lab import ink3d_arm_s_data as _arm_s

                        c_meta = _arm_s.save_compact_crop_shard(
                            {"ct": ct_u8, **targets}, out_npz, handedness_det=None
                        )
                        digest = str(c_meta["sha256"])
                    else:
                        np.savez_compressed(out_npz, ct=ct_u8, **targets)
                        digest = fw.sha256_file(out_npz)
                    manifest_hasher.update(digest.encode("ascii"))
                    rec_entry: dict[str, Any] = {
                        "split": seg.split,
                        "scroll": seg.scroll,
                        "segment_id": seg.segment_id,
                        "volume_id": seg.volume_id,
                        "pitch_um": seg.pitch_um,
                        "row_frac": list(seg.row_frac),
                        "label_shift_yx": [dy_mesh, dx_mesh],
                        "label_shift_yx_applied_lbl": [dy_lbl, dx_lbl],
                        "kind": kind,
                        "crop_origin_zyx": [z0, y0, x0],
                        "crop_size": csize,
                        "ink_voxels_pos": int(((targets["ink"] > 0.5) & (targets["ink_mask"] > 0.05)).sum()),
                        "ink_mask_voxels": int((targets["ink_mask"] > 0.05).sum()),
                        "d0_ct_mean": post_audit["d0_ct_mean"],
                        "pre_snap_peak_offset_um": norm_audit["peak_offset_um"],
                        "normal_snap_um": snap_um,
                        "peak_offset_um": post_audit["peak_offset_um"],
                        "air_only_recto_void": bool(air_only_recto_void),
                        "path": str(out_npz.relative_to(cache_root).as_posix()),
                        "sha256": digest,
                    }
                    if eval_surface_refs:
                        rec_entry.update(eval_surface_refs)
                    records.append(rec_entry)
                    if seg.split == "train":
                        train_boxes_by_vol.setdefault((seg.scroll, seg.volume_id), []).append(((z0, y0, x0), csize))
                    c_idx += 1
                    collected += 1
        finally:
            ct_fetcher.close()

        print(f"[build_s3_crop_bank] {seg.split}:{seg.segment_id} -> {c_idx}/{n_want} crops", flush=True)

        segment_normal_audits[f"{seg.split}:{seg.segment_id}"] = {
            "collected_crops": c_idx,
            "label_shift_yx": [dy_mesh, dx_mesh],
            "rejected_air_gap": seg_rejected_air,
            "rejected_unrecoverable_drift": seg_rejected_drift,
            "rejected_3d_overlap": seg_rejected_overlap,
            "mean_d0_ct": round(float(np.mean(seg_d0_vals)), 2) if seg_d0_vals else None,
            "median_pre_snap_offset_um": float(np.median(seg_pre_offsets)) if seg_pre_offsets else None,
            "median_peak_offset_um": float(np.median(seg_post_offsets)) if seg_post_offsets else None,
            "post_snap_aligned_le_12um_frac": (
                round(float(np.mean([abs(o) <= 12 for o in seg_post_offsets])), 4) if seg_post_offsets else None
            ),
        }

    # Final independent assertion: zero 3D box overlaps between train and val_same_scroll
    overlap_cnt = 0
    for r in records:
        if r["split"] == "val_same_scroll":
            bo = tuple(int(v) for v in r["crop_origin_zyx"])
            bs = int(r["crop_size"])
            for to, ts in train_boxes_by_vol.get((r["scroll"], r["volume_id"]), []):
                if _boxes_overlap_3d(bo, bs, to, ts):
                    overlap_cnt += 1
    if overlap_cnt > 0:
        raise fw.HoldoutViolationError(f"Same-scroll train/val 3D box overlap detected: {overlap_cnt}")

    all_post = [int(r["peak_offset_um"]) for r in records if r.get("peak_offset_um") is not None]
    post_aligned_frac = round(float(np.mean([abs(o) <= 12 for o in all_post])), 4) if all_post else 0.0
    if snap_to_ct_peak and all_post and post_aligned_frac < float(require_post_snap_aligned_frac):
        raise RuntimeError(
            f"Post-snap alignment gate failed: {post_aligned_frac:.4f} < {require_post_snap_aligned_frac:.2f} "
            f"(only {sum(abs(o) <= 12 for o in all_post)}/{len(all_post)} blocks within +-12 um)"
        )

    manifest = {
        "schema": "vesuvius_ink3d_v2_crop_bank/v1" if snap_to_ct_peak or air_only_recto_void else "vesuvius_ink3d_v1_crop_bank/v2",
        "holdout_manifest_sha256": fwall.manifest_sha256,
        "seed": seed,
        "dataset_sha256": manifest_hasher.hexdigest(),
        "snap_to_ct_peak": bool(snap_to_ct_peak),
        "max_snap_um": float(max_snap_um),
        "air_only_recto_void": bool(air_only_recto_void),
        "post_snap_aligned_le_12um_frac": post_aligned_frac,
        "total_crops": len(records),
        "train_crops": sum(1 for r in records if r["split"] == "train"),
        "val_same_scroll_crops": sum(1 for r in records if r["split"] == "val_same_scroll"),
        "eval_crops": sum(1 for r in records if r["split"] == "eval"),
        "same_scroll_3d_box_overlap_count": overlap_cnt,
        "segment_normal_audits": segment_normal_audits,
        "records": records,
    }
    (cache_root / "crop_bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
