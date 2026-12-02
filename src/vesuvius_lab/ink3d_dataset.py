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
    split: str  # "train" or "eval"
    volume_id: str
    pitch_um: float
    volume_uri: str
    tifxyz_uri: str
    labels_uri: str
    label_level: str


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
    for seg in segments:
        fwall.assert_not_sealed(seg.scroll, context=f"registry:{seg.segment_id}")
        uri_to_https(seg.volume_uri)
        uri_to_https(seg.tifxyz_uri)
        uri_to_https(seg.labels_uri)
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
        elif seg.split == "eval":
            eval_parents.add(seg.scroll)
        else:
            raise ValueError(f"Unknown split {seg.split!r} on {seg.segment_id}")

    overlap = train_parents & eval_parents
    if overlap:
        raise fw.HoldoutViolationError(f"Train/eval parent overlap detected: {sorted(overlap)}")
    return {
        "valid": True,
        "train_segments": sum(1 for s in segments if s.split == "train"),
        "eval_segments": sum(1 for s in segments if s.split == "eval"),
        "train_parents": sorted(train_parents),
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
) -> dict[str, np.ndarray]:
    """Rasterize 2D UV surface mesh + ink/supervision labels into an axis-aligned 3D CT crop."""
    z0, y0, x0 = (int(v) for v in crop_origin_zyx)
    d = h = w = int(crop_size)
    halo_vx = max(4.0, (void_margin_um + 10.0) / float(pitch_um))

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
    rs, cs_idx = np.nonzero(near)
    if rs.size == 0:
        return _empty_targets()

    stride = float(mesh.stride)
    lh, lw = ink_2d.shape
    pix_h, pix_w = mesh.pixel_shape
    scale_r = lh / max(1.0, float(pix_h))
    scale_c = lw / max(1.0, float(pix_w))

    gr_min = max(0, int(rs.min()) - 1)
    gr_max = min(mesh.grid_shape[0] - 1, int(rs.max()) + 1)
    gc_min = max(0, int(cs_idx.min()) - 1)
    gc_max = min(mesh.grid_shape[1] - 1, int(cs_idx.max()) + 1)

    r_px_lo = max(0, math.floor(gr_min * stride))
    r_px_hi = min(pix_h - 1, math.ceil(gr_max * stride))
    c_px_lo = max(0, math.floor(gc_min * stride))
    c_px_hi = min(pix_w - 1, math.ceil(gc_max * stride))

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
    if not np.any(in_halo):
        return _empty_targets()

    pts_f = pts_xyz[in_halo]
    nrm_f = nrm_xyz[in_halo]
    lr_idx = np.clip(np.round(rr_g[in_halo] * scale_r).astype(np.int64), 0, lh - 1)
    lc_idx = np.clip(np.round(cc_g[in_halo] * scale_c).astype(np.int64), 0, lw - 1)
    ink_f = (ink_2d[lr_idx, lc_idx] > 0).astype(np.float32)
    sup_f = (sup_2d[lr_idx, lc_idx] > 0).astype(np.float32)

    tree = cKDTree(pts_f)
    zz, yy, xx = np.meshgrid(
        np.arange(z0, z0 + d, dtype=np.float32),
        np.arange(y0, y0 + h, dtype=np.float32),
        np.arange(x0, x0 + w, dtype=np.float32),
        indexing="ij",
    )
    q_xyz = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    dists_vx, nn_idx = tree.query(q_xyz, k=1, workers=-1)
    dists_um = dists_vx * float(pitch_um)

    delta_xyz = q_xyz - pts_f[nn_idx]
    n_nn = nrm_f[nn_idx]
    d_norm_um = np.sum(delta_xyz * n_nn, axis=1) * float(pitch_um)
    abs_d_um = np.abs(d_norm_um)

    # Bound tangential distance so voxels floating past mesh borders/holes don't get recto=1.0
    tang_sq = np.maximum(dists_um**2 - abs_d_um**2, 0.0)
    in_proj = tang_sq <= (0.85 * float(pitch_um)) ** 2
    in_recto_band = in_proj & (dists_um <= recto_trunc_um)
    in_ink_band = in_proj & (dists_um <= ink_trunc_um) & (sup_f[nn_idx] > 0.5)

    recto = np.where(in_recto_band, np.exp(-0.5 * (abs_d_um / recto_sigma_um) ** 2), 0.0).astype(np.float32)
    recto_mask = (in_recto_band | (dists_um >= void_margin_um)).astype(np.float32)

    ink_val = np.where(in_ink_band, ink_f[nn_idx] * np.exp(-0.5 * (abs_d_um / ink_sigma_um) ** 2), 0.0).astype(np.float32)
    ink_mask = in_ink_band.astype(np.float32)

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
) -> dict[str, Any]:
    """Stream and cache balanced firewall-verified real 3D CT + target crops over public HTTPS/S3."""
    fwall = firewall or fw.HoldoutFirewall()
    validate_segment_registry(segments, fwall)
    cache_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    records: list[dict[str, Any]] = []
    manifest_hasher = hashlib.sha256()

    for seg in segments:
        seg_dir = cache_root / seg.split / seg.segment_id
        mesh = _download_http_tifxyz(seg.tifxyz_uri, seg_dir / "mesh")
        ink_2d = read_http_zarr_v3_2d(f"{seg.labels_uri}/inklabels.zarr/{seg.label_level}")
        sup_2d = read_http_zarr_v3_2d(f"{seg.labels_uri}/supervision.zarr/{seg.label_level}")
        if ink_2d.shape != sup_2d.shape:
            raise ValueError(f"{seg.segment_id}: inklabels shape {ink_2d.shape} != supervision shape {sup_2d.shape}")

        eval_surface_refs: dict[str, str] = {}
        if seg.split == "eval":
            ink_npy = seg_dir / "ink_2d.npy"
            sup_npy = seg_dir / "sup_2d.npy"
            np.save(ink_npy, ink_2d, allow_pickle=False)
            np.save(sup_npy, sup_2d, allow_pickle=False)
            eval_surface_refs = {
                "mesh_dir": str((seg_dir / "mesh").relative_to(cache_root).as_posix()),
                "ink_2d_path": str(ink_npy.relative_to(cache_root).as_posix()),
                "sup_2d_path": str(sup_npy.relative_to(cache_root).as_posix()),
            }

        lh, lw = ink_2d.shape
        pix_h, pix_w = mesh.pixel_shape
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
        try:
            nz, ny, nx = ct_vol.spec.shape
            c_idx = 0
            for kind, pool, target_cnt in (("ink", pos_rc, n_pos_target), ("blank", blk_rc, n_blk_target)):
                if target_cnt <= 0 or len(pool) == 0:
                    continue
                order = rng.permutation(len(pool))
                collected = 0
                for idx in order:
                    if collected >= target_cnt:
                        break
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

                    ct_u8 = _read_ct_crop_clamped(ct_vol, (z0, y0, x0), csize)
                    targets = rasterize_mesh_crop_targets(
                        mesh,
                        ink_2d,
                        sup_2d,
                        (z0, y0, x0),
                        crop_size=csize,
                        pitch_um=seg.pitch_um,
                    )
                    if int((targets["ink_mask"] > 0.5).sum()) == 0:
                        continue

                    out_npz = seg_dir / f"crop_{c_idx:03d}_{kind}.npz"
                    out_npz.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(out_npz, ct=ct_u8, **targets)
                    digest = fw.sha256_file(out_npz)
                    manifest_hasher.update(digest.encode("ascii"))
                    rec_entry: dict[str, Any] = {
                        "split": seg.split,
                        "scroll": seg.scroll,
                        "segment_id": seg.segment_id,
                        "volume_id": seg.volume_id,
                        "pitch_um": seg.pitch_um,
                        "kind": kind,
                        "crop_origin_zyx": [z0, y0, x0],
                        "crop_size": csize,
                        "ink_voxels_pos": int((targets["ink"] > 0.35).sum()),
                        "ink_mask_voxels": int((targets["ink_mask"] > 0.5).sum()),
                        "path": str(out_npz.relative_to(cache_root).as_posix()),
                        "sha256": digest,
                    }
                    if eval_surface_refs:
                        rec_entry.update(eval_surface_refs)
                    records.append(rec_entry)
                    c_idx += 1
                    collected += 1
        finally:
            ct_fetcher.close()

    manifest = {
        "schema": "vesuvius_ink3d_v1_crop_bank/v1",
        "holdout_manifest_sha256": fwall.manifest_sha256,
        "seed": seed,
        "dataset_sha256": manifest_hasher.hexdigest(),
        "total_crops": len(records),
        "train_crops": sum(1 for r in records if r["split"] == "train"),
        "eval_crops": sum(1 for r in records if r["split"] == "eval"),
        "records": records,
    }
    (cache_root / "crop_bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
