"""KA-3D Arm S CPU-offloaded data engineering: compact uint8/int8 shards, Frag1 MTF/NPS+IR, blank scroll class, & Arm T teacher targets.

Implements the #159 data upgrades with zero eager torch imports (runs cleanly on cheap CPU-hm VMs):
1. Compact uint8/int8 `.npz` shard format (`save_compact_crop_shard`, `load_compact_crop_shard`,
   `LazyShardCropBank`): cuts per-block memory from ~432 MiB float32 to ~56 MiB on-demand (~8x RAM,
   ~25-40x disk savings) so top-tier GPUs spend >=85% of billed wall time strictly in training.
2. Real `Frag1` (`PHercParis2Fr47`, 54 keV CT `20230205142449`, 3.24 um) continuous optical IR +
   physical MTF/NPS degradation (`ink3d_pilot.degrade_hires_to_native_survey` called explicitly!)
   via HTTP Range streaming on `result.ppm` (zero 2.49 GB full download!).
3. Real window-scale blank papyrus class (`PHerc0257` Cluster A `ca03`/`ca04`/`hero01` 99.6% blank
   sheets) strictly below `z_holdout_min = 12,581` via `HoldoutFirewall(..., allow_gp_lower=True)`.
4. `Arm T` soft 3D pseudo-label distillation attachment strictly below GP-13 `z_holdout_min`
   (supports `allow_pherc1447_lower=True` for PHerc1447 lower 2/3 `< 16,198`; PHerc0841 stays 100% sealed).
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from . import ink3d_dataset as ds
from . import ink3d_firewall as fw
from . import ink3d_pilot as pilot
from . import surface_growth as sg
from . import tifxyz

# ---------------------------------------------------------------------------
# Verified live HTTP 200 URLs for Frag1 (PHercParis2Fr47, 54 keV, 3.24 um)
# ---------------------------------------------------------------------------
FRAG1_BASE_URL = "https://dl.ash2txt.org/fragments/Frag1/PHercParis2Fr47.volpkg"
FRAG1_SPEC: dict[str, Any] = {
    "scroll": "PHercParis2Fr47",
    "volume_id": "20230205142449",
    "src_pitch_um": 3.24,
    "dst_pitch_um": 9.362,
    "zarr_url": f"{FRAG1_BASE_URL}/volumes_zarr/54keV_3.24um_.zarr/0",
    "meta_url": f"{FRAG1_BASE_URL}/volumes/20230205142449/meta.json",
    "ir_url": f"{FRAG1_BASE_URL}/working/54keV_exposed_surface/ir.png",
    "mask_url": f"{FRAG1_BASE_URL}/working/54keV_exposed_surface/mask.png",
    "inklabels_url": f"{FRAG1_BASE_URL}/working/54keV_exposed_surface/inklabels.png",
    "ppm_url": f"{FRAG1_BASE_URL}/working/54keV_exposed_surface/result.ppm",
}

PH0257_CLUSTER_A_SPEC: dict[str, Any] = {
    "scroll": "PHerc0257",
    "volume_id": "20250821151750",
    "pitch_um": 9.362,
    "z_holdout_min": 12581,
    "ct_http_base": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0",
}

_U8_UNIT_KEYS: tuple[str, ...] = (
    "ink",
    "ink_mask",
    "recto",
    "recto_mask",
    "normal_signed_mask",
    "normal_unsigned_mask",
    "ir",
    "ir_mask",
    "adj_blank_mask",
    "q_teacher",
    "teacher_mask",
    "teacher_weight",
)


def canonicalize_mesh_labels_det1(
    mesh: tifxyz.Tifxyz,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    *,
    recto_normal_sign: int = 1,
) -> tuple[tifxyz.Tifxyz, np.ndarray, np.ndarray, dict[str, Any]]:
    """Canonicalize a VC3D `tifxyz` mesh + 2D label rasters to right-handed `det=+1` recto orientation.

    When `recto_normal_sign == -1` (meaning raw `t_row x t_col` points into verso rather than out of
    recto), flips the column axis on `mesh.xyz`, `mesh.valid`, `ink_2d`, and `sup_2d`. Every physical
    3D point `(x, y, z)` preserves its exact `ink`/`sup` label while the new `(t_row x t_col)` points
    strictly out of the recto ink face (`handedness_det == +1.0`).
    """
    sign = int(recto_normal_sign)
    if sign not in (-1, 1):
        raise ValueError(f"recto_normal_sign must be -1 or +1, got {recto_normal_sign!r}")

    t_row_0, t_col_0, valid_0 = tifxyz.node_tangents(mesh.xyz, mesh.valid)
    raw_n_0 = np.cross(t_row_0, t_col_0, axis=0)
    raw_norm_0 = np.linalg.norm(raw_n_0, axis=0)
    good_0 = valid_0 & np.isfinite(raw_norm_0) & (raw_norm_0 > 1e-12)
    if not bool(np.any(good_0)):
        raise ValueError("Cannot canonicalize mesh with zero valid non-degenerate tangent nodes")
    n_recto_target = (float(sign) * raw_n_0) / np.maximum(raw_norm_0[None, ...], 1e-12)

    flipped = sign == -1
    if flipped:
        new_mesh = tifxyz.Tifxyz(
            xyz=np.ascontiguousarray(mesh.xyz[:, :, ::-1]),
            valid=np.ascontiguousarray(mesh.valid[:, ::-1]),
            stride=float(mesh.stride),
            meta={**dict(mesh.meta or {}), "canonicalized_det1": True, "flipped_cols": True},
        )
        new_ink = np.ascontiguousarray(ink_2d[:, ::-1])
        new_sup = np.ascontiguousarray(sup_2d[:, ::-1])
        n_target_aligned = n_recto_target[:, :, ::-1]
        good_aligned = good_0[:, ::-1]
    else:
        new_mesh = tifxyz.Tifxyz(
            xyz=np.ascontiguousarray(mesh.xyz),
            valid=np.ascontiguousarray(mesh.valid),
            stride=float(mesh.stride),
            meta={**dict(mesh.meta or {}), "canonicalized_det1": True, "flipped_cols": False},
        )
        new_ink = np.ascontiguousarray(ink_2d)
        new_sup = np.ascontiguousarray(sup_2d)
        n_target_aligned = n_recto_target
        good_aligned = good_0

    t_row_1, t_col_1, valid_1 = tifxyz.node_tangents(new_mesh.xyz, new_mesh.valid)
    raw_n_1 = np.cross(t_row_1, t_col_1, axis=0)
    raw_norm_1 = np.linalg.norm(raw_n_1, axis=0)
    good_1 = good_aligned & valid_1 & np.isfinite(raw_norm_1) & (raw_norm_1 > 1e-12)
    n_hat_1 = raw_n_1[:, good_1] / raw_norm_1[good_1]
    dots = np.einsum("ij,ij->j", n_hat_1, n_target_aligned[:, good_1])
    det_med = float(np.median(dots))
    if det_med <= 0.99:
        raise RuntimeError(f"Post-canonicalization det=+1 verification failed: median dot={det_med:.6f}")

    return (
        new_mesh,
        new_ink,
        new_sup,
        {
            "handedness_det": 1.0,
            "verified_normal_dot": round(det_med, 6),
            "canonicalized_det1": True,
            "flipped_cols": flipped,
        },
    )


def augment_crop_det1(
    sample: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    k90_z: int | None = None,
    blank_surround_core: int | None = None,
) -> dict[str, np.ndarray]:
    """Apply proper `det=+1` SO(3) rotation around Z (no Z-flips, no reflections) + optional protected-core blanking."""
    k = int(k90_z) % 4 if k90_z is not None else int(rng.integers(0, 4))
    # Proper 90*k deg rotation in (Y, X) plane around +Z axis (matches np.rot90(..., k=k, axes=(1, 2)))
    # Under np.rot90(arr, k=1, axes=(1, 2)): out[y, x] = in[x, W-1-y] -> x_out = y_in, y_out = -x_in (det = +1)
    rot_xy = np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ][k],
        dtype=np.float32,
    )
    det_r = float(np.linalg.det(rot_xy))
    if abs(det_r - 1.0) > 1e-5:
        raise RuntimeError(f"Non-SO(3) augmentation matrix det={det_r}")

    out: dict[str, np.ndarray] = {}
    for key, val in sample.items():
        arr = np.asarray(val)
        if arr.ndim == 3:
            out[key] = np.ascontiguousarray(np.rot90(arr, k=k, axes=(1, 2))) if k else arr.copy()
        elif arr.ndim == 4 and arr.shape[0] == 3 and key == "normal_xyz":
            rot_spatial = np.rot90(arr, k=k, axes=(2, 3)) if k else arr.copy()
            # Rotate (nx, ny, nz) vector channels by exact det=+1 matrix
            out[key] = np.ascontiguousarray(np.einsum("ij,jdhw->idhw", rot_xy, rot_spatial.astype(np.float32)))
        else:
            out[key] = arr.copy()

    if blank_surround_core is not None and "ct" in out:
        ct = out["ct"]
        d, h, w = ct.shape
        c = min(int(blank_surround_core), d, h, w)
        z0, y0, x0 = (d - c) // 2, (h - c) // 2, (w - c) // 2
        keep = np.zeros((d, h, w), dtype=bool)
        keep[z0 : z0 + c, y0 : y0 + c, x0 : x0 + c] = True
        fill_val = float(np.percentile(ct, 15.0))
        ct_masked = np.where(keep, ct, fill_val).astype(np.float32)
        out["ct"] = ct_masked
    return out


# ---------------------------------------------------------------------------
# 1. Compact uint8/int8 Shard Storage & Streaming Lazy Dataset
# ---------------------------------------------------------------------------
def save_compact_crop_shard(
    sample: dict[str, np.ndarray],
    dst_path: Path,
    *,
    handedness_det: float | None = 1.0,
) -> dict[str, Any]:
    """Encode a 3D training/eval crop dict into compact uint8/int8 compressed `.npz` (~8x RAM, ~30x disk)."""
    if handedness_det is not None and abs(float(handedness_det) - 1.0) > 1e-4:
        raise ValueError(f"Compact shards must be canonicalized to det=+1.0, got handedness_det={handedness_det}")
    path = Path(dst_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "shard_format": np.array("compact_u8_v1"),
    }
    if handedness_det is not None:
        payload["handedness_det"] = np.float32(1.0)

    ct = np.asarray(sample["ct"], dtype=np.float32)
    payload["ct_u8"] = np.clip(np.rint(ct), 0.0, 255.0).astype(np.uint8)

    if "normal_xyz" in sample:
        nrm = np.asarray(sample["normal_xyz"], dtype=np.float32)
        payload["normal_xyz_i8"] = np.clip(np.rint(nrm * 127.0), -127.0, 127.0).astype(np.int8)

    for key in _U8_UNIT_KEYS:
        if key in sample:
            arr = np.asarray(sample[key], dtype=np.float32)
            payload[f"{key}_u8"] = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)

    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)
    raw_bytes = int(path.stat().st_size)
    return {
        "path": str(path),
        "bytes": raw_bytes,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "shape_zyx": [int(v) for v in ct.shape],
        "shard_format": "compact_u8_v1",
        "handedness_det": (1.0 if handedness_det is not None else None),
        "canonicalized_det1": bool(handedness_det is not None),
    }


def load_compact_crop_shard(src_path: Path) -> dict[str, np.ndarray]:
    """Decode either a `compact_u8_v1` shard or a legacy float32 `.npz` block back to standard float32 dict."""
    with np.load(src_path, allow_pickle=False) as z:
        files = set(z.files)
        if "shard_format" in files and str(z["shard_format"]) == "compact_u8_v1":
            out: dict[str, np.ndarray] = {"ct": z["ct_u8"].astype(np.float32)}
            shape_zyx = out["ct"].shape
            if "handedness_det" in files:
                det_val = float(z["handedness_det"])
                if abs(det_val - 1.0) > 1e-4:
                    raise ValueError(f"Shard {src_path} has non-canonical handedness_det={det_val}")
            if "normal_xyz_i8" in files:
                out["normal_xyz"] = (z["normal_xyz_i8"].astype(np.float32) / 127.0).astype(np.float32)
            else:
                out["normal_xyz"] = np.zeros((3, *shape_zyx), dtype=np.float32)
            for key in _U8_UNIT_KEYS:
                k_u8 = f"{key}_u8"
                if k_u8 in files:
                    out[key] = (z[k_u8].astype(np.float32) / 255.0).astype(np.float32)
                elif key in ("ink", "ink_mask", "recto", "recto_mask", "normal_signed_mask", "normal_unsigned_mask", "ir", "ir_mask", "adj_blank_mask", "q_teacher", "teacher_mask", "teacher_weight"):
                    out[key] = np.zeros(shape_zyx, dtype=np.float32)
            return out
        # Legacy float32 `.npz` fallback
        return {k: z[k].astype(np.float32) for k in z.files if z[k].ndim >= 3}


class LazyShardCropBank:
    """Memory-bounded streaming shard bank that loads compact uint8/int8 `.npz` shards on demand."""

    def __init__(self, shard_paths: Sequence[Path], records: Sequence[dict[str, Any]] | None = None) -> None:
        self.shard_paths = [Path(p) for p in shard_paths]
        self.records = list(records) if records is not None else [{} for _ in self.shard_paths]
        if len(self.shard_paths) != len(self.records):
            raise ValueError("shard_paths and records must have identical length")

    def __len__(self) -> int:
        return len(self.shard_paths)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return load_compact_crop_shard(self.shard_paths[int(idx)])

    def sample_crop(
        self,
        idx: int,
        crop_size: int,
        rng: np.random.Generator,
        *,
        prefer_ink: bool | None = None,
        pitch_um: float | None = None,
    ) -> dict[str, np.ndarray]:
        if int(crop_size) > fw.MAX_PRIZE_CROP_VOXELS:
            raise fw.HoldoutViolationError(
                f"LazyShardCropBank crop_size={crop_size} exceeds MAX_PRIZE_CROP_VOXELS={fw.MAX_PRIZE_CROP_VOXELS}"
            )
        if pitch_um is not None and float(crop_size) * float(pitch_um) > fw.MAX_PRIZE_CROP_UM + 1e-6:
            raise fw.HoldoutViolationError(
                f"LazyShardCropBank crop_size={crop_size} * {pitch_um} um > {fw.MAX_PRIZE_CROP_UM} um"
            )
        block = self[idx]
        return pilot.sample_random_subcrop(block, crop_size=crop_size, rng=rng, prefer_ink=prefer_ink)


# ---------------------------------------------------------------------------
# 2. Frag1 (PHercParis2Fr47) HTTP Range PPM + MTF/NPS Degradation + Optical IR
# ---------------------------------------------------------------------------
def parse_ppm_header_http(ppm_url: str, *, timeout: int = 15) -> dict[str, Any]:
    """Read VolumeCartographer binary PPM header via a tiny 512-byte HTTP Range request."""
    req = urllib.request.Request(ppm_url, headers={"Range": "bytes=0-511"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    sep = raw.find(b"<>\n")
    if sep < 0:
        raise ValueError(f"Malformed VC PPM header at {ppm_url}: missing '<>\\n' marker")
    header_text = raw[:sep].decode("ascii")
    meta: dict[str, Any] = {"data_offset": sep + 3}
    for line in header_text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    meta["width"] = int(meta["width"])
    meta["height"] = int(meta["height"])
    meta["dim"] = int(meta["dim"])
    if meta["dim"] != 6 or meta.get("type") != "double":
        raise ValueError(f"Unsupported PPM format: dim={meta['dim']}, type={meta.get('type')}")
    return meta


def read_ppm_rows_http(
    ppm_url: str,
    ppm_meta: dict[str, Any],
    r0: int,
    r1: int,
    *,
    timeout: int = 30,
) -> np.ndarray:
    """Stream exact rows `[r0, r1)` of a binary VC PPM via a single HTTP Range request -> `[H_r, W, 6]` float64."""
    w = int(ppm_meta["width"])
    h = int(ppm_meta["height"])
    r0_c = max(0, min(h, int(r0)))
    r1_c = max(r0_c, min(h, int(r1)))
    if r1_c <= r0_c:
        return np.zeros((0, w, 6), dtype=np.float64)
    row_bytes = w * 6 * 8
    byte_start = int(ppm_meta["data_offset"]) + r0_c * row_bytes
    byte_end = int(ppm_meta["data_offset"]) + r1_c * row_bytes - 1
    req = urllib.request.Request(ppm_url, headers={"Range": f"bytes={byte_start}-{byte_end}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        buf = resp.read()
    arr = np.frombuffer(buf, dtype="<f8").reshape(r1_c - r0_c, w, 6)
    return arr.copy()


def _download_cached(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file():
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, str(tmp))
        tmp.replace(dst)
    return dst


def build_frag1_degraded_ir_block_from_arrays(
    hi_ct_zyx: np.ndarray,
    ppm_xyz_nrm: np.ndarray,
    ir_2d: np.ndarray,
    ink_2d: np.ndarray,
    mask_2d: np.ndarray,
    hi_origin_zyx: tuple[int, int, int],
    *,
    src_pitch_um: float = 3.24,
    dst_pitch_um: float = 9.362,
    block_size: int = 160,
    seed: int = 20261202,
) -> dict[str, np.ndarray]:
    """Degrade a high-res Frag1 CT cube via MTF+NPS (`degrade_hires_to_native_survey`) & rasterize continuous IR + ink.

    Pure array function (100% offline unit-testable with synthetic arrays, and called directly by
    `build_frag1_degraded_ir_blocks` on real `PHercParis2Fr47` data!).
    """
    if int(block_size) > fw.MAX_PRIZE_CROP_VOXELS:
        raise fw.HoldoutViolationError(
            f"Frag1 block_size={block_size} exceeds MAX_PRIZE_CROP_VOXELS={fw.MAX_PRIZE_CROP_VOXELS}"
        )
    if float(block_size) * float(dst_pitch_um) > fw.MAX_PRIZE_CROP_UM + 1e-6:
        raise fw.HoldoutViolationError(
            f"Frag1 block_size={block_size} * {dst_pitch_um} um exceeds {fw.MAX_PRIZE_CROP_UM} um"
        )
    rng = np.random.default_rng(seed)
    arr_hi = np.asarray(hi_ct_zyx, dtype=np.float32)
    # Normalize 16-bit uint16 Frag1 CT robustly into [0..255] before physical MTF/NPS degradation
    if float(arr_hi.max()) > 255.5:
        lo, hi = np.percentile(arr_hi, [0.5, 99.8])
        denom = max(float(hi - lo), 1.0)
        arr_hi = np.clip((arr_hi - float(lo)) / denom * 255.0, 0.0, 255.0).astype(np.float32)

    # Explicitly call physical MTF/NPS degradation (`src_pitch_um=3.24 -> dst_pitch_um=9.362`)!
    ct_deg = pilot.degrade_hires_to_native_survey(
        arr_hi,
        src_pitch_um=src_pitch_um,
        dst_pitch_um=dst_pitch_um,
        psf_sigma_native_vx=0.85,
        noise_std_u8=4.5,
        rng=rng,
    )
    # Center-crop or edge-pad degraded volume to exact `block_size^3`
    c = int(block_size)
    dd, dh, dw = ct_deg.shape
    off_z = max(0, (dd - c) // 2)
    off_y = max(0, (dh - c) // 2)
    off_x = max(0, (dw - c) // 2)
    ct_sub = ct_deg[off_z : off_z + c, off_y : off_y + c, off_x : off_x + c]
    if ct_sub.shape != (c, c, c):
        ct_sub = np.pad(
            ct_sub,
            ((0, c - ct_sub.shape[0]), (0, c - ct_sub.shape[1]), (0, c - ct_sub.shape[2])),
            mode="edge",
        )

    # Map PPM 3D surface points (in hi-res XYZ) into degraded native 9.362 um cube coordinates
    ratio = float(dst_pitch_um) / float(src_pitch_um)
    oz_hi, oy_hi, ox_hi = (float(v) for v in hi_origin_zyx)
    valid = (mask_2d > 0) & (np.abs(ppm_xyz_nrm[..., :3]).sum(axis=-1) > 1.0)
    pts_x = (ppm_xyz_nrm[..., 0] - ox_hi) / ratio - off_x
    pts_y = (ppm_xyz_nrm[..., 1] - oy_hi) / ratio - off_y
    pts_z = (ppm_xyz_nrm[..., 2] - oz_hi) / ratio - off_z
    nrm_xyz = ppm_xyz_nrm[..., 3:6].astype(np.float32)
    nlen = np.sqrt(np.maximum(np.sum(nrm_xyz * nrm_xyz, axis=-1, keepdims=True), 1e-12))
    nrm_xyz = nrm_xyz / nlen

    # Normalize optical IR photo to [0, 1] strictly inside valid fragment pixels
    ir_f = np.asarray(ir_2d, dtype=np.float32)
    if float(ir_f.max()) > 1.5:
        ir_f = ir_f / 255.0
    ir_f = np.clip(ir_f, 0.0, 1.0)
    ink_f = (np.asarray(ink_2d, dtype=np.float32) > (127.0 if float(np.max(ink_2d)) > 1.5 else 0.5)).astype(np.float32)

    ink_sum = np.zeros((c, c, c), dtype=np.float32)
    ir_sum = np.zeros((c, c, c), dtype=np.float32)
    nrm_sum = np.zeros((3, c, c, c), dtype=np.float32)
    w_sum = np.zeros((c, c, c), dtype=np.float32)
    w_max = np.zeros((c, c, c), dtype=np.float32)

    # Splat surface ink + continuous optical IR onto ±1.5 vx Gaussian sheet core
    for off_vx, gw in ((-1.0, 0.5), (0.0, 1.0), (1.0, 0.5)):
        zi = np.rint(pts_z + off_vx * nrm_xyz[..., 2]).astype(np.int32)
        yi = np.rint(pts_y + off_vx * nrm_xyz[..., 1]).astype(np.int32)
        xi = np.rint(pts_x + off_vx * nrm_xyz[..., 0]).astype(np.int32)
        ok = valid & (zi >= 0) & (zi < c) & (yi >= 0) & (yi < c) & (xi >= 0) & (xi < c)
        if not np.any(ok):
            continue
        z_k, y_k, x_k = zi[ok], yi[ok], xi[ok]
        np.add.at(ink_sum, (z_k, y_k, x_k), ink_f[ok] * gw)
        np.add.at(ir_sum, (z_k, y_k, x_k), ir_f[ok] * gw)
        for ch in range(3):
            np.add.at(nrm_sum[ch], (z_k, y_k, x_k), nrm_xyz[..., ch][ok] * gw)
        np.add.at(w_sum, (z_k, y_k, x_k), gw)
        np.maximum.at(w_max, (z_k, y_k, x_k), gw)

    has_surf = w_sum > 1e-4
    ink_vol = np.where(has_surf, (ink_sum / np.maximum(w_sum, 1e-4)) >= 0.5, 0.0).astype(np.float32)
    ir_vol = np.where(has_surf, np.clip(ir_sum / np.maximum(w_sum, 1e-4), 0.0, 1.0), 0.0).astype(np.float32)
    # Track per-voxel max Gaussian kernel weight (core=1.0, ±1 vx halo=0.5) independent of fold/crease hit density
    ink_mask = np.clip(w_max, 0.0, 1.0).astype(np.float32)
    ir_mask = has_surf.astype(np.float32)

    nrm_vol = np.zeros((3, c, c, c), dtype=np.float32)
    if np.any(has_surf):
        n_raw = nrm_sum / np.maximum(w_sum[None, ...], 1e-4)
        n_l = np.sqrt(np.maximum(np.sum(n_raw * n_raw, axis=0, keepdims=True), 1e-12))
        nrm_vol = np.where(has_surf[None, ...], n_raw / n_l, 0.0).astype(np.float32)

    # Air-only recto void mask (consistent with V2.0 air_only_recto_void fix!)
    air_void = (ct_sub < 40.0) & (~ndimage.binary_dilation(has_surf, iterations=2))
    recto = has_surf.astype(np.float32)
    recto_mask = (has_surf | air_void).astype(np.float32)
    zeros = np.zeros((c, c, c), dtype=np.float32)

    return {
        "ct": ct_sub.astype(np.float32),
        "ink": ink_vol,
        "ink_mask": ink_mask,
        "recto": recto,
        "recto_mask": recto_mask,
        "normal_xyz": nrm_vol,
        "normal_signed_mask": has_surf.astype(np.float32),
        "normal_unsigned_mask": zeros,
        "ir": ir_vol,
        "ir_mask": ir_mask,
        "adj_blank_mask": zeros,
        "q_teacher": zeros,
        "teacher_mask": zeros,
        "teacher_weight": zeros,
    }


def build_frag1_degraded_ir_blocks(
    out_dir: Path,
    cache_dir: Path,
    *,
    n_blocks: int = 4,
    block_size: int = 160,
    seed: int = 20261202,
) -> list[dict[str, Any]]:
    """Fetch real Frag1 (PHercParis2Fr47) tiles via HTTP Range PPM + Zarr, degrade 3.24->9.362 um, and save compact shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    f_cache = cache_dir / "frag1_phercparis2fr47"
    ir_img = np.array(Image.open(_download_cached(FRAG1_SPEC["ir_url"], f_cache / "ir.png")).convert("L"))
    mask_img = np.array(Image.open(_download_cached(FRAG1_SPEC["mask_url"], f_cache / "mask.png")).convert("L"))
    ink_img = np.array(Image.open(_download_cached(FRAG1_SPEC["inklabels_url"], f_cache / "inklabels.png")).convert("L"))
    ppm_meta = parse_ppm_header_http(FRAG1_SPEC["ppm_url"])
    zr = sg.HttpZarrReader(FRAG1_SPEC["zarr_url"], cache_dir=f_cache / "zarr_54kev")

    if int(block_size) > fw.MAX_PRIZE_CROP_VOXELS:
        raise fw.HoldoutViolationError(
            f"Frag1 block_size={block_size} exceeds MAX_PRIZE_CROP_VOXELS={fw.MAX_PRIZE_CROP_VOXELS}"
        )
    if float(block_size) * float(FRAG1_SPEC["dst_pitch_um"]) > fw.MAX_PRIZE_CROP_UM + 1e-6:
        raise fw.HoldoutViolationError(
            f"Frag1 block_size={block_size} * {FRAG1_SPEC['dst_pitch_um']} um exceeds {fw.MAX_PRIZE_CROP_UM} um"
        )
    rng = np.random.default_rng(seed)
    ratio = float(FRAG1_SPEC["dst_pitch_um"]) / float(FRAG1_SPEC["src_pitch_um"])
    hi_side = int(np.ceil(block_size * ratio)) + 16
    tile_px = int(np.ceil(block_size * ratio))
    h_img, w_img = mask_img.shape

    # Pick stratified inked tiles inside valid fragment mask
    pos_coords = np.argwhere((mask_img > 0) & (ink_img > 127))
    if len(pos_coords) == 0:
        return []
    picks = rng.choice(len(pos_coords), size=min(int(n_blocks) * 3, len(pos_coords)), replace=False)

    records: list[dict[str, Any]] = []
    for idx in picks:
        if len(records) >= int(n_blocks):
            break
        rc, cc = int(pos_coords[idx, 0]), int(pos_coords[idx, 1])
        r0 = max(0, min(h_img - tile_px, rc - tile_px // 2))
        c0 = max(0, min(w_img - tile_px, cc - tile_px // 2))
        r1, c1 = r0 + tile_px, c0 + tile_px
        if float((mask_img[r0:r1, c0:c1] > 0).mean()) < 0.35:
            continue

        ppm_rows = read_ppm_rows_http(FRAG1_SPEC["ppm_url"], ppm_meta, r0, r1)
        ppm_tile = ppm_rows[:, c0:c1, :]
        valid_pts = (mask_img[r0:r1, c0:c1] > 0) & (np.abs(ppm_tile[..., :3]).sum(axis=-1) > 1.0)
        if int(valid_pts.sum()) < 1000:
            continue

        med_x = float(np.median(ppm_tile[..., 0][valid_pts]))
        med_y = float(np.median(ppm_tile[..., 1][valid_pts]))
        med_z = float(np.median(ppm_tile[..., 2][valid_pts]))
        oz = max(0, round(med_z - hi_side * 0.5))
        oy = max(0, round(med_y - hi_side * 0.5))
        ox = max(0, round(med_x - hi_side * 0.5))
        hi_ct = zr.read((oz, oy, ox), (oz + hi_side, oy + hi_side, ox + hi_side))
        if hi_ct.shape != (hi_side, hi_side, hi_side):
            continue

        sample = build_frag1_degraded_ir_block_from_arrays(
            hi_ct,
            ppm_tile,
            ir_img[r0:r1, c0:c1],
            ink_img[r0:r1, c0:c1],
            mask_img[r0:r1, c0:c1],
            (oz, oy, ox),
            src_pitch_um=float(FRAG1_SPEC["src_pitch_um"]),
            dst_pitch_um=float(FRAG1_SPEC["dst_pitch_um"]),
            block_size=block_size,
            seed=seed + len(records) * 31,
        )
        shard_path = out_dir / f"frag1_ir_b{len(records):03d}.npz"
        meta = save_compact_crop_shard(sample, shard_path)
        meta.update(
            {
                "kind": "frag1_degraded_ir",
                "scroll": FRAG1_SPEC["scroll"],
                "volume_id": FRAG1_SPEC["volume_id"],
                "split": "train",
                "pitch_um": float(FRAG1_SPEC["dst_pitch_um"]),
                "ir_supervised_vox": int((sample["ir_mask"] > 0.5).sum()),
                "ink_positive_vox": int((sample["ink"] > 0.5).sum()),
            }
        )
        records.append(meta)
    return records


# ---------------------------------------------------------------------------
# 3. Real Window-Scale Blank Papyrus Class (PHerc0257 Cluster A Lower 2/3)
# ---------------------------------------------------------------------------
_CT_VOLUME_URL_RE = re.compile(
    r"(?:^|/)(?P<scroll>[A-Za-z0-9_.-]+)/volumes/(?P<vol_id>\d{14})(?:[-/.]|$)"
)
_OPEN_DATA_SCROLL_RE = re.compile(r"vesuvius-challenge-open-data/(?P<scroll>[A-Za-z0-9_.-]+)/")
_VOLUME_ID_RE = re.compile(r"(?<!\d)(\d{14})(?!\d)")


def _blocked_scroll_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for scroll_tok in sorted(fw.SEALED_SCROLLS | fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS):
        suffix = scroll_tok.removeprefix("PHerc")
        pat = re.compile(
            r"(?<![A-Za-z0-9])pherc[\s._-]*0*" + re.escape(suffix.lstrip("0")) + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        patterns.append((scroll_tok, pat))
    return tuple(patterns)


_BLOCKED_SCROLL_PATTERNS = _blocked_scroll_patterns()


def _assert_text_free_of_blocked_scrolls(text: str, *, context: str) -> None:
    if not text:
        return
    for tok, pat in _BLOCKED_SCROLL_PATTERNS:
        if pat.search(text):
            raise fw.HoldoutViolationError(
                f"FIREWALL VIOLATION ({context}): sealed/excluded scroll token {tok!r} detected in {text!r}"
            )


def _validate_ct_source_ref(
    text: str,
    *,
    physical_parent: str,
    volume_id: str,
    firewall: fw.HoldoutFirewall,
    context: str,
) -> None:
    norm_text = str(text).replace("\\", "/")
    _assert_text_free_of_blocked_scrolls(norm_text, context=context)
    match = _CT_VOLUME_URL_RE.search(norm_text)
    if match is not None:
        url_scroll = match.group("scroll")
        url_vol = match.group("vol_id")
        firewall.assert_not_sealed(url_scroll, context=context)
        url_parent = firewall.resolve_record_parent(url_scroll, volume_id=url_vol)
        firewall.assert_not_sealed(url_parent, context=context)
        if url_parent in fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS:
            raise fw.HoldoutViolationError(
                f"WHOLE-SCROLL CONTROL EXCLUSION ({context}): {url_parent!r} from {text!r}"
            )
        if url_parent != physical_parent or (str(volume_id).strip() and url_vol != str(volume_id).strip()):
            raise fw.HoldoutViolationError(
                f"CONFLICTING SOURCE IDENTITY ({context}): source {text!r} names "
                f"{url_scroll}/{url_vol} (parent={url_parent!r}), expected {physical_parent!r}/{volume_id!r}"
            )
        return
    # Also guard raw 14-digit volume IDs embedded in cache/store paths
    for m_vid in _VOLUME_ID_RE.finditer(norm_text):
        vid = m_vid.group(1)
        if vid in firewall.volume_id_to_scroll:
            v_parent = firewall.volume_id_to_scroll[vid]
            firewall.assert_not_sealed(v_parent, context=context)
            if v_parent in fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS:
                raise fw.HoldoutViolationError(
                    f"WHOLE-SCROLL CONTROL EXCLUSION ({context}): volume {vid!r} belongs to {v_parent!r} in {text!r}"
                )
            if v_parent != physical_parent or (str(volume_id).strip() and vid != str(volume_id).strip()):
                raise fw.HoldoutViolationError(
                    f"CONFLICTING SOURCE IDENTITY ({context}): volume {vid!r} (parent={v_parent!r}) in {text!r} "
                    f"disagrees with {physical_parent!r}/{volume_id!r}"
                )


def _validate_blank_mesh_dir_provenance(
    mesh_dir: Path,
    *,
    physical_parent: str,
    volume_id: str,
    firewall: fw.HoldoutFirewall,
) -> None:
    p = Path(mesh_dir)
    ctx = f"build_blank_scroll_blocks mesh_dir={p}"
    _assert_text_free_of_blocked_scrolls(str(p), context=ctx)
    meta_path = p / "meta.json"
    if not meta_path.is_file():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(meta, dict):
        return
    for key in ("scroll", "scroll_id", "physical_parent"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            _assert_text_free_of_blocked_scrolls(val, context=f"{ctx} meta.{key}")
            m_parent = firewall.resolve_physical_parent(val)
            firewall.assert_not_sealed(m_parent, context=f"{ctx} meta.{key}")
            if m_parent in fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS:
                raise fw.HoldoutViolationError(
                    f"WHOLE-SCROLL CONTROL EXCLUSION ({ctx}): meta.{key}={val!r} resolves to {m_parent!r}"
                )
            if m_parent != physical_parent:
                raise fw.HoldoutViolationError(
                    f"CONFLICTING MESH PROVENANCE ({ctx}): meta.{key}={val!r} (parent={m_parent!r}) "
                    f"disagrees with {physical_parent!r}"
                )
    for key in ("volume", "volume_id", "parent_volume", "target_volume"):
        val = meta.get(key)
        if val is None:
            continue
        raw_v = str(val).strip()
        if not raw_v:
            continue
        _assert_text_free_of_blocked_scrolls(raw_v, context=f"{ctx} meta.{key}")
        m_vid = _VOLUME_ID_RE.search(raw_v)
        cand_vid = m_vid.group(1) if m_vid is not None else raw_v
        if cand_vid in firewall.volume_id_to_scroll:
            v_parent = firewall.volume_id_to_scroll[cand_vid]
            firewall.assert_not_sealed(v_parent, context=f"{ctx} meta.{key}")
            if v_parent in fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS:
                raise fw.HoldoutViolationError(
                    f"WHOLE-SCROLL CONTROL EXCLUSION ({ctx}): meta.{key}={raw_v!r} belongs to {v_parent!r}"
                )
            if v_parent != physical_parent:
                raise fw.HoldoutViolationError(
                    f"CONFLICTING MESH PROVENANCE ({ctx}): meta.{key}={raw_v!r} (parent={v_parent!r}) "
                    f"disagrees with {physical_parent!r}"
                )
        if str(volume_id).strip() and cand_vid != str(volume_id).strip():
            raise fw.HoldoutViolationError(
                f"CONFLICTING MESH PROVENANCE ({ctx}): meta.{key}={raw_v!r} disagrees with volume_id={volume_id!r}"
            )
    params = meta.get("vc_gsfs_params")
    if isinstance(params, dict):
        grid_path = str(params.get("normal_grid_path") or "")
        if grid_path:
            _assert_text_free_of_blocked_scrolls(grid_path, context=f"{ctx} normal_grid_path")
            m_grid = _OPEN_DATA_SCROLL_RE.search(grid_path.replace("\\", "/"))
            if m_grid is not None:
                g_scroll = m_grid.group("scroll")
                g_parent = firewall.resolve_physical_parent(g_scroll)
                firewall.assert_not_sealed(g_parent, context=f"{ctx} normal_grid_path")
                if g_parent in fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS:
                    raise fw.HoldoutViolationError(
                        f"WHOLE-SCROLL CONTROL EXCLUSION ({ctx}): normal_grid_path scroll={g_scroll!r}"
                    )
                if g_parent != physical_parent:
                    raise fw.HoldoutViolationError(
                        f"CONFLICTING MESH PROVENANCE ({ctx}): normal_grid_path scroll={g_scroll!r} "
                        f"(parent={g_parent!r}) disagrees with {physical_parent!r}"
                    )


def build_blank_scroll_blocks(
    mesh_dirs: Sequence[Path],
    out_dir: Path,
    cache_dir: Path,
    firewall: fw.HoldoutFirewall,
    *,
    scroll: str = "PHerc0257",
    volume_id: str = "20250821151750",
    ct_http_base: str = PH0257_CLUSTER_A_SPEC["ct_http_base"],
    pitch_um: float = 9.362,
    n_blocks: int = 8,
    block_size: int = 192,
    seed: int = 20261202,
    allow_gp_lower: bool = True,
    hf_row_path: str | None = None,
    recto_normal_sign: int = 1,
    safety_moat_voxels: int = fw.SAFETY_MOAT_VOXELS,
    ct_reader: Any | None = None,
) -> list[dict[str, Any]]:
    """Sample real window-scale blank scroll cubes strictly below GP `z_holdout_min - moat` (zero ink positives).

    Every single sampled block `[z0, z0 + block_size)` is explicitly verified through
    `firewall.assert_training_box_allowed(..., allow_gp_lower=allow_gp_lower)` before fetching CT!
    """
    firewall.assert_inference_crop_legal(int(block_size), float(pitch_um))
    moat = int(safety_moat_voxels)
    # Pre-flight firewall check BEFORE constructing ct_reader or opening any mesh on disk/network!
    preflight_rec = firewall.assert_training_box_allowed(
        scroll,
        0,
        int(block_size),
        volume_id=volume_id,
        hf_row_path=hf_row_path,
        allow_gp_lower=allow_gp_lower,
        safety_moat_voxels=moat,
    )
    physical_parent = str(preflight_rec["physical_parent"])
    # Validate CT URL, injected ct_reader attributes, and every mesh_dir/meta.json BEFORE opening CT or meshes!
    _validate_ct_source_ref(
        str(ct_http_base),
        physical_parent=physical_parent,
        volume_id=str(volume_id),
        firewall=firewall,
        context="build_blank_scroll_blocks ct_http_base",
    )
    if ct_reader is not None:
        for attr in ("base_url", "url", "cache_dir", "store_path"):
            attr_val = getattr(ct_reader, attr, None)
            if attr_val is not None and str(attr_val).strip():
                _validate_ct_source_ref(
                    str(attr_val),
                    physical_parent=physical_parent,
                    volume_id=str(volume_id),
                    firewall=firewall,
                    context=f"build_blank_scroll_blocks ct_reader.{attr}",
                )
    for md in mesh_dirs:
        _validate_blank_mesh_dir_provenance(
            Path(md),
            physical_parent=physical_parent,
            volume_id=str(volume_id),
            firewall=firewall,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    zr = ct_reader if ct_reader is not None else sg.HttpZarrReader(ct_http_base, cache_dir=cache_dir / f"zarr_blank_{scroll}")
    rng = np.random.default_rng(seed)

    z_cut = firewall.gp_volumes[physical_parent].z_holdout_min if physical_parent in firewall.gp_volumes else 10**9
    candidates: list[tuple[Path, tifxyz.Tifxyz, np.ndarray]] = []
    for md in mesh_dirs:
        p = Path(md)
        if not (p / "meta.json").is_file():
            continue
        mesh = tifxyz.read_tifxyz(p)
        # Keep ONLY valid nodes whose entire `block_size` box stays strictly below `z_cut - moat`!
        gz = mesh.xyz[2]
        safe = mesh.valid & (gz >= block_size * 0.5 + 8) & (gz <= float(z_cut - block_size // 2 - moat - 1))
        pts = np.argwhere(safe)
        if len(pts) > 0:
            candidates.append((p, mesh, pts))

    if not candidates:
        return []

    records: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = max(int(n_blocks) * 8, 24)
    while len(records) < int(n_blocks) and attempts < max_attempts:
        attempts += 1
        mesh_p, mesh, pts = candidates[attempts % len(candidates)]
        rc = pts[int(rng.integers(0, len(pts)))]
        gr, gc = int(rc[0]), int(rc[1])
        cx, cy, cz = float(mesh.xyz[0, gr, gc]), float(mesh.xyz[1, gr, gc]), float(mesh.xyz[2, gr, gc])
        z0 = round(cz - block_size * 0.5)
        y0 = round(cy - block_size * 0.5)
        x0 = round(cx - block_size * 0.5)
        # HARD FIREWALL CHECK (with 32-vx safety moat) before touching any CT voxel!
        fw_rec = firewall.assert_training_box_allowed(
            scroll,
            z0,
            z0 + block_size,
            volume_id=volume_id,
            hf_row_path=hf_row_path,
            allow_gp_lower=allow_gp_lower,
            safety_moat_voxels=moat,
        )
        ct_cube = zr.read((z0, y0, x0), (z0 + block_size, y0 + block_size, x0 + block_size)).astype(np.float32)
        if ct_cube.shape != (block_size, block_size, block_size):
            continue
        if float(np.percentile(ct_cube, 90)) < 65.0:
            continue

        # Canonicalize VC3D mesh to det=+1 recto handedness before rasterizing blank targets
        c = int(block_size)
        ink_zero = np.zeros((c, c, c), dtype=np.float32)
        blank_2d = np.zeros((mesh.pixel_shape[0], mesh.pixel_shape[1]), dtype=np.uint8)
        sup_2d = np.ones((mesh.pixel_shape[0], mesh.pixel_shape[1]), dtype=np.uint8)
        mesh_c, blank_c, sup_c, det_meta = canonicalize_mesh_labels_det1(
            mesh, blank_2d, sup_2d, recto_normal_sign=recto_normal_sign
        )
        sample = ds.rasterize_mesh_crop_targets(
            mesh_c,
            blank_c,
            sup_c,
            (z0, y0, x0),
            crop_size=c,
            pitch_um=pitch_um,
            normal_oriented=True,
            ct_zyx=ct_cube,
            air_only_recto_void=True,
        )
        sample["ct"] = ct_cube.astype(np.float32)
        sample["ink"] = ink_zero
        shard_path = out_dir / f"blank_{scroll}_{len(records):03d}.npz"
        meta = save_compact_crop_shard(sample, shard_path, handedness_det=float(det_meta["handedness_det"]))
        meta.update(
            {
                "kind": "window_scale_blank",
                "scroll": scroll,
                "physical_parent": fw_rec["physical_parent"],
                "hf_row_path": hf_row_path,
                "volume_id": volume_id,
                "source_mesh": mesh_p.name,
                "split": "train",
                "pitch_um": pitch_um,
                "crop_origin_zyx": [z0, y0, x0],
                "z_interval": [z0, z0 + block_size],
                "firewall_margin_slices": fw_rec.get("margin_slices"),
                "firewall_moat_margin_slices": fw_rec.get("moat_margin_slices"),
                "det1_meta": det_meta,
            }
        )
        records.append(meta)
    return records


# ---------------------------------------------------------------------------
# 4. Arm T Soft 3D Pseudo-Label Distillation Target Attachment (Firewall-Gated)
# ---------------------------------------------------------------------------
def compute_arm_t_teacher_receipt(
    ct_u8: np.ndarray,
    teacher_prob_3d: np.ndarray,
    teacher_sha256: str,
) -> dict[str, str]:
    """Compute a hash-bound receipt tying teacher checkpoint SHA-256 to exact shard CT bytes & 3D probability tensor."""
    ct_bytes = np.ascontiguousarray(ct_u8, dtype=np.uint8).tobytes()
    prob_bytes = np.ascontiguousarray(teacher_prob_3d, dtype=np.float32).astype("<f4", copy=False).tobytes()
    return {
        "schema": "arm_t_teacher_provenance_receipt/v1",
        "teacher_sha256": str(teacher_sha256).strip().lower(),
        "ct_sha256": hashlib.sha256(ct_bytes).hexdigest(),
        "prob_sha256": hashlib.sha256(prob_bytes).hexdigest(),
    }


def attach_arm_t_teacher_to_shard(
    shard_path: Path,
    teacher_prob_3d: np.ndarray,
    *,
    scroll: str,
    volume_id: str | None,
    z_lo: int,
    z_hi: int,
    firewall: fw.HoldoutFirewall,
    teacher_name_or_path: str | Path,
    teacher_sha256: str | None = None,
    teacher_receipt: Mapping[str, Any] | None = None,
    require_checkpoint_file: bool = True,
    require_teacher_receipt: bool = True,
    hf_row_path: str | None = None,
    allow_gp_lower: bool = True,
    allow_pherc1447_lower: bool = False,
    teacher_weight_scale: float = 0.25,
    min_ct_papyrus: float = 55.0,
) -> dict[str, Any]:
    """Attach Arm T soft 3D probabilities onto a compact shard strictly after passing HoldoutFirewall + hash-bound teacher provenance."""
    teacher_prov = firewall.assert_checkpoint_allowed_150k(
        teacher_name_or_path,
        sha256=teacher_sha256,
        require_file=require_checkpoint_file,
    )
    fw_rec = firewall.assert_training_box_allowed(
        scroll,
        int(z_lo),
        int(z_hi),
        volume_id=volume_id,
        hf_row_path=hf_row_path,
        allow_gp_lower=allow_gp_lower,
        allow_pherc1447_lower=allow_pherc1447_lower,
    )
    # Preserve existing shard orientation provenance honestly (never upgrade unknown legacy shards to det1=True)
    with np.load(shard_path, allow_pickle=False) as existing_z:
        existing_det = float(existing_z["handedness_det"]) if "handedness_det" in existing_z.files else None
    sample = load_compact_crop_shard(shard_path)
    t_prob = np.asarray(teacher_prob_3d, dtype=np.float32)
    if t_prob.shape != sample["ct"].shape:
        raise ValueError(f"Teacher shape {t_prob.shape} != shard CT shape {sample['ct'].shape}")

    shard_ct_u8 = np.clip(np.rint(sample["ct"]), 0.0, 255.0).astype(np.uint8)
    expected_receipt = compute_arm_t_teacher_receipt(shard_ct_u8, t_prob, teacher_prov["sha256"])
    shard_ct_sha256 = expected_receipt["ct_sha256"]
    prob_sha256 = expected_receipt["prob_sha256"]
    receipt_verified = False
    if require_teacher_receipt:
        if not isinstance(teacher_receipt, Mapping):
            raise fw.HoldoutViolationError(
                "MISSING ARM T TEACHER RECEIPT: attach_arm_t_teacher_to_shard requires a hash-bound "
                "teacher_receipt from compute_arm_t_teacher_receipt(...)"
            )
        if (
            str(teacher_receipt.get("schema") or "") != "arm_t_teacher_provenance_receipt/v1"
            or str(teacher_receipt.get("teacher_sha256") or "").strip().lower() != expected_receipt["teacher_sha256"]
            or str(teacher_receipt.get("ct_sha256") or "").strip().lower() != shard_ct_sha256
            or str(teacher_receipt.get("prob_sha256") or "").strip().lower() != prob_sha256
        ):
            raise fw.HoldoutViolationError(
                "ARM T TEACHER RECEIPT MISMATCH: teacher_receipt does not match checkpoint SHA-256, "
                "shard CT bytes, and teacher_prob_3d tensor"
            )
        receipt_verified = True

    papyrus = (sample["ct"] >= float(min_ct_papyrus)).astype(np.float32)
    sample["q_teacher"] = np.clip(t_prob, 0.0, 1.0).astype(np.float32)
    sample["teacher_mask"] = papyrus
    sample["teacher_weight"] = (papyrus * float(teacher_weight_scale)).astype(np.float32)
    meta = save_compact_crop_shard(sample, shard_path, handedness_det=existing_det)
    meta["firewall"] = fw_rec
    meta["physical_parent"] = fw_rec["physical_parent"]
    meta["teacher_provenance"] = teacher_prov
    meta["teacher_sha256"] = teacher_prov["sha256"]
    meta["teacher_prob_sha256"] = prob_sha256
    meta["shard_ct_sha256"] = shard_ct_sha256
    meta["teacher_receipt_verified"] = receipt_verified
    meta["teacher_supervised_vox"] = int((papyrus > 0.5).sum())
    return meta


def write_shard_bank_manifest(
    bank_dir: Path,
    records: Sequence[dict[str, Any]],
    *,
    firewall_sha256: str,
    allow_gp_lower: bool,
    allow_pherc1447_lower: bool,
    firewall: fw.HoldoutFirewall | None = None,
) -> Path:
    """Write machine-readable SHA-256 manifest with physical-parent grouping & teacher SHA provenance."""
    fw_inst = firewall
    enriched: list[dict[str, Any]] = []
    parent_counts: dict[str, int] = {}
    teacher_shas: set[str] = set()
    for rec in records:
        row = dict(rec)
        scroll = str(row.get("scroll") or "")
        hf_row = row.get("hf_row_path")
        if "physical_parent" not in row or not row["physical_parent"]:
            if fw_inst is not None and scroll:
                row["physical_parent"] = fw_inst.resolve_physical_parent(scroll, hf_row_path=hf_row)
            else:
                row["physical_parent"] = fw.PARENT_SCROLL_ALIASES.get(scroll, scroll)
        parent = str(row["physical_parent"])
        if parent:
            parent_counts[parent] = parent_counts.get(parent, 0) + 1
        if row.get("teacher_sha256"):
            teacher_shas.add(str(row["teacher_sha256"]))
        enriched.append(row)

    payload = {
        "schema": "ka3d_arm_s_shard_bank_v2",
        "holdout_manifest_sha256": firewall_sha256,
        "safety_moat_voxels": fw.SAFETY_MOAT_VOXELS,
        "allow_gp_lower": bool(allow_gp_lower),
        "allow_pherc1447_lower": bool(allow_pherc1447_lower),
        "n_shards": len(enriched),
        "parent_counts": dict(sorted(parent_counts.items())),
        "teacher_sha256s": sorted(teacher_shas),
        "records": enriched,
    }
    m_path = bank_dir / "arm_s_bank_manifest.json"
    m_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return m_path
