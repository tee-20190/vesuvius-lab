"""Deterministic 0-CU per-segment physical recto-normal & 3D scan handedness audit for Stage-1 shards.

Combines two independent physical witnesses to lock `recto_normal_sign in {+1, -1}` (pointing from
papyrus bulk outward through the recto writing face into the interior inter-wrap air gap):
1. Geometric inward/concave scroll-wrap curvature witness on the segment's `tifxyz` mesh
   (`sign_curv` from discrete mean curvature `(S_rr + S_cc) · n_raw` + `sign_radial` toward
   the scroll XY center `(nx/2, ny/2)`).
2. Stock `reader-v3` (`ea405417`, Paul-cleared, calibrated on awarded `PHerc0846B_apanta`)
   forward-vs-reverse depth-polarity AP witness on real inked shards (`sign_r3`).

Also checks 3D scan coordinate frame handedness (`volume_det3d`) and streams `compact_u8_v1`
tarballs into canonicalized `handedness_det == +1.0` signed banks with dense `normal_signed_mask`.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from vesuvius_lab import ink3d_dataset as ds
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import tifxyz

FAT32_SAFE_MAX_BYTES: int = 4_000_000_000


def compute_mesh_geometric_inward_witness(
    mesh: tifxyz.Tifxyz,
    *,
    volume_shape_zyx: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Compute geometric concave-curvature & radial-inward normal witnesses on a rolled scroll mesh.

    In a rolled papyrus scroll (*volumen*) with recto text on the inside face of each wrap,
    the physical outward-from-recto normal points INWARD toward the wrap's concave center of
    curvature / scroll axis:
    - `curv_dot = ((S[r+1,c] + S[r-1,c] - 2*S[r,c]) + (S[r,c+1] + S[r,c-1] - 2*S[r,c])) · n_raw > 0`
    - `radial_dot = ((cx - Px)*nx + (cy - Py)*ny) > 0` where `(cx, cy)` is volume/wrap XY center.
    """
    t_row, t_col, valid = tifxyz.node_tangents(mesh.xyz, mesh.valid)
    raw_n = np.cross(t_row, t_col, axis=0)
    nlen = np.linalg.norm(raw_n, axis=0)
    good = valid & np.isfinite(nlen) & (nlen > 1e-8)
    if not bool(np.any(good)):
        raise ValueError("Mesh has zero valid non-degenerate normal nodes")
    n_hat = np.divide(raw_n, np.maximum(nlen[None, ...], 1e-8))

    # 1. Macro discrete mean curvature vector at interior nodes (large chord suppresses 1.5-vx mesh ripple)
    gh, gw = mesh.grid_shape
    step = max(8, min(gh, gw) // 8) if min(gh, gw) >= 24 else (2 if min(gh, gw) >= 8 else 1)
    xyz = mesh.xyz.astype(np.float64)
    if gh > 2 * step and gw > 2 * step:
        v_c = good[step:-step, step:-step]
        v_r = mesh.valid[2 * step :, step:-step] & mesh.valid[: -2 * step, step:-step]
        v_k = mesh.valid[step:-step, 2 * step :] & mesh.valid[step:-step, : -2 * step]
        ok_curv = v_c & v_r & v_k
        if bool(np.any(ok_curv)):
            d2_r = xyz[:, 2 * step :, step:-step] + xyz[:, : -2 * step, step:-step] - 2.0 * xyz[:, step:-step, step:-step]
            d2_c = xyz[:, step:-step, 2 * step :] + xyz[:, step:-step, : -2 * step] - 2.0 * xyz[:, step:-step, step:-step]
            lap = d2_r + d2_c
            n_sub = n_hat[:, step:-step, step:-step]
            lap_norm = np.linalg.norm(lap, axis=0)
            curved = ok_curv & (lap_norm > 1e-4)
            if bool(np.any(curved)):
                cos_c = np.einsum("ij,ij->j", lap[:, curved], n_sub[:, curved]) / np.maximum(lap_norm[curved], 1e-8)
                curv_med = float(np.median(cos_c))
                curv_pos_frac = float(np.mean(cos_c > 0.0))
                sign_curv = 1 if curv_pos_frac >= 0.5 else -1
                n_curv = int(curved.sum())
            else:
                curv_med, curv_pos_frac, sign_curv, n_curv = 0.0, 0.5, 0, 0
        else:
            curv_med, curv_pos_frac, sign_curv, n_curv = 0.0, 0.5, 0, 0
    else:
        curv_med, curv_pos_frac, sign_curv, n_curv = 0.0, 0.5, 0, 0

    # 2. Radial inward dot product toward scroll XY center
    px = xyz[0, good]
    py = xyz[1, good]
    nx_v = n_hat[0, good]
    ny_v = n_hat[1, good]
    if volume_shape_zyx is not None:
        cx = 0.5 * float(volume_shape_zyx[2])
        cy = 0.5 * float(volume_shape_zyx[1])
        center_src = "volume_shape_midpoint"
    else:
        cx = float(np.median(px))
        cy = float(np.median(py))
        center_src = "mesh_median_xy"
    rx = cx - px
    ry = cy - py
    rlen = np.hypot(rx, ry)
    rad_dot = (rx * nx_v + ry * ny_v) / np.maximum(rlen, 1e-6)
    rad_pos_frac = float(np.mean(rad_dot > 0.0))
    rad_med = float(np.median(rad_dot))
    sign_radial = 1 if rad_pos_frac >= 0.5 else -1

    return {
        "n_valid_nodes": int(good.sum()),
        "n_curved_nodes": n_curv,
        "curv_cos_median": round(curv_med, 4),
        "curv_inward_frac": round(curv_pos_frac, 4),
        "sign_curv": int(sign_curv),
        "radial_center_xy": [round(cx, 1), round(cy, 1)],
        "radial_center_source": center_src,
        "radial_dot_median": round(rad_med, 4),
        "radial_inward_frac": round(rad_pos_frac, 4),
        "sign_radial": int(sign_radial),
        "geom_agree": (sign_curv == 0) or (sign_curv == sign_radial),
        "sign_geom": int(sign_radial if abs(rad_pos_frac - 0.5) >= 0.05 else (sign_curv or 1)),
    }


def render_local_patch_stack_from_crop(
    ct_zyx: np.ndarray,
    crop_origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    ink_2d: np.ndarray | None,
    sup_2d: np.ndarray | None,
    *,
    normal_sign: int = 1,
    offsets: list[int] | None = None,
    max_side_px: int = 256,
    col_flip: bool = False,
) -> dict[str, Any]:
    """Render a local `[Z, H, W]` uint8 CT stack inside `ct_zyx` along `normal_sign * (dS/dr x dS/dc)`.

    Finds the densest mesh UV sub-window inside the 3D crop bounding box so CPU `reader-v3` runs
    in ~1–2 seconds per crop with zero external S3 reads!
    """
    offs = list(range(-12, 13)) if offsets is None else [int(o) for o in offsets]
    z0, y0, x0 = (int(v) for v in crop_origin_zyx)
    d, h, w = ct_zyx.shape
    pad = max(abs(o) for o in offs) + 2

    mx, my, mz = mesh.xyz[0], mesh.xyz[1], mesh.xyz[2]
    inside = (
        mesh.valid
        & (mx >= x0 + pad)
        & (mx <= x0 + w - 1 - pad)
        & (my >= y0 + pad)
        & (my <= y0 + h - 1 - pad)
        & (mz >= z0 + pad)
        & (mz <= z0 + d - 1 - pad)
    )
    rs, cs = np.nonzero(inside)
    if rs.size < 16:
        return {"ok": False, "reason": f"too_few_mesh_nodes_in_crop:{rs.size}"}

    stride = float(mesh.stride)
    pix_h, pix_w = mesh.pixel_shape
    # Pick tight UV window around the median valid node inside the crop
    r_med = round(float(np.median(rs)) * stride)
    c_med = round(float(np.median(cs)) * stride)
    half = max_side_px // 2
    r_lo = max(0, min(pix_h - max_side_px, r_med - half))
    c_lo = max(0, min(pix_w - max_side_px, c_med - half))
    r_hi = min(pix_h, r_lo + max_side_px)
    c_hi = min(pix_w, c_lo + max_side_px)

    rr = np.arange(r_lo, r_hi, dtype=np.float64)
    cc = np.arange(c_lo, c_hi, dtype=np.float64)
    rr_g, cc_g = np.meshgrid(rr, cc, indexing="ij")
    pts, nrm, valid_uv = ds._interp_mesh_and_normals(mesh, rr_g, cc_g)
    nrm = float(normal_sign) * nrm

    ct_f = ct_zyx.astype(np.float32)
    ph, pw = rr_g.shape
    stack = np.zeros((len(offs), ph, pw), dtype=np.uint8)
    valid_all = valid_uv.copy()
    for li, off in enumerate(offs):
        p = pts + float(off) * nrm
        lx = p[..., 0] - float(x0)
        ly = p[..., 1] - float(y0)
        lz = p[..., 2] - float(z0)
        in_b = (
            valid_uv
            & (lz >= 0.0)
            & (lz <= float(d - 1))
            & (ly >= 0.0)
            & (ly <= float(h - 1))
            & (lx >= 0.0)
            & (lx <= float(w - 1))
        )
        valid_all &= in_b
        if np.any(in_b):
            coords = np.stack([lz[in_b], ly[in_b], lx[in_b]], axis=0)
            vals = ndimage.map_coordinates(ct_f, coords, order=1, mode="nearest", prefilter=False)
            layer = np.zeros((ph, pw), dtype=np.uint8)
            layer[in_b] = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
            stack[li] = layer

    ink_patch = None
    sup_patch = None
    if ink_2d is not None and sup_2d is not None:
        lh, lw = ink_2d.shape
        lr = np.clip(np.round(rr_g * (lh / max(1.0, float(pix_h)))).astype(np.int64), 0, lh - 1)
        lc = np.clip(np.round(cc_g * (lw / max(1.0, float(pix_w)))).astype(np.int64), 0, lw - 1)
        ink_patch = (ink_2d[lr, lc] > 0).astype(np.uint8)
        sup_patch = (sup_2d[lr, lc] > 0) & valid_all

    if col_flip:
        stack = np.ascontiguousarray(stack[:, :, ::-1])
        valid_all = np.ascontiguousarray(valid_all[:, ::-1])
        if ink_patch is not None:
            ink_patch = np.ascontiguousarray(ink_patch[:, ::-1])
        if sup_patch is not None:
            sup_patch = np.ascontiguousarray(sup_patch[:, ::-1])

    # Pad to >= 256x256 if near mesh edge so reader-v3 tile (256 or 384) has valid geometry
    return {
        "ok": int(valid_all.sum()) >= 512,
        "stack": stack,
        "mask": valid_all,
        "ink": ink_patch,
        "sup": sup_patch,
        "valid_px": int(valid_all.sum()),
        "uv_bbox_rc": [int(r_lo), int(r_hi), int(c_lo), int(c_hi)],
    }


def score_reader_v3_depth_polarity(
    stack: np.ndarray,
    mask: np.ndarray,
    reader: dict[str, Any],
    *,
    ink: np.ndarray | None = None,
    sup: np.ndarray | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run stock `reader-v3` forward vs reverse on a local `[25, H, W]` stack and compare AP / mean."""
    from vesuvius_lab import villa_reader as vr

    patch_sz = int(reader["patch"])
    _depth, h, w = stack.shape
    pad_h = max(0, patch_sz - h)
    pad_w = max(0, patch_sz - w)
    if pad_h or pad_w:
        st_in = np.pad(stack, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        mk_in = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    else:
        st_in, mk_in = stack, mask

    res_fwd = vr.flat_read(st_in, mk_in, reader, "forward", batch=1, overlap=0.0, device=device)
    res_rev = vr.flat_read(st_in, mk_in, reader, "reverse", batch=1, overlap=0.0, device=device)
    pf = res_fwd["probability"][:h, :w].astype(np.float64)
    pr = res_rev["probability"][:h, :w].astype(np.float64)

    out: dict[str, Any] = {
        "fwd_mean": round(float(pf[mask].mean()), 5) if np.any(mask) else 0.0,
        "rev_mean": round(float(pr[mask].mean()), 5) if np.any(mask) else 0.0,
        "fwd_share_050": round(float((pf[mask] >= 0.5).mean()), 5) if np.any(mask) else 0.0,
        "rev_share_050": round(float((pr[mask] >= 0.5).mean()), 5) if np.any(mask) else 0.0,
    }
    if ink is not None and sup is not None and int(sup.sum()) >= 256:
        y = ink[sup].astype(np.uint8)
        n_pos = int(y.sum())
        n_neg = int((y == 0).sum())
        out["sup_px"] = int(sup.sum())
        out["ink_pos_px"] = n_pos
        if n_pos >= 25 and n_neg >= 25:
            sf = pf[sup]
            sr = pr[sup]
            ap_f = float(fw.weighted_average_precision_tied(sf, y))
            ap_r = float(fw.weighted_average_precision_tied(sr, y))
            out["fwd_ap"] = round(ap_f, 5)
            out["rev_ap"] = round(ap_r, 5)
            out["ap_delta_fwd_minus_rev"] = round(ap_f - ap_r, 5)
            out["fwd_ink_mean"] = round(float(sf[y == 1].mean()), 5)
            out["rev_ink_mean"] = round(float(sr[y == 1].mean()), 5)
            out["sign_r3"] = 1 if ap_f >= ap_r else -1
        else:
            out["sign_r3"] = 1 if out["fwd_mean"] >= out["rev_mean"] else -1
    else:
        out["sign_r3"] = 1 if out["fwd_mean"] >= out["rev_mean"] else -1
    return out


def canonicalize_stage1_bank_tarball(
    src_tar: Path,
    dst_dir: Path,
    *,
    segment_recto_signs: dict[str, int],
    scroll_volume_det3d: dict[str, int] | None = None,
    orientation_receipt: dict[str, Any] | None = None,
    dst_tar_name: str = "stage1_compact_bank_det1_20261204.tar.gz",
) -> dict[str, Any]:
    """Stream `src_tar` into a canonicalized `det=+1` signed compact shard bank tarball (<4 GiB FAT32-safe).

    For every shard:
    - Applies verified `recto_normal_sign` (`+1` or `-1`) to `normal_xyz_i8` so `+normal_xyz` points
      strictly out of the physical recto face on 100% of shards.
    - Promotes `normal_unsigned_mask_u8` into `normal_signed_mask_u8` (zeroing unsigned mask) so
      every shard supplies dense signed normal supervision.
    - Persists `handedness_det = np.float32(1.0)` inside every `.npz` shard and updates manifest
      entries with `canonicalized_det1=True`, `handedness_det=1.0`, `recto_normal_sign_applied`.
    """
    t0 = time.monotonic()
    src = Path(src_tar)
    out_dir = Path(dst_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_tar = out_dir / dst_tar_name
    tmp_tar = dst_tar.with_suffix(".tmp.tar.gz")
    vol_dets = dict(scroll_volume_det3d or {})
    source_tar_sha = fw.sha256_file(src)
    firewall = fw.HoldoutFirewall()

    # 1. Read & firewall-validate original manifest BEFORE opening any shard payloads
    with tarfile.open(src, "r:gz") as tf_in:
        man_member = tf_in.extractfile("arm_s_bank_manifest.json")
        if man_member is None:
            raise FileNotFoundError(f"arm_s_bank_manifest.json missing in {src}")
        orig_manifest = json.loads(man_member.read().decode("utf-8"))

    if orig_manifest.get("holdout_manifest_sha256") not in (None, firewall.manifest_sha256):
        raise fw.HoldoutViolationError(
            f"Incoming bank holdout SHA {orig_manifest.get('holdout_manifest_sha256')} != {firewall.manifest_sha256}"
        )
    if bool(orig_manifest.get("all_shards_det1_signed", False)):
        raise ValueError(
            f"Refusing to re-canonicalize already det=+1 signed bank {src} (prevents double normal flip!)"
        )
    allow_gp_lower = bool(orig_manifest.get("allow_gp_lower", True))
    allow_1447 = bool(orig_manifest.get("allow_pherc1447_lower", False))
    for idx, r in enumerate(orig_manifest["records"]):
        raw_p = str(r.get("physical_parent") or r.get("scroll") or "")
        parent = firewall.resolve_physical_parent(raw_p, hf_row_path=r.get("hf_row_path"))
        firewall.assert_not_sealed(parent, context=f"canonicalize record {idx}")
        if str(r.get("split", "train")) == "train":
            z_iv = r.get("z_interval")
            orig_zyx = r.get("crop_origin_zyx")
            if isinstance(z_iv, (list, tuple)) and len(z_iv) == 2:
                z_lo, z_hi = int(z_iv[0]), int(z_iv[1])
            elif isinstance(orig_zyx, (list, tuple)) and len(orig_zyx) >= 1:
                z_lo = int(orig_zyx[0])
                sz = r.get("shape_zyx")
                dz = int(r.get("crop_size") or (sz[0] if isinstance(sz, (list, tuple)) and sz else 256))
                z_hi = z_lo + dz
            elif parent in firewall.gp_volumes:
                raise fw.HoldoutViolationError(f"GP train record {idx} ({parent}) missing L0 z bounds")
            else:
                z_lo, z_hi = 0, 64
            firewall.assert_training_box_allowed(
                raw_p,
                z_lo,
                z_hi,
                volume_id=(str(r["volume_id"]) if r.get("volume_id") is not None else None),
                hf_row_path=r.get("hf_row_path"),
                allow_gp_lower=allow_gp_lower,
                allow_pherc1447_lower=allow_1447,
                halo_voxels=int(r.get("halo_voxels") or 0),
            )

    rec_by_rel: dict[str, dict[str, Any]] = {str(r["rel_shard"]): dict(r) for r in orig_manifest["records"]}
    updated_records: list[dict[str, Any]] = []
    n_signed_shards = 0
    n_flipped_normals = 0

    try:
        with tarfile.open(src, "r:gz") as tf_in, tarfile.open(tmp_tar, "w:gz", compresslevel=1) as tf_out:
            for member in tf_in:
                if member.name == "arm_s_bank_manifest.json":
                    continue
                raw_fh = tf_in.extractfile(member)
                if raw_fh is None:
                    continue
                raw_bytes = raw_fh.read()

                if member.name in rec_by_rel:
                    rec = rec_by_rel[member.name]
                    exp_in_sha = str(rec.get("sha256") or "").lower()
                    if exp_in_sha:
                        got_in_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
                        if got_in_sha != exp_in_sha:
                            raise ValueError(
                                f"Incoming shard SHA-256 mismatch on {member.name}: {got_in_sha[:16]} != {exp_in_sha[:16]}"
                            )
                    if bool(rec.get("canonicalized_det1", False)) or rec.get("recto_normal_sign_applied") is not None:
                        raise ValueError(
                            f"Shard {member.name} already marked canonicalized_det1/signed; refusing double sign!"
                        )
                    seg_key = str(rec.get("segment_id") or rec.get("scroll") or "")
                    scroll = str(rec.get("physical_parent") or rec.get("scroll") or "")
                    if seg_key in segment_recto_signs:
                        sign = int(segment_recto_signs[seg_key])
                    elif scroll in segment_recto_signs:
                        sign = int(segment_recto_signs[scroll])
                    else:
                        raise KeyError(
                            f"No verified recto_normal_sign for shard {member.name} (seg={seg_key!r}, scroll={scroll!r})"
                        )
                    if sign not in (-1, 1):
                        raise ValueError(f"Invalid recto_normal_sign={sign} for {seg_key!r}")
                    if scroll not in vol_dets:
                        raise KeyError(
                            f"Missing explicit volume_det3d for scroll {scroll!r} (refusing silent +1 default)"
                        )
                    vdet = int(vol_dets[scroll])
                    if vdet != 1:
                        raise ValueError(
                            f"Non-+1 volume_det3d={vdet} requires explicit 3D volume reflection re-plan for {scroll}"
                        )

                    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as z:
                        payload = {k: z[k].copy() for k in z.files}
                    if "recto_normal_sign" in payload:
                        raise ValueError(f"Shard payload {member.name} already contains recto_normal_sign!")

                    if "normal_xyz_i8" in payload and sign == -1:
                        # Clip before negation so -128 never overflows int8
                        arr_i8 = np.clip(payload["normal_xyz_i8"].astype(np.int16) * -1, -127, 127).astype(np.int8)
                        payload["normal_xyz_i8"] = arr_i8
                        n_flipped_normals += 1
                    if "normal_unsigned_mask_u8" in payload:
                        if "normal_signed_mask_u8" in payload:
                            payload["normal_signed_mask_u8"] = np.maximum(
                                payload["normal_signed_mask_u8"], payload["normal_unsigned_mask_u8"]
                            )
                        else:
                            payload["normal_signed_mask_u8"] = payload["normal_unsigned_mask_u8"].copy()
                        payload["normal_unsigned_mask_u8"] = np.zeros_like(payload["normal_unsigned_mask_u8"])
                    payload["handedness_det"] = np.float32(1.0)
                    payload["recto_normal_sign"] = np.int8(sign)

                    buf = io.BytesIO()
                    np.savez_compressed(buf, **payload)
                    out_bytes = buf.getvalue()
                    new_sha = hashlib.sha256(out_bytes).hexdigest()

                    rec["bytes"] = len(out_bytes)
                    rec["sha256"] = new_sha
                    rec["handedness_det"] = 1.0
                    rec["canonicalized_det1"] = True
                    rec["recto_normal_sign_applied"] = sign
                    rec["volume_det3d"] = vdet
                    rec["signed_normal_voxels"] = (
                        int((payload["normal_signed_mask_u8"] > 127).sum())
                        if "normal_signed_mask_u8" in payload
                        else 0
                    )
                    updated_records.append(rec)
                    n_signed_shards += 1

                    ti = tarfile.TarInfo(name=member.name)
                    ti.size = len(out_bytes)
                    ti.mtime = int(time.time())
                    tf_out.addfile(ti, io.BytesIO(out_bytes))
                else:
                    # Copy bundled eval/val 2D meshes & labels verbatim
                    ti = tarfile.TarInfo(name=member.name)
                    ti.size = len(raw_bytes)
                    ti.mtime = member.mtime
                    tf_out.addfile(ti, io.BytesIO(raw_bytes))

                if tmp_tar.is_file() and int(tmp_tar.stat().st_size) >= FAT32_SAFE_MAX_BYTES:
                    raise RuntimeError(
                        f"Canonicalized tarball exceeded FAT32 safe limit ({FAT32_SAFE_MAX_BYTES}) during write"
                    )

            # Preserve original manifest ordering
            by_rel_upd = {str(r["rel_shard"]): r for r in updated_records}
            ordered_records = [by_rel_upd[str(r["rel_shard"])] for r in orig_manifest["records"]]
            new_manifest = dict(orig_manifest)
            new_manifest["schema"] = "ka3d_arm_s_shard_bank_v2_1_det1"
            new_manifest["created_utc"] = datetime.now(UTC).isoformat()
            new_manifest["source_tar_sha256"] = source_tar_sha
            new_manifest["all_shards_det1_signed"] = True
            new_manifest["segment_recto_signs"] = {k: int(v) for k, v in sorted(segment_recto_signs.items())}
            new_manifest["scroll_volume_det3d"] = {k: int(v) for k, v in sorted(vol_dets.items())}
            new_manifest["records"] = ordered_records

            man_bytes = json.dumps(new_manifest, indent=2).encode("utf-8")
            man_path = out_dir / "arm_s_bank_manifest.json"
            man_path.write_bytes(man_bytes)
            ti_m = tarfile.TarInfo(name="arm_s_bank_manifest.json")
            ti_m.size = len(man_bytes)
            ti_m.mtime = int(time.time())
            tf_out.addfile(ti_m, io.BytesIO(man_bytes))

        tar_bytes = int(tmp_tar.stat().st_size)
        if tar_bytes >= FAT32_SAFE_MAX_BYTES:
            raise RuntimeError(
                f"Canonicalized tarball size {tar_bytes} bytes exceeds FAT32 safe limit ({FAT32_SAFE_MAX_BYTES})"
            )
        tmp_tar.replace(dst_tar)
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink(missing_ok=True)

    tar_sha = fw.sha256_file(dst_tar)
    man_sha = fw.sha256_file(out_dir / "arm_s_bank_manifest.json")

    if orientation_receipt is not None:
        (out_dir / "ORIENTATION_AUDIT_RECEIPT.json").write_text(
            json.dumps(orientation_receipt, indent=2), encoding="utf-8"
        )

    done = {
        "schema": "stage1_bank_det1_receipt_v1",
        "status": "ALL_STAGE1_BANK_DET1_DONE",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_tar": str(src),
        "source_tar_sha256": source_tar_sha,
        "tar_path": str(dst_tar),
        "tar_bytes": tar_bytes,
        "tar_sha256": tar_sha,
        "manifest_path": str(out_dir / "arm_s_bank_manifest.json"),
        "manifest_sha256": man_sha,
        "holdout_manifest_sha256": orig_manifest.get("holdout_manifest_sha256"),
        "n_shards": n_signed_shards,
        "n_flipped_normal_shards": n_flipped_normals,
        "segment_recto_signs": {k: int(v) for k, v in sorted(segment_recto_signs.items())},
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "ALL_STAGE1_BANK_DET1_DONE").write_text(json.dumps(done, indent=2), encoding="utf-8")
    return done
