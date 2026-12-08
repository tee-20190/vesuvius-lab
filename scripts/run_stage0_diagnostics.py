"""Stage-0 0-CU Falsification Diagnostics & Control Panel Freeze (`2026-12-03`).

Executes all Phase B CONVERGED_GO Stage-0 checks at 0.00 GPU CU:
1. Control Panel Registration & SHA-256 Freeze (`PHerc0846B` 6-letter APANTA, `PHerc0306B` 15-letter
   published N. Bodill reading `ΤΟΔΙΑΥΤΟΑΙΡΕΤΟΝ`, `PHerc0211_crop1711` fused-verso GP stress panel,
   and >=20 spatially distinct negative/blank/wrong-face control windows).
2. `S0-RENDERER`: Crop-legal `<=256^3` (ZERO 384 padding, Paul-cleared `reader-v3` + `reader-v4` ONLY)
   sharpness & grey-floor falsification on `PHerc0846B_apanta` and `PHerc0211_crop1711` (measuring
   stroke width vs <=15 px gate, blank grey floor vs <=0.12 gate, recto AP, +48 um drop, -d spill,
   and matched `covered_px >= 10,000` `z_shuffled` ratio).
3. `S0-POLARITY`: 3D structure-tensor fiber orientation recto/verso classification (`30-60 um` skins)
   stratified by local inter-wrap spacing `T_local < 12 vx` vs `>= 12 vx` on `PHerc0846B_apanta`,
   `PHerc0211_crop1711`, and `PHerc0257` lower-2/3 (`Z <= 97 < 12,549`).
4. `S0-1203`: `PHerc1203` `2.403 um` <-> `9.362 um` registration check strictly `>= 288` slices below
   `z_holdout_min = 12,651` (PASS <= 1.5 native vx residual vs pre-declared synthetic-degradation fallback).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage

from vesuvius_lab import ink3d_arm_t as arm_t
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_physics as phys
from vesuvius_lab import surface_growth as sg
from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr

DATA_ROOT = Path(r"D:\vesuvius_data")
DEFAULT_KEYS_DIR = DATA_ROOT / "keys" / "stage0_3d_ink_controls_20261203"
DEFAULT_OUT_DIR = DATA_ROOT / "outputs" / "stage0_20261203"
DEFAULT_CACHE_DIR = DATA_ROOT / "cache" / "stage0_20261203"

# Published PHerc0306B line-1 reading (Prodigle team First Letters 2025, reading by N. Bodill, CC BY-NC 4.0)
# Coordinates in mm on 20261028110559-w074own_touchup_V5Rc (8.640 um -> K = 115.741 px/mm, rows 2300:2760)
PHERC0306B_LINE1_K_PX_PER_MM = 115.741
PHERC0306B_LINE1_ROW_RANGE = (2300, 2760)
PHERC0306B_LINE1_LETTERS: tuple[tuple[str, float, float], ...] = (
    ("Τ", -11.7, -9.5),
    ("Ο", -9.5, -7.4),
    ("Δ", -7.4, -4.0),
    ("Ι", -4.0, -2.9),
    ("Α", -2.9, -1.3),
    ("Υ", -1.3, 2.4),
    ("Τ", 2.4, 4.4),
    ("Ο", 4.4, 6.7),
    ("Α", 6.7, 9.3),
    ("Ι", 9.3, 11.1),
    ("Ρ", 11.1, 12.9),
    ("Ε", 12.9, 14.9),
    ("Τ", 14.9, 17.7),
    ("Ο", 17.7, 19.8),
    ("Ν", 19.8, 22.5),
)

PHERC0211_SPEC: dict[str, Any] = {
    "scroll": "PHerc0211",
    "volume_id": "20250821151803",
    "segment": "20261028201525-crop1711-lines123-v9",
    "pitch_um": 9.362,
    "z_holdout_min": 12944,
    "ct_http_base": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0",
    "mesh_dir": DATA_ROOT / "cache" / "ka3d_known_answers" / "pherc0211_crop1711",
    "ref_ink_url": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/ink-detection/PHerc0211-20261028201525-9.362um-1.2m-113keV-volume-20250821151803-20261019111505-reader-v3-tile384-stride192.tif",
    "roi_zyx_start": (8100, 3450, 2900),
    "roi_zyx_size": (640, 512, 1024),
    "cube_origin_zyx": (8258, 3450, 3083),
}

PHERC0846B_SPEC: dict[str, Any] = {
    "scroll": "PHerc0846B",
    "volume_id": "20250804142305",
    "pitch_um": 9.362,
    "ct_http_base": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0",
    "zarr_cache": DATA_ROOT / "cache" / "ka3d_arm_t_smoke" / "zarr_0846b",
    "award_root": DATA_ROOT / "cache" / "pherc0846b-awarded-20261124",
    "cube_origin_zyx": (6774, 3120, 3686),
    "uv_bbox_rc": (1000, 1300, 2700, 3020),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _read_tif_f32(path: Path) -> np.ndarray:
    """Read a 2D reference TIFF into float32, falling back to Pillow for LZW/Deflate without imagecodecs."""
    try:
        arr = tifffile.imread(path).astype(np.float32)
    except ValueError:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            arr = np.asarray(im, dtype=np.float32)
    if arr.max() > 1.5:
        arr /= 255.0
    return arr


def _download_with_sha(url: str, dst: Path, expected_sha: str | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and (expected_sha is None or _sha256_file(dst).lower() == expected_sha.lower()):
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, str(tmp))
    if expected_sha is not None:
        got = _sha256_file(tmp).lower()
        if got != expected_sha.lower():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA mismatch downloading {url}: got {got}, expected {expected_sha}")
    tmp.replace(dst)
    return dst


def freeze_stage0_control_panels(keys_dir: Path, *, force_refreeze: bool = False) -> dict[str, Any]:
    """Register and SHA-256 freeze certified positive (6-letter 0846B, 15-letter 0306B) + 0211 + >=24 negative panels.

    Idempotent by default: if a frozen manifest already exists in `keys_dir` and `force_refreeze=False`,
    verifies its child key SHA-256 digests and returns it unchanged without mutating timestamps or hashes.
    """
    keys_dir.mkdir(parents=True, exist_ok=True)
    firewall = fw.HoldoutFirewall()
    manifest_path = keys_dir / "STAGE0_CONTROL_PANELS_MANIFEST.json"
    k0306_path = keys_dir / "PHerc0306B_line1_key.json"

    if not force_refreeze and manifest_path.is_file() and k0306_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        exp_306 = existing.get("positive_reading_panels", {}).get("PHerc0306B_line1", {}).get("key_sha256")
        if exp_306 and _sha256_file(k0306_path) != exp_306:
            raise RuntimeError(
                f"Frozen PHerc0306B key SHA mismatch in {k0306_path}; pass --force-refreeze to regenerate."
            )
        existing["manifest_path"] = str(manifest_path)
        existing["manifest_sha256"] = _sha256_file(manifest_path)
        existing["reused_existing_freeze"] = True
        return existing

    # 1. PHerc0846B existing certified key (15 certain letters incl. 6-letter APANTA engineering control)
    k0846_src = DATA_ROOT / "keys" / "reader-pack-v2" / "PHerc0846B.json"
    if not k0846_src.is_file():
        raise FileNotFoundError(f"Missing PHerc0846B certified key: {k0846_src}")
    k0846_sha = _sha256_file(k0846_src)

    # 2. Register PHerc0306B line-1 15-consecutive-letter key (ΤΟΔΙΑΥΤΟΑΙΡΕΤΟΝ)
    r0, r1 = PHERC0306B_LINE1_ROW_RANGE
    groups_306 = []
    for pos_idx, (ch, u0_mm, u1_mm) in enumerate(PHERC0306B_LINE1_LETTERS, start=1):
        c0 = int((u0_mm + 36.0) * PHERC0306B_LINE1_K_PX_PER_MM)
        c1 = int((u1_mm + 36.0) * PHERC0306B_LINE1_K_PX_PER_MM)
        groups_306.append(
            {
                "position": pos_idx,
                "text": ch,
                "u_mm_range": [u0_mm, u1_mm],
                "box_px": [r0, c0, r1, c1],
                "vertical_flip_display": True,
                "certain": True,
            }
        )
    k0306_payload = {
        "format": "vesuvius-lab stage0 certified 10+-letter control key",
        "scroll": "PHerc0306B",
        "volume_id": "20250521133212",
        "segment": "20261028110559-w074own_touchup_V5Rc",
        "pixel_size_um": 8.640,
        "surface_shape_hw": [4540, 7360],
        "consecutive_letters_text": "".join(ch for ch, _, _ in PHERC0306B_LINE1_LETTERS),
        "n_consecutive_letters": len(PHERC0306B_LINE1_LETTERS),
        "blind_to_teachers": ["reader-v3", "reader-v4", "dinovol_v2_ps8_with_paris4_352500"],
        "excluded_from_all_training": "PHerc0306B" in fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS,
        "provenance": (
            "Published First Letters 2025 reading by N. Bodill on Prodigle team PHerc0306B line 1 "
            "(CC BY-NC 4.0, TO DIAUTO AIRETON), exact millimeter bounds from cached letter_bench.py "
            "(K=115.741 px/mm, rows 2300:2760, u_offset=+36 mm)."
        ),
        "letters": groups_306,
        "frozen_utc": datetime.now(UTC).isoformat(),
    }
    k0306_path.write_text(json.dumps(k0306_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    k0306_sha = _sha256_file(k0306_path)

    # 3. Deterministic >=24 spatially distinct negative/blank/wrong-face control windows
    neg_windows: list[dict[str, Any]] = []
    # 12 spatially distinct PHerc0257 lower-2/3 verified blank windows (strictly z_hi <= 12581 - 32 = 12549)
    for wi in range(12):
        z_lo = 9400 + wi * 240
        z_hi = z_lo + 192
        firewall.assert_training_box_allowed("PHerc0257", z_lo, z_hi, volume_id="20250821151750", allow_gp_lower=True)
        neg_windows.append(
            {
                "id": f"neg_0257_blank_{wi:02d}",
                "scroll": "PHerc0257",
                "volume_id": "20250821151750",
                "category": "verified_intact_blank_sheet",
                "z_interval": [z_lo, z_hi],
            }
        )
    # 6 PHerc0846B blank surround + reversed-normal wrong-face controls
    for wi, (r_s, c_s, cat) in enumerate(
        [
            (200, 200, "blank_surround"),
            (200, 4800, "blank_surround"),
            (5000, 400, "blank_surround"),
            (1000, 2700, "reversed_normal_wrong_face"),
            (1500, 2700, "reversed_normal_wrong_face"),
            (3250, 2925, "reversed_normal_wrong_face"),
        ]
    ):
        neg_windows.append(
            {
                "id": f"neg_0846b_{wi:02d}_{cat}",
                "scroll": "PHerc0846B",
                "volume_id": "20250804142305",
                "category": cat,
                "uv_origin_rc": [r_s, c_s],
                "window_px": 256,
            }
        )
    # 6 spatially distinct PHerc0211_crop1711 wrong-face & displaced (+48/-48/-28 um) controls (strictly z < 12912)
    for wi, (shift_um, z_iv, cat) in enumerate(
        [
            (-48.0, [8100, 8356], "wrong_face_minus48um_win1"),
            (-28.0, [8100, 8356], "wrong_face_minus28um_win1"),
            (48.0, [8100, 8356], "displaced_plus48um_win1"),
            (-48.0, [8420, 8676], "wrong_face_minus48um_win2"),
            (-28.0, [8420, 8676], "wrong_face_minus28um_win2"),
            (48.0, [8420, 8676], "displaced_plus48um_win2"),
        ]
    ):
        neg_windows.append(
            {
                "id": f"neg_0211_{wi:02d}_{cat}",
                "scroll": "PHerc0211",
                "volume_id": "20250821151803",
                "category": cat,
                "normal_shift_um": shift_um,
                "z_interval": z_iv,
            }
        )

    manifest = {
        "schema": "stage0_control_panels_manifest_v1",
        "frozen_utc": datetime.now(UTC).isoformat(),
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "whole_scroll_exclusions": sorted(fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS),
        "positive_reading_panels": {
            "PHerc0846B_apanta": {
                "scroll": "PHerc0846B",
                "pitch_um": 9.362,
                "key_path": str(k0846_src),
                "key_sha256": k0846_sha,
                "target_reading": "ΑΠΑΝΤΑ",
                "n_letters_primary": 6,
                "n_letters_total_keyed": 15,
            },
            "PHerc0306B_line1": {
                "scroll": "PHerc0306B",
                "pitch_um": 8.640,
                "key_path": str(k0306_path),
                "key_sha256": k0306_sha,
                "target_reading": "ΤΟΔΙΑΥΤΟΑΙΡΕΤΟΝ",
                "n_letters_primary": 15,
                "role": "certified_10plus_letter_native_blind_reading_panel",
            },
        },
        "fused_verso_stress_panel": {
            "PHerc0211_crop1711": {
                "scroll": "PHerc0211",
                "volume_id": PHERC0211_SPEC["volume_id"],
                "segment": PHERC0211_SPEC["segment"],
                "pitch_um": 9.362,
                "cube_origin_zyx": list(PHERC0211_SPEC["cube_origin_zyx"]),
                "z_interval": [8100, 8740],
                "z_holdout_min": 12944,
                "margin_below_cut_vx": 12944 - 8740,
                "role": "fused_verso_localization_and_spill_stress_panel",
            }
        },
        "negative_control_windows": neg_windows,
        "n_negative_windows": len(neg_windows),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = _sha256_file(manifest_path)
    manifest["reused_existing_freeze"] = False
    return manifest


def _project_3d_onto_mesh(
    prob_3d: np.ndarray,
    roi_start_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    uv_bbox_rc: tuple[int, int, int, int],
    *,
    normal_shift_um: float = 0.0,
    slab_offsets_um: tuple[float, ...] = (-16.0, -8.0, 0.0, 8.0, 16.0),
    pitch_um: float = 9.362,
) -> tuple[np.ndarray, np.ndarray]:
    r0, r1, c0, c1 = uv_bbox_rc
    patch = tifxyz.pixel_surface(
        mesh, (r0, r1), (c0, c1), normal_convention="row_cross_col", pixel_convention="center", normal_sign=1
    )
    pts, nrm, valid = patch.points, patch.normals, patch.valid
    oz, oy, ox = (float(v) for v in roi_start_zyx)
    d, h, w = prob_3d.shape
    out = np.zeros(valid.shape, dtype=np.float32)
    cov = np.zeros(valid.shape, dtype=bool)
    for off_um in slab_offsets_um:
        sh_vx = (float(normal_shift_um) + float(off_um)) / float(pitch_um)
        x = pts[0] + sh_vx * nrm[0] - ox
        y = pts[1] + sh_vx * nrm[1] - oy
        z = pts[2] + sh_vx * nrm[2] - oz
        in_b = valid & (z >= 0) & (z <= d - 1) & (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
        if not np.any(in_b):
            continue
        coords = np.stack([z[in_b], y[in_b], x[in_b]], axis=0).astype(np.float32)
        vals = ndimage.map_coordinates(prob_3d, coords, order=1, mode="constant", cval=0.0, prefilter=False)
        cur = np.zeros(valid.shape, dtype=np.float32)
        cur[in_b] = vals
        out = np.maximum(out, cur)
        cov |= in_b
    return out, cov


def _measure_stroke_width_px(prob_2d: np.ndarray, mask: np.ndarray, thr: float) -> float | None:
    """Estimate median foreground stroke width via 2 * Euclidean distance transform on local ridge maxima."""
    fg = mask & (prob_2d >= float(thr))
    if int(fg.sum()) < 25:
        return None
    dist = ndimage.distance_transform_edt(fg)
    # Ridge pixels are local maxima of distance transform inside foreground
    dil = ndimage.maximum_filter(dist, size=3)
    ridges = fg & (dist >= dil - 1e-6) & (dist >= 1.0)
    vals = dist[ridges] if int(ridges.sum()) >= 10 else dist[fg]
    if vals.size == 0:
        return None
    return float(2.0 * np.median(vals))


def _best_f1_threshold(scores: np.ndarray, y_bin: np.ndarray) -> tuple[float, float]:
    best_f = 0.0
    best_t = 0.5
    for thr in np.linspace(0.05, 0.85, 33):
        p = scores >= thr
        tp = float((p & y_bin).sum())
        fp = float((p & ~y_bin).sum())
        fn = float((~p & y_bin).sum())
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
        if f1 > best_f:
            best_f = f1
            best_t = float(thr)
    return best_f, best_t


def evaluate_blank_floor_gate(
    prob_2d: np.ndarray,
    cov_mask: np.ndarray,
    ref_crop: np.ndarray,
    *,
    blank_ref_max: float = 0.15,
    floor_limit: float = 0.12,
) -> dict[str, Any]:
    """Evaluate the blank-papyrus grey-floor gate; strictly fails closed when blank_pixels == 0."""
    prob = np.asarray(prob_2d, dtype=np.float32)
    cov = np.asarray(cov_mask, dtype=bool)
    ref = np.asarray(ref_crop, dtype=np.float32)
    blank_m = cov & (ref < float(blank_ref_max))
    blank_pixels = int(blank_m.sum())
    if blank_pixels == 0:
        return {
            "blank_pixels": 0,
            "blank_median_floor": None,
            "blank_mean_floor": None,
            "passes_floor_le_012": False,
        }
    blank_vals = prob[blank_m]
    blank_med = float(np.median(blank_vals))
    blank_mean = float(blank_vals.mean())
    passes = bool(math.isfinite(blank_med) and blank_med <= float(floor_limit))
    return {
        "blank_pixels": blank_pixels,
        "blank_median_floor": blank_med,
        "blank_mean_floor": blank_mean,
        "passes_floor_le_012": passes,
    }


def _find_uv_bbox_for_cube(mesh: tifxyz.Tifxyz, cube_origin_zyx: tuple[int, int, int], cube_size: int) -> tuple[int, int, int, int]:
    z0, y0, x0 = cube_origin_zyx
    mx, my, mz = mesh.xyz[0], mesh.xyz[1], mesh.xyz[2]
    in_c = (
        mesh.valid
        & (mz >= z0)
        & (mz < z0 + cube_size)
        & (my >= y0)
        & (my < y0 + cube_size)
        & (mx >= x0)
        & (mx < x0 + cube_size)
    )
    rs, cs = np.nonzero(in_c)
    if rs.size == 0:
        raise RuntimeError(f"No mesh nodes inside cube {cube_origin_zyx} size={cube_size}")
    st = float(mesh.stride)
    pix_h, pix_w = mesh.pixel_shape
    r0 = max(0, math.floor(rs.min() * st))
    r1 = min(pix_h, math.ceil((rs.max() + 1) * st))
    c0 = max(0, math.floor(cs.min() * st))
    c1 = min(pix_w, math.ceil((cs.max() + 1) * st))
    return r0, r1, c0, c1


def run_s0_renderer_on_target(
    target_name: str,
    ct_256: np.ndarray,
    cube_origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    ref_img_full: np.ndarray,
    uv_bbox_rc: tuple[int, int, int, int],
    teachers: list[tuple[str, dict[str, Any]]],
    out_dir: Path,
    *,
    pitch_um: float = 9.362,
    s_stride_base: int = 4,
    run_s1_narrow: bool = False,
) -> dict[str, Any]:
    """Run strictly blind, CT-only crop-legal <=256^3 S0-RENDERER ablation using cleared reader-v3 & reader-v4 ONLY.

    Zero awarded-mesh coordinates are used during sheet detection, scoring, or splatting; the evaluation
    mesh is sampled ONLY after the blind 3D probability volume is complete.
    """
    import torch

    if not teachers:
        raise RuntimeError("run_s0_renderer_on_target requires at least one verified $150K teacher")

    t0 = time.monotonic()
    fw.HoldoutFirewall().assert_inference_crop_legal(ct_256.shape, pitch_um)
    cube_size = int(ct_256.shape[0])
    r0, r1, c0, c1 = uv_bbox_rc
    ref_crop = ref_img_full[r0:r1, c0:c1]

    s_step_base = 1 if run_s1_narrow else max(1, int(s_stride_base))
    shape_svu = (cube_size, cube_size, cube_size)

    def _infer_all_sheets_blind(ct_vol: np.ndarray) -> tuple[Any, np.ndarray, list[Any], float, list[np.ndarray], np.ndarray]:
        frame_i = arm_t.compute_dominant_sheet_frame(ct_vol)
        ct_svu_i, ib_i = arm_t.resample_cube_to_svu(ct_vol, frame_i, shape_svu=shape_svu, device="cpu")
        phi_i, _, _ = arm_t.fit_quadratic_foliation_in_svu(ct_svu_i, ib_i)
        sheets_i, pth_i = arm_t.build_foliation_sheets(
            ct_svu_i, ib_i, phi_i, s_stride=s_step_base, min_sheet_area=800
        )
        slabs_i, valids_i = [], []
        for sh in sheets_i:
            sl, vl = arm_t.sample_sheet_slab(ct_vol, frame_i, sh, shape_svu, depth=17, device="cpu")
            slabs_i.append(sl)
            valids_i.append(vl)
        n_m = len(teachers)
        n_s = len(slabs_i)
        raw_i = np.zeros((n_m, n_s, 4, cube_size, cube_size), dtype=np.float32)
        with torch.no_grad():
            for s_i, slab in enumerate(slabs_i):
                oriented = arm_t.build_det1_oriented_slabs(slab, four_way=True)
                xs = [
                    vr.normalize_robust_torch(torch.as_tensor(arr, dtype=torch.float32)).unsqueeze(0)
                    for _, arr, _ in oriented
                ]
                xb = torch.stack(xs, dim=0)
                for m_i, (_, tdict) in enumerate(teachers):
                    probs = torch.sigmoid(tdict["model"](xb).float())[:, 0].cpu().numpy()
                    for o_i, (_, _, unf) in enumerate(oriented):
                        raw_i[m_i, s_i, o_i] = unf(probs[o_i])
        return frame_i, ct_svu_i, sheets_i, pth_i, valids_i, raw_i

    frame, ct_svu, all_sheets, papyrus_thresh, valids, raw = _infer_all_sheets_blind(ct_256)

    # Matched blind Z-shuffled null using the EXACT SAME teacher ensemble and sheet stride!
    rng = np.random.default_rng(20261203)
    ct_shuf = ct_256[rng.permutation(cube_size)]
    shuf_frame, shuf_svu, shuf_sheets, shuf_pth, shuf_valids, raw_shuf = _infer_all_sheets_blind(ct_shuf)

    def _combine_and_splat(
        raw_arr: np.ndarray,
        sheets_list: list[Any],
        valids_list: list[np.ndarray],
        frame_obj: Any,
        svu_arr: np.ndarray,
        pth_val: float,
        ens_mode: str,
        ori_mode: str,
        stride_mult: int,
        sigma: float,
        rad: int,
    ) -> tuple[np.ndarray, int]:
        if raw_arr.shape[1] == 0 or not sheets_list:
            return np.zeros(ct_256.shape, dtype=np.float32), 0
        if ens_mode == "mean":
            ens = raw_arr.mean(axis=0)
        else:
            ens = np.exp(np.mean(np.log(np.clip(raw_arr, 1e-6, 1.0)), axis=0))

        if ori_mode == "max4":
            comb = ens.max(axis=1)
        elif ori_mode == "polarity_contrast":
            comb = np.maximum(np.abs(ens[:, 0] - ens[:, 1]), np.abs(ens[:, 2] - ens[:, 3]))
        else:
            opp = {0: 1, 1: 0, 2: 3, 3: 2}
            comb = np.zeros((ens.shape[0], cube_size, cube_size), dtype=np.float32)
            for si in range(ens.shape[0]):
                means = [float(ens[si, o][valids_list[si]].mean()) if np.any(valids_list[si]) else 0.0 for o in range(4)]
                ob = int(np.argmax(means))
                comb[si] = np.maximum(0.0, ens[si, ob] - ens[si, opp[ob]])

        idx = list(range(0, len(sheets_list), max(1, stride_mult)))
        if not idx:
            return np.zeros(ct_256.shape, dtype=np.float32), 0
        vol = arm_t.splat_sheets_to_cube(
            [sheets_list[i] for i in idx],
            [np.where(valids_list[i], comb[i], 0.0).astype(np.float32) for i in idx],
            [valids_list[i] for i in idx],
            frame_obj,
            ct_256.shape,
            shape_svu,
            ct_svu=svu_arr,
            papyrus_thresh=pth_val,
            splat_sigma_vx=sigma,
            splat_radius_vx=rad,
            blend_mode="weighted_mean",
            device="cpu",
        )
        return vol, len(idx)

    def _eval_arm(name: str, ens_mode: str, ori_mode: str, stride_mult: int, sigma: float, rad: int, save_png: bool) -> dict[str, Any]:
        pred_3d, n_used = _combine_and_splat(
            raw, all_sheets, valids, frame, ct_svu, papyrus_thresh, ens_mode, ori_mode, stride_mult, sigma, rad
        )
        pred_shuf_3d, n_shuf_used = _combine_and_splat(
            raw_shuf, shuf_sheets, shuf_valids, shuf_frame, shuf_svu, shuf_pth, ens_mode, ori_mode, stride_mult, sigma, rad
        )

        # Sample blind 3D prediction onto evaluation mesh + spatial negative shifts ONLY AFTER inference
        p0, cov0 = _project_3d_onto_mesh(pred_3d, cube_origin_zyx, mesh, uv_bbox_rc, normal_shift_um=0.0, pitch_um=pitch_um)
        p48, cov48 = _project_3d_onto_mesh(pred_3d, cube_origin_zyx, mesh, uv_bbox_rc, normal_shift_um=48.0, pitch_um=pitch_um)
        pm28, covm28 = _project_3d_onto_mesh(pred_3d, cube_origin_zyx, mesh, uv_bbox_rc, normal_shift_um=-28.0, pitch_um=pitch_um)
        pm48, covm48 = _project_3d_onto_mesh(pred_3d, cube_origin_zyx, mesh, uv_bbox_rc, normal_shift_um=-48.0, pitch_um=pitch_um)

        p_shuf, cov_shuf = _project_3d_onto_mesh(pred_shuf_3d, cube_origin_zyx, mesh, uv_bbox_rc, normal_shift_um=0.0, pitch_um=pitch_um)
        shuf_cov_px = int(cov_shuf.sum())
        shuf_mean = float(p_shuf[cov_shuf].mean()) if (n_shuf_used > 0 and shuf_cov_px >= 10_000) else None
        shuf_collapsed = bool(n_shuf_used == 0 or shuf_cov_px < 10_000 or shuf_mean is None or shuf_mean <= 1e-6)

        y_bin = ref_crop[cov0] >= 0.5
        s0 = p0[cov0]
        ap0 = fw.weighted_average_precision_tied(s0, y_bin.astype(np.float32))
        prev = float(y_bin.mean()) if y_bin.size else 0.0

        # Pre-registered label-free stroke-width evaluation (ZERO label threshold fitting!)
        w_025 = _measure_stroke_width_px(p0, cov0, 0.25)
        w_050 = _measure_stroke_width_px(p0, cov0, 0.50)
        p90_thr = float(np.percentile(s0, 90.0)) if s0.size else 0.5
        w_p90 = _measure_stroke_width_px(p0, cov0, p90_thr) if p90_thr > 1e-6 else None
        primary_fixed_thr = 0.50 if ori_mode == "max4" else 0.25
        primary_w = w_050 if ori_mode == "max4" else w_025
        width_thr_source = f"fixed_{primary_fixed_thr:.2f}"
        if primary_w is None and w_p90 is not None:
            primary_w = w_p90
            width_thr_source = "label_free_p90"
        ref_w = _measure_stroke_width_px(ref_crop, cov0, 0.5)

        # Secondary diagnostic only (NOT used for pass/fail gates!)
        oracle_f1, oracle_thr = (
            _best_f1_threshold(s0, y_bin) if y_bin.size and 0 < int(y_bin.sum()) < int(y_bin.size) else (0.0, 0.5)
        )

        blank_gate = evaluate_blank_floor_gate(p0, cov0, ref_crop)
        blank_med = blank_gate["blank_median_floor"]
        blank_mean = blank_gate["blank_mean_floor"]
        ap48 = fw.weighted_average_precision_tied(p48[cov48], (ref_crop[cov48] >= 0.5).astype(np.float32)) if np.any(cov48) else None
        spill_m28_mean = float(pm28[covm28].mean()) if np.any(covm28) else 0.0
        spill_m48_mean = float(pm48[covm48].mean()) if np.any(covm48) else 0.0
        disp_p48_mean = float(p48[cov48].mean()) if np.any(cov48) else 0.0
        base_mean = float(s0.mean()) if s0.size else 0.0

        png_out = None
        if save_png:
            png_p = out_dir / f"s0_renderer_{target_name}_{name}.png"
            u8 = np.clip(np.rint(p0 * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8, mode="L").save(png_p)
            png_out = str(png_p)

        return {
            "arm": name,
            "blind_ct_only_inference": True,
            "s_stride_eff": s_step_base * max(1, stride_mult),
            "n_sheets_used": n_used,
            "n_shuf_sheets_used": n_shuf_used,
            "covered_px": int(cov0.sum()),
            "prevalence": round(prev, 4),
            "recto_ap": round(float(ap0), 4) if ap0 is not None else None,
            "disp_plus48um_ap": round(float(ap48), 4) if ap48 is not None else None,
            "ap_drop_48um": round(float(ap0 - ap48), 4) if (ap0 is not None and ap48 is not None) else None,
            "width_thr_source": width_thr_source,
            "median_stroke_width_px": round(primary_w, 2) if primary_w is not None else None,
            "stroke_width_px_fixed_025": round(w_025, 2) if w_025 is not None else None,
            "stroke_width_px_fixed_050": round(w_050, 2) if w_050 is not None else None,
            "stroke_width_px_label_free_p90": round(w_p90, 2) if w_p90 is not None else None,
            "ref_stroke_width_px": round(ref_w, 2) if ref_w is not None else None,
            "oracle_best_f1_diagnostic": round(oracle_f1, 4),
            "oracle_best_thr_diagnostic": round(oracle_thr, 3),
            "blank_pixels": blank_gate["blank_pixels"],
            "blank_median_floor": round(blank_med, 4) if blank_med is not None else None,
            "blank_mean_floor": round(blank_mean, 4) if blank_mean is not None else None,
            "base_mean": round(base_mean, 4),
            "wrong_face_m28um_mean": round(spill_m28_mean, 4),
            "wrong_face_m48um_mean": round(spill_m48_mean, 4),
            "displaced_p48um_mean": round(disp_p48_mean, 4),
            "wrong_face_m28_ratio": round(spill_m28_mean / max(base_mean, 1e-6), 3),
            "z_shuffled_covered_px": shuf_cov_px,
            "z_shuffled_mean": round(shuf_mean, 4) if shuf_mean is not None else None,
            "z_shuffled_collapsed": shuf_collapsed,
            "base_over_z_shuffled_ratio": (
                round(base_mean / shuf_mean, 3) if (not shuf_collapsed and shuf_mean is not None) else None
            ),
            "passes_width_le_15px": bool(primary_w is not None and primary_w <= 15.0),
            "passes_floor_le_012": bool(blank_gate["passes_floor_le_012"]),
            "png": png_out,
        }

    stride_4_mult = max(1, 4 // s_step_base)
    stride_2_mult = max(1, 2 // s_step_base)
    s_tag = f"s{s_step_base * stride_2_mult}"
    arms = [
        _eval_arm("legacy_max4_s4_r3", "mean", "max4", stride_4_mult, 1.6, 3, True),
        _eval_arm(f"branch_b_pol_contrast_gmean_{s_tag}_r2", "gmean", "polarity_contrast", stride_2_mult, 1.0, 2, True),
        _eval_arm(f"branch_b_sheet_dom_gmean_{s_tag}_r2", "gmean", "sheet_dominant_polarity", stride_2_mult, 1.0, 2, True),
    ]
    if s_step_base == 1:
        arms.append(_eval_arm("branch_b_pol_contrast_gmean_s1_r2", "gmean", "polarity_contrast", 1, 1.0, 2, True))

    return {
        "target": target_name,
        "blind_ct_only_inference": True,
        "cube_origin_zyx": list(cube_origin_zyx),
        "uv_bbox_rc": list(uv_bbox_rc),
        "teachers": [t[0] for t in teachers],
        "n_all_blind_sheets": len(all_sheets),
        "n_shuf_blind_sheets": len(shuf_sheets),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "arms": arms,
    }


def score_polarity_stratum(
    vals: list[float] | np.ndarray,
    *,
    fixed_sign: float | None = None,
    tie_eps: float = 1e-6,
) -> dict[str, Any]:
    """Score polarity consistency with exact tie abstention and fixed-sign evaluation (zero-discrimination -> 0.0)."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "n_pos": 0,
            "n_neg": 0,
            "n_ties": 0,
            "n_decided": 0,
            "fixed_sign_used": fixed_sign,
            "acc_fixed_sign": None,
            "acc_on_decided": None,
            "uncalibrated_best_sign_acc": None,
            "mean_delta": None,
        }
    n_pos = int(np.sum(arr > float(tie_eps)))
    n_neg = int(np.sum(arr < -float(tie_eps)))
    n_ties = int(arr.size - n_pos - n_neg)
    n_decided = n_pos + n_neg
    use_sign = float(fixed_sign) if fixed_sign is not None else (1.0 if float(np.sum(arr)) >= 0.0 else -1.0)
    n_aligned = n_pos if use_sign > 0.0 else n_neg
    acc_fixed = float(n_aligned) / float(arr.size)
    acc_decided = (float(n_aligned) / float(n_decided)) if n_decided > 0 else 0.0
    uncal_best = float(max(n_pos, n_neg)) / float(arr.size)
    return {
        "n": int(arr.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_ties": n_ties,
        "n_decided": n_decided,
        "fixed_sign_used": 1.0 if use_sign > 0.0 else -1.0,
        "acc_fixed_sign": round(acc_fixed, 4),
        "acc_on_decided": round(acc_decided, 4),
        "uncalibrated_best_sign_acc": round(uncal_best, 4),
        "mean_delta": round(float(arr.mean()), 5),
    }


def run_s0_polarity_on_cube(
    target_name: str,
    ct_zyx: np.ndarray,
    cube_origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    *,
    pitch_um: float = 9.362,
    sample_stride_nodes: int = 2,
    fixed_sign: float | None = None,
) -> dict[str, Any]:
    """S0-POLARITY: 3D structure-tensor fiber orientation recto/verso test stratified by T_local < 12 vs >= 12 vx.

    In papyrus sheets, recto horizontal fibers run circumferentially (`e_theta = n x e_z`) whereas
    verso vertical fibers run axially (`e_z`). At each known mesh point, we measure the smallest
    structure-tensor eigenvector (fiber axis `v_fiber`) in `30-60 um` (`3-6 vx`) skins on `+n` vs `-n`
    and compare circumferential-minus-axial alignment (`score = |v_f . e_theta|^2 - |v_f . e_z|^2`)
    between both sides, stratified by local inter-wrap peak spacing `T_local` along the normal ray.
    """
    ct_norm = phys.normalize_ct_cube(ct_zyx.astype(np.float32))
    # Compute 3D gradient structure tensor at fiber scale (~1.5 vx gradient, ~3.5 vx integration)
    gz = ndimage.gaussian_filter(ct_norm, sigma=1.2, order=(1, 0, 0))
    gy = ndimage.gaussian_filter(ct_norm, sigma=1.2, order=(0, 1, 0))
    gx = ndimage.gaussian_filter(ct_norm, sigma=1.2, order=(0, 0, 1))
    rho = 3.0
    jzz = ndimage.gaussian_filter(gz * gz, sigma=rho)
    jyy = ndimage.gaussian_filter(gy * gy, sigma=rho)
    jxx = ndimage.gaussian_filter(gx * gx, sigma=rho)
    jzy = ndimage.gaussian_filter(gz * gy, sigma=rho)
    jzx = ndimage.gaussian_filter(gz * gx, sigma=rho)
    jyx = ndimage.gaussian_filter(gy * gx, sigma=rho)

    z0, y0, x0 = (float(v) for v in cube_origin_zyx)
    d, h, w = ct_zyx.shape
    t_row, t_col, valid_n = tifxyz.node_tangents(mesh.xyz, mesh.valid)
    raw_n = np.cross(t_row, t_col, axis=0)
    n_len = np.linalg.norm(raw_n, axis=0)
    good = valid_n & (n_len > 1e-8)

    mx, my, mz = mesh.xyz[0], mesh.xyz[1], mesh.xyz[2]
    in_c = (
        good
        & (mz >= z0 + 14)
        & (mz < z0 + d - 14)
        & (my >= y0 + 14)
        & (my < y0 + h - 14)
        & (mx >= x0 + 14)
        & (mx < x0 + w - 14)
    )
    rs, cs = np.nonzero(in_c)
    step = max(1, int(sample_stride_nodes))
    rs = rs[::step]
    cs = cs[::step]

    diffs_dense: list[float] = []
    diffs_sep: list[float] = []
    t_locals: list[float] = []
    skin_offs = (3.5, 4.5, 5.5)  # ~33-52 um (inside 30-60 um skin)

    for r_i, c_i in zip(rs, cs, strict=True):
        pz = float(mz[r_i, c_i]) - z0
        py = float(my[r_i, c_i]) - y0
        px = float(mx[r_i, c_i]) - x0
        n_xyz = raw_n[:, r_i, c_i].astype(np.float64) / float(n_len[r_i, c_i])
        n_zyx = np.array([n_xyz[2], n_xyz[1], n_xyz[0]], dtype=np.float64)

        # Measure local inter-wrap spacing T_local along +/- normal ray [4..22] vx
        ray_t = np.arange(-22, 23, 1, dtype=np.float64)
        rz = np.clip(np.rint(pz + ray_t * n_zyx[0]).astype(int), 0, d - 1)
        ry = np.clip(np.rint(py + ray_t * n_zyx[1]).astype(int), 0, h - 1)
        rx = np.clip(np.rint(px + ray_t * n_zyx[2]).astype(int), 0, w - 1)
        prof = ct_zyx[rz, ry, rx]
        # Find nearest neighboring papyrus peak on + or - side (distance >= 5 vx from center idx=22)
        t_pos = 22.0
        for off in range(5, 22):
            if prof[22 + off] > 75.0 and prof[22 + off] >= prof[22 + off - 1] and prof[22 + off] >= prof[22 + off + 1]:
                t_pos = float(off)
                break
        t_neg = 22.0
        for off in range(5, 22):
            if prof[22 - off] > 75.0 and prof[22 - off] >= prof[22 - off - 1] and prof[22 - off] >= prof[22 - off + 1]:
                t_neg = float(off)
                break
        t_loc = min(t_pos, t_neg)
        t_locals.append(t_loc)

        # Tangent frame: e_z = (1, 0, 0) in zyx projected orthogonal to n_zyx; e_theta = n_zyx x e_z
        ez = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ez_t = ez - float(np.dot(ez, n_zyx)) * n_zyx
        if float(np.linalg.norm(ez_t)) < 0.15:
            continue
        ez_t /= float(np.linalg.norm(ez_t))
        e_theta = np.cross(n_zyx, ez_t)
        e_theta /= max(float(np.linalg.norm(e_theta)), 1e-8)

        def _side_fiber_score(
            sign: float,
            _pz: float = pz,
            _py: float = py,
            _px: float = px,
            _n: np.ndarray = n_zyx,
            _et: np.ndarray = e_theta,
            _ez: np.ndarray = ez_t,
        ) -> float:
            vals = []
            for off in skin_offs:
                iz = int(np.clip(round(_pz + sign * off * _n[0]), 0, d - 1))
                iy = int(np.clip(round(_py + sign * off * _n[1]), 0, h - 1))
                ix = int(np.clip(round(_px + sign * off * _n[2]), 0, w - 1))
                mat = np.array(
                    [
                        [jzz[iz, iy, ix], jzy[iz, iy, ix], jzx[iz, iy, ix]],
                        [jzy[iz, iy, ix], jyy[iz, iy, ix], jyx[iz, iy, ix]],
                        [jzx[iz, iy, ix], jyx[iz, iy, ix], jxx[iz, iy, ix]],
                    ],
                    dtype=np.float64,
                )
                _, evecs = np.linalg.eigh(mat)
                v_fiber = evecs[:, 0]  # smallest-variation eigenvector = fiber direction
                vals.append(float(np.dot(v_fiber, _et) ** 2 - np.dot(v_fiber, _ez) ** 2))
            return float(np.mean(vals))

        delta = _side_fiber_score(+1.0) - _side_fiber_score(-1.0)
        if t_loc < 12.0:
            diffs_dense.append(delta)
        else:
            diffs_sep.append(delta)

    all_vals = diffs_dense + diffs_sep
    res_all = score_polarity_stratum(all_vals, fixed_sign=fixed_sign)
    use_sign = res_all["fixed_sign_used"]
    res_dense = score_polarity_stratum(diffs_dense, fixed_sign=use_sign)
    res_sep = score_polarity_stratum(diffs_sep, fixed_sign=use_sign)
    return {
        "target": target_name,
        "n_nodes_evaluated": len(all_vals),
        "fixed_sign_used": use_sign,
        "t_local_median_vx": round(float(np.median(t_locals)), 2) if t_locals else None,
        "overall": res_all,
        "dense_T_lt_12vx": res_dense,
        "separated_T_ge_12vx": res_sep,
    }


def run_s0_1203_registration_check(cache_dir: Path) -> dict[str, Any]:
    """S0-1203: Check PHerc1203 2.403 um <-> 9.362 um transform availability & residual strictly < 12,363."""
    firewall = fw.HoldoutFirewall()
    spec_1203 = firewall.gp_volumes["PHerc1203"]
    z_cut = spec_1203.z_holdout_min  # 12651
    safe_z_max = z_cut - 288  # 12363 (S0-FIREWALL requirement: >=288 slices below cut)

    # Check if coarse or fine 2.4 -> 9.362 transform JSON exists in public S3 PHerc1203 metadata
    meta_url = "https://vesuvius-challenge-open-data.s3.amazonaws.com/metadata.min.json"
    meta_path = cache_dir / "metadata.min.json"
    try:
        _download_with_sha(meta_url, meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # Search for PHerc1203 volume/transform entries
        p1203_vols = []
        samples = meta.get("samples") if isinstance(meta, dict) else meta
        if isinstance(samples, dict):
            s_obj = samples.get("PHerc1203") or {}
            p1203_vols = list((s_obj.get("volumes") or {}).keys()) if isinstance(s_obj.get("volumes"), dict) else []
        elif isinstance(samples, list):
            for item in samples:
                if isinstance(item, dict) and item.get("id") == "PHerc1203":
                    p1203_vols = [v.get("id") for v in (item.get("volumes") or []) if isinstance(v, dict)]
        # Also inspect audited gp_top_third_holdout.json for PHerc1203 rescan metadata
        raw_1203 = next((v for v in firewall.raw_manifest["volumes"] if v["scroll_id"] == "PHerc1203"), {})
        rescan_env = raw_1203.get("rescan_l0_z_envelope") or [7819, 11918]
        env_margin = z_cut - int(rescan_env[1])
        return {
            "scroll": "PHerc1203",
            "status": "METADATA_ONLY_NO_PUBLISHED_3D_TRANSFORM_FALLBACK",
            "transform_search_executed": False,
            "z_holdout_min": z_cut,
            "safe_z_max_288_moat": safe_z_max,
            "audited_2p4um_envelope_l0": rescan_env,
            "slices_below_cut": env_margin,
            "envelope_passes_288_moat": bool(env_margin >= 288),
            "published_volumes_seen": p1203_vols,
            "fine_3d_transform_verified": False,
            "decision": (
                "FALLBACK_CALIBRATED_SYNTHETIC_AND_PARIS4_0846A: PHerc1203 2.4 um envelope [7819, 11918] "
                f"is safely {env_margin} slices below cut ({z_cut}), but no sub-voxel <=1.5 vx 3D affine/nonrigid "
                "registration file is published locally (metadata check only; no 3D transform search run); "
                "defer paired PHerc1203 fine-edge fit until registered and use calibrated MTF/NPS degradation + "
                "Paris4/Frag1/0846A in Stage 1."
            ),
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return {
            "scroll": "PHerc1203",
            "status": "METADATA_ONLY_NO_PUBLISHED_3D_TRANSFORM_FALLBACK",
            "transform_search_executed": False,
            "z_holdout_min": z_cut,
            "error": str(exc),
            "fine_3d_transform_verified": False,
            "decision": "FALLBACK_CALIBRATED_SYNTHETIC_AND_PARIS4_0846A",
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keys-dir", type=Path, default=DEFAULT_KEYS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--skip-download-r4", action="store_true")
    ap.add_argument("--s-stride-base", type=int, default=4, help="Base blind foliation sheet stride (default: 4)")
    ap.add_argument("--include-s1", action="store_true", help="Include full-cube s_stride=1 narrow pass (slower on CPU)")
    ap.add_argument("--force-refreeze", action="store_true", help="Overwrite an existing frozen control-panels manifest")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    print("[Stage-0] 1/4 Freezing certified control panels (0846B, 0306B 15-letter, 0211, >=24 negatives)...", flush=True)
    ctrl_manifest = freeze_stage0_control_panels(args.keys_dir, force_refreeze=args.force_refreeze)
    print(
        f"  Frozen manifest SHA: {ctrl_manifest['manifest_sha256'][:16]} "
        f"(n_neg={ctrl_manifest['n_negative_windows']}, reused={ctrl_manifest.get('reused_existing_freeze')})",
        flush=True,
    )

    # Load Paul-cleared stock teachers ONLY (reader-v3 + reader-v4)
    r3_path = DATA_ROOT / vr.READER_V3_RELPATH
    r4_path = DATA_ROOT / vr.READER_V4_RELPATH
    if not args.skip_download_r4 and not r4_path.is_file():
        print(f"[Stage-0] Fetching Paul-cleared reader-v4.pth into {r4_path} (~138 MB on D:)...", flush=True)
        _download_with_sha(vr.READER_V4_URL, r4_path, expected_sha=vr.READER_V4_SHA256)

    teacher_paths = [p for p in (r3_path, r4_path) if p.is_file()]
    teachers = []
    for p in teacher_paths:
        mname, sha = arm_t.assert_arm_t_checkpoint_provenance(p, allow_unverified_third_party=False)
        teachers.append((mname, vr.load_flat_model(p, expected_sha256=sha, device="cpu")))
    if not teachers:
        raise RuntimeError(
            f"No verified $150K teachers found at {r3_path} or {r4_path}; cannot run Stage-0 diagnostics."
        )
    print(f"  Loaded cleared $150K teachers: {[t[0] for t in teachers]}", flush=True)

    # Load PHerc0846B cached 256^3 cube + awarded mesh + reference reader-v3 map
    print("[Stage-0] 2/4 Running blind CT-only S0-RENDERER + S0-POLARITY on PHerc0846B_apanta (0 GPU CU)...", flush=True)
    zr_0846 = sg.HttpZarrReader(PHERC0846B_SPEC["ct_http_base"], cache_dir=PHERC0846B_SPEC["zarr_cache"])
    o8 = PHERC0846B_SPEC["cube_origin_zyx"]
    ct_0846 = zr_0846.read(o8, tuple(v + 256 for v in o8)).astype(np.float32)
    mesh_0846_dir = next((PHERC0846B_SPEC["award_root"] / "input").iterdir())
    mesh_0846 = tifxyz.read_tifxyz(mesh_0846_dir)
    ref_0846_path = min((PHERC0846B_SPEC["award_root"] / "output").glob("*.tif*"))
    ref_0846 = _read_tif_f32(ref_0846_path)

    s0_rend_0846 = run_s0_renderer_on_target(
        "PHerc0846B_apanta",
        ct_0846,
        o8,
        mesh_0846,
        ref_0846,
        PHERC0846B_SPEC["uv_bbox_rc"],
        teachers,
        args.out_dir,
        pitch_um=9.362,
        s_stride_base=args.s_stride_base,
        run_s1_narrow=args.include_s1,
    )
    # Calibrate fixed physical sign convention strictly on PHerc0846B anchor, then reuse identically on 0211 & 0257!
    s0_pol_0846 = run_s0_polarity_on_cube("PHerc0846B_apanta", ct_0846, o8, mesh_0846, pitch_um=9.362, fixed_sign=None)
    cal_sign = s0_pol_0846["fixed_sign_used"]

    # Fetch 1 frozen legal 256^3 cube on PHerc0211_crop1711 (z < 12,912)
    print("[Stage-0] 3/4 Fetching frozen legal 256^3 PHerc0211_crop1711 cube (z < 12912) + S0-RENDERER + S0-POLARITY...", flush=True)
    mesh_0211 = tifxyz.read_tifxyz(PHERC0211_SPEC["mesh_dir"])
    o211 = tuple(int(v) for v in PHERC0211_SPEC["cube_origin_zyx"])
    if o211[0] + 256 > PHERC0211_SPEC["z_holdout_min"] - fw.SAFETY_MOAT_VOXELS:
        raise fw.HoldoutViolationError(f"Frozen PHerc0211 cube {o211} crosses 32-vx safety moat!")
    zr_0211 = sg.HttpZarrReader(PHERC0211_SPEC["ct_http_base"], cache_dir=args.cache_dir / "zarr_0211")
    ct_0211 = zr_0211.read(o211, tuple(v + 256 for v in o211)).astype(np.float32)
    ref_0211_path = _download_with_sha(PHERC0211_SPEC["ref_ink_url"], args.cache_dir / "ref_0211_reader_v3.tif")
    ref_0211 = _read_tif_f32(ref_0211_path)
    uv_0211 = _find_uv_bbox_for_cube(mesh_0211, o211, 256)

    s0_rend_0211 = run_s0_renderer_on_target(
        "PHerc0211_crop1711",
        ct_0211,
        o211,
        mesh_0211,
        ref_0211,
        uv_0211,
        teachers,
        args.out_dir,
        pitch_um=9.362,
        s_stride_base=args.s_stride_base,
        run_s1_narrow=False,
    )
    s0_pol_0211 = run_s0_polarity_on_cube(
        "PHerc0211_crop1711", ct_0211, o211, mesh_0211, pitch_um=9.362, fixed_sign=cal_sign
    )

    # S0-POLARITY on cached PHerc0257 lower-2/3 blank sheet (strictly z_hi <= 12549)
    s0_pol_0257: dict[str, Any] = {"target": "PHerc0257_lower23", "skipped": True}
    executed_neg_controls: list[dict[str, Any]] = [
        {"scroll": "PHerc0846B", "control": "blank_surround_in_cube", "executed": True},
        {"scroll": "PHerc0846B", "control": "wrong_face_m28um_in_cube", "executed": True},
        {"scroll": "PHerc0846B", "control": "wrong_face_m48um_in_cube", "executed": True},
        {"scroll": "PHerc0846B", "control": "displaced_p48um_in_cube", "executed": True},
        {"scroll": "PHerc0211", "control": "blank_surround_in_cube", "executed": True},
        {"scroll": "PHerc0211", "control": "wrong_face_m28um_in_cube", "executed": True},
        {"scroll": "PHerc0211", "control": "wrong_face_m48um_in_cube", "executed": True},
        {"scroll": "PHerc0211", "control": "displaced_p48um_in_cube", "executed": True},
    ]
    mesh_0257_candidates = sorted(
        (DATA_ROOT / "outputs" / "w13a_twin_1shot_20261130").glob("**/ca03*/meta.json")
    )
    if not mesh_0257_candidates:
        mesh_0257_candidates = sorted(DATA_ROOT.glob("outputs/**/PHerc0257*ca03*/meta.json"))
    if mesh_0257_candidates:
        m257 = tifxyz.read_tifxyz(mesh_0257_candidates[0].parent)
        safe_mask = m257.valid & (m257.xyz[2] >= 9600) & (m257.xyz[2] <= 12549 - 140)
        if int(safe_mask.sum()) >= 16:
            mz_med = round(float(np.median(m257.xyz[2][safe_mask]))) - 128
            my_med = round(float(np.median(m257.xyz[1][safe_mask]))) - 128
            mx_med = round(float(np.median(m257.xyz[0][safe_mask]))) - 128
            fw.HoldoutFirewall().assert_training_box_allowed("PHerc0257", mz_med, mz_med + 256, allow_gp_lower=True)
            zr_0257 = sg.HttpZarrReader(
                "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0",
                cache_dir=args.cache_dir / "zarr_0257",
            )
            ct_0257 = zr_0257.read((mz_med, my_med, mx_med), (mz_med + 256, my_med + 256, mx_med + 256)).astype(np.float32)
            s0_pol_0257 = run_s0_polarity_on_cube(
                "PHerc0257_lower23", ct_0257, (mz_med, my_med, mx_med), m257, pitch_um=9.362, fixed_sign=cal_sign
            )
            executed_neg_controls.append(
                {
                    "scroll": "PHerc0257",
                    "control": "lower23_blank_sheet_polarity_probe",
                    "z_interval": [mz_med, mz_med + 256],
                    "executed": True,
                }
            )

    print("[Stage-0] 4/4 Running S0-1203 check & writing STAGE0_DIAGNOSTICS_RECEIPT.json...", flush=True)
    s0_1203 = run_s0_1203_registration_check(args.cache_dir)

    # Pre-declared Phase B branch evaluations (consistent 0.85 / 0.75 / <0.70 gates!)
    pol_0846_acc = s0_pol_0846["overall"]["acc_fixed_sign"] or 0.0
    pol_0211_dense_acc = s0_pol_0211["dense_T_lt_12vx"]["acc_fixed_sign"]
    passes_0846b = bool(pol_0846_acc >= 0.85)
    passes_0211_dense = bool(pol_0211_dense_acc is not None and pol_0211_dense_acc >= 0.75)
    hard_face_gate_forbidden = bool(
        pol_0846_acc < 0.70 or pol_0211_dense_acc is None or pol_0211_dense_acc < 0.70
    )
    if passes_0846b and passes_0211_dense:
        pol_branch = "STRUCTURE_TENSOR_PRIOR_VALIDATED"
    elif hard_face_gate_forbidden:
        pol_branch = "LEARNED_RESOLVABILITY_AND_ABSTENTION_ONLY (hard structure-tensor face gate forbidden)"
    else:
        pol_branch = "AMBIGUOUS_SOFT_PRIOR_ONLY (below 0.85/0.75 validation threshold)"

    receipt = {
        "schema": "stage0_diagnostics_receipt_v2",
        "created_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "gpu_cu_spent": 0.0,
        "control_panels_manifest": {
            "path": ctrl_manifest["manifest_path"],
            "sha256": ctrl_manifest["manifest_sha256"],
            "registered_negative_windows": ctrl_manifest["n_negative_windows"],
            "executed_negative_controls_count": len(executed_neg_controls),
            "executed_negative_controls": executed_neg_controls,
            "note": (
                "All 24 spatial negative windows are frozen in STAGE0_CONTROL_PANELS_MANIFEST.json for Stage-1 "
                "student evaluation; Stage-0 executed the in-cube spatial negative probes listed above."
            ),
        },
        "s0_renderer": {
            "PHerc0846B_apanta": s0_rend_0846,
            "PHerc0211_crop1711": s0_rend_0211,
        },
        "s0_polarity": {
            "calibrated_fixed_sign": cal_sign,
            "PHerc0846B_apanta": s0_pol_0846,
            "PHerc0211_crop1711": s0_pol_0211,
            "PHerc0257_lower23": s0_pol_0257,
            "passes_0846b_ge_85": passes_0846b,
            "passes_0211_dense_ge_75": passes_0211_dense,
            "hard_face_gate_forbidden": hard_face_gate_forbidden,
            "phase_b_polarity_branch": pol_branch,
        },
        "s0_1203": s0_1203,
    }
    receipt_path = args.out_dir / "STAGE0_DIAGNOSTICS_RECEIPT.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DONE: {receipt_path} (SHA={_sha256_file(receipt_path)[:16]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
