"""KA-3D Arm T ("Teacher-in-the-Crop") Known-Answer 3D Benchmark Driver (ZERO training, <= 20 CU).

Runs 100% cube-local 3D ink prediction (`vesuvius_lab.ink3d_arm_t.ArmTPredictor`, raw CT cubes
<= 2.5 mm ONLY, zero external meshes during prediction, strict GP-13-free stock teachers ONLY)
on known-answer awarded passages:
  1. PHerc0846B awarded `alpha-panta` passage (20250804142305, 9.362 um; NOT a GP-13 scroll)
  2. PHerc0211 awarded `crop1711-lines123-v9` passage (20250821151803, 9.362 um; GP-13 lower 2/3,
     z_max <= 9,311 vs z_holdout_min = 12,944 -> >34 mm strictly below top-third holdout!)

Awarded meshes are loaded STRICTLY AFTER 3D volume prediction to project predicted 3D ink volumes
onto the 2D papyrus sheet for unmarked blind-reader panels and quantitative null-control scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from vesuvius_lab import ink3d_arm_t as arm_t
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import surface_growth as sg
from vesuvius_lab import tifxyz

REPO_ROOT = Path(__file__).resolve().parents[2]
GP_HOLDOUT_MANIFEST = REPO_ROOT / "configs" / "gp_top_third_holdout.json"
EXPECTED_GP_MANIFEST_SHA = "5ba6f0d537d8350fec6427261aab3e48bfa7266d66e529fef3427a512f370f50"

# Verified known-answer 3D L0 XYZ ROIs (all strictly below GP-13 holdout!)
KNOWN_ANSWER_TARGETS: dict[str, dict[str, Any]] = {
    "PHerc0846B_apanta": {
        "scroll": "PHerc0846B",
        "volume_id": "20250804142305",
        "pitch_um": 9.362,
        "is_gp_scroll": False,
        "gp_z_holdout_min": None,
        "ct_http_base": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0",
        "mesh_base_url": "https://raw.githubusercontent.com/brkzak/Pherc0846B_submission/daabe53b90654f9aa46e1512bf4bef251fd3975b/input/PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750",
        "ref_ink_url": "https://raw.githubusercontent.com/brkzak/Pherc0846B_submission/daabe53b90654f9aa46e1512bf4bef251fd3975b/output/PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750_reader-v3_raw.tif",
        # Covers yellow (`alpha-panta`) & upper green boxes: X[2800..4400], Y[3000..3512], Z[6450..7090]
        "roi_zyx_start": [6450, 3000, 2800],
        "roi_zyx_size": [640, 512, 1600],
        "anchor_center_xyz": [3814, 3248, 6902],
    },
    "PHerc0211_crop1711": {
        "scroll": "PHerc0211",
        "volume_id": "20250821151803",
        "pitch_um": 9.362,
        "is_gp_scroll": True,
        "gp_z_holdout_min": 12944,
        "ct_http_base": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0",
        "mesh_base_url": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz",
        "ref_ink_url": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/ink-detection/PHerc0211-20261028201525-9.362um-1.2m-113keV-volume-20250821151803-20261019111505-reader-v3-tile384-stride192.tif",
        # Central 640x512x1024 ROI inside crop1711 (z in [8100..8740], >39 mm below z_holdout_min=12944!)
        "roi_zyx_start": [8100, 3450, 2900],
        "roi_zyx_size": [640, 512, 1024],
        "anchor_center_xyz": [3400, 3720, 8420],
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _enforce_top_tier_gpu(require_top_tier: bool) -> dict[str, Any]:
    try:
        import torch
    except ModuleNotFoundError:
        if require_top_tier:
            raise RuntimeError("--require-top-tier-gpu set, but PyTorch is not installed!") from None
        return {"cuda_available": False, "gpu_name": None, "vram_gb": 0.0}

    info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available()), "gpu_name": None, "vram_gb": 0.0}
    if not torch.cuda.is_available():
        if require_top_tier:
            raise RuntimeError("--require-top-tier-gpu set, but CUDA is unavailable!")
        return info
    props = torch.cuda.get_device_properties(0)
    name = str(props.name)
    vram_gb = float(props.total_memory) / (1024.0**3)
    info["gpu_name"] = name
    info["vram_gb"] = round(vram_gb, 2)
    is_top = any(tok in name.upper() for tok in ("A100", "H100", "B200", "BLACKWELL", "RTX PRO 6000", "G4"))
    info["is_top_tier"] = is_top
    if require_top_tier and not is_top:
        raise RuntimeError(f"--require-top-tier-gpu refused non-top-tier GPU {name!r} ({vram_gb:.1f} GB)")
    return info


def _enforce_gp_holdout_bounds(target_spec: dict[str, Any], roi_zyx_start: list[int], roi_zyx_size: list[int]) -> None:
    """Refuse any ROI that touches a GP-13 scroll's reserved highest-z third."""
    if not GP_HOLDOUT_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing GP holdout manifest: {GP_HOLDOUT_MANIFEST}")
    sha = _sha256_file(GP_HOLDOUT_MANIFEST)
    if sha != EXPECTED_GP_MANIFEST_SHA:
        raise RuntimeError(f"GP holdout manifest SHA mismatch: {sha} != {EXPECTED_GP_MANIFEST_SHA}")
    manifest = json.loads(GP_HOLDOUT_MANIFEST.read_text(encoding="utf-8"))
    by_scroll = {v["scroll_id"]: v for v in manifest["volumes"]}
    scroll = str(target_spec["scroll"])
    if scroll in by_scroll:
        cut = int(by_scroll[scroll]["z_holdout_min"])
        z_end = int(roi_zyx_start[0]) + int(roi_zyx_size[0])
        if z_end > cut:
            raise ValueError(
                f"GP HOLDOUT VIOLATION on {scroll}: ROI z_end={z_end} exceeds z_holdout_min={cut}!"
            )


def _ensure_stock_checkpoints(model_names: list[str], ckpt_dir: Path) -> list[Path]:
    """Resolve and SHA-verify stock GP-13-free checkpoints, downloading missing ones from pinned HF URLs."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name in model_names:
        if name not in arm_t.ALLOWED_ARM_T_MODELS:
            raise ValueError(
                f"Unsupported/disallowed Arm T model {name!r}; allowed GP-13-free models: "
                f"{sorted(arm_t.ALLOWED_ARM_T_MODELS)}"
            )
        spec = arm_t.ALLOWED_ARM_T_MODELS[name]
        # Check standard local D:\vesuvius_data\checkpoints path first, then ckpt_dir
        candidates = [
            Path(os.environ.get("VESUVIUS_DATA_DIR", r"D:\vesuvius_data")) / spec["default_rel"],
            ckpt_dir / f"{name}.pth",
        ]
        found: Path | None = None
        for c in candidates:
            if c.is_file():
                arm_t.assert_arm_t_checkpoint_provenance(c)
                found = c
                break
        if found is None:
            dst = ckpt_dir / f"{name}.pth"
            tmp = dst.with_suffix(".pth.part")
            print(f"[Arm T] Downloading pinned stock GP-free teacher {name} from {spec['url']} ...", flush=True)
            urllib.request.urlretrieve(spec["url"], str(tmp))
            tmp.replace(dst)
            arm_t.assert_arm_t_checkpoint_provenance(dst)
            found = dst
        paths.append(found)
    return paths


def _fetch_tifxyz_mesh(mesh_base_url: str, dst_dir: Path) -> tifxyz.Tifxyz:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
        p = dst_dir / fn
        if not p.is_file():
            urllib.request.urlretrieve(f"{mesh_base_url.rstrip('/')}/{fn}", str(p))
    return tifxyz.read_tifxyz(dst_dir)


def _project_3d_volume_onto_mesh(
    pred_3d_zyx: np.ndarray,
    roi_origin_zyx: tuple[int, int, int],
    mesh: tifxyz.Tifxyz,
    *,
    pitch_um: float = 9.362,
    normal_shift_um: float = 0.0,
    slab_offsets_um: tuple[float, ...] = (-16.0, -8.0, 0.0, 8.0, 16.0),
) -> dict[str, Any]:
    """Post-prediction ONLY: sample a predicted 3D probability volume onto the mesh's 2D UV canvas."""
    oz, oy, ox = (int(v) for v in roi_origin_zyx)
    d, h, w = pred_3d_zyx.shape

    # Locate bounding box in mesh grid coordinates overlapping the 3D ROI
    gx, gy, gz, gvalid = mesh.xyz[0], mesh.xyz[1], mesh.xyz[2], mesh.valid
    in_roi = (
        gvalid
        & (gz >= oz) & (gz <= oz + d - 1)
        & (gy >= oy) & (gy <= oy + h - 1)
        & (gx >= ox) & (gx <= ox + w - 1)
    )
    if not np.any(in_roi):
        return {"covered_px": 0, "map_2d": None, "mask_2d": None}

    gr, gc = np.nonzero(in_roi)
    stride = round(mesh.stride)
    r0 = max(0, (int(gr.min()) - 1) * stride)
    r1 = min((mesh.grid_shape[0] - 1) * stride, (int(gr.max()) + 2) * stride)
    c0 = max(0, (int(gc.min()) - 1) * stride)
    c1 = min((mesh.grid_shape[1] - 1) * stride, (int(gc.max()) + 2) * stride)

    patch = tifxyz.pixel_surface(
        mesh,
        (r0, r1),
        (c0, c1),
        normal_convention="row_cross_col",
        pixel_convention="center",
        normal_sign=1,
    )
    pts_xyz = patch.points  # [3, H_p, W_p] (x, y, z)
    nrm_xyz = patch.normals  # [3, H_p, W_p]
    valid = patch.valid

    hp, wp = valid.shape
    best_map = np.zeros((hp, wp), dtype=np.float32)
    any_in = np.zeros((hp, wp), dtype=bool)
    shift_vx = float(normal_shift_um) / float(pitch_um)

    for off_um in slab_offsets_um:
        off_vx = shift_vx + float(off_um) / float(pitch_um)
        px = pts_xyz[0] + off_vx * nrm_xyz[0] - ox
        py = pts_xyz[1] + off_vx * nrm_xyz[1] - oy
        pz = pts_xyz[2] + off_vx * nrm_xyz[2] - oz
        ib = valid & (pz >= 0.0) & (pz <= d - 1.0) & (py >= 0.0) & (py <= h - 1.0) & (px >= 0.0) & (px <= w - 1.0)
        if not np.any(ib):
            continue
        coords = np.stack([pz[ib], py[ib], px[ib]], axis=0).astype(np.float32)
        vals = ndimage.map_coordinates(pred_3d_zyx, coords, order=1, mode="constant", cval=0.0, prefilter=False)
        cur = best_map[ib]
        best_map[ib] = np.maximum(cur, vals.astype(np.float32))
        any_in |= ib

    return {
        "covered_px": int(any_in.sum()),
        "uv_bbox_rc": [r0, r1, c0, c1],
        "map_2d": best_map,
        "mask_2d": any_in,
    }


def _save_linear_grayscale_png(prob_2d: np.ndarray, mask_2d: np.ndarray, dst: Path) -> str:
    arr = np.where(mask_2d, np.clip(prob_2d, 0.0, 1.0) * 255.0, 0.0)
    img = Image.fromarray(np.rint(arr).astype(np.uint8), mode="L")
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)
    return _sha256_file(dst)


def run_ka3d_arm_t_benchmark(
    *,
    work_dir: Path,
    out_tar: Path,
    done_sentinel: Path,
    models: list[str],
    targets: list[str],
    crop_size: int = 256,
    stride: int = 128,
    four_way: bool = True,
    ensemble_mode: str = "mean",
    pad_to_384: bool = False,
    s_stride: int = 4,
    slab_batch_size: int = 16,
    device: str = "cuda",
    require_top_tier_gpu: bool = False,
    synthetic_dry_test: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = _enforce_top_tier_gpu(require_top_tier_gpu and not synthetic_dry_test)

    if synthetic_dry_test:
        # Fast synthetic 3D scroll cube dry-test verifying full pipeline, locality, and tarball output
        class _DummyTeacher:
            def __init__(self) -> None:
                self.pitch_um = 9.362
                self.provenance = [{"model_name": "synthetic_dry_test", "sha256": "0" * 64, "path": "synthetic"}]

            def predict_crop_3d(self, ct_zyx: np.ndarray, *, return_diagnostics: bool = False):
                arm_t.validate_crop_physical_budget(ct_zyx.shape, self.pitch_um)
                frame = arm_t.compute_dominant_sheet_frame(ct_zyx)
                ct_svu, ib = arm_t.resample_cube_to_svu(ct_zyx, frame, device="cpu")
                phi_vu, _coef, _np = arm_t.fit_quadratic_foliation_in_svu(ct_svu, ib)
                sheets, p_th = arm_t.build_foliation_sheets(ct_svu, ib, phi_vu, s_stride=6, min_sheet_area=64)
                probs = [np.full((ct_zyx.shape[1], ct_zyx.shape[2]), 0.5, dtype=np.float32) for _ in sheets]
                valids = [s.valid_vu for s in sheets]
                out = arm_t.splat_sheets_to_cube(
                    sheets, probs, valids, frame, ct_zyx.shape, ct_zyx.shape,
                    ct_svu=ct_svu, papyrus_thresh=p_th, device="cpu",
                )
                if return_diagnostics:
                    return out, {"n_sheets": len(sheets), "det_xyz": frame.det_xyz}
                return out

        dummy = _DummyTeacher()
        loc = arm_t.verify_arm_t_crop_locality(dummy, crop_size=48)  # type: ignore[arg-type]
        if not loc["passed"]:
            raise RuntimeError(f"Dry-test locality failed: {loc}")
        rng = np.random.default_rng(42)
        vol = rng.uniform(20.0, 60.0, size=(64, 64, 64)).astype(np.float32)
        _zz, _yy, xx = np.meshgrid(np.arange(64), np.arange(64), np.arange(64), indexing="ij")
        vol += 140.0 * np.exp(-0.5 * ((xx - 32.0) / 1.5) ** 2).astype(np.float32)
        _pred, roi_diag = arm_t.predict_volume_roi_arm_t(dummy, vol, crop_size=48, stride=24)  # type: ignore[arg-type]
        summary = {
            "schema": "ka3d_arm_t_benchmark_v1",
            "dry_test": True,
            "status": "ALL_KA3D_ARM_T_DONE",
            "created_utc": datetime.now(UTC).isoformat(),
            "locality": loc,
            "roi_diag": roi_diag,
            "wall_seconds": round(time.monotonic() - t0, 2),
        }
        (work_dir / "KA3D_ARM_T_RESULTS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        ckpt_paths = _ensure_stock_checkpoints(models, work_dir / "ckpts")
        predictor = arm_t.ArmTPredictor(
            ckpt_paths,
            device=device,
            pitch_um=9.362,
            four_way=four_way,
            ensemble_mode=ensemble_mode,
            pad_to_384=pad_to_384,
            s_stride=s_stride,
            slab_batch_size=slab_batch_size,
        )
        loc = arm_t.verify_arm_t_crop_locality(predictor, crop_size=64)
        if not loc["passed"]:
            raise RuntimeError(f"Arm T crop locality FAILED: {loc}")

        target_results: dict[str, Any] = {}
        panels_dir = work_dir / "unmarked_panels"
        panels_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(20261202)

        for t_name in targets:
            if t_name not in KNOWN_ANSWER_TARGETS:
                raise ValueError(f"Unknown target {t_name!r}; choose from {sorted(KNOWN_ANSWER_TARGETS)}")
            spec = KNOWN_ANSWER_TARGETS[t_name]
            z0, y0, x0 = (int(v) for v in spec["roi_zyx_start"])
            dz, dy, dx = (int(v) for v in spec["roi_zyx_size"])
            _enforce_gp_holdout_bounds(spec, [z0, y0, x0], [dz, dy, dx])

            print(f"[Arm T] Fetching raw CT ROI {t_name}: Z[{z0}:{z0+dz}] Y[{y0}:{y0+dy}] X[{x0}:{x0+dx}]...", flush=True)
            t_fetch = time.monotonic()
            zarr_reader = sg.HttpZarrReader(spec["ct_http_base"], cache_dir=work_dir / "zarr_cache" / t_name)
            ct_roi = zarr_reader.read((z0, y0, x0), (z0 + dz, y0 + dy, x0 + dx)).astype(np.float32)
            fetch_s = round(time.monotonic() - t_fetch, 2)

            print(f"[Arm T] Running 100% cube-local 3D Arm T ({crop_size}^3 stride {stride}) on {t_name}...", flush=True)
            t_inf = time.monotonic()
            pred_3d, roi_diag = arm_t.predict_volume_roi_arm_t(
                predictor,
                ct_roi,
                crop_size=crop_size,
                stride=stride,
            )
            inf_s = round(time.monotonic() - t_inf, 2)

            # POST-PREDICTION ONLY: fetch awarded mesh strictly after full ROI prediction
            mesh = _fetch_tifxyz_mesh(spec["mesh_base_url"], work_dir / "meshes" / t_name)

            # Z-shuffled null control on a mesh-covered 256^3 sub-ROI (fixes empty-gap center-box bug!)
            sz = min(crop_size, dz)
            sy = min(crop_size, dy)
            sx = min(crop_size, dx)
            cz0, cy0, cx0 = arm_t.select_mesh_covered_subroi_origin(
                (z0, y0, x0),
                (dz, dy, dx),
                (sz, sy, sx),
                mesh,
            )
            sub_ct = ct_roi[cz0 : cz0 + sz, cy0 : cy0 + sy, cx0 : cx0 + sx]
            z_perm = rng.permutation(sz)
            pred_sub_base = predictor.predict_crop_3d(sub_ct)
            pred_z_shuf = predictor.predict_crop_3d(sub_ct[z_perm])
            assert isinstance(pred_sub_base, np.ndarray) and isinstance(pred_z_shuf, np.ndarray)

            proj_base = _project_3d_volume_onto_mesh(
                pred_3d, (z0, y0, x0), mesh, pitch_um=float(spec["pitch_um"]), normal_shift_um=0.0
            )
            proj_disp = _project_3d_volume_onto_mesh(
                pred_3d, (z0, y0, x0), mesh, pitch_um=float(spec["pitch_um"]), normal_shift_um=48.0
            )
            proj_sub_base = _project_3d_volume_onto_mesh(
                pred_sub_base,
                (z0 + cz0, y0 + cy0, x0 + cx0),
                mesh,
                pitch_um=float(spec["pitch_um"]),
                normal_shift_um=0.0,
            )
            proj_z_shuf = _project_3d_volume_onto_mesh(
                pred_z_shuf,
                (z0 + cz0, y0 + cy0, x0 + cx0),
                mesh,
                pitch_um=float(spec["pitch_um"]),
                normal_shift_um=0.0,
            )

            panel_sha = None
            base_stats: dict[str, Any] = {"covered_px": proj_base["covered_px"]}
            if proj_base["map_2d"] is not None and proj_base["mask_2d"] is not None:
                m_base = proj_base["mask_2d"]
                p_base = proj_base["map_2d"]
                panel_path = panels_dir / f"{t_name}_arm_t_2d_projection.png"
                panel_sha = _save_linear_grayscale_png(p_base, m_base, panel_path)
                base_vals = p_base[m_base]
                disp_vals = (
                    proj_disp["map_2d"][proj_disp["mask_2d"]]
                    if proj_disp["map_2d"] is not None and proj_disp["mask_2d"] is not None
                    else np.array([], dtype=np.float32)
                )
                sub_shuf_cov = int(proj_z_shuf["covered_px"])
                sub_base_mean: float | None = None
                shuf_mean: float | None = None
                sub_ratio: float | None = None
                if (
                    sub_shuf_cov >= 10_000
                    and proj_z_shuf["map_2d"] is not None
                    and proj_z_shuf["mask_2d"] is not None
                    and proj_sub_base["map_2d"] is not None
                    and proj_sub_base["mask_2d"] is not None
                    and proj_sub_base["map_2d"].shape == proj_z_shuf["map_2d"].shape
                ):
                    inter_m = proj_sub_base["mask_2d"] & proj_z_shuf["mask_2d"]
                    if int(inter_m.sum()) >= 10_000:
                        sub_base_mean = float(proj_sub_base["map_2d"][inter_m].mean())
                        shuf_mean = float(proj_z_shuf["map_2d"][inter_m].mean())
                        sub_ratio = round(sub_base_mean / max(shuf_mean, 1e-6), 3)
                base_mean = float(base_vals.mean()) if base_vals.size else 0.0
                disp_mean = float(disp_vals.mean()) if disp_vals.size else 0.0
                base_stats.update(
                    {
                        "uv_bbox_rc": proj_base["uv_bbox_rc"],
                        "panel_png": str(panel_path.name),
                        "panel_sha256": panel_sha,
                        "mean_prob": round(base_mean, 6),
                        "p95_prob": round(float(np.percentile(base_vals, 95)), 6) if base_vals.size else 0.0,
                        "max_prob": round(float(base_vals.max()), 6) if base_vals.size else 0.0,
                        "share_ge_05": round(float((base_vals >= 0.5).mean()), 6) if base_vals.size else 0.0,
                        "displaced_48um_mean": round(disp_mean, 6),
                        "displaced_48um_share_ge_05": round(float((disp_vals >= 0.5).mean()), 6)
                        if disp_vals.size
                        else 0.0,
                        "base_over_displaced_ratio": round(base_mean / max(disp_mean, 1e-6), 3),
                        "z_shuffled_subroi_origin_zyx": [z0 + cz0, y0 + cy0, x0 + cx0],
                        "z_shuffled_covered_px": sub_shuf_cov,
                        "subroi_unshuffled_mean": round(sub_base_mean, 6) if sub_base_mean is not None else None,
                        "z_shuffled_mean": round(shuf_mean, 6) if shuf_mean is not None else None,
                        "base_over_z_shuffled_ratio": sub_ratio,
                    }
                )

                # Reference-detector agreement score against published surface reader-v3 map (clearly labeled!)
                if spec.get("ref_ink_url"):
                    try:
                        ref_path = work_dir / "meshes" / t_name / "ref_reader_v3.tif"
                        if not ref_path.is_file():
                            urllib.request.urlretrieve(spec["ref_ink_url"], str(ref_path))
                        import tifffile

                        ref_img = tifffile.imread(str(ref_path)).astype(np.float32)
                        if ref_img.max() > 1.5:
                            ref_img = ref_img / 255.0
                        r0, r1, c0, c1 = proj_base["uv_bbox_rc"]
                        if ref_img.shape[0] >= r1 and ref_img.shape[1] >= c1:
                            ref_sub = ref_img[r0:r1, c0:c1]
                            ref_bin = (ref_sub[m_base] >= 0.5).astype(np.uint8)
                            if 0 < int(ref_bin.sum()) < int(ref_bin.size):
                                sc = fw.score_3d_ink_predictions(p_base[m_base], ref_bin, pixel_um=float(spec["pitch_um"]))
                                disp_ap = None
                                disp_r = None
                                if proj_disp["map_2d"] is not None and proj_disp["mask_2d"] is not None:
                                    m_disp = m_base & proj_disp["mask_2d"]
                                    if int(m_disp.sum()) > 100:
                                        db = (ref_sub[m_disp] >= 0.5).astype(np.uint8)
                                        if 0 < int(db.sum()) < int(db.size):
                                            sc_d = fw.score_3d_ink_predictions(
                                                proj_disp["map_2d"][m_disp], db, pixel_um=float(spec["pitch_um"])
                                            )
                                            disp_ap = sc_d["weighted_ap"]
                                            disp_r = round(float(np.corrcoef(proj_disp["map_2d"][m_disp], ref_sub[m_disp])[0, 1]), 4)
                                base_stats["ref_reader_v3_agreement"] = {
                                    "note": "Agreement with published 2D surface reader-v3 map (>=0.5 binarized); reference proxy, NOT independent human pixel truth.",
                                    "weighted_ap": sc["weighted_ap"],
                                    "prevalence": sc["weighted_prevalence"],
                                    "ap_lift_over_constant": sc["ap_lift_over_constant"],
                                    "dice_at_05": sc["dice"],
                                    "pearson_r": round(float(np.corrcoef(p_base[m_base], ref_sub[m_base])[0, 1]), 4),
                                    "displaced_48um_weighted_ap": disp_ap,
                                    "displaced_48um_pearson_r": disp_r,
                                }
                    except (OSError, ValueError, RuntimeError) as exc:
                        base_stats["ref_reader_v3_agreement_error"] = str(exc)

            target_results[t_name] = {
                "scroll": spec["scroll"],
                "volume_id": spec["volume_id"],
                "roi_zyx_start": [z0, y0, x0],
                "roi_zyx_size": [dz, dy, dx],
                "gp_z_holdout_min": spec["gp_z_holdout_min"],
                "fetch_seconds": fetch_s,
                "inference_seconds": inf_s,
                "roi_diag": roi_diag,
                "surface_projection": base_stats,
            }

        summary = {
            "schema": "ka3d_arm_t_benchmark_v1",
            "dry_test": False,
            "status": "ALL_KA3D_ARM_T_DONE",
            "created_utc": datetime.now(UTC).isoformat(),
            "gpu_info": gpu_info,
            "gp_holdout_manifest_sha256": EXPECTED_GP_MANIFEST_SHA,
            "teacher_provenance": predictor.provenance,
            "config": {
                "crop_size": crop_size,
                "stride": stride,
                "four_way": four_way,
                "ensemble_mode": ensemble_mode,
                "pad_to_384": pad_to_384,
                "s_stride": s_stride,
                "slab_batch_size": slab_batch_size,
            },
            "locality": loc,
            "targets": target_results,
            "wall_seconds": round(time.monotonic() - t0, 2),
        }
        (work_dir / "KA3D_ARM_T_RESULTS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Package receipts + unmarked projected panels (never giant raw zarr caches or ckpts)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(work_dir / "KA3D_ARM_T_RESULTS.json", arcname="KA3D_ARM_T_RESULTS.json")
        panels_dir = work_dir / "unmarked_panels"
        if panels_dir.is_dir():
            for p in sorted(panels_dir.glob("*.png")):
                tf.add(p, arcname=f"unmarked_panels/{p.name}")

    tar_sha = _sha256_file(out_tar)
    done_payload = {
        "status": "ALL_KA3D_ARM_T_DONE",
        "tar_path": str(out_tar),
        "tar_sha256": tar_sha,
        "tar_bytes": int(out_tar.stat().st_size),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    done_sentinel.parent.mkdir(parents=True, exist_ok=True)
    done_sentinel.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
    return done_payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="KA-3D Arm T Teacher-in-the-Crop Known-Answer Benchmark")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/ka3d_arm_t"))
    ap.add_argument("--out-tar", type=Path, default=Path("/content/ka3d_arm_t_results.tar.gz"))
    ap.add_argument("--done-sentinel", type=Path, default=Path("/content/ALL_KA3D_ARM_T_DONE"))
    ap.add_argument("--models", type=str, default="reader-v3,reader-v4")
    ap.add_argument("--targets", type=str, default="PHerc0846B_apanta,PHerc0211_crop1711")
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--two-way", action="store_true", help="Use 2-way det=+1 polarity instead of 4-way")
    ap.add_argument("--ensemble-mode", choices=("mean", "gmean", "max"), default="mean")
    ap.add_argument("--pad-to-384", action="store_true")
    ap.add_argument("--s-stride", type=int, default=4)
    ap.add_argument("--slab-batch-size", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--require-top-tier-gpu", action="store_true")
    ap.add_argument("--dry-test", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_test:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            res = run_ka3d_arm_t_benchmark(
                work_dir=td_p / "work",
                out_tar=td_p / "ka3d_arm_t_dry.tar.gz",
                done_sentinel=td_p / "DONE",
                models=[],
                targets=[],
                synthetic_dry_test=True,
                device="cpu",
            )
            print(json.dumps({"dry_test": "PASS", **res}, indent=2))
        return 0

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    res = run_ka3d_arm_t_benchmark(
        work_dir=args.work_dir,
        out_tar=args.out_tar,
        done_sentinel=args.done_sentinel,
        models=models,
        targets=targets,
        crop_size=args.crop_size,
        stride=args.stride,
        four_way=not args.two_way,
        ensemble_mode=args.ensemble_mode,
        pad_to_384=args.pad_to_384,
        s_stride=args.s_stride,
        slab_batch_size=args.slab_batch_size,
        device=args.device,
        require_top_tier_gpu=args.require_top_tier_gpu,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
