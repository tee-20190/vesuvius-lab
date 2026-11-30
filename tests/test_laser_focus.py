"""Unit and integration tests for Wave-10 Laser-Focus rendering fixes, CT micro-topography, fusion & blind symmetry."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from scipy import ndimage

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import fast_blind as fb
from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr


def _load_script(rel_path: str, module_name: str):
    script_path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mem_volume(data: np.ndarray) -> cs.ChunkedVolume:
    """Wrap an in-memory 3D uint8 array as a real ``cs.ChunkedVolume`` (single chunk)."""
    arr = np.ascontiguousarray(data, dtype=np.uint8)
    raw = arr.tobytes()
    spec = cs.ArraySpec(shape=tuple(int(v) for v in arr.shape), chunks=tuple(int(v) for v in arr.shape))
    return cs.ChunkedVolume(spec, fetch=lambda idx: raw if idx == (0, 0, 0) else None)


def _write_tifxyz_dir(folder: Path, mesh: tifxyz.Tifxyz) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    tifxyz.write_float_tiff(folder / "x.tif", mesh.xyz[0])
    tifxyz.write_float_tiff(folder / "y.tif", mesh.xyz[1])
    tifxyz.write_float_tiff(folder / "z.tif", mesh.xyz[2])
    (folder / "meta.json").write_text(
        json.dumps({"format": "tifxyz", "scale": [1.0 / mesh.stride, 1.0 / mesh.stride], "uuid": "synthetic_plane"}),
        encoding="utf-8",
    )


def _make_tilted_plane_mesh(
    grid_h: int,
    grid_w: int,
    *,
    stride: int = 4,
    angle_deg: float = 0.0,
    origin_zyx: tuple[float, float, float] = (64.0, 64.0, 24.0),
    z_down_sign: float = -1.0,
) -> tifxyz.Tifxyz:
    """Build a flat mesh lying in the (z, y) plane at x=const with configurable in-plane tilt.

    When ``angle_deg=0`` and ``z_down_sign=-1`` (matching PHerc0846B awarded Greek), increasing
    mesh ``row`` moves along ``-z`` (so ``dz/drow < 0`` and ``convention='neg_z_down'`` gives ``0°``).
    """
    rr, cc = np.meshgrid(
        np.arange(grid_h, dtype=np.float32) * stride,
        np.arange(grid_w, dtype=np.float32) * stride,
        indexing="ij",
    )
    rad = np.deg2rad(float(angle_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    # Rotate (dr, dc) in-plane so mesh row axis tilts by angle_deg
    z_off = z_down_sign * (c * rr - s * cc)
    y_off = s * rr + c * cc
    z = (origin_zyx[0] + z_off).astype(np.float32)
    y = (origin_zyx[1] + y_off).astype(np.float32)
    x = np.full((grid_h, grid_w), origin_zyx[2], dtype=np.float32)
    xyz = np.stack([x, y, z], axis=0).astype(np.float32)
    return tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((grid_h, grid_w), dtype=bool),
        stride=float(stride),
        meta={"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride], "uuid": "synthetic_plane"},
    )


# ------------------------------------------------------------------------------------------
# Bug 1: Cubic / Catmull-Rom Z interpolation & direct 3D Zarr Stage-2 sampling
# ------------------------------------------------------------------------------------------


def test_z_interp_cubic_matches_scipy_and_preserves_ridge_gradient() -> None:
    offsets = list(range(-12, 13))
    z = np.asarray(offsets, dtype=np.float32)
    # Sharp papyrus peak (sigma=1.5 voxels) centered at z=-1.5
    profile = 40.0 + 180.0 * np.exp(-0.5 * ((z + 1.5) / 1.5) ** 2)
    stack = np.broadcast_to(np.rint(profile).astype(np.uint8)[:, None, None], (len(offsets), 16, 16)).copy()

    # Exact parity at integer shifts across all modes
    for mode in ("linear", "cubic", "catmull_rom"):
        s_int = vr.slice_stack_at_shift(stack, offsets, -2, model_depth=17, z_interp=mode)
        assert np.array_equal(s_int, vr.slice_stack_at_shift(stack, offsets, -2, model_depth=17, z_interp="linear"))

    # Half-integer shift=-1.5: cubic matches scipy map_coordinates(order=3, mode='nearest')
    out_lin = vr.slice_stack_at_shift(stack, offsets, -1.5, model_depth=17, z_interp="linear")
    out_cub = vr.slice_stack_at_shift(stack, offsets, -1.5, model_depth=17, z_interp="cubic")
    out_cr = vr.slice_stack_at_shift(stack, offsets, -1.5, model_depth=17, z_interp="catmull_rom")

    coords = np.asarray([float(o) - 1.5 - offsets[0] for o in range(-8, 9)], dtype=np.float64)
    ref_1d = ndimage.map_coordinates(stack[:, 0, 0].astype(np.float32), [coords], order=3, mode="nearest")
    ref_u8 = np.rint(np.clip(ref_1d, 0.0, 255.0)).astype(np.uint8)
    assert np.array_equal(out_cub[:, 0, 0], ref_u8)

    # Half-integer linear blurs peak and attenuates |dCT/dz|; cubic & catmull_rom preserve sharp peak
    peak_lin = int(out_lin[8, 0, 0])
    peak_cub = int(out_cub[8, 0, 0])
    peak_cr = int(out_cr[8, 0, 0])
    assert peak_cub > peak_lin + 7
    assert peak_cr > peak_lin + 5

    grad_lin = float(np.abs(np.diff(out_lin[:, 0, 0].astype(np.float32))).mean())
    grad_cub = float(np.abs(np.diff(out_cub[:, 0, 0].astype(np.float32))).mean())
    assert grad_cub > grad_lin * 1.05

    # Per-pixel dz_full field parity for cubic
    dz = np.linspace(-1.75, 1.25, 16 * 16, dtype=np.float32).reshape(16, 16)
    res_field, in_b = vr._resample_stack_along_z_offsets(stack, offsets, [-1, 0, 1], dz_full=dz, z_interp="cubic")
    assert in_b.all()
    ref_pix = ndimage.map_coordinates(
        stack[:, 3, 7].astype(np.float32),
        [np.asarray([-1.0, 0.0, 1.0]) + float(dz[3, 7]) - offsets[0]],
        order=3,
        mode="nearest",
    )
    assert np.array_equal(res_field[:, 3, 7], np.rint(np.clip(ref_pix, 0.0, 255.0)).astype(np.uint8))


def test_local_autofocus_direct_3d_zarr_and_independent_control(monkeypatch: pytest.MonkeyPatch) -> None:
    jp = _load_script("scripts/colab_pipeline/job_pipeline.py", "job_pipeline_direct_test")

    # Build a synthetic 3D volume whose sharp bright sheet peaks at integer x=23.0, while mesh sits at fractional x=24.5
    # (just like real VC3D meshes: initial render at x=24.5+k blurs x=23.0; direct 3D Zarr at shift=-1.5 hits x=23.0 EXACTLY!)
    vol_arr = np.full((64, 64, 48), 30, dtype=np.uint8)
    x_idx = np.arange(48, dtype=np.float32)
    sheet_profile = 30.0 + 200.0 * np.exp(-0.5 * ((x_idx - 23.0) / 1.0) ** 2)
    vol_arr[:, :, :] = np.rint(sheet_profile).astype(np.uint8)[None, None, :]
    vol = _make_mem_volume(vol_arr)

    mesh = _make_tilted_plane_mesh(9, 9, stride=4, angle_deg=0.0, origin_zyx=(48.0, 16.0, 24.5), z_down_sign=-1.0)
    # In (x, y, z): dP/drow=(0,0,-1), dP/dcol=(0,1,0) => row_cross_col = (+1,0,0), so sign=+1 gives normal +x
    # and shift=-1.5 samples x = 24.5 - 1.5 = 23.0!
    offsets = list(range(-12, 13))
    ps = tifxyz.pixel_surface(
        mesh, (0, 32), (0, 32), normal_convention="row_cross_col", pixel_convention="center", normal_sign=1
    )
    layers, measured = cs.sample_layers(vol, ps.points, ps.normals, ps.valid, offsets, tile=64, with_support=True)
    mask = ps.valid & measured.all(axis=0)
    assert mask.all()

    direct_fn = jp._make_direct_sample_fn(mesh, vol, 1, 0, 32, 0, 32)
    assert direct_fn is not None

    # Fake reader: peaks whenever center slice intensity is high (forward peaks at shift=-1.5; reverse prefers shift=+0.5)
    calls: list[tuple[str, int]] = []

    def _fake_flat_read(stack, m, reader, direction, **kwargs):
        calls.append((direction, int(stack.shape[0])))
        center = stack[stack.shape[0] // 2].astype(np.float32)
        if direction == "forward":
            prob = np.clip((center - 100.0) / 130.0, 0.0, 1.0) * m
        else:
            alt = stack[min(stack.shape[0] - 1, stack.shape[0] // 2 + 2)].astype(np.float32)
            prob = np.clip((alt - 120.0) / 130.0, 0.0, 1.0) * 0.4 * m
        return {
            "probability": prob.astype(np.float32),
            "uint8": (prob * 255.0).astype(np.uint8),
            "tta_views": 8 if kwargs.get("tta") else 1,
        }

    monkeypatch.setattr(vr, "flat_read", _fake_flat_read)
    shifts = [-3.0, -2.0, -1.5, -1.0, 0.0, 1.0]

    res_lin = vr.local_autofocus_read(
        layers,
        mask,
        {"depth": 17},
        "forward",
        shifts=shifts,
        offsets=offsets,
        mode="surface_resample",
        block_px=16,
        evaluate_control=False,
        z_interp="linear",
    )
    res = vr.local_autofocus_read(
        layers,
        mask,
        {"depth": 17},
        "forward",
        shifts=shifts,
        offsets=offsets,
        mode="surface_resample",
        block_px=16,
        tta="d4",
        evaluate_control=True,
        independent_control=True,
        z_interp="cubic",
        direct_sample_fn=direct_fn,
    )
    assert res["used_direct_sample"] is True
    assert res["z_interp"] == "direct"
    assert res["independent_control"] is True
    assert "control_shift_full" in res and "control_guard" in res
    assert abs(float(res["shift_full"].mean()) - (-1.5)) < 0.35
    # Direct 3D Zarr hits x=23.0 directly (true intensity 230) instead of double-linear-blurred layers!
    assert float(res["refocused_ct_center"].mean()) > 220.0
    assert float(res["refocused_ct_center"].mean()) > float(res_lin["refocused_ct_center"].mean()) + 15.0
    # Forward and independent reversed control solve distinct shift fields
    assert abs(float(res["shift_full"].mean()) - float(res["control_shift_full"].mean())) > 0.4

    # Also verify independent_control in prob_blend mode
    res_pb = vr.local_autofocus_read(
        layers,
        mask,
        {"depth": 17},
        "forward",
        shifts=shifts,
        offsets=offsets,
        mode="prob_blend",
        block_px=16,
        evaluate_control=True,
        independent_control=True,
        z_interp="cubic",
    )
    assert res_pb["independent_control"] is True
    assert "control_shift_full" in res_pb
    assert res_pb["control_probability_upright"] is not None


# ------------------------------------------------------------------------------------------
# Bug 2: Upright convention (neg_z_down vs pos_z_down) & 0% black corner wedge crop
# ------------------------------------------------------------------------------------------


def test_upright_convention_and_zero_wedge_padded_crop() -> None:
    # PHerc0846B-like mesh: dz/drow < 0 when upright; tilted by +15 deg and +40 deg
    for tilt in (0.0, 15.0, 40.0, -35.0):
        mesh = _make_tilted_plane_mesh(16, 16, stride=4, angle_deg=tilt, z_down_sign=-1.0)
        ang_neg = float(vr.estimate_upright_angle(mesh, convention="neg_z_down")["angle_deg"])
        ang_pos = float(vr.estimate_upright_angle(mesh, convention="pos_z_down")["angle_deg"])
        # For dz/drow < 0, neg_z_down recovers +tilt (small angle near 0 when tilt=0), while pos_z_down is 180° away
        diff_180 = abs(((ang_pos - ang_neg + 180.0) % 360.0) - 180.0)
        assert abs(diff_180 - 180.0) < 0.5
        if tilt == 0.0:
            assert abs(ang_neg) < 0.5
            assert abs(abs(ang_pos) - 180.0) < 0.5

    # Verify compute_upright_padded_crop_bounds + rotate_stack_upright + extract_upright_center_crop -> 0 black wedges
    # and exact center alignment of an off-center marker across angles (15°, 40°, -125°, 165°)
    full_h, full_w = 512, 512
    win_px = 128
    row, col = 180, 200  # interior window with ample parent mesh around it
    full_mask = np.ones((full_h, full_w), dtype=bool)
    full_img = np.full((1, full_h, full_w), 120, dtype=np.uint8)
    # Place a bright 5x5 marker at the EXACT window center in parent coordinates
    cr_parent = row + (win_px - 1) // 2
    cc_parent = col + (win_px - 1) // 2
    full_img[0, cr_parent - 2 : cr_parent + 3, cc_parent - 2 : cc_parent + 3] = 250

    for ang in (0.0, 15.0, 40.0, -125.0, 165.0):
        r0, r1, c0, c1 = vr.compute_upright_padded_crop_bounds(
            row, col, win_px, full_h, full_w, ang, read_margin=16
        )
        crop = full_img[:, r0:r1, c0:c1]
        cmask = full_mask[r0:r1, c0:c1]
        rot = vr.rotate_stack_upright(crop, ang, masks={"mask": cmask}, order=1)
        center_in_crop = ((row - r0) + (win_px - 1) / 2.0, (col - c0) + (win_px - 1) / 2.0)

        up_img = vr.extract_upright_center_crop(
            rot["stack"][0],
            orig_shape=cmask.shape,
            angle_deg=ang,
            center_rc_in_orig=center_in_crop,
            window_px=win_px,
            pad_value=0,
        )
        up_mask = vr.extract_upright_center_crop(
            rot["masks"]["mask"].astype(np.uint8),
            orig_shape=cmask.shape,
            angle_deg=ang,
            center_rc_in_orig=center_in_crop,
            window_px=win_px,
            pad_value=0,
        ) > 0
        assert up_img.shape == (win_px, win_px)
        assert int((~up_mask).sum()) == 0, f"Unexpected black corner wedge at angle={ang}"
        assert int((up_img == 0).sum()) == 0
        # Marker centroid must remain right at the center of the extracted upright crop
        mr, mc = np.nonzero(up_img > 200)
        assert mr.size > 0
        assert abs(float(mr.mean()) - (win_px - 1) / 2.0) <= 1.5
        assert abs(float(mc.mean()) - (win_px - 1) / 2.0) <= 1.5

    # Also test asymmetric off-center crop (center_rc_in_orig != orig_center) to verify forward affine rotation sign!
    asym_h, asym_w = 240, 320
    asym_img = np.full((1, asym_h, asym_w), 110, dtype=np.uint8)
    off_r, off_c = 95, 195  # deliberately off-center from (119.5, 159.5)
    asym_img[0, off_r - 2 : off_r + 3, off_c - 2 : off_c + 3] = 250
    for ang in (25.0, -40.0, 130.0):
        rot_a = vr.rotate_stack_upright(asym_img, ang, order=1)
        up_a = vr.extract_upright_center_crop(
            rot_a["stack"][0],
            orig_shape=(asym_h, asym_w),
            angle_deg=ang,
            center_rc_in_orig=(float(off_r), float(off_c)),
            window_px=64,
            pad_value=0,
        )
        mr_a, mc_a = np.nonzero(up_a > 200)
        assert mr_a.size > 0, f"Off-center marker missed at angle={ang}"
        assert abs(float(mr_a.mean()) - 31.5) <= 1.5
        assert abs(float(mc_a.mean()) - 31.5) <= 1.5


# ------------------------------------------------------------------------------------------
# Physical CT Micro-Topography Diagnostic & Multi-Checkpoint Fusion
# ------------------------------------------------------------------------------------------


def test_ct_microtopography_separates_roughness_from_air_gap_closure() -> None:
    rng = np.random.default_rng(42)
    offsets = list(range(-8, 9))
    h, w = 128, 128
    valid = np.ones((h, w), dtype=bool)
    prob = np.zeros((h, w), dtype=np.float32)
    prob[48:80, 48:80] = 0.85

    # Realistic multi-wrap papyrus CT profile: center wrap peaks at z=0, air-gap trough at z=+-3.5, neighbor wraps at z=+-7
    z_arr = np.asarray(offsets, dtype=np.float32)
    sheet_prof = (
        75.0
        + 80.0 * np.exp(-0.5 * (z_arr / 1.5) ** 2)
        + 70.0 * np.exp(-0.5 * ((z_arr - 7.0) / 1.5) ** 2)
        + 70.0 * np.exp(-0.5 * ((z_arr + 7.0) / 1.5) ** 2)
    )[:, None, None]

    # Case A: synthetic carbon-ink crackle roughness (higher local spatial variance at core, identical air gap)
    base_a = sheet_prof + rng.normal(0.0, 6.0, size=(len(offsets), h, w))
    base_a[:, 48:80, 48:80] += rng.normal(0.0, 12.0, size=(len(offsets), 32, 32))
    stack_a = np.clip(np.rint(base_a), 0, 255).astype(np.uint8)
    diag_a = vr.compute_ct_microtopography_diagnostic(stack_a, valid, prob, offsets=offsets)
    assert diag_a["evaluable"] is True
    assert diag_a["roughness_d"] > 0.5
    assert abs(diag_a["air_gap_closure_sigma"]) < 0.15

    # Case B: synthetic wrap-adhesion (smoother surface + bright air-gap closure at +-2..4 voxels)
    base_b = sheet_prof + rng.normal(0.0, 10.0, size=(len(offsets), h, w))
    # Smooth interior + add +14 CT counts at rel_offset +-2..4
    base_b[:, 48:80, 48:80] = sheet_prof + rng.normal(0.0, 3.0, size=(len(offsets), 32, 32))
    for idx, off in enumerate(offsets):
        if 2 <= abs(off) <= 4:
            base_b[idx, 48:80, 48:80] += 14.0
    stack_b = np.clip(np.rint(base_b), 0, 255).astype(np.uint8)
    diag_b = vr.compute_ct_microtopography_diagnostic(stack_b, valid, prob, offsets=offsets)
    assert diag_b["evaluable"] is True
    assert diag_b["roughness_d"] < -0.5
    assert diag_b["air_gap_closure_sigma"] > 0.4


def test_fuse_probability_maps_heals_pinholes_and_blocks_spikes() -> None:
    m1 = np.full((16, 16), 0.78, dtype=np.float32)
    m2 = np.full((16, 16), 0.80, dtype=np.float32)
    m3 = np.full((16, 16), 0.76, dtype=np.float32)
    # Single-model argus_v2 dark pinhole at (4, 4)
    m1[4, 4] = 0.03
    # Single-model false positive spike at (10, 10)
    m1[10, 10] = 0.92
    m2[10, 10] = 0.04
    m3[10, 10] = 0.05

    fused3, eff3 = vr.fuse_probability_maps([m1, m2, m3], method="auto")
    assert eff3 == "median"
    assert abs(float(fused3[4, 4]) - 0.76) < 1e-5  # pinhole healed!
    assert abs(float(fused3[10, 10]) - 0.05) < 1e-5  # spike rejected!

    fused2, eff2 = vr.fuse_probability_maps([m1, m2], method="auto")
    assert eff2 == "mean"
    assert abs(float(fused2[4, 4]) - 0.415) < 1e-5

    fused_gm, eff_gm = vr.fuse_probability_maps([m1, m2, m3], method="geom_mean")
    assert eff_gm == "geom_mean"
    assert float(fused_gm[4, 4]) < 0.30  # geom_mean leaves pinhole dark


# ------------------------------------------------------------------------------------------
# End-to-End job_pipeline.main() Integration (all 4 Laser-Focus fixes in one pass)
# ------------------------------------------------------------------------------------------


def test_job_pipeline_laser_focus_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jp = _load_script("scripts/colab_pipeline/job_pipeline.py", "job_pipeline_e2e_test")
    job_dir = tmp_path / "job"
    mesh_dir = job_dir / "meshes" / "patch_a"
    mesh_dir.mkdir(parents=True)

    # Synthetic 3D volume + tilted mesh (angle=15°, neg_z_down -> ang_neg ≈ +15°)
    vol_arr = np.full((256, 256, 64), 45, dtype=np.uint8)
    x_idx = np.arange(64, dtype=np.float32)
    prof = 45.0 + 180.0 * np.exp(-0.5 * ((x_idx - 30.5) / 1.5) ** 2)
    vol_arr[:, :, :] = np.rint(prof).astype(np.uint8)[None, None, :]
    vol = _make_mem_volume(vol_arr)

    mesh = _make_tilted_plane_mesh(36, 36, stride=4, angle_deg=15.0, origin_zyx=(196.0, 56.0, 32.0), z_down_sign=-1.0)
    _write_tifxyz_dir(mesh_dir, mesh)
    (job_dir / "meshes" / "umb.json").write_text(
        json.dumps(
            {
                "control_points": [
                    {"x": 200.0, "y": 200.0, "z": 0.0},
                    {"x": 200.0, "y": 200.0, "z": 250.0},
                ],
                "published": True,
            }
        ),
        encoding="utf-8",
    )

    # Explicit window (small pixel_um=250 -> window_px = round(20*1000/250) = 80? Better: set WINDOW_MM via monkeypatch!)
    monkeypatch.setattr(vr, "WINDOW_MM", 0.3)  # window_px = round(300 / 9.362) = 32 px
    monkeypatch.setattr(vr, "READ_MARGIN_PX", 4)
    monkeypatch.setattr(jp, "MARGINS", (4,))
    monkeypatch.setattr(vr, "PRIMARY_MARGIN_PX", 4)
    monkeypatch.setattr(vr, "SECONDARY_MARGIN_PX", 4)

    (job_dir / "patches.json").write_text(
        json.dumps(
            [
                {
                    "name": "patch_a",
                    "scroll": "PHerc0826",
                    "volume": "vol_mem",
                    "umbilicus": "umb.json",
                    "pixel_um": 9.362,
                    "windows": [{"row": 44, "col": 44}],  # omitted share_fwd/share_rev/difference!
                }
            ]
        ),
        encoding="utf-8",
    )

    # Create 3 fake checkpoints on disk (primary + 2 extras)
    ckpts: list[Path] = []
    for name in ("m_prim.pt", "m_ex1.pt", "m_ex2.pt"):
        cp = job_dir / name
        cp.write_bytes(f"fake-{name}".encode())
        ckpts.append(cp)

    monkeypatch.setattr(cs, "open_s3_volume", lambda *a, **k: vol)
    monkeypatch.setattr(
        vr,
        "resolve_checkpoint",
        lambda name, **k: (ckpts[0], vr.sha256_file(ckpts[0])),
    )

    def _fake_load_flat_model(path, sha=None, **kwargs):
        tag = Path(path).stem
        bias = {"m_prim": 0.72, "m_ex1": 0.80, "m_ex2": 0.76}.get(tag, 0.75)
        return {"depth": 17, "sha256": vr.sha256_file(path), "tag": tag, "bias": bias, "container": "fake"}

    monkeypatch.setattr(vr, "load_flat_model", _fake_load_flat_model)

    def _fake_flat_read(stack, mask, reader, direction, **kwargs):
        m = np.asarray(mask, dtype=bool)
        center = stack[stack.shape[0] // 2].astype(np.float32)
        if direction == "forward":
            # Signal strongly at bright sheet
            p = np.where(center > 150.0, float(reader.get("bias", 0.75)), 0.15)
            # Inject a single-model dark pinhole into m_prim at (0,0) center region to test median fusion
            if reader.get("tag") == "m_prim":
                p = p.copy()
                p[p.shape[0] // 2, p.shape[1] // 2] = 0.02
        else:
            p = np.full(m.shape, 0.05, dtype=np.float32)
        prob = (p * m).astype(np.float32)
        return {
            "probability": prob,
            "uint8": (np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8),
            "tta_views": 8 if kwargs.get("tta") else 1,
        }

    monkeypatch.setattr(vr, "flat_read", _fake_flat_read)
    monkeypatch.setitem(sys.modules, "torch", type("FakeTorch", (), {"float16": None})())

    jp.main(
        [
            "--job-dir",
            str(job_dir),
            "--device",
            "cpu",
            "--checkpoint",
            str(ckpts[0]),
            "--primary-label",
            "argus_v2",
            "--extra-checkpoints",
            f"r4_v2={ckpts[1]}",
            "--extra-checkpoints",
            f"r3_v2={ckpts[2]}",
            "--fusion-method",
            "auto",
            "--shifts",
            "-2,-1,0,1",
            "--autofocus-shifts",
            "-2.0,-1.5,-1.0,0.0",
            "--local-autofocus",
            "all",
            "--autofocus-block-px",
            "16",
            "--autofocus-independent-control",
            "--zpeak-refine",  # must be auto-disabled because local-autofocus != off!
            "--z-interp",
            "direct",
            "--upright-align",
            "--upright-convention",
            "neg_z_down",
            "--save-upright-maps",
            "--tta-mode",
            "off",
        ]
    )

    out_dir = job_dir / "out"
    res = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    entry = res["patch_a"]
    # zpeak auto-disabled guard!
    assert entry["zpeak_refinement"]["enabled"] is False
    assert entry["zpeak_refinement"]["requested"] is True
    assert "double_z_resampling" in entry["zpeak_refinement"]["auto_disabled_reason"]

    label = "patch_a_r44_c44"
    g1_doc = json.loads((out_dir / "gate1" / f"{label}.json").read_text(encoding="utf-8"))
    assert "ct_microtopography" in g1_doc
    af = g1_doc["autofocus"]
    assert af["used_direct_sample"] is True
    assert af["z_interp"] == "direct"
    assert af["independent_control"] is True
    assert af["upright_convention"] == "neg_z_down"
    assert af["upright_zero_wedge_px"] == 0
    assert (out_dir / af["upright_primary_map_path"]).is_file()
    assert (out_dir / af["upright_control_map_path"]).is_file()

    # 3-checkpoint median fusion outputs (native + upright)
    fused = af["fused"]
    assert fused["method"] == "median"
    assert fused["models"] == ["argus_v2", "r4_v2", "r3_v2"]
    assert (out_dir / fused["primary_map_path"]).is_file()
    assert (out_dir / fused["upright_primary_map_path"]).is_file()
    assert (out_dir / fused["upright_control_map_path"]).is_file()
    up_fused_arr = tifffile.imread(out_dir / fused["upright_primary_map_path"])
    assert up_fused_arr.shape == (32, 32)
    assert int(up_fused_arr.min()) > 100  # pinhole healed & zero black wedges!

    # gates_summary forwards ct_microtopography and upright_alignment
    gs = json.loads((out_dir / "gates_summary.json").read_text(encoding="utf-8"))
    assert gs["rows"][0]["ct_microtopography"] is not None
    assert gs["rows"][0]["upright_alignment"]["convention"] == "neg_z_down"


# ------------------------------------------------------------------------------------------
# Blind Pack Symmetry & Anti-Giveaway Audit (fast_blind.py + fast_blind_pack.py)
# ------------------------------------------------------------------------------------------


def test_fast_blind_pack_wave10_strict_symmetry_and_anti_giveaway_guards(tmp_path: Path) -> None:
    mod = _load_script("scripts/fast_blind_pack.py", "fast_blind_pack_sym_test")
    pipe_out = tmp_path / "wave10_out"
    af_dir = pipe_out / "maps" / "autofocus"
    af_dir.mkdir(parents=True)

    # Create uniform 128x128 fused upright maps for all 4 groups: candidate, reversed, blank, and PHerc0846B anchor
    def _write_af_pair(prefix: str, prim_val: int, ctrl_val: int) -> dict[str, Any]:
        p_nat = af_dir / f"{prefix}_fwd_raw.tif"
        c_nat = af_dir / f"{prefix}_rev_raw.tif"
        p_up = af_dir / f"{prefix}_fwd_fused_upright_raw.tif"
        c_up = af_dir / f"{prefix}_rev_fused_upright_raw.tif"
        tifffile.imwrite(p_nat, np.full((128, 128), prim_val - 20, dtype=np.uint8))
        tifffile.imwrite(c_nat, np.full((128, 128), ctrl_val, dtype=np.uint8))
        tifffile.imwrite(p_up, np.full((128, 128), prim_val, dtype=np.uint8))
        tifffile.imwrite(c_up, np.full((128, 128), ctrl_val, dtype=np.uint8))
        return {
            "anchor_shift": -1.5,
            "polarity": "fwd",
            "model": "argus_v2",
            "primary_map_path": f"maps/autofocus/{p_nat.name}",
            "control_map_path": f"maps/autofocus/{c_nat.name}",
            "window_px": 128,
            "upright_window_px": 128,
            "upright_convention": "neg_z_down",
            "is_window_crop": True,
            "fused": {
                "method": "median",
                "model": "fused-median(argus_v2+r4_v2+r3_v2)",
                "primary_map_path": f"maps/autofocus/{p_nat.name}",
                "control_map_path": f"maps/autofocus/{c_nat.name}",
                "upright_primary_map_path": f"maps/autofocus/{p_up.name}",
                "upright_control_map_path": f"maps/autofocus/{c_up.name}",
                "upright_convention": "neg_z_down",
                "upright_window_px": 128,
            },
        }

    cand_af = _write_af_pair("nw3_r2560_c4096", 200, 30)
    cand_af["crop_origin"] = [2560, 4096]
    blank_af = _write_af_pair("blank_sc34_r442_c442", 28, 25)
    blank_af["crop_origin"] = [442, 442]
    pos1_af = _write_af_pair("p0846b_r512_c2048", 220, 22)
    pos1_af["crop_origin"] = [512, 2048]
    pos2_af = _write_af_pair("p0846b_r2560_c2048", 215, 24)
    pos2_af["crop_origin"] = [2560, 2048]

    (pipe_out / "results.json").write_text(
        json.dumps(
            {
                "nw3_gen175": {
                    "scroll": "PHerc0826",
                    "primary_model": "argus_v2",
                    "statistics": {"window_px": 128},
                    "autofocus_windows": {"nw3_gen175_r2560_c4096": cand_af},
                },
                "blank_sc34": {
                    "scroll": "PHerc0826",
                    "primary_model": "argus_v2",
                    "statistics": {"window_px": 128},
                    "autofocus_windows": {"blank_sc34_r442_c442": blank_af},
                },
                "p0846b_anchor": {
                    "scroll": "PHerc0846B",
                    "primary_model": "argus_v2",
                    "statistics": {"window_px": 128},
                    "autofocus_windows": {
                        "p0846b_anchor_r512_c2048": pos1_af,
                        "p0846b_anchor_r2560_c2048": pos2_af,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (pipe_out / "gates_summary.json").write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "label": "nw3_gen175_r2560_c4096",
                        "primary_model": "argus_v2",
                        "autofocus": cand_af,
                        "gate1": {"pass": True, "forward_peak_shift": -1.5, "forward_peak_share": 0.14, "reversed_max_share": 0.01},
                        "gate2": {"mesh": "nw3_gen175", "scroll": "PHerc0826", "row": 2560, "col": 4096, "ratio": 9.2, "pass": True},
                    },
                    {
                        "label": "p0846b_anchor_r2560_c2048",
                        "primary_model": "argus_v2",
                        "autofocus": pos2_af,
                        "gate1": {"pass": True, "forward_peak_shift": 0, "forward_peak_share": 0.25, "reversed_max_share": 0.01},
                        "gate2": {"mesh": "p0846b_anchor", "scroll": "PHerc0846B", "row": 2560, "col": 2048, "ratio": 12.0, "pass": True},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    panels = mod._wave_panels_from_pipelines(
        [pipe_out],
        tmp_path,
        prefer_autofocus=True,
        prefer_upright=True,
        prefer_fused=True,
    )
    cats = [p.category for p in panels]
    assert cats.count("candidate_forward") == 1  # PHerc0846B auto-routed to positive_anchor, NOT candidate!
    assert cats.count("positive_anchor") == 2
    assert cats.count("control_blank") == 1
    assert cats.count("control_reversed") == 2  # candidate rev + 0846B rev
    assert all(p.is_upright for p in panels)
    assert all(p.fusion_method == "median" for p in panels)
    assert all(p.model_name == "fused-median(argus_v2+r4_v2+r3_v2)" for p in panels)

    rep = fb.build_fast_blind_pack(
        "wave10_sym_ok",
        panels,
        readers_root=tmp_path / "readers",
        key_dir=tmp_path / "keys",
        scale=1.0,
        seed=7,
        strict_symmetry=True,
    )
    assert rep["symmetry_audit"]["passed"] is True
    assert rep["symmetry_audit"]["unique_shapes"] == [[128, 128]]
    assert rep["symmetry_audit"]["corner_wedge_panels"] == []

    # Guard 1: reject duplicate orientations (0° + 180°) of the same window
    dup_panels = list(panels) + [
        fb.PanelSpec(
            "nw3_gen175_r2560_c4096__180",
            "candidate_forward",
            panels[0].map_path,
            2560,
            4096,
            window_px=128,
            scroll="PHerc0826",
            mesh="nw3_gen175",
            map_is_window_crop=True,
            model_name=panels[0].model_name,
            is_upright=True,
            orientation_tag="upright:rot180",
            fusion_method="median",
        )
    ]
    with pytest.raises(ValueError, match="Duplicate window orientations"):
        fb.build_fast_blind_pack(
            "dup_fail",
            dup_panels,
            readers_root=tmp_path / "readers",
            key_dir=tmp_path / "keys",
            scale=1.0,
            seed=7,
        )

    # Guard 2: reject asymmetric pipeline across groups under strict_symmetry=True
    asym_panels = list(panels)
    asym_panels[-1] = fb.PanelSpec(
        "p0846b_legacy",
        "positive_anchor",
        panels[-1].map_path,
        0,
        2560,
        window_px=128,
        scroll="PHerc0846B",
        mesh="p0846b_anchor",
        map_is_window_crop=True,
        model_name="reader_v3",
        is_upright=False,
        fusion_method="",
    )
    with pytest.raises(ValueError, match="Asymmetric"):
        fb.build_fast_blind_pack(
            "asym_fail",
            asym_panels,
            readers_root=tmp_path / "readers",
            key_dir=tmp_path / "keys",
            scale=1.0,
            seed=7,
            strict_symmetry=True,
        )

    # Guard 3: reject unpadded 4-corner black rotation wedges, while allowing natural 1-2 corner mesh edges
    wedge_img = np.full((128, 128), 90, dtype=np.uint8)
    wedge_rot = ndimage.rotate(wedge_img, 18.0, reshape=False, order=1, mode="constant", cval=0)
    wedge_tif = tmp_path / "wedge.tif"
    tifffile.imwrite(wedge_tif, wedge_rot)
    wedge_panels = [
        fb.PanelSpec(
            "w_bad",
            "candidate_forward",
            wedge_tif,
            0,
            0,
            window_px=128,
            scroll="PHerc0826",
            mesh="m_w",
            map_is_window_crop=True,
            model_name="m",
            is_upright=True,
            fusion_method="median",
        )
    ]
    with pytest.raises(ValueError, match="Rotated black corner wedges"):
        fb.build_fast_blind_pack(
            "wedge_fail",
            wedge_panels,
            readers_root=tmp_path / "readers",
            key_dir=tmp_path / "keys",
            scale=1.0,
            seed=7,
            strict_symmetry=True,
        )

    # Natural 1-edge mesh border (top 40 rows zero = 2 adjacent corners zero, bottom 2 corners valid) must PASS!
    edge_img = np.full((128, 128), 90, dtype=np.uint8)
    edge_img[:40, :] = 0
    edge_tif = tmp_path / "natural_edge.tif"
    tifffile.imwrite(edge_tif, edge_img)
    edge_panels = [
        fb.PanelSpec(
            "w_edge",
            "positive_anchor",
            edge_tif,
            0,
            2560,
            window_px=128,
            scroll="PHerc0846B",
            mesh="m_e",
            map_is_window_crop=True,
            model_name="m",
            is_upright=True,
            fusion_method="median",
        )
    ]
    rep_edge = fb.build_fast_blind_pack(
        "edge_ok",
        edge_panels,
        readers_root=tmp_path / "readers",
        key_dir=tmp_path / "keys",
        scale=1.0,
        seed=7,
        strict_symmetry=True,
    )
    assert rep_edge["symmetry_audit"]["passed"] is True


# ------------------------------------------------------------------------------------------
# Upright Recto Handedness (det=+1 pre-inference np.fliplr) & job_pipeline --upright-recto-handed
# ------------------------------------------------------------------------------------------


def test_upright_recto_handedness_and_pre_inference_fliplr_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Exact 3D handedness det = (u_down x u_right) . n_ink across sign x polarity x SO(2) angles
    mesh = _make_tilted_plane_mesh(16, 16, stride=4, angle_deg=22.0, z_down_sign=-1.0)
    for ang in (0.0, 22.0, -109.0, 158.0):
        h_pf = vr.upright_recto_handedness(mesh, normal_sign=1, polarity="fwd", angle_deg=ang)
        h_nf = vr.upright_recto_handedness(mesh, normal_sign=-1, polarity="fwd", angle_deg=ang)
        h_pr = vr.upright_recto_handedness(mesh, normal_sign=1, polarity="rev", angle_deg=ang)
        h_nr = vr.upright_recto_handedness(mesh, normal_sign=-1, polarity="rev", angle_deg=ang)
        assert h_pf["handedness_det"] > 0.99 and h_pf["needs_fliplr"] is False
        assert h_nf["handedness_det"] < -0.99 and h_nf["needs_fliplr"] is True
        assert h_pr["handedness_det"] < -0.99 and h_pr["needs_fliplr"] is True
        assert h_nr["handedness_det"] > 0.99 and h_nr["needs_fliplr"] is False
    with pytest.raises(ValueError, match="normal_sign"):
        vr.upright_recto_handedness(mesh, normal_sign=0, polarity="fwd")
    with pytest.raises(ValueError, match="polarity"):
        vr.upright_recto_handedness(mesh, normal_sign=1, polarity="sideways")

    # 2. Exact F o R forward + R^-1 o F^-1 inverse round-trip on asymmetric chiral L-shape (ang=0 & ang!=0)
    h, w = 96, 112
    chiral = np.zeros((3, h, w), dtype=np.uint8)
    # Asymmetric L-shape in upper-left quadrant: vertical bar at cols 26..30, foot extending RIGHT to col 46
    chiral[:, 24:54, 26:31] = 220
    chiral[:, 49:54, 26:47] = 220
    chiral_mask = np.ones((h, w), dtype=bool)
    chiral_mask[:, :8] = False  # asymmetric mask border on LEFT only

    for ang in (0.0, 35.0, -107.0):
        rot_nf = vr.rotate_stack_upright(chiral, ang, masks={"m": chiral_mask}, order=1, flip_h=False)
        rot_fl = vr.rotate_stack_upright(chiral, ang, masks={"m": chiral_mask}, order=1, flip_h=True)
        assert rot_nf["meta"]["flip_h"] is False
        assert rot_fl["meta"]["flip_h"] is True
        assert rot_fl["meta"]["is_identity"] is False
        assert np.array_equal(rot_fl["stack"], rot_nf["stack"][:, :, ::-1])
        assert np.array_equal(rot_fl["masks"]["m"], rot_nf["masks"]["m"][:, ::-1])
        # Exact inverse R^-1 o F^-1 recovers the exact same native-space map as unflipped inverse
        inv_nf = vr.rotate_map_from_upright(
            rot_nf["stack"][1].astype(np.float32) / 255.0, (h, w), ang, orig_mask=chiral_mask, flip_h=False
        )
        inv_fl = vr.rotate_map_from_upright(
            rot_fl["stack"][1].astype(np.float32) / 255.0, (h, w), ang, orig_mask=chiral_mask, flip_h=True
        )
        assert np.allclose(inv_fl, inv_nf, atol=1e-6)

    # 3. Asymmetric off-center extract_upright_center_crop(..., flip_h=True) tracks reflected center & mirrors chirality
    asym_h, asym_w = 240, 320
    asym_img = np.full((1, asym_h, asym_w), 110, dtype=np.uint8)
    off_r, off_c = 95, 195  # deliberately off-center
    asym_img[0, off_r - 2 : off_r + 3, off_c - 2 : off_c + 3] = 250
    for ang in (0.0, 25.0, -40.0, 130.0):
        rot_fl = vr.rotate_stack_upright(asym_img, ang, order=1, flip_h=True)
        up_fl = vr.extract_upright_center_crop(
            rot_fl["stack"][0],
            orig_shape=(asym_h, asym_w),
            angle_deg=ang,
            center_rc_in_orig=(float(off_r), float(off_c)),
            window_px=64,
            pad_value=0,
            flip_h=True,
        )
        mr, mc = np.nonzero(up_fl > 200)
        assert mr.size > 0, f"Flipped off-center marker missed at angle={ang}"
        assert abs(float(mr.mean()) - 31.5) <= 1.5
        assert abs(float(mc.mean()) - 31.5) <= 1.5

    # 4. Pre-inference proof with strictly chiral (non-flip-invariant) mock flat_read on BOTH
    #    read_stack_at_shift AND local_autofocus_read (including direct_sample_fn!).
    # Build CT stack with a bright vertical stripe on the LEFT (cols 20..28) and dark background on the RIGHT,
    # plus an asymmetric mask (cols < 6 masked out on the left).
    offsets = list(range(-10, 11))
    sh_h, sh_w = 64, 64
    base_stack = np.full((len(offsets), sh_h, sh_w), 40, dtype=np.uint8)
    # Bright horizontal ramp increasing strictly to the RIGHT -> grad_x > 0 unflipped, grad_x < 0 flipped!
    ramp = np.linspace(30.0, 230.0, sh_w, dtype=np.float32)
    z_prof = np.exp(-0.5 * ((np.asarray(offsets, dtype=np.float32) - 1.0) / 2.0) ** 2)[:, None, None]
    base_stack = np.broadcast_to(
        np.clip(np.rint(30.0 + z_prof * ramp[None, None, :]), 0, 255).astype(np.uint8),
        (len(offsets), sh_h, sh_w),
    ).copy()
    base_mask = np.ones((sh_h, sh_w), dtype=bool)
    base_mask[:, :8] = False  # left-only invalid border

    seen_calls: list[tuple[np.ndarray, np.ndarray]] = []

    def _chiral_flat_read(stack, mask, reader, direction, **kwargs):
        seen_calls.append((stack.copy(), np.asarray(mask, dtype=bool).copy()))
        mid = stack[stack.shape[0] // 2].astype(np.float32)
        m = np.asarray(mask, dtype=bool)
        # Strictly chiral detector: fires HIGH only where CT increases to the RIGHT (mid[:, c+2] > mid[:, c-2])!
        gx = np.zeros_like(mid)
        gx[:, 2:-2] = mid[:, 4:] - mid[:, :-4]
        prob = np.where((gx > 2.0) & m, 0.85, 0.10).astype(np.float32) * m
        return {
            "probability": prob,
            "uint8": (np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8),
            "tta_views": 1,
        }

    monkeypatch.setattr(vr, "flat_read", _chiral_flat_read)
    fake_reader = {"depth": 17}

    # read_stack_at_shift: upright_flip_h=False is bit-identical to default; upright_flip_h=True flips BEFORE inference!
    seen_calls.clear()
    r_def = vr.read_stack_at_shift(
        base_stack, base_mask, fake_reader, "forward", shift=1, offsets=offsets, upright_angle_deg=0.0
    )
    r_nf = vr.read_stack_at_shift(
        base_stack,
        base_mask,
        fake_reader,
        "forward",
        shift=1,
        offsets=offsets,
        upright_angle_deg=0.0,
        upright_flip_h=False,
    )
    assert np.array_equal(r_def["probability"], r_nf["probability"])
    seen_calls.clear()
    r_fl = vr.read_stack_at_shift(
        base_stack,
        base_mask,
        fake_reader,
        "forward",
        shift=1,
        offsets=offsets,
        upright_angle_deg=0.0,
        upright_flip_h=True,
    )
    assert r_fl["upright_flip_h"] is True
    assert len(seen_calls) == 1
    in_stack_seen, in_mask_seen = seen_calls[0]
    # Verify BOTH input CT stack AND input mask entered flat_read horizontally flipped!
    assert np.array_equal(in_mask_seen, base_mask[:, ::-1])
    assert in_mask_seen[:, -8:].sum() == 0 and in_mask_seen[:, :8].all()
    assert float(in_stack_seen[8, 32, 16]) > float(in_stack_seen[8, 32, 48])  # ramp now decreases left->right!
    # Because the ramp was flipped BEFORE inference, the right-gradient chiral detector drops from ~0.85 to ~0.10!
    assert float(r_nf["probability"][32, 32]) > 0.80
    assert float(r_fl["probability"][32, 32]) < 0.15
    # Native-space output mask still respects original left-only masked border (after inverse un-flip)!
    assert float(r_fl["probability"][:, :8].max()) == 0.0

    # local_autofocus_read with direct_sample_fn: verify pre-inference flip & exact inverse shift-field alignment
    def _direct_fn(sf_native: np.ndarray, sample_offs: list[float]) -> tuple[np.ndarray, np.ndarray]:
        # Verify sf_native arrives in native orientation (zeros on left border if masked, valid everywhere else)
        assert sf_native.shape == (sh_h, sh_w)
        out_s = np.stack(
            [
                np.clip(
                    np.rint(
                        30.0
                        + np.exp(-0.5 * ((o + sf_native - 1.0) / 2.0) ** 2) * ramp[None, :]
                    ),
                    0,
                    255,
                ).astype(np.uint8)
                for o in sample_offs
            ],
            axis=0,
        )
        return out_s, base_mask.copy()

    seen_calls.clear()
    af_nf = vr.local_autofocus_read(
        base_stack,
        base_mask,
        fake_reader,
        "forward",
        shifts=(-1.0, 0.0, 1.0),
        offsets=offsets,
        block_px=16,
        upright_angle_deg=15.0,
        upright_flip_h=False,
        direct_sample_fn=_direct_fn,
    )
    af_nf_calls = list(seen_calls)
    seen_calls.clear()
    af_fl = vr.local_autofocus_read(
        base_stack,
        base_mask,
        fake_reader,
        "forward",
        shifts=(-1.0, 0.0, 1.0),
        offsets=offsets,
        block_px=16,
        upright_angle_deg=15.0,
        upright_flip_h=True,
        direct_sample_fn=_direct_fn,
    )
    assert af_nf["upright_flip_h"] is False
    assert af_fl["upright_flip_h"] is True
    assert len(af_fl_calls := list(seen_calls)) == len(af_nf_calls)
    # Every Stage-1 sweep input stack & mask passed to flat_read was horizontally flipped BEFORE inference!
    assert np.array_equal(af_fl_calls[0][1], af_nf_calls[0][1][:, ::-1])
    assert np.array_equal(af_fl_calls[0][0], af_nf_calls[0][0][:, :, ::-1])
    # Chiral detector response flips strongly (proving pre-inference flip, not post-hoc map flip)
    assert float(af_nf["probability"][32, 32]) > 0.70
    assert float(af_fl["probability"][32, 32]) < 0.20
    assert float(af_fl["probability"][:, :8].max()) == 0.0


def test_job_pipeline_upright_recto_handed_cli_and_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jp = _load_script("scripts/colab_pipeline/job_pipeline.py", "job_pipeline_recto_handed_test")

    # 1. CLI + pipeline_config.json + per-patch override parsing
    args_off = jp.parse_args(["--job-dir", str(tmp_path)])
    assert args_off.upright_recto_handed is False
    cfg_off = jp.resolve_runtime_config(args_off, tmp_path)
    assert cfg_off["upright_recto_handed"] is False
    assert jp.resolve_patch_options({}, args_off, runtime_cfg=cfg_off)["upright_recto_handed"] is False
    assert (
        jp.resolve_patch_options({"upright_recto_handed": True}, args_off, runtime_cfg=cfg_off)[
            "upright_recto_handed"
        ]
        is True
    )

    args_on = jp.parse_args(["--job-dir", str(tmp_path), "--upright-recto-handed"])
    assert args_on.upright_recto_handed is True
    cfg_on = jp.resolve_runtime_config(args_on, tmp_path)
    assert cfg_on["upright_recto_handed"] is True

    # 2. End-to-end job_pipeline.main() on TWO patches:
    #    - patch_pos: normal_sign=+1 (det=+1 for fwd) -> NO-OP bit-identical with vs without --upright-recto-handed!
    #    - patch_neg: normal_sign=-1 (det=-1 for fwd) -> flips input CT & mask BEFORE inference when enabled!
    mesh = _make_tilted_plane_mesh(36, 36, stride=4, angle_deg=15.0, origin_zyx=(196.0, 56.0, 32.0), z_down_sign=-1.0)
    vol_arr = np.full((256, 256, 64), 45, dtype=np.uint8)
    # Add Y-axis ramp (runs across upright cols) so flipping upright input CT changes chiral feature sign!
    y_ramp = np.linspace(30.0, 210.0, 256, dtype=np.float32)[None, :, None]
    x_idx = np.arange(64, dtype=np.float32)[None, None, :]
    vol_arr = np.broadcast_to(
        np.clip(np.rint(30.0 + np.exp(-0.5 * ((x_idx - 31.0) / 2.0) ** 2) * y_ramp), 0, 255).astype(np.uint8),
        (256, 256, 64),
    ).copy()
    vol = _make_mem_volume(vol_arr)

    monkeypatch.setattr(vr, "WINDOW_MM", 0.3)
    monkeypatch.setattr(vr, "READ_MARGIN_PX", 4)
    monkeypatch.setattr(jp, "MARGINS", (4,))
    monkeypatch.setattr(vr, "PRIMARY_MARGIN_PX", 4)
    monkeypatch.setattr(vr, "SECONDARY_MARGIN_PX", 4)
    monkeypatch.setattr(cs, "open_s3_volume", lambda *a, **k: vol)
    monkeypatch.setitem(sys.modules, "torch", type("FakeTorch", (), {"float16": None})())

    def _run_job(run_name: str, extra_cli: list[str]) -> tuple[dict, dict[str, list[float]]]:
        jdir = tmp_path / run_name
        for pname in ("patch_pos", "patch_neg"):
            pdir = jdir / "meshes" / pname
            pdir.mkdir(parents=True)
            _write_tifxyz_dir(pdir, mesh)
        # Umbilicus at x=+200 (+x side, same side as raw_n -> normal_sign=+1 for patch_pos)
        (jdir / "meshes" / "umb_pos.json").write_text(
            json.dumps(
                {
                    "control_points": [{"x": 200.0, "y": 200.0, "z": 0.0}, {"x": 200.0, "y": 200.0, "z": 250.0}],
                    "published": True,
                }
            ),
            encoding="utf-8",
        )
        # Umbilicus at x=-200 (-x side, opposite raw_n -> normal_sign=-1 for patch_neg, like PHerc0257!)
        (jdir / "meshes" / "umb_neg.json").write_text(
            json.dumps(
                {
                    "control_points": [{"x": -200.0, "y": 200.0, "z": 0.0}, {"x": -200.0, "y": 200.0, "z": 250.0}],
                    "published": True,
                }
            ),
            encoding="utf-8",
        )
        (jdir / "patches.json").write_text(
            json.dumps(
                [
                    {
                        "name": "patch_pos",
                        "scroll": "PHerc0846B",
                        "volume": "vol_mem",
                        "umbilicus": "umb_pos.json",
                        "pixel_um": 9.362,
                        "windows": [{"row": 44, "col": 44}],
                    },
                    {
                        "name": "patch_neg",
                        "scroll": "PHerc0257",
                        "volume": "vol_mem",
                        "umbilicus": "umb_neg.json",
                        "pixel_um": 9.362,
                        "windows": [{"row": 44, "col": 44}],
                    },
                ]
            ),
            encoding="utf-8",
        )
        cp = jdir / "m_prim.pt"
        cp.write_bytes(b"fake-prim")
        monkeypatch.setattr(vr, "resolve_checkpoint", lambda name, **k: (cp, vr.sha256_file(cp)))
        monkeypatch.setattr(
            vr,
            "load_flat_model",
            lambda path, sha=None, **kw: {"depth": 17, "sha256": vr.sha256_file(path), "container": "fake"},
        )

        # Track horizontal gradient sign of input CT stack seen by flat_read for forward reads!
        fwd_gx_log: dict[str, list[float]] = {"all": []}

        def _chiral_reader(stack, mask, reader, direction, **kwargs):
            m = np.asarray(mask, dtype=bool)
            mid = stack[stack.shape[0] // 2].astype(np.float32)
            gx = mid[:, 2:] - mid[:, :-2]
            interior = m[:, 2:] & m[:, :-2]
            if direction == "forward" and interior.any():
                fwd_gx_log["all"].append(float(np.mean(gx[interior])))
            if direction == "forward":
                p = np.where(mid > 115.0, np.clip(mid / 255.0, 0.55, 0.95), 0.15)
            else:
                p = np.full(m.shape, 0.05, dtype=np.float32)
            prob = (p * m).astype(np.float32)
            return {
                "probability": prob,
                "uint8": (np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8),
                "tta_views": 1,
            }

        monkeypatch.setattr(vr, "flat_read", _chiral_reader)
        jp.main(
            [
                "--job-dir",
                str(jdir),
                "--device",
                "cpu",
                "--checkpoint",
                str(cp),
                "--primary-label",
                "argus_v2",
                "--shifts",
                "-1,0,1",
                "--autofocus-shifts",
                "-1.0,0.0,1.0",
                "--local-autofocus",
                "all",
                "--autofocus-block-px",
                "16",
                "--upright-align",
                "--upright-convention",
                "neg_z_down",
                "--save-upright-maps",
                *extra_cli,
            ]
        )
        res = json.loads((jdir / "out" / "results.json").read_text(encoding="utf-8"))
        return res, fwd_gx_log

    res_off, gx_off = _run_job("run_off", [])
    res_on, gx_on = _run_job("run_on", ["--upright-recto-handed"])

    # Verify input CT horizontal gradient passed to flat_read stays identical for patch_pos (first half of calls)
    # and FLIPS SIGN for patch_neg (second half of calls), proving pre-inference input CT flip in job_pipeline!
    assert len(gx_off["all"]) == len(gx_on["all"]) and len(gx_off["all"]) >= 8
    half_calls = len(gx_off["all"]) // 2
    assert np.allclose(gx_on["all"][:half_calls], gx_off["all"][:half_calls], atol=1e-6)
    neg_pairs = list(zip(gx_off["all"][half_calls:], gx_on["all"][half_calls:], strict=True))
    assert all(a * b < 0.0 and abs(a + b) < 0.05 for a, b in neg_pairs), f"Unexpected gx pairs: {neg_pairs}"
    # Every fixed-shift call (whole-patch screen, Gate-1 sweep, AF Stage-1, Gate-2) is bit-exact negation!
    exact_neg_count = sum(1 for a, b in neg_pairs if a * b < 0.0 and abs(a + b) < 1e-5)
    assert exact_neg_count >= len(neg_pairs) - 1

    # patch_pos has normal_sign=+1, det=+1 -> MUST be bit-identical no-op!
    assert res_on["patch_pos"]["render"]["normal_sign"] == 1
    assert res_on["patch_pos"]["upright_alignment"]["recto_handed_enabled"] is True
    assert res_on["patch_pos"]["upright_alignment"]["handedness_fwd"]["handedness_det"] > 0.99
    assert res_on["patch_pos"]["upright_alignment"]["pre_inference_fliplr_fwd"] is False
    af_pos_off = res_off["patch_pos"]["autofocus_windows"]["patch_pos_r44_c44"]
    af_pos_on = res_on["patch_pos"]["autofocus_windows"]["patch_pos_r44_c44"]
    assert af_pos_on["upright_flip_h"] is False
    assert af_pos_on["upright_recto_handed"] is True
    assert af_pos_on["upright_primary_map_sha256"] == af_pos_off["upright_primary_map_sha256"]

    # patch_neg has normal_sign=-1, det=-1 -> MUST flip input CT BEFORE inference & produce mirrored upright TIF!
    assert res_on["patch_neg"]["render"]["normal_sign"] == -1
    assert res_on["patch_neg"]["upright_alignment"]["recto_handed_enabled"] is True
    assert res_on["patch_neg"]["upright_alignment"]["handedness_fwd"]["handedness_det"] < -0.99
    assert res_on["patch_neg"]["upright_alignment"]["pre_inference_fliplr_fwd"] is True
    af_neg_off = res_off["patch_neg"]["autofocus_windows"]["patch_neg_r44_c44"]
    af_neg_on = res_on["patch_neg"]["autofocus_windows"]["patch_neg_r44_c44"]
    assert af_neg_off["upright_flip_h"] is False
    assert af_neg_on["upright_flip_h"] is True
    assert af_neg_on["upright_recto_handed"] is True
    assert af_neg_on["upright_handedness_det"] < -0.99
    tif_neg_off = tifffile.imread(tmp_path / "run_off" / "out" / af_neg_off["upright_primary_map_path"])
    tif_neg_on = tifffile.imread(tmp_path / "run_on" / "out" / af_neg_on["upright_primary_map_path"])
    assert tif_neg_off.shape == tif_neg_on.shape
    # Because y_ramp creates an asymmetric probability pattern across cols, flipped upright TIF matches np.fliplr(off)!
    assert np.allclose(tif_neg_on.astype(np.float32), tif_neg_off[:, ::-1].astype(np.float32), atol=5.0)
    assert float(np.mean(np.abs(tif_neg_on.astype(np.float32) - tif_neg_off.astype(np.float32)))) > 10.0
