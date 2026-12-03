"""Tests for KA-3D Arm T ("Teacher-in-the-Crop") cube-local 3D ink inference & provenance firewall."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_arm_t as arm_t

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_multiwrap_cube(
    shape: tuple[int, int, int] = (64, 64, 64),
    wrap_xs: tuple[float, ...] = (18.0, 32.0, 46.0),
    tilt_xy: float = 0.0,
    pinch: bool = False,
) -> np.ndarray:
    """Create a synthetic raw CT cube with bright papyrus wraps (optional tilt & inter-wrap pinch)."""
    d, h, w = shape
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    vol = np.full(shape, 25.0, dtype=np.float32)
    yc = (h - 1) * 0.5
    for idx, x0 in enumerate(wrap_xs):
        x_center = x0 + tilt_xy * (yy - yc)
        if pinch and idx == 1:
            # Local pinch bringing wrap 1 within 3 vx of wrap 0 near center
            r2 = ((zz - d * 0.5) / 8.0) ** 2 + ((yy - h * 0.5) / 8.0) ** 2
            x_center = x_center - 6.0 * np.exp(-0.5 * r2)
        vol = np.maximum(vol, 25.0 + 155.0 * np.exp(-0.5 * ((xx - x_center) / 1.5) ** 2))
    return vol.astype(np.float32)


def test_arm_t_crop_physical_budget_guard() -> None:
    assert arm_t.validate_crop_physical_budget((256, 256, 256), 9.362) < 2.5
    assert arm_t.validate_crop_physical_budget((192, 192, 192), 9.362) < 2.5
    with pytest.raises(ValueError, match="<= 2.50 mm"):
        arm_t.validate_crop_physical_budget((272, 256, 256), 9.362)


def test_arm_t_provenance_firewall_blocks_tainted_and_unknown_ckpts(tmp_path: Path) -> None:
    # Arbitrary unknown file must be rejected
    fake = tmp_path / "unknown.pth"
    fake.write_bytes(b"not a verified stock checkpoint")
    with pytest.raises(ValueError, match="PROVENANCE VIOLATION"):
        arm_t.assert_arm_t_checkpoint_provenance(fake)

    # All 5 GP-tainted hard-neg SHAs must be explicitly in BANNED_GP_TAINTED_SHAS and disjoint from allowed
    assert len(arm_t.BANNED_GP_TAINTED_SHAS) == 5
    assert arm_t.BANNED_GP_TAINTED_SHAS.isdisjoint(arm_t.ALLOWED_ARM_T_SHAS)
    assert len(arm_t.ALLOWED_ARM_T_SHAS) == 2
    assert len(arm_t.UNVERIFIED_THIRD_PARTY_SHAS) == 1

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        arm_t.assert_arm_t_checkpoint_provenance(tmp_path / "does_not_exist.pth")


def test_dominant_sheet_frame_right_handed_and_upright() -> None:
    # Vertical wraps normal along X -> e_n ~= (0, 0, 1), e_v ~= (1, 0, 0), det_xyz == +1.0
    cube = _make_multiwrap_cube((64, 64, 64), wrap_xs=(18.0, 32.0, 46.0), tilt_xy=0.25)
    frame = arm_t.compute_dominant_sheet_frame(cube, downsample=1, sigma_f=1.0, rho_n=3.0)
    assert abs(frame.det_xyz - 1.0) < 1e-5
    assert frame.nematic_coherence > 0.70
    # e_v must align strongly with +Z scroll axis (1, 0, 0)
    assert float(frame.e_v_zyx[0]) > 0.95
    # Exact orthonormality
    basis = np.stack([frame.e_n_zyx, frame.e_v_zyx, frame.e_u_zyx], axis=0)
    assert np.allclose(basis @ basis.T, np.eye(3), atol=1e-6)


def test_quadratic_foliation_and_air_gated_3d_splat_roundtrip() -> None:
    # Parabolic curved 3-wrap synthetic cube (tests 5-param quadratic foliation + air-gap gating!)
    d, h, w = 64, 64, 64
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    dz = (zz - 31.5) / 31.5
    dy = (yy - 31.5) / 31.5
    bend = -4.0 * (dz * dz) + 1.5 * dy
    cube = np.full((d, h, w), 20.0, dtype=np.float32)
    for x0 in (16.0, 32.0, 48.0):
        cube = np.maximum(cube, 20.0 + 165.0 * np.exp(-0.5 * ((xx - (x0 + bend)) / 1.5) ** 2))

    frame = arm_t.compute_dominant_sheet_frame(cube, downsample=1, sigma_f=1.0, rho_n=3.0)
    ct_svu, ib = arm_t.resample_cube_to_svu(cube, frame, device="cpu")
    phi_vu, coef, n_planar = arm_t.fit_quadratic_foliation_in_svu(ct_svu, ib, downsample=1, rho_n=3.0)
    assert n_planar > 500
    # Quadratic v^2 curvature coef[2] must recover negative bend cleanly!
    assert abs(float(coef[2])) > 2.0

    sheets, p_th = arm_t.build_foliation_sheets(ct_svu, ib, phi_vu, s_stride=4, min_sheet_area=400)
    assert len(sheets) >= 3

    # Paint ink ONLY on the foliation slice closest to the middle wrap (s_offset ~= 32)
    mid_idx = int(np.argmin([abs(s.s_offset - 32.0) for s in sheets]))
    probs = []
    valids = []
    for i, s in enumerate(sheets):
        p = np.zeros(ct_svu.shape[1:], dtype=np.float32)
        if i == mid_idx:
            p[16:48, 16:48] = 0.92
        probs.append(p)
        valids.append(s.valid_vu)

    prob_zyx = arm_t.splat_sheets_to_cube(
        sheets, probs, valids, frame, cube.shape, ct_svu.shape,
        ct_svu=ct_svu, papyrus_thresh=p_th, splat_sigma_vx=1.5, splat_radius_vx=2,
    )
    assert prob_zyx.shape == cube.shape
    # Center of middle sheet near x=32 must carry strong ink probability while air gap near x=24 stays ~0
    assert float(prob_zyx[24:40, 24:40, 29:35].max()) > 0.70
    assert float(prob_zyx[24:40, 24:40, 23:25].max()) < 0.05


def test_det1_oriented_slabs_exact_unflip_roundtrip() -> None:
    rng = np.random.default_rng(7)
    slab = rng.uniform(0, 1, size=(17, 32, 32)).astype(np.float32)
    oriented = arm_t.build_det1_oriented_slabs(slab, four_way=True)
    assert len(oriented) == 4
    center_slice = slab[8]
    for name, arr, unflip in oriented:
        assert arr.shape == slab.shape
        # Unflipping the center slice of the oriented slab must recover exact original spatial layout!
        recovered = unflip(arr[8])
        assert np.allclose(recovered, center_slice, atol=0.0), f"Unflip failed for {name}"


def test_job_ka3d_arm_t_gp_holdout_guard_and_dry_test(tmp_path: Path) -> None:
    from vesuvius_lab import tifxyz

    job_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "job_ka3d_arm_t.py"
    spec = importlib.util.spec_from_file_location("job_ka3d_arm_t_test", job_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Known-answer targets must pass GP holdout guard
    for t_spec in mod.KNOWN_ANSWER_TARGETS.values():
        mod._enforce_gp_holdout_bounds(t_spec, t_spec["roi_zyx_start"], t_spec["roi_zyx_size"])

    # Any ROI touching PHerc0211 z >= 12944 MUST raise ValueError!
    with pytest.raises(ValueError, match="GP HOLDOUT VIOLATION"):
        mod._enforce_gp_holdout_bounds(mod.KNOWN_ANSWER_TARGETS["PHerc0211_crop1711"], [12800, 3500, 3000], [256, 256, 256])

    # Exercise _project_3d_volume_onto_mesh directly on a synthetic Tifxyz mesh (catches [3,H,W] axis bugs!)
    gh, gw = 5, 5
    stride = 4.0
    rr, cc = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full((gh, gw), 16.0, dtype=np.float32), cc * stride + 8.0, rr * stride + 8.0], axis=0)
    mesh = tifxyz.Tifxyz(xyz=xyz, valid=np.ones((gh, gw), dtype=bool), stride=stride, meta={})
    pred_vol = np.zeros((32, 32, 32), dtype=np.float32)
    pred_vol[:, :, 15:18] = 0.85
    proj = mod._project_3d_volume_onto_mesh(pred_vol, (0, 0, 0), mesh, pitch_um=9.362, normal_shift_um=0.0)
    assert proj["covered_px"] > 100
    assert float(proj["map_2d"][proj["mask_2d"]].mean()) > 0.80
    proj_disp = mod._project_3d_volume_onto_mesh(pred_vol, (0, 0, 0), mesh, pitch_um=9.362, normal_shift_um=48.0)
    assert float(proj_disp["map_2d"][proj_disp["mask_2d"]].mean()) < 0.05

    # Run synthetic dry-test end-to-end
    out_tar = tmp_path / "ka3d_dry.tar.gz"
    done = tmp_path / "DONE"
    res = mod.run_ka3d_arm_t_benchmark(
        work_dir=tmp_path / "work",
        out_tar=out_tar,
        done_sentinel=done,
        models=[],
        targets=[],
        synthetic_dry_test=True,
        device="cpu",
    )
    assert res["status"] == "ALL_KA3D_ARM_T_DONE"
    assert out_tar.is_file() and done.is_file()
    assert hashlib.sha256(out_tar.read_bytes()).hexdigest() == res["tar_sha256"]
    summary = json.loads((tmp_path / "work" / "KA3D_ARM_T_RESULTS.json").read_text(encoding="utf-8"))
    assert summary["locality"]["passed"] is True
    assert summary["locality"]["max_abs_diff"] <= 1e-6


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_arm_t_predictor_with_stock_reader_v3_locality() -> None:
    r3 = Path(r"D:\vesuvius_data\checkpoints\domenicor046--reader-v3\aee1d64bced4eb35546348f3d276b9e2a0b99c46\reader-v3.pth")
    if not r3.is_file():
        pytest.skip("Local stock reader-v3 checkpoint not present on this host")
    predictor = arm_t.ArmTPredictor([r3], device="cpu", four_way=False, s_stride=8, min_sheet_area=200)
    loc = arm_t.verify_arm_t_crop_locality(predictor, crop_size=64, atol=1e-6)
    assert loc["passed"] is True
    assert loc["max_abs_diff"] <= 1e-6


def test_arm_t_lazy_torch_import() -> None:
    # Sanity check that module docstring/imports do not eagerly require torch in non-torch env
    if not HAS_TORCH:
        assert "torch" not in sys.modules
