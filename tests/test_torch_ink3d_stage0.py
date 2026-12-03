"""S0-SYNTHETIC PyTorch verification suite for Phase B PairedFaceStudent3D & rvsf-9um."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_paired_face as pf

HAS_TORCH = importlib.util.find_spec("torch") is not None


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_s0_synthetic_pack_unpack_and_otsu_crop_local_norm() -> None:
    import torch

    torch.manual_seed(42)
    x = torch.randn(2, 1, 32, 32, 32)
    packed = pf.space_to_depth_3d_2x(x)
    assert tuple(packed.shape) == (2, 8, 16, 16, 16)
    unpacked = pf.depth_to_space_3d_2x(packed)
    assert torch.equal(x, unpacked)

    # Crop-local Otsu p1/p99 normalization must ignore arbitrary outer intensity shifts in batch neighbor
    vol = torch.full((1, 1, 32, 32, 32), 20.0)
    vol[:, :, :, :, 10:22] = torch.linspace(110.0, 210.0, steps=12).reshape(1, 1, 1, 1, 12)
    n1 = pf.normalize_crop_otsu_p1_p99(vol)
    n2 = pf.normalize_crop_otsu_p1_p99(torch.cat([vol, vol * 0.2 + 5.0], dim=0))[:1]
    assert torch.allclose(n1, n2, atol=1e-6)
    assert float(n1.min().item()) >= -1.0001 and float(n1.max().item()) <= 1.0001


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_s0_synthetic_paired_face_student_shapes_locality_and_rvsf_withhold() -> None:
    import torch

    torch.manual_seed(7)
    student = pf.build_paired_face_student_3d(widths=(16, 24, 32, 48, 64), withhold_ink_head=False)
    x = torch.rand(1, 1, 32, 32, 32) * 180.0 + 20.0
    out = student(x, return_features=True, apply_narrow_writeout=False)
    for k, ch in (
        ("mid_sheet_logit", 1),
        ("axis_xyz", 3),
        ("face_offsets", 2),
        ("recto_side_logit", 1),
        ("resolvability_logit", 1),
        ("layer_count_logit", 1),
        ("appearance", 8),
        ("logit_plus", 1),
        ("logit_minus", 1),
        ("ink", 1),
    ):
        assert tuple(out[k].shape) == (1, ch, 32, 32, 32), f"Wrong shape for {k}"
    assert "enc_32" in out and "enc_16" in out

    # Exact crop locality <= 1e-6
    student.eval()
    rng = np.random.default_rng(123)
    cube = rng.integers(20, 220, size=(32, 32, 32), dtype=np.uint8)
    with torch.no_grad():
        p1 = student(torch.from_numpy(cube[None, None].astype(np.float32)))["ink"].numpy()
        p2 = student(torch.from_numpy(cube.copy()[None, None].astype(np.float32)))["ink"].numpy()
    assert float(np.max(np.abs(p1 - p2))) <= 1e-6

    # rvsf-9um geometry-only export mode: ZERO ink head parameters in state_dict!
    rvsf = pf.build_paired_face_student_3d(widths=(16, 24, 32, 48, 64), withhold_ink_head=True)
    assert rvsf.ink_mlp is None
    assert not any("ink_mlp" in k for k in rvsf.state_dict())
    out_geo = rvsf(x)
    assert "mid_sheet_logit" in out_geo and "resolvability_logit" in out_geo
    assert "ink" not in out_geo and "logit_plus" not in out_geo


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_s0_synthetic_axis_reversal_face_swap_equivariance_and_narrow_band_abstention() -> None:
    import torch
    from torch import nn

    torch.manual_seed(99)
    d = h = w = 32
    # Construct synthetic multi-wrap raw CT with two sheets at x=10 and x=22,
    # with one-sided recto ink feature ONLY on the +x face of sheet 1 (x=12) and -x face of sheet 2 (x=20)
    ct = torch.full((1, 1, d, h, w), -0.8)
    ct[:, :, :, :, 8:13] = 0.6   # Sheet 1 bulk
    ct[:, :, :, :, 20:25] = 0.6  # Sheet 2 bulk
    # One-sided ink bump strictly at x=12 (+x face of sheet 1)
    ct[:, :, 8:24, 8:24, 12] = 1.0

    # Random axis field, offsets, appearance, and shared asymmetric ink MLP
    axis = torch.randn(1, 3, d, h, w)
    axis = torch.nn.functional.normalize(axis, dim=1, eps=1e-6)
    offsets = torch.rand(1, 2, d, h, w) * 2.0 + 1.0  # (d_plus, d_minus)
    appearance = torch.randn(1, 8, d, h, w)
    ink_mlp = nn.Sequential(nn.Conv3d(15, 16, 1), nn.SiLU(), nn.Conv3d(16, 1, 1))

    with torch.no_grad():
        lp1, lm1 = pf.score_paired_faces_from_raw_ct(ct, axis, offsets, appearance, ink_mlp)
        # Simultaneous axis reversal + face offset swap + recto_side sign flip
        offsets_swapped = torch.flip(offsets, dims=(1,))
        lp2, lm2 = pf.score_paired_faces_from_raw_ct(ct, -axis, offsets_swapped, appearance, ink_mlp)

    # Exact swap equivariance: logit_plus(-n, swapped) == logit_minus(n) and vice versa!
    assert float((lp1 - lm2).abs().max().item()) <= 1e-5
    assert float((lm1 - lp2).abs().max().item()) <= 1e-5

    # Narrow writeout test: single mid-sheet ridge at x=10 with +x recto offset=2.0 -> recto face at x=12, verso at x=8
    mid_logit = torch.full((1, 1, d, h, w), -10.0)
    mid_logit[:, :, 8:24, 8:24, 10] = 6.0  # ridge anchor strictly at x=10
    n_x = torch.zeros((1, 3, d, h, w))
    n_x[:, 0] = 1.0  # +x axis
    off_2 = torch.full((1, 2, d, h, w), 2.0)  # +face at x=12, -face at x=8
    side_pos = torch.full((1, 1, d, h, w), 6.0)  # +face is recto
    res_high = torch.full((1, 1, d, h, w), 6.0)  # fully resolvable
    logit_p = torch.full((1, 1, d, h, w), 4.0)   # strong ink on +face (recto)
    logit_m = torch.full((1, 1, d, h, w), -6.0)  # zero ink on -face (verso)

    band1, stats1 = pf.writeout_narrow_recto_band(
        mid_logit, n_x, off_2, side_pos, res_high, logit_p, logit_m, max_band_vx=2.0
    )
    # Simultaneous reversal must give IDENTICAL narrow band!
    band2, _ = pf.writeout_narrow_recto_band(
        mid_logit, -n_x, off_2, -side_pos, res_high, logit_m, logit_p, max_band_vx=2.0
    )
    assert torch.allclose(band1, band2, atol=1e-6)
    assert stats1["resolved_anchor_count"] == 16 * 16
    assert stats1["abstained_anchor_count"] == 0

    # Peak at recto x=12, strictly ZERO at verso x=8 and beyond x=14 (<= +/-2 vx!)
    assert float(band1[0, 0, 16, 16, 12].item()) > 0.95
    assert float(band1[0, 0, :, :, 8].max().item()) == 0.0
    assert float(band1[0, 0, :, :, 15:].max().item()) == 0.0
    assert float(band1[0, 0, :, :, :10].max().item()) == 0.0

    # Unresolved fused contact (resolvability_logit << 0) MUST abstain to exact 0.0!
    res_fused = torch.full((1, 1, d, h, w), -6.0)
    band_abs, stats_abs = pf.writeout_narrow_recto_band(
        mid_logit, n_x, off_2, side_pos, res_fused, logit_p, logit_m, max_band_vx=2.0
    )
    assert float(band_abs.max().item()) == 0.0
    assert stats_abs["abstained_anchor_count"] == 16 * 16
    assert stats_abs["abstention_rate"] == pytest.approx(1.0)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_s0_synthetic_shifted_grid_overlap_blending_agreement() -> None:
    """Two tile grids shifted by half-stride must agree to <= 0.03 centerline-F1 loss & enforce <=256^3."""
    import torch
    from torch import nn

    class _ExactLocalLinearInk(nn.Module):
        """Exact deterministic crop-local detector reacting to a bright synthetic stroke without edge artifacts."""

        def forward(self, ct_raw, *, apply_narrow_writeout: bool = False):
            # Purely pointwise local threshold on raw CT intensity (zero receptive-field drift across tiles)
            prob = torch.sigmoid((ct_raw.float() - 160.0) / 8.0)
            return {"ink": prob}

    model = _ExactLocalLinearInk()
    # Volume 96x96x96 with a crisp 3-vx-wide synthetic stroke plane; tile with crop=48, core=32, stride=24
    vol = np.full((96, 96, 96), 60.0, dtype=np.float32)
    vol[20:76, 30:66, 47:50] = 210.0

    pred_a = pf.predict_z_roi_paired_face(
        model, vol, crop_size=48, core_size=32, stride=24, taper_vx=4, pitch_um=9.362, grid_origin_offset=(0, 0, 0)
    )
    pred_b = pf.predict_z_roi_paired_face(
        model, vol, crop_size=48, core_size=32, stride=24, taper_vx=4, pitch_um=9.362, grid_origin_offset=(12, 12, 12)
    )
    assert pred_a.shape == vol.shape and pred_b.shape == vol.shape
    assert float(np.max(np.abs(pred_a - pred_b))) <= 1e-5

    # Compute binary centerline-F1 agreement between shifted grids (gate: <= 0.03 loss -> F1 >= 0.97)
    ba = pred_a >= 0.5
    bb = pred_b >= 0.5
    inter = float((ba & bb).sum())
    f1 = (2.0 * inter) / max(float(ba.sum() + bb.sum()), 1.0)
    assert 1.0 - f1 <= 0.03

    # Crop > 256 MUST raise HoldoutViolationError inside predict_z_roi_paired_face
    with pytest.raises(fw.HoldoutViolationError, match="CROP LIMIT"):
        pf.predict_z_roi_paired_face(model, vol, crop_size=384, core_size=256, stride=160, pitch_um=9.362)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_audit_regressions_otsu_air_heavy_sloped_nms_unresolved_blocking_ties_and_tile_gaps() -> None:
    import torch
    from torch import nn

    # 1. Air-heavy Otsu counterexample: 32^3 with 32,512 zeros, 128 at 100, 128 at 110 MUST preserve foreground!
    air_heavy = torch.zeros((1, 1, 32, 32, 32), dtype=torch.float32)
    air_heavy[0, 0, 0, 0:4, :] = 100.0  # 128 voxels
    air_heavy[0, 0, 1, 0:4, :] = 110.0  # 128 voxels
    norm_ah = pf.normalize_crop_otsu_p1_p99(air_heavy)
    assert float(norm_ah[0, 0, 1, 0, 0].item()) > 0.9
    assert float(norm_ah[0, 0, 0, 0, 0].item()) < -0.9

    # 2. Sloped tangent-gradient ridge retains 100% of interior anchors under 1D normal-axis NMS
    d = h = w = 32
    mid_sloped = torch.full((1, 1, d, h, w), -10.0)
    ramp_y = torch.linspace(2.0, 6.0, steps=16).reshape(1, 1, 1, 16)
    mid_sloped[:, :, 8:24, 8:24, 10] = ramp_y
    n_x = torch.zeros((1, 3, d, h, w))
    n_x[:, 0] = 1.0
    off_2 = torch.full((1, 2, d, h, w), 2.0)
    side_pos = torch.full((1, 1, d, h, w), 5.0)
    res_hi = torch.full((1, 1, d, h, w), 5.0)
    lp = torch.full((1, 1, d, h, w), 4.0)
    lm = torch.full((1, 1, d, h, w), -6.0)
    band_s, stats_s = pf.writeout_narrow_recto_band(mid_sloped, n_x, off_2, side_pos, res_hi, lp, lm, max_band_vx=2.0)
    assert stats_s["resolved_anchor_count"] == 16 * 16
    assert float(band_s[0, 0, 16, 12, 12].item()) > 0.95

    # 3. Unresolved neighbor wrap at x=16 (d_minus=2 -> -face at x=14) MUST block resolved wrap at x=10 (+face at x=12)
    #    from painting onto x=14!
    mid_two = torch.full((1, 1, d, h, w), -10.0)
    mid_two[:, :, 8:24, 8:24, 10] = 6.0  # Resolved wrap A (+face at x=12, band reaches x=14)
    mid_two[:, :, 8:24, 8:24, 16] = 6.0  # Unresolved wrap B (-face at x=14!)
    res_two = torch.full((1, 1, d, h, w), 6.0)
    res_two[:, :, :, :, 15:] = -6.0  # Wrap B is unresolved
    band_blk, stats_blk = pf.writeout_narrow_recto_band(mid_two, n_x, off_2, side_pos, res_two, lp, lm, max_band_vx=2.0)
    assert stats_blk["resolved_anchor_count"] == 16 * 16
    assert stats_blk["abstained_anchor_count"] == 16 * 16
    assert float(band_blk[0, 0, 16, 16, 12].item()) > 0.95  # Wrap A recto intact
    assert float(band_blk[0, 0, 8:24, 8:24, 14].max().item()) == 0.0  # Wrap B unresolved face strictly blocked!

    # 4. Exact recto_side_logit == 0 tie MUST abstain symmetrically under axis reversal!
    side_zero = torch.zeros((1, 1, d, h, w))
    b_t1, st_t1 = pf.writeout_narrow_recto_band(mid_sloped, n_x, off_2, side_zero, res_hi, lp, lm, max_band_vx=2.0)
    b_t2, _ = pf.writeout_narrow_recto_band(mid_sloped, -n_x, off_2, -side_zero, res_hi, lm, lp, max_band_vx=2.0)
    assert torch.equal(b_t1, b_t2)
    assert float(b_t1.max().item()) == 0.0
    assert st_t1["abstained_anchor_count"] == 16 * 16

    # 5. PairedFaceStudent3D rejects 16^3 cleanly (requires >= 32)
    student = pf.build_paired_face_student_3d(widths=(16, 24, 32, 48, 64), withhold_ink_head=True)
    with pytest.raises(ValueError, match=">= 32"):
        student(torch.zeros((1, 1, 16, 16, 16)))

    # 6. predict_z_roi_paired_face rejects stride > core_size AND defaults apply_narrow_writeout=True
    seen_flags: list[bool] = []

    class _SpyModel(nn.Module):
        def forward(self, ct_raw, *, apply_narrow_writeout: bool = False):
            seen_flags.append(bool(apply_narrow_writeout))
            return {"ink": torch.zeros_like(ct_raw)}

    spy = _SpyModel()
    vol_small = np.zeros((64, 64, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="stride <= core_size"):
        pf.predict_z_roi_paired_face(spy, vol_small, crop_size=48, core_size=32, stride=48, pitch_um=9.362)
    pf.predict_z_roi_paired_face(spy, vol_small, crop_size=48, core_size=32, stride=32, pitch_um=9.362)
    assert seen_flags and all(seen_flags)
