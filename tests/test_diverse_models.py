"""Unit tests for pure-NumPy/SciPy helpers in ``vesuvius_lab.diverse_models``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import diverse_models as dm

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_diverse_registry_loads_three_independent_families():
    reg = dm.load_diverse_registry(REPO_ROOT / "configs/models/diverse_ensemble_v1.json")
    models = reg["models"]
    assert {"argus_v3", "argus_v3_ik_clean", "reader_v3", "ink_8um_v8in", "hecate_9_6um"} <= set(models)
    families = {m["family"] for m in models.values()}
    assert families == {"hybrid_3d2d_unet", "resnet3d50_v8in", "hecate_3d_attn"}
    for name, spec in models.items():
        assert len(spec["sha256"]) == 64, f"Missing 64-hex sha256 for {name}"
        assert len(spec["revision"]) == 40, f"Missing 40-hex revision for {name}"
        assert spec["license"] == "MIT"


def test_v8in_gaussian_kernel_and_tile_positions():
    k = dm.v8in_gaussian_kernel(64, 1.0)
    assert k.shape == (64, 64) and k.dtype == np.float32
    assert float(k.max()) == pytest.approx(1.0)
    assert float(k[31, 31]) == pytest.approx(1.0, abs=1e-4)
    assert float(k[0, 0]) < float(k[31, 31])

    # Stack with one 100x100 valid island should yield tiles strictly inside the island
    stack = np.zeros((24, 140, 140), dtype=np.uint8)
    stack[:, 20:120, 30:130] = 120
    mask = dm.v8in_coverage_mask(stack)
    pts = dm.v8in_tile_positions(mask, tile_size=64, stride=21)
    assert len(pts) >= 4
    for y, x in pts:
        assert mask[y : y + 64, x : x + 64].all()
    # Restricting via eval_mask keeps only tiles touching that mask
    roi = np.zeros_like(mask)
    roi[25:35, 35:45] = True
    pts_roi = dm.v8in_tile_positions(mask, tile_size=64, stride=21, eval_mask=roi)
    assert 1 <= len(pts_roi) < len(pts)
    for y, x in pts_roi:
        assert roi[y : y + 64, x : x + 64].any()


def test_select_central_layers_forward_and_reverse_symmetry():
    # Layer index encoded directly in values 0..27
    vol = np.arange(28, dtype=np.uint8)[:, None, None] * np.ones((1, 8, 8), dtype=np.uint8)
    fwd = dm.select_central_layers(vol, 16, reverse=False)
    rev = dm.select_central_layers(vol, 16, reverse=True)
    assert fwd.shape == (16, 8, 8) and rev.shape == (16, 8, 8)
    # Central 16 of 28 is indices 6..21; reversed full Z selects 21..6 in descending order
    assert list(fwd[:, 0, 0]) == list(range(6, 22))
    assert list(rev[:, 0, 0]) == list(range(21, 5, -1))


def test_resample_stack_to_spacing_respects_tolerance_and_roundtrips_2d():
    vol = np.full((24, 128, 128), 150, dtype=np.uint8)
    # 9.5 um is within 2% of 9.6 um -> no resampling
    same, did = dm.resample_stack_to_spacing(vol, src_spacing_um=9.5, dst_spacing_um=9.6)
    assert not did and same.shape == vol.shape

    # 7.91 um differs by 17.6% from 9.6 um -> isotropic zoom to ~0.824x
    rs, did = dm.resample_stack_to_spacing(vol, src_spacing_um=7.91, dst_spacing_um=9.6)
    assert did and rs.dtype == np.uint8
    assert rs.shape == (20, 105, 105)
    assert int(rs[10, 50, 50]) == 150

    # Round-trip 2D probability map back to native shape
    prob_small = np.full((105, 105), 0.75, dtype=np.float32)
    prob_nat = dm.resize_map_2d(prob_small, (128, 128))
    assert prob_nat.shape == (128, 128) and float(prob_nat.mean()) == pytest.approx(0.75, abs=1e-4)


def test_hecate_hann_window_floor_and_axis_starts():
    w = dm.hecate_hann_window(64)
    assert w.shape == (64, 64) and float(w.min()) == pytest.approx(0.001)
    assert float(w.max()) == pytest.approx(1.0)
    assert dm.hecate_axis_starts(100, 64, 32) == [0, 32, 36]
    assert dm.hecate_axis_starts(50, 64, 32) == [0]


def test_hecate_masked_slab_eliminates_hole_halos_and_preserves_z_symmetry():
    # Perforated 9.362 um HerculeX-style patch with a 16x16 hole inside uniform 160 CT papyrus
    vol = np.full((24, 96, 96), 160, dtype=np.uint8)
    valid = np.ones((96, 96), dtype=bool)
    valid[32:48, 32:48] = False
    vol[:, ~valid] = 0

    slab, support_rs, did_rs = dm.sample_hecate_slab_masked(
        vol, valid, src_spacing_um=9.362, dst_spacing_um=9.6, depth=16, reverse=False
    )
    assert did_rs is True
    assert slab.shape[0] == 16
    # Every valid resampled pixel stays at exact 160 (zero dark hole-rim bleeding!)
    assert int(slab[:, support_rs].min()) == 160
    assert int(slab[:, ~support_rs].max()) == 0

    # Exact +n / -n Z symmetry on 24-layer 9.362 um and odd 31-layer 8.640 um stacks
    for depth_in, spacing in ((24, 9.362), (31, 8.640)):
        ramp = (np.arange(depth_in, dtype=np.uint8) * 6 + 20)[:, None, None] * np.ones(
            (1, 32, 32), dtype=np.uint8
        )
        fwd, _, _ = dm.sample_hecate_slab_masked(
            ramp, None, src_spacing_um=spacing, dst_spacing_um=9.6, depth=16, reverse=False
        )
        rev, _, _ = dm.sample_hecate_slab_masked(
            ramp, None, src_spacing_um=spacing, dst_spacing_um=9.6, depth=16, reverse=True
        )
        np.testing.assert_array_equal(fwd, rev[::-1])

    # Masked 2D back-resize preserves 0.80 probability up to the hole rim without zero dilution
    prob_rs = np.where(support_rs, 0.80, 0.0).astype(np.float32)
    prob_nat, cov_nat = dm.resize_map_2d_masked(prob_rs, support_rs, (96, 96))
    assert float(prob_nat[cov_nat].min()) == pytest.approx(0.80, abs=1e-4)
    assert float(prob_nat[~cov_nat].max()) == 0.0


def test_studio_softloss_registry_guard_and_tiling_helpers(tmp_path: Path):
    reg = dm.load_diverse_registry(REPO_ROOT / "configs/models/diverse_ensemble_v1.json")
    # Optional verifier requires explicit opt-in (strictly excluded from cross_scroll_v2)
    with pytest.raises(ValueError, match="optional verifier"):
        dm.get_model_spec(reg, "studio_softloss_20261023", allow_optional_verifiers=False)
    spec = dm.get_model_spec(reg, "studio_softloss_20261023", allow_optional_verifiers=True)
    assert spec["family"] == "deep_resunet_3d_studio"
    assert spec["trained_on_pherc0841"] is True
    assert len(spec["sha256"]) == 64

    w96 = dm.studio_hann_window(96)
    assert w96.shape == (96, 96) and w96.dtype == np.float32
    # At stride 48, the 4 overlapping 2D Hann96 quadrants form an exact partition of unity (= 1.0)!
    pou = w96[:48, :48] + w96[:48, 48:] + w96[48:, :48] + w96[48:, 48:]
    np.testing.assert_allclose(pou, np.ones((48, 48), dtype=np.float32), atol=1e-6)

    vol = np.arange(16 * 100 * 100, dtype=np.uint32).reshape(16, 100, 100) % 200
    tile = dm.studio_crop_tile(vol.astype(np.uint8), -16, -16, tile_size=128)
    assert tile.shape == (16, 128, 128)
    np.testing.assert_array_equal(tile[:, 16:116, 16:116], vol.astype(np.uint8))

    valid = np.zeros((200, 200), dtype=bool)
    valid[10:80, 10:80] = True
    origins = dm.studio_tile_origins((200, 200), core_size=96, stride=48, valid_mask=valid)
    assert (0, 0) in origins and (104, 104) not in origins

    # Direct URL cache reuse + SHA-256 verification works offline when cached
    import hashlib

    payload = b"fake-studio-weights"
    fake_spec = {
        "url": "https://example.invalid/model.safetensors",
        "filename": "studio-test.safetensors",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    (tmp_path / "studio-test.safetensors").write_bytes(payload)
    got = dm.fetch_verified_checkpoint(fake_spec, tmp_path)
    assert got == tmp_path / "studio-test.safetensors"


def test_v8in_coverage_mask_has_zero_border_erosion_and_matches_opencv_ellipse():
    # OpenCV MORPH_ELLIPSE (7,7) has 33 active cells (rows of width 1, 5, 7, 7, 7, 5, 1)
    fp = dm._elliptical_footprint(7)
    assert fp.shape == (7, 7) and int(fp.sum()) == 33
    assert fp.sum(axis=1).tolist() == [1, 5, 7, 7, 7, 5, 1]

    # All-valid 300x300 crop MUST remain 100% True (zero 3-px border erosion!)
    valid = np.ones((300, 300), dtype=bool)
    stack = np.full((24, 300, 300), 100, dtype=np.uint8)
    cov = dm.v8in_coverage_mask(stack, valid)
    assert bool(cov.all())
    assert len(dm.v8in_tile_positions(cov, tile_size=64, stride=21)) == len(
        dm.v8in_tile_positions(valid, tile_size=64, stride=21)
    )
    assert len(dm.v8in_tile_positions(cov, tile_size=64, stride=32)) == len(
        dm.v8in_tile_positions(valid, tile_size=64, stride=32)
    )


def test_studio_crop_tile_matches_upstream_reflect_when_pad_ge_tile_size():
    """Regression (#107/#109): border tiles with pad >= tile.shape (e.g. y=144 on 192x192) must reflect."""
    rng = np.random.default_rng(17)
    vol = rng.integers(10, 200, size=(16, 192, 192), dtype=np.uint8)
    for y in (0, 48, 96, 144):
        for x in (0, 48, 96, 144):
            yy, xx = y - 16, x - 16
            raw = vol[:, max(0, yy) : min(192, yy + 128), max(0, xx) : min(192, xx + 128)]
            pad = (
                (0, 0),
                (max(0, -yy), max(0, yy + 128 - 192)),
                (max(0, -xx), max(0, xx + 128 - 192)),
            )
            expected = np.pad(raw, pad, mode="reflect") if any(a or b for a, b in pad) else raw
            got = dm.studio_crop_tile(vol, yy, xx, tile_size=128)
            np.testing.assert_array_equal(got, expected)

    # Also verify pad > tile.shape down to degenerate spatial size 1 and 2
    for sz in (1, 2, 16):
        small = rng.integers(0, 200, size=(16, sz, sz), dtype=np.uint8)
        got_s = dm.studio_crop_tile(small, -16, -16, tile_size=128)
        exp_s = np.pad(small, ((0, 0), (16, 112 - sz), (16, 112 - sz)), mode="reflect")
        np.testing.assert_array_equal(got_s, exp_s)
