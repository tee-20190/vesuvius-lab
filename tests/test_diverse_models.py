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
