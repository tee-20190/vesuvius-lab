"""Unit tests for programmatic 3D polar wrap tracking, isometric flattening, and off-sheet controls."""

from __future__ import annotations

import numpy as np
import pytest

from vesuvius_lab import catalog, unwrap


def test_valley_wall_prevents_jump_to_brighter_neighbor_wrap() -> None:
    """Even when a neighbor wrap is brighter, the hard valley wall prevents crossing."""
    t_len, r_len = 80, 60
    cos_tr = np.zeros((t_len, r_len), dtype=np.float32)
    r_grid = np.arange(r_len, dtype=np.float32)[None, :]
    # Wrap A at r = 20 (amplitude 210), Wrap B at r = 34 (amplitude 255), deep zero valley around r = 27.
    wrap_a = 210.0 * np.exp(-0.5 * ((r_grid - 20.0) / 2.0) ** 2)
    wrap_b = 255.0 * np.exp(-0.5 * ((r_grid - 34.0) / 2.0) ** 2)
    cos_tr[:] = np.maximum(wrap_a, wrap_b)

    path, valid = unwrap.track_valley_walled_1d(
        cos_tr, r_init=20, valley_thresh=115.0, max_step=2, smooth_w=8.0
    )
    assert valid.all()
    assert np.max(np.abs(path - 20.0)) < 0.25


def test_3d_polar_wrap_tracking_and_deduplication() -> None:
    """Synthetic 3D concentric cosine spiral recovers distinct wraps accurately."""
    n_z, h, w = 24, 160, 160
    z0_coords = np.arange(n_z, dtype=np.float64) * 4.0
    cx = np.full(n_z, 80.0, dtype=np.float64)
    cy = np.full(n_z, 80.0, dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rr = np.sqrt((xx - 80.0) ** 2 + (yy - 80.0) ** 2)

    # Three crisp concentric wraps with period 14 px at radii 28, 42, 56 (gently expanding with z).
    cos_vol = np.zeros((n_z, h, w), dtype=np.float32)
    for zi in range(n_z):
        shift = 0.08 * zi
        phase = 2.0 * np.pi * (rr - shift) / 14.0
        cos_vol[zi] = np.clip(127.5 + 127.5 * np.cos(phase), 0.0, 255.0)

    thetas = np.deg2rad(np.linspace(180.0, 360.0, 181))
    wraps = unwrap.track_3d_polar_wraps(
        cos_vol,
        z0_coords=z0_coords,
        ux_scale=cx,
        uy_scale=cy,
        y_origin=0.0,
        x_origin=0.0,
        scale_factor=2.0,
        thetas=thetas,
        r_min_scale=20.0,
        r_max_scale=65.0,
        anchor_z0=float(z0_coords[n_z // 2]),
        zone="synth_arc",
        min_peak_sep_scale=7,
        min_median_sep_l0=14.0,
        smooth_sigma_z=1.0,
        smooth_sigma_theta=1.5,
    )
    assert len(wraps) == 3
    expected_r0 = [56.0, 84.0, 112.0]  # scale_factor=2.0 * [28, 42, 56]
    for wrap_obj, exp_r in zip(wraps, expected_r0):
        assert abs(wrap_obj.seed_r0_l0 - exp_r) <= 3.0
        assert wrap_obj.valid_frac > 0.99
        assert wrap_obj.mean_cos > 240.0


def test_isometric_surface_grid_preserves_spacing_and_inward_normals() -> None:
    """A cylinder of radius 200 L0 vx flattens with du ~ 1.0, dv ~ 1.0, and unit inward normals."""
    z0_sampled = np.arange(0, 64, 4, dtype=np.float64)
    z0_full = np.arange(0, 61, 1, dtype=np.float64)
    thetas = np.deg2rad(np.linspace(200.0, 340.0, 141))
    r_surf = np.full((len(z0_sampled), len(thetas)), 200.0, dtype=np.float64)
    ux = np.full(len(z0_full), 500.0, dtype=np.float64)
    uy = np.full(len(z0_full), 500.0, dtype=np.float64)

    grid = unwrap.build_isometric_surface_grid(
        r_surf,
        z0_sampled=z0_sampled,
        thetas=thetas,
        z0_full=z0_full,
        ux_full_l0=ux,
        uy_full_l0=uy,
        normal_smooth_px=4.0,
    )
    xyz, normal, m = grid["xyz"], grid["normal"], grid["metrics"]
    assert xyz.shape[0] == 3 and normal.shape == xyz.shape
    assert abs(m["mean_du_l0"] - 1.0) < 0.02
    assert abs(m["mean_dv_l0"] - 1.0) < 0.02
    assert m["inward_alignment_frac"] == 1.0

    # Unit-length normals pointing directly toward (500, 500)
    norms = np.sqrt((normal**2).sum(axis=0))
    assert np.allclose(norms, 1.0, atol=1e-4)
    inw_x = 500.0 - xyz[0]
    inw_y = 500.0 - xyz[1]
    inw_len = np.sqrt(inw_x**2 + inw_y**2)
    cos_align = (normal[0] * inw_x + normal[1] * inw_y) / inw_len
    assert float(cos_align.mean()) > 0.995


def test_off_sheet_window_spec_excludes_nominal_surface() -> None:
    spec = unwrap.off_sheet_window_spec(input_depth=17, off_shift=12)
    assert spec["off_sheet"] is True
    assert spec["contains_nominal_surface"] is False
    assert 0 in spec["on_sheet_center_offsets"]
    assert 0 not in spec["off_sheet_plus_offsets"]
    assert 0 not in spec["off_sheet_minus_offsets"]
    assert len(spec["off_sheet_plus_offsets"]) == 17
    assert len(spec["off_sheet_minus_offsets"]) == 17

    with pytest.raises(ValueError, match="must exceed"):
        unwrap.off_sheet_window_spec(input_depth=17, off_shift=8)


def test_pherc1203_prize_guard_blocks_2um_rescan() -> None:
    catalog.validate_prize_volume("PHerc1203", "20250820131727", track="first_letters")
    with pytest.raises(ValueError, match="higher-resolution|not an eligible|eligible"):
        catalog.validate_prize_volume("PHerc1203", "20260319130212", track="first_letters")
