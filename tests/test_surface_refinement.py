"""Unit & parity tests for z-peak surface refinement, voxel-size resampling, and dual-polarity gating."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr


def _load_script_module(rel_path: str, module_name: str):
    script_path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_sheet_stack(
    height: int,
    width: int,
    offsets: list[int],
    peak_field: np.ndarray,
    *,
    baseline: float = 90.0,
    amp: float = 55.0,
    sigma_z: float = 2.0,
    noise_std: float = 2.0,
    seed: int = 123,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = np.array(offsets, dtype=np.float32)[:, None, None]
    ridge = baseline + amp * np.exp(-0.5 * ((z - peak_field[None, :, :]) / sigma_z) ** 2)
    if noise_std > 0:
        ridge = ridge + rng.normal(0.0, noise_std, size=ridge.shape).astype(np.float32)
    return np.rint(np.clip(ridge, 0.0, 255.0)).astype(np.uint8)


def _cylindrical_mesh(
    grid_h: int = 32,
    grid_w: int = 32,
    stride: int = 20,
    radius: float = 1000.0,
    axis_xy: tuple[float, float] = (3000.0, 3000.0),
) -> tifxyz.Tifxyz:
    """Create an exact circular cylinder mesh around ``axis_xy`` with arc spacing ``stride``."""
    rr, cc = np.indices((grid_h, grid_w), dtype=np.float64)
    dtheta = float(stride) / float(radius)
    theta = (cc - grid_w / 2.0) * dtheta
    x = axis_xy[0] + radius * np.cos(theta)
    y = axis_xy[1] + radius * np.sin(theta)
    z = 1000.0 + rr * float(stride)
    xyz = np.stack([x, y, z]).astype(np.float32)
    return tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((grid_h, grid_w), dtype=bool),
        stride=float(stride),
        meta={"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride]},
    )


def _flat_mesh(grid_h: int = 24, grid_w: int = 24, stride: int = 10) -> tifxyz.Tifxyz:
    rr, cc = np.indices((grid_h, grid_w), dtype=np.float32)
    x = 200.0 + cc * float(stride)
    y = 300.0 + rr * float(stride)
    z = np.full((grid_h, grid_w), 500.0, dtype=np.float32)
    xyz = np.stack([x, y, z])
    return tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((grid_h, grid_w), dtype=bool),
        stride=float(stride),
        meta={"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride]},
    )


# ------------------------------------------------------------------------------------------
# (a) Regularized local CT z-peak surface snapping & pre-read flat-sheet quality metrics
# ------------------------------------------------------------------------------------------


def test_flat_sheet_quality_metrics_reports_peak_offsheet_and_prominence() -> None:
    offsets = list(range(-12, 13))
    good = np.ones((128, 128), dtype=bool)
    centered = _synthetic_sheet_stack(128, 128, offsets, np.zeros((128, 128), dtype=np.float32), noise_std=1.0)
    m0 = vr.flat_sheet_quality_metrics(centered, good, offsets=offsets, block_px=32)
    assert m0["share_peak_within_2"] == pytest.approx(1.0, abs=1e-4)
    assert m0["off_sheet_fraction"] == pytest.approx(0.0, abs=1e-4)
    assert m0["profile_peak_offset"] == 0
    assert m0["profile_peak_prominence"] > 30.0

    drifted = _synthetic_sheet_stack(128, 128, offsets, np.full((128, 128), 4.0, dtype=np.float32), noise_std=1.0)
    m4 = vr.flat_sheet_quality_metrics(drifted, good, offsets=offsets, block_px=32)
    assert m4["share_peak_within_2"] < 0.05
    assert m4["off_sheet_fraction"] > 0.95
    assert m4["profile_peak_offset"] == 4


def test_zpeak_refinement_snaps_smoothly_drifted_sheet_without_wrap_jumping() -> None:
    in_offsets = list(range(-16, 17))
    out_offsets = list(range(-12, 13))
    h, w = 256, 256
    yy, xx = np.indices((h, w), dtype=np.float32)
    # Smooth off-sheet drift from -3.4 to +3.4 voxels across the patch
    true_drift = 2.8 * np.sin(np.pi * (xx / w - 0.5)) + 0.8 * np.cos(np.pi * yy / h)
    stack = _synthetic_sheet_stack(h, w, in_offsets, true_drift, noise_std=3.0, seed=7)
    good = np.ones((h, w), dtype=bool)

    res = vr.refine_surface_stack(
        stack,
        good,
        offsets=in_offsets,
        out_offsets=out_offsets,
        max_shift=4,
        target_peak_offset=0.0,
        block_px=32,
    )
    assert res["stack"].shape == (len(out_offsets), h, w)
    assert res["clamped_pixel_fraction"] == 0.0
    assert res["guard"]["guard_passed"] is True
    assert res["guard"]["post_guard_wrap_jump_edges"] == 0
    assert res["pre_metrics"]["share_peak_within_2"] < 0.75
    assert res["post_metrics"]["share_peak_within_2"] > 0.97
    assert res["delta_peak_within_2"] > 0.20
    assert res["delta_off_sheet_fraction"] < -0.20
    # Smooth offset field accurately tracks the underlying drift without fitting noise
    interior_err = np.abs(res["dz_full"][32:-32, 32:-32] - true_drift[32:-32, 32:-32])
    assert float(interior_err.mean()) < 0.35


def test_zpeak_refinement_valley_barrier_blocks_jump_to_brighter_neighboring_wrap() -> None:
    offsets = list(range(-16, 17))
    h, w = 128, 128
    z = np.array(offsets, dtype=np.float32)[:, None, None]
    # Wrap A (current sheet) sits at offset 0 (amp 65); deep dark air gap at +3;
    # brighter neighboring Wrap B sits at +6 (amp 110).
    wrap_a = 65.0 * np.exp(-0.5 * ((z - 0.0) / 1.3) ** 2)
    wrap_b = 110.0 * np.exp(-0.5 * ((z - 6.0) / 1.3) ** 2)
    stack = np.rint(np.clip(70.0 + wrap_a + wrap_b, 0.0, 255.0)).astype(np.uint8)
    stack = np.broadcast_to(stack, (len(offsets), h, w)).copy()
    good = np.ones((h, w), dtype=bool)

    # Even with max_shift=6 (wide enough to reach Wrap B), valley-crossing barrier holds Wrap A!
    est = vr.estimate_zpeak_offset_field(
        stack, good, offsets=offsets, max_shift=6, block_px=32, barrier_lambda=1.5
    )
    assert est["guard"]["guard_passed"] is True
    assert est["guard"]["barrier_crossed_blocks"] == 0
    assert float(np.abs(est["dz_full"]).max()) < 0.5


def test_zpeak_refinement_lipschitz_guard_and_zero_shift_identity() -> None:
    offsets = list(range(-12, 13))
    h, w = 128, 128
    # Adversarial discontinuous step: left half at -4, right half at +4 (8-voxel cliff)
    peak = np.where(np.indices((h, w))[1] < w // 2, -4.0, 4.0).astype(np.float32)
    stack = _synthetic_sheet_stack(h, w, offsets, peak, noise_std=1.0, seed=9)
    good = np.ones((h, w), dtype=bool)

    est = vr.estimate_zpeak_offset_field(
        stack, good, offsets=offsets, max_shift=4, block_px=32, max_block_step=1.5, gaussian_sigma_blocks=0.0
    )
    assert est["guard"]["guard_passed"] is True
    assert est["guard"]["max_neighbor_step_voxels"] <= 1.5 + 1e-3
    assert est["guard"]["post_guard_wrap_jump_edges"] == 0

    # Zero max_shift with matching offsets must return bit-exact stack identity
    id_res = vr.refine_surface_stack(stack, good, offsets=offsets, out_offsets=offsets, max_shift=0, block_px=32)
    assert np.array_equal(id_res["stack"], stack)
    assert id_res["delta_peak_within_2"] == 0.0
    assert id_res["guard"]["guard_passed"] is True


# ------------------------------------------------------------------------------------------
# (b) Voxel-size scale-matched resampling (parity, physical mapping, mask & orientation)
# ------------------------------------------------------------------------------------------


def test_scale_matched_resampling_exact_identity_when_src_equals_dst() -> None:
    rng = np.random.default_rng(19)
    offsets = list(range(-12, 13))
    stack = rng.integers(0, 256, size=(25, 96, 112), dtype=np.uint8)
    mask = np.ones((96, 112), dtype=bool)
    mask[:8, :] = False

    res_full = vr.resample_surface_stack(
        stack, src_um=9.362, dst_um=9.362, masks={"villa": mask}, offsets=offsets
    )
    assert res_full["meta"]["is_identity"] is True
    assert np.array_equal(res_full["stack"], stack)
    assert np.array_equal(res_full["masks"]["villa"], mask)

    # Sub-slicing offsets at identical pixel size is still an exact spatial identity
    res_sub = vr.resample_surface_stack(
        stack, src_um=8.640, dst_um=8.640, masks={"villa": mask}, offsets=offsets, out_offsets=list(range(-8, 9))
    )
    assert res_sub["meta"]["is_identity"] is True
    assert np.array_equal(res_sub["stack"], stack[4:21])
    assert np.array_equal(res_sub["masks"]["villa"], mask)

    prob = rng.random((96, 112)).astype(np.float32)
    mapped = vr.resample_map_to_source(prob, (96, 112), src_um=8.640, dst_um=8.640)
    assert np.array_equal(mapped, prob)


@pytest.mark.parametrize(("src_um", "dst_um"), [(8.640, 9.362), (8.640, 7.910), (9.362, 7.910)])
def test_scale_matched_resampling_preserves_physical_coords_orientation_and_masks(
    src_um: float, dst_um: float
) -> None:
    # Exact roundtrip coordinate mapping
    r_src_pt, c_src_pt = 137.25, 182.75
    r_dst_pt, c_dst_pt = vr.map_pixel_src_to_dst(r_src_pt, c_src_pt, src_um, dst_um)
    r_back, c_back = vr.map_pixel_dst_to_src(r_dst_pt, c_dst_pt, src_um, dst_um)
    assert r_back == pytest.approx(r_src_pt, abs=1e-9)
    assert c_back == pytest.approx(c_src_pt, abs=1e-9)

    offsets = list(range(-12, 13))
    out_offsets = list(range(-8, 9))
    h, w = 240, 240
    yy, xx = np.indices((h, w), dtype=np.float64)
    # Place a Gaussian blob at a known physical point AND an asymmetric depth profile along +normal
    y0, x0 = 120.0, 140.0
    spot = np.exp(-0.5 * (((yy - y0) ** 2 + (xx - x0) ** 2) / 6.0**2))
    z_arr = np.array(offsets, dtype=np.float64)[:, None, None]
    # Bright peak at +2.0 source voxels + monotone ramp so normal orientation sign is unmistakable
    z_profile = 100.0 + 4.0 * z_arr + 50.0 * np.exp(-0.5 * ((z_arr - 2.0) / 1.8) ** 2) * spot[None, :, :]
    stack = np.rint(np.clip(z_profile, 0.0, 255.0)).astype(np.uint8)

    # Create a real villa_valid_mask with an interior invalid hole
    mesh = _flat_mesh(24, 24, stride=10)
    xyz_hole = mesh.xyz.copy()
    xyz_hole[0, 6, 6] = -1.0
    mesh_hole = tifxyz.Tifxyz(
        xyz=xyz_hole, valid=tifxyz.validity_of(xyz_hole), stride=mesh.stride, meta=mesh.meta
    )
    villa = vr.villa_valid_mask(mesh_hole, (h, w))

    rs = vr.resample_surface_stack(
        stack, src_um=src_um, dst_um=dst_um, masks={"villa": villa}, offsets=offsets, out_offsets=out_offsets
    )
    assert rs["meta"]["is_identity"] is False
    assert rs["meta"]["depth_in_bounds"] is True
    dst_stack = rs["stack"]
    dst_villa = rs["masks"]["villa"]

    # 1. Normal orientation preserved: layer mean strictly increases along +normal
    layer_means = dst_stack.mean(axis=(1, 2))
    assert float(layer_means[-1] - layer_means[0]) > 40.0

    # 2. Physical location of spot maps back accurately to (y0, x0)
    mid_k = out_offsets.index(0)
    # Compare against layer baseline to locate spot peak
    peak_layer = dst_stack[out_offsets.index(2)].astype(np.float64) - np.median(dst_stack[out_offsets.index(2)])
    dr, dc = np.unravel_index(int(np.argmax(peak_layer)), peak_layer.shape)
    mapped_r, mapped_c = vr.map_pixel_dst_to_src(float(dr), float(dc), src_um, dst_um)
    assert abs(mapped_r - y0) < 1.0
    assert abs(mapped_c - x0) < 1.0

    # 3. Conservative villa mask preservation: zero valid dst pixels land on invalid src pixels
    vr_idx, vc_idx = np.nonzero(dst_villa)
    sr_f, sc_f = vr.map_pixel_dst_to_src(vr_idx.astype(np.float64), vc_idx.astype(np.float64), src_um, dst_um)
    sr_i = np.clip(np.rint(sr_f).astype(np.int64), 0, h - 1)
    sc_i = np.clip(np.rint(sc_f).astype(np.int64), 0, w - 1)
    assert bool(villa[sr_i, sc_i].all())

    # 4. Inverse probability map resampling puts peak right back at (y0, x0)
    prob_dst = np.zeros(dst_villa.shape, dtype=np.float32)
    yy_d, xx_d = np.indices(dst_villa.shape, dtype=np.float64)
    er, ec = vr.map_pixel_src_to_dst(y0, x0, src_um, dst_um)
    prob_dst = np.exp(-0.5 * (((yy_d - er) ** 2 + (xx_d - ec) ** 2) / 5.0**2)).astype(np.float32)
    prob_src = vr.resample_map_to_source(prob_dst, (h, w), src_um=src_um, dst_um=dst_um, src_mask=villa)
    pr, pc = np.unravel_index(int(np.argmax(prob_src)), prob_src.shape)
    assert abs(pr - y0) <= 1 and abs(pc - x0) <= 1
    assert not bool((prob_src[~villa] > 0).any())
    assert mid_k == 8


# ------------------------------------------------------------------------------------------
# (c) Dual-polarity gating, curvature consistency, and fast_blind_pack schema compatibility
# ------------------------------------------------------------------------------------------


def test_normal_consistency_distinguishes_concave_convex_and_flat_sheets() -> None:
    radius = 1000.0
    axis_xy = (3000.0, 3000.0)
    cyl = _cylindrical_mesh(grid_h=32, grid_w=32, stride=20, radius=radius, axis_xy=axis_xy)
    axis_fn = lambda z: (np.full_like(z, axis_xy[0], dtype=float), np.full_like(z, axis_xy[1], dtype=float))

    # Correct inward normal toward axis
    c_in = vr.analyze_normal_consistency(cyl, axis_fn, has_published_umbilicus=True)
    assert c_in["axis_towards_fraction"] == pytest.approx(1.0, abs=1e-4)
    assert c_in["curvature_preferred_polarity"] == "fwd"
    assert c_in["effective_radius_voxels"] == pytest.approx(radius, rel=0.05)
    assert c_in["normal_uncertain"] is False
    assert vr.verify_candidate_polarity("fwd", c_in)["status"] == "consistent_both"

    # Deliberately flipped outward normal (e.g. centroid-axis error on non-umbilicus scroll)
    flipped_sign = -c_in["normal_sign"]
    c_out = vr.analyze_normal_consistency(cyl, axis_fn, sign=flipped_sign, has_published_umbilicus=False)
    assert c_out["axis_towards_fraction"] == pytest.approx(0.0, abs=1e-4)
    assert c_out["curvature_preferred_polarity"] == "rev"
    assert c_out["normal_uncertain"] is True
    v_rec = vr.verify_candidate_polarity("rev", c_out)
    assert v_rec["status"] == "curvature_flip_recovered"
    assert v_rec["agrees_with_curvature"] is True

    # Flat sheet must honestly report flat_ambiguous rather than overclaiming curvature
    flat = _flat_mesh(24, 24, stride=10)
    c_flat = vr.analyze_normal_consistency(flat, axis_fn, has_published_umbilicus=False)
    assert c_flat["curvature_preferred_polarity"] == "flat_ambiguous"
    assert c_flat["normal_uncertain"] is True
    assert vr.is_published_umbilicus_payload({"control_points": [{"x": 0, "y": 0, "z": 0}]}) is True
    assert (
        vr.is_published_umbilicus_payload(
            {"control_points": [{"x": 0, "y": 0, "z": 0}], "metadata": {"source": "centroid of level-5 masked-CT outline"}}
        )
        is False
    )


def test_dual_polarity_screen_gate1_gate2_recovers_flipped_signal_and_enforces_same_polarity() -> None:
    mesh = _flat_mesh(12, 12, stride=10)
    fwd = np.zeros((120, 120), dtype=np.float32)
    rev = np.zeros((120, 120), dtype=np.float32)
    # Signal sits on the reversed side (simulating flipped normal!)
    rev[25:95, 25:95] = 0.85
    fwd[30:45, 30:45] = 0.85
    good = np.ones((120, 120), dtype=bool)

    st_leg = vr.mesh_statistics(mesh, fwd, rev, good, margin=10, window_px=40, lattice_px=20, dual_polarity=False)
    assert st_leg["screen_pass"] is False
    assert "best_windows_dual" not in st_leg

    st_dual = vr.mesh_statistics(mesh, fwd, rev, good, margin=10, window_px=40, lattice_px=20, dual_polarity=True)
    assert st_dual["screen_pass"] is False
    assert st_dual["screen_pass_rev"] is True
    assert st_dual["screen_pass_dual"] is True
    assert st_dual["dominant_polarity"] == "rev"
    assert st_dual["best_windows_dual"][0]["polarity"] == "rev"
    assert st_dual["best_windows_dual"][0]["excess"] > 0.5

    # Gate 1 sweep where reversed peaks sharply at shift -1 (corresponds to +1 along flipped normal)
    sweep_flipped = [
        {"shift": s, "share_fwd_384": 0.02, "share_rev_384": 0.16 if s == -1 else 0.05}
        for s in range(-4, 5)
    ]
    assert vr.evaluate_gate1(sweep_flipped, 384)["pass"] is False
    g1_dual = vr.evaluate_gate1_dual(sweep_flipped, 384)
    assert g1_dual["pass"] is True
    assert g1_dual["polarity"] == "rev"
    assert g1_dual["primary_peak_shift"] == -1
    assert g1_dual["polarity_peak_shift"] == 1
    assert g1_dual["fwd"]["pass"] is False and g1_dual["rev"]["pass"] is True

    # Gate 2 must pass on the SAME polarity ("rev"), and fail if Argus leans opposite ("fwd")!
    g2_ok = vr.evaluate_gate2_dual(0.03, 0.14, polarity="rev")
    assert g2_ok["pass"] is True and g2_ok["polarity"] == "rev" and g2_ok["ratio"] > 4.0
    assert g2_ok["share_fwd"] == 0.03 and g2_ok["share_rev"] == 0.14
    g2_mismatch = vr.evaluate_gate2_dual(0.14, 0.03, polarity="rev")
    assert g2_mismatch["pass"] is False


def test_gates_summary_backward_compatible_with_fast_blind_pack_and_job_pipeline(tmp_path: Path) -> None:
    fast_blind_mod = _load_script_module("scripts/fast_blind_pack.py", "fast_blind_pack_compat")
    jp_mod = _load_script_module("scripts/colab_pipeline/job_pipeline.py", "job_pipeline_unit")

    # 1. Verify CLI defaults keep legacy path untouched and expand halo cleanly when enabled
    default_args = jp_mod.parse_args([])
    assert default_args.zpeak_refine is False
    assert default_args.target_pixel_um is None
    assert default_args.dual_polarity_mode == "off"
    r_leg, w_leg = jp_mod.compute_render_offsets(
        list(range(-4, 5)), pixel_um=9.362, target_pixel_um=None, zpeak_refine=False, zpeak_max_shift=4
    )
    assert r_leg == list(range(-12, 13)) and w_leg == list(range(-12, 13))

    up_args = jp_mod.parse_args(["--zpeak-refine", "--zpeak-max-shift", "4", "--target-pixel-um", "9.362", "--dual-polarity"])
    assert up_args.zpeak_refine is True and up_args.dual_polarity_mode == "on"
    opts = jp_mod.resolve_patch_options({"pixel_um": 8.640, "shifts": list(range(-4, 5))}, up_args)
    r_up, w_up = jp_mod.compute_render_offsets(
        opts["shifts"],
        pixel_um=opts["pixel_um"],
        target_pixel_um=opts["target_pixel_um"],
        zpeak_refine=opts["zpeak_refine"],
        zpeak_max_shift=opts["zpeak_max_shift"],
    )
    assert w_up[0] <= -14 and r_up[0] <= -18

    # 2. Build dual-polarity gates_summary.json and verify fast_blind_pack.py build-wave parses it cleanly
    pipe_out = tmp_path / "pipe_out"
    maps = pipe_out / "maps"
    maps.mkdir(parents=True)
    for fname in (
        "m_fwd_forward_reader-v3_raw.tif",
        "m_fwd_reversed_reader-v3_raw.tif",
        "m_rev_forward_reader-v3_raw.tif",
        "m_rev_reversed_reader-v3_raw.tif",
        "m_rev2_forward_reader-v3_raw.tif",
        "m_rev2_reversed_reader-v3_raw.tif",
        "m_bg_forward_reader-v3_raw.tif",
    ):
        tifffile.imwrite(maps / fname, np.full((64, 64), 50, dtype=np.uint8))

    (pipe_out / "results.json").write_text(
        json.dumps(
            {
                "m_fwd": {"scroll": "PHerc0813"},
                "m_rev": {"scroll": "PHerc0175A"},
                "m_rev2": {"scroll": "PHerc0800"},
                "m_bg": {"scroll": "PHerc0191"},
            }
        ),
        encoding="utf-8",
    )
    g1_fwd = {
        "label": "m_fwd_r0_c0",
        "ranked_at_margin": 384,
        "polarity": "fwd",
        "difference": 0.09,
        "polarity_verification": {"status": "consistent_both", "candidate_polarity": "fwd"},
        "gate1": {
            "384": {
                "evaluable": True,
                "polarity": "fwd",
                "forward_peak_shift": 1,
                "forward_peak_share": 0.11,
                "reversed_max_share": 0.02,
                "pass": True,
            }
        },
    }
    g1_rev = {
        "label": "m_rev_r512_c0",
        "ranked_at_margin": 384,
        "polarity": "rev",
        "difference": 0.14,
        "polarity_verification": {"status": "curvature_flip_recovered", "candidate_polarity": "rev"},
        "gate1": {
            "384": {
                "evaluable": True,
                "polarity": "rev",
                "forward_peak_shift": -1,
                "forward_peak_share": 0.18,
                "reversed_max_share": 0.04,
                "primary_peak_shift": -1,
                "polarity_peak_shift": 1,
                "primary_peak_share": 0.18,
                "control_max_share": 0.04,
                "pass": True,
            }
        },
    }
    g2_fwd = {
        "label": "m_fwd_r0_c0",
        "mesh": "m_fwd",
        "scroll": "PHerc0813",
        "row": 0,
        "col": 0,
        "polarity": "fwd",
        "share_fwd": 0.15,
        "share_rev": 0.05,
        "ratio": 3.0,
        "pass": True,
    }
    g2_rev = {
        "label": "m_rev_r512_c0",
        "mesh": "m_rev",
        "scroll": "PHerc0175A",
        "row": 512,
        "col": 0,
        "polarity": "rev",
        "share_fwd": 0.04,
        "share_rev": 0.16,
        "ratio": 4.0,
        "pass": True,
    }
    summary = vr.build_gates_summary({"m_fwd_r0_c0": g1_fwd, "m_rev_r512_c0": g1_rev}, {"m_fwd_r0_c0": g2_fwd, "m_rev_r512_c0": g2_rev})
    assert summary["gate1_pass"] == 2 and summary["gate1_pass_fwd"] == 1 and summary["gate1_pass_rev"] == 1
    assert summary["gate2_pass"] == 2 and summary["gate2_pass_fwd"] == 1 and summary["gate2_pass_rev"] == 1
    assert summary["rows"][0]["polarity"] == "rev"
    assert summary["rows"][0]["polarity_verification"]["status"] == "curvature_flip_recovered"

    # Also append a summarize_pipeline_output-style row where top-level "polarity" is omitted
    # and polarity == "rev" is read from gate1/gate2.
    summary["rows"].append(
        {
            "label": "m_rev2_r0_c512",
            "margin": 384,
            "gate1": {
                "evaluable": True,
                "polarity": "rev",
                "forward_peak_shift": 0,
                "forward_peak_share": 0.21,
                "reversed_max_share": 0.04,
                "pass": True,
            },
            "gate2": {
                "label": "m_rev2_r0_c512",
                "mesh": "m_rev2",
                "scroll": "PHerc0800",
                "row": 0,
                "col": 512,
                "polarity": "rev",
                "share_fwd": 0.05,
                "share_rev": 0.19,
                "ratio": 3.8,
                "pass": True,
            },
        }
    )

    (pipe_out / "gates_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    panels = fast_blind_mod._wave_panels_from_pipelines([pipe_out], tmp_path)
    cands_by_id = {p.source_id: p for p in panels if p.category == "candidate_forward"}
    ctrls_by_id = {p.source_id: p for p in panels if p.category == "control_reversed"}
    assert set(cands_by_id) == {"m_fwd_r0_c0", "m_rev_r512_c0", "m_rev2_r0_c512"}

    # Forward polarity: forward map is candidate, reversed map is control
    assert cands_by_id["m_fwd_r0_c0"].map_path == maps / "m_fwd_forward_reader-v3_raw.tif"
    assert ctrls_by_id["m_fwd_r0_c0__reversed"].map_path == maps / "m_fwd_reversed_reader-v3_raw.tif"
    assert "[polarity=rev]" not in cands_by_id["m_fwd_r0_c0"].note

    # Reversed polarity (top-level polarity="rev"): reversed map is candidate, forward map is control
    assert cands_by_id["m_rev_r512_c0"].map_path == maps / "m_rev_reversed_reader-v3_raw.tif"
    assert ctrls_by_id["m_rev_r512_c0__reversed"].map_path == maps / "m_rev_forward_reader-v3_raw.tif"
    assert "[polarity=rev]" in cands_by_id["m_rev_r512_c0"].note

    # Reversed polarity (top-level polarity omitted; resolved from gate1/gate2)
    assert cands_by_id["m_rev2_r0_c512"].map_path == maps / "m_rev2_reversed_reader-v3_raw.tif"
    assert ctrls_by_id["m_rev2_r0_c512__reversed"].map_path == maps / "m_rev2_forward_reader-v3_raw.tif"
    assert "[polarity=rev]" in cands_by_id["m_rev2_r0_c512"].note


def test_job_pipeline_end_to_end_mocked_zpeak_scale_and_dual_polarity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end smoke test of job_pipeline.main() with z-peak, 8.64->9.362 scale match, and dual-polarity."""
    jp_mod = _load_script_module("scripts/colab_pipeline/job_pipeline.py", "job_pipeline_e2e")
    job_dir = tmp_path / "jobp"
    meshes_dir = job_dir / "meshes"
    meshes_dir.mkdir(parents=True)

    # Create a small 16x16 cylindrical tifxyz mesh (stride=10 -> 160x160 raster) with flipped normal
    mesh = _cylindrical_mesh(grid_h=16, grid_w=16, stride=10, radius=400.0, axis_xy=(1000.0, 1000.0))
    tifxyz.write_tifxyz(meshes_dir / "patch_864", mesh)
    # Non-umbilicus centroid axis JSON -> triggers dual_polarity in "auto" mode!
    umb = {
        "control_points": [{"x": 1000.0, "y": 1000.0, "z": 500.0}, {"x": 1000.0, "y": 1000.0, "z": 1500.0}],
        "metadata": {"source": "centroid of level-5 masked-CT outline (no published umbilicus)"},
    }
    (meshes_dir / "umb_864.json").write_text(json.dumps(umb), encoding="utf-8")
    (job_dir / "patches.json").write_text(
        json.dumps(
            [
                {
                    "name": "patch_864",
                    "scroll": "PHerc0175A",
                    "umbilicus": "umb_864.json",
                    "volume": "s3://fake/vol/0",
                    "pixel_um": 8.640,
                    "shifts": [-2, -1, 0, 1, 2],
                }
            ]
        ),
        encoding="utf-8",
    )

    # Synthetic drifted stack rendered from fake volume: peak at offset +2 voxels
    def _fake_open_s3(*_a, **_kw):
        return object()

    def _fake_render(_mesh, _vol, _axis, *, offsets=None, **_kw):
        off = list(range(-12, 13)) if offsets is None else list(offsets)
        h, w = 160, 160
        st = _synthetic_sheet_stack(h, w, off, np.full((h, w), 2.0, dtype=np.float32), noise_std=1.0, seed=5)
        mask = np.ones((h, w), dtype=bool)
        return st, mask, mask, 1

    # Mocked detector: fires strongly on "reverse" when centered (layer mean peak near center) and weak on "forward"
    def _fake_flat_read(stack, mask, model, direction, **_kw):
        h, w = mask.shape
        prob = np.zeros((h, w), dtype=np.float32)
        if direction == "reverse":
            # Peak strongest near center layer 8 (simulating flipped normal ink peak)
            center_brightness = float(stack[8].mean())
            peak_strength = 0.85 if center_brightness >= 130.0 else 0.35
            prob[mask] = peak_strength
        else:
            prob[mask] = 0.05
        return {"probability": prob, "uint8": (prob * 255).astype(np.uint8)}

    monkeypatch.setattr(jp_mod.cs, "open_s3_volume", _fake_open_s3)
    monkeypatch.setattr(jp_mod.vr, "render_surface_stack", _fake_render)
    monkeypatch.setattr(jp_mod.vr, "resolve_checkpoint", lambda name, **_kw: (tmp_path / f"{name}.pth", "a" * 64))
    monkeypatch.setattr(jp_mod.vr, "load_flat_model", lambda path, sha, **_kw: {"sha256": sha, "model": None})
    monkeypatch.setattr(jp_mod.vr, "flat_read", _fake_flat_read)
    monkeypatch.setattr(jp_mod.vr, "PRIMARY_MARGIN_PX", 16)
    monkeypatch.setattr(jp_mod.vr, "SECONDARY_MARGIN_PX", 8)
    monkeypatch.setattr(jp_mod.vr, "READ_MARGIN_PX", 8)
    monkeypatch.setattr(jp_mod.vr, "WINDOW_MM", 0.6)
    monkeypatch.setattr(jp_mod.vr, "LATTICE_PX", 32)
    monkeypatch.setattr(jp_mod, "MARGINS", (16, 8))
    monkeypatch.setitem(__import__("sys").modules, "torch", type("FakeTorch", (), {"float16": None})())

    jp_mod.main(
        [
            "--job-dir",
            str(job_dir),
            "--zpeak-refine",
            "--zpeak-max-shift",
            "4",
            "--zpeak-block-px",
            "32",
            "--target-pixel-um",
            "9.362",
            "--dual-polarity-mode",
            "auto",
            "--device",
            "cpu",
        ]
    )

    out_dir = job_dir / "out"
    assert (out_dir / "DONE").is_file()
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    entry = results["patch_864"]
    assert entry["zpeak_refinement"]["enabled"] is True
    assert entry["zpeak_refinement"]["guard"]["guard_passed"] is True
    assert entry["scale_resampling"]["is_identity"] is False
    assert entry["scale_resampling"]["src_um"] == 8.640
    assert entry["scale_resampling"]["dst_um"] == 9.362
    assert entry["dual_polarity"] == {"mode": "auto", "active": True}
    assert entry["statistics"]["screen_pass_rev"] is True
    assert entry["statistics"]["dominant_polarity"] == "rev"

    gs = json.loads((out_dir / "gates_summary.json").read_text(encoding="utf-8"))
    assert gs["gate1_pass"] >= 1 and gs["gate1_pass_rev"] >= 1
    assert gs["gate2_pass"] >= 1 and gs["gate2_pass_rev"] >= 1
    assert gs["rows"][0]["polarity"] == "rev"
    assert "polarity_verification" in gs["rows"][0]


def test_job_pipeline_custom_primary_checkpoint_sha256_and_optimal_shift_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --primary-checkpoint SHA-256 checks, dual Gate-2 cross-checks, and optimal-shift .tif saving."""
    jp_mod = _load_script_module("scripts/colab_pipeline/job_pipeline.py", "job_pipeline_custom_e2e")
    job_dir = tmp_path / "jobp_custom"
    meshes_dir = job_dir / "meshes"
    meshes_dir.mkdir(parents=True)

    ckpt_path = tmp_path / "checkpoint_step500.pth"
    ckpt_path.write_bytes(b"synthetic-step500-ema-weights")
    ckpt_sha = vr.sha256_file(ckpt_path)

    # 1. Verify --primary-checkpoint-sha256 without checkpoint raises ValueError
    with pytest.raises(ValueError, match="without --primary-checkpoint"):
        jp_mod.resolve_runtime_config(jp_mod.parse_args(["--primary-checkpoint-sha256", ckpt_sha]), job_dir)

    # 2. Verify SHA-256 mismatch is refused before loading model
    bad_cfg = jp_mod.resolve_runtime_config(
        jp_mod.parse_args(["--primary-checkpoint", str(ckpt_path), "--primary-checkpoint-sha256", "0" * 64]),
        job_dir,
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        jp_mod._load_primary_and_gate2_models(bad_cfg, job_dir=job_dir, device="cpu")

    # 3. End-to-end run with custom primary checkpoint, optimal shift=-1 peak, and reader_v3 + argus Gate-2 cross-checks
    mesh = _flat_mesh(grid_h=16, grid_w=16, stride=10)
    tifxyz.write_tifxyz(meshes_dir / "patch_ct17", mesh)
    umb = {"control_points": [{"x": 200.0, "y": 300.0, "z": 0.0}, {"x": 200.0, "y": 300.0, "z": 1000.0}]}
    (meshes_dir / "umb_0826.json").write_text(json.dumps(umb), encoding="utf-8")
    (job_dir / "patches.json").write_text(
        json.dumps(
            [
                {
                    "name": "patch_ct17",
                    "scroll": "PHerc0826",
                    "umbilicus": "umb_0826.json",
                    "volume": "s3://fake/pherc0826/0",
                    "pixel_um": 9.362,
                    "shifts": [-3, -2, -1, 0, 1],
                }
            ]
        ),
        encoding="utf-8",
    )

    def _fake_render(_mesh, _vol, _axis, *, offsets=None, **_kw):
        off = list(range(-12, 13)) if offsets is None else list(offsets)
        h, w = 160, 160
        # Ridge sits at offset -1.0 -> shift -1 aligns layer 8 directly onto the peak!
        st = _synthetic_sheet_stack(h, w, off, np.full((h, w), -1.0, dtype=np.float32), noise_std=0.5, seed=11)
        mask = np.ones((h, w), dtype=bool)
        return st, mask, mask, 1

    def _fake_load_model(path, sha=None, **kw):
        name = Path(path).stem
        return {"sha256": sha or ckpt_sha, "model": name, "depth": 17, "container": "ema_model"}

    def _fake_flat_read(stack, mask, model, direction, **_kw):
        h, w = mask.shape
        prob = np.zeros((h, w), dtype=np.float32)
        center_mean = float(stack[8].mean())
        mname = str(model.get("model"))
        if direction == "forward":
            if mname == "checkpoint_step500":
                # Peak share uniquely highest at shift=-1 (center_mean ~145 -> 100% >=0.50), lower at shift=0 (~138 -> 50% >=0.50)
                if center_mean >= 142.0:
                    prob[mask] = 0.86
                elif center_mean >= 134.0:
                    prob[: h // 2, :] = 0.62
                    prob[h // 2 :, :] = 0.40
                    prob[~mask] = 0.0
                else:
                    prob[mask] = 0.30
            else:
                prob[mask] = 0.72 if center_mean >= 130.0 else 0.25
        else:
            prob[mask] = 0.08
        return {"probability": prob, "uint8": (prob * 255).astype(np.uint8)}

    monkeypatch.setattr(jp_mod.cs, "open_s3_volume", lambda *_a, **_kw: object())
    monkeypatch.setattr(jp_mod.vr, "render_surface_stack", _fake_render)
    monkeypatch.setattr(jp_mod.vr, "resolve_checkpoint", lambda name, **_kw: (tmp_path / f"{name}.pth", "b" * 64))
    monkeypatch.setattr(jp_mod.vr, "load_flat_model", _fake_load_model)
    monkeypatch.setattr(jp_mod.vr, "flat_read", _fake_flat_read)
    monkeypatch.setattr(jp_mod.vr, "PRIMARY_MARGIN_PX", 16)
    monkeypatch.setattr(jp_mod.vr, "SECONDARY_MARGIN_PX", 8)
    monkeypatch.setattr(jp_mod.vr, "READ_MARGIN_PX", 8)
    monkeypatch.setattr(jp_mod.vr, "WINDOW_MM", 0.6)
    monkeypatch.setattr(jp_mod.vr, "LATTICE_PX", 32)
    monkeypatch.setattr(jp_mod, "MARGINS", (16, 8))
    monkeypatch.setitem(__import__("sys").modules, "torch", type("FakeTorch", (), {"float16": None})())

    jp_mod.main(
        [
            "--job-dir",
            str(job_dir),
            "--primary-checkpoint",
            str(ckpt_path),
            "--primary-checkpoint-sha256",
            ckpt_sha.upper(),
            "--primary-label",
            "step500_ema",
            "--save-optimal-shift-maps",
            "pass",
            "--render-patch-optimal-shift",
            "pass",
            "--gate2-at-best-shift",
            "--device",
            "cpu",
        ]
    )

    out_dir = job_dir / "out"
    assert (out_dir / "DONE").is_file()
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    entry = results["patch_ct17"]
    assert entry["primary_model"] == "step500_ema"
    assert entry["primary_model_sha256"] == ckpt_sha
    assert entry["primary_model_container"] == "ema_model"
    assert entry["gate2_model"] == "reader_v3"
    assert entry["gate2_models"] == ["reader_v3", "argus_v3_ik_clean"]

    # Both shift=0 and optimal-shift (-1) whole-patch + per-window .tif maps must exist and hash-verify!
    fwd0 = out_dir / entry["map_paths"]["forward"]
    assert fwd0.is_file() and vr.sha256_file(fwd0) == entry["map_sha256"]["forward"]
    assert "optimal_shift_patch_map" in entry
    assert entry["optimal_shift_patch_map"]["best_shift"] == -1
    opt_patch_fwd = out_dir / entry["optimal_shift_patch_map"]["map_paths"]["forward"]
    assert opt_patch_fwd.is_file() and (out_dir / entry["optimal_shift_patch_map"]["q4_preview"]).is_file()

    gs = json.loads((out_dir / "gates_summary.json").read_text(encoding="utf-8"))
    assert gs["gate1_pass"] >= 1 and gs["gate2_pass"] >= 1
    top_row = gs["rows"][0]
    assert top_row["best_shift"] == -1
    assert top_row["primary_model"] == "step500_ema"
    assert "optimal_shift_map" in top_row
    opt_win_tif = out_dir / top_row["optimal_shift_map"]["primary_map_path"]
    assert opt_win_tif.is_file()
    assert vr.sha256_file(opt_win_tif) == top_row["optimal_shift_map"]["primary_map_sha256"]
    assert top_row["optimal_shift_map"]["is_window_crop"] is True
    assert top_row["window_stats_best_shift"]["share_fwd@0.35"] == 1.0
    assert top_row["window_stats_best_shift"]["share_fwd@0.50"] == 1.0
    assert set(top_row["gate2_crosschecks"].keys()) == {"reader_v3", "argus_v3_ik_clean"}
    assert "gate2_at_best_shift" in top_row
    assert set(top_row["gate2_at_best_shift"].keys()) == {"reader_v3", "argus_v3_ik_clean"}

    # 4. Also verify zero-arg custom_model.json discovery (Colab vm_launch.py pattern)
    cm_dir = tmp_path / "jobp_cm"
    cm_dir.mkdir()
    (cm_dir / "custom_model.json").write_text(
        json.dumps(
            {
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha,
                "checkpoint_label": "from_json_v2",
            }
        ),
        encoding="utf-8",
    )
    cm_cfg = jp_mod.resolve_runtime_config(jp_mod.parse_args(["--job-dir", str(cm_dir)]), cm_dir)
    assert cm_cfg["is_custom_primary"] is True
    assert cm_cfg["primary_label"] == "from_json_v2"
    assert cm_cfg["primary_checkpoint_sha256"] == ckpt_sha
    assert cm_cfg["gate2_models"] == ["reader_v3", "argus_v3_ik_clean"]


def test_job_pipeline_tta_and_local_autofocus_end_to_end_and_pipeline_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --tta + --local-autofocus pass end-to-end and zero-arg pipeline_config.json discovery."""
    jp_mod = _load_script_module("scripts/colab_pipeline/job_pipeline.py", "job_pipeline_phase2_e2e")
    job_dir = tmp_path / "jobp_af"
    meshes_dir = job_dir / "meshes"
    meshes_dir.mkdir(parents=True)

    # Verify compute_render_offsets expands halo when autofocus_shifts exceed Gate-1 shifts
    r_off, w_off = jp_mod.compute_render_offsets(
        [-2, -1, 0, 1, 2],
        pixel_um=9.362,
        target_pixel_um=None,
        zpeak_refine=False,
        zpeak_max_shift=0,
        autofocus_shifts=[-4.5, 0.0, 2.0],
    )
    assert min(w_off) <= -13 and max(w_off) >= 13
    assert r_off == w_off

    # Verify zero-arg pipeline_config.json discovery (Colab vm_launch.py pattern)
    cfg_dir = tmp_path / "jobp_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "pipeline_config.json").write_text(
        json.dumps(
            {
                "tta_mode": "d4",
                "tta_scope": "optimal",
                "local_autofocus": "pass",
                "autofocus_shifts": [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0],
                "autofocus_block_px": 128,
                "autofocus_max_step": 0.75,
                "autofocus_mode": "surface_resample",
            }
        ),
        encoding="utf-8",
    )
    rcfg = jp_mod.resolve_runtime_config(jp_mod.parse_args(["--job-dir", str(cfg_dir)]), cfg_dir)
    assert rcfg["tta_mode"] == "d4"
    assert rcfg["tta_scope"] == "optimal"
    assert rcfg["local_autofocus"] == "pass"
    assert rcfg["autofocus_shifts"] == [-3, -2, -1, 0, 1, 2]
    assert rcfg["autofocus_block_px"] == 128
    assert rcfg["autofocus_max_step"] == 0.75
    assert rcfg["autofocus_mode"] == "surface_resample"

    # End-to-end mocked run with --primary-checkpoint + --tta + --local-autofocus pass
    ckpt_path = tmp_path / "step500_af.pth"
    ckpt_path.write_bytes(b"synthetic-step500-phase2")
    ckpt_sha = vr.sha256_file(ckpt_path)

    mesh = _flat_mesh(grid_h=16, grid_w=16, stride=10)
    tifxyz.write_tifxyz(meshes_dir / "patch_warp", mesh)
    umb = {"control_points": [{"x": 200.0, "y": 300.0, "z": 0.0}, {"x": 200.0, "y": 300.0, "z": 1000.0}]}
    (meshes_dir / "umb_w.json").write_text(json.dumps(umb), encoding="utf-8")
    (job_dir / "patches.json").write_text(
        json.dumps(
            [
                {
                    "name": "patch_warp",
                    "scroll": "PHerc0826",
                    "umbilicus": "umb_w.json",
                    "volume": "s3://fake/pherc0826/0",
                    "pixel_um": 9.362,
                    "shifts": [-2, -1, 0, 1],
                }
            ]
        ),
        encoding="utf-8",
    )

    def _fake_render(_mesh, _vol, _axis, *, offsets=None, **_kw):
        off = list(range(-12, 13)) if offsets is None else list(offsets)
        h, w = 160, 160
        # Ridge varies gently from -1.5 (left) to -0.5 (right), centered near -1.0
        z_map = np.broadcast_to(np.linspace(-1.5, -0.5, w, dtype=np.float32)[None, :], (h, w))
        st = _synthetic_sheet_stack(h, w, off, z_map, noise_std=0.4, seed=17)
        mask = np.ones((h, w), dtype=bool)
        return st, mask, mask, 1

    tta_seen: list[object] = []

    def _fake_flat_read(stack, mask, model, direction, **kw):
        tta_seen.append(kw.get("tta"))
        center = stack[8].astype(np.float32)
        if direction == "forward":
            prob = np.clip((center - 115.0) / 35.0, 0.05, 0.90).astype(np.float32)
        else:
            prob = np.full(mask.shape, 0.06, dtype=np.float32)
        prob *= mask
        tta_v = len(vr.resolve_tta_transforms(kw.get("tta", False)))
        return {"probability": prob, "uint8": (prob * 255.0).astype(np.uint8), "tta_views": tta_v}

    monkeypatch.setattr(jp_mod.cs, "open_s3_volume", lambda *_a, **_kw: object())
    monkeypatch.setattr(jp_mod.vr, "render_surface_stack", _fake_render)
    monkeypatch.setattr(jp_mod.vr, "resolve_checkpoint", lambda name, **_kw: (tmp_path / f"{name}.pth", "c" * 64))
    monkeypatch.setattr(
        jp_mod.vr,
        "load_flat_model",
        lambda path, sha=None, **_kw: {"sha256": sha or ckpt_sha, "model": Path(path).stem, "depth": 17, "container": "ema_model"},
    )
    monkeypatch.setattr(jp_mod.vr, "flat_read", _fake_flat_read)
    monkeypatch.setattr(jp_mod.vr, "PRIMARY_MARGIN_PX", 16)
    monkeypatch.setattr(jp_mod.vr, "SECONDARY_MARGIN_PX", 8)
    monkeypatch.setattr(jp_mod.vr, "READ_MARGIN_PX", 8)
    monkeypatch.setattr(jp_mod.vr, "WINDOW_MM", 0.6)
    monkeypatch.setattr(jp_mod.vr, "LATTICE_PX", 32)
    monkeypatch.setattr(jp_mod, "MARGINS", (16, 8))
    monkeypatch.setitem(__import__("sys").modules, "torch", type("FakeTorch", (), {"float16": None})())

    jp_mod.main(
        [
            "--job-dir",
            str(job_dir),
            "--primary-checkpoint",
            str(ckpt_path),
            "--primary-checkpoint-sha256",
            ckpt_sha,
            "--primary-label",
            "step500",
            "--tta",
            "--local-autofocus",
            "pass",
            "--autofocus-shifts",
            "-2.0,-1.5,-1.0,-0.5,0.0,0.5",
            "--autofocus-block-px",
            "32",
            "--render-patch-optimal-shift",
            "pass",
            "--device",
            "cpu",
        ]
    )

    out_dir = job_dir / "out"
    assert (out_dir / "DONE").is_file()
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    entry = results["patch_warp"]
    assert entry["tta"] == {"mode": "d4", "scope": "optimal", "views": 8}
    assert entry["local_autofocus"]["mode"] == "pass"
    assert "autofocus_windows" in entry and len(entry["autofocus_windows"]) >= 1
    assert entry["optimal_shift_patch_map"]["tta_mode"] == "d4"
    assert entry["optimal_shift_patch_map"]["tta_views"] == 8

    # Both non-TTA screening calls (None) and 8-way TTA optimal/autofocus calls ("d4") must have occurred
    assert None in tta_seen and "d4" in tta_seen

    gs = json.loads((out_dir / "gates_summary.json").read_text(encoding="utf-8"))
    row0 = gs["rows"][0]
    assert row0["tta_mode"] == "d4"
    assert row0["optimal_shift_map"]["tta_views"] == 8
    assert "_tta-d4_raw.tif" in row0["optimal_shift_map"]["primary_map_path"]
    assert (out_dir / row0["optimal_shift_map"]["primary_map_path"]).is_file()

    af = row0["autofocus"]
    assert af["mode"] == "surface_resample"
    assert af["tta_mode"] == "d4" and af["tta_views"] == 8
    assert af["guard"]["guard_passed"] is True
    assert af["is_window_crop"] is True
    af_prim = out_dir / af["primary_map_path"]
    af_ctrl = out_dir / af["control_map_path"]
    af_field = out_dir / af["shift_field_path"]
    af_ct = out_dir / af["refocused_ct_png"]
    assert af_prim.is_file() and vr.sha256_file(af_prim) == af["primary_map_sha256"]
    assert af_ctrl.is_file() and vr.sha256_file(af_ctrl) == af["control_map_sha256"]
    assert af_field.is_file() and vr.sha256_file(af_field) == af["shift_field_sha256"]
    assert af_ct.is_file()
    import tifffile

    field_arr = tifffile.imread(af_field)
    assert field_arr.dtype == np.float32
    assert field_arr.shape == (af["window_px"], af["window_px"])


def test_job_pipeline_reader_v4_primary_and_upright_align_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --primary-model reader_v4, reader_v4 Gate-2 support, and --upright-align PR #2664 rotation."""
    jp_mod = _load_script_module("scripts/colab_pipeline/job_pipeline.py", "job_pipeline_v4_upright")
    job_dir = tmp_path / "jobp_v4"
    meshes_dir = job_dir / "meshes"
    meshes_dir.mkdir(parents=True)

    # 1. Mutual exclusion between --primary-checkpoint and --primary-model
    with pytest.raises(ValueError, match="Cannot specify both"):
        jp_mod.resolve_runtime_config(
            jp_mod.parse_args(["--primary-checkpoint", str(tmp_path / "a.pth"), "--primary-model", "reader_v4"]),
            job_dir,
        )

    # 2. pipeline_config.json auto-discovery for reader_v4 + upright_align + 3-verifier gate2
    cfg_dir = tmp_path / "jobp_v4_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "pipeline_config.json").write_text(
        json.dumps(
            {
                "primary_model": "reader_v4",
                "gate2_models": "reader_v3,argus_v3_ik_clean",
                "upright_align": True,
            }
        ),
        encoding="utf-8",
    )
    rcfg = jp_mod.resolve_runtime_config(jp_mod.parse_args(["--job-dir", str(cfg_dir)]), cfg_dir)
    assert rcfg["is_custom_primary"] is False
    assert rcfg["stock_primary_model"] == "reader_v4"
    assert rcfg["primary_label"] == "reader_v4"
    assert rcfg["primary_slug"] == "reader-v4"
    assert rcfg["gate2_models"] == ["reader_v3", "argus_v3_ik_clean"]
    assert rcfg["upright_align"] is True

    # 3. End-to-end mocked run on a 40-deg tilted tifxyz mesh with --primary-model reader_v4 --upright-align
    h_g, w_g = 24, 24
    rr, cc = np.mgrid[0:h_g, 0:w_g].astype(np.float64)
    t = np.deg2rad(40.0)
    z_grid = 1000.0 + 10.0 * (rr * np.cos(t) + cc * np.sin(t))
    xyz = np.stack([100.0 + cc * 10.0, 200.0 + rr * 10.0, z_grid], axis=0).astype(np.float32)
    tilted_mesh = tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((h_g, w_g), dtype=bool),
        stride=10.0,
        meta={"format": "tifxyz", "scale": [0.1, 0.1]},
    )
    tifxyz.write_tifxyz(meshes_dir / "patch_tilted", tilted_mesh)
    umb = {"control_points": [{"x": 200.0, "y": 300.0, "z": 500.0}, {"x": 200.0, "y": 300.0, "z": 2000.0}]}
    (meshes_dir / "umb_t.json").write_text(json.dumps(umb), encoding="utf-8")
    (job_dir / "patches.json").write_text(
        json.dumps(
            [
                {
                    "name": "patch_tilted",
                    "scroll": "PHerc0826",
                    "umbilicus": "umb_t.json",
                    "volume": "s3://fake/pherc0826/0",
                    "pixel_um": 9.362,
                    "shifts": [-2, -1, 0, 1],
                }
            ]
        ),
        encoding="utf-8",
    )

    def _fake_render(_mesh, _vol, _axis, *, offsets=None, **_kw):
        off = list(range(-12, 13)) if offsets is None else list(offsets)
        h, w = 240, 240
        st = _synthetic_sheet_stack(h, w, off, np.full((h, w), -1.0, dtype=np.float32), noise_std=0.5, seed=23)
        mask = np.ones((h, w), dtype=bool)
        return st, mask, mask, 1

    resolved_models: list[str] = []
    flat_shapes_seen: list[tuple[int, int]] = []

    def _fake_resolve(name, **_kw):
        resolved_models.append(name)
        return tmp_path / f"{name}.pth", vr.CHECKPOINT_SPECS[name]["sha256"]

    def _fake_flat_read(stack, mask, model, direction, **kw):
        flat_shapes_seen.append(tuple(mask.shape))
        center = stack[8].astype(np.float32)
        if direction == "forward":
            prob = np.clip((center - 115.0) / 35.0, 0.05, 0.88).astype(np.float32)
        else:
            prob = np.full(mask.shape, 0.05, dtype=np.float32)
        prob *= mask
        tta_v = len(vr.resolve_tta_transforms(kw.get("tta", False)))
        return {"probability": prob, "uint8": (prob * 255.0).astype(np.uint8), "tta_views": tta_v}

    monkeypatch.setattr(jp_mod.cs, "open_s3_volume", lambda *_a, **_kw: object())
    monkeypatch.setattr(jp_mod.vr, "render_surface_stack", _fake_render)
    monkeypatch.setattr(jp_mod.vr, "resolve_checkpoint", _fake_resolve)
    monkeypatch.setattr(
        jp_mod.vr,
        "load_flat_model",
        lambda path, sha=None, **_kw: {"sha256": sha, "model": Path(path).stem, "depth": 17, "container": "ema_model"},
    )
    monkeypatch.setattr(jp_mod.vr, "flat_read", _fake_flat_read)
    monkeypatch.setattr(jp_mod.vr, "PRIMARY_MARGIN_PX", 16)
    monkeypatch.setattr(jp_mod.vr, "SECONDARY_MARGIN_PX", 8)
    monkeypatch.setattr(jp_mod.vr, "READ_MARGIN_PX", 8)
    monkeypatch.setattr(jp_mod.vr, "WINDOW_MM", 0.6)
    monkeypatch.setattr(jp_mod.vr, "LATTICE_PX", 32)
    monkeypatch.setattr(jp_mod, "MARGINS", (16, 8))
    monkeypatch.setitem(__import__("sys").modules, "torch", type("FakeTorch", (), {"float16": None})())

    jp_mod.main(
        [
            "--job-dir",
            str(job_dir),
            "--primary-model",
            "reader_v4",
            "--gate2-models",
            "reader_v3,argus_v3_ik_clean",
            "--upright-align",
            "--tta",
            "--local-autofocus",
            "pass",
            "--autofocus-shifts",
            "-2.0,-1.0,0.0,1.0",
            "--autofocus-block-px",
            "32",
            "--device",
            "cpu",
        ]
    )

    out_dir = job_dir / "out"
    assert (out_dir / "DONE").is_file()
    assert resolved_models == ["reader_v4", "reader_v3", "argus_v3_ik_clean"]

    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    entry = results["patch_tilted"]
    assert entry["primary_model"] == "reader_v4"
    assert entry["primary_model_sha256"] == vr.READER_V4_SHA256
    assert "reader-v4" in entry["map_paths"]["forward"]
    assert entry["upright_alignment"]["enabled"] is True
    assert abs(entry["upright_alignment"]["angle_deg"]) >= 30.0
    # Rotated 240x240 whole-patch render must exceed 240 on both axes during flat_read!
    assert any(h > 240 and w > 240 for h, w in flat_shapes_seen)

    import tifffile

    fwd_map = tifffile.imread(out_dir / entry["map_paths"]["forward"])
    assert fwd_map.shape == (240, 240)
    gs = json.loads((out_dir / "gates_summary.json").read_text(encoding="utf-8"))
    assert gs["gate1_pass"] >= 1 and gs["gate2_pass"] >= 1
    assert set(gs["rows"][0]["gate2_crosschecks"].keys()) == {"reader_v3", "argus_v3_ik_clean"}
    assert "autofocus" in gs["rows"][0]
    af_tif = out_dir / gs["rows"][0]["autofocus"]["primary_map_path"]
    assert af_tif.is_file() and tifffile.imread(af_tif).shape == (
        gs["rows"][0]["autofocus"]["window_px"],
        gs["rows"][0]["autofocus"]["window_px"],
    )

