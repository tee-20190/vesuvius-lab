"""Unit tests for vesuvius_lab.surface_growth (all 17 eligible scrolls, centroid axis, overlaps, protocol)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from vesuvius_lab import prizes
from vesuvius_lab import surface_growth as sg


class _FakeZarr:
    def __init__(self, arr: np.ndarray) -> None:
        self.arr = arr
        self.shape = np.array(arr.shape, dtype=np.int64)

    def read(self, lo, hi) -> np.ndarray:
        lo_a = np.maximum(np.asarray(lo, dtype=int), 0)
        hi_a = np.minimum(np.asarray(hi, dtype=int), self.arr.shape)
        if (hi_a <= lo_a).any():
            return np.zeros(tuple(np.maximum(hi_a - lo_a, 0)), dtype=self.arr.dtype)
        return self.arr[lo_a[0] : hi_a[0], lo_a[1] : hi_a[1], lo_a[2] : hi_a[2]]


def _write_patch(patch_dir: Path, z_offset: float, xy_offset: float = 0.0) -> None:
    patch_dir.mkdir(parents=True, exist_ok=True)
    rr, cc = np.indices((20, 20), dtype=np.float32)
    tifffile.imwrite(patch_dir / "x.tif", 100.0 + xy_offset + cc * 5.0)
    tifffile.imwrite(patch_dir / "y.tif", 100.0 + xy_offset + rr * 5.0)
    tifffile.imwrite(patch_dir / "z.tif", np.full((20, 20), z_offset, dtype=np.float32))
    (patch_dir / "meta.json").write_text('{"format": "tifxyz", "scale": [0.05, 0.05]}', encoding="utf-8")


def test_all_17_first_letters_scrolls_are_registered_and_prize_valid() -> None:
    assert set(sg.ELIGIBLE_VOLUME_SPECS) == set(prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES)
    assert len(sg.ELIGIBLE_VOLUME_SPECS) == 17
    for scroll in sg.ELIGIBLE_VOLUME_SPECS:
        spec = sg.get_eligible_spec(scroll)
        assert spec.volume_id == prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES[scroll]
    with pytest.raises(ValueError, match="not an eligible"):
        sg.get_eligible_spec("PHerc0846B")


def test_centroid_axis_and_radius_along_bearing() -> None:
    vol = np.zeros((64, 100, 100), dtype=np.uint8)
    yy, xx = np.indices((100, 100))
    disk = (yy - 50) ** 2 + (xx - 60) ** 2 <= 25**2
    vol[10:55, disk] = 150
    pts = sg.centroid_axis_from_level5(vol, step_slices=8, min_px=500)
    assert len(pts) >= 4
    assert all(abs(p["x"] - (60 * 32 + 15.5)) < 40 for p in pts)
    r = sg.radius_along_bearing(vol[24], 60.0, 50.0, 0.0)
    assert 24.0 <= r <= 26.0


def test_validate_seed_voxel_filters_saturated_and_air() -> None:
    m7 = np.zeros((120, 120, 120), dtype=np.uint8)
    m7[60, 60, 62] = 200
    ct0 = np.full((120, 120, 120), 120, dtype=np.uint8)
    ok = sg.validate_seed_voxel((60, 60, 60), _FakeZarr(m7), _FakeZarr(ct0), half=16)
    assert ok["xyz"] == [62.0, 60.0, 60.0]

    sat = np.full((120, 120, 120), 200, dtype=np.uint8)
    bad_sat = sg.validate_seed_voxel((60, 60, 60), _FakeZarr(sat), _FakeZarr(ct0), half=16)
    assert "saturated" in bad_sat["rejected"]

    air = np.zeros((120, 120, 120), dtype=np.uint8)
    bad_air = sg.validate_seed_voxel((60, 60, 60), _FakeZarr(m7), _FakeZarr(air), half=16)
    assert "outside" in bad_air["rejected"]


def test_compute_patch_overlaps_and_build_growth_protocol(tmp_path) -> None:
    p_old = tmp_path / "old"
    p_dup = tmp_path / "dup"
    p_new = tmp_path / "new"
    _write_patch(p_old, z_offset=500.0)
    _write_patch(p_dup, z_offset=504.0)
    _write_patch(p_new, z_offset=900.0)
    ov = sg.compute_patch_overlaps({"dup": p_dup, "new": p_new}, {"old": p_old}, tolerance_voxels=15.0)
    assert ov["dup"]["max_overlap_share"] == 1.0
    assert ov["new"]["max_overlap_share"] == 0.0

    proto = sg.build_growth_protocol(
        "test-batch",
        {
            "s1": {"scroll": "PHerc0191", "xyz": [100.0, 200.0, 300.0]},
            "s2": {"scroll": "PHerc0826", "xyz": [110.0, 210.0, 310.0]},
        },
        generations=75,
        generations_by_seed={"s1": 150},
    )
    assert set(proto["scrolls"]) == {"PHerc0191", "PHerc0826"}
    assert proto["seeds"]["generations"] == {"s1": 150}


def test_summarize_pipeline_output_writes_tables_and_gate_counts(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    (out_dir / "gate1").mkdir(parents=True)
    (out_dir / "gate2").mkdir(parents=True)
    patch_root = tmp_path / "patches"
    (patch_root / "p1").mkdir(parents=True)
    (patch_root / "p1" / "meta.json").write_text(
        '{"area_cm2": 8.5, "bbox": [[0, 0, 100], [100, 100, 500]]}', encoding="utf-8"
    )
    (out_dir / "results.json").write_text(
        '{"p1": {"scroll": "PHerc0191", "ct_support": 0.99, "geometry": {"good_px": 100, "share_contrast_gt_4": 0.45, "share_peak_within_2": 0.30}, '
        '"statistics": {"interior_px": 1000, "positive_px_fwd": 100, "positive_px_rev": 20, "share_fwd": 0.10, "share_rev": 0.02, "ratio": 5.0, "screen_pass": true, "windows_ranked": 1}, '
        '"statistics_margin96": {"interior_px": 1200, "positive_px_fwd": 120, "positive_px_rev": 24, "share_fwd": 0.10, "share_rev": 0.02, "ratio": 5.0, "screen_pass": true, "windows_ranked": 1}}}',
        encoding="utf-8",
    )
    (out_dir / "gate1" / "p1_r0_c0.json").write_text(
        '{"label": "p1_r0_c0", "scroll": "PHerc0191", "ranked_at_margin": 384, "difference": 0.08, "share_fwd": 0.10, "share_rev": 0.02, '
        '"gate1": {"384": {"evaluable": true, "forward_peak_shift": 0, "forward_peak_share": 0.10, "reversed_max_share": 0.02, "pass": true}}}',
        encoding="utf-8",
    )
    (out_dir / "gate2" / "p1_r0_c0.json").write_text(
        '{"label": "p1_r0_c0", "share_fwd": 0.12, "share_rev": 0.04, "ratio": 3.0, "pass": true}',
        encoding="utf-8",
    )
    res = sg.summarize_pipeline_output(out_dir, patch_root, {"p1": "PHerc0191"})
    assert res["gates"]["gate1_pass"] == 1 and res["gates"]["gate2_pass"] == 1
    assert (out_dir / "summary_table.md").is_file() and (out_dir / "gates_table.md").is_file()


def test_assess_patch_geometry_flags_stretched_buckled_patch(tmp_path: Path) -> None:
    # Clean flat 20-voxel grid -> area_ratio ~ 1.0, bend ~ 0 deg -> PASS
    clean = tmp_path / "clean"
    clean.mkdir()
    rr, cc = np.indices((20, 20), dtype=np.float32)
    tifffile.imwrite(clean / "x.tif", 100.0 + cc * 20.0)
    tifffile.imwrite(clean / "y.tif", np.full((20, 20), 200.0, dtype=np.float32))
    tifffile.imwrite(clean / "z.tif", 500.0 + rr * 20.0)
    (clean / "meta.json").write_text('{"format": "tifxyz", "scale": [0.05, 0.05]}', encoding="utf-8")
    qc_ok = sg.assess_patch_geometry(clean, pixel_um=9.362)
    assert qc_ok["qc_pass"] is True
    assert 0.98 <= qc_ok["area_ratio"] <= 1.02
    assert qc_ok["bend_deg_med"] < 1.0

    # Stretched + 2D egg-crate buckled grid -> FAIL
    buckled = tmp_path / "buckled"
    buckled.mkdir()
    tifffile.imwrite(buckled / "x.tif", 100.0 + cc * 30.0)
    tifffile.imwrite(buckled / "y.tif", 200.0 + 25.0 * np.sin(cc * 1.2) * np.cos(rr * 1.2))
    tifffile.imwrite(buckled / "z.tif", 500.0 + rr * 28.0)
    (buckled / "meta.json").write_text('{"format": "tifxyz", "scale": [0.05, 0.05]}', encoding="utf-8")
    qc_bad = sg.assess_patch_geometry(buckled, pixel_um=9.362)
    assert qc_bad["qc_pass"] is False
    assert any("area_ratio" in r for r in qc_bad["qc_reasons"])
    assert any("bend_med" in r for r in qc_bad["qc_reasons"])


def test_build_growth_protocol_wires_drift_resistant_params_and_per_seed_anchors() -> None:
    proto = sg.build_growth_protocol(
        "ct-guided-test",
        {"s1": {"scroll": "PHerc0826", "xyz": [1000.0, 2000.0, 3000.0]}},
        use_drift_resistant_params=True,
        seed_params={"s1": {"seed_anchor_xyz": [1000.0, 2000.0, 3000.0], "z_min": 1000, "z_max": 5000}},
        max_parallel=8,
    )
    gp = proto["grower"]["params"]
    assert gp["snap_weight"] == sg.RECOMMENDED_VC3D_LOSS_WEIGHTS["snap_weight"]
    assert gp["straight_weight"] == sg.RECOMMENDED_VC3D_LOSS_WEIGHTS["straight_weight"]
    assert gp["dist_weight"] == sg.RECOMMENDED_VC3D_LOSS_WEIGHTS["dist_weight"]
    assert proto["grower"]["max_parallel"] == 8
    assert proto["seeds"]["params"]["s1"]["seed_anchor_xyz"] == [1000.0, 2000.0, 3000.0]


def test_build_prior_patch_kdtree_and_anisotropic_seed_spacing(tmp_path: Path) -> None:
    p_old = tmp_path / "old"
    _write_patch(p_old, z_offset=500.0)
    tree, n_nodes, counts = sg.build_prior_patch_kdtree({"old": p_old}, subsample=1)
    assert tree is not None and n_nodes == 400 and counts["old"] == 400
    d_near, _ = tree.query([120.0, 120.0, 500.0])
    d_far, _ = tree.query([120.0, 120.0, 900.0])
    assert d_near < 10.0 and d_far > 350.0

    # Normal along X=[1,0,0]: seed 250 vx away along X (distinct wraps!) is ALLOWED;
    # seed 250 vx away along Z (same sheet!) is REJECTED unless >=1600 vx along Z!
    n_x = np.array([1.0, 0.0, 0.0])
    selected = [(np.array([1000.0, 1000.0, 5000.0]), n_x)]
    assert sg._is_seed_separated_from_selected(np.array([1250.0, 1000.0, 5000.0]), n_x, selected) is True
    assert sg._is_seed_separated_from_selected(np.array([1000.0, 1000.0, 5500.0]), n_x, selected) is False
    assert sg._is_seed_separated_from_selected(np.array([1000.0, 1000.0, 6800.0]), n_x, selected) is True


def test_pick_ct_guided_seeds_deduplicates_prior_patches_and_enforces_prize_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sealed/reserved holdout scrolls must be rejected before any IO
    for forbidden in ("PHerc1447", "PHerc0841", "PHerc0846B"):
        with pytest.raises(ValueError, match="not an eligible"):
            sg.pick_ct_guided_seeds(forbidden, cache_root=tmp_path)

    # Prior patch centered near (50, 50, 50) -> candidate right on top of it must be deduped out
    p_old = tmp_path / "prior_patch"
    p_old.mkdir()
    rr, cc = np.indices((6, 6), dtype=np.float32)
    tifffile.imwrite(p_old / "x.tif", 45.0 + cc * 2.0)
    tifffile.imwrite(p_old / "y.tif", 45.0 + rr * 2.0)
    tifffile.imwrite(p_old / "z.tif", np.full((6, 6), 50.0, dtype=np.float32))
    (p_old / "meta.json").write_text('{"format": "tifxyz", "scale": [0.05, 0.05]}', encoding="utf-8")

    # Compact fake CT + m7 volumes (240x120x120 -> ~3.4 MB) with hits at x=50 and x=190
    m7_arr = np.zeros((120, 120, 240), dtype=np.uint8)
    m7_arr[50, 50, 50] = 255
    m7_arr[50, 50, 190] = 255
    ct0_arr = np.full((120, 120, 240), 120, dtype=np.uint8)

    class _FakeReader:
        def __init__(self, url: str, _cache_dir: Path, **_kw) -> None:
            self.arr = m7_arr if "surface-m7" in url else ct0_arr
            self.shape = np.array(self.arr.shape, dtype=np.int64)

        def read(self, lo, hi) -> np.ndarray:
            lo_a = np.maximum(np.asarray(lo, dtype=int), 0)
            hi_a = np.minimum(np.asarray(hi, dtype=int), self.arr.shape)
            return self.arr[lo_a[0] : hi_a[0], lo_a[1] : hi_a[1], lo_a[2] : hi_a[2]]

    monkeypatch.setattr(sg, "HttpZarrReader", _FakeReader)
    precomputed = {
        "axis_source": "published_umbilicus",
        "axis_json": str(tmp_path / "umb.json"),
        "safe_bbox": {"x_min": 0, "x_max": 230, "y_min": 0, "y_max": 115, "z_min": 0, "z_max": 115},
        "slabs": [
            {
                "xyz": [50.0, 50.0, 50.0],
                "empty": False,
                "ct_laminar_score": 88.0,
                "m7_sheet_score": 92.0,
                "seed_quality_score": 90.0,
                "abs_nz": 0.10,
                "plan_med": 0.85,
                "m7_plan": 0.98,
                "m7_nem": 0.95,
                "m7_share": 0.22,
                "dominant_normal_zyx": [0.0, 0.0, 1.0],
                "radial_fraction": 0.45,
                "bearing_deg": 90.0,
            },
            {
                "xyz": [190.0, 50.0, 50.0],
                "empty": False,
                "ct_laminar_score": 85.0,
                "m7_sheet_score": 90.0,
                "seed_quality_score": 87.0,
                "abs_nz": 0.12,
                "plan_med": 0.82,
                "m7_plan": 0.96,
                "m7_nem": 0.92,
                "m7_share": 0.24,
                "dominant_normal_zyx": [0.0, 0.0, 1.0],
                "radial_fraction": 0.65,
                "bearing_deg": 180.0,
            },
        ],
    }
    res = sg.pick_ct_guided_seeds(
        "PHerc0826",
        cache_root=tmp_path,
        prior_patches={"old": p_old},
        target_area_cm2=100.0,
        prior_clearance_voxels=120.0,
        precomputed_scan=precomputed,
    )
    assert res["rejected_prior_overlap"] == 1
    assert len(res["seeds"]) == 1
    only_name, only_seed = next(iter(res["seeds"].items()))
    assert only_seed["xyz"] == [190.0, 50.0, 50.0]
    assert res["seed_params"][only_name]["seed_anchor_xyz"] == [190.0, 50.0, 50.0]
    assert only_seed["prior_nearest_voxels"] >= 120.0
