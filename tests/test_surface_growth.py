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


def test_pick_lead_expansion_seeds_anti_drift_edges_and_bbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Holdout / non-eligible scrolls must be refused
    for forbidden in ("PHerc1447", "PHerc0841", "PHerc0846B"):
        with pytest.raises(ValueError, match="not an eligible"):
            sg.pick_lead_expansion_seeds(tmp_path / "missing", forbidden, cache_root=tmp_path)

    # Create a 40x40 patch at step=20 with a deliberately distorted node near the north midpoint
    patch_dir = tmp_path / "PHerc0813_ct17_z11455_f28_b5"
    patch_dir.mkdir()
    rr, cc = np.indices((40, 40), dtype=np.float32)
    x = 200.0 + cc * 20.0
    y = np.full((40, 40), 300.0, dtype=np.float32)
    z = 200.0 + rr * 20.0
    # Inject a buckled spike right at the north band center (r=9, c=20)
    y[9, 20] = 325.0
    tifffile.imwrite(patch_dir / "x.tif", x)
    tifffile.imwrite(patch_dir / "y.tif", y)
    tifffile.imwrite(patch_dir / "z.tif", z)
    (patch_dir / "meta.json").write_text(
        '{"format": "tifxyz", "scale": [0.05, 0.05], "seed": [600.0, 300.0, 600.0]}',
        encoding="utf-8",
    )

    m7_arr = np.zeros((1100, 450, 1100), dtype=np.uint8)
    m7_arr[200:1050, 300, 200:1050] = 255  # Thin clean sheet at y=300
    ct0_arr = np.full((1100, 450, 1100), 120, dtype=np.uint8)
    # Level-5 mask covering the scroll
    ct5_arr = np.zeros((40, 20, 40), dtype=np.uint8)
    ct5_arr[2:36, 4:15, 3:36] = 150

    class _FakeReader:
        def __init__(self, url: str, _cache_dir: Path, **_kw) -> None:
            if url.endswith("/5/"):
                self.arr = ct5_arr
            elif "surface-m7" in url:
                self.arr = m7_arr
            else:
                self.arr = ct0_arr
            self.shape = np.array(self.arr.shape, dtype=np.int64)

        def read(self, lo, hi) -> np.ndarray:
            lo_a = np.maximum(np.asarray(lo, dtype=int), 0)
            hi_a = np.minimum(np.asarray(hi, dtype=int), self.arr.shape)
            return self.arr[lo_a[0] : hi_a[0], lo_a[1] : hi_a[1], lo_a[2] : hi_a[2]]

    monkeypatch.setattr(sg, "HttpZarrReader", _FakeReader)
    res = sg.pick_lead_expansion_seeds(
        patch_dir,
        "PHerc0813",
        cache_root=tmp_path,
        edge_inset_nodes=8,
        extended_generations=175,
        edge_generations=75,
    )
    assert res["volume_id"] == prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES["PHerc0813"]
    assert res["extended_generations"] == 175
    assert 35.0 <= res["expected_center_area_cm2"] <= 60.0
    assert len(res["seeds"]) == 5
    assert all(v is not None and "xyz" in v for v in res["seeds"].values())

    # North edge seed must avoid the buckled spike at (9, 20) and snap cleanly on-sheet
    north = res["seeds"]["PHerc0813_ct17_z11455_f28_b5_edge_north"]
    assert north["edge_grid_rc"] != [9, 20]
    assert north["edge_local_step_err"] < 1.0
    assert north["distance_to_target_voxels"] <= 4.0

    # Anti-drift protocol wiring check
    proto = sg.build_growth_protocol(
        "lead-expand-test",
        res["seeds"],
        generations=75,
        generations_by_seed=res["generations_by_seed"],
        use_drift_resistant_params=True,
        seed_params=res["seed_params"],
        max_parallel=5,
    )
    gp = proto["grower"]["params"]
    assert gp["snap_weight"] == 0.2
    assert gp["straight_weight"] == 0.3
    assert gp["dist_weight"] == 1.5
    assert gp["sdir_weight"] == 1.2
    assert proto["grower"]["max_parallel"] == 5
    center_name = "PHerc0813_ct17_z11455_f28_b5_gen175"
    assert proto["seeds"]["generations"][center_name] == 175
    assert proto["seeds"]["params"][center_name]["seed_anchor_xyz"] == [600.0, 300.0, 600.0]
    assert proto["seeds"]["params"][center_name]["z_min"] >= res["safe_bbox"]["z_min"]
    assert proto["seeds"]["params"][center_name]["z_max"] <= res["safe_bbox"]["z_max"]


def test_discover_prior_patches_includes_deep_clean_and_skips_gpu_read_staging(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    _write_patch(out / "eligible-growth-batch4-pherc0826" / "colab_out" / "patches" / "PHerc0826_z6700_f35", 500.0)
    _write_patch(out / "deep-clean-pherc0826-w234-20261127" / "colab_out" / "patches" / "PHerc0826_ct17_z12607_f28_b132", 600.0)
    _write_patch(out / "lead-expand-pherc0826-ct17-20261128" / "colab_out" / "patches" / "PHerc0826_ct17_gen175", 620.0)
    _write_patch(out / "scale-clean-pherc0826-20261128" / "colab_out" / "patches" / "PHerc0826_sc01_z11000", 700.0)
    # These staging / gpu-read copies must be ignored
    _write_patch(out / "deep-clean-pherc0826-w234-gpu-read-20261127" / "meshes" / "PHerc0826_ct17_z12607_f28_b132", 600.0)
    _write_patch(out / "deep-clean-pherc0826-w234-20261127" / "pipeline_job_staging" / "PHerc0826_ct17_copy", 600.0)

    found = sg.discover_prior_patches(tmp_path, scroll="PHerc0826")
    assert set(found) == {
        "eligible-growth-batch4-pherc0826/PHerc0826_z6700_f35",
        "deep-clean-pherc0826-w234-20261127/PHerc0826_ct17_z12607_f28_b132",
        "lead-expand-pherc0826-ct17-20261128/PHerc0826_ct17_gen175",
        "scale-clean-pherc0826-20261128/PHerc0826_sc01_z11000",
    }


def test_pick_ct_guided_seeds_planned_protocol_dedup_and_priority_z_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Write a planned gen175 lead-expansion protocol at (50, 50, 50)
    planned_proto = tmp_path / "lead_protocol.json"
    planned_proto.write_text(
        '{"grower": {"params": {"generations": 75}}, '
        '"seeds": {"xyz": {"PHerc0826_ct17_gen175": [50.0, 50.0, 50.0]}, '
        '"scroll": {"PHerc0826_ct17_gen175": "PHerc0826"}, '
        '"generations": {"PHerc0826_ct17_gen175": 175}}}',
        encoding="utf-8",
    )

    m7_arr = np.zeros((420, 120, 360), dtype=np.uint8)
    m7_arr[50, 50, 50] = 255    # Right on planned seed
    m7_arr[350, 50, 50] = 255   # Same sheet (euclid=300>=220, but d_norm=0 & d_tang=300<3900) -> must reject!
    m7_arr[350, 50, 300] = 255  # Distinct wrap (d_norm=250>=120, euclid=390>=220) & in priority Z band [300, 400]
    m7_arr[60, 50, 300] = 255   # Distinct wrap outside priority Z band with higher raw score
    ct0_arr = np.full((420, 120, 360), 120, dtype=np.uint8)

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
        "safe_bbox": {"x_min": 0, "x_max": 355, "y_min": 0, "y_max": 115, "z_min": 0, "z_max": 415},
        "slabs": [
            {
                "xyz": [50.0, 50.0, 350.0],
                "empty": False,
                "ct_laminar_score": 92.0,
                "m7_sheet_score": 96.0,
                "seed_quality_score": 94.0,
                "abs_nz": 0.10,
                "plan_med": 0.85,
                "m7_plan": 0.98,
                "m7_nem": 0.95,
                "m7_share": 0.22,
                "dominant_normal_zyx": [0.0, 0.0, 1.0],
                "radial_fraction": 0.30,
                "bearing_deg": 10.0,
            },
            {
                "xyz": [300.0, 50.0, 60.0],
                "empty": False,
                "ct_laminar_score": 90.0,
                "m7_sheet_score": 95.0,
                "seed_quality_score": 92.0,
                "abs_nz": 0.10,
                "plan_med": 0.85,
                "m7_plan": 0.98,
                "m7_nem": 0.95,
                "m7_share": 0.22,
                "dominant_normal_zyx": [0.0, 0.0, 1.0],
                "radial_fraction": 0.50,
                "bearing_deg": 90.0,
            },
            {
                "xyz": [300.0, 50.0, 350.0],
                "empty": False,
                "ct_laminar_score": 82.0,
                "m7_sheet_score": 88.0,
                "seed_quality_score": 85.0,
                "abs_nz": 0.10,
                "plan_med": 0.85,
                "m7_plan": 0.98,
                "m7_nem": 0.95,
                "m7_share": 0.22,
                "dominant_normal_zyx": [0.0, 0.0, 1.0],
                "radial_fraction": 0.65,
                "bearing_deg": 180.0,
            },
        ],
    }
    res = sg.pick_ct_guided_seeds(
        "PHerc0826",
        cache_root=tmp_path,
        planned_protocols=[planned_proto],
        target_area_cm2=200.0,
        min_tangential_voxels=100.0,
        priority_z_range=(300.0, 400.0),
        priority_z_bonus=15.0,
        seed_prefix="sc",
        precomputed_scan=precomputed,
    )
    assert res["planned_seeds_excluded"] == 1
    assert res["rejected_planned_overlap"] == 1
    seed_names = list(res["seeds"].keys())
    assert len(seed_names) == 2
    # Priority Z band seed (z=350, raw 85 + 15 bonus = 100) must rank #1 ahead of z=60 (raw 92)
    assert seed_names[0].startswith("PHerc0826_sc01_z350_")
    assert res["seeds"][seed_names[0]]["in_priority_z_band"] is True
    assert seed_names[1].startswith("PHerc0826_sc02_z60_")
    assert res["seeds"][seed_names[1]]["in_priority_z_band"] is False


def test_http_zarr_reader_retries_permission_error_and_serializes_same_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "zarr_cache"
    cache_dir.mkdir()
    (cache_dir / ".zarray").write_text(
        '{"shape": [4, 4, 4], "chunks": [4, 4, 4], "dtype": "|u1", "compressor": null}',
        encoding="utf-8",
    )
    chunk_path = cache_dir / "0" / "0" / "0"
    chunk_path.parent.mkdir(parents=True)
    payload = np.arange(64, dtype=np.uint8).tobytes()
    chunk_path.write_bytes(payload)

    reader = sg.HttpZarrReader("https://example.invalid/zarr", cache_dir)
    calls = {"n": 0}
    orig_read_bytes = Path.read_bytes

    def _flaky_read_bytes(self: Path) -> bytes:
        if self == chunk_path and calls["n"] < 2:
            calls["n"] += 1
            raise PermissionError("simulated Windows replace contention")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _flaky_read_bytes)
    monkeypatch.setattr(sg.time, "sleep", lambda _s: None)
    blk = reader.block((0, 0, 0))
    assert calls["n"] == 2
    assert blk.shape == (4, 4, 4)
    assert int(blk[0, 1, 1]) == 5


def test_partition_balanced_waves_avoids_runt_tail_waves() -> None:
    waves_34 = sg.partition_balanced_waves(list(range(34)), 20)
    assert [len(w) for w in waves_34] == [17, 17]
    assert [x for w in waves_34 for x in w] == list(range(34))

    waves_55 = sg.partition_balanced_waves(list(range(55)), 20)
    assert [len(w) for w in waves_55] == [19, 18, 18]
    assert [x for w in waves_55 for x in w] == list(range(55))

    waves_70 = sg.partition_balanced_waves(list(range(70)), 24)
    assert [len(w) for w in waves_70] == [24, 23, 23]

    assert sg.partition_balanced_waves([], 20) == []
    assert [len(w) for w in sg.partition_balanced_waves(list(range(8)), 20)] == [8]


def test_pick_lead_expansion_seeds_window_center_and_north_fan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_dir = tmp_path / "PHerc0826_ct17_z12607_f28_b132_edge_north"
    patch_dir.mkdir()
    rr, cc = np.indices((60, 60), dtype=np.float32)
    tifffile.imwrite(patch_dir / "x.tif", 200.0 + cc * 20.0)
    tifffile.imwrite(patch_dir / "y.tif", np.full((60, 60), 300.0, dtype=np.float32))
    tifffile.imwrite(patch_dir / "z.tif", 1400.0 - rr * 20.0)
    (patch_dir / "meta.json").write_text(
        '{"format": "tifxyz", "scale": [0.05, 0.05], "seed": [800.0, 300.0, 800.0]}',
        encoding="utf-8",
    )

    m7_arr = np.zeros((1600, 450, 1600), dtype=np.uint8)
    m7_arr[150:1500, 300, 150:1500] = 255
    ct0_arr = np.full((1600, 450, 1600), 120, dtype=np.uint8)
    ct5_arr = np.zeros((55, 20, 55), dtype=np.uint8)
    ct5_arr[4:50, 4:15, 4:50] = 150

    class _FakeReader:
        def __init__(self, url: str, _cache_dir: Path, **_kw) -> None:
            if url.endswith("/5/"):
                self.arr = ct5_arr
            elif "surface-m7" in url:
                self.arr = m7_arr
            else:
                self.arr = ct0_arr
            self.shape = np.array(self.arr.shape, dtype=np.int64)

        def read(self, lo, hi) -> np.ndarray:
            lo_a = np.maximum(np.asarray(lo, dtype=int), 0)
            hi_a = np.minimum(np.asarray(hi, dtype=int), self.arr.shape)
            return self.arr[lo_a[0] : hi_a[0], lo_a[1] : hi_a[1], lo_a[2] : hi_a[2]]

    monkeypatch.setattr(sg, "HttpZarrReader", _FakeReader)
    res = sg.pick_lead_expansion_seeds(
        patch_dir,
        "PHerc0826",
        cache_root=tmp_path,
        edge_inset_nodes=6,
        extended_generations=175,
        edge_generations=75,
        center_window_rc=(200, 0),
        window_px=600,
        edge_mode="north_fan",
    )
    assert res["edge_mode"] == "north_fan"
    assert res["center_window_rc"] == [200, 0]
    expected_keys = {
        "PHerc0826_ct17_z12607_f28_b132_edge_north_r200_c0_gen175",
        "PHerc0826_ct17_z12607_f28_b132_edge_north_edge_north_west",
        "PHerc0826_ct17_z12607_f28_b132_edge_north_edge_north_east",
        "PHerc0826_ct17_z12607_f28_b132_edge_north_edge_west",
        "PHerc0826_ct17_z12607_f28_b132_edge_north_edge_east",
    }
    assert set(res["seeds"]) == expected_keys
    center = res["seeds"]["PHerc0826_ct17_z12607_f28_b132_edge_north_r200_c0_gen175"]
    assert center["role"] == "extended_window_center"
    assert center["distance_to_target_voxels"] <= 4.0
    # Center of window (200, 0) with window_px=600 at scale=0.05 -> grid (25, 15) -> x~500, z~900
    assert 350.0 <= center["xyz"][0] <= 650.0
    assert 750.0 <= center["xyz"][2] <= 1050.0

    with pytest.raises(ValueError, match="Unsupported edge_mode"):
        sg.pick_lead_expansion_seeds(patch_dir, "PHerc0826", cache_root=tmp_path, edge_mode="bogus")


def test_vc3d_cc0c530_pin_recalibrated_weights_and_runner_env(tmp_path: Path) -> None:
    import importlib.util

    runner_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "colab_grow_runner.py"
    spec = importlib.util.spec_from_file_location("colab_grow_runner_testmod", runner_path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    expected_url = (
        "https://github.com/ScrollPrize/villa/releases/download/vc3d-archive-latest-461875983/"
        "VC3D-cc0c530-2026-11-28-linux-x86_64.AppImage"
    )
    expected_sha = "48e79e0d6d5b340ea029c59c0a81c242f9d7462518b4515eef8c132d8a6e7e12"
    assert sg.VC3D_APPIMAGE_URL == expected_url
    assert sg.VC3D_APPIMAGE_SHA256 == expected_sha
    assert runner.DEFAULT_APPIMAGE_URL == expected_url
    assert runner.DEFAULT_APPIMAGE_SHA256 == expected_sha
    assert runner.appimage_filename_from_url(expected_url) == "VC3D-cc0c530-2026-11-28-linux-x86_64.AppImage"

    assert sg.RECOMMENDED_VC3D_LOSS_WEIGHTS == {
        "normal_weight": 10.0,
        "dist_weight": 1.5,
        "straight_weight": 0.3,
        "snap_weight": 0.2,
        "sdir_weight": 1.2,
    }
    assert sg.VC3D_WEIGHT_PRESETS["balanced"] == sg.RECOMMENDED_VC3D_LOSS_WEIGHTS
    assert sg.VC3D_WEIGHT_PRESETS["compressed"]["snap_weight"] == 0.15
    assert sg.VC3D_WEIGHT_PRESETS["compressed"]["sdir_weight"] == 1.5

    env = runner.build_grow_env(tmp_path / "cfg", base_env={"PATH": "/usr/bin"})
    assert env["VC3D_CONFIG_DIR"] == str(tmp_path / "cfg")
    assert env["VC_GRID_CACHE_BYTES"] == "8589934592"
    assert env["OPENBLAS_NUM_THREADS"] == "1"

    proto = sg.build_growth_protocol(
        "cc0c530-check",
        {"s1": {"scroll": "PHerc0826", "xyz": [1000.0, 2000.0, 3000.0]}},
        use_drift_resistant_params=True,
    )
    assert proto["appimage"] == {"url": expected_url, "sha256": expected_sha}
    assert proto["grower"]["env"] == {
        "VC_GRID_CACHE_BYTES": "8589934592",
        "OPENBLAS_NUM_THREADS": "1",
    }


def test_upgrade_growth_protocol_updates_appimage_weights_and_enforces_prize_guards() -> None:
    legacy = {
        "study": "scale-clean-20261128-pherc0826-wave2",
        "standing": "Exploratory wave 2.",
        "appimage": {
            "url": "https://example.invalid/VC3D-c8f3ba4-2026-11-20-linux-x86_64.AppImage",
            "sha256": "ed4846d5985ac3e67e2a5881e8c915a8fab111289a021f896cb49ab96dc290f9",
        },
        "grower": {
            "rng_seed": 1,
            "max_parallel": 8,
            "params": {
                "generations": 75,
                "min_area_cm": 0.3,
                "mode": "random_seed",
                "thread_limit": 1,
                "use_cuda": False,
                "voxelsize": 9.362,
                "normal_weight": 10.0,
                "dist_weight": 1.5,
                "straight_weight": 0.5,
                "snap_weight": 0.4,
                "sdir_weight": 1.0,
            },
        },
        "scrolls": {"PHerc0826": {"volume": "old", "normal_grids": "old", "voxelsize": 9.362}},
        "seeds": {
            "xyz": {"PHerc0826_sc21": [5952.0, 4288.0, 5696.0]},
            "scroll": {"PHerc0826_sc21": "PHerc0826"},
            "params": {"PHerc0826_sc21": {"seed_anchor_xyz": [5952.0, 4288.0, 5696.0], "z_min": 3596, "z_max": 7796}},
        },
    }
    upgraded = sg.upgrade_growth_protocol(legacy, study_suffix="-cc0c530")
    assert upgraded["study"] == "scale-clean-20261128-pherc0826-wave2-cc0c530"
    assert upgraded["appimage"] == {"url": sg.VC3D_APPIMAGE_URL, "sha256": sg.VC3D_APPIMAGE_SHA256}
    gp = upgraded["grower"]["params"]
    assert gp["normal_weight"] == 10.0
    assert gp["dist_weight"] == 1.5
    assert gp["straight_weight"] == 0.3
    assert gp["snap_weight"] == 0.2
    assert gp["sdir_weight"] == 1.2
    assert upgraded["grower"]["env"] == {
        "VC_GRID_CACHE_BYTES": "8589934592",
        "OPENBLAS_NUM_THREADS": "1",
    }
    assert upgraded["seeds"] == legacy["seeds"]
    assert upgraded["scrolls"]["PHerc0826"]["volume"] == sg.ELIGIBLE_VOLUME_SPECS["PHerc0826"].m7_s3_uri

    # Holdout scrolls must be rejected
    bad_holdout = {
        **legacy,
        "scrolls": {"PHerc1447": {"volume": "x", "normal_grids": "y", "voxelsize": 8.64}},
        "seeds": {"xyz": {"bad": [1.0, 2.0, 3.0]}, "scroll": {"bad": "PHerc1447"}},
    }
    with pytest.raises(ValueError, match="not an eligible"):
        sg.upgrade_growth_protocol(bad_holdout)

    with pytest.raises(ValueError, match="Unknown weight_preset"):
        sg.upgrade_growth_protocol(legacy, weight_preset="bogus")
