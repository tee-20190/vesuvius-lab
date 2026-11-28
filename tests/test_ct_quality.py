"""Unit tests for vesuvius_lab.ct_quality (synthetic laminar sheets, crush detection, holdout guards, ranking)."""

from __future__ import annotations

import numpy as np
import pytest

from vesuvius_lab import ct_quality as cq


def _make_laminar_slab(
    *,
    shape: tuple[int, int, int] = (64, 96, 96),
    period_vox: float = 11.0,
    axis: int = 2,
    amp: float = 48.0,
    noise_std: float = 3.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic clean parallel papyrus stack (CT + aligned binary m7)."""
    rng = np.random.default_rng(seed)
    coords = np.indices(shape, dtype=np.float32)[axis]
    wave = np.cos(2.0 * np.pi * coords / float(period_vox))
    ct = np.clip(115.0 + amp * wave + rng.normal(0.0, noise_std, size=shape), 20, 245).astype(np.uint8)
    m7 = np.where(wave >= 0.45, 255, 0).astype(np.uint8)
    return ct, m7


def _make_crushed_slab(
    *,
    shape: tuple[int, int, int] = (64, 96, 96),
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic crushed / fused / isotropic mush slab with smeared m7."""
    rng = np.random.default_rng(seed)
    ct = np.clip(115.0 + rng.normal(0.0, 9.0, size=shape), 60, 175).astype(np.uint8)
    m7 = np.where(rng.random(shape) < 0.48, 255, 0).astype(np.uint8)
    return ct, m7


def test_score_ct_slab_separates_clean_laminar_from_crushed_and_tilted() -> None:
    clean_ct, clean_m7 = _make_laminar_slab(period_vox=11.0, axis=2)  # vertical sheets, normal along X
    tilted_ct, tilted_m7 = _make_laminar_slab(period_vox=11.0, axis=0)  # horizontal sheets, |n_z| ~ 1
    crushed_ct, crushed_m7 = _make_crushed_slab()

    s_clean = cq.score_ct_slab(clean_ct, pixel_um=9.362, m7_vol=clean_m7)
    s_tilted = cq.score_ct_slab(tilted_ct, pixel_um=9.362, m7_vol=tilted_m7)
    s_crushed = cq.score_ct_slab(crushed_ct, pixel_um=9.362, m7_vol=crushed_m7)

    assert not s_clean["empty"]
    assert s_clean["plan_med"] > 0.85
    assert s_clean["nematic"] > 0.90
    assert s_clean["abs_nz"] < 0.10
    assert s_clean["trough"] < -0.30
    assert s_clean["ct_laminar_score"] > 75.0
    assert s_clean["m7_sheet_score"] > 80.0
    assert s_clean["seed_quality_score"] > 78.0

    # Horizontal/tilted sheets have high |n_z| and lower preservation than vertical sheets
    assert s_tilted["abs_nz"] > 0.90
    assert s_tilted["preservation_score"] < s_clean["preservation_score"]

    # Crushed mush scores far below clean laminar sheets on every dimension
    assert s_crushed["ct_laminar_score"] < 35.0
    assert s_crushed["crush_level"] > 65.0
    assert s_crushed["seed_quality_score"] < s_clean["seed_quality_score"] - 40.0


def test_score_ct_slab_scale_invariance_between_8p64_and_9p36_um() -> None:
    # Same physical 110 um wrap period at 9.362 um (~11.75 vx) and 8.640 um (~12.73 vx)
    ct_936, m7_936 = _make_laminar_slab(period_vox=110.0 / 9.362, axis=2, seed=2)
    ct_864, m7_864 = _make_laminar_slab(period_vox=110.0 / 8.640, axis=2, seed=2)

    s9 = cq.score_ct_slab(ct_936, pixel_um=9.362, m7_vol=m7_936)
    s8 = cq.score_ct_slab(ct_864, pixel_um=8.640, m7_vol=m7_864)

    assert abs(s9["ct_laminar_score"] - s8["ct_laminar_score"]) < 6.0
    assert abs(s9["seed_quality_score"] - s8["seed_quality_score"]) < 6.0
    assert 90.0 <= s9["wrap_spacing_um"] <= 130.0
    assert 90.0 <= s8["wrap_spacing_um"] <= 130.0


def test_score_ct_slab_handles_empty_air_slab() -> None:
    empty = np.zeros((48, 48, 48), dtype=np.uint8)
    res = cq.score_ct_slab(empty, pixel_um=9.362, m7_vol=empty)
    assert res["empty"] is True
    assert res["ct_laminar_score"] == 0.0
    assert res["seed_quality_score"] == 0.0


def test_holdout_and_eligibility_guards_refuse_sealed_scrolls(tmp_path) -> None:
    for forbidden in ("PHerc1447", "PHerc0841"):
        with pytest.raises(ValueError, match="sealed/reserved holdout"):
            cq.scan_scroll_ct_quality(forbidden, cache_root=tmp_path)
    # PHerc0846B is refused unless allow_calibration_anchor=True
    with pytest.raises(ValueError, match="not an eligible"):
        cq.scan_scroll_ct_quality("PHerc0846B", cache_root=tmp_path, allow_calibration_anchor=False)


def test_level5_macro_geometry_and_stratified_sampling() -> None:
    vol5 = np.zeros((80, 100, 100), dtype=np.uint8)
    yy, xx = np.indices((100, 100))
    disk = (yy - 50) ** 2 + (xx - 50) ** 2 <= 28**2
    vol5[10:70, disk] = 140

    macro = cq.measure_level5_macro_geometry(vol5, pixel_um=9.362)
    assert macro["usable_slices"] == 60
    assert 0.9 <= macro["macro_aspect_ratio"] <= 1.15
    assert macro["macro_solidity"] > 0.95
    assert macro["volume_cm3"] > 0.0

    axis = [
        {"x": 50.0 * 32 + 15.5, "y": 50.0 * 32 + 15.5, "z": 12.0 * 32 + 15.5},
        {"x": 50.0 * 32 + 15.5, "y": 50.0 * 32 + 15.5, "z": 68.0 * 32 + 15.5},
    ]
    centers = cq.sample_scroll_slab_centers(vol5, axis)
    assert len(centers) >= 25
    bbox = cq.scroll_safe_bbox_from_level5(vol5)
    assert bbox["x_min"] < bbox["x_max"] and bbox["z_min"] < bbox["z_max"]


def test_select_top_scrolls_guarantees_both_voxel_sizes() -> None:
    fake_ranked = [
        {"scroll": "S1", "pixel_um": 9.362, "summary": {"composite_rank_score": 90.0}},
        {"scroll": "S2", "pixel_um": 9.362, "summary": {"composite_rank_score": 88.0}},
        {"scroll": "S3", "pixel_um": 9.362, "summary": {"composite_rank_score": 86.0}},
        {"scroll": "S4", "pixel_um": 9.362, "summary": {"composite_rank_score": 84.0}},
        {"scroll": "S5", "pixel_um": 8.640, "summary": {"composite_rank_score": 80.0}},
    ]
    top = cq.select_top_scrolls_dual_scale(fake_ranked, total_top=4, min_per_voxel_size=1)
    assert len(top) == 4
    assert {round(r["pixel_um"], 3) for r in top} == {9.362, 8.640}
    assert any(r["scroll"] == "S5" for r in top)
