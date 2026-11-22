"""Pure-NumPy checks of the inference numerics against the upstream villa definitions."""

from __future__ import annotations

import numpy as np
import pytest

from vesuvius_lab import flat_inference as fi

# --- robust MAD normalization ----------------------------------------------------------------


def independent_robust_mad(patch: np.ndarray, lower: float = 1.0, upper: float = 99.0) -> np.ndarray:
    """The textbook definition, written without any of the module's helpers."""
    x = patch.astype(np.float64)
    low, high = np.percentile(x, [lower, upper])
    clipped = np.clip(patch.astype(np.float32), np.float32(low), np.float32(high)).astype(np.float64)
    center = np.median(clipped)
    mad = np.median(np.abs(clipped - center))
    return ((clipped - center) / (1.4826 * mad)).astype(np.float32)


def test_linear_percentiles_match_numpy_in_float64() -> None:
    rng = np.random.default_rng(0)
    for values in (
        rng.integers(0, 256, size=10_007).astype(np.float32),
        rng.normal(size=4_096).astype(np.float32),
        np.array([3.0], dtype=np.float32),
        np.array([1.0, 2.0], dtype=np.float32),
    ):
        percents = (0.0, 1.0, 37.5, 50.0, 99.0, 100.0)
        expected = np.percentile(values.astype(np.float64), percents)
        np.testing.assert_allclose(fi.linear_percentiles(values, percents), expected, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="empty"):
        fi.linear_percentiles(np.array([], dtype=np.float32), (50.0,))


def test_robust_mad_matches_definition_on_ct_like_patch() -> None:
    rng = np.random.default_rng(1)
    patch = rng.normal(120, 30, size=(17, 64, 64)).clip(0, 255).astype(np.uint8)
    got = fi.robust_mad_normalize(patch)
    assert got.dtype == np.float32 and got.shape == patch.shape
    np.testing.assert_allclose(got, independent_robust_mad(patch), rtol=1e-6, atol=1e-6)
    # Clipped at the 1st / 99th percentiles, centred on the median.
    assert np.median(got) == pytest.approx(0.0, abs=1e-6)
    assert (got == got.min()).mean() >= 0.01 and (got == got.max()).mean() >= 0.01


def test_robust_mad_upstream_degenerate_anchors() -> None:
    # villa tests/ink_detection/test_numerical_foundation.py: a constant image maps to zeros ...
    np.testing.assert_array_equal(
        fi.robust_mad_normalize(np.full(4, 7, dtype=np.float32)), np.zeros(4, dtype=np.float32)
    )
    # ... and a zero-MAD, non-constant image falls back to the population std (here 4).
    np.testing.assert_allclose(
        fi.robust_mad_normalize(np.array([0, 0, 0, 0, 10], dtype=np.float32), lower=0, upper=100),
        np.array([0, 0, 0, 0, 2.5], dtype=np.float32),
    )
    assert fi.robust_scale(mad=2.0, deviation=9.0, span=9.0) == pytest.approx(2.9652)
    assert fi.robust_scale(mad=0.0, deviation=4.0, span=10.0) == 4.0
    assert fi.robust_scale(mad=0.0, deviation=0.0, span=10.0) == 5.0
    assert fi.robust_scale(mad=0.0, deviation=0.0, span=0.0) == 1.0


def test_robust_mad_uses_padding_and_does_not_mutate_input() -> None:
    rng = np.random.default_rng(2)
    core = rng.integers(60, 200, size=(17, 32, 32)).astype(np.uint8)
    padded = np.zeros((17, 64, 64), dtype=np.uint8)
    padded[:, :32, :32] = core
    before = padded.copy()
    normalized = fi.robust_mad_normalize(padded)
    np.testing.assert_array_equal(padded, before)
    # Upstream normalizes the zero-padded patch as one channel, so the padding shifts the stats.
    assert not np.allclose(normalized[:, :32, :32], fi.robust_mad_normalize(core))
    with pytest.raises(ValueError, match="finite"):
        fi.robust_mad_normalize(np.array([1.0, np.nan], dtype=np.float32))
    assert fi.robust_mad_normalize(np.empty((0,), dtype=np.float32)).shape == (0,)


def test_normalizing_then_reversing_depth_equals_reversing_then_normalizing() -> None:
    """Justifies the runner's reversed-depth control: flip the normalized patch on the GPU."""
    rng = np.random.default_rng(3)
    patch = rng.integers(0, 256, size=(17, 48, 48)).astype(np.uint8)
    np.testing.assert_array_equal(
        fi.robust_mad_normalize(patch[::-1]), fi.robust_mad_normalize(patch)[::-1]
    )


# --- Z window selection ----------------------------------------------------------------------


def test_centered_17_slice_window_matches_upstream() -> None:
    # 28-layer 9.36 um surface volumes: upstream start = 28 // 2 - 17 // 2 = 6.
    np.testing.assert_array_equal(fi.select_layer_indices(28, 17), np.arange(6, 23))
    # 31-layer 8.64 um surface volumes: start = 15 - 8 = 7.
    np.testing.assert_array_equal(fi.select_layer_indices(31, 17), np.arange(7, 24))
    np.testing.assert_array_equal(fi.select_layer_indices(17, 17), np.arange(17))
    np.testing.assert_array_equal(fi.select_layer_indices(21, 17), np.arange(2, 19))
    assert fi.select_layer_indices(28, 17).dtype == np.int64


def test_reverse_is_the_same_layers_in_opposite_order() -> None:
    forward = fi.select_layer_indices(28, 17, direction="forward")
    reverse = fi.select_layer_indices(28, 17, direction="reverse")
    np.testing.assert_array_equal(reverse, forward[::-1])
    assert reverse[0] == 22 and reverse[-1] == 6
    with pytest.raises(ValueError, match="direction"):
        fi.select_layer_indices(28, 17, direction="both")


def test_z_offset_shifts_the_window_and_respects_volume_bounds() -> None:
    np.testing.assert_array_equal(fi.select_layer_indices(28, 17, offset=-2), np.arange(4, 21))
    np.testing.assert_array_equal(fi.select_layer_indices(28, 17, offset=2), np.arange(8, 25))
    np.testing.assert_array_equal(
        fi.select_layer_indices(28, 17, offset=2, direction="reverse"), np.arange(8, 25)[::-1]
    )
    assert fi.feasible_offset_range(28, 17) == (-6, 5)
    assert fi.feasible_offset_range(31, 17) == (-7, 7)
    assert fi.feasible_offset_range(17, 17) == (0, 0)
    np.testing.assert_array_equal(fi.select_layer_indices(28, 17, offset=-6), np.arange(0, 17))
    np.testing.assert_array_equal(fi.select_layer_indices(28, 17, offset=5), np.arange(11, 28))
    with pytest.raises(ValueError, match="outside the volume depth 28"):
        fi.select_layer_indices(28, 17, offset=6)
    with pytest.raises(ValueError, match="outside the volume depth 28"):
        fi.select_layer_indices(28, 17, offset=-7)
    with pytest.raises(ValueError, match="smaller than the model input depth"):
        fi.select_layer_indices(12, 17)


def test_shifted_control_is_clamped_when_depth_does_not_permit() -> None:
    assert fi.clamp_offset(28, 17, -6) == -6
    assert fi.clamp_offset(28, 17, 6) == 5  # +6 does not fit in 28 layers
    assert fi.clamp_offset(31, 17, 6) == 6 and fi.clamp_offset(31, 17, -6) == -6
    assert fi.clamp_offset(17, 17, 6) == 0  # no room at all: control is skipped


# --- tiling and Hann blending ----------------------------------------------------------------


def test_stride_and_tile_schedule_match_upstream() -> None:
    assert fi.resolve_stride(384, 0.5) == 192
    assert fi.resolve_stride(128, 0.5) == 64
    assert fi.resolve_stride(128, 0.0) == 128
    with pytest.raises(ValueError, match="overlap"):
        fi.resolve_stride(128, 1.0)

    assert fi.sliding_positions(100, 128, 64) == [0]
    assert fi.sliding_positions(128, 128, 64) == [0]
    assert fi.sliding_positions(300, 128, 64) == [0, 64, 128, 172]  # last one boundary-aligned
    positions = fi.sliding_positions(4220, 384, 192)
    assert positions[0] == 0 and positions[-1] == 4220 - 384
    assert max(np.diff(positions)) <= 192
    assert fi.tile_origins((300, 100), 128, 64) == [(0, 0), (64, 0), (128, 0), (172, 0)]


@pytest.mark.parametrize("patch_size", [8, 128, 129, 384])
def test_hann_importance_map_definition(patch_size: int) -> None:
    weight = fi.hann_importance_map(patch_size)
    n = np.arange(patch_size)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * n / (patch_size - 1))  # torch.hann_window(periodic=False)
    expected = np.outer(window, window)
    expected = np.maximum(expected / expected.max(), 0.001)
    assert weight.dtype == np.float32 and weight.shape == (patch_size, patch_size)
    np.testing.assert_allclose(weight, expected, atol=1e-6)
    assert weight.max() == pytest.approx(1.0)
    assert weight[0, 0] == pytest.approx(0.001) and weight.min() == pytest.approx(0.001)
    np.testing.assert_array_equal(weight, weight.T)
    np.testing.assert_allclose(weight, weight[::-1, ::-1], atol=1e-7)


def test_blending_is_a_weighted_average() -> None:
    patch, stride, shape = 16, 8, (40, 52)
    weight = fi.hann_importance_map(patch)

    constant = fi.BlendAccumulator(shape, weight)
    for y0, x0 in fi.tile_origins(shape, patch, stride):
        constant.add(y0, x0, np.full((patch, patch), 0.37, dtype=np.float32))
    np.testing.assert_allclose(constant.finalize(), 0.37, atol=1e-6)

    # Two overlapping tiles with different values: each pixel is their weight-normalized mix.
    pair = fi.BlendAccumulator((16, 24), weight)
    pair.add(0, 0, np.full((patch, patch), 0.2, dtype=np.float32))
    pair.add(0, 8, np.full((patch, patch), 0.8, dtype=np.float32))
    blended = pair.finalize()
    np.testing.assert_allclose(blended[:, :8], 0.2, atol=1e-6)
    np.testing.assert_allclose(blended[:, 16:], 0.8, atol=1e-6)
    expected = (0.2 * weight[:, 8:] + 0.8 * weight[:, :8]) / (weight[:, 8:] + weight[:, :8])
    np.testing.assert_allclose(blended[:, 8:16], expected, atol=1e-6)

    # A tile hanging over the edge only contributes its valid part; untouched pixels stay 0.
    edge = fi.BlendAccumulator((10, 30), weight)
    edge.add(0, 0, np.full((patch, patch), 0.5, dtype=np.float32))
    out = edge.finalize()
    np.testing.assert_allclose(out[:, :16], 0.5, atol=1e-6)
    np.testing.assert_array_equal(out[:, 16:], 0.0)


def test_uint8_encoding_truncates_like_upstream() -> None:
    np.testing.assert_array_equal(
        fi.to_uint8(np.array([0.0, 0.5, 0.999, 1.0, 1.7, -0.2], dtype=np.float32)),
        np.array([0, 127, 254, 255, 255, 0], dtype=np.uint8),
    )


def test_read_padded_patch_zero_pads_bottom_and_right() -> None:
    volume = np.arange(2 * 5 * 7, dtype=np.uint8).reshape(2, 5, 7) + 1
    patch = fi.read_padded_patch(volume, 3, 4, 4)
    assert patch.shape == (2, 4, 4)
    np.testing.assert_array_equal(patch[:, :2, :3], volume[:, 3:5, 4:7])
    assert not patch[:, 2:, :].any() and not patch[:, :, 3:].any()


# --- sliding-window driver with mock models --------------------------------------------------


def textured_volume(shape: tuple[int, int, int], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(1, 255, size=shape).astype(np.uint8)


def test_sliding_window_with_constant_mock_model() -> None:
    window = textured_volume((17, 70, 90))
    seen: list[tuple[int, ...]] = []

    def predict(batch: np.ndarray) -> np.ndarray:
        seen.append(batch.shape)
        assert batch.dtype == np.float32 and batch.flags["C_CONTIGUOUS"]
        return np.full((batch.shape[0], 32, 32), 0.3, dtype=np.float32)

    maps, stats = fi.sliding_window_predict(
        window, predict, patch_size=32, stride=16, batch_size=5, workers=2
    )
    assert set(maps) == {"forward", "reverse"}
    for value in maps.values():
        assert value.shape == (70, 90) and value.dtype == np.float32
        np.testing.assert_allclose(value, 0.3, atol=1e-6)
    assert stats == {"tiles": 4 * 5, "tiles_evaluated": 4 * 5, "tiles_skipped_empty": 0}
    assert all(shape[1:] == (1, 17, 32, 32) for shape in seen)
    assert sum(shape[0] for shape in seen) == 2 * stats["tiles"]  # forward + reverse


def test_reverse_control_feeds_the_depth_flipped_patch() -> None:
    window = textured_volume((17, 64, 64), seed=4)
    window[:9] //= 4  # make depth order matter: dim early layers, bright late layers

    def depth_sensitive(batch: np.ndarray) -> np.ndarray:
        first, last = batch[:, 0, 0].mean(axis=(1, 2)), batch[:, 0, -1].mean(axis=(1, 2))
        score = 1.0 / (1.0 + np.exp(-(last - first)))
        return np.broadcast_to(score[:, None, None], (batch.shape[0], 32, 32)).astype(np.float32)

    maps, _ = fi.sliding_window_predict(window, depth_sensitive, patch_size=32, stride=16)
    assert maps["forward"].mean() > 0.6 and maps["reverse"].mean() < 0.4
    np.testing.assert_allclose(maps["forward"] + maps["reverse"], 1.0, atol=1e-5)

    only_forward, _ = fi.sliding_window_predict(
        window, depth_sensitive, patch_size=32, stride=16, reverse=False
    )
    assert set(only_forward) == {"forward"}
    np.testing.assert_array_equal(only_forward["forward"], maps["forward"])


def test_all_zero_tiles_are_skipped_and_left_at_zero() -> None:
    window = np.zeros((17, 64, 96), dtype=np.uint8)
    window[:, :, :32] = textured_volume((17, 64, 32), seed=5)
    calls = []

    def predict(batch: np.ndarray) -> np.ndarray:
        calls.append(batch.shape[0])
        return np.full((batch.shape[0], 32, 32), 0.9, dtype=np.float32)

    maps, stats = fi.sliding_window_predict(
        window, predict, patch_size=32, stride=32, batch_size=4, reverse=False
    )
    assert stats == {"tiles": 6, "tiles_evaluated": 2, "tiles_skipped_empty": 4}
    assert sum(calls) == 2
    np.testing.assert_allclose(maps["forward"][:, :32], 0.9, atol=1e-6)
    np.testing.assert_array_equal(maps["forward"][:, 32:], 0.0)


def test_driver_rejects_wrong_output_shape() -> None:
    with pytest.raises(ValueError, match="predict returned shape"):
        fi.sliding_window_predict(
            textured_volume((17, 32, 32)),
            lambda batch: np.zeros((batch.shape[0], 16, 16), dtype=np.float32),
            patch_size=32,
            stride=16,
        )


@pytest.mark.parametrize("bad_batch", [0, -1, -8])
def test_driver_rejects_nonpositive_batch_size(bad_batch: int) -> None:
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        fi.sliding_window_predict(
            textured_volume((17, 48, 48)),
            lambda batch: np.full((batch.shape[0], 32, 32), 0.5, dtype=np.float32),
            patch_size=32,
            stride=16,
            batch_size=bad_batch,
        )


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_driver_and_accumulator_reject_nonfinite_predictions(bad_val: float) -> None:
    def bad_predict(batch: np.ndarray) -> np.ndarray:
        out = np.full((batch.shape[0], 32, 32), 0.5, dtype=np.float32)
        out[0, 3, 4] = bad_val
        return out

    with pytest.raises(ValueError, match="non-finite"):
        fi.sliding_window_predict(
            textured_volume((17, 32, 32)), bad_predict, patch_size=32, stride=16, reverse=False
        )
    acc = fi.BlendAccumulator((32, 32), fi.hann_importance_map(32))
    bad_tile = np.full((32, 32), 0.5, dtype=np.float32)
    bad_tile[0, 0] = bad_val
    with pytest.raises(ValueError, match="non-finite"):
        acc.add(0, 0, bad_tile)
    with pytest.raises(ValueError, match="non-finite"):
        fi.to_uint8(bad_tile)


def test_parent_grid_roi_matches_cropping_full_segment_exactly() -> None:
    """Running with parent_hw + roi_bounds + minimal fetched slab equals full prediction cropped."""
    window = textured_volume((17, 90, 110), seed=11)
    patch, stride = 32, 16

    def position_and_context_sensitive(batch: np.ndarray) -> np.ndarray:
        # Depends on both local voxel values and whole-patch stats so tile-grid misalignment shows.
        mean_z = batch[:, 0].mean(axis=1)
        return (1.0 / (1.0 + np.exp(-mean_z))).astype(np.float32)

    full_maps, _ = fi.sliding_window_predict(
        window, position_and_context_sensitive, patch_size=patch, stride=stride, batch_size=4
    )
    # Test both an interior ROI and one touching the bottom/right edge.
    for roi in ((19, 67, 23, 89), (50, 90, 70, 110), (0, 25, 0, 40)):
        fy0, fy1, fx0, fx1 = fi.roi_fetch_bounds((90, 110), patch, stride, roi)
        slab = window[:, fy0:fy1, fx0:fx1]
        roi_maps, roi_stats = fi.sliding_window_predict(
            slab,
            position_and_context_sensitive,
            patch_size=patch,
            stride=stride,
            batch_size=4,
            parent_hw=(90, 110),
            roi_bounds=roi,
            fetch_origin=(fy0, fx0),
        )
        assert roi_stats["tiles_evaluated"] + roi_stats["tiles_skipped_empty"] == roi_stats["tiles"]
        r0, r1, c0, c1 = roi
        for direction in ("forward", "reverse"):
            np.testing.assert_allclose(
                roi_maps[direction], full_maps[direction][r0:r1, c0:c1], atol=1e-6
            )


# --- test-time augmentation ------------------------------------------------------------------


def test_tta_variants_are_distinct_and_invertible() -> None:
    x = np.arange(2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4)
    variants = [fi.tta_apply(x, index) for index in range(8)]
    for index, variant in enumerate(variants):
        np.testing.assert_array_equal(fi.tta_invert(variant, index), x)
    assert len({variant.tobytes() for variant in variants}) == 8  # the full dihedral group D4
    np.testing.assert_array_equal(variants[0], x)
    np.testing.assert_array_equal(variants[1], x[..., ::-1])  # --tta 2 adds the X mirror


def test_tta_average_realigns_predictions() -> None:
    x = np.random.default_rng(6).random((2, 1, 17, 8, 8)).astype(np.float32)

    def equivariant(batch: np.ndarray) -> np.ndarray:  # "prediction" = first depth layer
        return batch[:, :, 0]

    for tta in fi.TTA_CHOICES:
        np.testing.assert_allclose(fi.tta_average(equivariant, x, tta), x[:, :, 0], atol=1e-6)

    def corner_detector(batch: np.ndarray) -> np.ndarray:  # not equivariant: marks one corner
        out = np.zeros(batch[:, :, 0].shape, dtype=np.float32)
        out[..., 0, 0] = 1.0
        return out

    averaged = fi.tta_average(corner_detector, x, 8)
    corners = averaged[0, 0][[0, 0, -1, -1], [0, -1, 0, -1]]
    np.testing.assert_allclose(corners, 0.25)  # each corner hit by 2 of the 8 variants
    assert averaged.sum() == pytest.approx(2 * 1.0)
    with pytest.raises(ValueError, match="tta must be one of"):
        fi.tta_average(equivariant, x, 4)


# --- label resampling ------------------------------------------------------------------------


def test_nearest_label_resampling_onto_native_grid() -> None:
    index = fi.nearest_indices(4220, 4115)
    assert index[0] == 0 and index[-1] == 4114 and index.max() <= 4114
    assert (np.diff(index) >= 0).all() and len(index) == 4220
    np.testing.assert_array_equal(fi.nearest_indices(6, 3), [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(fi.nearest_indices(3, 3), [0, 1, 2])

    label = np.array([[1, 0], [0, 2]], dtype=np.uint8)
    np.testing.assert_array_equal(
        fi.resample_nearest(label, (4, 4)),
        np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 2, 2], [0, 0, 2, 2]], dtype=np.uint8),
    )
    # Class fractions survive a ~2.6 % rescale like the real 2.403 um level-2 -> 9.366 um one.
    rng = np.random.default_rng(7)
    big = rng.random((411, 464)) < 0.2
    assert fi.resample_nearest(big, (422, 476)).mean() == pytest.approx(big.mean(), abs=0.01)


def test_pick_label_level_chooses_the_matching_pyramid_level() -> None:
    levels = {
        "0": (16460, 18560), "1": (8230, 9280), "2": (4115, 4640), "3": (2058, 2320),
    }  # real PHerc0841 w00 label pyramid
    level, scale_y, scale_x = fi.pick_label_level(levels, (4220, 4760))
    assert level == "2"
    assert scale_y == pytest.approx(1.0255, abs=1e-4) and scale_x == pytest.approx(1.0259, abs=1e-4)
    with pytest.raises(ValueError, match="isotropically"):
        fi.pick_label_level({"0": (4115, 4640)}, (4220, 5200))
    with pytest.raises(ValueError, match="no levels"):
        fi.pick_label_level({}, (10, 10))
