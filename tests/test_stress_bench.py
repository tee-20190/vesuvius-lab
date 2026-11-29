"""The P1-01 stress bench: its geometry, its controls, its gates, and one run end to end on stand-ins.

The synthetic sheet has known answers. Its writing is ten plus-shaped strokes that brighten the
later layers. Two stand-in detectors read it: one answers pixel by pixel from the depth profile
(it cannot see a shape, so a turn costs it nothing, reversal kills it, and it keeps firing on
scrambled papyrus), and one matches upright plus shapes (a turn costs it more than any resampling
control does, and scrambled papyrus leaves it silent). The bench has to tell them apart.
"""

from __future__ import annotations

import copy
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage
from test_stage1_runner import _load, stand_in_torch

from vesuvius_lab import benchmark
from vesuvius_lab import diverse_models as dm
from vesuvius_lab import flat_inference as fi
from vesuvius_lab import stress_bench as sb

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY = REPO_ROOT / "configs" / "studies" / "p1_stress_audit" / "study.json"
REGISTRY = REPO_ROOT / "configs" / "models" / "diverse_ensemble_v1.json"
SHAPE = (28, 320, 520)
ARM = 20  # half-length of a plus's arms; they are 5 px wide


def arms(*entries: dict) -> list[sb.Perturbation]:
    return sb.parse_perturbations([{"id": "identity", "kind": "identity"}, *entries])


def plus_shape() -> np.ndarray:
    shape = np.zeros((2 * ARM + 1, 2 * ARM + 1), dtype=bool)
    shape[ARM - 2 : ARM + 3, :] = True
    shape[:, ARM - 2 : ARM + 3] = True
    return shape


def sheet() -> dict[str, np.ndarray]:
    """A 28-layer sheet with fibre texture, a blank corner, and ten pluses written on its later layers."""
    depth, height, width = SHAPE
    rng = np.random.default_rng(5)
    fibre = ndimage.gaussian_filter(rng.normal(size=(height, width)), (1.0, 6.0)) + ndimage.gaussian_filter(
        rng.normal(size=(height, width)), (6.0, 1.0)
    )
    ink = np.zeros((height, width), dtype=bool)
    for row in (125, 195):
        for col in (115, 180, 245, 310, 375):
            ink[row - ARM : row + ARM + 1, col - ARM : col + ARM + 1] |= plus_shape()
    valid = np.ones((height, width), dtype=bool)
    valid[:30, :40] = False
    supervised = np.zeros((height, width), dtype=bool)
    supervised[90:230, 80:440] = True
    layers = np.arange(depth)[:, None, None]
    stack = 110.0 + 14.0 * fibre / fibre.std() + 0.5 * (layers - 14) + rng.normal(0.0, 4.0, size=SHAPE) + 45.0 * (layers >= 14) * ink
    stack = np.clip(np.rint(stack), 1, 255).astype(np.uint8)
    stack[:, ~valid] = 0
    return {"stack": stack, "valid": valid, "ink": ink, "supervised": supervised}


def pointwise_batch(batch: np.ndarray) -> np.ndarray:
    """Later layers minus earlier ones, pixel by pixel: no shape, no direction."""
    x = batch[:, 0]
    contrast = x[:, 8:].mean(axis=1) - x[:, :8].mean(axis=1)
    return np.round(1.0 / (1.0 + np.exp(-4.0 * (contrast - 1.5))), 3).astype(np.float32)


def plus_matcher(model, stack, *, valid_mask, eval_mask=None, reverse=False, **_) -> tuple[np.ndarray, np.ndarray]:
    """Fires on whole upright pluses and on nothing else. Stands in for ``diverse_models.predict_v8in``."""
    sub = dm.select_central_layers(stack, int(model.in_depth), reverse=reverse).astype(np.float32)
    half = sub.shape[0] // 2
    contrast = np.clip((sub[half:].mean(axis=0) - sub[:half].mean(axis=0) - 6.0) / 45.0, 0.0, 1.0)
    shape = plus_shape()
    ring = ndimage.binary_dilation(shape, iterations=3) & ~ndimage.binary_dilation(shape, iterations=1)
    score = ndimage.correlate(contrast, shape.astype(np.float32) / shape.sum(), mode="constant") - ndimage.correlate(
        contrast, ring.astype(np.float32) / ring.sum(), mode="constant"
    )
    found = ndimage.binary_dilation(score > 0.7, structure=shape)
    probability = np.round(ndimage.gaussian_filter(np.where(found, 0.98, 0.02), 0.7), 3).astype(np.float32)
    return np.where(valid_mask, probability, 0.0).astype(np.float32), np.asarray(valid_mask, dtype=bool).copy()


def stand_ins() -> list[sb.Detector]:
    matcher = SimpleNamespace(tile_size=40, in_depth=24)

    def read(stack, valid, *, reverse=False, eval_hw=None, tta=1):
        return plus_matcher(matcher, stack, valid_mask=valid, eval_mask=eval_hw, reverse=reverse)

    return [
        sb.unet_detector("pointwise", lambda tta: pointwise_batch, patch_size=32, stride=32, batch_size=64, context_px=32, workers=1),
        sb.Detector("plus_matcher", "v8in", 40, read, lambda depth: sb.central_layer_span(depth, 24)),
        sb.reference_texture_detector(context_px=32),
    ]


SETTINGS = sb.Settings(
    min_ink_px=800, min_blank_px=800, min_strokes=5, stroke_min_px=150, min_unlabelled_px=5000,
    window_px=(160,), max_windows=6, min_core_px=16, min_windows=6, bootstrap_replicates=200,
)
CROP_ARMS = arms(
    {"id": "sham_quarter", "kind": "sham_shift", "shift_px": [0.25, 0.25]},
    {"id": "sham_half", "kind": "sham_shift", "shift_px": [0.5, 0.5]},
    {"id": "roundtrip_7", "kind": "roundtrip_rotate", "degrees": 7.0},
    {"id": "turn_p7", "kind": "rotate", "degrees": 7.0},
    {"id": "turn_m7", "kind": "rotate", "degrees": -7.0},
    {"id": "shear_p3", "kind": "shear", "degrees": 3.0},
    {"id": "z_p2", "kind": "z_shift", "layers": 2},
    {"id": "z_p4", "kind": "z_shift", "layers": 4},
    {"id": "reverse", "kind": "reverse_depth"},
)
WINDOW_ARMS = arms(
    {"id": "sham", "kind": "phase_scramble_sham"},
    {"id": "increment", "kind": "phase_scramble_increment", "seed": 3, "seeds": 2},
    {"id": "histogram", "kind": "histogram_only", "seed": 3, "seeds": 2},
    {"id": "iaaft", "kind": "phase_scramble_iaaft", "seed": 3, "seeds": 2, "iterations": 4},
)


@pytest.fixture(scope="module")
def scene() -> dict[str, np.ndarray]:
    return sheet()


@pytest.fixture(scope="module")
def crop_reads(scene) -> dict[str, dict]:
    return sb.run_crop(
        scene["stack"], scene["valid"], stand_ins(), CROP_ARMS, SETTINGS, region=scene["supervised"],
        ink=scene["ink"] & scene["supervised"], block_px=64,
    )


@pytest.fixture(scope="module")
def evaluated(crop_reads) -> dict[str, dict]:
    return {name: sb.evaluate_model([read], CROP_ARMS, SETTINGS, salt=index) for index, (name, read) in enumerate(crop_reads.items())}


@pytest.fixture(scope="module")
def window_run(scene) -> dict:
    corners = sb.select_windows(scene["valid"], 160, 6)
    windows = [scene["stack"][:, r : r + 160, c : c + 160].copy() for r, c in corners]
    return sb.run_windows(windows, stand_ins(), WINDOW_ARMS, SETTINGS)


# ---------------------------------------------------------------- arms and geometry


def test_the_committed_study_loads_and_carries_the_draft_arm_ids_and_hypotheses() -> None:
    study = sb.load_study(STUDY)
    assert study["status"].startswith("EXPLORATORY")
    ids = {entry["id"] for entry in study["perturbations"]}
    draft = {
        "baseline_0deg_tta1", "baseline_0deg_tta8", "shift_0p5px_cubic_0deg_mtf_control",
        "rot_roundtrip_plus3p5_minus3p5_cubic_mtf_control", "rot_stack_minus7p0_cubic", "rot_stack_minus3p5_cubic",
        "rot_stack_plus3p5_cubic", "rot_stack_plus7p0_cubic", "shear_minus3p0_cubic", "shear_plus3p0_cubic",
        "z_shift_minus4", "z_shift_minus2", "z_shift_plus2", "z_shift_plus4", "reverse_depth",
        "phase_scramble_2d_stationary_interior_common_phase_increment",
        "phase_scramble_2d_stationary_interior_multivariate_iaaft", "real_reconstructed_ct_air_noise_separate_reporting",
    }
    assert draft <= ids
    assert {e.get("draft_arm") for e in study["perturbations"]} >= {"rot_source_volume_coords_minus3p5_and_plus3p5_on_w040"}
    assert set(sb.HYPOTHESES) <= set(study["preregistered_hypotheses"])
    text = STUDY.read_text(encoding="utf-8")
    assert "TO BE FILLED" not in text and "PHerc0841" in study["refused_scrolls"] and "PHerc1447" in study["refused_scrolls"]


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([{"id": "a", "kind": "wobble"}], "unknown arm kind"),
        ([{"id": "a", "kind": "rotate", "degrees": 3.5}], "beside a 0-degree sham"),
        ([{"id": "a", "kind": "sham_shift", "shift_px": [0.0, 0.0]}], "resamples nothing"),
        ([{"id": "a", "kind": "phase_scramble_iaaft", "seed": 1, "seeds": 1, "iterations": 10}], "zero-phase sham"),
        ([{"id": "a", "kind": "histogram_only", "seed": 1, "seeds": 1}], "no phase_scramble_increment"),
        ([{"id": "a", "kind": "z_shift", "layers": 0}], "non-zero integer"),
        ([{"id": "a", "kind": "tta", "tta": 3}], "tta must be"),
        ([{"id": "identity", "kind": "reverse_depth"}], "unique"),
    ],
)
def test_a_malformed_arm_list_is_refused(entries, message) -> None:
    with pytest.raises(sb.StressError, match=message):
        arms(*entries)


def test_sign_conventions_of_a_turn_and_a_shear() -> None:
    image = np.zeros((101, 121), dtype=np.float32)
    image[50, 100] = 1.0  # right of the centre (50, 60)
    turned = sb.pull(image, sb.Perturbation("r", "rotate", 7.0).warp.inverse(), order=1)
    row, col = np.unravel_index(np.argmax(turned), turned.shape)
    assert row < 50 and abs(col - 100) <= 1  # counter-clockwise on screen: it moves up
    image[:] = 0.0
    image[90, 60] = 1.0  # below the centre
    sheared = sb.pull(image, sb.Perturbation("s", "shear", 3.0).warp.inverse(), order=1)
    row, col = np.unravel_index(np.argmax(sheared), sheared.shape)
    assert row == 90 and col > 60  # it moves right


def test_the_matched_sham_keeps_what_a_turn_keeps_and_an_unshifted_resample_is_exact() -> None:
    study = sb.load_study(STUDY)
    table = sb.resampling_calibration(sb.parse_perturbations(study["perturbations"]), sb.Settings.from_study(study))
    kept = {name: row["0.4"]["0"] for name, row in table["amplitude_kept"].items()}
    quarter = kept["shift_0p25px_cubic_0deg_matched_mtf_control"]
    assert quarter == pytest.approx(0.8376, abs=5e-4) and kept["shift_0p5px_cubic_0deg_mtf_control"] == pytest.approx(0.661, abs=5e-4)
    for name, expected in (("rot_stack_plus3p5_cubic", 0.8236), ("rot_stack_minus3p5_cubic", 0.8236), ("rot_stack_plus7p0_cubic", 0.8268)):
        assert kept[name] == pytest.approx(expected, abs=5e-4) and abs(kept[name] - quarter) < 0.02
    gaps = table["largest_gap_between_a_sham_and_any_turn_or_shear"]
    # Codex's directional numbers, from this module's own warp.
    assert gaps["shift_0p25px_cubic_0deg_matched_mtf_control"]["against_the_turns"] == {"through_0.40": pytest.approx(0.0141, abs=5e-4), "through_the_highest": pytest.approx(0.1214, abs=5e-4)}
    assert gaps["shift_0p5px_cubic_0deg_mtf_control"]["against_the_turns"] == {"through_0.40": pytest.approx(0.1657, abs=5e-4), "through_the_highest": pytest.approx(0.4238, abs=5e-4)}
    # A shear resamples along the columns only: its matched sham moves along the columns only.
    assert gaps["shift_0p25px_cubic_0deg_matched_mtf_control"]["against_the_shears"]["through_0.40"] > 0.15
    assert gaps["shift_0p25px_cols_cubic_0deg_matched_shear_control"]["against_the_shears"]["through_0.40"] < 0.01
    wave = np.cos(2 * np.pi * 0.4 * np.indices((64, 64))[1]).astype(np.float32)
    assert np.array_equal(sb.pull(wave, sb.Affine(np.eye(2), np.zeros(2)), order=3), wave)


def test_interior_keeps_only_pixels_whose_whole_square_is_valid() -> None:
    valid = np.ones((40, 50), dtype=bool)
    valid[20, 25] = False
    inside = sb.interior(valid, 5)
    assert not inside[15:26, 20:31].any() and inside[14, 25] and inside[20, 31]
    assert not inside[:5].any() and not inside[:, -5:].any() and inside[5, 5]  # the canvas edge counts as invalid
    grown = sb.grow(~valid, 5)
    assert grown[15:26, 20:31].all() and grown.sum() == 121


def test_a_warped_stack_is_blank_where_its_source_was_not_wholly_valid_and_comes_back_on_the_native_grid(scene) -> None:
    turn = sb.Perturbation("t", "rotate", 7.0)
    warped, warped_valid = sb.warp_stack(scene["stack"], scene["valid"], turn.warp, SETTINGS)
    assert warped.dtype == np.uint8 and not warped[:, ~warped_valid].any() and not warped_valid[0, 0] and warped_valid[160, 180]
    back, back_valid = sb.roundtrip_stack(scene["stack"], scene["valid"], turn.warp, SETTINGS)
    assert back_valid.sum() < warped_valid.sum() < scene["valid"].sum()
    inner = sb.interior(back_valid, 4)
    assert np.corrcoef(back[14][inner], scene["stack"][14][inner])[0, 1] > 0.97
    assert np.array_equal(sb.frame_valid(scene["valid"], sb.Perturbation("r", "roundtrip_rotate", 7.0), SETTINGS), back_valid)


# ---------------------------------------------------------------- depth


@pytest.mark.parametrize("depth", range(24, 34))
def test_declared_layer_spans_are_the_layers_the_selection_functions_read(depth: int) -> None:
    coded = (np.arange(depth, dtype=np.uint8) * 7)[:, None, None] * np.ones((1, 4, 4), dtype=np.uint8)
    assert sb.unet_layer_span(depth, 17) == tuple(int(v) for v in fi.select_layer_indices(depth, 17)[[0, -1]])
    read = set()
    for reverse in (False, True):
        read |= {int(v) // 7 for v in dm.select_central_layers(coded, 24, reverse=reverse)[:, 0, 0]}
    assert sb.central_layer_span(depth, 24) == (min(read), max(read))
    whole = np.ones((4, 4), dtype=bool)
    for source, target, tolerance in ((9.366, 9.6, 0.02), (8.64, 9.6, 0.02), (9.6, 9.6, 1.0)):
        seen = []
        for layer in range(depth):
            probe = np.zeros((depth, 4, 4), dtype=np.uint8)
            probe[layer] = 255
            slab, _, _ = dm.sample_hecate_slab_masked(probe, whole, src_spacing_um=source, dst_spacing_um=target, depth=16, tolerance=tolerance)
            if slab.any():
                seen.append(layer)
        assert sb.slab_layer_span(depth, 16, src_spacing_um=source, dst_spacing_um=target, tolerance=tolerance) == (seen[0], seen[-1])


def test_a_depth_shift_moves_the_window_as_an_offset_does_and_is_refused_when_it_leaves_the_stack() -> None:
    coded = np.arange(28, dtype=np.uint8)[:, None, None] * np.ones((1, 2, 2), dtype=np.uint8)
    for layers in (-4, -2, 2, 4):
        moved = dm.select_central_layers(sb.shift_depth(coded, layers), 17)[:, 0, 0]
        assert list(moved) == list(fi.select_layer_indices(28, 17, offset=layers))
    assert sb.shift_feasible(sb.unet_layer_span(28, 17), 4, 28) and not sb.shift_feasible(sb.unet_layer_span(28, 17), 6, 28)
    study = sb.load_study(STUDY)
    table = sb.z_eligibility(study, ["argus_v3_ik_clean", "ink_8um_v8in", "hecate_9_6um"], sb.parse_perturbations(study["perturbations"]), 28, 9.362)
    assert all(table["argus_v3_ik_clean"]["z_arms"].values()) and all(table["hecate_9_6um"]["z_arms"].values())
    # v8-in reads 24 of 28 layers: it can move two and no further.
    assert table["ink_8um_v8in"]["layers_read"] == [2, 25]
    assert table["ink_8um_v8in"]["z_arms"] == {
        "z_shift_minus4": False, "z_shift_minus3": False, "z_shift_minus2": True, "z_shift_plus2": True, "z_shift_plus3": False, "z_shift_plus4": False,
    }


# ---------------------------------------------------------------- surrogates


def test_a_common_phase_increment_keeps_every_identity_it_claims_on_the_float_field() -> None:
    field = np.random.default_rng(0).normal(100.0, 20.0, size=(5, 96, 120))
    scrambled = sb.scramble_field(field, sb.phase_mask((96, 120), 7))
    before, after = np.fft.rfft2(field), np.fft.rfft2(scrambled)
    assert np.abs(field.mean(axis=(1, 2)) - scrambled.mean(axis=(1, 2))).max() < 1e-10
    assert np.abs(np.abs(before) - np.abs(after)).max() / np.abs(before).max() < 1e-12
    cross = before[0] * np.conj(before[-1])
    assert np.abs(cross - after[0] * np.conj(after[-1])).max() / np.abs(cross).max() < 1e-12
    assert abs(np.corrcoef(field[0].ravel(), scrambled[0].ravel())[0, 1]) < 0.05


def test_each_surrogate_does_what_it_says_to_one_window(scene) -> None:
    window = scene["stack"][:, 60:220, 60:220].copy()
    sham, report = sb.surrogate_window(window, "phase_scramble_sham")
    assert np.array_equal(sham, window) and report["voxels_that_differ_from_the_window"] == 0
    plain, report = sb.surrogate_window(window, "phase_scramble_increment", seed=3)
    assert report["relative_amplitude_error_median"] < 0.05 and abs(np.corrcoef(plain[14].ravel(), window[14].ravel())[0, 1]) < 0.1
    assert not np.array_equal(np.sort(plain[20], axis=None), np.sort(window[20], axis=None))  # its values are not the window's
    iaaft, report = sb.surrogate_window(window, "phase_scramble_iaaft", seed=3, iterations=10)
    assert all(np.array_equal(np.sort(iaaft[z], axis=None), np.sort(window[z], axis=None)) for z in range(window.shape[0]))
    assert report["relative_amplitude_error_median"] < 0.10 and abs(np.corrcoef(iaaft[14].ravel(), window[14].ravel())[0, 1]) < 0.1
    real, made = sb.window_statistics(window), sb.window_statistics(iaaft)
    assert all(real[name] == made[name] for name in ("zero_share", "median", "mad", "p01", "p99"))
    assert abs(real["cross_depth_correlation"] - made["cross_depth_correlation"]) < 0.1
    moved_nothing, _ = sb.histogram_only(window, plain, seed=3)
    assert np.array_equal(np.sort(moved_nothing[20], axis=None), np.sort(plain[20], axis=None))
    lowest = ndimage.minimum(moved_nothing[20], window[20], index=np.unique(window[20]))
    highest = ndimage.maximum(moved_nothing[20], window[20], index=np.unique(window[20]))
    assert (highest[:-1] <= lowest[1:]).all()  # a darker pixel never ends up brighter than a brighter one
    assert np.corrcoef(moved_nothing[20].ravel(), window[20].ravel())[0, 1] > 0.95
    with pytest.raises(sb.StressError, match="all-zero column"):
        sb.run_windows([scene["stack"][:, :160, :160]], stand_ins(), WINDOW_ARMS, SETTINGS)


def test_windows_lie_wholly_on_the_sheet_and_do_not_overlap(scene) -> None:
    corners = sb.select_windows(scene["valid"], 160, 6)
    assert len(corners) == 6 and all(scene["valid"][r : r + 160, c : c + 160].all() for r, c in corners)
    assert all(abs(a[0] - b[0]) >= 160 or abs(a[1] - b[1]) >= 160 for i, a in enumerate(corners) for b in corners[:i])
    assert sb.select_windows(scene["valid"], 400, 6) == []


def averaged(statistics: dict, arm: str) -> list[dict]:
    return [{name: float(np.mean([row[name] for row in draws])) for name in sb.NUISANCE_STATISTICS} for draws in statistics[arm]]


def test_the_nuisance_check_shows_equivalence_or_fails(window_run) -> None:
    statistics, reports = window_run["statistics"], window_run["reports"]
    real, made = statistics["native"], averaged(statistics, "iaaft")
    assert len(real) == len(made) == 6
    check = sb.nuisance_check(real, made, reports["iaaft"], SETTINGS)
    # The IAAFT keeps every layer's values, so the six marginal statistics are equal window by window.
    for name in ("zero_share", "negative_share", "median", "mad", "p01", "p99"):
        row = check["statistics"][name]
        assert (row["auc_of_real_against_surrogate"], row["p05_p95_over_windows"], row["verdict"]) == (0.5, [0.5, 0.5], "equivalent")
    assert check["windows"] == 6 and check["auc_margin_about_one_half"] == 0.25 and check["relative_amplitude_error_median"] < 0.1
    # The plain increment changes the values: simple statistics tell it from tissue every time.
    plain = sb.nuisance_check(real, averaged(statistics, "increment"), reports["increment"], SETTINGS)
    assert not plain["passed"] and plain["why"]
    blurred = [{**report, "relative_amplitude_error_median": 0.3} for report in reports["iaaft"]]
    assert any("amplitude" in reason for reason in sb.nuisance_check(real, made, blurred, SETTINGS)["why"])


def test_perfect_separation_on_four_windows_is_never_a_pass() -> None:
    # Codex's case: tissue MAD 9 against 7 on four windows, every other statistic identical.
    same = dict.fromkeys(sb.NUISANCE_STATISTICS, 1.0)
    real, made = [{**same, "mad": 9.0}] * 4, [{**same, "mad": 7.0}] * 4
    reports = [{"relative_amplitude_error_median": 0.01}] * 4
    check = sb.nuisance_check(real, made, reports, SETTINGS)
    assert not check["passed"] and check["statistics"]["mad"]["auc_of_real_against_surrogate"] == 1.0
    assert check["statistics"]["mad"]["verdict"] == "detectable" and check["statistics"]["median"]["verdict"] == "equivalent"
    assert check["why"][0].startswith("too few windows to say: 4")
    assert any(reason.startswith("detectable by mad: AUC 1.000") for reason in check["why"])
    # The H2 review's fixture: every statistic separates perfectly. A tolerance of 0.5413 let it through.
    real = [dict.fromkeys(sb.NUISANCE_STATISTICS, value) for value in (5.0, 6.0, 7.0, 8.0)]
    made = [dict.fromkeys(sb.NUISANCE_STATISTICS, value) for value in (1.0, 2.0, 3.0, 4.0)]
    check = sb.nuisance_check(real, made, reports, SETTINGS)
    assert not check["passed"] and all(row["verdict"] == "detectable" for row in check["statistics"].values())
    # Enough windows do not rescue it, and a difference that is merely not found is not a pass either.
    many = sb.nuisance_check([{**same, "mad": 9.0}] * 12, [{**same, "mad": 7.0}] * 12, reports * 3, SETTINGS)
    assert many["why"] == ["detectable by mad: AUC 1.000 of real against surrogate, allowed 0.5 +/- 0.25"]
    rng = np.random.default_rng(2)
    noisy_real = [{**same, "block_std": float(v)} for v in rng.normal(size=8)]
    noisy_made = [{**same, "block_std": float(v)} for v in rng.normal(size=8)]
    unsure = sb.nuisance_check(noisy_real, noisy_made, reports * 2, SETTINGS)
    assert not unsure["passed"] and unsure["statistics"]["block_std"]["verdict"] in ("not_shown_equivalent", "detectable")
    for bad in ({"nuisance_auc_margin": 0.5}, {"min_windows": 4}):
        with pytest.raises(sb.StressError):
            sb.Settings.from_study({"geometry_check": {"max_abs_delta_auc": 0.001}, "scramble_arm": bad})


def passing(window_run: dict, arm: str) -> dict:
    """The same run with the surrogate's statistics set equal to the real windows': the reading logic alone."""
    run = copy.deepcopy(window_run)
    for own, draws in zip(run["statistics"]["native"], run["statistics"][arm], strict=True):
        for row in draws:
            row.update({name: own[name] for name in sb.NUISANCE_STATISTICS})
    return run


def test_the_scramble_arm_is_read_only_beside_its_controls(window_run) -> None:
    measured = sb.scramble_arm_verdict(window_run, WINDOW_ARMS, "reference_texture", SETTINGS)
    rows = {name: own["rows"] for name, own in measured["detectors"].items()}
    assert all(own["sham_gives_back_the_native_read"] and own["windows"] == 6 for own in measured["detectors"].values())
    assert all(row["sham"]["max_abs_change_from_native"] == 0.0 for row in rows.values())
    # The shape-blind reference keeps firing on both surrogates, so both could show a texture-driven detector.
    for arm in ("increment", "iaaft"):
        assert measured["arms"][arm]["reference_positive_rate_ratio"] >= 0.5 == measured["arms"][arm]["reference_ratio_floor"]
    assert not measured["arms"]["increment"]["valid"]  # its values give it away
    assert len(rows["pointwise"]["iaaft"]["per_window"]) == len(rows["pointwise"]["iaaft"]["per_window_minus_native"]) == 6
    # A surrogate spreads the sheet's few strong strokes out: the shape-blind reference fires more, a pixel-by-pixel
    # threshold fires less, and the plus matcher not at all. Quiet is therefore not the same as shape-aware.
    assert measured["arms"]["iaaft"]["reference_positive_rate_ratio"] > 2.0
    assert 0.2 < rows["pointwise"]["iaaft"]["positive_rate_ratio_to_native"] < 0.6
    assert measured["detectors"]["plus_matcher"]["native"]["positive_rate@0.50"] > 0.01 and rows["plus_matcher"]["iaaft"]["positive_rate@0.50"] == 0.0
    # Where the surrogate is shown equivalent, the rows may be read; it still confirms nothing.
    verdict = sb.scramble_arm_verdict(passing(window_run, "iaaft"), WINDOW_ARMS, "reference_texture", SETTINGS)
    rows = {name: own["rows"] for name, own in verdict["detectors"].items()}
    assert verdict["arms"]["iaaft"]["valid"] and verdict["decision"] == "INCONCLUSIVE" and "cannot confirm" in verdict["decision_note"]
    assert rows["reference_texture"]["iaaft"]["reading"] == "keeps_firing"
    assert rows["pointwise"]["iaaft"]["reading"] == "quiet_on_the_surrogate"  # with no notion of shape
    assert rows["plus_matcher"]["iaaft"]["reading"] == "quiet_on_the_surrogate"
    assert "shape" in verdict["reading"] and "qualifies nothing" in verdict["reading"]


def test_a_quiet_row_is_invalid_when_the_reference_goes_quiet_and_inconclusive_when_the_histogram_did_it(window_run) -> None:
    def silence(run: dict, detector: str, arm: str) -> None:
        own = run["detectors"][detector]["arms"]
        own[arm] = [[np.zeros_like(v) for v in draws] for draws in own[arm]]

    silenced = passing(window_run, "iaaft")
    silence(silenced, "reference_texture", "iaaft")
    verdict = sb.scramble_arm_verdict(silenced, WINDOW_ARMS, "reference_texture", SETTINGS)
    assert not verdict["arms"]["iaaft"]["valid"] and "cannot show a texture-driven detector" in verdict["arms"]["iaaft"]["why"][-1]
    assert verdict["detectors"]["plus_matcher"]["rows"]["iaaft"]["reading"] == "invalid" and verdict["decision"] == "HOLD"
    # A detector that the changed histogram alone silences cannot be said to need shape.
    vetoed = passing(window_run, "increment")
    silence(vetoed, "plus_matcher", "histogram")
    row = sb.scramble_arm_verdict(vetoed, WINDOW_ARMS, "reference_texture", SETTINGS)["detectors"]["plus_matcher"]["rows"]["increment"]
    assert row["valid"] and row["reading"] == "inconclusive_for_shape_sensitivity" and row["histogram_only_share_of_the_drop"] >= 0.5
    unsound = passing(window_run, "iaaft")
    own = unsound["detectors"]["pointwise"]["arms"]
    own["sham"] = [[v + 0.01 for v in draws] for draws in own["sham"]]
    rows = sb.scramble_arm_verdict(unsound, WINDOW_ARMS, "reference_texture", SETTINGS)["detectors"]["pointwise"]
    assert not rows["sham_gives_back_the_native_read"] and rows["rows"]["iaaft"]["reading"] == "invalid"


# ---------------------------------------------------------------- reads of a crop


def test_the_common_support_holds_only_pixels_with_whole_context_in_every_frame(scene, crop_reads) -> None:
    for name, context in (("pointwise", 32), ("plus_matcher", 40)):
        read = crop_reads[name]
        support = read["support"]
        assert support.any() and not (support & ~scene["supervised"]).any()
        assert not (support & ~sb.interior(scene["valid"], context)).any()
        for arm in CROP_ARMS:
            if arm.warp is not None:
                assert not (support & ~sb.interior_on_native(scene["valid"], arm, context, SETTINGS)).any()
        assert read["px"] == int(support.sum()) <= read["geometric_support_px"]
        assert all(vector.shape == (read["px"],) for vector in read["prediction"].values())
    assert crop_reads["plus_matcher"]["px"] <= crop_reads["pointwise"]["px"]  # a larger tile never leaves more to score
    # v8-in's stand-in reads 24 of 28 layers: it can move two layers and not four, and says so.
    assert "z_p2" in crop_reads["plus_matcher"]["prediction"] and "z_p4" not in crop_reads["plus_matcher"]["prediction"]
    assert crop_reads["plus_matcher"]["skipped"] == {"z_p4": "layers 6..29 leave the 28-layer stack"}
    assert crop_reads["pointwise"]["skipped"] == {} and crop_reads["pointwise"]["layer_span"] == [6, 22]


def test_the_bench_tells_a_shape_blind_detector_from_an_oriented_one(evaluated) -> None:
    blind, oriented = evaluated["pointwise"], evaluated["plus_matcher"]
    assert blind["status"] == oriented["status"] == sb.MEASURED
    cells = blind["cells"]
    assert cells["identity"]["auc"]["value"] > 0.99 and cells["identity"]["recall@0.50"] > 0.95
    # Pixel by pixel there is no grid to be sensitive to: a turn costs no more than its controls.
    for turn in ("turn_p7", "turn_m7"):
        assert cells[turn]["recall@0.50"] > 0.9 and cells[turn]["auc"]["value"] > 0.99
        assert cells[turn]["controls"] == ["sham_quarter", "sham_half", "roundtrip_7"]
        assert abs(cells[turn]["minus"]["sham_quarter"]["auc"]["value"]) < 0.01
        assert cells[turn]["stack_resamplings"] == 1 and cells[turn]["stack_spline_order"] == 3
    assert cells["roundtrip_7"]["stack_resamplings"] == 2 and cells["identity"]["stack_spline_order"] is None
    assert cells["reverse"]["recall@0.50"] < 0.05 and cells["reverse"]["auc"]["value"] < 0.5  # reversal kills it
    ratio = blind["forward_reverse"]["0.50"]
    assert ratio["reverse"]["value"] < 0.001 < ratio["forward"]["value"] and blind["forward_reverse"]["margin_px"] == 96
    assert blind["forward_reverse"]["components_of_500_px_at_0.60"]["reverse"]["count"] == 0
    # The plus matcher keeps its pluses under every resampling control and loses them under a turn.
    cells = oriented["cells"]
    for control in ("identity", "sham_quarter", "sham_half", "roundtrip_7", "shear_p3", "z_p2"):
        assert cells[control]["recall@0.50"] > 0.9, control
    for turn in ("turn_p7", "turn_m7"):
        assert cells[turn]["recall@0.50"] < 0.5
        for control in ("sham_quarter", "sham_half", "roundtrip_7"):
            assert cells[turn]["minus"][control]["auc"]["value"] < -0.2
            low, high = cells[turn]["minus"][control]["auc"]["p05_p95"]
            assert low <= cells[turn]["minus"][control]["auc"]["value"] <= high < 0
        assert cells[turn]["strokes"]["lost"] >= 5 and cells[turn]["strokes"]["counted"] == 10
    assert cells["identity"]["strokes"] == {"counted": 10, "recovered": 10, "partial": 0, "lost": 0}
    assert cells["identity"]["recall_at_identity_t80"] >= 0.8 and "bg_at_80_oracle" in cells["identity"]
    assert set(cells["identity"]["logit"]) == {"ink", "blank"} and cells["identity"]["logit"]["ink"]["p50"] > cells["identity"]["logit"]["blank"]["p50"]
    assert 0.3 < oriented["support"]["geometry_only_null_auc_of_distance_to_the_supervision_edge"] < 0.7
    assert oriented["support"]["strokes_of_min_px"] == 10 and oriented["support"]["bootstrap_blocks"] >= 6


def test_the_geometry_check_passes_the_real_readout_and_fails_a_wrong_inverse(scene, evaluated, monkeypatch) -> None:
    for name in ("pointwise", "plus_matcher"):
        check = evaluated[name]["geometry_check"]
        assert check["gated"] and check["passed"] and set(check["warps"]) == {"sham_quarter", "sham_half", "turn_p7", "turn_m7", "shear_p3"}
        assert all(row["abs_delta_auc"] < 0.001 for row in check["warps"].values())

    def wrong_way(probability, warp, order):  # unwarps with the map that warped: the content ends up turned twice
        there = sb.pull(probability, warp.inverse(), order=order)
        return np.clip(sb.pull(there, warp.inverse(), order=order), 0.0, 1.0)

    monkeypatch.setattr(sb, "roundtrip_prediction", wrong_way)
    reads = sb.run_crop(
        scene["stack"], scene["valid"], stand_ins()[:1], CROP_ARMS[:6], SETTINGS, region=scene["supervised"],
        ink=scene["ink"] & scene["supervised"], block_px=64,
    )
    failed = sb.evaluate_model([reads["pointwise"]], CROP_ARMS[:6], SETTINGS)
    assert failed["status"] == sb.GEOMETRY_CHECK_FAILED and failed["cells"] == {}
    assert failed["geometry_check"]["warps"]["turn_p7"]["abs_delta_auc"] > 0.05
    assert sb.target_verdict({"pointwise": failed, "reference_texture": {"status": sb.MEASURED}}, reference="reference_texture") == sb.GEOMETRY_CHECK_FAILED


def test_too_little_on_the_support_is_not_evaluable_and_the_reference_alone_measures_nothing(crop_reads, evaluated) -> None:
    strict = sb.Settings(min_ink_px=10**6, min_blank_px=800, min_strokes=5, stroke_min_px=150)
    short = sb.evaluate_model([crop_reads["pointwise"]], CROP_ARMS, strict)
    assert short["status"] == sb.NOT_EVALUABLE and "labelled ink px" in short["why"][0] and short["cells"] == {}
    assert sb.target_verdict({"a": short, "reference_texture": evaluated["reference_texture"]}, reference="reference_texture") == sb.NOT_EVALUABLE
    assert sb.target_verdict({"a": evaluated["pointwise"], "b": short}) == sb.MEASURED
    census = sb.census_crop(sheet()["valid"], sheet()["supervised"], CROP_ARMS, 40, SETTINGS, ink=sheet()["ink"], block_px=64)
    assert census["px"] == crop_reads["plus_matcher"]["geometric_support_px"] and census["prediction"] == {}
    assert sb.support_counts(sb.pool([census]), SETTINGS)["strokes_of_min_px"] == 10
    # Too few strokes on the support is not evaluable whatever the pixel counts (PHerc0814 at a 384-px tile).
    floors = sb.Settings(min_ink_px=800, min_blank_px=800, min_strokes=11, stroke_min_px=150)
    few = sb.evaluate_model([crop_reads["plus_matcher"]], CROP_ARMS, floors)
    assert few["status"] == sb.NOT_EVALUABLE and few["why"] == ["10 strokes of 150 px or more on the support, 11 needed"]


def test_recall_at_a_fixed_blank_rate_splits_ties_as_the_w040_study_does() -> None:
    rng = np.random.default_rng(1)
    ink, blank = rng.integers(0, 256, 5000) / 255.0, np.minimum(rng.integers(0, 256, 20000), rng.integers(0, 256, 20000)) / 255.0
    positive, negative = fi.to_uint8(ink), fi.to_uint8(blank)
    positives, negatives = np.bincount(positive, minlength=256), np.bincount(negative, minlength=256)
    above = np.cumsum(negatives[::-1])
    budget = 0.05 * len(negative)
    index = int(np.flatnonzero(above > budget)[0])
    value = 255 - index
    share = (budget - (above[index] - negatives[value])) / negatives[value]
    expected = float((positives[value + 1 :].sum() + share * positives[value]) / len(positive))
    assert sb.recall_at_blank_rate(ink, blank, 0.05) == pytest.approx(expected, abs=1e-12)
    assert sb.recall_at_blank_rate(np.ones(10), np.zeros(10), 0.05) == pytest.approx(1.0)


# ---------------------------------------------------------------- adapters and the plan


def test_adapters_hand_the_bench_s_arguments_to_the_models_own_predictors(monkeypatch) -> None:
    calls: dict[str, dict] = {}

    def record(name):
        def predict(model, stack, **kwargs):
            calls[name] = kwargs
            return np.full(stack.shape[1:], 0.5, dtype=np.float32), np.ones(stack.shape[1:], dtype=bool)

        return predict

    for name in ("predict_v8in", "predict_hecate", "predict_studio_softloss"):
        monkeypatch.setattr(dm, name, record(name))
    stack, valid = np.ones((28, 8, 8), dtype=np.uint8), np.ones((8, 8), dtype=bool)
    valid[0, 0] = False
    wanted = np.zeros((8, 8), dtype=bool)
    v8in = sb.v8in_detector("v", SimpleNamespace(tile_size=64, in_depth=24), stride=32, batch_size=4, context_px=64)
    hecate = sb.hecate_detector("h", SimpleNamespace(patch_size=(16, 64, 64), sampling_um=9.6), src_spacing_um=8.64, stride=32, batch_size=4, context_px=72)
    studio = sb.studio_detector("s", SimpleNamespace(tile_size=128, in_depth=16), stride=48, batch_size=2, context_px=128)
    for detector, name in ((v8in, "predict_v8in"), (hecate, "predict_hecate"), (studio, "predict_studio_softloss")):
        _, covered = detector.predict(stack, valid, reverse=True, eval_hw=wanted, tta=8)
        assert not covered[0, 0] and covered[1, 1]
        assert calls[name]["reverse"] is True and calls[name]["tta"] == 8 and calls[name]["eval_mask"] is wanted and calls[name]["valid_mask"] is valid
    assert calls["predict_hecate"]["src_spacing_um"] == 8.64 and hecate.layer_span(31) == (6, 24) and studio.layer_span(28) == (6, 21)
    with pytest.raises(sb.StressError, match="smaller than its tile, 72 px"):
        sb.hecate_detector("h", SimpleNamespace(patch_size=(16, 64, 64), sampling_um=9.6), src_spacing_um=8.64, stride=32, batch_size=4, context_px=64)
    with pytest.raises(sb.StressError, match="smaller than its 384-px tile"):
        sb.unet_detector("u", lambda tta: pointwise_batch, patch_size=384, stride=192, batch_size=1, context_px=128)
    asked = []
    unet = sb.unet_detector("u", lambda tta: asked.append(tta) or pointwise_batch, patch_size=32, stride=16, batch_size=8, context_px=32, workers=1)
    forward, _ = unet.predict(sheet()["stack"][:, :64, 60:124], np.ones((64, 64), dtype=bool), tta=8)
    assert asked == [8] and forward.shape == (64, 64)


def plan_of(study: dict, **kwargs) -> dict:
    return sb.build_plan(study, dm.load_diverse_registry(REGISTRY), **kwargs)


def test_the_plan_refuses_sealed_and_withdrawn_scrolls_for_every_model_and_never_says_unseen() -> None:
    study = sb.load_study(STUDY)
    plan = plan_of(study)
    assert set(plan["not_built"]) == {
        "rot_source_volume_coords_minus3p5_on_w040", "rot_source_volume_coords_plus3p5_on_w040", "real_reconstructed_ct_air_noise_separate_reporting",
    }
    by_target = {row["id"]: {entry["model"]: entry["seen_in_training"] for entry in row["models"]} for row in plan["targets"]}
    assert all(models["reference_texture"] == "untrained" for models in by_target.values())
    assert by_target["PHerc0009B-20250919125754"] == {
        "argus_v3_ik_clean": "seen", "reader_v3": "seen", "hecate_9_6um": "unknown", "ink_8um_v8in": "seen", "reference_texture": "untrained",
    }
    assert by_target["PHerc0211-20261028201525"]["argus_v3_ik_clean"] == "not_in_its_documented_training_list"
    # PHerc0343P is a fragment of PHerc0343: the U-Nets saw it, so that anchor is not read by them.
    assert set(by_target["PHerc0343-20261007213123"]) == {"hecate_9_6um", "ink_8um_v8in", "reference_texture"}
    assert {(row["target"], row["model"]) for row in plan["excluded"]} == {
        ("PHerc0343-20261007213123", "argus_v3_ik_clean"), ("PHerc0343-20261007213123", "reader_v3"),
    }
    printed = json.dumps(plan).lower()
    assert "zero-shot" not in printed and "zero_shot" not in printed and "unseen" not in printed
    for scroll, reason in (("PHerc0841", "taken out"), ("PHerc1447", "sealed")):
        for models in (None, ["reader_v3"], ["hecate_9_6um"]):
            bad = copy.deepcopy(study)
            bad["targets"][0].update(id=f"{scroll}-x", scroll=scroll, source={"stack_npy": "x.npy"})
            with pytest.raises(sb.StressError, match=reason):
                plan_of(bad, targets=[f"{scroll}-x"], models=models)
    hidden = copy.deepcopy(study)
    hidden["targets"][0]["source"]["surface_volume_uri"] = "s3://bucket/PHerc0841/segments/x.zarr"
    with pytest.raises(sb.StressError, match="taken out"):
        plan_of(hidden)
    rescan = copy.deepcopy(study)
    rescan["targets"][0]["source"]["surface_volume_uri"] += "/volume-20260319130212"
    with pytest.raises(sb.StressError, match="2.4 um rescan"):
        plan_of(rescan)
    mislabelled = copy.deepcopy(study)
    mislabelled["targets"][0]["scroll"] = "PHerc0814"
    with pytest.raises(sb.StressError, match="declared on PHerc0814"):
        plan_of(mislabelled)
    dropped = copy.deepcopy(study)
    del dropped["refused_scrolls"]["PHerc0841"]
    assert "PHerc0841" in plan_of(dropped)["refused_scrolls"]  # a study cannot take one off the list


def test_the_studio_network_needs_the_opt_in_and_reads_only_anchors_it_has_not_seen() -> None:
    study = sb.load_study(STUDY)
    studio = "studio_softloss_20261023"
    with pytest.raises(sb.StressError, match="optional verifier"):
        plan_of(study, models=[studio])
    allowed = copy.deepcopy(study)
    allowed["allow_optional_verifiers"] = True
    plan = plan_of(allowed, models=["hecate_9_6um", studio])
    reads = {row["id"] for row in plan["targets"] if any(entry["model"] == studio for entry in row["models"])}
    assert reads == {"PHerc0306B-20261028110559", "PHerc0343-20261007213123", "PHerc0846B-awarded-surface"}
    why = {row["target"]: row["why"] for row in plan["excluded"] if row["model"] == studio}
    assert "allowed only on" in why["PHerc0814-20260226000000"] and "has seen PHerc0211" in why["PHerc0211-20261028201525"]
    spec = dm.get_model_spec(dm.load_diverse_registry(REGISTRY), studio, allow_optional_verifiers=True)
    assert sb.trained_on(spec, "PHerc 841") and not sb.trained_on(spec, "PHerc0814")
    assert plan_of(study, perturbations=["rot_stack_plus7p0_cubic", "shift_0p25px_cubic_0deg_matched_mtf_control"], without_arms=[])["left_out"]
    with pytest.raises(sb.StressError, match="cannot be left out"):
        plan_of(study, without_arms=["baseline_0deg_tta1"])


# ---------------------------------------------------------------- measurements with intervals


def test_a_difference_of_two_reads_keeps_only_what_is_not_common_to_them() -> None:
    draws = np.linspace(-0.01, 0.01, 101)
    difference = sb.Measured(0.9, 0.9 + draws).minus(sb.Measured(0.8, 0.8 + draws))
    assert difference.value == pytest.approx(0.1) and difference.interval() == [0.1, 0.1]  # what is common cancels
    assert sb.Measured(0.5, 0.5 + draws).as_dict() == {"value": 0.5, "p05_p95": [0.491, 0.509]}
    assert sb.mean_of([sb.Measured(0.2), sb.Measured(None)]).value is None and sb.Measured(0.2).interval() is None
    ratio = sb.Measured(0.4, np.full(5, 0.4)).over(sb.Measured(0.2, np.array([0.2, 0.2, 0.0, 0.2, 0.2])))
    assert ratio.value == pytest.approx(2.0) and ratio.interval() == [2.0, 2.0]  # a draw with nothing under it is left out


# ---------------------------------------------------------------- the runner, end to end


@pytest.fixture(scope="module")
def runner():
    previous = sys.modules.get("colab_blackwell_baseline")
    sys.modules["colab_blackwell_baseline"] = _load("colab_blackwell_baseline")
    try:
        yield _load("colab_p1_stress_audit")
    finally:
        if previous is None:
            sys.modules.pop("colab_blackwell_baseline", None)
        else:
            sys.modules["colab_blackwell_baseline"] = previous


def stand_in_study(tmp_path: Path, *, keep_unbuilt: bool = False) -> Path:
    """The committed study with the synthetic sheet as its development target and its anchor, and small tiles."""
    scene = sheet()
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    np.save(data / "stack.npy", scene["stack"])
    np.save(data / "ink.npy", scene["ink"])
    np.save(data / "supervision.npy", scene["supervised"])
    study = copy.deepcopy(benchmark.load_json_strict(STUDY))
    inked = int((scene["ink"] & scene["supervised"]).sum())
    study["targets"] = [
        {
            "id": "PHerc0009B-synthetic", "scroll": "PHerc0009B", "role": "development", "pixel_size_um": 100.0,
            "source": {"stack_npy": "stack.npy", "ink_npy": "ink.npy", "supervision_npy": "supervision.npy"},
            "expected_mapped_counts": {
                "supervised": int(scene["supervised"].sum()), "ink_in_supervision": inked,
                "blank_in_supervision": int(scene["supervised"].sum()) - inked,
            },
        },
        {"id": "PHerc0211-synthetic", "scroll": "PHerc0211", "role": "label_free_anchor", "labelled": False, "pixel_size_um": 100.0,
         "source": {"stack_npy": "stack.npy"}},
    ]
    study["models"]["argus_v3_ik_clean"]["context_px"] = 32
    study["models"]["ink_8um_v8in"]["context_px"] = 40
    study["default_models"] = ["argus_v3_ik_clean", "ink_8um_v8in"]
    study["support"].update(min_ink_px=800, min_blank_px=800, min_strokes=5, stroke_min_px=150, min_unlabelled_px=5000)
    study["scramble_arm"].update(window_px=[160], max_windows=6, min_core_px=16, min_windows=6)
    study["bootstrap"]["bootstrap_replicates"] = 100
    study["crops"]["merge_px"] = 64
    kept = []
    for entry in study["perturbations"]:
        if entry["kind"] in sb.NOT_BUILT:
            if not keep_unbuilt:
                continue
            entry = {**entry, "only_targets": ["PHerc0009B-synthetic"]}
        if "seeds" in entry:
            entry = {**entry, "seeds": 2}
        if "iterations" in entry:
            entry = {**entry, "iterations": 4}
        kept.append(entry)
    study["perturbations"] = kept
    path = tmp_path / "study.json"
    path.write_text(json.dumps(study), encoding="utf-8")
    return path


def stand_in_run(runner, monkeypatch, tmp_path: Path, *extra: str, keep_unbuilt: bool = False) -> list[str]:
    saved: list[Path] = []
    monkeypatch.setattr(runner.baseline, "check_workstation_guard", lambda: None)
    monkeypatch.setattr(runner.storage, "load_storage_config", lambda: None)
    monkeypatch.setattr(runner.storage, "check_disk_guards", lambda config: {"ok": True})
    monkeypatch.setattr(runner.baseline, "check_target_free_space_before_mkdir", lambda targets, floor: {str(t): 999.0 for t in targets})
    monkeypatch.setitem(sys.modules, "torch", stand_in_torch())
    monkeypatch.setattr(runner.baseline, "fetch_checkpoint", lambda name, spec, root: {"sha256": spec["sha256"]})
    monkeypatch.setattr(runner.baseline, "load_model", lambda name, record, manifest, args, device: {
        "name": name, "input_depth": 17, "patch_size": 32, "stride": 32, "info": {}})
    monkeypatch.setattr(runner.baseline, "make_predict", lambda entry, device, tta: pointwise_batch)
    monkeypatch.setattr(runner.baseline, "save_tiff", lambda path, probability: saved.append(path))
    monkeypatch.setattr(runner.dm, "fetch_verified_checkpoint", lambda spec, folder: folder / "weights")
    monkeypatch.setattr(runner.dm, "load_v8in", lambda path, device: SimpleNamespace(tile_size=40, in_depth=24))
    monkeypatch.setattr(runner.dm, "predict_v8in", plus_matcher)
    runner.saved_maps = saved
    return [
        "--study", str(stand_in_study(tmp_path, keep_unbuilt=keep_unbuilt)), "--data-root", str(tmp_path / "data"),
        "--out-dir", str(tmp_path / "out"), "--checkpoint-dir", str(tmp_path / "checkpoints"), "--workers", "1", *extra,
    ]


def test_dry_run_prints_the_plan_without_torch_or_data(runner, capsys) -> None:
    assert runner.main(["--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"].startswith("EXPLORATORY and DESCRIPTIVE, no registered verdict") and len(plan["targets"]) == 7 and len(plan["not_built"]) == 3
    assert plan["stack_spline_order"] == 3 and "PHerc0841" in plan["refused_scrolls"]
    assert plan["resampling_calibration"]["shift_0p25px_cubic_0deg_matched_mtf_control"]["against_the_turns"]["through_0.40"] < 0.02
    with pytest.raises(SystemExit, match="REFUSED: unknown arms"):
        runner.main(["--dry-run", "--without-arm", "no_such_arm"])


def test_a_run_refuses_arms_that_are_not_built_unless_each_is_named(runner, monkeypatch, tmp_path) -> None:
    argv = stand_in_run(runner, monkeypatch, tmp_path, "--run-id", "unbuilt", keep_unbuilt=True)
    with pytest.raises(SystemExit, match="does not build.*rot_source_volume_coords_minus3p5_on_w040.*Name each with --without-arm"):
        runner.main(argv)
    assert not (tmp_path / "out" / "unbuilt").exists()


def test_the_census_counts_what_each_detector_could_score_before_anything_is_read(runner, monkeypatch, tmp_path, capsys) -> None:
    argv = stand_in_run(runner, monkeypatch, tmp_path, "--run-id", "census", "--census")
    assert runner.main(argv) == 0
    printed = capsys.readouterr().out
    census = json.loads((tmp_path / "out" / "census" / "census.json").read_text(encoding="utf-8"))["targets_census"]
    development = census["PHerc0009B-synthetic"]
    assert development["models"]["ink_8um_v8in"]["could_be_scored"] and development["models"]["ink_8um_v8in"]["upper_bound_on_the_support"]["strokes_of_min_px"] == 10
    assert development["z_arms"]["ink_8um_v8in"]["z_arms"]["z_shift_plus4"] is False and development["z_arms"]["argus_v3_ik_clean"]["z_arms"]["z_shift_plus4"] is True
    assert "geometry_only_null_note" in development["models"]["ink_8um_v8in"]["upper_bound_on_the_support"]
    assert development["on_sheet_windows_found"]["160"] == 3 and development["bootstrap_block_px"] == 40
    assert "[census] PHerc0009B-synthetic ink_8um_v8in" in printed and runner.saved_maps == []


def test_main_runs_the_fixture_through_to_its_verdicts_and_hypotheses(runner, monkeypatch, tmp_path, capsys) -> None:
    argv = stand_in_run(runner, monkeypatch, tmp_path, "--run-id", "audit")
    assert runner.main(argv) == 0
    printed = capsys.readouterr().out
    run_dir = tmp_path / "out" / "audit"
    text = (run_dir / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(text)
    assert summary["status"].startswith("EXPLORATORY")
    roles = {name: row["role"] for name, row in summary["targets_measured"].items()}
    assert roles == {"PHerc0009B-synthetic": "development", "PHerc0211-synthetic": "label_free_anchor"}
    measured = summary["targets_measured"]
    assert {name: row["verdict"] for name, row in measured.items()} == {"PHerc0009B-synthetic": sb.MEASURED, "PHerc0211-synthetic": sb.MEASURED}
    development = measured["PHerc0009B-synthetic"]["models"]
    assert development["argus_v3_ik_clean"]["seen_in_training"] == "seen" and development["reference_texture"]["seen_in_training"] == "untrained"
    assert measured["PHerc0211-synthetic"]["models"]["argus_v3_ik_clean"]["seen_in_training"] == "not_in_its_documented_training_list"
    matcher = development["ink_8um_v8in"]
    assert matcher["status"] == sb.MEASURED and set(matcher["skipped"]) == {"z_shift_minus4", "z_shift_minus3", "z_shift_plus3", "z_shift_plus4"}
    assert matcher["cells"]["rot_stack_plus7p0_cubic"]["recall@0.50"] < 0.5 < matcher["cells"]["shift_0p5px_cubic_0deg_mtf_control"]["recall@0.50"]
    assert matcher["cells"]["baseline_0deg_tta8"]["tta"] == 8 and matcher["geometry_check"]["passed"]
    assert "measured" not in matcher and matcher["cells"]["rot_stack_plus7p0_cubic"]["controls"][0] == "shift_0p25px_cubic_0deg_matched_mtf_control"
    anchor = measured["PHerc0211-synthetic"]["models"]["argus_v3_ik_clean"]
    assert anchor["support"]["labelled"] is False and "auc" not in anchor["cells"]["baseline_0deg_tta1"]
    assert anchor["cells"]["rot_stack_plus3p5_cubic"]["pearson_vs_identity"]["value"] > 0.8 and anchor["geometry_check"]["gated"] is False
    scramble = measured["PHerc0009B-synthetic"]["scramble"]["160"]
    iaaft = "phase_scramble_2d_stationary_interior_multivariate_iaaft"
    plain = "phase_scramble_2d_stationary_interior_common_phase_increment"
    # The crop around the labelled area holds three on-sheet windows: too few to say anything, and it says so.
    assert scramble["windows"] == 3 and scramble["decision"] == "HOLD" and not scramble["arms"][plain]["valid"]
    assert scramble["arms"][iaaft]["why"][0].startswith("too few windows to say: 3")
    assert measured["PHerc0211-synthetic"]["scramble"]["160"]["windows"] == 6
    for model in ("argus_v3_ik_clean", "ink_8um_v8in"):
        row = scramble["detectors"][model]["rows"][iaaft]
        assert len(row["per_window"]) == 3 and row["reading"] == "invalid"
    # The hypotheses are described against what was measured, with intervals. Nothing is confirmed or denied.
    hypotheses = summary["hypotheses"]
    assert hypotheses["standing"].startswith("DESCRIPTIVE") and all(hypotheses[name]["standing"].startswith("DESCRIPTIVE") for name in sb.HYPOTHESES)
    h1 = hypotheses["H1_rotation_beyond_cubic_mtf"]
    quoted = json.loads(STUDY.read_text(encoding="utf-8"))["preregistered_hypotheses"]["H1_rotation_beyond_cubic_mtf"]
    assert h1["quoted_from_neons_draft"] == quoted and "text" not in h1  # the draft's words, marked as the draft's
    rows = [r for r in h1["rows"] if r["target"] == "PHerc0009B-synthetic" and r["model"] == "ink_8um_v8in" and "7 degree" in r["what"]]
    assert len(rows) == 2 and "matched 0.25 px sham" in rows[0]["what"]
    assert all(row["p05_p95"][0] > row["planning_threshold"] and "verdict" not in row and "confirm" not in row for row in rows)
    blind = [row for row in h1["rows"] if row["target"] == "PHerc0009B-synthetic" and row["model"] == "argus_v3_ik_clean"]
    assert blind and all(abs(row["value"]) < 0.01 for row in blind)
    assert any(row.get("undefined") for row in h1["share_of_the_loss_a_sham_accounts_for"] if row["model"] == "argus_v3_ik_clean")
    h2 = hypotheses["H2_stationary_surrogate_specificity"]["rows"]
    assert h2 and {row["decision"] for row in h2} <= {"HOLD", "INCONCLUSIVE"} and all(row["model"] == "argus_v3_ik_clean" for row in h2)
    h3 = hypotheses["H3_depth_drift_sensitivity"]["rows"]
    own = [row for row in h3 if row.get("target") == "PHerc0009B-synthetic" and row["model"] == "argus_v3_ik_clean"]
    assert len(own) == 1 and own[0]["role"] == "development" and own[0]["p05_p95"] is not None
    mean = next(row for row in h3 if row.get("model") == "argus_v3_ik_clean" and "targets" in row)
    assert mean["value"] is None and mean["undefined"] == "one development target is not a mean of several"
    assert next(row for row in h3 if row.get("model") == "ink_8um_v8in" and "targets" in row)["undefined"].startswith("not measured on")
    assert hypotheses["H4_cross_family_ood_complementarity"]["rows"][0]["model"] == "ink_8um_v8in"
    assert "PLANNING HYPOTHESES: DESCRIPTIVE" in printed and "H3_depth_drift_sensitivity" in printed
    assert "[P1-01 STRESS AUDIT, EXPLORATORY, DESCRIPTIVE, NO REGISTERED VERDICT] audit" in printed
    assert "PHerc0009B-synthetic (development): MEASURED" in printed and summary["standing"].startswith("EXPLORATORY and DESCRIPTIVE")
    assert summary["resampling_calibration_table"]["spline_order"] == 3 and len(runner.saved_maps) > 50
    with zipfile.ZipFile(tmp_path / "out" / "audit_report.zip") as report:
        assert "audit/summary.json" in report.namelist()
    with pytest.raises(FileExistsError):
        runner.main(argv)  # a run id is never written twice
    wrong = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    wrong["targets"][0]["expected_mapped_counts"]["supervised"] += 1
    Path(argv[1]).write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(sb.StressError, match="the study expects"):
        runner.main([*argv[:-1], "counts"])


def test_skip_unbuilt_warn_only_floors_and_claim_boxes_unblock_exploratory_runs(crop_reads, tmp_path) -> None:
    study = sb.load_study(STUDY)
    plan = plan_of(study, skip_unbuilt=True)
    assert plan["not_built"] == {}
    assert "rot_source_volume_coords_minus3p5_on_w040" in plan["left_out"]

    # warn_only_floors reports actual AUC/metrics + warning instead of censoring low-stroke targets.
    warn_settings = sb.Settings(min_ink_px=800, min_blank_px=800, min_strokes=11, stroke_min_px=150, warn_only_floors=True)
    warned = sb.evaluate_model([crop_reads["plus_matcher"]], CROP_ARMS, warn_settings)
    assert warned["status"] == sb.MEASURED and warned["cells"]
    assert warned["support_warnings"] == ["10 strokes of 150 px or more on the support, 11 needed"]

    cb_path = tmp_path / "claim_boxes.json"
    cb_path.write_text(json.dumps({"boxes": {"a": {"rows": [10, 20], "cols": [5, 15]}}}), encoding="utf-8")
    mask = sb.load_claim_boxes_mask(cb_path, (40, 40))
    assert mask.shape == (40, 40) and int(mask.sum()) == 100


def test_unet_detector_eval_hw_matches_full_read_and_skips_unused_tiles(scene) -> None:
    calls_full: list[int] = []
    calls_roi: list[int] = []

    def make_batch(counter: list[int]):
        def fn(batch: np.ndarray) -> np.ndarray:
            counter.append(int(batch.shape[0]))
            return pointwise_batch(batch)

        return fn

    stack = scene["stack"][:, :160, :160]
    valid = np.ones((160, 160), dtype=bool)
    wanted = np.zeros((160, 160), dtype=bool)
    wanted[64:96, 64:96] = True

    det_full = sb.unet_detector("u_full", lambda _tta: make_batch(calls_full), patch_size=32, stride=16, batch_size=8, context_px=32, workers=1)
    det_roi = sb.unet_detector("u_roi", lambda _tta: make_batch(calls_roi), patch_size=32, stride=16, batch_size=8, context_px=32, workers=1)

    for reverse in (False, True):
        full_map, _ = det_full.predict(stack, valid, reverse=reverse, eval_hw=None, tta=1)
        roi_map, _ = det_roi.predict(stack, valid, reverse=reverse, eval_hw=wanted, tta=1)
        assert np.array_equal(full_map[wanted], roi_map[wanted])
    assert sum(calls_roi) < sum(calls_full)


def test_decode_zarr_v3_sharded_2d_and_hard_negative_window_eval(scene) -> None:
    from numcodecs import blosc

    # Build a synthetic 2D Zarr v3 sharded uint8 array (2x2 inner chunks in 1 shard + CRC32C trailer)
    arr = np.zeros((12, 14), dtype=np.uint8)
    arr[2:6, 3:9] = 1
    arr[9:11, 10:13] = 255
    chunk_h, chunk_w = 8, 8
    shard_h, shard_w = 16, 16
    ny, nx = shard_h // chunk_h, shard_w // chunk_w
    sentinel = (1 << 64) - 1
    offsets = np.full((ny, nx, 2), sentinel, dtype="<u8")
    blobs = bytearray()
    for iy in range(ny):
        for ix in range(nx):
            tile = np.zeros((chunk_h, chunk_w), dtype=np.uint8)
            r0, c0 = iy * chunk_h, ix * chunk_w
            rh, cw = max(0, min(chunk_h, arr.shape[0] - r0)), max(0, min(chunk_w, arr.shape[1] - c0))
            if rh > 0 and cw > 0:
                tile[:rh, :cw] = arr[r0 : r0 + rh, c0 : c0 + cw]
            if tile.any():
                comp = bytes(blosc.compress(tile.tobytes(), cname=b"zstd", clevel=3, shuffle=blosc.BITSHUFFLE))
                offsets[iy, ix] = (len(blobs), len(comp))
                blobs.extend(comp)
    index_bytes = offsets.tobytes()
    crc = sb._crc32c(index_bytes).to_bytes(4, "little")
    shard_bytes = bytes(blobs) + index_bytes + crc
    meta = {
        "zarr_format": 3,
        "shape": list(arr.shape),
        "data_type": "uint8",
        "fill_value": 0,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [shard_h, shard_w]}},
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [chunk_h, chunk_w],
                    "codecs": [{"name": "bytes"}, {"name": "blosc"}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                    "index_location": "end",
                },
            }
        ],
    }
    decoded = sb.decode_zarr_v3_sharded_2d(meta, lambda sy, sx: shard_bytes if (sy, sx) == (0, 0) else None)
    assert np.array_equal(decoded, arr)

    # Hard-negative window evaluator computes raw metrics and refuses PHerc1447 / PHerc0841
    det = sb.unet_detector("pointwise", lambda _tta: pointwise_batch, patch_size=32, stride=32, batch_size=32, context_px=32, workers=1)
    hn = sb.evaluate_hard_negative_window(
        scene["stack"], scene["valid"], det, row=60, col=60, window_px=160, margin_px=32, scroll="PHerc1203"
    )
    assert hn["evaluable"] is True and hn["interior_px"] > 0
    assert hn["positive_rate@0.50"] is not None and hn["reversed_positive_rate@0.50"] is not None
    with pytest.raises(sb.StressError, match="sealed holdout"):
        sb.evaluate_hard_negative_window(
            scene["stack"], scene["valid"], det, row=60, col=60, window_px=160, margin_px=32, scroll="PHerc1447"
        )
    with pytest.raises(sb.StressError, match="taken out"):
        sb.evaluate_hard_negative_window(
            scene["stack"], scene["valid"], det, row=60, col=60, window_px=160, margin_px=32, scroll="PHerc0841"
        )


def test_benchmark_receipt_is_emitted_with_model_audit(runner, monkeypatch, tmp_path) -> None:
    argv = stand_in_run(runner, monkeypatch, tmp_path, "--run-id", "receipt_check", "--fast", "--no-maps")
    assert runner.main(argv) == 0
    receipt_path = tmp_path / "out" / "receipt_check" / "benchmark_receipt.json"
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema"] == "vesuvius_p1_benchmark_receipt_v1"
    assert receipt["fast"] is True and receipt["report_all"] is True and receipt["warn_only_floors"] is True
    assert "PHerc1447" in receipt["refused_scrolls"] and "PHerc0841" in receipt["refused_scrolls"]
    assert "argus_v3_ik_clean" in receipt["models"]


@pytest.mark.parametrize(
    "bad_spec",
    [
        "paranke/vesuvius-studio-multiscroll-cpt-20261023",
        "https://huggingface.co/paranke/vesuvius-studio-multiscroll-cpt-20261023/resolve/main/model.safetensors",
        r"D:\vesuvius_data\checkpoints\studio-softloss-20261023-ema.safetensors",
        "Prodigle/pherc0306b-ink-ahn",
        "/content/checkpoints/Prodigle--pherc0306b-ink-ahn/seed0/model.safetensors",
        "YoussefMoNader/ink-8um-v8in-pherc1447-loo-w062",
        "/content/ink-8um-v8in-pherc1447-loo-w062/model.safetensors",
        "/tmp/custom_pherc0841_ft.pth",
        "/tmp/custom_PHerc1447_ft.pth",
    ],
)
def test_checkpoint_holdout_firewall_blocks_contaminated_checkpoints(bad_spec: str) -> None:
    with pytest.raises(sb.StressError, match="holdout checkpoint firewall"):
        sb.validate_checkpoint_firewall(bad_spec)


def test_checkpoint_holdout_firewall_blocks_contaminated_sha256_and_allows_clean() -> None:
    with pytest.raises(sb.StressError, match="holdout checkpoint firewall"):
        sb.validate_checkpoint_firewall(
            "/tmp/renamed_checkpoint.safetensors",
            expected_sha256="96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90",
        )
    # Clean holdout-compliant checkpoints pass cleanly
    for clean_spec in (
        "reader_v3",
        "reader_v4",
        "argus_v3_ik_clean",
        "ink_8um_v8in",
        "domenicor046/reader-v4",
        "YoussefMoNader/ink-8um-v8in",
        r"D:\vesuvius_data\outputs\detector-ml-v2-20261128\colab_runs\argus_hardneg_v2\checkpoint_step800.pth",
    ):
        sb.validate_checkpoint_firewall(clean_spec)

