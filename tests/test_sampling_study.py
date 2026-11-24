"""The known-writing sampling study: its arithmetic, and its runner end to end on stand-ins.

The end-to-end scene is the Stage 1 synthetic sheet with a fitted piece that undulates five voxels
in and out of the published mesh, read by a stand-in network that only answers when the window
sits at the right depth. One depth per piece can then be right for a third of the piece at most,
while a depth per pixel is right everywhere: the runner has to show exactly that.
"""

from __future__ import annotations

import copy
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import test_stage1_runner as stage1_tests
from PIL import Image
from scipy import ndimage
from synthetic import CENTRE, cylinder_mesh, make_mesh
from test_stage1_runner import (
    FIT_STRIDE,
    FIT_THETA0,
    FIT_Z0,
    REF_RADIUS,
    REF_STRIDE,
    _load,
    stand_in_torch,
    synthetic_freeze,
    write_exported,
)

from vesuvius_lab import benchmark, storage
from vesuvius_lab import sampling_study as ss

# The Stage 1 runner tests' fixtures, reused: the sealed manifest and the wide synthetic scene.
manifest = stage1_tests.manifest
wide = stage1_tests.wide

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY = REPO_ROOT / "configs" / "studies" / "w040_sampling_study" / "study.json"
SIBLINGS = ("colab_blackwell_baseline", "colab_stage1_herculex", "colab_w040_verify")


# ---------------------------------------------------------------- arithmetic


def falling_stack(face: np.ndarray, *, layers: int = 31, sheet: float = 120.0, air: float = 50.0):
    """A sheet whose brightness falls to air at ``face`` voxels along the normal, per column."""
    offsets = np.arange(layers) - layers // 2
    profile = air + (sheet - air) / (1.0 + np.exp((offsets[:, None, None] - face[None]) / 0.6))
    return np.round(profile).astype(np.uint8), offsets


def test_face_position_map_follows_a_tilted_face_to_a_fraction_of_a_voxel() -> None:
    _, x = np.meshgrid(np.arange(40), np.arange(120), indexing="ij")
    face = 1.0 + 0.04 * x  # 1.0 to 5.8 voxels across the block
    stack, offsets = falling_stack(face)
    found = ss.face_position_map(stack, np.ones(face.shape, dtype=bool), offsets)

    inner = (slice(8, -8), slice(8, -8))  # clear of the smoothing's edge effect
    assert np.isfinite(found).all()
    assert np.abs(found - face)[inner].max() < 0.3
    assert np.corrcoef(found[inner].ravel(), face[inner].ravel())[0, 1] > 0.99


def test_face_position_map_leaves_unmeasured_and_faceless_columns_out() -> None:
    face = np.full((30, 60), 3.0)
    stack, offsets = falling_stack(face)
    stack[:, :, 40:] = 120  # no fall at all on the right
    measured = np.ones(face.shape, dtype=bool)
    measured[:, :10] = False
    found = ss.face_position_map(stack, measured, offsets)

    assert np.isnan(found[:, :10]).all() and np.isnan(found[:, 48:]).all()
    assert np.abs(found[5:-5, 16:34] - 3.0).max() < 0.3
    # smoothing never borrows brightness from an unmeasured column
    assert np.isfinite(found[:, 10:14]).all() and np.abs(found[5:-5, 10:14] - 3.0).max() < 0.3


def test_face_position_map_refuses_stacks_it_cannot_search() -> None:
    stack, offsets = falling_stack(np.full((8, 8), 2.0))
    ok = np.ones((8, 8), dtype=bool)
    with pytest.raises(ValueError, match="odd number of layers"):
        ss.face_position_map(stack[:-1], ok, offsets[:-1])
    with pytest.raises(ValueError, match="0 at the middle"):
        ss.face_position_map(stack, ok, offsets + 1)
    with pytest.raises(ValueError, match="too short"):
        ss.face_position_map(stack[10:-10], ok, offsets[10:-10])


def test_surface_offsets_carry_the_registration_sign_onto_the_piece_grid() -> None:
    reference = cylinder_mesh(REF_RADIUS, REF_STRIDE, 8, 12, z0=20.0, theta0=0.10)
    outside = cylinder_mesh(REF_RADIUS + 2.0, FIT_STRIDE, 11, 18, z0=14.0, theta0=0.07)
    # row x col of these grids points to the axis, the declared layer direction: sign +1
    field = ss.surface_offset_nodes(outside, reference, reference_sign=1, max_abs_offset=12.0)
    on_reference = np.isfinite(field)
    assert 40 < on_reference.sum() < outside.valid.sum()  # the piece reaches past the reference
    # Two voxels on the far side reads -2; the reference's flat cells sag up to 0.25 voxel inside
    # the cylinder between their nodes, so the distance to them is 2.0 to 2.25.
    assert field[on_reference].max() < -1.99 and field[on_reference].min() > -2.26
    flipped = ss.surface_offset_nodes(outside, reference, reference_sign=-1, max_abs_offset=12.0)
    assert np.allclose(flipped[on_reference], -field[on_reference])
    assert not np.isfinite(ss.surface_offset_nodes(outside, reference, reference_sign=1, max_abs_offset=1.0)).any()

    pixels = ss.node_field_to_pixels(field, outside, (0, 161), (0, 273), pixel_convention="node")
    assert pixels.shape == (161, 273)
    known = np.isfinite(pixels)
    assert known.any() and not known.all() and pixels[known].max() < -1.99 and pixels[known].min() > -2.26
    # a pixel is known only inside cells whose four nodes are
    rows, cols = np.nonzero(known)
    assert on_reference[rows.min() // 16, cols.min() // 16] and on_reference[rows.max() // 16, cols.max() // 16]


def test_moved_surface_statistics_and_the_pre_stated_reading() -> None:
    points = np.zeros((3, 2, 2), dtype=np.float32)
    normals = np.zeros_like(points)
    normals[0] = 1.0
    centre = np.array([[1.5, np.nan], [-2.0, 0.0]])
    valid = np.array([[True, True], [True, False]])
    moved, defined = ss.moved_surface(points, normals, valid, centre)
    assert defined.tolist() == [[True, False], [True, False]]
    assert moved[0].tolist() == [[1.5, 0.0], [-2.0, 0.0]] and not moved[1:].any()

    stats = ss.depth_statistics(np.array([-3.0, -1.0, 0.0, 1.0, np.nan, 2.5]))
    assert stats["pixels"] == 5 and stats["p50"] == 0.0 and stats["share_abs_le_1"] == 0.6
    assert ss.depth_statistics(np.array([np.nan])) is None
    agreement = ss.depth_agreement(np.array([1.0, 2.0, 3.0, np.nan]), np.array([1.5, 2.5, 3.5, 9.0]))
    assert agreement["pearson_r"] == 1.0 and agreement["difference_vox"]["p50"] == -0.5

    rule = {"min_recall_at_0.50": 0.80, "min_auc": 0.93, "max_reverse_auc": 0.55}
    good = {"recall@0.50": 0.84, "auc": 0.95, "reverse_auc": 0.44}
    assert ss.recovers_known_writing(good, rule)
    for key, worse in (("recall@0.50", 0.79), ("auc", 0.92), ("reverse_auc", 0.6), ("auc", None)):
        assert not ss.recovers_known_writing({**good, key: worse}, rule)
    assert [ss.shift_name(s) for s in (-4.0, 0, 2)] == ["shift_-4", ss.PER_PIECE, "shift_+2"]


def test_the_committed_study_file_is_consistent() -> None:
    study = benchmark.load_json_strict(STUDY)
    assert len(study["pieces"]) == 8 and study["sweep_shifts_vox"] == list(range(-12, 13, 2))
    for pins in study["pieces"].values():
        assert set(pins["fitted_sha256"]) == {"meta.json", "quality.npy", "x.tif", "y.tif", "z.tif"}
        assert set(pins["sampling_sha256"]) == {*pins["fitted_sha256"], "valid.npy"}
    then, rule = study["measured_2026_11_23"], study["recovers_known_writing"]
    fitted, published = then["per_piece_face_on_covered"], then["published_mesh_on_covered"]
    # the pre-stated reading is two thirds of the measured gap, as its derivation says
    for key, floor in (("recall@0.50", rule["min_recall_at_0.50"]), ("auc", rule["min_auc"])):
        assert floor == pytest.approx(fitted[key] + (published[key] - fitted[key]) * 2 / 3, abs=0.006)
    assert (REPO_ROOT / study["stage_dir"] / "manifest.json").is_file()


# ---------------------------------------------------------------- the runner on stand-ins


@pytest.fixture(scope="module")
def study_runner():
    previous = {name: sys.modules.get(name) for name in SIBLINGS}
    try:
        for name in SIBLINGS:
            sys.modules[name] = _load(name)
        yield _load("colab_w040_sampling_study")
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def depth_strict_network(batch):
    """Ink only where the window sits at the published depth: bright centre, sheet before it, air after.

    All three tests are ratios to the column's own brightness range, so the answer does not depend
    on how the patch was normalized. Read backwards, the sheet lies after the centre and it fails.
    The answer is rounded to a hundredth: AUC is a rank statistic and would otherwise read the
    writing off differences of a millionth where the network says "no ink" everywhere.
    """
    x = batch[:, 0]
    spread = x.max(axis=1) - x.min(axis=1) + 1e-6
    centre, before, after = x[:, 7:11].max(axis=1), x[:, 3:6].mean(axis=1), x[:, 12:15].mean(axis=1)
    stands_out = 1.0 / (1.0 + np.exp(-20.0 * ((centre - before) / spread - 0.25)))
    sheet_then_air = 1.0 / (1.0 + np.exp(-20.0 * ((before - after) / spread - 0.25)))
    return np.round(stands_out * sheet_then_air, 2).astype(np.float32)


def undulating_piece():
    """A fitted sheet 0.5 to 5.5 voxels outside the published mesh, waving along the arc."""
    rows, cols = 11, 18
    i, j = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    radius = REF_RADIUS + 3.0 + 2.5 * np.sin(2 * np.pi * j / 9.0)
    theta = FIT_THETA0 + j * FIT_STRIDE / (REF_RADIUS + 3.0)
    xyz = np.stack([CENTRE[0] + radius * np.cos(theta), CENTRE[1] + radius * np.sin(theta), FIT_Z0 + i * FIT_STRIDE])
    return make_mesh(xyz, FIT_STRIDE)


def stand_in_study(study_runner, monkeypatch, tmp_path, wide, *, as_zip=False, network=depth_strict_network, meshes=None):
    """A study file over synthetic pieces and main() wired to stand-ins. Returns argv and the study.

    Left to itself it writes two pieces: one that undulates through the published mesh, and one on
    another winding that registers nothing.
    """
    small = wide["manifest"]
    archive = tmp_path / "step1-run"
    if meshes is None:
        other_winding = cylinder_mesh(170.0, FIT_STRIDE, 11, 18, z0=FIT_Z0, theta0=FIT_THETA0)
        meshes = (("piece-0001", undulating_piece()), ("piece-0002", other_winding))
    exported = [
        write_exported(archive / "meshes" / "fitted", archive / "meshes" / "sampling", name, mesh)
        for name, mesh in meshes
    ]
    study = copy.deepcopy(benchmark.load_json_strict(STUDY))
    study["pieces"] = {
        e["piece"]: {"fitted_sha256": e["fitted_sha256"], "sampling_sha256": e["sampling_sha256"], "cells": e["cells"]}
        for e in exported
    }
    source = ["--pieces-dir", str(archive)]
    if as_zip:
        bundle = tmp_path / "report.zip"
        with zipfile.ZipFile(bundle, "w") as packed:
            for path in sorted(archive.rglob("*")):
                if path.is_file():
                    packed.write(path, f"step1-run/{path.relative_to(archive).as_posix()}")
            packed.writestr("step1-run/summary.json", "{}")
        study["pieces_source"]["report_zip_sha256"] = storage.sha256_file(bundle)
        source = ["--pieces-zip", str(bundle)]
    study_path = tmp_path / "study.json"
    study_path.write_text(json.dumps(study), encoding="utf-8")

    def save_tiff(path, probability):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(study_runner.s1.fi.to_uint8(probability)).save(path, format="TIFF")

    freeze = synthetic_freeze(small)
    monkeypatch.setattr(study_runner.stage1, "load_sealed", lambda stage_dir: (small, freeze))
    monkeypatch.setattr(study_runner.baseline, "check_workstation_guard", lambda: None)
    monkeypatch.setattr(study_runner.storage, "load_storage_config", lambda: None)
    monkeypatch.setattr(study_runner.storage, "check_disk_guards", lambda config: {"ok": True})
    monkeypatch.setattr(study_runner.baseline, "check_target_free_space_before_mkdir", lambda targets, floor: {})
    monkeypatch.setitem(sys.modules, "torch", stand_in_torch())
    monkeypatch.setattr(study_runner.s1, "open_reference", lambda manifest, run_dir, args: dict(wide["ref"]))
    monkeypatch.setattr(study_runner.baseline, "fetch_checkpoint", lambda name, spec, root: {"sha256": spec["sha256"]})
    monkeypatch.setattr(study_runner.baseline, "load_model", lambda name, record, registry, args, device: {
        "name": name, "input_depth": 17, "patch_size": 32, "stride": 16, "info": {"effective_amp": "fp16"}})
    monkeypatch.setattr(study_runner.baseline, "make_predict", lambda entry, device, tta: network)
    monkeypatch.setattr(study_runner.baseline, "save_tiff", save_tiff)
    argv = [
        "--study", str(study_path), *source, "--out-dir", str(tmp_path / "out"),
        "--checkpoint-dir", str(tmp_path / "checkpoints"), "--run-id", "study-standin", "--workers", "1",
    ]
    return argv, study


def test_dry_run_prints_the_plan_without_torch_or_pieces(study_runner, capsys) -> None:
    assert study_runner.main(["--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "torch" not in sys.modules or sys.modules["torch"].__name__ == "torch"
    assert plan["placements"][6] == ss.PER_PIECE and plan["placements"][-2:] == [ss.PER_COLUMN, ss.PUBLISHED]
    assert len(plan["placements"]) == 15 and len(plan["pieces"]) == 8
    assert plan["models"]["shift_+2"] == ["argus_v3_ik_clean"] and len(plan["models"][ss.PER_PIECE]) == 3
    assert plan["status"].startswith("EXPLORATORY")


def test_main_shows_that_a_depth_per_pixel_recovers_what_a_depth_per_piece_loses(
    study_runner, monkeypatch, tmp_path, wide, capsys
) -> None:
    argv, _ = stand_in_study(study_runner, monkeypatch, tmp_path, wide)
    assert study_runner.main(argv) == 0
    printed = capsys.readouterr().out
    run_dir = tmp_path / "out" / "study-standin"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    primary = "argus_v3_ik_clean"

    # the piece on another winding registers nothing; the undulating one carries the crop
    assert summary["pieces_registered"] == ["piece-0001"] and summary["status"].startswith("EXPLORATORY")
    pixels = summary["pixels"]
    assert pixels["supervised"] == 100 * 180 and pixels["scored_common"] > 0.8 * pixels["supervised"]
    assert set(summary["placements_on_common_pixels"]) == set(summary["placements"])

    rows = {name: by_model[primary] for name, by_model in summary["placements_on_common_pixels"].items()}
    published_mesh = summary["published_mesh_on_common_pixels"][primary]
    assert published_mesh["auc"] > 0.95 and published_mesh["recall@0.50"] > 0.9 and published_mesh["reverse_auc"] <= 0.5
    assert all(row["supervised_px"] == pixels["scored_common"] for row in rows.values())

    # one depth for the piece is right for about a third of it, and no other single depth does better
    per_piece = rows[ss.PER_PIECE]
    assert per_piece["recall@0.50"] < 0.6 and per_piece["recovers_known_writing"] is False
    best = summary["best_single_shift"]
    assert rows[best["recall@0.50"]]["recall@0.50"] < 0.7 and rows[best["auc"]]["recovers_known_writing"] is False
    assert rows["shift_-12"]["recall@0.50"] < 0.1 and rows["shift_+12"]["recall@0.50"] < 0.1

    # a depth per pixel reads it, forwards only; and it is the placement, not the pixels, that changed
    for name in (ss.PER_COLUMN, ss.PUBLISHED):
        row = rows[name]
        assert row["recall@0.50"] > 0.8 and row["auc"] > 0.93 and row["reverse_auc"] < 0.55, (name, row)
        assert row["recovers_known_writing"] is True
        assert row["recall@0.50"] > per_piece["recall@0.50"] + 0.25
        assert len(summary["placements_on_common_pixels"][name]) == 3  # all three models ran it

    # the depths themselves: the face found per column tracks the published mesh's depth
    depths = summary["window_depths"]
    assert depths["published_minus_per_piece_vox"]["p95"] - depths["published_minus_per_piece_vox"]["p5"] > 3.0
    agreement = depths["per_column_against_published"]
    assert agreement["pearson_r"] > 0.9 and abs(agreement["difference_vox"]["p50"]) < 1.0
    # The registration measures from the reference's nodes, this study from the piece's nodes to the
    # reference's flat cells, which sag a quarter voxel inside a cylinder this tight. Same offsets otherwise.
    self_check = depths["piece_grid_offset_against_registration"]
    assert self_check["pearson_r"] > 0.99 and -0.4 < self_check["difference_vox"]["p50"] < 0.0

    # the row that repeats the 2026-11-23 run is compared with it (these stand-ins are not that run)
    assert summary["reproduces_2026_11_23"]["within_tolerance"] is False
    assert summary["reproduces_2026_11_23"]["now"]["supervised_px"] == pixels["covered_by_placement"][ss.PER_PIECE]

    for name in (f"pred/{ss.PUBLISHED}_{primary}_forward.tif", f"pred/published_mesh_{primary}_forward.tif",
                 "depth/window_centres.npz"):
        assert (run_dir / name).is_file(), name
    with np.load(run_dir / "depth" / "window_centres.npz") as saved:
        assert saved["common"].sum() == pixels["scored_common"] and saved[ss.PUBLISHED].shape == (100, 180)
        assert saved["compared"].sum() == pixels["covered_by_placement"][ss.PER_PIECE]
        assert set(np.unique(saved["owner"])) == {0}  # every crop pixel belongs to the one registered piece
    by_piece = summary["primary_model_by_piece_on_common_pixels"]
    assert set(by_piece) == {"piece-0001"} and set(by_piece["piece-0001"]) == {"published_mesh", *study_runner.NAMED}
    assert by_piece["piece-0001"][ss.PUBLISHED]["recall@0.50"] == rows[ss.PUBLISHED]["recall@0.50"]
    with zipfile.ZipFile(tmp_path / "out" / "study-standin_report.zip") as report:
        assert "study-standin/summary.json" in report.namelist()
    assert "EXPLORATORY" in printed and "recovers known writing" in printed

    with pytest.raises(FileExistsError):
        study_runner.main(argv)  # a run id is never written twice


def test_main_reads_the_pieces_from_the_archived_zip_and_refuses_another(study_runner, monkeypatch, tmp_path, wide) -> None:
    argv, _ = stand_in_study(study_runner, monkeypatch, tmp_path, wide, as_zip=True)
    assert study_runner.main(argv) == 0
    run_dir = tmp_path / "out" / "study-standin"
    assert (run_dir / "archive" / "meshes" / "sampling" / "piece-0001" / "x.tif").is_file()
    assert not (run_dir / "archive" / "summary.json").exists()  # only the listed meshes are unpacked

    other = tmp_path / "other.zip"
    with zipfile.ZipFile(other, "w") as packed:
        packed.writestr("step1-run/summary.json", "{}")
    swapped = [str(other) if value.endswith("report.zip") else value for value in argv]
    swapped[swapped.index("study-standin")] = "study-other"
    with pytest.raises(SystemExit, match="the study file pins"):
        study_runner.main(swapped)


def test_main_refuses_a_piece_that_is_not_the_one_the_study_pins(study_runner, monkeypatch, tmp_path, wide) -> None:
    argv, _ = stand_in_study(study_runner, monkeypatch, tmp_path, wide)
    grid = tmp_path / "step1-run" / "meshes" / "sampling" / "piece-0001" / "x.tif"
    grid.write_bytes(grid.read_bytes()[:-1] + b"\x00")
    with pytest.raises(Exception, match="does not match its receipt"):
        study_runner.main(argv)


def test_geometry_only_measures_the_window_depths_without_torch_or_a_model(study_runner, monkeypatch, tmp_path, wide) -> None:
    argv, _ = stand_in_study(study_runner, monkeypatch, tmp_path, wide)
    monkeypatch.setitem(sys.modules, "torch", None)  # importing torch would now fail
    monkeypatch.setattr(study_runner.baseline, "load_model", None)
    assert study_runner.main([*argv, "--geometry-only"]) == 0
    run_dir = tmp_path / "out" / "study-standin"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary["mode"].endswith("geometry_only") and summary["gpu"] is None and summary["models"] == {}
    assert "placements_on_common_pixels" not in summary and not (run_dir / "pred").exists()
    assert summary["pieces_registered"] == ["piece-0001"]
    assert summary["pixels"]["supervised_registered"] == 100 * 180
    depths = summary["window_depths"]
    assert depths["pixels_compared"] == 100 * 180
    # the same depths the full study reports: the face per column tracks the published mesh
    assert depths["per_column_against_published"]["pearson_r"] > 0.99
    assert abs(depths["per_column_against_published"]["difference_vox"]["p50"]) < 1.0
    spread = depths["published_minus_per_piece_vox"]
    assert spread["p95"] - spread["p5"] > 3.0  # one depth per piece is off by voxels across this piece
    # the fitted sheet waves 0.5 to 5.5 voxels outside the published one
    surface = depths["fitted_minus_published_surface_vox"]
    assert -5.8 < surface["p5"] < surface["p95"] < -0.3
    note = summary["piece_notes"]["piece-0001"]
    assert note["per_column_face_found_share"] > 0.95 and note["registered_px"] == 100 * 180
    with np.load(run_dir / "depth" / "window_centres.npz") as saved:
        assert set(saved.files) == {"compared", "owner", ss.PER_PIECE, ss.PER_COLUMN, ss.PUBLISHED, "offset_from_published"}


def test_the_workstation_reference_cache_is_checked_against_the_sealed_pins(study_runner, monkeypatch, tmp_path, wide) -> None:
    small = copy.deepcopy(wide["manifest"])
    reference = wide["ref"]
    cache = tmp_path / "cache"
    mesh_dir = cache / "w040_mesh"
    mesh_dir.mkdir(parents=True)
    for path in reference["mesh"].folder.iterdir():
        (mesh_dir / path.name).write_bytes(path.read_bytes())
    small["reference"]["mesh"].update(
        {"sha256": reference["mesh"].file_sha256, "grid_shape": list(reference["mesh"].mesh.grid_shape), "stride": reference["mesh"].mesh.stride}
    )
    crop = small["reference"]["crop"]
    window = (slice(*crop["rows"]), slice(*crop["cols"]))
    for name, mask in (("inklabels", reference["ink"]), ("supervision", reference["supervised"])):
        array = mask.astype(np.uint8)
        np.save(cache / f"w040_{name}_L0.npy", array)
        small["reference"]["labels"][name]["decoded_uint8_sha256"] = study_runner.hashlib.sha256(array.tobytes()).hexdigest()
    crop.update(
        {"supervised_px": int(reference["supervised"][window].sum()),
         "supervised_ink_px": int((reference["ink"] & reference["supervised"])[window].sum())}
    )
    opened: list[str] = []
    monkeypatch.setattr(study_runner.cs, "open_s3_volume", lambda uri, options, **kw: opened.append(uri) or uri)

    ref = study_runner.open_cached_reference(small, cache, 64)
    assert ref["mesh"].mesh.grid_shape == reference["mesh"].mesh.grid_shape and len(opened) == 2
    assert np.array_equal(ref["ink"], reference["ink"]) and np.array_equal(ref["supervised"], reference["supervised"])
    assert ref["verified"]["crop_counts"]["supervised_px"] == crop["supervised_px"]

    np.save(cache / "w040_inklabels_L0.npy", np.zeros_like(reference["ink"], dtype=np.uint8))
    with pytest.raises(SystemExit, match="does not match the pin"):
        study_runner.open_cached_reference(small, cache, 64)


# ---------------------------------------------------------------- reading beside blanks


def _mean_of_layers(batch):
    """A stand-in that answers from the normalized values alone, so normalization is what it tests."""
    return (1.0 / (1.0 + np.exp(-batch[:, 0].mean(axis=1)))).astype(np.float32)


def _blotchy_window(seed: int = 5):
    rng = np.random.default_rng(seed)
    window = rng.integers(60, 200, size=(17, 90, 130)).astype(np.uint8)
    shown = np.ones(window.shape[1:], dtype=bool)
    shown[20:50, 30:70] = False
    shown[:, 110:] = False
    window[:, ~shown] = 0
    return window, shown


@pytest.mark.parametrize("stride", [16, 32])
def test_predict_tiles_is_the_frozen_predictor_when_nothing_is_changed(stride) -> None:
    window, shown = _blotchy_window()
    frozen, counts = ss.fi.sliding_window_predict(
        window, _mean_of_layers, patch_size=32, stride=stride, batch_size=5, reverse=True
    )
    ours = ss.predict_tiles(window, shown, _mean_of_layers, patch_size=32, stride=stride, batch_size=5, workers=3)
    assert counts["tiles_skipped_empty"] == 0 and set(ours) == {"forward", "reverse"}
    for name in ours:
        assert np.array_equal(ours[name], frozen[name]), name


def test_predict_tiles_follows_the_parent_grid_schedule_too() -> None:
    parent, roi = (200, 300), (48, 112, 64, 160)
    y0, y1, x0, x1 = ss.fi.roi_fetch_bounds(parent, 32, 16, roi)
    rng = np.random.default_rng(11)
    window = rng.integers(60, 200, size=(17, y1 - y0, x1 - x0)).astype(np.uint8)
    shown = np.ones(window.shape[1:], dtype=bool)
    shown[10:40, 20:60] = False
    window[:, ~shown] = 0
    schedule = {"parent_hw": parent, "roi_bounds": roi, "fetch_origin": (y0, x0)}
    frozen, _ = ss.fi.sliding_window_predict(
        window, _mean_of_layers, patch_size=32, stride=16, batch_size=4, reverse=True, **schedule
    )
    ours = ss.predict_tiles(window, shown, _mean_of_layers, patch_size=32, stride=16, batch_size=4, **schedule)
    assert ours["forward"].shape == (64, 96)
    assert np.array_equal(ours["forward"], frozen["forward"]) and np.array_equal(ours["reverse"], frozen["reverse"])


def test_measured_normalization_ignores_how_much_of_a_tile_is_blank() -> None:
    rng = np.random.default_rng(2)
    tile = rng.integers(60, 200, size=(17, 32, 32)).astype(np.uint8)
    everything = np.ones((32, 32), dtype=bool)
    whole = ss.measured_normalize(tile, everything)
    assert np.allclose(whole, ss.fi.robust_mad_normalize(tile), atol=1e-6)

    half = everything.copy()
    half[:, 16:] = False
    blanked = tile.copy()
    blanked[:, ~half] = 0
    measured = ss.measured_normalize(blanked, half)
    # The sampled half is normalized as if the blank half were not there; the blank half is the median.
    assert np.allclose(measured[:, half], ss.fi.robust_mad_normalize(tile[:, half]), atol=1e-6)
    assert not measured[:, ~half].any()
    # Upstream's statistics take the zeros in: the median lands between blank and papyrus, and the
    # same papyrus comes out two robust deviations high instead of centred.
    upstream = ss.fi.robust_mad_normalize(blanked)
    assert abs(float(measured[:, half].mean())) < 0.2 and float(upstream[:, half].mean()) > 1.5
    with pytest.raises(ValueError):
        ss.measured_normalize(tile, everything[:16])
    assert not ss.measured_normalize(blanked, np.zeros_like(half)).any()


def test_a_normalization_bound_reader_loses_ink_beside_blanks_and_measured_statistics_restore_it() -> None:
    # Papyrus at 120 with texture; ink strokes 30 grey levels brighter in the middle layers.
    rng = np.random.default_rng(9)
    window = (120 + 6 * rng.standard_normal((17, 128, 192))).astype(np.float32)
    ink = np.zeros((128, 192), dtype=bool)
    ink[::8, :] = True
    ink[:, ::16] = True
    window[6:11, ink] += 30
    window = np.clip(window, 1, 255).astype(np.uint8)
    shown = np.ones((128, 192), dtype=bool)
    shown[:, 64:128] = False  # a third of the raster is blank, as beside a gap in a piece
    blanked = window.copy()
    blanked[:, ~shown] = 0

    def reader(batch):
        """Ink where the middle layers stand more than two robust deviations above the tile's median."""
        return (batch[:, 0, 6:11].mean(axis=1) > 2.0).astype(np.float32)

    kwargs = {"patch_size": 64, "stride": 32, "batch_size": 4}
    clean = ss.predict_tiles(window, np.ones_like(shown), reader, **kwargs)["forward"]
    upstream = ss.predict_tiles(blanked, shown, reader, **kwargs)["forward"]
    measured = ss.predict_tiles(blanked, shown, reader, normalize=ss.measured_normalize, **kwargs)["forward"]
    on = ink & shown
    assert (clean[on] >= 0.5).mean() > 0.95
    distance = ndimage.distance_transform_edt(shown)
    rows = {name: ss.recall_by_distance(image, on, distance, [0, 16, 48]) for name, image in (("upstream", upstream), ("measured", measured))}
    # Within a tile's reach of the blank the upstream statistics lose the ink; away from it they do not.
    assert rows["upstream"][0]["recall"] < 0.2 and rows["upstream"][2]["recall"] > 0.95
    assert all(row["recall"] > 0.95 for row in rows["measured"])
    assert [row["ink_px"] for row in rows["upstream"]] == [row["ink_px"] for row in rows["measured"]]
    assert rows["upstream"][2]["to_px"] is None and rows["upstream"][0]["from_px"] == 0.0


def test_blank_distance_counts_the_raster_border_as_blank() -> None:
    fed = np.ones((5, 7), dtype=bool)
    fed[2, 3] = False
    distance = ss.blank_distance(fed)
    assert distance[2, 3] == 0 and distance[2, 4] == 1 and distance[0, 0] == 1 and distance[2, 0] == 1
    assert distance.dtype == np.float32
