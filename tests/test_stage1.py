"""Stage 1 sealed config, HerculeX unit arithmetic, reference pre-checks, scoring and acceptance."""

from __future__ import annotations

import copy
import itertools
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
from synthetic import CENTRE, array_volume, cylinder_mesh, radial_volume

from vesuvius_lab import benchmark, stage1, tifxyz
from vesuvius_lab import ct_sampling as cs

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v1"


@pytest.fixture(scope="module")
def manifest():
    return benchmark.load_json_strict(STAGE_DIR / "manifest.json")


def changed(manifest, path, value):
    out = copy.deepcopy(manifest)
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


# ---------------------------------------------------------------- HerculeX unit arithmetic


def test_unit_plan_reproduces_the_handoff_unit_and_the_wrong_default_band():
    plan = stage1.unit_plan(10487, 12, 8)  # PHerc0139 20250728140407 at level 1
    assert len(plan) == 8 and plan[1] == (11, 23, 184, 360)
    first, last, low, high = plan[1]
    assert (first * 256, last * 256) == (2816, 5888)  # native z fetched
    assert (low * 16, high * 16) == (2944, 5760)  # native z owned
    band = stage1.default_band(10487, 12)
    assert band == (35, 47) and (band[0] * 256, band[1] * 256) == (8960, 12032)
    # consecutive units share one brick row and their owned planes abut
    assert all(a[1] - 1 == b[0] and a[3] == b[2] for a, b in itertools.pairwise(plan))
    assert plan[0][2] == 2 and plan[-1][3] == -(-10487 // 8) - 2


def test_committed_manifest_is_internally_consistent(manifest):
    stage1.validate_manifest(manifest)
    assert stage1.air_gap_half_span(manifest) == 9  # 8 layers either side of the centre + 1 guard
    assert manifest["sampling"]["depth_shifts_vox"] == [0.0]  # the single Sprint 2 window
    crop = manifest["reference"]["crop"]
    assert (crop["supervised_px"], crop["supervised_ink_px"]) == (450144, 220227)
    assert manifest["herculex"]["commit"] == "9f59e9669a2273e3bed6bbc39b519604f2a675b3"
    assert manifest["ct"]["volume_id"] == "20250728140407" and manifest["ct"]["volume_id"] not in manifest["ct"]["other_volumes_of_this_scroll"]
    assert manifest["inference"]["models"] == ["argus_v3_ik_clean", "argus_v3", "reader_v3"]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("herculex", "work_unit", "rows"), [35, 47], "not a unit HerculeX would cut"),
        (("herculex", "work_unit", "rows"), [10, 22], "not a unit HerculeX would cut"),
        (("herculex", "work_unit", "name"), "band-0011-0023", "work_unit.name"),
        (("herculex", "work_unit", "cell_planes"), [176, 368], "cell_planes"),
        (("herculex", "work_unit", "fetched_native_z"), [8960, 12032], "fetched_native_z"),
        (("herculex", "work_unit", "owned_native_z"), [2816, 5888], "owned_native_z"),
        (("herculex", "commit"), "9f59e96", "40 lowercase hex"),
        (("herculex", "environment"), {"HERCULEX_UNIT_ROWS": "12", "HERCULEX_OUTPUTS": "/x"}, "may not set"),
        (("herculex", "environment"), {"HERCULEX_UNIT_ROWS": "6"}, "HERCULEX_UNIT_ROWS"),
        (("herculex", "sampling_mesh"), {"cells": 0.0, "reach": 8}, "own sampling settings"),
        (("herculex", "min_free_gib"), {"before_fetch": 10, "before_fit_and_export": 22}, "undercut"),
        (("reference", "crop", "rows"), [768, 7000], "outside the label canvas"),
        (("reference", "crop", "mesh_xyz_bounds"), [[3426, 2283, 2000], [4444, 4031, 5218]], "owned interval"),
        (("reference", "conventions", "pixel"), "corner", "known convention"),
        (("reference", "mesh", "stride"), 16, "label canvas"),
        (("inference", "primary_model"), "ink_9um", "gating_model"),
        (("acceptance", "gating_model"), "reader_v3", "gating_model"),
        (("acceptance", "declared_before_any_candidate_output"), False, "declared before"),
        (("acceptance", "coverage", "supervised_px"), 450000, "supervised_px"),
        (("sampling", "depth_shifts_vox"), [-2.0, 2.0], "including 0"),
        (("sampling", "depth_shifts_vox"), [-1.5, 0.0, 1.5], "whole voxels"),
        (("sampling", "model_depth"), 16, "odd"),
        (("controls", "air_gap", "profile_reach_vox"), 20, "reach is too short"),
        (("blind_review", "panel_px"), 512, "panel_px differ"),
    ],
)
def test_inconsistent_manifests_are_refused(manifest, path, value, message):
    with pytest.raises(stage1.Stage1Error, match=message):
        stage1.validate_manifest(changed(manifest, path, value))


def test_manifest_missing_a_section_is_refused(manifest):
    broken = {key: value for key, value in manifest.items() if key != "acceptance"}
    with pytest.raises(stage1.Stage1Error, match="missing required keys"):
        stage1.validate_manifest(broken)
    with pytest.raises(stage1.Stage1Error, match="JSON object"):
        stage1.validate_manifest([])


# ---------------------------------------------------------------- seal


def test_seal_detects_any_edit_and_refuses_to_refreeze(tmp_path, manifest):
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    shutil.copy(STAGE_DIR / "manifest.json", stage_dir / "manifest.json")
    with pytest.raises(stage1.Stage1Error, match="not sealed"):
        stage1.load_sealed(stage_dir)
    freeze = json.loads(stage1.write_freeze(stage_dir).read_text())
    assert freeze["sealed"]["work_unit"] == "rows-0011-0023" and freeze["sealed"]["gating_model"] == "argus_v3_ik_clean"
    loaded, verified = stage1.load_sealed(stage_dir)
    assert loaded == manifest and verified["freeze_digest"] == freeze["freeze_digest"]
    with pytest.raises(stage1.Stage1Error, match="already exists"):
        stage1.write_freeze(stage_dir)

    # Loosening a tolerance after sealing is caught.
    edited = changed(manifest, ("acceptance", "ink", "min_auc_on_covered"), 0.5)
    (stage_dir / "manifest.json").write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(stage1.Stage1Error, match="differ from a fresh freeze"):
        stage1.load_sealed(stage_dir)
    # Whitespace and line endings are not edits: the seal is over canonical JSON.
    (stage_dir / "manifest.json").write_bytes(json.dumps(manifest, indent=7).replace("\n", "\r\n").encode())
    stage1.load_sealed(stage_dir)
    # A stray non-JSON file in the sealed directory is refused.
    (stage_dir / "notes.txt").write_text("x")
    with pytest.raises((stage1.Stage1Error, benchmark.FreezeError), match=r"only \.json"):
        stage1.load_sealed(stage_dir)


def test_committed_stage_directory_is_sealed():
    loaded, freeze = stage1.load_sealed(STAGE_DIR)
    assert freeze["stage_id"] == loaded["stage_id"] and len(freeze["freeze_digest"]) == 64
    assert freeze["files"] == {"manifest.json": benchmark.canonical_sha256(loaded)}


HISTORICAL_FREEZES = {
    "herculex_pherc0139_w040_v1": "ead9c55073df4632417f40cdc28ee34d23286d1bc449745dd1468cb0b9607caa",
    "herculex_pherc0139_w040_v2": "0506e9f0207aba645ba4fba6f47de1eb5248863c430d025fcad0fbadd52a3ef8",
    "herculex_pherc0139_w040_v3": "6e2a2a01d365a99a12e1442187e4f3c7b55dcf52fd224904b37861115977256a",
    "herculex_pherc0139_w040_v4": "dfe5d234ba6605c122297f960684c27a346c803c0cebf6d3bfdbdfdc23607963",
}
V3_V4_INSTRUCTIONS_SHA256 = "bbf2937da0efa70260d9e608047f9b050d5ec201b6db4601c2064ea3567b5d7d"
V5_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v5"


@pytest.mark.parametrize("name", sorted(HISTORICAL_FREEZES))
def test_historical_seals_still_verify_unchanged(name):
    # The audit baselines are never edited and keep verifying under the current code.
    _, freeze = stage1.load_sealed(REPO_ROOT / "configs" / "stage1" / name)
    assert freeze["freeze_digest"] == HISTORICAL_FREEZES[name]


def v3_manifest():
    return benchmark.load_json_strict(REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v3" / "manifest.json")


def test_v4_seals_exact_footprint_and_preserves_the_v3_pixel_protocol():
    from vesuvius_lab import blind_review

    v3 = v3_manifest()
    v4, freeze = stage1.load_sealed(STAGE_DIR.with_name("herculex_pherc0139_w040_v4"))
    for section in ("herculex", "ct", "reference", "measured_on_reference", "inference", "sampling",
                    "registration", "geometry_audit", "controls", "acceptance"):
        assert v4[section] == v3[section], section
    old = v3["blind_review"]["reader_criteria"]
    new = v4["blind_review"]["reader_criteria"]
    assert {**old, "localization": new["localization"]} == new
    assert {k: v for k, v in old["localization"].items() if k not in ("min_recall_per_area", "min_iou")} == {
        k: v for k, v in new["localization"].items() if k not in ("recall_per_area_gt", "min_iou")
    }
    assert freeze["sealed"]["reader_localization"]["footprint"] == "half_open_display_pixel_centres"
    assert freeze["sealed"]["reader_localization"]["recall_per_area_gt"] == new["localization"]["recall_per_area_gt"]
    # v4 pins the v3 README; v5 replaced it, so the historical seal no longer matches current code
    assert freeze["sealed"]["reader_instructions_sha256"] == V3_V4_INSTRUCTIONS_SHA256 != blind_review.instructions_sha256()
    with pytest.raises(stage1.Stage1Error, match="exact display-pixel footprint"):
        stage1.validate_manifest(changed(v4, ("blind_review", "localization_footprint"), "cells"))


def test_v5_changes_only_the_reader_rule_instructions_custody_and_anchor():
    from vesuvius_lab import blind_review

    v4 = benchmark.load_json_strict(REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v4" / "manifest.json")
    v5, freeze = stage1.load_sealed(V5_DIR)
    assert v5["manifest_format"] == 5 and v5["stage_id"] == "stage1_herculex_pherc0139_w040_v5" == freeze["stage_id"]
    for section in ("herculex", "ct", "reference", "measured_on_reference", "inference", "sampling",
                    "registration", "geometry_audit", "controls", "acceptance"):
        assert v5[section] == v4[section], section
    assert {k: v for k, v in v5["outputs"].items() if k != "custody"} == {k: v for k, v in v4["outputs"].items() if k != "custody"}
    old, new = v4["blind_review"], v5["blind_review"]
    reader_only = {"reader_criteria", "reader_criteria_note", "localization_derivation", "instructions_sha256",
                   "instructions_note", "commit_protocol", "localization_null", "localization_negatives",
                   "external_anchor"}
    assert {k: v for k, v in old.items() if k not in reader_only} == {k: v for k, v in new.items() if k not in reader_only}
    assert {k: v for k, v in old["reader_criteria"].items() if k != "localization"} == {
        k: v for k, v in new["reader_criteria"].items() if k != "localization"}
    assert set(new["reader_criteria"]["localization"]) == stage1.V5_LOCALIZATION_KEYS
    assert new["instructions_sha256"] == blind_review.instructions_sha256() == freeze["sealed"]["reader_instructions_sha256"]
    sealed = freeze["sealed"]["reader_localization"]
    assert sealed["null"] == stage1.V5_NULL and sealed["negatives"] == stage1.V5_NEGATIVES
    assert sealed["max_displacement_p"] == new["reader_criteria"]["localization"]["max_displacement_p"]
    assert freeze["sealed"]["external_anchor_channel"] == new["external_anchor"]["channel"]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("blind_review", "reader_criteria", "localization", "min_iou"), 0.5, "exactly recall, informedness"),
        (("blind_review", "reader_criteria", "localization", "max_displacement_p"), 1.0, "invalid v5"),
        (("blind_review", "reader_criteria", "localization", "min_informedness"), 0.0, "invalid v5"),
        (("blind_review", "localization_null"), "random boxes", "displacement null"),
        (("blind_review", "localization_negatives"), "supervised blank", "presumptive negatives"),
        (("blind_review", "external_anchor"), {"channel": "x"}, "external anchor"),
        (("blind_review", "localization_footprint"), "cells", "exact display-pixel footprint"),
    ],
)
def test_v5_reader_rules_are_validated(path, value, message):
    v5 = benchmark.load_json_strict(V5_DIR / "manifest.json")
    with pytest.raises(stage1.Stage1Error, match=message):
        stage1.validate_manifest(changed(v5, path, value))


V6_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v6"
V5_FREEZE_DIGEST = "fd72172131a0dc71840d5763d71f6d14586f8e0a7881edb4303a2d915503a51a"


def test_the_rejected_v5_seal_still_verifies_unchanged():
    _, freeze = stage1.load_sealed(V5_DIR)
    assert freeze["freeze_digest"] == V5_FREEZE_DIGEST and "scorer" not in freeze["sealed"]["reader_localization"]


def test_v6_changes_only_the_gated_displacement_statistic():
    from vesuvius_lab import blind_review

    v5 = benchmark.load_json_strict(V5_DIR / "manifest.json")
    v6, freeze = stage1.load_sealed(V6_DIR)
    assert v6["manifest_format"] == 6 and v6["stage_id"] == "stage1_herculex_pherc0139_w040_v6" == freeze["stage_id"]
    assert {k: v for k, v in v6.items() if k not in ("stage_id", "manifest_format", "handoff", "blind_review")} == {
        k: v for k, v in v5.items() if k not in ("stage_id", "manifest_format", "handoff", "blind_review")}
    changed_keys = {"localization_scorer", "localization_alignment", "reader_criteria_note", "localization_derivation"}
    old, new = v5["blind_review"], v6["blind_review"]
    assert {k: v for k, v in old.items() if k not in changed_keys} == {k: v for k, v in new.items() if k not in changed_keys}
    assert new["reader_criteria"] == old["reader_criteria"]  # every scalar cutoff and the aggregation unchanged
    assert new["localization_scorer"] == stage1.V6_LOCALIZATION_SCORER == blind_review.ALIGNMENT_SCORER
    assert new["instructions_sha256"] == blind_review.instructions_sha256()
    sealed = freeze["sealed"]["reader_localization"]
    assert sealed["scorer"] == new["localization_scorer"] and sealed["alignment"] == new["localization_alignment"]
    v5_sealed = stage1.load_sealed(V5_DIR)[1]["sealed"]
    assert {k: v for k, v in sealed.items() if k not in ("scorer", "alignment")} == v5_sealed["reader_localization"]
    derivation = new["localization_derivation"]
    assert derivation["v5_rule_derivation"] == old["localization_derivation"]
    assert derivation["provenance_sha256"]["CODEX_DRAFT_REVIEW.md"] == (
        "17fbe84aa1e6a561200b6b3877dc9587c9b383e90e56e1d75bed87130132e1b4")
    blind = derivation["v6_alignment_correction"]["cached_reference"]["blind"]
    assert blind["v4_stripes"]["raw_panel_passes"] == 6 and blind["v4_stripes"]["panel_trials"] == 64
    assert all(row["robust_panel_passes"] <= row["raw_panel_passes"] for row in blind.values())
    assert all(row["known_gates"] == row["candidate_phases"] == 0 for row in blind.values())


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("blind_review", "localization_scorer"), "raw_identity_rank", "translation-robust localization scorer"),
        (("blind_review", "localization_alignment"), {"radius": "4"}, "declares its alignment rule"),
        (("blind_review", "reader_criteria", "localization", "max_displacement_p"), 1.0, "invalid v5 or later"),
        (("blind_review", "external_anchor"), {"channel": "x"}, "external anchor"),
    ],
)
def test_v6_reader_rules_are_validated(path, value, message):
    v6 = benchmark.load_json_strict(V6_DIR / "manifest.json")
    with pytest.raises(stage1.Stage1Error, match=message):
        stage1.validate_manifest(changed(v6, path, value))
    v5 = benchmark.load_json_strict(V5_DIR / "manifest.json")
    with pytest.raises(stage1.Stage1Error, match="only v6 and later"):
        stage1.validate_manifest(changed(v5, ("blind_review", "localization_scorer"), stage1.V6_LOCALIZATION_SCORER))


def test_v3_seal_pins_the_reader_rule_and_instructions():
    from vesuvius_lab import blind_review

    loaded, freeze = stage1.load_sealed(REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v3")
    assert loaded["manifest_format"] == 3 and loaded["stage_id"] == freeze["stage_id"]
    sealed = freeze["sealed"]["reader_localization"]
    assert sealed["min_recall_per_area"] == 2.5 and "min_enrichment" not in sealed
    assert sealed["aggregation"]["tolerated_failures"] == 1 and sealed["aggregation"]["strict_area_cap"] is True
    assert freeze["sealed"]["reader_instructions_sha256"] == V3_V4_INSTRUCTIONS_SHA256 != blind_review.instructions_sha256()
    # Every pixel-level input, setting and tolerance is that of v2.
    v2 = benchmark.load_json_strict(REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v2" / "manifest.json")
    for section in ("herculex", "ct", "reference", "measured_on_reference", "inference", "sampling",
                    "registration", "geometry_audit"):
        assert loaded[section] == v2[section], section
    for section in ("reference_parity", "reference_render", "candidate_calibration", "same_winding", "coverage",
                    "ink", "false_positive"):
        assert loaded["acceptance"][section] == v2["acceptance"][section], section
    for section in ("panel_px", "known_text_positive", "blank_papyrus", "air_gap", "reverse_depth"):
        assert loaded["controls"][section] == v2["controls"][section], section
    selection = {k: v for k, v in loaded["controls"]["window_selection"].items() if k not in ("masked_windows", "masked_known_text_donor")}
    assert selection == {k: v for k, v in v2["controls"]["window_selection"].items() if k != "masked_windows"}


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("blind_review", "reader_criteria", "localization", "min_recall_per_area"), 2.0, "one over the area cap"),
        (("blind_review", "reader_criteria", "localization", "min_enrichment"), 1.25, "exactly recall"),
        (("blind_review", "reader_criteria", "localization_aggregation", "tolerated_failures"), 2, "aggregation"),
        (("blind_review", "reader_criteria", "localization_aggregation", "strict_area_cap"), False, "aggregation"),
        (("blind_review", "reader_criteria", "localization_aggregation", "share_numerator"), 4, "aggregation"),
        (("controls", "window_selection", "masked_known_text_donor", "min_shown_supervised_ink_px"), 0, "donor guard"),
        (("blind_review", "instructions_sha256"), "x", "instructions_sha256"),
    ],
)
def test_v3_reader_rules_are_validated(path, value, message):
    with pytest.raises(stage1.Stage1Error, match=message):
        stage1.validate_manifest(changed(v3_manifest(), path, value))


def test_code_digests_cover_stage_and_parity_bound_files():
    digests = stage1.code_file_digests(REPO_ROOT)
    assert set(digests) == set(stage1.STAGE1_CODE_FILES) | set(benchmark.REQUIRED_CODE_FILES)
    assert len(digests) == 18 and all(len(v) == 64 for v in digests.values())
    # the seven files the hardware parity receipt binds are hashed exactly as that receipt hashes them
    assert {k: digests[k] for k in benchmark.REQUIRED_CODE_FILES} == benchmark.code_file_digests(REPO_ROOT)


def test_parity_bound_files_are_untouched_by_this_branch():
    """The Sprint 2 parity receipt binds these digests (measured at 295dc4e). Changing any of the
    seven files would silently void it for Stage 1."""
    recorded = {
        "src/vesuvius_lab/benchmark.py": "f1d39916eb8751b88660a46f5675c9ff5b56beef01863d06a0f2acf91e34cfaa",
        "src/vesuvius_lab/catalog.py": "607be247abca10f9cb8d59ba1f737f411c80cbc87b41a79a5b553a33204252bf",
        "src/vesuvius_lab/flat_inference.py": "e0c704d0cf15b877cc9b064bc8b22d3f3748aa552370239736003f6296452353",
        "src/vesuvius_lab/metrics.py": "ab176ae51a8a6d7b4af60df0e45da7f33ecd030f0511561864089f8d400db4a9",
        "src/vesuvius_lab/storage.py": "0e6f70f42a744715c99553d0f71063a0fcdc2ad8d966f3a3cd91fc4f58c99e9c",
        "scripts/colab_blackwell_baseline.py": "d10ff0fb8cf9e414283ff8ddbf63671483d8f91de0aff93c42cc4101e7fb9ee2",
        "scripts/colab_villa_parity_check.py": "852d5ee8aedd4bfc5bb9c155bbc95587d50baa62f1101410d277ffd8f7699c87",
    }
    assert benchmark.code_file_digests(REPO_ROOT) == recorded


# ---------------------------------------------------------------- sampling helpers


def test_stack_offsets_hold_every_shifted_window():
    offsets, starts = stage1.stack_offsets(0.5, 17, [-2.0, 0.0, 2.0])
    assert offsets == [k - 9.5 for k in range(21)] and starts == [0, 2, 4]
    # the unshifted window is exactly the published one: layers 6..22 at k - 13.5
    assert offsets[starts[1] : starts[1] + 17] == [k - 13.5 for k in range(6, 23)]
    assert stage1.stack_offsets(3.0, 17, [0.0]) == ([k - 5.0 for k in range(17)], [0])
    with pytest.raises(stage1.Stage1Error):
        stage1.stack_offsets(0.0, 16, [0.0])
    with pytest.raises(stage1.Stage1Error):
        stage1.stack_offsets(0.0, 17, [0.5])


def test_tiles_and_padding():
    assert stage1.panel_tiles((2048, 2048), 1024) == [(0, 0), (0, 1024), (1024, 0), (1024, 1024)]
    assert stage1.panel_tiles((1500, 1024), 1024) == [(0, 0)]
    # Fitted panels: whole tiles on a centred grid, so none overhangs the region or overlaps another.
    assert stage1.tiles_inside((2048, 2048), 1024) == [(0, 0), (0, 1024), (1024, 0), (1024, 1024)]
    assert stage1.tiles_inside((2432, 2289), 1024) == [(192, 120), (192, 1144), (1216, 120), (1216, 1144)]
    assert stage1.tiles_inside((1500, 1024), 1024) == [(238, 0)]
    for y, x in stage1.tiles_inside((2289, 3100), 1024):
        assert 0 <= y and y + 1024 <= 2289 and 0 <= x and x + 1024 <= 3100
    # only a region shorter than one panel gets a tile that overhangs it
    assert stage1.tiles_inside((700, 2100), 1024) == [(0, 26), (0, 1050)]
    image = np.arange(12, dtype=np.float32).reshape(3, 4)
    tile = stage1.extract_tile(image, 1, 2, 4, -1.0)
    assert tile.shape == (4, 4) and tile[:2, :2].tolist() == [[6, 7], [10, 11]] and (tile[2:] == -1).all()
    stacked = stage1.extract_tile(np.ones((3, 3, 4), dtype=bool), 0, 0, 5, False)
    assert stacked.shape == (3, 5, 5) and stacked[:, :3, :4].all() and not stacked[:, 3:].any()


def test_canvas_validity_stops_at_the_last_node_and_at_holes():
    mesh = cylinder_mesh(200.0, 20, 5, 6)  # canvas would be 100 x 120, nodes end at 80 and 100
    assert stage1.render_limits(mesh, (100, 120), "center") == (80, 100)
    assert stage1.render_limits(mesh, (100, 120), "node") == (81, 101)
    valid = stage1.canvas_validity(mesh, (100, 120), "center")
    assert valid[:80, :100].all() and not valid[80:].any() and not valid[:, 100:].any()
    holed = mesh.valid.copy()
    holed[2, 2] = False
    from synthetic import make_mesh

    valid = stage1.canvas_validity(make_mesh(mesh.xyz, 20, valid=holed), (100, 120), "center")
    assert not valid[20:59, 20:59].any() and valid[:19, :19].all()


def test_inward_statistics_orient_a_piece_by_the_scan_axis():
    mesh = cylinder_mesh(200.0, 16, 5, 8)
    kwargs = {"pixel_convention": "node"}
    patch = tifxyz.pixel_surface(mesh, (0, 60), (0, 100), normal_convention="row_cross_col", **kwargs)
    facing = stage1.inward_statistics(patch.points, patch.normals, patch.valid, CENTRE)
    assert facing["sign"] == 1 and facing["share_inward"] == 1.0 and facing["mean_cosine"] > 0.999
    flipped = tifxyz.pixel_surface(mesh, (0, 60), (0, 100), normal_convention="col_cross_row", **kwargs)
    assert stage1.inward_statistics(flipped.points, flipped.normals, flipped.valid, CENTRE)["sign"] == -1
    empty = stage1.inward_statistics(patch.points, patch.normals, np.zeros_like(patch.valid), CENTRE)
    assert empty == {"pixels": 0, "share_inward": None, "mean_cosine": None, "sign": 0}
    assert stage1.volume_centre_xy((20974, 6621, 6621)) == (3310.0, 3310.0)


# ---------------------------------------------------------------- reference pre-check


def reference_setup(*, stack_convention="center", stack_normal="row_cross_col"):
    """A synthetic reference: one winding, textured CT, and a 'published' stack made from it."""
    rng = np.random.default_rng(7)
    base = radial_volume((200, 600, 600), sheets=(202.0, 180.0), half_thickness=3.0).astype(np.float64)
    ct_array = np.clip(base + rng.normal(0, 12, size=base.shape), 0, 255).astype(np.uint8)
    ct = array_volume(ct_array, chunks=(64, 64, 64), max_cached_chunks=4096)
    mesh = cylinder_mesh(200.0, 20, 9, 14, z0=10.0, theta0=0.1)
    layers, canvas = 28, (180, 280)
    rows, cols = stage1.render_limits(mesh, canvas, stack_convention)
    patch = tifxyz.pixel_surface(mesh, (0, rows), (0, cols), normal_convention=stack_normal, pixel_convention=stack_convention)
    published = np.zeros((layers, *canvas), dtype=np.uint8)
    published[:, :rows, :cols] = cs.sample_layers(ct, patch.points, patch.normals, patch.valid, np.arange(layers) - 13.5, tile=64)
    stack = array_volume(published, chunks=(28, 64, 64), max_cached_chunks=4096)
    manifest = {
        "reference": {
            "conventions": {"pixel": "center", "normal": "row_cross_col", "normal_sign": 1},
            "crop": {"rows": [20, 160], "cols": [40, 240]},
            "surface_stack": {"shape_zyx": [layers, *canvas]},
        },
        "sampling": {"candidate": {"depth_alignment": {"survey_offsets_vox": [-15, 15]}}},
        "acceptance": {
            "reference_parity": {
                "patches": 4, "patch_vertices": 3,
                "handoff_vertex_check": {"layers": [13, 14], "offsets_vox": [-0.5, 0.5], "min_matching_r": 0.97, "min_margin_over_reversed": 0.15},
                "exact_convention_check": {"min_forward_r": 0.995, "max_reversed_r": 0.5, "max_mean_abs_diff_gray": 2.0},
                "face_lattice_px": 16, "face_position_vox": {"expected": 1.0, "tolerance": 1.0},
                "orientation_rule_min_share_inward": 0.95,
            }
        },
    }
    return mesh, ct, stack, manifest


def test_reference_checks_pass_when_conventions_match():
    mesh, ct, stack, manifest = reference_setup()
    measured = stage1.reference_checks(mesh, ct, stack, manifest)
    exact, vertex = measured["exact_convention_check"], measured["handoff_vertex_check"]
    assert exact["forward_r"] > 0.9999 and exact["mean_abs_diff_gray"] < 0.01 and exact["reversed_r"] < 0.5
    assert vertex["vertices"] == 4 * 9 and vertex["matching_r"] > vertex["reversed_r"]
    # the sheet spans radius 199..205 and the mesh is at 200: towards the axis it ends about a voxel in
    assert measured["face_fall"]["fall_offset_vox"] in (0.0, 1.0) and 0.3 < measured["face_fall"]["face_position_vox"] < 1.7
    assert measured["face_fall"]["columns"] == 9 * 12  # an even 16-px lattice over the whole 140 x 200 crop
    assert measured["orientation_rule_on_reference"]["sign"] == 1
    assert len(measured["patch_origin_nodes"]) == 4


@pytest.mark.parametrize(
    ("setup", "failing"),
    [
        ({"stack_normal": "col_cross_row"}, {"reference_exact_forward", "reference_exact_reversed"}),  # layer order flipped
        ({"stack_convention": "node"}, {"reference_exact_forward"}),  # half-pixel convention error
    ],
)
def test_reference_checks_catch_convention_errors(setup, failing):
    mesh, ct, stack, manifest = reference_setup(**setup)
    manifest["acceptance"]["reference_parity"]["face_position_vox"] = {"expected": 0.5, "tolerance": 9.0}
    measured = stage1.reference_checks(mesh, ct, stack, manifest)
    criteria = stage1.evaluate_reference(manifest["acceptance"]["reference_parity"], measured)
    failed = {c["criterion"] for c in criteria if c["passed"] is not True}
    assert failing <= failed


def test_evaluate_reference_applies_each_declared_tolerance(manifest):
    parity = manifest["acceptance"]["reference_parity"]
    measured = {
        "handoff_vertex_check": {"matching_r": 0.986, "reversed_r": 0.739},
        "exact_convention_check": {"forward_r": 0.9999, "reversed_r": 0.043, "mean_abs_diff_gray": 0.51},
        "face_fall": {"fall_offset_vox": 1.0, "face_position_vox": 1.38},
        "orientation_rule_on_reference": {"share_inward": 0.998, "sign": 1},
    }
    assert all(c["passed"] for c in stage1.evaluate_reference(parity, measured))  # the values measured on 2026-11-22

    def failed(**changes):
        probe = copy.deepcopy(measured)
        for section, values in changes.items():
            probe[section].update(values)
        return [c["criterion"] for c in stage1.evaluate_reference(parity, probe) if c["passed"] is not True]

    assert failed(handoff_vertex_check={"matching_r": 0.764, "reversed_r": 0.991}) == [
        "reference_vertex_matching_order", "reference_vertex_order_margin",
    ]
    assert failed(exact_convention_check={"forward_r": 0.988}) == ["reference_exact_forward"]
    assert failed(exact_convention_check={"mean_abs_diff_gray": 4.24}) == ["reference_exact_gray_difference"]
    assert failed(face_fall={"face_position_vox": 1.9}) == ["reference_face_position"]
    assert failed(face_fall={"face_position_vox": 0.9}) == []
    assert failed(orientation_rule_on_reference={"sign": -1}) == ["orientation_rule_on_reference"]
    assert failed(handoff_vertex_check={"matching_r": None}) == [
        "reference_vertex_matching_order", "reference_vertex_order_margin",
    ]


def test_patch_origins_are_a_fixed_rule_inside_the_crop(manifest):
    origins = stage1.patch_origins(manifest["reference"]["crop"], 20, 9, 5)
    assert origins == [(56, 81), (56, 113), (56, 145), (88, 81), (88, 113), (88, 145), (119, 81), (119, 113), (119, 145)]
    for i, j in origins:  # every 5x5 vertex block lies inside rows 768..2816, cols 1280..3328
        assert 768 <= i * 20 and (i + 5) * 20 <= 2816 and 1280 <= j * 20 and (j + 5) * 20 <= 3328
    with pytest.raises(stage1.Stage1Error, match="square number"):
        stage1.patch_origins(manifest["reference"]["crop"], 20, 6, 5)
    with pytest.raises(stage1.Stage1Error, match="too small"):
        stage1.patch_origins({"rows": [0, 60], "cols": [0, 60]}, 20, 4, 5)


# ---------------------------------------------------------------- scoring and acceptance


def scoring_case():
    rng = np.random.default_rng(3)
    supervised = np.zeros((100, 100), dtype=bool)
    supervised[10:90, 10:90] = True
    ink = np.zeros((100, 100), dtype=bool)
    ink[10:50, 10:90] = True
    ink[0:5] = True  # labelled ink outside the supervision mask is never scored
    reference = np.where(ink, 0.8, 0.2) + rng.normal(0, 0.05, size=ink.shape)
    candidate = np.where(ink, 0.7, 0.3) + rng.normal(0, 0.2, size=ink.shape)
    covered = np.zeros((100, 100), dtype=bool)
    covered[:, :50] = True
    return {"reference_probability": reference, "candidate_probability": candidate, "covered": covered,
            "ink": ink, "supervised": supervised, "threshold": 0.5}


def test_score_crop_reports_coverage_beside_every_covered_score():
    case = scoring_case()
    scores = stage1.score_crop(**case)
    assert scores["supervised_px"] == 6400 and scores["supervised_ink_px"] == 3200
    assert scores["reference"]["auc"] > 0.999 and scores["reference"]["blank_fraction_at_or_above_threshold"] < 0.01
    cand = scores["candidate"]
    assert cand["covered_supervised_px"] == 3200 and cand["missing_supervised_px"] == 3200
    assert cand["supervised_coverage"] == 0.5 and cand["covered_supervised_ink_px"] == 1600
    assert 0.85 < cand["auc_on_covered"] < 0.95 and cand["reference_auc_on_same_pixels"] > 0.999
    assert cand["auc_drop_vs_reference_on_same_pixels"] == pytest.approx(cand["reference_auc_on_same_pixels"] - cand["auc_on_covered"])
    # Half the ink is not covered at all, so whole-crop recall is at most half the covered recall.
    assert cand["ink_recall_whole_crop"] == pytest.approx(cand["ink_recall_on_covered"] / 2)
    assert 0.1 < cand["blank_fraction_at_or_above_threshold"] < 0.25


def test_a_small_well_fitted_patch_cannot_pass_for_the_crop(manifest):
    case = scoring_case()
    case["candidate_probability"] = case["reference_probability"]  # a perfect render ...
    case["covered"] = np.zeros((100, 100), dtype=bool)
    case["covered"][45:55, 45:55] = True  # ... of 100 of the 6,400 supervised pixels
    scores = stage1.score_crop(**case)
    scores["reference_reverse_auc"] = 0.55
    assert scores["candidate"]["auc_on_covered"] > 0.999 and scores["candidate"]["supervised_coverage"] < 0.02
    rows = stage1.evaluate_model(manifest["acceptance"], "argus_v3_ik_clean", scores, {"cleared_px": 500000, "fraction_at_or_above_threshold": 0.0})
    failed = {c["criterion"] for c in rows if c["passed"] is False}
    assert failed == {"argus_v3_ik_clean:supervised_coverage", "argus_v3_ik_clean:ink_recall_whole_crop"}


def test_score_crop_without_a_fitted_surface_or_coverage():
    case = scoring_case()
    assert stage1.score_crop(**{**case, "candidate_probability": None, "covered": None})["candidate"] is None
    none = stage1.score_crop(**{**case, "covered": np.zeros((100, 100), dtype=bool)})["candidate"]
    assert none["supervised_coverage"] == 0.0 and none["auc_on_covered"] is None and none["ink_recall_whole_crop"] == 0.0


def passing_scores():
    return {
        "reference": {"auc": 0.95, "ink_recall": 0.8, "blank_fraction_at_or_above_threshold": 0.04},
        "reference_reverse_auc": 0.55,
        "candidate": {
            "supervised_coverage": 0.7, "auc_on_covered": 0.9, "auc_drop_vs_reference_on_same_pixels": 0.05,
            "ink_recall_whole_crop": 0.45, "blank_fraction_at_or_above_threshold": 0.1,
        },
    }


def test_evaluate_model_gates_only_the_predeclared_model(manifest):
    air = {"cleared_px": 400000, "fraction_at_or_above_threshold": 0.005}
    gating = stage1.evaluate_model(manifest["acceptance"], "argus_v3_ik_clean", passing_scores(), air)
    other = stage1.evaluate_model(manifest["acceptance"], "reader_v3", passing_scores(), air)
    assert len(gating) == 10 and all(c["passed"] is True and c["gating"] for c in gating)
    assert all(c["passed"] is True and not c["gating"] for c in other)
    assert stage1.summarize(gating + other)["all_gating_criteria_passed"] is True
    # The first three need only the reference mesh's own render; the run applies them before the fit.
    early = stage1.evaluate_reference_render(manifest["acceptance"], "argus_v3_ik_clean", {**passing_scores(), "candidate": None})
    assert early == gating[:3]
    assert [c["criterion"].split(":")[1] for c in early] == [
        "reference_render_auc", "reference_layer_order", "blank_false_positive_reference",
    ]
    low = {"reference": {"auc": 0.84, "ink_recall": 0.8, "blank_fraction_at_or_above_threshold": 0.04}, "reference_reverse_auc": None}
    assert [c["passed"] for c in stage1.evaluate_reference_render(manifest["acceptance"], "argus_v3_ik_clean", low)] == [False, None, True]


@pytest.mark.parametrize(
    ("change", "criterion"),
    [
        ({"reference": {"auc": 0.84}}, "reference_render_auc"),
        ({"reference_reverse_auc": 0.9}, "reference_layer_order"),
        ({"reference": {"blank_fraction_at_or_above_threshold": 0.11}}, "blank_false_positive_reference"),
        ({"candidate": {"supervised_coverage": 0.49}}, "supervised_coverage"),
        ({"candidate": {"auc_on_covered": 0.79}}, "fitted_auc_on_covered"),
        ({"candidate": {"auc_drop_vs_reference_on_same_pixels": 0.11}}, "fitted_auc_drop"),
        ({"candidate": {"ink_recall_whole_crop": 0.24}}, "ink_recall_whole_crop"),
        ({"candidate": {"blank_fraction_at_or_above_threshold": 0.21}}, "blank_false_positive_fitted"),
    ],
)
def test_each_pixel_tolerance_fails_on_its_own(manifest, change, criterion):
    scores = passing_scores()
    for key, value in change.items():
        if isinstance(value, dict):
            scores[key].update(value)
        else:
            scores[key] = value
    rows = stage1.evaluate_model(manifest["acceptance"], "argus_v3_ik_clean", scores, {"cleared_px": 400000, "fraction_at_or_above_threshold": 0.0})
    assert [c["criterion"] for c in rows if c["passed"] is not True] == [f"argus_v3_ik_clean:{criterion}"]


def test_air_gap_control_must_be_large_enough_and_quiet(manifest):
    def air_rows(air):
        rows = stage1.evaluate_model(manifest["acceptance"], "argus_v3_ik_clean", passing_scores(), air)
        return {c["criterion"].split(":")[1]: c["passed"] for c in rows if "air_gap" in c["criterion"]}

    assert air_rows({"cleared_px": 200000, "fraction_at_or_above_threshold": 0.02}) == {"air_gap_cleared_area": True, "air_gap_false_positive": True}
    assert air_rows({"cleared_px": 200000, "fraction_at_or_above_threshold": 0.021})["air_gap_false_positive"] is False
    # Too little verified-clear area: the control is unevaluable, and unevaluable is not a pass.
    small = air_rows({"cleared_px": 199999, "fraction_at_or_above_threshold": 0.0})
    assert small == {"air_gap_cleared_area": False, "air_gap_false_positive": None}
    assert air_rows(None) == {"air_gap_cleared_area": False, "air_gap_false_positive": None}


def test_a_missing_fitted_surface_is_unevaluable_not_passed(manifest):
    scores = {**passing_scores(), "candidate": None}
    rows = stage1.evaluate_model(manifest["acceptance"], "argus_v3_ik_clean", scores, {"cleared_px": 400000, "fraction_at_or_above_threshold": 0.0})
    summary = stage1.summarize(rows)
    assert summary["all_gating_criteria_passed"] is False and len(summary["unevaluable_gating_criteria"]) == 5
    assert stage1.summarize([])["all_gating_criteria_passed"] is False


def test_same_winding_weighs_contributing_pieces_by_nodes(manifest):
    def piece(share, median, nodes, contributes=True):
        return {"contributes": contributes, "winding": {"nodes": nodes, "share_within_tolerance": share, "median_offset_vox": median}}

    good = stage1.evaluate_winding(manifest["acceptance"], [piece(0.99, -1.5, 800), piece(0.97, -2.0, 200), piece(0.2, 30.0, 500, False)])
    assert [c["passed"] for c in good] == [True, True] and good[0]["value"] == pytest.approx(0.986)
    switching = stage1.evaluate_winding(manifest["acceptance"], [piece(0.99, -1.5, 800), piece(0.5, -2.0, 800)])
    assert [c["passed"] for c in switching] == [False, True]
    offset = stage1.evaluate_winding(manifest["acceptance"], [piece(0.99, -5.5, 800)])
    assert [c["passed"] for c in offset] == [True, False]
    none = stage1.evaluate_winding(manifest["acceptance"], [piece(0.99, -1.5, 800, False)])
    assert [c["passed"] for c in none] == [None, None]


# ---------------------------------------------------------------- archives


def test_zip_in_parts_respects_the_fat32_part_limit(tmp_path):
    source = tmp_path / "run"
    (source / "a").mkdir(parents=True)
    for name, size in (("a/1.bin", 600), ("a/2.bin", 600), ("b.bin", 300), ("c.bin", 50)):
        (source / name).write_bytes(bytes([len(name)]) * size)
    parts = stage1.zip_in_parts(source, tmp_path / "out" / "run", 1000)
    assert [p.name for p in parts] == ["run.part01.zip", "run.part02.zip", "run.part03.zip"]
    restored = {}
    for part in parts:
        assert part.stat().st_size < 1400
        with zipfile.ZipFile(part) as archive:
            restored.update({name: archive.read(name) for name in archive.namelist()})
    assert sorted(restored) == ["a/1.bin", "a/2.bin", "b.bin", "c.bin"]
    assert restored["a/2.bin"] == (source / "a" / "2.bin").read_bytes()
    with pytest.raises(stage1.Stage1Error, match="does not fit one archive part"):
        stage1.zip_in_parts(source, tmp_path / "out" / "small", 500)


def test_reports_are_always_writable_as_strict_json(tmp_path):
    payload = {
        "count": np.int64(3), "share": np.float32(0.5), "flag": np.bool_(True), "grid": np.arange(4).reshape(2, 2),
        "where": tmp_path / "x", "pair": (1, 2), "missing": None, 7: "integer key",
        "upstream": {"jitter": float("nan"), "span": float("inf"), "low": -float("inf")},
    }
    out = stage1.write_json(tmp_path / "deep" / "report.json", payload)
    text = out.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    loaded = benchmark.load_json_strict(out)  # the strict loader refuses NaN tokens and duplicate keys
    assert loaded["count"] == 3 and loaded["share"] == 0.5 and loaded["flag"] is True and loaded["grid"] == [[0, 1], [2, 3]]
    assert loaded["upstream"] == {"jitter": "nan", "span": "inf", "low": "-inf"} and loaded["7"] == "integer key"
    assert loaded["pair"] == [1, 2] and loaded["missing"] is None and loaded["where"] == str(tmp_path / "x")
