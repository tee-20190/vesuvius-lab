"""Blinded bundle isolation and strict 1-to-1 verdict validation before key unseal."""

from __future__ import annotations

import copy
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import blind_review as br
from vesuvius_lab import cli, stage1

STAGE_DIR = (
    Path(__file__).resolve().parents[1] / "configs" / "stage1" / "herculex_pherc0139_w040_v4"
)

CRITERIA = {
    "text_score_min": 2,
    "positive_min_share_text": 0.5,
    "air_gap_max_share_text": 0.0,
    "blank_max_share_text": 0.0,
    "candidate_min_share_text": 0.5,
    "candidate_min_median_ink_recall": 0.5,
}
TYPES = ["candidate", "candidate", "known_text_positive", "blank_papyrus", "air_gap", "air_gap"]


def pixels_with_ink_top_left():
    ink = np.zeros((64, 64), dtype=bool)
    ink[4:20, 4:28] = True
    blank = np.zeros((64, 64), dtype=bool)
    blank[40:60, 40:60] = True
    return br.encode_label_pixels(ink, blank)


MANIFEST, FREEZE = stage1.load_sealed(STAGE_DIR)
BINDING = {k: FREEZE[k] for k in ("stage_id", "freeze_digest")}
PRIMARY = MANIFEST["inference"]["primary_model"]


def pixel_evidence(folder, written, commitment, signer):
    score = {
        "reference": {"auc": 0.96, "blank_fraction_at_or_above_threshold": 0.0},
        "reference_reverse_auc": 0.5,
        "candidate": {
            "supervised_coverage": 0.75,
            "auc_on_covered": 0.92,
            "auc_drop_vs_reference_on_same_pixels": 0.04,
            "ink_recall_whole_crop": 0.6,
            "blank_fraction_at_or_above_threshold": 0.03,
        },
    }
    ref = {
        "handoff_vertex_check": {"matching_r": 0.99, "reversed_r": 0.73},
        "exact_convention_check": {
            "forward_r": 0.998,
            "reversed_r": 0.0,
            "mean_abs_diff_gray": 1.0,
        },
        "face_fall": {"face_position_vox": 1.38},
        "orientation_rule_on_reference": {"share_inward": 1.0, "sign": 1},
    }
    wind = {
        "contributes": True,
        "calibration": {"evaluable": True},
        "winding": {
            "nodes": 10,
            "share_within_tolerance": 1.0,
            "median_offset_vox": 0.0,
            "tested_fitted_nodes": 10,
            "consistent_fitted_nodes": 10,
        },
    }
    models = MANIFEST["inference"]["models"]
    air = {"cleared_px": 220000, "fraction_at_or_above_threshold": 0.01}
    metrics = {
        **BINDING,
        "run_id": "run",
        "reference_precheck": ref,
        "pieces": [wind],
        "scores": dict.fromkeys(models, score),
        "air_gap": {"pooled": dict.fromkeys(models, air)},
    }
    path = stage1.write_json(folder / "metrics.json", metrics)
    payload = {
        **BINDING,
        "run_id": "run",
        "expected_freeze_digest": FREEZE["freeze_digest"],
        "repo_head": "a" * 40,
        "expected_commit": "a" * 40,
        "metrics_sha256": br.sha256_file(path),
        "seal_verified_before_any_candidate_output": True,
        "blinded_bundle": {
            "bundle_sha256": written["sha256"],
            "key_sha256": commitment["key_sha256"],
        },
        "acceptance": {
            "all_gating_criteria_passed": True,
            "failed_gating_criteria": [],
            "unevaluable_gating_criteria": [],
        },
    }
    return stage1.write_json(folder / "run_receipt.json", stage1.sign_artifact(payload, signer))


@pytest.fixture
def bundle(tmp_path):
    rng = np.random.default_rng(0)
    ids = [f"{i:016x}" for i in (11, 7, 300, 42, 5, 9001)]
    panels = [(pid, rng.integers(0, 255, size=(64, 64), dtype=np.uint8)) for pid in ids]
    path = tmp_path / "run_blinded_review.zip"
    signer = tmp_path / "run_decision_signer.key"
    public = stage1.create_run_signer(signer)
    written = br.write_bundle(
        path, panels, bundle_id="run", pixel_size_um=9.362, binding=BINDING, public_key=public
    )
    entries = [
        {
            "panel_id": pid,
            "panel_type": kind,
            "model": PRIMARY,
            "label_pixels": pixels_with_ink_top_left()
            if kind in ("candidate", "known_text_positive")
            else None,
        }
        for pid, kind in zip(ids, TYPES)
    ]
    key_path, commitment_path = tmp_path / "run" / "blinded_key.json", tmp_path / "run_blinded_commitment.json"
    commit = br.write_key(
        key_path,
        commitment_path,
        bundle=written,
        entries=entries,
        extra={**BINDING, "run_id": "run"},
    )
    pixel = pixel_evidence(key_path.parent, written, commit, signer)
    return {
        "pixel": pixel,
        "signer": signer,
        "public": public,
        "path": path,
        "ids": ids,
        "sha256": written["sha256"],
        "panels": panels,
        "key": key_path,
        "commitment": commitment_path,
        "dir": tmp_path,
    }


def good_verdict(bundle):
    scores = dict(zip(bundle["ids"], [3, 2, 3, 0, 0, 0]))
    return {
        "bundle_sha256": bundle["sha256"],
        "independent": True,
        "stage_binding_sha256": br.canonical_sha256(BINDING),
        "reviewer": "reader-b",
        "panels": [
            {
                "panel_id": pid,
                "score": score,
                "stroke_regions_norm_xyxy": [[0.05, 0.05, 0.45, 0.32]] if score else [],
                "notes": "",
            }
            for pid, score in scores.items()
        ],
    }


def write(bundle, verdict, name="verdict.json"):
    path = bundle["dir"] / name
    path.write_text(json.dumps(verdict), encoding="utf-8")
    return path


def problems_of(bundle, verdict):
    with pytest.raises(br.VerdictError) as caught:
        br.validate_verdict(bundle["path"], write(bundle, verdict))
    return caught.value.problems


def test_render_panel_uses_one_fixed_mapping_and_background():
    probability = np.array([[0.0, 0.5, 1.0], [2.0, -1.0, np.nan]])
    shown = np.array([[True, True, True], [True, True, False]])
    image = br.render_panel(probability, shown, low=0.0, high=1.0, background=127)
    assert image.tolist() == [[0, 128, 255], [255, 0, 127]]
    with pytest.raises(ValueError, match="non-finite"):
        br.render_panel(probability, np.ones((2, 3), dtype=bool), low=0.0, high=1.0, background=127)
    with pytest.raises(ValueError, match="high > low"):
        br.render_panel(probability, shown, low=1.0, high=1.0, background=127)


def test_bundle_holds_only_panels_manifest_and_instructions(bundle):
    with zipfile.ZipFile(bundle["path"]) as archive:
        names = sorted(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
        everything = b"".join(archive.read(name) for name in names)
    assert names == sorted(["README.txt", "manifest.json", *(f"panels/{pid}.png" for pid in bundle["ids"])])
    assert [p["panel_id"] for p in manifest["panels"]] == sorted(bundle["ids"])
    assert manifest["panel_size_px"] == [64, 64] and manifest["panel_count"] == 6
    # nothing that identifies a panel's kind, model or source is inside the reader's zip
    for leak in (b"candidate", b"air_gap", b"blank_papyrus", b"known_text", b"argus", b"reader_v3", b"w040"):
        assert leak not in everything
    assert set(manifest) == {
        "format",
        "version",
        "bundle_id",
        "panel_size_px",
        "pixel_size_um",
        "panel_count",
        "panels",
        "verdict_panel_keys",
        "scores",
        "stage_binding_sha256",
        "decision_public_key",
        "instructions_sha256",
    }
    with zipfile.ZipFile(bundle["path"]) as archive:
        readme = archive.read("README.txt")
    assert manifest["version"] == 3 and readme == br.INSTRUCTIONS.encode("utf-8")
    assert manifest["instructions_sha256"] == br.instructions_sha256() == MANIFEST["blind_review"]["instructions_sha256"]


def test_reader_instructions_ask_for_tight_boxes_and_name_nothing_about_the_stage():
    text = br.INSTRUCTIONS
    assert "Keep the boxes tight" in text and "one loose box around most of the panel" in text
    assert "checked for format without committing it" in text and "declared roster" in text
    for leak in ("w040", "PHerc", "0139", "Herculaneum", "segment", "crop", "known", "control", "air", "candidate"):
        assert leak.lower() not in text.lower(), leak


def test_a_readme_other_than_the_pinned_instructions_is_refused(bundle, tmp_path, monkeypatch):
    target = tmp_path / "edited.zip"
    with zipfile.ZipFile(bundle["path"]) as source, zipfile.ZipFile(target, "w") as out:
        for name in source.namelist():
            data = source.read(name)
            out.writestr(name, data + b"\nBox the whole panel." if name == "README.txt" else data)
    with pytest.raises(br.VerdictError, match="instructions hash"):
        br.read_bundle(target)
    # A self-consistent bundle written with other instructions is refused at unsealing.
    monkeypatch.setattr(br, "INSTRUCTIONS", br.INSTRUCTIONS + "\nDraw one large box.\n")
    other = br.write_bundle(
        tmp_path / "other.zip", bundle["panels"], bundle_id="run", pixel_size_um=9.362, binding=BINDING,
        public_key=bundle["public"],
    )
    assert br.read_bundle(tmp_path / "other.zip")["manifest"]["instructions_sha256"] != MANIFEST["blind_review"]["instructions_sha256"]
    bundle["path"] = tmp_path / "other.zip"
    bundle["sha256"] = other["sha256"]
    with pytest.raises(br.VerdictError, match="instructions are not the sealed ones"):
        decide(bundle, [tmp_path / "unused-a.json", tmp_path / "unused-b.json"])


def test_bundle_is_a_function_of_its_panels(bundle, tmp_path):
    again = br.write_bundle(
        tmp_path / "again.zip",
        list(reversed(bundle["panels"])),
        bundle_id="run",
        pixel_size_um=9.362,
        binding=BINDING,
        public_key=bundle["public"],
    )
    assert again["sha256"] == bundle["sha256"]


def test_write_bundle_rejects_mixed_sizes_and_repeated_ids(tmp_path):
    a, b = np.zeros((8, 8), dtype=np.uint8), np.zeros((8, 9), dtype=np.uint8)
    with pytest.raises(ValueError, match="share one shape"):
        br.write_bundle(
            tmp_path / "x.zip",
            [("a", a), ("b", b)],
            bundle_id="r",
            pixel_size_um=1.0,
            binding=BINDING,
            public_key="a" * 64,
        )
    with pytest.raises(ValueError, match="unique"):
        br.write_bundle(
            tmp_path / "x.zip",
            [("a", a), ("a", a)],
            bundle_id="r",
            pixel_size_um=1.0,
            binding=BINDING,
            public_key="a" * 64,
        )
    with pytest.raises(ValueError, match="at least one"):
        br.write_bundle(
            tmp_path / "x.zip",
            [],
            bundle_id="r",
            pixel_size_um=1.0,
            binding=BINDING,
            public_key="a" * 64,
        )


def test_key_must_cover_exactly_the_bundle_and_is_committed(bundle):
    commitment = json.loads(bundle["commitment"].read_text())
    assert commitment["bundle_sha256"] == bundle["sha256"] and commitment["panel_count"] == 6
    assert commitment["key_sha256"] == br.sha256_file(bundle["key"])
    assert commitment["decision_public_key"] == bundle["public"]
    written = br.read_bundle(bundle["path"])
    entries = [{"panel_id": pid, "panel_type": "candidate"} for pid in bundle["ids"]]
    with pytest.raises(ValueError, match="exactly the bundle"):
        br.write_key(bundle["dir"] / "k.json", bundle["dir"] / "c.json", bundle=written, entries=entries[:-1])
    entries[0]["panel_type"] = "mystery"
    with pytest.raises(ValueError, match="unknown panel_type"):
        br.write_key(bundle["dir"] / "k.json", bundle["dir"] / "c.json", bundle=written, entries=entries)


def test_a_complete_verdict_validates_and_yields_a_receipt(bundle):
    path = write(bundle, good_verdict(bundle))
    receipt = br.validate_verdict(bundle["path"], path)
    assert receipt["validated"] is True and receipt["panel_count"] == 6
    assert receipt["bundle_sha256"] == bundle["sha256"] and receipt["reviewer"] == "reader-b"
    assert receipt["verdict_sha256"] == br.sha256_file(path)


def test_every_panel_must_be_scored_exactly_once(bundle):
    missing = good_verdict(bundle)
    dropped = missing["panels"].pop()
    assert any("1 panel(s) have no verdict" in p and dropped["panel_id"] in p for p in problems_of(bundle, missing))

    twice = good_verdict(bundle)
    twice["panels"].append(copy.deepcopy(twice["panels"][0]))
    assert any("scored 2 times" in p for p in problems_of(bundle, twice))

    extra = good_verdict(bundle)
    extra["panels"].append({"panel_id": "ffffffffffffffff", "score": 0, "stroke_regions_norm_xyxy": [], "notes": ""})
    assert any("not a panel of this bundle" in p for p in problems_of(bundle, extra))

    # the single-character id slip from the Sprint 3A verdict: one wrong id is both extra and missing
    typo = good_verdict(bundle)
    typo["panels"][0]["panel_id"] = typo["panels"][0]["panel_id"][:-1] + "x"
    found = problems_of(bundle, typo)
    assert any("not a panel of this bundle" in p for p in found) and any("have no verdict" in p for p in found)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"score": 4}, "score must be an integer"),
        ({"score": True}, "score must be an integer"),
        ({"score": 2.0}, "score must be an integer"),
        ({"score": "3"}, "score must be an integer"),
        ({"score": 0}, "a score of 0 must list no stroke regions"),
        ({"stroke_regions_norm_xyxy": []}, "must list at least one stroke region"),
        ({"stroke_regions_norm_xyxy": [[0.1, 0.2, 0.3]]}, "four finite numbers"),
        ({"stroke_regions_norm_xyxy": [[0.5, 0.2, 0.3, 0.4]]}, "0 <= x0 < x1 <= 1"),
        ({"stroke_regions_norm_xyxy": [[0.1, 0.2, 1.3, 0.4]]}, "0 <= x0 < x1 <= 1"),
        ({"stroke_regions_norm_xyxy": [[0.1, 0.2, True, 0.4]]}, "four finite numbers"),
        ({"stroke_regions_norm_xyxy": "0.1,0.2,0.3,0.4"}, "must be a list"),
        ({"notes": None}, "notes must be a string"),
        ({"model": "argus"}, "keys must be exactly"),
    ],
)
def test_per_panel_schema_is_enforced(bundle, change, message):
    verdict = good_verdict(bundle)
    verdict["panels"][0].update(change)  # panel 0 is scored 3 with one region
    assert any(message in p for p in problems_of(bundle, verdict))


def test_missing_panel_key_and_top_level_shape_are_enforced(bundle):
    verdict = good_verdict(bundle)
    del verdict["panels"][1]["notes"]
    assert any("keys must be exactly" in p for p in problems_of(bundle, verdict))
    assert any("bundle_sha256" in p for p in problems_of(bundle, {**good_verdict(bundle), "bundle_sha256": "0" * 64}))
    assert any("reviewer" in p for p in problems_of(bundle, {**good_verdict(bundle), "reviewer": " "}))
    assert any("verdict keys" in p for p in problems_of(bundle, {**good_verdict(bundle), "key": {}}))
    assert problems_of(bundle, [1, 2]) == ["verdict must be a JSON object"]
    assert any("panels must be a list" in p for p in problems_of(bundle, {**good_verdict(bundle), "panels": {}}))


def test_all_problems_are_reported_together(bundle):
    verdict = good_verdict(bundle)
    verdict["panels"][0]["score"] = 9
    verdict["panels"][2]["notes"] = 5
    verdict["panels"].pop()
    assert len(problems_of(bundle, verdict)) == 3


def test_duplicate_json_keys_in_a_verdict_are_refused(bundle):
    path = bundle["dir"] / "dup.json"
    path.write_text('{"bundle_sha256": "a", "bundle_sha256": "b", "reviewer": "r", "panels": []}', encoding="utf-8")
    with pytest.raises(br.VerdictError, match="duplicate JSON key"):
        br.validate_verdict(bundle["path"], path)


def test_a_tampered_bundle_is_refused(bundle, tmp_path):
    def rebuilt(mutate):
        target = tmp_path / "tampered.zip"
        with zipfile.ZipFile(bundle["path"]) as source, zipfile.ZipFile(target, "w") as out:
            files = {name: source.read(name) for name in source.namelist()}
            mutate(files)
            for name, data in files.items():
                out.writestr(name, data)
        return target

    with pytest.raises(br.VerdictError, match="unlisted file: blinded_key.json"):
        br.read_bundle(rebuilt(lambda files: files.update({"blinded_key.json": b"{}"})))
    victim = f"panels/{bundle['ids'][0]}.png"
    with pytest.raises(br.VerdictError, match="does not match its manifest hash"):
        br.read_bundle(rebuilt(lambda files: files.update({victim: files[victim] + b"x"})))
    with pytest.raises(br.VerdictError, match="file missing from bundle"):
        br.read_bundle(rebuilt(lambda files: files.pop(victim)))
    with pytest.raises(br.VerdictError, match="not a readable zip"):
        br.read_bundle(bundle["key"])


def commit_readers(bundle, verdict=None, readers=("reader-a", "reader-b")):
    br.declare_roster(bundle["path"], list(readers), pixel_path=bundle["pixel"])
    paths = []
    for reader in readers:
        raw = {**(verdict or good_verdict(bundle)), "reviewer": reader}
        path = write(bundle, raw, reader + ".json")
        br.commit_verdict(bundle["path"], path, pixel_path=bundle["pixel"])
        paths.append(path)
    return paths


def decide(bundle, paths, *, key=None, commitment=None, freeze=None):
    return br.unseal_and_score(
        bundle["path"],
        paths,
        key or bundle["key"],
        commitment or bundle["commitment"],
        MANIFEST,
        freeze or FREEZE,
        bundle["pixel"],
    )


def test_the_key_is_not_opened_for_an_invalid_verdict(bundle):
    paths = commit_readers(bundle)
    verdict = good_verdict(bundle)
    verdict["panels"].pop()
    with pytest.raises(br.VerdictError, match="have no verdict"):
        decide(bundle, [paths[0], write(bundle, verdict)], key=bundle["dir"] / "no-such-key")


def test_unseal_requires_the_committed_key(bundle):
    paths = commit_readers(bundle)
    assert decide(bundle, paths)["advance"] is True
    swapped = bundle["dir"] / "swapped_key.json"
    key = json.loads(bundle["key"].read_text())
    key["panels"][0]["panel_type"] = "air_gap"
    swapped.write_text(json.dumps(key))
    with pytest.raises(br.VerdictError, match="does not match the SHA-256 committed"):
        decide(bundle, paths, key=swapped)
    other = json.loads(bundle["commitment"].read_text())
    other["bundle_sha256"] = "1" * 64
    path = write(bundle, other, "other_commitment.json")
    with pytest.raises(br.VerdictError, match="different bundle"):
        decide(bundle, paths, commitment=path)


def test_localization_scores_the_same_display_pixels_for_ink_blank_and_area():
    grid = pixels_with_ink_top_left()
    ink, blank = br.decode_label_pixels(grid)
    assert ink.sum() == 16 * 24 and blank.sum() == 400
    on_ink = br.localization([[0.0, 0.0, 0.5, 0.375]], grid)
    assert on_ink["ink_recall"] == 1.0 and on_ink["blank_marked_share"] == 0.0
    assert br.localization([[0.6, 0.6, 1.0, 1.0]], grid)["blank_marked_share"] == 1.0
    # Starting at 0.7 includes centres of pixels 45..63, of which 45..59 have blank support.
    on_blank = br.localization([[0.7, 0.7, 1.0, 1.0]], grid)
    assert on_blank["ink_recall"] == 0.0 and on_blank["blank_marked_share"] == pytest.approx(225 / 400)
    assert br.localization([], grid)["ink_recall"] == 0.0
    empty = br.encode_label_pixels(np.zeros((8, 8), dtype=bool), np.zeros((8, 8), dtype=bool))
    assert br.localization([[0, 0, 1, 1]], empty)["ink_recall"] is None


V4_CRITERIA = {
    **CRITERIA,
    "localization": MANIFEST["blind_review"]["reader_criteria"]["localization"],
    "localization_aggregation": MANIFEST["blind_review"]["reader_criteria"]["localization_aggregation"],
}
TIGHT = [[0.05, 0.05, 0.45, 0.32]]  # around the ink of pixels_with_ink_top_left
MISS = [[0.65, 0.65, 0.9, 0.9]]  # a small box on blank support
FRAME = [[0.0, 0.0, 1.0, 1.0]]
HALF = [[0.0, 0.0, 1.0, 0.5]]  # holds all the ink, at the area cap


def localization_check(kind, boxes_per_panel):
    grid = pixels_with_ink_top_left()
    key_panels, votes = [], []
    for n, boxes in enumerate(boxes_per_panel):
        pid = f"{n:016x}"
        key_panels.append({"panel_id": pid, "panel_type": kind, "model": PRIMARY, "label_pixels": grid})
        votes.append({"panel_id": pid, "score": 3 if boxes else 0, "stroke_regions_norm_xyxy": boxes or [], "notes": ""})
    result = br.score_verdict({"panels": key_panels}, {"reviewer": "r", "panels": votes}, V4_CRITERIA)
    return next(c for c in result["criteria"] if c["criterion"] == kind + "_spatial_localization")


def test_v4_localization_is_area_normalized():
    grid = pixels_with_ink_top_left()
    tight, half = br.localization(TIGHT, grid), br.localization(HALF, grid)
    assert tight["recall_per_area"] == pytest.approx(64 ** 2 / (26 * 17))
    # The half frame holds every labelled stroke with perfect precision, but its recall per area is
    # at most one over the area cap: the sealed threshold sits above that, so no box set at the cap passes.
    assert half["ink_recall"] == 1.0 and half["precision"] == 1.0 and half["recall_per_area"] == 2.0
    bounds = V4_CRITERIA["localization"]
    assert bounds["recall_per_area_gt"] > 1 / bounds["max_box_union_area"] and "min_enrichment" not in bounds
    assert br.localization([], grid)["recall_per_area"] is None


def test_box_union_uses_each_display_pixel_once_and_excludes_upper_edges():
    ink = np.zeros((4, 8), dtype=bool)
    ink[:, 1::2] = True
    pixels = br.encode_label_pixels(ink, ~ink)
    # The first box marks row 0, columns 0..2. The second adds only columns 3 and 4.
    boxes = [[0.5 / 8, 0.5 / 4, 3.5 / 8, 1.5 / 4], [2 / 8, 0, 5 / 8, 1 / 4]]
    loc = br.localization(boxes + boxes, pixels)
    assert loc["box_union_area"] == 5 / 32 and loc["ink_recall"] == 2 / 16
    assert loc["blank_marked_share"] == 3 / 16 and loc["precision"] == 2 / 5
    sliver = br.localization([[0, 0, 0.49 / 8, 1]], pixels)
    assert sliver["box_union_area"] == sliver["ink_recall"] == 0 and sliver["recall_per_area"] is None


@pytest.mark.parametrize("kind", ["candidate", "known_text_positive"])
@pytest.mark.parametrize("absent", ["ink", "blank"])
def test_65536_single_class_labels_never_localize_and_over_area_still_fails(kind, absent):
    patch = np.zeros((1024, 1024), dtype=bool)
    patch[:256, :256] = True
    empty = np.zeros_like(patch)
    pixels = br.encode_label_pixels(empty, patch) if absent == "ink" else br.encode_label_pixels(patch, empty)
    tight = [[0, 0, 0.25, 0.25]]
    good = pixels_with_ink_top_left()
    key = {"panels": [{"panel_id": str(i), "panel_type": kind, "label_pixels": p}
                      for i, p in enumerate((good, good, pixels))]}
    for boxes, over_cap in ((tight, 0), (FRAME, 1)):
        vote = {"reviewer": "A", "panels": [{"panel_id": str(i), "score": 3, "stroke_regions_norm_xyxy": b}
                                           for i, b in enumerate((TIGHT, TIGHT, boxes))]}
        result = br.score_verdict(key, vote, V4_CRITERIA)
        row = result["panels"][2]
        loc = row["localization"]
        assert loc["labelled_ink_px"] + loc["labelled_blank_px"] == 65536
        assert loc["labelled_" + absent + "_px"] == 0 and row["localized"] is False
        if absent == "blank":
            assert loc["precision"] == loc["iou"] == 1.0
        check = next(c for c in result["criteria"] if c["criterion"] == kind + "_spatial_localization")
        assert check["value"] == {"called": 3, "localized": 2, "required": 2, "over_area_cap": over_cap}
        assert check["passed"] is (over_cap == 0)


@pytest.mark.parametrize("kind", ["candidate", "known_text_positive"])
@pytest.mark.parametrize(
    ("boxes", "passed", "localized"),
    [
        ([TIGHT, TIGHT, MISS], True, 2),  # one noisy panel out of three is tolerated
        ([TIGHT, MISS], True, 1),  # and out of two
        ([TIGHT, MISS, MISS], False, 1),  # but not two out of three
        ([MISS], False, 0),  # a lone panel called text must localize itself
        ([TIGHT, TIGHT, FRAME], False, 2),  # a frame-wide box fails the kind outright
        ([HALF, HALF, HALF], False, 0),  # half-frame gaming never localizes
        ([TIGHT] * 4 + [MISS] * 2, True, 4),  # four of six
        ([TIGHT] * 3 + [MISS] * 3, False, 3),  # three of six is not enough
        ([None, None], None, 0),  # nothing called text: unevaluable, which fails
    ],
)
def test_v4_localization_aggregation(kind, boxes, passed, localized):
    check = localization_check(kind, boxes)
    assert check["passed"] is passed and check["value"]["localized"] == localized
    if passed is not None:
        assert check["value"]["required"] == br.localized_required(
            check["value"]["called"], V4_CRITERIA["localization_aggregation"]
        )


def test_scoring_applies_the_predeclared_reader_criteria(bundle):
    key = json.loads(bundle["key"].read_bytes())
    result = br.score_verdict(key, good_verdict(bundle), CRITERIA)
    by_type = result["by_type"]
    assert by_type["candidate"]["share_scored_text"] == 1.0 and by_type["air_gap"]["share_scored_text"] == 0.0
    assert by_type["candidate"]["median_ink_recall_of_text_panels"] == 1.0
    assert result["all_gating_criteria_passed"] is True and result["unevaluable_gating_criteria"] == []
    gating = {c["criterion"]: c["gating"] for c in result["criteria"]}
    assert gating["blank_papyrus_false_positive"] is False and gating["air_gap_false_positive"] is True

    # A reader who sees text in an air gap fails the gate; one who boxes the wrong place fails localization.
    seen = good_verdict(bundle)
    seen["panels"][4].update({"score": 2, "stroke_regions_norm_xyxy": [[0.1, 0.1, 0.2, 0.2]]})
    result = br.score_verdict(key, seen, CRITERIA)
    failed = [c["criterion"] for c in result["criteria"] if c["passed"] is False]
    assert failed == ["air_gap_false_positive"] and result["all_gating_criteria_passed"] is False

    elsewhere = good_verdict(bundle)
    for panel in elsewhere["panels"][:2]:
        panel["stroke_regions_norm_xyxy"] = [[0.7, 0.7, 0.9, 0.9]]
    result = br.score_verdict(key, elsewhere, CRITERIA)
    assert [c["criterion"] for c in result["criteria"] if c["passed"] is False] == [
        "reader_locates_labelled_strokes_on_fitted_mesh"
    ]


def test_panel_ids_are_random_and_opaque():
    ids = {br.new_panel_id() for _ in range(200)}
    assert len(ids) == 200 and all(len(i) == 16 and int(i, 16) >= 0 for i in ids)


def listing(folder):
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*"))


def test_cli_validate_is_read_only_and_commit_is_explicit(bundle, capsys):
    good = write(bundle, good_verdict(bundle))
    before = listing(bundle["dir"])
    assert cli.main(["verdict-validate", str(bundle["path"]), str(good)]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["committed"] is False and "Nothing was committed" in out.err
    for _ in range(2):  # a draft can be checked as often as needed
        assert cli.main(["verdict-validate", str(bundle["path"]), str(good)]) == 0
    assert listing(bundle["dir"]) == before  # nothing written: no ledger, no receipt
    bad = good_verdict(bundle)
    bad["panels"].pop()
    assert cli.main(["verdict-validate", str(bundle["path"]), str(write(bundle, bad, "bad.json"))]) == 2
    assert "the key stays sealed" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # validation has no commit side door
        cli.main(["verdict-validate", str(bundle["path"]), str(good), "--receipt", "x.json"])
    capsys.readouterr()
    # Committing needs a declared roster, then locks the file and can write its receipt.
    assert cli.main(["verdict-commit", str(bundle["path"]), str(good), "--pixel-receipt", str(bundle["pixel"])]) == 2
    assert "declare the reader roster first" in capsys.readouterr().err
    assert cli.main(["verdict-roster", str(bundle["path"]), "Reader-B", "reader-a", "--pixel-receipt", str(bundle["pixel"])]) == 0
    assert json.loads(capsys.readouterr().out)["declared_readers"] == ["reader-a", "reader-b"]
    receipt_path = bundle["dir"] / "commitment-receipt.json"
    assert cli.main(["verdict-commit", str(bundle["path"]), str(good), "--receipt", str(receipt_path), "--pixel-receipt", str(bundle["pixel"])]) == 0
    assert json.loads(receipt_path.read_text())["committed"] is True


def test_the_roster_is_declared_once_and_only_declared_readers_commit(bundle):
    with pytest.raises(br.VerdictError, match="at least 2"):
        br.declare_roster(bundle["path"], ["solo"], pixel_path=bundle["pixel"])
    with pytest.raises(br.VerdictError, match="distinct after normalization"):
        br.declare_roster(bundle["path"], ["Neon", " neon "], pixel_path=bundle["pixel"])
    declared = br.declare_roster(bundle["path"], ["Neon", "reader-2"], pixel_path=bundle["pixel"])
    assert declared["declared_readers"] == ["neon", "reader-2"]
    br.declare_roster(bundle["path"], ["reader-2", "NEON"], pixel_path=bundle["pixel"])  # the same roster again is a no-op
    with pytest.raises(br.VerdictError, match="immutable"):
        br.declare_roster(bundle["path"], ["neon", "reader-2", "smoke-test"], pixel_path=bundle["pixel"])
    stray = write(bundle, {**good_verdict(bundle), "reviewer": "smoke-test"}, "stray.json")
    with pytest.raises(br.VerdictError, match="not on the declared roster"):
        br.commit_verdict(bundle["path"], stray, pixel_path=bundle["pixel"])
    neon = write(bundle, {**good_verdict(bundle), "reviewer": "Neon"}, "neon.json")
    assert br.commit_verdict(bundle["path"], neon, pixel_path=bundle["pixel"])["committed"] is True
    assert br.commit_verdict(bundle["path"], neon, pixel_path=bundle["pixel"])["committed"] is True  # same bytes: idempotent
    changed = {**good_verdict(bundle), "reviewer": "neon"}
    changed["panels"][0]["notes"] = "second look"
    with pytest.raises(br.VerdictError, match="immutable commitment differs"):
        br.commit_verdict(bundle["path"], write(bundle, changed, "neon-2.json"), pixel_path=bundle["pixel"])


def test_advance_needs_exactly_the_declared_roster(bundle, capsys):
    a, b = commit_readers(bundle, readers=("reader-a", "reader-b"))
    stray = write(bundle, {**good_verdict(bundle), "reviewer": "smoke-test"}, "stray.json")
    with pytest.raises(br.VerdictError, match="not on the declared roster"):
        decide(bundle, [a, b, stray])
    with pytest.raises(br.VerdictError, match="at least two"):
        decide(bundle, [a])
    with pytest.raises(br.VerdictError, match="not on the declared roster"):
        decide(bundle, [a, stray])  # a stray cannot stand in for a declared reader
    ledger = br._ledger(bundle["pixel"], br.read_bundle(bundle["path"]))
    assert not (ledger / "roster.json").exists()  # nothing was sealed by the refused attempts
    decision = decide(bundle, [b, a])
    assert decision["declared_readers"] == ["reader-a", "reader-b"] and decision["advance"] is True


def test_a_declared_reader_who_never_committed_blocks_the_decision(bundle):
    br.declare_roster(bundle["path"], ["reader-a", "reader-b", "reader-c"], pixel_path=bundle["pixel"])
    paths = []
    for reader in ("reader-a", "reader-b"):
        path = write(bundle, {**good_verdict(bundle), "reviewer": reader}, reader + ".json")
        br.commit_verdict(bundle["path"], path, pixel_path=bundle["pixel"])
        paths.append(path)
    with pytest.raises(br.VerdictError, match="exactly one committed verdict per declared reader"):
        decide(bundle, paths)


@pytest.mark.parametrize("fault", ["missing", "wrong-run", "truncated", "unreadable"])
def test_cli_advance_checks_the_signer_before_sealing_anything(bundle, fault, monkeypatch, capsys):
    readers = commit_readers(bundle)
    signer = bundle["dir"] / "other.key"
    if fault == "wrong-run":
        stage1.create_run_signer(signer)
    elif fault == "truncated":
        signer.write_bytes(b"short")
    elif fault == "unreadable":
        shutil.copyfile(bundle["signer"], signer)
        if os.name == "posix":
            signer.chmod(0)
    read = Path.read_bytes

    def guarded_read(path):
        assert path != bundle["key"], "opened panel key before signer verification"
        if path == signer and fault == "unreadable" and (os.name != "posix" or os.geteuid() == 0):
            raise PermissionError("access denied")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    monkeypatch.setattr(br, "FileLock", lambda *a: pytest.fail("locked custody before verifying the signer"))
    code = cli.main([
        "stage1-advance", str(bundle["path"]), *map(str, readers), "--key", str(bundle["key"]),
        "--commitment", str(bundle["commitment"]), "--stage-dir", str(STAGE_DIR),
        "--pixel-receipt", str(bundle["pixel"]), "--signer", str(signer),
    ])
    assert code == 2 and "decision signer" in capsys.readouterr().err
    ledger = br._ledger(bundle["pixel"], br.read_bundle(bundle["path"]))
    assert not (ledger / "roster.json").exists() and not (bundle["pixel"].with_name("blind_unseal_roster.json")).exists()


def test_copied_public_zip_uses_the_original_run_declaration_and_verdicts(bundle):
    pixel = bundle["pixel"]
    first = br.declare_roster(bundle["path"], ["A", "B"], pixel_path=pixel)
    copy_dir = bundle["dir"] / "reader-copy"
    copy_dir.mkdir()
    copied = copy_dir / "renamed.zip"
    shutil.copyfile(bundle["path"], copied)
    with pytest.raises(br.VerdictError, match="immutable"):
        br.declare_roster(copied, ["C", "D"], pixel_path=pixel)
    assert br.declare_roster(copied, ["b", "a"], pixel_path=pixel) == first

    # Even a copy of the public run receipt cannot authorize a second declaration.
    copy_receipt = copy_dir / "run_receipt.json"
    shutil.copyfile(pixel, copy_receipt)
    wrong_signer = copy_dir / "other.key"
    stage1.create_run_signer(wrong_signer)
    with pytest.raises(stage1.Stage1Error, match="decision signer"):
        br.declare_roster(copied, ["C", "D"], pixel_path=copy_receipt, signer_path=wrong_signer)
    with pytest.raises(br.VerdictError, match="immutable"):
        br.declare_roster(copied, ["C", "D"], pixel_path=copy_receipt, signer_path=bundle["signer"])
    stray = write(bundle, {**good_verdict(bundle), "reviewer": "C"})
    with pytest.raises(br.VerdictError, match="declared roster"):
        br.commit_verdict(copied, stray, pixel_path=pixel)

    votes = []
    for name, zip_path in (("A", copied), ("B", bundle["path"])):
        vote = write(bundle, {**good_verdict(bundle), "reviewer": name}, name + ".json")
        commit = br.commit_verdict(zip_path, vote, pixel_path=pixel)
        assert Path(commit["committed_file"]).parent == Path(first["roster_file"]).parent
        assert commit["declared_roster_sha256"] == br.sha256_file(Path(first["roster_file"]))
        votes.append(vote)
    decision = br.unseal_and_score(copied, votes, bundle["key"], bundle["commitment"], MANIFEST, FREEZE, pixel)
    assert decision["advance"] and decision["declared_roster_sha256"] == commit["declared_roster_sha256"]
    assert not list(copy_dir.rglob(br.DECLARED_ROSTER_NAME)) and not list(copy_dir.rglob("*.verdict"))


def test_tampered_custody_declaration_rejected_at_commit_and_advance(bundle):
    votes = commit_readers(bundle)
    ledger = br._ledger(bundle["pixel"], br.read_bundle(bundle["path"]))
    path = ledger / br.DECLARED_ROSTER_NAME
    declaration = json.loads(path.read_bytes())
    declaration["readers"].append("extra")
    path.write_text(json.dumps(declaration))
    with pytest.raises(stage1.Stage1Error, match="signature"):
        br.commit_verdict(bundle["path"], votes[0], pixel_path=bundle["pixel"])
    with pytest.raises(stage1.Stage1Error, match="signature"):
        decide(bundle, votes, key=bundle["dir"] / "never-opened.json")
    assert not (ledger / "roster.json").exists()


def test_advance_signs_with_the_same_seed_verified_before_reading_the_panel_key(bundle, monkeypatch):
    votes = commit_readers(bundle)
    read = Path.read_bytes
    signer_reads = []

    def swap_after_preflight(path):
        if path == bundle["signer"]:
            signer_reads.append(path)
        if path == bundle["key"]:
            assert len(signer_reads) == 1
            bundle["signer"].write_bytes(bytes(32))
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", swap_after_preflight)
    decision = decide(bundle, votes)
    stage1.verify_signature(decision, bundle["public"])
    assert len(signer_reads) == 1 and decision["advance"]


def test_cli_scores_only_valid_verdicts_against_the_sealed_reader_criteria(bundle, capsys):
    common = [
        "--key",
        str(bundle["key"]),
        "--commitment",
        str(bundle["commitment"]),
        "--stage-dir",
        str(STAGE_DIR),
        "--pixel-receipt",
        str(bundle["pixel"]),
        "--signer",
        str(bundle["signer"]),
    ]
    readers = commit_readers(bundle)
    out = bundle["dir"] / "scored.json"
    assert cli.main(["verdict-score", str(bundle["path"]), str(readers[0]), *common]) == 2
    assert not (bundle["pixel"].with_name("advance_decision.json")).exists()
    assert (
        cli.main(
            ["stage1-advance", str(bundle["path"]), *map(str, readers), *common, "--out", str(out)]
        )
        == 0
    )
    scored = json.loads(out.read_bytes())
    stage1.verify_signature(scored, bundle["public"])
    assert scored["advance"] is True and scored["stage_id"] == FREEZE["stage_id"]
    bad = {**scored, "advance": False}
    with pytest.raises(stage1.Stage1Error, match="signature"):
        stage1.verify_signature(bad, bundle["public"])
    verdict = good_verdict(bundle)
    verdict["panels"].pop()
    assert (
        cli.main(
            [
                "verdict-score",
                str(bundle["path"]),
                str(readers[0]),
                str(write(bundle, verdict)),
                *common,
            ]
        )
        == 2
    )


def test_two_passing_readers_cannot_override_failed_signed_pixel_gates(bundle):
    readers = commit_readers(bundle)
    metrics_path = bundle["pixel"].with_name("metrics.json")
    data = json.loads(metrics_path.read_bytes())
    data["air_gap"]["pooled"][PRIMARY] = {"cleared_px": 0, "fraction_at_or_above_threshold": None}
    stage1.write_json(metrics_path, data)
    receipt = json.loads(bundle["pixel"].read_bytes())
    del receipt["signature"]
    receipt.update(
        metrics_sha256=br.sha256_file(metrics_path),
        acceptance={
            "all_gating_criteria_passed": False,
            "failed_gating_criteria": [f"{PRIMARY}:air_gap_cleared_area"],
            "unevaluable_gating_criteria": [f"{PRIMARY}:air_gap_false_positive"],
        },
    )
    stage1.write_json(bundle["pixel"], stage1.sign_artifact(receipt, bundle["signer"]))
    code = cli.main(
        [
            "stage1-advance",
            str(bundle["path"]),
            *map(str, readers),
            "--key",
            str(bundle["key"]),
            "--commitment",
            str(bundle["commitment"]),
            "--stage-dir",
            str(STAGE_DIR),
            "--pixel-receipt",
            str(bundle["pixel"]),
            "--signer",
            str(bundle["signer"]),
        ]
    )
    assert code == 3
    signed = json.loads((bundle["pixel"].with_name("advance_decision.json")).read_bytes())
    stage1.verify_signature(signed, bundle["public"])
    assert signed["passing_readers"] == 2 and signed["advance"] is False


def test_committed_readers_cannot_rewrite_or_add_verdicts_after_unseal(bundle):
    readers = commit_readers(bundle)
    assert decide(bundle, readers)["advance"] is True
    changed = good_verdict(bundle)
    changed["panels"][0]["notes"] = "second look"
    with pytest.raises(br.VerdictError):
        br.commit_verdict(bundle["path"], write(bundle, changed), pixel_path=bundle["pixel"])
    changed["reviewer"] = "reader-c"
    with pytest.raises(br.VerdictError, match="roster"):
        br.commit_verdict(bundle["path"], write(bundle, changed), pixel_path=bundle["pixel"])


@pytest.mark.parametrize("field", ["stage_id", "freeze_digest"])
def test_key_bound_to_another_stage_or_freeze_fails_even_with_matching_hashes(bundle, field):
    readers = commit_readers(bundle)
    key = json.loads(bundle["key"].read_bytes())
    key[field] = "different-stage" if field == "stage_id" else "f" * 64
    stage1.write_json(bundle["key"], key)
    digest = br.sha256_file(bundle["key"])
    commitment = json.loads(bundle["commitment"].read_bytes())
    stage1.write_json(bundle["commitment"], {**commitment, "key_sha256": digest})
    receipt = json.loads(bundle["pixel"].read_bytes())
    del receipt["signature"]
    receipt["blinded_bundle"]["key_sha256"] = digest
    stage1.write_json(bundle["pixel"], stage1.sign_artifact(receipt, bundle["signer"]))
    with pytest.raises(br.VerdictError, match="key stage/freeze"):
        decide(bundle, readers)


def test_cli_verifies_the_stage_seal(capsys):
    assert cli.main(["stage1-verify", str(STAGE_DIR), "--allow-uncommitted"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sealed"]["work_unit"] == "rows-0011-0023" and report["verified"] is True
    assert cli.main(["stage1-verify", str(STAGE_DIR), "--allow-uncommitted", "--expected-digest", "0" * 64]) == 2


@pytest.mark.parametrize(
    "bad",
    [
        "single",
        "duplicate",
        "uncommitted",
        "changed",
        "cross_freeze",
        "cross_stage",
        "pixel",
        "commitment",
    ],
)
def test_v2_admission_refuses_before_first_key_read(bundle, bad):
    paths = commit_readers(bundle)
    freeze = FREEZE.copy()
    if bad == "single":
        paths = paths[:1]
    elif bad == "duplicate":
        paths = [paths[0], paths[0]]
    elif bad in ("changed", "uncommitted"):
        vote = json.loads(paths[0].read_bytes())
        if bad == "changed":
            vote["panels"][0]["notes"] = "different"
        else:
            vote["reviewer"] = "another reader"
        paths[0].write_text(json.dumps(vote))
    elif bad == "cross_freeze":
        freeze["freeze_digest"] = "f" * 64
    elif bad == "cross_stage":
        freeze["stage_id"] = "stage-other"
    elif bad == "pixel":
        receipt = json.loads(bundle["pixel"].read_bytes())
        receipt["freeze_digest"] = "f" * 64
        bundle["pixel"].write_text(
            json.dumps(
                stage1.sign_artifact(
                    {k: v for k, v in receipt.items() if k != "signature"}, bundle["signer"]
                )
            )
        )
    else:
        committed = json.loads(bundle["commitment"].read_bytes())
        committed["stage_id"] = "other"
        bundle["commitment"].write_text(json.dumps(committed))
    with pytest.raises((br.VerdictError, stage1.Stage1Error)):
        decide(bundle, paths, key=bundle["dir"] / "never_read.json", freeze=freeze)


@pytest.mark.parametrize(
    "bad", ["missed_positive", "full_frame_candidate", "primary_missed", "all_good"]
)
def test_primary_model_and_both_localizations_gate_independently(bundle, bad):
    verdict = good_verdict(bundle)
    entries = json.loads(bundle["key"].read_bytes())["panels"]
    primary_panels = [dict(p) for p in entries]
    if bad == "missed_positive":
        verdict["panels"][2]["stroke_regions_norm_xyxy"] = [[0.65, 0.65, 0.9, 0.9]]
    elif bad == "full_frame_candidate":
        verdict["panels"][0]["stroke_regions_norm_xyxy"] = [[0, 0, 1, 1]]
    elif bad == "primary_missed":
        for row in verdict["panels"][:2]:
            row.update(score=0, stroke_regions_norm_xyxy=[])
    # Add two successful companion model sets. Their calls cannot rescue a failing primary.
    companion_votes = good_verdict(bundle)["panels"]
    panels = list(bundle["panels"])
    for name in MANIFEST["blind_review"]["reader_criteria"]["companion_models"]:
        for entry in entries:
            pid = entry["panel_id"]
            target = next(v for v in companion_votes if v["panel_id"] == pid)
            primary_panels.append({**entry, "panel_id": name + pid, "model": name})
            panels.append((name + pid, panels[0][1]))
            verdict["panels"].append({**target, "panel_id": name + pid})
    path = bundle["dir"] / "populated.zip"
    written = br.write_bundle(
        path,
        panels,
        bundle_id="new",
        pixel_size_um=9.362,
        binding=BINDING,
        public_key=bundle["public"],
    )
    key = bundle["dir"] / "populated-key.json"
    commit = bundle["dir"] / "populated-commit.json"
    commitment = br.write_key(
        key, commit, bundle=written, entries=primary_panels, extra={**BINDING, "run_id": "run"}
    )
    pixel = pixel_evidence(bundle["pixel"].parent, written, commitment, bundle["signer"])
    bundle.update(path=path, key=key, commitment=commit, pixel=pixel)
    verdict["bundle_sha256"] = written["sha256"]
    decision = decide(bundle, commit_readers(bundle, verdict))
    assert decision["advance"] is (bad == "all_good")
    for reader in decision["readers"].values():
        assert all(
            reader["by_model"][k]["all_gating_criteria_passed"] for k in ("argus_v3", "reader_v3")
        )
