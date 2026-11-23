"""Blinded bundle isolation, strict 1-to-1 verdict validation, the v5/v6 reader rule and run custody."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v6"
V5_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v5"
V4_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v4"

CRITERIA = {
    "text_score_min": 2,
    "positive_min_share_text": 0.5,
    "air_gap_max_share_text": 0.0,
    "blank_max_share_text": 0.0,
    "candidate_min_share_text": 0.5,
    "candidate_min_median_ink_recall": 0.5,
}
TYPES = ["candidate", "candidate", "known_text_positive", "blank_papyrus", "air_gap", "air_gap"]
ANCHOR = "operator chat: first pre-unseal record for run (message ref)"


def label_maps():
    ink = np.zeros((64, 64), dtype=bool)
    ink[4:20, 4:28] = True
    blank = np.zeros((64, 64), dtype=bool)
    blank[40:60, 40:60] = True
    return ink, blank, ~ink


def pixels_with_ink_top_left():
    return br.encode_label_pixels(*label_maps())


MANIFEST, FREEZE = stage1.load_sealed(STAGE_DIR)
V5_MANIFEST, V5_FREEZE = stage1.load_sealed(V5_DIR)
BINDING = {k: FREEZE[k] for k in ("stage_id", "freeze_digest")}
PRIMARY = MANIFEST["inference"]["primary_model"]


def pixel_evidence(folder, written, commitment, signer, statement_sha256, freeze=FREEZE):
    binding = {k: freeze[k] for k in ("stage_id", "freeze_digest")}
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
        "exact_convention_check": {"forward_r": 0.998, "reversed_r": 0.0, "mean_abs_diff_gray": 1.0},
        "face_fall": {"face_position_vox": 1.38},
        "orientation_rule_on_reference": {"share_inward": 1.0, "sign": 1},
    }
    wind = {
        "contributes": True,
        "calibration": {"evaluable": True},
        "winding": {
            "nodes": 10, "share_within_tolerance": 1.0, "median_offset_vox": 0.0,
            "tested_fitted_nodes": 10, "consistent_fitted_nodes": 10,
        },
    }
    models = MANIFEST["inference"]["models"]
    air = {"cleared_px": 220000, "fraction_at_or_above_threshold": 0.01}
    metrics = {
        **binding, "run_id": "run", "reference_precheck": ref, "pieces": [wind],
        "scores": dict.fromkeys(models, score), "air_gap": {"pooled": dict.fromkeys(models, air)},
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = stage1.write_json(folder / "metrics.json", metrics)
    payload = {
        **binding,
        "run_id": "run",
        "expected_freeze_digest": freeze["freeze_digest"],
        "repo_head": "a" * 40,
        "expected_commit": "a" * 40,
        "metrics_sha256": br.sha256_file(path),
        "seal_verified_before_any_candidate_output": True,
        "blinded_bundle": {
            "bundle_sha256": written["sha256"],
            "key_sha256": commitment["key_sha256"],
            "custody_statement_sha256": statement_sha256,
        },
        "acceptance": {"all_gating_criteria_passed": True, "failed_gating_criteria": [], "unevaluable_gating_criteria": []},
    }
    return stage1.write_json(folder / "run_receipt.json", stage1.sign_artifact(payload, signer))


def issue(tmp_path, panels, entries, *, bundle_name="run_blinded_review.zip", manifest=MANIFEST, freeze=FREEZE):
    """What the runner issues: bundle, key, commitment, the custody folder and a signed receipt.

    The key names the stage's localization scorer exactly as the runner writes it (none before v6).
    """
    binding = {k: freeze[k] for k in ("stage_id", "freeze_digest")}
    scorer = manifest["blind_review"].get("localization_scorer")
    layout = br.custody_layout(tmp_path / "custody" / "run_CUSTODY", "run")
    layout["folder"].mkdir(parents=True, mode=0o700)
    public = stage1.create_run_signer(layout["signer"])
    path = tmp_path / bundle_name
    written = br.write_bundle(path, panels, bundle_id="run", pixel_size_um=9.362, binding=binding, public_key=public)
    key_path, commitment_path = tmp_path / "run" / "blinded_key.json", tmp_path / "run_blinded_commitment.json"
    extra = {**binding, "run_id": "run", **({"localization_scorer": scorer} if scorer else {})}
    commitment = br.write_key(key_path, commitment_path, bundle=written, entries=entries, extra=extra)
    shutil.copyfile(key_path, layout["key"])
    shutil.copyfile(commitment_path, layout["commitment"])
    statement = br.write_custody_statement(layout, run_id="run", bundle=written, signer=layout["signer"])
    pixel = pixel_evidence(key_path.parent, written, commitment, layout["signer"], statement["statement_sha256"], freeze)
    return {
        "manifest": manifest, "freeze": freeze, "binding": binding,
        "pixel": pixel, "signer": layout["signer"], "public": public, "path": path, "sha256": written["sha256"],
        "key": layout["key"], "commitment": layout["commitment"], "run_key": key_path, "dir": tmp_path,
        "custody": layout["folder"], "layout": layout, "statement_sha256": statement["statement_sha256"],
    }


@pytest.fixture
def bundle(tmp_path):
    rng = np.random.default_rng(0)
    ids = [f"{i:016x}" for i in (11, 7, 300, 42, 5, 9001)]
    panels = [(pid, rng.integers(0, 255, size=(64, 64), dtype=np.uint8)) for pid in ids]
    entries = [
        {
            "panel_id": pid, "panel_type": kind, "model": PRIMARY,
            "label_pixels": pixels_with_ink_top_left() if kind in ("candidate", "known_text_positive") else None,
        }
        for pid, kind in zip(ids, TYPES)
    ]
    return {**issue(tmp_path, panels, entries), "ids": ids, "panels": panels}


TIGHT = [[4 / 64, 4 / 64, 28 / 64, 20 / 64]]  # exactly around the ink of label_maps


def good_verdict(bundle):
    scores = dict(zip(bundle["ids"], [3, 2, 3, 0, 0, 0]))
    return {
        "bundle_sha256": bundle["sha256"],
        "independent": True,
        "stage_binding_sha256": br.canonical_sha256(bundle.get("binding", BINDING)),
        "reviewer": "reader-b",
        "panels": [
            {"panel_id": pid, "score": score, "stroke_regions_norm_xyxy": TIGHT if score else [], "notes": ""}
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


def commit_readers(bundle, verdict=None, readers=("reader-a", "reader-b"), *, seal=True):
    br.declare_roster(bundle["path"], list(readers), custody=bundle["custody"])
    paths = []
    for reader in readers:
        raw = {**(verdict or good_verdict(bundle)), "reviewer": reader}
        path = write(bundle, raw, reader + ".json")
        br.commit_verdict(bundle["path"], path, custody=bundle["custody"])
        paths.append(path)
    if seal:
        br.seal_votes(bundle["path"], custody=bundle["custody"])
    return paths


def decide(bundle, paths, *, freeze=None, anchor=ANCHOR, pixel=None):
    return br.unseal_and_score(
        bundle["path"], paths, bundle["manifest"], freeze or bundle["freeze"], pixel or bundle["pixel"],
        custody=bundle["custody"], anchor=anchor,
    )


def ledger(bundle):
    return bundle["custody"] / br.LEDGER_NAME


# ---------------------------------------------------------------- bundle and instructions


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
        readme = archive.read("README.txt")
    assert names == sorted(["README.txt", "manifest.json", *(f"panels/{pid}.png" for pid in bundle["ids"])])
    assert [p["panel_id"] for p in manifest["panels"]] == sorted(bundle["ids"])
    assert manifest["panel_size_px"] == [64, 64] and manifest["panel_count"] == 6
    for leak in (b"candidate", b"air_gap", b"blank_papyrus", b"known_text", b"argus", b"reader_v3", b"w040", b"CUSTODY"):
        assert leak not in everything
    assert set(manifest) == {
        "format", "version", "bundle_id", "panel_size_px", "pixel_size_um", "panel_count", "panels",
        "verdict_panel_keys", "scores", "stage_binding_sha256", "decision_public_key", "instructions_sha256",
    }
    assert manifest["version"] == 3 and readme == br.INSTRUCTIONS.encode("utf-8")
    assert manifest["instructions_sha256"] == br.instructions_sha256() == MANIFEST["blind_review"]["instructions_sha256"]


def test_reader_instructions_ask_for_tight_precise_boxes_and_name_nothing_about_the_stage():
    text = br.INSTRUCTIONS
    assert "Keep the boxes tight" in text and "one loose box around most of the panel" in text
    assert "three or four decimals" in text and "[[0.1235, 0.3418, 0.5607, 0.4871]]" in text
    assert "checked for format without committing it" in text and "declared roster" in text
    for leak in ("w040", "PHerc", "0139", "Herculaneum", "segment", "crop", "known", "control", "air", "candidate",
                 "informedness", "displacement", "threshold", "recall", "calibrat"):
        assert leak.lower() not in text.lower(), leak
    # no number in the instructions other than the example box and the score scale
    import re

    numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
    assert numbers <= {"0.1235", "0.3418", "0.5607", "0.4871", "0", "1", "2", "3", "256"}, numbers


def test_v4_instructions_are_not_the_v5_ones():
    v4, _ = stage1.load_sealed(V4_DIR)
    assert v4["blind_review"]["instructions_sha256"] != br.instructions_sha256()


def test_a_readme_other_than_the_pinned_instructions_is_refused(bundle, tmp_path, monkeypatch):
    target = tmp_path / "edited.zip"
    with zipfile.ZipFile(bundle["path"]) as source, zipfile.ZipFile(target, "w") as out:
        for name in source.namelist():
            data = source.read(name)
            out.writestr(name, data + b"\nBox the whole panel." if name == "README.txt" else data)
    with pytest.raises(br.VerdictError, match="instructions hash"):
        br.read_bundle(target)
    monkeypatch.setattr(br, "INSTRUCTIONS", br.INSTRUCTIONS + "\nDraw one large box.\n")
    other = br.write_bundle(
        tmp_path / "other.zip", bundle["panels"], bundle_id="run", pixel_size_um=9.362, binding=BINDING,
        public_key=bundle["public"],
    )
    assert other["manifest"]["instructions_sha256"] != MANIFEST["blind_review"]["instructions_sha256"]
    bundle["path"] = tmp_path / "other.zip"
    with pytest.raises(br.VerdictError, match="instructions are not the sealed ones"):
        decide(bundle, [tmp_path / "unused-a.json", tmp_path / "unused-b.json"])


def test_bundle_is_a_function_of_its_panels(bundle, tmp_path):
    again = br.write_bundle(
        tmp_path / "again.zip", list(reversed(bundle["panels"])), bundle_id="run", pixel_size_um=9.362,
        binding=BINDING, public_key=bundle["public"],
    )
    assert again["sha256"] == bundle["sha256"]


def test_write_bundle_rejects_mixed_sizes_and_repeated_ids(tmp_path):
    a, b = np.zeros((8, 8), dtype=np.uint8), np.zeros((8, 9), dtype=np.uint8)
    common = {"bundle_id": "r", "pixel_size_um": 1.0, "binding": BINDING, "public_key": "a" * 64}
    with pytest.raises(ValueError, match="share one shape"):
        br.write_bundle(tmp_path / "x.zip", [("a", a), ("b", b)], **common)
    with pytest.raises(ValueError, match="unique"):
        br.write_bundle(tmp_path / "x.zip", [("a", a), ("a", a)], **common)
    with pytest.raises(ValueError, match="at least one"):
        br.write_bundle(tmp_path / "x.zip", [], **common)


def test_key_must_cover_exactly_the_bundle_and_is_committed(bundle):
    commitment = json.loads(bundle["commitment"].read_text())
    assert commitment["bundle_sha256"] == bundle["sha256"] and commitment["panel_count"] == 6
    assert commitment["key_sha256"] == br.sha256_file(bundle["key"]) == br.sha256_file(bundle["run_key"])
    assert commitment["decision_public_key"] == bundle["public"]
    written = br.read_bundle(bundle["path"])
    entries = [{"panel_id": pid, "panel_type": "candidate"} for pid in bundle["ids"]]
    with pytest.raises(ValueError, match="exactly the bundle"):
        br.write_key(bundle["dir"] / "k.json", bundle["dir"] / "c.json", bundle=written, entries=entries[:-1])
    entries[0]["panel_type"] = "mystery"
    with pytest.raises(ValueError, match="unknown panel_type"):
        br.write_key(bundle["dir"] / "k.json", bundle["dir"] / "c.json", bundle=written, entries=entries)


# ---------------------------------------------------------------- verdict validation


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
        ({"stroke_regions_norm_xyxy": [[-0.2, 0.1, 0.3, 0.4]]}, "0 <= x0 < x1 <= 1"),
        ({"stroke_regions_norm_xyxy": [[0.1, 0.2, True, 0.4]]}, "four finite numbers"),
        ({"stroke_regions_norm_xyxy": "0.1,0.2,0.3,0.4"}, "must be a list"),
        ({"notes": None}, "notes must be a string"),
        ({"model": "argus"}, "keys must be exactly"),
    ],
)
def test_per_panel_schema_is_enforced(bundle, change, message):
    verdict = good_verdict(bundle)
    verdict["panels"][0].update(change)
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


def test_panel_ids_are_random_and_opaque():
    ids = {br.new_panel_id() for _ in range(200)}
    assert len(ids) == 200 and all(len(i) == 16 and int(i, 16) >= 0 for i in ids)


# ---------------------------------------------------------------- the v5 reader rule


V5_CRITERIA = {
    **CRITERIA,
    "localization": MANIFEST["blind_review"]["reader_criteria"]["localization"],
    "localization_aggregation": MANIFEST["blind_review"]["reader_criteria"]["localization_aggregation"],
}
BOUNDS = V5_CRITERIA["localization"]
MISS = [[0.65, 0.65, 0.9, 0.9]]  # a box on blank support
FRAME = [[0.0, 0.0, 1.0, 1.0]]
HALF = [[0.0, 0.0, 1.0, 0.5]]  # holds all the ink, at the area cap of v4


def test_label_maps_round_trip_with_and_without_negatives():
    ink, blank, negative = label_maps()
    assert [m.tolist() for m in br.decode_label_pixels(br.encode_label_pixels(ink, blank, negative))] == [
        ink.tolist(), blank.tolist(), negative.tolist()]
    assert len(br.decode_label_pixels(br.encode_label_pixels(ink, blank))) == 2  # a v4 key
    with pytest.raises(ValueError, match="share one 2D shape"):
        br.encode_label_pixels(ink, blank, negative[:8])


def test_localization_scores_the_same_display_pixels_for_ink_blank_negatives_and_area():
    grid = pixels_with_ink_top_left()
    ink, blank, negative = br.decode_label_pixels(grid)
    assert ink.sum() == 16 * 24 and blank.sum() == 400 and negative.sum() == 64 * 64 - 384
    on_ink = br.localization(TIGHT, grid)
    assert on_ink["ink_recall"] == 1.0 and on_ink["blank_marked_share"] == 0.0
    assert on_ink["negative_marked_share"] == 0.0 and on_ink["informedness"] == 1.0
    assert br.localization([[0.6, 0.6, 1.0, 1.0]], grid)["blank_marked_share"] == 1.0
    on_blank = br.localization([[0.7, 0.7, 1.0, 1.0]], grid)
    assert on_blank["ink_recall"] == 0.0 and on_blank["blank_marked_share"] == pytest.approx(225 / 400)
    assert on_blank["informedness"] == pytest.approx(-19 * 19 / (64 * 64 - 384))
    assert br.localization([], grid)["ink_recall"] == 0.0
    empty = br.encode_label_pixels(*(np.zeros((8, 8), dtype=bool),) * 3)
    assert br.localization([[0, 0, 1, 1]], empty, displacement=True)["displacement_p"] is None


def test_box_union_uses_each_display_pixel_once_and_excludes_upper_edges():
    ink = np.zeros((4, 8), dtype=bool)
    ink[:, 1::2] = True
    pixels = br.encode_label_pixels(ink, ~ink, ~ink)
    boxes = [[0.5 / 8, 0.5 / 4, 3.5 / 8, 1.5 / 4], [2 / 8, 0, 5 / 8, 1 / 4]]
    loc = br.localization(boxes + boxes, pixels)
    assert loc["box_union_area"] == 5 / 32 and loc["ink_recall"] == 2 / 16
    assert loc["blank_marked_share"] == 3 / 16 and loc["precision"] == 2 / 5
    assert loc["informedness"] == pytest.approx(2 / 16 - 3 / 16)
    sliver = br.localization([[0, 0, 0.49 / 8, 1]], pixels)
    assert sliver["box_union_area"] == sliver["ink_recall"] == 0 and sliver["recall_per_area"] is None


def brute_force_rank(marked, ink, negative):
    """Every toroidal displacement by np.roll, scored with exact fractions."""
    from fractions import Fraction

    def score(m):
        return Fraction(int(ink[m].sum()), int(ink.sum())) - Fraction(int(negative[m].sum()), int(negative.sum()))

    observed = score(marked)
    h, w = marked.shape
    return sum(score(np.roll(marked, (-dy, -dx), axis=(0, 1))) >= observed for dy in range(h) for dx in range(w))


def test_the_displacement_rank_is_exact():
    rng = np.random.default_rng(7)
    for trial in range(12):
        h, w = (16, 16) if trial % 2 else (12, 20)
        ink = rng.integers(0, 3, size=(h, w)) * (rng.random((h, w)) < 0.3)
        negative = (rng.random((h, w)) < 0.6).astype(np.int64) * (ink == 0)
        boxes = [[x, y, x + rng.uniform(0.1, 0.4), y + rng.uniform(0.1, 0.4)]
                 for x, y in rng.uniform(0, 0.6, size=(int(rng.integers(1, 4)), 2))]
        marked = br.box_union(boxes, (h, w))
        rank = br.displacement_rank(marked, ink, negative)
        assert rank["at_least_as_informed"] == brute_force_rank(marked, ink, negative)
        assert rank["displacement_p"] == rank["at_least_as_informed"] / (h * w)


def test_blind_boxes_pass_the_displacement_rank_at_most_alpha_of_the_time_whatever_the_layout():
    """Over every placement of a layout on the panel torus, a fixed box set reaches p <= a at most a of the time."""
    rng = np.random.default_rng(11)
    h = w = 24
    layouts = {
        "periodic_lines": np.tile((np.arange(h) % 6 < 2)[:, None], (1, w)),
        "dense": rng.random((h, w)) < 0.45,
        "sparse": rng.random((h, w)) < 0.04,
        "one_corner": np.pad(np.ones((8, 8), bool), ((0, 16), (0, 16))),
    }
    blind = {"stripes": [[0, y / h, 1, (y + 2) / h] for y in range(0, h, 6)], "quadrant": [[0, 0, 0.5, 0.5]],
             "central": [[0.25, 0.25, 0.75, 0.75]], "random": [[0.1, 0.2, 0.4, 0.5], [0.6, 0.1, 0.8, 0.9]]}
    for alpha in (0.05, BOUNDS["max_displacement_p"]):
        for name, ink in layouts.items():
            for boxes in blind.values():
                marked = br.box_union(boxes, (h, w))
                passes = 0
                for dy in range(h):
                    for dx in range(w):
                        moved = np.roll(ink, (dy, dx), axis=(0, 1)).astype(np.int64)
                        p = br.displacement_rank(marked, moved, 1 - moved)["displacement_p"]
                        passes += p is not None and p <= alpha
                assert passes <= alpha * h * w, (name, boxes, alpha, passes)


def test_informedness_does_not_penalize_dense_periodic_text():
    """Line boxes on four identical, perfectly periodic lines covering 49% of the panel.

    v4's recall per area cannot exceed 2.1 here. Informedness stays high, and the displacement rank
    counts only the four exact realignments (the panel holds exactly four periods), so it stays tiny.
    """
    ink = np.zeros((256, 256), dtype=bool)
    rows = [(y, y + 34) for y in range(8, 256, 64)]
    for top, bottom in rows:
        for x in range(8, 236, 20):
            ink[top:bottom, x : x + 14] = True
    blank = ~ink & (np.arange(256)[:, None] % 64 < 46)  # supervision: a band around each line
    grid = br.encode_label_pixels(ink, blank, ~ink)
    lines = [[8 / 256, t / 256, 242 / 256, b / 256] for t, b in rows]
    loc = br.localization(lines, grid, displacement=True)
    assert 0.48 < loc["box_union_area"] < 0.5 and loc["recall_per_area"] < 2.1
    assert loc["ink_recall"] == 1.0 and loc["informedness"] > 0.75
    assert loc["at_least_as_informed"] == 4 and loc["displacement_p"] == 4 / 256**2


def localization_check(kind, boxes_per_panel, criteria=V5_CRITERIA):
    grid = pixels_with_ink_top_left()
    key_panels, votes = [], []
    for n, boxes in enumerate(boxes_per_panel):
        pid = f"{n:016x}"
        key_panels.append({"panel_id": pid, "panel_type": kind, "model": PRIMARY, "label_pixels": grid})
        votes.append({"panel_id": pid, "score": 3 if boxes else 0, "stroke_regions_norm_xyxy": boxes or [], "notes": ""})
    result = br.score_verdict({"panels": key_panels}, {"reviewer": "r", "panels": votes}, criteria)
    return next(c for c in result["criteria"] if c["criterion"] == kind + "_spatial_localization"), result


@pytest.mark.parametrize("kind", ["candidate", "known_text_positive"])
@pytest.mark.parametrize(
    ("boxes", "passed", "localized"),
    [
        ([TIGHT, TIGHT, MISS], True, 2),  # one noisy panel out of three is tolerated
        ([TIGHT, MISS], True, 1),  # and out of two
        ([TIGHT, MISS, MISS], False, 1),  # but not two out of three
        ([MISS], False, 0),  # a lone panel called text must localize itself
        ([TIGHT, TIGHT, FRAME], False, 2),  # a frame-wide box fails the kind outright
        ([HALF, HALF, HALF], False, 0),  # the half frame holds every stroke but is not specific
        ([TIGHT] * 4 + [MISS] * 2, True, 4),  # four of six
        ([TIGHT] * 3 + [MISS] * 3, False, 3),  # three of six is not enough
        ([None, None], None, 0),  # nothing called text: unevaluable, which fails
    ],
)
def test_v5_localization_aggregation(kind, boxes, passed, localized):
    check, _ = localization_check(kind, boxes)
    assert check["passed"] is passed and check["value"]["localized"] == localized
    if passed is not None:
        assert check["value"]["required"] == br.localized_required(
            check["value"]["called"], V5_CRITERIA["localization_aggregation"]
        )


def test_each_v5_condition_is_necessary():
    _, result = localization_check("candidate", [TIGHT])
    loc = result["panels"][0]["localization"]
    assert result["panels"][0]["localized"] is True
    assert loc["ink_recall"] == 1.0 and loc["informedness"] == 1.0 and loc["displacement_p"] == 1 / 4096
    for change in ({"min_ink_recall": 1.01}, {"min_informedness": 1.01}, {"max_displacement_p": 0.5 / 4096},
                   {"max_box_union_area": 0.05}):
        stricter = {**V5_CRITERIA, "localization": {**BOUNDS, **change}}
        assert localization_check("candidate", [TIGHT], stricter)[1]["panels"][0]["localized"] is False, change
    # a third of the ink, tightly: informed and specific, but below the recall floor
    third = [[4 / 64, 4 / 64, 12 / 64, 20 / 64]]
    _, result = localization_check("candidate", [third])
    assert result["panels"][0]["localization"]["ink_recall"] == pytest.approx(1 / 3)
    assert BOUNDS["min_ink_recall"] > 1 / 3 and result["panels"][0]["localized"] is False


@pytest.mark.parametrize("kind", ["candidate", "known_text_positive"])
@pytest.mark.parametrize("absent", ["ink", "blank", "negative"])
def test_single_class_labels_never_localize_and_over_area_still_fails(kind, absent):
    patch = np.zeros((128, 128), dtype=bool)
    patch[:32, :32] = True
    empty = np.zeros_like(patch)
    maps = {"ink": patch, "blank": ~patch, "negative": ~patch}
    maps[absent] = empty
    pixels = br.encode_label_pixels(maps["ink"], maps["blank"], maps["negative"])
    good = pixels_with_ink_top_left()
    key = {"panels": [{"panel_id": str(i), "panel_type": kind, "label_pixels": p}
                      for i, p in enumerate((good, good, pixels))]}
    for boxes, over_cap in (([[0, 0, 0.25, 0.25]], 0), (FRAME, 1)):
        vote = {"reviewer": "A", "panels": [{"panel_id": str(i), "score": 3, "stroke_regions_norm_xyxy": b}
                                           for i, b in enumerate((TIGHT, TIGHT, boxes))]}
        result = br.score_verdict(key, vote, V5_CRITERIA)
        assert result["panels"][2]["localized"] is False
        check = next(c for c in result["criteria"] if c["criterion"] == kind + "_spatial_localization")
        assert check["value"] == {"called": 3, "localized": 2, "required": 2, "over_area_cap": over_cap}
        assert check["passed"] is (over_cap == 0)


def test_the_displacement_rank_is_computed_only_for_called_localized_kinds(monkeypatch):
    calls = []
    real = br.displacement_rank
    monkeypatch.setattr(br, "displacement_rank", lambda *a, **k: calls.append(1) or real(*a, **k))
    grid = pixels_with_ink_top_left()
    key = {"panels": [{"panel_id": str(i), "panel_type": kind, "label_pixels": grid}
                      for i, kind in enumerate(("candidate", "known_text_positive", "blank_papyrus", "candidate"))]}
    vote = {"reviewer": "A", "panels": [{"panel_id": str(i), "score": s, "stroke_regions_norm_xyxy": TIGHT if s else []}
                                       for i, s in enumerate((3, 2, 3, 1))]}
    br.score_verdict(key, vote, V5_CRITERIA)
    assert len(calls) == 2


def test_v4_criteria_still_score_v4_keys_unchanged():
    v4, _ = stage1.load_sealed(V4_DIR)
    criteria = {**CRITERIA, **{k: v4["blind_review"]["reader_criteria"][k] for k in ("localization", "localization_aggregation")}}
    ink, blank, _ = label_maps()
    v4_grid = br.encode_label_pixels(ink, blank)
    loc = br.localization([[0.05, 0.05, 0.45, 0.32]], v4_grid)
    assert loc["recall_per_area"] == pytest.approx(64 ** 2 / (26 * 17)) and "informedness" not in loc
    key = {"panels": [{"panel_id": "a", "panel_type": "candidate", "label_pixels": v4_grid}]}
    vote = {"reviewer": "r", "panels": [{"panel_id": "a", "score": 3, "stroke_regions_norm_xyxy": [[0.05, 0.05, 0.45, 0.32]]}]}
    assert br.score_verdict(key, vote, criteria)["panels"][0]["localized"] is True


# ---------------------------------------------------------------- the v6 translation-robust rank

V6 = {"localization_scorer": br.ALIGNMENT_SCORER}
ALPHA = BOUNDS["max_displacement_p"]


def test_v6_keeps_every_v5_reader_threshold():
    assert MANIFEST["blind_review"]["reader_criteria"] == V5_MANIFEST["blind_review"]["reader_criteria"]
    assert MANIFEST["blind_review"]["localization_scorer"] == br.ALIGNMENT_SCORER
    assert "localization_scorer" not in V5_MANIFEST["blind_review"]


def score_field(marked, ink, negative):
    """S(d) = tp(d) * N - fp(d) * I for every toroidal offset d, by np.roll and Python integers (no FFT)."""
    ink_total, negative_total = int(ink.sum()), int(negative.sum())
    h, w = marked.shape
    field = np.zeros((h, w), dtype=object)
    for dy in range(h):
        for dx in range(w):
            moved = np.roll(marked, (dy, dx), axis=(0, 1))
            field[dy, dx] = int(ink[moved].sum()) * negative_total - int(negative[moved].sum()) * ink_total
    return field


def direct_counts(field, radius):
    """(raw, robust) counts from an explicit sorted list of the (2r + 1)^2 wrapped neighbourhood scores."""
    h, w = field.shape
    near = sorted(field[dy % h, dx % w] for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1))
    limit = min(field[0, 0], near[len(near) // 2])
    return int(np.count_nonzero(field >= field[0, 0])), int(np.count_nonzero(field >= limit))


def test_the_alignment_radius_is_the_rounded_256th_of_the_short_side():
    sizes = {(1024, 1024): 4, (64, 64): 0, (127, 4000): 0, (128, 128): 1, (384, 640): 2, (1023, 2000): 4,
             (1152, 1152): 5, (260, 513): 1}
    assert {s: br.alignment_radius(s) for s in sizes} == sizes
    assert br.alignment_radius((MANIFEST["blind_review"]["panel_px"],) * 2) == 4


@pytest.mark.parametrize("shape", [(7, 13), (12, 20), (9, 9), (16, 5)])
def test_the_robust_rank_matches_direct_enumeration_on_weighted_translated_arrays(shape):
    rng = np.random.default_rng(sum(shape))
    h, w = shape
    for _ in range(4):
        boxes = [[x, y, x + rng.uniform(0.15, 0.5), y + rng.uniform(0.15, 0.5)] for x, y in rng.uniform(0, 0.6, size=(2, 2))]
        marked = br.box_union(boxes, shape)
        shift = tuple(int(v) for v in rng.integers(-2, 3, size=2))
        weights = rng.integers(1, 4, size=shape)
        ink = np.roll(marked, shift, axis=(0, 1)) * weights + (rng.random(shape) < 0.1) * rng.integers(1, 3, size=shape)
        negative = (ink == 0) * rng.integers(1, 3, size=shape)
        if not marked.any() or not negative.any():
            continue
        field = score_field(marked, ink, negative)
        for radius in (0, 1, 2, 3, max(shape)):  # the largest wraps the neighbourhood around the torus
            rank = br.displacement_rank(marked, ink, negative, robust=True, radius=radius)
            raw, robust = direct_counts(field, radius)
            assert (rank["at_least_as_informed"], rank["robust_at_least_as_informed"]) == (raw, robust), radius
            assert rank["robust_displacement_p"] == robust / (h * w) and rank["displacement_p"] == raw / (h * w)
            assert rank["alignment_radius"] == radius and robust >= raw
        assert br.displacement_rank(marked, ink, negative, robust=True)["alignment_radius"] == 0
        # radius 0 is the raw identity rank
        zero = br.displacement_rank(marked, ink, negative, robust=True, radius=0)
        assert zero["robust_at_least_as_informed"] == zero["at_least_as_informed"]


def test_the_robust_rank_is_exact_at_the_native_panel_size():
    """1024 px, r = 4: sparse weighted ink 3 px below and 2 px left of the boxes; the field is accumulated
    directly, one np.roll of the union per ink pixel, without any FFT."""
    h = w = 1024
    rng = np.random.default_rng(1024)
    boxes = [[0.10, 0.20, 0.30, 0.26], [0.55, 0.60, 0.80, 0.64]]
    marked = br.box_union(boxes, (h, w))
    ys, xs = np.nonzero(np.roll(marked, (3, -2), axis=(0, 1)))
    pick = rng.choice(ys.size, 80, replace=False)
    ink = np.zeros((h, w), dtype=np.int64)
    ink[ys[pick], xs[pick]] = rng.integers(1, 4, size=80)
    ink[rng.integers(0, h, 16), rng.integers(0, w, 16)] += 1  # stray ink anywhere
    labelled = ink > 0
    negative = (~labelled).astype(np.int64)
    ink_total, negative_total, area = int(ink.sum()), int(negative.sum()), int(marked.sum())
    # flipped[k] = marked[-k]; the union moved by d covers ink pixel p iff flipped[d - p]
    flipped = np.roll(marked[::-1, ::-1], 1, axis=(0, 1))
    tp = np.zeros((h, w), dtype=np.int64)
    covered = np.zeros((h, w), dtype=np.int64)
    for y, x in zip(*np.nonzero(labelled), strict=True):
        moved = np.roll(flipped, (y, x), axis=(0, 1))
        tp += moved * ink[y, x]
        covered += moved
    field = tp * negative_total - (area - covered) * ink_total
    near = np.sort(np.array([field[dy % h, dx % w] for dy in range(-4, 5) for dx in range(-4, 5)]))
    limit = min(int(field[0, 0]), int(near[40]))
    rank = br.displacement_rank(marked, ink, negative, robust=True)
    assert rank["alignment_radius"] == 4
    assert rank["at_least_as_informed"] == int(np.count_nonzero(field >= field[0, 0]))
    assert rank["robust_at_least_as_informed"] == int(np.count_nonzero(field >= limit))
    # the true placement is 3.6 px away: an honest reader still passes the robust rank
    assert rank["robust_displacement_p"] <= ALPHA and rank["displacement_p"] <= ALPHA


EIGHTH_STRIPES = [[0, i / 8, 1, (i + 1) / 8] for i in range(0, 8, 2)]  # the fixed v4_stripes control


def eighth_stripe_labels(seed):
    """Native-size weighted labels, denser inside the stripes, so the identity is the best vertical phase."""
    h = w = 1024
    rng = np.random.default_rng(seed)
    marked = br.box_union(EIGHTH_STRIPES, (h, w))
    ink = (rng.random((h, w)) < np.where(marked, 0.3, 0.1)) * rng.integers(1, 3, size=(h, w))
    negative = (ink == 0) * rng.integers(1, 3, size=(h, w))
    blank = (ink == 0) & (rng.random((h, w)) < 0.5)
    return marked, ink, blank, negative


def test_native_eighth_stripes_pass_the_raw_rank_but_never_the_robust_one():
    """Four full-width boxes one eighth of the panel tall score the same at every horizontal offset and
    repeat every 256 rows, so the raw rank is 1/256 whenever the identity is the best phase. The robust
    rank needs five of the nine nearby phases, all tied across the 1024 columns: at least 5/256."""
    for seed in (0, 1):
        marked, ink, _, negative = eighth_stripe_labels(seed)
        rows = marked[:, 0]
        assert (marked == rows[:, None]).all()
        ink_rows, negative_rows = ink.sum(axis=1), negative.sum(axis=1)
        ink_total, negative_total = int(ink.sum()), int(negative.sum())
        phase = np.array([int(ink_rows[np.roll(rows, dy)].sum()) * negative_total
                          - int(negative_rows[np.roll(rows, dy)].sum()) * ink_total for dy in range(1024)])
        median = int(np.sort(phase[np.arange(-4, 5) % 1024])[4])  # the 81 scores are the nine phases x 9
        rank = br.displacement_rank(marked, ink, negative, robust=True)
        assert rank["at_least_as_informed"] == 1024 * int(np.count_nonzero(phase >= phase[0])) == 4 * 1024
        assert rank["robust_at_least_as_informed"] == 1024 * int(np.count_nonzero(phase >= min(phase[0], median)))
        assert rank["displacement_p"] == 1 / 256 <= ALPHA < 5 / 256 <= rank["robust_displacement_p"]


def stripe_vote_and_key(scorer):
    _, ink, blank, negative = eighth_stripe_labels(0)
    key = {"panels": [{"panel_id": "s", "panel_type": "candidate", "label_pixels": br.encode_label_pixels(ink, blank, negative)}]}
    if scorer:
        key["localization_scorer"] = scorer
    vote = {"reviewer": "r", "panels": [{"panel_id": "s", "score": 3, "stroke_regions_norm_xyxy": EIGHTH_STRIPES}]}
    return key, vote


def test_v5_keys_replay_the_raw_rank_and_v6_keys_gate_on_the_robust_rank():
    v5_key, vote = stripe_vote_and_key(None)
    v5 = br.score_verdict(v5_key, vote, V5_CRITERIA)
    loc = v5["panels"][0]["localization"]
    # v5 replay: raw identity rank only, the same fields as before, and the stripes localize
    assert "localization_scorer" not in v5 and not any(k.startswith(("robust", "alignment")) for k in loc)
    assert loc["displacement_p"] == 1 / 256 and v5["panels"][0]["localized"] is True
    assert loc["ink_recall"] >= BOUNDS["min_ink_recall"] and loc["informedness"] >= BOUNDS["min_informedness"]
    v6_key, vote = stripe_vote_and_key(br.ALIGNMENT_SCORER)
    v6 = br.score_verdict(v6_key, vote, V5_CRITERIA)
    robust = v6["panels"][0]["localization"]
    assert v6["localization_scorer"] == br.ALIGNMENT_SCORER and v6["panels"][0]["localized"] is False
    assert {k: v for k, v in robust.items() if k in loc} == loc  # the raw diagnostics are reported unchanged
    assert robust["alignment_radius"] == 4 and robust["robust_displacement_p"] >= 5 / 256
    assert robust["robust_at_least_as_informed"] == robust["robust_displacement_p"] * 1024**2


def test_unknown_scorers_are_refused_everywhere():
    key, vote = stripe_vote_and_key("translation_robust_displacement_rank_v7")
    with pytest.raises(br.VerdictError, match="unknown localization scorer"):
        br.score_verdict(key, vote, V5_CRITERIA)
    with pytest.raises(ValueError, match="unknown localization scorer"):
        br.write_key(Path("unused.json"), Path("unused_commitment.json"), bundle={"manifest": {"panels": []}},
                     entries=[], extra={"localization_scorer": "raw"})


def issue_six(tmp_path, **stage):
    rng = np.random.default_rng(0)
    ids = [f"{i:016x}" for i in (11, 7, 300, 42, 5, 9001)]
    panels = [(pid, rng.integers(0, 255, size=(64, 64), dtype=np.uint8)) for pid in ids]
    entries = [{"panel_id": pid, "panel_type": kind, "model": PRIMARY,
                "label_pixels": pixels_with_ink_top_left() if kind in ("candidate", "known_text_positive") else None}
               for pid, kind in zip(ids, TYPES)]
    return {**issue(tmp_path, panels, entries, **stage), "ids": ids, "panels": panels}


def test_a_v5_run_replays_raw_through_the_full_unseal_path(tmp_path):
    b = issue_six(tmp_path, manifest=V5_MANIFEST, freeze=V5_FREEZE)
    assert "localization_scorer" not in json.loads(b["key"].read_bytes())
    decision = decide(b, commit_readers(b))
    assert decision["schema"] == br.DECISION_SCHEMA == "stage1-advance-v5" and "localization_scorer" not in decision
    assert decision["stage_id"] == V5_FREEZE["stage_id"] and decision["advance"] is True
    for reader in decision["readers"].values():
        for row in reader["by_model"][PRIMARY]["panels"]:
            assert not any(k.startswith(("robust", "alignment")) for k in row.get("localization", {}))


@pytest.mark.parametrize("stage", ["v6_key_without_scorer", "v5_key_with_scorer"])
def test_unsealing_refuses_a_key_scored_under_another_version(tmp_path, stage):
    if stage == "v6_key_without_scorer":
        b = issue_six(tmp_path, manifest={**MANIFEST, "blind_review": V5_MANIFEST["blind_review"]})
        b["manifest"] = MANIFEST
    else:
        b = issue_six(tmp_path, manifest=MANIFEST, freeze=V5_FREEZE)
        b["manifest"] = V5_MANIFEST
    readers = commit_readers(b)
    with pytest.raises(br.VerdictError, match="localization scorer is not the one this stage sealed"):
        decide(b, readers)
    assert not (ledger(b) / br.DECISION_NAME).exists()


def test_scoring_applies_the_predeclared_reader_criteria(bundle):
    key = json.loads(bundle["key"].read_bytes())
    result = br.score_verdict(key, good_verdict(bundle), CRITERIA)
    by_type = result["by_type"]
    assert by_type["candidate"]["share_scored_text"] == 1.0 and by_type["air_gap"]["share_scored_text"] == 0.0
    assert by_type["candidate"]["median_ink_recall_of_text_panels"] == 1.0
    assert result["all_gating_criteria_passed"] is True and result["unevaluable_gating_criteria"] == []
    gating = {c["criterion"]: c["gating"] for c in result["criteria"]}
    assert gating["blank_papyrus_false_positive"] is False and gating["air_gap_false_positive"] is True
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


# ---------------------------------------------------------------- custody, roster, ballot, decision


def listing(folder):
    return sorted((str(p.relative_to(folder)), p.stat().st_size) for p in folder.rglob("*"))


def test_cli_validate_is_read_only_and_commit_is_explicit(bundle, capsys):
    good = write(bundle, good_verdict(bundle))
    before = listing(bundle["dir"])
    assert cli.main(["verdict-validate", str(bundle["path"]), str(good)]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["committed"] is False and "Nothing was committed" in out.err
    for _ in range(2):
        assert cli.main(["verdict-validate", str(bundle["path"]), str(good)]) == 0
    assert listing(bundle["dir"]) == before
    bad = good_verdict(bundle)
    bad["panels"].pop()
    assert cli.main(["verdict-validate", str(bundle["path"]), str(write(bundle, bad, "bad.json"))]) == 2
    assert "the key stays sealed" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["verdict-validate", str(bundle["path"]), str(good), "--receipt", "x.json"])
    capsys.readouterr()
    custody = ["--custody", str(bundle["custody"])]
    assert cli.main(["verdict-commit", str(bundle["path"]), str(good), *custody]) == 2
    assert "declare the reader roster first" in capsys.readouterr().err
    assert cli.main(["verdict-roster", str(bundle["path"]), "Reader-B", "reader-a", *custody]) == 0
    assert json.loads(capsys.readouterr().out)["declared_readers"] == ["reader-a", "reader-b"]
    receipt_path = bundle["dir"] / "commitment-receipt.json"
    assert cli.main(["verdict-commit", str(bundle["path"]), str(good), "--receipt", str(receipt_path), *custody]) == 0
    assert json.loads(receipt_path.read_text())["committed"] is True
    # every state file is in the custody ledger and nowhere else
    assert not list(bundle["dir"].glob("run/*.verdict")) and len(list(ledger(bundle).glob("*.verdict"))) == 1


def test_the_roster_is_declared_once_and_only_declared_readers_commit(bundle):
    custody = bundle["custody"]
    with pytest.raises(br.VerdictError, match="at least 2"):
        br.declare_roster(bundle["path"], ["solo"], custody=custody)
    with pytest.raises(br.VerdictError, match="distinct after normalization"):
        br.declare_roster(bundle["path"], ["Reader-1", " reader-1 "], custody=custody)
    declared = br.declare_roster(bundle["path"], ["Reader-1", "reader-2"], custody=custody)
    assert declared["declared_readers"] == ["reader-1", "reader-2"]
    assert br.declare_roster(bundle["path"], ["reader-2", "READER-1"], custody=custody) == declared  # no-op
    with pytest.raises(br.VerdictError, match="immutable"):
        br.declare_roster(bundle["path"], ["reader-1", "reader-2", "smoke-test"], custody=custody)
    stray = write(bundle, {**good_verdict(bundle), "reviewer": "smoke-test"}, "stray.json")
    with pytest.raises(br.VerdictError, match="not on the declared roster"):
        br.commit_verdict(bundle["path"], stray, custody=custody)
    first = write(bundle, {**good_verdict(bundle), "reviewer": "Reader-1"}, "reader-1.json")
    assert br.commit_verdict(bundle["path"], first, custody=custody)["committed"] is True
    assert br.commit_verdict(bundle["path"], first, custody=custody)["committed"] is True  # idempotent
    changed = {**good_verdict(bundle), "reviewer": "reader-1"}
    changed["panels"][0]["notes"] = "second look"
    with pytest.raises(br.VerdictError, match="immutable commitment differs"):
        br.commit_verdict(bundle["path"], write(bundle, changed, "reader-1-2.json"), custody=custody)


def test_sealing_needs_every_declared_reader_and_closes_the_ballot(bundle):
    br.declare_roster(bundle["path"], ["reader-a", "reader-b", "reader-c"], custody=bundle["custody"])
    paths = []
    for reader in ("reader-a", "reader-b"):
        path = write(bundle, {**good_verdict(bundle), "reviewer": reader}, reader + ".json")
        br.commit_verdict(bundle["path"], path, custody=bundle["custody"])
        paths.append(path)
    with pytest.raises(br.VerdictError, match="'reader-c' has not committed"):
        br.seal_votes(bundle["path"], custody=bundle["custody"])
    late = write(bundle, {**good_verdict(bundle), "reviewer": "reader-c"}, "reader-c.json")
    br.commit_verdict(bundle["path"], late, custody=bundle["custody"])
    sealed = br.seal_votes(bundle["path"], custody=bundle["custody"])
    assert sealed == br.seal_votes(bundle["path"], custody=bundle["custody"])  # deterministic, idempotent
    assert sealed["declared_readers"] == ["reader-a", "reader-b", "reader-c"]
    statement = json.loads((ledger(bundle) / br.PRE_UNSEAL_NAME).read_bytes())
    stage1.verify_signature(statement, bundle["public"])
    assert statement["custody_statement_sha256"] == bundle["statement_sha256"]
    assert statement["verdict_sha256"] == {r: br.sha256_file(p) for r, p in zip(("reader-a", "reader-b", "reader-c"), (*paths, late))}
    # after sealing nobody can be added, and the declared set is fixed
    with pytest.raises(br.VerdictError, match="immutable"):
        br.declare_roster(bundle["path"], ["reader-a", "reader-b", "reader-c", "reader-d"], custody=bundle["custody"])
    changed = {**good_verdict(bundle), "reviewer": "reader-a"}
    changed["panels"][0]["notes"] = "after seal"
    with pytest.raises(br.VerdictError, match="immutable commitment differs"):
        br.commit_verdict(bundle["path"], write(bundle, changed, "a2.json"), custody=bundle["custody"])


def test_advance_needs_exactly_the_sealed_declared_roster(bundle):
    a, b = commit_readers(bundle, readers=("reader-a", "reader-b"))
    stray = write(bundle, {**good_verdict(bundle), "reviewer": "smoke-test"}, "stray.json")
    with pytest.raises(br.VerdictError, match="not on the declared roster"):
        decide(bundle, [a, b, stray])
    with pytest.raises(br.VerdictError, match="at least two"):
        decide(bundle, [a])
    with pytest.raises(br.VerdictError, match="not on the declared roster"):
        decide(bundle, [a, stray])
    with pytest.raises(br.VerdictError, match="distinct declared readers"):
        decide(bundle, [a, a])
    assert not (ledger(bundle) / br.ANCHOR_NAME).exists() and not (ledger(bundle) / br.DECISION_NAME).exists()
    decision = decide(bundle, [b, a])
    assert decision["declared_readers"] == ["reader-a", "reader-b"] and decision["advance"] is True
    assert decision["schema"] == "stage1-advance-v6" and decision["external_anchor"] == ANCHOR
    assert decision["localization_scorer"] == br.ALIGNMENT_SCORER
    assert decision["custody_statement_sha256"] == bundle["statement_sha256"]
    assert decision["pre_unseal_statement_sha256"] == br.sha256_file(ledger(bundle) / br.PRE_UNSEAL_NAME)
    assert (ledger(bundle) / br.DECISION_NAME).read_bytes() == br.decision_bytes(decision)


def test_advance_refuses_an_unsealed_ballot_or_a_missing_anchor_before_reading_the_key(bundle, monkeypatch):
    votes = commit_readers(bundle, seal=False)
    read = Path.read_bytes

    def guarded(path):
        assert Path(path) != bundle["key"], "opened the panel key"
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(br.VerdictError, match="verdict-seal"):
        decide(bundle, votes)
    br.seal_votes(bundle["path"], custody=bundle["custody"])
    for anchor in ("", "   ", None):
        with pytest.raises(br.VerdictError, match="--anchor"):
            decide(bundle, votes, anchor=anchor)
    assert not (ledger(bundle) / br.ANCHOR_NAME).exists()


def test_replay_returns_the_same_decision_and_rebinding_is_refused(bundle):
    votes = commit_readers(bundle)
    first = decide(bundle, votes)
    assert decide(bundle, votes) == first  # a replay is a byte-identical no-op
    with pytest.raises(br.VerdictError, match="immutable commitment differs: external_anchor.json"):
        decide(bundle, votes, anchor="another anchor")
    # A re-signed receipt (here: other acceptance metadata) cannot yield a second decision either.
    receipt = json.loads(bundle["pixel"].read_bytes())
    del receipt["signature"]
    receipt["repo_head"] = receipt["expected_commit"] = "b" * 40
    stage1.write_json(bundle["pixel"], stage1.sign_artifact(receipt, bundle["signer"]))
    with pytest.raises(br.VerdictError, match="immutable commitment differs: advance_decision.json"):
        decide(bundle, votes)
    assert (ledger(bundle) / br.DECISION_NAME).read_bytes() == br.decision_bytes(first)


def test_committed_readers_cannot_rewrite_or_add_verdicts_after_unseal(bundle):
    readers = commit_readers(bundle)
    assert decide(bundle, readers)["advance"] is True
    changed = good_verdict(bundle)
    changed["panels"][0]["notes"] = "second look"
    with pytest.raises(br.VerdictError):
        br.commit_verdict(bundle["path"], write(bundle, changed), custody=bundle["custody"])
    changed["reviewer"] = "reader-c"
    with pytest.raises(br.VerdictError, match="roster"):
        br.commit_verdict(bundle["path"], write(bundle, changed), custody=bundle["custody"])


def test_copied_public_zip_and_receipt_carry_no_state(bundle):
    """v4 bug: a copied receipt folder opened a second ledger and a second decision."""
    copy_dir = bundle["dir"] / "elsewhere"
    copy_dir.mkdir()
    zip_copy = copy_dir / "renamed.zip"
    shutil.copyfile(bundle["path"], zip_copy)
    for name in ("run_receipt.json", "metrics.json"):
        shutil.copyfile(bundle["pixel"].with_name(name), copy_dir / name)
    first = br.declare_roster(bundle["path"], ["A", "B"], custody=bundle["custody"])
    with pytest.raises(br.VerdictError, match="immutable"):
        br.declare_roster(zip_copy, ["C", "D"], custody=bundle["custody"])
    votes = []
    for name, zip_path in (("A", zip_copy), ("B", bundle["path"])):
        vote = write(bundle, {**good_verdict(bundle), "reviewer": name}, name + ".json")
        commit = br.commit_verdict(zip_path, vote, custody=bundle["custody"])
        assert Path(commit["committed_file"]).parent == ledger(bundle).resolve()
        assert commit["declared_roster_sha256"] == first["declared_roster_sha256"]
        votes.append(vote)
    br.seal_votes(zip_copy, custody=bundle["custody"])
    decision = decide(bundle, votes)
    assert decide({**bundle, "path": zip_copy}, votes, pixel=copy_dir / "run_receipt.json") == decision
    assert sorted(p.name for p in copy_dir.iterdir()) == ["metrics.json", "renamed.zip", "run_receipt.json"]


def test_a_signer_copy_outside_custody_has_no_authority(bundle):
    """v4 bug: a second copy of the signer next to a copied receipt signed a second roster."""
    commit_readers(bundle, seal=False)
    rogue = bundle["dir"] / "rogue" / "run_CUSTODY"
    rogue.mkdir(parents=True)
    shutil.copyfile(bundle["signer"], rogue / bundle["signer"].name)
    with pytest.raises(br.VerdictError, match="not a run custody folder"):
        br.declare_roster(bundle["path"], ["C", "D"], custody=rogue)
    # a renamed or re-labelled custody folder is refused too
    renamed = bundle["dir"] / "custody" / "other_CUSTODY"
    shutil.copytree(bundle["custody"], renamed)
    with pytest.raises(br.VerdictError, match="different run"):
        br.declare_roster(bundle["path"], ["C", "D"], custody=renamed)


def test_a_wholesale_copy_of_custody_is_a_second_authority_only_the_anchor_exposes(bundle, tmp_path):
    """No local check can tell two complete custody copies apart; their ballots differ in digest."""
    clone_root = tmp_path / "clone"
    clone_root.mkdir()
    clone = clone_root / "run_CUSTODY"
    shutil.copytree(bundle["custody"], clone)
    votes = commit_readers(bundle)
    first = decide(bundle, votes)
    br.declare_roster(bundle["path"], ["C", "D"], custody=clone)
    other = []
    for reader in ("C", "D"):
        verdict = {**good_verdict(bundle), "reviewer": reader}
        for row in verdict["panels"]:
            row.update(score=0, stroke_regions_norm_xyxy=[])
        other.append(write(bundle, verdict, reader + "-clone.json"))
        br.commit_verdict(bundle["path"], other[-1], custody=clone)
    br.seal_votes(bundle["path"], custody=clone)
    second = br.unseal_and_score(bundle["path"], other, MANIFEST, FREEZE, bundle["pixel"], custody=clone, anchor=ANCHOR)
    assert first["custody_statement_sha256"] == second["custody_statement_sha256"]
    assert first["pre_unseal_statement_sha256"] != second["pre_unseal_statement_sha256"]
    assert first["advance"] is True and second["advance"] is False
    # Against the first-recorded digests of the anchor log, the clone's ballot is refused offline.
    recorded = {"issuance_sha256": first["custody_statement_sha256"],
                "pre_unseal_sha256": first["pre_unseal_statement_sha256"]}
    assert br.verify_anchor(bundle["path"], custody=bundle["custody"], **recorded)["decision"]["advance"] is True
    with pytest.raises(br.VerdictError, match="not the one recorded first"):
        br.verify_anchor(bundle["path"], custody=clone, **recorded)


def test_a_duplicate_signer_cannot_mint_a_second_issuance_statement(bundle):
    """Only the one deterministic CUSTODY.json per run opens a ledger, whoever holds a signer copy."""
    rogue = bundle["dir"] / "rogue" / "run_CUSTODY"
    rogue.mkdir(parents=True)
    for name in ("signer", "key", "commitment"):
        shutil.copyfile(bundle["layout"][name], rogue / bundle["layout"][name].name)
    statement = json.loads(bundle["layout"]["statement"].read_bytes())
    del statement["signature"]
    for field, value in (("note", "second authority"), ("panel_count", 99), ("extra", True)):
        forged = {**statement, field: value}
        (rogue / br.CUSTODY_STATEMENT_NAME).write_bytes(
            br.benchmark.canonical_json_bytes(stage1.sign_artifact(forged, bundle["signer"])))
        with pytest.raises(br.VerdictError, match="differs from the issuance statement"):
            br.declare_roster(bundle["path"], ["C", "D"], custody=rogue)
        assert not (rogue / br.LEDGER_NAME).exists()
    # Re-signing the exact payload only reproduces the original bytes: a clone, same issuance digest.
    (rogue / br.CUSTODY_STATEMENT_NAME).unlink()
    layout = br.custody_layout(rogue, "run")
    again = br.write_custody_statement(layout, run_id="run", bundle=br.read_bundle(bundle["path"]), signer=bundle["signer"])
    assert again["statement_sha256"] == bundle["statement_sha256"]


def audit_copy(bundle, tmp_path):
    """What the issuer hands the auditor: the custody ZIP contents plus ledger/, never the signer."""
    target = tmp_path / "audit" / bundle["custody"].name
    shutil.copytree(bundle["custody"], target, ignore=shutil.ignore_patterns("*.key", "*.lock"))
    assert not list(target.rglob("*.key"))
    return target


def test_the_auditor_verifies_the_first_recorded_digests_offline_without_signer_or_key(bundle, tmp_path, monkeypatch):
    votes = commit_readers(bundle)
    sealed = br.seal_votes(bundle["path"], custody=bundle["custody"])
    recorded = {"issuance_sha256": bundle["statement_sha256"], "pre_unseal_sha256": sealed["pre_unseal_statement_sha256"]}
    copy_before = audit_copy(bundle, tmp_path)
    decision = decide(bundle, votes)
    copy_after = audit_copy(bundle, tmp_path / "later")
    read = Path.read_bytes

    def guarded(path):
        assert Path(path).name not in (bundle["signer"].name, bundle["key"].name), f"read {path}"
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    snapshot = listing(tmp_path)
    before = br.verify_anchor(bundle["path"], custody=copy_before, **recorded)
    assert before["decision"] is None and before["anchor_record"] is None and before["verified_offline"] is True
    assert before["verdict_sha256"] == {r: br.sha256_file(p) for r, p in zip(("reader-a", "reader-b"), votes)}
    assert any("FIRST" in item for item in before["not_verifiable_offline"])
    after = br.verify_anchor(bundle["path"], custody=copy_after, **recorded)
    assert after["anchor_record"] == ANCHOR and after["decision"]["advance"] is decision["advance"] is True
    assert listing(tmp_path) == snapshot  # read-only
    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(br.VerdictError, match="issuance statement recorded first"):
        br.verify_anchor(bundle["path"], custody=copy_after, **{**recorded, "issuance_sha256": "e" * 64})
    with pytest.raises(br.VerdictError, match="64-hex"):
        br.verify_anchor(bundle["path"], custody=copy_after, **{**recorded, "pre_unseal_sha256": "not-a-digest"})
    # a re-signed decision that names another anchor no longer matches the ledger's anchor record
    path = copy_after / br.LEDGER_NAME / br.DECISION_NAME
    forged = json.loads(path.read_bytes())
    del forged["signature"]
    forged["external_anchor"] = "a later record"
    path.write_bytes(br.decision_bytes(stage1.sign_artifact(forged, bundle["signer"])))
    with pytest.raises(br.VerdictError, match="not made from this ballot"):
        br.verify_anchor(bundle["path"], custody=copy_after, **recorded)


def test_cli_anchor_verify_reports_and_refuses(bundle, tmp_path, capsys):
    commit_readers(bundle)
    sealed = br.seal_votes(bundle["path"], custody=bundle["custody"])
    copy_dir = audit_copy(bundle, tmp_path)
    common = ["stage1-anchor-verify", str(bundle["path"]), "--custody", str(copy_dir),
              "--issuance-sha256", bundle["statement_sha256"]]
    assert cli.main([*common, "--pre-unseal-sha256", sealed["pre_unseal_statement_sha256"]]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["verified_offline"] is True and "Not verifiable offline" in out.err
    assert cli.main([*common, "--pre-unseal-sha256", "0" * 64]) == 2
    assert "ANCHOR VERIFICATION FAILED" in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["missing", "wrong-run", "truncated", "unreadable"])
def test_cli_advance_checks_the_signer_before_any_lock_or_key_read(bundle, fault, monkeypatch, capsys):
    readers = commit_readers(bundle)
    signer = bundle["signer"]
    if fault == "missing":
        signer.unlink()
    elif fault == "wrong-run":
        signer.unlink()
        stage1.create_run_signer(signer)
    elif fault == "truncated":
        signer.write_bytes(b"short")
    elif fault == "unreadable" and os.name == "posix":
        signer.chmod(0)
    read = Path.read_bytes

    def guarded_read(path):
        assert Path(path) != bundle["key"], "opened panel key before signer verification"
        if Path(path) == signer and fault == "unreadable" and (os.name != "posix" or os.geteuid() == 0):
            raise PermissionError("access denied")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    monkeypatch.setattr(br, "FileLock", lambda *a: pytest.fail("locked custody before verifying the signer"))
    code = cli.main([
        "stage1-advance", str(bundle["path"]), *map(str, readers), "--custody", str(bundle["custody"]),
        "--stage-dir", str(STAGE_DIR), "--pixel-receipt", str(bundle["pixel"]), "--anchor", ANCHOR,
    ])
    assert code == 2 and "decision signer" in capsys.readouterr().err
    assert not (ledger(bundle) / br.ANCHOR_NAME).exists()


def test_tampered_custody_statement_or_declaration_is_rejected(bundle):
    votes = commit_readers(bundle, seal=False)
    path = ledger(bundle) / br.DECLARED_ROSTER_NAME
    original = path.read_bytes()
    declaration = json.loads(original)
    declaration["readers"].append("extra")
    path.write_text(json.dumps(declaration))
    with pytest.raises(stage1.Stage1Error, match="signature"):
        br.commit_verdict(bundle["path"], votes[0], custody=bundle["custody"])
    with pytest.raises(stage1.Stage1Error, match="signature"):
        br.seal_votes(bundle["path"], custody=bundle["custody"])
    path.write_bytes(original)
    statement = bundle["layout"]["statement"]
    data = json.loads(statement.read_bytes())
    data["bundle_id"] = "other"
    statement.write_text(json.dumps(data))
    with pytest.raises(stage1.Stage1Error, match="signature"):
        br.seal_votes(bundle["path"], custody=bundle["custody"])


def test_a_tampered_pre_unseal_statement_or_ledger_is_refused(bundle):
    votes = commit_readers(bundle)
    path = ledger(bundle) / br.PRE_UNSEAL_NAME
    statement = json.loads(path.read_bytes())
    del statement["signature"]
    statement["verdict_sha256"]["reader-a"] = "0" * 64
    path.write_bytes(br.benchmark.canonical_json_bytes(stage1.sign_artifact(statement, bundle["signer"])))
    with pytest.raises(br.VerdictError, match="pre-unseal statement differs"):
        decide(bundle, votes)
    # an extra verdict file dropped into the ledger is refused too
    path.unlink()
    (ledger(bundle) / ("0" * 64 + ".verdict")).write_bytes(b"{}")
    with pytest.raises(br.VerdictError, match="not declared"):
        br.seal_votes(bundle["path"], custody=bundle["custody"])


def test_a_receipt_naming_another_custody_statement_is_refused(bundle):
    votes = commit_readers(bundle)
    receipt = json.loads(bundle["pixel"].read_bytes())
    del receipt["signature"]
    receipt["blinded_bundle"]["custody_statement_sha256"] = "f" * 64
    stage1.write_json(bundle["pixel"], stage1.sign_artifact(receipt, bundle["signer"]))
    with pytest.raises(br.VerdictError, match="another custody statement"):
        decide(bundle, votes)


def test_unseal_requires_the_committed_key(bundle):
    paths = commit_readers(bundle)
    key = json.loads(bundle["key"].read_text())
    key["panels"][0]["panel_type"] = "air_gap"
    bundle["key"].write_text(json.dumps(key))
    with pytest.raises(br.VerdictError, match="does not match the SHA-256 committed"):
        decide(bundle, paths)


def test_advance_signs_with_the_seed_verified_before_reading_the_panel_key(bundle, monkeypatch):
    votes = commit_readers(bundle)
    read = Path.read_bytes
    signer_reads = []

    def swap_after_preflight(path):
        if Path(path) == bundle["signer"]:
            signer_reads.append(path)
        if Path(path) == bundle["key"]:
            assert len(signer_reads) == 1
            bundle["signer"].write_bytes(bytes(32))
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", swap_after_preflight)
    decision = decide(bundle, votes)
    stage1.verify_signature(decision, bundle["public"])
    assert len(signer_reads) == 1 and decision["advance"]


def test_cli_flow_seals_anchors_and_decides_in_the_ledger(bundle, capsys):
    custody = ["--custody", str(bundle["custody"])]
    readers = commit_readers(bundle, seal=False)
    common = [*custody, "--stage-dir", str(STAGE_DIR), "--pixel-receipt", str(bundle["pixel"]), "--anchor", ANCHOR]
    assert cli.main(["stage1-advance", str(bundle["path"]), *map(str, readers), *common]) == 2
    assert "verdict-seal" in capsys.readouterr().err
    assert cli.main(["verdict-seal", str(bundle["path"]), *custody]) == 0
    out = capsys.readouterr()
    sealed = json.loads(out.out)
    assert sealed["pre_unseal_statement_sha256"] in out.err and "key is still closed" in out.err
    with pytest.raises(SystemExit):  # the anchor is mandatory
        cli.main(["stage1-advance", str(bundle["path"]), *map(str, readers), *common[:-2]])
    capsys.readouterr()
    copy_out = bundle["dir"] / "scored.json"
    assert cli.main(["verdict-score", str(bundle["path"]), str(readers[0]), *common]) == 2
    assert not (ledger(bundle) / br.DECISION_NAME).exists()
    assert cli.main(["stage1-advance", str(bundle["path"]), *map(str, readers), *common, "--out", str(copy_out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    scored = json.loads(copy_out.read_bytes())
    stage1.verify_signature(scored, bundle["public"])
    assert scored["advance"] is True and scored["stage_id"] == FREEZE["stage_id"]
    assert printed["decision"] == str((ledger(bundle) / br.DECISION_NAME).resolve())
    assert printed["pre_unseal_statement_sha256"] == sealed["pre_unseal_statement_sha256"]
    with pytest.raises(stage1.Stage1Error, match="signature"):
        stage1.verify_signature({**scored, "advance": False}, bundle["public"])


def test_two_passing_readers_cannot_override_failed_signed_pixel_gates(bundle):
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
    readers = commit_readers(bundle)
    code = cli.main([
        "stage1-advance", str(bundle["path"]), *map(str, readers), "--custody", str(bundle["custody"]),
        "--stage-dir", str(STAGE_DIR), "--pixel-receipt", str(bundle["pixel"]), "--anchor", ANCHOR,
    ])
    assert code == 3
    signed = json.loads((ledger(bundle) / br.DECISION_NAME).read_bytes())
    stage1.verify_signature(signed, bundle["public"])
    assert signed["passing_readers"] == 2 and signed["advance"] is False


@pytest.mark.parametrize("field", ["stage_id", "freeze_digest"])
def test_key_bound_to_another_stage_or_freeze_fails_even_with_matching_hashes(tmp_path, field):
    rng = np.random.default_rng(0)
    ids = [f"{i:016x}" for i in (11, 7, 300, 42, 5, 9001)]
    panels = [(pid, rng.integers(0, 255, size=(64, 64), dtype=np.uint8)) for pid in ids]
    entries = [{"panel_id": pid, "panel_type": kind, "model": PRIMARY,
                "label_pixels": pixels_with_ink_top_left() if kind in ("candidate", "known_text_positive") else None}
               for pid, kind in zip(ids, TYPES)]
    issued = issue(tmp_path, panels, entries)
    b = {**issued, "ids": ids, "panels": panels}
    key = json.loads(b["key"].read_bytes())
    key[field] = "different-stage" if field == "stage_id" else "f" * 64
    for target in (b["key"], b["run_key"]):
        stage1.write_json(target, key)
    digest = br.sha256_file(b["key"])
    commitment = json.loads(b["commitment"].read_bytes())
    for target in (b["commitment"], tmp_path / "run_blinded_commitment.json"):
        stage1.write_json(target, {**commitment, "key_sha256": digest})
    b["layout"]["statement"].unlink()
    statement = br.write_custody_statement(b["layout"], run_id="run", bundle=br.read_bundle(b["path"]), signer=b["signer"])
    pixel_evidence(b["pixel"].parent, br.read_bundle(b["path"]), {"key_sha256": digest}, b["signer"],
                   statement["statement_sha256"])
    readers = commit_readers(b)
    with pytest.raises(br.VerdictError, match="key stage/freeze"):
        decide(b, readers)


def test_cli_verifies_the_stage_seal(capsys):
    assert cli.main(["stage1-verify", str(STAGE_DIR), "--allow-uncommitted"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sealed"]["work_unit"] == "rows-0011-0023" and report["verified"] is True
    assert cli.main(["stage1-verify", str(STAGE_DIR), "--allow-uncommitted", "--expected-digest", "0" * 64]) == 2


def test_cli_refuses_to_unseal_under_an_older_protocol(bundle, capsys):
    readers = commit_readers(bundle)
    code = cli.main([
        "stage1-advance", str(bundle["path"]), *map(str, readers), "--custody", str(bundle["custody"]),
        "--stage-dir", str(V4_DIR), "--pixel-receipt", str(bundle["pixel"]), "--anchor", ANCHOR,
    ])
    assert code == 2 and "v6 review protocol" in capsys.readouterr().err
    code = cli.main([  # the rejected v5 seal cannot reach a live decision either
        "stage1-advance", str(bundle["path"]), *map(str, readers), "--custody", str(bundle["custody"]),
        "--stage-dir", str(V5_DIR), "--pixel-receipt", str(bundle["pixel"]), "--anchor", ANCHOR,
    ])
    assert code == 2 and "v6 review protocol" in capsys.readouterr().err
    assert not (ledger(bundle) / br.ANCHOR_NAME).exists()


@pytest.mark.parametrize(
    "bad", ["single", "duplicate", "uncommitted", "changed", "cross_freeze", "cross_stage", "pixel", "commitment"],
)
def test_admission_refuses_before_first_key_read(bundle, bad, monkeypatch):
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
        bundle["pixel"].write_text(json.dumps(
            stage1.sign_artifact({k: v for k, v in receipt.items() if k != "signature"}, bundle["signer"])
        ))
    else:
        committed = json.loads(bundle["commitment"].read_bytes())
        committed["stage_id"] = "other"
        bundle["commitment"].write_text(json.dumps(committed))
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: pytest.fail("key read") if Path(p) == bundle["key"] else read(p))
    with pytest.raises((br.VerdictError, stage1.Stage1Error)):
        decide(bundle, paths, freeze=freeze)


@pytest.mark.parametrize("bad", ["missed_positive", "full_frame_candidate", "primary_missed", "all_good"])
def test_primary_model_and_both_localizations_gate_independently(tmp_path, bad):
    rng = np.random.default_rng(0)
    ids = [f"{i:016x}" for i in (11, 7, 300, 42, 5, 9001)]
    base_panels = [(pid, rng.integers(0, 255, size=(64, 64), dtype=np.uint8)) for pid in ids]
    entries = [{"panel_id": pid, "panel_type": kind, "model": PRIMARY,
                "label_pixels": pixels_with_ink_top_left() if kind in ("candidate", "known_text_positive") else None}
               for pid, kind in zip(ids, TYPES)]
    probe = {"ids": ids, "sha256": "0" * 64}
    verdict = good_verdict(probe)
    if bad == "missed_positive":
        verdict["panels"][2]["stroke_regions_norm_xyxy"] = [[0.65, 0.65, 0.9, 0.9]]
    elif bad == "full_frame_candidate":
        verdict["panels"][0]["stroke_regions_norm_xyxy"] = [[0, 0, 1, 1]]
    elif bad == "primary_missed":
        for row in verdict["panels"][:2]:
            row.update(score=0, stroke_regions_norm_xyxy=[])
    companion_votes = good_verdict(probe)["panels"]
    panels, all_entries = list(base_panels), [dict(e) for e in entries]
    for name in MANIFEST["blind_review"]["reader_criteria"]["companion_models"]:
        for entry in entries:
            pid = entry["panel_id"]
            target = next(v for v in companion_votes if v["panel_id"] == pid)
            all_entries.append({**entry, "panel_id": name + pid, "model": name})
            panels.append((name + pid, panels[0][1]))
            verdict["panels"].append({**target, "panel_id": name + pid})
    issued = issue(tmp_path, panels, all_entries, bundle_name="populated.zip")
    b = {**issued, "ids": [p for p, _ in panels]}
    verdict["bundle_sha256"] = issued["sha256"]
    decision = decide(b, commit_readers(b, verdict))
    assert decision["advance"] is (bad == "all_good")
    for reader in decision["readers"].values():
        assert all(reader["by_model"][k]["all_gating_criteria_passed"] for k in ("argus_v3", "reader_v3"))
