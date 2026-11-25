"""Reader pack v2: keyed reading, the controls, custody, and one plan -> score run end to end."""

from __future__ import annotations

import copy
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vesuvius_lab import blind_review, reader_pack, tifxyz
from vesuvius_lab import reader_pack_v2 as v2
from vesuvius_lab.benchmark import load_json_strict
from vesuvius_lab.reader_pack import PackError
from vesuvius_lab.storage import sha256_file

REPO = Path(__file__).resolve().parents[1]
RULE_DIR = REPO / "configs" / "reviews" / "reader_pack_v2"
PANEL, TILE = 128, 32
WORDS = {"K1": ["ΠΑΝΤΑ", "ΚΑΙ", "ΤΟΝ", "ΛΟΓΟΝ"], "K2": ["ΜΕΝ", "ΘΕΟΣ", "ΧΑΡΙΝ", "ΔΟΞΑ"], "F1": ["ΣΟΦΙΑ", "ΝΟΥΣ"]}
READING = {
    "min_letters": 3, "min_key_share": 0.6, "min_reading_share": 0.6, "length_class_edges": [5, 7, 10],
    "min_windows_read": 5, "min_glyphs_read": 10, "min_key_cover": 0.5, "min_box_precision": 0.2, "permutations": 2000,
}
SCORING = {"called_score_min": 3, "max_p": 0.05, "reading": READING, "false_calls": {"max_rate": 0.0}}


def _script():
    spec = importlib.util.spec_from_file_location("reader_pack_v2_script", REPO / "scripts" / "reader_pack_v2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _script()


# ------------------------------------------------------------------------------------------
# Letters
# ------------------------------------------------------------------------------------------


def test_letters_are_compared_as_greek_capitals_whatever_the_reader_typed():
    assert v2.normalize_glyphs("α̣παντα") == "ΑΠΑΝΤΑ"  # the underdot of an uncertain letter is a mark
    assert v2.normalize_glyphs("CEN? ϲοφία, τόν") == "ΣΕΝΣΟΦΙΑΤΟΝ"  # lunate and Latin sigma, accents, punctuation
    assert v2.normalize_glyphs("KAI TON") == "ΚΑΙΤΟΝ" and v2.normalize_glyphs("123 !") == ""
    notes = "two lines, clear\nREAD: ΠΑΝ ΤΑ\n  read: kai\nnot a reading: ΧΧΧ"
    assert v2.reading_of(notes) == "ΠΑΝΤΑΚΑΙ" and v2.reading_of("looks like text") == ""


def test_letters_read_are_the_longest_run_common_in_order():
    assert v2.common_in_order("ΠΑΝΤΑ", "ΑΠΑΝΤΑ") == 5
    assert v2.common_in_order("ΠΝΤ", "ΠΑΝΤΑ") == 3 and v2.common_in_order("ΤΝΠ", "ΠΑΝΤΑ") == 1
    assert v2.common_in_order("", "ΠΑΝΤΑ") == 0 and v2.common_in_order("ΧΨΩ", "ΠΑΝΤΑ") == 0


def test_keyed_groups_are_read_line_by_line():
    groups = [
        {"glyphs": "ΓΔ", "certain": [True, True], "box_px": [42.0, 70.0, 62.0, 110.0]},
        {"glyphs": "ΕΖ", "certain": [True, False], "box_px": [90.0, 10.0, 110.0, 50.0]},
        {"glyphs": "ΑΒ", "certain": [True, True], "box_px": [40.0, 10.0, 60.0, 50.0]},
    ]
    assert [g["glyphs"] for g in v2.reading_order(groups)] == ["ΑΒ", "ΓΔ", "ΕΖ"]
    key, boxes = v2.window_key(groups, {"row": 0, "col": 0}, PANEL)
    assert key == "ΑΒΓΔΕ" and len(boxes) == 3  # the uncertain zeta is never counted
    assert v2.window_key(groups, {"row": 0, "col": 32}, PANEL)[0] == "ΓΔ"  # the two groups its border cuts are left out


# ------------------------------------------------------------------------------------------
# Controls and bundles
# ------------------------------------------------------------------------------------------


def _field(seed: int, shape=(PANEL, PANEL)) -> np.ndarray:
    return np.random.default_rng(seed).integers(1, 255, size=shape).astype(np.uint8)


def test_the_shuffle_moves_every_tile_and_keeps_every_pixel():
    image, movable = _field(1), np.ones((PANEL, PANEL), dtype=bool)
    movable[:TILE, :TILE] = False  # one tile is off the surface: it stays where it is
    out = v2.scramble_tiles(image, movable, tile_px=TILE, seed=7, min_tiles=12)
    assert np.array_equal(np.sort(out, axis=None), np.sort(image, axis=None))
    assert np.array_equal(out[:TILE, :TILE], image[:TILE, :TILE])
    moved = [
        not np.array_equal(out[r : r + TILE, c : c + TILE], image[r : r + TILE, c : c + TILE])
        for r in range(0, PANEL, TILE) for c in range(0, PANEL, TILE) if (r, c) != (0, 0)
    ]
    assert all(moved) and len(moved) == 15
    assert np.array_equal(out, v2.scramble_tiles(image, movable, tile_px=TILE, seed=7, min_tiles=12))
    assert not np.array_equal(out, v2.scramble_tiles(image, movable, tile_px=TILE, seed=8, min_tiles=12))
    # Codex's 32-pixel block statistic cannot tell a panel from its shuffle; the seams can.
    before, after = v2.nuisance_statistics(image, TILE), v2.nuisance_statistics(out, TILE)
    assert all(before[name] == after[name] for name in ("mean_gray", "bright_fraction", "block_bright_std_32"))
    with pytest.raises(PackError, match="tiles can move"):
        v2.scramble_tiles(image, movable, tile_px=TILE, seed=7, min_tiles=16)
    with pytest.raises(PackError, match="whole number"):
        v2.scramble_tiles(image[:100], movable[:100], tile_px=TILE, seed=7)


def test_rank_matching_keeps_one_panels_values_and_takes_the_others_arrangement():
    values, order_from = _field(2), _field(3)
    shown = np.ones((PANEL, PANEL), dtype=bool)
    shown[:10] = False
    out = v2.rank_matched(values, order_from, shown, seed=5)
    assert np.array_equal(np.sort(out[shown]), np.sort(values[shown])) and np.array_equal(out[~shown], values[~shown])
    # Brighter in the arrangement it was taken from means brighter in the result, ties aside.
    brighter = order_from[shown][:-1] > order_from[shown][1:]
    assert (out[shown][:-1][brighter] >= out[shown][1:][brighter]).all()
    flat = v2.rank_matched(values, np.full_like(values, 9), shown, seed=5)  # all ties: seeded noise, not position
    assert abs(np.corrcoef(flat[shown], np.arange(int(shown.sum())))[0, 1]) < 0.05


def test_the_four_panels_of_a_window_hold_one_histogram():
    shown = np.ones((PANEL, PANEL), dtype=bool)
    shown[:TILE, :TILE] = False
    display = {"low": 0.0, "high": 1.0, "background_gray": 64}
    images = v2.quad_panels(_field(4), _field(5), shown, display=display, tile_px=TILE, min_tiles=12, seed=3)
    assert set(images) == set(v2.QUAD)
    reference = np.sort(images[v2.FORWARD], axis=None)
    assert all(np.array_equal(np.sort(image, axis=None), reference) for image in images.values())
    assert all((image[:TILE, :TILE] == 64).all() for image in images.values())  # one footprint for all four
    assert not np.array_equal(images[v2.FORWARD], images[v2.REVERSED])


def test_bundles_are_blind_review_bundles_with_file_length_taken_out(tmp_path):
    panels = [("bb", _field(6)), ("aa", np.zeros((PANEL, PANEL), dtype=np.uint8))]
    binding = {"stage_id": "s", "freeze_digest": "f" * 64}
    kwargs = {"bundle_id": "x", "pixel_size_um": 9.366, "binding": binding}
    same = v2.write_bundle(tmp_path / "same.zip", panels, compress_level=None, **kwargs)
    blind_review.write_bundle(tmp_path / "v1.zip", panels, public_key=reader_pack.NO_DECISION_KEY, **kwargs)
    assert (tmp_path / "same.zip").read_bytes() == (tmp_path / "v1.zip").read_bytes()
    assert len(same["png_lengths"]) == 2  # compressed, a flat panel is far shorter than a busy one
    stored = v2.write_bundle(tmp_path / "stored.zip", panels, compress_level=0, **kwargs)
    assert len(stored["png_lengths"]) == 1
    read = blind_review.read_bundle(tmp_path / "stored.zip")
    assert read["sha256"] == stored["sha256"] and read["panel_ids"] == ["aa", "bb"]
    with zipfile.ZipFile(tmp_path / "stored.zip") as archive:
        image = np.array(Image.open(archive.open("panels/bb.png")))
    assert np.array_equal(image, panels[0][1])
    with pytest.raises(PackError, match="one shape"):
        v2.write_bundle(tmp_path / "bad.zip", [("a", _field(1)), ("b", _field(1, (64, 64)))], compress_level=0, **kwargs)


# ------------------------------------------------------------------------------------------
# The gates
# ------------------------------------------------------------------------------------------


def _answers(keys, reads, *, called=True, localized=True):
    return [
        {"pair": f"w{i}", "key": key, "read": read, "called": called, "localized": localized}
        for i, (key, read) in enumerate(zip(keys, reads, strict=True))
    ]


KEYS = ["ΠΑΝΤΑ", "ΚΑΙ", "ΤΟΝ", "ΛΟΓΟΝ", "ΜΕΝ", "ΘΕΟΣ", "ΧΑΡΙΝ", "ΔΟΞΑ"]


def test_a_window_is_read_only_when_most_of_its_letters_and_most_of_what_was_written_agree():
    def read(written, key):
        return v2.letters_read(written, key, READING)

    assert read("ΠΑΝΤΑ", "ΠΑΝΤΑ") == 5 and read("ΠΑΝΤ", "ΠΑΝΤΑ") == 4 and read("ΠΝΤ", "ΠΑΝΤΑ") == 3
    assert read("ΠΑ", "ΠΑΝΤΑ") == 0  # two of five letters is not a reading
    assert read("ΚΑΙ", "ΚΑΙ") == 3 and read("ΚΑ", "ΚΑΙ") == 0  # a three-letter key is read whole or not at all
    assert read("ΠΑΝΤΑΧΨΩ", "ΠΑΝΤΑ") == 5  # three letters the key does not hold are forgiven
    assert read("ΠΑΝΤΑΧΨΩΞΖ", "ΠΑΝΤΑ") == 0  # five are not: half of what was written is not there
    # The alphabet written out names every letter of every key in some order, and reads nothing.
    alphabet = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ" * 3
    assert v2.common_in_order(alphabet, "ΛΟΓΟΝ") == 5 and read(alphabet, "ΛΟΓΟΝ") == 0
    assert read("", "ΠΑΝΤΑ") == 0 and read("ΧΨΩ", "ΠΑΝΤΑ") == 0
    assert [v2.length_class(key, [5, 7, 10]) for key in ("ΚΑΙ", "ΘΕΟΣ", "ΠΑΝΤΑ", "ΑΝΘΡΩΠΟΣ", "ΦΙΛΟΣΟΦΙΑΝ")] == [0, 0, 1, 2, 3]


def test_reading_gate_passes_a_reader_that_names_the_letters_of_each_window():
    gate = v2.reading_gate(_answers(KEYS, KEYS), SCORING, seed=1)
    assert (gate["answered"], gate["windows_read"]) == (8, 8) and gate["glyphs_read"] == gate["keyed_glyphs"] == 32
    # Five keys under five letters and three of five: 5! x 3! re-pairings, and only its own reads all 32.
    assert (gate["repairings"], gate["repairing_method"], gate["repairing_p"]) == (720, "every re-pairing", 1 / 720)
    assert gate["passes"]
    partial = ["ΠΑΝΤ", "ΚΑΙ", "ΤΟΝ", "ΛΟΓΟ", "ΜΕΝ", "ΘΕΟ", "", ""]  # a letter short here and there, two windows blank
    gate = v2.reading_gate(_answers(KEYS, partial), SCORING, seed=1)
    assert (gate["windows_read"], gate["glyphs_read"]) == (6, 20) and gate["repairing_p"] < 0.01 and gate["passes"]
    # It answers only six windows; the keys are still re-paired among all eight.
    six = _answers(KEYS, KEYS)
    for answer in six[6:]:
        answer["called"] = False
    gate = v2.reading_gate(six, SCORING, seed=1)
    assert (gate["answered"], gate["windows_read"], gate["repairings"]) == (6, 6, 720) and gate["passes"]


def test_reading_gate_fails_readers_that_do_not_read():
    # One string on every window reads the same under every re-pairing, whatever it happens to match.
    constant = v2.reading_gate(_answers(KEYS, ["ΚΑΙ"] * 8), SCORING, seed=1)
    assert (constant["windows_read"], constant["glyphs_read"], constant["repairing_p"]) == (1, 3, 1.0)
    # A long string of likely letters shares letters with every key and reads none of them.
    likely = v2.reading_gate(_answers(KEYS, ["ΚΑΙΤΟΝΛΟΓΟΝ"] * 8), SCORING, seed=1)
    assert likely["glyphs_read"] == 0 and likely["repairing_p"] == 1.0 and not likely["passes"]
    # The right letters on the wrong windows.
    shifted = v2.reading_gate(_answers(KEYS, KEYS[1:] + KEYS[:1]), SCORING, seed=1)
    assert shifted["windows_read"] == 0 and shifted["repairing_p"] == 1.0 and not shifted["passes"]
    # Right letters, but nothing called, or boxes that are not on the letters.
    assert not v2.reading_gate(_answers(KEYS, KEYS, called=False), SCORING, seed=1)["passes"]
    loose = v2.reading_gate(_answers(KEYS, KEYS, localized=False), SCORING, seed=1)
    assert loose["answered"] == 0 and loose["repairing_p"] == 1.0 and not loose["passes"]
    # Four windows read: under the floor of five, however well.
    four = v2.reading_gate(_answers(KEYS, KEYS[:4] + [""] * 4), SCORING, seed=1)
    assert four["windows_read"] == 4 and four["repairing_p"] < 0.05 and not four["passes"]
    # A pack too small for the re-pairing test: five windows in classes of three and two give
    # twelve re-pairings, so the best p there is is 1/12, and a perfect reader cannot pass it.
    small = v2.reading_gate(_answers(KEYS[:5], KEYS[:5]), SCORING, seed=1)
    assert (small["windows_read"], small["repairings"], small["repairing_p"]) == (5, 12, 1 / 12) and not small["passes"]


def test_a_reader_that_writes_likely_greek_of_the_right_length_does_not_qualify():
    """The derivation the rule quotes: 300 simulated packs, letters drawn at Greek frequencies.

    The made-up reader knows how many letters each window holds and which letters are common, and
    writes that many likely letters on every window, perfectly boxed. The keys are independent
    draws too, so this measures chance agreement of letter strings, not of Greek words.
    """
    letters = list("ΑΟΕΙΝΤΣΗΥΡΠΚΜΛΩΔΘΓΧΦΒΞΖΨ")
    weights = np.array([11, 9.5, 9, 8.5, 8, 8, 7, 5, 4.5, 4.5, 4, 4, 3.5, 3.5, 3.5, 2.5, 1.5, 1.5, 1, 1, 0.5, 0.5, 0.3, 0.2])
    weights = weights / weights.sum()
    rng = np.random.default_rng(20261125)
    scoring = {**SCORING, "reading": {**READING, "permutations": 200}}

    def draw(length):
        return "".join(rng.choice(letters, size=length, p=weights))

    qualified, most_read, windows_read = 0, 0, 0
    for pack in range(300):
        keys = [draw(int(rng.integers(3, 9))) for _ in range(20)]
        gate = v2.reading_gate(_answers(keys, [draw(len(key)) for key in keys]), scoring, seed=pack)
        qualified += gate["passes"]
        most_read = max(most_read, gate["windows_read"])
        windows_read += gate["windows_read"]
    # The numbers configs/reviews/reader_pack_v2/rule.json quotes: never qualified, never more than
    # one window of a pack, 27 of 6,000 windows read by chance.
    assert (qualified, most_read, windows_read) == (0, 1, 27)


def test_boxes_must_sit_on_the_keyed_letters():
    key_boxes, shape = [[40.0, 20.0, 70.0, 60.0]], (PANEL, PANEL)  # the keyed letters fill 7% of the panel
    on_letters = [[18 / PANEL, 38 / PANEL, 64 / PANEL, 74 / PANEL]]
    assert v2.localized(on_letters, key_boxes, shape, READING)
    assert not v2.localized([[0.0, 0.0, 1.0, 1.0]], key_boxes, shape, READING)  # one box around a sparse panel
    assert not v2.localized([[0.0, 0.0, 0.1, 0.1]], key_boxes, shape, READING)  # a tight box somewhere else
    assert not v2.localized([[20 / PANEL, 40 / PANEL, 35 / PANEL, 70 / PANEL]], key_boxes, shape, READING)  # a third of them
    assert not v2.localized([], key_boxes, shape, READING) and not v2.localized(on_letters, [], shape, READING)
    # Where the keyed letters fill a fifth of the panel or more, one box around everything does sit
    # mostly on letters and counts: the test is about sparse panels, which is where it can be gamed.
    assert v2.localized([[0.0, 0.0, 1.0, 1.0]], [[40.0, 20.0, 90.0, 100.0]], shape, READING)


def test_false_calls_are_counted_by_window_not_by_panel():
    clean = {f"w{i}": [1, 2, 0] for i in range(20)}
    gate = v2.false_call_gate(clean, SCORING)
    assert (gate["windows"], gate["control_panels"], gate["windows_with_a_called_control"]) == (20, 60, 0)
    assert gate["passes"] and gate["rate_upper_95"] == 0.1391  # twenty clean windows, not sixty clean trials
    one_window = {**clean, "w3": [3, 3, 3]}
    gate = v2.false_call_gate(one_window, SCORING)
    assert (gate["control_panels_called"], gate["windows_with_a_called_control"]) == (3, 1) and not gate["passes"]
    assert gate["rate_upper_95"] == 0.2161
    lenient = {**SCORING, "false_calls": {"max_rate": 0.05}}
    assert v2.false_call_gate(one_window, lenient)["passes"]
    assert not v2.false_call_gate({}, SCORING)["passes"] and v2.rate_upper_95(0, 0) is None


def test_windows_frame_whole_keyed_groups():
    def group(row, col, letters="ΑΒΓ"):
        return {"glyphs": letters, "certain": [True] * len(letters), "box_px": [row, col, row + 40.0, col + 70.0]}

    groups = [group(40, 20), group(40, 150, "ΑΒΓΔΕ"), group(40, 300, "ΑΒ"), group(40, 420)]
    shown = np.ones((PANEL, 512), dtype=bool)
    shown[:, 384:] = False
    kwargs = {"panel_px": PANEL, "lattice_px": 32, "min_shown_fraction": 0.9, "max_windows": 4}
    windows = v2.glyph_windows(groups, shown, min_keyed_glyphs=3, **kwargs)
    # Five letters first; the two-letter group is too short; the last group is off the surface.
    assert [(w["col"], w["keyed_glyphs"]) for w in windows] == [(128, 5), (0, 3)]
    assert v2.glyph_windows(groups, shown, min_keyed_glyphs=2, **kwargs)[2]["col"] == 256
    assert v2.glyph_windows(groups, shown[:100], min_keyed_glyphs=2, **kwargs) == []


# ------------------------------------------------------------------------------------------
# The committed rule, and custody
# ------------------------------------------------------------------------------------------


def test_committed_rule_is_unfrozen_and_quotes_numbers_the_code_reproduces():
    loaded = v2.load_rule(RULE_DIR)
    rule = loaded["rule"]
    assert loaded["frozen"] is False and "NOT frozen" in rule["standing"]
    assert rule["scoring"]["called_score_min"] == 3 and 0 < rule["scoring"]["max_p"] <= 0.05
    assert rule["selection"]["min_pairs"] >= 20 and rule["readers"] == {**rule["readers"], "min_qualified": 2, "min_families": 2}
    assert rule["bundle"]["review_png_compress_level"] == 0 and v2.context_px(rule) == 4271
    assert rule["panel_px"] % rule["controls"]["scramble"]["tile_px"] == 0
    assert rule["controls"]["scramble"]["tile_px"] % v2.BLOCK_PX == 0  # or the block statistic would not tie
    assert {"PHerc1447", "PHerc0841"} <= set(rule["forbidden_scrolls"])
    quoted = {k: v for k, v in rule["derivations"]["false_calls"].items() if k != "note"}
    computed = v2.power_table(rule["scoring"], rule["selection"]["min_pairs"])
    assert quoted == {k: computed[k] for k in quoted}
    with_keys = v2.power_table(rule["scoring"], 20, ["ΚΑΙ"] * 8 + ["ΠΑΝΤΑ"] * 6 + ["ΑΝΘΡΩΠΟΣ"] * 4 + ["ΦΙΛΟΣΟΦΙΑΝ"] * 2)
    assert with_keys["windows_by_key_length_class"] == [8, 6, 4, 2]
    assert with_keys["repairings_if_every_window_is_read"] == 40320 * 720 * 24 * 2 > 10**9  # "over a billion"
    reading = rule["scoring"]["reading"]
    assert reading["min_windows_read"] >= 5 and reading["min_glyphs_read"] == 10 and reading["min_letters"] == 3


def test_nothing_derived_from_a_key_is_in_the_repository_before_an_issue_closes(tmp_path):
    assert v2.repo_custody_problems(RULE_DIR) == []
    issue = tmp_path / "issues" / "i1"
    issue.mkdir(parents=True)
    (issue / "sources.json").write_text("{}", encoding="utf-8")
    assert v2.repo_custody_problems(tmp_path) == []
    for name in ("key.json", "window_scores.json", "glyph_key_k1.json"):
        (issue / name).write_text("{}", encoding="utf-8")
    assert len(v2.repo_custody_problems(tmp_path)) == 3
    (issue / "ISSUED.json").write_text(json.dumps({"readers": {"a": {}, "b": {}}}), encoding="utf-8")
    (issue / "CLOSED.json").write_text(json.dumps({"readers_finished": ["a"]}), encoding="utf-8")
    assert len(v2.repo_custody_problems(tmp_path)) == 3  # one reader has not finished
    (issue / "CLOSED.json").write_text(json.dumps({"readers_finished": ["a", "b"]}), encoding="utf-8")
    assert v2.repo_custody_problems(tmp_path) == []


def test_key_derived_output_is_refused_inside_a_work_tree(tmp_path):
    assert v2.inside_git(REPO / "configs") == REPO and v2.inside_git(tmp_path) is None
    checkout = tmp_path / "checkout"
    (checkout / "sub").mkdir(parents=True)
    (checkout / ".git").write_text("gitdir: elsewhere", encoding="utf-8")  # a linked worktree has a .git file
    with pytest.raises(PackError, match="inside the repository"):
        v2.refuse_inside_git(checkout / "sub" / "scored.json", "a scored key")
    v2.refuse_inside_git(tmp_path / "out" / "scored.json", "a scored key")


# ------------------------------------------------------------------------------------------
# A synthetic issue
# ------------------------------------------------------------------------------------------


def _mesh(valid: np.ndarray, stride: int = 16) -> tifxyz.Tifxyz:
    rows, cols = np.mgrid[0 : valid.shape[0], 0 : valid.shape[1]].astype(np.float32)
    xyz = np.stack([100 + cols * stride, 100 + rows * stride, np.full(valid.shape, 500, dtype=np.float32)])
    xyz[:, ~valid] = -1
    meta = {"format": "tifxyz", "scale": [1 / stride, 1 / stride]}
    return tifxyz.Tifxyz(xyz=xyz.astype(np.float32), valid=valid, stride=float(stride), meta=meta)


def _save(path: Path, payload) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, np.ndarray):
        Image.fromarray(payload).save(path)
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return {"path": path.relative_to(path.parents[1]).as_posix(), "sha256": sha256_file(path)}


def _renders(rng, words, shape):
    """A forward render with a bright bar per keyed letter, a reversed one with none, and the key."""
    forward = rng.integers(40, 80, size=shape).astype(np.uint8)
    groups = []
    for cell, word in enumerate(words):
        left = cell * PANEL + 20
        for index in range(len(word)):
            forward[44:86, left + index * 16 : left + index * 16 + 8] = 235
        groups.append({"text": word, "box_px": [40, left, 90, left + 80]})
    reverse = rng.integers(40, 80, size=shape).astype(np.uint8)
    key = {"format": v2.GLYPH_KEY_FORMAT, "provenance": "synthetic fixture", "groups": groups}
    return forward, reverse, key


@pytest.fixture
def synthetic(tmp_path):
    """A rule sized for small panels, a data root with four sources, and the issue that pins them."""
    rule = load_json_strict(RULE_DIR / "rule.json")
    rule["panel_px"] = PANEL
    rule["selection"].update(lattice_px=32, min_keyed_glyphs=2, max_windows_per_source=4, min_pairs=6, max_pairs=8)
    rule["controls"]["scramble"].update(tile_px=TILE, min_movable_tiles=12)
    rule["canary"].update(text_panels=2, blank_panels=2)
    rule["context"]["side_mm"] = 2.398  # 256 pixels at 9.366 um
    rule["scoring"]["reading"]["permutations"] = 2000
    rule_dir = tmp_path / "rule"
    rule_dir.mkdir()
    (rule_dir / v2.RULE_NAME).write_text(json.dumps(rule), encoding="utf-8")

    rng = np.random.default_rng(11)
    root = tmp_path / "data"
    sources = []
    for name, scroll, seen, pixel in (("K1", "ScrollK", True, 9.366), ("K2", "ScrollL", False, 9.362)):
        forward, reverse, key = _renders(rng, WORDS[name], (PANEL, 4 * PANEL))
        traced = np.ones((PANEL // 16 + 1, 4 * PANEL // 16 + 1), dtype=bool)
        if name == "K2":
            traced[1, 1] = False  # the first 32-pixel tile of its first window is off the surface
        folder = root / name.lower()
        tifxyz.write_tifxyz(folder / "mesh", _mesh(traced))
        sources.append(
            {
                "name": name, "use": "qualifying", "scroll": scroll, "segment": name.lower(),
                "pixel_size_um": pixel, "seen_in_training": seen,
                "surface": {
                    "mesh": f"{name.lower()}/mesh",
                    "content_sha256": tifxyz.content_sha256(tifxyz.read_tifxyz(folder / "mesh")),
                    "crop": {"rows": [0, PANEL], "cols": [0, 4 * PANEL]},
                },
                "renders": {"forward": _save(folder / "forward.tif", forward), "reversed": _save(folder / "reversed.tif", reverse)},
                "glyph_key": _save(folder / "glyph_key.json", key),
            }
        )
    forward, reverse, key = _renders(rng, WORDS["F1"], (PANEL, 2 * PANEL))
    forward[:8], reverse[:8] = 0, 0  # the fitted pieces never reached the top rows
    sources.append(
        {
            "name": "F1", "use": "fitted_surface", "scroll": "ScrollK", "segment": "f1", "pixel_size_um": 9.366,
            "seen_in_training": True,
            "renders": {
                "fitted_forward": _save(root / "f1" / "forward.tif", forward),
                "fitted_reversed": _save(root / "f1" / "reversed.tif", reverse),
            },
            "glyph_key": _save(root / "f1" / "glyph_key.json", key),
        }
    )
    sources.append(
        {
            "name": "P1", "use": "proposals", "scroll": "ScrollL", "segment": "p1", "pixel_size_um": 9.366,
            "seen_in_training": "unknown",
            "renders": {
                "proposal": _save(root / "p1" / "forward.tif", rng.integers(40, 200, size=(300, 300)).astype(np.uint8)),
                "proposal_reversed": _save(root / "p1" / "reversed.tif", rng.integers(40, 80, size=(300, 300)).astype(np.uint8)),
            },
            "windows": [{"centre_row": 150, "centre_col": 150}],
        }
    )
    issue = {"issue_id": "synthetic", "model": "stand_in_detector", "readers": ["a", "b", "c"], "sources": sources}
    issue_path = tmp_path / "issue.json"
    issue_path.write_text(json.dumps(issue), encoding="utf-8")
    return {"rule_dir": rule_dir, "rule": rule, "root": root, "issue": issue, "issue_path": issue_path, "out": tmp_path / "out"}


def _run(synthetic, command, *extra):
    common = ["--rule-dir", str(synthetic["rule_dir"])]
    if command in ("plan", "issue"):
        common += ["--issue", str(synthetic["issue_path"]), "--data-root", str(synthetic["root"])]
    return script.main([command, *common, *extra])


def _review_panels(synthetic):
    """The review panels as the builder plays them, with stand-in ids."""
    rule, issue = synthetic["rule"], synthetic["issue"]
    digest = v2.issue_sha256(v2.load_rule(synthetic["rule_dir"])["sha256"], issue)
    panels = v2.assemble(rule, issue, v2.load_rasters(rule, issue, synthetic["root"]), digest)
    review = [{**panel, "panel_id": f"p{index:03d}"} for index, panel in enumerate(panels["review"])]
    for panel in review:
        panel["statistics"] = {**panel["statistics"], "png_bytes": float(len(v2.png_bytes(panel["image"], 0)))}
    return review, panels["context"]


def test_issue_validation_refuses_sealed_held_out_and_unread_scrolls(synthetic):
    rule, issue = synthetic["rule"], synthetic["issue"]
    v2.validate_issue(rule, issue)

    def changed(index, **fields):
        other = copy.deepcopy(issue)
        other["sources"][index].update(fields)
        return other

    for scroll, why in (("PHerc1447", "sealed"), ("PHerc 0841", "held out"), ("PHerc0813", "unread First Letters"), ("pherc1203", "unread")):
        with pytest.raises(PackError, match=why):
            v2.validate_issue(rule, changed(0, scroll=scroll))
    with pytest.raises(PackError, match="same segment"):
        v2.validate_issue(rule, changed(2, segment="k1"))  # the fitted class would repeat K1's letters
    with pytest.raises(PackError, match="trained on"):
        v2.validate_issue(rule, changed(0, seen_in_training=None))
    for field, why in (("glyph_key", "glyph key"), ("surface", "mesh")):
        other = copy.deepcopy(issue)
        del other["sources"][0][field]
        with pytest.raises(PackError, match=why):
            v2.validate_issue(rule, other)
    with pytest.raises(PackError, match="renders"):
        v2.validate_issue(rule, changed(0, renders={"forward": {}}))
    with pytest.raises(PackError, match="reader slots"):
        v2.validate_issue(rule, {**issue, "readers": ["a"]})
    with pytest.raises(PackError, match="one detector"):
        v2.validate_issue(rule, {**issue, "model": " "})


def test_readers_that_cannot_read_never_qualify_and_a_rule_that_lets_one_in_is_refused(synthetic):
    review, context = _review_panels(synthetic)
    assert (len(review), len(context)) == (8 * 4 + 2 * 2, 2)
    forward = {p["pair"]: p for p in review if p["role"] == v2.FORWARD}
    assert sorted(p["key"] for p in forward.values()) == sorted(WORDS["K1"] + WORDS["K2"])
    assert forward["K2#3"]["shown_fraction"] < 1.0  # the window with a tile off the surface is still issued
    table = v2.made_up_readers(review, synthetic["rule"]["scoring"], seed=1)
    readers = table["readers"]
    assert len(readers) == 5 + 2 * len(v2.STATISTICS) and not any(row["qualifies"] for row in readers.values())
    v2.refuse_passable(table)
    # The two Codex named: brightness alone, and the 32-pixel block statistic.
    for name in ("mean_gray:higher_scores_higher", "bright_fraction:higher_scores_higher", "block_bright_std_32:higher_scores_higher"):
        assert readers[name]["repairing_p"] > 0.05 and readers[name]["windows_read"] <= 1 and not readers[name]["qualifies"], name
    # Codex's scorer wins the old sign test in every window without one call. It reads nothing.
    attack = readers["forward_1_controls_0"]
    assert attack["reported_only"]["contrast_p"] == 1 / 2**8 and attack["glyphs_read"] == 0 and not attack["qualifies"]
    # Every window's brightness ties across its four panels, so a brightness reader calls all four or none.
    assert readers["mean_gray:higher_scores_higher"]["reported_only"]["calls_p"] == 1.0
    # Two that call like a perfect reader and write without reading.
    for name in ("likely_letters_of_the_right_length", "letters_of_another_window_of_that_length"):
        assert readers[name]["windows_with_a_called_control"] == 0 and readers[name]["reported_only"]["calls_p"] == 1 / 2**8
        assert readers[name]["windows_read"] == 0 and not readers[name]["qualifies"], name
    # Take the reading gate out of the rule and a reader that calls nothing qualifies: issuing is refused.
    no_reading = copy.deepcopy(synthetic["rule"]["scoring"])
    no_reading["max_p"] = 1.0
    no_reading["reading"].update(min_glyphs_read=0, min_windows_read=0)
    weak = v2.made_up_readers(review, no_reading, seed=1)
    assert weak["readers"]["calls_nothing"]["qualifies"]
    with pytest.raises(PackError, match="cannot read would qualify"):
        v2.refuse_passable(weak)


# ------------------------------------------------------------------------------------------
# End to end
# ------------------------------------------------------------------------------------------


def _boxes(panel) -> list[list[float]]:
    height, width = panel["shape"]
    return [[max(c0 / width, 0.0), max(r0 / height, 0.0), min(c1 / width, 1.0), min(r1 / height, 1.0)] for r0, c0, r1, c1 in panel["key_boxes"]]


def _oracle(panel) -> dict:
    """A reader that reads: calls what holds keyed letters, writes them, and boxes them."""
    if panel["key"]:
        return {"panel_id": panel["panel_id"], "score": 3, "stroke_regions_norm_xyxy": _boxes(panel), "notes": f"clear\nREAD: {panel['key']}"}
    score = 1 if panel["role"] in v2.CONTROLS else 0
    regions = [[0.0, 0.0, 1.0, 1.0]] if score else []
    return {"panel_id": panel["panel_id"], "score": score, "stroke_regions_norm_xyxy": regions, "notes": ""}


def _answer(path: Path, bundle_path: Path, reviewer: str, panels: list[dict], entry=_oracle) -> Path:
    bundle = blind_review.read_bundle(bundle_path)
    verdict = {
        "bundle_sha256": bundle["sha256"],
        "stage_binding_sha256": bundle["manifest"]["stage_binding_sha256"],
        "reviewer": reviewer,
        "independent": True,
        "panels": [entry(panel) for panel in panels],
    }
    path.write_text(json.dumps(verdict), encoding="utf-8")
    return path


def _calls_everything(panel) -> dict:
    return {"panel_id": panel["panel_id"], "score": 3, "stroke_regions_norm_xyxy": [[0.0, 0.0, 1.0, 1.0]], "notes": "READ: ΑΒΓ"}


def test_plan_freeze_issue_release_and_score_end_to_end(synthetic, tmp_path, capsys):
    assert _run(synthetic, "plan") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["rule_frozen"] is False and plan["made_up_readers_qualifying"] == [] and plan["made_up_readers_played"] == 21
    assert plan["power"]["repairings_if_every_window_is_read"] == 720 and plan["power"]["windows"] == 8
    assert (plan["review_panels_per_reader"], plan["context_panels_per_reader"], plan["keyed_letters"]) == (36, 2, 32)
    assert plan["windows_by_source"] == {"K1": 4, "K2": 4} and plan["by_role"]["forward_scrambled"] == 8
    assert not synthetic["out"].exists()

    # A pack is issued only on a frozen rule, and a rule is frozen once.
    issue = ["--out-dir", str(synthetic["out"]), "--run-id", "run1"]
    assert _run(synthetic, "issue", *issue) == 2 and "not frozen" in capsys.readouterr().err
    assert _run(synthetic, "freeze", "--audit", "synthetic audit") == 0
    assert _run(synthetic, "freeze", "--audit", "again") == 2
    assert _run(synthetic, "issue", *issue) == 0
    assert _run(synthetic, "issue", *issue) == 2
    capsys.readouterr()

    run = synthetic["out"] / "run1"
    issued = load_json_strict(run / "ISSUED.json")
    key = load_json_strict(run / "sealed" / "key.json")  # the test plays the issuing team and the readers
    assert issued["made_up_readers_qualifying"] == [] and issued["key_sha256"] == sha256_file(run / "sealed" / "key.json")
    ids = {slot: issued["readers"][slot]["reader_id"] for slot in "abc"}
    assert all(ids[slot].startswith(f"{slot}-") for slot in "abc") and len(set(ids.values())) == 3
    for slot in "abc":
        folder, held = run / "issue" / f"reader_{slot}", run / "held" / f"reader_{slot}"
        # A reader starts with its own canary and its brief. The review is held back.
        assert sorted(p.name for p in folder.iterdir()) == ["READER_BRIEF.txt", "run1_part1.zip"]
        assert sorted(p.name for p in held.iterdir()) == ["run1_part2.zip", "run1_part3.zip"]
        assert ids[slot] in (folder / "READER_BRIEF.txt").read_text(encoding="utf-8")
        canary = blind_review.read_bundle(folder / "run1_part1.zip")
        review = blind_review.read_bundle(held / "run1_part2.zip")
        context = blind_review.read_bundle(held / "run1_part3.zip")
        assert (canary["manifest"]["panel_count"], review["manifest"]["panel_count"], context["manifest"]["panel_count"]) == (6, 36, 2)
        assert review["manifest"]["panel_size_px"] == [PANEL, PANEL] and context["manifest"]["panel_size_px"] == [256, 256]
        with zipfile.ZipFile(held / "run1_part2.zip") as archive:
            assert len({info.file_size for info in archive.infolist() if info.filename.endswith(".png")}) == 1
    canaries = {slot: key["readers"][slot]["canary"]["panels"] for slot in "abc"}
    assert canaries["a"] != canaries["b"]  # each reader has its own canary
    assert sorted(p["role"] for p in canaries["a"]) == ["canary_blank"] * 2 + ["canary_text"] * 2 + ["canary_text_scrambled"] * 2
    assert all(len(p["key"]) == 8 for p in canaries["a"] if p["role"] == "canary_text")

    def canary_zip(slot):
        return run / "issue" / f"reader_{slot}" / "run1_part1.zip"

    def released(slot, answer, family):
        return script.main(["release", "--run-dir", str(run), "--reader", slot, "--canary", str(answer), "--family", family])

    # A canary answered under another name is refused and records nothing.
    wrong_name = _answer(tmp_path / "a_wrong.json", canary_zip("a"), "someone-else", canaries["a"])
    assert released("a", wrong_name, "gpt") == 2 and not (run / "sessions").exists()
    assert released("a", _answer(tmp_path / "a_canary.json", canary_zip("a"), ids["a"], canaries["a"]), "GPT") == 0
    assert released("b", _answer(tmp_path / "b_canary.json", canary_zip("b"), ids["b"], canaries["b"]), "claude") == 0
    # Reader c calls everything: it fails its canary, gets nothing more, and cannot try again.
    eager = _answer(tmp_path / "c_canary.json", canary_zip("c"), ids["c"], canaries["c"], _calls_everything)
    assert released("c", eager, "gemini") == 3
    assert released("c", _answer(tmp_path / "c_again.json", canary_zip("c"), ids["c"], canaries["c"]), "gemini") == 2
    assert sorted(p.name for p in (run / "issue" / "reader_c").iterdir()) == ["READER_BRIEF.txt", "run1_part1.zip"]
    assert sorted(p.name for p in (run / "issue" / "reader_a").iterdir()) == [
        "READER_BRIEF.txt", "run1_part1.zip", "run1_part2.zip", "run1_part3.zip",
    ]
    assert load_json_strict(run / "sessions" / "c.json")["canary"]["passed"] is False
    assert load_json_strict(run / "sessions" / "a.json")["family"] == "gpt"
    capsys.readouterr()

    files = {}
    for slot in "ab":
        folder = run / "issue" / f"reader_{slot}"
        record = key["readers"][slot]
        files[slot] = {
            "verdict": _answer(tmp_path / f"{slot}_review.json", folder / "run1_part2.zip", ids[slot], record["review"]["panels"]),
            "context": _answer(tmp_path / f"{slot}_context.json", folder / "run1_part3.zip", ids[slot], record["context"]["panels"]),
        }
        check = ["check", "--run-dir", str(run), "--reader", slot]
        assert script.main([*check, "--verdict", str(files[slot]["verdict"]), "--context", str(files[slot]["context"])]) == 0
    assert script.main(["check", "--run-dir", str(run), "--reader", "a", "--verdict", str(files["b"]["verdict"])]) == 2

    score = ["score", "--run-dir", str(run)]
    one_reader = [*score, "--verdict", f"a={files['a']['verdict']}", "--context", f"a={files['a']['context']}"]
    assert script.main(one_reader) == 2 and "released reader" in capsys.readouterr().err
    for slot in "ab":
        score += ["--verdict", f"{slot}={files[slot]['verdict']}", "--context", f"{slot}={files[slot]['context']}"]
    assert script.main([*score, "--out", str(REPO / "configs" / "scored.json")]) == 2  # never inside the repository
    assert "inside the repository" in capsys.readouterr().err and not (run / "scored.json").exists()
    assert script.main(score) == 0
    printed = capsys.readouterr().out
    assert "format qualified: True" in printed and "canary FAILED" in printed
    assert script.main(score) == 2  # a pack is scored once

    scored = load_json_strict(run / "scored.json")
    assert scored["qualified"] == ["a", "b"] and scored["qualified_families"] == ["claude", "gpt"] and scored["format_qualified"]
    assert scored["readers"]["c"] == {**scored["readers"]["c"], "released": False, "qualified": False}
    row = scored["readers"]["a"]
    assert (row["reading"]["windows_read"], row["reading"]["glyphs_read"], row["reading"]["keyed_glyphs"]) == (8, 32, 32)
    assert row["reading"]["repairing_p"] == 1 / 720 and row["reading"]["passes"]
    assert row["false_calls"] == {**row["false_calls"], "windows": 8, "control_panels": 24, "windows_with_a_called_control": 0, "passes": True}
    assert row["reported_only"]["calls"]["forward_only"] == 8 and row["by_role"]["forward"]["called"] == 8
    assert row["forward_by_scroll"]["ScrollK"] == {"seen_in_training": True, "forward_panels": 4, "called": 4, "keyed_glyphs": 16, "glyphs_read": 16}
    assert row["forward_by_scroll"]["ScrollL"]["seen_in_training"] is False
    fitted = [r for r in row["fitted_surface"] if r["role"] == "fitted_forward"]
    assert sorted(r["glyphs_read"] for r in fitted) == [4, 5] and len(row["fitted_surface"]) == 4
    assert row["context"] == {**row["context"], "panels": 2, "called": []}
    assert not any(r["qualifies"] for r in scored["made_up_readers"]["readers"].values())
    assert load_json_strict(run / "CLOSED.json")["readers_finished"] == ["a", "b", "c"]
    assert v2.repo_custody_problems(run) == []  # closed for every reader: now it may be committed

    # The same key, other readers. One that reads but calls a shuffled panel; one that follows brightness.
    panels = key["readers"]["a"]["review"]["panels"]
    seed = v2.seed_of(key["issue_sha256"], "a", "pairing")

    def tests_of(entry):
        return v2.verdict_tests(panels, {p["panel_id"]: entry(p) for p in panels}, key["scoring"], seed)

    one_slip = next(p["panel_id"] for p in panels if p["role"] == v2.FORWARD_SCRAMBLED)
    slipped = tests_of(lambda p: _calls_everything(p) if p["panel_id"] == one_slip else _oracle(p))
    assert slipped["reading"]["passes"] and not slipped["false_calls"]["passes"] and not slipped["passes"]
    bright = v2.quartile_scores([p["statistics"]["mean_gray"] for p in panels])
    by_brightness = v2.made_up_entries(panels, dict(zip((p["panel_id"] for p in panels), bright, strict=True)), 3, "ΚΑΙΤΟΝ")
    followed = v2.verdict_tests(panels, by_brightness, key["scoring"], seed)
    assert followed["reading"]["repairing_p"] > 0.05 and not followed["passes"]


def test_two_readers_of_one_family_do_not_qualify_the_format(synthetic, tmp_path):
    issue = {**synthetic["issue"], "readers": ["a", "b"]}
    synthetic["issue_path"].write_text(json.dumps(issue), encoding="utf-8")
    v2.freeze_rule(synthetic["rule_dir"], audit="synthetic audit")
    loaded = v2.load_rule(synthetic["rule_dir"])
    run = synthetic["out"] / "run2"
    counter = iter(range(10_000))
    issued = v2.issue_pack(
        loaded, issue, v2.load_rasters(loaded["rule"], issue, synthetic["root"]), run, run_id="run2",
        new_id=lambda: f"{next(counter):016x}",
    )
    key = load_json_strict(run / "sealed" / "key.json")
    verdicts, contexts = {}, {}
    for slot in "ab":
        reader_id, record = issued["readers"][slot]["reader_id"], key["readers"][slot]
        folder = run / "issue" / f"reader_{slot}"
        canary = _answer(tmp_path / f"{slot}_canary.json", folder / "run2_part1.zip", reader_id, record["canary"]["panels"])
        assert v2.release(run, slot, canary, family="  Claude " if slot == "a" else "claude")["canary"]["passed"]
        verdicts[slot] = _answer(tmp_path / f"{slot}_review.json", folder / "run2_part2.zip", reader_id, record["review"]["panels"])
        contexts[slot] = _answer(tmp_path / f"{slot}_context.json", folder / "run2_part3.zip", reader_id, record["context"]["panels"])
    with pytest.raises(PackError, match="context ZIP has no verdict"):
        v2.score_run(run, verdicts)
    scored = v2.score_run(run, verdicts, contexts)
    assert scored["qualified"] == ["a", "b"] and scored["qualified_families"] == ["claude"]
    assert scored["format_qualified"] is False
    # Changing a pinned source after the issue was written is caught the next time it is read.
    tampered = synthetic["root"] / "k1" / "reversed.tif"
    tampered.write_bytes(tampered.read_bytes() + b"\0")
    with pytest.raises(PackError, match="not the pinned"):
        v2.load_rasters(loaded["rule"], issue, synthetic["root"])
    # A rule edited after its freeze is an error, not an unfrozen rule.
    (synthetic["rule_dir"] / v2.RULE_NAME).write_text(json.dumps({**loaded["rule"], "panel_px": 64}), encoding="utf-8")
    with pytest.raises(PackError, match="superseded"):
        v2.load_rule(synthetic["rule_dir"])
