"""Reader packs: window selection, the canary, and one build -> check -> score run end to end."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vesuvius_lab import blind_review, reader_pack, tifxyz
from vesuvius_lab.benchmark import load_json_strict
from vesuvius_lab.storage import sha256_file

REPO = Path(__file__).resolve().parents[1]
PANEL = 128


def _script():
    spec = importlib.util.spec_from_file_location(
        "reader_pack_script", REPO / "scripts" / "reader_pack.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _script()


def test_sign_test_is_the_exact_one_sided_binomial():
    assert reader_pack.sign_test(0, 0) == 1.0
    assert reader_pack.sign_test(5, 0) == 1 / 32
    assert reader_pack.sign_test(7, 1) == 9 / 256
    assert reader_pack.sign_test(9, 1) == 11 / 1024
    assert reader_pack.sign_test(4, 4) > 0.5


def _letters(shape, boxes):
    ink = np.zeros(shape, dtype=bool)
    for r0, r1, c0, c1 in boxes:
        ink[r0:r1, c0:c1] = True
    return ink


def test_windows_frame_whole_letters_and_never_overlap():
    # Three letters on one line: A and B can each be framed whole; C sits where every square
    # that frames it would overlap the square around A.
    ink = _letters((PANEL, 400), [(40, 90, 20, 60), (40, 90, 300, 340), (40, 90, 120, 150)])
    shown = np.ones_like(ink)
    windows = reader_pack.label_windows(
        ink,
        shown,
        panel_px=PANEL,
        lattice_px=16,
        min_ink_px=1000,
        min_shown_fraction=0.5,
        max_windows=4,
    )
    assert [(w["row"], w["col"]) for w in windows] == [(0, 224), (0, 0)]
    assert [w["whole_stroke_ink_px"] for w in windows] == [2000, 2000]
    # The square around A also holds the 8-pixel sliver of C that its border cuts.
    assert windows[1]["labelled_ink_px"] == 2000 + 8 * 50


def test_windows_need_whole_strokes_and_rendered_area():
    ink = _letters((PANEL, 2 * PANEL), [(40, 90, 20, 60)])
    kwargs = {"panel_px": PANEL, "lattice_px": 16, "min_shown_fraction": 0.5, "max_windows": 4}
    assert reader_pack.label_windows(ink, np.ones_like(ink), min_ink_px=2001, **kwargs) == []
    assert reader_pack.label_windows(ink, np.zeros_like(ink), min_ink_px=1000, **kwargs) == []
    assert (
        reader_pack.label_windows(ink[:100], np.ones_like(ink[:100]), min_ink_px=1000, **kwargs)
        == []
    )


def _mesh(valid: np.ndarray, stride: int = 20) -> tifxyz.Tifxyz:
    rows, cols = np.mgrid[0 : valid.shape[0], 0 : valid.shape[1]].astype(np.float32)
    xyz = np.stack(
        [100 + cols * stride, 100 + rows * stride, np.full(valid.shape, 500, dtype=np.float32)]
    )
    xyz[:, ~valid] = -1
    meta = {"format": "tifxyz", "scale": [1 / stride, 1 / stride]}
    return tifxyz.Tifxyz(xyz=xyz.astype(np.float32), valid=valid, stride=float(stride), meta=meta)


def test_surface_pixels_are_the_cells_with_four_valid_nodes():
    valid = np.ones((4, 5), dtype=bool)
    valid[1, 1] = False
    mask = reader_pack.surface_pixels(_mesh(valid))
    assert mask.shape == (80, 100)
    # The four cells around the missing node are off the surface; so is everything past the last node.
    assert not mask[:40, :40].any() and mask[40:60, :80].all() and mask[:40, 40:80].all()
    assert not mask[60:].any() and not mask[:, 80:].any()


def test_surface_windows_take_the_fullest_squares_and_pad_small_rasters():
    shown = np.zeros((200, 300), dtype=bool)
    shown[20:180, 100:300] = True
    kwargs = {"panel_px": PANEL, "lattice_px": 16, "min_shown_fraction": 0.5}
    windows = reader_pack.surface_windows(shown, max_windows=4, **kwargs)
    assert [(w["row"], w["col"], w["shown_px"]) for w in windows] == [(32, 112, PANEL * PANEL)]
    # A raster smaller than a panel is padded, and counts by what it shows.
    small = np.ones((100, 100), dtype=bool)
    assert reader_pack.surface_windows(small, max_windows=4, **kwargs) == [
        {"row": 0, "col": 0, "shown_px": 10000}
    ]
    assert reader_pack.surface_windows(small[:60], max_windows=4, **kwargs) == []
    piece = reader_pack.cut(np.full((200, 300), 7, dtype=np.uint8), 128, 256, PANEL)
    assert piece.shape == (PANEL, PANEL) and piece[:72, :44].min() == 7
    assert piece[72:].max() == 0 and piece[:, 44:].max() == 0


def test_pack_scale_resamples_and_keeps_unrendered_edges_hidden():
    render = np.full((100, 200), 120, dtype=np.uint8)
    render[:, 150:] = 0
    same, shown = reader_pack.to_pack_scale(render, 9.362, 9.366, 0.005)
    assert same is render and shown.sum() == 100 * 150
    gray, shown = reader_pack.to_pack_scale(render, 4.683, 9.366, 0.005)
    assert gray.shape == shown.shape == (50, 100)
    assert shown[:, :75].all() and not shown[:, 75:].any()
    assert set(np.unique(gray[shown])) == {120}


def test_canary_is_repeatable_and_its_text_stands_out():
    display = {"low": 0.0, "high": 1.0, "background_gray": 64}
    first = reader_pack.canary_panels(7, 256, 2, 2, display)
    again = reader_pack.canary_panels(7, 256, 2, 2, display)
    assert [role for role, _ in first] == [reader_pack.CANARY_TEXT] * 2 + [
        reader_pack.CANARY_BLANK
    ] * 2
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, again, strict=True))
    strokes = [float((image >= 200).mean()) for _, image in first]
    assert min(strokes[:2]) > 0.02 and max(strokes[2:]) < 0.001
    assert all(image.shape == (256, 256) and image.dtype == np.uint8 for _, image in first)


def test_committed_spec_is_well_formed():
    spec = script.load_spec(script.DEFAULT_SPEC)
    hex64 = re.compile(r"[0-9a-f]{64}")
    assert spec["readers"] == ["a", "b"] and spec["scoring"]["called_score_min"] == 2
    assert 0 < spec["scoring"]["separation"]["max_p"] <= 0.05
    kinds = {source["name"]: source["kind"] for source in spec["sources"]}
    assert sorted(set(kinds.values())) == ["known_writing", "unknown"]
    for source in spec["sources"]:
        files = list(source["renders"].values())
        if source["kind"] == "known_writing":
            assert reader_pack.PUBLISHED in source["renders"]
            files += [source["labels"]["ink"], source["labels"]["supervision"]]
        else:
            assert list(source["renders"]) == [reader_pack.UNKNOWN]
        assert all(
            hex64.fullmatch(entry["sha256"]) and not Path(entry["path"]).is_absolute()
            for entry in files
        )
    # PHerc1447 stays sealed.
    assert "PHerc1447" not in json.dumps(spec)


# ------------------------------------------------------------------------------------------
# End to end on synthetic sources
# ------------------------------------------------------------------------------------------


def _save(path: Path, array: np.ndarray) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npy":
        np.save(path, array)
    else:
        Image.fromarray(array).save(path)
    return {"path": path.relative_to(path.parents[1]).as_posix(), "sha256": sha256_file(path)}


def _render(rng, shape, ink=None, holes=None):
    render = rng.integers(40, 80, size=shape).astype(np.uint8)
    if ink is not None:
        render[ink] = 235
    if holes is not None:
        render[holes] = 0
    return render


@pytest.fixture
def synthetic(tmp_path):
    """A data root with one published source, one counterbalanced source and one unknown."""
    rng = np.random.default_rng(3)
    root = tmp_path / "data"
    # Five letters on three lines; a panel is too narrow to hold two, so each gets its own square.
    line = _letters(
        (400, 300),
        [
            (30, 90, 40, 80),
            (30, 90, 150, 190),
            (200, 260, 40, 80),
            (200, 260, 150, 190),
            (330, 390, 40, 80),
        ],
    )
    crop = _letters((PANEL, 400), [(40, 90, 20, 60), (40, 90, 300, 340)])
    holes = np.zeros(crop.shape, dtype=bool)
    holes[:20, :] = True
    # The unknown raster's mesh: 15 x 21 nodes at stride 20 with one corner never traced.
    traced = np.ones((15, 21), dtype=bool)
    traced[:4, :4] = False
    mesh = _mesh(traced)
    tifxyz.write_tifxyz(root / "u" / "mesh", mesh)
    surface = {
        "mesh": "u/mesh",
        "content_sha256": tifxyz.content_sha256(tifxyz.read_tifxyz(root / "u" / "mesh")),
    }
    sources = [
        {
            "name": "K1",
            "kind": "known_writing",
            "scroll": "ScrollK",
            "pixel_size_um": 9.366,
            "renders": {
                "published_forward": _save(
                    root / "k" / "forward.tif", _render(rng, line.shape, line)
                ),
                "published_reverse": _save(root / "k" / "reverse.tif", _render(rng, line.shape)),
            },
            "labels": {
                "ink": _save(root / "k" / "ink.npy", line),
                "supervision": _save(root / "k" / "sup.npy", np.ones_like(line)),
            },
        },
        {
            "name": "W1",
            "kind": "known_writing",
            "scroll": "ScrollW",
            "pixel_size_um": 9.362,
            "renders": {
                "published_forward": _save(
                    root / "w" / "published.tif", _render(rng, crop.shape, crop)
                ),
                "fitted_forward": _save(
                    root / "w" / "fitted.tif", _render(rng, crop.shape, crop, holes)
                ),
                "fitted_reverse": _save(
                    root / "w" / "fitted_reverse.tif", _render(rng, crop.shape, None, holes)
                ),
            },
            "labels": {
                "ink": _save(root / "w" / "ink.npy", np.pad(crop, ((10, 0), (5, 0)))),
                "supervision": _save(
                    root / "w" / "sup.npy", np.ones((PANEL + 10, 405), dtype=np.uint8)
                ),
                "crop": {"rows": [10, PANEL + 10], "cols": [5, 405]},
            },
        },
        {
            "name": "U1",
            "kind": "unknown",
            "scroll": "ScrollU",
            "pixel_size_um": 8.64,
            "surface": surface,
            "renders": {"unknown": _save(root / "u" / "organizer.tif", _render(rng, (300, 420)))},
        },
    ]
    spec = {
        "pack_id": "synthetic_pack",
        "panel_px": PANEL,
        "pixel_size_um": 9.366,
        "scale_tolerance": 0.005,
        "display": {"low": 0.0, "high": 1.0, "background_gray": 64},
        "readers": ["a", "b"],
        "selection": {
            "lattice_px": 16,
            "min_labelled_ink_px": 1000,
            "min_shown_fraction": 0.5,
            "max_windows_per_known_source": 6,
            "max_windows_per_unknown_source": 4,
        },
        "sources": sources,
        "canary": {"text_panels": 2, "blank_panels": 2, "seed": 11},
        "scoring": {"called_score_min": 2, "separation": {"max_p": 0.05}},
    }
    spec_path = tmp_path / "pack.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    return {"root": root, "spec": spec_path, "out": tmp_path / "outputs"}


def _build(synthetic, run_id="run1"):
    return script.main(
        [
            "build",
            "--spec",
            str(synthetic["spec"]),
            "--data-root",
            str(synthetic["root"]),
            "--out-dir",
            str(synthetic["out"]),
            "--run-id",
            run_id,
        ]
    )


def _verdict(bundle_path: Path, reviewer: str, entry_for) -> dict:
    bundle = blind_review.read_bundle(bundle_path)
    return {
        "bundle_sha256": bundle["sha256"],
        "stage_binding_sha256": bundle["manifest"]["stage_binding_sha256"],
        "reviewer": reviewer,
        "independent": True,
        "panels": [entry_for(panel_id) for panel_id in bundle["panel_ids"]],
    }


def _entry(panel_id: str, score: int, box=None) -> dict:
    regions = [] if score == 0 else [box or [0.0, 0.0, 1.0, 1.0]]
    return {"panel_id": panel_id, "score": score, "stroke_regions_norm_xyxy": regions, "notes": ""}


def _tight_box(mask: np.ndarray) -> list[float]:
    rows, cols = np.nonzero(mask)
    return [
        cols.min() / mask.shape[1],
        rows.min() / mask.shape[0],
        (cols.max() + 1) / mask.shape[1],
        (rows.max() + 1) / mask.shape[0],
    ]


def _write(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_build_check_and_score_end_to_end(synthetic, tmp_path, capsys):
    assert _build(synthetic) == 0
    run = synthetic["out"] / "run1"
    issued = load_json_strict(run / "ISSUED.json")
    key = load_json_strict(run / "sealed" / "key.json")
    canary_key = load_json_strict(run / "canary_key.json")
    with np.load(run / "sealed" / "labels.npz") as saved:
        labels = {name: saved[name] for name in saved.files}

    # Each reader's folder holds its two ZIPs and nothing else; both bundles verify.
    for reader in ("a", "b"):
        folder = run / "issue" / f"reader_{reader}"
        assert sorted(p.name for p in folder.iterdir()) == [
            "run1_part1.zip",
            f"run1_part2_{reader}.zip",
        ]
        review = blind_review.read_bundle(folder / f"run1_part2_{reader}.zip")
        assert (
            review["sha256"]
            == issued["readers"][reader]["review_sha256"]
            == key["readers"][reader]["bundle_sha256"]
        )
        assert sorted(review["panel_ids"]) == [
            p["panel_id"] for p in key["readers"][reader]["panels"]
        ]
        assert (
            review["manifest"]["panel_size_px"] == [PANEL, PANEL]
            and review["manifest"]["pixel_size_um"] == 9.366
        )
        assert (
            blind_review.read_bundle(folder / "run1_part1.zip")["sha256"] == issued["canary_sha256"]
        )
    assert issued["key_sha256"] == sha256_file(run / "sealed" / "key.json")

    def roles(reader, source):
        return sorted(
            (p["pair"], p["role"])
            for p in key["readers"][reader]["panels"]
            if p["source"] == source
        )

    # The published source goes to both readers whole; the unknown one is tiled at the pack's scale.
    assert roles("a", "K1") == roles("b", "K1") and len(roles("a", "K1")) == 10
    assert [role for _, role in roles("a", "U1")] == ["unknown"] * 4
    # The counterbalanced source: each window is published for one reader and fitted for the other.
    assert roles("a", "W1") == [
        ("W1#0", "published_forward"),
        ("W1#1", "fitted_forward"),
        ("W1#1", "fitted_reverse"),
    ]
    assert roles("b", "W1") == [
        ("W1#0", "fitted_forward"),
        ("W1#0", "fitted_reverse"),
        ("W1#1", "published_forward"),
    ]
    assert (
        key["nulls"]["a"]["published_forward_vs_published_reverse"]["mean_gray"]["forward_higher"]
        == 5
    )

    def oracle(reader):
        by_id = {p["panel_id"]: p for p in key["readers"][reader]["panels"]}

        def entry(panel_id):
            if by_id[panel_id]["role"] in (reader_pack.PUBLISHED, reader_pack.FITTED):
                return _entry(panel_id, 3, _tight_box(labels[f"{reader}_{panel_id}"]))
            return _entry(panel_id, 0)

        return entry

    def canary_oracle(panel_id):
        role = next(p["role"] for p in canary_key["panels"] if p["panel_id"] == panel_id)
        return _entry(panel_id, 3 if role == reader_pack.CANARY_TEXT else 0)

    files = {}
    for reader in ("a", "b"):
        folder = run / "issue" / f"reader_{reader}"
        files[reader] = {
            "verdict": _write(
                tmp_path / f"{reader}_verdict.json",
                _verdict(folder / f"run1_part2_{reader}.zip", f"reader-{reader}", oracle(reader)),
            ),
            "canary": _write(
                tmp_path / f"{reader}_canary.json",
                _verdict(folder / "run1_part1.zip", f"reader-{reader}", canary_oracle),
            ),
        }
        check = ["check", "--run-dir", str(run), "--reader", reader]
        assert (
            script.main(
                [
                    *check,
                    "--canary",
                    str(files[reader]["canary"]),
                    "--verdict",
                    str(files[reader]["verdict"]),
                ]
            )
            == 0
        )

    score = ["score", "--run-dir", str(run)]
    for reader in ("a", "b"):
        score += [
            "--verdict",
            f"{reader}={files[reader]['verdict']}",
            "--canary",
            f"{reader}={files[reader]['canary']}",
        ]
    capsys.readouterr()
    assert script.main(score) == 0
    scored = load_json_strict(run / "scored.json")
    assert scored["canary"]["a"]["passed"] and scored["canary"]["b"]["passed"]
    known = scored["readers"]["a"]["known_writing_vs_reversed"]
    assert (
        known["pairs"],
        known["forward_higher"],
        known["reversed_higher"],
        known["sign_test_p"],
    ) == (5, 5, 0, 1 / 32)
    assert (known["forward_called"], known["reversed_called"], known["separates"]) == (5, 0, True)
    assert scored["qualified"] == {"a": True, "b": True} and scored["all_qualified"] is True
    assert scored["readers"]["a"]["fitted_vs_reversed"]["forward_higher"] == 1
    assert scored["readers"]["a"]["unknown"] == {"panels": 4, "called": []}
    assert all(
        row["labelled_ink_in_boxes"] == 1.0
        for row in scored["readers"]["a"]["boxes_on_called_known_writing"]
    )
    table = {row["pair"]: row for row in scored["fitted_surface_table"]}
    assert table["W1#0"]["published_forward"] == {"reader": "a", "score": 3}
    assert table["W1#0"]["fitted_forward"] == {"reader": "b", "score": 3}
    assert table["W1#1"]["fitted_reverse"] == {"reader": "a", "score": 0}
    assert scored["agreement_on_shared_panels"] == {
        "panels": 14,
        "all_called": 5,
        "none_called": 9,
        "split": 0,
    }
    assert "qualified" in capsys.readouterr().out
    # A pack is scored once.
    assert script.main(score) == 2

    # Four pairs cannot reach p <= 0.05 (the best is 1/16): the bound decides, not the reader.
    stricter = reader_pack.score_run(
        {**key, "max_p": 0.03},
        canary_key,
        *(
            {r: load_json_strict(files[r][kind]) for r in ("a", "b")}
            for kind in ("verdict", "canary")
        ),
        labels,
    )
    assert stricter["all_qualified"] is False

    # A reader that marks everything "1" fails the canary and separates nothing.
    lazy = _write(
        tmp_path / "lazy.json",
        _verdict(run / "issue" / "reader_b" / "run1_part2_b.zip", "lazy", lambda i: _entry(i, 1)),
    )
    lazy_canary = _write(
        tmp_path / "lazy_canary.json",
        _verdict(run / "issue" / "reader_b" / "run1_part1.zip", "lazy", lambda i: _entry(i, 1)),
    )
    assert (
        script.main(["check", "--run-dir", str(run), "--reader", "b", "--canary", str(lazy_canary)])
        == 3
    )
    second = tmp_path / "second.json"
    assert (
        script.main(
            [
                "score",
                "--run-dir",
                str(run),
                "--out",
                str(second),
                "--verdict",
                f"a={files['a']['verdict']}",
                "--canary",
                f"a={files['a']['canary']}",
                "--verdict",
                f"b={lazy}",
                "--canary",
                f"b={lazy_canary}",
            ]
        )
        == 0
    )
    rescored = load_json_strict(second)
    assert rescored["canary"]["b"]["passed"] is False and rescored["qualified"]["b"] is False
    assert rescored["readers"]["b"]["known_writing_vs_reversed"]["sign_test_p"] == 1.0
    assert rescored["agreement_on_shared_panels"]["split"] == 5

    # An incomplete verdict, and one written for the other reader's ZIP, are refused.
    short = load_json_strict(files["a"]["verdict"])
    short["panels"] = short["panels"][1:]
    assert (
        script.main(
            [
                "check",
                "--run-dir",
                str(run),
                "--reader",
                "a",
                "--verdict",
                str(_write(tmp_path / "short.json", short)),
            ]
        )
        == 2
    )
    assert (
        script.main(
            [
                "check",
                "--run-dir",
                str(run),
                "--reader",
                "b",
                "--verdict",
                str(files["a"]["verdict"]),
            ]
        )
        == 2
    )


def test_build_refuses_changed_sources_and_a_second_issue(synthetic):
    assert (
        script.main(
            [
                "build",
                "--spec",
                str(synthetic["spec"]),
                "--data-root",
                str(synthetic["root"]),
                "--plan",
            ]
        )
        == 0
    )
    assert not synthetic["out"].exists()
    assert _build(synthetic) == 0
    assert _build(synthetic) == 2
    tampered = synthetic["root"] / "k" / "reverse.tif"
    tampered.write_bytes(tampered.read_bytes() + b"\0")
    assert _build(synthetic, run_id="run2") == 2
    assert not (synthetic["out"] / "run2").exists()
