"""The sealed v4 localization rule, re-derived on the real w040 windows.

The three known-text windows are the ones the runner itself selects; the candidate panels are
the six best 1024-px tiles of each of 16 tile-grid phases over the scoring crop, labelled only
inside it. The native ink labels stand in for a perfect model's visible output, which flatters
any reader rule, so these are necessary conditions for a fair gate, not sufficient ones.

The labels and mesh are read from the data root's cache (``scripts/stage1_reference_probe.py
--labels`` writes them) and verified against the sealed SHA-256 pins; without them this module
skips. Only aggregate rates are asserted. No window position, label grid or image is printed,
stored or committed, so the blind readers of this stage stay blind to it.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from vesuvius_lab import benchmark, blind_review, stage1, storage, tifxyz

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v4"
V2_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v2"
PRIMARY = "argus_v3_ik_clean"
HONEST = ("stroke128", "stroke192", "stroke256", "stroke512", "regions", "lines")
FIXED_SQUARES = {
    "central": (0.25, 0.25),
    "quadrant_tl": (0, 0), "quadrant_tr": (0.5, 0),
    "quadrant_bl": (0, 0.5), "quadrant_br": (0.5, 0.5),
    "offcentre_tl": (0.125, 0.125), "offcentre_tr": (0.375, 0.125),
    "offcentre_bl": (0.125, 0.375), "offcentre_br": (0.375, 0.375),
}
T_GRID = [1.0 + 0.25 * k for k in range(17)]  # 1.0 .. 5.0

def _runner():
    def load(name):
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    previous = sys.modules.get("colab_blackwell_baseline")
    sys.modules["colab_blackwell_baseline"] = load("colab_blackwell_baseline")
    try:
        return load("colab_stage1_herculex")
    finally:
        if previous is None:
            sys.modules.pop("colab_blackwell_baseline", None)
        else:
            sys.modules["colab_blackwell_baseline"] = previous


def _closing(mask, height, width):
    """Binary closing by a height x width box, separably (fast on 1024-px panels)."""
    image = mask.astype(np.uint8)
    grown = ndimage.maximum_filter(image, size=(height, width), mode="constant", cval=0)
    return ndimage.minimum_filter(grown, size=(height, width), mode="constant", cval=1).astype(bool) | mask


def _component_boxes(mask, min_px=64):
    labels, _ = ndimage.label(mask)
    h, w = mask.shape
    out = []
    for index, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is not None and (labels[sl] == index).sum() >= min_px:
            out.append([sl[1].start / w, sl[0].start / h, sl[1].stop / w, sl[0].stop / h])
    return out


def _stroke_boxes(visible, size, min_px=64):
    h, w = visible.shape
    out = []
    for y in range(0, h, size):
        for x in range(0, w, size):
            block = visible[y : y + size, x : x + size]
            if block.sum() >= min_px:
                ys, xs = np.nonzero(block)
                out.append([(x + xs.min()) / w, (y + ys.min()) / h, (x + xs.max() + 1) / w, (y + ys.max() + 1) / h])
    return out


def honest_boxes(visible):
    """Boxes a reader draws around what the panel shows, from single strokes to whole lines."""
    out = {f"stroke{s}": _stroke_boxes(visible, s) for s in (128, 192, 256, 512)}
    out["regions"] = [box for box in _component_boxes(_closing(visible, 9, 9)) if box]
    out["lines"] = _component_boxes(_closing(visible, 9, 129))
    return out


def gaming_boxes(visible, rng):
    """Boxes chosen without looking at where the writing is (plus the best half, which looks)."""
    h = visible.shape[0]
    halves = [[0, 0, 1, 0.5], [0, 0.5, 1, 1], [0, 0, 0.5, 1], [0.5, 0, 1, 1]]
    weight = [visible[int(b[1] * h) : int(b[3] * h), int(b[0] * h) : int(b[2] * h)].sum() for b in halves]
    out = {
        "full_frame": [[[0.0, 0.0, 1.0, 1.0]]],
        "fixed_halves": [[box] for box in halves],
        "best_half": [[halves[int(np.argmax(weight))]]],
        "checkerboard": [[[j / 8, i / 8, (j + 1) / 8, (i + 1) / 8] for i in range(8) for j in range(8) if (i + j) % 2 == 0]],
        "stripes": [[[0, i / 8, 1, (i + 1) / 8] for i in range(0, 8, 2)]],
        "quarter_stripes": [[[0, (i + 0.375) / 16, 1, (i + 0.625) / 16] for i in range(16)]],
        **{name: [[[x, y, x + 0.5, y + 0.5]]] for name, (x, y) in FIXED_SQUARES.items()},
        **{name: [[[x, y, x + 0.375, y + 0.375]]] for name, x, y in (
            ("small_offcentre_tl", 1 / 16, 1 / 16), ("small_offcentre_tr", 9 / 16, 1 / 16),
            ("small_offcentre_bl", 1 / 16, 9 / 16), ("small_offcentre_br", 9 / 16, 9 / 16))},
        "random": [],
    }
    for _ in range(24):
        sets = []
        for _ in range(int(rng.integers(1, 7))):
            bw, bh = rng.uniform(0.08, 0.45), rng.uniform(0.08, 0.45)
            x0, y0 = rng.uniform(0, 1 - bw), rng.uniform(0, 1 - bh)
            sets.append([x0, y0, x0 + bw, y0 + bh])
        out["random"].append(sets)
    return out


def rule(loc, bounds, threshold):
    """The sealed per-panel rule at any recall-per-area threshold (checked against the code below)."""
    values = [loc.get(k) for k in ("ink_recall", "precision", "iou", "recall_per_area")]
    return (
        loc["labelled_ink_px"] > 0 and loc["labelled_blank_px"] > 0
        and all(v is not None for v in values)
        and loc["box_union_area"] <= bounds["max_box_union_area"]
        and loc["ink_recall"] >= bounds["min_ink_recall"]
        and loc["precision"] >= bounds["min_precision"]
        and loc["iou"] >= bounds["min_iou"]
        and loc["recall_per_area"] > threshold
    )


def gate(criteria, kind, panels, *, scorer=None):
    """One reader's aggregated localization check over ``panels`` = [(grid, boxes)], via the real scorer."""
    key = {"panels": [{"panel_id": f"{n:016x}", "panel_type": kind, "model": PRIMARY, "label_pixels": grid}
                      for n, (grid, _) in enumerate(panels)]}
    if scorer is not None:
        key["localization_scorer"] = scorer
    verdict = {"reviewer": "r", "panels": [
        {"panel_id": f"{n:016x}", "score": 3, "stroke_regions_norm_xyxy": boxes, "notes": ""}
        for n, (_, boxes) in enumerate(panels)
    ]}
    result = blind_review.score_verdict(key, verdict, criteria)
    check = next(c for c in result["criteria"] if c["criterion"] == kind + "_spatial_localization")
    return check["passed"] is True, result["panels"]


@pytest.fixture(scope="module")
def scene():
    manifest, _ = stage1.load_sealed(STAGE_DIR)
    ref = manifest["reference"]
    cache = storage.load_storage_config().data_root / "cache" / "stage1_reference"
    needed = [cache / "w040_inklabels_L0.npy", cache / "w040_supervision_L0.npy", cache / "w040_mesh"]
    if not all(path.exists() for path in needed):
        pytest.skip("cached w040 reference labels and mesh are absent (run stage1_reference_probe.py --labels)")
    labels = {}
    for name in ("inklabels", "supervision"):
        array = np.load(cache / f"w040_{name}_L0.npy", allow_pickle=False)
        assert hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() == ref["labels"][name]["decoded_uint8_sha256"]
        labels[name] = array > 0
    ink, supervised = labels["inklabels"], labels["supervision"]
    mesh = tifxyz.load_verified(cache / "w040_mesh", ref["mesh"]["sha256"]).mesh
    valid = stage1.canvas_validity(mesh, tuple(ref["labels"]["shape"]), ref["conventions"]["pixel"])
    runner = _runner()
    positive, _ = runner.control_windows(ink, supervised, valid, manifest)
    review = manifest["blind_review"]
    panel = review["panel_px"]
    rng = np.random.default_rng(20261122)

    def entry(visible, grid):
        honest, gaming = honest_boxes(visible), gaming_boxes(visible, rng)
        annotations = {**{name: [boxes] for name, boxes in honest.items()}, **gaming}
        measurements = {name: [blind_review.localization(boxes, grid) for boxes in draws]
                        for name, draws in annotations.items()}
        return {"grid": grid, "honest": honest, "gaming": gaming, "measurements": measurements}

    known = []
    for window in positive:
        box = (slice(window["row"], window["row"] + panel), slice(window["col"], window["col"] + panel))
        grid = blind_review.encode_label_pixels((ink & supervised)[box] & valid[box], (supervised & ~ink)[box] & valid[box])
        known.append({**entry(ink[box] & valid[box], grid), "window": window,
                      "box": box})
    crop = ref["crop"]
    in_crop = np.zeros(ink.shape, dtype=bool)
    in_crop[slice(*crop["rows"]), slice(*crop["cols"])] = True
    sup = supervised & in_crop
    ranked = []
    for y in range(max(crop["rows"][0] - panel + 64, 0), crop["rows"][1] - 63, 64):
        for x in range(max(crop["cols"][0] - panel + 64, 0), crop["cols"][1] - 63, 64):
            count = int(sup[y : y + panel, x : x + panel].sum())
            if count >= review["min_supervised_px_per_candidate_panel"]:
                ranked.append((-count, y, x))
    ranked.sort()
    tiles, phases = {}, []
    for py in range(0, panel, 256):
        for px in range(0, panel, 256):
            top = [(y, x) for _, y, x in ranked if (y - py) % panel == 0 and (x - px) % panel == 0][:6]
            phases.append(top)
            for y, x in top:
                if (y, x) not in tiles:
                    box = (slice(y, y + panel), slice(x, x + panel))
                    tiles[(y, x)] = entry(ink[box], blind_review.encode_label_pixels((ink & sup)[box], (sup & ~ink)[box]))
    criteria = review["reader_criteria"]
    return {
        "manifest": manifest, "criteria": criteria, "known": known, "tiles": tiles, "phases": phases,
        "runner": runner, "ink": ink, "supervised": supervised, "valid": valid, "panel": panel,
    }


def all_panels(scene):
    return [k for k in scene["known"]] + list(scene["tiles"].values())


def calibration_table(scene, threshold, iou_floor):
    """Aggregate the exact production measurements. Keep placements and random draws separate at each gate."""
    panels = all_panels(scene)
    criteria = scene["criteria"]
    bounds = {**criteria["localization"], "min_iou": iou_floor}
    phases = [[scene["tiles"][t] for t in phase] for phase in scene["phases"]]

    def group_passes(group, family, draw):
        locs = [p["measurements"][family][draw] for p in group]
        return (bool(locs) and all(loc["box_union_area"] <= bounds["max_box_union_area"] for loc in locs)
                and sum(rule(loc, bounds, threshold) for loc in locs)
                >= blind_review.localized_required(len(locs), criteria["localization_aggregation"]))

    table = {}
    for name, measurements in panels[0]["measurements"].items():
        draws = range(len(measurements))
        hits = sum(rule(loc, bounds, threshold) for p in panels for loc in p["measurements"][name])
        table[name] = {
            "panel_passes": hits, "panel_trials": len(panels) * len(draws),
            "known_panel_passes": sum(rule(loc, bounds, threshold) for p in scene["known"] for loc in p["measurements"][name]),
            "known_gates": sum(group_passes(scene["known"], name, d) for d in draws),
            "candidate_phases": sum(group_passes(group, name, d) for group in phases for d in draws),
        }
    return table


def clean_nulls(table):
    return all(row["panel_passes"] / row["panel_trials"] <= 0.05
               and row["known_gates"] == row["candidate_phases"] == 0
               for name, row in table.items() if name not in HONEST)


def retains_readers(table):
    return all(table[name]["known_gates"] == 1 and table[name]["candidate_phases"] >= 12
               and table[name]["panel_passes"] / table[name]["panel_trials"] >= 0.65 for name in HONEST)


def test_the_first_clean_threshold_that_retains_readers_reproduces_the_seal(scene):
    bounds = scene["criteria"]["localization"]
    assert len(scene["known"]) == 3 and len(scene["tiles"]) == 61 and len(scene["phases"]) == 16
    # Try changing the area cutoff alone first. Then try half-overlap IoU with the same grid.
    sweep = ((iou, t, calibration_table(scene, t, iou)) for iou in (0.25, 0.5) for t in T_GRID)
    iou, cutoff, table = next(result for result in sweep if clean_nulls(result[2]) and retains_readers(result[2]))
    assert (iou, cutoff) == (bounds["min_iou"], bounds["recall_per_area_gt"])
    assert table == scene["manifest"]["blind_review"]["localization_derivation"]["measured"]
    assert table["stroke128"]["panel_passes"] >= 0.90 * 64 and table["stroke192"]["panel_passes"] >= 0.85 * 64


def test_quarter_stripes_score_their_measured_pixel_recall(scene):
    scores = [p["measurements"]["quarter_stripes"][0] for p in all_panels(scene)]
    assert all(s["box_union_area"] == 0.25 for s in scores)
    recall = [s["ink_recall"] for s in scores]
    assert (min(recall), max(recall)) == pytest.approx((0.22393051465, 0.29024437548))


def test_the_scorer_applies_exactly_this_rule(scene):
    """The per-panel rule above is the one blind_review.score_verdict applies, panel for panel."""
    bounds = scene["criteria"]["localization"]
    for p in all_panels(scene)[:12]:
        for boxes in [*p["honest"].values(), *p["gaming"]["random"][:4], *p["gaming"]["fixed_halves"]]:
            if not boxes:
                continue
            _, rows = gate(scene["criteria"], "candidate", [(p["grid"], boxes)])
            expected = rule(blind_review.localization(boxes, p["grid"]), bounds, bounds["recall_per_area_gt"])
            assert rows[0]["localized"] is expected


def test_reader_gates_pass_for_honest_and_fail_for_gaming_readers(scene):
    criteria, tiles, phases = scene["criteria"], scene["tiles"], scene["phases"]
    for name in HONEST:
        known_ok, _ = gate(criteria, "known_text_positive", [(k["grid"], k["honest"][name]) for k in scene["known"]])
        assert known_ok, name
        passed = [gate(criteria, "candidate", [(tiles[t]["grid"], tiles[t]["honest"][name]) for t in top])[0] for top in phases]
        assert np.mean(passed) >= (1.0 if name in ("stroke128", "stroke192") else 0.75), (name, np.mean(passed))
    bounds, panels = criteria["localization"], all_panels(scene)
    for family, draws in scene["known"][0]["gaming"].items():
        for draw in range(len(draws)):
            panel_hits = sum(rule(p["measurements"][family][draw], bounds, bounds["recall_per_area_gt"])
                             for p in panels)
            assert panel_hits <= 0.05 * len(panels), (family, draw)
            assert not gate(criteria, "known_text_positive", [(k["grid"], k["gaming"][family][draw]) for k in scene["known"]])[0], (family, draw)
            for top in phases:
                assert not gate(criteria, "candidate", [(tiles[t]["grid"], tiles[t]["gaming"][family][draw]) for t in top])[0], (family, draw)


def test_the_v2_rule_would_have_failed_natural_boxes_on_known_text(scene):
    """Why v3 exists: enrichment over supervised-ink prevalence rejects tight boxes on w040."""
    v2, _ = stage1.load_sealed(V2_DIR)
    v2_criteria = v2["blind_review"]["reader_criteria"]
    failing = [not gate(v2_criteria, "known_text_positive", [(k["grid"], k["honest"]["regions"])])[0] for k in scene["known"]]
    assert sum(failing) >= 2
    assert gate(scene["criteria"], "known_text_positive", [(k["grid"], k["honest"]["regions"]) for k in scene["known"]])[0]


def test_the_donor_guard_keeps_masked_known_text_scoreable(scene):
    runner, guard = scene["runner"], scene["manifest"]["controls"]["window_selection"]["masked_known_text_donor"]
    ink, supervised, valid, panel = (scene[k] for k in ("ink", "supervised", "valid", "panel"))
    bounds = scene["criteria"]["localization"]
    masked = [k for k in scene["known"] if k["window"]["masked"]]
    assert len(masked) == 1
    box = masked[0]["box"]
    lab_ink, lab_blank, shown_valid = (ink & supervised)[box], (supervised & ~ink)[box], valid[box]
    accepted, rejected_unscoreable, localized = 0, 0, []
    for fraction in (0.2, 0.45, 0.8):
        for scale in (32, 128):
            for seed in range(4):
                noise = ndimage.gaussian_filter(np.random.default_rng(seed * 997 + scale).standard_normal((panel, panel)), scale)
                cleared = noise >= np.quantile(noise, 1 - fraction)
                donor, _ = runner.masked_donor([{"number": 0, "control": {"cleared": cleared}}], 0, shown_valid, lab_ink, lab_blank, guard)
                mask = shown_valid & cleared
                grid = blind_review.encode_label_pixels(lab_ink & mask, lab_blank & mask)
                scoreable = (lab_ink & mask).any() and (lab_blank & mask).any()
                if donor is None:
                    rejected_unscoreable += not scoreable
                    continue
                accepted += 1
                assert scoreable  # an accepted donor always leaves the panel scoreable
                boxes = _stroke_boxes(ink[box] & mask, 128)
                localized.append(bool(boxes) and rule(blind_review.localization(boxes, grid), bounds, bounds["recall_per_area_gt"]))
    assert accepted >= 16 and np.mean(localized) >= 0.9, (accepted, np.mean(localized))


def test_k_of_n_tolerates_one_noisy_panel_but_not_a_pattern():
    aggregation = benchmark.load_json_strict(STAGE_DIR / "manifest.json")["blind_review"]["reader_criteria"]["localization_aggregation"]
    required = [blind_review.localized_required(n, aggregation) for n in range(1, 7)]
    assert required == [1, 1, 2, 3, 4, 4]
    assert all(n - r <= max(1, math.floor(n / 3)) for n, r in zip(range(1, 7), required))
    assert copy.deepcopy(aggregation)["strict_area_cap"] is True


@pytest.mark.parametrize("family", ["lines", "regions"])
def test_v6_known_text_gate_survives_reader_placement_and_stroke_width(scene, family):
    stage = STAGE_DIR.with_name("herculex_pherc0139_w040_v6")
    manifest, _ = stage1.load_sealed(stage)
    review = manifest["blind_review"]
    grids, boxes, thicker = [], [], []
    for window in scene["known"]:
        box = window["box"]
        ink, supervised, shown = (scene[k][box] for k in ("ink", "supervised", "valid"))
        grids.append(blind_review.encode_label_pixels(ink & supervised & shown, ~ink & supervised & shown, ~ink & shown))
        boxes.append(np.asarray(window["honest"][family]))
        wide = ndimage.maximum_filter(ink & shown, size=9, mode="constant") & shown
        thicker.append(honest_boxes(wide)[family])

    def passes(draw):
        passed, rows = gate(review["reader_criteria"], "known_text_positive", list(zip(grids, draw, strict=True)),
                            scorer=review["localization_scorer"])
        assert all("robust_displacement_p" in row["localization"] for row in rows)
        return passed

    pad = np.array([-4, -4, 4, 4]) / review["panel_px"]
    assert passes([np.clip(b + pad, 0, 1).tolist() for b in boxes])
    assert passes([b.round(2).tolist() for b in boxes])
    assert passes(thicker)
    rng = np.random.default_rng(812690)
    for sigma in (0.005, 0.01):
        outcomes = []
        for _ in range(10):
            draw = []
            for b in boxes:
                moved = np.clip(b + rng.normal(0, sigma, b.shape), 0, 1)
                draw.append(moved[(moved[:, 0] < moved[:, 2]) & (moved[:, 1] < moved[:, 3])].tolist())
            outcomes.append(passes(draw))
        assert sum(outcomes) >= 9


def test_v6_fixed_stripes_stay_below_the_native_per_panel_limit(scene):
    manifest, _ = stage1.load_sealed(STAGE_DIR.with_name("herculex_pherc0139_w040_v6"))
    review = manifest["blind_review"]
    panel = review["panel_px"]
    stripes = scene["known"][0]["gaming"]["stripes"][0]
    crop = manifest["reference"]["crop"]
    in_crop = np.zeros_like(scene["valid"])
    in_crop[slice(*crop["rows"]), slice(*crop["cols"])] = True
    windows = [(r["box"], False) for r in scene["known"]]
    windows += [(np.s_[y:y+panel, x:x+panel], True) for y, x in scene["tiles"]]
    hits = 0
    for box, candidate in windows:
        ink, sup, valid = (scene[k][box] for k in ("ink", "supervised", "valid"))
        eligible = valid & in_crop[box] if candidate else valid
        grid = blind_review.encode_label_pixels(ink & sup & eligible, ~ink & sup & eligible, ~ink & eligible)
        kind = "candidate" if candidate else "known_text_positive"
        _, rows = gate(review["reader_criteria"], kind, [(grid, stripes)], scorer=review["localization_scorer"])
        hits += int(rows[0]["localized"])
    assert hits / len(windows) <= 0.05
