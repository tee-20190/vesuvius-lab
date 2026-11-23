"""The sealed v3 localization rule, re-derived on the real w040 windows.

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
STAGE_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v3"
V2_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v2"
PRIMARY = "argus_v3_ik_clean"
HONEST = ("stroke128", "stroke192", "stroke256", "stroke512", "regions", "lines")
INFORMATION_FREE = ("full_frame", "fixed_halves", "checkerboard", "stripes", "random")
T_GRID = [1.0 + 0.25 * k for k in range(17)]  # 1.0 .. 5.0

pytest.importorskip("tifffile")  # the reference mesh is a tifxyz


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
        all(v is not None for v in values)
        and loc["box_union_area"] <= bounds["max_box_union_area"]
        and loc["ink_recall"] >= bounds["min_ink_recall"]
        and loc["precision"] >= bounds["min_precision"]
        and loc["iou"] >= bounds["min_iou"]
        and loc["recall_per_area"] >= threshold
    )


def gate(criteria, kind, panels):
    """One reader's aggregated localization check over ``panels`` = [(grid, boxes)], via the real scorer."""
    key = {"panels": [{"panel_id": f"{n:016x}", "panel_type": kind, "model": PRIMARY, "label_grid": grid}
                      for n, (grid, _) in enumerate(panels)]}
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
    panel, cells = review["panel_px"], review["label_grid_cells"]
    rng = np.random.default_rng(20261122)

    def entry(visible, grid):
        return {"grid": grid, "honest": honest_boxes(visible), "gaming": gaming_boxes(visible, rng)}

    known = []
    for window in positive:
        box = (slice(window["row"], window["row"] + panel), slice(window["col"], window["col"] + panel))
        grid = blind_review.label_grid((ink & supervised)[box] & valid[box], (supervised & ~ink)[box] & valid[box], cells)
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
                    tiles[(y, x)] = entry(ink[box], blind_review.label_grid((ink & sup)[box], (sup & ~ink)[box], cells))
    criteria = review["reader_criteria"]
    return {
        "manifest": manifest, "criteria": criteria, "known": known, "tiles": tiles, "phases": phases,
        "runner": runner, "ink": ink, "supervised": supervised, "valid": valid, "cells": cells, "panel": panel,
    }


def all_panels(scene):
    return [k for k in scene["known"]] + list(scene["tiles"].values())


def pass_rates(scene, threshold):
    bounds = scene["criteria"]["localization"]
    honest, gaming = {}, {}
    for p in all_panels(scene):
        for name, boxes in p["honest"].items():
            if boxes:
                honest.setdefault(name, []).append(rule(blind_review.localization(boxes, p["grid"]), bounds, threshold))
        for family, sets in p["gaming"].items():
            for boxes in sets:
                gaming.setdefault(family, []).append(rule(blind_review.localization(boxes, p["grid"]), bounds, threshold))
    return {k: float(np.mean(v)) for k, v in honest.items()}, {k: float(np.mean(v)) for k, v in gaming.items()}


def test_the_sealed_threshold_lies_inside_the_band_the_real_windows_allow(scene):
    sealed = scene["criteria"]["localization"]["min_recall_per_area"]
    sweep = {t: pass_rates(scene, t) for t in T_GRID}
    base = pass_rates(scene, 0.0)[0]
    # Lowest threshold at which no information-free gaming family false-passes more than 5% of panels
    low = min(t for t, (_, gaming) in sweep.items() if all(gaming[f] <= 0.05 for f in INFORMATION_FREE))
    # Highest threshold that costs no honest reader more than two points of per-panel pass rate
    high = max(t for t, (honest, _) in sweep.items() if all(honest[k] >= base[k] - 0.02 for k in HONEST))
    assert low <= sealed <= high and high - low >= 0.5, (low, sealed, high)
    assert sealed > 1 / scene["criteria"]["localization"]["max_box_union_area"]  # a box at the cap never passes


def test_honest_readers_pass_and_gaming_fails_at_the_sealed_threshold(scene):
    sealed = scene["criteria"]["localization"]["min_recall_per_area"]
    honest, gaming = pass_rates(scene, sealed)
    assert honest["stroke128"] >= 0.9 and honest["stroke192"] >= 0.85, honest
    assert all(rate >= 0.65 for rate in honest.values()), honest
    assert gaming["full_frame"] == gaming["fixed_halves"] == gaming["best_half"] == 0.0, gaming
    assert gaming["checkerboard"] == gaming["stripes"] == 0.0 and gaming["random"] <= 0.05, gaming


def test_the_scorer_applies_exactly_this_rule(scene):
    """The per-panel rule above is the one blind_review.score_verdict applies, panel for panel."""
    bounds = scene["criteria"]["localization"]
    for p in all_panels(scene)[:12]:
        for boxes in [*p["honest"].values(), *p["gaming"]["random"][:4], *p["gaming"]["fixed_halves"]]:
            if not boxes:
                continue
            _, rows = gate(scene["criteria"], "candidate", [(p["grid"], boxes)])
            expected = rule(blind_review.localization(boxes, p["grid"]), bounds, bounds["min_recall_per_area"])
            assert rows[0]["localized"] is expected


def test_reader_gates_pass_for_honest_and_fail_for_gaming_readers(scene):
    criteria, tiles, phases = scene["criteria"], scene["tiles"], scene["phases"]
    for name in HONEST:
        known_ok, _ = gate(criteria, "known_text_positive", [(k["grid"], k["honest"][name]) for k in scene["known"]])
        assert known_ok, name
        passed = [gate(criteria, "candidate", [(tiles[t]["grid"], tiles[t]["honest"][name]) for t in top])[0] for top in phases]
        assert np.mean(passed) >= (1.0 if name in ("stroke128", "stroke192") else 0.75), (name, np.mean(passed))
    for family in ("full_frame", "best_half", "checkerboard", "stripes"):
        passed = [gate(criteria, "candidate", [(tiles[t]["grid"], tiles[t]["gaming"][family][0]) for t in top])[0] for top in phases]
        assert not any(passed), family
        assert not gate(criteria, "known_text_positive", [(k["grid"], k["gaming"][family][0]) for k in scene["known"]])[0]
    for draw in range(8):
        passed = [gate(criteria, "candidate", [(tiles[t]["grid"], tiles[t]["gaming"]["random"][draw]) for t in top])[0]
                  for top in phases]
        assert sum(passed) <= 1, draw


def test_the_v2_rule_would_have_failed_natural_boxes_on_known_text(scene):
    """Why v3 exists: enrichment over supervised-ink prevalence rejects tight boxes on w040."""
    v2, _ = stage1.load_sealed(V2_DIR)
    v2_criteria = v2["blind_review"]["reader_criteria"]
    failing = [not gate(v2_criteria, "known_text_positive", [(k["grid"], k["honest"]["regions"])])[0] for k in scene["known"]]
    assert sum(failing) >= 2
    assert all(gate(scene["criteria"], "known_text_positive", [(k["grid"], k["honest"]["regions"])])[0] for k in scene["known"])


def test_the_donor_guard_keeps_masked_known_text_scoreable(scene):
    runner, guard = scene["runner"], scene["manifest"]["controls"]["window_selection"]["masked_known_text_donor"]
    ink, supervised, valid, panel, cells = (scene[k] for k in ("ink", "supervised", "valid", "panel", "cells"))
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
                grid = blind_review.label_grid(lab_ink & mask, lab_blank & mask, cells)
                scoreable = (lab_ink & mask).any() and (lab_blank & mask).any()
                if donor is None:
                    rejected_unscoreable += not scoreable
                    continue
                accepted += 1
                assert scoreable  # an accepted donor always leaves the panel scoreable
                boxes = _stroke_boxes(ink[box] & mask, 128)
                localized.append(bool(boxes) and rule(blind_review.localization(boxes, grid), bounds, bounds["min_recall_per_area"]))
    assert accepted >= 16 and np.mean(localized) >= 0.9, (accepted, np.mean(localized))


def test_k_of_n_tolerates_one_noisy_panel_but_not_a_pattern():
    aggregation = benchmark.load_json_strict(STAGE_DIR / "manifest.json")["blind_review"]["reader_criteria"]["localization_aggregation"]
    required = [blind_review.localized_required(n, aggregation) for n in range(1, 7)]
    assert required == [1, 1, 2, 3, 4, 4]
    assert all(n - r <= max(1, math.floor(n / 3)) for n, r in zip(range(1, 7), required))
    assert copy.deepcopy(aggregation)["strict_area_cap"] is True
