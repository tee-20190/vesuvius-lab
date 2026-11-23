"""The v5 reader rule on the synthetic design families it was chosen on (no real data).

A reduced, deterministic slice of the design sweep: one known-text gate (three panels) per layout
family, honest region and line readers under realistic perturbations, and blind box families
applied to the same panels. Everything is scored by the production ``blind_review`` functions
with the sealed v5 thresholds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import synthetic_layouts as S

from vesuvius_lab import blind_review as br
from vesuvius_lab import stage1

STAGE_DIR = Path(__file__).resolve().parents[1] / "configs" / "stage1" / "herculex_pherc0139_w040_v5"
MANIFEST, _ = stage1.load_sealed(STAGE_DIR)
CRITERIA = MANIFEST["blind_review"]["reader_criteria"]
BOUNDS = CRITERIA["localization"]
LAYOUTS = (("dense_periodic", "band16"), ("dense_irregular", "band16"), ("dense_irregular", "incomplete"),
           ("sparse", "full"), ("column_edge", "band4"), ("partial_labels", "band48"), ("masked", "band16"))
CONDITIONS = ("baseline", "pad4", "round2", "round2_out", "dilate2", "jitter0.005")
PANELS = 3


def localizes(boxes, grid):
    """The sealed per-panel rule, via the production scorer; the displacement rank only if needed."""
    loc = br.localization(boxes, grid)
    cheap = (loc["labelled_ink_px"] > 0 and loc["labelled_blank_px"] > 0 and loc["presumptive_negative_px"] > 0
             and loc["box_union_area"] <= BOUNDS["max_box_union_area"]
             and (loc["ink_recall"] or 0) >= BOUNDS["min_ink_recall"]
             and (loc["informedness"] or -1) >= BOUNDS["min_informedness"])
    if not cheap:
        return False, loc["box_union_area"] > BOUNDS["max_box_union_area"]
    p = br.localization(boxes, grid, displacement=True)["displacement_p"]
    return p is not None and p <= BOUNDS["max_displacement_p"], False


def known_gate(results):
    need = br.localized_required(len(results), CRITERIA["localization_aggregation"])
    return sum(ok for ok, _ in results) >= need and not any(over for _, over in results)


@pytest.fixture(scope="module")
def scenes():
    out = {}
    for n, (layout, sup) in enumerate(LAYOUTS):
        panels = []
        for i in range(PANELS):
            rng = np.random.default_rng(90210 + 37 * n + i)
            ink, shown, region, info = S.layout(layout, rng)
            labelled = S.labelled_ink(sup, ink, rng)
            supervised = S.supervision(sup, labelled, region, rng, info["h"])
            grid = br.encode_label_pixels(labelled & supervised & shown, supervised & ~labelled & shown,
                                          shown & region & ~labelled)
            honest = S.honest_conditions(ink & shown, shown, rng)
            # Keep only the encoded labels and box lists; the full-canvas mask only where a test uses it.
            panels.append({"grid": grid, "shown": shown if layout == "masked" else None, "honest": honest,
                           "random": S.random_nulls(rng, 12)})
        out[(layout, sup)] = panels
    return out


def test_the_sealed_v5_rule_is_the_one_these_families_selected():
    assert BOUNDS == {"min_ink_recall": 0.5, "min_informedness": 0.2, "max_displacement_p": 0.005,
                      "max_box_union_area": 0.8}
    assert CRITERIA["localization_aggregation"]["share_numerator"] == 2


@pytest.mark.parametrize("reader", ["regions", "lines"])
def test_honest_readers_pass_the_known_text_gate_under_realistic_perturbations(scenes, reader):
    failures = []
    for key, panels in scenes.items():
        for cond in CONDITIONS:
            if not known_gate([localizes(p["honest"][cond][reader][0], p["grid"]) for p in panels]):
                failures.append((*key, cond))
    # Region readers pass everywhere. Line readers on perfectly periodic full-width lines carry
    # vertical information only; that family is the documented weak case of the displacement rank.
    allowed = set() if reader == "regions" else {("dense_periodic", "band16", c) for c in CONDITIONS}
    assert set(failures) <= allowed, failures
    assert len(failures) <= (0 if reader == "regions" else 3), failures


def test_blind_box_families_never_pass_a_known_text_gate(scenes):
    fixed = S.fixed_nulls()
    families = {name: fixed[name] for name in ("full_frame", "fixed_halves", "checkerboard", "quarter_stripes",
                                               "central", "quadrants", "insets", "small_insets")}
    families["stripes"] = fixed["stripes"][::3]
    families["grids"] = fixed["grids"][::3]
    panel_passes = trials = 0
    for key, panels in scenes.items():
        for name, patterns in families.items():
            for boxes in patterns:
                results = [localizes(boxes, p["grid"]) for p in panels]
                panel_passes += sum(ok for ok, _ in results)
                trials += len(results)
                assert not known_gate(results), (key, name, boxes)
        for draw in range(12):
            results = [localizes(p["random"][draw], p["grid"]) for p in panels]
            panel_passes += sum(ok for ok, _ in results)
            trials += len(results)
            assert not known_gate(results), (key, "random", draw)
    assert panel_passes <= 0.01 * trials, (panel_passes, trials)


def test_boxing_only_the_visible_part_of_a_masked_panel_is_not_localization(scenes):
    """A reader who boxes where the gray mask is not, without finding the ink, gains nothing."""
    from scipy import ndimage

    for p in scenes[("masked", "band16")]:
        labels, _ = ndimage.label(p["shown"])
        objects = ndimage.find_objects(labels)
        sizes = ndimage.sum(p["shown"], labels, range(1, len(objects) + 1))
        boxes, area = [], 0.0
        for index in np.argsort(-sizes):
            sl = objects[index]
            box_area = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start) / p["shown"].size
            if area + box_area > 0.6:
                continue
            area += box_area
            boxes.append([sl[1].start / 1024, sl[0].start / 1024, sl[1].stop / 1024, sl[0].stop / 1024])
        loc = br.localization(boxes, p["grid"], displacement=True)
        assert loc["informedness"] < BOUNDS["min_informedness"] or loc["displacement_p"] > BOUNDS["max_displacement_p"]
