"""The gap study end to end on stand-ins.

The scene is the Stage 1 synthetic sheet with two fitted pieces that overlap along the arc. The
once-counted union gives the overlap to the first piece, so the Stage 1 read feeds the second
piece's raster to the detector with its first 48 columns zeroed. The stand-in network answers in
normalized units, as the real detectors do, so the tiles that straddle that blank lose the ink:
the runner has to show the loss, show the same loss on the published surface under the same
blanks, and show both fixes returning it.
"""

from __future__ import annotations

import copy
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import test_sampling_study as study_tests
import test_stage1_runner as stage1_tests
from synthetic import cylinder_mesh
from test_stage1_runner import FIT_RADIUS, FIT_STRIDE, FIT_THETA0, FIT_Z0, _load

from vesuvius_lab import benchmark

manifest = stage1_tests.manifest
wide = stage1_tests.wide
study_runner = study_tests.study_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
GAP_STUDY = REPO_ROOT / "configs" / "studies" / "w040_gap_study" / "study.json"


@pytest.fixture(scope="module")
def gap_runner(study_runner):
    previous = sys.modules.get("colab_w040_sampling_study")
    sys.modules["colab_w040_sampling_study"] = study_runner
    try:
        yield _load("colab_w040_gap_study")
    finally:
        if previous is None:
            sys.modules.pop("colab_w040_sampling_study", None)
        else:
            sys.modules["colab_w040_sampling_study"] = previous


def overlapping_pieces():
    """Two pieces of the same fitted sheet; the second starts six nodes along the first's ten."""
    first = cylinder_mesh(FIT_RADIUS, FIT_STRIDE, 11, 10, z0=FIT_Z0, theta0=FIT_THETA0)
    second = cylinder_mesh(FIT_RADIUS, FIT_STRIDE, 11, 6, z0=FIT_Z0, theta0=FIT_THETA0 + 6 * FIT_STRIDE / FIT_RADIUS)
    return (("piece-0001", first), ("piece-0002", second))


def stand_in_gap_study(gap_runner, study_runner, monkeypatch, tmp_path, wide):
    argv, _ = study_tests.stand_in_study(
        study_runner, monkeypatch, tmp_path, wide, meshes=overlapping_pieces(), network=stage1_tests.stand_in_network
    )
    base = Path(argv[argv.index("--study") + 1])
    gap = copy.deepcopy(benchmark.load_json_strict(GAP_STUDY))
    gap["base_study"] = str(base)
    path = tmp_path / "gap_study.json"
    path.write_text(json.dumps(gap), encoding="utf-8")
    return [
        "--study", str(path), "--pieces-dir", argv[argv.index("--pieces-dir") + 1], "--out-dir", str(tmp_path / "out"),
        "--checkpoint-dir", str(tmp_path / "checkpoints"), "--run-id", "gaps-standin", "--workers", "1",
    ]


def test_the_committed_gap_study_names_its_reads_and_its_base(gap_runner) -> None:
    gap, study = gap_runner.load_gap_study(gap_runner.DEFAULT_STUDY)
    assert list(gap["reads"]) == list(gap_runner.READS) and gap["status"].startswith("EXPLORATORY")
    assert study["study_id"] == "w040_sampling_study_v1" and len(study["pieces"]) == 8
    assert gap["model"] in study["models"]["named_placements"]
    assert set(gap["stated_before_the_run"]) >= {"mechanism", "fix", "bar"}


def test_dry_run_prints_the_plan_without_torch_or_pieces(gap_runner, capsys) -> None:
    assert gap_runner.main(["--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["reads"] == list(gap_runner.READS) and plan["model"] == "argus_v3_ik_clean"
    assert len(plan["pieces"]) == 8 and plan["distance_bands_px"][0] == 0


def test_main_shows_the_blanking_costs_ink_on_either_surface_and_both_fixes_return_it(
    gap_runner, study_runner, monkeypatch, tmp_path, wide, capsys
) -> None:
    argv = stand_in_gap_study(gap_runner, study_runner, monkeypatch, tmp_path, wide)
    assert gap_runner.main(argv) == 0
    printed = capsys.readouterr().out
    run_dir = tmp_path / "out" / "gaps-standin"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    g = gap_runner

    assert summary["pieces_registered"] == ["piece-0001", "piece-0002"] and summary["status"].startswith("EXPLORATORY")
    notes = summary["piece_notes"]
    # The union gives the overlap to the first piece: nothing of it is blanked, most of the second is.
    assert notes["piece-0001"]["blanked_by_the_union_share_of_that"] == 0.0
    assert 0.5 < notes["piece-0002"]["blanked_by_the_union_share_of_that"] < 0.7
    assert summary["pixels"]["crop_pixels_no_piece_covers"] > 2000  # the crop runs past both pieces

    rows = summary["reads_on_common_pixels"]
    assert set(rows) == set(g.READS)
    assert all(row["supervised_px"] == summary["pixels"]["scored_common"] for row in rows.values())
    published = rows[g.PUBLISHED]
    assert published["recall@0.50"] > 0.9 and published["reverse_auc"] <= 0.5

    # The pieces' blanks on the published surface lose most of the ink, and measured statistics return it.
    assert rows[g.PUBLISHED_BLANKED]["recall@0.50"] < published["recall@0.50"] - 0.3
    assert rows[g.PUBLISHED_BLANKED_MEASURED]["recall@0.50"] > published["recall@0.50"] - 0.03
    assert rows[g.PUBLISHED_BLANKED_MEASURED]["reverse_auc"] < 0.55

    # The second piece owns a strip beside its blank. The Stage 1 read loses ink there; either fix returns it.
    second = summary["by_piece_on_common_pixels"]["piece-0002"]
    scores = {name: row["recall@0.50"] for name, row in second["scores"].items()}
    assert scores[g.FITTED] < scores[g.MEASURED] - 0.08 and scores[g.FITTED] < scores[g.UNBLANKED] - 0.04
    near = {name: bands[0] for name, bands in second["recall_by_px_to_nearest_blank_in_the_piece_raster"].items()}
    assert near[g.FITTED]["ink_px"] > 100 and (near[g.FITTED]["from_px"], near[g.FITTED]["to_px"]) == (0.0, 8.0)
    assert near[g.FITTED]["recall"] < near[g.UNBLANKED]["recall"] - 0.15
    assert near[g.FITTED]["recall"] < near[g.MEASURED]["recall"] - 0.3
    # With nothing blanked there is nothing for measured statistics to leave out.
    assert scores[g.BOTH] == scores[g.UNBLANKED]
    # The first piece has no blank inside its raster, and reads the same every way.
    first = summary["by_piece_on_common_pixels"]["piece-0001"]["scores"]
    assert len({first[name]["recall@0.50"] for name in g.FITTED_READS}) == 1

    assert rows[g.MEASURED]["recall@0.50"] > rows[g.FITTED]["recall@0.50"]
    assert rows[g.BOTH]["recall@0.50"] > rows[g.FITTED]["recall@0.50"] and rows[g.BOTH]["reverse_auc"] < 0.55
    crop_table = summary["recall_by_px_to_nearest_uncovered_crop_pixel"]
    assert crop_table[g.PUBLISHED_BLANKED][0]["recall"] < 0.2
    assert crop_table[g.PUBLISHED_BLANKED_MEASURED][0]["recall"] > 0.85

    for name in g.READS:
        assert (run_dir / "pred" / f"{name}_argus_v3_ik_clean_forward.tif").is_file(), name
    with np.load(run_dir / "masks" / "gaps.npz") as saved:
        assert saved["common"].sum() == summary["pixels"]["scored_common"]
        assert set(np.unique(saved["owner"])) == {-1, 0, 1}
        assert np.isfinite(saved["px_to_blank_in_piece_raster"][saved["common"]]).all()
    with zipfile.ZipFile(tmp_path / "out" / "gaps-standin_report.zip") as report:
        names = report.namelist()
        assert "gaps-standin/summary.json" in names and "gaps-standin/masks/gaps.npz" in names
    assert "GAP STUDY, EXPLORATORY" in printed and "recall by pixels to the nearest blank" in printed
    # These stand-ins are not the 2026-11-23 run.
    assert summary["reproduces_2026_11_23"]["within_tolerance"] is False

    with pytest.raises(FileExistsError):
        gap_runner.main(argv)  # a run id is never written twice
