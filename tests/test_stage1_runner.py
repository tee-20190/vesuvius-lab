"""Torch-free checks of the Stage 1 Colab runner: gating, planning, and its numeric glue.

The runner imports torch lazily and HerculeX never, so its sealing and admission gates run on the
workstation. The synthetic end-to-end test drives the same functions the Colab run calls
(reload meshes from disk, register, orient, depth-align, sample, tile-predict, map to the canvas,
score, build an air-gap control) on a small winding with a stand-in for the ink network.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from synthetic import CENTRE, array_volume, cylinder_mesh, make_mesh

from vesuvius_lab import benchmark, stage1, tifxyz
from vesuvius_lab import ct_sampling as cs

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = REPO_ROOT / "configs" / "stage1" / "herculex_pherc0139_w040_v6"
SAMPLE, VOLUME = "PHerc0139", "20250728140407"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    # The runner imports its sibling script by name, as Python resolves it when the runner is
    # started as `python scripts/colab_stage1_herculex.py`.
    previous = sys.modules.get("colab_blackwell_baseline")
    sys.modules["colab_blackwell_baseline"] = _load("colab_blackwell_baseline")
    try:
        yield _load("colab_stage1_herculex")
    finally:
        if previous is None:
            sys.modules.pop("colab_blackwell_baseline", None)
        else:
            sys.modules["colab_blackwell_baseline"] = previous


@pytest.fixture(scope="module")
def manifest():
    return benchmark.load_json_strict(STAGE_DIR / "manifest.json")


# ---------------------------------------------------------------- gating and planning


def test_runner_imports_without_torch_and_reuses_the_parity_bound_network(runner):
    assert "torch" not in sys.modules
    assert runner.baseline.VILLA_PINNED_COMMIT == "c8f3ba45304f0a317a49a155929e30d294f201eb"
    # the network, weights and receipt check are the Sprint 2 runner's own functions, not copies
    for name in ("build_ink_model", "load_weights", "load_model", "make_predict", "verify_parity_receipt"):
        assert not hasattr(runner, name) and callable(getattr(runner.baseline, name))


def test_plan_follows_from_the_sealed_manifest(runner, manifest):
    plan = runner.stage_plan(manifest)
    assert plan["herculex"]["unit"] == "rows-0011-0023" and plan["herculex"]["owned_native_z"] == [2944, 5760]
    assert plan["ct"] == "PHerc0139:20250728140407" and plan["gating_model"] == "argus_v3_ik_clean"
    # one window, exactly the published one: layers 6..22 of a stack whose layer k sits at k - 13.5
    assert plan["reference_stack_offsets_vox"] == [k - 13.5 for k in range(6, 23)] and plan["window_starts"] == [0]
    assert plan["air_gap_clear_span_vox"] == [-9, 9] and plan["panel_px"] == 1024
    # the only coordinates the HerculeX export step ever receives: the crop's bounds grown by 64 voxels
    assert plan["export_box_xyz"] == [[3362.0, 2219.0, 3005.0], [4508.0, 4095.0, 5282.0]]
    assert set(plan["herculex"]["environment"]) == {
        "HERCULEX_LANE", "HERCULEX_UNIT_ROWS", "HERCULEX_LIST_CT_BRICKS", "HERCULEX_FETCH_CONNECTIONS", "HERCULEX_DATA",
    }


def test_dry_run_verifies_the_seal_and_lists_what_is_missing(runner, capsys):
    assert runner.main(["--stage-dir", str(STAGE_DIR), "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (
        report["stage_id"] == "stage1_herculex_pherc0139_w040_v6"
        and len(report["freeze_digest"]) == 64
    )
    assert report["single_checkout_verified"] is True and len(report["code_sha256"]) == 18
    assert report["admissible"] is False
    for flag in ("--expected-freeze-digest", "--expected-commit", "--parity-receipt"):
        assert f"{flag} not supplied" in report["not_admissible_because"]
    assert report["parity_receipt"]["verified"] is False
    assert any("live GPU" in item for item in report["not_checked_by_dry_run"])
    assert "torch" not in sys.modules


def test_dry_run_verifies_a_supplied_parity_receipt_strictly(runner, capsys, monkeypatch, tmp_path):
    receipt = tmp_path / "parity_receipt.json"
    receipt.write_text("{}", encoding="utf-8")
    argv = ["--stage-dir", str(STAGE_DIR), "--dry-run", "--parity-receipt", str(receipt)]
    assert runner.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["parity_receipt"]["verified"] is False and report["admissible"] is False
    assert any(item.startswith("invalid --parity-receipt") for item in report["not_admissible_because"])
    seen = {}

    def strict(path, **pins):
        seen.update(pins, path=path)
        return {"gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "verified_effective_amp": {}}

    monkeypatch.setattr(runner.baseline, "verify_parity_receipt", strict)
    assert runner.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["parity_receipt"]["verified"] is True and "Blackwell" in report["parity_receipt"]["gpu"]
    assert seen["path"] == receipt and set(seen) >= {"expected_freeze_digest", "required_models", "expected_checkpoints",
                                                     "expected_code_sha256"}
    assert not any("parity" in item for item in report["not_admissible_because"])


def test_a_wrong_expected_digest_or_commit_stops_before_anything_runs(runner):
    with pytest.raises(SystemExit, match="Freeze digest mismatch"):
        runner.main(["--stage-dir", str(STAGE_DIR), "--dry-run", "--expected-freeze-digest", "0" * 64])
    with pytest.raises(SystemExit, match="Git commit mismatch"):
        runner.main(["--stage-dir", str(STAGE_DIR), "--dry-run", "--expected-commit", "0" * 40])


def test_a_real_run_is_refused_without_admission(runner, monkeypatch):
    with pytest.raises(SystemExit):  # on the workstation the platform guard fires first
        runner.main(["--stage-dir", str(STAGE_DIR)])
    monkeypatch.setattr(runner.baseline, "check_workstation_guard", lambda: None)
    with pytest.raises(SystemExit, match="Refusing to start Stage 1"):
        runner.main(["--stage-dir", str(STAGE_DIR)])
    assert "torch" not in sys.modules


def test_admission_needs_a_committed_seal_and_all_three_pins(runner):
    args = runner.parse_args(["--stage-dir", "x"])
    committed, dirty = {"state": "committed"}, {"state": "dirty"}
    assert len(runner.admission_problems(args, committed, None)) == 3
    args = runner.parse_args([
        "--stage-dir", "x", "--expected-freeze-digest", "a" * 64, "--expected-commit", "b" * 40, "--parity-receipt", "p.json",
    ])
    assert runner.admission_problems(args, committed, None) == []
    assert "git seal state is 'dirty'" in runner.admission_problems(args, dirty, None)[0]
    assert "single-checkout" in runner.admission_problems(args, committed, "loaded from site-packages")[0]


def test_a_run_id_never_issues_a_second_blinded_bundle(runner, tmp_path):
    # A resumed run draws new panel ids; rewriting the zip or its key would orphan verdicts already given.
    paths = runner.bundle_paths(tmp_path, "stage1-20261122T000000Z")
    assert paths["bundle"].name == "stage1-20261122T000000Z_blinded_review.zip"
    assert paths["commitment"].name == "stage1-20261122T000000Z_blinded_commitment.json"
    # the reader's zip and the commitment sit beside the run directory; only the sealed key is inside it
    assert paths["bundle"].parent == paths["commitment"].parent == tmp_path
    assert paths["key"] == tmp_path / "stage1-20261122T000000Z" / "blinded_key.json"
    runner.refuse_reissue(tmp_path, "stage1-20261122T000000Z")
    # Any one of the three is enough: the zip and the commitment are what gets moved out to readers,
    # and the key they leave behind must not be overwritten either.
    paths["key"].parent.mkdir()
    assert "signer" not in paths  # the signer is created in custody only
    # A signer left beside the outputs by an earlier protocol counts as an issue too.
    legacy = tmp_path / "stage1-20261122T000000Z_decision_signer.key"
    for target in (paths["bundle"], paths["commitment"], paths["key"], legacy):
        target.write_bytes(b"issued")
        with pytest.raises(SystemExit, match="already issued a blinded bundle"):
            runner.refuse_reissue(tmp_path, "stage1-20261122T000000Z")
        runner.refuse_reissue(tmp_path, "stage1-20261123T000000Z")  # another run id is unaffected
        target.unlink()


def make_custody_originals(runner, tmp_path, root=None):
    """Issue a tiny real bundle, key and commitment, and the custody folder, as step 13 does."""
    out = tmp_path / "outputs"
    issued = runner.bundle_paths(out, "run")
    issued["key"].parent.mkdir(parents=True)
    custody = runner.create_custody(root or tmp_path / "custody", "run")
    binding = {"stage_id": "s", "freeze_digest": "f" * 64}
    bundle = runner.blind_review.write_bundle(
        issued["bundle"], [("a" * 16, np.zeros((8, 8), np.uint8))], bundle_id="b", pixel_size_um=1.0,
        binding=binding, public_key=custody["public"],
    )
    runner.blind_review.write_key(
        issued["key"], issued["commitment"], bundle=bundle,
        entries=[{"panel_id": "a" * 16, "panel_type": "air_gap"}], extra={**binding, "run_id": "run"},
    )
    statement = runner.issue_custody(issued, custody, "run", bundle)
    return issued, custody, statement


def test_private_custody_modes_at_creation(runner, monkeypatch, tmp_path):
    import stat

    opened, made = {}, {}
    real_open, real_mkdir = os.open, os.mkdir

    def record_open(path, flags, mode=0o777, **kwargs):
        if flags & os.O_CREAT:
            opened[Path(path)] = mode
        return real_open(path, flags, mode, **kwargs)

    def record_mkdir(path, mode=0o777, **kwargs):
        made[Path(path)] = mode
        return real_mkdir(path, mode, **kwargs)

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(os, "mkdir", record_mkdir)
    root = tmp_path / "custody"
    paths = runner.custody_paths(root, "run")
    previous = os.umask(0o022)
    try:
        _, _, statement = make_custody_originals(runner, tmp_path, root)
        runner.write_custody_zip(root, "run")
    finally:
        os.umask(previous)
    for path in (root, paths["folder"]):
        assert made[path] == 0o700
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o700
    for path in (paths["signer"], paths["statement"], paths["key"], paths["commitment"], paths["zip"]):
        assert opened[path] == 0o600
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # exactly one private signer exists, in custody; the ZIP and the outputs hold none
    signer_bytes = paths["signer"].read_bytes()
    everywhere = [p for p in tmp_path.rglob("*") if p.is_file() and p.read_bytes() == signer_bytes]
    assert everywhere == [paths["signer"]]
    with zipfile.ZipFile(paths["zip"]) as archive:
        assert sorted(Path(n).name for n in archive.namelist()) == sorted(
            [paths["statement"].name, paths["commitment"].name, paths["key"].name])
        assert all(archive.read(n) != signer_bytes for n in archive.namelist())
    assert statement["statement_sha256"] == runner.storage.sha256_file(paths["statement"])


@pytest.mark.parametrize(("custody_failure", "archive_failure"), [(True, False), (False, True), (True, True)])
def test_incomplete_export_returns_failure_and_names_closed_parts_and_originals(
    runner, monkeypatch, tmp_path, capsys, custody_failure, archive_failure
):
    issued, custody, statement = make_custody_originals(runner, tmp_path)
    root = tmp_path / "custody"
    run = issued["key"].parent
    fitted = tmp_path / "fitted"
    fitted.mkdir()
    (fitted / "piece").write_bytes(b"mesh")
    for name in ("a", "b"):
        (run / name).write_bytes(b"x" * 750)
    write = zipfile.ZipFile.write

    def fail_during_write(archive, path, *args, **kwargs):
        if custody_failure and Path(path).parent == runner.custody_paths(root, "run")["folder"]:
            raise OSError("custody media full")
        if archive_failure and Path(path) == run / "b":
            raise OSError("second part failed")
        return write(archive, path, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "write", fail_during_write)
    assert runner.export_run(run, fitted, issued, root, 1100, statement_sha256=statement["statement_sha256"]) != 0
    report = capsys.readouterr()
    block = report.out.split("STAGE 1 CUSTODY", 1)[1]
    for original in (*issued.values(), custody["paths"]["signer"]):
        assert original.is_file() and str(original) in block
    assert str(custody["paths"]["folder"]) in block and statement["statement_sha256"] in block
    assert "contain the sealed key blinded_key.json" in block
    for part in run.parent.glob("*.part*.zip"):
        with zipfile.ZipFile(part) as archive:
            assert archive.testzip() is None
        assert str(part) in block
    assert str(run.parent / "run.part01.zip") in block
    assert str(run.parent / "run_fitted_unit.part01.zip") in block
    if custody_failure:
        assert "custody media full" in report.err and not runner.custody_paths(root, "run")["zip"].exists()
    if archive_failure:
        assert str(run) in report.err and "second part failed" in report.err
        assert "run.part02.zip" not in block and not (run.parent / "run.part02.zip").exists()


def test_historical_seals_and_other_reader_instructions_are_not_admissible(runner, capsys, monkeypatch):
    for old in ("herculex_pherc0139_w040_v1", "herculex_pherc0139_w040_v2", "herculex_pherc0139_w040_v3",
                "herculex_pherc0139_w040_v4", "herculex_pherc0139_w040_v5"):
        assert runner.main(["--stage-dir", str(REPO_ROOT / "configs" / "stage1" / old), "--dry-run"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert "execution requires the v6 review protocol" in report["not_admissible_because"]
    monkeypatch.setattr(runner.blind_review, "INSTRUCTIONS", runner.blind_review.INSTRUCTIONS + "\nBox everything.\n")
    assert runner.main(["--stage-dir", str(STAGE_DIR), "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "the reader instructions in blind_review.py are not the ones this stage sealed" in report["not_admissible_because"]


def test_masked_known_text_takes_the_first_donor_that_keeps_its_labels_evaluable(runner, manifest):
    guard = manifest["controls"]["window_selection"]["masked_known_text_donor"]
    size = 128
    valid = np.ones((size, size), dtype=bool)
    ink = np.zeros((size, size), dtype=bool)
    ink[:, :64] = True  # left half supervised ink, right half supervised blank
    blank = ~ink

    def donor(number, columns):
        cleared = np.zeros((size, size), dtype=bool)
        cleared[:, columns] = True
        return {"number": number, "control": {"cleared": cleared}}

    donors = [donor(0, slice(100, 128)), donor(1, slice(0, 128)), donor(2, slice(32, 96))]
    small = {**guard, "min_shown_supervised_ink_px": 64 * 64, "min_shown_supervised_blank_px": 1}
    # turn 0: donor 0 shows blank only, so donor 1 is taken; turn 2 starts at donor 2, which qualifies
    chosen, kept = runner.masked_donor(donors, 0, valid, ink, blank, small)
    assert chosen["number"] == 1 and kept["kept_supervised_ink_px"] == 128 * 64 and kept["donors_tried"] == 2
    assert runner.masked_donor(donors, 2, valid, ink, blank, small)[0]["number"] == 2
    # a share of the window's own supervised ink is required as well
    assert runner.masked_donor(donors, 2, valid, ink, blank, {**small, "min_shown_ink_share_of_window": 0.6})[0]["number"] == 1
    # no donor keeps enough: the window is shown whole and the reason recorded
    none, why = runner.masked_donor(donors[:1], 0, valid, ink, blank, small)
    assert none is None and why["accepted"] is False and why["donors_tried"] == 1


def test_custody_must_lie_outside_the_outputs(runner, monkeypatch, tmp_path, wide):
    with pytest.raises(SystemExit, match="must lie outside --out-dir"):
        stand_in_run(runner, monkeypatch, tmp_path, wide, pieces={}, extra=["--custody-dir", str(tmp_path / "out" / "custody")])


def test_control_windows_follow_the_sealed_rule_and_mark_the_masked_ones(runner, manifest):
    spec = copy.deepcopy(manifest)
    spec["reference"]["crop"].update({"rows": [0, 96], "cols": [0, 48]})
    spec["controls"]["panel_px"] = 32
    spec["controls"]["window_selection"].update({"lattice_px": 16, "min_separation_px": 16})
    ink = np.zeros((96, 400), dtype=bool)
    ink[8:24, 96:112] = True  # 256 px of writing
    ink[8:20, 176:192] = True  # 192 px
    ink[8:16, 256:272] = True  # 128 px
    everywhere = np.ones_like(ink)
    supervised = ink.copy()  # labelled around the writing, and on one stretch of blank papyrus further along
    supervised[:, 320:] = True
    positive, blank = runner.control_windows(ink, supervised, everywhere, spec)
    # the sealed counts: two whole windows and one masked window of each kind, best first
    assert [(w["score_px"], w["masked"]) for w in positive] == [(256, False), (192, False), (128, True)]
    assert [w["masked"] for w in blank] == [False, False, True] and all(w["score_px"] == 32 * 32 for w in blank)
    boxes = [(w["row"], w["row"] + 32, w["col"], w["col"] + 32) for w in positive + blank]
    for index, (r0, r1, c0, c1) in enumerate(boxes):
        assert c0 >= 48 + 16  # clear of the scoring crop
        if index >= 3:
            assert not ink[r0:r1, c0:c1].any()  # a blank window holds no labelled ink at all
        for q0, q1, d0, d1 in boxes[:index]:
            assert r0 >= q1 + 16 or q0 >= r1 + 16 or c0 >= d1 + 16 or d0 >= c1 + 16  # and of every earlier window
    # with fewer windows than asked for, it is the masked ones that go
    spec["controls"]["known_text_positive"]["count"] = 3
    assert [w["masked"] for w in runner.control_windows(ink, supervised, everywhere, spec)[0]] == [False, False, False]
    # the whole windows are chosen before any masked one, so a masked window never takes a whole one's place
    spec["controls"]["known_text_positive"].update({"count": 1, "masked_count": 2})
    assert [(w["score_px"], w["masked"]) for w in runner.control_windows(ink, supervised, everywhere, spec)[0]] == [
        (256, False), (192, True), (128, True),
    ]


def test_owned_pixels_are_the_crop_pixels_the_registration_gives_a_piece(runner):
    owner = np.full((10, 12), -1)
    owner[2:8, 3:9], owner[2:8, 9:12] = 0, 1
    rows, cols = np.meshgrid(np.arange(10.0), np.arange(12.0), indexing="ij")
    # piece pixel = 1.01 x canvas pixel + (5, 7), in a region that starts at piece pixel (4, 4); stride 16
    mapping = SimpleNamespace(owner=owner, row=(1.01 * rows + 5) / 16, col=(1.01 * cols + 7) / 16)
    first = runner.owned_pixels(mapping, 0, 16, (4, 4), (20, 24))
    assert first.sum() == 36 and first[3:9, 6:12].all()
    second = runner.owned_pixels(mapping, 1, 16, (4, 4), (20, 24))
    assert second.sum() == 18 and second[3:9, 12:15].all() and not (first & second).any()  # no pixel is owned twice
    # a piece sampled twice as finely as the canvas: the pixels between two crop pixels are filled, the outline stays
    fine = SimpleNamespace(owner=owner, row=(2 * rows + 1) / 16, col=(2 * cols + 1) / 16)
    filled = runner.owned_pixels(fine, 0, 16, (0, 0), (24, 28))
    assert filled.sum() == 11 * 11 and filled[5:16, 7:18].all()
    assert not runner.owned_pixels(mapping, 2, 16, (4, 4), (20, 24)).any()


@pytest.mark.parametrize(
    "bad",
    [
        ["--expected-freeze-digest", "XYZ"], ["--expected-commit", "abc"], ["--min-free-gb", "5"], ["--batch-size", "0"],
        ["--workers", "0"], ["--ct-cache-chunks", "255"], ["--run-id", "../escape"],  # one sampler read can need 80 chunks
    ],
)
def test_argument_validation(runner, bad):
    with pytest.raises(SystemExit):
        runner.parse_args(["--stage-dir", "x", *bad])


def test_unsealed_stage_directory_is_refused(runner, tmp_path):
    (tmp_path / "manifest.json").write_bytes((STAGE_DIR / "manifest.json").read_bytes())
    with pytest.raises(stage1.Stage1Error, match="not sealed"):
        runner.main(["--stage-dir", str(tmp_path), "--dry-run"])


def test_every_imported_code_file_is_bound_to_the_checkout(runner):
    paths = runner.expected_code_paths()
    assert set(paths) == (set(stage1.STAGE1_CODE_FILES) | set(benchmark.REQUIRED_CODE_FILES)) - {
        "src/vesuvius_lab/catalog.py", "scripts/colab_villa_parity_check.py",  # hashed, but not imported here
    }
    for rel, actual in paths.items():
        assert Path(actual).resolve() == (REPO_ROOT / rel).resolve()


# ---------------------------------------------------------------- synthetic end to end

REF_RADIUS, FIT_RADIUS = 200.0, 202.0  # reference just inside the written face; the fit on the ridge
REF_STRIDE, FIT_STRIDE = 20, 16
REF_Z0, REF_THETA0 = 20.0, 0.10
FIT_Z0, FIT_THETA0 = 14.0, 0.07


def ink_pattern(z, theta):
    """Known writing: a checker of 10-voxel cells along z and along the arc."""
    return ((np.floor(z / 10.0) % 2) == 0) & ((np.floor(theta * 20.0) % 2) == 0)


def synthetic_scan(written_until: float = np.inf):
    """One sheet (radius 198..205, written on its three axis-facing voxels) in noisy air.

    Laid out like the measured w040 geometry: the reference mesh (radius 200) sits just inside
    the written face, so the face rule finds the fall one voxel towards the axis from it, and a
    ridge-following fit (radius 202) sits two voxels further out. Past the angle
    ``written_until`` the sheet is blank papyrus.
    """
    shape = (190, 600, 600)
    z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij", sparse=True)
    radius = np.hypot(x - CENTRE[0], y - CENTRE[1])
    theta = np.arctan2(y - CENTRE[1], x - CENTRE[0])
    tissue = (radius >= 198.0) & (radius <= 205.0)
    written = tissue & (radius <= 200.0) & ink_pattern(z, theta) & (theta < written_until)
    rng = np.random.default_rng(11)
    volume = np.where(tissue, 120.0, 50.0) + np.where(written, 70.0, 0.0) + rng.normal(0, 4.0, size=np.broadcast_shapes(z.shape, radius.shape))
    return array_volume(np.clip(volume, 0, 255).astype(np.uint8), chunks=(64, 64, 64), max_cached_chunks=4096)


def stand_in_network(batch):
    """A small depth-ordered stand-in for the ink network (the real one needs a GPU).

    It answers "ink" where a column's brightest layer stands out above the patch's usual sheet
    brightness AND has sheet two layers before it and air two layers after it: writing on the
    face of the sheet that the layers run towards. Read backwards, the same column fails the
    second test, so reversed depth order is a real negative control here too.
    """
    x = batch[:, 0]
    peak = x.argmax(axis=1)
    top = x.max(axis=1)
    usual = np.median(top, axis=(1, 2), keepdims=True)
    before = np.take_along_axis(x, np.clip(peak - 2, 0, x.shape[1] - 1)[:, None], axis=1)[:, 0]
    after = np.take_along_axis(x, np.clip(peak + 2, 0, x.shape[1] - 1)[:, None], axis=1)[:, 0]
    stands_out = 1.0 / (1.0 + np.exp(-(top - usual - 4.0)))
    faces_forward = 1.0 / (1.0 + np.exp(-(before - after)))
    return (stands_out * faces_forward).astype(np.float32)


@pytest.fixture(scope="module")
def scene(runner, manifest, tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("run")
    small = copy.deepcopy(manifest)
    small["reference"]["labels"]["shape"] = [160, 240]
    small["reference"]["crop"].update({"rows": [20, 120], "cols": [20, 200]})
    small["registration"]["min_matched_px_per_piece"] = 500
    small["sampling"]["render_tile_px"] = 64
    reference = cylinder_mesh(REF_RADIUS, REF_STRIDE, 8, 12, z0=REF_Z0, theta0=REF_THETA0)
    tifxyz.write_tifxyz(run_dir / "reference_mesh", reference)
    ct = synthetic_scan()
    canvas = (160, 240)
    rows, cols = np.meshgrid(np.arange(canvas[0]), np.arange(canvas[1]), indexing="ij")
    ink = ink_pattern(REF_Z0 + rows + 0.5, REF_THETA0 + (cols + 0.5) / REF_RADIUS)  # labels at pixel centres
    ref = {
        "mesh": tifxyz.load_verified(run_dir / "reference_mesh", tifxyz.folder_sha256(run_dir / "reference_mesh")),
        "ct": ct, "ink": ink, "supervised": np.ones(canvas, dtype=bool),
        "canvas_valid": stage1.canvas_validity(reference, canvas, "center"),
        "render_limits": stage1.render_limits(reference, canvas, "center"),
    }
    return {"manifest": small, "ref": ref, "run_dir": run_dir, "entry": {"patch_size": 32, "stride": 16, "batch_size": 8}}


def write_exported(fitted_root: Path, sampling_root: Path, name: str, mesh, bridged=None):
    """Write a fitted piece and its sampling mesh the way the driver's export reports them.

    ``bridged`` marks nodes the sampling mesh carries as INTERPOLATED rather than LOCKED.
    """
    meta = {"sample": SAMPLE, "scan": VOLUME, "piece": int(name.split("-")[1]), "voxel_um": 9.362}
    fitted = make_mesh(mesh.xyz, FIT_STRIDE, valid=mesh.valid, **meta)
    fitted_hashes = tifxyz.write_tifxyz(fitted_root / name, fitted)
    (fitted_root / name / "valid.npy").unlink()  # HerculeX pieces carry no valid.npy
    fitted_hashes.pop("valid.npy")
    sampling = make_mesh(mesh.xyz, FIT_STRIDE, valid=mesh.valid, **meta, derived_from_sha256=fitted_hashes)
    if bridged is not None:
        sampling.quality[bridged & mesh.valid] = tifxyz.QUALITY_INTERPOLATED
    sampling_hashes = tifxyz.write_tifxyz(sampling_root / name, sampling)
    locked = int((sampling.quality == tifxyz.QUALITY_LOCKED).sum())
    return {
        "piece": name, "fitted_folder": str(fitted_root / name), "fitted_sha256": fitted_hashes,
        "sampling_folder": str(sampling_root / name), "sampling_sha256": sampling_hashes,
        "cells": {"locked": locked, "interpolated_by_fit": 0, "bridged_for_sampling": int(mesh.valid.sum()) - locked},
    }


def exported_piece(scene, name, mesh):
    run_dir = scene["run_dir"]
    return write_exported(run_dir / "herculex", run_dir / "meshes" / "sampling", name, mesh)


def fitted_mesh(*, mirrored=False, radius=FIT_RADIUS):
    mesh = cylinder_mesh(radius, FIT_STRIDE, 11, 18, z0=FIT_Z0, theta0=FIT_THETA0)
    return make_mesh(np.ascontiguousarray(mesh.xyz[:, :, ::-1]), FIT_STRIDE) if mirrored else mesh


def run_candidate(runner, scene, name, mesh):
    """The runner's own path from an exported mesh to scores on the canvas."""
    manifest, ref = scene["manifest"], scene["ref"]
    pieces = runner.load_pieces({"exported": [exported_piece(scene, name, mesh)]}, ref, manifest, scene["run_dir"])
    mapping, keep = runner.register_crop(pieces, ref, manifest)
    crop = manifest["reference"]["crop"]
    window = (slice(*crop["rows"]), slice(*crop["cols"]))
    ink, supervised = ref["ink"][window], ref["supervised"][window]
    out = {"pieces": pieces, "mapping": mapping, "keep": keep, "ink": ink, "supervised": supervised}
    if not keep:
        return out
    region = runner.candidate_region(pieces[keep[0]], mapping, 0)
    rendered = runner.render_candidate(pieces[keep[0]], ref, manifest, *region)
    maps = runner.predict_maps(rendered, scene["entry"], stand_in_network, manifest["sampling"]["model_depth"], 1)
    canvas = {d: np.zeros(ink.shape, dtype=np.float32) for d in maps}
    covered = np.zeros(ink.shape, dtype=bool)
    for direction, value in maps.items():
        mine, values, ok = runner.to_canvas(value, rendered["valid"], rendered["origin"], mapping, 0, FIT_STRIDE)
        canvas[direction][mine] = values
        covered[mine] = ok
    out.update({"rendered": rendered, "maps": maps, "canvas": canvas, "covered": covered})
    return out


@pytest.fixture(scope="module")
def reference_render(runner, scene):
    manifest, ref = scene["manifest"], scene["ref"]
    crop = manifest["reference"]["crop"]
    roi = (crop["rows"][0], crop["rows"][1], crop["cols"][0], crop["cols"][1])
    rendered = runner.render_reference_window(ref, manifest, roi, [(32, 16)])
    return rendered, runner.predict_maps(rendered, scene["entry"], stand_in_network, 17, 1)


def test_reference_mesh_render_recovers_the_known_writing(runner, scene, reference_render):
    rendered, maps = reference_render
    crop = scene["manifest"]["reference"]["crop"]
    window = (slice(*crop["rows"]), slice(*crop["cols"]))
    ink, supervised = scene["ref"]["ink"][window], scene["ref"]["supervised"][window]
    assert rendered["stack"].shape[0] == 17 and rendered["starts"] == [0]
    assert maps["forward"].shape == ink.shape == (100, 180) and rendered["valid"].all()
    scores = stage1.score_crop(
        reference_probability=maps["forward"], candidate_probability=None, covered=None, ink=ink, supervised=supervised, threshold=0.5
    )
    assert scores["reference"]["auc"] > 0.97
    # reading the same layers backwards loses it: the stand-in network is depth-ordered
    from vesuvius_lab import metrics

    assert metrics.roc_auc(maps["reverse"][supervised], ink[supervised]) < 0.5


def test_a_fitted_ridge_mesh_is_registered_oriented_depth_aligned_and_scored(runner, scene, reference_render):
    result = run_candidate(runner, scene, "piece-0001", fitted_mesh())
    piece, rendered = result["pieces"][0], result["rendered"]
    # registration: the ridge mesh sits two voxels further from the axis than the reference
    assert result["keep"] == [0] and piece["contributes"] is True
    assert abs(piece["winding"]["median_offset_vox"] + 2.0) < 0.3 and piece["winding"]["share_within_tolerance"] == 1.0
    assert (result["mapping"].owner == 0).all() and (result["mapping"].sources == 1).all()
    # orientation: this grid's row x col normal already faces the axis
    assert rendered["orientation"]["applied_sign"] == 1 and rendered["orientation"]["share_inward"] == 1.0
    # The full-piece survey sees a sheet with its written face at radius 198. The
    # continuous-cylinder centre is the distance to that face plus the sealed offset.
    align = rendered["depth_alignment"]
    assert align["fall_offset_vox"] == 3.0 and 3.4 < align["face_position_vox"] < 4.0
    assert align["window_center_vox"] == pytest.approx(align["face_position_vox"] - 0.88)
    ideal = (
        FIT_RADIUS
        - 198.0
        + scene["manifest"]["sampling"]["candidate"]["depth_alignment"][
            "window_center_minus_face_vox"
        ]
    )
    assert abs(align["window_center_vox"] - ideal) < 0.25
    assert rendered["offsets"] == pytest.approx([align["window_center_vox"] - 8 + k for k in range(17)])
    scores = stage1.score_crop(
        reference_probability=reference_render[1]["forward"], candidate_probability=result["canvas"]["forward"],
        covered=result["covered"], ink=result["ink"], supervised=result["supervised"], threshold=0.5,
    )
    cand = scores["candidate"]
    assert cand["supervised_coverage"] > 0.99 and cand["auc_on_covered"] > 0.95
    assert cand["auc_drop_vs_reference_on_same_pixels"] < 0.03
    # the fitted render agrees with the reference render pixel for pixel on the canvas
    both = result["covered"]
    assert np.corrcoef(result["canvas"]["forward"][both], reference_render[1]["forward"][both])[0, 1] > 0.9


def test_a_mirrored_piece_gets_its_normal_turned_by_the_scan_axis_alone(runner, scene, reference_render):
    result = run_candidate(runner, scene, "piece-0002", fitted_mesh(mirrored=True))
    rendered = result["rendered"]
    # the grid's own normal points away from the axis; the rule turns it without consulting the reference
    assert rendered["orientation"]["sign"] == -1 and rendered["orientation"]["applied_sign"] == -1
    assert result["pieces"][0]["winding"]["normal_agreement_sign"] == -1  # reported, not used
    assert rendered["depth_alignment"]["fall_offset_vox"] == 3.0
    straight = run_candidate(runner, scene, "piece-0008", fitted_mesh())["rendered"]["depth_alignment"]
    # the same surface laid out mirrored gets the same window to a fraction of a voxel (the profile
    # is taken on every eighth pixel, so the two layouts sample different columns of the writing)
    assert abs(rendered["depth_alignment"]["window_center_vox"] - straight["window_center_vox"]) < 0.2
    scores = stage1.score_crop(
        reference_probability=reference_render[1]["forward"], candidate_probability=result["canvas"]["forward"],
        covered=result["covered"], ink=result["ink"], supervised=result["supervised"], threshold=0.5,
    )
    assert scores["candidate"]["auc_on_covered"] > 0.95 and scores["candidate"]["supervised_coverage"] > 0.99
    turn = runner.reg.display_orientation(result["pieces"][0]["match"], REF_STRIDE, FIT_STRIDE)
    assert turn == runner.reg.Dihedral(transpose=False, flip_rows=False, flip_cols=True)


def test_a_piece_on_the_next_winding_registers_nothing(runner, scene):
    result = run_candidate(runner, scene, "piece-0003", fitted_mesh(radius=170.0))
    assert result["keep"] == [] and (result["mapping"].owner == -1).all()
    piece = result["pieces"][0]
    assert piece["contributes"] is False and abs(piece["winding"]["median_offset_vox"] - 30.0) < 1.0
    # it is a consistent sheet, just not this one: consistency is high, coverage is zero
    assert piece["winding"]["share_within_tolerance"] > 0.95


def test_pieces_far_from_the_reference_keep_no_registration_arrays(runner, scene):
    # Most exported pieces are fragments of other windings; thousands of them must stay cheap.
    far = fitted_mesh(radius=120.0)
    pieces = runner.load_pieces(
        {"exported": [exported_piece(scene, "piece-0006", far), exported_piece(scene, "piece-0007", fitted_mesh())]},
        scene["ref"], scene["manifest"], scene["run_dir"],
    )
    assert pieces[0]["match"] is None and pieces[0]["winding"]["nodes"] == 0 and pieces[1]["match"] is not None
    mapping, keep = runner.register_crop(pieces, scene["ref"], scene["manifest"])
    assert keep == [1] and (mapping.owner == 0).all()  # slot 0 of the mapping is the kept piece
    assert pieces[0]["contributes"] is False and pieces[0]["registered_px_before_selection"] == 0
    assert pieces[1]["contributes"] is True and pieces[1]["registered_px_before_selection"] == mapping.owner.size


def test_meshes_are_reloaded_from_disk_and_a_changed_file_is_refused(runner, scene):
    export = {"exported": [exported_piece(scene, "piece-0004", fitted_mesh())]}
    victim = Path(export["exported"][0]["sampling_folder"]) / "z.tif"
    moved = tifxyz.read_float_tiff(victim)
    moved[3, 3] += 1.0
    tifxyz.write_float_tiff(victim, moved)
    with pytest.raises(tifxyz.TifxyzError, match="z.tif"):
        runner.load_pieces(export, scene["ref"], scene["manifest"], scene["run_dir"])


def test_a_mesh_bound_to_another_scan_is_refused(runner, scene):
    entry = exported_piece(scene, "piece-0005", fitted_mesh())
    folder = Path(entry["sampling_folder"])
    meta = json.loads((folder / "meta.json").read_text())
    meta["scan"] = "20250820105138"
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    entry["sampling_sha256"] = tifxyz.folder_sha256(folder)
    with pytest.raises(SystemExit, match="bound to"):
        runner.load_pieces({"exported": [entry]}, scene["ref"], scene["manifest"], scene["run_dir"])


def test_air_gap_control_is_verified_clear_and_reads_as_no_ink(runner, scene):
    manifest, ref = scene["manifest"], scene["ref"]
    mesh = fitted_mesh()
    patch = tifxyz.pixel_surface(mesh, (0, 96), (0, 160), normal_convention="row_cross_col", pixel_convention="node")
    control = runner.build_air_gap(ref["ct"], patch.points, patch.normals, patch.valid, manifest)
    info = control["info"]
    # one sheet only, so there is air on both sides; the window sits 12+ voxels off the mesh
    assert info["abs_offset_vox_percentiles_5_50_95"][0] >= 12 and info["cleared_fraction"] > 0.98
    assert info["verified_layers"] == 19 and info["max_sampled_value_in_cleared"] <= 72
    assert control["stack"].shape == (17, 96, 160) and control["starts"] == [0]
    assert control["scored"].sum() < control["cleared"].sum()  # a border is dropped from the metrics
    maps = runner.predict_maps(control, scene["entry"], stand_in_network, 17, 1)
    on_sheet = runner.render_candidate({"sampling": type("V", (), {"mesh": mesh})()}, ref, manifest, (0, 96), (0, 160))
    sheet_maps = runner.predict_maps(on_sheet, scene["entry"], stand_in_network, 17, 1)
    scored = control["scored"]
    assert (maps["forward"][scored] >= 0.5).mean() < 0.02 < (sheet_maps["forward"][scored] >= 0.5).mean()


def test_depth_averaging_is_the_mean_over_the_shifted_windows(runner):
    stack = np.zeros((21, 32, 32), dtype=np.uint8)
    for layer in range(21):
        stack[layer] = 10 * layer + 1
    seen = []

    def first_layer(batch):
        seen.append(batch.shape)
        return np.full((batch.shape[0], 32, 32), 0.25, dtype=np.float32)

    rendered = {"stack": stack, "starts": [0, 2, 4]}
    maps = runner.predict_maps(rendered, {"patch_size": 32, "stride": 16, "batch_size": 4}, first_layer, 17, 1)
    assert (
        maps["coverage"].all()
        and set(maps) == {"forward", "reverse", "coverage"}
        and np.allclose(maps["forward"], 0.25)
    )
    assert len(seen) == 6 and all(shape == (1, 1, 17, 32, 32) for shape in seen)  # 3 windows x 2 directions


def test_candidate_pixels_retain_colliding_labels_and_match_display_orientation(runner):
    y = np.array([0.0, 0.2, 0.4, 63.9, 64.0, -1.0, 30.6])
    x = np.array([0.0, 0.1, 0.4, 63.9, 5.0, 5.0, 40.1])
    ink = np.array([True, True, False, False, True, True, False])
    original_ink = np.zeros((64, 64), dtype=int)
    original_blank = np.zeros_like(original_ink)
    original_ink[0, 0] = 2
    original_blank[[0, 63, 31], [0, 63, 40]] = 1
    for transpose in (True, False):
        for flip_rows in (True, False):
            for flip_cols in (True, False):
                turn = runner.reg.Dihedral(transpose, flip_rows, flip_cols)
                encoded = runner.panel_label_pixels(ink, ~ink, y, x, 64, turn)
                ink_map, blank_map = runner.blind_review.decode_label_pixels(encoded)
                np.testing.assert_array_equal(ink_map, turn.apply(original_ink))
                np.testing.assert_array_equal(blank_map, turn.apply(original_blank))
                # presumptive negatives are counted at their nearest pixel and turned the same way
                with_negative = runner.panel_label_pixels(ink, ~ink, y, x, 64, turn, negative=(y[~ink], x[~ink]))
                *same, negative_map = runner.blind_review.decode_label_pixels(with_negative)
                np.testing.assert_array_equal(same[0], ink_map)
                np.testing.assert_array_equal(negative_map, turn.apply(original_blank))


def test_panels_get_one_fixed_display_and_a_sealed_key_entry(runner):
    panels, key = [], []
    maps = {m: {"forward": np.full((8, 8), p, dtype=np.float32)} for m, p in (("argus_v3", 1.0), ("reader_v3", 0.0))}
    shown = np.ones((8, 8), dtype=bool)
    shown[0] = False
    runner.add_panels(
        panels, key, maps, shown, panel_type="air_gap", display={"low": 0.0, "high": 1.0, "background_gray": 64},
        models=["argus_v3", "reader_v3"], surface="fitted piece-0001",
    )
    assert len(panels) == 2 and [entry["model"] for entry in key] == ["argus_v3", "reader_v3"]
    assert panels[0][0] == key[0]["panel_id"] != key[1]["panel_id"]
    assert (panels[0][1][1:] == 255).all() and (panels[1][1][1:] == 0).all()
    assert (panels[0][1][0] == 64).all() and (panels[1][1][0] == 64).all()  # masked pixels look the same everywhere
    assert key[0]["panel_type"] == "air_gap" and key[0]["shown_fraction"] == 0.875


# ---------------------------------------------------------------- the reference-only probe script


@pytest.fixture(scope="module")
def probe(runner):
    # scripts/stage1_reference_probe.py imports the runner by name, as its sibling script.
    names = ("colab_blackwell_baseline", "colab_stage1_herculex")
    previous = {name: sys.modules.get(name) for name in names}
    sys.modules.update({"colab_blackwell_baseline": runner.baseline, "colab_stage1_herculex": runner})
    try:
        yield _load("stage1_reference_probe")
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_reference_probe_reuses_the_runner_and_parses_its_windows(probe, runner):
    assert probe.runner is runner and "torch" not in sys.modules
    assert probe.parse_windows("1600,2100;900,1400") == [(1600, 2100), (900, 1400)]
    assert probe.parse_windows(probe.DEFAULT_WINDOWS)[0] == (1600, 2100)
    for bad in ("", "12", "1,2,3", "a,b", "1,2;"):
        with pytest.raises(ValueError):
            probe.parse_windows(bad)


def test_reference_probe_recovers_the_published_window_from_a_moved_mirrored_reference(probe, scene):
    manifest, ref = scene["manifest"], scene["ref"]
    mesh = ref["mesh"].mesh
    # A published stack for the synthetic reference: layer k is the CT (k - 13.5) voxels along the
    # normal at pixel centres, which is what the real one was measured to be.
    patch = tifxyz.pixel_surface(mesh, (0, 140), (0, 220), normal_convention="row_cross_col", pixel_convention="center")
    layers = cs.sample_layers(ref["ct"], patch.points, patch.normals, patch.valid, [k - 13.5 for k in range(28)])
    inputs = {"mesh": mesh, "ct": ref["ct"], "stack": array_volume(layers, chunks=(28, 64, 64))}
    cases = probe.displaced_probe(inputs, manifest, 40, 60, 64)
    assert [(case["moved_vox"], case["mirrored"]) for case in cases] == [(0.0, False), (0.0, True), (-2.0, False), (-2.0, True)]
    for case in cases:
        # the mirrored layout's own normal points away from the axis and is turned by the scan axis alone
        assert case["normal_sign_applied"] == (-1 if case["mirrored"] else 1)
        # moved two voxels out, the window is found two voxels further in: back at the published one
        assert case["published_window_center_vox"] == 0.5 - case["moved_vox"]
        assert abs(case["window_center_vox"] - case["published_window_center_vox"]) < 0.6
        assert case["r_vs_published_window"] > 0.9 > case["r_reversed"]
    air = probe.air_gap_probe(inputs, manifest, 40, 60, 64)
    assert air["cleared_fraction"] > 0.95 and 0.0 < air["scored_fraction_after_erosion"] <= air["cleared_fraction"]


# ---------------------------------------------------------------- main(), executed on stand-ins
#
# The real run needs a GPU, HerculeX and S3. Here the same main() runs from its first line to its
# last with a stand-in for each of those and nothing else changed: a synthetic scan, a stand-in
# HerculeX session that "fits" a ridge mesh, and the stand-in network. What it proves is that the
# glue holds together: gate order, every key the steps hand each other, every file written, and
# that the bundle and key it emits are the ones the verdict validator and scorer accept.

WIDE_CANVAS = (160, 620)
WRITTEN_UNTIL = 2.0  # the sheet is written up to this angle and is blank papyrus beyond it
GPU = "Stand-in GPU"
RUN_ID = "stage1-standin"


def stand_in_torch() -> ModuleType:
    """Only what main() itself asks of torch; the models are stood in separately."""
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(
        is_available=lambda: True, get_device_name=lambda index: GPU, manual_seed_all=lambda seed: None, empty_cache=lambda: None,
    )
    torch.device = lambda name: name
    torch.manual_seed = lambda seed: None
    torch.backends = SimpleNamespace(
        cudnn=SimpleNamespace(deterministic=False, benchmark=True, allow_tf32=True),
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
    )
    torch.version = SimpleNamespace(cuda="none")
    return torch


@pytest.fixture(scope="module")
def wide(manifest, tmp_path_factory):
    """A reference long enough to keep the crop, the known-text windows and the blank windows apart."""
    folder = tmp_path_factory.mktemp("wide") / "reference_mesh"
    reference = cylinder_mesh(REF_RADIUS, REF_STRIDE, 8, 31, z0=REF_Z0, theta0=REF_THETA0)
    tifxyz.write_tifxyz(folder, reference)
    ct = synthetic_scan(written_until=WRITTEN_UNTIL)
    rows, cols = np.meshgrid(np.arange(WIDE_CANVAS[0]), np.arange(WIDE_CANVAS[1]), indexing="ij")
    theta = REF_THETA0 + (cols + 0.5) / REF_RADIUS
    ink = ink_pattern(REF_Z0 + rows + 0.5, theta) & (theta < WRITTEN_UNTIL)
    limits = stage1.render_limits(reference, WIDE_CANVAS, "center")
    patch = tifxyz.pixel_surface(reference, (0, limits[0]), (0, limits[1]), normal_convention="row_cross_col", pixel_convention="center")
    published = np.zeros((28, *WIDE_CANVAS), dtype=np.uint8)
    published[:, : limits[0], : limits[1]] = cs.sample_layers(ct, patch.points, patch.normals, patch.valid, [k - 13.5 for k in range(28)])

    small = copy.deepcopy(manifest)
    small["reference"]["labels"]["shape"] = list(WIDE_CANVAS)
    small["reference"]["surface_stack"]["shape_zyx"] = [28, *WIDE_CANVAS]
    small["reference"]["crop"].update({"rows": [20, 120], "cols": [20, 200]})
    # Only what depends on the size of the scene is scaled down; every other sealed value is used as it is.
    small["registration"]["min_matched_px_per_piece"] = 500
    small["sampling"]["render_tile_px"] = 64
    small["controls"]["panel_px"] = small["blind_review"]["panel_px"] = 48
    small["controls"]["window_selection"].update({"lattice_px": 16, "min_separation_px": 32})
    # The donor guard counts label cells: two 3 x 3 cells of ink and one of blank on a 48-px panel.
    small["controls"]["window_selection"]["masked_known_text_donor"].update(
        {"min_shown_supervised_ink_px": 18, "min_shown_supervised_blank_px": 9}
    )
    small["blind_review"]["min_supervised_px_per_candidate_panel"] = 500
    parity = small["acceptance"]["reference_parity"]
    parity.update({"patches": 4, "patch_vertices": 3, "face_lattice_px": 16})
    # A checkerboard on a smooth sheet has none of the fine texture of real CT: the half-pixel-shifted
    # vertex check correlates less (0.85) and the reversed stack a little more (0.51) than on w040.
    parity["handoff_vertex_check"]["min_matching_r"] = 0.8
    parity["exact_convention_check"]["max_reversed_r"] = 0.6
    small["acceptance"]["false_positive"]["air_gap_min_cleared_px"] = 2000
    # Supervision is patchy, as on the real segment: none on the first stretch of blank papyrus, so the
    # blank windows with the most supervised pixels lie clear of the writing.
    supervised = np.ones(WIDE_CANVAS, dtype=bool)
    supervised[:, 380:440] = False
    ref = {
        "mesh": tifxyz.load_verified(folder, tifxyz.folder_sha256(folder)), "ink": ink,
        "supervised": supervised, "ct": ct,
        "stack": array_volume(published, chunks=(28, 64, 64), max_cached_chunks=4096), "verified": {"stand_in": True},
    }
    return {"manifest": small, "ref": ref}


def stand_in_session(pieces, events, bridged=None):
    class Session:
        """What HerculexSession offers main(): a fresh root, a preflight, one fit, one export."""

        def __init__(self, args, manifest, freeze, run_dir):
            self.data = Path(args.herculex_data)
            self.marker = {"resumed": False}
            self.unit = self.data / "level" / SAMPLE / VOLUME / "pieces" / manifest["herculex"]["work_unit"]["name"]

        def preflight(self):
            events.append("herculex preflight")
            return {"nvrtc": {"kernel_compiled": True}, "free_gib": 100.0}

        def fit(self):
            events.append("herculex fit")
            return {
                "detect": {"ok": True, "traceback": "never copied into the receipt"},
                "pieces": {"ok": True, "unit_folder": str(self.unit)},
                "inventory": {"ok": True, "pieces": len(pieces)},
            }

        def export(self, box, out_dir):
            events.append("herculex export")
            exported = [
                write_exported(self.unit, Path(out_dir), name, mesh, bridged=(bridged or {}).get(name))
                for name, mesh in pieces.items()
            ]
            return {"exported": exported, "pieces_considered": len(exported), "pieces_exported": len(exported),
                    "box_low_xyz": box[0], "box_high_xyz": box[1]}

        def receipt(self):
            return {"data_root": str(self.data)}

    return Session


def synthetic_freeze(manifest):
    original = benchmark.load_json_strict(STAGE_DIR / "FREEZE.json")
    body = {k: v for k, v in original.items() if k != "freeze_digest"}
    body.update(
        files={"manifest.json": benchmark.canonical_sha256(manifest)},
        sealed=stage1._seal_summary(manifest),
    )
    return {**body, "freeze_digest": benchmark.canonical_sha256(body)}


def stand_in_run(
    runner, monkeypatch, tmp_path, wide, *, pieces, small=None, gpu=GPU, extra=(), bridged=None, events=None,
    network=None, narrow_gap=False,
):
    """Run main() with a stand-in for the GPU, HerculeX, S3 and the checkpoints. Returns the event order."""
    small = wide["manifest"] if small is None else small
    freeze = synthetic_freeze(small)
    models = small["inference"]["models"]
    events = [] if events is None else events
    network = stand_in_network if network is None else network
    real_air_gap = runner.build_air_gap

    def fetch_checkpoint(name, spec, root):
        events.append(f"checkpoint {name}")
        return {"sha256": spec["sha256"], "sha256_verified_against_freeze": True}

    def narrowed_air_gap(ct, points, normals, valid, manifest):
        # as if the gap closed along one edge of every panel: a quarter of each control is not clear
        control = real_air_gap(ct, points, normals, valid, manifest)
        strip = control["cleared"].shape[1] // 4
        control["cleared"][:, :strip] = False
        control["scored"][:, :strip] = False
        control["info"]["cleared_fraction"] = float(control["cleared"].mean())
        return control

    def reference_inputs(manifest, run_dir, args):
        events.append("reference inputs")
        return dict(wide["ref"])

    def save_tiff(path, probability):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(runner.fi.to_uint8(probability)).save(path, format="TIFF")

    # the real checkout, reported as a clean committed seal at a known HEAD (the tree is dirty while this is written)
    committed = {**benchmark.git_freeze_state(STAGE_DIR), "state": "committed", "head": "c" * 40}
    monkeypatch.setattr(runner.stage1, "load_sealed", lambda stage_dir: (small, freeze))
    monkeypatch.setattr(runner.benchmark, "git_freeze_state", lambda stage_dir: committed)
    monkeypatch.setattr(runner.baseline, "check_workstation_guard", lambda: None)
    monkeypatch.setattr(runner.storage, "load_storage_config", lambda: None)
    monkeypatch.setattr(runner.storage, "check_disk_guards", lambda config: {"ok": True})
    monkeypatch.setattr(runner.baseline, "verify_parity_receipt",
                        lambda path, **pins: {"gpu": gpu, "verified_effective_amp": dict.fromkeys(models, "fp16")})
    monkeypatch.setattr(runner.baseline, "check_target_free_space_before_mkdir", lambda targets, floor: {str(t): 999.0 for t in targets})
    monkeypatch.setitem(sys.modules, "torch", stand_in_torch())
    monkeypatch.setattr(runner, "HerculexSession", stand_in_session(pieces, events, bridged))
    monkeypatch.setattr(runner, "open_reference", reference_inputs)
    monkeypatch.setattr(runner.baseline, "fetch_checkpoint", fetch_checkpoint)
    if narrow_gap:
        monkeypatch.setattr(runner, "build_air_gap", narrowed_air_gap)
    monkeypatch.setattr(runner.baseline, "load_model", lambda name, record, registry, args, device: {
        "name": name, "input_depth": 17, "patch_size": 32, "stride": 16, "info": {"effective_amp": "fp16"}})
    monkeypatch.setattr(runner.baseline, "make_predict", lambda entry, device, tta: network)
    monkeypatch.setattr(runner.baseline, "save_tiff", save_tiff)
    argv = [
        "--stage-dir", str(STAGE_DIR), "--expected-freeze-digest", freeze["freeze_digest"], "--expected-commit", "c" * 40,
        "--parity-receipt", str(tmp_path / "parity_receipt.json"), "--herculex-root", str(tmp_path / "HerculeX"),
        "--herculex-data", str(tmp_path / "herculex_data"), "--out-dir", str(tmp_path / "out"),
        "--checkpoint-dir", str(tmp_path / "checkpoints"), "--custody-dir", str(tmp_path / "custody"),
        "--run-id", RUN_ID, "--workers", "1", *extra,
    ]
    return runner.main(argv), events


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_main_runs_from_seal_to_receipt_on_stand_ins(runner, monkeypatch, tmp_path, wide, capsys):
    pieces = {"piece-0001": fitted_mesh(), "piece-0002": fitted_mesh(radius=170.0)}  # the sheet, and another winding
    bridged = np.zeros(pieces["piece-0001"].grid_shape, dtype=bool)
    bridged[4:7, 5:9] = True  # twelve nodes the sampling mesh bridged: 4 x 5 cells of 16 px are not fully locked
    code, events = stand_in_run(
        runner, monkeypatch, tmp_path, wide, pieces=pieces, extra=["--zip"], bridged={"piece-0001": bridged}, narrow_gap=True,
    )
    assert code == 0
    printed = capsys.readouterr().out
    out, small = tmp_path / "out", wide["manifest"]
    run_dir = out / RUN_ID
    receipt, measured, acceptance = (read_json(run_dir / name) for name in ("run_receipt.json", "metrics.json", "acceptance.json"))
    models = small["inference"]["models"]
    # The GPU kernel preflight comes before any reference or CT read; the reference pre-check, the
    # checkpoints and the reference render come before the fit, which is the expensive step.
    assert events == [
        "herculex preflight", "reference inputs", *[f"checkpoint {model}" for model in models], "herculex fit", "herculex export",
    ]
    assert (run_dir / "reference" / "render_gate.json").is_file()

    # registration: the ridge mesh carries the crop, the other winding carries nothing
    assert measured["registration"]["pieces_exported"] == 2 and measured["registration"]["pieces_contributing"] == ["piece-0001"]
    by_name = {piece["name"]: piece for piece in measured["pieces"]}
    assert by_name["piece-0001"]["contributes"] is True and by_name["piece-0002"]["contributes"] is False
    assert abs(by_name["piece-0001"]["winding"]["median_offset_vox"] + 2.0) < 0.3
    assert by_name["piece-0001"]["orientation"]["applied_sign"] == 1 and by_name["piece-0001"]["depth_alignment"]["window_center_vox"] > 2.0
    assert set(measured["geometry_audit"]["pieces"]) == set(pieces)

    # scores for every model, coverage counted over the whole crop, reversed depth as the negative control
    for model in models:
        scores = measured["scores"][model]
        assert scores["supervised_px"] == 100 * 180 and scores["candidate"]["supervised_coverage"] > 0.99
        assert scores["candidate"]["auc_on_covered"] > 0.9 and scores["candidate_reverse_auc_on_covered"] < 0.6
        assert scores["reference"]["auc"] > 0.9 and scores["reference_reverse_auc"] < 0.6
        # the same scores over locked cells only: the bridged block (about 20 cells of 256 px) drops out
        locked_only = scores["candidate_on_locked_cells"]
        lost = scores["candidate"]["covered_supervised_px"] - locked_only["covered_supervised_px"]
        assert 4500 < lost < 6500 and locked_only["auc_on_covered"] > 0.9
        rendered = measured["registration"]
        assert rendered["crop_px_rendered"] - rendered["crop_px_rendered_on_locked_cells"] == lost
    air = measured["air_gap"]
    assert air["from_reference_mesh"] is False and len(air["controls"]) >= 4
    assert receipt["air_gap_controls_from_reference_mesh"] is False
    # Fitted panels reach past the crop into the render margin, and panels of neighbouring blocks can
    # show the same strip: a pixel counts once, where the registration assigns it, so the pooled area
    # can never exceed the crop itself.
    assert all(control["scored_px"] <= control["scored_px_before_ownership"] for control in air["controls"])
    assert any(control["scored_px"] < control["scored_px_before_ownership"] for control in air["controls"])
    assert all(2000 <= air["pooled"][model]["cleared_px"] <= 100 * 180 for model in models)
    # the CT image saved beside a reference prediction is cut to the same window
    with Image.open(run_dir / "ct" / "reference_crop_window_centre.tif") as centre, \
            Image.open(run_dir / "pred" / "reference_crop_argus_v3_forward.tif") as prediction:
        assert centre.size == prediction.size == (180, 100)
    origin = measured["outputs_sha256"]["reference_crop"]["ct_stack_canvas_origin"]
    assert len(origin) == 2 and origin[0] <= 20 and origin[1] <= 20  # where the model's context stack starts

    # the sealed tolerances, as they are, pass on a fit that is right
    failed = [(c["criterion"], c["value"]) for c in acceptance["criteria"] if c["gating"] and c["passed"] is not True]
    assert acceptance["all_gating_criteria_passed"] is True, failed
    assert receipt["acceptance"]["all_gating_criteria_passed"] is True and receipt["seal_verified_before_any_candidate_output"] is True

    # receipt: what ran, bound to what
    assert receipt["freeze_digest"] == receipt["expected_freeze_digest"] and receipt["repo_head"] == "c" * 40
    assert (
        len(receipt["code_sha256"]) == 18
        and receipt["hardware_parity"]["gpu"] == GPU == receipt["environment"]["gpu"]
    )
    assert "traceback" not in receipt["herculex"]["fit"]["detect"] and "exported" not in receipt["herculex"]["export"]
    assert [entry["piece"] for entry in receipt["herculex"]["exported_pieces"]] == list(pieces)
    assert receipt["metrics_sha256"] == runner.storage.sha256_file(run_dir / "metrics.json")
    assert receipt["ct_read_inventory"]["file_sha256"] == runner.storage.sha256_file(run_dir / "ct_read_inventory.json")
    assert set(receipt["checkpoints"]) == set(models) and receipt["environment"]["cudnn_deterministic"] is True
    for name in ("reference/precheck.json", "geometry/audit.json", "geometry/crop_owner.npy", "blinded_key.json",
                 "meshes/sampling/piece-0001/x.tif", "meshes/fitted/piece-0001/quality.npy", "pred/reference_crop_argus_v3_forward.tif"):
        assert (run_dir / name).is_file(), name

    # blinded bundle: beside the run directory, opaque, and consumable by the validator and the scorer
    paths = runner.bundle_paths(out, RUN_ID)
    bundle = runner.blind_review.read_bundle(paths["bundle"])  # exact file set: panels, manifest, README
    counts = receipt["blinded_bundle"]["panels_by_type"]
    assert counts["known_text_positive"] == 3 * len(models) == counts["blank_papyrus"]  # two whole and one masked window each
    assert counts["candidate"] >= len(models) and counts["air_gap"] >= len(models)
    assert len(bundle["panel_ids"]) == sum(counts.values()) and receipt["blinded_bundle"]["bundle_sha256"] == bundle["sha256"]
    listing = json.dumps(bundle["manifest"])
    assert RUN_ID not in listing and SAMPLE not in listing and "piece-" not in listing
    key = read_json(run_dir / "blinded_key.json")
    assert key["localization_scorer"] == runner.blind_review.ALIGNMENT_SCORER == small["blind_review"]["localization_scorer"]
    kinds = {entry["panel_id"]: entry["panel_type"] for entry in key["panels"]}
    # Mask shape must not name a panel's kind. Fitted panels are whole tiles inside the rendered region;
    # of each reference kind, two windows per model are whole and one carries an air-gap panel's mask.
    by_kind = {kind: [entry for entry in key["panels"] if entry["panel_type"] == kind] for kind in runner.blind_review.PANEL_TYPES}
    assert all(entry["shown_fraction"] == 1.0 and 0.0 < entry["owned_fraction_of_shown"] <= 1.0 for entry in by_kind["candidate"])
    assert any(entry["owned_fraction_of_shown"] < 1.0 for entry in by_kind["candidate"])  # a panel that reaches into the margin
    air_numbers = {entry["air_gap_number"] for entry in by_kind["air_gap"]}
    assert all(0.7 < entry["shown_fraction"] <= 0.75 for entry in by_kind["air_gap"])
    for kind in ("known_text_positive", "blank_papyrus"):
        whole = [entry for entry in by_kind[kind] if entry["masked_like_air_gap"] is None]
        masked = [entry for entry in by_kind[kind] if entry["masked_like_air_gap"] is not None]
        assert len(whole) == 2 * len(models) and len(masked) == len(models)
        assert all(entry["shown_fraction"] == 1.0 for entry in whole)
        for entry in masked:
            assert 0.7 < entry["shown_fraction"] <= 0.75 and entry["masked_like_air_gap"] in air_numbers
            ink_map, blank_map, negative_map = runner.blind_review.decode_label_pixels(entry["label_pixels"])
            labelled = ink_map | blank_map | negative_map  # nothing is labelled under the donor's mask
            edge = labelled.shape[1] // 4
            assert not labelled[:, :edge].any() and labelled[:, edge:].any()
            if kind == "known_text_positive":  # the donor kept the window's labels evaluable
                guard = small["controls"]["window_selection"]["masked_known_text_donor"]
                kept = entry["masked_donor_guard"]
                assert kept["kept_supervised_ink_px"] >= guard["min_shown_supervised_ink_px"]
                assert kept["kept_supervised_blank_px"] >= guard["min_shown_supervised_blank_px"]
                assert ink_map.sum() == kept["kept_supervised_ink_px"]
            else:
                assert entry["masked_donor_guard"] is None
    # the known-text and blank windows share no air-gap mask when there are enough to go round
    donors = {kind: {entry["masked_like_air_gap"] for entry in by_kind[kind]} - {None} for kind in ("known_text_positive", "blank_papyrus")}
    assert len(donors["known_text_positive"]) == len(donors["blank_papyrus"]) == 1 and donors["known_text_positive"] != donors["blank_papyrus"]
    text = {"known_text_positive", "candidate"}
    verdict = {
        "stage_binding_sha256": bundle["manifest"]["stage_binding_sha256"],
        "independent": True,
        "bundle_sha256": bundle["sha256"],
        "reviewer": "oracle",
        "panels": [
            {
                "panel_id": panel_id,
                "score": 3 if kinds[panel_id] in text else 0,
                "stroke_regions_norm_xyxy": [[0.0, 0.0, 1.0, 1.0]]
                if kinds[panel_id] in text
                else [],
                "notes": "",
            }
            for panel_id in bundle["panel_ids"]
        ],
    }
    (tmp_path / "verdict.json").write_text(json.dumps(verdict), encoding="utf-8")
    custody = runner.custody_paths(tmp_path / "custody", RUN_ID)
    votes = []
    review = runner.blind_review
    review.declare_roster(paths["bundle"], ["oracle-a", "oracle-b"], custody=custody["folder"])
    for reader in ("oracle-a", "oracle-b"):
        path = tmp_path / f"{reader}.json"
        path.write_text(json.dumps({**verdict, "reviewer": reader}))
        review.commit_verdict(paths["bundle"], path, custody=custody["folder"])
        votes.append(path)
    sealed = review.seal_votes(paths["bundle"], custody=custody["folder"])
    scored = review.unseal_and_score(
        paths["bundle"], votes, small, synthetic_freeze(small), run_dir / "run_receipt.json",
        custody=custody["folder"], anchor="stand-in anchor",
    )
    assert scored["advance"] is False and scored["passing_readers"] == 0
    assert scored["pre_unseal_statement_sha256"] == sealed["pre_unseal_statement_sha256"]
    for score in scored["readers"].values():
        primary = score["by_model"][small["inference"]["primary_model"]]
        assert primary["by_type"]["candidate"]["median_ink_recall_of_text_panels"] == 1.0
        assert all(not row["localized"] for row in primary["panels"] if row["panel_type"] in text)
        # every labelled panel carries the presumptive-negative map, and frame boxes are never specific
        for row in primary["panels"]:
            if row["panel_type"] in text:
                loc = row["localization"]
                assert loc["presumptive_negative_px"] > 0 and loc["displacement_p"] == loc["robust_displacement_p"] == 1.0
                assert loc["alignment_radius"] == runner.blind_review.alignment_radius((small["blind_review"]["panel_px"],) * 2)
    assert scored["schema"] == "stage1-advance-v6" and scored["localization_scorer"] == key["localization_scorer"]

    # Custody: one folder outside the outputs with the only signer, the key and commitment copies and
    # the signed issuance statement; the ZIP carries everything but the signer.
    statement = read_json(custody["statement"])
    runner.stage1.verify_signature(statement, bundle["manifest"]["decision_public_key"])
    assert statement["run_id"] == RUN_ID and statement["bundle_sha256"] == bundle["sha256"]
    assert receipt["blinded_bundle"]["custody_statement_sha256"] == runner.storage.sha256_file(custody["statement"])
    for name in ("commitment", "key"):
        assert custody[name].read_bytes() == paths[name].read_bytes()
    signer_bytes = custody["signer"].read_bytes()
    copies = [p for p in tmp_path.rglob("*") if p.is_file() and p.stat().st_size == 32 and p.read_bytes() == signer_bytes]
    assert copies == [custody["signer"]]  # never duplicated on issuance, in the archives or in the custody ZIP
    with zipfile.ZipFile(custody["zip"]) as archive:
        assert sorted(Path(name).name for name in archive.namelist()) == sorted(
            [custody[name].name for name in ("statement", "commitment", "key")]
        )
    for part in out.glob("*.part*.zip"):
        with zipfile.ZipFile(part) as archive:
            assert all(archive.read(n) != signer_bytes for n in archive.namelist())
    block = printed[printed.index("STAGE 1 CUSTODY"):]
    for path in (paths["bundle"], paths["commitment"], paths["key"], custody["folder"], custody["signer"], custody["zip"],
                 out / f"{RUN_ID}.part01.zip"):
        assert str(path) in block
    assert receipt["blinded_bundle"]["custody_statement_sha256"] in block
    assert "contain the sealed key blinded_key.json" in block
    assert not any("_CUSTODY" in name or name.endswith(".key") for name in os.listdir(out))  # never inside the outputs

    # archives in parts, and the run id never issues a second bundle
    assert (out / f"{RUN_ID}.part01.zip").is_file() and (out / f"{RUN_ID}_fitted_unit.part01.zip").is_file()
    with pytest.raises(SystemExit, match="already issued a blinded bundle"):
        stand_in_run(runner, monkeypatch, tmp_path, wide, pieces=pieces, extra=["--resume"])
    assert "torch" in sys.modules  # the stand-in, removed again when this test ends


def test_main_falls_back_to_reference_air_controls_when_no_piece_registers(runner, monkeypatch, tmp_path, wide):
    code, events = stand_in_run(runner, monkeypatch, tmp_path, wide, pieces={"piece-0009": fitted_mesh(radius=170.0)})
    assert code == 0 and events[-1] == "herculex export"
    run_dir = tmp_path / "out" / RUN_ID
    measured, acceptance = read_json(run_dir / "metrics.json"), read_json(run_dir / "acceptance.json")
    assert measured["registration"]["pieces_contributing"] == [] and measured["registration"]["crop_px_registered"] == 0
    assert measured["air_gap"]["from_reference_mesh"] is True
    for model in wide["manifest"]["inference"]["models"]:
        assert measured["scores"][model]["candidate"] is None and measured["scores"][model]["reference"]["auc"] > 0.9
    # nothing fitted on this sheet: the stage does not pass, and says which criteria could not be evaluated
    assert acceptance["all_gating_criteria_passed"] is False
    assert "same_winding_consistency" in acceptance["unevaluable_gating_criteria"]
    assert "argus_v3_ik_clean:supervised_coverage" in acceptance["unevaluable_gating_criteria"]
    receipt = read_json(run_dir / "run_receipt.json")
    assert receipt["blinded_bundle"]["panels_by_type"]["candidate"] == 0


def test_main_stops_before_the_fit_when_the_reference_precheck_fails(runner, monkeypatch, tmp_path, wide):
    wrong = copy.deepcopy(wide["manifest"])
    wrong["acceptance"]["reference_parity"]["face_position_vox"] = {"expected": 9.0, "tolerance": 0.5}
    events: list[str] = []
    with pytest.raises(SystemExit, match="Reference pre-check failed"):
        stand_in_run(runner, monkeypatch, tmp_path, wide, pieces={"piece-0001": fitted_mesh()}, small=wrong, events=events)
    run_dir = tmp_path / "out" / RUN_ID
    assert (run_dir / "reference" / "precheck.json").is_file() and not (run_dir / "meshes").exists()
    assert events == ["herculex preflight", "reference inputs"]  # no checkpoint was fetched, no fit started


def test_main_stops_before_the_fit_when_the_reference_render_fails_its_gate(runner, monkeypatch, tmp_path, wide):
    def sees_nothing(batch):
        return np.full((batch.shape[0], *batch.shape[-2:]), 0.5, dtype=np.float32)

    events: list[str] = []
    with pytest.raises(SystemExit, match="Reference render gate failed.*No fit was started"):
        stand_in_run(runner, monkeypatch, tmp_path, wide, pieces={"piece-0001": fitted_mesh()}, events=events, network=sees_nothing)
    # If the published mesh does not read as known writing through this path, a fit could not be interpreted.
    assert events[:2] == ["herculex preflight", "reference inputs"] and "herculex fit" not in events
    run_dir = tmp_path / "out" / RUN_ID
    gate = read_json(run_dir / "reference" / "render_gate.json")
    failed = [row["criterion"] for row in gate["criteria"] if row["gating"] and row["passed"] is not True]
    assert "argus_v3_ik_clean:reference_render_auc" in failed and not (run_dir / "meshes").exists()


def test_main_refuses_a_gpu_other_than_the_parity_verified_one(runner, monkeypatch, tmp_path, wide):
    with pytest.raises(SystemExit, match="Target GPU mismatch"):
        stand_in_run(runner, monkeypatch, tmp_path, wide, pieces={}, gpu="Another GPU")
    assert not (tmp_path / "out").exists() and not (tmp_path / "herculex_data").exists()  # nothing was created


def test_absent_ct_cannot_clear_or_pass_even_when_all_50_chunks_return_zero(runner, manifest):
    ct = cs.ChunkedVolume(cs.ArraySpec((256, 640, 640), (128, 128, 128)), lambda index: None)
    y, x = np.mgrid[0:456, 0:456]
    points = np.array([x + 80, y + 80, np.full_like(y, 128)], dtype=np.float32)
    normals = np.zeros_like(points)
    normals[2] = 1
    valid = np.ones(y.shape, bool)
    control = runner.build_air_gap(ct, points, normals, valid, manifest)

    def no_tiles(batch):
        pytest.fail("empty stacks must never reach model inference")

    maps = runner.predict_maps(
        control, {"patch_size": 64, "stride": 32, "batch_size": 2}, no_tiles, 17, 1
    )
    assert ct.inventory_digest()["chunks_absent"] == ct.inventory_digest()["chunks_read"] == 50
    assert not control["cleared"].any() and not maps["coverage"].any()
    count = (control["scored"] & maps["coverage"]).sum()
    scores = {
        "reference": {"auc": 1.0, "blank_fraction_at_or_above_threshold": 0.0},
        "reference_reverse_auc": 0.0,
    }
    gates = stage1.evaluate_model(
        manifest["acceptance"],
        manifest["inference"]["primary_model"],
        scores,
        {"cleared_px": int(count), "fraction_at_or_above_threshold": None},
    )
    assert count == 0 and [g["passed"] for g in gates[-2:]] == [False, None]


def test_only_evaluated_tiles_have_coverage(runner):
    stack = np.zeros((17, 16, 32), np.uint8)
    stack[0, 0, 0] = 1
    maps = runner.predict_maps(
        {"stack": stack, "starts": [0]},
        {"patch_size": 16, "stride": 16, "batch_size": 2},
        lambda b: np.zeros((len(b), 16, 16), np.float32),
        17,
        1,
    )
    assert maps["coverage"][:, :16].all() and not maps["coverage"][:, 16:].any()
    assert not maps["forward"].any()


def test_alternating_column_coincident_blocks_claim_961_unique_pixels(runner):
    y, x = np.mgrid[0:31, 0:31]
    mapping = SimpleNamespace(owner=x % 2, row=y / 16, col=x / 16)
    points = np.array([x, y, np.full_like(x, 40)], np.float32)
    claims = (set(), set())
    counts = []
    for slot in range(2):
        raster = runner.owned_pixels(mapping, slot, 16, (0, 0), x.shape)
        counts.append(stage1.claim_air_pixels(points, points + 10, raster, claims).sum())
    assert sum(counts) == len(claims[0]) == len(claims[1]) == 961


def test_survey_and_candidate_grid_independent_of_scoring_footprint(runner, manifest, tmp_path):
    from synthetic import plane_mesh

    mesh = plane_mesh(49, 9, 16, origin=(120, 20, 20))

    def fetch(index):
        z, _y, x = np.indices((32, 32, 32)) + (np.array(index) * 32)[:, None, None, None]
        edge = np.where(z < 384, 119, 114)
        return np.where((x >= edge) & (x <= 125), 150, 40).astype(np.uint8).tobytes()

    ct = cs.ChunkedVolume(cs.ArraySpec((832, 192, 192), (32, 32, 32)), fetch)
    spec = copy.deepcopy(manifest)
    spec["reference"]["crop"].update(rows=[0, 384], cols=[0, 120])
    spec["registration"]["min_matched_px_per_piece"] = 1
    entry = write_exported(tmp_path / "fitted", tmp_path / "sampling", "piece-0012", mesh)
    stacks, origins, centres = [], [], []
    for start in (0, 320):
        reference = plane_mesh(25, 9, 16, origin=(120, 20, 20 + start))
        ref = {"mesh": SimpleNamespace(mesh=reference), "ct": ct}
        pieces = runner.load_pieces({"exported": [entry]}, ref, spec, tmp_path / f"run-{start}")
        mapping, keep = runner.register_crop(pieces, ref, spec)
        assert keep == [0]
        region = runner.candidate_region(pieces[0], mapping, 0)
        calibration = pieces[0]["calibration"]
        origins.append(
            runner.fi.intersecting_tile_origins(
                calibration["parent_hw"], 64, 32, (*region[0], *region[1])
            )
        )
        rendered = runner.render_candidate(pieces[0], ref, spec, (start, start + 384), (0, 120))
        stacks.append(rendered["stack"])
        centres.append(rendered["depth_alignment"]["window_center_vox"])
    assert origins[0] == origins[1] and centres[0] == centres[1]
    assert (
        stacks[0].shape[0] == 17 and stacks[0][:, 320:384].tobytes() == stacks[1][:, :64].tobytes()
    )


def test_unsupported_candidate_is_unevaluable(runner, manifest):
    mesh = fitted_mesh()
    for fetch in (lambda index: None, lambda index: bytes([40]) * 32**3):
        ct = cs.ChunkedVolume(cs.ArraySpec((256, 600, 600), (32, 32, 32)), fetch)
        c = runner.calibrate_piece(mesh, ct, manifest)
        assert not c["evaluable"] and "depth_alignment" not in c
        gate = stage1.evaluate_calibration(
            [
                {"contributes": True, "calibration": c},
                {"contributes": True, "calibration": {"evaluable": True}},
            ]
        )
        assert gate["passed"] is None and not stage1.summarize([gate])["all_gating_criteria_passed"]


def test_sibling_blocks_with_different_smoothed_coordinates_share_one_source_grid():
    y, x = np.mgrid[:3, :3]
    grid = (y.astype(np.int64) << 32) | x
    points = np.array([x, y, x * 0 + 20], np.float32)
    claimed, grid_claims = (set(), set()), set()
    sizes = [
        stage1.claim_air_pixels(
            points + shift,
            points + shift + 10,
            np.ones(x.shape, bool),
            claimed,
            grid_pixels=grid,
            claimed_grid=grid_claims,
        ).sum()
        for shift in (0, 4)
    ]
    assert sizes == [9, 0]
