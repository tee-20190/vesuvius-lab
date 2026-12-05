"""Streaming z-ROI predictor with torch: parity of the streamed ROI with `predict_z_roi_paired_face`, air
skipping, and full `predict_z_roi.py` runs from a staged copy of the release layout (plan checked before output,
staged publication, receipt, the submitted configuration from the release's WEIGHTS.json on a whole volume and a
z-ROI from the command line, and crop locality and size through the CLI).

Kept apart from `test_ink3d_zroi_stream.py` (no torch) under the `test_torch_` prefix, like the repository's other
torch tests, so the lazy-torch checks that run earlier in a full session still see torch unloaded."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_ink3d_zroi_stream import _load_cli, _rand_volume

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_paired_face as pf
from vesuvius_lab import ink3d_zroi_stream as zs

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _small_model(seed: int = 7):
    import torch

    torch.manual_seed(seed)
    model = pf.build_paired_face_student_3d(widths=(8, 16, 16, 24, 32))
    model.eval()
    return model


def _save_checkpoint(path: Path, model, *, crop: int = 32, core: int = 16, stride: int = 16) -> str:
    import torch

    from vesuvius_lab import ink3d_stage1_trainer as st1

    torch.save(
        {
            "schema": st1.STAGE1_CHECKPOINT_SCHEMA,
            "variant": "ema",
            "step": 3,
            "model_kwargs": st1.paired_face_model_kwargs(model),
            "state_dict": model.state_dict(),
            "config": {"crop_size_infer": crop, "core_size_infer": core, "stride_infer": stride, "soft_gate_eval": False},
        },
        path,
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
@pytest.mark.parametrize(
    ("strict", "core", "stride", "roi"),
    [
        (True, 16, 16, ((5, 3, 2), (70, 60, 47))),
        (True, 24, 12, ((0, 0, 0), (52, 47, 64))),
        (True, 16, 16, ((10, 30, 4), (30, 50, 60))),  # ROI thinner than a crop on two axes: edge padding
        (False, 16, 12, ((5, 3, 2), (70, 60, 47))),
    ],
)
def test_streamed_roi_equals_in_memory_predictor(tmp_path: Path, strict: bool, core: int, stride: int, roi) -> None:
    import zarr

    model = _small_model()
    arr = _rand_volume((80, 64, 64), seed=21)
    z = zarr.open(str(tmp_path / "v.zarr"), mode="w", shape=arr.shape, chunks=(16, 16, 16), dtype="u1", compressor=None)
    z[:] = arr
    lo, hi = roi
    want = pf.predict_z_roi_paired_face(
        model, arr[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], crop_size=32, core_size=core, stride=stride,
        taper_vx=4, pitch_um=9.362, strict_single_crop=strict,
    )
    for vol in (zs.ArrayVolume(arr), zs.open_volume(str(tmp_path / "v.zarr"), cache_bytes=1 << 22, workers=4)):
        mem = zs.MemoryWriter(lo, hi)
        stats = zs.stream_predict_zroi(
            model, vol, mem, roi_low=lo, roi_high=hi, pitch_um=9.362, crop_size=32, core_size=core, stride=stride,
            taper_vx=4, strict_single_crop=strict, air_max_u8=None,
        )
        vol.close()
        assert stats["tiles_inferred"] == stats["tiles_total"] and stats["tiles_skipped_air"] == 0
        assert mem.array.shape == want.shape
        if strict:
            assert np.array_equal(mem.array, want)
        else:
            np.testing.assert_allclose(mem.array, want, rtol=0, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_air_tiles_skip_the_forward_pass_and_stay_zero() -> None:
    model = _small_model(seed=3)
    rng = np.random.default_rng(4)
    arr = rng.integers(0, 12, size=(64, 64, 96), dtype=np.uint8)  # air: max <= 16
    arr[:, :, 60:] = rng.integers(90, 220, size=(64, 64, 36), dtype=np.uint8)  # papyrus on the far x side
    lo, hi = (0, 0, 0), arr.shape
    full = pf.predict_z_roi_paired_face(model, arr, crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    plan = zs.plan_zroi(arr.shape, crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    want = full.copy()
    n_air = 0
    zs_, ys_, xs_ = plan["starts"]
    for zi, z0 in enumerate(zs_):
        for yi, y0 in enumerate(ys_):
            for xi, x0 in enumerate(xs_):
                if int(arr[z0 : z0 + 32, y0 : y0 + 32, x0 : x0 + 32].max()) <= 16:
                    n_air += 1
                    (rz0, rz1, _), (ry0, ry1, _), (rx0, rx1, _) = (
                        plan["plans"][0][zi], plan["plans"][1][yi], plan["plans"][2][xi],
                    )
                    want[z0 + rz0 : z0 + rz1, y0 + ry0 : y0 + ry1, x0 + rx0 : x0 + rx1] = 0.0
    assert 0 < n_air < plan["tiles_total"]
    mem = zs.MemoryWriter(lo, hi)
    stats = zs.stream_predict_zroi(
        model, zs.ArrayVolume(arr), mem, roi_low=lo, roi_high=hi, pitch_um=9.362, crop_size=32, core_size=16,
        stride=16, air_max_u8=16,
    )
    assert stats["tiles_skipped_air"] == n_air and stats["tiles_inferred"] == plan["tiles_total"] - n_air
    assert np.array_equal(mem.array, want)
    # blend mode treats a skipped tile as predicting 0 and still normalizes by every tile's weight
    mem_b = zs.MemoryWriter(lo, hi)
    zs.stream_predict_zroi(
        model, zs.ArrayVolume(arr), mem_b, roi_low=lo, roi_high=hi, pitch_um=9.362, crop_size=32, core_size=16,
        stride=12, taper_vx=4, strict_single_crop=False, air_max_u8=16,
    )
    assert np.isfinite(mem_b.array).all() and float(mem_b.array[:, :, :8].max()) == 0.0
    with pytest.raises(ValueError, match="in memory"):
        zs.stream_predict_zroi(
            model, zs.ArrayVolume(arr), mem_b, roi_low=lo, roi_high=hi, pitch_um=9.362, crop_size=32,
            core_size=16, stride=12, strict_single_crop=False, max_blend_bytes=1024,
        )


def _write_weights_json(path: Path, sha: str, frozen_sha: str, name: str = "ema") -> Path:
    entry = {"name": name, "sha256": sha, "frozen_inference_config_sha256": frozen_sha}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"weights": [entry]}), encoding="utf-8")
    return path


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_predict_z_roi_cli_writes_aligned_uint8_zarr_and_receipt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import zarr

    cli = _load_cli(tmp_path)
    model = _small_model(seed=12)
    ckpt = tmp_path / "paired_face_ema.pth"
    sha = _save_checkpoint(ckpt, model)
    arr = _rand_volume((60, 48, 50), seed=31)
    arr[:, :, :40] = 3  # an air slab: the tiles starting at x=0 see only air
    vol_path = tmp_path / "PHercTEST" / "volume.zarr"
    root = zarr.open_group(str(vol_path), mode="w")
    lvl = root.create_dataset("0", shape=arr.shape, chunks=(16, 16, 16), dtype="u1", dimension_separator="/")
    lvl[:] = arr
    argv = ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--checkpoint-sha256", sha, "--pitch-um", "9.362",
            "--z-start", "4", "--z-end", "56", "--device", "cpu", "--workers", "2", "--progress-every", "0"]
    # the config hash a WEIGHTS.json entry records, from a plan-only run of the same settings, goes into the
    # release's own WEIGHTS.json
    assert cli.main([*argv, "--plan-only", "--allow-unsubmitted-config"]) == 0
    frozen_sha = json.loads(capsys.readouterr().out)["frozen_config_sha256"]
    weights = _write_weights_json(tmp_path / "release" / "WEIGHTS.json", sha, frozen_sha)
    out = tmp_path / "run"
    rc = cli.main([*argv, "--out-dir", str(out)])
    assert rc == 0
    rec = json.loads((out / zs.ZROI_RECEIPT_NAME).read_text(encoding="utf-8"))
    for key in ("tiles_total", "tiles_skipped_air", "tiles_inferred", "ms_per_inferred_tile", "weights_sha256"):
        assert key in rec, key
    assert rec["schema"] == "vesuvius_zroi_run_receipt/v2"
    assert rec["weights_sha256"] == sha and rec["scroll_id"] == "PHercTEST" and rec["gp_volume"] is None
    assert rec["scroll_id_source"] == "volume path" and rec["volume_policy"] is None
    assert rec["inputs"]["meshes"] == [] and rec["inputs"]["transforms"] == []
    assert rec["tiles_inferred"] + rec["tiles_skipped_air"] == rec["tiles_total"] and rec["tiles_skipped_air"] > 0
    assert rec["frozen_config"]["stride"] == 16 and rec["frozen_config"]["tiling"] == "strict_single_crop"
    assert rec["frozen_config_sha256"] == frozen_sha and rec["submission_check"]["status"] == "verified"
    assert rec["submission_check"]["weights_json"] == str(weights.resolve())

    want = np.zeros(arr.shape, dtype=np.float32)
    full = pf.predict_z_roi_paired_face(model, arr[4:56], crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    plan = zs.plan_zroi((52, 48, 50), crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    sub = arr[4:56]
    for zi, z0 in enumerate(plan["starts"][0]):
        for yi, y0 in enumerate(plan["starts"][1]):
            for xi, x0 in enumerate(plan["starts"][2]):
                if int(sub[z0 : z0 + 32, y0 : y0 + 32, x0 : x0 + 32].max()) <= 16:
                    (rz0, rz1, _), (ry0, ry1, _), (rx0, rx1, _) = (
                        plan["plans"][0][zi], plan["plans"][1][yi], plan["plans"][2][xi],
                    )
                    full[z0 + rz0 : z0 + rz1, y0 + ry0 : y0 + ry1, x0 + rx0 : x0 + rx1] = 0.0
    want[4:56] = full
    got = zarr.open_group(str(out / zs.ZROI_OUTPUT_NAME), mode="r")["0"][:]
    assert got.shape == arr.shape and got.dtype == np.uint8
    assert np.array_equal(got, zs.quantize_u8(want)[0])

    # a second run into the same directory is refused
    with pytest.raises(SystemExit, match="not empty"):
        cli.main(["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362"])
    plan_rc = cli.main(["--volume", str(vol_path), "--pitch-um", "9.362", "--plan-only"])
    assert plan_rc == 0


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cli_checks_the_checkpoint_plan_before_creating_the_output(tmp_path: Path) -> None:
    import zarr

    cli = _load_cli(tmp_path)
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, _small_model(seed=3))
    vol_path = tmp_path / "PHercTEST" / "volume.zarr"
    root = zarr.open_group(str(vol_path), mode="w")
    root.create_dataset("0", shape=(40, 40, 40), chunks=(16, 16, 16), dtype="u1", dimension_separator="/")
    out = tmp_path / "never"
    anyway = "--allow-unsubmitted-config"  # these settings are not a submitted configuration
    with pytest.raises(SystemExit, match="tile plan refused"):
        cli.main(
            ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362",
             "--stride", "20", "--device", "cpu", anyway]
        )
    with pytest.raises(SystemExit, match="blend"):
        cli.main(
            ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362",
             "--cosine-overlap-blend", "--stride", "12", "--max-blend-gib", "0.0000001", "--device", "cpu", anyway]
        )
    assert not out.exists()
    assert cli.main(["--volume", str(vol_path), "--checkpoint", str(ckpt), "--pitch-um", "9.362", "--plan-only", anyway]) == 0


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cli_publishes_only_finished_runs_and_keeps_failed_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zarr

    cli = _load_cli(tmp_path)
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, _small_model(seed=5))
    arr = _rand_volume((40, 40, 40), seed=41)
    vol_path = tmp_path / "PHercTEST" / "volume.zarr"
    root = zarr.open_group(str(vol_path), mode="w")
    root.create_dataset("0", shape=arr.shape, chunks=(16, 16, 16), dtype="u1", dimension_separator="/")[:] = arr
    out = tmp_path / "run"
    out.mkdir()  # an empty --out-dir is allowed
    argv = ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362",
            "--device", "cpu", "--workers", "2", "--progress-every", "0", "--allow-unsubmitted-config"]
    real = zs.stream_predict_zroi

    def fail_midway(model, vol, writer, **_kw):
        writer.write((0, 0, 0), (8, 8, 8), np.ones((8, 8, 8), dtype=np.float32))
        raise zs.VolumeReadError("simulated shard index CRC mismatch")

    monkeypatch.setattr(zs, "stream_predict_zroi", fail_midway)
    with pytest.raises(zs.VolumeReadError, match="simulated"):
        cli.main(argv)
    assert out.is_dir() and not any(out.iterdir())  # the destination is untouched
    failed = sorted(tmp_path.glob(".run.failed-*"))
    assert len(failed) == 1 and (failed[0] / zs.ZROI_OUTPUT_NAME).is_dir()
    note = json.loads((failed[0] / cli.FAILED_NAME).read_text(encoding="utf-8"))
    assert "simulated" in note["error"] and note["out_dir_untouched"] is True
    assert not list(tmp_path.glob(".run.staging-*"))

    monkeypatch.setattr(zs, "stream_predict_zroi", real)
    assert cli.main(argv) == 0  # the same destination can be retried
    assert sorted(p.name for p in out.iterdir()) == sorted([zs.ZROI_OUTPUT_NAME, zs.ZROI_RECEIPT_NAME])
    rec = json.loads((out / zs.ZROI_RECEIPT_NAME).read_text(encoding="utf-8"))
    assert rec["output"]["path"] == str(out / zs.ZROI_OUTPUT_NAME) and "staging" in rec["publication"]
    assert rec["output_alignment"].endswith("(level 0)")
    assert rec["submission_check"]["status"] == cli.NOT_SUBMITTED and rec["submission_check"]["run_anyway_flag"] is True
    assert not list(tmp_path.glob(".run.staging-*")) and len(list(tmp_path.glob(".run.failed-*"))) == 1
    assert zarr.open_group(str(out / zs.ZROI_OUTPUT_NAME), mode="r")["0"].shape == arr.shape


def _plain_volume(path: Path, arr: np.ndarray) -> Path:
    """A level-0 OME group that states no pitch and whose path names no scroll."""
    import zarr

    root = zarr.open_group(str(path), mode="w")
    root.create_dataset("0", shape=arr.shape, chunks=(16, 16, 16), dtype="u1", dimension_separator="/")[:] = arr
    return path


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cli_runs_the_submitted_config_on_a_whole_volume_and_a_z_roi_and_nothing_else(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    import zarr

    cli = _load_cli(tmp_path)
    release = tmp_path / "release"
    ckpt = tmp_path / "paired_face_ema.pth"
    sha = _save_checkpoint(ckpt, _small_model(seed=8))
    arr = _rand_volume((40, 36, 44), seed=51)
    vol_path = _plain_volume(tmp_path / "unnamed" / "volume.zarr", arr)
    base = ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--pitch-um", "9.362", "--device", "cpu",
            "--workers", "2", "--progress-every", "0"]
    # a release without its WEIGHTS.json has no submitted configuration
    with pytest.raises(SystemExit, match="no WEIGHTS.json"):
        cli.main([*base, "--plan-only"])
    assert cli.main([*base, "--plan-only", "--allow-unsubmitted-config"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["scroll_id"] is None and plan["submission_check"]["status"] == cli.NOT_SUBMITTED
    weights = _write_weights_json(release / "WEIGHTS.json", sha, plan["frozen_config_sha256"])
    assert cli.main([*base, "--plan-only"]) == 0
    assert json.loads(capsys.readouterr().out)["submission_check"]["status"] == "verified"

    # the submitted whole-volume and z-ROI commands, run as judges run them: the release's script from the command
    # line with the same settings, checked against the release's WEIGHTS.json
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(zs.__file__).resolve().parents[1]), str(Path(torch.__file__).resolve().parents[1]),
         env.get("PYTHONPATH", "")]
    )
    roi = ["--z-start", "6", "--z-end", "30", "--y-start", "3", "--x-end", "40"]
    for name, extra in (("whole", []), ("zroi", roi)):
        run = subprocess.run(
            [sys.executable, str(release / "scripts" / "predict_z_roi.py"), *base, *extra,
             "--out-dir", str(tmp_path / name)],
            capture_output=True, text=True, env=env, cwd=tmp_path, timeout=600, check=False,
        )
        assert run.returncode == 0, run.stderr[-3000:]
        assert "[zroi] WARNING" not in run.stderr
        rec = json.loads((tmp_path / name / zs.ZROI_RECEIPT_NAME).read_text(encoding="utf-8"))
        check = rec["submission_check"]
        assert check["status"] == "verified" and check["listed_as"] == ["ema"] and check["problem"] is None
        assert check["weights_json"] == str(weights.resolve())
        assert check["weights_json_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
        assert rec["frozen_config_sha256"] == check["run_frozen_config_sha256"] == plan["frozen_config_sha256"]
        assert rec["scroll_id"] is None and rec["volume_policy"] is None
    whole = zarr.open_group(str(tmp_path / "whole" / zs.ZROI_OUTPUT_NAME), mode="r")["0"][:]
    part = zarr.open_group(str(tmp_path / "zroi" / zs.ZROI_OUTPUT_NAME), mode="r")["0"][:]
    assert whole.shape == part.shape == arr.shape and int(whole.max()) > 0
    assert int(part[:6].max()) == 0 and int(part[30:].max()) == 0 and int(part[6:30, 3:, :40].max()) > 0

    # a switch that changes the frozen config, another checkpoint, an entry without its hash, no readable
    # WEIGHTS.json: each is refused before anything is written, and an unlisted checkpoint before it is loaded
    other = tmp_path / "paired_face_other.pth"
    _save_checkpoint(other, _small_model(seed=9))
    junk = tmp_path / "not_a_checkpoint.pth"
    junk.write_bytes(b"not a checkpoint")
    placeholder = tmp_path / "PLACEHOLDER.json"
    placeholder.write_text(
        json.dumps({"weights": [{"sha256": sha, "frozen_inference_config_sha256": "[[PLACEHOLDER: config hash]]"}]}),
        encoding="utf-8",
    )
    refused = (
        ([*base, "--air-max-u8", "-1"], "hashes to"),
        ([*base, "--stride", "8"], "hashes to"),
        ([*base, "--bf16"], "hashes to"),
        ([*base, "--cosine-overlap-blend", "--stride", "12"], "hashes to"),
        ([*base, "--checkpoint", str(other)], "not one of the weights"),
        ([*base, "--checkpoint", str(junk)], "not one of the weights"),
        ([*base, "--checkpoint", str(tmp_path / "missing.pth")], "cannot read the checkpoint"),
        ([*base, "--weights-json", str(placeholder)], "without a frozen_inference_config_sha256"),
        ([*base, "--weights-json", str(tmp_path / "missing.json")], "cannot be read"),
    )
    for i, (argv, match) in enumerate(refused):
        out = tmp_path / f"refused{i}"
        with pytest.raises(SystemExit, match=match):
            cli.main([*argv, "--out-dir", str(out)])
        assert not out.exists() and not list(tmp_path.glob(f".refused{i}.*"))

    # the loader must read the very file whose listing was checked: one replaced after the check is refused
    swapped = tmp_path / "swapped.pth"
    shutil.copyfile(ckpt, swapped)
    real_sha256_file = fw.sha256_file
    checked: list[str] = []

    def replaced_after_the_check(path: Path) -> str:
        digest = real_sha256_file(path)
        if Path(path) == swapped and not checked:
            checked.append(digest)
            shutil.copyfile(other, swapped)
        return digest

    monkeypatch.setattr(fw, "sha256_file", replaced_after_the_check)
    with pytest.raises(ValueError, match="expected"):
        cli.main([*base, "--checkpoint", str(swapped), "--out-dir", str(tmp_path / "swapped_run")])
    assert checked == [sha] and not (tmp_path / "swapped_run").exists()
    monkeypatch.setattr(fw, "sha256_file", real_sha256_file)

    # another WEIGHTS.json that lists a changed config runs it, but never as the submitted configuration
    assert cli.main([*base, "--air-max-u8", "-1", "--plan-only", "--allow-unsubmitted-config"]) == 0
    changed_sha = json.loads(capsys.readouterr().out)["frozen_config_sha256"]
    assert changed_sha != plan["frozen_config_sha256"]
    alt = _write_weights_json(tmp_path / "elsewhere" / "WEIGHTS.json", sha, changed_sha)
    out = tmp_path / "changed"
    assert cli.main([*base, "--air-max-u8", "-1", "--weights-json", str(alt), "--out-dir", str(out)]) == 0
    check = json.loads((out / zs.ZROI_RECEIPT_NAME).read_text(encoding="utf-8"))["submission_check"]
    assert check["status"] == cli.GIVEN_WEIGHTS_JSON_ONLY and check["status"] != "verified"
    assert check["weights_json"] == str(alt) and check["checked_against"] == "--weights-json"
    assert "not a verified submitted configuration" in capsys.readouterr().err

    # run anyway on request: the receipt and the log say it is not the submitted configuration
    out = tmp_path / "anyway"
    assert cli.main([*base, "--air-max-u8", "-1", "--allow-unsubmitted-config", "--out-dir", str(out)]) == 0
    check = json.loads((out / zs.ZROI_RECEIPT_NAME).read_text(encoding="utf-8"))["submission_check"]
    assert check["status"] == cli.NOT_SUBMITTED and check["run_anyway_flag"] is True and "hashes to" in check["problem"]
    assert "WARNING" in capsys.readouterr().err


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cli_output_depends_only_on_the_ct_inside_its_crop_and_the_crop_size_is_checked(tmp_path: Path) -> None:
    import zarr

    cli = _load_cli(tmp_path)
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, _small_model(seed=10))  # crop 32, core 16, stride 16
    a = _rand_volume((80, 40, 40), seed=61)
    b = a.copy()
    b[64:] = _rand_volume((16, 40, 40), seed=62)  # only the last 16 slices differ
    run = ["--checkpoint", str(ckpt), "--pitch-um", "9.362", "--device", "cpu", "--workers", "2",
           "--progress-every", "0", "--air-max-u8", "-1", "--allow-unsubmitted-config"]
    outs = []
    for name, arr in (("a", a), ("b", b)):
        vol_path = _plain_volume(tmp_path / name / "volume.zarr", arr)
        assert cli.main(["--volume", str(vol_path), *run, "--out-dir", str(tmp_path / f"run_{name}")]) == 0
        outs.append(zarr.open_group(str(tmp_path / f"run_{name}" / zs.ZROI_OUTPUT_NAME), mode="r")["0"][:])
    # strict single-crop tiling: output slices [s0 + r0, s0 + r1) come from the one crop [s0, s0 + 32); a crop that
    # ends at or before slice 64 never reads the slices that differ, so what it writes must not change
    plan = zs.plan_zroi(a.shape, crop_size=32, core_size=16, stride=16, pitch_um=9.362)
    clean = np.zeros(a.shape[0], dtype=bool)
    for s0, (r0, r1, _w) in zip(plan["starts"][0], plan["plans"][0]):
        if s0 + 32 <= 64:
            clean[s0 + r0 : s0 + r1] = True
    assert int(clean.sum()) >= 32 and not clean[64:].any()
    assert np.array_equal(outs[0][clean], outs[1][clean])
    assert not np.array_equal(outs[0][64:], outs[1][64:])  # and the check would see a change where the CT differs
    # the physical crop size through the same entry point: 32 voxels x 80 um is 2.56 mm > 2.5 mm
    too_big = tmp_path / "too_big"
    with pytest.raises(fw.HoldoutViolationError, match="CROP LIMIT"):
        cli.main(["--volume", str(tmp_path / "a" / "volume.zarr"), *run[:2], "--pitch-um", "80", *run[4:],
                  "--out-dir", str(too_big)])
    assert not too_big.exists()
