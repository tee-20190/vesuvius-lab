"""Streaming z-ROI predictor with torch: parity of the streamed ROI with `predict_z_roi_paired_face`, air
skipping, and full `predict_z_roi.py` runs (plan checked before output, staged publication, receipt).

Kept apart from `test_ink3d_zroi_stream.py` (no torch) under the `test_torch_` prefix, like the repository's other
torch tests, so the lazy-torch checks that run earlier in a full session still see torch unloaded."""

from __future__ import annotations

import hashlib
import importlib.util
import json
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


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_predict_z_roi_cli_writes_aligned_uint8_zarr_and_receipt(tmp_path: Path) -> None:
    import zarr

    cli = _load_cli()
    model = _small_model(seed=12)
    ckpt = tmp_path / "paired_face_ema.pth"
    sha = _save_checkpoint(ckpt, model)
    arr = _rand_volume((60, 48, 50), seed=31)
    arr[:, :, :40] = 3  # an air slab: the tiles starting at x=0 see only air
    vol_path = tmp_path / "PHercTEST" / "volume.zarr"
    root = zarr.open_group(str(vol_path), mode="w")
    lvl = root.create_dataset("0", shape=arr.shape, chunks=(16, 16, 16), dtype="u1", dimension_separator="/")
    lvl[:] = arr
    out = tmp_path / "run"
    rc = cli.main(
        ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--checkpoint-sha256", sha, "--out-dir", str(out),
         "--pitch-um", "9.362", "--z-start", "4", "--z-end", "56", "--device", "cpu", "--workers", "2",
         "--progress-every", "0"]
    )
    assert rc == 0
    rec = json.loads((out / zs.ZROI_RECEIPT_NAME).read_text(encoding="utf-8"))
    for key in ("tiles_total", "tiles_skipped_air", "tiles_inferred", "ms_per_inferred_tile", "weights_sha256"):
        assert key in rec, key
    assert rec["weights_sha256"] == sha and rec["scroll_id"] == "PHercTEST" and rec["gp_volume"] is None
    assert rec["inputs"]["meshes"] == [] and rec["inputs"]["transforms"] == []
    assert rec["tiles_inferred"] + rec["tiles_skipped_air"] == rec["tiles_total"] and rec["tiles_skipped_air"] > 0
    assert rec["frozen_config"]["stride"] == 16 and rec["frozen_config"]["tiling"] == "strict_single_crop"
    assert len(rec["frozen_config_sha256"]) == 64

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

    # a second run into the same directory is refused, and PHerc0841 stays sealed before anything loads
    with pytest.raises(SystemExit, match="not empty"):
        cli.main(["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362"])
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        cli.main(
            ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(tmp_path / "x"),
             "--pitch-um", "9.362", "--scroll-id", "PHerc0841"]
        )
    assert not (tmp_path / "x").exists()
    plan_rc = cli.main(["--volume", str(vol_path), "--pitch-um", "9.362", "--plan-only"])
    assert plan_rc == 0


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cli_checks_the_checkpoint_plan_before_creating_the_output(tmp_path: Path) -> None:
    import zarr

    cli = _load_cli()
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, _small_model(seed=3))
    vol_path = tmp_path / "PHercTEST" / "volume.zarr"
    root = zarr.open_group(str(vol_path), mode="w")
    root.create_dataset("0", shape=(40, 40, 40), chunks=(16, 16, 16), dtype="u1", dimension_separator="/")
    out = tmp_path / "never"
    with pytest.raises(SystemExit, match="tile plan refused"):
        cli.main(
            ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362",
             "--stride", "20", "--device", "cpu"]
        )
    with pytest.raises(SystemExit, match="blend"):
        cli.main(
            ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362",
             "--cosine-overlap-blend", "--stride", "12", "--max-blend-gib", "0.0000001", "--device", "cpu"]
        )
    assert not out.exists()
    assert cli.main(["--volume", str(vol_path), "--checkpoint", str(ckpt), "--pitch-um", "9.362", "--plan-only"]) == 0


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cli_publishes_only_finished_runs_and_keeps_failed_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zarr

    cli = _load_cli()
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, _small_model(seed=5))
    arr = _rand_volume((40, 40, 40), seed=41)
    vol_path = tmp_path / "PHercTEST" / "volume.zarr"
    root = zarr.open_group(str(vol_path), mode="w")
    root.create_dataset("0", shape=arr.shape, chunks=(16, 16, 16), dtype="u1", dimension_separator="/")[:] = arr
    out = tmp_path / "run"
    out.mkdir()  # an empty --out-dir is allowed
    argv = ["--volume", str(vol_path), "--checkpoint", str(ckpt), "--out-dir", str(out), "--pitch-um", "9.362",
            "--device", "cpu", "--workers", "2", "--progress-every", "0"]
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
    assert not list(tmp_path.glob(".run.staging-*")) and len(list(tmp_path.glob(".run.failed-*"))) == 1
    assert zarr.open_group(str(out / zs.ZROI_OUTPUT_NAME), mode="r")["0"].shape == arr.shape
