"""Torch tests for the blind check packager: a real Stage 1 checkpoint through PairedFaceArm.

torch (and the modules that load it) are imported inside the tests, never at module level: pytest
imports every test module before running any test, and the suite's lazy-torch checks assert that
torch is not yet in ``sys.modules``.
"""

from __future__ import annotations

import hashlib
import importlib.util

import numpy as np
import pytest

from vesuvius_lab import ink3d_blind_check as bc
from vesuvius_lab import ink3d_firewall as fw

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch required")


def _save_checkpoint(path, *, variant: str, config: dict) -> None:
    import torch

    from vesuvius_lab import ink3d_paired_face as pf
    from vesuvius_lab import ink3d_stage1_trainer as s1

    widths = (8, 8, 16, 16, 16)
    torch.manual_seed(0)
    model = pf.build_paired_face_student_3d(widths=widths)
    kwargs = {"widths": list(widths), "separate_ink_decoder": False, "appearance_channels": 8, "withhold_ink_head": False}
    torch.save(
        {
            "schema": s1.STAGE1_CHECKPOINT_SCHEMA,
            "step": 3,
            "variant": variant,
            "model_kwargs": kwargs,
            "state_dict": model.state_dict(),
            "config": config,
        },
        path,
    )


def test_paired_face_arm_uses_the_checkpoint_settings_and_predicts_the_roi(tmp_path):
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, variant="ema", config={"crop_size_infer": 32, "core_size_infer": 32, "stride_infer": 32, "soft_gate_eval": False})
    arm = bc.PairedFaceArm(ckpt, device="cpu")
    assert arm.name == "ema" and (arm.crop_size, arm.core_size, arm.stride) == (32, 32, 32)
    ct = np.random.default_rng(0).integers(20, 220, size=(64, 64, 64)).astype(np.uint8)
    out = arm.predict(ct, 9.362)
    assert out.shape == ct.shape and out.dtype == np.float32
    assert np.isfinite(out).all() and float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    desc = arm.describe()
    assert desc["sha256"] == fw.sha256_file(ckpt) and desc["variant"] == "ema" and desc["step"] == 3
    assert desc["inference"]["last_effective"] == {"crop_size": 32, "core_size": 32, "stride": 32, "forward_passes": 8}
    assert desc["inference"]["settings_source"] == "checkpoint_config"
    assert desc["inference"]["context_margin_vx"] == 0 == arm.context_margin_vx  # core = crop: every voxel is written


def test_paired_face_arm_clamps_crops_to_a_small_roi_and_accepts_overrides(tmp_path):
    ckpt = tmp_path / "paired_face_soup.pth"
    _save_checkpoint(ckpt, variant="soup", config={"crop_size_infer": 256, "core_size_infer": 192, "stride_infer": 192})
    arm = bc.PairedFaceArm(ckpt, name="phase1b_soup", device="cpu")
    assert arm.context_margin_vx == 32  # (256 - 192) / 2: the shell its own tiled inference never writes
    assert arm.effective((64, 64, 64)) == {"crop_size": 64, "core_size": 64, "stride": 64}
    assert arm.effective((256, 256, 256)) == {"crop_size": 256, "core_size": 256, "stride": 256}  # one crop
    assert arm.effective((512, 512, 512)) == {"crop_size": 256, "core_size": 192, "stride": 192}
    over = bc.PairedFaceArm(ckpt, device="cpu", crop_size=48, core_size=32, stride=32)
    assert over.name == "soup" and over.effective((64, 64, 64)) == {"crop_size": 48, "core_size": 32, "stride": 32}
    assert over.describe()["inference"]["settings_source"] == "override" and over.context_margin_vx == 8


def test_an_roi_no_larger_than_the_crop_is_one_forward_pass(tmp_path):
    ckpt = tmp_path / "paired_face_raw_final.pth"
    _save_checkpoint(ckpt, variant="raw_final", config={"crop_size_infer": 32, "core_size_infer": 16, "stride_infer": 16})
    arm = bc.PairedFaceArm(ckpt, device="cpu")
    ct = np.random.default_rng(1).integers(20, 220, size=(32, 32, 32)).astype(np.uint8)
    out = arm.predict(ct, 8.64)
    assert out.shape == ct.shape and np.isfinite(out).all()
    assert arm.last_effective == {"crop_size": 32, "core_size": 32, "stride": 32, "forward_passes": 1}


def test_the_arm_t_name_is_reserved(tmp_path):
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, variant="ema", config={"crop_size_infer": 32, "core_size_infer": 32, "stride_infer": 32})
    for reserved in ("arm_t", "ARM_T"):
        with pytest.raises(ValueError, match="reserved"):
            bc.PairedFaceArm(ckpt, name=reserved, device="cpu")
    for bad in ("../ema", "ab", "ema."):
        with pytest.raises(ValueError, match="arm name"):
            bc.PairedFaceArm(ckpt, name=bad, device="cpu")


def test_a_cached_volume_is_returned_without_a_forward_pass_and_equals_the_miss(tmp_path):
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, variant="ema", config={"crop_size_infer": 32, "core_size_infer": 32, "stride_infer": 32})
    cache = tmp_path / "cache"
    ct = np.random.default_rng(2).integers(20, 220, size=(64, 64, 64)).astype(np.uint8)
    first_arm = bc.PairedFaceArm(ckpt, device="cpu", cache_dir=cache)
    first = first_arm.predict(ct, 9.362)
    assert first_arm._forward_calls == 8 and [e["hit"] for e in first_arm.cache_events] == [False]
    files = list(cache.iterdir())
    assert len(files) == 1 and files[0].name.startswith(bc.PAIRED_FACE_CACHE_VERSION + "_") and files[0].suffix == ".npz"

    resumed = bc.PairedFaceArm(ckpt, device="cpu", cache_dir=cache)  # what a restarted render sees
    second = resumed.predict(ct, 9.362)
    assert resumed._forward_calls == 0 and [e["hit"] for e in resumed.cache_events] == [True]
    assert second.dtype == np.float32 and np.array_equal(first, second)
    want = {"crop_size": 32, "core_size": 32, "stride": 32, "forward_passes": 8}
    assert resumed.last_effective == first_arm.last_effective == want
    desc = resumed.describe()
    assert desc["cache_version"] == bc.PAIRED_FACE_CACHE_VERSION and desc["cache_events"][0]["hit"] is True

    # Another CT, pitch or crop setting is another entry: nothing is reused across them.
    other = ct.copy()
    other[0, 0, 0] ^= 1
    resumed.predict(other, 9.362)
    resumed.predict(ct, 8.64)
    tiled = bc.PairedFaceArm(ckpt, device="cpu", cache_dir=cache, crop_size=32, core_size=16, stride=16)
    tiled.predict(ct, 9.362)
    assert [e["hit"] for e in resumed.cache_events] == [True, False, False]
    assert [e["hit"] for e in tiled.cache_events] == [False] and tiled.last_effective["forward_passes"] == 27
    assert len(list(cache.glob("*.npz"))) == 4


def test_a_cache_file_that_does_not_hold_the_request_is_recomputed(tmp_path):
    ckpt = tmp_path / "paired_face_ema.pth"
    _save_checkpoint(ckpt, variant="ema", config={"crop_size_infer": 32, "core_size_infer": 32, "stride_infer": 32})
    cache = tmp_path / "cache"
    ct = np.random.default_rng(3).integers(20, 220, size=(64, 64, 64)).astype(np.uint8)
    reference = bc.PairedFaceArm(ckpt, device="cpu").predict(ct, 9.362)  # no cache
    arm = bc.PairedFaceArm(ckpt, device="cpu", cache_dir=cache)
    path = arm._cache_path(arm._cache_ident(ct, 9.362, arm.effective(ct.shape)))
    path.parent.mkdir(parents=True)
    np.savez(path, volume=np.zeros(ct.shape, np.float32), forward_passes=np.int64(8), ident=np.array("another request"))
    out = arm.predict(ct, 9.362)
    ct_sha = hashlib.sha256(ct.tobytes()).hexdigest()
    assert arm._forward_calls == 8 and arm.cache_events == [{"cache": str(path), "hit": False, "ct_sha256": ct_sha}]
    assert np.array_equal(out, reference)
    path.write_bytes(b"not a zip file")
    again = bc.PairedFaceArm(ckpt, device="cpu", cache_dir=cache)
    assert np.array_equal(again.predict(ct, 9.362), reference) and again._forward_calls == 8
    third = bc.PairedFaceArm(ckpt, device="cpu", cache_dir=cache)  # the file was rewritten: a hit now
    assert np.array_equal(third.predict(ct, 9.362), reference) and third._forward_calls == 0
