"""Torch tests for the blind check packager: a real Stage 1 checkpoint through PairedFaceArm."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vesuvius_lab import ink3d_blind_check as bc
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_paired_face as pf
from vesuvius_lab import ink3d_stage1_trainer as s1


def _save_checkpoint(path, *, variant: str, config: dict) -> None:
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
