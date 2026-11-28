"""Unit tests for ``scripts/colab_pipeline/train_ink_detector.py``.

Verifies:
- Strict programmatic holdout/rescan/eligible-scroll guards (PHerc1447, PHerc0841, PHerc0846B,
  2.4 um rescans, and all First Letters eligible scrolls blocked from positive training).
- Pluggable Fast Blind Triage hard-negative mining (rejects uncalibrated packs, rejects
  promoted/high-vote windows, accepts 2-family REJECT_EXPLORATORY blank windows).
- Physics-driven augmentation (7.91-9.36 um scale resampling, continuous affine, z-jitter/z-snap).
- Composite loss (supervised BCE+Dice, hard-negative OHEM, reversed-depth suppression, polarity
  contrast margin, L2-SP anchor regularization) produces finite gradients on all trainable params.
- End-to-end synthetic CPU smoke test (on tiny Local3DStem2DUNet fixture for fast pytest):
  proves non-zero weight updates across all trainable parameters, drop-in ``villa_reader.load_flat_model``
  checkpoint compatibility, and complete anti-silent-drift ``training_receipt.json``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vesuvius_lab import prizes

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_PATH = REPO_ROOT / "scripts" / "colab_pipeline" / "train_ink_detector.py"


def _load_trainer():
    spec = importlib.util.spec_from_file_location("train_ink_detector", TRAINER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_ink_detector"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def trainer():
    return _load_trainer()


# ------------------------------------------------------------------------------------------
# Holdout, rescan, unseen-anchor, and First Letters overlap guards
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scroll", ["PHerc1447", "PHerc 1447", "PHerc0841", "PHerc.841"])
@pytest.mark.parametrize(
    "role",
    ["positive_train", "positive_val", "hard_neg_train", "hard_neg_val", "unseen_eval_anchor"],
)
def test_holdout_scrolls_are_refused_everywhere(trainer, scroll: str, role: str) -> None:
    with pytest.raises(trainer.TrainingGuardError, match="forbidden everywhere"):
        trainer.validate_source_guards(scroll=scroll, role=role)


def test_holdout_scroll_hidden_in_uri_is_refused(trainer) -> None:
    with pytest.raises(trainer.TrainingGuardError, match="forbidden everywhere"):
        trainer.validate_source_guards(
            scroll="PHerc0139",
            role="positive_train",
            surface_volume_uri="s3://vesuvius-challenge-open-data/PHerc0841/segments/foo/sv.zarr",
        )
    with pytest.raises(trainer.TrainingGuardError, match="forbidden everywhere"):
        trainer.validate_source_guards(
            scroll="PHerc0139",
            role="positive_train",
            labels_uri="s3://vesuvius-challenge-open-data/PHerc1447/segments/bar/labels",
        )


@pytest.mark.parametrize("scroll", ["PHerc0846A", "PHerc0846B"])
@pytest.mark.parametrize("role", ["positive_train", "hard_neg_train"])
def test_pherc0846b_is_blocked_from_training_but_allowed_as_unseen_eval_anchor(
    trainer, scroll: str, role: str
) -> None:
    with pytest.raises(trainer.TrainingGuardError, match="cannot appear in training"):
        trainer.validate_source_guards(scroll=scroll, role=role)
    # Allowed strictly as unseen evaluation anchor
    trainer.validate_source_guards(scroll="PHerc0846B", role="unseen_eval_anchor")


@pytest.mark.parametrize("eligible_scroll", sorted(prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES))
def test_all_17_first_letters_eligible_scrolls_are_blocked_from_positive_training(
    trainer, eligible_scroll: str
) -> None:
    with pytest.raises(trainer.TrainingGuardError, match="First Letters eligible"):
        trainer.validate_source_guards(scroll=eligible_scroll, role="positive_train")


@pytest.mark.parametrize("anchor_scroll", ["PHerc0211", "PHerc0306B", "PHerc0343", "PHerc0343P"])
def test_protected_ood_and_grand_prize_anchors_are_blocked_from_positive_training(
    trainer, anchor_scroll: str
) -> None:
    with pytest.raises(trainer.TrainingGuardError, match="cannot be used for positive training"):
        trainer.validate_source_guards(scroll=anchor_scroll, role="positive_train")


def test_default_open_labeled_manifest_tags_native_vs_transferred_registration(trainer) -> None:
    regs = {spec["id"]: spec["label_registration"] for spec in trainer.DEFAULT_OPEN_LABELED_SEGMENTS}
    assert regs["PHerc0139-w035"] == "native"
    assert regs["PHerc0139-w039"] == "native"
    assert regs["PHerc0139-w041"] == "native"
    assert regs["PHerc0139-w044"] == "native"
    assert regs["PHerc0139-w040"] == "native"
    assert regs["PHerc0009B-20250919125754"] == "transferred"
    assert regs["PHerc0814-20260226000000"] == "transferred"


@pytest.mark.parametrize(
    "bad_uri",
    [
        "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20260319130212-2.403um.zarr",
        "s3://vesuvius-challenge-open-data/PHerc0846A/volumes/20260319102732-2.403um.zarr",
        "s3://vesuvius-challenge-open-data/PHerc0139/segments/x/surface-volumes/2.399um-volume.zarr",
        "s3://vesuvius-challenge-open-data/PHerc0500P2/segments/x/surface-volumes/2.215um-volume.zarr",
        "s3://vesuvius-challenge-open-data/PHerc1667/segments/x/surface-volumes/1.129um-volume.zarr",
    ],
)
def test_high_res_and_non_prize_rescan_surface_volumes_are_refused(trainer, bad_uri: str) -> None:
    with pytest.raises(trainer.TrainingGuardError, match="REFUSED"):
        trainer.validate_source_guards(
            scroll="PHerc0139",
            role="positive_train",
            surface_volume_uri=bad_uri,
        )


def test_default_open_labeled_and_wave1_hardneg_manifests_pass_all_guards(trainer) -> None:
    for spec in trainer.DEFAULT_OPEN_LABELED_SEGMENTS:
        split = spec["split"]
        if split in ("train", "spatial_validation_mask"):
            trainer.validate_source_guards(
                scroll=spec["scroll"],
                role="positive_train",
                surface_volume_uri=spec["surface_volume_uri"],
                labels_uri=spec["labels_uri"],
            )
        if split in ("val", "spatial_validation_mask"):
            trainer.validate_source_guards(
                scroll=spec["scroll"],
                role="positive_val",
                surface_volume_uri=spec["surface_volume_uri"],
                labels_uri=spec["labels_uri"],
            )

    train_meshes = set()
    val_meshes = set()
    for spec in trainer.DEFAULT_WAVE1_HARD_NEGATIVES:
        role = "hard_neg_val" if spec["split"] == "val" else "hard_neg_train"
        trainer.validate_source_guards(
            scroll=spec["scroll"],
            role=role,
            surface_volume_uri=spec.get("volume_uri", ""),
            extra_texts=[spec["source_id"], spec["mesh"]],
        )
        (val_meshes if spec["split"] == "val" else train_meshes).add(spec["mesh"])
    # Mesh-disjoint hard-negative train/val split!
    assert train_meshes and val_meshes and train_meshes.isdisjoint(val_meshes)
    # Leave-scroll-out exclusion guard works
    with pytest.raises(trainer.TrainingGuardError, match="exclude-hardneg-scrolls"):
        trainer.validate_source_guards(
            scroll="PHerc1203",
            role="hard_neg_train",
            excluded_hardneg_scrolls=frozenset({"PHerc1203"}),
        )


# ------------------------------------------------------------------------------------------
# Pluggable Fast Blind Triage hard-negative mining
# ------------------------------------------------------------------------------------------


def test_load_blind_rejected_hard_negatives_filters_strictly(trainer, tmp_path: Path) -> None:
    key = {
        "pack_id": "wave_test",
        "readers": {
            "reader_a": {
                "panels": {
                    "p01": {"source_id": "win_blank_ok_9um", "category": "candidate_forward", "scroll": "PHerc0826", "mesh": "m1", "row": 0, "col": 0, "window_px": 2136},
                    "p01b": {"source_id": "win_blank_ok_8um", "category": "candidate_forward", "scroll": "PHerc0175A", "mesh": "m1b", "row": 0, "col": 0, "window_px": 2136},
                    "p02": {"source_id": "win_vote2_skip", "category": "candidate_forward", "scroll": "PHerc0826", "mesh": "m2", "row": 512, "col": 0, "window_px": 2136},
                    "p03": {"source_id": "win_promoted_skip", "category": "candidate_forward", "scroll": "PHerc0257", "mesh": "m3", "row": 0, "col": 512, "window_px": 2136},
                    "p04": {"source_id": "PHerc0846B_pos", "category": "positive_anchor", "scroll": "PHerc0846B", "mesh": "awarded", "row": 0, "col": 0, "window_px": 2136},
                }
            }
        },
    }
    verdict = {
        "pack_id": "wave_test",
        "calibrated_reader_count": 2,
        "calibrated_families": ["claude", "codex"],
        "candidates": {
            "win_blank_ok_9um": {"decision": "REJECT_EXPLORATORY", "mean_score": 0.5, "votes": [{"score": 0}, {"score": 1}]},
            "win_blank_ok_8um": {"decision": "REJECT_EXPLORATORY", "mean_score": 0.0, "votes": [{"score": 0}, {"score": 0}]},
            "win_vote2_skip": {"decision": "REJECT_EXPLORATORY", "mean_score": 1.0, "votes": [{"score": 0}, {"score": 2}]},
            "win_promoted_skip": {"decision": "PROMOTE_TO_FORMAL_CANDIDATE", "mean_score": 2.5, "votes": [{"score": 2}, {"score": 3}]},
        },
    }
    kp = tmp_path / "key.json"
    vp = tmp_path / "verdict.json"
    kp.write_text(json.dumps(key), encoding="utf-8")
    vp.write_text(json.dumps(verdict), encoding="utf-8")

    mined = trainer.load_blind_rejected_hard_negatives(kp, vp, max_allowed_vote=1)
    by_sid = {m["source_id"]: m for m in mined}
    assert sorted(by_sid) == ["win_blank_ok_8um", "win_blank_ok_9um"]
    assert by_sid["win_blank_ok_9um"]["scroll"] == "PHerc0826"
    assert by_sid["win_blank_ok_9um"]["pixel_size_um"] == pytest.approx(9.362)
    assert by_sid["win_blank_ok_9um"]["volume_uri"].endswith("20250821151701-9.362um-1.2m-113keV-masked.zarr/0")
    assert by_sid["win_blank_ok_9um"]["umbilicus_https_url"] is not None
    assert by_sid["win_blank_ok_8um"]["scroll"] == "PHerc0175A"
    assert by_sid["win_blank_ok_8um"]["pixel_size_um"] == pytest.approx(8.640)
    assert by_sid["win_blank_ok_8um"]["volume_uri"].endswith("20250521115057-8.640um-1.2m-116keV-masked.zarr/0")
    assert by_sid["win_blank_ok_8um"]["umbilicus_https_url"] is None

    # Unknown scroll raises clear TrainingGuardError instead of empty volume_uri
    with pytest.raises(trainer.TrainingGuardError, match="Unknown scroll"):
        trainer.resolve_hardneg_volume_metadata("PHerc9999")

    # Uncalibrated single-family verdict is refused
    verdict_bad = {**verdict, "calibrated_reader_count": 1, "calibrated_families": ["claude"]}
    vp_bad = tmp_path / "verdict_bad.json"
    vp_bad.write_text(json.dumps(verdict_bad), encoding="utf-8")
    with pytest.raises(trainer.TrainingGuardError, match="calibrated model families"):
        trainer.load_blind_rejected_hard_negatives(kp, vp_bad)


# ------------------------------------------------------------------------------------------
# Augmentation & z-peak snapping
# ------------------------------------------------------------------------------------------


def test_augment_training_sample_preserves_shapes_and_z_peak_snapping(trainer) -> None:
    rng = np.random.default_rng(7)
    depth, h, w = 25, 192, 192
    layers = np.arange(depth, dtype=np.float32)[:, None, None]
    # Put clear papyrus brightness peak at layer 14 (+2 from center 12)
    slab = np.clip(np.rint(100.0 + 40.0 * np.exp(-0.5 * ((layers - 14.0) / 1.5) ** 2)), 1, 255).astype(np.uint8)
    slab = np.broadcast_to(slab, (depth, h, w)).copy()
    assert trainer.compute_local_z_peak_offset(slab, max_shift=3) == 2

    ink = np.zeros((h, w), dtype=bool)
    ink[70:120, 70:120] = True
    sup = np.ones((h, w), dtype=bool)
    valid = np.ones((h, w), dtype=bool)
    cfg = trainer.AugConfig(patch_size=128, input_depth=17, scale_prob=1.0, affine_prob=1.0, z_snap_prob=1.0)
    x_p, ink_p, sup_p, val_p = trainer.augment_training_sample(
        slab, ink, sup, valid, src_pixel_um=8.64, cfg=cfg, rng=rng
    )
    assert x_p.shape == (1, 17, 128, 128) and x_p.dtype == np.float32
    assert np.isfinite(x_p).all()
    assert ink_p.shape == sup_p.shape == val_p.shape == (128, 128)
    assert ink_p.sum() > 0


# ------------------------------------------------------------------------------------------
# End-to-end synthetic PyTorch training, weight-update proof, export & villa_reader reload
# ------------------------------------------------------------------------------------------


def _tiny_villa_checkpoint(tmp_path: Path) -> Path:
    """Create a tiny valid Local3DStem2DUNet checkpoint (~20k params) for fast unit testing."""
    torch = pytest.importorskip("torch")
    from vesuvius_lab import villa_reader as vr

    # Minimal 2-stage architecture matching _build_ink_model's exact key schema
    c3d = 4
    c2d = 8
    f0, f1 = 8, 16
    k = 3
    fake_state: dict[str, Any] = {
        "depth_fusion.features.0.weight": torch.zeros(c3d, 1, 3, 3, 3),
        "network.shared_encoder.stem.convs.0.conv.weight": torch.zeros(c2d, 2 * c3d, k, k),
        "network.shared_encoder.stages.0.blocks.0.conv1.conv.weight": torch.zeros(f0, c2d, k, k),
        "network.shared_encoder.stages.1.blocks.0.conv1.conv.weight": torch.zeros(f1, f0, k, k),
        "network.shared_decoder.transpconvs.0.weight": torch.zeros(f1, f0, 2, 2),
        "network.shared_decoder.stages.0.convs.0.conv.weight": torch.zeros(f0, 2 * f0, k, k),
        "network.task_heads.ink.weight": torch.zeros(1, f0, 1, 1),
    }
    model, _arch = vr._build_ink_model(fake_state, input_depth=17)
    ckpt_path = tmp_path / "tiny_init.pth"
    payload = {
        "model": model.state_dict(),
        "config": {
            "model_type": "vesuvius_unet_3d_stem_2d",
            "crop_size": [17, 384, 384],
            "image_normalization": {"mode": "robust_mad", "percentile_lower": 1.0, "percentile_upper": 99.0},
            "mixed_precision": "fp16",
        },
        "step": 0,
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def test_smoke_training_updates_all_trainable_weights_exports_dropin_and_writes_receipt(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    from vesuvius_lab import villa_reader as vr

    # Bypass workstation C:/D: disk check in isolated tmp_path test
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})
    init_ckpt = _tiny_villa_checkpoint(tmp_path)
    out_dir = tmp_path / "runs"

    args = trainer.parse_args(
        [
            "--init-checkpoint",
            str(init_ckpt),
            "--out-dir",
            str(out_dir),
            "--run-id",
            "unit_smoke",
            "--device",
            "cpu",
            "--smoke-test",
            "--synthetic-smoke",
            "--steps",
            "2",
            "--patch-size",
            "64",
            "--lr",
            "1e-3",
            "--ema-decay",
            "0.9",
            "--seed",
            "123",
        ]
    )
    receipt = trainer.run_training(args)

    # Anti-silent-drift receipt completeness
    assert receipt["schema"] == "vesuvius_training_receipt_v1"
    assert receipt["hyperparameters"]["lr"] == 1e-3
    assert receipt["hyperparameters"]["optimizer"] == "adamw"
    assert receipt["hyperparameters"]["seed"] == 123
    assert receipt["dataset_manifest"]["holdout_guards"]["guards_passed"] is True
    assert receipt["dataset_manifest"]["holdout_guards"]["first_letters_positive_overlap_blocked"] is True
    assert len(receipt["dataset_manifest"]["manifest_sha256"]) == 64

    # Zero accidental freezing + proven weight updates
    params = receipt["model_audit"]["parameters"]
    assert params["frozen_param_count"] == 0
    assert params["trainable_param_count"] == params["total_param_count"] > 0
    proof = receipt["model_audit"]["weight_update_proof"]
    assert proof["all_trainable_updated"] is True
    assert proof["unchanged_trainable_tensors"] == []
    assert proof["total_param_delta_l2"] > 0.0

    # Exported checkpoint loads cleanly via villa_reader.load_flat_model (weights_only=True)
    exported_path = Path(receipt["model_audit"]["exported_checkpoint"]["path"])
    exported_sha = receipt["model_audit"]["exported_checkpoint"]["sha256"]
    assert exported_path.is_file()
    assert receipt["model_audit"]["exported_checkpoint"]["villa_reader_reload"]["verified"] is True
    reloaded = vr.load_flat_model(exported_path, expected_sha256=exported_sha, device="cpu")
    assert reloaded["patch"] == 384 and reloaded["depth"] == 17 and reloaded["aliases_ignored"] == 0

    # Raw un-censored post-train eval ran on synthetic val + hard-neg windows
    assert "trained" in receipt["raw_metrics"]
    assert receipt["raw_metrics"]["trained"]["hard_neg_val"]["count"] == 1
    assert "PHerc0814-synth-val" in receipt["raw_metrics"]["trained"]["labeled_val"]

    # Receipt and SHA256SUMS written cleanly to disk
    assert (out_dir / "unit_smoke" / "training_receipt.json").is_file()
    sums = json.loads((out_dir / "unit_smoke" / "SHA256SUMS.json").read_text(encoding="utf-8"))
    assert sums["final_model.pth"] == exported_sha
    assert torch.load(exported_path, map_location="cpu", weights_only=True)["step"] == 2
    assert receipt["hyperparameters"]["mixed_precision"] == "fp32"
    assert receipt["hyperparameters"]["eval_every"] == 0
    assert receipt["training_stats"]["amp_overflow_skips"] == 0


def test_amp_t4_bf16_fallback_and_fp16_gradscaler_overflow_handling(trainer) -> None:
    torch = pytest.importorskip("torch")

    # T4 (bf16 unsupported) falls back cleanly to fp16 + GradScaler; L4/A100 keeps bf16; CPU stays fp32
    assert trainer.resolve_amp_runtime("bf16", use_cuda=True, bf16_supported=False) == (True, "fp16", True)
    assert trainer.resolve_amp_runtime("bf16", use_cuda=True, bf16_supported=True) == (True, "bf16", False)
    assert trainer.resolve_amp_runtime("fp16", use_cuda=True, bf16_supported=True) == (True, "fp16", True)
    assert trainer.resolve_amp_runtime("bf16", use_cuda=False, bf16_supported=False) == (False, "fp32", False)

    # Mock FP16 GradScaler simulating overflow skip + scale backoff
    class _MockScaler:
        def __init__(self, scale: float = 1024.0) -> None:
            self._scale = scale
            self._saw_inf = False
            self.step_calls = 0

        def get_scale(self) -> float:
            return self._scale

        def unscale_(self, opt) -> None:
            self._saw_inf = any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for g in opt.param_groups
                for p in g["params"]
            )

        def step(self, opt) -> None:
            if not self._saw_inf:
                self.step_calls += 1
                opt.step()

        def update(self) -> None:
            if self._saw_inf:
                self._scale *= 0.5

    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    scaler = _MockScaler(scale=1024.0)

    # Overflow step under FP16 GradScaler: skips update cleanly instead of crashing
    p.grad = torch.tensor([float("inf"), 1.0])
    stepped, gnorm, consec = trainer.step_optimizer_with_amp(
        opt, [p], grad_clip=1.0, scaler=scaler, use_grad_scaler=True, step_idx=1, consecutive_overflows=0
    )
    assert stepped is False and not np.isfinite(gnorm) and consec == 1
    assert scaler.step_calls == 0 and scaler.get_scale() == 512.0

    # Recovery step resets consecutive_overflows and steps optimizer
    p.grad = torch.tensor([0.5, -0.5])
    stepped, gnorm, consec = trainer.step_optimizer_with_amp(
        opt, [p], grad_clip=1.0, scaler=scaler, use_grad_scaler=True, step_idx=2, consecutive_overflows=consec
    )
    assert stepped is True and np.isfinite(gnorm) and consec == 0 and scaler.step_calls == 1

    # Consecutive overflow ceiling or scale < 1.0 aborts cleanly
    p.grad = torch.tensor([float("inf"), 0.0])
    with pytest.raises(RuntimeError, match="FP16 GradScaler overflow abort"):
        trainer.step_optimizer_with_amp(
            opt, [p], grad_clip=1.0, scaler=scaler, use_grad_scaler=True, step_idx=3,
            consecutive_overflows=9, max_consecutive_overflows=10,
        )

    # Without GradScaler (bf16/fp32), non-finite grad still fails fast immediately
    p.grad = torch.tensor([float("nan"), 0.0])
    with pytest.raises(RuntimeError, match="non-finite grad_norm"):
        trainer.step_optimizer_with_amp(
            opt, [p], grad_clip=1.0, scaler=None, use_grad_scaler=False, step_idx=4, consecutive_overflows=0
        )


def test_l2sp_active_scale_and_periodic_eval_and_split_registration(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")

    # 1. Verify L2-SP is non-vanishing standard 0.5 * alpha * ||w - w_0||_2^2
    lin = torch.nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    init_p = {"weight": torch.zeros_like(lin.weight)}
    logits = torch.zeros(1, 1, 4, 4)
    y = torch.zeros(1, 4, 4, dtype=torch.bool)
    sup = torch.ones(1, 4, 4, dtype=torch.bool)
    cfg = trainer.LossConfig(dice_weight=0.0, hard_neg_weight=0.0, rev_suppression_weight=0.0, polarity_margin_weight=0.0, l2sp_weight=1e-2)
    _, parts = trainer.compute_composite_loss(logits, y, sup, model=lin, init_params=init_p, cfg=cfg)
    # 0.5 * 1e-2 * (4 * 1.0^2) = 0.02
    assert parts["loss_l2sp"] == pytest.approx(0.02, rel=1e-5)

    # 2. Verify periodic --eval-every executes mid-run eval & saves intermediate checkpoint
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})
    init_ckpt = _tiny_villa_checkpoint(tmp_path)
    out_dir = tmp_path / "runs_periodic"
    args = trainer.parse_args(
        [
            "--init-checkpoint", str(init_ckpt),
            "--out-dir", str(out_dir),
            "--run-id", "periodic_check",
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "2",
            "--eval-every", "1",
            "--batch-size", "1",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--ema-decay", "0.0",
            "--seed", "7",
        ]
    )
    receipt = trainer.run_training(args)
    assert receipt["hyperparameters"]["eval_every"] == 1
    assert len(receipt["periodic_evals"]) == 1
    assert receipt["periodic_evals"][0]["step"] == 1
    assert Path(receipt["periodic_evals"][0]["checkpoint_path"]).is_file()

    # 3. Verify spatial_validation_mask ':train'/':val' suffix resolves label_registration accurately
    reg_by_id = {spec["id"]: spec["label_registration"] for spec in trainer.DEFAULT_OPEN_LABELED_SEGMENTS}
    assert trainer._label_registration_for("PHerc0009B-20250919125754:train", reg_by_id) == "transferred"
    assert trainer._label_registration_for("PHerc0009B-20250919125754:val", reg_by_id) == "transferred"
    assert trainer._label_registration_for("PHerc0139-w035", reg_by_id) == "native"
    assert trainer._label_registration_for("PHerc0139-synth-train", reg_by_id) == "synthetic"
