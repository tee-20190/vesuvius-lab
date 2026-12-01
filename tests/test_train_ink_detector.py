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


def test_load_blind_rejected_hard_negatives_parses_explicit_polarity_and_protects_wave11_12_leads(
    trainer, tmp_path: Path
) -> None:
    """Wave-12+ key.json writes explicit meta['polarity'] ('rev'/'fwd') and protects Wave-11/12 promoted leads."""
    key = {
        "pack_id": "wave12_polarity_test",
        "readers": {
            "reader_a": {
                "panels": {
                    "p01": {
                        "source_id": "PHerc0257_rev_meta_only_r0_c0",
                        "category": "candidate_forward",
                        "scroll": "PHerc0257",
                        "mesh": "PHerc0257_rev_meta_only",
                        "row": 0,
                        "col": 0,
                        "window_px": 2136,
                        "polarity": "rev",
                        "note": "Cluster C sheet without bracket tag",
                    },
                    "p02": {
                        "source_id": "PHerc0257_fwd_meta_r0_c512",
                        "category": "candidate_forward",
                        "scroll": "PHerc0257",
                        "mesh": "PHerc0257_fwd_meta",
                        "row": 0,
                        "col": 512,
                        "window_px": 2136,
                        "polarity": "fwd",
                        "note": "Cluster B clean HN",
                    },
                    "p03": {
                        "source_id": "PHerc0257_legacy_note_r0_c0",
                        "category": "candidate_forward",
                        "scroll": "PHerc0257",
                        "mesh": "PHerc0257_legacy_note",
                        "row": 0,
                        "col": 0,
                        "window_px": 2136,
                        "note": "legacy [polarity=rev] note",
                    },
                }
            }
        },
    }
    verdict = {
        "pack_id": "wave12_polarity_test",
        "calibrated_reader_count": 2,
        "calibrated_families": ["claude", "codex"],
        "candidates": {
            "PHerc0257_rev_meta_only_r0_c0": {"decision": "REJECT_EXPLORATORY", "mean_score": 1.0, "votes": [{"score": 1}, {"score": 1}]},
            "PHerc0257_fwd_meta_r0_c512": {"decision": "REJECT_EXPLORATORY", "mean_score": 1.0, "votes": [{"score": 1}, {"score": 1}]},
            "PHerc0257_legacy_note_r0_c0": {"decision": "REJECT_EXPLORATORY", "mean_score": 1.0, "votes": [{"score": 1}, {"score": 1}]},
        },
    }
    kp = tmp_path / "key_pol.json"
    vp = tmp_path / "verdict_pol.json"
    kp.write_text(json.dumps(key), encoding="utf-8")
    vp.write_text(json.dumps(verdict), encoding="utf-8")

    mined = trainer.load_blind_rejected_hard_negatives(kp, vp, max_allowed_vote=1)
    by_sid = {m["source_id"]: m for m in mined}
    assert by_sid["PHerc0257_rev_meta_only_r0_c0"]["polarity"] == "rev"
    assert by_sid["PHerc0257_fwd_meta_r0_c512"]["polarity"] == "fwd"
    assert by_sid["PHerc0257_legacy_note_r0_c0"]["polarity"] == "rev"

    # Hardcoded protection for Wave-11 (PHerc0191_hero02) & Wave-12 Cluster A (PHerc0257_hero01, PHerc0257_sc09)
    for scroll, protected_mesh in (
        ("PHerc0191", "PHerc0191_hero02_z3904_f82_b341"),
        ("PHerc0257", "PHerc0257_hero01_z13760_f42_b268"),
        ("PHerc0257", "PHerc0257_sc09_z13760_f42_b268"),
    ):
        with pytest.raises(trainer.TrainingGuardError, match="protected lead patch"):
            trainer.validate_source_guards(
                scroll=scroll,
                role="hard_neg_train",
                extra_texts=[f"{protected_mesh}_r0_c0", protected_mesh],
            )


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


# ------------------------------------------------------------------------------------------
# Track A v2: T4 including_emulation=False, multi-pack 35-window ingestion, protected leads,
# PHerc0009B down-weighting, and periodic checkpoint preservation
# ------------------------------------------------------------------------------------------


def test_detect_native_bf16_support_checks_including_emulation_false_with_fallback(trainer) -> None:
    calls: list[dict[str, Any]] = []

    class _T4Cuda:
        def is_bf16_supported(self, *, including_emulation: bool = True) -> bool:
            calls.append({"device": "t4", "including_emulation": including_emulation})
            # PyTorch 2.14.1 on T4: True with emulation, False without emulation
            return bool(including_emulation)

    class _L4Cuda:
        def is_bf16_supported(self, *, including_emulation: bool = True) -> bool:
            calls.append({"device": "l4", "including_emulation": including_emulation})
            return True

    class _LegacyCuda:
        def is_bf16_supported(self) -> bool:
            calls.append({"device": "legacy", "including_emulation": None})
            return True

    # CPU never queries CUDA
    assert trainer.detect_native_bf16_support(False, cuda_module=_L4Cuda()) is False
    assert calls == []

    # T4: including_emulation=False returns False -> clean FP16 + GradScaler fallback
    t4_ok = trainer.detect_native_bf16_support(True, cuda_module=_T4Cuda())
    assert t4_ok is False
    assert calls[-1] == {"device": "t4", "including_emulation": False}
    assert trainer.resolve_amp_runtime("bf16", use_cuda=True, bf16_supported=t4_ok) == (True, "fp16", True)

    # L4/A100: native bf16 supported -> bf16 without GradScaler
    l4_ok = trainer.detect_native_bf16_support(True, cuda_module=_L4Cuda())
    assert l4_ok is True
    assert calls[-1] == {"device": "l4", "including_emulation": False}
    assert trainer.resolve_amp_runtime("bf16", use_cuda=True, bf16_supported=l4_ok) == (True, "bf16", False)

    # Older PyTorch without including_emulation kwarg -> TypeError fallback works cleanly
    leg_ok = trainer.detect_native_bf16_support(True, cuda_module=_LegacyCuda())
    assert leg_ok is True
    assert calls[-1] == {"device": "legacy", "including_emulation": None}


def _write_mock_blind_pack(
    directory: Path,
    pack_id: str,
    candidates: list[dict[str, Any]],
) -> tuple[Path, Path]:
    panels: dict[str, Any] = {}
    cand_verdicts: dict[str, Any] = {}
    for idx, c in enumerate(candidates, start=1):
        sid = c["source_id"]
        panels[f"p{idx:02d}"] = {
            "source_id": sid,
            "category": "candidate_forward",
            "scroll": c["scroll"],
            "mesh": c["mesh"],
            "row": c.get("row", 0),
            "col": c.get("col", 0),
            "window_px": 2136,
            "note": c.get("note", ""),
        }
        scores = c["scores"]
        families = ["claude", "codex"][: len(scores)]
        f_ge2 = [fam for fam, sc in zip(families, scores, strict=True) if sc >= 2]
        f_eq3 = [fam for fam, sc in zip(families, scores, strict=True) if sc == 3]
        cand_verdicts[sid] = {
            "votes": [
                {"reader_slot": f"reader_{i}", "model_family": fam, "score": sc}
                for i, (fam, sc) in enumerate(zip(families, scores, strict=True))
            ],
            "mean_score": float(sum(scores)) / max(len(scores), 1),
            "families_ge2": c.get("families_ge2", f_ge2),
            "families_eq3": f_eq3,
            "decision": c.get("decision", "REJECT_EXPLORATORY"),
        }
    key_doc = {"pack_id": pack_id, "readers": {"reader_a": {"panels": panels}}}
    verdict_doc = {
        "pack_id": pack_id,
        "readers": [
            {"reader_slot": "reader_a", "model_family": "claude", "calibrated": True},
            {"reader_slot": "reader_b", "model_family": "codex", "calibrated": True},
        ],
        "calibrated_reader_count": 2,
        "calibrated_families": ["claude", "codex"],
        "candidates": cand_verdicts,
    }
    kp = directory / f"{pack_id}_key.json"
    vp = directory / f"{pack_id}_verdict.json"
    kp.write_text(json.dumps(key_doc), encoding="utf-8")
    vp.write_text(json.dumps(verdict_doc), encoding="utf-8")
    return kp, vp


def test_multipack_wave146_ingestion_35_windows_disjoint_split_and_ct17_protection(
    trainer, tmp_path: Path
) -> None:
    # Wave-1: 12 windows (9 PHerc1203 across 3 meshes + 3 PHerc0813 across 2 meshes)
    w1_cands = [
        {"source_id": f"20250925165041633_w{i}", "scroll": "PHerc1203", "mesh": "auto_grown_20250925165041633", "scores": [0, 0]}
        for i in range(3)
    ] + [
        {"source_id": f"20251005231446965_w{i}", "scroll": "PHerc1203", "mesh": "auto_grown_20251005231446965", "scores": [1, 1]}
        for i in range(3)
    ] + [
        {"source_id": f"20251005230830031_w{i}", "scroll": "PHerc1203", "mesh": "auto_grown_20251005230830031", "scores": [0, 1]}
        for i in range(3)
    ] + [
        {"source_id": f"PHerc0813_z11800_f70_w{i}", "scroll": "PHerc0813", "mesh": "PHerc0813_z11800_f70", "scores": [1, 1]}
        for i in range(2)
    ] + [
        {"source_id": "PHerc0813_z6800_f70_r512_c512", "scroll": "PHerc0813", "mesh": "PHerc0813_z6800_f70", "scores": [0, 1]}
    ]

    # Wave-4: 14 PHerc0358 windows across 6 meshes
    w4_meshes = [
        ("PHerc0358_ct14_z3007_f52_b23", 3),
        ("PHerc0358_ct17_z4288_f76_b83", 3),
        ("PHerc0358_ct19_z5567_f28_b344", 1),
        ("PHerc0358_ct24_z9407_f76_b291", 3),
        ("PHerc0358_ct26_z4287_f52_b60", 1),
        ("PHerc0358_ct27_z6848_f52_b62", 3),
    ]
    w4_cands = [
        {"source_id": f"{m}_w{i}", "scroll": "PHerc0358", "mesh": m, "scores": [0, 1]}
        for m, cnt in w4_meshes
        for i in range(cnt)
    ]

    # Wave-6: 9 unanimously rejected + 2 promoted (PHerc0813_ct17, 2+2) + 3 spotlight (PHerc0826_ct17, 1+2)
    w6_cands = [
        {"source_id": f"PHerc0826_ct15_z6848_f76_b180_w{i}", "scroll": "PHerc0826", "mesh": "PHerc0826_ct15_z6848_f76_b180", "scores": [1, 1]}
        for i in range(3)
    ] + [
        {"source_id": f"PHerc0826_z6700_f35_w{i}", "scroll": "PHerc0826", "mesh": "PHerc0826_z6700_f35", "scores": [1, 1]}
        for i in range(2)
    ] + [
        {
            "source_id": f"PHerc0826_ct03_z4029_f28_b90_w{i}",
            "scroll": "PHerc0826",
            "mesh": "PHerc0826_ct03_z4029_f28_b90",
            "scores": [1, 1],
            "note": "Gate2 PASS [polarity=rev]",
        }
        for i in range(2)
    ] + [
        {
            "source_id": f"PHerc0175A_ct20_z10431_f28_b169_w{i}",
            "scroll": "PHerc0175A",
            "mesh": "PHerc0175A_ct20_z10431_f28_b169",
            "scores": [1, 1],
            "note": "Gate2 PASS [polarity=rev]",
        }
        for i in range(2)
    ] + [
        # Promoted 2+2: MUST NEVER be admitted
        {
            "source_id": f"PHerc0813_ct17_z11455_f28_b5_w{i}",
            "scroll": "PHerc0813",
            "mesh": "PHerc0813_ct17_z11455_f28_b5",
            "scores": [2, 2],
            "decision": "PROMOTE_TO_FORMAL_CANDIDATE",
        }
        for i in range(2)
    ] + [
        # Spotlight 1+2 (single reader 2, decision REJECT_EXPLORATORY): MUST NEVER be admitted
        {
            "source_id": f"PHerc0826_ct17_z12607_f28_b132_w{i}",
            "scroll": "PHerc0826",
            "mesh": "PHerc0826_ct17_z12607_f28_b132",
            "scores": [1, 2],
            "decision": "REJECT_EXPLORATORY",
        }
        for i in range(3)
    ]

    p1 = _write_mock_blind_pack(tmp_path, "wave1", w1_cands)
    p4 = _write_mock_blind_pack(tmp_path, "wave4", w4_cands)
    p6 = _write_mock_blind_pack(tmp_path, "wave6", w6_cands)

    entries, split_audit = trainer.load_multi_pack_blind_hard_negatives([p1, p4, p6])
    assert len(entries) == 35
    assert split_audit["total_windows"] == 35
    assert split_audit["total_unique_meshes"] == 15
    assert split_audit["mesh_disjoint"] is True
    assert split_audit["train_mesh_count"] == 10
    assert split_audit["val_mesh_count"] == 5
    assert set(split_audit["train_meshes"]).isdisjoint(set(split_audit["val_meshes"]))
    # Wave-1 val anchors stay anchored in val
    assert "auto_grown_20251005230830031" in split_audit["val_meshes"]
    assert "PHerc0813_z6800_f70" in split_audit["val_meshes"]
    # Neither PHerc0813_ct17 nor PHerc0826_ct17 may EVER be admitted
    all_sids = {e["source_id"] for e in entries}
    all_meshes = {e["mesh"] for e in entries}
    assert not any("PHerc0813_ct17" in s or "PHerc0826_ct17" in s for s in all_sids | all_meshes)
    # Polarity parsing preserved for [polarity=rev] Wave-6 windows
    by_sid = {e["source_id"]: e for e in entries}
    assert by_sid["PHerc0175A_ct20_z10431_f28_b169_w0"]["polarity"] == "rev"
    assert by_sid["PHerc0826_ct03_z4029_f28_b90_w0"]["polarity"] == "rev"
    assert by_sid["PHerc0826_ct15_z6848_f76_b180_w0"]["polarity"] == "fwd"

    # Explicit --exclude-patch excludes matching windows cleanly
    entries_ex, audit_ex = trainer.load_multi_pack_blind_hard_negatives(
        [p1, p4, p6], excluded_patches=["PHerc0358_ct19"]
    )
    assert len(entries_ex) == 34
    assert not any("PHerc0358_ct19" in e["source_id"] for e in entries_ex)
    assert "PHerc0358_ct19" in audit_ex["excluded_patch_patterns"]

    # Forged 0+0 verdict attempting to sneak PHerc0813_ct17 or PHerc0826_ct17 in MUST raise TrainingGuardError
    for bad_scroll, bad_mesh in (
        ("PHerc0813", "PHerc0813_ct17_z11455_f28_b5"),
        ("PHerc0826", "PHerc0826_ct17_z12607_f28_b132"),
    ):
        forged = _write_mock_blind_pack(
            tmp_path,
            f"forged_{bad_scroll}",
            [{"source_id": f"{bad_mesh}_r0_c0", "scroll": bad_scroll, "mesh": bad_mesh, "scores": [0, 0]}],
        )
        with pytest.raises(trainer.TrainingGuardError, match="protected lead patch"):
            trainer.load_blind_rejected_hard_negatives(forged[0], forged[1])

    # Attempting max_allowed_vote=2 is refused outright
    with pytest.raises(trainer.TrainingGuardError, match="max_allowed_vote"):
        trainer.load_blind_rejected_hard_negatives(p6[0], p6[1], max_allowed_vote=2)

    # Single-reader score>=2 or non-empty families_ge2 is strictly refused
    sneaky = _write_mock_blind_pack(
        tmp_path,
        "sneaky_ge2",
        [
            {"source_id": "PHerc0826_fake_ge2", "scroll": "PHerc0826", "mesh": "m_fake", "scores": [1, 1], "families_ge2": ["codex"]},
            {"source_id": "PHerc0826_one_vote", "scroll": "PHerc0826", "mesh": "m_one", "scores": [0]},
        ],
    )
    assert trainer.load_blind_rejected_hard_negatives(sneaky[0], sneaky[1]) == []

    # Non-disjoint manual hard-neg manifest is refused
    overlapping = [
        {"source_id": "a_tr", "scroll": "PHerc0358", "mesh": "same_mesh", "split": "train"},
        {"source_id": "a_va", "scroll": "PHerc0358", "mesh": "same_mesh", "split": "val"},
    ]
    with pytest.raises(trainer.TrainingGuardError, match="NOT mesh-disjoint"):
        trainer.validate_hardneg_split_disjointness(overlapping)


def test_pherc0009b_downweighting_and_rev_polarity_hardneg_flip(trainer) -> None:
    # 1. Weight parsing & normalization: PHerc0009B=0.25 vs PHerc0139=1.0 -> 20% / 80%
    w = trainer.parse_scroll_sample_weights("", pherc0009b_weight=0.25)
    probs = trainer.resolve_scroll_sample_probs(["PHerc0009B", "PHerc0139"], w)
    assert probs["PHerc0009B"] == pytest.approx(0.20)
    assert probs["PHerc0139"] == pytest.approx(0.80)

    # Conflicting --scroll-sample-weights and --pherc0009b-weight fails fast
    with pytest.raises(trainer.TrainingGuardError, match="conflicting PHerc0009B weights"):
        trainer.parse_scroll_sample_weights("PHerc0009B=0.5", pherc0009b_weight=0.25)

    # Negative weights refused
    with pytest.raises(trainer.TrainingGuardError, match=">= 0"):
        trainer.parse_scroll_sample_weights("", pherc0009b_weight=-0.1)

    # Empirical sampling respects PHerc0009B down-weighting closely
    tr_lbl, _va_lbl, _tr_hn, _va_hn = trainer.build_synthetic_smoke_data(seed=11, hw=96)
    cfg = trainer.AugConfig(patch_size=64, input_depth=17, scale_prob=0.0, affine_prob=0.0, d4_prob=0.0, z_jitter=0, z_snap_prob=0.0, photometric_prob=0.0)
    counts: dict[str, int] = {}
    rng = np.random.default_rng(2026)
    trainer.sample_labeled_batch(tr_lbl, 200, aug_cfg=cfg, rng=rng, scroll_weights=w, scroll_draw_counts=counts)
    frac_0009b = counts.get("PHerc0009B", 0) / 200.0
    assert 0.12 <= frac_0009b <= 0.28, f"Expected ~0.20 PHerc0009B share, got {frac_0009b} ({counts})"

    # 2. Polarity="rev" hard-negative window flips slab along z so firing polarity enters primary branch
    depth = 25
    ramp = (np.arange(depth, dtype=np.uint8) * 10 + 5)[:, None, None] * np.ones((1, 96, 96), dtype=np.uint8)
    valid = np.ones((96, 96), dtype=bool)
    win_fwd = trainer.HardNegWindow(
        "s_fwd", "PHerc0826", "m_fwd", "train", 9.362, 0, 0, 96, 8, ramp, valid, (0, 0), np.array([[48, 48]], dtype=np.int32), polarity="fwd"
    )
    win_rev = trainer.HardNegWindow(
        "s_rev", "PHerc0826", "m_rev", "train", 9.362, 0, 0, 96, 8, ramp, valid, (0, 0), np.array([[48, 48]], dtype=np.int32), polarity="rev"
    )
    b_fwd = trainer.sample_hardneg_batch([win_fwd], 1, aug_cfg=cfg, rng=np.random.default_rng(0))
    b_rev = trainer.sample_hardneg_batch([win_rev], 1, aug_cfg=cfg, rng=np.random.default_rng(0))
    # Depth profile of rev-polarity hard-neg is reversed relative to fwd-polarity
    assert b_fwd["image"][0, 0, -1, 32, 32] > b_fwd["image"][0, 0, 0, 32, 32]
    assert b_rev["image"][0, 0, -1, 32, 32] < b_rev["image"][0, 0, 0, 32, 32]


def test_periodic_checkpoints_save_all_intervals_including_final_with_ema_and_receipt(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})
    init_ckpt = _tiny_villa_checkpoint(tmp_path)
    out_dir = tmp_path / "runs_v2_periodic"

    args = trainer.parse_args(
        [
            "--init-checkpoint", str(init_ckpt),
            "--out-dir", str(out_dir),
            "--run-id", "v2_periodic_ema",
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "4",
            "--eval-every", "2",
            "--batch-size", "2",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--ema-decay", "0.9",
            "--pherc0009b-weight", "0.25",
            "--seed", "42",
        ]
    )
    receipt = trainer.run_training(args)
    run_dir = out_dir / "v2_periodic_ema"

    # Both step2 and step4 periodic checkpoints AND final_model.pth exist with model + ema_model
    for fname in ("checkpoint_step2.pth", "checkpoint_step4.pth", "final_model.pth"):
        p = run_dir / fname
        assert p.is_file(), f"missing {fname}"
        payload = torch.load(p, map_location="cpu", weights_only=True)
        assert "model" in payload and "ema_model" in payload

    sums = json.loads((run_dir / "SHA256SUMS.json").read_text(encoding="utf-8"))
    assert "checkpoint_step2.pth" in sums
    assert "checkpoint_step4.pth" in sums
    assert sums["checkpoint_step4.pth"] == sums["final_model.pth"]

    # Anti-silent-drift receipt logs scroll down-weighting, split audit, and protected leads
    assert receipt["hyperparameters"]["pherc0009b_weight"] == 0.25
    assert receipt["hyperparameters"]["labeled_scroll_sampling_probs"] == {"PHerc0009B": 0.2, "PHerc0139": 0.8}
    assert receipt["hyperparameters"]["native_bf16_supported"] is False
    assert [pc["step"] for pc in receipt["model_audit"]["periodic_checkpoints"]] == [2, 4]
    assert all(pc["has_ema_model"] is True for pc in receipt["model_audit"]["periodic_checkpoints"])
    assert receipt["dataset_manifest"]["hard_neg_split_audit"]["mesh_disjoint"] is True
    assert "PHerc0813_ct17" in receipt["dataset_manifest"]["holdout_guards"]["protected_lead_patch_patterns"]
    assert "PHerc0826_ct17" in receipt["dataset_manifest"]["holdout_guards"]["protected_lead_patch_patterns"]
    assert sum(receipt["training_stats"]["labeled_samples_by_scroll"].values()) == 8
    assert sum(receipt["training_stats"]["hard_neg_samples_by_scroll"].values()) == 4


def test_parse_args_accepts_full_v2_colab_training_command(trainer) -> None:
    args = trainer.parse_args(
        [
            "--init-checkpoint", "argus_v3_ik_clean",
            "--out-dir", "/content/detector_runs",
            "--run-id", "argus_hardneg_v2",
            "--hard-neg-meshes-tar", "/content/wave146_hardneg_meshes.tar.gz",
            "--blind-key", "blind_packs/wave1/key.json",
            "--blind-verdict", "blind_packs/wave1/scored_verdict.json",
            "--blind-key", "blind_packs/wave4/key.json",
            "--blind-verdict", "blind_packs/wave4/scored_verdict.json",
            "--blind-key", "blind_packs/wave6/key.json",
            "--blind-verdict", "blind_packs/wave6/scored_verdict.json",
            "--exclude-patch", "PHerc0813_ct17",
            "--exclude-patch", "PHerc0826_ct17",
            "--device", "cuda",
            "--amp", "bf16",
            "--optimizer", "adamw",
            "--lr", "5e-5",
            "--weight-decay", "1e-4",
            "--steps", "800",
            "--warmup-steps", "100",
            "--eval-every", "200",
            "--batch-size", "4",
            "--hard-neg-batch-size", "2",
            "--grad-accum", "2",
            "--patch-size", "384",
            "--ema-decay", "0.995",
            "--hard-neg-weight", "0.4",
            "--l2sp-weight", "5e-4",
            "--bce-label-smoothing", "0.15",
            "--pherc0009b-weight", "0.25",
            "--seed", "42",
            "--allow-download",
            "--compare-baselines",
        ]
    )
    assert len(args.blind_key) == 3 and len(args.blind_verdict) == 3
    assert args.exclude_patch == ["PHerc0813_ct17", "PHerc0826_ct17"]
    assert args.lr == 5e-5 and args.steps == 800 and args.eval_every == 200
    assert args.hard_neg_weight == 0.4 and args.l2sp_weight == 5e-4
    assert args.bce_label_smoothing == 0.15 and args.pherc0009b_weight == 0.25


# ------------------------------------------------------------------------------------------
# Phase 1b: Z-shift jitter augmentation, reader_v3 clean export, and GPU/CPU Pareto eval
# ------------------------------------------------------------------------------------------


def test_z_jitter_config_resolution_and_probabilistic_augmentation(trainer) -> None:
    assert trainer.resolve_z_jitter_config(None, None, 1.0) == (3, 1.0)
    assert trainer.resolve_z_jitter_config(None, 2, 0.5) == (2, 0.5)
    assert trainer.resolve_z_jitter_config(2, 2, 0.5) == (2, 0.5)
    assert trainer.resolve_z_jitter_config(0, None, 0.0) == (0, 0.0)

    with pytest.raises(trainer.TrainingGuardError, match="conflicting Z-jitter flags"):
        trainer.resolve_z_jitter_config(3, 2, 0.5)
    with pytest.raises(trainer.TrainingGuardError, match="z_jitter_max must be >= 0"):
        trainer.resolve_z_jitter_config(None, -1, 0.5)
    with pytest.raises(trainer.TrainingGuardError, match="--z-jitter-prob must lie"):
        trainer.resolve_z_jitter_config(None, 2, 1.2)
    with pytest.raises(trainer.TrainingGuardError, match="--z-jitter-prob must lie"):
        trainer.resolve_z_jitter_config(None, 2, -0.1)

    # Put a sharp bright plane strictly at layer 12 so the peak layer in the 17-layer output is (8 - z_offset)
    depth, hw = 25, 96
    yy, xx = np.indices((hw, hw))
    checker = np.where((yy + xx) % 2 == 0, 75, 95).astype(np.uint8)
    slab = np.broadcast_to(checker[None], (depth, hw, hw)).copy()
    slab[12] = 230
    ink = np.zeros((hw, hw), dtype=bool)
    sup = np.ones((hw, hw), dtype=bool)
    valid = np.ones((hw, hw), dtype=bool)

    # z_jitter_prob=0.0 keeps 100% of crops centered (peak strictly at index 8)
    cfg_zero = trainer.AugConfig(
        patch_size=64, input_depth=17, scale_prob=0.0, affine_prob=0.0, d4_prob=0.0,
        z_jitter=2, z_jitter_prob=0.0, z_snap_prob=0.0, photometric_prob=0.0,
    )
    rng0 = np.random.default_rng(1)
    for _ in range(25):
        x, _, _, _ = trainer.augment_training_sample(slab, ink, sup, valid, src_pixel_um=9.362, cfg=cfg_zero, rng=rng0)
        peak_idx = int(np.argmax(x[0].mean(axis=(1, 2))))
        assert peak_idx == 8

    # z_jitter_prob=0.5 with z_jitter=2 shifts ~50% of tiles into {-2, -1, +1, +2} and keeps ~50% centered
    cfg_half = trainer.AugConfig(
        patch_size=64, input_depth=17, scale_prob=0.0, affine_prob=0.0, d4_prob=0.0,
        z_jitter=2, z_jitter_prob=0.5, z_snap_prob=0.0, photometric_prob=0.0,
    )
    rng_half = np.random.default_rng(2026)
    offsets = []
    for _ in range(200):
        x, _, _, _ = trainer.augment_training_sample(slab, ink, sup, valid, src_pixel_um=9.362, cfg=cfg_half, rng=rng_half)
        peak_idx = int(np.argmax(x[0].mean(axis=(1, 2))))
        offsets.append(8 - peak_idx)
    assert set(offsets) <= {-2, -1, 0, 1, 2}
    shifted_frac = sum(off != 0 for off in offsets) / len(offsets)
    assert 0.35 <= shifted_frac <= 0.65, f"Expected ~0.50 shifted fraction, got {shifted_frac}"
    assert {-2, -1, 1, 2} <= set(offsets)


def test_reader_v3_export_strips_stale_upstream_config_and_logs_z_jitter(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    # Build a mock reader_v3-style checkpoint carrying bloated upstream datasets/optimizer/loss config
    base_ckpt = _tiny_villa_checkpoint(tmp_path)
    payload = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    payload["config"] = {
        **payload["config"],
        "description": "reader_v3_upstream_lineage",
        "model_config": {"backbone": "tiny_3d_stem"},
        "datasets": [{"name": "0500P2_leak", "path": "<ROOT>/data/0500P2"}],
        "optimizer": "sgd",
        "loss": {"bce_label_smoothing": 0.5},
        "out_dir": "/upstream/stale/dir",
    }
    r3_mock_path = tmp_path / "mock_reader_v3.pth"
    torch.save(payload, r3_mock_path)

    out_dir = tmp_path / "runs_r3"
    args = trainer.parse_args(
        [
            "--init-checkpoint", str(r3_mock_path),
            "--out-dir", str(out_dir),
            "--run-id", "reader_v3_unit",
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "2",
            "--eval-every", "0",
            "--batch-size", "1",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--ema-decay", "0.9",
            "--z-jitter-max", "2",
            "--z-jitter-prob", "0.5",
            "--seed", "19",
        ]
    )
    receipt = trainer.run_training(args)

    # Receipt records reader_v3 init lineage + explicit Z-jitter augmentation hyperparameters
    assert receipt["hyperparameters"]["augmentation"]["z_jitter"] == 2
    assert receipt["hyperparameters"]["augmentation"]["z_jitter_max"] == 2
    assert receipt["hyperparameters"]["augmentation"]["z_jitter_prob"] == 0.5
    assert receipt["model_audit"]["init_checkpoint_container"] == "model"
    assert receipt["model_audit"]["init_checkpoint_aliases_ignored"] == 0
    assert isinstance(receipt["model_audit"]["init_checkpoint_arch"], dict)

    # Exported checkpoint strips stale upstream datasets/optimizer/loss/out_dir and reloads EMA cleanly
    exported_path = Path(receipt["model_audit"]["exported_checkpoint"]["path"])
    exported = torch.load(exported_path, map_location="cpu", weights_only=True)
    exp_cfg = exported["config"]
    for stale_key in ("datasets", "optimizer", "loss", "out_dir"):
        assert stale_key not in exp_cfg
    assert exp_cfg["init_checkpoint_description"] == "reader_v3_upstream_lineage"
    assert exp_cfg["model_config"] == {"backbone": "tiny_3d_stem"}
    assert "vesuvius_lab_training" in exp_cfg
    reload_info = receipt["model_audit"]["exported_checkpoint"]["villa_reader_reload"]
    assert reload_info["verified"] is True
    assert reload_info["container"] == "ema_model"
    assert reload_info["aliases_ignored"] == 0


def test_parse_eval_checkpoint_specs_and_pareto_eval_only_end_to_end(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    # Validation of --eval-checkpoint parser
    with pytest.raises(trainer.TrainingGuardError, match="requires at least one"):
        trainer.parse_eval_checkpoint_specs([])
    with pytest.raises(trainer.TrainingGuardError, match="malformed"):
        trainer.parse_eval_checkpoint_specs(["no_equals_sign"])
    with pytest.raises(trainer.TrainingGuardError, match="duplicate checkpoint name"):
        trainer.parse_eval_checkpoint_specs(["m1=reader_v3", "m1=argus_v3_ik_clean"])
    with pytest.raises(trainer.TrainingGuardError, match="invalid SHA-256"):
        trainer.parse_eval_checkpoint_specs(["m1=/tmp/x.pth::not_a_sha"])

    # Create 3 tiny checkpoints (reader_v3, argus_v3_ik_clean, and an EMA step200 checkpoint)
    base_ckpt = _tiny_villa_checkpoint(tmp_path)
    base_payload = torch.load(base_ckpt, map_location="cpu", weights_only=True)

    r3_path = tmp_path / "r3.pth"
    ag_path = tmp_path / "ag.pth"
    v2_path = tmp_path / "v2_step200.pth"
    torch.save(base_payload, r3_path)

    ag_payload = {
        **base_payload,
        "model": {k: (v + 0.05 if v.is_floating_point() else v) for k, v in base_payload["model"].items()},
    }
    torch.save(ag_payload, ag_path)

    v2_payload = {
        **base_payload,
        "step": 200,
        "ema_model": {k: (v - 0.03 if v.is_floating_point() else v) for k, v in base_payload["model"].items()},
    }
    torch.save(v2_payload, v2_path)
    v2_sha = trainer._sha256_file(v2_path)

    parsed = trainer.parse_eval_checkpoint_specs([f"v2_step200={v2_path}::{v2_sha}"])
    assert parsed == [{"name": "v2_step200", "spec": str(v2_path), "expected_sha256": v2_sha}]

    # Run end-to-end --pareto-eval-only --synthetic-smoke on CPU
    out_dir = tmp_path / "pareto_runs"
    args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", str(out_dir),
            "--run-id", "pareto_unit",
            "--device", "cpu",
            "--synthetic-smoke",
            "--patch-size", "64",
            "--eval-batch-size", "2",
            "--eval-checkpoint", f"reader_v3={r3_path}",
            "--eval-checkpoint", f"argus_v3_ik_clean={ag_path}",
            "--eval-checkpoint", f"v2_step200={v2_path}::{v2_sha}",
            "--seed", "42",
        ]
    )
    report = trainer.run_pareto_eval(args)
    run_dir = out_dir / "pareto_unit"

    assert report["schema"] == "vesuvius_checkpoint_pareto_eval_v2"
    assert report["holdout_guards"]["pherc1447_touched"] is False
    assert report["holdout_guards"]["pherc0841_touched"] is False
    assert report["holdout_guards"]["censoring_disabled_report_all"] is True
    assert list(report["models"].keys()) == ["reader_v3", "argus_v3_ik_clean", "v2_step200"]
    assert report["models"]["v2_step200"]["container"] == "ema_model"
    assert report["models"]["v2_step200"]["step"] == 200
    assert report["models"]["v2_step200"]["checkpoint_sha256"] == v2_sha

    for mname in ("reader_v3", "argus_v3_ik_clean", "v2_step200"):
        md = report["models"][mname]
        assert "max_positive_rate@0.50" in md["hard_neg_val"]
        assert "wave1_subset" in md["hard_neg_val"]
        assert "wave46_subset" in md["hard_neg_val"]
        assert "stroke_preservation" in md["pherc0846b_anchor"]
        assert "vs_reader_v3_ge_0p50" in md["pherc0846b_anchor"]["stroke_preservation"]
        assert "vs_consensus_r3_and_argus_ge_0p50" in md["pherc0846b_anchor"]["stroke_preservation"]

    assert (run_dir / "checkpoint_pareto_eval.json").is_file()
    assert (run_dir / "checkpoint_pareto_eval.md").is_file()
    sums = json.loads((run_dir / "SHA256SUMS.json").read_text(encoding="utf-8"))
    assert sums["checkpoint_pareto_eval.json"] == trainer._sha256_file(run_dir / "checkpoint_pareto_eval.json")
    assert sums["checkpoint_pareto_eval.md"] == trainer._sha256_file(run_dir / "checkpoint_pareto_eval.md")

    # SHA-256 mismatch MUST fail fast with TrainingGuardError
    bad_args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", str(out_dir),
            "--run-id", "pareto_bad_sha",
            "--device", "cpu",
            "--synthetic-smoke",
            "--eval-checkpoint", f"v2_step200={v2_path}::{'0' * 64}",
        ]
    )
    with pytest.raises(trainer.TrainingGuardError, match="SHA-256 mismatch"):
        trainer.run_pareto_eval(bad_args)


def test_parse_args_accepts_phase1b_reader_v3_and_gpu_pareto_commands(trainer) -> None:
    r3_args = trainer.parse_args(
        [
            "--init-checkpoint", "reader_v3",
            "--out-dir", "/content/detector_runs",
            "--run-id", "reader_v3_hardneg_v2",
            "--hard-neg-meshes-tar", "/content/wave146_hardneg_meshes.tar.gz",
            "--blind-key", "blind_packs/wave1/key.json",
            "--blind-verdict", "blind_packs/wave1/scored_verdict.json",
            "--blind-key", "blind_packs/wave4/key.json",
            "--blind-verdict", "blind_packs/wave4/scored_verdict.json",
            "--blind-key", "blind_packs/wave6/key.json",
            "--blind-verdict", "blind_packs/wave6/scored_verdict.json",
            "--exclude-patch", "PHerc0813_ct17",
            "--exclude-patch", "PHerc0826_ct17",
            "--device", "cuda",
            "--amp", "bf16",
            "--optimizer", "adamw",
            "--lr", "5e-5",
            "--weight-decay", "1e-4",
            "--steps", "800",
            "--warmup-steps", "100",
            "--eval-every", "200",
            "--batch-size", "4",
            "--hard-neg-batch-size", "2",
            "--grad-accum", "2",
            "--patch-size", "384",
            "--ema-decay", "0.995",
            "--hard-neg-weight", "0.4",
            "--l2sp-weight", "5e-4",
            "--bce-label-smoothing", "0.15",
            "--pherc0009b-weight", "0.25",
            "--z-jitter-max", "2",
            "--z-jitter-prob", "0.5",
            "--seed", "42",
            "--allow-download",
            "--compare-baselines",
        ]
    )
    assert r3_args.init_checkpoint == "reader_v3"
    assert trainer.resolve_z_jitter_config(r3_args.z_jitter, r3_args.z_jitter_max, r3_args.z_jitter_prob) == (2, 0.5)

    pareto_args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", "/content/pareto_eval",
            "--run-id", "argus_hardneg_v2_pareto",
            "--device", "cuda",
            "--eval-batch-size", "16",
            "--save-pareto-panels",
            "--pherc0846b-mesh-tar", "/content/pherc0846b_eval_anchor.tar.gz",
            "--hard-neg-meshes-tar", "/content/wave146_hardneg_meshes.tar.gz",
            "--blind-key", "blind_packs/wave1/key.json",
            "--blind-verdict", "blind_packs/wave1/scored_verdict.json",
            "--blind-key", "blind_packs/wave4/key.json",
            "--blind-verdict", "blind_packs/wave4/scored_verdict.json",
            "--blind-key", "blind_packs/wave6/key.json",
            "--blind-verdict", "blind_packs/wave6/scored_verdict.json",
            "--exclude-patch", "PHerc0813_ct17",
            "--exclude-patch", "PHerc0826_ct17",
            "--eval-checkpoint", "reader_v3=reader_v3",
            "--eval-checkpoint", "argus_v3_ik_clean=argus_v3_ik_clean",
            "--eval-checkpoint", "v1_step500=/content/checkpoint_step500.pth::9c5302b15b552e1ccb8798581ca17050c80b28984cae005a45b46ac718d6f55c",
            "--eval-checkpoint", "v2_step200=/content/detector_runs/argus_hardneg_v2/checkpoint_step200.pth",
            "--eval-checkpoint", "v2_step400=/content/detector_runs/argus_hardneg_v2/checkpoint_step400.pth",
            "--eval-checkpoint", "v2_step600=/content/detector_runs/argus_hardneg_v2/checkpoint_step600.pth",
            "--eval-checkpoint", "v2_step800=/content/detector_runs/argus_hardneg_v2/checkpoint_step800.pth",
            "--allow-download",
        ]
    )
    assert pareto_args.pareto_eval_only is True
    assert pareto_args.eval_batch_size == 16
    assert pareto_args.save_pareto_panels is True
    assert len(trainer.parse_eval_checkpoint_specs(pareto_args.eval_checkpoint)) == 7


# ------------------------------------------------------------------------------------------
# Track A v3: Holdout Checkpoint Firewall, reader_v4, ink_8um_v8in, Brier-nnPU,
# ScanTransfer (PR #2512), Prodigle Dynamic BG BCE, and Cross-Family Product Pareto Eval
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_spec",
    [
        "paranke/vesuvius-studio-multiscroll-cpt-20261023",
        "https://huggingface.co/paranke/vesuvius-studio-multiscroll-cpt-20261023/resolve/main/model.safetensors",
        "/content/studio-softloss-20261023-ema.safetensors",
        "Prodigle/pherc0306b-ink-ahn",
        "https://huggingface.co/Prodigle/pherc0306b-ink-ahn/resolve/main/seed0/model.safetensors",
        "YoussefMoNader/ink-8um-v8in-pherc1447-loo-w062",
        "v8in:/content/ink-8um-v8in-pherc1447-loo-w062/model.safetensors",
        "/content/my_pherc0841_tuned.pth",
        "/content/my_PHerc1447_tuned.pth",
    ],
)
def test_holdout_checkpoint_firewall_refuses_contaminated_checkpoints_everywhere(
    trainer, bad_spec: str
) -> None:
    with pytest.raises(trainer.TrainingGuardError, match="holdout checkpoint firewall"):
        trainer.validate_checkpoint_firewall(bad_spec)
    with pytest.raises(trainer.TrainingGuardError, match="holdout checkpoint firewall"):
        trainer.parse_eval_checkpoint_specs([f"bad={bad_spec}"])
    with pytest.raises(trainer.TrainingGuardError, match="holdout checkpoint firewall"):
        trainer.load_init_checkpoint(
            bad_spec, data_root=None, download_dir=None, allow_download=False, device="cpu", allow_v8in=True
        )


def test_holdout_checkpoint_firewall_checks_sha256_and_loaded_config_metadata(
    trainer, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")

    # Known Studio PHerc0841-contaminated SHA-256 is refused even under an innocuous filename
    with pytest.raises(trainer.TrainingGuardError, match="holdout checkpoint firewall"):
        trainer.parse_eval_checkpoint_specs(
            ["renamed=/tmp/innocent.pth::96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90"]
        )

    # Checkpoint whose internal config references PHerc1447 is refused on load
    base = _tiny_villa_checkpoint(tmp_path)
    payload = torch.load(base, map_location="cpu", weights_only=True)
    payload["config"]["description"] = "fine-tuned on PHerc1447 w060"
    tainted = tmp_path / "sneaky_weights.pth"
    torch.save(payload, tainted)
    with pytest.raises(trainer.TrainingGuardError, match="holdout checkpoint firewall"):
        trainer.load_init_checkpoint(
            str(tainted), data_root=None, download_dir=None, allow_download=False, device="cpu"
        )

    # Verify holdout-clean pinned specs for reader_v4 & ink_8um_v8in
    assert trainer.EXTRA_CHECKPOINT_SPECS["reader_v4"]["sha256"] == (
        "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"
    )
    assert trainer.EXTRA_CHECKPOINT_SPECS["ink_8um_v8in"]["sha256"] == (
        "3b94548d7f9ba9f99bc4b0ad8cafcec6d42585c06304e1bd11e47b5d0f88c4cd"
    )
    # Using ink_8um_v8in as a Local3DStem2DUNet training init is refused clearly
    with pytest.raises(trainer.TrainingGuardError, match="ResNet3D-50 v8-in"):
        trainer.load_init_checkpoint(
            "ink_8um_v8in", data_root=None, download_dir=None, allow_download=False, device="cpu", allow_v8in=False
        )


def test_brier_nnpu_centerline_certain_blank_and_prodigle_dynamic_bg(trainer) -> None:
    torch = pytest.importorskip("torch")

    # 1. 3-px medial centerline, EDT>=16 certain-blank, and 2-6px ring negatives
    ink = np.zeros((64, 64), dtype=bool)
    ink[27:36, 12:52] = True  # 9-px thick horizontal bar
    sup = np.ones((64, 64), dtype=bool)

    cline = trainer.extract_centerline_mask(ink, width_px=3)
    assert cline.any() and (cline <= ink).all() and cline.sum() < ink.sum()

    cblank = trainer.build_certain_blank_mask(ink, sup, margin_px=16)
    assert cblank.any() and not (cblank & ink).any()
    assert not cblank[20:43, 12:52].any()  # within 16 px of ink excluded

    ring = trainer.build_ring_negative_mask(ink, sup, gap_px=2, shell_px=6)
    assert ring.any() and not (ring & ink).any() and not (ring & cblank).any()
    assert ring[24, 30] and not ring[26, 30]  # gap=2 excludes 1-px neighbor, includes 3-px ring

    # 2. No-Ascent VillaBrierNNPULoss clamps R_neg < 0 and NEVER pulls confirmed positive pixels down
    pos_m = torch.zeros(1, 32, 32)
    pos_m[:, 10:20, 10:20] = 1.0  # 100 positive pixels
    sup_m = torch.ones(1, 32, 32)
    cb_m = torch.zeros(1, 32, 32)
    cb_m[:, 0:4, 0:32] = 1.0
    # Unlabeled already near y_lo=0.25 while positives near 0.70 -> R_neg < 0 triggered!
    logits = torch.full((1, 1, 32, 32), -1.1, requires_grad=True)  # sigmoid(-1.1) ~= 0.25
    with torch.no_grad():
        logits[:, :, 10:20, 10:20] = 0.85  # sigmoid(0.85) ~= 0.70 < y_hi=0.82
    cfg_pu = trainer.LossConfig(loss_mode="brier_nnpu", brier_alpha=12.0, brier_w_blank=1.0 / 6.0)
    loss_pu, aux = trainer.compute_brier_nnpu_loss(logits, pos_m, sup_m, certain_blank_mask=cb_m, cfg=cfg_pu)
    assert aux["brier_clamped_frac"] == 1.0
    assert aux["brier_neg_risk"] < 0.0
    loss_pu.backward()
    # Gradient on positive pixels must be negative so gradient descent pushes logits UP toward y_hi=0.82
    assert float(logits.grad[:, 0, 10:20, 10:20].mean().item()) < 0.0

    # 3. Prodigle dynamic hard-negative BCE w_bg = 1 + 4*p.detach() upweights high-prob FP background pixels
    logits_dyn = torch.full((1, 1, 8, 8), -2.2, requires_grad=True)  # quiet papyrus background (p ~= 0.10)
    with torch.no_grad():
        logits_dyn[:, :, 0, 0] = 2.2   # high-confidence FP background (p ~= 0.90)
        logits_dyn[:, :, 0, 1] = -2.2  # easy quiet background (p ~= 0.10)
    y_dyn = torch.zeros(1, 8, 8)
    y_dyn[:, 4:6, 4:6] = 1.0
    m_dyn = torch.ones(1, 8, 8)
    cfg_base = trainer.LossConfig(dice_weight=0.0, hard_neg_weight=0.0, rev_suppression_weight=0.0, polarity_margin_weight=0.0, l2sp_weight=0.0, dynamic_bg_weight=0.0)
    cfg_dyn = trainer.LossConfig(dice_weight=0.0, hard_neg_weight=0.0, rev_suppression_weight=0.0, polarity_margin_weight=0.0, l2sp_weight=0.0, dynamic_bg_weight=4.0)
    loss_b, _ = trainer.compute_composite_loss(logits_dyn, y_dyn, m_dyn, cfg=cfg_base)
    loss_b.backward()
    g_fp_base = float(logits_dyn.grad[0, 0, 0, 0].abs().item())
    g_easy_base = float(logits_dyn.grad[0, 0, 0, 1].abs().item())
    logits_dyn.grad.zero_()
    loss_d, _ = trainer.compute_composite_loss(logits_dyn, y_dyn, m_dyn, cfg=cfg_dyn)
    loss_d.backward()
    g_fp_dyn = float(logits_dyn.grad[0, 0, 0, 0].abs().item())
    g_easy_dyn = float(logits_dyn.grad[0, 0, 0, 1].abs().item())
    assert g_fp_dyn > 2.5 * g_fp_base
    # Relative gradient amplification between p=0.90 FP and p=0.10 easy bg matches (1+4*p_fp)/(1+4*p_easy) ~= 3.29
    p_fp = float(torch.sigmoid(torch.tensor(2.2)).item())
    p_easy = float(torch.sigmoid(torch.tensor(-2.2)).item())
    expected_rel = (1.0 + 4.0 * p_fp) / (1.0 + 4.0 * p_easy)
    assert (g_fp_dyn / g_fp_base) / (g_easy_dyn / g_easy_base) == pytest.approx(expected_rel, rel=1e-4)


def test_scan_transfer_3d_psf_kernel_and_skip_native9_guard(trainer) -> None:
    torch = pytest.importorskip("torch")

    kernel = trainer.load_scan_transfer_kernel("builtin:pooled_to_native_pherc0814")
    assert kernel.shape == (5, 9, 9) and kernel.dtype == np.float32

    gen = torch.Generator(device="cpu").manual_seed(42)
    op = trainer.ScanTransfer(kernel, probability=1.0, noise_amplitude=0.5, device="cpu", generator=gen)
    x = torch.randn(2, 1, 17, 24, 24)
    eligible = torch.tensor([False, True])  # sample 0 = native9 (MUST be untouched), sample 1 = pooled
    out = op(x, eligible=eligible)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.equal(out[0], x[0])  # native9 bit-identical
    assert not torch.allclose(out[1], x[1])  # pooled transformed


def test_v3_hybrid_nnpu_scantransfer_training_and_cross_family_product_pareto(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    init_ckpt = _tiny_villa_checkpoint(tmp_path)
    out_dir = tmp_path / "runs_v3"
    args = trainer.parse_args(
        [
            "--init-checkpoint", str(init_ckpt),
            "--out-dir", str(out_dir),
            "--run-id", "v3_hybrid_unit",
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "2",
            "--eval-every", "0",
            "--batch-size", "2",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--ema-decay", "0.9",
            "--loss-mode", "hybrid_nnpu",
            "--dynamic-bg-weight", "4.0",
            "--ring-neg-weight", "2.0",
            "--scan-transfer-prob", "0.5",
            "--z-jitter-max", "2",
            "--z-jitter-prob", "0.5",
            "--seed", "42",
        ]
    )
    receipt = trainer.run_training(args)
    assert receipt["model_audit"]["weight_update_proof"]["all_trainable_updated"] is True
    assert receipt["hyperparameters"]["loss"]["loss_mode"] == "hybrid_nnpu"
    assert receipt["hyperparameters"]["loss"]["dynamic_bg_weight"] == 4.0
    assert receipt["hyperparameters"]["loss"]["ring_neg_weight"] == 2.0
    assert receipt["hyperparameters"]["augmentation"]["scan_transfer_prob"] == 0.5
    assert receipt["hyperparameters"]["augmentation"]["scan_transfer_skip_native"] is True
    assert "paranke/vesuvius-studio-multiscroll-cpt-20261023" in (
        receipt["dataset_manifest"]["holdout_guards"]["checkpoint_firewall_patterns"]
    )
    assert receipt["training_stats"]["scan_transfer_eligible_samples"] >= 0

    # End-to-end --pareto-eval-only with --eval-product cross-family consensus
    exported = Path(receipt["model_audit"]["exported_checkpoint"]["path"])
    pareto_args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", str(tmp_path / "pareto_v3"),
            "--run-id", "pareto_prod_unit",
            "--device", "cpu",
            "--synthetic-smoke",
            "--patch-size", "64",
            "--eval-batch-size", "2",
            "--eval-checkpoint", f"reader_v3={init_ckpt}",
            "--eval-checkpoint", f"argus_v3_ik_clean={init_ckpt}",
            "--eval-checkpoint", f"v3_trained={exported}",
            "--eval-product", "v3_trained*reader_v3",
        ]
    )
    report = trainer.run_pareto_eval(pareto_args)
    assert "v3_trained*reader_v3" in report["products"]
    prod = report["products"]["v3_trained*reader_v3"]
    assert prod["fusion"] == "geometric_mean_sqrt_pA_pB"
    assert prod["pherc0846b_anchor"]["scored_px"] > 0
    assert "stroke_preservation" in prod["pherc0846b_anchor"]
    assert prod["hard_neg_val"]["count"] == 1
    assert "prodigle/pherc0306b-ink-ahn" in report["holdout_guards"]["checkpoint_firewall_patterns"]


def test_parse_args_accepts_pareto_eval_b_and_v3_training_commands(trainer) -> None:
    pb = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", "/content/pareto_eval",
            "--run-id", "reader_v3_hardneg_v2_pareto_b",
            "--device", "cuda",
            "--eval-batch-size", "16",
            "--save-pareto-panels",
            "--pherc0846b-mesh-tar", "/content/pherc0846b_eval_anchor.tar.gz",
            "--hard-neg-meshes-tar", "/content/wave146_hardneg_meshes.tar.gz",
            "--eval-checkpoint", "reader_v3=reader_v3",
            "--eval-checkpoint", "argus_v3_ik_clean=argus_v3_ik_clean",
            "--eval-checkpoint", "reader_v4=reader_v4",
            "--eval-checkpoint", "ink_8um_v8in=ink_8um_v8in",
            "--eval-checkpoint", "argus_v2_step800=/content/checkpoint_step800.pth::5ac94eaf94955df8e39e7158946565f711eb5bd523bdc21cbbabca8d9bd088e3",
            "--eval-product", "argus_v2_step800*ink_8um_v8in",
            "--eval-product", "reader_v4*ink_8um_v8in",
            "--allow-download",
        ]
    )
    specs = trainer.parse_eval_checkpoint_specs(pb.eval_checkpoint)
    pairs = trainer.parse_eval_product_specs(pb.eval_product, {s["name"] for s in specs})
    assert len(specs) == 5
    assert pairs == [("argus_v2_step800", "ink_8um_v8in"), ("reader_v4", "ink_8um_v8in")]

    v3 = trainer.parse_args(
        [
            "--init-checkpoint", "reader_v4",
            "--out-dir", "/content/detector_runs",
            "--run-id", "reader_v4_brier_hardneg_v3",
            "--loss-mode", "hybrid_nnpu",
            "--brier-alpha", "7.0",
            "--dynamic-bg-weight", "4.0",
            "--ring-neg-weight", "2.0",
            "--scan-transfer-prob", "0.5",
            "--z-jitter-max", "2",
            "--z-jitter-prob", "0.5",
        ]
    )
    assert v3.init_checkpoint == "reader_v4"
    assert v3.loss_mode == "hybrid_nnpu"
    assert v3.dynamic_bg_weight == 4.0 and v3.ring_neg_weight == 2.0 and v3.scan_transfer_prob == 0.5


def test_resolve_v8in_batch_size_respects_l4_t4_vram_caps_and_cli_override(trainer) -> None:
    # L4 (22.03 GiB): auto-caps to 16 even when --eval-batch-size 32 is passed (avoids 22.07 GiB OOM!)
    assert trainer.resolve_v8in_batch_size(32, None, use_cuda=True, total_vram_gb=22.03) == 16
    assert trainer.resolve_v8in_batch_size(12, None, use_cuda=True, total_vram_gb=22.03) == 12
    # T4 (14.7 GiB): auto-caps to 8
    assert trainer.resolve_v8in_batch_size(32, None, use_cuda=True, total_vram_gb=14.7) == 8
    # A100/H100 (80 GiB): runs full --eval-batch-size
    assert trainer.resolve_v8in_batch_size(32, None, use_cuda=True, total_vram_gb=79.2) == 32
    assert trainer.resolve_v8in_batch_size(64, None, use_cuda=True, total_vram_gb=79.2) == 64
    # CPU: caps cleanly at <= 4
    assert trainer.resolve_v8in_batch_size(16, None, use_cuda=False) == 4
    # Explicit --v8in-batch-size override always wins (and rejects < 1)
    assert trainer.resolve_v8in_batch_size(32, 12, use_cuda=True, total_vram_gb=22.03) == 12
    with pytest.raises(trainer.TrainingGuardError, match="--v8in-batch-size"):
        trainer.resolve_v8in_batch_size(16, 0, use_cuda=True, total_vram_gb=22.03)
    parsed = trainer.parse_args(
        ["--pareto-eval-only", "--out-dir", "/tmp/p", "--eval-batch-size", "32", "--v8in-batch-size", "16", "--eval-checkpoint", "v8=ink_8um_v8in"]
    )
    assert parsed.v8in_batch_size == 16


def _write_synthetic_tifxyz(
    mesh_dir: Path,
    *,
    x0: float,
    y0: float,
    z0: float,
    gh: int = 8,
    gw: int = 8,
    stride: float = 20.0,
) -> Path:
    from vesuvius_lab import tifxyz

    mesh_dir.mkdir(parents=True, exist_ok=True)
    rr, cc = np.indices((gh, gw), dtype=np.float32)
    x_grid = np.full((gh, gw), float(x0), dtype=np.float32) + cc * 1.0
    y_grid = np.full((gh, gw), float(y0), dtype=np.float32) + rr * 1.0
    z_grid = np.full((gh, gw), float(z0), dtype=np.float32)
    tifxyz.write_float_tiff(mesh_dir / "x.tif", x_grid)
    tifxyz.write_float_tiff(mesh_dir / "y.tif", y_grid)
    tifxyz.write_float_tiff(mesh_dir / "z.tif", z_grid)
    scale = 1.0 / float(stride)
    (mesh_dir / "meta.json").write_text(
        json.dumps({"format": "tifxyz", "scale": [scale, scale], "uuid": mesh_dir.name}),
        encoding="utf-8",
    )
    return mesh_dir


def test_hardneg_3d_kdtree_exclusion_guard_refuses_wave89_violations_and_admits_safe_meshes(
    trainer, tmp_path: Path
) -> None:
    prot_dir = tmp_path / "protected"
    hn_dir = tmp_path / "hn_meshes"

    # Protected lead meshes on PHerc0826 (9.362 um), PHerc0813 (9.362 um), and PHerc0175A (8.640 um)
    _write_synthetic_tifxyz(prot_dir / "PHerc0826_ct17_nw3_hotspot_r512_r0_c0_gen175", x0=1000.0, y0=1000.0, z0=9152.0)
    _write_synthetic_tifxyz(prot_dir / "PHerc0826_sc26_z9152_f82_b20_r256_c256_gen175", x0=1040.0, y0=1000.0, z0=9152.0)
    _write_synthetic_tifxyz(prot_dir / "PHerc0813_ct17_z7500_r0_c0", x0=2000.0, y0=2000.0, z0=7500.0)
    _write_synthetic_tifxyz(prot_dir / "PHerc0175A_lead_z5000", x0=1000.0, y0=1000.0, z0=5000.0)

    # 5 exact Wave-8/9 violating HNs (< 3.0 mm at 9.362 um/vx)
    bad_specs = [
        ("hero02_bad", "PHerc0826", "PHerc0826_hero02_z9150", 1000.0, 1000.0, 9155.0),  # ~0.028 mm from ct17_nw3
        ("hero04_bad", "PHerc0826", "PHerc0826_hero04_z9145", 1040.0, 1000.0, 9164.0),  # ~0.112 mm from sc26
        ("sc27_bad", "PHerc0826", "PHerc0826_sc27_z9000", 1040.0, 1000.0, 9280.0),      # ~1.198 mm from sc26
        ("sc36_bad", "PHerc0826", "PHerc0826_sc36_z9050", 1040.0, 1000.0, 9273.0),      # ~1.133 mm from sc26
        ("sc15_0813_bad", "PHerc0813", "PHerc0813_sc15_z7500", 2000.0, 2000.0, 7632.0), # ~1.236 mm from 0813_ct17
    ]
    for sid, scroll, mesh, x0, y0, z0 in bad_specs:
        _write_synthetic_tifxyz(hn_dir / mesh, x0=x0, y0=y0, z0=z0)
        entry = {"source_id": sid, "scroll": scroll, "mesh": mesh, "split": "train", "row": 0, "col": 0, "window_px": 128}
        audit = trainer.audit_hardneg_3d_exclusion([entry], [prot_dir], min_distance_mm=3.0, hard_neg_meshes_dir=hn_dir)
        assert audit["passed"] is False, f"{mesh} should have failed < 3.0 mm guard"
        assert audit["windows"][sid]["min_distance_mm"] < 3.0
        with pytest.raises(trainer.TrainingGuardError, match="3D KD-tree exclusion guard"):
            trainer.enforce_hardneg_3d_exclusion([entry], [prot_dir], min_distance_mm=3.0, hard_neg_meshes_dir=hn_dir)

    # 4 exact safe HNs (>= 3.0 mm) + 1 disjoint-scroll HN
    safe_specs = [
        ("ct03_ok", "PHerc0826", "PHerc0826_ct03_z6500", 1000.0, 1000.0, 6852.0, 21.0),    # ~21.5 mm
        ("ct15_ok", "PHerc0826", "PHerc0826_ct15_z8200", 1000.0, 1000.0, 8277.0, 8.15),    # ~8.19 mm
        ("z6700_ok", "PHerc0826", "PHerc0826_z6700_f64_b200", 1000.0, 1000.0, 8237.0, 8.54),  # ~8.57 mm
        ("hero07_ok", "PHerc0826", "PHerc0826_hero07_z5182", 1000.0, 1000.0, 8472.0, 6.33),   # ~6.37 mm
    ]
    safe_entries = []
    for sid, scroll, mesh, x0, y0, z0, _min_exp in safe_specs:
        _write_synthetic_tifxyz(hn_dir / mesh, x0=x0, y0=y0, z0=z0)
        safe_entries.append(
            {"source_id": sid, "scroll": scroll, "mesh": mesh, "split": "train", "row": 0, "col": 0, "window_px": 128}
        )
    safe_entries.append({"source_id": "p1203_disjoint", "scroll": "PHerc1203", "mesh": "PHerc1203_b1", "split": "train"})
    audit_safe = trainer.enforce_hardneg_3d_exclusion(
        safe_entries, [prot_dir], min_distance_mm=3.0, hard_neg_meshes_dir=hn_dir
    )
    assert audit_safe["passed"] is True
    for sid, _scroll, _mesh, _x0, _y0, _z0, min_exp in safe_specs:
        assert audit_safe["windows"][sid]["min_distance_mm"] >= min_exp
        assert audit_safe["windows"][sid]["pixel_size_um"] == pytest.approx(9.362, rel=1e-4)
    assert audit_safe["windows"]["p1203_disjoint"]["note"] == "no_protected_meshes_for_scroll"

    # Scroll-specific 8.640 um spacing boundary check (345 vx = 2.981 mm -> REFUSED; 350 vx = 3.024 mm -> PASS)
    _write_synthetic_tifxyz(hn_dir / "PHerc0175A_hn_298mm", x0=1000.0, y0=1000.0, z0=5345.0)
    _write_synthetic_tifxyz(hn_dir / "PHerc0175A_hn_302mm", x0=1000.0, y0=1000.0, z0=5350.0)
    with pytest.raises(trainer.TrainingGuardError, match="2.9808 mm < 3.0 mm"):
        trainer.enforce_hardneg_3d_exclusion(
            [{"source_id": "s175_bad", "scroll": "PHerc0175A", "mesh": "PHerc0175A_hn_298mm", "split": "train"}],
            [prot_dir],
            min_distance_mm=3.0,
            hard_neg_meshes_dir=hn_dir,
        )
    ok_175 = trainer.enforce_hardneg_3d_exclusion(
        [{"source_id": "s175_ok", "scroll": "PHerc0175A", "mesh": "PHerc0175A_hn_302mm", "split": "train"}],
        [prot_dir],
        min_distance_mm=3.0,
        hard_neg_meshes_dir=hn_dir,
    )
    assert ok_175["windows"]["s175_ok"]["pixel_size_um"] == pytest.approx(8.64, rel=1e-4)
    assert ok_175["windows"]["s175_ok"]["min_distance_mm"] == pytest.approx(3.024, abs=1e-3)

    # Fail-closed checks: missing same-scroll HN mesh, empty protected dir, and sc26 pattern guard
    with pytest.raises(trainer.TrainingGuardError, match="missing_hn_mesh_for_3d_distance_check"):
        trainer.enforce_hardneg_3d_exclusion(
            [{"source_id": "ghost", "scroll": "PHerc0826", "mesh": "PHerc0826_nonexistent", "split": "train"}],
            [prot_dir],
            min_distance_mm=3.0,
            hard_neg_meshes_dir=hn_dir,
        )
    empty_prot = tmp_path / "empty_protected"
    empty_prot.mkdir()
    with pytest.raises(trainer.TrainingGuardError, match="yielded 0 valid tifxyz meshes"):
        trainer.enforce_hardneg_3d_exclusion(safe_entries, [empty_prot], hard_neg_meshes_dir=hn_dir)
    with pytest.raises(trainer.TrainingGuardError, match="protected lead patch"):
        trainer.validate_source_guards(
            scroll="PHerc0826", role="hard_neg_train", extra_texts=["PHerc0826_sc26_z9152_f82_b20_r256_c256_gen175"]
        )


def test_r4_v3_bug_a_scantransfer_fixes_native_psf_and_pooled_donor_manifest(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    # 1. All default segments carry explicit scan_type="native9"; pooled donors resolve as "pooled"
    for spec in trainer.DEFAULT_OPEN_LABELED_SEGMENTS:
        assert spec["scan_type"] == "native9"
        assert trainer.resolve_segment_scan_type(spec) == "native9"
    assert trainer.resolve_segment_scan_type({"surface_volume_uri": "s3://bucket/PHerc1667_pooled_9p6um.zarr"}) == "pooled"

    # 2. Native3DPSFBlur transforms native9 slabs cleanly and updates last_applied_count
    gen = torch.Generator(device="cpu").manual_seed(99)
    psf_op = trainer.Native3DPSFBlur(probability=1.0, max_sigma_z=0.8, max_sigma_xy=0.6, noise_amplitude=0.25, generator=gen)
    x = torch.randn(3, 1, 17, 24, 24)
    y = psf_op(x)
    assert psf_op.last_applied_count == 3
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert not torch.allclose(y, x)

    # 3. Cubic Z-resampling (order=3) succeeds and invalid order raises
    slab = np.random.default_rng(3).integers(0, 255, size=(25, 48, 48), dtype=np.uint8)
    mask = np.ones((48, 48), dtype=bool)
    slab_c, [mask_c] = trainer._resample_slab_scale(slab, [mask], 0.9, resample_z=True, order=3)
    assert slab_c.dtype == np.uint8 and mask_c.dtype == bool and slab_c.shape[0] >= 17
    with pytest.raises(trainer.TrainingGuardError, match="z_resample_order"):
        trainer._resample_slab_scale(slab, [mask], 0.9, resample_z=True, order=2)

    # 4. Pooled donor manifest loader admits clean PHerc1667/Paris4 pooled entries and refuses holdouts/2.4um
    good_manifest = tmp_path / "donors_clean.json"
    good_manifest.write_text(
        json.dumps(
            [
                {
                    "id": "PHerc1667-donor-01",
                    "scroll": "PHerc1667",
                    "pixel_size_um": 9.6,
                    "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc1667/pooled_9p6um.zarr",
                    "labels_uri": "s3://vesuvius-challenge-open-data/PHerc1667/labels",
                    "split": "train",
                }
            ]
        ),
        encoding="utf-8",
    )
    loaded_donors = trainer.load_pooled_donor_manifest(good_manifest)
    assert len(loaded_donors) == 1 and loaded_donors[0]["scan_type"] == "pooled"

    bad_manifest = tmp_path / "donors_bad.json"
    bad_manifest.write_text(
        json.dumps(
            [
                {
                    "id": "PHerc1447-leak",
                    "scroll": "PHerc1447",
                    "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc1447/pooled.zarr",
                    "labels_uri": "s3://vesuvius-challenge-open-data/PHerc1447/labels",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(trainer.TrainingGuardError):
        trainer.load_pooled_donor_manifest(bad_manifest)

    # 5. --scan-transfer-apply-all + --native-psf-blur-prob 1.0 logs non-zero eligible & applied samples in receipt
    init_ckpt = _tiny_villa_checkpoint(tmp_path)
    args = trainer.parse_args(
        [
            "--init-checkpoint", str(init_ckpt),
            "--out-dir", str(tmp_path / "runs_bug_a"),
            "--run-id", "bug_a_fix",
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "2",
            "--eval-every", "0",
            "--batch-size", "2",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--ema-decay", "0.0",
            "--skip-post-eval",
            "--scan-transfer-prob", "1.0",
            "--scan-transfer-apply-all",
            "--native-psf-blur-prob", "1.0",
            "--z-resample-order", "3",
            "--seed", "42",
        ]
    )
    receipt = trainer.run_training(args)
    assert receipt["hyperparameters"]["augmentation"]["scan_transfer_skip_native"] is False
    assert receipt["hyperparameters"]["augmentation"]["native_psf_blur_prob"] == 1.0
    assert receipt["hyperparameters"]["augmentation"]["z_resample_order"] == 3
    assert receipt["training_stats"]["scan_transfer_eligible_samples"] == 4
    assert receipt["training_stats"]["scan_transfer_applied_samples"] == 4
    assert receipt["training_stats"]["native_psf_blur_applied_samples"] == 4
    assert receipt["training_stats"]["scan_transfer_warning"] is None


def test_r4_v3_bug_b_centerline_no_bloat_and_aligned_hybrid_nnpu_loss(trainer) -> None:
    torch = pytest.importorskip("torch")

    # 1. Fixed extract_centerline_mask eliminates perimeter bloat on thick bars while keeping 1-px strokes intact
    ink = np.zeros((64, 64), dtype=bool)
    ink[27:36, 12:52] = True  # 9-px thick horizontal bar (360 px)
    cline = trainer.extract_centerline_mask(ink, width_px=3)
    assert cline.any() and (cline <= ink).all()
    assert cline.sum() <= int(0.40 * ink.sum()), f"centerline bloated to {cline.sum()}/{ink.sum()} px"
    assert not cline[27, :].any() and not cline[35, :].any()  # outer perimeter rows NOT selected
    assert cline[31, 20:44].all()  # true medial spine captured

    ink_thin = np.zeros((32, 32), dtype=bool)
    ink_thin[16, 4:28] = True  # 1-px thin stroke
    cline_thin = trainer.extract_centerline_mask(ink_thin, width_px=3)
    assert np.array_equal(cline_thin, ink_thin)

    # 2. hybrid_nnpu aligns hn/rev targets to brier_y_lo, caps pi_u <= 0.15, and targets polarity_margin to centerline
    logits_fwd = torch.full((1, 1, 32, 32), -2.0, requires_grad=True)
    logits_rev = torch.full((1, 1, 32, 32), -1.1, requires_grad=True)
    logits_hn = torch.full((1, 1, 32, 32), -1.1, requires_grad=True)
    y_thick = torch.zeros(1, 32, 32)
    y_thick[:, 8:24, 8:24] = 1.0  # 256 px thick block
    y_cline = torch.zeros(1, 32, 32)
    y_cline[:, 15:17, 10:22] = 1.0  # 24 px medial spine
    sup = torch.ones(1, 32, 32)
    hn_m = torch.ones(1, 32, 32)

    # Make centerline pass polarity margin (fwd - rev = 2.0 >= 1.5) while outer halo fails (fwd - rev = -0.9)
    with torch.no_grad():
        logits_fwd[:, :, 15:17, 10:22] = 0.9  # 0.9 - (-1.1) = 2.0 >= 1.5

    cfg = trainer.LossConfig(
        loss_mode="hybrid_nnpu",
        brier_alpha=7.0,
        brier_y_lo=0.25,
        brier_pi_u_cap=0.15,
        brier_loss_weight=3.0,
        hybrid_bce_weight=0.05,
        align_nnpu_targets=True,
        hard_neg_target=0.05,
        rev_target=0.05,
        polarity_margin_weight=0.3,
        polarity_margin=1.5,
        l2sp_weight=0.0,
    )
    loss, parts = trainer.compute_composite_loss(
        logits_fwd,
        y_thick,
        sup,
        logits_sup_rev=logits_rev,
        logits_hn_fwd=logits_hn,
        hn_valid_mask=hn_m,
        centerline_target=y_cline,
        cfg=cfg,
    )
    assert parts["eff_hard_neg_target"] == pytest.approx(0.25)
    assert parts["eff_rev_target"] == pytest.approx(0.25)
    assert parts["brier_pi_u"] <= 0.15 + 1e-6
    assert parts["brier_pi_u_raw"] >= parts["brier_pi_u"]
    assert parts["loss_pol"] == pytest.approx(0.0)  # centerline passed margin; outer halo ignored!
    loss.backward()
    assert torch.isfinite(logits_fwd.grad).all() and torch.isfinite(logits_hn.grad).all()

    # Invalid pi_u_cap raises cleanly
    with pytest.raises(trainer.TrainingGuardError, match="brier_pi_u_cap"):
        trainer.compute_brier_nnpu_loss(
            logits_fwd.detach(), y_cline, sup, cfg=trainer.LossConfig(loss_mode="brier_nnpu", brier_pi_u_cap=0.0)
        )


def test_full3d_gn_resunet_end_to_end_training_receipt_guards_and_pareto_eval(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("torch")
    from vesuvius_lab import models_3d as m3

    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    # Synthetic protected PHerc0813 mesh + safe synthetic HN mesh matching build_synthetic_smoke_data ("synth_mesh_2")
    prot_dir = tmp_path / "prot_0813"
    hn_dir = tmp_path / "hn_0813"
    _write_synthetic_tifxyz(prot_dir / "PHerc0813_ct17_z7500", x0=1000.0, y0=1000.0, z0=7500.0)
    _write_synthetic_tifxyz(hn_dir / "synth_mesh_2", x0=1000.0, y0=1000.0, z0=8200.0)  # 700 vx * 9.362 um = 6.553 mm

    # Incompatible stock 2.5D checkpoint refused for full3d_gn_resunet
    bad_args = trainer.parse_args(
        [
            "--arch", "full3d_gn_resunet",
            "--init-checkpoint", "reader_v4",
            "--out-dir", str(tmp_path / "bad_run"),
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "1",
        ]
    )
    with pytest.raises(trainer.TrainingGuardError, match="cannot initialize from 2.5D/v8in"):
        trainer.run_training(bad_args)

    # Full end-to-end scratch training of Full-3D GroupNorm ResUNet + aux fiber head + grad checkpointing + 3D guard
    out_dir = tmp_path / "runs_full3d"
    args = trainer.parse_args(
        [
            "--arch", "full3d_gn_resunet",
            "--init-checkpoint", "scratch",
            "--full3d-widths", "8,16",
            "--full3d-blocks", "1,1",
            "--grad-checkpointing",
            "--aux-fiber-weight", "0.15",
            "--out-dir", str(out_dir),
            "--run-id", "full3d_pilot_unit",
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "2",
            "--eval-every", "0",
            "--batch-size", "2",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--ema-decay", "0.9",
            "--loss-mode", "hybrid_nnpu",
            "--brier-pi-u-cap", "0.15",
            "--brier-loss-weight", "3.0",
            "--hybrid-bce-weight", "0.05",
            "--polarity-margin-weight", "0.0",
            "--exclude-hardneg-scrolls", "PHerc0826",
            "--protected-meshes-dir", str(prot_dir),
            "--hard-neg-meshes-dir", str(hn_dir),
            "--min-hardneg-distance-mm", "3.0",
            "--seed", "42",
        ]
    )
    receipt = trainer.run_training(args)
    assert receipt["model_audit"]["arch"] == "full3d_gn_resunet"
    assert receipt["model_audit"]["init_checkpoint"] == "scratch"
    assert receipt["model_audit"]["weight_update_proof"]["all_trainable_updated"] is True
    assert receipt["hyperparameters"]["arch"] == "full3d_gn_resunet"
    assert receipt["hyperparameters"]["grad_checkpointing"] is True
    assert receipt["hyperparameters"]["loss"]["aux_fiber_weight"] == 0.15
    assert receipt["hyperparameters"]["loss"]["brier_pi_u_cap"] == 0.15
    assert receipt["hyperparameters"]["loss"]["hybrid_bce_weight"] == 0.05
    assert receipt["hyperparameters"]["loss"]["l2sp_weight"] == 0.0
    assert receipt["training_history"][-1]["loss_aux_fiber"] > 0.0
    assert receipt["dataset_manifest"]["excluded_hardneg_scrolls"] == ["PHerc0826"]
    dist_audit = receipt["dataset_manifest"]["hard_neg_3d_distance_audit"]
    assert dist_audit["enabled"] is True and dist_audit["passed"] is True
    assert dist_audit["windows"]["synth_0813_va"]["min_distance_mm"] >= 6.5

    # Exported Full-3D checkpoint reloads cleanly and runs end-to-end inside --pareto-eval-only + cross-family product!
    exported = Path(receipt["model_audit"]["exported_checkpoint"]["path"])
    reloaded = m3.load_full3d_model(
        exported, expected_sha256=receipt["model_audit"]["exported_checkpoint"]["sha256"], device="cpu"
    )
    assert reloaded["family"] == "full3d_gn_resunet" and reloaded["container"] == "ema_model"

    init_25d = _tiny_villa_checkpoint(tmp_path)
    pareto_args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", str(tmp_path / "pareto_full3d"),
            "--run-id", "pareto_full3d_unit",
            "--device", "cpu",
            "--synthetic-smoke",
            "--patch-size", "64",
            "--eval-batch-size", "2",
            "--eval-checkpoint", f"reader_v3={init_25d}",
            "--eval-checkpoint", f"argus_v3_ik_clean={init_25d}",
            "--eval-checkpoint", f"full3d_pilot={exported}",
            "--eval-product", "full3d_pilot*reader_v3",
        ]
    )
    report = trainer.run_pareto_eval(pareto_args)
    assert report["models"]["full3d_pilot"]["family"] == "full3d_gn_resunet"
    assert "full3d_pilot*reader_v3" in report["products"]
    assert report["products"]["full3d_pilot*reader_v3"]["pherc0846b_anchor"]["scored_px"] > 0


def test_fast_catmull_rom_z_resampling_matches_reference_cubic_and_preserves_sharpness(trainer) -> None:
    from scipy import ndimage

    # 1. Exact constant and linear depth-profile reproduction
    z = np.arange(25, dtype=np.float32)[:, None, None]
    const_slab = np.full((25, 16, 16), 123.0, dtype=np.float32)
    lin_slab = np.broadcast_to(10.0 + 8.0 * z, (25, 16, 16)).copy()
    out_const = trainer._resample_z_catmull_rom(const_slab, 21)
    out_lin = trainer._resample_z_catmull_rom(lin_slab, 21)
    assert np.allclose(out_const, 123.0, atol=1e-4)
    expected_lin = 10.0 + 8.0 * np.linspace(0.0, 24.0, 21, dtype=np.float32)[:, None, None]
    assert np.allclose(out_lin, expected_lin, atol=1e-4)

    # 2. Close match to reference scipy cubic B-spline on smooth sheet profile & strictly sharper than linear on sharp peak
    gauss_smooth = 40.0 + 180.0 * np.exp(-0.5 * ((z - 12.0) / 2.5) ** 2)
    slab_smooth = np.broadcast_to(gauss_smooth, (25, 32, 32)).copy()
    ref_cubic = ndimage.zoom(slab_smooth, (22 / 25.0, 1.0, 1.0), order=3, mode="nearest")
    fast_cubic = trainer._resample_z_catmull_rom(slab_smooth, 22)
    assert float(np.abs(fast_cubic - ref_cubic).mean()) < 0.35

    gauss_sharp = 20.0 + 200.0 * np.exp(-0.5 * ((z - 12.0) / 1.1) ** 2)
    slab_sharp = np.broadcast_to(gauss_sharp, (25, 16, 16)).copy()
    # Resample to even depth (24) so the peak lands squarely at a half-integer sample (11.5)
    sharp_catmull = trainer._resample_z_catmull_rom(slab_sharp, 24)
    sharp_linear = ndimage.zoom(slab_sharp, (24 / 25.0, 1.0, 1.0), order=1, mode="nearest")
    assert float(sharp_catmull.max()) > float(sharp_linear.max()) + 4.0

    # 3. Full _resample_slab_scale(order=3) preserves uint8/bool types, geometry, and determinism
    rng = np.random.default_rng(7)
    slab_u8 = np.clip(np.rint(slab_smooth + rng.normal(0.0, 2.0, size=slab_smooth.shape)), 0, 255).astype(np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    s1, [m1] = trainer._resample_slab_scale(slab_u8, [mask], 0.88, resample_z=True, order=3)
    s2, [m2] = trainer._resample_slab_scale(slab_u8, [mask], 0.88, resample_z=True, order=3)
    assert s1.dtype == np.uint8 and m1.dtype == bool and s1.shape == (22, 28, 28) and m1.shape == (28, 28)
    assert np.array_equal(s1, s2) and np.array_equal(m1, m2)
    assert m1[14, 14] and not m1[0, 0]


def test_threaded_batch_sampling_and_async_prefetch_determinism_zero_vs_four_workers(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    # 1. Bit-for-bit identical sample_labeled_batch and sample_hardneg_batch across executor=None vs 4 threads
    tr_lbl, _va_lbl, tr_hn, _va_hn = trainer.build_synthetic_smoke_data(seed=13, hw=160)
    aug_cfg = trainer.AugConfig(patch_size=64, input_depth=17, z_resample_order=3)
    c_lbl_0: dict[str, int] = {}
    c_lbl_4: dict[str, int] = {}
    c_hn_0: dict[str, int] = {}
    c_hn_4: dict[str, int] = {}

    b_lbl_0 = trainer.sample_labeled_batch(
        tr_lbl, 6, aug_cfg=aug_cfg, rng=np.random.default_rng(123), scroll_draw_counts=c_lbl_0,
        compute_pu_masks=True, compute_ring_masks=True, compute_fiber_targets=True, executor=None,
    )
    b_hn_0 = trainer.sample_hardneg_batch(
        tr_hn, 4, aug_cfg=aug_cfg, rng=np.random.default_rng(456), scroll_draw_counts=c_hn_0, executor=None,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        b_lbl_4 = trainer.sample_labeled_batch(
            tr_lbl, 6, aug_cfg=aug_cfg, rng=np.random.default_rng(123), scroll_draw_counts=c_lbl_4,
            compute_pu_masks=True, compute_ring_masks=True, compute_fiber_targets=True, executor=pool,
        )
        b_hn_4 = trainer.sample_hardneg_batch(
            tr_hn, 4, aug_cfg=aug_cfg, rng=np.random.default_rng(456), scroll_draw_counts=c_hn_4, executor=pool,
        )

    assert c_lbl_0 == c_lbl_4 and c_hn_0 == c_hn_4
    for key in b_lbl_0:
        assert np.array_equal(b_lbl_0[key], b_lbl_4[key]), f"labeled batch mismatch on {key}"
    for key in b_hn_0:
        assert np.array_equal(b_hn_0[key], b_hn_4[key]), f"hardneg batch mismatch on {key}"

    # 2. End-to-end run_training determinism: --num-workers 0 vs --num-workers 4 produce identical history & weights
    def _run_with_workers(nw: int) -> dict:
        args = trainer.parse_args(
            [
                "--arch", "full3d_gn_resunet",
                "--init-checkpoint", "scratch",
                "--full3d-widths", "8,16",
                "--full3d-blocks", "1,1",
                "--aux-fiber-weight", "0.15",
                "--out-dir", str(tmp_path / f"run_nw{nw}"),
                "--run-id", f"det_nw{nw}",
                "--device", "cpu",
                "--synthetic-smoke",
                "--skip-post-eval",
                "--num-workers", str(nw),
                "--steps", "2",
                "--eval-every", "0",
                "--batch-size", "2",
                "--hard-neg-batch-size", "1",
                "--grad-accum", "2",
                "--patch-size", "64",
                "--ema-decay", "0.9",
                "--z-resample-order", "3",
                "--native-psf-blur-prob", "0.5",
                "--seed", "42",
            ]
        )
        return trainer.run_training(args)

    r0 = _run_with_workers(0)
    r4 = _run_with_workers(4)
    assert r0["hyperparameters"]["num_workers"] == 0
    assert r4["hyperparameters"]["num_workers"] == 4
    assert r0["training_history"] == r4["training_history"]
    assert r0["training_stats"]["labeled_samples_by_scroll"] == r4["training_stats"]["labeled_samples_by_scroll"]
    assert r0["training_stats"]["hard_neg_samples_by_scroll"] == r4["training_stats"]["hard_neg_samples_by_scroll"]
    assert r0["model_audit"]["weight_update_proof"] == r4["model_audit"]["weight_update_proof"]

    p0 = torch.load(r0["model_audit"]["exported_checkpoint"]["path"], map_location="cpu", weights_only=True)["model"]
    p4 = torch.load(r4["model_audit"]["exported_checkpoint"]["path"], map_location="cpu", weights_only=True)["model"]
    for k in p0:
        assert torch.allclose(p0[k], p4[k], atol=1e-6), f"weight drift between num_workers=0 and 4 on {k}"

    # 3. Negative --num-workers refused cleanly
    bad_args = trainer.parse_args(
        ["--arch", "full3d_gn_resunet", "--init-checkpoint", "scratch", "--full3d-widths", "8,16", "--full3d-blocks", "1,1", "--out-dir", str(tmp_path / "bad_nw"), "--device", "cpu", "--synthetic-smoke", "--skip-post-eval", "--steps", "1", "--num-workers", "-1"]
    )
    with pytest.raises(trainer.TrainingGuardError, match="--num-workers"):
        trainer.run_training(bad_args)


def test_pooled_isotropic_2p4_donor_guards_pooling_and_shift(trainer, tmp_path: Path) -> None:
    """Verify strict pooled 2.4->9.6 um guard boundaries, exact 4x Z mean-pooling, and non-wrapping label shift."""
    # 1. Valid non-prize pooled 2.4um donor entries (PHercParis4 & PHerc1667) pass load_pooled_donor_manifest
    valid_entries = [
        {
            "id": "PHercParis4-w00-test",
            "scroll": "PHercParis4",
            "split": "train",
            "pixel_size_um": 9.6,
            "scan_type": "pooled",
            "label_registration": "native",
            "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHercParis4/segments/20231016151002/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
            "surface_volume_level": "2",
            "z_pool_factor": 4,
            "z_target_slices": 21,
            "labels_uri": "s3://vesuvius-challenge-open-data/PHercParis4/segments/20231016151002/ink-labels/2.4um-volume-20260411134726/20260918",
            "label_level": "2",
        },
        {
            "id": "PHerc1667-w013-test",
            "scroll": "PHerc1667",
            "split": "train",
            "pixel_size_um": 9.596,
            "scan_type": "pooled",
            "label_registration": "native",
            "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc1667/segments/20240304141531-w013_20240304141531_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
            "surface_volume_level": "2",
            "z_pool_factor": 4,
            "z_target_slices": 21,
            "labels_uri": "s3://vesuvius-challenge-open-data/PHerc1667/segments/20240304141531-w013_20240304141531_flatboi/ink-labels/2.399um-volume-20251217075048/20260918",
            "label_level": "2",
        },
    ]
    manifest_ok = tmp_path / "donors_2p4_pooled_ok.json"
    manifest_ok.write_text(json.dumps(valid_entries), encoding="utf-8")
    loaded = trainer.load_pooled_donor_manifest(manifest_ok)
    assert len(loaded) == 2
    assert all(e["scan_type"] == "pooled" and e["z_pool_factor"] == 4 and e["z_target_slices"] == 21 for e in loaded)

    # 2. Invalid pooled 2.4um variants MUST be refused unconditionally
    bad_cases = [
        # Protected anchor PHerc0343P
        {**valid_entries[0], "id": "bad-0343p", "scroll": "PHerc0343P", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0343P/segments/x/surface-volumes/2.4um.zarr"},
        # Sealed holdout PHerc1447
        {**valid_entries[0], "id": "bad-1447", "scroll": "PHerc1447", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc1447/segments/x/surface-volumes/2.4um.zarr"},
        # Reserved holdout PHerc0841
        {**valid_entries[0], "id": "bad-0841", "scroll": "PHerc0841", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0841/segments/x/surface-volumes/2.4um.zarr"},
        # Awarded / unseen anchor PHerc0846A/B
        {**valid_entries[0], "id": "bad-0846a", "scroll": "PHerc0846A", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0846A/segments/x/surface-volumes/2.4um.zarr"},
        {**valid_entries[0], "id": "bad-0846b", "scroll": "PHerc0846B", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0846B/segments/x/surface-volumes/2.4um.zarr"},
        # First Letters eligible scroll PHerc1203 (plus rescan volume ID!)
        {**valid_entries[0], "id": "bad-1203", "scroll": "PHerc1203", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc1203/volumes/20260319130212-2.403um.zarr"},
        # Grand Prize eligible scroll PHerc0211
        {**valid_entries[0], "id": "bad-0211", "scroll": "PHerc0211", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHerc0211/segments/x/surface-volumes/2.4um.zarr"},
        # Never-poolable 1.129um or 2.215um even on PHercParis4/PHerc1667
        {**valid_entries[0], "id": "bad-1p1um", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHercParis4/segments/x/surface-volumes/1.129um-0.23m-78keV.zarr"},
        {**valid_entries[0], "id": "bad-2p2um", "surface_volume_uri": "s3://vesuvius-challenge-open-data/PHercParis4/segments/x/surface-volumes/2.215um-0.4m-111keV.zarr"},
        # Raw level-0 or level-1 2.4um refused
        {**valid_entries[0], "id": "bad-lv0", "surface_volume_level": "0"},
        {**valid_entries[0], "id": "bad-lv1", "surface_volume_level": "1"},
        # Missing 4x Z pooling refused
        {**valid_entries[0], "id": "bad-z1", "z_pool_factor": 1},
        # Wrong scan_type="native9" refused
        {**valid_entries[0], "id": "bad-nat9", "scan_type": "native9"},
        # Wrong pixel_size_um (unpooled 2.4) refused
        {**valid_entries[0], "id": "bad-um", "pixel_size_um": 2.4},
        # Out-of-bounds label_shift_yx refused
        {**valid_entries[0], "id": "bad-shift", "label_shift_yx": [40, 0]},
    ]
    for idx, bad in enumerate(bad_cases):
        p = tmp_path / f"bad_{idx}.json"
        p.write_text(json.dumps([bad]), encoding="utf-8")
        with pytest.raises(trainer.TrainingGuardError):
            trainer.load_pooled_donor_manifest(p)

    # 3. Strip-chunked 4x Z mean-pooling matches exact villa reference (float32 mean + half-to-even rint)
    rng = np.random.default_rng(7)
    sv_raw = rng.integers(10, 240, size=(109, 56, 64), dtype=np.uint8)
    sup = np.zeros((56, 64), dtype=bool)
    sup[24:36, 20:44] = True
    pooled = trainer._read_and_pool_surface_crop(
        sv_raw,
        r0=0,
        r1=56,
        c0=0,
        c1=64,
        z_pool_factor=4,
        z_target_slices=21,
        sup_crop=sup,
        pad=8,
        row_strip=12,
    )
    assert pooled.shape == (21, 56, 64) and pooled.dtype == np.uint8
    # Reference villa level2-zmean4-21slice-v1: z_start = (109 - 84)//2 = 12
    ref = np.clip(
        np.rint(sv_raw[12:96].reshape(21, 4, 56, 64).astype(np.float32).mean(axis=1)),
        0.0,
        255.0,
    ).astype(np.uint8)
    # Must match bit-for-bit everywhere inside the supervised halo (rows 16..44, cols 12..52)
    assert np.array_equal(pooled[:, 16:44, 12:52], ref[:, 16:44, 12:52])
    # Strip 0 (rows 0..11) and far columns (0..11, 52..63) lie > pad=8 outside sup -> skipped (left at 0)
    assert int(pooled[:, :12, :].max()) == 0
    assert int(pooled[:, :, :12].max()) == 0
    assert int(pooled[:, :, 52:].max()) == 0

    # 4. Non-wrapping _shift_mask_2d shifts up-left by (-8, -7) cleanly without wrap-around
    m = np.zeros((32, 32), dtype=bool)
    m[15, 14] = True
    m[2, 2] = True  # shifted off-canvas -> must drop to False (never wrap to bottom-right!)
    shifted = trainer._shift_mask_2d(m, -8, -7)
    assert bool(shifted[7, 7]) is True
    assert int(shifted.sum()) == 1
    assert np.array_equal(trainer._shift_mask_2d(m, 0, 0), m)


def test_dinovol_full3d_synthetic_smoke_lora_4class_firewall_and_pareto_eval(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    """Verify --arch dinovol_full3d E2E smoke training (frozen ViT + LoRA + 4-class fiber head), firewall, & Pareto eval."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    # 1. Contaminated v3 DinoVol backbones MUST be refused by train_ink_detector's firewall
    for bad_dino in (
        "scrollprize/dinovol_ps8_9.6um_101626",
        "scrollprize/dinovol_8um_ps192_102126",
        "scrollprize/g256_compassrope_qknorm_step_781000",
        "scrollprize/dinov2_ps8",
    ):
        with pytest.raises(trainer.TrainingGuardError, match="REFUSED DinoVol backbone"):
            trainer.validate_checkpoint_firewall(bad_dino)

    bad_args = trainer.parse_args(
        [
            "--arch", "dinovol_full3d",
            "--init-checkpoint", "scratch",
            "--dinovol-backbone", "scrollprize/dinovol_ps8_9.6um_101626",
            "--out-dir", str(tmp_path / "bad_dino_run"),
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "1",
        ]
    )
    with pytest.raises(trainer.TrainingGuardError, match="REFUSED DinoVol backbone"):
        trainer.run_training(bad_args)

    # 2. Full 2-step offline smoke training with frozen DinoVol + LoRA + 4-class fiber_ink_4class head
    out_dir = tmp_path / "dinovol_smoke"
    args = trainer.parse_args(
        [
            "--arch", "dinovol_full3d",
            "--init-checkpoint", "scratch",
            "--dinovol-backbone", "mock",
            "--dinovol-freeze",
            "--dinovol-lora-rank", "4",
            "--dinovol-lora-alpha", "8.0",
            "--dinovol-lora-blocks", "1",
            "--dinovol-fusion-dim", "16",
            "--full3d-widths", "8,16",
            "--full3d-blocks", "1,1",
            "--aux-fiber-weight", "0.15",
            "--aux-fiber-mode", "fiber_ink_4class",
            "--out-dir", str(out_dir),
            "--run-id", "dinovol_smoke_lora4",
            "--device", "cpu",
            "--synthetic-smoke",
            "--smoke-test",
            "--steps", "2",
            "--batch-size", "2",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--lr", "5e-2",
            "--warmup-steps", "0",
            "--ema-decay", "0.9",
            "--seed", "42",
        ]
    )
    receipt = trainer.run_training(args)
    assert receipt["hyperparameters"]["arch"] == "dinovol_full3d"
    assert receipt["hyperparameters"]["aux_fiber_mode"] == "fiber_ink_4class"
    assert receipt["hyperparameters"]["aux_fiber_channels"] == 4
    assert receipt["hyperparameters"]["dinovol"]["lora_rank"] == 4
    assert receipt["hyperparameters"]["dinovol"]["freeze_backbone"] is True
    assert receipt["model_audit"]["parameters"]["frozen_param_count"] > 0
    assert receipt["model_audit"]["parameters"]["trainable_param_count"] > 0
    assert receipt["model_audit"]["weight_update_proof"]["all_trainable_updated"] is True
    assert receipt["training_history"][-1]["loss_aux_fiber"] > 0.0
    assert "dinovol_ps8_9.6um_101626" in receipt["dataset_manifest"]["holdout_guards"]["checkpoint_firewall_patterns"]

    ckpt_path = Path(receipt["model_audit"]["exported_checkpoint"]["path"])
    ckpt_sha = receipt["model_audit"]["exported_checkpoint"]["sha256"]
    assert ckpt_path.is_file()

    # Verify exported checkpoint reloads cleanly and runs in --pareto-eval-only mode
    pareto_args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", str(tmp_path / "dinovol_pareto"),
            "--run-id", "dinovol_pareto_smoke",
            "--device", "cpu",
            "--synthetic-smoke",
            "--patch-size", "64",
            "--eval-batch-size", "2",
            "--eval-checkpoint", f"dinovol_smoke={ckpt_path}::{ckpt_sha}",
        ]
    )
    pareto_rep = trainer.run_pareto_eval(pareto_args)
    assert "dinovol_smoke" in pareto_rep["models"]
    assert pareto_rep["models"]["dinovol_smoke"]["family"] == "dinovol_full3d"
    assert "dinovol_ps8_9.6um_101626" in pareto_rep["holdout_guards"]["checkpoint_firewall_patterns"]

    # 3. Verify Blackwell 95 GB production launch command parses cleanly via parse_args
    prod_args = trainer.parse_args(
        [
            "--arch", "dinovol_full3d",
            "--init-checkpoint", "scratch",
            "--dinovol-backbone", "dinovol_v2_ps8_paris4",
            "--dinovol-freeze",
            "--dinovol-lora-rank", "8",
            "--dinovol-lora-alpha", "16.0",
            "--dinovol-lora-blocks", "6",
            "--dinovol-fusion-dim", "256",
            "--full3d-widths", "32,64,128,256,384",
            "--full3d-blocks", "2,2,3,4,3",
            "--grad-checkpointing",
            "--aux-fiber-weight", "0.15",
            "--aux-fiber-mode", "fiber_ink_4class",
            "--train-manifest", "/content/multiscroll_native_shiftfixed_v2.json",
            "--pooled-donor-manifest", "/content/multiscroll_clean_donors_v2.json",
            "--scroll-sample-weights", "PHerc0139=1.0,PHerc1667=0.85,PHercParis4=0.70,PHerc0009B=0.35",
            "--out-dir", "/content/detector_runs",
            "--run-id", "dinovol_full3d_v1_multiscroll",
            "--device", "cuda",
            "--amp", "bf16",
            "--batch-size", "8",
            "--hard-neg-batch-size", "4",
            "--grad-accum", "2",
            "--patch-size", "128",
            "--steps", "5000",
            "--eval-every", "1000",
            "--lr", "2e-4",
            "--allow-download",
        ]
    )
    assert prod_args.arch == "dinovol_full3d"
    assert prod_args.dinovol_backbone == "dinovol_v2_ps8_paris4"
    assert prod_args.dinovol_freeze is True
    assert prod_args.dinovol_lora_rank == 8
    assert prod_args.aux_fiber_mode == "fiber_ink_4class"
    assert torch.isfinite(torch.tensor(prod_args.lr))


def test_v8in_input_scaling_and_21_to_24_z_resampling(trainer) -> None:
    """Verify v8in_clip200 normalization, 21->24 center-preserving Z resampling, and min_z=24 scaling."""
    # 1. 25-slice native stack -> exact [0, 200] / 255.0 clipping without MAD z-scoring
    rng = np.random.default_rng(7)
    slab_25 = np.full((25, 96, 96), 240, dtype=np.uint8)
    slab_25[:, 16:80, 16:80] = 100
    ink = np.zeros((96, 96), dtype=bool)
    ink[32:64, 32:64] = True
    sup = np.ones((96, 96), dtype=bool)
    valid = np.ones((96, 96), dtype=bool)

    cfg = trainer.AugConfig(
        patch_size=64,
        input_depth=24,
        scale_prob=0.0,
        affine_prob=0.0,
        d4_prob=0.0,
        z_jitter=0,
        z_jitter_prob=0.0,
        z_snap_prob=0.0,
        photometric_prob=0.0,
        norm_mode="v8in_clip200",
    )
    x25, ink25, sup25, val25 = trainer.augment_training_sample(
        slab_25, ink, sup, valid, src_pixel_um=9.362, cfg=cfg, rng=rng
    )
    assert x25.shape == (1, 24, 64, 64) and x25.dtype == np.float32
    assert float(x25.min()) >= 0.0
    assert float(x25.max()) <= (200.0 / 255.0) + 1e-6
    # Center crop [16:80, 16:80] had intensity 100 -> exact 100/255.0
    assert np.allclose(x25, 100.0 / 255.0, atol=1e-6)
    assert ink25.shape == (64, 64) and sup25.shape == (64, 64) and val25.shape == (64, 64)

    # Values > 200 clip strictly to 200/255.0 (matching diverse_models.predict_v8in)
    slab_hi = np.full((25, 64, 64), 255, dtype=np.uint8)
    x_hi, _, _, _ = trainer.augment_training_sample(
        slab_hi,
        np.zeros((64, 64), dtype=bool),
        np.ones((64, 64), dtype=bool),
        np.ones((64, 64), dtype=bool),
        src_pixel_um=8.0,
        cfg=cfg,
        rng=rng,
    )
    assert np.allclose(x_hi, 200.0 / 255.0, atol=1e-6)

    # 2. 21-slice pooled 9.6 um donor stack -> center-preserving 21->24 Z resampling (cubic & linear)
    slab_21 = np.zeros((21, 96, 96), dtype=np.uint8)
    slab_21[10, :, :] = 180  # exact center layer of 21-slice stack
    for z_ord in (1, 3):
        cfg_z = trainer.AugConfig(
            patch_size=64,
            input_depth=24,
            scale_prob=0.0,
            affine_prob=0.0,
            d4_prob=0.0,
            z_jitter=0,
            z_jitter_prob=0.0,
            z_snap_prob=0.0,
            photometric_prob=0.0,
            z_resample_order=z_ord,
            norm_mode="v8in_clip200",
        )
        x21, _, _, _ = trainer.augment_training_sample(
            slab_21, ink, sup, valid, src_pixel_um=9.6, cfg=cfg_z, rng=rng
        )
        assert x21.shape == (1, 24, 64, 64)
        z_profile = x21[0, :, 32, 32]
        # Peak energy stays strictly centered on layers 11 & 12 (symmetric center of 24)
        assert int(np.argmax(z_profile)) in (11, 12)
        assert np.allclose(z_profile, z_profile[::-1], atol=1e-5)
        assert float(z_profile.min()) >= 0.0 and float(z_profile.max()) <= (200.0 / 255.0) + 1e-6

    # 3. _resample_slab_scale respects min_z=24 even when scale_factor < 1.0
    rs_slab, _ = trainer._resample_slab_scale(
        slab_25, [ink, sup, valid], scale_factor=0.75, resample_z=True, order=3, min_z=24
    )
    assert rs_slab.shape[0] >= 24


def test_v8in_freeze_bn_stats_export_reload_and_guards(trainer, tmp_path: Path) -> None:
    """Verify ResNet3D-50 BN-stat freeze (56 layers), InstanceNorm3d preserved, checkpoint parity, & guards."""
    torch = pytest.importorskip("torch")
    dm = trainer.dm

    model = dm._build_v8in_module()
    trainer.set_v8in_grad_checkpointing(model, True)
    assert (model.in_depth, model.tile_size, model.input_upsample_depth, model.input_upsample_hw, model.clip_max) == (
        24,
        64,
        96,
        256,
        200,
    )
    # Shrink upsample depth only for fast CPU step verification (preserves exact (B, 1, 64, 64) output & all 56 BNs)
    model.input_upsample_depth = 4
    model.train()
    n_bn = trainer.freeze_batchnorm_stats(model)
    assert n_bn == 56
    assert model.normalization.training is True  # InstanceNorm3d remains active

    # Snapshot all BN running stats + all trainable parameters
    bn_types = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d, torch.nn.SyncBatchNorm)
    bn_before: dict[str, tuple[Any, Any, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, bn_types):
            assert mod.training is False
            bn_before[name] = (
                mod.running_mean.detach().clone(),
                mod.running_var.detach().clone(),
                mod.num_batches_tracked.detach().clone(),
            )
    assert len(bn_before) == 56
    init_params = {k: p.detach().float().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    torch.manual_seed(123)
    for _ in range(2):
        x = torch.rand(1, 1, 24, 64, 64) * (200.0 / 255.0)
        y = torch.randint(0, 2, (1, 1, 64, 64), dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        assert tuple(logits.shape) == (1, 1, 64, 64)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        opt.step()

    # Running stats across all 56 BN layers MUST be bit-for-bit frozen
    for name, mod in model.named_modules():
        if isinstance(mod, bn_types):
            rm0, rv0, nbt0 = bn_before[name]
            assert torch.equal(mod.running_mean, rm0), f"running_mean drifted on {name}"
            assert torch.equal(mod.running_var, rv0), f"running_var drifted on {name}"
            assert torch.equal(mod.num_batches_tracked, nbt0), f"num_batches_tracked drifted on {name}"

    # Every trainable tensor (conv, InstanceNorm3d affine, BN affine, decoder) MUST update
    proof = trainer.compute_weight_update_proof(model, init_params)
    assert proof["all_trainable_updated"] is True, f"unchanged: {proof['unchanged_trainable_tensors'][:5]}"

    # Export with EMA (including int64 num_batches_tracked buffers) and verify reload parity + SHA tamper check
    ema_state = {
        k: (v.detach().float().clone() * 0.9 if v.is_floating_point() else v.detach().clone())
        for k, v in model.state_dict().items()
    }
    ckpt_path = tmp_path / "v8in_test.pth"
    exp = trainer.export_v8in_checkpoint(
        model,
        ckpt_path,
        step=2,
        training_meta={"run_id": "unit_v8in"},
        ema_state=ema_state,
        verify_reload=True,
    )
    assert exp["v8in_reload"]["verified"] is True
    assert exp["v8in_reload"]["container"] == "ema_model"

    reloaded = trainer.load_v8in_checkpoint(ckpt_path, device="cpu", trainable=False, expected_sha256=exp["sha256"])
    reloaded.input_upsample_depth = 4
    assert reloaded.backbone.bn1.num_batches_tracked.dtype == torch.int64
    model_ema = dm._build_v8in_module()
    model_ema.load_state_dict(ema_state, strict=True)
    model_ema.eval()
    model_ema.input_upsample_depth = 4
    probe = torch.rand(1, 1, 24, 64, 64) * (200.0 / 255.0)
    with torch.inference_mode():
        assert torch.allclose(reloaded(probe), model_ema(probe), atol=1e-6)

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        trainer.load_v8in_checkpoint(ckpt_path, device="cpu", expected_sha256="0" * 64)

    # Firewall and CLI guards for resnet3d50_v8in
    with pytest.raises(trainer.TrainingGuardError, match="REFUSED"):
        trainer.validate_checkpoint_firewall("ink-8um-v8in-pherc1447-loo-w062")

    with pytest.raises(trainer.TrainingGuardError, match="requires --patch-size 64"):
        trainer.run_training(
            trainer.parse_args(
                [
                    "--arch", "resnet3d50_v8in",
                    "--init-checkpoint", "scratch",
                    "--patch-size", "128",
                    "--out-dir", str(tmp_path / "bad_patch"),
                    "--device", "cpu",
                    "--synthetic-smoke",
                    "--steps", "1",
                ]
            )
        )

    with pytest.raises(trainer.TrainingGuardError, match="restricted to --synthetic-smoke"):
        trainer.run_training(
            trainer.parse_args(
                [
                    "--arch", "resnet3d50_v8in",
                    "--init-checkpoint", "scratch",
                    "--patch-size", "64",
                    "--out-dir", str(tmp_path / "bad_scratch"),
                    "--device", "cpu",
                    "--steps", "1",
                ]
            )
        )

    with pytest.raises(trainer.TrainingGuardError, match="pass --arch resnet3d50_v8in"):
        trainer.load_init_checkpoint(
            str(ckpt_path),
            data_root=None,
            download_dir=tmp_path,
            allow_download=False,
            device="cpu",
            allow_v8in=False,
        )

    with pytest.raises(trainer.TrainingGuardError, match="--aux-fiber-weight > 0 requires"):
        trainer.run_training(
            trainer.parse_args(
                [
                    "--arch", "resnet3d50_v8in",
                    "--init-checkpoint", "scratch",
                    "--patch-size", "64",
                    "--aux-fiber-weight", "0.1",
                    "--out-dir", str(tmp_path / "bad_aux"),
                    "--device", "cpu",
                    "--synthetic-smoke",
                    "--steps", "1",
                ]
            )
        )
    ckpt_path.unlink(missing_ok=True)


def test_v8in_e2e_synthetic_training_periodic_bn_freeze_and_pareto_product(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    """Verify full E2E resnet3d50_v8in training (2 steps, periodic eval, EMA, ScanTransfer) + cross-family product."""
    torch = pytest.importorskip("torch")
    dm = trainer.dm
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    # Keep exact 83.3M ResNet3D-50 & (64,64) output while reducing CPU trilinear Z upsample 96->4 for fast CI
    orig_build = dm._build_v8in_module

    def _fast_cpu_v8in():
        m = orig_build()
        m.input_upsample_depth = 4
        return m

    orig_v8_det = trainer.sb.v8in_detector

    def _fast_cpu_v8_det(name, model, *, stride, batch_size, context_px, blend_norm="weight"):
        return orig_v8_det(name, model, stride=64, batch_size=batch_size, context_px=context_px, blend_norm=blend_norm)

    monkeypatch.setattr(dm, "_build_v8in_module", _fast_cpu_v8in)
    monkeypatch.setattr(trainer.sb, "v8in_detector", _fast_cpu_v8_det)

    # 1. Full 2-step E2E training with periodic eval at step 1, frozen BN stats, EMA, w_bg, ScanTransfer
    out_dir = tmp_path / "v8in_e2e"
    args = trainer.parse_args(
        [
            "--arch", "resnet3d50_v8in",
            "--init-checkpoint", "scratch",
            "--freeze-bn-stats",
            "--grad-checkpointing",
            "--out-dir", str(out_dir),
            "--run-id", "v8in_hardneg_smoke",
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "2",
            "--eval-every", "1",
            "--batch-size", "1",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--lr", "2e-3",
            "--warmup-steps", "0",
            "--ema-decay", "0.9",
            "--dynamic-bg-weight", "4.0",
            "--scan-transfer-prob", "1.0",
            "--scan-transfer-apply-all",
            "--seed", "42",
        ]
    )
    receipt = trainer.run_training(args)
    assert receipt["hyperparameters"]["arch"] == "resnet3d50_v8in"
    assert receipt["hyperparameters"]["freeze_bn_stats"] is True
    assert receipt["hyperparameters"]["bn_layers_frozen_count"] == 56
    assert receipt["hyperparameters"]["input_norm_mode"] == "v8in_clip200"
    assert receipt["hyperparameters"]["input_depth"] == 24
    assert receipt["model_audit"]["weight_update_proof"]["all_trainable_updated"] is True
    assert receipt["training_stats"]["scan_transfer_applied_samples"] > 0
    assert len(receipt["periodic_evals"]) == 1
    assert len(receipt["model_audit"]["periodic_checkpoints"]) == 2

    v8_ckpt = Path(receipt["model_audit"]["exported_checkpoint"]["path"])
    v8_sha = receipt["model_audit"]["exported_checkpoint"]["sha256"]
    assert v8_ckpt.is_file()

    # 2. Export a tiny Full-3D reference model and run --pareto-eval-only with cross-family --eval-product
    f3d_cfg = trainer.m3.Full3DResUNetConfig.from_dict(
        {"input_depth": 17, "widths": (8, 16), "blocks_per_stage": (1, 1), "aux_fiber_channels": 0}
    )
    f3d_model = trainer.m3.build_full3d_gn_resunet(f3d_cfg)
    f3d_ckpt = tmp_path / "ref_full3d.pth"
    f3d_exp = trainer.m3.export_full3d_checkpoint(
        f3d_model, f3d_ckpt, step=1, patch_size=64, training_meta={"run_id": "ref"}, verify_reload=False
    )

    pareto_args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", str(tmp_path / "v8in_pareto"),
            "--run-id", "v8in_pareto_smoke",
            "--device", "cpu",
            "--synthetic-smoke",
            "--patch-size", "64",
            "--eval-batch-size", "2",
            "--v8in-batch-size", "2",
            "--eval-checkpoint", f"ref_3d={f3d_ckpt}::{f3d_exp['sha256']}",
            "--eval-checkpoint", f"v8in_smoke={v8_ckpt}::{v8_sha}",
            "--eval-product", "ref_3d*v8in_smoke",
        ]
    )
    pareto_rep = trainer.run_pareto_eval(pareto_args)
    assert pareto_rep["models"]["v8in_smoke"]["family"] == "v8in"
    assert pareto_rep["models"]["v8in_smoke"]["container"] == "ema_model"
    assert "ref_3d*v8in_smoke" in pareto_rep["products"]
    prod = pareto_rep["products"]["ref_3d*v8in_smoke"]
    assert prod["fusion"] == "geometric_mean_sqrt_pA_pB"
    assert prod["pherc0846b_anchor"]["scored_px"] > 0
    assert prod["hard_neg_val"]["count"] > 0
    for pth in out_dir.rglob("*.pth"):
        pth.unlink(missing_ok=True)
    f3d_ckpt.unlink(missing_ok=True)

    # 3. Verify Blackwell 95 GB v8in_hardneg_v1 production launch command parses cleanly
    prod_args = trainer.parse_args(
        [
            "--arch", "resnet3d50_v8in",
            "--init-checkpoint", "ink_8um_v8in",
            "--freeze-bn-stats",
            "--grad-checkpointing",
            "--train-manifest", "/content/multiscroll_native_shiftfixed_v2.json",
            "--pooled-donor-manifest", "/content/multiscroll_clean_donors_v2.json",
            "--scroll-sample-weights", "PHerc0139=1.0,PHerc1667=0.85,PHercParis4=0.70,PHerc0009B=0.35",
            "--out-dir", "/content/detector_runs",
            "--cache-dir", "/content/detector_runs/train_cache_v2",
            "--run-id", "v8in_hardneg_v1_multiscroll",
            "--device", "cuda",
            "--amp", "bf16",
            "--batch-size", "4",
            "--hard-neg-batch-size", "2",
            "--grad-accum", "4",
            "--patch-size", "64",
            "--steps", "1000",
            "--warmup-steps", "80",
            "--eval-every", "250",
            "--optimizer", "adamw",
            "--lr", "2e-5",
            "--min-lr-ratio", "0.10",
            "--weight-decay", "1e-5",
            "--ema-decay", "0.995",
            "--loss-mode", "bce_dice",
            "--bce-label-smoothing", "0.15",
            "--dice-weight", "0.5",
            "--dynamic-bg-weight", "4.0",
            "--ring-neg-weight", "1.5",
            "--hard-neg-weight", "0.8",
            "--hard-neg-ohem-frac", "0.15",
            "--hard-neg-target", "0.05",
            "--rev-suppression-weight", "0.4",
            "--rev-target", "0.05",
            "--polarity-margin-weight", "0.3",
            "--polarity-margin", "1.5",
            "--l2sp-weight", "1e-4",
            "--scan-transfer-prob", "0.50",
            "--native-psf-blur-prob", "0.25",
            "--z-resample-order", "3",
            "--z-jitter-max", "1",
            "--z-jitter-prob", "0.5",
            "--z-snap-prob", "0.20",
            "--allow-download",
        ]
    )
    assert prod_args.arch == "resnet3d50_v8in"
    assert prod_args.init_checkpoint == "ink_8um_v8in"
    assert prod_args.freeze_bn_stats is True
    assert prod_args.patch_size == 64
    assert torch.isfinite(torch.tensor(prod_args.lr))


def test_pos_boundary_ignore_mask_wide_and_thin_strokes(trainer) -> None:
    """Verify --pos-boundary-ignore-px strips 12px bloom shell on wide strokes without erasing thin strokes."""
    h, w = 160, 160
    ink = np.zeros((h, w), dtype=bool)
    sup = np.ones((h, w), dtype=bool)
    # 1. Wide 64x64 stroke (half-width = 32 > 12 -> outer 12px + inner 12px ignored, ~40x40 core preserved)
    ink[20:84, 20:84] = True
    # 2. Thin 6px stroke (half-width = 3 <= 12 -> NEVER eroded away!)
    ink[115:121, 20:90] = True
    # 3. Hairline 2px stroke (half-width = 1 <= 12 -> 100% preserved!)
    ink[140:142, 20:90] = True

    eff = trainer.apply_pos_boundary_ignore_mask(ink, sup, ignore_px=12)
    # Wide stroke: deep center (52, 52) kept; inner boundary edge (24, 52) ignored; outer bloom ring (14, 52) ignored; far blank (2, 2) kept
    assert bool(eff[52, 52]) is True
    assert bool(eff[24, 52]) is False
    assert bool(eff[14, 52]) is False
    assert bool(eff[2, 2]) is True
    wide_core_px = int((eff & ink)[20:84, 20:84].sum())
    assert 1200 < wide_core_px < 2000  # ~40x40 = 1600 px core

    # Thin strokes MUST NOT be erased!
    thin_core_px = int((eff & ink)[115:121, 20:90].sum())
    hair_core_px = int((eff & ink)[140:142, 20:90].sum())
    assert thin_core_px >= 100
    assert hair_core_px == int(ink[140:142, 20:90].sum())


def test_canonical_z_peak_offset_and_shift_alignment(trainer) -> None:
    """Verify label-free VC3D canonical Z alignment (target_offset=-2, applied shift clamped to [-2,+2])."""
    rng = np.random.default_rng(123)
    valid = np.ones((64, 64), dtype=bool)
    # Default target_offset=-2 preserves pretrained v8in (pk_off=-2 -> shift=0), gently centers -3/-4 (-1/-2),
    # pulls misaligned 0/+2 back toward -2 (+2 clamped), and never truncates >2 slices on Z=21!
    expected_map = {
        -4: -2,  # Paris4-like (clamped to -2; never clips 4 recto slices on Z=21)
        -3: -1,  # 0009B-like
        -2: 0,   # 0139/0814/1667 canonical VC3D recto convention (exact 0 shift!)
        -1: 1,
        0: 2,    # misaligned center peak -> shifted +2 to target -2
        2: 2,    # extreme +2 peak -> clamped at +2
    }
    for true_pk_off, exp_shift in expected_map.items():
        st = rng.normal(70.0, 2.0, size=(25, 64, 64)).astype(np.float32)
        pk = 12 + true_pk_off
        st[pk - 1] += 25.0
        st[pk] += 55.0
        st[pk + 1] += 25.0
        st_u8 = np.clip(np.rint(st), 0, 255).astype(np.uint8)
        est = trainer.compute_canonical_z_peak_offset(st_u8, valid, target_offset=-2, max_applied_shift=2)
        assert est == exp_shift
        if abs(true_pk_off - (-2)) <= 2:
            aligned = trainer.shift_stack_z_canonical(st_u8, est)
            assert trainer.compute_canonical_z_peak_offset(aligned, valid, target_offset=-2, max_applied_shift=2) == 0

    # Also verify Z=21 pooled donor with pk_off=-4 only shifts -2 (preserves top 19 slices intact)
    st21 = rng.normal(70.0, 2.0, size=(21, 64, 64)).astype(np.float32)
    pk21 = (21 // 2) - 4  # idx 6
    st21[pk21 - 1] += 25.0
    st21[pk21] += 55.0
    st21[pk21 + 1] += 25.0
    st21_u8 = np.clip(np.rint(st21), 0, 255).astype(np.uint8)
    assert trainer.compute_canonical_z_peak_offset(st21_u8, valid) == -2


def test_pcgrad_projection_math_and_v8in_scroll_norm_sd_floor(trainer) -> None:
    """Verify exact Q4 PCGrad orthogonal projection + hn_budget cap, scale invariance, & scroll-norm sd_floor."""
    torch = pytest.importorskip("torch")

    # 1. Conflicting gradients: g_pos=[3, 0], g_neg=[-4, 3] -> g_neg_perp=[0, 3], capped at 0.35*3 = 1.05
    p1 = torch.nn.Parameter(torch.zeros(2))
    gp = [torch.tensor([3.0, 0.0])]
    gn = [torch.tensor([-4.0, 3.0])]
    st = trainer.project_conflicting_negative_gradients([p1], gp, gn, hn_budget=0.35)
    assert st["projected"] is True
    assert st["budget_clipped"] is True
    assert abs(st["cos_before"] - (-0.8)) < 1e-6
    assert st["cos_after"] == 0.0
    assert torch.allclose(p1.grad, torch.tensor([3.0, 1.05]), atol=1e-5)

    # 2. Scale invariance (simulating FP16 GradScaler factor s=1024)
    p_sc = torch.nn.Parameter(torch.zeros(2))
    trainer.project_conflicting_negative_gradients([p_sc], [gp[0] * 1024.0], [gn[0] * 1024.0], hn_budget=0.35)
    assert torch.allclose(p_sc.grad / 1024.0, p1.grad, atol=1e-4)

    # 3. Aligned gradients under budget remain untouched
    p2 = torch.nn.Parameter(torch.zeros(2))
    st2 = trainer.project_conflicting_negative_gradients(
        [p2], [torch.tensor([3.0, 0.0])], [torch.tensor([0.6, 0.0])], hn_budget=0.35
    )
    assert st2["projected"] is False
    assert st2["budget_clipped"] is False
    assert torch.allclose(p2.grad, torch.tensor([3.6, 0.0]), atol=1e-6)

    # 4. Non-invasive set_v8in_scroll_norm preserves 100% of state_dict keys & enforces sd_floor=0.12
    v8 = trainer.dm._build_v8in_module().float().eval()
    orig_keys = list(v8.state_dict().keys())
    with torch.no_grad():
        v8.normalization.weight.fill_(1.0)
        v8.normalization.bias.fill_(0.0)
    trainer.set_v8in_scroll_norm(v8, True, sd_floor=0.12)
    assert list(v8.state_dict().keys()) == orig_keys

    x = torch.full((2, 1, 4, 8, 8), 0.40, dtype=torch.float32)
    x[0, :, :, :4, :] = 0.52  # tile std ~0.06
    # Low scroll ref_std=0.08 MUST clamp to sd_floor=0.12; high ref_std=0.20 stays 0.20
    ref_mu = torch.tensor([0.40, 0.30])
    ref_sd = torch.tensor([0.08, 0.20])
    with trainer.v8in_scroll_norm_context(v8, ref_mu, ref_sd):
        y = v8.normalization(x)
    exp0 = (x[0] - 0.40) / 0.12
    exp1 = (x[1] - 0.30) / 0.20
    assert torch.allclose(y[0], exp0, atol=1e-5)
    assert torch.allclose(y[1], exp1, atol=1e-5)


def test_v8in_q4_canon_v2_e2e_smoke_reload_and_cli_parse(trainer, tmp_path: Path, monkeypatch) -> None:
    """E2E synthetic CPU smoke verifying all 5 v8in_q4_canon_v2 flags, reload persistence, & Pareto eval."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})

    orig_build = trainer.dm._build_v8in_module

    def _fast_build_v8in():
        m = orig_build()
        m.input_upsample_depth = 4
        return m

    seen_strides: list[int] = []
    orig_v8_det = trainer.sb.v8in_detector

    def _spy_v8_det(name, model, *, stride, batch_size, context_px, blend_norm="weight"):
        seen_strides.append(int(stride))
        return orig_v8_det(name, model, stride=64, batch_size=batch_size, context_px=context_px, blend_norm=blend_norm)

    monkeypatch.setattr(trainer.dm, "_build_v8in_module", _fast_build_v8in)
    monkeypatch.setattr(trainer.sb, "v8in_detector", _spy_v8_det)

    out_dir = tmp_path / "v8in_q4_smoke"
    args = trainer.parse_args(
        [
            "--arch", "resnet3d50_v8in",
            "--init-checkpoint", "scratch",
            "--freeze-bn-stats",
            "--grad-checkpointing",
            "--pos-boundary-ignore-px", "12",
            "--grad-project-hn",
            "--grad-hn-budget", "0.35",
            "--v8in-scroll-norm",
            "--v8in-scroll-norm-sd-floor", "0.12",
            "--canonical-z-center",
            "--v8in-eval-stride", "42",
            "--out-dir", str(out_dir),
            "--run-id", "v8in_q4_canon_smoke",
            "--device", "cpu",
            "--amp", "off",
            "--synthetic-smoke",
            "--smoke-test",
            "--steps", "2",
            "--eval-every", "1",
            "--log-every", "1",
            "--batch-size", "1",
            "--hard-neg-batch-size", "1",
            "--grad-accum", "1",
            "--patch-size", "64",
            "--lr", "2e-3",
            "--warmup-steps", "0",
            "--ema-decay", "0.9",
            "--hard-neg-weight", "0.8",
            "--rev-suppression-weight", "0.4",
            "--polarity-margin-weight", "0.15",
            "--z-resample-order", "3",
        ]
    )
    receipt = trainer.run_training(args)
    hp = receipt["hyperparameters"]
    assert hp["pos_boundary_ignore_px"] == 12
    assert hp["grad_project_hn"] is True
    assert hp["grad_hn_budget"] == 0.35
    assert hp["v8in_scroll_norm"] is True
    assert hp["v8in_scroll_norm_sd_floor"] == 0.12
    assert hp["canonical_z_center"] is True
    assert hp["v8in_eval_stride"] == 42
    assert hp["bn_layers_frozen_count"] == 56
    assert receipt["model_audit"]["weight_update_proof"]["all_trainable_updated"] is True
    gp_sum = receipt["training_stats"]["grad_projection_summary"]
    assert gp_sum["enabled"] is True and gp_sum["steps_measured"] == 2
    assert len(receipt["training_stats"]["canonical_z_offsets"]) > 0
    assert len(receipt["training_stats"]["v8in_scroll_norm_stats"]) > 0

    v8_ckpt = Path(receipt["model_audit"]["exported_checkpoint"]["path"])
    v8_sha = receipt["model_audit"]["exported_checkpoint"]["sha256"]
    reloaded = trainer.load_init_checkpoint(
        str(v8_ckpt),
        data_root=None,
        download_dir=None,
        allow_download=False,
        device="cpu",
        allow_v8in=True,
    )
    assert reloaded["v8in_scroll_norm"] is True
    assert reloaded["v8in_scroll_norm_sd_floor"] == 0.12
    assert reloaded["canonical_z_center"] is True
    assert reloaded["canonical_z_target_offset"] == -2
    assert reloaded["stride"] == 21  # exact stride=21 preserved by default for Pareto eval!
    assert getattr(reloaded["model"], "_v8in_scroll_norm_enabled", False) is True

    # Run --pareto-eval-only on exported v8in_q4_canon checkpoint (verifying auto-restored preprocessing!)
    pareto_args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--out-dir", str(tmp_path / "v8in_q4_pareto"),
            "--run-id", "v8in_q4_pareto_smoke",
            "--device", "cpu",
            "--synthetic-smoke",
            "--patch-size", "64",
            "--eval-batch-size", "2",
            "--v8in-batch-size", "2",
            "--eval-checkpoint", f"v8in_q4={v8_ckpt}::{v8_sha}",
        ]
    )
    p_rep = trainer.run_pareto_eval(pareto_args)
    assert p_rep["models"]["v8in_q4"]["v8in_scroll_norm"] is True
    assert p_rep["models"]["v8in_q4"]["canonical_z_center"] is True
    assert p_rep["models"]["v8in_q4"]["stride"] == 21
    assert 42 in seen_strides and 21 in seen_strides
    for pth in out_dir.rglob("*.pth"):
        pth.unlink(missing_ok=True)

    # Verify non-v8in arch cleanly refuses --v8in-scroll-norm
    bad_args = trainer.parse_args(
        [
            "--arch", "full3d_gn_resunet",
            "--init-checkpoint", "scratch",
            "--v8in-scroll-norm",
            "--out-dir", str(tmp_path / "bad_sn"),
            "--device", "cpu",
            "--synthetic-smoke",
            "--smoke-test",
            "--steps", "1",
            "--patch-size", "64",
        ]
    )
    with pytest.raises(trainer.TrainingGuardError, match="v8in-scroll-norm"):
        trainer.run_training(bad_args)
    assert torch.isfinite(torch.tensor(hp["grad_hn_budget"]))


def test_build_protected_core_alt_context_preserves_core_bit_for_bit(trainer) -> None:
    torch = pytest.importorskip("torch")

    x_sup = torch.randn(2, 1, 17, 96, 96)
    x_donor = torch.randn(2, 1, 17, 96, 96) + 5.0
    x_alt = trainer.build_protected_core_alt_context(x_sup, x_donor, core_size=32, feather_px=8)
    # Exact bit-for-bit equality inside central [32:64, 32:64] core
    assert bool(torch.equal(x_sup[..., 32:64, 32:64], x_alt[..., 32:64, 32:64]))
    # Outside core + feather (distance >= 8, i.e. indices 0..23 and 72..95) strictly matches x_donor
    assert torch.allclose(x_alt[..., :24, :], x_donor[..., :24, :], atol=1e-6)
    assert torch.allclose(x_alt[..., 72:, :], x_donor[..., 72:, :], atol=1e-6)
    # Identity control reproduces x_sup bit-for-bit everywhere
    x_id = trainer.build_protected_core_alt_context(x_sup, x_sup, core_size=32, feather_px=8)
    assert torch.allclose(x_id, x_sup, atol=1e-6)
    assert bool(torch.equal(x_id[..., 32:64, 32:64], x_sup[..., 32:64, 32:64]))


def test_coupled_h1_warm_villa_unet_and_scratch_synthetic_smoke_and_pareto(
    trainer, tmp_path: Path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")

    monkeypatch.setattr(trainer.storage, "check_disk_guards", lambda cfg: {"ok": True})
    init_ckpt = _tiny_villa_checkpoint(tmp_path)
    out_dir = tmp_path / "coupled_h1_runs"

    # 1. Warm-start from villa_unet + PCGrad + differential LR + canonical-Z + grad checkpointing + causal probe
    args = trainer.parse_args(
        [
            "--arch", "coupled_h1",
            "--init-checkpoint", str(init_ckpt),
            "--out-dir", str(out_dir),
            "--run-id", "coupled_h1_warm_smoke",
            "--device", "cpu",
            "--synthetic-smoke",
            "--smoke-test",
            "--steps", "2",
            "--warmup-steps", "0",
            "--eval-every", "1",
            "--batch-size", "2",
            "--hard-neg-batch-size", "2",
            "--grad-accum", "1",
            "--patch-size", "96",
            "--h1-core-size", "32",
            "--h1-local-widths", "8,12,16",
            "--h1-feather-px", "8",
            "--lr", "5e-5",
            "--h1-lr-local", "3e-4",
            "--grad-project-hn",
            "--grad-hn-budget", "0.60",
            "--pos-boundary-ignore-px", "4",
            "--canonical-z-center",
            "--canonical-z-target-offset", "-2",
            "--grad-checkpointing",
            "--ema-decay", "0.9",
            "--seed", "42",
        ]
    )
    receipt = trainer.run_training(args)
    hp = receipt["hyperparameters"]
    assert hp["arch"] == "coupled_h1"
    assert hp["coupled_h1"]["core_size"] == 32
    assert hp["coupled_h1"]["local_widths"] == [8, 12, 16]
    assert hp["coupled_h1"]["lr_context"] == pytest.approx(5e-5)
    assert hp["coupled_h1"]["lr_local"] == pytest.approx(3e-4)
    assert hp["coupled_h1"]["warm_context_only_l2sp"] is True
    assert hp["coupled_h1"]["context_kind"] == "villa_unet"
    assert receipt["model_audit"]["weight_update_proof"]["all_trainable_updated"] is True
    assert receipt["training_stats"]["grad_projection_summary"]["steps_measured"] == 2

    eval_comp = json.loads((out_dir / "coupled_h1_warm_smoke" / "eval_comparison.json").read_text(encoding="utf-8"))
    tr_eval = eval_comp["trained"]
    assert "coupled_h1_branch_diagnostics" in tr_eval
    assert "local_macro_auc" in tr_eval["coupled_h1_branch_diagnostics"]
    assert "context_macro_auc" in tr_eval["coupled_h1_branch_diagnostics"]
    assert "pooled_error_corr_rho" in tr_eval["coupled_h1_branch_diagnostics"]
    probe = tr_eval["blank_surround_causal_probe"]
    assert probe["supported"] is True
    assert probe["identity_control_max_abs_diff"] is not None
    assert probe["identity_control_max_abs_diff"] < 1e-5

    # 2. Reload exported coupled_h1 checkpoint in --pareto-eval-only --run-causal-probe alongside baseline villa_unet
    h1_ckpt = Path(receipt["model_audit"]["exported_checkpoint"]["path"])
    h1_sha = receipt["model_audit"]["exported_checkpoint"]["sha256"]
    pareto_args = trainer.parse_args(
        [
            "--pareto-eval-only",
            "--run-causal-probe",
            "--h1-core-size", "32",
            "--h1-feather-px", "8",
            "--out-dir", str(tmp_path / "h1_pareto"),
            "--run-id", "h1_pareto_smoke",
            "--device", "cpu",
            "--synthetic-smoke",
            "--patch-size", "96",
            "--eval-batch-size", "2",
            "--eval-checkpoint", f"base_unet={init_ckpt}",
            "--eval-checkpoint", f"h1_warm={h1_ckpt}::{h1_sha}",
        ]
    )
    p_rep = trainer.run_pareto_eval(pareto_args)
    assert p_rep["models"]["h1_warm"]["family"] == "coupled_h1"
    assert p_rep["models"]["h1_warm"]["canonical_z_center"] is True
    assert p_rep["models"]["h1_warm"]["coupled_h1_branch_diagnostics"] is not None
    assert p_rep["models"]["h1_warm"]["blank_surround_causal_probe"]["supported"] is True
    assert p_rep["models"]["base_unet"]["blank_surround_causal_probe"]["supported"] is True
    assert p_rep["models"]["base_unet"]["blank_surround_causal_probe"]["identity_control_max_abs_diff"] < 1e-5

    # 3. Scratch decoupled ablation smoke
    scratch_args = trainer.parse_args(
        [
            "--arch", "coupled_h1",
            "--init-checkpoint", "scratch",
            "--h1-decouple-branches",
            "--h1-skip-causal-probe",
            "--out-dir", str(tmp_path / "h1_scratch"),
            "--run-id", "h1_scratch_smoke",
            "--device", "cpu",
            "--synthetic-smoke",
            "--smoke-test",
            "--steps", "1",
            "--batch-size", "2",
            "--hard-neg-batch-size", "2",
            "--patch-size", "64",
            "--h1-core-size", "32",
            "--h1-local-widths", "8,12,16",
            "--h1-feather-px", "4",
        ]
    )
    s_rec = trainer.run_training(scratch_args)
    assert s_rec["hyperparameters"]["coupled_h1"]["context_kind"] == "scratch_context1"
    assert s_rec["hyperparameters"]["coupled_h1"]["decouple_branches"] is True
    assert s_rec["model_audit"]["weight_update_proof"]["all_trainable_updated"] is True

    # 4. Guard check: --aux-fiber-weight > 0 refused on coupled_h1
    bad_aux = trainer.parse_args(
        [
            "--arch", "coupled_h1",
            "--init-checkpoint", "scratch",
            "--aux-fiber-weight", "0.5",
            "--out-dir", str(tmp_path / "bad_aux"),
            "--device", "cpu",
            "--synthetic-smoke",
            "--steps", "1",
        ]
    )
    with pytest.raises(trainer.TrainingGuardError, match="aux-fiber-weight"):
        trainer.run_training(bad_aux)
    assert torch.isfinite(torch.tensor(hp["grad_hn_budget"]))





