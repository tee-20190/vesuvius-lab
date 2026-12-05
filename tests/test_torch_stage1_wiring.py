"""Stage-1 paired-face wiring: checkpoint reload, gradient audit, receipt fields and the old pilot job's routing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_stage1_trainer as st1

HAS_TORCH = importlib.util.find_spec("torch") is not None
JOBS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline"


def _load_job(file_name: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, JOBS_DIR / file_name)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_cfg() -> st1.Stage1PairedFaceConfig:
    return st1.Stage1PairedFaceConfig(
        widths=(16, 24, 32, 48, 64),
        use_grad_checkpoint=False,
        crop_size_train=32,
        crop_size_infer=32,
        core_size_infer=32,
        stride_infer=32,
        grad_accum_steps=2,
        max_updates=2,
        blank_surround_prob=0.0,
    )


@pytest.fixture(scope="module")
def trained_tiny(tmp_path_factory):
    """Two CPU updates of a small PairedFaceStudent3D on the job's synthetic bank (shared by the tests below)."""
    if not HAS_TORCH:
        pytest.skip("torch required")
    root = tmp_path_factory.mktemp("stage1_wiring")
    job = _load_job("job_stage1_paired_face.py", "job_stage1_paired_face_wiring")
    bank_dir = job._build_synthetic_dry_bank(root)
    _, tr_bank, tr_recs, _, _, _, _ = job._load_bank_splits(bank_dir)
    res = st1.train_stage1_paired_face(
        cfg=_tiny_cfg(),
        train_bank=tr_bank,
        train_records=tr_recs,
        out_dir=root / "checkpoints",
        firewall=fw.HoldoutFirewall(),
        device="cpu",
        n_updates_override=2,
        eval_parents=frozenset({"PHerc0139"}),
    )
    probe = np.ascontiguousarray(tr_bank[0]["ct"][:32, :32, :32], dtype=np.float32)
    return {"root": root, "res": res, "probe": probe}


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_every_saved_checkpoint_reloads_to_identical_predictions(trained_tiny) -> None:
    res, probe = trained_tiny["res"], trained_tiny["probe"]
    ckpts = res["receipt"]["checkpoints"]
    for variant in ("raw_final", "ema", "soup"):
        rt = st1.verify_checkpoint_round_trip(
            res["model"],
            res["state_dicts"][variant],
            Path(ckpts[variant]["path"]),
            probe,
            expected_sha256=ckpts[variant]["sha256"],
        )
        assert rt["passed"] is True, rt
        assert rt["max_abs_diff"] == 0.0
        assert rt["variant"] == variant
        assert {"ink", "logit_plus", "logit_minus", "mid_sheet_logit", "axis_xyz"} <= set(
            rt["per_output_max_abs_diff"]
        )

    model, meta = st1.load_stage1_paired_face_checkpoint(Path(ckpts["ema"]["path"]))
    assert meta["schema"] == st1.STAGE1_CHECKPOINT_SCHEMA
    assert meta["model_kwargs"]["widths"] == [16, 24, 32, 48, 64]
    assert model.training is False

    # Negative control: the check must fail when the weights differ (EMA decay is 0.5 after 2 updates).
    rt_bad = st1.verify_checkpoint_round_trip(
        res["model"], res["state_dicts"]["raw_final"], Path(ckpts["ema"]["path"]), probe
    )
    assert rt_bad["passed"] is False and rt_bad["max_abs_diff"] > 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_loader_reads_older_checkpoints_and_refuses_bad_ones(trained_tiny, tmp_path: Path) -> None:
    import torch

    res, probe = trained_tiny["res"], trained_tiny["probe"]
    src = Path(res["receipt"]["checkpoints"]["soup"]["path"])
    ckpt = torch.load(src, map_location="cpu", weights_only=True)

    # Checkpoints written before this change carry only `config` (no schema, no model_kwargs).
    legacy = {k: v for k, v in ckpt.items() if k not in ("schema", "model_kwargs", "step")}
    legacy_path = tmp_path / "legacy_soup.pth"
    torch.save(legacy, legacy_path)
    rt = st1.verify_checkpoint_round_trip(
        res["model"], res["state_dicts"]["soup"], legacy_path, probe
    )
    assert rt["passed"] is True and rt["max_abs_diff"] == 0.0

    with pytest.raises(ValueError, match="SHA-256"):
        st1.load_stage1_paired_face_checkpoint(src, expected_sha256="0" * 64)

    wrong_arch = dict(ckpt)
    wrong_arch["model_kwargs"] = {**ckpt["model_kwargs"], "widths": [16, 24, 32, 48, 72]}
    wrong_path = tmp_path / "wrong_arch.pth"
    torch.save(wrong_arch, wrong_path)
    with pytest.raises(RuntimeError):
        st1.load_stage1_paired_face_checkpoint(wrong_path)

    no_state = tmp_path / "no_state.pth"
    torch.save({"config": ckpt["config"]}, no_state)
    with pytest.raises(TypeError, match="state_dict"):
        st1.load_stage1_paired_face_checkpoint(no_state)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_receipt_records_optimizer_batch_loss_weights_and_gradient_audit(trained_tiny) -> None:
    rx = trained_tiny["res"]["receipt"]
    hp = rx["resolved_hyperparameters"]
    assert hp["optimizer"] == "AdamW"
    assert hp["micro_batch_size"] == 1
    assert hp["effective_batch_size"] == 2
    assert hp["ink_preferring_micro_step_share"] == 0.5
    assert hp["loss_weights"] == st1.PAIRED_FACE_LOSS_WEIGHTS
    assert hp["model_kwargs"]["widths"] == [16, 24, 32, 48, 64]
    n_total = rx["total_trainable_tensors"]
    assert 0 < rx["nonzero_grad_trainable_tensors"] <= n_total
    assert rx["nonzero_grad_trainable_tensors"] + len(rx["zero_grad_trainable_tensors"]) == n_total
    json.dumps(rx)  # the receipt must stay JSON-serialisable


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_gradient_audit_catches_a_tensor_that_weight_decay_alone_moves() -> None:
    import torch

    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 1)
    dead = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.AdamW([*lin.parameters(), dead], lr=1e-2, weight_decay=0.01)
    loss = lin(torch.randn(5, 4)).sum() + dead.sum() * 0.0  # `dead` only gets an all-zero gradient
    loss.backward()
    seen: set[str] = set()
    st1.record_nonzero_grad_tensors(
        [("lin.weight", lin.weight), ("lin.bias", lin.bias), ("dead", dead)], seen
    )
    assert seen == {"lin.weight", "lin.bias"}
    before = dead.detach().clone()
    opt.step()
    assert not torch.equal(
        dead.detach(), before
    )  # why "the weight changed" cannot stand in for "it was trained"


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_pilot_job_selects_the_paired_face_model(capsys) -> None:
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_wiring")
    assert pilot_job.main(["--pilot-version", "paired_face", "--dry-test"]) == 0
    out = capsys.readouterr().out
    assert '"dry_test": "PASS"' in out
    assert "checkpoint_reload_max_abs_diff" in out  # printed only by job_stage1_paired_face.py


def test_pilot_job_refuses_to_train_the_old_model_on_the_signed_bank(tmp_path: Path) -> None:
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_guard")
    bank = tmp_path / "signed_bank"
    bank.mkdir()
    (bank / "arm_s_bank_manifest.json").write_text(
        json.dumps(
            {
                "schema": "ka3d_arm_s_shard_bank_v2_1_det1",
                "all_shards_det1_signed": True,
                "holdout_manifest_sha256": fw.EXPECTED_HOLDOUT_MANIFEST_SHA256,
                "records": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="paired_face"):
        pilot_job.refuse_legacy_model_on_signed_bank(bank, "arm_s")
    with pytest.raises(ValueError, match="paired_face"):
        pilot_job.main(
            [
                "--pilot-version",
                "arm_s",
                "--prebuilt-bank-dir",
                str(bank),
                "--work-dir",
                str(tmp_path / "w"),
            ]
        )
    # An explicit opt-in keeps a deliberate old-model comparison possible.
    pilot_job.refuse_legacy_model_on_signed_bank(bank, "arm_s", allow=True)

    unsigned = tmp_path / "unsigned_bank"
    unsigned.mkdir()
    (unsigned / "arm_s_bank_manifest.json").write_text(
        json.dumps({"schema": "ka3d_arm_s_shard_bank_v2", "records": []}), encoding="utf-8"
    )
    pilot_job.refuse_legacy_model_on_signed_bank(unsigned, "arm_s")
