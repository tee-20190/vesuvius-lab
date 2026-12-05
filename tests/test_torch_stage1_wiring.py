"""Stage-1 paired-face wiring: checkpoint reload, gradient audit, receipt fields, the CPU check's pass rules
and the old pilot job's routing. Each check is paired with a fault it must catch."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_stage1_trainer as st1

HAS_TORCH = importlib.util.find_spec("torch") is not None
REPO = Path(__file__).resolve().parents[1]
JOBS_DIR = REPO / "scripts" / "colab_pipeline"
TINY_WIDTHS = (16, 24, 32, 48, 64)

# The coefficients written as literals in compute_paired_face_loss at 1d2ed4a, pinned here so that a change
# to PAIRED_FACE_LOSS_WEIGHTS fails a test instead of passing against itself.
LOSS_WEIGHTS_AT_1D2ED4A = {
    "l_ink": 1.0,
    "l_verso": 0.40,
    "l_verso_rot90": 0.20,
    "l_soft": 0.25,
    "l_mid": 0.50,
    "l_axis": 0.50,
    "l_side": 0.35,
    "l_off": 0.15,
    "l_res": 0.20,
    "l_lc": 0.05,
}


def _load_script(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_job(file_name: str, module_name: str):
    return _load_script(JOBS_DIR / file_name, module_name)


def _tiny_cfg(**overrides) -> st1.Stage1PairedFaceConfig:
    base = {
        "widths": TINY_WIDTHS,
        "use_grad_checkpoint": False,
        "crop_size_train": 32,
        "crop_size_infer": 32,
        "core_size_infer": 32,
        "stride_infer": 32,
        "grad_accum_steps": 2,
        "max_updates": 2,
        "blank_surround_prob": 0.0,
    }
    base.update(overrides)
    return st1.Stage1PairedFaceConfig(**base)


def _train_tiny(root: Path, n_updates: int = 2) -> dict:
    job = _load_job("job_stage1_paired_face.py", f"job_stage1_paired_face_wiring_{root.name}")
    bank_dir = job._build_synthetic_dry_bank(root)
    _, tr_bank, tr_recs, _, _, _, _ = job._load_bank_splits(bank_dir)
    res = st1.train_stage1_paired_face(
        cfg=_tiny_cfg(max_updates=n_updates),
        train_bank=tr_bank,
        train_records=tr_recs,
        out_dir=root / "checkpoints",
        firewall=fw.HoldoutFirewall(),
        device="cpu",
        n_updates_override=n_updates,
        eval_parents=frozenset({"PHerc0139"}),
    )
    probe = np.ascontiguousarray(
        tr_bank[res["included_indices"][0]]["ct"][:32, :32, :32], dtype=np.float32
    )
    return {
        "root": root,
        "bank_dir": bank_dir,
        "tr_bank": tr_bank,
        "tr_recs": tr_recs,
        "res": res,
        "probe": probe,
    }


@pytest.fixture(scope="module")
def trained_tiny(tmp_path_factory):
    """Two CPU updates of a small PairedFaceStudent3D on the job's synthetic bank (shared by the tests below)."""
    if not HAS_TORCH:
        pytest.skip("torch required")
    return _train_tiny(tmp_path_factory.mktemp("stage1_wiring"))


# --- Checkpoint reload --------------------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_every_saved_checkpoint_reloads_to_identical_weights_and_predictions(trained_tiny) -> None:
    import torch

    res, probe = trained_tiny["res"], trained_tiny["probe"]
    ckpts = res["receipt"]["checkpoints"]
    before = {k: v.detach().clone() for k, v in res["model"].state_dict().items()}
    for variant in ("raw_final", "ema", "soup"):
        rt = st1.verify_checkpoint_round_trip(
            res["model"],
            res["state_dicts"][variant],
            Path(ckpts[variant]["path"]),
            probe,
            expected_sha256=ckpts[variant]["sha256"],
            expected_variant=variant,
        )
        assert rt["passed"] is True, rt["problems"]
        assert rt["problems"] == []
        assert rt["max_abs_diff"] == 0.0
        assert rt["state_dict_identical"] is True
        assert rt["variant"] == rt["expected_variant"] == variant
        assert rt["atol"] == 0.0  # bit-identical by default
        assert rt["scope"] == st1.RELOAD_CHECK_SCOPE and rt["seconds"] >= 0.0
        assert set(st1._GEOMETRY_OUTPUT_KEYS) | set(st1._INK_OUTPUT_KEYS) <= set(
            rt["per_output_max_abs_diff"]
        )
        json.dumps(rt, allow_nan=False)
    # The check works on a copy: the caller's model keeps its own weights.
    after = res["model"].state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)

    model, meta = st1.load_stage1_paired_face_checkpoint(Path(ckpts["ema"]["path"]))
    assert meta["schema"] == st1.STAGE1_CHECKPOINT_SCHEMA
    assert meta["model_kwargs"]["widths"] == list(TINY_WIDTHS)
    assert model.training is False

    # Negative control: other weights must fail (EMA decay is 0.5 after 2 updates, so raw != ema).
    rt_bad = st1.verify_checkpoint_round_trip(
        res["model"], res["state_dicts"]["raw_final"], Path(ckpts["ema"]["path"]), probe
    )
    assert rt_bad["passed"] is False
    assert rt_bad["state_dict_identical"] is False
    assert rt_bad["max_abs_diff"] > 0.0

    # The right weights under another variant's label (a mixed-up copy) fail too.
    rt_label = st1.verify_checkpoint_round_trip(
        res["model"],
        res["state_dicts"]["soup"],
        Path(ckpts["soup"]["path"]),
        probe,
        expected_variant="ema",
    )
    assert rt_label["passed"] is False
    assert rt_label["state_dict_identical"] is True and rt_label["max_abs_diff"] == 0.0
    assert rt_label["problems"] == ["the file is labelled variant 'soup', expected 'ema'"]


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
@pytest.mark.parametrize(
    "fault",
    [
        "drop_head",
        "wrong_shape",
        "nan_in_later_head",
        "one_tensor_changed",
        "dtype_only",
        "required_output_missing_from_both",
    ],
)
def test_round_trip_fails_on_each_kind_of_mismatch(
    trained_tiny, tmp_path: Path, monkeypatch, fault: str
) -> None:
    import torch

    res, probe = trained_tiny["res"], trained_tiny["probe"]
    ck = res["receipt"]["checkpoints"]["soup"]
    path = Path(ck["path"])
    if fault in ("one_tensor_changed", "dtype_only"):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        key = min(k for k, v in saved["state_dict"].items() if v.is_floating_point())
        if fault == "one_tensor_changed":
            saved["state_dict"][key] = saved["state_dict"][key].clone()
            saved["state_dict"][key].view(-1)[0] += 1e-3
        else:
            # The same values in float64: load_state_dict would cast them back without a word.
            saved["state_dict"][key] = saved["state_dict"][key].double()
        path = tmp_path / f"{fault}.pth"
        torch.save(saved, path)
        if fault == "dtype_only":
            with pytest.raises(TypeError, match="wrong dtype"):
                st1.load_stage1_paired_face_checkpoint(path)
    elif fault == "required_output_missing_from_both":
        # An output both models lack (a head the architecture no longer builds) is still caught.
        monkeypatch.setattr(
            st1, "_GEOMETRY_OUTPUT_KEYS", (*st1._GEOMETRY_OUTPUT_KEYS, "unbuilt_head")
        )
    else:
        real_loader = st1.load_stage1_paired_face_checkpoint

        def tampered_loader(p, **kw):
            model, meta = real_loader(p, **kw)
            inner_forward = model.forward

            def forward(x, **fkw):
                out = dict(inner_forward(x, **fkw))
                if fault == "drop_head":
                    out.pop("layer_count_logit")
                elif fault == "wrong_shape":
                    out["axis_xyz"] = out["axis_xyz"][:, :2]
                else:
                    t = out["resolvability_logit"].clone()
                    t.view(-1)[0] = float("nan")
                    out["resolvability_logit"] = t
                return out

            model.forward = forward
            return model, meta

        monkeypatch.setattr(st1, "load_stage1_paired_face_checkpoint", tampered_loader)
    rt = st1.verify_checkpoint_round_trip(res["model"], res["state_dicts"]["soup"], path, probe)
    assert rt["passed"] is False
    assert rt["problems"], rt
    json.dumps(rt, allow_nan=False)  # a failed check still writes standard JSON
    if fault in ("one_tensor_changed", "dtype_only"):
        assert rt["state_dict_identical"] is False
    if fault == "dtype_only":
        assert "dtype torch.float64, expected torch.float32" in rt["problems"][0]
        assert rt["max_abs_diff"] is None  # stopped before any output could be compared
    if fault == "required_output_missing_from_both":
        assert any("unbuilt_head" in p for p in rt["problems"]), rt["problems"]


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
def test_job_still_publishes_when_a_checkpoint_record_is_missing(
    trained_tiny, tmp_path: Path, monkeypatch
) -> None:
    job = _load_job("job_stage1_paired_face.py", "job_stage1_paired_face_missing_record")
    real_train = st1.train_stage1_paired_face

    def train_then_lose_the_ema_record(**kwargs):
        res = real_train(**kwargs)
        del res["receipt"]["checkpoints"]["ema"]
        return res

    monkeypatch.setattr(st1, "train_stage1_paired_face", train_then_lose_the_ema_record)
    out_dir = tmp_path / "run"
    summary = job.run_stage1_job(
        bank_dir=trained_tiny["bank_dir"],
        out_dir=out_dir,
        cfg=_tiny_cfg(),
        device="cpu",
        use_bf16=False,
        n_updates=2,
        eval_variants=("raw_final",),
    )
    rx = summary["checkpoint_reload_receipt"]
    assert summary["checkpoint_reload_passed"] is False
    assert rx["ema"]["passed"] is False and rx["ema"]["checkpoint_path"] is None
    assert "KeyError" in rx["ema"]["error"]
    assert rx["raw_final"]["passed"] is True and rx["soup"]["passed"] is True
    assert (out_dir / "STAGE1_PAIRED_FACE_RESULTS.json").is_file()


def _refuse_nonstandard_json(token: str):
    raise ValueError(f"non-standard JSON constant {token}")


def test_receipts_write_non_finite_floats_by_name() -> None:
    raw = {
        "a": float("nan"),
        "b": [float("inf"), 1.5, (float("-inf"), 2)],
        "c": {"d": None, "e": "x"},
    }
    safe = st1.json_safe_floats(raw)
    assert safe == {"a": "nan", "b": ["inf", 1.5, ["-inf", 2]], "c": {"d": None, "e": "x"}}
    json.dumps(safe, allow_nan=False)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_job_results_stay_standard_json_when_a_checkpoint_cannot_be_compared(
    trained_tiny, tmp_path: Path, monkeypatch
) -> None:
    import torch

    job = _load_job("job_stage1_paired_face.py", "job_stage1_paired_face_damaged_soup")
    real_train = st1.train_stage1_paired_face

    def train_then_drop_a_tensor_from_the_soup_file(**kwargs):
        res = real_train(**kwargs)
        ck = res["receipt"]["checkpoints"]["soup"]
        saved = torch.load(ck["path"], map_location="cpu", weights_only=True)
        del saved["state_dict"][min(saved["state_dict"])]
        torch.save(saved, ck["path"])
        ck["sha256"] = fw.sha256_file(
            Path(ck["path"])
        )  # so the reload check reaches the comparison
        return res

    monkeypatch.setattr(
        st1, "train_stage1_paired_face", train_then_drop_a_tensor_from_the_soup_file
    )
    out_dir = tmp_path / "run"
    summary = job.run_stage1_job(
        bank_dir=trained_tiny["bank_dir"],
        out_dir=out_dir,
        cfg=_tiny_cfg(),
        device="cpu",
        use_bf16=False,
        n_updates=2,
        eval_variants=("raw_final",),
    )
    soup = summary["checkpoint_reload_receipt"]["soup"]
    assert soup["passed"] is False and soup["max_abs_diff"] is None
    assert any("missing" in p for p in soup["problems"]), soup["problems"]
    assert summary["checkpoint_reload_passed"] is False
    text = (out_dir / "STAGE1_PAIRED_FACE_RESULTS.json").read_text(encoding="utf-8")
    assert (
        json.loads(text, parse_constant=_refuse_nonstandard_json)["checkpoint_reload_passed"]
        is False
    )


# --- Receipt, loss weights and gradient audit ---------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_receipt_records_optimizer_batch_loss_weights_draws_and_gradient_audit(
    trained_tiny,
) -> None:
    import hashlib

    import torch

    rx = trained_tiny["res"]["receipt"]
    hp = rx["resolved_hyperparameters"]
    assert hp["optimizer"] == "AdamW"
    assert hp["micro_batch_size"] == 1
    assert hp["effective_batch_size"] == 2
    assert hp["ink_preferring_micro_step_share"] == 0.5
    assert hp["loss_weights"] == LOSS_WEIGHTS_AT_1D2ED4A
    assert hp["model_kwargs"]["widths"] == list(TINY_WIDTHS)
    assert rx["device"] == "cpu" and rx["torch_version"] == torch.__version__
    assert rx["precision"] == {
        "use_bf16_requested": False,
        "forward_autocast_dtype": None,
        "weights_and_loss_dtype": "float32",
    }
    # The gradient audit: every trainable tensor falls in exactly one of the three groups.
    n_total = rx["total_trainable_tensors"]
    zero, nonfinite = rx["zero_grad_trainable_tensors"], rx["nonfinite_grad_trainable_tensors"]
    assert rx["nonzero_grad_trainable_tensors"] + len(zero) + len(nonfinite) == n_total
    assert not set(zero) & set(nonfinite)
    assert rx["nonzero_grad_trainable_tensors"] == n_total and zero == [] and nonfinite == []
    assert rx["gradient_audit_passed"] is True
    # Supervision per term: rot90 negatives are off in this config, so they are not expected.
    assert set(rx["term_supervised_micro_steps"]) == set(LOSS_WEIGHTS_AT_1D2ED4A)
    assert rx["term_supervised_micro_steps"]["l_verso_rot90"] == 0
    assert all(0 <= n <= 2 * 2 for n in rx["term_supervised_micro_steps"].values())
    assert rx["terms_never_supervised"] == sorted(
        t for t, n in rx["term_supervised_micro_steps"].items() if n == 0 and t != "l_verso_rot90"
    )
    # No bank manifest SHA was passed here, so the receipt names the training records' own hash, never "unknown".
    recs_sha = hashlib.sha256(
        json.dumps(
            list(trained_tiny["tr_recs"]), sort_keys=True, default=str, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    assert rx["train_records_sha256"] == recs_sha
    assert rx["dataset_sha256"] == f"records-sha256:{recs_sha}"
    assert rx["dataset_sha256_source"] == "train_records"
    # Every update's losses, unrounded.
    assert len(rx["loss_history"]) == rx["n_updates_completed"] == 2
    assert all(math.isfinite(h["total"]) for h in rx["loss_history"])
    pools = rx["sampling_pools"]
    n_draws = 2 * 2  # updates x micro-steps
    assert sum(pools["shard_draw_counts"].values()) == n_draws
    assert sum(pools["parent_draw_counts"].values()) == n_draws
    included = {
        trained_tiny["tr_recs"][i]["rel_shard"] for i in trained_tiny["res"]["included_indices"]
    }
    assert set(pools["shard_draw_counts"]) <= included
    json.dumps(rx, allow_nan=False)  # the receipt must stay standard JSON


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_receipt_takes_the_dataset_hash_the_job_passes(trained_tiny, tmp_path: Path) -> None:
    job = _load_job("job_stage1_paired_face.py", "job_stage1_paired_face_dataset_sha")
    summary = job.run_stage1_job(
        bank_dir=trained_tiny["bank_dir"],
        out_dir=tmp_path / "run",
        cfg=_tiny_cfg(),
        device="cpu",
        use_bf16=False,
        n_updates=1,
        eval_variants=("raw_final",),
    )
    rx = summary["training_receipt"]
    assert rx["dataset_sha256"] == fw.sha256_file(
        trained_tiny["bank_dir"] / "arm_s_bank_manifest.json"
    )
    assert rx["dataset_sha256_source"] == "caller"
    assert len(rx["train_records_sha256"]) == 64


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_loss_weights_are_pinned_and_the_total_is_their_weighted_sum(trained_tiny) -> None:
    import torch

    from vesuvius_lab import ink3d_paired_face as pf
    from vesuvius_lab import ink3d_pilot as pilot

    assert st1.PAIRED_FACE_LOSS_WEIGHTS == LOSS_WEIGHTS_AT_1D2ED4A
    torch.manual_seed(0)
    model = pf.build_paired_face_student_3d(widths=TINY_WIDTHS)
    sample = trained_tiny["tr_bank"][trained_tiny["res"]["included_indices"][0]]
    batch = pilot._sample_to_torch_batch(sample, use_physics_channels=False, device="cpu")
    out = model(batch["ct"], apply_narrow_writeout=False)
    terms: dict = {}
    support: dict = {}
    total, metrics = st1.compute_paired_face_loss(
        out, batch, ink_mlp=model.ink_mlp, terms_out=terms, support_out=support
    )
    w = LOSS_WEIGHTS_AT_1D2ED4A
    expected = (
        w["l_ink"] * terms["l_ink"]
        + w["l_verso"] * terms["l_verso"]
        + w["l_verso_rot90"] * terms["l_verso_rot90"]
        + w["l_soft"] * terms["l_soft"]
        + w["l_mid"] * terms["l_mid"]
        + w["l_axis"] * terms["l_axis"]
        + w["l_side"] * terms["l_side"]
        + w["l_off"] * terms["l_off"]
        + w["l_res"] * terms["l_res"]
        + w["l_lc"] * terms["l_lc"]
    )
    assert torch.equal(total, expected)
    assert set(support) == set(terms) == set(LOSS_WEIGHTS_AT_1D2ED4A)
    assert support["l_verso_rot90"] == 0  # off unless use_verso_90_negatives
    assert support["l_ink"] > 0 and support["l_mid"] > 0
    assert metrics["total"] == float(total.detach())


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_gradient_audit_catches_what_weight_decay_hides_and_ignores_nonfinite_gradients() -> None:
    import torch

    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 1)
    dead = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.AdamW([*lin.parameters(), dead], lr=1e-2, weight_decay=0.01)
    loss = lin(torch.randn(5, 4)).sum() + dead.sum() * 0.0  # `dead` only gets an all-zero gradient
    loss.backward()
    seen: set[str] = set()
    nonfinite: set[str] = set()
    named = [("lin.weight", lin.weight), ("lin.bias", lin.bias), ("dead", dead)]
    st1.record_nonzero_grad_tensors(named, seen, nonfinite)
    assert seen == {"lin.weight", "lin.bias"} and nonfinite == set()
    before = dead.detach().clone()
    opt.step()
    assert not torch.equal(
        dead.detach(), before
    )  # why "the weight changed" cannot stand in for "it was trained"

    bad = torch.nn.Parameter(torch.ones(2))
    bad.grad = torch.tensor([float("nan"), 1.0])
    seen2: set[str] = set()
    st1.record_nonzero_grad_tensors([("bad", bad)], seen2, nonfinite)
    assert seen2 == set() and nonfinite == {"bad"}


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_trainer_audit_flags_a_head_cut_off_from_its_loss(tmp_path: Path, monkeypatch) -> None:
    # With l_lc weighted 0, the layer-count head gets an all-zero gradient: weight decay still moves it, so the
    # old "updated tensors" count calls it trained, while the gradient audit names it.
    monkeypatch.setitem(st1.PAIRED_FACE_LOSS_WEIGHTS, "l_lc", 0.0)
    rx = _train_tiny(tmp_path)["res"]["receipt"]
    cut = [n for n in rx["zero_grad_trainable_tensors"] if n.startswith("layer_count_head.")]
    assert cut, rx["zero_grad_trainable_tensors"]
    assert set(rx["zero_grad_trainable_tensors"]) == set(cut)
    assert rx["updated_trainable_tensors"] == rx["total_trainable_tensors"]
    assert rx["gradient_audit_passed"] is False


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_dry_test_fails_when_a_head_gets_no_gradient(monkeypatch) -> None:
    # The Colab pre-flight must not print PASS while a head is kept moving by weight decay alone.
    job = _load_job("job_stage1_paired_face.py", "job_stage1_paired_face_dry_fault")
    monkeypatch.setitem(st1.PAIRED_FACE_LOSS_WEIGHTS, "l_lc", 0.0)
    with pytest.raises(AssertionError, match="Gradient audit failed in dry-test"):
        job.main(["--dry-test"])


# --- Which pieces may train, and which eval records may be read ---------------------------------------------


@pytest.mark.parametrize(
    ("marks", "signed"),
    [
        ({"canonicalized_det1": True, "recto_normal_sign_applied": 1}, True),
        ({"canonicalized_det1": True, "recto_normal_sign_applied": -1}, True),
        # What the compact shard writer sets for any scan of handedness +1, signed or not.
        ({"canonicalized_det1": True}, False),
        ({"recto_normal_sign_applied": 1}, False),
        ({"canonicalized_det1": False, "recto_normal_sign_applied": 1}, False),
        ({"canonicalized_det1": "true", "recto_normal_sign_applied": 1}, False),
        ({"canonicalized_det1": True, "recto_normal_sign_applied": True}, False),
        ({"canonicalized_det1": True, "recto_normal_sign_applied": 0}, False),
        ({"canonicalized_det1": True, "recto_normal_sign_applied": 2}, False),
        ({"canonicalized_det1": True, "recto_normal_sign_applied": None}, False),
        ({"canonicalized_det1": True, "recto_normal_sign_applied": "1"}, False),
    ],
)
def test_trainer_trains_only_on_pieces_whose_normals_were_signed(marks: dict, signed: bool) -> None:
    rec = {
        "split": "train",
        "scroll": "PHerc0814",
        "physical_parent": "PHerc0814",
        "kind": "ink",
        "ink_positive_vox": 5,
        **marks,
    }
    assert st1.record_is_det1_signed(rec) is signed
    if signed:
        assert st1.build_parent_balanced_pools([rec])["included_indices"] == [0]
    else:
        with pytest.raises(ValueError, match="recto_normal_sign_applied"):
            st1.build_parent_balanced_pools([rec])
    legacy = st1.build_parent_balanced_pools([rec], allow_unsigned_legacy=True)
    assert legacy["included_indices"] == [0]


def _gp_record(split: str = "eval", **over) -> dict:
    """A PHerc0257 record (a Grand Prize scroll: reserved from z 12581, moat down to 12549)."""
    rec = {
        "split": split,
        "scroll": "PHerc0257",
        "physical_parent": "PHerc0257",
        "volume_id": "20250821151750",
        "z_interval": [1000, 1256],
    }
    rec.update(over)
    return {k: v for k, v in rec.items() if v is not None}


def test_eval_and_val_records_must_stay_below_the_reserved_top_third() -> None:
    job = _load_job("job_stage1_paired_face.py", "job_stage1_paired_face_reserved_eval")
    firewall = fw.HoldoutFirewall()
    spec = firewall.gp_volumes["PHerc0257"]
    limit = spec.z_holdout_min - fw.SAFETY_MOAT_VOXELS
    assert (spec.listed_volume_id, spec.z_holdout_min, limit) == ("20250821151750", 12581, 12549)
    allowed = [
        _gp_record(),
        _gp_record(z_interval=[limit - 256, limit]),  # ends at the moat, not in it
        _gp_record(z_interval=None, crop_origin_zyx=[1000, 0, 0], crop_size=256),
        _gp_record(z_interval=None, crop_origin_zyx=[limit - 64, 0, 0], shape_zyx=[64, 64, 64]),
        {"split": "eval", "scroll": "PHerc0139", "physical_parent": "PHerc0139"},  # not a GP scroll
    ]
    assert job._cross_scroll_eval_parents(firewall, [], allowed) == frozenset(
        {"PHerc0257", "PHerc0139"}
    )
    refused = {
        "in_the_reserve": (_gp_record(z_interval=[12600, 12856]), "TOP-THIRD RESERVE"),
        "in_the_moat": (_gp_record(z_interval=[12000, limit + 1]), "TOP-THIRD RESERVE"),
        "halo_reaches_the_moat": (
            _gp_record(z_interval=[12000, limit - 8], halo_voxels=16),
            "TOP-THIRD RESERVE",
        ),
        "crop_origin_crosses": (
            _gp_record(z_interval=None, crop_origin_zyx=[12400, 0, 0], crop_size=256),
            "TOP-THIRD RESERVE",
        ),
        "default_depth_crosses": (
            _gp_record(z_interval=None, crop_origin_zyx=[12400, 0, 0]),  # 256 voxels assumed
            "TOP-THIRD RESERVE",
        ),
        "no_bounds": (_gp_record(z_interval=None), "no native L0"),
        "other_volume": (_gp_record(volume_id="20230101000000"), "not the canonical"),
        "no_volume": (_gp_record(volume_id=None), "not the canonical"),
        "empty_interval": (_gp_record(z_interval=[1256, 1000]), "invalid z interval"),
    }
    for name, (rec, match) in refused.items():
        for split in ("val_same_scroll", "eval"):
            recs = [{**rec, "split": split}]
            val_recs, ev_recs = (recs, []) if split == "val_same_scroll" else ([], recs)
            with pytest.raises(fw.HoldoutViolationError, match=match):
                job._cross_scroll_eval_parents(firewall, val_recs, ev_recs)
                pytest.fail(f"{name} in {split} was not refused")


def test_job_refuses_a_reserved_eval_record_before_opening_any_shard(
    tmp_path: Path, monkeypatch
) -> None:
    job = _load_job("job_stage1_paired_face.py", "job_stage1_paired_face_reserved_eval_job")
    bank = _write_manifest(
        tmp_path / "bank",
        {
            "holdout_manifest_sha256": fw.EXPECTED_HOLDOUT_MANIFEST_SHA256,
            "records": [
                {**_gp_record(z_interval=[12600, 12856]), "rel_shard": "shards/missing.npz"}
            ],
        },
    )
    monkeypatch.setattr(
        st1, "train_stage1_paired_face", lambda **kw: pytest.fail("training started")
    )
    out_dir = tmp_path / "out"
    # The shard does not exist: opening it would raise FileNotFoundError, not this.
    with pytest.raises(
        fw.HoldoutViolationError, match="TOP-THIRD RESERVE VIOLATION in stage1 eval"
    ):
        job.run_stage1_job(bank_dir=bank, out_dir=out_dir, cfg=st1.Stage1PairedFaceConfig())
    assert not out_dir.exists()


# --- The CPU wiring check's pass rules ----------------------------------------------------------------------


def _cpu_check_module():
    return _load_script(
        REPO / "scripts" / "stage1_cpu_wiring_check.py", "stage1_cpu_wiring_check_test"
    )


def _check_pieces(check, trained, model, cfg=None) -> list[dict]:
    cfg = cfg or _tiny_cfg()
    return [
        check.check_piece(model, trained["tr_bank"][i], trained["tr_recs"][i], cfg, 11 + i)
        for i in trained["res"]["included_indices"]
    ]


def _fresh_tiny_model():
    import torch

    from vesuvius_lab import ink3d_paired_face as pf

    torch.manual_seed(0)
    model = pf.build_paired_face_student_3d(widths=TINY_WIDTHS)
    model.train()
    return model


def _modules_of(model) -> list[str]:
    return sorted({n.split(".", 1)[0] for n, _ in model.named_parameters()})


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cpu_check_rules_pass_on_the_real_wiring_and_catch_injected_faults(
    trained_tiny, monkeypatch
) -> None:
    import torch

    from vesuvius_lab import ink3d_paired_face as pf

    check = _cpu_check_module()

    def fresh_model():
        torch.manual_seed(0)
        m = pf.build_paired_face_student_3d(widths=TINY_WIDTHS)
        m.train()
        return m

    model = fresh_model()
    modules = sorted({n.split(".", 1)[0] for n, _ in model.named_parameters()})
    pieces = _check_pieces(check, trained_tiny, model)
    assert any(pc["is_window_scale_blank"] for pc in pieces)
    assert check.evaluate_targets_fed(pieces)["passed"] is True
    heads = check.evaluate_heads_reached(pieces, modules)
    assert heads["passed"] is True, heads
    # The trace and the oracle really looked: rotations other than the identity, and both label classes.
    assert all(pc["alignment"]["passed"] and pc["ink_label_oracle"]["passed"] for pc in pieces)
    assert len({str(pc["alignment"]["rotation_xyz"]) for pc in pieces}) > 1
    labelled = [pc["ink_label_oracle"] for pc in pieces if not pc["is_window_scale_blank"]]
    assert sum(o["voxels_labelled_ink"] for o in labelled) > 0
    assert sum(o["voxels_labelled_blank"] for o in labelled) > 0
    assert all(o["sign_rule_checked"] for o in labelled)
    for pc in pieces:
        assert pc["total_is_weighted_sum_of_terms"] is True
        assert all(t["enters_total_as_declared"] for t in pc["terms"].values())

    # Fault 1: a head cut off from its own loss term.
    cut = fresh_model()
    inner_forward = cut.forward

    def forward(x, **kw):
        out = dict(inner_forward(x, **kw))
        out["layer_count_logit"] = out["layer_count_logit"].detach()
        return out

    cut.forward = forward
    heads_cut = check.evaluate_heads_reached(_check_pieces(check, trained_tiny, cut), modules)
    assert heads_cut["passed"] is False
    assert heads_cut["terms"]["l_lc"]["passed"] is False
    assert heads_cut["modules_never_reached"] == ["layer_count_head"]

    # Fault 2: a loss that ignores the ink labels it is given.
    real_loss = st1.compute_paired_face_loss

    def loss_ignoring_labels(out, batch, **kw):
        return real_loss(out, {**batch, "ink": torch.zeros_like(batch["ink"])}, **kw)

    monkeypatch.setattr(st1, "compute_paired_face_loss", loss_ignoring_labels)
    fed = check.evaluate_targets_fed(_check_pieces(check, trained_tiny, fresh_model()))
    assert fed["passed"] is False

    # Fault 3: a loss that ignores the ink mask, so it trains voxels nobody labelled.
    def loss_ignoring_mask(out, batch, **kw):
        return real_loss(out, {**batch, "ink_mask": torch.ones_like(batch["ink_mask"])}, **kw)

    monkeypatch.setattr(st1, "compute_paired_face_loss", loss_ignoring_mask)
    unmasked = _check_pieces(check, trained_tiny, fresh_model())
    assert check.evaluate_targets_fed(unmasked)["passed"] is False
    assert any(pc["ink_term_sensitivity"]["voxels_trained_outside_ink_mask"] > 0 for pc in unmasked)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cpu_check_tries_another_crop_when_the_first_has_no_ink_support(
    trained_tiny, monkeypatch
) -> None:
    import torch

    from vesuvius_lab import ink3d_paired_face as pf

    check = _cpu_check_module()
    real_subcrop = check.pilot.sample_random_subcrop
    calls = {"n": 0}

    def first_crop_unlabelled(sample, size, rng, prefer_ink=None):
        crop = real_subcrop(sample, size, rng, prefer_ink=prefer_ink)
        calls["n"] += 1
        if calls["n"] == 1:
            crop = {**crop, "ink_mask": np.zeros_like(crop["ink_mask"])}
        return crop

    monkeypatch.setattr(check.pilot, "sample_random_subcrop", first_crop_unlabelled)
    torch.manual_seed(0)
    model = pf.build_paired_face_student_3d(widths=TINY_WIDTHS)
    model.train()
    recs, bank = trained_tiny["tr_recs"], trained_tiny["tr_bank"]
    i = next(
        j
        for j in trained_tiny["res"]["included_indices"]
        if recs[j].get("kind") != "window_scale_blank"
        and int(recs[j].get("ink_positive_vox", 0)) > 0
    )
    pc = check.check_piece(model, bank[i], recs[i], _tiny_cfg(), 5)
    assert pc["crop_attempts"] == 2
    assert pc["terms"]["l_ink"]["supervising_voxels"] > 0
    assert check.evaluate_targets_fed([pc])["passed"] is True

    # With a single attempt the unlabelled crop is all there is, and check 1 reports it.
    calls["n"] = 0
    pc1 = check.check_piece(model, bank[i], recs[i], _tiny_cfg(), 5, max_crop_attempts=1)
    assert pc1["crop_attempts"] == 1
    assert pc1["terms"]["l_ink"]["supervising_voxels"] == 0
    assert check.evaluate_targets_fed([pc1])["passed"] is False


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
@pytest.mark.parametrize(
    ("fault", "problem"),
    [
        ("ink_moved_one_voxel", "labels or masks differ from their source voxels"),
        ("ink_mask_moved_one_voxel", "labels or masks differ from their source voxels"),
        ("normals_turned_once_more", "normals are not their source normals"),
        ("ct_moved_one_voxel", "the CT matches its source best at shift"),
    ],
)
def test_cpu_check_catches_a_crop_whose_arrays_slipped(
    trained_tiny, monkeypatch, fault: str, problem: str
) -> None:
    check = _cpu_check_module()
    real_augment = st1.augment_stage1_crop_det1

    def slipped(sample, rng, **kw):
        out = dict(real_augment(sample, rng, **kw))
        if fault == "ink_moved_one_voxel":
            out["ink"] = np.roll(out["ink"], 1, axis=2)
        elif fault == "ink_mask_moved_one_voxel":
            out["ink_mask"] = np.roll(out["ink_mask"], 1, axis=1)
        elif fault == "normals_turned_once_more":
            n = out["normal_xyz"]
            out["normal_xyz"] = np.ascontiguousarray(np.stack([-n[1], n[0], n[2]]))
        else:
            out["ct"] = np.roll(out["ct"], 1, axis=2)
        return out

    monkeypatch.setattr(st1, "augment_stage1_crop_det1", slipped)
    fed = check.evaluate_targets_fed(_check_pieces(check, trained_tiny, _fresh_tiny_model()))
    assert fed["passed"] is False
    found = [p for probs in fed["alignment_problems_by_piece"].values() for p in probs]
    assert any(problem in p for p in found), found


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
@pytest.mark.parametrize(
    ("fault", "oracle_count"),
    [
        ("labels_inverted", "voxels_pushed_the_wrong_way"),
        ("faces_swapped", "voxels_with_gradient_on_the_unwritten_face"),
    ],
)
def test_cpu_check_oracle_catches_inverted_labels_and_swapped_faces(
    trained_tiny, monkeypatch, fault: str, oracle_count: str
) -> None:
    check = _cpu_check_module()
    real_loss = st1.compute_paired_face_loss

    def faulty_loss(out, batch, **kw):
        if fault == "labels_inverted":
            batch = {**batch, "ink": 1.0 - batch["ink"]}
        else:
            out = {**out, "logit_plus": out["logit_minus"], "logit_minus": out["logit_plus"]}
        return real_loss(out, batch, **kw)

    monkeypatch.setattr(st1, "compute_paired_face_loss", faulty_loss)
    pieces = _check_pieces(check, trained_tiny, _fresh_tiny_model())
    assert check.evaluate_targets_fed(pieces)["passed"] is False
    labelled = [pc for pc in pieces if not pc["is_window_scale_blank"]]
    assert any(pc["ink_label_oracle"][oracle_count] > 0 for pc in labelled)
    # The sensitivity checks alone do not see these faults: the gradient still follows the mask and the labels.
    for pc in labelled:
        if pc["terms"]["l_ink"]["supervising_voxels"] > 0:
            sens = pc["ink_term_sensitivity"]
            assert sens["mask_gates_gradient"] and sens["labels_change_gradient"]


def _loss_with_lc_label_cut(real_loss, *, where_labelled_only: bool):
    """A loss whose layer-count labels never reach the optimizer, while its small L2 pull still reaches the head.

    where_labelled_only=False: the term is always the L2 pull and reports no labelled voxels.
    where_labelled_only=True (the Codex CLI review's example): the labelled term is still computed and reported,
    but leaves the total on every crop that has labels; crops without labels keep the L2 pull.
    """

    def loss(out, batch, **kw):
        terms, support = kw.pop("terms_out", None), kw.pop("support_out", None)
        t: dict = {}
        s: dict = {}
        total, metrics = real_loss(out, batch, terms_out=t, support_out=s, **kw)
        w = st1.PAIRED_FACE_LOSS_WEIGHTS["l_lc"]
        if where_labelled_only:
            if s["l_lc"] > 0:
                total = total - w * t["l_lc"]
        else:
            pull = (out["layer_count_logit"].float() ** 2).mean() * 0.01
            total = total - w * t["l_lc"] + w * pull
            t["l_lc"], s["l_lc"] = pull, 0
        if terms is not None:
            terms.update(t)
        if support is not None:
            support.update(s)
        return total, metrics

    return loss


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
@pytest.mark.parametrize(
    "fault",
    [
        "l_ink_weighted_zero",
        "l_ink_left_out_of_total",
        "hidden_term_in_total",
        "l_lc_never_labelled",
        "l_lc_left_out_where_labelled",
    ],
)
def test_cpu_check_counts_only_supervision_the_optimizer_descends(
    trained_tiny, monkeypatch, fault: str
) -> None:
    check = _cpu_check_module()
    real_loss = st1.compute_paired_face_loss
    if fault == "l_ink_weighted_zero":
        monkeypatch.setitem(st1.PAIRED_FACE_LOSS_WEIGHTS, "l_ink", 0.0)
    elif fault == "l_ink_left_out_of_total":

        def loss_without_l_ink(out, batch, **kw):
            total, metrics = real_loss(out, batch, **kw)
            w = st1.PAIRED_FACE_LOSS_WEIGHTS["l_ink"]
            return total - w * kw["terms_out"]["l_ink"], metrics

        monkeypatch.setattr(st1, "compute_paired_face_loss", loss_without_l_ink)
    elif fault == "hidden_term_in_total":

        def loss_with_hidden_term(out, batch, **kw):
            total, metrics = real_loss(out, batch, **kw)
            return total + 0.3 * out["mid_sheet_logit"].float().pow(2).mean(), metrics

        monkeypatch.setattr(st1, "compute_paired_face_loss", loss_with_hidden_term)
    else:
        monkeypatch.setattr(
            st1,
            "compute_paired_face_loss",
            _loss_with_lc_label_cut(
                real_loss, where_labelled_only=fault == "l_lc_left_out_where_labelled"
            ),
        )
    model = _fresh_tiny_model()
    pieces = _check_pieces(check, trained_tiny, model)
    fed = check.evaluate_targets_fed(pieces)
    heads = check.evaluate_heads_reached(pieces, _modules_of(model))
    assert heads["passed"] is False
    if fault in ("l_ink_weighted_zero", "l_ink_left_out_of_total"):
        assert fed["passed"] is False
        assert heads["terms"]["l_ink"]["passed"] is False
        assert heads["terms"]["l_ink"]["supervised_pieces_where_the_total_does_not_carry_it"]
        assert all(pc["terms"]["l_ink"]["coefficient_in_total"] == 0.0 for pc in pieces)
    elif fault == "hidden_term_in_total":
        assert fed["passed"] is True  # the ink term itself is intact
        assert heads["pieces_whose_total_is_not_the_weighted_sum"]
    else:
        # The layer-count head still gets a gradient (from the L2 pull, or from the term differentiated on its
        # own), but no labelled layer-count voxel reaches the optimizer, so nothing is credited.
        assert fed["passed"] is True
        assert any("layer_count_head" in pc["terms"]["l_lc"]["modules_reached"] for pc in pieces)
        assert heads["terms"]["l_lc"]["passed"] is False
        assert heads["modules_never_reached"] == ["layer_count_head"]
        if fault == "l_lc_never_labelled":
            assert heads["terms"]["l_lc"]["pieces_supervised"] == 0
        else:
            assert heads["terms"]["l_lc"]["pieces_supervised"] > 0
            assert heads["terms"]["l_lc"]["supervised_pieces_where_the_total_does_not_carry_it"]
            assert heads["pieces_whose_total_is_not_the_weighted_sum"]


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cpu_check_rot90_negatives_reach_both_ink_heads_on_the_real_wiring(trained_tiny) -> None:
    check = _cpu_check_module()
    cfg = _tiny_cfg(use_verso_90_negatives=True)
    model = _fresh_tiny_model()
    heads = check.evaluate_heads_reached(
        _check_pieces(check, trained_tiny, model, cfg),
        _modules_of(model),
        use_verso_90_negatives=True,
    )
    assert heads["passed"] is True, heads
    rot90 = heads["terms"]["l_verso_rot90"]
    assert rot90["pieces_supervised"] > 0
    assert rot90["heads_reached_when_supervised"] == ["appearance_head", "ink_mlp"]

    # Fault: the rotated negatives score a detached appearance, so they stop training the appearance head
    # (the other ink terms still reach it through the face logits).
    cut = _fresh_tiny_model()
    inner_forward = cut.forward

    def forward(x, **kw):
        out = dict(inner_forward(x, **kw))
        out["appearance"] = out["appearance"].detach()
        return out

    cut.forward = forward
    heads_cut = check.evaluate_heads_reached(
        _check_pieces(check, trained_tiny, cut, cfg), _modules_of(cut), use_verso_90_negatives=True
    )
    assert heads_cut["terms"]["l_verso_rot90"]["passed"] is False
    assert heads_cut["terms"]["l_verso_rot90"]["heads_reached_when_supervised"] == ["ink_mlp"]
    assert heads_cut["terms"]["l_ink"]["passed"] is True


def _perfect_piece(name: str, *, rot90_heads: tuple[str, ...] | None = None) -> dict:
    """A check_piece record in which every term is supervised and reaches its intended heads and the trunk."""
    check = _cpu_check_module()
    terms = {
        t: {
            "supervising_voxels": 1,
            "enters_total_as_declared": True,
            "modules_reached": sorted({*heads, "enc"}),
            "nonfinite_modules": [],
        }
        for t, heads in check.INTENDED_HEADS.items()
    }
    if rot90_heads is not None:
        terms["l_verso_rot90"]["modules_reached"] = sorted({*rot90_heads, "enc"})
    return {
        "rel_shard": name,
        "terms": terms,
        "total_is_weighted_sum_of_terms": True,
        "nonzero_grad_tensors": 1,
        "nonfinite_grad_tensors": [],
        "total_tensors": 1,
    }


def test_cpu_check_never_credits_a_nonfinite_gradient() -> None:
    check = _cpu_check_module()
    norms = {"a": 1.0, "b": 0.0, "c": float("inf"), "d": float("nan")}
    assert check._modules_reached(norms) == (["a"], ["c", "d"])

    modules = sorted({h for heads in check.INTENDED_HEADS.values() for h in heads} | {"enc"})
    assert check.evaluate_heads_reached([_perfect_piece("p0")], modules)["passed"] is True
    poisoned_term = _perfect_piece("p1")
    poisoned_term["terms"]["l_lc"]["nonfinite_modules"] = ["layer_count_head"]
    heads = check.evaluate_heads_reached([poisoned_term], modules)
    assert heads["passed"] is False and heads["terms"]["l_lc"]["passed"] is False
    poisoned_total = _perfect_piece("p2")
    poisoned_total["nonfinite_grad_tensors"] = ["stem.0.weight"]
    assert check.evaluate_heads_reached([poisoned_total], modules)["passed"] is False


def test_cpu_check_rot90_negatives_must_reach_the_appearance_head_too() -> None:
    check = _cpu_check_module()
    modules = sorted({h for heads in check.INTENDED_HEADS.values() for h in heads} | {"enc"})
    only_mlp = check.evaluate_heads_reached(
        [_perfect_piece("p", rot90_heads=("ink_mlp",))], modules, use_verso_90_negatives=True
    )
    assert only_mlp["terms"]["l_verso_rot90"]["passed"] is False
    both = check.evaluate_heads_reached(
        [_perfect_piece("p", rot90_heads=("ink_mlp", "appearance_head"))],
        modules,
        use_verso_90_negatives=True,
    )
    assert both["passed"] is True


def test_cpu_check_reload_rule_needs_all_three_variants_bit_identical() -> None:
    check = _cpu_check_module()
    good = {"passed": True, "state_dict_identical": True, "max_abs_diff": 0.0}

    def all_good() -> dict:
        return {v: {**good, "variant": v} for v in check.RELOAD_VARIANTS}

    assert check.evaluate_reload(all_good())["passed"] is True
    assert check.evaluate_reload({})["passed"] is False
    two = all_good()
    del two["soup"]
    assert check.evaluate_reload(two)["passed"] is False
    for spoiled in (
        {"state_dict_identical": False},
        {"max_abs_diff": 1e-7},
        {"max_abs_diff": None},
        {"passed": False, "error": "x"},
        {"variant": "soup"},  # the ema slot holds a file labelled soup
        {"variant": None},
    ):
        rx = all_good()
        rx["ema"].update(spoiled)
        assert check.evaluate_reload(rx)["passed"] is False


def test_cpu_check_training_audit_needs_every_tensor_and_every_term() -> None:
    check = _cpu_check_module()
    good = {
        "gradient_audit_passed": True,
        "nonzero_grad_trainable_tensors": 110,
        "total_trainable_tensors": 110,
        "zero_grad_trainable_tensors": [],
        "nonfinite_grad_trainable_tensors": [],
        "term_supervised_micro_steps": {"l_ink": 6, "l_lc": 3},
        "terms_never_supervised": [],
    }
    assert check.evaluate_training_audit(good)["passed"] is True
    for spoiled in (
        {"terms_never_supervised": ["l_lc"]},  # a head kept alive by its fallback term alone
        {"terms_never_supervised": None},  # a receipt from before the field existed
        {"gradient_audit_passed": False},
        {"nonzero_grad_trainable_tensors": 109, "zero_grad_trainable_tensors": ["x.weight"]},
        {"nonfinite_grad_trainable_tensors": ["stem.0.weight"]},
    ):
        assert check.evaluate_training_audit({**good, **spoiled})["passed"] is False


def _disk_status(ok: bool) -> dict:
    return {"c_drive_free_gb": 40.0, "c_drive_min_gb": 15.0, "c_drive_ok": ok, "ok": ok}


def test_cpu_check_refuses_to_start_when_a_disk_guard_trips(tmp_path: Path, monkeypatch) -> None:
    check = _cpu_check_module()
    monkeypatch.setattr(check.storage, "check_disk_guards", lambda cfg: _disk_status(False))
    out_dir = tmp_path / "never_made"
    with pytest.raises(SystemExit, match="Disk guard tripped"):
        check.main(["--bank-dir", str(tmp_path / "bank"), "--out-dir", str(out_dir)])
    assert not out_dir.exists()
    # Also when the guards pass but the output folder's own disk is nearly full.
    monkeypatch.setattr(check.storage, "check_disk_guards", lambda cfg: _disk_status(True))
    monkeypatch.setattr(check.storage, "free_space_gb", lambda path: 0.5)
    with pytest.raises(SystemExit, match="Disk guard tripped"):
        check.main(["--bank-dir", str(tmp_path / "bank"), "--out-dir", str(out_dir)])
    assert not out_dir.exists()


def test_cpu_check_refuses_an_output_folder_inside_the_repository(tmp_path: Path) -> None:
    check = _cpu_check_module()
    inside = REPO / "tests" / "cpu_check_out_must_not_exist"
    with pytest.raises(SystemExit, match="inside the repository"):
        check.main(["--bank-dir", str(tmp_path / "bank"), "--out-dir", str(inside)])
    assert not inside.exists()


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cpu_check_script_passes_end_to_end_on_the_synthetic_bank(
    trained_tiny, tmp_path: Path, monkeypatch
) -> None:
    check = _cpu_check_module()
    # This host's free space is not what is under test here (the guard has its own tests above).
    monkeypatch.setattr(check.storage, "check_disk_guards", lambda cfg: _disk_status(True))
    out_dir = tmp_path / "cpu_check"
    argv = ["--bank-dir", str(trained_tiny["bank_dir"]), "--out-dir", str(out_dir)]
    argv += [
        "--widths",
        ",".join(str(c) for c in TINY_WIDTHS),
        "--crop-size",
        "32",
        "--updates",
        "2",
    ]
    assert check.main(argv) == 0
    receipt = json.loads(
        (out_dir / check.RECEIPT_NAME).read_text(encoding="utf-8"),
        parse_constant=_refuse_nonstandard_json,
    )
    assert receipt["all_passed"] is True
    assert receipt["disk_guard"]["ok"] is True
    assert receipt["check1_targets_fed"]["eval_parents_excluded"] == ["PHerc0139"]
    check3 = receipt["check3_checkpoint_reload"]
    assert set(check3["max_abs_diff_by_variant"]) == set(check.RELOAD_VARIANTS)
    assert check3["stored_variant_by_slot"] == {v: v for v in check.RELOAD_VARIANTS}
    audit = receipt["training_gradient_audit"]
    assert audit["passed"] is True and audit["terms_never_supervised"] == []
    # The job run trains with activation checkpointing on, as the GPU run does.
    assert receipt["job_run"]["grad_checkpoint"] is True
    assert receipt["config"]["use_grad_checkpoint"] is True


# --- The older pilot job: routing and the signed-bank guard -------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_pilot_job_selects_the_paired_face_model(capsys) -> None:
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_wiring")
    assert pilot_job.main(["--pilot-version", "paired_face", "--dry-test"]) == 0
    out = capsys.readouterr().out
    assert '"dry_test": "PASS"' in out
    assert "checkpoint_reload_max_abs_diff" in out  # printed only by job_stage1_paired_face.py


@pytest.mark.parametrize(
    ("argv", "forwarded"),
    [
        (["--pilot-version", "paired_face", "--max-updates", "5"], ["--max-updates", "5"]),
        (["--pilot-version=paired_face", "--dry-test"], ["--dry-test"]),
        (["--pilot-ver", "paired_face", "--bf16"], ["--bf16"]),
        (["--pilot-v=paired_face", "--max-updates", "3"], ["--max-updates", "3"]),
        (["-h", "--pilot-version", "paired_face"], ["-h"]),
        # Options both jobs share are handed over, not swallowed.
        (
            ["--pilot-version", "paired_face", "--prebuilt-bank-dir", "b", "--dry-test"],
            ["--prebuilt-bank-dir", "b", "--dry-test"],
        ),
        # The last selector wins, as in argparse; scanning stops at "--".
        (["--pilot-version", "v2.0", "--pilot-version", "paired_face"], []),
        (
            ["--pilot-version", "paired_face", "--", "--pilot-version", "v2.0"],
            ["--", "--pilot-version", "v2.0"],
        ),
    ],
)
def test_pilot_job_forwards_every_spelling_of_the_selector(
    monkeypatch, argv: list[str], forwarded: list[str]
) -> None:
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_routing")
    calls: list[list[str]] = []
    monkeypatch.setattr(
        pilot_job, "run_paired_face_job", lambda rest: calls.append(list(rest)) or 0
    )
    assert pilot_job.main(argv) == 0
    assert calls == [forwarded]


def test_pilot_job_hands_over_options_the_stage1_job_reads(tmp_path: Path, monkeypatch) -> None:
    # The forwarded arguments go through the Stage 1 job's own parser into the run it starts.
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_handover")
    stage1_job = _load_job("job_stage1_paired_face.py", "job_stage1_paired_face_handover")
    runs: list[dict] = []
    monkeypatch.setattr(
        stage1_job, "run_stage1_job", lambda **kw: runs.append(kw) or {"wall_seconds": 0.0}
    )
    monkeypatch.setattr(pilot_job, "run_paired_face_job", lambda rest: stage1_job.main(list(rest)))
    bank, out = tmp_path / "bank", tmp_path / "out"
    argv = [
        "--pilot-version",
        "paired_face",
        "--prebuilt-bank-dir",
        str(bank),
        "--out-dir",
        str(out),
    ]
    argv += ["--max-updates", "5", "--bf16", "--device", "cpu", "--no-grad-checkpoint"]
    assert pilot_job.main(argv) == 0
    (run,) = runs
    assert run["bank_dir"] == bank and run["out_dir"] == out
    assert run["cfg"].max_updates == 5 and run["cfg"].use_grad_checkpoint is False
    assert run["use_bf16"] is True and run["device"] == "cpu"


@pytest.mark.parametrize(
    "argv",
    [
        # A selector without its value must not swallow the next option.
        ["--pilot-version", "--bf16", "--pilot-version", "paired_face"],
        ["--pilot-version", "paired_face", "--pilot-version"],
        ["--pilot-version="],
        # A selector naming no known version is an error, wherever it stands.
        ["--pilot-version", "typo", "--pilot-version", "paired_face"],
        ["--pilot-version", "paired_face", "--pilot-version", "typo"],
    ],
    ids=["value_missing_mid", "value_missing_last", "value_empty", "typo_first", "typo_last"],
)
def test_pilot_job_reports_a_malformed_selector_instead_of_routing(
    monkeypatch, capsys, argv: list[str]
) -> None:
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_routing_malformed")
    calls: list[list[str]] = []
    monkeypatch.setattr(
        pilot_job, "run_paired_face_job", lambda rest: calls.append(list(rest)) or 0
    )
    monkeypatch.setattr(
        pilot_job, "run_pilot_pipeline", lambda **kw: pytest.fail(f"trained with {kw}")
    )
    with pytest.raises(SystemExit) as exc:
        pilot_job.main(argv)
    assert exc.value.code == 2
    assert "--pilot-version" in capsys.readouterr().err
    assert calls == []


def test_pilot_job_leaves_ambiguous_and_other_selectors_to_its_own_parser(
    monkeypatch, capsys
) -> None:
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_routing_neg")
    calls: list[list[str]] = []
    monkeypatch.setattr(
        pilot_job, "run_paired_face_job", lambda rest: calls.append(list(rest)) or 0
    )
    # `--p` could be --pilot-version or --prebuilt-bank-dir: the parser refuses it and nothing is routed.
    with pytest.raises(SystemExit) as exc:
        pilot_job.main(["--p", "paired_face"])
    assert exc.value.code == 2
    assert "ambiguous" in capsys.readouterr().err
    # `--a` still means --arm-cu-budget, and an older version still runs the older pipeline.
    seen: dict = {}
    monkeypatch.setattr(
        pilot_job, "run_pilot_pipeline", lambda **kw: seen.update(kw) or {"ok": True}
    )
    assert pilot_job.main(["--a", "3.5", "--pilot-version", "v2.0"]) == 0
    assert seen["arm_cu_budget"] == 3.5 and seen["pilot_version"] == "v2.0"
    assert calls == []


def _write_manifest(bank: Path, manifest: dict) -> Path:
    bank.mkdir()
    (bank / "arm_s_bank_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bank


@pytest.mark.parametrize(
    "manifest",
    [
        {"schema": "ka3d_arm_s_shard_bank_v2_1_det1", "records": []},
        {"schema": "ka3d_arm_s_shard_bank_v2", "all_shards_det1_signed": True, "records": []},
        {
            "schema": "ka3d_arm_s_shard_bank_v2",
            "records": [{"canonicalized_det1": True, "recto_normal_sign_applied": -1}],
        },
        {
            "schema": "ka3d_arm_s_shard_bank_v2",
            "records": [
                {"canonicalized_det1": False},
                {"canonicalized_det1": True, "recto_normal_sign_applied": 1},
            ],
        },
    ],
    ids=["schema_marker", "bank_flag", "record_sign", "mixed_records"],
)
def test_pilot_job_refuses_to_train_the_old_model_on_any_signed_bank(
    tmp_path: Path, manifest: dict
) -> None:
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_guard")
    bank = _write_manifest(
        tmp_path / "bank",
        {"holdout_manifest_sha256": fw.EXPECTED_HOLDOUT_MANIFEST_SHA256, **manifest},
    )
    with pytest.raises(ValueError, match="paired_face"):
        pilot_job.refuse_legacy_model_on_signed_bank(bank, "arm_s")
    # An explicit opt-in keeps a deliberate old-model comparison possible.
    pilot_job.refuse_legacy_model_on_signed_bank(bank, "arm_s", allow=True)


def test_pilot_job_guard_stops_main_before_training_and_passes_unsigned_banks(
    tmp_path: Path,
) -> None:
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_guard_main")
    signed = _write_manifest(
        tmp_path / "signed",
        {
            "schema": "ka3d_arm_s_shard_bank_v2_1_det1",
            "all_shards_det1_signed": True,
            "holdout_manifest_sha256": fw.EXPECTED_HOLDOUT_MANIFEST_SHA256,
            "records": [],
        },
    )
    argv = [
        "--pilot-version",
        "arm_s",
        "--prebuilt-bank-dir",
        str(signed),
        "--work-dir",
        str(tmp_path / "w"),
    ]
    with pytest.raises(ValueError, match="--legacy-model-on-signed-bank"):
        pilot_job.main(argv)
    unsigned = _write_manifest(
        tmp_path / "unsigned",
        {"schema": "ka3d_arm_s_shard_bank_v2", "records": [{"canonicalized_det1": False}]},
    )
    pilot_job.refuse_legacy_model_on_signed_bank(unsigned, "arm_s")


@pytest.mark.parametrize(
    "records",
    [
        # The unsigned 3 December bank: handedness known (+1) on some pieces, no normal signed anywhere.
        [
            {"canonicalized_det1": False, "handedness_det": None},
            {"canonicalized_det1": True, "handedness_det": 1.0},
        ],
        # A synthetic bank from the compact shard writer's defaults.
        [
            {"canonicalized_det1": True, "handedness_det": 1.0},
            {"canonicalized_det1": True, "handedness_det": 1.0},
        ],
    ],
    ids=["3dec_bank_mixed_handedness", "writer_defaults"],
)
def test_pilot_job_guard_lets_the_old_model_train_on_banks_whose_normals_were_never_signed(
    tmp_path: Path, records: list[dict]
) -> None:
    # The compact shard writer marks canonicalized_det1 whenever the scan's handedness is +1; only the
    # signing step marks recto_normal_sign_applied. The full suite caught the first version of this guard
    # refusing such a bank (tests/test_torch_ink3d_arm_s.py builds one and trains the old model on it).
    pilot_job = _load_job("job_ink3d_pilot.py", "job_ink3d_pilot_guard_unsigned")
    bank = _write_manifest(
        tmp_path / "bank", {"schema": "ka3d_arm_s_shard_bank_v2", "records": records}
    )
    assert not pilot_job.bank_has_det1_signed_shards(
        json.loads((bank / "arm_s_bank_manifest.json").read_text(encoding="utf-8"))
    )
    pilot_job.refuse_legacy_model_on_signed_bank(bank, "arm_s")
