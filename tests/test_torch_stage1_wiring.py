"""Stage-1 paired-face wiring: checkpoint reload, gradient audit, receipt fields, the CPU check's pass rules
and the old pilot job's routing. Each check is paired with a fault it must catch."""

from __future__ import annotations

import importlib.util
import json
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
        )
        assert rt["passed"] is True, rt["problems"]
        assert rt["problems"] == []
        assert rt["max_abs_diff"] == 0.0
        assert rt["state_dict_identical"] is True
        assert rt["variant"] == variant
        assert set(st1._GEOMETRY_OUTPUT_KEYS) | set(st1._INK_OUTPUT_KEYS) <= set(
            rt["per_output_max_abs_diff"]
        )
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
    if fault in ("one_tensor_changed", "dtype_only"):
        assert rt["state_dict_identical"] is False
    if fault == "dtype_only":
        assert "dtype torch.float64, expected torch.float32" in rt["problems"][0]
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


# --- Receipt, loss weights and gradient audit ---------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_receipt_records_optimizer_batch_loss_weights_draws_and_gradient_audit(
    trained_tiny,
) -> None:
    rx = trained_tiny["res"]["receipt"]
    hp = rx["resolved_hyperparameters"]
    assert hp["optimizer"] == "AdamW"
    assert hp["micro_batch_size"] == 1
    assert hp["effective_batch_size"] == 2
    assert hp["ink_preferring_micro_step_share"] == 0.5
    assert hp["loss_weights"] == LOSS_WEIGHTS_AT_1D2ED4A
    assert hp["model_kwargs"]["widths"] == list(TINY_WIDTHS)
    n_total = rx["total_trainable_tensors"]
    assert 0 < rx["nonzero_grad_trainable_tensors"] <= n_total
    assert rx["nonzero_grad_trainable_tensors"] + len(rx["zero_grad_trainable_tensors"]) == n_total
    assert rx["nonfinite_grad_trainable_tensors"] == []
    pools = rx["sampling_pools"]
    n_draws = 2 * 2  # updates x micro-steps
    assert sum(pools["shard_draw_counts"].values()) == n_draws
    assert sum(pools["parent_draw_counts"].values()) == n_draws
    included = {
        trained_tiny["tr_recs"][i]["rel_shard"] for i in trained_tiny["res"]["included_indices"]
    }
    assert set(pools["shard_draw_counts"]) <= included
    json.dumps(rx)  # the receipt must stay JSON-serialisable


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


# --- The CPU wiring check's pass rules ----------------------------------------------------------------------


def _cpu_check_module():
    return _load_script(
        REPO / "scripts" / "stage1_cpu_wiring_check.py", "stage1_cpu_wiring_check_test"
    )


def _check_pieces(check, trained, model) -> list[dict]:
    cfg = _tiny_cfg()
    return [
        check.check_piece(model, trained["tr_bank"][i], trained["tr_recs"][i], cfg, 11 + i)
        for i in trained["res"]["included_indices"]
    ]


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


def _perfect_piece(name: str, *, rot90_heads: tuple[str, ...] | None = None) -> dict:
    """A check_piece record in which every term is supervised and reaches its intended heads and the trunk."""
    check = _cpu_check_module()
    terms = {
        t: {
            "supervising_voxels": 1,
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
    assert check.evaluate_reload({v: dict(good) for v in check.RELOAD_VARIANTS})["passed"] is True
    assert check.evaluate_reload({})["passed"] is False
    assert check.evaluate_reload({"raw_final": dict(good), "ema": dict(good)})["passed"] is False
    for spoiled in (
        {"state_dict_identical": False},
        {"max_abs_diff": 1e-7},
        {"passed": False, "error": "x"},
    ):
        rx = {v: dict(good) for v in check.RELOAD_VARIANTS}
        rx["ema"].update(spoiled)
        assert check.evaluate_reload(rx)["passed"] is False


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_cpu_check_script_passes_end_to_end_on_the_synthetic_bank(
    trained_tiny, tmp_path: Path
) -> None:
    check = _cpu_check_module()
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
    receipt = json.loads((out_dir / check.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["all_passed"] is True
    assert receipt["check1_targets_fed"]["eval_parents_excluded"] == ["PHerc0139"]
    assert set(receipt["check3_checkpoint_reload"]["max_abs_diff_by_variant"]) == set(
        check.RELOAD_VARIANTS
    )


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
        (["--pilot-v=paired_face", "--n-updates", "3"], ["--n-updates", "3"]),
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
