"""Torch-free checks of the Colab runner: planning, freeze gating and checkpoint parsing.

The runner imports torch lazily, so these run on the Windows workstation, where PyTorch must
never be installed.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from vesuvius_lab.benchmark import FreezeError

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "scripts" / "colab_blackwell_baseline.py"
PARITY_PATH = REPO_ROOT / "scripts" / "colab_villa_parity_check.py"
CROSS_SCROLL_V1 = REPO_ROOT / "configs" / "benchmarks" / "cross_scroll_v1"
CROSS_SCROLL_V2 = REPO_ROOT / "configs" / "benchmarks" / "cross_scroll_v2"


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("colab_blackwell_baseline", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def parity_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("colab_villa_parity_check", PARITY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_imports_without_torch(runner: ModuleType) -> None:
    assert "torch" not in sys.modules
    assert runner.fi.TTA_CHOICES == (1, 2, 8)


def test_window_plan_for_28_layer_volume(runner: ModuleType) -> None:
    plan = runner.plan_windows(28, 17, [0], 6)
    assert plan["forward"] == [list(range(6, 23))]
    assert plan["reverse"] == [list(range(22, 5, -1))]
    assert plan["feasible_offset_range"] == [-6, 5]
    minus, plus = plan["shifted"]["shifted_minus"], plan["shifted"]["shifted_plus"]
    assert (minus["applied"], minus["clamped"], minus["layers"]) == (-6, False, list(range(17)))
    # +6 does not fit in 28 layers: clamped to +5 and reported as such.
    assert (plus["requested"], plus["applied"], plus["clamped"]) == (6, 5, True)
    assert plus["layers"] == list(range(11, 28))
    # Honest limitation: a shifted 17-of-28 window still holds the nominal surface layer.
    assert minus["contains_nominal_surface"] and plus["contains_nominal_surface"]


def test_window_plan_for_31_layer_volume_and_multi_offset(runner: ModuleType) -> None:
    plan = runner.plan_windows(31, 17, [-2, 0, 2], 6)
    assert [layers[0] for layers in plan["forward"]] == [5, 7, 9]
    assert [layers[0] for layers in plan["reverse"]] == [21, 23, 25]
    assert plan["shifted"]["shifted_minus"]["layers"] == list(range(1, 18))
    assert plan["shifted"]["shifted_plus"]["layers"] == list(range(13, 30))
    assert not plan["shifted"]["shifted_plus"]["clamped"]


def test_window_plan_edge_cases(runner: ModuleType) -> None:
    assert runner.plan_windows(17, 17, [0], 6)["shifted"]["shifted_plus"]["skipped"] is True
    with pytest.raises(ValueError, match="outside the volume depth"):
        runner.plan_windows(28, 17, [-8, 0], 6)


def test_argument_parsing(runner: ModuleType) -> None:
    args = runner.parse_args(
        ["--manifest", "m.json", "--models", "ink_9um,reader_v3", "--z-offsets", "-2,0,2", "--tta", "8"]
    )
    assert args.models == ["ink_9um", "reader_v3"]
    assert args.z_offsets == [-2, 0, 2] and args.tta == 8
    assert runner.parse_args(["--manifest", "m.json"]).z_offsets == [0]
    assert runner.parse_args(["--manifest", "m.json", "--z-offsets=-2,0,2"]).z_offsets == [-2, 0, 2]
    for bad in (
        ["--tta", "4"],
        ["--z-offsets", "0,0"],
        ["--z-offsets", "a"],
        ["--z-offsets"],
        ["--batch-size", "0"],
        ["--batch-size", "-1"],
        ["--patch-size", "0"],
        ["--workers", "0"],
        ["--min-free-gb", "10"],
        ["--min-free-gb", "nan"],
        ["--min-free-gb", "inf"],
        ["--run-id", "../escape"],
        ["--run-id", "a/b"],
        ["--expected-freeze-digest", "nothex"],
        ["--expected-commit", "short"],
        ["--allow-dirty-freeze"],
    ):
        with pytest.raises(SystemExit):
            runner.parse_args(["--manifest", "m.json", *bad])


def test_dry_run_verifies_freeze_and_plans_every_segment(runner: ModuleType, capsys) -> None:
    code = runner.main(["--manifest", str(CROSS_SCROLL_V1 / "manifest.json"), "--dry-run"])
    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["benchmark_id"] == "cross_scroll_v1" and len(plan["freeze_digest"]) == 64
    assert plan["models"] == ["ink_9um", "reader_v3", "argus_v3", "argus_v3_ik_clean"]
    assert len(plan["segments"]) == 6
    depths = {name: window["depth"] for name, window in plan["windows"].items()}
    assert sorted(depths.values()) == [28, 28, 28, 28, 31, 31]
    for window in plan["windows"].values():
        assert len(window["forward"][0]) == 17
        assert window["reverse"][0] == window["forward"][0][::-1]
        assert not window["shifted"]["shifted_minus"]["skipped"]
    assert "torch" not in sys.modules


def test_runner_refuses_a_tampered_or_unsealed_manifest(runner: ModuleType, tmp_path: Path) -> None:
    bench = tmp_path / "cross_scroll_v1"
    shutil.copytree(CROSS_SCROLL_V1, bench)
    manifest_path = bench / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["scoring"]["bacc_threshold"] = 0.42  # "tuning" a threshold after the freeze
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(FreezeError, match="content changed since freeze"):
        runner.main(["--manifest", str(manifest_path), "--dry-run"])

    (bench / "FREEZE.json").unlink()
    with pytest.raises(FreezeError, match="not sealed"):
        runner.main(["--manifest", str(manifest_path), "--dry-run"])


def test_unknown_model_and_empty_selection_are_rejected(runner: ModuleType) -> None:
    manifest = str(CROSS_SCROLL_V1 / "manifest.json")
    with pytest.raises(SystemExit, match="unknown models"):
        runner.main(["--manifest", manifest, "--models", "hecate", "--dry-run"])
    with pytest.raises(SystemExit, match="no segments selected"):
        runner.main(["--manifest", manifest, "--segments", "PHerc9999", "--dry-run"])


def test_inspection_png_shares_one_display_window(runner: ModuleType, tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    ct = rng.integers(40, 200, size=(300, 2000)).astype(np.uint8)
    forward = rng.random((300, 2000)).astype(np.float32) * 0.5 + 0.25
    silent = np.full((300, 2000), 0.25, dtype=np.float32)  # a control with no signal
    out = tmp_path / "png" / "panel.png"
    info = runner.save_inspection_png(
        out,
        ct,
        [("Forward ink", forward), ("Reverse negative control", silent), ("Shifted Z -6 control", silent)],
        pixel_size_um=9.366,
        max_side=500,
    )
    assert info["panels"] == [
        "CT middle slice", "Forward ink", "Reverse negative control", "Shifted Z -6 control",
    ]
    assert info["downscale"] == 0.25
    low, high = info["display_window"]
    assert 0.25 < low < high < 0.75  # median .. 99.5th percentile of the forward map
    image = np.asarray(Image.open(out))
    # Wide segment: four 500 x 75 panels stacked vertically, each under a 20 px title strip.
    assert image.shape == (4 * (75 + 20 + 6), 500)

    def panel(index: int) -> np.ndarray:
        return image[index * 101 + 20 : index * 101 + 95]

    # The silent controls are drawn with the forward map's window, so they render black.
    assert panel(1).mean() > 60 and panel(2).max() == 0 and panel(3).max() == 0
    # 1 cm at 9.366 um/px, downscaled 4x, is a 267 px white bar on the CT panel.
    bar_row = panel(0)[75 - 22 + 3]
    assert int((bar_row[12 : 12 + 267] == 255).sum()) == 267


# --- checkpoint parsing (tensor stand-ins only need a shape) ---------------------------------


def fake_state(features=(32, 64, 128, 256, 320, 320), blocks=(1, 3, 4, 6, 6, 6), stem3d=16):
    """Tensor names and shapes of a vesuvius_unet_3d_stem_2d checkpoint (reader-v3 layout)."""

    def t(*shape):
        return SimpleNamespace(shape=shape)

    enc, dec = "network.shared_encoder", "network.shared_decoder"
    state = {
        "depth_fusion.features.0.weight": t(stem3d, 1, 3, 3, 3),
        "depth_fusion.features.3.weight": t(stem3d, stem3d, 3, 3, 3),
        "depth_fusion.attention_logits.weight": t(1, stem3d, 1, 1, 1),
        f"{enc}.stem.convs.0.conv.weight": t(features[0], 2 * stem3d, 3, 3),
        "network.task_heads.ink.weight": t(1, features[0], 1, 1),
    }
    previous = features[0]
    for i, (width, count) in enumerate(zip(features, blocks)):
        for j in range(count):
            cin = previous if j == 0 else width
            state[f"{enc}.stages.{i}.blocks.{j}.conv1.conv.weight"] = t(width, cin, 3, 3)
            state[f"{enc}.stages.{i}.blocks.{j}.conv2.conv.weight"] = t(width, width, 3, 3)
        previous = width
    n = len(features)
    for i in range(n - 1):
        state[f"{dec}.transpconvs.{i}.weight"] = t(features[n - 1 - i], features[n - 2 - i], 2, 2)
        state[f"{dec}.stages.{i}.convs.0.conv.weight"] = t(features[n - 2 - i], 2 * features[n - 2 - i], 3, 3)
    return state


def test_architecture_is_read_from_checkpoint_tensor_shapes(runner: ModuleType) -> None:
    arch = runner.describe_architecture(fake_state())
    assert arch == {
        "stem_3d_channels": 16,
        "encoder_in_channels": 32,
        "stem_2d_channels": 32,
        "features_per_stage": [32, 64, 128, 256, 320, 320],
        "n_blocks_per_stage": [1, 3, 4, 6, 6, 6],
        "kernel_size": 3,
        "strides": [1, 2, 2, 2, 2, 2],
        "n_conv_per_stage_decoder": [1, 1, 1, 1, 1],
        "out_channels": 1,
    }
    small = runner.describe_architecture(fake_state(features=(16, 32, 64), blocks=(1, 2, 2), stem3d=8))
    assert small["features_per_stage"] == [16, 32, 64] and small["strides"] == [1, 2, 2]

    with pytest.raises(ValueError, match="not a vesuvius_unet_3d_stem_2d state dict"):
        runner.describe_architecture({"encoder.conv1.weight": SimpleNamespace(shape=(1,))})
    missing_tensor = fake_state()
    del missing_tensor["network.shared_encoder.stages.3.blocks.0.conv1.conv.weight"]
    with pytest.raises(ValueError, match="missing 'network.shared_encoder.stages.3.blocks.0"):
        runner.describe_architecture(missing_tensor)
    missing_stage = {k: v for k, v in fake_state().items() if ".shared_encoder.stages.3." not in k}
    with pytest.raises(ValueError, match="not a dense"):
        runner.describe_architecture(missing_stage)


def test_state_dict_cleaning_and_weight_selection(runner: ModuleType) -> None:
    assert runner.clean_state_dict({"module.a": 1, "module.b": 2}) == {"a": 1, "b": 2}
    # Upstream only strips a *uniform* DataParallel prefix.
    assert runner.clean_state_dict({"module.a": 1, "b": 2}) == {"module.a": 1, "b": 2}

    weights = {"w": SimpleNamespace(shape=(1,))}
    assert runner.select_inference_weights({"model": weights, "config": {}})[0] == "model"
    assert runner.select_inference_weights({"model": weights, "ema_model": weights})[0] == "ema_model"
    assert runner.select_inference_weights(weights)[0] == "<root>"
    with pytest.raises(ValueError, match="no model state"):
        runner.select_inference_weights({"config": {}, "step": 3})
    with pytest.raises(ValueError, match="non-empty mapping"):
        runner.select_inference_weights({})


def test_inference_contract_from_checkpoint_config(runner: ModuleType) -> None:
    manifest = json.loads((CROSS_SCROLL_V1 / "manifest.json").read_text(encoding="utf-8"))
    reader_v3 = {
        "crop_size": [17, 384, 384],
        "mixed_precision": "fp16",
        "image_normalization": {"mode": "robust_mad", "percentile_lower": 1.0, "percentile_upper": 99.0},
    }
    contract = runner.read_inference_contract(reader_v3, manifest)
    assert (contract["input_depth"], contract["patch_size"], contract["mixed_precision"]) == (17, 384, "fp16")
    assert runner.read_inference_contract({"patch_size": [17, 128, 128]}, manifest)["patch_size"] == 128
    assert runner.read_inference_contract(None, manifest)["patch_size"] is None

    with pytest.raises(ValueError, match="input depth 21"):
        runner.read_inference_contract({"crop_size": [21, 128, 128]}, manifest)
    with pytest.raises(ValueError, match="square patches"):
        runner.read_inference_contract({"crop_size": [17, 128, 256]}, manifest)
    with pytest.raises(ValueError, match="only robust_mad"):
        runner.read_inference_contract(
            {"crop_size": [17, 128, 128], "image_normalization": {"mode": "divide", "divisor": 255}},
            manifest,
        )
    with pytest.raises(ValueError, match="only robust_mad"):
        runner.read_inference_contract(
            {"crop_size": [17, 128, 128],
             "image_normalization": {"mode": "robust_mad", "percentile_lower": 2, "percentile_upper": 98}},
            manifest,
        )


def test_audit_hardening_guards(runner: ModuleType, tmp_path: Path, capsys) -> None:
    import numpy as np
    from PIL import Image

    # 1. Windows workstation execution is refused without --dry-run.
    with pytest.raises(SystemExit, match="Windows workstation"):
        runner.check_workstation_guard(platform_name="Windows", os_name="nt")
    runner.check_workstation_guard(platform_name="Linux", os_name="posix")

    # 2. Control-shift override marks dry-run non-reportable, and off_sheet=False is explicit.
    code = runner.main(
        [
            "--manifest",
            str(CROSS_SCROLL_V2 / "manifest.json"),
            "--control-shift",
            "1",
            "--dry-run",
        ]
    )
    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["reportable"] is False
    assert any("--control-shift" in r for r in plan["not_reportable_because"])
    assert plan["control_limitation"]["shifted_z_is_off_sheet"] is False
    for window in plan["windows"].values():
        assert window["shifted"]["shifted_minus"]["off_sheet"] is False
        assert window["shifted"]["shifted_plus"]["off_sheet"] is False

    # 3. Effective precision never reports FP16 when autocast is off on CPU.
    cpu_prec = runner.effective_precision_info("fp16", "cpu")
    assert cpu_prec == {
        "requested_amp": "fp16",
        "autocast_enabled": False,
        "effective_amp": "fp32",
    }
    cuda_prec = runner.effective_precision_info("fp16", "cuda")
    assert cuda_prec == {
        "requested_amp": "fp16",
        "autocast_enabled": True,
        "effective_amp": "fp16",
    }

    # 4. Exact alias matching rejects unrelated equal-valued tensors (Codex NIT).
    assert (
        runner.canonical_alias_target("network.shared_encoder.stem.convs.0.all_modules.0.weight")
        == "network.shared_encoder.stem.convs.0.conv.weight"
    )
    assert (
        runner.canonical_alias_target("network.shared_decoder.encoder.stem.convs.0.all_modules.1.bias")
        == "network.shared_encoder.stem.convs.0.norm.bias"
    )
    assert runner.canonical_alias_target("unrelated.extra.weight") is None
    expected_keys = {"network.shared_encoder.stem.convs.0.conv.weight"}
    t = np.ones((2, 2), dtype=np.float32)
    aliases, unexplained = runner.classify_extra_keys(
        expected_keys,
        {
            "network.shared_encoder.stem.convs.0.conv.weight": t,
            "network.shared_encoder.stem.convs.0.all_modules.0.weight": t.copy(),
            "rogue.head.weight": t.copy(),
        },
        equal_fn=np.array_equal,
    )
    assert aliases == ["network.shared_encoder.stem.convs.0.all_modules.0.weight"]
    assert unexplained == ["rogue.head.weight"]

    # 5. Formatting None metrics (empty/single-class ROI) prints NA instead of raising TypeError.
    line = runner.format_done_line(
        "PHerc0841/seg",
        "ink_9um",
        {
            "seconds": {"total": 1.2},
            "vram": None,
            "metrics": {
                "forward": {
                    "n_ink": 0,
                    "n_pixels": 100,
                    "auc": None,
                    "bacc@0.5": None,
                    "dice_best": None,
                    "bg_at_80_recall": None,
                }
            },
            "reverse_depth_auc": None,
        },
    )
    assert "AUC NA" in line and "n=0/100" in line

    # 6. Blinded panels omit condition/model/scroll text and use unpredictable random IDs.
    ct = np.full((64, 64), 120, dtype=np.uint8)
    maps = {
        "forward": np.full((64, 64), 0.7, dtype=np.float32),
        "reverse": np.full((64, 64), 0.3, dtype=np.float32),
    }
    blinded = runner.save_blinded_panels(
        tmp_path / "blinded",
        ct,
        maps,
        sample_id="PHerc0841",
        segment_id="seg1",
        model_name="argus_v3",
    )
    blinded_second = runner.save_blinded_panels(
        tmp_path / "blinded2",
        ct,
        maps,
        sample_id="PHerc0841",
        segment_id="seg1",
        model_name="argus_v3",
    )
    assert len(blinded) == 2
    assert {b["opaque_id"] for b in blinded} != {b["opaque_id"] for b in blinded_second}
    for item in blinded:
        assert "forward" not in item["file"] and "reverse" not in item["file"]
        assert "argus" not in item["file"] and "PHerc" not in item["file"]
        assert Image.open(tmp_path / item["file"]).size == (64, 64)

    # 7. Strict parity receipt verification rejects contradictory, missing-evidence, CPU, or
    #    tolerance-exceeding receipts (Codex BLOCKER 2).
    manifest = json.loads((CROSS_SCROLL_V2 / "manifest.json").read_text(encoding="utf-8"))
    freeze = json.loads((CROSS_SCROLL_V2 / "FREEZE.json").read_text(encoding="utf-8"))
    code_hashes = {"scripts/colab_blackwell_baseline.py": "a" * 64}

    def good_receipt() -> dict:
        return {
            "all_passed": True,
            "villa_commit": runner.VILLA_PINNED_COMMIT,
            "freeze_digest": freeze["freeze_digest"],
            "code_sha256": dict(code_hashes),
            "environment": {
                "device": "cuda",
                "gpu": "NVIDIA RTX PRO 6000 Blackwell",
                "cudnn_deterministic": True,
                "cudnn_benchmark": False,
                "cuda_matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
            },
            "models": {
                "ink_9um": {
                    "passed": True,
                    "effective_amp": "fp16",
                    "replay_match": True,
                    "replay_run1_sha256": "1" * 64,
                    "replay_run2_sha256": "1" * 64,
                    "checkpoint_sha256": manifest["checkpoints"]["ink_9um"]["sha256"],
                    "fp32": {
                        "passed": True,
                        "diffs": {
                            "depth_fusion_max_abs": 1e-7,
                            "depth_fusion_mean_abs": 1e-8,
                            "logits_max_abs": 1e-6,
                            "logits_mean_abs": 1e-7,
                            "probs_max_abs": 1e-7,
                            "probs_mean_abs": 1e-8,
                        },
                    },
                    "deployment_amp": {
                        "passed": True,
                        "diffs": {
                            "depth_fusion_max_abs": 1e-4,
                            "depth_fusion_mean_abs": 1e-5,
                            "logits_max_abs": 5e-4,
                            "logits_mean_abs": 5e-5,
                            "probs_max_abs": 1e-4,
                            "probs_mean_abs": 1e-5,
                        },
                    },
                }
            },
        }

    receipt_path = tmp_path / "parity_receipt.json"
    receipt_path.write_text(json.dumps(good_receipt()), encoding="utf-8")
    link = runner.verify_parity_receipt(
        receipt_path,
        expected_freeze_digest=freeze["freeze_digest"],
        required_models=["ink_9um"],
        expected_checkpoints=manifest["checkpoints"],
        expected_code_sha256=code_hashes,
    )
    assert link["models_verified"] == ["ink_9um"]
    assert link["verified_effective_amp"] == {"ink_9um": "fp16"}

    def assert_receipt_rejected(mutator, match: str) -> None:
        bad = good_receipt()
        mutator(bad)
        receipt_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            runner.verify_parity_receipt(
                receipt_path,
                expected_freeze_digest=freeze["freeze_digest"],
                required_models=["ink_9um"],
                expected_checkpoints=manifest["checkpoints"],
                expected_code_sha256=code_hashes,
            )

    assert_receipt_rejected(
        lambda r: r["models"]["ink_9um"]["fp32"].update(passed=False), "fp32 comparison"
    )
    assert_receipt_rejected(
        lambda r: r["models"]["ink_9um"]["deployment_amp"]["diffs"].update(logits_max_abs=0.1),
        "exceeds tolerance",
    )
    assert_receipt_rejected(
        lambda r: r["models"]["ink_9um"].update(replay_run2_sha256="2" * 64), "unequal"
    )
    assert_receipt_rejected(
        lambda r: r["models"]["ink_9um"].pop("fp32"), "fp32 comparison"
    )
    assert_receipt_rejected(
        lambda r: r["environment"].update(device="cpu"), "CUDA GPU"
    )
    assert_receipt_rejected(
        lambda r: r["models"]["ink_9um"].update(effective_amp="fp32"), "expected 'fp16'"
    )
    assert_receipt_rejected(
        lambda r: r["code_sha256"].update({"scripts/colab_blackwell_baseline.py": "b" * 64}),
        "code_sha256",
    )
    assert_receipt_rejected(
        lambda r: r["models"]["ink_9um"]["fp32"]["diffs"].update(logits_mean_abs=1.0),
        "exceeds logits_max_abs",
    )
    assert_receipt_rejected(
        lambda r: r["models"]["ink_9um"]["fp32"]["diffs"].pop("logits_mean_abs"),
        "logits_mean_abs is missing",
    )
    # Non-finite mean_abs passed directly to _verify_parity_mode_report is also rejected.
    bad_mode = good_receipt()["models"]["ink_9um"]["fp32"]
    bad_mode["diffs"]["logits_mean_abs"] = float("inf")
    with pytest.raises(ValueError, match="finite non-negative"):
        runner._verify_parity_mode_report(
            "fp32",
            bad_mode,
            runner.PARITY_FP32_TOLERANCES,
            receipt_path=receipt_path,
            model_name="ink_9um",
        )


def test_gpu_mismatch_blocks_before_s3_preflight_and_preflight_checks_pinned_level(
    runner: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    manifest = json.loads((CROSS_SCROLL_V2 / "manifest.json").read_text(encoding="utf-8"))
    freeze = json.loads((CROSS_SCROLL_V2 / "FREEZE.json").read_text(encoding="utf-8"))
    code_hashes = runner.benchmark.code_file_digests(REPO_ROOT)

    # 1. Preflight must reject a live label level != frozen pinned level OR missing pins
    #    BEFORE reading ANY CT or label pixel (zero reads).
    seg = manifest["tiers"]["quantitative_never_seen"]["segments"][0]
    read_calls: list[str] = []

    class FakeArr:
        shape = (28, 4220, 4760)

        def __getitem__(self, _idx):
            read_calls.append("read")
            return 0

    fake_zarr = types.SimpleNamespace(__version__="3.1.0")
    monkeypatch.setitem(sys.modules, "zarr", fake_zarr)
    monkeypatch.setattr(runner, "open_s3_array", lambda _u, _c="": FakeArr())
    monkeypatch.setattr(
        runner, "label_levels", lambda _u: {"0": (8440, 9520), "1": (4220, 4760), "2": (2110, 2380)}
    )
    with pytest.raises(
        RuntimeError, match="preflight: picked label level '1' != frozen inventory level '2'"
    ):
        runner.preflight_runtime_and_s3([("quantitative_never_seen", seg)], manifest)
    assert read_calls == []

    # Missing CT or label inventory pins must also abort with zero pixel reads.
    seg_no_sv_pin = {k: v for k, v in seg.items() if k != "surface_volume_inventory"}
    with pytest.raises(RuntimeError, match="missing pinned surface_volume_inventory"):
        runner.preflight_runtime_and_s3([("quantitative_never_seen", seg_no_sv_pin)], manifest)
    assert read_calls == []

    seg_no_lb_pin = {**seg, "labels": {k: v for k, v in seg["labels"].items() if k != "inventory"}}
    with pytest.raises(RuntimeError, match="missing pinned labels.inventory"):
        runner.preflight_runtime_and_s3([("quantitative_never_seen", seg_no_lb_pin)], manifest)
    assert read_calls == []

    # 2. Mismatched live GPU must abort BEFORE preflight_runtime_and_s3 is ever called.
    monkeypatch.setattr(runner, "check_workstation_guard", lambda **_kw: None)
    monkeypatch.setattr(
        runner.benchmark,
        "git_freeze_state",
        lambda _p: {
            "state": "committed",
            "head": "a" * 40,
            "top_level": str(REPO_ROOT),
            "benchmark_clean": True,
            "repo_clean": True,
            "detail": "",
        },
    )
    monkeypatch.setattr(runner, "check_target_free_space_before_mkdir", lambda _t, _m: {})
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda _i: "NVIDIA T4",
        ),
        device=lambda name: types.SimpleNamespace(type=name),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    preflight_called = False

    def boom(*_args, **_kwargs):
        nonlocal preflight_called
        preflight_called = True
        raise AssertionError("preflight must not run before GPU match")

    monkeypatch.setattr(runner, "preflight_runtime_and_s3", boom)
    receipt_path = tmp_path / "parity.json"
    receipt_path.write_text(
        json.dumps(
            {
                "all_passed": True,
                "villa_commit": runner.VILLA_PINNED_COMMIT,
                "freeze_digest": freeze["freeze_digest"],
                "code_sha256": code_hashes,
                "environment": {
                    "device": "cuda",
                    "gpu": "NVIDIA RTX PRO 6000 Blackwell",
                    "cudnn_deterministic": True,
                    "cudnn_benchmark": False,
                    "cuda_matmul_allow_tf32": False,
                    "cudnn_allow_tf32": False,
                },
                "models": {
                    "ink_9um": {
                        "passed": True,
                        "effective_amp": "fp16",
                        "replay_match": True,
                        "replay_run1_sha256": "1" * 64,
                        "replay_run2_sha256": "1" * 64,
                        "checkpoint_sha256": manifest["checkpoints"]["ink_9um"]["sha256"],
                        "fp32": {
                            "passed": True,
                            "diffs": {
                                "depth_fusion_max_abs": 1e-7,
                                "depth_fusion_mean_abs": 1e-8,
                                "logits_max_abs": 1e-6,
                                "logits_mean_abs": 1e-7,
                                "probs_max_abs": 1e-7,
                                "probs_mean_abs": 1e-8,
                            },
                        },
                        "deployment_amp": {
                            "passed": True,
                            "diffs": {
                                "depth_fusion_max_abs": 1e-4,
                                "depth_fusion_mean_abs": 1e-5,
                                "logits_max_abs": 5e-4,
                                "logits_mean_abs": 5e-5,
                                "probs_max_abs": 1e-4,
                                "probs_mean_abs": 1e-5,
                            },
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="Target GPU mismatch"):
        runner.main(
            [
                "--manifest",
                str(CROSS_SCROLL_V2 / "manifest.json"),
                "--expected-freeze-digest",
                freeze["freeze_digest"],
                "--expected-commit",
                "a" * 40,
                "--parity-receipt",
                str(receipt_path),
                "--models",
                "ink_9um",
                "--out-dir",
                str(tmp_path / "out"),
                "--checkpoint-dir",
                str(tmp_path / "ckpt"),
            ]
        )
    assert not preflight_called


def test_admission_gate_blocks_missing_pins_before_s3(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even on Linux with clean git, omitting --parity-receipt / pins MUST abort before S3 preflight.
    monkeypatch.setattr(runner, "check_workstation_guard", lambda **_kw: None)
    monkeypatch.setattr(
        runner.benchmark,
        "git_freeze_state",
        lambda _p: {
            "state": "committed",
            "head": "a" * 40,
            "top_level": str(REPO_ROOT),
            "benchmark_clean": True,
            "repo_clean": True,
            "detail": "",
        },
    )
    preflight_called = False

    def boom(*_args, **_kwargs):
        nonlocal preflight_called
        preflight_called = True
        raise AssertionError("S3 preflight should never be reached")

    monkeypatch.setattr(runner, "preflight_runtime_and_s3", boom)
    freeze = json.loads((CROSS_SCROLL_V2 / "FREEZE.json").read_text(encoding="utf-8"))
    with pytest.raises(SystemExit, match="mandatory pre-holdout admission gates"):
        runner.main(
            [
                "--manifest",
                str(CROSS_SCROLL_V2 / "manifest.json"),
                "--expected-freeze-digest",
                freeze["freeze_digest"],
                "--expected-commit",
                "a" * 40,
            ]
        )
    assert not preflight_called


def test_load_labels_rejects_unverified_pyramid_level(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = json.loads((CROSS_SCROLL_V2 / "manifest.json").read_text(encoding="utf-8"))
    seg = manifest["tiers"]["quantitative_never_seen"]["segments"][0]
    # Live pyramid where level "1" is closest to native (4220, 4760), while manifest pins level "2".
    monkeypatch.setattr(
        runner, "label_levels", lambda _uri: {"0": (8440, 9520), "1": (4220, 4760), "2": (2110, 2380)}
    )
    with pytest.raises(RuntimeError, match="does not match frozen inventory level"):
        runner.load_labels(seg)


def test_published_parity_slices_roi_and_checks_full_shape(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    full_pub = np.arange(100 * 120, dtype=np.uint32).reshape(100, 120) % 256
    full_pub = full_pub.astype(np.uint8)
    monkeypatch.setattr(runner, "read_published_tiff", lambda _uri: full_pub)
    roi = [20, 60, 30, 90]
    sub = full_pub[20:60, 30:90].astype(np.float32) / 255.0
    out = runner.published_parity(
        "s3://vesuvius-challenge-open-data/fake.tif",
        {"forward": sub, "reverse": np.zeros_like(sub)},
        roi=roi,
        expected_native_hw=(100, 120),
    )
    assert out["available"] is True and out["roi"] == roi
    assert out["forward"]["comparable"] is True
    assert out["forward"]["mean_abs_diff_levels"] == 0.0
    assert out["closest_direction"] == "forward"

    # Full published TIFF shape mismatch vs parent grid must NOT be declared comparable on ROI.
    mismatch = runner.published_parity(
        "s3://vesuvius-challenge-open-data/fake.tif",
        {"forward": sub, "reverse": np.zeros_like(sub)},
        roi=roi,
        expected_native_hw=(200, 240),
    )
    assert mismatch["forward"]["comparable"] is False


def test_parity_script_rejects_nan_min_free_and_builds_synthetic_batch(
    parity_mod: ModuleType,
) -> None:
    with pytest.raises(SystemExit):
        parity_mod.parse_args(
            ["--manifest", "m.json", "--villa-src", "v", "--min-free-gb", "nan"]
        )
    batch = parity_mod.make_synthetic_input_batch(17, 64, seed=0, batch_size=2)
    assert batch.shape == (2, 1, 17, 64, 64)
    assert "torch" not in sys.modules


def test_colab_driver_times_out_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    driver_path = REPO_ROOT / "scripts" / "colab_pipeline" / "colab_driver.py"
    spec = importlib.util.spec_from_file_location("colab_driver", driver_path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"])

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        driver.run_colab(["sessions"], timeout=0.5)
    assert exc.value.code == 124
