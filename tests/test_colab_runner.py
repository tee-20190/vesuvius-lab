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
CROSS_SCROLL_V1 = REPO_ROOT / "configs" / "benchmarks" / "cross_scroll_v1"


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("colab_blackwell_baseline", RUNNER_PATH)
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
    for bad in (["--tta", "4"], ["--z-offsets", "0,0"], ["--z-offsets", "a"], ["--z-offsets"]):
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
