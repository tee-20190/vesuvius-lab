"""Unit tests for Full-3D GroupNorm ResUNet + DepthAttentionCollapse (src/vesuvius_lab/models_3d.py).

PyTorch-exercising tests run inside an isolated child interpreter when ``torch`` is not yet loaded
in the parent pytest process, preserving the repository's lazy-import contract verified by
``tests/test_retrieval_eval.py`` and ``tests/test_stage1_runner.py`` (``"torch" not in sys.modules``).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import models_3d as m3

_SUBPROC_ENV_FLAG = "_VESUVIUS_MODELS_3D_IN_SUBPROCESS"


def _run_torch_isolated(fn_name: str, *, tmp_path: Path | None = None) -> None:
    """Execute ``fn_name`` on real PyTorch without polluting parent ``sys.modules['torch']``."""
    if os.environ.get(_SUBPROC_ENV_FLAG) == "1" or "torch" in sys.modules:
        fn = globals()[fn_name]
        if tmp_path is not None:
            fn(tmp_path)
        else:
            fn()
        return

    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed in this environment")

    script = (
        "import importlib.util, json, sys\n"
        "from pathlib import Path\n"
        f"mod_path = Path({json.dumps(str(Path(__file__).resolve()))})\n"
        "spec = importlib.util.spec_from_file_location('_models_3d_subproc_test', mod_path)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"fn = getattr(mod, {json.dumps(fn_name)})\n"
        + (f"fn(Path({json.dumps(str(tmp_path))}))\n" if tmp_path is not None else "fn()\n")
    )
    env = dict(os.environ)
    env[_SUBPROC_ENV_FLAG] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(
            f"Isolated PyTorch test {fn_name} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_choose_group_norm_groups_and_config_validation() -> None:
    assert m3.choose_group_norm_groups(32) == 32
    assert m3.choose_group_norm_groups(384) == 32
    assert m3.choose_group_norm_groups(24) == 24
    assert m3.choose_group_norm_groups(12, max_groups=8) == 6
    assert m3.choose_group_norm_groups(1) == 1
    with pytest.raises(ValueError, match="channels"):
        m3.choose_group_norm_groups(0)

    cfg = m3.Full3DResUNetConfig.from_dict({"widths": [8, 16], "blocks_per_stage": [1, 1], "aux_fiber_channels": 2})
    assert cfg.widths == (8, 16)
    assert cfg.blocks_per_stage == (1, 1)
    assert len(cfg.dropout_per_stage) == 2

    with pytest.raises(ValueError, match="aux_fiber_channels"):
        m3.Full3DResUNetConfig(aux_fiber_channels=3).validate()


def test_compute_orthogonal_fiber_targets_distinguishes_vertical_and_horizontal_fibers() -> None:
    yy, xx = np.indices((64, 64), dtype=np.float32)
    valid = np.ones((64, 64), dtype=bool)
    valid[:4, :] = False

    # Pure vertical ridges (intensity varies along X -> high |dI/dx| -> channel 0 dominates)
    v_plane = np.sin(2.0 * np.pi * xx / 8.0)
    v_slab = np.broadcast_to(v_plane[None], (17, 64, 64)).copy()
    v_tgt = m3.compute_orthogonal_fiber_targets(v_slab, valid)
    assert v_tgt.shape == (2, 64, 64) and v_tgt.dtype == np.float32
    assert float(v_tgt.min()) >= 0.0 and float(v_tgt.max()) <= 1.0
    assert float(v_tgt[:, :4, :].max()) == 0.0  # invalid region zeroed
    assert float(v_tgt[0, 10:-10, 10:-10].mean()) > 0.65
    assert float(v_tgt[1, 10:-10, 10:-10].mean()) < 0.05

    # Pure horizontal ridges (intensity varies along Y -> high |dI/dy| -> channel 1 dominates)
    h_plane = np.sin(2.0 * np.pi * yy / 8.0)
    h_slab = np.broadcast_to(h_plane[None], (17, 64, 64)).copy()
    h_tgt = m3.compute_orthogonal_fiber_targets(h_slab, valid)
    assert float(h_tgt[1, 10:-10, 10:-10].mean()) > 0.65
    assert float(h_tgt[0, 10:-10, 10:-10].mean()) < 0.05


def _impl_default_full3d_architecture_param_budget_zero_batchnorm_and_full_z_preservation() -> None:
    from torch import nn

    cfg = m3.Full3DResUNetConfig()
    model = m3.build_full3d_gn_resunet(cfg)

    n_params = sum(p.numel() for p in model.parameters())
    assert 40_000_000 <= n_params <= 65_000_000, f"unexpected Full-3D param count: {n_params:,}"

    # Strictly zero BatchNorm anywhere in the network (GroupNorm only)
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    bn_mods = [name for name, mod in model.named_modules() if isinstance(mod, bn_types)]
    assert bn_mods == [], f"found forbidden BatchNorm layers: {bn_mods}"
    gn_mods = [name for name, mod in model.named_modules() if isinstance(mod, nn.GroupNorm)]
    assert len(gn_mods) >= 20

    # Every Conv3d / AvgPool3d stride preserves full Z depth (stride_z == 1)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv3d):
            assert mod.stride[0] == 1, f"{name} downsampled Z with stride={mod.stride}"
        elif isinstance(mod, nn.AvgPool3d):
            s0 = mod.stride[0] if isinstance(mod.stride, tuple) else mod.stride
            assert s0 == 1, f"{name} pooled Z with stride={mod.stride}"

    # Initialized ink head bias sits at mild negative prior (~p=0.12)
    assert float(model.depth_collapse.ink_head_3d.bias.item()) == pytest.approx(-2.0)


def test_default_full3d_architecture_param_budget_zero_batchnorm_and_full_z_preservation() -> None:
    _run_torch_isolated("_impl_default_full3d_architecture_param_budget_zero_batchnorm_and_full_z_preservation")


def _impl_full3d_forward_backward_grad_checkpointing_aux_head_and_bf16() -> None:
    import torch

    torch.manual_seed(7)
    cfg = m3.Full3DResUNetConfig.from_dict(
        {
            "input_depth": 17,
            "widths": [8, 16, 24],
            "blocks_per_stage": [1, 1, 1],
            "dropout_per_stage": [0.0, 0.0, 0.0],
            "aux_fiber_channels": 2,
            "grad_checkpointing": False,
        }
    )
    model_plain = m3.build_full3d_gn_resunet(cfg)
    model_ckpt = m3.build_full3d_gn_resunet(
        m3.Full3DResUNetConfig.from_dict({**cfg.to_dict(), "grad_checkpointing": True})
    )
    model_ckpt.load_state_dict(copy.deepcopy(model_plain.state_dict()), strict=True)

    x_plain = torch.randn(2, 1, 17, 32, 32)
    x_ckpt = x_plain.clone()

    # Plain forward/backward with auxiliary orthogonal fiber head
    model_plain.train()
    aux_plain = model_plain(x_plain, return_aux=True)
    assert aux_plain["logits"].shape == (2, 1, 32, 32)
    assert aux_plain["logits_3d"].shape == (2, 1, 17, 32, 32)
    assert aux_plain["depth_weights"].shape == (2, 1, 17, 32, 32)
    assert aux_plain["fiber_logits"].shape == (2, 2, 32, 32)
    assert torch.allclose(aux_plain["depth_weights"].sum(dim=2), torch.ones(2, 1, 32, 32), atol=1e-5)

    loss_plain = aux_plain["logits"].pow(2).mean() + 0.2 * aux_plain["fiber_logits"].pow(2).mean()
    loss_plain.backward()

    # Every single trainable tensor (including depth_coordinate_scale and fiber_head_3d) has finite non-None grad
    for name, p in model_plain.named_parameters():
        assert p.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"zero gradient for {name}"

    # Gradient checkpointing gives identical outputs and gradients
    model_ckpt.train()
    aux_ckpt = model_ckpt(x_ckpt, return_aux=True)
    assert torch.allclose(aux_ckpt["logits"], aux_plain["logits"], atol=1e-5)
    assert torch.allclose(aux_ckpt["fiber_logits"], aux_plain["fiber_logits"], atol=1e-5)
    loss_ckpt = aux_ckpt["logits"].pow(2).mean() + 0.2 * aux_ckpt["fiber_logits"].pow(2).mean()
    loss_ckpt.backward()
    for (n1, p1), (_n2, p2) in zip(model_plain.named_parameters(), model_ckpt.named_parameters(), strict=True):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"grad mismatch under checkpointing for {n1}"

    # Default return_aux=False returns [B, 1, H, W] logits tensor directly (villa_reader / stress_bench drop-in)
    model_plain.eval()
    with torch.inference_mode():
        logits_only = model_plain(x_plain)
    assert logits_only.shape == (2, 1, 32, 32) and torch.isfinite(logits_only).all()

    # bfloat16 autocast safety (no NaN/Inf in DepthAttentionCollapse softmax or backward pass)
    model_plain.train()
    model_plain.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = model_plain(x_plain, return_aux=True)
        loss_bf16 = out_bf16["logits"].float().pow(2).mean() + 0.2 * out_bf16["fiber_logits"].float().pow(2).mean()
    assert torch.isfinite(out_bf16["logits"]).all()
    assert torch.allclose(out_bf16["depth_weights"].sum(dim=2), torch.ones(2, 1, 32, 32), atol=1e-4)
    loss_bf16.backward()
    for name, p in model_plain.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"non-finite bf16 grad for {name}"


def test_full3d_forward_backward_grad_checkpointing_aux_head_and_bf16() -> None:
    _run_torch_isolated("_impl_full3d_forward_backward_grad_checkpointing_aux_head_and_bf16")


def _impl_depth_attention_collapse_z_shift_equivariance_and_polarity_coordinate_bias() -> None:
    import torch

    cfg = m3.Full3DResUNetConfig.from_dict({"input_depth": 17, "widths": [4, 8], "blocks_per_stage": [1, 1]})
    model = m3.build_full3d_gn_resunet(cfg)
    dc = model.depth_collapse

    with torch.no_grad():
        dc.attn_conv.weight.zero_()
        dc.attn_conv.bias.zero_()
        dc.attn_conv.weight[0, 0, 0, 0, 0] = 6.0  # attends strongly to channel 0 peaks
        dc.ink_head_3d.weight.zero_()
        dc.ink_head_3d.bias.zero_()
        dc.ink_head_3d.weight[0, 1, 0, 0, 0] = 2.5  # reads ink score from channel 1 at attended depth
        dc.depth_coordinate_scale.zero_()  # pure Z-shift-equivariant mode

    feat_a = torch.zeros(1, 4, 17, 8, 8)
    feat_a[:, 0, 6, :, :] = 1.0  # sheet peak at z=6
    feat_a[:, 1, 6, :, :] = 1.5  # ink signal co-located at z=6

    feat_b = torch.zeros(1, 4, 17, 8, 8)
    feat_b[:, 0, 8, :, :] = 1.0  # sheet peak shifted by +2 -> z=8
    feat_b[:, 1, 8, :, :] = 1.5  # ink signal co-located at z=8

    with torch.inference_mode():
        log_a, _l3_a, w_a, _ = dc(feat_a)
        log_b, _l3_b, w_b, _ = dc(feat_b)

    # Attention peak tracks exact +2 depth shift and collapsed 2D ink logit is strictly Z-shift invariant!
    assert int(w_a[0, 0, :, 4, 4].argmax().item()) == 6
    assert int(w_b[0, 0, :, 4, 4].argmax().item()) == 8
    assert torch.allclose(log_a, log_b, atol=1e-5)

    # Enabling learnable depth_coordinate_scale breaks front-vs-back symmetry (polarity awareness)
    with torch.no_grad():
        dc.depth_coordinate_scale.fill_(2.0)
        # Equal attention feature peaks at mirrored depths z=4 (front) and z=12 (back) with opposite ink values
        feat_sym = torch.zeros(1, 4, 17, 4, 4)
        feat_sym[:, 0, 4, :, :] = 1.0
        feat_sym[:, 1, 4, :, :] = -1.0
        feat_sym[:, 0, 12, :, :] = 1.0
        feat_sym[:, 1, 12, :, :] = 1.0
        log_fwd, _, _, _ = dc(feat_sym)
        log_rev, _, _, _ = dc(torch.flip(feat_sym, dims=[2]))
    assert float(log_fwd.mean().item()) > 0.5
    assert float(log_rev.mean().item()) < -0.5


def test_depth_attention_collapse_z_shift_equivariance_and_polarity_coordinate_bias() -> None:
    _run_torch_isolated("_impl_depth_attention_collapse_z_shift_equivariance_and_polarity_coordinate_bias")


def _impl_export_and_load_full3d_checkpoint_weights_only_and_ema_parity(tmp_path: Path) -> None:
    import torch

    torch.manual_seed(11)
    cfg = m3.Full3DResUNetConfig.from_dict(
        {"input_depth": 17, "widths": [8, 16], "blocks_per_stage": [1, 1], "aux_fiber_channels": 2}
    )
    model = m3.build_full3d_gn_resunet(cfg).eval()
    ema_state = {k: (v.detach().float().clone() + 0.05) for k, v in model.state_dict().items()}

    ckpt_path = tmp_path / "full3d_pilot.pth"
    report = m3.export_full3d_checkpoint(
        model,
        ckpt_path,
        step=50,
        patch_size=64,
        training_meta={"run_id": "unit_full3d"},
        ema_state=ema_state,
        verify_reload=True,
    )
    assert report["full3d_reload"]["verified"] is True
    assert report["full3d_reload"]["container"] == "ema_model"
    assert report["full3d_reload"]["patch"] == 64
    assert report["full3d_reload"]["depth"] == 17

    # Reload prefers ema_model and matches EMA forward pass bit-for-bit
    reloaded = m3.load_full3d_model(ckpt_path, expected_sha256=report["sha256"], device="cpu")
    assert reloaded["family"] == m3.MODEL_TYPE_FULL3D_GN_RESUNET
    assert reloaded["container"] == "ema_model"
    assert reloaded["step"] == 50

    ema_model = m3.build_full3d_gn_resunet(cfg).eval()
    ema_model.load_state_dict(ema_state, strict=True)
    x = torch.randn(1, 1, 17, 32, 32)
    with torch.inference_mode():
        assert torch.allclose(reloaded["model"](x), ema_model(x), atol=1e-6)

    # SHA-256 tamper rejection
    with pytest.raises(RuntimeError, match="checkpoint hash"):
        m3.load_full3d_model(ckpt_path, expected_sha256="0" * 64, device="cpu")


def test_export_and_load_full3d_checkpoint_weights_only_and_ema_parity(tmp_path: Path) -> None:
    _run_torch_isolated("_impl_export_and_load_full3d_checkpoint_weights_only_and_ema_parity", tmp_path=tmp_path)
