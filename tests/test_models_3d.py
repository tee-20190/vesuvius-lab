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


def test_dinovol_backbone_firewall_approves_clean_v2_and_blocks_contaminated_v3_and_configs() -> None:
    # Approved clean MIT v2 presets pass firewall cleanly and reference zero holdout scrolls
    for spec_name, entry in m3.APPROVED_DINOVOL_BACKBONES.items():
        m3.validate_dinovol_backbone_firewall(
            spec_name,
            expected_sha256=entry["sha256"],
            extra_texts=[entry["repo_id"], entry["filename"]],
            embedded_config={"dataset": {"datasets": [{"sample_id": s} for s in entry["pretraining_scrolls"]]}},
        )
        assert entry["license"] == "MIT"
        assert entry["ink_supervision"] is False
        assert not any(h in entry["pretraining_scrolls"] for h in ("PHerc1447", "PHerc0841", "PHerc0846A", "PHerc0846B"))

    # Contaminated v3 DinoVol checkpoints & v1 dinov2_ps8 MUST be blocked by slug and by SHA-256
    for bad_slug in (
        "scrollprize/dinovol_ps8_9.6um_101626",
        "/tmp/teacher_305k.pt",
        "scrollprize/dinovol_8um_ps192_102126",
        "scrollprize/g256_compassrope_qknorm_step_781000",
        "scrollprize/dinov2_ps8",
        "scrollprize/ink_3d_dino_guided",
    ):
        with pytest.raises(ValueError, match="REFUSED DinoVol backbone"):
            m3.validate_dinovol_backbone_firewall(bad_slug)

    for bad_sha in m3.FORBIDDEN_DINOVOL_SHA256S:
        with pytest.raises(ValueError, match="REFUSED DinoVol backbone SHA-256"):
            m3.validate_dinovol_backbone_firewall("renamed_backbone.pt", expected_sha256=bad_sha)

    # Dynamic embedded-config firewall catches renamed checkpoints with PHerc1447/0841/0846B or ink_weight > 0
    with pytest.raises(ValueError, match="ink_weight"):
        m3.validate_dinovol_backbone_firewall(
            "custom.pt",
            embedded_config={"object_losses": {"enabled": True, "ink_weight": 0.1}},
        )
    with pytest.raises(ValueError, match="ink_weight"):
        m3.validate_dinovol_backbone_firewall(
            "custom.pt",
            embedded_config={"method": {"object_losses": {"enabled": True, "ink_weight": 0.1}}},
        )
    for bad_scroll in ("PHerc1447", "PHerc0841", "PHerc0846A", "PHerc0846B", "20260319130212"):
        with pytest.raises(ValueError, match="forbidden holdout/rescan"):
            m3.validate_dinovol_backbone_firewall(
                "custom.pt",
                embedded_config={"dataset": {"datasets": [{"volume_path": f"s3://bucket/{bad_scroll}/vol.zarr"}]}},
            )

    # Config validation checks (including aux_fiber_channels=4 and DinoVolFull3DConfig)
    cfg4 = m3.Full3DResUNetConfig.from_dict({"widths": [8, 16, 24], "blocks_per_stage": [1, 1, 1], "aux_fiber_channels": 4})
    assert cfg4.aux_fiber_channels == 4
    df_cfg = m3.DinoVolFull3DConfig.from_dict(
        {"unet": cfg4.to_dict(), "dinovol": m3.DinoVolBackboneConfig.tiny_mock(lora_rank=4).to_dict()}
    )
    assert df_cfg.fusion_stages == (0, 1, 2)
    assert df_cfg.dinovol.lora_block_indices() == (1,)


def _impl_dinovol_v2_exact_463_keys_and_param_budget() -> None:
    from torch import nn

    cfg = m3.DinoVolBackboneConfig()
    vit = m3.build_dinovol_3d_vit(cfg)
    sd = vit.state_dict()
    assert len(sd) == 463, f"expected exact 463 keys matching dinovol_v2_ps8_paris4, got {len(sd)}"
    assert tuple(sd["cls_token"].shape) == (1, 1, 864)
    assert tuple(sd["reg_token"].shape) == (1, 4, 864)
    assert tuple(sd["mask_token"].shape) == (1, 1, 864)
    assert tuple(sd["down_projection.proj.weight"].shape) == (864, 1, 8, 8, 8)
    assert tuple(sd["blocks.0.attn.qkv.weight"].shape) == (2592, 864)
    assert tuple(sd["blocks.0.rope_embed.mix_frequencies"].shape) == (16, 27, 3)
    assert tuple(sd["blocks.0.rope_embed.periods"].shape) == (9,)
    assert tuple(sd["blocks.23.mlp.fc1_g.weight"].shape) == (2304, 864)
    assert tuple(sd["blocks.23.mlp.norm.weight"].shape) == (2304,)

    n_params = sum(p.numel() for p in vit.parameters())
    assert 215_000_000 <= n_params <= 217_000_000, f"unexpected DinoVol v2 param count: {n_params:,}"
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    assert [n for n, m in vit.named_modules() if isinstance(m, bn_types)] == []


def test_dinovol_v2_exact_463_keys_and_param_budget() -> None:
    _run_torch_isolated("_impl_dinovol_v2_exact_463_keys_and_param_budget")


def _impl_dinovol_full3d_forward_backward_lora_polarity_bf16_and_4class_fiber() -> None:
    import torch
    from torch import nn

    torch.manual_seed(13)
    # Test Z=17 with patch_size=(8, 8, 8) -> replicate pad 17->24 -> Dz=3 patch grid + LoRA + 4-class aux fiber
    unet_cfg = m3.Full3DResUNetConfig.from_dict(
        {
            "input_depth": 17,
            "widths": [8, 16, 24],
            "blocks_per_stage": [1, 1, 1],
            "dropout_per_stage": [0.0, 0.0, 0.0],
            "aux_fiber_channels": 4,
            "grad_checkpointing": False,
        }
    )
    dino_cfg = m3.DinoVolBackboneConfig.tiny_mock(
        embed_dim=24,
        depth=2,
        num_heads=2,
        patch_size=(8, 8, 8),
        freeze_backbone=True,
        lora_rank=4,
        lora_num_blocks=1,
    )
    df_cfg = m3.DinoVolFull3DConfig(unet=unet_cfg, dinovol=dino_cfg, fusion_dim=16, fusion_stages=(1, 2))
    model = m3.build_dinovol_full3d_resunet(df_cfg)

    # Zero BatchNorm anywhere in joint architecture
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    assert [n for n, m in model.named_modules() if isinstance(m, bn_types)] == []

    # Freeze + LoRA policy verification
    for name, p in model.named_parameters():
        if name == "dinovol.mask_token":
            assert p.requires_grad is False
        elif name.startswith("dinovol.") and ".lora_" not in name:
            assert p.requires_grad is False, f"expected frozen base DinoVol param: {name}"
        else:
            assert p.requires_grad is True, f"expected trainable param: {name}"

    model.train()
    assert model.dinovol.training is False  # frozen ViT stays deterministic eval()

    x = torch.randn(2, 1, 17, 32, 32)
    initial_frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    initial_trainable = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)

    # 2 steps so LoRA B updates on step 1 and LoRA A updates on step 2 (100% trainable tensors move!)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = model(x, return_aux=True)
        assert out["logits"].shape == (2, 1, 32, 32)
        assert out["logits_3d"].shape == (2, 1, 17, 32, 32)
        assert out["fiber_logits"].shape == (2, 4, 32, 32)
        assert out["dino_grid_shape"] == (3, 4, 4)  # 17->24 / 8 = 3, 32 / 8 = 4
        loss = out["logits"].pow(2).mean() + 0.2 * out["fiber_logits"].pow(2).mean()
        loss.backward()
        opt.step()

    for n, p0 in initial_frozen.items():
        assert torch.equal(dict(model.named_parameters())[n], p0), f"frozen param drifted: {n}"
    for n, p0 in initial_trainable.items():
        delta = float((dict(model.named_parameters())[n] - p0).abs().max().item())
        assert delta > 0.0, f"trainable param did not update after 2 steps: {n}"

    # Z-polarity sensitivity (asymmetric front-vs-back slab gives distinct logits when Z-flipped)
    model.eval()
    x_asym = torch.zeros(1, 1, 17, 32, 32)
    x_asym[:, :, :5, 8:24, 8:24] = 2.5
    x_asym[:, :, 12:, 8:24, 8:24] = -1.5
    with torch.inference_mode():
        y_fwd = model(x_asym)
        y_rev = model(torch.flip(x_asym, dims=[2]))
    assert float((y_fwd - y_rev).abs().max().item()) > 1e-3

    # bf16 autocast safety
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = model(x, return_aux=True)
        loss_bf16 = out_bf16["logits"].float().pow(2).mean() + 0.1 * out_bf16["fiber_logits"].float().pow(2).mean()
    assert torch.isfinite(out_bf16["logits"]).all()
    loss_bf16.backward()
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"non-finite bf16 grad on {n}"

    # 4-class fiber/ink target builder verification (ink overrides fiber; unsupervised -> -100)
    fib2 = torch.zeros(1, 2, 4, 4)
    fib2[0, 0, 0, 1] = 0.8  # vertical fiber
    fib2[0, 1, 0, 2] = 0.9  # horizontal fiber
    fib2[0, 0, 0, 3] = 0.9  # also ink -> ink must win!
    ink = torch.zeros(1, 1, 4, 4)
    ink[0, 0, 0, 3] = 1.0
    sup = torch.ones(1, 1, 4, 4)
    sup[0, 0, 1, :] = 0.0  # unsupervised row
    cls4 = m3.build_fiber_ink_4class_targets(fib2, ink, sup)
    assert int(cls4[0, 0, 0].item()) == 0  # bg
    assert int(cls4[0, 0, 1].item()) == 1  # vertical fiber
    assert int(cls4[0, 0, 2].item()) == 2  # horizontal fiber
    assert int(cls4[0, 0, 3].item()) == 3  # ink overrides fiber
    assert bool((cls4[0, 1, :] == -100).all().item())


def test_dinovol_full3d_forward_backward_lora_polarity_bf16_and_4class_fiber() -> None:
    _run_torch_isolated("_impl_dinovol_full3d_forward_backward_lora_polarity_bf16_and_4class_fiber")


def _impl_dinovol_pretrained_loader_firewall_and_checkpoint_parity(tmp_path: Path) -> None:
    import torch

    torch.manual_seed(19)
    # 1. Build a mock clean official-format DinoVol v2 teacher checkpoint (with extra dino_head key)
    base_bb_cfg = m3.DinoVolBackboneConfig.tiny_mock(embed_dim=24, depth=2, num_heads=2, patch_size=(4, 4, 4))
    ref_vit = m3.build_dinovol_3d_vit(base_bb_cfg)
    teacher_sd = {f"backbone.{k}": v.detach().float().cpu() for k, v in ref_vit.state_dict().items()}
    teacher_sd["dino_head.last_layer.weight"] = torch.zeros(8, 24)
    clean_bb_path = tmp_path / "clean_dinovol_v2_teacher.pt"
    torch.save(
        {
            "step": 352500,
            "config": {"dataset": {"datasets": [{"volume_path": "s3://vesuvius-challenge-open-data/PHercParis4/vol.zarr"}]}},
            "teacher": teacher_sd,
        },
        clean_bb_path,
    )
    clean_bb_sha = m3._sha256_file(clean_bb_path)

    # 2. Poisoned checkpoints (PHerc1447 in datasets OR object_losses.ink_weight > 0) MUST be refused!
    bad_1447_path = tmp_path / "sneaky_renamed.pt"
    torch.save(
        {
            "step": 305000,
            "config": {"dataset": {"datasets": [{"sample_id": "PHerc1447"}]}},
            "teacher": teacher_sd,
        },
        bad_1447_path,
    )
    with pytest.raises(ValueError, match="forbidden holdout/rescan"):
        m3.load_dinovol_pretrained_weights(ref_vit, bad_1447_path)

    bad_ink_path = tmp_path / "sneaky_ink_sup.pt"
    torch.save(
        {
            "step": 305000,
            "config": {"object_losses": {"enabled": True, "ink_weight": 0.1}},
            "teacher": teacher_sd,
        },
        bad_ink_path,
    )
    with pytest.raises(ValueError, match="ink_weight"):
        m3.load_dinovol_pretrained_weights(ref_vit, bad_ink_path)

    # 3. Load clean pretrained weights into DinoVolFull3DResUNet (with LoRA enabled) & verify strict load
    lora_bb_cfg = m3.DinoVolBackboneConfig.from_dict(
        {
            **base_bb_cfg.to_dict(),
            "freeze_backbone": True,
            "lora_rank": 4,
            "lora_num_blocks": 1,
            "backbone_spec": str(clean_bb_path),
            "backbone_sha256": clean_bb_sha,
        }
    )
    unet_cfg = m3.Full3DResUNetConfig.from_dict(
        {"input_depth": 17, "widths": [8, 16], "blocks_per_stage": [1, 1], "aux_fiber_channels": 2}
    )
    df_cfg = m3.DinoVolFull3DConfig(unet=unet_cfg, dinovol=lora_bb_cfg, fusion_dim=12, fusion_stages=(0, 1))
    model = m3.build_dinovol_full3d_resunet(df_cfg).eval()
    load_info = m3.load_dinovol_pretrained_weights(model.dinovol, clean_bb_path, expected_sha256=clean_bb_sha)
    assert load_info["ignored_head_keys"] == 1
    assert load_info["lora_tensors_preserved"] == 4  # lora_qkv_{A,B} + lora_proj_{A,B}

    # 4. Export in external_pinned mode (slim checkpoint omitting frozen base DinoVol weights) + EMA parity
    ema_state = {
        k: (v.detach().float().clone() + 0.02)
        for k, v in model.state_dict().items()
        if not m3.is_dinovol_frozen_base_key(k)
    }
    ext_ckpt = tmp_path / "dinovol_ext_pinned.pth"
    rep_ext = m3.export_full3d_checkpoint(
        model,
        ext_ckpt,
        step=100,
        patch_size=32,
        ema_state=ema_state,
        verify_reload=True,
        dinovol_backbone_path=clean_bb_path,
    )
    assert rep_ext["full3d_reload"]["verified"] is True
    assert rep_ext["full3d_reload"]["dinovol_backbone_state_mode"] == "external_pinned"
    raw_saved = torch.load(ext_ckpt, map_location="cpu", weights_only=True)
    assert not any(m3.is_dinovol_frozen_base_key(k) for k in raw_saved["model"])
    assert any(".lora_" in k for k in raw_saved["model"])

    reloaded_ext = m3.load_full3d_model(
        ext_ckpt, expected_sha256=rep_ext["sha256"], device="cpu", backbone_path=clean_bb_path
    )
    assert reloaded_ext["family"] == m3.MODEL_TYPE_DINOVOL_FULL3D
    assert reloaded_ext["container"] == "ema_model"

    ema_ref = m3.build_dinovol_full3d_resunet(df_cfg).eval()
    m3.load_dinovol_pretrained_weights(ema_ref.dinovol, clean_bb_path, expected_sha256=clean_bb_sha)
    ema_ref.load_state_dict(ema_state, strict=False)
    x = torch.randn(1, 1, 17, 16, 16)
    with torch.inference_mode():
        assert torch.allclose(reloaded_ext["model"](x), ema_ref(x), atol=1e-6)

    # 5. Export in embedded mode (no external backbone_path) -> self-contained reload bit-for-bit parity
    emb_ckpt = tmp_path / "dinovol_embedded.pth"
    rep_emb = m3.export_full3d_checkpoint(model, emb_ckpt, step=50, patch_size=32, verify_reload=True)
    assert rep_emb["full3d_reload"]["verified"] is True
    assert rep_emb["full3d_reload"]["dinovol_backbone_state_mode"] == "embedded"
    reloaded_emb = m3.load_full3d_model(emb_ckpt, expected_sha256=rep_emb["sha256"], device="cpu")
    with torch.inference_mode():
        assert torch.allclose(reloaded_emb["model"](x), model(x), atol=1e-6)


def test_dinovol_pretrained_loader_firewall_and_checkpoint_parity(tmp_path: Path) -> None:
    _run_torch_isolated("_impl_dinovol_pretrained_loader_firewall_and_checkpoint_parity", tmp_path=tmp_path)


def _impl_coupled_h1_model_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    import torch

    from vesuvius_lab import villa_reader as vr

    # 1. AMP-safe fused logit exact mathematical identity over extreme logits
    a_ext = torch.tensor([-100.0, -5.0, 0.0, 2.5, 100.0], requires_grad=True)
    b_ext = torch.tensor([-100.0, 3.0, 0.0, -1.5, 100.0], requires_grad=True)
    z_ext = m3.coupled_h1_fuse_logits(a_ext, b_ext)
    assert bool(torch.isfinite(z_ext).all())
    assert float((z_ext.sigmoid() - a_ext.sigmoid() * b_ext.sigmoid()).abs().max().item()) < 1e-6
    z_ext.sum().backward()
    assert bool(torch.isfinite(a_ext.grad).all()) and bool(torch.isfinite(b_ext.grad).all())

    # 2. Warm villa_unet context + Local3D (core=32 on 96x96 = exact 3x3 tiled blocks)
    fake_state = {
        "depth_fusion.features.0.weight": torch.zeros(4, 1, 3, 3, 3),
        "network.shared_encoder.stem.convs.0.conv.weight": torch.zeros(8, 8, 3, 3),
        "network.shared_encoder.stages.0.blocks.0.conv1.conv.weight": torch.zeros(8, 8, 3, 3),
        "network.shared_encoder.stages.1.blocks.0.conv1.conv.weight": torch.zeros(16, 8, 3, 3),
        "network.shared_decoder.transpconvs.0.weight": torch.zeros(16, 8, 2, 2),
        "network.shared_decoder.stages.0.convs.0.conv.weight": torch.zeros(8, 16, 3, 3),
        "network.task_heads.ink.weight": torch.zeros(1, 8, 1, 1),
    }
    ctx_mod, ctx_arch = vr._build_ink_model(fake_state, input_depth=17)
    cfg = m3.CoupledH1Config(
        input_depth=17,
        core_size=32,
        context_kind="villa_unet",
        context_arch=ctx_arch,
        local_widths=(8, 12, 16),
        grad_checkpointing=True,
    )
    model = m3.build_coupled_h1_model(cfg, context_module=ctx_mod)
    x = torch.randn(2, 1, 17, 96, 96)

    # Train forward: center_only=True + un-detached reuse of local_logits on altered context + grad checkpointing
    model.train()
    out_c = model(x, return_branches=True, center_only=True)
    assert out_c["logits"].shape == (2, 1, 32, 32)
    assert out_c["local_logits"].shape == (2, 1, 32, 32)
    assert out_c["context_logits"].shape == (2, 1, 32, 32)
    x_alt = x.clone()
    x_alt[..., :32, :] = 0.0
    bc = m3.coupled_h1_center_crop(model.forward_context(x_alt), 32).float()
    za = m3.coupled_h1_fuse_logits(out_c["local_logits"], bc)
    (out_c["logits"].mean() + za.mean()).backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.local.parameters())
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.context.parameters())

    # Eval parity: 3x3 tiled center block matches center_only=True exactly (zero GroupNorm spatial shift!)
    model.eval()
    with torch.inference_mode():
        full_out = model(x, return_branches=True, center_only=False)
        ctr_out = model(x, return_branches=True, center_only=True)
        assert full_out["logits"].shape == (2, 1, 96, 96)
        assert torch.allclose(
            m3.coupled_h1_center_crop(full_out["local_logits"], 32), ctr_out["local_logits"], atol=1e-5
        )
        assert torch.allclose(
            m3.coupled_h1_center_crop(full_out["logits"], 32), ctr_out["logits"], atol=1e-5
        )
        assert torch.allclose(model(x, branch="local"), full_out["local_logits"], atol=1e-6)
        assert torch.allclose(model(x, branch="context"), full_out["context_logits"], atol=1e-6)

    # 3. Export & weights_only=True reload roundtrip with canonical_z metadata
    ckpt = tmp_path / "coupled_h1_villa.pth"
    rep = m3.export_full3d_checkpoint(
        model,
        ckpt,
        step=25,
        patch_size=96,
        verify_reload=True,
        canonical_z_center=True,
        canonical_z_target_offset=-2,
    )
    assert rep["full3d_reload"]["verified"] is True
    assert rep["full3d_reload"]["family"] == m3.MODEL_TYPE_COUPLED_H1
    reloaded = m3.load_full3d_model(ckpt, expected_sha256=rep["sha256"], device="cpu")
    assert reloaded["family"] == m3.MODEL_TYPE_COUPLED_H1
    assert reloaded["canonical_z_center"] is True
    assert reloaded["canonical_z_target_offset"] == -2
    with torch.inference_mode():
        assert torch.allclose(reloaded["model"](x), full_out["logits"], atol=1e-6)

    # 4. Scratch Context1 roundtrip
    cfg_s = m3.CoupledH1Config(
        input_depth=17,
        core_size=32,
        context_kind="scratch_context1",
        context_widths=(8, 12, 16, 16),
        local_widths=(8, 12, 16),
    )
    m_s = m3.build_coupled_h1_model(cfg_s).eval()
    ckpt_s = tmp_path / "coupled_h1_scratch.pth"
    rep_s = m3.export_full3d_checkpoint(m_s, ckpt_s, step=5, patch_size=96, verify_reload=True)
    rel_s = m3.load_full3d_model(ckpt_s, expected_sha256=rep_s["sha256"], device="cpu")
    with torch.inference_mode():
        assert torch.allclose(rel_s["model"](x), m_s(x), atol=1e-6)


def test_coupled_h1_model_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    _run_torch_isolated("_impl_coupled_h1_model_parity_and_checkpoint_roundtrip", tmp_path=tmp_path)
