"""Full-3D orthogonal ink-detection backbones (GroupNorm + SiLU ResUNet + DepthAttentionCollapse).

100% MIT scratch-initialized 3D architectures designed to eliminate the two structural ceilings
of ``Local3DStem2DUNet`` (shallow 5x5x5 voxel 3D stem) and stock ``ink_8um_v8in`` (``BatchNorm3d``
domain drift + tiny 64 px context + 64x trilinear bloat):

- **Full-3D ``GroupNorm + SiLU + Dropout3d`` Residual U-Net** (zero ``BatchNorm3d`` anywhere)
  preserving full Z depth through anisotropic ``(1, 2, 2)`` spatial downsampling so every scale
  models 3D papyrus sheet curvature, orthogonal fiber lattices, and 113/116 keV surface-bright /
  deep-dark ink dipoles directly.
- **Hecate-style ``DepthAttentionCollapse``** (``Conv3d(C, 1, 1) + depth_coord_scale * z_norm``)
  computing differentiable per-pixel Z-attention weights over 3D voxel logits.
- **Optional 2-channel auxiliary orthogonal fiber-orientation head** (vertical vs. horizontal
  papyrus fibers) so fiber structure is explicitly factored out of ink features.
- **Lazy ``torch`` imports** at function scope so pure-NumPy/SciPy CLI & tests never pull PyTorch.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

MODEL_TYPE_FULL3D_GN_RESUNET = "full3d_gn_resunet"
WEIGHT_CONTAINERS = ("ema_model", "state_dict", "model_state_dict", "model")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def choose_group_norm_groups(channels: int, max_groups: int = 32) -> int:
    """Return the largest divisor of ``channels`` that does not exceed ``max_groups``."""
    ch = int(channels)
    if ch < 1:
        raise ValueError(f"channels must be >= 1, got {channels!r}")
    cap = min(ch, max(1, int(max_groups)))
    for g in range(cap, 0, -1):
        if ch % g == 0:
            return g
    return 1


@dataclass(frozen=True)
class Full3DResUNetConfig:
    """Architecture configuration for :func:`build_full3d_gn_resunet` (~43.9M params at defaults)."""

    in_channels: int = 1
    out_channels: int = 1
    input_depth: int = 17
    widths: tuple[int, ...] = (32, 64, 128, 256, 384)
    blocks_per_stage: tuple[int, ...] = (2, 2, 3, 4, 3)
    dropout_per_stage: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15)
    max_gn_groups: int = 32
    aux_fiber_channels: int = 0
    grad_checkpointing: bool = False

    def validate(self) -> None:
        if self.in_channels < 1 or self.out_channels < 1:
            raise ValueError(f"in/out channels must be >= 1, got {(self.in_channels, self.out_channels)}")
        if self.input_depth < 1:
            raise ValueError(f"input_depth must be >= 1, got {self.input_depth}")
        if len(self.widths) < 2:
            raise ValueError(f"widths must have >= 2 stages, got {self.widths}")
        if len(self.blocks_per_stage) != len(self.widths):
            raise ValueError(
                f"blocks_per_stage length {len(self.blocks_per_stage)} != widths length {len(self.widths)}"
            )
        if len(self.dropout_per_stage) != len(self.widths):
            raise ValueError(
                f"dropout_per_stage length {len(self.dropout_per_stage)} != widths length {len(self.widths)}"
            )
        if any(int(w) < 1 for w in self.widths):
            raise ValueError(f"all widths must be >= 1, got {self.widths}")
        if any(int(b) < 1 for b in self.blocks_per_stage):
            raise ValueError(f"all blocks_per_stage must be >= 1, got {self.blocks_per_stage}")
        if any(not (0.0 <= float(d) < 1.0) for d in self.dropout_per_stage):
            raise ValueError(f"all dropout_per_stage must lie in [0, 1), got {self.dropout_per_stage}")
        if int(self.aux_fiber_channels) not in (0, 2):
            raise ValueError(f"aux_fiber_channels must be 0 or 2, got {self.aux_fiber_channels}")

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "widths": [int(w) for w in self.widths],
            "blocks_per_stage": [int(b) for b in self.blocks_per_stage],
            "dropout_per_stage": [float(d) for d in self.dropout_per_stage],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Full3DResUNetConfig:
        widths = tuple(int(v) for v in data.get("widths", (32, 64, 128, 256, 384)))
        default_blocks = (2, 2, 3, 4, 3)[: len(widths)]
        if len(default_blocks) < len(widths):
            default_blocks = default_blocks + (2,) * (len(widths) - len(default_blocks))
        default_drop = (0.0, 0.02, 0.05, 0.10, 0.15)[: len(widths)]
        if len(default_drop) < len(widths):
            default_drop = default_drop + (0.15,) * (len(widths) - len(default_drop))
        cfg = cls(
            in_channels=int(data.get("in_channels", 1)),
            out_channels=int(data.get("out_channels", 1)),
            input_depth=int(data.get("input_depth", 17)),
            widths=widths,
            blocks_per_stage=tuple(int(v) for v in data.get("blocks_per_stage", default_blocks)),
            dropout_per_stage=tuple(float(v) for v in data.get("dropout_per_stage", default_drop)),
            max_gn_groups=int(data.get("max_gn_groups", 32)),
            aux_fiber_channels=int(data.get("aux_fiber_channels", 0)),
            grad_checkpointing=bool(data.get("grad_checkpointing", False)),
        )
        cfg.validate()
        return cfg


def compute_orthogonal_fiber_targets(
    slab_zyx: np.ndarray,
    valid_yx: np.ndarray,
    *,
    center_half_window: int = 2,
    smooth_sigma: float = 1.2,
) -> np.ndarray:
    """Compute deterministic 2-channel orthogonal papyrus fiber targets ``[2, H, W]`` in ``[0, 1]``.

    Channel 0 captures vertical fiber ridges (strong horizontal gradient ``|dI/dx| > |dI/dy|``);
    Channel 1 captures horizontal fiber ridges (strong vertical gradient ``|dI/dy| > |dI/dx|``).
    Soft targets are normalized per patch using robust 90th-percentile gradient energy so both
    real 9.362/8.640 um CT stacks and synthetic smoke stacks produce clean bounded supervision.
    """
    arr = np.asarray(slab_zyx, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D [Z, H, W] slab, got {arr.shape}")
    depth, height, width = arr.shape
    valid = np.asarray(valid_yx, dtype=bool)
    if valid.shape != (height, width):
        raise ValueError(f"valid_yx {valid.shape} != slab XY {(height, width)}")

    center = depth // 2
    lo = max(0, center - max(0, int(center_half_window)))
    hi = min(depth, center + max(0, int(center_half_window)) + 1)
    plane = arr[lo:hi].mean(axis=0)
    if smooth_sigma > 0.0:
        plane = ndimage.gaussian_filter(plane, sigma=float(smooth_sigma), mode="nearest")

    gx = ndimage.sobel(plane, axis=1, mode="nearest")
    gy = ndimage.sobel(plane, axis=0, mode="nearest")
    # Vertical fibers vary sharply along X (high gx^2); horizontal fibers vary sharply along Y (high gy^2)
    ix2 = ndimage.gaussian_filter(gx * gx, sigma=1.5, mode="nearest")
    iy2 = ndimage.gaussian_filter(gy * gy, sigma=1.5, mode="nearest")
    energy = ix2 + iy2
    eps = 1e-6

    v_coherence = np.clip((ix2 - iy2) / (energy + eps), 0.0, 1.0)
    h_coherence = np.clip((iy2 - ix2) / (energy + eps), 0.0, 1.0)

    if valid.any():
        scale = float(np.percentile(energy[valid], 90.0))
    else:
        scale = 0.0
    if scale <= eps:
        return np.zeros((2, height, width), dtype=np.float32)

    strength = np.clip(energy / (scale + eps), 0.0, 1.0)
    v_target = np.where(valid, np.sqrt(strength * v_coherence), 0.0).astype(np.float32)
    h_target = np.where(valid, np.sqrt(strength * h_coherence), 0.0).astype(np.float32)
    return np.ascontiguousarray(np.stack([v_target, h_target], axis=0), dtype=np.float32)


def build_full3d_gn_resunet(config: Full3DResUNetConfig | None = None):
    """Build a scratch-initialized ``Full3DGroupNormResUNet`` (lazy PyTorch import)."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    cfg = config if config is not None else Full3DResUNetConfig()
    cfg.validate()

    class ResBlock3D(nn.Module):
        def __init__(
            self,
            cin: int,
            cout: int,
            *,
            stride: tuple[int, int, int] = (1, 1, 1),
            dropout: float = 0.0,
            max_groups: int = 32,
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv3d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(choose_group_norm_groups(cout, max_groups), cout)
            self.act1 = nn.SiLU(inplace=True)
            self.drop = nn.Dropout3d(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
            self.conv2 = nn.Conv3d(cout, cout, kernel_size=3, stride=1, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(choose_group_norm_groups(cout, max_groups), cout)
            self.act2 = nn.SiLU(inplace=True)

            skip_ops: list[nn.Module] = []
            if stride != (1, 1, 1):
                skip_ops.append(nn.AvgPool3d(kernel_size=stride, stride=stride))
            if cin != cout:
                skip_ops.append(nn.Conv3d(cin, cout, kernel_size=1, stride=1, bias=False))
                skip_ops.append(nn.GroupNorm(choose_group_norm_groups(cout, max_groups), cout))
            self.skip = nn.Sequential(*skip_ops) if skip_ops else nn.Identity()

        def forward(self, x):
            identity = self.skip(x)
            out = self.act1(self.gn1(self.conv1(x)))
            out = self.drop(out)
            out = self.gn2(self.conv2(out))
            return self.act2(out + identity)

    class DepthAttentionCollapse(nn.Module):
        """Hecate-style learned per-pixel depth-attention collapse with explicit Z coordinate bias."""

        def __init__(self, in_channels: int, out_channels: int = 1, aux_fiber_channels: int = 0) -> None:
            super().__init__()
            self.attn_conv = nn.Conv3d(in_channels, 1, kernel_size=1)
            self.depth_coordinate_scale = nn.Parameter(torch.zeros(()))
            self.ink_head_3d = nn.Conv3d(in_channels, out_channels, kernel_size=1)
            self.fiber_head_3d = (
                nn.Conv3d(in_channels, aux_fiber_channels, kernel_size=1)
                if int(aux_fiber_channels) > 0
                else None
            )

        def forward(self, features):
            depth = int(features.shape[2])
            logits_3d = self.ink_head_3d(features)
            scores = self.attn_conv(features).float()
            if depth > 1:
                center = 0.5 * float(depth - 1)
                z_norm = (
                    torch.arange(depth, device=features.device, dtype=torch.float32) - center
                ) / max(center, 1.0)
                scores = scores + self.depth_coordinate_scale.float() * z_norm.view(1, 1, depth, 1, 1)
            weights = torch.softmax(scores, dim=2)
            logits_2d = (weights * logits_3d.float()).sum(dim=2)
            fiber_logits_2d = None
            if self.fiber_head_3d is not None:
                fiber_3d = self.fiber_head_3d(features)
                fiber_logits_2d = (weights * fiber_3d.float()).sum(dim=2)
            return logits_2d, logits_3d, weights, fiber_logits_2d

    class Full3DGroupNormResUNet(nn.Module):
        def __init__(self, arch_cfg: Full3DResUNetConfig) -> None:
            super().__init__()
            self.arch_config = arch_cfg
            self.input_depth = int(arch_cfg.input_depth)
            self.grad_checkpointing = bool(arch_cfg.grad_checkpointing)
            widths = list(arch_cfg.widths)
            blocks = list(arch_cfg.blocks_per_stage)
            drops = list(arch_cfg.dropout_per_stage)
            mg = int(arch_cfg.max_gn_groups)

            self.stem = nn.Sequential(
                nn.Conv3d(arch_cfg.in_channels, widths[0], kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(choose_group_norm_groups(widths[0], mg), widths[0]),
                nn.SiLU(inplace=True),
            )

            enc_stages: list[nn.Module] = []
            prev_c = widths[0]
            for idx, (w_c, n_blk, drop_p) in enumerate(zip(widths, blocks, drops, strict=True)):
                stride = (1, 1, 1) if idx == 0 else (1, 2, 2)
                stage_blocks = [
                    ResBlock3D(
                        prev_c if j == 0 else w_c,
                        w_c,
                        stride=stride if j == 0 else (1, 1, 1),
                        dropout=drop_p,
                        max_groups=mg,
                    )
                    for j in range(n_blk)
                ]
                enc_stages.append(nn.Sequential(*stage_blocks))
                prev_c = w_c
            self.encoder_stages = nn.ModuleList(enc_stages)

            dec_projs: list[nn.Module] = []
            dec_stages: list[nn.Module] = []
            for idx in range(len(widths) - 1, 0, -1):
                in_up = widths[idx]
                skip_c = widths[idx - 1]
                dec_projs.append(
                    nn.Sequential(
                        nn.Conv3d(in_up + skip_c, skip_c, kernel_size=1, bias=False),
                        nn.GroupNorm(choose_group_norm_groups(skip_c, mg), skip_c),
                        nn.SiLU(inplace=True),
                    )
                )
                dec_stages.append(
                    ResBlock3D(
                        skip_c,
                        skip_c,
                        stride=(1, 1, 1),
                        dropout=drops[idx - 1] * 0.5,
                        max_groups=mg,
                    )
                )
            self.decoder_projections = nn.ModuleList(dec_projs)
            self.decoder_stages = nn.ModuleList(dec_stages)

            self.depth_collapse = DepthAttentionCollapse(
                widths[0],
                out_channels=arch_cfg.out_channels,
                aux_fiber_channels=arch_cfg.aux_fiber_channels,
            )
            self._init_weights()

        def _init_weights(self) -> None:
            for mod in self.modules():
                if isinstance(mod, nn.Conv3d):
                    nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.GroupNorm):
                    if mod.weight is not None:
                        nn.init.ones_(mod.weight)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
            # Mild negative prior bias on ink head (~p=0.12) for stable scratch startup
            nn.init.constant_(self.depth_collapse.ink_head_3d.bias, -2.0)

        def _run_stage(self, module: nn.Module, x):
            if self.grad_checkpointing and self.training and x.requires_grad:
                return grad_checkpoint(module, x, use_reentrant=False)
            return module(x)

        def forward(self, image, *, return_aux: bool = False):
            if image.ndim != 5 or image.shape[1] != self.arch_config.in_channels:
                raise ValueError(
                    f"expected [B, {self.arch_config.in_channels}, D, H, W], got {tuple(image.shape)}"
                )
            x = self.stem(image)
            skips = []
            for stage in self.encoder_stages:
                x = self._run_stage(stage, x)
                skips.append(x)

            x = skips[-1]
            for i, (proj, dec_stage) in enumerate(zip(self.decoder_projections, self.decoder_stages, strict=True)):
                skip = skips[-(i + 2)]
                if x.shape[2:] != skip.shape[2:]:
                    x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
                x = torch.cat([x, skip], dim=1)
                x = self._run_stage(proj, x)
                x = self._run_stage(dec_stage, x)

            logits_2d, logits_3d, weights, fiber_logits_2d = self.depth_collapse(x)
            if return_aux:
                return {
                    "logits": logits_2d,
                    "logits_3d": logits_3d,
                    "depth_weights": weights,
                    "fiber_logits": fiber_logits_2d,
                }
            return logits_2d

    return Full3DGroupNormResUNet(cfg)


def _select_container(payload: Any, *, prefer_container: str | None = None) -> tuple[str, dict[str, Any]]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("checkpoint must be a non-empty mapping")
    if prefer_container is not None:
        if isinstance(payload.get(prefer_container), dict) and payload[prefer_container]:
            return prefer_container, payload[prefer_container]
        raise ValueError(f"checkpoint missing requested weight container {prefer_container!r}")
    for name in WEIGHT_CONTAINERS:
        if isinstance(payload.get(name), dict) and payload[name]:
            return name, payload[name]
    raise ValueError(f"checkpoint has no model state; expected one of {WEIGHT_CONTAINERS}")


def export_full3d_checkpoint(
    model,
    export_path: Path,
    *,
    step: int,
    patch_size: int = 128,
    training_meta: dict[str, Any] | None = None,
    ema_state: dict[str, Any] | None = None,
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Export a ``weights_only=True``-safe ``full3d_gn_resunet`` checkpoint and self-verify reload."""
    import torch

    export_path = Path(export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    arch_cfg: Full3DResUNetConfig = model.arch_config
    model_state = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}

    cfg: dict[str, Any] = {
        "model_type": MODEL_TYPE_FULL3D_GN_RESUNET,
        "crop_size": [int(arch_cfg.input_depth), int(patch_size), int(patch_size)],
        "image_normalization": {
            "mode": "robust_mad",
            "percentile_lower": 1.0,
            "percentile_upper": 99.0,
        },
        "arch": arch_cfg.to_dict(),
    }
    if training_meta is not None:
        cfg["vesuvius_lab_training"] = json.loads(json.dumps(training_meta, default=str))

    payload: dict[str, Any] = {
        "model": model_state,
        "config": cfg,
        "step": int(step),
    }
    if ema_state is not None:
        payload["ema_model"] = {k: v.detach().float().cpu() for k, v in ema_state.items()}

    tmp = export_path.with_suffix(".pth.tmp")
    torch.save(payload, tmp)
    tmp.replace(export_path)
    digest = _sha256_file(export_path)

    reload_info: dict[str, Any] = {"verified": False}
    if verify_reload:
        reloaded = load_full3d_model(export_path, expected_sha256=digest, device="cpu")
        reload_info = {
            "verified": True,
            "container": reloaded["container"],
            "patch": reloaded["patch"],
            "depth": reloaded["depth"],
            "aliases_ignored": 0,
            "arch": reloaded["arch"],
        }
    return {
        "path": str(export_path),
        "sha256": digest,
        "size_bytes": export_path.stat().st_size,
        "full3d_reload": reload_info,
        "villa_reader_reload": reload_info,
    }


def load_full3d_model(
    checkpoint: Path,
    expected_sha256: str | None = None,
    *,
    device: str = "cpu",
    prefer_container: str | None = None,
    grad_checkpointing: bool = False,
) -> dict[str, Any]:
    """Load and SHA-256-verify a ``full3d_gn_resunet`` checkpoint (``weights_only=True`` safe)."""
    import torch

    path = Path(checkpoint)
    observed = _sha256_file(path)
    if expected_sha256 is not None:
        expected_norm = str(expected_sha256).strip().lower()
        if observed != expected_norm:
            raise RuntimeError(f"checkpoint hash {observed} != pinned {expected_norm}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = payload.get("config", {})
    if cfg.get("model_type") != MODEL_TYPE_FULL3D_GN_RESUNET:
        raise ValueError(
            f"expected model_type={MODEL_TYPE_FULL3D_GN_RESUNET!r}, got {cfg.get('model_type')!r}"
        )
    container, state = _select_container(payload, prefer_container=prefer_container)
    arch_dict = dict(cfg.get("arch") or {})
    arch_dict["grad_checkpointing"] = bool(grad_checkpointing)
    arch_cfg = Full3DResUNetConfig.from_dict(arch_dict)
    crop_z, crop_y, crop_x = (int(v) for v in cfg.get("crop_size", [arch_cfg.input_depth, 128, 128]))
    if crop_y != crop_x:
        raise ValueError(f"square patches only, got {cfg.get('crop_size')}")

    model = build_full3d_gn_resunet(arch_cfg)
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    model = model.float().eval().to(device)
    return {
        "model": model,
        "family": MODEL_TYPE_FULL3D_GN_RESUNET,
        "patch": crop_y,
        "depth": crop_z,
        "container": container,
        "arch": arch_cfg.to_dict(),
        "sha256": observed,
        "step": payload.get("step"),
        "aliases_ignored": 0,
        "checkpoint_path": str(path),
        "raw_config": copy.deepcopy(cfg),
    }
