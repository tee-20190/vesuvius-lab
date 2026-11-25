"""GeoCond3D2D (Relief3D) and clean E0 baseline architectures for Colab Blackwell 95 GB training.

PyTorch is imported lazily inside constructors/loss functions so this module stays importable
and config-verifiable on lightweight CPU environments without PyTorch installed on C:.

Architecture reconciled directly with Soul (GPT-6 Pro) & w040 CT micro-physics:
- 25-29 plane input halo (prevents silent zero-padding under +-4 vox smooth drift).
- Restricted-Z Local Evidence Stem (normal RF = 3 planes, zero early Z pooling) so neighboring
  wraps (~7.5-11 vox away) cannot contaminate sheet features before association.
- Low-frequency Geometry Branch outputting candidate depth probabilities ``q_depth``, explicit
  no-sheet/ambiguity state ``q_none``, and expected signed offset ``delta_z_pred`` (with
  optional stop-gradient stabilization so ink loss cannot hijack surface tracking).
- Ordered Relative-Depth Band Extractor (K=7 signed planes around the smooth sheet reference,
  preserving BOTH even [w040 AUC 0.607] and odd [AUC 0.591] depth structure).
- Dual output heads: ``local_ink_logits`` (tight 5x5 tangential RF) + ``context_ink_logits``
  (antialiased residual 2D U-Net decoder) for context-intervention hallucination audits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .benchmark import canonical_sha256


@dataclass(frozen=True)
class Relief3DConfig:
    """Complete serializable architecture & loss config (hashable for SHA-256 receipts)."""

    arch: str = "geocond3d2d"  # "geocond3d2d" (E1+) or "baseline_local3d_2dunet" (E0)
    in_channels: int = 2       # 2 = (raw, soft_support); 4 = (+Dn, +Dnn in E3)
    in_depth: int = 29         # Full extracted Z halo (-14..+14)
    band_half_width: int = 3   # Ordered relative band k in [-3..+3] -> 7 planes
    max_drift_vox: int = 5     # Candidate sheet center range [-5..+5] -> 11 candidates + q_none
    stem_channels: int = 24
    encoder_channels: tuple[int, int, int, int] = (48, 96, 160, 256)
    band_mode: str = "soft_shift"  # "soft_shift" or "grid_sample"
    stop_grad_geometry_in_band: bool = True
    use_blur_pool: bool = True
    out_faces: int = 2         # (front_recto, back_verso) for transformation-consistent reversal
    groups: int = 8

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["encoder_channels"] = list(self.encoder_channels)
        return raw

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def validate(self) -> None:
        if self.arch not in ("geocond3d2d", "baseline_local3d_2dunet"):
            raise ValueError(f"Unsupported arch: {self.arch!r}")
        if self.band_mode not in ("soft_shift", "grid_sample"):
            raise ValueError(f"Unsupported band_mode: {self.band_mode!r}")
        min_depth = 2 * (self.max_drift_vox + self.band_half_width) + 3
        if self.in_depth < min_depth:
            raise ValueError(
                f"in_depth={self.in_depth} too thin for max_drift_vox={self.max_drift_vox} "
                f"+ band_half_width={self.band_half_width} + 3-plane stem halo (need >= {min_depth})."
            )
        if self.in_depth % 2 == 0:
            raise ValueError(f"in_depth must be odd for symmetric signed depth, got {self.in_depth}")


def _require_torch():
    try:
        import torch
        import torch.nn.functional as F
        from torch import nn
    except ImportError as exc:  # pragma: no cover - CPU workstation has no torch by design
        raise RuntimeError(
            "PyTorch is not installed in this environment (expected on Colab GPU, never on C:)."
        ) from exc
    return torch, nn, F


def build_relief3d_model(config: Relief3DConfig):
    """Instantiate ``GeoCond3D2D`` (E1+) or clean ``Local3DStem2DUNet`` baseline (E0)."""
    config.validate()
    torch, nn, F = _require_torch()

    def gn(ch: int) -> nn.GroupNorm:
        g = min(config.groups, ch)
        while ch % g != 0 and g > 1:
            g -= 1
        return nn.GroupNorm(g, ch)

    class BlurPool2d(nn.Module):
        """Antialiased stride-2 downsampling (Zhang 2019) to reduce shift/rotation aliasing."""

        def __init__(self, channels: int):
            super().__init__()
            k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
            k2d = (k1d[:, None] * k1d[None, :]) / 16.0
            self.register_buffer("kernel", k2d[None, None, :, :].repeat(channels, 1, 1, 1))
            self.channels = channels

        def forward(self, x):
            return F.conv2d(x, self.kernel.to(dtype=x.dtype), stride=2, padding=1, groups=self.channels)

    class ResBlock2d(nn.Module):
        def __init__(self, c_in: int, c_out: int):
            super().__init__()
            self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
            self.norm1 = gn(c_out)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
            self.norm2 = gn(c_out)
            self.skip = nn.Conv2d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()

        def forward(self, x):
            h = F.silu(self.norm1(self.conv1(x)))
            h = self.norm2(self.conv2(h))
            return F.silu(h + self.skip(x))

    class CompactUNet2d(nn.Module):
        def __init__(self, c_in: int, chans: tuple[int, int, int, int], c_out: int):
            super().__init__()
            c0, c1, c2, c3 = chans
            self.enc0 = ResBlock2d(c_in, c0)
            self.down1 = BlurPool2d(c0) if config.use_blur_pool else nn.MaxPool2d(2)
            self.enc1 = ResBlock2d(c0, c1)
            self.down2 = BlurPool2d(c1) if config.use_blur_pool else nn.MaxPool2d(2)
            self.enc2 = ResBlock2d(c1, c2)
            self.down3 = BlurPool2d(c2) if config.use_blur_pool else nn.MaxPool2d(2)
            self.bot = ResBlock2d(c2, c3)

            self.dec2 = ResBlock2d(c3 + c2, c2)
            self.dec1 = ResBlock2d(c2 + c1, c1)
            self.dec0 = ResBlock2d(c1 + c0, c0)
            self.head = nn.Conv2d(c0, c_out, 1)

        def forward(self, x):
            e0 = self.enc0(x)
            e1 = self.enc1(self.down1(e0))
            e2 = self.enc2(self.down2(e1))
            b = self.bot(self.down3(e2))

            d2 = self.dec2(torch.cat([F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
            d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
            d0 = self.dec0(torch.cat([F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))
            return self.head(d0)

    if config.arch == "baseline_local3d_2dunet":
        class CleanBaselineLocal3D2DUNet(nn.Module):
            """E0 clean baseline: shallow 3D stem -> Z collapse -> compact 2D U-Net."""

            def __init__(self):
                super().__init__()
                c = config.stem_channels
                self.stem = nn.Sequential(
                    nn.Conv3d(config.in_channels, c, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
                    gn(c),
                    nn.SiLU(),
                    nn.Conv3d(c, c, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
                    gn(c),
                    nn.SiLU(),
                )
                self.z_attn = nn.Conv3d(c, 1, kernel_size=1)
                self.unet = CompactUNet2d(c * 2, config.encoder_channels, config.out_faces)

            def forward(self, x):
                feat = self.stem(x)  # (B, C, Z, H, W)
                w = torch.softmax(self.z_attn(feat), dim=2)
                pooled = (feat * w).sum(dim=2)
                maxed = feat.max(dim=2).values
                logits = self.unet(torch.cat([pooled, maxed], dim=1))
                return {"context_ink_logits": logits, "local_ink_logits": logits}

        return CleanBaselineLocal3D2DUNet()

    class GeoCond3D2D(nn.Module):
        """Soul-reconciled Relief3D: geometry-conditioned ordered-depth residual 3D->2D U-Net."""

        def __init__(self):
            super().__init__()
            self.cfg = config
            c = config.stem_channels
            # 1) Local evidence stem: strictly restricted normal RF = 3 planes, zero early Z pooling
            self.ev_conv1 = nn.Conv3d(config.in_channels, c, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False)
            self.ev_norm1 = gn(c)
            self.ev_conv2 = nn.Conv3d(c, c, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
            self.ev_norm2 = gn(c)
            self.ev_conv3 = nn.Conv3d(c, c, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
            self.ev_norm3 = gn(c)

            # 2) Low-frequency Geometry Branch (downsampled 4x in XY -> tracks smooth substrate, not crust!)
            zc_count = 2 * config.max_drift_vox + 1
            self.z_offsets = list(range(-config.max_drift_vox, config.max_drift_vox + 1))
            self.register_buffer("offset_grid", torch.tensor(self.z_offsets, dtype=torch.float32).view(1, zc_count, 1, 1))
            self.geo_net = nn.Sequential(
                nn.AvgPool3d(kernel_size=(1, 4, 4), stride=(1, 4, 4)),
                nn.Conv3d(config.in_channels, c, kernel_size=(5, 3, 3), padding=(2, 1, 1), bias=False),
                gn(c),
                nn.SiLU(),
                nn.Conv3d(c, c, kernel_size=(5, 3, 3), padding=(2, 1, 1), bias=False),
                gn(c),
                nn.SiLU(),
            )
            self.geo_depth_score = nn.Conv3d(c, 1, kernel_size=(3, 1, 1), padding=(1, 0, 0))
            self.geo_none_score = nn.Sequential(
                nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
                gn(c),
                nn.SiLU(),
                nn.Conv2d(c, 1, kernel_size=1),
            )

            # 3) Ordered signed relative-depth band (K = 2*band_half_width + 1 planes)
            k_planes = 2 * config.band_half_width + 1
            band_ch = c * k_planes + 2  # + (support_prob, expected_delta_z/max_drift)
            # 4a) Local evidence head (tight 5x5 tangential RF -> zero long-range letter completion)
            self.local_head = nn.Sequential(
                nn.Conv2d(band_ch, config.encoder_channels[0], kernel_size=3, padding=1, bias=False),
                gn(config.encoder_channels[0]),
                nn.SiLU(),
                nn.Conv2d(config.encoder_channels[0], config.encoder_channels[0], kernel_size=3, padding=1, bias=False),
                gn(config.encoder_channels[0]),
                nn.SiLU(),
                nn.Conv2d(config.encoder_channels[0], config.out_faces, kernel_size=1),
            )
            # 4b) Contextual residual 2D U-Net head
            self.context_unet = CompactUNet2d(band_ch, config.encoder_channels, config.out_faces)

        def forward(self, x):
            # x: (B, C_in, Z, H, W)
            bsz, _, z_dim, h, w = x.shape
            zc = z_dim // 2

            # Local evidence features (strict 3-plane normal RF)
            ev = F.silu(self.ev_norm1(self.ev_conv1(x)))
            ev = F.silu(self.ev_norm2(self.ev_conv2(ev)) + ev)
            ev = F.silu(self.ev_norm3(self.ev_conv3(ev)) + ev)  # (B, C, Z, H, W)

            # Low-frequency smooth geometry branch
            g = self.geo_net(x)  # (B, C, Z, H/4, W/4)
            z_lo, z_hi = zc - self.cfg.max_drift_vox, zc + self.cfg.max_drift_vox + 1
            depth_logits_lr = self.geo_depth_score(g)[:, 0, z_lo:z_hi]  # (B, Zc, H/4, W/4)
            none_logit_lr = self.geo_none_score(g.mean(dim=2))           # (B, 1, H/4, W/4)

            depth_logits = F.interpolate(depth_logits_lr, size=(h, w), mode="bilinear", align_corners=False)
            none_logit = F.interpolate(none_logit_lr, size=(h, w), mode="bilinear", align_corners=False)
            joint_logits = torch.cat([depth_logits, none_logit], dim=1)  # (B, Zc + 1, H, W)
            joint_probs = torch.softmax(joint_logits, dim=1)
            q_depth = joint_probs[:, :-1]  # (B, Zc, H, W)
            q_none = joint_probs[:, -1:]   # (B, 1, H, W)
            support_prob = 1.0 - q_none

            q_cond = q_depth / (support_prob.clamp_min(1e-5))
            delta_z_pred = (q_cond * self.offset_grid.to(dtype=x.dtype)).sum(dim=1, keepdim=True)

            # Optionally stop ink gradients into geometry coordinates during early stabilization
            q_use = q_cond.detach() if self.cfg.stop_grad_geometry_in_band else q_cond
            dz_use = delta_z_pred.detach() if self.cfg.stop_grad_geometry_in_band else delta_z_pred

            # Extract K ordered signed relative-depth planes around smooth target surface
            bw = self.cfg.band_half_width
            bands = []
            if self.cfg.band_mode == "soft_shift":
                for k in range(-bw, bw + 1):
                    sl = ev[:, :, z_lo + k : z_hi + k]  # (B, C, Zc, H, W)
                    bk = (sl * q_use.unsqueeze(1)).sum(dim=2)  # (B, C, H, W)
                    bands.append(bk)
            else:
                # Differentiable 1D linear sampling along Z at zc + dz_use + k
                yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
                xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
                gy, gx = torch.meshgrid(yy, xx, indexing="ij")
                gx_b = gx.view(1, 1, h, w).expand(bsz, 1, h, w)
                gy_b = gy.view(1, 1, h, w).expand(bsz, 1, h, w)
                for k in range(-bw, bw + 1):
                    z_coord = (zc + dz_use + float(k)) / ((z_dim - 1) / 2.0) - 1.0  # (B, 1, H, W)
                    grid = torch.stack([gx_b, gy_b, z_coord], dim=-1)  # (B, 1, H, W, 3)
                    bk = F.grid_sample(ev, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2)
                    bands.append(bk)

            ordered_feat = torch.cat(
                [*bands, support_prob.detach() if self.cfg.stop_grad_geometry_in_band else support_prob, dz_use / float(self.cfg.max_drift_vox)],
                dim=1,
            )
            local_logits = self.local_head(ordered_feat)
            context_logits = self.context_unet(ordered_feat)
            return {
                "context_ink_logits": context_logits,
                "local_ink_logits": local_logits,
                "geo_joint_logits": joint_logits,
                "q_depth": q_depth,
                "q_none": q_none,
                "delta_z_pred": delta_z_pred,
            }

    return GeoCond3D2D()


def relief3d_loss(
    outputs: dict[str, Any],
    *,
    ink_targets,        # (B, 2, H, W) float in {0, 1}
    sup_masks,          # (B, 2, H, W) float in {0, 1}
    delta_z_target=None,   # (B, 1, H, W) float in voxels
    has_sheet_mask=None,   # (B, 1, H, W) float in {0, 1}; 0 for pure CT air
    valid_mask=None,       # (B, 1, H, W) float in {0, 1}
    local_weight: float = 0.3,
    geo_weight: float = 0.25,
    hard_neg_boost: float = 0.0,
    gce_q: float | None = None,
) -> dict[str, Any]:
    """Masked BCE anchor + independent geometry loss (Soul §3E & §4A).

    Supports optional late-ablation hard-negative weighting on real blank papyrus and
    noise-robust GCE(q) loss (both disabled by default in E0-E4).
    """
    torch, _, F = _require_torch()

    def masked_ink_term(logits):
        if gce_q is not None and gce_q > 0.0:
            p = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
            pt = torch.where(ink_targets > 0.5, p, 1.0 - p)
            per_px = (1.0 - pt.pow(gce_q)) / gce_q
        else:
            per_px = F.binary_cross_entropy_with_logits(logits, ink_targets, reduction="none")
        weight = sup_masks
        if hard_neg_boost > 0.0:
            with torch.no_grad():
                prob = torch.sigmoid(logits)
                blank_mask = (1.0 - ink_targets) * sup_masks
                weight = weight + float(hard_neg_boost) * prob * blank_mask
        return (per_px * weight).sum() / weight.sum().clamp_min(1.0)

    loss_ctx = masked_ink_term(outputs["context_ink_logits"])
    loss_loc = masked_ink_term(outputs["local_ink_logits"])
    total = loss_ctx + float(local_weight) * loss_loc
    parts = {"loss_context": loss_ctx, "loss_local": loss_loc}

    if "delta_z_pred" in outputs and delta_z_target is not None and has_sheet_mask is not None:
        v = torch.ones_like(has_sheet_mask) if valid_mask is None else valid_mask
        sheet_v = v * has_sheet_mask
        loss_dz = (F.smooth_l1_loss(outputs["delta_z_pred"], delta_z_target, reduction="none") * sheet_v).sum() / sheet_v.sum().clamp_min(1.0)
        # Explicit no-sheet supervision (pure reconstructed CT air -> q_none = 1, real papyrus -> q_none = 0)
        q_none = outputs["q_none"].clamp(1e-5, 1.0 - 1e-5)
        none_target = 1.0 - has_sheet_mask
        loss_none = (-(none_target * torch.log(q_none) + (1.0 - none_target) * torch.log(1.0 - q_none)) * v).sum() / v.sum().clamp_min(1.0)
        total = total + float(geo_weight) * (loss_dz + loss_none)
        parts["loss_dz"] = loss_dz
        parts["loss_q_none"] = loss_none

    parts["loss"] = total
    return parts
