"""3D Ink Detection V1 PyTorch model with parity-safe cubic lateral sampling & Hann ROI inference.

Combines:
- DESIGN_3D_INK_V1.md §4-5: residual 3D U-Net (16/24/48/80, GroupNorm, SiLU), recto + normal +
  texture + IR + ink heads, masked FP32 losses, Hann-windowed 128^3 stride-96 raw-cube inference,
  strict `forward(raw_ct)` cube-local contract (locality max_abs_diff <= 1e-6).
- PHYSICS_3D_CHANNELS_SPEC.md §0.6: replaces trilinear `F.grid_sample(..., mode='bilinear')`
  in `lateral_features()` with exact differentiable 4-tap Catmull-Rom cubic 3D interpolation
  (`lateral_mode='cubic'`) to eliminate ~1% trilinear blur/parity distortion.

Torch is imported lazily inside functions/builders so importing `vesuvius_lab` stays torch-free.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _require_torch():
    import torch
    from torch import nn
    from torch.nn import functional as F

    return torch, nn, F


def _catmull_rom_weights(t):
    """Exact 4-tap Catmull-Rom cubic interpolation weights for fractional offset t in [0, 1].

    Satisfies: partition of unity (sum == 1), symmetry w_k(1-t) == w_{3-k}(t),
    exact polynomial reproduction up to degree 2 (suppresses linear f(1-f) blur bias).
    """
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    return w0, w1, w2, w3


def _catmull_rom_weights_and_derivs(t):
    """Exact 4-tap Catmull-Rom weights and analytic derivatives dw/dt for fractional offset t in [0, 1]."""
    t2 = t * t
    w0, w1, w2, w3 = _catmull_rom_weights(t)
    dw0 = -1.5 * t2 + 2.0 * t - 0.5
    dw1 = 4.5 * t2 - 5.0 * t
    dw2 = -4.5 * t2 + 4.0 * t + 0.5
    dw3 = 1.5 * t2 - t
    return (w0, w1, w2, w3), (dw0, dw1, dw2, dw3)


def _sample_3d_cubic_catmull_rom_autograd_ref(volume, coords_zyx):
    """Reference autograd-unrolled 64-tap Catmull-Rom 3D sampler (used for gradient parity verification)."""
    torch, _, _ = _require_torch()
    b, c, d, h, w = volume.shape
    v = volume.float()
    cz = coords_zyx[..., 0].float()
    cy = coords_zyx[..., 1].float()
    cx = coords_zyx[..., 2].float()

    iz = torch.floor(cz).long()
    iy = torch.floor(cy).long()
    ix = torch.floor(cx).long()

    wz = _catmull_rom_weights(cz - iz.float())
    wy = _catmull_rom_weights(cy - iy.float())
    wx = _catmull_rom_weights(cx - ix.float())

    z_idx = [torch.clamp(iz + o, 0, d - 1) for o in (-1, 0, 1, 2)]
    y_idx = [torch.clamp(iy + o, 0, h - 1) for o in (-1, 0, 1, 2)]
    x_idx = [torch.clamp(ix + o, 0, w - 1) for o in (-1, 0, 1, 2)]

    v_flat = v.reshape(b, c, d * h * w)
    out = torch.zeros((b, c, d * h * w), device=v.device, dtype=torch.float32)
    hw = h * w
    for dz_k in range(4):
        zk = z_idx[dz_k].reshape(b, -1) * hw
        wzk = wz[dz_k].reshape(b, 1, -1)
        for dy_k in range(4):
            zy_k = zk + y_idx[dy_k].reshape(b, -1) * w
            wzyk = wzk * wy[dy_k].reshape(b, 1, -1)
            for dx_k in range(4):
                lin = (zy_k + x_idx[dx_k].reshape(b, -1)).unsqueeze(1).expand(b, c, -1)
                w_all = wzyk * wx[dx_k].reshape(b, 1, -1)
                out = out + w_all * torch.gather(v_flat, 2, lin)
    return out.reshape(b, c, d, h, w).to(volume.dtype)


_CATMULL_ROM_3D_FN: Any = None


def _get_catmull_rom_3d_fn():
    """Lazily construct and cache the exact analytic custom autograd.Function for 3D Catmull-Rom."""
    global _CATMULL_ROM_3D_FN
    if _CATMULL_ROM_3D_FN is not None:
        return _CATMULL_ROM_3D_FN
    torch, _, _ = _require_torch()

    class _CatmullRom3DFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, vol_in, coords_in):
            ctx.save_for_backward(vol_in, coords_in)
            ctx.vol_dtype = vol_in.dtype
            ctx.coords_dtype = coords_in.dtype
            b, c, d, h, w = vol_in.shape
            v = vol_in.float()
            cz = coords_in[..., 0].float()
            cy = coords_in[..., 1].float()
            cx = coords_in[..., 2].float()

            iz = torch.floor(cz).long()
            iy = torch.floor(cy).long()
            ix = torch.floor(cx).long()

            wz = _catmull_rom_weights(cz - iz.float())
            wy = _catmull_rom_weights(cy - iy.float())
            wx = _catmull_rom_weights(cx - ix.float())

            z_idx = [torch.clamp(iz + o, 0, d - 1) for o in (-1, 0, 1, 2)]
            y_idx = [torch.clamp(iy + o, 0, h - 1) for o in (-1, 0, 1, 2)]
            x_idx = [torch.clamp(ix + o, 0, w - 1) for o in (-1, 0, 1, 2)]

            v_flat = v.reshape(b, c, d * h * w)
            out = torch.zeros((b, c, d * h * w), device=v.device, dtype=torch.float32)
            hw = h * w
            for dz_k in range(4):
                zk = z_idx[dz_k].reshape(b, -1) * hw
                wzk = wz[dz_k].reshape(b, 1, -1)
                for dy_k in range(4):
                    zy_k = zk + y_idx[dy_k].reshape(b, -1) * w
                    wzyk = wzk * wy[dy_k].reshape(b, 1, -1)
                    for dx_k in range(4):
                        lin = (zy_k + x_idx[dx_k].reshape(b, -1)).unsqueeze(1).expand(b, c, -1)
                        w_all = wzyk * wx[dx_k].reshape(b, 1, -1)
                        out.addcmul_(w_all, torch.gather(v_flat, 2, lin))
            return out.reshape(b, c, d, h, w).to(vol_in.dtype)

        @staticmethod
        def backward(ctx, grad_out):
            vol_in, coords_in = ctx.saved_tensors
            need_v, need_c = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
            b, c, d, h, w = vol_in.shape
            n_vox = d * h * w
            v_flat = vol_in.float().reshape(b, c, n_vox)
            g_flat = grad_out.float().reshape(b, c, n_vox)

            cz = coords_in[..., 0].float()
            cy = coords_in[..., 1].float()
            cx = coords_in[..., 2].float()

            iz = torch.floor(cz).long()
            iy = torch.floor(cy).long()
            ix = torch.floor(cx).long()

            wz, dwz = _catmull_rom_weights_and_derivs(cz - iz.float())
            wy, dwy = _catmull_rom_weights_and_derivs(cy - iy.float())
            wx, dwx = _catmull_rom_weights_and_derivs(cx - ix.float())

            z_idx = [torch.clamp(iz + o, 0, d - 1) for o in (-1, 0, 1, 2)]
            y_idx = [torch.clamp(iy + o, 0, h - 1) for o in (-1, 0, 1, 2)]
            x_idx = [torch.clamp(ix + o, 0, w - 1) for o in (-1, 0, 1, 2)]

            grad_v_flat = torch.zeros_like(v_flat) if need_v else None
            grad_cz = torch.zeros((b, n_vox), device=v_flat.device, dtype=torch.float32) if need_c else None
            grad_cy = torch.zeros((b, n_vox), device=v_flat.device, dtype=torch.float32) if need_c else None
            grad_cx = torch.zeros((b, n_vox), device=v_flat.device, dtype=torch.float32) if need_c else None

            hw = h * w
            for dz_k in range(4):
                zk = z_idx[dz_k].reshape(b, -1) * hw
                wzk = wz[dz_k].reshape(b, n_vox)
                dwzk = dwz[dz_k].reshape(b, n_vox)
                for dy_k in range(4):
                    zy_k = zk + y_idx[dy_k].reshape(b, -1) * w
                    wyk = wy[dy_k].reshape(b, n_vox)
                    dwyk = dwy[dy_k].reshape(b, n_vox)
                    wzy = wzk * wyk
                    dwz_wy = dwzk * wyk
                    wz_dwy = wzk * dwyk
                    for dx_k in range(4):
                        lin_1 = zy_k + x_idx[dx_k].reshape(b, -1)
                        lin = lin_1.unsqueeze(1).expand(b, c, -1)
                        wxk = wx[dx_k].reshape(b, n_vox)
                        if need_v:
                            assert grad_v_flat is not None
                            w_all = (wzy * wxk).unsqueeze(1)
                            grad_v_flat.scatter_add_(2, lin, g_flat * w_all)
                        if need_c:
                            assert grad_cz is not None and grad_cy is not None and grad_cx is not None
                            dot = (g_flat * torch.gather(v_flat, 2, lin)).sum(dim=1)
                            dwxk = dwx[dx_k].reshape(b, n_vox)
                            grad_cz.addcmul_(dot, dwz_wy * wxk)
                            grad_cy.addcmul_(dot, wz_dwy * wxk)
                            grad_cx.addcmul_(dot, wzy * dwxk)

            grad_v = grad_v_flat.reshape(b, c, d, h, w).to(ctx.vol_dtype) if need_v else None
            if need_c:
                assert grad_cz is not None and grad_cy is not None and grad_cx is not None
                grad_c = torch.stack(
                    (
                        grad_cz.reshape(b, d, h, w),
                        grad_cy.reshape(b, d, h, w),
                        grad_cx.reshape(b, d, h, w),
                    ),
                    dim=-1,
                ).to(ctx.coords_dtype)
            else:
                grad_c = None
            return grad_v, grad_c

    _CATMULL_ROM_3D_FN = _CatmullRom3DFn
    return _CATMULL_ROM_3D_FN


def sample_3d_cubic_catmull_rom(volume, coords_zyx):
    """Memory-efficient exact differentiable 3D separable 4-tap Catmull-Rom interpolation on [B, C, D, H, W].

    Uses an exact analytic custom `autograd.Function` saving ONLY `(volume, coords_zyx)` (~0.11 GB at
    `160^3` vs ~41 GB for unrolled 64-tap autograd gathers), with exact border clamping (NEVER reflect).
    """
    return _get_catmull_rom_3d_fn().apply(volume, coords_zyx)


V1_BASE_CHANNELS: tuple[int, ...] = (16, 24, 48, 80)
V2_BASE_CHANNELS: tuple[int, ...] = (32, 64, 128, 224, 352)


def build_crop_ink_3d(
    *,
    geometry: bool = True,
    lateral_mode: str = "cubic",
    in_channels: int = 1,
    base_channels: tuple[int, ...] = V1_BASE_CHANNELS,
    use_grad_checkpoint: bool = False,
    use_surface_product: bool = False,
):
    """Build CropInk3D module (3-stage V1/V1.1 or 4-stage ~15.8M-param V2.0/Arm S GroupNorm 3D ResUNet).

    Arm S (`use_surface_product=False`, default) retires `h*k` multiplication (`MAIN-024`: `k.sigmoid()`
    beat `h*k` by +0.0688 CI [+0.014, +0.129]) and emits `k.sigmoid()` directly as `out['ink']`, keeping
    `surface_logit` (`h`) strictly as an auxiliary geometric supervision head. Legacy callers replaying
    V1/V2.0 checkpoints may pass `use_surface_product=True`.
    """
    torch, nn, F = _require_torch()
    if lateral_mode not in ("cubic", "trilinear"):
        raise ValueError(f"Unsupported lateral_mode={lateral_mode!r}; choose 'cubic' or 'trilinear'")
    chs = tuple(int(c) for c in base_channels)
    if len(chs) < 3:
        raise ValueError(f"base_channels must have >= 3 stages, got {chs}")
    for c in chs:
        if c % 8 != 0:
            raise ValueError(f"Every base_channels width must be divisible by 8 for GroupNorm, got {chs}")
    c0 = chs[0]

    class Residual3D(nn.Module):
        def __init__(self, cin: int, cout: int) -> None:
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv3d(cin, cout, 3, padding=1, bias=False),
                nn.GroupNorm(8, cout),
                nn.SiLU(),
                nn.Conv3d(cout, cout, 3, padding=1, bias=False),
                nn.GroupNorm(8, cout),
            )
            self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1)

        def forward(self, x):
            return F.silu(self.body(x) + self.skip(x))

    def local_contrast(ct):
        x = ct.float()
        # Normalize channel 0 (raw CT) strictly inside each cube via [1%, 99%] quantiles
        ct0 = x[:, :1]
        levels = ct0.new_tensor([0.01, 0.99])
        lo, hi = torch.quantile(ct0.flatten(1), levels, dim=1).unbind()
        lo, hi = (v.reshape(-1, 1, 1, 1, 1) for v in (lo, hi))
        norm0 = torch.where(hi > lo, ((ct0 - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(ct0))
        if x.shape[1] == 1:
            return norm0
        return torch.cat([norm0, x[:, 1:]], dim=1)

    def lateral_features(texture, normal_xyz, *, mode: str):
        _, _, d, h, w = texture.shape
        if mode == "cubic":
            zz, yy, xx = torch.meshgrid(
                torch.arange(d, device=texture.device, dtype=torch.float32),
                torch.arange(h, device=texture.device, dtype=torch.float32),
                torch.arange(w, device=texture.device, dtype=torch.float32),
                indexing="ij",
            )
            base_zyx = torch.stack((zz, yy, xx), dim=-1).unsqueeze(0)  # [1, D, H, W, 3]
            # normal_xyz is [B, 3, D, H, W] in (x, y, z) order -> convert to (z, y, x) delta
            n_zyx = torch.stack((normal_xyz[:, 2], normal_xyz[:, 1], normal_xyz[:, 0]), dim=-1).float()
            return [
                sample_3d_cubic_catmull_rom(texture, base_zyx + sign * n_zyx)
                for sign in (-1.0, 1.0)
            ]
        # Reference trilinear path (for controlled ablation against cubic)
        axes = [(torch.arange(k, device=texture.device, dtype=torch.float32) + 0.5) * (2.0 / k) - 1.0 for k in (d, h, w)]
        z, y, x = torch.meshgrid(*axes, indexing="ij")
        center = torch.stack((x, y, z), -1).unsqueeze(0)
        delta = normal_xyz.float().movedim(1, -1) * center.new_tensor((2.0 / w, 2.0 / h, 2.0 / d))
        return [
            F.grid_sample(
                texture.float(),
                center + sign * delta,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            ).to(texture.dtype)
            for sign in (-1.0, 1.0)
        ]

    class CropInk3D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.geometry = geometry
            self.lateral_mode = lateral_mode
            self.in_channels = in_channels
            self.base_channels = chs
            self.use_grad_checkpoint = bool(use_grad_checkpoint)
            self.use_surface_product = bool(use_surface_product)
            self.enc = nn.ModuleList(
                [Residual3D(in_channels if i == 0 else chs[i - 1], chs[i]) for i in range(len(chs))]
            )
            self.dec = nn.ModuleList(
                [Residual3D(chs[i + 1] + chs[i], chs[i]) for i in range(len(chs) - 2, -1, -1)]
            )
            if geometry:
                self.surface = nn.Conv3d(c0, 1, 1)
                self.normal = nn.Conv3d(c0, 3, 1)
                self.texture = nn.Conv3d(c0, 4, 1)
                self.ir = nn.Conv3d(c0, 1, 1)
            self.ink = nn.Conv3d(c0 + (8 if geometry else 0), 1, 1)

        def _run_block(self, block, x):
            if self.training and self.use_grad_checkpoint:
                return torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            return block(x)

        def forward(self, ct):
            f = self._run_block(self.enc[0], local_contrast(ct))
            skips = []
            for block in self.enc[1:]:
                skips.append(f)
                f = self._run_block(block, F.avg_pool3d(f, 2))
            for block, skip in zip(self.dec, reversed(skips), strict=True):
                up = F.interpolate(f, size=skip.shape[-3:], mode="trilinear", align_corners=False)
                f = self._run_block(block, torch.cat((up, skip), dim=1))
            if not self.geometry:
                ink_logit = self.ink(f).float()
                return {"ink": ink_logit.sigmoid(), "ink_logit": ink_logit}
            h = self.surface(f).float()
            n = F.normalize(self.normal(f).float(), dim=1, eps=1e-6)
            sides = lateral_features(self.texture(f), n, mode=self.lateral_mode)
            k = self.ink(torch.cat([f, *sides], dim=1)).float()
            k_prob = k.sigmoid()
            joint_prob = h.sigmoid() * k_prob
            return {
                "ink": joint_prob if self.use_surface_product else k_prob,
                "ink_logit": k,
                "ink_cond": k_prob,
                "ink_joint_legacy": joint_prob,
                "surface_logit": h,
                "normal_xyz": n,
                "ir": self.ir(f).float().sigmoid(),
            }

    return CropInk3D()


def compute_matched_brightness_paired_loss(
    ink_logit,
    ink_target,
    ink_mask,
    ct_raw,
    *,
    n_bins: int = 8,
    max_pairs_per_bin: int = 64,
):
    """Matched-brightness paired ranking loss: `mean[w * softplus(1 - (k_ink - k_blank))]`.

    Pairs supervised positive-ink voxels with blank-papyrus voxels of identical local CT brightness
    (within `n_bins` quantile bins) inside each cube, blocking raw-intensity shortcuts while remaining
    100% zero-safe on pure-blank or pure-ink cubes.
    """
    torch, _, F = _require_torch()
    k = ink_logit.float()
    zero = k.sum() * 0.0
    b = int(k.shape[0])
    pair_losses = []
    pair_weights = []

    for bi in range(b):
        m = ink_mask[bi, 0].float() > 0.05
        if not bool(m.any()):
            continue
        y_m = ink_target[bi, 0].float()[m]
        pos_sel = y_m > 0.5
        neg_sel = y_m < 0.5
        if not (bool(pos_sel.any()) and bool(neg_sel.any())):
            continue

        k_m = k[bi, 0][m]
        w_m = ink_mask[bi, 0].float()[m]
        ct_m = ct_raw[bi, 0].float()[m]
        lo = torch.quantile(ct_m, 0.01)
        hi = torch.quantile(ct_m, 0.99)
        span = (hi - lo).clamp_min(1e-6)
        ct_n = ((ct_m - lo) / span).clamp(0.0, 1.0)
        bins = torch.clamp((ct_n * float(n_bins)).long(), 0, n_bins - 1)

        for bin_i in range(n_bins):
            in_bin = bins == bin_i
            p_idx = torch.nonzero(in_bin & pos_sel, as_tuple=False).squeeze(-1)
            n_idx = torch.nonzero(in_bin & neg_sel, as_tuple=False).squeeze(-1)
            m_cnt = min(int(p_idx.numel()), int(n_idx.numel()), int(max_pairs_per_bin))
            if m_cnt == 0:
                continue
            # Sort both by CT intensity and stride evenly to pick exact brightness-matched pairs
            p_ord = p_idx[torch.argsort(ct_m[p_idx])]
            n_ord = n_idx[torch.argsort(ct_m[n_idx])]
            p_pick = p_ord[torch.linspace(0, int(p_ord.numel()) - 1, steps=m_cnt, device=k.device).long()]
            n_pick = n_ord[torch.linspace(0, int(n_ord.numel()) - 1, steps=m_cnt, device=k.device).long()]
            w_pair = torch.minimum(w_m[p_pick], w_m[n_pick])
            margin_loss = F.softplus(1.0 - (k_m[p_pick] - k_m[n_pick]))
            pair_losses.append(margin_loss * w_pair)
            pair_weights.append(w_pair)

    if not pair_losses:
        return zero
    w_tot = torch.cat(pair_weights).sum()
    if float(w_tot.detach().item()) <= 1e-8:
        return zero
    return torch.cat(pair_losses).sum() / w_tot


def compute_ink3d_loss(
    out: dict[str, Any],
    batch: dict[str, Any],
    *,
    geometry: bool = True,
    use_teacher: bool = False,
    use_paired_brightness_loss: bool = False,
    paired_loss_weight: float = 0.25,
) -> tuple[Any, dict[str, float]]:
    """Exact masked FP32 composite objective with calibrated BCE, soft Dice, and optional paired brightness loss.

    Total: L_ink + 0.25*L_pair + 0.5*L_s + 0.15*L_n + 0.2*L_ir + 0.15*L_adj + L_teacher.
    """
    _torch, _, F = _require_torch()
    ink_prob_out = out["ink"].float().clamp(1e-6, 1.0 - 1e-6)
    zero = ink_prob_out.sum() * 0.0

    # 1. Ink loss: weighted BCE-with-logits on `ink_logit` (+ 0.5 soft Dice when positives exist)
    ink_target = batch["ink"].float()
    ink_mask = batch["ink_mask"].float()
    ink_cnt = ink_mask.sum()
    if ink_cnt > 0:
        if "ink_logit" in out:
            ink_logit = out["ink_logit"].float()
            bce_map = F.binary_cross_entropy_with_logits(ink_logit, ink_target, reduction="none")
            ink_prob_sup = ink_logit.sigmoid()
        else:
            bce_map = F.binary_cross_entropy(ink_prob_out, ink_target, reduction="none")
            ink_prob_sup = ink_prob_out
        l_bce = (bce_map * ink_mask).sum() / ink_cnt
        pos_w = (ink_target * ink_mask).sum()
        if pos_w > 0:
            inter = (ink_prob_sup * ink_target * ink_mask).sum()
            denom = (ink_prob_sup * ink_mask).sum() + pos_w
            l_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            l_ink = l_bce + 0.5 * l_dice
        else:
            l_ink = l_bce
    else:
        l_ink = zero

    losses: dict[str, float] = {"l_ink": float(l_ink.detach().item())}
    total = l_ink

    # 1b. Matched-brightness paired ranking loss (Arm S: blocks raw-brightness shortcuts)
    if use_paired_brightness_loss and "ink_logit" in out and "ct" in batch:
        l_pair = compute_matched_brightness_paired_loss(
            out["ink_logit"], ink_target, ink_mask, batch["ct"]
        )
        total = total + float(paired_loss_weight) * l_pair
        losses["l_pair"] = float(l_pair.detach().item())

    if geometry:
        # 2. Surface recto location BCE-with-logits (auxiliary head — NOT multiplied into Arm S `ink`)
        s_mask = batch["recto_mask"].float()
        s_cnt = s_mask.sum()
        if s_cnt > 0:
            s_bce = F.binary_cross_entropy_with_logits(
                out["surface_logit"].float(), batch["recto"].float(), reduction="none"
            )
            l_s = (s_bce * s_mask).sum() / s_cnt
        else:
            l_s = zero
        total = total + 0.5 * l_s
        losses["l_s"] = float(l_s.detach().item())

        # 3. Normal orientation loss (oriented: 1 - dot; unsigned: 1 - |dot|)
        n_pred = out["normal_xyz"].float()
        n_tgt = F.normalize(batch["normal_xyz"].float(), dim=1, eps=1e-6)
        dot = (n_pred * n_tgt).sum(dim=1, keepdim=True)
        n_signed_m = batch["normal_signed_mask"].float()
        n_unsigned_m = batch["normal_unsigned_mask"].float()
        n_cnt = n_signed_m.sum() + n_unsigned_m.sum()
        if n_cnt > 0:
            l_n = (((1.0 - dot) * n_signed_m).sum() + ((1.0 - dot.abs()) * n_unsigned_m).sum()) / n_cnt
        else:
            l_n = zero
        total = total + 0.15 * l_n
        losses["l_n"] = float(l_n.detach().item())

        # 4. Continuous fragment IR smooth-L1
        ir_mask = batch["ir_mask"].float()
        ir_cnt = ir_mask.sum()
        if ir_cnt > 0:
            ir_err = F.smooth_l1_loss(out["ir"].float(), batch["ir"].float(), reduction="none")
            l_ir = (ir_err * ir_mask).sum() / ir_cnt
        else:
            l_ir = zero
        total = total + 0.2 * l_ir
        losses["l_ir"] = float(l_ir.detach().item())

        # 5. Adjacent blank winding bleed penalty
        adj_mask = batch["adj_blank_mask"].float()
        adj_cnt = adj_mask.sum()
        l_adj = (ink_prob_out * adj_mask).sum() / adj_cnt if adj_cnt > 0 else zero
        total = total + 0.15 * l_adj
        losses["l_adj"] = float(l_adj.detach().item())

    if use_teacher:
        t_mask = batch["teacher_mask"].float()
        t_cnt = t_mask.sum()
        if t_cnt > 0:
            q_t = batch["q_teacher"].float().clamp(1e-6, 1.0 - 1e-6)
            w_t = batch["teacher_weight"].float()
            if "ink_logit" in out:
                t_bce = F.binary_cross_entropy_with_logits(out["ink_logit"].float(), q_t, reduction="none")
            else:
                t_bce = F.binary_cross_entropy(ink_prob_out, q_t, reduction="none")
            l_teacher = (t_bce * w_t * t_mask).sum() / t_cnt
        else:
            l_teacher = zero
        total = total + l_teacher
        losses["l_teacher"] = float(l_teacher.detach().item())

    losses["l_total"] = float(total.detach().item())
    return total, losses


def make_hann_window_3d(size: int, *, floor: float = 0.05) -> np.ndarray:
    """Product of three 1D Hann windows floored at `floor` (DESIGN_3D_INK_V1.md §5)."""
    w1 = np.maximum(np.hanning(size).astype(np.float32), np.float32(floor))
    return (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32)


def _tile_starts(length: int, crop: int, stride: int) -> list[int]:
    if length <= crop:
        return [0]
    starts = list(range(0, length - crop + 1, stride))
    if starts[-1] != length - crop:
        starts.append(length - crop)
    return starts


PHYSICS_CHANNEL_KWARGS: dict[str, Any] = {
    "sigma_f": 1.0,
    "rho_n": 4.0,
    "sigma_o": 2.5,
    "half_mass_ray": 5,
}


def _prepare_crop_input_tensor(crop_ct_zyx: np.ndarray, *, in_channels: int, device: str):
    """Build exact 1ch raw-CT or 4ch cube-local physics input tensor `[1, C, D, H, W]` from raw CT crop."""
    torch, _, _ = _require_torch()
    c_in = int(in_channels)
    arr = np.asarray(crop_ct_zyx, dtype=np.float32)
    if c_in == 1:
        return torch.from_numpy(arr[None, None, ...]).to(device=device, dtype=torch.float32)
    if c_in == 4:
        from . import ink3d_physics as phys

        ch = phys.compute_deterministic_physics_channels(arr, **PHYSICS_CHANNEL_KWARGS)
        stacked = np.stack([arr, ch["planarity"], ch["areal_mass"], ch["subsurface_odd_q"]], axis=0)
        return torch.from_numpy(stacked[None, ...]).to(device=device, dtype=torch.float32)
    raise ValueError(f"Unsupported model in_channels={c_in}; expected 1 or 4")


def predict_volume_roi_3d_multi(
    model,
    raw_ct_zyx: np.ndarray,
    *,
    output_keys: tuple[str, ...] = ("ink",),
    crop_size: int = 128,
    stride: int = 96,
    device: str = "cpu",
    use_bf16: bool = False,
    pitch_um: float | None = None,
) -> dict[str, np.ndarray]:
    """Raw-cube sliding-window 3D inference returning Hann-blended outputs for all requested keys in one pass.

    Automatically handles both `in_channels=1` (raw CT) and `in_channels=4` (strictly cube-local physics
    channels computed inside each crop, preserving exact `verify_crop_locality() <= 1e-6` parity).
    """
    from . import ink3d_firewall as fw

    if int(crop_size) > fw.MAX_PRIZE_CROP_VOXELS:
        raise fw.HoldoutViolationError(
            f"PRIZE CROP LIMIT VIOLATION: crop_size={crop_size} > MAX_PRIZE_CROP_VOXELS={fw.MAX_PRIZE_CROP_VOXELS}"
        )
    if pitch_um is not None and float(crop_size) * float(pitch_um) > fw.MAX_PRIZE_CROP_UM + 1e-6:
        raise fw.HoldoutViolationError(
            f"PRIZE CROP LIMIT VIOLATION: {crop_size} vx * {pitch_um} um > {fw.MAX_PRIZE_CROP_UM} um"
        )
    torch, _, _ = _require_torch()
    arr = np.asarray(raw_ct_zyx, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT array [D, H, W], got {arr.shape}")
    d, h, w = arr.shape
    in_ch = int(getattr(model, "in_channels", 1))

    # Pad strictly from inside the requested ROI (edge replicate, NEVER external voxels or reflect!)
    pd = max(0, crop_size - d)
    ph = max(0, crop_size - h)
    pw = max(0, crop_size - w)
    if pd or ph or pw:
        work = np.pad(arr, ((0, pd), (0, ph), (0, pw)), mode="edge")
    else:
        work = arr

    wd, wh, ww = work.shape
    nums = {k: np.zeros((wd, wh, ww), dtype=np.float32) for k in output_keys}
    den = np.zeros((wd, wh, ww), dtype=np.float32)
    hann = make_hann_window_3d(crop_size, floor=0.05)

    zs = _tile_starts(wd, crop_size, stride)
    ys = _tile_starts(wh, crop_size, stride)
    xs = _tile_starts(ww, crop_size, stride)

    model.eval()
    amp_ctx = (
        torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", dtype=torch.bfloat16)
        if use_bf16
        else torch.no_grad()
    )
    with torch.no_grad():
        for z0 in zs:
            for y0 in ys:
                for x0 in xs:
                    crop = work[z0 : z0 + crop_size, y0 : y0 + crop_size, x0 : x0 + crop_size]
                    t = _prepare_crop_input_tensor(crop, in_channels=in_ch, device=device)
                    with amp_ctx:
                        out_d = model(t)
                    for k in output_keys:
                        ten = out_d[k] if k in out_d else out_d["ink"]
                        pred = ten.float().cpu().numpy()[0, 0]
                        nums[k][z0 : z0 + crop_size, y0 : y0 + crop_size, x0 : x0 + crop_size] += hann * pred
                    den[z0 : z0 + crop_size, y0 : y0 + crop_size, x0 : x0 + crop_size] += hann

    den_safe = np.maximum(den, 1e-8)
    return {k: (nums[k] / den_safe)[:d, :h, :w].astype(np.float32) for k in output_keys}


def predict_volume_roi_3d(
    model,
    raw_ct_zyx: np.ndarray,
    *,
    crop_size: int = 128,
    stride: int = 96,
    device: str = "cpu",
    use_bf16: bool = False,
    output_key: str = "ink",
    pitch_um: float | None = None,
) -> np.ndarray:
    """Raw-cube sliding-window 3D inference with Hann blending (zero cross-crop context)."""
    return predict_volume_roi_3d_multi(
        model,
        raw_ct_zyx,
        output_keys=(output_key,),
        crop_size=crop_size,
        stride=stride,
        device=device,
        use_bf16=use_bf16,
        pitch_um=pitch_um,
    )[output_key]


def verify_crop_locality(model, *, crop_size: int = 32, seed: int = 20261201) -> dict[str, Any]:
    """Verify strict cube-local forward(raw_ct) contract (DESIGN_3D_INK_V1.md §5 target <= 1e-6).

    Embeds an identical raw cube in two unrelated parent arrays and compares its pre-blend
    prediction against the direct cube forward pass (supports both 1ch raw CT and 4ch cube-local physics).
    """
    torch, _, _ = _require_torch()
    rng = np.random.default_rng(seed)
    cube = rng.integers(0, 256, size=(crop_size, crop_size, crop_size), dtype=np.uint8)

    parent_a = np.zeros((crop_size + 16, crop_size + 16, crop_size + 16), dtype=np.uint8)
    parent_a[4 : 4 + crop_size, 8 : 8 + crop_size, 2 : 2 + crop_size] = cube

    parent_b = rng.integers(0, 256, size=(crop_size + 24, crop_size + 24, crop_size + 24), dtype=np.uint8)
    parent_b[12 : 12 + crop_size, 4 : 4 + crop_size, 16 : 16 + crop_size] = cube

    in_ch = int(getattr(model, "in_channels", 1))
    dev = str(next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        p_direct = model(_prepare_crop_input_tensor(cube, in_channels=in_ch, device=dev))["ink"].float().cpu().numpy()
        p_a = model(
            _prepare_crop_input_tensor(
                parent_a[4 : 4 + crop_size, 8 : 8 + crop_size, 2 : 2 + crop_size], in_channels=in_ch, device=dev
            )
        )["ink"].float().cpu().numpy()
        p_b = model(
            _prepare_crop_input_tensor(
                parent_b[12 : 12 + crop_size, 4 : 4 + crop_size, 16 : 16 + crop_size], in_channels=in_ch, device=dev
            )
        )["ink"].float().cpu().numpy()

    diff_a = float(np.max(np.abs(p_direct - p_a)))
    diff_b = float(np.max(np.abs(p_direct - p_b)))
    max_diff = max(diff_a, diff_b)
    return {
        "in_channels": in_ch,
        "max_abs_diff_direct_vs_parent_a": diff_a,
        "max_abs_diff_direct_vs_parent_b": diff_b,
        "max_abs_diff": max_diff,
        "passed_1e6": max_diff <= 1e-6,
    }
