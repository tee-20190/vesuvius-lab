"""Phase B CONVERGED_GO Compact Paired-Face 3D GroupNorm Student & `rvsf-9um` Geometry Field.

Implements the unanimous blind-council architecture (`EXP-20261203-MAIN-032`):
1. Crop-local Otsu non-air `[p1, p99]` normalization mapped to `[-1, 1]` (zero cross-crop stats,
   zero voxel-spacing shortcut, zero external mesh).
2. Lossless `2^3` space-to-depth packing (`1x256^3 -> 8x128^3`) -> 5-stage GroupNorm(8) depthwise-
   separable 3D ResUNet (`widths=(32, 48, 80, 128, 192)`) -> skip decoder -> lossless `2^3` unpack
   to `16x256^3` native slab head (exposing coarse `enc_16`/`enc_32` features for offline Stage-1
   `e041ca87` distillation with ZERO runtime ViT).
3. Geometry heads (`rvsf-9um` exportable via `withhold_ink_head=True`): `mid_sheet_logit`,
   `axis_xyz`, `face_offsets` `(d_plus, d_minus)` in `[0.5, 4.0]` vx, `recto_side_logit`,
   `resolvability_logit`, experimental `layer_count_logit`, and `8` appearance channels.
4. Axis-reversal + face-swap equivariant Paired-Face Raw-CT Ink MLP: samples raw normalized CT at
   native `1-vx` spacing via exact Catmull-Rom cubic interpolation at 5 outward normal taps
   `(-2, -1, 0, +1, +2)` + 4 parity-even tangent taps on BOTH predicted faces.
5. Deterministic unique-owner narrow writeout (`<= +/-2.0 vx` cosine band) with calibrated
   abstention (`0.0` on unresolved fused contacts) + stride-160 (`192^3` core, `32-vx` context)
   deterministic cosine overlap blending (`predict_z_roi_paired_face`).

Torch is imported lazily inside functions/builders so importing `vesuvius_lab` stays torch-free.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ink3d_firewall as fw
from . import ink3d_model as m3d

DEFAULT_PAIRED_FACE_WIDTHS: tuple[int, ...] = (32, 48, 80, 128, 192)


def _require_torch():
    import torch
    from torch import nn
    from torch.nn import functional as F

    return torch, nn, F


def normalize_crop_otsu_p1_p99(ct_raw):
    """Crop-local Otsu non-air `[p1, p99]` normalization mapped linearly to `[-1.0, 1.0]`.

    Strictly confined to each input tensor `[B, 1, D, H, W]` with zero cross-crop statistics.
    """
    torch, _, _ = _require_torch()
    x = ct_raw.float()
    b = x.shape[0]
    outs = []
    for bi in range(b):
        vol = x[bi, 0]
        flat = vol.reshape(-1)
        finite = flat[torch.isfinite(flat)]
        if finite.numel() < 64:
            outs.append(torch.zeros_like(vol))
            continue
        vmin = float(finite.min().item())
        vmax = float(finite.max().item())
        if vmax - vmin <= 1e-6:
            outs.append(torch.zeros_like(vol))
            continue
        # Exact 64-bin Otsu threshold strictly inside this single crop
        n_bins = 64
        hist = torch.histc(finite, bins=n_bins, min=vmin, max=vmax).double()
        total = float(hist.sum().item())
        if total <= 0.0:
            outs.append(torch.zeros_like(vol))
            continue
        prob = hist / total
        edges = torch.linspace(vmin, vmax, steps=n_bins + 1, device=hist.device, dtype=torch.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        omega = torch.cumsum(prob, dim=0)
        mu = torch.cumsum(prob * centers, dim=0)
        mu_t = mu[-1]
        denom = omega * (1.0 - omega)
        valid_b = denom > 1e-12
        sigma_b2 = torch.where(valid_b, ((mu_t * omega - mu) ** 2) / denom.clamp_min(1e-12), torch.zeros_like(denom))
        best_idx = int(torch.argmax(sigma_b2).item())
        # Upper edge of winning low-class bin strictly separates low air bin (e.g. bin 0 zeros) from foreground!
        otsu_thr = float(edges[best_idx + 1].item())
        fg = finite[finite > otsu_thr]
        sel = fg if fg.numel() >= 64 else finite
        q = torch.quantile(sel, sel.new_tensor([0.01, 0.99]))
        lo, hi = q[0], q[1]
        if float((hi - lo).item()) <= 1e-6 and sel is fg:
            q = torch.quantile(finite, finite.new_tensor([0.01, 0.99]))
            lo, hi = q[0], q[1]
        if float((hi - lo).item()) <= 1e-6:
            lo, hi = sel.min(), sel.max()
        if float((hi - lo).item()) <= 1e-6:
            lo, hi = finite.min(), finite.max()
        if float((hi - lo).item()) <= 1e-6:
            outs.append(torch.zeros_like(vol))
        else:
            norm = 2.0 * ((vol - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0) - 1.0
            outs.append(torch.where(torch.isfinite(vol), norm, torch.zeros_like(vol)))
    return torch.stack(outs, dim=0).unsqueeze(1)


def space_to_depth_3d_2x(x):
    """Lossless `2^3` 3D space-to-depth packing: `[B, C, D, H, W] -> [B, 8*C, D//2, H//2, W//2]`."""
    b, c, d, h, w = x.shape
    if (d % 2) != 0 or (h % 2) != 0 or (w % 2) != 0:
        raise ValueError(f"space_to_depth_3d_2x requires even spatial dims, got {(d, h, w)}")
    x = x.reshape(b, c, d // 2, 2, h // 2, 2, w // 2, 2)
    x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
    return x.reshape(b, c * 8, d // 2, h // 2, w // 2)


def depth_to_space_3d_2x(x):
    """Exact inverse of `space_to_depth_3d_2x`: `[B, 8*C, D, H, W] -> [B, C, 2*D, 2*H, 2*W]`."""
    b, c8, d, h, w = x.shape
    if (c8 % 8) != 0:
        raise ValueError(f"depth_to_space_3d_2x requires channels divisible by 8, got {c8}")
    c = c8 // 8
    x = x.reshape(b, c, 2, 2, 2, d, h, w)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
    return x.reshape(b, c, d * 2, h * 2, w * 2)


def _parity_even_tangent_pair(axis_xyz):
    """Construct orthonormal tangents `(t1_xyz, t2_xyz)` perpendicular to `axis_xyz` such that
    the unordered pairs `{+t1, -t1}` and `{+t2, -t2}` are strictly invariant under `axis_xyz -> -axis_xyz`.
    """
    torch, _, F = _require_torch()
    n = F.normalize(axis_xyz.float(), dim=1, eps=1e-6)  # [B, 3, ...]
    use_y = n[:, 0:1].abs() >= 0.9
    rx = torch.where(use_y, torch.zeros_like(n[:, 0:1]), torch.ones_like(n[:, 0:1]))
    ry = torch.where(use_y, torch.ones_like(n[:, 0:1]), torch.zeros_like(n[:, 0:1]))
    rz = torch.zeros_like(n[:, 0:1])
    ref = torch.cat((rx, ry, rz), dim=1)
    # cross(n, ref): flips sign under n -> -n, so {+t1, -t1} is invariant
    t1 = F.normalize(torch.cross(n, ref, dim=1), dim=1, eps=1e-6)
    # cross(n, t1): sign invariant under n -> -n since (-n) x (-t1) = +(n x t1)
    t2 = F.normalize(torch.cross(n, t1, dim=1), dim=1, eps=1e-6)
    return t1, t2


def score_paired_faces_from_raw_ct(
    ct_norm,
    axis_xyz,
    face_offsets,
    appearance,
    ink_mlp,
    *,
    normal_taps: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0),
    tangent_radius: float = 1.0,
):
    """Score `+` and `-` faces identically along each face's outward normal via exact 3D Catmull-Rom.

    Guaranteed mathematically invariant under simultaneous:
      `axis_xyz -> -axis_xyz`, `(d_plus, d_minus) -> (d_minus, d_plus)`,
    swapping `(logit_plus, logit_minus)` to `(logit_minus, logit_plus)` with `max_abs_diff <= 1e-6`.
    """
    torch, _, F = _require_torch()
    _, _, d, h, w = ct_norm.shape
    n_xyz = F.normalize(axis_xyz.float(), dim=1, eps=1e-6)
    t1_xyz, t2_xyz = _parity_even_tangent_pair(n_xyz)

    zz, yy, xx = torch.meshgrid(
        torch.arange(d, device=ct_norm.device, dtype=torch.float32),
        torch.arange(h, device=ct_norm.device, dtype=torch.float32),
        torch.arange(w, device=ct_norm.device, dtype=torch.float32),
        indexing="ij",
    )
    base_zyx = torch.stack((zz, yy, xx), dim=-1).unsqueeze(0)  # [1, D, H, W, 3]

    def _to_zyx(vec_xyz):
        return torch.stack((vec_xyz[:, 2], vec_xyz[:, 1], vec_xyz[:, 0]), dim=-1).float()

    n_zyx = _to_zyx(n_xyz)
    t1_zyx = _to_zyx(t1_xyz) * float(tangent_radius)
    t2_zyx = _to_zyx(t2_xyz) * float(tangent_radius)

    def _eval_one_face(center_zyx, outward_zyx):
        taps = [
            m3d.sample_3d_cubic_catmull_rom(ct_norm, center_zyx + float(t_off) * outward_zyx)
            for t_off in normal_taps
        ]
        # Parity-even symmetric tangent pair statistics (bit-identical under n -> -n)
        s_t1 = 0.5 * (
            m3d.sample_3d_cubic_catmull_rom(ct_norm, center_zyx + t1_zyx)
            + m3d.sample_3d_cubic_catmull_rom(ct_norm, center_zyx - t1_zyx)
        )
        s_t2 = 0.5 * (
            m3d.sample_3d_cubic_catmull_rom(ct_norm, center_zyx + t2_zyx)
            + m3d.sample_3d_cubic_catmull_rom(ct_norm, center_zyx - t2_zyx)
        )
        t_mean = 0.5 * (s_t1 + s_t2)
        t_aniso = (s_t1 - s_t2).abs()
        feat = torch.cat([*taps, t_mean, t_aniso, appearance.float()], dim=1)
        return ink_mlp(feat).float()

    d_plus = face_offsets[:, 0:1].float().permute(0, 2, 3, 4, 1)  # [B, D, H, W, 1]
    d_minus = face_offsets[:, 1:2].float().permute(0, 2, 3, 4, 1)

    c_plus = base_zyx + d_plus * n_zyx
    c_minus = base_zyx - d_minus * n_zyx
    logit_plus = _eval_one_face(c_plus, n_zyx)
    logit_minus = _eval_one_face(c_minus, -n_zyx)
    return logit_plus, logit_minus


def writeout_narrow_recto_band(
    mid_sheet_logit,
    axis_xyz,
    face_offsets,
    recto_side_logit,
    resolvability_logit,
    logit_plus,
    logit_minus,
    *,
    max_band_vx: float = 2.0,
    mid_sheet_thresh: float = 0.5,
    resolvability_thresh: float = 0.5,
):
    """Deterministic unique-owner narrow recto writeout (`<= +/-2.0 vx` cosine band) with calibrated abstention.

    For every confident, resolvable mid-sheet ridge anchor:
    - Selects the unique winning recto face (`+axis` if `p_side >= 0.5` else `-axis`).
    - Writes its ink probability strictly within `|dist| <= max_band_vx` (`<= 2.0 vx`) using
      a smooth cosine falloff `cos(pi * |dist| / (2 * max_band_vx))` along the outward normal,
      keeping every voxel owned by its nearest anchor (no blurring across neighboring wraps).
    - Abstains (`0.0`) wherever `sigmoid(resolvability_logit) < resolvability_thresh`.
    """
    torch, _, F = _require_torch()
    b, _, d, h, w = mid_sheet_logit.shape
    device = mid_sheet_logit.device
    max_b = float(max_band_vx)
    if max_b <= 0.0 or max_b > 2.0 + 1e-6:
        raise ValueError(f"max_band_vx must be in (0, 2.0], got {max_b}")

    n_xyz = F.normalize(axis_xyz.float(), dim=1, eps=1e-6)
    p_mid = mid_sheet_logit.float().sigmoid()
    p_res = resolvability_logit.float().sigmoid()
    side_l = recto_side_logit.float()
    p_plus = logit_plus.float().sigmoid()
    p_minus = logit_minus.float().sigmoid()

    # Exact symmetric recto-vs-verso selection; exact tie (|side_logit| <= 1e-6) abstains symmetrically!
    is_side_tie = side_l.abs() <= 1e-6
    is_plus = side_l > 0.0
    recto_prob = torch.where(is_plus, p_plus, p_minus)
    recto_off = torch.where(is_plus, face_offsets[:, 0:1].float(), face_offsets[:, 1:2].float())
    recto_dir_xyz = torch.where(is_plus, n_xyz, -n_xyz)

    # 1D normal-axis NMS: suppress ONLY along the dominant sheet-normal axis so sloped planar ridges stay intact!
    p_pad = F.pad(p_mid, (1, 1, 1, 1, 1, 1), mode="constant", value=-1.0)
    max_x = torch.maximum(p_pad[:, :, 1:-1, 1:-1, :-2], p_pad[:, :, 1:-1, 1:-1, 2:])
    max_y = torch.maximum(p_pad[:, :, 1:-1, :-2, 1:-1], p_pad[:, :, 1:-1, 2:, 1:-1])
    max_z = torch.maximum(p_pad[:, :, :-2, 1:-1, 1:-1], p_pad[:, :, 2:, 1:-1, 1:-1])
    dom_axis = torch.argmax(n_xyz.abs(), dim=1, keepdim=True)  # 0=x, 1=y, 2=z (invariant under n -> -n)
    nbr_max = torch.where(dom_axis == 0, max_x, torch.where(dom_axis == 1, max_y, max_z))

    is_anchor = (p_mid >= float(mid_sheet_thresh)) & (p_mid >= nbr_max - 1e-6)
    is_resolvable = (p_res >= float(resolvability_thresh)) & (~is_side_tie)
    active = is_anchor & is_resolvable
    abstained = is_anchor & (~is_resolvable)

    out = torch.zeros((b, 1, d, h, w), device=device, dtype=torch.float32)

    # Collision-free unique-owner nearest-anchor writeout inside [-ceil(max_b)..+ceil(max_b)]
    # BOTH resolved recto faces (val = ink * falloff, res = 1) AND unresolved contact faces (val = 0.0, res = 0)
    # compete by exact Euclidean distance so neighboring resolved wraps can NEVER paint onto unresolved faces!
    rad = math.ceil(max_b)
    offsets_1d = list(range(-rad, rad + 1))

    def _emit_candidates(
        rz, ry, rx, dz_v, dy_v, dx_v, ink_v, res_flag: int
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        lins, d2s, ress, vals = [], [], [], []
        for step_k in offsets_1d:
            tz = torch.round(rz + float(step_k) * dz_v).long()
            ty = torch.round(ry + float(step_k) * dy_v).long()
            tx = torch.round(rx + float(step_k) * dx_v).long()
            in_b = (tz >= 0) & (tz < d) & (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
            if not bool(in_b.any()):
                continue
            tz_ok, ty_ok, tx_ok = tz[in_b], ty[in_b], tx[in_b]
            dist2 = (tz_ok.float() - rz[in_b]) ** 2 + (ty_ok.float() - ry[in_b]) ** 2 + (tx_ok.float() - rx[in_b]) ** 2
            within = dist2 <= (max_b * max_b + 1e-6)
            if not bool(within.any()):
                continue
            tz_w, ty_w, tx_w = tz_ok[within], ty_ok[within], tx_ok[within]
            d2_w = dist2[within]
            lin = tz_w * (h * w) + ty_w * w + tx_w
            if res_flag == 1:
                dist_w = torch.sqrt(d2_w.clamp_min(0.0))
                falloff = torch.cos(0.5 * math.pi * (dist_w / max_b).clamp(0.0, 1.0))
                val_w = ink_v[in_b][within] * falloff
            else:
                val_w = torch.zeros_like(d2_w)
            lins.append(lin)
            d2s.append(d2_w)
            ress.append(torch.full_like(lin, res_flag, dtype=torch.int8))
            vals.append(val_w)
        return lins, d2s, ress, vals

    for bi in range(b):
        act_idx = torch.nonzero(active[bi, 0], as_tuple=False)  # [N, 3] (z, y, x)
        abs_idx = torch.nonzero(abstained[bi, 0], as_tuple=False)
        if act_idx.numel() == 0:
            continue

        all_lin_parts: list[Any] = []
        all_d2_parts: list[Any] = []
        all_res_parts: list[Any] = []
        all_val_parts: list[Any] = []

        # 1. Resolved anchors emit their unique recto face
        az, ay, ax = act_idx[:, 0].float(), act_idx[:, 1].float(), act_idx[:, 2].float()
        off_v = recto_off[bi, 0, act_idx[:, 0], act_idx[:, 1], act_idx[:, 2]]
        dx_v = recto_dir_xyz[bi, 0, act_idx[:, 0], act_idx[:, 1], act_idx[:, 2]]
        dy_v = recto_dir_xyz[bi, 1, act_idx[:, 0], act_idx[:, 1], act_idx[:, 2]]
        dz_v = recto_dir_xyz[bi, 2, act_idx[:, 0], act_idx[:, 1], act_idx[:, 2]]
        ink_v = recto_prob[bi, 0, act_idx[:, 0], act_idx[:, 1], act_idx[:, 2]]
        l_p, d_p, r_p, v_p = _emit_candidates(
            az + off_v * dz_v, ay + off_v * dy_v, ax + off_v * dx_v, dz_v, dy_v, dx_v, ink_v, res_flag=1
        )
        all_lin_parts.extend(l_p)
        all_d2_parts.extend(d_p)
        all_res_parts.extend(r_p)
        all_val_parts.extend(v_p)

        # 2. Unresolved anchors emit symmetric blocking surfaces (+face, -face, mid-sheet) with val=0.0, res=0
        if abs_idx.numel() > 0:
            uz, uy, ux = abs_idx[:, 0].float(), abs_idx[:, 1].float(), abs_idx[:, 2].float()
            dp_u = face_offsets[bi, 0, abs_idx[:, 0], abs_idx[:, 1], abs_idx[:, 2]].float()
            dm_u = face_offsets[bi, 1, abs_idx[:, 0], abs_idx[:, 1], abs_idx[:, 2]].float()
            nx_u = n_xyz[bi, 0, abs_idx[:, 0], abs_idx[:, 1], abs_idx[:, 2]]
            ny_u = n_xyz[bi, 1, abs_idx[:, 0], abs_idx[:, 1], abs_idx[:, 2]]
            nz_u = n_xyz[bi, 2, abs_idx[:, 0], abs_idx[:, 1], abs_idx[:, 2]]
            dummy_ink = torch.zeros_like(uz)
            for cz_u, cy_u, cx_u, ddz, ddy, ddx in (
                (uz + dp_u * nz_u, uy + dp_u * ny_u, ux + dp_u * nx_u, nz_u, ny_u, nx_u),
                (uz - dm_u * nz_u, uy - dm_u * ny_u, ux - dm_u * nx_u, -nz_u, -ny_u, -nx_u),
                (uz, uy, ux, nz_u, ny_u, nx_u),
            ):
                l_u, d_u, r_u, v_u = _emit_candidates(cz_u, cy_u, cx_u, ddz, ddy, ddx, dummy_ink, res_flag=0)
                all_lin_parts.extend(l_u)
                all_d2_parts.extend(d_u)
                all_res_parts.extend(r_u)
                all_val_parts.extend(v_u)

        if not all_lin_parts:
            continue

        all_lin = torch.cat(all_lin_parts, dim=0)
        all_d2 = torch.cat(all_d2_parts, dim=0)
        all_res = torch.cat(all_res_parts, dim=0)
        all_val = torch.cat(all_val_parts, dim=0)

        # Exact collision-free deterministic lexicographic minimum per voxel:
        # Primary: voxel lin; Secondary: smallest Euclidean dist2; Tertiary: unresolved blocker (0) beats resolved (1);
        # Quaternary: smallest val (symmetric under axis reversal).
        order = torch.argsort(all_val, stable=True)
        order = order[torch.argsort(all_res[order], stable=True)]
        order = order[torch.argsort(all_d2[order], stable=True)]
        order = order[torch.argsort(all_lin[order], stable=True)]
        lin_s = all_lin[order]
        val_s = all_val[order]
        is_first = torch.ones_like(lin_s, dtype=torch.bool)
        if lin_s.numel() > 1:
            is_first[1:] = lin_s[1:] != lin_s[:-1]
        flat_out = torch.zeros((d * h * w,), device=device, dtype=torch.float32)
        flat_out[lin_s[is_first]] = val_s[is_first]
        out[bi, 0] = flat_out.reshape(d, h, w)

    return out, {
        "anchor_count": int(is_anchor.sum().item()),
        "resolved_anchor_count": int(active.sum().item()),
        "abstained_anchor_count": int(abstained.sum().item()),
        "abstention_rate": float(abstained.sum().item()) / max(float(is_anchor.sum().item()), 1.0),
    }


def build_paired_face_student_3d(
    *,
    widths: tuple[int, ...] = DEFAULT_PAIRED_FACE_WIDTHS,
    withhold_ink_head: bool = False,
    use_grad_checkpoint: bool = False,
    appearance_channels: int = 8,
):
    """Build the Phase B `CONVERGED_GO` Compact Paired-Face 3D GroupNorm Student (or `rvsf-9um` geometry-only)."""
    torch, nn, F = _require_torch()
    chs = tuple(int(c) for c in widths)
    if len(chs) != 5:
        raise ValueError(f"Expected 5 encoder stages, got {chs}")
    for c in chs:
        if c % 8 != 0:
            raise ValueError(f"Every stage width must be divisible by 8 for GroupNorm, got {chs}")
    app_ch = int(appearance_channels)

    class DepthwiseResidual3D(nn.Module):
        def __init__(self, cin: int, cout: int) -> None:
            super().__init__()
            self.dw1 = nn.Conv3d(cin, cin, 3, padding=1, groups=cin, bias=False)
            self.pw1 = nn.Conv3d(cin, cout, 1, bias=False)
            self.gn1 = nn.GroupNorm(8, cout)
            self.dw2 = nn.Conv3d(cout, cout, 3, padding=1, groups=cout, bias=False)
            self.pw2 = nn.Conv3d(cout, cout, 1, bias=False)
            self.gn2 = nn.GroupNorm(8, cout)
            self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1, bias=False)

        def forward(self, x):
            h = F.silu(self.gn1(self.pw1(self.dw1(x))))
            h = self.gn2(self.pw2(self.dw2(h)))
            return F.silu(h + self.skip(x))

    class PairedFaceStudent3D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_channels = 1
            self.widths = chs
            self.withhold_ink_head = bool(withhold_ink_head)
            self.use_grad_checkpoint = bool(use_grad_checkpoint)
            self.appearance_channels = app_ch

            # Lossless 2^3 pack yields 8 channels at D/2 resolution
            self.stem = nn.Sequential(
                nn.Conv3d(8, chs[0], 1, bias=False),
                nn.GroupNorm(8, chs[0]),
                nn.SiLU(),
            )
            self.enc = nn.ModuleList(
                [DepthwiseResidual3D(chs[0] if i == 0 else chs[i - 1], chs[i]) for i in range(5)]
            )
            self.dec = nn.ModuleList(
                [DepthwiseResidual3D(chs[i + 1] + chs[i], chs[i]) for i in range(3, -1, -1)]
            )
            # Project 32x(D/2)^3 -> 128x(D/2)^3 -> lossless 2^3 unpack to 16xD^3 native slab head
            self.pre_unpack = nn.Sequential(
                nn.Conv3d(chs[0], 128, 1, bias=False),
                nn.GroupNorm(8, 128),
                nn.SiLU(),
            )
            self.native_refine = nn.Sequential(
                nn.Conv3d(16, 16, 3, padding=1, groups=16, bias=False),
                nn.Conv3d(16, 16, 1, bias=False),
                nn.GroupNorm(8, 16),
                nn.SiLU(),
            )
            # Geometry heads (rvsf-9um)
            self.mid_sheet_head = nn.Conv3d(16, 1, 1)
            self.axis_head = nn.Conv3d(16, 3, 1)
            self.face_offsets_head = nn.Conv3d(16, 2, 1)
            self.recto_side_head = nn.Conv3d(16, 1, 1)
            self.resolvability_head = nn.Conv3d(16, 1, 1)
            self.layer_count_head = nn.Conv3d(16, 1, 1)
            self.appearance_head = nn.Conv3d(16, app_ch, 1)

            if not self.withhold_ink_head:
                # 5 normal taps + 2 symmetric tangent stats + appearance channels -> 1 logit per face
                mlp_in = 7 + app_ch
                self.ink_mlp = nn.Sequential(
                    nn.Conv3d(mlp_in, 32, 1),
                    nn.SiLU(),
                    nn.Conv3d(32, 16, 1),
                    nn.SiLU(),
                    nn.Conv3d(16, 1, 1),
                )
            else:
                self.ink_mlp = None

        def _run(self, block, x):
            if self.training and self.use_grad_checkpoint:
                return torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            return block(x)

        def forward(
            self,
            ct_raw,
            *,
            return_features: bool = False,
            apply_narrow_writeout: bool = False,
            max_band_vx: float = 2.0,
            resolvability_thresh: float = 0.5,
        ) -> dict[str, Any]:
            if ct_raw.ndim != 5 or ct_raw.shape[1] != 1:
                raise ValueError(f"Expected [B, 1, D, H, W] raw CT tensor, got {tuple(ct_raw.shape)}")
            _, _, d, h, w = ct_raw.shape
            if min(d, h, w) < 32 or (d % 16) != 0 or (h % 16) != 0 or (w % 16) != 0:
                raise ValueError(f"PairedFaceStudent3D requires dims >= 32 and divisible by 16, got {(d, h, w)}")

            ct_norm = normalize_crop_otsu_p1_p99(ct_raw)
            packed = space_to_depth_3d_2x(ct_norm)
            f = self.stem(packed)

            skips = []
            enc_feats: dict[str, Any] = {}
            for idx, block in enumerate(self.enc):
                if idx > 0:
                    skips.append(f)
                    f = F.avg_pool3d(f, 2)
                f = self._run(block, f)
                if idx == 2:
                    enc_feats["enc_32"] = f  # 32^3 when input is 256^3
                elif idx == 3:
                    enc_feats["enc_16"] = f  # 16^3 when input is 256^3

            for block, skip in zip(self.dec, reversed(skips), strict=True):
                up = F.interpolate(f, size=skip.shape[-3:], mode="trilinear", align_corners=False)
                f = self._run(block, torch.cat((up, skip), dim=1))

            native_f = self.native_refine(depth_to_space_3d_2x(self.pre_unpack(f)))

            mid_sheet_logit = self.mid_sheet_head(native_f).float()
            axis_xyz = F.normalize(self.axis_head(native_f).float(), dim=1, eps=1e-6)
            face_offsets = 0.5 + 3.5 * self.face_offsets_head(native_f).float().sigmoid()
            recto_side_logit = self.recto_side_head(native_f).float()
            resolvability_logit = self.resolvability_head(native_f).float()
            layer_count_logit = self.layer_count_head(native_f).float()
            appearance = self.appearance_head(native_f).float()

            out: dict[str, Any] = {
                "mid_sheet_logit": mid_sheet_logit,
                "axis_xyz": axis_xyz,
                "face_offsets": face_offsets,
                "recto_side_logit": recto_side_logit,
                "resolvability_logit": resolvability_logit,
                "layer_count_logit": layer_count_logit,
                "appearance": appearance,
            }
            if return_features:
                out.update(enc_feats)

            if self.ink_mlp is not None:
                logit_plus, logit_minus = score_paired_faces_from_raw_ct(
                    ct_norm, axis_xyz, face_offsets, appearance, self.ink_mlp
                )
                p_side = recto_side_logit.sigmoid()
                p_res = resolvability_logit.sigmoid()
                # Soft equivariant ink expectation (for differentiable training) and narrow writeout (for inference)
                ink_soft = p_res * (p_side * logit_plus.sigmoid() + (1.0 - p_side) * logit_minus.sigmoid())
                out["logit_plus"] = logit_plus
                out["logit_minus"] = logit_minus
                out["ink_soft"] = ink_soft
                if apply_narrow_writeout:
                    ink_band, wo_stats = writeout_narrow_recto_band(
                        mid_sheet_logit,
                        axis_xyz,
                        face_offsets,
                        recto_side_logit,
                        resolvability_logit,
                        logit_plus,
                        logit_minus,
                        max_band_vx=max_band_vx,
                        resolvability_thresh=resolvability_thresh,
                    )
                    out["ink"] = ink_band
                    out["writeout_stats"] = wo_stats
                else:
                    out["ink"] = ink_soft
            return out

    return PairedFaceStudent3D()


def make_core_cosine_window_1d(length: int, taper: int, *, floor: float = 0.05) -> np.ndarray:
    """1D flat-top Tukey/cosine taper window inside a retained tile core (strictly positive >= floor)."""
    n = int(length)
    t = max(0, min(int(taper), n // 2))
    w = np.ones(n, dtype=np.float32)
    if t > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(t, dtype=np.float32) + 0.5) / float(t)))
        ramp = np.maximum(ramp, np.float32(floor))
        w[:t] = ramp
        w[-t:] = ramp[::-1]
    return w


def _grid_starts(length: int, crop: int, stride: int) -> list[int]:
    if length <= crop:
        return [0]
    starts = list(range(0, length - crop + 1, stride))
    if starts[-1] != length - crop:
        starts.append(length - crop)
    return starts


def predict_z_roi_paired_face(
    model,
    raw_ct_zyx: np.ndarray,
    *,
    crop_size: int = 256,
    core_size: int = 192,
    stride: int = 160,
    taper_vx: int = 16,
    pitch_um: float = 9.362,
    output_key: str = "ink",
    apply_narrow_writeout: bool = True,
    device: str = "cpu",
    use_bf16: bool = False,
    grid_origin_offset: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Deterministic stride-160 (`192^3` retained core, `32-vx` context) cosine overlap blender.

    Enforces `HoldoutFirewall.assert_inference_crop_legal` (`<= 256^3` and `<= 2.5 mm`),
    `0 < stride <= core_size` (zero uncovered tile gaps), and defaults `apply_narrow_writeout=True`
    so production `$150K` inference uses narrow recto-band writeout + unresolved-contact abstention.
    At interior crop faces, discards the outer `(crop_size - core_size) // 2` context halo; at
    physical volume boundaries, extends retention cleanly to the volume face so zero voxels are dropped.
    Evaluated abstentions (`0.0`) remain included in the denominator so overlap averages stay calibrated.
    """
    torch, _, _ = _require_torch()
    fw.HoldoutFirewall().assert_inference_crop_legal((int(crop_size), int(crop_size), int(crop_size)), float(pitch_um))
    if core_size <= 0 or core_size > crop_size or (crop_size - core_size) % 2 != 0:
        raise ValueError(f"core_size={core_size} must be in (0, crop_size={crop_size}] with even margin")
    if int(stride) <= 0 or int(stride) > int(core_size):
        raise ValueError(
            f"stride={stride} must satisfy 0 < stride <= core_size={core_size} to guarantee zero uncovered tile gaps"
        )
    margin = (int(crop_size) - int(core_size)) // 2

    arr = np.asarray(raw_ct_zyx, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT array [D, H, W], got {arr.shape}")
    d, h, w = arr.shape
    pd = max(0, int(crop_size) - d)
    ph = max(0, int(crop_size) - h)
    pw = max(0, int(crop_size) - w)
    work = np.pad(arr, ((0, pd), (0, ph), (0, pw)), mode="edge") if (pd or ph or pw) else arr
    wd, wh, ww = work.shape

    def _axis_starts(length: int, off: int) -> list[int]:
        if length <= crop_size:
            return [0]
        base = _grid_starts(length, int(crop_size), int(stride))
        if off == 0:
            return base
        shifted = [0]
        pos = int(off) % int(stride)
        while pos < length - crop_size:
            if pos not in shifted:
                shifted.append(pos)
            pos += int(stride)
        if (length - crop_size) not in shifted:
            shifted.append(length - crop_size)
        return sorted(shifted)

    zs = _axis_starts(wd, int(grid_origin_offset[0]))
    ys = _axis_starts(wh, int(grid_origin_offset[1]))
    xs = _axis_starts(ww, int(grid_origin_offset[2]))

    num = np.zeros((wd, wh, ww), dtype=np.float32)
    den = np.zeros((wd, wh, ww), dtype=np.float32)

    model.eval()
    amp_ctx = (
        torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", dtype=torch.bfloat16)
        if use_bf16
        else torch.no_grad()
    )

    with torch.no_grad():
        for z0 in zs:
            rz0 = 0 if z0 == 0 else margin
            rz1 = crop_size if (z0 + crop_size) >= wd else (crop_size - margin)
            wz = make_core_cosine_window_1d(rz1 - rz0, taper_vx)
            for y0 in ys:
                ry0 = 0 if y0 == 0 else margin
                ry1 = crop_size if (y0 + crop_size) >= wh else (crop_size - margin)
                wy = make_core_cosine_window_1d(ry1 - ry0, taper_vx)
                for x0 in xs:
                    rx0 = 0 if x0 == 0 else margin
                    rx1 = crop_size if (x0 + crop_size) >= ww else (crop_size - margin)
                    wx = make_core_cosine_window_1d(rx1 - rx0, taper_vx)

                    crop = work[z0 : z0 + crop_size, y0 : y0 + crop_size, x0 : x0 + crop_size]
                    t = torch.from_numpy(crop[None, None, ...]).to(device=device, dtype=torch.float32)
                    with amp_ctx:
                        out_d = model(t, apply_narrow_writeout=apply_narrow_writeout)
                    pred_full = out_d[output_key].float().cpu().numpy()[0, 0]
                    sub_pred = pred_full[rz0:rz1, ry0:ry1, rx0:rx1]
                    w3 = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
                    num[z0 + rz0 : z0 + rz1, y0 + ry0 : y0 + ry1, x0 + rx0 : x0 + rx1] += w3 * sub_pred
                    den[z0 + rz0 : z0 + rz1, y0 + ry0 : y0 + ry1, x0 + rx0 : x0 + rx1] += w3

    min_den = float(den[:d, :h, :w].min())
    if min_den <= 0.0:
        raise RuntimeError(
            f"predict_z_roi_paired_face detected uncovered tile gap voxels (min_den={min_den}) "
            f"for shape={(d, h, w)} crop={crop_size} core={core_size} stride={stride} offset={grid_origin_offset}"
        )
    return (num[:d, :h, :w] / den[:d, :h, :w]).astype(np.float32)
