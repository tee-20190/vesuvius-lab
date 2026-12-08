"""Stage-1 PairedFaceStudent3D training bridge: gauge-equivariant loss, parent-balanced sampler, EMA/soup & dev scorecard.

Connects `PairedFaceStudent3D` (`ink3d_paired_face.py`) to the verified `det=+1` signed compact shard bank:
1. Physical-parent uniform sampling (`build_parent_balanced_pools`, `sample_parent_balanced_index`) — excludes
   legacy DLS `Frag1` by default (`include_frag1=False`) and prevents 3x `Paris4` shard overweighting.
2. Strict `SO(3)` XY `90*k` rotation augmentation (`augment_stage1_crop_det1` — ZERO Z-flip, ZERO Z<->XY swap,
   ZERO reflection) + mild CT intensity/MTF/anisotropic-Z-blur + optional protected-core blank surround.
3. Gauge-equivariant paired-face loss (`compute_paired_face_loss`): nematic sheet-normal alignment,
   `dot(axis.detach(), n_recto)`-relative `recto_side_logit` & face routing (`logit_recto` vs `logit_verso`),
   CT-anchored `face_offsets` (~1.5 vx sheet half-thickness), model-free flank-contrast `resolvability_logit`,
   open-verso & blank-scroll anti-bleed negatives, optional 3-px centerline `BrierNNPU` mode, and soft
   end-to-end `ink_soft` calibration (100% trainable tensors updated).
4. Step-scaled FP32 EMA + uniform checkpoint soup (`average_state_dicts`) at 1x inference cost.
5. Uncensored clean dev scorecard (`evaluate_stage1_paired_face`): separates `eval_clean` (`PHerc0139-w040/w044`)
   from `eval_w045_diagnostic` (flagged with `w045_20260918_seam_fill`), reporting weighted AP, +48 um / Z-shuf nulls,
   3-px centerline AUC/AP, matched blank FPR recall (`1/2/4/8%`), Elai `-28 um` wrong-face bleed & air-spill ratios,
   locality `<= 1e-6`, and `ms/tile` throughput.

Torch is imported lazily inside functions so importing `vesuvius_lab` stays torch-free.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from vesuvius_lab import ink3d_arm_s_data as arm_s
from vesuvius_lab import ink3d_dataset as ds
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_model as m3d
from vesuvius_lab import ink3d_paired_face as pf
from vesuvius_lab import ink3d_pilot as pilot
from vesuvius_lab import tifxyz

W045_SEGMENT_ID = "PHerc0139-w045"
W045_SUPPORT_WARNING = "PHerc0139-w045_20260918_unmasked_seam_fill_eval_separated"

STAGE1_CHECKPOINT_SCHEMA = "vesuvius_stage1_paired_face_checkpoint/v1"

# Weights of the multi-head terms summed by `compute_paired_face_loss`; every training receipt records them.
PAIRED_FACE_LOSS_WEIGHTS: dict[str, float] = {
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


@dataclass(frozen=True)
class Stage1PairedFaceConfig:
    seed: int = 20261204
    widths: tuple[int, ...] = pf.DEFAULT_PAIRED_FACE_WIDTHS
    separate_ink_decoder: bool = False
    use_grad_checkpoint: bool = True
    crop_size_train: int = 192
    crop_size_infer: int = 256
    core_size_infer: int = 192
    stride_infer: int = 192
    grad_accum_steps: int = 4
    lr: float = 3e-4
    lr_min: float = 3e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    grad_clip_norm: float = 1.0
    max_updates: int = 800
    include_frag1: bool = False
    exclude_parents: tuple[str, ...] = ()
    allow_unsigned_legacy: bool = False
    label_smoothing: float = 0.05
    centerline_brier_nnpu: bool = False
    soft_gate_eval: bool = False
    blank_surround_prob: float = 0.20
    axial_blur_max_sigma: float = 0.65
    use_verso_90_negatives: bool = False
    ema_decay: float | None = None
    augmentation_policy: str = "so3_xy_rot90_det1_only_no_zflip"


def resolve_ema_decay(n_updates: int, explicit_decay: float | None = None) -> float:
    """Compute step-scaled EMA decay (e.g. ~0.9938 for 800 updates, ~0.999 for 5000 updates)."""
    if explicit_decay is not None:
        return float(max(0.0, min(0.9999, explicit_decay)))
    n = max(1, int(n_updates))
    if n < 20:
        return round(max(0.5, 1.0 - 1.0 / float(max(2, n))), 5)
    return round(max(0.95, min(0.999, 1.0 - 5.0 / float(n))), 6)


def _is_frag1_record(rec: dict[str, Any]) -> bool:
    kind = str(rec.get("kind") or "").lower()
    parent = str(rec.get("physical_parent") or rec.get("scroll") or "")
    return kind == "frag1_degraded_ir" or parent == "PHercParis2Fr47"


def record_is_det1_signed(rec: dict[str, Any]) -> bool:
    """True if a bank record says its normals were signed toward the written face, on a scan of handedness +1.

    Both markers are needed. `recto_normal_sign_applied` (+1 or -1) is written only by the signing step
    (`ink3d_orientation_audit.canonicalize_stage1_bank_tarball`). `canonicalized_det1` says the scan's handedness
    is +1, and on its own proves no signing: the compact shard writer sets it for any scan of known handedness,
    signed or not (the unsigned 3 December bank carries it on 36 pieces).
    """
    sign = rec.get("recto_normal_sign_applied")
    sign_ok = isinstance(sign, (int, float)) and not isinstance(sign, bool) and sign in (1, -1)
    return sign_ok and rec.get("canonicalized_det1") is True


def build_parent_balanced_pools(
    records: Sequence[dict[str, Any]],
    *,
    include_frag1: bool = False,
    exclude_parents: Sequence[str] = (),
    allow_unsigned_legacy: bool = False,
    firewall: fw.HoldoutFirewall | None = None,
    eval_parents: frozenset[str] = frozenset(),
    allow_gp_lower: bool = True,
    allow_pherc1447_lower: bool = False,
) -> dict[str, Any]:
    """Filter training shards with full HoldoutFirewall bounds checks and group by physical parent scroll."""
    fwall = firewall or fw.HoldoutFirewall()
    excl_set = {fwall.resolve_physical_parent(p) for p in exclude_parents if str(p).strip()}
    norm_eval_parents = frozenset(fwall.resolve_physical_parent(p) for p in eval_parents if str(p).strip())
    pos_by_parent: dict[str, list[int]] = {}
    neg_by_parent: dict[str, list[int]] = {}
    included_indices: list[int] = []
    skipped_frag1 = 0
    skipped_excluded_parent = 0
    skipped_unsigned = 0

    for idx, rec in enumerate(records):
        if str(rec.get("split", "train")) != "train":
            continue
        if (not include_frag1) and _is_frag1_record(rec):
            skipped_frag1 += 1
            continue
        raw_parent = str(rec.get("physical_parent") or rec.get("scroll") or "UNKNOWN")
        parent = fwall.resolve_physical_parent(raw_parent, hf_row_path=rec.get("hf_row_path"))
        if parent in excl_set:
            skipped_excluded_parent += 1
            continue

        # Full HoldoutFirewall enforcement: sealed scrolls, whole-scroll exclusions, PHerc1447 opt-in,
        # canonical L0 pre-flip z-bounds + halo moat, volume_id identity, and train-vs-eval parent disjointness.
        z_iv = rec.get("z_interval")
        orig = rec.get("crop_origin_zyx")
        if isinstance(z_iv, (list, tuple)) and len(z_iv) == 2:
            z_lo, z_hi = int(z_iv[0]), int(z_iv[1])
        elif isinstance(orig, (list, tuple)) and len(orig) >= 1:
            z_lo = int(orig[0])
            shape_zyx = rec.get("shape_zyx")
            dz = int(rec.get("crop_size") or (shape_zyx[0] if isinstance(shape_zyx, (list, tuple)) and shape_zyx else 256))
            z_hi = z_lo + dz
        elif parent in fwall.gp_volumes:
            raise fw.HoldoutViolationError(
                f"GP training shard {idx} ({parent}) is missing native L0 z_interval / crop_origin_zyx bounds"
            )
        else:
            shape_zyx = rec.get("shape_zyx")
            z_lo = 0
            z_hi = int(rec.get("crop_size") or (shape_zyx[0] if isinstance(shape_zyx, (list, tuple)) and shape_zyx else 64))

        vol_id = rec.get("volume_id")
        if parent in fwall.gp_volumes and not vol_id:
            raise fw.HoldoutViolationError(f"GP training shard {idx} ({parent}) is missing canonical volume_id")
        halo_vx = int(rec.get("halo_voxels") or 0)
        fwall.assert_training_box_allowed(
            raw_parent,
            z_lo,
            z_hi,
            volume_id=(str(vol_id) if vol_id is not None else None),
            hf_row_path=rec.get("hf_row_path"),
            allow_gp_lower=bool(allow_gp_lower),
            allow_pherc1447_lower=bool(allow_pherc1447_lower),
            halo_voxels=halo_vx,
            eval_parents=norm_eval_parents,
        )

        if (not allow_unsigned_legacy) and (not record_is_det1_signed(rec)):
            skipped_unsigned += 1
            continue

        included_indices.append(idx)
        kind = str(rec.get("kind") or "")
        ink_pos = int(rec.get("ink_positive_vox", rec.get("ink_voxels_pos", 0)))
        if kind != "window_scale_blank" and ink_pos > 0:
            pos_by_parent.setdefault(parent, []).append(idx)
        else:
            neg_by_parent.setdefault(parent, []).append(idx)

    if skipped_unsigned > 0 and not allow_unsigned_legacy:
        raise ValueError(
            f"Refusing Stage-1 training on {skipped_unsigned} shards whose normals were not signed det=+1 "
            "(each record needs recto_normal_sign_applied = +1 or -1, written by the signing step, and "
            "canonicalized_det1=True; run scripts/verify_and_sign_stage1_bank.py --apply first, or pass "
            "--allow-unsigned-legacy)"
        )
    if not included_indices:
        raise ValueError("No eligible training shards remained after filtering!")
    if not pos_by_parent:
        pos_by_parent = {"ALL": list(included_indices)}
    if not neg_by_parent:
        neg_by_parent = {"ALL": list(included_indices)}

    return {
        "included_indices": included_indices,
        "pos_by_parent": {k: sorted(v) for k, v in sorted(pos_by_parent.items())},
        "neg_by_parent": {k: sorted(v) for k, v in sorted(neg_by_parent.items())},
        "pos_parents": sorted(pos_by_parent.keys()),
        "neg_parents": sorted(neg_by_parent.keys()),
        "skipped_frag1": skipped_frag1,
        "skipped_excluded_parent": skipped_excluded_parent,
    }


def sample_parent_balanced_index(
    pools: dict[str, Any],
    *,
    prefer_ink: bool,
    rng: np.random.Generator,
) -> tuple[int, str]:
    """Sample a physical parent uniformly first, then a shard uniformly within that parent."""
    if prefer_ink:
        parents = pools["pos_parents"]
        by_parent = pools["pos_by_parent"]
    else:
        parents = pools["neg_parents"]
        by_parent = pools["neg_by_parent"]
    parent = str(parents[int(rng.integers(0, len(parents)))])
    idxs = by_parent[parent]
    return int(idxs[int(rng.integers(0, len(idxs)))]), parent


def augment_stage1_crop_det1(
    sample: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    blank_surround_prob: float = 0.20,
    axial_blur_max_sigma: float = 0.65,
    gain_range: tuple[float, float] = (0.88, 1.12),
    bias_range: tuple[float, float] = (-10.0, 10.0),
    gamma_range: tuple[float, float] = (0.90, 1.12),
    mtf_sigma_range: tuple[float, float] = (0.0, 0.55),
    noise_std_range: tuple[float, float] = (0.0, 4.5),
) -> dict[str, np.ndarray]:
    """Apply strict `det=+1` SO(3) Z-rotation (NO Z-flip, NO Z<->XY swap, NO reflection) + CT domain jitter."""
    c_side = int(sample["ct"].shape[0])
    blank_core: int | None = None
    if blank_surround_prob > 0.0 and c_side >= 64 and float(rng.random()) < float(blank_surround_prob):
        blank_core = max(32, round(c_side * 0.66))

    out = arm_s.augment_crop_det1(sample, rng, blank_surround_core=blank_core)
    ct = out["ct"].astype(np.float32)

    # Mild isotropic MTF or anisotropic axial (Z) blur (models 1.2 m propagation depth blur)
    r_blur = float(rng.random())
    if r_blur < 0.35 and mtf_sigma_range[1] > 0.0:
        sig = float(rng.uniform(*mtf_sigma_range))
        if sig > 0.05:
            ct = ndimage.gaussian_filter(ct, sigma=sig, mode="nearest")
    elif r_blur < 0.65 and axial_blur_max_sigma > 0.0:
        sig_z = float(rng.uniform(0.0, float(axial_blur_max_sigma)))
        if sig_z > 0.05:
            ct = ndimage.gaussian_filter(ct, sigma=(sig_z, 0.0, 0.0), mode="nearest")

    gamma = float(rng.uniform(*gamma_range))
    if abs(gamma - 1.0) > 1e-3:
        ct = 255.0 * np.power(np.clip(ct / 255.0, 0.0, 1.0), gamma)
    gain = float(rng.uniform(*gain_range))
    bias = float(rng.uniform(*bias_range))
    nstd = float(rng.uniform(*noise_std_range))
    if nstd > 0.0:
        ct = ct * gain + bias + rng.normal(0.0, nstd, size=ct.shape).astype(np.float32)
    else:
        ct = ct * gain + bias
    out["ct"] = np.clip(ct, 0.0, 255.0).astype(np.float32)
    return out


def _sample_ct_along_normal_nograd(ct_raw, n_recto_xyz, offset_vx: float):
    """Sample raw CT at `x + offset_vx * n_recto` with zero autograd graph (used for model-free flank contrast)."""
    import torch

    with torch.no_grad():
        _, _, d, h, w = ct_raw.shape
        zz, yy, xx = torch.meshgrid(
            torch.arange(d, device=ct_raw.device, dtype=torch.float32),
            torch.arange(h, device=ct_raw.device, dtype=torch.float32),
            torch.arange(w, device=ct_raw.device, dtype=torch.float32),
            indexing="ij",
        )
        n_zyx = torch.stack((n_recto_xyz[:, 2], n_recto_xyz[:, 1], n_recto_xyz[:, 0]), dim=-1).float()
        coords = torch.stack((zz, yy, xx), dim=-1).unsqueeze(0) + float(offset_vx) * n_zyx
        return m3d.sample_3d_cubic_catmull_rom(ct_raw.float(), coords)


def _extract_centerline_core_mask(y_ink):
    """Extract 6-connected interior positive core & ignore uncertain outer stroke boundary halo for BrierNNPU."""
    import torch
    from torch.nn import functional as F

    pos = (y_ink > 0.5).float()
    if not bool((pos > 0.5).any()):
        return pos > 0.5, torch.zeros_like(pos, dtype=torch.bool)
    p_pad = F.pad(pos, (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)
    core_f = torch.minimum(
        pos,
        torch.minimum(
            torch.minimum(p_pad[:, :, 1:-1, 1:-1, :-2], p_pad[:, :, 1:-1, 1:-1, 2:]),
            torch.minimum(
                torch.minimum(p_pad[:, :, 1:-1, :-2, 1:-1], p_pad[:, :, 1:-1, 2:, 1:-1]),
                torch.minimum(p_pad[:, :, :-2, 1:-1, 1:-1], p_pad[:, :, 2:, 1:-1, 1:-1]),
            ),
        ),
    )
    core = core_f > 0.5
    if not bool(core.any()):
        # Thin 1-2 vx strokes have no strict 3D interior: preserve positive voxels as core with empty halo
        return pos > 0.5, torch.zeros_like(core)
    halo = (pos > 0.5) & (~core)
    return core, halo


def _compute_brier_nnpu_loss(
    pred, y_ink, mask, *, y_lo: float = 0.25, prior_pi: float = 0.12, from_probs: bool = False
):
    """Non-negative centerline Brier PU loss (`y_lo=0.25` floor, stroke boundary halo ignored) for Phase 1C A/B #2."""
    import torch
    from torch.nn import functional as F

    core_pos, edge_halo = _extract_centerline_core_mask(y_ink)
    m = (mask > 0.05) & (~edge_halo)
    if not bool(m.any()):
        return pred.new_tensor(0.0)
    p = pred.float().clamp(1e-5, 1.0 - 1e-5) if from_probs else pred.float().sigmoid()
    pos_m = m & core_pos
    unl_m = m & (y_ink <= 0.5)

    loss_pos = pred.new_tensor(0.0)
    if bool(pos_m.any()):
        brier_p = ((p[pos_m] - 1.0) ** 2).mean()
        if from_probs:
            t_pos = torch.full_like(p[pos_m], 0.95)
            bce_p = F.binary_cross_entropy(p[pos_m], t_pos)
        else:
            t_pos = torch.full_like(pred[pos_m].float(), 0.95)
            bce_p = F.binary_cross_entropy_with_logits(pred[pos_m].float(), t_pos)
        loss_pos = 0.5 * bce_p + 0.5 * brier_p

    loss_neg = pred.new_tensor(0.0)
    if bool(unl_m.any()):
        r_unl = ((p[unl_m] - float(y_lo)) ** 2).mean()
        if bool(pos_m.any()):
            r_pos_as_neg = ((p[pos_m] - float(y_lo)) ** 2).mean()
            r_nn = torch.clamp(r_unl - float(prior_pi) * r_pos_as_neg, min=0.0)
        else:
            r_nn = r_unl
        loss_neg = r_nn
    return loss_pos + loss_neg


def compute_paired_face_loss(
    out: dict[str, Any],
    batch: dict[str, Any],
    *,
    is_blank_shard: bool = False,
    label_smoothing: float = 0.05,
    centerline_brier_nnpu: bool = False,
    use_verso_90_negatives: bool = False,
    ink_mlp: Any | None = None,
    terms_out: dict[str, Any] | None = None,
    support_out: dict[str, int] | None = None,
) -> tuple[Any, dict[str, float]]:
    """Gauge-equivariant FP32 multi-head loss for `PairedFaceStudent3D`.

    All geometry & ink heads receive clean supervision while remaining strictly invariant under
    simultaneous `(axis_xyz, d_plus, d_minus, recto_side_logit) -> (-axis_xyz, d_minus, d_plus, -recto_side_logit)`.
    If `terms_out` is given, the unweighted term tensors (still attached to the graph) are stored in it.
    If `support_out` is given, it receives the number of voxels that supervise each term; 0 means the term
    fell back to a constant (`x.sum() * 0.0`, or for `l_lc` a small L2 pull) and carried no label.
    """
    import torch
    from torch.nn import functional as F

    ct_raw = batch["ct"].float()
    y_recto = batch["recto"].float()
    m_recto = batch["recto_mask"].float()
    y_ink = batch["ink"].float()
    m_ink = batch["ink_mask"].float()
    n_recto_raw = batch["normal_xyz"].float()
    n_len = torch.linalg.norm(n_recto_raw, dim=1, keepdim=True)
    n_recto = n_recto_raw / n_len.clamp_min(1e-6)
    m_nrm = (batch["normal_signed_mask"].float() > 0.5) & (n_len > 0.5)

    # 1. Mid-sheet ridge detection (air_only_recto_void masked)
    mid_logit = out["mid_sheet_logit"].float()
    m_r_bool = m_recto > 0.5
    if bool(m_r_bool.any()):
        n_pos_r = float((y_recto[m_r_bool] > 0.5).sum().item())
        n_neg_r = float((y_recto[m_r_bool] <= 0.5).sum().item())
        pw_r = min(12.0, max(1.0, n_neg_r / max(n_pos_r, 1.0)))
        l_mid_map = F.binary_cross_entropy_with_logits(
            mid_logit, y_recto, pos_weight=mid_logit.new_tensor(pw_r), reduction="none"
        )
        l_mid = (l_mid_map * m_recto).sum() / m_recto.sum().clamp_min(1.0)
    else:
        l_mid = mid_logit.sum() * 0.0

    # 2. Nematic sheet-normal alignment (sign-free director loss avoids topological flip seams)
    axis_xyz = out["axis_xyz"].float()
    dot_ax = (axis_xyz * n_recto).sum(dim=1, keepdim=True)
    if bool(m_nrm.any()):
        l_axis = (1.0 - dot_ax[m_nrm] ** 2).mean()
    else:
        l_axis = axis_xyz.sum() * 0.0

    # 3. Gauge-consistent recto-side classification relative to axis_xyz.detach()
    s_dot = dot_ax.detach()
    not_tie = s_dot.abs() > 1e-6
    side_logit = out["recto_side_logit"].float()
    m_side = m_nrm & (s_dot.abs() > 0.20)
    if bool(m_side.any()):
        y_side = (s_dot > 0.0).float()
        l_side = F.binary_cross_entropy_with_logits(side_logit[m_side], y_side[m_side])
    else:
        l_side = side_logit.sum() * 0.0

    # 4. Physical face-offset anchoring (~1.5 vx sheet half-thickness, refined from local CT half-max drop)
    face_offsets = out["face_offsets"].float()  # [B, 2, D, H, W] -> (d_plus, d_minus)
    m_sheet = (y_recto > 0.5) & m_nrm
    m_sheet_routed = m_sheet & not_tie
    ct_p15 = _sample_ct_along_normal_nograd(ct_raw, n_recto, 1.5)
    ct_p25 = _sample_ct_along_normal_nograd(ct_raw, n_recto, 2.5)
    ct_m15 = _sample_ct_along_normal_nograd(ct_raw, n_recto, -1.5)
    ct_m25 = _sample_ct_along_normal_nograd(ct_raw, n_recto, -2.5)
    if bool(m_sheet_routed.any()):
        # Target 1.35..1.85 vx based on where CT intensity drops fastest toward air
        d_recto_tgt = torch.where((ct_raw - ct_p15) > (ct_p15 - ct_p25), 1.35, 1.75).to(face_offsets.dtype)
        d_verso_tgt = torch.where((ct_raw - ct_m15) > (ct_m15 - ct_m25), 1.35, 1.75).to(face_offsets.dtype)
        d_plus_tgt = torch.where(s_dot > 0.0, d_recto_tgt, d_verso_tgt)
        d_minus_tgt = torch.where(s_dot > 0.0, d_verso_tgt, d_recto_tgt)
        d_tgt = torch.cat((d_plus_tgt, d_minus_tgt), dim=1)
        l_off = F.smooth_l1_loss(
            face_offsets[m_sheet_routed.expand_as(face_offsets)], d_tgt[m_sheet_routed.expand_as(face_offsets)]
        )
    else:
        l_off = face_offsets.sum() * 0.0

    # 5. Model-free local flank contrast supervision for resolvability_logit & auxiliary layer_count_logit
    res_logit = out["resolvability_logit"].float()
    lc_logit = out["layer_count_logit"].float()
    delta_recto = ct_raw - ct_p25
    open_recto = m_sheet & (delta_recto >= 10.0)
    fused_recto = m_sheet & (ct_raw >= 70.0) & (ct_p25 >= ct_raw - 2.0)
    m_res = open_recto | fused_recto
    if bool(m_res.any()):
        y_res = open_recto.float()
        l_res = F.binary_cross_entropy_with_logits(res_logit[m_res], y_res[m_res])
        l_lc = F.binary_cross_entropy_with_logits(lc_logit[m_res], y_res[m_res])
    else:
        l_res = res_logit.sum() * 0.0
        l_lc = (lc_logit ** 2).mean() * 0.01

    # 6. Paired-face ink detection (recto supervised by y_ink; open verso & blank scroll supervised to 0.0)
    logit_plus = out["logit_plus"].float()
    logit_minus = out["logit_minus"].float()
    logit_recto = torch.where(s_dot > 0.0, logit_plus, logit_minus)
    logit_verso = torch.where(s_dot > 0.0, logit_minus, logit_plus)

    m_ink_eff = (m_ink > 0.05) & (torch.ones_like(m_nrm) if is_blank_shard else (m_nrm & not_tie))
    if bool(m_ink_eff.any()):
        if is_blank_shard:
            # Gauge-symmetric dual-face zero-ink supervision on window-scale blank scrolls (invariant even at s_dot==0)
            eps = float(max(0.0, min(0.25, label_smoothing)))
            y_sm_zero = torch.full_like(logit_plus, 0.5 * eps)
            w_eff = m_ink * m_ink_eff.float()
            l_p_map = F.binary_cross_entropy_with_logits(logit_plus, y_sm_zero, reduction="none")
            l_m_map = F.binary_cross_entropy_with_logits(logit_minus, y_sm_zero, reduction="none")
            l_ink = (0.5 * (l_p_map + l_m_map) * w_eff).sum() / w_eff.sum().clamp_min(1.0)
        elif centerline_brier_nnpu:
            l_ink = _compute_brier_nnpu_loss(logit_recto, y_ink, m_ink * m_ink_eff.float(), from_probs=False)
        else:
            eps = float(max(0.0, min(0.25, label_smoothing)))
            y_sm = y_ink * (1.0 - eps) + 0.5 * eps
            n_pos_i = float((y_ink[m_ink_eff] > 0.5).sum().item())
            n_neg_i = float((y_ink[m_ink_eff] <= 0.5).sum().item())
            pw_i = min(8.0, max(1.0, n_neg_i / max(n_pos_i, 1.0))) if n_pos_i > 0 else 1.0
            w_eff = m_ink * m_ink_eff.float()
            l_ink_map = F.binary_cross_entropy_with_logits(
                logit_recto, y_sm, pos_weight=logit_recto.new_tensor(pw_i), reduction="none"
            )
            l_ink = (l_ink_map * w_eff).sum() / w_eff.sum().clamp_min(1.0)
    else:
        l_ink = logit_recto.sum() * 0.0

    # Verso anti-bleed negative on open verso flanks (tie-excluded for exact gauge invariance) + blank dual-face zero
    open_verso = m_sheet_routed & ((ct_raw - ct_m25) >= 10.0)
    if is_blank_shard and bool(m_sheet.any()):
        z_zeros = torch.zeros_like(logit_plus[m_sheet])
        l_verso = 0.5 * (
            F.binary_cross_entropy_with_logits(logit_plus[m_sheet], z_zeros)
            + F.binary_cross_entropy_with_logits(logit_minus[m_sheet], z_zeros)
        )
    elif bool(open_verso.any()):
        l_verso = F.binary_cross_entropy_with_logits(logit_verso[open_verso], torch.zeros_like(logit_verso[open_verso]))
    else:
        l_verso = logit_verso.sum() * 0.0

    # Optional 90-deg XY-rotated verso negative regularization (brak PoC; Phase 1C A/B #3, det=+1 gated)
    if use_verso_90_negatives and bool(open_verso.any()):
        if ink_mlp is not None:
            ct_rot = torch.rot90(pf.normalize_crop_otsu_p1_p99(ct_raw), k=1, dims=(3, 4))
            ax_rot = torch.rot90(axis_xyz.detach(), k=1, dims=(3, 4)).clone()
            ax_x, ax_y = ax_rot[:, 0].clone(), ax_rot[:, 1].clone()
            ax_rot[:, 0], ax_rot[:, 1] = ax_y, -ax_x
            off_rot = torch.rot90(face_offsets.detach(), k=1, dims=(3, 4))
            app_rot = torch.rot90(out["appearance"], k=1, dims=(3, 4))
            lp_r, lm_r = pf.score_paired_faces_from_raw_ct(ct_rot, ax_rot, off_rot, app_rot, ink_mlp)
            s_dot_r = torch.rot90(s_dot, k=1, dims=(3, 4))
            lv_r = torch.where(s_dot_r > 0.0, lm_r, lp_r)
            ov_r = torch.rot90(open_verso, k=1, dims=(3, 4))
            l_verso_rot90 = F.binary_cross_entropy_with_logits(lv_r[ov_r], torch.zeros_like(lv_r[ov_r]))
        else:
            lv_r = torch.rot90(logit_verso, k=1, dims=(3, 4))
            ov_r = torch.rot90(open_verso, k=1, dims=(3, 4))
            l_verso_rot90 = F.binary_cross_entropy_with_logits(lv_r[ov_r], torch.zeros_like(lv_r[ov_r]))
    else:
        l_verso_rot90 = logit_verso.sum() * 0.0

    # End-to-end soft expectation calibration (uses matching centerline BrierNNPU when enabled so unlabeled voxels
    # never receive contradictory y=0 negative gradients!)
    ink_soft = out["ink_soft"].float().clamp(1e-5, 1.0 - 1e-5)
    if bool(m_ink_eff.any()):
        w_eff = m_ink * m_ink_eff.float()
        if centerline_brier_nnpu and (not is_blank_shard):
            l_soft = _compute_brier_nnpu_loss(ink_soft, y_ink, w_eff, from_probs=True)
        else:
            l_soft_map = F.binary_cross_entropy(ink_soft, y_ink, reduction="none")
            l_soft = (l_soft_map * w_eff).sum() / w_eff.sum().clamp_min(1.0)
    else:
        l_soft = ink_soft.sum() * 0.0

    w = PAIRED_FACE_LOSS_WEIGHTS
    total = (
        w["l_ink"] * l_ink
        + w["l_verso"] * l_verso
        + w["l_verso_rot90"] * l_verso_rot90
        + w["l_soft"] * l_soft
        + w["l_mid"] * l_mid
        + w["l_axis"] * l_axis
        + w["l_side"] * l_side
        + w["l_off"] * l_off
        + w["l_res"] * l_res
        + w["l_lc"] * l_lc
    )
    if terms_out is not None:
        terms_out.update(
            {
                "l_ink": l_ink,
                "l_verso": l_verso,
                "l_verso_rot90": l_verso_rot90,
                "l_soft": l_soft,
                "l_mid": l_mid,
                "l_axis": l_axis,
                "l_side": l_side,
                "l_off": l_off,
                "l_res": l_res,
                "l_lc": l_lc,
            }
        )
    if support_out is not None:
        n_ink_eff = int(m_ink_eff.sum().item())
        n_res = int(m_res.sum().item())
        support_out.update(
            {
                "l_ink": n_ink_eff,
                "l_verso": int(m_sheet.sum().item()) if is_blank_shard else int(open_verso.sum().item()),
                "l_verso_rot90": int(open_verso.sum().item()) if use_verso_90_negatives else 0,
                "l_soft": n_ink_eff,
                "l_mid": int(m_r_bool.sum().item()),
                "l_axis": int(m_nrm.sum().item()),
                "l_side": int(m_side.sum().item()),
                "l_off": int(m_sheet_routed.sum().item()),
                "l_res": n_res,
                "l_lc": n_res,
            }
        )
    metrics = {
        "total": float(total.detach().item()),
        "l_ink": float(l_ink.detach().item()),
        "l_verso": float(l_verso.detach().item()),
        "l_verso_rot90": float(l_verso_rot90.detach().item()),
        "l_soft": float(l_soft.detach().item()),
        "l_mid": float(l_mid.detach().item()),
        "l_axis": float(l_axis.detach().item()),
        "l_side": float(l_side.detach().item()),
        "l_off": float(l_off.detach().item()),
        "l_res": float(l_res.detach().item()),
        "l_lc": float(l_lc.detach().item()),
    }
    return total, metrics


def update_ema_state_dict(ema_sd: dict[str, Any], model, decay: float) -> None:
    """In-place FP32 exponential moving average of model weights & buffers."""
    import torch

    d = float(decay)
    with torch.no_grad():
        for k, v in model.state_dict().items():
            src = v.detach().float().cpu()
            if k not in ema_sd:
                ema_sd[k] = src.clone()
            elif src.is_floating_point():
                ema_sd[k].mul_(d).add_(src, alpha=1.0 - d)
            else:
                ema_sd[k] = src.clone()


def average_state_dicts(state_dicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute uniform parameter soup across multiple checkpoint state_dicts (1x inference cost)."""
    if not state_dicts:
        raise ValueError("average_state_dicts requires at least 1 state_dict")
    n = float(len(state_dicts))
    out: dict[str, Any] = {}
    for k in state_dicts[0]:
        t0 = state_dicts[0][k].detach().cpu()
        if t0.is_floating_point():
            acc = t0.float().clone()
            for sd in state_dicts[1:]:
                acc.add_(sd[k].detach().cpu().float())
            out[k] = (acc / n).to(dtype=t0.dtype)
        else:
            out[k] = t0.clone()
    return out


def record_nonzero_grad_tensors(
    named_params: Sequence[tuple[str, Any]],
    seen: set[str],
    nonfinite: set[str] | None = None,
) -> None:
    """Add to `seen` every parameter whose accumulated `.grad` is finite and holds at least one non-zero value.

    Call it after all micro-steps of an update and after clipping, just before the optimizer step, so that it
    sees the gradients the optimizer applies. Checking that a weight changed is not enough: AdamW's decoupled
    weight decay moves every parameter that has a gradient tensor, even an all-zero one, so a head trained only
    by a `x.sum() * 0.0` fallback term would still look "updated". A gradient holding NaN or Inf is never
    credited; its name goes to `nonfinite` instead (callers should not credit a tensor that is in `nonfinite`,
    even if it was finite at other updates). Micro-step gradients that cancel exactly count as zero, since this
    sees only their sum.
    """
    import torch

    grads = [(name, p.grad.detach()) for name, p in named_params if p.grad is not None]
    if not grads:
        return
    finite = torch.stack([g.isfinite().all() for _, g in grads]).cpu().tolist()
    nonzero = torch.stack([(g != 0).any() for _, g in grads]).cpu().tolist()
    for (name, _), is_finite, is_nonzero in zip(grads, finite, nonzero, strict=True):
        if not is_finite:
            if nonfinite is not None:
                nonfinite.add(name)
        elif is_nonzero:
            seen.add(name)


def paired_face_model_kwargs(model) -> dict[str, Any]:
    """Constructor arguments that rebuild `model` with `pf.build_paired_face_student_3d` (stored in checkpoints)."""
    return {
        "widths": [int(c) for c in model.widths],
        "separate_ink_decoder": bool(model.separate_ink_decoder),
        "appearance_channels": int(model.appearance_channels),
        "withhold_ink_head": bool(model.withhold_ink_head),
    }


def _checkpoint_model_kwargs(ckpt: dict[str, Any], path: Path) -> dict[str, Any]:
    raw = ckpt.get("model_kwargs")
    if isinstance(raw, dict):
        src = raw
    else:
        cfg_d = ckpt.get("config")
        if not isinstance(cfg_d, dict) or "widths" not in cfg_d:
            raise ValueError(f"{path} has neither model_kwargs nor a config with widths: cannot rebuild the model")
        # Checkpoints written before model_kwargs existed: train_stage1_paired_face always used these defaults.
        src = {
            "widths": cfg_d["widths"],
            "separate_ink_decoder": cfg_d.get("separate_ink_decoder", False),
            "appearance_channels": 8,
            "withhold_ink_head": False,
        }
    return {
        "widths": tuple(int(c) for c in src["widths"]),
        "separate_ink_decoder": bool(src.get("separate_ink_decoder", False)),
        "appearance_channels": int(src.get("appearance_channels", 8)),
        "withhold_ink_head": bool(src.get("withhold_ink_head", False)),
    }


def _read_stage1_checkpoint(path: Path, expected_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    """Read a Stage-1 checkpoint file once into memory, verify its SHA-256, and deserialize safely."""
    import torch

    p = Path(path)
    buf = p.read_bytes()
    digest = hashlib.sha256(buf).hexdigest()
    if expected_sha256 is not None and digest.lower() != str(expected_sha256).strip().lower():
        raise ValueError(f"Checkpoint {p} has SHA-256 {digest}, expected {expected_sha256}")
    ckpt = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("state_dict"), dict):
        raise TypeError(f"{p} is not a Stage-1 paired-face checkpoint (no state_dict)")
    return ckpt, digest


def load_stage1_paired_face_checkpoint(
    path: Path,
    *,
    device: str = "cpu",
    expected_sha256: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Rebuild `PairedFaceStudent3D` from a Stage-1 checkpoint and load its weights strictly, in eval mode.

    Reads the `paired_face_{raw_final,ema,soup}.pth` and `ckpt_stepNNNN.pth` files that
    `train_stage1_paired_face` writes. A wrong architecture, a missing or extra tensor, or a tensor of the
    wrong dtype (which `load_state_dict` would otherwise cast without a word) raises.
    """
    import torch

    p = Path(path)
    ckpt, digest = _read_stage1_checkpoint(p, expected_sha256)
    kwargs = _checkpoint_model_kwargs(ckpt, p)
    model = pf.build_paired_face_student_3d(use_grad_checkpoint=False, **kwargs)
    own = model.state_dict()
    wrong_dtype = sorted(
        k
        for k, v in ckpt["state_dict"].items()
        if k in own and (not torch.is_tensor(v) or v.dtype != own[k].dtype)
    )
    if wrong_dtype:
        raise TypeError(f"{p}: {len(wrong_dtype)} checkpoint tensors have the wrong dtype: {wrong_dtype[:5]}")
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    meta = {
        "path": str(p),
        "sha256": digest,
        "schema": ckpt.get("schema"),
        "variant": ckpt.get("variant"),
        "step": ckpt.get("step"),
        "model_kwargs": {**kwargs, "widths": list(kwargs["widths"])},
        "config": ckpt.get("config"),
    }
    return model, meta


_GEOMETRY_OUTPUT_KEYS = (
    "mid_sheet_logit",
    "axis_xyz",
    "face_offsets",
    "recto_side_logit",
    "resolvability_logit",
    "layer_count_logit",
    "appearance",
)
_INK_OUTPUT_KEYS = ("ink", "ink_soft", "logit_plus", "logit_minus")


def _same_bits(a: Any, b: Any) -> bool:
    """True if two tensors of the same dtype and shape hold the same bytes (+0.0 and -0.0 differ; equal NaNs match)."""
    import torch

    a_bytes = a.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    b_bytes = b.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(a_bytes, b_bytes))


def _state_dict_mismatches(expected: dict[str, Any], got: dict[str, Any]) -> dict[str, str]:
    """Tensors that are missing, extra, or not bit-identical (dtype, shape, bytes) between two state_dicts."""
    import torch

    bad: dict[str, str] = {k: "missing" for k in sorted(set(expected) - set(got))}
    bad.update({k: "extra" for k in sorted(set(got) - set(expected))})
    for key in sorted(set(expected) & set(got)):
        a, b = expected[key], got[key]
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            bad[key] = "not a tensor"
        elif a.dtype != b.dtype:
            bad[key] = f"dtype {b.dtype}, expected {a.dtype}"
        elif a.shape != b.shape:
            bad[key] = f"shape {tuple(b.shape)}, expected {tuple(a.shape)}"
        elif not _same_bits(a, b):
            bad[key] = "values differ"
    return bad


def _first_items(d: dict[str, str], n: int = 5) -> dict[str, str]:
    return dict(list(d.items())[:n])


def json_safe_floats(obj: Any) -> Any:
    """`obj` with every non-finite float written as its name ("nan", "inf" or "-inf"), so a receipt that records
    a failure (a NaN gradient norm, say) is still standard JSON: `json.dumps(..., allow_nan=False)` accepts it."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else repr(obj)
    if isinstance(obj, dict):
        return {k: json_safe_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe_floats(v) for v in obj]
    return obj


def _cpu_copy_of_model(model):
    """A copy of `model` whose parameters and buffers are new CPU tensors, made without allocating on the device
    `model` lives on (a GPU after training) and without copying its gradients."""
    import torch

    memo: dict[int, Any] = {}
    for p in model.parameters():
        memo[id(p)] = torch.nn.Parameter(p.detach().to("cpu", copy=True), requires_grad=p.requires_grad)
    for b in model.buffers():
        memo[id(b)] = b.detach().to("cpu", copy=True)
    return copy.deepcopy(model, memo)


RELOAD_CHECK_SCOPE = (
    "cpu_fp32_single_probe: the file on disk against the weights in memory, one FP32 forward pass on CPU; "
    "not a parity check of the tiled GPU or BF16 evaluation path"
)


def verify_checkpoint_round_trip(
    model,
    state_dict: dict[str, Any],
    checkpoint_path: Path,
    probe_ct: np.ndarray,
    *,
    device: str = "cpu",
    expected_sha256: str | None = None,
    expected_variant: str | None = None,
    soft_gate: bool = False,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Check that `checkpoint_path`, reloaded from disk, holds and predicts exactly what `state_dict` does.

    Two tests, both required: (1) every tensor in the file, as saved and before any loading (which could cast
    a dtype), and every tensor of the model rebuilt from it, is bit-identical to `state_dict` (same dtype, shape
    and bytes), with none missing or extra; (2) a copy of `model` holding `state_dict` and the model rebuilt by
    `load_stage1_paired_face_checkpoint` give the same outputs on `probe_ct` (raw CT, Z/Y/X, every side >= 32
    and divisible by 16): the same output names, shapes and dtypes, every required output present, every
    value finite, every head within `atol` (0 by default: exactly equal values). If `expected_variant` is given, the
    file's stored `variant` label must match it. The reference is a CPU copy of the caller's live `model` (not
    a model rebuilt from the same stored arguments), so a constructor setting the checkpoint fails to record
    shows up; the caller's `model` is not modified, and nothing is allocated on its device. Run it on CPU (the
    default), where the two forward passes are deterministic and agree exactly; on a GPU, kernel selection
    can differ between the two models. `max_abs_diff` is None when no output could be compared.
    """
    import torch

    t_start = time.monotonic()
    probe_shape = [int(v) for v in probe_ct.shape]
    raw_ckpt, raw_digest = _read_stage1_checkpoint(Path(checkpoint_path), expected_sha256)
    saved_mismatch = _state_dict_mismatches(state_dict, raw_ckpt["state_dict"])
    problems: list[str] = []
    if expected_variant is not None and raw_ckpt.get("variant") != expected_variant:
        problems.append(f"the file is labelled variant {raw_ckpt.get('variant')!r}, expected {expected_variant!r}")
    if saved_mismatch:
        problems.append(
            f"{len(saved_mismatch)} checkpoint tensors, as saved, differ from the in-memory weights: "
            f"{_first_items(saved_mismatch)}"
        )
    base = {
        "scope": RELOAD_CHECK_SCOPE,
        "atol": float(atol),
        "state_dict_tensors_compared": len(state_dict),
        "device": str(device),
        "checkpoint_path": str(Path(checkpoint_path)),
        "checkpoint_sha256": raw_digest,
        "expected_variant": expected_variant,
        "probe_shape_zyx": probe_shape,
    }
    if any(reason != "values differ" for reason in saved_mismatch.values()):
        # A missing, extra, retyped or reshaped tensor: the loader refuses it (or would cast it), so stop here.
        return {
            "passed": False,
            "problems": problems,
            "max_abs_diff": None,
            "per_output_max_abs_diff": {},
            "state_dict_identical": False,
            "variant": raw_ckpt.get("variant"),
            "seconds": round(time.monotonic() - t_start, 3),
            **base,
        }

    ref_model = _cpu_copy_of_model(model)
    ref_model.load_state_dict(state_dict, strict=True)
    ref_model.to(device)
    ref_model.eval()
    loaded, meta = load_stage1_paired_face_checkpoint(checkpoint_path, device=device, expected_sha256=expected_sha256)
    if meta["sha256"] != raw_digest:
        problems.append(f"the checkpoint file changed between reads: {raw_digest} then {meta['sha256']}")
    loaded_mismatch = _state_dict_mismatches(state_dict, loaded.state_dict())

    x = torch.from_numpy(np.ascontiguousarray(probe_ct, dtype=np.float32)[None, None]).to(device)
    with torch.no_grad():
        ref = ref_model(x, apply_narrow_writeout=True, soft_gate=soft_gate)
        got = loaded(x, apply_narrow_writeout=True, soft_gate=soft_gate)
    ref_keys = {k for k, v in ref.items() if torch.is_tensor(v)}
    got_keys = {k for k, v in got.items() if torch.is_tensor(v)}
    required = set(_GEOMETRY_OUTPUT_KEYS) | (set() if meta["model_kwargs"]["withhold_ink_head"] else set(_INK_OUTPUT_KEYS))
    if ref_keys != got_keys:
        problems.append(f"output names differ: only in memory {sorted(ref_keys - got_keys)}, only reloaded {sorted(got_keys - ref_keys)}")
    missing = sorted(required - (ref_keys & got_keys))
    if missing:
        problems.append(f"required outputs missing: {missing}")
    diffs: dict[str, float] = {}
    nonfinite: list[str] = []
    for key in sorted(ref_keys & got_keys):
        a, b = ref[key], got[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            problems.append(f"{key}: in memory {tuple(a.shape)} {a.dtype}, reloaded {tuple(b.shape)} {b.dtype}")
            continue
        if not (bool(a.isfinite().all()) and bool(b.isfinite().all())):
            nonfinite.append(key)
            continue
        diffs[key] = float((a.float() - b.float()).abs().max().item())
    if nonfinite:
        problems.append(f"non-finite outputs: {nonfinite}")
    if loaded_mismatch:
        problems.append(
            f"{len(loaded_mismatch)} tensors of the reloaded model differ from the in-memory weights: "
            f"{_first_items(loaded_mismatch)}"
        )
    max_diff = max(diffs.values()) if diffs else None
    if max_diff is None:
        problems.append("no output could be compared")
    elif max_diff > float(atol):
        problems.append(f"max abs output difference {max_diff} exceeds atol {atol}")
    return {
        "passed": not problems,
        "problems": problems,
        "max_abs_diff": max_diff,
        "per_output_max_abs_diff": diffs,
        "state_dict_identical": not saved_mismatch and not loaded_mismatch,
        "variant": meta["variant"],
        "seconds": round(time.monotonic() - t_start, 3),
        **base,
    }


# ---------------------------------------------------------------------------
# Uncensored Stage-1 Clean Dev Scorecard (Centerline AUC, Equal-FPR, Elai Anti-Bleed)
# ---------------------------------------------------------------------------
def compute_centerline_mask_2d(ink_2d: np.ndarray, *, max_half_width_px: float = 1.5) -> np.ndarray:
    """Extract a <=3 px stroke centerline mask using distance-transform ridge maxima (pure SciPy)."""
    fg = np.asarray(ink_2d) > 0
    if not np.any(fg):
        return np.zeros(fg.shape, dtype=bool)
    dist = ndimage.distance_transform_edt(fg)
    dil = ndimage.maximum_filter(dist, size=3)
    ridge = fg & (dist >= dil - 1e-6)
    if max_half_width_px > 1.0:
        ridge = fg & ndimage.binary_dilation(ridge, iterations=1)
    return ridge


def compute_roc_auc_fast(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Exact tie-aware ROC-AUC via midranks (zero sklearn dependency)."""
    y = np.asarray(labels, dtype=np.uint8).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Assign exact average ranks for ties
    n = s_sorted.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    auc = (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_recall_at_fpr(
    scores: np.ndarray,
    labels: np.ndarray,
    fpr_targets: tuple[float, ...] = (0.01, 0.02, 0.04, 0.08),
) -> dict[str, float | None]:
    """Compute ink recall at matched blank false-positive rates (`1%, 2%, 4%, 8%`)."""
    y = np.asarray(labels, dtype=np.uint8).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos_s = s[y == 1]
    neg_s = s[y == 0]
    out: dict[str, float | None] = {}
    if pos_s.size == 0 or neg_s.size == 0:
        for f in fpr_targets:
            out[f"recall_at_fpr_{round(f * 100)}pct"] = None
        return out
    for f in fpr_targets:
        thr = float(np.quantile(neg_s, 1.0 - float(f)))
        # Strict > handles zero-inflated narrow writeout ties conservatively!
        rec = float((pos_s > thr).mean())
        out[f"recall_at_fpr_{round(f * 100)}pct"] = round(rec, 5)
    return out


def evaluate_stage1_paired_face(
    model,
    eval_samples: Sequence[dict[str, np.ndarray]],
    eval_recs: Sequence[dict[str, Any]],
    *,
    crop_size: int = 256,
    core_size: int = 192,
    stride: int = 160,
    soft_gate: bool = True,
    device: str = "cpu",
    use_bf16: bool = False,
    cache_root: Path | None = None,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Evaluate `PairedFaceStudent3D` with `predict_z_roi_paired_face` separating `w045` from clean dev metrics."""
    rng = np.random.default_rng(seed)
    mesh_cache: dict[str, tuple[tifxyz.Tifxyz, np.ndarray, np.ndarray, np.ndarray]] = {}
    per_seg: dict[str, dict[str, Any]] = {}
    tile_times_ms: list[float] = []

    for sample, rec in zip(eval_samples, eval_recs, strict=True):
        seg_id = str(rec.get("segment_id") or rec.get("scroll") or "unknown")
        pitch_um = float(rec.get("pitch_um", 9.362))
        base_shift_um = float(rec.get("normal_snap_um", 0.0))
        recto_sign = int(rec.get("recto_normal_sign_applied", 1))
        ct = sample["ct"]
        c_eff = min(int(crop_size), int(min(ct.shape)))
        core_eff = min(int(core_size), c_eff)
        stride_eff = min(int(stride), core_eff)

        t0 = time.perf_counter()
        pred = pf.predict_z_roi_paired_face(
            model,
            ct,
            crop_size=c_eff,
            core_size=core_eff,
            stride=stride_eff,
            pitch_um=pitch_um,
            apply_narrow_writeout=True,
            soft_gate=soft_gate,
            strict_single_crop=True,
            device=device,
            use_bf16=use_bf16,
        )
        tile_times_ms.append((time.perf_counter() - t0) * 1000.0)

        z_perm = rng.permutation(ct.shape[0])
        pred_shuf = pf.predict_z_roi_paired_face(
            model,
            ct[z_perm],
            crop_size=c_eff,
            core_size=core_eff,
            stride=stride_eff,
            pitch_um=pitch_um,
            apply_narrow_writeout=True,
            soft_gate=soft_gate,
            strict_single_crop=True,
            device=device,
            use_bf16=use_bf16,
        )

        has_mesh = (
            cache_root is not None
            and "mesh_dir" in rec
            and "ink_2d_path" in rec
            and "sup_2d_path" in rec
            and "crop_origin_zyx" in rec
            and (cache_root / str(rec["mesh_dir"]) / "meta.json").is_file()
        )
        bucket = per_seg.setdefault(
            seg_id,
            {
                "s": [],
                "y": [],
                "cl_s": [],
                "cl_y": [],
                "disp_s": [],
                "disp_y": [],
                "shuf_s": [],
                "shuf_y": [],
                "m28_s": [],
                "air": [],
                "pitch": pitch_um,
            },
        )
        air_mask = ct < 45.0
        if bool(air_mask.any()):
            bucket["air"].append(float(pred[air_mask].mean()))
        if has_mesh:
            assert cache_root is not None
            m_key = str(rec["mesh_dir"])
            if m_key not in mesh_cache:
                mesh = tifxyz.read_tifxyz(cache_root / rec["mesh_dir"])
                ink_2d = np.load(cache_root / rec["ink_2d_path"], allow_pickle=False)
                sup_2d = np.load(cache_root / rec["sup_2d_path"], allow_pickle=False)
                cl_2d = compute_centerline_mask_2d(ink_2d)
                mesh_cache[m_key] = (mesh, ink_2d, sup_2d, cl_2d)
            mesh, ink_2d, sup_2d, cl_2d = mesh_cache[m_key]
            origin = tuple(int(v) for v in rec["crop_origin_zyx"])

            s_vec, y_vec, eff_um = ds.evaluate_3d_volume_on_mesh_crop(
                pred, origin, mesh, ink_2d, sup_2d, pitch_um=pitch_um, normal_shift_um=base_shift_um
            )
            if s_vec.size == 0:
                continue
            bucket["pitch"] = eff_um
            # Centerline positive vs supervised blank evaluation
            cl_sup = sup_2d.copy()
            cl_sup[(ink_2d > 0) & (~cl_2d)] = 0
            cl_s, cl_y, _ = ds.evaluate_3d_volume_on_mesh_crop(
                pred, origin, mesh, cl_2d.astype(np.uint8) * 255, cl_sup, pitch_um=pitch_um, normal_shift_um=base_shift_um
            )
            # +48 um displaced along +n_recto and -28 um wrong-face (Elai anti-bleed) along -n_recto!
            disp_s, disp_y, _ = ds.evaluate_3d_volume_on_mesh_crop(
                pred,
                origin,
                mesh,
                ink_2d,
                sup_2d,
                pitch_um=pitch_um,
                normal_shift_um=base_shift_um + float(recto_sign) * 48.0,
            )
            m28_s, _, _ = ds.evaluate_3d_volume_on_mesh_crop(
                pred,
                origin,
                mesh,
                ink_2d,
                sup_2d,
                pitch_um=pitch_um,
                slab_offsets_um=(-4.0, 0.0, 4.0),
                normal_shift_um=base_shift_um - float(recto_sign) * 28.0,
            )
            shuf_s, _, _ = ds.evaluate_3d_volume_on_mesh_crop(
                pred_shuf, origin, mesh, ink_2d, sup_2d, pitch_um=pitch_um, normal_shift_um=base_shift_um
            )
            bucket["s"].append(s_vec)
            bucket["y"].append(y_vec)
            if cl_s.size > 0:
                bucket["cl_s"].append(cl_s)
                bucket["cl_y"].append(cl_y)
            if disp_s.size > 0:
                bucket["disp_s"].append(disp_s)
                bucket["disp_y"].append(disp_y)
            if m28_s.size > 0:
                bucket["m28_s"].append(m28_s)
            bucket["shuf_s"].append(shuf_s)
            bucket["shuf_y"].append(y_vec)
        else:
            # Offline synthetic / mesh-free fallback using 3D signed normal shift
            mask = (sample["ink_mask"] > 0.05) & ((sample["ink"] == 0.0) | (sample["ink"] > 0.35))
            if not bool(mask.any()):
                continue
            s_vec = pred[mask].astype(np.float64)
            y_vec = (sample["ink"][mask] > 0.35).astype(np.uint8)
            shuf_s = pred_shuf[mask].astype(np.float64)
            mz, my, mx = np.nonzero(mask)
            nrm = sample["normal_xyz"]
            d_v, h_v, w_v = pred.shape
            sh_p48 = 48.0 / pitch_um
            sh_m28 = -28.0 / pitch_um
            c_p48 = np.stack(
                [
                    np.clip(mz + sh_p48 * nrm[2, mz, my, mx], 0, d_v - 1),
                    np.clip(my + sh_p48 * nrm[1, mz, my, mx], 0, h_v - 1),
                    np.clip(mx + sh_p48 * nrm[0, mz, my, mx], 0, w_v - 1),
                ],
                axis=0,
            )
            c_m28 = np.stack(
                [
                    np.clip(mz + sh_m28 * nrm[2, mz, my, mx], 0, d_v - 1),
                    np.clip(my + sh_m28 * nrm[1, mz, my, mx], 0, h_v - 1),
                    np.clip(mx + sh_m28 * nrm[0, mz, my, mx], 0, w_v - 1),
                ],
                axis=0,
            )
            disp_s = ndimage.map_coordinates(pred.astype(np.float32), c_p48, order=1, mode="nearest").astype(np.float64)
            m28_s = ndimage.map_coordinates(pred.astype(np.float32), c_m28, order=1, mode="nearest").astype(np.float64)
            bucket["s"].append(s_vec)
            bucket["y"].append(y_vec)
            bucket["cl_s"].append(s_vec)
            bucket["cl_y"].append(y_vec)
            bucket["disp_s"].append(disp_s)
            bucket["disp_y"].append(y_vec)
            bucket["m28_s"].append(m28_s)
            bucket["shuf_s"].append(shuf_s)
            bucket["shuf_y"].append(y_vec)

    def _summarize_buckets(seg_ids: Sequence[str], warning: str | None = None) -> dict[str, Any]:
        s_all, y_all, cl_s_all, cl_y_all, d_s_all, d_y_all, sh_s_all, sh_y_all, m28_all, air_all = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        pitches = []
        for sid in seg_ids:
            b = per_seg.get(sid)
            if not b or not b["s"]:
                continue
            s_all.extend(b["s"])
            y_all.extend(b["y"])
            cl_s_all.extend(b["cl_s"])
            cl_y_all.extend(b["cl_y"])
            d_s_all.extend(b["disp_s"])
            d_y_all.extend(b["disp_y"])
            sh_s_all.extend(b["shuf_s"])
            sh_y_all.extend(b["shuf_y"])
            m28_all.extend(b["m28_s"])
            air_all.extend(b["air"])
            pitches.append(float(b["pitch"]))
        if not s_all:
            return {"n_voxels": 0, "segments": list(seg_ids)}
        sv = np.concatenate(s_all)
        yv = np.concatenate(y_all)
        um = float(np.mean(pitches)) if pitches else 9.362
        prim = fw.score_3d_ink_predictions(sv, yv, pixel_um=um)
        cl_auc = None
        cl_ap = None
        if cl_s_all:
            cs, cy = np.concatenate(cl_s_all), np.concatenate(cl_y_all)
            cl_auc = compute_roc_auc_fast(cs, cy)
            if int((cy == 1).sum()) > 0 and int((cy == 0).sum()) > 0:
                cl_ap = round(float(fw.weighted_average_precision_tied(cs, cy)), 5)
        disp_ap = None
        disp_mean = None
        if d_s_all:
            ds_v, dy_v = np.concatenate(d_s_all), np.concatenate(d_y_all)
            disp_mean = float(ds_v.mean())
            if int((dy_v == 1).sum()) > 0 and int((dy_v == 0).sum()) > 0:
                disp_ap = round(float(fw.weighted_average_precision_tied(ds_v, dy_v)), 5)
        shuf_ap = None
        if sh_s_all:
            shs, shy = np.concatenate(sh_s_all), np.concatenate(sh_y_all)
            if int((shy == 1).sum()) > 0 and int((shy == 0).sum()) > 0:
                shuf_ap = round(float(fw.weighted_average_precision_tied(shs, shy)), 5)
        r_mean = float(sv.mean())
        wf_mean = float(np.concatenate(m28_all).mean()) if m28_all else None
        air_mean = float(np.mean(air_all)) if air_all else None
        res: dict[str, Any] = {
            "segments": sorted(seg_ids),
            "primary": prim,
            "roc_auc": round(auc, 5) if (auc := compute_roc_auc_fast(sv, yv)) is not None else None,
            "centerline_roc_auc": round(cl_auc, 5) if cl_auc is not None else None,
            "centerline_ap": cl_ap,
            "equal_fpr_recall": compute_recall_at_fpr(sv, yv),
            "displaced_p48um_ap": disp_ap,
            "z_shuffled_ap": shuf_ap,
            "recto_0um_mean": round(r_mean, 5),
            "displaced_p48um_mean": round(disp_mean, 5) if disp_mean is not None else None,
            "wrong_face_m28um_mean": round(wf_mean, 5) if wf_mean is not None else None,
            "wrong_face_bleed_ratio": (
                round(wf_mean / r_mean, 5) if (wf_mean is not None and r_mean > 1e-6) else None
            ),
            "air_mean": round(air_mean, 5) if air_mean is not None else None,
            "air_spill_ratio": (
                round(air_mean / r_mean, 5) if (air_mean is not None and r_mean > 1e-6) else None
            ),
        }
        if warning:
            res["support_warning"] = warning
        return res

    clean_ids = sorted(sid for sid in per_seg if sid != W045_SEGMENT_ID)
    w045_ids = [W045_SEGMENT_ID] if W045_SEGMENT_ID in per_seg else []
    eval_clean = _summarize_buckets(clean_ids)

    out_eval: dict[str, Any] = {
        "eval_clean": eval_clean,
        "per_segment": {
            sid: _summarize_buckets([sid], warning=(W045_SUPPORT_WARNING if sid == W045_SEGMENT_ID else None))
            for sid in sorted(per_seg)
        },
        # Top-level anti_bleed_summary is computed strictly from eval_clean (w045 excluded!)
        "anti_bleed_summary": {
            "segments": clean_ids,
            "recto_0um_mean": eval_clean.get("recto_0um_mean"),
            "wrong_face_m28um_mean": eval_clean.get("wrong_face_m28um_mean"),
            "wrong_face_bleed_ratio": eval_clean.get("wrong_face_bleed_ratio"),
            "displaced_p48um_mean": eval_clean.get("displaced_p48um_mean"),
            "air_mean": eval_clean.get("air_mean"),
            "air_spill_ratio": eval_clean.get("air_spill_ratio"),
        },
        "latency": {
            "n_cubes": len(tile_times_ms),
            "mean_ms_per_cube": round(float(np.mean(tile_times_ms)), 2) if tile_times_ms else None,
            "p95_ms_per_cube": round(float(np.percentile(tile_times_ms, 95)), 2) if tile_times_ms else None,
        },
    }
    if w045_ids:
        out_eval["eval_w045_diagnostic"] = _summarize_buckets(w045_ids, warning=W045_SUPPORT_WARNING)
    return out_eval


def train_stage1_paired_face(
    *,
    cfg: Stage1PairedFaceConfig,
    train_bank: Any,
    train_records: Sequence[dict[str, Any]],
    out_dir: Path,
    firewall: fw.HoldoutFirewall,
    device: str = "cpu",
    use_bf16: bool = False,
    dataset_sha256: str | None = None,
    n_updates_override: int | None = None,
    eval_parents: frozenset[str] = frozenset(),
    allow_gp_lower: bool = True,
    allow_pherc1447_lower: bool = False,
) -> dict[str, Any]:
    """Train `PairedFaceStudent3D` with EMA + periodic checkpoint soup + anti-silent-drift receipt.

    `dataset_sha256` should be the bank manifest's SHA-256, after every shard was checked against its record's
    SHA-256 (the Stage 1 job's bank loader does both). Without one, the receipt records `records-sha256:` and the
    SHA-256 of the training records instead, never "unknown", with the source `train_records_unverified`: those
    records name each shard's SHA-256, but the trainer cannot tell whether the shards were checked against them.
    """
    import torch

    firewall.assert_inference_crop_legal(cfg.crop_size_train, pitch_um=9.362)
    firewall.assert_inference_crop_legal(cfg.crop_size_infer, pitch_um=9.362)

    pools = build_parent_balanced_pools(
        train_records,
        include_frag1=cfg.include_frag1,
        exclude_parents=cfg.exclude_parents,
        allow_unsigned_legacy=cfg.allow_unsigned_legacy,
        firewall=firewall,
        eval_parents=eval_parents,
        allow_gp_lower=allow_gp_lower,
        allow_pherc1447_lower=allow_pherc1447_lower,
    )
    n_updates = int(n_updates_override if n_updates_override is not None else cfg.max_updates)
    ema_decay = resolve_ema_decay(n_updates, cfg.ema_decay)

    torch.manual_seed(cfg.seed)
    model = pf.build_paired_face_student_3d(
        widths=tuple(cfg.widths),
        withhold_ink_head=False,
        use_grad_checkpoint=bool(cfg.use_grad_checkpoint),
        separate_ink_decoder=bool(cfg.separate_ink_decoder),
    ).to(device)

    initial_params = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    grad_seen: set[str] = set()
    grad_nonfinite: set[str] = set()
    skipped_nonfinite_updates: list[int] = []
    model_kwargs = paired_face_model_kwargs(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup_steps = max(1, round(cfg.warmup_frac * n_updates))

    def _lr_for_step(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return cfg.lr * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, n_updates - warmup_steps))
        return cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    ema_sd: dict[str, Any] = {}
    snap_steps = sorted({max(1, round(f * n_updates)) for f in (0.50, 0.625, 0.75, 0.875, 1.0)})
    soup_snapshots: list[tuple[int, dict[str, Any]]] = []
    parent_draw_counts: dict[str, int] = {}
    shard_draw_counts: dict[str, int] = {}
    # Micro-steps in which each loss term had supervising voxels (0 means it only ever ran its fallback).
    term_supervised_micro_steps: dict[str, int] = dict.fromkeys(PAIRED_FACE_LOSS_WEIGHTS, 0)
    autocast_bf16 = bool(use_bf16 and "cuda" in str(device))
    history: list[dict[str, float]] = []

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    model.train()

    for upd in range(n_updates):
        lr_now = _lr_for_step(upd)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)
        step_losses: dict[str, float] = {}

        for acc in range(cfg.grad_accum_steps):
            rng = np.random.default_rng(cfg.seed + upd * 1009 + acc)
            prefer_ink = (acc % 2 == 0)
            s_idx, parent_name = sample_parent_balanced_index(pools, prefer_ink=prefer_ink, rng=rng)
            parent_draw_counts[parent_name] = parent_draw_counts.get(parent_name, 0) + 1
            rec = train_records[s_idx]
            shard_key = str(rec.get("rel_shard") or s_idx)
            shard_draw_counts[shard_key] = shard_draw_counts.get(shard_key, 0) + 1
            is_blank = str(rec.get("kind") or "") == "window_scale_blank"

            raw_sample = train_bank[s_idx]
            sub_sample = pilot.sample_random_subcrop(
                raw_sample, cfg.crop_size_train, rng, prefer_ink=(None if is_blank else prefer_ink)
            )
            aug_sample = augment_stage1_crop_det1(
                sub_sample,
                rng,
                blank_surround_prob=cfg.blank_surround_prob,
                axial_blur_max_sigma=cfg.axial_blur_max_sigma,
            )
            batch = pilot._sample_to_torch_batch(aug_sample, use_physics_channels=False, device=device)

            if autocast_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(batch["ct"], apply_narrow_writeout=False)
            else:
                out = model(batch["ct"], apply_narrow_writeout=False)

            support: dict[str, int] = {}
            loss, ldict = compute_paired_face_loss(
                out,
                batch,
                is_blank_shard=is_blank,
                label_smoothing=cfg.label_smoothing,
                centerline_brier_nnpu=cfg.centerline_brier_nnpu,
                use_verso_90_negatives=cfg.use_verso_90_negatives,
                ink_mlp=model.ink_mlp,
                support_out=support,
            )
            for t_name, n_vox in support.items():
                if n_vox > 0:
                    term_supervised_micro_steps[t_name] = term_supervised_micro_steps.get(t_name, 0) + 1
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss at upd={upd}, acc={acc}: {ldict}")
            (loss / float(cfg.grad_accum_steps)).backward()
            for lk, lv in ldict.items():
                step_losses[lk] = step_losses.get(lk, 0.0) + lv / float(cfg.grad_accum_steps)

        step_num = upd + 1
        try:
            # Refuses (before scaling anything) when a gradient is NaN or Inf or the norm overflows, a case in
            # which clipping would scale every gradient to NaN or zero and AdamW would still move every weight by
            # its decay.
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm, error_if_nonfinite=True).item()
            )
            norm_finite = True
        except RuntimeError as exc:
            if "non-finite" not in str(exc):
                raise
            norm_finite = False
            norms = [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
            grad_norm = float(torch.stack(norms).norm().item()) if norms else float("nan")
        if norm_finite:
            # Credit the gradients the optimizer is about to apply, after clipping.
            record_nonzero_grad_tensors(trainable_named, grad_seen, grad_nonfinite)
            optimizer.step()
        else:
            # Skip the step and name the tensors whose gradient was NaN or Inf; the receipt records the skipped
            # update and the gradient audit fails.
            record_nonzero_grad_tensors(trainable_named, set(), grad_nonfinite)
            skipped_nonfinite_updates.append(step_num)
        update_ema_state_dict(ema_sd, model, decay=ema_decay)

        step_losses["lr"] = lr_now
        step_losses["grad_norm"] = grad_norm
        history.append(step_losses)

        if step_num in snap_steps:
            snap_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            soup_snapshots.append((step_num, snap_cpu))
            torch.save(
                {
                    "schema": STAGE1_CHECKPOINT_SCHEMA,
                    "variant": "snapshot",
                    "step": step_num,
                    "model_kwargs": model_kwargs,
                    "state_dict": snap_cpu,
                    "config": asdict(cfg),
                },
                out_dir / f"ckpt_step{step_num:04d}.pth",
            )

    elapsed_s = round(time.monotonic() - t0, 3)

    # Anti-silent-drift tensor update audit
    updated_tensors = 0
    unchanged_tensors: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        diff = float((p.detach().cpu() - initial_params[name]).abs().max().item())
        if diff > 0.0:
            updated_tensors += 1
        else:
            unchanged_tensors.append(name)

    raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    soup_sds = [sd for _, sd in soup_snapshots[-4:]] if soup_snapshots else [raw_sd]
    soup_sd = average_state_dicts(soup_sds)

    raw_ckpt = out_dir / "paired_face_raw_final.pth"
    ema_ckpt = out_dir / "paired_face_ema.pth"
    soup_ckpt = out_dir / "paired_face_soup.pth"
    ckpt_common = {"schema": STAGE1_CHECKPOINT_SCHEMA, "step": n_updates, "model_kwargs": model_kwargs}
    torch.save({**ckpt_common, "variant": "raw_final", "state_dict": raw_sd, "config": asdict(cfg)}, raw_ckpt)
    torch.save(
        {**ckpt_common, "variant": "ema", "ema_decay": ema_decay, "state_dict": ema_sd, "config": asdict(cfg)},
        ema_ckpt,
    )
    torch.save(
        {
            **ckpt_common,
            "variant": "soup",
            "soup_steps": [s for s, _ in soup_snapshots[-4:]],
            "state_dict": soup_sd,
            "config": asdict(cfg),
        },
        soup_ckpt,
    )

    last_win = history[-min(20, len(history)) :]
    records_sha = hashlib.sha256(
        json.dumps(list(train_records), sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    caller_sha = None if dataset_sha256 in (None, "", "unknown") else str(dataset_sha256)
    credited = grad_seen - grad_nonfinite
    expected_terms = [t for t in PAIRED_FACE_LOSS_WEIGHTS if t != "l_verso_rot90" or cfg.use_verso_90_negatives]
    receipt = {
        "schema": "vesuvius_stage1_paired_face_training_receipt/v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "config": asdict(cfg),
        "device": str(device),
        "precision": {
            "use_bf16_requested": bool(use_bf16),
            "forward_autocast_dtype": "bfloat16" if autocast_bf16 else None,
            "weights_and_loss_dtype": "float32",
        },
        "torch_version": str(torch.__version__),
        "n_updates_completed": n_updates,
        "ema_decay_resolved": ema_decay,
        "soup_steps": [s for s, _ in soup_snapshots[-4:]],
        "elapsed_s": elapsed_s,
        "sec_per_update": round(elapsed_s / max(1, n_updates), 4),
        "resolved_hyperparameters": {
            "optimizer": "AdamW",
            "optimizer_betas": [float(b) for b in optimizer.defaults["betas"]],
            "optimizer_eps": float(optimizer.defaults["eps"]),
            "weight_decay": float(cfg.weight_decay),
            "lr_schedule": "linear_warmup_then_cosine_to_lr_min",
            "warmup_steps": int(warmup_steps),
            "micro_batch_size": 1,
            "grad_accum_steps": int(cfg.grad_accum_steps),
            "effective_batch_size": int(cfg.grad_accum_steps),
            "ink_preferring_micro_step_share": round(
                sum(1 for a in range(cfg.grad_accum_steps) if a % 2 == 0) / max(1, cfg.grad_accum_steps), 4
            ),
            "loss": "compute_paired_face_loss",
            "loss_weights": dict(PAIRED_FACE_LOSS_WEIGHTS),
            "model_kwargs": model_kwargs,
        },
        "trainable_param_count": trainable_params,
        "frozen_param_count": frozen_params,
        "total_trainable_tensors": len(initial_params),
        "updated_trainable_tensors": updated_tensors,
        "unchanged_trainable_tensors": unchanged_tensors,
        # The three lists partition the trainable tensors. A tensor whose gradient was ever non-finite is not
        # credited, even if it was finite at other updates.
        "nonzero_grad_trainable_tensors": len(credited),
        "zero_grad_trainable_tensors": sorted(n for n in initial_params if n not in grad_seen and n not in grad_nonfinite),
        "nonfinite_grad_trainable_tensors": sorted(grad_nonfinite),
        # Updates whose gradient norm was not finite: their optimizer step was skipped.
        "updates_skipped_for_nonfinite_grad_norm": list(skipped_nonfinite_updates),
        "gradient_audit_passed": len(credited) == len(initial_params)
        and not grad_nonfinite
        and not skipped_nonfinite_updates,
        "term_supervised_micro_steps": dict(term_supervised_micro_steps),
        "terms_never_supervised": sorted(t for t in expected_terms if term_supervised_micro_steps.get(t, 0) == 0),
        "sampling_pools": {
            "n_included_shards": len(pools["included_indices"]),
            "pos_parents": pools["pos_parents"],
            "neg_parents": pools["neg_parents"],
            "skipped_frag1": pools["skipped_frag1"],
            "skipped_excluded_parent": pools["skipped_excluded_parent"],
            "parent_draw_counts": dict(sorted(parent_draw_counts.items())),
            "shard_draw_counts": dict(sorted(shard_draw_counts.items())),
        },
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "dataset_sha256": caller_sha if caller_sha is not None else f"records-sha256:{records_sha}",
        "dataset_sha256_source": "caller" if caller_sha is not None else "train_records_unverified",
        "train_records_sha256": records_sha,
        "checkpoints": {
            "raw_final": {"path": str(raw_ckpt), "sha256": fw.sha256_file(raw_ckpt)},
            "ema": {"path": str(ema_ckpt), "sha256": fw.sha256_file(ema_ckpt)},
            "soup": {"path": str(soup_ckpt), "sha256": fw.sha256_file(soup_ckpt)},
        },
        "loss_first_step": history[0] if history else None,
        "loss_last_window_mean": (
            {k: round(float(np.mean([h[k] for h in last_win if k in h])), 5) for k in last_win[-1]}
            if last_win
            else None
        ),
        # Every update's mean losses, learning rate and pre-clip gradient norm, unrounded (a non-finite norm is
        # written by name in the JSON files).
        "loss_history": history,
        "ancestry_audit": {
            sc: firewall.check_teacher_ancestry([], sc) for sc in ("PHerc0139", "PHerc0814", "PHerc0306B", "PHerc0841")
        },
    }
    # Standard JSON even when a value is not finite (a NaN or Inf gradient norm in the loss history).
    (out_dir / "stage1_training_receipt.json").write_text(
        json.dumps(json_safe_floats(receipt), indent=2, allow_nan=False), encoding="utf-8"
    )
    return {
        "model": model,
        "state_dicts": {"raw_final": raw_sd, "ema": copy.deepcopy(ema_sd), "soup": soup_sd},
        "receipt": receipt,
        "included_indices": list(pools["included_indices"]),
    }
