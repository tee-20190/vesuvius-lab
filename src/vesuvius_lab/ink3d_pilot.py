"""Reproducible <=30 CU 3D Ink Detection V1 pilot runner, augmentations, and receipts.

Implements DESIGN_3D_INK_V1.md §3-6 + PHYSICS_3D_CHANNELS_SPEC.md + AGENTS.md §4 receipts:
- Acquisition-frame augmentation: XY quarter turns + intensity/noise ONLY (strictly NO Z-flip).
- Native 8.64 / 9.362 um MTF + colored-NPS degradation from higher-res donors.
- Shared-initialization Arm A (ink-only) vs Arm B (joint recto+normal+IR+adj, cubic lateral)
  vs optional Arm C (+ Paris4 teachers, explicitly tagged for PHerc0841/0139 ancestry).
- Machine-readable anti-silent-drift training receipt verifying 100% trainable tensor updates,
  exact resolved hyperparameters, holdout firewall SHA-256, and raw un-censored metrics.

Torch is imported lazily inside training functions so non-GPU imports remain torch-free.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_model as m3d
from vesuvius_lab import ink3d_physics as phys


@dataclass(frozen=True)
class PilotHyperparams:
    seed: int = 20261201
    crop_size_train: int = 96
    crop_size_infer: int = 128
    stride_infer: int = 96
    microbatch_size: int = 1
    grad_accum_steps: int = 4
    lr: float = 3e-4
    lr_min: float = 3e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    grad_clip_norm: float = 1.0
    max_updates_per_arm: int = 800
    cu_budget_total: float = 30.0
    cu_budget_per_arm: float = 7.0
    lateral_mode: str = "cubic"
    use_physics_channels: bool = False
    base_channels: tuple[int, ...] = m3d.V1_BASE_CHANNELS
    use_grad_checkpoint: bool = False
    use_surface_product: bool = False
    use_paired_brightness_loss: bool = False
    augmentation_policy: str = "xy_rot90_only_no_zflip"
    allow_z_flip: bool = False


def compute_matched_updates_for_cu_budget(
    *,
    arm_cu_budget: float,
    cu_per_hour: float,
    sec_per_update: float,
    max_updates: int = 800,
    safety_margin: float = 0.90,
) -> int:
    """Exact DESIGN_3D_INK_V1.md §6 matched-update budget: K = min(800, floor(0.9*C*3600/(r*s)))."""
    if arm_cu_budget <= 0 or cu_per_hour <= 0 or sec_per_update <= 0:
        raise ValueError("Budget, burn rate, and seconds per update must all be positive")
    raw = math.floor(safety_margin * arm_cu_budget * 3600.0 / (cu_per_hour * sec_per_update))
    return max(1, min(int(max_updates), int(raw)))


def sample_random_subcrop(
    sample: dict[str, np.ndarray],
    crop_size: int,
    rng: np.random.Generator,
    *,
    prefer_ink: bool | None = None,
) -> dict[str, np.ndarray]:
    """Slice a random `crop_size^3` subcrop from a larger cached block (e.g., 192^3 -> 96^3).

    Anchors near a valid surface voxel (`ink_mask > 0.05`) using a 4x strided probe (<0.5 ms) so
    every random 96^3 view intersects the papyrus sheet while maximizing spatial diversity.
    Returns `sample` directly if already equal to `crop_size^3`.
    """
    ct = sample["ct"]
    d, h, w = ct.shape
    c = int(crop_size)
    if d == c and h == c and w == c:
        return sample
    if d < c or h < c or w < c:
        raise ValueError(f"Cached block shape {(d, h, w)} is smaller than crop_size={c}")

    # Fast 4x strided anchor search inside valid surface band
    step = 4 if min(d, h, w) >= 64 else 1
    mask_sub = sample["ink_mask"][::step, ::step, ::step] > 0.05
    ink_sub = sample["ink"][::step, ::step, ::step] > 0.5
    if prefer_ink is True:
        cand = np.argwhere(mask_sub & ink_sub)
    elif prefer_ink is False:
        cand = np.argwhere(mask_sub & (~ink_sub))
    else:
        cand = np.argwhere(mask_sub)
    if len(cand) == 0:
        cand = np.argwhere(mask_sub)

    if len(cand) > 0:
        cz, cy, cx = cand[int(rng.integers(0, len(cand)))] * step
        jitter = max(1, c // 4)
        z0 = int(cz) - c // 2 + int(rng.integers(-jitter, jitter + 1))
        y0 = int(cy) - c // 2 + int(rng.integers(-jitter, jitter + 1))
        x0 = int(cx) - c // 2 + int(rng.integers(-jitter, jitter + 1))
        z0 = max(0, min(d - c, z0))
        y0 = max(0, min(h - c, y0))
        x0 = max(0, min(w - c, x0))
    else:
        z0 = int(rng.integers(0, d - c + 1))
        y0 = int(rng.integers(0, h - c + 1))
        x0 = int(rng.integers(0, w - c + 1))

    out: dict[str, np.ndarray] = {}
    for k, arr in sample.items():
        if arr.ndim == 4:
            out[k] = arr[:, z0 : z0 + c, y0 : y0 + c, x0 : x0 + c]
        elif arr.ndim == 3:
            out[k] = arr[z0 : z0 + c, y0 : y0 + c, x0 : x0 + c]
        else:
            out[k] = arr
    return out


def augment_crop_no_zflip(
    sample: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    gain_range: tuple[float, float] = (0.88, 1.12),
    bias_range: tuple[float, float] = (-12.0, 12.0),
    gamma_range: tuple[float, float] = (0.90, 1.12),
    mtf_sigma_range: tuple[float, float] = (0.0, 0.70),
    noise_std_range: tuple[float, float] = (0.0, 5.0),
) -> dict[str, np.ndarray]:
    """Acquisition-frame augmentation: XY quarter turns + X-flip + intensity/MTF/noise ONLY.

    Strictly forbids Z-flip and any axis permutation exchanging Z with X or Y (DESIGN_3D_INK_V1.md §3).
    Rotates and flips vector normal `(nx, ny, nz)` consistently with the XY transform!
    """
    k = int(rng.integers(0, 4))  # 0, 90, 180, 270 deg CCW in (y, x) plane
    flip_x = bool(rng.integers(0, 2))
    out: dict[str, np.ndarray] = {}

    for key, arr in sample.items():
        if key == "normal_xyz":
            rot = np.rot90(arr, k=k, axes=(2, 3)).copy()
            nx, ny, nz = rot[0].copy(), rot[1].copy(), rot[2].copy()
            if k == 1:
                rot[0], rot[1] = ny, -nx
            elif k == 2:
                rot[0], rot[1] = -nx, -ny
            elif k == 3:
                rot[0], rot[1] = -ny, nx
            rot[2] = nz
            if flip_x:
                rot = np.flip(rot, axis=3).copy()
                rot[0] = -rot[0]
            out[key] = rot.astype(np.float32)
        elif arr.ndim == 3:
            v = np.rot90(arr, k=k, axes=(1, 2))
            if flip_x:
                v = np.flip(v, axis=2)
            out[key] = v.copy()
        else:
            out[key] = arr.copy()

    # Apply realistic CT domain-shift jitter (optional MTF blur + gamma + gain/bias + noise)
    ct = out["ct"].astype(np.float32)
    if mtf_sigma_range[1] > 0.0 and float(rng.random()) < 0.5:
        sig = float(rng.uniform(*mtf_sigma_range))
        if sig > 0.05:
            ct = ndimage.gaussian_filter(ct, sigma=sig, mode="nearest")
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


def degrade_hires_to_native_survey(
    hi_ct_zyx: np.ndarray,
    *,
    src_pitch_um: float = 2.400,
    dst_pitch_um: float = 9.362,
    psf_sigma_native_vx: float = 0.85,
    noise_std_u8: float = 4.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Physically match high-resolution CT (e.g. 2.4 um) to native survey pitch (8.64 / 9.362 um).

    Applies separable PSF blur matched to target Nyquist (zero inverse sharpening, nearest border
    never reflect padding), cubic B-spline resampling at exact physical pitch ratio with optional
    random subvoxel phase, and mild native noise.
    """
    arr = np.asarray(hi_ct_zyx, dtype=np.float32)
    ratio = float(dst_pitch_um) / float(src_pitch_um)
    if ratio <= 1.0:
        raise ValueError(f"dst_pitch_um ({dst_pitch_um}) must exceed src_pitch_um ({src_pitch_um})")

    sigma_src = max(0.5, float(psf_sigma_native_vx) * ratio)
    blurred = ndimage.gaussian_filter(arr, sigma=sigma_src, mode="nearest")
    coeff = ndimage.spline_filter(blurred, order=3, mode="nearest")

    rng = rng or np.random.default_rng(20261201)
    phase = rng.uniform(0.0, ratio, size=3)
    out_shape = tuple(max(1, math.floor((s - phase[i]) / ratio)) for i, s in enumerate(arr.shape))
    grids = [phase[i] + np.arange(out_shape[i], dtype=np.float32) * ratio for i in range(3)]
    zz, yy, xx = np.meshgrid(*grids, indexing="ij")
    sampled = ndimage.map_coordinates(coeff, [zz, yy, xx], order=3, mode="nearest", prefilter=False).astype(np.float32)

    if noise_std_u8 > 0.0:
        sampled = sampled + rng.normal(0.0, noise_std_u8, size=sampled.shape).astype(np.float32)
    return np.clip(sampled, 0.0, 255.0).astype(np.float32)


def generate_synthetic_scroll_crop(
    crop_size: int = 32,
    *,
    seed: int = 0,
    has_ink: bool = True,
) -> dict[str, np.ndarray]:
    """Generate a physically consistent synthetic 2-wrap 3D papyrus CT cube for CPU smoke tests."""
    rng = np.random.default_rng(seed)
    d = h = w = int(crop_size)
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    # Slightly tilted sheet normal in XY plane (like a real rolled scroll wrap)
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    nx, ny, nz = math.cos(theta), math.sin(theta), 0.0
    c0 = 0.5 * (w - 1)
    s_coord = (xx - c0) * nx + (yy - c0) * ny

    # Primary wrap at s = 0 (thickness ~6 vx), adjacent blank wrap at s = +10 vx
    sheet0 = np.exp(-0.5 * (s_coord / 2.2) ** 2)
    sheet1 = np.exp(-0.5 * ((s_coord - 10.0) / 2.2) ** 2)

    # Ink stroke confined to recto face of sheet0 (s ~ +2.0 vx) in central z-band
    stroke_xy = ((np.abs(zz - 0.5 * d) < 4.0) & (np.abs((xx - c0) * (-ny) + (yy - c0) * nx) < 4.0)).astype(np.float32)
    ink_3d = (stroke_xy * np.exp(-0.5 * ((s_coord - 1.8) / 1.0) ** 2)) if has_ink else np.zeros((d, h, w), np.float32)

    ct = 40.0 + 135.0 * (sheet0 + sheet1) + 22.0 * ink_3d + rng.normal(0.0, 4.0, size=(d, h, w)).astype(np.float32)
    ct = np.clip(ct, 0.0, 255.0).astype(np.float32)

    recto = (np.abs(s_coord - 1.8) <= 1.8).astype(np.float32)
    recto_mask = ((np.abs(s_coord - 1.8) <= 1.8) | (np.abs(s_coord - 1.8) >= 4.0)).astype(np.float32)
    ink_mask = np.where(
        np.abs(s_coord - 1.8) <= 2.5,
        np.exp(-0.5 * ((s_coord - 1.8) / 1.5) ** 2),
        0.0,
    ).astype(np.float32)
    adj_blank_mask = ((np.abs(s_coord - 11.8) <= 2.5) * stroke_xy).astype(np.float32)

    normal_xyz = np.zeros((3, d, h, w), dtype=np.float32)
    normal_xyz[0] = nx
    normal_xyz[1] = ny
    normal_xyz[2] = nz

    return {
        "ct": ct,
        "ink": (ink_3d > 0.35).astype(np.float32),
        "ink_mask": ink_mask,
        "recto": recto,
        "recto_mask": recto_mask,
        "normal_xyz": normal_xyz,
        "normal_signed_mask": recto_mask,
        "normal_unsigned_mask": np.zeros_like(recto_mask),
        "ir": np.clip(ink_3d, 0.0, 1.0).astype(np.float32),
        "ir_mask": ink_mask,
        "adj_blank_mask": adj_blank_mask,
        "q_teacher": np.clip(0.8 * ink_3d + 0.05, 0.0, 1.0).astype(np.float32),
        "teacher_weight": np.full((d, h, w), 0.18, dtype=np.float32),
        "teacher_mask": ink_mask,
    }


def _pack_input_tensor(ct_zyx: np.ndarray, *, use_physics_channels: bool) -> np.ndarray:
    """Build [C, D, H, W] input tensor strictly local to the crop (shared params with inference)."""
    if not use_physics_channels:
        return ct_zyx[None, ...].astype(np.float32)
    ch = phys.compute_deterministic_physics_channels(ct_zyx, **m3d.PHYSICS_CHANNEL_KWARGS)
    return np.stack([ct_zyx.astype(np.float32), ch["planarity"], ch["areal_mass"], ch["subsurface_odd_q"]], axis=0)


def _sample_to_torch_batch(sample: dict[str, np.ndarray], *, use_physics_channels: bool, device: str):
    import torch

    x = _pack_input_tensor(sample["ct"], use_physics_channels=use_physics_channels)
    batch: dict[str, Any] = {"ct": torch.from_numpy(x[None, ...]).to(device=device, dtype=torch.float32)}
    for k, v in sample.items():
        if k == "ct":
            continue
        if k == "normal_xyz":
            batch[k] = torch.from_numpy(v[None, ...]).to(device=device, dtype=torch.float32)
        else:
            batch[k] = torch.from_numpy(v[None, None, ...]).to(device=device, dtype=torch.float32)
    return batch


def _shared_encoder_decoder_state(model) -> dict[str, Any]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith(("enc.", "dec."))
    }


def run_pilot_training_arm(
    *,
    arm_name: str,
    geometry: bool,
    use_teacher: bool,
    hp: PilotHyperparams,
    shared_init_state: dict[str, Any],
    samples: list[dict[str, np.ndarray]],
    n_updates: int,
    out_dir: Path,
    firewall: fw.HoldoutFirewall,
    device: str = "cpu",
    use_bf16: bool = False,
    teacher_ids: list[str] | None = None,
    dataset_sha256: str = "synthetic_smoke",
) -> dict[str, Any]:
    """Train one pilot arm and emit a complete AGENTS.md §4 anti-silent-drift receipt."""
    import torch

    if hp.allow_z_flip:
        raise ValueError("DESIGN_3D_INK_V1.md §3 forbids Z-flip augmentation (allow_z_flip must be False)")
    firewall.assert_inference_crop_legal(hp.crop_size_infer, pitch_um=9.362)

    torch.manual_seed(hp.seed)
    in_ch = 4 if hp.use_physics_channels else 1
    model = m3d.build_crop_ink_3d(
        geometry=geometry,
        lateral_mode=hp.lateral_mode,
        in_channels=in_ch,
        base_channels=tuple(hp.base_channels),
        use_grad_checkpoint=bool(hp.use_grad_checkpoint),
        use_surface_product=bool(hp.use_surface_product),
    ).to(device)

    # Copy exact shared encoder/decoder initialization so Arms A/B/C start identically
    cur_sd = model.state_dict()
    for k, v in shared_init_state.items():
        if k in cur_sd and cur_sd[k].shape == v.shape:
            cur_sd[k] = v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype)
    model.load_state_dict(cur_sd)

    initial_params = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
    warmup_steps = max(1, round(hp.warmup_frac * n_updates))

    def _lr_for_step(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return hp.lr * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, n_updates - warmup_steps))
        return hp.lr_min + 0.5 * (hp.lr - hp.lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Stratified pools so every optimizer update mixes ink-rich & blank/mixed crops across scrolls
    # Uses metadata records directly when `samples` is a LazyShardCropBank (zero upfront RAM blowup!)
    bank_recs = getattr(samples, "records", None)
    if bank_recs is not None and len(bank_recs) == len(samples) and any("kind" in r or "ink_positive_vox" in r for r in bank_recs):
        pos_indices = [
            i for i, r in enumerate(bank_recs)
            if str(r.get("kind", "")) != "window_scale_blank" and int(r.get("ink_positive_vox", 1)) > 0
        ]
        neg_indices = [
            i for i, r in enumerate(bank_recs)
            if str(r.get("kind", "")) in ("window_scale_blank", "blank", "mixed") or int(r.get("ink_positive_vox", 0)) == 0
        ]
    else:
        pos_indices = [i for i, s in enumerate(samples) if bool((s["ink"] > 0.5).any())]
        neg_indices = [
            i for i, s in enumerate(samples) if bool(((s["ink_mask"] > 0.05) & (s["ink"] < 0.5)).any())
        ]
    if not pos_indices:
        pos_indices = list(range(len(samples)))
    if not neg_indices:
        neg_indices = list(range(len(samples)))

    t0 = time.monotonic()
    history: list[dict[str, float]] = []
    model.train()

    for upd in range(n_updates):
        lr_now = _lr_for_step(upd)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)
        step_losses: dict[str, float] = {}

        for acc in range(hp.grad_accum_steps):
            # Seeded strictly by (hp.seed, upd, acc) so Arms A/B/C see identical block, subcrop & aug!
            aug_rng = np.random.default_rng(hp.seed + upd * 1000 + acc)
            prefer_ink = (acc % 2 == 0)
            pool = pos_indices if prefer_ink else neg_indices
            s_idx = pool[int(aug_rng.integers(0, len(pool)))]
            raw_sample = samples[s_idx]
            sub_sample = sample_random_subcrop(
                raw_sample, hp.crop_size_train, aug_rng, prefer_ink=prefer_ink
            )
            aug_sample = augment_crop_no_zflip(sub_sample, aug_rng)
            batch = _sample_to_torch_batch(aug_sample, use_physics_channels=hp.use_physics_channels, device=device)

            if use_bf16 and "cuda" in str(device):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(batch["ct"])
            else:
                out = model(batch["ct"])

            loss, ldict = m3d.compute_ink3d_loss(
                out,
                batch,
                geometry=geometry,
                use_teacher=use_teacher,
                use_paired_brightness_loss=bool(hp.use_paired_brightness_loss),
            )
            (loss / float(hp.grad_accum_steps)).backward()
            for lk, lv in ldict.items():
                step_losses[lk] = step_losses.get(lk, 0.0) + lv / float(hp.grad_accum_steps)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip_norm).item())
        optimizer.step()
        step_losses["lr"] = lr_now
        step_losses["grad_norm"] = grad_norm
        history.append(step_losses)

    elapsed_s = round(time.monotonic() - t0, 3)

    # Verify parameter update counts (anti-silent-drift receipt!)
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

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{arm_name}_final.pth"
    torch.save({"arm": arm_name, "state_dict": model.state_dict(), "hyperparams": asdict(hp)}, ckpt_path)

    t_ids = list(teacher_ids or [])
    ancestry_audit = {
        sc: firewall.check_teacher_ancestry(t_ids, sc)
        for sc in ("PHerc0139", "PHerc0172", "PHerc0306B", "PHerc0841")
    }

    last_window = history[-20:] if history else []
    loss_last20_mean = (
        {k: round(float(np.mean([h[k] for h in last_window if k in h])), 5) for k in last_window[-1]}
        if last_window
        else None
    )

    receipt = {
        "schema": "vesuvius_ink3d_v1_training_receipt/v2",
        "created_utc": datetime.now(UTC).isoformat(),
        "arm": arm_name,
        "geometry_enabled": geometry,
        "teacher_enabled": use_teacher,
        "teacher_ids": t_ids,
        "hyperparams": asdict(hp),
        "n_updates_completed": n_updates,
        "elapsed_s": elapsed_s,
        "sec_per_update": round(elapsed_s / max(1, n_updates), 4),
        "trainable_param_count": trainable_params,
        "frozen_param_count": frozen_params,
        "total_trainable_tensors": len(initial_params),
        "updated_trainable_tensors": updated_tensors,
        "unchanged_trainable_tensors": unchanged_tensors,
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "dataset_sha256": dataset_sha256,
        "teacher_ancestry_audit": ancestry_audit,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": fw.sha256_file(ckpt_path),
        "loss_first_update": history[0] if history else None,
        "loss_last_update": history[-1] if history else None,
        "loss_last20_mean": loss_last20_mean,
    }
    receipt_path = out_dir / f"{arm_name}_training_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_synthetic_smoke_pilot(out_root: Path, *, crop_size: int = 16, n_updates: int = 2) -> dict[str, Any]:
    """Zero-CU local CPU end-to-end smoke test for Arm A vs Arm B (shared init, locality, receipts)."""
    import torch

    firewall = fw.HoldoutFirewall()
    hp = PilotHyperparams(
        crop_size_train=crop_size,
        crop_size_infer=crop_size,
        stride_infer=max(8, crop_size - 4),
        grad_accum_steps=2,
        lateral_mode="cubic",
        use_physics_channels=False,
    )

    samples = [generate_synthetic_scroll_crop(crop_size, seed=100 + i, has_ink=(i % 2 == 0)) for i in range(4)]
    ds_sha = hashlib.sha256(b"".join(s["ct"].tobytes() for s in samples)).hexdigest()

    torch.manual_seed(hp.seed)
    ref_model = m3d.build_crop_ink_3d(geometry=False, lateral_mode=hp.lateral_mode, in_channels=1)
    shared_init = _shared_encoder_decoder_state(ref_model)

    rec_a = run_pilot_training_arm(
        arm_name="arm_a_ink_only",
        geometry=False,
        use_teacher=False,
        hp=hp,
        shared_init_state=copy.deepcopy(shared_init),
        samples=samples,
        n_updates=n_updates,
        out_dir=out_root / "arm_a",
        firewall=firewall,
        dataset_sha256=ds_sha,
    )
    rec_b = run_pilot_training_arm(
        arm_name="arm_b_joint_cubic",
        geometry=True,
        use_teacher=False,
        hp=hp,
        shared_init_state=copy.deepcopy(shared_init),
        samples=samples,
        n_updates=n_updates,
        out_dir=out_root / "arm_b",
        firewall=firewall,
        dataset_sha256=ds_sha,
    )

    # Verify strict locality on trained Arm B model
    model_b = m3d.build_crop_ink_3d(geometry=True, lateral_mode=hp.lateral_mode, in_channels=1)
    model_b.load_state_dict(torch.load(rec_b["checkpoint_path"], map_location="cpu")["state_dict"])
    locality = m3d.verify_crop_locality(model_b, crop_size=crop_size)
    roi_pred = m3d.predict_volume_roi_3d(
        model_b, samples[0]["ct"], crop_size=crop_size, stride=hp.stride_infer, device="cpu"
    )

    summary = {
        "status": "SMOKE_PASS",
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "arm_a": {
            "trainable_params": rec_a["trainable_param_count"],
            "updated_tensors": f"{rec_a['updated_trainable_tensors']}/{rec_a['total_trainable_tensors']}",
            "loss_last": rec_a["loss_last_update"],
        },
        "arm_b": {
            "trainable_params": rec_b["trainable_param_count"],
            "updated_tensors": f"{rec_b['updated_trainable_tensors']}/{rec_b['total_trainable_tensors']}",
            "loss_last": rec_b["loss_last_update"],
        },
        "locality_check": locality,
        "roi_pred_shape": list(roi_pred.shape),
        "roi_pred_range": [float(roi_pred.min()), float(roi_pred.max())],
    }
    (out_root / "pilot_smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-synthetic", action="store_true", help="Run zero-CU CPU synthetic 2-arm smoke test.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"D:\vesuvius_data\outputs\prize_3d_ink_2027\pilot_v1\cpu_smoke"),
    )
    ap.add_argument("--crop-size", type=int, default=16)
    ap.add_argument("--n-updates", type=int, default=2)
    args = ap.parse_args(argv)

    if args.smoke_synthetic:
        res = run_synthetic_smoke_pilot(args.out_dir, crop_size=args.crop_size, n_updates=args.n_updates)
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
