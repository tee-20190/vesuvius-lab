"""Empirically constrained CT acquisition transfer (2.4 um -> 9 um) without ink-label leakage.

Reconciled with Soul (GPT-6 Pro §1B/§5) and Astra's Phase 1 audit:
- Strictly enforces ``assert_scroll_allowed_for_training(..., stage=stage)`` so Stage A NEVER
  fits PSF, normalization, or noise statistics on held-out dev scrolls (PHerc0009B, PHerc0814),
  protected scrolls (PHerc0841, PHerc1447, prizes, PHerc0343P), or PHerc0139 w040.
- Uses ZERO ink labels during fitting (unlabeled registered CT material only).
- Forward operator: antialiased physical prefilter/downsampling -> 3D ridge PSF kernel K ->
  additive spatially colored noise matching empirical residual power spectrum S_eps(k).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from .relief3d_physics import assert_scroll_allowed_for_training


@dataclass(frozen=True)
class AcquisitionTransferModel:
    """Compact, inspectable 3D linear PSF + empirical colored-noise acquisition operator."""

    stage: str
    source_scroll: str
    source_segment: str | None
    src_pitch_um: float
    dst_pitch_um: float
    kernel_shape_zyx: tuple[int, int, int]
    kernel_weights: np.ndarray  # float32 [kz, ky, kx]
    bias: float
    residual_noise_std: float
    residual_psd_2d: np.ndarray  # float32 [H_psd, W_psd] rfft2 amplitude spectrum of residual noise
    fit_r2: float

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "source_scroll": self.source_scroll,
            "source_segment": self.source_segment,
            "src_pitch_um": float(self.src_pitch_um),
            "dst_pitch_um": float(self.dst_pitch_um),
            "kernel_shape_zyx": list(self.kernel_shape_zyx),
            "bias": round(float(self.bias), 6),
            "residual_noise_std": round(float(self.residual_noise_std), 6),
            "fit_r2": round(float(self.fit_r2), 6),
        }


def antialias_downsample_3d(
    slab: np.ndarray,
    *,
    src_pitch_um: float,
    dst_pitch_um: float,
) -> np.ndarray:
    """Antialiased physical resampling from fine scan (e.g. 2.4 um) to target grid (e.g. 9.36 um)."""
    arr = np.asarray(slab, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D slab [Z, H, W], got {arr.shape}")
    ratio = float(dst_pitch_um) / float(src_pitch_um)
    if ratio <= 1.0:
        return arr.copy()
    # Nyquist-matched Gaussian prefilter before downsampling
    sigma = 0.45 * ratio
    filtered = ndimage.gaussian_filter(arr, sigma=(sigma, sigma, sigma), mode="nearest")
    zoom_fac = 1.0 / ratio
    return ndimage.zoom(filtered, zoom=(zoom_fac, zoom_fac, zoom_fac), order=1).astype(np.float32)


def _extract_3d_windows(vol: np.ndarray, kshape: tuple[int, int, int], mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract flattened 3D patch neighborhoods at valid interior mask positions."""
    kz, ky, kx = kshape
    rz, ry, rx = kz // 2, ky // 2, kx // 2
    z_dim, h, w = vol.shape
    interior = np.zeros_like(mask, dtype=bool)
    interior[rz : z_dim - rz, ry : h - ry, rx : w - rx] = mask[rz : z_dim - rz, ry : h - ry, rx : w - rx]
    zz, yy, xx = np.nonzero(interior)
    if zz.size == 0:
        raise ValueError("No valid interior voxels available for 3D PSF fitting")
    cols = []
    for dz in range(-rz, rz + 1):
        for dy in range(-ry, ry + 1):
            for dx in range(-rx, rx + 1):
                cols.append(vol[zz + dz, yy + dy, xx + dx])
    x_mat = np.stack(cols, axis=1).astype(np.float64)
    return x_mat, np.stack([zz, yy, xx], axis=1)


def fit_acquisition_transfer(
    hi_res_resampled: np.ndarray,
    target_native: np.ndarray,
    *,
    scroll: str,
    stage: str = "A",
    segment: str | None = None,
    src_pitch_um: float = 2.399,
    dst_pitch_um: float = 9.362,
    valid_mask: np.ndarray | None = None,
    kernel_shape_zyx: tuple[int, int, int] = (5, 3, 3),
    ridge_alpha: float = 1e-2,
    max_fit_voxels: int = 120_000,
    seed: int = 20261125,
) -> AcquisitionTransferModel:
    """Fit a 3D ridge PSF + empirical colored-noise residual strictly on unlabeled allowed CT.

    Enforces ``assert_scroll_allowed_for_training`` BEFORE touching a single voxel, so Stage A
    cannot accidentally fit PSFs or normalization on PHerc0009B, PHerc0814, w040, 0841, or 1447.
    """
    assert_scroll_allowed_for_training(scroll, stage=stage, segment=segment)
    x_vol = np.asarray(hi_res_resampled, dtype=np.float32)
    y_vol = np.asarray(target_native, dtype=np.float32)
    if x_vol.shape != y_vol.shape or x_vol.ndim != 3:
        raise ValueError(f"Expected matched 3D shapes [Z, H, W], got {x_vol.shape} vs {y_vol.shape}")
    if any(k % 2 == 0 or k < 1 for k in kernel_shape_zyx):
        raise ValueError(f"kernel_shape_zyx must be positive odd integers, got {kernel_shape_zyx}")

    mask = np.ones(x_vol.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if mask.ndim == 2:
        mask = np.broadcast_to(mask[None, :, :], x_vol.shape).copy()

    x_mat, idx = _extract_3d_windows(x_vol, kernel_shape_zyx, mask)
    y_vec = y_vol[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float64)

    if len(y_vec) > max_fit_voxels:
        rng = np.random.default_rng(int(seed))
        sel = rng.choice(len(y_vec), size=int(max_fit_voxels), replace=False)
        x_fit, y_fit = x_mat[sel], y_vec[sel]
    else:
        x_fit, y_fit = x_mat, y_vec

    # Ridge regression with unpenalized intercept
    ones = np.ones((len(y_fit), 1), dtype=np.float64)
    design = np.hstack([x_fit, ones])
    reg = np.eye(design.shape[1], dtype=np.float64) * float(ridge_alpha) * len(y_fit)
    reg[-1, -1] = 0.0
    params = np.linalg.solve(design.T @ design + reg, design.T @ y_fit)
    weights = params[:-1].reshape(kernel_shape_zyx).astype(np.float32)
    bias = float(params[-1])

    # Evaluate prediction and empirical residual noise PSD (2D average across valid Z slices)
    pred_full = ndimage.correlate(x_vol, weights, mode="nearest") + bias
    resid = (y_vol - pred_full).astype(np.float32)
    y_true_m = y_vol[mask]
    pred_m = pred_full[mask]
    ss_res = float(np.sum((y_true_m - pred_m) ** 2))
    ss_tot = float(np.sum((y_true_m - float(np.mean(y_true_m))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Estimate spatially colored residual amplitude spectrum on a centered 64x64 interior crop
    _, h, w = resid.shape
    side = min(64, h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop_r = resid[:, y0 : y0 + side, x0 : x0 + side].astype(np.float64)
    crop_r = crop_r - crop_r.mean(axis=(-2, -1), keepdims=True)
    psd_amp = np.sqrt(np.mean(np.abs(np.fft.rfft2(crop_r, axes=(-2, -1))) ** 2, axis=0)).astype(np.float32)

    return AcquisitionTransferModel(
        stage=stage,
        source_scroll=scroll,
        source_segment=segment,
        src_pitch_um=float(src_pitch_um),
        dst_pitch_um=float(dst_pitch_um),
        kernel_shape_zyx=tuple(int(v) for v in kernel_shape_zyx),
        kernel_weights=weights,
        bias=bias,
        residual_noise_std=float(np.std(resid[mask])),
        residual_psd_2d=psd_amp,
        fit_r2=float(r2),
    )


def apply_acquisition_transfer(
    hi_res_resampled: np.ndarray,
    model: AcquisitionTransferModel,
    *,
    add_colored_noise: bool = True,
    seed: int = 0,
    clip_range: tuple[float, float] = (0.0, 255.0),
) -> np.ndarray:
    """Apply fitted 3D PSF + empirical colored residual noise to a resampled donor slab."""
    x_vol = np.asarray(hi_res_resampled, dtype=np.float32)
    out = ndimage.correlate(x_vol, model.kernel_weights, mode="nearest") + float(model.bias)
    if add_colored_noise and model.residual_noise_std > 0.0:
        rng = np.random.default_rng(int(seed))
        z_dim, h, w = out.shape
        # Resize empirical amplitude template to target rfft2 shape if needed
        target_f_shape = (h, w // 2 + 1)
        if model.residual_psd_2d.shape == target_f_shape:
            amp = model.residual_psd_2d.astype(np.float64)
        else:
            zh = target_f_shape[0] / float(model.residual_psd_2d.shape[0])
            zw = target_f_shape[1] / float(model.residual_psd_2d.shape[1])
            amp = ndimage.zoom(model.residual_psd_2d.astype(np.float64), (zh, zw), order=1)
        noise_slices = []
        for _ in range(z_dim):
            wn_f = np.fft.rfft2(rng.standard_normal((h, w)))
            phase = wn_f / np.maximum(np.abs(wn_f), 1e-12)
            ns = np.fft.irfft2(amp * phase, s=(h, w))
            std = float(ns.std())
            if std > 1e-8:
                ns = ns * (model.residual_noise_std / std)
            noise_slices.append(ns.astype(np.float32))
        out = out + np.stack(noise_slices, axis=0)
    return np.clip(out, float(clip_range[0]), float(clip_range[1])).astype(np.float32)
