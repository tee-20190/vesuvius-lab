"""Empirically constrained CT acquisition transfer (2.4 um -> 9 um) without ink-label or off-mask leakage.

Reconciled with Soul (GPT-6 Pro §1B/§5) and Astra's Phase 1 + CPU preflight audits:
- Requires positive exact asset & stage admission via ``assert_asset_admitted`` against an
  Ed25519-verified, independently pinned signed ledger before ANY real-data fitting (synthetic
  fixtures remain unrestricted only when explicitly invoked with exact boolean ``synthetic=True``).
- Enforces full admitted 3D kernel neighborhoods AND fully admitted contiguous residual noise
  patches so altering masked-out voxels in ``hi_res_resampled`` OR ``target_native`` produces
  bit-identical PSF weights, bias, R^2, noise std, and noise PSD.
- Uses ZERO ink labels during fitting (unlabeled registered CT material only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from .relief3d_physics import (
    VerifiedCorpusLedger,
    assert_asset_admitted,
    require_strict_bool,
)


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
    admitted_fit_voxels: int = 0
    noise_patch_shape_zhw: tuple[int, int, int] = (0, 0, 0)
    synthetic: bool = False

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
            "admitted_fit_voxels": int(self.admitted_fit_voxels),
            "noise_patch_shape_zhw": list(self.noise_patch_shape_zhw),
            "synthetic": bool(self.synthetic),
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
    sigma = 0.45 * ratio
    filtered = ndimage.gaussian_filter(arr, sigma=(sigma, sigma, sigma), mode="nearest")
    zoom_fac = 1.0 / ratio
    return ndimage.zoom(filtered, zoom=(zoom_fac, zoom_fac, zoom_fac), order=1).astype(np.float32)


def _full_kernel_admitted_mask(mask: np.ndarray, kshape: tuple[int, int, int]) -> np.ndarray:
    """Return boolean mask of voxels whose ENTIRE 3D kernel neighborhood lies inside ``mask`` and volume bounds."""
    struct = np.ones(kshape, dtype=bool)
    # border_value=0 ensures out-of-bounds kernel taps can never enter the fit or noise patch.
    return ndimage.binary_erosion(np.asarray(mask, dtype=bool), structure=struct, border_value=0)


def _extract_full_kernel_windows(
    vol: np.ndarray, kshape: tuple[int, int, int], full_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Extract flattened 3D kernel neighborhoods strictly where every tap lies inside the admitted mask."""
    kz, ky, kx = kshape
    rz, ry, rx = kz // 2, ky // 2, kx // 2
    zz, yy, xx = np.nonzero(full_mask)
    if zz.size == 0:
        raise ValueError("No fully admitted 3D kernel neighborhoods available for PSF fitting")
    cols = []
    for dz in range(-rz, rz + 1):
        for dy in range(-ry, ry + 1):
            for dx in range(-rx, rx + 1):
                cols.append(vol[zz + dz, yy + dy, xx + dx])
    x_mat = np.stack(cols, axis=1).astype(np.float64)
    return x_mat, np.stack([zz, yy, xx], axis=1)


def _largest_all_true_square(mask_2d: np.ndarray, *, max_side: int = 64) -> tuple[int, int, int]:
    """Return ``(side, y0, x0)`` of the largest all-True square in ``mask_2d`` (deterministic tie-break)."""
    h, w = mask_2d.shape
    dp = np.zeros((h, w), dtype=np.int32)
    best_side = 0
    best_y1 = -1
    best_x1 = -1
    for y in range(h):
        row = mask_2d[y]
        for x in range(w):
            if not row[x]:
                continue
            if y == 0 or x == 0:
                val = 1
            else:
                val = 1 + min(int(dp[y - 1, x]), int(dp[y, x - 1]), int(dp[y - 1, x - 1]))
            dp[y, x] = val
            if val > best_side:
                best_side = val
                best_y1 = y
                best_x1 = x
    if best_side == 0:
        return 0, 0, 0
    side = min(best_side, int(max_side))
    y0 = best_y1 - best_side + 1 + (best_side - side) // 2
    x0 = best_x1 - best_side + 1 + (best_side - side) // 2
    return side, y0, x0


def _extract_admitted_noise_patches(
    resid_valid: np.ndarray,
    full_kernel_mask: np.ndarray,
    *,
    min_psd_side: int = 4,
    max_psd_side: int = 64,
) -> np.ndarray:
    """Extract contiguous 2D residual patches whose pixels are 100% inside ``full_kernel_mask``."""
    active_z = [z for z in range(full_kernel_mask.shape[0]) if bool(full_kernel_mask[z].any())]
    if not active_z:
        raise ValueError("No fully admitted Z slices available for residual noise PSD estimation")

    # Prefer a shared spatial square valid across all active Z slices.
    common_2d = np.all(full_kernel_mask[active_z], axis=0)
    side, y0, x0 = _largest_all_true_square(common_2d, max_side=max_psd_side)
    if side >= int(min_psd_side):
        crop = resid_valid[active_z, y0 : y0 + side, x0 : x0 + side]
        if not np.isfinite(crop).all():
            raise ValueError("Non-finite residual detected inside admitted common noise patch")
        return crop

    # Fallback: pick maximal all-True square per Z slice among slices achieving the maximum side >= min_psd_side.
    per_slice = []
    for z in active_z:
        s_z, y_z, x_z = _largest_all_true_square(full_kernel_mask[z], max_side=max_psd_side)
        if s_z >= int(min_psd_side):
            per_slice.append((s_z, z, y_z, x_z))
    if not per_slice:
        raise ValueError(
            f"No fully admitted contiguous noise patch (>= {min_psd_side}x{min_psd_side}) "
            f"available inside full-kernel admitted mask."
        )
    target_side = max(item[0] for item in per_slice)
    patches = []
    for s_z, z, y_z, x_z in per_slice:
        if s_z == target_side:
            patch = resid_valid[z, y_z : y_z + target_side, x_z : x_z + target_side]
            if not np.isfinite(patch).all():
                raise ValueError("Non-finite residual detected inside admitted per-slice noise patch")
            patches.append(patch)
    return np.stack(patches, axis=0)


def fit_acquisition_transfer(
    hi_res_resampled: np.ndarray,
    target_native: np.ndarray,
    *,
    scroll: str,
    stage: str = "A",
    segment: str | None = None,
    asset_id: str | None = None,
    volume: str | None = None,
    mode: str = "registered",
    verified_ledger: VerifiedCorpusLedger | None = None,
    synthetic: bool = False,
    src_pitch_um: float = 2.399,
    dst_pitch_um: float = 9.362,
    valid_mask: np.ndarray | None = None,
    kernel_shape_zyx: tuple[int, int, int] = (5, 3, 3),
    ridge_alpha: float = 1e-2,
    max_fit_voxels: int = 120_000,
    min_psd_side: int = 4,
    max_psd_side: int = 64,
    seed: int = 20261125,
) -> AcquisitionTransferModel:
    """Fit a 3D ridge PSF + empirical colored-noise residual strictly on admitted unlabeled CT.

    - Real data (``synthetic=False``, the default) MUST pass ``assert_asset_admitted`` against an
      independently pinned Ed25519-verified ledger BEFORE touching any voxel.
    - Purely synthetic fixtures remain unrestricted when ``synthetic=True`` (strict boolean).
    - Every fitted weight, R^2, noise std, and 2D noise PSD depends ONLY on voxels whose entire
      3D kernel neighborhood lies inside ``valid_mask`` (bit-invariant to all off-mask voxels).
    """
    is_synth = require_strict_bool(synthetic, field_name="synthetic")
    if not is_synth:
        resolved_asset_id = asset_id if (isinstance(asset_id, str) and asset_id.strip()) else (segment or "")
        assert_asset_admitted(
            verified_ledger,
            scroll=scroll,
            stage=stage,
            asset_id=resolved_asset_id,
            segment=segment,
            volume=volume,
            mode=mode,
        )

    x_vol = np.asarray(hi_res_resampled, dtype=np.float64)
    y_vol = np.asarray(target_native, dtype=np.float64)
    if x_vol.shape != y_vol.shape or x_vol.ndim != 3:
        raise ValueError(f"Expected matched 3D shapes [Z, H, W], got {x_vol.shape} vs {y_vol.shape}")
    if any(k % 2 == 0 or k < 1 for k in kernel_shape_zyx):
        raise ValueError(f"kernel_shape_zyx must be positive odd integers, got {kernel_shape_zyx}")

    mask = np.ones(x_vol.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if mask.ndim == 2:
        if mask.shape != x_vol.shape[1:]:
            raise ValueError(f"2D valid_mask shape {mask.shape} does not match spatial shape {x_vol.shape[1:]}")
        mask = np.broadcast_to(mask[None, :, :], x_vol.shape).copy()
    elif mask.shape != x_vol.shape:
        raise ValueError(f"3D valid_mask shape {mask.shape} does not match volume shape {x_vol.shape}")

    full_kernel_mask = _full_kernel_admitted_mask(mask, kernel_shape_zyx)
    x_mat, idx = _extract_full_kernel_windows(x_vol, kernel_shape_zyx, full_kernel_mask)
    y_vec = y_vol[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float64)
    if not (np.isfinite(x_mat).all() and np.isfinite(y_vec).all()):
        raise ValueError("Non-finite values encountered inside admitted full-kernel mask")

    if len(y_vec) > max_fit_voxels:
        rng = np.random.default_rng(int(seed))
        sel = rng.choice(len(y_vec), size=int(max_fit_voxels), replace=False)
        x_fit, y_fit = x_mat[sel], y_vec[sel]
    else:
        x_fit, y_fit = x_mat, y_vec

    # Ridge regression with unpenalized intercept (fitted strictly on full-kernel admitted neighborhoods)
    ones = np.ones((len(y_fit), 1), dtype=np.float64)
    design = np.hstack([x_fit, ones])
    reg = np.eye(design.shape[1], dtype=np.float64) * float(ridge_alpha) * len(y_fit)
    reg[-1, -1] = 0.0
    params = np.linalg.solve(design.T @ design + reg, design.T @ y_fit)
    weights_f64 = params[:-1]
    weights = weights_f64.reshape(kernel_shape_zyx).astype(np.float32)
    bias = float(params[-1])

    # Evaluate predictions & residuals STRICTLY from admitted full-kernel rows (zero off-mask reads!)
    pred_valid = x_mat @ weights.astype(np.float64).ravel() + bias
    resid_vec = y_vec - pred_valid
    ss_res = float(np.sum(resid_vec ** 2))
    ss_tot = float(np.sum((y_vec - float(np.mean(y_vec))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    resid_std = float(np.std(resid_vec))

    resid_valid = np.full(x_vol.shape, np.nan, dtype=np.float64)
    resid_valid[idx[:, 0], idx[:, 1], idx[:, 2]] = resid_vec
    crop_r = _extract_admitted_noise_patches(
        resid_valid,
        full_kernel_mask,
        min_psd_side=min_psd_side,
        max_psd_side=max_psd_side,
    )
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
        residual_noise_std=resid_std,
        residual_psd_2d=psd_amp,
        fit_r2=float(r2),
        admitted_fit_voxels=len(y_vec),
        noise_patch_shape_zhw=tuple(int(v) for v in crop_r.shape),
        synthetic=is_synth,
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
