"""First-principles CT physics, single-pass geometric augmentation, and audit harnesses for Relief3D.

Pure NumPy/SciPy (zero PyTorch dependency so CPU tests run cleanly without CUDA wheels on C:).
Implements the physics and experimental safeguards reconciled from:
- Direct PHerc0139 w040 CT micro-physics (even AUC 0.607 & odd roughness AUC 0.591, 16x filter-scale spread).
- Astra's Phase 1 quarantine & synthetic counterexample audit (PHerc0841/1447/prize exclusion, IAAFT).
- Soul's (GPT-6 Pro) first-principles review (single-pass sampling, filter-specific noise floors,
  dual-face transformation consistency, neighboring-wrap ablation, context-intervention audit).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from . import prizes

_SCROLL_RE = re.compile(r"pherc[\s._-]*(paris[\s._-]*)?0*(\d+)([a-z]\d?)?(?![a-z0-9])", re.IGNORECASE)

# Scrolls that may NEVER enter Relief3D training (Stage A or Stage B).
PERMANENTLY_PROTECTED_SCROLLS: frozenset[str] = frozenset(
    {
        "PHerc1447",   # Strictly sealed Grand Prize holdout
        "PHerc0841",   # One-shot frozen quantitative benchmark holdout
        "PHerc0343",   # Claimed First Letters OOD anchor
        "PHerc0343P",  # Detached fragment of PHerc0343 (quarantined to keep 0343 zero-shot)
        "PHerc0211",   # Claimed First Letters OOD anchor (Grand Prize eligible)
        "PHerc0306B",  # Claimed First Letters OOD anchor
        "PHerc0846A",  # Awarded First Letters OOD control
        "PHerc0846B",  # Awarded First Letters OOD control
        *prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES.keys(),
        *prizes.GRAND_PRIZE_ELIGIBLE_VOLUMES.keys(),
    }
)

# Whole physical scrolls held out during Stage A ablations (only eligible in separately versioned Stage B refit).
STAGE_A_DEV_HOLDOUT_SCROLLS: frozenset[str] = frozenset({"PHerc0009B", "PHerc0814"})
STAGE_A_STRESS_SEGMENTS: frozenset[tuple[str, str]] = frozenset({("139", "w040"), ("139", "20250831000000")})


class TrainingGuardError(ValueError):
    """Raised when a protected, sealed, or Stage-A held-out scroll attempts to enter training."""


def normalize_scroll_key(name: str) -> str:
    """Canonical scroll key without zero-padding or punctuation: PHerc0841 -> '841'."""
    match = _SCROLL_RE.search(str(name))
    if match is None:
        raise TrainingGuardError(f"Unrecognized scroll identifier (default deny): {name!r}")
    prefix = "PARIS" if match.group(1) else ""
    suffix = (match.group(3) or "").upper()
    return f"{prefix}{int(match.group(2))}{suffix}"


_PROTECTED_KEYS: frozenset[str] = frozenset(normalize_scroll_key(s) for s in PERMANENTLY_PROTECTED_SCROLLS)
_STAGE_A_DEV_KEYS: frozenset[str] = frozenset(normalize_scroll_key(s) for s in STAGE_A_DEV_HOLDOUT_SCROLLS)


def assert_scroll_allowed_for_training(
    scroll: str,
    *,
    stage: str = "A",
    segment: str | None = None,
) -> None:
    """Enforce zero-leakage quarantine before any training sample or preprocessing fit."""
    if stage not in ("A", "B"):
        raise TrainingGuardError(f"stage must be 'A' or 'B', got {stage!r}")
    key = normalize_scroll_key(scroll)
    if key in _PROTECTED_KEYS:
        raise TrainingGuardError(
            f"Scroll {scroll!r} (key={key}) is permanently protected/sealed/prize-eligible and refused for training."
        )
    if stage == "A":
        if key in _STAGE_A_DEV_KEYS:
            raise TrainingGuardError(
                f"Scroll {scroll!r} is a Stage A held-out dev scroll; excluded from training and transfer fitting."
            )
        if segment is not None:
            seg_low = str(segment).lower()
            for s_key, marker in STAGE_A_STRESS_SEGMENTS:
                if key == s_key and marker in seg_low:
                    raise TrainingGuardError(
                        f"Segment {segment!r} on {scroll!r} is reserved for w040 stress diagnostics in Stage A."
                    )


# ------------------------------------------------------------------------------------------
# Empirically anchored physical feature basis (filter-specific noise floors)
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicalNormConfig:
    """Filter-specific noise floors calibrated on PHerc0139 w040 (raw=48.9, Dn=17.2, Dnn=14.0)."""

    raw_sigma_floor: float = 15.0
    dn_sigma_floor: float = 6.0
    dnn_sigma_floor: float = 5.0
    smooth_sigma_z: float = 0.8
    smooth_sigma_xy: float = 1.0
    support_center: float = 40.0
    support_width: float = 18.0
    clip_sigma: float = 5.0


def robust_floor_normalize(
    field: np.ndarray,
    *,
    sigma_floor: float,
    valid: np.ndarray | None = None,
    clip_sigma: float = 5.0,
) -> np.ndarray:
    """Normalize a 3D field with an explicit noise floor so air voids cannot explode."""
    arr = np.asarray(field, dtype=np.float32)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        if mask.ndim == 2:
            sample = arr[:, mask]
        else:
            sample = arr[mask]
    else:
        sample = arr
    if sample.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    med = float(np.median(sample))
    mad_sigma = float(1.4826 * np.median(np.abs(sample - med)))
    scale = max(mad_sigma, float(sigma_floor))
    out = (arr - med) / scale
    if clip_sigma > 0:
        np.clip(out, -float(clip_sigma), float(clip_sigma), out=out)
    return out.astype(np.float32, copy=False)


def build_physical_channels(
    stack: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    include_derivatives: bool = False,
    norm: PhysicalNormConfig = PhysicalNormConfig(),
) -> np.ndarray:
    """Convert uint8/float32 CT slab [Z, H, W] into physical input channels [C, Z, H, W].

    Always preserves raw floor-normalized intensity and soft interface support.
    When ``include_derivatives=True`` (ablation E3), appends smoothed signed normal
    derivatives ``D_n`` and ``D_nn`` with filter-specific noise floors (Soul §1C).
    """
    arr = np.asarray(stack, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT slab [Z, H, W], got shape {arr.shape}")
    raw_ch = robust_floor_normalize(
        arr, sigma_floor=norm.raw_sigma_floor, valid=valid, clip_sigma=norm.clip_sigma
    )
    # Soft interface/material proximity in [0, 1]; never hard-clips air-side ink fringes.
    support_ch = 1.0 / (1.0 + np.exp(-(arr - norm.support_center) / max(norm.support_width, 1e-3)))
    if valid is not None:
        v2d = np.asarray(valid, dtype=bool)
        raw_ch = np.where(v2d[None, :, :], raw_ch, 0.0)
        support_ch = np.where(v2d[None, :, :], support_ch, 0.0)
    channels = [raw_ch.astype(np.float32), support_ch.astype(np.float32)]

    if include_derivatives:
        sm = ndimage.gaussian_filter(
            arr, sigma=(norm.smooth_sigma_z, norm.smooth_sigma_xy, norm.smooth_sigma_xy), mode="nearest"
        )
        dn = np.gradient(sm, axis=0)
        dnn = np.gradient(dn, axis=0)
        dn_ch = robust_floor_normalize(
            dn, sigma_floor=norm.dn_sigma_floor, valid=valid, clip_sigma=norm.clip_sigma
        )
        dnn_ch = robust_floor_normalize(
            dnn, sigma_floor=norm.dnn_sigma_floor, valid=valid, clip_sigma=norm.clip_sigma
        )
        if valid is not None:
            v2d = np.asarray(valid, dtype=bool)
            dn_ch = np.where(v2d[None, :, :], dn_ch, 0.0)
            dnn_ch = np.where(v2d[None, :, :], dnn_ch, 0.0)
        channels.extend([dn_ch.astype(np.float32), dnn_ch.astype(np.float32)])

    return np.stack(channels, axis=0)


# ------------------------------------------------------------------------------------------
# Single-pass composed 3D geometric sampler (rotation + shear + scale + smooth Z drift)
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GeometricPerturbationSpec:
    """Parameters of a single-pass composed extraction transform."""

    angle_deg: float = 0.0
    shear_deg: float = 0.0
    scale_y: float = 1.0
    scale_x: float = 1.0
    shift_y: float = 0.0
    shift_x: float = 0.0
    z_shift_global: float = 0.0
    z_warp_grid: np.ndarray | None = None  # Low-freq smooth control grid, e.g. (4, 4), in voxels
    order: int = 1


def smooth_z_drift_field(
    shape_hw: tuple[int, int],
    *,
    z_shift_global: float = 0.0,
    z_warp_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Build a smooth 2D normal-drift field d(u, v) in voxels (substrate drift, not crust noise)."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    field = np.full((h, w), float(z_shift_global), dtype=np.float32)
    if z_warp_grid is not None:
        grid = np.asarray(z_warp_grid, dtype=np.float32)
        if grid.ndim != 2 or min(grid.shape) < 2:
            raise ValueError(f"z_warp_grid must be 2D with shape >= (2, 2), got {grid.shape}")
        zoom_y = (h - 1) / float(grid.shape[0] - 1) if h > 1 else 1.0
        zoom_x = (w - 1) / float(grid.shape[1] - 1) if w > 1 else 1.0
        # Evaluate smooth bicubic surface over [0, gh-1] x [0, gw-1]
        gy = np.linspace(0.0, grid.shape[0] - 1, h, dtype=np.float32)
        gx = np.linspace(0.0, grid.shape[1] - 1, w, dtype=np.float32)
        yy, xx = np.meshgrid(gy, gx, indexing="ij")
        del zoom_y, zoom_x
        field = field + ndimage.map_coordinates(grid, [yy, xx], order=3, mode="nearest").astype(np.float32)
    return field


def sample_single_pass_patch(
    slab: np.ndarray,
    *,
    out_shape_zhw: tuple[int, int, int],
    center_yx: tuple[float, float] | None = None,
    spec: GeometricPerturbationSpec = GeometricPerturbationSpec(),
    ink: np.ndarray | None = None,
    supervision: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    base_delta_z: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract a 3D training/eval patch in ONE composed lookup (zero cascaded resampling blur).

    For sampling shift ``d(u, v)`` where ``X_d(u, v, z) = X(u', v', z + d(u, v))``, the signed
    physical interface offset obeys exact equivariance ``delta_z_out = delta_z_in - d(u, v)``
    (Soul §3E). Voxels whose source coordinates fall outside ``slab`` or ``valid`` are marked
    invalid in ``out_valid`` rather than silently treated as valid papyrus.
    """
    vol = np.asarray(slab, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D slab [Z, H, W], got {vol.shape}")
    in_z, in_h, in_w = vol.shape
    out_z, out_h, out_w = (int(v) for v in out_shape_zhw)
    if out_z > in_z:
        raise ValueError(f"Requested output depth {out_z} exceeds source halo depth {in_z}")

    cy_in, cx_in = (
        ((in_h - 1) / 2.0, (in_w - 1) / 2.0) if center_yx is None else (float(center_yx[0]), float(center_yx[1]))
    )
    cy_out, cx_out = (out_h - 1) / 2.0, (out_w - 1) / 2.0

    # Target -> source 2D inverse affine around patch center
    rad = math.radians(float(spec.angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    shear = np.array([[1.0, 0.0], [math.tan(math.radians(float(spec.shear_deg))), 1.0]], dtype=np.float64)
    scale = np.array([[float(spec.scale_y), 0.0], [0.0, float(spec.scale_x)]], dtype=np.float64)
    fwd_mat = rot @ shear @ scale
    inv_mat = np.linalg.inv(fwd_mat)

    oy = np.arange(out_h, dtype=np.float64) - cy_out
    ox = np.arange(out_w, dtype=np.float64) - cx_out
    yy, xx = np.meshgrid(oy, ox, indexing="ij")
    src_y = inv_mat[0, 0] * yy + inv_mat[0, 1] * xx + cy_in + float(spec.shift_y)
    src_x = inv_mat[1, 0] * yy + inv_mat[1, 1] * xx + cx_in + float(spec.shift_x)

    # Smooth Z drift d(u, v)
    drift_z = smooth_z_drift_field((out_h, out_w), z_shift_global=spec.z_shift_global, z_warp_grid=spec.z_warp_grid)
    z_center_in = (in_z - 1) / 2.0
    z_rel_out = np.arange(out_z, dtype=np.float64) - (out_z - 1) / 2.0
    src_z = z_center_in + z_rel_out[:, None, None] + drift_z[None, :, :]

    # Strict geometric bounds check (never silently pad outside Z halo or XY bounds)
    in_bounds_xy = (src_y >= 0.0) & (src_y <= in_h - 1.0) & (src_x >= 0.0) & (src_x <= in_w - 1.0)
    in_bounds_z = (src_z[0] >= 0.0) & (src_z[-1] <= in_z - 1.0)
    out_valid = in_bounds_xy & in_bounds_z

    if valid is not None:
        v_src = np.asarray(valid, dtype=np.float32)
        v_samp = ndimage.map_coordinates(v_src, [src_y, src_x], order=1, mode="constant", cval=0.0)
        out_valid &= v_samp >= 0.999

    coords_3d = np.array(
        [
            src_z,
            np.broadcast_to(src_y[None, :, :], (out_z, out_h, out_w)),
            np.broadcast_to(src_x[None, :, :], (out_z, out_h, out_w)),
        ],
        dtype=np.float64,
    )
    warped_vol = ndimage.map_coordinates(vol, coords_3d, order=int(spec.order), mode="constant", cval=0.0).astype(
        np.float32
    )
    warped_vol[:, ~out_valid] = 0.0

    # Exact delta_z equivariance: delta_z_d = delta_z_in - d(u, v)
    if base_delta_z is None:
        dz_in_warped = np.zeros((out_h, out_w), dtype=np.float32)
    else:
        dz_in_warped = ndimage.map_coordinates(
            np.asarray(base_delta_z, dtype=np.float32), [src_y, src_x], order=1, mode="nearest"
        ).astype(np.float32)
    delta_z_target = (dz_in_warped - drift_z).astype(np.float32)

    result: dict[str, Any] = {
        "slab": warped_vol,
        "valid": out_valid,
        "delta_z": delta_z_target,
        "drift_z": drift_z,
        "jacobian_inv": inv_mat.astype(np.float32),
    }
    if ink is not None:
        ink_arr = np.asarray(ink, dtype=np.float32)
        if ink_arr.shape != (in_h, in_w):
            raise ValueError(f"Expected 2D ink mask of shape {(in_h, in_w)}, got {ink_arr.shape}")
        ink_w = ndimage.map_coordinates(ink_arr, [src_y, src_x], order=0, mode="constant", cval=0.0)
        result["ink"] = (ink_w > 0.5) & out_valid
    if supervision is not None:
        sup_arr = np.asarray(supervision, dtype=np.float32)
        if sup_arr.shape != (in_h, in_w):
            raise ValueError(f"Expected 2D supervision mask of shape {(in_h, in_w)}, got {sup_arr.shape}")
        sup_w = ndimage.map_coordinates(sup_arr, [src_y, src_x], order=0, mode="constant", cval=0.0)
        result["supervision"] = (sup_w > 0.5) & out_valid
    return result


# ------------------------------------------------------------------------------------------
# Transformation-consistent dual-face reversal (Soul §2A — NO blanket rev -> 0!)
# ------------------------------------------------------------------------------------------


def reverse_depth_consistent(
    slab: np.ndarray,
    *,
    delta_z: np.ndarray,
    ink_front: np.ndarray,
    sup_front: np.ndarray,
    ink_back: np.ndarray | None = None,
    sup_back: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Depth-reversal transform ``(RX)(u, v, z) = X(u, v, -z)`` preserving physical semantics.

    Swaps front/back face labels and negates ``delta_z`` rather than assigning blanket ``y = 0``
    to the reversed stack. Unknown opposite-face pixels stay masked (``sup = False``).
    """
    h, w = ink_front.shape
    ib = np.zeros((h, w), dtype=bool) if ink_back is None else np.asarray(ink_back, dtype=bool).copy()
    sb = np.zeros((h, w), dtype=bool) if sup_back is None else np.asarray(sup_back, dtype=bool).copy()
    return {
        "slab": np.ascontiguousarray(slab[::-1]),
        "delta_z": -np.asarray(delta_z, dtype=np.float32),
        "ink_front": ib,
        "sup_front": sb,
        "ink_back": np.asarray(ink_front, dtype=bool).copy(),
        "sup_back": np.asarray(sup_front, dtype=bool).copy(),
    }


# ------------------------------------------------------------------------------------------
# Evaluation-only diagnostics: Multivariate Common-Phase IAAFT, Wrap Ablation, Context Swap
# ------------------------------------------------------------------------------------------


def multivariate_common_phase_iaaft(
    slab: np.ndarray,
    *,
    seed: int,
    iterations: int = 10,
) -> tuple[np.ndarray, dict[str, float]]:
    """Stationary interior multivariate common-phase IAAFT surrogate (EVALUATION ONLY).

    Applies one Hermitian-symmetric random phase increment ``F'_z(k) = F_z(k) exp(i phi(k))``
    shared across all Z slices, then alternates per-slice exact rank-matching with common-phase
    spectral projection. Preserves exact per-Z marginal histograms (zero_share, median, MAD,
    p01, p99) and cross-depth phase relationships while destroying coherent letter geometry.
    """
    vol = np.asarray(slab, dtype=np.float64)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D slab [Z, H, W], got {vol.shape}")
    z_dim, h, w = vol.shape
    rng = np.random.default_rng(int(seed))
    noise_f = np.fft.rfft2(rng.standard_normal((h, w)))
    u = noise_f / np.maximum(np.abs(noise_f), 1e-12)
    u[0, 0] = 1.0 + 0.0j
    if h % 2 == 0:
        u[h // 2, 0] = 1.0 + 0.0j
    if w % 2 == 0:
        u[0, w // 2] = 1.0 + 0.0j
    if h % 2 == 0 and w % 2 == 0:
        u[h // 2, w // 2] = 1.0 + 0.0j

    orig_f = np.fft.rfft2(vol, axes=(-2, -1))
    sur = np.fft.irfft2(orig_f * u[None, :, :], s=(h, w), axes=(-2, -1))

    sorted_vals = np.sort(vol.reshape(z_dim, -1), axis=1)
    row_idx = np.arange(z_dim)[:, None]
    for _ in range(max(int(iterations), 0)):
        flat = sur.reshape(z_dim, -1)
        order = np.argsort(flat, axis=1, kind="stable")
        matched = np.empty_like(flat)
        matched[row_idx, order] = sorted_vals
        sur_m = matched.reshape(z_dim, h, w)
        fm = np.fft.rfft2(sur_m, axes=(-2, -1))
        cross = np.sum(np.conj(orig_f) * fm, axis=0)
        u_proj = cross / np.maximum(np.abs(cross), 1e-12)
        u_proj[0, 0] = 1.0 + 0.0j
        if h % 2 == 0:
            u_proj[h // 2, 0] = np.sign(u_proj[h // 2, 0].real) or 1.0
        if w % 2 == 0:
            u_proj[0, w // 2] = np.sign(u_proj[0, w // 2].real) or 1.0
        if h % 2 == 0 and w % 2 == 0:
            u_proj[h // 2, w // 2] = np.sign(u_proj[h // 2, w // 2].real) or 1.0
        sur = np.fft.irfft2(orig_f * u_proj[None, :, :], s=(h, w), axes=(-2, -1))

    if iterations > 0:
        flat = sur.reshape(z_dim, -1)
        order = np.argsort(flat, axis=1, kind="stable")
        matched = np.empty_like(flat)
        matched[row_idx, order] = sorted_vals
        sur = matched.reshape(z_dim, h, w)

    sur_f = np.abs(np.fft.rfft2(sur, axes=(-2, -1)))
    orig_mag = np.abs(orig_f)
    rel_amp_err = float(np.linalg.norm(sur_f - orig_mag) / max(float(np.linalg.norm(orig_mag)), 1e-12))
    corr_mid = float(np.corrcoef(vol[z_dim // 2].ravel(), sur[z_dim // 2].ravel())[0, 1]) if vol.std() > 0 else 0.0
    out = sur.astype(np.float32)
    return out, {
        "rel_amplitude_error": round(rel_amp_err, 6),
        "mid_slice_pearson_r": round(corr_mid, 6),
        "zero_share_orig": round(float(np.mean(vol == 0)), 6),
        "zero_share_surrogate": round(float(np.mean(out == 0)), 6),
        "neg_share_surrogate": round(float(np.mean(out < 0)), 6),
    }


def ablate_neighbor_wraps(
    slab: np.ndarray,
    *,
    keep_half_width: int = 4,
    mode: str = "roll_xy",
    seed: int = 0,
) -> np.ndarray:
    """Hold central target-sheet planes ``[zc - w, zc + w]`` bit-exact while perturbing outer wraps.

    Used to test Soul's neighboring-wrap association audit (§5): a detector whose center-sheet
    prediction shifts strongly under outer-wrap perturbation is leaking adjacent-wrap ink.
    """
    arr = np.asarray(slab).copy()
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D slab [Z, H, W], got {arr.shape}")
    z_dim, h, w = arr.shape
    zc = z_dim // 2
    lo, hi = max(0, zc - int(keep_half_width)), min(z_dim - 1, zc + int(keep_half_width))
    rng = np.random.default_rng(int(seed))
    dy = int(rng.integers(max(1, h // 4), max(2, 3 * h // 4)))
    dx = int(rng.integers(max(1, w // 4), max(2, 3 * w // 4)))
    for z in range(z_dim):
        if lo <= z <= hi:
            continue
        if mode == "roll_xy":
            arr[z] = np.roll(np.roll(arr[z], dy, axis=0), dx, axis=1)
        elif mode == "slice_median":
            arr[z] = np.median(arr[z])
        else:
            raise ValueError(f"Unknown wrap ablation mode: {mode!r}")
    return arr


def context_intervention_patch(
    target_slab: np.ndarray,
    exterior_slab: np.ndarray,
    *,
    center_box_px: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold central ``center_box_px`` CT evidence bit-exact while swapping distant context.

    Returns ``(mixed_slab, center_mask)`` for auditing contextual letter hallucination (Soul §2F/§4D).
    """
    a = np.asarray(target_slab)
    b = np.asarray(exterior_slab)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Expected equal 3D shapes, got {a.shape} vs {b.shape}")
    _, h, w = a.shape
    box = min(int(center_box_px), h, w)
    y0, x0 = (h - box) // 2, (w - box) // 2
    mask = np.zeros((h, w), dtype=bool)
    mask[y0 : y0 + box, x0 : x0 + box] = True
    mixed = b.copy()
    mixed[:, mask] = a[:, mask]
    return mixed, mask


# ------------------------------------------------------------------------------------------
# Conservative 3D continuous-surface + context-envelope clearance check (Astra Blocker #2)
# ------------------------------------------------------------------------------------------


def conservative_context_clearance(
    candidate_pts_xyz: np.ndarray,
    protected_pts_xyz: np.ndarray,
    *,
    max_quad_half_diag_vox: float = 15.0,
    context_radius_vox: float = 275.0,
    z_halo_vox: float = 15.0,
    registration_uncertainty_vox: float = 30.0,
) -> dict[str, Any]:
    """Conservative 3D envelope clearance between a candidate donor mesh and a protected surface.

    Distinguishes a simple nearest-node exclusion screen from conservative continuous-surface
    clearance that accounts for quad interpolation span, rotated input context radius
    (e.g., 384 px tile -> ~272 vox diagonal half-width), Z-halo depth, and cross-scan
    registration uncertainty (e.g., 30 native px per Reader-v2 alignment tolerance).
    """
    from scipy.spatial import cKDTree

    cand = np.asarray(candidate_pts_xyz, dtype=np.float32).reshape(-1, 3)
    prot = np.asarray(protected_pts_xyz, dtype=np.float32).reshape(-1, 3)
    if cand.size == 0 or prot.size == 0:
        raise ValueError("Candidate and protected point sets must be non-empty")

    required_margin = float(
        2.0 * max_quad_half_diag_vox + context_radius_vox + z_halo_vox + registration_uncertainty_vox
    )
    tree = cKDTree(prot)
    dists, _ = tree.query(cand, k=1, workers=-1)
    min_d = float(dists.min())
    return {
        "min_node_distance_vox": round(min_d, 3),
        "p05_node_distance_vox": round(float(np.percentile(dists, 5)), 3),
        "required_conservative_margin_vox": round(required_margin, 3),
        "share_within_conservative_margin": round(float((dists <= required_margin).mean()), 6),
        "conservative_envelope_clear": bool(min_d > required_margin),
        "components_vox": {
            "two_sided_quad_half_diag": round(2.0 * max_quad_half_diag_vox, 3),
            "context_radius": round(float(context_radius_vox), 3),
            "z_halo": round(float(z_halo_vox), 3),
            "registration_uncertainty": round(float(registration_uncertainty_vox), 3),
        },
    }

