"""Deterministic parity-safe 3D physics channels for raw CT cubes (zero ML, zero torch).

Implements key deterministic operators from PHYSICS_3D_CHANNELS_SPEC.md:
1. Certainty-masked Gaussian jets (mode='nearest' / normalized convolution — NEVER reflect
   padding, which manufactures even symmetry at cube faces).
2. Closed-form Smith (1961) 3x3 symmetric structure-tensor eigensolver returning sheet normal n,
   planarity c_p = (lambda_1 - lambda_2) / lambda_1, and crossing angle alpha_hat.
3. Prefiltered cubic B-spline ray sampling (order=3, prefilter=True) for blur- and
   phase-contrast-invariant areal mass m0 and sub-surface shift-invariant odd operator
   Q_tilde = sigma_o * (L2 * L3 - L1 * L4) / (L2^2 + eps).
4. Analytic 1D/3D phantom test proving cubic B-spline suppresses trilinear interpolation's
   spurious ~1% odd parity artifact by >10x.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage


def normalize_ct_cube(ct_zyx: np.ndarray, *, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    """Robust per-cube [0, 1] normalization strictly local to the input cube."""
    arr = np.asarray(ct_zyx, dtype=np.float32)
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    denom = float(hi - lo)
    if denom <= 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - float(lo)) / denom, 0.0, 1.0).astype(np.float32)


def _normalized_gaussian(arr: np.ndarray, sigma: float, certainty: np.ndarray | None = None) -> np.ndarray:
    """Certainty-masked Gaussian smoothing using constant=0 zero-padding (NEVER reflect)."""
    if certainty is None:
        cert = np.ones(arr.shape, dtype=np.float32)
    else:
        cert = np.asarray(certainty, dtype=np.float32)
    num = ndimage.gaussian_filter(arr * cert, sigma=sigma, mode="constant", cval=0.0)
    den = ndimage.gaussian_filter(cert, sigma=sigma, mode="constant", cval=0.0)
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)


def smith_eig3x3_symmetric(
    jzz: np.ndarray,
    jzy: np.ndarray,
    jzx: np.ndarray,
    jyy: np.ndarray,
    jyx: np.ndarray,
    jxx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Smith (1961) 3x3 symmetric eigendecomposition returning (lam1, lam2, lam3, v1_zyx).

    Eigenvalues satisfy lam1 >= lam2 >= lam3; v1_zyx is shape (3, D, H, W) unit eigenvector for lam1.
    """
    m = (jzz + jyy + jxx) / 3.0
    kzz = jzz - m
    kyy = jyy - m
    kxx = jxx - m

    tr_k2 = kzz * kzz + kyy * kyy + kxx * kxx + 2.0 * (jzy * jzy + jzx * jzx + jyx * jyx)
    p = np.sqrt(np.maximum(tr_k2 / 6.0, 0.0))

    det_k = (
        kzz * (kyy * kxx - jyx * jyx)
        - jzy * (jzy * kxx - jyx * jzx)
        + jzx * (jzy * jyx - kyy * jzx)
    )
    q = 0.5 * det_k
    p3 = np.maximum(p * p * p, 1e-24)
    r = np.clip(q / p3, -1.0, 1.0)
    phi = np.arccos(r) / 3.0

    lam1 = m + 2.0 * p * np.cos(phi)
    lam3 = m + 2.0 * p * np.cos(phi + (2.0 * np.pi / 3.0))
    lam2 = 3.0 * m - lam1 - lam3

    # Major eigenvector v1 from the longest cross product of rows of (J - lam1 * I)
    a00 = jzz - lam1
    a11 = jyy - lam1
    a22 = jxx - lam1
    # Row 0 = (a00, jzy, jzx), Row 1 = (jzy, a11, jyx), Row 2 = (jzx, jyx, a22)
    c01 = np.stack([jzy * jyx - jzx * a11, jzx * jzy - a00 * jyx, a00 * a11 - jzy * jzy], axis=0)
    c02 = np.stack([jzy * a22 - jzx * jyx, jzx * jzx - a00 * a22, a00 * jyx - jzy * jzx], axis=0)
    c12 = np.stack([a11 * a22 - jyx * jyx, jyx * jzx - jzy * a22, jzy * jyx - a11 * jzx], axis=0)

    n01 = np.sum(c01 * c01, axis=0)
    n02 = np.sum(c02 * c02, axis=0)
    n12 = np.sum(c12 * c12, axis=0)

    best = np.where((n01 >= n02) & (n01 >= n12), c01, np.where(n02 >= n12, c02, c12))
    bnorm = np.sqrt(np.maximum(np.sum(best * best, axis=0, keepdims=True), 1e-24))
    v1 = (best / bnorm).astype(np.float32)

    # Degenerate isotropic fallback -> unit +z
    iso = p < 1e-9
    if np.any(iso):
        v1[0, iso] = 1.0
        v1[1, iso] = 0.0
        v1[2, iso] = 0.0

    return lam1.astype(np.float32), lam2.astype(np.float32), lam3.astype(np.float32), v1


def compute_structure_tensor_frame(
    ct_norm: np.ndarray,
    *,
    sigma_f: float = 1.0,
    rho_n: float = 6.0,
    certainty: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute sheet normal n_zyx, planarity c_p, and crossing angle alpha_hat (zero reflect padding)."""
    arr = np.asarray(ct_norm, dtype=np.float32)
    gz = ndimage.gaussian_filter(arr, sigma=sigma_f, order=(1, 0, 0), mode="nearest")
    gy = ndimage.gaussian_filter(arr, sigma=sigma_f, order=(0, 1, 0), mode="nearest")
    gx = ndimage.gaussian_filter(arr, sigma=sigma_f, order=(0, 0, 1), mode="nearest")

    jzz = _normalized_gaussian(gz * gz, rho_n, certainty)
    jzy = _normalized_gaussian(gz * gy, rho_n, certainty)
    jzx = _normalized_gaussian(gz * gx, rho_n, certainty)
    jyy = _normalized_gaussian(gy * gy, rho_n, certainty)
    jyx = _normalized_gaussian(gy * gx, rho_n, certainty)
    jxx = _normalized_gaussian(gx * gx, rho_n, certainty)

    lam1, lam2, lam3, v1_zyx = smith_eig3x3_symmetric(jzz, jzy, jzx, jyy, jyx, jxx)
    denom = np.maximum(lam1, 1e-8)
    planarity = np.clip((lam1 - lam2) / denom, 0.0, 1.0).astype(np.float32)
    crossing_angle = (2.0 * np.arctan(np.sqrt(np.maximum(lam2, 0.0) / denom))).astype(np.float32)

    return {
        "normal_zyx": v1_zyx,
        "planarity": planarity,
        "crossing_angle": crossing_angle,
        "lam1": lam1,
        "lam2": lam2,
        "lam3": lam3,
    }


def compute_deterministic_physics_channels(
    ct_zyx: np.ndarray,
    *,
    sigma_f: float = 1.0,
    rho_n: float = 6.0,
    sigma_o: float = 3.0,
    half_mass_ray: int = 6,
) -> dict[str, np.ndarray]:
    """Compute 4 deterministic, strictly cube-local physical channels from raw 3D CT.

    Channels returned (all float32 [D, H, W]):
      - `ct_norm`: robust local [0, 1] CT intensity
      - `planarity`: structure-tensor planarity c_p in [0, 1]
      - `areal_mass`: blur- & phase-contrast-invariant normal integral m0 via cubic B-splines
      - `subsurface_odd_q`: shift-invariant odd operator Q_tilde = sigma_o*(L2*L3 - L1*L4)/(L2^2 + eps)
    """
    ct_norm = normalize_ct_cube(ct_zyx)
    frame = compute_structure_tensor_frame(ct_norm, sigma_f=sigma_f, rho_n=rho_n)
    n_zyx = frame["normal_zyx"]

    # Prefilter once for exact cubic B-spline sampling along ±normal rays (avoids trilinear parity bias)
    spline_coeff = ndimage.spline_filter(ct_norm, order=3, mode="nearest")
    d, h, w = ct_norm.shape
    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    # Sample symmetric normal ray at 1-voxel steps for blur-invariant areal mass m0 and 1D Gaussian derivatives
    offsets = np.arange(-half_mass_ray, half_mass_ray + 1, dtype=np.float32)
    ray_stack = np.empty((offsets.size, d, h, w), dtype=np.float32)
    for idx, s in enumerate(offsets):
        if s == 0.0:
            ray_stack[idx] = ct_norm
            continue
        coords = np.stack(
            [
                np.clip(zz + s * n_zyx[0], 0.0, d - 1.0),
                np.clip(yy + s * n_zyx[1], 0.0, h - 1.0),
                np.clip(xx + s * n_zyx[2], 0.0, w - 1.0),
            ],
            axis=0,
        )
        ray_stack[idx] = ndimage.map_coordinates(
            spline_coeff, coords, order=3, mode="nearest", prefilter=False
        )

    areal_mass = (np.mean(ray_stack, axis=0)).astype(np.float32)

    # 1D Gaussian derivative kernels along the ray (orders 1..4 at scale sigma_o)
    sig = float(max(sigma_o, 1.0))
    u = offsets / sig
    g0 = np.exp(-0.5 * u * u) / (np.sqrt(2.0 * np.pi) * sig)
    g0 /= np.sum(g0)
    # Hermite polynomials for Gaussian derivatives d^k/ds^k G_sig(s)
    h1 = -u / sig
    h2 = (u * u - 1.0) / (sig * sig)
    h3 = (3.0 * u - u**3) / (sig**3)
    h4 = (u**4 - 6.0 * u * u + 3.0) / (sig**4)

    def _dot_k(h_k: np.ndarray) -> np.ndarray:
        k = (h_k * g0).astype(np.float32).reshape(-1, 1, 1, 1)
        return np.sum(ray_stack * k, axis=0)

    l1 = _dot_k(h1)
    l2 = _dot_k(h2)
    l3 = _dot_k(h3)
    l4 = _dot_k(h4)
    q_tilde = (sig * (l2 * l3 - l1 * l4) / (l2 * l2 + 1e-4)).astype(np.float32)
    q_tilde = np.clip(q_tilde, -5.0, 5.0)

    return {
        "ct_norm": ct_norm,
        "planarity": frame["planarity"],
        "areal_mass": areal_mass,
        "subsurface_odd_q": q_tilde,
        "normal_zyx": n_zyx,
    }


def verify_cubic_vs_linear_parity_phantom(
    *,
    thickness: float = 12.0,
    sigma_h: float = 1.2,
    center_offset: float = 0.25,
) -> dict[str, Any]:
    """Analytic 1D symmetric slab phantom testing spurious odd parity under linear vs cubic sampling.

    Reproduces PHYSICS_3D_CHANNELS_SPEC.md §0.6:
    When a symmetric slab sits at fractional center `c0`, sampling symmetric offsets `c0 ± s`
    with linear interpolation gives uneven fractional blur `f(1-f)`, injecting ~0.010 spurious odd
    parity; prefiltered cubic B-splines suppress it by >10x.
    """
    from scipy.special import erf

    n = 128
    x = np.arange(n, dtype=np.float64)
    c0 = 64.0 + center_offset
    slab = 0.5 * (
        erf((x - (c0 - thickness / 2.0)) / (np.sqrt(2.0) * sigma_h))
        - erf((x - (c0 + thickness / 2.0)) / (np.sqrt(2.0) * sigma_h))
    )

    s_grid = np.linspace(0.5, 10.0, 191)
    pos = c0 + s_grid
    neg = c0 - s_grid

    lin_p = ndimage.map_coordinates(slab, [pos], order=1, mode="nearest")
    lin_m = ndimage.map_coordinates(slab, [neg], order=1, mode="nearest")
    odd_lin = 0.5 * np.abs(lin_p - lin_m)

    cub_p = ndimage.map_coordinates(slab, [pos], order=3, mode="nearest", prefilter=True)
    cub_m = ndimage.map_coordinates(slab, [neg], order=3, mode="nearest", prefilter=True)
    odd_cub = 0.5 * np.abs(cub_p - cub_m)

    max_lin = float(np.max(odd_lin))
    max_cub = float(np.max(odd_cub))
    return {
        "max_spurious_odd_linear": max_lin,
        "max_spurious_odd_cubic": max_cub,
        "suppression_ratio": (max_lin / max_cub) if max_cub > 0 else float("inf"),
        "cubic_passes_1e3": max_cub < 1e-3,
    }
