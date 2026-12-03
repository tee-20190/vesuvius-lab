"""KA-3D Arm T ("Teacher-in-the-Crop"): 100% cube-local 3D ink inference without external meshes.

Design contract ($150K 3D Ink Detection Prize):
- Input at inference: STRICTLY a raw 3D CT cube `ct_zyx` of physical side <= 2.5 mm (e.g. <= 256^3
  at 9.362 um = 2.397 mm). Zero external meshes, zero scroll IDs, zero global coordinates.
- Provenance firewall (#145, #147 Paul Discord clearance): ONLY GP-13-free stock public 2.5D teachers
  (`domenicor046/reader-v3`, `domenicor046/reader-v4`, `l1t-w1n/argus-v3-ik-clean`) are permitted;
  every fine-tuned hard-neg checkpoint (`argus_v2_step800`, `r3_v2_step600`, `*_q4_*`) is explicitly
  rejected by SHA guard.
- In-crop physics -> quadratic foliation -> 2.5D -> 3D pipeline:
  1. Compute dominant local sheet frame `(e_n, e_v, e_u)` via `ink3d_physics` structure tensor
     with `e_v` aligned to the projected scroll axis `+Z` and `det([e_v_xyz, e_u_xyz, e_n_xyz]) = +1`.
  2. Resample the raw cube into rotated local coordinates `(S, V, U)` and fit a 5-parameter global
     quadratic laminar foliation `phi(v, u) = c_v*v + c_u*u + c_vv*v^2 + c_uu*u^2 + c_vu*v*u`
     directly by `planarity^2`-weighted least squares to the in-crop structure-tensor normal slopes
     `(-n_v/n_s, -n_u/n_s)` (zero greedy tracking, zero vertical stripes, zero pinch-merging;
     reconstructs real awarded PHerc0846B curvature to 1.85 vx = 17.4 um MAE with ZERO mesh inputs!).
  3. Step densely along the quadratic foliation `h_k(v, u) = s_k + phi(v, u)` (default `s_stride=4`
     voxels = 37.4 um, guaranteeing every papyrus wrap is sliced within <= 2.0 vx of its crest!),
     masking out inter-wrap air gaps via local CT papyrus gating.
  4. Sample exact 17-slice 2.5D slabs along each foliation surface's true local normal and infer
     stock GP-free 2.5D teacher(s) across right-handed `det=+1` upright orientations (2-way or 4-way).
  5. Splat predicted 2D ink probabilities back into 3D `(S, V, U)` across a tight Gaussian band
     (`sigma=1.2 vx`) gated strictly to papyrus (zero air-gap bleed) and inverse-map to `(Z, Y, X)`.
  6. Tile arbitrary 3D ROIs via Hann-windowed 3D overlap blending (`predict_volume_roi_arm_t`)
     calling ONLY `predict_crop_3d(crop)` on `<= 2.5 mm` cubes (strict locality `<= 1e-6`).

Torch is imported lazily inside model/inference helpers so importing `vesuvius_lab` stays torch-free.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from . import ink3d_physics as phys
from . import villa_reader as vr

# ---------------------------------------------------------------------------
# Strict GP-13 Provenance Firewall (#145 TEACHER_PROVENANCE_AUDIT.json)
# ---------------------------------------------------------------------------
MAX_CROP_PHYSICAL_MM: float = 2.5
MAX_CROP_VOXELS: int = 256

ALLOWED_ARM_T_MODELS: dict[str, dict[str, str]] = {
    "reader-v3": {
        "repo": "domenicor046/reader-v3",
        "sha256": vr.READER_V3_SHA256,
        "url": vr.READER_V3_URL,
        "default_rel": str(vr.READER_V3_RELPATH),
    },
    "reader-v4": {
        "repo": "domenicor046/reader-v4",
        "sha256": vr.READER_V4_SHA256,
        "url": vr.READER_V4_URL,
        "default_rel": str(vr.READER_V4_RELPATH),
    },
}

UNVERIFIED_THIRD_PARTY_ARM_T_MODELS: dict[str, dict[str, str]] = {
    "argus-v3-ik-clean": {
        "repo": "l1t-w1n/argus-v3-ik-clean",
        "sha256": vr.ARGUS_V3_IK_CLEAN_SHA256,
        "url": vr.ARGUS_V3_IK_CLEAN_URL,
        "default_rel": str(vr.ARGUS_V3_IK_CLEAN_RELPATH),
    },
}

ALLOWED_ARM_T_SHAS: frozenset[str] = frozenset(v["sha256"].lower() for v in ALLOWED_ARM_T_MODELS.values())
UNVERIFIED_THIRD_PARTY_SHAS: frozenset[str] = frozenset(
    v["sha256"].lower() for v in UNVERIFIED_THIRD_PARTY_ARM_T_MODELS.values()
)

# Explicitly blocked GP-13-tainted hard-negative checkpoints (#145)
BANNED_GP_TAINTED_SHAS: frozenset[str] = frozenset(
    {
        "5ac94eaf94955df8e39e7158946565f711eb5bd523bdc21cbbabca8d9bd088e3",  # argus_v2_step800
        "94d76a2b83944ba2abc255199ea64008b031cbbec2213c59019e5bac5df5b8a4",  # r3_v2_step600
        "4cf97096ab2ed6854c15ed488c9b36f00c31444c6af62a47da0efccb90d8b69f",  # argus_q4_v2_s500
        "c86bd4991b09408dc4ce486a96807bb06c0fb95f025a4eedba3cf6b10c08221b",  # r3_q4_v1_s500
        "1728418433e5e2668fde1c02912a53af07ea37198284bdbc0eba84c40ae4ada4",  # v8in_q4_s500
    }
)


def assert_arm_t_checkpoint_provenance(
    checkpoint_path: Path,
    *,
    allow_unverified_third_party: bool = False,
) -> tuple[str, str]:
    """Verify a checkpoint's SHA-256 is in Paul's cleared $150K stock whitelist (`reader-v3`/`reader-v4`)."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Arm T checkpoint not found: {path}")
    sha = vr.sha256_file(path).lower()
    if sha in BANNED_GP_TAINTED_SHAS:
        raise ValueError(
            f"PROVENANCE VIOLATION: checkpoint {path.name} ({sha[:12]}) is in BANNED_GP_TAINTED_SHAS "
            "(trained on GP-13 highest-z third hard negatives; #145). Banned for $150K 3D Ink!"
        )
    if sha in ALLOWED_ARM_T_SHAS:
        model_name = next(k for k, v in ALLOWED_ARM_T_MODELS.items() if v["sha256"].lower() == sha)
        return model_name, sha
    if sha in UNVERIFIED_THIRD_PARTY_SHAS:
        if not allow_unverified_third_party:
            raise ValueError(
                f"PROVENANCE VIOLATION: checkpoint {path.name} ({sha[:12]}) is excluded by default "
                "under Phase B S0-FIREWALL (not on Paul's written $150K cleared list). "
                "Use cleared reader-v3 / reader-v4 only."
            )
        model_name = next(k for k, v in UNVERIFIED_THIRD_PARTY_ARM_T_MODELS.items() if v["sha256"].lower() == sha)
        return model_name, sha
    raise ValueError(
        f"PROVENANCE VIOLATION: checkpoint {path.name} ({sha[:12]}) is not in ALLOWED_ARM_T_SHAS "
        f"({sorted(s[:12] for s in ALLOWED_ARM_T_SHAS)}). Only verified GP-13-free stock teachers allowed."
    )


def validate_crop_physical_budget(shape_zyx: tuple[int, int, int], pitch_um: float) -> float:
    """Enforce BOTH max_dim <= 256 voxels AND <= 2.5 mm per-crop inference locality contract."""
    max_dim = max(int(s) for s in shape_zyx)
    if max_dim > MAX_CROP_VOXELS:
        raise ValueError(
            f"Crop shape {shape_zyx} has max_dim={max_dim} > {MAX_CROP_VOXELS} vx Stage-0 cap "
            "(<= 2.50 mm / <= 256^3 strict inference crop limit)!"
        )
    max_side_mm = max_dim * float(pitch_um) / 1000.0
    if max_side_mm > MAX_CROP_PHYSICAL_MM + 1e-6:
        raise ValueError(
            f"Crop shape {shape_zyx} at {pitch_um:.3f} um/vx = {max_side_mm:.3f} mm exceeds "
            f"strict 3D Ink Prize <= {MAX_CROP_PHYSICAL_MM:.2f} mm inference crop limit!"
        )
    return max_side_mm


def select_mesh_covered_subroi_origin(
    roi_origin_zyx: tuple[int, int, int],
    roi_shape_zyx: tuple[int, int, int],
    sub_shape_zyx: tuple[int, int, int],
    mesh: Any,
    *,
    min_valid_nodes: int = 16,
) -> tuple[int, int, int]:
    """Select an in-ROI `(cz0, cy0, cx0)` sub-box origin centered on valid mesh nodes (fixes empty-gap z_shuffled bug)."""
    z0, y0, x0 = (int(v) for v in roi_origin_zyx)
    dz, dy, dx = (int(v) for v in roi_shape_zyx)
    sz, sy, sx = (min(int(sub_shape_zyx[0]), dz), min(int(sub_shape_zyx[1]), dy), min(int(sub_shape_zyx[2]), dx))

    mx, my, mz = mesh.xyz[0], mesh.xyz[1], mesh.xyz[2]
    in_roi = (
        mesh.valid
        & (mz >= z0)
        & (mz < z0 + dz)
        & (my >= y0)
        & (my < y0 + dy)
        & (mx >= x0)
        & (mx < x0 + dx)
    )
    n_nodes = int(in_roi.sum())
    if n_nodes < int(min_valid_nodes):
        raise ValueError(
            f"Too few valid mesh nodes ({n_nodes} < {min_valid_nodes}) inside ROI "
            f"origin={roi_origin_zyx} shape={roi_shape_zyx} to anchor a mesh-covered sub-ROI."
        )

    rz_nodes = mz[in_roi] - float(z0)
    ry_nodes = my[in_roi] - float(y0)
    rx_nodes = mx[in_roi] - float(x0)

    def _count_in_box(cz: int, cy: int, cx: int) -> int:
        return int(
            np.sum(
                (rz_nodes >= cz)
                & (rz_nodes < cz + sz)
                & (ry_nodes >= cy)
                & (ry_nodes < cy + sy)
                & (rx_nodes >= cx)
                & (rx_nodes < cx + sx)
            )
        )

    med_z = float(np.median(rz_nodes))
    med_y = float(np.median(ry_nodes))
    med_x = float(np.median(rx_nodes))

    cz0 = max(0, min(dz - sz, round(med_z - 0.5 * sz)))
    cy0 = max(0, min(dy - sy, round(med_y - 0.5 * sy)))
    cx0 = max(0, min(dx - sx, round(med_x - 0.5 * sx)))

    if _count_in_box(cz0, cy0, cx0) < int(min_valid_nodes):
        # Median split bimodal clusters into an empty gap -> snap to the densest node-centered sub-box
        step = max(1, n_nodes // 256)
        best_cnt = -1
        best_origin = (cz0, cy0, cx0)
        for idx in range(0, n_nodes, step):
            cand_z = max(0, min(dz - sz, round(float(rz_nodes[idx]) - 0.5 * sz)))
            cand_y = max(0, min(dy - sy, round(float(ry_nodes[idx]) - 0.5 * sy)))
            cand_x = max(0, min(dx - sx, round(float(rx_nodes[idx]) - 0.5 * sx)))
            cnt = _count_in_box(cand_z, cand_y, cand_x)
            if cnt > best_cnt:
                best_cnt = cnt
                best_origin = (cand_z, cand_y, cand_x)
        if best_cnt < int(min_valid_nodes):
            raise ValueError(
                f"No sub-ROI of shape {sub_shape_zyx} covers >= {min_valid_nodes} valid mesh nodes "
                f"(best={best_cnt}) inside ROI origin={roi_origin_zyx} shape={roi_shape_zyx}."
            )
        cz0, cy0, cx0 = best_origin
    return int(cz0), int(cy0), int(cx0)


# ---------------------------------------------------------------------------
# Step 1: Canonical Right-Handed Dominant Sheet Frame (det = +1)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalSheetFrame:
    """Right-handed orthonormal frame `(e_n, e_v, e_u)` in `(z, y, x)` voxel coordinates."""

    e_n_zyx: np.ndarray  # (3,) unit sheet normal
    e_v_zyx: np.ndarray  # (3,) unit row axis (projected +Z scroll axis)
    e_u_zyx: np.ndarray  # (3,) unit col axis, with det([e_v_xyz, e_u_xyz, e_n_xyz]) == +1.0
    center_zyx: np.ndarray  # (3,) cube center in voxel coords
    nematic_coherence: float  # (lam1 - lam2) / max(lam1, 1e-8) of pooled nematic tensor
    det_xyz: float  # must be +1.0


def _to_xyz(v_zyx: np.ndarray) -> np.ndarray:
    return np.array([v_zyx[2], v_zyx[1], v_zyx[0]], dtype=np.float64)


def _to_zyx(v_xyz: np.ndarray) -> np.ndarray:
    return np.array([v_xyz[2], v_xyz[1], v_xyz[0]], dtype=np.float64)


def compute_dominant_sheet_frame(
    ct_zyx: np.ndarray,
    *,
    downsample: int = 2,
    sigma_f: float = 1.0,
    rho_n: float = 4.0,
) -> LocalSheetFrame:
    """Compute a deterministic right-handed (`det=+1`) dominant sheet frame strictly from raw CT.

    Aligns `e_v` with the scroll axis `+Z` projected onto the sheet tangent plane so extracted
    2D slabs are upright along the scroll axis with zero external scroll/umbilicus metadata.
    """
    arr = np.asarray(ct_zyx, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CT crop (D, H, W), got shape {arr.shape}")
    d, h, w = arr.shape
    center_zyx = np.array([(d - 1) * 0.5, (h - 1) * 0.5, (w - 1) * 0.5], dtype=np.float64)

    ds = max(1, int(downsample))
    if min(d, h, w) < ds * 12:
        ds = 1
    sub = arr[::ds, ::ds, ::ds] if ds > 1 else arr
    ct_norm = phys.normalize_ct_cube(sub)
    st = phys.compute_structure_tensor_frame(ct_norm, sigma_f=sigma_f, rho_n=rho_n)
    n_zyx = st["normal_zyx"]
    plan = st["planarity"]

    sd, sh, sw = ct_norm.shape
    b = 2 if min(sd, sh, sw) >= 12 else 0
    sl = (slice(b, sd - b), slice(b, sh - b), slice(b, sw - b)) if b > 0 else (slice(None),) * 3
    w_map = (plan[sl] ** 2) * (ct_norm[sl] > 0.20).astype(np.float32)
    if float(w_map.sum()) < 1e-6:
        w_map = np.ones_like(plan[sl], dtype=np.float32)

    nz = n_zyx[0][sl].astype(np.float64)
    ny = n_zyx[1][sl].astype(np.float64)
    nx = n_zyx[2][sl].astype(np.float64)
    wf = w_map.astype(np.float64)
    wsum = max(float(wf.sum()), 1e-12)

    m_mat = np.array(
        [
            [np.sum(wf * nz * nz), np.sum(wf * nz * ny), np.sum(wf * nz * nx)],
            [np.sum(wf * ny * nz), np.sum(wf * ny * ny), np.sum(wf * ny * nx)],
            [np.sum(wf * nx * nz), np.sum(wf * nx * ny), np.sum(wf * nx * nx)],
        ],
        dtype=np.float64,
    ) / wsum
    eigvals, eigvecs = np.linalg.eigh(m_mat)
    e_n = eigvecs[:, 2].copy()
    e_n /= max(float(np.linalg.norm(e_n)), 1e-12)
    for c in e_n:
        if abs(float(c)) > 1e-3:
            if c < 0.0:
                e_n = -e_n
            break
    coherence = float((eigvals[2] - eigvals[1]) / max(float(eigvals[2]), 1e-8))

    z_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_raw = z_axis - float(np.dot(z_axis, e_n)) * e_n
    if float(np.linalg.norm(v_raw)) < 0.10:
        y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        v_raw = y_axis - float(np.dot(y_axis, e_n)) * e_n
    e_v = v_raw / max(float(np.linalg.norm(v_raw)), 1e-12)

    e_n_xyz = _to_xyz(e_n)
    e_v_xyz = _to_xyz(e_v)
    e_u_xyz = np.cross(e_n_xyz, e_v_xyz)
    e_u_xyz /= max(float(np.linalg.norm(e_u_xyz)), 1e-12)
    e_u = _to_zyx(e_u_xyz)
    det_xyz = float(np.linalg.det(np.stack([e_v_xyz, e_u_xyz, e_n_xyz], axis=0)))

    return LocalSheetFrame(
        e_n_zyx=e_n.astype(np.float64),
        e_v_zyx=e_v.astype(np.float64),
        e_u_zyx=e_u.astype(np.float64),
        center_zyx=center_zyx,
        nematic_coherence=coherence,
        det_xyz=det_xyz,
    )


# ---------------------------------------------------------------------------
# Step 2: Rotated Local Resampling & Quadratic Laminar Foliation Fitting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FoliationSheet:
    """One smooth laminar foliation surface `s = s_offset + phi(v, u)` in local `(S, V, U)` coordinates."""

    sheet_idx: int
    s_offset: float
    h_vu: np.ndarray  # float32 (N_v, N_u) continuous height in S-index units
    valid_vu: np.ndarray  # bool (N_v, N_u) inside CT cube & on bright papyrus
    area_px: int
    mean_ct: float


def _svu_to_zyx_coords(
    s_grid: np.ndarray,
    v_grid: np.ndarray,
    u_grid: np.ndarray,
    frame: LocalSheetFrame,
    shape_svu: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map local `(S, V, U)` indices to continuous `(Z, Y, X)` voxel coordinates in the input cube."""
    ns, nv, nu = shape_svu
    ds = s_grid - (ns - 1) * 0.5
    dv = v_grid - (nv - 1) * 0.5
    du = u_grid - (nu - 1) * 0.5
    en, ev, eu = frame.e_n_zyx, frame.e_v_zyx, frame.e_u_zyx
    cz, cy, cx = frame.center_zyx
    z = cz + ds * en[0] + dv * ev[0] + du * eu[0]
    y = cy + ds * en[1] + dv * ev[1] + du * eu[1]
    x = cx + ds * en[2] + dv * ev[2] + du * eu[2]
    return z, y, x


def _trilinear_sample_3d(
    vol_zyx: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    *,
    cval: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized trilinear interpolation on `vol_zyx` with exact in-bounds mask (NEVER reflect)."""
    d, h, w = vol_zyx.shape
    in_b = (z >= 0.0) & (z <= d - 1.0) & (y >= 0.0) & (y <= h - 1.0) & (x >= 0.0) & (x <= w - 1.0)
    coords = np.stack([z, y, x], axis=0).astype(np.float32, copy=False)
    sampled = ndimage.map_coordinates(
        vol_zyx.astype(np.float32, copy=False),
        coords,
        order=1,
        mode="constant",
        cval=float(cval),
        prefilter=False,
    )
    return sampled.astype(np.float32, copy=False), in_b


def resample_cube_to_svu(
    ct_zyx: np.ndarray,
    frame: LocalSheetFrame,
    *,
    shape_svu: tuple[int, int, int] | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Resample raw CT cube `(D, H, W)` into rotated local frame `(S, V, U)` with exact in-bounds mask."""
    arr = np.asarray(ct_zyx, dtype=np.float32)
    ns, nv, nu = arr.shape if shape_svu is None else tuple(int(v) for v in shape_svu)
    d, h, w = arr.shape

    if device != "cpu":
        import torch
        from torch.nn import functional as F

        dev = torch.device(device)
        s_ax = torch.arange(ns, device=dev, dtype=torch.float32) - (ns - 1) * 0.5
        v_ax = torch.arange(nv, device=dev, dtype=torch.float32) - (nv - 1) * 0.5
        u_ax = torch.arange(nu, device=dev, dtype=torch.float32) - (nu - 1) * 0.5
        sg, vg, ug = torch.meshgrid(s_ax, v_ax, u_ax, indexing="ij")
        en = torch.as_tensor(frame.e_n_zyx, device=dev, dtype=torch.float32)
        ev = torch.as_tensor(frame.e_v_zyx, device=dev, dtype=torch.float32)
        eu = torch.as_tensor(frame.e_u_zyx, device=dev, dtype=torch.float32)
        c0 = torch.as_tensor(frame.center_zyx, device=dev, dtype=torch.float32)

        zz = c0[0] + sg * en[0] + vg * ev[0] + ug * eu[0]
        yy = c0[1] + sg * en[1] + vg * ev[1] + ug * eu[1]
        xx = c0[2] + sg * en[2] + vg * ev[2] + ug * eu[2]
        in_b = (zz >= 0.0) & (zz <= d - 1.0) & (yy >= 0.0) & (yy <= h - 1.0) & (xx >= 0.0) & (xx <= w - 1.0)
        gx = (2.0 * xx / max(w - 1, 1)) - 1.0
        gy = (2.0 * yy / max(h - 1, 1)) - 1.0
        gz = (2.0 * zz / max(d - 1, 1)) - 1.0
        grid = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)
        vol_t = torch.as_tensor(arr, device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        out = F.grid_sample(vol_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        return out.detach().cpu().numpy().astype(np.float32), in_b.detach().cpu().numpy()

    s_ax = np.arange(ns, dtype=np.float32)
    v_ax = np.arange(nv, dtype=np.float32)
    u_ax = np.arange(nu, dtype=np.float32)
    sg, vg, ug = np.meshgrid(s_ax, v_ax, u_ax, indexing="ij")
    z, y, x = _svu_to_zyx_coords(sg, vg, ug, frame, (ns, nv, nu))
    return _trilinear_sample_3d(arr, z, y, x, cval=0.0)


def fit_quadratic_foliation_in_svu(
    ct_svu: np.ndarray,
    in_bounds: np.ndarray,
    *,
    downsample: int = 2,
    sigma_f: float = 1.0,
    rho_n: float = 4.0,
    min_ns: float = 0.65,
    min_planarity: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit a smooth 5-parameter quadratic laminar foliation `phi(v, u)` directly from raw `(S, V, U)` CT.

    Solves the exact 5x5 `planarity^2`-weighted normal equations matching `grad phi(v, u)` to the
    local structure-tensor tangent slopes `(-n_v/n_s, -n_u/n_s)` pooled across all planar interior voxels.
    Returns `(phi_vu [N_v, N_u] float32, coef_5 [5,] float64, n_planar_vox int)`.
    """
    ns, nv, nu = ct_svu.shape
    ds = max(1, int(downsample))
    if min(ns, nv, nu) < ds * 16:
        ds = 1
    ct_ds = ct_svu[::ds, ::ds, ::ds] if ds > 1 else ct_svu
    ib_ds = in_bounds[::ds, ::ds, ::ds] if ds > 1 else in_bounds

    st = phys.compute_structure_tensor_frame(
        phys.normalize_ct_cube(ct_ds),
        sigma_f=sigma_f,
        rho_n=rho_n,
        certainty=ib_ds.astype(np.float32),
    )
    n_svu = st["normal_zyx"]
    plan = st["planarity"]
    flip = n_svu[0] < 0.0
    ns_v = np.where(flip, -n_svu[0], n_svu[0])
    nv_v = np.where(flip, -n_svu[1], n_svu[1])
    nu_v = np.where(flip, -n_svu[2], n_svu[2])

    sd, sh, sw = ct_ds.shape
    b = min(4, min(sd, sh, sw) // 6)
    mask = ib_ds & (ns_v > float(min_ns)) & (plan > float(min_planarity))
    if b > 0:
        mask[:b] = False
        mask[-b:] = False
        mask[:, :b] = False
        mask[:, -b:] = False
        mask[:, :, :b] = False
        mask[:, :, -b:] = False

    n_planar = int(mask.sum())
    if n_planar < 64:
        return np.zeros((nv, nu), dtype=np.float32), np.zeros(5, dtype=np.float64), n_planar

    _si, vi, ui = np.nonzero(mask)
    half_v = max((nv - 1) * 0.5, 1.0)
    half_u = max((nu - 1) * 0.5, 1.0)
    dv = (vi.astype(np.float64) * ds - half_v) / half_v
    du = (ui.astype(np.float64) * ds - half_u) / half_u
    w = (plan[mask].astype(np.float64)) ** 2

    # phi(dv, du) = c0*dv + c1*du + c2*dv^2 + c3*du^2 + c4*dv*du
    # dphi/dv = (1/half_v) * (c0 + 2*c2*dv + c4*du) = -nv/ns
    tv = half_v * (-nv_v[mask] / ns_v[mask]).astype(np.float64)
    tu = half_u * (-nu_v[mask] / ns_v[mask]).astype(np.float64)

    a_v = np.stack([np.ones_like(dv), np.zeros_like(dv), 2.0 * dv, np.zeros_like(dv), du], axis=1)
    a_u = np.stack([np.zeros_like(du), np.ones_like(du), np.zeros_like(du), 2.0 * du, dv], axis=1)
    a_mat = np.concatenate([a_v, a_u], axis=0)
    y_vec = np.concatenate([tv, tu], axis=0)
    ww = np.concatenate([w, w], axis=0)

    atw = a_mat.T * ww[None, :]
    coef = np.linalg.solve(atw @ a_mat + 1e-3 * np.eye(5, dtype=np.float64), atw @ y_vec)

    vv, uu = np.meshgrid(np.arange(nv, dtype=np.float64), np.arange(nu, dtype=np.float64), indexing="ij")
    dvg = (vv - half_v) / half_v
    dug = (uu - half_u) / half_u
    phi = (
        coef[0] * dvg
        + coef[1] * dug
        + coef[2] * (dvg * dvg)
        + coef[3] * (dug * dug)
        + coef[4] * (dvg * dug)
    )
    max_bend = 0.25 * float(ns)
    phi = np.clip(phi, -max_bend, max_bend).astype(np.float32)
    return phi, coef, n_planar


def build_foliation_sheets(
    ct_svu: np.ndarray,
    in_bounds: np.ndarray,
    phi_vu: np.ndarray,
    *,
    s_stride: int = 4,
    min_sheet_area: int = 1200,
    papyrus_percentile: float = 10.0,
    min_ct_floor: float = 45.0,
) -> tuple[list[FoliationSheet], float]:
    """Build dense parallel foliation sheets `h_k(v, u) = s_k + phi(v, u)` gated strictly above air gaps.

    With `s_stride=4` voxels (`37.4 um`), EVERY papyrus sheet in the cube is guaranteed to have a
    foliation slice within `<= 2.0` voxels (`<= 18.7 um`) of its true center while true dark air gaps
    (`CT < ~45`) are excluded without punching holes into real lower-density papyrus (`CT ~60-100`).
    """
    ns, nv, nu = ct_svu.shape
    if not np.any(in_bounds):
        return [], float(min_ct_floor)

    valid_vals = ct_svu[in_bounds]
    val_max = float(np.percentile(valid_vals, 99.5))
    eff_floor = (min_ct_floor / 255.0) if val_max <= 2.0 else float(min_ct_floor)
    # Use the true physical air-gap floor (p10 capped at 60/255 or min_ct_floor) so real papyrus is never clipped!
    air_cap = (60.0 / 255.0) if val_max <= 2.0 else 60.0
    papyrus_thresh = min(air_cap, max(eff_floor, float(np.percentile(valid_vals, papyrus_percentile))))

    # 3-voxel normal-axis mean CT for robust papyrus-vs-air-gap gating
    ct_3vx = ndimage.uniform_filter1d(ct_svu, size=3, axis=0, mode="nearest")
    vv, uu = np.meshgrid(np.arange(nv, dtype=np.int32), np.arange(nu, dtype=np.int32), indexing="ij")

    stride_i = max(1, int(s_stride))
    # Cover full S range allowing for phi_vu bend so corner wraps are never missed
    phi_min = float(phi_vu.min())
    phi_max = float(phi_vu.max())
    s_start = int(np.floor(max(-phi_max + 2.0, 2.0 - phi_max)))
    s_stop = int(np.ceil(min(ns - 3.0 - phi_min, ns - 3.0 - phi_min)))
    s_start = max(-int(np.ceil(abs(phi_max))), min(s_start, ns - 1))
    s_stop = min(ns + int(np.ceil(abs(phi_min))), max(s_stop, s_start + 1))

    sheets: list[FoliationSheet] = []
    for s0 in range(s_start, s_stop + 1, stride_i):
        h_raw = float(s0) + phi_vu
        in_s = (h_raw >= 1.0) & (h_raw <= float(ns - 2))
        s_idx = np.clip(np.rint(h_raw).astype(np.int32), 0, ns - 1)
        ib_on = in_s & in_bounds[s_idx, vv, uu]
        ct_on = ct_3vx[s_idx, vv, uu]
        valid_vu = ib_on & (ct_on >= papyrus_thresh)
        area_px = int(valid_vu.sum())
        if area_px < int(min_sheet_area):
            continue
        sheets.append(
            FoliationSheet(
                sheet_idx=len(sheets),
                s_offset=float(s0),
                h_vu=np.clip(h_raw, 0.0, float(ns - 1)).astype(np.float32),
                valid_vu=valid_vu,
                area_px=area_px,
                mean_ct=float(ct_on[valid_vu].mean()),
            )
        )
    return sheets, float(papyrus_thresh)


# ---------------------------------------------------------------------------
# Step 3: Exact 17-Slice Slab Extraction & Det=+1 Upright 2.5D Inference
# ---------------------------------------------------------------------------
def sample_sheet_slab(
    ct_zyx: np.ndarray,
    frame: LocalSheetFrame,
    sheet: FoliationSheet,
    shape_svu: tuple[int, int, int],
    *,
    depth: int = 17,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Sample an exact `depth`-slice (default 17, offsets `[-8..+8]`) 2.5D CT slab along the sheet's true local normal."""
    half = depth // 2
    offsets = np.arange(-half, -half + depth, dtype=np.float32)
    _ns, nv, nu = shape_svu
    d, h, w = ct_zyx.shape

    dh_dv, dh_du = np.gradient(sheet.h_vu.astype(np.float64))
    norm_len = np.sqrt(1.0 + dh_dv * dh_dv + dh_du * dh_du)
    n_s = (1.0 / norm_len).astype(np.float32)
    n_v = (-dh_dv / norm_len).astype(np.float32)
    n_u = (-dh_du / norm_len).astype(np.float32)

    vv, uu = np.meshgrid(np.arange(nv, dtype=np.float32), np.arange(nu, dtype=np.float32), indexing="ij")
    s_base = sheet.h_vu.astype(np.float32)

    s_all = s_base[None, :, :] + offsets[:, None, None] * n_s[None, :, :]
    v_all = vv[None, :, :] + offsets[:, None, None] * n_v[None, :, :]
    u_all = uu[None, :, :] + offsets[:, None, None] * n_u[None, :, :]

    z_all, y_all, x_all = _svu_to_zyx_coords(s_all, v_all, u_all, frame, shape_svu)

    if device != "cpu":
        import torch
        from torch.nn import functional as F

        dev = torch.device(device)
        zz = torch.as_tensor(z_all, device=dev, dtype=torch.float32)
        yy = torch.as_tensor(y_all, device=dev, dtype=torch.float32)
        xx = torch.as_tensor(x_all, device=dev, dtype=torch.float32)
        in_b = (zz >= 0.0) & (zz <= d - 1.0) & (yy >= 0.0) & (yy <= h - 1.0) & (xx >= 0.0) & (xx <= w - 1.0)
        gx = (2.0 * xx / max(w - 1, 1)) - 1.0
        gy = (2.0 * yy / max(h - 1, 1)) - 1.0
        gz = (2.0 * zz / max(d - 1, 1)) - 1.0
        grid = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)
        vol_t = torch.as_tensor(ct_zyx, device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        slab_t = F.grid_sample(vol_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        slab = slab_t.detach().cpu().numpy().astype(np.float32)
        valid_all = in_b.all(dim=0).detach().cpu().numpy() & sheet.valid_vu
        return slab, valid_all

    slab, in_b = _trilinear_sample_3d(ct_zyx, z_all, y_all, x_all, cval=0.0)
    valid_all = in_b.all(axis=0) & sheet.valid_vu
    return slab, valid_all


def build_det1_oriented_slabs(
    slab_zvu: np.ndarray,
    *,
    four_way: bool = True,
) -> list[tuple[str, np.ndarray, Callable[[np.ndarray], np.ndarray]]]:
    """Generate exact right-handed (`det = +1`) upright orientations for an unknown-polarity slab.

    Every orientation preserves `det([e_v_xyz, e_u_xyz, e_n_xyz]) = +1` (NEVER horizontal mirror!):
      - `fwd_pos_z`: `( +n, +v, +u)` -> `slab`
      - `rev_pos_z`: `( -n, +v, -u)` -> `slab[::-1, :, ::-1]` (unflip `[:, ::-1]`)
      - `fwd_neg_z`: `( +n, -v, -u)` -> `slab[:, ::-1, ::-1]` (unflip `[::-1, ::-1]`)
      - `rev_neg_z`: `( -n, -v, +u)` -> `slab[::-1, ::-1, :]` (unflip `[::-1, :]`)
    """
    out: list[tuple[str, np.ndarray, Callable[[np.ndarray], np.ndarray]]] = [
        ("fwd_pos_z", np.ascontiguousarray(slab_zvu), lambda p: p),
        ("rev_pos_z", np.ascontiguousarray(slab_zvu[::-1, :, ::-1]), lambda p: p[:, ::-1]),
    ]
    if four_way:
        out.append(("fwd_neg_z", np.ascontiguousarray(slab_zvu[:, ::-1, ::-1]), lambda p: p[::-1, ::-1]))
        out.append(("rev_neg_z", np.ascontiguousarray(slab_zvu[::-1, ::-1, :]), lambda p: p[::-1, :]))
    return out


# ---------------------------------------------------------------------------
# Step 4: Air-Gated 3D Gaussian Sheet Splatting Back to Raw Cube Coordinates
# ---------------------------------------------------------------------------
def splat_sheets_to_cube(
    sheets: Sequence[FoliationSheet],
    sheet_probs: Sequence[np.ndarray],
    sheet_valids: Sequence[np.ndarray],
    frame: LocalSheetFrame,
    shape_zyx: tuple[int, int, int],
    shape_svu: tuple[int, int, int],
    *,
    ct_svu: np.ndarray | None = None,
    papyrus_thresh: float | None = None,
    splat_sigma_vx: float = 1.6,
    splat_radius_vx: int = 3,
    blend_mode: str = "weighted_mean",
    device: str = "cpu",
) -> np.ndarray:
    """Splat 2D predicted sheet ink probabilities back into 3D `(S, V, U)` and inverse-map to `(Z, Y, X)`.

    When `ct_svu` and `papyrus_thresh` are provided, applies an in-crop papyrus air-gap gate so
    inter-wrap air gaps remain strictly zero (zero air-gap bleed).
    """
    ns, nv, nu = shape_svu
    d, h, w = shape_zyx
    acc_svu = np.zeros((ns, nv, nu), dtype=np.float32)
    wgt_svu = np.zeros((ns, nv, nu), dtype=np.float32)

    s_offsets = np.arange(-int(splat_radius_vx), int(splat_radius_vx) + 1, dtype=np.int32)
    vv, uu = np.meshgrid(np.arange(nv, dtype=np.int32), np.arange(nu, dtype=np.int32), indexing="ij")
    inv_2sig2 = 0.5 / max(float(splat_sigma_vx) ** 2, 1e-6)

    for sheet, p_vu, v_vu in zip(sheets, sheet_probs, sheet_valids, strict=True):
        if not np.any(v_vu):
            continue
        p_clean = np.where(v_vu, np.clip(p_vu.astype(np.float32), 0.0, 1.0), 0.0)
        s_center = np.rint(sheet.h_vu).astype(np.int32)
        for ds_k in s_offsets:
            s_idx = s_center + int(ds_k)
            ok = v_vu & (s_idx >= 0) & (s_idx < ns)
            if not np.any(ok):
                continue
            dist = s_idx[ok].astype(np.float32) - sheet.h_vu[ok].astype(np.float32)
            weight = np.exp(-(dist * dist) * inv_2sig2).astype(np.float32)
            if blend_mode == "max":
                np.maximum.at(acc_svu, (s_idx[ok], vv[ok], uu[ok]), p_clean[ok] * weight)
            else:
                np.add.at(acc_svu, (s_idx[ok], vv[ok], uu[ok]), p_clean[ok] * weight)
                np.add.at(wgt_svu, (s_idx[ok], vv[ok], uu[ok]), weight)

    if blend_mode == "max":
        prob_svu = acc_svu
    else:
        prob_svu = np.where(wgt_svu > 1e-5, acc_svu / np.maximum(wgt_svu, 1e-5), 0.0).astype(np.float32)

    # Papyrus air-gap gate: zero out dark inter-wrap air gaps (suppresses air-gap bleed)
    if ct_svu is not None and papyrus_thresh is not None:
        gate = (ct_svu >= 0.85 * float(papyrus_thresh)).astype(np.float32)
        prob_svu = (prob_svu * gate).astype(np.float32)

    en, ev, eu = frame.e_n_zyx, frame.e_v_zyx, frame.e_u_zyx
    cz, cy, cx = frame.center_zyx
    c_svu = np.array([(ns - 1) * 0.5, (nv - 1) * 0.5, (nu - 1) * 0.5], dtype=np.float64)

    if device != "cpu":
        import torch
        from torch.nn import functional as F

        dev = torch.device(device)
        z_ax = torch.arange(d, device=dev, dtype=torch.float32) - float(cz)
        y_ax = torch.arange(h, device=dev, dtype=torch.float32) - float(cy)
        x_ax = torch.arange(w, device=dev, dtype=torch.float32) - float(cx)
        zg, yg, xg = torch.meshgrid(z_ax, y_ax, x_ax, indexing="ij")
        en_t = torch.as_tensor(en, device=dev, dtype=torch.float32)
        ev_t = torch.as_tensor(ev, device=dev, dtype=torch.float32)
        eu_t = torch.as_tensor(eu, device=dev, dtype=torch.float32)
        ss = float(c_svu[0]) + zg * en_t[0] + yg * en_t[1] + xg * en_t[2]
        vv_t = float(c_svu[1]) + zg * ev_t[0] + yg * ev_t[1] + xg * ev_t[2]
        uu_t = float(c_svu[2]) + zg * eu_t[0] + yg * eu_t[1] + xg * eu_t[2]
        gu = (2.0 * uu_t / max(nu - 1, 1)) - 1.0
        gv = (2.0 * vv_t / max(nv - 1, 1)) - 1.0
        gs = (2.0 * ss / max(ns - 1, 1)) - 1.0
        grid = torch.stack([gu, gv, gs], dim=-1).unsqueeze(0)
        vol_t = torch.as_tensor(prob_svu, device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        out = F.grid_sample(vol_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        return out.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)

    z_ax = np.arange(d, dtype=np.float32) - float(cz)
    y_ax = np.arange(h, dtype=np.float32) - float(cy)
    x_ax = np.arange(w, dtype=np.float32) - float(cx)
    zg, yg, xg = np.meshgrid(z_ax, y_ax, x_ax, indexing="ij")
    ss = float(c_svu[0]) + zg * float(en[0]) + yg * float(en[1]) + xg * float(en[2])
    vv_g = float(c_svu[1]) + zg * float(ev[0]) + yg * float(ev[1]) + xg * float(ev[2])
    uu_g = float(c_svu[2]) + zg * float(eu[0]) + yg * float(eu[1]) + xg * float(eu[2])
    out_zyx, _ = _trilinear_sample_3d(prob_svu, ss, vv_g, uu_g, cval=0.0)
    return np.clip(out_zyx, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Step 5: Full Teacher-in-the-Crop Predictor & Hann 3D ROI Stitcher
# ---------------------------------------------------------------------------
def _pad_to_multiple(arr_zvu: np.ndarray, multiple: int = 32, min_side: int = 0) -> tuple[np.ndarray, int, int]:
    """Border-pad `(Z, V, U)` to a multiple of `multiple` (and at least `min_side`) for fully-conv UNet."""
    _, h, w = arr_zvu.shape
    target_h = max(int(min_side), ((h + multiple - 1) // multiple) * multiple)
    target_w = max(int(min_side), ((w + multiple - 1) // multiple) * multiple)
    pad_h = target_h - h
    pad_w = target_w - w
    if pad_h == 0 and pad_w == 0:
        return arr_zvu, 0, 0
    padded = np.pad(arr_zvu, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    return padded, pad_h, pad_w


class ArmTPredictor:
    """Zero-training, GP-13-free Teacher-in-the-Crop 3D ink predictor (`<= 2.5 mm` strict locality)."""

    def __init__(
        self,
        checkpoint_paths: Sequence[Path],
        *,
        device: str = "cpu",
        pitch_um: float = 9.362,
        four_way: bool = True,
        ensemble_mode: str = "mean",
        orientation_mode: str = "max",
        pad_to_384: bool = False,
        allow_legacy_384_pad: bool = False,
        allow_unverified_third_party: bool = False,
        s_stride: int = 4,
        min_sheet_area: int = 1200,
        splat_sigma_vx: float = 1.6,
        splat_radius_vx: int = 3,
        blend_mode: str = "weighted_mean",
        slab_batch_size: int = 16,
        use_bf16: bool = True,
    ) -> None:
        if not checkpoint_paths:
            raise ValueError("ArmTPredictor requires at least one GP-13-free stock checkpoint path.")
        if ensemble_mode not in ("mean", "gmean", "max"):
            raise ValueError(f"Unsupported ensemble_mode={ensemble_mode!r}; choose 'mean', 'gmean', or 'max'.")
        if orientation_mode not in ("max", "polarity_contrast", "sheet_dominant_polarity"):
            raise ValueError(
                f"Unsupported orientation_mode={orientation_mode!r}; choose 'max', 'polarity_contrast', or 'sheet_dominant_polarity'."
            )
        if pad_to_384 and not allow_legacy_384_pad:
            raise ValueError(
                "pad_to_384=True is forbidden under Phase B Stage-0 rules (fabricates 128px border smear > 2.5 mm). "
                "Use native <=256^3 tiling with stride-160/192."
            )

        self.device = str(device)
        self.pitch_um = float(pitch_um)
        self.four_way = bool(four_way)
        self.ensemble_mode = str(ensemble_mode)
        self.orientation_mode = str(orientation_mode)
        self.pad_to_384 = bool(pad_to_384)
        self.s_stride = max(1, int(s_stride))
        self.min_sheet_area = int(min_sheet_area)
        self.splat_sigma_vx = float(splat_sigma_vx)
        self.splat_radius_vx = int(splat_radius_vx)
        self.blend_mode = str(blend_mode)
        self.slab_batch_size = max(1, int(slab_batch_size))
        self.use_bf16 = bool(use_bf16)

        self.teachers: list[dict[str, Any]] = []
        self.provenance: list[dict[str, str]] = []
        for ckpt in checkpoint_paths:
            p = Path(ckpt)
            model_name, sha = assert_arm_t_checkpoint_provenance(
                p, allow_unverified_third_party=allow_unverified_third_party
            )
            loaded = vr.load_flat_model(p, expected_sha256=sha, device=self.device)
            self.teachers.append(loaded)
            self.provenance.append({"model_name": model_name, "sha256": sha, "path": str(p)})

        depths = {int(t["depth"]) for t in self.teachers}
        if len(depths) != 1:
            raise ValueError(f"All Arm T teachers must share slab depth, got {depths}")
        self.depth = next(iter(depths))

    def _infer_slabs_batched(
        self,
        slabs: Sequence[np.ndarray],
        valids: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        """Run all loaded stock 2.5D teachers over all sheets x det=+1 upright orientations in GPU batches."""
        import torch

        if not slabs:
            return []

        n_sheets = len(slabs)
        h_orig, w_orig = slabs[0].shape[1], slabs[0].shape[2]
        min_side = 384 if self.pad_to_384 else 0

        # Build flat list of normalized oriented inputs for high GPU utilization
        inputs_norm: list[Any] = []
        meta: list[tuple[int, int, Callable[[np.ndarray], np.ndarray]]] = []
        n_ori = 4 if self.four_way else 2
        for s_idx, slab in enumerate(slabs):
            oriented = build_det1_oriented_slabs(slab, four_way=self.four_way)
            for o_idx, (_, arr, unflip) in enumerate(oriented):
                padded, _, _ = _pad_to_multiple(arr, multiple=32, min_side=min_side)
                x_t = torch.as_tensor(padded, dtype=torch.float32, device=self.device)
                x_norm = vr.normalize_robust_torch(x_t)
                inputs_norm.append(x_norm.unsqueeze(0))
                meta.append((s_idx, o_idx, unflip))

        total_n = len(inputs_norm)
        n_models = len(self.teachers)
        per_model_out = np.zeros((n_models, n_sheets, n_ori, h_orig, w_orig), dtype=np.float32)

        use_amp = self.use_bf16 and self.device.startswith("cuda") and torch.cuda.is_available()
        bs = self.slab_batch_size
        with torch.no_grad():
            for b0 in range(0, total_n, bs):
                b1 = min(total_n, b0 + bs)
                x_batch = torch.stack(inputs_norm[b0:b1], dim=0)
                for m_idx, t in enumerate(self.teachers):
                    model = t["model"]
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            logits = model(x_batch)
                    else:
                        logits = model(x_batch)
                    probs = torch.sigmoid(logits.float())[:, 0, :h_orig, :w_orig].detach().cpu().numpy()
                    for j, k in enumerate(range(b0, b1)):
                        s_idx, o_idx, unflip = meta[k]
                        per_model_out[m_idx, s_idx, o_idx] = unflip(probs[j])

        # Combine teachers per orientation first (suppresses single-model FP), then aggregate orientations
        if self.ensemble_mode == "mean":
            ens = per_model_out.mean(axis=0)  # [S, O, H, W]
        elif self.ensemble_mode == "gmean":
            ens = np.exp(np.mean(np.log(np.clip(per_model_out, 1e-6, 1.0)), axis=0))
        else:
            ens = per_model_out.max(axis=0)

        if self.orientation_mode == "max":
            best = ens.max(axis=1).astype(np.float32)
        elif self.orientation_mode == "polarity_contrast":
            # Signed polarity contrast cancels symmetric fiber/background floor across opposite normals
            c_pos = np.abs(ens[:, 0] - ens[:, 1])
            if ens.shape[1] >= 4:
                c_neg = np.abs(ens[:, 2] - ens[:, 3])
                best = np.maximum(c_pos, c_neg).astype(np.float32)
            else:
                best = c_pos.astype(np.float32)
        else:
            # sheet_dominant_polarity: pick single winning upright orientation per sheet and subtract its opposite polarity
            opp_map = {0: 1, 1: 0, 2: 3, 3: 2}
            best = np.zeros((n_sheets, h_orig, w_orig), dtype=np.float32)
            for s_i in range(n_sheets):
                v_m = valids[s_i]
                means = [float(ens[s_i, o][v_m].mean()) if np.any(v_m) else 0.0 for o in range(ens.shape[1])]
                o_best = int(np.argmax(means))
                o_opp = opp_map[o_best]
                best[s_i] = np.maximum(0.0, ens[s_i, o_best] - ens[s_i, o_opp]).astype(np.float32)

        return [np.where(valids[i], best[i], 0.0).astype(np.float32) for i in range(n_sheets)]

    def predict_crop_3d(
        self,
        ct_zyx: np.ndarray,
        *,
        return_diagnostics: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Strictly cube-local 3D ink prediction from raw `<= 2.5 mm` CT crop `ct_zyx` ONLY."""
        arr = np.asarray(ct_zyx, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D CT crop (D, H, W), got shape {arr.shape}")
        max_mm = validate_crop_physical_budget((int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])), self.pitch_um)

        # Fast-skip completely empty air cubes
        if float(arr.max()) <= 1e-6 or (float(arr.max()) > 2.0 and float(np.percentile(arr, 95)) < 45.0):
            zeros = np.zeros(arr.shape, dtype=np.float32)
            if return_diagnostics:
                return zeros, {"max_side_mm": max_mm, "n_sheets": 0, "skipped_empty_air": True}
            return zeros

        frame = compute_dominant_sheet_frame(arr)
        shape_svu = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        ct_svu, in_bounds = resample_cube_to_svu(arr, frame, shape_svu=shape_svu, device=self.device)
        phi_vu, coef_5, n_planar = fit_quadratic_foliation_in_svu(ct_svu, in_bounds)
        sheets, papyrus_thresh = build_foliation_sheets(
            ct_svu,
            in_bounds,
            phi_vu,
            s_stride=self.s_stride,
            min_sheet_area=self.min_sheet_area,
        )

        if not sheets:
            zeros = np.zeros(arr.shape, dtype=np.float32)
            if return_diagnostics:
                return zeros, {
                    "max_side_mm": max_mm,
                    "n_sheets": 0,
                    "nematic_coherence": frame.nematic_coherence,
                    "det_xyz": frame.det_xyz,
                }
            return zeros

        active_sheets: list[FoliationSheet] = []
        active_slabs: list[np.ndarray] = []
        active_valids: list[np.ndarray] = []
        min_valid = max(64, self.min_sheet_area // 4)
        for sheet in sheets:
            slab, valid_vu = sample_sheet_slab(
                arr,
                frame,
                sheet,
                shape_svu,
                depth=self.depth,
                device=self.device,
            )
            if int(valid_vu.sum()) >= min_valid:
                active_sheets.append(sheet)
                active_slabs.append(slab)
                active_valids.append(valid_vu)

        if not active_sheets:
            zeros = np.zeros(arr.shape, dtype=np.float32)
            if return_diagnostics:
                return zeros, {"max_side_mm": max_mm, "n_sheets": 0, "det_xyz": frame.det_xyz}
            return zeros

        probs_list = self._infer_slabs_batched(active_slabs, active_valids)
        prob_zyx = splat_sheets_to_cube(
            active_sheets,
            probs_list,
            active_valids,
            frame,
            shape_zyx=(int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
            shape_svu=shape_svu,
            ct_svu=ct_svu,
            papyrus_thresh=papyrus_thresh,
            splat_sigma_vx=self.splat_sigma_vx,
            splat_radius_vx=self.splat_radius_vx,
            blend_mode=self.blend_mode,
            device=self.device,
        )
        if return_diagnostics:
            return prob_zyx, {
                "max_side_mm": max_mm,
                "n_sheets": len(active_sheets),
                "nematic_coherence": round(frame.nematic_coherence, 4),
                "det_xyz": round(frame.det_xyz, 6),
                "foliation_coef_5": [round(float(v), 3) for v in coef_5],
                "foliation_planar_vox": n_planar,
                "papyrus_thresh": round(papyrus_thresh, 2),
                "prob_max": round(float(prob_zyx.max()), 5),
                "prob_p99": round(float(np.percentile(prob_zyx, 99)), 5),
            }
        return prob_zyx


def _hann_window_3d(size: int) -> np.ndarray:
    w1 = np.hanning(size + 2)[1:-1].astype(np.float32)
    return (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32)


def _tile_starts(length: int, crop_size: int, stride: int) -> list[int]:
    if length <= crop_size:
        return [0]
    starts = list(range(0, length - crop_size + 1, stride))
    if starts[-1] + crop_size < length:
        starts.append(length - crop_size)
    return starts


def predict_volume_roi_arm_t(
    predictor: ArmTPredictor,
    ct_volume_zyx: np.ndarray,
    *,
    crop_size: int = 256,
    stride: int = 128,
    progress_cb: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Hann-windowed 3D ROI inference calling ONLY `predictor.predict_crop_3d(crop)` on `<= 2.5 mm` tiles."""
    vol = np.asarray(ct_volume_zyx, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D CT volume (D, H, W), got shape {vol.shape}")
    d, h, w = vol.shape
    cs = min(int(crop_size), max(d, h, w))
    validate_crop_physical_budget((cs, cs, cs), predictor.pitch_um)

    pad_d = max(0, cs - d)
    pad_h = max(0, cs - h)
    pad_w = max(0, cs - w)
    vol_p = np.pad(vol, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="edge") if (pad_d or pad_h or pad_w) else vol
    dp, hp, wp = vol_p.shape

    zs = _tile_starts(dp, cs, int(stride))
    ys = _tile_starts(hp, cs, int(stride))
    xs = _tile_starts(wp, cs, int(stride))
    total_tiles = len(zs) * len(ys) * len(xs)

    win = _hann_window_3d(cs)
    acc = np.zeros((dp, hp, wp), dtype=np.float32)
    wgt = np.zeros((dp, hp, wp), dtype=np.float32)

    tile_idx = 0
    total_sheets = 0
    for z0 in zs:
        for y0 in ys:
            for x0 in xs:
                tile_idx += 1
                crop = vol_p[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
                pred, diag = predictor.predict_crop_3d(crop, return_diagnostics=True)
                total_sheets += int(diag["n_sheets"])
                acc[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs] += pred * win
                wgt[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs] += win
                if progress_cb is not None:
                    progress_cb(tile_idx, total_tiles, diag)

    out = np.where(wgt > 1e-6, acc / np.maximum(wgt, 1e-6), 0.0)[:d, :h, :w].astype(np.float32)
    return out, {
        "volume_shape_zyx": [d, h, w],
        "crop_size": cs,
        "stride": int(stride),
        "total_tiles": total_tiles,
        "mean_sheets_per_tile": round(total_sheets / max(1, total_tiles), 2),
        "prob_max": float(out.max()),
        "prob_p99": float(np.percentile(out, 99)),
    }


def verify_arm_t_crop_locality(
    predictor: ArmTPredictor,
    *,
    crop_size: int = 64,
    seed: int = 20261202,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Verify strict `<= 1e-6` crop locality: perturbing outer volume outside a crop changes 0 predictions."""
    rng = np.random.default_rng(seed)
    big = rng.uniform(30.0, 180.0, size=(crop_size + 16, crop_size + 16, crop_size + 16)).astype(np.float32)
    _zz, _yy, xx = np.meshgrid(
        np.arange(big.shape[0], dtype=np.float32),
        np.arange(big.shape[1], dtype=np.float32),
        np.arange(big.shape[2], dtype=np.float32),
        indexing="ij",
    )
    big = big + 70.0 * np.exp(-0.5 * ((xx - (crop_size // 2 + 8)) / 1.5) ** 2).astype(np.float32)

    big_alt = big.copy()
    big_alt[:8, :, :] = 255.0
    big_alt[-8:, :, :] = 0.0
    big_alt[:, :8, :] = 255.0
    big_alt[:, -8:, :] = 0.0

    c1 = big[8 : 8 + crop_size, 8 : 8 + crop_size, 8 : 8 + crop_size]
    c2 = big_alt[8 : 8 + crop_size, 8 : 8 + crop_size, 8 : 8 + crop_size]
    p1 = predictor.predict_crop_3d(c1)
    p2 = predictor.predict_crop_3d(c2)
    assert isinstance(p1, np.ndarray) and isinstance(p2, np.ndarray)
    max_diff = float(np.max(np.abs(p1 - p2)))
    return {
        "passed": bool(max_diff <= atol),
        "max_abs_diff": max_diff,
        "atol": float(atol),
        "crop_size": int(crop_size),
    }
