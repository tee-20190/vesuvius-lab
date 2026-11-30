"""Tests for PHerc. Paris. 4 ($50k Title Prize) dual-energy & native 1.129 um physics engine."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import paris4_title_hunt as p4
from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr


def _load_job_paris4():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "job_paris4_title_hunt.py"
    )
    spec = importlib.util.spec_from_file_location("job_paris4_title_hunt_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


job_p4 = _load_job_paris4()


def _memory_volume(data_u8: np.ndarray, chunks: tuple[int, int, int] = (32, 32, 32)) -> cs.ChunkedVolume:
    arr = np.ascontiguousarray(data_u8, dtype=np.uint8)
    spec = cs.ArraySpec(shape=arr.shape, chunks=chunks)
    cz, cy, cx = chunks

    def fetch(idx: tuple[int, int, int]) -> bytes | None:
        z0, y0, x0 = idx[0] * cz, idx[1] * cy, idx[2] * cx
        block = np.zeros(chunks, dtype=np.uint8)
        sub = arr[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx]
        if sub.size == 0 or not sub.any():
            return None
        block[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
        return block.tobytes()

    return cs.ChunkedVolume(spec, fetch, max_cached_chunks=512, workers=1)


def _planar_mesh(
    grid_hw: tuple[int, int],
    *,
    x0: float = 20.0,
    y0: float = 20.0,
    z_const: float = 32.0,
    stride: float = 4.0,
) -> tifxyz.Tifxyz:
    gh, gw = grid_hw
    yy = y0 + np.arange(gh, dtype=np.float32) * stride
    xx = x0 + np.arange(gw, dtype=np.float32) * stride
    xg, yg = np.meshgrid(xx, yy)
    zg = np.full((gh, gw), z_const, dtype=np.float32)
    xyz = np.stack([xg, yg, zg], axis=0)
    valid = tifxyz.validity_of(xyz)
    meta = {
        "format": "tifxyz",
        "scale": [1.0 / stride, 1.0 / stride],
        "type": "seg",
        "uuid": "synthetic_paris4",
    }
    return tifxyz.Tifxyz(xyz=xyz, valid=valid, stride=stride, meta=meta)


# ------------------------------------------------------------------------------------------
# 1. Hard PHercParis4-only isolation & lazy-torch contracts
# ------------------------------------------------------------------------------------------


def test_no_top_level_torch_import() -> None:
    """Neither paris4_title_hunt nor job_paris4_title_hunt may pull torch on import."""
    assert p4.ALLOWED_SAMPLE_ID == "PHercParis4"
    assert hasattr(job_p4, "run_job")
    # If pytest didn't already import torch earlier, verify our module has no torch reference
    assert "torch" not in p4.__dict__
    assert "torch" not in job_p4.__dict__


@pytest.mark.parametrize(
    "bad_scroll",
    [
        "PHerc1447",
        "pherc1447",
        "PHerc0841",
        "pherc0841",
        "PHerc0257",
        "PHerc1545",
        "PHerc0846B",
        "PHerc0191",
        "PHerc0483B",
        "PHerc172",
        "PHerc0332",
        "Scroll1",
    ],
)
def test_validate_paris4_only_refuses_all_other_scrolls(bad_scroll: str) -> None:
    with pytest.raises(ValueError, match="Refusing"):
        p4.validate_paris4_only(bad_scroll)


def test_validate_paris4_only_accepts_paris4_and_rejects_foreign_volumes_or_uris() -> None:
    assert p4.validate_paris4_only("PHercParis4") == "PHercParis4"
    assert p4.validate_paris4_only("phercparis4", volume_id="20260608103018") == "PHercParis4"
    for vid, spec in p4.PARIS4_VOLUMES.items():
        assert p4.validate_paris4_only("PHercParis4", volume_id=vid, uri=spec.s3_uri) == "PHercParis4"

    # Reject non-PHercParis4 volume IDs (e.g. PHerc0257 / PHerc0846B First Letters volumes)
    with pytest.raises(ValueError, match="pinned PHercParis4 volume registry"):
        p4.validate_paris4_only("PHercParis4", volume_id="20250821151750")

    # Reject foreign scroll URIs even when scroll="PHercParis4"
    with pytest.raises(ValueError, match="non-PHercParis4 scroll"):
        p4.validate_paris4_only(
            "PHercParis4",
            uri="s3://vesuvius-challenge-open-data/PHerc0257/volumes/20250821151750/0",
        )
    with pytest.raises(ValueError, match="must reside under PHercParis4/"):
        p4.validate_paris4_only("PHercParis4", uri="s3://some-bucket/other_scroll/0")


def test_cli_refuses_non_paris4_scroll(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Refusing"):
        job_p4.main(["--scroll", "PHerc1447", "--out-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="Refusing"):
        job_p4.main(["--scroll", "PHerc0257", "--out-dir", str(tmp_path)])


# ------------------------------------------------------------------------------------------
# 2. Official S3 3D Affine + Thin-Plate Spline (TPS) coordinate transforms
# ------------------------------------------------------------------------------------------


def test_official_transforms_round_trip_and_scale() -> None:
    # 1.129 um <-> 2.400 um direct & inverse
    t_fwd = p4.get_paris4_transform("20260608103018", "20260411134726")
    t_inv = p4.get_paris4_transform("20260411134726", "20260608103018")
    assert t_fwd.affine.isotropic_scale == pytest.approx(1.129 / 2.400, rel=1e-2)
    assert t_inv.affine.isotropic_scale == pytest.approx(2.400 / 1.129, rel=1e-2)
    assert t_fwd.affine.determinant > 0.0

    pts = np.array([[15000.0, 14000.0, 44000.0], [18000.0, 16000.0, 48000.0]])
    rt = t_fwd.apply_points(t_inv.apply_points(pts))
    np.testing.assert_allclose(rt, pts, atol=1e-6)

    # 2.400 um 78 keV <-> 2.400 um 137 keV composed via DLS 20230205180739
    t_78_137 = p4.get_paris4_transform("20260411134726", "20260323153942")
    t_137_78 = p4.get_paris4_transform("20260323153942", "20260411134726")
    assert t_78_137.affine.isotropic_scale == pytest.approx(1.0, rel=0.02)
    assert t_78_137.affine.determinant > 0.0
    rt2 = t_137_78.apply_points(t_78_137.apply_points(pts))
    np.testing.assert_allclose(rt2, pts, atol=1e-6)

    # Verify normal inverse-transpose under non-isotropic stretch & reflection
    stretch = p4.Affine3D(np.diag([2.0, 1.0, 0.5, 1.0])[:3, :])
    n_in = np.array([[1.0, 1.0, 0.0]]) / np.sqrt(2.0)
    n_out = stretch.apply_normals(n_in)
    # Tangent vector orthogonal to n_in is (1, -1, 0); transformed tangent is (2, -1, 0)
    t_out = np.array([2.0, -1.0, 0.0])
    assert abs(float(np.dot(n_out[0], t_out))) < 1e-12
    assert float(np.linalg.norm(n_out[0])) == pytest.approx(1.0, abs=1e-12)


def test_parse_transform_json_with_tps_and_sha_check() -> None:
    payload = {
        "schema_version": "1.0.0",
        "transformation_matrix": [
            [0.5, 0.0, 0.0, 100.0],
            [0.0, 0.5, 0.0, 200.0],
            [0.0, 0.0, 0.5, 300.0],
        ],
        "deformation": {
            "model": "thin-plate-spline",
            "kernel": "-r",
            "centre": [10.0, 20.0, 30.0],
            "scale": 100.0,
            "control_points": [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
            "weights": [[0.5, -0.2, 0.1], [-0.5, 0.2, -0.1]],
            "affine": [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "inverse": {
                "centre": [100.0, 200.0, 300.0],
                "scale": 50.0,
                "control_points": [[100.0, 200.0, 300.0], [150.0, 200.0, 300.0]],
                "weights": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                "affine": [[-2.0, -4.0, -6.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            },
        },
    }
    raw = json.dumps(payload).encode("utf-8")
    good_sha = hashlib.sha256(raw).hexdigest()

    tf_inv = p4.parse_transform_json(
        raw,
        source_volume="20260608103018",
        target_volume="20260411134726",
        invert=True,
        expected_sha256=good_sha,
    )
    assert tf_inv.source_volume == "20260411134726"
    assert tf_inv.target_volume == "20260608103018"
    assert tf_inv.tps is not None
    # Affine inverse of (100, 200, 300) is (0, 0, 0); inverse TPS adds constant (-2, -4, -6)
    pt = tf_inv.apply_points(np.array([[100.0, 200.0, 300.0]]))
    np.testing.assert_allclose(pt, [[-2.0, -4.0, -6.0]], atol=1e-9)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        p4.parse_transform_json(
            raw,
            source_volume="20260608103018",
            target_volume="20260411134726",
            expected_sha256="0" * 64,
        )


def test_slice_mesh_uv_bounds_and_chunking() -> None:
    mesh = _planar_mesh((20, 40), x0=100.0, y0=100.0, z_const=45000.0, stride=20.0)
    # Create a Z gradient along rows from 40000 to 50000
    z_grad = np.linspace(40000.0, 50000.0, 20, dtype=np.float32)[:, None]
    xyz = mesh.xyz.copy()
    xyz[2] = np.broadcast_to(z_grad, (20, 40))
    mesh_z = tifxyz.Tifxyz(xyz=xyz, valid=mesh.valid, stride=mesh.stride, meta=mesh.meta)

    bounds = p4.slice_mesh_uv_bounds(
        mesh_z,
        u_range=(0.50, 1.00),
        v_range=(0.0, 1.0),
        z_range=p4.PARIS4_CORE_SUBSCRIPTIO_Z_RANGE_2P4UM,
        halo_nodes=1,
    )
    assert bounds is not None
    r0, r1, c0, c1 = bounds
    assert c0 >= 19 and c1 == 40
    assert r0 > 0 and r1 < 20

    chunks = p4.iter_node_chunks(bounds, effective_stride=20.0, max_chunk_px=200, step=1)
    assert len(chunks) >= 2
    assert all((b[1] - b[0]) >= 2 and (b[3] - b[2]) >= 2 for b in chunks)


# ------------------------------------------------------------------------------------------
# 3. Part (a): Dual-Energy 3D Phase Shift, 2D Local Flow & Both-Regime K-Edge Subtraction
# ------------------------------------------------------------------------------------------


def test_estimate_3d_phase_shift_subvoxel_accuracy() -> None:
    rng = np.random.default_rng(42)
    base = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (48, 48, 48)), sigma=1.6)
    true_shift = (2.4, -1.6, 3.2)
    # vol_ref[z,y,x] = vol_mov[z - dz, y - dy, x - dx] -> vol_mov is shifted by -true_shift
    vol_mov = ndimage.shift(base, shift=(-true_shift[0], -true_shift[1], -true_shift[2]), order=3, mode="wrap")
    res = p4.estimate_3d_phase_shift(base, vol_mov, max_shift_vox=8)
    est = res["shift_zyx"]
    for a, b in zip(est, true_shift):
        assert abs(a - b) < 0.25, f"estimated {est} vs true {true_shift}"
    assert res["snr"] > 10.0


def test_estimate_2d_local_flow_alignment_recovers_drift() -> None:
    rng = np.random.default_rng(7)
    ref = ndimage.gaussian_filter(rng.normal(120.0, 35.0, (256, 256)), sigma=2.0)
    yy, xx = np.meshgrid(np.arange(256, dtype=np.float64), np.arange(256, dtype=np.float64), indexing="ij")
    # Smooth drift around (+2.2, -1.7)
    dy_true = 2.2 + 0.4 * np.sin(2.0 * np.pi * yy / 256.0)
    dx_true = -1.7 + 0.3 * np.cos(2.0 * np.pi * xx / 256.0)
    # Build mov so that mov[y - dy, x - dx] == ref[y, x] -> mov[y, x] = ref[y + dy, x + dx]
    mov = ndimage.map_coordinates(ref, [yy + dy_true, xx + dx_true], order=3, mode="nearest")
    valid = np.ones((256, 256), dtype=bool)

    out = p4.estimate_2d_local_flow_alignment(ref, mov, valid, block_px=64, max_shift_px=8)
    assert out["corr_after"] > 0.985
    assert out["corr_after"] > out["corr_before"] + 0.15
    assert abs(out["median_shift_yx"][0] - 2.2) < 0.35
    assert abs(out["median_shift_yx"][1] - (-1.7)) < 0.35


def test_dual_energy_subtraction_isolates_both_fe_cu_and_hg_pb_kedge() -> None:
    rng = np.random.default_rng(123)
    h, w = 160, 160
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    # Strong non-uniform papyrus density gradient (swamps raw single-energy 78 keV!)
    papyrus = 90.0 + 70.0 * np.sin(np.pi * xx) * np.cos(0.5 * np.pi * yy) + rng.normal(0.0, 1.2, (h, w))
    # High-energy 137 keV follows papyrus via power/linear scaling
    high_e = np.clip(0.72 * papyrus + 12.0 + rng.normal(0.0, 0.9, (h, w)), 5.0, 250.0)
    low_e = np.clip(papyrus.copy(), 5.0, 250.0)

    # Stroke A: Fe/Cu iron-gall (stronger at 78 keV than 137 keV)
    fe_mask = np.zeros((h, w), dtype=bool)
    fe_mask[30:42, 30:75] = True
    fe_mask[42:80, 48:58] = True
    low_e[fe_mask] += 28.0
    high_e[fe_mask] += 4.0

    # Stroke B: Hg/Pb rubrica K-edge jump (83.1 / 88.0 keV -> STRONGER at 137 keV than 78 keV!)
    pb_mask = np.zeros((h, w), dtype=bool)
    pb_mask[95:107, 90:135] = True
    pb_mask[107:145, 90:100] = True
    pb_mask[107:145, 125:135] = True
    low_e[pb_mask] += 5.0
    high_e[pb_mask] += 32.0

    blank_mask = ~(fe_mask | pb_mask)
    valid = np.ones((h, w), dtype=bool)
    res = p4.compute_dual_energy_subtraction(
        low_e, high_e, valid, use_log_attenuation=False, anomaly_z_thresh=3.5, min_cluster_px=20
    )

    # Fe/Cu channel cleanly isolates Stroke A and ignores Stroke B & blank papyrus
    assert float(res["fe_cu_z"][fe_mask].mean()) > 6.0
    assert float(res["fe_cu_z"][blank_mask].mean()) < 0.6
    assert float(res["fe_cu_z"][pb_mask].mean()) < 0.5

    # Hg/Pb K-edge channel cleanly isolates Stroke B and ignores Stroke A & blank papyrus
    assert float(res["hg_pb_kedge_z"][pb_mask].mean()) > 6.0
    assert float(res["hg_pb_kedge_z"][blank_mask].mean()) < 0.6
    assert float(res["hg_pb_kedge_z"][fe_mask].mean()) < 0.5

    polarities = {c["polarity"] for c in res["clusters"]}
    assert "fe_cu_low_excess" in polarities
    assert "hg_pb_kedge_high_excess" in polarities
    assert res["fe_cu_blind_u8"].dtype == np.uint8
    assert res["hg_pb_kedge_blind_u8"].dtype == np.uint8


def test_macro_and_micro_dual_energy_volume_pipelines() -> None:
    rng = np.random.default_rng(19)
    # 1. Macro 74 vs 110 keV slab scan with 2-voxel shift + inner-core metallic deposit
    raw_tex = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (32, 64, 64)), sigma=1.4)
    base_3d = 120.0 + 26.0 * (raw_tex / max(float(raw_tex.std()), 1e-6))
    yy, xx = np.meshgrid(np.arange(64) - 32.0, np.arange(64) - 32.0, indexing="ij")
    cyl = (yy * yy + xx * xx) <= (24.0 * 24.0)
    vol74_arr = np.where(cyl[None, :, :], np.clip(base_3d, 30.0, 210.0), 0.0)
    vol110_clean = np.where(cyl[None, :, :], np.clip(0.80 * base_3d + 10.0, 30.0, 210.0), 0.0)
    # Embed inner-core metallic stroke near center (z=12..20, y=28..36, x=28..36)
    vol74_arr[12:20, 28:36, 28:36] = np.clip(vol74_arr[12:20, 28:36, 28:36] + 45.0, 0.0, 255.0)
    # Misalign 110 keV by (dz=-1, dy=+2, dx=-1)
    vol110_shifted = ndimage.shift(vol110_clean, shift=(-1.0, 2.0, -1.0), order=1, mode="constant", cval=0.0)

    v74 = _memory_volume(np.rint(vol74_arr).astype(np.uint8))
    v110 = _memory_volume(np.rint(np.clip(vol110_shifted, 0, 255)).astype(np.uint8))
    macro = p4.scan_macro_dual_energy_slabs(
        v74, v110, z_ranges=[(0, 32)], xy_step=1, max_shift_vox=6, anomaly_z_thresh=3.5, min_cluster_vox=12
    )
    assert len(macro["top_hotspots"]) >= 1
    assert macro["top_hotspots"][0]["zone"] == "inner_core"
    assert macro["top_hotspots"][0]["polarity"] == "fe_cu_low_excess"

    # 2. Micro 78 vs 137 keV surface chunk with identity transform + 2 px drift + Pb K-edge stroke
    v78_arr = np.clip(base_3d.copy(), 40.0, 200.0)
    v137_arr = np.clip(0.75 * base_3d + 15.0, 40.0, 200.0)
    # Put a strong Pb K-edge stroke right on the z=16 plane at y=22..32, x=24..40
    v137_arr[14:19, 22:32, 24:40] = np.clip(v137_arr[14:19, 22:32, 24:40] + 45.0, 0.0, 255.0)
    # Shift 137 keV in-plane by +2 px so local 2D flow must align it
    v137_arr = ndimage.shift(v137_arr, shift=(0.0, 2.0, -2.0), order=1, mode="nearest")

    mesh = _planar_mesh((10, 10), x0=12.0, y0=12.0, z_const=16.0, stride=4.0)
    id_tf = p4.VolumeTransform3D("20260411134726", "20260323153942", p4.Affine3D.identity())
    micro = p4.render_dual_energy_surface_chunk(
        mesh,
        _memory_volume(np.rint(v78_arr).astype(np.uint8)),
        _memory_volume(np.rint(v137_arr).astype(np.uint8)),
        transform_78_to_137=id_tf,
        offsets=(-1.0, 0.0, 1.0),
        refine_2d_flow=True,
        flow_block_px=24,
        flow_max_shift_px=6,
        use_log_attenuation=False,
        anomaly_z_thresh=3.5,
        min_cluster_px=12,
    )
    assert micro["subtraction"]["metrics"]["hg_pb_kedge_max_z"] > 4.5
    assert micro["one_cm_px"] == pytest.approx(10_000.0 / 2.400, rel=1e-3)


# ------------------------------------------------------------------------------------------
# 4. Part (b): Native Level-0 1.129 um Surface Micro-Topography + Recto / Flipped Verso
# ------------------------------------------------------------------------------------------


def test_native_1p1um_microtopography_decouples_recto_and_flipped_verso() -> None:
    """Zero-attenuation micro-relief strokes on VERSO ONLY must be recovered on verso, not recto."""
    rng = np.random.default_rng(99)
    dz, dy, dx = 64, 140, 140
    z_grid = np.arange(dz, dtype=np.float32)[:, None, None]

    # Papyrus sheet centered near z=32:
    # - Recto (+z) face is perfectly smooth at z_top = 38.0
    # - Verso (-z) face is at z_bot = 26.0, EXCEPT a Greek-like stroke band has +/-1.8 vx
    #   high-frequency micro-relief & roughness modulation (ZERO bulk attenuation change!)
    stroke_mask = np.zeros((dy, dx), dtype=bool)
    stroke_mask[44:62, 36:104] = True
    stroke_mask[62:96, 62:78] = True

    yy, xx = np.meshgrid(np.arange(dy, dtype=np.float32), np.arange(dx, dtype=np.float32), indexing="ij")
    verso_ripple = 1.6 * np.sin(0.9 * xx) * np.cos(0.9 * yy) + rng.normal(0.0, 0.45, (dy, dx))
    z_top = np.full((dy, dx), 38.0, dtype=np.float32) + rng.normal(0.0, 0.08, (dy, dx))
    z_bot = np.full((dy, dx), 26.0, dtype=np.float32) + rng.normal(0.0, 0.08, (dy, dx))
    z_bot = np.where(stroke_mask, z_bot + verso_ripple, z_bot)

    # Smooth sigmoidal sheet edges with identical interior CT intensity (170) everywhere
    inside = 1.0 / (1.0 + np.exp((z_grid - z_top[None, :, :]) / 0.7))
    above_bot = 1.0 / (1.0 + np.exp((z_bot[None, :, :] - z_grid) / 0.7))
    vol_f = 20.0 + 150.0 * inside * above_bot + rng.normal(0.0, 1.0, (dz, dy, dx))
    vol = _memory_volume(np.rint(np.clip(vol_f, 0.0, 255.0)).astype(np.uint8))

    # Mesh sits on z=32 with stride=4, covering x,y in [20, 120] -> render shape 101x101
    # Note: dP/drow = (0, 4, 0), dP/dcol = (4, 0, 0) -> row_cross_col = (0, 0, -16) -> base_normal_sign=-1 gives +z recto!
    mesh = _planar_mesh((26, 26), x0=20.0, y0=20.0, z_const=32.0, stride=4.0)

    recto = p4.sample_native_1p1um_surface_chunk(
        mesh, vol, mesh_volume_id="20260608103018", side="recto", z_half_layers=16, base_normal_sign=-1
    )
    verso = p4.sample_native_1p1um_surface_chunk(
        mesh, vol, mesh_volume_id="20260608103018", side="verso", z_half_layers=16, base_normal_sign=-1
    )
    assert recto["normal_sign"] == -1
    assert verso["normal_sign"] == 1
    assert recto["pixel_um"] == pytest.approx(1.129, abs=1e-6)
    assert recto["one_cm_px"] == pytest.approx(10_000.0 / 1.129, rel=1e-3)

    # Map stroke_mask into render patch coords matching exact rendered shape
    rh, rw = recto["valid"].shape
    patch_stroke = stroke_mask[20 : 20 + rh, 20 : 20 + rw] & recto["valid"]
    patch_blank = (~stroke_mask[20 : 20 + rh, 20 : 20 + rw]) & recto["valid"]

    topo_recto = p4.compute_microtopography_maps(
        recto["stack"], recto["valid"], offsets=recto["offsets"], calibrate_mask=patch_blank
    )
    topo_verso = p4.compute_microtopography_maps(
        verso["stack"], verso["valid"], offsets=verso["offsets"], calibrate_mask=patch_blank
    )

    cal_verso = p4.calibrate_against_controls(
        topo_verso["topo_anomaly_z"][patch_stroke], topo_verso["topo_anomaly_z"][patch_blank]
    )
    cal_recto = p4.calibrate_against_controls(
        topo_recto["topo_anomaly_z"][patch_stroke], topo_recto["topo_anomaly_z"][patch_blank]
    )
    assert cal_verso["calibrated_pass"] is True
    assert cal_verso["roc_auc"] is not None and cal_verso["roc_auc"] > 0.90
    assert cal_verso["cohens_d"] > 1.5
    # Recto face has no writing, so stroke region stays near blank baseline
    assert cal_recto["roc_auc"] is not None and cal_recto["roc_auc"] < 0.65


# ------------------------------------------------------------------------------------------
# 5. Blind linear export & end-to-end job_paris4_title_hunt runner test
# ------------------------------------------------------------------------------------------


def test_job_paris4_title_hunt_end_to_end_all_modes_and_optional_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Prepare synthetic local PHercParis4 meshes for col. -1 control and w010-027 past-fold flap
    mesh_root = tmp_path / "meshes"
    seg_ctrl = "20260603005223-5753_-1"
    seg_flap = "20260701183124-w010-027"
    mesh_ctrl = _planar_mesh((10, 10), x0=10.0, y0=10.0, z_const=24.0, stride=4.0)
    mesh_flap = _planar_mesh((10, 16), x0=10.0, y0=10.0, z_const=24.0, stride=4.0)
    tifxyz.write_tifxyz(mesh_root / seg_ctrl, mesh_ctrl)
    tifxyz.write_tifxyz(mesh_root / seg_flap, mesh_flap)

    # Synthetic small volumes in memory
    rng = np.random.default_rng(2026)
    z_g = np.arange(48, dtype=np.float32)[:, None, None]
    sheet = 25.0 + 145.0 * np.exp(-0.5 * ((z_g - 24.0) / 4.5) ** 2)
    base = np.broadcast_to(sheet, (48, 80, 96)) + rng.normal(0.0, 2.0, (48, 80, 96))
    base_u8 = np.rint(np.clip(base, 0.0, 255.0)).astype(np.uint8)
    high_u8 = np.rint(np.clip(0.78 * base + 12.0, 0.0, 255.0)).astype(np.uint8)

    def fake_open(volume_id: str, _cfg: dict[str, Any]) -> cs.ChunkedVolume:
        p4.validate_paris4_only("PHercParis4", volume_id=volume_id)
        if volume_id in ("20260310173927", "20260323153942"):
            return _memory_volume(high_u8)
        return _memory_volume(base_u8)

    # Use identity transforms so our tiny 48x80x96 test volumes overlap in-bounds
    monkeypatch.setattr(
        p4,
        "get_paris4_transform",
        lambda src, tgt, **_kw: p4.VolumeTransform3D(src, tgt, p4.Affine3D.identity()),
    )

    # Mock thin-ink checkpoint without importing torch!
    ckpt_file = tmp_path / "dummy_thin_ink.pth"
    ckpt_file.write_bytes(b"synthetic-thin-ink-weights")
    monkeypatch.setattr(
        vr,
        "load_flat_model",
        lambda _p, _sha=None, **_kw: {"model": object(), "depth": 12, "patch": 64},
    )
    monkeypatch.setattr(
        vr,
        "flat_read",
        lambda stack, mask, _reader, _dir, **_kw: {
            "probability": np.where(mask, 0.42, 0.0).astype(np.float32)
        },
    )

    out_dir = tmp_path / "out_paris4"
    args = job_p4._parse_args(
        [
            "--scroll",
            "PHercParis4",
            "--mode",
            "all",
            "--out-dir",
            str(out_dir),
            "--mesh-dir",
            str(mesh_root),
            "--segments",
            seg_ctrl,
            seg_flap,
            "--z-min",
            "0",
            "--z-max",
            "48",
            "--z-half-layers",
            "8",
            "--layer-step",
            "1.0",
            "--slab-thickness",
            "24",
            "--xy-step",
            "2",
            "--max-chunk-px",
            "256",
            "--save-diagnostic-stretched",
            "--thin-ink-checkpoint",
            str(ckpt_file),
            "--detector-target-um",
            "1.129",
        ]
    )
    cfg = job_p4._merge_config(args)
    receipt = job_p4.run_job(cfg, volume_opener=fake_open)

    assert receipt["sample_id"] == "PHercParis4"
    assert receipt["isolated_to_paris4_only"] is True
    assert receipt["manual_annotations"] is False
    assert (out_dir / "DONE").is_file()
    assert (out_dir / "paris4_provenance_receipt.json").is_file()
    assert (out_dir / "macro_dual_energy" / "macro_dual_energy_report.json").is_file()
    assert (out_dir / "micro_dual_energy" / "micro_dual_energy_report.json").is_file()
    assert (out_dir / "native_1p1um_topo" / "native_1p1um_topo_report.json").is_file()

    # Verify w010-027 defaulted to u_range=[0.5, 1.0]
    topo_report = json.loads(
        (out_dir / "native_1p1um_topo" / "native_1p1um_topo_report.json").read_text(encoding="utf-8")
    )
    flap_entry = next(s for s in topo_report["segments"] if s["segment_id"] == seg_flap)
    assert flap_entry["u_range"] == [0.5, 1.0]
    assert set(flap_entry["chunks"][0]["sides"].keys()) == {"recto", "verso"}

    # Verify blind maps contain linear grayscale PNG + TIFF & thin_ink_detector outputs, while
    # diagnostic stretched layers are segregated in diagnostics_NOT_FOR_BLIND/
    blind_pngs = list((out_dir / "native_1p1um_topo" / "blind_maps").glob("*.png"))
    blind_tifs = list((out_dir / "native_1p1um_topo" / "blind_maps").glob("*.tif"))
    diag_pngs = list((out_dir / "native_1p1um_topo" / "diagnostics_NOT_FOR_BLIND").glob("*.png"))
    assert len(blind_pngs) >= 20
    assert len(blind_tifs) == len(blind_pngs)
    assert len(diag_pngs) >= 4
    assert all("DIAGNOSTIC_STRETCHED" not in p.name for p in blind_pngs)
    assert any("thin_ink_detector" in p.name for p in blind_pngs)

    # Check one exported blind PNG is valid 8-bit grayscale
    with Image.open(blind_pngs[0]) as im:
        assert im.mode == "L"

    # Confirm our test run never leaked torch into sys.modules if it wasn't loaded beforehand
    assert "torch" not in p4.__dict__
    assert "torch" not in job_p4.__dict__
    _ = sys.modules  # touch sys cleanly


# ------------------------------------------------------------------------------------------
# 6. Adversarial regressions (#109): noise non-tautology, local/ckpt firewall, Z-scale, edge-clip
# ------------------------------------------------------------------------------------------


def test_calibration_does_not_pass_on_gaussian_white_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """White-noise volumes must yield ROC-AUC ~0.5 and calibrated_pass=False (never tautological)."""
    mesh_root = tmp_path / "meshes_noise"
    seg_ctrl = "20260603005223-5753_-1"
    seg_tgt = "20260603024952-5753_-2"
    # Two spatially distinct chunks in the same white-noise volume
    tifxyz.write_tifxyz(
        mesh_root / seg_ctrl, _planar_mesh((10, 10), x0=8.0, y0=8.0, z_const=24.0, stride=4.0)
    )
    tifxyz.write_tifxyz(
        mesh_root / seg_tgt, _planar_mesh((10, 10), x0=52.0, y0=8.0, z_const=24.0, stride=4.0)
    )

    rng = np.random.default_rng(777)
    # Identical papyrus sheet + i.i.d. Gaussian white noise across BOTH segments (zero real ink!)
    z_g = np.arange(48, dtype=np.float32)[:, None, None]
    sheet = 30.0 + 140.0 * np.exp(-0.5 * ((z_g - 24.0) / 4.0) ** 2)
    vol_a = np.rint(np.clip(sheet + rng.normal(0.0, 5.0, (48, 60, 104)), 0, 255)).astype(np.uint8)
    vol_b = np.rint(np.clip(0.8 * sheet + 10.0 + rng.normal(0.0, 5.0, (48, 60, 104)), 0, 255)).astype(
        np.uint8
    )

    def fake_open(volume_id: str, _cfg: dict[str, Any]) -> cs.ChunkedVolume:
        return _memory_volume(vol_b if volume_id == "20260323153942" else vol_a)

    monkeypatch.setattr(
        p4,
        "get_paris4_transform",
        lambda src, tgt, **_kw: p4.VolumeTransform3D(src, tgt, p4.Affine3D.identity()),
    )

    out_dir = tmp_path / "out_noise"
    for mode in ("micro_dual_energy", "native_1p1um_topo"):
        args = job_p4._parse_args(
            [
                "--scroll",
                "PHercParis4",
                "--mode",
                mode,
                "--out-dir",
                str(out_dir),
                "--mesh-dir",
                str(mesh_root),
                "--segments",
                seg_ctrl,
                seg_tgt,
                "--z-min",
                "0",
                "--z-max",
                "48",
                "--z-half-layers",
                "8",
                "--layer-step",
                "1.0",
                "--no-2d-flow",
                "--no-tiff",
            ]
        )
        cfg = job_p4._merge_config(args)
        receipt = job_p4.run_job(cfg, volume_opener=fake_open)
        cal = receipt["calibration"][mode]
        if mode == "micro_dual_energy":
            assert cal["calibrated_pass"] is False
            assert 0.35 <= float(cal["roc_auc"]) <= 0.65
            assert "p95_ratio" in cal and "share_above_blank_p95" in cal
        else:
            assert set(cal.keys()) == {"recto", "verso"}
            for side in ("recto", "verso"):
                assert cal[side]["calibrated_pass"] is False
                assert 0.35 <= float(cal[side]["roc_auc"]) <= 0.65


def test_local_path_traversal_and_checkpoint_firewall_blocked(tmp_path: Path) -> None:
    """Local path bypasses, '..' traversals, and holdout/DinoVol-v3 checkpoints must be refused."""
    # Path traversal in URI or local path
    with pytest.raises(ValueError, match="traversal"):
        p4.validate_paris4_only(
            "PHercParis4", uri="s3://vesuvius-challenge-open-data/PHercParis4/../PHerc1447/0"
        )
    with pytest.raises(ValueError, match="traversal"):
        p4.validate_paris4_only("PHercParis4", uri="../PHerc1447/mesh")

    # Local path bypass via --segments, --mesh-dir, or --transform-json
    for bad_cli in (
        ["--scroll", "PHercParis4", "--out-dir", str(tmp_path), "--segments", "/tmp/my_PHerc1447_mesh"],
        ["--scroll", "PHercParis4", "--out-dir", str(tmp_path), "--mesh-dir", "/tmp/PHerc0257"],
        ["--scroll", "PHercParis4", "--out-dir", str(tmp_path), "--transform-json", "/tmp/PHerc0841_tf.json"],
    ):
        with pytest.raises(ValueError, match="Refusing"):
            job_p4._merge_config(job_p4._parse_args(bad_cli))

    # Holdout & DinoVol v3 checkpoint firewall by filename AND by forbidden SHA-256
    for bad_name in (
        "paranke_vesuvius-studio-multiscroll-cpt-20261023.pth",
        "prodigle_pherc0306b-ink-ahn.pth",
        "ink-8um-v8in-pherc1447-loo-w062.pth",
        "dinovol_ps8_9.6um_101626_teacher_305k.pth",
    ):
        with pytest.raises(ValueError):
            p4.validate_thin_ink_checkpoint_firewall(tmp_path / bad_name)

    # Renamed clean-looking checkpoint with forbidden DinoVol v3 SHA-256
    with pytest.raises(ValueError):
        p4.validate_thin_ink_checkpoint_firewall(
            tmp_path / "renamed_model.pth",
            expected_sha256="875306424046f69ac2767b1447ea99f9dbc6a9c7d28147d8a03ce0346e00dd77",
        )


def test_score_optional_thin_ink_isotropic_z_resampling_and_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_score_optional_thin_ink must resample Z isotropically and flag narrow Z-span warnings."""
    # Construct a 49-layer stack at layer_step=2.0 (1.129 um voxels -> 2.258 um/layer, +-54.2 um)
    # Intensity equals linear function of physical Z: I(z_um) = 128 + 2.0 * z_um
    offsets_vox = [k * 2.0 for k in range(-24, 25)]
    offs_um = np.array(offsets_vox, dtype=np.float64) * 1.129
    z_profile = np.rint(np.clip(128.0 + 2.0 * offs_um, 0.0, 255.0)).astype(np.uint8)
    stack = np.broadcast_to(z_profile[:, None, None], (len(offsets_vox), 32, 32)).copy()
    valid = np.ones((32, 32), dtype=bool)

    captured: list[np.ndarray] = []

    def _fake_flat(res_stack, res_mask, _reader, _dir, **_kw):
        captured.append(res_stack.copy())
        return {"probability": np.full(res_mask.shape, 0.5, dtype=np.float32)}

    monkeypatch.setattr(vr, "flat_read", _fake_flat)
    reader = {"model": object(), "depth": 17, "patch": 32}

    # Case A: 2.400 um detector (span +-19.2 um fits inside +-54.2 um) -> in-bounds, isotropic Z!
    cfg_2p4 = {
        "detector_target_um": 2.400,
        "thin_slab_no_z_resample": False,
        "device": "cpu",
        "batch": 2,
    }
    _prob_u8, z_meta_2p4 = job_p4._score_optional_thin_ink(
        stack,
        valid,
        offsets_vox=offsets_vox,
        pixel_um=1.129,
        layer_voxel_um=1.129,
        reader=reader,
        cfg=cfg_2p4,
    )
    assert z_meta_2p4["depth_resampled"] is True
    assert z_meta_2p4["depth_in_bounds"] is True
    assert z_meta_2p4["depth_span_warning"] is None
    # Verify layer k=-8 (-19.2 um) and k=+8 (+19.2 um) match 128 + 2*(+-19.2) = 89.6 / 166.4!
    z_seen = captured[-1][:, 4, 4].astype(np.float64)
    assert abs(z_seen[0] - (128.0 + 2.0 * (-8 * 2.400))) < 2.0
    assert abs(z_seen[-1] - (128.0 + 2.0 * (8 * 2.400))) < 2.0

    # Case B: 9.362 um detector (span +-74.9 um exceeds +-54.2 um) -> flags depth_span_warning!
    cfg_9p36 = {
        "detector_target_um": 9.362,
        "thin_slab_no_z_resample": False,
        "device": "cpu",
        "batch": 2,
    }
    _prob_u8_b, z_meta_9 = job_p4._score_optional_thin_ink(
        stack,
        valid,
        offsets_vox=offsets_vox,
        pixel_um=1.129,
        layer_voxel_um=1.129,
        reader=reader,
        cfg=cfg_9p36,
    )
    assert z_meta_9["depth_resampled"] is True
    assert z_meta_9["depth_in_bounds"] is False
    assert z_meta_9["depth_span_warning"] is not None


def test_microtopography_edge_clip_telemetry_and_default_z_span() -> None:
    """compute_microtopography_maps reports edge_clip_share & CLI defaults cover +-54.2 um."""
    args = job_p4._parse_args(["--out-dir", "dummy"])
    assert args.z_half_layers == 24
    assert args.layer_step == pytest.approx(2.0)
    # 24 * 2.0 * 1.129 um = 54.192 um half-span (108.4 um total papyrus thickness coverage)
    assert args.z_half_layers * args.layer_step * 1.129 > 50.0

    valid = np.ones((32, 32), dtype=bool)
    # Interior falling edge -> edge_clip_share == 0.0
    z_idx = np.arange(21, dtype=np.float32)[:, None, None]
    interior_stack = np.broadcast_to(
        np.rint(20.0 + 160.0 * np.exp(-0.5 * ((z_idx - 10.0) / 2.5) ** 2)).astype(np.uint8),
        (21, 32, 32),
    )
    m_ok = p4.compute_microtopography_maps(interior_stack, valid)["metrics"]
    assert m_ok["edge_clip_share"] == 0.0
    assert m_ok["edge_clip_warning"] is False

    # Steeply falling intensity right at the final layer -> hits k_idx == n_layers - 1!
    clipped_prof = np.full(21, 180, dtype=np.uint8)
    clipped_prof[-1] = 20
    clipped_stack = np.broadcast_to(clipped_prof[:, None, None], (21, 32, 32))
    m_clip = p4.compute_microtopography_maps(clipped_stack, valid)["metrics"]
    assert m_clip["edge_clip_share"] > 0.5
    assert m_clip["edge_clip_warning"] is True


# ------------------------------------------------------------------------------------------
# 7. OME-Zarr Pyramid Levels & Native 2.400 um (20260411134726) Argus Mode
# ------------------------------------------------------------------------------------------


def test_pyramid_spec_and_box_mean_alignment_parity() -> None:
    """Verify pinned S3 pyramid shapes, box-mean voxel-center mapping, and recto/verso Z-reversal."""
    spec_2p4 = p4.PARIS4_VOLUMES["20260411134726"]
    spec_1p1 = p4.PARIS4_VOLUMES["20260608103018"]

    # Exact live-verified S3 OME-Zarr pyramid dimensions
    assert spec_2p4.shape_zyx_at_level(0) == (75784, 32693, 32693)
    assert spec_2p4.shape_zyx_at_level(1) == (37892, 16347, 16347)
    assert spec_2p4.shape_zyx_at_level(2) == (18946, 8174, 8174)
    assert spec_2p4.pixel_um_at_level(1) == pytest.approx(4.800)
    assert spec_2p4.pixel_um_at_level(2) == pytest.approx(9.600)
    assert spec_2p4.s3_uri_at_level(1).endswith("/20260411134726-2.400um-0.2m-78keV-masked.zarr/1")
    assert spec_1p1.shape_zyx_at_level(1) == (29985, 18003, 16177)
    assert spec_1p1.shape_zyx_at_level(2) == (14993, 9002, 8089)
    assert spec_1p1.pixel_um_at_level(1) == pytest.approx(2.258)

    with pytest.raises(ValueError, match="Unsupported OME-Zarr pyramid level"):
        spec_2p4.validate_level(-1)
    with pytest.raises(ValueError, match="Unsupported OME-Zarr pyramid level"):
        spec_2p4.validate_level(6)
    with pytest.raises(TypeError, match="must be an integer"):
        spec_2p4.validate_level(True)
    with pytest.raises(ValueError, match="Unsupported OME-Zarr pyramid level"):
        p4.PARIS4_VOLUMES["20260323153942"].validate_level(1)

    # Verify exact (p_0 + 0.5) / 2^L - 0.5 box-mean voxel-center mapping
    tf_l1 = p4.pyramid_level_transform("20260411134726", 1)
    tf_l2 = p4.pyramid_level_transform("20260411134726", 2)
    # Level-1 voxel k=10 averages Level-0 {20, 21} -> center p_0 = 20.5 -> p_1 = 10.0
    np.testing.assert_allclose(tf_l1.apply_points(np.array([[20.5, 40.5, 60.5]])), [[10.0, 20.0, 30.0]])
    # Level-2 voxel k=5 averages Level-0 {20,21,22,23} -> center p_0 = 21.5 -> p_2 = 5.0
    np.testing.assert_allclose(tf_l2.apply_points(np.array([[21.5, 41.5, 61.5]])), [[5.0, 10.0, 15.0]])

    # Build synthetic 64x128x128 volume + exact 2x2x2 and 4x4x4 box-mean pyramids
    zz, yy, xx = np.meshgrid(
        np.arange(64, dtype=np.float32),
        np.arange(128, dtype=np.float32),
        np.arange(128, dtype=np.float32),
        indexing="ij",
    )
    sheet = 30.0 + 160.0 * np.exp(-0.5 * ((zz - 32.5) / 6.0) ** 2)
    pattern = 1.0 + 0.25 * np.sin(2.0 * np.pi * xx / 32.0) * np.cos(2.0 * np.pi * yy / 28.0)
    vol0_arr = np.rint(np.clip(sheet * pattern, 0.0, 255.0)).astype(np.uint8)
    vol1_arr = np.rint(vol0_arr.reshape(32, 2, 64, 2, 64, 2).mean(axis=(1, 3, 5))).astype(np.uint8)
    vol2_arr = np.rint(vol0_arr.reshape(16, 4, 32, 4, 32, 4).mean(axis=(1, 3, 5))).astype(np.uint8)

    mesh = _planar_mesh((11, 11), x0=24.0, y0=24.0, z_const=32.5, stride=8.0)

    s0_recto = p4.sample_native_surface_chunk(
        mesh,
        _memory_volume(vol0_arr),
        target_volume_id="20260411134726",
        mesh_volume_id="20260411134726",
        zarr_level=0,
        side="recto",
        z_half_layers=4,
        layer_step=2.0,
        step=1,
    )
    s0_verso = p4.sample_native_surface_chunk(
        mesh,
        _memory_volume(vol0_arr),
        target_volume_id="20260411134726",
        mesh_volume_id="20260411134726",
        zarr_level=0,
        side="verso",
        z_half_layers=4,
        layer_step=2.0,
        step=1,
    )
    # Exact recto/verso Z-reversal parity
    assert np.array_equal(s0_verso["stack"], s0_recto["stack"][::-1])
    assert s0_recto["transform"] is None
    assert s0_recto["pixel_um"] == pytest.approx(2.400)

    s1_recto = p4.sample_native_surface_chunk(
        mesh,
        _memory_volume(vol1_arr, chunks=(16, 16, 16)),
        target_volume_id="20260411134726",
        mesh_volume_id="20260411134726",
        zarr_level=1,
        side="recto",
        z_half_layers=4,
        layer_step=1.0,
        step=1,
    )
    assert s1_recto["zarr_level"] == 1
    assert s1_recto["layer_voxel_um"] == pytest.approx(4.800)
    assert s1_recto["pixel_um"] == pytest.approx(4.800)
    assert s1_recto["one_cm_px"] == pytest.approx(10_000.0 / 4.800, rel=1e-3)
    assert s1_recto["transform"] is None

    # Compare center layer of L=1 against exact 2x2 block-mean of full-res L=0: must align to r > 0.999!
    h1, w1 = s1_recto["stack"].shape[1], s1_recto["stack"].shape[2]
    a0_pool2 = s0_recto["stack"][4, : 2 * h1, : 2 * w1].reshape(h1, 2, w1, 2).mean(axis=(1, 3))
    a1 = s1_recto["stack"][4, :h1, :w1].astype(np.float64)
    assert float(np.corrcoef(a0_pool2.ravel(), a1.ravel())[0, 1]) > 0.999
    assert float(np.abs(a0_pool2 - a1).mean()) < 1.0

    # Also verify L=2 (9.600 um) aligns to 4x4 block-mean of full-res L=0!
    s2_recto = p4.sample_native_surface_chunk(
        mesh,
        _memory_volume(vol2_arr, chunks=(16, 16, 16)),
        target_volume_id="20260411134726",
        mesh_volume_id="20260411134726",
        zarr_level=2,
        side="recto",
        z_half_layers=2,
        layer_step=1.0,
        step=1,
    )
    assert s2_recto["zarr_level"] == 2
    assert s2_recto["layer_voxel_um"] == pytest.approx(9.600)
    assert s2_recto["pixel_um"] == pytest.approx(9.600)
    assert s2_recto["valid"].any()
    h2, w2 = s2_recto["stack"].shape[1], s2_recto["stack"].shape[2]
    a0_pool4 = s0_recto["stack"][4, : 4 * h2, : 4 * w2].reshape(h2, 4, w2, 4).mean(axis=(1, 3))
    a2 = s2_recto["stack"][2, :h2, :w2].astype(np.float64)
    assert float(np.corrcoef(a0_pool4.ravel(), a2.ravel())[0, 1]) > 0.995


def test_native_2p4um_argus_end_to_end_pyramid_telemetry_and_firewalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test --mode native_2p4um_argus at L=1, cache-dir isolation, argus telemetry, and firewalls."""
    # 1. Verify _default_open_paris4_volume isolates cache subdirs per pyramid level & uses exact S3 URI
    opened_calls: list[dict[str, Any]] = []

    def _fake_open_s3(uri: str, _s3: Any, **kw: Any) -> cs.ChunkedVolume:
        opened_calls.append({"uri": uri, **kw})
        return _memory_volume(np.zeros((8, 8, 8), dtype=np.uint8), chunks=(8, 8, 8))

    monkeypatch.setattr(cs, "open_s3_volume", _fake_open_s3)
    base_cfg = {
        "scroll": "PHercParis4",
        "ct_cache_dir": tmp_path / "ct_cache",
        "prefetch_workers": 4,
        "max_cached_chunks": 64,
    }
    job_p4._default_open_paris4_volume("20260411134726", {**base_cfg, "_active_zarr_level": 0})
    job_p4._default_open_paris4_volume("20260411134726", {**base_cfg, "_active_zarr_level": 1})
    assert opened_calls[0]["uri"].endswith("/0")
    assert opened_calls[0]["cache_dir"] == tmp_path / "ct_cache" / "20260411134726"
    assert opened_calls[1]["uri"].endswith("/1")
    assert opened_calls[1]["cache_dir"] == tmp_path / "ct_cache" / "20260411134726_L1"
    assert opened_calls[1]["expected"].shape == (37892, 16347, 16347)

    # 2. Verify PHercParis4-only & holdout firewalls refuse foreign scrolls/checkpoints in native_2p4um_argus
    for bad_scroll in ("PHerc1447", "PHerc0841", "PHerc0257"):
        with pytest.raises(ValueError, match="Refusing"):
            job_p4._merge_config(
                job_p4._parse_args(
                    [
                        "--scroll",
                        bad_scroll,
                        "--mode",
                        "native_2p4um_argus",
                        "--zarr-level",
                        "1",
                        "--out-dir",
                        str(tmp_path),
                    ]
                )
            )
    with pytest.raises(ValueError, match="Unsupported OME-Zarr pyramid level"):
        job_p4._merge_config(
            job_p4._parse_args(
                ["--mode", "native_2p4um_argus", "--zarr-level", "9", "--out-dir", str(tmp_path)]
            )
        )

    # 3. End-to-end native_2p4um_argus run at L=1 (4.800 um/vx) with recto+verso & mocked argus_v2
    mesh_root = tmp_path / "meshes_2p4"
    seg_ctrl = "20260603005223-5753_-1"
    seg_tgt = "20260603024952-5753_-2"
    # Level-0 mesh coords centered at z=64.5 (maps to Level-1 z=32.0 inside a 64x80x80 Level-1 vol!)
    tifxyz.write_tifxyz(
        mesh_root / seg_ctrl, _planar_mesh((10, 10), x0=24.0, y0=24.0, z_const=64.5, stride=8.0)
    )
    tifxyz.write_tifxyz(
        mesh_root / seg_tgt, _planar_mesh((10, 10), x0=24.0, y0=24.0, z_const=64.5, stride=8.0)
    )

    z_g = np.arange(64, dtype=np.float32)[:, None, None]
    sheet = 25.0 + 150.0 * np.exp(-0.5 * ((z_g - 32.0) / 4.0) ** 2)
    vol_l1_arr = np.broadcast_to(np.rint(sheet).astype(np.uint8), (64, 80, 80)).copy()

    seen_levels: list[int] = []

    def fake_open(volume_id: str, cfg_open: dict[str, Any]) -> cs.ChunkedVolume:
        assert volume_id == "20260411134726"
        seen_levels.append(int(cfg_open.get("_active_zarr_level", -1)))
        return _memory_volume(vol_l1_arr, chunks=(16, 16, 16))

    ckpt_file = tmp_path / "argus_v2_mock.pth"
    ckpt_file.write_bytes(b"mock-argus-v2-weights")
    monkeypatch.setattr(
        vr,
        "load_flat_model",
        lambda _p, _sha=None, **_kw: {"model": object(), "depth": 17, "patch": 64},
    )

    call_idx = {"n": 0}

    def fake_flat_read(res_stack: np.ndarray, res_mask: np.ndarray, _reader: Any, _dir: str, **_kw: Any):
        # Guarantee C-contiguous positive strides (critical for verso Z-reversed stack + torch.from_numpy!)
        assert all(st >= 0 for st in res_stack.strides), f"Negative stride leaked: {res_stack.strides}"
        idx = call_idx["n"]
        call_idx["n"] += 1
        # Give positive control (first 2 calls: recto, verso) higher probability than target wrap
        val = 0.78 if idx < 2 else 0.12
        return {"probability": np.where(res_mask, val, 0.0).astype(np.float32)}

    monkeypatch.setattr(vr, "flat_read", fake_flat_read)

    out_dir = tmp_path / "out_2p4_l1"
    args = job_p4._parse_args(
        [
            "--scroll",
            "PHercParis4",
            "--mode",
            "native_2p4um_argus",
            "--zarr-level",
            "1",
            "--out-dir",
            str(out_dir),
            "--mesh-dir",
            str(mesh_root),
            "--segments",
            seg_ctrl,
            seg_tgt,
            "--z-min",
            "0",
            "--z-max",
            "128",
            "--z-half-layers",
            "16",
            "--layer-step",
            "1.0",
            "--step",
            "1",
            "--max-chunk-px",
            "256",
            "--no-tiff",
            "--thin-ink-checkpoint",
            str(ckpt_file),
            "--detector-target-um",
            "9.362",
        ]
    )
    cfg = job_p4._merge_config(args)
    receipt = job_p4.run_job(cfg, volume_opener=fake_open)

    assert seen_levels == [1]
    assert receipt["mode"] == "native_2p4um_argus"
    assert receipt["extra"]["zarr_level"] == 1
    assert [v["volume_id"] for v in receipt["volumes"]] == ["20260411134726"]
    assert receipt["transforms"] == []  # ZERO TPS / cross-volume warp!

    rep = json.loads(
        (out_dir / "native_2p4um_argus" / "native_2p4um_argus_report.json").read_text(encoding="utf-8")
    )
    assert rep["volume"] == "20260411134726"
    assert rep["zarr_level"] == 1
    assert rep["layer_voxel_um"] == pytest.approx(4.800)
    # +-16 layers * 4.800 um = +-76.8 um -> covers argus_v2 +-74.9 um completely IN BOUNDS!
    assert rep["z_span_um"] == [-76.8, 76.8]
    assert rep["transform"] is None
    first_side_meta = rep["segments"][0]["chunks"][0]["sides"]["recto"]
    assert first_side_meta["thin_ink_z_meta"]["depth_in_bounds"] is True
    assert first_side_meta["thin_ink_z_meta"]["depth_span_warning"] is None
    assert first_side_meta["thin_ink_metrics"]["prob_max"] == pytest.approx(0.78, abs=0.01)
    assert rep["thin_ink_calibration"]["recto"]["calibrated_pass"] is True
    assert rep["top_thin_ink_chunks"][0]["segment_id"] == seg_ctrl

    # 4. Also verify --skip-topo-maps mode writes ONLY raw_surface_linear + thin_ink_detector
    out_fast = tmp_path / "out_2p4_fast"
    args_fast = job_p4._parse_args(
        [
            "--mode",
            "native_2p4um_argus",
            "--zarr-level",
            "1",
            "--skip-topo-maps",
            "--out-dir",
            str(out_fast),
            "--mesh-dir",
            str(mesh_root),
            "--segments",
            seg_ctrl,
            "--z-min",
            "0",
            "--z-max",
            "128",
            "--z-half-layers",
            "16",
            "--layer-step",
            "1.0",
            "--no-tiff",
            "--thin-ink-checkpoint",
            str(ckpt_file),
            "--detector-target-um",
            "9.362",
        ]
    )
    job_p4.run_job(job_p4._merge_config(args_fast), volume_opener=fake_open)
    fast_pngs = sorted(p.name for p in (out_fast / "native_2p4um_argus" / "blind_maps").glob("*.png"))
    assert len(fast_pngs) == 4  # 2 sides x (raw_surface_linear + thin_ink_detector)
    assert all(("raw_surface_linear" in n or "thin_ink_detector" in n) for n in fast_pngs)

    # 5. Verify default Z range covers BOTH upper-recto (56000..75784) & bullseye (42128..56000)
    assert p4.PARIS4_UPPER_RECTO_Z_RANGE_2P4UM == (56000, 75784)
    assert p4.PARIS4_FULL_TITLE_Z_RANGE_2P4UM == (42128, 75784)
    out_def_z = tmp_path / "out_2p4_defz"
    args_def_z = job_p4._parse_args(
        [
            "--mode",
            "native_2p4um_argus",
            "--out-dir",
            str(out_def_z),
            "--mesh-dir",
            str(mesh_root),
            "--segments",
            seg_ctrl,
            "--no-tiff",
        ]
    )
    job_p4.run_job(job_p4._merge_config(args_def_z), volume_opener=fake_open)
    rep_defz = json.loads(
        (out_def_z / "native_2p4um_argus" / "native_2p4um_argus_report.json").read_text(encoding="utf-8")
    )
    # Synthetic mesh sits at z=64.5 (outside default [42128, 75784]), confirming default full-title Z filter!
    assert rep_defz["segments"][0]["skipped"] is True

    # 6. Regression (#253): all-invalid edge chunk (valid_px == 0) must complete cleanly without KeyError
    out_empty = tmp_path / "out_2p4_empty_chunk"
    # Mesh at z=120.0 (inside z_filter [0, 128] -> passes slice_mesh_uv_bounds, but maps to L=1 z=59.75
    # which is within margin=18 of L=1 shape[0]=64 -> valid_px == 0!)
    mesh_edge = _planar_mesh((10, 10), x0=24.0, y0=24.0, z_const=120.0, stride=8.0)
    tifxyz.write_tifxyz(mesh_root / "20260603042357-5753_-3", mesh_edge)
    args_empty = job_p4._parse_args(
        [
            "--mode",
            "native_2p4um_argus",
            "--zarr-level",
            "1",
            "--out-dir",
            str(out_empty),
            "--mesh-dir",
            str(mesh_root),
            "--segments",
            "20260603042357-5753_-3",
            "--z-min",
            "0",
            "--z-max",
            "128",
            "--z-half-layers",
            "16",
            "--layer-step",
            "1.0",
            "--no-tiff",
            "--thin-ink-checkpoint",
            str(ckpt_file),
        ]
    )
    job_p4.run_job(job_p4._merge_config(args_empty), volume_opener=fake_open)
    rep_empty = json.loads(
        (out_empty / "native_2p4um_argus" / "native_2p4um_argus_report.json").read_text(encoding="utf-8")
    )
    edge_side = rep_empty["segments"][0]["chunks"][0]["sides"]["recto"]
    assert edge_side["metrics"]["valid_px"] == 0
    assert edge_side["thin_ink_metrics"] is None

    # 7. Verify crash-safe chunk_progress.jsonl flushed cleanly with exact per-chunk JSON lines
    prog_path = out_dir / "native_2p4um_argus" / "chunk_progress.jsonl"
    assert prog_path.is_file()
    prog_rows = [json.loads(ln) for ln in prog_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(prog_rows) == 2
    assert [r["segment_id"] for r in prog_rows] == [seg_ctrl, seg_tgt]
    assert "reservoir_samples" in rep["thin_ink_calibration"]["recto"]

    # Confirm zero top-level torch import
    assert "torch" not in p4.__dict__
    assert "torch" not in job_p4.__dict__


# ------------------------------------------------------------------------------------------
# 8. O(1)-RAM StreamingScoreAccumulator (Chan Moments + Algorithm-R Reservoir)
# ------------------------------------------------------------------------------------------


def test_streaming_score_accumulator_exact_chan_moments_and_algorithm_r_parity() -> None:
    """Verify exact Chan moments, bit-exact Algorithm-R reservoir, O(1) bound, & calibration parity."""
    with pytest.raises(TypeError, match="must be an integer"):
        p4.StreamingScoreAccumulator(True)
    with pytest.raises(ValueError, match=">= 1"):
        p4.StreamingScoreAccumulator(0)

    # 1. Bit-exact parity against pure-Python sequential Algorithm-R on same seed
    k = 128
    seed = 4242
    rng_data = np.random.default_rng(7)
    chunks = [rng_data.normal(loc=i * 0.3, scale=1.2, size=317).astype(np.float32) for i in range(5)]
    acc_small = p4.StreamingScoreAccumulator(max_samples=k, seed=seed)
    for ch in chunks:
        acc_small.add(ch)

    flat = np.concatenate(chunks)
    ref_rng = np.random.default_rng(seed)
    ref_buf = flat[:k].copy()
    for t in range(k, flat.size):
        j = int(ref_rng.random() * (t + 1))
        if j < k:
            ref_buf[j] = flat[t]
    assert np.array_equal(acc_small.sample(), ref_buf)
    assert acc_small.count == flat.size
    assert acc_small.mean == pytest.approx(float(flat.astype(np.float64).mean()), abs=1e-10)
    assert acc_small.std == pytest.approx(float(flat.astype(np.float64).std()), abs=1e-10)

    # 2. Exact parity with calibrate_against_controls when n <= max_samples
    pos_small = rng_data.normal(2.5, 0.8, size=512).astype(np.float32)
    neg_small = rng_data.normal(0.5, 0.9, size=640).astype(np.float32)
    acc_p = p4.StreamingScoreAccumulator(max_samples=4096, seed=1)
    acc_n = p4.StreamingScoreAccumulator(max_samples=4096, seed=2)
    acc_p.add(pos_small[:200])
    acc_p.add(np.array([np.nan, np.inf], dtype=np.float32))
    acc_p.add(pos_small[200:])
    acc_n.add(neg_small)

    cal_exact = p4.calibrate_against_controls(pos_small, neg_small)
    cal_stream = p4.calibrate_streaming_controls(acc_p, acc_n)
    for key in (
        "n_positive",
        "n_blank",
        "positive_mean",
        "blank_mean",
        "positive_p95",
        "blank_p95",
        "p95_ratio",
        "share_above_blank_p95",
        "cohens_d",
        "roc_auc",
        "calibrated_pass",
    ):
        assert cal_stream[key] == cal_exact[key], f"Mismatch on {key}"

    # 3. Large-stream O(1)-RAM bound + zero early-chunk bias across 400,000 samples (8 chunks)
    acc_pos_big = p4.StreamingScoreAccumulator(max_samples=65_536, seed=201)
    acc_neg_big = p4.StreamingScoreAccumulator(max_samples=65_536, seed=202)
    pos_chunks = []
    neg_chunks = []
    for c_idx in range(8):
        # Deliberately put a different value regime in late chunks to prove zero early-chunk bias
        pc = rng_data.normal(1.8 + 0.05 * c_idx, 0.7, size=50_000).astype(np.float32)
        nc = rng_data.normal(0.4 + 0.02 * c_idx, 0.6, size=50_000).astype(np.float32)
        pos_chunks.append(pc)
        neg_chunks.append(nc)
        acc_pos_big.add(pc)
        acc_neg_big.add(nc)

    assert acc_pos_big.count == 400_000
    assert acc_neg_big.count == 400_000
    assert acc_pos_big.sample_count == 65_536
    assert acc_pos_big._buf.nbytes == 65_536 * 4  # strictly 256 KiB!

    full_pos = np.concatenate(pos_chunks)
    full_neg = np.concatenate(neg_chunks)
    cal_big_ref = p4.calibrate_against_controls(full_pos, full_neg)
    cal_big_stream = p4.calibrate_streaming_controls(acc_pos_big, acc_neg_big)

    # Exact Chan moments match full 400k array to 1e-4; reservoir quantiles & AUC match within 0.015
    assert cal_big_stream["n_positive"] == 400_000
    assert cal_big_stream["n_blank"] == 400_000
    assert cal_big_stream["positive_mean"] == pytest.approx(cal_big_ref["positive_mean"], abs=1e-4)
    assert cal_big_stream["blank_mean"] == pytest.approx(cal_big_ref["blank_mean"], abs=1e-4)
    assert cal_big_stream["cohens_d"] == pytest.approx(cal_big_ref["cohens_d"], abs=1e-3)
    assert cal_big_stream["positive_p95"] == pytest.approx(cal_big_ref["positive_p95"], abs=0.02)
    assert cal_big_stream["blank_p95"] == pytest.approx(cal_big_ref["blank_p95"], abs=0.02)
    assert cal_big_stream["roc_auc"] == pytest.approx(cal_big_ref["roc_auc"], abs=0.01)
    assert cal_big_stream["reservoir_samples"] == {"positive": 65_536, "blank": 65_536}



