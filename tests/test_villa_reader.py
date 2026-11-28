"""Unit tests for vesuvius_lab.villa_reader (pure NumPy + synthetic geometry & gates)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr


def _synthetic_mesh(grid_h: int = 8, grid_w: int = 8, stride: int = 10) -> tifxyz.Tifxyz:
    rr, cc = np.indices((grid_h, grid_w), dtype=np.float32)
    x = 100.0 + cc * float(stride)
    y = 200.0 + rr * float(stride)
    z = np.full((grid_h, grid_w), 500.0, dtype=np.float32)
    xyz = np.stack([x, y, z])
    return tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((grid_h, grid_w), dtype=bool),
        stride=float(stride),
        meta={"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride]},
    )


def test_normalize_robust_matches_villa_contract_and_handles_constant_patch() -> None:
    rng = np.random.default_rng(42)
    raw = rng.normal(120.0, 15.0, size=(17, 32, 32)).astype(np.float32)
    out = vr.normalize_robust(raw)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert abs(float(np.median(out))) < 1e-5
    assert 0.8 < float(np.std(out)) < 1.2

    flat = np.full((17, 16, 16), 42.0, dtype=np.float32)
    flat_out = vr.normalize_robust(flat)
    assert np.all(flat_out == 0.0)


def test_hann_window_and_positions_and_layer_indices() -> None:
    w = vr.hann_window_2d(384)
    assert w.shape == (384, 384) and w.dtype == np.float32
    assert float(w.min()) == pytest.approx(0.001, abs=1e-6)
    assert float(w.max()) == pytest.approx(1.0, abs=1e-6)
    assert vr.sliding_positions_1d(500, 384, 192) == [0, 116]
    assert vr.sliding_positions_1d(200, 384, 192) == [0]
    fwd = vr.select_layer_indices(25, 17, "forward")
    rev = vr.select_layer_indices(25, 17, "reverse")
    assert fwd.tolist() == list(range(4, 21))
    assert rev.tolist() == list(range(20, 3, -1))


def test_villa_valid_mask_erodes_invalid_border_nodes() -> None:
    mesh = _synthetic_mesh(8, 8, stride=10)
    full = vr.villa_valid_mask(mesh)
    assert full.shape == (80, 80) and full.all()
    xyz_hole = mesh.xyz.copy()
    xyz_hole[0, 4, 4] = -1.0
    mesh_hole = tifxyz.Tifxyz(
        xyz=xyz_hole,
        valid=tifxyz.validity_of(xyz_hole),
        stride=mesh.stride,
        meta=mesh.meta,
    )
    masked = vr.villa_valid_mask(mesh_hole)
    assert not masked[40:50, 40:50].any()
    assert masked[0, 0] and masked[-1, -1]


def test_gate1_and_gate2_evaluators_and_mesh_statistics() -> None:
    sweep_pass = [
        {"shift": s, "share_fwd_384": 0.12 if s == 1 else 0.04, "share_rev_384": 0.02}
        for s in range(-4, 5)
    ]
    g1 = vr.evaluate_gate1(sweep_pass, 384)
    assert g1["evaluable"] and g1["pass"] and g1["forward_peak_shift"] == 1

    sweep_edge_fail = [
        {"shift": s, "share_fwd_384": 0.12 if s == 4 else 0.04, "share_rev_384": 0.02}
        for s in range(-4, 5)
    ]
    assert not vr.evaluate_gate1(sweep_edge_fail, 384)["pass"]

    sweep_rev_fail = [
        {"shift": s, "share_fwd_384": 0.08 if s == 0 else 0.04, "share_rev_384": 0.09 if s == -2 else 0.02}
        for s in range(-4, 5)
    ]
    assert not vr.evaluate_gate1(sweep_rev_fail, 384)["pass"]

    assert vr.evaluate_gate2(0.10, 0.04)["pass"]
    assert not vr.evaluate_gate2(0.07, 0.04)["pass"]
    assert vr.evaluate_gate2(0.05, 0.0)["pass"] and vr.evaluate_gate2(0.05, 0.0)["ratio"] == "inf"

    mesh = _synthetic_mesh(12, 12, stride=10)
    fwd = np.zeros((120, 120), dtype=np.float32)
    rev = np.zeros((120, 120), dtype=np.float32)
    fwd[30:90, 30:90] = 0.8
    rev[30:50, 30:50] = 0.8
    good = np.ones((120, 120), dtype=bool)
    st = vr.mesh_statistics(mesh, fwd, rev, good, margin=10, window_px=40, lattice_px=20)
    assert st["screen_pass"] and st["windows_ranked"] > 0 and st["best_windows"][0]["difference"] > 0


def test_find_cached_cpu_torch_paths_discovers_synthetic_cache(tmp_path, monkeypatch) -> None:
    archive = tmp_path / "cache" / "uv_cpu_audit" / "archive-v0"
    (archive / "aaa" / "torch").mkdir(parents=True)
    (archive / "aaa" / "torch" / "__init__.py").write_text("", encoding="utf-8")
    (archive / "bbb" / "sympy").mkdir(parents=True)
    (archive / "bbb" / "sympy" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.delenv("VESUVIUS_CPU_TORCH_CACHE", raising=False)
    paths = vr.find_cached_cpu_torch_paths(tmp_path)
    assert paths == [archive / "aaa", archive / "bbb"]
    env = vr.torch_subprocess_env(data_root=tmp_path, omp_threads=4)
    assert str(archive / "aaa") in env["PYTHONPATH"] and env["OMP_NUM_THREADS"] == "4"


def test_slice_stack_at_shift_exact_integer_and_subvoxel_and_format_tag() -> None:
    offsets = list(range(-12, 13))
    # Linear ramp along depth: layer at offset o has value 100 + 5*o
    ramp = np.stack([np.full((16, 16), 100 + 5 * o, dtype=np.uint8) for o in offsets], axis=0)

    # shift=0 must be bit-exact view of stack[4:21] (villa@b29f310 parity)
    sub0 = vr.slice_stack_at_shift(ramp, offsets, 0, model_depth=17)
    assert sub0.shape == (17, 16, 16)
    assert np.array_equal(sub0, ramp[4:21])

    # Integer shift -2 must be bit-exact stack[2:19]
    sub_m2 = vr.slice_stack_at_shift(ramp, offsets, -2, model_depth=17)
    assert np.array_equal(sub_m2, ramp[2:19])

    # Fractional sub-voxel shift -1.5 interpolates linearly between -2 and -1 (centre at 100 - 7.5 -> 92)
    sub_m1p5 = vr.slice_stack_at_shift(ramp, offsets, -1.5, model_depth=17)
    assert sub_m1p5.shape == (17, 16, 16)
    assert sub_m1p5.dtype == np.uint8
    assert abs(float(sub_m1p5[8].mean()) - 92.5) <= 0.5

    # Out-of-bounds shift raises ValueError
    with pytest.raises(ValueError, match="outside stack"):
        vr.slice_stack_at_shift(ramp, offsets, -5, model_depth=17)

    assert vr.format_shift_tag(0) == "0"
    assert vr.format_shift_tag(-0.0) == "0"
    assert vr.format_shift_tag(-2) == "-2"
    assert vr.format_shift_tag(1) == "+1"
    assert vr.format_shift_tag(-1.5) == "-1p5"
    assert vr.format_shift_tag(0.5) == "+0p5"


def test_extract_window_crop_and_window_polarity_stats_and_components() -> None:
    region = np.zeros((100, 100), dtype=np.uint8)
    region[20:60, 30:70] = 200
    crop = vr.extract_window_crop(region, row=120, col=130, region_r0=100, region_c0=100, window_px=80)
    assert crop.shape == (80, 80)
    assert (crop[:40, :40] == 200).all()
    assert (crop[40:, :] == 0).all()

    # Window stats @0.35/@0.50/@0.60/@0.65 + connected components >= 500 px @0.60
    prob_fwd = np.full((64, 64), 0.10, dtype=np.float32)
    prob_rev = np.full((64, 64), 0.05, dtype=np.float32)
    # 25x25 = 625 px block at 0.70 (counts as 1 component >= 500px@0.60), plus 400 px strip at 0.40
    prob_fwd[10:35, 10:35] = 0.70
    prob_fwd[40:50, 10:50] = 0.40
    prob_rev[0:10, 0:10] = 0.40  # 100 px @0.35, 0 px @0.50
    mask = np.ones((64, 64), dtype=bool)
    st = vr.window_polarity_stats(prob_fwd, prob_rev, mask, polarity="fwd")
    assert st["interior_px"] == 4096
    assert st["share_fwd@0.50"] == pytest.approx(625 / 4096, abs=1e-5)
    assert st["share_fwd@0.35"] == pytest.approx((625 + 400) / 4096, abs=1e-5)
    assert st["share_rev@0.50"] == 0.0
    assert st["ratio@0.50"] == "inf"
    assert st["ratio@0.35"] == pytest.approx(1025 / 100, abs=1e-3)
    assert st["components_500px@0.60_fwd"] == {"count": 1, "px": 625, "largest_px": 625}
    assert st["components_500px@0.60_rev"] == {"count": 0, "px": 0, "largest_px": 0}


def test_select_optimal_shift_and_sweep_window_focus_supports_subvoxel_and_rev(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offsets = list(range(-12, 13))
    # Monotone depth ramp (100 + 8*z) so sub-voxel shift -1.5 uniquely produces center value 88.0
    z = np.array(offsets, dtype=np.float32)[:, None, None]
    stack = np.rint(np.clip(100.0 + 8.0 * z, 0, 255)).astype(np.uint8)
    stack = np.broadcast_to(stack, (len(offsets), 32, 32)).copy()
    mask = np.ones((32, 32), dtype=bool)

    def _mock_flat_read(sub, m, reader, direction, **_kw):
        # Fires strongest in "reverse" when sub's center layer (index 8) sits right at 88.0 (shift=-1.5)
        center_val = float(sub[8].mean())
        dist = abs(center_val - 88.0)
        p = np.zeros(m.shape, dtype=np.float32)
        if direction == "reverse":
            frac = 0.85 if dist <= 1.0 else (0.45 if dist <= 5.0 else 0.0)
            rows_on = round(m.shape[0] * frac)
            p[:rows_on, :] = 0.85 if dist <= 1.0 else 0.65
            p[~m] = 0.0
        else:
            p[m] = 0.05
        return {"probability": p, "uint8": (p * 255).astype(np.uint8)}

    monkeypatch.setattr(vr, "flat_read", _mock_flat_read)
    res = vr.sweep_window_focus(
        stack,
        mask,
        {"depth": 17, "model": None},
        shifts=[-3.0, -2.0, -1.5, -1.0, 0.0, 1.0],
        offsets=offsets,
        pixels_by_margin={384: mask},
        primary_margin=384,
        dual_polarity=True,
        keep_all_maps=True,
    )
    assert res["polarity"] == "rev"
    assert res["verdict"]["pass"] is True
    assert res["best_shift"] == -1.5
    assert res["verdict"]["forward_peak_shift"] == -1.5
    assert res["optimal_shift_info"]["best_shift"] == -1.5
    assert res["window_stats_best_shift"]["share_rev@0.50"] > 0.8
    assert res["window_stats_shift0"]["share_rev@0.50"] == 0.0
    assert res["best_maps"] is not None
    assert float(res["best_maps"]["rev"].max()) == pytest.approx(0.85, abs=1e-4)


def test_select_inference_weights_prefers_ema_and_sha256_file(tmp_path: Path) -> None:
    payload = {"model": {"w": 1}, "ema_model": {"w": 2}, "state_dict": {"w": 3}}
    name, state = vr._select_inference_weights(payload)
    assert name == "ema_model" and state == {"w": 2}
    name2, state2 = vr._select_inference_weights(payload, prefer_container="model")
    assert name2 == "model" and state2 == {"w": 1}
    with pytest.raises(ValueError, match="missing requested weight container"):
        vr._select_inference_weights(payload, prefer_container="nonexistent")

    f = tmp_path / "blob.bin"
    f.write_bytes(b"vesuvius-sha-check")
    import hashlib
    assert vr.sha256_file(f) == hashlib.sha256(b"vesuvius-sha-check").hexdigest()
