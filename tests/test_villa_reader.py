"""Unit tests for vesuvius_lab.villa_reader (pure NumPy + synthetic geometry & gates)."""

from __future__ import annotations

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
