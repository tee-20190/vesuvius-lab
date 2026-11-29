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


def test_d4_tta_transforms_group_and_exact_invertibility() -> None:
    assert len(vr.resolve_tta_transforms(False)) == 1
    assert len(vr.resolve_tta_transforms("off")) == 1
    assert len(vr.resolve_tta_transforms("flip2")) == 2
    assert len(vr.resolve_tta_transforms("rot4")) == 4
    assert len(vr.resolve_tta_transforms(True)) == 8
    assert len(vr.resolve_tta_transforms("d4")) == 8
    with pytest.raises(ValueError, match="Unsupported tta mode"):
        vr.resolve_tta_transforms("bogus")

    # Asymmetric 3D [Z, H, W] array with distinct depth slices and unique spatial entries
    arr3 = np.arange(3 * 6 * 6, dtype=np.float32).reshape(3, 6, 6)
    seen: list[bytes] = []
    for k_rot, flip_h in vr.D4_TRANSFORMS:
        fwd = vr.apply_d4_transform_np(arr3, k_rot, flip_h)
        inv = vr.invert_d4_transform_np(fwd, k_rot, flip_h)
        assert np.array_equal(inv, arr3)
        # Depth axis must remain strictly invariant (slice means unchanged)
        assert np.allclose(fwd.mean(axis=(1, 2)), arr3.mean(axis=(1, 2)))
        seen.append(np.ascontiguousarray(fwd).tobytes())
    # All 8 D4 views must be distinct on an asymmetric square
    assert len(set(seen)) == 8


def test_flat_read_8way_d4_tta_equivariance_and_legacy_parity() -> None:
    torch = pytest.importorskip("torch")

    class _AsymmetricDetector(torch.nn.Module):
        """Directional 2D conv over center slice: strongly non-equivariant without TTA."""

        def __init__(self) -> None:
            super().__init__()
            # Asymmetric kernel sensitive to horizontal + vertical gradient direction
            k = torch.tensor(
                [[[[-0.6, 0.2, 0.9], [-0.4, 0.5, 0.7], [-0.2, -0.3, 0.1]]]],
                dtype=torch.float32,
            )
            self.register_buffer("kernel", k)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, 1, D, H, W]
            center = x[:, :, x.shape[2] // 2, :, :]
            return torch.nn.functional.conv2d(center, self.kernel, padding=1)

    rng = np.random.default_rng(123)
    stack = rng.integers(40, 220, size=(5, 16, 16), dtype=np.uint8)
    mask = np.ones((16, 16), dtype=bool)
    reader = {"model": _AsymmetricDetector().eval(), "depth": 5, "patch": 16}

    res_false = vr.flat_read(stack, mask, reader, "forward", tta=False)
    res_off = vr.flat_read(stack, mask, reader, "forward", tta="off")
    assert res_false["tta_views"] == 1 and res_off["tta_views"] == 1
    assert np.array_equal(res_false["probability"], res_off["probability"])
    assert np.array_equal(res_false["uint8"], res_off["uint8"])

    res_d4 = vr.flat_read(stack, mask, reader, "forward", tta="d4")
    assert res_d4["tta_views"] == 8
    # D4-averaged probability differs from single asymmetric view
    assert float(np.abs(res_d4["probability"] - res_false["probability"]).max()) > 0.02

    # Exact D4 equivariance: transforming input by any (k_rot, flip_h) yields transformed D4 output!
    for k_rot, flip_h in ((1, False), (2, True), (3, True)):
        st_aug = np.ascontiguousarray(vr.apply_d4_transform_np(stack, k_rot, flip_h))
        res_aug = vr.flat_read(st_aug, mask, reader, "forward", tta="d4")
        restored = vr.invert_d4_transform_np(res_aug["probability"], k_rot, flip_h)
        assert float(np.abs(restored - res_d4["probability"]).max()) < 1e-5


def test_solve_local_focus_shift_field_warped_sheet_and_blank_anti_hallucination() -> None:
    shifts = vr.DEFAULT_AUTOFOCUS_SHIFTS
    h, w = 64, 128
    valid = np.ones((h, w), dtype=bool)

    # 1. Smoothly warped sheet: true peak shift ramps linearly from -2.5 (left) to +1.5 (right)
    true_shift = np.broadcast_to(np.linspace(-2.5, 1.5, w, dtype=np.float32)[None, :], (h, w))
    prob_stack = np.stack(
        [
            (0.15 + 0.72 * np.exp(-0.5 * ((float(s) - true_shift) / 0.75) ** 2)).astype(np.float32)
            for s in shifts
        ],
        axis=0,
    )
    solved = vr.solve_local_focus_shift_field(
        prob_stack,
        valid,
        shifts,
        block_px=16,
        max_block_step=1.0,
        anchor_shift=-0.5,
    )
    assert solved["guard"]["guard_passed"] is True
    assert solved["guard"]["post_guard_jump_edges"] == 0
    assert solved["guard"]["max_neighbor_step_voxels"] <= 1.0 + 1e-3
    assert solved["guard"]["active_focus_blocks"] == (h // 16) * (w // 16)
    sf = solved["shift_full"]
    assert sf.shape == (h, w)
    assert float(sf[:, :16].mean()) < -1.8
    assert float(sf[:, -16:].mean()) > 0.8
    assert float(np.abs(sf - true_shift).mean()) < 0.35
    # Interpolated probability at solved field must outperform every single global shift
    blended = vr.interpolate_prob_stack_at_shift_field(prob_stack, shifts, sf)
    best_global_mean = max(float(prob_stack[i].mean()) for i in range(len(shifts)))
    assert float(blended.mean()) > best_global_mean + 0.12

    # 2. Blank papyrus anti-hallucination check: low probabilities (< prob_floor=0.20) stay pinned at anchor
    rng = np.random.default_rng(7)
    blank_stack = rng.uniform(0.05, 0.19, size=(len(shifts), h, w)).astype(np.float32)
    blank_res = vr.solve_local_focus_shift_field(
        blank_stack,
        valid,
        shifts,
        block_px=16,
        anchor_shift=-1.0,
    )
    assert blank_res["guard"]["guard_passed"] is True
    assert blank_res["guard"]["active_focus_blocks"] == 0
    assert float(np.abs(blank_res["shift_full"] - (-1.0)).max()) < 1e-4


def test_local_autofocus_read_surface_resample_and_prob_blend_beats_global_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offsets = list(range(-12, 13))
    h, w = 64, 128
    # Synthetic smoothly warped papyrus sheet: true focus depth ramps from -2.5 (left) to +1.5 (right)
    true_z = np.broadcast_to(np.linspace(-2.5, 1.5, w, dtype=np.float32)[None, :], (h, w))
    z_grid = np.asarray(offsets, dtype=np.float32)[:, None, None]
    stack = np.rint(np.clip(80.0 + 130.0 * np.exp(-0.5 * ((z_grid - true_z[None, :, :]) / 0.8) ** 2), 0, 255)).astype(
        np.uint8
    )
    mask = np.ones((h, w), dtype=bool)
    shifts = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)

    recorded_calls: list[tuple[str, object]] = []

    def _mock_flat_read(sub, m, reader, direction, **kw):
        recorded_calls.append((direction, kw.get("tta")))
        # Center layer (index 8) bright (~210) iff pixel is in focus at local true_z!
        center = sub[8].astype(np.float32)
        if direction == "forward":
            prob = np.clip((center - 110.0) / 115.0, 0.05, 0.92).astype(np.float32)
        else:
            prob = np.full(m.shape, 0.06, dtype=np.float32)
        prob *= m
        tta_v = len(vr.resolve_tta_transforms(kw.get("tta", False)))
        return {
            "probability": prob,
            "uint8": (prob * 255.0).astype(np.uint8),
            "tta_views": tta_v,
        }

    monkeypatch.setattr(vr, "flat_read", _mock_flat_read)

    res = vr.local_autofocus_read(
        stack,
        mask,
        {"depth": 17, "model": None},
        "forward",
        shifts=shifts,
        offsets=offsets,
        mode="surface_resample",
        block_px=16,
        max_block_step=1.0,
        anchor_shift=0.0,
        tta="d4",
        evaluate_control=True,
    )
    assert res["mode"] == "surface_resample"
    assert res["tta_views"] == 8
    assert res["guard"]["guard_passed"] is True
    assert res["in_bounds_fraction"] == 1.0
    assert res["control_probability"] is not None
    assert res["refocused_ct_center"].shape == (h, w)
    # Stage 1 (11 sweeps) ran non-TTA; Stage 2 primary + reverse control both ran with tta="d4"
    assert len(recorded_calls) == len(shifts) + 2
    assert all(t is None for _, t in recorded_calls[: len(shifts)])
    assert recorded_calls[-2] == ("forward", "d4")
    assert recorded_calls[-1] == ("reverse", "d4")

    # Autofocus share@0.50 must beat EVERY single global shift (each global shift focuses only ~45% of the ramp!)
    best_global_50 = max(float(s["share_ge_0p50"]) for s in res["per_shift_summary"])
    af_share_50 = float((res["probability"] >= 0.50).mean())
    assert best_global_50 <= 0.55
    assert af_share_50 >= 0.85

    # Also verify prob_blend mode keeps matched control at non-TTA (apples-to-apples)
    recorded_calls.clear()
    res_blend = vr.local_autofocus_read(
        stack,
        mask,
        {"depth": 17, "model": None},
        "forward",
        shifts=shifts,
        offsets=offsets,
        mode="prob_blend",
        block_px=16,
        max_block_step=1.0,
        tta="d4",
        evaluate_control=True,
    )
    assert res_blend["tta_views"] == 1
    assert recorded_calls[-1] == ("reverse", None)
    assert float((res_blend["probability"] >= 0.50).mean()) >= 0.80


def test_normalize_robust_pr2468_half_fill_guard_and_torch_parity() -> None:
    rng = np.random.default_rng(7)
    n = 17 * 64 * 64

    # 1. Exact PR #2468 ~50%-constant edge/void windows must NOT explode (max |x| < 10 instead of 33,441)
    for const_val, const_n in ((100.0, n // 2), (100.0, n // 2 + 400), (0.0, n // 2 - 50), (0.0, n // 2)):
        arr = np.empty(n, dtype=np.float32)
        arr[:const_n] = const_val
        arr[const_n:] = rng.uniform(100.0, 300.0, size=n - const_n).astype(np.float32)
        arr3 = arr.reshape(17, 64, 64)
        out = vr.normalize_robust(arr3)
        assert np.isfinite(out).all()
        assert float(np.abs(out).max()) < 10.0

    # 2. Sparse outlier window (clip_values=False): smaller std must NOT replace usable MAD and amplify more
    sparse = (1000.0 + (np.arange(n, dtype=np.float32) % 3)).reshape(17, 64, 64)
    sparse[0, 0, 0] = 1030.0
    out_sparse = vr.normalize_robust(sparse, clip_values=False)
    assert float(out_sparse[0, 0, 0]) < 21.0

    # 3. Normal interior CT tile: bit-identical to legacy float32 in-place (clipped - med) / (1.4826 * mad)
    interior = rng.normal(125.0, 18.0, size=(17, 64, 64)).astype(np.float32)
    out_int = vr.normalize_robust(interior)
    legacy = interior.astype(np.float32, copy=True)
    lo = float(np.percentile(legacy.reshape(-1), 1.0))
    hi = float(np.percentile(legacy.reshape(-1), 99.0))
    np.clip(legacy, lo, hi, out=legacy)
    med = float(np.median(legacy.reshape(-1)))
    scaled = 1.4826 * float(np.median(np.abs(legacy.reshape(-1) - med)))
    legacy -= med
    legacy /= scaled
    assert np.array_equal(out_int, legacy)

    # 4. PyTorch GPU equivalent matches NumPy PR #2468 guard on both half-fill and interior windows
    torch = pytest.importorskip("torch")
    half_zero = np.zeros((17, 64, 64), dtype=np.float32)
    half_zero[:, 32:, :] = rng.uniform(90.0, 210.0, size=(17, 32, 64)).astype(np.float32)
    out_np = vr.normalize_robust(half_zero)
    out_pt = vr.normalize_robust_torch(torch.from_numpy(half_zero)).numpy()
    assert float(np.abs(out_pt).max()) < 10.0
    assert float(np.abs(out_np - out_pt).max()) < 1e-4

    out_int_pt = vr.normalize_robust_torch(torch.from_numpy(interior)).numpy()
    assert float(np.abs(out_int - out_int_pt).max()) < 1e-4


def test_upright_angle_estimation_and_rotate_roundtrip_pr2664(monkeypatch: pytest.MonkeyPatch) -> None:
    from vesuvius_lab import tifxyz

    def _tilted_mesh(tilt_deg: float, *, mirror: bool = False) -> tifxyz.Tifxyz:
        h, w = 48, 64
        rr, cc = np.mgrid[0:h, 0:w].astype(np.float64)
        t = np.deg2rad(tilt_deg)
        z = 1000.0 + 20.0 * (rr * np.cos(t) + cc * np.sin(t))
        if mirror:
            z = z[:, ::-1]
        valid = np.ones((h, w), dtype=bool)
        z[:2, :2] = -1.0
        valid[:2, :2] = False
        xyz = np.stack([cc * 20.0, rr * 20.0, z], axis=0).astype(np.float32)
        return tifxyz.Tifxyz(xyz=xyz, valid=valid, stride=20.0, meta={"scale": [0.05, 0.05]})

    for tilt in (0.0, 40.0, -125.0, 158.0):
        for mirror in (False, True):
            info = vr.estimate_upright_angle(_tilted_mesh(tilt, mirror=mirror))
            assert info["dz_per_row"] > 15.0, (tilt, mirror, info)
            assert info["abs_dz_per_col"] < 1.5, (tilt, mirror, info)

    # Rotate stack upright + rotate prediction back restores linear ramps accurately & keeps depth invariant
    rr, cc = np.mgrid[0:120, 0:160].astype(np.float32)
    stack = np.stack([rr, cc, 0.7 * rr + 1.3 * cc, rr - cc], axis=0)
    mask = np.ones((120, 160), dtype=bool)
    rot = vr.rotate_stack_upright(stack, 40.0, masks={"m": mask})
    assert rot["meta"]["is_identity"] is False
    assert rot["stack"].shape[0] == 4
    back = vr.rotate_map_from_upright(rot["stack"][2], (120, 160), 40.0, clip_prob=False)
    inner = (slice(25, 95), slice(35, 125))
    np.testing.assert_allclose(back[inner], stack[2][inner], atol=1e-2)

    # Quarter turns must invert bit-exactly
    img = np.random.default_rng(0).integers(1, 255, size=(1, 9, 13), dtype=np.uint8)
    for ang in (0.0, 90.0, -90.0, 180.0):
        rot_q = vr.rotate_stack_upright(img, ang)
        restored_q = np.rint(vr.rotate_map_from_upright(rot_q["stack"][0], (9, 13), ang, clip_prob=False)).astype(
            np.uint8
        )
        assert np.array_equal(restored_q, img[0])

    # local_autofocus_read with upright_angle_deg=40.0 rotates canvas upright for flat_read and returns native shape
    seen_shapes: list[tuple[int, int]] = []

    def _mock_flat_upright(sub, m, reader, direction, **_kw):
        seen_shapes.append(tuple(m.shape))
        p = np.where(m, 0.75 if direction == "forward" else 0.05, 0.0).astype(np.float32)
        return {"probability": p, "uint8": (p * 255.0).astype(np.uint8), "tta_views": 1}

    monkeypatch.setattr(vr, "flat_read", _mock_flat_upright)
    st_u8 = np.full((25, 48, 64), 140, dtype=np.uint8)
    m_u8 = np.ones((48, 64), dtype=bool)
    af = vr.local_autofocus_read(
        st_u8,
        m_u8,
        {"depth": 17, "model": None},
        "forward",
        shifts=(-1.0, 0.0, 1.0),
        offsets=list(range(-12, 13)),
        block_px=32,
        upright_angle_deg=40.0,
    )
    assert af["upright_angle_deg"] == 40.0
    assert af["probability"].shape == (48, 64)
    assert af["shift_full"].shape == (48, 64)
    assert af["refocused_ct_center"].shape == (48, 64)
    assert all(sh[0] > 48 and sh[1] > 64 for sh in seen_shapes)


def test_reader_v4_checkpoint_registry_and_sha256(tmp_path: Path) -> None:
    assert "reader_v4" in vr.CHECKPOINT_SPECS
    spec = vr.CHECKPOINT_SPECS["reader_v4"]
    assert spec["sha256"] == vr.READER_V4_SHA256
    assert spec["sha256"] == "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"
    assert "domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth" in spec["url"]

    fake_ckpt = tmp_path / spec["relpath"]
    fake_ckpt.parent.mkdir(parents=True)
    fake_ckpt.write_bytes(b"reader-v4-stub")
    resolved_path, resolved_sha = vr.resolve_checkpoint("reader_v4", data_root=tmp_path)
    assert resolved_path == fake_ckpt
    assert resolved_sha == vr.READER_V4_SHA256
