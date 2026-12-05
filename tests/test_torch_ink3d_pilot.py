"""Unit tests for 3D Ink Detection V1 pilot: holdout firewall, physics channels, cubic CropInk3D, receipts."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_dataset as ds
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_model as m3d
from vesuvius_lab import ink3d_physics as phys
from vesuvius_lab import ink3d_pilot as pilot

HAS_TORCH = importlib.util.find_spec("torch") is not None


# ---------------------------------------------------------------------------
# 1. Torch-free Holdout Firewall & Scorecard Tests
# ---------------------------------------------------------------------------


def test_ink3d_modules_do_not_eagerly_import_torch() -> None:
    if not HAS_TORCH:
        assert "torch" not in sys.modules


def test_holdout_firewall_loads_audited_manifest_and_74_hf_corrections() -> None:
    firewall = fw.HoldoutFirewall()
    assert firewall.manifest_sha256 == fw.EXPECTED_HOLDOUT_MANIFEST_SHA256
    assert len(firewall.gp_volumes) == 13
    assert len(firewall.hf_misfiled_parent_overrides) == 74
    # Spot-check known misfiled PHerc1667 -> PHercParis4 row from manifest
    assert (
        firewall.resolve_physical_parent("PHerc1667", "PHerc1667/20230702185753/ec_4_1007511373_5_4")
        == "PHercParis4"
    )
    assert firewall.resolve_physical_parent("PHerc1667", "PHerc1667/genuine_row") == "PHerc1667"


def test_holdout_firewall_enforces_pherc0841_seal_pherc1447_optin_and_top_third_reserve() -> None:
    firewall = fw.HoldoutFirewall()

    # PHerc0841 is 100% SEALED internal holdout even with allow_gp_lower=True and low z (AGENTS.md §3)
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        firewall.assert_training_box_allowed("PHerc0841", 0, 128, allow_gp_lower=True)

    # PHerc1447 lower-2/3 requires explicit opt-in (allow_gp_lower=True AND allow_pherc1447_lower=True)
    with pytest.raises(fw.HoldoutViolationError, match="allow_pherc1447_lower"):
        firewall.assert_training_box_allowed("PHerc1447", 0, 128, allow_gp_lower=True)
    ok_1447 = firewall.assert_training_box_allowed(
        "PHerc1447",
        0,
        128,
        volume_id=firewall.gp_volumes["PHerc1447"].listed_volume_id,
        allow_gp_lower=True,
        allow_pherc1447_lower=True,
    )
    assert ok_1447["allowed"] is True

    # Whole-scroll control PHerc0211 is unconditionally excluded from all training/pseudo-labels
    with pytest.raises(fw.HoldoutViolationError, match="WHOLE-SCROLL CONTROL EXCLUSION"):
        firewall.assert_training_box_allowed("PHerc0211", 0, 128, allow_gp_lower=True)

    # Pilot default excludes all GP-13 volumes (e.g. PHerc0257)
    with pytest.raises(fw.HoldoutViolationError, match="PILOT FIREWALL"):
        firewall.assert_training_box_allowed("PHerc0257", 0, 128, allow_gp_lower=False)

    # Post-pilot lower region enforces 32-vx safety moat by default (12581 - 32 = 12549 for PHerc0257)
    ok = firewall.assert_training_box_allowed(
        "PHerc0257", 0, 12549, volume_id="20250821151750", allow_gp_lower=True
    )
    assert ok["allowed"] is True and ok["moat_margin_slices"] == 0 and ok["margin_slices"] == 32

    # Non-canonical GP rescan volume (PHerc1203 2.4um 20260319130212) MUST be rejected directly
    with pytest.raises(fw.HoldoutViolationError, match="NON-CANONICAL GP VOLUME"):
        firewall.assert_training_box_allowed(
            "PHerc1203", 0, 128, volume_id="20260319130212", allow_gp_lower=True
        )

    # Crossing into the 32-vx safety moat or highest third by even 1 slice MUST raise
    with pytest.raises(fw.HoldoutViolationError, match="TOP-THIRD RESERVE"):
        firewall.assert_training_box_allowed("PHerc0257", 12000, 12550, allow_gp_lower=True)

    # Misfiled PHerc1667 row belonging to PHercParis4 must be caught when Paris4 is in eval_parents
    with pytest.raises(fw.HoldoutViolationError, match="SPLIT LEAK"):
        firewall.assert_training_box_allowed(
            "PHerc1667",
            0,
            128,
            hf_row_path="PHerc1667/20230702185753/ec_4_1007511373_5_4",
            eval_parents=frozenset({"PHercParis4"}),
        )


def test_holdout_firewall_crop_limit_and_teacher_ancestry() -> None:
    firewall = fw.HoldoutFirewall()
    firewall.assert_inference_crop_legal(128, 9.362)
    firewall.assert_inference_crop_legal(256, 9.362)
    with pytest.raises(fw.HoldoutViolationError, match="CROP LIMIT"):
        firewall.assert_inference_crop_legal(257, 9.362)
    with pytest.raises(fw.HoldoutViolationError, match="CROP LIMIT"):
        firewall.assert_inference_crop_legal(268, 9.362, max_voxels=300)

    # PHerc0841 & PHerc0139 flagged as teacher-exposed under ink_3d_dino_guided
    t_0841 = firewall.check_teacher_ancestry(["scrollprize/ink_3d_dino_guided"], "PHerc0841")
    assert t_0841["teacher_exposed"] is True
    assert t_0841["leave_scroll_out_clean"] is False
    assert t_0841["reserved_final_eval_scroll"] is True

    # Scratch arm (0 teachers) is clean on PHerc0841
    t_clean = firewall.check_teacher_ancestry([], "PHerc0841")
    assert t_clean["leave_scroll_out_clean"] is True


def test_deterministic_eval_window_selector_and_tied_ap_scorecard() -> None:
    arr = np.full((128, 128), 255, dtype=np.uint8)
    arr[0:64, 0:64] = 0
    arr[0:64, 64:128] = 0
    arr[0:10, 64:74] = 1
    sel = fw.select_eval_windows({"row/a": arr}, window_px=64, per_stratum=8)
    assert sel["population_blank_windows"] == 1
    assert sel["population_ink_windows"] == 1
    assert sel["sampled_ink_pixels"] == 100

    # Tied constant score AP MUST equal weighted prevalence identically
    labels = np.array([1, 1, 0, 0, 0], dtype=np.uint8)
    weights = np.array([2.0, 2.0, 1.0, 1.0, 1.0], dtype=np.float64)
    const_scores = np.full(5, 0.25, dtype=np.float64)
    sc = fw.score_3d_ink_predictions(const_scores, labels, weights)
    assert abs(sc["weighted_ap"] - sc["weighted_prevalence"]) < 1e-12
    assert sc["all_zero_predictions"] is True
    assert sc["precision"] is None  # zero denominator never hidden

    # Paired bootstrap diff sanity
    win_a = [(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0, 0, 1, 1]), 1.0, 1)] * 4
    win_b = [(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]), 1.0, 1)] * 4
    boot = fw.paired_stratified_bootstrap_ap_diff(win_a, win_b, n_resamples=100, seed=20261201)
    assert boot["diff_b_minus_a"] == 0.0 and boot["valid_resamples"] == 100


# ---------------------------------------------------------------------------
# 2. Torch-free Physics & Augmentation Tests
# ---------------------------------------------------------------------------


def test_cubic_vs_linear_parity_phantom_suppresses_spurious_odd_signal() -> None:
    res = phys.verify_cubic_vs_linear_parity_phantom()
    assert res["max_spurious_odd_linear"] > 0.005
    assert res["cubic_passes_1e3"] is True
    assert res["suppression_ratio"] > 10.0


def test_smith_eig3x3_matches_numpy_eigh_and_physics_channels_finite() -> None:
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4, 4, 3, 3))
    j = np.einsum("...ik,...jk->...ij", a, a) + 0.1 * np.eye(3)
    l1, l2, l3, v1 = phys.smith_eig3x3_symmetric(
        j[..., 0, 0], j[..., 0, 1], j[..., 0, 2], j[..., 1, 1], j[..., 1, 2], j[..., 2, 2]
    )
    evals, evecs = np.linalg.eigh(j)
    assert np.allclose(l1, evals[..., 2], atol=1e-4)
    assert np.allclose(l2, evals[..., 1], atol=1e-4)
    assert np.allclose(l3, evals[..., 0], atol=1e-4)
    dots = np.abs(np.einsum("c...,...c->...", v1, evecs[..., :, 2]))
    assert float(np.min(dots)) > 0.999

    sample = pilot.generate_synthetic_scroll_crop(crop_size=16, seed=7)
    ch = phys.compute_deterministic_physics_channels(sample["ct"], rho_n=3.0, sigma_o=2.0, half_mass_ray=4)
    for key in ("ct_norm", "planarity", "areal_mass", "subsurface_odd_q"):
        assert ch[key].shape == (16, 16, 16)
        assert np.all(np.isfinite(ch[key]))


def test_no_zflip_augmentation_preserves_z_axis_and_cu_formula() -> None:
    sample = pilot.generate_synthetic_scroll_crop(crop_size=16, seed=11)
    # Tag unique gradient strictly along z
    z_ramp = np.arange(16, dtype=np.float32)[:, None, None] * np.ones((1, 16, 16), dtype=np.float32)
    sample["ink"] = z_ramp.copy()
    aug = pilot.augment_crop_no_zflip(sample, np.random.default_rng(99), noise_std_range=(0.0, 0.0))
    assert np.array_equal(aug["ink"], z_ramp)  # Z-order 100% preserved!

    # Degradation pitch ratio check (40 / 3.90083 with random subvoxel phase -> 9 or 10 per axis)
    hi = np.full((40, 40, 40), 120.0, dtype=np.float32)
    deg = pilot.degrade_hires_to_native_survey(hi, src_pitch_um=2.400, dst_pitch_um=9.362, noise_std_u8=0.0)
    assert all(9 <= s <= 10 for s in deg.shape)
    assert np.allclose(deg, 120.0, atol=1e-3)

    # Matched updates CU formula check (7 CU @ 18 CU/hr, 1.5s/update -> floor(0.9*7*3600/(18*1.5)) = 840 -> capped 800)
    assert pilot.compute_matched_updates_for_cu_budget(arm_cu_budget=7.0, cu_per_hour=18.0, sec_per_update=1.5) == 800
    assert pilot.compute_matched_updates_for_cu_budget(arm_cu_budget=7.0, cu_per_hour=18.0, sec_per_update=3.0) == 420


# ---------------------------------------------------------------------------
# 3. PyTorch Model, Cubic Lateral Sampling, Locality & 2-Arm Smoke Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_catmull_rom_3d_symmetry_polynomial_reproduction_and_gradients() -> None:
    import torch

    d = h = w = 12
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, dtype=torch.float32),
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    # Quadratic field f(z, y, x) = 0.2*x^2 + 0.3*y - 0.1*z + 1.5 (reproduced identically in interior!)
    vol = (0.2 * xx * xx + 0.3 * yy - 0.1 * zz + 1.5)[None, None, ...].requires_grad_(True)
    # Query off-grid interior coordinates
    coords = torch.stack([zz + 0.25, yy - 0.35, xx + 0.4], dim=-1).unsqueeze(0)
    sampled = m3d.sample_3d_cubic_catmull_rom(vol, coords)
    cz, cy, cx = coords[..., 0], coords[..., 1], coords[..., 2]
    exact = (0.2 * cx * cx + 0.3 * cy - 0.1 * cz + 1.5).unsqueeze(1)
    # Interior [2:-2, 2:-2, 2:-2] avoids border clamping
    err = float((sampled[:, :, 2:-2, 2:-2, 2:-2] - exact[:, :, 2:-2, 2:-2, 2:-2]).abs().max().item())
    assert err < 1e-4

    # Verify gradient flow
    sampled.sum().backward()
    assert vol.grad is not None and float(vol.grad.abs().sum().item()) > 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_crop_ink_3d_locality_and_two_arm_smoke_receipt(tmp_path: Path) -> None:
    res = pilot.run_synthetic_smoke_pilot(tmp_path / "smoke", crop_size=16, n_updates=2)
    assert res["status"] == "SMOKE_PASS"
    assert res["locality_check"]["passed_1e6"] is True
    assert res["locality_check"]["max_abs_diff"] <= 1e-6
    assert res["roi_pred_shape"] == [16, 16, 16]
    assert 0.0 <= res["roi_pred_range"][0] <= res["roi_pred_range"][1] <= 1.0

    # Verify 100% of trainable tensors updated in BOTH arms (0 accidentally frozen weights)
    for arm_dir, fname in (("arm_a", "arm_a_ink_only_training_receipt.json"), ("arm_b", "arm_b_joint_cubic_training_receipt.json")):
        rec_p = tmp_path / "smoke" / arm_dir / fname
        assert rec_p.is_file()
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        assert rec["frozen_param_count"] == 0
        assert rec["updated_trainable_tensors"] == rec["total_trainable_tensors"]
        assert rec["unchanged_trainable_tensors"] == []
        assert rec["hyperparams"]["allow_z_flip"] is False
        assert rec["hyperparams"]["lateral_mode"] == "cubic"
        assert rec["teacher_ancestry_audit"]["PHerc0841"]["leave_scroll_out_clean"] is True


# ---------------------------------------------------------------------------
# 4. Real-Data Registry, UV->XYZ->UV Round-Trip, Zarr v3 Shard Decoder & Job Pilot
# ---------------------------------------------------------------------------


def test_segment_registry_enforces_firewall_and_disjoint_splits() -> None:
    audit = ds.validate_segment_registry(ds.PILOT_V1_SEGMENTS)
    assert audit["valid"] is True
    assert audit["train_segments"] == 5
    assert audit["eval_segments"] == 2
    assert set(audit["train_parents"]).isdisjoint(set(audit["eval_parents"]))
    assert "PHerc0139" in audit["eval_parents"]

    # Injecting a GP-13 scroll or sealed scroll or eval parent into train MUST fail
    bad_gp = (
        ds.DonorSegmentSpec(
            segment_id="bad-gp",
            scroll="PHerc0211",
            split="train",
            volume_id="20250821151803",
            pitch_um=9.362,
            volume_uri="https://data.aws.ash2txt.org/x",
            tifxyz_uri="https://data.aws.ash2txt.org/x",
            labels_uri="https://data.aws.ash2txt.org/x",
            label_level="0",
        ),
    )
    with pytest.raises(fw.HoldoutViolationError, match="WHOLE-SCROLL CONTROL EXCLUSION"):
        ds.validate_segment_registry(bad_gp)
    bad_gp_other = (
        ds.DonorSegmentSpec(
            segment_id="bad-gp-0257",
            scroll="PHerc0257",
            split="train",
            volume_id="20250821151750",
            pitch_um=9.362,
            volume_uri="https://data.aws.ash2txt.org/x",
            tifxyz_uri="https://data.aws.ash2txt.org/x",
            labels_uri="https://data.aws.ash2txt.org/x",
            label_level="0",
        ),
    )
    with pytest.raises(fw.HoldoutViolationError, match="PILOT FIREWALL"):
        ds.validate_segment_registry(bad_gp_other)

    bad_sealed = (
        ds.DonorSegmentSpec(
            segment_id="bad-0841",
            scroll="PHerc0841",
            split="eval",
            volume_id="20250908011510",
            pitch_um=9.362,
            volume_uri="https://data.aws.ash2txt.org/x",
            tifxyz_uri="https://data.aws.ash2txt.org/x",
            labels_uri="https://data.aws.ash2txt.org/x",
            label_level="0",
        ),
    )
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        ds.validate_segment_registry(bad_sealed)

    bad_eval_leak = (
        ds.DonorSegmentSpec(
            segment_id="bad-0139-train",
            scroll="PHerc0139",
            split="train",
            volume_id="20250728140407",
            pitch_um=9.362,
            volume_uri="https://data.aws.ash2txt.org/x",
            tifxyz_uri="https://data.aws.ash2txt.org/x",
            labels_uri="https://data.aws.ash2txt.org/x",
            label_level="0",
        ),
    )
    with pytest.raises(fw.HoldoutViolationError, match="SPLIT LEAK"):
        ds.validate_segment_registry(bad_eval_leak)


def test_uv_xyz_uv_roundtrip_and_zarr_v3_sharded_decoder() -> None:
    rt = ds.verify_uv_xyz_uv_roundtrip(crop_size=32, pitch_um=9.362)
    assert rt["passed"] is True
    assert rt["weighted_ap"] == 1.0
    assert rt["bleed_ratio"] == 0.0

    # Construct synthetic 2x2 Zarr v3 sharded buffer (inner 4x4, shard 8x8) with 1 sparse missing tile
    from numcodecs import Blosc

    codec = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    expected = np.zeros((8, 8), dtype=np.uint8)
    expected[0:4, 0:4] = np.arange(16, dtype=np.uint8).reshape(4, 4)
    expected[4:8, 4:8] = 255

    t00 = codec.encode(expected[0:4, 0:4].tobytes())
    t11 = codec.encode(expected[4:8, 4:8].tobytes())
    off00 = 0
    off11 = len(t00)
    missing = struct.pack("<QQ", 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF)
    index = struct.pack("<QQ", off00, len(t00)) + missing + missing + struct.pack("<QQ", off11, len(t11))
    buf_end = t00 + t11 + index + b"\x00\x00\x00\x00"
    dec_end = ds.decode_zarr_v3_sharded_2d_buffer(
        buf_end, shard_shape=(8, 8), inner_shape=(4, 4), index_location="end", inner_codec="blosc", has_crc32c=True
    )
    assert np.array_equal(dec_end, expected)

    # Also verify index_location="start" without crc32c
    idx_start_len = len(index)
    index_start = (
        struct.pack("<QQ", idx_start_len, len(t00))
        + missing
        + missing
        + struct.pack("<QQ", idx_start_len + len(t00), len(t11))
    )
    buf_start = index_start + t00 + t11
    dec_start = ds.decode_zarr_v3_sharded_2d_buffer(
        buf_start, shard_shape=(8, 8), inner_shape=(4, 4), index_location="start", inner_codec="blosc", has_crc32c=False
    )
    assert np.array_equal(dec_start, expected)


def _load_job_ink3d_pilot_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "job_ink3d_pilot.py"
    spec = importlib.util.spec_from_file_location("job_ink3d_pilot_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_job_ink3d_pilot_gpu_policy_and_lazy_torch() -> None:
    mod = _load_job_ink3d_pilot_module()
    if not HAS_TORCH:
        assert "torch" not in sys.modules
    assert mod.is_top_tier_gpu("NVIDIA H100 80GB HBM3") is True
    assert mod.is_top_tier_gpu("NVIDIA RTX PRO 6000 Blackwell") is True
    assert mod.is_top_tier_gpu("NVIDIA A100-SXM4-40GB") is True
    assert mod.is_top_tier_gpu("Tesla T4") is False
    assert mod.is_top_tier_gpu("NVIDIA L4") is False


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_job_ink3d_pilot_end_to_end_dry_test(tmp_path: Path) -> None:
    mod = _load_job_ink3d_pilot_module()
    work_dir = tmp_path / "work"
    out_tar = tmp_path / "ink3d_pilot_v1_results.tar.gz"
    sentinel = tmp_path / "ALL_INK3D_PILOT_DONE"

    res = mod.run_pilot_pipeline(
        work_dir=work_dir,
        out_tar=out_tar,
        done_sentinel=sentinel,
        block_size_train=24,
        crop_size_train=16,
        crop_size_eval=16,
        force_updates=2,
        synthetic_dry_test=True,
    )
    assert res["status"] == "ALL_INK3D_PILOT_DONE"
    assert res["locality_passed"] is True
    assert out_tar.is_file()
    assert fw.sha256_file(out_tar) == res["tar_sha256"]

    sent_data = json.loads(sentinel.read_text(encoding="utf-8"))
    assert sent_data["tar_sha256"] == res["tar_sha256"]

    summary = json.loads((work_dir / "PILOT_V1_RESULTS.json").read_text(encoding="utf-8"))
    assert summary["roundtrip_geometry_check"]["passed"] is True
    assert summary["registry_audit"]["valid"] is True
    assert summary["paired_bootstrap_b_minus_a"] is not None
    assert summary["head_supervision_audit"]["unexpected_unchanged_tensors_arm_a"] == []
    assert summary["head_supervision_audit"]["unexpected_unchanged_tensors_arm_b"] == []
    for arm_key in ("eval_arm_a", "eval_arm_b"):
        ev = summary[arm_key]
        assert ev["eval_geometry_mode"] == "3d_synthetic_halo_excluded"
        assert "primary" in ev
        assert "displaced_48um_null" in ev
        assert "z_shuffled_null" in ev
        assert "per_segment" in ev and len(ev["per_segment"]) == 2


def test_rasterize_rejects_off_edge_tangential_voxels() -> None:
    from vesuvius_lab import tifxyz

    # Finite planar mesh at x=16 spanning only y in [8, 24], z in [8, 24] inside a 32^3 crop
    gh, gw = 5, 5
    stride = 4.0
    gi, gj = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(gi, 16.0), 8.0 + gj * stride, 8.0 + gi * stride], axis=0)
    mesh = tifxyz.Tifxyz(
        xyz=xyz, valid=np.ones((gh, gw), dtype=bool), stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]}
    )
    pix_h, pix_w = mesh.pixel_shape
    ink_2d = np.zeros((pix_h, pix_w), dtype=np.uint8)
    sup_2d = np.ones((pix_h, pix_w), dtype=np.uint8)
    targs = ds.rasterize_mesh_crop_targets(mesh, ink_2d, sup_2d, (0, 0, 0), crop_size=32, pitch_um=9.362)

    # Interior point (z=16, y=16, x=16) projects onto sheet -> recto == 1.0
    assert targs["recto"][16, 16, 16] > 0.99
    # Off-edge point in same plane (z=16, y=4, x=16): abs_d_um == 0, tangential dist = 4 vx > 0.85 vx -> recto == 0.0!
    assert targs["recto"][16, 4, 16] == 0.0
    assert targs["ink_mask"][16, 4, 16] == 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_steady_state_metering_and_2d_mesh_slab_eval(tmp_path: Path) -> None:
    from vesuvius_lab import tifxyz

    mod = _load_job_ink3d_pilot_module()
    samples = [pilot.generate_synthetic_scroll_crop(16, seed=900 + i, has_ink=(i % 2 == 0)) for i in range(2)]
    hp = pilot.PilotHyperparams(crop_size_train=16, crop_size_infer=16, stride_infer=8, grad_accum_steps=1)
    sec_per_upd = mod.meter_steady_state_sec_per_update(
        hp=hp, samples=samples, device="cpu", use_bf16=False, n_warmup=1, n_timed=2
    )
    assert 0.0 < sec_per_upd < 30.0

    # Stage a real Tifxyz mesh + 2D ink/supervision arrays on disk and verify 2d_mesh_slab evaluation mode
    cache_root = tmp_path / "bank"
    seg_dir = cache_root / "eval" / "planar_seg"
    gh, gw = 5, 5
    stride = 4.0
    gi, gj = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(gi, 8.0), gj * stride, gi * stride], axis=0)
    mesh = tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((gh, gw), dtype=bool),
        stride=stride,
        meta={"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride]},
    )
    tifxyz.write_tifxyz(seg_dir / "mesh", mesh)
    pix_h, pix_w = mesh.pixel_shape
    ink_2d = np.zeros((pix_h, pix_w), dtype=np.uint8)
    sup_2d = np.ones((pix_h, pix_w), dtype=np.uint8)
    ink_2d[5:11, 5:11] = 255
    np.save(seg_dir / "ink_2d.npy", ink_2d, allow_pickle=False)
    np.save(seg_dir / "sup_2d.npy", sup_2d, allow_pickle=False)

    model = m3d.build_crop_ink_3d(geometry=False, lateral_mode="cubic", in_channels=1)
    eval_rec = {
        "segment_id": "planar_seg",
        "scroll": "PHerc0139",
        "pitch_um": 9.362,
        "crop_origin_zyx": [0, 0, 0],
        "mesh_dir": "eval/planar_seg/mesh",
        "ink_2d_path": "eval/planar_seg/ink_2d.npy",
        "sup_2d_path": "eval/planar_seg/sup_2d.npy",
    }
    ev, wins = mod.evaluate_arm_on_eval_cubes(
        model,
        [samples[0]],
        [eval_rec],
        crop_size=16,
        stride=8,
        device="cpu",
        use_bf16=False,
        cache_root=cache_root,
    )
    assert ev["eval_geometry_mode"] == "2d_mesh_slab"
    assert len(wins) == 1
    # Exact 2D surface pixel count <= pix_h * pix_w (289), never inflated 3D slab voxel count!
    assert ev["primary"]["n_pixels"] <= pix_h * pix_w
    assert ev["primary"]["n_positive"] == int((ink_2d > 0).sum())
    assert ev["displaced_48um_null"] is not None
    assert ev["z_shuffled_null"] is not None


def test_vectorized_weighted_ap_matches_reference_loop() -> None:
    def _ref_loop_ap(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float | None:
        s = np.asarray(scores, dtype=np.float64).ravel()
        y = (np.asarray(labels).ravel() > 0).astype(np.float64)
        w = np.asarray(weights, dtype=np.float64).ravel()
        total_pos = float(np.sum(w * y))
        if s.size == 0 or total_pos <= 0.0:
            return None
        order = np.argsort(-s, kind="mergesort")
        s_ord, wy_ord, w_ord = s[order], (w * y)[order], w[order]
        _, starts = np.unique(-s_ord, return_index=True)
        ends = np.append(starts[1:], s_ord.size)
        cum_tp = cum_w = ap = prev_rec = 0.0
        for st, en in zip(starts, ends, strict=True):
            cum_tp += float(np.sum(wy_ord[st:en]))
            cum_w += float(np.sum(w_ord[st:en]))
            rec = cum_tp / total_pos
            prec = cum_tp / cum_w if cum_w > 0.0 else 0.0
            ap += (rec - prev_rec) * prec
            prev_rec = rec
        return float(ap)

    rng = np.random.default_rng(20261202)
    cases = [
        # Continuous float32 scores
        (rng.random(500).astype(np.float32), rng.integers(0, 2, size=500), rng.uniform(0.1, 3.0, size=500)),
        # Heavy ties (quantized scores)
        (np.round(rng.random(400), 1), rng.integers(0, 2, size=400), rng.uniform(0.5, 2.0, size=400)),
        # Zero-weight groups at start, middle, and end + ties
        (
            np.array([0.9, 0.9, 0.5, 0.5, 0.2, 0.1]),
            np.array([1, 0, 1, 0, 1, 0]),
            np.array([0.0, 0.0, 2.0, 1.0, 3.0, 0.0]),
        ),
        # All-tied constant scores
        (np.full(50, 0.42), (np.arange(50) % 3 == 0).astype(np.uint8), rng.uniform(0.5, 5.0, size=50)),
        # Single positive element
        (np.array([0.7]), np.array([1]), np.array([2.5])),
    ]
    for sc, lb, wt in cases:
        got = fw.weighted_average_precision_tied(sc, lb, wt)
        ref = _ref_loop_ap(sc, lb, wt)
        assert got is not None and ref is not None
        assert abs(got - ref) <= 1e-12


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_job_ink3d_pilot_eval_only_verifies_checkpoint_sha256(tmp_path: Path) -> None:
    mod = _load_job_ink3d_pilot_module()
    work_dir = tmp_path / "work"
    res1 = mod.run_pilot_pipeline(
        work_dir=work_dir,
        out_tar=tmp_path / "run1.tar.gz",
        done_sentinel=tmp_path / "DONE1",
        block_size_train=24,
        crop_size_train=16,
        crop_size_eval=16,
        force_updates=2,
        synthetic_dry_test=True,
    )
    res2 = mod.run_pilot_pipeline(
        work_dir=work_dir,
        out_tar=tmp_path / "run2.tar.gz",
        done_sentinel=tmp_path / "DONE2",
        block_size_train=24,
        crop_size_train=16,
        crop_size_eval=16,
        eval_only=True,
        synthetic_dry_test=True,
    )
    assert res2["status"] == "ALL_INK3D_PILOT_DONE"
    assert res2["locality_passed"] is True
    assert res2["paired_bootstrap_b_minus_a"] == res1["paired_bootstrap_b_minus_a"]
    summary2 = json.loads((work_dir / "PILOT_V1_RESULTS.json").read_text(encoding="utf-8"))
    assert summary2["eval_only_reuse"] is True
    assert summary2["eval_same_scroll_arm_a"] is not None
    assert summary2["eval_same_scroll_arm_b"] is not None
    assert summary2["paired_bootstrap_same_scroll_b_minus_a"] is not None

    # Tampering with saved checkpoint MUST trigger SHA-256 mismatch error
    ckpt_b = work_dir / "arm_b" / "arm_b_joint_cubic_final.pth"
    ckpt_b.write_bytes(ckpt_b.read_bytes() + b"\x00")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        mod.run_pilot_pipeline(
            work_dir=work_dir,
            out_tar=tmp_path / "run3.tar.gz",
            done_sentinel=tmp_path / "DONE3",
            block_size_train=24,
            eval_only=True,
            synthetic_dry_test=True,
        )


def test_v1_1_registry_same_scroll_disjointness_and_normal_audit() -> None:
    from vesuvius_lab import tifxyz

    audit = ds.validate_segment_registry(ds.PILOT_V1_1_SEGMENTS)
    assert audit["valid"] is True
    assert audit["train_segments"] == 7
    assert audit["val_same_scroll_segments"] == 1
    assert audit["eval_segments"] == 3
    assert set(audit["train_parents"]).isdisjoint(set(audit["eval_parents"]))

    # Overlapping same-scroll train/val row_frac MUST fail HoldoutViolationError
    bad_overlap = (
        ds.PILOT_V1_1_SEGMENTS[0],
        ds.DonorSegmentSpec(
            segment_id="PHerc0814-bad-val",
            scroll="PHerc0814",
            split="val_same_scroll",
            volume_id="20250804134230",
            pitch_um=9.362,
            volume_uri=ds.PILOT_V1_1_SEGMENTS[0].volume_uri,
            tifxyz_uri=ds.PILOT_V1_1_SEGMENTS[0].tifxyz_uri,
            labels_uri=ds.PILOT_V1_1_SEGMENTS[0].labels_uri,
            label_level="2",
            row_frac=(0.70, 1.0),  # gap 0.02 < 0.05!
        ),
    )
    with pytest.raises(fw.HoldoutViolationError, match="buffer"):
        ds.validate_segment_registry(bad_overlap)

    # Normal profile audit: centered sheet passes, air-gap offset rejected
    gh, gw = 8, 8
    stride = 4.0
    gi, gj = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(gi, 16.0), gj * stride, gi * stride], axis=0)
    mesh = tifxyz.Tifxyz(
        xyz=xyz, valid=np.ones((gh, gw), dtype=bool), stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]}
    )
    ct_good = np.full((32, 32, 32), 20, dtype=np.uint8)
    ct_good[:, :, 14:19] = 150  # bright papyrus centered at x=16 (d=0)
    a_good = ds.audit_crop_normal_profile(ct_good, (0, 0, 0), mesh, pitch_um=9.362)
    assert a_good["air_gap_rejected"] is False
    assert a_good["peak_offset_um"] == 0

    ct_air = np.full((32, 32, 32), 20, dtype=np.uint8)
    ct_air[:, :, 20:25] = 150  # bright sheet shifted +5 vx (~+47 um) away from x=16
    a_air = ds.audit_crop_normal_profile(ct_air, (0, 0, 0), mesh, pitch_um=9.362)
    assert a_air["air_gap_rejected"] is True

    # Random subcropping from 24^3 -> 16^3 preserves surface intersection
    blk = pilot.generate_synthetic_scroll_crop(24, seed=77, has_ink=True)
    sub = pilot.sample_random_subcrop(blk, 16, np.random.default_rng(12), prefer_ink=True)
    assert sub["ct"].shape == (16, 16, 16)
    assert sub["normal_xyz"].shape == (3, 16, 16, 16)
    assert float(sub["ink_mask"].sum()) > 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_v1_1_calibrated_loss_overfits_both_arms_above_half_prob() -> None:
    import torch

    sample = pilot.generate_synthetic_scroll_crop(24, seed=303, has_ink=True)
    for geom in (False, True):
        torch.manual_seed(20261201)
        model = m3d.build_crop_ink_3d(geometry=geom, lateral_mode="cubic", in_channels=1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        batch = pilot._sample_to_torch_batch(sample, use_physics_channels=False, device="cpu")
        for _ in range(52):
            opt.zero_grad(set_to_none=True)
            out = model(batch["ct"])
            loss, _ = m3d.compute_ink3d_loss(out, batch, geometry=geom, use_teacher=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p = out["ink"].detach().numpy()[0, 0]
        m = sample["ink_mask"] > 0.05
        ap = fw.weighted_average_precision_tied(p[m], sample["ink"][m] > 0.5)
        assert float(p[m].max()) > 0.70  # crosses 0.50 cleanly (no V1 probability ceiling!)
        assert ap is not None and ap > 0.90


def test_v2_0_registry_label_shift_and_ct_peak_snap_alignment() -> None:
    from vesuvius_lab import tifxyz

    audit = ds.validate_segment_registry(ds.PILOT_V2_0_SEGMENTS)
    assert audit["valid"] is True
    by_id = {s.segment_id: s for s in ds.PILOT_V2_0_SEGMENTS}
    assert by_id["PHerc0814-20260226000000"].label_shift_yx == (0, 0)
    assert by_id["PHerc0814-20260226000000-val"].label_shift_yx == (0, 0)
    assert by_id["PHerc0009B-20250919125754"].label_shift_yx == (-5, -8)
    assert by_id["PHerc0139-w040"].label_shift_yx == (0, 0)
    assert by_id["PHerc0139-w044"].label_shift_yx == (0, 0)

    # Zero-padded non-wrapping 2D shift parity with train_ink_detector._shift_mask_2d
    m = np.zeros((20, 20), dtype=np.uint8)
    m[10, 10] = 255
    ms = ds.shift_mask_2d(m, -8, -7)
    assert ms[2, 3] == 255 and int(ms.sum()) == 255
    assert ds.shift_mask_2d(m, -15, 0).sum() == 0  # clipped cleanly, never wrapped!

    # Model-free CT normal-peak snap on a +20 um drifted sheet
    gh, gw = 10, 10
    stride = 4.0
    gi, gj = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(gi, 14.0), gj * stride, gi * stride], axis=0)
    mesh = tifxyz.Tifxyz(
        xyz=xyz, valid=np.ones((gh, gw), dtype=bool), stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]}
    )
    # Place real papyrus peak at x=16.5 (+2.5 vx ~ +23.4 um from mesh x=14.0 along normal -x or +x)
    t_row, t_col, _ = tifxyz.node_tangents(mesh.xyz, mesh.valid)
    raw_n = np.cross(t_row, t_col, axis=0)
    nx_sign = 1.0 if float(raw_n[0, 5, 5]) > 0 else -1.0
    peak_x = 14.0 + nx_sign * 2.5
    xx = np.arange(36, dtype=np.float32)[None, None, :]
    ct = np.clip(20.0 + 160.0 * np.exp(-0.5 * ((xx - peak_x) / 1.2) ** 2), 0.0, 255.0).astype(np.uint8)
    ct = np.broadcast_to(ct, (36, 36, 36)).copy()

    pre = ds.audit_crop_normal_profile(ct, (0, 0, 0), mesh, pitch_um=9.362, offsets_um=ds.NORMAL_SNAP_OFFSETS_UM)
    assert pre["peak_offset_um"] is not None and 16 <= int(pre["peak_offset_um"]) <= 28
    snap_um = float(pre["peak_offset_um"])
    post = ds.audit_crop_normal_profile(
        ct, (0, 0, 0), mesh, pitch_um=9.362, offsets_um=(-24, -12, 0, 12, 24), base_normal_offset_um=snap_um
    )
    assert post["peak_offset_um"] == 0


def test_v2_0_air_only_recto_void_ignores_adjacent_bright_wraps() -> None:
    from vesuvius_lab import tifxyz

    gh, gw = 10, 10
    stride = 4.0
    gi, gj = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(gi, 12.0), gj * stride, gi * stride], axis=0)
    mesh = tifxyz.Tifxyz(
        xyz=xyz, valid=np.ones((gh, gw), dtype=bool), stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]}
    )
    pix_h, pix_w = mesh.pixel_shape
    ink_2d = np.zeros((pix_h, pix_w), dtype=np.uint8)
    sup_2d = np.ones((pix_h, pix_w), dtype=np.uint8)

    # Two identical bright papyrus wraps: target at x=12, unlabeled neighbor wrap at x=24 (~112 um away), air at x=18
    ct = np.full((36, 36, 36), 15, dtype=np.uint8)
    ct[:, :, 11:14] = 170
    ct[:, :, 23:26] = 170

    t_legacy = ds.rasterize_mesh_crop_targets(
        mesh, ink_2d, sup_2d, (0, 0, 0), crop_size=36, pitch_um=9.362, ct_zyx=ct, air_only_recto_void=False
    )
    t_v2 = ds.rasterize_mesh_crop_targets(
        mesh, ink_2d, sup_2d, (0, 0, 0), crop_size=36, pitch_um=9.362, ct_zyx=ct, air_only_recto_void=True
    )
    # Legacy wrongly supervises bright neighbor wrap x=24 as recto=0 (recto_mask==1)
    assert float(t_legacy["recto_mask"][18, 18, 24]) == 1.0
    assert float(t_legacy["recto"][18, 18, 24]) == 0.0
    # V2.0 ignores bright neighbor wrap x=24 (recto_mask==0), supervises air x=18 as void, target x=12 as recto=1
    assert float(t_v2["recto_mask"][18, 18, 24]) == 0.0
    assert float(t_v2["recto_mask"][18, 18, 18]) == 1.0 and float(t_v2["recto"][18, 18, 18]) == 0.0
    assert float(t_v2["recto_mask"][18, 18, 12]) == 1.0 and float(t_v2["recto"][18, 18, 12]) == 1.0


def test_v2_0_kill_gate_logic() -> None:
    import importlib.util

    job_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "job_ink3d_pilot.py"
    spec = importlib.util.spec_from_file_location("job_ink3d_pilot_gate_test", job_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    passing_doc = {
        "primary": {"weighted_ap": 0.62, "weighted_prevalence": 0.40, "all_zero_predictions": False},
        "displaced_48um_null": {"weighted_ap": 0.45},
        "z_shuffled_null": {"weighted_ap": 0.42},
    }
    failing_all_zero = {
        "primary": {"weighted_ap": 0.62, "weighted_prevalence": 0.40, "all_zero_predictions": True},
        "displaced_48um_null": {"weighted_ap": 0.45},
        "z_shuffled_null": {"weighted_ap": 0.42},
    }
    failing_null = {
        "primary": {"weighted_ap": 0.56, "weighted_prevalence": 0.40, "all_zero_predictions": False},
        "displaced_48um_null": {"weighted_ap": 0.53},
        "z_shuffled_null": {"weighted_ap": 0.42},
    }
    g_pass = mod.evaluate_v2_0_kill_gate(failing_null, failing_all_zero, passing_doc)
    assert g_pass["gate_passed"] is True and g_pass["verdict"] == "PASS_PROMOTE_V2_1"
    assert g_pass["arms"]["arm_b_k_sigmoid"]["passed"] is True
    assert g_pass["arms"]["arm_b_hk"]["passed"] is False

    g_fail = mod.evaluate_v2_0_kill_gate(failing_null, failing_all_zero, failing_null)
    assert g_fail["gate_passed"] is False and g_fail["verdict"] == "FAIL_HOLD_FOR_FORENSICS"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_v2_0_4stage_15m_model_params_locality_grad_ckpt_and_multi_head_roi() -> None:
    model_full = m3d.build_crop_ink_3d(
        geometry=True, lateral_mode="cubic", in_channels=1, base_channels=m3d.V2_BASE_CHANNELS, use_grad_checkpoint=True
    )
    n_params = sum(p.numel() for p in model_full.parameters())
    assert 14_000_000 <= n_params <= 17_500_000, f"Unexpected V2.0 param count: {n_params}"
    assert len(model_full.enc) == 5 and len(model_full.dec) == 4  # 4 downsample stages!

    # Lightweight 4-stage model for fast CPU locality + grad-checkpoint + multi-head ROI parity check
    small_v2 = m3d.build_crop_ink_3d(
        geometry=True, lateral_mode="cubic", in_channels=1, base_channels=(8, 8, 16, 16, 24), use_grad_checkpoint=True
    )
    loc = m3d.verify_crop_locality(small_v2, crop_size=16)
    assert loc["passed_1e6"] is True and loc["max_abs_diff"] <= 1e-6

    small_v2.train()
    sample = pilot.generate_synthetic_scroll_crop(16, seed=91, has_ink=True)
    batch = pilot._sample_to_torch_batch(sample, use_physics_channels=False, device="cpu")
    out = small_v2(batch["ct"])
    loss, _ = m3d.compute_ink3d_loss(out, batch, geometry=True, use_teacher=False)
    loss.backward()
    grads_present = sum(1 for p in small_v2.parameters() if p.grad is not None and float(p.grad.abs().sum().item()) > 0)
    assert grads_present >= len(list(small_v2.parameters())) - 2  # only unused ir head has 0 grad when ir_mask==0

    multi = m3d.predict_volume_roi_3d_multi(
        small_v2, sample["ct"], output_keys=("ink", "ink_cond"), crop_size=16, stride=8, device="cpu"
    )
    single_k = m3d.predict_volume_roi_3d(
        small_v2, sample["ct"], output_key="ink_cond", crop_size=16, stride=8, device="cpu"
    )
    assert np.allclose(multi["ink_cond"], single_k, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_v2_0_catmull_rom_custom_autograd_parity_and_vram_under_10gb() -> None:
    import torch

    # 1. Exact forward & backward gradient parity vs reference autograd (including boundary clamping!)
    torch.manual_seed(20261202)
    vol_a = torch.randn(1, 4, 10, 10, 10, dtype=torch.float32, requires_grad=True)
    vol_b = vol_a.detach().clone().requires_grad_(True)
    coords_a = (torch.rand(1, 10, 10, 10, 3, dtype=torch.float32) * 11.0 - 0.5).requires_grad_(True)
    coords_b = coords_a.detach().clone().requires_grad_(True)
    w_loss = torch.randn(1, 4, 10, 10, 10, dtype=torch.float32)

    out_custom = m3d.sample_3d_cubic_catmull_rom(vol_a, coords_a)
    out_ref = m3d._sample_3d_cubic_catmull_rom_autograd_ref(vol_b, coords_b)
    assert float((out_custom - out_ref).abs().max().item()) < 1e-5

    (out_custom * w_loss).sum().backward()
    (out_ref * w_loss).sum().backward()
    assert vol_a.grad is not None and vol_b.grad is not None
    assert coords_a.grad is not None and coords_b.grad is not None
    assert float((vol_a.grad - vol_b.grad).abs().max().item()) < 1e-5
    assert float((coords_a.grad - coords_b.grad).abs().max().item()) < 1e-5

    # 1b. Verify partial needs_input_grad & bf16 volume dtype preservation
    vol_bf16 = vol_a.detach().to(torch.bfloat16).requires_grad_(True)
    coords_nograd = coords_a.detach().clone().requires_grad_(False)
    out_bf16 = m3d.sample_3d_cubic_catmull_rom(vol_bf16, coords_nograd)
    assert out_bf16.dtype == torch.bfloat16
    out_bf16.float().sum().backward()
    assert vol_bf16.grad is not None and vol_bf16.grad.dtype == torch.bfloat16

    vol_nograd = vol_a.detach().clone().requires_grad_(False)
    coords_only = coords_a.detach().clone().requires_grad_(True)
    m3d.sample_3d_cubic_catmull_rom(vol_nograd, coords_only).sum().backward()
    assert coords_only.grad is not None and torch.isfinite(coords_only.grad).all()

    # 2. Exact saved_tensors memory audit for V2_BASE_CHANNELS Arm B (cubic, use_grad_checkpoint=True)
    #    scaled O(N^3) from 32^3 -> 160^3 (5^3 = 125x): MUST stay well under 6 GB for A100-40GB!
    model = m3d.build_crop_ink_3d(
        geometry=True,
        lateral_mode="cubic",
        in_channels=1,
        base_channels=m3d.V2_BASE_CHANNELS,
        use_grad_checkpoint=True,
    )
    model.train()
    param_ptrs = {int(p.untyped_storage().data_ptr()) for p in model.parameters()}
    seen_ptrs: set[int] = set()
    act_bytes_32 = 0

    def _pack(t):
        nonlocal act_bytes_32
        ptr = int(t.untyped_storage().data_ptr())
        if ptr not in seen_ptrs and ptr not in param_ptrs:
            seen_ptrs.add(ptr)
            act_bytes_32 += int(t.numel() * t.element_size())
        return t

    sample = pilot.generate_synthetic_scroll_crop(32, seed=55, has_ink=True)
    batch = pilot._sample_to_torch_batch(sample, use_physics_channels=False, device="cpu")
    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda x: x):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = model(batch["ct"])
        loss, _ = m3d.compute_ink3d_loss(out, batch, geometry=True, use_teacher=False)
    scaled_160_gb = (act_bytes_32 * ((160.0 / 32.0) ** 3)) / (1024.0**3)
    assert scaled_160_gb < 6.0, f"Arm B cubic saved activations scaled to 160^3 = {scaled_160_gb:.2f} GB >= 6 GB!"
    loss.backward()


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available in default non-torch env")
def test_v2_0_pipeline_dry_test_and_eval_only_roundtrip(tmp_path: Path) -> None:
    import importlib.util

    job_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "job_ink3d_pilot.py"
    spec = importlib.util.spec_from_file_location("job_ink3d_pilot_v2_test", job_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    work = tmp_path / "v2_work"
    res = mod.run_pilot_pipeline(
        work_dir=work,
        out_tar=tmp_path / "v2.tar.gz",
        done_sentinel=tmp_path / "DONE_V2",
        pilot_version="v2.0",
        block_size_train=24,
        crop_size_train=16,
        crop_size_eval=16,
        base_channels=(8, 8, 16, 16, 24),
        force_updates=2,
        synthetic_dry_test=True,
    )
    assert res["locality_passed"] is True
    summary = json.loads((work / "PILOT_V1_RESULTS.json").read_text(encoding="utf-8"))
    assert summary["pilot_version"] == "v2.0"
    assert summary["v2_0_kill_gate"] is not None
    assert "eval_same_scroll_arm_b_ink_cond" in summary
    assert "eval_arm_b_ink_cond" in summary
    assert summary["arm_b_receipt"]["hyperparams"]["base_channels"] == [8, 8, 16, 16, 24]
    assert summary["arm_b_receipt"]["hyperparams"]["use_grad_checkpoint"] is True

    # Verify --eval-only cleanly deserializes base_channels list->tuple & matches receipts
    res_ev = mod.run_pilot_pipeline(
        work_dir=work,
        out_tar=tmp_path / "v2_ev.tar.gz",
        done_sentinel=tmp_path / "DONE_V2_EV",
        pilot_version="v2.0",
        block_size_train=24,
        crop_size_train=16,
        crop_size_eval=16,
        eval_only=True,
        synthetic_dry_test=True,
    )
    assert res_ev["locality_passed"] is True
