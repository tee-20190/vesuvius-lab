"""Comprehensive unit & integration tests for KA-3D Arm S upgrades (#159).

Covers:
1. Retiring `h*k` multiplication (`use_surface_product=False` default) while keeping `surface_logit`
   strictly as an auxiliary head (with `use_surface_product=True` legacy compatibility).
2. Matched-brightness paired ranking loss (`compute_matched_brightness_paired_loss`) — nonzero finite
   gradient on equal-brightness ink/blank cubes, directional monotonicity, and exact zero-safety on
   pure-blank / pure-ink cubes.
3. 4-channel cube-local physics inference & `verify_crop_locality()` parity (`<= 1e-6`).
4. Compact uint8/int8 compressed `.npz` shard roundtrip (`~8x` RAM / `>5x` disk savings) +
   `LazyShardCropBank` streaming.
5. Real `Frag1` (`PHercParis2Fr47`) MTF/NPS degradation (`degrade_hires_to_native_survey`) + continuous
   optical IR & ink rasterization (offline pure-array contract).
6. Firewall rules: `PHerc1447` lower 2/3 (`z < 16,198`) requires explicit `allow_gp_lower=True` +
   `allow_pherc1447_lower=True`, `PHerc0257` lower 2/3 (`z < 12,581`) allowed under `allow_gp_lower=True`,
   `PHerc0841` unconditionally sealed under ALL flags, and `attach_arm_t_teacher_to_shard` firewall enforcement.
7. End-to-end CPU-hm compact bank build (`job_ka3d_build_bank`) -> `--prebuilt-bank-dir` Arm S training
   with `--use-teacher` + `--use-physics-channels` & receipt/locality verification.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_arm_s_data as arm_s
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_model as m3d
from vesuvius_lab import ink3d_pilot as pilot

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _load_script_module(rel_path: str, name: str):
    root = Path(__file__).resolve().parents[1]
    script = root / rel_path
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_arm_s_retires_surface_product_and_keeps_auxiliary_surface_head():
    import torch

    torch.manual_seed(17)
    model_arm_s = m3d.build_crop_ink_3d(
        geometry=True,
        lateral_mode="trilinear",
        base_channels=(8, 16, 24),
        use_surface_product=False,
    )
    x = torch.randn(1, 1, 16, 16, 16) * 40.0 + 120.0
    out = model_arm_s(x)

    # Arm S emits k.sigmoid() directly as `ink`, NOT h.sigmoid() * k.sigmoid()
    k_prob = out["ink_logit"].sigmoid()
    joint_prob = out["surface_logit"].sigmoid() * k_prob
    assert torch.allclose(out["ink"], k_prob, atol=1e-6)
    assert torch.allclose(out["ink_cond"], k_prob, atol=1e-6)
    assert torch.allclose(out["ink_joint_legacy"], joint_prob, atol=1e-6)
    assert float((out["ink"] - joint_prob).abs().max().item()) > 1e-3

    # Surface auxiliary head still receives gradients from `l_s`
    sample = pilot.generate_synthetic_scroll_crop(16, seed=99, has_ink=True)
    batch = pilot._sample_to_torch_batch(sample, device="cpu", use_physics_channels=False)
    out_b = model_arm_s(batch["ct"])
    loss, ldict = m3d.compute_ink3d_loss(out_b, batch, geometry=True, use_paired_brightness_loss=True)
    loss.backward()
    assert ldict["l_s"] > 0.0
    assert model_arm_s.surface.weight.grad is not None
    assert float(model_arm_s.surface.weight.grad.abs().sum().item()) > 0.0

    # Legacy `use_surface_product=True` still matches h.sigmoid() * k.sigmoid()
    model_legacy = m3d.build_crop_ink_3d(
        geometry=True,
        lateral_mode="trilinear",
        base_channels=(8, 16, 24),
        use_surface_product=True,
    )
    model_legacy.load_state_dict(model_arm_s.state_dict())
    out_leg = model_legacy(x)
    assert torch.allclose(out_leg["ink"], out_leg["surface_logit"].sigmoid() * out_leg["ink_logit"].sigmoid(), atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_arm_s_matched_brightness_paired_loss_and_zero_safety():
    import torch

    rng = np.random.default_rng(20261202)
    shape = (1, 1, 16, 16, 16)
    # Identical CT brightness distribution for ink and blank voxels
    ct = torch.from_numpy(rng.uniform(80.0, 160.0, size=shape).astype(np.float32))
    mask = torch.zeros(shape, dtype=torch.float32)
    mask[:, :, 8, :, :] = 1.0
    ink = torch.zeros(shape, dtype=torch.float32)
    ink[:, :, 8, :8, :] = 1.0  # half ink, half blank on same sheet

    # Case 1: equal logits -> finite positive loss and opposing gradients (+ on blank, - on ink)
    k_eq = torch.zeros(shape, dtype=torch.float32, requires_grad=True)
    loss_eq = m3d.compute_matched_brightness_paired_loss(k_eq, ink, mask, ct)
    assert float(loss_eq.item()) > 0.5
    loss_eq.backward()
    assert k_eq.grad is not None
    assert float(k_eq.grad[:, :, 8, :8, :].sum().item()) < -1e-4  # pushes ink logits UP
    assert float(k_eq.grad[:, :, 8, 8:, :].sum().item()) > 1e-4  # pushes blank logits DOWN

    # Case 2: well-separated logits (k_ink > k_blank) strictly reduce loss
    k_good = torch.where(ink > 0.5, torch.full(shape, 3.0), torch.full(shape, -3.0))
    loss_good = m3d.compute_matched_brightness_paired_loss(k_good, ink, mask, ct)
    assert float(loss_good.item()) < 0.05 < float(loss_eq.item())

    # Case 3: exact zero-safety on pure-blank and pure-ink cubes
    loss_blank = m3d.compute_matched_brightness_paired_loss(k_eq.detach(), torch.zeros(shape), mask, ct)
    loss_all_ink = m3d.compute_matched_brightness_paired_loss(k_eq.detach(), torch.ones(shape), mask, ct)
    assert float(loss_blank.item()) == 0.0
    assert float(loss_all_ink.item()) == 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_arm_s_4ch_physics_inference_and_locality_parity():
    import torch

    torch.manual_seed(42)
    model_4ch = m3d.build_crop_ink_3d(
        geometry=True,
        lateral_mode="trilinear",
        in_channels=4,
        base_channels=(8, 16, 24),
        use_surface_product=False,
    )
    loc = m3d.verify_crop_locality(model_4ch, crop_size=16, seed=7)
    assert loc["in_channels"] == 4
    assert loc["passed_1e6"] is True
    assert loc["max_abs_diff"] <= 1e-6

    # Sliding-window ROI inference with in_channels=4 must match direct `_sample_to_torch_batch`
    sample = pilot.generate_synthetic_scroll_crop(16, seed=13, has_ink=True)
    batch = pilot._sample_to_torch_batch(sample, device="cpu", use_physics_channels=True)
    assert tuple(batch["ct"].shape) == (1, 4, 16, 16, 16)
    model_4ch.eval()
    with torch.no_grad():
        direct = model_4ch(batch["ct"])["ink"][0, 0].cpu().numpy()
    preds = m3d.predict_volume_roi_3d_multi(
        model_4ch,
        sample["ct"],
        output_keys=("ink", "ink_cond"),
        crop_size=16,
        stride=16,
        device="cpu",
        use_bf16=False,
    )
    assert preds["ink"].shape == (16, 16, 16)
    assert float(np.max(np.abs(preds["ink"] - direct))) <= 1e-5
    assert float(np.max(np.abs(preds["ink"] - preds["ink_cond"]))) <= 1e-6


def test_arm_s_compact_u8_shard_roundtrip_and_lazy_bank(tmp_path: Path):
    s0 = pilot.generate_synthetic_scroll_crop(32, seed=101, has_ink=True)
    s1 = pilot.generate_synthetic_scroll_crop(32, seed=102, has_ink=False)
    s0["ir"] = np.clip(s0["ink"] * 0.8 + 0.1, 0.0, 1.0).astype(np.float32)
    s0["ir_mask"] = (s0["ink_mask"] > 0.5).astype(np.float32)

    p0 = tmp_path / "s0.npz"
    p1 = tmp_path / "s1.npz"
    m0 = arm_s.save_compact_crop_shard(s0, p0)
    m1 = arm_s.save_compact_crop_shard(s1, p1)

    # Disk size should be dramatically smaller than raw float32 arrays (~1.8 MB for 14*32^3 float32)
    raw_f32_bytes = sum(v.nbytes for v in s0.values())
    assert m0["bytes"] * 5 < raw_f32_bytes
    assert m0["shard_format"] == "compact_u8_v1"

    r0 = arm_s.load_compact_crop_shard(p0)
    assert float(np.max(np.abs(np.rint(np.clip(s0["ct"], 0, 255)) - r0["ct"]))) == 0.0
    assert float(np.max(np.abs(s0["ink"] - r0["ink"]))) <= 1.0 / 255.0 + 1e-6
    assert float(np.max(np.abs(s0["ir"] - r0["ir"]))) <= 1.0 / 255.0 + 1e-6
    assert float(np.max(np.abs(s0["normal_xyz"] - r0["normal_xyz"]))) <= 1.0 / 127.0 + 1e-5

    bank = arm_s.LazyShardCropBank([p0, p1], [m0, m1])
    assert len(bank) == 2
    sub = bank.sample_crop(0, crop_size=16, rng=np.random.default_rng(5), prefer_ink=True)
    assert sub["ct"].shape == (16, 16, 16)


def test_arm_s_frag1_mtf_nps_degradation_and_ir_rasterization():
    # Offline synthetic high-res (3.24 um) fragment cube degraded to native 9.362 um survey
    rng = np.random.default_rng(77)
    hi_side = 52
    hi_ct = rng.uniform(5000.0, 12000.0, size=(hi_side, hi_side, hi_side)).astype(np.float32)
    hi_ct[22:30, :, :] = 42000.0  # bright papyrus sheet inside 16-bit CT

    h_tile, w_tile = 40, 40
    yy, xx = np.meshgrid(np.linspace(6, hi_side - 7, h_tile), np.linspace(6, hi_side - 7, w_tile), indexing="ij")
    ppm = np.zeros((h_tile, w_tile, 6), dtype=np.float64)
    ppm[..., 0] = xx + 100.0
    ppm[..., 1] = yy + 200.0
    ppm[..., 2] = 26.0 + 300.0
    ppm[..., 5] = 1.0  # +Z normal

    mask_2d = np.full((h_tile, w_tile), 255, dtype=np.uint8)
    ir_2d = np.linspace(40, 220, h_tile * w_tile, dtype=np.float32).reshape(h_tile, w_tile)
    ink_2d = np.zeros((h_tile, w_tile), dtype=np.uint8)
    ink_2d[10:25, 10:25] = 255

    # Inject a dense 200-pixel fold/crease pileup into a single voxel to verify `ink_mask` never collapses flat regions
    ppm[0:10, 0:20, 0] = 108.0
    ppm[0:10, 0:20, 1] = 208.0
    ppm[0:10, 0:20, 2] = 326.0

    sample = arm_s.build_frag1_degraded_ir_block_from_arrays(
        hi_ct,
        ppm,
        ir_2d,
        ink_2d,
        mask_2d,
        hi_origin_zyx=(300, 200, 100),
        src_pitch_um=3.24,
        dst_pitch_um=9.362,
        block_size=16,
        seed=20261202,
    )
    assert sample["ct"].shape == (16, 16, 16)
    assert 0.0 <= float(sample["ct"].min()) and float(sample["ct"].max()) <= 255.0
    assert float(sample["ir_mask"].sum()) > 10.0
    assert float(sample["ir"][sample["ir_mask"] > 0.5].max()) > 0.5
    assert float(sample["ink"].sum()) > 5.0
    assert float(sample["normal_signed_mask"].sum()) > 10.0
    # Flat surface core=1.0 and ±1 vx halos=0.5 MUST never collapse below 0.05 despite a 200x crease pileup
    core_ink_mask = sample["ink_mask"][sample["ink"] > 0.5]
    assert core_ink_mask.size > 0
    assert float(np.min(core_ink_mask)) >= 0.49
    assert float(np.max(core_ink_mask)) >= 0.99
    assert int((core_ink_mask >= 0.99).sum()) > 5


def test_arm_s_firewall_allow_gp_lower_and_pherc1447_lower_keeps_0841_sealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    firewall = fw.HoldoutFirewall()

    # 1. PHerc1447 stays SEALED by default (even if allow_gp_lower=True)
    with pytest.raises(fw.HoldoutViolationError):
        firewall.assert_training_box_allowed("PHerc1447", 0, 1000, allow_gp_lower=True)

    # 2. PHerc1447 lower 2/3 (<= 16,198 - 32 = 16,166) allowed ONLY with explicit double opt-in
    rec_1447 = firewall.assert_training_box_allowed(
        "PHerc1447",
        1000,
        16166,
        volume_id="20250521151220",
        allow_gp_lower=True,
        allow_pherc1447_lower=True,
    )
    assert rec_1447["allowed"] is True
    assert rec_1447["gp_volume"] is True
    assert rec_1447["moat_margin_slices"] == 0
    assert rec_1447["margin_slices"] == 32

    # 3. PHerc1447 inside 32-vx moat or top third (> 16,166) is ALWAYS blocked!
    with pytest.raises(fw.HoldoutViolationError):
        firewall.assert_training_box_allowed(
            "PHerc1447",
            1000,
            16167,
            volume_id="20250521151220",
            allow_gp_lower=True,
            allow_pherc1447_lower=True,
        )

    # 4. PHerc0257 lower 2/3 (<= 12,581 - 32 = 12,549) allowed under allow_gp_lower=True; moat/top blocked!
    rec_0257 = firewall.assert_training_box_allowed("PHerc0257", 9800, 12549, allow_gp_lower=True)
    assert rec_0257["allowed"] is True
    assert rec_0257["gp_volume"] is True
    with pytest.raises(fw.HoldoutViolationError):
        firewall.assert_training_box_allowed("PHerc0257", 9800, 12550, allow_gp_lower=True)

    # 5. PHerc0841 is UNCONDITIONALLY SEALED under ALL flags!
    for flag_a in (False, True):
        for flag_b in (False, True):
            with pytest.raises(fw.HoldoutViolationError):
                firewall.assert_training_box_allowed(
                    "PHerc0841", 0, 100, allow_gp_lower=flag_a, allow_pherc1447_lower=flag_b
                )

    # 6. Arm T teacher attachment enforces firewall AND persists soft q_teacher
    s = pilot.generate_synthetic_scroll_crop(16, seed=55, has_ink=True)
    sp = tmp_path / "t_shard.npz"
    arm_s.save_compact_crop_shard(s, sp)
    t_prob = np.full((16, 16, 16), 0.72, dtype=np.float32)
    teacher_ckpt = tmp_path / "reader-v3.pth"
    teacher_ckpt.write_bytes(b"synthetic-reader-v3-weights")
    teacher_sha = fw.sha256_file(teacher_ckpt)
    monkeypatch.setitem(fw.ALLOWED_150K_TEACHER_SHAS, "reader-v3", teacher_sha)
    ct_u8 = np.clip(np.rint(s["ct"]), 0, 255).astype(np.uint8)
    receipt = arm_s.compute_arm_t_teacher_receipt(ct_u8, t_prob, teacher_sha)

    with pytest.raises(fw.HoldoutViolationError):
        arm_s.attach_arm_t_teacher_to_shard(
            sp,
            t_prob,
            scroll="PHerc0841",
            volume_id=None,
            z_lo=0,
            z_hi=16,
            firewall=firewall,
            teacher_name_or_path=teacher_ckpt,
            teacher_sha256=teacher_sha,
            teacher_receipt=receipt,
        )

    att = arm_s.attach_arm_t_teacher_to_shard(
        sp,
        t_prob,
        scroll="PHerc1447",
        volume_id="20250521151220",
        z_lo=5000,
        z_hi=5016,
        firewall=firewall,
        teacher_name_or_path=teacher_ckpt,
        teacher_sha256=teacher_sha,
        teacher_receipt=receipt,
        allow_gp_lower=True,
        allow_pherc1447_lower=True,
    )
    assert att["teacher_supervised_vox"] > 0
    reloaded = arm_s.load_compact_crop_shard(sp)
    assert float(reloaded["q_teacher"].mean()) == pytest.approx(0.72, abs=0.01)
    assert float(reloaded["teacher_weight"].max()) == pytest.approx(0.25, abs=0.01)


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_arm_s_prebuilt_bank_end_to_end_and_cli_dry_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    build_mod = _load_script_module("scripts/colab_pipeline/job_ka3d_build_bank.py", "job_ka3d_build_bank")
    pilot_mod = _load_script_module("scripts/colab_pipeline/job_ink3d_pilot.py", "job_ink3d_pilot")

    # 1. Build a synthetic compact shard bank (mirrors CPU-hm VM output)
    bank_dir = tmp_path / "arm_s_bank"
    res_bank = build_mod.build_arm_s_compact_bank(
        out_dir=bank_dir,
        cache_dir=tmp_path / "cache",
        out_tar=tmp_path / "bank.tar.gz",
        done_sentinel=tmp_path / "DONE_BANK",
        synthetic_dry_test=True,
        seed=20261202,
    )
    assert res_bank["status"] == "ALL_ARM_S_BANK_DONE"
    assert (bank_dir / "arm_s_bank_manifest.json").is_file()
    assert (tmp_path / "bank.tar.gz").is_file()

    # Attach synthetic Arm T soft teacher onto the first train shard to exercise `--use-teacher`
    firewall = fw.HoldoutFirewall()
    first_shard = bank_dir / "shards" / "syn_train_000.npz"
    teacher_ckpt = tmp_path / "reader-v3-dry.pth"
    teacher_ckpt.write_bytes(b"synthetic-reader-v3-dry-weights")
    teacher_sha = fw.sha256_file(teacher_ckpt)
    monkeypatch.setitem(fw.ALLOWED_150K_TEACHER_SHAS, "reader-v3", teacher_sha)
    t_prob_32 = np.full((32, 32, 32), 0.65, dtype=np.float32)
    with np.load(first_shard, allow_pickle=False) as z_sh:
        ct_u8_32 = np.asarray(z_sh["ct_u8"], dtype=np.uint8)
    receipt_32 = arm_s.compute_arm_t_teacher_receipt(ct_u8_32, t_prob_32, teacher_sha)
    arm_s.attach_arm_t_teacher_to_shard(
        first_shard,
        t_prob_32,
        scroll="PHerc0139",
        volume_id="20250728140407",
        z_lo=100,
        z_hi=132,
        firewall=firewall,
        teacher_name_or_path=teacher_ckpt,
        teacher_sha256=teacher_sha,
        teacher_receipt=receipt_32,
    )

    # 2. Run Arm S training directly from `--prebuilt-bank-dir` with 4ch physics + Arm T teacher
    summary = pilot_mod.run_pilot_pipeline(
        work_dir=tmp_path / "work_arm_s",
        out_tar=tmp_path / "work_arm_s.tar.gz",
        done_sentinel=tmp_path / "DONE_PILOT",
        pilot_version="arm_s",
        crop_size_train=16,
        crop_size_eval=16,
        base_channels=(8, 16, 24),
        use_grad_checkpoint=False,
        use_physics_channels=True,
        prebuilt_bank_dir=bank_dir,
        use_teacher=True,
        force_updates=2,
        synthetic_dry_test=False,
    )
    assert summary["status"] == "ALL_INK3D_PILOT_DONE"
    assert summary["locality_passed"] is True
    full_res = json.loads(Path(summary["summary_path"]).read_text(encoding="utf-8"))
    assert full_res["crop_bank"]["mode"] == "prebuilt_compact_shard_bank"
    assert full_res["locality_arm_a"]["in_channels"] == 4
    assert full_res["locality_arm_a"]["passed_1e6"] is True
    assert full_res["locality_arm_b"]["in_channels"] == 4
    assert full_res["locality_arm_b"]["passed_1e6"] is True
    assert full_res["arm_b_receipt"]["hyperparams"]["use_surface_product"] is False
    assert full_res["arm_b_receipt"]["hyperparams"]["use_paired_brightness_loss"] is True
    assert "l_pair" in full_res["arm_b_receipt"]["loss_last_update"]
    assert "l_teacher" in full_res["arm_b_receipt"]["loss_last_update"]


def test_arm_s_build_blank_scroll_blocks_live_codepath_and_firewall(tmp_path: Path):
    """Regression test for #163 blocker #2: real `tifxyz` + `ds.rasterize_mesh_crop_targets` + preserved `ct`."""
    import tifffile

    # Write a real synthetic tifxyz mesh straddling PHerc0257 z_holdout_min=12,581 (z in [12000..12800])
    mesh_dir = tmp_path / "ca03_syn"
    mesh_dir.mkdir()
    gh, gw = 16, 16
    rr, cc = np.indices((gh, gw), dtype=np.float32)
    x_grid = 200.0 + cc * 4.0
    y_grid = np.full((gh, gw), 300.0, dtype=np.float32)
    z_grid = 12000.0 + rr * 50.0  # spans 12000..12750 (crosses z_holdout_min=12581!)
    tifffile.imwrite(mesh_dir / "x.tif", x_grid)
    tifffile.imwrite(mesh_dir / "y.tif", y_grid)
    tifffile.imwrite(mesh_dir / "z.tif", z_grid)
    (mesh_dir / "meta.json").write_text(
        json.dumps({"format": "tifxyz", "scale": [0.25, 0.25]}),
        encoding="utf-8",
    )

    class _FakeZarrReader:
        def read(self, start, stop):
            shape = tuple(int(b - a) for a, b in zip(start, stop, strict=True))
            arr = np.full(shape, 25.0, dtype=np.uint8)
            # Place bright papyrus sheet around y=300 in world coordinates
            y_local = 300 - int(start[1])
            if 0 <= y_local < shape[1]:
                lo = max(0, y_local - 2)
                hi = min(shape[1], y_local + 3)
                arr[:, lo:hi, :] = 155
            return arr

    firewall = fw.HoldoutFirewall()
    recs = arm_s.build_blank_scroll_blocks(
        [mesh_dir],
        tmp_path / "blank_shards",
        tmp_path / "cache",
        firewall,
        scroll="PHerc0257",
        volume_id="20250821151750",
        n_blocks=2,
        block_size=32,
        seed=20261202,
        allow_gp_lower=True,
        ct_reader=_FakeZarrReader(),
    )
    assert len(recs) == 2
    for rec in recs:
        assert rec["z_interval"][1] <= 12581
        assert rec["kind"] == "window_scale_blank"
        reloaded = arm_s.load_compact_crop_shard(Path(rec["path"]))
        assert reloaded["ct"].shape == (32, 32, 32)
        assert float(reloaded["ct"].max()) >= 150.0
        assert float(reloaded["ink"].max()) == 0.0
        assert float((reloaded["ink_mask"] > 0.05).sum()) > 10.0
        assert float((reloaded["recto_mask"] > 0.5).sum()) > 10.0


def test_arm_s_build_bank_live_donor_record_schema_and_eval_bundling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Regression test for #163 blocker #1 & #4: `ds.build_s3_crop_bank` uses key `'path'` + bundles eval 2D assets."""
    import tarfile

    build_mod = _load_script_module("scripts/colab_pipeline/job_ka3d_build_bank.py", "job_ka3d_build_bank")
    cache_dir = tmp_path / "cache"
    tr_rel = "train/segA/crop_000.npz"
    ev_rel = "eval/segE/crop_000.npz"
    (cache_dir / tr_rel).parent.mkdir(parents=True, exist_ok=True)
    (cache_dir / ev_rel).parent.mkdir(parents=True, exist_ok=True)

    s_tr = pilot.generate_synthetic_scroll_crop(24, seed=11, has_ink=True)
    s_ev = pilot.generate_synthetic_scroll_crop(24, seed=12, has_ink=True)
    np.savez_compressed(cache_dir / tr_rel, **s_tr)
    np.savez_compressed(cache_dir / ev_rel, **s_ev)

    # Create mock eval 2D mesh & label assets referenced by eval record
    mesh_rel = "eval/segE/mesh"
    ink2d_rel = "eval/segE/ink_2d.npy"
    sup2d_rel = "eval/segE/sup_2d.npy"
    (cache_dir / mesh_rel).mkdir(parents=True, exist_ok=True)
    (cache_dir / mesh_rel / "meta.json").write_text('{"format":"tifxyz"}', encoding="utf-8")
    np.save(cache_dir / ink2d_rel, np.zeros((4, 4), dtype=np.uint8))
    np.save(cache_dir / sup2d_rel, np.ones((4, 4), dtype=np.uint8))

    captured_kwargs: dict[str, object] = {}

    def _fake_build_s3_crop_bank(croot: Path, **kwargs):
        captured_kwargs.update(kwargs)
        return {
            "records": [
                {
                    "split": "train",
                    "scroll": "PHerc0846B",
                    "segment_id": "segA",
                    "kind": "ink",
                    "path": tr_rel,  # Exact key written by ink3d_dataset.py:1211 (NOT 'npz_path'!)
                },
                {
                    "split": "eval",
                    "scroll": "PHerc0139",
                    "segment_id": "segE",
                    "kind": "eval",
                    "path": ev_rel,
                    "mesh_dir": mesh_rel,
                    "ink_2d_path": ink2d_rel,
                    "sup_2d_path": sup2d_rel,
                },
            ]
        }

    monkeypatch.setattr(build_mod.ds, "build_s3_crop_bank", _fake_build_s3_crop_bank)

    out_dir = tmp_path / "out_bank"
    out_tar = tmp_path / "out_bank.tar.gz"
    res = build_mod.build_arm_s_compact_bank(
        out_dir=out_dir,
        cache_dir=cache_dir,
        out_tar=out_tar,
        done_sentinel=tmp_path / "DONE",
        crops_per_train_seg=8,
        crops_per_eval_seg=6,
        frag1_blocks=0,
        blank_0257_blocks=0,
        synthetic_dry_test=False,
    )
    assert res["n_shards"] == 2
    assert captured_kwargs["crops_per_train_segment"] == 8
    assert captured_kwargs["crops_per_eval_segment"] == 6
    assert (out_dir / mesh_rel / "meta.json").is_file()
    assert (out_dir / ink2d_rel).is_file()
    assert (out_dir / sup2d_rel).is_file()
    with tarfile.open(out_tar, "r:gz") as tf:
        names = set(tf.getnames())
    assert "arm_s_bank_manifest.json" in names
    assert f"{mesh_rel}/meta.json" in names
    assert ink2d_rel in names
    assert sup2d_rel in names

