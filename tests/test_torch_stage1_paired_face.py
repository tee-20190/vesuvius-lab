"""PyTorch verification suite for Stage-1 PairedFaceStudent3D training bridge, loss, EMA/soup & runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_paired_face as pf
from vesuvius_lab import ink3d_pilot as pilot
from vesuvius_lab import ink3d_stage1_trainer as st1

HAS_TORCH = importlib.util.find_spec("torch") is not None


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_otsu_255_saturation_exclusion_and_initial_face_offsets_and_separate_decoder() -> None:
    import torch

    # Saturated 255 bright inclusions MUST NOT crush non-saturated papyrus contrast in [p1, p99]
    # Including the exact adversarial 50% saturated-255 counterexample {20:1000, 90..150:50 each, 255:1000}!
    vol = torch.full((1, 1, 32, 32, 32), 20.0)
    vol[:, :, :, :, 8:24] = torch.linspace(90.0, 150.0, steps=16).reshape(1, 1, 1, 1, 16)
    vol[:, :, :8, :8, 12:16] = 255.0  # saturated metal/mineral inclusion
    norm = pf.normalize_crop_otsu_p1_p99(vol)
    assert float(norm[0, 0, 16, 16, 23].item()) > 0.85

    adv = torch.full((1, 1, 1, 22, 100), 20.0)
    adv[0, 0, 0, 0, :50] = 90.0
    adv[0, 0, 0, 0, 50:100] = 110.0
    adv[0, 0, 0, 1, :50] = 130.0
    adv[0, 0, 0, 1, 50:100] = 150.0
    adv[0, 0, 0, 12:22, :] = 255.0  # 1000 saturated voxels equal to air count
    norm_adv = pf.normalize_crop_otsu_p1_p99(adv)
    assert float(norm_adv[0, 0, 0, 1, 75].item()) > 0.90  # papyrus 150 maps to ~+1.0, NOT ~0.10!

    # Initial face_offsets should start near 1.50 vx (~14 um physical sheet half-thickness)
    torch.manual_seed(11)
    m_shared = pf.build_paired_face_student_3d(widths=(16, 24, 32, 48, 64), separate_ink_decoder=False)
    m_split = pf.build_paired_face_student_3d(widths=(16, 24, 32, 48, 64), separate_ink_decoder=True)
    assert m_shared.dec_ink is None
    assert m_split.dec_ink is not None

    x = torch.rand(1, 1, 32, 32, 32) * 160.0 + 30.0
    with torch.no_grad():
        o1 = m_shared(x)
        o2 = m_split(x)
    assert 1.1 <= float(o1["face_offsets"].mean().item()) <= 1.9
    assert tuple(o2["ink"].shape) == (1, 1, 32, 32, 32)

    loc = pf.assert_single_crop_locality_invariance(m_split, crop_size=32, pitch_um=9.362, soft_gate=True)
    assert loc["passed"] is True and loc["max_abs_diff"] <= 1e-6


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_soft_gate_honors_caller_abstention_thresholds_and_scales_active_anchors() -> None:
    import torch

    d = h = w = 32
    mid_logit = torch.full((1, 1, d, h, w), -10.0)
    mid_logit[:, :, 8:24, 8:24, 10] = 1.0  # p_mid ~ 0.731
    n_x = torch.zeros((1, 3, d, h, w))
    n_x[:, 0] = 1.0
    off = torch.full((1, 2, d, h, w), 1.5)
    side_pos = torch.full((1, 1, d, h, w), 5.0)
    res_sub = torch.full((1, 1, d, h, w), -0.847)  # p_res ~ 0.30 < default 0.50!
    lp = torch.full((1, 1, d, h, w), 4.0)
    lm = torch.full((1, 1, d, h, w), -6.0)

    # With default resolvability_thresh=0.50, p_res=0.30 MUST abstain to exact 0.0 in BOTH hard and soft mode!
    hard_sub, _ = pf.writeout_narrow_recto_band(mid_logit, n_x, off, side_pos, res_sub, lp, lm, soft_gate=False)
    soft_sub, st_sub = pf.writeout_narrow_recto_band(mid_logit, n_x, off, side_pos, res_sub, lp, lm, soft_gate=True)
    assert float(hard_sub.max().item()) == 0.0
    assert float(soft_sub.max().item()) == 0.0
    assert st_sub["abstention_rate"] == pytest.approx(1.0)

    # Higher caller threshold (0.80) MUST NOT be silently capped; res_hi (0.731 < 0.80) abstains!
    res_hi = torch.full((1, 1, d, h, w), 1.0)  # p_res ~ 0.731
    soft_hi_cap, _ = pf.writeout_narrow_recto_band(
        mid_logit, n_x, off, side_pos, res_hi, lp, lm, resolvability_thresh=0.80, soft_gate=True
    )
    assert float(soft_hi_cap.max().item()) == 0.0

    # Active anchor passing thresholds is smoothly modulated by p_res * p_mid (strictly < hard output) with zero verso bleed
    hard_ok, _ = pf.writeout_narrow_recto_band(mid_logit, n_x, off, side_pos, res_hi, lp, lm, soft_gate=False)
    soft_ok, _ = pf.writeout_narrow_recto_band(mid_logit, n_x, off, side_pos, res_hi, lp, lm, soft_gate=True)
    assert 0.35 < float(soft_ok[0, 0, 16, 16, 12].item()) < float(hard_ok[0, 0, 16, 16, 12].item())
    assert float(soft_ok[0, 0, :, :, 8].max().item()) == 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="torch required")
def test_gauge_equivariant_loss_parent_balance_ema_soup_and_dry_runner() -> None:
    import torch

    # 1. Parent-balanced pools: exclude Frag1, enforce det=+1, balance Paris4 vs 0814 equally
    recs = (
        [{"split": "train", "scroll": "PHercParis4", "physical_parent": "PHercParis4", "kind": "ink", "ink_positive_vox": 500, "canonicalized_det1": True, "recto_normal_sign_applied": 1}] * 60
        + [{"split": "train", "scroll": "PHerc0814", "physical_parent": "PHerc0814", "kind": "ink", "ink_positive_vox": 500, "canonicalized_det1": True, "recto_normal_sign_applied": 1}] * 10
        + [{"split": "train", "scroll": "PHercParis2Fr47", "physical_parent": "PHercParis2Fr47", "kind": "frag1_degraded_ir", "ink_positive_vox": 500, "canonicalized_det1": True, "recto_normal_sign_applied": 1}] * 16
        + [{"split": "train", "scroll": "PHerc0257", "physical_parent": "PHerc0257", "volume_id": "20250821151750", "crop_origin_zyx": [1000, 1000, 1000], "z_interval": [1000, 1256], "kind": "window_scale_blank", "ink_positive_vox": 0, "canonicalized_det1": True, "recto_normal_sign_applied": 1}] * 10
    )
    pools = st1.build_parent_balanced_pools(recs, include_frag1=False)
    assert pools["skipped_frag1"] == 16
    assert pools["pos_parents"] == ["PHerc0814", "PHercParis4"]
    rng = np.random.default_rng(7)
    draws = [st1.sample_parent_balanced_index(pools, prefer_ink=True, rng=rng)[1] for _ in range(400)]
    frac_0814 = draws.count("PHerc0814") / len(draws)
    assert 0.40 <= frac_0814 <= 0.60  # balanced ~50/50 instead of 10/70 = 14%!

    # Unsigned shard MUST raise unless allow_unsigned_legacy=True
    bad_recs = [{**recs[0], "canonicalized_det1": False}]
    with pytest.raises(ValueError, match="canonicalized_det1"):
        st1.build_parent_balanced_pools(bad_recs)

    # Split-leak alias PHerc0343P vs PHerc0343 & GP top-third moat violation MUST raise in build_parent_balanced_pools
    from vesuvius_lab import ink3d_firewall as fw

    with pytest.raises(fw.HoldoutViolationError, match="SPLIT LEAK"):
        st1.build_parent_balanced_pools(
            [{"split": "train", "scroll": "PHerc0343P", "kind": "ink", "ink_positive_vox": 100, "canonicalized_det1": True, "recto_normal_sign_applied": 1}],
            eval_parents=frozenset({"PHerc0343"}),
        )
    with pytest.raises(fw.HoldoutViolationError, match="TOP-THIRD RESERVE"):
        st1.build_parent_balanced_pools(
            [{
                "split": "train",
                "scroll": "PHerc0257",
                "volume_id": "20250821151750",
                "z_interval": [12400, 12656],  # crosses PHerc0257 moat (12581 - 32 = 12549)!
                "kind": "window_scale_blank",
                "canonicalized_det1": True,
                "recto_normal_sign_applied": 1,
            }]
        )

    # 2. Loss gauge invariance under (axis -> -axis, offsets swap, side -> -side, logit_plus <-> logit_minus)
    #    INCLUDING exact perpendicular tie axis . n_recto == 0.0!
    s = pilot.generate_synthetic_scroll_crop(32, seed=42, has_ink=True)
    batch = pilot._sample_to_torch_batch(s, use_physics_channels=False, device="cpu")
    torch.manual_seed(3)
    model = pf.build_paired_face_student_3d(widths=(16, 24, 32, 48, 64))
    out1 = model(batch["ct"], apply_narrow_writeout=False)
    out2 = dict(out1)
    out2["axis_xyz"] = -out1["axis_xyz"]
    out2["face_offsets"] = torch.flip(out1["face_offsets"], dims=(1,))
    out2["recto_side_logit"] = -out1["recto_side_logit"]
    out2["logit_plus"] = out1["logit_minus"]
    out2["logit_minus"] = out1["logit_plus"]
    l1, _ = st1.compute_paired_face_loss(out1, batch)
    l2, _ = st1.compute_paired_face_loss(out2, batch)
    assert abs(float(l1.item()) - float(l2.item())) <= 1e-5

    # Exact tie dot(axis, n_recto) == 0.0 MUST remain gauge invariant when logit_plus != logit_minus!
    out_tie1 = dict(out1)
    n_b = batch["normal_xyz"].float()
    # Construct vector strictly orthogonal to n_b everywhere: (-ny, nx, 0)
    orth = torch.stack([-n_b[:, 1], n_b[:, 0], torch.zeros_like(n_b[:, 2])], dim=1)
    orth = orth / torch.linalg.norm(orth, dim=1, keepdim=True).clamp_min(1e-6)
    out_tie1["axis_xyz"] = orth
    out_tie1["logit_plus"] = torch.full_like(out1["logit_plus"], 3.0)
    out_tie1["logit_minus"] = torch.full_like(out1["logit_minus"], -3.0)
    out_tie2 = dict(out_tie1)
    out_tie2["axis_xyz"] = -orth
    out_tie2["face_offsets"] = torch.flip(out_tie1["face_offsets"], dims=(1,))
    out_tie2["recto_side_logit"] = -out_tie1["recto_side_logit"]
    out_tie2["logit_plus"] = out_tie1["logit_minus"]
    out_tie2["logit_minus"] = out_tie1["logit_plus"]
    lt1, _ = st1.compute_paired_face_loss(out_tie1, batch)
    lt2, _ = st1.compute_paired_face_loss(out_tie2, batch)
    assert abs(float(lt1.item()) - float(lt2.item())) <= 1e-5

    # Centerline BrierNNPU + 90-deg rotated verso negative modes: finite loss AND l_soft respects PU floor (no zero push!)
    l_pu, m_pu = st1.compute_paired_face_loss(
        out1, batch, centerline_brier_nnpu=True, use_verso_90_negatives=True, ink_mlp=model.ink_mlp
    )
    assert bool(torch.isfinite(l_pu))
    assert "l_verso_rot90" in m_pu
    # Pure unlabeled tensor at p=0.25 (y_lo floor) MUST have exact 0.0 BrierNNPU loss (not BCE push to 0!)
    p_floor = torch.full((1, 1, 8, 8, 8), 0.25)
    y_zero = torch.zeros_like(p_floor)
    m_all = torch.ones_like(p_floor)
    assert float(st1._compute_brier_nnpu_loss(p_floor, y_zero, m_all, from_probs=True).item()) <= 1e-7

    # 3. EMA & checkpoint soup averaging exactness
    sd_a = {"w": torch.tensor([1.0, 3.0]), "n": torch.tensor(5)}
    sd_b = {"w": torch.tensor([3.0, 5.0]), "n": torch.tensor(5)}
    soup = st1.average_state_dicts([sd_a, sd_b])
    assert torch.allclose(soup["w"], torch.tensor([2.0, 4.0]))

    # 4. End-to-end job_stage1_paired_face.py --dry-test (verifies 100% tensor updates, w045 separation & locality)
    job_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "job_stage1_paired_face.py"
    spec = importlib.util.spec_from_file_location("job_stage1_paired_face", job_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--dry-test"]) == 0


def test_audit_regressions_w045_antibleed_isolation_cache_invalidation_and_double_sign_guard(tmp_path: Path) -> None:
    import json
    import tarfile

    from vesuvius_lab import ink3d_firewall as fw
    from vesuvius_lab import ink3d_orientation_audit as oa

    # 1. _extract_bank_tar_if_needed invalidates cache when tar SHA changes
    job_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "job_stage1_paired_face.py"
    spec = importlib.util.spec_from_file_location("job_stage1_paired_face_reg", job_path)
    assert spec is not None and spec.loader is not None
    jmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jmod)

    def _make_mini_tar(tar_path: Path, tag: str) -> None:
        mpath = tmp_path / f"man_{tag}.json"
        mpath.write_text(json.dumps({"tag": tag, "records": []}), encoding="utf-8")
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(mpath, arcname="arm_s_bank_manifest.json")

    t1 = tmp_path / "bank_v1.tar.gz"
    t2 = tmp_path / "bank_v2.tar.gz"
    _make_mini_tar(t1, "v1")
    _make_mini_tar(t2, "v2")
    work = tmp_path / "work"
    d1, sha1 = jmod._extract_bank_tar_if_needed(t1, work)
    assert json.loads((d1 / "arm_s_bank_manifest.json").read_text(encoding="utf-8"))["tag"] == "v1"
    d2, sha2 = jmod._extract_bank_tar_if_needed(t2, work)
    assert sha1 != sha2
    assert json.loads((d2 / "arm_s_bank_manifest.json").read_text(encoding="utf-8"))["tag"] == "v2"

    # 2. canonicalize_stage1_bank_tarball refuses already-signed bank (prevents double normal flip!)
    signed_tar = tmp_path / "already_signed.tar.gz"
    sm = tmp_path / "signed_man.json"
    sm.write_text(
        json.dumps({
            "holdout_manifest_sha256": fw.EXPECTED_HOLDOUT_MANIFEST_SHA256,
            "all_shards_det1_signed": True,
            "records": [],
        }),
        encoding="utf-8",
    )
    with tarfile.open(signed_tar, "w:gz") as tf:
        tf.add(sm, arcname="arm_s_bank_manifest.json")
    with pytest.raises(ValueError, match="already det=\\+1 signed"):
        oa.canonicalize_stage1_bank_tarball(
            signed_tar, tmp_path / "out_signed", segment_recto_signs={"PHercParis4": -1}, scroll_volume_det3d={"PHercParis4": 1}
        )

    # 3. Sealed PHerc0841 in eval split MUST be rejected by run_stage1_job BEFORE touching shards
    bad_eval_dir = tmp_path / "bad_eval_bank"
    bad_eval_dir.mkdir()
    (bad_eval_dir / "arm_s_bank_manifest.json").write_text(
        json.dumps({
            "holdout_manifest_sha256": fw.EXPECTED_HOLDOUT_MANIFEST_SHA256,
            "records": [{"split": "eval", "scroll": "PHerc0841", "rel_shard": "shards/missing.npz"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        jmod.run_stage1_job(bank_dir=bad_eval_dir, out_dir=tmp_path / "bad_out", cfg=st1.Stage1PairedFaceConfig())
