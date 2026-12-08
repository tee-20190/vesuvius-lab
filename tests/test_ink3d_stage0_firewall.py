"""Torch-free Stage-0 S0-FIREWALL, det=+1 canonicalization, and sub-ROI selector tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ink3d_arm_s_data as arm_s
from vesuvius_lab import ink3d_arm_t as arm_t
from vesuvius_lab import ink3d_dataset as ds
from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_stage0_modules_remain_torch_free() -> None:
    if not HAS_TORCH:
        assert "torch" not in sys.modules


def test_s0_firewall_32vx_moat_all_13_gp_scrolls_and_whole_scroll_exclusions() -> None:
    firewall = fw.HoldoutFirewall()
    assert firewall.manifest_sha256 == fw.EXPECTED_HOLDOUT_MANIFEST_SHA256
    assert fw.SAFETY_MOAT_VOXELS == 32

    # Whole-scroll blind control exclusions MUST be rejected unconditionally (even with allow_gp_lower=True)
    for scroll in ("PHerc0846B", "PHerc0211", "PHerc0841", "PHerc0306B"):
        for allow_gp in (False, True):
            with pytest.raises(fw.HoldoutViolationError):
                firewall.assert_training_box_allowed(scroll, 0, 128, allow_gp_lower=allow_gp)

    # PHerc0846A is blocked by default until physical disjointness from PHerc0846B is certified
    with pytest.raises(fw.HoldoutViolationError, match="CONDITIONAL EXCLUSION"):
        firewall.assert_training_box_allowed("PHerc0846A", 0, 128, allow_gp_lower=True)
    ok_0846a = firewall.assert_training_box_allowed(
        "PHerc0846A", 0, 128, allow_gp_lower=True, allow_verified_pherc0846a=True
    )
    assert ok_0846a["allowed"] is True

    # Every non-excluded GP scroll enforces default 32-vx safety moat below z_holdout_min = floor(2*Z/3)
    for scroll, spec in firewall.gp_volumes.items():
        if scroll in fw.WHOLE_SCROLL_CONTROL_EXCLUSIONS:
            continue
        allow_1447 = scroll == "PHerc1447"
        safe_max = spec.z_holdout_min - 32
        ok = firewall.assert_training_box_allowed(
            scroll,
            safe_max - 64,
            safe_max,
            volume_id=spec.listed_volume_id,
            allow_gp_lower=True,
            allow_pherc1447_lower=allow_1447,
        )
        assert ok["allowed"] is True
        assert ok["safety_moat_voxels"] == 32
        assert ok["moat_margin_slices"] == 0
        assert ok["margin_slices"] == 32

        # Crossing 1 slice into the 32-vx moat MUST raise
        with pytest.raises(fw.HoldoutViolationError, match="TOP-THIRD RESERVE"):
            firewall.assert_training_box_allowed(
                scroll,
                safe_max - 64,
                safe_max + 1,
                volume_id=spec.listed_volume_id,
                allow_gp_lower=True,
                allow_pherc1447_lower=allow_1447,
            )


def test_s0_firewall_74_vincentl065_parent_crosswalk_and_aliases() -> None:
    firewall = fw.HoldoutFirewall()
    assert len(firewall.hf_misfiled_parent_overrides) == 74
    assert firewall.resolve_physical_parent("PHercParis4_Scroll1") == "PHercParis4"
    for row_key, true_parent in firewall.hf_misfiled_parent_overrides.items():
        assert true_parent == "PHercParis4"
        assert firewall.resolve_physical_parent("PHerc1667", row_key) == "PHercParis4"
        assert firewall.resolve_physical_parent("PHerc1667_retraced", row_key) == "PHercParis4"
        # Segment-only fallback also resolves to PHercParis4 (both canonical and retraced alias!)
        seg = row_key.split("/")[1]
        assert firewall.resolve_physical_parent("PHerc1667", f"PHerc1667/{seg}") == "PHercParis4"
        assert firewall.resolve_physical_parent("PHerc1667_retraced", f"PHerc1667_retraced/{seg}") == "PHercParis4"


def test_s0_firewall_strict_256_and_2500um_crop_guard() -> None:
    firewall = fw.HoldoutFirewall()
    firewall.assert_inference_crop_legal((256, 256, 256), 9.362)
    firewall.assert_inference_crop_legal((256, 256, 256), 8.640)
    # 384 raw-CT pad at 9.362 um MUST fail
    with pytest.raises(fw.HoldoutViolationError, match="CROP LIMIT"):
        firewall.assert_inference_crop_legal((384, 384, 384), 9.362)
    # 288 vx at 8.640 um is < 2500 um (2488.3 um) yet > 256 vx -> MUST fail Stage-0 <=256^3 cap!
    with pytest.raises(fw.HoldoutViolationError, match="max_voxels=256"):
        firewall.assert_inference_crop_legal((288, 256, 256), 8.640)


def test_s0_firewall_checkpoint_banlist_and_allowlist() -> None:
    firewall = fw.HoldoutFirewall()
    # Permitted $150K teachers
    r3 = firewall.assert_checkpoint_allowed_150k("reader-v3", sha256=vr.READER_V3_SHA256)
    r4 = firewall.assert_checkpoint_allowed_150k("reader-v4", sha256=vr.READER_V4_SHA256)
    dv = firewall.assert_checkpoint_allowed_150k(
        "dinovol_v2_ps8_with_paris4_352500",
        sha256="e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59",
    )
    assert r3["name"] == "reader-v3"
    assert r4["name"] == "reader-v4"
    assert dv["name"] == "dinovol_v2_ps8_with_paris4_352500"

    # Banned assets by name or SHA
    for bad in (
        "atlas-mini-h",
        "argus-v3-ik-clean",
        "scrollprize/ink_3d_dino_guided",
        "argus_v2_step800.pth",
        "r3_v2_step600.pth",
        "argus_q4_v2_s500.pth",
        "r3_q4_v1_s500.pth",
        "v8in_q4_s500.pth",
        "scrollprize/dinovol_8um_ps192_102126",
    ):
        with pytest.raises(fw.HoldoutViolationError):
            firewall.assert_checkpoint_allowed_150k(bad)

    for bad_sha in fw.BANNED_150K_CHECKPOINT_SHAS:
        with pytest.raises(fw.HoldoutViolationError, match="BANNED"):
            firewall.assert_checkpoint_allowed_150k("opaque_model.pth", sha256=bad_sha)


def test_det1_canonicalization_preserves_3d_ink_and_flips_normal_sign(tmp_path: Path) -> None:
    gh, gw = 12, 12
    stride = 4.0
    rr, cc = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    # Curved sheet in (x, y, z) with x ~ 16 + slight bend
    x_g = 16.0 + 0.05 * (rr - 6.0) ** 2
    y_g = 4.0 + cc * stride
    z_g = 4.0 + rr * stride
    mesh = tifxyz.Tifxyz(
        xyz=np.stack([x_g, y_g, z_g], axis=0),
        valid=np.ones((gh, gw), dtype=bool),
        stride=stride,
        meta={},
    )
    pix_h, pix_w = mesh.pixel_shape
    ink_2d = np.zeros((pix_h, pix_w), dtype=np.uint8)
    ink_2d[12:28, 8:20] = 255
    sup_2d = np.ones((pix_h, pix_w), dtype=np.uint8)

    m_pos, ink_pos, sup_pos, meta_pos = arm_s.canonicalize_mesh_labels_det1(
        mesh, ink_2d, sup_2d, recto_normal_sign=1
    )
    m_neg, ink_neg, sup_neg, meta_neg = arm_s.canonicalize_mesh_labels_det1(
        mesh, ink_2d, sup_2d, recto_normal_sign=-1
    )
    assert meta_pos["handedness_det"] == 1.0 and meta_pos["flipped_cols"] is False
    assert meta_neg["handedness_det"] == 1.0 and meta_neg["flipped_cols"] is True

    # Rasterizing into 3D MUST keep identical 3D ink coordinates while flipping normal_xyz by exactly -1!
    t_pos = ds.rasterize_mesh_crop_targets(m_pos, ink_pos, sup_pos, (0, 0, 0), crop_size=48, normal_oriented=True)
    t_neg = ds.rasterize_mesh_crop_targets(m_neg, ink_neg, sup_neg, (0, 0, 0), crop_size=48, normal_oriented=True)
    assert np.allclose(t_pos["ink"], t_neg["ink"], atol=1e-5)
    assert float(t_pos["ink"].sum()) > 50.0
    band = t_pos["normal_signed_mask"] > 0.5
    dots = np.sum(t_pos["normal_xyz"][:, band] * t_neg["normal_xyz"][:, band], axis=0)
    assert float(np.median(dots)) < -0.999

    # Proper det=+1 Z-rotation augmentation must preserve Z order & rotate normals cleanly
    t_pos["ct"] = np.full((48, 48, 48), 120.0, dtype=np.float32)
    aug = arm_s.augment_crop_det1(t_pos, np.random.default_rng(7), k90_z=1, blank_surround_core=24)
    assert aug["ct"].shape == (48, 48, 48)
    assert np.allclose(np.linalg.norm(aug["normal_xyz"][:, aug["normal_signed_mask"] > 0.5], axis=0), 1.0, atol=1e-4)

    # Shard roundtrip persists handedness_det=+1 and manifest tracks physical_parent
    sp = tmp_path / "det1_shard.npz"
    meta = arm_s.save_compact_crop_shard(t_pos, sp)
    assert meta["handedness_det"] == 1.0 and meta["canonicalized_det1"] is True
    mpath = arm_s.write_shard_bank_manifest(
        tmp_path,
        [
            {
                **meta,
                "scroll": "PHerc1667",
                "hf_row_path": "PHerc1667/20230702185753/ec_4_1007511373_5_4",
            }
        ],
        firewall_sha256=fw.EXPECTED_HOLDOUT_MANIFEST_SHA256,
        allow_gp_lower=True,
        allow_pherc1447_lower=False,
        firewall=fw.HoldoutFirewall(),
    )
    import json

    man = json.loads(mpath.read_text(encoding="utf-8"))
    assert man["parent_counts"] == {"PHercParis4": 1}


def test_select_mesh_covered_subroi_origin_fixes_empty_center_gap() -> None:
    # Construct ROI [0..640, 0..512, 0..1024] where mesh sits strictly near one corner (like PHerc0211_crop1711!)
    gh, gw = 20, 20
    stride = 8.0
    rr, cc = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    # Center 256^3 of [0..640, 0..512, 0..1024] is Z[192..448], Y[128..384], X[384..640] -> put mesh at X[50..180]!
    x_g = 60.0 + cc * 5.0
    y_g = 60.0 + rr * 4.0
    z_g = 50.0 + rr * 6.0
    mesh = tifxyz.Tifxyz(
        xyz=np.stack([x_g, y_g, z_g], axis=0),
        valid=np.ones((gh, gw), dtype=bool),
        stride=stride,
        meta={},
    )
    cz0, cy0, cx0 = arm_t.select_mesh_covered_subroi_origin(
        (0, 0, 0), (640, 512, 1024), (256, 256, 256), mesh
    )
    # Selected 256^3 sub-ROI MUST cover the mesh nodes (not empty center X[384..640])
    inside = (
        mesh.valid
        & (mesh.xyz[2] >= cz0)
        & (mesh.xyz[2] < cz0 + 256)
        & (mesh.xyz[1] >= cy0)
        & (mesh.xyz[1] < cy0 + 256)
        & (mesh.xyz[0] >= cx0)
        & (mesh.xyz[0] < cx0 + 256)
    )
    assert int(inside.sum()) == gh * gw


def test_audit_regressions_firewall_preflight_checkpoint_sha_bimodal_and_polarity_ties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    firewall = fw.HoldoutFirewall()

    # 1. Conflicting scroll_id vs volume_id MUST raise instead of silently overriding parent
    with pytest.raises(fw.HoldoutViolationError, match="CONFLICTING SOURCE IDENTITY"):
        firewall.assert_training_box_allowed(
            "PHerc0257", 0, 128, volume_id="20250821151803", allow_gp_lower=True  # PHerc0211 volume_id!
        )

    # 2. build_blank_scroll_blocks MUST reject excluded/sealed scrolls BEFORE opening ct_reader or mesh_dirs!
    class _PoisonReader:
        def read(self, *_args, **_kwargs):
            raise AssertionError("PoisonReader should never be called on excluded scroll!")

    for bad_scroll in ("PHerc0211", "PHerc1447", "PHerc0846B"):
        with pytest.raises(fw.HoldoutViolationError):
            arm_s.build_blank_scroll_blocks(
                [tmp_path / "does_not_exist_mesh"],
                tmp_path / "out",
                tmp_path / "cache",
                firewall,
                scroll=bad_scroll,
                volume_id="",
                n_blocks=1,
                block_size=32,
                allow_gp_lower=True,
                ct_reader=_PoisonReader(),
            )

    # 3. Name-only checkpoint claim with no file & no sha256 MUST fail; existing file SHA mismatch MUST fail!
    with pytest.raises(fw.HoldoutViolationError, match="UNVERIFIED"):
        firewall.assert_checkpoint_allowed_150k("reader-v3")

    fake_ckpt = tmp_path / "reader-v3.pth"
    fake_ckpt.write_bytes(b"not-real-weights")
    with pytest.raises(fw.HoldoutViolationError, match="CHECKPOINT SHA MISMATCH"):
        firewall.assert_checkpoint_allowed_150k(fake_ckpt, sha256=vr.READER_V3_SHA256)

    # 4. attach_arm_t_teacher_to_shard preserves unknown handedness_det=None on legacy shards
    legacy_shard = tmp_path / "legacy_shard.npz"
    ct_arr = np.full((16, 16, 16), 120.0, dtype=np.float32)
    np.savez_compressed(
        legacy_shard,
        ct=ct_arr,
        ink=np.zeros((16, 16, 16), dtype=np.float32),
        ink_mask=np.ones((16, 16, 16), dtype=np.float32),
    )
    teacher_ckpt = tmp_path / "verified_reader_v3.pth"
    teacher_ckpt.write_bytes(b"verified-reader-v3-payload")
    teacher_sha = fw.sha256_file(teacher_ckpt)
    monkeypatch.setitem(fw.ALLOWED_150K_TEACHER_SHAS, "reader-v3", teacher_sha)
    teacher_prob = np.full((16, 16, 16), 0.5, dtype=np.float32)
    receipt = arm_s.compute_arm_t_teacher_receipt(
        np.clip(np.rint(ct_arr), 0, 255).astype(np.uint8), teacher_prob, teacher_sha
    )
    att = arm_s.attach_arm_t_teacher_to_shard(
        legacy_shard,
        teacher_prob,
        scroll="PHerc0139",
        volume_id="20250728140407",
        z_lo=100,
        z_hi=116,
        firewall=firewall,
        teacher_name_or_path=teacher_ckpt,
        teacher_sha256=teacher_sha,
        teacher_receipt=receipt,
    )
    assert att["handedness_det"] is None
    assert att["canonicalized_det1"] is False
    assert att["teacher_receipt_verified"] is True
    assert att["teacher_prob_sha256"] == receipt["prob_sha256"]
    assert att["shard_ct_sha256"] == receipt["ct_sha256"]

    # 5. Bimodal clusters at X=32 and X=480 inside 512^3 ROI must snap to a populated cluster (never empty center!)
    gh, gw = 10, 10
    rr, cc = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    x_bi = np.where(cc < 5, 32.0 + cc * 2.0, 480.0 + (cc - 5) * 2.0)
    y_bi = 240.0 + rr * 2.0
    z_bi = 240.0 + rr * 2.0
    mesh_bi = tifxyz.Tifxyz(
        xyz=np.stack([x_bi, y_bi, z_bi], axis=0),
        valid=np.ones((gh, gw), dtype=bool),
        stride=4.0,
        meta={},
    )
    cz0, cy0, cx0 = arm_t.select_mesh_covered_subroi_origin((0, 0, 0), (512, 512, 512), (256, 256, 256), mesh_bi)
    covered = (
        mesh_bi.valid
        & (mesh_bi.xyz[2] >= cz0)
        & (mesh_bi.xyz[2] < cz0 + 256)
        & (mesh_bi.xyz[1] >= cy0)
        & (mesh_bi.xyz[1] < cy0 + 256)
        & (mesh_bi.xyz[0] >= cx0)
        & (mesh_bi.xyz[0] < cx0 + 256)
    )
    assert int(covered.sum()) >= 50

    # 6. S0-POLARITY zero-discrimination ties (delta == 0) MUST score 0.0, NEVER 1.0!
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_stage0_diagnostics.py"
    spec = importlib.util.spec_from_file_location("run_stage0_diagnostics", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tie_res = mod.score_polarity_stratum([0.0] * 100, fixed_sign=1.0)
    assert tie_res["n_ties"] == 100
    assert tie_res["acc_fixed_sign"] == 0.0
    assert tie_res["uncalibrated_best_sign_acc"] == 0.0


def test_fast_rasterizer_multi_wrap_parity_and_256_speed() -> None:
    import time

    from scipy.spatial import cKDTree

    # 1. Multi-wrap parity test on 48^3 cube with two disjoint turns separated by a wide empty UV gap
    gh, gw = 10, 40
    stride = 4.0
    rr, cc = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    # Columns 0..9 sit at x=12, cols 10..29 loop far outside cube (x=500!), cols 30..39 return at x=34
    x_g = np.where(cc < 10, 12.0, np.where(cc >= 30, 34.0, 500.0))
    y_g = np.where(cc < 10, 4.0 + cc * stride, np.where(cc >= 30, 4.0 + (cc - 30) * stride, 500.0))
    z_g = 4.0 + rr * stride
    mesh = tifxyz.Tifxyz(
        xyz=np.stack([x_g, y_g, z_g], axis=0),
        valid=np.ones((gh, gw), dtype=bool),
        stride=stride,
        meta={},
    )
    pix_h, pix_w = mesh.pixel_shape
    ink_2d = np.zeros((pix_h, pix_w), dtype=np.uint8)
    ink_2d[8:24, 6:18] = 255
    ink_2d[10:22, 126:138] = 255
    sup_2d = np.ones((pix_h, pix_w), dtype=np.uint8)
    ct = np.full((48, 48, 48), 110.0, dtype=np.float32)
    ct[:, :, :6] = 20.0
    ct[:, :, 20:28] = 20.0

    fast = ds.rasterize_mesh_crop_targets(
        mesh, ink_2d, sup_2d, (0, 0, 0), crop_size=48, pitch_um=9.362, ct_zyx=ct, air_only_recto_void=True
    )

    # Brute-force reference over the full mesh & full 48^3 voxel grid (distance_upper_bound=inf)
    rr_all = np.arange(0, pix_h, dtype=np.float64)
    cc_all = np.arange(0, pix_w, dtype=np.float64)
    rg, cg = np.meshgrid(rr_all, cc_all, indexing="ij")
    pts_all, nrm_all, val_all = ds._interp_mesh_and_normals(mesh, rg, cg)
    halo = max(4.0, (55.0 + 10.0) / 9.362)
    in_h = (
        val_all
        & (pts_all[..., 0] >= -halo) & (pts_all[..., 0] <= 48 + halo)
        & (pts_all[..., 1] >= -halo) & (pts_all[..., 1] <= 48 + halo)
        & (pts_all[..., 2] >= -halo) & (pts_all[..., 2] <= 48 + halo)
    )
    pf, nf = pts_all[in_h], nrm_all[in_h]
    ik = (ink_2d[np.round(rg[in_h]).astype(int), np.round(cg[in_h]).astype(int)] > 0).astype(np.float32)
    tree = cKDTree(pf)
    zz, yy, xx = np.meshgrid(np.arange(48, dtype=np.float32), np.arange(48, dtype=np.float32), np.arange(48, dtype=np.float32), indexing="ij")
    q = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    dv, ni = tree.query(q, k=1)
    du = dv * 9.362
    ad = np.abs(np.sum((q - pf[ni]) * nf[ni], axis=1) * 9.362)
    ip = np.maximum(du**2 - ad**2, 0.0) <= (0.85 * 9.362) ** 2
    ref_ink = np.where(ip & (du <= 18.0), ik[ni], 0.0).reshape(48, 48, 48).astype(np.float32)
    ref_recto = np.where(ip & (du <= 18.0), 1.0, 0.0).reshape(48, 48, 48).astype(np.float32)
    ref_nband = (ip & (du <= 30.0)).reshape(48, 48, 48).astype(np.float32)
    ref_nrm = np.moveaxis(nf[ni].reshape(48, 48, 48, 3), -1, 0).astype(np.float32)

    assert np.allclose(fast["ink"], ref_ink, atol=1e-6)
    assert np.allclose(fast["recto"], ref_recto, atol=1e-6)
    assert np.allclose(fast["normal_unsigned_mask"], ref_nband, atol=1e-6)
    band = ref_nband > 0.5
    assert float(band.sum()) > 100.0
    assert np.allclose(fast["normal_xyz"][:, band], ref_nrm[:, band], atol=1e-5)

    # 2. 256^3 speed gate: must complete well under 5.0 seconds on local CPU!
    gh2, gw2 = 64, 64
    r2, c2 = np.meshgrid(np.arange(gh2, dtype=np.float32), np.arange(gw2, dtype=np.float32), indexing="ij")
    mesh_256 = tifxyz.Tifxyz(
        xyz=np.stack([np.full_like(r2, 128.0), c2 * 4.0, r2 * 4.0], axis=0),
        valid=np.ones((gh2, gw2), dtype=bool),
        stride=4.0,
        meta={},
    )
    ph2, pw2 = mesh_256.pixel_shape
    ink2 = np.zeros((ph2, pw2), dtype=np.uint8)
    ink2[40:120, 40:120] = 255
    sup2 = np.ones((ph2, pw2), dtype=np.uint8)
    ct2 = np.full((256, 256, 256), 110.0, dtype=np.uint8)
    t0 = time.monotonic()
    out_256 = ds.rasterize_mesh_crop_targets(
        mesh_256, ink2, sup2, (0, 0, 0), crop_size=256, pitch_um=9.362, ct_zyx=ct2, air_only_recto_void=True
    )
    elapsed = time.monotonic() - t0
    assert float(out_256["ink"].sum()) > 500.0
    assert elapsed < 5.0, f"256^3 rasterize_mesh_crop_targets too slow: {elapsed:.2f}s"


def test_phase1a_firewall_0841_seal_1447_halo_0343p_alias_and_blank_signed_normals(tmp_path: Path) -> None:
    firewall = fw.HoldoutFirewall()
    assert fw.SEALED_SCROLLS == frozenset({"PHerc0841"})
    assert fw.FINAL_EVAL_RESERVED_SCROLLS == frozenset({"PHerc0841"})
    assert firewall.resolve_physical_parent("PHerc0343P") == "PHerc0343"
    assert firewall.resolve_physical_parent("0343P") == "PHerc0343"

    # PHerc0841 is sealed unconditionally unless explicit locked final eval flag is set
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        firewall.assert_not_sealed("PHerc0841", context="dev_eval")
    firewall.assert_not_sealed("PHerc0841", context="dec30_final", allow_locked_final_eval_0841=True)

    # Pure metadata ancestry query on PHerc0841 must succeed without raising (used in training receipts)
    anc = firewall.check_teacher_ancestry(["scrollprize/ink_3d_dino_guided"], "PHerc0841")
    assert anc["sealed_scroll"] is True
    assert anc["teacher_exposed"] is True

    # PHerc0343P <-> PHerc0343 split-leak must be caught via physical parent alias
    with pytest.raises(fw.HoldoutViolationError, match="SPLIT LEAK"):
        firewall.assert_training_box_allowed("PHerc0343P", 0, 128, eval_parents=frozenset({"PHerc0343"}))
    with pytest.raises(fw.HoldoutViolationError, match="SPLIT LEAK"):
        firewall.assert_training_box_allowed("PHerc0343", 0, 128, eval_parents=frozenset({"PHerc0343P"}))

    # PHerc1447 requires opt-in AND enforces native L0 pre-flip z_hi + halo_voxels <= 16,198 - 32 = 16,166
    spec_1447 = firewall.gp_volumes["PHerc1447"]
    safe_limit = spec_1447.z_holdout_min - 32
    with pytest.raises(fw.HoldoutViolationError):
        firewall.assert_training_box_allowed(
            "PHerc1447", 1000, 1256, volume_id=spec_1447.listed_volume_id, allow_gp_lower=True
        )
    ok = firewall.assert_training_box_allowed(
        "PHerc1447",
        safe_limit - 272,
        safe_limit - 16,
        volume_id=spec_1447.listed_volume_id,
        allow_gp_lower=True,
        allow_pherc1447_lower=True,
        halo_voxels=16,
    )
    assert ok["allowed"] is True and ok["halo_voxels"] == 16 and ok["moat_margin_slices"] == 0
    with pytest.raises(fw.HoldoutViolationError, match="TOP-THIRD RESERVE"):
        firewall.assert_training_box_allowed(
            "PHerc1447",
            safe_limit - 272,
            safe_limit - 15,
            volume_id=spec_1447.listed_volume_id,
            allow_gp_lower=True,
            allow_pherc1447_lower=True,
            halo_voxels=16,
        )

    # build_blank_scroll_blocks must populate normal_signed_mask > 0 (normal_oriented=True fix!)
    mesh_dir = tmp_path / "blank_mesh"
    gh, gw = 12, 12
    rr, cc = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(rr, 24.0), 4.0 + cc * 4.0, 200.0 + rr * 4.0], axis=0)
    mesh = tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((gh, gw), dtype=bool),
        stride=4.0,
        meta={"format": "tifxyz", "scale": [0.25, 0.25], "type": "seg"},
    )
    tifxyz.write_tifxyz(mesh_dir, mesh)

    class _FakeReader:
        def read(self, lo, hi):
            sz = tuple(int(b - a) for a, b in zip(lo, hi, strict=True))
            arr = np.full(sz, 30.0, dtype=np.uint8)
            arr[:, :, 18:30] = 130
            return arr

    recs = arm_s.build_blank_scroll_blocks(
        [mesh_dir],
        tmp_path / "out_blank",
        tmp_path / "cache_blank",
        firewall,
        scroll="PHerc0257",
        volume_id=firewall.gp_volumes["PHerc0257"].listed_volume_id,
        n_blocks=1,
        block_size=48,
        allow_gp_lower=True,
        ct_reader=_FakeReader(),
    )
    assert len(recs) == 1
    shard = arm_s.load_compact_crop_shard(Path(recs[0]["path"]))
    assert float((shard["normal_signed_mask"] > 0.5).sum()) > 100.0
    assert float((shard["normal_unsigned_mask"] > 0.5).sum()) == 0.0

    # Shrinking the 32-voxel GP holdout moat MUST be rejected unconditionally
    with pytest.raises(fw.HoldoutViolationError, match="safety_moat_voxels"):
        firewall.assert_training_box_allowed(
            "PHerc1447",
            1000,
            1256,
            volume_id=spec_1447.listed_volume_id,
            allow_gp_lower=True,
            allow_pherc1447_lower=True,
            safety_moat_voxels=0,
        )

    # Promoted FAT32-safe bank transfer utility roundtrip + FAT32 limit guard
    bt_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "colab_bank_transfer.py"
    bt_spec = importlib.util.spec_from_file_location("colab_bank_transfer", bt_path)
    assert bt_spec is not None and bt_spec.loader is not None
    bt_mod = importlib.util.module_from_spec(bt_spec)
    bt_spec.loader.exec_module(bt_mod)
    src_blob = tmp_path / "sample.tar.gz"
    src_blob.write_bytes(b"vesuvius_test_payload" * 5000)
    with pytest.raises(ValueError, match="FAT32"):
        bt_mod.split_file_to_parts(src_blob, tmp_path / "bad_parts", chunk_bytes=bt_mod.FAT32_MAX_SINGLE_FILE_BYTES)
    pm = bt_mod.split_file_to_parts(src_blob, tmp_path / "parts", chunk_bytes=32000)
    assert pm["n_parts"] >= 3
    re_res = bt_mod.reassemble_parts_verified(tmp_path / "parts", tmp_path / "rebuilt.tar.gz", cleanup_parts=True)
    assert re_res["verified"] is True
    assert re_res["tar_sha256"] == pm["tar_sha256"]
    assert (tmp_path / "rebuilt.tar.gz").read_bytes() == src_blob.read_bytes()


def test_cleanroom_audit_hardening_all_stage0_bugs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Close Stage-0 audit bugs (a) firewall bypasses, (b) teacher/donor provenance, (c) blank-floor fail-closed."""
    import json

    firewall = fw.HoldoutFirewall()
    repo_root = Path(__file__).resolve().parents[1]

    # --- Bug (a.1): resolve_physical_parent refuses sealed/conflicting scroll_id + misfiled PHerc1667 path ---
    misfiled_row = "PHerc1667/20230702185753/ec_4_1007511373_5_4"
    assert firewall.resolve_physical_parent("PHerc1667", misfiled_row) == "PHercParis4"
    assert firewall.resolve_physical_parent("", misfiled_row) == "PHercParis4"
    with pytest.raises(fw.HoldoutViolationError, match="CONFLICTING SOURCE IDENTITY"):
        firewall.resolve_physical_parent("PHerc0841", misfiled_row)
    with pytest.raises(fw.HoldoutViolationError, match="CONFLICTING SOURCE IDENTITY"):
        firewall.resolve_physical_parent("PHerc0139", misfiled_row)
    with pytest.raises(fw.HoldoutViolationError, match="CONFLICTING SOURCE IDENTITY"):
        firewall.resolve_physical_parent("PHerc0139", "PHerc0841/seg001/row0")

    # --- Bug (a.2): build_blank_scroll_blocks validates ct_http_base, ct_reader attrs, and mesh_dir/meta.json ---
    vol_0257 = firewall.gp_volumes["PHerc0257"].listed_volume_id
    vol_0211 = firewall.gp_volumes["PHerc0211"].listed_volume_id
    clean_mesh = tmp_path / "clean_mesh"
    clean_mesh.mkdir()

    class _PoisonAttrReader:
        def __init__(self, **attrs: str) -> None:
            for k, v in attrs.items():
                setattr(self, k, v)

        def read(self, *_args, **_kwargs):
            raise AssertionError("ct_reader.read() must not run when provenance fails")

    # Blocked scroll token in ct_http_base
    with pytest.raises(fw.HoldoutViolationError):
        arm_s.build_blank_scroll_blocks(
            [clean_mesh],
            tmp_path / "o1",
            tmp_path / "c1",
            firewall,
            scroll="PHerc0257",
            volume_id=vol_0257,
            ct_http_base="https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0841/volumes/20250101000000-foo.zarr/0",
            allow_gp_lower=True,
            ct_reader=_PoisonAttrReader(),
        )
    # Conflicting scroll/volume in ct_http_base
    with pytest.raises(fw.HoldoutViolationError):
        arm_s.build_blank_scroll_blocks(
            [clean_mesh],
            tmp_path / "o2",
            tmp_path / "c2",
            firewall,
            scroll="PHerc0257",
            volume_id=vol_0257,
            ct_http_base=f"https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/{vol_0211}-9.362um.zarr/0",
            allow_gp_lower=True,
            ct_reader=_PoisonAttrReader(),
        )
    # Sealed scroll token hidden in ct_reader.base_url / cache_dir
    with pytest.raises(fw.HoldoutViolationError):
        arm_s.build_blank_scroll_blocks(
            [clean_mesh],
            tmp_path / "o3",
            tmp_path / "c3",
            firewall,
            scroll="PHerc0257",
            volume_id=vol_0257,
            allow_gp_lower=True,
            ct_reader=_PoisonAttrReader(base_url="https://example.invalid/PHerc0841/volumes/0"),
        )
    with pytest.raises(fw.HoldoutViolationError):
        arm_s.build_blank_scroll_blocks(
            [clean_mesh],
            tmp_path / "o4",
            tmp_path / "c4",
            firewall,
            scroll="PHerc0257",
            volume_id=vol_0257,
            allow_gp_lower=True,
            ct_reader=_PoisonAttrReader(cache_dir="/cache/PHerc0306B_zarr"),
        )
    # Sealed scroll token in mesh_dir path
    bad_mesh_path = tmp_path / "PHerc0841_mesh"
    bad_mesh_path.mkdir()
    with pytest.raises(fw.HoldoutViolationError):
        arm_s.build_blank_scroll_blocks(
            [bad_mesh_path],
            tmp_path / "o5",
            tmp_path / "c5",
            firewall,
            scroll="PHerc0257",
            volume_id=vol_0257,
            allow_gp_lower=True,
            ct_reader=_PoisonAttrReader(),
        )
    # Conflicting volume/scroll in mesh_dir/meta.json
    bad_meta_mesh = tmp_path / "innocent_mesh_name"
    bad_meta_mesh.mkdir()
    (bad_meta_mesh / "meta.json").write_text(
        json.dumps({"target_volume": f"{vol_0211}-surface-L0.zarr"}), encoding="utf-8"
    )
    with pytest.raises(fw.HoldoutViolationError):
        arm_s.build_blank_scroll_blocks(
            [bad_meta_mesh],
            tmp_path / "o6",
            tmp_path / "c6",
            firewall,
            scroll="PHerc0257",
            volume_id=vol_0257,
            allow_gp_lower=True,
            ct_reader=_PoisonAttrReader(),
        )

    # --- Bug (a.3): train_ink_detector.validate_source_guards wired to HoldoutFirewall ---
    tid_path = repo_root / "scripts" / "colab_pipeline" / "train_ink_detector.py"
    tid_spec = importlib.util.spec_from_file_location("train_ink_detector_fw_test", tid_path)
    assert tid_spec is not None and tid_spec.loader is not None
    tid_mod = importlib.util.module_from_spec(tid_spec)
    monkeypatch.setitem(sys.modules, tid_spec.name, tid_mod)
    tid_spec.loader.exec_module(tid_mod)

    with pytest.raises(ValueError, match="forbidden everywhere"):
        tid_mod.validate_source_guards(scroll="PHerc0841", role="positive_train")
    with pytest.raises(ValueError, match="WHOLE_SCROLL_CONTROL_EXCLUSIONS"):
        tid_mod.validate_source_guards(scroll="PHerc0211", role="hard_neg_train")
    with pytest.raises(ValueError, match="WHOLE_SCROLL_CONTROL_EXCLUSIONS"):
        tid_mod.validate_source_guards(scroll="PHerc0306B", role="hard_neg_train")
    with pytest.raises(ValueError, match="TOP-THIRD"):
        tid_mod.validate_source_guards(
            scroll="PHerc0257", role="hard_neg_train", z_lo=12000, z_hi=12600, volume_id=vol_0257
        )
    tid_mod.validate_source_guards(
        scroll="PHerc0257", role="hard_neg_train", z_lo=1000, z_hi=12549, volume_id=vol_0257
    )

    # --- Bug (b.1 & b.2): require_file=True and hash-bound teacher_receipt ---
    with pytest.raises(fw.HoldoutViolationError, match="CHECKPOINT FILE REQUIRED"):
        firewall.assert_checkpoint_allowed_150k("reader-v3", sha256=vr.READER_V3_SHA256, require_file=True)

    shard_p = tmp_path / "bound_shard.npz"
    ct_u8 = np.full((16, 16, 16), 95, dtype=np.uint8)
    arm_s.save_compact_crop_shard(
        {
            "ct": ct_u8.astype(np.float32),
            "ink": np.zeros((16, 16, 16), dtype=np.float32),
            "ink_mask": np.ones((16, 16, 16), dtype=np.float32),
        },
        shard_p,
        handedness_det=None,
    )
    prob = np.full((16, 16, 16), 0.4, dtype=np.float32)

    # (i) String "reader-v3" + caller SHA without an on-disk file is refused by default!
    with pytest.raises(fw.HoldoutViolationError, match="CHECKPOINT FILE REQUIRED"):
        arm_s.attach_arm_t_teacher_to_shard(
            shard_p,
            prob,
            scroll="PHerc0139",
            volume_id="20250728140407",
            z_lo=100,
            z_hi=116,
            firewall=firewall,
            teacher_name_or_path="reader-v3",
            teacher_sha256=vr.READER_V3_SHA256,
        )

    # (ii) On-disk allowed file without receipt OR with tampered probs is refused!
    real_ckpt = tmp_path / "reader_v3_disk.pth"
    real_ckpt.write_bytes(b"on-disk-reader-v3-bytes")
    real_sha = fw.sha256_file(real_ckpt)
    monkeypatch.setitem(fw.ALLOWED_150K_TEACHER_SHAS, "reader-v3", real_sha)

    with pytest.raises(fw.HoldoutViolationError, match="MISSING ARM T TEACHER RECEIPT"):
        arm_s.attach_arm_t_teacher_to_shard(
            shard_p,
            prob,
            scroll="PHerc0139",
            volume_id="20250728140407",
            z_lo=100,
            z_hi=116,
            firewall=firewall,
            teacher_name_or_path=real_ckpt,
        )

    good_receipt = arm_s.compute_arm_t_teacher_receipt(ct_u8, prob, real_sha)
    tampered_prob = prob.copy()
    tampered_prob[0, 0, 0] = 0.99
    with pytest.raises(fw.HoldoutViolationError, match="ARM T TEACHER RECEIPT MISMATCH"):
        arm_s.attach_arm_t_teacher_to_shard(
            shard_p,
            tampered_prob,
            scroll="PHerc0139",
            volume_id="20250728140407",
            z_lo=100,
            z_hi=116,
            firewall=firewall,
            teacher_name_or_path=real_ckpt,
            teacher_receipt=good_receipt,
        )

    ok_att = arm_s.attach_arm_t_teacher_to_shard(
        shard_p,
        prob,
        scroll="PHerc0139",
        volume_id="20250728140407",
        z_lo=100,
        z_hi=116,
        firewall=firewall,
        teacher_name_or_path=real_ckpt,
        teacher_receipt=good_receipt,
    )
    assert ok_att["teacher_receipt_verified"] is True
    assert ok_att["teacher_prob_sha256"] == good_receipt["prob_sha256"]
    assert ok_att["shard_ct_sha256"] == good_receipt["ct_sha256"]

    # --- Bug (b.3): job_ka3d_build_bank donor-copy fallback never stamps det=+1 from normal_signed_mask alone ---
    jb_path = repo_root / "scripts" / "colab_pipeline" / "job_ka3d_build_bank.py"
    jb_spec = importlib.util.spec_from_file_location("job_ka3d_build_bank_donor_test", jb_path)
    assert jb_spec is not None and jb_spec.loader is not None
    jb_mod = importlib.util.module_from_spec(jb_spec)
    monkeypatch.setitem(sys.modules, jb_spec.name, jb_mod)
    jb_spec.loader.exec_module(jb_mod)

    donor_cache = tmp_path / "donor_cache"
    donor_cache.mkdir()
    unsigned_npz = donor_cache / "legacy_unsigned.npz"
    signed_npz = donor_cache / "legacy_signed.npz"
    base_arrays = {
        "ct": np.full((16, 16, 16), 100.0, dtype=np.float32),
        "ink": np.zeros((16, 16, 16), dtype=np.float32),
        "ink_mask": np.ones((16, 16, 16), dtype=np.float32),
        "recto": np.ones((16, 16, 16), dtype=np.float32),
        "recto_mask": np.ones((16, 16, 16), dtype=np.float32),
        "normal_xyz": np.zeros((3, 16, 16, 16), dtype=np.float32),
        "normal_signed_mask": np.ones((16, 16, 16), dtype=np.float32),  # > 0.5 even on unsigned donor!
    }
    np.savez_compressed(unsigned_npz, **base_arrays)
    np.savez_compressed(signed_npz, **base_arrays)

    monkeypatch.setattr(
        jb_mod.ds,
        "build_s3_crop_bank",
        lambda *_a, **_kw: {
            "records": [
                {
                    "path": unsigned_npz.name,
                    "split": "train",
                    "scroll": "PHerc0814",
                    "canonicalized_det1": False,
                },
                {
                    "path": signed_npz.name,
                    "split": "train",
                    "scroll": "PHerc0814",
                    "canonicalized_det1": True,
                    "recto_normal_sign_applied": -1,
                },
            ]
        },
    )
    bank_out = tmp_path / "donor_bank_out"
    jb_mod.build_arm_s_compact_bank(
        out_dir=bank_out,
        cache_dir=donor_cache,
        out_tar=None,
        done_sentinel=None,
        frag1_blocks=0,
        blank_0257_blocks=0,
        synthetic_dry_test=False,
    )
    bank_man = json.loads((bank_out / "arm_s_bank_manifest.json").read_text(encoding="utf-8"))
    rec_unsigned, rec_signed = bank_man["records"]
    assert rec_unsigned["handedness_det"] is None
    assert rec_unsigned["canonicalized_det1"] is False
    assert rec_signed["handedness_det"] == 1.0
    assert rec_signed["canonicalized_det1"] is True

    # --- Bug (c): run_stage0_diagnostics.evaluate_blank_floor_gate fails closed when blank_pixels == 0 ---
    s0_path = repo_root / "scripts" / "run_stage0_diagnostics.py"
    s0_spec = importlib.util.spec_from_file_location("run_stage0_diagnostics_blank_gate", s0_path)
    assert s0_spec is not None and s0_spec.loader is not None
    s0_mod = importlib.util.module_from_spec(s0_spec)
    monkeypatch.setitem(sys.modules, s0_spec.name, s0_mod)
    s0_spec.loader.exec_module(s0_mod)

    prob_2d = np.full((8, 8), 0.05, dtype=np.float32)
    cov_all = np.ones((8, 8), dtype=bool)
    ref_all_ink = np.full((8, 8), 0.9, dtype=np.float32)
    zero_blank = s0_mod.evaluate_blank_floor_gate(prob_2d, cov_all, ref_all_ink)
    assert zero_blank["blank_pixels"] == 0
    assert zero_blank["blank_median_floor"] is None
    assert zero_blank["blank_mean_floor"] is None
    assert zero_blank["passes_floor_le_012"] is False

    ref_mixed = np.zeros((8, 8), dtype=np.float32)
    ref_mixed[:4, :] = 0.8
    pass_blank = s0_mod.evaluate_blank_floor_gate(prob_2d, cov_all, ref_mixed)
    assert pass_blank["blank_pixels"] == 32
    assert pass_blank["blank_median_floor"] == pytest.approx(0.05)
    assert pass_blank["passes_floor_le_012"] is True

    fail_blank = s0_mod.evaluate_blank_floor_gate(np.full((8, 8), 0.25, dtype=np.float32), cov_all, ref_mixed)
    assert fail_blank["blank_pixels"] == 32
    assert fail_blank["blank_median_floor"] == pytest.approx(0.25)
    assert fail_blank["passes_floor_le_012"] is False
