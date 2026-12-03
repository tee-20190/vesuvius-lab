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


def test_audit_regressions_firewall_preflight_checkpoint_sha_bimodal_and_polarity_ties(tmp_path: Path) -> None:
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
    np.savez_compressed(
        legacy_shard,
        ct=np.full((16, 16, 16), 120.0, dtype=np.float32),
        ink=np.zeros((16, 16, 16), dtype=np.float32),
        ink_mask=np.ones((16, 16, 16), dtype=np.float32),
    )
    att = arm_s.attach_arm_t_teacher_to_shard(
        legacy_shard,
        np.full((16, 16, 16), 0.5, dtype=np.float32),
        scroll="PHerc0139",
        volume_id="20250728140407",
        z_lo=100,
        z_hi=116,
        firewall=firewall,
        teacher_name_or_path="reader-v3",
        teacher_sha256=vr.READER_V3_SHA256,
    )
    assert att["handedness_det"] is None
    assert att["canonicalized_det1"] is False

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
