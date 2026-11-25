"""CPU unit tests for Relief3D physics, quarantine guards, single-pass warps, and audit harnesses."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import relief3d_model
from vesuvius_lab import relief3d_physics as rp


def test_training_guard_refuses_all_protected_and_stage_a_dev_scrolls() -> None:
    for blocked in (
        "PHerc1447",
        "PHerc. 1447",
        "PHerc0841",
        "PHerc0343",
        "PHerc0343P",
        "PHerc0211",
        "PHerc0306B",
        "PHerc0846A",
        "PHerc0846B",
        "PHerc0813",
        "PHerc1203",
        "PHerc0009B",
        "PHerc0814",
    ):
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_scroll_allowed_for_training(blocked, stage="A")

    # w040 is excluded inside PHerc0139 during Stage A, while other PHerc0139 donor segments pass
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_scroll_allowed_for_training("PHerc0139", stage="A", segment="20250831000000-w040")
    rp.assert_scroll_allowed_for_training("PHerc0139", stage="A", segment="20260108000000")
    rp.assert_scroll_allowed_for_training("PHerc0500P2", stage="A")
    rp.assert_scroll_allowed_for_training("PHerc1667", stage="A")
    rp.assert_scroll_allowed_for_training("PHercParis4", stage="A")
    rp.assert_scroll_allowed_for_training("PHerc0172", stage="A")

    # Stage B permits former dev scrolls (0009B, 0814) but STILL permanently blocks 0841, 1447, 0343P, prizes
    rp.assert_scroll_allowed_for_training("PHerc0009B", stage="B")
    rp.assert_scroll_allowed_for_training("PHerc0814", stage="B")
    for still_blocked in ("PHerc1447", "PHerc0841", "PHerc0343P", "PHerc0813", "PHerc1203"):
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_scroll_allowed_for_training(still_blocked, stage="B")


def test_filter_specific_noise_floors_stop_air_void_explosion() -> None:
    rng = np.random.default_rng(7)
    # Realistic pure CT air noise (low mean, MAD ~ 2.0)
    air = np.clip(rng.normal(loc=10.0, scale=2.0, size=(29, 64, 64)), 0, 255).astype(np.float32)
    ch = rp.build_physical_channels(air, include_derivatives=True)
    assert ch.shape == (4, 29, 64, 64)
    # Raw, Dn, Dnn must stay calm (< 0.6 std) in pure air instead of blowing up to unit variance
    assert float(ch[0].std()) < 0.3
    assert float(ch[2].std()) < 0.3
    assert float(ch[3].std()) < 0.3
    # Soft support stays low in air
    assert float(ch[1].mean()) < 0.25


def test_single_pass_sampler_identity_and_delta_z_equivariance() -> None:
    z, h, w = 29, 64, 64
    zz, yy, xx = np.meshgrid(np.arange(z), np.arange(h), np.arange(w), indexing="ij")
    slab = (zz * 5.0 + 0.3 * yy + 0.2 * xx).astype(np.float32)
    ink = (yy[0] >= 20) & (yy[0] < 44) & (xx[0] >= 24) & (xx[0] < 40)
    sup = np.ones((h, w), dtype=bool)
    base_dz = np.full((h, w), 1.25, dtype=np.float32)

    # Exact identity
    res0 = rp.sample_single_pass_patch(
        slab, out_shape_zhw=(21, 48, 48), ink=ink, supervision=sup, base_delta_z=base_dz
    )
    assert res0["slab"].shape == (21, 48, 48)
    assert bool(res0["valid"].all())
    assert np.allclose(res0["slab"], slab[4:25, 8:56, 8:56], atol=1e-4)
    assert np.allclose(res0["delta_z"], 1.25, atol=1e-5)

    # Depth shift equivariance: shifting extraction by d=+2.5 -> delta_z_d = delta_z - 2.5 = -1.25
    spec = rp.GeometricPerturbationSpec(
        angle_deg=5.0,
        shear_deg=2.0,
        z_shift_global=2.5,
        z_warp_grid=np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=np.float32),
        order=1,
    )
    res1 = rp.sample_single_pass_patch(
        slab, out_shape_zhw=(19, 40, 40), spec=spec, ink=ink, supervision=sup, base_delta_z=base_dz
    )
    assert bool(res1["valid"].all())
    expected_dz = 1.25 - res1["drift_z"]
    assert np.allclose(res1["delta_z"], expected_dz, atol=1e-5)
    # Out-of-halo shift marks valid=False rather than silently padding
    res_oob = rp.sample_single_pass_patch(
        slab,
        out_shape_zhw=(25, 32, 32),
        spec=rp.GeometricPerturbationSpec(z_shift_global=5.0),
    )
    assert not bool(res_oob["valid"].any())
    assert float(res_oob["slab"].max()) == 0.0


def test_dual_face_reversal_is_involution_and_masks_unknown_opposite_face() -> None:
    slab = np.arange(17 * 16 * 16, dtype=np.float32).reshape(17, 16, 16)
    dz = np.full((16, 16), 0.75, dtype=np.float32)
    ink = np.zeros((16, 16), dtype=bool)
    ink[4:10, 4:10] = True
    sup = np.ones((16, 16), dtype=bool)

    rev = rp.reverse_depth_consistent(slab, delta_z=dz, ink_front=ink, sup_front=sup)
    # Unknown opposite face stays masked (NOT blanket y=0 supervised!)
    assert not bool(rev["sup_front"].any())
    assert bool(rev["sup_back"].all())
    assert np.array_equal(rev["ink_back"], ink)
    assert np.allclose(rev["delta_z"], -0.75)

    # Double reversal is exact identity
    rev2 = rp.reverse_depth_consistent(
        rev["slab"],
        delta_z=rev["delta_z"],
        ink_front=rev["ink_front"],
        sup_front=rev["sup_front"],
        ink_back=rev["ink_back"],
        sup_back=rev["sup_back"],
    )
    assert np.array_equal(rev2["slab"], slab)
    assert np.allclose(rev2["delta_z"], dz)
    assert np.array_equal(rev2["ink_front"], ink)
    assert np.array_equal(rev2["sup_front"], sup)


def test_multivariate_iaaft_matches_exact_marginals_and_destroys_structure() -> None:
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:64, :64]
    letter = ((yy >= 16) & (yy < 48) & (xx >= 24) & (xx < 32)) | ((yy >= 28) & (yy < 36) & (xx >= 24) & (xx < 44))
    base = 70.0 + 30.0 * letter.astype(np.float32) + rng.normal(0, 6.0, (64, 64))
    slab = np.stack([np.clip(base + 3.0 * z + rng.normal(0, 2.0, (64, 64)), 0, 255) for z in range(17)], axis=0)

    sur, info = rp.multivariate_common_phase_iaaft(slab, seed=123, iterations=10)
    assert sur.shape == slab.shape
    assert info["neg_share_surrogate"] == 0.0
    assert info["rel_amplitude_error"] < 0.08
    assert abs(info["mid_slice_pearson_r"]) < 0.25
    # Exact per-slice marginal distribution preserved
    for z in range(17):
        assert np.allclose(np.sort(sur[z].ravel()), np.sort(slab[z].ravel()), atol=1e-4)


def test_neighbor_wrap_ablation_and_context_intervention_preserve_target_exact() -> None:
    rng = np.random.default_rng(9)
    a = rng.integers(10, 200, size=(29, 128, 128), dtype=np.uint8)
    b = rng.integers(10, 200, size=(29, 128, 128), dtype=np.uint8)

    abl = rp.ablate_neighbor_wraps(a, keep_half_width=4, mode="roll_xy", seed=1)
    assert np.array_equal(abl[10:19], a[10:19])
    assert not np.array_equal(abl[0:10], a[0:10])
    assert not np.array_equal(abl[19:], a[19:])

    mixed, mask = rp.context_intervention_patch(a, b, center_box_px=64)
    assert int(mask.sum()) == 64 * 64
    assert np.array_equal(mixed[:, mask], a[:, mask])
    assert np.array_equal(mixed[:, ~mask], b[:, ~mask])


def test_relief3d_model_config_and_syntax_valid_without_torch() -> None:
    cfg = relief3d_model.Relief3DConfig()
    cfg.validate()
    assert len(cfg.sha256()) == 64
    with pytest.raises(ValueError):
        relief3d_model.Relief3DConfig(in_depth=17, max_drift_vox=5, band_half_width=3).validate()
    # Parse source AST cleanly even on CPU workstation without torch
    src = Path(relief3d_model.__file__).read_text(encoding="utf-8")
    ast.parse(src)


def test_conservative_3d_context_envelope_distinguishes_screen_from_clearance() -> None:
    prot = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    # 80 vox away passes a 60-vox nearest-node screen, but FAILS a 350-vox conservative context envelope
    cand_near = np.array([[0.0, 80.0, 0.0], [10.0, 85.0, 0.0]], dtype=np.float32)
    r_near = rp.conservative_context_clearance(cand_near, prot)
    assert r_near["min_node_distance_vox"] == pytest.approx(80.0)
    assert r_near["required_conservative_margin_vox"] == pytest.approx(350.0)
    assert r_near["conservative_envelope_clear"] is False

    # 400 vox away clears the full continuous-quad + 384px rotated context + Z-halo + 30px reg margin
    cand_far = np.array([[0.0, 400.0, 0.0], [10.0, 410.0, 0.0]], dtype=np.float32)
    r_far = rp.conservative_context_clearance(cand_far, prot)
    assert r_far["conservative_envelope_clear"] is True


def test_acquisition_transfer_refuses_dev_scrolls_and_recovers_synthetic_psf() -> None:
    from scipy import ndimage

    from vesuvius_lab import relief3d_transfer as rt

    rng = np.random.default_rng(11)
    x = rng.normal(100.0, 20.0, size=(15, 64, 64)).astype(np.float32)
    true_k = np.zeros((3, 3, 3), dtype=np.float32)
    true_k[1, 1, 1] = 0.65
    true_k[0, 1, 1] = 0.20
    true_k[2, 1, 1] = 0.15
    y = ndimage.correlate(x, true_k, mode="nearest") + 5.0 + rng.normal(0.0, 1.5, size=x.shape).astype(np.float32)

    # Stage A MUST refuse fitting PSF/normalization on PHerc0009B, PHerc0814, w040, 0841, 1447
    for blocked_scroll, seg in (
        ("PHerc0009B", None),
        ("PHerc0814", None),
        ("PHerc0841", None),
        ("PHerc1447", None),
        ("PHerc0343P", None),
        ("PHerc0139", "20250831000000-w040"),
    ):
        with pytest.raises(rp.TrainingGuardError):
            rt.fit_acquisition_transfer(x, y, scroll=blocked_scroll, stage="A", segment=seg)

    # Allowed Stage A donor recovers synthetic 3D PSF cleanly without any ink labels
    model = rt.fit_acquisition_transfer(
        x, y, scroll="PHerc0139", stage="A", segment="20250108000000-w025", kernel_shape_zyx=(3, 3, 3)
    )
    assert model.fit_r2 > 0.92
    assert model.bias == pytest.approx(5.0, abs=1.0)
    transferred = rt.apply_acquisition_transfer(x, model, add_colored_noise=True, seed=3)
    assert transferred.shape == x.shape
    assert float(transferred.min()) >= 0.0 and float(transferred.max()) <= 255.0


def test_training_runner_enforces_astra_corpus_hold_gate(tmp_path: Path) -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import colab_train_relief3d as ctr

    # Hold ledger blocks registered training unconditionally
    hold_ledger = tmp_path / "CLEAN_TRAIN_CORPUS_v1.json"
    hold_ledger.write_text(
        '{"training_enabled": false, "verdict": "HOLD_NO_REGISTERED_TRAINING_OR_FREEZE", "clean_release_blockers": ["x"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="REFUSED"):
        ctr.check_corpus_ledger_gate(hold_ledger, mode="registered")

    # Exploratory mode records gate status transparently without bypassing registered hold
    exp_gate = ctr.check_corpus_ledger_gate(hold_ledger, mode="exploratory_ablation")
    assert exp_gate["gate"] == "ALLOWED_EXPLORATORY"
    assert exp_gate["training_enabled"] is False

    # Synthetic batch builder runs cleanly on CPU without torch
    batch = ctr.make_synthetic_training_batch(batch_size=2, in_depth=29, hw=64, include_derivatives=True)
    assert batch["x"].shape == (2, 4, 29, 64, 64)
    assert batch["ink"].shape == (2, 2, 64, 64)
    assert float(batch["has_sheet"][0].mean()) == 1.0
    assert float(batch["has_sheet"][1].mean()) == 0.0
    assert np.isfinite(batch["x"]).all()

