"""CPU-only unit tests for Step 3B deep-zoom verification (``deep_verify`` & Colab runner)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from vesuvius_lab import deep_verify as dv
from vesuvius_lab import tifxyz

REPO_ROOT = Path(__file__).resolve().parents[1]
DEEP_VERIFY_SCRIPT = REPO_ROOT / "scripts" / "colab_deep_verify_candidate.py"
SCRIPTS_DIR = REPO_ROOT / "scripts"


@pytest.fixture(scope="module")
def verify_runner() -> ModuleType:
    # Load colab_blackwell_baseline into sys.modules the same way running from scripts/ does.
    added_baseline = False
    if "colab_blackwell_baseline" not in sys.modules:
        bspec = importlib.util.spec_from_file_location(
            "colab_blackwell_baseline", SCRIPTS_DIR / "colab_blackwell_baseline.py"
        )
        bmod = importlib.util.module_from_spec(bspec)
        bspec.loader.exec_module(bmod)
        sys.modules["colab_blackwell_baseline"] = bmod
        added_baseline = True
    try:
        spec = importlib.util.spec_from_file_location("colab_deep_verify_candidate", DEEP_VERIFY_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added_baseline:
            sys.modules.pop("colab_blackwell_baseline", None)


def _make_synthetic_tifxyz(folder: Path, *, gh: int = 12, gw: int = 14, stride: int = 20) -> Path:
    yy, xx = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([1000.0 + xx * stride, 2000.0 + yy * stride, np.full_like(xx, 4350.0)], axis=0)
    valid = np.ones((gh, gw), dtype=bool)
    quality = np.ones((gh, gw), dtype=np.uint8)
    meta = {
        "format": "tifxyz",
        "scale": [1.0 / stride, 1.0 / stride],
        "stride": stride,
        "piece": folder.name,
    }
    mesh = tifxyz.Tifxyz(xyz=xyz, valid=valid, stride=float(stride), meta=meta, quality=quality)
    tifxyz.write_tifxyz(folder, mesh)
    return folder


def test_prize_resolution_and_pherc0841_model_guard():
    t = dv.resolve_prize_scroll_target("PHerc0846A", track="first_letters")
    assert t["volume_id"] == "20250728152254"
    assert t["pixel_size_um"] == pytest.approx(9.362)
    assert t["uri"].startswith("s3://vesuvius-challenge-open-data/PHerc0846A/")

    t2 = dv.resolve_prize_scroll_target("PHerc0175A", track="first_letters")
    assert t2["pixel_size_um"] == pytest.approx(8.640)

    # Claimed First Letters scroll is blocked on first_letters, allowed on grand_prize
    with pytest.raises(ValueError, match="not eligible"):
        dv.resolve_prize_scroll_target("PHerc0211", track="first_letters")
    t_gp = dv.resolve_prize_scroll_target("PHerc0211", track="grand_prize")
    assert t_gp["volume_id"] == "20250821151803"

    # Unknown / non-prize scroll rejected
    with pytest.raises(ValueError):
        dv.resolve_prize_scroll_target("PHerc0841", track="first_letters")

    # studio_softloss_20261023 is strictly blocked on PHerc0841, allowed on unseen prize scrolls
    with pytest.raises(ValueError, match="trained on PHerc0841"):
        dv.validate_models_for_scroll(["argus_v3", "studio_softloss_20261023"], "PHerc0841")
    ok = dv.validate_models_for_scroll(dv.ALL_VERIFICATION_MODELS, "PHerc0846A")
    assert len(ok) == 6 and "studio_softloss_20261023" in ok


def test_target_box_math_and_roi_auto_centering():
    b9 = dv.compute_target_box_px(9.362, 4.0)
    assert b9["side_px"] == 2136
    assert b9["actual_area_cm2"] == pytest.approx(4.0, abs=0.01)

    b8 = dv.compute_target_box_px(8.640, 4.0)
    assert b8["side_px"] == 2315
    assert b8["actual_area_cm2"] == pytest.approx(4.0, abs=0.01)

    assert dv.parse_roi_spec("10,210,20,220") == (10, 210, 20, 220)
    with pytest.raises(ValueError):
        dv.parse_roi_spec("200,100,0,50")
    with pytest.raises(ValueError):
        dv.validate_roi_bounds((100, 100), (0, 120, 0, 50))

    # Auto-centering lands directly on the synthetic hot cluster
    h, w = 320, 400
    valid = np.ones((h, w), dtype=bool)
    score = np.full((h, w), 0.02, dtype=np.float32)
    score[180:260, 240:340] = 0.90
    # 0.01 cm^2 at 9.362 um -> side = round(1000 / 9.362) = 107 px
    auto = dv.auto_center_roi(score, valid, pixel_size_um=9.362, target_area_cm2=0.01)
    r0, r1, c0, c1 = auto["roi"]
    assert not auto["clamped_to_piece"]
    assert (r1 - r0) == 107 and (c1 - c0) == 107
    assert r0 <= 190 and r1 >= 250 and c0 <= 250 and c1 >= 330
    assert auto["peak_mean_signal"] > 0.50

    # Target box larger than piece clamps cleanly
    clamped = dv.auto_center_roi(score, valid, pixel_size_um=9.362, target_area_cm2=4.0)
    assert clamped["clamped_to_piece"] is True
    assert clamped["roi"] == [0, h, 0, w]


def test_dihedral_tta_1_2_4_8_exact_invariance():
    assert dv.dihedral_tta_indices(1) == (0,)
    assert dv.dihedral_tta_indices(2) == (0, 1)
    assert dv.dihedral_tta_indices(4) == (0, 2, 4, 6)
    assert dv.dihedral_tta_indices(8) == (0, 1, 2, 3, 4, 5, 6, 7)
    with pytest.raises(ValueError):
        dv.dihedral_tta_indices(3)

    rng = np.random.default_rng(7)
    batch = rng.random((2, 1, 4, 16, 16)).astype(np.float32)

    # An equivariant model (depth mean) must be preserved bit-for-bit under every TTA setting
    def equivariant_fn(x: np.ndarray) -> np.ndarray:
        return x.mean(axis=2)

    ref = equivariant_fn(batch)
    for tta in dv.DIHEDRAL_TTA_CHOICES:
        out = dv.dihedral_tta_average(equivariant_fn, batch, tta)
        np.testing.assert_allclose(out, ref, atol=1e-6)


def test_depth_sampling_plan_single_and_multiband():
    plan = dv.build_depth_sampling_plan(
        dv.DEFAULT_ON_SHEET_SHIFTS, dv.DEFAULT_OFF_SHEET_SHIFTS, window_depth=24
    )
    assert plan["is_single_contiguous_slab"] is True
    assert plan["total_layers_sampled"] == 64  # [-20..+20] + 24 = 64
    assert plan["bands"][0]["min_offset_vox"] == pytest.approx(-31.5)
    assert plan["bands"][0]["max_offset_vox"] == pytest.approx(31.5)
    for s in (*dv.DEFAULT_ON_SHEET_SHIFTS, *dv.DEFAULT_OFF_SHEET_SHIFTS):
        sl = plan["shift_slices"][s]
        sub_offsets = plan["bands"][sl["band_index"]]["offsets_vox"][sl["start"] : sl["stop"]]
        assert len(sub_offsets) == 24
        assert float(np.mean(sub_offsets)) == pytest.approx(float(s))

    # Extreme shifts split cleanly into multiple bands instead of allocating a giant slab
    wide = dv.build_depth_sampling_plan((-4, 0, 4), (-120, 120), window_depth=24, max_contiguous_layers=64)
    assert not wide["is_single_contiguous_slab"]
    assert len(wide["bands"]) == 3

    with pytest.raises(ValueError, match="overlap"):
        dv.build_depth_sampling_plan((-2, 0, 2), (0, 20))


def test_depth_autofocus_analysis_and_plot_pass_and_reject(tmp_path: Path):
    h, w = 96, 96
    valid = np.ones((h, w), dtype=bool)
    papyrus = np.ones((h, w), dtype=bool)

    # 1. Realistic surface-peaked directional ink at dz = -1, collapsing off-sheet and on face reversal
    good_curve = []
    for shift in (-20, -6, -4, -2, -1, 0, 1, 2, 4, 6, 20):
        is_off = abs(shift) >= 20
        amp = float(0.65 * np.exp(-0.5 * ((shift + 1.0) / 2.2) ** 2))
        ct_val = 42.0 if is_off else float(45.0 + 125.0 * np.exp(-0.5 * ((shift + 1.0) / 3.0) ** 2))
        ct_mid = np.full((h, w), ct_val, dtype=np.float32)
        fwd = {
            "unet": np.full((h, w), amp + 0.03, dtype=np.float32),
            "hecate": np.full((h, w), amp * 0.9 + 0.02, dtype=np.float32),
        }
        opp = {
            "unet": np.full((h, w), 0.04, dtype=np.float32),
            "hecate": np.full((h, w), 0.03, dtype=np.float32),
        }
        good_curve.append(
            dv.summarize_depth_point(
                shift, is_off, ct_mid=ct_mid, valid_mask=valid, papyrus_mask=papyrus, face_maps=fwd, opp_maps=opp
            )
        )
    res_good = dv.analyze_depth_response(good_curve)
    assert res_good["peak_shift_vox"] == -1
    assert res_good["depth_control_passed"] is True
    assert res_good["checks"]["sharp_surface_peak"] is True
    assert res_good["on_to_off_sheet_ratio"] > 50.0
    assert res_good["face_asymmetry_ratio"] > 50.0
    assert 3.0 <= res_good["fwhm_vox"] <= 7.0

    plot_path = dv.save_depth_curve_plot(tmp_path / "depth_curve.png", good_curve, res_good)
    assert plot_path.is_file() and Image.open(plot_path).size == (960, 440)

    # 2. Symmetric volumetric artifact firing identically across faces & depths must FAIL
    bad_curve = []
    for shift in (-20, -4, -2, 0, 2, 4, 20):
        is_off = abs(shift) >= 20
        ct_mid = np.full((h, w), 140.0, dtype=np.float32)
        sym = {
            "unet": np.full((h, w), 0.70, dtype=np.float32),
            "hecate": np.full((h, w), 0.65, dtype=np.float32),
        }
        bad_curve.append(
            dv.summarize_depth_point(
                shift, is_off, ct_mid=ct_mid, valid_mask=valid, papyrus_mask=papyrus, face_maps=sym, opp_maps=sym
            )
        )
    res_bad = dv.analyze_depth_response(bad_curve)
    assert res_bad["depth_control_passed"] is False
    assert res_bad["checks"]["face_asymmetric"] is False

    # 3. Tight-wrap scroll (#21 Note #1): -20 lands in verified clean CT air (100x collapse),
    #    while +20 hits an adjacent written wrap (low air_frac, high signal).
    tight_curve = []
    for shift in (-20, -4, -2, -1, 0, 1, 2, 4, 20):
        is_off = abs(shift) >= 20
        if shift == -20:
            amp, ct_val = 0.002, 40.0  # verified clean air gap
        elif shift == 20:
            amp, ct_val = 0.48, 155.0  # adjacent written papyrus wrap!
        else:
            amp = float(0.55 * np.exp(-0.5 * ((shift + 1.0) / 2.0) ** 2))
            ct_val = float(45.0 + 120.0 * np.exp(-0.5 * ((shift + 1.0) / 3.0) ** 2))
        ct_mid = np.full((h, w), ct_val, dtype=np.float32)
        fwd = {
            "unet": np.full((h, w), amp + 0.02, dtype=np.float32),
            "hecate": np.full((h, w), amp * 0.95 + 0.02, dtype=np.float32),
        }
        opp = {
            "unet": np.full((h, w), 0.03, dtype=np.float32),
            "hecate": np.full((h, w), 0.03, dtype=np.float32),
        }
        tight_curve.append(
            dv.summarize_depth_point(
                shift, is_off, ct_mid=ct_mid, valid_mask=valid, papyrus_mask=papyrus, face_maps=fwd, opp_maps=opp
            )
        )
    res_tight = dv.analyze_depth_response(tight_curve)
    assert res_tight["verified_air_off_sheet_shifts"] == [-20]
    assert res_tight["adjacent_wrap_off_sheet_shifts"] == [20]
    assert res_tight["on_to_off_sheet_ratio"] < 3.0
    assert res_tight["on_to_off_sheet_air_ratio"] > 100.0
    assert res_tight["checks"]["collapses_off_sheet_air"] is True
    assert res_tight["checks"]["collapses_off_sheet"] is True
    assert res_tight["depth_control_passed"] is True
    tight_plot = dv.save_depth_curve_plot(tmp_path / "tight_curve.png", tight_curve, res_tight)
    assert tight_plot.is_file()

    # 4. If verified clean air DOES NOT collapse (model fires falsely in air), still FAILS!
    air_fp_curve = [dict(p) for p in tight_curve]
    for p in air_fp_curve:
        if p["shift_vox"] == -20:
            p["directional_mean_fwd"] = 0.45
    res_air_fp = dv.analyze_depth_response(air_fp_curve)
    assert res_air_fp["verified_air_off_sheet_shifts"] == [-20]
    assert res_air_fp["checks"]["collapses_off_sheet_air"] is False
    assert res_air_fp["depth_control_passed"] is False


def test_orthogonal_ct_cross_sections_and_proof_png(tmp_path: Path):
    offsets = [float(i - 31.5) for i in range(64)]  # -31.5 .. +31.5
    d, h, w = 64, 160, 180
    stack = np.full((d, h, w), 38, dtype=np.uint8)
    # Physical papyrus sheet centered at offset -1.5 (index 30), ~6 vox thick
    for zi, off in enumerate(offsets):
        if abs(off - (-1.5)) <= 3.0:
            stack[zi] = 175
    cons = np.zeros((h, w), dtype=np.float32)
    cons[60:84, 110:134] = 0.85
    valid = np.ones((h, w), dtype=bool)

    peaks = dv.find_peak_ink_locations(cons, valid, num_peaks=2, min_separation_px=40)
    assert len(peaks) >= 1
    assert 58 <= peaks[0]["row"] <= 86 and 108 <= peaks[0]["col"] <= 136

    sec = dv.extract_orthogonal_cross_sections(
        stack, offsets, peak_row=peaks[0]["row"], peak_col=peaks[0]["col"], consensus_hw=cons, papyrus_mask=valid
    )
    assert sec["u_section"].shape == (d, w)
    assert sec["v_section"].shape == (d, h)
    assert abs(sec["sheet_ridge_vox"] - (-1.5)) <= 3.0
    assert len(sec["air_gap_offsets_vox"]) >= 40

    proof_png = dv.save_cross_section_proof(
        tmp_path / "cross_section.png", sec, peak_shift_vox=-1.0, off_sheet_shifts=(-20, 20), target_width=512
    )
    assert proof_png.is_file()
    im = Image.open(proof_png)
    assert im.size[0] == 512 and im.mode == "RGB"


def test_multimodel_summary_and_blinded_review_pack_zero_leakage(tmp_path: Path):
    h, w = 128, 128
    valid = np.ones((h, w), dtype=bool)
    valid[:10, :] = False  # non-trivial mask silhouette
    ct = np.full((h, w), 155, dtype=np.uint8)

    rng = np.random.default_rng(123)
    signal = np.zeros((h, w), dtype=np.float32)
    signal[32:96, 40:52] = 0.85
    signal[32:44, 40:88] = 0.85

    fwd = {
        m: np.clip(signal + rng.normal(0, 0.03, (h, w)).astype(np.float32), 0.0, 1.0)
        for m in dv.ALL_VERIFICATION_MODELS
    }
    opp = {m: np.full((h, w), 0.05, dtype=np.float32) for m in dv.ALL_VERIFICATION_MODELS}
    off = {m: np.full((h, w), 0.02, dtype=np.float32) for m in dv.ALL_VERIFICATION_MODELS}

    mm = dv.compute_multimodel_summary(fwd, opp, off, valid, pixel_size_um=9.362)
    assert set(mm["families_present"]) == {"hecate", "studio", "unet", "v8in"}
    assert mm["pairwise_corr_forward"]["argus_v3"]["studio_softloss_20261023"] > 0.90
    assert mm["consensus"]["directional_forward"]["mean"] > mm["consensus"]["directional_opposite"]["mean"] * 5

    sheet = dv.save_multimodel_contact_sheet(
        tmp_path / "contact.png",
        ct_mid=ct,
        valid=valid,
        fwd_models=fwd,
        consensus_fwd=mm["arrays"]["consensus_fwd"]["directional"],
        consensus_opp=mm["arrays"]["consensus_opp"]["directional"],
        consensus_off=mm["arrays"]["consensus_off"]["geom_consensus"],
        pixel_size_um=9.362,
        panel_px=128,
    )
    assert sheet.is_file() and sheet.stat().st_size > 1000

    # Build blinded review pack and verify zero leakage + identical mask silhouette + tamper checks
    panels = [
        {"condition": "real_peak_face", "model_or_ensemble": "consensus", "prob_map": mm["arrays"]["consensus_fwd"]["directional"]},
        {"condition": "reversed_face", "model_or_ensemble": "consensus", "prob_map": mm["arrays"]["consensus_opp"]["directional"]},
        {"condition": "off_sheet_decoy", "model_or_ensemble": "consensus", "prob_map": mm["arrays"]["consensus_off"]["geom_consensus"]},
    ]
    pack1 = dv.build_blinded_review_pack(
        tmp_path / "pack1", panels=panels, shown_mask=valid, pixel_size_um=9.362, panel_px=128
    )
    dv.build_blinded_review_pack(
        tmp_path / "pack2", panels=panels, shown_mask=valid, pixel_size_um=9.362, panel_px=128
    )
    check = dv.verify_blinded_review_pack(
        Path(pack1["bundle_zip"]),
        key_path=Path(pack1["key_path"]),
        commitment_path=Path(pack1["commitment_path"]),
    )
    assert check["ok"] and check["panel_count"] == 3 and check["panel_size"] == [128, 128]

    # Unseeded packs must generate distinct unpredictable IDs
    m1 = json.loads((tmp_path / "pack1" / "blinded_review" / "manifest.json").read_text())
    m2 = json.loads((tmp_path / "pack2" / "blinded_review" / "manifest.json").read_text())
    assert {p["panel_id"] for p in m1["panels"]} != {p["panel_id"] for p in m2["panels"]}

    # Every blinded panel has exact background gray (64) on masked top rows
    for entry in m1["panels"]:
        arr = np.asarray(Image.open(tmp_path / "pack1" / "blinded_review" / entry["file"]))
        assert (arr[:10, :] == 64).all()

    # Tampering blind_key.json must trip commitment verification
    key_p = Path(pack1["key_path"])
    key_p.write_text(key_p.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="key_sha256 mismatch"):
        dv.verify_blinded_review_pack(
            Path(pack1["bundle_zip"]),
            key_path=key_p,
            commitment_path=Path(pack1["commitment_path"]),
        )


def test_colab_deep_verify_dry_run_without_torch(
    verify_runner: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    mesh_dir = _make_synthetic_tifxyz(tmp_path / "piece-0001")
    code = verify_runner.main(
        [
            "--scroll",
            "PHerc0846A",
            "--track",
            "first_letters",
            "--tifxyz-dir",
            str(mesh_dir),
            "--face",
            "+n",
            "--roi",
            "0,200,0,220",
            "--tta",
            "4",
            "--dry-run",
        ]
    )
    assert code == 0
    assert "torch" not in sys.modules
    plan = json.loads(capsys.readouterr().out)
    assert plan["prize_validated"] is True
    assert plan["target"]["volume_id"] == "20250728152254"
    assert plan["target_box"]["side_px"] == 2136
    assert plan["tifxyz"]["exists"] is True and len(plan["tifxyz"]["content_sha256"]) == 64
    assert plan["roi"] == [0, 200, 0, 220]
    assert plan["depth_plan"]["on_sheet_shifts"] == list(dv.DEFAULT_ON_SHEET_SHIFTS)
    assert plan["depth_plan"]["off_sheet_shifts"] == list(dv.DEFAULT_OFF_SHEET_SHIFTS)
    assert plan["depth_plan"]["total_layers_sampled"] == 64
    assert plan["prefetch_workers"] == 16
    assert len(plan["models"]) == 6 and len(plan["families"]) == 4

    # --no-studio drops studio_softloss_20261023 cleanly to the core 5 MIT models
    code2 = verify_runner.main(
        [
            "--scroll",
            "PHerc0175A",
            "--tifxyz-dir",
            str(tmp_path / "not_downloaded_yet"),
            "--face",
            "-n",
            "--no-studio",
            "--tta",
            "8",
            "--prefetch-workers",
            "12",
            "--dry-run",
        ]
    )
    assert code2 == 0
    plan2 = json.loads(capsys.readouterr().out)
    assert plan2["models"] == list(dv.CORE_FIVE_MODELS)
    assert plan2["prefetch_workers"] == 12
    assert plan2["target_box"]["side_px"] == 2315
    assert plan2["tifxyz"]["exists"] is False
    assert "torch" not in sys.modules

    with pytest.raises(ValueError, match="--prefetch-workers"):
        verify_runner.main(
            [
                "--scroll",
                "PHerc0846A",
                "--tifxyz-dir",
                str(mesh_dir),
                "--face",
                "+n",
                "--prefetch-workers",
                "0",
                "--dry-run",
            ]
        )

    # Non-prize / claimed First Letters scroll is hard-blocked
    with pytest.raises(ValueError):
        verify_runner.main(
            [
                "--scroll",
                "PHerc0343",
                "--track",
                "first_letters",
                "--tifxyz-dir",
                str(mesh_dir),
                "--face",
                "+n",
                "--dry-run",
            ]
        )


def test_codex_bug_a_flat_signal_and_missing_air_counterexamples_rejected():
    """Exact Codex adversarial counterexamples (ASSESSMENT.md / checks.json) must NEVER pass."""
    solid = np.ones((32, 32), dtype=bool)
    on, off = dv.DEFAULT_ON_SHEET_SHIFTS, dv.DEFAULT_OFF_SHEET_SHIFTS

    def _run_null(air_measured: bool) -> dict:
        curve = []
        for dz in sorted((*on, *off)):
            is_air = dz in off
            fwd_val, rev_val = (0.30, 0.30) if is_air else (0.50, 0.49)
            f = {k: np.full(solid.shape, fwd_val, np.float32) for k in ("a", "b")}
            r = {k: np.full(solid.shape, rev_val, np.float32) for k in ("a", "b")}
            curve.append(
                dv.summarize_depth_point(
                    dz,
                    is_air,
                    ct_mid=np.full(solid.shape, 38 if is_air else 138, np.uint8),
                    valid_mask=solid if (air_measured or not is_air) else ~solid,
                    papyrus_mask=solid,
                    face_maps=f,
                    opp_maps=r,
                )
            )
        return dv.analyze_depth_response(curve)

    # Counterexample 1: depth_null_with_measured_air (0.50 fwd vs 0.49 rev constant featureless map)
    res_measured = _run_null(air_measured=True)
    assert res_measured["depth_control_passed"] is False
    assert res_measured["checks"]["has_stroke_signal"] is False
    assert res_measured["checks"]["raw_face_contrast_ok"] is False
    assert res_measured["checks"]["sharp_surface_peak"] is False

    # Counterexample 2: depth_null_with_missing_air (0 measured pixels at both off-sheet shifts)
    res_missing = _run_null(air_measured=False)
    assert res_missing["depth_control_passed"] is False
    assert res_missing["checks"]["has_measured_off_sheet_control"] is False
    assert res_missing["checks"]["collapses_off_sheet"] is False
    assert res_missing["on_to_off_sheet_ratio"] is None
    assert res_missing["effective_on_to_off_sheet_ratio"] is None

    # Counterexample 3: strong interior on-sheet stroke STILL fails if off-sheet has < min_control_px!
    h, w = 64, 64
    valid = np.ones((h, w), dtype=bool)
    unmeasured_curve = []
    for shift in (-20, -6, -4, -2, -1, 0, 1, 2, 4, 6, 20):
        is_off = abs(shift) >= 20
        amp = float(0.70 * np.exp(-0.5 * ((shift + 1.0) / 2.0) ** 2))
        off_mask = np.zeros((h, w), dtype=bool)
        off_mask[:10, :10] = True  # only 100 px < 1000 min_control_px
        unmeasured_curve.append(
            dv.summarize_depth_point(
                shift,
                is_off,
                ct_mid=np.full((h, w), 38 if is_off else 155, np.uint8),
                valid_mask=off_mask if is_off else valid,
                papyrus_mask=valid,
                face_maps={"unet": np.full((h, w), amp, np.float32)},
                opp_maps={"unet": np.full((h, w), 0.03, np.float32)},
            )
        )
    res_sparse_off = dv.analyze_depth_response(unmeasured_curve)
    assert res_sparse_off["checks"]["has_measured_off_sheet_control"] is False
    assert res_sparse_off["checks"]["collapses_off_sheet"] is False
    assert res_sparse_off["depth_control_passed"] is False


def test_codex_bug_b_wrong_scroll_mesh_custody_binding_and_external_controls(
    verify_runner: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Exact Codex wrong-scroll dry-run counterexample (PHerc0846A mesh under --scroll PHerc0175A)."""
    pdir = _make_synthetic_tifxyz(tmp_path / "piece-9000028", gh=12, gw=14, stride=20)
    meta_path = pdir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({"sample": "PHerc0846A", "scan": "20250728152254", "voxel_um": 9.362, "source": 28})
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    mesh_sha = tifxyz.load_verified(pdir, tifxyz.folder_sha256(pdir)).content_sha256

    # 1. Passing PHerc0846A mesh under --scroll PHerc0175A MUST hard-fail before CT reads!
    with pytest.raises(ValueError, match="Mesh scroll mismatch"):
        verify_runner.main(
            [
                "--scroll",
                "PHerc0175A",
                "--track",
                "first_letters",
                "--tifxyz-dir",
                str(pdir),
                "--face",
                "+n",
                "--roi",
                "0,128,0,128",
                "--dry-run",
            ]
        )

    # 2. Matching scroll with wrong scan/volume_id MUST hard-fail!
    bad_vol_dir = _make_synthetic_tifxyz(tmp_path / "piece-badvol")
    bm = json.loads((bad_vol_dir / "meta.json").read_text(encoding="utf-8"))
    bm.update({"sample": "PHerc0846A", "scan": "99999999999999", "voxel_um": 9.362})
    (bad_vol_dir / "meta.json").write_text(json.dumps(bm), encoding="utf-8")
    with pytest.raises(ValueError, match="Mesh volume/scan mismatch"):
        verify_runner.main(
            ["--scroll", "PHerc0846A", "--tifxyz-dir", str(bad_vol_dir), "--face", "+n", "--dry-run"]
        )

    # 3. --require-locked-roi refuses auto-centering when no --roi or --hunt-summary is given
    with pytest.raises(ValueError, match="--require-locked-roi"):
        verify_runner.main(
            [
                "--scroll",
                "PHerc0846A",
                "--tifxyz-dir",
                str(pdir),
                "--face",
                "+n",
                "--require-locked-roi",
                "--dry-run",
            ]
        )

    # 4. --expected-mesh-sha256 mismatch is hard-rejected
    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        verify_runner.main(
            [
                "--scroll",
                "PHerc0846A",
                "--tifxyz-dir",
                str(pdir),
                "--face",
                "+n",
                "--expected-mesh-sha256",
                "0" * 64,
                "--dry-run",
            ]
        )

    # 5. Strict --hunt-summary custody binding locks ROI & validates mesh SHA-256 + external controls
    hunt_summary = tmp_path / "summary.json"
    hunt_summary.write_text(
        json.dumps(
            {
                "run_id": "hunt1-test",
                "target": {"sample_id": "PHerc0846A", "volume_id": "20250728152254"},
                "normal_convention": "col_cross_row",
                "pixel_convention": "node",
                "top_candidates": [
                    {
                        "candidate_id": "u1_piece-9000028_+n_dz0_1cm2_y20_x40",
                        "piece": "piece-9000028",
                        "face": "+n@dz+0",
                        "y0": 20,
                        "x0": 40,
                        "size_px": 128,
                        "mesh_content_sha256": mesh_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    pos_panel = tmp_path / "known_pos.png"
    blank_panel = tmp_path / "blank_papyrus.npy"
    Image.fromarray(np.full((64, 64), 180, dtype=np.uint8), mode="L").save(pos_panel)
    np.save(blank_panel, np.full((64, 64), 0.05, dtype=np.float32))

    code = verify_runner.main(
        [
            "--scroll",
            "PHerc0846A",
            "--tifxyz-dir",
            str(pdir),
            "--face",
            "+n",
            "--hunt-summary",
            str(hunt_summary),
            "--expected-mesh-sha256",
            mesh_sha,
            "--require-locked-roi",
            "--positive-panel",
            str(pos_panel),
            "--blank-paper-panel",
            str(blank_panel),
            "--dry-run",
        ]
    )
    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["roi"] == [20, 148, 40, 168] and plan["roi_locked"] is True
    assert plan["custody_binding"]["mesh_sha256_checked"] is True
    assert plan["tifxyz"]["provenance"]["mesh_sample"] == "PHerc0846A"
    assert len(plan["external_blind_controls"]["positive_panels"]) == 1
    assert len(plan["external_blind_controls"]["blank_paper_panels"]) == 1

    # Conflicting --roi against --hunt-summary is hard-rejected
    with pytest.raises(ValueError, match="disagrees with hunt candidate ROI"):
        verify_runner.main(
            [
                "--scroll",
                "PHerc0846A",
                "--tifxyz-dir",
                str(pdir),
                "--face",
                "+n",
                "--hunt-summary",
                str(hunt_summary),
                "--roi",
                "0,128,0,128",
                "--dry-run",
            ]
        )

    # Colored green-overlay external panel is hard-rejected!
    green_overlay = tmp_path / "bad_overlay.png"
    rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
    rgb[10:20, 10:20] = (0, 255, 0)
    Image.fromarray(rgb, mode="RGB").save(green_overlay)
    with pytest.raises(ValueError, match="color/overlay pixels"):
        dv.load_external_blind_panel(green_overlay)


def test_analyze_depth_response_excludes_unmeasured_on_sheet_edges():
    # Flat signal across measured -4..+4, with unmeasured (valid_px=0) edges at -6/+6 trying
    # to spoof an interior peak and narrow FWHM: must FAIL sharp_surface_peak!
    curve = [
        {"shift_vox": -20, "is_off_sheet": True, "valid_px": 5000, "directional_mean_fwd": 0.01, "directional_mean_opp": 0.01, "geom_mean_fwd": 0.05, "geom_mean_opp": 0.05, "directional_frac_ge_030_fwd": 0.0},
        {"shift_vox": -6, "is_off_sheet": False, "valid_px": 0, "directional_mean_fwd": 0.0, "directional_mean_opp": 0.0, "geom_mean_fwd": 0.0, "geom_mean_opp": 0.0, "directional_frac_ge_030_fwd": 0.0},
        {"shift_vox": -4, "is_off_sheet": False, "valid_px": 5000, "directional_mean_fwd": 0.30, "directional_mean_opp": 0.03, "geom_mean_fwd": 0.55, "geom_mean_opp": 0.12, "directional_frac_ge_030_fwd": 0.04},
        {"shift_vox": 0, "is_off_sheet": False, "valid_px": 5000, "directional_mean_fwd": 0.30, "directional_mean_opp": 0.03, "geom_mean_fwd": 0.55, "geom_mean_opp": 0.12, "directional_frac_ge_030_fwd": 0.04},
        {"shift_vox": 4, "is_off_sheet": False, "valid_px": 5000, "directional_mean_fwd": 0.30, "directional_mean_opp": 0.03, "geom_mean_fwd": 0.55, "geom_mean_opp": 0.12, "directional_frac_ge_030_fwd": 0.04},
        {"shift_vox": 6, "is_off_sheet": False, "valid_px": 0, "directional_mean_fwd": 0.0, "directional_mean_opp": 0.0, "geom_mean_fwd": 0.0, "geom_mean_opp": 0.0, "directional_frac_ge_030_fwd": 0.0},
        {"shift_vox": 20, "is_off_sheet": True, "valid_px": 5000, "directional_mean_fwd": 0.01, "directional_mean_opp": 0.01, "geom_mean_fwd": 0.05, "geom_mean_opp": 0.05, "directional_frac_ge_030_fwd": 0.0},
    ]
    out = dv.analyze_depth_response(curve)
    assert out["checks"]["sharp_surface_peak"] is False
    assert out["depth_control_passed"] is False


def test_validate_hunt_handoff_does_not_widen_sha_from_sibling_inventory(tmp_path: Path):
    run_dir = tmp_path / "hunt_run"
    real_sha = "a" * 64
    other_sha = "b" * 64
    inv_dir = run_dir / "unit_b" / "meshes"
    inv_dir.mkdir(parents=True)

    # Sibling inventory advertises other_sha for the same piece name!
    (inv_dir / "inventory.json").write_text(
        json.dumps([{"piece": "piece-0001", "content_sha256": other_sha}]),
        encoding="utf-8",
    )
    target = {"sample_id": "PHerc0846A", "volume_id": "20250728152254"}
    summary_path = run_dir / "hunt_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "run_id": "hunt1-test",
                "target": target,
                "normal_convention": "col_cross_row",
                "pixel_convention": "node",
                "top_candidates": [
                    {
                        "candidate_id": "unit_a_piece-0001_+n_y100_x100",
                        "unit": "unit_a",
                        "piece": "piece-0001",
                        "face": "+n@dz0",
                        "y0": 100,
                        "x0": 100,
                        "size_px": 256,
                        "mesh_content_sha256": real_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ok = dv.validate_hunt_handoff(
        summary_path,
        target=target,
        piece_name="piece-0001",
        face="+n",
        mesh_content_sha256=real_sha,
        normal_convention="col_cross_row",
        pixel_convention="node",
        candidate_id="unit_a_piece-0001_+n_y100_x100",
    )
    assert ok["mesh_content_sha256"] == real_sha
    with pytest.raises(ValueError, match="does not match hunt record"):
        dv.validate_hunt_handoff(
            summary_path,
            target=target,
            piece_name="piece-0001",
            face="+n",
            mesh_content_sha256=other_sha,
            normal_convention="col_cross_row",
            pixel_convention="node",
            candidate_id="unit_a_piece-0001_+n_y100_x100",
        )


def test_load_external_blind_panel_handles_dark_uint16_correctly(tmp_path: Path):
    import tifffile

    arr_u16 = np.full((64, 64), 100, dtype=np.uint16)
    dark_tif = tmp_path / "dark_blank_u16.tif"
    tifffile.imwrite(dark_tif, arr_u16)
    loaded_tif = dv.load_external_blind_panel(dark_tif)
    assert loaded_tif.dtype == np.float32
    assert float(loaded_tif.max()) == pytest.approx(100.0 / 65535.0, abs=1e-5)

    dark_png = tmp_path / "dark_blank_u16.png"
    Image.fromarray(arr_u16).save(dark_png)
    loaded_png = dv.load_external_blind_panel(dark_png)
    assert loaded_png.dtype == np.float32
    assert float(loaded_png.max()) == pytest.approx(100.0 / 65535.0, abs=1e-5)
