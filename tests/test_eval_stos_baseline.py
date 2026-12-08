"""Pure non-torch unit tests for `scripts/eval_stos_baseline.py`.

Covers:
1. Lazy torch guard (importing `eval_stos_baseline` never imports `torch`).
2. `HoldoutFirewall` enforcement (refusal on sealed `PHerc0841`, GP-13 top-third,
   and >2.5 mm / >256 vx inference crops; clean pass on non-holdout targets).
3. Missing-weights preflight message pointing to
   `scripts/maintenance/post_chkdsk_offload_and_stos_fetch.ps1` with zero writes.
4. Slab-thickness sweep (`+-1, +-2, +-3, +-4 vx`), cross-section bleed ratios
   (`-28 um` verso, `+48 um` next wrap), `W045_SUPPORT_WARNING` separation, and
   head-to-head `stos` vs Arm T comparison.
5. Jan 10 execution ladder hooks (`--print-ladder`, `IrSupervisionGateSpec`,
   `WiderCropCubicDistillHook`, `build_jan10_execution_ladder`).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab.tifxyz import Tifxyz

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_stos_baseline.py"


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location("eval_stos_baseline", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_stos_baseline"] = mod
    spec.loader.exec_module(mod)
    return mod


def _planar_mesh_and_labels(
    *,
    x_plane: float = 16.0,
    gh: int = 10,
    gw: int = 10,
    stride: float = 4.0,
) -> tuple[Tifxyz, np.ndarray, np.ndarray]:
    """Build a planar Tifxyz at x=x_plane with unit normal (-1, 0, 0) or (+1, 0, 0).

    Here: row increases along +z (`dr = (0, 0, stride)`), col increases along +y
    (`dc = (0, stride, 0)`), so `dr x dc = (-stride^2, 0, 0)` -> unit normal `(-1, 0, 0)`.
    We instead place col along +y and row along -z or col along +z so `dr x dc = (+1, 0, 0)`:
    row -> +y (`dr = (0, stride, 0)`), col -> +z (`dc = (0, 0, stride)`), `dr x dc = (+1, 0, 0)`.
    """
    gi, gj = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    xyz = np.stack([np.full_like(gi, float(x_plane)), gi * stride, gj * stride], axis=0)
    mesh = Tifxyz(
        xyz=xyz,
        valid=np.ones((gh, gw), dtype=bool),
        stride=stride,
        meta={"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride]},
    )
    pix_h, pix_w = mesh.pixel_shape
    ink_2d = np.zeros((pix_h, pix_w), dtype=np.uint8)
    sup_2d = np.ones((pix_h, pix_w), dtype=np.uint8)
    # Crisp 5-px stroke across the center of the patch
    ink_2d[12:17, 10:26] = 255
    ink_2d[17:25, 16:21] = 255
    return mesh, ink_2d, sup_2d


# --------------------------------------------------------------------------
# 1. Lazy torch guard
# --------------------------------------------------------------------------


def test_eval_stos_baseline_import_is_strictly_torch_free() -> None:
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('eval_stos_baseline', {str(SCRIPT_PATH)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['eval_stos_baseline'] = mod; "
        "spec.loader.exec_module(mod); "
        "mod.build_jan10_execution_ladder(); "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# --------------------------------------------------------------------------
# 2. HoldoutFirewall enforcement
# --------------------------------------------------------------------------


def test_firewall_refuses_sealed_0841_gp_top_third_and_oversize_crops() -> None:
    mod = _load_script_module()
    firewall = fw.HoldoutFirewall()

    # Sealed PHerc0841 is refused unconditionally.
    with pytest.raises(fw.HoldoutViolationError, match="SEALED"):
        mod.validate_benchmark_target(
            "PHerc0841", 100, 356, crop_voxels=128, pitch_um=9.362, firewall=firewall
        )

    # Reserved GP-13 top-third slice is refused.
    gp_spec = firewall.gp_volumes["PHerc0211"]
    with pytest.raises(fw.HoldoutViolationError, match="TOP-THIRD RESERVE"):
        mod.validate_benchmark_target(
            "PHerc0211",
            gp_spec.z_holdout_min - 10,
            gp_spec.z_holdout_min + 100,
            crop_voxels=128,
            pitch_um=gp_spec.pitch_um,
            volume_id=gp_spec.listed_volume_id,
            firewall=firewall,
        )

    # Inference crop > 2.5 mm or > 256 vx is refused.
    with pytest.raises(fw.HoldoutViolationError, match="PRIZE CROP LIMIT"):
        mod.validate_benchmark_target(
            "PHerc0139", 1000, 1256, crop_voxels=384, pitch_um=9.362, firewall=firewall
        )
    with pytest.raises(fw.HoldoutViolationError, match="PRIZE CROP LIMIT"):
        mod.validate_benchmark_target(
            "PHerc0139", 1000, 1256, crop_voxels=256, pitch_um=12.0, firewall=firewall
        )

    # All registered non-holdout benchmark targets pass firewall audit.
    for spec in mod.BENCHMARK_TARGETS:
        receipt = mod.validate_benchmark_target(
            spec.scroll,
            spec.origin_zyx[0],
            spec.origin_zyx[0] + spec.shape_zyx[0],
            crop_voxels=min(256, max(spec.shape_zyx)),
            pitch_um=spec.pitch_um,
            volume_id=spec.volume_id,
            firewall=firewall,
        )
        assert receipt["allowed"] is True
        assert receipt["crop_max_mm"] <= 2.5


# --------------------------------------------------------------------------
# 3. Missing-weights preflight message (clean exit, zero writes)
# --------------------------------------------------------------------------


def test_missing_weights_preflight_points_to_fetch_script_and_does_not_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_script_module()
    missing_dir = tmp_path / "absent_stos_dir"

    info = mod.preflight_stos_dir(missing_dir)
    assert info["ready"] is False
    assert mod.DEFAULT_WEIGHTS_FILENAME in info["missing"]
    assert mod.DEFAULT_MODEL_FILENAME in info["missing"]
    assert "scripts/maintenance/post_chkdsk_offload_and_stos_fetch.ps1" in info["message"]
    assert not missing_dir.exists()

    rc = mod.main(["--stos-dir", str(missing_dir)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "post_chkdsk_offload_and_stos_fetch.ps1" in captured.out
    assert "chkdsk D: /f" in captured.out
    assert not missing_dir.exists()


# --------------------------------------------------------------------------
# 4. Slab-thickness sweep, cross-section bleed, w045 separation & Arm T diff
# --------------------------------------------------------------------------


def test_slab_thickness_sweep_and_cross_section_bleed_ratios() -> None:
    mod = _load_script_module()
    pitch_um = 9.362
    mesh, ink_2d, sup_2d = _planar_mesh_and_labels(x_plane=16.0, gh=10, gw=10, stride=4.0)

    # Create a 40x40x40 volume (Z, Y, X) where recto sits at x=16, verso (-28 um ~= -3 vx) at x=13,
    # and next wrap (+48 um ~= +5 vx) at x=21.
    clean_vol = np.full((40, 40, 40), 0.02, dtype=np.float32)
    pix_h, pix_w = ink_2d.shape
    ink_zy = ink_2d.T > 0  # mesh has row->y, col->z, so (z, y) aligns with ink_2d.T
    clean_vol[:pix_w, :pix_h, 16] = np.where(ink_zy, 0.92, 0.03)
    ct_vol = np.full((40, 40, 40), 120.0, dtype=np.float32)
    ct_vol[:, :, :6] = 15.0  # dark air band

    sweep = mod.run_slab_thickness_sweep(
        clean_vol, (0, 0, 0), mesh, ink_2d, sup_2d, pitch_um=pitch_um
    )
    assert sweep["half_widths_vx"] == [1, 2, 3, 4]
    assert set(sweep["by_half_width"]) == {"pm1vx", "pm2vx", "pm3vx", "pm4vx"}
    assert sweep["recommended_half_width_vx"] in (1, 2, 3, 4)
    pm1 = sweep["by_half_width"]["pm1vx"]
    assert pm1["weighted_ap"] > 0.95
    assert pm1["ap_lift_over_constant"] > 0.70
    assert pm1["centerline_roc_auc"] > 0.95
    assert pm1["centerline_ap"] > 0.90
    assert set(pm1["equal_fpr_recall"]) == {
        "recall_at_fpr_1pct",
        "recall_at_fpr_2pct",
        "recall_at_fpr_4pct",
        "recall_at_fpr_8pct",
    }

    bleed_clean = mod.compute_cross_section_bleed(
        clean_vol, (0, 0, 0), mesh, ink_2d, sup_2d, pitch_um=pitch_um, recto_sign=1, ct_zyx=ct_vol
    )
    assert bleed_clean["verso_bleed_ratio"] < 0.25
    assert bleed_clean["wrap_bleed_ratio"] < 0.25
    assert bleed_clean["recto_minus_verso_mean"] > 0.05
    assert bleed_clean["recto_minus_wrap_mean"] > 0.05

    # Now inject heavy bleed at -28 um (x=13) and +48 um (x=21) and confirm ratios spike.
    leaky_vol = clean_vol.copy()
    leaky_vol[:pix_w, :pix_h, 13] = np.where(ink_zy, 0.88, 0.03)
    leaky_vol[:pix_w, :pix_h, 21] = np.where(ink_zy, 0.85, 0.03)
    bleed_leaky = mod.compute_cross_section_bleed(
        leaky_vol, (0, 0, 0), mesh, ink_2d, sup_2d, pitch_um=pitch_um, recto_sign=1
    )
    assert bleed_leaky["verso_bleed_ratio"] > 0.85
    assert bleed_leaky["wrap_bleed_ratio"] > 0.80
    assert bleed_leaky["verso_ink_bleed_ratio"] > 0.85
    assert bleed_leaky["wrap_ink_bleed_ratio"] > 0.80

    # Verify w045 separation and head-to-head comparison against Arm T.
    res_0846b = mod.evaluate_prediction_on_target(
        clean_vol, (0, 0, 0), mesh, ink_2d, sup_2d, target_id="PHerc0846B_apanta", pitch_um=pitch_um
    )
    res_w040 = mod.evaluate_prediction_on_target(
        clean_vol, (0, 0, 0), mesh, ink_2d, sup_2d, target_id="PHerc0139-w040", pitch_um=pitch_um
    )
    res_w045 = mod.evaluate_prediction_on_target(
        leaky_vol, (0, 0, 0), mesh, ink_2d, sup_2d, target_id="PHerc0139-w045", pitch_um=pitch_um
    )
    assert res_w045["support_warning"] == mod.W045_SUPPORT_WARNING

    buckets_stos = mod.aggregate_benchmark_buckets(
        {"PHerc0846B_apanta": res_0846b, "PHerc0139-w040": res_w040, "PHerc0139-w045": res_w045}
    )
    assert buckets_stos["known_answer"]["targets"] == ["PHerc0846B_apanta"]
    assert buckets_stos["eval_clean"]["targets"] == ["PHerc0139-w040"]
    assert buckets_stos["eval_w045_diagnostic"]["targets"] == ["PHerc0139-w045"]
    assert buckets_stos["eval_w045_diagnostic"]["support_warning"] == mod.W045_SUPPORT_WARNING

    # Compare against an Arm T baseline with lower bleed suppression.
    res_arm_t_w040 = mod.evaluate_prediction_on_target(
        leaky_vol, (0, 0, 0), mesh, ink_2d, sup_2d, target_id="PHerc0139-w040", pitch_um=pitch_um
    )
    buckets_arm_t = mod.aggregate_benchmark_buckets(
        {"PHerc0846B_apanta": res_0846b, "PHerc0139-w040": res_arm_t_w040}
    )
    diff = mod.compare_stos_vs_arm_t(buckets_stos, buckets_arm_t)
    assert diff["eval_clean"]["delta_mean_verso_bleed_ratio"] < -0.5
    assert diff["eval_clean"]["delta_mean_wrap_bleed_ratio"] < -0.5


# --------------------------------------------------------------------------
# 5. Jan 10 execution ladder hooks & in-crop CDF match
# --------------------------------------------------------------------------


def test_jan10_execution_ladder_hooks_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_script_module()

    rc = mod.main(["--print-ladder"])
    assert rc == 0
    ladder = json.loads(capsys.readouterr().out)
    assert ladder["prize_deadline"].startswith("2027-01-10")
    assert len(ladder["stages"]) == 4

    # Gated Test 1: Frag1 Optical-IR + stos sparse scribble CATEGORY_SHARES (<= 12 CU)
    ir_gate = mod.IrSupervisionGateSpec()
    assert ir_gate.max_cu_budget <= 12.0
    assert ir_gate.ir_source_scroll == "Frag1"
    assert ir_gate.papyrus_threshold == pytest.approx(0.25)
    assert ir_gate.category_shares == {
        "ink": 0.50,
        "no_ink": 0.30,
        "verso": 0.10,
        "verso_fibre": 0.05,
        "air": 0.05,
    }
    balanced_sub = ir_gate.compute_balanced_shares(["ink", "no_ink", "verso"])
    assert balanced_sub["ink"] == pytest.approx(0.50)
    assert balanced_sub["no_ink"] == pytest.approx(0.375)
    assert balanced_sub["verso"] == pytest.approx(0.125)
    assert balanced_sub["air"] == 0.0

    assert (
        ir_gate.evaluate_gate(
            {
                "cu_spent": 10.5,
                "ap_lift_over_constant": 0.11,
                "centerline_roc_auc": 0.72,
                "verso_bleed_ratio": 0.30,
                "wrap_bleed_ratio": 0.20,
            }
        )["decision"]
        == "PASS"
    )
    killed = ir_gate.evaluate_gate(
        {
            "cu_spent": 14.0,
            "ap_lift_over_constant": 0.01,
            "centerline_roc_auc": 0.52,
            "verso_bleed_ratio": 0.80,
            "wrap_bleed_ratio": 0.75,
        }
    )
    assert killed["decision"] == "KILL" and len(killed["reasons"]) == 5
    with pytest.raises(ValueError, match="CU budget"):
        mod.IrSupervisionGateSpec(max_cu_budget=15.0)

    # Gated Test 2: training-only 384 px teacher -> inference-legal <= 256 px / <= 2.5 mm student
    hook = mod.WiderCropCubicDistillHook()
    val = hook.validate()
    assert val["valid"] is True
    assert val["teacher_crop_px_train_only"] == 384
    assert val["teacher_crop_mm_train_only"] > 2.5
    assert val["student_crop_px_inference"] == 256
    assert val["student_crop_mm_inference"] <= 2.5
    with pytest.raises(fw.HoldoutViolationError, match="PRIZE CROP LIMIT"):
        hook.assert_inference_crop_legal(hook.teacher_crop_px)

    # In-crop CDF matching preserves zero air mask and stays within [0, 255].
    rng = np.random.default_rng(11)
    crop = rng.integers(50, 150, size=(16, 16, 16), dtype=np.uint8)
    crop[:4] = 0
    matched = mod.cdf_match_in_crop(crop)
    assert (matched[:4] == 0.0).all()
    assert matched[4:].min() >= 0.0 and matched[4:].max() <= 255.0


# --------------------------------------------------------------------------
# 6. Cached-eval CLI flags (`--run-cached-eval`, `--roi-side`, `--up4-step-vx`)
# --------------------------------------------------------------------------


def test_cached_eval_cli_flags_validation_and_step_defaults(tmp_path: Path) -> None:
    mod = _load_script_module()
    parser = mod.build_parser()

    # Default parser preserves backward-compatible non-cached mode.
    args_default = parser.parse_args([])
    assert args_default.run_cached_eval is False
    assert args_default.roi_side == 96
    assert args_default.up4_step_vx is None
    assert mod.resolve_up4_step_vx(args_default.up4_step_vx, run_cached_eval=False) is None

    # --run-cached-eval defaults --up4-step-vx to 31 (non-overlapping CPU stride).
    args_cached = parser.parse_args(["--run-cached-eval"])
    assert args_cached.run_cached_eval is True
    assert args_cached.roi_side == 96
    assert mod.resolve_up4_step_vx(args_cached.up4_step_vx, run_cached_eval=True) == 31

    # Explicit --up4-step-vx and --roi-side overrides parse and validate cleanly.
    args_override = parser.parse_args(
        ["--run-cached-eval", "--roi-side", "128", "--up4-step-vx", "16"]
    )
    assert args_override.roi_side == 128
    assert mod.resolve_up4_step_vx(args_override.up4_step_vx, run_cached_eval=True) == 16
    assert mod.validate_roi_side(args_override.roi_side, pitch_um=9.362) == 128

    # Invalid --up4-step-vx or --roi-side (> 256 vx or > 2.5 mm) is refused before any run.
    with pytest.raises(ValueError, match="--up4-step-vx"):
        mod.resolve_up4_step_vx(0, run_cached_eval=True)
    with pytest.raises(ValueError, match="--roi-side"):
        mod.validate_roi_side(0, pitch_um=9.362)
    with pytest.raises(fw.HoldoutViolationError, match="PRIZE CROP LIMIT"):
        mod.validate_roi_side(300, pitch_um=9.362)
    with pytest.raises(fw.HoldoutViolationError, match="PRIZE CROP LIMIT"):
        mod.main(["--run-cached-eval", "--roi-side", "320", "--stos-dir", str(tmp_path / "missing")])

    # Missing weights under --run-cached-eval still exits cleanly with preflight message (zero writes).
    missing_dir = tmp_path / "absent_stos_cached"
    rc = mod.main(["--run-cached-eval", "--roi-side", "96", "--stos-dir", str(missing_dir)])
    assert rc == 0
    assert not missing_dir.exists()
