"""CPU-only unit tests for the blind known-writing retrieval benchmark harness."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from synthetic import plane_mesh

from vesuvius_lab import retrieval_eval as reval

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
RETRIEVAL_SCRIPT = SCRIPTS_DIR / "colab_blind_retrieval_eval.py"


@pytest.fixture(scope="module")
def retrieval_runner() -> ModuleType:
    added: list[str] = []
    for mod_name, fname in (
        ("colab_blackwell_baseline", "colab_blackwell_baseline.py"),
        ("colab_hunt_scroll", "colab_hunt_scroll.py"),
    ):
        if mod_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS_DIR / fname)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules[mod_name] = mod
            added.append(mod_name)
    try:
        spec = importlib.util.spec_from_file_location("colab_blind_retrieval_eval", RETRIEVAL_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for mod_name in reversed(added):
            sys.modules.pop(mod_name, None)


def test_exposure_classification_and_sealed_holdout_guards():
    # PHerc1447 is hard-blocked unless a verified --freeze-manifest is explicitly supplied
    with pytest.raises(ValueError, match="sealed fresh holdout"):
        reval.guard_sealed_holdout_scroll("PHerc1447")
    assert reval.guard_sealed_holdout_scroll("PHerc0841")["sealed_holdout"] is False

    # On PHerc0841, studio is hard-blocked; Family A/B are zero-exposure while Hecate is exposed
    with pytest.raises(ValueError, match="trained on PHerc0841"):
        reval.classify_model_exposures(["argus_v3", "studio_softloss_20261023"], "PHerc0841")

    exp = reval.classify_model_exposures(
        ["argus_v3", "argus_v3_ik_clean", "ink_8um_v8in", "hecate_9_6um"], "PHerc0841"
    )
    assert exp["zero_exposure_models"] == ["argus_v3", "argus_v3_ik_clean", "ink_8um_v8in"]
    assert exp["exposed_models"] == ["hecate_9_6um"]
    assert exp["zero_exposure_families"] == ["unet", "v8in"]
    assert exp["exposed_families"] == ["hecate"]


def test_sample_stage_a_rejects_is_seeded_reproducible_and_excludes_promoted():
    scores = [{"piece": f"p-{i:03d}", "stage_a_score": float(100 - i)} for i in range(25)]
    promoted = [f"p-{i:03d}" for i in range(5)]
    s1 = reval.sample_stage_a_rejects(scores, promoted, sample_k=6, seed=42)
    s2 = reval.sample_stage_a_rejects(scores, promoted, sample_k=6, seed=42)
    assert s1 == s2
    assert s1["rejected_pool_count"] == 20 and s1["sampled_count"] == 6
    assert s1["sampling_weight"] == pytest.approx(20 / 6, abs=1e-4)
    assert not (set(s1["sampled_pieces"]) & set(promoted))


def test_post_hoc_3d_projection_support_denominators_and_blind_pack(tmp_path: Path):
    # Reference plane at x=120, y in [20..260], z in [30..270] -> 16x16 grid @ stride 16 -> 241x241 px
    ref_mesh = plane_mesh(16, 16, 16.0, origin=(120.0, 20.0, 30.0))
    ref_h, ref_w = ref_mesh.pixel_shape
    supervision = np.ones((ref_h, ref_w), dtype=bool)
    ink = np.zeros((ref_h, ref_w), dtype=bool)
    # Top-left quadrant [20:100, 20:100] has known writing; bottom-right is verified blank papyrus
    ink[20:100, 20:100] = True
    ref_gt = reval.ReferenceSegmentGT("seg-demo", ref_mesh, ink, supervision)

    # Fitted blind piece sits 1.5 voxels off the reference plane (within max_distance_vox=8)
    piece_mesh = plane_mesh(16, 16, 16.0, origin=(121.5, 20.0, 30.0))
    pgt = reval.project_piece_to_reference_segments(piece_mesh, [ref_gt], max_distance_vox=8.0)
    assert pgt["matched_segments"] == ["seg-demo"]
    assert pgt["median_distance_vox"] == pytest.approx(1.5, abs=0.05)
    assert int(pgt["ink"].sum()) > 5000 and int(pgt["blank_paper"].sum()) > 20000

    # Classify known-writing window vs verified blank-papyrus window with partial support mask
    eval_sup = np.ones((ref_h, ref_w), dtype=bool)
    eval_sup[:, -20:] = False  # simulate Hecate edge margin excluded from support
    w_ink = reval.classify_candidate_window(10, 10, 100, piece_gt=pgt, eval_support_mask=eval_sup)
    w_blank = reval.classify_candidate_window(130, 130, 100, piece_gt=pgt, eval_support_mask=eval_sup)
    assert w_ink["category"] == "known_writing" and w_ink["ink_px"] > 5000
    assert w_blank["category"] == "verified_blank_papyrus" and w_blank["ink_px"] == 0
    assert w_blank["evaluated_px"] < w_blank["window_px"]  # support mask strictly respected!

    # Pixel support metrics record exact evaluated denominators (never dropping support mask)
    prob = np.where(pgt["ink"], 0.85, 0.15).astype(np.float32)
    prob[:, -20:] = 0.99  # high false positives OUTSIDE model support must NOT affect metrics!
    air_prob = np.full((64, 64), 0.05, dtype=np.float32)
    air_sup = np.ones((64, 64), dtype=bool)
    pm = reval.compute_pixel_support_metrics(
        prob, eval_sup, ink_mask=pgt["ink"], blank_mask=pgt["blank_paper"],
        air_prob_map=air_prob, air_support_mask=air_sup, threshold=0.50,
    )
    assert pm["auc"] == pytest.approx(1.0)
    assert pm["recall"] == pytest.approx(1.0)
    assert pm["blank_fpr"] == pytest.approx(0.0)
    assert pm["air_fpr"] == pytest.approx(0.0)
    assert pm["evaluated_px"] == int(eval_sup.sum())
    assert pm["evaluated_air_px"] == 64 * 64

    # Summary aggregates Stage A recall, rejected-sample misses, blank/cm^2, and exposure split
    report = reval.summarize_blind_retrieval(
        scroll_id="PHerc0841",
        models=["argus_v3_ik_clean", "ink_8um_v8in", "hecate_9_6um"],
        pixel_size_um=9.366,
        screened_pieces=[
            {"piece": "p1", "source_piece_id": "1", "locked_core_cm2": 2.0, "nominal_readable_cm2": 3.0, "gt_ink_px": 6000, "gt_blank_px": 200000, "has_known_writing": True},
            {"piece": "p2", "source_piece_id": "2", "locked_core_cm2": 2.0, "nominal_readable_cm2": 3.0, "gt_ink_px": 0, "gt_blank_px": 250000, "has_known_writing": False},
            {"piece": "p3", "source_piece_id": "3", "locked_core_cm2": 1.0, "nominal_readable_cm2": 2.0, "gt_ink_px": 3000, "gt_blank_px": 150000, "has_known_writing": True},
        ],
        promoted_piece_names=["p1", "p2"],
        stage_a_windows=[{"piece": "p1", "gt": w_ink}, {"piece": "p2", "gt": w_blank}],
        stage_b_promoted_windows=[{"piece": "p1", "gt": w_ink}, {"piece": "p2", "gt": w_blank}],
        rejected_sample_info={"seed": 42, "rejected_pool_count": 1, "sampled_count": 1, "sampling_weight": 1.0, "sampled_pieces": ["p3"]},
        rejected_sample_windows=[{"piece": "p3", "gt": w_ink}],
        per_model_pixel_metrics={"argus_v3_ik_clean": pm, "hecate_9_6um": pm},
    )
    assert report["stage_a_survival"]["stage_a_piece_recall"] == pytest.approx(0.5)
    assert report["stage_a_rejected_sample_audit"]["known_writing_pieces_found_in_rejected_sample"] == ["p3"]
    assert report["stage_a_rejected_sample_audit"]["estimated_total_missed_known_writing_pieces"] == pytest.approx(1.0)
    assert report["stage_b_retrieval"]["known_writing_windows_promoted"] == 1
    assert report["stage_b_retrieval"]["blank_papyrus_windows_promoted"] == 1
    assert report["stage_b_retrieval"]["blank_promotions_per_cm2_screened_locked_core"] == pytest.approx(0.2)
    assert "argus_v3_ik_clean" in report["pixel_metrics_by_exposure"]["zero_exposure"]
    assert "hecate_9_6um" in report["pixel_metrics_by_exposure"]["exposed"]

    # Unmarked blinded review pack rejects 3-channel overlays & verifies 2D grayscale pack
    pack = reval.build_retrieval_blind_pack(
        tmp_path / "blind_pack",
        panels=[
            {"condition": "promoted_known_writing", "model_or_ensemble": "ens", "prob_map": prob[:128, :128]},
            {"condition": "verified_blank_papyrus", "model_or_ensemble": "ens", "prob_map": prob[100:228, 100:228]},
            {"condition": "measured_air_control", "model_or_ensemble": "ens", "prob_map": air_prob},
        ],
        pixel_size_um=9.366,
        panel_px=128,
        seed=7,
    )
    assert pack["panel_count"] == 3 and Path(pack["bundle_zip"]).is_file()
    with pytest.raises(ValueError, match="unmarked 2D"):
        reval.build_retrieval_blind_pack(
            tmp_path / "bad_pack",
            panels=[{"condition": "bad", "prob_map": np.zeros((64, 64, 3), dtype=np.uint8)}],
            pixel_size_um=9.366,
            panel_px=64,
        )


def test_colab_blind_retrieval_eval_dry_run_without_torch(
    retrieval_runner: ModuleType, capsys: pytest.CaptureFixture[str]
):
    code = retrieval_runner.main(["--scroll", "PHerc0841", "--dry-run"])
    assert code == 0
    assert "torch" not in sys.modules
    plan = json.loads(capsys.readouterr().out)
    assert plan["target"]["sample_id"] == "PHerc0841"
    assert plan["target"]["volume_id"] == "20250821151531"
    assert plan["z_center"] == 15616
    assert plan["blind_contract"]["reference_used_during_unwrapping"] is False
    assert plan["blind_contract"]["post_hoc_gt_projection_only"] is True
    assert len(plan["post_hoc_reference_segments"]) == 3
    assert "ink_8um_v8in" in plan["model_exposure"]["zero_exposure_models"]
    assert "hecate_9_6um" in plan["model_exposure"]["exposed_models"]

    # Studio strictly blocked on PHerc0841
    with pytest.raises(ValueError, match="trained on PHerc0841"):
        retrieval_runner.main(["--scroll", "PHerc0841", "--include-studio", "--dry-run"])

    # Sealed holdout PHerc1447 strictly blocked without --freeze-manifest
    with pytest.raises(ValueError, match="sealed fresh holdout"):
        retrieval_runner.main(["--scroll", "PHerc1447", "--dry-run"])
