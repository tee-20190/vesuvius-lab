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


def test_select_reference_mesh_subdir_handles_nested_s3_layout():
    prefix = "vesuvius-challenge-open-data/PHerc0841/segments/20260220213127-w00/mesh"
    live_listing = [
        {"name": f"{prefix}/20260220213127-w00-on-20250821151531-9.366um.tifxyz", "type": "directory"},
        {"name": f"{prefix}/20260220213127-w00-on-20260319124803-2.403um-t2.tifxyz", "type": "directory"},
        {"name": f"{prefix}/20260220213127-w00-on-20260319124803-2.403um.tifxyz", "type": "directory"},
        {"name": f"{prefix}/intermediate", "type": "directory"},
    ]
    chosen = reval.select_reference_mesh_subdir(live_listing, "20250821151531")
    assert chosen == f"{prefix}/20260220213127-w00-on-20250821151531-9.366um.tifxyz"
    with pytest.raises(ValueError, match="No reference .tifxyz"):
        reval.select_reference_mesh_subdir(live_listing, "99999999999999")
    with pytest.raises(ValueError, match="Ambiguous reference .tifxyz"):
        reval.select_reference_mesh_subdir(live_listing, "20260319124803")


def test_require_zarr_v3_preflight_guard(retrieval_runner: ModuleType, monkeypatch: pytest.MonkeyPatch):
    fake_v2 = ModuleType("zarr")
    fake_v2.__version__ = "2.18.3"
    monkeypatch.setitem(sys.modules, "zarr", fake_v2)
    with pytest.raises(SystemExit, match="zarr >= 3"):
        retrieval_runner._require_zarr_v3()

    fake_v3 = ModuleType("zarr")
    fake_v3.__version__ = "3.1.5"
    monkeypatch.setitem(sys.modules, "zarr", fake_v3)
    assert retrieval_runner._require_zarr_v3() == "3.1.5"


def test_geometric_normal_alignment_and_dual_face_pixel_metrics():
    from vesuvius_lab import tifxyz

    ref_mesh = plane_mesh(16, 16, 16.0, origin=(120.0, 20.0, 30.0))
    ref_h, ref_w = ref_mesh.pixel_shape
    supervision = np.ones((ref_h, ref_w), dtype=bool)
    ink = np.zeros((ref_h, ref_w), dtype=bool)
    ink[20:100, 20:100] = True
    ref_gt = reval.ReferenceSegmentGT("seg-demo", ref_mesh, ink, supervision)

    # Piece 1: aligned with reference normal (+n)
    p_same = plane_mesh(16, 16, 16.0, origin=(121.0, 20.0, 30.0))
    # Piece 2: reversed row indexing flips cross-product normal polarity (-n)
    p_flip = tifxyz.Tifxyz(
        xyz=p_same.xyz[:, ::-1, :].copy(),
        valid=p_same.valid[::-1, :].copy(),
        stride=p_same.stride,
        meta=dict(p_same.meta),
    )

    gt_same = reval.project_piece_to_reference_segments(
        p_same, [ref_gt], normal_convention="col_cross_row", max_distance_vox=8.0
    )
    gt_flip = reval.project_piece_to_reference_segments(
        p_flip, [ref_gt], normal_convention="col_cross_row", max_distance_vox=8.0
    )
    assert gt_same["normal_alignment_cosine"] > 0.99 and gt_same["aligned_face"] == "+n"
    assert gt_flip["normal_alignment_cosine"] < -0.99 and gt_flip["aligned_face"] == "-n"

    # Model predicts cleanly ONLY on the true writing face (+n on p_same, -n on p_flip)
    good_same = np.where(gt_same["ink"], 0.90, 0.10).astype(np.float32)
    bad_same = np.where(gt_same["ink"], 0.15, 0.45).astype(np.float32)
    good_flip = np.where(gt_flip["ink"], 0.90, 0.10).astype(np.float32)
    bad_flip = np.where(gt_flip["ink"], 0.15, 0.45).astype(np.float32)
    sup = np.ones((ref_h, ref_w), dtype=bool)
    air_low = np.full((32, 32), 0.04, dtype=np.float32)
    air_sup = np.ones((32, 32), dtype=bool)

    cache = {
        "p_same": {
            "model_fwd": {"argus_v3": good_same},
            "model_rev": {"argus_v3": bad_same},
            "model_supports_fwd": {"argus_v3": sup},
            "model_supports_rev": {"argus_v3": sup},
            "air_model_fwd": {"argus_v3": air_low},
            "air_model_rev": {"argus_v3": air_low},
            "air_supports_fwd": {"argus_v3": air_sup},
            "air_supports_rev": {"argus_v3": air_sup},
        },
        "p_flip": {
            "model_fwd": {"argus_v3": bad_flip},
            "model_rev": {"argus_v3": good_flip},
            "model_supports_fwd": {"argus_v3": sup},
            "model_supports_rev": {"argus_v3": sup},
            "air_model_fwd": {"argus_v3": air_low},
            "air_model_rev": {"argus_v3": air_low},
            "air_supports_fwd": {"argus_v3": air_sup},
            "air_supports_rev": {"argus_v3": air_sup},
        },
    }
    agg = reval.aggregate_aligned_pixel_metrics(
        ["argus_v3"], cache, {"p_same": gt_same, "p_flip": gt_flip}
    )
    m = agg["argus_v3"]
    assert m["aligned_pieces"] == 2 and m["normal_flipped_pieces"] == 1
    assert m["aligned_forward"]["auc"] == pytest.approx(1.0)
    assert m["aligned_forward"]["recall"] == pytest.approx(1.0)
    assert m["aligned_forward"]["blank_fpr"] == pytest.approx(0.0)
    assert m["aligned_forward"]["air_fpr"] == pytest.approx(0.0)
    assert m["aligned_reverse"]["auc"] < 0.1


def test_select_clean_air_stack_checks_all_24_layers_and_finds_dense_crop():
    valid = np.ones((64, 64), dtype=bool)
    # -20 side has clean air at center slice 12, BUT layer 23 clips an adjacent wrap (160 > 72)!
    neg_stk = np.full((24, 64, 64), 45, dtype=np.uint8)
    neg_stk[23] = 160
    # +20 side has ALL 24 layers <= 55 in a 40x40 box [20:60, 20:60] (1600 clean px)
    pos_stk = np.full((24, 64, 64), 175, dtype=np.uint8)
    pos_stk[:, 20:60, 20:60] = 50

    sel = reval.select_clean_air_stack(
        [(-20, neg_stk, valid), (20, pos_stk, valid)], max_air_ct=72, min_air_px=1000
    )
    assert sel["found"] is True
    assert sel["shift_vox"] == 20
    assert sel["clean_air_px"] == 1600
    assert sel["per_shift_clean_air_px"] == {-20: 0, 20: 1600}

    # Dense air crop finder avoids sparse [0:40, 0:40] and locks onto [20:60, 20:60]
    crop = reval.find_clean_air_crop(
        sel["air_mask"], 40, preferred_y0=0, preferred_x0=0, min_air_px=1000, min_coverage_frac=0.50
    )
    assert crop is not None
    ay, ax, cmask = crop
    assert (ay, ax) == (20, 20) and int(cmask.sum()) == 1600


def test_blind_pack_renders_herculex_holes_as_uniform_background_gray_64(tmp_path: Path):
    import zipfile

    from PIL import Image

    prob = np.full((128, 128), 0.75, dtype=np.float32)
    mask = np.ones((128, 128), dtype=bool)
    mask[:32, :32] = False
    prob[:32, :32] = 0.0  # raw black 0 hole value must render as background_gray=64!

    pack = reval.build_retrieval_blind_pack(
        tmp_path / "hole_pack",
        panels=[
            {
                "condition": "promoted_known_writing",
                "model_or_ensemble": "multi_family_directional_consensus",
                "prob_map": prob,
                "shown_mask": mask,
            }
        ],
        pixel_size_um=9.366,
        panel_px=128,
        seed=11,
    )
    with zipfile.ZipFile(pack["bundle_zip"], "r") as zf:
        png_names = [n for n in zf.namelist() if n.endswith(".png")]
        assert len(png_names) == 1
        with zf.open(png_names[0]) as fh:
            arr = np.asarray(Image.open(fh))
    assert np.all(arr[:32, :32] == 64)
    assert np.all(arr[32:, 32:] > 150)
