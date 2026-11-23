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
    # PHerc1447 is hard-blocked unless a verified target-specific --freeze-manifest & --eval-spec are supplied
    with pytest.raises(ValueError, match="sealed holdout"):
        reval.guard_sealed_holdout_scroll("PHerc1447")
    # Unrelated committed cross_scroll_v2 manifest (zero PHerc1447 refs!) MUST ALSO BE REJECTED!
    with pytest.raises(ValueError, match="zero named reference segments"):
        reval.guard_sealed_holdout_scroll(
            "PHerc1447",
            freeze_manifest_path=REPO_ROOT / "configs/benchmarks/cross_scroll_v2/manifest.json",
        )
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


def _make_synthetic_frozen_spec_and_comparators(
    tmp_path: Path,
    *,
    scroll_id: str = "PHerc0841",
    pin_comparators: bool = True,
) -> tuple[Path, Path]:
    """Create a sealed sibling-FREEZE eval spec and matching tiny synthetic comparator TIFFs."""
    import tifffile

    from vesuvius_lab import deep_verify

    pred_dir = tmp_path / "pred"
    pred_dir.mkdir(parents=True, exist_ok=True)
    files_sha: dict[str, str] = {}
    for seg_short in ("20260220213127", "20260220214732", "20260221022814"):
        for model in ("argus_v3", "argus_v3_ik_clean"):
            fname = f"PHerc0841_{seg_short}_{model}_forward.tif"
            fp = pred_dir / fname
            tifffile.imwrite(fp, np.full((16, 16), 128, dtype=np.uint8))
            files_sha[fname] = deep_verify.sha256_file(fp)

    spec = {
        "spec_id": "pherc0841_u5_test_frozen",
        "target": {
            "scroll_id": scroll_id,
            "volume_id": "20250821151531",
            "pixel_size_um": 9.366,
            "unit": "rows-0055-0067",
            "z_center": 15616,
            "unit_rows": 12,
            "u5_z_range": [14208.0, 17024.0],
        },
        "u5_z_range": [14208.0, 17024.0],
        "protocol": {
            "normal_convention": "col_cross_row",
            "pixel_convention": "node",
            "cohort_sort_order": "locked_core_cm2_desc_then_nominal_desc_then_piece_asc",
            "max_ref_distance_vox": 8.0,
            "max_cell_spread": 4.0,
            "min_piece_area_cm2": 1.0,
            "min_overlap_piece_area_cm2": 0.10,
            "max_screen_pieces": 80,
            "top_k_deep": 10,
            "rejected_sample_k": 10,
            "rejected_seed": 20261123,
            "depth_shifts_vox": [-2, 0, 2],
        },
        "model_exposure_contract": {
            "primary_models": ["argus_v3", "argus_v3_ik_clean", "unet_family_mean"],
        },
        "u5_feasibility_grounding": {
            "segments": [
                {"long_id": "20260220213127-w00", "segment_id": "20260220213127", "native_hw": [4220, 4760]},
                {
                    "long_id": "20260220214732-auto_grown_20260220144552896",
                    "segment_id": "20260220214732",
                    "native_hw": [4640, 4720],
                },
                {
                    "long_id": "20260221022814-auto_grown_20260220174252405",
                    "segment_id": "20260221022814",
                    "native_hw": [3760, 4900],
                },
            ]
        },
        **(
            {"archived_published_predictions": {"files_sha256": files_sha}}
            if pin_comparators
            else {}
        ),
    }
    spec_dir = tmp_path / "frozen_spec"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    freeze = reval.build_eval_spec_freeze(spec_path)
    (spec_dir / "FREEZE.json").write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return spec_path, pred_dir


def test_colab_blind_retrieval_eval_dry_run_and_preflight_binding(
    retrieval_runner: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    spec_path, pred_dir = _make_synthetic_frozen_spec_and_comparators(tmp_path)

    # 1. Valid frozen spec + verified comparators succeeds on dry-run without torch
    code = retrieval_runner.main(
        [
            "--scroll",
            "PHerc0841",
            "--eval-spec",
            str(spec_path),
            "--published-pred-dir",
            str(pred_dir),
            "--dry-run",
        ]
    )
    assert code == 0
    assert "torch" not in sys.modules
    plan = json.loads(capsys.readouterr().out)
    assert plan["target"]["sample_id"] == "PHerc0841"
    assert plan["target"]["volume_id"] == "20250821151531"
    assert plan["z_center"] == 15616
    assert plan["u5_z_range"] == [14208.0, 17024.0]
    assert plan["cohort_sort_order"] == "locked_core_cm2_desc_then_nominal_desc_then_piece_asc"
    assert len(plan["verified_references"]) == 3
    assert len(plan["verified_comparators"]) == 6
    assert plan["blind_contract"]["reference_used_during_unwrapping"] is False
    assert plan["blind_contract"]["post_hoc_gt_projection_only"] is True
    assert plan["blind_contract"]["primary_ranking_zero_exposure_unet_only"] is True
    assert plan["blind_contract"]["written_side_blank_fpr_measured_on_scroll"] is False
    assert plan["primary_models"] == ["argus_v3", "argus_v3_ik_clean", "unet_family_mean"]
    assert plan["diagnostic_models"] == []
    assert plan["quarantined_diagnostic_models"] == {}
    assert plan["model_exposure"]["exposed_models"] == []

    # 2. Opt-in Hecate is quarantined strictly as exposed_dev_diagnostic_only (never in primary!)
    code2 = retrieval_runner.main(
        [
            "--scroll",
            "PHerc0841",
            "--eval-spec",
            str(spec_path),
            "--published-pred-dir",
            str(pred_dir),
            "--include-hecate-diagnostic",
            "--include-v8in",
            "--dry-run",
        ]
    )
    assert code2 == 0
    plan2 = json.loads(capsys.readouterr().out)
    assert plan2["primary_models"] == ["argus_v3", "argus_v3_ik_clean", "unet_family_mean"]
    assert plan2["diagnostic_models"] == ["ink_8um_v8in", "hecate_9_6um"]
    assert plan2["quarantined_diagnostic_models"] == {"hecate_9_6um": "exposed_dev_diagnostic_only"}
    assert "ink_8um_v8in" in plan2["model_exposure"]["zero_exposure_models"]
    assert "hecate_9_6um" in plan2["model_exposure"]["exposed_models"]

    # 3. Codex 65c2f48 Finding 1: omitting --published-pred-dir when spec pins comparators MUST FAIL!
    with pytest.raises(ValueError, match="--published-pred-dir"):
        retrieval_runner.main(["--scroll", "PHerc0841", "--eval-spec", str(spec_path), "--dry-run"])

    # 4. Codex Finding 1: overriding --z-range 1,2 against frozen spec MUST FAIL!
    with pytest.raises(ValueError, match="u5_z_range"):
        retrieval_runner.main(
            [
                "--scroll",
                "PHerc0841",
                "--eval-spec",
                str(spec_path),
                "--published-pred-dir",
                str(pred_dir),
                "--z-range",
                "1,2",
                "--dry-run",
            ]
        )

    # 5. Codex Finding 1: unsealed --eval-spec without sibling FREEZE.json MUST FAIL!
    unsealed = tmp_path / "unsealed_spec.json"
    unsealed.write_text(spec_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="FREEZE.json"):
        retrieval_runner.main(
            [
                "--scroll",
                "PHerc0841",
                "--eval-spec",
                str(unsealed),
                "--published-pred-dir",
                str(pred_dir),
                "--dry-run",
            ]
        )

    # 6. Tampered comparator TIFF checksum MUST FAIL in preflight!
    (pred_dir / "PHerc0841_20260220213127_argus_v3_forward.tif").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        retrieval_runner.main(
            [
                "--scroll",
                "PHerc0841",
                "--eval-spec",
                str(spec_path),
                "--published-pred-dir",
                str(pred_dir),
                "--dry-run",
            ]
        )

    # 7. Studio strictly blocked on PHerc0841
    with pytest.raises(ValueError, match="trained on PHerc0841"):
        retrieval_runner.main(
            [
                "--scroll",
                "PHerc0841",
                "--eval-spec",
                str(spec_path),
                "--published-pred-dir",
                str(pred_dir),
                "--include-studio",
                "--dry-run",
            ]
        )

    # 8. Codex Holdout Finding: PHerc1447 blocked WITHOUT manifest AND WITH unrelated cross_scroll_v2!
    with pytest.raises(ValueError, match="sealed holdout"):
        retrieval_runner.main(["--scroll", "PHerc1447", "--dry-run"])
    with pytest.raises(ValueError, match="zero named reference segments"):
        retrieval_runner.main(
            [
                "--scroll",
                "PHerc1447",
                "--freeze-manifest",
                str(REPO_ROOT / "configs/benchmarks/cross_scroll_v2/manifest.json"),
                "--dry-run",
            ]
        )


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


def test_dense_herculex_vs_published_and_per_patch_sparse_p1():
    from vesuvius_lab import tifxyz

    # Reference mesh spanning z in [30..270]; define 2 distinct supervised patches + dense pub map
    ref_mesh = plane_mesh(16, 16, 16.0, origin=(120.0, 20.0, 30.0))
    ref_h, ref_w = ref_mesh.pixel_shape
    supervision = np.zeros((ref_h, ref_w), dtype=bool)
    ink = np.zeros((ref_h, ref_w), dtype=bool)
    # Patch 1 (top-left) and Patch 2 (bottom-right)
    supervision[20:100, 20:100] = True
    ink[35:75, 35:75] = True
    supervision[140:220, 140:220] = True
    ink[155:195, 155:195] = True

    rng = np.random.default_rng(123)
    pub_base = np.where(ink, 0.88, 0.12).astype(np.float32)
    # Add an unsupervised dense writing block in top-right [20:100, 140:220]
    pub_base[20:100, 140:220] = 0.86
    pub_base = np.clip(pub_base + rng.normal(0.0, 0.03, size=pub_base.shape).astype(np.float32), 0, 1)
    pub_ik = np.clip(pub_base * 0.95 + 0.02, 0, 1).astype(np.float32)
    pub_mean = (0.5 * (pub_base + pub_ik)).astype(np.float32)

    ref_gt = reval.ReferenceSegmentGT(
        "seg-dense",
        ref_mesh,
        ink,
        supervision,
        published_pred_hw={
            "argus_v3": pub_base,
            "argus_v3_ik_clean": pub_ik,
            "unet_family_mean": pub_mean,
        },
    )

    # Closer piece (1.0 vox off, flipped normal -n) vs farther piece (5.0 vox off, +n)
    p_base = plane_mesh(16, 16, 16.0, origin=(121.0, 20.0, 30.0))
    p_close = tifxyz.Tifxyz(
        xyz=p_base.xyz[:, ::-1, :].copy(),
        valid=p_base.valid[::-1, :].copy(),
        stride=p_base.stride,
        meta=dict(p_base.meta),
    )
    p_far = plane_mesh(16, 16, 16.0, origin=(125.0, 20.0, 30.0))

    gt_close = reval.project_piece_to_reference_segments(p_close, [ref_gt], max_distance_vox=8.0)
    gt_far = reval.project_piece_to_reference_segments(p_far, [ref_gt], max_distance_vox=8.0)
    assert gt_close["aligned_face"] == "-n" and gt_far["aligned_face"] == "+n"

    # Build exact projected predictions on p_close (high correlation on aligned face -n)
    # and deliberately noisy predictions on p_far (must lose to p_close everywhere!)
    pub_on_close = reval.project_published_predictions_to_piece(gt_close, [ref_gt], model_key="unet_family_mean")
    assert pub_on_close is not None
    sup_full = np.ones((ref_h, ref_w), dtype=bool)
    rev_noise = rng.uniform(0.05, 0.25, size=(ref_h, ref_w)).astype(np.float32)
    far_junk = rng.uniform(0.0, 1.0, size=(ref_h, ref_w)).astype(np.float32)

    cache = {
        "p_far": {
            "model_fwd": {"argus_v3": far_junk, "argus_v3_ik_clean": far_junk, "unet_family_mean": far_junk},
            "model_rev": {"argus_v3": far_junk, "argus_v3_ik_clean": far_junk, "unet_family_mean": far_junk},
            "model_supports_fwd": {"argus_v3": sup_full, "argus_v3_ik_clean": sup_full, "unet_family_mean": sup_full},
            "model_supports_rev": {"argus_v3": sup_full, "argus_v3_ik_clean": sup_full, "unet_family_mean": sup_full},
        },
        "p_close": {
            # p_close is flipped (-n), so aligned forward reads from model_rev!
            "model_fwd": {"argus_v3": rev_noise, "argus_v3_ik_clean": rev_noise, "unet_family_mean": rev_noise},
            "model_rev": {
                "argus_v3": np.nan_to_num(pub_on_close, nan=0.1),
                "argus_v3_ik_clean": np.nan_to_num(pub_on_close, nan=0.1),
                "unet_family_mean": np.nan_to_num(pub_on_close, nan=0.1),
            },
            "model_supports_fwd": {"argus_v3": sup_full, "argus_v3_ik_clean": sup_full, "unet_family_mean": sup_full},
            "model_supports_rev": {"argus_v3": sup_full, "argus_v3_ik_clean": sup_full, "unet_family_mean": sup_full},
        },
    }
    models = ["argus_v3", "argus_v3_ik_clean", "unet_family_mean"]
    dense = reval.evaluate_dense_herculex_vs_published(
        models, [ref_gt], cache, {"p_far": gt_far, "p_close": gt_close}, z_range=(20.0, 280.0)
    )
    assert dense["whole_u5_sheet_coverage"] > 0.95
    assert dense["u5_supervised_coverage"] > 0.95
    assert dense["median_sheet_offset_vox"] == pytest.approx(1.0, abs=0.1)
    # EVERY model (not just models[0]!) must receive p_close's pixels & pass high correlation!
    for m in models:
        assert dense["models"][m]["dense_pearson_corr_forward"] > 0.95
        assert dense["models"][m]["dense_corr_forward_minus_reverse"] > 0.85

    # Per-patch sparse P1 reports BOTH patches with high coverage & forward-minus-reverse AUC
    p1 = reval.compute_per_patch_sparse_label_metrics(
        models, [ref_gt], cache, {"p_close": gt_close}, z_range=(20.0, 280.0)
    )
    assert p1["patch_count"] == 2
    for patch in p1["patches"]:
        assert patch["patch_coverage"] > 0.95
        assert patch["models"]["unet_family_mean"]["aligned_forward_auc"] > 0.98
        assert patch["models"]["unet_family_mean"]["forward_minus_reverse_auc"] > 0.40

    # Unsupervised dense writing region classifies as published_writing_window
    pub_on_far = reval.project_published_predictions_to_piece(gt_far, [ref_gt], model_key="unet_family_mean")
    w_pub = reval.classify_candidate_window(
        15, 135, 90, piece_gt=gt_far, eval_support_mask=sup_full, published_prob_hw=pub_on_far
    )
    assert w_pub["category"] == "published_writing_window"
    assert w_pub["published_hi_px"] > 5000


def test_load_published_predictions_dir_and_sha256_verification(tmp_path: Path):
    import tifffile

    from vesuvius_lab import deep_verify

    arr_a = np.full((32, 32), 204, dtype=np.uint8)
    arr_b = np.full((32, 32), 102, dtype=np.uint8)
    fa = tmp_path / "PHerc0841_20260220213127_argus_v3_forward.tif"
    fb = tmp_path / "PHerc0841_20260220213127_argus_v3_ik_clean_forward.tif"
    tifffile.imwrite(fa, arr_a)
    tifffile.imwrite(fb, arr_b)
    shas = {fa.name: deep_verify.sha256_file(fa), fb.name: deep_verify.sha256_file(fb)}

    loaded = reval.load_published_predictions_dir(
        tmp_path,
        sample_id="PHerc0841",
        segment_short_id="20260220213127",
        expected_sha256s=shas,
    )
    assert loaded["argus_v3"].mean() == pytest.approx(204.0 / 255.0, abs=1e-5)
    assert loaded["argus_v3_ik_clean"].mean() == pytest.approx(102.0 / 255.0, abs=1e-5)
    assert loaded["unet_family_mean"].mean() == pytest.approx(153.0 / 255.0, abs=1e-5)

    bad_shas = {**shas, fa.name: "0" * 64}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reval.load_published_predictions_dir(
            tmp_path,
            sample_id="PHerc0841",
            segment_short_id="20260220213127",
            expected_sha256s=bad_shas,
        )


def test_find_3d_bbox_overlapping_pieces_and_eval_spec_freeze(tmp_path: Path):
    from vesuvius_lab import benchmark, tifxyz

    ref_mesh = plane_mesh(12, 12, 16.0, origin=(100.0, 20.0, 30.0))
    ref_h, ref_w = ref_mesh.pixel_shape
    ref_gt = reval.ReferenceSegmentGT(
        "seg-box", ref_mesh, np.zeros((ref_h, ref_w), dtype=bool), np.ones((ref_h, ref_w), dtype=bool)
    )
    near_dir = tmp_path / "piece-near"
    far_dir = tmp_path / "piece-far"
    tifxyz.write_tifxyz(near_dir, plane_mesh(10, 10, 16.0, origin=(104.0, 25.0, 35.0)))
    tifxyz.write_tifxyz(far_dir, plane_mesh(10, 10, 16.0, origin=(500.0, 500.0, 500.0)))

    hits = reval.find_3d_bbox_overlapping_pieces(
        [{"piece": "piece-near", "folder": str(near_dir)}, {"piece": "piece-far", "folder": str(far_dir)}],
        [ref_gt],
        max_distance_vox=8.0,
    )
    assert [h["piece"] for h in hits] == ["piece-near"]
    assert hits[0]["bbox_overlapping_segments"] == ["seg-box"]

    # Eval spec FREEZE.json verification is CRLF-proof and rejects tampered specs
    spec_obj = {"spec_id": "demo_v1", "value": 42}
    spec_path = tmp_path / "demo_spec.json"
    spec_path.write_bytes(json.dumps(spec_obj, indent=2).replace("\n", "\r\n").encode("utf-8"))
    canon = benchmark.canonical_sha256(spec_obj)
    files_map = {"demo_spec.json": canon}
    freeze = {
        "algorithm": "sha256",
        "canonicalization": "json: sort_keys, separators=(',', ':'), ensure_ascii",
        "files": files_map,
        "freeze_digest": benchmark.canonical_sha256(files_map),
        "freeze_format": 1,
    }
    (tmp_path / "FREEZE.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    loaded, dig = reval.load_and_verify_eval_spec(spec_path, require_freeze=True)
    assert loaded == spec_obj and dig == canon

    # Tampering spec trips FREEZE.json guard
    spec_path.write_text(json.dumps({"spec_id": "demo_v1", "value": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="FREEZE.json mismatch"):
        reval.load_and_verify_eval_spec(spec_path, require_freeze=True)


def _build_verified_test_b1_review(
    tmp_path: Path,
    spec: dict,
    *,
    reader_scores_ok: tuple[bool, bool] = (True, True),
    n_pos: int = 16,
    n_neg: int = 16,
) -> tuple[dict, dict, Path, Path, Path, Path]:
    """Build a real blinded_review.zip, seal 2 distinct readers, and return verified B1 review."""
    panels = []
    segs = ["seg-a", "seg-b", "seg-c"]
    for i in range(n_pos):
        sub = "known_writing" if i < 6 else "published_writing_window"
        seg = segs[i % len(segs)]
        panels.append(
            {
                "condition": f"overlap_{sub}",
                "model_or_ensemble": "unet_family_directional",
                "prob_map": np.full((64, 64), 0.75, dtype=np.float32),
                "extra": {
                    "piece": f"p{i}",
                    "y0": 0,
                    "x0": 0,
                    "truth_class": "positive_writing",
                    "truth_subclass": sub,
                    "primary_segment_id": seg,
                    "matched_segments": [seg],
                    "physical_location_id": f"loc_{i}",
                },
            }
        )
    for j in range(n_neg):
        sub = "reversed_face_control" if j < n_neg // 2 else "measured_air_control"
        seg = segs[j % len(segs)]
        panels.append(
            {
                "condition": sub,
                "model_or_ensemble": "unet_family_directional",
                "prob_map": np.full((64, 64), 0.10, dtype=np.float32),
                "extra": {
                    "piece": f"n{j}",
                    "y0": 0,
                    "x0": 0,
                    "truth_class": "negative_control",
                    "truth_subclass": sub,
                    "primary_segment_id": seg,
                    "matched_segments": [seg],
                },
            }
        )
    pack_dir = tmp_path / "b1_pack"
    pack = reval.build_retrieval_blind_pack(pack_dir, panels=panels, pixel_size_um=9.366, panel_px=64, seed=42)
    bundle_zip = Path(pack["bundle_zip"])
    key_path = Path(pack["key_path"])
    comm_path = Path(pack["commitment_path"])
    ledger_dir = tmp_path / "b1_ledger"
    reval.declare_b1_roster(bundle_zip, ["reader_alpha", "reader_beta"], ledger_dir=ledger_dir)

    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    for rname, is_good in zip(("reader_alpha", "reader_beta"), reader_scores_ok):
        resp_panels = []
        for idx, kp in enumerate(key_data["panels"]):
            is_pos = kp["extra"]["truth_class"] == "positive_writing"
            if is_good:
                sc = 3 if is_pos else 0
            else:
                # Wrong on half the panels (~50% accuracy < 0.80)
                sc = (0 if is_pos else 3) if idx % 2 == 0 else (3 if is_pos else 0)
            resp_panels.append({"panel_id": kp["panel_id"], "score": sc, "notes": "ok"})
        rfile = tmp_path / f"{rname}.json"
        rfile.write_text(
            json.dumps(
                {
                    "schema": reval.B1_RESPONSE_SCHEMA,
                    "bundle_sha256": pack["bundle_sha256"],
                    "reviewer": rname,
                    "independent": True,
                    "panels": resp_panels,
                }
            ),
            encoding="utf-8",
        )
        reval.commit_b1_response(bundle_zip, rfile, ledger_dir=ledger_dir)
    reval.seal_b1_ballot(bundle_zip, ledger_dir=ledger_dir)
    b1_rev = reval.score_committed_b1_review(
        bundle_zip,
        key_path=key_path,
        commitment_path=comm_path,
        ledger_dir=ledger_dir,
        eval_spec=spec,
    )
    panel_summary = {
        "panel_count": b1_rev["panel_count"],
        "positive_panel_count": b1_rev["positive_panel_count"],
        "labeled_positive_panel_count": b1_rev["labeled_positive_panel_count"],
        "negative_panel_count": b1_rev["negative_panel_count"],
        "unique_positive_physical_locations": b1_rev["unique_positive_physical_locations"],
        "per_segment_counts": b1_rev["per_segment_counts"],
    }
    return b1_rev, panel_summary, bundle_zip, key_path, comm_path, ledger_dir


def test_ranker_null_gate_and_spec_verdict_three_way_branching(tmp_path: Path):
    null_gate = reval.verify_ranker_null_gate(max_score=15.0, pixel_size_um=9.366)
    assert null_gate["passed"] is True
    assert null_gate["max_two_face_blob_score"] < 15.0
    assert null_gate["max_single_sided_cloud_score"] < 15.0
    assert null_gate["max_one_sided_fiber_score"] < 15.0
    assert null_gate["max_one_sided_crackle_score"] < 15.0
    assert null_gate["positive_control_forward_score"] >= 30.0
    assert null_gate["positive_control_reverse_score"] < 5.0

    req_patches = ["seg_p1", "seg_p2"]
    spec = {
        "spec_id": "pherc0841_u5_test_spec",
        "pass_fail_criteria": {
            "D1_dense_herculex_vs_published_u5": {
                "models_checked": ["argus_v3_ik_clean", "unet_family_mean"],
                "min_whole_u5_sheet_coverage": 0.50,
                "max_median_sheet_offset_vox": 5.0,
                "min_dense_pearson_corr_forward": 0.60,
                "min_dense_corr_forward_minus_reverse": 0.25,
            },
            "P1_sparse_u5_label_check": {
                "models_checked": ["argus_v3_ik_clean", "unet_family_mean"],
                "required_patches": req_patches,
                "min_u5_supervised_coverage": 0.50,
                "min_aligned_forward_auc": 0.80,
                "min_forward_minus_reverse_auc": 0.25,
                "min_per_patch_coverage": 0.35,
                "min_per_patch_forward_auc": 0.75,
                "min_per_patch_forward_minus_reverse_auc": 0.20,
            },
            "R1_ranker_and_negative_controls": {
                "max_ranker_null_score": 15.0,
                "min_positive_control_score": 30.0,
                "max_positive_control_reverse_score": 5.0,
                "min_labeled_writing_windows": 5,
                "min_opposite_face_windows": 5,
                "min_window_auroc_writing_vs_opposite_face": 0.80,
                "min_labeled_writing_promotion_recall": 0.50,
                "max_opposite_face_false_promotion_rate": 0.10,
                "max_measured_air_fpr_at_050": 0.05,
                "min_measured_air_px": 10000,
                "min_blind_screened_labeled_pieces": 1,
                "min_blind_shortlist_labeled_windows_promoted": 1,
                "min_blind_shortlist_labeled_piece_recall": 0.50,
            },
            "B1_fresh_dual_blind_readers": {
                "min_panels": 30,
                "min_positive_panels": 10,
                "min_negative_panels": 10,
                "min_labeled_positive_panels": 3,
                "min_unique_positive_locations": 10,
                "required_segments": ["seg-a", "seg-b", "seg-c"],
                "min_panels_per_segment": 2,
                "min_readers": 2,
                "positive_score_threshold": 2,
                "min_discrimination_accuracy": 0.80,
                "min_balanced_accuracy": 0.80,
            },
        },
        "branching_decisions": {
            "INVALID_OR_INCOMPLETE_RUN": "Run invalid/incomplete.",
            "SURFACE_BOTTLENECK": "Fix surface extraction.",
            "RANKER_BOTTLENECK": "Fix ranker.",
            "BLIND_LEGIBILITY_FAIL": "Fix legibility.",
            "FULL_PASS_FREEZE_PHERC1447": "Freeze PHerc1447.",
        },
    }
    good_dense = {
        "whole_u5_covered_px": 100000,
        "whole_u5_sheet_coverage": 0.78,
        "u5_supervised_coverage": 0.90,
        "median_sheet_offset_vox": 2.4,
        "comparators_complete": True,
        "missing_comparator_models": [],
        "models": {
            "argus_v3_ik_clean": {"dense_pearson_corr_forward": 0.74, "dense_corr_forward_minus_reverse": 0.42},
            "unet_family_mean": {"dense_pearson_corr_forward": 0.76, "dense_corr_forward_minus_reverse": 0.44},
        },
    }
    good_p1 = {
        "u5_supervised_coverage": 0.90,
        "pooled_u5_unique_ref_pixels": {
            "argus_v3_ik_clean": {
                "evaluated_ref_px": 50000,
                "aligned_forward_auc": 0.88,
                "aligned_reverse_auc": 0.51,
                "forward_minus_reverse_auc": 0.37,
            },
            "unet_family_mean": {
                "evaluated_ref_px": 50000,
                "aligned_forward_auc": 0.90,
                "aligned_reverse_auc": 0.52,
                "forward_minus_reverse_auc": 0.38,
            },
        },
        "patches": [
            {
                "patch_key": pk,
                "u5_supervised_px": 25000,
                "u5_covered_ref_px": 22500,
                "patch_coverage": 0.90,
                "models": {
                    "argus_v3_ik_clean": {
                        "evaluated_ref_px": 22500,
                        "patch_coverage": 0.90,
                        "aligned_forward_auc": 0.88,
                        "aligned_reverse_auc": 0.51,
                        "forward_minus_reverse_auc": 0.37,
                    },
                    "unet_family_mean": {
                        "evaluated_ref_px": 22500,
                        "patch_coverage": 0.90,
                        "aligned_forward_auc": 0.90,
                        "aligned_reverse_auc": 0.52,
                        "forward_minus_reverse_auc": 0.38,
                    },
                },
            }
            for pk in req_patches
        ],
    }
    good_shortlist = {
        "screened_labeled_writing_pieces": 2,
        "shortlist_labeled_writing_pieces_promoted": 2,
        "shortlist_labeled_writing_windows_promoted_at_cutoff": 2,
    }
    b1_pass, panel_summary, _, _, _, _ = _build_verified_test_b1_review(tmp_path / "pass", spec, reader_scores_ok=(True, True))
    b1_fail, _, _, _, _, _ = _build_verified_test_b1_review(tmp_path / "fail", spec, reader_scores_ok=(True, False))

    common = {
        "per_patch_metrics": good_p1,
        "window_auroc_writing_vs_opposite": 0.92,
        "labeled_writing_windows_total": 8,
        "labeled_writing_windows_promoted": 7,
        "opposite_face_windows_total": 10,
        "opposite_face_false_promotion_rate": 0.02,
        "blind_shortlist_metrics": good_shortlist,
        "measured_air_fpr": 0.01,
        "measured_air_px": 25000,
        "ranker_null_result": null_gate,
        "blind_panel_summary": panel_summary,
    }

    # Branch 1: D1 or P1 fail -> SURFACE_BOTTLENECK
    v1 = reval.evaluate_spec_verdict(spec, dense_metrics={**good_dense, "median_sheet_offset_vox": 7.2}, **common)
    assert v1["branching_decision_key"] == "SURFACE_BOTTLENECK"
    assert v1["written_side_blank_fpr_measured_on_scroll"] is False

    # Branch 2: D1+P1 pass, R1 fails (low AUROC or zero blind shortlist) -> RANKER_BOTTLENECK
    v2 = reval.evaluate_spec_verdict(
        spec,
        dense_metrics=good_dense,
        **{**common, "window_auroc_writing_vs_opposite": 0.65, "opposite_face_false_promotion_rate": 0.25},
    )
    assert v2["branching_decision_key"] == "RANKER_BOTTLENECK"

    # Branch 3a: D1+P1+R1 pass, awaiting dual blind readers -> PENDING_B1_DUAL_BLIND_REVIEW
    v3a = reval.evaluate_spec_verdict(spec, dense_metrics=good_dense, b1_verified_review=None, **common)
    assert v3a["automated_gates_passed"] is True
    assert v3a["verdict_passed"] is False
    assert v3a["branching_decision_key"] == "PENDING_B1_DUAL_BLIND_REVIEW"

    # Branch 3b: One of two committed blind readers scores < 0.80 -> BLIND_LEGIBILITY_FAIL
    v3b = reval.evaluate_spec_verdict(spec, dense_metrics=good_dense, b1_verified_review=b1_fail, **common)
    assert v3b["branching_decision_key"] == "BLIND_LEGIBILITY_FAIL" and v3b["verdict_passed"] is False

    # Branch 4: D1+P1+R1+B1 ALL pass with two verified committed readers -> FULL_PASS_FREEZE_PHERC1447
    v4 = reval.evaluate_spec_verdict(spec, dense_metrics=good_dense, b1_verified_review=b1_pass, **common)
    assert v4["verdict_passed"] is True
    assert v4["branching_decision_key"] == "FULL_PASS_FREEZE_PHERC1447"


def test_codex_65c2f48_synthetic_counterexamples_all_fail_for_intended_reasons(tmp_path: Path):
    """Exact reproduction of Codex 65c2f48 cpu_checks.py synthetic fixture & counterexamples."""
    from vesuvius_lab import tifxyz

    models = ["argus_v3", "argus_v3_ik_clean", "unet_family_mean"]
    rows, cols = np.indices((9, 9))
    coords = np.stack((100 + 16 * cols, 100 + 16 * rows, np.full_like(rows, 15616)))
    mesh = tifxyz.Tifxyz(coords.astype(np.float32), np.ones_like(rows, dtype=bool), 16.0, {})
    shape = mesh.pixel_shape
    labels = np.zeros(shape, dtype=bool)
    support = np.ones(shape, dtype=bool)
    patch_boxes = [
        (4, 40, 4, 88),
        (47, 83, 4, 88),
        (4, 18, 100, 114),
        (48, 62, 100, 114),
        (95, 109, 100, 114),
    ]
    for index, (y0, y1, x0, x1) in enumerate(patch_boxes):
        labels[y0:y1, x0:x1] = True
        if index >= 2:
            support[y0:y1, x0:x1] = False  # 3 of 5 patches completely uncovered!
    yy, xx = np.indices(shape)
    ink = labels & ((xx // 4) % 2 == 0)
    fwd = (0.18 + 0.64 * ink + 0.02 * np.sin(yy)).astype(np.float32)
    rev = 1.0 - fwd
    by_model = lambda a: {name: a for name in models}
    ref = reval.ReferenceSegmentGT("synthetic-sheet", mesh, ink, labels, published_pred_hw=by_model(fwd))
    gt = {"piece": reval.project_piece_to_reference_segments(mesh, [ref])}
    cache = {
        "piece": {
            "model_fwd": by_model(fwd),
            "model_rev": by_model(rev),
            "model_supports_fwd": by_model(support),
            "model_supports_rev": by_model(support),
        }
    }
    u5_z = (14208.0, 17024.0)
    dense = reval.evaluate_dense_herculex_vs_published(models, [ref], cache, gt, z_range=u5_z)
    patches = reval.compute_per_patch_sparse_label_metrics(models, [ref], cache, gt, z_range=u5_z)
    null = reval.verify_ranker_null_gate()
    assert patches["patch_count"] == 5
    assert [p["patch_coverage"] for p in patches["patches"]].count(0.0) == 3

    spec = {
        "spec_id": "codex_fixture_v3",
        "pass_fail_criteria": {
            "D1_dense_herculex_vs_published_u5": {
                "models_checked": ["argus_v3_ik_clean", "unet_family_mean"],
                "min_whole_u5_sheet_coverage": 0.50,
                "max_median_sheet_offset_vox": 5.0,
                "min_dense_pearson_corr_forward": 0.60,
                "min_dense_corr_forward_minus_reverse": 0.25,
            },
            "P1_sparse_u5_label_check": {
                "models_checked": ["argus_v3_ik_clean", "unet_family_mean"],
                "required_patches": [p["patch_key"] for p in patches["patches"]],
                "min_u5_supervised_coverage": 0.50,
                "min_aligned_forward_auc": 0.80,
                "min_forward_minus_reverse_auc": 0.25,
                "min_per_patch_coverage": 0.35,
                "min_per_patch_forward_auc": 0.75,
                "min_per_patch_forward_minus_reverse_auc": 0.20,
            },
            "R1_ranker_and_negative_controls": {
                "max_ranker_null_score": 15.0,
                "min_positive_control_score": 30.0,
                "max_positive_control_reverse_score": 5.0,
                "min_labeled_writing_windows": 5,
                "min_opposite_face_windows": 5,
                "min_window_auroc_writing_vs_opposite_face": 0.80,
                "min_labeled_writing_promotion_recall": 0.50,
                "max_opposite_face_false_promotion_rate": 0.10,
                "max_measured_air_fpr_at_050": 0.05,
                "min_measured_air_px": 10000,
                "min_blind_screened_labeled_pieces": 1,
                "min_blind_shortlist_labeled_windows_promoted": 1,
                "min_blind_shortlist_labeled_piece_recall": 0.50,
            },
            "B1_fresh_dual_blind_readers": {
                "min_panels": 30,
                "min_positive_panels": 10,
                "min_negative_panels": 10,
                "min_labeled_positive_panels": 3,
                "min_unique_positive_locations": 10,
                "min_readers": 2,
                "min_discrimination_accuracy": 0.80,
                "min_balanced_accuracy": 0.80,
            },
        },
    }

    # Counterexample A: 3 of 5 patches uncovered + writing score 1.0 vs 0.0 (0 promoted >= 15)
    # -> P1 FAILS (3 uncovered patches with undefined_auc), R1 FAILS (0 promoted, 1+1 support, 0 shortlist),
    #    decision is SURFACE_BOTTLENECK (NEVER FULL_PASS_FREEZE_PHERC1447!)
    v_uncov = reval.evaluate_spec_verdict(
        spec,
        dense_metrics=dense,
        per_patch_metrics=patches,
        window_auroc_writing_vs_opposite=1.0,
        labeled_writing_windows_total=1,
        labeled_writing_windows_promoted=0,
        opposite_face_windows_total=1,
        opposite_face_false_promotion_rate=0.0,
        blind_shortlist_metrics={},
        measured_air_fpr=0.0,
        measured_air_px=0,
        ranker_null_result=null,
        blind_panel_summary={"panel_count": 30, "positive_panel_count": 16, "negative_panel_count": 14, "labeled_positive_panel_count": 4, "unique_positive_physical_locations": 16},
        b1_verified_review=None,
    )
    assert v_uncov["P1"]["passed"] is False
    assert v_uncov["R1"]["passed"] is False
    assert v_uncov["R1"]["checks"]["labeled_writing_promotion_recall_ok"] is False
    assert v_uncov["R1"]["checks"]["blind_shortlist_recovery_ok"] is False
    assert v_uncov["branching_decision_key"] == "SURFACE_BOTTLENECK"

    # Counterexample B: Passing an unbound scalar or fake dict to b1_verified_review -> INVALID_OR_INCOMPLETE_RUN!
    v_fake_b1 = reval.evaluate_spec_verdict(
        spec,
        dense_metrics=dense,
        per_patch_metrics=patches,
        window_auroc_writing_vs_opposite=1.0,
        labeled_writing_windows_total=1,
        labeled_writing_windows_promoted=0,
        opposite_face_windows_total=1,
        opposite_face_false_promotion_rate=0.0,
        ranker_null_result=null,
        b1_verified_review=0.80,  # type: ignore[arg-type]
    )
    assert v_fake_b1["run_valid"] is False
    assert v_fake_b1["branching_decision_key"] == "INVALID_OR_INCOMPLETE_RUN"

    # Counterexample C: Omitting archived published comparators from the same fixture ->
    # MUST return INVALID_OR_INCOMPLETE_RUN (NOT SURFACE_BOTTLENECK!)
    ref.published_pred_hw = None
    missing_dense = reval.evaluate_dense_herculex_vs_published(models, [ref], cache, gt, z_range=u5_z)
    assert missing_dense["comparators_complete"] is False
    v_missing_comp = reval.evaluate_spec_verdict(
        spec,
        dense_metrics=missing_dense,
        per_patch_metrics=patches,
        window_auroc_writing_vs_opposite=0.95,
        labeled_writing_windows_total=10,
        labeled_writing_windows_promoted=8,
        opposite_face_windows_total=10,
        opposite_face_false_promotion_rate=0.0,
        blind_shortlist_metrics={
            "screened_labeled_writing_pieces": 2,
            "shortlist_labeled_writing_pieces_promoted": 2,
            "shortlist_labeled_writing_windows_promoted_at_cutoff": 2,
        },
        measured_air_fpr=0.0,
        measured_air_px=20000,
        ranker_null_result=null,
    )
    assert v_missing_comp["run_valid"] is False
    assert v_missing_comp["branching_decision_key"] == "INVALID_OR_INCOMPLETE_RUN"


def test_run_dir_binding_immutability_and_verified_reused_export(
    retrieval_runner: ModuleType, tmp_path: Path
):
    """Codex Finding 1: refuse overwriting scored runs while allowing verified mesh export reuse."""
    from vesuvius_lab import hunt_state, tifxyz

    run_dir = tmp_path / "run_001"
    binding = {"scroll_id": "PHerc0841", "eval_spec_sha256": "a" * 64}
    retrieval_runner.guard_and_bind_run_dir(run_dir, binding, resume=False)
    # Re-running without --resume refuses
    with pytest.raises(ValueError, match="already contains run_binding.json"):
        retrieval_runner.guard_and_bind_run_dir(run_dir, binding, resume=False)
    # Resuming with identical binding succeeds
    retrieval_runner.guard_and_bind_run_dir(run_dir, binding, resume=True)
    # Resuming with changed binding refuses
    with pytest.raises(ValueError, match="differs from current"):
        retrieval_runner.guard_and_bind_run_dir(
            run_dir, {**binding, "eval_spec_sha256": "b" * 64}, resume=True
        )
    # Once retrieval_summary.json or blind_key.json exists, even --resume refuses overwriting!
    (run_dir / "blind_key.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        retrieval_runner.guard_and_bind_run_dir(run_dir, binding, resume=True)

    # Verified mesh export reuse checks content_sha256 of every piece and sorts deterministically
    exp_dir = tmp_path / "archived_export"
    p_a = exp_dir / "meshes" / "sampling" / "piece-0002"
    p_b = exp_dir / "meshes" / "sampling" / "piece-0001"
    mesh_a = plane_mesh(8, 8, 16.0, origin=(100.0, 20.0, 30.0))
    mesh_b = plane_mesh(8, 8, 16.0, origin=(120.0, 20.0, 30.0))
    tifxyz.write_tifxyz(p_a, mesh_a)
    tifxyz.write_tifxyz(p_b, mesh_b)
    sha_a = tifxyz.content_sha256(mesh_a)
    sha_b = tifxyz.content_sha256(mesh_b)
    hunt_state.atomic_write_json(
        exp_dir / "fit" / "unit_export_done.json",
        {
            "version": 1,
            "sample_id": "PHerc0841",
            "volume_id": "20250821151531",
            "unit": "rows-0055-0067",
            "pieces": [
                {
                    "piece": "piece-0002",
                    "folder": "/old/colab/path/piece-0002",
                    "content_sha256": sha_a,
                    "locked_core_cm2": 2.0,
                    "nominal_readable_cm2": 3.0,
                },
                {
                    "piece": "piece-0001",
                    "folder": "/old/colab/path/piece-0001",
                    "content_sha256": sha_b,
                    "locked_core_cm2": 2.0,
                    "nominal_readable_cm2": 3.0,
                },
            ],
        },
    )
    unit, pieces, marker_sha = retrieval_runner.load_verified_reused_export(
        exp_dir,
        sample_id="PHerc0841",
        volume_id="20250821151531",
        expected_unit="rows-0055-0067",
    )
    assert unit == "rows-0055-0067" and len(marker_sha) == 64
    # Exact tie on locked_core_cm2 & nominal_readable_cm2 breaks deterministically by piece name!
    assert [p["piece"] for p in pieces] == ["piece-0001", "piece-0002"]

    # Tampering one mesh breaks reuse immediately
    (p_a / "meta.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises((ValueError, tifxyz.TifxyzError)):
        retrieval_runner.load_verified_reused_export(
            exp_dir, sample_id="PHerc0841", volume_id="20250821151531"
        )


def test_streaming_projection_memory_bound_and_unique_ref_pixel_dedup():
    """Codex Findings 2 & 6: streaming projection skips non-overlaps with zero raster alloc & deduplicates."""
    import tracemalloc

    ref_mesh = plane_mesh(16, 16, 16.0, origin=(120.0, 20.0, 30.0))
    ref_h, ref_w = ref_mesh.pixel_shape
    sup = np.zeros((ref_h, ref_w), dtype=bool)
    ink = np.zeros((ref_h, ref_w), dtype=bool)
    sup[20:100, 20:100] = True
    ink[35:75, 35:75] = True
    pub = np.where(ink, 0.85, 0.15).astype(np.float32)
    ref_gt = reval.ReferenceSegmentGT(
        "20260220213127-w00",
        ref_mesh,
        ink,
        sup,
        published_pred_hw={"unet_family_mean": pub},
    )

    # 200 far pieces that pass coarse bbox check or sit >8 vox away + 2 overlapping pieces at 1 vox & 3 vox
    far_mesh = plane_mesh(16, 16, 16.0, origin=(135.0, 20.0, 30.0))  # 15 vox off (> 8 vox)
    close_mesh = plane_mesh(16, 16, 16.0, origin=(121.0, 20.0, 30.0))
    mid_mesh = plane_mesh(16, 16, 16.0, origin=(123.0, 20.0, 30.0))

    tracemalloc.start()
    try:
        ev = reval.StreamingReferenceEvaluator(["unet_family_mean"], [ref_gt], z_range=(20.0, 300.0))
        skipped = 0
        for _ in range(200):
            pgt = reval.project_piece_to_reference_segments(
                far_mesh, [ref_gt], max_distance_vox=8.0, min_matched_px=500
            )
            if pgt is None:
                skipped += 1
        assert skipped == 200

        # Feed BOTH overlapping pieces covering the exact same patch; P1 must count each ref pixel ONCE
        # and choose close_mesh (1 vox, clean prediction) over mid_mesh (3 vox, inverted prediction)!
        for pname, pmesh, good in (("p_mid", mid_mesh, False), ("p_close", close_mesh, True)):
            pgt = reval.project_piece_to_reference_segments(
                pmesh, [ref_gt], max_distance_vox=8.0, min_matched_px=500
            )
            assert pgt is not None
            pred_f = np.where(pgt["ink"], 0.90 if good else 0.10, 0.10 if good else 0.90).astype(np.float16)
            pred_r = np.full(pred_f.shape, 0.20, dtype=np.float16)
            ones = np.ones(pred_f.shape, dtype=bool)
            ev.add_piece(
                pname,
                {
                    "model_fwd": {"unet_family_mean": pred_f},
                    "model_rev": {"unet_family_mean": pred_r},
                    "model_supports_fwd": {"unet_family_mean": ones},
                    "model_supports_rev": {"unet_family_mean": ones},
                },
                pgt,
            )
            del pgt
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 25 * 1024 * 1024  # strictly < 25 MiB across 200 rejected + 2 overlapping pieces!
    p1 = ev.per_patch_report()
    assert p1["patch_count"] == 1
    patch = p1["patches"][0]
    assert patch["patch_key"] == "20260220213127_p1"
    # Unique reference pixels ONLY (never 2x duplicated from p_mid + p_close!)
    assert patch["models"]["unet_family_mean"]["evaluated_ref_px"] <= patch["u5_supervised_px"]
    assert patch["models"]["unet_family_mean"]["aligned_forward_auc"] > 0.99


def test_b1_ledger_rejects_ineligible_panels_and_cli_roundtrip(tmp_path: Path):
    """Codex Finding 5: B1 ledger binds two distinct readers to bundle_sha256 & rejects ineligible classes."""
    from vesuvius_lab import cli

    # 1. Ineligible truth class (unsupervised_or_off_reference) in blind_key.json MUST be rejected!
    spec = {
        "spec_id": "b1_cli_spec",
        "pass_fail_criteria": {
            "B1_fresh_dual_blind_readers": {
                "min_panels": 4,
                "min_readers": 2,
                "positive_score_threshold": 2,
                "min_discrimination_accuracy": 0.80,
                "min_balanced_accuracy": 0.80,
            }
        },
    }
    bad_pack = reval.build_retrieval_blind_pack(
        tmp_path / "bad_b1",
        panels=[
            {
                "condition": "promoted_unsupervised_or_off_reference",
                "prob_map": np.full((64, 64), 0.5, dtype=np.float32),
                "extra": {"truth_subclass": "unsupervised_or_off_reference"},
            },
            {
                "condition": "measured_air_control",
                "prob_map": np.full((64, 64), 0.1, dtype=np.float32),
                "extra": {"truth_subclass": "measured_air_control"},
            },
        ],
        pixel_size_um=9.366,
        panel_px=64,
        seed=9,
    )
    bad_ledger = tmp_path / "bad_ledger"
    reval.declare_b1_roster(Path(bad_pack["bundle_zip"]), ["r1", "r2"], ledger_dir=bad_ledger)
    kdata = json.loads(Path(bad_pack["key_path"]).read_text(encoding="utf-8"))
    for rn in ("r1", "r2"):
        rf = tmp_path / f"bad_{rn}.json"
        rf.write_text(
            json.dumps(
                {
                    "schema": reval.B1_RESPONSE_SCHEMA,
                    "bundle_sha256": bad_pack["bundle_sha256"],
                    "reviewer": rn,
                    "independent": True,
                    "panels": [{"panel_id": p["panel_id"], "score": 0} for p in kdata["panels"]],
                }
            ),
            encoding="utf-8",
        )
        reval.commit_b1_response(Path(bad_pack["bundle_zip"]), rf, ledger_dir=bad_ledger)
    reval.seal_b1_ballot(Path(bad_pack["bundle_zip"]), ledger_dir=bad_ledger)
    with pytest.raises(ValueError, match="ineligible truth subclass"):
        reval.score_committed_b1_review(
            Path(bad_pack["bundle_zip"]),
            key_path=Path(bad_pack["key_path"]),
            commitment_path=Path(bad_pack["commitment_path"]),
            ledger_dir=bad_ledger,
            eval_spec=spec,
        )

    # 2. Valid CLI roundtrip: retrieval-b1-roster -> commit x2 -> seal -> score
    spec_dir = tmp_path / "cli_spec_dir"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_p = spec_dir / "spec.json"
    spec_p.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (spec_dir / "FREEZE.json").write_text(
        json.dumps(reval.build_eval_spec_freeze(spec_p), indent=2), encoding="utf-8"
    )
    good_pack = reval.build_retrieval_blind_pack(
        tmp_path / "cli_pack",
        panels=[
            {
                "condition": "overlap_known_writing",
                "prob_map": np.full((64, 64), 0.8, dtype=np.float32),
                "extra": {"truth_subclass": "known_writing", "primary_segment_id": "seg1", "physical_location_id": f"p{i}"},
            }
            for i in range(2)
        ]
        + [
            {
                "condition": "measured_air_control",
                "prob_map": np.full((64, 64), 0.1, dtype=np.float32),
                "extra": {"truth_subclass": "measured_air_control", "primary_segment_id": "seg1"},
            }
            for _ in range(2)
        ],
        pixel_size_um=9.366,
        panel_px=64,
        seed=13,
    )
    cli_ledger = tmp_path / "cli_ledger"
    assert cli.main(["retrieval-b1-roster", good_pack["bundle_zip"], "Alice", "Bob", "--ledger", str(cli_ledger)]) == 0
    k_good = json.loads(Path(good_pack["key_path"]).read_text(encoding="utf-8"))
    for rn in ("Alice", "Bob"):
        rf = tmp_path / f"cli_{rn}.json"
        rf.write_text(
            json.dumps(
                {
                    "schema": reval.B1_RESPONSE_SCHEMA,
                    "bundle_sha256": good_pack["bundle_sha256"],
                    "reviewer": rn,
                    "independent": True,
                    "panels": [
                        {
                            "panel_id": p["panel_id"],
                            "score": 3 if p["extra"]["truth_subclass"] == "known_writing" else 0,
                        }
                        for p in k_good["panels"]
                    ],
                }
            ),
            encoding="utf-8",
        )
        assert cli.main(["retrieval-b1-commit", good_pack["bundle_zip"], str(rf), "--ledger", str(cli_ledger)]) == 0
    assert cli.main(["retrieval-b1-seal", good_pack["bundle_zip"], "--ledger", str(cli_ledger)]) == 0
    out_v = tmp_path / "b1_out.json"
    rc = cli.main(
        [
            "retrieval-b1-score",
            good_pack["bundle_zip"],
            "--key",
            good_pack["key_path"],
            "--commitment",
            good_pack["commitment_path"],
            "--ledger",
            str(cli_ledger),
            "--eval-spec",
            str(spec_p),
            "--out",
            str(out_v),
        ]
    )
    assert rc == 0 and out_v.is_file()
    scored = json.loads(out_v.read_text(encoding="utf-8"))
    assert scored["b1_review"]["passed"] is True and scored["b1_review"]["passing_readers"] == 2


def test_reference_segment_gt_handles_surface_volume_trailing_stride_padding():
    """Regression (#103): handle surface-volume shape (gh*stride, gw*stride) > tifxyz.pixel_shape."""
    # Grid (12, 14) @ stride 20 -> pixel_shape=(221, 261), while published surface_volume is (240, 280)
    ref_mesh = plane_mesh(12, 14, 20.0, origin=(120.0, 20.0, 30.0))
    assert ref_mesh.pixel_shape == (221, 261)
    sv_hw = (240, 280)
    sup = np.zeros(sv_hw, dtype=bool)
    ink = np.zeros(sv_hw, dtype=bool)
    sup[20:140, 20:160] = True
    ink[40:100, 40:120] = True
    rng = np.random.default_rng(9)
    pub = np.clip(np.where(ink, 0.85, 0.15) + rng.normal(0, 0.02, sv_hw), 0, 1).astype(np.float32)

    ref_gt = reval.ReferenceSegmentGT(
        "20260220213127-w00",
        ref_mesh,
        ink,
        sup,
        published_pred_hw={"unet_family_mean": pub},
    )
    assert ref_gt.valid_surface_hw.shape == sv_hw
    assert not ref_gt.valid_surface_hw[221:, :].any()
    assert not ref_gt.valid_surface_hw[:, 261:].any()
    assert np.isnan(ref_gt.z_coords_hw[221:, :]).all()
    assert np.isnan(ref_gt.z_coords_hw[:, 261:]).all()
    assert ref_gt.valid_surface_hw[:220, :260].all()

    # Project a piece spanning the full ref plane (15x18 @ stride 16 -> 224x272 vox) with float16 cache
    piece_mesh = plane_mesh(15, 18, 16.0, origin=(121.0, 20.0, 30.0))
    pgt = reval.project_piece_to_reference_segments(piece_mesh, [ref_gt], max_distance_vox=8.0)
    pub_on_p = reval.project_published_predictions_to_piece(pgt, [ref_gt], model_key="unet_family_mean")
    assert pub_on_p is not None
    p_hw = piece_mesh.pixel_shape
    cache = {
        "p0": {
            "model_fwd": {"unet_family_mean": np.nan_to_num(pub_on_p, nan=0.1).astype(np.float16)},
            "model_rev": {"unet_family_mean": np.full(p_hw, 0.15, dtype=np.float16)},
            "model_supports_fwd": {"unet_family_mean": np.ones(p_hw, dtype=bool)},
            "model_supports_rev": {"unet_family_mean": np.ones(p_hw, dtype=bool)},
        }
    }
    dense = reval.evaluate_dense_herculex_vs_published(
        ["unet_family_mean"], [ref_gt], cache, {"p0": pgt}, z_range=(20.0, 300.0)
    )
    assert dense["whole_u5_sheet_coverage"] > 0.80
    assert dense["models"]["unet_family_mean"]["dense_pearson_corr_forward"] > 0.95
    p1 = reval.compute_per_patch_sparse_label_metrics(
        ["unet_family_mean"], [ref_gt], cache, {"p0": pgt}, z_range=(20.0, 300.0)
    )
    assert p1["patch_count"] == 1 and p1["patches"][0]["patch_coverage"] > 0.90
