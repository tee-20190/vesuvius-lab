"""CPU-only tests for the zero-dependency local HTML review dashboard & CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vesuvius_lab import cli, review_viewer, storage


def _write_dummy_png(path: Path, width: int, height: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 1] = 128
    Image.fromarray(arr).save(path)
    return path


def _assert_zero_external_urls(html_text: str) -> None:
    # Allow only the standard SVG XML namespace URI; forbid any CDN/external asset URLs.
    cleaned = html_text.replace("http://www.w3.org/2000/svg", "")
    assert not re.search(r"https?://", cleaned), "External URL / CDN link leaked into local review HTML!"


def test_step3a_hunt_dashboard_relative_and_inline(tmp_path: Path):
    run_dir = tmp_path / "hunt1-PHerc0846A-z4350"
    _write_dummy_png(run_dir / "candidates" / "rank01_score72.5_c1.png", 5 * 128, 128)
    _write_dummy_png(run_dir / "candidates" / "rank02_score55.1_c2.png", 5 * 128, 128)
    summary = {
        "run_id": "hunt1-PHerc0846A-z4350",
        "target": {
            "sample_id": "PHerc0846A",
            "volume_id": "20250728152254",
            "pixel_size_um": 9.362,
        },
        "normal_convention": "col_cross_row",
        "pixel_convention": "node",
        "herculex_units": ["rows-0011-0023"],
        "candidate_strip_panel_order": [
            "ct_mid",
            "hecate",
            "unet",
            "directional_consensus",
            "opposite_mean",
        ],
        "top_candidates": [
            {
                "candidate_id": "c1",
                "unit": "rows-0011-0023",
                "piece": "piece-0001</script><img onerror=1>",
                "face": "+n@dz-2",
                "y0": 100,
                "x0": 200,
                "size_px": 2136,
                "target_area_cm2": 4.0,
                "actual_area_cm2": 3.9989,
                "clamped_to_piece": False,
                "score": 72.5,
                "cross_arch_corr": 0.81,
                "polarity_margin_on_ink": 0.42,
                "stroke_components": 14,
                "stroke_coherence": 0.88,
                "ink_area_frac": 0.055,
                "papyrus_coverage": 0.92,
                "merged_variants": 3,
                "strip_png": "rank01_score72.5_c1.png",
            },
            {
                "candidate_id": "c2",
                "unit": "rows-0011-0023",
                "piece": "piece-0002",
                "face": "-n@dz+0",
                "y0": 50,
                "x0": 60,
                "size_px": 1068,
                "target_area_cm2": 1.0,
                "actual_area_cm2": 0.9997,
                "clamped_to_piece": False,
                "score": 55.1,
                "cross_arch_corr": 0.64,
                "polarity_margin_on_ink": 0.25,
                "stroke_components": 8,
                "stroke_coherence": 0.72,
                "ink_area_frac": 0.031,
                "papyrus_coverage": 0.84,
                "merged_variants": 1,
                "strip_png": "rank02_score55.1_c2.png",
            },
        ],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rep = review_viewer.render_review_dashboard(run_dir)
    assert rep["ok"] and rep["run_kind"] == "step3a_hunt" and rep["image_count"] == 2
    html_text = Path(rep["output_html"]).read_text(encoding="utf-8")
    _assert_zero_external_urls(html_text)
    assert "candidates/rank01_score72.5_c1.png" in html_text
    assert "</script><img onerror=1>" not in html_text  # JSON script breakout escaped
    assert "innerHTML" not in html_text  # Safe DOM textContent construction only
    assert "td.textContent" in html_text
    for token in ("leftLayer", "rightLayer", "zoomRange", "brightRange", "contrastRange", "scaleLeft", "roiLeft", "4 cm²"):
        assert token in html_text

    # Inline base64 mode embeds PNGs directly
    out_inline = tmp_path / "portable_review.html"
    rep_in = review_viewer.render_review_dashboard(run_dir, out_path=out_inline, inline_images=True)
    assert rep_in["inline_images"] is True
    in_text = out_inline.read_text(encoding="utf-8")
    _assert_zero_external_urls(in_text)
    assert "data:image/png;base64," in in_text


def test_step3b_deep_verify_dashboard_svg_and_zero_blind_key_leakage(tmp_path: Path):
    run_dir = tmp_path / "verify-PHerc0846A-piece0001"
    _write_dummy_png(run_dir / "visuals" / "multimodel_contact_sheet.png", 384, 384)
    _write_dummy_png(run_dir / "visuals" / "ct_cross_section_peak1.png", 512, 256)

    # Place a sealed blind_key.json beside summary.json — viewer MUST NEVER read or leak it!
    (run_dir / "blind_key.json").write_text(
        json.dumps({"secret": "SECRET_BLIND_KEY_TOKEN_999", "panels": [{"panel_id": "deadbeef01234567", "condition": "real_peak_face"}]}),
        encoding="utf-8",
    )
    depth_curve = {
        "analysis": {
            "peak_shift_vox": -1,
            "face_asymmetry_ratio": 9.5,
            "on_to_off_sheet_ratio": 2.4,
            "on_to_off_sheet_air_ratio": 120.0,
            "verified_air_off_sheet_shifts": [-20],
            "adjacent_wrap_off_sheet_shifts": [20],
            "fwhm_vox": 4.2,
            "depth_control_passed": True,
        },
        "curve": [
            {"shift_vox": -20, "is_off_sheet": True, "directional_mean_fwd": 0.002, "directional_mean_opp": 0.001, "mean_ct": 40.0, "air_frac": 0.96},
            {"shift_vox": -2, "is_off_sheet": False, "directional_mean_fwd": 0.19, "directional_mean_opp": 0.02, "mean_ct": 152.0, "air_frac": 0.04},
            {"shift_vox": -1, "is_off_sheet": False, "directional_mean_fwd": 0.24, "directional_mean_opp": 0.025, "mean_ct": 165.0, "air_frac": 0.02},
            {"shift_vox": 0, "is_off_sheet": False, "directional_mean_fwd": 0.18, "directional_mean_opp": 0.02, "mean_ct": 158.0, "air_frac": 0.03},
            {"shift_vox": 20, "is_off_sheet": True, "directional_mean_fwd": 0.20, "directional_mean_opp": 0.05, "mean_ct": 150.0, "air_frac": 0.08},
        ],
    }
    (run_dir / "depth_curve.json").write_text(json.dumps(depth_curve, indent=2), encoding="utf-8")
    summary = {
        "run_id": "verify-PHerc0846A-piece0001",
        "mode": "step3b_deep_verify",
        "target": {"sample_id": "PHerc0846A", "volume_id": "20250728152254", "pixel_size_um": 9.362},
        "mesh": {"piece": "piece-0001", "content_sha256": "a" * 64},
        "conventions": {"face": "+n", "normal_convention": "col_cross_row"},
        "roi": {"bounds": [0, 2136, 0, 2136], "width_px": 2136, "actual_area_cm2": 3.9989},
        "tta": 4,
        "depth_autofocus": depth_curve["analysis"],
        "multimodel_summary": {
            "models": {
                "argus_v3": {
                    "forward": {"mean": 0.30, "p95": 0.85, "frac_ge_030": 0.22},
                    "opposite": {"mean": 0.04},
                    "off_sheet": {"mean": 0.003},
                },
                "studio_softloss_20261023": {
                    "forward": {"mean": 0.28, "p95": 0.88, "frac_ge_030": 0.20},
                    "opposite": {"mean": 0.03},
                    "off_sheet": {"mean": 0.002},
                },
            },
            "pairwise_corr_forward": {
                "argus_v3": {"argus_v3": 1.0, "studio_softloss_20261023": 0.84},
                "studio_softloss_20261023": {"argus_v3": 0.84, "studio_softloss_20261023": 1.0},
            },
            "consensus": {"stroke_components": 18},
        },
        "blinded_review": {
            "panel_count": 10,
            "bundle_sha256": "b" * 64,
            "key_sha256": "c" * 64,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rep = review_viewer.render_review_dashboard(run_dir)
    assert rep["ok"] and rep["run_kind"] == "step3b_deep_verify" and rep["image_count"] == 2
    html_text = Path(rep["output_html"]).read_text(encoding="utf-8")
    _assert_zero_external_urls(html_text)
    assert "<svg" in html_text and "off-sheet (verified air)" in html_text and "off-sheet (adjacent wrap)" in html_text
    assert "120.00x" in html_text and "2.40x" in html_text
    assert "studio_softloss_20261023" in html_text and "0.840" in html_text
    assert "SECRET_BLIND_KEY_TOKEN_999" not in html_text
    assert "deadbeef01234567" not in html_text


def test_review_viewer_blocks_repo_writes_and_cli_works(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    run_dir = tmp_path / "hunt_cli"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(
        json.dumps({"run_id": "hunt_cli", "target": {"sample_id": "PHerc0175A", "pixel_size_um": 8.64}, "top_candidates": []}),
        encoding="utf-8",
    )

    # Writing inside the git repo is refused (INVARIANTS.md rule 1)
    with pytest.raises(ValueError, match="inside git repository"):
        review_viewer.render_review_dashboard(run_dir, out_path=storage.REPO_ROOT / "bad_review.html")

    # CLI subcommand `vesuvius-lab render-review` succeeds and prints JSON receipt
    rc = cli.main(["render-review", str(run_dir), "--title", "Custom Hunt Check"])
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["ok"] is True and receipt["run_kind"] == "step3a_hunt"
    out_file = Path(receipt["output_html"])
    assert out_file.is_file() and "Custom Hunt Check" in out_file.read_text(encoding="utf-8")
