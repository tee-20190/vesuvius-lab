"""Unit tests for vesuvius_lab.fast_blind and scripts/fast_blind_pack.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from vesuvius_lab import fast_blind as fb


def _load_fast_blind_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "fast_blind_pack.py"
    spec = importlib.util.spec_from_file_location("fast_blind_pack_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tile_shuffle_preserves_exact_histogram_and_breaks_spatial_correlation() -> None:
    rng = np.random.default_rng(7)
    img = np.zeros((256, 256), dtype=np.uint8)
    img[:128, :128] = rng.integers(150, 255, size=(128, 128), dtype=np.uint8)
    shuf = fb.tile_shuffle(img, block_px=32, seed=11)
    assert np.array_equal(np.sort(img.ravel()), np.sort(shuf.ravel()))
    assert not np.array_equal(img, shuf)


def test_build_and_score_fast_blind_pack_end_to_end_with_blank_controls_and_provenance(tmp_path: Path) -> None:
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    cand_map = maps_dir / "cand.tif"
    rev_map = maps_dir / "rev.tif"
    blank_map = maps_dir / "blank.tif"
    pos_map = maps_dir / "pos.tif"
    tifffile.imwrite(cand_map, np.full((512, 512), 180, dtype=np.uint8))
    tifffile.imwrite(rev_map, np.full((512, 512), 20, dtype=np.uint8))
    tifffile.imwrite(blank_map, np.full((512, 512), 35, dtype=np.uint8))
    tifffile.imwrite(pos_map, np.full((512, 512), 220, dtype=np.uint8))

    panels = [
        fb.PanelSpec(
            "cand_w1", "candidate_forward", cand_map, 0, 0, window_px=256,
            scroll="PHerc0813", mesh="m1", shift=-2, polarity="rev", model_name="step500",
        ),
        fb.PanelSpec(
            "cand_w2", "candidate_forward", rev_map, 0, 0, window_px=256,
            scroll="PHerc1203", mesh="m2", shift=0, polarity="fwd", model_name="step500",
        ),
        fb.PanelSpec("ctrl_rev", "control_reversed", rev_map, 0, 0, window_px=256, scroll="PHerc0813", polarity="fwd"),
        fb.PanelSpec("ctrl_blank", "control_blank", blank_map, 0, 0, window_px=256, scroll="PHerc0358", polarity="fwd"),
        fb.PanelSpec("pos_1", "positive_anchor", pos_map, 0, 0, window_px=256, scroll="PHerc0846B", polarity="fwd"),
        fb.PanelSpec("pos_2", "positive_anchor", pos_map, 0, 0, window_px=256, scroll="PHerc0846B", polarity="fwd"),
    ]
    report = fb.build_fast_blind_pack(
        "test_pack",
        panels,
        readers_root=tmp_path / "readers",
        key_dir=tmp_path / "keys",
        scale=0.5,
        seed=123,
    )
    key_path = Path(report["key_path"])
    assert key_path.is_file()
    key = json.loads(key_path.read_text(encoding="utf-8"))
    # Reader folders must have zero key files and zero leaked metadata (shift/mesh/source paths)
    assert not (tmp_path / "readers" / "test_pack" / "key.json").exists()
    cand_sha = hashlib.sha256(cand_map.read_bytes()).hexdigest()

    verdict_paths: list[Path] = []
    for slot, family in (("reader_a", "claude"), ("reader_b", "codex")):
        rdir = Path(report["reader_dirs"][slot])
        readme_txt = (rdir / "README.txt").read_text(encoding="utf-8")
        prompt_txt = (rdir / "PROMPT.txt").read_text(encoding="utf-8")
        assert "disjoint non-candidate papyrus" in readme_txt
        assert "tile-shuffled" not in readme_txt
        assert "step500" not in readme_txt and "PHerc0813" not in readme_txt
        assert "histogram" in prompt_txt

        tpl = json.loads((rdir / "verdict_template.json").read_text(encoding="utf-8"))
        tpl["reader_id"] = f"{family}-01"
        tpl["model_family"] = family
        mapping = key["readers"][slot]["panels"]
        for pid, meta in mapping.items():
            # Verify unmarked PNG is linear grayscale mode L
            with Image.open(rdir / "panels" / f"{pid}.png") as im:
                assert im.mode == "L"
            if meta["source_id"] == "cand_w1":
                assert meta["shift"] == -2
                assert meta["polarity"] == "rev"
                assert meta["source_map_path"] == str(cand_map)
                assert meta["source_map_sha256"] == cand_sha
                assert meta["model_name"] == "step500"
            if meta["category"] == "positive_anchor":
                tpl["panels"][pid]["score"] = 3
            elif meta["source_id"] == "cand_w1":
                tpl["panels"][pid]["score"] = 2
            else:
                tpl["panels"][pid]["score"] = 0
        vp = rdir / "verdict.json"
        vp.write_text(json.dumps(tpl), encoding="utf-8")
        verdict_paths.append(vp)

    scored = fb.score_fast_blind_pack(key_path, verdict_paths)
    assert scored["calibrated_reader_count"] == 2
    assert scored["promoted_candidates"] == ["cand_w1"]
    assert scored["candidates"]["cand_w1"]["decision"] == "PROMOTE_TO_FORMAL_CANDIDATE"
    assert scored["candidates"]["cand_w2"]["decision"] == "REJECT_EXPLORATORY"
    # Both control_reversed and control_blank must be counted in negative_scores
    assert len(scored["readers"][0]["negative_scores"]) == 2

    # Calling control_blank == 3 must fail reader calibration
    bad_v = json.loads(verdict_paths[0].read_text(encoding="utf-8"))
    blank_pid = next(
        pid for pid, m in key["readers"]["reader_a"]["panels"].items() if m["category"] == "control_blank"
    )
    bad_v["panels"][blank_pid]["score"] = 3
    bad_vp = tmp_path / "bad_verdict.json"
    bad_vp.write_text(json.dumps(bad_v), encoding="utf-8")
    bad_scored = fb.score_fast_blind_pack(key_path, [bad_vp])
    assert bad_scored["readers"][0]["calibrated"] is False
    assert bad_scored["readers"][0]["negative_false_calls_eq3"] == 1


def test_wave_panels_uses_disjoint_blank_controls_by_default_and_shuffled_fallback(tmp_path: Path) -> None:
    mod = _load_fast_blind_script()

    pipe_out = tmp_path / "pipe_out"
    maps = pipe_out / "maps"
    maps.mkdir(parents=True)
    for name in (
        "mesh_hit_forward_reader-v3_raw.tif",
        "mesh_hit_reversed_reader-v3_raw.tif",
        "mesh_bg_forward_reader-v3_raw.tif",
    ):
        tifffile.imwrite(maps / name, np.full((64, 64), 40, dtype=np.uint8))
    (pipe_out / "results.json").write_text(
        json.dumps(
            {
                "mesh_hit": {"scroll": "PHerc0826"},
                "mesh_bg": {
                    "scroll": "PHerc0191",
                    "statistics": {
                        "window_px": 64,
                        "best_windows": [
                            {"row": 0, "col": 0, "interior_px": 1000, "share_fwd": 0.0, "share_rev": 0.0},
                            {"row": 512, "col": 512, "interior_px": 2000, "share_fwd": 0.0, "share_rev": 0.0},
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (pipe_out / "gates_summary.json").write_text(
        json.dumps(
            {
                "windows": 2,
                "gate1_pass": 2,
                "gate2_pass": 1,
                "rows": [
                    {
                        "label": "mesh_hit_r0_c0",
                        "gate1": {"pass": True, "forward_peak_shift": 1, "forward_peak_share": 0.08, "reversed_max_share": 0.02},
                        "gate2": {"mesh": "mesh_hit", "scroll": "PHerc0826", "row": 0, "col": 0, "ratio": 2.4, "pass": True},
                    },
                    {
                        "label": "mesh_hit_r512_c0",
                        "gate1": {"pass": True, "forward_peak_shift": 0, "forward_peak_share": 0.12, "reversed_max_share": 0.04},
                        "gate2": {"mesh": "mesh_hit", "scroll": "PHerc0826", "row": 512, "col": 0, "ratio": 1.7, "pass": False},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # Default mode: genuine disjoint blank-patch controls, zero tile-shuffles!
    panels = mod._wave_panels_from_pipelines([pipe_out], tmp_path)
    cands = [p for p in panels if p.category == "candidate_forward"]
    blanks = [p for p in panels if p.category == "control_blank"]
    shufs = [p for p in panels if p.category == "control_shuffled"]
    assert {p.source_id for p in cands} == {"mesh_hit_r0_c0", "mesh_hit_r512_c0"}
    assert len(shufs) == 0
    assert len(blanks) == 1
    assert blanks[0].mesh == "mesh_bg"
    assert (blanks[0].row, blanks[0].col) == (512, 512)  # preferred clean interior window

    # Explicit legacy fallback: shuffled mode still works if requested
    panels_shuf = mod._wave_panels_from_pipelines([pipe_out], tmp_path, negative_control_mode="shuffled")
    shufs_legacy = [p for p in panels_shuf if p.category == "control_shuffled"]
    assert len(shufs_legacy) == 1 and shufs_legacy[0].mesh == "mesh_bg"


def test_wave_panels_routes_optimal_shift_window_crops_and_preserves_mesh_coords(tmp_path: Path) -> None:
    mod = _load_fast_blind_script()
    pipe_out = tmp_path / "pipe_opt"
    maps = pipe_out / "maps"
    opt_dir = maps / "optimal_shift"
    opt_dir.mkdir(parents=True)

    # Shift=0 full-patch maps have value 50; optimal-shift (-2) pre-cropped 128x128 window map has value 210!
    tifffile.imwrite(maps / "m813_forward_step500_raw.tif", np.full((768, 768), 30, dtype=np.uint8))
    tifffile.imwrite(maps / "m813_reversed_step500_raw.tif", np.full((768, 768), 50, dtype=np.uint8))
    tifffile.imwrite(maps / "m_blank_forward_step500_raw.tif", np.full((768, 768), 15, dtype=np.uint8))
    tifffile.imwrite(maps / "m_blank_reversed_step500_raw.tif", np.full((768, 768), 15, dtype=np.uint8))

    opt_prim = opt_dir / "m813_r512_c0_shift-2_reversed_step500_raw.tif"
    opt_ctrl = opt_dir / "m813_r512_c0_shift-2_forward_step500_raw.tif"
    tifffile.imwrite(opt_prim, np.full((128, 128), 210, dtype=np.uint8))
    tifffile.imwrite(opt_ctrl, np.full((128, 128), 25, dtype=np.uint8))

    pos_fwd = tmp_path / "pos_fwd.tif"
    pos_rev = tmp_path / "pos_rev.tif"
    tifffile.imwrite(pos_fwd, np.full((3000, 3000), 190, dtype=np.uint8))
    tifffile.imwrite(pos_rev, np.full((3000, 3000), 10, dtype=np.uint8))

    (pipe_out / "results.json").write_text(
        json.dumps(
            {
                "m813": {
                    "scroll": "PHerc0813",
                    "primary_model": "step500",
                    "map_paths": {
                        "forward": "maps/m813_forward_step500_raw.tif",
                        "reversed": "maps/m813_reversed_step500_raw.tif",
                    },
                    "statistics": {"window_px": 128},
                },
                "m_blank": {
                    "scroll": "PHerc0358",
                    "primary_model": "step500",
                    "map_paths": {
                        "forward": "maps/m_blank_forward_step500_raw.tif",
                        "reversed": "maps/m_blank_reversed_step500_raw.tif",
                    },
                    "statistics": {"window_px": 128},
                },
            }
        ),
        encoding="utf-8",
    )
    (pipe_out / "gates_summary.json").write_text(
        json.dumps(
            {
                "windows": 1,
                "gate1_pass": 1,
                "gate2_pass": 1,
                "rows": [
                    {
                        "label": "m813_r512_c0",
                        "margin": 384,
                        "polarity": "rev",
                        "best_shift": -2,
                        "primary_model": "step500",
                        "optimal_shift_map": {
                            "best_shift": -2,
                            "polarity": "rev",
                            "model": "step500",
                            "primary_map_path": "maps/optimal_shift/m813_r512_c0_shift-2_reversed_step500_raw.tif",
                            "control_map_path": "maps/optimal_shift/m813_r512_c0_shift-2_forward_step500_raw.tif",
                            "crop_origin": [512, 0],
                            "window_px": 128,
                            "is_window_crop": True,
                        },
                        "gate1": {"pass": True, "polarity": "rev", "forward_peak_shift": -2, "forward_peak_share": 0.06, "reversed_max_share": 0.01},
                        "gate2": {"mesh": "m813", "scroll": "PHerc0813", "row": 512, "col": 0, "polarity": "rev", "ratio": 4.4, "pass": True},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    panels_opt = mod._wave_panels_from_pipelines(
        [pipe_out],
        tmp_path,
        prefer_optimal_shift=True,
        positive_anchor_fwd=pos_fwd,
        positive_anchor_rev=pos_rev,
    )
    cand = next(p for p in panels_opt if p.category == "candidate_forward")
    ctrl = next(p for p in panels_opt if p.source_id == "m813_r512_c0__reversed")
    assert cand.map_path == opt_prim
    assert cand.shift == -2
    assert cand.polarity == "rev"
    assert cand.map_is_window_crop is True
    assert (cand.row, cand.col) == (512, 0)
    assert ctrl.map_path == opt_ctrl and ctrl.shift == -2 and ctrl.polarity == "fwd"

    # Build pack and verify PNG pixels come from the 210 optimal-shift crop (NOT zero!) while key preserves row=512, col=0
    rep = fb.build_fast_blind_pack(
        "opt_pack",
        panels_opt,
        readers_root=tmp_path / "readers",
        key_dir=tmp_path / "keys",
        scale=1.0,
        seed=42,
    )
    key = json.loads(Path(rep["key_path"]).read_text(encoding="utf-8"))
    slot_map = key["readers"]["reader_a"]["panels"]
    cand_pid, cand_meta = next((pid, m) for pid, m in slot_map.items() if m["source_id"] == "m813_r512_c0")
    assert cand_meta["row"] == 512 and cand_meta["col"] == 0
    assert cand_meta["shift"] == -2 and cand_meta["polarity"] == "rev"
    assert cand_meta["map_is_window_crop"] is True
    assert cand_meta["source_map_sha256"] == hashlib.sha256(opt_prim.read_bytes()).hexdigest()
    arr = np.asarray(Image.open(Path(rep["reader_dirs"]["reader_a"]) / "panels" / f"{cand_pid}.png"))
    assert arr.shape == (128, 128) and int(arr.mean()) == 210

    # With prefer_optimal_shift=False, falls back to shift=0 full-patch map
    panels_s0 = mod._wave_panels_from_pipelines(
        [pipe_out],
        tmp_path,
        prefer_optimal_shift=False,
        positive_anchor_fwd=pos_fwd,
        positive_anchor_rev=pos_rev,
    )
    cand0 = next(p for p in panels_s0 if p.category == "candidate_forward")
    assert cand0.map_path == maps / "m813_reversed_step500_raw.tif"
    assert cand0.shift == 0 and cand0.map_is_window_crop is False


def test_wave_panels_prefer_autofocus_routes_autofocus_maps_and_preserves_coords(tmp_path: Path) -> None:
    mod = _load_fast_blind_script()
    pipe_out = tmp_path / "pipe_af"
    maps = pipe_out / "maps"
    opt_dir = maps / "optimal_shift"
    af_dir = maps / "autofocus"
    opt_dir.mkdir(parents=True)
    af_dir.mkdir(parents=True)

    # Shift=0 full patch = 40; optimal-shift crop = 140; autofocus crop = 225 (control = 18)
    tifffile.imwrite(maps / "m826_forward_step500_raw.tif", np.full((768, 768), 40, dtype=np.uint8))
    tifffile.imwrite(maps / "m826_reversed_step500_raw.tif", np.full((768, 768), 20, dtype=np.uint8))
    tifffile.imwrite(maps / "m_blank_forward_step500_raw.tif", np.full((768, 768), 12, dtype=np.uint8))
    tifffile.imwrite(maps / "m_blank_reversed_step500_raw.tif", np.full((768, 768), 12, dtype=np.uint8))

    opt_prim = opt_dir / "m826_r0_c512_shift-1_forward_step500_tta-d4_raw.tif"
    opt_ctrl = opt_dir / "m826_r0_c512_shift-1_reversed_step500_tta-d4_raw.tif"
    tifffile.imwrite(opt_prim, np.full((128, 128), 140, dtype=np.uint8))
    tifffile.imwrite(opt_ctrl, np.full((128, 128), 22, dtype=np.uint8))

    af_prim = af_dir / "m826_r0_c512_autofocus_forward_step500_tta-d4_raw.tif"
    af_ctrl = af_dir / "m826_r0_c512_autofocus_reversed_step500_tta-d4_raw.tif"
    tifffile.imwrite(af_prim, np.full((128, 128), 225, dtype=np.uint8))
    tifffile.imwrite(af_ctrl, np.full((128, 128), 18, dtype=np.uint8))

    pos_fwd = tmp_path / "pos_fwd.tif"
    pos_rev = tmp_path / "pos_rev.tif"
    tifffile.imwrite(pos_fwd, np.full((3000, 3000), 190, dtype=np.uint8))
    tifffile.imwrite(pos_rev, np.full((3000, 3000), 10, dtype=np.uint8))

    (pipe_out / "results.json").write_text(
        json.dumps(
            {
                "m826": {
                    "scroll": "PHerc0826",
                    "primary_model": "step500",
                    "map_paths": {
                        "forward": "maps/m826_forward_step500_raw.tif",
                        "reversed": "maps/m826_reversed_step500_raw.tif",
                    },
                    "statistics": {"window_px": 128},
                },
                "m_blank": {
                    "scroll": "PHerc0358",
                    "primary_model": "step500",
                    "map_paths": {
                        "forward": "maps/m_blank_forward_step500_raw.tif",
                        "reversed": "maps/m_blank_reversed_step500_raw.tif",
                    },
                    "statistics": {"window_px": 128},
                },
            }
        ),
        encoding="utf-8",
    )
    (pipe_out / "gates_summary.json").write_text(
        json.dumps(
            {
                "windows": 1,
                "gate1_pass": 1,
                "gate2_pass": 1,
                "rows": [
                    {
                        "label": "m826_r0_c512",
                        "margin": 384,
                        "polarity": "fwd",
                        "best_shift": -1,
                        "primary_model": "step500",
                        "optimal_shift_map": {
                            "best_shift": -1,
                            "polarity": "fwd",
                            "model": "step500",
                            "primary_map_path": "maps/optimal_shift/m826_r0_c512_shift-1_forward_step500_tta-d4_raw.tif",
                            "control_map_path": "maps/optimal_shift/m826_r0_c512_shift-1_reversed_step500_tta-d4_raw.tif",
                            "crop_origin": [0, 512],
                            "window_px": 128,
                            "is_window_crop": True,
                        },
                        "autofocus": {
                            "anchor_shift": -1,
                            "polarity": "fwd",
                            "model": "step500",
                            "primary_map_path": "maps/autofocus/m826_r0_c512_autofocus_forward_step500_tta-d4_raw.tif",
                            "control_map_path": "maps/autofocus/m826_r0_c512_autofocus_reversed_step500_tta-d4_raw.tif",
                            "crop_origin": [0, 512],
                            "window_px": 128,
                            "is_window_crop": True,
                        },
                        "gate1": {"pass": True, "polarity": "fwd", "forward_peak_shift": -1, "forward_peak_share": 0.06, "reversed_max_share": 0.01},
                        "gate2": {"mesh": "m826", "scroll": "PHerc0826", "row": 0, "col": 512, "polarity": "fwd", "ratio": 5.5, "pass": True},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # With prefer_autofocus=True -> routes to autofocus map (225) and matched autofocus control (18)
    panels_af = mod._wave_panels_from_pipelines(
        [pipe_out],
        tmp_path,
        prefer_optimal_shift=True,
        prefer_autofocus=True,
        positive_anchor_fwd=pos_fwd,
        positive_anchor_rev=pos_rev,
    )
    cand_af = next(p for p in panels_af if p.category == "candidate_forward")
    ctrl_af = next(p for p in panels_af if p.source_id == "m826_r0_c512__reversed")
    assert cand_af.map_path == af_prim and ctrl_af.map_path == af_ctrl
    assert (cand_af.row, cand_af.col) == (0, 512)
    assert cand_af.map_is_window_crop is True
    assert "[autofocus anchor=-1]" in cand_af.note

    rep = fb.build_fast_blind_pack(
        "af_pack",
        panels_af,
        readers_root=tmp_path / "readers",
        key_dir=tmp_path / "keys",
        scale=1.0,
        seed=99,
    )
    key = json.loads(Path(rep["key_path"]).read_text(encoding="utf-8"))
    slot_map = key["readers"]["reader_a"]["panels"]
    cand_pid, cand_meta = next((pid, m) for pid, m in slot_map.items() if m["source_id"] == "m826_r0_c512")
    assert cand_meta["row"] == 0 and cand_meta["col"] == 512
    assert cand_meta["source_map_sha256"] == hashlib.sha256(af_prim.read_bytes()).hexdigest()
    arr = np.asarray(Image.open(Path(rep["reader_dirs"]["reader_a"]) / "panels" / f"{cand_pid}.png"))
    assert arr.shape == (128, 128) and int(arr.mean()) == 225

    # Default (prefer_autofocus=False) remains backward-compatible and selects optimal-shift map (140)
    panels_opt = mod._wave_panels_from_pipelines(
        [pipe_out],
        tmp_path,
        positive_anchor_fwd=pos_fwd,
        positive_anchor_rev=pos_rev,
    )
    cand_opt = next(p for p in panels_opt if p.category == "candidate_forward")
    assert cand_opt.map_path == opt_prim


def test_adhesion_hn_controls_scoring_calibration_and_readme_neutrality(tmp_path: Path) -> None:
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    for name, val in (
        ("cand.tif", 190),
        ("rev.tif", 30),
        ("blank.tif", 35),
        ("hn1.tif", 160),
        ("hn2.tif", 150),
        ("pos.tif", 220),
    ):
        tifffile.imwrite(maps_dir / name, np.full((128, 128), val, dtype=np.uint8))

    common = {
        "window_px": 128,
        "map_is_window_crop": True,
        "model_name": "argus_v2_step800+r3_v2_step600",
        "is_upright": True,
        "orientation_tag": "upright:neg_z_down",
        "fusion_method": "fused-mean",
    }
    panels = [
        fb.PanelSpec("cand_w1", "candidate_forward", maps_dir / "cand.tif", 0, 0, scroll="PHerc0257", mesh="m_cand", polarity="fwd", **common),
        fb.PanelSpec("cand_w1__reversed", "control_reversed", maps_dir / "rev.tif", 0, 0, scroll="PHerc0257", mesh="m_cand", polarity="rev", **common),
        fb.PanelSpec("bg_blank", "control_blank", maps_dir / "blank.tif", 0, 0, scroll="PHerc0191", mesh="m_bg", polarity="fwd", **common),
        fb.PanelSpec("hn_decoy_1", fb.ADHESION_HN_CONTROL_CATEGORY, maps_dir / "hn1.tif", 0, 0, scroll="PHerc0826", mesh="m_hn1", polarity="fwd", **common),
        fb.PanelSpec("hn_decoy_2", fb.ADHESION_HN_CONTROL_CATEGORY, maps_dir / "hn2.tif", 2048, 0, scroll="PHerc1203", mesh="m_hn2", polarity="fwd", **common),
        fb.PanelSpec("pos_1", "positive_anchor", maps_dir / "pos.tif", 512, 2048, scroll="PHerc0846B", mesh="awarded", polarity="fwd", **common),
        fb.PanelSpec("pos_2", "positive_anchor", maps_dir / "pos.tif", 2560, 2048, scroll="PHerc0846B", mesh="awarded", polarity="fwd", **common),
    ]
    rep = fb.build_fast_blind_pack(
        "neutral_wave_test",
        panels,
        readers_root=tmp_path / "readers",
        key_dir=tmp_path / "keys",
        scale=1.0,
        seed=7,
        strict_symmetry=True,
    )
    assert rep["symmetry_audit"]["passed"] is True
    assert rep["counts_by_category"][fb.ADHESION_HN_CONTROL_CATEGORY] == 2
    assert fb.ADHESION_HN_CONTROL_CATEGORY not in fb.NEGATIVE_CONTROL_CATEGORIES

    key_path = Path(rep["key_path"])
    key = json.loads(key_path.read_text(encoding="utf-8"))

    # Reader A scores hn_decoy_1 == 2 (remains calibrated under track-only default, flags tied candidate!),
    # Reader B scores both adhesion HNs == 0 and candidate == 3 (strictly beats adhesion HN).
    vpaths: list[Path] = []
    for slot, family, cand_sc, hn1_sc in (("reader_a", "claude", 2, 2), ("reader_b", "codex", 3, 0)):
        rdir = Path(rep["reader_dirs"][slot])
        readme = (rdir / "README.txt").read_text(encoding="utf-8")
        assert "and verified false-positive artifact controls" in readme
        assert "PHerc0826" not in readme and "PHerc1203" not in readme and "PHerc0257" not in readme
        tpl = json.loads((rdir / "verdict_template.json").read_text(encoding="utf-8"))
        tpl["reader_id"] = f"{family}-1"
        tpl["model_family"] = family
        for pid, meta in key["readers"][slot]["panels"].items():
            if meta["category"] == "positive_anchor":
                tpl["panels"][pid]["score"] = 3
            elif meta["source_id"] == "cand_w1":
                tpl["panels"][pid]["score"] = cand_sc
            elif meta["source_id"] == "hn_decoy_1":
                tpl["panels"][pid]["score"] = hn1_sc
            else:
                tpl["panels"][pid]["score"] = 0
        vp = rdir / "verdict.json"
        vp.write_text(json.dumps(tpl), encoding="utf-8")
        vpaths.append(vp)

    scored = fb.score_fast_blind_pack(key_path, vpaths)
    assert scored["calibrated_reader_count"] == 2
    ra, rb = scored["readers"]
    # Adhesion HN stays strictly separate from negative_scores (reversed + blank = 2)
    assert len(ra["negative_scores"]) == 2
    assert ra["negative_false_calls_ge2"] == 0
    assert sorted(ra["adhesion_hn_scores"]) == [0, 2]
    assert ra["adhesion_hn_false_calls_ge2"] == 1
    assert ra["adhesion_hn_false_calls_eq3"] == 0
    assert rb["adhesion_hn_false_calls_ge2"] == 0
    # Candidate cand_w1 tied reader_a's adhesion HN score (2 <= 2), so warning must trigger!
    cinfo = scored["candidates"]["cand_w1"]
    assert cinfo["tied_adhesion_hn_warning"] is True
    assert cinfo["tied_adhesion_hn_readers"] == ["reader_a"]
    assert cinfo["families_beating_adhesion_hn"] == ["codex"]

    # Explicit max_adhesion_hn_ge2=0 fails reader_a calibration
    strict_ge2 = fb.score_fast_blind_pack(key_path, vpaths, max_adhesion_hn_ge2=0)
    assert strict_ge2["readers"][0]["calibrated"] is False
    assert any("adhesion HN control false calls >=2" in r for r in strict_ge2["readers"][0]["calibration_failures"])

    # Hard fail on adhesion HN == 3 (even with default max_adhesion_hn_ge2=None!)
    bad_v = json.loads(vpaths[0].read_text(encoding="utf-8"))
    hn_pid = next(pid for pid, m in key["readers"]["reader_a"]["panels"].items() if m["source_id"] == "hn_decoy_1")
    bad_v["panels"][hn_pid]["score"] = 3
    bad_vp = tmp_path / "bad_hn3.json"
    bad_vp.write_text(json.dumps(bad_v), encoding="utf-8")
    scored_bad = fb.score_fast_blind_pack(key_path, [bad_vp])
    assert scored_bad["readers"][0]["calibrated"] is False
    assert scored_bad["readers"][0]["adhesion_hn_false_calls_eq3"] == 1
    assert any("adhesion HN control false calls ==3" in r for r in scored_bad["readers"][0]["calibration_failures"])

    # Breaking strict symmetry on control_adhesion_hn must raise ValueError
    asym_panels = list(panels[:-1]) + [
        fb.PanelSpec("hn_asym", fb.ADHESION_HN_CONTROL_CATEGORY, maps_dir / "hn1.tif", 0, 0, window_px=128, scroll="PHerc0826", mesh="m_hn3", is_upright=False, model_name="reader_v3"),
    ]
    with pytest.raises(ValueError, match="symmetry check failed"):
        fb.build_fast_blind_pack(
            "asym_test",
            asym_panels,
            readers_root=tmp_path / "readers2",
            key_dir=tmp_path / "keys2",
            scale=1.0,
            seed=7,
            strict_symmetry=True,
        )


def test_adhesion_hn_manifest_guardrails_and_mesh_disjointness(tmp_path: Path) -> None:
    mod = _load_fast_blind_script()
    pipe_out = tmp_path / "pipe_hn"
    maps = pipe_out / "maps"
    af_dir = maps / "autofocus"
    af_dir.mkdir(parents=True)

    # Create symmetric 128x128 upright fused-mean maps for cand, two blanks, pos anchor, and adhesion HN
    for fname, val in (
        ("cand_af_prim.tif", 200),
        ("cand_af_ctrl.tif", 30),
        ("bg_shared_af.tif", 40),
        ("bg_clean_af.tif", 35),
        ("pos_af_fwd.tif", 220),
        ("pos_af_rev.tif", 25),
        ("hn_valid.tif", 165),
    ):
        tifffile.imwrite(af_dir / fname, np.full((128, 128), val, dtype=np.uint8))

    def _af_entry(prim: str, ctrl: str | None = None, row: int = 0, col: int = 0) -> dict:
        fused = {
            "method": "fused-mean",
            "model": "argus_v2+r3_v2",
            "upright_primary_map_path": f"maps/autofocus/{prim}",
            "upright_window_px": 128,
            "upright_convention": "neg_z_down",
        }
        if ctrl is not None:
            fused["upright_control_map_path"] = f"maps/autofocus/{ctrl}"
        return {
            "anchor_shift": 0,
            "polarity": "fwd",
            "model": "argus_v2",
            "crop_origin": [row, col],
            "window_px": 128,
            "is_window_crop": True,
            "fused": fused,
        }

    (pipe_out / "results.json").write_text(
        json.dumps(
            {
                "m_cand": {"scroll": "PHerc0257", "primary_model": "argus_v2", "statistics": {"window_px": 128}},
                "m_hn_overlap_bg": {
                    "scroll": "PHerc0826",
                    "primary_model": "argus_v2",
                    "statistics": {"window_px": 128},
                    "autofocus_windows": {"m_hn_overlap_bg_r0_c0": _af_entry("bg_shared_af.tif")},
                },
                "m_bg_clean": {
                    "scroll": "PHerc0191",
                    "primary_model": "argus_v2",
                    "statistics": {"window_px": 128},
                    "autofocus_windows": {"m_bg_clean_r0_c0": _af_entry("bg_clean_af.tif")},
                },
                "PHerc0846B_awarded": {
                    "scroll": "PHerc0846B",
                    "primary_model": "argus_v2",
                    "statistics": {"window_px": 128},
                    "autofocus_windows": {
                        "PHerc0846B_awarded_r2560_c2048": _af_entry("pos_af_fwd.tif", "pos_af_rev.tif", 2560, 2048),
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (pipe_out / "gates_summary.json").write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "label": "m_cand_r0_c0",
                        "polarity": "fwd",
                        "best_shift": 0,
                        "primary_model": "argus_v2",
                        "autofocus": _af_entry("cand_af_prim.tif", "cand_af_ctrl.tif"),
                        "gate1": {"pass": True, "polarity": "fwd", "forward_peak_shift": 0, "forward_peak_share": 0.08, "reversed_max_share": 0.01},
                        "gate2": {"mesh": "m_cand", "scroll": "PHerc0257", "row": 0, "col": 0, "polarity": "fwd", "ratio": 4.2, "pass": True},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Valid manifest uses m_hn_overlap_bg -> must automatically rotate m_hn_overlap_bg OUT of control_blank!
    valid_manifest = tmp_path / "adhesion_hn_valid.json"
    valid_manifest.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "source_id": "PHerc0826_hn_r0_c0",
                        "scroll": "PHerc0826",
                        "mesh": "m_hn_overlap_bg",
                        "row": 0,
                        "col": 0,
                        "window_px": 128,
                        "polarity": "fwd",
                        "map_path": str(af_dir / "hn_valid.tif"),
                        "map_is_window_crop": True,
                        "verified_blind_max_vote": 1,
                        "verified_blind_wave": "wave6",
                        "clean_distance_mm": 6.26,
                        "model_name": "argus_v2+r3_v2",
                        "is_upright": True,
                        "orientation_tag": "upright:neg_z_down",
                        "fusion_method": "fused-mean",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    panels = mod._wave_panels_from_pipelines(
        [pipe_out],
        tmp_path,
        prefer_autofocus=True,
        prefer_upright=True,
        prefer_fused=True,
        adhesion_hn_manifest=valid_manifest,
    )
    blanks = [p for p in panels if p.category == "control_blank"]
    hns = [p for p in panels if p.category == fb.ADHESION_HN_CONTROL_CATEGORY]
    assert len(hns) == 1 and hns[0].mesh == "m_hn_overlap_bg"
    assert [b.mesh for b in blanks] == ["m_bg_clean"]  # m_hn_overlap_bg cleanly excluded from control_blank!

    # End-to-end strict_symmetry build must PASS across all 5 groups!
    rep = fb.build_fast_blind_pack(
        "wave12_sym_test",
        panels,
        readers_root=tmp_path / "readers",
        key_dir=tmp_path / "keys",
        scale=1.0,
        seed=13,
        strict_symmetry=True,
    )
    assert rep["symmetry_audit"]["passed"] is True
    assert set(rep["counts_by_category"]) == {
        "candidate_forward",
        "control_reversed",
        "control_blank",
        fb.ADHESION_HN_CONTROL_CATEGORY,
        "positive_anchor",
    }

    # Guardrail 1: reject verified_blind_max_vote == 2 (blocks protected 2+2 leads like ct17 / sc26!)
    bad_vote = tmp_path / "bad_vote.json"
    bad_vote.write_text(
        json.dumps([{"source_id": "ct17", "scroll": "PHerc0826", "mesh": "ct17", "map_path": str(af_dir / "hn_valid.tif"), "verified_blind_max_vote": 2, "clean_distance_mm": 8.0}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="verified_blind_max_vote=2"):
        mod._load_adhesion_hn_manifest(bad_vote)

    # Guardrail 2: reject clean_distance_mm < 3.0 mm
    bad_dist = tmp_path / "bad_dist.json"
    bad_dist.write_text(
        json.dumps([{"source_id": "near_ink", "scroll": "PHerc0826", "mesh": "m1", "map_path": str(af_dir / "hn_valid.tif"), "verified_blind_max_vote": 0, "clean_distance_mm": 2.5}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="clean_distance_mm"):
        mod._load_adhesion_hn_manifest(bad_dist)

    # Guardrail 3: reject protected=True
    bad_prot = tmp_path / "bad_prot.json"
    bad_prot.write_text(
        json.dumps([{"source_id": "prot_lead", "scroll": "PHerc0191", "mesh": "hero02", "map_path": str(af_dir / "hn_valid.tif"), "verified_blind_max_vote": 1, "clean_distance_mm": 6.5, "protected": True}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="protected"):
        mod._load_adhesion_hn_manifest(bad_prot)

    # Guardrail 4: reject adhesion HN sharing mesh with a candidate panel
    bad_mesh = tmp_path / "bad_mesh.json"
    bad_mesh.write_text(
        json.dumps([{"source_id": "dup_cand_mesh", "scroll": "PHerc0257", "mesh": "m_cand", "map_path": str(af_dir / "hn_valid.tif"), "verified_blind_max_vote": 0, "clean_distance_mm": 7.0}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="share mesh"):
        mod._wave_panels_from_pipelines([pipe_out], tmp_path, adhesion_hn_manifest=bad_mesh)
