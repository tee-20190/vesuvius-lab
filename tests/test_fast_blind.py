"""Unit tests for vesuvius_lab.fast_blind and scripts/fast_blind_pack.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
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
