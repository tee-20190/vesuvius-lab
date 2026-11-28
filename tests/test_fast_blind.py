"""Unit tests for vesuvius_lab.fast_blind (pack building, tile shuffle, calibration & consensus scoring)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile

from vesuvius_lab import fast_blind as fb


def test_tile_shuffle_preserves_exact_histogram_and_breaks_spatial_correlation() -> None:
    rng = np.random.default_rng(7)
    img = np.zeros((256, 256), dtype=np.uint8)
    img[:128, :128] = rng.integers(150, 255, size=(128, 128), dtype=np.uint8)
    shuf = fb.tile_shuffle(img, block_px=32, seed=11)
    assert np.array_equal(np.sort(img.ravel()), np.sort(shuf.ravel()))
    assert not np.array_equal(img, shuf)


def test_build_and_score_fast_blind_pack_end_to_end(tmp_path: Path) -> None:
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    cand_map = maps_dir / "cand.tif"
    rev_map = maps_dir / "rev.tif"
    pos_map = maps_dir / "pos.tif"
    tifffile.imwrite(cand_map, np.full((512, 512), 180, dtype=np.uint8))
    tifffile.imwrite(rev_map, np.full((512, 512), 20, dtype=np.uint8))
    tifffile.imwrite(pos_map, np.full((512, 512), 220, dtype=np.uint8))

    panels = [
        fb.PanelSpec("cand_w1", "candidate_forward", cand_map, 0, 0, window_px=256, scroll="PHerc0813"),
        fb.PanelSpec("cand_w2", "candidate_forward", rev_map, 0, 0, window_px=256, scroll="PHerc1203"),
        fb.PanelSpec("ctrl_rev", "control_reversed", rev_map, 0, 0, window_px=256, scroll="PHerc0813"),
        fb.PanelSpec("ctrl_shuf", "control_shuffled", cand_map, 0, 0, window_px=256, shuffle_block_px=32, shuffle_seed=5),
        fb.PanelSpec("pos_1", "positive_anchor", pos_map, 0, 0, window_px=256, scroll="PHerc0846B"),
        fb.PanelSpec("pos_2", "positive_anchor", pos_map, 0, 0, window_px=256, scroll="PHerc0846B"),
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
    # Reader A and B must have independent panel orders and no key file inside reader folders.
    assert not (tmp_path / "readers" / "test_pack" / "key.json").exists()
    verdict_paths: list[Path] = []
    for slot, family in (("reader_a", "claude"), ("reader_b", "codex")):
        rdir = Path(report["reader_dirs"][slot])
        assert (rdir / "README.txt").is_file() and (rdir / "PROMPT.txt").is_file()
        assert "histogram" in (rdir / "PROMPT.txt").read_text(encoding="utf-8")
        tpl = json.loads((rdir / "verdict_template.json").read_text(encoding="utf-8"))
        tpl["reader_id"] = f"{family}-01"
        tpl["model_family"] = family
        mapping = key["readers"][slot]["panels"]
        for pid, meta in mapping.items():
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


def test_wave_panels_from_pipelines_uses_non_candidate_shuffled_controls(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "fast_blind_pack.py"
    spec = importlib.util.spec_from_file_location("fast_blind_pack_script", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pipe_out = tmp_path / "pipe_out"
    maps = pipe_out / "maps"
    maps.mkdir(parents=True)
    for name in ("mesh_hit_forward_reader-v3_raw.tif", "mesh_hit_reversed_reader-v3_raw.tif", "mesh_bg_forward_reader-v3_raw.tif"):
        tifffile.imwrite(maps / name, np.full((64, 64), 40, dtype=np.uint8))
    (pipe_out / "results.json").write_text(
        json.dumps({"mesh_hit": {"scroll": "PHerc0826"}, "mesh_bg": {"scroll": "PHerc0191"}}),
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
    panels = mod._wave_panels_from_pipelines([pipe_out], tmp_path)
    cands = [p for p in panels if p.category == "candidate_forward"]
    shufs = [p for p in panels if p.category == "control_shuffled"]
    assert {p.source_id for p in cands} == {"mesh_hit_r0_c0", "mesh_hit_r512_c0"}
    assert len(shufs) == 1 and shufs[0].mesh == "mesh_bg"
