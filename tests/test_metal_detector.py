"""Unit and integration tests for vesuvius_lab.metal_detector and scripts/colab_pipeline/job_metal_detector.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab import ct_sampling as cs
from vesuvius_lab import metal_detector as md
from vesuvius_lab import surface_growth as sg
from vesuvius_lab import tifxyz
from vesuvius_lab import villa_reader as vr


def _load_job_metal_detector():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_pipeline" / "job_metal_detector.py"
    spec = importlib.util.spec_from_file_location("job_metal_detector_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mem_volume(data: np.ndarray) -> cs.ChunkedVolume:
    arr = np.ascontiguousarray(data, dtype=np.uint8)
    raw = arr.tobytes()
    spec = cs.ArraySpec(shape=tuple(int(v) for v in arr.shape), chunks=tuple(int(v) for v in arr.shape))
    return cs.ChunkedVolume(spec, fetch=lambda idx: raw if idx == (0, 0, 0) else None)


def _make_plane_mesh(
    grid_h: int,
    grid_w: int,
    *,
    stride: int = 16,
    origin_xyz: tuple[float, float, float] = (32.0, 20.0, 400.0),
    z_down_sign: float = -1.0,
    valid_mask: np.ndarray | None = None,
) -> tifxyz.Tifxyz:
    rr, cc = np.meshgrid(
        np.arange(grid_h, dtype=np.float32) * stride,
        np.arange(grid_w, dtype=np.float32) * stride,
        indexing="ij",
    )
    x = np.full((grid_h, grid_w), origin_xyz[0], dtype=np.float32)
    y = (origin_xyz[1] + cc).astype(np.float32)
    z = (origin_xyz[2] + z_down_sign * rr).astype(np.float32)
    valid = np.ones((grid_h, grid_w), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    xyz = np.stack([x, y, z], axis=0).astype(np.float32)
    xyz[:, ~valid] = -1.0
    return tifxyz.Tifxyz(
        xyz=xyz,
        valid=valid,
        stride=float(stride),
        meta={"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride], "uuid": "synthetic_md"},
    )


def _write_tifxyz_dir(folder: Path, mesh: tifxyz.Tifxyz) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    tifxyz.write_float_tiff(folder / "x.tif", mesh.xyz[0])
    tifxyz.write_float_tiff(folder / "y.tif", mesh.xyz[1])
    tifxyz.write_float_tiff(folder / "z.tif", mesh.xyz[2])
    (folder / "meta.json").write_text(
        json.dumps({"format": "tifxyz", "scale": [1.0 / mesh.stride, 1.0 / mesh.stride], "uuid": "synthetic_md"}),
        encoding="utf-8",
    )


def test_metal_detector_imports_without_torch_and_refuses_holdouts() -> None:
    assert "torch" not in sys.modules
    for holdout in ("PHerc1447", "pherc1447", "PHerc0841", "pherc0841"):
        with pytest.raises(ValueError, match="holdout"):
            md.validate_not_holdout(holdout)


def test_discover_pieces_dynamic_strides_and_mega_sheet_submesh_parity(tmp_path: Path) -> None:
    # Build nested pieces with VC3D stride=20, hx5 stride=16, and HerculeX Trace 1.5 stride=8 + colliding name
    m20 = _make_plane_mesh(6, 6, stride=20, origin_xyz=(30.0, 20.0, 300.0))
    m16 = _make_plane_mesh(8, 24, stride=16, origin_xyz=(30.0, 20.0, 300.0))
    m8 = _make_plane_mesh(10, 10, stride=8, origin_xyz=(30.0, 20.0, 300.0))
    _write_tifxyz_dir(tmp_path / "run_a" / "w001.tifxyz", m20)
    _write_tifxyz_dir(tmp_path / "run_b" / "w001.tifxyz", m8)  # colliding basename!
    _write_tifxyz_dir(tmp_path / "hx5" / "tifxyz", m16)
    (tmp_path / "empty_dir").mkdir()

    pieces, info = md.discover_tifxyz_pieces([tmp_path])
    assert info["total_discovered"] == 3
    assert len({p.name for p in pieces}) == 3  # colliding basenames disambiguated cleanly

    # Mega-sheet sparse-chunk skipping (hx5 stride=16, 40 cols = 624 px wide, middle 20 cols invalid)
    valid = np.ones((10, 40), dtype=bool)
    valid[:, 12:30] = False
    mega = _make_plane_mesh(10, 40, stride=16, origin_xyz=(30.0, 20.0, 300.0), valid_mask=valid)
    chunks, skipped = md.iter_valid_piece_chunks(mega, max_chunk_px=256, overlap_px=64, min_chunk_valid=0.25)
    assert skipped >= 1
    assert len(chunks) >= 2

    # Bit-exact pixel_surface parity between slice_submesh_for_pixel_box and full mesh
    full_mesh = _make_plane_mesh(12, 20, stride=16, origin_xyz=(30.0, 20.0, 400.0))
    box = (32, 128, 64, 192)
    ps_full = tifxyz.pixel_surface(
        full_mesh, (box[0], box[1]), (box[2], box[3]), normal_convention="row_cross_col", pixel_convention="center"
    )
    sub_mesh, loc_r, loc_c = md.slice_submesh_for_pixel_box(full_mesh, *box)
    ps_sub = tifxyz.pixel_surface(
        sub_mesh, loc_r, loc_c, normal_convention="row_cross_col", pixel_convention="center"
    )
    assert np.array_equal(ps_sub.valid, ps_full.valid)
    assert np.allclose(ps_sub.points, ps_full.points, atol=1e-6)
    assert np.allclose(ps_sub.normals, ps_full.normals, atol=1e-6)


def test_known_answer_pherc0846b_awarded_passage_ranks_first_and_dual_polarity() -> None:
    """Known-answer test: synthetic PHerc0846B scroll with 1 awarded multi-line Greek passage vs 3 decoys."""
    # Grid: 4 distinct 128x128 windows arranged horizontally (512 px wide x 128 px tall, stride=8 -> 17x65 nodes)
    h, w = 128, 512
    mesh = _make_plane_mesh(17, 65, stride=8, origin_xyz=(40.0, 100.0, 1000.0), z_down_sign=-1.0)
    valid = np.ones((h, w), dtype=bool)

    # Realistic papyrus CT sheet centered at offset=0 (17 layers: -8..+8)
    offsets = list(range(-8, 9))
    z_arr = np.asarray(offsets, dtype=np.float32)
    sheet_prof = (70.0 + 90.0 * np.exp(-0.5 * (z_arr / 1.6) ** 2))[:, None, None]
    rng = np.random.default_rng(123)
    ct_stack = np.clip(np.rint(sheet_prof + rng.normal(0.0, 5.0, size=(len(offsets), h, w))), 0, 255).astype(np.uint8)

    prob_fwd = np.full((h, w), 0.12, dtype=np.float32)
    prob_rev = np.full((h, w), 0.12, dtype=np.float32)

    # Window 0 [0:128]: pure blank papyrus (0 ink)
    # Window 1 [128:256]: symmetric crush / false texture (fwd == rev == 0.75)
    prob_fwd[24:104, 152:232] = 0.75
    prob_rev[24:104, 152:232] = 0.75

    # Window 2 [256:384]: awarded PHerc0846B Greek passage (4 horizontal text lines of crisp stroke clusters, fwd-only!)
    for row_band in (16, 42, 68, 94):
        for col_glyph in (268, 286, 304, 322, 340, 358):
            prob_fwd[row_band : row_band + 10, col_glyph : col_glyph + 8] = 0.88
    prob_rev[:, 256:384] = 0.10

    # Window 3 [384:512]: weak isolated single noise blob (no text lines)
    prob_fwd[56:64, 440:448] = 0.65
    prob_rev[58:62, 442:446] = 0.55

    cands, stats = md.score_piece_windows(
        piece_name="PHerc0846B_awarded_surface",
        scroll="PHerc0846B",
        mesh=mesh,
        ct_stack=ct_stack,
        valid_mask=valid,
        prob_fwd=prob_fwd,
        prob_rev=prob_rev,
        pixel_um=9.362,
        window_px=128,
        lattice_px=128,
        primary_margin_px=0,
        secondary_margin_px=0,
        dual_polarity=True,
        stroke_min_px=16,
    )
    assert stats["windows_evaluated"] == 4
    assert len(cands) == 4

    top = cands[0]
    assert (top["row"], top["col"]) == (0, 256)  # Awarded passage ranks #1!
    assert top["polarity"] == "fwd"
    assert top["c60_prim"] >= 12 and top["c60_ctrl"] == 0
    assert top["row_periodicity_prim"]["score"] > 0.30
    assert top["ct_laminar"]["ct_laminar_score"] > 0.65
    assert top["composite_score"] > cands[1]["composite_score"] * 3.0
    # 3D anchor lands directly inside the awarded Greek passage's y-range [100 + 256, 100 + 384]
    assert 356.0 <= top["xyz"][1] <= 484.0

    # Dual-polarity invariance (inverted normal wrap like ~25% of hx5): swapping fwd <-> rev still ranks #1 cleanly!
    cands_inv, _ = md.score_piece_windows(
        piece_name="PHerc0846B_awarded_surface",
        scroll="PHerc0846B",
        mesh=mesh,
        ct_stack=ct_stack,
        valid_mask=valid,
        prob_fwd=prob_rev,
        prob_rev=prob_fwd,
        pixel_um=9.362,
        window_px=128,
        lattice_px=128,
        primary_margin_px=0,
        secondary_margin_px=0,
        dual_polarity=True,
        stroke_min_px=16,
    )
    assert (cands_inv[0]["row"], cands_inv[0]["col"]) == (0, 256)
    assert cands_inv[0]["polarity"] == "rev"
    assert abs(cands_inv[0]["composite_score"] - top["composite_score"]) < 1e-5


def test_3d_nms_already_read_exclusion_and_vc3d_protocol_validation(tmp_path: Path) -> None:
    # Already-read patch centered around (x=1000, y=1000, z=5000)
    already_dir = tmp_path / "already_read"
    prior_mesh = _make_plane_mesh(6, 6, stride=20, origin_xyz=(1000.0, 1000.0, 5000.0))
    _write_tifxyz_dir(already_dir / "PHerc1545_prior_patch", prior_mesh)

    # At 9.362 um/px: 15 mm = 1602.2 voxels!
    raw_cands = [
        # Hottest candidate, but only 2 mm (~214 vx) from already-read mesh -> MUST be excluded!
        {"window_id": "near_prior", "piece": "p1", "scroll": "PHerc1545", "row": 0, "col": 0, "composite_score": 4.2, "xyz": [1000.0, 1150.0, 5000.0], "polarity": "fwd", "share_prim_50": 0.11, "share_ctrl_50": 0.001, "ratio_50_raw": 110.0, "c60_prim": 14},
        # Clean hot seed #1 (30 mm from prior)
        {"window_id": "hot_a", "piece": "p2", "scroll": "PHerc1545", "row": 0, "col": 0, "composite_score": 3.5, "xyz": [1000.0, 4200.0, 5000.0], "polarity": "fwd", "share_prim_50": 0.09, "share_ctrl_50": 0.001, "ratio_50_raw": 90.0, "c60_prim": 12},
        # Duplicate hotspot only 8 mm (~855 vx) from hot_a -> MUST be suppressed by 15 mm 3D NMS!
        {"window_id": "hot_a_dup", "piece": "p2", "scroll": "PHerc1545", "row": 512, "col": 0, "composite_score": 3.1, "xyz": [1000.0, 4200.0, 5855.0], "polarity": "fwd", "share_prim_50": 0.08, "share_ctrl_50": 0.002, "ratio_50_raw": 40.0, "c60_prim": 10},
        # Clean hot seed #2 (25 mm away from hot_a & >30 mm from prior) -> MUST be selected!
        {"window_id": "hot_b", "piece": "p3", "scroll": "PHerc1545", "row": 0, "col": 0, "composite_score": 2.4, "xyz": [1000.0, 4200.0, 7700.0], "polarity": "rev", "share_prim_50": 0.06, "share_ctrl_50": 0.001, "ratio_50_raw": 60.0, "c60_prim": 8},
    ]

    sel = md.select_topk_seeds_3d(
        raw_cands,
        pixel_um=9.362,
        top_k=8,
        nms_radius_mm=15.0,
        exclude_radius_mm=15.0,
        already_read_dirs=[already_dir],
        min_score=0.1,
    )
    assert sel["excluded_already_read_count"] == 1
    assert sel["excluded_already_read"][0]["window_id"] == "near_prior"
    assert sel["excluded_already_read"][0]["nearest_prior_mesh"] == "PHerc1545_prior_patch"
    assert sel["suppressed_nms_count"] == 1
    assert sel["suppressed_nms"][0]["window_id"] == "hot_a_dup"
    assert [s["window_id"] for s in sel["selected"]] == ["hot_a", "hot_b"]
    assert sel["min_pairwise_separation_mm"] >= 15.0

    # Emit turnkey VC3D-cc0c530 Grid A1 165-gen growth protocol and validate every contract
    proto = md.emit_vc3d_growth_protocol(
        "md-pherc1545-test",
        sel["selected"],
        generations=165,
        weight_preset="balanced",
        max_parallel=4,
    )
    val = md.validate_vc3d_growth_protocol(proto)
    assert val["valid"] is True
    assert val["seed_count"] == 2
    assert val["generations"] == 165
    assert proto["appimage"]["sha256"] == sg.VC3D_APPIMAGE_SHA256
    assert proto["grower"]["env"]["VC_GRID_CACHE_BYTES"] == str(sg.VC3D_GRID_CACHE_BYTES)
    assert proto["grower"]["params"]["dist_weight"] == 1.5
    assert proto["grower"]["params"]["sdir_weight"] == 1.2
    assert len(proto["metal_detector_provenance"]["seeds_ranked"]) == 2

    # Corrupted AppImage SHA-256 must fail validation cleanly
    bad_proto = json.loads(json.dumps(proto))
    bad_proto["appimage"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="appimage.sha256"):
        md.validate_vc3d_growth_protocol(bad_proto)


def test_job_metal_detector_end_to_end_scale_match_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jmd = _load_job_metal_detector()

    # Synthetic 3D volume with bright papyrus ridge at x=32 (supports 8.640 -> 9.362 um scale-match on PHerc1218)
    vol_arr = np.full((256, 256, 64), 45, dtype=np.uint8)
    x_idx = np.arange(64, dtype=np.float32)
    prof = 45.0 + 165.0 * np.exp(-0.5 * ((x_idx - 32.0) / 1.8) ** 2)
    vol_arr[:, :, :] = np.rint(prof).astype(np.uint8)[None, None, :]
    vol = _make_mem_volume(vol_arr)

    pieces_root = tmp_path / "pieces"
    # Piece 1: stride=8 (HerculeX Trace 1.5 style), 17x17 nodes = 128x128 px
    p1 = _make_plane_mesh(17, 17, stride=8, origin_xyz=(32.0, 32.0, 200.0), z_down_sign=-1.0)
    _write_tifxyz_dir(pieces_root / "piece-0001", p1)
    # Piece 2: stride=16 (hx5 style), 9x9 nodes = 128x128 px at distinct z
    p2 = _make_plane_mesh(9, 9, stride=16, origin_xyz=(32.0, 120.0, 200.0), z_down_sign=-1.0)
    _write_tifxyz_dir(pieces_root / "piece-0002", p2)

    ckpt = tmp_path / "argus_v2_step800.pth"
    ckpt.write_bytes(b"fake-argus-weights")
    ckpt_sha = vr.sha256_file(ckpt)

    monkeypatch.setattr(md, "DEFAULT_WINDOW_MM", 0.55)  # ~64 px window at 8.64 um
    monkeypatch.setattr(vr, "PRIMARY_MARGIN_PX", 4)
    monkeypatch.setattr(vr, "SECONDARY_MARGIN_PX", 0)
    monkeypatch.setattr(cs, "open_s3_volume", lambda *a, **k: vol)
    monkeypatch.setattr(
        vr,
        "load_flat_model",
        lambda path, sha=None, **k: {"depth": 17, "sha256": sha or ckpt_sha, "container": "fake"},
    )

    flat_calls: list[tuple[str, bool]] = []

    def _fake_flat_read(stack, mask, model, direction, **kwargs):
        flat_calls.append((direction, bool(kwargs.get("tta", False))))
        m = np.asarray(mask, dtype=bool)
        prob = np.full(m.shape, 0.10, dtype=np.float32)
        if direction == "forward":
            # Paint multi-line Greek stroke bands on forward
            for rb in range(8, m.shape[0] - 12, 16):
                for cb in range(8, m.shape[1] - 12, 14):
                    prob[rb : rb + 6, cb : cb + 6] = 0.86
        prob *= m
        return {"probability": prob, "uint8": (prob * 255.0).astype(np.uint8)}

    monkeypatch.setattr(vr, "flat_read", _fake_flat_read)
    monkeypatch.setitem(sys.modules, "torch", type("FakeTorch", (), {"float16": None})())

    out_dir = tmp_path / "md_out"
    cli = [
        "--scroll",
        "PHerc1218",  # 8.640 um scroll -> exercises automatic 8.64 -> 9.362 um scale matching!
        "--pieces-dir",
        str(pieces_root),
        "--out-dir",
        str(out_dir),
        "--checkpoint",
        str(ckpt),
        "--checkpoint-sha256",
        ckpt_sha,
        "--checkpoint-label",
        "argus_v2_step800",
        "--device",
        "cpu",
        "--batch",
        "16",
        "--min-piece-cm2",
        "0.001",
        "--lattice-px",
        "64",
        "--top-k",
        "8",
        "--nms-radius-mm",
        "0.2",
        "--generations",
        "150",
    ]
    assert jmd.main(cli) == 0
    assert (out_dir / "DONE").is_file()
    assert (out_dir / "metal_detector_candidates.json").is_file()
    assert (out_dir / "metal_detector_topk.json").is_file()
    assert (out_dir / "vc3d_growth_protocol.json").is_file()

    # Strictly 2 flat_read calls per piece chunk (forward + reverse, ZERO autofocus, ZERO TTA!)
    assert len(flat_calls) == 4
    assert all(tta is False for _, tta in flat_calls)
    assert [d for d, _ in flat_calls] == ["forward", "reverse", "forward", "reverse"]

    topk = json.loads((out_dir / "metal_detector_topk.json").read_text(encoding="utf-8"))
    assert topk["pixel_um"] == 8.64
    assert topk["target_pixel_um"] == 9.362
    assert topk["runtime"]["pieces_screened"] == 2
    assert topk["selection"]["selected_count"] >= 1
    assert topk["vc3d_protocol_validation"]["valid"] is True

    proto = json.loads((out_dir / "vc3d_growth_protocol.json").read_text(encoding="utf-8"))
    assert proto["scrolls"]["PHerc1218"]["voxelsize"] == 8.64
    assert proto["grower"]["params"]["generations"] == 150

    # Resume check: re-running skips all already-screened chunks with 0 new flat_read calls!
    flat_calls.clear()
    assert jmd.main(cli) == 0
    assert len(flat_calls) == 0
    topk_resume = json.loads((out_dir / "metal_detector_topk.json").read_text(encoding="utf-8"))
    assert topk_resume["runtime"]["chunks_screened"] == 0
    assert topk_resume["runtime"]["chunks_resumed"] == 2


def test_render_chunk_shift0_with_axis_and_tilted_upright_align(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify vr.normal_sign(sub_mesh, axis) orientation and tilted chunk upright alignment in job_metal_detector."""
    jmd = _load_job_metal_detector()

    vol_arr = np.full((256, 256, 64), 45, dtype=np.uint8)
    x_idx = np.arange(64, dtype=np.float32)
    prof = 45.0 + 165.0 * np.exp(-0.5 * ((x_idx - 32.0) / 1.8) ** 2)
    vol_arr[:, :, :] = np.rint(prof).astype(np.uint8)[None, None, :]
    vol = _make_mem_volume(vol_arr)

    # 30-degree tilted mesh (17x17 nodes -> 289 valid nodes >= min_valid_grad=50 so upright angle is recovered!)
    rr, cc = np.meshgrid(
        np.arange(17, dtype=np.float32) * 8.0,
        np.arange(17, dtype=np.float32) * 8.0,
        indexing="ij",
    )
    rad = np.deg2rad(30.0)
    c_ang, s_ang = float(np.cos(rad)), float(np.sin(rad))
    x_grid = np.full((17, 17), 32.0, dtype=np.float32)
    y_grid = (48.0 + s_ang * rr + c_ang * cc).astype(np.float32)
    z_grid = (200.0 - (c_ang * rr - s_ang * cc)).astype(np.float32)
    tilted_mesh = tifxyz.Tifxyz(
        xyz=np.stack([x_grid, y_grid, z_grid], axis=0),
        valid=np.ones((17, 17), dtype=bool),
        stride=8.0,
        meta={"format": "tifxyz", "scale": [0.125, 0.125], "uuid": "tilted_30"},
    )

    # Axis at x=60 (positive x side of plane at x=32) vs x=5 (negative x side) must flip normal_sign!
    axis_pos = vr.axis_from_control_points([{"x": 60.0, "y": 100.0, "z": 0.0}, {"x": 60.0, "y": 100.0, "z": 300.0}])
    axis_neg = vr.axis_from_control_points([{"x": 5.0, "y": 100.0, "z": 0.0}, {"x": 5.0, "y": 100.0, "z": 300.0}])
    r_pos = md.render_chunk_shift0(tilted_mesh, vol, 0, 128, 0, 128, axis=axis_pos)
    r_neg = md.render_chunk_shift0(tilted_mesh, vol, 0, 128, 0, 128, axis=axis_neg)
    assert r_pos["sign"] == -r_neg["sign"]
    assert r_pos["stack"].shape == (17, 128, 128)

    # End-to-end with --umbilicus on tilted mesh + tiny sparse mesh (<50 nodes -> graceful upright fallback to 0.0)
    pieces_root = tmp_path / "pieces_tilted"
    _write_tifxyz_dir(pieces_root / "tilted_piece", tilted_mesh)
    sparse_mesh = _make_plane_mesh(6, 6, stride=8, origin_xyz=(32.0, 48.0, 200.0), z_down_sign=-1.0)
    _write_tifxyz_dir(pieces_root / "tiny_piece", sparse_mesh)

    umb_path = tmp_path / "umb.json"
    umb_path.write_text(
        json.dumps({"control_points": [{"x": 60.0, "y": 100.0, "z": 0.0}, {"x": 60.0, "y": 100.0, "z": 300.0}]}),
        encoding="utf-8",
    )
    ckpt = tmp_path / "argus.pth"
    ckpt.write_bytes(b"fake-argus-weights")
    ckpt_sha = vr.sha256_file(ckpt)

    monkeypatch.setattr(md, "DEFAULT_WINDOW_MM", 0.35)
    monkeypatch.setattr(vr, "PRIMARY_MARGIN_PX", 4)
    monkeypatch.setattr(vr, "SECONDARY_MARGIN_PX", 0)
    monkeypatch.setattr(cs, "open_s3_volume", lambda *a, **k: vol)
    monkeypatch.setattr(
        vr,
        "load_flat_model",
        lambda path, sha=None, **k: {"depth": 17, "sha256": sha or ckpt_sha, "container": "fake"},
    )
    monkeypatch.setattr(
        vr,
        "flat_read",
        lambda stack, mask, model, direction, **k: {
            "probability": (np.asarray(mask, dtype=np.float32) * (0.85 if direction == "forward" else 0.05)),
            "uint8": (np.asarray(mask, dtype=np.uint8) * (216 if direction == "forward" else 12)),
        },
    )
    monkeypatch.setitem(sys.modules, "torch", type("FakeTorch", (), {"float16": None})())

    out_dir = tmp_path / "md_out_umb"
    rc = jmd.main(
        [
            "--scroll",
            "PHerc1545",
            "--pieces-dir",
            str(pieces_root),
            "--umbilicus",
            str(umb_path),
            "--out-dir",
            str(out_dir),
            "--checkpoint",
            str(ckpt),
            "--checkpoint-sha256",
            ckpt_sha,
            "--device",
            "cpu",
            "--min-piece-cm2",
            "0.0001",
            "--lattice-px",
            "32",
            "--skip-protocol",
        ]
    )
    assert rc == 0
    recs = [json.loads(ln) for ln in (out_dir / "screened_chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    by_piece = {r["stats"]["piece"]: r["stats"] for r in recs}
    assert abs(abs(float(by_piece["tilted_piece"]["upright_angle_deg"])) - 30.0) <= 2.0
    assert float(by_piece["tiny_piece"]["upright_angle_deg"]) == 0.0

