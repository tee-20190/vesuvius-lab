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


def test_erode_interior_mask_4x_edt_conservative_accuracy() -> None:
    """4x-downsampled EDT is strictly conservative (zero border leakage) and matches exact EDT closely."""
    h, w = 512, 512
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    mask = ((yy - 256.0) ** 2 + (xx - 256.0) ** 2) <= (220.0**2)
    # Add an interior hole to exercise non-convex boundaries
    mask[(yy - 220.0) ** 2 + (xx - 280.0) ** 2 <= (24.0**2)] = False

    exact = md._erode_interior_mask(mask, 96, downsample=1)
    fast = md._erode_interior_mask(mask, 96, downsample=4)
    assert exact.any() and fast.any()
    # Strictly conservative: never admits a pixel outside exact 1x interior
    assert int((fast & ~exact).sum()) == 0
    iou_thin = float((fast & exact).sum()) / float((fast | exact).sum())
    assert iou_thin > 0.65

    # On a realistic chunk-sized mask, 4x EDT matches exact 1x EDT to >97% IoU with 0 border leakage
    big = np.ones((1024, 1024), dtype=bool)
    big[:40, :] = False
    big[:, -40:] = False
    exact_big = md._erode_interior_mask(big, 128, downsample=1)
    fast_big = md._erode_interior_mask(big, 128, downsample=4)
    assert int((fast_big & ~exact_big).sum()) == 0
    iou_big = float((fast_big & exact_big).sum()) / float((fast_big | exact_big).sum())
    assert iou_big > 0.97

    # Tiny masks (< 128 px) automatically stay exact 1x
    tiny = np.ones((64, 64), dtype=bool)
    np.testing.assert_array_equal(
        md._erode_interior_mask(tiny, 8), md._erode_interior_mask(tiny, 8, downsample=1)
    )


def test_render_chunk_shift0_banded_bit_exact_parity() -> None:
    """Banded render_chunk_shift0 (bounding RAM on 12288x12288 chunks) is bit-exact to monolithic."""
    vol_arr = np.full((64, 160, 400), 40, dtype=np.uint8)
    z_idx = np.arange(64, dtype=np.float32)
    prof = 40.0 + 160.0 * np.exp(-0.5 * ((z_idx - 32.0) / 2.0) ** 2)
    vol_arr[:, :, :] = np.rint(prof).astype(np.uint8)[:, None, None]
    # Add spatial variation so every band samples distinct values
    vol_arr[:, :, :] = np.clip(
        vol_arr.astype(np.int16) + (np.arange(400)[None, None, :] % 19), 0, 255
    ).astype(np.uint8)
    vol = _make_mem_volume(vol_arr)

    # 41 x 17 nodes at stride=8 -> 320 x 128 px (> band_px=256 -> triggers 2 bands!)
    yy = 16.0 + np.arange(41, dtype=np.float32) * 8.0
    xx = 16.0 + np.arange(17, dtype=np.float32) * 8.0
    xg, yg = np.meshgrid(xx, yy)
    zg = np.full((41, 17), 32.0, dtype=np.float32)
    xyz = np.stack([yg, xg, zg], axis=0)  # (x_vol=row, y_vol=col, z_vol=32)
    mesh = tifxyz.Tifxyz(
        xyz=xyz,
        valid=np.ones((41, 17), dtype=bool),
        stride=8.0,
        meta={"format": "tifxyz", "scale": [0.125, 0.125], "uuid": "banded_test"},
    )

    mono = md.render_chunk_shift0(mesh, vol, 0, 320, 0, 128, band_px=1024)
    banded = md.render_chunk_shift0(mesh, vol, 0, 320, 0, 128, band_px=256)
    np.testing.assert_array_equal(banded["stack"], mono["stack"])
    np.testing.assert_array_equal(banded["geometric"], mono["geometric"])
    np.testing.assert_array_equal(banded["good"], mono["good"])
    np.testing.assert_array_equal(banded["villa"], mono["villa"])


def test_flat_read_configurable_overlap_without_torch_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify vr.flat_read(..., overlap=0.125) cuts tile count ~3x vs 0.5 with zero torch leak."""
    from contextlib import nullcontext

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        def __getitem__(self, item):
            return _FakeTensor(self.arr[item])

        def to(self, _dev: str) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def sigmoid_(self) -> _FakeTensor:
            self.arr = 1.0 / (1.0 + np.exp(-self.arr))
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def all(self) -> bool:
            return bool(self.arr.all())

    class _FakeTorch:
        @staticmethod
        def from_numpy(arr: np.ndarray) -> _FakeTensor:
            return _FakeTensor(arr)

        @staticmethod
        def inference_mode():
            return nullcontext()

        @staticmethod
        def isfinite(t: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.isfinite(t.arr))

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())

    def _const_model(x: _FakeTensor) -> _FakeTensor:
        b, _c, _d, h, w = x.shape
        return _FakeTensor(np.full((b, 1, h, w), 1.2, dtype=np.float32))

    reader = {"model": _const_model, "patch": 384, "depth": 17}
    stack = np.full((17, 1024, 1024), 128, dtype=np.uint8)
    mask = np.ones((1024, 1024), dtype=bool)

    res_default = vr.flat_read(stack, mask, reader, "forward", batch=8)
    res_turbo = vr.flat_read(stack, mask, reader, "forward", batch=8, overlap=0.125)

    assert res_default["stride"] == 192
    assert res_default["overlap"] == 0.5
    assert res_turbo["stride"] == 336
    assert res_turbo["overlap"] == 0.125
    assert res_turbo["patches_scheduled"] * 2 <= res_default["patches_scheduled"]
    assert float(res_turbo["weight_sum"].min()) > 0.0
    np.testing.assert_allclose(res_turbo["probability"], res_default["probability"], atol=1e-5)

    with pytest.raises(ValueError, match="overlap must be in"):
        vr.flat_read(stack, mask, reader, "forward", overlap=1.0)
    with pytest.raises(ValueError, match="overlap must be in"):
        vr.flat_read(stack, mask, reader, "forward", overlap=-0.1)


def test_job_metal_detector_turbo_chunk_overlap_tile_overlap_and_prefetch_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --chunk-overlap-px, --tile-overlap 0.125, and --prefetch vs --no-prefetch bit-parity."""
    jmd = _load_job_metal_detector()

    vol_arr = np.full((160, 500, 64), 45, dtype=np.uint8)
    x_idx = np.arange(64, dtype=np.float32)
    prof = 45.0 + 165.0 * np.exp(-0.5 * ((x_idx - 32.0) / 1.8) ** 2)
    vol_arr[:, :, :] = np.rint(prof).astype(np.uint8)[None, None, :]
    vol = _make_mem_volume(vol_arr)

    # 17 x 57 nodes at stride=8 -> 128 x 448 px -> 2 chunks at ov=32 vs 3 chunks at ov=128 (max_chunk_px=256)!
    pieces_root = tmp_path / "pieces_turbo"
    wide_mesh = _make_plane_mesh(17, 57, stride=8, origin_xyz=(32.0, 20.0, 140.0), z_down_sign=-1.0)
    _write_tifxyz_dir(pieces_root / "wide_piece", wide_mesh)

    # Confirm smaller chunk_overlap_px reduces chunk count vs large overlap
    chunks_big_ov, _ = md.iter_valid_piece_chunks(wide_mesh, max_chunk_px=256, overlap_px=128)
    chunks_small_ov, _ = md.iter_valid_piece_chunks(wide_mesh, max_chunk_px=256, overlap_px=32)
    assert len(chunks_small_ov) < len(chunks_big_ov)
    assert len(chunks_small_ov) >= 2

    ckpt = tmp_path / "argus.pth"
    ckpt.write_bytes(b"fake-argus-weights")
    ckpt_sha = vr.sha256_file(ckpt)

    monkeypatch.setattr(md, "DEFAULT_WINDOW_MM", 0.55)
    monkeypatch.setattr(vr, "PRIMARY_MARGIN_PX", 4)
    monkeypatch.setattr(vr, "SECONDARY_MARGIN_PX", 0)
    monkeypatch.setattr(cs, "open_s3_volume", lambda *a, **k: vol)
    monkeypatch.setattr(
        vr,
        "load_flat_model",
        lambda path, sha=None, **k: {"depth": 17, "sha256": sha or ckpt_sha, "container": "fake"},
    )

    seen_overlaps: list[float] = []

    def _fake_flat_read(stack, mask, model, direction, **kwargs):
        seen_overlaps.append(float(kwargs.get("overlap", -1.0)))
        m = np.asarray(mask, dtype=bool)
        prob = np.full(m.shape, 0.08, dtype=np.float32)
        if direction == "forward":
            for rb in range(8, m.shape[0] - 12, 16):
                for cb in range(8, m.shape[1] - 12, 14):
                    prob[rb : rb + 6, cb : cb + 6] = 0.88
        prob *= m
        return {"probability": prob, "uint8": (prob * 255.0).astype(np.uint8)}

    monkeypatch.setattr(vr, "flat_read", _fake_flat_read)
    monkeypatch.setitem(sys.modules, "torch", type("FakeTorch", (), {"float16": None})())

    base_cli = [
        "--scroll",
        "PHerc0846B",
        "--pieces-dir",
        str(pieces_root),
        "--volume",
        "s3://vesuvius-challenge-open-data/PHerc0846B/volumes/mock/0",
        "--checkpoint",
        str(ckpt),
        "--checkpoint-sha256",
        ckpt_sha,
        "--device",
        "cpu",
        "--min-piece-cm2",
        "0.0001",
        "--max-chunk-px",
        "256",
        "--chunk-overlap-px",
        "32",
        "--tile-overlap",
        "0.125",
        "--lattice-px",
        "64",
        "--nms-radius-mm",
        "0.2",
        "--skip-protocol",
    ]

    out_pref = tmp_path / "out_prefetch"
    out_sync = tmp_path / "out_noprefetch"
    assert jmd.main([*base_cli, "--out-dir", str(out_pref), "--prefetch"]) == 0
    assert jmd.main([*base_cli, "--out-dir", str(out_sync), "--no-prefetch"]) == 0

    assert seen_overlaps and all(ov == pytest.approx(0.125) for ov in seen_overlaps)

    recs_pref = [
        json.loads(ln) for ln in (out_pref / "screened_chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    recs_sync = [
        json.loads(ln) for ln in (out_sync / "screened_chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["chunk_key"] for r in recs_pref] == [r["chunk_key"] for r in recs_sync]
    assert [r["candidates"] for r in recs_pref] == [r["candidates"] for r in recs_sync]

    topk_pref = json.loads((out_pref / "metal_detector_topk.json").read_text(encoding="utf-8"))
    topk_sync = json.loads((out_sync / "metal_detector_topk.json").read_text(encoding="utf-8"))
    assert topk_pref["runtime"]["chunk_overlap_px"] == 32
    assert topk_pref["runtime"]["tile_overlap"] == 0.125
    assert topk_pref["runtime"]["prefetch"] is True
    assert topk_sync["runtime"]["prefetch"] is False
    assert topk_pref["selection"] == topk_sync["selection"]


def _make_multichunk_volume(
    data: np.ndarray,
    *,
    chunks: tuple[int, int, int] = (32, 32, 32),
    max_cached_chunks: int = 64,
    workers: int = 4,
    fetch_hook=None,
) -> cs.ChunkedVolume:
    arr = np.ascontiguousarray(data, dtype=np.uint8)
    spec = cs.ArraySpec(shape=tuple(int(v) for v in arr.shape), chunks=chunks)
    cz, cy, cx = chunks

    def _fetch(idx: cs.ChunkIndex) -> bytes | None:
        if fetch_hook is not None:
            fetch_hook(idx)
        z0, y0, x0 = idx[0] * cz, idx[1] * cy, idx[2] * cx
        sub = arr[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx]
        if sub.shape == chunks:
            return np.ascontiguousarray(sub).tobytes()
        padded = np.zeros(chunks, dtype=np.uint8)
        padded[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
        return padded.tobytes()

    return cs.ChunkedVolume(spec, _fetch, max_cached_chunks=max_cached_chunks, workers=workers)


def test_prefetch_s3_zarr_chunks_concurrency_retries_and_bounds() -> None:
    """Verify bounded concurrency, transient retry isolation, fail-fast on permanent errors, and bounds checks."""
    import threading

    rng = np.random.default_rng(7)
    data = rng.integers(20, 220, size=(64, 64, 64), dtype=np.uint8)
    all_8_chunks = [(z, y, x) for z in range(2) for y in range(2) for x in range(2)]

    # 1. Concurrency bounds validation
    vol_bounds = _make_multichunk_volume(data, chunks=(32, 32, 32))
    with pytest.raises(ValueError, match="max_workers"):
        md.prefetch_s3_zarr_chunks(vol_bounds, all_8_chunks, max_workers=0)
    with pytest.raises(ValueError, match="max_workers"):
        md.prefetch_s3_zarr_chunks(vol_bounds, all_8_chunks, max_workers=md.MAX_S3_PREFETCH_WORKERS + 1)
    with pytest.raises(ValueError, match="max_retries"):
        md.prefetch_s3_zarr_chunks(vol_bounds, all_8_chunks, max_retries=-1)
    with pytest.raises(ValueError, match="backoff_base"):
        md.prefetch_s3_zarr_chunks(vol_bounds, all_8_chunks, backoff_base=-0.5)

    # 2. Genuine parallel execution (max_in_flight >= 2 with max_workers=4)
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    gate = threading.Event()

    def _parallel_hook(_idx: cs.ChunkIndex) -> None:
        nonlocal in_flight, max_in_flight
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if in_flight >= 2:
                gate.set()
        gate.wait(timeout=1.0)
        with lock:
            in_flight -= 1

    vol_par = _make_multichunk_volume(data, chunks=(32, 32, 32), workers=4, fetch_hook=_parallel_hook)
    # Include duplicates and out-of-bounds indices to verify deduplication & filtering
    st_par = md.prefetch_s3_zarr_chunks(
        vol_par,
        [*all_8_chunks, all_8_chunks[0], (99, 0, 0), (-1, 0, 0)],
        max_workers=4,
    )
    assert max_in_flight >= 2
    assert st_par["unique_in_bounds"] == 8
    assert st_par["loaded"] == 8
    assert st_par["retries"] == 0

    # 3. Transient failure on 1 chunk isolated & retried with exponential backoff
    flaky_attempts: dict[cs.ChunkIndex, int] = {}
    flaky_lock = threading.Lock()
    sleep_calls: list[float] = []

    def _flaky_hook(idx: cs.ChunkIndex) -> None:
        with flaky_lock:
            flaky_attempts[idx] = flaky_attempts.get(idx, 0) + 1
            n = flaky_attempts[idx]
        if idx == (1, 0, 1) and n <= 2:
            if n == 1:
                raise cs.VolumeError("S3 HTTP 503 fetching chunk")
            raise TimeoutError("transient read timeout")

    vol_flaky = _make_multichunk_volume(data, chunks=(32, 32, 32), workers=4, fetch_hook=_flaky_hook)
    st_retry = md.prefetch_s3_zarr_chunks(
        vol_flaky,
        all_8_chunks,
        max_workers=4,
        max_retries=3,
        backoff_base=0.1,
        sleep=sleep_calls.append,
    )
    assert st_retry["unique_in_bounds"] == 8
    assert st_retry["retries"] >= 2
    assert flaky_attempts[(1, 0, 1)] == 3
    # Exponential backoff delays recorded (0.1, 0.2, ...)
    assert any(abs(d - 0.1) < 1e-6 for d in sleep_calls)
    assert any(abs(d - 0.2) < 1e-6 for d in sleep_calls)
    # Verify all 8 chunks are readable and bit-exact after retry recovery
    np.testing.assert_array_equal(vol_flaky.read_box([0, 0, 0], [64, 64, 64]), data)

    # 4. Permanent error (checksum/content mismatch or HTTP 403) fails fast with 0 retries!
    perm_sleeps: list[float] = []

    def _perm_hook(idx: cs.ChunkIndex) -> None:
        if idx == (0, 1, 0):
            raise cs.VolumeError("S3 HTTP 403 fetching chunk")

    vol_perm = _make_multichunk_volume(data, chunks=(32, 32, 32), workers=4, fetch_hook=_perm_hook)
    with pytest.raises(cs.VolumeError, match="403"):
        md.prefetch_s3_zarr_chunks(
            vol_perm, all_8_chunks, max_workers=4, max_retries=3, backoff_base=0.1, sleep=perm_sleeps.append
        )
    assert perm_sleeps == []

    # 5. Exhausted retries propagate cleanly (never silently zero-fill)
    exhaust_sleeps: list[float] = []

    def _always_fail(idx: cs.ChunkIndex) -> None:
        if idx == (1, 1, 1):
            raise OSError("persistent network outage")

    vol_ex = _make_multichunk_volume(data, chunks=(32, 32, 32), workers=2, fetch_hook=_always_fail)
    with pytest.raises(OSError, match="persistent network outage"):
        md.prefetch_s3_zarr_chunks(
            vol_ex, all_8_chunks, max_workers=2, max_retries=2, backoff_base=0.05, sleep=exhaust_sleeps.append
        )
    assert len(exhaust_sleeps) >= 2


def test_render_chunk_shift0_parallel_s3_and_lookahead_bit_exact_determinism(tmp_path: Path) -> None:
    """Parallel S3 prefetch (RAM-burst + tight-cache band-overlap + disk_only + lookahead) is bit-exact."""
    # Multi-chunk 3D volume: (160, 224, 96) with (32, 32, 32) chunks -> 5 x 7 x 3 = 105 distinct chunks
    rng = np.random.default_rng(42)
    vol_arr = rng.integers(30, 210, size=(160, 224, 96), dtype=np.uint8)

    # Mesh spanning 320 x 192 px (41 x 25 nodes at stride=8) -> triggers multi-band rendering at band_px=256!
    yy = 16.0 + np.arange(41, dtype=np.float32) * 4.0  # y_vol in [16..176]
    xx = 20.0 + np.arange(25, dtype=np.float32) * 2.0  # x_vol in [20..68]
    xg, yg = np.meshgrid(xx, yy)
    zg = (32.0 + np.linspace(0.0, 96.0, 41, dtype=np.float32)[:, None]) * np.ones((1, 25), dtype=np.float32)
    mesh = tifxyz.Tifxyz(
        xyz=np.stack([xg, yg, zg], axis=0),
        valid=np.ones((41, 25), dtype=bool),
        stride=8.0,
        meta={"format": "tifxyz", "scale": [0.125, 0.125], "uuid": "parallel_s3_test"},
    )

    # 1. Required chunk planner covers every chunk sampled by sample_layers
    vol_ref = _make_multichunk_volume(vol_arr, chunks=(32, 32, 32), max_cached_chunks=256, workers=1)
    planned = md.required_chunks_for_mesh_box(mesh, vol_ref.spec, 0, 320, 0, 192, offsets=list(range(-8, 9)))
    assert len(planned) >= 8
    assert planned == list(dict.fromkeys(planned))  # deterministic deduplicated

    sync = md.render_chunk_shift0(
        mesh, vol_ref, 0, 320, 0, 192, band_px=1024, prefetch_s3=False, prefetch_workers=1, compute_workers=1
    )
    # Every chunk actually loaded by sync must be covered by required_chunks_for_mesh_box
    assert set(vol_ref._seen.keys()).issubset(set(planned))

    # 2. Full-chunk parallel burst (vol_cap >= len(planned)) matches sync bit-for-bit
    vol_burst = _make_multichunk_volume(vol_arr, chunks=(32, 32, 32), max_cached_chunks=256, workers=4)
    par_burst = md.render_chunk_shift0(
        mesh, vol_burst, 0, 320, 0, 192, band_px=256, prefetch_s3=True, prefetch_workers=4, compute_workers=2
    )
    np.testing.assert_array_equal(par_burst["stack"], sync["stack"])
    np.testing.assert_array_equal(par_burst["geometric"], sync["geometric"])
    np.testing.assert_array_equal(par_burst["good"], sync["good"])
    np.testing.assert_array_equal(par_burst["villa"], sync["villa"])
    assert par_burst["s3_prefetch"]["enabled"] is True
    assert par_burst["s3_prefetch"]["loaded"] >= len(vol_ref._seen)

    # 3. Tight RAM cache with disk-backed cache -> exercises overlapped next-band + disk_only warming!
    raw_base = _make_multichunk_volume(vol_arr, chunks=(32, 32, 32), max_cached_chunks=256, workers=4)
    disk_fetch = cs.disk_cached(
        raw_base._fetch,
        tmp_path / "disk_cache",
        array_uri="s3://vesuvius-challenge-open-data/test/0",
        zarray_sha256="a" * 64,
        expected_chunk_bytes=32 * 32 * 32,
    )
    # Set max_cached_chunks smaller than total chunk union (but >= max single tile) to force Case 2 (overlapped banded prefetch)
    b0_chunks = md.required_chunks_for_mesh_box(
        mesh, raw_base.spec, 0, 256, 0, 192, offsets=list(range(-8, 9)), tile=64
    )
    all_chunks_64 = md.required_chunks_for_mesh_box(
        mesh, raw_base.spec, 0, 320, 0, 192, offsets=list(range(-8, 9)), tile=64
    )
    tight_cap = max(len(b0_chunks), len(all_chunks_64) - 4)
    assert tight_cap < len(all_chunks_64)
    vol_tight = cs.ChunkedVolume(raw_base.spec, disk_fetch, max_cached_chunks=tight_cap, workers=4)
    par_tight = md.render_chunk_shift0(
        mesh, vol_tight, 0, 320, 0, 192, tile=64, band_px=256, prefetch_s3=True, prefetch_workers=4, compute_workers=2
    )
    np.testing.assert_array_equal(par_tight["stack"], sync["stack"])
    np.testing.assert_array_equal(par_tight["good"], sync["good"])

    # 4. ParallelChunkPrefetcher preserves exact deterministic chunk order and bit-exact outputs across 3 chunks
    chunks_3 = [(0, 128, 0, 192), (96, 224, 0, 192), (192, 320, 0, 192)]
    vol_look = cs.ChunkedVolume(raw_base.spec, disk_fetch, max_cached_chunks=256, workers=4)
    prefetcher = md.ParallelChunkPrefetcher(
        mesh,
        vol_look,
        chunks_3,
        offsets=list(range(-8, 9)),
        prefetch_workers=4,
        compute_workers=2,
        s3_lookahead_chunks=2,
        band_px=256,
    )
    yielded = list(prefetcher)
    assert [(r0, r1, c0, c1) for r0, r1, c0, c1, _ in yielded] == chunks_3
    for r0, r1, c0, c1, rec in yielded:
        ref_rec = md.render_chunk_shift0(
            mesh, vol_ref, r0, r1, c0, c1, prefetch_s3=False, prefetch_workers=1, compute_workers=1
        )
        np.testing.assert_array_equal(rec["stack"], ref_rec["stack"])
        np.testing.assert_array_equal(rec["villa"], ref_rec["villa"])

    # 5. Parallel rotate_stack_upright (workers=4) is bit-exact to sequential (workers=1)
    rot_seq = vr.rotate_stack_upright(sync["stack"], 1.0, masks={"villa": sync["villa"]}, order=1, workers=1)
    rot_par = vr.rotate_stack_upright(sync["stack"], 1.0, masks={"villa": sync["villa"]}, order=1, workers=4)
    np.testing.assert_array_equal(rot_par["stack"], rot_seq["stack"])
    np.testing.assert_array_equal(rot_par["masks"]["villa"], rot_seq["masks"]["villa"])

    # 6. ParallelChunkPrefetcher bounds checks and deterministic error propagation
    with pytest.raises(ValueError, match="s3_lookahead_chunks"):
        md.ParallelChunkPrefetcher(mesh, vol_look, chunks_3, s3_lookahead_chunks=-1)
    with pytest.raises(ValueError, match="s3_lookahead_chunks"):
        md.ParallelChunkPrefetcher(
            mesh, vol_look, chunks_3, s3_lookahead_chunks=md.MAX_S3_LOOKAHEAD_CHUNKS + 1
        )
    with pytest.raises(ValueError, match="max_workers"):
        md.ParallelChunkPrefetcher(mesh, vol_look, chunks_3, prefetch_workers=0)

    def _boom_hook(_idx: cs.ChunkIndex) -> None:
        raise cs.VolumeError("S3 HTTP 403 forbidden")

    vol_boom = _make_multichunk_volume(vol_arr, chunks=(32, 32, 32), max_cached_chunks=256, fetch_hook=_boom_hook)
    with pytest.raises(cs.VolumeError, match="403"):
        list(
            md.ParallelChunkPrefetcher(
                mesh, vol_boom, chunks_3, prefetch_workers=2, s3_lookahead_chunks=1, max_retries=1
            )
        )


def test_required_chunks_for_submesh_prevents_wrap_seam_aabb_explosion() -> None:
    """Regression for PHerc0846B-hx5 wrap-seam / tear AABB explosion (#34).

    Verifies that tiles straddling huge wrap-seam discontinuities (both > BLOCK_VOXEL_BUDGET and
    thin 1D jumps > 512 vx), degenerate stretched 1x1 bridged cells, and stray isolated valid
    nodes NEVER explode into multi-GB whole-scroll Cartesian chunk boxes.
    """
    # PHerc0846B-scale 128^3 Zarr spec
    spec = cs.ArraySpec(shape=(13926, 7859, 7859), chunks=(128, 128, 128))
    offsets = list(range(-8, 9))
    stride = 16.0

    # Case A: 256x256 tile straddling a valid=False wrap-seam jumping (+3000, +2500, +400) vx
    # Un-split AABB would span 24 x 20 x 4 = 1,920 chunks (~3.8 GB) for ONE single tile!
    gh, gw = 17, 17  # 256x256 px at stride=16
    xyz = np.zeros((3, gh, gw), dtype=np.float32)
    valid = np.ones((gh, gw), dtype=bool)
    ii, jj = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    # Left half (cols 0..7): wrap 1 around (x=1000, y=1000, z=5000)
    xyz[0, :, :8] = 1000.0 + jj[:, :8] * 16.0
    xyz[1, :, :8] = 1000.0 + ii[:, :8] * 16.0
    xyz[2, :, :8] = 5000.0 + ii[:, :8] * 2.0
    # Seam column (col 8): invalid tear gap
    valid[:, 8] = False
    xyz[:, :, 8] = -1.0
    # Right half (cols 9..16): wrap 2 jumped across scroll to (x=4000, y=3500, z=5400)
    xyz[0, :, 9:] = 4000.0 + (jj[:, 9:] - 9.0) * 16.0
    xyz[1, :, 9:] = 3500.0 + ii[:, 9:] * 16.0
    xyz[2, :, 9:] = 5400.0 + ii[:, 9:] * 2.0
    mesh_seam = tifxyz.Tifxyz(xyz=xyz, valid=valid, stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]})

    seam_chunks = md.required_chunks_for_mesh_box(mesh_seam, spec, 0, 256, 0, 256, offsets=offsets, tile=256)
    assert 4 <= len(seam_chunks) <= 48, f"Wrap-seam exploded to {len(seam_chunks)} chunks!"
    # Verify ZERO bogus empty interior chunks between the two wraps (x in 1500..3500 -> cx in 12..27)
    assert all(not (12 <= cx <= 27) for (_, _, cx) in seam_chunks)

    # Case B: Thin 1D wrap jump (+3000 in X, 100 in Y, 60 in Z = 18M < BLOCK_VOXEL_BUDGET)
    # Caught by max_axis_span guard!
    xyz_1d = xyz.copy()
    xyz_1d[0, :, 9:] = 4000.0 + (jj[:, 9:] - 9.0) * 16.0
    xyz_1d[1, :, 9:] = 1000.0 + ii[:, 9:] * 4.0
    xyz_1d[2, :, 9:] = 5000.0 + ii[:, 9:] * 2.0
    mesh_1d = tifxyz.Tifxyz(xyz=xyz_1d, valid=valid.copy(), stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]})
    chunks_1d = md.required_chunks_for_mesh_box(mesh_1d, spec, 0, 256, 0, 256, offsets=offsets, tile=256)
    assert 4 <= len(chunks_1d) <= 48, f"Thin 1D tear exploded to {len(chunks_1d)} chunks!"
    assert all(not (12 <= cx <= 27) for (_, _, cx) in chunks_1d)

    # Case C: Degenerate bridged single 1x1 cell with ALL 4 corners valid jumping +3000 vx across scroll
    xyz_br = np.zeros((3, 2, 2), dtype=np.float32)
    xyz_br[:, :, 0] = np.array([[1000.0, 1000.0], [1000.0, 1016.0], [5000.0, 5000.0]], dtype=np.float32)
    xyz_br[:, :, 1] = np.array([[4000.0, 4000.0], [3500.0, 3516.0], [5400.0, 5400.0]], dtype=np.float32)
    mesh_br = tifxyz.Tifxyz(
        xyz=xyz_br, valid=np.ones((2, 2), dtype=bool), stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]}
    )
    chunks_br = md.required_chunks_for_mesh_box(mesh_br, spec, 0, 16, 0, 16, offsets=offsets, tile=256)
    assert 2 <= len(chunks_br) <= 32, f"Degenerate 1x1 bridged cell exploded to {len(chunks_br)} chunks!"
    assert all(not (12 <= cx <= 27) for (_, _, cx) in chunks_br)

    # Case D: Isolated stray valid node 4000 vx away (not part of any 4-corner-valid cell) adds 0 chunks!
    xyz_stray = np.zeros((3, 5, 5), dtype=np.float32)
    valid_stray = np.zeros((5, 5), dtype=bool)
    valid_stray[:3, :3] = True
    i3, j3 = np.meshgrid(np.arange(3, dtype=np.float32), np.arange(3, dtype=np.float32), indexing="ij")
    xyz_stray[0, :3, :3] = 1000.0 + j3 * 16.0
    xyz_stray[1, :3, :3] = 1000.0 + i3 * 16.0
    xyz_stray[2, :3, :3] = 5000.0
    mesh_clean = tifxyz.Tifxyz(
        xyz=xyz_stray.copy(), valid=valid_stray.copy(), stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]}
    )
    valid_stray[4, 4] = True
    xyz_stray[:, 4, 4] = [6000.0, 6000.0, 9000.0]
    mesh_with_stray = tifxyz.Tifxyz(
        xyz=xyz_stray, valid=valid_stray, stride=stride, meta={"scale": [1.0 / stride, 1.0 / stride]}
    )
    assert md.required_chunks_for_mesh_box(mesh_with_stray, spec, 0, 64, 0, 64, offsets=offsets) == (
        md.required_chunks_for_mesh_box(mesh_clean, spec, 0, 64, 0, 64, offsets=offsets)
    )




