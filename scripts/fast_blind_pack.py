"""CLI to build or score a lean Gate-3 fast blind triage pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from vesuvius_lab import fast_blind as fb
from vesuvius_lab import storage


def _queued_default_panels(data_root: Path) -> list[fb.PanelSpec]:
    """Assemble the 12 queued Gate-2 windows (9 PHerc1203 + 3 PHerc0813) + matched controls + PHerc0846B anchors."""
    outputs = data_root / "outputs"
    p1203 = outputs / "pherc1203-grown-cpu-read-20261126"
    p0813 = outputs / "eligible-growth-batch2-pherc0813-pherc0358-20261127" / "pipeline" / "out" / "maps"
    p0846b = outputs / "cpu-reader-parity-pherc0846b-20261126" / "run2-villa-mask"
    p0846b_fwd = (
        p0846b
        / "PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750_reader-v3_raw_cpu.tif"
    )
    p0846b_rev = (
        p0846b
        / "PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750_reader-v3_raw_cpu_reversed.tif"
    )

    candidates = [
        # PHerc0813 (3 windows — batch 2)
        ("PHerc0813_z11800_f70_r0_c0", "PHerc0813", "PHerc0813_z11800_f70",
         p0813 / "PHerc0813_z11800_f70_forward_reader-v3_raw.tif",
         p0813 / "PHerc0813_z11800_f70_reversed_reader-v3_raw.tif", 0, 0),
        ("PHerc0813_z11800_f70_r512_c0", "PHerc0813", "PHerc0813_z11800_f70",
         p0813 / "PHerc0813_z11800_f70_forward_reader-v3_raw.tif",
         p0813 / "PHerc0813_z11800_f70_reversed_reader-v3_raw.tif", 512, 0),
        ("PHerc0813_z6800_f70_r512_c512", "PHerc0813", "PHerc0813_z6800_f70",
         p0813 / "PHerc0813_z6800_f70_forward_reader-v3_raw.tif",
         p0813 / "PHerc0813_z6800_f70_reversed_reader-v3_raw.tif", 512, 512),
        # PHerc1203 (9 windows — organizer meshes)
        ("20250925165041633_r512_c0", "PHerc1203", "auto_grown_20250925165041633",
         p1203 / "auto_grown_20250925165041633" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20250925165041633" / "reversed_reader-v3_raw.tif", 512, 0),
        ("20250925165041633_r512_c512", "PHerc1203", "auto_grown_20250925165041633",
         p1203 / "auto_grown_20250925165041633" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20250925165041633" / "reversed_reader-v3_raw.tif", 512, 512),
        ("20250925165041633_r0_c512", "PHerc1203", "auto_grown_20250925165041633",
         p1203 / "auto_grown_20250925165041633" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20250925165041633" / "reversed_reader-v3_raw.tif", 0, 512),
        ("20251005231446965_r2048_c0", "PHerc1203", "auto_grown_20251005231446965",
         p1203 / "auto_grown_20251005231446965" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005231446965" / "reversed_reader-v3_raw.tif", 2048, 0),
        ("20251005231446965_r2048_c512", "PHerc1203", "auto_grown_20251005231446965",
         p1203 / "auto_grown_20251005231446965" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005231446965" / "reversed_reader-v3_raw.tif", 2048, 512),
        ("20251005231446965_r2048_c1024", "PHerc1203", "auto_grown_20251005231446965",
         p1203 / "auto_grown_20251005231446965" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005231446965" / "reversed_reader-v3_raw.tif", 2048, 1024),
        ("20251005230830031_r2048_c0", "PHerc1203", "auto_grown_20251005230830031",
         p1203 / "auto_grown_20251005230830031" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005230830031" / "reversed_reader-v3_raw.tif", 2048, 0),
        ("20251005230830031_r1536_c0", "PHerc1203", "auto_grown_20251005230830031",
         p1203 / "auto_grown_20251005230830031" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005230830031" / "reversed_reader-v3_raw.tif", 1536, 0),
        ("20251005230830031_r512_c0", "PHerc1203", "auto_grown_20251005230830031",
         p1203 / "auto_grown_20251005230830031" / "forward_reader-v3_raw.tif",
         p1203 / "auto_grown_20251005230830031" / "reversed_reader-v3_raw.tif", 512, 0),
    ]

    panels: list[fb.PanelSpec] = []
    for sid, scroll, mesh, fwd, _, r, c in candidates:
        panels.append(fb.PanelSpec(sid, "candidate_forward", fwd, r, c, scroll=scroll, mesh=mesh, polarity="fwd"))

    rev_picks = [candidates[0], candidates[1], candidates[2], candidates[3], candidates[6], candidates[9]]
    for sid, scroll, mesh, _, rev, r, c in rev_picks:
        panels.append(fb.PanelSpec(f"{sid}__reversed", "control_reversed", rev, r, c, scroll=scroll, mesh=mesh, polarity="rev"))
    panels.append(
        fb.PanelSpec(
            "PHerc0846B_r2560_c2048__reversed", "control_reversed", p0846b_rev, 2560, 2048,
            scroll="PHerc0846B", mesh="awarded_surface", polarity="rev", note="reversed control of awarded passage",
        )
    )

    for idx, (sid, scroll, mesh, fwd, _, r, c) in enumerate([candidates[0], candidates[3], candidates[6]]):
        panels.append(
            fb.PanelSpec(
                f"{sid}__shuffled128", "control_shuffled", fwd, r, c,
                scroll=scroll, mesh=mesh, polarity="fwd", shuffle_block_px=128, shuffle_seed=20261127 + idx,
            )
        )

    for sid, r, c, note in [
        ("PHerc0846B_pos_yellow_green", 512, 2048, "covers yellow + green awarded groups"),
        ("PHerc0846B_pos_magenta_orange", 2048, 2048, "covers magenta + orange awarded groups"),
        ("PHerc0846B_pos_orange_blue", 2560, 2048, "covers magenta/orange/blue awarded passage (rank 3)"),
        ("PHerc0846B_pos_yellow_top", 0, 2560, "covers yellow/green top-ranked claim window (rank 2)"),
    ]:
        panels.append(
            fb.PanelSpec(
                sid, "positive_anchor", p0846b_fwd, r, c,
                scroll="PHerc0846B", mesh="awarded_surface", polarity="fwd", note=note,
            )
        )
    return panels


def _resolve_out_relpath(out_dir: Path, raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (out_dir / p)


def _resolve_mesh_shift0_maps(
    out_dir: Path,
    mesh: str,
    mesh_info: dict[str, Any],
) -> tuple[Path, Path]:
    maps_dir = out_dir / "maps"
    mp = mesh_info.get("map_paths") or {}
    if mp.get("forward") and mp.get("reversed"):
        return _resolve_out_relpath(out_dir, mp["forward"]), _resolve_out_relpath(out_dir, mp["reversed"])
    return maps_dir / f"{mesh}_forward_reader-v3_raw.tif", maps_dir / f"{mesh}_reversed_reader-v3_raw.tif"


def _select_clean_blank_window(mesh_info: dict[str, Any]) -> tuple[int, int, int, float]:
    """Choose the cleanest interior blank window on a non-candidate patch (zero edge cutouts)."""
    stats = mesh_info.get("statistics") or mesh_info.get("statistics_margin96") or {}
    win_px = int(stats.get("window_px") or 2136)
    windows = list(stats.get("best_windows") or [])
    if not windows:
        return 0, 0, win_px, float(stats.get("share_fwd") or 0.0)
    # Prefer interior windows (row>0 & col>0 or largest interior_px) with lowest positive share
    best = min(
        windows,
        key=lambda w: (
            max(float(w.get("share_fwd") or 0.0), float(w.get("share_rev") or 0.0)),
            0 if (int(w.get("row", 0)) > 0 and int(w.get("col", 0)) > 0) else 1,
            -int(w.get("interior_px") or 0),
            int(w.get("row", 0)),
            int(w.get("col", 0)),
        ),
    )
    score = max(float(best.get("share_fwd") or 0.0), float(best.get("share_rev") or 0.0))
    return int(best.get("row", 0)), int(best.get("col", 0)), win_px, score


def _wave_panels_from_pipelines(
    pipeline_out_dirs: list[Path],
    data_root: Path,
    *,
    include_gate1_min_diff: float = 0.05,
    include_gate1_min_argus_ratio: float = 1.5,
    negative_control_mode: str = "blank",
    prefer_optimal_shift: bool = True,
    prefer_autofocus: bool = False,
    num_blank_controls: int = 4,
    positive_anchor_fwd: Path | None = None,
    positive_anchor_rev: Path | None = None,
) -> list[fb.PanelSpec]:
    """Assemble candidate windows from one or more completed pipeline ``out/`` directories.

    Includes every Gate-2 pass, plus optional high-excess Gate-1 passes (e.g. ``shift in {-2..+2}``
    with large reader excess and moderate verifier excess), matched depth-reversed controls,
    genuine disjoint non-candidate blank-patch controls (default ``negative_control_mode="blank"``,
    zero mosaic seams; legacy ``"shuffled"`` fallback available explicitly), and 4 calibrated
    PHerc0846B known-answer positive anchors. Automatically routes candidates (and matched
    reversed controls) to saved optimal-shift ``.tif`` maps when present and
    ``prefer_optimal_shift=True``.
    """
    neg_mode = str(negative_control_mode).strip().lower()
    if neg_mode not in ("blank", "shuffled"):
        raise ValueError(f"negative_control_mode must be 'blank' or 'shuffled', got {negative_control_mode!r}")

    outputs = data_root / "outputs"
    p0846b = outputs / "cpu-reader-parity-pherc0846b-20261126" / "run2-villa-mask"
    p0846b_fwd = (
        Path(positive_anchor_fwd)
        if positive_anchor_fwd is not None
        else p0846b / "PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750_reader-v3_raw_cpu.tif"
    )
    p0846b_rev = (
        Path(positive_anchor_rev)
        if positive_anchor_rev is not None
        else p0846b / "PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750_reader-v3_raw_cpu_reversed.tif"
    )

    candidates: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    non_candidate_pool: list[dict[str, Any]] = []
    all_cand_meshes: set[str] = set()

    for out_dir in pipeline_out_dirs:
        out_dir = Path(out_dir)
        gs_path = out_dir / "gates_summary.json"
        res_path = out_dir / "results.json"
        if not gs_path.is_file() or not res_path.is_file():
            raise FileNotFoundError(f"Expected gates_summary.json and results.json in {out_dir}")
        gates_doc = json.loads(gs_path.read_text(encoding="utf-8"))
        gate_rows = gates_doc["rows"] if isinstance(gates_doc, dict) else gates_doc
        results = json.loads(res_path.read_text(encoding="utf-8"))

        cand_meshes: set[str] = set()
        for entry in gate_rows:
            g1 = entry.get("gate1") or {}
            g2 = entry.get("gate2") or {}
            if not g1.get("pass"):
                continue
            g2_pass = bool(g2.get("pass"))
            raw_ratio = g2.get("ratio")
            g2_ratio = float("inf") if raw_ratio == "inf" else float(raw_ratio or 0.0)
            g1_peak = float(g1.get("forward_peak_share") or 0.0)
            g1_rev = float(g1.get("reversed_max_share") or 0.0)
            g1_excess = g1_peak - g1_rev
            high_excess_g1 = (
                include_gate1_min_diff > 0
                and g1_excess >= include_gate1_min_diff
                and g2_ratio >= include_gate1_min_argus_ratio
            )
            if not (g2_pass or high_excess_g1):
                continue
            sid = str(entry["label"])
            if sid in seen_sids:
                continue
            seen_sids.add(sid)
            mesh = str(g2.get("mesh") or sid.rsplit("_r", 1)[0])
            mesh_info = results.get(mesh, {})
            scroll = str(g2.get("scroll") or mesh_info.get("scroll", ""))
            row_px = int(g2["row"])
            col_px = int(g2["col"])
            polarity = str(
                entry.get("polarity") or g1.get("polarity") or g2.get("polarity") or "fwd"
            ).strip().lower()
            if polarity not in ("fwd", "rev"):
                raise ValueError(f"{sid}: unsupported polarity {polarity!r} (expected 'fwd' or 'rev')")
            ctrl_polarity = "fwd" if polarity == "rev" else "rev"

            fwd0, rev0 = _resolve_mesh_shift0_maps(out_dir, mesh, mesh_info)
            cand_map, ctrl_map = (rev0, fwd0) if polarity == "rev" else (fwd0, rev0)
            cand_shift: int | float = 0
            ctrl_shift: int | float = 0
            cand_is_crop = False
            ctrl_is_crop = False
            win_px = int((mesh_info.get("statistics") or {}).get("window_px") or 2136)
            model_name = str(entry.get("primary_model") or mesh_info.get("primary_model") or "reader_v3")

            g1_file_doc: dict[str, Any] | None = None
            opt_meta = entry.get("optimal_shift_map")
            af_meta = entry.get("autofocus")
            if opt_meta is None or (prefer_autofocus and af_meta is None):
                g1_file = out_dir / "gate1" / f"{sid}.json"
                if g1_file.is_file():
                    g1_file_doc = json.loads(g1_file.read_text(encoding="utf-8"))
                    if opt_meta is None:
                        opt_meta = g1_file_doc.get("optimal_shift_map")
                    if af_meta is None:
                        af_meta = g1_file_doc.get("autofocus")
            if opt_meta is None:
                opt_meta = (mesh_info.get("optimal_shift_windows") or {}).get(sid)
            if af_meta is None:
                af_meta = (mesh_info.get("autofocus_windows") or {}).get(sid)

            routed_autofocus = False
            if prefer_autofocus and isinstance(af_meta, dict) and af_meta.get("primary_map_path"):
                af_prim = _resolve_out_relpath(out_dir, af_meta["primary_map_path"])
                if af_prim.is_file():
                    cand_map = af_prim
                    cand_shift = af_meta.get("anchor_shift", g1.get("forward_peak_shift", 0))
                    cand_is_crop = bool(af_meta.get("is_window_crop", True))
                    if af_meta.get("window_px"):
                        win_px = int(af_meta["window_px"])
                    if af_meta.get("model"):
                        model_name = str(af_meta["model"])
                    if af_meta.get("control_map_path"):
                        af_ctrl = _resolve_out_relpath(out_dir, af_meta["control_map_path"])
                        if af_ctrl.is_file():
                            ctrl_map = af_ctrl
                            ctrl_shift = cand_shift
                            ctrl_is_crop = cand_is_crop
                    routed_autofocus = True

            if (not routed_autofocus) and prefer_optimal_shift and isinstance(opt_meta, dict) and opt_meta.get("primary_map_path"):
                opt_prim = _resolve_out_relpath(out_dir, opt_meta["primary_map_path"])
                if opt_prim.is_file():
                    cand_map = opt_prim
                    cand_shift = opt_meta.get("best_shift", g1.get("forward_peak_shift", 0))
                    cand_is_crop = bool(opt_meta.get("is_window_crop", True))
                    if opt_meta.get("window_px"):
                        win_px = int(opt_meta["window_px"])
                    if opt_meta.get("model"):
                        model_name = str(opt_meta["model"])
                    if opt_meta.get("control_map_path"):
                        opt_ctrl = _resolve_out_relpath(out_dir, opt_meta["control_map_path"])
                        if opt_ctrl.is_file():
                            ctrl_map = opt_ctrl
                            ctrl_shift = cand_shift
                            ctrl_is_crop = cand_is_crop

            pol_tag = " [polarity=rev]" if polarity == "rev" else ""
            if routed_autofocus:
                shift_tag = f" [autofocus anchor={cand_shift}]"
            elif cand_is_crop or cand_shift != 0:
                shift_tag = f" [opt_shift={cand_shift}]"
            else:
                shift_tag = ""
            ratio_str = "inf" if raw_ratio == "inf" else f"{g2_ratio:.2f}x"
            note = (
                f"Gate2 PASS (shift {g1.get('forward_peak_shift')}, argus {ratio_str}){pol_tag}{shift_tag}"
                if g2_pass
                else f"High-excess Gate1 PASS (shift {g1.get('forward_peak_shift')}, g1_excess {g1_excess:.3f}, argus {ratio_str}){pol_tag}{shift_tag}"
            )
            candidates.append(
                {
                    "sid": sid,
                    "scroll": scroll,
                    "mesh": mesh,
                    "cand_map": cand_map,
                    "ctrl_map": ctrl_map,
                    "row": row_px,
                    "col": col_px,
                    "window_px": win_px,
                    "polarity": polarity,
                    "ctrl_polarity": ctrl_polarity,
                    "cand_shift": cand_shift,
                    "ctrl_shift": ctrl_shift,
                    "cand_is_crop": cand_is_crop,
                    "ctrl_is_crop": ctrl_is_crop,
                    "model_name": model_name,
                    "note": note,
                }
            )
            cand_meshes.add(mesh)
            all_cand_meshes.add(mesh)

        for mesh, info in sorted(results.items()):
            if mesh in cand_meshes or info.get("excluded"):
                continue
            fwd0, _ = _resolve_mesh_shift0_maps(out_dir, mesh, info)
            if fwd0.is_file():
                br, bc, bwin, bscore = _select_clean_blank_window(info)
                non_candidate_pool.append(
                    {
                        "mesh": mesh,
                        "scroll": str(info.get("scroll", "")),
                        "map_path": fwd0,
                        "row": br,
                        "col": bc,
                        "window_px": bwin,
                        "blank_score": bscore,
                        "model_name": str(info.get("primary_model") or "reader_v3"),
                    }
                )

    if not candidates:
        raise ValueError("No Gate-2 or high-excess Gate-1 candidates found in provided pipeline dirs.")

    # Filter out any non-candidate entry whose mesh was a candidate in another pipeline dir
    disjoint_non_cands = [item for item in non_candidate_pool if item["mesh"] not in all_cand_meshes]
    disjoint_non_cands.sort(key=lambda d: (d["blank_score"], d["mesh"]))

    panels: list[fb.PanelSpec] = []
    for c in candidates:
        panels.append(
            fb.PanelSpec(
                c["sid"],
                "candidate_forward",
                c["cand_map"],
                c["row"],
                c["col"],
                window_px=c["window_px"],
                scroll=c["scroll"],
                mesh=c["mesh"],
                note=c["note"],
                shift=c["cand_shift"],
                polarity=c["polarity"],
                map_is_window_crop=c["cand_is_crop"],
                model_name=c["model_name"],
            )
        )

    # Matched depth-reversed controls: up to 2 per distinct candidate mesh + PHerc0846B reversed
    rev_count_by_mesh: dict[str, int] = {}
    for c in candidates:
        mesh = c["mesh"]
        if rev_count_by_mesh.get(mesh, 0) < 2:
            panels.append(
                fb.PanelSpec(
                    f"{c['sid']}__reversed",
                    "control_reversed",
                    c["ctrl_map"],
                    c["row"],
                    c["col"],
                    window_px=c["window_px"],
                    scroll=c["scroll"],
                    mesh=mesh,
                    shift=c["ctrl_shift"],
                    polarity=c["ctrl_polarity"],
                    map_is_window_crop=c["ctrl_is_crop"],
                    model_name=c["model_name"],
                )
            )
            rev_count_by_mesh[mesh] = rev_count_by_mesh.get(mesh, 0) + 1
    panels.append(
        fb.PanelSpec(
            "PHerc0846B_r2560_c2048__reversed",
            "control_reversed",
            p0846b_rev,
            2560,
            2048,
            scroll="PHerc0846B",
            mesh="awarded_surface",
            polarity="rev",
            note="reversed control of awarded passage",
        )
    )

    # Disjoint non-candidate negative controls: genuine blank papyrus patches by default (zero mosaic seams)
    if neg_mode == "blank":
        for item in disjoint_non_cands[: max(0, int(num_blank_controls))]:
            panels.append(
                fb.PanelSpec(
                    f"{item['mesh']}_r{item['row']}_c{item['col']}__blank",
                    "control_blank",
                    item["map_path"],
                    item["row"],
                    item["col"],
                    window_px=item["window_px"],
                    scroll=item["scroll"],
                    mesh=item["mesh"],
                    shift=0,
                    polarity="fwd",
                    model_name=item["model_name"],
                    note="disjoint non-candidate blank-patch control (zero mosaic seams)",
                )
            )
    else:
        for idx, item in enumerate(disjoint_non_cands[: max(0, int(num_blank_controls))]):
            panels.append(
                fb.PanelSpec(
                    f"{item['mesh']}_r0_c0__shuffled128",
                    "control_shuffled",
                    item["map_path"],
                    0,
                    0,
                    window_px=item["window_px"],
                    scroll=item["scroll"],
                    mesh=item["mesh"],
                    shuffle_block_px=128,
                    shuffle_seed=20261128 + idx,
                    shift=0,
                    polarity="fwd",
                    model_name=item["model_name"],
                    note="legacy shuffled non-candidate control",
                )
            )

    # 4 calibrated PHerc0846B positive anchors
    for sid, r, c, note in [
        ("PHerc0846B_pos_yellow_green", 512, 2048, "covers yellow + green awarded groups"),
        ("PHerc0846B_pos_magenta_orange", 2048, 2048, "covers magenta + orange awarded groups"),
        ("PHerc0846B_pos_orange_blue", 2560, 2048, "covers magenta/orange/blue awarded passage (rank 3)"),
        ("PHerc0846B_pos_yellow_top", 0, 2560, "covers yellow/green top-ranked claim window (rank 2)"),
    ]:
        panels.append(
            fb.PanelSpec(
                sid,
                "positive_anchor",
                p0846b_fwd,
                r,
                c,
                scroll="PHerc0846B",
                mesh="awarded_surface",
                polarity="fwd",
                note=note,
            )
        )
    return panels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bq = sub.add_parser("build-queued", help="Build fast blind triage pack for the 12 queued Gate-2 windows.")
    p_bq.add_argument("--pack-id", default="fast_triage_20261127")
    p_bq.add_argument("--readers-root", type=Path, default=Path("C:/vesuvius_readers"))
    p_bq.add_argument("--data-root", type=Path, default=None)
    p_bq.add_argument("--scale", type=float, default=0.5)
    p_bq.add_argument("--seed", type=int, default=None)

    p_bw = sub.add_parser("build-wave", help="Build fast blind triage pack from completed pipeline out/ dirs.")
    p_bw.add_argument("--pack-id", required=True)
    p_bw.add_argument("--pipeline-dir", type=Path, action="append", required=True)
    p_bw.add_argument("--include-gate1-min-diff", type=float, default=0.05)
    p_bw.add_argument("--include-gate1-min-argus-ratio", type=float, default=1.5)
    p_bw.add_argument(
        "--negative-control-mode",
        choices=("blank", "shuffled"),
        default="blank",
        help="Non-candidate negative controls: 'blank' (genuine disjoint patches, default) or 'shuffled' (legacy).",
    )
    p_bw.add_argument("--num-blank-controls", type=int, default=4, help="Max disjoint non-candidate controls (default: 4).")
    p_bw.add_argument(
        "--use-shift0",
        action="store_true",
        default=False,
        help="Force shift=0 maps even when optimal-shift .tif maps are available.",
    )
    p_bw.add_argument(
        "--prefer-autofocus",
        action="store_true",
        default=False,
        help="Prefer sub-voxel local autofocus .tif maps (with matched autofocus reversed controls) when present.",
    )
    p_bw.add_argument("--positive-anchor-fwd", type=Path, default=None, help="Optional PHerc0846B positive anchor forward .tif.")
    p_bw.add_argument("--positive-anchor-rev", type=Path, default=None, help="Optional PHerc0846B positive anchor reversed .tif.")
    p_bw.add_argument("--readers-root", type=Path, default=Path("C:/vesuvius_readers"))
    p_bw.add_argument("--data-root", type=Path, default=None)
    p_bw.add_argument("--scale", type=float, default=0.5)
    p_bw.add_argument("--seed", type=int, default=None)

    p_sc = sub.add_parser("score", help="Score completed reader verdict JSON files against key.json.")
    p_sc.add_argument("--key", type=Path, required=True)
    p_sc.add_argument("verdicts", type=Path, nargs="+")
    p_sc.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd in ("build-queued", "build-wave"):
        cfg = storage.load_storage_config()
        disk = storage.check_disk_guards(cfg)
        if not disk["ok"]:
            raise SystemExit(f"Disk guard tripped: {disk}")
        data_root = args.data_root or cfg.data_root
        if args.cmd == "build-queued":
            panels = _queued_default_panels(data_root)
        else:
            panels = _wave_panels_from_pipelines(
                args.pipeline_dir,
                data_root,
                include_gate1_min_diff=args.include_gate1_min_diff,
                include_gate1_min_argus_ratio=args.include_gate1_min_argus_ratio,
                negative_control_mode=args.negative_control_mode,
                prefer_optimal_shift=not bool(args.use_shift0),
                prefer_autofocus=bool(args.prefer_autofocus),
                num_blank_controls=args.num_blank_controls,
                positive_anchor_fwd=args.positive_anchor_fwd,
                positive_anchor_rev=args.positive_anchor_rev,
            )
        missing = [str(p.map_path) for p in panels if not p.map_path.is_file()]
        if missing:
            raise SystemExit(f"Missing map files: {missing[:5]}")
        report = fb.build_fast_blind_pack(
            args.pack_id,
            panels,
            readers_root=args.readers_root,
            key_dir=data_root / "outputs" / args.pack_id,
            scale=args.scale,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.cmd == "score":
        report = fb.score_fast_blind_pack(args.key, args.verdicts)
        text = json.dumps(report, indent=2)
        print(text)
        if args.out is not None:
            args.out.write_text(text, encoding="utf-8")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
