"""CLI to build or score a lean Gate-3 fast blind triage pack."""

from __future__ import annotations

import argparse
import json
import math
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


def _resolve_window_map_paths(
    out_dir: Path,
    meta: dict[str, Any] | None,
    *,
    prefer_upright: bool = False,
    prefer_fused: bool = False,
) -> dict[str, Any] | None:
    """Resolve primary/control map paths and symmetry tags from an autofocus or optimal-shift metadata dict."""
    if not isinstance(meta, dict):
        return None
    fused = meta.get("fused")
    use_fused = bool(prefer_fused and isinstance(fused, dict))
    src: dict[str, Any] = fused if use_fused else meta
    fusion_method = str(src.get("method") or "") if use_fused else ""
    model_name = str(src.get("model") or meta.get("model") or "")
    is_crop = bool(meta.get("is_window_crop", True))

    if prefer_upright and src.get("upright_primary_map_path"):
        prim = _resolve_out_relpath(out_dir, src["upright_primary_map_path"])
        if prim.is_file():
            ctrl: Path | None = None
            if src.get("upright_control_map_path"):
                cand_ctrl = _resolve_out_relpath(out_dir, src["upright_control_map_path"])
                if cand_ctrl.is_file():
                    ctrl = cand_ctrl
            win_px = int(
                src.get("upright_window_px")
                or meta.get("upright_window_px")
                or meta.get("window_px")
                or 2136
            )
            conv = str(src.get("upright_convention") or meta.get("upright_convention") or "upright")
            return {
                "primary": prim,
                "control": ctrl,
                "is_crop": is_crop,
                "window_px": win_px,
                "model_name": model_name,
                "fusion_method": fusion_method,
                "is_upright": True,
                "orientation_tag": f"upright:{conv}",
            }

    if src.get("primary_map_path"):
        prim = _resolve_out_relpath(out_dir, src["primary_map_path"])
        if prim.is_file():
            ctrl = None
            if src.get("control_map_path"):
                cand_ctrl = _resolve_out_relpath(out_dir, src["control_map_path"])
                if cand_ctrl.is_file():
                    ctrl = cand_ctrl
            win_px = int(meta.get("window_px") or 2136)
            return {
                "primary": prim,
                "control": ctrl,
                "is_crop": is_crop,
                "window_px": win_px,
                "model_name": model_name,
                "fusion_method": fusion_method,
                "is_upright": False,
                "orientation_tag": "native",
            }
    return None


_CANONICAL_0846B_ANCHORS: tuple[tuple[int, int, str, str], ...] = (
    (512, 2048, "PHerc0846B_pos_yellow_green", "covers yellow + green awarded groups"),
    (2048, 2048, "PHerc0846B_pos_magenta_orange", "covers magenta + orange awarded groups"),
    (2560, 2048, "PHerc0846B_pos_orange_blue", "covers magenta/orange/blue awarded passage (rank 3)"),
    (0, 2560, "PHerc0846B_pos_yellow_top", "covers yellow/green top-ranked claim window (rank 2)"),
)


def _extract_positive_anchor_panels_from_pipeline(
    out_dir: Path,
    *,
    prefer_autofocus: bool = False,
    prefer_optimal_shift: bool = True,
    prefer_upright: bool = False,
    prefer_fused: bool = False,
) -> tuple[list[fb.PanelSpec], fb.PanelSpec | None]:
    """Load PHerc0846B positive anchors + matched reversed control from a pipeline ``out/`` dir."""
    out_dir = Path(out_dir)
    res_path = out_dir / "results.json"
    if not res_path.is_file():
        return [], None
    results = json.loads(res_path.read_text(encoding="utf-8"))
    canon_by_rc = {(r, c): (sid, note) for r, c, sid, note in _CANONICAL_0846B_ANCHORS}

    pos_panels: list[fb.PanelSpec] = []
    rev_panel: fb.PanelSpec | None = None
    seen_rc: set[tuple[str, int, int]] = set()

    for mesh, info in sorted(results.items()):
        if str(info.get("scroll", "")).strip().upper() != "PHERC0846B" or info.get("excluded"):
            continue
        af_wins = info.get("autofocus_windows") or {}
        opt_wins = info.get("optimal_shift_windows") or {}
        g1_by_label: dict[str, dict[str, Any]] = {}
        g1_dir = out_dir / "gate1"
        if g1_dir.is_dir():
            for gf in sorted(g1_dir.glob(f"{mesh}_r*_c*.json")):
                doc = json.loads(gf.read_text(encoding="utf-8"))
                g1_by_label[str(doc.get("label") or gf.stem)] = doc

        all_labels = sorted(set(af_wins.keys()) | set(opt_wins.keys()) | set(g1_by_label.keys()))
        win_records: list[tuple[int, int, str, dict[str, Any] | None, dict[str, Any] | None]] = []
        for lbl in all_labels:
            af_m = af_wins.get(lbl) or (g1_by_label.get(lbl) or {}).get("autofocus")
            opt_m = opt_wins.get(lbl) or (g1_by_label.get(lbl) or {}).get("optimal_shift_map")
            src_m = af_m or opt_m or g1_by_label.get(lbl) or {}
            origin = src_m.get("crop_origin")
            if isinstance(origin, list) and len(origin) == 2:
                r_px, c_px = int(origin[0]), int(origin[1])
            elif "row" in src_m and "col" in src_m:
                r_px, c_px = int(src_m["row"]), int(src_m["col"])
            else:
                continue
            win_records.append((r_px, c_px, lbl, af_m, opt_m))

        canon_order = {(r, c): idx for idx, (r, c, _, _) in enumerate(_CANONICAL_0846B_ANCHORS)}
        win_records.sort(key=lambda t: (canon_order.get((t[0], t[1]), 999), t[0], t[1]))

        fwd0, rev0 = _resolve_mesh_shift0_maps(out_dir, mesh, info)
        default_win = int((info.get("statistics") or {}).get("window_px") or 2136)
        default_model = str(info.get("primary_model") or "reader_v3")

        if not win_records and fwd0.is_file():
            for r_px, c_px, sid, note in _CANONICAL_0846B_ANCHORS:
                pos_panels.append(
                    fb.PanelSpec(
                        sid,
                        "positive_anchor",
                        fwd0,
                        r_px,
                        c_px,
                        window_px=default_win,
                        scroll="PHerc0846B",
                        mesh=mesh,
                        polarity="fwd",
                        model_name=default_model,
                        note=note,
                    )
                )
            if rev0.is_file():
                rev_panel = fb.PanelSpec(
                    "PHerc0846B_r2560_c2048__reversed",
                    "control_reversed",
                    rev0,
                    2560,
                    2048,
                    window_px=default_win,
                    scroll="PHerc0846B",
                    mesh=mesh,
                    polarity="rev",
                    model_name=default_model,
                    note="reversed control of awarded passage",
                )
            continue

        for r_px, c_px, lbl, af_m, opt_m in win_records:
            if (mesh, r_px, c_px) in seen_rc:
                continue
            resolved: dict[str, Any] | None = None
            shift_val: int | float = 0
            meta_pol = "fwd"
            if prefer_autofocus and isinstance(af_m, dict):
                resolved = _resolve_window_map_paths(
                    out_dir, af_m, prefer_upright=prefer_upright, prefer_fused=prefer_fused
                )
                if resolved is not None:
                    shift_val = af_m.get("anchor_shift", 0)
                    meta_pol = str(af_m.get("polarity") or "fwd").strip().lower()
            if resolved is None and prefer_optimal_shift and isinstance(opt_m, dict):
                resolved = _resolve_window_map_paths(
                    out_dir, opt_m, prefer_upright=prefer_upright, prefer_fused=prefer_fused
                )
                if resolved is not None:
                    shift_val = opt_m.get("best_shift", 0)
                    meta_pol = str(opt_m.get("polarity") or "fwd").strip().lower()
            if resolved is None:
                if not fwd0.is_file():
                    continue
                resolved = {
                    "primary": fwd0,
                    "control": rev0 if rev0.is_file() else None,
                    "is_crop": False,
                    "window_px": default_win,
                    "model_name": default_model,
                    "fusion_method": "",
                    "is_upright": False,
                    "orientation_tag": "native",
                }
            # Ensure positive anchor uses forward polarity when available
            prim_path = resolved["primary"]
            ctrl_path = resolved["control"]
            if meta_pol == "rev" and ctrl_path is not None:
                prim_path, ctrl_path = ctrl_path, prim_path
            sid, note = canon_by_rc.get((r_px, c_px), (f"PHerc0846B_pos_r{r_px}_c{c_px}", f"PHerc0846B anchor ({lbl})"))
            seen_rc.add((mesh, r_px, c_px))
            pos_panels.append(
                fb.PanelSpec(
                    sid,
                    "positive_anchor",
                    prim_path,
                    r_px,
                    c_px,
                    window_px=resolved["window_px"],
                    scroll="PHerc0846B",
                    mesh=mesh,
                    note=note,
                    shift=shift_val,
                    polarity="fwd",
                    map_is_window_crop=resolved["is_crop"],
                    model_name=resolved["model_name"] or default_model,
                    is_upright=resolved["is_upright"],
                    orientation_tag=resolved["orientation_tag"],
                    fusion_method=resolved["fusion_method"],
                )
            )
            if ctrl_path is not None and ((r_px, c_px) == (2560, 2048) or rev_panel is None):
                rev_panel = fb.PanelSpec(
                    f"PHerc0846B_r{r_px}_c{c_px}__reversed",
                    "control_reversed",
                    ctrl_path,
                    r_px,
                    c_px,
                    window_px=resolved["window_px"],
                    scroll="PHerc0846B",
                    mesh=mesh,
                    note="reversed control of awarded passage",
                    shift=shift_val,
                    polarity="rev",
                    map_is_window_crop=resolved["is_crop"],
                    model_name=resolved["model_name"] or default_model,
                    is_upright=resolved["is_upright"],
                    orientation_tag=resolved["orientation_tag"],
                    fusion_method=resolved["fusion_method"],
                )
    return pos_panels, rev_panel


def _load_adhesion_hn_manifest(
    manifest_path: Path,
    *,
    min_clean_mm: float = 3.0,
    max_blind_vote: int = 1,
) -> list[fb.PanelSpec]:
    """Load verified model-firing adhesion/hard-negative controls from a JSON manifest.

    Strictly enforces:
    - ``verified_blind_max_vote <= 1`` (blocks protected ``2``+``2`` leads such as ``ct17``/``sc26``).
    - ``protected`` is not True.
    - ``clean_distance_mm >= 3.0`` (blocks proximity to known writing).
    - Full symmetry metadata (``model_name``, ``is_upright``, ``orientation_tag``, ``fusion_method``)
      carried through so ``--strict-symmetry`` audits all 5 groups uniformly.
    """
    mpath = Path(manifest_path)
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        entries = raw.get("entries") if "entries" in raw else raw.get("panels")
    else:
        entries = None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Adhesion HN manifest {mpath} must contain a non-empty list of entries")

    specs: list[fb.PanelSpec] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TypeError(f"Adhesion HN entry #{idx} in {mpath} must be a JSON object")
        sid = str(entry.get("source_id") or "").strip()
        scroll = str(entry.get("scroll") or "").strip()
        mesh = str(entry.get("mesh") or "").strip()
        raw_map = entry.get("map_path")
        if not (sid and scroll and mesh and raw_map):
            raise ValueError(
                f"Adhesion HN entry #{idx} in {mpath} requires source_id, scroll, mesh, and map_path"
            )
        if sid in seen_ids:
            raise ValueError(f"Duplicate source_id {sid!r} in adhesion HN manifest {mpath}")
        if bool(entry.get("protected", False)):
            raise ValueError(f"Adhesion HN entry {sid!r} is marked protected and cannot be used as a control")

        raw_vote = entry.get("verified_blind_max_vote")
        if isinstance(raw_vote, bool) or not isinstance(raw_vote, int):
            raise TypeError(
                f"Adhesion HN entry {sid!r} must provide integer verified_blind_max_vote (<= {max_blind_vote})"
            )
        if raw_vote < 0 or raw_vote > int(max_blind_vote):
            raise ValueError(
                f"Adhesion HN entry {sid!r} has verified_blind_max_vote={raw_vote} > {max_blind_vote} "
                "(only verified 0/1 blind-rejected HNs are allowed)"
            )

        raw_dist = entry.get("clean_distance_mm")
        if isinstance(raw_dist, bool) or not isinstance(raw_dist, (int, float)):
            raise TypeError(
                f"Adhesion HN entry {sid!r} must provide numeric clean_distance_mm (>= {min_clean_mm})"
            )
        dist_mm = float(raw_dist)
        if not math.isfinite(dist_mm) or dist_mm < float(min_clean_mm):
            raise ValueError(
                f"Adhesion HN entry {sid!r} has clean_distance_mm={dist_mm!r} < {min_clean_mm:.2f} mm"
            )

        polarity = str(entry.get("polarity") or "fwd").strip().lower()
        if polarity not in ("fwd", "rev"):
            raise ValueError(f"Adhesion HN entry {sid!r}: unsupported polarity {polarity!r}")

        map_p = _resolve_out_relpath(mpath.parent, str(raw_map))
        wave_tag = str(entry.get("verified_blind_wave") or "").strip()
        extra_note = str(entry.get("note") or "").strip()
        prov = f"verified adhesion HN (max_vote={raw_vote}, clean_mm={dist_mm:.2f}"
        if wave_tag:
            prov += f", wave={wave_tag}"
        prov += ")"
        note = f"{prov}; {extra_note}" if extra_note else prov

        seen_ids.add(sid)
        specs.append(
            fb.PanelSpec(
                source_id=sid,
                category=fb.ADHESION_HN_CONTROL_CATEGORY,
                map_path=map_p,
                row=int(entry.get("row", 0)),
                col=int(entry.get("col", 0)),
                window_px=int(entry.get("window_px", 2136)),
                scroll=scroll,
                mesh=mesh,
                note=note,
                shift=entry.get("shift", 0),
                polarity=polarity,
                map_is_window_crop=bool(entry.get("map_is_window_crop", True)),
                model_name=str(entry.get("model_name") or ""),
                is_upright=bool(entry.get("is_upright", False)),
                orientation_tag=str(entry.get("orientation_tag") or ""),
                fusion_method=str(entry.get("fusion_method") or ""),
            )
        )
    return specs


def _wave_panels_from_pipelines(
    pipeline_out_dirs: list[Path],
    data_root: Path,
    *,
    include_gate1_min_diff: float = 0.05,
    include_gate1_min_argus_ratio: float = 1.5,
    negative_control_mode: str = "blank",
    prefer_optimal_shift: bool = True,
    prefer_autofocus: bool = False,
    prefer_upright: bool = False,
    prefer_fused: bool = False,
    num_blank_controls: int = 4,
    positive_anchor_fwd: Path | None = None,
    positive_anchor_rev: Path | None = None,
    positive_anchor_pipeline_dir: Path | None = None,
    adhesion_hn_manifest: Path | None = None,
) -> list[fb.PanelSpec]:
    """Assemble candidate windows from one or more completed pipeline ``out/`` directories.

    Includes every Gate-2 pass, plus optional high-excess Gate-1 passes (e.g. ``shift in {-2..+2}``
    with large reader excess and moderate verifier excess), matched depth-reversed controls,
    genuine disjoint non-candidate blank-patch controls (default ``negative_control_mode="blank"``,
    zero mosaic seams; legacy ``"shuffled"`` fallback available explicitly), and calibrated
    PHerc0846B known-answer positive anchors. When ``prefer_upright=True`` and/or
    ``prefer_fused=True`` are enabled, routes all four groups symmetrically through the same
    upright/fused map resolver so zero blind-review pipeline giveaway is introduced.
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

    # Collect pipeline-rendered PHerc0846B positive anchors when requested or present in a unified Wave run
    pipe_pos_panels: list[fb.PanelSpec] = []
    pipe_rev_anchor: fb.PanelSpec | None = None
    if positive_anchor_pipeline_dir is not None:
        pipe_pos_panels, pipe_rev_anchor = _extract_positive_anchor_panels_from_pipeline(
            Path(positive_anchor_pipeline_dir),
            prefer_autofocus=prefer_autofocus,
            prefer_optimal_shift=prefer_optimal_shift,
            prefer_upright=prefer_upright,
            prefer_fused=prefer_fused,
        )
        if not pipe_pos_panels:
            raise ValueError(
                f"No PHerc0846B positive anchor windows found in {positive_anchor_pipeline_dir}"
            )
    elif positive_anchor_fwd is None:
        for out_dir in pipeline_out_dirs:
            found_pos, found_rev = _extract_positive_anchor_panels_from_pipeline(
                Path(out_dir),
                prefer_autofocus=prefer_autofocus,
                prefer_optimal_shift=prefer_optimal_shift,
                prefer_upright=prefer_upright,
                prefer_fused=prefer_fused,
            )
            if found_pos:
                pipe_pos_panels.extend(found_pos)
                if pipe_rev_anchor is None and found_rev is not None:
                    pipe_rev_anchor = found_rev
    skip_0846b_as_cand = bool(pipe_pos_panels or positive_anchor_pipeline_dir is not None)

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
            mesh = str(g2.get("mesh") or sid.rsplit("_r", 1)[0])
            mesh_info = results.get(mesh, {})
            scroll = str(g2.get("scroll") or mesh_info.get("scroll", ""))
            if skip_0846b_as_cand and scroll.strip().upper() == "PHERC0846B":
                continue
            seen_sids.add(sid)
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
            is_upright = False
            orientation_tag = ""
            fusion_method = ""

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
            if prefer_autofocus and isinstance(af_meta, dict):
                af_res = _resolve_window_map_paths(
                    out_dir, af_meta, prefer_upright=prefer_upright, prefer_fused=prefer_fused
                )
                if af_res is not None:
                    cand_map = af_res["primary"]
                    cand_shift = af_meta.get("anchor_shift", g1.get("forward_peak_shift", 0))
                    cand_is_crop = af_res["is_crop"]
                    win_px = af_res["window_px"]
                    if af_res["model_name"]:
                        model_name = af_res["model_name"]
                    is_upright = af_res["is_upright"]
                    orientation_tag = af_res["orientation_tag"]
                    fusion_method = af_res["fusion_method"]
                    if af_res["control"] is not None:
                        ctrl_map = af_res["control"]
                        ctrl_shift = cand_shift
                        ctrl_is_crop = cand_is_crop
                    routed_autofocus = True

            if (not routed_autofocus) and prefer_optimal_shift and isinstance(opt_meta, dict):
                opt_res = _resolve_window_map_paths(
                    out_dir, opt_meta, prefer_upright=prefer_upright, prefer_fused=prefer_fused
                )
                if opt_res is not None:
                    cand_map = opt_res["primary"]
                    cand_shift = opt_meta.get("best_shift", g1.get("forward_peak_shift", 0))
                    cand_is_crop = opt_res["is_crop"]
                    win_px = opt_res["window_px"]
                    if opt_res["model_name"]:
                        model_name = opt_res["model_name"]
                    is_upright = opt_res["is_upright"]
                    orientation_tag = opt_res["orientation_tag"]
                    fusion_method = opt_res["fusion_method"]
                    if opt_res["control"] is not None:
                        ctrl_map = opt_res["control"]
                        ctrl_shift = cand_shift
                        ctrl_is_crop = cand_is_crop

            pol_tag = " [polarity=rev]" if polarity == "rev" else ""
            if routed_autofocus:
                shift_tag = f" [autofocus anchor={cand_shift}]"
            elif cand_is_crop or cand_shift != 0:
                shift_tag = f" [opt_shift={cand_shift}]"
            else:
                shift_tag = ""
            fuse_tag = f" [fused={fusion_method}]" if fusion_method else ""
            up_tag = " [upright]" if is_upright else ""
            ratio_str = "inf" if raw_ratio == "inf" else f"{g2_ratio:.2f}x"
            note = (
                f"Gate2 PASS (shift {g1.get('forward_peak_shift')}, argus {ratio_str}){pol_tag}{shift_tag}{fuse_tag}{up_tag}"
                if g2_pass
                else f"High-excess Gate1 PASS (shift {g1.get('forward_peak_shift')}, g1_excess {g1_excess:.3f}, argus {ratio_str}){pol_tag}{shift_tag}{fuse_tag}{up_tag}"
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
                    "is_upright": is_upright,
                    "orientation_tag": orientation_tag,
                    "fusion_method": fusion_method,
                    "note": note,
                }
            )
            cand_meshes.add(mesh)
            all_cand_meshes.add(mesh)

        for mesh, info in sorted(results.items()):
            if mesh in cand_meshes or info.get("excluded"):
                continue
            if skip_0846b_as_cand and str(info.get("scroll", "")).strip().upper() == "PHERC0846B":
                continue

            # Route blank controls symmetrically through autofocus/optimal-shift upright/fused maps when present
            blank_resolved: dict[str, Any] | None = None
            blank_row, blank_col, blank_win, blank_score = _select_clean_blank_window(info)
            blank_shift: int | float = 0
            blank_pol = "fwd"
            af_wins = info.get("autofocus_windows") or {}
            opt_wins = info.get("optimal_shift_windows") or {}
            if (prefer_autofocus or prefer_upright or prefer_fused) and af_wins:
                for lbl in sorted(af_wins.keys()):
                    meta_b = af_wins[lbl]
                    res_b = _resolve_window_map_paths(
                        out_dir, meta_b, prefer_upright=prefer_upright, prefer_fused=prefer_fused
                    )
                    if res_b is not None:
                        blank_resolved = res_b
                        origin = meta_b.get("crop_origin")
                        if isinstance(origin, list) and len(origin) == 2:
                            blank_row, blank_col = int(origin[0]), int(origin[1])
                        blank_shift = meta_b.get("anchor_shift", 0)
                        blank_pol = str(meta_b.get("polarity") or "fwd").strip().lower()
                        break
            if blank_resolved is None and (prefer_optimal_shift or prefer_upright or prefer_fused) and opt_wins:
                for lbl in sorted(opt_wins.keys()):
                    meta_b = opt_wins[lbl]
                    res_b = _resolve_window_map_paths(
                        out_dir, meta_b, prefer_upright=prefer_upright, prefer_fused=prefer_fused
                    )
                    if res_b is not None:
                        blank_resolved = res_b
                        origin = meta_b.get("crop_origin")
                        if isinstance(origin, list) and len(origin) == 2:
                            blank_row, blank_col = int(origin[0]), int(origin[1])
                        blank_shift = meta_b.get("best_shift", 0)
                        blank_pol = str(meta_b.get("polarity") or "fwd").strip().lower()
                        break

            if blank_resolved is not None:
                b_map = blank_resolved["primary"]
                b_pol = blank_pol
                if blank_pol == "rev" and blank_resolved["control"] is not None:
                    b_map = blank_resolved["control"]
                    b_pol = "fwd"
                non_candidate_pool.append(
                    {
                        "mesh": mesh,
                        "scroll": str(info.get("scroll", "")),
                        "map_path": b_map,
                        "row": blank_row,
                        "col": blank_col,
                        "window_px": blank_resolved["window_px"],
                        "blank_score": blank_score,
                        "shift": blank_shift,
                        "polarity": b_pol,
                        "is_crop": blank_resolved["is_crop"],
                        "model_name": blank_resolved["model_name"] or str(info.get("primary_model") or "reader_v3"),
                        "is_upright": blank_resolved["is_upright"],
                        "orientation_tag": blank_resolved["orientation_tag"],
                        "fusion_method": blank_resolved["fusion_method"],
                    }
                )
            else:
                fwd0, _ = _resolve_mesh_shift0_maps(out_dir, mesh, info)
                if fwd0.is_file():
                    non_candidate_pool.append(
                        {
                            "mesh": mesh,
                            "scroll": str(info.get("scroll", "")),
                            "map_path": fwd0,
                            "row": blank_row,
                            "col": blank_col,
                            "window_px": blank_win,
                            "blank_score": blank_score,
                            "shift": 0,
                            "polarity": "fwd",
                            "is_crop": False,
                            "model_name": str(info.get("primary_model") or "reader_v3"),
                            "is_upright": False,
                            "orientation_tag": "",
                            "fusion_method": "",
                        }
                    )

    if not candidates:
        raise ValueError("No Gate-2 or high-excess Gate-1 candidates found in provided pipeline dirs.")

    adhesion_hn_panels: list[fb.PanelSpec] = (
        _load_adhesion_hn_manifest(Path(adhesion_hn_manifest))
        if adhesion_hn_manifest is not None
        else []
    )
    adhesion_hn_meshes = {p.mesh for p in adhesion_hn_panels if p.mesh}
    colliding_meshes = sorted(adhesion_hn_meshes & all_cand_meshes)
    if colliding_meshes:
        raise ValueError(
            f"Adhesion HN controls share mesh(es) with candidate panels: {colliding_meshes}"
        )
    colliding_ids = sorted({p.source_id for p in adhesion_hn_panels} & seen_sids)
    if colliding_ids:
        raise ValueError(
            f"Adhesion HN controls share source_id(s) with candidate panels: {colliding_ids}"
        )

    # Filter out any non-candidate entry whose mesh is a candidate or an adhesion HN control
    disjoint_non_cands = [
        item
        for item in non_candidate_pool
        if item["mesh"] not in all_cand_meshes and item["mesh"] not in adhesion_hn_meshes
    ]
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
                is_upright=c["is_upright"],
                orientation_tag=c["orientation_tag"],
                fusion_method=c["fusion_method"],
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
                    is_upright=c["is_upright"],
                    orientation_tag=c["orientation_tag"],
                    fusion_method=c["fusion_method"],
                )
            )
            rev_count_by_mesh[mesh] = rev_count_by_mesh.get(mesh, 0) + 1
    if pipe_rev_anchor is not None:
        panels.append(pipe_rev_anchor)
    else:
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
                    shift=item["shift"],
                    polarity=item["polarity"],
                    map_is_window_crop=item["is_crop"],
                    model_name=item["model_name"],
                    is_upright=item["is_upright"],
                    orientation_tag=item["orientation_tag"],
                    fusion_method=item["fusion_method"],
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
                    shift=item["shift"],
                    polarity=item["polarity"],
                    map_is_window_crop=item["is_crop"],
                    model_name=item["model_name"],
                    is_upright=item["is_upright"],
                    orientation_tag=item["orientation_tag"],
                    fusion_method=item["fusion_method"],
                    note="legacy shuffled non-candidate control",
                )
            )

    if adhesion_hn_panels:
        panels.extend(adhesion_hn_panels)

    # Calibrated PHerc0846B positive anchors (pipeline-matched when available, else legacy fallback)
    if pipe_pos_panels:
        panels.extend(pipe_pos_panels)
    else:
        for r, c, sid, note in _CANONICAL_0846B_ANCHORS:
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
    p_bw.add_argument(
        "--prefer-upright",
        action="store_true",
        default=False,
        help="Prefer upright-aligned maps (*_upright_raw.tif, zero double rotation) symmetrically across all groups.",
    )
    p_bw.add_argument(
        "--prefer-fused",
        action="store_true",
        default=False,
        help="Prefer multi-checkpoint fused maps (autofocus['fused']) symmetrically across all groups.",
    )
    p_bw.add_argument(
        "--strict-symmetry",
        action="store_true",
        default=False,
        help="Fail build if any cross-group pipeline asymmetry (upright, model, fusion, dimensions, 4-corner wedges) is detected.",
    )
    p_bw.add_argument(
        "--positive-anchor-pipeline-dir",
        type=Path,
        default=None,
        help="Optional pipeline out/ dir containing PHerc0846B rendered through the identical autofocus/upright/fused pipeline.",
    )
    p_bw.add_argument("--positive-anchor-fwd", type=Path, default=None, help="Optional PHerc0846B positive anchor forward .tif.")
    p_bw.add_argument("--positive-anchor-rev", type=Path, default=None, help="Optional PHerc0846B positive anchor reversed .tif.")
    p_bw.add_argument(
        "--adhesion-hn-manifest",
        type=Path,
        default=None,
        help=(
            "Optional JSON manifest of verified >=3.0mm blind-rejected (max_vote<=1) model-firing "
            "adhesion/HN controls (category control_adhesion_hn, kept mesh-disjoint from control_blank)."
        ),
    )
    p_bw.add_argument("--readers-root", type=Path, default=Path("C:/vesuvius_readers"))
    p_bw.add_argument("--data-root", type=Path, default=None)
    p_bw.add_argument("--scale", type=float, default=0.5)
    p_bw.add_argument("--seed", type=int, default=None)

    p_sc = sub.add_parser("score", help="Score completed reader verdict JSON files against key.json.")
    p_sc.add_argument("--key", type=Path, required=True)
    p_sc.add_argument("verdicts", type=Path, nargs="+")
    p_sc.add_argument(
        "--max-adhesion-hn-ge2",
        type=int,
        default=None,
        help="Optional max score>=2 calls allowed on control_adhesion_hn before failing calibration (default: track-only; ==3 always fails).",
    )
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
                prefer_upright=bool(args.prefer_upright),
                prefer_fused=bool(args.prefer_fused),
                num_blank_controls=args.num_blank_controls,
                positive_anchor_fwd=args.positive_anchor_fwd,
                positive_anchor_rev=args.positive_anchor_rev,
                positive_anchor_pipeline_dir=args.positive_anchor_pipeline_dir,
                adhesion_hn_manifest=args.adhesion_hn_manifest,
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
            strict_symmetry=bool(getattr(args, "strict_symmetry", False)),
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.cmd == "score":
        report = fb.score_fast_blind_pack(
            args.key,
            args.verdicts,
            max_adhesion_hn_ge2=args.max_adhesion_hn_ge2,
        )
        text = json.dumps(report, indent=2)
        print(text)
        if args.out is not None:
            args.out.write_text(text, encoding="utf-8")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
