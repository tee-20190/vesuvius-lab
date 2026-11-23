"""Zero-dependency local HTML review dashboard for Step 3A hunt and Step 3B deep-verify outputs.

Generates a completely self-contained local ``review.html`` (inline CSS, inline vanilla JS,
inline SVG depth-response curve, relative local PNGs or optional base64 inline PNGs — ZERO CDN
links, ZERO external requests, ZERO images committed to git, and NEVER reads ``blind_key.json``).

Supports both:
  * **Step 3A Hunt outputs** (``scripts/colab_hunt_scroll.py``): synchronized dual-pane layer/face
    viewer slicing candidate strips by ``candidate_strip_panel_order``, blink CT<->Consensus and
    face<->opposite toggles, zoom/pan/brightness/contrast/invert sliders, dynamic ``1 cm`` physical
    scale bar & ``4 cm^2`` ROI reference box, and filterable/sortable ranked candidate table.
  * **Step 3B Deep-Verify outputs** (``scripts/colab_deep_verify_candidate.py``): pass/fail badge
    strip (including raw and air-verified on/off ratios), inline interactive SVG depth-response
    curve, multi-model / CT cross-section inspector with zoom/brightness/contrast controls and
    physical overlays, per-model table, pairwise correlation heatmap, and public blinded commitment
    digests (strictly without reading ``blind_key.json``).
"""

from __future__ import annotations

import base64
import html
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import storage


def detect_run_kind(summary: dict[str, Any]) -> str:
    """Classify a loaded ``summary.json`` as ``'step3b_deep_verify'`` or ``'step3a_hunt'``."""
    if not isinstance(summary, dict):
        raise TypeError("summary.json must contain a JSON object")
    if summary.get("mode") == "step3b_deep_verify" or "depth_autofocus" in summary:
        return "step3b_deep_verify"
    if "top_candidates" in summary:
        return "step3a_hunt"
    raise ValueError(
        "Unrecognized run directory summary.json: expected Step 3A ('top_candidates') or "
        "Step 3B ('mode=step3b_deep_verify' / 'depth_autofocus')."
    )


def _safe_json_for_script(payload: Any) -> str:
    """Serialize JSON safe for embedding inside ``<script type='application/json'>``."""
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


def _asset_src(asset_path: Path, html_parent: Path, *, inline_images: bool) -> str:
    if inline_images:
        b64 = base64.b64encode(asset_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    rel = os.path.relpath(asset_path.resolve(), html_parent.resolve())
    return Path(rel).as_posix()


def build_depth_curve_svg(
    curve: Sequence[dict[str, Any]],
    analysis: dict[str, Any],
    *,
    width: int = 880,
    height: int = 320,
) -> str:
    """Build a standalone inline SVG depth-response curve (zero external plotting libraries)."""
    pts = sorted(curve, key=lambda p: int(p["shift_vox"]))
    if not pts:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 120"><text x="20" y="60" fill="#9aa4b2">No depth curve points recorded.</text></svg>'

    pad_l, pad_r, pad_t, pad_b = 64, 28, 30, 46
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    shifts = [int(p["shift_vox"]) for p in pts]
    s_min, s_max = min(shifts), max(shifts)
    s_span = max(s_max - s_min, 1)
    max_y = max(
        0.05,
        max(float(p.get("directional_mean_fwd", 0.0)) for p in pts),
        max(float(p.get("directional_mean_opp", 0.0)) for p in pts),
    ) * 1.15

    def sx(val: float) -> float:
        return pad_l + (val - s_min) / s_span * pw

    def sy(val: float, scale: float = max_y) -> float:
        frac = min(max(val / max(scale, 1e-6), 0.0), 1.0)
        return pad_t + ph - frac * ph

    verified_air = set(analysis.get("verified_air_off_sheet_shifts") or [])
    peak_shift = analysis.get("peak_shift_vox")

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="depth-svg" role="img" aria-label="Depth response curve">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#11151d"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#0c1017" stroke="#2c3547" stroke-width="1"/>',
    ]

    # Horizontal grid lines & Y-axis labels
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + ph - frac * ph
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" '
            f'stroke="#1e2636" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8b96a8" '
            f'font-size="11" font-family="monospace">{frac * max_y:.3f}</text>'
        )

    # Vertical reference guides: dz=0 (cyan) and peak_shift (gold)
    if s_min <= 0 <= s_max:
        x0 = sx(0.0)
        parts.append(
            f'<line x1="{x0:.1f}" y1="{pad_t}" x2="{x0:.1f}" y2="{pad_t + ph}" '
            'stroke="#38bdf8" stroke-dasharray="4 3" stroke-width="1.2"/>'
        )
    if peak_shift is not None and s_min <= int(peak_shift) <= s_max:
        xp = sx(float(peak_shift))
        parts.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + ph}" '
            'stroke="#facc15" stroke-width="2"/>'
        )

    # Polylines: CT mean (scaled 0..255), Opposite face, Requested face
    ct_poly = " ".join(f"{sx(float(p['shift_vox'])):.1f},{sy(float(p.get('mean_ct', 0.0)), 255.0):.1f}" for p in pts)
    opp_poly = " ".join(f"{sx(float(p['shift_vox'])):.1f},{sy(float(p.get('directional_mean_opp', 0.0))):.1f}" for p in pts)
    fwd_poly = " ".join(f"{sx(float(p['shift_vox'])):.1f},{sy(float(p.get('directional_mean_fwd', 0.0))):.1f}" for p in pts)
    parts.append(f'<polyline fill="none" stroke="#4b6480" stroke-width="1.6" stroke-dasharray="5 3" points="{ct_poly}"/>')
    parts.append(f'<polyline fill="none" stroke="#f87171" stroke-width="2" points="{opp_poly}"/>')
    parts.append(f'<polyline fill="none" stroke="#4ade80" stroke-width="2.8" points="{fwd_poly}"/>')

    # Data points with hover tooltips & X labels
    for p in pts:
        sh = int(p["shift_vox"])
        x = sx(float(sh))
        yf = sy(float(p.get("directional_mean_fwd", 0.0)))
        yo = sy(float(p.get("directional_mean_opp", 0.0)))
        is_off = bool(p.get("is_off_sheet"))
        if is_off:
            fill_f = "#c084fc" if sh in verified_air else "#f59e0b"
            kind_lbl = "off-sheet (verified air)" if sh in verified_air else "off-sheet (adjacent wrap)"
            rad = 5.5
        else:
            fill_f = "#4ade80"
            kind_lbl = "on-sheet"
            rad = 4.2
        tip = html.escape(
            f"dz={sh:+d} vox ({kind_lbl}) | fwd={float(p.get('directional_mean_fwd', 0.0)):.4f} | "
            f"opp={float(p.get('directional_mean_opp', 0.0)):.4f} | "
            f"CT={float(p.get('mean_ct', 0.0)):.1f} | air={float(p.get('air_frac', 0.0))*100:.1f}%"
        )
        parts.append(
            f'<circle cx="{x:.1f}" cy="{yf:.1f}" r="{rad}" fill="{fill_f}" stroke="#0c1017" stroke-width="1.2">'
            f"<title>{tip}</title></circle>"
        )
        parts.append(
            f'<circle cx="{x:.1f}" cy="{yo:.1f}" r="3" fill="#f87171"><title>{tip}</title></circle>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" fill="#9aa4b2" '
            f'font-size="10.5" font-family="monospace">{sh:+d}</text>'
        )

    parts.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 10}" text-anchor="middle" fill="#cbd5e1" '
        'font-size="11.5" font-family="system-ui,sans-serif">Depth shift along normal (voxels) — '
        'Green: requested face | Coral: reversed face | Purple: air off-sheet | Amber: wrap off-sheet | Blue dashed: CT</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


_SHARED_CSS = """\
:root {
  --bg: #0b0f17;
  --panel: #121824;
  --panel-2: #182132;
  --border: #263147;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --good: #4ade80;
  --warn: #facc15;
  --bad: #f87171;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  font-size: 13px;
  line-height: 1.45;
}
header {
  padding: 14px 20px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
header h1 { margin: 0; font-size: 17px; letter-spacing: 0.01em; }
.meta-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 3px 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11.5px;
  color: var(--text);
}
.pill.good { border-color: #166534; color: var(--good); }
.pill.bad { border-color: #7f1d1d; color: var(--bad); }
.pill.warn { border-color: #713f12; color: var(--warn); }
main { padding: 14px 20px 32px; max-width: 1760px; margin: 0 auto; }
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
  margin-bottom: 14px;
}
.card h2 { margin: 0 0 10px; font-size: 14px; color: #f8fafc; }
.toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 14px;
  margin-bottom: 10px;
}
.ctrl { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-size: 12px; }
.ctrl select, .ctrl input[type="text"], .ctrl input[type="number"] {
  background: var(--panel-2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 12px;
}
.ctrl input[type="range"] { width: 105px; accent-color: var(--accent); }
button {
  background: var(--panel-2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 10px;
  font-size: 12px;
  cursor: pointer;
}
button:hover { border-color: var(--accent); color: #fff; }
button.active { background: #0c4a6e; border-color: var(--accent); color: #e0f2fe; }
.dual-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.dual-grid.single { grid-template-columns: 1fr; }
.viewport-wrap { display: flex; flex-direction: column; gap: 6px; }
.viewport-hdr {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12px;
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.viewport {
  position: relative;
  width: 100%;
  aspect-ratio: 1 / 1;
  max-height: 70vh;
  background: #06080d;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  cursor: grab;
  user-select: none;
}
.viewport.wide { aspect-ratio: auto; height: 420px; }
.viewport:active { cursor: grabbing; }
.img-stage {
  position: absolute;
  inset: 0;
  transform-origin: 0 0;
}
.img-stage img {
  display: block;
  pointer-events: none;
  image-rendering: auto;
}
.scale-bar {
  position: absolute;
  left: 14px;
  bottom: 14px;
  pointer-events: none;
  z-index: 5;
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.scale-bar .bar {
  height: 4px;
  background: #ffffff;
  border: 1px solid #000000;
  box-shadow: 0 0 4px rgba(0,0,0,0.85);
}
.scale-bar .lbl {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px;
  color: #fff;
  text-shadow: 0 1px 3px #000, 0 0 2px #000;
}
.roi-box {
  position: absolute;
  border: 2px dashed #facc15;
  box-shadow: 0 0 0 1px rgba(0,0,0,0.75);
  pointer-events: none;
  z-index: 4;
}
.roi-box .roi-lbl {
  position: absolute;
  top: 4px;
  left: 6px;
  background: rgba(11, 15, 23, 0.8);
  color: #fde047;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 10.5px;
  font-family: ui-monospace, monospace;
}
.table-wrap { overflow-x: auto; max-height: 360px; overflow-y: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td {
  padding: 6px 8px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  white-space: nowrap;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
th { position: sticky; top: 0; background: var(--panel-2); color: var(--muted); cursor: pointer; }
tr.cand-row { cursor: pointer; }
tr.cand-row:hover { background: #1a2438; }
tr.cand-row.selected { background: #0c3554; color: #f8fafc; }
.depth-svg { width: 100%; max-width: 960px; height: auto; display: block; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 10px;
}
.kpi {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
}
.kpi .k { font-size: 11px; color: var(--muted); }
.kpi .v { font-size: 16px; font-weight: 600; font-family: ui-monospace, monospace; margin-top: 2px; }
.corr-cell { text-align: center; font-weight: 600; }
.note { color: var(--muted); font-size: 11.5px; }
@media (max-width: 920px) { .dual-grid { grid-template-columns: 1fr; } }
"""


def _render_step3a_html(
    run_dir: Path,
    summary: dict[str, Any],
    out_path: Path,
    *,
    inline_images: bool,
    title: str | None,
) -> tuple[str, int]:
    target = summary.get("target") or {}
    pixel_size_um = float(target.get("pixel_size_um") or 9.362)
    panel_order = list(
        summary.get("candidate_strip_panel_order")
        or ["ct_mid", "hecate", "unet", "directional_consensus", "opposite_mean"]
    )
    cands_in = list(summary.get("top_candidates") or [])
    candidates_payload: list[dict[str, Any]] = []
    img_count = 0
    for rank, c in enumerate(cands_in, start=1):
        strip_name = c.get("strip_png")
        strip_path = (run_dir / "candidates" / strip_name) if strip_name else None
        src = ""
        if strip_path is not None and strip_path.is_file():
            src = _asset_src(strip_path, out_path.parent, inline_images=inline_images)
            img_count += 1
        candidates_payload.append(
            {
                "rank": rank,
                "candidate_id": str(c.get("candidate_id") or f"cand_{rank}"),
                "unit": str(c.get("unit") or summary.get("herculex_unit") or ""),
                "piece": str(c.get("piece") or ""),
                "face": str(c.get("face") or ""),
                "base_face": str(c.get("face") or "").split("@", 1)[0],
                "depth_shift_vox": c.get("depth_shift_vox", 0),
                "y0": int(c.get("y0", 0)),
                "x0": int(c.get("x0", 0)),
                "size_px": int(c.get("size_px", 512)),
                "target_area_cm2": float(c.get("target_area_cm2", 1.0)),
                "actual_area_cm2": float(c.get("actual_area_cm2") or c.get("target_area_cm2", 1.0)),
                "clamped_to_piece": bool(c.get("clamped_to_piece", False)),
                "score": round(float(c.get("score", 0.0)), 2),
                "cross_arch_corr": round(float(c.get("cross_arch_corr", 0.0)), 3),
                "polarity_margin_on_ink": round(float(c.get("polarity_margin_on_ink", 0.0)), 3),
                "stroke_components": int(c.get("stroke_components", 0)),
                "stroke_coherence": round(float(c.get("stroke_coherence", 0.0)), 3),
                "ink_area_frac": round(float(c.get("ink_area_frac", 0.0)), 4),
                "papyrus_coverage": round(float(c.get("papyrus_coverage", 0.0)), 3),
                "merged_variants": int(c.get("merged_variants", 1)),
                "src": src,
            }
        )

    page_title = title or f"Vesuvius Step 3A Review — {target.get('sample_id', 'Scroll')} ({summary.get('run_id', run_dir.name)})"
    px_per_cm = 10000.0 / pixel_size_um
    data_blob = {
        "kind": "step3a_hunt",
        "run_id": summary.get("run_id", run_dir.name),
        "scroll": target.get("sample_id", "unknown"),
        "volume_id": target.get("volume_id", "unknown"),
        "pixel_size_um": pixel_size_um,
        "px_per_cm": px_per_cm,
        "normal_convention": summary.get("normal_convention", "col_cross_row"),
        "pixel_convention": summary.get("pixel_convention", "node"),
        "panel_order": panel_order,
        "candidates": candidates_payload,
    }

    units = summary.get("herculex_units") or ([summary["herculex_unit"]] if summary.get("herculex_unit") else [])
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(page_title)}</title>
<style>{_SHARED_CSS}</style>
</head>
<body>
<header>
  <h1>{html.escape(page_title)}</h1>
  <div class="meta-pills">
    <span class="pill">scroll={html.escape(str(target.get("sample_id", "?")))}</span>
    <span class="pill">vol={html.escape(str(target.get("volume_id", "?")))}</span>
    <span class="pill">{pixel_size_um:.3f} um/px (1 cm = {px_per_cm:.0f} px)</span>
    <span class="pill">units={html.escape(",".join(str(u) for u in units) or "?")}</span>
    <span class="pill">norm={html.escape(str(summary.get("normal_convention", "col_cross_row")))}</span>
    <span class="pill">candidates={len(candidates_payload)}</span>
  </div>
</header>
<main>
  <section class="card">
    <div class="toolbar">
      <label class="ctrl">Left <select id="leftLayer"></select></label>
      <label class="ctrl">Right <select id="rightLayer"></select></label>
      <button id="btnBlink" title="Shortcut: B">Blink CT / Consensus (B)</button>
      <button id="btnFlip" title="Shortcut: F">Flip Consensus / Opposite (F)</button>
      <button id="btnStrip" title="Shortcut: S">Full Strip (S)</button>
      <button id="btnScale" class="active" title="Shortcut: G">1 cm Bar (G)</button>
      <button id="btnRoi" class="active" title="Shortcut: O">4 cm² Box (O)</button>
      <button id="btnInvert" title="Shortcut: I">Invert (I)</button>
      <button id="btnReset" title="Shortcut: R">Reset (R)</button>
    </div>
    <div class="toolbar">
      <label class="ctrl">Zoom <input id="zoomRange" type="range" min="1" max="8" step="0.25" value="1"/><span id="zoomVal">1.00x</span></label>
      <label class="ctrl">Brightness <input id="brightRange" type="range" min="25" max="300" step="5" value="100"/><span id="brightVal">100%</span></label>
      <label class="ctrl">Contrast <input id="contrastRange" type="range" min="25" max="400" step="5" value="100"/><span id="contrastVal">100%</span></label>
      <span id="activeMeta" class="note"></span>
    </div>
    <div id="viewerGrid" class="dual-grid">
      <div class="viewport-wrap">
        <div class="viewport-hdr"><span id="leftLabel">Left</span><span id="leftSub"></span></div>
        <div id="vpLeft" class="viewport">
          <div id="stageLeft" class="img-stage"><img id="imgLeft" alt="Left panel"/></div>
          <div id="roiLeft" class="roi-box"><span id="roiLeftLbl" class="roi-lbl">4 cm²</span></div>
          <div id="scaleLeft" class="scale-bar"><div class="bar"></div><span class="lbl">1 cm</span></div>
        </div>
      </div>
      <div class="viewport-wrap" id="rightWrap">
        <div class="viewport-hdr"><span id="rightLabel">Right</span><span id="rightSub"></span></div>
        <div id="vpRight" class="viewport">
          <div id="stageRight" class="img-stage"><img id="imgRight" alt="Right panel"/></div>
          <div id="roiRight" class="roi-box"><span id="roiRightLbl" class="roi-lbl">4 cm²</span></div>
          <div id="scaleRight" class="scale-bar"><div class="bar"></div><span class="lbl">1 cm</span></div>
        </div>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>Ranked Candidates (Click row or press J / K to step)</h2>
    <div class="toolbar">
      <label class="ctrl">Face
        <select id="filterFace">
          <option value="all">All</option>
          <option value="+n">+n only</option>
          <option value="-n">-n only</option>
        </select>
      </label>
      <label class="ctrl">Min Score <input id="filterScore" type="number" min="0" max="100" step="1" value="0" style="width:68px"/></label>
      <label class="ctrl">Search <input id="filterText" type="text" placeholder="piece or unit..."/></label>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-col="rank">#</th>
            <th data-col="score">Score</th>
            <th data-col="unit">Unit</th>
            <th data-col="piece">Piece</th>
            <th data-col="face">Face</th>
            <th data-col="actual_area_cm2">Area cm²</th>
            <th data-col="cross_arch_corr">Corr</th>
            <th data-col="polarity_margin_on_ink">Polarity</th>
            <th data-col="stroke_components">Strokes</th>
            <th data-col="ink_area_frac">Ink %</th>
            <th data-col="merged_variants">Merged</th>
          </tr>
        </thead>
        <tbody id="candBody"></tbody>
      </table>
    </div>
  </section>
</main>
<script id="review-data" type="application/json">{_safe_json_for_script(data_blob)}</script>
<script>
(function() {{
  const DATA = JSON.parse(document.getElementById("review-data").textContent);
  const panels = DATA.panel_order;
  const nPanels = Math.max(1, panels.length);
  const leftSel = document.getElementById("leftLayer");
  const rightSel = document.getElementById("rightLayer");
  panels.forEach((name, idx) => {{
    leftSel.add(new Option(name, String(idx)));
    rightSel.add(new Option(name, String(idx)));
  }});
  const idxCt = Math.max(0, panels.indexOf("ct_mid"));
  const idxCons = panels.indexOf("directional_consensus") >= 0 ? panels.indexOf("directional_consensus") : Math.min(nPanels - 1, 1);
  const idxOpp = panels.indexOf("opposite_mean") >= 0 ? panels.indexOf("opposite_mean") : nPanels - 1;
  leftSel.value = String(idxCt);
  rightSel.value = String(idxCons);

  const state = {{
    selectedRank: DATA.candidates.length ? DATA.candidates[0].rank : null,
    zoom: 1, panX: 0, panY: 0,
    bright: 100, contrast: 100, invert: false,
    fullStrip: false, showScale: true, showRoi: true,
    sortCol: "score", sortAsc: false,
  }};

  const vpLeft = document.getElementById("vpLeft");
  const vpRight = document.getElementById("vpRight");
  const imgLeft = document.getElementById("imgLeft");
  const imgRight = document.getElementById("imgRight");
  const stageLeft = document.getElementById("stageLeft");
  const stageRight = document.getElementById("stageRight");

  function currentCand() {{
    return DATA.candidates.find(c => c.rank === state.selectedRank) || DATA.candidates[0] || null;
  }}

  function applyStage(stageEl, imgEl, vpEl, layerIdx, fullMode) {{
    const filt = `brightness(${{state.bright}}%) contrast(${{state.contrast}}%) invert(${{state.invert ? 1 : 0}})`;
    imgEl.style.filter = filt;
    if (fullMode) {{
      imgEl.style.width = "100%";
      imgEl.style.height = "auto";
      imgEl.style.marginLeft = "0";
      stageEl.style.transform = `translate(${{state.panX}}px, ${{state.panY}}px) scale(${{state.zoom}})`;
    }} else {{
      const vw = vpEl.clientWidth || 512;
      imgEl.style.width = `${{vw * nPanels}}px`;
      imgEl.style.height = `${{vw}}px`;
      imgEl.style.marginLeft = `${{-layerIdx * vw}}px`;
      stageEl.style.transform = `translate(${{state.panX}}px, ${{state.panY}}px) scale(${{state.zoom}})`;
    }}
  }}

  function updateOverlays(cand) {{
    const show = !state.fullStrip && !!cand;
    const vw = vpLeft.clientWidth || 512;
    const sidePx = cand ? Math.max(1, cand.size_px) : 1000;
    const cmFrac = DATA.px_per_cm / sidePx;
    const barPx = Math.max(12, Math.min(vw - 28, cmFrac * vw * state.zoom));
    const cmShown = barPx / Math.max(cmFrac * vw * state.zoom, 1e-6);
    const barText = Math.abs(cmShown - 1.0) < 0.02 ? "1.0 cm" : `${{(cmShown * 10).toFixed(1)}} mm`;
    for (const id of ["scaleLeft", "scaleRight"]) {{
      const el = document.getElementById(id);
      el.style.display = (show && state.showScale) ? "flex" : "none";
      el.querySelector(".bar").style.width = `${{barPx.toFixed(1)}}px`;
      el.querySelector(".lbl").textContent = barText;
    }}
    const box2cmFrac = (2.0 * DATA.px_per_cm) / sidePx;
    const clampedFrac = Math.min(1.0, box2cmFrac);
    const boxSize = clampedFrac * vw * state.zoom;
    const boxLabel = box2cmFrac > 1.02
      ? `Window = ${{cand.actual_area_cm2.toFixed(2)}} cm² (< 4 cm²)`
      : "4 cm² (2×2 cm)";
    for (const [bid, lid] of [["roiLeft", "roiLeftLbl"], ["roiRight", "roiRightLbl"]]) {{
      const box = document.getElementById(bid);
      box.style.display = (show && state.showRoi) ? "block" : "none";
      const leftPos = (vw - boxSize) / 2 + state.panX;
      const topPos = (vw - boxSize) / 2 + state.panY;
      box.style.left = `${{leftPos.toFixed(1)}}px`;
      box.style.top = `${{topPos.toFixed(1)}}px`;
      box.style.width = `${{boxSize.toFixed(1)}}px`;
      box.style.height = `${{boxSize.toFixed(1)}}px`;
      document.getElementById(lid).textContent = boxLabel;
    }}
  }}

  function renderView() {{
    const cand = currentCand();
    const grid = document.getElementById("viewerGrid");
    const rightWrap = document.getElementById("rightWrap");
    grid.classList.toggle("single", state.fullStrip);
    rightWrap.style.display = state.fullStrip ? "none" : "flex";
    vpLeft.classList.toggle("wide", state.fullStrip);
    document.getElementById("btnStrip").classList.toggle("active", state.fullStrip);
    document.getElementById("btnScale").classList.toggle("active", state.showScale);
    document.getElementById("btnRoi").classList.toggle("active", state.showRoi);
    document.getElementById("btnInvert").classList.toggle("active", state.invert);
    document.getElementById("zoomVal").textContent = `${{state.zoom.toFixed(2)}}x`;
    document.getElementById("brightVal").textContent = `${{state.bright}}%`;
    document.getElementById("contrastVal").textContent = `${{state.contrast}}%`;

    if (!cand) {{
      document.getElementById("activeMeta").textContent = "No candidates in summary.json.";
      return;
    }}
    if (imgLeft.getAttribute("src") !== cand.src) {{
      imgLeft.src = cand.src;
      imgRight.src = cand.src;
    }}
    const lIdx = parseInt(leftSel.value, 10) || 0;
    const rIdx = parseInt(rightSel.value, 10) || 0;
    document.getElementById("leftLabel").textContent = state.fullStrip ? `Full Strip (${{panels.join(" | ")}})` : `Left: ${{panels[lIdx]}}`;
    document.getElementById("rightLabel").textContent = `Right: ${{panels[rIdx]}}`;
    document.getElementById("leftSub").textContent = `${{cand.piece}} ${{cand.face}} (${{cand.size_px}} px)`;
    document.getElementById("rightSub").textContent = `score=${{cand.score.toFixed(1)}} corr=${{cand.cross_arch_corr.toFixed(2)}} pol=${{cand.polarity_margin_on_ink.toFixed(2)}}`;
    document.getElementById("activeMeta").textContent =
      `#${{cand.rank}} ${{cand.unit}}/${{cand.piece}} ${{cand.face}} | ROI y=${{cand.y0}}, x=${{cand.x0}}, ${{cand.size_px}}px (${{cand.actual_area_cm2.toFixed(2)}} cm²)`;
    applyStage(stageLeft, imgLeft, vpLeft, lIdx, state.fullStrip);
    if (!state.fullStrip) applyStage(stageRight, imgRight, vpRight, rIdx, false);
    updateOverlays(cand);
  }}

  function filteredCandidates() {{
    const face = document.getElementById("filterFace").value;
    const minScore = parseFloat(document.getElementById("filterScore").value) || 0;
    const q = (document.getElementById("filterText").value || "").trim().toLowerCase();
    return DATA.candidates.filter(c => {{
      if (face !== "all" && c.base_face !== face) return false;
      if (c.score < minScore) return false;
      if (q && !(c.piece.toLowerCase().includes(q) || c.unit.toLowerCase().includes(q) || c.candidate_id.toLowerCase().includes(q))) return false;
      return true;
    }}).sort((a, b) => {{
      const va = a[state.sortCol], vb = b[state.sortCol];
      if (typeof va === "string") return state.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return state.sortAsc ? va - vb : vb - va;
    }});
  }}

  function renderTable() {{
    const rows = filteredCandidates();
    const tbody = document.getElementById("candBody");
    tbody.replaceChildren();
    rows.forEach(c => {{
      const tr = document.createElement("tr");
      tr.className = "cand-row" + (c.rank === state.selectedRank ? " selected" : "");
      const cells = [
        String(c.rank),
        c.score.toFixed(1),
        String(c.unit),
        String(c.piece),
        String(c.face),
        c.actual_area_cm2.toFixed(2) + (c.clamped_to_piece ? "*" : ""),
        c.cross_arch_corr.toFixed(2),
        (c.polarity_margin_on_ink >= 0 ? "+" : "") + c.polarity_margin_on_ink.toFixed(2),
        String(c.stroke_components),
        (c.ink_area_frac * 100).toFixed(1) + "%",
        String(c.merged_variants),
      ];
      cells.forEach(val => {{
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      }});
      tr.addEventListener("click", () => {{ state.selectedRank = c.rank; renderTable(); renderView(); }});
      tbody.appendChild(tr);
    }});
  }}

  function attachPanZoom(vp) {{
    let dragging = false, sx = 0, sy = 0;
    vp.addEventListener("mousedown", e => {{ dragging = true; sx = e.clientX - state.panX; sy = e.clientY - state.panY; }});
    window.addEventListener("mouseup", () => {{ dragging = false; }});
    window.addEventListener("mousemove", e => {{
      if (!dragging) return;
      state.panX = e.clientX - sx;
      state.panY = e.clientY - sy;
      renderView();
    }});
    vp.addEventListener("wheel", e => {{
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.25 : -0.25;
      state.zoom = Math.max(1, Math.min(8, state.zoom + delta));
      document.getElementById("zoomRange").value = String(state.zoom);
      renderView();
    }}, {{ passive: false }});
  }}
  attachPanZoom(vpLeft);
  attachPanZoom(vpRight);

  leftSel.addEventListener("change", renderView);
  rightSel.addEventListener("change", renderView);
  document.getElementById("zoomRange").addEventListener("input", e => {{ state.zoom = parseFloat(e.target.value); renderView(); }});
  document.getElementById("brightRange").addEventListener("input", e => {{ state.bright = parseInt(e.target.value, 10); renderView(); }});
  document.getElementById("contrastRange").addEventListener("input", e => {{ state.contrast = parseInt(e.target.value, 10); renderView(); }});
  document.getElementById("btnBlink").addEventListener("click", () => {{
    rightSel.value = (parseInt(rightSel.value, 10) === idxCons) ? String(idxCt) : String(idxCons);
    renderView();
  }});
  document.getElementById("btnFlip").addEventListener("click", () => {{
    rightSel.value = (parseInt(rightSel.value, 10) === idxOpp) ? String(idxCons) : String(idxOpp);
    renderView();
  }});
  document.getElementById("btnStrip").addEventListener("click", () => {{ state.fullStrip = !state.fullStrip; state.panX = 0; state.panY = 0; renderView(); }});
  document.getElementById("btnScale").addEventListener("click", () => {{ state.showScale = !state.showScale; renderView(); }});
  document.getElementById("btnRoi").addEventListener("click", () => {{ state.showRoi = !state.showRoi; renderView(); }});
  document.getElementById("btnInvert").addEventListener("click", () => {{ state.invert = !state.invert; renderView(); }});
  document.getElementById("btnReset").addEventListener("click", () => {{
    state.zoom = 1; state.panX = 0; state.panY = 0; state.bright = 100; state.contrast = 100; state.invert = false;
    document.getElementById("zoomRange").value = "1";
    document.getElementById("brightRange").value = "100";
    document.getElementById("contrastRange").value = "100";
    renderView();
  }});
  for (const id of ["filterFace", "filterScore", "filterText"]) {{
    document.getElementById(id).addEventListener("input", renderTable);
  }}
  document.querySelectorAll("th[data-col]").forEach(th => {{
    th.addEventListener("click", () => {{
      const col = th.getAttribute("data-col");
      if (state.sortCol === col) state.sortAsc = !state.sortAsc;
      else {{ state.sortCol = col; state.sortAsc = col === "rank"; }}
      renderTable();
    }});
  }});
  window.addEventListener("keydown", e => {{
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    const k = e.key.toLowerCase();
    if (k === "b") document.getElementById("btnBlink").click();
    else if (k === "f") document.getElementById("btnFlip").click();
    else if (k === "s") document.getElementById("btnStrip").click();
    else if (k === "g") document.getElementById("btnScale").click();
    else if (k === "o") document.getElementById("btnRoi").click();
    else if (k === "i") document.getElementById("btnInvert").click();
    else if (k === "r") document.getElementById("btnReset").click();
    else if (k === "j" || e.key === "ArrowDown" || k === "k" || e.key === "ArrowUp") {{
      const rows = filteredCandidates();
      const pos = rows.findIndex(c => c.rank === state.selectedRank);
      const next = (k === "j" || e.key === "ArrowDown") ? Math.min(rows.length - 1, pos + 1) : Math.max(0, pos - 1);
      if (rows[next]) {{ state.selectedRank = rows[next].rank; renderTable(); renderView(); }}
    }}
  }});
  window.addEventListener("resize", renderView);
  renderTable();
  renderView();
}})();
</script>
</body>
</html>
"""
    return html_doc, img_count


def _render_step3b_html(
    run_dir: Path,
    summary: dict[str, Any],
    out_path: Path,
    *,
    inline_images: bool,
    title: str | None,
) -> tuple[str, int]:
    target = summary.get("target") or {}
    mesh = summary.get("mesh") or {}
    roi = summary.get("roi") or {}
    conv = summary.get("conventions") or {}
    depth_analysis = summary.get("depth_autofocus") or {}
    mm_sum = summary.get("multimodel_summary") or {}
    blind_pub = summary.get("blinded_review") or {}

    pixel_size_um = float(target.get("pixel_size_um") or 9.362)
    px_per_cm = 10000.0 / pixel_size_um

    # Load depth_curve.json if present for inline SVG plot
    curve_pts: list[dict[str, Any]] = []
    depth_curve_path = run_dir / "depth_curve.json"
    if depth_curve_path.is_file():
        dc = json.loads(depth_curve_path.read_text(encoding="utf-8"))
        curve_pts = list(dc.get("curve") or [])
    depth_svg = build_depth_curve_svg(curve_pts, depth_analysis)

    # Collect visual PNG assets ONLY (strictly NEVER reading blind_key.json!)
    assets: list[dict[str, str]] = []
    visuals_dir = run_dir / "visuals"
    if visuals_dir.is_dir():
        for png in sorted(visuals_dir.glob("*.png")):
            assets.append(
                {
                    "id": png.stem,
                    "label": png.name,
                    "src": _asset_src(png, out_path.parent, inline_images=inline_images),
                }
            )

    # Per-model table HTML
    model_rows_html: list[str] = []
    for mname, rec in sorted((mm_sum.get("models") or {}).items()):
        fwd = rec.get("forward") or {}
        opp = rec.get("opposite") or {}
        off = rec.get("off_sheet") or {}
        model_rows_html.append(
            "<tr>"
            f"<td>{html.escape(mname)}</td>"
            f"<td>{float(fwd.get('mean', 0)):.4f}</td>"
            f"<td>{float(fwd.get('p95', 0)):.4f}</td>"
            f"<td>{float(fwd.get('frac_ge_030', 0))*100:.2f}%</td>"
            f"<td>{float(opp.get('mean', 0)):.4f}</td>"
            f"<td>{float(off.get('mean', 0)):.4f}</td>"
            "</tr>"
        )

    # Pairwise correlation heatmap table
    corr = mm_sum.get("pairwise_corr_forward") or {}
    corr_keys = sorted(corr)
    corr_hdr = "<th>Model</th>" + "".join(f"<th>{html.escape(k)}</th>" for k in corr_keys)
    corr_rows: list[str] = []
    for k1 in corr_keys:
        cells = [f"<td>{html.escape(k1)}</td>"]
        for k2 in corr_keys:
            val = float(corr[k1].get(k2, 0.0))
            alpha = max(0.0, min(1.0, val)) * 0.55
            bg = f"rgba(56, 189, 248, {alpha:.2f})" if val >= 0 else f"rgba(248, 113, 113, {min(0.55, abs(val)*0.55):.2f})"
            cells.append(f'<td class="corr-cell" style="background:{bg}">{val:.3f}</td>')
        corr_rows.append("<tr>" + "".join(cells) + "</tr>")

    passed = bool(depth_analysis.get("depth_control_passed"))
    pass_cls = "good" if passed else "bad"
    raw_ratio = depth_analysis.get("on_to_off_sheet_ratio")
    air_ratio = depth_analysis.get("on_to_off_sheet_air_ratio")
    fwhm = depth_analysis.get("fwhm_vox")
    roi_w = int(roi.get("width_px") or round(2.0 * px_per_cm))
    roi_area = float(roi.get("actual_area_cm2") or 4.0)

    page_title = title or (
        f"Vesuvius Step 3B Deep Verify — {target.get('sample_id', 'Scroll')} / "
        f"{mesh.get('piece', run_dir.name)} ({conv.get('face', '?')})"
    )
    viewer_data = {
        "kind": "step3b_deep_verify",
        "pixel_size_um": pixel_size_um,
        "px_per_cm": px_per_cm,
        "roi_width_px": roi_w,
        "roi_area_cm2": roi_area,
        "assets": assets,
    }

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(page_title)}</title>
<style>{_SHARED_CSS}</style>
</head>
<body>
<header>
  <h1>{html.escape(page_title)}</h1>
  <div class="meta-pills">
    <span class="pill {pass_cls}">depth_control_passed={str(passed).lower()}</span>
    <span class="pill">vol={html.escape(str(target.get("volume_id", "?")))}</span>
    <span class="pill">{pixel_size_um:.3f} um/px (1 cm = {px_per_cm:.0f} px)</span>
    <span class="pill">face={html.escape(str(conv.get("face", "?")))} ({html.escape(str(conv.get("normal_convention", "?")))})</span>
    <span class="pill">TTA={html.escape(str(summary.get("tta", "?")))}x</span>
    <span class="pill">ROI={roi_area:.3f} cm²</span>
  </div>
</header>
<main>
  <section class="card">
    <div class="kpi-grid">
      <div class="kpi"><div class="k">Autofocus Peak Shift</div><div class="v">{int(depth_analysis.get("peak_shift_vox", 0)):+d} vox</div></div>
      <div class="kpi"><div class="k">Face Asymmetry Ratio</div><div class="v">{float(depth_analysis.get("face_asymmetry_ratio", 0.0)):.2f}x</div></div>
      <div class="kpi"><div class="k">On/Off Ratio (Air-Verified)</div><div class="v">{f"{float(air_ratio):.2f}x" if air_ratio is not None else "n/a"}</div></div>
      <div class="kpi"><div class="k">On/Off Ratio (Raw Mean)</div><div class="v">{f"{float(raw_ratio):.2f}x" if raw_ratio is not None else "n/a"}</div></div>
      <div class="kpi"><div class="k">Depth FWHM</div><div class="v">{f"{float(fwhm):.1f} vox" if fwhm is not None else "n/a"}</div></div>
      <div class="kpi"><div class="k">Consensus Strokes</div><div class="v">{int((mm_sum.get("consensus") or {}).get("stroke_components", 0))}</div></div>
      <div class="kpi"><div class="k">Blinded Review Pack</div><div class="v">{int(blind_pub.get("panel_count", 0))} panels (sealed)</div></div>
    </div>
    <p class="note" style="margin:8px 0 0">
      Verified-air off-sheet shifts: <code>{html.escape(str(depth_analysis.get("verified_air_off_sheet_shifts", [])))}</code> |
      Adjacent-wrap off-sheet shifts: <code>{html.escape(str(depth_analysis.get("adjacent_wrap_off_sheet_shifts", [])))}</code> |
      Mesh SHA-256: <code>{html.escape(str(mesh.get("content_sha256", ""))[:16])}...</code> |
      Blinded Bundle SHA-256: <code>{html.escape(str(blind_pub.get("bundle_sha256", ""))[:16])}...</code> (blind_key.json never loaded)
    </p>
  </section>

  <section class="card">
    <h2>Interactive Depth-Response Curve (Inline SVG — hover points for exact CT &amp; ink stats)</h2>
    {depth_svg}
  </section>

  <section class="card">
    <h2>Visual Proof Inspector (Contact Sheet &amp; Orthogonal CT Cross-Sections)</h2>
    <div class="toolbar">
      <label class="ctrl">Left Visual <select id="leftAsset"></select></label>
      <label class="ctrl">Right Visual <select id="rightAsset"></select></label>
      <button id="btnDual" class="active">Side-by-Side</button>
      <button id="btnScale" class="active">1 cm Bar</button>
      <button id="btnInvert">Invert</button>
      <button id="btnReset">Reset</button>
      <label class="ctrl">Zoom <input id="zoomRange" type="range" min="1" max="8" step="0.25" value="1"/><span id="zoomVal">1.00x</span></label>
      <label class="ctrl">Brightness <input id="brightRange" type="range" min="25" max="300" step="5" value="100"/><span id="brightVal">100%</span></label>
      <label class="ctrl">Contrast <input id="contrastRange" type="range" min="25" max="400" step="5" value="100"/><span id="contrastVal">100%</span></label>
    </div>
    <div id="assetGrid" class="dual-grid">
      <div class="viewport-wrap">
        <div class="viewport-hdr"><span id="leftLbl">Left</span></div>
        <div id="vpLeft" class="viewport wide">
          <div id="stageLeft" class="img-stage"><img id="imgLeft" style="width:100%;height:auto" alt="Left visual"/></div>
          <div id="scaleLeft" class="scale-bar"><div class="bar"></div><span class="lbl">1 cm</span></div>
        </div>
      </div>
      <div class="viewport-wrap" id="rightWrap">
        <div class="viewport-hdr"><span id="rightLbl">Right</span></div>
        <div id="vpRight" class="viewport wide">
          <div id="stageRight" class="img-stage"><img id="imgRight" style="width:100%;height:auto" alt="Right visual"/></div>
        </div>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>Multi-Model Quantitative Summary (Peak Face vs Reversed vs Off-Sheet Decoy)</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Model</th><th>Fwd Mean</th><th>Fwd p95</th><th>Fwd &gt;=0.30</th><th>Opp Mean</th><th>Off-Sheet Mean</th></tr></thead>
        <tbody>{"".join(model_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Pairwise Cross-Architecture Pearson Correlation (Forward Peak ROI)</h2>
    <div class="table-wrap">
      <table>
        <thead><tr>{corr_hdr}</tr></thead>
        <tbody>{"".join(corr_rows)}</tbody>
      </table>
    </div>
  </section>
</main>
<script id="review-data" type="application/json">{_safe_json_for_script(viewer_data)}</script>
<script>
(function() {{
  const DATA = JSON.parse(document.getElementById("review-data").textContent);
  const leftSel = document.getElementById("leftAsset");
  const rightSel = document.getElementById("rightAsset");
  DATA.assets.forEach((a, i) => {{
    leftSel.add(new Option(a.label, String(i)));
    rightSel.add(new Option(a.label, String(i)));
  }});
  if (DATA.assets.length > 1) rightSel.value = "1";
  const st = {{ zoom: 1, panX: 0, panY: 0, bright: 100, contrast: 100, invert: false, dual: DATA.assets.length > 1, showScale: true }};

  function update() {{
    const grid = document.getElementById("assetGrid");
    grid.classList.toggle("single", !st.dual);
    document.getElementById("rightWrap").style.display = st.dual ? "flex" : "none";
    document.getElementById("btnDual").classList.toggle("active", st.dual);
    document.getElementById("btnScale").classList.toggle("active", st.showScale);
    document.getElementById("btnInvert").classList.toggle("active", st.invert);
    document.getElementById("zoomVal").textContent = `${{st.zoom.toFixed(2)}}x`;
    document.getElementById("brightVal").textContent = `${{st.bright}}%`;
    document.getElementById("contrastVal").textContent = `${{st.contrast}}%`;
    const filt = `brightness(${{st.bright}}%) contrast(${{st.contrast}}%) invert(${{st.invert ? 1 : 0}})`;
    const tf = `translate(${{st.panX}}px, ${{st.panY}}px) scale(${{st.zoom}})`;
    const aL = DATA.assets[parseInt(leftSel.value, 10) || 0];
    const aR = DATA.assets[parseInt(rightSel.value, 10) || 0];
    if (aL) {{
      document.getElementById("leftLbl").textContent = aL.label;
      const iL = document.getElementById("imgLeft");
      if (iL.getAttribute("src") !== aL.src) iL.src = aL.src;
      iL.style.filter = filt;
      document.getElementById("stageLeft").style.transform = tf;
    }}
    if (aR && st.dual) {{
      document.getElementById("rightLbl").textContent = aR.label;
      const iR = document.getElementById("imgRight");
      if (iR.getAttribute("src") !== aR.src) iR.src = aR.src;
      iR.style.filter = filt;
      document.getElementById("stageRight").style.transform = tf;
    }}
    const vp = document.getElementById("vpLeft");
    const vw = vp.clientWidth || 512;
    const cmFrac = DATA.px_per_cm / Math.max(1, DATA.roi_width_px);
    const barPx = Math.max(12, Math.min(vw - 28, (cmFrac / 3.0) * vw * st.zoom));
    const sc = document.getElementById("scaleLeft");
    sc.style.display = st.showScale ? "flex" : "none";
    sc.querySelector(".bar").style.width = `${{barPx.toFixed(1)}}px`;
    sc.querySelector(".lbl").textContent = `1 cm (per contact tile, ${{DATA.roi_area_cm2.toFixed(2)}} cm² ROI)`;
  }}

  for (const vp of [document.getElementById("vpLeft"), document.getElementById("vpRight")]) {{
    let drag = false, sx = 0, sy = 0;
    vp.addEventListener("mousedown", e => {{ drag = true; sx = e.clientX - st.panX; sy = e.clientY - st.panY; }});
    window.addEventListener("mouseup", () => {{ drag = false; }});
    window.addEventListener("mousemove", e => {{ if (!drag) return; st.panX = e.clientX - sx; st.panY = e.clientY - sy; update(); }});
    vp.addEventListener("wheel", e => {{
      e.preventDefault();
      st.zoom = Math.max(1, Math.min(8, st.zoom + (e.deltaY < 0 ? 0.25 : -0.25)));
      document.getElementById("zoomRange").value = String(st.zoom);
      update();
    }}, {{ passive: false }});
  }}
  leftSel.addEventListener("change", update);
  rightSel.addEventListener("change", update);
  document.getElementById("zoomRange").addEventListener("input", e => {{ st.zoom = parseFloat(e.target.value); update(); }});
  document.getElementById("brightRange").addEventListener("input", e => {{ st.bright = parseInt(e.target.value, 10); update(); }});
  document.getElementById("contrastRange").addEventListener("input", e => {{ st.contrast = parseInt(e.target.value, 10); update(); }});
  document.getElementById("btnDual").addEventListener("click", () => {{ st.dual = !st.dual; update(); }});
  document.getElementById("btnScale").addEventListener("click", () => {{ st.showScale = !st.showScale; update(); }});
  document.getElementById("btnInvert").addEventListener("click", () => {{ st.invert = !st.invert; update(); }});
  document.getElementById("btnReset").addEventListener("click", () => {{
    st.zoom = 1; st.panX = 0; st.panY = 0; st.bright = 100; st.contrast = 100; st.invert = false;
    document.getElementById("zoomRange").value = "1";
    document.getElementById("brightRange").value = "100";
    document.getElementById("contrastRange").value = "100";
    update();
  }});
  update();
}})();
</script>
</body>
</html>
"""
    return html_doc, len(assets)


def render_review_dashboard(
    run_dir: Path,
    *,
    out_path: Path | None = None,
    inline_images: bool = False,
    title: str | None = None,
) -> dict[str, Any]:
    """Render a zero-dependency local HTML dashboard for a Step 3A hunt or Step 3B deep-verify dir."""
    run_dir = Path(run_dir).resolve()
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary.json not found in {run_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    kind = detect_run_kind(summary)

    target_html = Path(out_path).resolve() if out_path is not None else (run_dir / "review.html").resolve()
    repo_root = storage.REPO_ROOT.resolve()
    if target_html == repo_root or target_html.is_relative_to(repo_root):
        raise ValueError(
            f"Refusing to write review dashboard inside git repository {repo_root}: {target_html} "
            "(INVARIANTS.md rule 1)."
        )

    if kind == "step3b_deep_verify":
        doc, img_count = _render_step3b_html(
            run_dir, summary, target_html, inline_images=inline_images, title=title
        )
    else:
        doc, img_count = _render_step3a_html(
            run_dir, summary, target_html, inline_images=inline_images, title=title
        )

    target_html.parent.mkdir(parents=True, exist_ok=True)
    raw = doc.encode("utf-8")
    target_html.write_bytes(raw)
    return {
        "ok": True,
        "run_dir": str(run_dir),
        "run_kind": kind,
        "output_html": str(target_html),
        "inline_images": bool(inline_images),
        "image_count": int(img_count),
        "bytes": len(raw),
    }
