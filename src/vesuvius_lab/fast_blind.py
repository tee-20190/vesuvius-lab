"""Lean, honest Gate-3 fast blind triage pack builder and scorer for exploratory search leads.

Replaces the deadlocked 96-panel keyholder ceremony for exploratory triage while preserving
every real anti-pareidolia control:
- Uniform linear grayscale rendering (zero per-panel contrast stretching, lossless PNG).
- Candidate windows (supporting optimal Gate-1 peak-shift ``.tif`` maps as well as ``shift=0``)
  mixed blindly with:
  1. Matched depth-reversed controls (same geometry, inverted depth order).
  2. Genuine disjoint non-candidate blank-patch controls (natural papyrus noise, zero visible
     mosaic seams; optional legacy tile-shuffled fallback retained for backwards compatibility).
  3. Known-answer positive anchors (e.g. awarded PHerc0846B windows rendered by the same detector).
- Independent random panel numbering per reader folder placed on NTFS (``C:\\vesuvius_readers\\...``)
  so fresh Claude / Codex / Gemini sessions can read them directly with zero leaks.
- Private unsealing key written strictly under ``D:\\vesuvius_data\\outputs\\<pack_id>\\key.json``
  recording exact shift, polarity, source map path, and source map SHA-256 provenance.

Once a candidate window passes fast blind consensus from >= 2 calibrated model families, it earns
promotion to formal verification (full Pack v2 + papyrologist review) for prize submission.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

RUBRIC_SCALE = {
    0: "blank, fiber texture, or diffuse noise only",
    1: "ambiguous blobs or ink-like fragments, no recognizable letter shapes",
    2: "plausible letter-like strokes (1-3 partial or tentative characters)",
    3: "clear legible Greek/Latin letters (name letters and approximate quadrant)",
}

NEGATIVE_CONTROL_CATEGORIES = frozenset({"control_reversed", "control_blank", "control_shuffled"})
ADHESION_HN_CONTROL_CATEGORY = "control_adhesion_hn"


@dataclass(frozen=True)
class PanelSpec:
    source_id: str
    category: str  # "candidate_forward" | "control_reversed" | "control_blank" | "control_shuffled" | "control_adhesion_hn" | "positive_anchor"
    map_path: Path
    row: int
    col: int
    window_px: int = 2136
    scroll: str = ""
    mesh: str = ""
    note: str = ""
    shuffle_block_px: int = 128
    shuffle_seed: int = 0
    shift: int | float = 0
    polarity: str = ""
    map_is_window_crop: bool = False
    model_name: str = ""
    is_upright: bool = False
    orientation_tag: str = ""
    fusion_method: str = ""


def _corner_zero_wedge_stats(image: np.ndarray, *, corner_px: int = 48) -> tuple[float, float, int]:
    """Measure exact-zero fraction inside the 4 corner triangles (detects symmetric rotated black wedges).

    Returns ``(mean_frac, min_corner_frac, zero_corner_count)``. Natural mesh boundaries touch 1-2
    adjacent corners; unpadded rotation produces symmetric black wedges across all 4 corners.
    """
    h, w = image.shape[:2]
    c = min(int(corner_px), h // 4, w // 4)
    if c < 4:
        return 0.0, 0.0, 0
    yy, xx = np.indices((c, c))
    tri = (yy + xx) < c
    per_corner = [
        float((image[:c, :c][tri] == 0).mean()),
        float((image[:c, w - c :][:, ::-1][tri] == 0).mean()),
        float((image[h - c :, :c][::-1, :][tri] == 0).mean()),
        float((image[h - c :, w - c :][::-1, ::-1][tri] == 0).mean()),
    ]
    mean_f = round(float(np.mean(per_corner)), 6)
    min_f = round(float(min(per_corner)), 6)
    cnt = sum(1 for v in per_corner if v > 0.25)
    return mean_f, min_f, cnt


def audit_pack_symmetry(
    rendered: list[dict[str, Any]],
    *,
    enforce_unique_window_orientation: bool = True,
    strict_symmetry: bool = False,
    max_corner_wedge_frac: float = 0.15,
) -> dict[str, Any]:
    """Audit blind-pack anti-giveaway symmetries across all panel groups (dimensions, wedges, models, orientations)."""
    errors: list[str] = []
    warnings: list[str] = []

    # 1. One orientation per window: reject duplicate (category, scroll, mesh, row, col) with non-empty mesh
    seen_windows: dict[tuple[str, str, str, int, int], list[str]] = {}
    dup_windows: list[dict[str, Any]] = []
    for item in rendered:
        spec: PanelSpec = item["spec"]
        if not spec.mesh:
            continue
        key = (spec.category, spec.scroll, spec.mesh, int(spec.row), int(spec.col))
        seen_windows.setdefault(key, []).append(spec.source_id)
    for key, sids in seen_windows.items():
        if len(sids) > 1:
            dup_windows.append(
                {
                    "category": key[0],
                    "scroll": key[1],
                    "mesh": key[2],
                    "row": key[3],
                    "col": key[4],
                    "source_ids": sids,
                }
            )
    if dup_windows:
        msg = f"Duplicate window orientations detected in blind pack (one orientation per window required): {dup_windows}"
        if enforce_unique_window_orientation or strict_symmetry:
            errors.append(msg)
        else:
            warnings.append(msg)

    # 2. Uniform panel dimensions across all panels
    shapes = sorted({tuple(int(v) for v in item["shape"]) for item in rendered})
    if len(shapes) > 1:
        msg = f"Mismatched panel shapes across blind pack: {shapes}"
        (errors if strict_symmetry else warnings).append(msg)

    # 3. Corner black rotation wedges (symmetric exact-0 wedges across >=3 or all 4 corners)
    wedge_panels: list[dict[str, Any]] = []
    for item in rendered:
        spec = item["spec"]
        cfrac = float(item.get("corner_zero_frac", 0.0))
        cmin = float(item.get("corner_zero_min", 0.0))
        ccnt = int(item.get("corner_zero_count", 0))
        med = float(item.get("median_u8", 0.0))
        is_rot_wedge = (cmin > float(max_corner_wedge_frac)) or (ccnt >= 3 and cfrac > float(max_corner_wedge_frac))
        if is_rot_wedge and med > 5.0:
            wedge_panels.append(
                {
                    "source_id": spec.source_id,
                    "category": spec.category,
                    "corner_zero_frac": cfrac,
                    "corner_zero_min": cmin,
                    "corner_zero_count": ccnt,
                }
            )
    if wedge_panels:
        msg = f"Rotated black corner wedges detected (>{max_corner_wedge_frac:.0%} symmetric zero corners): {wedge_panels}"
        (errors if strict_symmetry else warnings).append(msg)

    # 4. Cross-group pipeline symmetry (is_upright, model_name, fusion_method, orientation_tag)
    by_cat: dict[str, dict[str, Any]] = {}
    for item in rendered:
        spec = item["spec"]
        grp = by_cat.setdefault(
            spec.category,
            {
                "count": 0,
                "shapes": set(),
                "is_upright": set(),
                "models": set(),
                "fusions": set(),
                "orientations": set(),
                "p10_bg": [],
            },
        )
        grp["count"] += 1
        grp["shapes"].add(tuple(int(v) for v in item["shape"]))
        grp["is_upright"].add(bool(spec.is_upright))
        grp["models"].add(str(spec.model_name or ""))
        grp["fusions"].add(str(spec.fusion_method or ""))
        grp["orientations"].add(str(spec.orientation_tag or ""))
        grp["p10_bg"].append(float(item.get("p10_prob", 0.0)))

    all_upright = {bool(item["spec"].is_upright) for item in rendered}
    if len(all_upright) > 1:
        msg = f"Asymmetric upright alignment across groups: { {k: sorted(v['is_upright']) for k, v in by_cat.items()} }"
        (errors if strict_symmetry else warnings).append(msg)

    all_models = {str(item["spec"].model_name or "") for item in rendered}
    if len(all_models) > 1:
        msg = f"Asymmetric model_name across groups: { {k: sorted(v['models']) for k, v in by_cat.items()} }"
        (errors if strict_symmetry else warnings).append(msg)

    all_fusions = {str(item["spec"].fusion_method or "") for item in rendered}
    if len(all_fusions) > 1:
        msg = f"Asymmetric fusion_method across groups: { {k: sorted(v['fusions']) for k, v in by_cat.items()} }"
        (errors if strict_symmetry else warnings).append(msg)

    summary_by_cat = {
        cat: {
            "count": info["count"],
            "shapes": [list(s) for s in sorted(info["shapes"])],
            "is_upright": sorted(info["is_upright"]),
            "models": sorted(info["models"]),
            "fusions": sorted(info["fusions"]),
            "orientations": sorted(info["orientations"]),
            "mean_p10_prob": round(float(np.mean(info["p10_bg"])), 5) if info["p10_bg"] else None,
        }
        for cat, info in sorted(by_cat.items())
    }
    audit = {
        "passed": not errors,
        "strict_symmetry": bool(strict_symmetry),
        "enforce_unique_window_orientation": bool(enforce_unique_window_orientation),
        "unique_shapes": [list(s) for s in shapes],
        "duplicate_window_orientations": dup_windows,
        "corner_wedge_panels": wedge_panels,
        "by_category": summary_by_cat,
        "errors": errors,
        "warnings": warnings,
    }
    if errors:
        raise ValueError("Blind-pack symmetry check failed: " + " | ".join(errors))
    return audit


def _load_uint8_crop(map_path: Path, row: int, col: int, window_px: int) -> np.ndarray:
    """Read ``[row:row+window_px, col:col+window_px]`` uniformly as uint8 without stretching."""
    path = Path(map_path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path, mmap_mode="r")
        h, w = arr.shape[:2]
        r1, c1 = min(h, row + window_px), min(w, col + window_px)
        crop = np.zeros((window_px, window_px), dtype=np.uint8)
        sub = np.asarray(arr[row:r1, col:c1])
        if np.issubdtype(sub.dtype, np.floating):
            sub_u8 = np.clip(sub * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            sub_u8 = sub.astype(np.uint8)
        crop[: r1 - row, : c1 - col] = sub_u8
        return crop
    arr = tifffile.imread(path)
    if arr.ndim == 3:
        arr = arr[0]
    h, w = arr.shape
    r1, c1 = min(h, row + window_px), min(w, col + window_px)
    crop = np.zeros((window_px, window_px), dtype=np.uint8)
    sub = arr[row:r1, col:c1]
    if np.issubdtype(sub.dtype, np.floating):
        sub_u8 = np.clip(sub * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        sub_u8 = sub.astype(np.uint8)
    crop[: r1 - row, : c1 - col] = sub_u8
    return crop


def tile_shuffle(image: np.ndarray, *, block_px: int = 128, seed: int = 0) -> np.ndarray:
    """Shuffle non-overlapping ``block_px`` tiles randomly (legacy fallback; exact histogram, destroyed letters)."""
    h, w = image.shape
    bh, bw = h // block_px, w // block_px
    if bh == 0 or bw == 0:
        return image.copy()
    trimmed = image[: bh * block_px, : bw * block_px]
    tiles = trimmed.reshape(bh, block_px, bw, block_px).transpose(0, 2, 1, 3).reshape(bh * bw, block_px, block_px)
    perm = np.random.default_rng(int(seed)).permutation(bh * bw)
    shuffled = tiles[perm].reshape(bh, bw, block_px, block_px).transpose(0, 2, 1, 3).reshape(bh * block_px, bw * block_px)
    out = image.copy()
    out[: bh * block_px, : bw * block_px] = shuffled
    return out


def _downsample_uniform(image: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 1.0:
        return image
    new_h = max(1, round(image.shape[0] * scale))
    new_w = max(1, round(image.shape[1] * scale))
    return np.asarray(Image.fromarray(image, mode="L").resize((new_w, new_h), Image.Resampling.BOX))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _reader_readme(
    pack_id: str,
    reader_slot: str,
    panel_ids: list[str],
    *,
    has_shuffled_controls: bool = False,
    has_adhesion_hn_controls: bool = False,
) -> str:
    if has_shuffled_controls and has_adhesion_hn_controls:
        ctrl_desc = (
            "(depth-reversed, disjoint non-candidate papyrus, tile-shuffled, "
            "and verified false-positive artifact controls)"
        )
    elif has_adhesion_hn_controls:
        ctrl_desc = (
            "(depth-reversed, disjoint non-candidate papyrus patches, "
            "and verified false-positive artifact controls)"
        )
    elif has_shuffled_controls:
        ctrl_desc = "(depth-reversed, disjoint non-candidate papyrus, and tile-shuffled)"
    else:
        ctrl_desc = "(depth-reversed and disjoint non-candidate papyrus patches)"
    return f"""FAST BLIND TRIAGE PACK: {pack_id} ({reader_slot})
============================================================
All {len(panel_ids)} PNGs in panels/ are uniform 0..255 linear grayscale ink-probability maps
(2x2 cm papyrus windows, uniform scale, no per-panel contrast stretching).

The set mixes real candidate regions, known-answer positive controls, and negative controls
{ctrl_desc}. Do NOT inspect any path outside this folder.

SCORE EACH PANEL (0, 1, 2, or 3):
  0 = {RUBRIC_SCALE[0]}
  1 = {RUBRIC_SCALE[1]}
  2 = {RUBRIC_SCALE[2]}
  3 = {RUBRIC_SCALE[3]}

Fill out verdict_template.json and save it as verdict.json inside this folder.
For any panel rated 2 or 3, briefly describe the stroke geometry / candidate letters
and their approximate quadrant (top-left, top-right, bottom-left, bottom-right, center).
"""


def _reader_prompt(reader_dir: Path, panel_count: int) -> str:
    return (
        f"You are an independent blind visual reader evaluating {panel_count} grayscale ink-probability "
        f"panels in `{reader_dir.as_posix()}/panels/`. Do NOT read any files outside "
        f"`{reader_dir.as_posix()}`. Read `README.txt` and `verdict_template.json` in that folder, "
        f"inspect every PNG visually (do NOT compute cross-panel pixel histogram matching or summary "
        f"statistics to guess which panels are controls), and write your completed blind assessment to "
        f"`{reader_dir.as_posix()}/verdict.json`. Be strictly skeptical of fiber noise and pareidolia: "
        f"rate 3 ONLY when clear, coherent Greek/Latin letter forms are visible, and 2 ONLY for "
        f"plausible multi-stroke character candidates."
    )


def build_fast_blind_pack(
    pack_id: str,
    panels: list[PanelSpec],
    *,
    readers_root: Path,
    key_dir: Path,
    reader_slots: tuple[str, ...] = ("reader_a", "reader_b"),
    scale: float = 0.5,
    seed: int | None = None,
    enforce_unique_window_orientation: bool = True,
    strict_symmetry: bool = False,
) -> dict[str, Any]:
    """Render and write a multi-reader fast blind triage pack with independent panel orders."""
    if not panels:
        raise ValueError("panels must be non-empty")
    rng = np.random.default_rng(secrets.randbits(64) if seed is None else int(seed))
    pack_root = Path(readers_root) / pack_id
    key_dir = Path(key_dir)
    has_shuffled = any(spec.category == "control_shuffled" for spec in panels)
    has_adhesion_hn = any(spec.category == ADHESION_HN_CONTROL_CATEGORY for spec in panels)

    # Render canonical panel PNG bytes once so every reader sees bit-identical images.
    rendered: list[dict[str, Any]] = []
    source_sha_cache: dict[Path, str] = {}
    for idx, spec in enumerate(panels):
        mpath = Path(spec.map_path)
        if mpath not in source_sha_cache:
            source_sha_cache[mpath] = _sha256_file(mpath)
        crop_row = 0 if spec.map_is_window_crop else spec.row
        crop_col = 0 if spec.map_is_window_crop else spec.col
        crop = _load_uint8_crop(mpath, crop_row, crop_col, spec.window_px)
        if spec.category == "control_shuffled":
            crop = tile_shuffle(crop, block_px=spec.shuffle_block_px, seed=spec.shuffle_seed or (1000 + idx))
        img = _downsample_uniform(crop, scale)
        mean_val = round(float(img.mean()) / 255.0, 5)
        share_05 = round(float((img >= 128).mean()), 5)
        p10_val = round(float(np.percentile(img, 10.0)) / 255.0, 5)
        med_u8 = float(np.median(img))
        c_wedge, c_min, c_cnt = _corner_zero_wedge_stats(img)
        rendered.append(
            {
                "spec": spec,
                "array": img,
                "shape": list(img.shape),
                "mean_prob": mean_val,
                "p10_prob": p10_val,
                "median_u8": med_u8,
                "corner_zero_frac": c_wedge,
                "corner_zero_min": c_min,
                "corner_zero_count": c_cnt,
                "share_ge_0p5": share_05,
                "source_map_path": str(mpath),
                "source_map_sha256": source_sha_cache[mpath],
            }
        )

    symmetry_audit = audit_pack_symmetry(
        rendered,
        enforce_unique_window_orientation=enforce_unique_window_orientation,
        strict_symmetry=strict_symmetry,
    )
    key_dir.mkdir(parents=True, exist_ok=True)

    reader_keys: dict[str, dict[str, Any]] = {}
    for slot in reader_slots:
        rdir = pack_root / slot
        pdir = rdir / "panels"
        pdir.mkdir(parents=True, exist_ok=True)
        order = rng.permutation(len(rendered))
        mapping: dict[str, dict[str, Any]] = {}
        panel_ids: list[str] = []
        for out_idx, src_idx in enumerate(order, 1):
            pid = f"p{out_idx:02d}"
            panel_ids.append(pid)
            item = rendered[int(src_idx)]
            spec: PanelSpec = item["spec"]
            png_path = pdir / f"{pid}.png"
            Image.fromarray(item["array"], mode="L").save(png_path, format="PNG", compress_level=6)
            digest = _sha256_bytes(png_path.read_bytes())
            mapping[pid] = {
                "source_id": spec.source_id,
                "category": spec.category,
                "scroll": spec.scroll,
                "mesh": spec.mesh,
                "row": spec.row,
                "col": spec.col,
                "window_px": spec.window_px,
                "shift": spec.shift,
                "polarity": spec.polarity,
                "model_name": spec.model_name,
                "is_upright": bool(spec.is_upright),
                "orientation_tag": spec.orientation_tag,
                "fusion_method": spec.fusion_method,
                "corner_zero_frac": item["corner_zero_frac"],
                "source_map_path": item["source_map_path"],
                "source_map_sha256": item["source_map_sha256"],
                "map_is_window_crop": bool(spec.map_is_window_crop),
                "note": spec.note,
                "shape": item["shape"],
                "mean_prob": item["mean_prob"],
                "share_ge_0p5": item["share_ge_0p5"],
                "png_sha256": digest,
            }

        template = {
            "pack_id": pack_id,
            "reader_slot": slot,
            "reader_id": "REPLACE_WITH_MODEL_AND_SESSION_ID",
            "model_family": "REPLACE_WITH_claude_OR_codex_OR_gemini",
            "panels": {
                pid: {"score": None, "letters": "", "quadrant": "", "notes": ""} for pid in panel_ids
            },
        }
        (rdir / "verdict_template.json").write_text(json.dumps(template, indent=2), encoding="utf-8")
        (rdir / "README.txt").write_text(
            _reader_readme(
                pack_id,
                slot,
                panel_ids,
                has_shuffled_controls=has_shuffled,
                has_adhesion_hn_controls=has_adhesion_hn,
            ),
            encoding="utf-8",
        )
        (rdir / "PROMPT.txt").write_text(_reader_prompt(rdir, len(panel_ids)), encoding="utf-8")
        reader_keys[slot] = {
            "reader_dir": str(rdir),
            "panels": mapping,
        }

    counts_by_cat: dict[str, int] = {}
    for spec in panels:
        counts_by_cat[spec.category] = counts_by_cat.get(spec.category, 0) + 1

    key_payload = {
        "schema": "vesuvius_fast_blind_key_v1",
        "pack_id": pack_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "scale": float(scale),
        "panel_count": len(panels),
        "counts_by_category": counts_by_cat,
        "symmetry_audit": symmetry_audit,
        "readers": reader_keys,
    }
    key_path = key_dir / "key.json"
    key_path.write_text(json.dumps(key_payload, indent=2), encoding="utf-8")
    return {
        "pack_id": pack_id,
        "panel_count": len(panels),
        "counts_by_category": counts_by_cat,
        "symmetry_audit": symmetry_audit,
        "readers_root": str(pack_root),
        "reader_dirs": {slot: info["reader_dir"] for slot, info in reader_keys.items()},
        "key_path": str(key_path),
    }


def score_fast_blind_pack(
    key_path: Path,
    verdict_paths: list[Path],
    *,
    min_positive_hit_rate: float = 0.5,
    max_negative_ge2: int = 1,
    max_adhesion_hn_ge2: int | None = None,
    min_calibrated_families: int = 2,
) -> dict[str, Any]:
    """Unseal and score one or more blind reader verdicts against the private key."""
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    reader_reports: list[dict[str, Any]] = []
    candidate_votes: dict[str, list[dict[str, Any]]] = {}

    for vpath in verdict_paths:
        verdict = json.loads(Path(vpath).read_text(encoding="utf-8"))
        if verdict.get("pack_id") != key["pack_id"]:
            raise ValueError(f"{vpath}: pack_id {verdict.get('pack_id')!r} != {key['pack_id']!r}")
        slot = verdict.get("reader_slot")
        if slot not in key["readers"]:
            raise ValueError(f"{vpath}: unknown reader_slot {slot!r}")
        mapping = key["readers"][slot]["panels"]
        given = verdict.get("panels") or {}
        if set(given.keys()) != set(mapping.keys()):
            raise ValueError(f"{vpath}: panel keys do not match pack exactly")

        pos_scores: list[int] = []
        neg_scores: list[int] = []
        adhesion_hn_scores: list[int] = []
        cand_scores: dict[str, int] = {}
        for pid, meta in mapping.items():
            raw_score = given[pid].get("score")
            if raw_score not in (0, 1, 2, 3):
                raise ValueError(f"{vpath}: panel {pid} has invalid score {raw_score!r} (must be 0..3)")
            score = int(raw_score)
            cat = meta["category"]
            if cat == "positive_anchor":
                pos_scores.append(score)
            elif cat in NEGATIVE_CONTROL_CATEGORIES:
                neg_scores.append(score)
            elif cat == ADHESION_HN_CONTROL_CATEGORY:
                adhesion_hn_scores.append(score)
            elif cat == "candidate_forward":
                cand_scores[meta["source_id"]] = score

        pos_hits = sum(1 for s in pos_scores if s >= 2)
        pos_rate = (pos_hits / len(pos_scores)) if pos_scores else 1.0
        neg_ge2 = sum(1 for s in neg_scores if s >= 2)
        neg_eq3 = sum(1 for s in neg_scores if s == 3)
        adhesion_hn_ge2 = sum(1 for s in adhesion_hn_scores if s >= 2)
        adhesion_hn_eq3 = sum(1 for s in adhesion_hn_scores if s == 3)
        adhesion_hn_max: int | None = max(adhesion_hn_scores) if adhesion_hn_scores else None
        pos_mean = float(np.mean(pos_scores)) if pos_scores else 0.0
        neg_mean = float(np.mean(neg_scores)) if neg_scores else 0.0

        reasons: list[str] = []
        if pos_scores and pos_rate < min_positive_hit_rate:
            reasons.append(f"positive anchor hit rate {pos_rate:.2f} < {min_positive_hit_rate}")
        if pos_scores and neg_scores and pos_mean <= neg_mean:
            reasons.append(f"positive mean {pos_mean:.2f} <= negative mean {neg_mean:.2f}")
        if neg_ge2 > max_negative_ge2:
            reasons.append(f"negative false calls >=2: {neg_ge2} > {max_negative_ge2}")
        if neg_eq3 > 0:
            reasons.append(f"negative false calls ==3: {neg_eq3} > 0")
        if adhesion_hn_eq3 > 0:
            reasons.append(f"adhesion HN control false calls ==3: {adhesion_hn_eq3} > 0")
        if max_adhesion_hn_ge2 is not None and adhesion_hn_ge2 > int(max_adhesion_hn_ge2):
            reasons.append(
                f"adhesion HN control false calls >=2: {adhesion_hn_ge2} > {int(max_adhesion_hn_ge2)}"
            )
        calibrated = not reasons

        family = str(verdict.get("model_family") or "unknown").strip().lower()
        reader_reports.append(
            {
                "verdict_path": str(vpath),
                "reader_slot": slot,
                "reader_id": verdict.get("reader_id"),
                "model_family": family,
                "calibrated": calibrated,
                "calibration_failures": reasons,
                "positive_scores": pos_scores,
                "positive_hit_rate_ge2": round(pos_rate, 4),
                "negative_scores": neg_scores,
                "negative_false_calls_ge2": neg_ge2,
                "negative_false_calls_eq3": neg_eq3,
                "adhesion_hn_scores": adhesion_hn_scores,
                "adhesion_hn_false_calls_ge2": adhesion_hn_ge2,
                "adhesion_hn_false_calls_eq3": adhesion_hn_eq3,
            }
        )
        if calibrated:
            for sid, sc in cand_scores.items():
                candidate_votes.setdefault(sid, []).append(
                    {
                        "reader_slot": slot,
                        "reader_id": verdict.get("reader_id"),
                        "model_family": family,
                        "score": sc,
                        "reader_adhesion_hn_max": adhesion_hn_max,
                    }
                )

    calibrated_families = {r["model_family"] for r in reader_reports if r["calibrated"]}
    candidates: dict[str, dict[str, Any]] = {}
    promoted: list[str] = []
    for sid, votes in sorted(candidate_votes.items()):
        ge2_families = {v["model_family"] for v in votes if v["score"] >= 2}
        eq3_families = {v["model_family"] for v in votes if v["score"] == 3}
        beat_hn_families = {
            v["model_family"]
            for v in votes
            if v["score"] >= 2
            and (v["reader_adhesion_hn_max"] is None or v["score"] > int(v["reader_adhesion_hn_max"]))
        }
        tied_hn_readers = [
            v["reader_slot"]
            for v in votes
            if v["score"] >= 2
            and v["reader_adhesion_hn_max"] is not None
            and v["score"] <= int(v["reader_adhesion_hn_max"])
        ]
        mean_score = round(float(np.mean([v["score"] for v in votes])), 3)
        promote = len(ge2_families) >= min_calibrated_families
        if promote:
            promoted.append(sid)
        candidates[sid] = {
            "votes": votes,
            "mean_score": mean_score,
            "families_ge2": sorted(ge2_families),
            "families_eq3": sorted(eq3_families),
            "families_beating_adhesion_hn": sorted(beat_hn_families),
            "tied_adhesion_hn_readers": tied_hn_readers,
            "tied_adhesion_hn_warning": bool(tied_hn_readers),
            "decision": "PROMOTE_TO_FORMAL_CANDIDATE" if promote else "REJECT_EXPLORATORY",
        }

    return {
        "pack_id": key["pack_id"],
        "readers": reader_reports,
        "calibrated_reader_count": sum(1 for r in reader_reports if r["calibrated"]),
        "calibrated_families": sorted(calibrated_families),
        "promoted_candidates": promoted,
        "candidates": candidates,
    }
