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


@dataclass(frozen=True)
class PanelSpec:
    source_id: str
    category: str  # "candidate_forward" | "control_reversed" | "control_blank" | "control_shuffled" | "positive_anchor"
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
) -> str:
    ctrl_desc = (
        "(depth-reversed, disjoint non-candidate papyrus, and tile-shuffled)"
        if has_shuffled_controls
        else "(depth-reversed and disjoint non-candidate papyrus patches)"
    )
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
) -> dict[str, Any]:
    """Render and write a multi-reader fast blind triage pack with independent panel orders."""
    if not panels:
        raise ValueError("panels must be non-empty")
    rng = np.random.default_rng(secrets.randbits(64) if seed is None else int(seed))
    pack_root = Path(readers_root) / pack_id
    key_dir = Path(key_dir)
    key_dir.mkdir(parents=True, exist_ok=True)
    has_shuffled = any(spec.category == "control_shuffled" for spec in panels)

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
        rendered.append(
            {
                "spec": spec,
                "array": img,
                "shape": list(img.shape),
                "mean_prob": mean_val,
                "share_ge_0p5": share_05,
                "source_map_path": str(mpath),
                "source_map_sha256": source_sha_cache[mpath],
            }
        )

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
            _reader_readme(pack_id, slot, panel_ids, has_shuffled_controls=has_shuffled),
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
        "readers": reader_keys,
    }
    key_path = key_dir / "key.json"
    key_path.write_text(json.dumps(key_payload, indent=2), encoding="utf-8")
    return {
        "pack_id": pack_id,
        "panel_count": len(panels),
        "counts_by_category": counts_by_cat,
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
            elif cat == "candidate_forward":
                cand_scores[meta["source_id"]] = score

        pos_hits = sum(1 for s in pos_scores if s >= 2)
        pos_rate = (pos_hits / len(pos_scores)) if pos_scores else 1.0
        neg_ge2 = sum(1 for s in neg_scores if s >= 2)
        neg_eq3 = sum(1 for s in neg_scores if s == 3)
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
                    }
                )

    calibrated_families = {r["model_family"] for r in reader_reports if r["calibrated"]}
    candidates: dict[str, dict[str, Any]] = {}
    promoted: list[str] = []
    for sid, votes in sorted(candidate_votes.items()):
        ge2_families = {v["model_family"] for v in votes if v["score"] >= 2}
        eq3_families = {v["model_family"] for v in votes if v["score"] == 3}
        mean_score = round(float(np.mean([v["score"] for v in votes])), 3)
        promote = len(ge2_families) >= min_calibrated_families
        if promote:
            promoted.append(sid)
        candidates[sid] = {
            "votes": votes,
            "mean_score": mean_score,
            "families_ge2": sorted(ge2_families),
            "families_eq3": sorted(eq3_families),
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
