"""Blinded reader packs cut from renders that already exist, and how they are scored.

A pack run holds one reader ZIP per reader, one canary ZIP, and a sealed key. The ZIPs are
``blind_review`` bundles, so a reader gets the same README and returns the same verdict JSON as
for any other review, and ``vesuvius-lab verdict-validate`` checks a draft. Nothing here signs a
decision or opens a ledger: a pack is exploratory and decides nothing.

Panels come from three kinds of raster, all brought to one pixel size and one display mapping:

* known writing on a published surface, with its depth-reversed render as the control;
* the same known writing read through fitted pieces, with its own depth-reversed control;
* renders of a scroll nobody has read (``unknown``).

A window that exists both on the published surface and through the fitted pieces is shown to one
reader one way and to the other reader the other way, so nobody scores the fitted render of
letters whose clean render sits in the same ZIP.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import blind_review, tifxyz
from .benchmark import canonical_sha256
from .storage import sha256_file

KEY_FORMAT = "vesuvius-lab reader pack key"
KEY_VERSION = 1
KEY_NAME = "key.json"
CANARY_KEY_NAME = "canary_key.json"
LABELS_NAME = "labels.npz"
ISSUED_NAME = "ISSUED.json"
PUBLISHED, FITTED, UNKNOWN = "published_forward", "fitted_forward", "unknown"
REVERSED_OF = {PUBLISHED: "published_reverse", FITTED: "fitted_reverse"}
CANARY_TEXT, CANARY_BLANK = "canary_text", "canary_blank"
# The bundle format carries a decision key. A pack signs no decision, so it carries the digest
# of this sentence instead, which nobody holds a private key for.
NO_DECISION_KEY = hashlib.sha256(b"vesuvius-lab reader pack: no decision is signed").hexdigest()


class PackError(ValueError):
    """A pack could not be built, or a response could not be scored."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PackError(message)


# ------------------------------------------------------------------------------------------
# Rasters
# ------------------------------------------------------------------------------------------


def to_pack_scale(
    render: np.ndarray, source_um: float, pack_um: float, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(gray, shown)`` of a uint8 probability render at the pack's pixel size.

    A render leaves pixels it never reached at exactly 0. A source whose pixel size is within
    ``tolerance`` of the pack's is used as it is. Any other is resampled with a box filter, and
    a pixel counts as shown only where every source pixel under it was rendered.
    """
    _require(render.ndim == 2 and render.dtype == np.uint8, "a render must be a 2D uint8 raster")
    shown = render > 0
    factor = float(source_um) / float(pack_um)
    if abs(factor - 1.0) <= tolerance:
        return render, shown
    size = (max(1, round(render.shape[1] * factor)), max(1, round(render.shape[0] * factor)))
    gray = np.asarray(Image.fromarray(render).resize(size, Image.Resampling.BOX))
    cover = Image.fromarray(shown.astype(np.float32)).resize(size, Image.Resampling.BOX)
    return gray, np.asarray(cover) >= 0.999


def surface_pixels(mesh: tifxyz.Tifxyz) -> np.ndarray:
    """Pixels of a published raster that lie on the traced surface.

    The raster has ``stride`` pixels per grid node. A pixel is on the surface when all four
    nodes of its grid cell are valid, by the pixel-centre convention the published surface
    volumes were rendered with. A detector also writes output off the surface, wherever a tile
    reaches; those pixels show tile outlines and nothing of the papyrus.
    """
    height, width = mesh.grid_shape
    stride = mesh.stride
    _require(
        stride == round(stride) and stride >= 1,
        f"a mesh stride of {stride} is not a whole pixel count",
    )
    stride = int(stride)
    offset = tifxyz.pixel_offset_of("center")
    inside = ((height - 1) * stride, (width - 1) * stride)
    mask = np.zeros((height * stride, width * stride), dtype=bool)
    mask[: inside[0], : inside[1]] = tifxyz.cell_mask(
        mesh.valid,
        tifxyz.grid_cells(0, inside[0], stride, height, offset),
        tifxyz.grid_cells(0, inside[1], stride, width, offset),
    )
    return mask


def _window_sums(
    mask: np.ndarray, panel: int, lattice: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count of ``mask`` in every ``panel`` square whose corner lies on the lattice."""
    height, width = mask.shape
    rows = np.arange(0, height - panel + 1, lattice)
    cols = np.arange(0, width - panel + 1, lattice)
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    integral[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)
    top, left = rows[:, None], cols[None, :]
    sums = (
        integral[top + panel, left + panel]
        - integral[top, left + panel]
        - integral[top + panel, left]
        + integral[top, left]
    )
    return sums, rows, cols


def label_windows(
    ink: np.ndarray,
    shown: np.ndarray,
    *,
    panel_px: int,
    lattice_px: int,
    min_ink_px: int,
    min_shown_fraction: float,
    max_windows: int,
) -> list[dict[str, int]]:
    """Panel squares that hold whole labelled letters, chosen without looking at any render.

    Corners lie on the lattice. A square's score is the labelled ink of the strokes that lie
    wholly inside it minus the labelled ink of the strokes its border cuts, so a square that
    slices a letter loses to one that frames it. Squares are taken greedily by score (ties to
    the smaller row, then column). A square may not overlap one taken before it, must hold
    ``min_ink_px`` of whole strokes and must be shown over ``min_shown_fraction`` of its area.
    """
    _require(ink.shape == shown.shape, "labels and renders must share one grid")
    if min(ink.shape) < panel_px:
        return []
    ink_sums, rows, cols = _window_sums(ink, panel_px, lattice_px)
    shown_sums = _window_sums(shown, panel_px, lattice_px)[0]
    strokes, count = ndimage.label(ink, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(strokes.ravel(), minlength=count + 1)[1:]
    whole = np.zeros_like(ink_sums)
    for (row_span, col_span), size in zip(ndimage.find_objects(strokes), sizes, strict=True):
        holds_rows = (rows <= row_span.start) & (rows + panel_px >= row_span.stop)
        holds_cols = (cols <= col_span.start) & (cols + panel_px >= col_span.stop)
        whole[np.ix_(holds_rows, holds_cols)] += int(size)
    score = 2 * whole - ink_sums
    eligible = (whole >= min_ink_px) & (shown_sums >= min_shown_fraction * panel_px * panel_px)
    ranked = sorted(
        (
            -int(score[i, j]),
            int(rows[i]),
            int(cols[j]),
            int(whole[i, j]),
            int(ink_sums[i, j]),
            int(shown_sums[i, j]),
        )
        for i, j in zip(*np.nonzero(eligible), strict=True)
    )
    chosen: list[dict[str, int]] = []
    for _, row, col, whole_px, ink_px, shown_px in ranked:
        if len(chosen) == max_windows:
            break
        if all(abs(row - w["row"]) >= panel_px or abs(col - w["col"]) >= panel_px for w in chosen):
            chosen.append(
                {
                    "row": row,
                    "col": col,
                    "labelled_ink_px": ink_px,
                    "whole_stroke_ink_px": whole_px,
                    "shown_px": shown_px,
                }
            )
    return chosen


def surface_windows(
    shown: np.ndarray,
    *,
    panel_px: int,
    lattice_px: int,
    min_shown_fraction: float,
    max_windows: int,
) -> list[dict[str, int]]:
    """Panel squares holding the most rendered surface, chosen without looking at any render.

    Corners lie on the lattice; a raster smaller than a panel is padded. Squares are taken
    greedily by rendered area (ties to the smaller row, then column), may not overlap one taken
    before, and must be shown over ``min_shown_fraction`` of their area.
    """
    grow = [max(panel_px - size, 0) for size in shown.shape]
    padded = np.pad(shown, ((0, grow[0]), (0, grow[1])))
    sums, rows, cols = _window_sums(padded, panel_px, lattice_px)
    eligible = sums >= min_shown_fraction * panel_px * panel_px
    ranked = sorted(
        (-int(sums[i, j]), int(rows[i]), int(cols[j]))
        for i, j in zip(*np.nonzero(eligible), strict=True)
    )
    chosen: list[dict[str, int]] = []
    for negative, row, col in ranked:
        if len(chosen) == max_windows:
            break
        if all(abs(row - w["row"]) >= panel_px or abs(col - w["col"]) >= panel_px for w in chosen):
            chosen.append({"row": row, "col": col, "shown_px": -negative})
    return chosen


def cut(raster: np.ndarray, row: int, col: int, panel_px: int) -> np.ndarray:
    """A panel-sized piece of ``raster``; what falls outside the raster is zero."""
    panel = np.zeros((panel_px, panel_px), dtype=raster.dtype)
    part = raster[row : row + panel_px, col : col + panel_px]
    panel[: part.shape[0], : part.shape[1]] = part
    return panel


def panel_image(gray: np.ndarray, shown: np.ndarray, display: dict[str, Any]) -> np.ndarray:
    """The one display mapping every panel of a pack goes through."""
    return blind_review.render_panel(
        gray.astype(np.float64) / 255.0,
        shown,
        low=float(display["low"]),
        high=float(display["high"]),
        background=int(display["background_gray"]),
    )


# ------------------------------------------------------------------------------------------
# Canary: synthetic panels any reader that sees the images gets right
# ------------------------------------------------------------------------------------------

# Strokes in a unit box, origin top-left. "O" is drawn as an ellipse.
_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "PI": [[(0, 1), (0, 0), (1, 0), (1, 1)]],
    "NU": [[(0, 1), (0, 0), (1, 1), (1, 0)]],
    "TAU": [[(0, 0), (1, 0)], [(0.5, 0), (0.5, 1)]],
    "CHI": [[(0, 0), (1, 1)], [(1, 0), (0, 1)]],
    "LAMBDA": [[(0, 1), (0.5, 0), (1, 1)]],
    "EPSILON": [[(1, 0), (0, 0), (0, 1), (1, 1)], [(0, 0.5), (0.8, 0.5)]],
    "GAMMA": [[(0, 1), (0, 0), (1, 0)]],
    "MU": [[(0, 1), (0, 0), (0.5, 0.6), (1, 0), (1, 1)]],
    "ETA": [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, 0.5), (1, 0.5)]],
    "KAPPA": [[(0, 0), (0, 1)], [(1, 0), (0, 0.5), (1, 1)]],
    "O": [],
}


def _texture(rng: np.random.Generator, panel_px: int) -> np.ndarray:
    """A blank-looking field near the detectors' blank level, with fine and coarse variation."""
    fine = ndimage.gaussian_filter(rng.normal(size=(panel_px, panel_px)), panel_px / 170)
    coarse = ndimage.gaussian_filter(rng.normal(size=(panel_px, panel_px)), panel_px / 16)
    return 0.25 + 0.035 * fine / fine.std() + 0.03 * coarse / coarse.std()


def _text_layer(rng: np.random.Generator, panel_px: int) -> np.ndarray:
    names = sorted(_GLYPHS)
    layer = Image.new("L", (panel_px, panel_px), 0)
    draw = ImageDraw.Draw(layer)
    height, width, stroke = 0.24 * panel_px, 0.15 * panel_px, max(2, round(0.036 * panel_px))
    for line in range(2):
        top = (0.14 + 0.44 * line + rng.uniform(-0.02, 0.02)) * panel_px
        for slot in range(4):
            left = (0.07 + 0.225 * slot + rng.uniform(-0.01, 0.01)) * panel_px
            name = names[int(rng.integers(len(names)))]
            if name == "O":
                draw.ellipse(
                    [left, top + 0.2 * height, left + width, top + height],
                    outline=255,
                    width=stroke,
                )
            for path in _GLYPHS[name]:
                points = [(left + x * width, top + y * height) for x, y in path]
                draw.line(points, fill=255, width=stroke, joint="curve")
    return ndimage.gaussian_filter(np.asarray(layer, dtype=np.float64) / 255.0, panel_px / 130)


def _blob_layer(rng: np.random.Generator, panel_px: int) -> np.ndarray:
    grid = np.mgrid[0:panel_px, 0:panel_px]
    layer = np.zeros((panel_px, panel_px))
    for _ in range(14):
        centre = rng.uniform(0, panel_px, size=2)
        sigma = rng.uniform(0.012, 0.03) * panel_px
        distance = (grid[0] - centre[0]) ** 2 + (grid[1] - centre[1]) ** 2
        layer = np.maximum(layer, rng.uniform(0.2, 0.38) * np.exp(-distance / (2 * sigma * sigma)))
    return layer


def canary_panels(
    seed: int, panel_px: int, text_panels: int, blank_panels: int, display: dict[str, Any]
) -> list[tuple[str, np.ndarray]]:
    """Synthetic ``(role, image)`` panels: two lines of block letters, or soft blobs on texture."""
    rng = np.random.default_rng(seed)
    everywhere = np.ones((panel_px, panel_px), dtype=bool)
    panels = []
    for index in range(text_panels + blank_panels):
        base = _texture(rng, panel_px)
        if index < text_panels:
            role, field = CANARY_TEXT, np.maximum(base, 0.92 * _text_layer(rng, panel_px))
        else:
            role, field = CANARY_BLANK, base + _blob_layer(rng, panel_px)
        gray = np.rint(np.clip(field, 0.02, 1.0) * 255.0).astype(np.uint8)
        panels.append((role, panel_image(gray, everywhere, display)))
    return panels


# ------------------------------------------------------------------------------------------
# Assembly
# ------------------------------------------------------------------------------------------


def spec_sha256(spec: dict[str, Any]) -> str:
    return canonical_sha256(spec)


def _source_panels(
    source: dict[str, Any], raster: dict[str, Any], spec: dict[str, Any]
) -> list[dict[str, Any]]:
    """Every panel one source can give, before readers are assigned."""
    panel_px, display, rule = int(spec["panel_px"]), spec["display"], spec["selection"]
    renders = raster["renders"]
    shapes = {gray.shape for gray, _ in renders.values()}
    _require(len(shapes) == 1, f"{source['name']}: its renders differ in shape: {sorted(shapes)}")
    shown_all = np.logical_and.reduce([shown for _, shown in renders.values()])
    if source["kind"] == "unknown":
        _require(
            set(renders) == {UNKNOWN},
            f"{source['name']}: an unknown source has one render named {UNKNOWN!r}",
        )
        windows = surface_windows(
            shown_all,
            panel_px=panel_px,
            lattice_px=int(rule["lattice_px"]),
            min_shown_fraction=float(rule["min_shown_fraction"]),
            max_windows=int(rule["max_windows_per_unknown_source"]),
        )
        ink = None
    else:
        _require(
            source["kind"] == "known_writing", f"{source['name']}: unknown kind {source['kind']!r}"
        )
        ink = raster["ink"]
        _require(
            ink is not None and ink.shape == next(iter(shapes)),
            f"{source['name']}: labels missing or off-grid",
        )
        allowed = {PUBLISHED, FITTED, *REVERSED_OF.values()}
        _require(
            set(renders) <= allowed, f"{source['name']}: unknown render role in {sorted(renders)}"
        )
        _require(
            PUBLISHED in renders,
            f"{source['name']}: known writing needs its published-surface render",
        )
        windows = label_windows(
            ink,
            shown_all,
            panel_px=panel_px,
            lattice_px=int(rule["lattice_px"]),
            min_ink_px=int(rule["min_labelled_ink_px"]),
            min_shown_fraction=float(rule["min_shown_fraction"]),
            max_windows=int(rule["max_windows_per_known_source"]),
        )
    panels = []
    for index, window in enumerate(windows):
        row, col = window["row"], window["col"]
        label = None if ink is None else cut(ink, row, col, panel_px)
        for role, (gray, shown) in sorted(renders.items()):
            part_shown = cut(shown, row, col, panel_px)
            image = panel_image(cut(gray, row, col, panel_px), part_shown, display)
            panels.append(
                {
                    "role": role,
                    "source": source["name"],
                    "scroll": source["scroll"],
                    "pair": f"{source['name']}#{index}",
                    "window_index": index,
                    "row": row,
                    "col": col,
                    "labelled_ink_px": int(window.get("labelled_ink_px", 0)),
                    "whole_stroke_ink_px": int(window.get("whole_stroke_ink_px", 0)),
                    "shown_fraction": round(float(part_shown.mean()), 4),
                    "mean_gray": round(float(image.mean()), 3),
                    "bright_fraction": round(float((image >= 128).mean()), 5),
                    "image": image,
                    "ink": label,
                }
            )
    return panels


def assemble(
    spec: dict[str, Any], rasters: dict[str, dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Each reader's panels, in no particular order and without ids.

    ``rasters[name]`` is ``{"renders": {role: (gray, shown)}, "ink": bool array or None}``, already
    at the pack's pixel size. A source that has a fitted render is counterbalanced: reader ``k``
    gets window ``i`` on the published surface when ``i + k`` is even, and through the fitted
    pieces (with the fitted control) when it is odd.
    """
    readers = list(spec["readers"])
    _require(len(readers) == len(set(readers)) and len(readers) >= 1, "reader names must be unique")
    packs: dict[str, list[dict[str, Any]]] = {reader: [] for reader in readers}
    for source in spec["sources"]:
        panels = _source_panels(source, rasters[source["name"]], spec)
        counterbalanced = any(p["role"] == FITTED for p in panels)
        _require(
            not counterbalanced or len(readers) == 2,
            "a fitted render is counterbalanced over two readers",
        )
        for position, reader in enumerate(readers):
            for panel in panels:
                if counterbalanced:
                    published_turn = (panel["window_index"] + position) % 2 == 0
                    on_published = panel["role"] in (PUBLISHED, REVERSED_OF[PUBLISHED])
                    if published_turn != on_published:
                        continue
                packs[reader].append(panel)
    for reader, panels in packs.items():
        _require(bool(panels), f"reader {reader}: the sources gave no panel")
    return packs


def brightness_null(panels: list[dict[str, Any]]) -> dict[str, Any]:
    """What ordering each forward/reversed pair by brightness alone would score.

    If brightness orders the pairs as well as a reader does, the reader's separation shows that
    forward and reversed renders look different, not that anything was read.
    """
    out = {}
    for forward, reverse in REVERSED_OF.items():
        by_pair: dict[str, dict[str, dict[str, Any]]] = {}
        for panel in panels:
            if panel["role"] in (forward, reverse):
                by_pair.setdefault(panel["pair"], {})[panel["role"]] = panel
        pairs = [p for p in by_pair.values() if len(p) == 2]
        row: dict[str, Any] = {"pairs": len(pairs)}
        for measure in ("mean_gray", "bright_fraction"):
            wins = sum(p[forward][measure] > p[reverse][measure] for p in pairs)
            losses = sum(p[forward][measure] < p[reverse][measure] for p in pairs)
            row[measure] = {
                "forward_higher": wins,
                "reversed_higher": losses,
                "sign_test_p": sign_test(wins, losses),
            }
        out[f"{forward}_vs_{reverse}"] = row
    return out


def issue(
    spec: dict[str, Any],
    rasters: dict[str, dict[str, Any]],
    run_dir: Path,
    *,
    run_id: str,
    new_id: Callable[[], str] = blind_review.new_panel_id,
) -> dict[str, Any]:
    """Write the reader ZIPs, the canary ZIP, the sealed key and the public record of the issue.

    ``run_dir/issue/reader_<name>/`` holds exactly what that reader may see: the canary as
    ``<run_id>_part1.zip`` and the review as ``<run_id>_part2_<name>.zip``, named so that neither
    says which is which. ``run_dir/sealed/``
    holds the key and the label masks and is opened only to score. The canary's own key sits
    beside them unsealed, so a canary can be graded without opening anything else. Returns the
    public record.
    """
    run_dir = Path(run_dir)
    _require(not run_dir.exists(), f"{run_dir} already exists: a pack is issued once")
    digest = spec_sha256(spec)
    binding = {"stage_id": spec["pack_id"], "freeze_digest": digest}
    packs = assemble(spec, rasters)
    canary = spec["canary"]
    canary_set = canary_panels(
        int(canary["seed"]),
        int(spec["panel_px"]),
        int(canary["text_panels"]),
        int(canary["blank_panels"]),
        spec["display"],
    )
    sealed = run_dir / "sealed"
    sealed.mkdir(parents=True)
    key: dict[str, Any] = {
        "format": KEY_FORMAT,
        "version": KEY_VERSION,
        "note": "Sealed. Open only after every reader's verdict has been committed.",
        "pack_id": spec["pack_id"],
        "run_id": run_id,
        "spec_sha256": digest,
        "stage_binding_sha256": canonical_sha256(binding),
        "called_score_min": int(spec["scoring"]["called_score_min"]),
        "max_p": float(spec["scoring"]["separation"]["max_p"]),
        "readers": {},
        "nulls": {},
    }
    labels: dict[str, np.ndarray] = {}
    issued: dict[str, Any] = {
        "pack_id": spec["pack_id"],
        "run_id": run_id,
        "spec_sha256": digest,
        "readers": {},
    }
    canary_ids = [(new_id(), role, image) for role, image in canary_set]
    canary_bytes: bytes | None = None
    for reader, panels in packs.items():
        folder = run_dir / "issue" / f"reader_{reader}"
        ids = [new_id() for _ in panels]
        _require(len(set(ids)) == len(ids), "panel ids collided")
        review_path = folder / f"{run_id}_part2_{reader}.zip"
        bundle = blind_review.write_bundle(
            review_path,
            [(panel_id, panel["image"]) for panel_id, panel in zip(ids, panels, strict=True)],
            bundle_id=f"{run_id}_part2_{reader}",
            pixel_size_um=float(spec["pixel_size_um"]),
            binding=binding,
            public_key=NO_DECISION_KEY,
        )
        canary_path = folder / f"{run_id}_part1.zip"
        if canary_bytes is None:
            canary_bundle = blind_review.write_bundle(
                canary_path,
                [(panel_id, image) for panel_id, _, image in canary_ids],
                bundle_id=f"{run_id}_part1",
                pixel_size_um=float(spec["pixel_size_um"]),
                binding=binding,
                public_key=NO_DECISION_KEY,
            )
            canary_bytes = canary_path.read_bytes()
        else:
            canary_path.write_bytes(canary_bytes)
        entries = []
        for panel_id, panel in zip(ids, panels, strict=True):
            entries.append(
                {
                    "panel_id": panel_id,
                    **{k: v for k, v in panel.items() if k not in ("image", "ink")},
                }
            )
            if panel["ink"] is not None:
                labels[f"{reader}_{panel_id}"] = panel["ink"]
        key["readers"][reader] = {
            "review_zip": review_path.name,
            "bundle_sha256": bundle["sha256"],
            "panels": sorted(entries, key=lambda entry: entry["panel_id"]),
        }
        key["nulls"][reader] = brightness_null(panels)
        issued["readers"][reader] = {
            "review_zip": review_path.name,
            "review_sha256": bundle["sha256"],
            "panels": len(panels),
            "canary_zip": canary_path.name,
        }
    canary_key = {
        "pack_id": spec["pack_id"],
        "run_id": run_id,
        "called_score_min": key["called_score_min"],
        "bundle_sha256": canary_bundle["sha256"],
        "panels": sorted(
            ({"panel_id": i, "role": role} for i, role, _ in canary_ids),
            key=lambda e: e["panel_id"],
        ),
    }
    (run_dir / CANARY_KEY_NAME).write_text(
        json.dumps(canary_key, indent=1, sort_keys=True), encoding="utf-8"
    )
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **labels)
    (sealed / LABELS_NAME).write_bytes(buffer.getvalue())
    key["labels_sha256"] = sha256_file(sealed / LABELS_NAME)
    (sealed / KEY_NAME).write_text(
        json.dumps(key, indent=1, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    issued["canary_sha256"] = canary_bundle["sha256"]
    issued["canary_panels"] = len(canary_ids)
    issued["canary_key_sha256"] = sha256_file(run_dir / CANARY_KEY_NAME)
    issued["key_sha256"] = sha256_file(sealed / KEY_NAME)
    issued["labels_sha256"] = key["labels_sha256"]
    (run_dir / ISSUED_NAME).write_text(
        json.dumps(issued, indent=1, sort_keys=True), encoding="utf-8"
    )
    return issued


# ------------------------------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------------------------------


def sign_test(wins: int, losses: int) -> float:
    """One-sided exact chance of at least ``wins`` heads in ``wins + losses`` fair tosses."""
    tosses = wins + losses
    if tosses == 0:
        return 1.0
    return sum(math.comb(tosses, k) for k in range(wins, tosses + 1)) / 2**tosses


def _scores_by_id(verdict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {entry["panel_id"]: entry for entry in verdict["panels"]}


def grade_canary(canary_key: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """A reader passes when every synthetic text panel is called and no synthetic blank is."""
    called_min = int(canary_key["called_score_min"])
    scored = _scores_by_id(verdict)
    _require(
        set(scored) == {p["panel_id"] for p in canary_key["panels"]},
        "the verdict is not for this canary",
    )
    wrong = []
    for panel in canary_key["panels"]:
        score = scored[panel["panel_id"]]["score"]
        if (score >= called_min) != (panel["role"] == CANARY_TEXT):
            wrong.append({"panel_id": panel["panel_id"], "role": panel["role"], "score": score})
    return {"panels": len(canary_key["panels"]), "wrong": wrong, "passed": not wrong}


def _pairs(
    panels: list[dict[str, Any]], forward: str
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    reverse = REVERSED_OF[forward]
    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    for panel in panels:
        if panel["role"] in (forward, reverse):
            by_pair.setdefault(panel["pair"], {})[panel["role"]] = panel
    return [(p[forward], p[reverse]) for _, p in sorted(by_pair.items()) if len(p) == 2]


def _separation(
    panels: list[dict[str, Any]],
    scored: dict[str, dict[str, Any]],
    forward: str,
    called_min: int,
    max_p: float,
) -> dict[str, Any]:
    pairs = _pairs(panels, forward)
    ahead = [scored[f["panel_id"]]["score"] - scored[r["panel_id"]]["score"] for f, r in pairs]
    wins, losses = sum(d > 0 for d in ahead), sum(d < 0 for d in ahead)
    p_value = sign_test(wins, losses)
    return {
        "pairs": len(pairs),
        "forward_higher": wins,
        "reversed_higher": losses,
        "tied": len(pairs) - wins - losses,
        "forward_called": sum(scored[f["panel_id"]]["score"] >= called_min for f, _ in pairs),
        "reversed_called": sum(scored[r["panel_id"]]["score"] >= called_min for _, r in pairs),
        "sign_test_p": p_value,
        "separates": bool(pairs) and p_value <= max_p,
    }


def score_reader(
    key: dict[str, Any], reader: str, verdict: dict[str, Any], labels: dict[str, np.ndarray]
) -> dict[str, Any]:
    """One reader's verdict against the key. The verdict must already have passed validation."""
    called_min, max_p = int(key["called_score_min"]), float(key["max_p"])
    panels = key["readers"][reader]["panels"]
    scored = _scores_by_id(verdict)
    _require(
        set(scored) == {p["panel_id"] for p in panels},
        f"reader {reader}: the verdict is not for this pack",
    )
    by_role: dict[str, dict[str, Any]] = {}
    boxes = []
    for panel in panels:
        entry = scored[panel["panel_id"]]
        row = by_role.setdefault(
            panel["role"],
            {"panels": 0, "scores": {str(s): 0 for s in blind_review.SCORES}, "called": 0},
        )
        row["panels"] += 1
        row["scores"][str(entry["score"])] += 1
        row["called"] += entry["score"] >= called_min
        mask = labels.get(f"{reader}_{panel['panel_id']}")
        if (
            mask is not None
            and entry["score"] >= called_min
            and panel["role"] in (PUBLISHED, FITTED)
        ):
            boxed = blind_review.box_union(entry["stroke_regions_norm_xyxy"], mask.shape)
            boxes.append(
                {
                    "pair": panel["pair"],
                    "role": panel["role"],
                    "score": entry["score"],
                    "labelled_ink_in_boxes": round(
                        float((boxed & mask).sum() / max(int(mask.sum()), 1)), 4
                    ),
                    "box_area": round(float(boxed.mean()), 4),
                }
            )
    unknown = [p for p in panels if p["role"] == UNKNOWN]
    return {
        "reviewer": verdict["reviewer"],
        "panels": len(panels),
        "by_role": {role: by_role[role] for role in sorted(by_role)},
        "known_writing_vs_reversed": _separation(panels, scored, PUBLISHED, called_min, max_p),
        "fitted_vs_reversed": _separation(panels, scored, FITTED, called_min, max_p),
        "unknown": {
            "panels": len(unknown),
            "called": [
                {
                    "source": p["source"],
                    "row": p["row"],
                    "col": p["col"],
                    "score": scored[p["panel_id"]]["score"],
                }
                for p in unknown
                if scored[p["panel_id"]]["score"] >= called_min
            ],
        },
        "boxes_on_called_known_writing": sorted(boxes, key=lambda b: (b["pair"], b["role"])),
    }


def score_run(
    key: dict[str, Any],
    canary_key: dict[str, Any],
    verdicts: dict[str, dict[str, Any]],
    canaries: dict[str, dict[str, Any]],
    labels: dict[str, np.ndarray],
) -> dict[str, Any]:
    """The scored key: each reader, the fitted-surface table and what the pack qualifies."""
    _require(
        key.get("format") == KEY_FORMAT and key.get("version") == KEY_VERSION,
        "not a reader pack key",
    )
    _require(set(verdicts) == set(key["readers"]), "one verdict per issued reader is required")
    _require(
        set(canaries) == set(key["readers"]), "one canary verdict per issued reader is required"
    )
    readers = {name: score_reader(key, name, verdicts[name], labels) for name in sorted(verdicts)}
    canary = {name: grade_canary(canary_key, canaries[name]) for name in sorted(canaries)}
    qualified = {
        name: canary[name]["passed"] and readers[name]["known_writing_vs_reversed"]["separates"]
        for name in readers
    }
    table: dict[str, dict[str, Any]] = {}
    shared: dict[tuple[str, str], dict[str, int]] = {}
    for name, pack in key["readers"].items():
        scored = _scores_by_id(verdicts[name])
        fitted_pairs = {
            p["pair"]
            for other in key["readers"].values()
            for p in other["panels"]
            if p["role"] == FITTED
        }
        for panel in pack["panels"]:
            score = scored[panel["panel_id"]]["score"]
            if panel["pair"] in fitted_pairs:
                row = table.setdefault(
                    panel["pair"],
                    {"pair": panel["pair"], "labelled_ink_px": panel["labelled_ink_px"]},
                )
                row[panel["role"]] = {"reader": name, "score": score}
            else:
                shared.setdefault((panel["pair"], panel["role"]), {})[name] = score
    called_min = int(key["called_score_min"])
    both = [scores for scores in shared.values() if len(scores) == len(key["readers"]) > 1]
    calls = [[score >= called_min for score in scores.values()] for scores in both]
    return {
        "pack_id": key["pack_id"],
        "run_id": key["run_id"],
        "spec_sha256": key["spec_sha256"],
        "standing": "Exploratory dry run. It qualifies readers and the pack format and decides nothing about prizes.",
        "called_score_min": called_min,
        "canary": canary,
        "readers": readers,
        "qualified": qualified,
        "all_qualified": all(qualified.values()),
        "fitted_surface_table": [table[pair] for pair in sorted(table)],
        "agreement_on_shared_panels": {
            "panels": len(both),
            "all_called": sum(all(c) for c in calls),
            "none_called": sum(not any(c) for c in calls),
            "split": sum(any(c) and not all(c) for c in calls),
        },
        "brightness_null": key["nulls"],
    }
