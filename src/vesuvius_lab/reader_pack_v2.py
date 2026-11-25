"""Reader pack v2: a blind reader qualifies by reading keyed letters, not by ranking panels.

Pack v1 (``reader_pack``) qualified a reader when it scored forward renders of known writing above
their depth-reversed renders. Two audits by Codex broke that rule. A made-up reader scoring by mean
gray alone passed both canaries and qualified in both slots (``rp1-20261124-codex-audit``). A
scorer giving 1 to every forward panel and 0 to every control passes a sign test at p = 9.5e-7
without calling anything, and the share of bright pixels per 32 x 32 block separates
histogram-matched controls from their forward panels in every pair tried
(``codex-reader-control-falsification-20261124``). No ranking of panels against controls survives
that: some image statistic always tells a control from the panel it was made from. This module is
the format that replaces v1. ``reader_pack`` is left as it was, so pack ``rp1-20261124`` still
reproduces pixel for pixel.

A reader qualifies on three things, and only a score of 3 is a call:

* the canary: drawn letters are called and read, shuffled letters and blank panels are not called;
* keyed reading: on forward renders of known writing the reader names the letters. Each window
  has a sealed glyph key (the letters and where they are). A window counts when it is called, the
  reader's boxes cover the keyed letters, and the letters it wrote match the key in order. The
  letters must match their own windows better than they match the other windows' keys
  (:func:`reading_gate`), so a reader that writes the same plausible letters everywhere reads
  nothing;
* false calls: of the control panels, which hold nothing written, at most a set share is called.

Every window of known writing is issued as four panels holding exactly the same gray values:

    forward                      the forward render
    forward_scrambled            its tiles shuffled: the same strokes, no letters
    reversed_matched             the depth-reversed render given the forward render's gray values
                                 in its own rank order: nothing written, the same brightness
    reversed_matched_scrambled   that panel under the same shuffle

The three controls bound the false-call rate. How a reader ranks the four panels is reported
(:func:`call_test`, :func:`contrast_test`) and decides nothing. Before a pack is issued the builder
plays made-up readers through the whole rule, each scoring by one image statistic and writing the
pack's most common keyed letters on everything it calls, and refuses to issue if one qualifies.

What qualification shows: the reader identified keyed letters on detector renders, at a bounded
rate of calling panels with nothing written. What it does not show: that the same reader would
read a fainter render of a scroll the detector never saw, or that a panel it calls on an unread
scroll holds writing. A call there is a lead that needs its own depth controls.

A reader answers its own canary first. The review ZIP is held back until that reader's canary
answer has been recorded and has passed, the reader id issued with the canary must come back as
the reviewer of every verdict, and the key is opened only when every released reader has answered.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import math
import re
import shutil
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, stats

from . import blind_review, prizes, reader_pack, stage1, tifxyz
from .benchmark import canonical_sha256, load_json_strict
from .reader_pack import PackError, sign_test
from .storage import sha256_file

KEY_FORMAT = "vesuvius-lab reader pack key"
KEY_VERSION = 2
GLYPH_KEY_FORMAT = "vesuvius-lab glyph key"
RULE_NAME, FREEZE_NAME = "rule.json", "FREEZE.json"
ISSUED_NAME, KEY_NAME, SCORED_NAME, CLOSED_NAME = "ISSUED.json", "key.json", "scored.json", "CLOSED.json"
FORWARD, FORWARD_SCRAMBLED = "forward", "forward_scrambled"
REVERSED, REVERSED_SCRAMBLED = "reversed_matched", "reversed_matched_scrambled"
QUAD = (FORWARD, FORWARD_SCRAMBLED, REVERSED, REVERSED_SCRAMBLED)
CONTROLS = (FORWARD_SCRAMBLED, REVERSED, REVERSED_SCRAMBLED)
FITTED, FITTED_REVERSED = "fitted_forward", "fitted_reversed"
PROPOSAL, PROPOSAL_REVERSED = "proposal", "proposal_reversed"
CANARY_TEXT, CANARY_BLANK, CANARY_SCRAMBLED = "canary_text", "canary_blank", "canary_text_scrambled"
QUALIFYING, FITTED_SURFACE, PROPOSALS = "qualifying", "fitted_surface", "proposals"
SOURCE_RENDERS = {
    QUALIFYING: ({"forward", "reversed"}, set()),
    FITTED_SURFACE: ({FITTED, FITTED_REVERSED}, set()),
    PROPOSALS: ({PROPOSAL}, {PROPOSAL_REVERSED}),
}
BLOCK_PX = 32
BRIGHTNESS_STATISTICS = ("mean_gray", "bright_fraction", "png_bytes")
STATISTICS = (
    *BRIGHTNESS_STATISTICS,
    "block_bright_std_32",
    "third_abs_laplacian_moment",
    "seam_energy",
    "largest_bright_component_px",
    "bright_components",
)
# Files that say what a panel is. None of them belongs in a repository before the issue is closed.
KEY_DERIVED_NAMES = (KEY_NAME, SCORED_NAME)
BRIEF = """\
Reader ID: {reader_id}

This folder is everything you have been given. Work only inside it.

1. Open {canary_zip}. Read its README.txt and follow it. Save your answer in this folder as
   {canary_verdict}.
2. Use the reader ID above as "reviewer" in every file you return, exactly as written.
3. Whenever you score a panel 3, also write the letters you can read. Put them in that panel's
   "notes", one line of writing per line, top to bottom, each starting with READ: and giving the
   letters left to right as Greek capitals, for example
       READ: ΠΑΝΤΑ
   Write only letters you can identify; leave out the ones you cannot. Draw your boxes around
   the letters you wrote.
4. When the issuing team has your answer to step 1, further ZIP files are placed in this folder.
   Each has the same README.txt and is answered the same way, in a JSON file named after the ZIP.
5. Look at every panel at full resolution before you score it. A panel too large to see at once
   must be looked at in pieces.
"""
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_READ_LINE = re.compile(r"(?im)^\s*READ\s*:\s*(.*)$")
_GREEK = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
# Letters a reader may type on a Latin keyboard for the Greek capital of the same shape, and the
# lunate sigma of the papyri.
_LOOKALIKES = str.maketrans(
    {"A": "Α", "B": "Β", "E": "Ε", "Z": "Ζ", "H": "Η", "I": "Ι", "K": "Κ", "M": "Μ", "N": "Ν",
     "O": "Ο", "P": "Ρ", "T": "Τ", "Y": "Υ", "X": "Χ", "C": "Σ", "W": "Ω", "Ϲ": "Σ", "Ϻ": "Σ"}
)
# Canary letters: strokes in a unit box, origin top-left. Omicron is drawn as an ellipse.
_CANARY_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "Π": [[(0, 1), (0, 0), (1, 0), (1, 1)]],
    "Ν": [[(0, 1), (0, 0), (1, 1), (1, 0)]],
    "Τ": [[(0, 0), (1, 0)], [(0.5, 0), (0.5, 1)]],
    "Χ": [[(0, 0), (1, 1)], [(1, 0), (0, 1)]],
    "Λ": [[(0, 1), (0.5, 0), (1, 1)]],
    "Ε": [[(1, 0), (0, 0), (0, 1), (1, 1)], [(0, 0.5), (0.8, 0.5)]],
    "Γ": [[(0, 1), (0, 0), (1, 0)]],
    "Μ": [[(0, 1), (0, 0), (0.5, 0.6), (1, 0), (1, 1)]],
    "Η": [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, 0.5), (1, 0.5)]],
    "Κ": [[(0, 0), (0, 1)], [(1, 0), (0, 0.5), (1, 1)]],
    "Ο": [],
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PackError(message)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def seed_of(*parts: Any) -> int:
    """A reproducible seed from the issue and what the randomness is for."""
    return int(canonical_sha256(list(parts))[:16], 16)


def _normalized(name: str) -> str:
    return unicodedata.normalize("NFKC", name).strip().casefold()


def scroll_key(name: str) -> str:
    """One spelling per scroll: ``PHerc 0841``, ``pherc.841`` and ``PHerc0841`` are the same scroll."""
    plain = re.sub(r"[^a-z0-9]", "", _normalized(name))
    return re.sub(r"^pherc(paris)?0*", r"pherc\1", plain)


# ------------------------------------------------------------------------------------------
# Letters
# ------------------------------------------------------------------------------------------


def normalize_glyphs(text: str) -> str:
    """Greek capitals only: marks, spaces, punctuation and anything unidentified are dropped.

    Underdots and accents go, small letters become capitals, a Latin letter typed for the Greek
    capital of the same shape counts as that capital, and every form of sigma is one letter.
    """
    stripped = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return "".join(c for c in stripped.upper().translate(_LOOKALIKES) if c in _GREEK)


def reading_of(notes: str) -> str:
    """The letters a reader wrote for a panel: its ``READ:`` lines in order, normalized."""
    return "".join(normalize_glyphs(line) for line in _READ_LINE.findall(notes))


def common_in_order(a: str, b: str) -> int:
    """Length of the longest run of letters, not necessarily adjacent, common to both in order."""
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for index, y in enumerate(b):
            current.append(previous[index] + 1 if x == y else max(previous[index + 1], current[index]))
        previous = current
    return previous[-1]


def reading_order(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keyed groups line by line, top to bottom, and left to right within a line."""
    if not groups:
        return []
    height = float(np.median([g["box_px"][2] - g["box_px"][0] for g in groups]))
    lines: list[list[dict[str, Any]]] = []
    for group in sorted(groups, key=lambda g: (g["box_px"][0] + g["box_px"][2]) / 2):
        centre = (group["box_px"][0] + group["box_px"][2]) / 2
        line_centre = np.mean([(g["box_px"][0] + g["box_px"][2]) / 2 for g in lines[-1]]) if lines else None
        if line_centre is None or centre - line_centre > 0.5 * height:
            lines.append([group])
        else:
            lines[-1].append(group)
    return [group for line in lines for group in sorted(line, key=lambda g: g["box_px"][1])]


def certain_text(group: dict[str, Any]) -> str:
    """The letters of a keyed group that its key calls certain."""
    return "".join(g for g, sure in zip(group["glyphs"], group["certain"], strict=True) if sure)


def load_glyph_key(path: Path, scale: float) -> list[dict[str, Any]]:
    """A source's glyph key, with boxes brought to the pack's pixel size.

    ``groups`` lists words or runs of letters: ``text`` as transcribed, ``box_px`` as
    ``[row0, col0, row1, col1]`` on the grid of the source's renders, and optionally ``certain``,
    one flag per letter (all certain when absent). A letter the key does not call certain is never
    counted, for or against a reader.
    """
    key = load_json_strict(path)
    _require(key.get("format") == GLYPH_KEY_FORMAT, f"{path}: not a glyph key")
    _require(bool(str(key.get("provenance", "")).strip()), f"{path}: a glyph key states where its letters come from")
    groups = []
    for index, raw in enumerate(key.get("groups", [])):
        glyphs = normalize_glyphs(raw["text"])
        certain = raw.get("certain", [True] * len(glyphs))
        _require(
            len(certain) == len(glyphs) > 0,
            f"{path}: group {index} has {len(glyphs)} Greek letters and {len(certain)} certainty flags",
        )
        box = [float(v) * scale for v in raw["box_px"]]
        _require(box[0] < box[2] and box[1] < box[3], f"{path}: group {index} has an empty box")
        groups.append({"glyphs": glyphs, "certain": [bool(c) for c in certain], "box_px": box})
    _require(bool(groups), f"{path}: the key lists no letters")
    return groups


# ------------------------------------------------------------------------------------------
# The rule and an issue's sources
# ------------------------------------------------------------------------------------------


def load_rule(folder: Path) -> dict[str, Any]:
    """``{"rule", "sha256", "frozen"}`` for the rule in ``folder``.

    The rule is frozen when ``FREEZE.json`` beside it names the rule's own digest. A freeze that
    names another digest is an error, not an unfrozen rule: the rule was edited after it was sealed.
    """
    folder = Path(folder)
    rule = load_json_strict(folder / RULE_NAME)
    digest = canonical_sha256(rule)
    freeze_path = folder / FREEZE_NAME
    frozen = False
    if freeze_path.is_file():
        freeze = load_json_strict(freeze_path)
        _require(
            freeze.get("rule_sha256") == digest,
            f"{freeze_path} seals {freeze.get('rule_sha256')}, but {RULE_NAME} is now {digest}: "
            "a sealed rule is not edited, it is superseded",
        )
        frozen = True
    return {"rule": rule, "sha256": digest, "frozen": frozen}


def freeze_rule(folder: Path, *, audit: str) -> dict[str, Any]:
    """Seal the rule: write ``FREEZE.json`` once, naming the audit that cleared it."""
    folder = Path(folder)
    _require(bool(audit.strip()), "a freeze names the audit that cleared the rule")
    loaded = load_rule(folder)
    _require(not loaded["frozen"], f"{folder / FREEZE_NAME} already exists")
    freeze = {
        "pack_id": loaded["rule"]["pack_id"],
        "rule_sha256": loaded["sha256"],
        "canonicalization": "json: sort_keys, separators=(',', ':'), ensure_ascii",
        "cleared_by": audit.strip(),
        "frozen_utc": datetime.now(UTC).isoformat(),
    }
    with (folder / FREEZE_NAME).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(freeze, indent=1, sort_keys=True) + "\n")
    return freeze


def context_px(rule: dict[str, Any]) -> int:
    """Side of a context panel in pixels at the pack's pixel size."""
    return round(float(rule["context"]["side_mm"]) * 1000.0 / float(rule["pixel_size_um"]))


def validate_issue(rule: dict[str, Any], issue: dict[str, Any]) -> None:
    """Refuse an issue the rule does not allow, before any file is read."""
    readers = list(issue.get("readers", []))
    _require(
        len(readers) == len(set(readers)) >= int(rule["readers"]["min_qualified"]),
        f"an issue names at least {rule['readers']['min_qualified']} distinct reader slots",
    )
    _require(all(isinstance(r, str) and r.isalnum() for r in readers), "a reader slot is letters and digits")
    _require(bool(str(issue.get("model", "")).strip()), "an issue names the one detector its panels come from")
    sources = issue.get("sources", [])
    names = [source["name"] for source in sources]
    _require(len(set(names)) == len(names), "source names must be unique")
    forbidden = {scroll_key(s) for s in rule["forbidden_scrolls"]}
    unread = {scroll_key(s) for s in prizes.FIRST_LETTERS_ELIGIBLE_VOLUMES}
    segments: dict[tuple[str, str], str] = {}
    for source in sources:
        name, use, scroll = source["name"], source.get("use"), scroll_key(str(source.get("scroll", "")))
        _require(bool(scroll), f"{name}: a source names its scroll")
        _require(use in SOURCE_RENDERS, f"{name}: unknown use {use!r}")
        _require(scroll not in forbidden, f"{name}: {source['scroll']} is held out or sealed and never enters a pack")
        _require(
            scroll not in unread,
            f"{name}: {source['scroll']} is an unread First Letters scroll; nothing from an unread "
            "scroll goes into a qualification pack",
        )
        required, optional = SOURCE_RENDERS[use]
        roles = set(source.get("renders", {}))
        _require(
            required <= roles <= required | optional,
            f"{name}: a {use} source has renders {sorted(required)}"
            + (f" and may add {sorted(optional)}" if optional else "")
            + f", got {sorted(roles)}",
        )
        _require(
            source.get("seen_in_training") in (True, False, "unknown"),
            f"{name}: say whether the detector trained on this scroll (true, false or \"unknown\")",
        )
        if use == QUALIFYING:
            _require("surface" in source, f"{name}: a qualifying source pins the mesh of its raster")
        if use in (QUALIFYING, FITTED_SURFACE):
            _require("glyph_key" in source, f"{name}: a {use} source pins the glyph key of its letters")
        if use == PROPOSALS:
            _require(bool(source.get("windows")), f"{name}: a proposals source lists its window centres")
        segment = (scroll, _normalized(str(source.get("segment", name))))
        _require(
            segment not in segments,
            f"{name}: the same segment as {segments.get(segment)}; a reader never gets the same "
            "letters in two classes",
        )
        segments[segment] = name
    _require(any(source["use"] == QUALIFYING for source in sources), "an issue has qualifying sources")


def issue_sha256(rule_sha256: str, issue: dict[str, Any]) -> str:
    """What every bundle of an issue is bound to: the sealed rule and the pinned sources."""
    return canonical_sha256({"rule_sha256": rule_sha256, "sources_sha256": canonical_sha256(issue)})


# ------------------------------------------------------------------------------------------
# Rasters
# ------------------------------------------------------------------------------------------


def pinned(root: Path, entry: dict[str, Any]) -> Path:
    """A source file under the data root, refused unless it matches its pinned SHA-256."""
    path = Path(root) / entry["path"]
    _require(path.is_file(), f"missing source file {path}")
    found = sha256_file(path)
    _require(found == entry["sha256"], f"{path}: SHA-256 {found} is not the pinned {entry['sha256']}")
    return path


def read_render(path: Path) -> np.ndarray:
    """A uint8 probability render. Pillow reads the organizers' LZW TIFFs; tifffile here cannot."""
    Image.MAX_IMAGE_PIXELS = None
    render = np.array(Image.open(path))
    _require(
        render.ndim == 2 and render.dtype == np.uint8,
        f"{path}: expected a 2D uint8 render, got {render.dtype} {render.shape}",
    )
    return render


def _cropped(raster: np.ndarray, entry: dict[str, Any]) -> np.ndarray:
    if "crop" not in entry:
        return raster
    return raster[slice(*entry["crop"]["rows"]), slice(*entry["crop"]["cols"])]


def to_pack_scale(
    render: np.ndarray, shown: np.ndarray, source_um: float, pack_um: float, tolerance: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """``(gray, shown, factor)`` at the pack's pixel size; a pixel is shown where all it covers was."""
    factor = float(source_um) / float(pack_um)
    if abs(factor - 1.0) <= tolerance:
        return render, shown, 1.0
    size = (max(1, round(render.shape[1] * factor)), max(1, round(render.shape[0] * factor)))
    gray = np.asarray(Image.fromarray(render).resize(size, Image.Resampling.BOX))
    cover = Image.fromarray(shown.astype(np.float32)).resize(size, Image.Resampling.BOX)
    return gray, np.asarray(cover) >= 0.999, factor


def load_rasters(rule: dict[str, Any], issue: dict[str, Any], root: Path) -> dict[str, dict[str, Any]]:
    """Every source at the pack's pixel size: ``{"renders", "shown", "glyphs"}``.

    A qualifying source is shown exactly where its pinned mesh has all four nodes of a cell: a
    detector writes output off the surface wherever a tile reaches, and that output is not papyrus.
    Other sources are shown where their mesh (if pinned) allows and every one of their renders is
    non-zero, since a render that never reached a pixel leaves it at exactly 0.
    """
    pack_um, tolerance = float(rule["pixel_size_um"]), float(rule["scale_tolerance"])
    rasters: dict[str, dict[str, Any]] = {}
    for source in issue["sources"]:
        name = source["name"]
        raw = {role: read_render(pinned(root, entry)) for role, entry in sorted(source["renders"].items())}
        shapes = {render.shape for render in raw.values()}
        _require(len(shapes) == 1, f"{name}: its renders differ in shape: {sorted(shapes)}")
        shape = next(iter(shapes))
        shown = np.ones(shape, dtype=bool)
        if "surface" in source:
            entry = source["surface"]
            folder = Path(root) / entry["mesh"]
            try:
                mesh = tifxyz.read_tifxyz(folder)
            except tifxyz.TifxyzError as error:
                raise PackError(str(error)) from error
            found = tifxyz.content_sha256(mesh)
            _require(
                found == entry["content_sha256"],
                f"{folder}: mesh content {found} is not the pinned {entry['content_sha256']}",
            )
            shown = _cropped(reader_pack.surface_pixels(mesh), entry)
            _require(shown.shape == shape, f"{name}: the mesh gives a {shown.shape} raster, the renders are {shape}")
        if source["use"] != QUALIFYING:
            shown = shown & np.logical_and.reduce([render > 0 for render in raw.values()])
        renders, scaled_shown, factor = {}, shown, 1.0
        for role, render in raw.items():
            renders[role], scaled_shown, factor = to_pack_scale(
                render, shown, float(source["pixel_size_um"]), pack_um, tolerance
            )
        glyphs = None
        if "glyph_key" in source:
            glyphs = load_glyph_key(pinned(root, source["glyph_key"]), factor)
        rasters[name] = {"renders": renders, "shown": np.ascontiguousarray(scaled_shown), "glyphs": glyphs}
    return rasters


# ------------------------------------------------------------------------------------------
# Controls
# ------------------------------------------------------------------------------------------


def scramble_tiles(
    image: np.ndarray, movable: np.ndarray, *, tile_px: int, seed: int, min_tiles: int = 2
) -> np.ndarray:
    """``image`` with its tiles shuffled: the same pixels, none of the arrangement.

    The image is cut into ``tile_px`` squares. Every tile whose pixels are all ``movable`` goes to
    the place of another such tile, turned or mirrored at random, along one cycle through all of
    them, so no tile stays where it was. Tiles that are not wholly movable stay put. Pixel values
    are only moved, so the gray histogram is unchanged, and so is every statistic of blocks whose
    side divides the tile's.
    """
    height, width = image.shape
    _require(
        height % tile_px == 0 and width % tile_px == 0,
        f"a {height}x{width} panel is not a whole number of {tile_px}-pixel tiles",
    )
    rows, cols = height // tile_px, width // tile_px
    whole = movable.reshape(rows, tile_px, cols, tile_px).all(axis=(1, 3))
    index = np.flatnonzero(whole)
    _require(
        index.size >= max(2, int(min_tiles)),
        f"only {index.size} of {rows * cols} tiles can move, the rule asks for {min_tiles}",
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(index)
    turns = rng.integers(0, 8, size=order.size)
    out = image.copy()
    for position, source in enumerate(order):
        target = int(order[(position + 1) % order.size])
        tile = image[
            (int(source) // cols) * tile_px : (int(source) // cols + 1) * tile_px,
            (int(source) % cols) * tile_px : (int(source) % cols + 1) * tile_px,
        ]
        tile = np.rot90(tile, int(turns[position]) >> 1)
        if int(turns[position]) & 1:
            tile = tile[:, ::-1]
        out[
            (target // cols) * tile_px : (target // cols + 1) * tile_px,
            (target % cols) * tile_px : (target % cols + 1) * tile_px,
        ] = tile
    return out


def rank_matched(values: np.ndarray, order_from: np.ndarray, shown: np.ndarray, *, seed: int) -> np.ndarray:
    """``values``' shown pixels laid out in the rank order of ``order_from``'s shown pixels.

    The result holds exactly the gray values of ``values`` and the arrangement of ``order_from``:
    its brightest pixel sits where ``order_from`` is brightest. Ties in ``order_from`` are broken
    by seeded noise, never by position, so flat areas get no gradient.
    """
    _require(values.shape == order_from.shape == shown.shape, "rank matching needs one grid")
    out = values.copy()
    donors = np.sort(values[shown], kind="stable")
    jitter = np.random.default_rng(seed).random(donors.size)
    ascending = np.lexsort((jitter, order_from[shown]))
    placed = np.empty_like(donors)
    placed[ascending] = donors
    out[shown] = placed
    return out


def quad_panels(
    forward: np.ndarray,
    reverse: np.ndarray,
    shown: np.ndarray,
    *,
    display: dict[str, Any],
    tile_px: int,
    min_tiles: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """The four panels of one window. All four hold exactly the same gray values."""
    matched = rank_matched(forward, reverse, shown, seed=seed)
    images = {
        FORWARD: reader_pack.panel_image(forward, shown, display),
        REVERSED: reader_pack.panel_image(matched, shown, display),
    }
    for intact, scrambled in ((FORWARD, FORWARD_SCRAMBLED), (REVERSED, REVERSED_SCRAMBLED)):
        images[scrambled] = scramble_tiles(images[intact], shown, tile_px=tile_px, seed=seed, min_tiles=min_tiles)
    reference = np.sort(images[FORWARD], axis=None)
    for role, image in images.items():
        _require(
            np.array_equal(np.sort(image, axis=None), reference),
            f"{role} does not hold the forward panel's gray values",
        )
    return images


# ------------------------------------------------------------------------------------------
# Bundles
# ------------------------------------------------------------------------------------------


def png_bytes(image: np.ndarray, compress_level: int | None) -> bytes:
    """A PNG of a panel. Level 0 stores the pixels, so equal shapes give equal file lengths."""
    _require(image.dtype == np.uint8 and image.ndim == 2, "a panel must be a 2D uint8 image")
    buffer = io.BytesIO()
    options = {} if compress_level is None else {"compress_level": int(compress_level)}
    Image.fromarray(image).save(buffer, format="PNG", **options)
    return buffer.getvalue()


def write_bundle(
    bundle_path: Path,
    panels: list[tuple[str, np.ndarray]],
    *,
    bundle_id: str,
    pixel_size_um: float,
    binding: dict[str, str],
    compress_level: int | None,
) -> dict[str, Any]:
    """A ``blind_review`` bundle, byte for byte its format, with the PNG compression chosen here.

    ``blind_review.write_bundle`` compresses each PNG, so a panel's file length follows its
    content: in pack v1 file length ordered seven of eight pairs. With ``compress_level=0`` every
    panel of a bundle has the same length. The bundle is read back through the unmodified
    ``blind_review.read_bundle`` before it is returned, so readers' verdicts validate as before.
    """
    _require(bool(panels), "a bundle needs at least one panel")
    ids = [panel_id for panel_id, _ in panels]
    _require(len(set(ids)) == len(ids), "panel ids must be unique")
    shapes = {image.shape for _, image in panels}
    _require(len(shapes) == 1, f"all panels of a bundle share one shape, got {sorted(shapes)}")
    files: dict[str, bytes] = {}
    entries = []
    for panel_id, image in sorted(panels, key=lambda item: item[0]):
        name = f"panels/{panel_id}.png"
        files[name] = png_bytes(image, compress_level)
        entries.append({"panel_id": panel_id, "file": name, "sha256": _sha256(files[name])})
    height, width = next(iter(shapes))
    manifest = {
        "format": blind_review.BUNDLE_FORMAT,
        "version": blind_review.BUNDLE_VERSION,
        "bundle_id": bundle_id,
        "stage_binding_sha256": canonical_sha256(binding),
        "decision_public_key": reader_pack.NO_DECISION_KEY,
        "instructions_sha256": blind_review.instructions_sha256(),
        "panel_size_px": [int(height), int(width)],
        "pixel_size_um": float(pixel_size_um),
        "panel_count": len(entries),
        "panels": entries,
        "verdict_panel_keys": list(blind_review.VERDICT_PANEL_KEYS),
        "scores": list(blind_review.SCORES),
    }
    lengths = {len(files[entry["file"]]) for entry in entries}
    files[blind_review.MANIFEST_NAME] = json.dumps(manifest, indent=1, sort_keys=True).encode("utf-8")
    files[blind_review.README_NAME] = blind_review.INSTRUCTIONS.encode("utf-8")
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "x", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            archive.writestr(zipfile.ZipInfo(name, date_time=_ZIP_TIME), files[name])
    try:
        read_back = blind_review.read_bundle(bundle_path)
    except blind_review.VerdictError as error:  # pragma: no cover - a bug here, not bad input
        raise PackError(f"{bundle_path} is not a valid review bundle: {error}") from error
    return {"sha256": read_back["sha256"], "manifest": manifest, "png_lengths": sorted(lengths)}


# ------------------------------------------------------------------------------------------
# The three tests of the rule
# ------------------------------------------------------------------------------------------


def localized(regions: list[list[float]], key_boxes: list[list[float]], shape: tuple[int, int], reading: dict[str, Any]) -> bool:
    """Do the reader's boxes sit on the keyed letters?

    Two shares of area, both measured against the key so neither depends on how much of a panel
    is written: the reader's boxes must cover ``min_key_cover`` of the keyed boxes, and
    ``min_box_precision`` of what the reader boxed must lie on keyed boxes, so one loose box around
    a sparse panel does not count.
    """
    if not regions or not key_boxes:
        return False
    boxed = blind_review.box_union(regions, shape)
    keyed = np.zeros(shape, dtype=bool)
    for row0, col0, row1, col1 in key_boxes:
        keyed[max(round(row0), 0) : round(row1), max(round(col0), 0) : round(col1)] = True
    overlap = int((boxed & keyed).sum())
    cover = overlap / max(int(keyed.sum()), 1)
    precision = overlap / max(int(boxed.sum()), 1)
    return cover >= float(reading["min_key_cover"]) and precision >= float(reading["min_box_precision"])


def letters_read(read: str, key: str, reading: dict[str, Any]) -> int:
    """How many keyed letters a reading names, or 0 if it does not read the window.

    The letters common to both in order count only when they are at least ``min_letters`` and at
    least ``min_key_share`` of the key, and at least ``min_reading_share`` of what the reader
    wrote. The last condition is what stops a long string of likely letters from matching by
    chance: letters the reader wrote that are not in the key cost it the window.
    """
    common = common_in_order(read, key)
    enough = max(int(reading["min_letters"]), math.ceil(float(reading["min_key_share"]) * len(key)))
    precise = math.ceil(float(reading["min_reading_share"]) * len(read))
    return common if common >= max(enough, precise) and common > 0 else 0


def length_class(key: str, edges: list[int]) -> int:
    """Which length class a key falls in: classes are split at ``edges`` (letters)."""
    return sum(len(key) >= edge for edge in edges)


def repairing_p(
    matrix: np.ndarray, answered: list[int], classes: list[int], *, permutations: int, seed: int
) -> tuple[float, str, int]:
    """Chance that the readings fit re-paired keys at least as well as they fit their own.

    ``matrix[r, j]`` is how many letters the ``r``-th answered window's reading reads of the key
    of forward window ``j``; ``answered[r]`` is that window's own index; ``classes[j]`` is the
    length class of key ``j``. The keys of all forward windows are re-paired within their length
    class. Every key a reading is compared with is then real writing of about the right length,
    so a reader that writes one plausible string everywhere, or plausible Greek of the right
    length on every panel, fits a re-paired key as well as its own. Returns
    ``(p, method, number of re-pairings there are)``.
    """
    rows, own = np.arange(len(answered)), np.asarray(answered, dtype=np.int64)
    observed = int(matrix[rows, own].sum())
    groups = [np.flatnonzero(np.asarray(classes) == value) for value in sorted(set(classes))]
    total = math.prod(math.factorial(len(group)) for group in groups)
    identity = np.arange(len(classes))
    if total <= 5040:
        hits = 0
        for parts in itertools.product(*(itertools.permutations(group.tolist()) for group in groups)):
            order = identity.copy()
            for group, part in zip(groups, parts, strict=True):
                order[group] = part
            hits += int(matrix[rows, order[own]].sum()) >= observed
        return hits / total, "every re-pairing", total
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(int(permutations)):
        order = identity.copy()
        for group in groups:
            order[group] = rng.permutation(group)
        hits += int(matrix[rows, order[own]].sum()) >= observed
    return (1 + hits) / (1 + int(permutations)), f"{int(permutations)} seeded re-pairings", total


def reading_gate(answers: list[dict[str, Any]], scoring: dict[str, Any], *, seed: int) -> dict[str, Any]:
    """Did the reader identify keyed letters on the forward panels?

    ``answers`` has one entry per forward panel: ``pair``, ``key`` (its certain keyed letters in
    reading order), ``read`` (the letters the reader wrote), ``called`` and ``localized``. A window
    is answered when it is called and localized, and read when the answer names its letters
    (:func:`letters_read`). The gate asks for enough windows read, enough letters in them, and for
    the readings to fit their own windows better than they fit other windows of the same length.
    """
    reading = scoring["reading"]
    answered = [i for i, a in enumerate(answers) if a["called"] and a["localized"]]
    matrix = np.array(
        [[letters_read(answers[i]["read"], b["key"], reading) for b in answers] for i in answered], dtype=np.int64
    ).reshape(len(answered), len(answers))
    own = matrix[np.arange(len(answered)), answered] if answered else np.zeros(0, dtype=np.int64)
    glyphs_read, windows_read = int(own.sum()), int((own > 0).sum())
    classes = [length_class(a["key"], reading["length_class_edges"]) for a in answers]
    p_value, method, repairings = 1.0, "no window answered", 0
    if answered:
        p_value, method, repairings = repairing_p(
            matrix, answered, classes, permutations=int(reading["permutations"]), seed=seed
        )
    enough = glyphs_read >= int(reading["min_glyphs_read"]) and windows_read >= int(reading["min_windows_read"])
    return {
        "forward_panels": len(answers),
        "called": sum(a["called"] for a in answers),
        "answered": len(answered),
        "windows_read": windows_read,
        "keyed_glyphs": sum(len(a["key"]) for a in answers),
        "glyphs_read": glyphs_read,
        "windows": [
            {
                "pair": answers[i]["pair"],
                "keyed": len(answers[i]["key"]),
                "written": len(answers[i]["read"]),
                "read": int(own[r]),
                "common_in_order": common_in_order(answers[i]["read"], answers[i]["key"]),
            }
            for r, i in enumerate(answered)
        ],
        "repairing_p": p_value,
        "repairing_method": method,
        "repairings": repairings,
        "passes": bool(enough and p_value <= float(scoring["max_p"])),
    }


def rate_upper_95(events: int, trials: int) -> float | None:
    """One-sided 95% Clopper-Pearson upper bound on a rate seen ``events`` times in ``trials``."""
    if trials <= 0:
        return None
    return 1.0 if events >= trials else round(float(stats.beta.ppf(0.95, events + 1, trials - events)), 4)


def false_call_gate(controls: dict[str, list[int]], scoring: dict[str, Any]) -> dict[str, Any]:
    """Are the controls left uncalled? Counted by window, not by panel.

    ``controls`` maps each window to the scores of its control panels. The three controls of a
    window are made from the same two renders, so they are not three independent trials: the unit
    is the window, and a window with any control called is one false call. The bound reported is
    on the rate of such windows.
    """
    called_min, windows = int(scoring["called_score_min"]), len(controls)
    panels_called = sum(score >= called_min for scores in controls.values() for score in scores)
    false_windows = sum(any(score >= called_min for score in scores) for scores in controls.values())
    allowed = math.floor(float(scoring["false_calls"]["max_rate"]) * windows)
    return {
        "windows": windows,
        "control_panels": sum(len(scores) for scores in controls.values()),
        "control_panels_called": panels_called,
        "windows_with_a_called_control": false_windows,
        "windows_allowed": allowed,
        "rate_upper_95": rate_upper_95(false_windows, windows),
        "passes": windows > 0 and false_windows <= allowed,
    }


def _by_pair(panels: list[dict[str, Any]], scores: dict[str, int]) -> dict[str, dict[str, int]]:
    """``{pair: {role: score}}`` over the complete four-panel windows."""
    table: dict[str, dict[str, int]] = {}
    for panel in panels:
        if panel["role"] in QUAD:
            table.setdefault(panel["pair"], {})[panel["role"]] = scores[panel["panel_id"]]
    return {pair: row for pair, row in sorted(table.items()) if len(row) == len(QUAD)}


def call_test(table: dict[str, dict[str, int]], called_min: int) -> dict[str, Any]:
    """Reported, not a gate: is the forward panel called where none of its controls is?"""
    forward = {pair: row[FORWARD] >= called_min for pair, row in table.items()}
    control = {pair: any(row[role] >= called_min for role in CONTROLS) for pair, row in table.items()}
    wins = sum(forward[pair] and not control[pair] for pair in table)
    losses = sum(control[pair] and not forward[pair] for pair in table)
    return {
        "pairs": len(table),
        "forward_called": sum(forward.values()),
        "controls_called": {role: sum(row[role] >= called_min for row in table.values()) for role in CONTROLS},
        "forward_only": wins,
        "control_only": losses,
        "sign_test_p": sign_test(wins, losses),
    }


def contrast_test(table: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Reported, not a gate: does scrambling cost the forward panel more than the reversed one?

    Per window ``(forward - forward_scrambled) - (reversed - reversed_scrambled)``. Codex's scorer
    that gives 1 to every forward panel and 0 to every control wins this in every window without
    calling anything, which is why no sign test over scores decides qualification.
    """
    contrasts = [
        (row[FORWARD] - row[FORWARD_SCRAMBLED]) - (row[REVERSED] - row[REVERSED_SCRAMBLED])
        for row in table.values()
    ]
    wins, losses = sum(c > 0 for c in contrasts), sum(c < 0 for c in contrasts)
    return {"pairs": len(table), "positive": wins, "negative": losses, "sign_test_p": sign_test(wins, losses)}


def verdict_tests(panels: list[dict[str, Any]], entries: dict[str, dict[str, Any]], scoring: dict[str, Any], seed: int) -> dict[str, Any]:
    """The reading gate and the false-call gate of one review verdict, with the reported tests."""
    called_min = int(scoring["called_score_min"])
    scores = {panel_id: entry["score"] for panel_id, entry in entries.items()}
    answers = []
    for panel in panels:
        if panel["role"] != FORWARD:
            continue
        entry = entries[panel["panel_id"]]
        shape = tuple(panel["shape"])
        answers.append(
            {
                "pair": panel["pair"],
                "key": panel["key"],
                "read": reading_of(entry["notes"]),
                "called": entry["score"] >= called_min,
                "localized": localized(entry["stroke_regions_norm_xyxy"], panel["key_boxes"], shape, scoring["reading"]),
            }
        )
    reading = reading_gate(sorted(answers, key=lambda a: a["pair"]), scoring, seed=seed)
    table = _by_pair(panels, scores)
    false_calls = false_call_gate({pair: [row[role] for role in CONTROLS] for pair, row in table.items()}, scoring)
    return {
        "reading": reading,
        "false_calls": false_calls,
        "passes": reading["passes"] and false_calls["passes"],
        "reported_only": {"calls": call_test(table, called_min), "contrast": contrast_test(table)},
    }


# ------------------------------------------------------------------------------------------
# Made-up readers: what one image statistic alone would score
# ------------------------------------------------------------------------------------------


def nuisance_statistics(image: np.ndarray, tile_px: int) -> dict[str, float]:
    """Statistics of a panel that a reader could follow without reading anything.

    ``block_bright_std_32`` and ``third_abs_laplacian_moment`` are the two Codex used to tell
    controls from the panels they were made from.
    """
    values = image.astype(np.float64)
    down, across = np.abs(np.diff(values, axis=0)), np.abs(np.diff(values, axis=1))
    lines = np.arange(tile_px, image.shape[0], tile_px) - 1
    seams = (down[lines].mean() + across[:, lines].mean()) / 2 if lines.size else 0.0
    bright = image >= 128
    blocks = bright[: image.shape[0] // BLOCK_PX * BLOCK_PX, : image.shape[1] // BLOCK_PX * BLOCK_PX]
    blocks = blocks.reshape(blocks.shape[0] // BLOCK_PX, BLOCK_PX, blocks.shape[1] // BLOCK_PX, BLOCK_PX)
    laplacian = 4 * values[1:-1, 1:-1] - values[:-2, 1:-1] - values[2:, 1:-1] - values[1:-1, :-2] - values[1:-1, 2:]
    labelled, count = ndimage.label(bright, structure=np.ones((3, 3), dtype=bool))
    largest = int(np.bincount(labelled.ravel(), minlength=count + 1)[1:].max()) if count else 0
    return {
        "mean_gray": float(values.mean()),
        "bright_fraction": float(bright.mean()),
        # Sorted first, so two panels with the same blocks in another order give the same float.
        "block_bright_std_32": float(np.sort(blocks.mean(axis=(1, 3)), axis=None).std()),
        "third_abs_laplacian_moment": float(np.mean(np.abs(laplacian) ** 3)),
        "seam_energy": float(seams - (down.mean() + across.mean()) / 2),
        "largest_bright_component_px": float(largest),
        "bright_components": float(count),
    }


def quartile_scores(values: list[float]) -> list[int]:
    """Scores 0 to 3 by quartile of ``values``; equal values always get equal scores."""
    cuts = np.quantile(np.asarray(values, dtype=np.float64), (0.25, 0.5, 0.75))
    return [int(np.sum(value > cuts)) for value in values]


def _key_box_region(panel: dict[str, Any]) -> list[list[float]]:
    """Normalized boxes exactly on a panel's keyed letters: the best a made-up reader could draw."""
    height, width = panel["shape"]
    return [
        [max(c0 / width, 0.0), max(r0 / height, 0.0), min(c1 / width, 1.0), min(r1 / height, 1.0)]
        for r0, c0, r1, c1 in panel["key_boxes"]
    ] or [[0.0, 0.0, 1.0, 1.0]]


def made_up_entries(
    panels: list[dict[str, Any]], scores: dict[str, int], called_min: int, letters: str | dict[str, str]
) -> dict[str, dict[str, Any]]:
    """A verdict for a made-up reader: given scores, with ``letters`` written on every call.

    ``letters`` is one string for every panel, or a string per panel id. The made-up reader is
    handed boxes that sit exactly on the keyed letters, so localization never holds it back: only
    what it writes can.
    """
    entries = {}
    for panel in panels:
        score = scores[panel["panel_id"]]
        written = letters if isinstance(letters, str) else letters.get(panel["panel_id"], "")
        entries[panel["panel_id"]] = {
            "score": score,
            "stroke_regions_norm_xyxy": [] if score == 0 else _key_box_region(panel),
            "notes": f"READ: {written}" if score >= called_min else "",
        }
    return entries


def made_up_readers(panels: list[dict[str, Any]], scoring: dict[str, Any], seed: int) -> dict[str, Any]:
    """Readers that cannot read, played through the whole rule.

    * One per image statistic and direction, scoring every panel by the quartile of that
      statistic and writing the pack's most common keyed letters on whatever it calls.
    * Codex's scorer (1 on forward, 0 on controls), and two that call everything or nothing.
    * Two that call exactly the forward panels, as a reader would, and write letters without
      reading: the pack's likeliest letters at each window's own length, and the letters of
      another window of the same length class. Both know how much is written and what Greek
      looks like; neither knows which letters are where.
    """
    called_min, edges = int(scoring["called_score_min"]), scoring["reading"]["length_class_edges"]
    forward = sorted((panel for panel in panels if panel["role"] == FORWARD), key=lambda panel: panel["pair"])
    keys = Counter(panel["key"] for panel in forward)
    common = max(keys, key=lambda key: (keys[key], len(key), key)) if keys else ""
    letter_counts = Counter("".join(panel["key"] for panel in forward))
    likely = "".join(sorted(letter_counts, key=lambda letter: (-letter_counts[letter], letter)))
    elsewhere: dict[str, str] = {}
    for value in {length_class(panel["key"], edges) for panel in forward}:
        members = [panel for panel in forward if length_class(panel["key"], edges) == value]
        for index, panel in enumerate(members):  # the next window of the class; itself if it is alone
            elsewhere[panel["panel_id"]] = members[(index + 1) % len(members)]["key"]
    ids = [panel["panel_id"] for panel in panels]
    reads_forward = {panel["panel_id"]: 3 if panel["role"] == FORWARD else 0 for panel in panels}
    players: dict[str, tuple[dict[str, int], str | dict[str, str]]] = {
        "forward_1_controls_0": ({p["panel_id"]: int(p["role"] == FORWARD) for p in panels}, common),
        "calls_everything": (dict.fromkeys(ids, 3), common),
        "calls_nothing": (dict.fromkeys(ids, 0), common),
        "likely_letters_of_the_right_length": (
            reads_forward, {p["panel_id"]: (likely * len(p["key"]))[: len(p["key"])] for p in forward},
        ),
        "letters_of_another_window_of_that_length": (reads_forward, elsewhere),
    }
    for statistic in STATISTICS:
        values = [float(panel["statistics"][statistic]) for panel in panels]
        for direction, sign in (("higher_scores_higher", 1.0), ("lower_scores_higher", -1.0)):
            scores = dict(zip(ids, quartile_scores([sign * v for v in values]), strict=True))
            players[f"{statistic}:{direction}"] = (scores, common)
    table = {}
    for name, (scores, letters) in players.items():
        result = verdict_tests(panels, made_up_entries(panels, scores, called_min, letters), scoring, seed)
        table[name] = {
            "qualifies": result["passes"],
            "windows_read": result["reading"]["windows_read"],
            "glyphs_read": result["reading"]["glyphs_read"],
            "repairing_p": result["reading"]["repairing_p"],
            "windows_with_a_called_control": result["false_calls"]["windows_with_a_called_control"],
            "reported_only": {
                "calls_p": result["reported_only"]["calls"]["sign_test_p"],
                "contrast_p": result["reported_only"]["contrast"]["sign_test_p"],
            },
        }
    return {"letters_written_on_every_call": common, "likeliest_letters": likely, "readers": table}


def refuse_passable(table: dict[str, Any]) -> None:
    passing = sorted(name for name, row in table["readers"].items() if row["qualifies"])
    _require(
        not passing,
        "a reader that cannot read would qualify on this pack: " + ", ".join(passing) + ". The pack is not issued.",
    )


def power_table(scoring: dict[str, Any], windows: int, keys: list[str] | None = None) -> dict[str, Any]:
    """What a pack of ``windows`` windows can show: the false-call bound, and with the keys, how
    finely the re-pairing test can resolve if every window is read."""
    allowed = math.floor(float(scoring["false_calls"]["max_rate"]) * windows)
    table: dict[str, Any] = {
        "windows": windows,
        "windows_with_a_called_control_allowed": allowed,
        "false_call_rate_upper_95_with_none": rate_upper_95(0, windows),
        "false_call_rate_upper_95_with_one": rate_upper_95(1, windows),
    }
    if keys is not None:
        sizes = Counter(length_class(key, scoring["reading"]["length_class_edges"]) for key in keys)
        table["windows_by_key_length_class"] = [sizes[value] for value in sorted(sizes)]
        table["repairings_if_every_window_is_read"] = math.prod(math.factorial(size) for size in sizes.values())
    return table


# ------------------------------------------------------------------------------------------
# Assembly
# ------------------------------------------------------------------------------------------


def glyph_windows(
    groups: list[dict[str, Any]],
    shown: np.ndarray,
    *,
    panel_px: int,
    lattice_px: int,
    min_keyed_glyphs: int,
    min_shown_fraction: float,
    max_windows: int,
) -> list[dict[str, int]]:
    """Panel squares that frame whole keyed groups, chosen without looking at any render.

    Corners lie on the lattice. A square scores the certain letters of the groups wholly inside it
    minus those of the groups its border cuts, needs ``min_keyed_glyphs`` whole and must be shown
    over ``min_shown_fraction`` of its area. Squares are taken greedily by score and may not
    overlap one taken before. Among equal scores the square that best centres the letters it
    frames wins (then the smaller row, then column), so letters are not pushed against a border.
    """
    if min(shown.shape) < panel_px:
        return []
    rows = np.arange(0, shown.shape[0] - panel_px + 1, lattice_px)
    cols = np.arange(0, shown.shape[1] - panel_px + 1, lattice_px)
    integral = np.zeros((shown.shape[0] + 1, shown.shape[1] + 1), dtype=np.int64)
    integral[1:, 1:] = shown.astype(np.int64).cumsum(0).cumsum(1)
    top, left = rows[:, None], cols[None, :]
    shown_sums = (
        integral[top + panel_px, left + panel_px] - integral[top, left + panel_px]
        - integral[top + panel_px, left] + integral[top, left]
    )
    whole = np.zeros(shown_sums.shape, dtype=np.int64)
    touched = np.zeros(shown_sums.shape, dtype=np.int64)
    centre = np.zeros((2, *shown_sums.shape), dtype=np.float64)  # letter-weighted sum of group centres
    for group in groups:
        row0, col0, row1, col1 = group["box_px"]
        count = sum(group["certain"])
        inside_rows, inside_cols = (rows <= row0) & (rows + panel_px >= row1), (cols <= col0) & (cols + panel_px >= col1)
        touch_rows, touch_cols = (rows < row1) & (rows + panel_px > row0), (cols < col1) & (cols + panel_px > col0)
        whole[np.ix_(inside_rows, inside_cols)] += count
        touched[np.ix_(touch_rows, touch_cols)] += count
        centre[0][np.ix_(inside_rows, inside_cols)] += count * (row0 + row1) / 2
        centre[1][np.ix_(inside_rows, inside_cols)] += count * (col0 + col1) / 2
    score = 2 * whole - touched
    eligible = (whole >= min_keyed_glyphs) & (shown_sums >= min_shown_fraction * panel_px * panel_px)
    ranked = sorted(
        (
            -int(score[i, j]),
            round(float(np.hypot(
                rows[i] + panel_px / 2 - centre[0][i, j] / whole[i, j], cols[j] + panel_px / 2 - centre[1][i, j] / whole[i, j]
            ))),
            int(rows[i]), int(cols[j]), int(whole[i, j]), int(shown_sums[i, j]),
        )
        for i, j in zip(*np.nonzero(eligible), strict=True)
    )
    chosen: list[dict[str, int]] = []
    for _, _, row, col, glyphs, shown_px in ranked:
        if len(chosen) == max_windows:
            break
        if all(abs(row - w["row"]) >= panel_px or abs(col - w["col"]) >= panel_px for w in chosen):
            chosen.append({"row": row, "col": col, "keyed_glyphs": glyphs, "shown_px": shown_px})
    return chosen


def _windows(raster: dict[str, Any], rule: dict[str, Any]) -> list[dict[str, int]]:
    selection = rule["selection"]
    return glyph_windows(
        raster["glyphs"],
        raster["shown"],
        panel_px=int(rule["panel_px"]),
        lattice_px=int(selection["lattice_px"]),
        min_keyed_glyphs=int(selection["min_keyed_glyphs"]),
        min_shown_fraction=float(selection["min_shown_fraction"]),
        max_windows=int(selection["max_windows_per_source"]),
    )


def window_key(groups: list[dict[str, Any]], window: dict[str, int], panel_px: int) -> tuple[str, list[list[float]]]:
    """The certain keyed letters wholly inside a window, in reading order, and their boxes there."""
    row, col = window["row"], window["col"]
    inside = [
        g for g in groups
        if row <= g["box_px"][0] and g["box_px"][2] <= row + panel_px and col <= g["box_px"][1] and g["box_px"][3] <= col + panel_px
    ]
    ordered = reading_order(inside)
    boxes = [[g["box_px"][0] - row, g["box_px"][1] - col, g["box_px"][2] - row, g["box_px"][3] - col] for g in ordered]
    return "".join(certain_text(g) for g in ordered), boxes


def qualifying_windows(
    rule: dict[str, Any], issue: dict[str, Any], rasters: dict[str, dict[str, Any]]
) -> list[tuple[dict[str, Any], int, dict[str, int]]]:
    """``(source, index, window)`` for the windows that qualify readers.

    Each qualifying source offers its windows in rank order. Windows are then taken one per source
    in turn, in the order the issue lists its sources, until ``max_pairs`` are taken or none is
    left. Fewer than ``min_pairs`` is refused.
    """
    selection = rule["selection"]
    offers = [
        (source, _windows(rasters[source["name"]], rule)) for source in issue["sources"] if source["use"] == QUALIFYING
    ]
    chosen = []
    for turn in range(max((len(windows) for _, windows in offers), default=0)):
        for source, windows in offers:
            if turn < len(windows) and len(chosen) < int(selection["max_pairs"]):
                chosen.append((source, turn, windows[turn]))
    _require(
        len(chosen) >= int(selection["min_pairs"]),
        f"the sources give {len(chosen)} windows of keyed writing; the rule needs {selection['min_pairs']}",
    )
    return chosen


def _panel(source: dict[str, Any], role: str, pair: str, window: dict[str, int], image: np.ndarray, **more: Any) -> dict[str, Any]:
    return {
        "role": role,
        "source": source["name"],
        "scroll": source["scroll"],
        "seen_in_training": source["seen_in_training"],
        "pair": pair,
        "row": int(window["row"]),
        "col": int(window["col"]),
        "shape": [int(v) for v in image.shape],
        "image": image,
        **more,
    }


def _cut_any(raster: np.ndarray, row: int, col: int, side: int) -> np.ndarray:
    """A ``side`` square of ``raster`` whose corner may lie outside it; the outside is zero."""
    out = np.zeros((side, side), dtype=raster.dtype)
    top, left = max(row, 0), max(col, 0)
    part = raster[top : max(row + side, 0), left : max(col + side, 0)]
    out[top - row : top - row + part.shape[0], left - col : left - col + part.shape[1]] = part
    return out


def assemble(
    rule: dict[str, Any], issue: dict[str, Any], rasters: dict[str, dict[str, Any]], issue_digest: str
) -> dict[str, list[dict[str, Any]]]:
    """``{"review": [...], "context": [...]}``: every panel of the issue, without ids.

    Every reader gets the same panels. Review panels are ``panel_px`` squares; context panels are
    ``context.side_mm`` squares and travel in their own ZIP.
    """
    panel_px, display = int(rule["panel_px"]), rule["display"]
    scramble = rule["controls"]["scramble"]
    tile_px, min_tiles = int(scramble["tile_px"]), int(scramble["min_movable_tiles"])
    review: list[dict[str, Any]] = []
    for source, index, window in qualifying_windows(rule, issue, rasters):
        raster = rasters[source["name"]]
        row, col = window["row"], window["col"]
        pair = f"{source['name']}#{index}"
        shown = reader_pack.cut(raster["shown"], row, col, panel_px)
        images = quad_panels(
            reader_pack.cut(raster["renders"]["forward"], row, col, panel_px),
            reader_pack.cut(raster["renders"]["reversed"], row, col, panel_px),
            shown,
            display=display,
            tile_px=tile_px,
            min_tiles=min_tiles,
            seed=seed_of(issue_digest, pair, "controls"),
        )
        key, boxes = window_key(raster["glyphs"], window, panel_px)
        for role in QUAD:
            review.append(
                _panel(
                    source, role, pair, window, images[role],
                    key=key if role == FORWARD else "", key_boxes=boxes if role == FORWARD else [],
                    shown_fraction=round(float(shown.mean()), 4),
                )
            )
    context: list[dict[str, Any]] = []
    side = context_px(rule)
    for source in issue["sources"]:
        raster = rasters[source["name"]]
        if source["use"] == FITTED_SURFACE:
            for index, window in enumerate(_windows(raster, rule)):
                row, col = window["row"], window["col"]
                shown = reader_pack.cut(raster["shown"], row, col, panel_px)
                key, boxes = window_key(raster["glyphs"], window, panel_px)
                for role in (FITTED, FITTED_REVERSED):
                    gray = reader_pack.cut(raster["renders"][role], row, col, panel_px)
                    review.append(
                        _panel(
                            source, role, f"{source['name']}#{index}", window,
                            reader_pack.panel_image(gray, shown, display),
                            key=key if role == FITTED else "", key_boxes=boxes if role == FITTED else [],
                            shown_fraction=round(float(shown.mean()), 4),
                        )
                    )
        elif source["use"] == PROPOSALS:
            scale = float(source["pixel_size_um"]) / float(rule["pixel_size_um"])
            scale = 1.0 if abs(scale - 1.0) <= float(rule["scale_tolerance"]) else scale
            for index, centre in enumerate(source["windows"]):
                row = round(float(centre["centre_row"]) * scale - side / 2)
                col = round(float(centre["centre_col"]) * scale - side / 2)
                shown = _cut_any(raster["shown"], row, col, side)
                _require(bool(shown.any()), f"{source['name']}: window {index} shows nothing of the raster")
                for role in sorted(raster["renders"]):
                    gray = _cut_any(raster["renders"][role], row, col, side)
                    context.append(
                        _panel(
                            source, role, f"{source['name']}#{index}", {"row": row, "col": col},
                            reader_pack.panel_image(gray, shown, display),
                            key="", key_boxes=[], shown_fraction=round(float(shown.mean()), 4),
                        )
                    )
    for panel in review:
        panel["statistics"] = nuisance_statistics(panel["image"], tile_px)
    return {"review": review, "context": context}


# ------------------------------------------------------------------------------------------
# Canary: drawn letters any reader that can read gets right
# ------------------------------------------------------------------------------------------


def _canary_text(rng: np.random.Generator, panel_px: int) -> tuple[np.ndarray, str, list[list[float]]]:
    """Two lines of four drawn letters: the layer, the letters in reading order, a box per line."""
    names = sorted(_CANARY_GLYPHS)
    layer = Image.new("L", (panel_px, panel_px), 0)
    draw = ImageDraw.Draw(layer)
    height, width, stroke = 0.24 * panel_px, 0.15 * panel_px, max(2, round(0.036 * panel_px))
    letters, boxes = "", []
    for line in range(2):
        top = (0.14 + 0.44 * line + rng.uniform(-0.02, 0.02)) * panel_px
        lefts = []
        for slot in range(4):
            left = (0.07 + 0.225 * slot + rng.uniform(-0.01, 0.01)) * panel_px
            name = names[int(rng.integers(len(names)))]
            letters += name
            lefts.append(left)
            if name == "Ο":
                draw.ellipse([left, top + 0.2 * height, left + width, top + height], outline=255, width=stroke)
            for path in _CANARY_GLYPHS[name]:
                draw.line([(left + x * width, top + y * height) for x, y in path], fill=255, width=stroke, joint="curve")
        boxes.append([top - stroke, lefts[0] - stroke, top + height + stroke, lefts[-1] + width + stroke])
    return ndimage.gaussian_filter(np.asarray(layer, dtype=np.float64) / 255.0, panel_px / 130), letters, boxes


def canary_set(rule: dict[str, Any], issue_digest: str, slot: str) -> list[dict[str, Any]]:
    """One reader's own canary: drawn letters, the same panels shuffled, and blank-looking panels.

    A text panel and its shuffle hold the same gray values, and a text panel passes only when its
    letters are read, so a reader that follows brightness, or any other statistic, fails.
    """
    canary, panel_px, display = rule["canary"], int(rule["panel_px"]), rule["display"]
    scramble = rule["controls"]["scramble"]
    seed = seed_of(issue_digest, slot, "canary", int(canary["seed"]))
    rng = np.random.default_rng(seed)
    everywhere = np.ones((panel_px, panel_px), dtype=bool)
    grid = np.mgrid[0:panel_px, 0:panel_px]
    panels = []
    for index in range(int(canary["text_panels"]) + int(canary["blank_panels"])):
        fine = ndimage.gaussian_filter(rng.normal(size=(panel_px, panel_px)), panel_px / 170)
        coarse = ndimage.gaussian_filter(rng.normal(size=(panel_px, panel_px)), panel_px / 16)
        base = 0.25 + 0.035 * fine / fine.std() + 0.03 * coarse / coarse.std()
        letters, boxes = "", []
        if index < int(canary["text_panels"]):
            layer, letters, boxes = _canary_text(rng, panel_px)
            role, field = CANARY_TEXT, np.maximum(base, 0.92 * layer)
        else:
            blobs = np.zeros((panel_px, panel_px))
            for _ in range(14):
                centre, sigma = rng.uniform(0, panel_px, size=2), rng.uniform(0.012, 0.03) * panel_px
                distance = (grid[0] - centre[0]) ** 2 + (grid[1] - centre[1]) ** 2
                blobs = np.maximum(blobs, rng.uniform(0.2, 0.38) * np.exp(-distance / (2 * sigma * sigma)))
            role, field = CANARY_BLANK, base + blobs
        gray = np.rint(np.clip(field, 0.02, 1.0) * 255.0).astype(np.uint8)
        image = reader_pack.panel_image(gray, everywhere, display)
        panels.append({"role": role, "image": image, "key": letters, "key_boxes": boxes, "shape": [panel_px, panel_px]})
        if role == CANARY_TEXT:
            shuffled = scramble_tiles(
                image, everywhere, tile_px=int(scramble["tile_px"]), seed=seed_of(seed, index, "shuffle"),
                min_tiles=int(scramble["min_movable_tiles"]),
            )
            panels.append({"role": CANARY_SCRAMBLED, "image": shuffled, "key": "", "key_boxes": [], "shape": [panel_px, panel_px]})
    return panels


def grade_canary(panels: list[dict[str, Any]], verdict: dict[str, Any], rule_canary: dict[str, Any], scoring: dict[str, Any]) -> dict[str, Any]:
    """Passed when every drawn text is called and read, and no shuffled or blank panel is called."""
    called_min = int(scoring["called_score_min"])
    entries = {entry["panel_id"]: entry for entry in verdict["panels"]}
    wrong = []
    for panel in panels:
        entry = entries[panel["panel_id"]]
        called = entry["score"] >= called_min
        if panel["role"] != CANARY_TEXT:
            ok, read = not called, None
        else:
            read = letters_read(reading_of(entry["notes"]), panel["key"], scoring["reading"])
            ok = called and read >= int(rule_canary["min_glyphs_read"]) and localized(
                entry["stroke_regions_norm_xyxy"], panel["key_boxes"], tuple(panel["shape"]), scoring["reading"]
            )
        if not ok:
            wrong.append({"panel_id": panel["panel_id"], "role": panel["role"], "score": entry["score"], "letters_read": read})
    return {"panels": len(panels), "wrong": wrong, "passed": not wrong}


# ------------------------------------------------------------------------------------------
# Custody
# ------------------------------------------------------------------------------------------


def inside_git(path: Path) -> Path | None:
    """The work tree ``path`` lies in, if any (a checkout or a linked worktree)."""
    path = Path(path).resolve()
    for folder in (path, *path.parents):
        if (folder / ".git").exists():
            return folder
    return None


def refuse_inside_git(path: Path, what: str) -> None:
    found = inside_git(path)
    _require(
        found is None,
        f"{what} would be written to {path}, inside the repository at {found}. Nothing derived "
        "from a key goes into git before every reader has finished: write it under the data root.",
    )


def repo_custody_problems(folder: Path) -> list[str]:
    """Key-derived files committed under ``folder`` for an issue that is not closed.

    A key-derived file (a key, a scored result, a glyph key, any table of scores) may sit only in
    or under a folder that holds the issue's ``ISSUED.json`` and a ``CLOSED.json`` whose
    ``readers_finished`` names every reader of that issue.
    """
    folder = Path(folder).resolve()
    problems = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        derived = name in KEY_DERIVED_NAMES or "scores" in name or "glyph_key" in name or name.startswith("canary_key")
        if not derived:
            continue
        home = next((p for p in path.parents if (p / ISSUED_NAME).is_file() and (p == folder or folder in p.parents)), None)
        closed = home / CLOSED_NAME if home else None
        finished = set(load_json_strict(closed).get("readers_finished", [])) if closed and closed.is_file() else None
        readers = set(load_json_strict(home / ISSUED_NAME).get("readers", {})) if home else None
        if finished is None or finished != readers:
            problems.append(f"{path}: derived from a key, and its issue is not closed for every reader")
    return problems


# ------------------------------------------------------------------------------------------
# Issue
# ------------------------------------------------------------------------------------------


def _held(run_dir: Path, slot: str) -> Path:
    return run_dir / "held" / f"reader_{slot}"


def _reader_folder(run_dir: Path, slot: str) -> Path:
    return run_dir / "issue" / f"reader_{slot}"


def _keyed(panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(({k: v for k, v in p.items() if k != "image"} for p in panels), key=lambda entry: entry["panel_id"])


def issue_pack(
    loaded_rule: dict[str, Any],
    issue: dict[str, Any],
    rasters: dict[str, dict[str, Any]],
    run_dir: Path,
    *,
    run_id: str,
    new_id: Callable[[], str] = blind_review.new_panel_id,
) -> dict[str, Any]:
    """Write one reader folder per slot holding its canary alone, the held ZIPs and the sealed key.

    ``run_dir/issue/reader_<slot>/`` is what a reader starts with: its own canary ZIP and a brief
    naming its reader id. ``run_dir/held/reader_<slot>/`` holds the review ZIP (and the context ZIP
    if there is one) until :func:`release` hands them over. ``run_dir/sealed/key.json`` says what
    every panel is and is opened in full only by :func:`score_run`. Returns the public record.
    """
    rule, run_dir = loaded_rule["rule"], Path(run_dir)
    _require(loaded_rule["frozen"], "the rule is not frozen: a pack is issued only on a sealed rule")
    validate_issue(rule, issue)
    refuse_inside_git(run_dir, "an issued pack")
    _require(not run_dir.exists(), f"{run_dir} already exists: a pack is issued once")
    digest = issue_sha256(loaded_rule["sha256"], issue)
    binding = {"stage_id": rule["pack_id"], "freeze_digest": digest}
    panels = assemble(rule, issue, rasters, digest)
    bundle_rule, pack_um, scoring = rule["bundle"], float(rule["pixel_size_um"]), rule["scoring"]
    key: dict[str, Any] = {
        "format": KEY_FORMAT,
        "version": KEY_VERSION,
        "note": "Sealed. Opened in full only by the scorer, once every released reader has answered.",
        "pack_id": rule["pack_id"],
        "run_id": run_id,
        "rule_sha256": loaded_rule["sha256"],
        "issue_sha256": digest,
        "stage_binding_sha256": canonical_sha256(binding),
        "model": issue["model"],
        "scoring": scoring,
        "canary_rule": rule["canary"],
        "readers_rule": rule["readers"],
        "readers": {},
    }
    issued: dict[str, Any] = {
        "pack_id": rule["pack_id"],
        "run_id": run_id,
        "rule_sha256": loaded_rule["sha256"],
        "issue_sha256": digest,
        "model": issue["model"],
        "brief_sha256": _sha256(BRIEF.encode("utf-8")),
        "readers": {},
    }
    briefs: list[tuple[Path, str]] = []
    made_up = None
    for slot in issue["readers"]:
        reader_id = f"{slot}-{new_id()[:8]}"
        folder, held = _reader_folder(run_dir, slot), _held(run_dir, slot)
        canary = [{**panel, "panel_id": new_id()} for panel in canary_set(rule, digest, slot)]
        canary_zip = folder / f"{run_id}_part1.zip"
        canary_bundle = write_bundle(
            canary_zip, [(p["panel_id"], p["image"]) for p in canary], bundle_id=f"{run_id}_part1_{slot}",
            pixel_size_um=pack_um, binding=binding, compress_level=int(bundle_rule["review_png_compress_level"]),
        )
        _require(len(canary_bundle["png_lengths"]) == 1, "canary panels differ in file length")
        review = [{**panel, "panel_id": new_id()} for panel in panels["review"]]
        _require(len({p["panel_id"] for p in review}) == len(review), "panel ids collided")
        review_zip = held / f"{run_id}_part2.zip"
        review_bundle = write_bundle(
            review_zip, [(p["panel_id"], p["image"]) for p in review], bundle_id=f"{run_id}_part2_{slot}",
            pixel_size_um=pack_um, binding=binding, compress_level=int(bundle_rule["review_png_compress_level"]),
        )
        _require(len(review_bundle["png_lengths"]) == 1, "review panels differ in file length")
        for panel in review:
            panel["statistics"] = {**panel["statistics"], "png_bytes": float(review_bundle["png_lengths"][0])}
        for pair in _by_pair(review, {p["panel_id"]: 0 for p in review}):
            quad = {p["role"]: p["statistics"] for p in review if p["pair"] == pair and p["role"] in QUAD}
            for statistic in BRIGHTNESS_STATISTICS:  # one gray histogram, one file length
                _require(
                    len({quad[role][statistic] for role in QUAD}) == 1,
                    f"{pair}: {statistic} differs between the four panels of one window",
                )
            for intact, shuffled in ((FORWARD, FORWARD_SCRAMBLED), (REVERSED, REVERSED_SCRAMBLED)):
                _require(  # the shuffle moves whole 32-pixel blocks, so Codex's block statistic ties
                    quad[intact]["block_bright_std_32"] == quad[shuffled]["block_bright_std_32"],
                    f"{pair}: the shuffle changed the 32-pixel block statistic of {intact}",
                )
        table = made_up_readers(review, scoring, seed_of(digest, "made-up readers"))
        refuse_passable(table)
        made_up = made_up or table
        record: dict[str, Any] = {
            "reader_id": reader_id,
            "canary": {"zip": canary_zip.name, "bundle_sha256": canary_bundle["sha256"], "panels": _keyed(canary)},
            "review": {"zip": review_zip.name, "bundle_sha256": review_bundle["sha256"], "panels": _keyed(review)},
            "context": None,
        }
        public = {
            "reader_id": reader_id,
            "canary_zip": canary_zip.name,
            "canary_sha256": canary_bundle["sha256"],
            "review_zip": review_zip.name,
            "review_sha256": review_bundle["sha256"],
            "review_panels": len(review),
            "context_zip": None,
            "context_sha256": None,
        }
        if panels["context"]:
            context = [{**panel, "panel_id": new_id()} for panel in panels["context"]]
            context_zip = held / f"{run_id}_part3.zip"
            context_bundle = write_bundle(
                context_zip, [(p["panel_id"], p["image"]) for p in context], bundle_id=f"{run_id}_part3_{slot}",
                pixel_size_um=pack_um, binding=binding, compress_level=int(bundle_rule["context_png_compress_level"]),
            )
            record["context"] = {"zip": context_zip.name, "bundle_sha256": context_bundle["sha256"], "panels": _keyed(context)}
            public.update(context_zip=context_zip.name, context_sha256=context_bundle["sha256"], context_panels=len(context))
        briefs.append(
            (
                folder / "READER_BRIEF.txt",
                BRIEF.format(reader_id=reader_id, canary_zip=canary_zip.name, canary_verdict=canary_zip.with_suffix(".json").name),
            )
        )
        key["readers"][slot] = record
        issued["readers"][slot] = public
    for path, text in briefs:
        path.write_text(text, encoding="utf-8", newline="\n")
    key["made_up_readers"] = made_up
    forward_keys = [panel["key"] for panel in panels["review"] if panel["role"] == FORWARD]
    key["power"] = power_table(scoring, len(forward_keys), forward_keys)
    sealed = run_dir / "sealed"
    sealed.mkdir(parents=True)
    (sealed / KEY_NAME).write_text(json.dumps(key, indent=1, sort_keys=True, allow_nan=False), encoding="utf-8")
    issued["key_sha256"] = sha256_file(sealed / KEY_NAME)
    # Whether a made-up reader qualifies names no panel, so it is public: it is the pack's own check.
    issued["made_up_readers_qualifying"] = sorted(name for name, row in (made_up or {"readers": {}})["readers"].items() if row["qualifies"])
    issued["made_up_readers_played"] = len((made_up or {"readers": {}})["readers"])
    (run_dir / ISSUED_NAME).write_text(json.dumps(issued, indent=1, sort_keys=True), encoding="utf-8")
    return issued


# ------------------------------------------------------------------------------------------
# Release: the canary is answered first, and binds the reader to what follows
# ------------------------------------------------------------------------------------------


def _issued(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / ISSUED_NAME
    _require(path.is_file(), f"{run_dir} is not an issued pack (no {ISSUED_NAME})")
    return load_json_strict(path)


def checked_verdict(bundle_path: Path, raw: bytes, reader_id: str) -> dict[str, Any]:
    """A complete, well-formed verdict on ``bundle_path`` returned under the issued reader id."""
    try:
        bundle = blind_review.read_bundle(bundle_path)
    except blind_review.VerdictError as error:
        raise PackError("; ".join(error.problems)) from error
    try:
        verdict = stage1.parse_json_bytes(raw)
    except ValueError as error:
        raise PackError(f"invalid verdict JSON: {error}") from error
    problems = blind_review.check_verdict(verdict, bundle)
    _require(not problems, "; ".join(problems))
    _require(
        verdict["reviewer"] == reader_id,
        f"the verdict's reviewer is {verdict['reviewer']!r}; this reader was issued the id {reader_id!r}",
    )
    return verdict


def _key(run_dir: Path, issued: dict[str, Any]) -> dict[str, Any]:
    path = Path(run_dir) / "sealed" / KEY_NAME
    _require(sha256_file(path) == issued["key_sha256"], f"{path} is not the issued key")
    key = load_json_strict(path)
    _require(key.get("format") == KEY_FORMAT and key.get("version") == KEY_VERSION, "not a reader pack v2 key")
    return key


def release(run_dir: Path, slot: str, canary_verdict: Path, *, family: str) -> dict[str, Any]:
    """Record one reader's canary answer and, if it passed, hand over what was held back.

    The answer is recorded once: a slot whose canary failed stays closed. A verdict that does not
    validate, or that was not returned under the issued reader id, is refused and records nothing,
    so a reader can correct a malformed file. The family named here is the one the reader counts
    as when the pack asks for two model families; it cannot be changed afterwards.

    Grading the canary reads only that canary's own panels out of the key. No review panel's class
    is read or printed before :func:`score_run`.
    """
    run_dir = Path(run_dir)
    issued = _issued(run_dir)
    _require(slot in issued["readers"], f"no reader slot {slot!r} in this pack: {sorted(issued['readers'])}")
    _require(bool(_normalized(family)), "name the model family of this reader session")
    public = issued["readers"][slot]
    folder, session_path = _reader_folder(run_dir, slot), run_dir / "sessions" / f"{slot}.json"
    _require(not session_path.exists(), f"reader {slot} has already answered its canary: {session_path}")
    canary_zip = folder / public["canary_zip"]
    _require(sha256_file(canary_zip) == public["canary_sha256"], f"{canary_zip} is not the issued canary")
    raw = Path(canary_verdict).read_bytes()
    verdict = checked_verdict(canary_zip, raw, public["reader_id"])
    key = _key(run_dir, issued)
    grade = grade_canary(key["readers"][slot]["canary"]["panels"], verdict, key["canary_rule"], key["scoring"])
    session = {
        "slot": slot,
        "reader_id": public["reader_id"],
        "family": _normalized(family),
        "canary_sha256": public["canary_sha256"],
        "canary_verdict_sha256": _sha256(raw),
        "canary": grade,
        "released": [],
        "recorded_utc": datetime.now(UTC).isoformat(),
    }
    if grade["passed"]:
        for name, pinned_as in ((public["review_zip"], "review_sha256"), (public["context_zip"], "context_sha256")):
            if name is None:
                continue
            held = _held(run_dir, slot) / name
            _require(sha256_file(held) == public[pinned_as], f"{held} is not the issued ZIP")
            shutil.copyfile(held, folder / name)
            session["released"].append(name)
    session_path.parent.mkdir(parents=True, exist_ok=True)
    (session_path.parent / f"{slot}_canary_verdict.json").write_bytes(raw)
    with session_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(session, indent=1, sort_keys=True))
    return session


# ------------------------------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------------------------------


def _by_role(panels: list[dict[str, Any]], scores: dict[str, int], called_min: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for panel in panels:
        row = out.setdefault(panel["role"], {"panels": 0, "scores": {str(s): 0 for s in blind_review.SCORES}, "called": 0})
        row["panels"] += 1
        row["scores"][str(scores[panel["panel_id"]])] += 1
        row["called"] += scores[panel["panel_id"]] >= called_min
    return {role: out[role] for role in sorted(out)}


def score_reader(record: dict[str, Any], verdict: dict[str, Any], context_verdict: dict[str, Any] | None, key: dict[str, Any], seed: int) -> dict[str, Any]:
    """One released reader's review (and context) verdict against the key."""
    scoring, called_min = key["scoring"], int(key["scoring"]["called_score_min"])
    panels = record["review"]["panels"]
    entries = {entry["panel_id"]: entry for entry in verdict["panels"]}
    scores = {panel_id: entry["score"] for panel_id, entry in entries.items()}
    result = verdict_tests(panels, entries, scoring, seed)
    by_scroll: dict[str, Any] = {}
    for panel in panels:
        if panel["role"] != FORWARD:
            continue
        row = by_scroll.setdefault(
            panel["scroll"],
            {"seen_in_training": panel["seen_in_training"], "forward_panels": 0, "called": 0, "keyed_glyphs": 0, "glyphs_read": 0},
        )
        entry = entries[panel["panel_id"]]
        row["forward_panels"] += 1
        row["keyed_glyphs"] += len(panel["key"])
        if entry["score"] >= called_min:
            row["called"] += 1
            if localized(entry["stroke_regions_norm_xyxy"], panel["key_boxes"], tuple(panel["shape"]), scoring["reading"]):
                row["glyphs_read"] += letters_read(reading_of(entry["notes"]), panel["key"], scoring["reading"])
    fitted = []
    for panel in panels:
        if panel["role"] not in (FITTED, FITTED_REVERSED):
            continue
        entry = entries[panel["panel_id"]]
        row = {"pair": panel["pair"], "role": panel["role"], "score": entry["score"]}
        if panel["role"] == FITTED:
            row["keyed_glyphs"] = len(panel["key"])
            row["glyphs_read"] = (
                letters_read(reading_of(entry["notes"]), panel["key"], scoring["reading"]) if entry["score"] >= called_min else 0
            )
        fitted.append(row)
    out = {
        "panels": len(panels),
        "by_role": _by_role(panels, scores, called_min),
        "reading": result["reading"],
        "false_calls": result["false_calls"],
        "passes_reading_and_false_calls": result["passes"],
        "reported_only": result["reported_only"],
        "forward_by_scroll": {scroll: by_scroll[scroll] for scroll in sorted(by_scroll)},
        "fitted_surface": sorted(fitted, key=lambda row: (row["pair"], row["role"])),
        "context": None,
    }
    if record["context"] is not None:
        context_scores = {entry["panel_id"]: entry["score"] for entry in (context_verdict or {"panels": []})["panels"]}
        out["context"] = {
            "panels": len(record["context"]["panels"]),
            "by_role": _by_role(record["context"]["panels"], context_scores, called_min),
            "called": sorted(
                (
                    {"pair": p["pair"], "role": p["role"], "score": context_scores[p["panel_id"]]}
                    for p in record["context"]["panels"]
                    if context_scores[p["panel_id"]] >= called_min
                ),
                key=lambda row: (row["pair"], row["role"]),
            ),
        }
    return out


def score_run(run_dir: Path, verdicts: dict[str, Path], context_verdicts: dict[str, Path] | None = None) -> dict[str, Any]:
    """Open the key and score the pack. Refused until every released reader has answered.

    A reader whose canary failed was never given the review ZIP; it is reported and not qualified.
    Every verdict must validate against the ZIP that was issued to its slot and carry that slot's
    reader id, the same id its recorded canary answer carried.
    """
    run_dir, context_verdicts = Path(run_dir), dict(context_verdicts or {})
    issued = _issued(run_dir)
    sessions = {}
    for slot in issued["readers"]:
        path = run_dir / "sessions" / f"{slot}.json"
        _require(path.is_file(), f"reader {slot} has not answered its canary; the key stays sealed")
        sessions[slot] = load_json_strict(path)
    released = sorted(slot for slot, session in sessions.items() if session["canary"]["passed"])
    _require(
        set(verdicts) == set(released),
        f"one review verdict per released reader is required: released {released}, given {sorted(verdicts)}",
    )
    checked: dict[str, tuple[dict[str, Any], dict[str, Any] | None, dict[str, str]]] = {}
    for slot in released:
        public, session = issued["readers"][slot], sessions[slot]
        stored = run_dir / "sessions" / f"{slot}_canary_verdict.json"
        _require(
            _sha256(stored.read_bytes()) == session["canary_verdict_sha256"],
            f"{stored} is not the canary answer recorded for reader {slot}",
        )
        review_zip = _held(run_dir, slot) / public["review_zip"]
        _require(sha256_file(review_zip) == public["review_sha256"], f"{review_zip} is not the issued ZIP")
        raw = Path(verdicts[slot]).read_bytes()
        hashes = {"canary": session["canary_verdict_sha256"], "review": _sha256(raw)}
        review = checked_verdict(review_zip, raw, public["reader_id"])
        context = None
        if public["context_zip"] is not None:
            _require(slot in context_verdicts, f"reader {slot}: the context ZIP has no verdict")
            context_zip = _held(run_dir, slot) / public["context_zip"]
            _require(sha256_file(context_zip) == public["context_sha256"], f"{context_zip} is not the issued ZIP")
            context_raw = Path(context_verdicts[slot]).read_bytes()
            context = checked_verdict(context_zip, context_raw, public["reader_id"])
            hashes["context"] = _sha256(context_raw)
        checked[slot] = (review, context, hashes)
    # Every response is in and bound to its reader. Only now is the key read in full.
    key = _key(run_dir, issued)
    readers: dict[str, Any] = {}
    for slot in sorted(issued["readers"]):
        session = sessions[slot]
        row: dict[str, Any] = {
            "reader_id": session["reader_id"],
            "family": session["family"],
            "canary": session["canary"],
            "released": bool(session["released"]),
        }
        if slot in checked:
            review, context, hashes = checked[slot]
            row.update(score_reader(key["readers"][slot], review, context, key, seed_of(key["issue_sha256"], slot, "pairing")))
            row["responses_sha256"] = hashes
        row["qualified"] = bool(session["canary"]["passed"] and row.get("passes_reading_and_false_calls"))
        readers[slot] = row
    qualified = sorted(slot for slot, row in readers.items() if row["qualified"])
    families = sorted({readers[slot]["family"] for slot in qualified})
    need = key["readers_rule"]
    return {
        "pack_id": key["pack_id"],
        "run_id": key["run_id"],
        "rule_sha256": key["rule_sha256"],
        "issue_sha256": key["issue_sha256"],
        "model": key["model"],
        "standing": "Exploratory. It qualifies readers and the pack format and decides nothing about prizes.",
        "called_score_min": int(key["scoring"]["called_score_min"]),
        "readers": readers,
        "qualified": qualified,
        "qualified_families": families,
        "format_qualified": len(qualified) >= int(need["min_qualified"]) and len(families) >= int(need["min_families"]),
        "made_up_readers": key["made_up_readers"],
        "power": key["power"],
        "what_qualification_shows": (
            "A qualified reader named keyed letters on detector renders of known writing, in the "
            "right windows, while calling at most the allowed share of panels with nothing written."
        ),
        "what_it_does_not_show": (
            "That the reader would read a fainter render of a scroll the detector never saw, or that "
            "a panel it calls on an unread scroll holds writing. Read the per-scroll rows: letters "
            "read on a scroll the detector trained on say less than letters read on one it did not."
        ),
        "readers_finished": sorted(issued["readers"]),
    }


def write_scored(run_dir: Path, scored: dict[str, Any], out: Path | None = None) -> Path:
    """Write the scored result once, under the data root, and close the issue beside it."""
    out = Path(out) if out else Path(run_dir) / SCORED_NAME
    refuse_inside_git(out, "a scored key")
    _require(not out.exists(), f"{out} already exists: a pack is scored once")
    out.write_text(json.dumps(scored, indent=1, sort_keys=True), encoding="utf-8")
    closed = {"run_id": scored["run_id"], "readers_finished": scored["readers_finished"], "scored_sha256": sha256_file(out)}
    (out.parent / CLOSED_NAME).write_text(json.dumps(closed, indent=1, sort_keys=True), encoding="utf-8")
    return out
