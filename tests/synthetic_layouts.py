"""Synthetic ink layouts, honest readers, perturbations and blind box nulls for the v5 reader rule.

The v5 localization rule was chosen on these families before it was measured on any w040 label:
line layouts (perfectly periodic, irregular, extreme density), scattered letters, a text column
beside a margin, labels that cover only part of a tile, and blotchy air-gap masks; supervision
as tight or wide bands around the ink, full supervision, or ink of which a quarter is never
labelled. Honest readers box what a perfect model shows, from stroke blocks to whole lines, and
are perturbed by slack, two-decimal rounding, fattened output, blur and jitter. Blind readers
draw boxes without knowing where the writing is. Nothing here reads real data.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

P = 1024


# ---------------------------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------------------------


def _segment(canvas, p0, p1, half):
    (y0, x0), (y1, x1) = p0, p1
    ylo, yhi = int(max(min(y0, y1) - half - 1, 0)), int(min(max(y0, y1) + half + 2, canvas.shape[0]))
    xlo, xhi = int(max(min(x0, x1) - half - 1, 0)), int(min(max(x0, x1) + half + 2, canvas.shape[1]))
    if ylo >= yhi or xlo >= xhi:
        return
    yy, xx = np.mgrid[ylo:yhi, xlo:xhi].astype(np.float64)
    dy, dx = y1 - y0, x1 - x0
    length2 = dy * dy + dx * dx
    t = np.clip(((yy - y0) * dy + (xx - x0) * dx) / length2, 0, 1) if length2 > 0 else 0.0
    d2 = (yy - (y0 + t * dy)) ** 2 + (xx - (x0 + t * dx)) ** 2
    canvas[ylo:yhi, xlo:xhi] |= d2 <= half * half


def _arc(canvas, centre, radius, a0, a1, half):
    cy, cx = centre
    ylo, yhi = int(max(cy - radius - half - 1, 0)), int(min(cy + radius + half + 2, canvas.shape[0]))
    xlo, xhi = int(max(cx - radius - half - 1, 0)), int(min(cx + radius + half + 2, canvas.shape[1]))
    if ylo >= yhi or xlo >= xhi:
        return
    yy, xx = np.mgrid[ylo:yhi, xlo:xhi].astype(np.float64)
    r = np.hypot(yy - cy, xx - cx)
    ang = np.mod(np.arctan2(yy - cy, xx - cx) - a0, 2 * math.pi)
    canvas[ylo:yhi, xlo:xhi] |= (np.abs(r - radius) <= half) & (ang <= np.mod(a1 - a0, 2 * math.pi) + 1e-9)


def _letter(canvas, rng, top, left, h, w, sw):
    half = sw / 2
    kind = rng.integers(0, 4)
    pts = lambda: (top + rng.uniform(0, h), left + rng.uniform(0, w))
    if kind == 0:  # O-like
        _arc(canvas, (top + h / 2, left + w / 2), min(h, w) / 2 - half, 0, 2 * math.pi - 1e-3, half)
    elif kind == 1:  # A / Lambda
        _segment(canvas, (top + h, left), (top, left + w / 2), half)
        _segment(canvas, (top, left + w / 2), (top + h, left + w), half)
        if rng.random() < 0.6:
            _segment(canvas, (top + 0.6 * h, left + 0.25 * w), (top + 0.6 * h, left + 0.75 * w), half)
    elif kind == 2:  # vertical + bars (T, E, Pi)
        _segment(canvas, (top, left + w * rng.uniform(0.1, 0.9)), (top + h, left + w * rng.uniform(0.1, 0.9)), half)
        for _ in range(rng.integers(1, 3)):
            y = top + h * rng.choice([0.05, 0.5, 0.95])
            _segment(canvas, (y, left), (y, left + w), half)
    else:  # random two or three strokes
        for _ in range(rng.integers(2, 4)):
            _segment(canvas, pts(), pts(), half)


def text_lines(rng, *, h, sw, spacing, x_range, periodic=False, ragged=True, words=True, phase=None,
               wobble=0.0, canvas_px=P):
    """Lines of letters of height h; spacing is the line pitch in letter heights."""
    big = np.zeros((canvas_px + 2 * h, canvas_px + 2 * h), dtype=bool)  # margin so lines can be cut
    pitch = spacing * h
    y = (rng.uniform(0, pitch) if phase is None else phase) - pitch
    while y < canvas_px + h:
        y_line = y + (0 if periodic else rng.normal(0, 0.08 * pitch))
        x0, x1 = x_range
        if ragged and not periodic:
            x0 += rng.uniform(0, 0.15)
            x1 -= rng.uniform(0, 0.25)
        x = x0 * canvas_px if x0 > 0 else -rng.uniform(0, h)
        end = x1 * canvas_px if x1 < 1 else canvas_px + h
        count = 0
        while x < end:
            w = h * (0.7 if periodic else rng.uniform(0.5, 0.9))
            top = y_line + (0 if periodic else rng.normal(0, wobble * h))
            _letter(big, rng, top + h, x + h, h, w, sw)
            x += w + h * (0.18 if periodic else rng.uniform(0.1, 0.3))
            count += 1
            if words and not periodic and count >= rng.integers(3, 8):
                x += h * rng.uniform(0.4, 0.9)
                count = 0
        y += pitch
    return big[h : h + canvas_px, h : h + canvas_px]


def scattered(rng, *, h, sw, n):
    canvas = np.zeros((P, P), dtype=bool)
    for _ in range(n):
        w = h * rng.uniform(0.5, 0.9)
        _letter(canvas, rng, rng.uniform(-0.3 * h, P - 0.7 * h), rng.uniform(-0.3 * w, P - 0.7 * w), h, w, sw)
    return canvas


def blotchy(rng, fraction, scale):
    noise = ndimage.gaussian_filter(rng.standard_normal((P, P)), scale, mode="wrap")
    return noise >= np.quantile(noise, 1 - fraction)


def layout(family, rng):
    """(ink, shown, region) where region marks where labels may exist (crop-like support)."""
    h = int(rng.choice([70, 110, 160, 230]))
    sw = int(np.clip(h * rng.uniform(0.1, 0.18), 6, 40))
    shown = np.ones((P, P), dtype=bool)
    region = np.ones((P, P), dtype=bool)
    if family == "dense_periodic":
        ink = text_lines(rng, h=h, sw=sw, spacing=rng.uniform(1.5, 2.2), x_range=(0, 1), periodic=True, ragged=False,
                         words=False)
    elif family == "dense_irregular":
        ink = text_lines(rng, h=h, sw=sw, spacing=rng.uniform(1.5, 2.2), x_range=(0, 1), wobble=0.05)
    elif family == "extreme_dense":
        ink = text_lines(rng, h=h, sw=sw, spacing=rng.uniform(1.2, 1.45), x_range=(0, 1), wobble=0.05)
    elif family == "sparse":
        ink = scattered(rng, h=h, sw=sw, n=int(rng.integers(3, 9)))
    elif family == "column_edge":
        start = rng.uniform(0.25, 0.6)
        left = rng.random() < 0.5
        ink = text_lines(rng, h=h, sw=sw, spacing=rng.uniform(1.5, 2.2), x_range=(0, start) if left else (1 - start, 1))
    elif family == "partial_labels":  # labels only inside a crop-like sub-rectangle (fitted tile at a crop edge)
        ink = text_lines(rng, h=h, sw=sw, spacing=rng.uniform(1.5, 2.2), x_range=(0, 1), wobble=0.05)
        cut = int(rng.uniform(0.3, 0.7) * P)
        region[:] = False
        axis = rng.integers(0, 4)
        if axis == 0:
            region[:, :cut] = True
        elif axis == 1:
            region[:, cut:] = True
        elif axis == 2:
            region[:cut] = True
        else:
            region[cut:] = True
    elif family == "masked":
        ink = text_lines(rng, h=h, sw=sw, spacing=rng.uniform(1.5, 2.2), x_range=(0, 1), wobble=0.05)
        shown = blotchy(rng, rng.choice([0.25, 0.45, 0.7]), rng.choice([32, 96]))
    else:
        raise ValueError(family)
    return ink, shown, region, {"h": h, "sw": sw}


def labelled_ink(kind, ink, rng):
    """The ink labels: complete, or (``incomplete``) with a quarter of the ink components never labelled."""
    if kind != "incomplete":
        return ink.copy()
    lab, n = ndimage.label(ink)
    drop = rng.random(n + 1) < 0.25
    drop[0] = False
    return ink & ~drop[lab]


def supervision(kind, ink, region, rng, h):
    if kind == "incomplete":
        kind = "band16"
    if kind.startswith("band"):
        b = int(kind[4:])
        sup = ndimage.binary_dilation(ink, structure=np.ones((3, 3), bool), iterations=b) if b else ink.copy()
    elif kind == "lineblock":  # boxes around each text line, padded, like labelled line regions
        closed = ndimage.binary_closing(ink, structure=np.ones((9, 129), bool)) | ink
        lab, _ = ndimage.label(closed)
        sup = np.zeros_like(ink)
        pad = int(0.25 * h)
        for sl in ndimage.find_objects(lab):
            if sl is not None:
                sup[max(sl[0].start - pad, 0): sl[0].stop + pad, max(sl[1].start - pad, 0): sl[1].stop + pad] = True
    elif kind == "full":
        sup = np.ones_like(ink)
    else:
        raise ValueError(kind)
    return sup & region


# ---------------------------------------------------------------------------------------------
# Honest readers (as tests/test_localization_w040.py) and perturbations
# ---------------------------------------------------------------------------------------------


def _closing(mask, height, width):
    image = mask.astype(np.uint8)
    grown = ndimage.maximum_filter(image, size=(height, width), mode="constant", cval=0)
    return ndimage.minimum_filter(grown, size=(height, width), mode="constant", cval=1).astype(bool) | mask


def _component_boxes(mask, min_px=64):
    labels, _ = ndimage.label(mask)
    h, w = mask.shape
    out = []
    for index, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is not None and (labels[sl] == index).sum() >= min_px:
            out.append([sl[1].start / w, sl[0].start / h, sl[1].stop / w, sl[0].stop / h])
    return out


def _stroke_boxes(visible, size, min_px=64):
    h, w = visible.shape
    out = []
    for y in range(0, h, size):
        for x in range(0, w, size):
            block = visible[y : y + size, x : x + size]
            if block.sum() >= min_px:
                ys, xs = np.nonzero(block)
                out.append([(x + xs.min()) / w, (y + ys.min()) / h, (x + xs.max() + 1) / w, (y + ys.max() + 1) / h])
    return out


def honest_boxes(visible):
    out = {f"stroke{s}": _stroke_boxes(visible, s) for s in (128, 192, 256, 512)}
    out["regions"] = [box for box in _component_boxes(_closing(visible, 9, 9)) if box]
    out["lines"] = _component_boxes(_closing(visible, 9, 129))
    return out


def clip_box(b, W=P):
    x0, y0, x1, y1 = (min(max(v, 0.0), 1.0) for v in b)
    if x1 <= x0:
        x1 = min(1.0, x0 + 1 / W)
        x0 = x1 - 1 / W
    if y1 <= y0:
        y1 = min(1.0, y0 + 1 / W)
        y0 = y1 - 1 / W
    return [x0, y0, x1, y1]


def pad(bs, px, W=P):
    d = px / W
    return [clip_box([a - d, b - d, c + d, e + d]) for a, b, c, e in bs]


def rnd(bs, outward=False, decimals=2):
    q = 10 ** decimals
    if outward:
        return [clip_box([math.floor(a * q) / q, math.floor(b * q) / q, math.ceil(c * q) / q, math.ceil(e * q) / q])
                for a, b, c, e in bs]
    return [clip_box([round(v * q) / q for v in bb]) for bb in bs]


def jit(bs, s, rng):
    return [clip_box((np.asarray(bb) + rng.normal(0, s, 4)).tolist()) for bb in bs]


def dilate(visible, px):
    return ndimage.maximum_filter(visible.astype(np.uint8), size=2 * px + 1).astype(bool)


def blur_threshold(visible, px):
    return ndimage.gaussian_filter(visible.astype(np.float64), px) >= 0.5


FAMILIES = ("stroke128", "stroke192", "stroke256", "stroke512", "regions", "lines")


def honest_conditions(visible, shown, rng):
    """{condition: {family: boxes or [boxes, ...draws]}} for one panel."""
    base = honest_boxes(visible)
    d2 = honest_boxes(dilate(visible, 2) & shown)
    d4 = honest_boxes(dilate(visible, 4) & shown)
    bl = honest_boxes(blur_threshold(visible, 3) & shown)
    out = {
        "baseline": {f: [base[f]] for f in FAMILIES},
        "pad2": {f: [pad(base[f], 2)] for f in FAMILIES},
        "pad4": {f: [pad(base[f], 4)] for f in FAMILIES},
        "pad8": {f: [pad(base[f], 8)] for f in FAMILIES},
        "round2": {f: [rnd(base[f])] for f in FAMILIES},
        "round2_out": {f: [rnd(base[f], True)] for f in FAMILIES},
        "dilate2": {f: [d2[f]] for f in FAMILIES},
        "dilate4": {f: [d4[f]] for f in FAMILIES},
        "blur3": {f: [bl[f]] for f in FAMILIES},
        "dil4+pad4+round2": {f: [rnd(pad(d4[f], 4))] for f in FAMILIES},
    }
    for s in (0.005, 0.01):
        out[f"jitter{s}"] = {f: [jit(base[f], s, rng) for _ in range(3)] for f in FAMILIES}
    return out


# ---------------------------------------------------------------------------------------------
# Blind nulls: fixed placements (shared by every panel) and per-panel random draws
# ---------------------------------------------------------------------------------------------


def fixed_nulls():
    halves = [[0, 0, 1, 0.5], [0, 0.5, 1, 1], [0, 0, 0.5, 1], [0.5, 0, 1, 1]]
    out = {
        "full_frame": [[[0.0, 0.0, 1.0, 1.0]]],
        "fixed_halves": [[b] for b in halves],
        "checkerboard": [[[j / 8, i / 8, (j + 1) / 8, (i + 1) / 8] for i in range(8) for j in range(8) if (i + j) % 2 == 0]],
        "quarter_stripes": [[[0, (i + 0.375) / 16, 1, (i + 0.625) / 16] for i in range(16)]],
        "central": [[[0.25, 0.25, 0.75, 0.75]]],
        "quadrants": [[[x, y, x + 0.5, y + 0.5]] for x in (0, 0.5) for y in (0, 0.5)],
        "insets": [[[x, y, x + 0.5, y + 0.5]] for x in (0.125, 0.375) for y in (0.125, 0.375)],
        "small_insets": [[[x, y, x + 0.375, y + 0.375]] for x in (1 / 16, 9 / 16) for y in (1 / 16, 9 / 16)],
    }
    stripes, vstripes, grids = [], [], []
    for hh in (16, 32, 48, 64, 96, 128):
        for period in (64, 96, 128, 160, 192, 256, 384):
            if hh / period > 0.5:
                continue
            for phase in range(0, period, max(8, period // 8)):
                bs, yy = [], phase
                while yy < P:
                    bs.append([0.0, yy / P, 1.0, min(yy + hh, P) / P])
                    yy += period
                stripes.append(bs)
                if hh in (32, 64) and period in (128, 256):
                    vstripes.append([[b[1], b[0], b[3], b[2]] for b in bs])
    for cell in (32, 64, 128):
        for period in (2 * cell, 3 * cell, 4 * cell):
            for phase in range(0, period, cell // 2):
                bs = []
                for y in range(phase, P, period):
                    for x in range(phase, P, period):
                        bs.append(clip_box([x / P, y / P, (x + cell) / P, (y + cell) / P]))
                grids.append(bs)
    out["stripes"], out["vstripes"], out["grids"] = stripes, vstripes, grids
    return out


def random_nulls(rng, draws):
    out = []
    for _ in range(draws):
        sets = []
        for _ in range(int(rng.integers(1, 7))):
            bw, bh = rng.uniform(0.04, 0.45), rng.uniform(0.04, 0.45)
            x0, y0 = rng.uniform(0, 1 - bw), rng.uniform(0, 1 - bh)
            sets.append([x0, y0, x0 + bw, y0 + bh])
        out.append(sets)
    return out


def random_many_small(rng, draws):
    """Many small boxes: a blind reader imitating tight boxes."""
    out = []
    for _ in range(draws):
        n = int(rng.integers(8, 40))
        sets = []
        for _ in range(n):
            bw, bh = rng.uniform(0.02, 0.12), rng.uniform(0.02, 0.12)
            x0, y0 = rng.uniform(0, 1 - bw), rng.uniform(0, 1 - bh)
            sets.append([x0, y0, x0 + bw, y0 + bh])
        out.append(sets)
    return out
