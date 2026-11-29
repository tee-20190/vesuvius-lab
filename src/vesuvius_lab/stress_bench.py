"""Perturbation stress bench for flat ink detectors (P1-01). EXPLORATORY.

A detector reads one flat surface stack ``uint8 [Z, H, W]`` several times: as it is, turned or
sheared by a few degrees on its own raster, moved a few layers along depth and with the depth
order reversed. Every read is brought back to the native pixel grid and scored there, against
labels that are never resampled, on one set of pixels that all reads of that detector share.
Separately, the detector reads phase-scrambled copies of windows that lie wholly on the sheet.

Conventions. Arrays are ``[row, col]``; rows run down and columns run right, as an image is shown.

* ``rotate +d``: the content turns counter-clockwise on screen by ``d`` degrees about the raster
  centre ``((H - 1) / 2, (W - 1) / 2)``. A point right of the centre moves up.
* ``shear +d``: ``col += tan(d) * (row - centre_row)``. A point below the centre moves right.
* ``z_shift +k``: the window a detector reads lies ``k`` layers further along the layer axis, as
  ``flat_inference.select_layer_indices(offset=k)`` places it. A shift that a detector's window
  cannot make inside the stack is skipped for that detector. It is never clamped.
* ``reverse_depth``: each adapter's own ``reverse=True`` read, as the benchmarks run it.
* ``tta``: the native stack read with the adapter's own dihedral test-time augmentation.

Controls for the resampling. A turned stack has been through one cubic resampling, so a loss
under rotation is grid sensitivity only beyond what that resampling costs on an unturned grid.

* ``sham_shift [dy, dx]``: the 0-degree sham. The same cubic warp and the same inverse readout as
  a turn, but the only motion is a fraction of a pixel, so the detector sees papyrus resampled
  once at fractional positions on its own grid. A shift by whole pixels would be a no-op for an
  interpolating spline, which is why it must be fractional. At 0.4 cycles per pixel a turn of
  3.5 or 7 degrees keeps 0.82 to 0.83 of a wave's amplitude; a shift of ``[0.25, 0.25]`` keeps
  0.84, close to the mean over a turn's sampling phases (0.83), and is the matched control; a
  shift of ``[0.5, 0.5]`` keeps 0.66, the most a shift can blur, and is a worst-case bound. What
  still differs: a turn's blur varies over the image with the sampling phase (a moire with a
  period of about 16 px at 3.5 degrees and 8 px at 7), and a shift's blur is uniform.
* ``roundtrip_rotate``: the stack warped and warped back, read on the native grid. That is two
  resamplings where a turned read has one, so it blurs more than the turn does and is the
  looser control.

Every warp of a run uses one spline order (``stack_order``), recorded in every row, so nothing
bilinear can stand in for a cubic control.

The common support. A pixel is scored for a detector only where, in every frame that detector
saw, the square of ``context_px`` around it holds papyrus and nothing else, and where every read
covered it. ``context_px`` is the detector's tile side, so every tile that contributes to a
scored pixel is whole. A tile that is part blank loses ink for a reason that has nothing to do
with the grid (the blanking fault of DIRECTION.md), and a turn brings blank corners into view.

The geometry check. For every turn, shear and sham, the native prediction is warped and unwarped
with the functions the reads use and its AUC is compared on the support. It gates the
measurement: if the mapping there and back moves the AUC by ``max_abs_delta_auc`` or more, that
detector's rows on that target are not reported.

The scramble arm. Surrogates are made only from square windows that lie wholly on the sheet (no
all-zero column), each window on its own, so nothing is filled or blanked. Three are made by one
path: ``phase_scramble_increment`` adds one random phase mask to the Fourier phases of every
layer, which keeps each layer's amplitude spectrum and every cross-layer phase difference but
turns the value distribution Gaussian; ``phase_scramble_iaaft`` iterates that with a rank
remapping so that every layer also keeps its own values exactly (multivariate IAAFT with a
common phase increment); ``phase_scramble_sham`` uses a zero mask and must give the window back.
Every shape goes: letters, and also fibres, cracks and crackle edges, which are phase structure
too. The windows are treated as periodic.

A quiet scramble row alone qualifies nothing. A row is valid only when three controls hold on
that target: the nuisance check (simple statistics of the windows must not tell real from
surrogate), the sham (it must give back every detector's native read), and the reference
detector (:func:`reference_texture_detector`, a shape-blind rule with nothing learned, must keep
firing on the surrogate). A detector that keeps firing on a valid surrogate is driven by
second-order texture and depth statistics. A detector that goes quiet needs something the
surrogate lacks. That may be shape, and it may be no more than sparse strong contrast, which
scrambling spreads into an even field: on the synthetic sheet a rule that thresholds contrast
pixel by pixel fires 0.3 to 0.4 times as often on the surrogate. So a quiet row does not show
that a detector sees shape, let alone that it tells ink from fibre.

Nothing here is a frozen gate on a detector's behaviour: the bench reports numbers with their
controls and a block-bootstrap interval beside them, and it confirms no hypothesis. Only NumPy and SciPy are imported; torch
stays inside ``diverse_models``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from . import diverse_models as dm
from . import flat_inference as fi
from . import metrics
from .benchmark import load_json_strict

STATUS = "EXPLORATORY"
MEASURED, NOT_EVALUABLE, GEOMETRY_CHECK_FAILED = "MEASURED", "NOT_EVALUABLE", "GEOMETRY_CHECK_FAILED"
# No target on these scrolls is read by any detector, whatever a study file says.
REFUSED_SCROLLS = {
    "PHerc1447": "sealed holdout",
    "PHerc0841": "taken out of every P1-01 diagnostic and Phase 2 decision by the Phase 1 audit of 2026-11-24",
}
# Higher-resolution rescans of prize scrolls: nothing derived from them may be read here.
REFUSED_VOLUMES = {"20260319130212": "PHerc1203 2.4 um rescan", "20260319102732": "PHerc0846A 2.4 um rescan"}
# Hard Holdout Checkpoint Firewall: checkpoints trained on reserved PHerc0841 or sealed PHerc1447
# must NEVER be loaded for training, tuning, selection, or cross-scroll Pareto evaluation.
FORBIDDEN_CHECKPOINT_PATTERNS: dict[str, str] = {
    "paranke/vesuvius-studio-multiscroll-cpt-20261023": "trained on reserved holdout PHerc0841",
    "vesuvius-studio-multiscroll-cpt": "Studio CPT weights trained on reserved holdout PHerc0841",
    "studio-softloss-20261023": "Studio soft-loss weights trained on reserved holdout PHerc0841",
    "studio_softloss_20261023": "Studio soft-loss weights trained on reserved holdout PHerc0841",
    "prodigle/pherc0306b-ink-ahn": "A-hn weights trained on sealed holdout PHerc1447",
    "pherc0306b-ink-ahn": "A-hn weights trained on sealed holdout PHerc1447",
    "youssefmonader/ink-8um-v8in-pherc1447-loo-w062": "v8-in LOO weights trained on sealed holdout PHerc1447",
    "ink-8um-v8in-pherc1447": "v8-in LOO weights trained on sealed holdout PHerc1447",
    "pherc1447-loo": "checkpoint trained on sealed holdout PHerc1447",
}
FORBIDDEN_CHECKPOINT_SHA256S: dict[str, str] = {
    "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90": (
        "paranke/vesuvius-studio-multiscroll-cpt-20261023 EMA weights (trained on PHerc0841)"
    ),
    "12ba5a68": "paranke/vesuvius-studio-multiscroll-cpt-20261023 raw weights prefix (trained on PHerc0841)",
}


def validate_checkpoint_firewall(
    checkpoint_spec: str,
    *,
    extra_texts: Sequence[str] = (),
    expected_sha256: str | None = None,
) -> None:
    """Refuse any checkpoint name, path, URL, config text, or SHA-256 contaminated by PHerc1447 or PHerc0841."""
    texts = [str(checkpoint_spec or ""), *(str(t) for t in extra_texts if t)]
    for raw in texts:
        low = raw.lower().replace("\\", "/")
        for pat, reason in FORBIDDEN_CHECKPOINT_PATTERNS.items():
            if pat in low:
                raise StressError(
                    f"REFUSED (holdout checkpoint firewall): {pat!r} detected in {raw!r} ({reason})"
                )
        named = scrolls_named(raw)
        for forbidden_scroll, scroll_reason in REFUSED_SCROLLS.items():
            fkey = scroll_key(forbidden_scroll)
            if fkey is not None and fkey in named:
                raise StressError(
                    f"REFUSED (holdout checkpoint firewall): forbidden holdout scroll {forbidden_scroll} "
                    f"referenced in checkpoint metadata/spec {raw!r} ({scroll_reason})"
                )
    if expected_sha256:
        digest = str(expected_sha256).strip().lower()
        for bad_sha, reason in FORBIDDEN_CHECKPOINT_SHA256S.items():
            if digest == bad_sha or digest.startswith(bad_sha):
                raise StressError(
                    f"REFUSED (holdout checkpoint firewall): forbidden checkpoint SHA-256 {digest!r} ({reason})"
                )
GEOMETRIC = ("rotate", "shear", "sham_shift")
ROUNDTRIP = {"roundtrip_rotate": "rotate", "roundtrip_shear": "shear"}
WINDOW_ARMS = ("phase_scramble_increment", "phase_scramble_iaaft", "phase_scramble_sham", "histogram_only")
SURROGATES = ("phase_scramble_increment", "phase_scramble_iaaft")
# Declared by the spec and not built yet. A run refuses them unless each is named as left out.
NOT_BUILT = {
    "source_volume_rotate": "extracting the stack from the CT on a turned surface grid is not built",
    "ct_air_noise": "the real reconstructed CT air control is not built",
}
DETECTOR_KINDS = ("unet", "v8in", "hecate", "studio", "reference")
SEEN, UNKNOWN, NOT_LISTED, UNTRAINED = "seen", "unknown", "not_in_its_documented_training_list", "untrained"
READING_THE_SCRAMBLE_ROWS = (
    "A quiet scramble row alone qualifies nothing. A row is valid only when the nuisance check passes (simple "
    "statistics do not tell real windows from surrogates), the zero-phase sham gives back the native read, and the "
    "shape-blind reference detector keeps firing. A detector that goes quiet on a valid surrogate needs something "
    "the surrogate lacks: shape of some kind, or simply the sparse strong contrast that scrambling spreads out. It has "
    "not shown that it tells ink from fibre, or even that it sees shape."
)
NUISANCE_STATISTICS = (
    "zero_share", "negative_share", "median", "mad", "p01", "p99", "block_std", "cross_depth_correlation",
)
_PARAMETERS: dict[str, tuple[str, ...]] = {
    "identity": (),
    "reverse_depth": (),
    "phase_scramble_sham": (),
    "ct_air_noise": (),
    "tta": ("tta",),
    "rotate": ("degrees",),
    "shear": ("degrees",),
    "roundtrip_rotate": ("degrees",),
    "roundtrip_shear": ("degrees",),
    "source_volume_rotate": ("degrees",),
    "sham_shift": ("shift_px",),
    "z_shift": ("layers",),
    "phase_scramble_increment": ("seed", "seeds"),
    "phase_scramble_iaaft": ("seed", "seeds", "iterations"),
    "histogram_only": ("seed", "seeds"),
}
_OPTIONAL = ("draft_arm", "only_targets")
_ID = re.compile(r"[a-z0-9][a-z0-9_.]{0,79}")
_SCROLL = re.compile(r"pherc[\s._-]*(paris[\s._-]*)?0*(\d+)([a-z]?)(?![a-z0-9])", re.IGNORECASE)
_HISTOGRAM_BINS = 1024
_STRUCTURE8 = np.ones((3, 3), dtype=bool)
_LOGIT_FLOOR = 1e-6


class StressError(ValueError):
    """A study, a plan or an input the bench refuses."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StressError(message)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _rounded(value: Any, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


# ------------------------------------------------------------------------------------------
# Arms and settings
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Affine:
    """A point map ``p -> c + matrix @ (p - c) + shift`` about the raster centre ``c``, in ``(row, col)``."""

    matrix: np.ndarray
    shift: np.ndarray

    def inverse(self) -> Affine:
        inverse = np.linalg.inv(self.matrix)
        return Affine(inverse, -inverse @ self.shift)


def rotation_matrix(degrees: float) -> np.ndarray:
    """Native -> turned point map in ``(row, col)``: counter-clockwise on screen for ``degrees > 0``."""
    angle = math.radians(float(degrees))
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def shear_matrix(degrees: float) -> np.ndarray:
    """Native -> sheared point map in ``(row, col)``: ``col += tan(degrees) * row``."""
    return np.array([[1.0, 0.0], [math.tan(math.radians(float(degrees))), 1.0]])


@dataclass(frozen=True)
class Perturbation:
    """One arm of the study."""

    id: str
    kind: str
    value: float = 0.0
    shift: tuple[float, float] = (0.0, 0.0)
    iterations: int = 0
    draft_arm: str | None = None
    only_targets: tuple[str, ...] | None = None
    seeds: int = 1

    @property
    def geometric(self) -> bool:
        """The detector reads a warped frame and its output is mapped back."""
        return self.kind in GEOMETRIC

    @property
    def roundtrip(self) -> bool:
        return self.kind in ROUNDTRIP

    @property
    def on_windows(self) -> bool:
        return self.kind in WINDOW_ARMS

    @property
    def built(self) -> bool:
        return self.kind not in NOT_BUILT

    @property
    def layers(self) -> int:
        return int(self.value) if self.kind == "z_shift" else 0

    @property
    def tta(self) -> int:
        return int(self.value) if self.kind == "tta" else 1

    @property
    def resamplings(self) -> int:
        """How many times the stack a detector is given has been through the spline."""
        return 1 if self.geometric else 2 if self.roundtrip else 0

    @property
    def warp(self) -> Affine | None:
        """The native -> warped map of a turn, shear or sham (also of a round-trip control)."""
        kind = ROUNDTRIP.get(self.kind, self.kind)
        if kind == "rotate":
            return Affine(rotation_matrix(self.value), np.zeros(2))
        if kind == "shear":
            return Affine(shear_matrix(self.value), np.zeros(2))
        if kind == "sham_shift":
            return Affine(np.eye(2), np.asarray(self.shift, dtype=np.float64))
        return None

    def reads(self, target: str) -> bool:
        return self.only_targets is None or target in self.only_targets

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "kind": self.kind}
        for name in _PARAMETERS[self.kind]:
            if name == "shift_px":
                out[name] = list(self.shift)
            elif name == "iterations":
                out[name] = self.iterations
            elif name == "seeds":
                out[name] = self.seeds
            else:
                out[name] = self.value if name == "degrees" else int(self.value)
        if self.draft_arm is not None:
            out["draft_arm"] = self.draft_arm
        if self.only_targets is not None:
            out["only_targets"] = list(self.only_targets)
        return out


def parse_perturbations(entries: Sequence[dict[str, Any]]) -> list[Perturbation]:
    """The study's arms, checked: one identity, unique ids, no two alike, every control in place."""
    _require(isinstance(entries, list) and bool(entries), "perturbations must be a non-empty list")
    out: list[Perturbation] = []
    for entry in entries:
        _require(isinstance(entry, dict), f"an arm must be an object, got {entry!r}")
        kind = entry.get("kind")
        _require(kind in _PARAMETERS, f"unknown arm kind {kind!r}")
        needed = {"id", "kind", *_PARAMETERS[kind]}
        _require(
            needed <= set(entry) <= needed | set(_OPTIONAL),
            f"arm {entry.get('id')!r} must have exactly {sorted(needed)} (and may have {list(_OPTIONAL)})",
        )
        ident = entry["id"]
        _require(isinstance(ident, str) and bool(_ID.fullmatch(ident)), f"bad arm id {ident!r}")
        value, shift, iterations, seeds = 0.0, (0.0, 0.0), 0, 1
        for name in _PARAMETERS[kind]:
            raw = entry[name]
            if name == "seeds":
                _require(_number(raw) and raw == int(raw) and 1 <= raw <= 32, f"{ident}: seeds must be between 1 and 32")
                seeds = int(raw)
                continue
            if name == "shift_px":
                _require(
                    isinstance(raw, list) and len(raw) == 2 and all(_number(v) and abs(v) < 1.0 for v in raw),
                    f"{ident}: shift_px must be two fractions of a pixel, [dy, dx]",
                )
                _require(any(v != 0.0 for v in raw), f"{ident}: a sham that moves nothing resamples nothing")
                shift = (float(raw[0]), float(raw[1]))
                continue
            _require(_number(raw), f"{ident}: {name} must be a finite number")
            if name == "degrees":
                _require(0.0 < abs(raw) <= 30.0, f"{ident}: degrees must be non-zero and at most 30")
            elif name == "layers":
                _require(raw == int(raw) and 0 < abs(raw) <= 64, f"{ident}: layers must be a non-zero integer")
            elif name == "tta":
                _require(raw in (2, 4, 8), f"{ident}: tta must be 2, 4 or 8")
            elif name == "iterations":
                _require(raw == int(raw) and 1 <= raw <= 100, f"{ident}: iterations must be between 1 and 100")
                iterations = int(raw)
                continue
            else:
                _require(raw == int(raw) and raw >= 0, f"{ident}: seed must be a non-negative integer")
            value = float(raw)
        only = entry.get("only_targets")
        _require(
            only is None or (isinstance(only, list) and bool(only) and all(isinstance(t, str) for t in only)),
            f"{ident}: bad only_targets",
        )
        out.append(
            Perturbation(
                ident, kind, value, shift, iterations, entry.get("draft_arm"), None if only is None else tuple(only), seeds
            )
        )
    ids = [p.id for p in out]
    _require(len(set(ids)) == len(ids), "arm ids must be unique")
    _require(len({(p.kind, p.value, p.shift, p.iterations) for p in out}) == len(out), "two arms are the same")
    plain = {(p.value, p.seeds) for p in out if p.kind == "phase_scramble_increment"}
    for perturbation in out:
        _require(
            perturbation.kind != "histogram_only" or (perturbation.value, perturbation.seeds) in plain,
            f"{perturbation.id}: no phase_scramble_increment with the same seed and seeds to take the values from",
        )
    _require(sum(p.kind == "identity" for p in out) == 1, "exactly one identity arm is required")
    _require(identity_of(out).only_targets is None, "the identity arm reads every target")
    if any(p.kind in SURROGATES for p in out):
        _require(
            sum(p.kind == "phase_scramble_sham" for p in out) == 1, "a phase scramble is read only beside its zero-phase sham"
        )
    if any(p.kind in ("rotate", "shear") for p in out):
        _require(any(p.kind == "sham_shift" for p in out), "a turn or shear is read only beside a 0-degree sham")
    return out


def identity_of(perturbations: Iterable[Perturbation]) -> Perturbation:
    return next(p for p in perturbations if p.kind == "identity")


def controls_of(perturbation: Perturbation, perturbations: Sequence[Perturbation]) -> list[Perturbation]:
    """The resampling controls of a turn or shear: every sham, and a round trip at the same angle."""
    if perturbation.kind not in ("rotate", "shear"):
        return []
    shams = [other for other in perturbations if other.kind == "sham_shift"]
    there_and_back = [
        other
        for other in perturbations
        if ROUNDTRIP.get(other.kind) == perturbation.kind and math.isclose(abs(other.value), abs(perturbation.value))
    ]
    return shams + there_and_back


@dataclass(frozen=True)
class Settings:
    stack_order: int = 3
    prediction_order: int = 1
    mask_threshold: float = 0.999
    edge_erosion_px: int = 4
    eval_dilation_px: int = 8
    threshold: float = 0.5
    recall_anchor: float = 0.8
    stroke_min_px: int = 500
    stroke_recovered: float = 0.8
    stroke_lost: float = 0.2
    interior_margin_px: int = 96
    ratio_thresholds: tuple[float, ...] = (0.5, 0.65)
    component_threshold: float = 0.6
    component_min_px: int = 500
    min_ink_px: int = 5000
    min_blank_px: int = 5000
    min_strokes: int = 5
    min_unlabelled_px: int = 100000
    max_abs_delta_auc: float = 0.001
    window_px: tuple[int, ...] = (1024, 384)
    max_windows: int = 32
    min_core_px: int = 64
    min_windows: int = 6
    nuisance_auc_margin: float = 0.25
    nuisance_replicates: int = 400
    nuisance_max_amplitude_error: float = 0.10
    reference_ratio_min: float = 0.5
    sham_max_abs_change: float = 0.001
    histogram_veto_share: float = 0.5
    min_effect_for_share: float = 0.005
    blank_rate: float = 0.05
    bootstrap_replicates: int = 400
    bootstrap_block_um: float = 4000.0
    bootstrap_seed: int = 20261125
    warn_only_floors: bool = False

    @classmethod
    def from_study(cls, study: dict[str, Any]) -> Settings:
        merged: dict[str, Any] = {}
        for section in ("geometry", "support", "metrics", "scramble_arm", "bootstrap"):
            merged.update(study.get(section, {}))
        merged["max_abs_delta_auc"] = study["geometry_check"]["max_abs_delta_auc"]
        known = {f.name for f in fields(cls)}
        values = {
            key: tuple(value) if isinstance(value, list) else value for key, value in merged.items() if key in known
        }
        settings = cls(**values)
        _require(settings.stack_order in (1, 3) and settings.prediction_order in (0, 1, 3), "unsupported spline order")
        _require(0.5 < settings.mask_threshold <= 1.0, "mask_threshold must lie in (0.5, 1]")
        _require(0.0 < settings.max_abs_delta_auc < 0.5, "max_abs_delta_auc must lie in (0, 0.5)")
        _require(0.0 < settings.recall_anchor < 1.0 and 0.0 < settings.threshold < 1.0, "bad metric settings")
        _require(0.0 <= settings.stroke_lost < settings.stroke_recovered <= 1.0, "bad stroke bands")
        _require(0.0 < settings.reference_ratio_min < 1.0, "the reference detector's floor must lie in (0, 1)")
        _require(bool(settings.window_px) and all(int(v) > 0 for v in settings.window_px), "window_px must list sizes")
        _require(0.0 < settings.nuisance_auc_margin < 0.5, "the nuisance margin must be fixed inside (0, 0.5): at 0.5 the check cannot fail")
        _require(settings.min_windows >= 6, "fewer than six windows cannot carry a paired test, so min_windows is at least 6")
        _require(settings.bootstrap_block_um > 0, "bootstrap blocks need a size")
        return settings

    def block_px(self, pixel_size_um: float) -> int:
        """Side of a bootstrap block in pixels: at least ``bootstrap_block_um`` on the sheet."""
        return max(1, math.ceil(self.bootstrap_block_um / float(pixel_size_um)))


# ------------------------------------------------------------------------------------------
# Geometry on one raster
# ------------------------------------------------------------------------------------------


def pull(image: np.ndarray, affine: Affine, *, order: int, cval: float = 0.0) -> np.ndarray:
    """``out[p] = image[affine(p)]``, as float32.

    Pulling with the inverse of a native -> warped map draws the warped frame; pulling with the
    map itself brings a warped-frame image back onto the native grid.
    """
    image = np.asarray(image)
    _require(image.ndim == 2, f"pull takes one 2D raster, got shape {image.shape}")
    matrix = np.asarray(affine.matrix, dtype=np.float64)
    centre = np.array([(image.shape[0] - 1) / 2.0, (image.shape[1] - 1) / 2.0])
    return ndimage.affine_transform(
        image.astype(np.float32, copy=False),
        matrix,
        offset=centre - matrix @ centre + np.asarray(affine.shift, dtype=np.float64),
        order=order,
        mode="constant",
        cval=cval,
        output=np.float32,
    )


def interior(valid: np.ndarray, margin: int) -> np.ndarray:
    """Where the square of half-width ``margin`` around a pixel lies wholly in ``valid``.

    Outside the canvas counts as invalid. With ``margin`` at a detector's tile side, every tile
    that covers a kept pixel is whole.
    """
    valid = np.asarray(valid, dtype=bool)
    if margin <= 0:
        return valid.copy()
    size = 2 * int(margin) + 1
    out = ndimage.minimum_filter1d(valid.view(np.uint8), size=size, axis=0, mode="constant", cval=0)
    return ndimage.minimum_filter1d(out, size=size, axis=1, mode="constant", cval=0).astype(bool)


def grow(mask: np.ndarray, margin: int) -> np.ndarray:
    """``mask`` dilated by a square of half-width ``margin``."""
    mask = np.asarray(mask, dtype=bool)
    if margin <= 0:
        return mask.copy()
    size = 2 * int(margin) + 1
    out = ndimage.maximum_filter1d(mask.view(np.uint8), size=size, axis=0, mode="constant", cval=0)
    return ndimage.maximum_filter1d(out, size=size, axis=1, mode="constant", cval=0).astype(bool)


def moved_valid(valid: np.ndarray, affine: Affine, settings: Settings) -> np.ndarray:
    """A valid mask pulled through ``affine``: wholly valid sources only, less the spline's footprint."""
    moved = pull(np.asarray(valid, dtype=np.float32), affine, order=1) >= settings.mask_threshold
    return interior(moved, settings.edge_erosion_px)


def frame_valid(valid: np.ndarray, perturbation: Perturbation, settings: Settings) -> np.ndarray:
    """The valid mask of the frame a detector sees under ``perturbation``."""
    warp = perturbation.warp
    if warp is None:
        return np.asarray(valid, dtype=bool)
    there = moved_valid(valid, warp.inverse(), settings)
    return moved_valid(there, warp, settings) if perturbation.roundtrip else there


def _moved_stack(stack: np.ndarray, affine: Affine, valid: np.ndarray, order: int) -> np.ndarray:
    out = np.zeros_like(stack)
    for index in range(stack.shape[0]):
        layer = pull(stack[index], affine, order=order)
        np.clip(layer, 0.0, 255.0, out=layer)
        out[index] = np.rint(layer)
    out[:, ~valid] = 0
    return out


def warp_stack(
    stack: np.ndarray, valid: np.ndarray, warp: Affine, settings: Settings, *, back: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """``(stack, valid)`` in the frame of the native -> warped map ``warp`` (or back from it).

    One shared map for every layer, spline order ``stack_order``, the same canvas, 8-bit output,
    and zero wherever the source was not wholly valid.
    """
    _require(stack.ndim == 3 and stack.dtype == np.uint8, "a stack must be uint8 [Z, H, W]")
    _require(valid.shape == stack.shape[1:], "the valid mask must match the stack's raster")
    pulled = warp if back else warp.inverse()
    moved = moved_valid(valid, pulled, settings)
    return _moved_stack(stack, pulled, moved, settings.stack_order), moved


def roundtrip_stack(
    stack: np.ndarray, valid: np.ndarray, warp: Affine, settings: Settings
) -> tuple[np.ndarray, np.ndarray]:
    """The stack warped there and back: native grid, two resamplings, a slightly smaller footprint."""
    there, there_valid = warp_stack(stack, valid, warp, settings)
    return warp_stack(there, there_valid, warp, settings, back=True)


def roundtrip_prediction(probability: np.ndarray, warp: Affine, order: int) -> np.ndarray:
    """A native prediction warped and unwarped exactly as a warped-frame read is brought back."""
    there = pull(probability, warp.inverse(), order=order)
    return np.clip(pull(there, warp, order=order), 0.0, 1.0)


def shift_depth(stack: np.ndarray, layers: int) -> np.ndarray:
    """``out[z] = stack[z + layers]``; layers that would come from outside the stack are zero.

    The depth stays the same, so every detector keeps its own centring and its window lands
    ``layers`` further along. :func:`shift_feasible` says whether a window stays inside.
    """
    layers = int(layers)
    out = np.zeros_like(stack)
    depth = stack.shape[0]
    if abs(layers) >= depth:
        return out
    if layers >= 0:
        out[: depth - layers] = stack[layers:]
    else:
        out[-layers:] = stack[: depth + layers]
    return out


# ------------------------------------------------------------------------------------------
# Which layers each detector family reads
# ------------------------------------------------------------------------------------------


def unet_layer_span(depth: int, input_depth: int) -> tuple[int, int]:
    """First and last layer of the centred window ``flat_inference`` feeds a 3D-stem U-Net."""
    start = fi.center_window_start(depth, input_depth)
    return start, start + input_depth - 1


def central_layer_span(depth: int, input_depth: int) -> tuple[int, int]:
    """Layers ``diverse_models.select_central_layers`` reads, forward and reversed together.

    The reversed read mirrors the window about the stack's middle, so the two differ by one
    layer when ``depth - input_depth`` is odd.
    """
    _require(depth >= input_depth, f"a stack of {depth} layers is thinner than the {input_depth} the detector reads")
    start = depth // 2 - input_depth // 2
    mirrored = depth - start - input_depth
    return min(start, mirrored), max(start, mirrored) + input_depth - 1


def slab_layer_span(
    depth: int, layers: int, *, src_spacing_um: float, dst_spacing_um: float, tolerance: float
) -> tuple[int, int]:
    """Layers ``diverse_models.sample_hecate_slab_masked`` reads, interpolation neighbours included."""
    ratio = float(src_spacing_um) / float(dst_spacing_um)
    step = 1.0 / ratio if abs(ratio - 1.0) > float(tolerance) else 1.0
    coords = (depth - 1) / 2.0 + (np.arange(int(layers), dtype=np.float64) - (int(layers) - 1) / 2.0) * step
    _require(
        coords[0] >= -1e-6 and coords[-1] <= (depth - 1) + 1e-6,
        f"a stack of {depth} layers at {src_spacing_um} um is too thin for {layers} layers at {dst_spacing_um} um",
    )
    coords = np.clip(coords, 0.0, float(depth - 1))
    if np.allclose(coords, np.rint(coords), atol=1e-9):
        return int(np.rint(coords[0])), int(np.rint(coords[-1]))
    last = math.floor(coords[-1])
    return math.floor(coords[0]), min(last + (1 if coords[-1] > last else 0), depth - 1)


def shift_feasible(span: tuple[int, int], layers: int, depth: int) -> bool:
    """Whether a window reading ``span`` still lies inside the stack when moved by ``layers``."""
    return span[0] + int(layers) >= 0 and span[1] + int(layers) <= depth - 1


# ------------------------------------------------------------------------------------------
# Surrogates of on-sheet windows
# ------------------------------------------------------------------------------------------


def phase_mask(shape_hw: tuple[int, int], seed: int) -> np.ndarray:
    """One random phase per spatial frequency, in ``rfft2`` layout.

    It is the phase of the transform of real white noise, so it is odd in frequency and 0 or pi
    at the frequencies that are their own mirror: adding it to a real image's phases gives a real
    image. The phase at zero frequency is set to 0, which keeps the mean.
    """
    noise = np.random.default_rng(int(seed)).standard_normal(tuple(int(v) for v in shape_hw))
    phase = np.angle(np.fft.rfft2(noise))
    phase[0, 0] = 0.0
    return phase


def scramble_field(field: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Float layers ``[..., H, W]`` with ``phase`` added to the Fourier phases of every layer."""
    shape = field.shape[-2:]
    spectrum = np.fft.rfft2(field, axes=(-2, -1)) * np.exp(1j * phase)
    return np.fft.irfft2(spectrum, s=shape, axes=(-2, -1))


def select_windows(valid: np.ndarray, side: int, limit: int) -> list[tuple[int, int]]:
    """Top-left corners of square windows that lie wholly on the sheet.

    Chosen without looking at anything but the footprint: corners lie on a lattice of a quarter
    of the side, windows are taken in reading order and may not overlap one taken before.
    """
    valid = np.asarray(valid, dtype=bool)
    side, step = int(side), max(int(side) // 4, 1)
    if min(valid.shape) < side or limit <= 0:
        return []
    integral = np.zeros((valid.shape[0] + 1, valid.shape[1] + 1), dtype=np.int64)
    integral[1:, 1:] = valid.astype(np.int64).cumsum(0).cumsum(1)
    rows = np.arange(0, valid.shape[0] - side + 1, step)
    cols = np.arange(0, valid.shape[1] - side + 1, step)
    top, left = rows[:, None], cols[None, :]
    full = integral[top + side, left + side] - integral[top, left + side] - integral[top + side, left] + integral[top, left]
    chosen: list[tuple[int, int]] = []
    for i, j in zip(*np.nonzero(full == side * side), strict=True):
        row, col = int(rows[i]), int(cols[j])
        if all(abs(row - r) >= side or abs(col - c) >= side for r, c in chosen):
            chosen.append((row, col))
            if len(chosen) == limit:
                break
    return chosen


def _amplitude_error(stack: np.ndarray, amplitude: np.ndarray) -> list[float]:
    errors = []
    for index in range(stack.shape[0]):
        after = np.abs(np.fft.rfft2(stack[index].astype(np.float64)))
        before = amplitude[index].copy()
        after[0, 0] = before[0, 0] = 0.0
        scale = float(np.linalg.norm(before))
        errors.append(float(np.linalg.norm(after - before)) / scale if scale > 0 else 0.0)
    return errors


def histogram_only(window: np.ndarray, borrowed: np.ndarray, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    """The window with another stack's values, layer by layer and rank for rank. Nothing moves.

    Within a layer the darkest pixel stays the darkest; only the histogram changes, to exactly
    the borrowed layer's. Equal values are ordered at random (seeded), so ties carry no pattern.
    """
    _require(window.shape == borrowed.shape and window.dtype == borrowed.dtype == np.uint8, "the two stacks must match")
    rng = np.random.default_rng(int(seed))
    out = np.empty_like(window)
    for index in range(window.shape[0]):
        values = window[index].ravel()
        order = np.lexsort((rng.random(values.size), values))
        out[index].reshape(-1)[order] = np.sort(borrowed[index], axis=None)
    amplitude = np.abs(np.fft.rfft2(window.astype(np.float64), axes=(-2, -1)))
    errors = _amplitude_error(out, amplitude)
    return out, {
        "kind": "histogram_only",
        "seed": int(seed),
        "mean_abs_gray_change": round(float(np.abs(out.astype(np.float64) - window).mean()), 4),
        "relative_amplitude_error_median": round(float(np.median(errors)), 6),
        "relative_amplitude_error_max": round(float(np.max(errors)), 6),
    }


def surrogate_window(
    window: np.ndarray, kind: str, *, seed: int = 0, iterations: int = 10
) -> tuple[np.ndarray, dict[str, Any]]:
    """One on-sheet window's surrogate, 8-bit, and what storage did to it.

    * ``phase_scramble_sham``: transform, add a zero phase, transform back. The window comes back.
    * ``phase_scramble_increment``: add one random phase mask to every layer's phases. Amplitude
      spectra and cross-layer phase differences are exact before storage; the values turn
      Gaussian and clipping to 8 bits moves the negative ones to zero.
    * ``phase_scramble_iaaft``: start there, then repeat ``iterations`` times: give every layer
      its own amplitude spectrum back with the single phase increment per frequency that best
      fits all layers at once, then give every layer its own values back, rank for rank. It ends
      on the values, so each layer's histogram is exact and its spectrum is close.
    """
    _require(window.ndim == 3 and window.dtype == np.uint8, "a window must be uint8 [Z, P, Q]")
    _require(kind in WINDOW_ARMS and kind != "histogram_only", f"unknown surrogate {kind!r}")
    shape = window.shape[1:]
    spectrum = np.fft.rfft2(window.astype(np.float64), axes=(-2, -1))
    amplitude = np.abs(spectrum)
    report: dict[str, Any] = {"kind": kind}
    if kind == "phase_scramble_sham":
        field = np.fft.irfft2(spectrum, s=shape, axes=(-2, -1))
    else:
        field = np.fft.irfft2(spectrum * np.exp(1j * phase_mask(shape, seed)), s=shape, axes=(-2, -1))
        report["seed"] = int(seed)
    if kind == "phase_scramble_iaaft":
        ordered = np.sort(window.reshape(window.shape[0], -1), axis=1)

        def with_own_values(layers: np.ndarray) -> np.ndarray:
            out = np.empty(layers.shape, dtype=np.float64)
            for index in range(layers.shape[0]):
                order = np.argsort(layers[index], axis=None, kind="stable")
                out[index].reshape(-1)[order] = ordered[index]
            return out

        field = with_own_values(field)
        for _ in range(int(iterations)):
            now = np.fft.rfft2(field, axes=(-2, -1))
            cross = (np.conj(spectrum) * now).sum(axis=0)
            size = np.abs(cross)
            rotor = np.where(size > 0, cross / np.where(size > 0, size, 1.0), 1.0)
            rotor[0, 0] = 1.0
            field = with_own_values(np.fft.irfft2(spectrum * rotor, s=shape, axes=(-2, -1)))
        report["iterations"] = int(iterations)
    report["negative_share_before_storage"] = round(float((field < -0.5).mean()), 6)
    report["clipped_share"] = round(float(((field < -0.5) | (field > 255.5)).mean()), 6)
    stored = np.rint(np.clip(field, 0.0, 255.0)).astype(np.uint8)
    errors = _amplitude_error(stored, amplitude)
    report["relative_amplitude_error_median"] = round(float(np.median(errors)), 6)
    report["relative_amplitude_error_max"] = round(float(np.max(errors)), 6)
    report["voxels_that_differ_from_the_window"] = int((stored != window).sum())
    return stored, report


def window_statistics(stack: np.ndarray, *, block_px: int = 32) -> dict[str, float]:
    """The simple numbers a detector's input can be told apart by, for one window as it is given.

    ``mad`` is the median absolute deviation from the median. ``block_std`` is the standard
    deviation of the ``block_px`` block means of the layer-mean image over that image's own
    standard deviation. ``cross_depth_correlation`` is Pearson's r between the middle layer and
    the layer two further along.
    """
    values = stack.astype(np.float64)
    flat = values.ravel()
    median = float(np.median(flat))
    image = values.mean(axis=0)
    rows, cols = (image.shape[0] // block_px) * block_px, (image.shape[1] // block_px) * block_px
    spread = float(image.std())
    if rows and cols and spread > 0:
        blocks = image[:rows, :cols].reshape(rows // block_px, block_px, cols // block_px, block_px).mean(axis=(1, 3))
        block_std = float(blocks.std()) / spread
    else:
        block_std = 0.0
    middle = stack.shape[0] // 2
    first, second = values[middle].ravel(), values[min(middle + 2, stack.shape[0] - 1)].ravel()
    both = float(first.std()) * float(second.std())
    return {
        "zero_share": float((flat == 0).mean()),
        "negative_share": float((flat < 0).mean()),
        "median": median,
        "mad": float(np.median(np.abs(flat - median))),
        "p01": float(np.percentile(flat, 1)),
        "p99": float(np.percentile(flat, 99)),
        "block_std": block_std,
        "cross_depth_correlation": float(np.corrcoef(first, second)[0, 1]) if both > 0 else 0.0,
    }


def nuisance_check(
    real: Sequence[dict[str, float]],
    surrogate: Sequence[dict[str, float]],
    reports: Sequence[dict[str, Any]],
    settings: Settings,
) -> dict[str, Any]:
    """Whether the surrogates are shown to be indistinguishable from real windows by simple statistics.

    One row per window on each side; several seeds of one window are averaged into its row
    first, because seeds are not independent units. Per statistic, the AUC of the real windows'
    values against the surrogates' (0.5: cannot be told apart; 0 or 1: told apart every time),
    with a 90% interval from redrawing whole windows. A statistic is ``equivalent`` only when
    that whole interval lies within the fixed ``nuisance_auc_margin`` of 0.5; ``detectable`` when
    the AUC itself lies outside it; ``not_shown_equivalent`` otherwise. The check passes only
    when every statistic is equivalent, there are at least ``min_windows`` windows, and the
    median relative amplitude error stays under ``nuisance_max_amplitude_error``. Failing to
    find a difference is not a pass, and too few windows are never one.
    """
    count = len(real)
    _require(count == len(surrogate), "one surrogate row per real window")
    margin = settings.nuisance_auc_margin
    why: list[str] = []
    if count < settings.min_windows:
        why.append(f"too few windows to say: {count} on-sheet windows, {settings.min_windows} needed")
    rng = np.random.default_rng([settings.bootstrap_seed, 7])
    draws = [rng.integers(0, count, count) for _ in range(settings.nuisance_replicates)] if count else []
    labels = np.concatenate([np.ones(count, dtype=bool), np.zeros(count, dtype=bool)])
    features: dict[str, Any] = {}
    for name in NUISANCE_STATISTICS:
        own, other = np.array([row[name] for row in real]), np.array([row[name] for row in surrogate])
        value = float(metrics.roc_auc(np.concatenate([own, other]), labels)) if count else None
        redrawn = [float(metrics.roc_auc(np.concatenate([own[index], other[index]]), labels)) for index in draws]
        interval = [float(v) for v in np.percentile(redrawn, (5, 95))] if redrawn else None
        if value is None or interval is None:
            verdict = "not_shown_equivalent"
        elif abs(value - 0.5) > margin:
            verdict = "detectable"
            why.append(f"detectable by {name}: AUC {value:.3f} of real against surrogate, allowed 0.5 +/- {margin}")
        elif abs(interval[0] - 0.5) > margin or abs(interval[1] - 0.5) > margin:
            verdict = "not_shown_equivalent"
            why.append(f"not shown equivalent on {name}: AUC {value:.3f}, 90% interval {interval[0]:.3f} to {interval[1]:.3f} over windows")
        else:
            verdict = "equivalent"
        features[name] = {
            "auc_of_real_against_surrogate": _rounded(value, 4),
            "p05_p95_over_windows": None if interval is None else [_rounded(v, 4) for v in interval],
            "median_real": _rounded(np.median(own)) if count else None,
            "median_surrogate": _rounded(np.median(other)) if count else None,
            "verdict": verdict,
        }
    errors = [report["relative_amplitude_error_median"] for report in reports]
    amplitude = float(np.median(errors)) if errors else None
    if amplitude is not None and amplitude > settings.nuisance_max_amplitude_error:
        why.append(f"relative amplitude error {amplitude:.4f} exceeds {settings.nuisance_max_amplitude_error}")
    return {
        "windows": count,
        "auc_margin_about_one_half": margin,
        "statistics": features,
        "relative_amplitude_error_median": _rounded(amplitude),
        "passed": not why,
        "why": why,
    }


# ------------------------------------------------------------------------------------------
# Detectors
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Detector:
    """One detector as the bench drives it.

    ``predict(stack, valid, *, reverse, eval_hw, tta)`` returns ``(probability, covered)`` on the
    stack's own raster. ``eval_hw`` marks where output is needed; an adapter may skip tiles that
    do not touch it, and must leave every pixel inside it exactly as a full read would.
    ``layer_span(depth)`` gives the first and last layer it reads from a stack that deep.
    """

    name: str
    kind: str
    context_px: int
    predict: Callable[..., tuple[np.ndarray, np.ndarray]]
    layer_span: Callable[[int], tuple[int, int]]


def unet_detector(
    name: str,
    predict_batch_for: Callable[[int], Callable[[np.ndarray], np.ndarray]],
    *,
    patch_size: int,
    stride: int,
    batch_size: int,
    context_px: int,
    input_depth: int = 17,
    workers: int = 4,
) -> Detector:
    """Family A (argus, reader): the centred window through ``flat_inference.sliding_window_predict``.

    ``predict_batch_for(tta)`` gives the batch callable for a test-time augmentation, as
    ``colab_blackwell_baseline.make_predict(entry, device, tta)`` builds it.
    """
    _require(context_px >= patch_size, f"{name}: context_px {context_px} is smaller than its {patch_size}-px tile")

    def predict(stack, valid, *, reverse=False, eval_hw=None, tta=1):
        window = dm.select_central_layers(stack, input_depth, reverse=False)
        valid_mask = np.asarray(valid, dtype=bool).copy()
        if eval_hw is None:
            maps, _ = fi.sliding_window_predict(
                window, predict_batch_for(int(tta)), patch_size=patch_size, stride=stride, batch_size=batch_size,
                reverse=bool(reverse), workers=workers,
            )
            return maps["reverse" if reverse else "forward"], valid_mask
        wanted = np.asarray(eval_hw, dtype=bool)
        full_h, full_w = stack.shape[1:]
        if not wanted.any():
            return np.zeros((full_h, full_w), dtype=np.float32), valid_mask
        all_origins = fi.tile_origins((full_h, full_w), patch_size, stride)
        kept_origins = [
            (y0, x0)
            for y0, x0 in all_origins
            if wanted[y0 : min(full_h, y0 + patch_size), x0 : min(full_w, x0 + patch_size)].any()
        ]
        if len(kept_origins) == len(all_origins):
            maps, _ = fi.sliding_window_predict(
                window, predict_batch_for(int(tta)), patch_size=patch_size, stride=stride, batch_size=batch_size,
                reverse=bool(reverse), workers=workers,
            )
            return maps["reverse" if reverse else "forward"], valid_mask
        if not kept_origins:
            return np.zeros((full_h, full_w), dtype=np.float32), valid_mask
        from concurrent.futures import ThreadPoolExecutor

        weight_map = (
            fi.hann_importance_map(patch_size)
            if stride < patch_size
            else np.ones((patch_size, patch_size), dtype=np.float32)
        )
        accumulator = fi.BlendAccumulator((full_h, full_w), weight_map)
        predict_fn = predict_batch_for(int(tta))

        def prepare(origin: tuple[int, int]) -> np.ndarray | None:
            y0, x0 = origin
            raw = fi.read_padded_patch(window, y0, x0, patch_size)
            return fi.robust_mad_normalize(raw) if raw.any() else None

        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            for first in range(0, len(kept_origins), max(1, int(batch_size))):
                chunk = kept_origins[first : first + max(1, int(batch_size))]
                prepared = list(pool.map(prepare, chunk))
                ready = [(origin, patch) for origin, patch in zip(chunk, prepared) if patch is not None]
                if not ready:
                    continue
                batch = np.stack([patch for _, patch in ready])[:, None]
                if reverse:
                    batch = np.ascontiguousarray(batch[:, :, ::-1])
                probs = np.asarray(predict_fn(batch))
                if probs.shape != (len(ready), patch_size, patch_size):
                    raise ValueError(f"predict returned shape {probs.shape}, expected {(len(ready), patch_size, patch_size)}")
                if not np.isfinite(probs).all():
                    raise ValueError("predict returned non-finite probabilities")
                for (y0, x0), tile in zip((origin for origin, _ in ready), probs):
                    accumulator.add(y0, x0, tile)
        return accumulator.finalize(), valid_mask

    return Detector(name, "unet", int(context_px), predict, lambda depth: unet_layer_span(depth, input_depth))


def v8in_detector(
    name: str, model: Any, *, stride: int, batch_size: int, context_px: int, blend_norm: str = "weight"
) -> Detector:
    """Family B: ``diverse_models.predict_v8in``."""
    tile, input_depth = int(model.tile_size), int(model.in_depth)
    _require(context_px >= tile, f"{name}: context_px {context_px} is smaller than its {tile}-px tile")

    def predict(stack, valid, *, reverse=False, eval_hw=None, tta=1):
        probability, covered = dm.predict_v8in(
            model, stack, valid_mask=valid, eval_mask=eval_hw, reverse=bool(reverse), stride=stride, batch_size=batch_size,
            blend_norm=blend_norm, tta=int(tta),
        )
        return probability, np.asarray(covered, dtype=bool) & np.asarray(valid, dtype=bool)

    return Detector(name, "v8in", int(context_px), predict, lambda depth: central_layer_span(depth, input_depth))


def hecate_detector(
    name: str, model: Any, *, src_spacing_um: float, stride: int, batch_size: int, context_px: int, precision: str = "bf16"
) -> Detector:
    """Family C: ``diverse_models.predict_hecate``, which resamples to the model's own spacing."""
    input_depth, tile, _ = (int(v) for v in model.patch_size)
    spacing, tolerance = float(model.sampling_um), 0.02  # the tolerance predict_hecate passes on
    resampled = abs(float(src_spacing_um) / spacing - 1.0) > tolerance
    native_tile = math.ceil(tile * spacing / float(src_spacing_um)) if resampled else tile
    _require(
        context_px >= native_tile,
        f"{name}: context_px {context_px} is smaller than its tile, {native_tile} px at {src_spacing_um} um",
    )

    def predict(stack, valid, *, reverse=False, eval_hw=None, tta=1):
        probability, covered = dm.predict_hecate(
            model, stack, src_spacing_um=float(src_spacing_um), valid_mask=valid, eval_mask=eval_hw, reverse=bool(reverse),
            stride=stride, batch_size=batch_size, precision=precision, tta=int(tta),
        )
        return probability, np.asarray(covered, dtype=bool) & np.asarray(valid, dtype=bool)

    def span(depth: int) -> tuple[int, int]:
        return slab_layer_span(depth, input_depth, src_spacing_um=src_spacing_um, dst_spacing_um=spacing, tolerance=tolerance)

    return Detector(name, "hecate", int(context_px), predict, span)


def studio_detector(
    name: str, model: Any, *, stride: int, batch_size: int, context_px: int, precision: str = "bf16"
) -> Detector:
    """The optional fourth family: ``diverse_models.predict_studio_softloss``."""
    tile, input_depth = int(model.tile_size), int(model.in_depth)
    _require(context_px >= tile, f"{name}: context_px {context_px} is smaller than its {tile}-px tile")

    def predict(stack, valid, *, reverse=False, eval_hw=None, tta=1):
        probability, covered = dm.predict_studio_softloss(
            model, stack, valid_mask=valid, eval_mask=eval_hw, reverse=bool(reverse), stride=stride, batch_size=batch_size,
            precision=precision, tta=int(tta),
        )
        return probability, np.asarray(covered, dtype=bool) & np.asarray(valid, dtype=bool)

    def span(depth: int) -> tuple[int, int]:
        # predict_studio_softloss samples its planes with equal spacings and a tolerance of 1: no resampling.
        return slab_layer_span(depth, input_depth, src_spacing_um=1.0, dst_spacing_um=1.0, tolerance=1.0)

    return Detector(name, "studio", int(context_px), predict, span)


def reference_texture_detector(
    name: str = "reference_texture",
    *,
    context_px: int = 32,
    layers: int = 16,
    sigma_fine_px: float = 1.5,
    sigma_coarse_px: float = 6.0,
    threshold_sd: float = 1.0,
    slope: float = 4.0,
) -> Detector:
    """A shape-blind rule with nothing learned: the positive-sensitivity control of the scramble arm.

    It takes the later half of the centred layers minus the earlier half, passes that depth
    contrast through an isotropic band (a difference of Gaussians), and fires where the result
    stands ``threshold_sd`` standard deviations above its own mean on the footprint. Every step
    before the threshold is linear and the same at every pixel and in every direction, so the
    rule cannot see a shape or an orientation. A phase scramble keeps the mean and the variance
    of that band-passed contrast and makes it Gaussian, for which the share above the mean plus
    one standard deviation is about 16%. On a window whose contrast is sparse (a few strong
    strokes) the native share is smaller, so this rule fires more on the surrogate, not less. It
    must not fire much less: if it does, the surrogate silences even a rule that needs no shape,
    and a learned detector's silence there means nothing.

    This control is weak by construction and is not the only one. The rule scales itself to the
    stack it is given, so it cannot notice a surrogate that has lost texture energy evenly; the
    amplitude error in the nuisance check is what catches that.
    """
    radius = math.ceil(4.0 * sigma_coarse_px)
    _require(context_px >= radius, f"{name}: context_px {context_px} is smaller than the band's reach of {radius} px")
    _require(layers >= 2 and layers % 2 == 0, f"{name}: an even number of layers is needed")

    def predict(stack, valid, *, reverse=False, eval_hw=None, tta=1):
        valid = np.asarray(valid, dtype=bool)
        window = dm.select_central_layers(stack, layers, reverse=bool(reverse)).astype(np.float32)
        contrast = window[layers // 2 :].mean(axis=0) - window[: layers // 2].mean(axis=0)
        if not valid.any():
            return np.zeros(valid.shape, dtype=np.float32), valid.copy()
        filled = np.where(valid, contrast, contrast[valid].mean()).astype(np.float64)
        band = ndimage.gaussian_filter(filled, sigma_fine_px, mode="nearest", truncate=4.0) - ndimage.gaussian_filter(
            filled, sigma_coarse_px, mode="nearest", truncate=4.0
        )
        inside = interior(valid, radius)
        own = band[inside] if inside.any() else band[valid]
        spread = float(own.std())
        score = (band - float(own.mean())) / spread if spread > 0 else np.zeros_like(band)
        probability = 1.0 / (1.0 + np.exp(-slope * (score - threshold_sd)))
        return np.where(valid, probability, 0.0).astype(np.float32), valid.copy()

    return Detector(name, "reference", int(context_px), predict, lambda depth: central_layer_span(depth, layers))


# ------------------------------------------------------------------------------------------
# Support
# ------------------------------------------------------------------------------------------


def interior_on_native(valid: np.ndarray, perturbation: Perturbation, margin: int, settings: Settings) -> np.ndarray:
    """Native pixels with a whole square of ``margin`` in the frame the detector sees under ``perturbation``."""
    inside = interior(frame_valid(valid, perturbation, settings), margin)
    if not perturbation.geometric:
        return inside
    return pull(inside.astype(np.float32), perturbation.warp, order=1) >= settings.mask_threshold


def geometric_support(
    valid: np.ndarray, region: np.ndarray, perturbations: Sequence[Perturbation], margin: int, settings: Settings
) -> tuple[np.ndarray, dict[str, int]]:
    """Pixels of ``region`` with a whole square of ``margin`` under every arm, before any read.

    Needs no inference, so it bounds what a run can score. Also returns, per arm, how many
    pixels of the region it alone leaves without that square.
    """
    valid = np.asarray(valid, dtype=bool)
    region = np.asarray(region, dtype=bool) & valid
    native = interior(valid, margin)
    support = region & native
    without: dict[str, int] = {}
    for perturbation in perturbations:
        inside = native if perturbation.warp is None else interior_on_native(valid, perturbation, margin, settings)
        without[perturbation.id] = int((region & ~inside).sum())
        support &= inside
    return support, without


def supervised_clusters(region: np.ndarray, merge_px: int) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """``region`` split into clusters: parts within ``merge_px`` of each other share one.

    Returns the label image (0 off the region) and each cluster's ``(row0, row1, col0, col1)``.
    """
    region = np.asarray(region, dtype=bool)
    labels, _ = ndimage.label(grow(region, max(int(merge_px) // 2, 0)), structure=_STRUCTURE8)
    labels[~region] = 0
    boxes = [
        (box[0].start, box[0].stop, box[1].start, box[1].stop) for box in ndimage.find_objects(labels) if box is not None
    ]
    return labels, boxes


def reach_factor(perturbations: Iterable[Perturbation]) -> float:
    """Largest displacement, per pixel of distance from the centre, that any warp makes."""
    factor = 0.0
    for perturbation in perturbations:
        kind = ROUNDTRIP.get(perturbation.kind, perturbation.kind)
        angle = math.radians(abs(perturbation.value))
        if kind == "rotate":
            factor = max(factor, 2.0 * math.sin(angle / 2.0))
        elif kind == "shear":
            factor = max(factor, math.tan(angle))
    return factor


def crop_box(
    box: tuple[int, int, int, int],
    raster_hw: tuple[int, int],
    perturbations: Sequence[Perturbation],
    context_px: int,
    settings: Settings,
    *,
    extra_px: int = 16,
) -> tuple[int, int, int, int]:
    """The crop that gives a cluster its context under every warp, clipped to the raster.

    The warps turn about the crop's own centre, so the cluster needs the context plus as far as
    its farthest pixel moves. Whether that was enough is measured, by the support.
    """
    row0, row1, col0, col1 = box
    height, width = raster_hw
    factor = reach_factor(perturbations)
    base = int(context_px) + 2 * settings.edge_erosion_px + int(extra_px) + 1
    pad = base
    for _ in range(4):
        top, bottom = max(0, row0 - pad), min(height, row1 + pad)
        left, right = max(0, col0 - pad), min(width, col1 + pad)
        centre = ((top + bottom - 1) / 2.0, (left + right - 1) / 2.0)
        reach = max(math.hypot(r - centre[0], c - centre[1]) for r in (row0, row1 - 1) for c in (col0, col1 - 1))
        needed = base + math.ceil(reach * factor)
        if needed <= pad:
            break
        pad = needed
    return top, bottom, left, right


# ------------------------------------------------------------------------------------------
# Reads of a crop
# ------------------------------------------------------------------------------------------


def perturb(stack: np.ndarray, valid: np.ndarray, perturbation: Perturbation, settings: Settings) -> dict[str, Any]:
    """What a detector is given under a crop arm: ``stack``, ``valid``, ``reverse`` and ``tta``."""
    valid = np.asarray(valid, dtype=bool)
    out: dict[str, Any] = {"stack": stack, "valid": valid, "reverse": False, "tta": perturbation.tta}
    kind = perturbation.kind
    _require(not perturbation.on_windows and perturbation.built, f"{perturbation.id}: not an arm that reads a crop")
    if kind in GEOMETRIC:
        out["stack"], out["valid"] = warp_stack(stack, valid, perturbation.warp, settings)
    elif kind in ROUNDTRIP:
        out["stack"], out["valid"] = roundtrip_stack(stack, valid, perturbation.warp, settings)
    elif kind == "z_shift":
        out["stack"] = shift_depth(stack, perturbation.layers)
    elif kind == "reverse_depth":
        out["reverse"] = True
    return out


def _components(probability: np.ndarray, inside: np.ndarray, settings: Settings) -> dict[str, int]:
    labels, count = ndimage.label((probability >= settings.component_threshold) & inside, structure=_STRUCTURE8)
    sizes = np.bincount(labels.ravel())[1:] if count else np.zeros(0, dtype=np.int64)
    large = sizes[sizes >= settings.component_min_px]
    return {"count": int(large.size), "px": int(large.sum()), "largest_px": int(large.max()) if large.size else 0}


def _blocks(mask: np.ndarray, origin: tuple[int, int], raster_width: int, side: int) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    across = math.ceil(max(int(raster_width), mask.shape[1] + origin[1]) / side)
    return ((rows + origin[0]) // side) * across + (cols + origin[1]) // side


def run_crop(
    stack: np.ndarray,
    valid: np.ndarray,
    detectors: Sequence[Detector],
    perturbations: Sequence[Perturbation],
    settings: Settings,
    *,
    region: np.ndarray | None = None,
    ink: np.ndarray | None = None,
    block_px: int = 428,
    origin: tuple[int, int] = (0, 0),
    raster_width: int = 0,
    on_map: Callable[[str, str, np.ndarray], None] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Every detector's read of one crop under every crop arm, reduced to the pixels scored.

    Returns one read per detector name. A read holds, as vectors over its common interior
    support inside ``region``: ``prediction`` per arm, ``roundtrip`` (the native prediction warped
    and unwarped, per warp, for the geometry check), ``ink``, ``stroke`` (the 8-connected pieces
    of labelled ink, numbered from 1) and ``block`` (the bootstrap block each pixel falls in, of
    side ``block_px`` on the whole raster). ``interior_prediction`` holds the identity and the
    reversed read on the label-free interior: footprint pixels at least ``interior_margin_px``
    (and the detector's context) from anything invalid, in every frame. ``components`` counts
    the connected pieces at ``component_threshold`` there. ``skipped`` gives the reason for each
    read that was not made, and ``support`` is the support as a mask on the crop.

    A perturbed stack is built once and shared by the detectors, the identity is read first, and
    no full-size map is kept: ``on_map(detector, arm, probability)`` is handed each native-grid
    map as it is made. Arms that read windows, and arms that are not built, are not read here.
    """
    _require(stack.ndim == 3 and stack.dtype == np.uint8, "a stack must be uint8 [Z, H, W]")
    valid = np.asarray(valid, dtype=bool)
    _require(valid.shape == stack.shape[1:], "the valid mask must match the stack's raster")
    region = valid if region is None else np.asarray(region, dtype=bool)
    _require(region.shape == valid.shape, "the region must match the stack's raster")
    _require(ink is None or np.asarray(ink).shape == valid.shape, "labels must match the stack's raster")
    _require(len({d.name for d in detectors}) == len(detectors), "detector names must be unique")
    stack = np.where(valid, stack, 0).astype(np.uint8)  # one footprint for every arm
    depth = stack.shape[0]
    arms = [p for p in perturbations if not p.on_windows and p.built]
    baseline = identity_of(arms)
    ordered = [baseline, *(p for p in arms if p.id != baseline.id)]
    label_free = ("identity", "reverse_depth")
    state: dict[str, dict[str, Any]] = {}
    for detector in detectors:
        support, without = geometric_support(valid, region, arms, detector.context_px, settings)
        inside, _ = geometric_support(valid, valid, arms, max(detector.context_px, settings.interior_margin_px), settings)
        state[detector.name] = {
            "context_px": detector.context_px,
            "layer_span": list(detector.layer_span(depth)),
            "geometric": support,
            "without_context": without,
            "interior": inside,
            "kept": np.ones(int(support.sum()), dtype=bool),
            "interior_kept": np.ones(int(inside.sum()), dtype=bool),
            "prediction": {},
            "interior_prediction": {},
            "components": {},
            "roundtrip": {},
            "skipped": {},
        }
    for perturbation in ordered:
        ready = []
        for detector in detectors:
            read = state[detector.name]
            if not read["geometric"].any():
                read["skipped"][perturbation.id] = "no pixel of the region has whole context"
            elif baseline.id in read["skipped"]:
                read["skipped"][perturbation.id] = "the identity read was skipped"
            elif perturbation.kind == "z_shift" and not shift_feasible(tuple(read["layer_span"]), perturbation.layers, depth):
                low, high = read["layer_span"]
                read["skipped"][perturbation.id] = (
                    f"layers {low + perturbation.layers}..{high + perturbation.layers} leave the {depth}-layer stack"
                )
            else:
                ready.append(detector)
        if not ready:
            continue
        given = perturb(stack, valid, perturbation, settings)
        for detector in ready:
            read = state[detector.name]
            needed = read["geometric"] | read["interior"] if perturbation.kind in label_free else read["geometric"]
            wanted = grow(needed, settings.eval_dilation_px)
            if perturbation.geometric:
                moved = pull(wanted.astype(np.float32), perturbation.warp.inverse(), order=1) > 0.0
                wanted = grow(moved, settings.eval_dilation_px)
            probability, covered = detector.predict(
                given["stack"], given["valid"], reverse=given["reverse"], eval_hw=wanted, tta=given["tta"]
            )
            probability = np.asarray(probability, dtype=np.float32)
            covered = np.asarray(covered, dtype=bool)
            _require(
                probability.shape == valid.shape and covered.shape == valid.shape,
                f"{detector.name}: a read must return maps on the stack's raster",
            )
            _require(bool(np.isfinite(probability).all()), f"{detector.name}: non-finite probabilities")
            covered = covered & given["valid"]
            if perturbation.geometric:
                probability = pull(probability, perturbation.warp, order=settings.prediction_order)
                covered = pull(covered.astype(np.float32), perturbation.warp, order=1) >= settings.mask_threshold
            probability = np.clip(probability, 0.0, 1.0)
            read["prediction"][perturbation.id] = probability[read["geometric"]]
            read["kept"] &= covered[read["geometric"]]
            if perturbation.kind in label_free:
                read["interior_prediction"][perturbation.id] = probability[read["interior"]]
                read["interior_kept"] &= covered[read["interior"]]
                read["components"][perturbation.id] = _components(probability, read["interior"] & covered, settings)
            if perturbation.kind == "identity":
                for other in arms:
                    if other.geometric:
                        there_and_back = roundtrip_prediction(probability, other.warp, settings.prediction_order)
                        read["roundtrip"][other.id] = there_and_back[read["geometric"]]
            if on_map is not None:
                on_map(detector.name, perturbation.id, probability)
            if log is not None:
                log(f"{detector.name} {perturbation.id}: read")
    side = max(int(block_px), 1)
    strokes, count = (None, 0) if ink is None else ndimage.label(np.asarray(ink, dtype=bool), structure=_STRUCTURE8)
    depth_in_region = ndimage.distance_transform_edt(region & valid).astype(np.float32)
    reads: dict[str, dict[str, Any]] = {}
    for name, read in state.items():
        kept, geometric, inside_kept = read["kept"], read["geometric"], read["interior_kept"]
        support = geometric.copy()
        support[geometric] = kept
        inside = read["interior"].copy()
        inside[read["interior"]] = inside_kept
        reads[name] = {
            "context_px": read["context_px"],
            "layer_span": read["layer_span"],
            "geometric_support_px": int(geometric.sum()),
            "without_context": read["without_context"],
            "support": support,
            "px": int(kept.sum()),
            "prediction": {key: vector[kept] for key, vector in read["prediction"].items()},
            "roundtrip": {key: vector[kept] for key, vector in read["roundtrip"].items() if key in read["prediction"]},
            "interior_px": int(inside_kept.sum()),
            "interior_prediction": {key: vector[inside_kept] for key, vector in read["interior_prediction"].items()},
            "interior_block": _blocks(inside, origin, raster_width, side),
            "components": read["components"],
            "skipped": read["skipped"],
            "edge_distance": depth_in_region[support],
            "ink": None if ink is None else np.asarray(ink, dtype=bool)[support],
            "stroke": None if strokes is None else strokes[support],
            "strokes": int(count),
            "block": _blocks(support, origin, raster_width, side),
        }
    return reads


def census_crop(
    valid: np.ndarray,
    region: np.ndarray,
    perturbations: Sequence[Perturbation],
    context_px: int,
    settings: Settings,
    *,
    ink: np.ndarray | None = None,
    block_px: int = 428,
    origin: tuple[int, int] = (0, 0),
    raster_width: int = 0,
) -> dict[str, Any]:
    """What a crop can give a detector of ``context_px`` before anything is read: a read's shape, no predictions.

    The support here is the geometric one, which coverage can only shrink, so the counts bound a
    run from above.
    """
    arms = [p for p in perturbations if not p.on_windows and p.built]
    support, without = geometric_support(valid, region, arms, context_px, settings)
    inside, _ = geometric_support(valid, valid, arms, max(context_px, settings.interior_margin_px), settings)
    strokes, count = (None, 0) if ink is None else ndimage.label(np.asarray(ink, dtype=bool), structure=_STRUCTURE8)
    side = max(int(block_px), 1)
    return {
        "context_px": int(context_px),
        "geometric_support_px": int(support.sum()),
        "without_context": without,
        "support": support,
        "px": int(support.sum()),
        "prediction": {},
        "roundtrip": {},
        "interior_px": int(inside.sum()),
        "interior_prediction": {},
        "interior_block": _blocks(inside, origin, raster_width, side),
        "components": {},
        "skipped": {},
        "edge_distance": ndimage.distance_transform_edt(np.asarray(region, dtype=bool) & np.asarray(valid, dtype=bool)).astype(np.float32)[support],
        "ink": None if ink is None else np.asarray(ink, dtype=bool)[support],
        "stroke": None if strokes is None else strokes[support],
        "strokes": int(count),
        "block": _blocks(support, origin, raster_width, side),
    }


# ------------------------------------------------------------------------------------------
# Reads of on-sheet windows (the scramble arm)
# ------------------------------------------------------------------------------------------


def window_side_for(detector: Detector, sides: Sequence[int], settings: Settings) -> int | None:
    """The smallest window that leaves this detector a core of ``min_core_px`` with whole context."""
    fitting = [int(side) for side in sides if int(side) >= 2 * detector.context_px + settings.min_core_px]
    return min(fitting) if fitting else None


def _read_core(detector: Detector, stack: np.ndarray, core: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    probability, covered = detector.predict(stack, np.ones(core.shape, dtype=bool), reverse=False, eval_hw=wanted, tta=1)
    _require(bool(np.asarray(covered, dtype=bool)[core].all()), f"{detector.name}: a window's core was not covered")
    return np.clip(np.asarray(probability, dtype=np.float32)[core], 0.0, 1.0)


def run_windows(
    windows: Sequence[np.ndarray],
    detectors: Sequence[Detector],
    perturbations: Sequence[Perturbation],
    settings: Settings,
    *,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Every detector's read of on-sheet windows, native and under each window arm and seed.

    Each window is a canvas of its own with nothing invalid in it, and a detector is counted on
    the core where its whole context lies inside the window. An arm with ``seeds`` of ``n`` is
    drawn ``n`` times per window, independently. Returns ``statistics`` (per arm, per window, one
    row per seed; the native windows under ``"native"``), ``reports`` (what storage did to each
    surrogate) and ``detectors`` (per name: ``native``, one core vector per window, and ``arms``,
    per arm and window one core vector per seed).
    """
    arms = [p for p in perturbations if p.on_windows]
    statistics: dict[str, list[Any]] = {"native": [], **{p.id: [] for p in arms}}
    reports: dict[str, list[dict[str, Any]]] = {p.id: [] for p in arms}
    reads: dict[str, dict[str, Any]] = {d.name: {"native": [], "arms": {p.id: [] for p in arms}, "px": 0} for d in detectors}
    for index, window in enumerate(windows):
        _require(window.ndim == 3 and window.dtype == np.uint8, "a window must be uint8 [Z, P, Q]")
        _require(bool((window.max(axis=0) > 0).all()), "a window must lie wholly on the sheet: it has an all-zero column")
        statistics["native"].append(window_statistics(window))
        given: dict[str, list[np.ndarray]] = {}
        plain: dict[tuple[float, int], np.ndarray] = {}
        for perturbation in sorted(arms, key=lambda p: p.kind == "histogram_only"):
            rows = []
            for draw in range(perturbation.seeds):
                seed = int(perturbation.value) + 7919 * draw + index
                if perturbation.kind == "histogram_only":
                    stack, report = histogram_only(window, plain[(perturbation.value, draw)], seed)
                else:
                    stack, report = surrogate_window(window, perturbation.kind, seed=seed, iterations=perturbation.iterations)
                    if perturbation.kind == "phase_scramble_increment":
                        plain[(perturbation.value, draw)] = stack
                given.setdefault(perturbation.id, []).append(stack)
                rows.append(window_statistics(stack))
                reports[perturbation.id].append({"window": index, "draw": draw, **report})
            statistics[perturbation.id].append(rows)
        for detector in detectors:
            core = interior(np.ones(window.shape[1:], dtype=bool), detector.context_px)
            if not core.any():
                continue
            read = reads[detector.name]
            wanted = grow(core, settings.eval_dilation_px)
            read["native"].append(_read_core(detector, window, core, wanted))
            for name, stacks in given.items():
                read["arms"][name].append([_read_core(detector, stack, core, wanted) for stack in stacks])
            read["px"] += int(core.sum())
            if log is not None:
                log(f"{detector.name} window {index}: read")
    return {"windows": len(windows), "statistics": statistics, "reports": reports, "detectors": reads}


def scramble_rows(read: dict[str, Any], perturbations: Sequence[Perturbation], settings: Settings) -> dict[str, Any] | None:
    """One detector's scramble arm, window by window: how often it fires natively and on each kind of copy.

    The unit is the window. Several seeds of one window are averaged within it, and what is
    reported per arm is each window's rate, its difference from the same window's native rate,
    and their means. These are descriptive effect sizes.
    """
    if not read["px"]:
        return None
    at = f"{settings.threshold:.2f}"

    def rate(vector: np.ndarray) -> float:
        return float((vector >= settings.threshold).mean())

    native = [rate(vector) for vector in read["native"]]
    rows: dict[str, Any] = {}
    for perturbation in perturbations:
        per_window = read["arms"].get(perturbation.id)
        if not per_window:
            continue
        seeds = [[rate(vector) for vector in draws] for draws in per_window]
        means = [float(np.mean(values)) for values in seeds]
        mean, native_mean = float(np.mean(means)), float(np.mean(native))
        change = max(float(np.abs(vector - read["native"][w]).max()) for w, draws in enumerate(per_window) for vector in draws)
        rows[perturbation.id] = {
            "kind": perturbation.kind,
            f"positive_rate@{at}": _rounded(mean),
            "per_window": [_rounded(value) for value in means],
            "per_window_minus_native": [_rounded(value - own) for value, own in zip(means, native, strict=True)],
            "largest_spread_between_seeds_of_one_window": _rounded(max(max(values) - min(values) for values in seeds)),
            "positive_rate_ratio_to_native": _rounded(mean / native_mean) if native_mean > 0 else None,
            "max_abs_change_from_native": _rounded(change),
        }
    shams = [row for row in rows.values() if row["kind"] == "phase_scramble_sham"]
    return {
        "core_px": int(read["px"]),
        "windows": len(native),
        "native": {f"positive_rate@{at}": _rounded(np.mean(native)), "per_window": [_rounded(value) for value in native]},
        "rows": rows,
        "sham_gives_back_the_native_read": bool(shams)
        and all(row["max_abs_change_from_native"] <= settings.sham_max_abs_change for row in shams),
    }


def scramble_arm_verdict(
    window_run: dict[str, Any], perturbations: Sequence[Perturbation], reference: str, settings: Settings
) -> dict[str, Any]:
    """Which scramble rows of one window size can be read at all, and how each may be read.

    A surrogate arm is valid when its nuisance check passes, the zero-phase sham gives back the
    reference detector's native read, and the reference detector's positive-rate ratio under that
    arm is at least ``reference_ratio_min``. A detector's own row also needs its own sham to give
    its read back.
    A valid row then reads ``keeps_firing`` (its ratio is at least the band's lower edge),
    ``inconclusive_for_shape_sensitivity`` (it went quiet, and the histogram-only arm, which moves
    nothing, already takes ``histogram_veto_share`` of that drop) or ``quiet_on_the_surrogate``.
    It never reads shape-specific. A surrogate has no fibres either, and it spreads a sheet's
    few strong strokes into an even field, so a rule that thresholds contrast pixel by pixel,
    with no notion of shape, goes quiet on it as well.

    ``decision`` is for the planning hypothesis about surrogates. It is ``HOLD`` when no
    surrogate arm is valid, so nothing can be said, and ``INCONCLUSIVE`` otherwise. This version
    cannot confirm: that needs a paired test over at least six windows, a lower bound on the
    rate at the level of windows and an equivalence interval on the histogram-only arm, and
    none of the three is built.
    """
    arms = [p for p in perturbations if p.kind in SURROGATES]
    rows = {name: scramble_rows(read, perturbations, settings) for name, read in window_run["detectors"].items()}
    reference_rows = rows.get(reference)
    statistics = window_run["statistics"]
    verdicts: dict[str, Any] = {}
    for perturbation in arms:
        averaged = [{name: float(np.mean([row[name] for row in draws])) for name in NUISANCE_STATISTICS} for draws in statistics[perturbation.id]]
        check = nuisance_check(statistics["native"], averaged, window_run["reports"][perturbation.id], settings)
        why = list(check["why"])
        ratio = None
        if reference_rows is None:
            why.append(f"the reference detector {reference!r} read no window")
        else:
            if not reference_rows["sham_gives_back_the_native_read"]:
                why.append("the zero-phase sham does not give back the reference detector's native read")
            ratio = reference_rows["rows"].get(perturbation.id, {}).get("positive_rate_ratio_to_native")
            if ratio is None or ratio < settings.reference_ratio_min:
                why.append(
                    f"the reference detector's positive-rate ratio is {ratio}, under {settings.reference_ratio_min}: "
                    "this surrogate cannot show a texture-driven detector"
                )
        verdicts[perturbation.id] = {
            "valid": not why,
            "why": why,
            "nuisance_check": check,
            "reference_positive_rate_ratio": ratio,
            "reference_ratio_floor": settings.reference_ratio_min,
        }
    veto = {p.value: p.id for p in perturbations if p.kind == "histogram_only"}
    for own in rows.values():
        if own is None:
            continue
        for perturbation in arms:
            row = own["rows"].get(perturbation.id)
            if row is None:
                continue
            row["valid"] = bool(verdicts[perturbation.id]["valid"] and own["sham_gives_back_the_native_read"])
            ratio = row["positive_rate_ratio_to_native"]
            if not row["valid"] or ratio is None:
                row["reading"] = "invalid"
            elif ratio >= settings.reference_ratio_min:
                row["reading"] = "keeps_firing"
            else:
                row["reading"] = "quiet_on_the_surrogate"
                moved_nothing = own["rows"].get(veto.get(perturbation.value) if perturbation.kind == "phase_scramble_increment" else None)
                if moved_nothing is not None and moved_nothing["positive_rate_ratio_to_native"] is not None:
                    share = (1.0 - moved_nothing["positive_rate_ratio_to_native"]) / (1.0 - ratio)
                    row["histogram_only_share_of_the_drop"] = _rounded(share)
                    if share >= settings.histogram_veto_share:
                        row["reading"] = "inconclusive_for_shape_sensitivity"
    usable = any(verdict["valid"] for verdict in verdicts.values())
    return {
        "windows": window_run["windows"],
        "decision": "INCONCLUSIVE" if usable else "HOLD",
        "decision_note": (
            "This version cannot confirm the surrogate hypothesis: a paired test over at least six windows, a window-level lower "
            "bound on the rate and an equivalence interval on the histogram-only arm are not built."
            if usable
            else "No surrogate arm is valid on these windows, so nothing can be said about what fires on them."
        ),
        "arms": verdicts,
        "detectors": rows,
        "reading": READING_THE_SCRAMBLE_ROWS,
    }


# ------------------------------------------------------------------------------------------
# From crops to pooled vectors
# ------------------------------------------------------------------------------------------


def pool(crops: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Several crops' vectors as one, with strokes numbered apart. Blocks are the raster's already."""
    _require(bool(crops), "nothing to pool")
    labelled = [crop["ink"] is not None for crop in crops]
    _require(all(labelled) or not any(labelled), "a target is labelled on all of its crops or on none")
    skipped: dict[str, str] = {}
    for crop in crops:
        skipped.update(crop["skipped"])

    def joined(key: str) -> dict[str, np.ndarray]:
        return {
            name: np.concatenate([c[key][name] for c in crops])
            for name in crops[0][key]
            if name not in skipped and all(name in c[key] for c in crops)
        }

    components: dict[str, dict[str, int]] = {}
    for crop in crops:
        for name, row in crop["components"].items():
            total = components.setdefault(name, {"count": 0, "px": 0, "largest_px": 0})
            total["count"] += row["count"]
            total["px"] += row["px"]
            total["largest_px"] = max(total["largest_px"], row["largest_px"])
    out: dict[str, Any] = {
        "px": sum(crop["px"] for crop in crops),
        "interior_px": sum(crop["interior_px"] for crop in crops),
        "skipped": skipped,
        "prediction": joined("prediction"),
        "interior_prediction": joined("interior_prediction"),
        "roundtrip": joined("roundtrip"),
        "components": components,
        "block": np.concatenate([crop["block"] for crop in crops]),
        "edge_distance": np.concatenate([crop["edge_distance"] for crop in crops]),
        "interior_block": np.concatenate([crop["interior_block"] for crop in crops]),
        "ink": None,
        "stroke": None,
    }
    if all(labelled):
        strokes, offset = [], 0
        for crop in crops:
            strokes.append(np.where(crop["stroke"] > 0, crop["stroke"] + offset, 0))
            offset += crop["strokes"]
        out["ink"] = np.concatenate([c["ink"] for c in crops])
        out["stroke"] = np.concatenate(strokes)
    return out


# ------------------------------------------------------------------------------------------
# Scores
# ------------------------------------------------------------------------------------------


@dataclass
class Measured:
    """A number and what it did when the sheet's blocks were redrawn."""

    value: float | None
    draws: np.ndarray | None = None

    def interval(self) -> list[float] | None:
        if self.draws is None or self.value is None:
            return None
        finite = self.draws[np.isfinite(self.draws)]
        return [_rounded(v) for v in np.percentile(finite, (5, 95))] if finite.size else None

    def as_dict(self) -> dict[str, Any]:
        return {"value": _rounded(self.value), "p05_p95": self.interval()}

    def minus(self, other: Measured) -> Measured:
        if self.value is None or other.value is None:
            return Measured(None)
        draws = None if self.draws is None or other.draws is None else self.draws - other.draws
        return Measured(self.value - other.value, draws)

    def over(self, other: Measured) -> Measured:
        if self.value is None or other.value is None or other.value == 0:
            return Measured(None)
        draws = None
        if self.draws is not None and other.draws is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                draws = np.where(other.draws != 0, self.draws / np.where(other.draws != 0, other.draws, 1.0), np.nan)
        return Measured(self.value / other.value, draws)


def mean_of(parts: Sequence[Measured]) -> Measured:
    """The mean of several measurements; its draws are the means of theirs, taken draw by draw."""
    if not parts or any(part.value is None for part in parts):
        return Measured(None)
    draws = None
    if all(part.draws is not None for part in parts):
        draws = np.mean([part.draws for part in parts], axis=0)
    return Measured(float(np.mean([part.value for part in parts])), draws)


class BlockDraws:
    """One set of bootstrap draws of a sheet's blocks, shared by every read so that differences are paired."""

    def __init__(self, block: np.ndarray, settings: Settings, *, salt: int = 0) -> None:
        self.ids, self.index = np.unique(np.asarray(block, dtype=np.int64), return_inverse=True)
        self.count = int(self.ids.size)
        self.weights: np.ndarray | None = None
        if settings.bootstrap_replicates > 0 and self.count >= 2:
            rng = np.random.default_rng([settings.bootstrap_seed, int(salt)])
            chances = np.full(self.count, 1.0 / self.count)
            self.weights = rng.multinomial(self.count, chances, size=settings.bootstrap_replicates).astype(np.float64)

    def _sums(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.index, weights=values.astype(np.float64), minlength=self.count)

    def _histograms(self, scores: np.ndarray, where: np.ndarray) -> np.ndarray:
        codes = np.minimum((scores[where].astype(np.float64) * _HISTOGRAM_BINS).astype(np.int64), _HISTOGRAM_BINS - 1)
        flat = np.bincount(self.index[where] * _HISTOGRAM_BINS + codes, minlength=self.count * _HISTOGRAM_BINS)
        return flat.reshape(self.count, _HISTOGRAM_BINS).astype(np.float64)

    def auc(self, prediction: np.ndarray, ink: np.ndarray) -> Measured:
        """AUC, with draws from scores binned to 1024 levels."""
        value = metrics.roc_auc(prediction, ink)
        if value is None or self.weights is None:
            return Measured(value)
        positive = self.weights @ self._histograms(prediction, ink)
        negative = self.weights @ self._histograms(prediction, ~ink)
        below = np.cumsum(negative, axis=-1) - negative
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = (positive * (below + 0.5 * negative)).sum(axis=-1) / (positive.sum(axis=-1) * negative.sum(axis=-1))
        return Measured(float(value), draws)

    def rate(self, hot: np.ndarray) -> Measured:
        value = float(hot.mean()) if hot.size else None
        if value is None or self.weights is None:
            return Measured(value)
        return Measured(value, (self.weights @ self._sums(hot)) / (self.weights @ self._sums(np.ones(hot.shape))))

    def pearson(self, first: np.ndarray, second: np.ndarray) -> Measured:
        value = metrics.pearson(first, second, np.ones(first.shape, dtype=bool))
        if value is None or self.weights is None:
            return Measured(value)
        x, y = first.astype(np.float64), second.astype(np.float64)
        n, sx, sy = (self.weights @ self._sums(v) for v in (np.ones(x.shape), x, y))
        sxx, syy, sxy = (self.weights @ self._sums(v) for v in (x * x, y * y, x * y))
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
        return Measured(float(value), draws)


def support_counts(pooled: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """How much there is to score: pixels, blocks, and for a labelled target ink, blank and strokes."""
    counts: dict[str, Any] = {
        "px": int(pooled["px"]),
        "bootstrap_blocks": int(np.unique(pooled["block"]).size),
        "labelled": pooled["ink"] is not None,
    }
    if pooled["ink"] is not None:
        ink, stroke = pooled["ink"], pooled["stroke"]
        counts["geometry_only_null_auc_of_distance_to_the_supervision_edge"] = _rounded(
            metrics.roc_auc(pooled["edge_distance"], ink) if ink.any() and not ink.all() else None, 4
        )
        counts["geometry_only_null_note"] = "Read every AUC on this support against this null, not against 0.5: it uses no CT at all."

        sizes = np.bincount(stroke[ink], minlength=1)[1:] if ink.any() else np.zeros(0, dtype=np.int64)
        counts.update(
            ink_px=int(ink.sum()),
            blank_px=int((~ink).sum()),
            strokes_touching_the_support=int((sizes > 0).sum()),
            strokes_of_min_px=int((sizes >= settings.stroke_min_px).sum()),
        )
    return counts


def evaluable(counts: dict[str, Any], settings: Settings) -> tuple[bool, list[str]]:
    """Whether the support carries enough to report a score, and what is missing if not."""
    short: list[str] = []
    if not counts["labelled"]:
        if counts["px"] < settings.min_unlabelled_px:
            short.append(f"{counts['px']} px on the support, {settings.min_unlabelled_px} needed")
        return not short, short
    for key, floor, what in (
        ("ink_px", settings.min_ink_px, "labelled ink px"),
        ("blank_px", settings.min_blank_px, "labelled blank px"),
        ("strokes_of_min_px", settings.min_strokes, f"strokes of {settings.stroke_min_px} px or more"),
    ):
        if counts[key] < floor:
            short.append(f"{counts[key]} {what} on the support, {floor} needed")
    return not short, short


def logit_summary(prediction: np.ndarray) -> dict[str, float | None] | None:
    """Mean, spread and three percentiles of the logit, with probabilities held off 0 and 1 by 1e-6."""
    if prediction.size == 0:
        return None
    held = np.clip(prediction.astype(np.float64), _LOGIT_FLOOR, 1.0 - _LOGIT_FLOOR)
    logit = np.log(held / (1.0 - held))
    p10, p50, p90 = np.percentile(logit, (10, 50, 90))
    return {
        "mean": _rounded(logit.mean(), 4),
        "std": _rounded(logit.std(), 4),
        "p10": _rounded(p10, 4),
        "p50": _rounded(p50, 4),
        "p90": _rounded(p90, 4),
    }


def recall_at_blank_rate(ink_scores: np.ndarray, blank_scores: np.ndarray, rate: float) -> float | None:
    """Recall at exactly ``rate`` of the labelled blank, on the 8-bit map, ties split in proportion.

    The same rule as ``recall_from_samples`` in Codex's w040 affine controls
    (``score_interventions.py``): scores are stored as upstream stores them (``to_uint8``), blank
    pixels are counted down from the brightest value until the budget is passed, and the value
    at which it is passed gives the share of its ink that the remaining budget is of its blank.
    """
    if ink_scores.size == 0 or blank_scores.size == 0:
        return None
    ink = np.bincount(fi.to_uint8(ink_scores), minlength=256)
    blank = np.bincount(fi.to_uint8(blank_scores), minlength=256)
    above = np.cumsum(blank[::-1])
    budget = float(rate) * blank_scores.size
    index = int(np.flatnonzero(above > budget)[0])
    value = 255 - index
    share = (budget - (above[index] - blank[value])) / blank[value]
    return float((ink[value + 1 :].sum() + share * ink[value]) / ink_scores.size)


def _stroke_recalls(hot: np.ndarray, stroke: np.ndarray, settings: Settings) -> np.ndarray:
    sizes = np.bincount(stroke)
    hits = np.bincount(stroke, weights=hot.astype(np.float64), minlength=sizes.size)
    kept = np.flatnonzero(sizes >= settings.stroke_min_px)
    kept = kept[kept > 0]
    return hits[kept] / sizes[kept]


def score_cell(
    prediction: np.ndarray, pooled: dict[str, Any], settings: Settings, *, anchor_threshold: float | None
) -> dict[str, Any]:
    """One read's numbers on the support. Label-free ones always; labelled ones where labels exist.

    ``anchor_threshold`` is the threshold at which the identity read recalls ``recall_anchor`` of
    the labelled ink; every read is given its recall and labelled-blank rate at that one
    threshold. ``bg_at_80_oracle`` instead picks the threshold on the read itself.
    """
    hot = prediction >= settings.threshold
    at = f"{settings.threshold:.2f}"
    row: dict[str, Any] = {f"positive_rate@{at}": _rounded(hot.mean()), "mean": _rounded(prediction.mean())}
    ink = pooled["ink"]
    if ink is None or not ink.any() or ink.all():
        row["logit"] = {"all": logit_summary(prediction)}
        return row
    recalls = _stroke_recalls(hot, pooled["stroke"], settings)
    percent = round(settings.recall_anchor * 100)
    own = float(np.quantile(prediction[ink], 1.0 - settings.recall_anchor))
    row.update(
        {
            f"recall@{at}": _rounded(hot[ink].mean()),
            f"blank_fpr@{at}": _rounded(hot[~ink].mean()),
            f"bg_at_{percent}_oracle": _rounded((prediction[~ink] >= own).mean()),
            f"recall_at_{settings.blank_rate:g}_blank_rate": _rounded(
                recall_at_blank_rate(prediction[ink], prediction[~ink], settings.blank_rate)
            ),
            "logit": {"ink": logit_summary(prediction[ink]), "blank": logit_summary(prediction[~ink])},
            "strokes": {
                "counted": int(recalls.size),
                "recovered": int((recalls >= settings.stroke_recovered).sum()),
                "partial": int(((recalls < settings.stroke_recovered) & (recalls >= settings.stroke_lost)).sum()),
                "lost": int((recalls < settings.stroke_lost).sum()),
            },
        }
    )
    if anchor_threshold is not None:
        row[f"recall_at_identity_t{percent}"] = _rounded((prediction[ink] >= anchor_threshold).mean())
        row[f"blank_fpr_at_identity_t{percent}"] = _rounded((prediction[~ink] >= anchor_threshold).mean())
    return row


def geometry_check(pooled: dict[str, Any], perturbations: Sequence[Perturbation], settings: Settings) -> dict[str, Any]:
    """The prediction-only unwarp check: what warping there and back does to the AUC, per warp.

    Without labels there is no AUC to move, so the rows carry only how far the round trip moved
    the map, and nothing is gated.
    """
    native = pooled["prediction"].get(identity_of(perturbations).id)
    ink = pooled["ink"]
    rows: dict[str, Any] = {}
    gated = ink is not None and native is not None and bool(ink.any()) and not bool(ink.all())
    for perturbation in perturbations:
        if not perturbation.geometric or perturbation.id not in pooled["roundtrip"] or native is None:
            continue
        there_and_back = pooled["roundtrip"][perturbation.id]
        row: dict[str, Any] = {"max_abs_change": _rounded(np.abs(there_and_back - native).max()) if native.size else None}
        if gated:
            before, after = metrics.roc_auc(native, ink), metrics.roc_auc(there_and_back, ink)
            row.update(
                auc_native=_rounded(before, 8),
                auc_there_and_back=_rounded(after, 8),
                abs_delta_auc=_rounded(abs(after - before), 8),
                passed=bool(abs(after - before) < settings.max_abs_delta_auc),
            )
        rows[perturbation.id] = row
    return {
        "gated": gated,
        "max_abs_delta_auc_allowed": settings.max_abs_delta_auc,
        "readout_order": settings.prediction_order,
        "warps": rows,
        "passed": all(row.get("passed", True) for row in rows.values()),
    }


def evaluate_model(
    crops: Sequence[dict[str, Any]], perturbations: Sequence[Perturbation], settings: Settings, *, salt: int = 0
) -> dict[str, Any]:
    """One detector on one target: its status, what the support holds, and every read's row.

    ``measured`` keeps, for the hypotheses, each read's AUC and its Pearson r against the
    identity, and the forward-to-reverse positive-rate ratios, each with its bootstrap draws.
    It is not for the summary file.
    """
    pooled = pool(crops)
    arms = [p for p in perturbations if not p.on_windows and p.built]
    counts = support_counts(pooled, settings)
    enough, short = evaluable(counts, settings)
    out: dict[str, Any] = {"support": counts, "skipped": pooled["skipped"], "measured": {}, "forward_reverse": None}
    baseline = identity_of(arms).id
    if baseline not in pooled["prediction"]:
        out.update(status=NOT_EVALUABLE, why=short or ["the identity read was skipped"], cells={}, geometry_check=None)
        return out
    if not enough and not settings.warn_only_floors:
        out.update(status=NOT_EVALUABLE, why=short, cells={}, geometry_check=None)
        return out
    if not enough:
        out["support_warnings"] = list(short)
    check = geometry_check(pooled, arms, settings)
    out["geometry_check"] = check
    if not check["passed"]:
        failed = sorted(name for name, row in check["warps"].items() if row.get("passed") is False)
        out.update(status=GEOMETRY_CHECK_FAILED, why=[f"warping there and back moved the AUC under {failed}"], cells={})
        return out
    native, ink = pooled["prediction"][baseline], pooled["ink"]
    labelled = ink is not None and bool(ink.any()) and not bool(ink.all())
    anchor = float(np.quantile(native[ink], 1.0 - settings.recall_anchor)) if labelled else None
    draws = BlockDraws(pooled["block"], settings, salt=salt)
    measured: dict[str, dict[str, Measured]] = {"auc": {}, "pearson_vs_identity": {}}
    cells: dict[str, Any] = {}
    for perturbation in arms:
        if perturbation.id not in pooled["prediction"]:
            continue
        prediction = pooled["prediction"][perturbation.id]
        row = {"kind": perturbation.kind, **score_cell(prediction, pooled, settings, anchor_threshold=anchor)}
        row["stack_resamplings"] = perturbation.resamplings
        row["stack_spline_order"] = settings.stack_order if perturbation.resamplings else None
        if perturbation.geometric:
            row["readout_spline_order"] = settings.prediction_order
        if perturbation.kind == "tta":
            row["tta"] = perturbation.tta
        if perturbation.draft_arm is not None:
            row["draft_arm"] = perturbation.draft_arm
        if labelled:
            measured["auc"][perturbation.id] = draws.auc(prediction, ink)
            row["auc"] = measured["auc"][perturbation.id].as_dict()
        if perturbation.id != baseline:
            measured["pearson_vs_identity"][perturbation.id] = draws.pearson(prediction, native)
            row["pearson_vs_identity"] = measured["pearson_vs_identity"][perturbation.id].as_dict()
        row["controls"] = [c.id for c in controls_of(perturbation, arms) if c.id in pooled["prediction"]]
        cells[perturbation.id] = row
    for name, row in cells.items():
        minus: dict[str, Any] = {}
        for other in (baseline, *row["controls"]):
            if other == name:
                continue
            difference: dict[str, Any] = {}
            if labelled:
                difference["auc"] = measured["auc"][name].minus(measured["auc"][other]).as_dict()
            if other != baseline and name != baseline:
                difference["pearson_vs_identity"] = (
                    measured["pearson_vs_identity"][name].minus(measured["pearson_vs_identity"][other]).as_dict()
                )
            if difference:
                minus[other] = difference
        row["minus"] = minus
    reverse = next((p.id for p in arms if p.kind == "reverse_depth"), None)
    inside = pooled["interior_prediction"]
    if reverse in inside and baseline in inside and pooled["interior_px"]:
        inner = BlockDraws(pooled["interior_block"], settings, salt=salt + 1)
        ratios: dict[str, Any] = {"interior_px": int(pooled["interior_px"]), "margin_px": settings.interior_margin_px}
        measured["forward_reverse_ratio"] = {}
        for threshold in settings.ratio_thresholds:
            forward, backward = inner.rate(inside[baseline] >= threshold), inner.rate(inside[reverse] >= threshold)
            ratio = forward.over(backward)
            measured["forward_reverse_ratio"][f"{threshold:.2f}"] = ratio
            ratios[f"{threshold:.2f}"] = {"forward": forward.as_dict(), "reverse": backward.as_dict(), "ratio": ratio.as_dict()}
        ratios[f"components_of_{settings.component_min_px}_px_at_{settings.component_threshold:.2f}"] = {
            "forward": pooled["components"].get(baseline),
            "reverse": pooled["components"].get(reverse),
        }
        out["forward_reverse"] = ratios
    out.update(status=MEASURED, why=[], cells=cells, measured=measured)
    return out


def target_verdict(models: dict[str, dict[str, Any]], *, reference: str | None = None) -> str:
    """One word for a target: a failed geometry check outranks everything, then any measurement.

    The reference detector is a control, not a detector under test: it cannot make a target
    count as measured on its own.
    """
    statuses = {row["status"] for name, row in models.items() if name != reference}
    if GEOMETRY_CHECK_FAILED in statuses or (reference in models and models[reference]["status"] == GEOMETRY_CHECK_FAILED):
        return GEOMETRY_CHECK_FAILED
    return MEASURED if MEASURED in statuses else NOT_EVALUABLE


# ------------------------------------------------------------------------------------------
# Calibration of the resampling controls, and which z arms a detector can take
# ------------------------------------------------------------------------------------------


def resampling_calibration(
    perturbations: Sequence[Perturbation],
    settings: Settings,
    *,
    frequencies: Sequence[float] = (0.08, 0.2, 0.3, 0.4, 0.48),
    directions_deg: Sequence[float] = (0.0, 22.5, 45.0, 67.5, 90.0),
    side: int = 193,
    margin: int = 38,
) -> dict[str, Any]:
    """How much of a unit wave's amplitude each warp of the study keeps, by frequency and stripe direction.

    A wave ``cos(2 pi f (col cos a + row sin a))`` is drawn through the very function that warps
    the stacks, at the study's spline order, and its amplitude is fitted by least squares at the
    phase an ideal warp would give, on the raster's interior (Codex's measure). Per sham, the
    largest gap is then given between what it keeps and what a turn keeps, and what a shear
    keeps, over all directions, up to 0.40 cycles per pixel and up to the highest frequency. A
    sham is a fair control only where that gap is small. A shear resamples along the columns
    only, so its matched sham moves along the columns only.
    """
    rows, cols = np.indices((side, side), dtype=np.float64)
    centre = (side - 1) / 2.0
    inner = np.s_[margin:-margin, margin:-margin]
    warps = [p for p in perturbations if p.geometric]
    kept: dict[str, dict[str, dict[str, float]]] = {p.id: {} for p in warps}
    for frequency in frequencies:
        for direction in directions_deg:
            angle = math.radians(direction)
            wave = np.cos(2.0 * math.pi * frequency * (cols * math.cos(angle) + rows * math.sin(angle)))
            for perturbation in warps:
                back = perturbation.warp.inverse()
                row = centre + back.matrix[0, 0] * (rows - centre) + back.matrix[0, 1] * (cols - centre) + back.shift[0]
                col = centre + back.matrix[1, 0] * (rows - centre) + back.matrix[1, 1] * (cols - centre) + back.shift[1]
                phase = 2.0 * math.pi * frequency * (col * math.cos(angle) + row * math.sin(angle))
                design = np.column_stack([np.cos(phase[inner]).ravel(), np.sin(phase[inner]).ravel(), np.ones(phase[inner].size)])
                drawn = pull(wave, back, order=settings.stack_order)[inner].ravel().astype(np.float64)
                amplitude = float(np.linalg.norm(np.linalg.lstsq(design, drawn, rcond=None)[0][:2]))
                kept[perturbation.id].setdefault(f"{frequency:g}", {})[f"{direction:g}"] = round(amplitude, 4)
    mismatch: dict[str, Any] = {}
    for sham in (p for p in warps if p.kind == "sham_shift"):
        mismatch[sham.id] = {}
        for kind, label in (("rotate", "against_the_turns"), ("shear", "against_the_shears")):
            others = [p for p in warps if p.kind == kind]
            gaps = {"through_0.40": 0.0, "through_the_highest": 0.0}
            for frequency in frequencies:
                for direction in directions_deg:
                    own = kept[sham.id][f"{frequency:g}"][f"{direction:g}"]
                    gap = max((abs(own - kept[p.id][f"{frequency:g}"][f"{direction:g}"]) for p in others), default=0.0)
                    gaps["through_the_highest"] = max(gaps["through_the_highest"], gap)
                    if frequency <= 0.4 + 1e-9:
                        gaps["through_0.40"] = max(gaps["through_0.40"], gap)
            if others:
                mismatch[sham.id][label] = {key: round(value, 4) for key, value in gaps.items()}
    return {
        "spline_order": settings.stack_order,
        "frequencies_cycles_per_px": list(frequencies),
        "stripe_directions_deg": list(directions_deg),
        "amplitude_kept": kept,
        "largest_gap_between_a_sham_and_any_turn_or_shear": mismatch,
    }


def planned_layer_span(model: dict[str, Any], depth: int, pixel_size_um: float) -> tuple[int, int]:
    """The layers a model of the study will read from a stack ``depth`` deep, from its description alone.

    Used before anything is loaded, to say which z arms a detector can take. The adapters check
    the loaded detector against the same description.
    """
    kind, layers = model["kind"], int(model["input_depth"])
    if kind == "unet":
        return unet_layer_span(depth, layers)
    if kind == "hecate":
        return slab_layer_span(depth, layers, src_spacing_um=pixel_size_um, dst_spacing_um=float(model["sampling_um"]), tolerance=0.02)
    if kind == "studio":
        return slab_layer_span(depth, layers, src_spacing_um=1.0, dst_spacing_um=1.0, tolerance=1.0)
    return central_layer_span(depth, layers)


def z_eligibility(
    study: dict[str, Any], models: Sequence[str], perturbations: Sequence[Perturbation], depth: int, pixel_size_um: float
) -> dict[str, dict[str, Any]]:
    """Per model, the layers it reads from a stack ``depth`` deep and which z arms keep them inside it."""
    out: dict[str, dict[str, Any]] = {}
    for name in models:
        try:
            span = planned_layer_span(study["models"][name], depth, pixel_size_um)
        except StressError as error:
            out[name] = {"layers_read": None, "why": str(error), "z_arms": {}}
            continue
        out[name] = {
            "layers_read": list(span),
            "z_arms": {p.id: shift_feasible(span, p.layers, depth) for p in perturbations if p.kind == "z_shift"},
        }
    return out


# ------------------------------------------------------------------------------------------
# The planning hypotheses
# ------------------------------------------------------------------------------------------


def _arm_of(
    perturbations: Sequence[Perturbation], kind: str, value: float | None = None, shift: float | None = None
) -> str | None:
    for perturbation in perturbations:
        if perturbation.kind != kind:
            continue
        if value is not None and not math.isclose(perturbation.value, value):
            continue
        if shift is not None and not math.isclose(perturbation.shift[0], shift):
            continue
        return perturbation.id
    return None


def _row(what: str, measured: Measured, threshold: float, needs: str = ">=") -> dict[str, Any]:
    return {"what": what, **measured.as_dict(), "planning_threshold": threshold, "the_draft_asks_for": f"{needs} {threshold}"}


def describe_hypotheses(
    results: dict[str, dict[str, Any]],
    study: dict[str, Any],
    perturbations: Sequence[Perturbation],
    settings: Settings,
) -> dict[str, Any]:
    """What was measured of the quantities the four planning hypotheses name. DESCRIPTIVE: no verdict.

    ``results[target]`` holds ``role``, ``scroll``, ``models`` (each with ``measured`` from
    :func:`evaluate_model`) and ``scramble`` (per window size, from :func:`scramble_arm_verdict`).
    Each row gives a quantity, its 90% block-bootstrap interval where one can be drawn, and the
    draft's planning threshold beside it. Nothing is confirmed or denied here: the thresholds
    have no noise estimate behind them, the text leaves open which detector and how targets are
    pooled, and a handful of blocks or windows cannot carry a decision. The two signs of a turn
    or a depth shift are averaged, and each detector and target gets its own row.
    """
    text = study["preregistered_hypotheses"]
    reference = study["reference_detector"]
    held_out = scroll_key("PHerc0343")
    anchors = [t for t, row in results.items() if row["role"] == "label_free_anchor" and scroll_key(row["scroll"]) != held_out]
    development = [t for t, row in results.items() if row["role"] == "development"]
    labelled = [t for t, row in results.items() if row["role"] in ("development", "seen_positive_control")]
    turn = {angle: [_arm_of(perturbations, "rotate", sign * angle) for sign in (1.0, -1.0)] for angle in (3.5, 7.0)}
    worst, matched = _arm_of(perturbations, "sham_shift", shift=0.5), _arm_of(perturbations, "sham_shift", shift=0.25)
    there_and_back = _arm_of(perturbations, "roundtrip_rotate", 3.5)
    depth = [_arm_of(perturbations, "z_shift", sign * 4.0) for sign in (1.0, -1.0)]
    baseline = identity_of(perturbations).id

    def get(target: str, model: str, family: str, arm: str | None) -> Measured:
        if arm is None:
            return Measured(None)
        return results[target]["models"].get(model, {}).get("measured", {}).get(family, {}).get(arm, Measured(None))

    def both(target: str, model: str, family: str, arms: Sequence[str | None]) -> Measured:
        return mean_of([get(target, model, family, arm) for arm in arms])

    def models_of(target: str) -> list[str]:
        return [name for name in results[target]["models"] if name != reference]

    def blocks_of(target: str, model: str) -> int | None:
        return (results[target]["models"].get(model, {}).get("support") or {}).get("bootstrap_blocks")

    standing = "DESCRIPTIVE. Measured quantities beside the draft's planning thresholds. No hypothesis is confirmed or denied by this run."
    out: dict[str, Any] = {
        "standing": standing,
        "interval": (
            f"5th to 95th percentile (a 90% interval) over {settings.bootstrap_replicates} redraws of blocks of at least "
            f"{settings.bootstrap_block_um / 1000:g} mm and at least the largest detector tile. Each row says how many blocks it rests on."
        ),
    }
    # H1: rotation beyond what one cubic resampling costs.
    rows, shares = [], []
    for target in anchors:
        for model in models_of(target):
            turned = both(target, model, "pearson_vs_identity", turn[3.5])
            for control, label in (
                (matched, "the matched 0.25 px sham"), (worst, "the 0.5 px sham"), (there_and_back, "the 3.5 degree round trip"),
            ):
                excess = get(target, model, "pearson_vs_identity", control).minus(turned)
                what = f"r(identity, {label}) minus r(identity, a 3.5 degree turn)"
                rows.append({"target": target, "model": model, "blocks": blocks_of(target, model), **_row(what, excess, 0.15)})
    for target in development:
        for model in models_of(target):
            for angle, threshold in ((3.5, 0.025), (7.0, 0.050)):
                turned = both(target, model, "auc", turn[angle])
                for control, label in ((matched, "the matched 0.25 px sham"), (worst, "the 0.5 px sham")):
                    excess = get(target, model, "auc", control).minus(turned)
                    what = f"AUC under {label} minus AUC under a {angle:g} degree turn"
                    rows.append({"target": target, "model": model, "blocks": blocks_of(target, model), **_row(what, excess, threshold)})
            native = get(target, model, "auc", baseline)
            lost = native.minus(both(target, model, "auc", turn[3.5]))
            for control, label in ((matched, "the matched 0.25 px sham"), (worst, "the 0.5 px sham")):
                share = native.minus(get(target, model, "auc", control)).over(lost)
                what = f"share of the 3.5 degree AUC loss that {label} accounts for"
                row = {"target": target, "model": model, "loss_under_the_turn": lost.as_dict(), **_row(what, share, 0.70)}
                if lost.value is None or lost.value < settings.min_effect_for_share:
                    row.update(value=None, p05_p95=None, undefined=f"the turn costs less than {settings.min_effect_for_share} AUC, so there is no loss to take a share of")
                shares.append(row)
    out["H1_rotation_beyond_cubic_mtf"] = {
        "quoted_from_neons_draft": text["H1_rotation_beyond_cubic_mtf"],
        "standing": standing,
        "reading": (
            "The draft compares a turn with the 0.5 px sham, which blurs more than a turn does (it keeps 0.66 of a 0.4 cycles/px "
            "wave where a turn keeps 0.82). The matched 0.25 px sham is the fair comparison and comes first; the draft's is beside it."
        ),
        "rows": rows,
        "share_of_the_loss_a_sham_accounts_for": shares,
    }
    # H2: firing on stationary surrogates.
    rows = []
    surrogates = [p for p in perturbations if p.kind in SURROGATES]
    at = f"positive_rate@{settings.threshold:.2f}"
    for target, result in results.items():
        for side, arm in (result.get("scramble") or {}).items():
            for model in ("argus_v3_ik_clean", "reader_v3"):
                own = (arm["detectors"].get(model) or {}).get("rows", {})
                for perturbation in surrogates:
                    row = own.get(perturbation.id)
                    if row is None:
                        continue
                    rows.append(
                        {
                            "target": target,
                            "model": model,
                            "arm": perturbation.id,
                            "window_px": int(side),
                            "windows": arm["windows"],
                            "surrogate_valid": bool(row.get("valid")),
                            "why_not_valid": arm["arms"][perturbation.id]["why"],
                            "reading": row.get("reading"),
                            "what": "share of the surrogate cores at or above 0.50",
                            "value": row[at],
                            "per_window": row["per_window"],
                            "per_window_minus_native": row["per_window_minus_native"],
                            "decision": arm["decision"],
                            "p05_p95": None,
                            "planning_threshold": 0.02,
                            "the_draft_asks_for": ">= 0.02",
                        }
                    )
    out["H2_stationary_surrogate_specificity"] = {
        "quoted_from_neons_draft": text["H2_stationary_surrogate_specificity"],
        "standing": standing,
        "reading": (
            "A row means something only where surrogate_valid is true. No interval is drawn over a handful of windows; the "
            "per-window values, each a mean over that window's seeds, are the effect sizes. decision is HOLD or INCONCLUSIVE; this version cannot confirm."
        ),
        "rows": rows,
    }
    # H3: a drift of four layers.
    rows = []
    for model in sorted({name for target in labelled for name in models_of(target)}):
        drops = {target: get(target, model, "auc", baseline).minus(both(target, model, "auc", depth)) for target in labelled}
        for target, drop in drops.items():
            what = "AUC(identity) minus AUC at +/-4 layers"
            rows.append({"target": target, "role": results[target]["role"], "model": model, "blocks": blocks_of(target, model), **_row(what, drop, 0.040)})
        what = "mean over the development targets of AUC(identity) minus AUC at +/-4 layers"
        row = {"model": model, "targets": development, **_row(what, mean_of([drops[target] for target in development]), 0.040)}
        missing = [target for target in development if drops[target].value is None]
        if missing or len(development) < 2:
            row.update(value=None, p05_p95=None)
            row["undefined"] = (
                f"not measured on {missing}, so there is no mean over the development targets"
                if missing
                else "one development target is not a mean of several"
            )
        rows.append(row)
    for target in anchors:
        for model in models_of(target):
            moved = both(target, model, "pearson_vs_identity", depth)
            rows.append({"target": target, "model": model, "blocks": blocks_of(target, model), **_row("r(identity, +/-4 layers)", moved, 0.70, "<")})
    out["H3_depth_drift_sensitivity"] = {
        "quoted_from_neons_draft": text["H3_depth_drift_sensitivity"],
        "standing": standing,
        "reading": (
            "One row per labelled target and detector. The mean is over the development targets only, and only where a detector "
            "was measured on every one of them; the seen positive control is reported on its own and never pooled."
        ),
        "rows": rows,
    }
    # H4: other families against argus on the anchors.
    rows = []
    for target in anchors:
        own = get(target, "argus_v3_ik_clean", "forward_reverse_ratio", "0.65")
        for model in ("hecate_9_6um", "ink_8um_v8in", "studio_softloss_20261023"):
            if model in results[target]["models"]:
                ratio = get(target, model, "forward_reverse_ratio", "0.65").over(own)
                what = "forward-to-reverse positive-rate ratio at 0.65 over argus_v3_ik_clean's"
                rows.append({"target": target, "model": model, **_row(what, ratio, 2.0)})
    out["H4_cross_family_ood_complementarity"] = {
        "quoted_from_neons_draft": text["H4_cross_family_ood_complementarity"],
        "standing": standing,
        "reading": "Only the forward-to-reverse half is measured. The real CT air half is not: that arm is not built.",
        "rows": rows,
    }
    return out


# ------------------------------------------------------------------------------------------
# The study and its plan
# ------------------------------------------------------------------------------------------


def _scroll_keys(text: str) -> set[str]:
    return {("PARIS" if m.group(1) else "") + str(int(m.group(2))) + m.group(3).upper() for m in _SCROLL.finditer(text)}


def scroll_key(text: str) -> str | None:
    """A scroll's number without padding or punctuation: ``PHerc0841`` and ``PHerc. 841`` agree."""
    found = sorted(_scroll_keys(text))
    return found[0] if found else None


def scrolls_named(value: Any) -> set[str]:
    """Every scroll named anywhere inside a JSON value, keys included."""
    if isinstance(value, str):
        return _scroll_keys(value)
    if isinstance(value, dict):
        return set().union(*(scrolls_named(k) | scrolls_named(v) for k, v in value.items())) if value else set()
    if isinstance(value, list):
        return set().union(*(scrolls_named(v) for v in value)) if value else set()
    return set()


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def refused_scrolls(study: dict[str, Any]) -> dict[str, str]:
    """The scrolls no target may be on: the module's own list, plus any the study adds."""
    refused = {scroll_key(name): reason for name, reason in REFUSED_SCROLLS.items()}
    for name, reason in study.get("refused_scrolls", {}).items():
        refused.setdefault(scroll_key(name), reason)
    return refused


def same_sheet(study: dict[str, Any], scroll: str) -> set[str | None]:
    """Keys of every name the study gives the physical scroll that ``scroll`` is."""
    wanted = scroll_key(scroll)
    for group in study["training_exposure"].get("same_physical_scroll", []):
        keys = {scroll_key(name) for name in group}
        if wanted in keys:
            return keys
    return {wanted}


STUDY_KEYS = (
    "study_id", "status", "registry", "models", "default_models", "reference_detector", "allow_optional_verifiers",
    "refused_scrolls", "training_exposure", "targets", "perturbations", "geometry", "crops", "support", "geometry_check",
    "metrics", "scramble_arm", "bootstrap", "preregistered_hypotheses",
)
ROLES = ("development", "seen_positive_control", "label_free_anchor")
HYPOTHESES = (
    "H1_rotation_beyond_cubic_mtf",
    "H2_stationary_surrogate_specificity",
    "H3_depth_drift_sensitivity",
    "H4_cross_family_ood_complementarity",
)


def load_study(path: str | Path) -> dict[str, Any]:
    """The study file, checked for shape. Refusals about scrolls and models come with the plan."""
    study = load_json_strict(Path(path))
    missing = [key for key in STUDY_KEYS if key not in study]
    _require(not missing, f"{path}: the study lacks {missing}")
    _require(str(study["status"]).startswith(STATUS), f"{path}: the status must start with {STATUS!r}")
    missing = [name for name in REFUSED_SCROLLS if name not in study["refused_scrolls"]]
    _require(not missing, f"{path}: refused_scrolls must list {missing}; the bench refuses them either way")
    arms = parse_perturbations(study["perturbations"])
    Settings.from_study(study)
    for name, model in study["models"].items():
        _require(model.get("kind") in DETECTOR_KINDS, f"{path}: model {name} has an unknown kind {model.get('kind')!r}")
        _require(isinstance(model.get("context_px"), int) and model["context_px"] > 0, f"{path}: model {name} needs context_px")
        _require(set(model.get("only_roles", ROLES)) <= set(ROLES), f"{path}: model {name} names an unknown role")
    reference = study["reference_detector"]
    _require(
        study["models"].get(reference, {}).get("kind") == "reference",
        f"{path}: reference_detector must name a model of kind 'reference'",
    )
    ids = [target.get("id") for target in study["targets"]]
    _require(all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids), f"{path}: target ids must be unique")
    for target in study["targets"]:
        _require(isinstance(target.get("scroll"), str) and scroll_key(target["scroll"]) is not None, f"{target['id']}: no scroll")
        _require(isinstance(target.get("source"), dict), f"{target['id']}: no source")
        _require(target.get("role") in ROLES, f"{target['id']}: role must be one of {list(ROLES)}")
        _require(_number(target.get("pixel_size_um")) and target["pixel_size_um"] > 0, f"{target['id']}: no pixel_size_um")
    for perturbation in arms:
        unknown = sorted(set(perturbation.only_targets or ()) - set(ids))
        _require(not unknown, f"{path}: arm {perturbation.id} names unknown targets {unknown}")
    for name in HYPOTHESES:
        _require(name in study["preregistered_hypotheses"], f"{path}: preregistered_hypotheses lacks {name}")
    return study


def seen_in_training(study: dict[str, Any], model: str, scroll: str) -> str:
    """``seen``, ``unknown``, ``not_in_its_documented_training_list`` or ``untrained``.

    Never unseen: nothing here can show that. A scroll counts as seen under any of the names
    the study gives the same physical scroll.
    """
    entry = study["training_exposure"]["models"].get(model, {})
    if entry.get("untrained") is True:
        return UNTRAINED
    if same_sheet(study, scroll) & {scroll_key(name) for name in entry.get("seen", [])}:
        return SEEN
    return NOT_LISTED if entry.get("list_is_documented") is True else UNKNOWN


def trained_on(spec: dict[str, Any], scroll: str) -> bool:
    """Whether the registry flags a model as trained on ``scroll`` (``trained_on_<scroll>: true``)."""
    wanted = scroll_key(scroll)
    return any(
        value is True and key.lower().startswith("trained_on_") and scroll_key(key[len("trained_on_") :]) == wanted
        for key, value in spec.items()
    )


def load_claim_boxes_mask(path: str | Path, raster_hw: tuple[int, int]) -> np.ndarray:
    """Load a union boolean mask from a ``vesuvius-lab claim boxes`` JSON file."""
    payload = load_json_strict(Path(path))
    boxes = payload.get("boxes")
    _require(isinstance(boxes, dict) and bool(boxes), f"{path}: claim boxes JSON lacks a non-empty 'boxes' mapping")
    mask = np.zeros(tuple(int(v) for v in raster_hw), dtype=bool)
    for name, box in boxes.items():
        rows, cols = box.get("rows"), box.get("cols")
        _require(
            isinstance(rows, list) and len(rows) == 2 and isinstance(cols, list) and len(cols) == 2,
            f"{path}: bad claim box {name!r}",
        )
        r0, r1 = max(0, int(rows[0])), min(mask.shape[0], int(rows[1]))
        c0, c1 = max(0, int(cols[0])), min(mask.shape[1], int(cols[1]))
        if r1 > r0 and c1 > c0:
            mask[r0:r1, c0:c1] = True
    _require(bool(mask.any()), f"{path}: claim boxes mask is empty on raster {raster_hw}")
    return mask


def build_plan(
    study: dict[str, Any],
    registry: dict[str, Any],
    *,
    targets: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    perturbations: Sequence[str] | None = None,
    without_arms: Sequence[str] = (),
    skip_unbuilt: bool = False,
) -> dict[str, Any]:
    """Which detector reads which target under which arms, or a refusal.

    Refused outright: a target on a refused scroll (PHerc1447 and PHerc0841 always) or naming a
    refused volume, a target whose source names another scroll than it declares, a detector the
    registry flags as trained on the target's scroll, and an optional verifier without the
    study's opt-in. Left out and listed with the reason, never silently: a detector on a target
    whose role it is not allowed, a detector on an anchor it has seen, and every arm named in
    ``without_arms``. Arms that are declared and not built appear under ``not_built`` unless
    ``skip_unbuilt=True`` moves them into ``left_out``. The reference detector is added to every target.
    """
    chosen = parse_perturbations(study["perturbations"])
    known = {p.id for p in chosen}
    unknown = sorted((set(perturbations or ()) | set(without_arms)) - known)
    _require(not unknown, f"unknown arms {unknown}")
    _require(identity_of(chosen).id not in without_arms, "the identity arm cannot be left out")
    left_out = {name: "left out on the command line" for name in without_arms}
    if skip_unbuilt:
        for p in chosen:
            if not p.built and p.id not in left_out:
                left_out[p.id] = f"skipped (--skip-unbuilt): {NOT_BUILT[p.kind]}"
    if perturbations is not None:
        picked = set(perturbations)
        left_out.update({p.id: "not selected on the command line" for p in chosen if p.id not in picked and p.kind != "identity"})
    kept = parse_perturbations([p.as_dict() for p in chosen if p.id not in left_out])
    by_id = {target["id"]: target for target in study["targets"]}
    wanted = list(by_id) if targets is None else list(targets)
    _require(bool(wanted) and all(name in by_id for name in wanted), f"unknown targets in {wanted}; the study has {sorted(by_id)}")
    refused = refused_scrolls(study)
    volumes = {**REFUSED_VOLUMES, **study.get("refused_volumes", {})}
    reference = study["reference_detector"]
    rows, excluded = [], []
    for name in wanted:
        target = by_id[name]
        scroll = scroll_key(target["scroll"])
        entry = {key: target[key] for key in ("id", "scroll", "source")}
        named = scrolls_named(entry)
        hit = sorted(named & set(refused))
        _require(not hit, f"{name}: refused, {'; '.join(f'PHerc{key} is {refused[key]}' for key in hit)}")
        for volume, what in volumes.items():
            _require(not any(volume in text for text in _strings(entry)), f"{name}: refused, it names volume {volume} ({what})")
        _require(named == {scroll}, f"{name}: declared on {target['scroll']} but its entry names PHerc {sorted(named)}")
        names = list(models) if models is not None else list(target.get("models", study["default_models"]))
        names = [model for model in names if model != reference]
        _require(bool(names) and len(set(names)) == len(names), f"{name}: no models, or one twice")
        entries = []
        for model in (*names, reference):
            _require(model in study["models"], f"{name}: the study does not describe model {model!r}")
            described = study["models"][model]
            exposure = seen_in_training(study, model, target["scroll"])
            if described["kind"] != "reference":
                optional = model in registry.get("optional_verifier_models", {})
                _require(
                    not optional or study["allow_optional_verifiers"] is True,
                    f"{name}: {model} is an optional verifier and the study does not allow them",
                )
                spec = dm.get_model_spec(registry, model, allow_optional_verifiers=optional)
                _require(
                    not trained_on(spec, target["scroll"]),
                    f"{name}: the registry flags {model} as trained on {target['scroll']}; it is refused there",
                )
                if target["role"] not in described.get("only_roles", ROLES):
                    excluded.append({"target": name, "model": model, "why": f"allowed only on {described['only_roles']}"})
                    continue
                if target["role"] == "label_free_anchor" and exposure == SEEN:
                    why = f"it has seen {target['scroll']} or a fragment of it in training, so this anchor says nothing for it"
                    excluded.append({"target": name, "model": model, "why": why})
                    continue
            entries.append(
                {"model": model, "kind": described["kind"], "context_px": described["context_px"], "seen_in_training": exposure}
            )
        _require(len(entries) > 1, f"{name}: every model is left out of this target")
        rows.append(
            {
                "id": name,
                "scroll": target["scroll"],
                "role": target["role"],
                "labelled": bool(target.get("labelled", True)),
                "pixel_size_um": target["pixel_size_um"],
                "arms": [p.id for p in kept if p.reads(name) and p.built],
                "models": entries,
            }
        )
    return {
        "mode": "p1_stress_audit",
        "status": study["status"],
        "study_id": study["study_id"],
        "refused_scrolls": dict(sorted({**REFUSED_SCROLLS, **study["refused_scrolls"]}.items())),
        "refused_volumes": dict(sorted(volumes.items())),
        "reference_detector": reference,
        "targets": rows,
        "excluded": excluded,
        "perturbations": [p.as_dict() for p in kept],
        "left_out": left_out,
        "not_built": {p.id: NOT_BUILT[p.kind] for p in kept if not p.built},
        "stack_spline_order": Settings.from_study(study).stack_order,
        "geometry_check": {"max_abs_delta_auc": study["geometry_check"]["max_abs_delta_auc"]},
        "reading_the_scramble_rows": READING_THE_SCRAMBLE_ROWS,
    }


# ------------------------------------------------------------------------------------------
# Zarr v3 sharded 2D fallback (enables S3 label streaming under zarr 2.x on Windows CPU)
# ------------------------------------------------------------------------------------------


def _crc32c(data: bytes) -> int:
    """Castagnoli CRC-32C checksum (used by Zarr v3 sharding_indexed trailers)."""
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return crc ^ 0xFFFFFFFF


def _decompress_zarr_v3_inner(raw: bytes, codecs: Sequence[dict[str, Any]]) -> bytes:
    """Apply inverse of Zarr v3 bytes-to-bytes codecs (blosc / gzip)."""
    payload = raw
    for codec in reversed(list(codecs)):
        name = codec.get("name")
        if name == "bytes":
            continue
        if name == "blosc":
            from numcodecs import blosc

            payload = bytes(blosc.decompress(payload))
        elif name == "gzip":
            import gzip

            payload = gzip.decompress(payload)
        else:
            raise StressError(f"unsupported Zarr v3 inner codec: {name!r}")
    return payload


def decode_zarr_v3_sharded_2d(
    meta: dict[str, Any],
    shard_loader: Callable[[int, int], bytes | None],
) -> np.ndarray:
    """Decode a 2D Zarr v3 ``sharding_indexed`` array from ``zarr.json`` + shard bytes."""
    _require(int(meta.get("zarr_format", 0)) == 3, f"expected zarr_format=3, got {meta.get('zarr_format')!r}")
    shape = tuple(int(v) for v in meta["shape"])
    _require(len(shape) == 2, f"decode_zarr_v3_sharded_2d expects 2D shape, got {shape}")
    height, width = shape
    dtype = np.dtype(str(meta["data_type"]))
    fill = meta.get("fill_value", 0)
    shard_h, shard_w = (int(v) for v in meta["chunk_grid"]["configuration"]["chunk_shape"])
    codecs = meta.get("codecs") or []
    _require(bool(codecs) and codecs[0].get("name") == "sharding_indexed", "expected sharding_indexed codec")
    cfg = codecs[0]["configuration"]
    chunk_h, chunk_w = (int(v) for v in cfg["chunk_shape"])
    _require(shard_h % chunk_h == 0 and shard_w % chunk_w == 0, "shard shape must be divisible by inner chunk shape")
    inner_codecs = cfg.get("codecs") or []
    index_codecs = cfg.get("index_codecs") or []
    index_names = [c.get("name") for c in index_codecs]
    has_crc32c = "crc32c" in index_names
    index_loc = str(cfg.get("index_location", "end"))
    ny, nx = shard_h // chunk_h, shard_w // chunk_w
    index_bytes_len = ny * nx * 16
    trailer_len = index_bytes_len + (4 if has_crc32c else 0)
    endian = "<u8"
    for c in index_codecs:
        if c.get("name") == "bytes" and (c.get("configuration") or {}).get("endian") == "big":
            endian = ">u8"

    out = np.full((height, width), fill, dtype=dtype)
    n_sy = math.ceil(height / shard_h)
    n_sx = math.ceil(width / shard_w)
    sentinel = (1 << 64) - 1

    for sy in range(n_sy):
        for sx in range(n_sx):
            raw_shard = shard_loader(sy, sx)
            if not raw_shard:
                continue
            _require(len(raw_shard) >= trailer_len, f"shard ({sy}, {sx}) truncated ({len(raw_shard)} < {trailer_len})")
            if index_loc == "end":
                index_block = raw_shard[-trailer_len : -4] if has_crc32c else raw_shard[-trailer_len:]
                crc_bytes = raw_shard[-4:] if has_crc32c else b""
            else:
                index_block = raw_shard[:index_bytes_len]
                crc_bytes = raw_shard[index_bytes_len : index_bytes_len + 4] if has_crc32c else b""
            if has_crc32c:
                expected_crc = int.from_bytes(crc_bytes, "little")
                observed_crc = _crc32c(index_block)
                _require(observed_crc == expected_crc, f"shard ({sy}, {sx}) crc32c mismatch")
            offsets = np.frombuffer(index_block, dtype=endian).reshape(ny, nx, 2)
            for iy in range(ny):
                r0 = sy * shard_h + iy * chunk_h
                if r0 >= height:
                    continue
                rh = min(chunk_h, height - r0)
                for ix in range(nx):
                    c0 = sx * shard_w + ix * chunk_w
                    if c0 >= width:
                        continue
                    cw = min(chunk_w, width - c0)
                    off, length = int(offsets[iy, ix, 0]), int(offsets[iy, ix, 1])
                    if off == sentinel and length == sentinel:
                        continue
                    _require(off + length <= len(raw_shard), f"inner chunk ({iy}, {ix}) out of bounds")
                    raw_chunk = _decompress_zarr_v3_inner(raw_shard[off : off + length], inner_codecs)
                    tile = np.frombuffer(raw_chunk, dtype=dtype).reshape(chunk_h, chunk_w)
                    out[r0 : r0 + rh, c0 : c0 + cw] = tile[:rh, :cw]
    return out


def read_s3_zarr_array(
    uri: str,
    component: str = "",
    *,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """Read an anonymous S3 Zarr v2 or Zarr v3 (sharded 2D) array, even under ``zarr 2.x``."""
    import hashlib
    import json

    import s3fs
    import zarr

    s3_opts = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}
    url = uri.rstrip("/") + (f"/{component}" if component else "")
    zarr_major = int(str(getattr(zarr, "__version__", "2")).split(".", 1)[0])
    zarr_err = getattr(getattr(zarr, "errors", None), "ZarrError", OSError)
    try:
        arr = zarr.open_array(url, mode="r", storage_options=s3_opts)
        return np.asarray(arr[:])
    except (zarr_err, KeyError, ValueError, OSError, NotImplementedError):
        if zarr_major >= 3:
            raise

    prefix = url.removeprefix("s3://").rstrip("/")
    fs = s3fs.S3FileSystem(**s3_opts)
    local_base: Path | None = None
    if cache_dir is not None:
        digest = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]
        local_base = Path(cache_dir) / digest
        local_base.mkdir(parents=True, exist_ok=True)

    def fetch_bytes(rel_path: str) -> bytes | None:
        if local_base is not None:
            cached = local_base / rel_path.replace("/", "__")
            if cached.is_file():
                return cached.read_bytes()
        s3_key = f"{prefix}/{rel_path}"
        if not fs.exists(s3_key):
            return None
        data = bytes(fs.cat(s3_key))
        if local_base is not None:
            cached = local_base / rel_path.replace("/", "__")
            tmp = cached.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(cached)
        return data

    raw_meta = fetch_bytes("zarr.json")
    _require(raw_meta is not None, f"cannot open {url} as Zarr v2 or Zarr v3 (missing zarr.json)")
    meta = json.loads(raw_meta.decode("utf-8"))
    return decode_zarr_v3_sharded_2d(meta, lambda sy, sx: fetch_bytes(f"c/{sy}/{sx}"))


def list_s3_zarr_levels(uri: str) -> dict[str, tuple[int, ...]]:
    """Return ``{level: shape}`` for an S3 Zarr v2 or Zarr v3 pyramid group."""
    import json

    import s3fs

    s3_opts = {"anon": True, "client_kwargs": {"region_name": "us-east-1"}}
    fs = s3fs.S3FileSystem(**s3_opts)
    prefix = uri.removeprefix("s3://").rstrip("/")
    levels: dict[str, tuple[int, ...]] = {}
    for entry in fs.ls(prefix, detail=False):
        name = entry.rstrip("/").rsplit("/", 1)[-1]
        if not name.isdigit():
            continue
        for meta_name in ("zarr.json", ".zarray"):
            meta_key = f"{prefix}/{name}/{meta_name}"
            if fs.exists(meta_key):
                meta = json.loads(bytes(fs.cat(meta_key)).decode("utf-8"))
                levels[name] = tuple(int(v) for v in meta["shape"])
                break
    return levels


# ------------------------------------------------------------------------------------------
# Hard-negative blind-rejected window evaluation (Wave-1 / pluggable Wave-2)
# ------------------------------------------------------------------------------------------


def evaluate_hard_negative_window(
    stack: np.ndarray,
    valid: np.ndarray,
    detector: Detector,
    *,
    row: int,
    col: int,
    window_px: int = 2136,
    margin_px: int = 384,
    settings: Settings | None = None,
    surface_mask: np.ndarray | None = None,
    scroll: str = "",
    return_maps: bool = False,
) -> dict[str, Any]:
    """Evaluate a detector forward and reversed on one blind-rejected hard-negative window.

    Returns exact raw un-censored metrics on the interior pixels of ``[row:row+window_px, col:col+window_px]``.
    Refuses sealed/reserved scrolls (PHerc1447, PHerc0841) outright.
    """
    if scroll:
        skey = scroll_key(scroll)
        refused = {scroll_key(k): v for k, v in REFUSED_SCROLLS.items()}
        _require(skey not in refused, f"{scroll}: refused ({refused.get(skey)})")
    cfg = settings or Settings()
    _require(stack.ndim == 3 and stack.dtype == np.uint8, "stack must be uint8 [Z, H, W]")
    valid_bool = np.asarray(valid, dtype=bool)
    height, width = stack.shape[1:]
    _require(valid_bool.shape == (height, width), "valid mask shape must match stack")
    surf = valid_bool if surface_mask is None else np.asarray(surface_mask, dtype=bool)
    inner_full = interior(surf, int(margin_px)) & valid_bool
    r0_win, r1_win = max(0, int(row)), min(height, int(row) + int(window_px))
    c0_win, c1_win = max(0, int(col)), min(width, int(col) + int(window_px))
    pad = int(detector.context_px)
    r0, r1 = max(0, r0_win - pad), min(height, r1_win + pad)
    c0, c1 = max(0, c0_win - pad), min(width, c1_win + pad)

    crop_stack = np.ascontiguousarray(stack[:, r0:r1, c0:c1])
    crop_valid = valid_bool[r0:r1, c0:c1]
    win_mask = np.zeros(crop_valid.shape, dtype=bool)
    win_mask[r0_win - r0 : r1_win - r0, c0_win - c0 : c1_win - c0] = True
    eval_mask = win_mask & inner_full[r0:r1, c0:c1]

    if not eval_mask.any():
        return {
            "interior_px": 0,
            "margin_px": int(margin_px),
            "evaluable": False,
            "positive_rate@0.50": None,
            "positive_rate@0.65": None,
            "reversed_positive_rate@0.50": None,
            "reversed_positive_rate@0.65": None,
            "fwd_rev_ratio@0.50": None,
            "fwd_rev_ratio@0.65": None,
            "fwd_minus_rev@0.50": None,
            "mean_prob_fwd": None,
            "mean_prob_rev": None,
            "p95_prob_fwd": None,
            "p99_prob_fwd": None,
            "max_prob_fwd": None,
            "components_500px@0.60_fwd": {"count": 0, "px": 0, "largest_px": 0},
            "components_500px@0.60_rev": {"count": 0, "px": 0, "largest_px": 0},
            "gate2_style_pass": False,
        }

    wanted = grow(eval_mask, cfg.eval_dilation_px)
    fwd_map, fwd_cov = detector.predict(crop_stack, crop_valid, reverse=False, eval_hw=wanted, tta=1)
    rev_map, rev_cov = detector.predict(crop_stack, crop_valid, reverse=True, eval_hw=wanted, tta=1)
    scored = eval_mask & np.asarray(fwd_cov, dtype=bool) & np.asarray(rev_cov, dtype=bool)
    n = int(scored.sum())
    if n == 0:
        return {"interior_px": 0, "margin_px": int(margin_px), "evaluable": False, "gate2_style_pass": False}
    f_vals = np.clip(np.asarray(fwd_map, dtype=np.float32)[scored], 0.0, 1.0)
    r_vals = np.clip(np.asarray(rev_map, dtype=np.float32)[scored], 0.0, 1.0)
    f50 = float((f_vals >= 0.50).mean())
    r50 = float((r_vals >= 0.50).mean())
    f65 = float((f_vals >= 0.65).mean())
    r65 = float((r_vals >= 0.65).mean())

    def _ratio(num: float, den: float) -> float | str | None:
        if den > 0.0:
            return round(num / den, 4)
        return "inf" if num > 0.0 else None

    ratio50 = _ratio(f50, r50)
    ratio65 = _ratio(f65, r65)
    g2_pass = bool(f50 > 0.0 and (r50 == 0.0 or (f50 / r50) >= 2.0))
    out: dict[str, Any] = {
        "interior_px": n,
        "margin_px": int(margin_px),
        "evaluable": True,
        "positive_rate@0.50": _rounded(f50),
        "positive_rate@0.65": _rounded(f65),
        "reversed_positive_rate@0.50": _rounded(r50),
        "reversed_positive_rate@0.65": _rounded(r65),
        "fwd_rev_ratio@0.50": ratio50,
        "fwd_rev_ratio@0.65": ratio65,
        "fwd_minus_rev@0.50": _rounded(f50 - r50),
        "mean_prob_fwd": _rounded(float(f_vals.mean())),
        "mean_prob_rev": _rounded(float(r_vals.mean())),
        "p95_prob_fwd": _rounded(float(np.percentile(f_vals, 95))),
        "p99_prob_fwd": _rounded(float(np.percentile(f_vals, 99))),
        "max_prob_fwd": _rounded(float(f_vals.max())),
        "components_500px@0.60_fwd": _components(np.asarray(fwd_map, dtype=np.float32), scored, cfg),
        "components_500px@0.60_rev": _components(np.asarray(rev_map, dtype=np.float32), scored, cfg),
        "gate2_style_pass": g2_pass,
    }
    if return_maps:
        out["_maps"] = {
            "fwd": np.clip(np.asarray(fwd_map, dtype=np.float32), 0.0, 1.0),
            "rev": np.clip(np.asarray(rev_map, dtype=np.float32), 0.0, 1.0),
            "scored": scored,
            "crop_bounds": (r0, r1, c0, c1),
        }
    return out
