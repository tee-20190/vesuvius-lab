"""PHerc. Paris. 4 ($50k Title Prize) dual-energy K-edge & native 1.129 um physics engine.

Implements the zero-competition Phase-1 physical Title Hunt battery strictly isolated to
``PHercParis4`` (explicitly refusing every other scroll, including First Letters, Grand Prize,
and sealed holdouts ``PHerc1447`` / ``PHerc0841``, so ``2.400 um`` and ``1.129 um`` rescans can
never bleed into non-Title tracks):

1. **Dual-Energy K-Edge / Photoelectric Metallic & Rubrica Subtraction:**
   - Full-scroll macro pair: ``74 keV`` (``20260310170716``, ``45.532 um``) vs ``110 keV``
     (``20260310173927``, ``45.532 um``) aligned via 3D Hann-windowed FFT phase correlation.
   - Core *subscriptio* micro pair: ``78 keV`` (``20260411134726``, ``2.400 um``) vs ``137 keV``
     (``20260323153942``, ``2.400 um``, covering ``Z[42128:48770]``) mapped via official S3 3x4
     affine transforms composed through ``20230205180739`` plus local 3D phase-correlation and
     blockwise 2D optical-flow refinement.
   - Evaluates **both** physical attenuation regimes:
     * **Medium-Z photoelectric excess (Fe/Cu/Zn iron-gall):** stronger at ``74/78 keV`` than
       ``110/137 keV`` (positive ``low - (alpha * high + beta)``).
     * **High-Z K-edge jump (Hg 83.1 keV cinnabar / Pb 88.0 keV minium *rubrica*):** because
       ``74/78 keV`` sits just below the Hg/Pb K-edges while ``110/137 keV`` sits above them,
       Hg/Pb exhibit **higher** attenuation at ``110/137 keV`` than ``74/78 keV`` (positive
       ``(alpha * high + beta) - low``).

2. **Native Level-0 1.129 um Surface Micro-Topography + Recto & Flipped-Normal Verso Sweep:**
   - Maps ``20260411134726`` ``tifxyz`` meshes (``5753_0``, ``5753_-1..-7``, and
     ``20260701183124-w010-027`` with ``u in [0.50, 1.00]``) into native Level-0 ``1.129 um``
     (``20260608103018``) via the exact official S3 ``r2`` affine + Thin-Plate Spline inverse
     (verified ``0.002 vx`` round-trip parity) or loads pre-warped ``1.129 um`` meshes directly.
   - Renders both **recto** (``+normal``) and **flipped-normal verso** (``-normal``) stacks,
     extracting sub-voxel papyrus surface heightmaps, detrended micro-relief, surface-normal
     roughness, local curvature energy, CT surface-vs-core dipole, and Roth & Nowak raw surface
     layers calibrated against ``col. -1``/``col. -2`` positive controls and blank intercolumnium.
   - Emits uniform linear grayscale blind-ready PNG/TIFF outputs (zero per-panel stretching,
     zero manual annotation, 1 cm scale metadata, and machine-readable provenance receipts).

Pure NumPy / SciPy / Pillow (zero top-level PyTorch import so lazy-torch contracts remain intact).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from . import ct_sampling as cs
from . import models_3d, stress_bench, tifxyz

Image.MAX_IMAGE_PIXELS = None

ALLOWED_SAMPLE_ID: str = "PHercParis4"
PRIZE_TRACK_ID: str = "PHercParis4_Title_Prize_50k"
HOLDOUT_SCROLLS: frozenset[str] = frozenset({"PHERC1447", "PHERC0841"})
S3_BUCKET_ROOT: str = "s3://vesuvius-challenge-open-data/"
S3_HTTPS_ROOT: str = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"

# Exact Z overlap intervals in primary 2.400 um 78 keV volume (20260411134726).
# High Z = TOP on PHercParis4 (z_direction_is_top_to_bottom = False).
PARIS4_CORE_SUBSCRIPTIO_Z_RANGE_2P4UM: tuple[int, int] = (42128, 48770)
PARIS4_HIGHRES_Z_RANGE_2P4UM: tuple[int, int] = (28080, 56356)
PARIS4_UPPER_RECTO_Z_RANGE_2P4UM: tuple[int, int] = (56000, 75784)
PARIS4_FULL_TITLE_Z_RANGE_2P4UM: tuple[int, int] = (42128, 75784)
PARIS4_UMBILICUS_KEY: str = (
    "PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json"
)
PARIS4_UMBILICUS_HTTPS: str = S3_HTTPS_ROOT + PARIS4_UMBILICUS_KEY

# Matches scroll IDs even when bounded by underscores/slashes (e.g. /tmp/my_PHerc1447_mesh)
_OTHER_SCROLL_RE = re.compile(r"(?i)(?<![a-z0-9])pherc[a-z0-9]+")


@dataclass(frozen=True)
class Paris4VolumeSpec:
    """Pinned metadata for one published PHercParis4 CT volume."""

    volume_id: str
    pixel_um: float
    energy_kev: float
    shape_zyx: tuple[int, int, int]
    chunks_zyx: tuple[int, int, int]
    zarr_name: str
    role: str
    z_direction_is_top_to_bottom: bool = False
    max_pyramid_level: int = 0

    def validate_level(self, level: int) -> int:
        if isinstance(level, bool) or not isinstance(level, (int, np.integer)):
            raise TypeError(f"OME-Zarr pyramid level must be an integer, got {type(level).__name__}")
        lvl = int(level)
        if lvl < 0 or lvl > int(self.max_pyramid_level):
            raise ValueError(
                f"Unsupported OME-Zarr pyramid level {lvl} for {self.volume_id} "
                f"(supported: 0..{self.max_pyramid_level})."
            )
        return lvl

    def shape_zyx_at_level(self, level: int = 0) -> tuple[int, int, int]:
        lvl = self.validate_level(level)
        if lvl == 0:
            return self.shape_zyx
        scale = 1 << lvl
        sz, sy, sx = self.shape_zyx
        return (math.ceil(sz / scale), math.ceil(sy / scale), math.ceil(sx / scale))

    def pixel_um_at_level(self, level: int = 0) -> float:
        lvl = self.validate_level(level)
        return float(self.pixel_um) * float(1 << lvl)

    def s3_uri_at_level(self, level: int = 0) -> str:
        lvl = self.validate_level(level)
        return f"{S3_BUCKET_ROOT}PHercParis4/volumes/{self.zarr_name}/{lvl}"

    def array_spec_at_level(self, level: int = 0) -> cs.ArraySpec:
        return cs.ArraySpec(shape=self.shape_zyx_at_level(level), chunks=self.chunks_zyx)

    @property
    def s3_uri(self) -> str:
        return self.s3_uri_at_level(0)

    @property
    def https_base(self) -> str:
        return f"{S3_HTTPS_ROOT}PHercParis4/volumes/{self.zarr_name}/"

    @property
    def array_spec(self) -> cs.ArraySpec:
        return self.array_spec_at_level(0)

    @property
    def px_per_cm(self) -> float:
        return 10_000.0 / float(self.pixel_um)


PARIS4_VOLUMES: dict[str, Paris4VolumeSpec] = {
    "20260310170716": Paris4VolumeSpec(
        volume_id="20260310170716",
        pixel_um=45.532,
        energy_kev=74.0,
        shape_zyx=(4071, 2264, 2264),
        chunks_zyx=(128, 128, 128),
        zarr_name="20260310170716-45.532um-11.0m-74keV-masked.zarr",
        role="macro_dual_energy_low_74keV",
    ),
    "20260310173927": Paris4VolumeSpec(
        volume_id="20260310173927",
        pixel_um=45.532,
        energy_kev=110.0,
        shape_zyx=(4066, 2264, 2264),
        chunks_zyx=(128, 128, 128),
        zarr_name="20260310173927-45.532um-11.0m-110keV-masked.zarr",
        role="macro_dual_energy_high_110keV",
    ),
    "20260411134726": Paris4VolumeSpec(
        volume_id="20260411134726",
        pixel_um=2.400,
        energy_kev=78.0,
        shape_zyx=(75784, 32693, 32693),
        chunks_zyx=(128, 128, 128),
        zarr_name="20260411134726-2.400um-0.2m-78keV-masked.zarr",
        role="primary_full_scroll_2p4um_78keV",
        max_pyramid_level=5,
    ),
    "20260323153942": Paris4VolumeSpec(
        volume_id="20260323153942",
        pixel_um=2.400,
        energy_kev=137.0,
        shape_zyx=(6625, 8431, 8431),
        chunks_zyx=(128, 128, 128),
        zarr_name="20260323153942-2.400um-0.2m-137keV-masked.zarr",
        role="micro_dual_energy_high_137keV_core_slab",
    ),
    "20260608103018": Paris4VolumeSpec(
        volume_id="20260608103018",
        pixel_um=1.129,
        energy_kev=78.0,
        shape_zyx=(59969, 36006, 32354),
        chunks_zyx=(128, 128, 128),
        zarr_name="20260608103018-1.129um-0.2m-78keV-masked.zarr",
        role="native_level0_1p129um_highres_core",
        max_pyramid_level=5,
    ),
    "20230205180739": Paris4VolumeSpec(
        volume_id="20230205180739",
        pixel_um=7.910,
        energy_kev=54.0,
        shape_zyx=(14369, 7888, 8096),
        chunks_zyx=(128, 128, 128),
        zarr_name="20230205180739-7.910um-54keV-masked.zarr",
        role="dls_54keV_top_half_transform_bridge",
    ),
    "20230206171837": Paris4VolumeSpec(
        volume_id="20230206171837",
        pixel_um=7.910,
        energy_kev=54.0,
        shape_zyx=(14376, 7888, 8096),
        chunks_zyx=(128, 128, 128),
        zarr_name="20230206171837-7.910um-54keV-masked.zarr",
        role="dls_54keV_bottom_half",
    ),
}


@dataclass(frozen=True)
class Paris4SegmentSpec:
    """Verified S3 segment metadata for PHercParis4 core *subscriptio* & positive controls."""

    segment_id: str
    mesh_timestamp: str
    role: str  # "positive_control" | "subscriptio_target" | "past_fold_flap"
    default_u_range: tuple[float, float] = (0.0, 1.0)
    notes: str = ""

    @property
    def mesh_2p4um_s3_prefix(self) -> str:
        return (
            f"PHercParis4/segments/{self.segment_id}/mesh/"
            f"{self.mesh_timestamp}-on-20260411134726-2.4um.tifxyz/"
        )

    @property
    def mesh_1p129um_s3_prefix(self) -> str:
        return (
            f"PHercParis4/segments/{self.segment_id}/mesh/"
            f"{self.mesh_timestamp}-on-20260608103018-1.129um-t2.tifxyz/"
        )


PARIS4_TARGET_SEGMENTS: dict[str, Paris4SegmentSpec] = {
    "20260602225659-5753_0": Paris4SegmentSpec(
        "20260602225659-5753_0",
        "20260602225659",
        "positive_control",
        notes="col. -2 known-ink positive control",
    ),
    "20260603005223-5753_-1": Paris4SegmentSpec(
        "20260603005223-5753_-1",
        "20260603005223",
        "positive_control",
        notes="col. -1 final text column (7 lines + paragraphos at top) positive control",
    ),
    "20260603024952-5753_-2": Paris4SegmentSpec(
        "20260603024952-5753_-2",
        "20260603024952",
        "subscriptio_target",
        notes="blank wrap -2 immediately following col. -1",
    ),
    "20260603042357-5753_-3": Paris4SegmentSpec(
        "20260603042357-5753_-3",
        "20260603042357",
        "subscriptio_target",
        notes="blank wrap -3 (prime subscriptio zone)",
    ),
    "20260603145540-5753_-4": Paris4SegmentSpec(
        "20260603145540-5753_-4",
        "20260603145540",
        "subscriptio_target",
        notes="blank wrap -4 (prime subscriptio zone)",
    ),
    "20260603190005-5753_-5": Paris4SegmentSpec(
        "20260603190005-5753_-5",
        "20260603190005",
        "subscriptio_target",
        notes="blank wrap -5 (inner core subscriptio zone)",
    ),
    "20260603185441-5753_-6": Paris4SegmentSpec(
        "20260603185441-5753_-6",
        "20260603185441",
        "subscriptio_target",
        notes="blank wrap -6 (inner core subscriptio zone)",
    ),
    "20260602204401-5753_-7": Paris4SegmentSpec(
        "20260602204401-5753_-7",
        "20260602204401",
        "subscriptio_target",
        notes="blank wrap -7 (deepest inner core)",
    ),
    "20260701183124-w010-027": Paris4SegmentSpec(
        "20260701183124-w010-027",
        "20260701183124",
        "past_fold_flap",
        default_u_range=(0.50, 1.00),
        notes="continuous inner wraps w010-027 incl. past-fold 3.9 cm flap u in [0.785, 0.987]",
    ),
}


# ------------------------------------------------------------------------------------------
# Hard PHercParis4-only isolation guard (zero 2.4 / 1.129 um bleed into other prize tracks)
# ------------------------------------------------------------------------------------------


def validate_paris4_only(
    sample_id: str,
    *,
    volume_id: str | None = None,
    uri: str | None = None,
) -> str:
    """Strictly refuse ANY sample except ``PHercParis4`` and any non-PHercParis4 volume/URI.

    Prevents ``2.400 um`` and ``1.129 um`` higher-resolution rescan pipelines from ever touching
    First Letters scrolls, Grand Prize scrolls, or sealed holdouts (``PHerc1447``, ``PHerc0841``).
    """
    clean = str(sample_id).strip()
    upper = clean.upper()
    if upper in HOLDOUT_SCROLLS:
        raise ValueError(
            f"Refusing holdout scroll {clean!r}: PHerc1447 is permanently sealed and PHerc0841 is "
            "reserved strictly for final quantitative evaluation; paris4_title_hunt accepts ONLY "
            f"{ALLOWED_SAMPLE_ID!r}."
        )
    if upper != ALLOWED_SAMPLE_ID.upper():
        raise ValueError(
            f"Refusing non-PHercParis4 sample {clean!r}: paris4_title_hunt uses 2.400/1.129 um "
            "higher-resolution rescans and dual-energy volumes that are strictly isolated to "
            f"{ALLOWED_SAMPLE_ID!r} ({PRIZE_TRACK_ID}) and forbidden on First Letters / Grand Prize."
        )
    if volume_id is not None:
        vid = str(volume_id).strip()
        if vid not in PARIS4_VOLUMES:
            raise ValueError(
                f"Volume {vid!r} is not in the pinned PHercParis4 volume registry "
                f"{sorted(PARIS4_VOLUMES)}."
            )
    if uri is not None:
        uri_s = str(uri).strip()
        norm_parts = uri_s.replace("\\", "/").split("/")
        if ".." in norm_parts:
            raise ValueError(
                f"Refusing path/URI {uri_s!r}: parent directory traversal ('..') is forbidden."
            )
        for match in _OTHER_SCROLL_RE.finditer(uri_s):
            tok = match.group(0)
            if tok.upper() != ALLOWED_SAMPLE_ID.upper():
                raise ValueError(
                    f"Refusing URI/path {uri_s!r}: references non-PHercParis4 scroll {tok!r}."
                )
        if uri_s.startswith(("s3://", "http://", "https://")) and (
            "PHercParis4/" not in uri_s and "phercparis4/" not in uri_s.lower()
        ):
            raise ValueError(
                f"Refusing remote URI {uri_s!r}: must reside under PHercParis4/."
            )
    return ALLOWED_SAMPLE_ID


def validate_thin_ink_checkpoint_firewall(
    checkpoint_path: Path | str,
    *,
    expected_sha256: str | None = None,
    extra_texts: Sequence[str] = (),
) -> str | None:
    """Enforce the holdout checkpoint firewall (PHerc1447 / PHerc0841 / DinoVol v3) before loading."""
    path_str = str(checkpoint_path).strip()
    norm_parts = path_str.replace("\\", "/").split("/")
    if ".." in norm_parts:
        raise ValueError(
            f"Refusing checkpoint path {path_str!r}: parent directory traversal ('..') is forbidden."
        )
    lower = path_str.lower()
    for bad_tok in ("pherc1447", "pherc_1447", "pherc0841", "pherc_0841", "paranke", "prodigle"):
        if bad_tok in lower:
            raise ValueError(
                f"Refusing holdout-contaminated checkpoint path {path_str!r} (matched {bad_tok!r})."
            )

    exp_sha = str(expected_sha256).strip().lower() if expected_sha256 else None
    actual_sha: str | None = None
    p = Path(checkpoint_path)
    if p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        actual_sha = h.hexdigest()
        if exp_sha is not None and actual_sha != exp_sha:
            raise RuntimeError(
                f"Checkpoint SHA-256 mismatch for {p}: actual={actual_sha} expected={exp_sha}"
            )

    shas_to_check = [s for s in (actual_sha, exp_sha) if s]
    if not shas_to_check:
        stress_bench.validate_checkpoint_firewall(path_str, extra_texts=extra_texts)
        models_3d.validate_dinovol_backbone_firewall(path_str, extra_texts=extra_texts)
    else:
        for sha_val in dict.fromkeys(shas_to_check):
            stress_bench.validate_checkpoint_firewall(
                path_str, expected_sha256=sha_val, extra_texts=extra_texts
            )
            models_3d.validate_dinovol_backbone_firewall(
                path_str, expected_sha256=sha_val, extra_texts=extra_texts
            )
    return actual_sha or exp_sha


# ------------------------------------------------------------------------------------------
# Official S3 3D Affine + Thin-Plate Spline (TPS) coordinate transforms
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OfficialTransformRecord:
    source_volume: str
    target_volume: str
    s3_key: str
    sha256: str
    matrix_3x4: tuple[tuple[float, float, float, float], ...]
    has_tps: bool = False

    @property
    def https_url(self) -> str:
        return S3_HTTPS_ROOT + self.s3_key


# Verified live against s3://vesuvius-challenge-open-data/PHercParis4/transforms/
OFFICIAL_PARIS4_TRANSFORMS: dict[tuple[str, str], OfficialTransformRecord] = {
    ("20260608103018", "20260411134726"): OfficialTransformRecord(
        source_volume="20260608103018",
        target_volume="20260411134726",
        s3_key="PHercParis4/transforms/20260608103018-to-20260411134726-r2/fit/transform.json",
        sha256="e381d6e25bb889cff7e0566fe2d51d8b81106ba204cff30147792fd5d4150672",
        matrix_3x4=(
            (0.4707942563895068, 0.006102637562520247, 0.00018657710155911382, 5804.892288397128),
            (-0.006019583508057779, 0.4707979193419227, -0.0010813660780880135, 5493.306973417731),
            (-0.00011907163138255003, 0.0011705228094887653, 0.4707525771238577, 28083.474996619894),
        ),
        has_tps=True,
    ),
    ("20260323153942", "20230205180739"): OfficialTransformRecord(
        source_volume="20260323153942",
        target_volume="20230205180739",
        s3_key="PHercParis4/transforms/20260323153942-to-20230205180739-r1/fit/transform.json",
        sha256="057abe4af41076bdee6e6eb74b198bdd1bec8607cc7ee0dc1c5979a168d2af3e",
        matrix_3x4=(
            (-0.23621143064857364, -0.19693581640857907, 0.002388220406282726, 7034.614463353075),
            (-0.19682609059408498, 0.23585743108741802, -0.004050126154489958, 3203.973859828384),
            (-0.0009748504477406541, 0.00502443683682706, 0.3065904924438596, 3895.121788095995),
        ),
        has_tps=False,
    ),
    ("20260411134726", "20230205180739"): OfficialTransformRecord(
        source_volume="20260411134726",
        target_volume="20230205180739",
        s3_key="PHercParis4/transforms/20260411134726-to-20230205180739-r1/fit/transform.json",
        sha256="d9443fc545b5e53cec50b1e65a284679ba18c4293cd3efa354b939d0b2c477c4",
        matrix_3x4=(
            (-0.23841071793061291, -0.19362400462393486, 0.0021338753748049444, 11024.043667710986),
            (-0.19369582314244563, 0.23850010646891293, -0.003964264465841007, 2861.834433287773),
            (-0.0008390736081137979, 0.004538179336261518, 0.30657436617414124, -9057.070809768327),
        ),
        has_tps=False,
    ),
}


@dataclass(frozen=True)
class Affine3D:
    """3D affine transform mapping ``(x, y, z)`` points via ``A @ p + t``."""

    matrix: np.ndarray  # [3, 4] float64

    def __post_init__(self) -> None:
        arr = np.asarray(self.matrix, dtype=np.float64)
        if arr.shape == (4, 4):
            arr = arr[:3, :4]
        if arr.shape != (3, 4) or not np.isfinite(arr).all():
            raise ValueError(f"Expected finite (3, 4) affine matrix, got {arr.shape}")
        object.__setattr__(self, "matrix", arr.copy())

    @classmethod
    def identity(cls) -> Affine3D:
        mat = np.zeros((3, 4), dtype=np.float64)
        mat[0, 0] = mat[1, 1] = mat[2, 2] = 1.0
        return cls(mat)

    @property
    def linear(self) -> np.ndarray:
        return self.matrix[:, :3]

    @property
    def translation(self) -> np.ndarray:
        return self.matrix[:, 3]

    def as_4x4(self) -> np.ndarray:
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = self.matrix
        return out

    @property
    def determinant(self) -> float:
        return float(np.linalg.det(self.linear))

    @property
    def isotropic_scale(self) -> float:
        det = abs(self.determinant)
        if det <= 0.0:
            raise ValueError("Singular 3D affine transform (det == 0)")
        return float(det ** (1.0 / 3.0))

    def invert(self) -> Affine3D:
        inv4 = np.linalg.inv(self.as_4x4())
        return Affine3D(inv4[:3, :4])

    def compose(self, first: Affine3D) -> Affine3D:
        """Return ``self(first(p))``."""
        prod = self.as_4x4() @ first.as_4x4()
        return Affine3D(prod[:3, :4])

    def apply_points(self, points: np.ndarray) -> np.ndarray:
        """Transform ``[N, 3]`` or ``[3, H, W]`` ``(x, y, z)`` coordinates."""
        pts = np.asarray(points, dtype=np.float64)
        a_mat = self.linear
        t_vec = self.translation
        if pts.ndim == 2 and pts.shape[1] == 3:
            return pts @ a_mat.T + t_vec[None, :]
        if pts.ndim == 3 and pts.shape[0] == 3:
            flat = pts.reshape(3, -1).T
            out = flat @ a_mat.T + t_vec[None, :]
            return out.T.reshape(pts.shape)
        raise ValueError(f"Expected points of shape [N, 3] or [3, H, W], got {pts.shape}")

    def apply_normals(self, normals: np.ndarray) -> np.ndarray:
        """Transform unit surface normals via inverse-transpose ``sign(det(A)) * A^{-T} n``."""
        nrm = np.asarray(normals, dtype=np.float64)
        det = self.determinant
        if abs(det) < 1e-12:
            raise ValueError("Cannot transform normals through singular affine matrix")
        sign = 1.0 if det >= 0.0 else -1.0
        inv_t = sign * np.linalg.inv(self.linear).T
        if nrm.ndim == 2 and nrm.shape[1] == 3:
            raw = nrm @ inv_t.T
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            return np.divide(raw, norms, out=np.zeros_like(raw), where=norms > 1e-12)
        if nrm.ndim == 3 and nrm.shape[0] == 3:
            flat = nrm.reshape(3, -1).T
            raw = flat @ inv_t.T
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            unit = np.divide(raw, norms, out=np.zeros_like(raw), where=norms > 1e-12)
            return unit.T.reshape(nrm.shape)
        raise ValueError(f"Expected normals of shape [N, 3] or [3, H, W], got {nrm.shape}")


@dataclass(frozen=True)
class ThinPlateSpline3D:
    """Official S3 ``kernel='-r'`` 3D Thin-Plate Spline residual displacement field."""

    centre: np.ndarray  # [3] float64
    scale: float
    control_points: np.ndarray  # [M, 3] float64
    weights: np.ndarray  # [M, 3] float64
    affine: np.ndarray  # [4, 3] float64
    kernel: str = "-r"

    def __post_init__(self) -> None:
        if self.kernel != "-r":
            raise ValueError(f"Unsupported TPS kernel {self.kernel!r}; expected '-r'")
        centre = np.asarray(self.centre, dtype=np.float64)
        ctrl = np.asarray(self.control_points, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        aff = np.asarray(self.affine, dtype=np.float64)
        if centre.shape != (3,) or ctrl.ndim != 2 or ctrl.shape[1] != 3:
            raise ValueError("Invalid TPS centre or control_points shape")
        if w.shape != ctrl.shape or aff.shape != (4, 3):
            raise ValueError("Invalid TPS weights or affine shape")
        if float(self.scale) <= 0.0:
            raise ValueError("TPS scale must be positive")
        object.__setattr__(self, "centre", centre.copy())
        object.__setattr__(self, "scale", float(self.scale))
        object.__setattr__(self, "control_points", ctrl.copy())
        object.__setattr__(self, "weights", w.copy())
        object.__setattr__(self, "affine", aff.copy())

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, kernel: str = "-r") -> ThinPlateSpline3D:
        return cls(
            centre=np.asarray(payload["centre"], dtype=np.float64),
            scale=float(payload["scale"]),
            control_points=np.asarray(payload["control_points"], dtype=np.float64),
            weights=np.asarray(payload["weights"], dtype=np.float64),
            affine=np.asarray(payload["affine"], dtype=np.float64),
            kernel=str(payload.get("kernel", kernel)),
        )

    def evaluate_delta(self, points: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
        """Evaluate additive 3D TPS displacement for ``[N, 3]`` or ``[3, H, W]`` points."""
        pts = np.asarray(points, dtype=np.float64)
        is_grid = pts.ndim == 3 and pts.shape[0] == 3
        if is_grid:
            flat = pts.reshape(3, -1).T
        elif pts.ndim == 2 and pts.shape[1] == 3:
            flat = pts
        else:
            raise ValueError(f"Expected points of shape [N, 3] or [3, H, W], got {pts.shape}")

        n_pts = flat.shape[0]
        out = np.empty((n_pts, 3), dtype=np.float64)
        uc = (self.control_points - self.centre[None, :]) / self.scale
        step = max(1, int(batch_size))
        for start in range(0, n_pts, step):
            end = min(start + step, n_pts)
            u = (flat[start:end] - self.centre[None, :]) / self.scale
            diff = u[:, None, :] - uc[None, :, :]
            r = np.linalg.norm(diff, axis=-1)
            poly = np.empty((end - start, 4), dtype=np.float64)
            poly[:, 0] = 1.0
            poly[:, 1:] = u
            out[start:end] = (-r) @ self.weights + poly @ self.affine
        return out.T.reshape(pts.shape) if is_grid else out


@dataclass(frozen=True)
class VolumeTransform3D:
    """Coordinate transform from ``source_volume`` to ``target_volume`` (affine + optional TPS)."""

    source_volume: str
    target_volume: str
    affine: Affine3D
    tps: ThinPlateSpline3D | None = None
    source_sha256: str | None = None
    source_url: str | None = None

    def apply_points(self, points: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
        base = self.affine.apply_points(points)
        if self.tps is None:
            return base
        return base + self.tps.evaluate_delta(points, batch_size=batch_size)

    def apply_normals(self, normals: np.ndarray) -> np.ndarray:
        return self.affine.apply_normals(normals)

    def metadata(self) -> dict[str, Any]:
        return {
            "source_volume": self.source_volume,
            "target_volume": self.target_volume,
            "matrix_3x4": [[round(float(v), 12) for v in row] for row in self.affine.matrix],
            "isotropic_scale": round(self.affine.isotropic_scale, 8),
            "determinant": round(self.affine.determinant, 10),
            "has_tps": self.tps is not None,
            "source_sha256": self.source_sha256,
            "source_url": self.source_url,
        }


def parse_transform_json(
    raw_bytes: bytes | str,
    *,
    source_volume: str,
    target_volume: str,
    invert: bool = False,
    expected_sha256: str | None = None,
    source_url: str | None = None,
) -> VolumeTransform3D:
    """Parse an official S3 ``PHercParis4/transforms/.../fit/transform.json`` document."""
    validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=source_volume)
    validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=target_volume)
    data = raw_bytes.encode("utf-8") if isinstance(raw_bytes, str) else bytes(raw_bytes)
    actual_sha = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and actual_sha != str(expected_sha256).strip().lower():
        raise ValueError(
            f"Transform JSON SHA-256 mismatch: actual={actual_sha} expected={expected_sha256}"
        )
    doc = json.loads(data.decode("utf-8"))
    mat = doc.get("transformation_matrix")
    if mat is None:
        raise ValueError("transform.json is missing required 'transformation_matrix'")
    aff = Affine3D(np.asarray(mat, dtype=np.float64))
    deform = doc.get("deformation")
    tps: ThinPlateSpline3D | None = None
    if invert:
        aff = aff.invert()
        if isinstance(deform, dict) and isinstance(deform.get("inverse"), dict):
            tps = ThinPlateSpline3D.from_dict(
                deform["inverse"], kernel=str(deform.get("kernel", "-r"))
            )
        src_vol, tgt_vol = target_volume, source_volume
    else:
        if isinstance(deform, dict) and "control_points" in deform:
            tps = ThinPlateSpline3D.from_dict(deform)
        src_vol, tgt_vol = source_volume, target_volume
    return VolumeTransform3D(
        source_volume=src_vol,
        target_volume=tgt_vol,
        affine=aff,
        tps=tps,
        source_sha256=actual_sha,
        source_url=source_url,
    )


def get_paris4_transform(
    source_volume: str,
    target_volume: str,
    *,
    transform_json_path: Path | None = None,
    fetch_tps: bool = False,
    timeout_s: float = 20.0,
) -> VolumeTransform3D:
    """Resolve the official 3D coordinate transform between any two ``PHercParis4`` volumes."""
    validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=source_volume)
    validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=target_volume)

    if source_volume == target_volume:
        return VolumeTransform3D(
            source_volume=source_volume,
            target_volume=target_volume,
            affine=Affine3D.identity(),
        )

    # Same BM18 mount 32 minutes apart (refined per slab via 3D phase correlation)
    if {source_volume, target_volume} == {"20260310170716", "20260310173927"}:
        return VolumeTransform3D(
            source_volume=source_volume,
            target_volume=target_volume,
            affine=Affine3D.identity(),
        )

    # Direct or inverted official transform
    direct = OFFICIAL_PARIS4_TRANSFORMS.get((source_volume, target_volume))
    inverse = OFFICIAL_PARIS4_TRANSFORMS.get((target_volume, source_volume))
    if direct is not None or inverse is not None:
        rec = direct if direct is not None else inverse
        assert rec is not None
        is_inv = direct is None
        if transform_json_path is not None:
            raw = Path(transform_json_path).read_bytes()
            return parse_transform_json(
                raw,
                source_volume=rec.source_volume,
                target_volume=rec.target_volume,
                invert=is_inv,
                source_url=str(transform_json_path),
            )
        if fetch_tps and rec.has_tps:
            with urllib.request.urlopen(rec.https_url, timeout=timeout_s) as resp:
                raw = resp.read()
            return parse_transform_json(
                raw,
                source_volume=rec.source_volume,
                target_volume=rec.target_volume,
                invert=is_inv,
                expected_sha256=rec.sha256,
                source_url=rec.https_url,
            )
        aff = Affine3D(np.asarray(rec.matrix_3x4, dtype=np.float64))
        if is_inv:
            aff = aff.invert()
        return VolumeTransform3D(
            source_volume=source_volume,
            target_volume=target_volume,
            affine=aff,
            tps=None,
            source_sha256=rec.sha256,
            source_url=rec.https_url,
        )

    # Composed bridge through DLS 20230205180739 (e.g. 20260411134726 <-> 20260323153942)
    bridge = "20230205180739"
    rec_src = OFFICIAL_PARIS4_TRANSFORMS.get((source_volume, bridge))
    rec_tgt = OFFICIAL_PARIS4_TRANSFORMS.get((target_volume, bridge))
    if rec_src is not None and rec_tgt is not None:
        t_src_to_bridge = Affine3D(np.asarray(rec_src.matrix_3x4, dtype=np.float64))
        t_tgt_to_bridge = Affine3D(np.asarray(rec_tgt.matrix_3x4, dtype=np.float64))
        composed = t_tgt_to_bridge.invert().compose(t_src_to_bridge)
        combo_sha = hashlib.sha256(
            f"{rec_src.sha256}:{rec_tgt.sha256}".encode("ascii")
        ).hexdigest()
        return VolumeTransform3D(
            source_volume=source_volume,
            target_volume=target_volume,
            affine=composed,
            tps=None,
            source_sha256=combo_sha,
            source_url=f"{rec_src.https_url} + inv({rec_tgt.https_url})",
        )

    raise ValueError(
        f"No official PHercParis4 transform path from {source_volume!r} to {target_volume!r}"
    )


def slice_mesh_uv_bounds(
    mesh: tifxyz.Tifxyz,
    *,
    u_range: tuple[float, float] = (0.0, 1.0),
    v_range: tuple[float, float] = (0.0, 1.0),
    z_range: tuple[float, float] | None = None,
    halo_nodes: int = 2,
) -> tuple[int, int, int, int] | None:
    """Resolve normalized ``(u_range, v_range)`` and optional Z-slab filter to node bounds.

    ``u`` runs along columns (wrap direction) and ``v`` runs along rows (scroll height).
    Returns half-open ``(r0, r1, c0, c1)`` node indices or ``None`` if no valid nodes intersect.
    """
    gh, gw = mesh.grid_shape
    u0, u1 = float(u_range[0]), float(u_range[1])
    v0, v1 = float(v_range[0]), float(v_range[1])
    if not (0.0 <= u0 < u1 <= 1.0) or not (0.0 <= v0 < v1 <= 1.0):
        raise ValueError(f"u_range={u_range} and v_range={v_range} must satisfy 0 <= a < b <= 1")

    r0 = max(0, math.floor(v0 * gh))
    r1 = min(gh, max(r0 + 2, math.ceil(v1 * gh)))
    c0 = max(0, math.floor(u0 * gw))
    c1 = min(gw, max(c0 + 2, math.ceil(u1 * gw)))

    sub_valid = np.asarray(mesh.valid[r0:r1, c0:c1], dtype=bool)
    if z_range is not None:
        z_lo, z_hi = float(z_range[0]), float(z_range[1])
        z_sub = np.asarray(mesh.xyz[2, r0:r1, c0:c1], dtype=np.float64)
        sub_valid = sub_valid & (z_sub >= z_lo) & (z_sub <= z_hi)

    if not sub_valid.any():
        return None
    rr, cc = np.where(sub_valid)
    halo = max(0, int(halo_nodes))
    nr0 = max(0, r0 + int(rr.min()) - halo)
    nr1 = min(gh, r0 + int(rr.max()) + 1 + halo)
    nc0 = max(0, c0 + int(cc.min()) - halo)
    nc1 = min(gw, c0 + int(cc.max()) + 1 + halo)
    if (nr1 - nr0) < 2 or (nc1 - nc0) < 2:
        return None
    return nr0, nr1, nc0, nc1


def transform_tifxyz_submesh(
    mesh: tifxyz.Tifxyz,
    transform: VolumeTransform3D | None,
    *,
    node_bounds: tuple[int, int, int, int] | None = None,
    target_stride: float | None = None,
) -> tifxyz.Tifxyz:
    """Slice a local sub-mesh and transform its valid nodes into ``target_volume`` coordinates.

    Transforming mesh nodes rather than full render pixels evaluates any TPS deformation ~400x
    faster and yields exact target-space tangents/normals directly through ``tifxyz.pixel_surface``.
    """
    gh, gw = mesh.grid_shape
    if node_bounds is None:
        r0, r1, c0, c1 = 0, gh, 0, gw
    else:
        r0, r1, c0, c1 = (int(v) for v in node_bounds)
        if not (0 <= r0 < r1 <= gh and 0 <= c0 < c1 <= gw):
            raise ValueError(f"node_bounds {node_bounds} out of mesh grid {(gh, gw)}")

    sub_xyz = np.asarray(mesh.xyz[:, r0:r1, c0:c1], dtype=np.float64).copy()
    sub_valid = np.asarray(mesh.valid[r0:r1, c0:c1], dtype=bool).copy()
    if transform is not None and sub_valid.any():
        pts_in = sub_xyz[:, sub_valid].T  # [N, 3]
        pts_out = transform.apply_points(pts_in)
        sub_xyz[:, sub_valid] = pts_out.T
        sub_valid &= np.isfinite(sub_xyz).all(axis=0)

    if target_stride is not None:
        eff_stride = float(target_stride)
    elif transform is not None:
        eff_stride = float(mesh.stride) * transform.affine.isotropic_scale
    else:
        eff_stride = float(mesh.stride)

    out_xyz = np.where(sub_valid[None, :, :], sub_xyz, tifxyz.INVALID_COORDINATE).astype(np.float32)
    meta = dict(mesh.meta)
    meta["scale"] = [1.0 / eff_stride, 1.0 / eff_stride]
    meta["source_node_bounds"] = [r0, r1, c0, c1]
    if transform is not None:
        meta["transformed_from_volume"] = transform.source_volume
        meta["transformed_to_volume"] = transform.target_volume
    return tifxyz.Tifxyz(
        xyz=out_xyz,
        valid=sub_valid,
        stride=eff_stride,
        meta=meta,
        quality=mesh.quality[r0:r1, c0:c1].copy() if mesh.quality is not None else None,
    )


def iter_node_chunks(
    node_bounds: tuple[int, int, int, int],
    *,
    effective_stride: float,
    max_chunk_px: int = 2048,
    step: int = 1,
    overlap_nodes: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Partition ``(r0, r1, c0, c1)`` mesh node bounds into RAM-bounded render chunks."""
    r0, r1, c0, c1 = (int(v) for v in node_bounds)
    if (r1 - r0) < 2 or (c1 - c0) < 2:
        return []
    px_per_node = max(float(effective_stride) / max(1, int(step)), 1e-6)
    span_nodes = max(4, math.floor(float(max_chunk_px) / px_per_node))
    ov = max(0, min(int(overlap_nodes), span_nodes // 2))
    advance = max(2, span_nodes - ov)

    chunks: list[tuple[int, int, int, int]] = []
    rr = r0
    while rr < r1 - 1:
        rr_end = min(rr + span_nodes, r1)
        if rr_end - rr < 2:
            break
        cc = c0
        while cc < c1 - 1:
            cc_end = min(cc + span_nodes, c1)
            if cc_end - cc < 2:
                break
            chunks.append((rr, rr_end, cc, cc_end))
            if cc_end == c1:
                break
            cc += advance
        if rr_end == r1:
            break
        rr += advance
    return chunks


def download_paris4_segment_mesh(
    segment_id: str,
    dest_root: Path,
    *,
    mesh_space: str = "20260411134726",
    timeout_s: float = 60.0,
) -> Path:
    """Download one official ``PHercParis4`` ``tifxyz`` segment folder from anonymous public S3."""
    validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=mesh_space)
    spec = PARIS4_TARGET_SEGMENTS.get(str(segment_id).strip())
    if spec is None:
        raise ValueError(
            f"Unknown PHercParis4 segment {segment_id!r}; expected one of {sorted(PARIS4_TARGET_SEGMENTS)}"
        )
    if mesh_space == "20260411134726":
        prefix = spec.mesh_2p4um_s3_prefix
    elif mesh_space == "20260608103018":
        prefix = spec.mesh_1p129um_s3_prefix
    else:
        raise ValueError(
            f"Pre-baked S3 meshes exist for 20260411134726 or 20260608103018, got {mesh_space!r}"
        )
    out_dir = Path(dest_root) / f"{spec.segment_id}__{mesh_space}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
        target = out_dir / fname
        if target.is_file() and target.stat().st_size > 0:
            continue
        url = S3_HTTPS_ROOT + prefix + fname
        validate_paris4_only(ALLOWED_SAMPLE_ID, uri=url)
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(resp.read())
            tmp.replace(target)
    return out_dir


def _max_render_shape(mesh: tifxyz.Tifxyz, pixel_convention: str) -> tuple[int, int]:
    """Largest valid ``(h, w)`` render shape inside ``mesh`` for any stride and pixel convention."""
    offset = tifxyz.pixel_offset_of(pixel_convention)
    gh, gw = mesh.grid_shape
    ph = math.floor((gh - 1) * float(mesh.stride) - offset + 1e-9) + 1
    pw = math.floor((gw - 1) * float(mesh.stride) - offset + 1e-9) + 1
    return max(0, ph), max(0, pw)


def _in_volume_bounds_mask(points_xyz: np.ndarray, shape_zyx: tuple[int, int, int], margin: float = 1.0) -> np.ndarray:
    """Boolean mask of ``[3, H, W]`` ``(x, y, z)`` points strictly inside ``shape_zyx``."""
    dz, dy, dx = (float(s) for s in shape_zyx)
    x, y, z = points_xyz[0], points_xyz[1], points_xyz[2]
    return (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= margin)
        & (x <= dx - 1.0 - margin)
        & (y >= margin)
        & (y <= dy - 1.0 - margin)
        & (z >= margin)
        & (z <= dz - 1.0 - margin)
    )


# ------------------------------------------------------------------------------------------
# Part (a): Dual-Energy K-Edge Metallic / Rubrica Alignment & Subtraction
# ------------------------------------------------------------------------------------------


def _parabolic_peak_offset(v_minus: float, v_zero: float, v_plus: float) -> float:
    denom = v_minus - 2.0 * v_zero + v_plus
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (v_minus - v_plus) / denom
    return float(np.clip(delta, -0.5, 0.5))


def estimate_3d_phase_shift(
    vol_ref: np.ndarray,
    vol_mov: np.ndarray,
    *,
    max_shift_vox: int = 16,
    upsample_parabolic: bool = True,
) -> dict[str, Any]:
    """Estimate sub-voxel 3D translation ``(dz, dy, dx)`` aligning ``vol_mov`` onto ``vol_ref``.

    Uses 3D separable Hann-windowed normalized cross-power spectrum (phase correlation) with
    optional parabolic sub-voxel peak refinement. Positive ``shift_zyx = (dz, dy, dx)`` means
    ``vol_ref[z, y, x]`` corresponds to ``vol_mov[z - dz, y - dy, x - dx]`` — i.e., shifting
    ``vol_mov`` by ``+shift_zyx`` aligns it onto ``vol_ref``.
    """
    a = np.asarray(vol_ref, dtype=np.float64)
    b = np.asarray(vol_mov, dtype=np.float64)
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(f"Expected 3D volumes, got shapes {a.shape} and {b.shape}")
    shape = tuple(min(sa, sb) for sa, sb in zip(a.shape, b.shape))
    if any(s < 4 for s in shape):
        raise ValueError(f"Overlap volume too small for 3D phase correlation: {shape}")
    a = a[: shape[0], : shape[1], : shape[2]]
    b = b[: shape[0], : shape[1], : shape[2]]

    a = a - float(a.mean())
    b = b - float(b.mean())
    wz = np.hanning(shape[0])[:, None, None]
    wy = np.hanning(shape[1])[None, :, None]
    wx = np.hanning(shape[2])[None, None, :]
    win = wz * wy * wx
    fa = np.fft.rfftn(a * win)
    fb = np.fft.rfftn(b * win)
    cross = fa * np.conj(fb)
    denom = np.abs(cross)
    # Soft whitening avoids amplifying pure-zero frequency bins
    eps = max(float(np.max(denom)) * 1e-6, 1e-12)
    corr = np.fft.irfftn(cross / (denom + eps), s=shape, axes=(0, 1, 2))

    # Restrict search to +-max_shift_vox around origin using wrapped indices
    lim = [min(int(max_shift_vox), s // 2 - 1) for s in shape]
    shifted = np.fft.fftshift(corr)
    centers = [s // 2 for s in shape]
    crop = shifted[
        centers[0] - lim[0] : centers[0] + lim[0] + 1,
        centers[1] - lim[1] : centers[1] + lim[1] + 1,
        centers[2] - lim[2] : centers[2] + lim[2] + 1,
    ]
    flat_idx = int(np.argmax(crop))
    kz, ky, kx = np.unravel_index(flat_idx, crop.shape)
    peak_val = float(crop[kz, ky, kx])
    bg_med = float(np.median(crop))
    bg_mad = float(np.median(np.abs(crop - bg_med))) * 1.4826
    snr = (peak_val - bg_med) / max(bg_mad, 1e-9)

    dz = float(kz - lim[0])
    dy = float(ky - lim[1])
    dx = float(kx - lim[2])
    if upsample_parabolic:
        if 0 < kz < crop.shape[0] - 1:
            dz += _parabolic_peak_offset(
                float(crop[kz - 1, ky, kx]), peak_val, float(crop[kz + 1, ky, kx])
            )
        if 0 < ky < crop.shape[1] - 1:
            dy += _parabolic_peak_offset(
                float(crop[kz, ky - 1, kx]), peak_val, float(crop[kz, ky + 1, kx])
            )
        if 0 < kx < crop.shape[2] - 1:
            dx += _parabolic_peak_offset(
                float(crop[kz, ky, kx - 1]), peak_val, float(crop[kz, ky, kx + 1])
            )
    return {
        "shift_zyx": (round(dz, 6), round(dy, 6), round(dx, 6)),
        "shift_xyz": (round(dx, 6), round(dy, 6), round(dz, 6)),
        "peak_corr": round(peak_val, 6),
        "snr": round(float(snr), 4),
        "overlap_shape_zyx": list(shape),
    }


def _phase_shift_2d(
    patch_ref: np.ndarray,
    patch_mov: np.ndarray,
    max_shift_px: int,
) -> tuple[float, float, float]:
    h, w = patch_ref.shape
    # Winsorize [2, 98] tails so bright single-energy metallic anomalies never hijack phase alignment
    lo_a, hi_a = np.percentile(patch_ref, [2.0, 98.0])
    lo_b, hi_b = np.percentile(patch_mov, [2.0, 98.0])
    a_clip = np.clip(patch_ref, lo_a, hi_a)
    b_clip = np.clip(patch_mov, lo_b, hi_b)
    a = a_clip - float(a_clip.mean())
    b = b_clip - float(b_clip.mean())
    if float(a.std()) < 1e-6 or float(b.std()) < 1e-6:
        return 0.0, 0.0, 0.0
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    fa = np.fft.rfft2(a * win)
    fb = np.fft.rfft2(b * win)
    cross = fa * np.conj(fb)
    mag = np.abs(cross)
    eps = max(float(np.max(mag)) * 1e-6, 1e-12)
    corr = np.fft.irfft2(cross / (mag + eps), s=(h, w), axes=(0, 1))
    shifted = np.fft.fftshift(corr)
    cy, cx = h // 2, w // 2
    ly = min(int(max_shift_px), cy - 1)
    lx = min(int(max_shift_px), cx - 1)
    if ly < 1 or lx < 1:
        return 0.0, 0.0, 0.0
    crop = shifted[cy - ly : cy + ly + 1, cx - lx : cx + lx + 1]
    ky, kx = np.unravel_index(int(np.argmax(crop)), crop.shape)
    peak = float(crop[ky, kx])
    med = float(np.median(crop))
    mad = float(np.median(np.abs(crop - med))) * 1.4826
    snr = (peak - med) / max(mad, 1e-9)
    dy = float(ky - ly)
    dx = float(kx - lx)
    if 0 < ky < crop.shape[0] - 1:
        dy += _parabolic_peak_offset(float(crop[ky - 1, kx]), peak, float(crop[ky + 1, kx]))
    if 0 < kx < crop.shape[1] - 1:
        dx += _parabolic_peak_offset(float(crop[ky, kx - 1]), peak, float(crop[ky, kx + 1]))
    return dy, dx, float(snr)


def estimate_2d_local_flow_alignment(
    ref_img: np.ndarray,
    mov_img: np.ndarray,
    valid_mask: np.ndarray,
    *,
    block_px: int = 128,
    stride_px: int | None = None,
    max_shift_px: int = 10,
    min_block_snr: float = 4.0,
    smooth_sigma_blocks: float = 1.0,
    warp_order: int = 3,
) -> dict[str, Any]:
    """Refine residual 2D sub-pixel misalignment between dual-energy surface renders.

    Computes blockwise Hann-windowed 2D phase correlation, filters low-SNR blocks, smooths the
    coarse shift field via confidence-weighted normalized convolution, upsamples to pixel grid,
    and warps ``mov_img`` onto ``ref_img`` via bicubic interpolation (``order=3``).
    """
    ref = np.asarray(ref_img, dtype=np.float64)
    mov = np.asarray(mov_img, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if ref.shape != mov.shape or ref.shape != mask.shape or ref.ndim != 2:
        raise ValueError(f"Mismatched 2D shapes: ref={ref.shape}, mov={mov.shape}, mask={mask.shape}")
    h, w = ref.shape
    blk = max(16, min(int(block_px), h, w))
    stp = max(8, int(stride_px) if stride_px is not None else blk // 2)

    ys = list(range(0, max(1, h - blk + 1), stp))
    if ys[-1] + blk < h:
        ys.append(h - blk)
    xs = list(range(0, max(1, w - blk + 1), stp))
    if xs[-1] + blk < w:
        xs.append(w - blk)

    gy, gx = len(ys), len(xs)
    dy_grid = np.zeros((gy, gx), dtype=np.float64)
    dx_grid = np.zeros((gy, gx), dtype=np.float64)
    w_grid = np.zeros((gy, gx), dtype=np.float64)
    y_centers = np.array([y + 0.5 * (blk - 1) for y in ys], dtype=np.float64)
    x_centers = np.array([x + 0.5 * (blk - 1) for x in xs], dtype=np.float64)

    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            m_blk = mask[y0 : y0 + blk, x0 : x0 + blk]
            if float(m_blk.mean()) < 0.35:
                continue
            dy, dx, snr = _phase_shift_2d(
                ref[y0 : y0 + blk, x0 : x0 + blk],
                mov[y0 : y0 + blk, x0 : x0 + blk],
                max_shift_px=max_shift_px,
            )
            if snr >= float(min_block_snr):
                dy_grid[iy, ix] = dy
                dx_grid[iy, ix] = dx
                w_grid[iy, ix] = min(snr, 30.0)

    active_blocks = int((w_grid > 0).sum())
    if active_blocks == 0:
        # Fallback to single global 2D shift on full image
        g_dy, g_dx, _g_snr = _phase_shift_2d(ref, mov, max_shift_px=max_shift_px)
        dy_full = np.full((h, w), g_dy, dtype=np.float64)
        dx_full = np.full((h, w), g_dx, dtype=np.float64)
        median_dy, median_dx = g_dy, g_dx
        global_fallback = True
    else:
        global_fallback = False
        if smooth_sigma_blocks > 0.0 and (gy > 1 or gx > 1):
            w_sm = ndimage.gaussian_filter(w_grid, sigma=float(smooth_sigma_blocks), mode="nearest")
            dy_sm = ndimage.gaussian_filter(dy_grid * w_grid, sigma=float(smooth_sigma_blocks), mode="nearest")
            dx_sm = ndimage.gaussian_filter(dx_grid * w_grid, sigma=float(smooth_sigma_blocks), mode="nearest")
            good = w_sm > 1e-9
            med_dy = float(np.median(dy_grid[w_grid > 0]))
            med_dx = float(np.median(dx_grid[w_grid > 0]))
            dy_coarse = np.where(good, dy_sm / np.maximum(w_sm, 1e-9), med_dy)
            dx_coarse = np.where(good, dx_sm / np.maximum(w_sm, 1e-9), med_dx)
        else:
            med_dy = float(np.median(dy_grid[w_grid > 0]))
            med_dx = float(np.median(dx_grid[w_grid > 0]))
            dy_coarse = np.where(w_grid > 0, dy_grid, med_dy)
            dx_coarse = np.where(w_grid > 0, dx_grid, med_dx)

        # Bilinearly interpolate coarse block centers onto pixel grid
        yy = np.arange(h, dtype=np.float64)
        xx = np.arange(w, dtype=np.float64)
        iy_f = np.interp(yy, y_centers, np.arange(gy, dtype=np.float64)) if gy > 1 else np.zeros(h)
        ix_f = np.interp(xx, x_centers, np.arange(gx, dtype=np.float64)) if gx > 1 else np.zeros(w)
        grid_coords = np.meshgrid(iy_f, ix_f, indexing="ij")
        dy_full = ndimage.map_coordinates(dy_coarse, grid_coords, order=1, mode="nearest")
        dx_full = ndimage.map_coordinates(dx_coarse, grid_coords, order=1, mode="nearest")
        median_dy, median_dx = med_dy, med_dx

    yy_grid, xx_grid = np.meshgrid(
        np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij"
    )
    # Positive (dy, dx) means ref[y, x] matches mov[y - dy, x - dx]
    sample_y = yy_grid - dy_full
    sample_x = xx_grid - dx_full
    warped = ndimage.map_coordinates(mov, [sample_y, sample_x], order=int(warp_order), mode="nearest")
    in_bounds = (
        mask
        & (sample_y >= 0.0)
        & (sample_y <= h - 1.0)
        & (sample_x >= 0.0)
        & (sample_x <= w - 1.0)
    )

    def _safe_corr(u: np.ndarray, v: np.ndarray, m: np.ndarray) -> float:
        if int(m.sum()) < 16:
            return 0.0
        a_v, b_v = u[m], v[m]
        sa, sb = float(a_v.std()), float(b_v.std())
        if sa < 1e-9 or sb < 1e-9:
            return 0.0
        return float(np.corrcoef(a_v, b_v)[0, 1])

    r_before = _safe_corr(ref, mov, in_bounds)
    r_after = _safe_corr(ref, warped, in_bounds)
    mag = np.hypot(dy_full[in_bounds], dx_full[in_bounds]) if in_bounds.any() else np.zeros(1)

    return {
        "warped_mov": warped.astype(np.float32),
        "valid_aligned": in_bounds,
        "dy_full": dy_full.astype(np.float32),
        "dx_full": dx_full.astype(np.float32),
        "median_shift_yx": (round(float(median_dy), 4), round(float(median_dx), 4)),
        "p90_shift_mag_px": round(float(np.percentile(mag, 90)), 4),
        "active_blocks": active_blocks,
        "total_blocks": gy * gx,
        "global_fallback": global_fallback,
        "corr_before": round(r_before, 6),
        "corr_after": round(r_after, 6),
    }


def _fit_robust_linear(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_iter: int = 8,
) -> tuple[float, float]:
    """Huber-weighted Orthogonal (Deming / TLS) fit ``y ≈ alpha * x + beta`` (symmetric, unbiased).

    Using perpendicular residuals avoids OLS attenuation bias when papyrus contrast is modest
    relative to CT noise, preserving strict symmetry between low-energy excess (Fe/Cu) and
    high-energy K-edge excess (Hg/Pb).
    """
    if x.size < 4:
        return 1.0, 0.0
    # Trim extreme 5% tails to exclude void / bright inclusions from initial fit
    lo_x, hi_x = np.percentile(x, [5.0, 95.0])
    lo_y, hi_y = np.percentile(y, [5.0, 95.0])
    core = (x >= lo_x) & (x <= hi_x) & (y >= lo_y) & (y <= hi_y)
    if int(core.sum()) < 8:
        core = np.ones_like(x, dtype=bool)
    xc, yc = x[core], y[core]
    if xc.size > 100_000:
        step = max(1, xc.size // 100_000)
        xc = xc[::step]
        yc = yc[::step]

    w = np.ones_like(xc, dtype=np.float64)
    alpha, beta = 1.0, 0.0
    for _ in range(int(n_iter)):
        w_sum = float(w.sum())
        if w_sum <= 1e-12:
            break
        mx = float(np.dot(w, xc) / w_sum)
        my = float(np.dot(w, yc) / w_sum)
        dx = xc - mx
        dy = yc - my
        s_xx = float(np.dot(w, dx * dx))
        s_yy = float(np.dot(w, dy * dy))
        s_xy = float(np.dot(w, dx * dy))
        if s_xx <= 1e-12 and s_yy <= 1e-12:
            alpha = 1.0
            beta = my - mx
            break
        if s_xy > 1e-12:
            diff = s_yy - s_xx
            alpha = float((diff + math.hypot(diff, 2.0 * s_xy)) / (2.0 * s_xy))
        elif s_xx > 1e-12 and s_yy > 1e-12:
            # Physical X-ray papyrus attenuation at two energies always has positive slope
            alpha = float(np.clip(math.sqrt(s_yy / s_xx), 0.1, 10.0))
        else:
            alpha = 1.0
        beta = my - alpha * mx
        resid = (yc - (alpha * xc + beta)) / math.hypot(1.0, alpha)
        scale = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
        delta = max(1.345 * scale, 1e-6)
        abs_r = np.abs(resid)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
    return float(alpha), float(beta)


def compute_dual_energy_subtraction(
    low_energy: np.ndarray,
    high_energy: np.ndarray,
    valid_mask: np.ndarray,
    *,
    calibrate_mask: np.ndarray | None = None,
    use_log_attenuation: bool = True,
    z_clip_blind: float = 6.0,
    anomaly_z_thresh: float = 3.5,
    min_cluster_px: int = 12,
    low_kev: float = 78.0,
    high_kev: float = 137.0,
) -> dict[str, Any]:
    """Compute dual-energy K-edge / photoelectric subtraction with both Fe/Cu and Hg/Pb channels.

    Fits ``f(low) ≈ alpha * f(high) + beta`` on valid papyrus background using robust Huber IRLS:
    - ``delta_low_minus_high = f(low) - (alpha * f(high) + beta)``
    - Positive ``z_map`` (``fe_cu_z``) isolates medium-Z photoelectric excess (Fe/Cu/Zn iron-gall,
      stronger at 74/78 keV than 110/137 keV).
    - Negative ``z_map`` (``hg_pb_kedge_z = max(-z_map, 0)``) isolates high-Z K-edge jump
      pigments (Hg 83.1 keV cinnabar / Pb 88.0 keV minium *rubrica*, stronger at 110/137 keV
      than at 74/78 keV!).
    - Blind-ready uint8 maps use a **fixed global linear scale** ``z in [0, z_clip_blind]`` with
      zero per-panel contrast stretching.
    """
    low_raw = np.asarray(low_energy, dtype=np.float64)
    high_raw = np.asarray(high_energy, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if low_raw.shape != high_raw.shape or low_raw.shape != valid.shape:
        raise ValueError(
            f"Shape mismatch: low={low_raw.shape}, high={high_raw.shape}, valid={valid.shape}"
        )
    cal = valid if calibrate_mask is None else (valid & np.asarray(calibrate_mask, dtype=bool))
    if not cal.any():
        cal = valid

    if use_log_attenuation:
        low_f = np.log1p(np.maximum(low_raw, 0.0))
        high_f = np.log1p(np.maximum(high_raw, 0.0))
    else:
        low_f = low_raw
        high_f = high_raw

    if not valid.any():
        zeros_f = np.zeros(low_raw.shape, dtype=np.float32)
        zeros_u8 = np.zeros(low_raw.shape, dtype=np.uint8)
        return {
            "alpha": 1.0,
            "beta": 0.0,
            "delta_low_minus_high": zeros_f,
            "z_map": zeros_f,
            "fe_cu_z": zeros_f,
            "hg_pb_kedge_z": zeros_f,
            "fe_cu_blind_u8": zeros_u8,
            "hg_pb_kedge_blind_u8": zeros_u8,
            "abs_z_blind_u8": zeros_u8,
            "clusters": [],
            "metrics": {"valid_px": 0, "low_kev": low_kev, "high_kev": high_kev},
        }

    alpha, beta = _fit_robust_linear(high_f[cal], low_f[cal])
    delta = np.zeros(low_raw.shape, dtype=np.float64)
    delta[valid] = low_f[valid] - (alpha * high_f[valid] + beta)

    cal_vals = delta[cal]
    med = float(np.median(cal_vals))
    mad = float(np.median(np.abs(cal_vals - med))) * 1.4826
    sigma = mad if mad > 1e-9 else max(float(cal_vals.std()), 1e-6)

    z_map = np.zeros(low_raw.shape, dtype=np.float64)
    z_map[valid] = (delta[valid] - med) / sigma

    fe_cu_z = np.where(valid, np.maximum(z_map, 0.0), 0.0)
    hg_pb_kedge_z = np.where(valid, np.maximum(-z_map, 0.0), 0.0)
    abs_z = np.where(valid, np.abs(z_map), 0.0)

    z_clip = max(float(z_clip_blind), 1e-3)
    fe_cu_u8 = np.rint(np.clip(fe_cu_z / z_clip, 0.0, 1.0) * 255.0).astype(np.uint8)
    hg_pb_u8 = np.rint(np.clip(hg_pb_kedge_z / z_clip, 0.0, 1.0) * 255.0).astype(np.uint8)
    abs_u8 = np.rint(np.clip(abs_z / z_clip, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Extract connected high-Z clusters on 2D or 3D grids
    clusters: list[dict[str, Any]] = []
    for polarity_label, z_field in (
        ("fe_cu_low_excess", fe_cu_z),
        ("hg_pb_kedge_high_excess", hg_pb_kedge_z),
    ):
        hot = valid & (z_field >= float(anomaly_z_thresh))
        if not hot.any():
            continue
        labeled, _n_comp = ndimage.label(hot)
        slices = ndimage.find_objects(labeled)
        for comp_id, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            comp_mask = labeled[slc] == comp_id
            area = int(comp_mask.sum())
            if area < int(min_cluster_px):
                continue
            vals = z_field[slc][comp_mask]
            coords = np.argwhere(comp_mask)
            origins = np.array([s.start for s in slc], dtype=np.float64)
            centroid = (coords.mean(axis=0) + origins).tolist()
            bbox = [[int(s.start), int(s.stop)] for s in slc]
            clusters.append(
                {
                    "polarity": polarity_label,
                    "area_px": area,
                    "peak_z": round(float(vals.max()), 4),
                    "mean_z": round(float(vals.mean()), 4),
                    "p95_z": round(float(np.percentile(vals, 95)), 4),
                    "centroid_idx": [round(float(c), 2) for c in centroid],
                    "bbox_idx": bbox,
                }
            )
    clusters.sort(key=lambda c: (c["peak_z"], c["area_px"]), reverse=True)

    valid_z = z_map[valid]
    metrics = {
        "valid_px": int(valid.sum()),
        "low_kev": float(low_kev),
        "high_kev": float(high_kev),
        "use_log_attenuation": bool(use_log_attenuation),
        "alpha": round(alpha, 6),
        "beta": round(beta, 6),
        "residual_median": round(med, 6),
        "residual_robust_sigma": round(sigma, 6),
        "z_clip_blind": round(z_clip, 4),
        "fe_cu_p99_z": round(float(np.percentile(fe_cu_z[valid], 99)), 4),
        "fe_cu_max_z": round(float(fe_cu_z[valid].max()), 4),
        "hg_pb_kedge_p99_z": round(float(np.percentile(hg_pb_kedge_z[valid], 99)), 4),
        "hg_pb_kedge_max_z": round(float(hg_pb_kedge_z[valid].max()), 4),
        "share_abs_z_ge_thresh": round(float((np.abs(valid_z) >= anomaly_z_thresh).mean()), 6),
        "num_clusters": len(clusters),
    }
    return {
        "alpha": alpha,
        "beta": beta,
        "delta_low_minus_high": delta.astype(np.float32),
        "z_map": z_map.astype(np.float32),
        "fe_cu_z": fe_cu_z.astype(np.float32),
        "hg_pb_kedge_z": hg_pb_kedge_z.astype(np.float32),
        "fe_cu_blind_u8": fe_cu_u8,
        "hg_pb_kedge_blind_u8": hg_pb_u8,
        "abs_z_blind_u8": abs_u8,
        "clusters": clusters,
        "metrics": metrics,
    }


def scan_macro_dual_energy_slabs(
    vol_74kev: cs.ChunkedVolume,
    vol_110kev: cs.ChunkedVolume,
    *,
    z_ranges: Sequence[tuple[int, int]] | None = None,
    slab_thickness: int = 128,
    xy_step: int = 2,
    max_shift_vox: int = 16,
    tissue_min_intensity: int = 15,
    anomaly_z_thresh: float = 4.0,
    min_cluster_vox: int = 16,
    top_k_hotspots: int = 25,
) -> dict[str, Any]:
    """Full-scroll ``74 keV`` (``20260310170716``) vs ``110 keV`` (``20260310173927``) Z-slab scan.

    Co-registers each slab via 3D phase correlation, computes robust dual-energy subtraction for
    both Fe/Cu (``74 > 110``) and Hg/Pb K-edge (``110 > 74``), separates inner core vs outer
    shell radial bands, and returns ranked 3D metallic/*rubrica* hotspots.
    """
    z_max = min(vol_74kev.spec.shape[0], vol_110kev.spec.shape[0])
    h_max = min(vol_74kev.spec.shape[1], vol_110kev.spec.shape[1])
    w_max = min(vol_74kev.spec.shape[2], vol_110kev.spec.shape[2])
    step = max(1, int(xy_step))

    if z_ranges is None:
        slabs = [
            (z0, min(z0 + int(slab_thickness), z_max))
            for z0 in range(0, z_max, int(slab_thickness))
            if min(z0 + int(slab_thickness), z_max) - z0 >= 8
        ]
    else:
        slabs = [(max(0, int(a)), min(z_max, int(b))) for a, b in z_ranges if int(b) > int(a)]

    slab_summaries: list[dict[str, Any]] = []
    all_hotspots: list[dict[str, Any]] = []

    for z0, z1 in slabs:
        box_74 = vol_74kev.read_box([z0, 0, 0], [z1, h_max, w_max])[:, ::step, ::step]
        box_110 = vol_110kev.read_box([z0, 0, 0], [z1, h_max, w_max])[:, ::step, ::step]

        tissue = (box_74 >= tissue_min_intensity) & (box_110 >= tissue_min_intensity)
        if int(tissue.sum()) < 256:
            slab_summaries.append({"z_range": [z0, z1], "skipped": True, "reason": "empty_slab"})
            continue

        align = estimate_3d_phase_shift(box_74, box_110, max_shift_vox=max_shift_vox)
        dz, dy, dx = align["shift_zyx"]
        aligned_110 = ndimage.shift(box_110.astype(np.float32), shift=(dz, dy, dx), order=1, mode="nearest")

        # Mask out shifted borders and air background
        sz, sy, sx = box_74.shape
        margin_z = math.ceil(abs(dz)) + 1
        margin_y = math.ceil(abs(dy)) + 1
        margin_x = math.ceil(abs(dx)) + 1
        in_mask = np.zeros_like(tissue, dtype=bool)
        if (sz - 2 * margin_z) > 0 and (sy - 2 * margin_y) > 0 and (sx - 2 * margin_x) > 0:
            in_mask[margin_z : sz - margin_z, margin_y : sy - margin_y, margin_x : sx - margin_x] = True
        else:
            in_mask[:] = True
        valid = in_mask & (box_74 >= tissue_min_intensity) & (aligned_110 >= tissue_min_intensity)
        if int(valid.sum()) < 128:
            slab_summaries.append({"z_range": [z0, z1], "skipped": True, "reason": "insufficient_overlap"})
            continue

        sub = compute_dual_energy_subtraction(
            box_74,
            aligned_110,
            valid,
            use_log_attenuation=True,
            anomaly_z_thresh=anomaly_z_thresh,
            min_cluster_px=min_cluster_vox,
            low_kev=74.0,
            high_kev=110.0,
        )

        # Estimate scroll cross-section centroid and radial zone (inner_core vs outer_skin)
        _, yy_t, xx_t = np.where(valid)
        cy_s, cx_s = float(yy_t.mean()), float(xx_t.mean())
        r_max = max(float(np.percentile(np.hypot(yy_t - cy_s, xx_t - cx_s), 98)), 1.0)

        slab_hot = []
        for cl in sub["clusters"][:top_k_hotspots]:
            cz_l, cy_l, cx_l = cl["centroid_idx"]
            r_frac = float(math.hypot(cy_l - cy_s, cx_l - cx_s) / r_max)
            zone = "inner_core" if r_frac <= 0.45 else ("mid_wraps" if r_frac <= 0.80 else "outer_skin")
            entry = {
                "polarity": cl["polarity"],
                "peak_z": cl["peak_z"],
                "mean_z": cl["mean_z"],
                "area_vox_ds": cl["area_px"],
                "xyz_45p5um": [
                    round(float(cx_l * step), 2),
                    round(float(cy_l * step), 2),
                    round(float(z0 + cz_l), 2),
                ],
                "radial_fraction": round(r_frac, 4),
                "zone": zone,
                "slab_z_range": [z0, z1],
            }
            slab_hot.append(entry)
            all_hotspots.append(entry)

        slab_summaries.append(
            {
                "z_range": [z0, z1],
                "skipped": False,
                "align_shift_zyx_ds": list(align["shift_zyx"]),
                "align_snr": align["snr"],
                "metrics": sub["metrics"],
                "top_clusters": slab_hot[:5],
            }
        )

    all_hotspots.sort(key=lambda h: (h["peak_z"], h["area_vox_ds"]), reverse=True)
    return {
        "sample_id": ALLOWED_SAMPLE_ID,
        "low_volume": "20260310170716",
        "high_volume": "20260310173927",
        "pixel_um": PARIS4_VOLUMES["20260310170716"].pixel_um,
        "xy_step": step,
        "num_slabs": len(slab_summaries),
        "slabs": slab_summaries,
        "top_hotspots": all_hotspots[: int(top_k_hotspots)],
    }


def render_dual_energy_surface_chunk(
    mesh_2p4um: tifxyz.Tifxyz,
    vol_78kev: cs.ChunkedVolume,
    vol_137kev: cs.ChunkedVolume,
    *,
    transform_78_to_137: VolumeTransform3D | None = None,
    node_bounds: tuple[int, int, int, int] | None = None,
    offsets: Sequence[float] = (-2.0, -1.0, 0.0, 1.0, 2.0),
    step: int = 1,
    normal_convention: str = "row_cross_col",
    pixel_convention: str = "center",
    normal_sign: int = 1,
    refine_2d_flow: bool = True,
    flow_block_px: int = 128,
    flow_max_shift_px: int = 10,
    calibrate_mask: np.ndarray | None = None,
    use_log_attenuation: bool = True,
    z_clip_blind: float = 6.0,
    anomaly_z_thresh: float = 3.5,
    min_cluster_px: int = 16,
    device: Any = None,
) -> dict[str, Any]:
    """Sample a ``20260411134726`` (78 keV) vs ``20260323153942`` (137 keV) surface pair.

    Transforms the chunk sub-mesh through ``inv(T_137_to_DLS) @ T_78_to_DLS`` into 137 keV voxel
    space, samples matched ``offsets`` stacks on both volumes, applies local 2D phase-flow
    refinement (removing any residual sub-voxel drift from the composed DLS bridge), and runs
    dual-energy K-edge subtraction for both Fe/Cu and Hg/Pb signatures.
    """
    tf = (
        transform_78_to_137
        if transform_78_to_137 is not None
        else get_paris4_transform("20260411134726", "20260323153942")
    )
    sub_78 = transform_tifxyz_submesh(mesh_2p4um, None, node_bounds=node_bounds)
    sub_137 = transform_tifxyz_submesh(
        mesh_2p4um, tf, node_bounds=node_bounds, target_stride=sub_78.stride
    )

    ph, pw = _max_render_shape(sub_78, pixel_convention)
    if ph < 2 or pw < 2:
        raise ValueError(f"Sub-mesh render shape too small: {(ph, pw)}")

    patch_78 = tifxyz.pixel_surface(
        sub_78,
        (0, ph),
        (0, pw),
        normal_convention=normal_convention,
        pixel_convention=pixel_convention,
        normal_sign=normal_sign,
        step=int(step),
    )
    patch_137 = tifxyz.pixel_surface(
        sub_137,
        (0, ph),
        (0, pw),
        normal_convention=normal_convention,
        pixel_convention=pixel_convention,
        normal_sign=normal_sign,
        step=int(step),
    )

    # Align normal sign in 137 keV with transformed 78 keV normals so offsets share orientation
    n_expected = tf.apply_normals(patch_78.normals)
    dots = np.sum(patch_137.normals * n_expected, axis=0)
    valid_both = patch_78.valid & patch_137.valid
    n137 = patch_137.normals
    if valid_both.any() and float(np.median(dots[valid_both])) < 0.0:
        n137 = -n137

    margin = float(max(abs(float(o)) for o in offsets)) + 2.0
    valid_both = (
        valid_both
        & _in_volume_bounds_mask(patch_78.points, vol_78kev.spec.shape, margin=margin)
        & _in_volume_bounds_mask(patch_137.points, vol_137kev.spec.shape, margin=margin)
    )

    stack_78 = cs.sample_layers(
        vol_78kev, patch_78.points, patch_78.normals, valid_both, offsets, device=device
    )
    stack_137 = cs.sample_layers(
        vol_137kev, patch_137.points, n137, valid_both, offsets, device=device
    )

    # Mean across the narrow surface slab suppresses single-slice CT noise before alignment/diff
    img_78 = stack_78.astype(np.float32).mean(axis=0)
    img_137 = stack_137.astype(np.float32).mean(axis=0)
    valid_nonzero = valid_both & (img_78 > 1.0) & (img_137 > 1.0)

    flow_info: dict[str, Any] | None = None
    if refine_2d_flow and int(valid_nonzero.sum()) >= 64:
        flow_info = estimate_2d_local_flow_alignment(
            img_78,
            img_137,
            valid_nonzero,
            block_px=flow_block_px,
            max_shift_px=flow_max_shift_px,
        )
        img_137_aligned = flow_info["warped_mov"]
        valid_final = flow_info["valid_aligned"] & (img_137_aligned > 1.0)
    else:
        img_137_aligned = img_137
        valid_final = valid_nonzero

    sub_res = compute_dual_energy_subtraction(
        img_78,
        img_137_aligned,
        valid_final,
        calibrate_mask=calibrate_mask,
        use_log_attenuation=use_log_attenuation,
        z_clip_blind=z_clip_blind,
        anomaly_z_thresh=anomaly_z_thresh,
        min_cluster_px=min_cluster_px,
        low_kev=78.0,
        high_kev=137.0,
    )

    eff_pixel_um = PARIS4_VOLUMES["20260411134726"].pixel_um * float(step)
    return {
        "stack_78kev": stack_78,
        "stack_137kev": stack_137,
        "mean_78kev": img_78,
        "mean_137kev_aligned": img_137_aligned,
        "valid_mask": valid_final,
        "subtraction": sub_res,
        "flow_alignment": (
            {k: v for k, v in flow_info.items() if k not in ("warped_mov", "valid_aligned", "dy_full", "dx_full")}
            if flow_info is not None
            else None
        ),
        "transform": tf.metadata(),
        "pixel_um": round(eff_pixel_um, 6),
        "one_cm_px": round(10_000.0 / eff_pixel_um, 2),
        "shape_hw": [int(img_78.shape[0]), int(img_78.shape[1])],
    }


# ------------------------------------------------------------------------------------------
# Part (b): Native Level-0 1.129 um Surface Micro-Topography + Recto / Flipped-Normal Verso
# ------------------------------------------------------------------------------------------


def _normalized_gaussian(field: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Mask-aware normalized Gaussian smoothing (zero edge-halo artifacts at mesh boundaries)."""
    m = np.asarray(mask, dtype=np.float64)
    if float(sigma) <= 0.0:
        return np.where(m > 0.5, field, 0.0)
    num = ndimage.gaussian_filter(np.where(m > 0.5, field, 0.0), sigma=float(sigma), mode="constant", cval=0.0)
    den = ndimage.gaussian_filter(m, sigma=float(sigma), mode="constant", cval=0.0)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)


def pyramid_level_transform(volume_id: str, zarr_level: int) -> VolumeTransform3D:
    """Exact OME-Zarr ``2^L x 2^L x 2^L`` box-mean voxel-center mapping from Level-0 to Level-L.

    For a recursive ``2x2x2`` box-mean pyramid, Level-``L`` voxel ``k_L`` averages Level-0 voxels
    ``[s*k_L .. s*k_L + s - 1]`` (``s = 2**L``), centered at ``p_0 = s*k_L + 0.5*(s - 1)``.
    Inverting gives ``p_L = (p_0 + 0.5) / s - 0.5 = (1/s) * p_0 + 0.5 * (1/s - 1)``.
    Verified live against S3 ``20260411134726`` (L=1,2) and ``20260608103018`` (L=1) to ``r >= 0.99995``.
    """
    validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=volume_id)
    lvl = PARIS4_VOLUMES[volume_id].validate_level(zarr_level)
    if lvl == 0:
        return VolumeTransform3D(
            source_volume=volume_id,
            target_volume=volume_id,
            affine=Affine3D.identity(),
        )
    inv_s = 1.0 / float(1 << lvl)
    shift = 0.5 * (inv_s - 1.0)
    mat = np.array(
        [
            [inv_s, 0.0, 0.0, shift],
            [0.0, inv_s, 0.0, shift],
            [0.0, 0.0, inv_s, shift],
        ],
        dtype=np.float64,
    )
    return VolumeTransform3D(
        source_volume=volume_id,
        target_volume=volume_id,
        affine=Affine3D(mat),
    )


def sample_native_surface_chunk(
    mesh: tifxyz.Tifxyz,
    volume: cs.ChunkedVolume,
    *,
    target_volume_id: str = "20260608103018",
    mesh_volume_id: str = "20260411134726",
    zarr_level: int = 0,
    transform_to_target: VolumeTransform3D | None = None,
    node_bounds: tuple[int, int, int, int] | None = None,
    side: str = "recto",
    z_half_layers: int = 20,
    layer_step: float = 1.0,
    step: int = 1,
    normal_convention: str = "row_cross_col",
    pixel_convention: str = "center",
    base_normal_sign: int = 1,
    device: Any = None,
) -> dict[str, Any]:
    """Sample a native ``PHercParis4`` surface stack (``2.400 um`` or ``1.129 um``) on recto or verso.

    - Strictly enforces ``PHercParis4``-only volume isolation on both ``mesh_volume_id`` and
      ``target_volume_id``.
    - When ``mesh_volume_id == target_volume_id`` (e.g., ``20260411134726`` native ``2.400 um``
      meshes on ``20260411134726``), performs ZERO cross-volume affine/TPS warping.
    - When ``zarr_level > 0``, maps Level-0 target coordinates into the OME-Zarr ``2^L`` box-mean
      pyramid level via ``pyramid_level_transform`` (preserving exact voxel-center alignment and
      applying any TPS deformation strictly in Level-0 space BEFORE scaling).
    - ``side="recto"`` samples along ``+base_normal_sign * normal``; ``side="verso"`` flips the
      normal (``-base_normal_sign * normal``) so layer ordering views the back face symmetrically.
    """
    validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=mesh_volume_id)
    validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=target_volume_id)
    spec = PARIS4_VOLUMES[target_volume_id]
    lvl = spec.validate_level(zarr_level)

    side_clean = str(side).strip().lower()
    if side_clean not in ("recto", "verso"):
        raise ValueError(f"side must be 'recto' or 'verso', got {side!r}")
    if base_normal_sign not in (1, -1):
        raise ValueError(f"base_normal_sign must be +1 or -1, got {base_normal_sign!r}")
    if float(layer_step) <= 0.0:
        raise ValueError(f"layer_step must be positive, got {layer_step!r}")
    if int(step) < 1:
        raise ValueError(f"step must be >= 1, got {step!r}")

    tf: VolumeTransform3D | None = None
    if mesh_volume_id != target_volume_id:
        tf = (
            transform_to_target
            if transform_to_target is not None
            else get_paris4_transform(mesh_volume_id, target_volume_id)
        )
    sub_l0 = transform_tifxyz_submesh(mesh, tf, node_bounds=node_bounds)
    if lvl > 0:
        lvl_tf = pyramid_level_transform(target_volume_id, lvl)
        sub_tgt = transform_tifxyz_submesh(sub_l0, lvl_tf, node_bounds=None)
    else:
        sub_tgt = sub_l0

    ph, pw = _max_render_shape(sub_tgt, pixel_convention)
    if ph < 2 or pw < 2:
        raise ValueError(
            f"Sub-mesh render shape too small in {target_volume_id} L={lvl} space: {(ph, pw)}"
        )

    eff_sign = int(base_normal_sign) if side_clean == "recto" else -int(base_normal_sign)
    patch = tifxyz.pixel_surface(
        sub_tgt,
        (0, ph),
        (0, pw),
        normal_convention=normal_convention,
        pixel_convention=pixel_convention,
        normal_sign=eff_sign,
        step=int(step),
    )

    h_layers = max(1, int(z_half_layers))
    l_step = float(layer_step)
    offsets = [round(k * l_step, 6) for k in range(-h_layers, h_layers + 1)]
    margin = float(max(abs(o) for o in offsets)) + 2.0
    valid = patch.valid & _in_volume_bounds_mask(patch.points, volume.spec.shape, margin=margin)

    stack = cs.sample_layers(
        volume, patch.points, patch.normals, valid, offsets, device=device
    )

    layer_voxel_um = spec.pixel_um_at_level(lvl)
    eff_pixel_um = layer_voxel_um * float(step)
    return {
        "stack": stack,
        "valid": valid,
        "offsets": offsets,
        "side": side_clean,
        "normal_sign": eff_sign,
        "volume_id": target_volume_id,
        "zarr_level": lvl,
        "layer_voxel_um": round(layer_voxel_um, 6),
        "pixel_um": round(eff_pixel_um, 6),
        "one_cm_px": round(10_000.0 / eff_pixel_um, 2),
        "shape_hw": [int(valid.shape[0]), int(valid.shape[1])],
        "points": patch.points,
        "normals": patch.normals,
        "transform": tf.metadata() if tf is not None else None,
    }


def sample_native_1p1um_surface_chunk(
    mesh: tifxyz.Tifxyz,
    vol_1p1um: cs.ChunkedVolume,
    *,
    mesh_volume_id: str = "20260411134726",
    transform_to_1p1um: VolumeTransform3D | None = None,
    zarr_level: int = 0,
    node_bounds: tuple[int, int, int, int] | None = None,
    side: str = "recto",
    z_half_layers: int = 20,
    layer_step: float = 1.0,
    step: int = 1,
    normal_convention: str = "row_cross_col",
    pixel_convention: str = "center",
    base_normal_sign: int = 1,
    device: Any = None,
) -> dict[str, Any]:
    """Sample a native ``1.129 um`` (``20260608103018``) stack on recto or flipped verso."""
    out = sample_native_surface_chunk(
        mesh,
        vol_1p1um,
        target_volume_id="20260608103018",
        mesh_volume_id=mesh_volume_id,
        zarr_level=zarr_level,
        transform_to_target=transform_to_1p1um,
        node_bounds=node_bounds,
        side=side,
        z_half_layers=z_half_layers,
        layer_step=layer_step,
        step=step,
        normal_convention=normal_convention,
        pixel_convention=pixel_convention,
        base_normal_sign=base_normal_sign,
        device=device,
    )
    out["points_1p1um"] = out["points"]
    out["normals_1p1um"] = out["normals"]
    return out


def compute_microtopography_maps(
    stack_u8: np.ndarray,
    valid_mask: np.ndarray,
    *,
    offsets: Sequence[float] | None = None,
    calibrate_mask: np.ndarray | None = None,
    z_smooth_sigma: float = 1.0,
    detrend_sigma_px: float = 18.0,
    roughness_sigma_px: float = 4.0,
    z_clip_blind: float = 5.0,
    surface_edge_mode: str = "front_face",
) -> dict[str, Any]:
    """Compute neural-free surface micro-topography, roughness, curvature & raw surface maps.

    Exploits *Angelotti et al. (Sci. Rep. 2026)* surface micro-topography independently of bulk
    attenuation, plus Roth & Nowak (``PHerc. 172``) narrow-band surface layer rendering:
    - ``surface_edge_mode="front_face"`` tracks the positive-side papyrus-to-air boundary
      (maximum negative Z-gradient ``-dI/dz`` on the ``+normal`` side of the sheet center) so
      recto micro-relief and verso micro-relief are decoupled cleanly even when the two faces sit
      on opposite sides of the same papyrus sheet!
    - ``surface_edge_mode="peak"`` tracks the maximum CT intensity ridge along Z.

    Outputs strictly separate **blind-ready linear grayscale maps** (fixed global scale, zero
    per-panel stretching) from optional **diagnostic stretched** raw layers.
    """
    stack = np.asarray(stack_u8, dtype=np.float32)
    if stack.ndim != 3:
        raise ValueError(f"Expected [L, H, W] stack, got {stack.shape}")
    n_layers, h, w = stack.shape
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.shape != (h, w):
        raise ValueError(f"valid_mask shape {valid.shape} != {(h, w)}")
    if n_layers < 5:
        raise ValueError(f"Micro-topography requires at least 5 Z layers, got {n_layers}")

    offs = (
        np.asarray(list(offsets), dtype=np.float64)
        if offsets is not None
        else np.arange(-(n_layers // 2), n_layers - (n_layers // 2), dtype=np.float64)
    )
    if offs.size != n_layers:
        raise ValueError(f"offsets length {offs.size} != stack layers {n_layers}")

    cal = valid if calibrate_mask is None else (valid & np.asarray(calibrate_mask, dtype=bool))
    if not cal.any():
        cal = valid

    if not valid.any():
        zf = np.zeros((h, w), dtype=np.float32)
        zu = np.zeros((h, w), dtype=np.uint8)
        return {
            "height_vox": zf,
            "micro_relief_vox": zf,
            "roughness_vox": zf,
            "curvature": zf,
            "surface_dipole": zf,
            "topo_anomaly_z": zf,
            "topo_blind_u8": zu,
            "relief_blind_u8": zu,
            "roughness_blind_u8": zu,
            "raw_surface_linear_u8": zu,
            "raw_surface_diagnostic_stretched_u8": zu,
            "metrics": {"valid_px": 0, "edge_clip_share": 0.0, "edge_clip_warning": False},
        }

    # 1. Smooth slightly along Z and extract sub-voxel front-face or peak heightmap z*(y, x)
    if float(z_smooth_sigma) > 0.0:
        sm_z = ndimage.gaussian_filter1d(stack, sigma=float(z_smooth_sigma), axis=0, mode="nearest")
    else:
        sm_z = stack

    if surface_edge_mode == "front_face":
        # Negative Z-gradient (-dI/dz) peaks at the papyrus -> air boundary along +normal.
        # Restrict search to idx >= k_peak so the front (+normal) face is strictly isolated from
        # the opposite (-normal) face even when the mesh drifts several voxels from sheet center.
        grad_z = np.gradient(sm_z, axis=0)
        k_peak = np.argmax(sm_z, axis=0)
        layer_idx = np.arange(n_layers, dtype=np.int64)[:, None, None]
        response = -grad_z
        front_score = np.where(layer_idx >= k_peak[None, :, :], response, -np.inf)
        k_idx = np.argmax(front_score, axis=0)
    elif surface_edge_mode == "peak":
        k_idx = np.argmax(sm_z, axis=0)
        response = sm_z
    else:
        raise ValueError(f"surface_edge_mode must be 'front_face' or 'peak', got {surface_edge_mode!r}")

    # Vectorized 3-point parabolic sub-voxel refinement along Z
    yy, xx = np.indices((h, w))
    k_clamped = np.clip(k_idx, 1, n_layers - 2)
    v_m = response[k_clamped - 1, yy, xx].astype(np.float64)
    v_0 = response[k_clamped, yy, xx].astype(np.float64)
    v_p = response[k_clamped + 1, yy, xx].astype(np.float64)
    denom = v_m - 2.0 * v_0 + v_p
    sub_delta = np.where(
        (k_idx > 0) & (k_idx < n_layers - 1) & (np.abs(denom) > 1e-6),
        np.clip(0.5 * (v_m - v_p) / np.where(np.abs(denom) > 1e-6, denom, 1.0), -0.5, 0.5),
        0.0,
    )
    dz_step = float(np.median(np.diff(offs)))
    height_vox = np.where(valid, offs[k_idx] + sub_delta * dz_step, 0.0)

    # 2. Mask-aware detrending -> local micro-relief, surface-normal roughness, & curvature energy
    trend = _normalized_gaussian(height_vox, valid, sigma=float(detrend_sigma_px))
    micro_relief = np.where(valid, height_vox - trend, 0.0)

    # Local roughness = local RMS deviation of micro_relief (mask-aware normalized convolution)
    r_mean = _normalized_gaussian(micro_relief, valid, sigma=float(roughness_sigma_px))
    r_sq = _normalized_gaussian(micro_relief * micro_relief, valid, sigma=float(roughness_sigma_px))
    roughness = np.where(valid, np.sqrt(np.maximum(r_sq - r_mean * r_mean, 0.0)), 0.0)

    # Local curvature energy = |Laplacian(smoothed micro_relief)|
    relief_sm = _normalized_gaussian(micro_relief, valid, sigma=1.2)
    lap = ndimage.laplace(relief_sm, mode="nearest")
    # Erode 2 px from invalid boundary so boundary steps do not spike Laplacian
    interior = ndimage.binary_erosion(valid, iterations=2) if min(h, w) > 6 else valid
    curvature = np.where(interior, np.abs(lap), 0.0)

    # 3. Surface-vs-core CT intensity dipole (front surface layer vs interior sheet core)
    # Sample raw surface band around k_idx (k-1..k+1) and interior core band (k-4..k-2)
    k_surf = np.clip(k_idx, 1, n_layers - 2)
    surf_band = (
        stack[k_surf - 1, yy, xx] + stack[k_surf, yy, xx] + stack[k_surf + 1, yy, xx]
    ) / 3.0
    k_core = np.clip(k_idx - 3, 1, n_layers - 2)
    core_band = (
        stack[k_core - 1, yy, xx] + stack[k_core, yy, xx] + stack[k_core + 1, yy, xx]
    ) / 3.0
    raw_dipole = np.where(valid, surf_band - core_band, 0.0)
    dipole_trend = _normalized_gaussian(raw_dipole, valid, sigma=float(detrend_sigma_px))
    surface_dipole = np.where(valid, raw_dipole - dipole_trend, 0.0)

    # 4. Robust calibration of physical channels against blank intercolumnium (or valid region)
    def _robust_z(field: np.ndarray, m_ref: np.ndarray, m_out: np.ndarray) -> np.ndarray:
        vals = field[m_ref]
        if vals.size < 8:
            return np.zeros_like(field, dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        sig = mad if mad > 1e-6 else max(float(vals.std()), 1e-6)
        return np.where(m_out, (field - med) / sig, 0.0)

    cal_int = (cal & interior) if (cal & interior).any() else cal
    z_relief = _robust_z(np.abs(micro_relief), cal, valid)
    z_rough = _robust_z(roughness, cal, valid)
    z_curv = _robust_z(curvature, cal_int, valid)
    z_dip = _robust_z(np.abs(surface_dipole), cal, valid)

    # Positive-tail physical topography score (independent of bulk attenuation threshold)
    topo_z = np.where(
        valid,
        0.35 * np.maximum(z_relief, 0.0)
        + 0.35 * np.maximum(z_rough, 0.0)
        + 0.20 * np.maximum(z_curv, 0.0)
        + 0.10 * np.maximum(z_dip, 0.0),
        0.0,
    )

    # 5. Blind-ready fixed-scale linear uint8 maps (zero per-panel stretching!)
    z_clip = max(float(z_clip_blind), 1e-3)
    topo_blind_u8 = np.rint(np.clip(topo_z / z_clip, 0.0, 1.0) * 255.0).astype(np.uint8)
    relief_blind_u8 = np.rint(
        np.clip((micro_relief + 3.0) / 6.0, 0.0, 1.0) * 255.0 * valid.astype(np.float64)
    ).astype(np.uint8)
    rough_blind_u8 = np.rint(np.clip(np.maximum(z_rough, 0.0) / z_clip, 0.0, 1.0) * 255.0).astype(np.uint8)
    raw_surface_linear_u8 = np.where(valid, np.rint(np.clip(surf_band, 0.0, 255.0)), 0).astype(np.uint8)

    # Diagnostic-only high-contrast stretched raw surface layer (Roth & Nowak PHerc. 172 method)
    v_surf = surf_band[valid]
    p2, p98 = (float(np.percentile(v_surf, 2)), float(np.percentile(v_surf, 98))) if v_surf.size > 0 else (0.0, 255.0)
    span = max(p98 - p2, 1.0)
    raw_diag_stretched_u8 = np.where(
        valid, np.rint(np.clip((surf_band - p2) / span, 0.0, 1.0) * 255.0), 0
    ).astype(np.uint8)

    edge_clip_share = float(((k_idx == 0) | (k_idx == n_layers - 1))[valid].mean())
    metrics = {
        "valid_px": int(valid.sum()),
        "surface_edge_mode": surface_edge_mode,
        "height_median_vox": round(float(np.median(height_vox[valid])), 4),
        "edge_clip_share": round(edge_clip_share, 6),
        "edge_clip_warning": bool(edge_clip_share > 0.05),
        "relief_std_vox": round(float(micro_relief[valid].std()), 4),
        "roughness_median_vox": round(float(np.median(roughness[valid])), 4),
        "roughness_p95_vox": round(float(np.percentile(roughness[valid], 95)), 4),
        "curvature_p95": round(float(np.percentile(curvature[valid], 95)), 4),
        "topo_z_p95": round(float(np.percentile(topo_z[valid], 95)), 4),
        "topo_z_p99": round(float(np.percentile(topo_z[valid], 99)), 4),
        "topo_z_max": round(float(topo_z[valid].max()), 4),
        "z_clip_blind": round(z_clip, 4),
    }
    return {
        "height_vox": height_vox.astype(np.float32),
        "micro_relief_vox": micro_relief.astype(np.float32),
        "roughness_vox": roughness.astype(np.float32),
        "curvature": curvature.astype(np.float32),
        "surface_dipole": surface_dipole.astype(np.float32),
        "topo_anomaly_z": topo_z.astype(np.float32),
        "topo_blind_u8": topo_blind_u8,
        "relief_blind_u8": relief_blind_u8,
        "roughness_blind_u8": rough_blind_u8,
        "raw_surface_linear_u8": raw_surface_linear_u8,
        "raw_surface_diagnostic_stretched_u8": raw_diag_stretched_u8,
        "metrics": metrics,
    }


# ------------------------------------------------------------------------------------------
# Positive/negative control calibration & blind-ready prize-compliant provenance export
# ------------------------------------------------------------------------------------------


def _roc_auc_binary(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float | None:
    """Exact Mann-Whitney U ROC-AUC in pure NumPy (returns None if either side is empty)."""
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return None
    # Subsample deterministically if gigantic to stay < 10 ms
    if pos.size > 50_000:
        pos = pos[:: max(1, pos.size // 50_000)]
    if neg.size > 50_000:
        neg = neg[:: max(1, neg.size // 50_000)]
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    n = combined.size
    ranks = np.empty(n, dtype=np.float64)
    # Average ranks for ties
    idx = 0
    while idx < n:
        j = idx + 1
        while j < n and sorted_vals[j] == sorted_vals[idx]:
            j += 1
        avg_rank = 0.5 * (idx + 1 + j)
        ranks[order[idx:j]] = avg_rank
        idx = j
    n_pos = pos.size
    n_neg = neg.size
    u_stat = float(ranks[:n_pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


class StreamingScoreAccumulator:
    """O(1)-RAM exact moment tracker (Chan parallel update) + unbiased seeded Algorithm-R reservoir.

    Computes **exact** ``count``, ``mean``, and population ``std`` over all untruncated finite
    pixels ever added (zero approximation regardless of chunk count), while retaining at most
    ``max_samples`` ``float32`` values (default ``65,536`` = ``256 KiB``) via uniform Algorithm-R
    reservoir sampling with a fixed deterministic seed (zero early-chunk bias, ``< 1 MiB``
    peak temporary working memory even on multi-million-pixel chunks).
    """

    def __init__(self, max_samples: int = 65_536, *, seed: int = 20261130) -> None:
        if isinstance(max_samples, bool) or not isinstance(max_samples, (int, np.integer)):
            raise TypeError(f"max_samples must be an integer, got {type(max_samples).__name__}")
        if int(max_samples) < 1:
            raise ValueError(f"max_samples must be >= 1, got {max_samples}")
        self.max_samples: int = int(max_samples)
        self._buf: np.ndarray = np.empty(self.max_samples, dtype=np.float32)
        self._filled: int = 0
        self.count: int = 0
        self._mean: float = 0.0
        self._m2: float = 0.0
        self._rng: np.random.Generator = np.random.default_rng(int(seed))

    def add(self, values: np.ndarray) -> None:
        """Ingest one chunk of scores in bounded ``<= 65,536`` sub-batches."""
        arr = np.asarray(values).ravel()
        if arr.size == 0:
            return
        k = self.max_samples
        batch_len = 65_536
        for start in range(0, int(arr.size), batch_len):
            chunk_f64 = np.asarray(arr[start : start + batch_len], dtype=np.float64)
            finite_f64 = chunk_f64[np.isfinite(chunk_f64)]
            m = int(finite_f64.size)
            if m == 0:
                continue

            # 1. Exact Chan, Golub & LeVeque (1979) parallel moment update over all finite pixels
            n_a = self.count
            mean_b = float(finite_f64.mean())
            diff_b = finite_f64 - mean_b
            m2_b = float(np.dot(diff_b, diff_b))
            if n_a == 0:
                self.count = m
                self._mean = mean_b
                self._m2 = m2_b
            else:
                n_tot = n_a + m
                delta = mean_b - self._mean
                self._mean += delta * (m / n_tot)
                self._m2 += m2_b + delta * delta * (n_a * m / n_tot)
                self.count = n_tot

            # 2. Exact vectorized Algorithm-R reservoir update (bit-identical to sequential loop)
            finite_f32 = finite_f64.astype(np.float32)
            stream_start = n_a
            rem_start = 0
            if self._filled < k:
                take = min(k - self._filled, m)
                self._buf[self._filled : self._filled + take] = finite_f32[:take]
                self._filled += take
                stream_start += take
                rem_start = take

            rem_m = m - rem_start
            if rem_m > 0:
                rem = finite_f32[rem_start:]
                t = np.arange(stream_start, stream_start + rem_m, dtype=np.int64)
                j = (self._rng.random(rem_m) * (t + 1)).astype(np.int64)
                keep = j < k
                if keep.any():
                    self._buf[j[keep]] = rem[keep]

    @property
    def mean(self) -> float:
        return self._mean if self.count > 0 else 0.0

    @property
    def std(self) -> float:
        if self.count <= 0:
            return 0.0
        return math.sqrt(max(self._m2 / self.count, 0.0))

    @property
    def sample_count(self) -> int:
        return self._filled

    def sample(self) -> np.ndarray:
        return self._buf[: self._filled].copy()

    def __bool__(self) -> bool:
        return self.count > 0


def calibrate_streaming_controls(
    positive_acc: StreamingScoreAccumulator,
    blank_acc: StreamingScoreAccumulator,
    *,
    target_acc: StreamingScoreAccumulator | None = None,
    min_cohens_d: float = 0.5,
) -> dict[str, Any]:
    """Compute control calibration in O(1) RAM using exact Chan moments + unbiased reservoirs.

    Preserves the exact output schema of ``calibrate_against_controls`` (with exact ``n``,
    ``mean``, and ``cohens_d`` over all untruncated valid pixels, plus unbiased reservoir
    quantiles & ROC-AUC) and records ``reservoir_samples`` for auditability.
    """
    n_pos = int(positive_acc.count)
    n_neg = int(blank_acc.count)
    warnings_list: list[str] = []
    if n_pos < 32:
        warnings_list.append(f"low_positive_support: n={n_pos}")
    if n_neg < 32:
        warnings_list.append(f"low_blank_support: n={n_neg}")

    pos_mean = positive_acc.mean
    neg_mean = blank_acc.mean
    pos_std = positive_acc.std
    neg_std = blank_acc.std
    pooled = math.sqrt(0.5 * (pos_std * pos_std + neg_std * neg_std))
    cohens_d = (pos_mean - neg_mean) / pooled if pooled > 1e-9 else 0.0

    pos_samp = positive_acc.sample().astype(np.float64)
    neg_samp = blank_acc.sample().astype(np.float64)
    auc = _roc_auc_binary(pos_samp, neg_samp)

    pos_p95 = float(np.percentile(pos_samp, 95)) if pos_samp.size else 0.0
    neg_p95 = float(np.percentile(neg_samp, 95)) if neg_samp.size else 0.0
    p95_ratio = pos_p95 / max(neg_p95, 1e-6) if (pos_samp.size and neg_samp.size) else 0.0
    share_above_blank_p95 = (
        float((pos_samp > neg_p95).mean()) if (pos_samp.size and neg_samp.size) else 0.0
    )

    out: dict[str, Any] = {
        "n_positive": n_pos,
        "n_blank": n_neg,
        "positive_mean": round(pos_mean, 6),
        "blank_mean": round(neg_mean, 6),
        "positive_p95": round(pos_p95, 6),
        "blank_p95": round(neg_p95, 6),
        "p95_ratio": round(float(p95_ratio), 4),
        "share_above_blank_p95": round(share_above_blank_p95, 6),
        "cohens_d": round(float(cohens_d), 4),
        "roc_auc": round(float(auc), 6) if auc is not None else None,
        "calibrated_pass": bool(cohens_d >= float(min_cohens_d) and (auc is not None and auc >= 0.65)),
        "support_warnings": warnings_list,
        "reservoir_samples": {
            "positive": int(positive_acc.sample_count),
            "blank": int(blank_acc.sample_count),
        },
    }
    if target_acc is not None:
        tgt_samp = target_acc.sample().astype(np.float64)
        tgt_p95 = float(np.percentile(tgt_samp, 95)) if tgt_samp.size else 0.0
        tgt_p99 = float(np.percentile(tgt_samp, 99)) if tgt_samp.size else 0.0
        out["target"] = {
            "n_target": int(target_acc.count),
            "target_mean": round(target_acc.mean, 6) if target_acc.count else 0.0,
            "target_p95": round(tgt_p95, 6),
            "target_p99": round(tgt_p99, 6),
            "target_vs_blank_auc": (
                round(float(_roc_auc_binary(tgt_samp, neg_samp) or 0.0), 6)
                if tgt_samp.size and neg_samp.size
                else None
            ),
            "target_above_blank_p95_share": (
                round(float((tgt_samp > neg_p95).mean()), 6) if tgt_samp.size else 0.0
            ),
        }
        out["reservoir_samples"]["target"] = int(target_acc.sample_count)
    return out


def calibrate_against_controls(
    positive_scores: np.ndarray,
    blank_scores: np.ndarray,
    *,
    target_scores: np.ndarray | None = None,
    min_cohens_d: float = 0.5,
) -> dict[str, Any]:
    """Quantify separation between ``col. -1``/``col. -2`` positive control and blank intercolumnium.

    Always prints exact un-censored metrics (never hides behind sample-count floors) and emits
    explicit warnings when support is small or separation is weak.
    """
    pos = np.asarray(positive_scores, dtype=np.float64).ravel()
    neg = np.asarray(blank_scores, dtype=np.float64).ravel()
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    warnings_list: list[str] = []
    if pos.size < 32:
        warnings_list.append(f"low_positive_support: n={pos.size}")
    if neg.size < 32:
        warnings_list.append(f"low_blank_support: n={neg.size}")

    pos_mean = float(pos.mean()) if pos.size else 0.0
    neg_mean = float(neg.mean()) if neg.size else 0.0
    pos_std = float(pos.std()) if pos.size else 0.0
    neg_std = float(neg.std()) if neg.size else 0.0
    pooled = math.sqrt(0.5 * (pos_std * pos_std + neg_std * neg_std))
    cohens_d = (pos_mean - neg_mean) / pooled if pooled > 1e-9 else 0.0
    auc = _roc_auc_binary(pos, neg)

    pos_p95 = float(np.percentile(pos, 95)) if pos.size else 0.0
    neg_p95 = float(np.percentile(neg, 95)) if neg.size else 0.0
    p95_ratio = pos_p95 / max(neg_p95, 1e-6) if (pos.size and neg.size) else 0.0
    share_above_blank_p95 = float((pos > neg_p95).mean()) if (pos.size and neg.size) else 0.0

    out: dict[str, Any] = {
        "n_positive": int(pos.size),
        "n_blank": int(neg.size),
        "positive_mean": round(pos_mean, 6),
        "blank_mean": round(neg_mean, 6),
        "positive_p95": round(pos_p95, 6),
        "blank_p95": round(neg_p95, 6),
        "p95_ratio": round(float(p95_ratio), 4),
        "share_above_blank_p95": round(share_above_blank_p95, 6),
        "cohens_d": round(float(cohens_d), 4),
        "roc_auc": round(float(auc), 6) if auc is not None else None,
        "calibrated_pass": bool(cohens_d >= float(min_cohens_d) and (auc is not None and auc >= 0.65)),
        "support_warnings": warnings_list,
    }
    if target_scores is not None:
        tgt = np.asarray(target_scores, dtype=np.float64).ravel()
        tgt = tgt[np.isfinite(tgt)]
        tgt_p95 = float(np.percentile(tgt, 95)) if tgt.size else 0.0
        tgt_p99 = float(np.percentile(tgt, 99)) if tgt.size else 0.0
        out["target"] = {
            "n_target": int(tgt.size),
            "target_mean": round(float(tgt.mean()), 6) if tgt.size else 0.0,
            "target_p95": round(tgt_p95, 6),
            "target_p99": round(tgt_p99, 6),
            "target_vs_blank_auc": round(float(_roc_auc_binary(tgt, neg) or 0.0), 6) if tgt.size and neg.size else None,
            "target_above_blank_p95_share": round(float((tgt > neg_p95).mean()), 6) if tgt.size else 0.0,
        }
    return out


def export_blind_linear_map(
    image_u8: np.ndarray,
    out_dir: Path,
    *,
    mesh_name: str,
    channel: str,
    pixel_um: float,
    volume_ids: Sequence[str],
    side: str = "recto",
    write_tiff: bool = True,
) -> dict[str, Any]:
    """Export a blind-ready uniform linear grayscale PNG (and optional TIFF) with 1 cm metadata.

    Enforces PHercParis4 Title Prize rules:
    - File named directly after source ``tifxyz`` mesh (no arbitrary renaming)
    - Uniform linear uint8 grayscale (zero per-panel contrast stretching, zero manual annotation)
    - Records exact ``pixel_um``, ``one_cm_px``, SHA-256 digest, and volume IDs.
    """
    arr = np.asarray(image_u8)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"Blind linear map must be 2D uint8 grayscale, got {arr.dtype}{arr.shape}")
    for vid in volume_ids:
        validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=str(vid))
    if float(pixel_um) <= 0.0:
        raise ValueError(f"pixel_um must be positive, got {pixel_um}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_mesh = re.sub(r"[^A-Za-z0-9._-]+", "_", str(mesh_name).strip())
    safe_chan = re.sub(r"[^A-Za-z0-9._-]+", "_", str(channel).strip())
    safe_side = re.sub(r"[^A-Za-z0-9._-]+", "_", str(side).strip().lower())
    stem = f"{safe_mesh}__{safe_side}__{safe_chan}"

    png_path = out_path / f"{stem}.png"
    img = Image.fromarray(arr, mode="L")
    img.save(png_path, format="PNG")
    png_sha = hashlib.sha256(png_path.read_bytes()).hexdigest()

    tif_path: Path | None = None
    tif_sha: str | None = None
    if write_tiff:
        tif_path = out_path / f"{stem}.tif"
        img.save(tif_path, format="TIFF")
        tif_sha = hashlib.sha256(tif_path.read_bytes()).hexdigest()

    return {
        "mesh_name": str(mesh_name),
        "channel": str(channel),
        "side": safe_side,
        "sample_id": ALLOWED_SAMPLE_ID,
        "prize_track": PRIZE_TRACK_ID,
        "volume_ids": [str(v) for v in volume_ids],
        "pixel_um": round(float(pixel_um), 6),
        "one_cm_px": round(10_000.0 / float(pixel_um), 2),
        "shape_hw": [int(arr.shape[0]), int(arr.shape[1])],
        "manual_annotations": False,
        "per_panel_contrast_stretch": False,
        "png_path": str(png_path),
        "png_sha256": png_sha,
        "tif_path": str(tif_path) if tif_path is not None else None,
        "tif_sha256": tif_sha,
    }


def build_paris4_provenance_receipt(
    *,
    mode: str,
    volume_ids: Sequence[str],
    segments: Sequence[str],
    transforms: Sequence[dict[str, Any]],
    outputs: Sequence[dict[str, Any]],
    calibration: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a machine-readable PHercParis4 Title Prize provenance receipt."""
    validate_paris4_only(ALLOWED_SAMPLE_ID)
    for vid in volume_ids:
        validate_paris4_only(ALLOWED_SAMPLE_ID, volume_id=str(vid))
    receipt: dict[str, Any] = {
        "schema_version": "paris4_title_hunt_v1",
        "sample_id": ALLOWED_SAMPLE_ID,
        "prize_track": PRIZE_TRACK_ID,
        "mode": str(mode),
        "programmatic_only": True,
        "manual_annotations": False,
        "holdouts_excluded": sorted(HOLDOUT_SCROLLS),
        "isolated_to_paris4_only": True,
        "volumes": [asdict(PARIS4_VOLUMES[str(v)]) for v in volume_ids],
        "segments": list(segments),
        "transforms": list(transforms),
        "outputs": list(outputs),
        "calibration": calibration,
    }
    if extra:
        receipt["extra"] = dict(extra)
    return receipt
