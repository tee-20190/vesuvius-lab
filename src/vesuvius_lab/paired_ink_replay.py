"""Replay ink scores at registered surface coordinates from hash-pinned public images."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import warnings
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
from PIL import Image

from .metrics import roc_auc
from .storage import load_storage_config, sha256_file

DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "configs/studies/paris4_title_surface_replay/manifest.json"
)


def source_image(spec: dict[str, Any], cache: Path) -> Image.Image:
    """Verify the compressed source bytes and decode the original grayscale luminance."""
    local = cache / spec["cache"]
    if local.is_file():
        raw = local.read_bytes()
    else:
        with urlopen(spec["url"], timeout=30) as response:
            raw = response.read(spec["bytes"] + 1)
    if len(raw) != spec["bytes"] or hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"source byte count or SHA-256 mismatch: {spec['url']}")
    # The pinned official canvases exceed Pillow's generic unknown-image size warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        image = Image.open(io.BytesIO(raw))
    try:
        if list(image.size) != spec["size_xy"]:
            raise ValueError(f"unexpected image size: {image.size}")
        image.draft("L", image.size)
        if image.mode != "L":
            raise ValueError(f"expected a grayscale render, got {image.mode}")
        image.load()
        return image
    except BaseException:
        image.close()
        raise


def image_values(image: Image.Image, yx: np.ndarray) -> np.ndarray:
    """Look up floor-indexed pixels; reject unsupported coordinates instead of clipping them."""
    if yx.ndim != 2 or yx.shape[1] != 2 or not np.isfinite(yx).all():
        raise ValueError("image coordinates must be finite row/column pairs")
    if not len(yx):
        return np.empty(0, dtype=np.uint8)
    rows, cols = np.floor(yx).astype(np.int64).T
    if rows.min() < 0 or cols.min() < 0 or rows.max() >= image.height or cols.max() >= image.width:
        raise ValueError("a registered location is outside the source image")
    top, left = int(rows.min()), int(cols.min())
    with image.crop((left, top, int(cols.max()) + 1, int(rows.max()) + 1)) as tile:
        return np.asarray(tile)[rows - top, cols - left].copy()


def compare(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """Compare registered luminances and count inclusive upper-percentile ties in both scans."""
    if first.ndim != 1 or first.shape != second.shape:
        raise ValueError("paired scores must be same-length vectors")
    if not len(first):
        return {"sites": 0, "pearson": None, "top_one_percent": None}
    thresholds = [int(np.quantile(a, 0.99, method="higher")) for a in (first, second)]
    ranked = [a >= t for a, t in zip((first, second), thresholds, strict=True)]
    correlation = None
    if np.ptp(first) and np.ptp(second):
        correlation = float(np.corrcoef(first, second)[0, 1])
    return {
        "sites": len(first),
        "pearson": correlation,
        "top_one_percent": {
            "thresholds": thresholds,
            "counts": [int(m.sum()) for m in ranked],
            "shared": int(np.count_nonzero(ranked[0] & ranked[1])),
        },
    }


def verified_values(
    image: Image.Image, coordinates: np.ndarray, archived: np.ndarray, description: str
) -> np.ndarray:
    values = image_values(image, coordinates)
    if values.shape != archived.shape:
        raise ValueError(f"archived score shape mismatch: {description}")
    different = np.count_nonzero(values != archived)
    if different:
        raise ValueError(
            f"source JPEG and archived score differ at {different} sites: {description}"
        )
    return values


def labeled_pair(
    config: dict[str, Any], data: Any, images: dict[str, Image.Image]
) -> dict[str, Any]:
    """Check the same two detectors on independently acquired scans of a labeled passage."""
    common, supervised, truth = (data[k] for k in ("common", "supervised", "truth"))
    if common.ndim != 1 or not all(
        a.shape == common.shape and a.dtype == bool for a in (common, supervised, truth)
    ):
        raise ValueError("invalid labeled-pair masks")
    scores = []
    for scan in config["scans"]:
        coordinates = data[scan["uv"]][common] * scan["jpeg_pixels_per_mesh_node"]
        scores.append(
            verified_values(
                images[scan["image"]], coordinates, data[scan["score"]][common], scan["image"]
            )
        )
    if len(scores) != 2 or not common.any():
        raise ValueError("the labeled control needs two scans with common coverage")
    comparison = compare(*scores)
    ink, labeled = truth[common], supervised[common]
    thresholds = comparison["top_one_percent"]["thresholds"]
    a, b = scores
    high_a, high_b = thresholds
    shared = (a >= high_a) & (b >= high_b)
    return {
        **comparison,
        "supervised_sites": int(labeled.sum()),
        "supervised_ink": int(np.count_nonzero(labeled & ink)),
        "supervised_auc": [roc_auc(s[labeled], ink[labeled]) for s in scores],
        "shared_top_percentile_labeled_ink": int(np.count_nonzero(shared & labeled & ink)),
        "shared_strictly_above_both_cutoffs": int(np.count_nonzero((a > high_a) & (b > high_b))),
    }


def replay(manifest: Path, data_root: Path) -> dict[str, Any]:
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    evidence = data_root / spec["evidence_directory"]
    cache = data_root / spec["source_cache"]
    regions = {}
    with ExitStack() as resources:
        files = {}
        for name, expected in spec["evidence_sha256"].items():
            path = evidence / name
            if sha256_file(path) != expected:
                raise ValueError(f"evidence SHA-256 mismatch: {name}")
            files[name] = resources.enter_context(np.load(path, allow_pickle=False))
        images = {
            key: resources.enter_context(source_image(src, cache))
            for key, src in spec["images"].items()
        }
        control = spec["body_control"]
        positions = files[control["file"]]
        yx = np.column_stack((positions["row"], positions["col"]))
        known = image_values(images[control["image"]], (yx + 0.5) / control["downsample"])
        body_auc = roc_auc(known, positions["truth"])
        for region in spec["regions"]:
            coords = files[region["coordinates"]]
            footprint = files[region["geometry"]][region["footprint_key"]]
            common = coords[region["comparison_key"]]
            if footprint.dtype != bool or common.dtype != bool or footprint.shape != common.shape:
                raise ValueError(f"invalid region masks: {region['name']}")
            if (common & ~footprint).any():
                raise ValueError(f"comparison extends outside geometry: {region['name']}")
            measured = []
            for scan in region["scans"]:
                uv = coords[scan["uv"]]
                archived = coords[scan["score"]]
                if uv.shape != (np.count_nonzero(footprint), 2) or archived.shape != common.shape:
                    raise ValueError(f"coordinate or score shape mismatch: {region['name']}")
                yx = uv[common[footprint]] * scan["jpeg_pixels_per_mesh_node"]
                measured.append(
                    verified_values(images[scan["image"]], yx, archived[common], region["name"])
                )
            if len(measured) != 2:
                raise ValueError("each replay region needs two scans")
            regions[region["name"]] = compare(*measured)
        result = {
            "body_control_sites": len(known),
            "body_control_auc": body_auc,
            "regions": regions,
        }
        if control_pair := spec.get("labeled_pair"):
            result["labeled_pair"] = labeled_pair(control_pair, files[control_pair["file"]], images)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, help="read-only root containing the evidence")
    options = parser.parse_args()
    root = options.data_root if options.data_root is not None else load_storage_config().data_root
    print(json.dumps(replay(options.manifest, root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
