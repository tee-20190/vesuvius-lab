"""Reference-only measurements behind the Stage 1 declaration (workstation, CPU, no PyTorch).

Re-measures, from the published w040 mesh, the raw CT and the published surface stack alone, the
quantities the Stage 1 declaration was fixed on (``measured_on_reference`` in the manifest), with
the same functions the Colab run calls:

* the sealed reference pre-check (coordinates, normal sign, layer order, face position);
* how much of a surface window verifies as clear air under the sealed air-gap rule;
* whether the depth-alignment and orientation rules bring a reference mesh that was moved along
  its normals by a known amount, and laid out mirrored, back to the published model window;
* which known-text and blank windows the sealed rule selects (needs ``zarr>=3`` for the labels).

It does not repeat the one-off surveys quoted in the manifest (the 150-vertex convention scan,
the bootstrap of the whole-layer face rule, the air/papyrus histogram, the blank-label search over
the other labelled segments); those numbers stand as recorded there.

No fitted mesh and no ink model is involved, so running it never looks at a candidate output.
It streams about 1.5 GB of CT chunks into the data root's cache on first use.

    uv run python scripts/stage1_reference_probe.py --stage-dir configs/stage1/herculex_pherc0139_w040_v3
    uv run --with "zarr>=3" python scripts/stage1_reference_probe.py --stage-dir ... --labels
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

try:
    import colab_stage1_herculex as runner

    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import registration as reg
    from vesuvius_lab import stage1, storage, tifxyz
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(f"Run this as `uv run python scripts/stage1_reference_probe.py` from the repository root ({exc})") from exc

S3_OPTIONS = runner.S3_OPTIONS
DEFAULT_WINDOWS = "1600,2100;900,1400;2300,2900"


def parse_windows(text: str) -> list[tuple[int, int]]:
    """``"row,col;row,col"`` as top-left corners of probe windows on the reference canvas."""
    windows = []
    for part in text.split(";"):
        row, col = (int(value) for value in part.split(","))  # ValueError unless exactly two integers
        windows.append((row, col))
    return windows


def open_inputs(manifest: dict[str, Any], cache: Path) -> dict[str, Any]:
    """Reference mesh against its sealed hashes, and the CT and stack as disk-cached volumes."""
    import s3fs

    ref, ct = manifest["reference"], manifest["ct"]
    mesh_dir = cache / "w040_mesh"
    if not mesh_dir.is_dir():
        fs = s3fs.S3FileSystem(**S3_OPTIONS)
        mesh_dir.mkdir(parents=True)
        for name in ref["mesh"]["sha256"]:
            (mesh_dir / name).write_bytes(fs.cat_file(f"{ref['mesh']['uri'].removeprefix('s3://')}/{name}"))
    return {
        "cache": cache,
        "mesh": tifxyz.load_verified(mesh_dir, ref["mesh"]["sha256"]).mesh,
        "ct": cs.open_s3_volume(
            f"{ct['uri']}/0",
            S3_OPTIONS,
            cache_dir=cache / "ct_L0",
            max_cached_chunks=2500,
            expected_zarray_sha256=ct["level_0"]["zarray_sha256"],
            expected=cs.ArraySpec(
                tuple(ct["level_0"]["shape_zyx"]), tuple(ct["level_0"]["chunks"])
            ),
        ),
        "stack": cs.open_s3_volume(
            ref["surface_stack"]["uri"],
            S3_OPTIONS,
            cache_dir=cache / "stack_L0",
            max_cached_chunks=512,
            expected=cs.ArraySpec(
                tuple(ref["surface_stack"]["shape_zyx"]), tuple(ref["surface_stack"]["chunks"])
            ),
        ),
    }


def air_gap_probe(inputs: dict[str, Any], manifest: dict[str, Any], row: int, col: int, size: int) -> dict[str, Any]:
    """Share of a reference-surface window that the sealed rule verifies as clear air."""
    conventions = manifest["reference"]["conventions"]
    patch = tifxyz.pixel_surface(
        inputs["mesh"], (row, row + size), (col, col + size), normal_convention=conventions["normal"],
        pixel_convention=conventions["pixel"], normal_sign=conventions["normal_sign"],
    )
    control = runner.build_air_gap(inputs["ct"], patch.points, patch.normals, patch.valid, manifest)
    return {**control["info"], "scored_fraction_after_erosion": float(control["scored"].mean())}


def displaced_probe(inputs: dict[str, Any], manifest: dict[str, Any], row: int, col: int, size: int) -> list[dict[str, Any]]:
    """Does the fitted-piece path recover the published window from a moved, mirrored reference?

    The published mesh is moved along its normals by a known number of voxels (a stand-in for a
    ridge-following fit, not a fitted mesh), optionally laid out mirrored, and rendered through
    the runner's own ``render_candidate``. The window centre it chooses is compared with the
    published one (+0.5 from the unmoved mesh), and its CT stack with the published stack's
    model window.
    """
    mesh, stride = inputs["mesh"], int(inputs["mesh"].stride)
    conventions = manifest["reference"]["conventions"]
    normals, known = reg.reference_normals(mesh, normal_convention=conventions["normal"], normal_sign=conventions["normal_sign"])
    n0, n1 = row // stride - 1, (row + size) // stride + 2
    m0, m1 = col // stride - 1, (col + size) // stride + 2
    first, last = manifest["reference"]["conventions"]["model_window_layers"]
    published = inputs["stack"].read_box((first, row, col), (last + 1, row + size, col + size)).astype(np.float64)
    out = []
    for shift in (0.0, -2.0):
        for mirrored in (False, True):
            xyz = mesh.xyz[:, n0:n1, m0:m1] + np.float32(shift) * normals[:, n0:n1, m0:m1].astype(np.float32)
            valid = mesh.valid[n0:n1, m0:m1] & known[n0:n1, m0:m1]
            rows = (row - n0 * stride, row - n0 * stride + size)
            cols = (col - m0 * stride, col - m0 * stride + size)
            if mirrored:
                xyz, valid = xyz[:, :, ::-1], valid[:, ::-1]
                width = (xyz.shape[2] - 1) * stride + 1
                cols = (width - cols[1], width - cols[0])
            piece = tifxyz.Tifxyz(
                np.ascontiguousarray(np.where(valid, xyz, -1.0).astype(np.float32)), np.ascontiguousarray(valid),
                float(stride), {"format": "tifxyz", "scale": [1.0 / stride, 1.0 / stride]},
                np.where(valid, tifxyz.QUALITY_LOCKED, tifxyz.QUALITY_UNKNOWN).astype(np.uint8),
            )
            rendered = runner.render_candidate({"sampling": SimpleNamespace(mesh=piece)}, inputs, manifest, rows, cols)
            ours = rendered["stack"].astype(np.float64)[:, :, ::-1] if mirrored else rendered["stack"].astype(np.float64)
            align = rendered["depth_alignment"]
            out.append({
                "moved_vox": shift, "mirrored": mirrored,
                "normal_sign_applied": rendered["orientation"]["applied_sign"],
                "face_position_vox": align["face_position_vox"], "whole_layer_fall_vox": align["fall_offset_vox"],
                "window_center_vox": align["window_center_vox"],
                "published_window_center_vox": manifest["sampling"]["reference"]["window_center_vox"] - shift,
                "r_vs_published_window": float(np.corrcoef(ours[:, 1:-1, 1:-1].ravel(), published[:, 1:-1, 1:-1].ravel())[0, 1]),
                "r_reversed": float(np.corrcoef(ours[::-1, 1:-1, 1:-1].ravel(), published[:, 1:-1, 1:-1].ravel())[0, 1]),
            })
    return out


def label_windows(inputs: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """The known-text and blank windows the sealed rule selects, from the pinned labels."""
    import zarr

    if int(zarr.__version__.split(".")[0]) < 3:
        raise SystemExit('--labels needs zarr >= 3: run with `uv run --with "zarr>=3" python ...`')
    ref = manifest["reference"]
    arrays = {}
    for name in ("inklabels", "supervision"):
        cached = inputs["cache"] / f"w040_{name}_L0.npy"
        array = (
            np.load(cached, allow_pickle=False)
            if cached.is_file()
            else np.asarray(
                zarr.open_array(
                    f"{ref['labels']['uri']}/{name}.zarr/{ref['labels']['level']}",
                    mode="r",
                    storage_options=S3_OPTIONS,
                )[:]
            )
        )
        if hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() != ref["labels"][name]["decoded_uint8_sha256"]:
            raise SystemExit(f"{name}: decoded labels do not match the sealed SHA-256")
        arrays[name] = array > 0
    ink, supervised = arrays["inklabels"], arrays["supervision"]
    crop, panel = ref["crop"], manifest["controls"]["panel_px"]
    valid = stage1.canvas_validity(inputs["mesh"], tuple(ref["labels"]["shape"]), ref["conventions"]["pixel"])
    positive, blank = runner.control_windows(ink, supervised, valid, manifest)  # the run's own selection
    box = (slice(*crop["rows"]), slice(*crop["cols"]))
    return {
        "crop_supervised_px": int(supervised[box].sum()), "crop_supervised_ink_px": int((ink & supervised)[box].sum()),
        "known_text_positive": positive, "blank_papyrus": blank,
        "blank_window_supervised_fraction": [w["score_px"] / panel**2 for w in blank],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage-dir", required=True, type=Path)
    parser.add_argument("--windows", default=DEFAULT_WINDOWS, help='probe windows "row,col;row,col" on the reference canvas')
    parser.add_argument("--window-px", type=int, default=384)
    parser.add_argument("--labels", action="store_true", help="also report the label-driven control windows (zarr >= 3)")
    args = parser.parse_args(argv)
    windows = parse_windows(args.windows)

    manifest, freeze = stage1.load_sealed(args.stage_dir)
    config = storage.load_storage_config()
    dirs = storage.ensure_data_dirs(config, enforce_guards=True)  # INVARIANTS rule 2: refuses below the disk floors
    inputs = open_inputs(manifest, dirs["cache"] / "stage1_reference")

    measured = stage1.reference_checks(inputs["mesh"], inputs["ct"], inputs["stack"], manifest)
    criteria = stage1.evaluate_reference(manifest["acceptance"]["reference_parity"], measured)
    for criterion in criteria:
        print(("PASS" if criterion["passed"] else "FAIL"), criterion["criterion"], criterion["value"], flush=True)
    report: dict[str, Any] = {
        "stage_id": manifest["stage_id"], "freeze_digest": freeze["freeze_digest"],
        "note": "Reference mesh, raw CT and published stack only. No fitted mesh, no ink model.",
        "reference_precheck": {"measured": measured, "criteria": criteria},
        "windows": [],
    }
    for row, col in windows:
        entry = {
            "row": row, "col": col, "size": args.window_px,
            "air_gap": air_gap_probe(inputs, manifest, row, col, args.window_px),
            "displaced_reference": displaced_probe(inputs, manifest, row, col, args.window_px),
        }
        report["windows"].append(entry)
        print(f"window ({row}, {col}): verified-clear air {entry['air_gap']['cleared_fraction']:.3f} of the surface", flush=True)
        for case in entry["displaced_reference"]:
            print(
                f"  moved {case['moved_vox']:+.0f} mirrored={case['mirrored']!s:5} -> window centre {case['window_center_vox']:+.2f} "
                f"(published {case['published_window_center_vox']:+.2f}), r {case['r_vs_published_window']:.3f}", flush=True,
            )
    if args.labels:
        report["label_windows"] = label_windows(inputs, manifest)
        print("label windows:", report["label_windows"], flush=True)
    report["ct_read_inventory"] = inputs["ct"].inventory_digest()
    out = dirs["outputs"] / f"stage1_reference_probe-{datetime.now(UTC):%Y%m%dT%H%M%SZ}" / "report.json"
    stage1.write_json(out, report)
    print(f"[out] {out}")
    return 0 if all(c["passed"] is True for c in criteria) else 2


if __name__ == "__main__":
    sys.exit(main())
