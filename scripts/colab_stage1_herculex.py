"""Sprint 3B Stage 1: HerculeX known-writing validation on PHerc0139 w040 (Colab Pro+ Blackwell).

Fits one pre-declared HerculeX work unit from raw CT in an isolated single-volume root, writes
the meshes it will sample to disk and reloads them, registers them to the published w040 mesh in
3D, renders CT and ink from the reloaded meshes with the three pinned Sprint 2 checkpoints,
builds CT-verified air-gap controls, scores against the native labels under tolerances sealed in
advance, and emits a blinded review bundle. Everything is written under ``--out-dir/<run_id>``.

Colab setup (GPU runtime; run ``uv run vesuvius-lab doctor`` on the workstation first):

    !git clone <this repo> /content/vesuvius
    %cd /content/vesuvius
    !git checkout <commit>
    !pip install -q "zarr>=3.0,<4" "s3fs>=2024.10" "fsspec>=2024.10" huggingface_hub tifffile \
        scikit-learn "shapely>=2.1,<3" "scipy>=1.14" "cryptography>=43" "filelock>=3.16" pillow numpy timm einops uv
    !pip install -q --no-deps -e .
    %env VESUVIUS_DATA_DIR=/content/vesuvius_data

    # HerculeX at the pinned commit, in its own locked Python 3.11 environment (no ink weights).
    # It compiles C kernels at run time with cc; its brick fetcher needs libcurl's headers.
    # Keep --herculex-data on local disk: HerculeX needs symlinks and file locks there.
    !apt-get -qq install -y libcurl4-openssl-dev
    !git clone https://github.com/adambetka2/HerculeX /content/HerculeX
    !git -C /content/HerculeX checkout 9f59e9669a2273e3bed6bbc39b519604f2a675b3
    !cd /content/HerculeX && UV_PROJECT_ENVIRONMENT=runtime/python uv sync --locked --extra cuda

    # Hardware parity on THIS runtime: villa checkout and command as in colab_blackwell_baseline.py
    !python scripts/colab_villa_parity_check.py \
        --manifest configs/benchmarks/cross_scroll_v2/manifest.json \
        --villa-src /content/villa/vesuvius/src --out-dir /content/parity

    # --ct-cache-dir on the runtime's LOCAL disk (not Drive): every level-0 CT chunk read is kept
    # there, so a --resume re-reads it from disk instead of streaming it from S3 again.
    !python scripts/colab_stage1_herculex.py \
        --stage-dir configs/stage1/herculex_pherc0139_w040_v6 \
        --expected-freeze-digest <stage freeze_digest> --expected-commit <commit> \
        --parity-receipt /content/parity/parity_receipt.json \
        --ct-cache-dir /content/ct_cache --custody-dir /content/custody --zip

    # The run ends with a STAGE 1 CUSTODY block. Before the runtime ends, download the custody
    # ZIP (<custody-dir>/<run_id>_CUSTODY.zip: issuance statement, commitment, sealed key) and,
    # as its own single file, the PRIVATE decision signer from <custody-dir>/<run_id>_CUSTODY/,
    # plus the run archive parts (which contain the sealed key). Keep custody apart from what
    # readers receive, and record the printed issuance digest in the stage's anchor log before
    # any reader gets the ZIP.
    # Without the custody folder and its signer the run can never be unsealed or decided.

Order of a run: seal and admission gates; GPU match against the parity receipt; HerculeX's
kernel preflight (before any CT is read); reference inputs and the coordinate pre-check; the
checkpoints; the reference render and its gate; only then the fit, which is the expensive step.
If the session dies after the fit, rerun with ``--resume`` and the same ``--herculex-data`` and
``--ct-cache-dir``: the finished unit is reused, with the digest of the CT bricks it was detected
from, and CT already read comes from the local cache. A run id that has issued a blinded bundle
(or created its decision signer) never issues another; resume under a new ``--run-id``.

After the run, on the custodian's side (README.md), every command takes the run's custody folder:
``verdict-roster`` names the readers once, ``verdict-validate`` checks a draft without committing
it, ``verdict-commit`` locks each declared reader's final file, ``verdict-seal`` closes the ballot
and prints the pre-unseal digest to anchor externally, and ``stage1-advance --anchor`` decides from
exactly that ballot.

Never run this on the Windows workstation. Locally, ``--dry-run`` verifies the seal and prints
the plan without importing torch, touching S3 or starting HerculeX.

The network, its weights, the tile schedule and the parity-receipt check are imported from
``colab_blackwell_baseline.py`` unchanged, so the code the parity receipt binds is the code that
runs here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import colab_blackwell_baseline as baseline

    from vesuvius_lab import (
        benchmark,
        blind_review,
        cli,
        controls,
        herculex_driver,
        mesh_audit,
        metrics,
        stage1,
        storage,
        tifxyz,
    )
    from vesuvius_lab import ct_sampling as cs
    from vesuvius_lab import flat_inference as fi
    from vesuvius_lab import herculex_guard as guard
    from vesuvius_lab import registration as reg
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "Run this as `python scripts/colab_stage1_herculex.py` from the repository root after\n"
        "    pip install --no-deps -e .\n"
        f"({exc})"
    ) from exc

S3_OPTIONS = baseline.S3_OPTIONS
MIN_FREE_GB_DEFAULT = 50.0
MIN_CT_CACHE_CHUNKS = 256


# ------------------------------------------------------------------------------------------
# Planning (no torch, no network): shared by --dry-run and the real run
# ------------------------------------------------------------------------------------------


def stage_plan(manifest: dict[str, Any]) -> dict[str, Any]:
    """What a run will do, derived from the sealed manifest alone."""
    sampling, hx, ref = manifest["sampling"], manifest["herculex"], manifest["reference"]
    depth, shifts = sampling["model_depth"], sampling["depth_shifts_vox"]
    reference_offsets, starts = stage1.stack_offsets(sampling["reference"]["window_center_vox"], depth, shifts)
    span = stage1.air_gap_half_span(manifest)
    return {
        "herculex": {
            "commit": hx["commit"],
            "unit": hx["work_unit"]["name"],
            "fetched_native_z": hx["work_unit"]["fetched_native_z"],
            "owned_native_z": hx["work_unit"]["owned_native_z"],
            "environment": {**hx["environment"], "HERCULEX_DATA": "<fresh root>"},
        },
        "ct": f"{manifest['ct']['sample_id']}:{manifest['ct']['volume_id']}",
        "reference_crop": ref["crop"],
        "models": manifest["inference"]["models"],
        "gating_model": manifest["acceptance"]["gating_model"],
        "reference_stack_offsets_vox": reference_offsets,
        "window_starts": starts,
        "candidate_window_center_minus_face_vox": sampling["candidate"]["depth_alignment"]["window_center_minus_face_vox"],
        "air_gap_clear_span_vox": [-span, span],
        "export_box_xyz": export_box(manifest),
        "panel_px": manifest["blind_review"]["panel_px"],
    }


def export_box(manifest: dict[str, Any]) -> list[list[float]]:
    """The coordinate box handed to the HerculeX export step: crop bounds grown by the margin."""
    if manifest["manifest_format"] >= 2:
        return manifest["herculex"]["export_box_xyz"]
    low, high = manifest["reference"]["crop"]["mesh_xyz_bounds"]
    margin = manifest["registration"]["piece_box_margin_vox"]
    return [[v - margin for v in low], [v + margin for v in high]]


def expected_code_paths() -> dict[str, Path]:
    """Every imported code file, by its repository path, for the single-checkout check."""
    modules = {
        "src/vesuvius_lab/benchmark.py": benchmark,
        "src/vesuvius_lab/blind_review.py": blind_review,
        "src/vesuvius_lab/cli.py": cli,
        "src/vesuvius_lab/controls.py": controls,
        "src/vesuvius_lab/ct_sampling.py": cs,
        "src/vesuvius_lab/flat_inference.py": fi,
        "src/vesuvius_lab/herculex_driver.py": herculex_driver,
        "src/vesuvius_lab/herculex_guard.py": guard,
        "src/vesuvius_lab/mesh_audit.py": mesh_audit,
        "src/vesuvius_lab/metrics.py": metrics,
        "src/vesuvius_lab/registration.py": reg,
        "src/vesuvius_lab/stage1.py": stage1,
        "src/vesuvius_lab/storage.py": storage,
        "src/vesuvius_lab/tifxyz.py": tifxyz,
        "scripts/colab_blackwell_baseline.py": baseline,
    }
    paths = {rel: Path(module.__file__) for rel, module in modules.items()}
    paths["scripts/colab_stage1_herculex.py"] = Path(__file__)
    return paths


def admission_problems(args: argparse.Namespace, git_state: dict[str, Any], checkout_error: str | None) -> list[str]:
    """Why a run may not start. Empty means every pre-run gate that needs no hardware is met."""
    problems = []
    if checkout_error:
        problems.append(f"single-checkout verification failed: {checkout_error}")
    if git_state["state"] != "committed":
        problems.append(f"git seal state is {git_state['state']!r}: commit the seal and the code first")
    for flag, value in (
        ("--expected-freeze-digest", args.expected_freeze_digest),
        ("--expected-commit", args.expected_commit),
        ("--parity-receipt", args.parity_receipt),
    ):
        if not value:
            problems.append(f"{flag} not supplied")
    return problems


def bundle_paths(out_root: Path, run_id: str) -> dict[str, Path]:
    """The reader's zip and the commitment beside the run directory; the sealed key inside it.

    The run's private signer is not among them: it is created once, in the custody folder only.
    """
    return {
        "bundle": out_root / f"{run_id}_blinded_review.zip",
        "commitment": out_root / f"{run_id}_blinded_commitment.json",
        "key": out_root / run_id / "blinded_key.json",
    }


def custody_paths(custody_root: Path, run_id: str) -> dict[str, Path]:
    """The run's single custody folder, outside the outputs, and the ZIP that carries it home.

    The folder holds the only copy of the private signer, copies of the commitment and the sealed
    key, the signed issuance statement CUSTODY.json and, later, the review ledger. The ZIP holds
    everything but the signer, which is downloaded as its own single file.
    """
    return {
        **blind_review.custody_layout(custody_root / f"{run_id}_CUSTODY", run_id),
        "zip": custody_root / f"{run_id}_CUSTODY.zip",
    }


def create_custody(custody_root: Path, run_id: str) -> dict[str, Any]:
    """Create the 0700 custody folder and, inside it only, the run's private signer (0600)."""
    paths = custody_paths(custody_root, run_id)
    custody_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths["folder"].mkdir(mode=0o700)
    public = stage1.create_run_signer(paths["signer"])
    return {"paths": paths, "public": public, "signer": stage1.load_run_signer(paths["signer"], public)}


def issue_custody(issued: dict[str, Path], custody: dict[str, Any], run_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Copy the commitment and the sealed key into custody (0600) and sign the issuance statement."""
    paths = custody["paths"]
    for name in ("commitment", "key"):
        with issued[name].open("rb") as source, stage1.private_output(paths[name]) as target:
            shutil.copyfileobj(source, target)
        if storage.sha256_file(paths[name]) != storage.sha256_file(issued[name]):
            raise stage1.Stage1Error(f"custody copy of {issued[name]} does not match its original")
    return blind_review.write_custody_statement(paths, run_id=run_id, bundle=bundle, signer=custody["signer"])


def write_custody_zip(custody_root: Path, run_id: str) -> dict[str, Any]:
    """ZIP the custody statement, commitment and key (never the signer) for download."""
    paths = custody_paths(custody_root, run_id)
    with stage1.private_output(paths["zip"]) as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in ("statement", "commitment", "key"):
            archive.write(paths[name], f"{paths['folder'].name}/{paths[name].name}")
    return {"zip": str(paths["zip"]), "zip_sha256": storage.sha256_file(paths["zip"])}


def custody_summary(issued: dict[str, Path], custody: dict[str, Path], statement_sha256: str | None,
                    custody_zip: dict[str, Any] | None, archives: list[Path]) -> str:
    """The run's last words: every path the operator must save before the runtime ends."""
    rule = "=" * 96
    lines = [rule, "STAGE 1 CUSTODY - download and persist these BEFORE this runtime ends (/content is erased)", rule]
    lines += [
        f"  Reader ZIP (readers get this and nothing else) : {issued['bundle']}",
        f"  Blinded commitment (public)                    : {issued['commitment']}",
        f"  Sealed key (keep sealed until stage1-advance)  : {issued['key']}",
        f"  Custody folder (the run's single authority)    : {custody['folder']}",
        f"  Decision signer (PRIVATE, the ONLY copy)       : {custody['signer']}",
    ]
    if custody_zip:
        lines.append(f"  Custody ZIP (statement, commitment, key; no signer): {custody_zip['zip']}")
    lines += [f"  Run archive part                               : {part}" for part in archives]
    if archives:
        lines.append(f"  WARNING: the run archive parts contain the sealed key {issued['key'].name}. Never give them to a reader.")
    if statement_sha256:
        lines.append(f"  Issuance statement SHA-256 (anchor before any reader gets the ZIP): {statement_sha256}")
    lines += [
        "  Download the signer as its own file into the custody folder. Do not copy it anywhere else.",
        rule,
    ]
    return "\n".join(lines)


def export_run(run_dir, fitted_unit, issued, custody_root, archive_limit, statement_sha256=None) -> int:
    """Report recoverable originals and each completed part, even after a later export fails."""
    archives, errors = [], []
    custody_zip = None
    if issued:
        try:
            custody_zip = write_custody_zip(custody_root, run_dir.name)
        except (OSError, ValueError, stage1.Stage1Error, zipfile.LargeZipFile) as exc:
            errors.append(f"Custody export failed ({exc}). Save the custody folder and the original reader ZIP, commitment and key.")
    if archive_limit is not None:
        for folder, prefix in ((run_dir, run_dir), (fitted_unit, run_dir.with_name(run_dir.name + "_fitted_unit"))):
            try:
                stage1.zip_in_parts(folder, prefix, archive_limit, on_part_closed=archives.append)
            except (OSError, ValueError, stage1.Stage1Error, zipfile.LargeZipFile) as exc:
                errors.append(f"Archive export failed for {folder} ({exc}). Save the original directory.")
    if issued:
        custody = custody_paths(custody_root, run_dir.name)
        print(custody_summary(issued, custody, statement_sha256, custody_zip, archives), flush=True)
    else:
        for part in archives:
            print(f"[out] {part}", flush=True)
    for error in errors:
        print(error, file=sys.stderr, flush=True)
    return 1 if errors else 0


def refuse_reissue(out_root: Path, run_id: str) -> None:
    """A run id issues one blinded bundle, ever.

    Verdicts are bound to the bundle's SHA-256 and scored with its sealed key. Writing a second
    bundle under the same id (a resumed run draws new panel ids) would orphan every verdict given
    on the first one. The key is checked too: the zip and the commitment are the files that get
    moved out to readers, and the key they left behind must not be overwritten.
    """
    existing = [str(path) for path in bundle_paths(out_root, run_id).values() if path.exists()]
    # A signer left beside the outputs by a v4 run of the same id would be a second authority.
    legacy_signer = out_root / f"{run_id}_decision_signer.key"
    existing += [str(legacy_signer)] if legacy_signer.exists() else []
    if existing:
        raise SystemExit(
            f"Run id {run_id!r} already issued a blinded bundle ({', '.join(existing)}). It is never rewritten: "
            "use a new --run-id (with --resume the finished HerculeX fit under --herculex-data is reused)."
        )


# ------------------------------------------------------------------------------------------
# HerculeX fit, in isolation
# ------------------------------------------------------------------------------------------


class HerculexSession:
    """One pinned checkout, one fresh single-volume root, one unit."""

    def __init__(self, args: argparse.Namespace, manifest: dict[str, Any], freeze: dict[str, Any], run_dir: Path) -> None:
        self.hx, self.ct = manifest["herculex"], manifest["ct"]
        self.root = Path(args.herculex_root).resolve()
        self.data = Path(args.herculex_data).resolve()
        self.work = run_dir / "fit"
        self.checkout = guard.verify_checkout(self.root, self.hx)
        self.python = guard.interpreter_of(self.root)
        unit = self.hx["work_unit"]
        self.binding = {
            "herculex_commit": self.hx["commit"],
            "sample": self.ct["sample_id"],
            "volume": self.ct["volume_id"],
            "unit": unit["name"],
            "stage_freeze_digest": freeze["freeze_digest"],
        }
        self.marker = guard.prepare_data_root(self.data, self.binding)
        self.env, self.dropped = guard.isolated_environment(os.environ, self.data, self.hx["environment"], self.root)
        self.common = {
            "sample": self.ct["sample_id"],
            "volume": self.ct["volume_id"],
            "voxel_um": self.ct["pixel_size_um"],
            "data_root": str(self.data),
            "unit": {
                key: unit[key]
                for key in ("name", "rows", "level", "cell_planes", "level_shape_zyx")
            },
            "expected_constants": self.hx["expected_constants"],
            "expected_raw_source": self.ct["http_source_level_1"],
            "level_1": self.ct["level_1"],
            "brick_inventory": self.ct["unit_brick_inventory"],
            "stage_id": manifest["stage_id"],
            "freeze_digest": freeze["freeze_digest"],
        }
        self.keep_bricks = bool(args.keep_bricks)

    def call(self, command: str, **extra: Any) -> dict[str, Any]:
        report = guard.run_driver(
            command, {**self.common, **extra}, herculex_root=self.root, python=self.python, env=self.env, work_dir=self.work
        )
        guard.check_report(report, pinned=self.hx, herculex_root=self.root, python=self.python)
        return report

    def preflight(self) -> dict[str, Any]:
        """Resolved roots and the CUDA NVRTC kernel, before any CT brick is fetched."""
        report = self.call("preflight")
        guard.check_preflight(report, data_root=self.data, declared=self.hx["environment"])
        guard.check_floors(report, min_free_gib=self.hx["min_free_gib"]["before_fetch"])
        return report

    def fit(self) -> dict[str, Any]:
        """Detect the one unit, fit its levels, and read every piece's binding back."""
        names = {"sample": self.ct["sample_id"], "volume": self.ct["volume_id"], "unit": self.hx["work_unit"]["name"]}
        detect = self.call("detect", keep_bricks=self.keep_bricks)
        guard.check_units(detect, stage="nodes", request=self.common, **names)
        pieces = self.call("pieces", min_free_gib=self.hx["min_free_gib"]["before_fit_and_export"])
        guard.check_units(pieces, stage="pieces", **names)
        inventory = self.call("inventory", inventory_path=str(self.work / "fitted_inventory.json"))
        return {"detect": detect, "pieces": pieces, "inventory": inventory}

    def export(self, box: list[list[float]], out_dir: Path) -> dict[str, Any]:
        return self.call(
            "export", out_dir=str(out_dir), sampling_mesh=self.hx["sampling_mesh"],
            box_low_xyz=box[0], box_high_xyz=box[1], min_free_gib=self.hx["min_free_gib"]["before_fit_and_export"],
        )

    def receipt(self) -> dict[str, Any]:
        return {
            "checkout": self.checkout,
            "interpreter": str(self.python),
            "data_root": str(self.data),
            "data_root_marker": self.marker,
            "child_environment": guard.child_environment_report(self.env, self.dropped),
        }


# ------------------------------------------------------------------------------------------
# Reference inputs (scoring side only)
# ------------------------------------------------------------------------------------------


def _s3_bytes(uri: str) -> bytes:
    return baseline._s3_fs().cat_file(uri.removeprefix("s3://"))


def open_reference(manifest: dict[str, Any], run_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Fetch and verify every reference input against its pin: mesh, labels, stack, CT layout."""
    ref, ct_spec = manifest["reference"], manifest["ct"]
    mesh_dir = run_dir / "reference" / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=False)
    for name in ref["mesh"]["sha256"]:
        (mesh_dir / name).write_bytes(_s3_bytes(f"{ref['mesh']['uri']}/{name}"))
    mesh = tifxyz.load_verified(mesh_dir, ref["mesh"]["sha256"])
    if list(mesh.mesh.grid_shape) != ref["mesh"]["grid_shape"] or mesh.mesh.stride != ref["mesh"]["stride"]:
        raise SystemExit(f"reference mesh is {mesh.mesh.grid_shape} at stride {mesh.mesh.stride}, not as declared")

    labels, verified = {}, {}
    canvas = tuple(ref["labels"]["shape"])
    for name in ("inklabels", "supervision"):
        uri = f"{ref['labels']['uri']}/{name}.zarr/{ref['labels']['level']}"
        pin = ref["labels"][name]
        baseline.verify_s3_inventory(uri, pin["inventory"], f"{name} level {ref['labels']['level']} (pre)")
        array = np.asarray(baseline.open_s3_array(uri)[:])
        baseline.verify_s3_inventory(uri, pin["inventory"], f"{name} level {ref['labels']['level']} (post)")
        digest = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
        if array.shape != canvas or array.dtype != np.uint8 or digest != pin["decoded_uint8_sha256"]:
            raise SystemExit(f"{name}: decoded labels {array.dtype}{array.shape} {digest} do not match the pin")
        labels[name] = array > 0
        verified[name] = {"decoded_uint8_sha256": digest, "nonzero_px": int(labels[name].sum())}
    crop = ref["crop"]
    window = (slice(*crop["rows"]), slice(*crop["cols"]))
    counted = {
        "supervised_px": int(labels["supervision"][window].sum()),
        "supervised_ink_px": int((labels["inklabels"] & labels["supervision"])[window].sum()),
    }
    if counted != {key: crop[key] for key in counted}:
        raise SystemExit(f"crop label counts {counted} differ from the declared {crop}")

    stack_pin = ref["surface_stack"]
    baseline.verify_s3_inventory(stack_pin["uri"], stack_pin["inventory"], "published surface stack")
    stack = cs.open_s3_volume(
        stack_pin["uri"], S3_OPTIONS,
        expected=cs.ArraySpec(tuple(stack_pin["shape_zyx"]), tuple(stack_pin["chunks"])), max_cached_chunks=512,
    )
    zarray = hashlib.sha256(_s3_bytes(f"{ct_spec['uri']}/0/.zarray")).hexdigest()
    if zarray != ct_spec["level_0"]["zarray_sha256"]:
        raise SystemExit(f"CT level-0 .zarray is {zarray}, the pinned one is {ct_spec['level_0']['zarray_sha256']}")
    ct = cs.open_s3_volume(
        f"{ct_spec['uri']}/0",
        S3_OPTIONS,
        expected=cs.ArraySpec(
            tuple(ct_spec["level_0"]["shape_zyx"]), tuple(ct_spec["level_0"]["chunks"])
        ),
        expected_zarray_sha256=ct_spec["level_0"]["zarray_sha256"],
        cache_dir=args.ct_cache_dir,
        max_cached_chunks=args.ct_cache_chunks,
    )
    return {
        "mesh": mesh, "ink": labels["inklabels"], "supervised": labels["supervision"], "stack": stack, "ct": ct,
        "verified": {
            "mesh_sha256": mesh.file_sha256, "mesh_content_sha256": mesh.content_sha256, "labels": verified,
            "crop_counts": counted, "surface_stack_inventory": stack_pin["inventory"], "ct_level_0_zarray_sha256": zarray,
        },
    }


# ------------------------------------------------------------------------------------------
# Rendering from verified meshes
# ------------------------------------------------------------------------------------------


def render_reference_window(ref: dict[str, Any], manifest: dict[str, Any], roi: tuple[int, int, int, int], grids) -> dict[str, Any]:
    """CT stack of a canvas window on the published mesh, with the parent-grid context tiles."""
    sampling = manifest["sampling"]
    mesh = ref["mesh"].mesh
    canvas = tuple(manifest["reference"]["labels"]["shape"])
    y0, y1, x0, x1 = baseline.compute_union_fetch_bounds(canvas, list(roi), grids)
    # The last canvas rows and columns lie past the mesh's last node; the tile schedule zero-pads there.
    y1, x1 = min(y1, ref["render_limits"][0]), min(x1, ref["render_limits"][1])
    if roi[1] > y1 or roi[3] > x1:
        raise SystemExit(f"window {roi} reaches past the renderable canvas {ref['render_limits']}")
    settings = sampling["reference"]
    patch = tifxyz.pixel_surface(
        mesh, (y0, y1), (x0, x1), normal_convention=settings["normal_convention"],
        pixel_convention=settings["pixel_convention"], normal_sign=settings["normal_sign"],
    )
    offsets, starts = stage1.stack_offsets(settings["window_center_vox"], sampling["model_depth"], sampling["depth_shifts_vox"])
    stack = cs.sample_layers(ref["ct"], patch.points, patch.normals, patch.valid, offsets, tile=sampling["render_tile_px"])
    inner = (slice(roi[0] - y0, roi[1] - y0), slice(roi[2] - x0, roi[3] - x0))
    return {
        "stack": stack, "starts": starts, "fetch_origin": (y0, x0), "roi": roi, "parent_hw": canvas,
        "points": patch.points[(slice(None), *inner)], "normals": patch.normals[(slice(None), *inner)],
        "valid": patch.valid[inner], "offsets": offsets,
    }


def calibrate_piece(mesh, ct, manifest) -> dict[str, Any]:
    """Survey the entire saved grid on a piece-anchored lattice before any reference projection."""
    settings = manifest["sampling"]["candidate"]
    alignment = settings["depth_alignment"]
    height, width = mesh.pixel_shape
    step = int(alignment["profile_lattice_px"])
    patch = tifxyz.pixel_surface(
        mesh,
        (0, height),
        (0, width),
        step=step,
        normal_convention=settings["normal_convention"],
        pixel_convention=settings["pixel_convention"],
    )
    centre = stage1.volume_centre_xy(ct.spec.shape)
    facing = stage1.inward_statistics(patch.points, patch.normals, patch.valid, centre)
    sign = facing["sign"]
    survey = np.arange(alignment["survey_offsets_vox"][0], alignment["survey_offsets_vox"][1] + 1)
    result = {
        "orientation": {**facing, "applied_sign": sign, "axis_xy": list(centre)},
        "tile_grid_origin": [0, 0],
        "parent_hw": [height, width],
        "profile_lattice_px": step,
        "profile_columns_measured": 0,
    }
    if sign and facing["mean_cosine"] != 0:
        values, measured = cs.sample_layers(
            ct, patch.points, sign * patch.normals, patch.valid, survey, tile=64, with_support=True
        )
        complete = measured.all(axis=0)
        result["profile_columns_measured"] = int(complete.sum())
        if complete.any():
            try:
                fall = controls.face_fall(values[:, complete].mean(axis=1), survey)
            except controls.UnevaluableProfile as exc:
                return {**result, "evaluable": False, "reason": str(exc)}
            return {
                **result,
                "evaluable": True,
                "depth_alignment": {
                    **fall,
                    "window_center_vox": fall["face_position_vox"]
                    + alignment["window_center_minus_face_vox"],
                },
            }
    return {**result, "evaluable": False, "reason": "no supported oriented CT profile"}


def render_candidate(piece, ref, manifest, rows, cols) -> dict[str, Any]:
    """Render a window using the calibration of the entire saved mesh."""
    mesh = piece["sampling"].mesh
    calibration = piece.get("calibration") or calibrate_piece(mesh, ref["ct"], manifest)
    if not calibration["evaluable"]:
        raise controls.UnevaluableProfile(calibration["reason"])
    sampling = manifest["sampling"]
    settings = sampling["candidate"]
    patch = tifxyz.pixel_surface(
        mesh,
        rows,
        cols,
        normal_convention=settings["normal_convention"],
        pixel_convention=settings["pixel_convention"],
    )
    normals = patch.normals * np.float32(calibration["orientation"]["applied_sign"])
    center = calibration["depth_alignment"]["window_center_vox"]
    offsets, starts = stage1.stack_offsets(center, sampling["model_depth"], sampling["depth_shifts_vox"])
    stack, measured = cs.sample_layers(
        ref["ct"],
        patch.points,
        normals,
        patch.valid,
        offsets,
        tile=sampling["render_tile_px"],
        with_support=True,
    )
    valid = patch.valid & measured.all(axis=0)
    locked = patch.valid & tifxyz.locked_pixels(mesh, rows, cols, pixel_convention=settings["pixel_convention"])
    return {
        "stack": stack,
        "starts": starts,
        "points": patch.points,
        "normals": normals,
        "valid": valid,
        "surface_valid": patch.valid,
        "locked": locked,
        "origin": (int(rows[0]), int(cols[0])),
        "offsets": offsets,
        "orientation": calibration["orientation"],
        "depth_alignment": calibration["depth_alignment"],
    }


def build_air_gap(ct: cs.ChunkedVolume, points: np.ndarray, normals: np.ndarray, valid: np.ndarray, manifest: dict[str, Any]) -> dict[str, Any]:
    """An off-sheet control for one panel: the surface moved into the air gap, verified clear.

    The CT is profiled along the normals on a lattice, the gap beside the sheet is followed
    where it is wide enough (:func:`controls.gap_offsets`), and the full-resolution stack sampled
    there is then checked layer by layer, guard layers included. Only pixels that pass are ever
    scored or shown.
    """
    air, sampling = manifest["controls"]["air_gap"], manifest["sampling"]
    span = stage1.air_gap_half_span(manifest)
    height, width = valid.shape
    nodes = [math.ceil((n - 1) / air["lattice_px"]) + 1 for n in (height, width)]
    strides = [(n - 1) / (count - 1) for n, count in zip((height, width), nodes)]
    index_r = np.rint(np.arange(nodes[0]) * strides[0]).astype(np.int64)
    index_c = np.rint(np.arange(nodes[1]) * strides[1]).astype(np.int64)
    lattice = np.ix_(index_r, index_c)
    reach = int(air["profile_reach_vox"])
    profile_offsets = np.arange(-reach, reach + 1, dtype=np.float64)
    profiles, profile_support = cs.sample_layers(
        ct,
        points[(slice(None), *lattice)],
        normals[(slice(None), *lattice)],
        valid[lattice],
        profile_offsets,
        tile=64,
        with_support=True,
    )
    field = controls.gap_offsets(
        profiles,
        valid[lattice],
        profile_offsets,
        measured=profile_support,
        air_max=air["air_max_u8"],
        half_span=span,
        min_abs_offset=air["min_abs_offset_vox"],
        max_cell_spread=air["max_cell_spread_vox"],
    )
    row_cells = tifxyz.grid_cells(0, height, strides[0], nodes[0])
    col_cells = tifxyz.grid_cells(0, width, strides[1], nodes[1])
    side = field.side[row_cells[0][:, None], col_cells[0][None, :]]
    usable = (side >= 0) & valid
    both = tifxyz.bilinear_nodes(field.offsets, row_cells, col_cells)
    shift = np.where(side == 1, both[1], both[0]).astype(np.float32)
    moved = points + shift[None] * normals
    layers, support = cs.sample_layers(
        ct,
        moved,
        normals,
        usable,
        np.arange(-span, span + 1, dtype=np.float64),
        tile=sampling["render_tile_px"],
        with_support=True,
    )
    cleared = controls.clearance(layers, usable, air["air_max_u8"], measured=support)
    guard_layers = int(air["guard_vox"])
    _, starts = stage1.stack_offsets(0.0, sampling["model_depth"], sampling["depth_shifts_vox"])
    return {
        "stack": layers[guard_layers : layers.shape[0] - guard_layers],
        "starts": starts,
        "centres": moved,
        "cleared": cleared,
        "scored": controls.erode(cleared, int(air["erosion_px"])),
        "info": {
            **field.info,
            "usable_fraction": float(usable.mean()),
            "cleared_fraction": float(cleared.mean()),
            "max_sampled_value_in_cleared": int(layers[:, cleared].max())
            if cleared.any()
            else None,
            "verified_layers": int(layers.shape[0]),
        },
    }


def inference_coverage(window, rendered, entry, tiles):
    """Recover the footprints of the evaluated tiles on the parity-bound scheduler's ROI."""
    parent = rendered.get("parent_hw", window.shape[1:])
    roi = rendered.get("roi", (0, parent[0], 0, parent[1]))
    shape = roi[1] - roi[0], roi[3] - roi[2]
    if not tiles["tiles_evaluated"] or (
        not tiles["tiles_skipped_empty"] and entry["stride"] <= entry["patch_size"]
    ):
        return np.full(shape, bool(tiles["tiles_evaluated"]), dtype=bool)
    size = entry["patch_size"]
    fy, fx = rendered.get("fetch_origin", (0, 0))
    coverage = np.zeros(shape, dtype=bool)
    evaluated = 0
    for y, x in fi.intersecting_tile_origins(parent, size, entry["stride"], roi):
        h, w = min(size, parent[0] - y), min(size, parent[1] - x)
        if fi.read_padded_patch(window, y - fy, x - fx, size, valid_h=h, valid_w=w).any():
            evaluated += 1
            coverage[
                max(y - roi[0], 0) : min(y + h, roi[1]) - roi[0],
                max(x - roi[2], 0) : min(x + w, roi[3]) - roi[2],
            ] = True
    if evaluated != tiles["tiles_evaluated"]:
        raise RuntimeError("inference coverage disagrees with the evaluated tile count")
    return coverage


def predict_maps(rendered: dict[str, Any], entry: dict[str, Any], predict, depth: int, workers: int) -> dict[str, np.ndarray]:
    """Forward and reversed-depth maps, averaged over the depth-shifted windows of one stack."""
    sums: dict[str, np.ndarray] = {}
    coverage = None
    for start in rendered["starts"]:
        maps, tiles = fi.sliding_window_predict(
            rendered["stack"][start : start + depth], predict, patch_size=entry["patch_size"], stride=entry["stride"],
            batch_size=entry["batch_size"], reverse=True, workers=workers,
            parent_hw=rendered.get("parent_hw"), roi_bounds=rendered.get("roi"), fetch_origin=rendered.get("fetch_origin", (0, 0)),
        )
        if tiles["tiles_evaluated"] + tiles["tiles_skipped_empty"] != tiles["tiles"]:
            raise RuntimeError(f"tile count reconciliation failed: {tiles}")
        current = inference_coverage(
            rendered["stack"][start : start + depth], rendered, entry, tiles
        )
        coverage = current if coverage is None else coverage & current
        for name, value in maps.items():
            sums[name] = sums[name] + value if name in sums else value
    return {
        **{
            name: (value / len(rendered["starts"])).astype(np.float32)
            for name, value in sums.items()
        },
        "coverage": coverage,
    }


# ------------------------------------------------------------------------------------------
# Registration and geometry
# ------------------------------------------------------------------------------------------


def load_pieces(export: dict[str, Any], ref: dict[str, Any], manifest: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Reload every exported mesh from disk against its hashes and register it to the reference."""
    pieces = []
    for entry in export["exported"]:
        fitted_copy = run_dir / "meshes" / "fitted" / entry["piece"]
        shutil.copytree(entry["fitted_folder"], fitted_copy)
        fitted = tifxyz.load_verified(fitted_copy, entry["fitted_sha256"])
        sampling = tifxyz.load_verified(Path(entry["sampling_folder"]), entry["sampling_sha256"])
        for which, loaded in (("fitted", fitted), ("sampling", sampling)):
            bound = (loaded.mesh.meta.get("sample"), loaded.mesh.meta.get("scan"))
            if bound != (manifest["ct"]["sample_id"], manifest["ct"]["volume_id"]):
                raise SystemExit(f"{which} mesh {entry['piece']} is bound to {bound}")
        if fitted.mesh.grid_shape != sampling.mesh.grid_shape or sampling.mesh.meta.get("derived_from_sha256") != entry["fitted_sha256"]:
            raise SystemExit(f"sampling mesh {entry['piece']} does not derive from its fitted mesh")
        if fitted.mesh.quality is None or sampling.mesh.quality is None:
            raise SystemExit(f"mesh {entry['piece']} was reloaded without its quality.npy (LOCKED / INTERPOLATED)")
        pieces.append(
            {
                "name": entry["piece"],
                "fitted": fitted,
                "sampling": sampling,
                "cells": entry["cells"],
                "source": mesh_audit.source_id(sampling.mesh),
                "calibration": calibrate_piece(sampling.mesh, ref["ct"], manifest),
            }
        )
    # Every saved block now has a CT-only calibration and tile grid.
    registration, conventions = manifest["registration"], manifest["reference"]["conventions"]
    mesh = ref["mesh"].mesh
    normals, known = reg.reference_normals(
        mesh, normal_convention=conventions["normal"], normal_sign=conventions["normal_sign"]
    )
    ref_index = reg.ProjectionGrid.of(mesh)
    for piece in pieces:
        found = reg.match_reference_nodes(
            mesh,
            normals,
            known,
            piece["sampling"].mesh,
            search_distance=registration["search_distance_vox"],
            min_abs_cosine=registration["min_abs_normal_cosine"],
        )
        piece["match"] = found if found.ok.any() else None
        piece["winding"] = reg.winding_consistency(
            found, registration["winding_consistency_tolerance_vox"]
        )
        median = piece["winding"]["median_offset_vox"]
        if median is not None:
            median *= conventions["normal_sign"] * (
                1 if conventions["normal"] == "row_cross_col" else -1
            )
        piece["winding"].update(
            reg.fitted_winding_support(
                piece["fitted"].mesh,
                mesh,
                index=ref_index,
                search_distance=registration["search_distance_vox"],
                min_abs_cosine=registration["min_abs_normal_cosine"],
                tolerance=registration["winding_consistency_tolerance_vox"],
                median=median,
            )
        )
    return pieces


def register_crop(pieces: list[dict[str, Any]], ref: dict[str, Any], manifest: dict[str, Any]) -> tuple[reg.WindowMapping, list[int]]:
    """Map the scoring crop onto the fitted pieces; keep only pieces with enough registered pixels."""
    registration, crop = manifest["registration"], manifest["reference"]["crop"]
    kwargs = {
        "pixel_convention": manifest["reference"]["conventions"]["pixel"],
        "max_abs_offset": registration["same_winding_max_abs_offset_vox"],
        "max_cell_spread": registration["max_cell_spread_fitted_steps"],
    }
    rows, cols = tuple(crop["rows"]), tuple(crop["cols"])
    if any("face_support" not in p for p in pieces):
        audit_pieces(pieces, manifest)
    near = [index for index, piece in enumerate(pieces) if piece["match"] is not None]
    first = reg.window_mapping(
        ref["mesh"].mesh,
        [pieces[i]["match"] for i in near],
        [pieces[i]["source"] for i in near],
        rows,
        cols,
        face_supports=[pieces[i]["face_support"] for i in near],
        **kwargs,
    )
    owned = np.bincount(first.owner[first.owner >= 0], minlength=len(near))
    keep = [index for position, index in enumerate(near) if owned[position] >= registration["min_matched_px_per_piece"]]
    for piece in pieces:
        piece["registered_px_before_selection"], piece["contributes"] = 0, False
    for position, index in enumerate(near):
        pieces[index]["registered_px_before_selection"] = int(owned[position])
        pieces[index]["contributes"] = index in keep
    final = reg.window_mapping(
        ref["mesh"].mesh,
        [pieces[i]["match"] for i in keep],
        [pieces[i]["source"] for i in keep],
        rows,
        cols,
        face_supports=[pieces[i]["face_support"] for i in keep],
        **kwargs,
    )
    return final, keep


def audit_pieces(pieces: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    """3D area and distortion of every exported piece over counted faces only."""
    spec, voxel = manifest["geometry_audit"], manifest["ct"]["pixel_size_um"]
    seam_spec = {key: spec[key] for key in ("max_edge_deviation_vox", "min_edge_ratio", "max_edge_ratio")}
    seams = [mesh_audit.seam_edges(piece["fitted"].mesh, **seam_spec) for piece in pieces]
    reports = {p["name"]: {"contributes": p.get("contributes", False)} for p in pieces}
    for kind in ("sampling", "fitted"):
        meshes = [piece[kind].mesh for piece in pieces]
        masks = [
            mesh_audit.audit_mesh(mesh, voxel_um=voxel, seam_rows=r, seam_cols=c)[1]
            for mesh, (r, c) in zip(meshes, seams)
        ]
        supports = mesh_audit.face_union(
            meshes, masks, spec["duplicate_radius_vox"], spec["min_abs_normal_cosine"]
        )
        for piece, mesh, (r, c), support in zip(pieces, meshes, seams, supports):
            report, _ = mesh_audit.audit_mesh(
                mesh, voxel_um=voxel, seam_rows=r, seam_cols=c, support=support
            )
            reports[piece["name"]][kind + "_mesh"] = report
            if kind == "sampling":
                piece["face_support"] = support
    total = sum(r["sampling_mesh"]["area_cm2"]["counted"] for r in reports.values())
    return {"settings": spec, "pieces": reports, "counted_area_cm2_all_exported_pieces": total}


def candidate_region(
    piece: dict[str, Any], mapping: reg.WindowMapping, slot: int
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """The entire saved block has a single fixed inference and blind-panel grid."""
    if not (mapping.owner == slot).any():
        return None
    h, w = piece["calibration"]["parent_hw"]
    return (0, h), (0, w)


def to_canvas(image: np.ndarray, valid: np.ndarray, origin: tuple[int, int], mapping: reg.WindowMapping, slot: int, stride: float):
    """Values of a piece-region image at the crop pixels registered to that piece."""
    mine = mapping.owner == slot
    values, ok = reg.sample_image(image, valid, mapping.row[mine] * stride - origin[0], mapping.col[mine] * stride - origin[1])
    return mine, values, ok


def control_windows(ink: np.ndarray, supervised: np.ndarray, canvas_valid: np.ndarray, manifest: dict[str, Any]):
    """Known-text and blank windows on the reference canvas, by the sealed rule alone.

    Chosen from the labels and the mesh's validity, never by eye: the windows with the most
    supervised ink, then the ink-free windows with the most supervised blank pixels, all kept
    apart from the scoring crop and from each other.
    """
    spec, crop = manifest["controls"], manifest["reference"]["crop"]
    panel, rule = spec["panel_px"], spec["window_selection"]
    common = {"size": panel, "step": rule["lattice_px"], "margin": rule["min_separation_px"]}
    crop_roi = (crop["rows"][0], crop["rows"][1], crop["cols"][0], crop["cols"][1])

    maps = {
        "known_text_positive": (ink & supervised, canvas_valid),
        "blank_papyrus": (supervised & ~ink, canvas_valid & ~ink),
    }
    taken = [crop_roi]
    chosen: dict[str, list[dict[str, Any]]] = {kind: [] for kind in maps}
    # The whole windows get first pick (known text, then blank); the masked ones, shown through an
    # air-gap panel's mask so that a blotchy mask does not mark a panel as off-sheet (see main), are
    # chosen after them by the same rule. Every window keeps clear of all chosen before it.
    for masked, count_key in ((False, "count"), (True, "masked_count")):
        for kind, (score, allowed) in maps.items():
            for window in controls.select_windows(score, allowed, count=int(spec[kind][count_key]), exclude=taken, **common):
                chosen[kind].append({**window, "masked": masked})
                taken.append((window["row"], window["row"] + panel, window["col"], window["col"] + panel))
    return chosen["known_text_positive"], chosen["blank_papyrus"]


def owned_pixels(mapping: reg.WindowMapping, slot: int, stride: float, origin: tuple[int, int], shape_hw: tuple[int, int]) -> np.ndarray:
    """Pixels of a rendered piece region that the scoring crop registers to this piece.

    Blocks of one HerculeX piece overlap by 16 cells a side and regions carry a context margin,
    so neighbouring regions show the same strip of sheet. The registration gives every crop
    pixel to exactly one piece; this is that assignment seen from the piece's side, and what is
    counted once in the pooled air-gap metric.
    """
    mine = mapping.owner == slot
    y = np.rint(mapping.row[mine] * stride - origin[0]).astype(np.int64)
    x = np.rint(mapping.col[mine] * stride - origin[1]).astype(np.int64)
    inside = (y >= 0) & (y < shape_hw[0]) & (x >= 0) & (x < shape_hw[1])
    raster = np.zeros(shape_hw, dtype=bool)
    raster[y[inside], x[inside]] = True
    return controls.close_gaps(raster, 1)  # crop pixels land about one piece pixel apart


def masked_donor(donors, turn, valid, ink, blank, guard):
    """The air-gap panel a masked known-text window is shown through, or None (shown whole).

    Starting at this window's own turn and cycling through the bundle's air-gap panels in their
    cleared-fraction order, the first whose cleared mask keeps at least the sealed number of
    supervised ink and blank pixels, and the sealed share of the window's supervised ink, is
    taken. A reader who sees text there can then always be scored on labelled ink.
    """
    total = int((ink & valid).sum())
    for step in range(len(donors)):
        donor = donors[(turn + step) % len(donors)]
        shown = valid & donor["control"]["cleared"]
        kept_ink, kept_blank = int((ink & shown).sum()), int((blank & shown).sum())
        if (
            kept_ink >= guard["min_shown_supervised_ink_px"]
            and kept_blank >= guard["min_shown_supervised_blank_px"]
            and kept_ink >= guard["min_shown_ink_share_of_window"] * total
        ):
            return donor, {"kept_supervised_ink_px": kept_ink, "kept_supervised_blank_px": kept_blank,
                           "window_supervised_ink_px": total, "donors_tried": step + 1}
    return None, {"window_supervised_ink_px": total, "donors_tried": len(donors), "accepted": False}


# ------------------------------------------------------------------------------------------
# Blinded panels
# ------------------------------------------------------------------------------------------


def _nearest_index(y, x, panel):
    inside = (y >= 0) & (y < panel) & (x >= 0) & (x < panel)
    rows = np.minimum((y[inside] + 0.5).astype(np.intp), panel - 1)
    cols = np.minimum((x[inside] + 0.5).astype(np.intp), panel - 1)
    return inside, rows * panel + cols


def panel_label_pixels(ink, blank, y, x, panel, turn, *, negative=None) -> str:
    """Count each registered label at its nearest pixel in the selected tile, then orient for display.

    ``negative`` gives the tile coordinates of registered, rendered crop pixels without any ink
    label; they are counted the same way into the presumptive-negative map.
    """
    inside, index = _nearest_index(y, x, panel)

    def raster(chosen):
        counts = np.bincount(chosen, minlength=panel * panel)
        return turn.apply(counts.reshape(panel, panel).astype(np.uint32))

    maps = [raster(index[ink[inside]]), raster(index[blank[inside]])]
    if negative is not None:
        _, negative_index = _nearest_index(*negative, panel)
        maps.append(raster(negative_index))
    return blind_review.encode_label_pixels(*maps)


def add_panels(panels, key, maps_by_model, shown, *, panel_type, display, models, **info) -> None:
    """One blinded panel per model for a surface window, with its sealed key entry."""
    for model in models:
        image = blind_review.render_panel(
            maps_by_model[model]["forward"], shown, low=display["low"], high=display["high"], background=display["background_gray"]
        )
        panel_id = blind_review.new_panel_id()
        panels.append((panel_id, image))
        key.append({
            "panel_id": panel_id, "panel_type": panel_type, "model": model,
            "shown_fraction": float(shown.mean()),
            "probability_float32_sha256": baseline.array_sha256(maps_by_model[model]["forward"]),
            **info,
        })


# ------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage-dir", required=True, type=Path, help="sealed Stage 1 directory")
    parser.add_argument("--expected-freeze-digest", default=None, help="approved 64-hex Stage 1 freeze digest")
    parser.add_argument("--expected-commit", default=None, help="approved 40-hex git HEAD of this repository")
    parser.add_argument("--parity-receipt", type=Path, default=None, help="parity_receipt.json measured on this runtime")
    parser.add_argument("--herculex-root", type=Path, default=Path("/content/HerculeX"))
    parser.add_argument("--herculex-data", type=Path, default=Path("/content/herculex_data"), help="fresh single-volume root")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/outputs"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/content/checkpoints"))
    parser.add_argument(
        "--ct-cache-dir", type=Path, default=None,
        help="keep fetched level-0 CT chunks here, on local disk, so --resume does not stream them again",
    )
    parser.add_argument(
        "--custody-dir", type=Path, default=Path("/content/custody"),
        help="where the custody bundle (commitment, sealed key, private signer) is written; outside --out-dir",
    )
    parser.add_argument("--ct-cache-chunks", type=int, default=3000, help="CT chunks held in memory (2 MiB each)")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true", help="reuse this run's own HerculeX root and fit")
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB_DEFAULT)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--keep-bricks", action="store_true", help="keep HerculeX's fetched level-1 bricks")
    parser.add_argument("--zip", action="store_true", help="write FAT32-safe archive parts of the run and the fitted unit")
    parser.add_argument("--dry-run", action="store_true", help="verify the seal and print the plan; nothing else")
    args = parser.parse_args(argv)
    if args.expected_freeze_digest is not None and not baseline._HEX64_RE.fullmatch(args.expected_freeze_digest):
        parser.error("--expected-freeze-digest must be 64 lowercase hex characters")
    if args.expected_commit is not None and not baseline._HEX40_RE.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be 40 lowercase hex characters")
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < baseline.MIN_FREE_GB_FLOOR:
        parser.error(f"--min-free-gb must be finite and >= {baseline.MIN_FREE_GB_FLOOR}")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    # One read of the sampler can span about 80 chunks on the real geometry; below that it cannot run.
    if args.workers < 1 or args.ct_cache_chunks < MIN_CT_CACHE_CHUNKS:
        parser.error(f"--workers must be >= 1 and --ct-cache-chunks >= {MIN_CT_CACHE_CHUNKS}")
    if args.run_id is not None:
        try:
            baseline.validate_run_id(args.run_id)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # 1. The seal is verified before anything else is read, fetched or started.
    manifest, freeze = stage1.load_sealed(args.stage_dir)
    git_state = benchmark.git_freeze_state(args.stage_dir)
    if args.expected_freeze_digest and freeze["freeze_digest"] != args.expected_freeze_digest:
        raise SystemExit(f"Freeze digest mismatch: FREEZE.json has {freeze['freeze_digest']}, expected {args.expected_freeze_digest}")
    if args.expected_commit and git_state.get("head") != args.expected_commit:
        raise SystemExit(f"Git commit mismatch: HEAD is {git_state.get('head')}, expected {args.expected_commit}")
    checkout_error: str | None = None
    try:
        checkout_root = benchmark.verify_single_checkout(args.stage_dir, expected_paths=expected_code_paths())
        code_digests = stage1.code_file_digests(checkout_root)
        registry, registry_freeze = benchmark.load_frozen_manifest(checkout_root / manifest["inference"]["registry"])
    except (benchmark.FreezeError, stage1.Stage1Error) as exc:
        checkout_root, code_digests, registry, registry_freeze = None, {}, None, None
        checkout_error = str(exc)
    inference = manifest["inference"]
    if registry is not None:
        if registry_freeze["freeze_digest"] != inference["registry_freeze_digest"]:
            raise SystemExit("the checkpoint registry's freeze digest is not the one this stage pinned")
        for name in inference["models"]:
            if registry["checkpoints"][name]["sha256"] != inference["checkpoint_sha256"][name]:
                raise SystemExit(f"{name}: registry checkpoint SHA-256 differs from the one this stage pinned")
    problems = admission_problems(args, git_state, checkout_error)
    if manifest["manifest_format"] != 6:
        problems.append("execution requires the v6 review protocol")
    elif manifest["blind_review"]["instructions_sha256"] != blind_review.instructions_sha256():
        problems.append("the reader instructions in blind_review.py are not the ones this stage sealed")
    plan = stage_plan(manifest)

    if args.dry_run:
        # The parity receipt gets the same strict verification as a real run; what needs the
        # Colab runtime itself is listed, not claimed.
        parity = {"verified": False, "error": "--parity-receipt not supplied"}
        if args.parity_receipt and registry is not None:
            try:
                link = baseline.verify_parity_receipt(
                    args.parity_receipt, expected_freeze_digest=registry_freeze["freeze_digest"],
                    required_models=inference["models"], expected_checkpoints=registry["checkpoints"],
                    expected_code_sha256=benchmark.code_file_digests(checkout_root),
                )
                parity = {"verified": True, "gpu": link["gpu"], "effective_amp": link.get("verified_effective_amp")}
            except (benchmark.FreezeError, TypeError, ValueError, OSError, KeyError) as exc:
                parity = {"verified": False, "error": str(exc)}
                problems.append(f"invalid --parity-receipt: {exc}")
        elif args.parity_receipt:
            parity = {"verified": False, "error": "the checkpoint registry could not be loaded from this checkout"}
        print(json.dumps({
            "stage_id": manifest["stage_id"],
            "freeze_digest": freeze["freeze_digest"],
            "freeze_git_state": git_state,
            "single_checkout_verified": checkout_error is None,
            "code_sha256": code_digests,
            "plan": plan,
            "parity_receipt": parity,
            "admissible": not problems,
            "not_admissible_because": problems,
            "not_checked_by_dry_run": [
                "the live GPU against the parity receipt's GPU",
                "the HerculeX checkout, its locked interpreter and its kernel preflight",
                "disk space at the output, checkpoint and HerculeX targets and the data-root guard",
                "the pinned S3 inputs, checkpoints and CT inventory",
                "--custody-dir placement and any earlier issue under the same --run-id",
            ],
        }, indent=2, allow_nan=False))
        return 0

    # 2. Hard gates before PyTorch, S3, HerculeX or the filesystem.
    baseline.check_workstation_guard()
    if problems:
        raise SystemExit("Refusing to start Stage 1:\n  - " + "\n  - ".join(problems) + "\n(use --dry-run for local planning)")
    try:
        disk = storage.check_disk_guards(storage.load_storage_config())
    except ValueError as exc:
        raise SystemExit(f"{exc}\nOn Colab set VESUVIUS_DATA_DIR to a scratch folder outside the repository.") from exc
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped (vesuvius-lab doctor): {disk}")
    try:
        parity_link = baseline.verify_parity_receipt(
            args.parity_receipt, expected_freeze_digest=registry_freeze["freeze_digest"], required_models=inference["models"],
            expected_checkpoints=registry["checkpoints"], expected_code_sha256=benchmark.code_file_digests(checkout_root),
        )
    except (benchmark.FreezeError, TypeError, ValueError, OSError) as exc:
        raise SystemExit(f"Invalid --parity-receipt: {exc}") from exc

    # The run id names the reader's zip, so the default says nothing about the scroll or segment.
    run_id = baseline.validate_run_id(args.run_id or f"stage1-{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    out_root, ckpt_root = args.out_dir.resolve(), args.checkpoint_dir.resolve()
    run_dir = (out_root / run_id).resolve()
    if run_dir.parent != out_root:
        raise SystemExit(f"Resolved run directory {run_dir} escapes --out-dir {out_root}")
    custody_root = args.custody_dir.resolve()
    if custody_root == out_root or out_root in custody_root.parents:
        raise SystemExit(f"--custody-dir {custody_root} must lie outside --out-dir {out_root}")
    refuse_reissue(out_root, run_id)
    if any(path.exists() for path in custody_paths(custody_root, run_id).values()):
        raise SystemExit(f"Run id {run_id!r} already has a custody bundle under {custody_root}; use a new --run-id")
    disk_free = baseline.check_target_free_space_before_mkdir([out_root, ckpt_root, args.herculex_data.resolve()], args.min_free_gb)

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is not installed. This runner is meant for a Colab GPU runtime.") from exc
    if not torch.cuda.is_available():
        raise SystemExit("Stage 1 needs a CUDA GPU: for HerculeX's sheet kernel and for the parity-verified FP16 inference.")
    device = torch.device("cuda")
    live_gpu = torch.cuda.get_device_name(0)
    if live_gpu != parity_link["gpu"]:
        raise SystemExit(f"Target GPU mismatch: live GPU {live_gpu!r} != parity receipt GPU {parity_link['gpu']!r}. Re-run the parity check here.")

    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=bool(args.resume))
    for stale in ("reference", "meshes", "geometry", "pred", "ct"):
        shutil.rmtree(run_dir / stale, ignore_errors=True)  # only ever non-empty on --resume
    started_utc, wall_start = datetime.now(UTC).isoformat(), time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.perf_counter() - since, 1)
        print(f"[stage1] {name}: {timings[name]} s", flush=True)
        return time.perf_counter()

    # 3. HerculeX: pinned checkout, isolated root, and the CUDA NVRTC kernel BEFORE any CT brick.
    tick = time.perf_counter()
    session = HerculexSession(args, manifest, freeze, run_dir)
    if session.marker["resumed"] and not args.resume:
        raise SystemExit(f"{session.data} was already used by this run; pass --resume to continue it or use a fresh --herculex-data")
    preflight = session.preflight()
    tick = lap("herculex_preflight", tick)

    # 4. Reference inputs against their pins, then the coordinate / normal / layer-order pre-check.
    #    Reference data stays on this side: the HerculeX child receives only the CT selection.
    ref = open_reference(manifest, run_dir, args)
    conventions, crop = manifest["reference"]["conventions"], manifest["reference"]["crop"]
    canvas = tuple(manifest["reference"]["labels"]["shape"])
    ref["canvas_valid"] = stage1.canvas_validity(ref["mesh"].mesh, canvas, conventions["pixel"])
    ref["render_limits"] = stage1.render_limits(ref["mesh"].mesh, canvas, conventions["pixel"])
    measured = stage1.reference_checks(ref["mesh"].mesh, ref["ct"], ref["stack"], manifest)
    reference_criteria = stage1.evaluate_reference(manifest["acceptance"]["reference_parity"], measured)
    stage1.write_json(run_dir / "reference" / "precheck.json", {"measured": measured, "criteria": reference_criteria})
    failed = [c["criterion"] for c in reference_criteria if c["passed"] is not True]
    if failed:
        raise SystemExit(
            f"Reference pre-check failed ({failed}): a coordinate, normal-sign or layer-order error. "
            f"No fitted mesh was rendered. See {run_dir / 'reference' / 'precheck.json'}"
        )
    crop_window = (slice(*crop["rows"]), slice(*crop["cols"]))
    supervised, ink = ref["supervised"][crop_window], ref["ink"][crop_window] & ref["supervised"][crop_window]
    labelled_any = ref["ink"][crop_window]  # any ink label, supervised or not: never a presumptive negative
    blank = supervised & ~ink
    tick = lap("reference_precheck", tick)

    # 5. Checkpoints: pinned revision, SHA-256 against the sealed registry, parity-verified precision.
    #    Loaded before the fit, like everything else that does not need it: a failed download or a
    #    precision mismatch must not be found only after the fit has been paid for.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_args = argparse.Namespace(patch_size=None, allow_unexpected_keys=False, amp="auto")
    checkpoints, models = {}, {}
    for name in inference["models"]:
        checkpoints[name] = baseline.fetch_checkpoint(name, registry["checkpoints"][name], ckpt_root)
        if not checkpoints[name]["sha256_verified_against_freeze"]:
            raise SystemExit(f"{name}: checkpoint SHA-256 is not pinned in the registry")
        entry = baseline.load_model(name, checkpoints[name], registry, model_args, device)
        if entry["input_depth"] != manifest["sampling"]["model_depth"]:
            raise SystemExit(f"{name}: model reads {entry['input_depth']} layers, the stage declares {manifest['sampling']['model_depth']}")
        if entry["info"]["effective_amp"] != parity_link["verified_effective_amp"][name]:
            raise SystemExit(f"{name}: runtime precision differs from the parity-verified one")
        entry["batch_size"] = args.batch_size or max(1, min(32, (8 * 384 * 384) // entry["patch_size"] ** 2))
        entry["predict"] = baseline.make_predict(entry, device, inference["tta"])
        checkpoints[name]["model"] = entry["info"]
        models[name] = entry
    grids = [(entry["patch_size"], entry["stride"]) for entry in models.values()]
    depth = manifest["sampling"]["model_depth"]
    tick = lap("checkpoints", tick)

    def infer(rendered: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
        return {name: predict_maps(rendered, entry, entry["predict"], depth, args.workers) for name, entry in models.items()}

    def save(stem: str, maps_by_model: dict[str, dict[str, np.ndarray]], rendered: dict[str, Any]) -> dict[str, Any]:
        stack, starts = rendered["stack"], rendered["starts"]
        middle = stack[starts[len(starts) // 2] + depth // 2]
        origin = rendered.get("fetch_origin")
        if origin is not None:
            # A reference window's stack carries the tile context around the window; the image saved
            # beside the predictions is cut to the window itself, so the two overlay pixel for pixel.
            roi = rendered["roi"]
            middle = middle[roi[0] - origin[0] : roi[1] - origin[0], roi[2] - origin[1] : roi[3] - origin[1]]
        (run_dir / "ct").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(middle)).save(run_dir / "ct" / f"{stem}_window_centre.tif", format="TIFF")
        hashes = {
            "ct_stack_uint8_sha256": baseline.array_sha256(stack), "ct_stack_shape": list(stack.shape),
            "ct_stack_canvas_origin": None if origin is None else [int(origin[0]), int(origin[1])],
        }
        for model, maps in maps_by_model.items():
            for direction in ("forward", "reverse"):
                value = maps[direction]
                baseline.save_tiff(run_dir / "pred" / f"{stem}_{model}_{direction}.tif", value)
                hashes[f"{model}_{direction}_float32_sha256"] = baseline.array_sha256(value)
        return hashes

    # 6. Reference-mesh renders through this repository's own sampling: the crop, the known-text
    #    windows and the blank windows. None of it needs the fit, so the gate on the reference
    #    render is applied here: if the published mesh does not recover the known writing through
    #    this path, a fitted result could not be interpreted, and no fit is started.
    review, control_spec, accept = manifest["blind_review"], manifest["controls"], manifest["acceptance"]
    panel = review["panel_px"]
    threshold = accept["false_positive"]["threshold"]
    crop_roi = (crop["rows"][0], crop["rows"][1], crop["cols"][0], crop["cols"][1])
    rendered_reference = render_reference_window(ref, manifest, crop_roi, grids)
    reference_maps = infer(rendered_reference)
    outputs = {"reference_crop": save("reference_crop", reference_maps, rendered_reference)}
    reference_scores = {}
    for name in models:
        reference_scores[name] = stage1.score_crop(
            reference_probability=reference_maps[name]["forward"], candidate_probability=None, covered=None,
            ink=ink, supervised=supervised, threshold=threshold,
        )
        reference_scores[name]["reference_reverse_auc"] = metrics.roc_auc(reference_maps[name]["reverse"][supervised], ink[supervised])
    render_gate = [row for name in models for row in stage1.evaluate_reference_render(accept, name, reference_scores[name])]
    stage1.write_json(run_dir / "reference" / "render_gate.json", {"scores": reference_scores, "criteria": render_gate})
    failed = [c["criterion"] for c in render_gate if c["gating"] and c["passed"] is not True]
    if failed:
        raise SystemExit(
            f"Reference render gate failed ({failed}): the published mesh, rendered by this repository, does not "
            f"recover the known writing. No fit was started. See {run_dir / 'reference' / 'render_gate.json'}"
        )
    whole_ink, whole_blank = ref["ink"] & ref["supervised"], ref["supervised"] & ~ref["ink"]
    positive_windows, blank_windows = control_windows(ref["ink"], ref["supervised"], ref["canvas_valid"], manifest)
    reference_windows = []
    for kind, windows in (("known_text_positive", positive_windows), ("blank_papyrus", blank_windows)):
        for window in windows:
            roi = (window["row"], window["row"] + panel, window["col"], window["col"] + panel)
            rendered = render_reference_window(ref, manifest, roi, grids)
            maps = infer(rendered)
            stem = f"{kind}_r{window['row']}_c{window['col']}"
            outputs[stem] = save(stem, maps, rendered)
            reference_windows.append({
                "kind": kind, "window": window, "roi": roi, "valid": rendered["valid"], "points": rendered["points"],
                "maps": {name: {"forward": maps[name]["forward"]} for name in models},
            })
    torch.cuda.empty_cache()  # only the weights stay on the GPU while HerculeX uses it
    tick = lap("reference_renders", tick)

    # 7. Fit the one unit, then write the meshes that will be sampled.
    fit = session.fit()
    tick = lap("herculex_fit", tick)
    export = session.export(export_box(manifest), run_dir / "meshes" / "sampling")
    tick = lap("herculex_export", tick)

    # 8. Reload every mesh from disk, register to the reference, audit the geometry.
    pieces = load_pieces(export, ref, manifest, run_dir)
    audit = audit_pieces(pieces, manifest)
    mapping, keep = register_crop(pieces, ref, manifest)
    for piece in pieces:
        audit["pieces"][piece["name"]]["contributes"] = piece["contributes"]
    geometry_dir = run_dir / "geometry"
    geometry_dir.mkdir(parents=True, exist_ok=True)
    np.save(geometry_dir / "crop_owner.npy", mapping.owner)
    np.save(geometry_dir / "crop_offset_vox.npy", mapping.offset)
    np.save(geometry_dir / "crop_sources.npy", mapping.sources)
    stage1.write_json(geometry_dir / "audit.json", audit)
    tick = lap("registration_and_audit", tick)

    # 9. Fitted pieces, rendered from their reloaded sampling meshes; scored on the canvas.
    candidate_canvas = {name: {d: np.zeros(supervised.shape, dtype=np.float32) for d in ("forward", "reverse")} for name in models}
    covered = np.zeros(supervised.shape, dtype=bool)
    covered_locked = np.zeros(supervised.shape, dtype=bool)
    candidates = []
    for slot, index in enumerate(keep):
        piece = pieces[index]
        region = candidate_region(piece, mapping, slot)
        if region is None or not piece["calibration"]["evaluable"]:
            continue
        rendered = render_candidate(piece, ref, manifest, *region)
        stride = piece["sampling"].mesh.stride
        y, x = np.ogrid[region[0][0] : region[0][1], region[1][0] : region[1][1]]
        face_ok = piece["face_support"].at(*np.broadcast_arrays(y / stride, x / stride))
        rendered["surface_valid"] = rendered["valid"]
        rendered["valid"] = rendered["valid"] & face_ok
        rendered["stack"][:, ~rendered["valid"]] = 0
        maps = infer(rendered)
        outputs[f"candidate_{piece['name']}"] = save(f"candidate_{piece['name']}", maps, rendered)
        for name in models:
            for direction in ("forward", "reverse"):
                mine, values, ok = to_canvas(maps[name][direction], rendered["valid"], rendered["origin"], mapping, slot, stride)
                candidate_canvas[name][direction][mine] = values
        # Which registered crop pixels this region rendered is the same for every model and direction;
        # of those, which sit on cells the fit locked at all four nodes (nothing interpolated or bridged).
        ok &= piece["face_support"].at(mapping.row[mine], mapping.col[mine])
        covered[mine] = ok
        covered_locked[mine] = ok & reg.locked_landings(
            piece["sampling"].mesh, mapping.row[mine], mapping.col[mine]
        )
        turn = reg.display_orientation(piece["match"], ref["mesh"].mesh.stride, stride) or reg.Dihedral(False, False, False)
        piece.update({"orientation": rendered["orientation"], "depth_alignment": rendered["depth_alignment"],
                      "display_orientation": turn.to_json(), "region": [list(region[0]), list(region[1])]})
        candidates.append({
            "piece": piece, "slot": slot, "rendered": rendered, "maps": maps, "turn": turn, "stride": stride,
            "owned": owned_pixels(mapping, slot, stride, rendered["origin"], rendered["valid"].shape),
        })

    # Fitted panels: whole tiles inside each turned region (none overhangs, none overlaps another of
    # its region), kept if enough of the tile rendered, ranked by the labelled pixels they hold.
    tiles = []
    for cand in candidates:
        mine = (mapping.owner == cand["slot"]) & supervised & covered
        rendered = cand["rendered"]
        y = mapping.row[mine] * cand["stride"] - rendered["origin"][0]
        x = mapping.col[mine] * cand["stride"] - rendered["origin"][1]
        # Presumptive negatives: registered, rendered crop pixels of this piece with no ink label.
        eligible = (mapping.owner == cand["slot"]) & covered & ~labelled_any
        ny = mapping.row[eligible] * cand["stride"] - rendered["origin"][0]
        nx = mapping.col[eligible] * cand["stride"] - rendered["origin"][1]
        for ty, tx in stage1.tiles_inside(rendered["valid"].shape, panel):
            inside = (y >= ty) & (y < ty + panel) & (x >= tx) & (x < tx + panel)
            n_inside = (ny >= ty) & (ny < ty + panel) & (nx >= tx) & (nx < tx + panel)
            tiles.append(
                {
                    "cand": cand,
                    "origin": (ty, tx),
                    "supervised_px": int(inside.sum()),
                    "shown_fraction": float(
                        stage1.extract_tile(rendered["valid"], ty, tx, panel, False).mean()
                    ),
                    "y": y[inside] - ty,
                    "x": x[inside] - tx,
                    "ink": ink[mine][inside],
                    "blank": blank[mine][inside],
                    "negative_y": ny[n_inside] - ty,
                    "negative_x": nx[n_inside] - tx,
                }
            )
    tiles = sorted(
        (
            t for t in tiles
            if t["supervised_px"] >= review["min_supervised_px_per_candidate_panel"]
            and t["shown_fraction"] >= review["min_shown_fraction_per_candidate_panel"]
        ),
        key=lambda t: (-t["supervised_px"], t["cand"]["piece"]["name"], t["origin"]),
    )[: review["max_candidate_panels"]]
    panels: list[tuple[str, np.ndarray]] = []
    key: list[dict[str, Any]] = []
    air_sources = []
    for tile in tiles:
        cand, (ty, tx) = tile["cand"], tile["origin"]
        turn, rendered = cand["turn"], cand["rendered"]

        def tile_of(array, fill, turn=turn, ty=ty, tx=tx):
            return turn.apply(stage1.extract_tile(array, ty, tx, panel, fill))

        turned = {name: {"forward": tile_of(cand["maps"][name]["forward"], 0.0)} for name in models}
        shown = tile_of(rendered["valid"], False)
        owned = tile_of(cand["owned"], False)
        points = tile_of(rendered["points"], 0.0)
        normals = tile_of(rendered["normals"], 0.0)
        panel_valid = stage1.extract_tile(rendered["surface_valid"], ty, tx, panel, False)
        area = cand["piece"]["face_support"].window_area((ty, tx), panel_valid, cand["stride"])
        add_panels(
            panels,
            key,
            turned,
            shown,
            panel_type="candidate",
            display=review["display"],
            models=review["models_in_bundle"],
            surface=cand["piece"]["name"],
            tile_origin_in_saved_piece=[ty, tx],
            display_orientation=turn.to_json(),
            registered_supervised_px=tile["supervised_px"],
            owned_fraction_of_shown=float((shown & owned).sum() / max(int(shown.sum()), 1)),
            label_pixels=panel_label_pixels(
                tile["ink"], tile["blank"], tile["y"], tile["x"], panel, turn,
                negative=(tile["negative_y"], tile["negative_x"]),
            ),
            area_cm2=area * (manifest["ct"]["pixel_size_um"] * 1e-4) ** 2,
        )
        mesh = cand["piece"]["sampling"].mesh
        block_row, block_col = mesh.meta.get("block", (0, 0))
        pixel_y = int(block_row * mesh.stride) + ty + np.arange(panel, dtype=np.int64)
        pixel_x = int(block_col * mesh.stride) + tx + np.arange(panel, dtype=np.int64)
        air_sources.append(
            {
                "source_id": cand["piece"]["source"],
                "grid_pixels": turn.apply((pixel_y[:, None] << 32) | pixel_x[None, :]),
                "surface": f"fitted {cand['piece']['name']}",
                "origin": [ty, tx],
                "points": points,
                "normals": normals,
                "valid": shown,
                "owned": owned,
            }
        )
    tick = lap("fitted_renders", tick)

    # 10. True off-sheet controls: each fitted panel's surface moved into the air gap and verified.
    air_spec = control_spec["air_gap"]
    air_from_reference = not air_sources
    if air_from_reference:
        # render_reference_window returns the crop's own points and normals, already cut to the ROI
        for ty, tx in stage1.panel_tiles(supervised.shape, panel):
            box = (slice(None), slice(ty, ty + panel), slice(tx, tx + panel))
            air_sources.append({
                "surface": "reference mesh (no fitted panel qualified)", "origin": [ty, tx],
                "points": rendered_reference["points"][box], "normals": rendered_reference["normals"][box],
                "valid": rendered_reference["valid"][box[1:]], "owned": np.ones((panel, panel), dtype=bool),
            })
    air_metrics = {name: {"cleared_px": 0, "at_or_above": 0, "sum": 0.0} for name in models}
    built = []
    claimed = (set(), set())
    source_grids = {}
    for number, source in enumerate(air_sources):
        control = build_air_gap(ref["ct"], source["points"], source["normals"], source["valid"], manifest)
        maps = infer(control)
        outputs[f"air_gap_{number}"] = save(f"air_gap_{number}", maps, control)
        # Panels of neighbouring blocks show the same strip of sheet; a pixel is counted in the pooled
        # metric only under the block that owns it, so no place in the air is counted twice.
        scored = control["scored"] & source["owned"]
        unique = stage1.claim_air_pixels(
            source["points"],
            control["centres"],
            scored,
            claimed,
            grid_pixels=source.get("grid_pixels"),
            claimed_grid=source_grids.setdefault(source.get("source_id"), set()),
        )
        for name in models:
            values = maps[name]["forward"][unique & maps[name]["coverage"]]
            if name == inference["primary_model"]:
                primary_count = values.size
            air_metrics[name]["cleared_px"] += int(values.size)
            air_metrics[name]["at_or_above"] += int((values >= threshold).sum())
            air_metrics[name]["sum"] += float(values.sum())
        evaluated = np.logical_and.reduce([maps[name]["coverage"] for name in models])
        control["cleared"] &= evaluated
        control["info"]["cleared_fraction"] = float(control["cleared"].mean())
        built.append(
            {
                "number": number,
                "source": source,
                "control": control,
                "maps": maps,
                "scored_px": int(primary_count),
            }
        )
    # Every control counts towards the pooled pixel metric. The reader's bundle takes the clearest ones.
    ranked = sorted(built, key=lambda item: (-item["control"]["info"]["cleared_fraction"], item["number"]))
    bundle_air = [
        item for item in ranked[: air_spec["count"]]
        if item["control"]["info"]["cleared_fraction"] >= air_spec["min_cleared_fraction_for_panel"]
    ]
    in_bundle = {item["number"] for item in bundle_air}
    air_reports = []
    for item in built:
        source, control = item["source"], item["control"]
        air_reports.append({
            "source": source["surface"], "origin": source["origin"], "in_bundle": item["number"] in in_bundle,
            "scored_px": item["scored_px"], "scored_px_before_ownership": int(control["scored"].sum()), **control["info"],
        })
        if item["number"] in in_bundle:
            add_panels(
                panels, key, item["maps"], control["cleared"], panel_type="air_gap", display=review["display"],
                models=review["models_in_bundle"], surface=source["surface"], tile_origin=source["origin"],
                air_gap_number=item["number"], label_pixels=None, control=control["info"],
            )
    air_summary = {
        name: {
            "cleared_px": m["cleared_px"],
            "fraction_at_or_above_threshold": m["at_or_above"] / m["cleared_px"] if m["cleared_px"] else None,
            "mean_probability": m["sum"] / m["cleared_px"] if m["cleared_px"] else None,
        }
        for name, m in air_metrics.items()
    }
    tick = lap("air_gap_controls", tick)

    # 11. Panels of the reference windows, last: a masked window is shown through the cleared mask of
    #     one of the bundle's air-gap panels (the k-th masked window takes the k-th, cycling), so that
    #     a blotchy mask does not mark a panel as off-sheet. Its label grid counts only what is shown.
    #     A masked known-text window only takes a donor whose mask keeps its labels evaluable
    #     (controls.window_selection.masked_known_text_donor); otherwise it is shown whole.
    donor_guard = control_spec["window_selection"]["masked_known_text_donor"]
    masked_so_far = 0
    for entry in reference_windows:
        window, roi = entry["window"], entry["roi"]
        box = (slice(roi[0], roi[1]), slice(roi[2], roi[3]))
        shown, like, guarded = entry["valid"], None, None
        if window["masked"] and bundle_air:
            turn, masked_so_far = masked_so_far, masked_so_far + 1
            if entry["kind"] == "known_text_positive":
                donor, guarded = masked_donor(
                    bundle_air, turn, entry["valid"], whole_ink[box], whole_blank[box], donor_guard
                )
            else:
                donor = bundle_air[turn % len(bundle_air)]
            if donor is not None:
                shown, like = shown & donor["control"]["cleared"], donor["number"]
        add_panels(
            panels, key, entry["maps"], shown, panel_type=entry["kind"], display=review["display"], models=review["models_in_bundle"],
            surface="reference mesh", canvas_window=list(roi), selection_score_px=window["score_px"], masked_like_air_gap=like,
            masked_donor_guard=guarded,
            label_pixels=blind_review.encode_label_pixels(
                whole_ink[box] & shown, whole_blank[box] & shown, shown & ~ref["ink"][box]
            ),
            supervised_blank_fraction=float(whole_blank[box].mean()),
            area_cm2=mesh_audit.window_area_cm2(entry["points"], shown, manifest["ct"]["pixel_size_um"]),
        )

    # 12. Scores and the pre-declared acceptance.
    scores, criteria = (
        {},
        [
            *reference_criteria,
            stage1.evaluate_calibration(pieces),
            *stage1.evaluate_winding(accept, pieces),
        ],
    )
    region = supervised & covered
    for name in models:
        scores[name] = stage1.score_crop(
            reference_probability=reference_maps[name]["forward"],
            candidate_probability=candidate_canvas[name]["forward"] if candidates else None,
            covered=covered if candidates else None, ink=ink, supervised=supervised, threshold=threshold,
        )
        scores[name]["reference_reverse_auc"] = reference_scores[name]["reference_reverse_auc"]
        scores[name]["candidate_reverse_auc_on_covered"] = (
            metrics.roc_auc(candidate_canvas[name]["reverse"][region], ink[region]) if region.any() else None
        )
        scores[name]["reference_descriptive"] = metrics.score_segment(reference_maps[name]["forward"], ink, supervised)
        # Descriptive, not gating: the fitted scores again over locked cells only.
        scores[name]["candidate_on_locked_cells"] = stage1.score_crop(
            reference_probability=reference_maps[name]["forward"], candidate_probability=candidate_canvas[name]["forward"],
            covered=covered_locked, ink=ink, supervised=supervised, threshold=threshold,
        )["candidate"] if candidates else None
        criteria += stage1.evaluate_model(accept, name, scores[name], air_summary[name])
    acceptance = stage1.summarize(criteria)
    acceptance["note"] = "Pixel-level criteria only. Stage 1 also needs validated blind verdicts (verdict-score)."

    # 13. Blinded bundle (reader's zip beside the run directory; key inside it; commitment beside both)
    # and the run's single custody folder, which alone holds the private signer.
    bundle_report, issuance = None, None
    issued = bundle_paths(out_root, run_id)
    if panels:
        custody = create_custody(custody_root, run_id)
        signer, public = custody["signer"], custody["public"]
        bundle = blind_review.write_bundle(
            issued["bundle"],
            panels,
            bundle_id=blind_review.new_panel_id(),
            pixel_size_um=review["pixel_size_um"],
            binding={k: freeze[k] for k in ("stage_id", "freeze_digest")},
            public_key=public,
        )
        commitment = blind_review.write_key(
            issued["key"], issued["commitment"], bundle=bundle, entries=key,
            extra={"run_id": run_id, "stage_id": manifest["stage_id"], "freeze_digest": freeze["freeze_digest"],
                   "display": review["display"], "localization_scorer": review["localization_scorer"]},
        )
        counts = {kind: sum(1 for entry in key if entry["panel_type"] == kind) for kind in blind_review.PANEL_TYPES}
        issuance = issue_custody(issued, custody, run_id, bundle)
        bundle_report = {
            "bundle_sha256": bundle["sha256"], "key_sha256": commitment["key_sha256"], "panels_by_type": counts,
            "custody_statement_sha256": issuance["statement_sha256"],
        }

    # 14. Reports (all written with allow_nan=False).
    inventory_path = stage1.write_json(run_dir / "ct_read_inventory.json", ref["ct"].inventory())
    piece_reports = [
        {
            key_: piece.get(key_)
            for key_ in (
                "name",
                "cells",
                "calibration",
                "winding",
                "registered_px_before_selection",
                "contributes",
                "orientation",
                "depth_alignment",
                "display_orientation",
                "region",
            )
        }
        | {
            "source": list(piece["source"]),
            "fitted_sha256": piece["fitted"].file_sha256,
            "sampling_sha256": piece["sampling"].file_sha256,
            "sampling_content_sha256": piece["sampling"].content_sha256,
            "sampling_support": piece["sampling"].mesh.meta.get("sampling_support"),
            "normal_agrees_with_reference": piece["winding"].get("normal_agreement_sign"),
        }
        for piece in pieces
    ]
    metrics_payload = {
        "stage_id": manifest["stage_id"], "run_id": run_id, "freeze_digest": freeze["freeze_digest"],
        "reference_precheck": measured,
        "registration": {
            "pieces_exported": len(pieces), "pieces_contributing": [pieces[i]["name"] for i in keep],
            "crop_px_registered": int((mapping.owner >= 0).sum()),
            "crop_px_rendered": int(covered.sum()),
            "crop_px_rendered_on_locked_cells": int(covered_locked.sum()),
            "crop_px_duplicate_sources": int((mapping.sources >= 2).sum()),
            "offset_vox_percentiles_5_50_95": (
                [float(v) for v in np.percentile(mapping.offset[mapping.owner >= 0], (5, 50, 95))]
                if (mapping.owner >= 0).any() else None
            ),
        },
        "pieces": piece_reports,
        "geometry_audit": audit,
        "scores": scores,
        "air_gap": {"from_reference_mesh": air_from_reference, "pooled": air_summary, "controls": air_reports},
        "known_text_windows": positive_windows, "blank_windows": blank_windows,
        "outputs_sha256": outputs,
    }
    metrics_path = stage1.write_json(run_dir / "metrics.json", metrics_payload)
    stage1.write_json(run_dir / "acceptance.json", acceptance)
    receipt = {
        "run_id": run_id, "stage_id": manifest["stage_id"], "freeze_digest": freeze["freeze_digest"],
        "expected_freeze_digest": args.expected_freeze_digest, "expected_commit": args.expected_commit,
        "seal_verified_before_any_candidate_output": True,
        "freeze_git_state": git_state, "repo_head": git_state["head"], "code_sha256": code_digests,
        "hardware_parity": parity_link,
        "disk": {"doctor": disk, "free_gb_before_run": disk_free},
        "herculex": {
            **session.receipt(),
            "preflight": preflight,
            "fit": {name: {k: v for k, v in report.items() if k != "traceback"} for name, report in fit.items()},
            "export": {k: v for k, v in export.items() if k != "exported"},
            "exported_pieces": [{k: e[k] for k in ("piece", "fitted_sha256", "sampling_sha256", "cells")} for e in export["exported"]],
        },
        "reference_inputs": ref["verified"],
        "ct_read_inventory": {**ref["ct"].inventory_digest(), "file": inventory_path.name, "file_sha256": storage.sha256_file(inventory_path)},
        "checkpoints": checkpoints,
        "plan": plan,
        "blinded_bundle": bundle_report,
        "air_gap_controls_from_reference_mesh": air_from_reference,  # True: no fitted panel qualified, see metrics.json
        "acceptance": {k: acceptance[k] for k in ("all_gating_criteria_passed", "failed_gating_criteria", "unevaluable_gating_criteria")},
        "metrics_sha256": storage.sha256_file(metrics_path),
        "human_interaction": "none during the run (launch only); no manual editing of any mesh, render or label",
        "started_utc": started_utc, "finished_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - wall_start, "seconds": timings,
        "argv": sys.argv[1:] if argv is None else list(argv),
        "environment": {
            "python": sys.version, "platform": platform.platform(), "packages": baseline.package_versions(),
            "gpu": live_gpu, "cuda": torch.version.cuda,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        },
    }
    if bundle_report:
        receipt = stage1.sign_artifact(stage1.jsonable(receipt), signer)
    stage1.write_json(run_dir / "run_receipt.json", receipt)
    print(f"[out] {run_dir}", flush=True)
    print(f"[out] pixel-level gating criteria passed: {acceptance['all_gating_criteria_passed']} "
          f"(failed {acceptance['failed_gating_criteria']}, unevaluable {acceptance['unevaluable_gating_criteria']})", flush=True)
    if bundle_report:
        print(f"[out] {issued['bundle']}  -> readers get this zip and nothing else", flush=True)
    return export_run(
        run_dir, Path(fit["pieces"]["unit_folder"]), issued if bundle_report else None, custody_root,
        manifest["outputs"]["archive_part_max_bytes"] if args.zip else None,
        statement_sha256=issuance["statement_sha256"] if issuance else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
