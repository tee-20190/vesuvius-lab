"""CPU-only coverage ceiling for the PHerc0841 U5 retrieval evaluation (no CT, no model).

Before a registered GPU run is paid for, this answers one question from geometry alone: can the
archived HerculeX export reach the coverage floors frozen in the evaluation spec at all? It runs
the frozen evaluator's own projection and canvases with model support set to its maximum
(``vesuvius_lab.coverage_ceiling``), so the figures are upper bounds on the registered run.

Nothing is tuned here. Every tolerance and floor is read from the sealed evaluation spec, and
the decision rule is read from a sealed, committed pre-registration that also pins the inputs:

    uv run --with "zarr>=3" python scripts/u5_coverage_ceiling.py

Refuses to run unless the pre-registration and the code are committed and every pinned digest
(evaluation spec, frozen evaluator files, this script, the export archive and its marker, the
reference manifest, the label inventories on S3) matches. Each mesh is checked against the
export marker as it is read. Outputs go to ``<data_root>/outputs/<run_id>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from io import BytesIO
from itertools import groupby
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image

try:
    from vesuvius_lab import benchmark, coverage_ceiling, retrieval_eval, storage, tifxyz
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Run as `python scripts/u5_coverage_ceiling.py` from the repo root after "
        f"`pip install --no-deps -e .`\n({exc})"
    ) from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREREG = Path("configs/evals/pherc0841_u5_coverage_ceiling/prereg.json")
CEILING_CODE_FILES = ("src/vesuvius_lab/coverage_ceiling.py", "scripts/u5_coverage_ceiling.py")
MARKER_MEMBER = "fit/unit_export_done.json"
MESH_PARENT = "meshes/sampling"

ReferenceLoader = Callable[[list[dict[str, Any]], Path, str], tuple[list[Any], dict[str, Any]]]


class CeilingRefused(RuntimeError):
    """A pinned input or the registration state does not match: nothing was computed."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    p.add_argument("--export-archive", type=Path, default=None, help="default: path in the prereg")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <data_root>/outputs")
    p.add_argument("--run-id", default=None)
    p.add_argument(
        "--exploratory",
        action="store_true",
        help="Allow an uncommitted checkout. The result is marked unregistered and decides nothing.",
    )
    return p.parse_args(argv)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CeilingRefused(message)


def read_export_marker(archive: Path) -> tuple[dict[str, Any], str]:
    """The export's ``unit_export_done.json`` and the SHA-256 of its bytes."""
    with tarfile.open(archive, "r:gz") as tar:
        try:
            raw = tar.extractfile(tar.getmember(MARKER_MEMBER)).read()
        except KeyError as exc:
            raise CeilingRefused(f"{archive}: no {MARKER_MEMBER} in the archive") from exc
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _float_grid(raw: bytes, name: str) -> np.ndarray:
    with Image.open(BytesIO(raw)) as image:
        if image.mode != "F":
            raise CeilingRefused(f"{name}: expected a 32-bit float TIFF, got mode {image.mode!r}")
        return np.array(image, dtype=np.float32)


def iter_export_meshes(
    archive: Path, entries: dict[str, dict[str, Any]], seen: set[str]
) -> Iterator[tuple[dict[str, Any], tifxyz.Tifxyz]]:
    """Every listed mesh of the archive, each checked against its ``content_sha256``.

    The content digest covers shape, stride, positions, validity and quality, so a mesh that
    passes is the mesh ``tifxyz.read_tifxyz`` would return for the extracted folder.
    """
    with tarfile.open(archive, "r|gz") as tar:
        files_only = (member for member in tar if member.isfile())
        for folder, members in groupby(files_only, key=lambda m: PurePosixPath(m.name).parent):
            if folder.parent.as_posix() != MESH_PARENT:
                continue
            name = folder.name
            files = {PurePosixPath(m.name).name: tar.extractfile(m).read() for m in members}
            _require(name in entries, f"{archive}: mesh {name!r} is not listed in the export marker")
            _require(name not in seen, f"{archive}: mesh {name!r} appears twice")
            meta = json.loads(files["meta.json"])
            xyz = np.stack([_float_grid(files[plane], f"{name}/{plane}") for plane in tifxyz.COORDINATE_FILES])
            quality = (
                np.load(BytesIO(files["quality.npy"]), allow_pickle=False)
                if "quality.npy" in files
                else None
            )
            mesh = tifxyz.Tifxyz(
                xyz=xyz,
                valid=tifxyz.validity_of(xyz),
                stride=tifxyz.stride_of(meta),
                meta=meta,
                quality=quality,
            )
            digest = tifxyz.content_sha256(mesh)
            expected = str(entries[name].get("content_sha256") or "").lower()
            _require(
                digest == expected,
                f"{archive}: mesh {name!r} content {digest[:12]} != marker {expected[:12]}",
            )
            seen.add(name)
            yield entries[name], mesh


def load_s3_references(
    ref_specs: list[dict[str, Any]], cache_root: Path, volume_id: str
) -> tuple[list[Any], dict[str, Any]]:
    """Reference meshes and labels through the frozen runner's loader, into a fresh cache.

    The label arrays are checked against the manifest's pinned S3 inventories before and after
    the read, the check the frozen loader itself omits.
    """
    import colab_blackwell_baseline as baseline
    import colab_blind_retrieval_eval as runner

    runner._require_zarr_v3()
    _require(not cache_root.exists(), f"{cache_root} already exists: the reference cache must be fresh")

    def inventories(phase: str) -> dict[str, Any]:
        verified = {}
        for seg in ref_specs:
            ident = f"{seg['sample_id']}/{seg['long_id']}"
            pinned = (seg.get("labels") or {}).get("inventory")
            _require(bool(pinned), f"{ident}: the manifest pins no label inventory")
            verified[ident] = baseline._verify_label_inventories(
                seg["labels"]["uri"].rstrip("/"), pinned, ident, phase
            )
        return verified

    before = inventories("pre")
    references = runner._download_post_hoc_references(ref_specs, cache_root, target_volume_id=volume_id)
    after = inventories("post")
    receipts: dict[str, Any] = {}
    for seg in ref_specs:
        ident = f"{seg['sample_id']}/{seg['long_id']}"
        folder = cache_root / str(seg["long_id"])
        receipts[ident] = {
            "label_inventory_pre": before[ident],
            "label_inventory_post": after[ident],
            "files_sha256": {
                path.relative_to(folder).as_posix(): storage.sha256_file(path)
                for path in sorted(folder.rglob("*"))
                if path.is_file()
            },
        }
    return references, receipts


def verify_bindings(prereg: dict[str, Any], prereg_path: Path, *, exploratory: bool) -> dict[str, Any]:
    """Check every pinned identity that does not need the network. Raises ``CeilingRefused``."""
    binds = prereg["binds"]
    spec_path = REPO_ROOT / binds["eval_spec_path"]
    bundle = retrieval_eval.load_verified_eval_spec_bundle(spec_path)
    spec = bundle["spec"]
    _require(
        bundle["freeze_digest"] == binds["eval_spec_freeze_digest"],
        f"evaluation spec freeze {bundle['freeze_digest']} != pre-registered {binds['eval_spec_freeze_digest']}",
    )
    approved = spec["approved_code_sha256"]
    frozen_now = retrieval_eval.retrieval_code_digests(REPO_ROOT, sorted(approved))
    changed = sorted(rel for rel in approved if frozen_now[rel] != approved[rel])
    _require(not changed, f"frozen evaluator files differ from the evaluation spec: {changed}")
    ceiling_now = retrieval_eval.retrieval_code_digests(REPO_ROOT, CEILING_CODE_FILES)
    _require(
        ceiling_now == binds["ceiling_code_sha256"],
        f"ceiling code differs from the pre-registration: {ceiling_now}",
    )
    manifest_path = REPO_ROOT / spec["reference_manifest"]["path"]
    _, manifest_freeze = benchmark.load_frozen_manifest(manifest_path)
    _require(
        manifest_freeze["freeze_digest"] == spec["reference_manifest"]["freeze_digest"],
        "reference manifest freeze does not match the evaluation spec",
    )
    git = retrieval_eval.git_eval_spec_state(prereg_path)
    registered = git["state"] == "committed"
    _require(
        registered or exploratory,
        f"pre-registration or code is not committed ({git['detail']}); commit first, or pass "
        "--exploratory for a result that decides nothing",
    )
    return {
        "spec": spec,
        "spec_path": spec_path,
        "manifest_path": manifest_path,
        "eval_spec_freeze_digest": bundle["freeze_digest"],
        "manifest_freeze_digest": manifest_freeze["freeze_digest"],
        "frozen_code_sha256": frozen_now,
        "ceiling_code_sha256": ceiling_now,
        "git": git,
        "registered": registered,
    }


def protocol_of(spec: dict[str, Any]) -> dict[str, Any]:
    """The geometry settings of the frozen evaluation, exactly as its runner applies them."""
    protocol = spec["protocol"]
    z_range = spec.get("u5_z_range") or (spec.get("target") or {}).get("u5_z_range")
    max_distance = float(protocol["max_ref_distance_vox"])
    return {
        "z_range": (float(z_range[0]), float(z_range[1])) if z_range else None,
        "max_distance_vox": max_distance,
        "max_cell_spread": float(protocol["max_cell_spread"]),
        "normal_convention": str(protocol["normal_convention"]),
        "pixel_convention": str(protocol["pixel_convention"]),
        "min_piece_area_cm2": float(protocol["min_overlap_piece_area_cm2"]),
        "min_matched_px": int(protocol["min_matched_px_streaming_filter"]),
        # colab_blind_retrieval_eval.main: bbox_pad_vox = max(16.0, max_ref_distance_vox)
        "bbox_pad_vox": max(16.0, max_distance),
    }


def render_result(result: dict[str, Any]) -> str:
    ceiling, verdict = result["ceiling"], result["verdict"]
    holes, profile = result["splat_holes"], result["node_profile"]
    status = "registered" if result["registered"] else "EXPLORATORY (decides nothing)"
    yes_no = {True: "yes", False: "NO"}
    lines = [
        f"# U5 coverage ceiling: {verdict['verdict']}",
        "",
        f"Run `{result['run_id']}`, {status}, commit `{result['git']['head']}`.",
        "",
        "| Gate | Frozen floor | Ceiling as counted | Reachable | Holes closed | Reachable |",
        "|---|---|---|---|---|---|",
    ]
    for check in verdict["checks"]:
        cells = (
            check["gate"],
            check["floor"],
            check["ceiling"],
            yes_no[check["reachable"]],
            check["closed"],
            yes_no[check["reachable_closed"]],
        )
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    offsets = f"{ceiling['median_sheet_offset_vox']} / {ceiling['p90_sheet_offset_vox']}"
    lines += [
        "",
        f"Pieces: {result['pieces']}",
        f"Median / p90 sheet offset of covered pixels: {offsets} voxels (reported, not gating).",
        "",
        "## Diagnostics (never gating)",
        "",
        f"Whole-sheet coverage, as counted and with rounding holes closed: {holes['whole_u5']}",
        f"Supervised coverage, same two counts: {holes['supervised_u5']}",
    ]
    if profile is not None:
        within = profile["whole_u5_coverage_within_vox"]
        lines += [
            f"Reference nodes with a fitted surface within N voxels, whole sheet: {within}",
            f"Same, supervised nodes: {profile['supervised_u5_coverage_within_vox']}",
            f"Signed offset along the reference normal: {profile['signed_offset_vox']}",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, *, load_references: ReferenceLoader = load_s3_references) -> int:
    args = parse_args(argv)
    disk = storage.check_disk_guards(storage.load_storage_config())
    if not disk["ok"]:
        raise SystemExit(f"Disk safety guard tripped: {disk}")

    prereg_path = (REPO_ROOT / args.prereg).resolve() if not args.prereg.is_absolute() else args.prereg
    prereg = retrieval_eval.load_verified_eval_spec_bundle(prereg_path)["spec"]
    bound = verify_bindings(prereg, prereg_path, exploratory=args.exploratory)
    spec, binds = bound["spec"], prereg["binds"]
    target = spec["target"]

    archive = (args.export_archive or Path(binds["export_archive_path"])).resolve()
    _require(archive.is_file(), f"export archive not found: {archive}")
    archive_sha = storage.sha256_file(archive)
    _require(
        archive_sha == binds["export_archive_sha256"],
        f"export archive {archive_sha} != pre-registered {binds['export_archive_sha256']}",
    )
    marker, marker_sha = read_export_marker(archive)
    _require(
        marker_sha == binds["export_marker_sha256"],
        f"export marker {marker_sha} != pre-registered {binds['export_marker_sha256']}",
    )
    entries = {str(e["piece"]): e for e in marker["pieces"]}
    _require(
        (marker.get("sample_id"), marker.get("volume_id"), marker.get("unit"))
        == (target["scroll_id"], target["volume_id"], target["unit"]),
        f"export marker targets {marker.get('sample_id')}/{marker.get('volume_id')}/{marker.get('unit')}",
    )
    _require(
        len(entries) == len(marker["pieces"]) == int(marker["exported_count"]) == int(binds["export_piece_count"]),
        f"export marker lists {len(marker['pieces'])} pieces ({len(entries)} distinct), declares "
        f"{marker.get('exported_count')}, pre-registered {binds['export_piece_count']}",
    )

    out_root = (args.out_dir or storage.load_storage_config().data_root / "outputs").resolve()
    run_id = args.run_id or f"u5_coverage_ceiling-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    run_dir = out_root / run_id
    _require(not run_dir.exists(), f"{run_dir} already exists; choose a fresh --run-id")
    run_dir.mkdir(parents=True)

    ref_specs = retrieval_eval.load_manifest_reference_specs(bound["manifest_path"], target["scroll_id"])
    _require(bool(ref_specs), f"manifest lists no reference segments for {target['scroll_id']}")
    references, reference_receipts = load_references(ref_specs, run_dir / "refs", str(target["volume_id"]))

    started = time.perf_counter()

    def progress(count: int, name: str) -> None:
        if count % 250 == 0:
            print(f"[ceiling] {count}/{len(entries)} pieces ({time.perf_counter() - started:.0f} s)", flush=True)

    seen: set[str] = set()
    protocol = protocol_of(spec)
    report = coverage_ceiling.geometry_ceiling(
        iter_export_meshes(archive, entries, seen), references, progress=progress, **protocol
    )
    _require(seen == set(entries), f"{len(set(entries) - seen)} listed meshes are missing from the archive")
    evaluator = report.pop("_evaluator")
    verdict = coverage_ceiling.judge_floors(report, spec)

    piece_records = report.pop("piece_records")
    result = {
        "schema": "u5_coverage_ceiling_v1",
        "run_id": run_id,
        "finished_utc": datetime.now(UTC).isoformat(),
        "registered": bound["registered"],
        "prereg_spec_id": prereg["spec_id"],
        "decision_rule": prereg["decision_rule"],
        "verdict": verdict,
        "protocol": {**protocol, "z_range": list(protocol["z_range"]) if protocol["z_range"] else None},
        **report,
        "inputs": {
            "eval_spec_freeze_digest": bound["eval_spec_freeze_digest"],
            "manifest_freeze_digest": bound["manifest_freeze_digest"],
            "export_archive_sha256": archive_sha,
            "export_marker_sha256": marker_sha,
            "export_pieces_verified": len(seen),
            "references": reference_receipts,
            "frozen_code_sha256": bound["frozen_code_sha256"],
            "ceiling_code_sha256": bound["ceiling_code_sha256"],
        },
        "git": bound["git"],
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    (run_dir / "pieces.json").write_text(json.dumps(piece_records, indent=1), encoding="utf-8")
    (run_dir / "RESULT.md").write_text(render_result(result), encoding="utf-8")
    np.savez_compressed(
        run_dir / "coverage_canvases.npz",
        **{
            f"{kind}_{index}": array
            for index, seg in enumerate(evaluator._seg_state)
            for kind, array in (
                ("covered", seg["hx_cov_canvas"][coverage_ceiling.GEOMETRY_MODEL]),
                ("valid_u5", seg["valid_u5"]),
                ("distance", seg["best_dist_m"][coverage_ceiling.GEOMETRY_MODEL].astype(np.float16)),
            )
        },
    )
    print(render_result(result))
    print(f"[ceiling] wrote {run_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CeilingRefused as refusal:
        raise SystemExit(f"REFUSED: {refusal}") from refusal
