"""Build, check and score a blinded reader pack cut from renders that already exist. No GPU.

    python scripts/reader_pack.py build --spec configs/reviews/reader_dry_run_v1/pack.json
    python scripts/reader_pack.py check --run-dir <run> --reader a --canary <canary verdict>.json
    python scripts/reader_pack.py check --run-dir <run> --reader a --verdict <verdict>.json
    python scripts/reader_pack.py score --run-dir <run> --verdict a=<file> --verdict b=<file> \
        --canary a=<file> --canary b=<file>

``build`` reads every source named in the spec from the data root, checks it against its pinned
SHA-256, and writes ``<data root>/outputs/<run_id>/``: one folder per reader under ``issue/``
(the canary ZIP and the review ZIP, and nothing else), the sealed key under ``sealed/`` and
``ISSUED.json``. ``check`` validates one response and, for a canary, grades it. ``score`` opens
the key. The whole thing is exploratory: it qualifies readers and the pack format.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vesuvius_lab import benchmark, blind_review, reader_pack, storage, tifxyz
from vesuvius_lab.flat_inference import resample_nearest
from vesuvius_lab.reader_pack import PackError

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO / "configs/reviews/reader_dry_run_v1/pack.json"
SPEC_KEYS = (
    "pack_id",
    "panel_px",
    "pixel_size_um",
    "scale_tolerance",
    "display",
    "readers",
    "selection",
    "sources",
    "canary",
    "scoring",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PackError(message)


def load_spec(path: Path) -> dict[str, Any]:
    spec = benchmark.load_json_strict(path)
    missing = [key for key in SPEC_KEYS if key not in spec]
    _require(not missing, f"{path}: the spec lacks {missing}")
    names = [source["name"] for source in spec["sources"]]
    _require(len(set(names)) == len(names), f"{path}: source names must be unique")
    return spec


def pinned(root: Path, entry: dict[str, Any]) -> Path:
    """A source file under the data root, refused unless it matches its pinned SHA-256."""
    path = root / entry["path"]
    _require(path.is_file(), f"missing source file {path}")
    found = storage.sha256_file(path)
    _require(
        found == entry["sha256"], f"{path}: SHA-256 {found} is not the pinned {entry['sha256']}"
    )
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


def surface_of(source: dict[str, Any], root: Path) -> np.ndarray | None:
    """The source raster's on-surface pixels, from its pinned published mesh (None if unpinned)."""
    entry = source.get("surface")
    if entry is None:
        return None
    folder = root / entry["mesh"]
    try:
        mesh = tifxyz.read_tifxyz(folder)
    except tifxyz.TifxyzError as error:
        raise PackError(str(error)) from error
    found = tifxyz.content_sha256(mesh)
    _require(
        found == entry["content_sha256"],
        f"{folder}: mesh content {found} is not the pinned {entry['content_sha256']}",
    )
    return _cropped(reader_pack.surface_pixels(mesh), entry)


def load_rasters(spec: dict[str, Any], root: Path) -> dict[str, dict[str, Any]]:
    """Every source at the pack's pixel size: its renders with their shown masks, and its labels.

    A render pixel off the source's traced surface is treated as never rendered.
    """
    pack_um, tolerance = float(spec["pixel_size_um"]), float(spec["scale_tolerance"])
    rasters: dict[str, dict[str, Any]] = {}
    for source in spec["sources"]:
        surface = surface_of(source, root)
        renders = {}
        for role, entry in source["renders"].items():
            render = read_render(pinned(root, entry))
            if surface is not None:
                _require(
                    surface.shape == render.shape,
                    f"{source['name']}: the mesh gives a {surface.shape} raster, {role} is {render.shape}",
                )
                render = np.where(surface, render, 0).astype(np.uint8)
            renders[role] = reader_pack.to_pack_scale(
                render, float(source["pixel_size_um"]), pack_um, tolerance
            )
        ink = None
        if source["kind"] == "known_writing":
            labels = source["labels"]
            ink = np.load(pinned(root, labels["ink"])) > 0
            ink &= np.load(pinned(root, labels["supervision"])) > 0
            grid = next(iter(renders.values()))[0].shape
            ink = np.ascontiguousarray(resample_nearest(_cropped(ink, labels), grid))
        rasters[source["name"]] = {"renders": renders, "ink": ink}
    return rasters


def plan(packs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """What each reader would get, without ids or images."""
    out: dict[str, Any] = {}
    for reader, panels in packs.items():
        out[reader] = {
            "panels": len(panels),
            "by_role": dict(sorted(Counter(panel["role"] for panel in panels).items())),
            "windows": sorted(
                {
                    (p["pair"], p["row"], p["col"], p["labelled_ink_px"], p["shown_fraction"])
                    for p in panels
                    if p["role"] in (reader_pack.PUBLISHED, reader_pack.FITTED, reader_pack.UNKNOWN)
                }
            ),
        }
    return out


def cmd_build(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    root = Path(args.data_root) if args.data_root else storage.load_storage_config().data_root
    rasters = load_rasters(spec, root)
    if args.plan:
        packs = reader_pack.assemble(spec, rasters)
        print(
            json.dumps(
                {"spec_sha256": reader_pack.spec_sha256(spec), "plan": plan(packs)}, indent=1
            )
        )
        return 0
    run_id = (
        args.run_id or f"review-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )  # says nothing about the pack
    run_dir = (Path(args.out_dir) if args.out_dir else root / "outputs") / run_id
    issued = reader_pack.issue(spec, rasters, run_dir, run_id=run_id)
    print(json.dumps(issued, indent=1, sort_keys=True))
    print(f"\nIssued to {run_dir}")
    for reader, record in issued["readers"].items():
        folder = run_dir / "issue" / f"reader_{reader}"
        print(
            f"  reader {reader}: {folder}  ({record['canary_zip']} first, then {record['review_zip']})"
        )
    print(f"  sealed key: {run_dir / 'sealed'} (open only to score)")
    return 0


def _response(bundle_path: Path, verdict_path: Path) -> dict[str, Any]:
    """A response that is a complete, well-formed verdict on ``bundle_path``."""
    try:
        blind_review.validate_verdict(bundle_path, verdict_path)
    except blind_review.VerdictError as error:
        raise PackError(f"{verdict_path}: " + "; ".join(error.problems)) from error
    return benchmark.load_json_strict(verdict_path)


def _issued(run_dir: Path) -> dict[str, Any]:
    path = run_dir / reader_pack.ISSUED_NAME
    _require(path.is_file(), f"{run_dir} is not an issued pack (no {reader_pack.ISSUED_NAME})")
    return benchmark.load_json_strict(path)


def _reader_files(run_dir: Path, issued: dict[str, Any], reader: str) -> tuple[Path, Path]:
    _require(
        reader in issued["readers"],
        f"no reader {reader!r} in this pack: {sorted(issued['readers'])}",
    )
    record = issued["readers"][reader]
    folder = run_dir / "issue" / f"reader_{reader}"
    review, canary = folder / record["review_zip"], folder / record["canary_zip"]
    _require(
        storage.sha256_file(review) == record["review_sha256"], f"{review} is not the issued ZIP"
    )
    _require(
        storage.sha256_file(canary) == issued["canary_sha256"], f"{canary} is not the issued canary"
    )
    return review, canary


def _canary_key(run_dir: Path, issued: dict[str, Any]) -> dict[str, Any]:
    path = run_dir / reader_pack.CANARY_KEY_NAME
    _require(
        storage.sha256_file(path) == issued["canary_key_sha256"],
        f"{path} is not the issued canary key",
    )
    return benchmark.load_json_strict(path)


def cmd_check(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    issued = _issued(run_dir)
    review, canary = _reader_files(run_dir, issued, args.reader)
    _require(bool(args.canary or args.verdict), "give --canary, --verdict or both")
    passed = True
    if args.canary:
        grade = reader_pack.grade_canary(
            _canary_key(run_dir, issued), _response(canary, Path(args.canary))
        )
        passed = grade["passed"]
        print(json.dumps({"reader": args.reader, "canary": grade}, indent=1))
    if args.verdict:
        _response(review, Path(args.verdict))
        print(
            json.dumps(
                {"reader": args.reader, "verdict": "complete and well-formed; not scored"}, indent=1
            )
        )
    return 0 if passed else 3


def _named(pairs: list[str], what: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for pair in pairs:
        name, _, path = pair.partition("=")
        _require(
            bool(name and path) and name not in out,
            f"--{what} takes reader=path once per reader, got {pair!r}",
        )
        out[name] = Path(path)
    return out


def cmd_score(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    issued = _issued(run_dir)
    sealed = run_dir / "sealed"
    for name, pinned_as in (
        (reader_pack.KEY_NAME, "key_sha256"),
        (reader_pack.LABELS_NAME, "labels_sha256"),
    ):
        _require(
            storage.sha256_file(sealed / name) == issued[pinned_as],
            f"{sealed / name} is not the issued file",
        )
    verdict_paths, canary_paths = _named(args.verdict, "verdict"), _named(args.canary, "canary")
    verdicts, canaries = {}, {}
    for reader in issued["readers"]:
        _require(
            reader in verdict_paths and reader in canary_paths,
            f"reader {reader}: both responses are required",
        )
        review, canary = _reader_files(run_dir, issued, reader)
        verdicts[reader] = _response(review, verdict_paths[reader])
        canaries[reader] = _response(canary, canary_paths[reader])
    key = benchmark.load_json_strict(sealed / reader_pack.KEY_NAME)
    with np.load(sealed / reader_pack.LABELS_NAME) as saved:
        labels = {name: saved[name] for name in saved.files}
    scored = reader_pack.score_run(key, _canary_key(run_dir, issued), verdicts, canaries, labels)
    scored["responses_sha256"] = {
        reader: {
            "verdict": storage.sha256_file(verdict_paths[reader]),
            "canary": storage.sha256_file(canary_paths[reader]),
        }
        for reader in sorted(verdicts)
    }
    out = Path(args.out) if args.out else run_dir / "scored.json"
    _require(not out.exists(), f"{out} already exists: a pack is scored once")
    out.write_text(json.dumps(scored, indent=1, sort_keys=True), encoding="utf-8")
    for reader, row in scored["readers"].items():
        known = row["known_writing_vs_reversed"]
        print(
            f"reader {reader} ({row['reviewer']}): canary {'passed' if scored['canary'][reader]['passed'] else 'FAILED'}; "
            f"known writing called {known['forward_called']}/{known['pairs']}, reversed called "
            f"{known['reversed_called']}/{known['pairs']}, sign test p = {known['sign_test_p']:.4f}; "
            f"unknown called {len(row['unknown']['called'])}/{row['unknown']['panels']}; "
            f"{'qualified' if scored['qualified'][reader] else 'not qualified'}"
        )
    for row in scored["fitted_surface_table"]:
        cells = ", ".join(
            f"{role} {row[role]['score']} (reader {row[role]['reader']})"
            for role in sorted(row)
            if isinstance(row[role], dict)
        )
        print(f"{row['pair']}: {cells}")
    print(f"scored key written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build", help="cut the panels and issue the ZIPs and the sealed key"
    )
    build.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    build.add_argument("--data-root", default=None, help="default: the configured data root")
    build.add_argument("--out-dir", default=None, help="default: <data root>/outputs")
    build.add_argument("--run-id", default=None)
    build.add_argument(
        "--plan", action="store_true", help="print what each reader would get and write nothing"
    )
    build.set_defaults(run=cmd_build)
    check = commands.add_parser("check", help="validate one response; grade it if it is a canary")
    check.add_argument("--run-dir", required=True)
    check.add_argument("--reader", required=True)
    check.add_argument("--canary", default=None)
    check.add_argument("--verdict", default=None)
    check.set_defaults(run=cmd_check)
    score = commands.add_parser("score", help="open the key and score every reader")
    score.add_argument("--run-dir", required=True)
    score.add_argument("--verdict", action="append", default=[], metavar="READER=PATH")
    score.add_argument("--canary", action="append", default=[], metavar="READER=PATH")
    score.add_argument("--out", default=None)
    score.set_defaults(run=cmd_score)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except PackError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
