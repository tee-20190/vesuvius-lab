"""Sealed benchmark manifests and deterministic SHA-256 ``FREEZE.json`` (standard library only).

A benchmark is a directory of JSON files (``manifest.json`` plus optional extras) and a
``FREEZE.json`` that seals them. INVARIANTS.md rule 3 requires the freeze to be committed before
any held-out scroll is scored, so every evaluator must go through :func:`load_frozen_manifest`.

Hashes are taken over *canonical JSON* (sorted keys, compact separators, ASCII), not raw bytes.
A checkout with CRLF line endings on Windows and one with LF on Colab therefore seal to the same
digest, while any change to a key or value changes it.

This module (like ``storage``) imports nothing outside the standard library, so the Colab runner
can use it without installing the rest of the package's dependencies.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

FREEZE_FILENAME = "FREEZE.json"
MANIFEST_FILENAME = "manifest.json"
FREEZE_FORMAT = 1
S3_BUCKET_PREFIX = "s3://vesuvius-challenge-open-data/"

_REQUIRED_MANIFEST_KEYS = ("benchmark_id", "manifest_format", "tiers", "checkpoints", "inference")
_REQUIRED_SEGMENT_KEYS = (
    "sample_id",
    "segment_id",
    "long_id",
    "volume_id",
    "pixel_size_um",
    "surface_volume_uri",
    "surface_volume_shape_zyx",
)
_REQUIRED_CHECKPOINT_KEYS = ("hf_repo", "filename", "revision", "sha256")


class FreezeError(RuntimeError):
    """The benchmark directory does not match its ``FREEZE.json`` (or has none)."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate JSON key {key!r}")
        seen[key] = value
    return seen


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON number {name!r} is not allowed")


def load_json_strict(path: Path) -> Any:
    """Parse JSON, refusing duplicate keys and NaN/Infinity (both would make a hash ambiguous)."""
    try:
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ValueError as exc:
        raise FreezeError(f"{path}: invalid JSON ({exc})") from exc


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize to the one byte string that identifies this JSON value."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def resolve_benchmark_dir(path: str | Path) -> Path:
    """Accept either the benchmark directory or the path to its ``manifest.json``."""
    path = Path(path)
    if path.is_file() or path.name == MANIFEST_FILENAME:
        return path.parent
    return path


def sealed_files(benchmark_dir: Path) -> list[str]:
    """POSIX-relative paths of every sealed file, sorted. Only ``.json`` files are permitted."""
    benchmark_dir = Path(benchmark_dir)
    if not benchmark_dir.is_dir():
        raise FreezeError(f"benchmark directory not found: {benchmark_dir}")
    names: list[str] = []
    for path in sorted(benchmark_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(benchmark_dir).as_posix()
        if rel == FREEZE_FILENAME:
            continue
        if path.suffix != ".json":
            raise FreezeError(
                f"{rel}: only .json files may live in a sealed benchmark directory "
                "(data, weights and renders belong in the data root, never in git)"
            )
        names.append(rel)
    if MANIFEST_FILENAME not in names:
        raise FreezeError(f"{benchmark_dir}: missing {MANIFEST_FILENAME}")
    return names


def _seal_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    """Human-readable digest of what is sealed; recomputed and compared on verification."""
    tiers = manifest["tiers"]
    return {
        "tiers": {
            name: sorted(f"{seg['sample_id']}/{seg['long_id']}" for seg in tier["segments"])
            for name, tier in sorted(tiers.items())
        },
        "holdout_samples": sorted(
            {seg["sample_id"] for tier in tiers.values() for seg in tier["segments"]}
        ),
        "checkpoints": {
            name: ckpt.get("sha256") for name, ckpt in sorted(manifest["checkpoints"].items())
        },
    }


def validate_manifest(manifest: Any) -> None:
    """Structural checks that every evaluator relies on. Raises :class:`FreezeError`."""
    if not isinstance(manifest, dict):
        raise FreezeError("manifest must be a JSON object")
    missing = [key for key in _REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise FreezeError(f"manifest is missing required keys: {missing}")
    tiers = manifest["tiers"]
    if not isinstance(tiers, dict) or not tiers:
        raise FreezeError("manifest.tiers must be a non-empty object")
    seen: set[tuple[str, str]] = set()
    for tier_name, tier in tiers.items():
        segments = tier.get("segments") if isinstance(tier, dict) else None
        if not segments:
            raise FreezeError(f"tier {tier_name!r} has no segments")
        for seg in segments:
            absent = [key for key in _REQUIRED_SEGMENT_KEYS if key not in seg]
            if absent:
                raise FreezeError(f"tier {tier_name!r} segment is missing keys: {absent}")
            ident = (seg["sample_id"], seg["segment_id"])
            if ident in seen:
                raise FreezeError(f"segment {ident} appears more than once")
            seen.add(ident)
            for uri in _segment_uris(seg):
                if not uri.startswith(S3_BUCKET_PREFIX):
                    raise FreezeError(f"{ident}: {uri!r} is not under {S3_BUCKET_PREFIX}")
            shape = seg["surface_volume_shape_zyx"]
            if len(shape) != 3 or any(int(v) <= 0 for v in shape):
                raise FreezeError(f"{ident}: bad surface_volume_shape_zyx {shape!r}")
            if tier.get("requires_labels") and not (seg.get("labels") or {}).get("uri"):
                raise FreezeError(f"{ident}: tier {tier_name!r} requires labels")
    checkpoints = manifest["checkpoints"]
    if not isinstance(checkpoints, dict) or not checkpoints:
        raise FreezeError("manifest.checkpoints must be a non-empty object")
    for name, ckpt in checkpoints.items():
        absent = [key for key in _REQUIRED_CHECKPOINT_KEYS if key not in ckpt]
        if absent:
            raise FreezeError(f"checkpoint {name!r} is missing keys: {absent}")
        digest = ckpt["sha256"]
        if digest is not None and (
            len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise FreezeError(f"checkpoint {name!r}: sha256 must be 64 lowercase hex characters")


def _segment_uris(seg: dict[str, Any]) -> list[str]:
    uris = [seg["surface_volume_uri"]]
    if (seg.get("labels") or {}).get("uri"):
        uris.append(seg["labels"]["uri"])
    uris.extend((seg.get("published_predictions") or {}).values())
    return uris


def build_freeze(benchmark_dir: str | Path) -> dict[str, Any]:
    """Compute the freeze payload for a benchmark directory. Deterministic: no clocks, no paths."""
    benchmark_dir = resolve_benchmark_dir(benchmark_dir)
    files = {
        name: canonical_sha256(load_json_strict(benchmark_dir / name))
        for name in sealed_files(benchmark_dir)
    }
    manifest = load_json_strict(benchmark_dir / MANIFEST_FILENAME)
    validate_manifest(manifest)
    body: dict[str, Any] = {
        "freeze_format": FREEZE_FORMAT,
        "benchmark_id": manifest["benchmark_id"],
        "algorithm": "sha256",
        "canonicalization": "json: sort_keys, separators=(',', ':'), ensure_ascii",
        "files": files,
        "sealed": _seal_summary(manifest),
    }
    return {**body, "freeze_digest": canonical_sha256(body)}


def write_freeze(benchmark_dir: str | Path, *, force: bool = False) -> Path:
    """Write ``FREEZE.json``. Refuses to replace an existing freeze unless ``force`` is set:
    re-freezing after a sealed split has been scored is exactly what the freeze exists to stop."""
    benchmark_dir = resolve_benchmark_dir(benchmark_dir)
    out_path = benchmark_dir / FREEZE_FILENAME
    payload = build_freeze(benchmark_dir)
    if out_path.exists() and not force:
        raise FreezeError(
            f"{out_path} already exists. A sealed benchmark is changed by creating a new "
            "benchmark version (e.g. cross_scroll_v2), not by re-freezing this one."
        )
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return out_path


def verify_freeze(benchmark_dir: str | Path) -> dict[str, Any]:
    """Strictly verify a benchmark directory against its ``FREEZE.json`` and return the freeze.

    Raises :class:`FreezeError` naming every mismatch found.
    """
    benchmark_dir = resolve_benchmark_dir(benchmark_dir)
    freeze_path = benchmark_dir / FREEZE_FILENAME
    if not freeze_path.is_file():
        raise FreezeError(
            f"{freeze_path} not found: this benchmark is not sealed and must not be scored"
        )
    recorded = load_json_strict(freeze_path)
    if not isinstance(recorded, dict):
        raise FreezeError(f"{freeze_path}: must be a JSON object")
    if recorded.get("freeze_format") != FREEZE_FORMAT:
        raise FreezeError(
            f"{freeze_path}: unsupported freeze_format {recorded.get('freeze_format')!r}"
        )
    expected = build_freeze(benchmark_dir)

    problems: list[str] = []
    recorded_files = recorded.get("files") or {}
    for name in sorted(set(recorded_files) | set(expected["files"])):
        if name not in expected["files"]:
            problems.append(f"{name}: sealed in FREEZE.json but missing on disk")
        elif name not in recorded_files:
            problems.append(f"{name}: present on disk but not sealed in FREEZE.json")
        elif recorded_files[name] != expected["files"][name]:
            problems.append(
                f"{name}: content changed since freeze "
                f"(sealed {recorded_files[name][:12]}..., now {expected['files'][name][:12]}...)"
            )
    recorded_body = {key: value for key, value in recorded.items() if key != "freeze_digest"}
    if recorded.get("freeze_digest") != canonical_sha256(recorded_body):
        problems.append("freeze_digest does not match the FREEZE.json body (file was edited)")
    if not problems and recorded != expected:
        differing = sorted(key for key in expected if recorded.get(key) != expected[key])
        extra = sorted(set(recorded) - set(expected))
        problems.append(f"FREEZE.json fields differ from a fresh freeze: {differing + extra}")
    if problems:
        raise FreezeError(
            f"FREEZE verification failed for {benchmark_dir}:\n  - " + "\n  - ".join(problems)
        )
    return recorded


def load_frozen_manifest(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the freeze, then return ``(manifest, freeze)``. The only sanctioned way to read a
    benchmark manifest for scoring."""
    benchmark_dir = resolve_benchmark_dir(path)
    freeze = verify_freeze(benchmark_dir)
    return load_json_strict(benchmark_dir / MANIFEST_FILENAME), freeze


def iter_segments(manifest: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """``(tier_name, segment)`` pairs in manifest order."""
    return [
        (tier_name, seg)
        for tier_name, tier in manifest["tiers"].items()
        for seg in tier["segments"]
    ]


def _item_s3_paths(item: dict[str, Any]) -> set[str]:
    """Bucket-relative AWS Open Data S3 paths attached to one catalog data item."""
    paths: set[str] = set()
    for origin in item.get("origins") or []:
        roots = [str(r.get("url") or "") for r in origin.get("access_roots") or []]
        if origin.get("path") and any(r.rstrip("/") + "/" == S3_BUCKET_PREFIX for r in roots):
            paths.add(str(origin["path"]).strip("/"))
    return paths


_PUBLISHED_MODEL_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "ink_9um": ("20260814010243", ("ink9um", "ink_9um")),
    "reader_v3": ("20261019111505", ("reader-v3", "reader_v3")),
    "argus_v3": ("20261117205746", ("argus-v3", "argus_v3")),
}

REQUIRED_CODE_FILES: tuple[str, ...] = (
    "src/vesuvius_lab/benchmark.py",
    "src/vesuvius_lab/catalog.py",
    "src/vesuvius_lab/flat_inference.py",
    "src/vesuvius_lab/metrics.py",
    "src/vesuvius_lab/storage.py",
    "scripts/colab_blackwell_baseline.py",
    "scripts/colab_villa_parity_check.py",
)


def _match_segment_asset(
    seg_data: list[dict[str, Any]],
    uri: str,
    *,
    expected_type: str,
    expected_target_volume: str | None = None,
    expected_label_set: str | None = None,
    expected_model_name: str | None = None,
) -> str | None:
    """Return an error string unless ``uri`` belongs to this segment with matching asset metadata."""
    rel = uri.removeprefix(S3_BUCKET_PREFIX).strip("/")
    matching_type_items = [item for item in seg_data if item.get("type") == expected_type]
    for item in matching_type_items:
        if rel not in _item_s3_paths(item):
            continue
        params = item.get("parameters") or {}
        if (
            expected_target_volume is not None
            and "target_volume" in params
            and str(params["target_volume"]) != str(expected_target_volume)
        ):
            return (
                f"URI {uri} has catalog target_volume={params['target_volume']!r}, "
                f"expected {expected_target_volume!r}"
            )
        if (
            expected_label_set is not None
            and "label_set" in params
            and str(params["label_set"]) != str(expected_label_set)
        ):
            return (
                f"URI {uri} has catalog label_set={params['label_set']!r}, "
                f"expected {expected_label_set!r}"
            )
        if expected_model_name is not None:
            model_spec = _PUBLISHED_MODEL_SPECS.get(expected_model_name)
            if model_spec is not None:
                expected_model_id, expected_tokens = model_spec
                if "model_id" in params and str(params["model_id"]) != expected_model_id:
                    return (
                        f"URI {uri} has catalog model_id={params['model_id']!r}, "
                        f"expected {expected_model_id!r} for {expected_model_name!r}"
                    )
                filename = rel.rsplit("/", 1)[-1].lower()
                if not any(tok in filename for tok in expected_tokens):
                    return (
                        f"URI {uri} filename does not match model {expected_model_name!r} "
                        f"(expected one of {expected_tokens})"
                    )
        return None
    # Distinguish a wrong asset type on the same segment from a URI absent on this segment.
    for item in seg_data:
        if rel in _item_s3_paths(item):
            return (
                f"URI {uri} has catalog type {item.get('type')!r}, expected {expected_type!r}"
            )
    return f"URI not associated with this segment ({expected_type}) in catalog metadata: {uri}"


def check_manifest_against_metadata(
    manifest: dict[str, Any], raw_metadata: dict[str, Any]
) -> list[str]:
    """Cross-check manifest URIs and scan facts against the official catalog metadata.

    Every URI is verified against its own ``(sample_id, segment_id, asset_type, target_volume)``
    entry rather than a global path set, so swapping assets between segments fails verification.
    """
    samples = raw_metadata.get("samples") or {}
    problems: list[str] = []
    for tier_name, seg in iter_segments(manifest):
        ident = f"{tier_name}:{seg['sample_id']}/{seg['long_id']}"
        sample = samples.get(seg["sample_id"])
        if sample is None:
            problems.append(f"{ident}: sample not in catalog metadata")
            continue
        seg_meta = (sample.get("segments") or {}).get(seg["segment_id"])
        if seg_meta is None:
            problems.append(f"{ident}: segment_id not in catalog metadata")
        elif seg_meta.get("long_id") != seg["long_id"]:
            problems.append(f"{ident}: long_id is {seg_meta.get('long_id')!r} in the catalog")
        volume = (sample.get("volumes") or {}).get(seg["volume_id"])
        if volume is None:
            problems.append(f"{ident}: volume {seg['volume_id']} not in catalog metadata")
        else:
            props = volume.get("properties") or {}
            if props.get("pixel_size_um") != seg["pixel_size_um"]:
                problems.append(
                    f"{ident}: pixel_size_um {seg['pixel_size_um']} != catalog "
                    f"{props.get('pixel_size_um')}"
                )
            if "energy_kev" in seg and props.get("energy_keV") != seg["energy_kev"]:
                problems.append(
                    f"{ident}: energy_kev {seg['energy_kev']} != catalog {props.get('energy_keV')}"
                )
        if seg_meta is None:
            continue
        seg_data = [item for item in (seg_meta.get("data") or []) if isinstance(item, dict)]
        err = _match_segment_asset(
            seg_data,
            seg["surface_volume_uri"],
            expected_type="layers-zarr",
            expected_target_volume=seg["volume_id"],
        )
        if err:
            problems.append(f"{ident}: {err}")
        labels = seg.get("labels") or {}
        if labels.get("uri"):
            err = _match_segment_asset(
                seg_data,
                labels["uri"],
                expected_type="ink-labels",
                expected_target_volume=labels.get("label_volume_id"),
                expected_label_set=labels.get("label_set"),
            )
            if err:
                problems.append(f"{ident}: {err}")
        for model_name, pub_uri in sorted((seg.get("published_predictions") or {}).items()):
            err = _match_segment_asset(
                seg_data,
                pub_uri,
                expected_type="ink-detection",
                expected_target_volume=seg["volume_id"],
                expected_model_name=model_name,
            )
            if err:
                problems.append(f"{ident} ({model_name}): {err}")
    return problems


def inventory_digest(entries: Sequence[tuple[str, int, str]]) -> dict[str, Any]:
    """Deterministic content inventory digest over ``(rel_path, size_bytes, etag)`` tuples."""
    rows = [
        [str(rel).lstrip("/"), int(size), str(etag).strip('"')]
        for rel, size, etag in sorted(entries, key=lambda item: str(item[0]).lstrip("/"))
    ]
    total_bytes = sum(row[1] for row in rows)
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode(
        "ascii"
    )
    return {
        "object_count": len(rows),
        "total_bytes": total_bytes,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def code_file_digests(repo_root: str | Path) -> dict[str, str]:
    """LF-normalized SHA-256 digests of every required scoring/inference file (fails if missing)."""
    root = Path(repo_root).resolve()
    digests: dict[str, str] = {}
    missing: list[str] = []
    for rel in REQUIRED_CODE_FILES:
        path = root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        normalized = path.read_bytes().replace(b"\r\n", b"\n")
        digests[rel] = hashlib.sha256(normalized).hexdigest()
    if missing:
        raise FreezeError(f"missing required scoring/inference files under {root}: {missing}")
    return digests


def verify_single_checkout(
    benchmark_dir: str | Path,
    *,
    expected_paths: dict[str, str | Path],
) -> Path:
    """Confirm the manifest, runner, and imported scoring modules resolve to their EXACT tracked files.

    Checking exact file identity (rather than directory containment) prevents an untracked
    non-editable wheel inside ``.venv/Lib/site-packages`` from masquerading as the canonical
    ``src/`` files in the same git checkout.
    """
    git_state = git_freeze_state(benchmark_dir)
    top_level_str = git_state.get("top_level")
    if not top_level_str:
        raise FreezeError(f"cannot determine git checkout root for {benchmark_dir}")
    top_level = Path(top_level_str).resolve()
    resolved_bench = resolve_benchmark_dir(benchmark_dir).resolve()
    if not resolved_bench.is_relative_to(top_level):
        raise FreezeError(
            f"benchmark directory {resolved_bench} lies outside git root {top_level}"
        )
    mismatches: list[str] = []
    for rel, actual in sorted(expected_paths.items()):
        expected_file = (top_level / rel).resolve()
        actual_file = Path(actual).resolve()
        if not expected_file.is_file():
            mismatches.append(f"{rel}: expected tracked file missing at {expected_file}")
        elif actual_file != expected_file:
            mismatches.append(f"{rel}: loaded from {actual_file}, expected {expected_file}")
    if mismatches:
        raise FreezeError(
            f"executing code does not resolve to the exact tracked files in {top_level}: "
            + "; ".join(mismatches)
        )
    return top_level


def git_freeze_state(benchmark_dir: str | Path) -> dict[str, Any]:
    """Report whether BOTH the sealed benchmark files AND the repository code are committed/clean.

    A freeze that hashes correctly proves nothing if scoring code or the freeze itself was edited
    locally. ``state == "committed"`` holds only when HEAD is known, ``FREEZE.json`` and
    ``manifest.json`` are tracked, and the repository working tree has no uncommitted changes.
    """
    benchmark_dir = resolve_benchmark_dir(benchmark_dir).resolve()

    def git(cwd: Path, *args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(cwd), *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    head = git(benchmark_dir, "rev-parse", "HEAD")
    top_level = git(benchmark_dir, "rev-parse", "--show-toplevel")
    if head is None or top_level is None:
        return {
            "state": "unknown",
            "head": None,
            "top_level": None,
            "benchmark_clean": False,
            "repo_clean": False,
            "detail": "not a git checkout (or git missing)",
        }
    resolved_top = str(Path(top_level).resolve())
    bench_status = git(benchmark_dir, "status", "--porcelain", "--", ".")
    tracked = git(benchmark_dir, "ls-files", "--", FREEZE_FILENAME, MANIFEST_FILENAME)
    repo_status = git(Path(top_level), "status", "--porcelain")
    if bench_status is None or tracked is None or repo_status is None:
        return {
            "state": "unknown",
            "head": head,
            "top_level": resolved_top,
            "benchmark_clean": False,
            "repo_clean": False,
            "detail": "git status failed",
        }
    untracked_seal = {FREEZE_FILENAME, MANIFEST_FILENAME} - {
        Path(line).name for line in tracked.splitlines()
    }
    benchmark_clean = not bool(bench_status or untracked_seal)
    repo_clean = not bool(repo_status)
    if not benchmark_clean or not repo_clean:
        details: list[str] = []
        if untracked_seal:
            details.append(f"seal files not tracked by git: {sorted(untracked_seal)}")
        if bench_status:
            details.append(f"benchmark dirty:\n{bench_status}")
        if repo_status:
            details.append(f"repository working tree dirty:\n{repo_status}")
        return {
            "state": "dirty",
            "head": head,
            "top_level": resolved_top,
            "benchmark_clean": benchmark_clean,
            "repo_clean": repo_clean,
            "detail": "\n".join(details),
        }
    return {
        "state": "committed",
        "head": head,
        "top_level": resolved_top,
        "benchmark_clean": True,
        "repo_clean": True,
        "detail": "",
    }
