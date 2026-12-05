#!/usr/bin/env python3
"""Check a public-release tree for embargoed content before anything is published.

Point it at the directory that becomes the public submission repository (normally the output of
`scripts/build_submission_package.py`). When that directory is a git repository, only tracked files
are checked, because only they get published. Standard library only, so it runs on a bare runner.

Rules. Those marked * are hard: they are errors in every mode and no waiver can silence them.

  private-marker *    the private-document marker (PRIVATE and INTERNAL joined by `_`, `-` or a
                      space, any case) in text, in binary content or in a path
  raw-ct *            CT volume data: TIFF/BigTIFF, NumPy, HDF5, NRRD, NIfTI, DICOM, MRC, JPEG 2000,
                      Zarr/N5 stores, or archives holding any of these
  secret *            credentials: API tokens, cloud keys, private-key blocks
  symlink *           a symbolic link (it can point at private data outside the tree)
  shared-history *    the release repository shares commits with the lab repository (--lab-root)
  transforms-ref      a reference to the upstream `volume.properties.transforms` field
  binary-file         any other binary file that is not allowlisted with its SHA-256 (--allow-binary)
  embedded-binary     base64 payloads, data: URIs, notebook outputs, huge numeric arrays in JSON
  invalid-json        a .json file that does not parse
  oversize            a text file larger than --max-text-bytes
  private-copy        a line copied verbatim from a private document (--private-corpus)
  unpinned-dependency a pyproject requirement without an exact `==` pin, a lock line without a
                      hash, or a lock that disagrees with pyproject.toml
  license             LICENSE is not the MIT license
  private-ref         internal paths, research-ledger ids, internal document names, links to the
                      private repository (warning; error with --final)
  missing-required    a file the submission needs is missing (warning; error with --final)
  placeholder         a `[[PLACEHOLDER: ...]]` marker (listed; error with --final)

Waivers (--waivers) silence one rule in one file, and only while the file's SHA-256 matches, so any
edit to the file brings the finding back for review. Hard rules cannot be waived.

Exit status: 0 when there are no errors, 1 when there are, 2 on bad usage.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

# The marker is assembled from two halves so that this file does not itself contain it: the
# checker may be copied next to release files without tripping its own rule.
_MARKER_WORDS = ("PRIVATE", "INTERNAL")
MARKER = "_".join(_MARKER_WORDS)
MARKER_RE = re.compile(_MARKER_WORDS[0] + r"[ _\-]?" + _MARKER_WORDS[1], re.IGNORECASE)
MARKER_BYTES_RE = re.compile(MARKER_RE.pattern.encode("ascii"), re.IGNORECASE)

HARD_RULES = frozenset({"private-marker", "raw-ct", "secret", "symlink", "shared-history"})
FINAL_ONLY_ERRORS = frozenset({"private-ref", "missing-required", "placeholder"})

DEFAULT_REQUIRED_FILES = (
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "requirements/cpu.txt",
    "requirements/cuda.txt",
    "docs/WRITEUP.md",
    "PUBLIC_TRAINING_DATA_MANIFEST.json",
    "TRAINING_REGIONS.md",
    "WEIGHTS.json",
    "scripts/predict_z_roi.py",
)

SKIP_DIR_NAMES = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".venv", "venv"}
)

DEFAULT_MAX_TEXT_BYTES = 2 * 1024 * 1024
SNIFF_BYTES = 8192
MIN_BASE64_RUN = 4096
MIN_DATA_URI_PAYLOAD = 512
MAX_JSON_NUMERIC_ARRAY = 4096
MIN_CORPUS_LINE = 40

PLACEHOLDER_RE = re.compile(r"\[\[PLACEHOLDER(?::[^\]\n]*)?\]\]")

# References to the per-volume `properties.transforms` field that upstream drops after 2026-12-31.
TRANSFORMS_RES = (
    re.compile(r"\bvolume\s*\.\s*properties\s*\.\s*transforms\b", re.IGNORECASE),
    re.compile(r"\bproperties\s*\??\.\s*transforms\b", re.IGNORECASE),
    re.compile(r"\bproperties[\"']?\s*\]?\s*\[\s*[\"']transforms[\"']", re.IGNORECASE),
    re.compile(r"\bproperties[\"']?\s*\]?\s*\.\s*get\(\s*[\"']transforms[\"']", re.IGNORECASE),
    re.compile(r"\bgetattr\(\s*[\w.]*properties\w*\s*,\s*[\"']transforms[\"']", re.IGNORECASE),
)

SECRET_RES = (
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})")),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}")),
    ("OpenAI-style API key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}")),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("Discord bot token", re.compile(r"\b[MN][A-Za-z\d]{23,25}\.[\w\-]{6}\.[\w\-]{27,}")),
    ("private key block", re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----")),
)

PRIVATE_REF_RES = (
    (
        "path on the lab workstation",
        re.compile(
            r"\b[A-Za-z]:[\\/]+(?:dev|Users|vesuvius_data|vesuvius_readers)\b", re.IGNORECASE
        ),
    ),
    ("Colab Drive mount", re.compile(r"/content/drive/|\bMyDrive\b")),
    ("Google Drive folder link", re.compile(r"drive\.google\.com/(?:drive/(?:u/\d+/)?)?folders/")),
    ("research ledger id", re.compile(r"\bEXP-20\d{6}-[A-Z0-9]+-\d{2,4}\b")),
    ("research ledger id", re.compile(r"\b(?:MAIN|CLAUDE|CODEX|GEMINI)-\d{3}\b")),
    (
        "internal document",
        re.compile(r"\b(?:FRONTIER_ARSENAL|CURRENT_STATE|RESEARCH_INDEX|RESEARCH_LEDGER)\b"),
    ),
    ("internal document", re.compile(r"\bresearch/ledger\.jsonl\b")),
    (
        "internal document",
        re.compile(r"\b(?:NOW|PLAN|HISTORY|DIRECTION|AGENTS|GEMINI|INVARIANTS|REVIEW)\.md\b"),
    ),
    ("link to the private lab repository", re.compile(r"github\.com/[\w.\-]+/vesuvius-lab\b")),
)

CT_SUFFIXES = (
    ".tif",
    ".tiff",
    ".btf",
    ".tf8",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".hdf",
    ".he5",
    ".nrrd",
    ".nhdr",
    ".nii",
    ".nii.gz",
    ".mha",
    ".mhd",
    ".raw",
    ".vol",
    ".dcm",
    ".dicom",
    ".mrc",
    ".jp2",
    ".j2k",
    ".jpx",
    ".zarr",
    ".n5",
    ".vcd3d",
)
ZARR_METADATA_NAMES = frozenset({".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json"})

BASE64_RUN_RE = re.compile(rf"[A-Za-z0-9+/]{{{MIN_BASE64_RUN},}}={{0,2}}")
DATA_URI_RE = re.compile(r"data:[\w.+\-]+/[\w.+\-]+;base64,([A-Za-z0-9+/=]{16,})")
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
EXACT_PIN_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._\-]*)\s*(?:\[[^\]]*\])?\s*==\s*"
    r"(?P<version>[A-Za-z0-9.+!\-_]+)\s*(?:;.*)?$"
)


@dataclass
class Finding:
    rule: str
    path: str
    message: str
    line: int | None = None
    severity: str = "error"
    waived_by: str | None = None

    def where(self) -> str:
        return f"{self.path}:{self.line}" if self.line else self.path


@dataclass
class Report:
    root: str
    mode: str
    files_scanned: int = 0
    text_files: int = 0
    binary_files: int = 0
    bytes_scanned: int = 0
    git_tracked_only: bool = False
    findings: list[Finding] = field(default_factory=list)
    placeholders: list[Finding] = field(default_factory=list)
    unused_waivers: list[dict[str, Any]] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        items = [*self.findings, *self.placeholders]
        return [f for f in items if f.severity == "error" and not f.waived_by]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning" and not f.waived_by]

    @property
    def waived(self) -> list[Finding]:
        return [f for f in self.findings if f.waived_by]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_json(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "mode": self.mode,
            "ok": self.ok,
            "files_scanned": self.files_scanned,
            "text_files": self.text_files,
            "binary_files": self.binary_files,
            "bytes_scanned": self.bytes_scanned,
            "git_tracked_only": self.git_tracked_only,
            "errors": [asdict(f) for f in self.errors],
            "warnings": [asdict(f) for f in self.warnings],
            "waived": [asdict(f) for f in self.waived],
            "placeholders": [asdict(f) for f in self.placeholders],
            "unused_waivers": self.unused_waivers,
        }


# ---------------------------------------------------------------------------------------------
# Inputs: waivers, binary allowlist, private corpus
# ---------------------------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_waivers(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    raw = _load_json(path)
    entries = raw.get("waivers", []) if isinstance(raw, dict) else raw
    out = []
    for i, entry in enumerate(entries):
        missing = [k for k in ("path", "rule", "sha256", "reason") if not entry.get(k)]
        if missing:
            raise ValueError(f"{path}: waiver {i} lacks {', '.join(missing)}")
        out.append(dict(entry))
    return out


def load_binary_allowlist(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    raw = _load_json(path)
    entries = raw.get("files", []) if isinstance(raw, dict) else raw
    out: dict[str, dict[str, Any]] = {}
    for i, entry in enumerate(entries):
        missing = [k for k in ("path", "sha256", "reason") if not entry.get(k)]
        if missing:
            raise ValueError(f"{path}: allowlist entry {i} lacks {', '.join(missing)}")
        out[str(PurePosixPath(entry["path"]))] = dict(entry)
    return out


def _normalize_corpus_line(line: str) -> str:
    text = " ".join(line.split())
    text = text.strip("#>*-+|`_ \t")
    return text


def _iter_json_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_json_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _iter_json_strings(v)


def load_private_corpus(paths: Sequence[Path]) -> dict[str, str]:
    """Map each distinctive line (or JSONL sentence) of the private documents to its source file.

    For `.jsonl` files only records that carry the private marker are used, split into sentences;
    for other files every line counts. Lines shorter than MIN_CORPUS_LINE characters are ignored.
    """
    corpus: dict[str, str] = {}
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*") if q.is_file()))
        elif p.is_file():
            files.append(p)
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if f.suffix == ".jsonl":
            for raw_line in text.splitlines():
                if not MARKER_RE.search(raw_line):
                    continue
                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                for s in _iter_json_strings(record):
                    for piece in re.split(r"(?<=[.;:!?])\s+|\n", s):
                        norm = _normalize_corpus_line(piece)
                        if len(norm) >= MIN_CORPUS_LINE:
                            corpus.setdefault(norm, f.name)
        else:
            for raw_line in text.splitlines():
                norm = _normalize_corpus_line(raw_line)
                if len(norm) >= MIN_CORPUS_LINE:
                    corpus.setdefault(norm, f.name)
    return corpus


# ---------------------------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------------------------


def _git(args: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def list_files(root: Path, use_git: bool = True) -> tuple[list[str], bool]:
    """Return release-relative POSIX paths, and whether the list came from `git ls-files`."""
    if use_git and (root / ".git").exists():
        out = _git(["ls-files", "-z", "--cached"], root)
        if out is not None and out.returncode == 0:
            paths = [p for p in out.stdout.split("\0") if p]
            return sorted(paths), True
    paths = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root)
        keep = []
        for d in dirnames:
            full = Path(dirpath) / d
            if full.is_symlink():
                paths.append((rel_dir / d).as_posix())
            elif d not in SKIP_DIR_NAMES and not d.endswith(".egg-info"):
                keep.append(d)
        dirnames[:] = sorted(keep)
        for name in filenames:
            paths.append((rel_dir / name).as_posix())
    return sorted(paths), False


# ---------------------------------------------------------------------------------------------
# Content classification
# ---------------------------------------------------------------------------------------------


def _suffix_is_ct(name: str) -> str | None:
    lower = name.lower()
    for suffix in CT_SUFFIXES:
        if lower.endswith(suffix):
            return suffix
    return None


def _ct_magic(head: bytes) -> str | None:
    """Name the CT/volume format whose signature starts `head`, if any."""
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF image"
    if head[:4] in (b"II+\x00", b"MM\x00+"):
        return "BigTIFF image"
    if head[:6] == b"\x93NUMPY":
        return "NumPy array"
    for offset in (0, 512, 1024, 2048):
        if head[offset : offset + 8] == b"\x89HDF\r\n\x1a\n":
            return "HDF5 file"
    if head[:7] == b"NRRD000":
        return "NRRD volume"
    if head[344:348] in (b"n+1\x00", b"ni1\x00") or head[4:8] in (b"n+2\x00", b"ni2\x00"):
        return "NIfTI volume"
    if head[128:132] == b"DICM":
        return "DICOM image"
    if head[208:212] == b"MAP ":
        return "MRC/CCP4 volume"
    if head[:12] == b"\x00\x00\x00\x0cjP  \r\n\x87\n" or head[:4] == b"\xff\x4f\xff\x51":
        return "JPEG 2000 image"
    return None


def _archive_ct_members(path: Path, head: bytes) -> tuple[str | None, list[str]]:
    """For zip, tar and gzip files: (archive kind, members that look like CT data)."""
    hits: list[str] = []
    if head[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(path) as zf:
                for name in zf.namelist():
                    base = name.rsplit("/", 1)[-1]
                    if _suffix_is_ct(name) or base in ZARR_METADATA_NAMES:
                        hits.append(name)
                    elif not name.endswith("/") and len(hits) < 5:
                        with zf.open(name) as fh:
                            if _ct_magic(fh.read(512)):
                                hits.append(name)
        except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError):
            return "zip archive (unreadable)", hits
        return "zip archive", hits
    if head[:2] == b"\x1f\x8b":
        with path.open("rb") as fh:
            compressed = fh.read(65536)
        try:
            inner = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(compressed)
        except zlib.error:
            inner = b""
        kind = _ct_magic(inner[:1024])
        if kind:
            hits.append(f"(gzip of a {kind})")
        if inner[257:262] == b"ustar":
            return "gzip tar archive", hits + _tar_ct_members(path)
        return "gzip file", hits
    if head[257:262] == b"ustar":
        return "tar archive", _tar_ct_members(path)
    return None, hits


def _tar_ct_members(path: Path) -> list[str]:
    hits = []
    try:
        with tarfile.open(path) as tf:
            for member in tf.getmembers():
                base = member.name.rsplit("/", 1)[-1]
                if _suffix_is_ct(member.name) or base in ZARR_METADATA_NAMES:
                    hits.append(member.name)
    except (tarfile.TarError, OSError, EOFError):
        pass
    return hits


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bytes_contain_marker(path: Path) -> bool:
    tail = b""
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            if MARKER_BYTES_RE.search(tail + chunk):
                return True
            tail = chunk[-32:]
    return False


def _looks_binary(head: bytes) -> bool:
    return b"\x00" in head


# ---------------------------------------------------------------------------------------------
# Checks on text content
# ---------------------------------------------------------------------------------------------


def _scan_lines(
    rel: str,
    text: str,
    report: Report,
    corpus: dict[str, str],
    final: bool,
) -> None:
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        if MARKER_RE.search(line):
            report.findings.append(
                Finding("private-marker", rel, "private-document marker", line=lineno)
            )
        for rx in TRANSFORMS_RES:
            m = rx.search(line)
            if m:
                report.findings.append(
                    Finding(
                        "transforms-ref",
                        rel,
                        f"reference to volume properties.transforms ({m.group(0).strip()!r}); "
                        "upstream removes this field after 2026-12-31",
                        line=lineno,
                    )
                )
                break
        for label, rx in SECRET_RES:
            if rx.search(line):
                report.findings.append(Finding("secret", rel, f"looks like a {label}", line=lineno))
        for label, rx in PRIVATE_REF_RES:
            m = rx.search(line)
            if m:
                report.findings.append(
                    Finding(
                        "private-ref",
                        rel,
                        f"{label}: {m.group(0)!r}",
                        line=lineno,
                        severity="error" if final else "warning",
                    )
                )
        for m in PLACEHOLDER_RE.finditer(line):
            report.placeholders.append(
                Finding(
                    "placeholder",
                    rel,
                    m.group(0),
                    line=lineno,
                    severity="error" if final else "info",
                )
            )
        if corpus:
            norm = _normalize_corpus_line(line)
            if len(norm) >= MIN_CORPUS_LINE and norm in corpus:
                report.findings.append(
                    Finding(
                        "private-copy",
                        rel,
                        f"line copied from the private document {corpus[norm]}",
                        line=lineno,
                    )
                )
        for m in DATA_URI_RE.finditer(line):
            if len(m.group(1)) >= MIN_DATA_URI_PAYLOAD:
                report.findings.append(
                    Finding(
                        "embedded-binary",
                        rel,
                        f"data: URI with a {len(m.group(1))}-character base64 payload",
                        line=lineno,
                    )
                )
        m = BASE64_RUN_RE.search(line)
        if m and _decodes_as_base64(m.group(0)):
            report.findings.append(
                Finding(
                    "embedded-binary",
                    rel,
                    f"{len(m.group(0))}-character base64 run (embedded binary data)",
                    line=lineno,
                )
            )


def _decodes_as_base64(run: str) -> bool:
    trimmed = run[: len(run) - (len(run) % 4)]
    try:
        base64.b64decode(trimmed, validate=True)
    except (binascii.Error, ValueError):
        return False
    return True


def _largest_numeric_array(value: Any) -> int:
    best = 0
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, list):
            numeric = sum(1 for x in v if isinstance(x, (int, float)) and not isinstance(x, bool))
            best = max(best, numeric)
            stack.extend(x for x in v if isinstance(x, (list, dict)))
        elif isinstance(v, dict):
            stack.extend(x for x in v.values() if isinstance(x, (list, dict)))
    return best


def _check_json(rel: str, text: str, report: Report) -> None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        report.findings.append(Finding("invalid-json", rel, f"does not parse: {exc}", exc.lineno))
        return
    biggest = _largest_numeric_array(data)
    if biggest > MAX_JSON_NUMERIC_ARRAY:
        report.findings.append(
            Finding(
                "embedded-binary",
                rel,
                f"JSON array of {biggest} numbers (limit {MAX_JSON_NUMERIC_ARRAY}); raw voxel data "
                "belongs in the fetch-and-build script, never in the repository",
            )
        )
    if rel.endswith(".ipynb") and isinstance(data, dict):
        with_outputs = sum(
            1 for cell in data.get("cells", []) if isinstance(cell, dict) and cell.get("outputs")
        )
        if with_outputs:
            report.findings.append(
                Finding(
                    "embedded-binary",
                    rel,
                    f"{with_outputs} notebook cell(s) keep their outputs; clear them before release",
                )
            )


def _check_license(rel: str, text: str, report: Report) -> None:
    if "MIT License" not in text or "Permission is hereby granted, free of charge" not in text:
        report.findings.append(Finding("license", rel, "LICENSE is not the MIT license text"))


def _parse_requirement_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations; return (first line number, logical line) pairs."""
    out: list[tuple[int, str]] = []
    buf: list[str] = []
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(" #", 1)[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not buf:
            start = lineno
        if line.endswith("\\"):
            buf.append(line[:-1])
            continue
        buf.append(line)
        logical = " ".join(part.strip() for part in buf).strip()
        buf = []
        if logical:
            out.append((start, logical))
    return out


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _public_version(version: str) -> str:
    return version.split("+", 1)[0]


def check_lock_file(rel: str, text: str, report: Report) -> dict[str, str]:
    """Every requirement in a lock must be `name==version` with at least one sha256 hash."""
    pins: dict[str, str] = {}
    for lineno, logical in _parse_requirement_lines(text):
        if logical.startswith(("--index-url", "--extra-index-url", "--find-links", "-i ")):
            continue
        if logical.startswith(("-e ", "--editable", "-r ", "-c ", "--requirement")):
            report.findings.append(
                Finding(
                    "unpinned-dependency", rel, f"lock may not use {logical.split()[0]}", lineno
                )
            )
            continue
        req, _, opts = logical.partition(" --hash")
        m = EXACT_PIN_RE.match(req.strip())
        if not m:
            report.findings.append(
                Finding("unpinned-dependency", rel, f"not an exact pin: {req.strip()!r}", lineno)
            )
            continue
        if "sha256:" not in opts:
            report.findings.append(
                Finding("unpinned-dependency", rel, f"no --hash for {req.strip()!r}", lineno)
            )
        pins[_normalize_name(m.group("name"))] = m.group("version")
    if not pins:
        report.findings.append(Finding("unpinned-dependency", rel, "lock file pins nothing"))
    return pins


def check_pyproject(rel: str, text: str, report: Report) -> dict[str, str]:
    """Every requirement (runtime, optional, groups, build) must be an exact `==` pin."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        report.findings.append(Finding("unpinned-dependency", rel, f"does not parse: {exc}"))
        return {}
    groups: list[tuple[str, list[Any]]] = []
    project = data.get("project", {})
    groups.append(("project.dependencies", project.get("dependencies", [])))
    for extra, reqs in (project.get("optional-dependencies") or {}).items():
        groups.append((f"project.optional-dependencies.{extra}", reqs))
    for name, reqs in (data.get("dependency-groups") or {}).items():
        groups.append((f"dependency-groups.{name}", [r for r in reqs if isinstance(r, str)]))
    groups.append(("build-system.requires", (data.get("build-system") or {}).get("requires", [])))
    pins: dict[str, str] = {}
    for where, reqs in groups:
        for req in reqs:
            m = EXACT_PIN_RE.match(str(req))
            if not m:
                report.findings.append(
                    Finding("unpinned-dependency", rel, f"{where}: not an exact pin: {req!r}")
                )
                continue
            pins[_normalize_name(m.group("name"))] = m.group("version")
    return pins


# ---------------------------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------------------------


def _shared_history(root: Path, lab_root: Path, report: Report) -> None:
    if not (root / ".git").exists():
        return
    release = _git(["rev-list", "--max-parents=0", "--all"], root)
    lab = _git(["rev-list", "--max-parents=0", "--all"], lab_root)
    if not release or not lab or release.returncode or lab.returncode:
        report.findings.append(
            Finding(
                "shared-history",
                ".git",
                "could not compare root commits with the lab repository; check by hand",
                severity="warning",
            )
        )
        return
    shared = set(release.stdout.split()) & set(lab.stdout.split())
    if shared:
        report.findings.append(
            Finding(
                "shared-history",
                ".git",
                f"shares root commit(s) {', '.join(sorted(shared))[:80]} with the lab repository; "
                "the public repository must start from a fresh commit",
            )
        )


def check_tree(
    root: Path,
    *,
    final: bool = False,
    waivers: Sequence[dict[str, Any]] = (),
    binary_allowlist: dict[str, dict[str, Any]] | None = None,
    private_corpus: dict[str, str] | None = None,
    required_files: Sequence[str] = DEFAULT_REQUIRED_FILES,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    lab_root: Path | None = None,
    use_git: bool = True,
) -> Report:
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")
    report = Report(root=str(root), mode="final" if final else "scaffold")
    allow = binary_allowlist or {}
    corpus = private_corpus or {}
    rel_paths, from_git = list_files(root, use_git=use_git)
    report.git_tracked_only = from_git
    present = set(rel_paths)
    pyproject_pins: dict[str, str] = {}
    lock_pins: dict[str, dict[str, str]] = {}
    sha_cache: dict[str, str] = {}

    for rel in rel_paths:
        full = root / rel
        if MARKER_RE.search(rel):
            report.findings.append(Finding("private-marker", rel, "private marker in the path"))
        ct_suffix = _suffix_is_ct(rel)
        parts = PurePosixPath(rel).parts
        zarr_meta = parts[-1] in ZARR_METADATA_NAMES
        inside_store = any(_suffix_is_ct(p) in (".zarr", ".n5", ".vcd3d") for p in parts[:-1])
        if full.is_symlink():
            report.findings.append(
                Finding("symlink", rel, f"symbolic link to {os.readlink(full)!r}")
            )
            continue
        if not full.is_file():
            continue
        size = full.stat().st_size
        report.files_scanned += 1
        report.bytes_scanned += size
        if ct_suffix or zarr_meta or inside_store:
            what = (
                f"'{ct_suffix}' file"
                if ct_suffix
                else ("Zarr metadata" if zarr_meta else "file inside a volume store")
            )
            report.findings.append(
                Finding("raw-ct", rel, f"{what}: CT volume data is never published")
            )
        with full.open("rb") as fh:
            head = fh.read(SNIFF_BYTES)
        magic = _ct_magic(head)
        if magic:
            report.findings.append(
                Finding("raw-ct", rel, f"{magic} (by content): CT volume data is never published")
            )
        archive_kind, archive_hits = _archive_ct_members(full, head)
        if archive_hits:
            listed = ", ".join(archive_hits[:5])
            report.findings.append(
                Finding("raw-ct", rel, f"{archive_kind} holding volume data: {listed}")
            )
        if head.startswith(LFS_POINTER_PREFIX):
            report.findings.append(
                Finding(
                    "binary-file",
                    rel,
                    "Git LFS pointer: the real file is not in the tree; check it directly",
                )
            )
            continue

        text: str | None = None
        if not _looks_binary(head) and archive_kind is None and magic is None:
            try:
                text = full.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = None
        if text is None:
            report.binary_files += 1
            if _bytes_contain_marker(full):
                report.findings.append(
                    Finding("private-marker", rel, "private marker inside binary content")
                )
            entry = allow.get(rel)
            if entry is None:
                report.findings.append(
                    Finding(
                        "binary-file",
                        rel,
                        f"binary file ({size:,} bytes) not in the binary allowlist",
                    )
                )
            else:
                digest = sha_cache.setdefault(rel, _file_sha256(full))
                if digest != entry["sha256"]:
                    report.findings.append(
                        Finding(
                            "binary-file",
                            rel,
                            f"allowlisted binary changed: sha256 {digest[:12]}..., "
                            f"allowlist says {entry['sha256'][:12]}...",
                        )
                    )
            continue

        report.text_files += 1
        if size > max_text_bytes:
            report.findings.append(
                Finding("oversize", rel, f"{size:,} bytes, over the {max_text_bytes:,} limit")
            )
        _scan_lines(rel, text, report, corpus, final)
        lower = rel.lower()
        if lower.endswith((".json", ".ipynb")):
            _check_json(rel, text, report)
        if rel == "LICENSE":
            _check_license(rel, text, report)
        if rel == "pyproject.toml":
            pyproject_pins = check_pyproject(rel, text, report)
        if lower.startswith("requirements/") and lower.endswith(".txt"):
            lock_pins[rel] = check_lock_file(rel, text, report)

    for lock_rel, pins in lock_pins.items():
        for name, version in pyproject_pins.items():
            locked = pins.get(name)
            if locked is not None and _public_version(locked) != _public_version(version):
                report.findings.append(
                    Finding(
                        "unpinned-dependency",
                        lock_rel,
                        f"{name}: lock has {locked}, pyproject.toml pins {version}",
                    )
                )

    for req in required_files:
        if req not in present:
            report.findings.append(
                Finding(
                    "missing-required",
                    req,
                    "required for the submission but missing",
                    severity="error" if final else "warning",
                )
            )

    if lab_root is not None:
        _shared_history(root, Path(lab_root), report)

    _apply_waivers(root, report, waivers, sha_cache)
    return report


def _apply_waivers(
    root: Path, report: Report, waivers: Sequence[dict[str, Any]], sha_cache: dict[str, str]
) -> None:
    used: set[int] = set()
    for i, waiver in enumerate(waivers):
        if waiver["rule"] in HARD_RULES:
            report.findings.append(
                Finding(
                    "invalid-waiver",
                    waiver["path"],
                    f"rule {waiver['rule']!r} is a hard rule and cannot be waived",
                )
            )
            used.add(i)
    for finding in report.findings:
        if finding.rule in HARD_RULES or finding.rule == "invalid-waiver":
            continue
        for i, waiver in enumerate(waivers):
            if waiver["rule"] != finding.rule or waiver["path"] != finding.path:
                continue
            full = root / finding.path
            if not full.is_file():
                continue
            digest = sha_cache.setdefault(finding.path, _file_sha256(full))
            if digest == waiver["sha256"]:
                finding.waived_by = waiver["reason"]
                used.add(i)
                break
    report.unused_waivers = [w for i, w in enumerate(waivers) if i not in used]


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------


def format_report(report: Report, max_per_rule: int = 40) -> str:
    out = io.StringIO()
    out.write(f"Embargo check of {report.root} (mode: {report.mode})\n")
    source = "git-tracked files only" if report.git_tracked_only else "every file in the tree"
    out.write(
        f"  {report.files_scanned} files scanned ({source}): {report.text_files} text, "
        f"{report.binary_files} binary, {report.bytes_scanned:,} bytes\n"
    )
    listed_placeholders = report.placeholders if report.mode != "final" else []
    for title, items in (
        ("ERRORS", report.errors),
        ("WARNINGS", report.warnings),
        ("WAIVED", report.waived),
        ("PLACEHOLDERS", listed_placeholders),
    ):
        if not items:
            continue
        out.write(f"\n{title} ({len(items)})\n")
        shown: dict[str, int] = {}
        for f in items:
            shown[f.rule] = shown.get(f.rule, 0) + 1
            if shown[f.rule] > max_per_rule:
                continue
            suffix = f"  [waived: {f.waived_by}]" if f.waived_by else ""
            out.write(f"  [{f.rule}] {f.where()}: {f.message}{suffix}\n")
        for rule, n in shown.items():
            if n > max_per_rule:
                out.write(f"  [{rule}] ... and {n - max_per_rule} more\n")
    if report.unused_waivers:
        out.write(f"\nUNUSED WAIVERS ({len(report.unused_waivers)})\n")
        for w in report.unused_waivers:
            out.write(f"  [{w['rule']}] {w['path']}: no matching finding (stale or file changed)\n")
    verdict = "PASS" if report.ok else f"FAIL ({len(report.errors)} errors)"
    out.write(f"\nRESULT: {verdict}\n")
    return out.getvalue()


def format_summary_markdown(report: Report, max_rows: int = 60) -> str:
    verdict = "passed" if report.ok else f"failed with {len(report.errors)} error(s)"
    lines = [
        f"### Public-release embargo check {verdict} ({report.mode} mode)",
        "",
        (
            f"{report.files_scanned} files scanned: {len(report.errors)} errors, "
            f"{len(report.warnings)} warnings, {len(report.waived)} waived, "
            f"{len(report.placeholders)} placeholders."
        ),
        "",
    ]
    listed_placeholders = report.placeholders if report.mode != "final" else []
    rows = [*report.errors, *report.warnings, *report.waived, *listed_placeholders]
    if rows:
        lines += ["| Severity | Rule | Where | Detail |", "|---|---|---|---|"]
        for f in rows[:max_rows]:
            sev = "waived" if f.waived_by else f.severity
            detail = f.message.replace("|", "\\|")
            lines.append(f"| {sev} | {f.rule} | `{f.where()}` | {detail} |")
        if len(rows) > max_rows:
            lines.append(f"| | | | ... and {len(rows) - max_rows} more |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root", type=Path, help="the release tree to check")
    ap.add_argument(
        "--final",
        action="store_true",
        help="release-day mode: placeholders, internal references and missing files are errors",
    )
    ap.add_argument("--waivers", type=Path, help="JSON waivers: path, rule, sha256, reason")
    ap.add_argument("--allow-binary", type=Path, help="JSON allowlist of binary files with SHA-256")
    ap.add_argument(
        "--private-corpus",
        type=Path,
        nargs="*",
        default=[],
        help="private documents whose lines must not appear in the release",
    )
    ap.add_argument(
        "--require",
        nargs="*",
        default=None,
        help="required release files (default: the submission's standard set)",
    )
    ap.add_argument("--max-text-bytes", type=int, default=DEFAULT_MAX_TEXT_BYTES)
    ap.add_argument(
        "--lab-root", type=Path, help="lab repository, to prove the release shares no history"
    )
    ap.add_argument(
        "--no-git", action="store_true", help="check every file even inside a git repository"
    )
    ap.add_argument("--json", type=Path, help="also write the report as JSON here")
    ap.add_argument("--summary-md", type=Path, help="append a Markdown summary here")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = check_tree(
            args.root,
            final=args.final,
            waivers=load_waivers(args.waivers),
            binary_allowlist=load_binary_allowlist(args.allow_binary),
            private_corpus=load_private_corpus(args.private_corpus),
            required_files=DEFAULT_REQUIRED_FILES if args.require is None else args.require,
            max_text_bytes=args.max_text_bytes,
            lab_root=args.lab_root,
            use_git=not args.no_git,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(report), end="")
    if args.json:
        args.json.write_text(json.dumps(report.to_json(), indent=2) + "\n", encoding="utf-8")
    if args.summary_md:
        with args.summary_md.open("a", encoding="utf-8") as fh:
            fh.write(format_summary_markdown(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
