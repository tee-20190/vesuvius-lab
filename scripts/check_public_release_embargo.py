#!/usr/bin/env python3
"""Check a public-release tree for embargoed content before anything is published.

Point it at the directory that becomes the public submission repository: the output of
`scripts/build_submission_package.py`, or a clone of the release repository on release day.

In a git repository it checks what pushing would publish, not what is on disk: every blob of every
commit reachable from any ref, and the index, with their file modes. A shallow clone fails, because
its history cannot be checked. Anywhere else it checks every file under the directory; with --no-git
it does that in a repository too, skipping only the top-level .git folder. Standard library only, so
it runs on a bare runner.

Rules. * marks hard rules: errors in every mode that no waiver or allowlist silences. ~ marks the
rules that a reviewed waiver can silence, one finding at a time.

  private-marker *    the private-document marker (PRIVATE and INTERNAL joined by `_`, `-` or a
                      space, any case) in a path, in text, in text after decoding escapes, HTML
                      entities, URL encoding, base64 or hex, in string literals, in UTF-16, in binary
                      content, or inside an archive
  raw-ct *            CT volume data by content (TIFF, BigTIFF, NumPy, HDF5 also behind a user block,
                      NRRD, NIfTI, DICOM, MRC, JPEG 2000) or by name (volume suffixes, Zarr and N5
                      stores), on its own or inside zip, tar, gzip, bzip2 or xz archives at any depth
  secret *            credentials (API tokens, cloud keys, private-key blocks) in text or binary content
  symlink *           a symbolic link, in the tree or inside an archive
  uninspectable *     content the check cannot see into: Git LFS pointers, submodules, encrypted,
                      corrupt or unsupported archives (7z, rar, zstd), archives past the inspection
                      limits, anything that is not a regular file
  reserved-path *     a path through .git, .hg or .svn, a virtual environment, or a cache or egg-info
                      folder
  shared-history *    the release repository shares a commit with the lab repository (--lab-root), or
                      that cannot be proved (shallow history on either side, git failure)
  receipt-mismatch *  the published files differ from the build receipt checked against (--receipt)
  transforms-ref ~    a reference to the upstream `volume.properties.transforms` field
  embedded-binary ~   long base64 runs, data: URIs, notebook outputs, numeric arrays in JSON
  oversize ~          a text file larger than --max-text-bytes (every check still reads all of it; past
                      64 MiB only the hard checks can, and the file is uninspectable instead)
  private-copy ~      text copied from a private lab document: 12 words in a row in prose and data
                      files, or a whole line of 40 characters or more in any file
  binary-file         a binary file that is not in the binary allowlist with its SHA-256
  invalid-json        a .json or .ipynb file that does not parse
  unpinned-dependency a pyproject requirement without an exact `==` pin; a lock entry without a valid
                      sha256 hash; a lock that misses a pin, disagrees with pyproject.toml, carries the
                      wrong PyTorch build, lists a package twice or ends mid-entry
  license             LICENSE does not hold the complete MIT license text
  invalid-waiver      a waiver for a rule that cannot be waived (error); a waiver that is unused or
                      part-used, or whose approval is pending (warning; error with --final)
  private-ref         internal paths, Drive and Docs links, research-ledger ids, internal document
                      names, links to the private repository, in text or in paths (warning; error
                      with --final)
  missing-required    a required file is missing or not a regular file (warning; error with --final)
  release-contract    WEIGHTS.json, the training-data manifest or .python-version is malformed
                      (warning; error with --final)
  text-encoding       text that is not UTF-8, such as UTF-16 (warning)
  placeholder         a `[[PLACEHOLDER: ...]]` marker (listed; error with --final)

Waivers (--waivers) are reviewed exceptions. Each names the path, rule, line, exact matched text,
the file's SHA-256, a reason and who approved it, and silences that one finding (or `count` of them)
only while the file is unchanged.

Exit status: 0 when there are no errors, 1 when there are, 2 on bad usage or unreadable inputs.
"""

from __future__ import annotations

import argparse
import ast
import base64
import binascii
import bz2
import codecs
import contextlib
import hashlib
import html
import io
import json
import lzma
import os
import re
import subprocess
import sys
import tarfile
import tomllib
import urllib.parse
import warnings
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

# The marker is assembled from two halves so that this file does not itself contain it: the
# checker may be copied next to release files without tripping its own rule.
_MARKER_WORDS = ("PRIVATE", "INTERNAL")
MARKER = "_".join(_MARKER_WORDS)
MARKER_RE = re.compile(_MARKER_WORDS[0] + r"[ _\-]?" + _MARKER_WORDS[1], re.IGNORECASE)

HARD_RULES = frozenset(
    {
        "private-marker",
        "raw-ct",
        "secret",
        "symlink",
        "uninspectable",
        "reserved-path",
        "shared-history",
        "receipt-mismatch",
    }
)
WAIVABLE_RULES = frozenset({"transforms-ref", "embedded-binary", "oversize", "private-copy"})
FINAL_ONLY_ERRORS = frozenset(
    {"private-ref", "missing-required", "release-contract", "placeholder", "invalid-waiver"}
)

DEFAULT_REQUIRED_FILES = (
    ".github/workflows/ci.yml",
    ".python-version",
    "LICENSE",
    "PUBLIC_TRAINING_DATA_MANIFEST.json",
    "README.md",
    "TRAINING_REGIONS.md",
    "WEIGHTS.json",
    "configs/gp_top_third_holdout.json",
    "docs/WRITEUP.md",
    "pyproject.toml",
    "requirements/cpu.txt",
    "requirements/cuda.txt",
    "requirements/lock.sh",
    "scripts/fetch_and_build_training_data.py",
    "scripts/predict_z_roi.py",
    "tests/test_release_smoke.py",
)
TRAINING_MANIFEST_SCHEMA = "vesuvius_public_training_data_manifest/v1"

RESERVED_NAMES = frozenset({".git", ".hg", ".svn"})
JUNK_DIR_NAMES = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        ".tox",
        ".nox",
        ".eggs",
        "node_modules",
        ".ipynb_checkpoints",
    }
)

DEFAULT_MAX_TEXT_BYTES = 2 * 1024 * 1024
MAX_IN_MEMORY_BYTES = 64 * 1024 * 1024
STREAM_CHUNK = 1 << 20
STREAM_OVERLAP = 512
SNIFF_BYTES = 8192
MAX_ARCHIVE_DEPTH = 4
MAX_ARCHIVE_MEMBERS = 10_000
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_FINDINGS_PER_RULE = 50
MIN_BASE64_RUN = 4096
MIN_DATA_URI_PAYLOAD = 512
MAX_JSON_NUMERIC_ARRAY = 4096
MAX_JSON_NUMBERS_TOTAL = 16384
MIN_CORPUS_LINE = 40
SHINGLE_WORDS = 12
MAX_CORPUS_FILE_BYTES = 64 * 1024 * 1024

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
    ("Colab Drive mount", re.compile(r"/content/drive\b|\bMyDrive\b", re.IGNORECASE)),
    ("Google Drive link", re.compile(r"\bdrive\.google\.com/", re.IGNORECASE)),
    (
        "Google Docs link",
        re.compile(
            r"\bdocs\.google\.com/(?:document|spreadsheets|presentation|file)/", re.IGNORECASE
        ),
    ),
    ("research ledger id", re.compile(r"\bEXP-20\d{6}-[A-Z0-9]+-\d{2,4}\b", re.IGNORECASE)),
    ("research ledger id", re.compile(r"\b(?:MAIN|CLAUDE|CODEX|GEMINI)-\d{3}\b")),
    (
        "internal document",
        re.compile(r"\b(?:FRONTIER_ARSENAL|CURRENT_STATE|RESEARCH_INDEX|RESEARCH_LEDGER)\b"),
    ),
    (
        "internal document",
        re.compile(
            r"\b(?:frontier_arsenal|current_state|research_index|research_ledger)\.(?:md|jsonl?)\b",
            re.IGNORECASE,
        ),
    ),
    ("internal document", re.compile(r"\bresearch/ledger\.jsonl\b", re.IGNORECASE)),
    (
        "internal document",
        re.compile(
            r"\b(?:NOW|PLAN|HISTORY|DIRECTION|AGENTS|GEMINI|INVARIANTS|REVIEW)\.md\b",
            re.IGNORECASE,
        ),
    ),
    (
        "link to the private lab repository",
        re.compile(r"github\.com/[\w.\-]+/vesuvius-lab\b", re.IGNORECASE),
    ),
    # The lab's repository name: judges cannot open it, so public text must not send them there.
    # The Python package `vesuvius_lab` is shipped and does not match.
    ("name of the private lab repository", re.compile(r"(?<![\w/.\-])vesuvius-lab\b")),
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
STORE_SUFFIXES = (".zarr", ".n5", ".vcd3d")
ZARR_METADATA_NAMES = frozenset({".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json"})

BASE64_RUN_RE = re.compile(rf"[A-Za-z0-9+/]{{{MIN_BASE64_RUN},}}={{0,2}}")
DATA_URI_RE = re.compile(r"data:[\w.+\-]+/[\w.+\-]+;base64,([A-Za-z0-9+/=]{16,})")
B64_TOKEN_RE = re.compile(r"[A-Za-z0-9+/_\-]{16,}={0,2}")
HEX_TOKEN_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}){12,}\b")
WORD_RE = re.compile(r"[a-z0-9]+")
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
EXACT_PIN_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._\-]*)\s*(?:\[[^\]]*\])?\s*==\s*"
    r"(?P<version>[A-Za-z0-9.+!\-_]+)\s*(?:;.*)?$"
)
HASH_OPTION_RE = re.compile(r"--hash[= ](?P<value>\S+)")
SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
TORCH_FAMILY = frozenset({"torch", "torchvision", "torchaudio"})
LOCK_VARIANTS = {"cpu": re.compile(r"\+cpu$"), "cuda": re.compile(r"\+cu\d+$")}

MIT_BODY = """Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""

# Lab files that mention the private marker only to enforce it; they are not private documents.
CORPUS_EXCLUDE = (
    ".github/",
    "scripts/check_public_release_embargo.py",
    "scripts/build_submission_package.py",
    "tests/test_check_public_release_embargo.py",
    "tests/test_build_submission_package.py",
)
# Source code that mentions the marker does so to enforce it; documents, notes, data and notebooks
# that carry it are private.
CODE_SUFFIXES = (
    ".py",
    ".pyi",
    ".sh",
    ".ps1",
    ".bat",
    ".cmd",
    ".js",
    ".ts",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".rs",
    ".go",
    ".java",
)

WAIVER_KEYS = frozenset(
    {"path", "rule", "sha256", "line", "match", "count", "reason", "approved_by", "note"}
)
ALLOWLIST_KEYS = frozenset({"path", "sha256", "reason", "approved_by", "note"})


@dataclass
class Finding:
    rule: str
    path: str
    message: str
    line: int | None = None
    severity: str = "error"
    excerpt: str | None = None
    waived_by: str | None = None

    def where(self) -> str:
        return f"{self.path}:{self.line}" if self.line else self.path

    def describe(self, redact: bool = False) -> str:
        if self.excerpt is None or redact:
            return self.message
        return f"{self.message}: {self.excerpt!r}"


@dataclass
class Report:
    root: str
    mode: str
    source: str = "filesystem"
    files_scanned: int = 0
    text_files: int = 0
    binary_files: int = 0
    bytes_scanned: int = 0
    head: str | None = None
    commits_scanned: int = 0
    findings: list[Finding] = field(default_factory=list)
    placeholders: list[Finding] = field(default_factory=list)
    unused_waivers: list[dict[str, Any]] = field(default_factory=list)
    inventory: dict[str, str] = field(default_factory=dict)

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
            "source": self.source,
            "ok": self.ok,
            "files_scanned": self.files_scanned,
            "text_files": self.text_files,
            "binary_files": self.binary_files,
            "bytes_scanned": self.bytes_scanned,
            "head": self.head,
            "commits_scanned": self.commits_scanned,
            "errors": [asdict(f) for f in self.errors],
            "warnings": [asdict(f) for f in self.warnings],
            "waived": [asdict(f) for f in self.waived],
            "placeholders": [asdict(f) for f in self.placeholders],
            "unused_waivers": self.unused_waivers,
            "inventory": dict(sorted(self.inventory.items())),
        }


class _Sink:
    """Collects findings, at most MAX_FINDINGS_PER_RULE per file and rule, then one summary line."""

    def __init__(self, report: Report) -> None:
        self.report = report
        self.counts: Counter[tuple[str, str]] = Counter()
        self.severity: dict[tuple[str, str], str] = {}

    def add(self, finding: Finding) -> None:
        key = (finding.path, finding.rule)
        self.counts[key] += 1
        self.severity.setdefault(key, finding.severity)
        if self.counts[key] > MAX_FINDINGS_PER_RULE:
            return
        target = self.report.placeholders if finding.rule == "placeholder" else self.report.findings
        target.append(finding)

    def close(self) -> None:
        for (path, rule), n in sorted(self.counts.items()):
            extra = n - MAX_FINDINGS_PER_RULE
            if extra > 0:
                # The summary has no line and no excerpt, so no waiver can match it.
                target = self.report.placeholders if rule == "placeholder" else self.report.findings
                target.append(
                    Finding(
                        rule,
                        path,
                        f"{extra} more findings of this rule in this file are not listed",
                        severity=self.severity[(path, rule)],
                    )
                )


# ---------------------------------------------------------------------------------------------
# Inputs: waivers, binary allowlist, receipt
# ---------------------------------------------------------------------------------------------


class InputError(ValueError):
    """A waiver, allowlist or receipt file that is malformed."""


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputError(f"{path}: not valid JSON ({exc})") from exc
    except RecursionError as exc:
        raise InputError(f"{path}: JSON nested too deeply") from exc
    except UnicodeDecodeError as exc:
        raise InputError(f"{path}: not UTF-8 ({exc})") from exc


def _require_str(source: Path, where: str, entry: dict[str, Any], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{source}: {where} needs a non-empty string {key!r}")
    return value


def load_waivers(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    raw = _load_json(path)
    entries = raw.get("waivers", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise InputError(f"{path}: 'waivers' must be a list")
    out = []
    for i, entry in enumerate(entries):
        where = f"waiver {i}"
        if not isinstance(entry, dict):
            raise InputError(f"{path}: {where} is not an object")
        unknown = sorted(set(entry) - WAIVER_KEYS)
        if unknown:
            raise InputError(f"{path}: {where} has unknown keys {unknown}")
        for key in ("path", "rule", "sha256", "match", "reason", "approved_by"):
            _require_str(path, where, entry, key)
        if not SHA256_HEX_RE.fullmatch(entry["sha256"]):
            raise InputError(f"{path}: {where}: sha256 must be 64 lowercase hex digits")
        line = entry.get("line")
        if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
            raise InputError(f"{path}: {where}: line must be a positive integer or null")
        count = entry.get("count", 1)
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise InputError(f"{path}: {where}: count must be a positive integer")
        out.append({**entry, "line": line, "count": count})
    return out


def load_binary_allowlist(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    raw = _load_json(path)
    entries = raw.get("files", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise InputError(f"{path}: 'files' must be a list")
    out: dict[str, dict[str, Any]] = {}
    for i, entry in enumerate(entries):
        where = f"allowlist entry {i}"
        if not isinstance(entry, dict):
            raise InputError(f"{path}: {where} is not an object")
        unknown = sorted(set(entry) - ALLOWLIST_KEYS)
        if unknown:
            raise InputError(f"{path}: {where} has unknown keys {unknown}")
        for key in ("path", "sha256", "reason"):
            _require_str(path, where, entry, key)
        if not SHA256_HEX_RE.fullmatch(entry["sha256"]):
            raise InputError(f"{path}: {where}: sha256 must be 64 lowercase hex digits")
        out[str(PurePosixPath(entry["path"]))] = dict(entry)
    return out


def load_receipt(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    raw = _load_json(path)
    files = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files, list):
        raise InputError(f"{path}: a build receipt needs a 'files' list")
    for i, entry in enumerate(files):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or not isinstance(entry.get("sha256"), str)
            or not SHA256_HEX_RE.fullmatch(entry["sha256"])
        ):
            raise InputError(f"{path}: receipt file entry {i} needs a path and a sha256")
    return raw


# ---------------------------------------------------------------------------------------------
# Text decoding helpers
# ---------------------------------------------------------------------------------------------


def decode_text(data: bytes) -> tuple[str | None, str]:
    """(text, encoding) for UTF-8 or byte-order-marked UTF-16/32 data; (None, "binary") otherwise."""
    for bom, encoding in (
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if data.startswith(bom):
            try:
                return data.decode(encoding), encoding
            except UnicodeDecodeError:
                return None, "binary"
    if b"\x00" in data[:SNIFF_BYTES]:
        return None, "binary"
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return None, "binary"


def _byte_views(data: bytes) -> Iterator[tuple[str, str]]:
    """The ways a marker or credential can sit in raw bytes: one byte per character, or UTF-16."""
    yield "bytes", data.decode("latin-1")
    for encoding in ("utf-16-le", "utf-16-be"):
        for offset in (0, 1):
            chunk = data[offset:]
            chunk = chunk[: len(chunk) - (len(chunk) % 2)]
            yield "UTF-16", chunk.decode(encoding, errors="replace")


def _hard_hits_in_str(text: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if MARKER_RE.search(text):
        hits.append(("private-marker", "private-document marker"))
    for label, rx in SECRET_RES:
        if rx.search(text):
            hits.append(("secret", f"looks like a {label}"))
    return hits


def _hard_hits_in_bytes(data: bytes) -> list[tuple[str, str]]:
    seen: dict[tuple[str, str], str] = {}
    for view_name, view in _byte_views(data):
        for rule, message in _hard_hits_in_str(view):
            seen.setdefault((rule, message), view_name)
    return [(rule, f"{message} ({view})") for (rule, message), view in seen.items()]


def _decoded_variants(line: str) -> list[tuple[str, str]]:
    """The line after decoding escapes, HTML entities or URL encoding, where that changes it."""
    variants = []
    if "\\" in line:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                decoded = line.encode("latin-1", "backslashreplace").decode("unicode_escape")
            except (UnicodeDecodeError, ValueError):
                decoded = line
        if decoded != line:
            variants.append(("escapes", decoded))
    if "&" in line:
        decoded = html.unescape(line)
        if decoded != line:
            variants.append(("HTML entities", decoded))
    if "%" in line:
        decoded = urllib.parse.unquote(line)
        if decoded != line:
            variants.append(("URL encoding", decoded))
    return variants


def _encoded_payloads(line: str) -> Iterator[tuple[str, bytes]]:
    """Short base64 and hex tokens decoded, so a marker or a key cannot hide inside them."""
    for m in B64_TOKEN_RE.finditer(line):
        token = m.group(0).rstrip("=")
        if len(token) > MIN_BASE64_RUN * 4:
            continue  # long runs are embedded binaries, reported on their own
        for candidate in (token, token.replace("-", "+").replace("_", "/")):
            try:
                yield (
                    "base64",
                    base64.b64decode(candidate + "=" * (-len(candidate) % 4), validate=True),
                )
                break
            except (binascii.Error, ValueError):
                continue
    for m in HEX_TOKEN_RE.finditer(line):
        try:
            yield "hex", bytes.fromhex(m.group(0))
        except ValueError:
            continue


def _pattern_hits(line: str, final: bool) -> list[tuple[str, str, str | None, str]]:
    """(rule, message, excerpt, severity) for every pattern rule that matches one line."""
    hits: list[tuple[str, str, str | None, str]] = []
    for rule, message in _hard_hits_in_str(line):
        hits.append((rule, message, None, "error"))
    for rx in TRANSFORMS_RES:
        m = rx.search(line)
        if m:
            hits.append(
                (
                    "transforms-ref",
                    (
                        "reference to volume properties.transforms, which upstream removes after "
                        "2026-12-31"
                    ),
                    m.group(0).strip(),
                    "error",
                )
            )
            break
    for label, rx in PRIVATE_REF_RES:
        m = rx.search(line)
        if m:
            hits.append(("private-ref", label, m.group(0), "error" if final else "warning"))
    return hits


# ---------------------------------------------------------------------------------------------
# The private corpus
# ---------------------------------------------------------------------------------------------


def _normalize_corpus_line(line: str) -> str:
    text = " ".join(line.split())
    return text.strip("#>*-+|`_ \t")


def _iter_strings(value: Any) -> Iterator[str]:
    """Every string key and value of a parsed JSON or TOML document, without recursion."""
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for k, item in v.items():
                if isinstance(k, str):
                    yield k
                stack.append(item)
        elif isinstance(v, list):
            stack.extend(v)


def _shingles(text: str) -> Iterator[str]:
    words = WORD_RE.findall(text.lower())
    for i in range(len(words) - SHINGLE_WORDS + 1):
        yield " ".join(words[i : i + SHINGLE_WORDS])


@dataclass
class PrivateCorpus:
    lines: dict[str, str] = field(default_factory=dict)
    shingles: dict[str, str] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.lines or self.shingles)

    def add_text(self, text: str, source: str) -> None:
        for raw in text.splitlines():
            norm = _normalize_corpus_line(raw)
            if len(norm) >= MIN_CORPUS_LINE:
                self.lines.setdefault(norm, source)
        for shingle in _shingles(text):
            self.shingles.setdefault(shingle, source)


def load_private_corpus(paths: Sequence[Path]) -> PrivateCorpus:
    """Index the private documents: their long lines and every run of SHINGLE_WORDS words.

    For `.jsonl` files only the records that carry the private marker count. Files are decoded as
    UTF-8 or byte-order-marked UTF-16/32; other files are skipped and listed in `skipped`.
    """
    corpus = PrivateCorpus()
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*") if q.is_file() and not q.is_symlink()))
        elif p.is_file():
            files.append(p)
    for f in files:
        try:
            if f.stat().st_size > MAX_CORPUS_FILE_BYTES:
                corpus.skipped.append(f"{f} (over {MAX_CORPUS_FILE_BYTES:,} bytes)")
                continue
            text, _ = decode_text(f.read_bytes())
        except OSError as exc:
            corpus.skipped.append(f"{f} ({exc.__class__.__name__})")
            continue
        if text is None:
            corpus.skipped.append(f"{f} (not text)")
            continue
        corpus.sources.append(str(f))
        if f.name.lower().endswith(".jsonl"):
            for raw_line in text.splitlines():
                if not MARKER_RE.search(raw_line):
                    continue
                try:
                    record = json.loads(raw_line)
                except (json.JSONDecodeError, RecursionError):
                    corpus.add_text(raw_line, f.name)
                    continue
                for s in _iter_strings(record):
                    corpus.add_text("\n".join(re.split(r"(?<=[.;:!?])\s+", s)), f.name)
        else:
            corpus.add_text(text, f.name)
    return corpus


def discover_private_corpus(lab_root: Path, extra: Sequence[Path] = ()) -> PrivateCorpus:
    """The lab's private documents: tracked and untracked (not ignored) files carrying the marker.

    Source code and the files that enforce the marker are left out. `extra` adds documents kept
    outside the repository, such as the research ledger on the data drive.
    """
    lab_root = Path(lab_root)
    rels: list[str] = []
    out = _git(["ls-files", "-z", "--cached", "--others", "--exclude-standard"], lab_root)
    if out is not None and out.returncode == 0:
        rels = sorted({p for p in out.stdout.split("\0") if p})
    else:
        for dirpath, dirnames, filenames in os.walk(lab_root):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            rels.extend(
                (Path(dirpath) / n).relative_to(lab_root).as_posix() for n in sorted(filenames)
            )
    selected: list[Path] = []
    for rel in rels:
        if rel.startswith(CORPUS_EXCLUDE) or rel.lower().endswith(CODE_SUFFIXES):
            continue
        path = lab_root / rel
        try:
            if path.is_symlink() or not path.is_file():
                continue
            if path.stat().st_size > MAX_CORPUS_FILE_BYTES:
                continue
            text, _ = decode_text(path.read_bytes())
        except OSError:
            continue
        if text is not None and MARKER_RE.search(text):
            selected.append(path)
    return load_private_corpus([*selected, *extra])


# ---------------------------------------------------------------------------------------------
# Enumerating what would be published
# ---------------------------------------------------------------------------------------------


def _git(
    args: Sequence[str], cwd: Path, *, input_text: str | None = None
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=str(cwd),
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class Entry:
    rel: str
    label: str
    kind: str  # file, symlink, gitlink, special
    size: int = 0
    fs_path: Path | None = None
    blob: str | None = None
    link_target: str | None = None
    at_tip: bool = True


def _reserved_reason(rel: str) -> str | None:
    parts = PurePosixPath(rel).parts
    for part in parts:
        if part in RESERVED_NAMES:
            return f"version-control metadata ({part})"
    for part in parts[:-1]:
        if part in JUNK_DIR_NAMES or part.endswith(".egg-info"):
            return f"environment or cache folder ({part})"
    return None


def _walk_filesystem(root: Path, sink: _Sink, *, skip_top_git: bool) -> list[Entry]:
    entries: list[Entry] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        rel_dir = here.relative_to(root)
        keep = []
        for d in sorted(dirnames):
            full = here / d
            rel = (rel_dir / d).as_posix()
            if full.is_symlink():
                entries.append(Entry(rel, rel, "symlink", link_target=os.readlink(full)))
            elif skip_top_git and rel == ".git":
                continue
            elif d in RESERVED_NAMES or d in JUNK_DIR_NAMES or d.endswith(".egg-info"):
                # Reported once and not read: the release cannot pass with it, so nothing hides.
                sink.add(Finding("reserved-path", rel + "/", "folder that must never be published"))
            else:
                keep.append(d)
        dirnames[:] = keep
        for name in sorted(filenames):
            full = here / name
            rel = (rel_dir / name).as_posix()
            if full.is_symlink():
                entries.append(Entry(rel, rel, "symlink", link_target=os.readlink(full)))
            elif full.is_file():
                entries.append(Entry(rel, rel, "file", size=full.stat().st_size, fs_path=full))
            else:
                entries.append(Entry(rel, rel, "special"))
    return entries


def _walk_git(root: Path, report: Report, sink: _Sink) -> list[Entry] | None:
    """Every blob that pushing any ref (or committing the index) would publish, with its mode."""
    probe = _git(["rev-parse", "--is-shallow-repository"], root)
    if probe is None or probe.returncode != 0:
        sink.add(Finding("uninspectable", ".git", "git cannot read this repository"))
        return None
    if probe.stdout.strip() == "true":
        sink.add(
            Finding(
                "shared-history",
                ".git",
                "shallow clone: its history cannot be checked; clone without --depth",
            )
        )
    head = _git(["rev-parse", "--verify", "-q", "HEAD"], root)
    report.head = head.stdout.strip() if head is not None and head.returncode == 0 else None
    revs = _git(["rev-list", "--all"], root)
    commits = revs.stdout.split() if revs is not None and revs.returncode == 0 else []
    report.commits_scanned = len(commits)
    report.source = "git"

    seen: dict[tuple[str, str, str], Entry] = {}

    def add(mode: str, sha: str, rel: str, label: str, at_tip: bool) -> None:
        key = (rel, sha, mode)
        if key in seen:
            if at_tip:
                seen[key].at_tip = True
                seen[key].label = rel
            return
        if mode == "160000":
            kind = "gitlink"
        elif mode == "120000":
            kind = "symlink"
        elif mode in ("100644", "100755", "100664"):
            kind = "file"
        else:
            kind = "special"
        seen[key] = Entry(rel, label, kind, blob=sha, at_tip=at_tip)

    ordered = ([report.head] if report.head else []) + [c for c in commits if c != report.head]
    for commit in ordered:
        listing = _git(["ls-tree", "-r", "-z", "--full-tree", commit], root)
        if listing is None or listing.returncode != 0:
            sink.add(Finding("uninspectable", ".git", f"cannot list commit {commit[:12]}"))
            continue
        for item in listing.stdout.split("\0"):
            if not item:
                continue
            meta, _, rel = item.partition("\t")
            mode, _otype, sha = meta.split()
            at_tip = commit == report.head
            add(mode, sha, rel, rel if at_tip else f"{rel} (in commit {commit[:12]})", at_tip)
    staged = _git(["ls-files", "-s", "-z"], root)
    if staged is not None and staged.returncode == 0:
        for item in staged.stdout.split("\0"):
            if not item:
                continue
            meta, _, rel = item.partition("\t")
            mode, sha, _stage = meta.split()
            add(mode, sha, rel, f"{rel} (staged)", False)

    entries = list(seen.values())
    blobs = sorted({e.blob for e in entries if e.kind in ("file", "symlink") and e.blob})
    sizes: dict[str, int] = {}
    if blobs:
        check = _git(
            ["cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
            root,
            input_text="\n".join(blobs) + "\n",
        )
        if check is None or check.returncode != 0:
            sink.add(Finding("uninspectable", ".git", "cannot read blob sizes"))
            return None
        for line in check.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1] == "blob":
                sizes[parts[0]] = int(parts[2])
    for e in entries:
        if e.blob in sizes:
            e.size = sizes[e.blob]
        elif e.kind in ("file", "symlink"):
            e.kind = "special"
    # Blobs reachable without a path in any tree (a tag that points straight at a blob, say).
    objects = _git(["rev-list", "--objects", "--all", "--indexed-objects"], root)
    if objects is not None and objects.returncode == 0:
        known = {e.blob for e in entries}
        loose = sorted({ln.split()[0] for ln in objects.stdout.splitlines() if ln} - known)
        if loose:
            check = _git(
                ["cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
                root,
                input_text="\n".join(loose) + "\n",
            )
            for line in (check.stdout if check is not None else "").splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[1] == "blob":
                    entries.append(
                        Entry(
                            f"(object {parts[0][:12]})",
                            f"(object {parts[0][:12]})",
                            "file",
                            size=int(parts[2]),
                            blob=parts[0],
                            at_tip=False,
                        )
                    )
    return sorted(entries, key=lambda e: (not e.at_tip, e.rel, e.label))


@contextlib.contextmanager
def _open_entry(root: Path, entry: Entry) -> Iterator[BinaryIO]:
    if entry.fs_path is not None:
        with entry.fs_path.open("rb") as fh:
            yield fh
        return
    proc = subprocess.Popen(
        ["git", "--no-optional-locks", "cat-file", "blob", str(entry.blob)],
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        yield proc.stdout
    finally:
        proc.stdout.close()
        proc.wait(timeout=300)


# ---------------------------------------------------------------------------------------------
# Content classification: CT signatures and containers
# ---------------------------------------------------------------------------------------------


def _suffix_is_ct(name: str) -> str | None:
    lower = name.lower()
    for suffix in CT_SUFFIXES:
        if lower.endswith(suffix):
            return suffix
    return None


def _ct_by_name(rel: str) -> str | None:
    parts = PurePosixPath(rel).parts
    if not parts:
        return None
    suffix = _suffix_is_ct(parts[-1])
    if suffix:
        return f"'{suffix}' file"
    if parts[-1] in ZARR_METADATA_NAMES:
        return "Zarr metadata"
    if any(p.lower().endswith(STORE_SUFFIXES) for p in parts[:-1]):
        return "file inside a volume store"
    return None


def _hdf5_offsets(size: int) -> Iterator[int]:
    yield 0
    offset = 512
    while offset + 8 <= size:
        yield offset
        offset *= 2


def _ct_magic(data: bytes, size: int | None = None) -> str | None:
    """Name the CT/volume format whose signature `data` (the start of a file) carries."""
    head = data
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF image"
    if head[:4] in (b"II+\x00", b"MM\x00+"):
        return "BigTIFF image"
    if head[:6] == b"\x93NUMPY":
        return "NumPy array"
    for offset in _hdf5_offsets(len(head) if size is None else size):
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


def _container_kind(head: bytes) -> str | None:
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        return "zip"
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if head[:3] == b"BZh" and head[3:4].isdigit() and head[4:10] == b"1AY&SY":
        return "bzip2"
    if head[:6] == b"\xfd7zXZ\x00":
        return "xz"
    if head[:4] == b"\x28\xb5\x2f\xfd":
        return "zstd"
    if head[:6] == b"7z\xbc\xaf\x27\x1c":
        return "7z"
    if head[:6] == b"Rar!\x1a\x07":
        return "rar"
    if head[257:262] == b"ustar":
        return "tar"
    return None


class _OverBudget(Exception):
    pass


@dataclass
class _Budget:
    members: int = 0
    bytes: int = 0

    def take_member(self) -> None:
        self.members += 1
        if self.members > MAX_ARCHIVE_MEMBERS:
            raise _OverBudget(f"more than {MAX_ARCHIVE_MEMBERS:,} archive members")

    @property
    def room(self) -> int:
        return MAX_DECOMPRESSED_BYTES - self.bytes

    def spend(self, n: int) -> None:
        self.bytes += n
        if self.bytes > MAX_DECOMPRESSED_BYTES:
            raise _OverBudget(f"more than {MAX_DECOMPRESSED_BYTES:,} bytes once decompressed")


def _decompress(kind: str, data: bytes, limit: int) -> bytes:
    """Decompress a gzip, bzip2 or xz stream (all members), refusing to produce more than limit."""
    out = bytearray()
    rest = data
    while rest:
        if kind == "gzip":
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out += d.decompress(rest, limit - len(out) + 1)
            while d.unconsumed_tail and len(out) <= limit:
                out += d.decompress(d.unconsumed_tail, limit - len(out) + 1)
            if len(out) > limit:
                raise _OverBudget(f"decompresses to more than {limit:,} bytes")
            if not d.eof:
                raise ValueError("truncated gzip stream")
            rest = d.unused_data
            if not rest.startswith(b"\x1f\x8b"):
                break
        else:
            d = bz2.BZ2Decompressor() if kind == "bzip2" else lzma.LZMADecompressor()
            out += d.decompress(rest, max_length=limit - len(out) + 1)
            while not d.eof and not d.needs_input and len(out) <= limit:
                out += d.decompress(b"", max_length=limit - len(out) + 1)
            if len(out) > limit:
                raise _OverBudget(f"decompresses to more than {limit:,} bytes")
            if not d.eof:
                raise ValueError(f"truncated {kind} stream")
            rest = d.unused_data
            if not rest or _container_kind(rest[:16]) != kind:
                break
    return bytes(out)


def _png_text(data: bytes, budget: _Budget) -> list[bytes]:
    """Text chunks of a PNG (tEXt, zTXt, iTXt), decompressed. Raises ValueError on a corrupt one."""
    out = []
    pos = 8
    while pos + 8 <= len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        ctype = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        if ctype == b"tEXt":
            out.append(body)
        elif ctype == b"zTXt":
            keyword, _, rest = body.partition(b"\x00")
            try:
                text = zlib.decompressobj().decompress(rest[1:], budget.room + 1)
            except zlib.error as exc:
                raise ValueError(f"corrupt zTXt chunk ({exc})") from exc
            budget.spend(len(text))
            out.append(keyword + b" " + text)
        elif ctype == b"iTXt":
            keyword, _, rest = body.partition(b"\x00")
            compressed = rest[:1] == b"\x01"
            _lang, _, rest = rest[2:].partition(b"\x00")
            translated, _, text = rest.partition(b"\x00")
            if compressed:
                try:
                    text = zlib.decompressobj().decompress(text, budget.room + 1)
                except zlib.error as exc:
                    raise ValueError(f"corrupt iTXt chunk ({exc})") from exc
                budget.spend(len(text))
            out.append(keyword + b" " + translated + b" " + text)
        elif ctype == b"IEND":
            break
        pos += 12 + length
    return out


_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)


def _pdf_streams(data: bytes, budget: _Budget) -> list[bytes]:
    out = []
    for m in _PDF_STREAM_RE.finditer(data):
        try:
            text = zlib.decompressobj().decompress(m.group(1), budget.room + 1)
        except zlib.error:
            continue
        budget.spend(len(text))
        out.append(text)
    return out


# ---------------------------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------------------------


@dataclass
class _Context:
    root: Path
    final: bool
    sink: _Sink
    report: Report
    allow: dict[str, dict[str, Any]]
    corpus: PrivateCorpus
    max_text_bytes: int
    hashes: dict[str, str] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)

    @property
    def ref_severity(self) -> str:
        return "error" if self.final else "warning"


def _check_name(ctx: _Context, label: str, name: str, where: str) -> None:
    if MARKER_RE.search(name):
        ctx.sink.add(Finding("private-marker", label, f"private-document marker in {where}"))
    for rule, message in _hard_hits_in_str(name):
        if rule == "secret":
            ctx.sink.add(Finding(rule, label, f"{message} in {where}"))
    what = _ct_by_name(name)
    if what:
        ctx.sink.add(
            Finding("raw-ct", label, f"{what} ({where}): CT volume data is never published")
        )


def _scan_member(
    ctx: _Context, label: str, member: str, data: bytes, depth: int, budget: _Budget
) -> None:
    """Hard checks on one decompressed archive member, then into it if it is an archive too."""
    where = f"archive member {member!r}"
    magic = _ct_magic(data)
    if magic:
        ctx.sink.add(
            Finding("raw-ct", label, f"{magic} in {where}: CT volume data is never published")
        )
    for rule, message in _hard_hits_in_bytes(data):
        ctx.sink.add(Finding(rule, label, f"{message} in {where}"))
    text, _ = decode_text(data)
    if text is not None:
        _hard_text_scan(ctx, label, text, f" in {where}")
    _inspect_nested(ctx, label, member, data, depth, budget)


def _inspect_nested(
    ctx: _Context, label: str, name: str, data: bytes, depth: int, budget: _Budget
) -> None:
    kind = _container_kind(data[:SNIFF_BYTES])
    if kind:
        _inspect_container(ctx, label, name, data, kind, depth + 1, budget)
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        try:
            chunks = _png_text(data, budget)
        except ValueError as exc:
            ctx.sink.add(Finding("uninspectable", label, f"PNG {name!r}: {exc}"))
            chunks = []
        for chunk in chunks:
            for rule, message in _hard_hits_in_bytes(chunk):
                ctx.sink.add(Finding(rule, label, f"{message} in a PNG text chunk of {name!r}"))
    elif data[:5] == b"%PDF-":
        if b"/Encrypt" in data:
            ctx.sink.add(Finding("uninspectable", label, f"encrypted PDF ({name!r})"))
        for stream in _pdf_streams(data, budget):
            for rule, message in _hard_hits_in_bytes(stream):
                ctx.sink.add(Finding(rule, label, f"{message} in a PDF stream of {name!r}"))


def _inspect_container(
    ctx: _Context, label: str, name: str, data: bytes, kind: str, depth: int, budget: _Budget
) -> None:
    def refuse(reason: str) -> None:
        ctx.sink.add(Finding("uninspectable", label, f"{kind} archive {name!r}: {reason}"))

    if depth > MAX_ARCHIVE_DEPTH:
        refuse(f"archives nested more than {MAX_ARCHIVE_DEPTH} deep")
        return
    if kind in ("zstd", "7z", "rar"):
        refuse("the check cannot look inside this format")
        return
    try:
        if kind == "zip":
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    budget.take_member()
                    _check_name(ctx, label, info.filename, f"archive member name in {name!r}")
                    if info.is_dir():
                        continue
                    mode = (info.external_attr >> 16) & 0o170000
                    if mode == 0o120000:
                        ctx.sink.add(
                            Finding("symlink", label, f"link {info.filename!r} in {name!r}")
                        )
                        continue
                    if info.flag_bits & 0x1:
                        refuse(f"member {info.filename!r} is encrypted")
                        continue
                    if info.file_size > budget.room:
                        raise _OverBudget(f"member {info.filename!r} is too large to inspect")
                    with zf.open(info) as fh:
                        member = fh.read(budget.room + 1)
                    budget.spend(len(member))
                    _scan_member(ctx, label, f"{name}/{info.filename}", member, depth, budget)
        elif kind == "tar":
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
                for info in tf:
                    budget.take_member()
                    _check_name(ctx, label, info.name, f"archive member name in {name!r}")
                    if info.issym() or info.islnk():
                        ctx.sink.add(Finding("symlink", label, f"link {info.name!r} in {name!r}"))
                        continue
                    if not info.isfile():
                        continue
                    if info.size > budget.room:
                        raise _OverBudget(f"member {info.name!r} is too large to inspect")
                    fh = tf.extractfile(info)
                    member = fh.read(info.size) if fh is not None else b""
                    budget.spend(len(member))
                    _scan_member(ctx, label, f"{name}/{info.name}", member, depth, budget)
        else:
            inner = _decompress(kind, data, budget.room)
            budget.spend(len(inner))
            inner_name = re.sub(r"\.(gz|tgz|bz2|xz)$", "", name, flags=re.IGNORECASE)
            _scan_member(ctx, label, f"{inner_name} (decompressed)", inner, depth, budget)
    except _OverBudget as exc:
        refuse(str(exc))
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        tarfile.TarError,
        NotImplementedError,
        RuntimeError,
        OSError,
        EOFError,
        ValueError,
        zlib.error,
        lzma.LZMAError,
    ) as exc:
        refuse(f"cannot be read ({exc.__class__.__name__}: {exc})")


def _hard_text_scan(ctx: _Context, label: str, text: str, where: str) -> None:
    """Marker and credential checks on decoded text, its escaped forms and encoded tokens."""
    for line in text.splitlines():
        for rule, message in _hard_hits_in_str(line):
            ctx.sink.add(Finding(rule, label, f"{message}{where}"))
        for kind, decoded in _decoded_variants(line):
            for rule, message in _hard_hits_in_str(decoded):
                ctx.sink.add(Finding(rule, label, f"{message} after decoding {kind}{where}"))
        for kind, payload in _encoded_payloads(line):
            for rule, message in _hard_hits_in_bytes(payload):
                ctx.sink.add(Finding(rule, label, f"{message} inside a {kind} token{where}"))


def _scan_text(ctx: _Context, entry: Entry, text: str, encoding: str) -> None:
    label, final = entry.label, ctx.final
    sink = ctx.sink
    if encoding not in ("utf-8", "utf-8-sig"):
        # Not a leak by itself (the checks decode it), but text should be published as UTF-8.
        sink.add(
            Finding(
                "text-encoding", label, f"{encoding} text: publish text as UTF-8", None, "warning"
            )
        )
    line_counts: Counter[str] = Counter()
    lines = text.splitlines()
    long_lines: dict[int, str] = {}
    # Prose and data are matched word by word. Code is matched by whole lines only: code from the
    # same lab shares technical phrasing with lab notes by construction, and the internal
    # references that do leak into code (paths, ledger ids, document names) have their own rule.
    prose = not entry.rel.lower().endswith(CODE_SUFFIXES)
    for lineno, line in enumerate(lines, start=1):
        raw = _pattern_hits(line, final)
        for rule, message, excerpt, severity in raw:
            line_counts[rule] += 1
            sink.add(Finding(rule, label, message, lineno, severity, excerpt))
        base = Counter(rule for rule, *_ in raw)
        for kind, decoded in _decoded_variants(line):
            hits = _pattern_hits(decoded, final)
            extra = Counter(rule for rule, *_ in hits)
            for rule, message, excerpt, severity in hits:
                if extra[rule] > base[rule]:
                    extra[rule] -= 1
                    line_counts[rule] += 1
                    sink.add(
                        Finding(
                            rule,
                            label,
                            f"{message}, after decoding {kind}",
                            lineno,
                            severity,
                            excerpt,
                        )
                    )
        for kind, payload in _encoded_payloads(line):
            for rule, message in _hard_hits_in_bytes(payload):
                line_counts[rule] += 1
                sink.add(Finding(rule, label, f"{message} inside a {kind} token", lineno))
        for m in PLACEHOLDER_RE.finditer(line):
            sink.add(
                Finding(
                    "placeholder",
                    label,
                    "placeholder",
                    lineno,
                    "error" if final else "info",
                    m.group(0),
                )
            )
        for m in DATA_URI_RE.finditer(line):
            if len(m.group(1)) >= MIN_DATA_URI_PAYLOAD:
                sink.add(
                    Finding(
                        "embedded-binary",
                        label,
                        "data: URI with a base64 payload",
                        lineno,
                        excerpt=f"{len(m.group(1))} base64 characters",
                    )
                )
        m = BASE64_RUN_RE.search(line)
        if m and _decodes_as_base64(m.group(0)):
            sink.add(
                Finding(
                    "embedded-binary",
                    label,
                    "long base64 run (embedded binary data)",
                    lineno,
                    excerpt=f"{len(m.group(0))} base64 characters",
                )
            )
        if ctx.corpus:
            norm = _normalize_corpus_line(line)
            if len(norm) >= MIN_CORPUS_LINE and (
                not prose or len(WORD_RE.findall(norm.lower())) < SHINGLE_WORDS
            ):
                long_lines[lineno] = norm
    _structured_strings(ctx, entry, text, line_counts)
    if ctx.corpus:
        _copied_text(ctx, label, lines if prose else [], long_lines)


def _structured_strings(ctx: _Context, entry: Entry, text: str, line_counts: Counter[str]) -> None:
    """String literals and JSON/TOML strings, decoded: a marker or key hidden by escaping."""
    lower = entry.rel.lower()
    strings: list[str] = []
    try:
        if lower.endswith((".json", ".ipynb")):
            strings = list(_iter_strings(json.loads(text)))
        elif lower.endswith(".toml"):
            strings = list(_iter_strings(tomllib.loads(text)))
        elif lower.endswith(".py"):
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    strings.append(node.value)
                elif isinstance(node, ast.Constant) and isinstance(node.value, bytes):
                    strings.append(node.value.decode("latin-1"))
    except (json.JSONDecodeError, tomllib.TOMLDecodeError, SyntaxError, ValueError, RecursionError):
        return  # parse errors are reported elsewhere; the line scan still covered the text
    found: Counter[tuple[str, str]] = Counter()
    for s in strings:
        for rule, message in _hard_hits_in_str(s):
            found[(rule, message)] += 1
    for (rule, message), n in found.items():
        if line_counts[rule] == 0:
            ctx.sink.add(Finding(rule, entry.label, f"{message} in {n} decoded string literal(s)"))


def _copied_text(ctx: _Context, label: str, lines: list[str], long_lines: dict[int, str]) -> None:
    corpus = ctx.corpus
    for lineno, norm in long_lines.items():
        source = corpus.lines.get(norm)
        if source:
            ctx.sink.add(
                Finding(
                    "private-copy",
                    label,
                    f"line copied from the private document {source}",
                    lineno,
                    excerpt=norm[:200],
                )
            )
    tokens = [
        (word, lineno)
        for lineno, line in enumerate(lines, start=1)
        for word in WORD_RE.findall(line.lower())
    ]
    i = 0
    while i + SHINGLE_WORDS <= len(tokens):
        shingle = " ".join(word for word, _ in tokens[i : i + SHINGLE_WORDS])
        source = corpus.shingles.get(shingle)
        if source:
            ctx.sink.add(
                Finding(
                    "private-copy",
                    label,
                    f"{SHINGLE_WORDS} or more words in a row copied from the private document "
                    f"{source}",
                    tokens[i][1],
                    excerpt=shingle,
                )
            )
            j = i + SHINGLE_WORDS
            while j + SHINGLE_WORDS <= len(tokens) and (
                " ".join(word for word, _ in tokens[j - SHINGLE_WORDS + 1 : j + 1])
                in corpus.shingles
            ):
                j += 1
            i = j
        else:
            i += 1


def _decodes_as_base64(run: str) -> bool:
    trimmed = run[: len(run) - (len(run) % 4)]
    try:
        base64.b64decode(trimmed, validate=True)
    except (binascii.Error, ValueError):
        return False
    return True


def _numeric_stats(value: Any) -> tuple[int, int]:
    """(largest numeric array, numbers in all arrays) of a parsed JSON document."""
    best = total = 0
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, list):
            numeric = sum(1 for x in v if isinstance(x, (int, float)) and not isinstance(x, bool))
            best = max(best, numeric)
            total += numeric
            stack.extend(x for x in v if isinstance(x, (list, dict)))
        elif isinstance(v, dict):
            stack.extend(x for x in v.values() if isinstance(x, (list, dict)))
    return best, total


def _check_json(ctx: _Context, entry: Entry, text: str) -> Any:
    label = entry.label
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        ctx.sink.add(Finding("invalid-json", label, f"does not parse: {exc.msg}", exc.lineno))
        return None
    except RecursionError:
        ctx.sink.add(Finding("invalid-json", label, "nested too deeply to parse"))
        return None
    biggest, total = _numeric_stats(data)
    if biggest > MAX_JSON_NUMERIC_ARRAY:
        ctx.sink.add(
            Finding(
                "embedded-binary",
                label,
                f"JSON array over {MAX_JSON_NUMERIC_ARRAY} numbers: raw voxel data belongs in the "
                "fetch-and-build script, never in the repository",
                excerpt=f"array of {biggest} numbers",
            )
        )
    elif total > MAX_JSON_NUMBERS_TOTAL:
        ctx.sink.add(
            Finding(
                "embedded-binary",
                label,
                f"JSON arrays hold over {MAX_JSON_NUMBERS_TOTAL} numbers in all: raw voxel data "
                "belongs in the fetch-and-build script, never in the repository",
                excerpt=f"{total} numbers in arrays",
            )
        )
    if entry.rel.lower().endswith(".ipynb"):
        cells = data.get("cells") if isinstance(data, dict) else None
        cells = cells if isinstance(cells, list) else []
        with_outputs = sum(
            1
            for cell in cells
            if isinstance(cell, dict) and isinstance(cell.get("outputs"), list) and cell["outputs"]
        )
        if with_outputs:
            ctx.sink.add(
                Finding(
                    "embedded-binary",
                    label,
                    "notebook cells keep their outputs; clear them before release",
                    excerpt=f"{with_outputs} cells with outputs",
                )
            )
    return data


def _check_license(ctx: _Context, label: str, text: str) -> None:
    norm = " ".join(text.split())
    body = " ".join(MIT_BODY.split())
    head = text.lstrip()[:400]
    if not (
        head.startswith("MIT License")
        and re.search(r"Copyright \(c\) \d{4}", head)
        and body in norm
    ):
        ctx.sink.add(
            Finding("license", label, "LICENSE does not hold the complete MIT license text")
        )


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and SHA256_HEX_RE.fullmatch(value) is not None


def _check_release_contract(ctx: _Context, rel: str, text: str) -> None:
    final = ctx.final

    def flag(message: str) -> None:
        ctx.sink.add(Finding("release-contract", rel, message, severity=ctx.ref_severity))

    def pending(value: Any) -> bool:
        return not final and (
            value is None or (isinstance(value, str) and PLACEHOLDER_RE.search(value) is not None)
        )

    if rel == ".python-version":
        if not re.fullmatch(r"\d+\.\d+(\.\d+)?", text.strip()):
            flag("must hold one Python version, such as 3.12")
        return
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return  # reported as invalid-json
    if rel == "WEIGHTS.json":
        weights = data.get("weights") if isinstance(data, dict) else None
        if not isinstance(weights, list) or not weights:
            flag("needs a non-empty 'weights' list")
            return
        checks = (
            ("name", lambda v: isinstance(v, str) and bool(v.strip()), "a name"),
            (
                "url",
                lambda v: isinstance(v, str) and re.fullmatch(r"https://\S+", v) is not None,
                "an https:// URL",
            ),
            ("sha256", _is_hex64, "64 lowercase hex digits"),
            (
                "bytes",
                lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0,
                "a positive byte count",
            ),
            ("license", lambda v: isinstance(v, str) and bool(v.strip()), "a license"),
            ("training_receipt_sha256", _is_hex64, "64 lowercase hex digits"),
            ("frozen_inference_config_sha256", _is_hex64, "64 lowercase hex digits"),
        )
        for i, item in enumerate(weights):
            if not isinstance(item, dict):
                flag(f"weights[{i}] is not an object")
                continue
            for key, valid, what in checks:
                value = item.get(key)
                if pending(value):
                    continue
                if not valid(value) or (
                    isinstance(value, str) and PLACEHOLDER_RE.search(value) is not None
                ):
                    flag(f"weights[{i}].{key} must be {what}")
    elif rel == "PUBLIC_TRAINING_DATA_MANIFEST.json":
        if not isinstance(data, dict) or data.get("schema") != TRAINING_MANIFEST_SCHEMA:
            flag(f"schema must be {TRAINING_MANIFEST_SCHEMA!r}")
            return
        records = data.get("records")
        if not isinstance(records, list) or not records:
            flag("needs a non-empty 'records' list")


def _parse_requirement_lines(text: str) -> tuple[list[tuple[int, str]], bool]:
    """Join backslash continuations; return (first line number, logical line) pairs, and whether
    the text ends in the middle of an entry."""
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
    return out, bool(buf)


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def check_lock_file(rel: str, text: str, report_or_sink: Report | _Sink) -> dict[str, str]:
    """Every entry must be `name==version` with valid sha256 hashes, listed once."""
    sink = report_or_sink if isinstance(report_or_sink, _Sink) else _Sink(report_or_sink)
    pins: dict[str, str] = {}
    entries, unfinished = _parse_requirement_lines(text)
    if unfinished:
        sink.add(Finding("unpinned-dependency", rel, "the lock ends in the middle of an entry"))
    variant = LOCK_VARIANTS.get(PurePosixPath(rel).stem)
    for lineno, logical in entries:
        if logical.startswith(("--index-url", "--extra-index-url", "--find-links", "-i ")):
            continue
        if logical.startswith(("-e ", "--editable", "-r ", "-c ", "--requirement", "--constraint")):
            sink.add(
                Finding(
                    "unpinned-dependency", rel, f"lock may not use {logical.split()[0]}", lineno
                )
            )
            continue
        req = logical.split(" --hash", 1)[0].strip()
        m = EXACT_PIN_RE.match(req)
        if not m:
            sink.add(Finding("unpinned-dependency", rel, f"not an exact pin: {req!r}", lineno))
            continue
        name, version = _normalize_name(m.group("name")), m.group("version")
        hashes = HASH_OPTION_RE.findall(logical)
        if not hashes:
            sink.add(Finding("unpinned-dependency", rel, f"no --hash for {req!r}", lineno))
        for value in hashes:
            algo, _, digest = value.partition(":")
            if algo != "sha256" or not SHA256_HEX_RE.fullmatch(digest):
                sink.add(
                    Finding(
                        "unpinned-dependency", rel, f"malformed hash for {name}: {value!r}", lineno
                    )
                )
        if name in pins:
            sink.add(Finding("unpinned-dependency", rel, f"{name} is listed twice", lineno))
        if variant is not None and name in TORCH_FAMILY and not variant.search(version):
            sink.add(
                Finding(
                    "unpinned-dependency",
                    rel,
                    f"{name}=={version} is the wrong build for requirements/{PurePosixPath(rel).name}",
                    lineno,
                )
            )
        pins[name] = version
    if not pins:
        sink.add(Finding("unpinned-dependency", rel, "lock file pins nothing"))
    return pins


def check_pyproject(rel: str, text: str, report_or_sink: Report | _Sink) -> dict[str, str]:
    """Every requirement (runtime, optional, groups, build) must be an exact `==` pin."""
    sink = report_or_sink if isinstance(report_or_sink, _Sink) else _Sink(report_or_sink)
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        sink.add(Finding("unpinned-dependency", rel, f"does not parse: {exc}"))
        return {}
    groups: list[tuple[str, Any]] = []
    project = data.get("project", {}) if isinstance(data.get("project"), dict) else {}
    groups.append(("project.dependencies", project.get("dependencies", [])))
    extras = project.get("optional-dependencies") or {}
    for extra, reqs in extras.items() if isinstance(extras, dict) else []:
        groups.append((f"project.optional-dependencies.{extra}", reqs))
    dep_groups = data.get("dependency-groups") or {}
    for name, reqs in dep_groups.items() if isinstance(dep_groups, dict) else []:
        groups.append((f"dependency-groups.{name}", [r for r in reqs if isinstance(r, str)]))
    build = data.get("build-system") or {}
    groups.append(
        ("build-system.requires", build.get("requires", []) if isinstance(build, dict) else [])
    )
    pins: dict[str, str] = {}
    for where, reqs in groups:
        if not isinstance(reqs, list):
            sink.add(Finding("unpinned-dependency", rel, f"{where} is not a list"))
            continue
        for req in reqs:
            m = EXACT_PIN_RE.match(str(req))
            if not m:
                sink.add(Finding("unpinned-dependency", rel, f"{where}: not an exact pin: {req!r}"))
                continue
            pins[_normalize_name(m.group("name"))] = m.group("version")
    return pins


def _compare_locks(
    sink: _Sink, pyproject_pins: dict[str, str], lock_pins: dict[str, dict[str, str]]
) -> None:
    for lock_rel, pins in sorted(lock_pins.items()):
        for name, version in sorted(pyproject_pins.items()):
            locked = pins.get(name)
            if locked is None:
                sink.add(
                    Finding(
                        "unpinned-dependency",
                        lock_rel,
                        f"{name}=={version} is pinned in pyproject.toml but missing from the lock",
                    )
                )
                continue
            same = locked.split("+", 1)[0] == version if name in TORCH_FAMILY else locked == version
            if not same:
                sink.add(
                    Finding(
                        "unpinned-dependency",
                        lock_rel,
                        f"{name}: lock has {locked}, pyproject.toml pins {version}",
                    )
                )


def _scan_large(ctx: _Context, entry: Entry, fh: BinaryIO) -> tuple[str, bool]:
    """Stream a file too large to hold: hash it, run the hard checks, report it. -> (sha, text?)"""
    h = hashlib.sha256()
    tail = b""
    pos = 0
    head = b""
    seen: set[tuple[str, str]] = set()
    hdf5 = False
    offsets = set(_hdf5_offsets(entry.size))
    while True:
        chunk = fh.read(STREAM_CHUNK)
        if not chunk:
            break
        if not head:
            head = chunk[:SNIFF_BYTES]
        h.update(chunk)
        for off in offsets:
            if (
                pos <= off < pos + len(chunk)
                and chunk[off - pos : off - pos + 8] == b"\x89HDF\r\n\x1a\n"
            ):
                hdf5 = True
        for rule, message in _hard_hits_in_bytes(tail + chunk):
            if (rule, message) not in seen:
                seen.add((rule, message))
                ctx.sink.add(Finding(rule, entry.label, message))
        tail = chunk[-STREAM_OVERLAP:]
        pos += len(chunk)
    magic = _ct_magic(head) or ("HDF5 file" if hdf5 else None)
    if magic:
        ctx.sink.add(
            Finding(
                "raw-ct", entry.label, f"{magic} (by content): CT volume data is never published"
            )
        )
    if _container_kind(head) or head[:8] == b"\x89PNG\r\n\x1a\n" or head[:5] == b"%PDF-":
        ctx.sink.add(
            Finding(
                "uninspectable",
                entry.label,
                f"archive or compressed file over {MAX_IN_MEMORY_BYTES:,} bytes",
            )
        )
    is_text = decode_text(head)[0] is not None or head.startswith(LFS_POINTER_PREFIX)
    return h.hexdigest(), is_text


def _scan_entry(ctx: _Context, entry: Entry) -> None:
    label, rel = entry.label, entry.rel
    sink = ctx.sink
    _check_name(ctx, label, rel, "the path")
    reason = _reserved_reason(rel)
    if reason:
        sink.add(Finding("reserved-path", label, f"{reason} must never be published"))
    for name, rx in PRIVATE_REF_RES:
        m = rx.search(rel)
        if m:
            sink.add(
                Finding(
                    "private-ref", label, f"{name} in the path", None, ctx.ref_severity, m.group(0)
                )
            )
    if entry.kind == "symlink":
        target = entry.link_target
        if target is None and entry.blob:
            with _open_entry(ctx.root, entry) as fh:
                target = fh.read(4096).decode("utf-8", "replace")
        sink.add(Finding("symlink", label, f"symbolic link to {target!r}"))
        return
    if entry.kind == "gitlink":
        sink.add(Finding("uninspectable", label, f"submodule (commit {entry.blob}): not checked"))
        return
    if entry.kind != "file":
        sink.add(Finding("uninspectable", label, "not a regular file"))
        return
    ctx.report.files_scanned += 1
    ctx.report.bytes_scanned += entry.size

    with _open_entry(ctx.root, entry) as fh:
        if entry.size > MAX_IN_MEMORY_BYTES:
            digest, is_text = _scan_large(ctx, entry, fh)
            data = None
        else:
            data = fh.read(MAX_IN_MEMORY_BYTES + 1)
            if len(data) > MAX_IN_MEMORY_BYTES:
                sink.add(Finding("uninspectable", label, "file grew while it was being read"))
                return
            digest = hashlib.sha256(data).hexdigest()
            is_text = False
    ctx.hashes[label] = digest
    if entry.at_tip:
        ctx.report.inventory[rel] = digest
    if data is None:
        if is_text:
            # Only the hard checks streamed through it; the reference, copy and transforms checks
            # did not run, so no waiver may let it through.
            ctx.report.text_files += 1
            sink.add(
                Finding(
                    "uninspectable",
                    label,
                    f"text file over {MAX_IN_MEMORY_BYTES:,} bytes: only the hard checks read it",
                )
            )
        else:
            ctx.report.binary_files += 1
            _check_binary_allowlist(ctx, entry, digest)
        return

    head = data[:SNIFF_BYTES]
    if head.startswith(LFS_POINTER_PREFIX):
        sink.add(
            Finding("uninspectable", label, "Git LFS pointer: the real file is not in the tree")
        )
    if not _ct_by_name(rel):
        magic = _ct_magic(data, len(data))
        if magic:
            sink.add(
                Finding("raw-ct", label, f"{magic} (by content): CT volume data is never published")
            )
    budget = _Budget()
    try:
        _inspect_nested(ctx, label, rel, data, 0, budget)
    except _OverBudget as exc:
        sink.add(Finding("uninspectable", label, str(exc)))

    text, encoding = decode_text(data)
    if text is None or _container_kind(head):
        ctx.report.binary_files += 1
        for rule, message in _hard_hits_in_bytes(data):
            sink.add(Finding(rule, label, f"{message} in binary content"))
        _check_binary_allowlist(ctx, entry, digest)
        return

    ctx.report.text_files += 1
    if "\x00" in text:
        for rule, message in _hard_hits_in_bytes(data):
            sink.add(Finding(rule, label, f"{message} in binary content"))
    if entry.size > ctx.max_text_bytes:
        sink.add(
            Finding(
                "oversize",
                label,
                f"text file over the {ctx.max_text_bytes:,}-byte limit",
                excerpt=f"{entry.size} bytes",
            )
        )
    _scan_text(ctx, entry, text, encoding)
    if rel.lower().endswith((".json", ".ipynb")):
        _check_json(ctx, entry, text)
    if entry.at_tip:
        ctx.texts[rel] = text


def _check_binary_allowlist(ctx: _Context, entry: Entry, digest: str) -> None:
    allowed = ctx.allow.get(entry.rel)
    if allowed is None:
        ctx.sink.add(
            Finding(
                "binary-file",
                entry.label,
                f"binary file ({entry.size:,} bytes) not in the binary allowlist",
            )
        )
    elif allowed["sha256"] != digest:
        ctx.sink.add(
            Finding(
                "binary-file",
                entry.label,
                f"allowlisted binary changed: sha256 {digest[:12]}..., allowlist says "
                f"{allowed['sha256'][:12]}...",
            )
        )


def _check_files_at_tip(
    ctx: _Context, required_files: Sequence[str], entries: Sequence[Entry]
) -> None:
    sink = ctx.sink
    kinds = {e.rel: e.kind for e in entries if e.at_tip}
    for req in required_files:
        kind = kinds.get(req)
        if kind is None:
            sink.add(
                Finding(
                    "missing-required",
                    req,
                    "required for the submission but missing",
                    severity=ctx.ref_severity,
                )
            )
        elif kind != "file":
            sink.add(
                Finding(
                    "missing-required",
                    req,
                    f"required file is a {kind}, not a regular file",
                    severity=ctx.ref_severity,
                )
            )
    pyproject_pins: dict[str, str] = {}
    lock_pins: dict[str, dict[str, str]] = {}
    for rel, text in sorted(ctx.texts.items()):
        lower = rel.lower()
        if rel == "LICENSE":
            _check_license(ctx, rel, text)
        if rel == "pyproject.toml":
            pyproject_pins = check_pyproject(rel, text, sink)
        if lower.startswith("requirements/") and lower.endswith(".txt"):
            lock_pins[rel] = check_lock_file(rel, text, sink)
        if rel in ("WEIGHTS.json", "PUBLIC_TRAINING_DATA_MANIFEST.json", ".python-version"):
            _check_release_contract(ctx, rel, text)
    if pyproject_pins and lock_pins:
        _compare_locks(sink, pyproject_pins, lock_pins)


def _check_history(root: Path, lab_root: Path, sink: _Sink) -> None:
    lab_shallow = _git(["rev-parse", "--is-shallow-repository"], lab_root)
    commits = _git(["rev-list", "--all"], root)
    if (
        lab_shallow is None
        or lab_shallow.returncode != 0
        or commits is None
        or commits.returncode != 0
    ):
        sink.add(
            Finding(
                "shared-history",
                ".git",
                "could not compare the histories of the release and the lab: check by hand",
            )
        )
        return
    if lab_shallow.stdout.strip() == "true":
        sink.add(
            Finding(
                "shared-history",
                ".git",
                "the lab clone is shallow, so shared commits cannot be ruled out",
            )
        )
    ids = commits.stdout.split()
    if not ids:
        return
    found = _git(
        ["cat-file", "--batch-check=%(objectname) %(objecttype)"],
        lab_root,
        input_text="\n".join(ids) + "\n",
    )
    if found is None or found.returncode != 0:
        sink.add(
            Finding("shared-history", ".git", "could not look the release commits up in the lab")
        )
        return
    shared = [ln.split()[0] for ln in found.stdout.splitlines() if ln.endswith(" commit")]
    if shared:
        sink.add(
            Finding(
                "shared-history",
                ".git",
                f"{len(shared)} commit(s) also exist in the lab repository, starting "
                f"{shared[0][:12]}; the public repository must start from a fresh commit",
            )
        )


def _check_receipt(ctx: _Context, receipt: dict[str, Any]) -> None:
    sink = ctx.sink
    expected = {f["path"]: f["sha256"] for f in receipt["files"]}
    actual = ctx.report.inventory
    for path in sorted(set(expected) - set(actual)):
        sink.add(Finding("receipt-mismatch", path, "in the build receipt but not published"))
    for path in sorted(set(actual) - set(expected)):
        sink.add(Finding("receipt-mismatch", path, "published but not in the build receipt"))
    for path in sorted(set(actual) & set(expected)):
        if actual[path] != expected[path]:
            sink.add(
                Finding(
                    "receipt-mismatch",
                    path,
                    f"sha256 {actual[path][:12]}... differs from the receipt's "
                    f"{expected[path][:12]}...",
                )
            )
    if ctx.final and (receipt.get("mode") != "final" or receipt.get("ok") is not True):
        sink.add(
            Finding(
                "receipt-mismatch",
                "(receipt)",
                "the receipt is not from a passing --final build",
            )
        )


def check_tree(
    root: Path,
    *,
    final: bool = False,
    waivers: Sequence[dict[str, Any]] = (),
    binary_allowlist: dict[str, dict[str, Any]] | None = None,
    private_corpus: PrivateCorpus | None = None,
    required_files: Sequence[str] = DEFAULT_REQUIRED_FILES,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    lab_root: Path | None = None,
    use_git: bool = True,
    receipt: dict[str, Any] | None = None,
) -> Report:
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")
    report = Report(root=str(root), mode="final" if final else "scaffold")
    sink = _Sink(report)
    corpus = private_corpus
    if corpus is None:
        corpus = (
            discover_private_corpus(Path(lab_root)) if lab_root is not None else PrivateCorpus()
        )
    ctx = _Context(
        root=root,
        final=final,
        sink=sink,
        report=report,
        allow=binary_allowlist or {},
        corpus=corpus,
        max_text_bytes=max_text_bytes,
    )
    in_git = use_git and (root / ".git").exists()
    if in_git:
        entries = _walk_git(root, report, sink) or []
    else:
        entries = _walk_filesystem(root, sink, skip_top_git=(root / ".git").exists())
    for entry in entries:
        _scan_entry(ctx, entry)
    _check_files_at_tip(ctx, required_files, entries)
    if in_git and lab_root is not None:
        _check_history(root, Path(lab_root), sink)
    if receipt is not None:
        _check_receipt(ctx, receipt)
    sink.close()
    _apply_waivers(report, waivers, ctx.hashes, final)
    return report


def _apply_waivers(
    report: Report, waivers: Sequence[dict[str, Any]], hashes: dict[str, str], final: bool
) -> None:
    usable: list[int] = []
    for i, waiver in enumerate(waivers):
        if waiver["rule"] not in WAIVABLE_RULES:
            report.findings.append(
                Finding(
                    "invalid-waiver",
                    waiver["path"],
                    f"rule {waiver['rule']!r} cannot be waived (waivable: "
                    f"{', '.join(sorted(WAIVABLE_RULES))})",
                )
            )
            continue
        approver = waiver["approved_by"].strip().lower()
        if approver.startswith("pending"):
            report.findings.append(
                Finding(
                    "invalid-waiver",
                    waiver["path"],
                    f"waiver for {waiver['rule']} at line {waiver['line']} is not approved yet "
                    f"({waiver['approved_by']})",
                    severity="error" if final else "warning",
                )
            )
        usable.append(i)
    remaining = {i: waivers[i]["count"] for i in usable}
    for finding in report.findings:
        if finding.rule not in WAIVABLE_RULES:
            continue
        for i in usable:
            w = waivers[i]
            if (
                remaining[i] > 0
                and w["rule"] == finding.rule
                and w["path"] == finding.path
                and w["line"] == finding.line
                and w["match"] == finding.excerpt
                and hashes.get(finding.path) == w["sha256"]
            ):
                finding.waived_by = w["reason"]
                remaining[i] -= 1
                break
    for i in usable:
        w = waivers[i]
        used = w["count"] - remaining[i]
        if used == w["count"]:
            continue
        if used == 0:
            report.unused_waivers.append(w)
            message = "matches no finding (the file changed, or the finding is gone)"
        else:
            message = f"matched {used} of the {w['count']} findings it allows"
        report.findings.append(
            Finding(
                "invalid-waiver",
                w["path"],
                f"waiver for {w['rule']} at line {w['line']} {message}",
                severity="error" if final else "warning",
            )
        )


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------


def format_report(report: Report, max_per_rule: int = 40, *, redact: bool = False) -> str:
    out = io.StringIO()
    out.write(f"Embargo check of {report.root} (mode: {report.mode})\n")
    if report.source == "git":
        source = (
            f"every blob of {report.commits_scanned} commit(s) on any ref and the index"
            f"{'; HEAD ' + report.head[:12] if report.head else ''}"
        )
    else:
        source = "every file in the tree"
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
        shown: Counter[str] = Counter()
        for f in items:
            shown[f.rule] += 1
            if shown[f.rule] > max_per_rule:
                continue
            suffix = f"  [waived: {f.waived_by}]" if f.waived_by else ""
            out.write(f"  [{f.rule}] {f.where()}: {f.describe(redact)}{suffix}\n")
        for rule, n in shown.items():
            if n > max_per_rule:
                out.write(f"  [{rule}] ... and {n - max_per_rule} more\n")
    verdict = "PASS" if report.ok else f"FAIL ({len(report.errors)} errors)"
    out.write(f"\nRESULT: {verdict}\n")
    return out.getvalue()


def format_summary_markdown(report: Report, max_rows: int = 60, *, redact: bool = False) -> str:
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
            detail = f.describe(redact).replace("|", "\\|")
            lines.append(f"| {sev} | {f.rule} | `{f.where()}` | {detail} |")
        if len(rows) > max_rows:
            lines.append(f"| | | | ... and {len(rows) - max_rows} more |")
    return "\n".join(lines) + "\n"


def _outside(path: Path, root: Path) -> bool:
    return not Path(os.path.abspath(path)).resolve().is_relative_to(Path(root).resolve())


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root", type=Path, help="the release tree to check")
    ap.add_argument(
        "--final",
        action="store_true",
        help="release-day mode: placeholders, internal references and missing files are errors; "
        "needs --lab-root, --receipt and at least one --private-corpus",
    )
    ap.add_argument("--waivers", type=Path, help="JSON waivers (see the rule list above)")
    ap.add_argument("--allow-binary", type=Path, help="JSON allowlist of binary files with SHA-256")
    ap.add_argument(
        "--lab-root",
        type=Path,
        help="lab repository: its marked documents form the private corpus, and in a git release "
        "tree its history must share no commit with the release",
    )
    ap.add_argument(
        "--private-corpus",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="a private document or folder kept outside the lab, such as the research ledger, "
        "whose text must not appear in the release; repeat for each",
    )
    ap.add_argument(
        "--require",
        nargs="*",
        default=None,
        help="required release files (default: the submission's standard set)",
    )
    ap.add_argument("--max-text-bytes", type=int, default=DEFAULT_MAX_TEXT_BYTES)
    ap.add_argument("--receipt", type=Path, help="build receipt the published files must match")
    ap.add_argument(
        "--no-git", action="store_true", help="check the files on disk even in a git repository"
    )
    ap.add_argument("--json", type=Path, help="also write the report as JSON here")
    ap.add_argument("--summary-md", type=Path, help="append a Markdown summary here")
    ap.add_argument(
        "--redact", action="store_true", help="leave matched text out of the printed report"
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.final:
        missing = [
            flag
            for flag, value in (
                ("--lab-root", args.lab_root),
                ("--receipt", args.receipt),
                ("--private-corpus", args.private_corpus),
            )
            if not value
        ]
        if missing:
            print(
                f"error: --final needs {', '.join(missing)}: the release-day check compares the "
                "tree with the lab's history, its build receipt and every private document",
                file=sys.stderr,
            )
            return 2
    for path in args.private_corpus:
        if not path.exists():
            print(f"error: --private-corpus {path} does not exist", file=sys.stderr)
            return 2
    for name in ("json", "summary_md"):
        target = getattr(args, name)
        if target is not None and args.root.exists() and not _outside(target, args.root):
            print(
                f"error: --{name.replace('_', '-')} must be outside the checked tree",
                file=sys.stderr,
            )
            return 2
    try:
        corpus = None
        if args.lab_root is not None or args.private_corpus:
            corpus = (
                discover_private_corpus(args.lab_root, args.private_corpus)
                if args.lab_root is not None
                else load_private_corpus(args.private_corpus)
            )
        report = check_tree(
            args.root,
            final=args.final,
            waivers=load_waivers(args.waivers),
            binary_allowlist=load_binary_allowlist(args.allow_binary),
            private_corpus=corpus,
            required_files=DEFAULT_REQUIRED_FILES if args.require is None else args.require,
            max_text_bytes=args.max_text_bytes,
            lab_root=args.lab_root,
            use_git=not args.no_git,
            receipt=load_receipt(args.receipt),
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(report, redact=args.redact), end="")
    if args.json:
        args.json.write_text(json.dumps(report.to_json(), indent=2) + "\n", encoding="utf-8")
    if args.summary_md:
        with args.summary_md.open("a", encoding="utf-8") as fh:
            fh.write(format_summary_markdown(report, redact=args.redact))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
