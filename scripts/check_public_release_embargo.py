#!/usr/bin/env python3
"""Check a public-release tree for embargoed content before anything is published.

Point it at the directory that becomes the public submission repository: the output of
`scripts/build_submission_package.py`, or a clone of the release repository on release day.

In a git repository it checks what pushing would publish, not what is on disk: every blob of every
commit reachable from any ref, the index, and every commit and tag message, with file modes. A
shallow clone fails, because its history cannot be checked, and so does any git command that fails
or returns less than it was asked for. Anywhere else it checks every file under the directory; with
--no-git it does that in a repository too, skipping only the top-level .git folder (never with
--final). Standard library only, so it runs on a bare runner.

Rules. * marks hard rules: errors in every mode that no waiver or allowlist silences. ~ marks the
rules that a reviewed waiver can silence, one finding at a time.

  private-marker *    the private-document marker (PRIVATE and INTERNAL joined by `_`, `-` or a
                      space, any case) in a path, a member name, a commit or tag message, in text,
                      in text after decoding escapes, HTML entities, URL encoding, base64 or hex, in
                      string literals, in UTF-16, in binary content, or inside an archive
  raw-ct *            CT volume data by content (TIFF, BigTIFF, NumPy, HDF5 also behind a user block,
                      NRRD, NIfTI, DICOM, MRC, JPEG 2000) or by name (volume suffixes, Zarr and N5
                      stores), on its own, inside a decoded base64 or hex token, or inside zip, tar,
                      gzip, bzip2 or xz archives at any depth
  secret *            credentials (API tokens, cloud keys, private-key blocks) in text, names,
                      messages or binary content
  symlink *           a symbolic link or Windows junction, in the tree or inside an archive
  uninspectable *     content the check cannot see into: Git LFS pointers, submodules, encrypted,
                      corrupt or unsupported archives (7z, rar, zstd), archives past the inspection
                      limits, any file over 64 MiB, anything that is not a regular file, a folder
                      that cannot be listed, a git object that cannot be read in full
  reserved-path *     a path through .git, .hg or .svn, a virtual environment, or a cache or egg-info
                      folder, in any letter case
  shared-history *    the release repository shares a commit with the lab repository (--lab-root), or
                      that cannot be proved (shallow history on either side, git failure)
  receipt-mismatch *  the published files or their modes differ from the build receipt (--receipt),
                      or the receipt is not the approved one, does not verify against the lab, or is
                      not from a passing, promoted --final build
  transforms-ref ~    a reference to the upstream `volume.properties.transforms` field, one finding
                      per occurrence
  embedded-binary ~   long base64 runs, data: URIs, notebook outputs, numeric arrays in JSON (every
                      decoded payload still gets the hard checks)
  oversize ~          a text file larger than --max-text-bytes (every check still reads all of it)
  private-copy ~      text copied from a private lab document (every non-code lab document that does
                      not ship, plus --private-corpus): 12 words in a row in prose and data files, or
                      a whole line of 40 characters or more in any file, also after decoding
  binary-file         a binary file that is not in the binary allowlist with its SHA-256, or that is
                      not a PNG image the check can parse completely; with --final, an allowlisted
                      image without provenance, or with scan pixels and no redistribution clearance
  invalid-json        a .json or .ipynb file that does not parse, or a notebook without a cells list
  unpinned-dependency a pyproject requirement without an exact `==` pin; a lock entry without a valid
                      sha256 hash; a lock that misses a pin, disagrees with pyproject.toml, carries the
                      wrong PyTorch build, lists a package twice or ends mid-entry
  license             LICENSE does not hold the complete MIT license text
  invalid-waiver      a waiver for a rule that cannot be waived (error); a waiver that is unused or
                      part-used, whose approval is pending, or (with --final) whose approval is not
                      "<name>, <YYYY-MM-DD>" (warning; error with --final)
  private-ref         internal paths, Drive and Docs links, research-ledger ids, internal document
                      names, links to the private repository, the lab-only evaluation lock, in text,
                      paths, names or messages (warning; error with --final)
  private-corpus      a private document that cannot be read in full, an empty corpus folder, or a
                      document the build receipt names that is gone (warning; error with --final)
  release-history     the published repository is not one root commit with the audited tree, or
                      carries refs beyond its branch (tags, notes, other branches) (warning; error
                      with --final)
  missing-required    a required file is missing, not a regular file, or not text (warning; error
                      with --final)
  release-contract    WEIGHTS.json, the training-data manifest or .python-version is malformed
                      (warning; error with --final)
  text-encoding       text that is not UTF-8, such as UTF-16 (warning)
  placeholder         a `[[PLACEHOLDER: ...]]` marker (listed; error with --final)

Waivers (--waivers) are reviewed exceptions. Each names the path, rule, line, exact matched text,
the file's SHA-256, a reason and who approved it, and silences that one finding (or `count` of them)
only while the file is unchanged.

The release-day check (--final) runs on a full clone of the release repository and needs the lab
(--lab-root), the build receipt (--receipt) and its approved SHA-256 (--receipt-sha256), and every
private document kept outside the lab (--private-corpus). It verifies the receipt against the lab
commit it names, and reads the waivers and the binary allowlist from that commit, so it applies the
exact policy the build used.

Exit status: 0 when there are no errors, 1 when there are, 2 on bad usage or unreadable inputs.
"""

from __future__ import annotations

import argparse
import ast
import base64
import binascii
import bz2
import codecs
import hashlib
import html
import io
import json
import lzma
import os
import re
import stat
import subprocess
import sys
import tarfile
import threading
import tomllib
import urllib.parse
import warnings
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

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
    {
        "private-ref",
        "private-corpus",
        "release-history",
        "missing-required",
        "release-contract",
        "placeholder",
        "invalid-waiver",
    }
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
    "tests/conftest.py",
    "tests/test_release_smoke.py",
    "tests/test_torch_zroi_stream.py",
)
TRAINING_MANIFEST_SCHEMA = "vesuvius_public_training_data_manifest/v1"
TRAINING_MANIFEST = "PUBLIC_TRAINING_DATA_MANIFEST.json"
MANIFEST_SPLITS = frozenset({"train", "eval", "val_same_scroll"})
RECEIPT_SCHEMA = "vesuvius_submission_build_receipt/v3"
# The build inputs a receipt records: the policy files, then the code that built and checked it.
POLICY_INPUTS = ("release_list", "waivers", "binary_allowlist", "signoffs")
OPTIONAL_INPUTS = frozenset({"waivers", "binary_allowlist", "signoffs"})
# The PyTorch build of each lock, exactly: the CUDA lock is built for CUDA 12.6.
CUDA_BUILD = "cu126"

# Compared in lower case: Windows and macOS treat `.GIT` and `Venv` as the same folders.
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
# The training manifest is validated record by record, and a full one (2,731 records, written with
# indent=2 by scripts/export_public_training_manifest.py) is several megabytes: it gets its own limit.
MAX_MANIFEST_TEXT_BYTES = 32 * 1024 * 1024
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
# Decoded payloads (base64 or hex tokens, archive members) are decoded again at most this deep.
MAX_DECODE_DEPTH = 3
GIT_TIMEOUT = 300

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
    # Sealing PHerc0841 is the lab's own evaluation rule, not the prize's; judges must be able to
    # run the public entry points on any scroll.
    ("lab-only evaluation lock", re.compile(r"locked[-_]final[-_]eval", re.IGNORECASE)),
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
# A URL is an identifier, never prose: copied-text matching leaves URLs out, and the words on either
# side of one never join into a run. Private links have their own rule (private-ref), and the
# credential and marker checks still read every URL.
URL_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>()\[\]{}`\\]+")
URL_BREAK = "\x00"  # never a word, so never part of a private shingle
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
# Container formats, looked for past the first byte of binary data in no format the check parses:
# a ZIP behind a preamble, say, which no reader here would open, so it is refused, not skipped.
EMBEDDED_CONTAINER_RES = (
    ("ZIP", re.compile(rb"PK\x03\x04|PK\x05\x06")),
    ("gzip", re.compile(rb"\x1f\x8b\x08")),
    ("bzip2", re.compile(rb"BZh[1-9]1AY&SY")),
    ("xz", re.compile(rb"\xfd7zXZ\x00")),
    ("zstd", re.compile(rb"\x28\xb5\x2f\xfd")),
    ("7z", re.compile(rb"7z\xbc\xaf\x27\x1c")),
    ("RAR", re.compile(rb"Rar!\x1a\x07")),
    ("PNG", re.compile(re.escape(b"\x89PNG\r\n\x1a\n"))),
    ("PDF", re.compile(rb"%PDF-")),
)
EXACT_PIN_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._\-]*)\s*(?:\[[^\]]*\])?\s*==\s*"
    r"(?P<version>[A-Za-z0-9.+!\-_]+)\s*(?:;.*)?$"
)
HASH_OPTION_RE = re.compile(r"--hash[= ](?P<value>\S+)")
SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
TORCH_FAMILY = frozenset({"torch", "torchvision", "torchaudio"})
LOCK_VARIANTS = {"cpu": re.compile(r"\+cpu$"), "cuda": re.compile(rf"\+{CUDA_BUILD}$")}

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

# Every lab file that is not code and does not ship is a private document: plans, notes, findings,
# history, configs and ledgers, marked or not. Left out: the enforcement files, which name the
# marker only to enforce it; the lab's CI, which shares its boilerplate with the release's CI; and
# files that are public by nature (license text, package locks, git settings).
CORPUS_EXCLUDE = (
    ".github/",
    "scripts/check_public_release_embargo.py",
    "scripts/build_submission_package.py",
    "tests/test_check_public_release_embargo.py",
    "tests/test_build_submission_package.py",
)
CORPUS_PUBLIC_NAMES = frozenset(
    {"license", "license.md", "license.txt", "copying", "notice", "uv.lock", ".gitattributes"}
    | {".gitignore", "poetry.lock", "pdm.lock", "pylock.toml"}
)
# Data files are matched by their parsed strings (as prose) and by whole lines, never by runs of
# words across numbers, so that the coordinates a public manifest must repeat do not match.
CORPUS_STRUCTURED_SUFFIXES = (".json", ".ipynb", ".toml", ".yaml", ".yml", ".csv", ".tsv")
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
ALLOWLIST_KEYS = frozenset(
    {
        "path",
        "sha256",
        "reason",
        "approved_by",
        "note",
        "provenance",
        "contains_scan_pixels",
        "redistribution",
    }
)
# A final approval names who approved and when: "tee, 2027-01-08".
APPROVAL_RE = re.compile(r"[^,\s][^,]*, \d{4}-\d{2}-\d{2}")
# The only binary format a release may hold: PNG, parsed completely, with these chunk types.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_CHUNKS = frozenset(
    {
        b"IHDR",
        b"PLTE",
        b"IDAT",
        b"IEND",
        b"tRNS",
        b"cHRM",
        b"gAMA",
        b"iCCP",
        b"sBIT",
        b"sRGB",
        b"cICP",
        b"tEXt",
        b"zTXt",
        b"iTXt",
        b"bKGD",
        b"hIST",
        b"pHYs",
        b"sPLT",
        b"eXIf",
        b"tIME",
    }
)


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
    commit_ids: list[str] = field(default_factory=list)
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


def _parse_json_bytes(data: bytes, source: str) -> Any:
    try:
        return json.loads(data.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise InputError(f"{source}: not UTF-8 ({exc})") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"{source}: not valid JSON ({exc})") from exc
    except RecursionError as exc:
        raise InputError(f"{source}: JSON nested too deeply") from exc


def _load_json(path: Path) -> Any:
    return _parse_json_bytes(Path(path).read_bytes(), str(path))


def _require_str(source: Any, where: str, entry: dict[str, Any], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{source}: {where} needs a non-empty string {key!r}")
    return value


def parse_waivers(raw: Any, source: str) -> list[dict[str, Any]]:
    entries = raw.get("waivers", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise InputError(f"{source}: 'waivers' must be a list")
    out = []
    for i, entry in enumerate(entries):
        where = f"waiver {i}"
        if not isinstance(entry, dict):
            raise InputError(f"{source}: {where} is not an object")
        unknown = sorted(set(entry) - WAIVER_KEYS)
        if unknown:
            raise InputError(f"{source}: {where} has unknown keys {unknown}")
        for key in ("path", "rule", "sha256", "match", "reason", "approved_by"):
            _require_str(source, where, entry, key)
        if not SHA256_HEX_RE.fullmatch(entry["sha256"]):
            raise InputError(f"{source}: {where}: sha256 must be 64 lowercase hex digits")
        line = entry.get("line")
        if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
            raise InputError(f"{source}: {where}: line must be a positive integer or null")
        count = entry.get("count", 1)
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise InputError(f"{source}: {where}: count must be a positive integer")
        out.append({**entry, "line": line, "count": count})
    return out


def load_waivers(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    return parse_waivers(_load_json(path), str(path))


def parse_binary_allowlist(raw: Any, source: str) -> dict[str, dict[str, Any]]:
    entries = raw.get("files", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise InputError(f"{source}: 'files' must be a list")
    out: dict[str, dict[str, Any]] = {}
    for i, entry in enumerate(entries):
        where = f"allowlist entry {i}"
        if not isinstance(entry, dict):
            raise InputError(f"{source}: {where} is not an object")
        unknown = sorted(set(entry) - ALLOWLIST_KEYS)
        if unknown:
            raise InputError(f"{source}: {where} has unknown keys {unknown}")
        for key in ("path", "sha256", "reason"):
            _require_str(source, where, entry, key)
        if not SHA256_HEX_RE.fullmatch(entry["sha256"]):
            raise InputError(f"{source}: {where}: sha256 must be 64 lowercase hex digits")
        for key in ("approved_by", "provenance", "redistribution", "note"):
            if key in entry and not isinstance(entry[key], str):
                raise InputError(f"{source}: {where}: {key} must be a string")
        if "contains_scan_pixels" in entry and not isinstance(entry["contains_scan_pixels"], bool):
            raise InputError(f"{source}: {where}: contains_scan_pixels must be true or false")
        out[str(PurePosixPath(entry["path"]))] = dict(entry)
    return out


def load_binary_allowlist(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    return parse_binary_allowlist(_load_json(path), str(path))


def _is_hex(value: Any, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def parse_receipt(raw: Any, source: str) -> dict[str, Any]:
    """Check the shape of a build receipt: its files with paths, digests and sizes."""
    files = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files, list):
        raise InputError(f"{source}: a build receipt needs a 'files' list")
    for i, entry in enumerate(files):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or not _is_hex(entry.get("sha256"), 64)
        ):
            raise InputError(f"{source}: receipt file entry {i} needs a path and a sha256")
    return raw


def load_receipt(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return parse_receipt(_load_json(path), str(path))


# ---------------------------------------------------------------------------------------------
# Text decoding helpers
# ---------------------------------------------------------------------------------------------


def decode_text(data: bytes) -> tuple[str | None, str]:
    """(text, encoding) for UTF-8 or byte-order-marked UTF-16/32 data; (None, "binary") otherwise.

    Text never holds a NUL character: data that does is binary, wherever the NUL sits, so that an
    archive appended to a text file cannot pass as text."""
    for bom, encoding in (
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if data.startswith(bom):
            try:
                text = data.decode(encoding)
            except UnicodeDecodeError:
                return None, "binary"
            return (None, "binary") if "\x00" in text else (text, encoding)
    if b"\x00" in data:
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
    """Base64 and hex tokens of any length decoded, so that nothing can hide inside them."""
    for m in B64_TOKEN_RE.finditer(line):
        token = m.group(0).rstrip("=")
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


TRANSFORMS_MESSAGE = (
    "reference to volume properties.transforms, which upstream removes after 2026-12-31"
)


def _pattern_hits(line: str, final: bool) -> list[tuple[str, str, str | None, str]]:
    """(rule, message, excerpt, severity) for every match of a pattern rule in one line: one hit
    per occurrence, so that a waiver for one occurrence never covers a second one."""
    hits: list[tuple[str, str, str | None, str]] = []
    for rule, message in _hard_hits_in_str(line):
        hits.append((rule, message, None, "error"))
    spans: list[tuple[int, int]] = []
    for rx in TRANSFORMS_RES:
        for m in rx.finditer(line):
            if any(m.start() < end and start < m.end() for start, end in spans):
                continue  # the same reference, matched by a broader pattern already
            spans.append((m.start(), m.end()))
            hits.append(("transforms-ref", TRANSFORMS_MESSAGE, m.group(0).strip(), "error"))
    for label, rx in PRIVATE_REF_RES:
        for m in rx.finditer(line):
            hits.append(("private-ref", label, m.group(0), "error" if final else "warning"))
    return hits


def _hit_key(hit: tuple[str, str, str | None, str]) -> tuple[str, str, str | None]:
    return hit[0], hit[1], hit[2]


def _redact_text(text: str) -> str:
    """`text` with every marker, credential and internal reference masked."""
    text = MARKER_RE.sub("[redacted]", text)
    for _label, rx in SECRET_RES:
        text = rx.sub("[redacted]", text)
    for _label, rx in PRIVATE_REF_RES:
        text = rx.sub("[redacted]", text)
    return text


# ---------------------------------------------------------------------------------------------
# The private corpus
# ---------------------------------------------------------------------------------------------


def _normalize_corpus_line(line: str) -> str:
    text = " ".join(URL_RE.sub(" ", line).split())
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
    for segment in URL_RE.split(text):
        words = WORD_RE.findall(segment.lower())
        for i in range(len(words) - SHINGLE_WORDS + 1):
            yield " ".join(words[i : i + SHINGLE_WORDS])


def _words(line: str) -> list[str]:
    """The words of one line for copied-text matching, with a break where a URL was: no run of
    words crosses a URL."""
    out: list[str] = []
    for i, segment in enumerate(URL_RE.split(line)):
        if i:
            out.append(URL_BREAK)
        out.extend(WORD_RE.findall(segment.lower()))
    return out


def _sentences(text: str) -> str:
    """One sentence per line, so that a long string value is matched line by line too."""
    return "\n".join(re.split(r"(?<=[.;:!?])\s+", text))


def _parsed_strings(text: str, lower_name: str) -> list[str] | None:
    """Every string of a JSON, notebook or TOML document; None when it does not parse or the format
    has no parser here."""
    try:
        if lower_name.endswith((".json", ".ipynb")):
            return list(_iter_strings(json.loads(text)))
        if lower_name.endswith(".toml"):
            return list(_iter_strings(tomllib.loads(text)))
    except (json.JSONDecodeError, tomllib.TOMLDecodeError, RecursionError, ValueError):
        return None
    return None


def _file_is_link(path: Path, st: os.stat_result | None = None) -> bool:
    """A symbolic link, a Windows junction or any other reparse point."""
    try:
        st = st or os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


@dataclass
class PrivateCorpus:
    lines: dict[str, str] = field(default_factory=dict)
    shingles: dict[str, str] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    # path, origin (lab or external), SHA-256 and size of the bytes indexed, one per document
    records: list[dict[str, Any]] = field(default_factory=list)
    # binary lab files: not text, so nothing in them can be copied as text
    binary: list[str] = field(default_factory=list)
    # documents that could not be read in full: an error with --final
    skipped: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.lines or self.shingles)

    def add_text(self, text: str, source: str, *, words: bool = True) -> None:
        for raw in text.splitlines():
            norm = _normalize_corpus_line(raw)
            if len(norm) >= MIN_CORPUS_LINE:
                self.lines.setdefault(norm, source)
        if words:
            for shingle in _shingles(text):
                self.shingles.setdefault(shingle, source)

    def add_document(self, data: bytes, name: str, source: str) -> bool:
        """Index one document's bytes. False when they are binary and hold no text."""
        text, _encoding = decode_text(data)
        if text is None:
            if b"\x00" in data or data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
                return False
            # Not UTF-8, so probably a Windows code page: decoded loosely, never left out.
            text = data.decode("cp1252", errors="replace")
        lower = name.lower()
        if lower.endswith(".jsonl"):
            # Every record is private, marked or not; each record is parsed before it is indexed,
            # so that an escaped character cannot hide a sentence.
            for raw_line in text.splitlines():
                if not raw_line.strip():
                    continue
                try:
                    record = json.loads(raw_line)
                except (json.JSONDecodeError, RecursionError):
                    self.add_text(raw_line, source)
                    continue
                self.add_text(raw_line, source, words=False)
                for value in _iter_strings(record):
                    self.add_text(_sentences(value), source)
        elif lower.endswith(CORPUS_STRUCTURED_SUFFIXES):
            strings = _parsed_strings(text, lower)
            if strings is None and lower.endswith((".json", ".ipynb", ".toml")):
                self.add_text(text, source)  # does not parse: indexed as prose
            else:
                self.add_text(text, source, words=False)
                for value in strings or []:
                    self.add_text(_sentences(value), source)
        else:
            self.add_text(text, source)
        return True


def _index_file(
    corpus: PrivateCorpus, path: Path, display: str, origin: str, *, follow: bool
) -> None:
    """Read one private document in full and index it, or record why it could not be."""
    try:
        st = os.stat(path) if follow else os.lstat(path)
    except OSError as exc:
        corpus.skipped.append(f"{display} (cannot be read: {exc.strerror or exc})")
        return
    if not follow and _file_is_link(path, st):
        corpus.skipped.append(f"{display} (a link: name the document it points to instead)")
        return
    if not stat.S_ISREG(st.st_mode):
        corpus.skipped.append(f"{display} (not a regular file)")
        return
    if st.st_size > MAX_CORPUS_FILE_BYTES:
        corpus.skipped.append(f"{display} (over {MAX_CORPUS_FILE_BYTES:,} bytes)")
        return
    try:
        data = path.read_bytes()
    except OSError as exc:
        corpus.skipped.append(f"{display} (cannot be read: {exc.strerror or exc})")
        return
    if len(data) > MAX_CORPUS_FILE_BYTES:
        corpus.skipped.append(f"{display} (grew past {MAX_CORPUS_FILE_BYTES:,} bytes)")
        return
    if not corpus.add_document(data, path.name, display):
        corpus.binary.append(display)
        return
    corpus.sources.append(str(path))
    corpus.records.append(
        {
            "path": display,
            "origin": origin,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
    )


def load_private_corpus(
    paths: Sequence[Path], corpus: PrivateCorpus | None = None
) -> PrivateCorpus:
    """Index private documents kept outside the lab: each file named, and every file in each folder
    named. Every record of a `.jsonl` file is private. A path that is missing, unreadable, too large,
    an empty folder, or a link or special file inside a folder is listed in `skipped`."""
    corpus = corpus if corpus is not None else PrivateCorpus()
    for p in paths:
        # Absolute, so that the build and the release-day check name each document the same way.
        p = Path(os.path.abspath(p))
        if not p.exists():
            corpus.skipped.append(f"{p} (does not exist)")
            continue
        if not p.is_dir():
            _index_file(corpus, p, str(p), "external", follow=True)
            continue
        found = 0

        def walk_error(exc: OSError) -> None:
            corpus.skipped.append(f"{exc.filename} (cannot be listed: {exc.strerror or exc})")

        for dirpath, dirnames, filenames in os.walk(p, onerror=walk_error):
            here = Path(dirpath)
            for d in sorted(dirnames):
                if _file_is_link(here / d):
                    corpus.skipped.append(f"{here / d} (a link inside a private-document folder)")
                    dirnames.remove(d)
            for name in sorted(filenames):
                found += 1
                _index_file(corpus, here / name, str(here / name), "external", follow=False)
        if not found:
            corpus.skipped.append(f"{p} (an empty folder: name the documents themselves)")
    return corpus


def _corpus_candidate(rel: str, exclude: set[str]) -> bool:
    lower = rel.lower()
    if rel in exclude or rel.startswith(CORPUS_EXCLUDE) or lower.endswith(CODE_SUFFIXES):
        return False
    parts = PurePosixPath(lower).parts
    if not parts or parts[-1] in CORPUS_PUBLIC_NAMES:
        return False
    return not any(
        part in RESERVED_NAMES or part in JUNK_DIR_NAMES or part.endswith(".egg-info")
        for part in parts[:-1]
    )


def discover_private_corpus(
    lab_root: Path, extra: Sequence[Path] = (), *, exclude: Sequence[str] = ()
) -> PrivateCorpus:
    """The lab's private documents: every tracked or untracked (not ignored) file that is not code
    and does not ship, marked or not, plus the documents kept outside the lab (`extra`).

    `exclude` names the lab files that ship, by their path in the lab: the release's own sources
    are public by definition. Left out as well: the enforcement files, the lab's CI, and files that
    are public by nature (license text, package locks, git settings)."""
    lab_root = Path(lab_root)
    corpus = PrivateCorpus()
    listing = _git(["ls-files", "-z", "--cached", "--others", "--exclude-standard"], lab_root)
    rels: list[str] = []
    if listing is not None and listing.returncode == 0:
        rels = sorted({p for p in listing.stdout.split("\0") if p})
    else:

        def walk_error(exc: OSError) -> None:
            corpus.skipped.append(f"{exc.filename} (cannot be listed: {exc.strerror or exc})")

        for dirpath, dirnames, filenames in os.walk(lab_root, onerror=walk_error):
            dirnames[:] = [d for d in dirnames if d.lower() != ".git"]
            here = Path(dirpath)
            rels.extend((here / n).relative_to(lab_root).as_posix() for n in sorted(filenames))
    excluded = {str(PurePosixPath(e)) for e in exclude}
    for rel in rels:
        if _corpus_candidate(rel, excluded):
            _index_file(corpus, lab_root / rel, rel, "lab", follow=False)
    return load_private_corpus(extra, corpus)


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
            encoding="utf-8",
            errors="surrogateescape",
            check=False,
            timeout=GIT_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_bytes(
    args: Sequence[str], cwd: Path, *, input_bytes: bytes | None = None
) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=str(cwd),
            input=input_bytes,
            capture_output=True,
            check=False,
            timeout=GIT_TIMEOUT,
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
    mode: str | None = None


def _reserved_reason(rel: str) -> str | None:
    parts = PurePosixPath(rel).parts
    for part in parts:
        if part.lower() in RESERVED_NAMES:
            return f"version-control metadata ({part})"
    for part in parts[:-1]:
        low = part.lower()
        if low in JUNK_DIR_NAMES or low.endswith(".egg-info"):
            return f"environment or cache folder ({part})"
    return None


def _link_target(path: Path) -> str:
    try:
        return os.readlink(path)
    except OSError:
        return "(a junction or a link that cannot be read)"


def _walk_filesystem(root: Path, sink: _Sink, *, skip_top_git: bool) -> list[Entry]:
    entries: list[Entry] = []

    def walk_error(exc: OSError) -> None:
        name = Path(exc.filename) if exc.filename else root
        rel = name.relative_to(root).as_posix() if name.is_relative_to(root) else str(name)
        sink.add(
            Finding(
                "uninspectable",
                rel,
                f"folder cannot be listed ({exc.strerror or exc}): its files were not checked",
            )
        )

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=walk_error):
        here = Path(dirpath)
        rel_dir = here.relative_to(root)
        keep = []
        for d in sorted(dirnames):
            full = here / d
            rel = (rel_dir / d).as_posix()
            low = d.lower()
            if _file_is_link(full):
                entries.append(Entry(rel, rel, "symlink", link_target=_link_target(full)))
            elif skip_top_git and rel == ".git":
                continue
            elif low in RESERVED_NAMES or low in JUNK_DIR_NAMES or low.endswith(".egg-info"):
                # Reported once and not read: the release cannot pass with it, so nothing hides.
                sink.add(Finding("reserved-path", rel + "/", "folder that must never be published"))
            else:
                keep.append(d)
        dirnames[:] = keep
        for name in sorted(filenames):
            full = here / name
            rel = (rel_dir / name).as_posix()
            try:
                st = os.lstat(full)
            except OSError as exc:
                sink.add(Finding("uninspectable", rel, f"cannot be read ({exc.strerror or exc})"))
                continue
            if _file_is_link(full, st):
                entries.append(Entry(rel, rel, "symlink", link_target=_link_target(full)))
            elif stat.S_ISREG(st.st_mode):
                mode = "100755" if st.st_mode & 0o111 else "100644"
                entries.append(Entry(rel, rel, "file", size=st.st_size, fs_path=full, mode=mode))
            else:
                entries.append(Entry(rel, rel, "special"))
    return entries


def _batch_check(root: Path, ids: Sequence[str]) -> dict[str, tuple[str, int]] | None:
    """{id: (type, size)} for each object id, or None when git fails. Missing objects are absent."""
    if not ids:
        return {}
    out = _git(
        ["cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
        root,
        input_text="\n".join(ids) + "\n",
    )
    if out is None or out.returncode != 0:
        return None
    found: dict[str, tuple[str, int]] = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2].isdigit():
            found[parts[0]] = (parts[1], int(parts[2]))
    return found


def _walk_git(root: Path, report: Report, sink: _Sink) -> list[Entry] | None:
    """Every blob that pushing any ref (or committing the index) would publish, with its mode.

    Fails closed: a git command that fails, or answers for fewer objects than it was asked about,
    is an `uninspectable` error, never a silent gap."""

    def fail(message: str) -> None:
        sink.add(Finding("uninspectable", ".git", message))

    probe = _git(["rev-parse", "--is-shallow-repository"], root)
    if probe is None or probe.returncode != 0:
        fail("git cannot read this repository")
        return None
    if probe.stdout.strip() == "true":
        sink.add(
            Finding(
                "shared-history",
                ".git",
                "shallow clone: its history cannot be checked; clone without --depth",
            )
        )
    head = _git(["rev-parse", "--verify", "-q", "HEAD^{commit}"], root)
    report.head = head.stdout.strip() if head is not None and head.returncode == 0 else None
    revs = _git(["rev-list", "--all"], root)
    if revs is None or revs.returncode != 0:
        fail("cannot list the commits on its refs")
        return None
    commits = revs.stdout.split()
    if report.head and report.head not in commits:
        commits.insert(0, report.head)  # a detached HEAD is published if someone pushes it
    report.commit_ids = commits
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
        seen[key] = Entry(rel, label, kind, blob=sha, at_tip=at_tip, mode=mode)

    ordered = ([report.head] if report.head else []) + [c for c in commits if c != report.head]
    for commit in ordered:
        listing = _git(["ls-tree", "-r", "-z", "--full-tree", commit], root)
        if listing is None or listing.returncode != 0:
            fail(f"cannot list commit {commit[:12]}")
            continue
        for item in listing.stdout.split("\0"):
            if not item:
                continue
            meta, _, rel = item.partition("\t")
            fields = meta.split()
            if len(fields) != 3 or not rel:
                fail(f"unexpected tree entry in commit {commit[:12]}: {item[:80]!r}")
                continue
            mode, _otype, sha = fields
            at_tip = commit == report.head
            add(mode, sha, rel, rel if at_tip else f"{rel} (in commit {commit[:12]})", at_tip)
    staged = _git(["ls-files", "-s", "-z"], root)
    if staged is None or staged.returncode != 0:
        fail("cannot list the index")
    else:
        for item in staged.stdout.split("\0"):
            if not item:
                continue
            meta, _, rel = item.partition("\t")
            fields = meta.split()
            if len(fields) != 3 or not rel:
                fail(f"unexpected index entry: {item[:80]!r}")
                continue
            mode, sha, _stage = fields
            add(mode, sha, rel, f"{rel} (staged)", False)

    entries = list(seen.values())
    blobs = sorted({e.blob for e in entries if e.kind in ("file", "symlink") and e.blob})
    sizes = _batch_check(root, blobs)
    if sizes is None:
        fail("cannot read blob sizes")
        return None
    for e in entries:
        if e.kind not in ("file", "symlink"):
            continue
        info = sizes.get(e.blob or "")
        if info is None or info[0] != "blob":
            fail(f"object {str(e.blob)[:12]} of {e.label} is missing or not a blob")
            e.kind = "special"
        else:
            e.size = info[1]
    # Blobs reachable without a path in any tree (a tag that points straight at a blob, say).
    objects = _git(["rev-list", "--objects", "--all", "--indexed-objects"], root)
    if objects is None or objects.returncode != 0:
        fail("cannot list the objects reachable from its refs")
        return None
    known = {e.blob for e in entries}
    loose = sorted({ln.split()[0] for ln in objects.stdout.splitlines() if ln.strip()} - known)
    info = _batch_check(root, loose)
    if info is None:
        fail("cannot read the types of the objects reachable from its refs")
        return None
    for oid in loose:
        if oid not in info:
            fail(f"object {oid[:12]} is reachable but missing")
            continue
        otype, size = info[oid]
        if otype == "blob":
            label = f"(object {oid[:12]})"
            entries.append(Entry(label, label, "file", size=size, blob=oid, at_tip=False))
    return sorted(entries, key=lambda e: (not e.at_tip, e.rel, e.label))


def _git_messages(root: Path, report: Report, sink: _Sink) -> list[tuple[str, bytes]]:
    """(label, raw object) for every commit and annotated tag reachable from any ref: their
    messages, author lines and tag names are published with the repository too."""
    ids = list(report.commit_ids)
    refs = _git(["for-each-ref", "--format=%(objectname) %(objecttype)"], root)
    if refs is None or refs.returncode != 0:
        sink.add(Finding("uninspectable", ".git", "cannot list its refs"))
        return []
    pending = [ln.split()[0] for ln in refs.stdout.splitlines() if ln.endswith(" tag")]
    out: list[tuple[str, bytes]] = []
    seen: set[str] = set()
    while ids or pending:
        batch = [oid for oid in [*ids, *pending] if oid not in seen]
        ids, pending = [], []
        if not batch:
            break
        seen.update(batch)
        raw = _git_bytes(
            ["cat-file", "--batch"], root, input_bytes=("\n".join(batch) + "\n").encode()
        )
        if raw is None or raw.returncode != 0:
            sink.add(Finding("uninspectable", ".git", "cannot read its commit and tag objects"))
            return out
        data = raw.stdout
        pos = 0
        for oid in batch:
            nl = data.find(b"\n", pos)
            header = data[pos:nl].split() if nl >= 0 else []
            if len(header) != 3 or header[1] == b"missing" or not header[2].isdigit():
                sink.add(Finding("uninspectable", ".git", f"object {oid[:12]} cannot be read"))
                return out
            size = int(header[2])
            body = data[nl + 1 : nl + 1 + size]
            if len(body) != size:
                sink.add(Finding("uninspectable", ".git", f"object {oid[:12]} was cut short"))
                return out
            pos = nl + 1 + size + 1
            kind = header[1].decode()
            out.append((f"({kind} {oid[:12]})", body))
            if kind == "tag":
                target = re.match(rb"object ([0-9a-f]{40,64})\ntype (\w+)", body)
                if target and target.group(2) == b"tag":
                    pending.append(target.group(1).decode())
    return out


def _check_refs(root: Path, report: Report, sink: _Sink, severity: str) -> None:
    """The published repository must be exactly what was audited: one root commit, with every ref
    on it, and no tags, notes or other branches that a push could carry."""
    commits = report.commit_ids
    if len(commits) != 1:
        sink.add(
            Finding(
                "release-history",
                ".git",
                f"{len(commits)} commits are reachable: the release must be one root commit",
                severity=severity,
            )
        )
    only = commits[0] if len(commits) == 1 else None
    if report.head is None or (only is not None and report.head != only):
        sink.add(
            Finding("release-history", "HEAD", "HEAD is not the release commit", severity=severity)
        )
    refs = _git(["for-each-ref", "--format=%(refname) %(objectname) %(objecttype)"], root)
    if refs is None or refs.returncode != 0:
        sink.add(Finding("uninspectable", ".git", "cannot list its refs"))
        return
    branches = 0
    for line in refs.stdout.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        name, oid, otype = parts
        if name.startswith("refs/heads/"):
            branches += 1
        elif not name.startswith("refs/remotes/origin/"):
            sink.add(
                Finding(
                    "release-history",
                    name,
                    "a ref the audited release does not have (tags, notes and other refs are "
                    "published by a push too)",
                    severity=severity,
                )
            )
            continue
        if otype != "commit" or (only is not None and oid != only):
            sink.add(
                Finding(
                    "release-history",
                    name,
                    f"points at {otype} {oid[:12]}, not at the release commit",
                    severity=severity,
                )
            )
    if branches != 1:
        sink.add(
            Finding(
                "release-history",
                ".git",
                f"{branches} local branches: the release has exactly one",
                severity=severity,
            )
        )


def _read_entry(ctx: _Context, entry: Entry) -> bytes | None:
    """The whole content of a file entry, verified complete; None, with an `uninspectable` finding,
    when it cannot be read in full."""
    if entry.fs_path is not None:
        try:
            with entry.fs_path.open("rb") as fh:
                data = fh.read(MAX_IN_MEMORY_BYTES + 1)
        except OSError as exc:
            ctx.sink.add(
                Finding("uninspectable", entry.label, f"cannot be read ({exc.strerror or exc})")
            )
            return None
        if len(data) != entry.size:
            ctx.sink.add(
                Finding("uninspectable", entry.label, "the file changed while it was being read")
            )
            return None
        return data
    out = _git_bytes(["cat-file", "blob", str(entry.blob)], ctx.root)
    if out is None or out.returncode != 0 or len(out.stdout) != entry.size:
        ctx.sink.add(
            Finding("uninspectable", entry.label, "the git object could not be read in full")
        )
        return None
    return out.stdout


def _stream_entry(ctx: _Context, entry: Entry, consume: Callable[[bytes], None]) -> bool:
    """Feed a file entry to `consume` chunk by chunk; False, with an `uninspectable` finding, when
    it cannot be read in full or git fails or hangs."""
    total = 0
    if entry.fs_path is not None:
        try:
            with entry.fs_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(STREAM_CHUNK), b""):
                    total += len(chunk)
                    consume(chunk)
        except OSError:
            total = -1
        ok = total == entry.size
    else:
        proc = subprocess.Popen(
            ["git", "--no-optional-locks", "cat-file", "blob", str(entry.blob)],
            cwd=str(ctx.root),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        timer = threading.Timer(GIT_TIMEOUT, proc.kill)
        timer.start()
        try:
            assert proc.stdout is not None
            for chunk in iter(lambda: proc.stdout.read(STREAM_CHUNK), b""):
                total += len(chunk)
                consume(chunk)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            code = proc.wait()
            timer.cancel()
        ok = code == 0 and total == entry.size
    if not ok:
        ctx.sink.add(Finding("uninspectable", entry.label, "could not be read in full"))
    return ok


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


def _decompress(kind: str, data: bytes, budget: _Budget) -> bytes:
    """Decompress a gzip, bzip2 or xz stream (every member), refusing to produce more than the
    budget allows. Every member counts against the member budget, and anything after the last
    member is an error: nothing is skipped."""
    out = bytearray()
    rest = data
    limit = budget.room
    while True:
        budget.take_member()
        if kind == "gzip":
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out += d.decompress(rest, limit - len(out) + 1)
            while d.unconsumed_tail and len(out) <= limit:
                out += d.decompress(d.unconsumed_tail, limit - len(out) + 1)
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
        if not rest:
            break
        if _container_kind(rest[:16]) != kind:
            raise ValueError(f"{len(rest):,} bytes after the {kind} stream")
    return bytes(out)


def _inflate(data: bytes, budget: _Budget) -> bytes:
    """One complete zlib stream, decompressed within the budget; ValueError when it is corrupt,
    does not end, or has bytes after its end."""
    d = zlib.decompressobj()
    try:
        out = d.decompress(data, budget.room + 1)
    except zlib.error as exc:
        raise ValueError(f"corrupt compressed stream ({exc})") from exc
    if len(out) > budget.room or d.unconsumed_tail:
        raise _OverBudget("a compressed stream decompresses past the inspection limit")
    if not d.eof:
        raise ValueError("a compressed stream does not end")
    if d.unused_data:
        raise ValueError("bytes after a compressed stream")
    budget.spend(len(out))
    return out


def _parse_png(data: bytes, budget: _Budget) -> list[tuple[str, bytes]]:
    """Parse a PNG completely and return (what, payload) for every text or metadata payload it
    carries, decompressed. ValueError on anything the check cannot account for: a bad signature or
    checksum, an unknown or misplaced chunk, a compressed stream that does not end exactly where
    it should, or bytes after IEND."""
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("not a PNG file")
    pos = len(PNG_SIGNATURE)
    payloads: list[tuple[str, bytes]] = []
    idat: list[bytes] = []
    previous = b""
    ended = False
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError("a chunk is cut short")
        length = int.from_bytes(data[pos : pos + 4], "big")
        ctype = data[pos + 4 : pos + 8]
        if length > len(data) - pos - 12:
            raise ValueError(f"chunk {ctype!r} runs past the end of the file")
        body = data[pos + 8 : pos + 8 + length]
        crc = int.from_bytes(data[pos + 8 + length : pos + 12 + length], "big")
        if zlib.crc32(ctype + body) & 0xFFFFFFFF != crc:
            raise ValueError(f"chunk {ctype!r} fails its checksum")
        pos += 12 + length
        if not previous and ctype != b"IHDR":
            raise ValueError("the first chunk is not IHDR")
        if ctype not in PNG_CHUNKS:
            raise ValueError(f"chunk type {ctype!r} is not one the check can inspect")
        if ctype == b"IHDR" and (previous or length != 13):
            raise ValueError("a misplaced or malformed IHDR chunk")
        if ctype == b"IDAT":
            if idat and previous != b"IDAT":
                raise ValueError("the image data chunks are not consecutive")
            idat.append(body)
        elif ctype == b"IEND":
            if length:
                raise ValueError("IEND carries data")
            ended = True
            break
        elif ctype == b"tEXt":
            payloads.append(("tEXt chunk", body.replace(b"\x00", b" ")))
        elif ctype in (b"zTXt", b"iCCP"):
            keyword, sep, rest = body.partition(b"\x00")
            if not sep or not rest or rest[0] != 0:
                raise ValueError(f"malformed {ctype.decode()} chunk")
            payloads.append(
                (f"{ctype.decode()} chunk", keyword + b" " + _inflate(rest[1:], budget))
            )
        elif ctype == b"iTXt":
            keyword, sep, rest = body.partition(b"\x00")
            if not sep or len(rest) < 2 or rest[0] not in (0, 1) or rest[1] != 0:
                raise ValueError("malformed iTXt chunk")
            language, sep2, rest2 = rest[2:].partition(b"\x00")
            translated, sep3, text = rest2.partition(b"\x00")
            if not (sep2 and sep3):
                raise ValueError("malformed iTXt chunk")
            if rest[0] == 1:
                text = _inflate(text, budget)
            payloads.append(("iTXt chunk", b" ".join((keyword, language, translated, text))))
        elif ctype in (b"eXIf", b"sPLT"):
            payloads.append((f"{ctype.decode()} chunk", body))
        previous = ctype
    if not ended:
        raise ValueError("no IEND chunk")
    if pos != len(data):
        raise ValueError(f"{len(data) - pos:,} bytes after the IEND chunk")
    if not idat:
        raise ValueError("no image data")
    _inflate(b"".join(idat), budget)  # the pixels must be one complete zlib stream
    return payloads


_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)


def _pdf_streams(data: bytes, budget: _Budget) -> tuple[list[bytes], int]:
    """(decoded Flate streams, streams that could not be decoded) of a PDF file."""
    out = []
    failed = 0
    for m in _PDF_STREAM_RE.finditer(data):
        try:
            out.append(_inflate(m.group(1), budget))
        except ValueError:
            failed += 1
    return out, failed


def _zip_entry_count(data: bytes) -> int | None:
    """The entry count in a ZIP file's end-of-central-directory record, read before the central
    directory itself is parsed; None when there is no such record."""
    end = data.rfind(b"PK\x05\x06", max(0, len(data) - 65_557))
    if end < 0 or end + 22 > len(data):
        return None
    total = int.from_bytes(data[end + 10 : end + 12], "little")
    if total == 0xFFFF:  # ZIP64: the real count sits in the ZIP64 record
        loc = data.rfind(b"PK\x06\x07", max(0, end - 20), end)
        if loc >= 0:
            offset = int.from_bytes(data[loc + 8 : loc + 16], "little")
            if data[offset : offset + 4] == b"PK\x06\x06":
                return int.from_bytes(data[offset + 32 : offset + 40], "little")
    return total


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
    kinds: dict[str, str] = field(default_factory=dict)
    modes: dict[str, str] = field(default_factory=dict)

    @property
    def ref_severity(self) -> str:
        return "error" if self.final else "warning"


# pytest options that would let the release CI pass without running some tests.
CI_TEST_DROPPING_OPTIONS = ("--noconftest", "--deselect", "--ignore", "--ignore-glob", "-k")
# The tip files whose content the release contract checks after the scan.
CONTRACT_FILES = frozenset(
    {
        "LICENSE",
        "pyproject.toml",
        "WEIGHTS.json",
        TRAINING_MANIFEST,
        ".python-version",
        ".github/workflows/ci.yml",
        "configs/gp_top_third_holdout.json",
        "requirements/lock.sh",
    }
)


def _keep_text(rel: str) -> bool:
    lower = rel.lower()
    return (
        rel in CONTRACT_FILES
        or (lower.startswith("requirements/") and lower.endswith(".txt"))
        or rel in DEFAULT_REQUIRED_FILES
    )


def _emit(
    ctx: _Context,
    label: str,
    hit: tuple[str, str, str | None, str],
    line: int | None,
    suffix: str = "",
) -> None:
    rule, message, excerpt, severity = hit
    ctx.sink.add(Finding(rule, label, f"{message}{suffix}", line, severity, excerpt))


def _check_name(ctx: _Context, label: str, name: str, where: str, budget: _Budget) -> None:
    """A path or a member name gets the same checks as a line of text, decoded forms included."""
    found: set[tuple[str, str, str | None]] = set()
    for hit in _pattern_hits(name, ctx.final):
        found.add(_hit_key(hit))
        _emit(ctx, label, hit, None, f" in {where}")
    for kind, decoded in _decoded_variants(name):
        for hit in _pattern_hits(decoded, ctx.final):
            if _hit_key(hit) not in found:
                found.add(_hit_key(hit))
                _emit(ctx, label, hit, None, f" in {where}, after decoding {kind}")
    for kind, payload in _encoded_payloads(name):
        _inspect_payload(ctx, label, payload, f"inside a {kind} token in {where}", None, 1, budget)
    what = _ct_by_name(name)
    if what:
        ctx.sink.add(
            Finding("raw-ct", label, f"{what} ({where}): CT volume data is never published")
        )


def _inspect_payload(
    ctx: _Context,
    label: str,
    data: bytes,
    where: str,
    line: int | None,
    depth: int,
    budget: _Budget,
) -> None:
    """Every check that applies to decoded bytes (an archive member, a base64 or hex token, an
    image's text): the hard checks over their byte views, CT signatures, LFS pointers, archives
    and images inside, and, when the bytes are text, every text check."""
    for rule, message in _hard_hits_in_bytes(data):
        ctx.sink.add(Finding(rule, label, f"{message} {where}", line))
    magic = _ct_magic(data, len(data))
    if magic:
        ctx.sink.add(
            Finding("raw-ct", label, f"{magic} {where}: CT volume data is never published", line)
        )
    if data.startswith(LFS_POINTER_PREFIX):
        ctx.sink.add(Finding("uninspectable", label, f"Git LFS pointer {where}", line))
    _inspect_nested(ctx, label, where, data, depth, budget)
    text, _ = decode_text(data)
    if text is None:
        return
    if depth >= MAX_DECODE_DEPTH:
        if any(decode_text(p)[0] for _, p in _encoded_payloads(text)):
            ctx.sink.add(
                Finding(
                    "uninspectable",
                    label,
                    f"encoded text nested more than {MAX_DECODE_DEPTH} levels deep {where}",
                    line,
                )
            )
        for hit in _pattern_hits(text, ctx.final):
            _emit(ctx, label, hit, line, f" {where}")
        return
    _inspect_text(ctx, label, text, where=f" {where}", line=line, depth=depth, budget=budget)


def _inspect_nested(
    ctx: _Context, label: str, name: str, data: bytes, depth: int, budget: _Budget
) -> None:
    kind = _container_kind(data[:SNIFF_BYTES])
    if kind:
        _inspect_container(ctx, label, name, data, kind, depth + 1, budget)
    elif data.startswith(PNG_SIGNATURE):
        try:
            payloads = _parse_png(data, budget)
        except ValueError as exc:
            ctx.sink.add(Finding("uninspectable", label, f"PNG {name!r}: {exc}"))
            return
        for what, payload in payloads:
            _inspect_payload(
                ctx, label, payload, f"in a PNG {what} of {name!r}", None, depth + 1, budget
            )
    elif data[:5] == b"%PDF-":
        if b"/Encrypt" in data:
            ctx.sink.add(Finding("uninspectable", label, f"encrypted PDF ({name!r})"))
        streams, failed = _pdf_streams(data, budget)
        if failed:
            ctx.sink.add(
                Finding(
                    "uninspectable",
                    label,
                    f"PDF {name!r}: {failed} stream(s) the check cannot decode",
                )
            )
        for stream in streams:
            _inspect_payload(
                ctx, label, stream, f"in a PDF stream of {name!r}", None, depth + 1, budget
            )
    elif decode_text(data)[0] is None:
        _inspect_opaque(ctx, label, name, data, depth, budget)


def _looks_like_zlib(data: bytes) -> bool:
    """A zlib header: deflate, a window of 32 KiB or less, no preset dictionary, a valid check."""
    return (
        len(data) >= 8
        and data[0] & 0x0F == 8
        and data[0] >> 4 <= 7
        and not data[1] & 0x20
        and ((data[0] << 8) | data[1]) % 31 == 0
    )


def _inspect_opaque(
    ctx: _Context, label: str, name: str, data: bytes, depth: int, budget: _Budget
) -> None:
    """Binary data in no format the check parses. A complete zlib stream (how serialized objects
    often travel inside base64) is decompressed and inspected. A container that starts past the
    first byte cannot be opened here, so it is an error, never a silent gap."""
    if _looks_like_zlib(data):
        try:
            inner = _inflate(data, budget)
        except ValueError:
            inner = None  # bytes that only look like a zlib header
        if inner is not None:
            _inspect_payload(
                ctx, label, inner, f"in a zlib stream ({name})", None, depth + 1, budget
            )
            return
    for kind, rx in EMBEDDED_CONTAINER_RES:
        m = rx.search(data, 1)
        if m:
            ctx.sink.add(
                Finding(
                    "uninspectable",
                    label,
                    f"{kind} data starts at byte {m.start():,} ({name}), after other data: the "
                    "check opens a container only from its first byte",
                )
            )
            return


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
            declared = _zip_entry_count(data)
            if declared is None:
                raise ValueError("no end-of-central-directory record")
            if budget.members + declared > MAX_ARCHIVE_MEMBERS:
                raise _OverBudget(f"more than {MAX_ARCHIVE_MEMBERS:,} archive members")
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    budget.take_member()
                    member_where = f"archive member name in {name!r}"
                    _check_name(ctx, label, info.filename, member_where, budget)
                    if info.is_dir():
                        if info.file_size or info.compress_size:
                            refuse(f"folder entry {info.filename!r} carries data")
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
                    _inspect_payload(
                        ctx,
                        label,
                        member,
                        f"in archive member {name}/{info.filename}",
                        None,
                        depth,
                        budget,
                    )
        elif kind == "tar":
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
                for info in tf:
                    budget.take_member()
                    _check_name(ctx, label, info.name, f"archive member name in {name!r}", budget)
                    if info.issym() or info.islnk():
                        ctx.sink.add(Finding("symlink", label, f"link {info.name!r} in {name!r}"))
                        continue
                    if info.isdir():
                        continue
                    if not info.isfile():
                        refuse(f"member {info.name!r} is not a regular file")
                        continue
                    if info.size > budget.room:
                        raise _OverBudget(f"member {info.name!r} is too large to inspect")
                    fh = tf.extractfile(info)
                    member = fh.read(info.size) if fh is not None else b""
                    if len(member) != info.size:
                        raise ValueError(f"member {info.name!r} is cut short")
                    budget.spend(len(member))
                    _inspect_payload(
                        ctx,
                        label,
                        member,
                        f"in archive member {name}/{info.name}",
                        None,
                        depth,
                        budget,
                    )
        else:
            inner = _decompress(kind, data, budget)
            budget.spend(len(inner))
            inner_name = re.sub(r"\.(gz|tgz|bz2|xz)$", "", name, flags=re.IGNORECASE)
            _inspect_payload(
                ctx, label, inner, f"in {inner_name} (decompressed)", None, depth, budget
            )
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


@dataclass
class _Seen:
    """What a file's line-by-line pass already reported, so that decoded forms of the same text add
    only what is new."""

    hits: set[tuple[str, str, str | None]] = field(default_factory=set)
    copies: set[str] = field(default_factory=set)


def _inspect_text(
    ctx: _Context,
    label: str,
    text: str,
    *,
    budget: _Budget,
    where: str = "",
    line: int | None = None,
    depth: int = 0,
    prose: bool = True,
    top: bool = False,
    seen: _Seen | None = None,
) -> _Seen:
    """Every text check, line by line, on the text and on each decoded form of each line: the hard
    rules, internal references, transforms references, encoded payloads (inspected in full), and
    text copied from the private documents. `top` adds the file-level checks (placeholders and
    embedded data)."""
    seen = seen if seen is not None else _Seen()
    sink = ctx.sink
    lines = text.splitlines()
    decoded_lines: list[tuple[int | None, str]] = []
    for lineno, raw in enumerate(lines, start=1):
        at = line if line is not None else lineno
        line_keys: set[tuple[str, str, str | None]] = set()
        for hit in _pattern_hits(raw, ctx.final):
            line_keys.add(_hit_key(hit))
            _emit(ctx, label, hit, at, where)
        for kind, decoded in _decoded_variants(raw):
            for hit in _pattern_hits(decoded, ctx.final):
                if _hit_key(hit) not in line_keys:
                    line_keys.add(_hit_key(hit))
                    _emit(ctx, label, hit, at, f", after decoding {kind}{where}")
            decoded_lines.append((at, decoded))
        seen.hits |= line_keys
        for kind, payload in _encoded_payloads(raw):
            _inspect_payload(
                ctx, label, payload, f"inside a {kind} token{where}", at, depth + 1, budget
            )
        if not top:
            continue
        for m in PLACEHOLDER_RE.finditer(raw):
            sink.add(
                Finding(
                    "placeholder",
                    label,
                    "placeholder",
                    lineno,
                    "error" if ctx.final else "info",
                    m.group(0),
                )
            )
        for m in DATA_URI_RE.finditer(raw):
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
        m = BASE64_RUN_RE.search(raw)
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
        numbered: list[tuple[int | None, str]] = [
            (line if line is not None else i, raw) for i, raw in enumerate(lines, start=1)
        ]
        _copied_text(ctx, label, numbered, prose=prose, where=where, seen=seen)
        if decoded_lines:
            _copied_text(
                ctx, label, decoded_lines, prose=True, where=f", after decoding{where}", seen=seen
            )
    return seen


def _copied_text(
    ctx: _Context,
    label: str,
    numbered: list[tuple[int | None, str]],
    *,
    prose: bool,
    where: str,
    seen: _Seen,
) -> None:
    """Whole lines found in the private documents, and, in prose, every run of SHINGLE_WORDS or more
    words found there; one finding per run, naming each document the run comes from."""
    corpus = ctx.corpus
    for lineno, raw in numbered:
        norm = _normalize_corpus_line(raw)
        if len(norm) < MIN_CORPUS_LINE:
            continue
        if prose and len(WORD_RE.findall(norm.lower())) >= SHINGLE_WORDS:
            continue  # matched word by word below
        source = corpus.lines.get(norm)
        if source and norm[:200] not in seen.copies:
            seen.copies.add(norm[:200])
            ctx.sink.add(
                Finding(
                    "private-copy",
                    label,
                    f"line copied from the private document {source}{where}",
                    lineno,
                    excerpt=norm[:200],
                )
            )
    if not prose:
        return
    tokens = [(word, lineno) for lineno, raw in numbered for word in _words(raw)]
    i = 0
    while i + SHINGLE_WORDS <= len(tokens):
        shingle = " ".join(word for word, _ in tokens[i : i + SHINGLE_WORDS])
        source = corpus.shingles.get(shingle)
        if source is None:
            i += 1
            continue
        sources = [source]
        end = i + SHINGLE_WORDS
        while end < len(tokens):
            nxt = corpus.shingles.get(
                " ".join(word for word, _ in tokens[end - SHINGLE_WORDS + 1 : end + 1])
            )
            if nxt is None:
                break
            if nxt not in sources:
                sources.append(nxt)
            end += 1
        if shingle not in seen.copies:
            seen.copies.add(shingle)
            names = ", ".join(sources[:3]) + (
                f" and {len(sources) - 3} more" if len(sources) > 3 else ""
            )
            ctx.sink.add(
                Finding(
                    "private-copy",
                    label,
                    f"{end - i} words in a row copied from the private document(s) {names}{where}",
                    tokens[i][1],
                    excerpt=shingle,
                )
            )
        i = end


def _literal_strings(rel_lower: str, text: str) -> list[str] | None:
    """Every string a JSON, notebook or TOML document holds, or every string literal of a Python
    file (implicitly concatenated literals and f-string parts joined), decoded; None when the file
    does not parse."""
    try:
        if rel_lower.endswith((".json", ".ipynb")):
            return list(_iter_strings(json.loads(text)))
        if rel_lower.endswith(".toml"):
            return list(_iter_strings(tomllib.loads(text)))
        if rel_lower.endswith(".py"):
            strings: list[str] = []
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    strings.append(node.value)
                elif isinstance(node, ast.Constant) and isinstance(node.value, bytes):
                    strings.append(node.value.decode("latin-1"))
                elif isinstance(node, ast.JoinedStr):
                    strings.append(
                        "".join(
                            v.value
                            for v in node.values
                            if isinstance(v, ast.Constant) and isinstance(v.value, str)
                        )
                    )
            return strings
    except (json.JSONDecodeError, tomllib.TOMLDecodeError, SyntaxError, ValueError, RecursionError):
        return None
    return []


def _check_literals(ctx: _Context, entry: Entry, text: str, seen: _Seen, budget: _Budget) -> None:
    """Strings that escaping hid from the line pass (they do not appear verbatim in the file): a
    marker, key, reference or private sentence spelled with escapes."""
    strings = _literal_strings(entry.rel.lower(), text) or []
    hidden = [s for s in strings if s.strip() and s not in text]
    where = " in a decoded string literal"
    for value in hidden:
        for hit in _pattern_hits(value, ctx.final):
            if _hit_key(hit) not in seen.hits:
                seen.hits.add(_hit_key(hit))
                _emit(ctx, entry.label, hit, None, where)
        for kind, payload in _encoded_payloads(value):
            _inspect_payload(
                ctx, entry.label, payload, f"inside a {kind} token{where}", None, 1, budget
            )
    if ctx.corpus and hidden:
        numbered: list[tuple[int | None, str]] = [
            (None, part) for value in hidden for part in _sentences(value).splitlines()
        ]
        _copied_text(ctx, entry.label, numbered, prose=True, where=where, seen=seen)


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


def _int_list(value: Any, n: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == n
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    )


def _without_manifest_coordinates(data: Any) -> Any:
    """The training manifest without the small coordinate fields its schema defines, each validated
    as the exporter writes it, so that a long but legitimate list of crops is not taken for voxel
    data. A field that does not validate still counts."""
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        return data

    def schema_field(key: str, value: Any) -> bool:
        if key in ("crop_shape_zyx", "crop_origin_zyx_L0"):
            return _int_list(value, 3)
        if key == "label_shift_yx":
            return _int_list(value, 2)
        if key == "row_frac":  # [lo, hi] with 0 <= lo <= hi <= 1, as the exporter checks
            return (
                isinstance(value, list)
                and len(value) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
                and 0 <= value[0] <= value[1] <= 1
            )
        return False

    records = []
    for rec in data["records"]:
        if isinstance(rec, dict):
            rec = {k: v for k, v in rec.items() if not schema_field(k, v)}
            proof = rec.get("firewall")
            if isinstance(proof, dict) and _int_list(proof.get("z_interval"), 2):
                rec["firewall"] = {k: v for k, v in proof.items() if k != "z_interval"}
        records.append(rec)
    return {**data, "records": records}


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
    counted = _without_manifest_coordinates(data) if entry.rel == TRAINING_MANIFEST else data
    biggest, total = _numeric_stats(counted)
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
        if not isinstance(cells, list):
            ctx.sink.add(Finding("invalid-json", label, "a notebook needs a list of cells"))
            cells = []
        with_outputs = sum(
            1
            for cell in cells
            if isinstance(cell, dict) and isinstance(cell.get("outputs"), list) and cell["outputs"]
        )
        if any(not isinstance(cell, dict) for cell in cells):
            ctx.sink.add(Finding("invalid-json", label, "a notebook cell is not an object"))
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


EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
WEIGHTS_URL_RE = re.compile(r"https://[A-Za-z0-9.\-]+\.[A-Za-z]{2,}(?::\d+)?/\S*[^/\s]")
SHARD_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,127}")
PARENT_RE = re.compile(r"PHerc[0-9A-Za-z]+")


def _real_digest(value: Any) -> bool:
    """64 lowercase hex digits that are not an obvious stand-in (one repeated digit, a two-digit
    pattern, or the digest of nothing)."""
    return _is_hex64(value) and len(set(value)) > 2 and value != EMPTY_SHA256


def _check_manifest(ctx: _Context, data: Any, flag: Callable[[str], None]) -> None:
    if not isinstance(data, dict) or data.get("schema") != TRAINING_MANIFEST_SCHEMA:
        flag(f"schema must be {TRAINING_MANIFEST_SCHEMA!r}")
        return
    if data.get("contains_ct_bytes") is not False:
        flag("contains_ct_bytes must be false")
    proof = data.get("firewall_proof")
    if not isinstance(proof, dict) or proof.get("reserved_third_overlap_slices") != 0:
        flag("firewall_proof must record zero reserved-third overlap")
    records = data.get("records")
    if not isinstance(records, list) or not records:
        flag("needs a non-empty 'records' list")
        return
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            flag(f"records[{i}] is not an object")
            continue
        problems = []
        if not (isinstance(rec.get("shard"), str) and SHARD_NAME_RE.fullmatch(rec["shard"])):
            problems.append("shard (a plain file name)")
        if not _real_digest(rec.get("shard_sha256")):
            problems.append("shard_sha256")
        size = rec.get("shard_bytes")
        if not (isinstance(size, int) and not isinstance(size, bool) and size > 0):
            problems.append("shard_bytes")
        if rec.get("split") not in MANIFEST_SPLITS:
            problems.append(f"split (one of {sorted(MANIFEST_SPLITS)})")
        parent = rec.get("physical_parent")
        if not (isinstance(parent, str) and PARENT_RE.fullmatch(parent)):
            problems.append("physical_parent")
        shape = rec.get("crop_shape_zyx")
        if not (_int_list(shape, 3) and all(v > 0 for v in shape)):
            problems.append("crop_shape_zyx (three positive integers)")
        origin = rec.get("crop_origin_zyx_L0")
        if origin is not None and not (_int_list(origin, 3) and all(v >= 0 for v in origin)):
            problems.append("crop_origin_zyx_L0 (null or three non-negative integers)")
        fw = rec.get("firewall")
        if not (
            isinstance(fw, dict)
            and fw.get("checked") is True
            and fw.get("reserved_third_overlap_slices") == 0
        ):
            problems.append("firewall (checked, with zero reserved-third overlap)")
        if problems:
            flag(f"records[{i}] needs a valid {', '.join(problems)}")


def _check_python_entry(rel: str, text: str, flag: Callable[[str], None]) -> None:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError) as exc:
        flag(f"does not parse as Python: {exc}")
        return
    name = PurePosixPath(rel).name
    if rel.startswith("scripts/"):
        has_main = any(
            isinstance(node, ast.If) and "__main__" in ast.unparse(node.test) for node in tree.body
        )
        if not has_main:
            flag('a release script needs an `if __name__ == "__main__":` entry point')
    elif name.startswith("test_"):
        if not any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
            for node in ast.walk(tree)
        ):
            flag("a required test file holds no test")
    elif name == "conftest.py" and not all(
        word in text
        for word in ("VESUVIUS_RELEASE_STRICT", "REQUIRED_TESTS", "pytest_sessionfinish")
    ):
        flag(
            "conftest.py must enforce strict mode: fail on any skipped test and on any test in "
            "REQUIRED_TESTS that did not pass (VESUVIUS_RELEASE_STRICT, pytest_sessionfinish)"
        )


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
    if rel == ".github/workflows/ci.yml":
        if "VESUVIUS_RELEASE_STRICT" not in text or "pytest" not in text:
            flag("the release CI must run pytest with VESUVIUS_RELEASE_STRICT set")
        for option in CI_TEST_DROPPING_OPTIONS:
            if re.search(rf"(?<![\w-]){re.escape(option)}(?![\w-])", text):
                flag(f"the release CI must run every test, and {option} leaves some out")
        return
    if rel == "requirements/lock.sh":
        if not text.startswith("#!"):
            flag("must be a shell script (#! line)")
        return
    if rel.endswith(".py"):
        _check_python_entry(rel, text, flag)
        return
    if rel.endswith(".md"):
        if not text.strip():
            flag("is empty")
        return
    if not rel.endswith(".json"):
        return
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return  # reported as invalid-json
    if rel == "configs/gp_top_third_holdout.json":
        if not isinstance(data, dict):
            flag("must be a JSON object")
    elif rel == "WEIGHTS.json":
        weights = data.get("weights") if isinstance(data, dict) else None
        if not isinstance(weights, list) or not weights:
            flag("needs a non-empty 'weights' list")
            return
        checks = (
            ("name", lambda v: isinstance(v, str) and bool(v.strip()), "a name"),
            (
                "url",
                lambda v: (
                    isinstance(v, str)
                    and WEIGHTS_URL_RE.fullmatch(v) is not None
                    and not re.match(r"https://(localhost|127\.|example\.)", v)
                ),
                "an https:// URL of a file on a public host",
            ),
            ("sha256", _real_digest, "a real SHA-256 (64 lowercase hex digits)"),
            (
                "bytes",
                lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0,
                "a positive byte count",
            ),
            ("license", lambda v: isinstance(v, str) and bool(v.strip()), "a license"),
            ("training_receipt_sha256", _real_digest, "a real SHA-256"),
            ("frozen_inference_config_sha256", _real_digest, "a real SHA-256"),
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
    elif rel == TRAINING_MANIFEST:
        _check_manifest(ctx, data, flag)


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

    def table(where: str, value: Any) -> dict[str, Any]:
        """A TOML table; a value of another type is a finding, and counts as empty."""
        if value is None:
            return {}
        if not isinstance(value, dict):
            sink.add(Finding("unpinned-dependency", rel, f"{where} must be a table"))
            return {}
        return value

    groups: list[tuple[str, Any]] = []
    project = table("project", data.get("project"))
    groups.append(("project.dependencies", project.get("dependencies", [])))
    extras = table("project.optional-dependencies", project.get("optional-dependencies"))
    for extra, reqs in extras.items():
        groups.append((f"project.optional-dependencies.{extra}", reqs))
    dep_groups = table("dependency-groups", data.get("dependency-groups"))
    for name, reqs in dep_groups.items():
        if isinstance(reqs, list):  # a group may include another group as a table
            reqs = [r for r in reqs if not isinstance(r, dict)]
        groups.append((f"dependency-groups.{name}", reqs))
    build = table("build-system", data.get("build-system"))
    groups.append(("build-system.requires", build.get("requires", [])))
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


def _scan_large(ctx: _Context, entry: Entry) -> str | None:
    """Stream a file too large to hold: hash it and run the hard checks. -> its SHA-256, or None when
    it cannot be read in full."""
    h = hashlib.sha256()
    state: dict[str, Any] = {"tail": b"", "pos": 0, "head": b"", "hdf5": False}
    seen: set[tuple[str, str]] = set()
    offsets = set(_hdf5_offsets(entry.size))

    def consume(chunk: bytes) -> None:
        if not state["head"]:
            state["head"] = chunk[:SNIFF_BYTES]
        h.update(chunk)
        pos = state["pos"]
        for off in offsets:
            if (
                pos <= off < pos + len(chunk)
                and chunk[off - pos : off - pos + 8] == b"\x89HDF\r\n\x1a\n"
            ):
                state["hdf5"] = True
        for rule, message in _hard_hits_in_bytes(state["tail"] + chunk):
            if (rule, message) not in seen:
                seen.add((rule, message))
                ctx.sink.add(Finding(rule, entry.label, message))
        state["tail"] = chunk[-STREAM_OVERLAP:]
        state["pos"] = pos + len(chunk)

    if not _stream_entry(ctx, entry, consume):
        return None
    magic = _ct_magic(state["head"]) or ("HDF5 file" if state["hdf5"] else None)
    if magic:
        ctx.sink.add(
            Finding(
                "raw-ct", entry.label, f"{magic} (by content): CT volume data is never published"
            )
        )
    return h.hexdigest()


def _scan_message(ctx: _Context, label: str, raw: bytes) -> None:
    """A commit or tag object: its message, author and tagger lines are published with it."""
    budget = _Budget()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        for rule, message in _hard_hits_in_bytes(raw):
            ctx.sink.add(Finding(rule, label, f"{message} in the object's bytes"))
    try:
        _inspect_text(ctx, label, text, budget=budget, where=" (commit or tag metadata)")
    except _OverBudget as exc:
        ctx.sink.add(Finding("uninspectable", label, str(exc)))


def _scan_entry(ctx: _Context, entry: Entry) -> None:
    label, rel = entry.label, entry.rel
    sink = ctx.sink
    budget = _Budget()
    try:
        _check_name(ctx, label, rel, "the path", budget)
    except _OverBudget as exc:
        sink.add(Finding("uninspectable", label, str(exc)))
    reason = _reserved_reason(rel)
    if reason:
        sink.add(Finding("reserved-path", label, f"{reason} must never be published"))
    if entry.kind == "symlink":
        target = entry.link_target
        if target is None and entry.blob:
            data = _read_entry(ctx, entry)
            target = data[:4096].decode("utf-8", "replace") if data is not None else "?"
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
    if entry.at_tip and entry.mode:
        ctx.modes[rel] = entry.mode

    if entry.size > MAX_IN_MEMORY_BYTES:
        digest = _scan_large(ctx, entry)
        if digest is not None:
            ctx.hashes[label] = digest
            if entry.at_tip:
                ctx.report.inventory[rel] = digest
        if entry.at_tip:
            ctx.kinds[rel] = "too large"
        ctx.report.binary_files += 1
        # Only the hard checks streamed through it; nothing that large can be inspected fully,
        # so no allowlist or waiver lets it through.
        sink.add(
            Finding(
                "uninspectable",
                label,
                f"file over {MAX_IN_MEMORY_BYTES:,} bytes: only the hard checks read it",
            )
        )
        return

    data = _read_entry(ctx, entry)
    if data is None:
        return
    digest = hashlib.sha256(data).hexdigest()
    ctx.hashes[label] = digest
    if entry.at_tip:
        ctx.report.inventory[rel] = digest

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
    try:
        _inspect_nested(ctx, label, rel, data, 0, budget)
    except _OverBudget as exc:
        sink.add(Finding("uninspectable", label, str(exc)))

    text, encoding = decode_text(data)
    if text is None or _container_kind(head):
        ctx.report.binary_files += 1
        if entry.at_tip:
            ctx.kinds[rel] = "binary"
        for rule, message in _hard_hits_in_bytes(data):
            sink.add(Finding(rule, label, f"{message} in binary content"))
        _check_binary_allowlist(ctx, entry, digest, data.startswith(PNG_SIGNATURE))
        return

    ctx.report.text_files += 1
    if entry.at_tip:
        ctx.kinds[rel] = "text"
    if encoding not in ("utf-8", "utf-8-sig"):
        # Not a leak by itself (the checks decode it), but text should be published as UTF-8.
        sink.add(
            Finding(
                "text-encoding", label, f"{encoding} text: publish text as UTF-8", None, "warning"
            )
        )
    limit = ctx.max_text_bytes
    if rel == TRAINING_MANIFEST:
        limit = max(limit, MAX_MANIFEST_TEXT_BYTES)
    if entry.size > limit:
        sink.add(
            Finding(
                "oversize",
                label,
                f"text file over the {limit:,}-byte limit",
                excerpt=f"{entry.size} bytes",
            )
        )
    # Prose and data are matched word by word. Code is matched by whole lines only: code from the
    # same lab shares technical phrasing with lab notes by construction, and the internal
    # references that do leak into code (paths, ledger ids, document names) have their own rule.
    prose = not rel.lower().endswith(CODE_SUFFIXES)
    try:
        seen = _inspect_text(ctx, label, text, budget=budget, prose=prose, top=True)
        _check_literals(ctx, entry, text, seen, budget)
    except _OverBudget as exc:
        sink.add(Finding("uninspectable", label, str(exc)))
    if rel.lower().endswith((".json", ".ipynb")):
        _check_json(ctx, entry, text)
    if entry.at_tip and _keep_text(rel):
        ctx.texts[rel] = text


def _check_binary_allowlist(ctx: _Context, entry: Entry, digest: str, is_png: bool) -> None:
    allowed = ctx.allow.get(entry.rel)

    def flag(message: str) -> None:
        ctx.sink.add(Finding("binary-file", entry.label, message))

    if allowed is None:
        flag(f"binary file ({entry.size:,} bytes) not in the binary allowlist")
        return
    if allowed["sha256"] != digest:
        flag(
            f"allowlisted binary changed: sha256 {digest[:12]}..., allowlist says "
            f"{allowed['sha256'][:12]}..."
        )
        return
    if not is_png:
        flag(
            "only PNG images can be allowlisted: the check cannot inspect other binary formats "
            "completely"
        )
        return
    if not ctx.final:
        return
    missing = []
    if not str(allowed.get("provenance") or "").strip():
        missing.append("its provenance (what it shows and where it comes from)")
    pixels = allowed.get("contains_scan_pixels")
    if not isinstance(pixels, bool):
        missing.append("contains_scan_pixels (true or false)")
    elif pixels and not str(allowed.get("redistribution") or "").strip():
        missing.append("the redistribution clearance for the scan pixels it shows")
    if not APPROVAL_RE.fullmatch(str(allowed.get("approved_by") or "").strip()):
        missing.append("an approval that reads '<name>, <YYYY-MM-DD>'")
    if missing:
        flag(f"the allowlisted image needs {'; '.join(missing)}")


def _check_files_at_tip(
    ctx: _Context, required_files: Sequence[str], entries: Sequence[Entry]
) -> None:
    sink = ctx.sink
    kinds = {e.rel: e.kind for e in entries if e.at_tip}
    for req in required_files:
        kind = kinds.get(req)
        if kind is None:
            message = "required for the submission but missing"
        elif kind != "file":
            message = f"required file is a {kind}, not a regular file"
        elif ctx.kinds.get(req) != "text":
            message = f"required file must be text, and this one is {ctx.kinds.get(req, 'unread')}"
        else:
            continue
        sink.add(Finding("missing-required", req, message, severity=ctx.ref_severity))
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
        if rel in CONTRACT_FILES or rel in required_files:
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


# ---------------------------------------------------------------------------------------------
# The build receipt
# ---------------------------------------------------------------------------------------------


def _cat_blobs(root: Path, specs: Sequence[str]) -> list[bytes | None] | None:
    """The content of each `<rev>:<path>` blob (None for one that is missing or not a blob); None
    when git fails or answers for fewer objects than asked."""
    if not specs:
        return []
    out = _git_bytes(
        ["cat-file", "--batch"],
        root,
        input_bytes=("\n".join(specs) + "\n").encode("utf-8", "surrogateescape"),
    )
    if out is None or out.returncode != 0:
        return None
    data = out.stdout
    pos = 0
    result: list[bytes | None] = []
    for _spec in specs:
        nl = data.find(b"\n", pos)
        if nl < 0:
            return None
        header = data[pos:nl]
        if header.endswith((b" missing", b" ambiguous")):
            result.append(None)
            pos = nl + 1
            continue
        parts = header.split()
        if len(parts) != 3 or not parts[2].isdigit():
            return None
        size = int(parts[2])
        body = data[nl + 1 : nl + 1 + size]
        if len(body) != size:
            return None
        result.append(body if parts[1] == b"blob" else None)
        pos = nl + 1 + size + 1
    return result


def receipt_sources(receipt: dict[str, Any] | None) -> list[str]:
    """The lab files a receipt says were shipped, which are public by definition, and the build's
    own policy files (the release list, waivers, binary allowlist and sign-offs): none of them is a
    private document."""
    if not receipt:
        return []
    out = [
        f["source"]
        for f in receipt.get("files", [])
        if isinstance(f, dict) and isinstance(f.get("source"), str)
    ]
    inputs = receipt.get("inputs") if isinstance(receipt.get("inputs"), dict) else {}
    for name in POLICY_INPUTS:
        rec = inputs.get(name)
        if isinstance(rec, dict) and isinstance(rec.get("path"), str):
            out.append(rec["path"])
    return out


def policy_from_receipt(
    receipt: dict[str, Any],
    lab_root: Path,
    waivers_path: Path | None = None,
    allowlist_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The waivers and binary allowlist the build used, read from the lab commit its receipt names
    and checked against the receipt's digests. A file given on the command line must be byte-for-
    byte that file too. InputError otherwise."""
    lab = receipt.get("lab") if isinstance(receipt.get("lab"), dict) else {}
    commit = lab.get("commit")
    inputs = receipt.get("inputs") if isinstance(receipt.get("inputs"), dict) else {}
    if not (_is_hex(commit, 40) or _is_hex(commit, 64)):
        raise InputError("the receipt does not name the lab commit it was built from")
    loaded: list[Any] = []
    for name, given, parse in (
        ("waivers", waivers_path, parse_waivers),
        ("binary_allowlist", allowlist_path, parse_binary_allowlist),
    ):
        flag = "--waivers" if name == "waivers" else "--allow-binary"
        rec = inputs.get(name)
        if rec is None:
            if given is not None:
                raise InputError(f"{flag} was given, but the build used no {name} file")
            loaded.append(parse([], name))
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("path"), str):
            raise InputError(f"the receipt does not record its {name} file")
        blobs = _cat_blobs(Path(lab_root), [f"{commit}:{rec['path']}"])
        if not blobs or blobs[0] is None:
            raise InputError(f"{rec['path']} is not in lab commit {commit[:12]}")
        data = blobs[0]
        if hashlib.sha256(data).hexdigest() != rec.get("sha256"):
            raise InputError(
                f"{rec['path']} at lab commit {commit[:12]} is not the file the build used"
            )
        if (
            given is not None
            and hashlib.sha256(Path(given).read_bytes()).hexdigest() != rec["sha256"]
        ):
            raise InputError(f"{flag} {given} is not the {name} file the build used")
        loaded.append(parse(_parse_json_bytes(data, f"{commit[:12]}:{rec['path']}"), rec["path"]))
    return loaded[0], loaded[1]


def _check_receipt(ctx: _Context, receipt: dict[str, Any]) -> None:
    sink = ctx.sink
    expected = {f["path"]: f for f in receipt["files"]}
    actual = ctx.report.inventory
    for path in sorted(set(expected) - set(actual)):
        sink.add(Finding("receipt-mismatch", path, "in the build receipt but not published"))
    for path in sorted(set(actual) - set(expected)):
        sink.add(Finding("receipt-mismatch", path, "published but not in the build receipt"))
    for path in sorted(set(actual) & set(expected)):
        want = expected[path]
        if actual[path] != want["sha256"]:
            sink.add(
                Finding(
                    "receipt-mismatch",
                    path,
                    f"sha256 {actual[path][:12]}... differs from the receipt's "
                    f"{want['sha256'][:12]}...",
                )
            )
        mode = ctx.modes.get(path)
        if want.get("mode") is not None and mode is not None and mode != want["mode"]:
            sink.add(
                Finding(
                    "receipt-mismatch",
                    path,
                    f"file mode {mode} differs from the receipt's {want['mode']}",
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


def _verify_receipt(
    ctx: _Context,
    receipt: dict[str, Any],
    lab_root: Path | None,
    approved_sha256: str | None,
    actual_sha256: str | None,
) -> None:
    """With --final, the receipt must be the approved one, from a passing, promoted final build of a
    clean lab commit, and every claim it makes about that commit must hold: each shipped file is
    the lab file it names, byte for byte, and so is each build input. The check running now must
    be the one that built the release."""
    sink = ctx.sink

    def bad(path: str, message: str) -> None:
        sink.add(Finding("receipt-mismatch", path, message))

    if approved_sha256 is None or (actual_sha256 or "") != approved_sha256.lower():
        bad(
            "(receipt)", "the receipt's SHA-256 is not the approved one given with --receipt-sha256"
        )
    if receipt.get("schema") != RECEIPT_SCHEMA:
        bad("(receipt)", f"schema is {receipt.get('schema')!r}, not {RECEIPT_SCHEMA!r}")
    for key in ("promoted", "embargo_checked"):
        if receipt.get(key) is not True:
            bad(
                "(receipt)", f"{key} is {receipt.get(key)!r}: not a passing, promoted --final build"
            )
    embargo = receipt.get("embargo")
    if not isinstance(embargo, dict) or embargo.get("ok") is not True:
        bad("(receipt)", "the receipt's own embargo report did not pass")
    files = [f for f in receipt["files"] if isinstance(f, dict)]
    listing = "".join(
        f"{f['path']}\t{f['sha256']}\n" for f in sorted(files, key=lambda f: f["path"])
    )
    if receipt.get("inventory_sha256") != hashlib.sha256(listing.encode("utf-8")).hexdigest():
        bad("(receipt)", "its inventory_sha256 does not match the files it lists")
    lab = receipt.get("lab") if isinstance(receipt.get("lab"), dict) else {}
    commit = lab.get("commit")
    if not (_is_hex(commit, 40) or _is_hex(commit, 64)):
        bad("(receipt)", "the receipt does not name the lab commit it was built from")
        return
    if lab_root is None:
        return
    kind = _git(["cat-file", "-t", commit], Path(lab_root))
    if kind is None or kind.returncode != 0 or kind.stdout.strip() != "commit":
        bad("(receipt)", f"lab commit {commit[:12]} is not in the repository at --lab-root")
        return
    specs: list[str] = []
    checks: list[tuple[str, str, str, int | None]] = []
    for f in files:
        size = f.get("bytes")
        if (
            not isinstance(f.get("source"), str)
            or not isinstance(size, int)
            or f.get("mode") not in ("100644", "100755")
        ):
            bad(f["path"], "the receipt entry lacks its source, size or mode")
            continue
        specs.append(f"{commit}:{f['source']}")
        checks.append((f["path"], f"the lab's {f['source']}", f["sha256"], size))
    inputs = receipt.get("inputs") if isinstance(receipt.get("inputs"), dict) else {}
    checker_at = None
    for name in (*POLICY_INPUTS, "checker", "builder"):
        rec = inputs.get(name)
        if rec is None and name in OPTIONAL_INPUTS:
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("path"), str):
            bad("(receipt)", f"the receipt does not record the {name.replace('_', ' ')}")
            continue
        if name == "checker":
            checker_at = len(specs)
        specs.append(f"{commit}:{rec['path']}")
        checks.append((f"(receipt: {name})", rec["path"], str(rec.get("sha256")), None))
    blobs = _cat_blobs(Path(lab_root), specs)
    if blobs is None:
        bad("(receipt)", "cannot read the lab commit's files to verify the receipt")
        return
    for (where, what, digest, size), blob in zip(checks, blobs, strict=True):
        if blob is None:
            bad(where, f"{what} is not in lab commit {commit[:12]}")
        elif hashlib.sha256(blob).hexdigest() != digest or (size is not None and len(blob) != size):
            bad(where, f"{what} at lab commit {commit[:12]} is not the file the receipt describes")
    # The check running now must be the committed one that built the release. Line ends aside:
    # git checks text out with CRLF on Windows.
    running = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    built_with = blobs[checker_at] if checker_at is not None else None
    if built_with is None or built_with.replace(b"\r\n", b"\n") != running:
        bad(
            "(receipt)",
            "this embargo check is not the one that built the release: run it from the lab "
            "commit the receipt names",
        )


def _check_corpus_against_receipt(ctx: _Context, receipt: dict[str, Any]) -> None:
    """Every private document the build read must be read again now. One that changed since is a
    warning: this check used its current text, so the two checks together cover both versions."""
    recorded = receipt.get("private_corpus")
    if not isinstance(recorded, list) or not recorded:
        ctx.sink.add(
            Finding(
                "private-corpus",
                "(receipt)",
                "the receipt records no private documents",
                severity=ctx.ref_severity,
            )
        )
        return
    now = {r["path"]: r for r in ctx.corpus.records}
    for rec in recorded:
        path = rec.get("path") if isinstance(rec, dict) else None
        if not isinstance(path, str):
            ctx.sink.add(
                Finding(
                    "private-corpus",
                    "(receipt)",
                    "a private-document entry without a path",
                    severity=ctx.ref_severity,
                )
            )
            continue
        current = now.get(path)
        if current is None:
            ctx.sink.add(
                Finding(
                    "private-corpus",
                    path,
                    "the build read this private document and this check did not: name it with "
                    "--private-corpus, or restore it in the lab",
                    severity=ctx.ref_severity,
                )
            )
        elif current["sha256"] != rec.get("sha256"):
            ctx.sink.add(
                Finding(
                    "private-corpus",
                    path,
                    "changed since the build; this check used its current text",
                    severity="warning",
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
    receipt_sha256: str | None = None,
    approved_receipt_sha256: str | None = None,
) -> Report:
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")
    report = Report(root=str(root), mode="final" if final else "scaffold")
    sink = _Sink(report)
    corpus = private_corpus
    if corpus is None:
        corpus = (
            discover_private_corpus(Path(lab_root), exclude=receipt_sources(receipt))
            if lab_root is not None
            else PrivateCorpus()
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
    for item in corpus.skipped:
        sink.add(
            Finding(
                "private-corpus",
                item,
                "a private document the check could not read in full",
                severity=ctx.ref_severity,
            )
        )
    in_git = use_git and (root / ".git").exists()
    if in_git:
        entries = _walk_git(root, report, sink)
        if entries is None:
            entries = []
        else:
            for label, raw in _git_messages(root, report, sink):
                _scan_message(ctx, label, raw)
            if final:
                _check_refs(root, report, sink, ctx.ref_severity)
    else:
        entries = _walk_filesystem(root, sink, skip_top_git=(root / ".git").exists())
    for entry in entries:
        _scan_entry(ctx, entry)
    _check_files_at_tip(ctx, required_files, entries)
    if in_git and lab_root is not None:
        _check_history(root, Path(lab_root), sink)
    if receipt is not None:
        _check_receipt(ctx, receipt)
        if final:
            _verify_receipt(ctx, receipt, lab_root, approved_receipt_sha256, receipt_sha256)
            _check_corpus_against_receipt(ctx, receipt)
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
        approver = waiver["approved_by"].strip()
        if approver.lower().startswith("pending"):
            report.findings.append(
                Finding(
                    "invalid-waiver",
                    waiver["path"],
                    f"waiver for {waiver['rule']} at line {waiver['line']} is not approved yet "
                    f"({waiver['approved_by']})",
                    severity="error" if final else "warning",
                )
            )
        elif final and not APPROVAL_RE.fullmatch(approver):
            report.findings.append(
                Finding(
                    "invalid-waiver",
                    waiver["path"],
                    f"waiver for {waiver['rule']} at line {waiver['line']}: its approval must "
                    "read '<name>, <YYYY-MM-DD>'",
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


def _shown(f: Finding, redact: bool) -> tuple[str, str, str]:
    """(where, detail, waiver note) of a finding as printed; masked when redacting."""
    where, detail = f.where(), f.describe(redact)
    note = f"  [waived: {f.waived_by}]" if f.waived_by else ""
    if redact:
        where, detail = _redact_text(where), _redact_text(detail)
        note = "  [waived]" if f.waived_by else ""
    return where, detail, note


def format_report(report: Report, max_per_rule: int = 40, *, redact: bool = False) -> str:
    out = io.StringIO()
    root = _redact_text(report.root) if redact else report.root
    out.write(f"Embargo check of {root} (mode: {report.mode})\n")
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
            where, detail, note = _shown(f, redact)
            out.write(f"  [{f.rule}] {where}: {detail}{note}\n")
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
            where, detail, _note = _shown(f, redact)
            detail = detail.replace("|", "\\|")
            lines.append(f"| {sev} | {f.rule} | `{where}` | {detail} |")
        if len(rows) > max_rows:
            lines.append(f"| | | | ... and {len(rows) - max_rows} more |")
    return "\n".join(lines) + "\n"


def _outside(path: Path, root: Path) -> bool:
    return not Path(os.path.abspath(path)).resolve().is_relative_to(Path(root).resolve())


def report_target_problem(path: Path, *forbidden_roots: Path) -> str | None:
    """Why a report or summary may not be written at `path`: a link, a hard-linked or special file,
    or a place inside a tree that is checked or built. None when it is safe."""
    path = Path(os.path.abspath(path))
    for root in forbidden_roots:
        if root is not None and not _outside(path, root):
            return f"{path} is inside {root}"
    if os.path.lexists(path):
        st = os.lstat(path)
        if _file_is_link(path, st):
            return f"{path} is a link"
        if not stat.S_ISREG(st.st_mode):
            return f"{path} is not a regular file"
        if st.st_nlink > 1:
            return f"{path} is hard-linked to another file"
    return None


def open_report(path: Path, *, append: bool) -> io.TextIOWrapper:
    """Open a report for writing without following a link and without touching a file that has
    another name: such a file could be a shipped file."""
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | (os.O_APPEND if append else 0)
    fd = os.open(path, flags, 0o644)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
        os.close(fd)
        raise OSError(f"{path} is not a single regular file")
    if not append:
        os.ftruncate(fd, 0)
    return open(fd, "a" if append else "w", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root", type=Path, help="the release tree to check")
    ap.add_argument(
        "--final",
        action="store_true",
        help="release-day mode, on a full clone of the release repository: placeholders, "
        "internal references and missing files are errors; needs --lab-root, --receipt, "
        "--receipt-sha256 and at least one --private-corpus",
    )
    ap.add_argument(
        "--waivers",
        type=Path,
        help="JSON waivers (see the rule list above); with --final they are read from the lab "
        "commit the receipt names, and a file given here must be that file",
    )
    ap.add_argument(
        "--allow-binary",
        type=Path,
        help="JSON allowlist of binary files with SHA-256; with --final read like --waivers",
    )
    ap.add_argument(
        "--lab-root",
        type=Path,
        help="lab repository: its documents form the private corpus, and in a git release tree "
        "its history must share no commit with the release; needs --receipt",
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
        nargs="+",
        default=[],
        metavar="PATH",
        help="more required release files, on top of the submission's standard set",
    )
    ap.add_argument("--max-text-bytes", type=int, default=DEFAULT_MAX_TEXT_BYTES)
    ap.add_argument("--receipt", type=Path, help="build receipt the published files must match")
    ap.add_argument(
        "--receipt-sha256",
        help="the SHA-256 of the receipt tee approved; required with --final",
    )
    ap.add_argument(
        "--no-git",
        action="store_true",
        help="check the files on disk even in a git repository (never with --final)",
    )
    ap.add_argument("--json", type=Path, help="also write the report as JSON here")
    ap.add_argument("--summary-md", type=Path, help="append a Markdown summary here")
    ap.add_argument(
        "--redact",
        action="store_true",
        help="mask matched text, markers, credentials and internal references in the printed "
        "report and summary",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def usage(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    if args.final:
        missing = [
            flag
            for flag, value in (
                ("--lab-root", args.lab_root),
                ("--receipt", args.receipt),
                ("--receipt-sha256", args.receipt_sha256),
                ("--private-corpus", args.private_corpus),
            )
            if not value
        ]
        if missing:
            return usage(
                f"--final needs {', '.join(missing)}: the release-day check compares the "
                "repository with the lab's history, the approved build receipt and every private "
                "document"
            )
        if args.no_git:
            return usage("--final checks the published repository itself, so not with --no-git")
        if not (args.root / ".git").exists():
            return usage(
                "--final runs on a full clone of the release repository, and this folder is not "
                "a git repository"
            )
    if args.lab_root is not None and args.receipt is None:
        return usage(
            "--lab-root needs --receipt: the receipt says which lab files ship, so that they "
            "are not taken for private documents"
        )
    if args.receipt_sha256 is not None and not _is_hex(args.receipt_sha256.lower(), 64):
        return usage("--receipt-sha256 must be 64 hex digits")
    for path in args.private_corpus:
        if not path.exists():
            return usage(f"--private-corpus {path} does not exist")
    for name in ("json", "summary_md"):
        target = getattr(args, name)
        if target is not None:
            problem = report_target_problem(target, args.root)
            if problem:
                return usage(f"--{name.replace('_', '-')}: {problem}")
    try:
        receipt = None
        receipt_digest = None
        if args.receipt is not None:
            data = args.receipt.read_bytes()
            receipt_digest = hashlib.sha256(data).hexdigest()
            receipt = parse_receipt(_parse_json_bytes(data, str(args.receipt)), str(args.receipt))
        if args.final:
            assert receipt is not None
            waivers, allow = policy_from_receipt(
                receipt, args.lab_root, args.waivers, args.allow_binary
            )
        else:
            waivers = load_waivers(args.waivers)
            allow = load_binary_allowlist(args.allow_binary)
        corpus = None
        if args.lab_root is not None:
            corpus = discover_private_corpus(
                args.lab_root, args.private_corpus, exclude=receipt_sources(receipt)
            )
        elif args.private_corpus:
            corpus = load_private_corpus(args.private_corpus)
        report = check_tree(
            args.root,
            final=args.final,
            waivers=waivers,
            binary_allowlist=allow,
            private_corpus=corpus,
            required_files=(*DEFAULT_REQUIRED_FILES, *args.require),
            max_text_bytes=args.max_text_bytes,
            lab_root=args.lab_root,
            use_git=not args.no_git,
            receipt=receipt,
            receipt_sha256=receipt_digest,
            approved_receipt_sha256=args.receipt_sha256,
        )
    except (OSError, ValueError) as exc:
        return usage(str(exc))
    print(format_report(report, redact=args.redact), end="")
    try:
        if args.json:
            with open_report(args.json, append=False) as fh:
                fh.write(json.dumps(report.to_json(), indent=2) + "\n")
        if args.summary_md:
            with open_report(args.summary_md, append=True) as fh:
                fh.write(format_summary_markdown(report, redact=args.redact))
    except OSError as exc:
        return usage(f"cannot write the report: {exc}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
