#!/usr/bin/env python3
"""Build the public 3D Ink submission tree from an explicit file list, then run the embargo check.

Nothing reaches the public tree unless `vesuvius-3d-ink-submission/RELEASE_FILES.json` lists it.
Each entry names a release path and, optionally, the lab file it comes from (by default the file of
the same path under `vesuvius-3d-ink-submission/`). An entry whose source does not exist yet must
say why under `pending`; it is an open slot, and an error with `--final`.

The whole list is validated before anything is written: its types and keys; release paths that are
relative, portable and clear of version-control, environment and cache folders (in any letter
case), with no two that collide on a case-insensitive file system, folders included; sources, the
template folder and the policy files inside the lab with no symbolic link on the way; no lab-only
file listed for shipping. The tree is then built in a fresh staging folder next to `--out` and
checked there. Only a passing build is renamed to `--out`, after its receipt is written; a failing
one is kept as `<out>.REJECTED-<time>` for inspection. `--out` must not exist, and the receipt next
to the tree is created, never overwritten.

Every lab file the build uses is read once, and the bytes it hashes are the bytes it uses. Scaffold
builds read the working copy. Final builds read the blobs committed at the lab's HEAD (the list,
the waivers, the binary allowlist, the sign-offs and every shipped file), so the receipt names the
exact commit and bytes; the release-day check reads the same policy from that commit.

The build fails when:
  - the list or a policy file is invalid, or a listed source is missing and not marked pending;
  - with --final: a slot is still pending; a release sign-off is not approved; a source, or one of
    the build's own inputs (the list, the waivers, the binary allowlist, the sign-offs, this
    builder and the embargo check), is not committed unchanged at the lab's HEAD; the lab's HEAD
    moves during the build; no --private-corpus is given, or a private document cannot be read;
  - a file under `vesuvius-3d-ink-submission/` is neither listed nor declared `lab_only`, or the
    template folder holds a symbolic link, or a folder cannot be listed;
  - shipped Python imports a `vesuvius_lab` module that is not shipped, or a third-party package
    that the release `pyproject.toml` does not declare for that code (runtime code may use only
    `project.dependencies`; tests may also use the `test` extra). Imports under TYPE_CHECKING are
    ignored. Imports guarded by an `except ImportError` that does not re-raise, and imports listed
    under `optional_imports`, are warnings. Any other import inside a function is a warning while
    scaffolding and an error with --final;
  - the embargo check finds an error in the built tree (--final always runs it); its private
    corpus is every lab document that does not ship, plus the documents named with
    --private-corpus;
  - the files in the tree are not exactly the files the build copied.

Final builds also read the private documents kept outside the lab, so that no line of them ships
(the runbook names the exact list):

    python scripts/build_submission_package.py --out /tmp/vesuvius-3d-ink-submission
    python scripts/build_submission_package.py --out D:/vesuvius_data/outputs/release/tree --final \\
        --private-corpus D:/vesuvius_data/outputs/RESEARCH_LEDGER.jsonl \\
        --private-corpus D:/vesuvius_data/outputs/RESEARCH_INDEX.md \\
        --private-corpus D:/vesuvius_data/outputs/CURRENT_STATE.md
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

LAB_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR_NAME = "vesuvius-3d-ink-submission"
DEFAULT_LIST = LAB_ROOT / TEMPLATE_DIR_NAME / "RELEASE_FILES.json"
CHECKER_PATH = Path(__file__).resolve().with_name("check_public_release_embargo.py")
BUILDER_PATH = Path(__file__).resolve()
PACKAGE = "vesuvius_lab"
TEST_EXTRA = "test"
CACHE_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})
RESERVED_PARTS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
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
WINDOWS_RESERVED_RE = re.compile(r"^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?$", re.IGNORECASE)
LIST_KEYS = frozenset(
    {
        "scope",
        "about",
        "template_dir",
        "waivers",
        "binary_allowlist",
        "signoffs",
        "lab_only",
        "files",
        "optional_imports",
    }
)
ENTRY_KEYS = frozenset({"path", "source", "pending", "owner", "note"})
# The policy files the release list names, with their default names in the template folder.
POLICY_FILES = (
    ("waivers", "EMBARGO_WAIVERS.json"),
    ("binary_allowlist", "BINARY_ALLOWLIST.json"),
    ("signoffs", "RELEASE_SIGNOFFS.json"),
)
SIGNOFF_KEYS = frozenset({"id", "question", "approved_by", "evidence", "note"})
# Every shipped file is a plain file, mode 644: a release published from Windows records no
# executable bit, so the receipt does not promise one.
SHIP_MODE = "100644"
# Nothing larger ships: the embargo check cannot inspect it in full (MAX_IN_MEMORY_BYTES there).
MAX_SHIP_BYTES = 64 * 1024 * 1024
# Python larger than this is not parsed for imports (the embargo check flags it as oversize).
MAX_PARSE_BYTES = 2 * 1024 * 1024

# Import names whose distribution name differs from the import name.
IMPORT_TO_DIST = {
    "PIL": "pillow",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "cv2": "opencv-python",
    "google": "protobuf",
}


@dataclass
class Issue:
    kind: str
    path: str
    message: str
    severity: str = "error"


@dataclass
class BuildResult:
    out: str
    final: bool
    tree: str | None = None
    shipped: list[dict[str, Any]] = field(default_factory=list)
    pending: list[dict[str, str]] = field(default_factory=list)
    open_signoffs: list[dict[str, str]] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    embargo_ok: bool | None = None

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        if self.errors or self.embargo_ok is False:
            return False
        return not (self.final and self.embargo_ok is not True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lf(data: bytes) -> bytes:
    """The bytes with CRLF line ends made LF: how git stores a text file checked out on Windows."""
    return data.replace(b"\r\n", b"\n")


def _normalize_dist(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


_CHECKERS: dict[str, Any] = {}


def load_checker():
    """The embargo check at CHECKER_PATH, loaded once per path."""
    key = str(CHECKER_PATH)
    if key not in _CHECKERS:
        spec = importlib.util.spec_from_file_location("check_public_release_embargo", CHECKER_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules.setdefault(spec.name, module)
        # No bytecode cache: it would be a new, untracked file in the lab.
        saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            spec.loader.exec_module(module)
        finally:
            sys.dont_write_bytecode = saved
        _CHECKERS[key] = module
    return _CHECKERS[key]


def _read_limited(path: Path, limit: int = MAX_SHIP_BYTES) -> bytes:
    """The whole file, refusing one over `limit` bytes or a link."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise OSError(f"{path} is over the {limit:,}-byte limit")
    return data


# ---------------------------------------------------------------------------------------------
# The release list
# ---------------------------------------------------------------------------------------------


def path_problem(path: Any) -> str | None:
    """Why `path` is not a safe, portable, relative POSIX path; None when it is one."""
    if not isinstance(path, str) or not path:
        return "empty or not a string"
    if "\\" in path or ":" in path or path.startswith("/"):
        return "absolute or not a POSIX path"
    if any(ord(c) < 32 or c in '<>"|?*' for c in path):
        return "has a character that Windows does not allow"
    pure = PurePosixPath(path)
    if pure.as_posix() != path:
        return "not in normal form"
    for part in pure.parts:
        if part in ("", ".", ".."):
            return "has a '.' or '..' part"
        if part != part.rstrip(" ."):
            return "a part ends in a space or a dot"
        if WINDOWS_RESERVED_RE.match(part):
            return f"{part!r} is a reserved name on Windows"
    return None


def reserved_part(path: str) -> str | None:
    """The first folder or file name in `path` that must never ship, in any letter case: Windows
    and macOS treat `.GIT` and `.git` as one name."""
    for part in PurePosixPath(path).parts:
        folded = unicodedata.normalize("NFC", part).casefold()
        if folded in RESERVED_PARTS or folded.endswith(".egg-info"):
            return part
    return None


def _portable_key(path: str) -> str:
    return unicodedata.normalize("NFC", path).casefold()


def _is_link(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def resolve_in_lab(lab_root: Path, rel: str) -> tuple[Path | None, str | None]:
    """(absolute path, problem): `rel` under `lab_root`, with no link on the way and no escape."""
    path = lab_root
    for part in PurePosixPath(rel).parts:
        path = path / part
        if _is_link(path):
            return None, f"{path.relative_to(lab_root).as_posix()} is a symbolic link"
    if not Path(os.path.realpath(path)).is_relative_to(Path(os.path.realpath(lab_root))):
        return None, "resolves outside the lab repository"
    return path, None


class LabReader:
    """Reads lab files for the build, each once, so that the bytes it hashes are the bytes it uses.

    A scaffold build reads the working copy. A final build reads the blob committed at the lab's
    HEAD and refuses a file whose working copy differs from it."""

    def __init__(
        self, lab_root: Path, snapshot: dict[str, Any] | None, final: bool, result: BuildResult
    ) -> None:
        self.lab_root = lab_root
        self.snapshot = snapshot
        self.final = final
        self.result = result

    def issue(self, kind: str, path: str, message: str) -> None:
        self.result.issues.append(Issue(kind, path, message))

    def read(self, rel: str, what: str) -> bytes | None:
        """The bytes of lab file `rel`; None, with an issue, when it cannot be used."""
        path, problem = resolve_in_lab(self.lab_root, rel)
        if problem is not None or path is None:
            self.issue("bad-entry", rel, f"the {what}: {problem}")
            return None
        if not path.is_file():
            self.issue("bad-entry", rel, f"the {what} is not a regular file")
            return None
        if self.final:
            head = _committed(self.snapshot, rel)
            if head is None or head[0] not in ("100644", "100755"):
                self.issue(
                    "uncommitted-input",
                    rel,
                    f"the {what} must be committed unchanged at the lab's HEAD for a final build",
                )
                return None
            try:
                return _blob_bytes(self.lab_root, head[1])
            except OSError as exc:
                self.issue("lab-state", rel, f"the {what}: {exc}")
                return None
        try:
            return _read_limited(path)
        except OSError as exc:
            self.issue("bad-entry", rel, f"the {what} cannot be read: {exc}")
            return None


def _lab_rel(lab_root: Path, path: Path) -> str | None:
    """`path` relative to the lab, through no link; None when it is outside the lab."""
    real = Path(os.path.realpath(path))
    real_lab = Path(os.path.realpath(lab_root))
    if not real.is_relative_to(real_lab):
        return None
    return real.relative_to(real_lab).as_posix()


def load_release_list(
    list_path: Path, lab_root: Path, result: BuildResult, reader: LabReader | None = None
) -> dict[str, Any] | None:
    """Parse and validate the whole release list. Problems become `bad-entry` errors; nothing is
    written. Returns None when the list cannot be used at all."""

    def bad(where: str, message: str) -> None:
        result.issues.append(Issue("bad-entry", where, message))

    reader = reader or LabReader(lab_root, None, False, result)
    list_path = Path(list_path)
    list_rel = _lab_rel(lab_root, list_path)
    if list_rel is None or _is_link(list_path):
        bad(str(list_path), "the release list must be a regular file inside the lab repository")
        return None
    raw = reader.read(list_rel, "release list")
    if raw is None:
        return None
    try:
        spec = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        bad(list_rel, f"not valid JSON: {exc}")
        return None
    if not isinstance(spec, dict):
        bad(list_rel, "must be a JSON object")
        return None
    for key in sorted(set(spec) - LIST_KEYS):
        bad(list_rel, f"unknown key {key!r}")

    template_dir = spec.get("template_dir", TEMPLATE_DIR_NAME)
    problem = path_problem(template_dir)
    template_abs = None
    if problem is None:
        template_abs, problem = resolve_in_lab(lab_root, template_dir)
    if problem is not None or template_abs is None or not template_abs.is_dir():
        bad(list_rel, f"template_dir {template_dir!r}: {problem or 'not a folder'}")
        return None

    # Policy files by their path in the lab; None when the file does not exist.
    policy: dict[str, str | None] = {}
    for key, default in POLICY_FILES:
        name = spec.get(key, default)
        problem = path_problem(name)
        target = None
        if problem is None:
            target, problem = resolve_in_lab(lab_root, f"{template_dir}/{name}")
        if problem is not None or target is None:
            bad(list_rel, f"{key} {name!r}: {problem}")
            policy[key] = None
            continue
        if os.path.lexists(target) and not target.is_file():
            bad(list_rel, f"{key} {name!r} is not a regular file")
        policy[key] = f"{template_dir}/{name}" if target.is_file() else None

    lab_only = spec.get("lab_only", [])
    if not isinstance(lab_only, list) or any(path_problem(n) for n in lab_only):
        bad(list_rel, "lab_only must be a list of safe relative paths")
        lab_only = []
    lab_only_sources = {f"{template_dir}/{n}" for n in lab_only} | {list_rel}
    lab_only_sources |= {rel for rel in policy.values() if rel}

    optional = spec.get("optional_imports", [])
    if not isinstance(optional, list) or not all(
        isinstance(o, dict)
        and isinstance(o.get("module"), str)
        and isinstance(o.get("reason"), str)
        and set(o) <= {"module", "reason"}
        for o in optional
    ):
        bad(list_rel, "optional_imports must be a list of {module, reason} objects")
        optional = []

    files = spec.get("files")
    if not isinstance(files, list):
        bad(list_rel, "files must be a list")
        files = []
    seen: dict[str, str] = {}
    valid: list[dict[str, Any]] = []
    for i, entry in enumerate(files):
        where = f"{list_rel} entry {i}"
        if not isinstance(entry, dict):
            bad(where, "not an object")
            continue
        for key in sorted(set(entry) - ENTRY_KEYS):
            bad(where, f"unknown key {key!r}")
        path = entry.get("path")
        problem = path_problem(path)
        if problem is not None:
            bad(where, f"unsafe release path {path!r}: {problem}")
            continue
        part = reserved_part(path)
        if part is not None:
            bad(path, f"goes through {part!r}, which must never ship")
            continue
        key = _portable_key(path)
        if key in seen:
            what = "listed twice" if seen[key] == path else f"collides with {seen[key]!r}"
            bad(path, f"{what} (paths must differ on a case-insensitive file system)")
            continue
        seen[key] = path
        for opt in ("pending", "owner", "note", "source"):
            if opt in entry and not isinstance(entry[opt], str):
                bad(path, f"{opt} must be a string")
        source = entry.get("source", f"{template_dir}/{path}")
        if not isinstance(source, str):
            continue
        problem = path_problem(source)
        abs_source = None
        if problem is None and reserved_part(source) is not None:
            problem = f"goes through {reserved_part(source)!r}"
        if problem is None:
            abs_source, problem = resolve_in_lab(lab_root, source)
        if problem is not None or abs_source is None:
            bad(path, f"unsafe source {source!r}: {problem}")
            continue
        if source in lab_only_sources:
            bad(path, f"source {source!r} is a lab-only file and never ships")
            continue
        valid.append({**entry, "_source": source, "_abs": abs_source})
    # Folders too: `Docs/a.md` and `docs/b.md` land in one folder on Windows and in two on Linux.
    spellings: dict[str, str] = {}
    for key, path in sorted(seen.items()):
        parts = path.split("/")
        for j in range(1, len(parts)):
            prefix = "/".join(parts[:j])
            if _portable_key(prefix) in seen:
                bad(path, f"{seen[_portable_key(prefix)]!r} is listed as a file and as its folder")
                break
            other = spellings.setdefault(_portable_key(prefix), prefix)
            if other != prefix:
                bad(
                    path,
                    f"its folder {prefix!r} collides with {other!r} (paths must differ on a "
                    "case-insensitive file system)",
                )
                break
    return {
        **spec,
        "files": valid,
        "lab_only": lab_only,
        "optional_imports": optional,
        "_template_dir": template_dir,
        "_template_abs": template_abs,
        "_policy": policy,
        "_list_rel": list_rel,
        "_list_sha256": _sha256_bytes(raw),
    }


def check_template_coverage(spec: dict[str, Any], lab_root: Path, result: BuildResult) -> None:
    """Every file under the template folder must be shipped or declared lab-only."""
    template_dir = spec["_template_dir"]
    root = spec["_template_abs"]
    sources = {e["_source"] for e in spec["files"]}
    lab_only = {f"{template_dir}/{name}" for name in spec["lab_only"]}
    # The list and its policy files never ship, whether lab_only names them or not.
    policy_files = {spec["_list_rel"], *(rel for rel in spec["_policy"].values() if rel)}
    for name in sorted(lab_only):
        if not (lab_root / name).is_file():
            result.issues.append(
                Issue("lab-only", name, "declared lab_only but not found", severity="warning")
            )

    def walk_error(exc: OSError) -> None:
        where = Path(exc.filename) if exc.filename else root
        rel = (
            where.relative_to(lab_root).as_posix() if where.is_relative_to(lab_root) else str(where)
        )
        result.issues.append(Issue("unreadable", rel, f"cannot be listed ({exc.strerror or exc})"))

    for dirpath, dirnames, filenames in os.walk(root, onerror=walk_error, followlinks=False):
        for name in sorted([*dirnames, *filenames]):
            path = Path(dirpath) / name
            if _is_link(path):
                result.issues.append(
                    Issue(
                        "link-in-template",
                        path.relative_to(lab_root).as_posix(),
                        "a symbolic link or junction inside the template folder; replace it "
                        "with the file itself",
                    )
                )
        dirnames[:] = sorted(
            d for d in dirnames if d not in CACHE_DIR_NAMES and not _is_link(Path(dirpath) / d)
        )
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if _is_link(path):
                continue
            rel = path.relative_to(lab_root).as_posix()
            if rel not in sources and rel not in lab_only and rel not in policy_files:
                result.issues.append(
                    Issue(
                        "unlisted-template-file",
                        rel,
                        "not in RELEASE_FILES.json: list it under files or lab_only",
                    )
                )


# ---------------------------------------------------------------------------------------------
# The lab's state, so the receipt names the exact sources
# ---------------------------------------------------------------------------------------------


def _git(lab_root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=str(lab_root),
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def lab_snapshot(lab_root: Path) -> dict[str, Any] | None:
    """HEAD, the mode and object id of every file in it, and the paths whose working copy differs
    from it (changed, staged, deleted or untracked). None when `lab_root` is not the top of a git
    work tree with a commit."""
    top = _git(lab_root, "rev-parse", "--show-toplevel")
    if top is None or os.path.realpath(top.strip()) != os.path.realpath(lab_root):
        return None
    head = _git(lab_root, "rev-parse", "--verify", "HEAD^{commit}")
    tree = _git(lab_root, "ls-tree", "-r", "-z", "--full-tree", "HEAD")
    status = _git(lab_root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if head is None or tree is None or status is None:
        return None
    blobs: dict[str, tuple[str, str]] = {}
    for item in tree.split("\0"):
        if item:
            meta, _, path = item.partition("\t")
            mode, _kind, oid = meta.split()
            blobs[path] = (mode, oid)
    changed: set[str] = set()
    items = status.split("\0")
    i = 0
    while i < len(items):
        item = items[i]
        if len(item) > 3:
            changed.add(item[3:])
            if "R" in item[:2] or "C" in item[:2]:
                i += 1
                if i < len(items) and items[i]:
                    changed.add(items[i])
        i += 1
    return {"commit": head.strip(), "dirty": bool(changed), "blobs": blobs, "changed": changed}


def _object_id(data: bytes, length: int) -> str:
    """The git object id of a blob with these bytes, in a SHA-1 (40) or SHA-256 (64) repository."""
    header = b"blob %d\0" % len(data)
    algo = hashlib.sha1 if length == 40 else hashlib.sha256
    return algo(header + data).hexdigest()


def _blob_bytes(lab_root: Path, oid: str, limit: int = MAX_SHIP_BYTES) -> bytes:
    """The committed bytes of blob `oid`: no checkout filters or line-ending conversion, so a
    release built on Windows ships the same bytes as one built on Linux. The size is read first,
    and the bytes read must hash to the object id itself, so a short or failed read is an error."""
    size_text = _git(lab_root, "cat-file", "-s", oid)
    if size_text is None or not size_text.strip().isdigit():
        raise OSError(f"cannot read the size of blob {oid[:12]}")
    size = int(size_text.strip())
    if size > limit:
        raise OSError(f"blob {oid[:12]} is {size:,} bytes, over the {limit:,}-byte limit")
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", "cat-file", "blob", oid],
            cwd=str(lab_root),
            capture_output=True,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise OSError(f"git cat-file blob {oid[:12]} failed ({exc})") from exc
    data = proc.stdout
    if proc.returncode != 0 or len(data) != size or _object_id(data, len(oid)) != oid:
        raise OSError(f"blob {oid[:12]} could not be read in full")
    return data


def _write_bytes_new(dest: Path, data: bytes) -> None:
    """Create `dest` with `data`, mode 644; never overwrite a file or follow a link."""
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(dest, flags, 0o644)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.chmod(dest, 0o644)


# ---------------------------------------------------------------------------------------------
# Copying
# ---------------------------------------------------------------------------------------------


def _committed(snapshot: dict[str, Any] | None, rel: str) -> tuple[str, str] | None:
    """(mode, object id) of `rel` at the lab's HEAD when its working copy is unchanged."""
    if snapshot is None or rel in snapshot["changed"]:
        return None
    return snapshot["blobs"].get(rel)


def copy_files(
    spec: dict[str, Any],
    staging: Path,
    result: BuildResult,
    snapshot: dict[str, Any] | None,
    lab_root: Path,
) -> None:
    """Copy every listed file into `staging`, mode 644. Scaffold builds copy the working copy. Final
    builds copy the blob committed at the lab's HEAD, and refuse a source whose working copy differs
    from it, so that what tee reviews is what ships."""
    for entry in spec["files"]:
        path, source, src = entry["path"], entry["_source"], entry["_abs"]
        pending = entry.get("pending")
        if src.is_file() and not _is_link(src):
            dest = staging / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            head = _committed(snapshot, source)
            try:
                if result.final:
                    if head is None:
                        result.issues.append(
                            Issue(
                                "uncommitted-source",
                                path,
                                f"{source} is not committed unchanged at the lab's HEAD; final "
                                "builds ship committed files only",
                            )
                        )
                        continue
                    if head[0] not in ("100644", "100755"):
                        result.issues.append(
                            Issue(
                                "uncommitted-source",
                                path,
                                f"{source} is not a regular file at the lab's HEAD "
                                f"(mode {head[0]})",
                            )
                        )
                        continue
                    data = _blob_bytes(lab_root, head[1])
                else:
                    data = _read_limited(src)
                _write_bytes_new(dest, data)
            except FileExistsError:
                result.issues.append(
                    Issue("collision", path, "another listed path already wrote this file")
                )
                continue
            except OSError as exc:
                result.issues.append(Issue("unreadable", path, f"{source}: {exc}"))
                continue
            record: dict[str, Any] = {
                "path": path,
                "source": source,
                "sha256": _sha256_bytes(data),
                "bytes": len(data),
                "mode": SHIP_MODE,
                "copied_from": "HEAD" if result.final else "working copy",
            }
            if snapshot is not None:
                record["source_head_blob"] = head[1] if head else None
                record["source_clean"] = head is not None
                if not result.final and head is None:
                    result.issues.append(
                        Issue(
                            "uncommitted-source",
                            path,
                            f"{source} differs from the lab's HEAD or is not committed; a final "
                            "build would refuse it",
                            severity="warning",
                        )
                    )
            result.shipped.append(record)
            if pending:
                result.issues.append(
                    Issue(
                        "stale-pending",
                        path,
                        "source now exists: drop its pending note",
                        severity="warning",
                    )
                )
        elif os.path.lexists(src):
            result.issues.append(Issue("missing-source", path, f"{source} is not a regular file"))
        elif pending:
            result.pending.append(
                {
                    "path": path,
                    "source": source,
                    "owner": entry.get("owner", ""),
                    "pending": pending,
                }
            )
            if result.final:
                result.issues.append(Issue("pending-slot", path, f"still pending: {pending}"))
        else:
            result.issues.append(Issue("missing-source", path, f"source {source} does not exist"))


def tree_inventory(tree: Path) -> dict[str, str]:
    """Every regular file under `tree` with its SHA-256; links, other entries and folders that
    cannot be listed as markers, so that nothing in the tree goes unaccounted for."""
    out: dict[str, str] = {}

    def walk_error(exc: OSError) -> None:
        where = Path(exc.filename) if exc.filename else tree
        rel = where.relative_to(tree).as_posix() if where.is_relative_to(tree) else str(where)
        out[rel or "."] = "(unreadable)"

    for dirpath, dirnames, filenames in os.walk(tree, onerror=walk_error, followlinks=False):
        for name in [*dirnames, *filenames]:
            path = Path(dirpath) / name
            rel = path.relative_to(tree).as_posix()
            if _is_link(path):
                out[rel] = "(link)"
            elif path.is_file():
                out[rel] = _sha256(path)
            elif not path.is_dir():
                out[rel] = "(special)"
    return out


# ---------------------------------------------------------------------------------------------
# Python import closure
# ---------------------------------------------------------------------------------------------


@dataclass
class ImportRef:
    module: str  # absolute dotted name, relative imports resolved; "" when it cannot be resolved
    names: tuple[str, ...]  # the names of `from module import a, b`; empty for `import module`
    lineno: int
    context: str  # module, function, guarded, type_checking


def _names_import_error(expr: ast.AST) -> bool:
    names = {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(expr) if isinstance(n, ast.Attribute)}
    return bool(names & {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"})


def _falls_back(handler: ast.ExceptHandler) -> bool:
    """A handler that catches ImportError and carries on. One that raises (`except ImportError:
    raise SystemExit(...)`) leaves the import required, not optional."""
    if handler.type is not None and not _names_import_error(handler.type):
        return False
    return not any(isinstance(stmt, ast.Raise) for stmt in handler.body)


class _ImportCollector(ast.NodeVisitor):
    def __init__(self, package: str | None) -> None:
        self.package = package
        self.refs: list[ImportRef] = []
        self._stack: list[str] = []

    def _context(self) -> str:
        for ctx in ("type_checking", "guarded", "function"):
            if ctx in self._stack:
                return ctx
        return "module"

    def _under(self, ctx: str, nodes: Sequence[ast.AST]) -> None:
        self._stack.append(ctx)
        for node in nodes:
            self.visit(node)
        self._stack.pop()

    def _visit_function(self, node: ast.AST) -> None:
        self._stack.append("function")
        self.generic_visit(node)
        self._stack.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function
    visit_Lambda = _visit_function

    def visit_If(self, node: ast.If) -> None:
        if ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
            self._under("type_checking", node.body)
            for child in node.orelse:
                self.visit(child)
        else:
            self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        if any(_falls_back(h) for h in node.handlers):
            self._under("guarded", node.body)
            for part in (node.handlers, node.orelse, node.finalbody):
                for child in part:
                    self.visit(child)
        else:
            self.generic_visit(node)

    visit_TryStar = visit_Try

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.refs.append(ImportRef(alias.name, (), node.lineno, self._context()))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        names = tuple(a.name for a in node.names)
        if node.level:
            base = self.package.split(".") if self.package else []
            up = node.level - 1
            if not base or up >= len(base):
                self.refs.append(ImportRef("", names, node.lineno, self._context()))
                return
            parts = base[: len(base) - up] + (node.module.split(".") if node.module else [])
            self.refs.append(ImportRef(".".join(parts), names, node.lineno, self._context()))
        elif node.module:
            self.refs.append(ImportRef(node.module, names, node.lineno, self._context()))


def declared_distributions(pyproject: Path) -> tuple[set[str], set[str], dict[str, str]]:
    """(runtime dependencies, those plus the test extra, where every other declared name lives).
    A table of the wrong type counts as empty: the embargo check reports the malformed file."""
    if not pyproject.is_file():
        return set(), set(), {}
    try:
        data = tomllib.loads(_read_limited(pyproject, MAX_PARSE_BYTES).decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError):
        return set(), set(), {}

    def names(reqs: Any) -> set[str]:
        out = set()
        for req in reqs if isinstance(reqs, list) else []:
            m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._\-]*)", str(req))
            if m:
                out.add(_normalize_dist(m.group(1)))
        return out

    def table(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    project = table(data.get("project"))
    runtime = names(project.get("dependencies", []))
    extras = table(project.get("optional-dependencies"))
    groups = table(data.get("dependency-groups"))
    test = runtime | names(extras.get(TEST_EXTRA, [])) | names(groups.get(TEST_EXTRA, []))
    elsewhere: dict[str, str] = {}
    for label, table in (("extra", extras), ("dependency group", groups)):
        for name, reqs in table.items() if isinstance(table, dict) else []:
            for dist in names(reqs):
                elsewhere.setdefault(dist, f"the {name!r} {label}")
    return runtime, test, elsewhere


def _module_index(tree: Path) -> tuple[set[str], set[str]]:
    """Dotted names of every module and package under `src/`."""
    modules: set[str] = set()
    packages: set[str] = set()
    src = tree / "src"
    if not src.is_dir():
        return modules, packages
    for py in src.rglob("*.py"):
        parts = py.relative_to(src).with_suffix("").parts
        if parts[-1] == "__init__":
            packages.add(".".join(parts[:-1]))
            modules.add(".".join(parts[:-1]))
        else:
            modules.add(".".join(parts))
    for d in src.rglob("*"):
        if d.is_dir() and any(d.glob("*.py")):
            dotted = ".".join(d.relative_to(src).parts)
            packages.add(dotted)
            modules.add(dotted)
    return modules, packages


def _lab_has_module(lab_root: Path, dotted: str) -> bool:
    base = lab_root.joinpath("src", *dotted.split("."))
    return base.with_name(base.name + ".py").is_file() or (base.is_dir() and any(base.glob("*.py")))


def check_imports(tree: Path, spec: dict[str, Any], result: BuildResult, lab_root: Path) -> None:
    modules, packages = _module_index(tree)
    runtime, test_deps, elsewhere = declared_distributions(tree / "pyproject.toml")
    optional = {o["module"] for o in spec.get("optional_imports", [])}
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    final = result.final

    def severity(context: str, module: str) -> str | None:
        if context == "type_checking":
            return None
        if context == "module":
            return "error"
        if context == "guarded" or module in optional:
            return "warning"
        return "error" if final else "warning"

    def note(context: str) -> str:
        return {
            "function": " (inside a function: that code path would fail)",
            "guarded": " (guarded by except ImportError)",
        }.get(context, "")

    for py in sorted(tree.rglob("*.py")):
        rel = py.relative_to(tree).as_posix()
        try:
            source = _read_limited(py, MAX_PARSE_BYTES).decode("utf-8")
        except UnicodeDecodeError:
            result.issues.append(Issue("syntax", rel, "not UTF-8 text"))
            continue
        except OSError as exc:
            result.issues.append(Issue("syntax", rel, f"not parsed for its imports: {exc}"))
            continue
        try:
            parsed = ast.parse(source, filename=rel)
        except (SyntaxError, ValueError, RecursionError) as exc:
            result.issues.append(Issue("syntax", rel, f"does not parse: {exc}"))
            continue
        package = None
        if rel.startswith("src/"):
            parts = PurePosixPath(rel).relative_to("src").with_suffix("").parts
            package = ".".join(parts[:-1]) or None
        is_test = (
            rel.startswith("tests/") or py.name.startswith("test_") or py.name == "conftest.py"
        )
        collector = _ImportCollector(package)
        collector.visit(parsed)
        siblings = {p.stem for p in py.parent.glob("*.py")}
        for ref in collector.refs:
            where = f"{rel}:{ref.lineno}"
            if not ref.module:
                result.issues.append(
                    Issue("missing-module", where, "relative import outside a package")
                )
                continue
            top = ref.module.split(".")[0]
            if top == PACKAGE:
                missing = [] if ref.module in modules else [ref.module]
                if not missing and ref.module in packages:
                    # `from package import name`: when `name` is a submodule in the lab, it must
                    # ship too; when it is an attribute of the package, nothing more is needed.
                    missing = [
                        f"{ref.module}.{n}"
                        for n in ref.names
                        if n != "*"
                        and f"{ref.module}.{n}" not in modules
                        and _lab_has_module(lab_root, f"{ref.module}.{n}")
                    ]
                for module in missing:
                    sev = severity(ref.context, module)
                    if sev:
                        result.issues.append(
                            Issue(
                                "missing-module",
                                where,
                                f"imports {module}, which the release does not ship{note(ref.context)}",
                                severity=sev,
                            )
                        )
                continue
            if top in stdlib or top in siblings:
                continue
            dist = _normalize_dist(IMPORT_TO_DIST.get(top, top))
            allowed = test_deps if is_test else runtime
            if dist in allowed:
                continue
            sev = severity(ref.context, top)
            if not sev:
                continue
            where_declared = elsewhere.get(dist)
            detail = (
                f"declared only in {where_declared}, which runtime code may not rely on"
                if where_declared
                else "not declared in pyproject.toml"
            )
            result.issues.append(
                Issue(
                    "undeclared-dependency",
                    where,
                    f"imports {top!r}: {dist!r} is {detail}{note(ref.context)}",
                    severity=sev,
                )
            )


# ---------------------------------------------------------------------------------------------
# Policy: waivers, binary allowlist and release sign-offs
# ---------------------------------------------------------------------------------------------


class PolicyError(ValueError):
    """A malformed policy file."""


def parse_signoffs(raw: Any, source: str) -> list[dict[str, Any]]:
    """The release sign-offs: release questions no automatic check can answer, each one approved
    by tee with the evidence named. ValueError when the file is malformed."""
    entries = raw.get("signoffs") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise PolicyError(f"{source}: 'signoffs' must be a non-empty list")
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        where = f"{source}: sign-off {i}"
        if not isinstance(entry, dict):
            raise PolicyError(f"{where} is not an object")
        unknown = sorted(set(entry) - SIGNOFF_KEYS)
        if unknown:
            raise PolicyError(f"{where} has unknown keys {unknown}")
        for key in ("id", "question", "approved_by"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise PolicyError(f"{where} needs a non-empty string {key!r}")
        for key in ("evidence", "note"):
            if key in entry and not isinstance(entry[key], str):
                raise PolicyError(f"{where}: {key} must be a string")
        if entry["id"] in seen:
            raise PolicyError(f"{where}: id {entry['id']!r} is used twice")
        seen.add(entry["id"])
    return entries


def load_policy(
    spec: dict[str, Any], reader: LabReader, checker: Any, result: BuildResult
) -> dict[str, Any]:
    """The waivers, the binary allowlist and the sign-offs, each parsed from the exact bytes whose
    digest the receipt records."""
    parsers = {
        "waivers": checker.parse_waivers,
        "binary_allowlist": checker.parse_binary_allowlist,
        "signoffs": parse_signoffs,
    }
    policy: dict[str, Any] = {"waivers": [], "binary_allowlist": {}, "signoffs": None}
    records: dict[str, dict[str, str] | None] = {}
    for key, _default in POLICY_FILES:
        rel = spec["_policy"][key]
        records[key] = None
        if rel is None:
            continue
        data = reader.read(rel, f"{key.replace('_', ' ')} file")
        if data is None:
            continue
        try:
            policy[key] = parsers[key](checker._parse_json_bytes(data, rel), rel)
        except ValueError as exc:
            result.issues.append(Issue("bad-policy", rel, str(exc)))
            continue
        records[key] = {"path": rel, "sha256": _sha256_bytes(data)}
    policy["records"] = records
    return policy


def check_signoffs(
    spec: dict[str, Any], signoffs: list[dict[str, Any]] | None, result: BuildResult, checker: Any
) -> None:
    """Each release sign-off needs tee's dated approval and its evidence: open ones are listed
    while scaffolding and are errors with --final."""
    if signoffs is None:
        name = f"{spec['_template_dir']}/{spec.get('signoffs', 'RELEASE_SIGNOFFS.json')}"
        result.issues.append(
            Issue(
                "signoff",
                name,
                "no release sign-offs file: the release questions no check can answer must be "
                "approved there",
                severity="error" if result.final else "warning",
            )
        )
        return
    for entry in signoffs:
        approver = entry["approved_by"].strip()
        pending = approver.lower().startswith("pending")
        approved = not pending and checker.APPROVAL_RE.fullmatch(approver) is not None
        evidence = str(entry.get("evidence") or "").strip()
        if approved and evidence:
            continue
        missing = "an approval that reads '<name>, <YYYY-MM-DD>'" if not approved else "evidence"
        result.open_signoffs.append(
            {"id": entry["id"], "question": entry["question"], "approved_by": approver}
        )
        if result.final:
            result.issues.append(
                Issue("signoff", entry["id"], f"needs {missing}: {entry['question']}")
            )


def code_record(
    path: Path,
    what: str,
    lab_root: Path,
    snapshot: dict[str, Any] | None,
    result: BuildResult,
) -> dict[str, str] | None:
    """The receipt record of the running embargo check or builder. A final build must run the code
    committed at the lab's HEAD (line ends aside, which git converts on Windows); the receipt
    records the committed blob's digest, which the release-day check verifies."""
    rel = _lab_rel(lab_root, path)
    try:
        data = _read_limited(path)
    except OSError as exc:
        result.issues.append(Issue("uncommitted-input", str(path), f"the {what}: {exc}"))
        return None
    if not result.final:
        return {"path": rel or str(path), "sha256": _sha256_bytes(data)}
    head = _committed(snapshot, rel) if rel else None
    blob = None
    if head is not None:
        try:
            blob = _blob_bytes(lab_root, head[1])
        except OSError:
            blob = None
    if blob is None or _lf(blob) != _lf(data):
        result.issues.append(
            Issue(
                "uncommitted-input",
                rel or str(path),
                f"the {what} must be committed unchanged at the lab's HEAD for a final build",
            )
        )
        return None
    return {"path": rel, "sha256": _sha256_bytes(blob)}


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _write_new(path: Path, text: str) -> None:
    """Create `path` with `text`; refuse to overwrite anything or to follow a link."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)


def receipt_path_for(tree: Path) -> Path:
    return tree.with_name(tree.name + ".build_receipt.json")


def inventory_digest(files: Sequence[dict[str, Any]]) -> str:
    """The digest of the sorted `path<TAB>sha256` lines of the shipped files, as the release-day
    check computes it from the receipt."""
    lines = "".join(f"{f['path']}\t{f['sha256']}\n" for f in sorted(files, key=lambda f: f["path"]))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def build(
    out: Path,
    *,
    lab_root: Path = LAB_ROOT,
    list_path: Path | None = None,
    final: bool = False,
    run_embargo: bool = True,
    private_corpus: Sequence[Path] = (),
    summary_md: Path | None = None,
    redact: bool = False,
) -> tuple[BuildResult, Any]:
    if final and not run_embargo:
        raise ValueError("--final always runs the embargo check")
    if final and not private_corpus:
        raise ValueError(
            "--final needs --private-corpus for each private document kept outside the lab "
            "(the research ledger, the research index, the current-state file)"
        )
    # Absolute, so that the receipt names them the same way whatever folder the build runs from.
    private_corpus = [Path(os.path.abspath(p)) for p in private_corpus]
    for extra in private_corpus:
        if not extra.exists():
            raise FileNotFoundError(f"--private-corpus {extra} does not exist")
    lab_root = Path(lab_root).resolve(strict=True)
    if list_path is None:  # the list of the lab being built, not of the lab this script sits in
        list_path = lab_root / TEMPLATE_DIR_NAME / "RELEASE_FILES.json"
    out = Path(os.path.abspath(out))
    if os.path.lexists(out):
        raise FileExistsError(f"{out} already exists; builds never reuse or overwrite a folder")
    if os.path.lexists(receipt_path_for(out)):
        raise FileExistsError(
            f"{receipt_path_for(out)} already exists; receipts are never overwritten"
        )
    checker = load_checker()
    if summary_md is not None:
        problem = checker.report_target_problem(summary_md, out)
        if problem:
            raise ValueError(
                f"--summary-md must be a single regular file outside the release tree: {problem}"
            )

    result = BuildResult(out=str(out), final=final)
    snapshot = lab_snapshot(lab_root)
    if final and snapshot is None:
        result.issues.append(
            Issue("lab-state", str(lab_root), "final builds need the lab's git history")
        )
    reader = LabReader(lab_root, snapshot, final, result)
    spec = load_release_list(list_path, lab_root, result, reader)
    policy: dict[str, Any] = {}
    inputs: dict[str, dict[str, str] | None] = {}
    if spec is not None:
        check_template_coverage(spec, lab_root, result)
        policy = load_policy(spec, reader, checker, result)
        inputs = {
            "release_list": {"path": spec["_list_rel"], "sha256": spec["_list_sha256"]},
            **policy["records"],
            "checker": code_record(CHECKER_PATH, "embargo check", lab_root, snapshot, result),
            "builder": code_record(BUILDER_PATH, "builder", lab_root, snapshot, result),
        }
    if spec is None or result.errors:
        # Fail before anything is written.
        _write_summary(summary_md, result, None, redact, checker, out)
        return result, None

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=out.parent))
    os.chmod(staging, 0o755)  # mkdtemp makes it private; the release tree is meant to be read
    copy_files(spec, staging, result, snapshot, lab_root)
    check_imports(staging, spec, result, lab_root)
    check_signoffs(spec, policy["signoffs"], result, checker)

    report = None
    corpus = None
    if run_embargo:
        # Every lab document that does not ship is private, marked or not; the files that ship
        # and the build's own policy files are left out.
        exclude = [e["_source"] for e in spec["files"]]
        exclude += [rec["path"] for rec in inputs.values() if rec]
        corpus = checker.discover_private_corpus(lab_root, private_corpus, exclude=exclude)
        report = checker.check_tree(
            staging,
            final=final,
            waivers=policy["waivers"],
            binary_allowlist=policy["binary_allowlist"],
            private_corpus=corpus,
            lab_root=lab_root,
            use_git=False,
        )
        report.root = str(out)
        result.embargo_ok = report.ok

    built = {r["path"]: r["sha256"] for r in result.shipped}
    found = tree_inventory(staging)
    for path in sorted(set(found) - set(built)):
        result.issues.append(Issue("inventory", path, "in the tree but not copied by the build"))
    for path in sorted(set(built) - set(found)):
        result.issues.append(Issue("inventory", path, "copied by the build but not in the tree"))
    for path in sorted(set(built) & set(found)):
        if built[path] != found[path]:
            result.issues.append(Issue("inventory", path, "changed after it was copied"))

    if snapshot is not None:
        after = _git(lab_root, "rev-parse", "--verify", "HEAD")
        if after is None or after.strip() != snapshot["commit"]:
            result.issues.append(
                Issue("lab-state", str(lab_root), "the lab's HEAD moved during the build")
            )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = out if result.ok else out.with_name(f"{out.name}.REJECTED-{stamp}")
    if os.path.lexists(dest) or os.path.lexists(receipt_path_for(dest)):
        raise FileExistsError(f"{dest} appeared during the build; the staged tree is {staging}")
    result.tree = str(dest)
    receipt = {
        "schema": checker.RECEIPT_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "mode": "final" if final else "scaffold",
        "ok": result.ok,
        "tree": str(dest),
        "promoted": dest == out,
        "lab": {
            "commit": snapshot["commit"] if snapshot else None,
            "dirty": snapshot["dirty"] if snapshot else None,
        },
        "inputs": inputs,
        "private_corpus": corpus.records if corpus is not None else [],
        "files": result.shipped,
        "inventory_sha256": inventory_digest(result.shipped),
        "pending": result.pending,
        "open_signoffs": result.open_signoffs,
        "issues": [asdict(i) for i in result.issues],
        "embargo_checked": report is not None,
        "embargo": report.to_json() if report is not None else None,
    }
    # The summary and the receipt are written before the tree is moved into place, so that a
    # promoted tree always has its receipt and nothing is written into it afterwards.
    _write_summary(summary_md, result, report, redact, checker, out, staging, dest)
    _write_new(receipt_path_for(dest), json.dumps(receipt, indent=2) + "\n")
    try:
        os.rename(staging, dest)
    except OSError as exc:
        raise OSError(
            f"the receipt {receipt_path_for(dest)} is written, but the tree could not be moved "
            f"from {staging} to {dest}: {exc}"
        ) from exc
    return result, report


def _write_summary(
    summary_md: Path | None,
    result: BuildResult,
    report: Any,
    redact: bool,
    checker: Any,
    *forbidden: Path,
) -> None:
    """Append the Markdown summary: never through a link, into a file with another name, or inside
    the tree being built."""
    if summary_md is None:
        return
    problem = checker.report_target_problem(summary_md, *forbidden)
    if problem:
        raise ValueError(f"--summary-md: {problem}")
    with checker.open_report(Path(summary_md), append=True) as fh:
        fh.write(format_build_markdown(result, redact=redact))
        if report is not None:
            fh.write("\n")
            fh.write(checker.format_summary_markdown(report, redact=redact))


def _redactor(redact: bool) -> Any:
    if not redact:
        return lambda text: text
    return load_checker()._redact_text


def format_build(result: BuildResult, *, redact: bool = False) -> str:
    r = _redactor(redact)
    where = result.tree or "(nothing written)"
    lines = [
        (
            f"Built {len(result.shipped)} files into {r(where)} "
            f"({'final' if result.final else 'scaffold'} mode)."
        )
    ]
    if result.tree and result.tree != result.out:
        lines.append(
            f"The build failed, so the tree was kept at {r(result.tree)}, not {r(result.out)}."
        )
    if result.pending:
        lines.append(f"\nOPEN SLOTS ({len(result.pending)}): listed, not built yet")
        for p in result.pending:
            owner = f" [{p['owner']}]" if p.get("owner") else ""
            lines.append(f"  {r(p['path'])}{r(owner)}: {r(p['pending'])}")
    if result.open_signoffs:
        lines.append(
            f"\nOPEN SIGN-OFFS ({len(result.open_signoffs)}): tee approves each before release"
        )
        lines.extend(f"  {r(o['id'])}: {r(o['question'])}" for o in result.open_signoffs)
    for title, items in (("BUILD ERRORS", result.errors), ("BUILD WARNINGS", result.warnings)):
        if items:
            lines.append(f"\n{title} ({len(items)})")
            lines.extend(f"  [{i.kind}] {r(i.path)}: {r(i.message)}" for i in items)
    return "\n".join(lines) + "\n"


def format_build_markdown(result: BuildResult, *, redact: bool = False) -> str:
    r = _redactor(redact)

    def cell(text: str) -> str:
        return r(text).replace("|", "\\|").replace("\n", " ")

    lines = [
        (
            f"### Submission build: {len(result.shipped)} files shipped, "
            f"{len(result.pending)} open slots, {len(result.open_signoffs)} open sign-offs, "
            f"{len(result.errors)} build errors, {len(result.warnings)} build warnings"
        ),
        "",
    ]
    if result.pending:
        lines += ["| Open slot | Owner | Waiting on |", "|---|---|---|"]
        lines += [
            f"| `{cell(p['path'])}` | {cell(p.get('owner', ''))} | {cell(p['pending'])} |"
            for p in result.pending
        ]
        lines.append("")
    if result.open_signoffs:
        lines += ["| Open sign-off | Question |", "|---|---|"]
        lines += [f"| `{cell(o['id'])}` | {cell(o['question'])} |" for o in result.open_signoffs]
        lines.append("")
    issues = [*result.errors, *result.warnings]
    if issues:
        lines += ["| Severity | Kind | Where | Detail |", "|---|---|---|---|"]
        lines += [
            f"| {i.severity} | {i.kind} | `{cell(i.path)}` | {cell(i.message)} |" for i in issues
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True, help="output folder; must not exist yet")
    ap.add_argument(
        "--list",
        type=Path,
        help=f"release file list (JSON); default: {TEMPLATE_DIR_NAME}/RELEASE_FILES.json in the lab",
    )
    ap.add_argument("--lab-root", type=Path, default=LAB_ROOT, help="lab repository root")
    ap.add_argument("--final", action="store_true", help="release day: open slots are errors")
    ap.add_argument(
        "--no-embargo-check",
        action="store_true",
        help="skip the embargo check (the reproducibility CI job only; refused with --final)",
    )
    ap.add_argument(
        "--private-corpus",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="a private document or folder kept outside the lab (such as the research ledger) "
        "whose text must not ship; repeat for each; at least one with --final",
    )
    ap.add_argument("--summary-md", type=Path, help="append a Markdown summary here")
    ap.add_argument(
        "--redact", action="store_true", help="leave matched text out of the printed report"
    )
    args = ap.parse_args(argv)
    try:
        result, report = build(
            args.out,
            lab_root=args.lab_root,
            list_path=args.list,
            final=args.final,
            run_embargo=not args.no_embargo_check,
            private_corpus=args.private_corpus,
            summary_md=args.summary_md,
            redact=args.redact,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_build(result, redact=args.redact), end="")
    if report is not None:
        print()
        print(load_checker().format_report(report, redact=args.redact), end="")
    if result.tree:
        receipt = receipt_path_for(Path(result.tree))
        print(f"\nReceipt: {receipt}\nReceipt SHA-256: {_sha256(receipt)}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
