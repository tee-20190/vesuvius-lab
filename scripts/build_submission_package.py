#!/usr/bin/env python3
"""Build the public 3D Ink submission tree from an explicit file list, then run the embargo check.

Nothing reaches the public tree unless `vesuvius-3d-ink-submission/RELEASE_FILES.json` lists it.
Each entry names a release path and, optionally, the lab file it comes from (by default the file of
the same name under `vesuvius-3d-ink-submission/`). An entry whose source does not exist yet must say
why under `pending`; it is reported as an open slot, and it is an error with `--final`.

The build fails when:
  - a listed source is missing and not marked pending, or a path is unsafe or listed twice;
  - a file under `vesuvius-3d-ink-submission/` is neither listed nor declared `lab_only`;
  - shipped Python code imports a `vesuvius_lab` module that is not shipped (module-level imports),
    or a third-party package that the release `pyproject.toml` does not declare;
  - `scripts/check_public_release_embargo.py` finds an error in the built tree.
Imports inside functions that point at unshipped modules are warnings: those code paths would fail.

The lab files that carry the private marker form the private corpus, so a line copied from one of
them into the release fails the check. The tree is written fresh (no git history); a JSON receipt with
the SHA-256 of every shipped file and its source goes next to it.

    python scripts/build_submission_package.py --out /tmp/vesuvius-3d-ink-submission
    python scripts/build_submission_package.py --out /tmp/release --final   # release day
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

LAB_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR_NAME = "vesuvius-3d-ink-submission"
DEFAULT_LIST = LAB_ROOT / TEMPLATE_DIR_NAME / "RELEASE_FILES.json"
CHECKER_PATH = Path(__file__).resolve().with_name("check_public_release_embargo.py")
PACKAGE = "vesuvius_lab"
CACHE_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})

# Import names whose distribution name differs from the import name.
IMPORT_TO_DIST = {
    "PIL": "pillow",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "cv2": "opencv-python",
    "google": "protobuf",
}

# Lab files that mention the private marker only to enforce it; they are not private documents.
CORPUS_EXCLUDE = (
    f"{TEMPLATE_DIR_NAME}/",
    "scripts/check_public_release_embargo.py",
    "scripts/build_submission_package.py",
    "tests/test_check_public_release_embargo.py",
    "tests/test_build_submission_package.py",
    ".github/",
)
CORPUS_SUFFIXES = (".md", ".txt", ".jsonl", ".json", ".toml", ".yml", ".yaml")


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
    shipped: list[dict[str, str]] = field(default_factory=list)
    pending: list[dict[str, str]] = field(default_factory=list)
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
        return not self.errors and self.embargo_ok is not False


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_dist(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def load_checker():
    spec = importlib.util.spec_from_file_location("check_public_release_embargo", CHECKER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------------------------
# The release list
# ---------------------------------------------------------------------------------------------


def _safe_rel(path: str) -> bool:
    if not path or "\\" in path or path.startswith("/") or ":" in path:
        return False
    parts = PurePosixPath(path).parts
    return all(p not in ("", ".", "..") for p in parts) and PurePosixPath(path).as_posix() == path


def load_release_list(list_path: Path, lab_root: Path, result: BuildResult) -> dict[str, Any]:
    spec = json.loads(list_path.read_text(encoding="utf-8"))
    template_dir = spec.get("template_dir", TEMPLATE_DIR_NAME)
    entries = spec.get("files", [])
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        path = entry.get("path", "")
        if not _safe_rel(path):
            result.issues.append(Issue("bad-entry", str(path), f"entry {i}: unsafe release path"))
            continue
        if path in seen:
            result.issues.append(Issue("bad-entry", path, "listed twice"))
        seen.add(path)
        source = entry.get("source") or f"{template_dir}/{path}"
        if not _safe_rel(source):
            result.issues.append(Issue("bad-entry", path, f"unsafe source path {source!r}"))
        entry["_source"] = source
    for name in spec.get("lab_only", []):
        if not _safe_rel(name):
            result.issues.append(Issue("bad-entry", str(name), "unsafe lab_only path"))
    spec["_template_dir"] = template_dir
    return spec


def check_template_coverage(spec: dict[str, Any], lab_root: Path, result: BuildResult) -> None:
    """Every file under the template folder must be shipped or declared lab-only."""
    template_dir = spec["_template_dir"]
    root = lab_root / template_dir
    if not root.is_dir():
        result.issues.append(Issue("template", template_dir, "template folder is missing"))
        return
    sources = {e["_source"] for e in spec.get("files", []) if "_source" in e}
    lab_only = {f"{template_dir}/{name}" for name in spec.get("lab_only", [])}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(p in CACHE_DIR_NAMES for p in path.parts):
            continue
        rel = path.relative_to(lab_root).as_posix()
        if rel not in sources and rel not in lab_only:
            result.issues.append(
                Issue(
                    "unlisted-template-file",
                    rel,
                    "not in RELEASE_FILES.json: list it under files or lab_only",
                )
            )


def copy_files(spec: dict[str, Any], lab_root: Path, out: Path, result: BuildResult) -> None:
    for entry in spec.get("files", []):
        if "_source" not in entry or not _safe_rel(entry.get("path", "")):
            continue
        src = lab_root / entry["_source"]
        dest = out / entry["path"]
        pending = entry.get("pending")
        if src.is_file():
            if src.is_symlink():
                result.issues.append(Issue("symlink-source", entry["_source"], "source is a link"))
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            result.shipped.append(
                {"path": entry["path"], "source": entry["_source"], "sha256": _sha256(dest)}
            )
            if pending:
                result.issues.append(
                    Issue(
                        "stale-pending",
                        entry["path"],
                        "source now exists: drop its pending note",
                        severity="warning",
                    )
                )
        elif pending:
            result.pending.append(
                {
                    "path": entry["path"],
                    "source": entry["_source"],
                    "owner": entry.get("owner", ""),
                    "pending": pending,
                }
            )
            if result.final:
                result.issues.append(
                    Issue("pending-slot", entry["path"], f"still pending: {pending}")
                )
        else:
            result.issues.append(
                Issue("missing-source", entry["path"], f"source {entry['_source']} does not exist")
            )


# ---------------------------------------------------------------------------------------------
# Python import closure
# ---------------------------------------------------------------------------------------------


@dataclass
class ImportRef:
    module: str  # top-level name, or "vesuvius_lab.<mod>" for package modules
    lineno: int
    deferred: bool  # inside a function, under TYPE_CHECKING, or guarded by `except ImportError`


class _ImportCollector(ast.NodeVisitor):
    def __init__(self, in_package: bool) -> None:
        self.in_package = in_package
        self.refs: list[ImportRef] = []
        self._deferred = 0

    def _visit_deferred(self, node: ast.AST) -> None:
        self._deferred += 1
        self.generic_visit(node)
        self._deferred -= 1

    visit_FunctionDef = _visit_deferred
    visit_AsyncFunctionDef = _visit_deferred
    visit_Lambda = _visit_deferred

    def visit_If(self, node: ast.If) -> None:
        test = ast.unparse(node.test)
        if test in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
            self._deferred += 1
            for child in node.body:
                self.visit(child)
            self._deferred -= 1
            for child in node.orelse:
                self.visit(child)
        else:
            self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        guards_import = any(
            h.type is not None
            and any(
                name in ast.unparse(h.type)
                for name in ("ImportError", "ModuleNotFoundError", "Exception")
            )
            for h in node.handlers
        )
        if guards_import:
            self._deferred += 1
            for child in node.body:
                self.visit(child)
            self._deferred -= 1
            for part in (node.handlers, node.orelse, node.finalbody):
                for child in part:
                    self.visit(child)
        else:
            self.generic_visit(node)

    visit_TryStar = visit_Try

    def _add(self, module: str, node: ast.AST) -> None:
        self.refs.append(ImportRef(module, getattr(node, "lineno", 0), self._deferred > 0))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            parts = alias.name.split(".")
            if parts[0] == PACKAGE and len(parts) > 1:
                self._add(f"{PACKAGE}.{parts[1]}", node)
            else:
                self._add(parts[0], node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            if not self.in_package:
                return
            if node.module:
                self._add(f"{PACKAGE}.{node.module.split('.')[0]}", node)
            else:
                for alias in node.names:
                    self._add(f"{PACKAGE}.{alias.name}", node)
            return
        if not node.module:
            return
        parts = node.module.split(".")
        if parts[0] == PACKAGE:
            if len(parts) > 1:
                self._add(f"{PACKAGE}.{parts[1]}", node)
            else:
                for alias in node.names:
                    self._add(f"{PACKAGE}.{alias.name}", node)
        else:
            self._add(parts[0], node)


def declared_distributions(pyproject: Path) -> set[str]:
    if not pyproject.is_file():
        return set()
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data.get("project", {})
    reqs = list(project.get("dependencies", []))
    for extra in (project.get("optional-dependencies") or {}).values():
        reqs.extend(extra)
    for group in (data.get("dependency-groups") or {}).values():
        reqs.extend(r for r in group if isinstance(r, str))
    names = set()
    for req in reqs:
        m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._\-]*)", str(req))
        if m:
            names.add(_normalize_dist(m.group(1)))
    return names


def check_imports(out: Path, result: BuildResult) -> None:
    pkg_dir = out / "src" / PACKAGE
    shipped_modules = {p.stem for p in pkg_dir.glob("*.py")} if pkg_dir.is_dir() else set()
    shipped_modules |= (
        {p.name for p in pkg_dir.iterdir() if p.is_dir()} if pkg_dir.is_dir() else set()
    )
    declared = declared_distributions(out / "pyproject.toml")
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for py in sorted(out.rglob("*.py")):
        rel = py.relative_to(out).as_posix()
        in_package = rel.startswith(f"src/{PACKAGE}/")
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            result.issues.append(Issue("syntax", rel, f"does not parse: {exc}"))
            continue
        collector = _ImportCollector(in_package)
        collector.visit(tree)
        siblings = {p.stem for p in py.parent.glob("*.py")}
        for ref in collector.refs:
            where = f"{rel}:{ref.lineno}"
            if ref.module.startswith(f"{PACKAGE}."):
                name = ref.module.split(".", 1)[1]
                if name not in shipped_modules:
                    result.issues.append(
                        Issue(
                            "missing-module",
                            where,
                            f"imports {ref.module}, which the release does not ship"
                            + (
                                " (inside a function: that code path would fail)"
                                if ref.deferred
                                else ""
                            ),
                            severity="warning" if ref.deferred else "error",
                        )
                    )
                continue
            top = ref.module
            if top in stdlib or top == PACKAGE or top in siblings:
                continue
            dist = _normalize_dist(IMPORT_TO_DIST.get(top, top))
            if dist not in declared:
                result.issues.append(
                    Issue(
                        "undeclared-dependency",
                        where,
                        f"imports {top!r} but pyproject.toml does not declare {dist!r}",
                        severity="warning" if ref.deferred else "error",
                    )
                )


# ---------------------------------------------------------------------------------------------
# Private corpus, receipt, main
# ---------------------------------------------------------------------------------------------


def private_corpus_files(lab_root: Path, marker_re: re.Pattern[str]) -> list[Path]:
    """Lab files (git-tracked when possible) that carry the private-document marker."""
    try:
        out = subprocess.run(
            ["git", "--no-optional-locks", "ls-files", "-z"],
            cwd=str(lab_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        tracked = [p for p in out.stdout.split("\0") if p] if out.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        tracked = []
    candidates = tracked or [
        p.relative_to(lab_root).as_posix()
        for p in lab_root.rglob("*")
        if p.is_file() and ".git" not in p.parts
    ]
    files = []
    for rel in sorted(candidates):
        if rel.startswith(CORPUS_EXCLUDE) or not rel.endswith(CORPUS_SUFFIXES):
            continue
        path = lab_root / rel
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if marker_re.search(text):
            files.append(path)
    return files


def _git_state(lab_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", "--no-optional-locks", *args],
                cwd=str(lab_root),
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def build(
    out: Path,
    *,
    lab_root: Path = LAB_ROOT,
    list_path: Path = DEFAULT_LIST,
    final: bool = False,
    run_embargo: bool = True,
    summary_md: Path | None = None,
) -> tuple[BuildResult, Any]:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; builds never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    result = BuildResult(out=str(out), final=final)
    spec = load_release_list(list_path, lab_root, result)
    check_template_coverage(spec, lab_root, result)
    copy_files(spec, lab_root, out, result)
    check_imports(out, result)

    report = None
    if run_embargo:
        checker = load_checker()
        template_dir = lab_root / spec["_template_dir"]
        waivers_path = template_dir / spec.get("waivers", "EMBARGO_WAIVERS.json")
        allow_path = template_dir / spec.get("binary_allowlist", "BINARY_ALLOWLIST.json")
        report = checker.check_tree(
            out,
            final=final,
            waivers=checker.load_waivers(waivers_path if waivers_path.is_file() else None),
            binary_allowlist=checker.load_binary_allowlist(
                allow_path if allow_path.is_file() else None
            ),
            private_corpus=checker.load_private_corpus(
                private_corpus_files(lab_root, checker.MARKER_RE)
            ),
            use_git=False,
        )
        result.embargo_ok = report.ok
        if summary_md is not None:
            with Path(summary_md).open("a", encoding="utf-8") as fh:
                fh.write(format_build_markdown(result))
                fh.write("\n")
                fh.write(checker.format_summary_markdown(report))

    receipt = {
        "schema": "vesuvius_submission_build_receipt/v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "mode": "final" if final else "scaffold",
        "lab": _git_state(lab_root),
        "release_list": {
            "path": list_path.relative_to(lab_root).as_posix()
            if list_path.is_relative_to(lab_root)
            else str(list_path),
            "sha256": _sha256(list_path),
        },
        "files": result.shipped,
        "pending": result.pending,
        "issues": [asdict(i) for i in result.issues],
        "embargo": report.to_json() if report is not None else None,
        "ok": result.ok,
    }
    receipt_path = out.with_name(out.name + ".build_receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return result, report


def format_build(result: BuildResult) -> str:
    lines = [
        (
            f"Built {len(result.shipped)} files into {result.out} "
            f"({'final' if result.final else 'scaffold'} mode)."
        )
    ]
    if result.pending:
        lines.append(f"\nOPEN SLOTS ({len(result.pending)}): listed, not built yet")
        for p in result.pending:
            owner = f" [{p['owner']}]" if p.get("owner") else ""
            lines.append(f"  {p['path']}{owner}: {p['pending']}")
    for title, items in (("BUILD ERRORS", result.errors), ("BUILD WARNINGS", result.warnings)):
        if items:
            lines.append(f"\n{title} ({len(items)})")
            lines.extend(f"  [{i.kind}] {i.path}: {i.message}" for i in items)
    return "\n".join(lines) + "\n"


def format_build_markdown(result: BuildResult) -> str:
    lines = [
        (
            f"### Submission build: {len(result.shipped)} files shipped, "
            f"{len(result.pending)} open slots, {len(result.errors)} build errors, "
            f"{len(result.warnings)} build warnings"
        ),
        "",
    ]
    if result.pending:
        lines += ["| Open slot | Owner | Waiting on |", "|---|---|---|"]
        lines += [
            f"| `{p['path']}` | {p.get('owner', '')} | {p['pending']} |" for p in result.pending
        ]
        lines.append("")
    issues = [*result.errors, *result.warnings]
    if issues:
        lines += ["| Severity | Kind | Where | Detail |", "|---|---|---|---|"]
        lines += [f"| {i.severity} | {i.kind} | `{i.path}` | {i.message} |" for i in issues]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    ap.add_argument("--list", type=Path, default=DEFAULT_LIST, help="release file list (JSON)")
    ap.add_argument("--lab-root", type=Path, default=LAB_ROOT, help="lab repository root")
    ap.add_argument("--final", action="store_true", help="release day: open slots are errors")
    ap.add_argument(
        "--no-embargo-check",
        action="store_true",
        help="skip the embargo check (the reproducibility CI job only; never for a release)",
    )
    ap.add_argument("--summary-md", type=Path, help="append a Markdown summary here")
    args = ap.parse_args(argv)
    try:
        result, report = build(
            args.out,
            lab_root=args.lab_root.resolve(),
            list_path=args.list.resolve(),
            final=args.final,
            run_embargo=not args.no_embargo_check,
            summary_md=args.summary_md,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_build(result), end="")
    if report is not None:
        print()
        print(load_checker().format_report(report), end="")
    print(f"\nReceipt: {args.out.with_name(args.out.name + '.build_receipt.json')}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
