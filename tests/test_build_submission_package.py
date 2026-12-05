"""Tests for scripts/build_submission_package.py: the public tree is built from an explicit list."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_submission_package.py"
_spec = importlib.util.spec_from_file_location("build_submission_package", SCRIPT)
bsp = importlib.util.module_from_spec(_spec)
sys.modules.setdefault(_spec.name, bsp)
_spec.loader.exec_module(bsp)

MARKER = bsp.load_checker().MARKER
TEMPLATE = "vesuvius-3d-ink-submission"
MIT = (
    "MIT License\n\nCopyright (c) 2026 test\n\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
)
PYPROJECT = """[build-system]
requires = ["hatchling==1.33.0"]
build-backend = "hatchling.build"

[project]
name = "demo"
version = "0.1.0"
dependencies = ["numpy==2.5.5"]

[project.optional-dependencies]
test = ["pytest==9.2.0"]
"""


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def mini_lab(tmp_path: Path, extra_files: list[dict] | None = None) -> Path:
    """A small lab repository: a template folder, a package and a release list."""
    lab = tmp_path / "lab"
    write(lab, f"{TEMPLATE}/README.md", "# Demo release\n")
    write(lab, f"{TEMPLATE}/LICENSE", MIT)
    write(lab, f"{TEMPLATE}/pyproject.toml", PYPROJECT)
    write(lab, f"{TEMPLATE}/RUNBOOK.md", f"Scope: {MARKER}\n")
    write(lab, "src/vesuvius_lab/__init__.py", '"""Package."""\n')
    write(lab, "src/vesuvius_lab/model.py", "import numpy as np\n\nfrom . import util\n")
    write(lab, "src/vesuvius_lab/util.py", "import json\n")
    write(lab, "src/vesuvius_lab/lab_only_tool.py", "import secrets\n")
    files = [
        {"path": "README.md"},
        {"path": "LICENSE"},
        {"path": "pyproject.toml"},
        {"path": "src/vesuvius_lab/__init__.py", "source": "src/vesuvius_lab/__init__.py"},
        {"path": "src/vesuvius_lab/model.py", "source": "src/vesuvius_lab/model.py"},
        {"path": "src/vesuvius_lab/util.py", "source": "src/vesuvius_lab/util.py"},
        {"path": "scripts/infer.py", "source": "scripts/infer.py", "pending": "inference CLI"},
        *(extra_files or []),
    ]
    spec = {
        "scope": MARKER,
        "template_dir": TEMPLATE,
        "lab_only": ["RELEASE_FILES.json", "RUNBOOK.md"],
        "files": files,
    }
    write(lab, f"{TEMPLATE}/RELEASE_FILES.json", json.dumps(spec, indent=2))
    return lab


def run_build(tmp_path: Path, lab: Path, **kwargs):
    out = tmp_path / "out" / "release"
    result, report = bsp.build(
        out,
        lab_root=lab,
        list_path=lab / TEMPLATE / "RELEASE_FILES.json",
        **kwargs,
    )
    return out, result, report


def kinds(result) -> set[str]:
    return {i.kind for i in result.errors}


def test_only_listed_files_ship_and_open_slots_are_reported(tmp_path):
    lab = mini_lab(tmp_path)
    out, result, report = run_build(tmp_path, lab)
    shipped = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert shipped == [
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "src/vesuvius_lab/__init__.py",
        "src/vesuvius_lab/model.py",
        "src/vesuvius_lab/util.py",
    ]
    assert [p["path"] for p in result.pending] == ["scripts/infer.py"]
    assert result.ok and report is not None and report.ok
    receipt = json.loads((out.parent / "release.build_receipt.json").read_text())
    assert receipt["ok"] is True
    assert {f["path"] for f in receipt["files"]} == set(shipped)
    assert all(len(f["sha256"]) == 64 for f in receipt["files"])


def test_final_mode_turns_open_slots_into_errors(tmp_path):
    lab = mini_lab(tmp_path)
    _, result, _ = run_build(tmp_path, lab, final=True, run_embargo=False)
    assert "pending-slot" in kinds(result)
    assert not result.ok


def test_a_new_template_file_must_be_listed(tmp_path):
    lab = mini_lab(tmp_path)
    write(lab, f"{TEMPLATE}/notes.md", "draft\n")
    _, result, _ = run_build(tmp_path, lab, run_embargo=False)
    assert [i.path for i in result.errors] == [f"{TEMPLATE}/notes.md"]
    assert kinds(result) == {"unlisted-template-file"}


def test_a_missing_source_must_be_marked_pending(tmp_path):
    lab = mini_lab(tmp_path, [{"path": "configs/x.json", "source": "configs/x.json"}])
    _, result, _ = run_build(tmp_path, lab, run_embargo=False)
    assert kinds(result) == {"missing-source"}


@pytest.mark.parametrize("bad", ["../escape.py", "/abs/path.py", "a\\b.py", "a/./b.py", ""])
def test_unsafe_release_paths_are_refused(tmp_path, bad):
    lab = mini_lab(tmp_path, [{"path": bad, "source": "src/vesuvius_lab/util.py"}])
    _, result, _ = run_build(tmp_path, lab, run_embargo=False)
    assert "bad-entry" in kinds(result)


def test_a_module_level_import_of_an_unshipped_module_fails(tmp_path):
    lab = mini_lab(tmp_path)
    write(lab, "src/vesuvius_lab/model.py", "from vesuvius_lab import lab_only_tool\n")
    _, result, _ = run_build(tmp_path, lab, run_embargo=False)
    assert kinds(result) == {"missing-module"}
    assert "lab_only_tool" in result.errors[0].message


def test_a_deferred_import_of_an_unshipped_module_is_a_warning(tmp_path):
    lab = mini_lab(tmp_path)
    code = (
        "from typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n    from vesuvius_lab import lab_only_tool\n\n"
        "def f():\n    from . import lab_only_tool\n    return lab_only_tool\n"
    )
    write(lab, "src/vesuvius_lab/model.py", code)
    _, result, _ = run_build(tmp_path, lab, run_embargo=False)
    assert result.ok
    assert [i.kind for i in result.warnings] == ["missing-module", "missing-module"]


def test_third_party_imports_must_be_declared(tmp_path):
    lab = mini_lab(tmp_path)
    code = (
        "import numpy\nimport pytest\nfrom PIL import Image\n\n"
        "try:\n    import torch\nexcept ImportError:\n    torch = None\n"
    )
    write(lab, "src/vesuvius_lab/model.py", code)
    _, result, _ = run_build(tmp_path, lab, run_embargo=False)
    assert [(i.kind, i.severity) for i in result.issues] == [
        ("undeclared-dependency", "error"),  # PIL -> pillow
        ("undeclared-dependency", "warning"),  # optional torch
    ]
    assert "'pillow'" in result.errors[0].message


def test_a_lab_only_file_listed_by_mistake_fails_the_embargo_check(tmp_path):
    lab = mini_lab(tmp_path, [{"path": "RUNBOOK.md"}])
    _, result, report = run_build(tmp_path, lab)
    assert not result.ok and report is not None
    assert "private-marker" in {f.rule for f in report.errors}


def test_lines_from_marked_lab_documents_may_not_ship(tmp_path):
    lab = mini_lab(tmp_path)
    line = "Our private plan: hold the paired-face student back until the January release."
    write(lab, "docs/STRATEGY.md", f"Scope: {MARKER}\n\n{line}\n")
    write(lab, f"{TEMPLATE}/README.md", f"# Demo release\n\n{line}\n")
    _, result, report = run_build(tmp_path, lab)
    assert not result.ok
    assert [(f.rule, f.path) for f in report.errors] == [("private-copy", "README.md")]


def test_the_output_folder_must_be_new_or_empty(tmp_path):
    lab = mini_lab(tmp_path)
    write(tmp_path, "out/release/stale.txt", "old build\n")
    with pytest.raises(FileExistsError):
        run_build(tmp_path, lab)


def test_the_real_release_list_builds_in_scaffold_mode(tmp_path):
    out = tmp_path / "vesuvius-3d-ink-submission"
    result, report = bsp.build(out)
    assert not result.errors, bsp.format_build(result)
    assert report is not None and report.ok, bsp.load_checker().format_report(report)
    shipped = {f["path"] for f in result.shipped}
    for lab_only in ("RELEASE_FILES.json", "EMBARGO_WAIVERS.json", "RELEASE_RUNBOOK.md"):
        assert lab_only not in shipped
    assert "docs/WRITEUP.md" in shipped and "LICENSE" in shipped
    assert not any(p.startswith(("docs/submission_writeup", "research/")) for p in shipped)
