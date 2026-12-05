"""Tests for scripts/build_submission_package.py: the public tree is built from an explicit list.

The build must fail closed: an invalid list writes nothing, a failing tree is never promoted to
--out, receipts are never overwritten, and a final build ships only committed bytes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_check_public_release_embargo import MARKER, _git, _png, emb, release_files, write

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_submission_package.py"
_spec = importlib.util.spec_from_file_location("build_submission_package", SCRIPT)
bsp = importlib.util.module_from_spec(_spec)
sys.modules.setdefault(_spec.name, bsp)
_spec.loader.exec_module(bsp)

TEMPLATE = "vesuvius-3d-ink-submission"
LIST = f"{TEMPLATE}/RELEASE_FILES.json"
PACKAGE = {
    "src/vesuvius_lab/__init__.py": 'VERSION = "1"\n',
    "src/vesuvius_lab/model.py": "import numpy as np\n\nfrom . import util\n",
    "src/vesuvius_lab/util.py": "import json\n",
}
PENDING = {"path": "scripts/infer.py", "source": "scripts/infer.py", "pending": "inference CLI"}
SIGNOFF = {
    "id": "training-data",
    "question": "Is every training source open-licensed and eligible for the prize?",
    "approved_by": "tee, 2026-12-05",
    "evidence": "the organizers' written answer of 2026-12-01",
}
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_list(lab: Path, **spec) -> Path:
    base = {
        "scope": MARKER,
        "template_dir": TEMPLATE,
        "lab_only": ["RELEASE_FILES.json", "RUNBOOK.md"],
        "files": [{"path": rel} for rel in release_files()]
        + [{"path": rel, "source": rel} for rel in PACKAGE],
    }
    base.update(spec)
    return write(lab, LIST, json.dumps(base, indent=2) + "\n")


def write_signoffs(lab: Path, *entries: dict) -> Path:
    body = {"scope": MARKER, "signoffs": list(entries)}
    return write(lab, f"{TEMPLATE}/RELEASE_SIGNOFFS.json", json.dumps(body, indent=2) + "\n")


def mini_lab(tmp_path: Path, *, files: list | None = None, extra: list | None = None) -> Path:
    """A small lab: a template folder holding a complete release, a package, a release list."""
    lab = tmp_path / "lab"
    for rel, text in release_files().items():
        write(lab, f"{TEMPLATE}/{rel}", text)
    write(lab, f"{TEMPLATE}/RUNBOOK.md", f"Scope: {MARKER}\n\nRelease day happens in January.\n")
    write_signoffs(lab, SIGNOFF)
    for rel, text in PACKAGE.items():
        write(lab, rel, text)
    write(lab, "src/vesuvius_lab/lab_only_tool.py", "import secrets\n")
    spec = {}
    if files is not None:
        spec["files"] = files
    write_list(lab, **spec)
    if extra:
        data = json.loads((lab / LIST).read_text())
        data["files"] += extra
        write(lab, LIST, json.dumps(data, indent=2) + "\n")
    return lab


def commit_lab(lab: Path, monkeypatch, *, crlf: bool = False) -> Path:
    """Make the lab a git repository with everything committed, its own copy of the builder and
    checker included: a final build insists that its own inputs are committed."""
    (lab / "scripts").mkdir(exist_ok=True)
    for script in (bsp.CHECKER_PATH, bsp.BUILDER_PATH):
        shutil.copy2(script, lab / "scripts" / script.name)
    monkeypatch.setattr(bsp, "CHECKER_PATH", lab / "scripts" / bsp.CHECKER_PATH.name)
    monkeypatch.setattr(bsp, "BUILDER_PATH", lab / "scripts" / bsp.BUILDER_PATH.name)
    if crlf:
        write(lab, ".gitattributes", "*.md text eol=crlf\n")
    _git(lab, "init", "-q")
    _git(lab, "add", ".")
    _git(lab, "commit", "-q", "-m", "lab")
    if crlf:  # check the files out again, so that the working copies carry CRLF line ends
        _git(lab, "rm", "-q", "-r", "--cached", ".")
        _git(lab, "reset", "-q", "--hard")
    return lab


def ledger(tmp_path: Path) -> Path:
    record = {"scope": MARKER, "summary": "A private ledger entry nobody may publish."}
    return write(tmp_path, "outputs/RESEARCH_LEDGER.jsonl", json.dumps(record) + "\n")


def run_build(tmp_path: Path, lab: Path, **kwargs):
    out = tmp_path / "out" / "release"
    result, report = bsp.build(out, lab_root=lab, list_path=lab / LIST, **kwargs)
    return out, result, report


def kinds(result) -> set[str]:
    return {i.kind for i in result.errors}


def issues(result, severity: str = "error") -> set[tuple[str, str]]:
    return {(i.kind, i.path) for i in result.issues if i.severity == severity}


def files_in(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def nothing_written(tmp_path: Path) -> bool:
    out_dir = tmp_path / "out"
    return not out_dir.exists() or not any(out_dir.iterdir())


# --- a good build --------------------------------------------------------------------------------


def test_only_listed_files_ship_and_the_receipt_matches_the_tree(tmp_path):
    lab = mini_lab(tmp_path, extra=[PENDING])
    out, result, report = run_build(tmp_path, lab)
    assert result.ok and report.ok, bsp.format_build(result)
    assert files_in(out) == set(release_files()) | set(PACKAGE)
    assert [p["path"] for p in result.pending] == ["scripts/infer.py"]
    assert not list(out.parent.glob(".release.staging-*"))

    receipt = json.loads(bsp.receipt_path_for(out).read_text())
    assert receipt["schema"] == "vesuvius_submission_build_receipt/v3"
    assert receipt["ok"] is True and receipt["promoted"] is True and receipt["mode"] == "scaffold"
    assert {f["path"]: f["sha256"] for f in receipt["files"]} == {
        rel: sha(out / rel) for rel in files_in(out)
    }
    assert {f["mode"] for f in receipt["files"]} == {"100644"}
    signoffs = lab / TEMPLATE / "RELEASE_SIGNOFFS.json"
    assert receipt["inputs"]["signoffs"] == {
        "path": signoffs.relative_to(lab).as_posix(),
        "sha256": sha(signoffs),
    }
    assert receipt["inputs"]["waivers"] is None and receipt["inputs"]["binary_allowlist"] is None
    lines = "".join(f"{rel}\t{sha(out / rel)}\n" for rel in sorted(files_in(out)))
    assert receipt["inventory_sha256"] == hashlib.sha256(lines.encode()).hexdigest()
    assert receipt["inputs"]["release_list"] == {"path": LIST, "sha256": sha(lab / LIST)}
    assert receipt["inputs"]["checker"]["sha256"] == sha(bsp.CHECKER_PATH)
    assert receipt["inputs"]["builder"]["sha256"] == sha(bsp.BUILDER_PATH)
    assert receipt["embargo_checked"] is True and receipt["embargo"]["ok"] is True
    assert set(receipt["embargo"]["inventory"]) == files_in(out)


def test_the_command_line_builds_and_prints_the_receipt(tmp_path, capsys):
    lab = mini_lab(tmp_path)
    out = tmp_path / "cli" / "release"
    argv = ["--out", str(out), "--lab-root", str(lab), "--list", str(lab / LIST)]
    assert bsp.main(argv) == 0
    assert "Receipt:" in capsys.readouterr().out
    assert bsp.main(argv) == 2  # the folder exists now: never reused
    assert "already exists" in capsys.readouterr().err


# --- failing builds are never promoted -----------------------------------------------------------


def test_a_failing_tree_is_kept_aside_and_never_promoted(tmp_path, capsys):
    lab = mini_lab(tmp_path)
    write(lab, f"{TEMPLATE}/docs/WRITEUP.md", "# Method\n\nSee D:/vesuvius_data/outputs.\n")
    write(lab, f"{TEMPLATE}/README.md", "# Demo\n\nthe token is " + "AK" + "IA" + "A" * 16 + "\n")
    out, result, report = run_build(tmp_path, lab)
    assert not result.ok and report.errors
    assert not out.exists()
    rejected = Path(result.tree)
    assert rejected.name.startswith("release.REJECTED-") and rejected.is_dir()
    receipt = json.loads(bsp.receipt_path_for(rejected).read_text())
    assert receipt["ok"] is False and receipt["promoted"] is False
    argv = ["--out", str(tmp_path / "x" / "r"), "--lab-root", str(lab), "--list", str(lab / LIST)]
    assert bsp.main(argv) == 1


def test_final_mode_refuses_to_skip_the_embargo_check_or_the_private_documents(tmp_path, capsys):
    lab = mini_lab(tmp_path)
    corpus = [ledger(tmp_path)]
    with pytest.raises(ValueError, match="embargo"):
        run_build(tmp_path, lab, final=True, run_embargo=False, private_corpus=corpus)
    with pytest.raises(ValueError, match="private-corpus"):
        run_build(tmp_path, lab, final=True)
    with pytest.raises(FileNotFoundError):
        run_build(tmp_path, lab, final=True, private_corpus=[tmp_path / "missing.jsonl"])
    argv = ["--out", str(tmp_path / "o"), "--lab-root", str(lab), "--list", str(lab / LIST)]
    assert bsp.main([*argv, "--final", "--no-embargo-check", "--private-corpus", str(corpus[0])])
    assert "embargo" in capsys.readouterr().err
    assert nothing_written(tmp_path) and not (tmp_path / "o").exists()


def test_final_mode_needs_the_lab_history(tmp_path):
    lab = mini_lab(tmp_path)  # not a git repository
    _out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert "lab-state" in kinds(result) and nothing_written(tmp_path)


# --- the release list is validated before anything is written ------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "../escape.md",
        "/abs.md",
        "a\\b.md",
        "C:/x.md",
        "a/./b.md",
        "a//b.md",
        "docs/",
        "",
        5,
        "a|b.md",
        "con.txt",
        "docs/aux.md",
        "docs/notes.",
        ".git/config",
        "sub/.git/HEAD",
        "venv/x.py",
        "x.egg-info/PKG-INFO",
        "src/__pycache__/m.cpython-312.pyc",
        "node_modules/a.js",
    ],
)
def test_unsafe_release_paths_are_refused_and_nothing_is_written(tmp_path, path):
    lab = mini_lab(tmp_path, extra=[{"path": path, "source": "src/vesuvius_lab/util.py"}])
    _out, result, report = run_build(tmp_path, lab)
    assert "bad-entry" in kinds(result) and report is None
    assert nothing_written(tmp_path)


def test_unsafe_sources_are_refused_and_never_copied(tmp_path):
    outside = write(tmp_path, "outside.txt", "outside the lab\n")
    elsewhere = write(tmp_path, "elsewhere/secret.txt", "behind a linked folder\n").parent
    lab = mini_lab(tmp_path)
    try:
        (lab / "linked").symlink_to(elsewhere, target_is_directory=True)
        (lab / "src" / "vesuvius_lab" / "leaf.py").symlink_to(outside)
    except OSError:
        pytest.skip("symbolic links are not available here")
    entries = [
        {"path": "a.txt", "source": "../outside.txt"},
        {"path": "b.txt", "source": str(outside)},
        {"path": "c.txt", "source": ".git/config"},
        {"path": "d.txt", "source": "linked/secret.txt"},
        {"path": "e.py", "source": "src/vesuvius_lab/leaf.py"},
        {"path": "f.md", "source": f"{TEMPLATE}/RUNBOOK.md"},
        {"path": "g.md", "source": ""},
    ]
    write_list(lab, files=json.loads((lab / LIST).read_text())["files"] + entries)
    _out, result, _report = run_build(tmp_path, lab)
    assert {path for kind, path in issues(result) if kind == "bad-entry"} == {
        "a.txt",
        "b.txt",
        "c.txt",
        "d.txt",
        "e.py",
        "f.md",
        "g.md",
    }
    assert nothing_written(tmp_path)


@pytest.mark.parametrize(
    ("first", "second", "why"),
    [
        ("docs/Note.md", "docs/note.md", "collides"),
        ("README.md", "README.md", "listed twice"),
        ("docs", "docs/x.md", "as its folder"),
    ],
)
def test_paths_that_collide_on_some_file_system_are_refused(tmp_path, first, second, why):
    source = "src/vesuvius_lab/util.py"
    extra = [{"path": first, "source": source}, {"path": second, "source": source}]
    if first == "README.md":
        extra = extra[1:]
    _out, result, _ = run_build(tmp_path, mini_lab(tmp_path, extra=extra))
    assert any(i.kind == "bad-entry" and why in i.message for i in result.errors)
    assert nothing_written(tmp_path)


@pytest.mark.parametrize(
    "spec",
    [
        {"template_dir": "../elsewhere"},
        {"template_dir": 7},
        {"waivers": "../w.json"},
        {"binary_allowlist": "/etc/allow.json"},
        {"files": "README.md"},
        {"files": ["README.md"]},
        {"files": [{"path": "README.md", "sauce": "x"}]},
        {"files": [{"path": "README.md", "source": 3}]},
        {"optional_imports": ["torch"]},
        {"lab_only": "RUNBOOK.md"},
        {"surprise": True},
    ],
)
def test_malformed_lists_are_reported_not_raised(tmp_path, spec):
    lab = mini_lab(tmp_path)
    write_list(lab, **spec)
    _out, result, report = run_build(tmp_path, lab)
    assert "bad-entry" in kinds(result) and report is None
    assert nothing_written(tmp_path)


def test_a_list_that_is_not_json_or_not_in_the_lab_is_refused(tmp_path):
    lab = mini_lab(tmp_path)
    write(lab, LIST, "{not json")
    assert "bad-entry" in kinds(run_build(tmp_path, lab)[1])
    outside = write(tmp_path, "list.json", (lab / LIST).read_text())
    result, _ = bsp.build(tmp_path / "out" / "r", lab_root=lab, list_path=outside)
    assert "bad-entry" in kinds(result) and nothing_written(tmp_path)


def test_policy_files_behind_a_link_are_refused(tmp_path):
    lab = mini_lab(tmp_path)
    real = write(tmp_path, "w.json", '{"waivers": []}')
    try:
        (lab / TEMPLATE / "EMBARGO_WAIVERS.json").symlink_to(real)
    except OSError:
        pytest.skip("symbolic links are not available here")
    _out, result, _ = run_build(tmp_path, lab)
    assert "bad-entry" in kinds(result) and nothing_written(tmp_path)


def test_every_template_file_must_be_listed_or_lab_only(tmp_path):
    lab = mini_lab(tmp_path)
    write(lab, f"{TEMPLATE}/docs/new_figure_notes.md", "new\n")
    _out, result, _ = run_build(tmp_path, lab)
    assert ("unlisted-template-file", f"{TEMPLATE}/docs/new_figure_notes.md") in issues(result)
    assert nothing_written(tmp_path)


def test_a_link_inside_the_template_folder_is_refused(tmp_path):
    lab = mini_lab(tmp_path)
    try:
        (lab / TEMPLATE / "docs" / "linked").symlink_to(lab / "src", target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not available here")
    _out, result, _ = run_build(tmp_path, lab)
    assert ("link-in-template", f"{TEMPLATE}/docs/linked") in issues(result)
    assert nothing_written(tmp_path)


def test_a_missing_lab_only_file_is_a_warning(tmp_path):
    lab = mini_lab(tmp_path)
    write_list(lab, lab_only=["RELEASE_FILES.json", "RUNBOOK.md", "GONE.md"])
    _out, result, _ = run_build(tmp_path, lab)
    assert result.ok and ("lab-only", f"{TEMPLATE}/GONE.md") in issues(result, "warning")


# --- the output folder and the receipt -----------------------------------------------------------


def test_the_output_folder_must_not_exist_even_empty_or_as_a_link(tmp_path):
    lab = mini_lab(tmp_path)
    out = tmp_path / "out" / "release"
    out.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        bsp.build(out, lab_root=lab, list_path=lab / LIST)
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "out" / "linked"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not available here")
    with pytest.raises(FileExistsError):
        bsp.build(link, lab_root=lab, list_path=lab / LIST)
    assert not any(target.iterdir())


def test_an_existing_receipt_is_never_overwritten(tmp_path):
    lab = mini_lab(tmp_path)
    out = tmp_path / "out" / "release"
    receipt = write(tmp_path, "out/release.build_receipt.json", "keep me\n")
    with pytest.raises(FileExistsError):
        bsp.build(out, lab_root=lab, list_path=lab / LIST)
    assert receipt.read_text() == "keep me\n" and not out.exists()


def test_the_summary_must_be_written_outside_the_tree(tmp_path):
    lab = mini_lab(tmp_path)
    out = tmp_path / "out" / "release"
    with pytest.raises(ValueError, match="outside"):
        bsp.build(out, lab_root=lab, list_path=lab / LIST, summary_md=out / "summary.md")
    assert not out.exists()
    summary = tmp_path / "summary.md"
    result, _ = bsp.build(out, lab_root=lab, list_path=lab / LIST, summary_md=summary)
    assert result.ok and "Submission build" in summary.read_text()
    assert "summary.md" not in files_in(out)


# --- Python imports ------------------------------------------------------------------------------

IMPORT_CASES = {
    # module: (source, expected (kind, severity) or None)
    "m_attr": ("from vesuvius_lab import VERSION\n", None),
    "m_sub": ("from vesuvius_lab import lab_only_tool\n", ("missing-module", "error")),
    "m_dotted": ("import vesuvius_lab.lab_only_tool\n", ("missing-module", "error")),
    "m_from": ("from vesuvius_lab.lab_only_tool import x\n", ("missing-module", "error")),
    "m_rel": ("from . import lab_only_tool\n", ("missing-module", "error")),
    "m_nested": ("from vesuvius_lab.sub import deep\n", ("missing-module", "error")),
    "m_func": ("def f():\n    import vesuvius_lab.lab_only_tool\n", ("missing-module", "warning")),
    "m_typing": (
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import vesuvius_lab.lab_only_tool\n",
        None,
    ),
    "m_guard": (
        "try:\n    import vesuvius_lab.lab_only_tool\nexcept ImportError:\n    pass\n",
        ("missing-module", "warning"),
    ),
    "m_pytest": ("import pytest\n", ("undeclared-dependency", "error")),
    "m_requests": ("import requests\n", ("undeclared-dependency", "error")),
    "m_optional": ("def f():\n    import zarr\n", ("undeclared-dependency", "warning")),
    "m_toohigh": ("from ... import x\n", ("missing-module", "error")),
    "m_numpy": ("import numpy\n", None),
}


def _import_lab(tmp_path: Path) -> Path:
    lab = mini_lab(tmp_path)
    write(lab, "src/vesuvius_lab/sub/__init__.py", "")
    write(lab, "src/vesuvius_lab/sub/deep.py", "X = 1\n")
    extra = [
        {"path": "src/vesuvius_lab/sub/__init__.py", "source": "src/vesuvius_lab/sub/__init__.py"}
    ]
    for name, (code, _) in IMPORT_CASES.items():
        write(lab, f"src/vesuvius_lab/{name}.py", code)
        extra.append(
            {"path": f"src/vesuvius_lab/{name}.py", "source": f"src/vesuvius_lab/{name}.py"}
        )
    write(lab, f"{TEMPLATE}/tests/test_uses_pytest.py", "import pytest\n")
    extra.append({"path": "tests/test_uses_pytest.py"})
    data = json.loads((lab / LIST).read_text())
    data["files"] += extra
    data["optional_imports"] = [{"module": "zarr", "reason": "only for OME-Zarr output"}]
    write(lab, LIST, json.dumps(data, indent=2))
    return lab


def test_imports_are_resolved_against_what_ships(tmp_path):
    _out, result, _ = run_build(tmp_path, _import_lab(tmp_path))
    found = {}
    for issue in result.issues:
        if issue.kind in ("missing-module", "undeclared-dependency"):
            found[issue.path.split(":")[0].rsplit("/", 1)[-1][:-3]] = (issue.kind, issue.severity)
    expected = {name: want for name, (_, want) in IMPORT_CASES.items() if want}
    assert found == expected
    pytest_issue = next(i for i in result.issues if "m_pytest" in i.path)
    assert "'test' extra" in pytest_issue.message


@needs_git
def test_an_import_inside_a_function_is_an_error_in_final_mode(tmp_path, monkeypatch):
    lab = commit_lab(_import_lab(tmp_path), monkeypatch)
    _out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    func = [i for i in result.issues if "m_func" in i.path]
    assert func and func[0].severity == "error"


def test_python_that_is_not_utf8_is_reported_and_the_build_still_finishes(tmp_path):
    lab = mini_lab(tmp_path)
    (lab / "src" / "vesuvius_lab" / "latin.py").write_bytes(b"# caf\xe9\nX = 1\n")
    extra = [{"path": "src/vesuvius_lab/latin.py", "source": "src/vesuvius_lab/latin.py"}]
    data = json.loads((lab / LIST).read_text())
    data["files"] += extra
    write(lab, LIST, json.dumps(data))
    _out, result, report = run_build(tmp_path, lab)
    assert ("syntax", "src/vesuvius_lab/latin.py") in issues(result)
    assert report is not None and bsp.receipt_path_for(Path(result.tree)).is_file()


# --- final builds ship committed bytes -----------------------------------------------------------


@needs_git
def test_a_committed_lab_passes_final_mode_and_ships_the_committed_bytes(tmp_path, monkeypatch):
    lab = commit_lab(mini_lab(tmp_path), monkeypatch, crlf=True)
    assert b"\r\n" in (lab / TEMPLATE / "README.md").read_bytes()
    out, result, report = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert result.ok, bsp.format_build(result) + "\n" + str(report and report.errors)
    assert b"\r\n" not in (out / "README.md").read_bytes()
    receipt = json.loads(bsp.receipt_path_for(out).read_text())
    head = _git(lab, "rev-parse", "HEAD").strip()
    assert receipt["mode"] == "final" and receipt["lab"] == {"commit": head, "dirty": False}
    assert {f["copied_from"] for f in receipt["files"]} == {"HEAD"}
    assert all(f["source_clean"] for f in receipt["files"])
    # Every lab document that does not ship is private, marked or not; the list and the other
    # policy files are build inputs, not documents.
    assert [p["path"] for p in receipt["private_corpus"]] == [
        f"{TEMPLATE}/RUNBOOK.md",
        str(tmp_path / "outputs" / "RESEARCH_LEDGER.jsonl"),
    ]


@needs_git
def test_final_mode_refuses_changed_and_untracked_sources(tmp_path, monkeypatch):
    lab = commit_lab(mini_lab(tmp_path), monkeypatch)
    write(lab, "src/vesuvius_lab/util.py", "import json\nX = 2\n")  # changed, not committed
    write(lab, "src/vesuvius_lab/fresh.py", "Y = 1\n")  # never committed
    data = json.loads((lab / LIST).read_text())
    data["files"].append(
        {"path": "src/vesuvius_lab/fresh.py", "source": "src/vesuvius_lab/fresh.py"}
    )
    write(lab, LIST, json.dumps(data, indent=2))
    _git(lab, "add", LIST)
    _git(lab, "commit", "-q", "-m", "list the new module")
    out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert {("uncommitted-source", "src/vesuvius_lab/util.py")} <= issues(result)
    assert ("uncommitted-source", "src/vesuvius_lab/fresh.py") in issues(result)
    assert not out.exists()


@needs_git
def test_a_scaffold_build_warns_about_uncommitted_sources(tmp_path, monkeypatch):
    lab = commit_lab(mini_lab(tmp_path), monkeypatch)
    write(lab, "src/vesuvius_lab/util.py", "import json\nX = 2\n")
    _out, result, _ = run_build(tmp_path, lab)
    assert result.ok
    assert ("uncommitted-source", "src/vesuvius_lab/util.py") in issues(result, "warning")


@needs_git
def test_final_mode_refuses_uncommitted_build_inputs(tmp_path, monkeypatch):
    lab = commit_lab(mini_lab(tmp_path), monkeypatch)
    data = json.loads((lab / LIST).read_text())
    data["files"][0]["note"] = "edited after the commit"
    write(lab, LIST, json.dumps(data, indent=2))
    _out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert ("uncommitted-input", LIST) in issues(result)
    assert nothing_written(tmp_path)


@needs_git
def test_the_lab_head_must_not_move_during_a_final_build(tmp_path, monkeypatch):
    lab = commit_lab(mini_lab(tmp_path), monkeypatch)
    real = bsp.check_imports

    def moving(*args, **kwargs):
        _git(lab, "commit", "-q", "--allow-empty", "-m", "moved")
        return real(*args, **kwargs)

    monkeypatch.setattr(bsp, "check_imports", moving)
    out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert "lab-state" in kinds(result) and not out.exists()


@needs_git
def test_open_slots_fail_final_mode(tmp_path, monkeypatch):
    lab = commit_lab(mini_lab(tmp_path, extra=[PENDING]), monkeypatch)
    out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert ("pending-slot", "scripts/infer.py") in issues(result)
    assert not out.exists()


@needs_git
def test_text_copied_from_an_outside_private_document_fails_a_final_build(tmp_path, monkeypatch):
    sentence = "We beat the rival chain by switching to the paired face student in week two"
    lab = mini_lab(tmp_path)
    write(lab, f"{TEMPLATE}/docs/WRITEUP.md", f"# Method\n\n{sentence}.\n")
    commit_lab(lab, monkeypatch)
    record = {"scope": MARKER, "summary": f"Lesson. {sentence}. Keep it quiet."}
    corpus = write(tmp_path, "outputs/RESEARCH_LEDGER.jsonl", json.dumps(record) + "\n")
    _out, result, report = run_build(tmp_path, lab, final=True, private_corpus=[corpus])
    assert not result.ok and "private-copy" in {f.rule for f in report.errors}


def test_os_path_helpers_refuse_links_on_the_way(tmp_path):
    lab = tmp_path / "lab"
    (lab / "real").mkdir(parents=True)
    try:
        (lab / "link").symlink_to(lab / "real", target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not available here")
    assert bsp.resolve_in_lab(lab, "real/x.txt")[1] is None
    assert "symbolic link" in bsp.resolve_in_lab(lab, "link/x.txt")[1]
    assert os.path.lexists(lab / "link")


# --- the second review: builder fixes -------------------------------------------------------------


def test_a_summary_that_aliases_a_release_file_is_refused(tmp_path, capsys):
    lab = mini_lab(tmp_path)
    out = tmp_path / "out" / "release"
    (tmp_path / "out").mkdir()
    alias = tmp_path / "summary.md"
    hard_target = write(tmp_path, "elsewhere.md", "keep me\n")
    try:
        alias.symlink_to(out / "README.md")  # dangling now, the shipped README once promoted
        (tmp_path / "into_out").symlink_to(out.parent, target_is_directory=True)
        os.link(hard_target, tmp_path / "hard.md")
    except OSError:
        pytest.skip("links are not available here")
    for summary in (alias, tmp_path / "into_out" / "release" / "README.md", tmp_path / "hard.md"):
        with pytest.raises(ValueError, match="summary"):
            bsp.build(out, lab_root=lab, list_path=lab / LIST, summary_md=summary)
        argv = ["--out", str(out), "--lab-root", str(lab), "--summary-md", str(summary)]
        assert bsp.main(argv) == 2
        assert not out.exists()
    assert hard_target.read_text() == "keep me\n"
    capsys.readouterr()
    result, _ = bsp.build(out, lab_root=lab, summary_md=tmp_path / "summary-ok.md")
    assert result.ok
    assert (out / "README.md").read_bytes() == (lab / TEMPLATE / "README.md").read_bytes()


def test_the_receipt_is_written_before_the_tree_is_promoted(tmp_path, monkeypatch):
    lab = mini_lab(tmp_path)

    def cannot_write(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(bsp, "_write_new", cannot_write)
    with pytest.raises(OSError, match="disk full"):
        run_build(tmp_path, lab)
    assert not (tmp_path / "out" / "release").exists()


@pytest.mark.parametrize(
    ("first", "second"),
    [("Docs/a.md", "docs/b.md"), ("docs/A/x.md", "docs/a/y.md"), ("src/x.py", "SRC/y.py")],
)
def test_folders_that_differ_only_in_letter_case_are_refused(tmp_path, first, second):
    source = "src/vesuvius_lab/util.py"
    extra = [{"path": first, "source": source}, {"path": second, "source": source}]
    _out, result, _ = run_build(tmp_path, mini_lab(tmp_path, extra=extra))
    assert any(i.kind == "bad-entry" and "collides" in i.message for i in result.errors)
    assert nothing_written(tmp_path)


@pytest.mark.parametrize("path", [".GIT/config", "Node_Modules/a.js", "x.EGG-INFO/PKG", ".Venv/a"])
def test_reserved_folders_are_refused_in_any_letter_case(tmp_path, path):
    lab = mini_lab(tmp_path, extra=[{"path": path, "source": "src/vesuvius_lab/util.py"}])
    _out, result, _ = run_build(tmp_path, lab)
    assert any(i.kind == "bad-entry" and "never ship" in i.message for i in result.errors)


def test_an_import_whose_fallback_only_raises_is_required(tmp_path):
    lab = mini_lab(tmp_path)
    code = "try:\n    import vesuvius_lab.lab_only_tool\nexcept ImportError:\n    raise SystemExit(1)\n"
    write(lab, "src/vesuvius_lab/needs_it.py", code)
    data = json.loads((lab / LIST).read_text())
    data["files"].append(
        {"path": "src/vesuvius_lab/needs_it.py", "source": "src/vesuvius_lab/needs_it.py"}
    )
    write(lab, LIST, json.dumps(data))
    _out, result, _ = run_build(tmp_path, lab)
    hits = [i for i in result.issues if i.kind == "missing-module" and "needs_it" in i.path]
    assert hits and hits[0].severity == "error"


def test_a_pyproject_table_of_the_wrong_type_is_reported_not_raised(tmp_path):
    lab = mini_lab(tmp_path)
    text = release_files()["pyproject.toml"].replace(
        '[project.optional-dependencies]\ntest = ["pytest==9.2.0"]\n', ""
    )
    text = text.replace(
        'version = "0.1.0"\n', 'version = "0.1.0"\noptional-dependencies = ["pytest"]\n'
    )
    write(lab, f"{TEMPLATE}/pyproject.toml", text)
    _out, result, report = run_build(tmp_path, lab)
    assert not result.ok and report is not None  # reported, and the build still finished


def test_redacted_build_output_hides_private_text(tmp_path, capsys):
    lab = mini_lab(tmp_path)
    write(lab, f"{TEMPLATE}/docs/{MARKER.lower()}_notes.md", "x\n")  # an unlisted template file
    data = json.loads((lab / LIST).read_text())
    data["files"].append({"path": "docs/x.md", "source": "D:/vesuvius_data/outputs/x.md"})
    write(lab, LIST, json.dumps(data))
    argv = ["--out", str(tmp_path / "o" / "r"), "--lab-root", str(lab), "--redact"]
    assert bsp.main(argv) == 1
    out = capsys.readouterr().out
    assert "vesuvius_data" not in out and MARKER.lower() not in out.lower()
    assert out.count("[redacted]") >= 2
    assert bsp.main(argv[:-1]) == 1  # without --redact, the same problems name the paths
    assert "vesuvius_data" in capsys.readouterr().out


# --- release sign-offs ------------------------------------------------------------------------------

PENDING_SIGNOFF = {**SIGNOFF, "id": "cuda-lock", "approved_by": "pending: tee", "evidence": ""}


def test_open_signoffs_are_listed_while_scaffolding(tmp_path):
    lab = mini_lab(tmp_path)
    write_signoffs(lab, SIGNOFF, PENDING_SIGNOFF)
    out, result, _ = run_build(tmp_path, lab)
    assert result.ok and [o["id"] for o in result.open_signoffs] == ["cuda-lock"]
    assert "OPEN SIGN-OFFS (1)" in bsp.format_build(result)
    receipt = json.loads(bsp.receipt_path_for(out).read_text())
    assert [o["id"] for o in receipt["open_signoffs"]] == ["cuda-lock"]


@needs_git
@pytest.mark.parametrize(
    "entry",
    [
        PENDING_SIGNOFF,
        {**SIGNOFF, "approved_by": "tee"},  # no date
        {**SIGNOFF, "approved_by": "pending, 2026-12-05"},
        {**SIGNOFF, "evidence": " "},
    ],
)
def test_a_final_build_needs_every_signoff_approved_with_evidence(tmp_path, monkeypatch, entry):
    lab = mini_lab(tmp_path)
    write_signoffs(lab, entry)
    commit_lab(lab, monkeypatch)
    out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert ("signoff", entry["id"]) in issues(result) and not out.exists()


@needs_git
def test_a_final_build_needs_the_signoffs_file(tmp_path, monkeypatch):
    lab = mini_lab(tmp_path)
    (lab / TEMPLATE / "RELEASE_SIGNOFFS.json").unlink()
    commit_lab(lab, monkeypatch)
    out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert "signoff" in kinds(result) and not out.exists()
    scaffold, _ = bsp.build(tmp_path / "s" / "r", lab_root=lab)
    assert scaffold.ok and "signoff" in {i.kind for i in scaffold.warnings}


@pytest.mark.parametrize(
    "body",
    [
        {"signoffs": []},
        {"signoffs": [{"id": "x", "question": "q"}]},
        {"signoffs": [{**SIGNOFF, "surprise": 1}]},
        {"signoffs": [SIGNOFF, SIGNOFF]},
    ],
)
def test_malformed_signoffs_stop_the_build_before_anything_is_written(tmp_path, body):
    lab = mini_lab(tmp_path)
    write(lab, f"{TEMPLATE}/RELEASE_SIGNOFFS.json", json.dumps(body))
    _out, result, report = run_build(tmp_path, lab)
    assert "bad-policy" in kinds(result) and report is None and nothing_written(tmp_path)


@needs_git
def test_a_final_build_reads_the_policy_committed_at_head(tmp_path, monkeypatch):
    lab = mini_lab(tmp_path)
    write(lab, f"{TEMPLATE}/EMBARGO_WAIVERS.json", json.dumps({"waivers": []}))
    commit_lab(lab, monkeypatch)
    write(lab, f"{TEMPLATE}/EMBARGO_WAIVERS.json", json.dumps({"waivers": []}) + "\n")
    _out, result, _ = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    assert ("uncommitted-input", f"{TEMPLATE}/EMBARGO_WAIVERS.json") in issues(result)
    assert nothing_written(tmp_path)


# --- the second review's reproduced bypasses: the release, end to end ------------------------------

HOLDOUT_WITH_NOTE = (
    '{\n  "regions": [],\n'
    '  "evidence": "the organizers\' volume properties.transforms fields were null"\n}\n'
)
FIGURE = _png([(b"tEXt", b"Title\x00Ink probability of a public fragment")])
OUTSIDE_DOCUMENTS = {
    "RESEARCH_LEDGER.jsonl": json.dumps({"summary": "A ledger entry that never ships."}) + "\n",
    "RESEARCH_INDEX.md": "# Index\n\nWhere every run's notes live, for the team only.\n",
    "CURRENT_STATE.md": "# State\n\nWhat runs today and what waits, for the team only.\n",
}


def release_lab(tmp_path: Path, monkeypatch) -> Path:
    """A committed lab whose release needs the waiver and the figure that the old release-day
    command left out: a waived transforms line in the shipped holdout config, and an allowlisted
    PNG."""
    lab = mini_lab(tmp_path, extra=[{"path": "docs/figure.png"}])
    holdout = write(lab, f"{TEMPLATE}/configs/gp_top_third_holdout.json", HOLDOUT_WITH_NOTE)
    figure = write(lab, f"{TEMPLATE}/docs/figure.png", FIGURE)
    approval = "tee, 2026-12-05"
    waiver = {
        "path": "configs/gp_top_third_holdout.json",
        "rule": "transforms-ref",
        "line": 3,
        "match": "properties.transforms",
        "sha256": sha(holdout),
        "reason": "evidence text; the firewall checks this file's hash",
        "approved_by": approval,
    }
    write(
        lab, f"{TEMPLATE}/EMBARGO_WAIVERS.json", json.dumps({"scope": MARKER, "waivers": [waiver]})
    )
    figure_entry = {
        "path": "docs/figure.png",
        "sha256": sha(figure),
        "reason": "figure for the write-up",
        "provenance": "ink probability rendered from the model's own output",
        "contains_scan_pixels": False,
        "approved_by": approval,
    }
    write(
        lab,
        f"{TEMPLATE}/BINARY_ALLOWLIST.json",
        json.dumps({"scope": MARKER, "files": [figure_entry]}),
    )
    return commit_lab(lab, monkeypatch)


def runbook_block() -> tuple[dict[str, str], list[list[str]]]:
    """The release-day commands of RELEASE_RUNBOOK.md: its variables and its command lines."""
    text = (REPO / TEMPLATE / "RELEASE_RUNBOOK.md").read_text(encoding="utf-8")
    start = text.index("```bash\n", text.index("<!-- release-day-commands")) + len("```bash\n")
    block = text[start : text.index("```", start)].replace("\\\n", " ")
    variables: dict[str, str] = {}
    commands: list[list[str]] = []
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        assignment = re.fullmatch(r"([A-Z][A-Z0-9_]*)=(\S+)", line)
        if assignment:
            variables[assignment.group(1)] = assignment.group(2)
        else:
            commands.append(shlex.split(line))
    return variables, commands


def _expand(value: str, variables: dict[str, str]) -> str:
    return re.sub(r"\$([A-Z][A-Z0-9_]*)", lambda m: variables[m.group(1)], value)


def run_runbook_line(argv: list[str], variables: dict[str, str]) -> int:
    """Run one runbook line: the two scripts in this process, git as git."""
    argv = [_expand(a, variables) for a in argv]
    if argv[0] == "python":
        script = Path(argv[1]).name
        assert Path(argv[1]).parent == Path(variables["LAB"]) / "scripts"
        main = {
            "build_submission_package.py": bsp.main,
            "check_public_release_embargo.py": emb.main,
        }
        return main[script](argv[2:])
    assert argv[0] == "git", f"the runbook runs {argv[0]!r}, which this test does not know"
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(argv, env=env, capture_output=True, check=False).returncode


def release_day(tmp_path: Path, monkeypatch) -> tuple[dict[str, str], list[list[str]]]:
    """Run the runbook's release-day block on a small lab: build, approve the receipt, publish to a
    private remote, clone and check. Returns the variables and the release-day check command."""
    lab = release_lab(tmp_path, monkeypatch)
    outside = tmp_path / "outputs"
    for name, text in OUTSIDE_DOCUMENTS.items():
        write(outside, name, text)
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    defaults, commands = runbook_block()
    variables = {}
    for name, value in defaults.items():
        variables[name] = _expand(value, variables)
    variables |= {"LAB": str(lab), "OUT": str(outside), "REMOTE": str(remote)}
    variables["TREE"] = _expand(defaults["TREE"], variables)
    variables["CLONE"] = _expand(defaults["CLONE"], variables)
    check = None
    for argv in commands:
        if argv[:2] == ["python", "$LAB/scripts/check_public_release_embargo.py"]:
            check = argv
        if "$APPROVED_RECEIPT_SHA256" in argv:
            receipt = Path(variables["TREE"] + ".build_receipt.json")
            variables["APPROVED_RECEIPT_SHA256"] = sha(receipt)  # step 2: tee approves it
        assert run_runbook_line(argv, variables) == 0, f"runbook line failed: {argv}"
    assert check is not None
    return variables, check


@needs_git
def test_review2_the_runbook_release_day_commands_pass_as_written(tmp_path, monkeypatch, capsys):
    # Reproduced bypass 4: the runbook's release-day check left out --waivers and --allow-binary,
    # so the waived holdout line and any allowlisted figure failed it, and its `--lab-root .`
    # depended on the folder it ran from. The block now runs as written, values aside.
    variables, check = release_day(tmp_path, monkeypatch)
    assert "--waivers" not in check and "--allow-binary" not in check
    assert check[check.index("--lab-root") + 1] == "$LAB"
    receipt = json.loads(Path(variables["TREE"] + ".build_receipt.json").read_text())
    assert receipt["ok"] and receipt["mode"] == "final" and receipt["promoted"]
    shipped_sources = {f["source"] for f in receipt["files"]}
    assert not shipped_sources & {r["path"] for r in receipt["private_corpus"]}
    out = capsys.readouterr().out
    assert "RESULT: PASS" in out and "transforms-ref" in out  # waived, and still reported


@needs_git
def test_review2_the_release_day_check_fails_closed_on_every_deviation(
    tmp_path, monkeypatch, capsys
):
    variables, check = release_day(tmp_path, monkeypatch)
    capsys.readouterr()

    def run(argv: list[str]) -> int:
        return run_runbook_line(argv, variables)

    def without(flag: str, value: str | None = None) -> list[str]:
        argv = list(check)
        for i in range(len(argv) - 1, -1, -1):
            if argv[i] == flag and (value is None or argv[i + 1] == value):
                del argv[i : i + 2]
                break
        return argv

    def replaced(flag: str, value: str) -> list[str]:
        argv = list(check)
        argv[argv.index(flag) + 1] = value
        return argv

    # The folder it runs from no longer matters: `--lab-root .` elsewhere cannot read the policy.
    monkeypatch.chdir(tmp_path)
    assert run(replaced("--lab-root", ".")) == 2
    assert "is not in lab commit" in capsys.readouterr().err
    # The receipt must be the approved one, and every input must be given.
    assert run(replaced("--receipt-sha256", "0" * 64)) == 1
    assert run(without("--receipt-sha256")) == 2
    assert run(without("--receipt")) == 2
    assert run([*check, "--no-git"]) == 2
    # Policy given by hand must be the policy the build used.
    other = write(tmp_path, "waivers.json", json.dumps({"waivers": []}))
    assert run([*check, "--waivers", str(other)]) == 2
    # Every private document the build read must be read again.
    assert run(without("--private-corpus", "$OUT/CURRENT_STATE.md")) == 1
    assert "CURRENT_STATE.md" in capsys.readouterr().out
    # A receipt edited after the build fails, even once its new digest is approved.
    receipt_path = Path(variables["TREE"] + ".build_receipt.json")
    edited = json.loads(receipt_path.read_text())
    edited["files"][0]["sha256"] = "1" * 64
    forged = write(tmp_path, "forged_receipt.json", json.dumps(edited))
    forged_argv = replaced("--receipt", str(forged))
    forged_argv[forged_argv.index("--receipt-sha256") + 1] = sha(forged)
    assert run(forged_argv) == 1
    # The published repository must hold exactly the audited commit: no tag, no second commit.
    capsys.readouterr()
    clone = Path(variables["CLONE"])
    _git(clone, "tag", "v1")
    assert run(check) == 1
    assert "refs/tags/v1" in capsys.readouterr().out
    _git(clone, "tag", "-d", "v1")
    _git(clone, "commit", "-q", "--allow-empty", "-m", "a second commit")
    assert run(check) == 1


@needs_git
def test_review2_a_line_of_an_unmarked_lab_document_fails_the_final_build(tmp_path, monkeypatch):
    # Reproduced bypass 3 through the builder: an unmarked lab document is private.
    sentence = (
        "The paired face student beat the frozen teacher by four points once the moat margin "
        "was widened to seven thousand slices"
    )
    lab = mini_lab(tmp_path)
    write(lab, "research/FINDINGS.md", f"# Findings\n\n- {sentence} ([MAIN-412](ledger.jsonl)).\n")
    write(lab, f"{TEMPLATE}/docs/WRITEUP.md", f"# Method\n\n{sentence}.\n")
    commit_lab(lab, monkeypatch)
    _out, result, report = run_build(tmp_path, lab, final=True, private_corpus=[ledger(tmp_path)])
    hits = [f for f in report.errors if f.rule == "private-copy"]
    assert not result.ok and hits and "research/FINDINGS.md" in hits[0].message


# --- the release's own tests and the lab's workflows ------------------------------------------------


def _glob_re(pattern: str) -> re.Pattern[str]:
    """A GitHub Actions path filter as a regular expression: `**` crosses folders, `*` does not."""
    out = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out)


def test_the_reproducibility_workflow_follows_every_shipped_source():
    # Its path filter is written by hand: a shipped source it does not name could change without
    # the release's own tests running.
    text = (REPO / ".github" / "workflows" / "release-reproducibility.yml").read_text()
    on_pr = text[text.index("pull_request:") : text.index("workflow_dispatch:")]
    patterns = [_glob_re(p) for p in re.findall(r'-\s+"([^"]+)"', on_pr)]
    spec = json.loads((REPO / TEMPLATE / "RELEASE_FILES.json").read_text())
    sources = [e.get("source", f"{TEMPLATE}/{e['path']}") for e in spec["files"]]
    sources += [
        "scripts/build_submission_package.py",
        "scripts/check_public_release_embargo.py",
        ".github/workflows/release-reproducibility.yml",
    ]
    missed = [s for s in sources if not any(p.fullmatch(s) for p in patterns)]
    assert not missed, f"release-reproducibility.yml does not run when these change: {missed}"


def _strict_suite(tmp_path: Path, extra: str = "", drop: str | None = None) -> Path:
    """A stand-in for the release: the real conftest.py, and one passing test for each required id
    (except `drop`), plus `extra` test code."""
    conftest = REPO / TEMPLATE / "tests" / "conftest.py"
    root = tmp_path / "release"
    write(root, "pyproject.toml", '[tool.pytest.ini_options]\naddopts = "-q"\n')
    write(root, "tests/conftest.py", conftest.read_text())
    spec = importlib.util.spec_from_file_location("release_conftest", conftest)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files: dict[str, list[str]] = {}
    for nodeid in module.REQUIRED_TESTS:
        if nodeid != drop:
            rel, name = nodeid.split("::")
            files.setdefault(rel, []).append(f"def {name}():\n    assert True\n")
    for rel, tests in files.items():
        write(root, rel, "\n\n".join(tests))
    if extra:
        write(root, "tests/test_extra.py", extra)
    return root


def _run_suite(root: Path, strict: bool) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST")}
    env["VESUVIUS_RELEASE_STRICT"] = "1" if strict else "0"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "tests"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_strict_mode_passes_a_complete_suite(tmp_path):
    proc = _run_suite(_strict_suite(tmp_path), strict=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "extra",
    [
        "import pytest\n\n\ndef test_canary():\n    pytest.skip('not here yet')\n",
        "import pytest\n\n\n@pytest.mark.xfail(reason='known')\ndef test_canary():\n    assert False\n",
    ],
)
def test_strict_mode_fails_on_a_canary_skip(tmp_path, extra):
    root = _strict_suite(tmp_path, extra=extra)
    assert _run_suite(root, strict=False).returncode == 0  # allowed while scaffolding
    proc = _run_suite(root, strict=True)
    assert proc.returncode == 1 and "test_canary" in proc.stdout


def test_strict_mode_fails_when_a_required_test_is_missing(tmp_path):
    dropped = "tests/test_torch_zroi_stream.py::test_predict_z_roi_cli_writes_aligned_uint8_zarr_and_receipt"
    proc = _run_suite(_strict_suite(tmp_path, drop=dropped), strict=True)
    assert proc.returncode == 1 and "required but did not pass" in proc.stdout
    assert dropped in proc.stdout
