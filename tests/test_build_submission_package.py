"""Tests for scripts/build_submission_package.py: the public tree is built from an explicit list.

The build must fail closed: an invalid list writes nothing, a failing tree is never promoted to
--out, receipts are never overwritten, and a final build ships only committed bytes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from test_check_public_release_embargo import MARKER, _git, release_files, write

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


def mini_lab(tmp_path: Path, *, files: list | None = None, extra: list | None = None) -> Path:
    """A small lab: a template folder holding a complete release, a package, a release list."""
    lab = tmp_path / "lab"
    for rel, text in release_files().items():
        write(lab, f"{TEMPLATE}/{rel}", text)
    write(lab, f"{TEMPLATE}/RUNBOOK.md", f"Scope: {MARKER}\n\nRelease day happens in January.\n")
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
    assert receipt["schema"] == "vesuvius_submission_build_receipt/v2"
    assert receipt["ok"] is True and receipt["promoted"] is True and receipt["mode"] == "scaffold"
    assert {f["path"]: f["sha256"] for f in receipt["files"]} == {
        rel: sha(out / rel) for rel in files_in(out)
    }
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
    assert [Path(p["path"]).name for p in receipt["private_corpus"]] == [
        "RELEASE_FILES.json",
        "RUNBOOK.md",
        "RESEARCH_LEDGER.jsonl",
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
