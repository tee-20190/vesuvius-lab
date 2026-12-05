"""Tests for scripts/check_public_release_embargo.py: the public-release embargo check."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_public_release_embargo.py"
_spec = importlib.util.spec_from_file_location("check_public_release_embargo", SCRIPT)
emb = importlib.util.module_from_spec(_spec)
sys.modules.setdefault(_spec.name, emb)
_spec.loader.exec_module(emb)

MARKER = emb.MARKER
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
dependencies = ["numpy==2.5.5", "torch==2.14.1"]

[project.optional-dependencies]
test = ["pytest==9.2.0"]
"""
HASH = "--hash=sha256:" + "0" * 64
LOCK = (
    "--index-url https://pypi.org/simple\n"
    "--extra-index-url https://download.pytorch.org/whl/cpu\n\n"
    f"numpy==2.5.5 \\\n    {HASH}\n    # via demo\n"
    f"torch==2.14.1+cpu \\\n    {HASH}\n"
)
NO_REQUIRED: tuple[str, ...] = ()


def write(root: Path, rel: str, content: str | bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def clean_tree(root: Path) -> Path:
    write(root, "LICENSE", MIT)
    write(root, "README.md", "# Demo\n\nPublic text only.\n")
    write(root, "pyproject.toml", PYPROJECT)
    write(root, "requirements/cpu.txt", LOCK)
    write(root, "src/demo/__init__.py", '"""Demo."""\n')
    return root


def check(root: Path, **kwargs):
    kwargs.setdefault("required_files", NO_REQUIRED)
    return emb.check_tree(root, **kwargs)


def rules(report, severity: str = "error") -> set[str]:
    items = report.errors if severity == "error" else report.warnings
    return {f.rule for f in items}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- the clean case ------------------------------------------------------------------------------


def test_clean_tree_passes(tmp_path):
    report = check(clean_tree(tmp_path))
    assert report.ok, emb.format_report(report)
    assert report.files_scanned == 5
    assert not report.warnings


def test_checker_source_does_not_contain_the_marker_itself():
    assert MARKER not in SCRIPT.read_text(encoding="utf-8")


# --- private marker ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        f"# scope: {MARKER}\n",
        f"note = '{MARKER.lower()}'\n",
        f"{MARKER.replace('_', '-')} memo\n",
        f"{MARKER.replace('_', ' ').title()}\n",
    ],
)
def test_private_marker_in_text_fails(tmp_path, text):
    write(clean_tree(tmp_path), "src/demo/util.py", text)
    report = check(tmp_path)
    assert "private-marker" in rules(report)
    assert not report.ok


def test_private_marker_in_a_path_fails(tmp_path):
    write(clean_tree(tmp_path), f"docs/{MARKER}_notes.md", "harmless\n")
    assert "private-marker" in rules(check(tmp_path))


def test_private_marker_inside_allowlisted_binary_still_fails(tmp_path):
    blob = write(clean_tree(tmp_path), "assets/w.bin", b"\x00\x01" + MARKER.encode() + b"\x00")
    allow = {"assets/w.bin": {"path": "assets/w.bin", "sha256": sha(blob), "reason": "weights"}}
    report = check(tmp_path, binary_allowlist=allow)
    assert rules(report) == {"private-marker"}


def test_private_marker_cannot_be_waived(tmp_path):
    path = write(clean_tree(tmp_path), "notes.md", f"{MARKER}\n")
    waiver = {"path": "notes.md", "rule": "private-marker", "sha256": sha(path), "reason": "x"}
    report = check(tmp_path, waivers=[waiver])
    assert {"private-marker", "invalid-waiver"} <= rules(report)


# --- raw CT bytes ------------------------------------------------------------------------------

NIFTI = bytearray(352)
NIFTI[344:348] = b"n+1\x00"
DICOM = bytearray(132)
DICOM[128:132] = b"DICM"
MRC = bytearray(256)
MRC[208:212] = b"MAP "


@pytest.mark.parametrize(
    ("payload", "kind"),
    [
        (b"II*\x00" + bytes(64), "TIFF"),
        (b"MM\x00*" + bytes(64), "TIFF"),
        (b"II+\x00" + bytes(64), "BigTIFF"),
        (b"\x93NUMPY\x01\x00" + bytes(64), "NumPy"),
        (b"\x89HDF\r\n\x1a\n" + bytes(64), "HDF5"),
        (b"NRRD0004\ntype: uint8\n", "NRRD"),
        (bytes(NIFTI), "NIfTI"),
        (bytes(DICOM), "DICOM"),
        (bytes(MRC), "MRC"),
        (b"\x00\x00\x00\x0cjP  \r\n\x87\n" + bytes(32), "JPEG 2000"),
    ],
)
def test_ct_data_is_caught_by_content_whatever_its_name(tmp_path, payload, kind):
    write(clean_tree(tmp_path), "docs/figure_data", payload)
    report = check(tmp_path)
    hits = [f for f in report.errors if f.rule == "raw-ct"]
    assert hits and kind in hits[0].message


@pytest.mark.parametrize(
    "rel",
    [
        "data/crop.tif",
        "data/crop.TIFF",
        "data/crop.npy",
        "data/crop.nii.gz",
        "vol.zarr/0/.zarray",
        "vol.zarr/zarr.json",
        "vol.zarr/0/0.0.0",
    ],
)
def test_ct_data_is_caught_by_name_even_when_the_bytes_are_text(tmp_path, rel):
    write(clean_tree(tmp_path), rel, '{"shape": [256, 256, 256]}\n')
    assert "raw-ct" in rules(check(tmp_path))


def _zip_bytes(name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, data)
    return buf.getvalue()


def test_ct_inside_a_zip_or_npz_fails(tmp_path):
    clean_tree(tmp_path)
    write(tmp_path, "bundle.dat", _zip_bytes("crop.npy", b"\x93NUMPY" + bytes(32)))
    write(tmp_path, "inner.dat", _zip_bytes("inner/slice", b"II*\x00" + bytes(32)))
    errors = [f for f in check(tmp_path).errors if f.rule == "raw-ct"]
    assert {f.path for f in errors} == {"bundle.dat", "inner.dat"}


def test_ct_inside_a_gzipped_tar_fails(tmp_path):
    clean_tree(tmp_path)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = b"II*\x00" + bytes(32)
        info = tarfile.TarInfo("scan/slice_0000.tif")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    write(tmp_path, "release.bundle", buf.getvalue())
    write(tmp_path, "single.gz", gzip.compress(b"\x93NUMPY" + bytes(64)))
    paths = {f.path for f in check(tmp_path).errors if f.rule == "raw-ct"}
    assert paths == {"release.bundle", "single.gz"}


def test_raw_ct_cannot_be_allowlisted_or_waived(tmp_path):
    tif = write(clean_tree(tmp_path), "fig.tif", b"II*\x00" + bytes(64))
    digest = sha(tif)
    allow = {"fig.tif": {"path": "fig.tif", "sha256": digest, "reason": "figure"}}
    waiver = {"path": "fig.tif", "rule": "raw-ct", "sha256": digest, "reason": "figure"}
    report = check(tmp_path, binary_allowlist=allow, waivers=[waiver])
    assert {"raw-ct", "invalid-waiver"} <= rules(report)


# --- volume.properties.transforms ----------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "t = volume.properties.transforms\n",
        "t = vol.properties['transforms']\n",
        't = meta["properties"]["transforms"]\n',
        't = meta["properties"].get("transforms", [])\n',
        "t = props.get('x') or volume.properties.get('transforms')\n",
        "t = getattr(vol_properties, 'transforms')\n",
        "Read volume.properties.transforms from the catalogue.\n",
    ],
)
def test_transforms_references_fail(tmp_path, code):
    write(clean_tree(tmp_path), "src/demo/io.py", code)
    assert "transforms-ref" in rules(check(tmp_path))


@pytest.mark.parametrize(
    "code",
    [
        'receipt = {"meshes": [], "transforms": []}\n',
        "sample = meta['properties']['volume_transforms']\n",
        "from torchvision import transforms\n",
    ],
)
def test_other_uses_of_the_word_transforms_pass(tmp_path, code):
    write(clean_tree(tmp_path), "src/demo/io.py", code)
    assert check(tmp_path).ok


def test_a_waiver_holds_only_while_the_file_is_unchanged(tmp_path):
    path = write(
        clean_tree(tmp_path), "configs/m.json", '{"note": "properties.transforms is null"}'
    )
    waiver = {
        "path": "configs/m.json",
        "rule": "transforms-ref",
        "sha256": sha(path),
        "reason": "evidence text",
    }
    report = check(tmp_path, waivers=[waiver])
    assert report.ok and len(report.waived) == 1 and not report.unused_waivers
    path.write_text('{"note": "properties.transforms is still null"}', encoding="utf-8")
    report = check(tmp_path, waivers=[waiver])
    assert "transforms-ref" in rules(report)
    assert report.unused_waivers == [waiver]


# --- other release hazards ---------------------------------------------------------------------


def test_credentials_fail(tmp_path):
    token = "gh" + "p_" + "A1b2C3d4" * 5
    aws = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
    write(clean_tree(tmp_path), "scripts/run.sh", f"export GH={token}\nexport AWS={aws}\n")
    report = check(tmp_path)
    assert [f.rule for f in report.errors].count("secret") == 2


def test_unlisted_binary_fails_and_allowlist_needs_the_exact_hash(tmp_path):
    blob = write(clean_tree(tmp_path), "assets/logo.bin", b"\x00\x10\x20binary")
    assert "binary-file" in rules(check(tmp_path))
    good = {"assets/logo.bin": {"path": "assets/logo.bin", "sha256": sha(blob), "reason": "logo"}}
    assert check(tmp_path, binary_allowlist=good).ok
    bad = {"assets/logo.bin": {"path": "assets/logo.bin", "sha256": "f" * 64, "reason": "logo"}}
    assert "binary-file" in rules(check(tmp_path, binary_allowlist=bad))


def test_embedded_payloads_fail(tmp_path):
    clean_tree(tmp_path)
    b64 = "QUJD" * 300
    write(tmp_path, "docs/a.md", f"![x](data:image/png;base64,{b64})\n")
    write(tmp_path, "docs/b.txt", "QUJD" * 1100 + "\n")
    notebook = {"cells": [{"cell_type": "code", "source": "x", "outputs": [{"data": {}}]}]}
    write(tmp_path, "nb.ipynb", json.dumps(notebook))
    write(tmp_path, "voxels.json", json.dumps({"v": list(range(5000))}))
    paths = {f.path for f in check(tmp_path).errors if f.rule == "embedded-binary"}
    assert paths == {"docs/a.md", "docs/b.txt", "nb.ipynb", "voxels.json"}


def test_invalid_json_and_oversize_text_fail(tmp_path):
    clean_tree(tmp_path)
    write(tmp_path, "broken.json", "{not json")
    write(tmp_path, "big.txt", "x" * 3000 + "\n")
    report = check(tmp_path, max_text_bytes=2048)
    assert {"invalid-json", "oversize"} <= rules(report)


def test_symlinks_fail(tmp_path):
    clean_tree(tmp_path)
    (tmp_path / "data").symlink_to("/etc")
    assert "symlink" in rules(check(tmp_path))


def test_license_must_be_mit(tmp_path):
    write(clean_tree(tmp_path), "LICENSE", "All rights reserved.\n")
    assert "license" in rules(check(tmp_path))


# --- pinned dependencies -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "dep",
    ['"numpy>=2"', '"numpy"', '"numpy==2.*"', '"numpy~=2.5"', '"demo @ https://x.org/d.whl"'],
)
def test_pyproject_dependencies_must_be_exact_pins(tmp_path, dep):
    write(clean_tree(tmp_path), "pyproject.toml", PYPROJECT.replace('"numpy==2.5.5"', dep))
    assert "unpinned-dependency" in rules(check(tmp_path))


def test_build_requirements_must_be_pinned_too(tmp_path):
    text = PYPROJECT.replace('"hatchling==1.33.0"', '"hatchling>=1.25"')
    write(clean_tree(tmp_path), "pyproject.toml", text)
    assert "unpinned-dependency" in rules(check(tmp_path))


def test_lock_lines_need_hashes_and_must_agree_with_pyproject(tmp_path):
    clean_tree(tmp_path)
    write(tmp_path, "requirements/cpu.txt", "numpy==2.5.5\n")
    report = check(tmp_path)
    assert any("no --hash" in f.message for f in report.errors)
    write(tmp_path, "requirements/cpu.txt", LOCK.replace("numpy==2.5.5", "numpy==2.5.4"))
    report = check(tmp_path)
    assert any("pyproject.toml pins 2.5.5" in f.message for f in report.errors)


def test_the_real_release_locks_pass():
    release = Path(__file__).resolve().parents[1] / "vesuvius-3d-ink-submission"
    report = emb.Report(root=str(release), mode="scaffold")
    pins = emb.check_pyproject(
        "pyproject.toml", (release / "pyproject.toml").read_text(encoding="utf-8"), report
    )
    for lock in ("cpu", "cuda"):
        text = (release / "requirements" / f"{lock}.txt").read_text(encoding="utf-8")
        locked = emb.check_lock_file(f"requirements/{lock}.txt", text, report)
        for name, version in pins.items():
            if name in locked:
                assert locked[name].split("+")[0] == version, (lock, name)
    assert not report.findings, emb.format_report(report)


# --- scaffold versus final mode ----------------------------------------------------------------


def test_placeholders_are_listed_in_scaffold_mode_and_fail_in_final_mode(tmp_path):
    write(clean_tree(tmp_path), "README.md", "# Demo\n\n[[PLACEHOLDER: headline result]]\n")
    scaffold = check(tmp_path)
    assert scaffold.ok and len(scaffold.placeholders) == 1
    assert scaffold.placeholders[0].line == 3
    final = check(tmp_path, final=True)
    assert not final.ok and rules(final) == {"placeholder"}
    assert "RESULT: FAIL (1 errors)" in emb.format_report(final)


def test_internal_references_warn_in_scaffold_mode_and_fail_in_final_mode(tmp_path):
    code = (
        'DATA = "D:/vesuvius_data/outputs"\n'
        "# see EXP-20261203-MAIN-032 and AGENTS.md section 3\n"
        "URL = 'https://github.com/someone/vesuvius-lab/blob/main/x.py'\n"
    )
    write(clean_tree(tmp_path), "src/demo/paths.py", code)
    scaffold = check(tmp_path)
    assert scaffold.ok and "private-ref" in rules(scaffold, "warning")
    assert len([f for f in scaffold.warnings if f.rule == "private-ref"]) >= 4
    assert "private-ref" in rules(check(tmp_path, final=True))


def test_missing_required_files_warn_then_fail(tmp_path):
    clean_tree(tmp_path)
    scaffold = check(tmp_path, required_files=("LICENSE", "WEIGHTS.json"))
    assert scaffold.ok and rules(scaffold, "warning") == {"missing-required"}
    final = check(tmp_path, required_files=("LICENSE", "WEIGHTS.json"), final=True)
    assert [f.path for f in final.errors] == ["WEIGHTS.json"]


# --- lines copied from private documents -------------------------------------------------------


def test_lines_copied_from_private_documents_fail(tmp_path):
    lab = tmp_path / "lab"
    secret_line = "We beat the rival chain by switching to the paired-face student early."
    write(lab, "NOTES.md", f"Scope: {MARKER}\n\n- {secret_line}\n- short line\n")
    record = {"scope": MARKER, "summary": f"Background. {secret_line} More text follows here."}
    write(lab, "ledger.jsonl", json.dumps(record) + "\n")
    corpus = emb.load_private_corpus([lab / "NOTES.md", lab / "ledger.jsonl"])
    assert secret_line in corpus
    tree = clean_tree(tmp_path / "release")
    write(tree, "docs/WRITEUP.md", f"## Method\n\n{secret_line}\n\nshort line\n")
    report = check(tree, private_corpus=corpus)
    hits = [f for f in report.errors if f.rule == "private-copy"]
    assert [(f.path, f.line) for f in hits] == [("docs/WRITEUP.md", 3)]


def test_unmarked_ledger_records_are_not_private_corpus(tmp_path):
    record = {"scope": "PUBLIC", "summary": "A sentence that is long enough to count as corpus."}
    write(tmp_path, "ledger.jsonl", json.dumps(record) + "\n")
    assert emb.load_private_corpus([tmp_path / "ledger.jsonl"]) == {}


# --- git-aware scanning and history ------------------------------------------------------------

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(cwd: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout


@needs_git
def test_in_a_git_repository_only_tracked_files_are_checked(tmp_path):
    clean_tree(tmp_path)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    write(tmp_path, "scratch.tif", b"II*\x00" + bytes(16))  # untracked: never published
    report = check(tmp_path)
    assert report.git_tracked_only and report.ok
    _git(tmp_path, "add", "scratch.tif")
    assert "raw-ct" in rules(check(tmp_path))


@needs_git
def test_release_history_must_not_come_from_the_lab(tmp_path):
    lab = clean_tree(tmp_path / "lab")
    _git(lab, "init", "-q")
    _git(lab, "add", ".")
    _git(lab, "commit", "-q", "-m", "lab")
    cloned = tmp_path / "cloned"
    _git(tmp_path, "clone", "-q", str(lab), str(cloned))
    assert "shared-history" in rules(check(cloned, lab_root=lab))
    fresh = clean_tree(tmp_path / "fresh")
    _git(fresh, "init", "-q")
    _git(fresh, "add", ".")
    _git(fresh, "commit", "-q", "-m", "release")
    assert check(fresh, lab_root=lab).ok


# --- command line --------------------------------------------------------------------------------


def test_command_line_exit_codes_and_outputs(tmp_path, capsys):
    tree = clean_tree(tmp_path / "tree")
    out_json = tmp_path / "report.json"
    summary = tmp_path / "summary.md"
    argv = [str(tree), "--require", "--json", str(out_json), "--summary-md", str(summary)]
    assert emb.main(argv) == 0
    assert json.loads(out_json.read_text())["ok"] is True
    assert "embargo check passed" in summary.read_text()
    write(tree, "notes.md", f"{MARKER}\n")
    assert emb.main([str(tree), "--require"]) == 1
    assert "RESULT: FAIL" in capsys.readouterr().out
    assert emb.main([str(tmp_path / "missing")]) == 2
