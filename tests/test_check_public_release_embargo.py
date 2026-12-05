"""Tests for scripts/check_public_release_embargo.py: the public-release embargo check.

Each test plants one hazard in an otherwise clean tree, so that no other detector can satisfy the
assertion. Credentials and the private marker are assembled at run time: this file holds neither.
"""

from __future__ import annotations

import base64
import bz2
import gzip
import hashlib
import importlib.util
import io
import json
import lzma
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
import zlib
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_public_release_embargo.py"
_spec = importlib.util.spec_from_file_location("check_public_release_embargo", SCRIPT)
emb = importlib.util.module_from_spec(_spec)
sys.modules.setdefault(_spec.name, emb)
_spec.loader.exec_module(emb)

MARKER = emb.MARKER
MIT = "MIT License\n\nCopyright (c) 2026 Demo Team\n\n" + emb.MIT_BODY + "\n"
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


def _hash(seed: str) -> str:
    return "--hash=sha256:" + hashlib.sha256(seed.encode()).hexdigest()


def lock(torch_build: str) -> str:
    return (
        "--index-url https://pypi.org/simple\n"
        f"--extra-index-url https://download.pytorch.org/whl/{torch_build}\n\n"
        f"hatchling==1.33.0 \\\n    {_hash('hatchling')}\n    # via demo\n"
        f"numpy==2.5.5 \\\n    {_hash('numpy')} \\\n    {_hash('numpy-2')}\n"
        f"pytest==9.2.0 \\\n    {_hash('pytest')}\n"
        f"torch==2.14.1+{torch_build} \\\n    {_hash('torch')}\n"
    )


def digest(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


WEIGHTS = {
    "weights": [
        {
            "name": "paired-face student, EMA",
            "url": "https://github.com/demo/vesuvius-3d-ink-submission/releases/download/v1/model.pt",
            "sha256": digest("weights"),
            "bytes": 123456,
            "license": "CC-BY-4.0",
            "training_receipt_sha256": digest("training receipt"),
            "frozen_inference_config_sha256": digest("inference config"),
        }
    ]
}


def manifest_record(i: int = 0) -> dict:
    """One record as scripts/export_public_training_manifest.py writes it."""
    return {
        "scroll": "PHerc0172",
        "physical_parent": "PHerc0172",
        "split": "train",
        "kind": "paired_face",
        "shard": f"shard_{i:05d}.npz",
        "shard_sha256": digest(f"shard {i}"),
        "shard_bytes": 1_048_576,
        "crop_shape_zyx": [256, 256, 256],
        "crop_origin_zyx_L0": [1024 + i, 2048, 4096],
        "firewall": {
            "physical_parent": "PHerc0172",
            "gp_volume": True,
            "rule": "training_box",
            "z_interval": [1024 + i, 1280 + i],
            "checked": True,
            "z_holdout_min": 9000,
            "moat_margin_slices": 7720,
            "reserved_third_overlap_slices": 0,
        },
    }


def manifest(n: int = 1) -> dict:
    return {
        "schema": emb.TRAINING_MANIFEST_SCHEMA,
        "contains_ct_bytes": False,
        "records": [manifest_record(i) for i in range(n)],
        "firewall_proof": {"reserved_third_overlap_slices": 0, "records_checked": n},
    }


MANIFEST = manifest()
CONFTEST = (
    '"""Strict mode."""\n\nimport os\n\nSTRICT = os.environ.get("VESUVIUS_RELEASE_STRICT") == "1"\n'
    'REQUIRED_TESTS = ("tests/test_torch_zroi_stream.py::test_end_to_end",)\n\n\n'
    "def pytest_sessionfinish(session, exitstatus):\n    pass\n"
)


def release_files() -> dict[str, str]:
    """Every required file of a complete release, with contents that pass --final."""
    return {
        ".github/workflows/ci.yml": (
            "name: ci\non: [push]\nenv:\n  VESUVIUS_RELEASE_STRICT: '1'\n"
            "jobs:\n  t:\n    steps:\n      - run: python -m pytest -q\n"
        ),
        ".python-version": "3.12\n",
        "LICENSE": MIT,
        "PUBLIC_TRAINING_DATA_MANIFEST.json": json.dumps(MANIFEST, indent=2) + "\n",
        "README.md": "# Demo\n\nPublic text only.\n",
        "TRAINING_REGIONS.md": "# Training regions\n\nOne crop.\n",
        "WEIGHTS.json": json.dumps(WEIGHTS, indent=2) + "\n",
        "configs/gp_top_third_holdout.json": '{"regions": []}\n',
        "docs/WRITEUP.md": "# Method\n\nA short public description.\n",
        "pyproject.toml": PYPROJECT,
        "requirements/cpu.txt": lock("cpu"),
        "requirements/cuda.txt": lock("cu126"),
        "requirements/lock.sh": "#!/bin/sh\nset -eu\n",
        "scripts/fetch_and_build_training_data.py": (
            '"""Fetch and build."""\n\nif __name__ == "__main__":\n    pass\n'
        ),
        "scripts/predict_z_roi.py": '"""Predict."""\n\nif __name__ == "__main__":\n    pass\n',
        "tests/conftest.py": CONFTEST,
        "tests/test_release_smoke.py": "def test_ok():\n    assert True\n",
        "tests/test_torch_zroi_stream.py": "def test_end_to_end():\n    assert True\n",
    }


def write(root: Path, rel: str, content: str | bytes) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8", newline="\n")
    return path


def clean_tree(root: Path) -> Path:
    for rel in ("LICENSE", "README.md", "pyproject.toml", "requirements/cpu.txt"):
        write(root, rel, release_files()[rel])
    write(root, "requirements/cuda.txt", lock("cu126"))
    write(root, "src/demo/__init__.py", '"""Demo."""\n')
    return root


def final_tree(root: Path) -> Path:
    for rel, text in release_files().items():
        write(root, rel, text)
    return root


def check(root: Path, **kwargs):
    kwargs.setdefault("required_files", ())
    return emb.check_tree(root, **kwargs)


def rules(report, severity: str = "error") -> set[str]:
    items = report.errors if severity == "error" else report.warnings
    return {f.rule for f in items}


def of_rule(report, rule: str) -> list:
    return [f for f in report.findings if f.rule == rule]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tok(*parts: str) -> str:
    return "".join(parts)


# --- the clean case ------------------------------------------------------------------------------


def test_clean_tree_passes(tmp_path):
    report = check(clean_tree(tmp_path))
    assert report.ok, emb.format_report(report)
    assert report.files_scanned == 6
    assert not report.warnings


def test_a_complete_release_passes_final_mode_with_the_default_required_files(tmp_path):
    report = emb.check_tree(final_tree(tmp_path), final=True)
    assert report.ok, emb.format_report(report)
    assert set(report.inventory) == set(release_files())


def test_no_spelling_of_the_marker_appears_in_the_checker_source():
    assert not emb.MARKER_RE.search(SCRIPT.read_text(encoding="utf-8"))


# --- private marker ----------------------------------------------------------------------------

SPELLINGS = [
    MARKER,
    MARKER.lower(),
    MARKER.replace("_", "-"),
    MARKER.replace("_", " ").title(),
    MARKER.replace("_", ""),
]


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_every_spelling_of_the_marker_fails(tmp_path, spelling):
    write(clean_tree(tmp_path), "src/demo/util.py", f"# {spelling}\n")
    assert rules(check(tmp_path)) == {"private-marker"}


def test_the_marker_in_a_path_fails(tmp_path):
    write(clean_tree(tmp_path), f"docs/{MARKER.lower()}_notes.md", "harmless\n")
    assert rules(check(tmp_path)) == {"private-marker"}


def _escaped(text: str, form: str) -> str:
    first = text[0]
    return {
        "json": f'{{"note": "\\u{ord(first):04x}{text[1:]}"}}\n',
        "python": f'NOTE = "\\x{ord(first):02x}{text[1:]}"\n',
        "html": f"<p>&#{ord(first)};{text[1:]}</p>\n",
        "url": f"https://example.org/?q=%{ord(first):02X}{text[1:]}\n",
        "base64": base64.b64encode(text.encode()).decode() + "\n",
        "hex": text.encode().hex() + "\n",
    }[form]


@pytest.mark.parametrize(
    ("rel", "form"),
    [
        ("data/meta.json", "json"),
        ("src/demo/notes.py", "python"),
        ("docs/page.html", "html"),
        ("docs/links.md", "url"),
        ("docs/token.txt", "base64"),
        ("docs/token.txt", "hex"),
    ],
)
def test_an_encoded_marker_fails(tmp_path, rel, form):
    write(clean_tree(tmp_path), rel, _escaped(MARKER, form))
    assert "private-marker" in rules(check(tmp_path))


def test_a_utf16_document_is_decoded_and_warned_about(tmp_path):
    write(clean_tree(tmp_path), "docs/notes.txt", f"notes\n{MARKER}\n".encode("utf-16"))
    report = check(tmp_path)
    assert "private-marker" in rules(report)
    assert "text-encoding" in rules(report, "warning")


def test_the_marker_in_utf16_without_a_byte_order_mark_is_found_in_binary(tmp_path):
    write(clean_tree(tmp_path), "assets/w.bin", b"\x00\x01" + MARKER.encode("utf-16-le"))
    report = check(tmp_path)
    hits = of_rule(report, "private-marker")
    assert hits and "(UTF-16) in binary content" in hits[0].message
    assert rules(report) == {"private-marker", "binary-file"}


def test_the_marker_inside_an_allowlisted_image_still_fails(tmp_path):
    clean_tree(tmp_path)
    png = write(tmp_path, "docs/fig.png", _png([(b"tEXt", b"Comment\x00" + MARKER.encode())]))
    assert rules(check(tmp_path, binary_allowlist=_allow(tmp_path, png))) == {"private-marker"}


def test_the_marker_cannot_be_waived(tmp_path):
    path = write(clean_tree(tmp_path), "notes.md", f"{MARKER}\n")
    waiver = _waiver("notes.md", "private-marker", sha(path), line=1, match=MARKER)
    report = check(tmp_path, waivers=[waiver])
    assert {"private-marker", "invalid-waiver"} <= rules(report)


# --- raw CT bytes ------------------------------------------------------------------------------

NIFTI = bytearray(352)
NIFTI[344:348] = b"n+1\x00"
DICOM = bytearray(132)
DICOM[128:132] = b"DICM"
MRC = bytearray(256)
MRC[208:212] = b"MAP "
TIFF = b"II*\x00" + bytes(64)
NPY = b"\x93NUMPY\x01\x00" + bytes(64)


@pytest.mark.parametrize(
    ("payload", "kind"),
    [
        (TIFF, "TIFF"),
        (b"MM\x00*" + bytes(64), "TIFF"),
        (b"II+\x00" + bytes(64), "BigTIFF"),
        (NPY, "NumPy"),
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
    hits = of_rule(check(tmp_path), "raw-ct")
    assert hits and kind in hits[0].message


def test_hdf5_behind_a_user_block_is_caught(tmp_path):
    payload = bytes(4096) + b"\x89HDF\r\n\x1a\n" + bytes(64)
    write(clean_tree(tmp_path), "scan.dat", payload)
    hits = of_rule(check(tmp_path), "raw-ct")
    assert hits and "HDF5" in hits[0].message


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
        "vol.n5/attributes.json",
        "vol.n5/s0/0/0/0",
        "data/volume.n5",
    ],
)
def test_ct_data_is_caught_by_name_even_when_the_bytes_are_text(tmp_path, rel):
    write(clean_tree(tmp_path), rel, '{"shape": [256, 256, 256]}\n')
    assert "raw-ct" in rules(check(tmp_path))


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _tar(members: dict[str, bytes], mode: str = "w") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode=mode) as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.mark.parametrize(
    "payload",
    [
        _zip({"crop.npy": b"not even numpy"}),  # caught by the member's name
        _zip({"inner/slice": TIFF}),  # caught by the member's content
        _zip({"inner.zip": _zip({"slice.tif": b"x"})}),  # a zip inside a zip
        _tar({"slice": TIFF}),  # a plain tar member with no suffix
        _tar({"scan/slice_0000.tif": TIFF}, mode="w:gz"),
        gzip.compress(NPY),
        bz2.compress(NPY),
        lzma.compress(NPY),
        gzip.compress(_tar({"deep/slice": TIFF})),
    ],
    ids=["zip-name", "zip-content", "nested-zip", "tar", "tgz", "gzip", "bzip2", "xz", "gz-tar"],
)
def test_ct_inside_archives_is_caught_at_any_depth(tmp_path, payload):
    write(clean_tree(tmp_path), "bundle.dat", payload)
    assert "raw-ct" in rules(check(tmp_path))


def test_raw_ct_cannot_be_allowlisted_or_waived(tmp_path):
    tif = write(clean_tree(tmp_path), "fig.tif", TIFF)
    allow = {"fig.tif": {"path": "fig.tif", "sha256": sha(tif), "reason": "figure"}}
    waiver = _waiver("fig.tif", "raw-ct", sha(tif))
    report = check(tmp_path, binary_allowlist=allow, waivers=[waiver])
    assert {"raw-ct", "invalid-waiver"} <= rules(report)


# --- what the check cannot see into ------------------------------------------------------------


def _encrypted_zip() -> bytes:
    """A zip whose member says it is encrypted (bit 0 of the flags in both headers)."""
    data = bytearray(_zip({"notes.txt": b"ciphertext"}))
    local = data.index(b"PK\x03\x04")
    central = data.index(b"PK\x01\x02")
    data[local + 6] |= 0x1
    data[central + 8] |= 0x1
    return bytes(data)


@pytest.mark.parametrize(
    ("payload", "why"),
    [
        (b"7z\xbc\xaf\x27\x1c" + bytes(32), "cannot look inside"),
        (b"Rar!\x1a\x07\x00" + bytes(32), "cannot look inside"),
        (b"\x28\xb5\x2f\xfd" + bytes(32), "cannot look inside"),
        (_encrypted_zip(), "encrypted"),
        (b"PK\x03\x04" + b"\xff" * 40, "cannot be read"),
        (gzip.compress(b"x" * 100)[:-12], "cannot be read"),
    ],
    ids=["7z", "rar", "zstd", "encrypted-zip", "corrupt-zip", "truncated-gzip"],
)
def test_opaque_archives_are_uninspectable(tmp_path, payload, why):
    write(clean_tree(tmp_path), "bundle.dat", payload)
    hits = of_rule(check(tmp_path), "uninspectable")
    assert hits and any(why in f.message for f in hits)


def test_archives_past_the_member_limit_are_uninspectable(tmp_path, monkeypatch):
    monkeypatch.setattr(emb, "MAX_ARCHIVE_MEMBERS", 3)
    write(clean_tree(tmp_path), "bundle.zip", _zip({f"m{i}.txt": b"x" for i in range(5)}))
    assert any("archive members" in f.message for f in of_rule(check(tmp_path), "uninspectable"))


def test_archives_past_the_size_limit_are_uninspectable(tmp_path, monkeypatch):
    monkeypatch.setattr(emb, "MAX_DECOMPRESSED_BYTES", 1000)
    write(clean_tree(tmp_path), "bomb.gz", gzip.compress(bytes(5000)))
    assert any("more than" in f.message for f in of_rule(check(tmp_path), "uninspectable"))


def test_archives_nested_too_deep_are_uninspectable(tmp_path):
    payload = b"just text"
    for _ in range(emb.MAX_ARCHIVE_DEPTH + 2):
        payload = _zip({"inner.zip": payload})
    write(clean_tree(tmp_path), "deep.zip", payload)
    assert any("nested" in f.message for f in of_rule(check(tmp_path), "uninspectable"))


def test_links_inside_archives_fail(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("data")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    write(clean_tree(tmp_path), "link.tar", buf.getvalue())
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        info = zipfile.ZipInfo("data")
        info.external_attr = (0o120777 << 16) | 0x20
        zf.writestr(info, "/etc/passwd")
    write(tmp_path, "link.zip", zbuf.getvalue())
    assert {f.path for f in of_rule(check(tmp_path), "symlink")} == {"link.tar", "link.zip"}


def test_a_git_lfs_pointer_is_uninspectable_and_cannot_be_waived(tmp_path):
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 9\n"
    path = write(clean_tree(tmp_path), "weights.bin", pointer)
    report = check(tmp_path, waivers=[_waiver("weights.bin", "uninspectable", sha(path))])
    assert {"uninspectable", "invalid-waiver"} <= rules(report)


def _chunk(ctype: bytes, body: bytes) -> bytes:
    return len(body).to_bytes(4, "big") + ctype + body + zlib.crc32(ctype + body).to_bytes(4, "big")


def _png(chunks: list[tuple[bytes, bytes]] = (), *, pixel: int = 0) -> bytes:
    """A complete one-pixel greyscale PNG with `chunks` between its header and its image data."""
    ihdr = (1).to_bytes(4, "big") + (1).to_bytes(4, "big") + bytes([8, 0, 0, 0, 0])
    idat = zlib.compress(bytes([0, pixel]))
    body = [(b"IHDR", ihdr), *chunks, (b"IDAT", idat), (b"IEND", b"")]
    return b"\x89PNG\r\n\x1a\n" + b"".join(_chunk(t, b) for t, b in body)


def _allow(root: Path, *paths: Path, **extra) -> dict:
    out = {}
    for p in paths:
        rel = p.relative_to(root).as_posix()
        out[rel] = {"path": rel, "sha256": sha(p), "reason": "figure", **extra}
    return out


def test_compressed_text_in_png_and_pdf_files_is_read(tmp_path):
    clean_tree(tmp_path)
    ztxt = b"Comment\x00\x00" + zlib.compress(MARKER.encode())
    png = write(tmp_path, "docs/fig.png", _png([(b"zTXt", ztxt)]))
    stream = zlib.compress(f"BT ({MARKER}) Tj ET".encode())
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + stream
    pdf = write(tmp_path, "docs/fig.pdf", pdf_bytes + b"\nendstream\nendobj\n%%EOF\n")
    report = check(tmp_path, binary_allowlist=_allow(tmp_path, png, pdf))
    hits = of_rule(report, "private-marker")
    assert {f.path for f in hits} == {"docs/fig.png", "docs/fig.pdf"}
    # A PDF is read, but it cannot be allowlisted: only PNG files are parsed in full.
    assert [f.path for f in of_rule(report, "binary-file")] == ["docs/fig.pdf"]
    assert "uninspectable" not in rules(report)


def test_an_allowlisted_png_with_clean_text_passes(tmp_path):
    clean_tree(tmp_path)
    png = write(tmp_path, "docs/fig.png", _png([(b"tEXt", b"Title\x00Ink probability")]))
    assert check(tmp_path, binary_allowlist=_allow(tmp_path, png)).ok


@pytest.mark.parametrize(
    ("chunks", "why"),
    [
        ([(b"prVt", b"x")], "not one the check can inspect"),
        ([(b"zTXt", b"Comment\x00\x00" + zlib.compress(b"x")[:-2])], "does not end"),
        ([(b"zTXt", b"Comment\x00\x00" + zlib.compress(b"x") + b"more")], "bytes after"),
    ],
)
def test_a_png_the_check_cannot_parse_in_full_is_uninspectable(tmp_path, chunks, why):
    clean_tree(tmp_path)
    png = write(tmp_path, "docs/fig.png", _png(chunks))
    hits = of_rule(check(tmp_path, binary_allowlist=_allow(tmp_path, png)), "uninspectable")
    assert hits and why in hits[0].message


def test_bytes_after_the_end_of_a_png_are_uninspectable(tmp_path):
    clean_tree(tmp_path)
    png = write(tmp_path, "docs/fig.png", _png() + b"PK\x03\x04 trailing archive")
    hits = of_rule(check(tmp_path, binary_allowlist=_allow(tmp_path, png)), "uninspectable")
    assert hits and "after the IEND chunk" in hits[0].message


# --- credentials: one fixture per pattern --------------------------------------------------------

SECRETS = {
    "GitHub token": tok("gh", "p_", "A1b2C3d4" * 5),
    "GitHub token ": tok("github", "_pat_", "11ABCDEFG0", "a1B2c3D4e5" * 6),
    "Anthropic API key": tok("sk-", "ant-", "api03-", "Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8"),
    "OpenAI-style API key": tok("sk-", "proj-", "A1b2C3d4E5f6" * 3),
    "AWS access key id": tok("AK", "IA", "ABCDEFGHIJKLMNOP"),
    "Hugging Face token": tok("hf", "_", "AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
    "Google API key": tok("AI", "za", "Sy", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q"),
    "Slack token": tok("xo", "xb-", "1234567890-abcdefghij"),
    "Discord bot token": tok("M", "TIzNDU2Nzg5MDEyMzQ1Njc4O", ".", "Gh1jK2", ".", "a" * 30),
    "private key block": tok("-----BEGIN ", "RSA ", "PRIVATE", " KEY-----"),
}


@pytest.mark.parametrize("label", sorted(SECRETS))
def test_each_credential_pattern_is_caught_on_its_own(tmp_path, label):
    write(clean_tree(tmp_path), "scripts/run.sh", f"export TOKEN='{SECRETS[label]}'\n")
    hits = of_rule(check(tmp_path), "secret")
    assert hits
    assert all(f"looks like a {label.strip()}" in f.message for f in hits)


def test_a_credential_in_binary_content_fails(tmp_path):
    payload = b"\x00\x01\x02" + SECRETS["AWS access key id"].encode() + b"\x00"
    write(clean_tree(tmp_path), "assets/w.bin", payload)
    assert rules(check(tmp_path)) == {"secret", "binary-file"}
    png = write(tmp_path, "docs/fig.png", _png([(b"tEXt", b"k\x00" + payload[3:-1])]))
    write(tmp_path, "assets/w.bin", "now text\n")
    assert rules(check(tmp_path, binary_allowlist=_allow(tmp_path, png))) == {"secret"}


def test_an_escaped_credential_in_json_fails(tmp_path):
    key = SECRETS["Hugging Face token"]
    write(clean_tree(tmp_path), "config.json", json.dumps({"k": key}).replace("hf", "\\u0068f"))
    assert "secret" in rules(check(tmp_path))


def test_a_credential_inside_a_gzip_member_fails(tmp_path):
    payload = gzip.compress(f"token={SECRETS['Slack token']}\n".encode())
    write(clean_tree(tmp_path), "logs.gz", payload)
    assert "secret" in rules(check(tmp_path))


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
    assert rules(check(tmp_path)) == {"transforms-ref"}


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


# --- waivers -----------------------------------------------------------------------------------


def _waiver(path, rule, digest, *, line=1, match="properties.transforms", **extra):
    return {
        "path": path,
        "rule": rule,
        "sha256": digest,
        "line": line,
        "match": match,
        "count": 1,
        "reason": "evidence text",
        "approved_by": "tee, 2026-12-05",
        **extra,
    }


def test_a_waiver_silences_exactly_one_finding(tmp_path):
    text = '{"a": "properties.transforms is null",\n "b": "properties.transforms again"}\n'
    path = write(clean_tree(tmp_path), "configs/m.json", text)
    report = check(tmp_path, waivers=[_waiver("configs/m.json", "transforms-ref", sha(path))])
    assert len(report.waived) == 1 and report.waived[0].line == 1
    assert [f.line for f in report.errors if f.rule == "transforms-ref"] == [2]


def test_a_waiver_must_name_the_line_and_the_matched_text(tmp_path):
    path = write(clean_tree(tmp_path), "m.md", "properties.transforms is null\n")
    for wrong in ({"line": 2}, {"match": "volume.properties.transforms"}):
        report = check(
            tmp_path, waivers=[{**_waiver("m.md", "transforms-ref", sha(path)), **wrong}]
        )
        assert {"transforms-ref"} == rules(report)
        assert "invalid-waiver" in rules(report, "warning")


def test_a_waiver_holds_only_while_the_file_is_unchanged(tmp_path):
    path = write(clean_tree(tmp_path), "m.md", "properties.transforms is null\n")
    waiver = _waiver("m.md", "transforms-ref", sha(path))
    assert check(tmp_path, waivers=[waiver]).ok
    path.write_text("properties.transforms is null\nmore\n", encoding="utf-8")
    report = check(tmp_path, waivers=[waiver])
    assert "transforms-ref" in rules(report)
    assert report.unused_waivers == [waiver]


def test_a_part_used_waiver_is_reported(tmp_path):
    path = write(clean_tree(tmp_path), "m.md", "properties.transforms is null\n")
    waiver = {**_waiver("m.md", "transforms-ref", sha(path)), "count": 2}
    scaffold = check(tmp_path, waivers=[waiver])
    assert scaffold.ok and any("1 of the 2" in f.message for f in scaffold.warnings)
    assert "invalid-waiver" in rules(check(tmp_path, waivers=[waiver], final=True))


def test_only_the_documented_rules_can_be_waived(tmp_path):
    path = write(clean_tree(tmp_path), "m.md", "see AGENTS.md\n")
    waiver = _waiver("m.md", "private-ref", sha(path), match="AGENTS.md")
    report = check(tmp_path, waivers=[waiver], final=True)
    assert {"private-ref", "invalid-waiver"} <= rules(report)
    assert "invalid-waiver" in rules(check(tmp_path, waivers=[waiver]))


def test_a_pending_approval_passes_scaffold_mode_and_fails_final_mode(tmp_path):
    path = write(clean_tree(tmp_path), "m.md", "properties.transforms is null\n")
    waiver = {**_waiver("m.md", "transforms-ref", sha(path)), "approved_by": "pending: tee"}
    scaffold = check(tmp_path, waivers=[waiver])
    assert scaffold.ok and "invalid-waiver" in rules(scaffold, "warning")
    assert rules(check(tmp_path, waivers=[waiver], final=True)) == {"invalid-waiver"}


def test_an_approved_waiver_passes_final_mode(tmp_path):
    final_tree(tmp_path)
    path = write(tmp_path, "configs/m.json", '{"note": "properties.transforms was null"}\n')
    waiver = _waiver("configs/m.json", "transforms-ref", sha(path))
    report = emb.check_tree(tmp_path, final=True, waivers=[waiver])
    assert report.ok, emb.format_report(report)


@pytest.mark.parametrize(
    "entry",
    [
        "a string",
        {"path": "m.md", "rule": "transforms-ref"},
        {**_waiver("m.md", "transforms-ref", "a" * 64), "reviewed": "yes"},
        _waiver("m.md", "transforms-ref", "A" * 64),
        _waiver("m.md", "transforms-ref", "a" * 64, line=0),
        {**_waiver("m.md", "transforms-ref", "a" * 64), "count": 0},
    ],
)
def test_malformed_waivers_are_refused(tmp_path, entry):
    path = write(tmp_path, "w.json", json.dumps({"waivers": [entry]}))
    with pytest.raises(emb.InputError):
        emb.load_waivers(path)


def test_malformed_allowlists_and_receipts_are_refused(tmp_path):
    with pytest.raises(emb.InputError):
        emb.load_binary_allowlist(write(tmp_path, "a.json", '{"files": [{"path": "x"}]}'))
    with pytest.raises(emb.InputError):
        emb.load_receipt(write(tmp_path, "r.json", '{"files": [{"path": "x", "sha256": 1}]}'))
    with pytest.raises(emb.InputError):
        emb.load_waivers(write(tmp_path, "bad.json", "{not json"))


# --- embedded data, JSON and size ----------------------------------------------------------------


def test_embedded_payloads_fail(tmp_path):
    clean_tree(tmp_path)
    b64 = "QUJD" * 300
    write(tmp_path, "docs/a.md", f"![x](data:image/png;base64,{b64})\n")
    write(tmp_path, "docs/b.txt", "QUJD" * 1100 + "\n")
    notebook = {"cells": [{"cell_type": "code", "source": "x", "outputs": [{"data": {}}]}]}
    write(tmp_path, "nb.ipynb", json.dumps(notebook))
    write(tmp_path, "voxels.json", json.dumps({"v": list(range(5000))}))
    write(tmp_path, "rows.json", json.dumps({"rows": [[i] * 16 for i in range(1100)]}))
    paths = {f.path for f in of_rule(check(tmp_path), "embedded-binary")}
    assert paths == {"docs/a.md", "docs/b.txt", "nb.ipynb", "voxels.json", "rows.json"}


@pytest.mark.parametrize(
    "text",
    ['{"cells": null}', '{"cells": [null, 3, "x"]}', "[" * 100_000 + "]" * 100_000, "{not json"],
)
def test_malformed_json_is_reported_not_raised(tmp_path, text):
    write(clean_tree(tmp_path), "nb.ipynb", text)
    report = check(tmp_path)  # must not raise
    assert report.files_scanned == 7


def test_oversize_text_is_still_read_by_every_check(tmp_path):
    write(clean_tree(tmp_path), "big.md", "x" * 3000 + "\nsee CURRENT_STATE.md\n")
    report = check(tmp_path, max_text_bytes=2048)
    assert "oversize" in rules(report)
    assert "private-ref" in rules(report, "warning")


def test_text_too_large_to_hold_is_streamed_and_cannot_be_waived(tmp_path, monkeypatch):
    monkeypatch.setattr(emb, "MAX_IN_MEMORY_BYTES", 4096)
    monkeypatch.setattr(emb, "STREAM_CHUNK", 1024)
    text = "a" * 1020 + MARKER + "b" * 9000 + "\n"  # the marker straddles a chunk boundary
    path = write(clean_tree(tmp_path), "huge.txt", text)
    report = check(tmp_path, waivers=[_waiver("huge.txt", "oversize", sha(path))])
    assert {"private-marker", "uninspectable"} <= rules(report)


def test_invalid_json_fails(tmp_path):
    write(clean_tree(tmp_path), "broken.json", "{not json")
    assert rules(check(tmp_path)) == {"invalid-json"}


# --- files, links and paths ----------------------------------------------------------------------


def test_unlisted_binary_fails_and_the_allowlist_needs_the_exact_hash(tmp_path):
    blob = write(clean_tree(tmp_path), "assets/logo.png", _png())
    assert rules(check(tmp_path)) == {"binary-file"}
    good = {"assets/logo.png": {"path": "assets/logo.png", "sha256": sha(blob), "reason": "logo"}}
    assert check(tmp_path, binary_allowlist=good).ok
    bad = {"assets/logo.png": {"path": "assets/logo.png", "sha256": "f" * 64, "reason": "logo"}}
    assert "binary-file" in rules(check(tmp_path, binary_allowlist=bad))


def test_only_png_images_can_be_allowlisted(tmp_path):
    # Weights, archives and PDFs are not parsed in full, so no allowlist entry can let one ship.
    blob = write(clean_tree(tmp_path), "assets/model.pt", b"\x00\x10\x20 weights")
    hits = of_rule(check(tmp_path, binary_allowlist=_allow(tmp_path, blob)), "binary-file")
    assert hits and "only PNG images can be allowlisted" in hits[0].message


def test_an_allowlisted_image_needs_provenance_and_an_approval_for_final(tmp_path):
    final_tree(tmp_path)
    png = write(tmp_path, "docs/fig.png", _png())
    hits = of_rule(
        emb.check_tree(tmp_path, final=True, binary_allowlist=_allow(tmp_path, png)), "binary-file"
    )
    assert hits and "provenance" in hits[0].message and "approval" in hits[0].message
    approved = _allow(
        tmp_path,
        png,
        provenance="Ink probability, rendered from our model's output",
        contains_scan_pixels=False,
        approved_by="tee, 2026-12-05",
    )
    assert emb.check_tree(tmp_path, final=True, binary_allowlist=approved).ok


def test_symlinks_fail(tmp_path):
    clean_tree(tmp_path)
    try:
        (tmp_path / "data").symlink_to(tmp_path / "src")
    except OSError:
        pytest.skip("symbolic links are not available here")
    assert rules(check(tmp_path)) == {"symlink"}


@pytest.mark.parametrize(
    "rel",
    [
        "sub/.git/config",
        ".hg/store",
        "venv/lib/x.py",
        "src/demo.egg-info/PKG-INFO",
        "src/__pycache__/m.cpython-312.pyc",
        "node_modules/x/index.js",
    ],
)
def test_reserved_folders_fail(tmp_path, rel):
    write(clean_tree(tmp_path), rel, "x\n")
    assert "reserved-path" in rules(check(tmp_path))


def test_required_files_must_exist_as_regular_files(tmp_path):
    clean_tree(tmp_path)
    write(tmp_path, "WEIGHTS.json/inner.txt", "a folder, not a file\n")
    required = ("LICENSE", "WEIGHTS.json", "docs/WRITEUP.md")
    scaffold = check(tmp_path, required_files=required)
    assert scaffold.ok and rules(scaffold, "warning") == {"missing-required"}
    final = check(tmp_path, required_files=required, final=True)
    assert {f.path for f in final.errors} == {"WEIGHTS.json", "docs/WRITEUP.md"}


def test_the_default_required_list_includes_every_release_critical_file():
    assert set(emb.DEFAULT_REQUIRED_FILES) == set(release_files())


# --- license, locks and the release contract ---------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "All rights reserved.\n",
        MIT.split("THE SOFTWARE IS PROVIDED")[0],  # truncated before the warranty disclaimer
        MIT.replace("MIT License\n\n", ""),
        MIT.replace("Copyright (c) 2026", "Copyright"),
    ],
    ids=["other", "truncated", "no-title", "no-year"],
)
def test_the_license_must_be_the_complete_mit_text(tmp_path, text):
    write(clean_tree(tmp_path), "LICENSE", text)
    assert rules(check(tmp_path)) == {"license"}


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


@pytest.mark.parametrize(
    ("lock_text", "message"),
    [
        (lock("cpu").replace(_hash("pytest"), "--hash=sha256:xyz"), "malformed hash"),
        (lock("cpu").replace(_hash("pytest"), "--hash=md5:" + "0" * 32), "malformed hash"),
        (lock("cpu").replace(f" \\\n    {_hash('pytest')}", ""), "no --hash"),
        (lock("cpu") + "scipy==1.18.1 \\\n", "middle of an entry"),
        (lock("cpu") + f"numpy==2.5.5 \\\n    {_hash('n')}\n", "listed twice"),
        (lock("cpu").replace("pytest==9.2.0", "pytest==9.1.0"), "pyproject.toml pins 9.2.0"),
        (lock("cpu").replace(f"pytest==9.2.0 \\\n    {_hash('pytest')}\n", ""), "missing from"),
        (lock("cpu").replace("+cpu", "+cu126"), "wrong build"),
        (lock("cpu").replace("numpy==2.5.5", "numpy>=2.5"), "not an exact pin"),
        ("-e .\n" + lock("cpu"), "may not use -e"),
    ],
    ids=[
        "bad-digest",
        "bad-algorithm",
        "no-hash",
        "unfinished",
        "duplicate",
        "version",
        "missing",
        "cuda-torch-in-cpu-lock",
        "range",
        "editable",
    ],
)
def test_lock_files_are_validated(tmp_path, lock_text, message):
    write(clean_tree(tmp_path), "requirements/cpu.txt", lock_text)
    hits = of_rule(check(tmp_path), "unpinned-dependency")
    assert any(message in f.message for f in hits), [f.message for f in hits]


def test_the_cuda_lock_must_carry_a_cuda_torch(tmp_path):
    write(clean_tree(tmp_path), "requirements/cuda.txt", lock("cpu"))
    hits = of_rule(check(tmp_path), "unpinned-dependency")
    assert [f.path for f in hits] == ["requirements/cuda.txt"]


def test_the_real_release_pins_and_locks_pass():
    release = Path(__file__).resolve().parents[1] / "vesuvius-3d-ink-submission"
    report = emb.Report(root=str(release), mode="scaffold")
    sink = emb._Sink(report)
    pyproject = (release / "pyproject.toml").read_text(encoding="utf-8")
    pins = emb.check_pyproject("pyproject.toml", pyproject, sink)
    locks = {
        f"requirements/{name}.txt": emb.check_lock_file(
            f"requirements/{name}.txt",
            (release / "requirements" / f"{name}.txt").read_text(encoding="utf-8"),
            sink,
        )
        for name in ("cpu", "cuda")
    }
    emb._compare_locks(sink, pins, locks)
    sink.close()
    assert not report.findings, emb.format_report(report)


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        ("WEIGHTS.json", "{}"),
        ("WEIGHTS.json", json.dumps({"weights": [{**WEIGHTS["weights"][0], "sha256": "abc"}]})),
        ("WEIGHTS.json", json.dumps({"weights": [{**WEIGHTS["weights"][0], "bytes": 0}]})),
        ("WEIGHTS.json", json.dumps({"weights": [{**WEIGHTS["weights"][0], "url": "ftp://x"}]})),
        ("PUBLIC_TRAINING_DATA_MANIFEST.json", json.dumps({"schema": "other", "records": [1]})),
        ("PUBLIC_TRAINING_DATA_MANIFEST.json", json.dumps({**MANIFEST, "records": []})),
        (".python-version", "python3\n"),
    ],
)
def test_release_contract_files_are_validated(tmp_path, rel, text):
    write(final_tree(tmp_path), rel, text)
    assert "release-contract" in rules(check(tmp_path), "warning")
    assert "release-contract" in rules(check(tmp_path, final=True))


def test_placeholder_values_are_pending_in_scaffold_mode_only(tmp_path):
    weights = {"weights": [{**WEIGHTS["weights"][0], "url": "[[PLACEHOLDER: URL]]"}]}
    write(final_tree(tmp_path), "WEIGHTS.json", json.dumps(weights, indent=2))
    scaffold = check(tmp_path)
    assert scaffold.ok and not scaffold.warnings and len(scaffold.placeholders) == 1
    assert {"placeholder", "release-contract"} <= rules(check(tmp_path, final=True))


# --- scaffold versus final mode ----------------------------------------------------------------


def test_placeholders_are_listed_in_scaffold_mode_and_fail_in_final_mode(tmp_path):
    write(clean_tree(tmp_path), "README.md", "# Demo\n\n[[PLACEHOLDER: headline result]]\n")
    scaffold = check(tmp_path)
    assert scaffold.ok and len(scaffold.placeholders) == 1
    assert scaffold.placeholders[0].line == 3
    final = check(tmp_path, final=True)
    assert not final.ok and rules(final) == {"placeholder"}
    assert "RESULT: FAIL (1 errors)" in emb.format_report(final)


@pytest.mark.parametrize(
    "line",
    [
        'DATA = "D:/vesuvius_data/outputs"',
        "ROOT = r'C:\\dev\\projects\\active\\vesuvius'",
        "see /content/drive/MyDrive/stage1",
        "https://drive.google.com/file/d/1AbC/view",
        "https://docs.google.com/document/d/1AbC/edit",
        "# see EXP-20261203-MAIN-032",
        "# MAIN-024 found this",
        "see current_state.md",
        "see research_ledger.jsonl",
        "read Plan.md first",
        "per AGENTS.md section 3",
        "URL = 'https://github.com/someone/vesuvius-lab/blob/main/x.py'",
        "rebuild with the code in the vesuvius-lab repository",
    ],
)
def test_internal_references_warn_in_scaffold_mode_and_fail_in_final_mode(tmp_path, line):
    write(clean_tree(tmp_path), "src/demo/paths.py", line + "\n")
    scaffold = check(tmp_path)
    assert scaffold.ok and rules(scaffold, "warning") == {"private-ref"}
    assert rules(check(tmp_path, final=True)) == {"private-ref"}


def test_an_internal_document_name_in_a_path_fails_in_final_mode(tmp_path):
    write(clean_tree(tmp_path), "docs/current_state.md", "public text\n")
    assert rules(check(tmp_path, final=True)) == {"private-ref"}


# --- text copied from private documents ----------------------------------------------------------

LEDGER_SENTENCE = (
    "We beat the rival chain by switching to the paired face student early in the second week"
)


def _corpus(tmp_path: Path, name: str, text: str | bytes):
    return emb.load_private_corpus([write(tmp_path / "private", name, text)])


def test_twelve_words_copied_into_a_paragraph_fail(tmp_path):
    corpus = _corpus(tmp_path, "NOTES.md", f"Scope: {MARKER}\n\n{LEDGER_SENTENCE}.\n")
    tree = clean_tree(tmp_path / "release")
    write(
        tree, "docs/WRITEUP.md", f"## Method\n\nIn short, {LEDGER_SENTENCE.lower()}, as planned.\n"
    )
    hits = of_rule(check(tree, private_corpus=corpus), "private-copy")
    assert [(f.path, f.line) for f in hits] == [("docs/WRITEUP.md", 3)]


def test_a_whole_line_copied_into_code_fails(tmp_path):
    line = "Stage 1 shards use the det-one canonical frame."
    corpus = _corpus(tmp_path, "NOTES.md", f"Scope: {MARKER}\n\n- {line}\n")
    tree = clean_tree(tmp_path / "release")
    write(tree, "src/demo/model.py", f"# {line}\nX = 1\n")
    hits = of_rule(check(tree, private_corpus=corpus), "private-copy")
    assert [(f.path, f.line) for f in hits] == [("src/demo/model.py", 1)]


def test_only_marked_ledger_records_are_private(tmp_path):
    marked = {"scope": MARKER, "summary": f"Background. {LEDGER_SENTENCE}. More text."}
    public = {"scope": "PUBLIC", "summary": "A sentence that is long enough to count as corpus."}
    ledger = "\n".join(json.dumps(r) for r in (marked, public)) + "\n"
    corpus = _corpus(tmp_path, "ledger.jsonl", ledger)
    assert any(LEDGER_SENTENCE.lower().startswith(s) for s in corpus.shingles)
    assert not any("long enough to count" in s for s in corpus.shingles)
    tree = clean_tree(tmp_path / "release")
    write(tree, "docs/WRITEUP.md", f"{LEDGER_SENTENCE}.\n")
    hits = of_rule(check(tree, private_corpus=corpus), "private-copy")
    assert hits and "ledger.jsonl" in hits[0].message


def test_a_utf16_private_document_is_read(tmp_path):
    corpus = _corpus(tmp_path, "NOTES.MD", f"{MARKER}\n{LEDGER_SENTENCE}\n".encode("utf-16"))
    tree = clean_tree(tmp_path / "release")
    write(tree, "docs/WRITEUP.md", f"{LEDGER_SENTENCE}\n")
    assert "private-copy" in rules(check(tree, private_corpus=corpus))


# --- git: what pushing would publish -------------------------------------------------------------

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    out = subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "init.defaultBranch=main",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            "-c",
            "protocol.file.allow=always",
            *args,
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return out.stdout


def _repo(root: Path, *, final: bool = False) -> Path:
    (final_tree if final else clean_tree)(root)
    _git(root, "init", "-q")
    _git(root, "add", ".")
    # The folder name keeps commits apart: two repositories committed in the same second with the
    # same tree, author and message would share a commit id.
    _git(root, "commit", "-q", "-m", f"start {root.name}")
    return root


@needs_git
def test_untracked_files_are_not_published_so_they_are_not_checked(tmp_path):
    repo = _repo(tmp_path / "r")
    write(repo, "scratch.tif", TIFF)
    report = check(repo)
    assert report.ok and report.source == "git"


@needs_git
def test_a_staged_blob_is_checked_even_when_the_working_file_is_clean(tmp_path):
    repo = _repo(tmp_path / "r")
    write(repo, "docs/fig.dat", "plain text\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "fig")
    write(repo, "docs/fig.dat", TIFF)
    _git(repo, "add", "docs/fig.dat")
    write(repo, "docs/fig.dat", "plain text\n")
    hits = of_rule(check(repo), "raw-ct")
    assert [f.path for f in hits] == ["docs/fig.dat (staged)"]


@needs_git
def test_a_file_deleted_in_a_later_commit_is_still_checked(tmp_path):
    repo = _repo(tmp_path / "r")
    write(repo, "data/slice.dat", TIFF)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "oops")
    _git(repo, "rm", "-q", "data/slice.dat")
    _git(repo, "commit", "-q", "-m", "remove")
    hits = of_rule(check(repo), "raw-ct")
    assert hits and all("(in commit " in f.path for f in hits)


@needs_git
def test_other_branches_are_checked(tmp_path):
    repo = _repo(tmp_path / "r")
    _git(repo, "checkout", "-q", "-b", "side")
    write(repo, "notes.md", f"{MARKER}\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "side")
    _git(repo, "checkout", "-q", "main")
    assert "private-marker" in rules(check(repo))


@needs_git
def test_a_submodule_is_uninspectable(tmp_path):
    repo = _repo(tmp_path / "r")
    head = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{head},vendor/lib")
    _git(repo, "commit", "-q", "-m", "submodule")
    hits = of_rule(check(repo), "uninspectable")
    assert any("submodule" in f.message for f in hits)


@needs_git
def test_a_committed_symlink_fails(tmp_path):
    repo = _repo(tmp_path / "r")
    target = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=repo,
        input="/etc/passwd",
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"120000,{target},link")
    _git(repo, "commit", "-q", "-m", "link")
    assert "symlink" in rules(check(repo))


@needs_git
def test_a_shallow_clone_cannot_pass(tmp_path):
    repo = _repo(tmp_path / "r")
    write(repo, "more.md", "more\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "second")
    _git(tmp_path, "clone", "-q", "--depth", "1", repo.as_uri(), "shallow")
    hits = of_rule(check(tmp_path / "shallow"), "shared-history")
    assert hits and "shallow" in hits[0].message


@needs_git
def test_release_history_must_not_come_from_the_lab(tmp_path):
    lab = _repo(tmp_path / "lab")
    _git(tmp_path, "clone", "-q", str(lab), "cloned")
    none = emb.PrivateCorpus()  # this test is about history; the lab's files are the release's
    assert "shared-history" in rules(check(tmp_path / "cloned", lab_root=lab, private_corpus=none))
    fresh = _repo(tmp_path / "fresh")
    assert check(fresh, lab_root=lab, private_corpus=none).ok


@needs_git
def test_a_shallow_lab_cannot_prove_the_histories_apart(tmp_path):
    lab = _repo(tmp_path / "lab")
    write(lab, "more.md", "more\n")
    _git(lab, "add", ".")
    _git(lab, "commit", "-q", "-m", "second")
    _git(tmp_path, "clone", "-q", "--depth", "1", lab.as_uri(), "shallow_lab")
    fresh = _repo(tmp_path / "fresh")
    hits = of_rule(check(fresh, lab_root=tmp_path / "shallow_lab"), "shared-history")
    assert hits and "shallow" in hits[0].message


@needs_git
def test_a_lab_that_is_not_a_repository_fails_closed(tmp_path):
    fresh = _repo(tmp_path / "fresh")
    (tmp_path / "not_a_repo").mkdir()
    assert "shared-history" in rules(check(fresh, lab_root=tmp_path / "not_a_repo"))


@needs_git
def test_the_private_corpus_includes_untracked_documents_and_skips_code(tmp_path):
    lab = tmp_path / "lab"
    write(lab, "NOTES.md", f"{MARKER}\n{LEDGER_SENTENCE}\n")
    write(lab, "tool.py", f"# {MARKER}\nprint('the rival chain by switching')\n")
    write(lab, ".gitignore", "ignored/\n")
    _git(lab, "init", "-q")
    _git(lab, "add", ".")
    _git(lab, "commit", "-q", "-m", "lab")
    write(lab, "drafts/DRAFT.MD", f"{MARKER}\nA draft line that is long enough to be indexed.\n")
    corpus = emb.discover_private_corpus(lab)
    names = {Path(s).name for s in corpus.sources}
    assert names == {"NOTES.md", "DRAFT.MD"}


# --- the build receipt ---------------------------------------------------------------------------


def _receipt(tree: Path, **extra) -> dict:
    files = [
        {"path": p.relative_to(tree).as_posix(), "sha256": sha(p)}
        for p in sorted(tree.rglob("*"))
        if p.is_file()
    ]
    return {"mode": "final", "ok": True, "files": files, **extra}


def test_the_tree_must_match_its_build_receipt(tmp_path):
    tree = final_tree(tmp_path)
    receipt = _receipt(tree)
    assert emb.check_tree(tree, receipt=receipt).ok
    write(tree, "README.md", "# Demo\n\nChanged after the build.\n")
    write(tree, "extra.md", "added after the build\n")
    hits = of_rule(emb.check_tree(tree, receipt=receipt), "receipt-mismatch")
    assert {f.path for f in hits} == {"README.md", "extra.md"}


def test_a_final_check_needs_a_receipt_from_a_passing_final_build(tmp_path):
    tree = final_tree(tmp_path)
    for bad in ({"mode": "scaffold"}, {"ok": False}):
        report = emb.check_tree(tree, final=True, receipt=_receipt(tree, **bad))
        hits = of_rule(report, "receipt-mismatch")
        assert any("not from a passing --final build" in f.message for f in hits)


# --- command line --------------------------------------------------------------------------------


def test_command_line_exit_codes_and_outputs(tmp_path, capsys):
    tree = final_tree(tmp_path / "tree")
    out_json = tmp_path / "report.json"
    summary = tmp_path / "summary.md"
    argv = [str(tree), "--json", str(out_json), "--summary-md", str(summary)]
    assert emb.main(argv) == 0
    assert json.loads(out_json.read_text())["ok"] is True
    assert "embargo check passed" in summary.read_text()
    write(tree, "notes.md", f"{MARKER}\n")
    assert emb.main([str(tree)]) == 1
    assert "RESULT: FAIL" in capsys.readouterr().out
    assert emb.main([str(tmp_path / "missing")]) == 2


def test_reports_may_not_be_written_inside_the_checked_tree(tmp_path):
    tree = final_tree(tmp_path / "tree")
    assert emb.main([str(tree), "--json", str(tree / "r.json")]) == 2
    assert emb.main([str(tree), "--summary-md", str(tree / "s.md")]) == 2
    assert not (tree / "r.json").exists() and not (tree / "s.md").exists()


def test_final_mode_on_the_command_line_needs_every_input(tmp_path, capsys):
    tree = final_tree(tmp_path / "tree")
    ledger = write(tmp_path, "ledger.jsonl", "{}\n")
    receipt = write(tmp_path, "receipt.json", json.dumps(_receipt(tree)))
    full = [
        "--final",
        "--lab-root",
        str(tmp_path),
        "--receipt",
        str(receipt),
        "--private-corpus",
        str(ledger),
    ]
    for drop in ("--lab-root", "--receipt", "--private-corpus"):
        i = full.index(drop)
        assert emb.main([str(tree), *full[:i], *full[i + 2 :]]) == 2
        assert drop in capsys.readouterr().err
    missing = [*full[:-1], str(tmp_path / "missing.jsonl")]
    assert emb.main([str(tree), *missing]) == 2


def test_bad_inputs_exit_with_status_two(tmp_path):
    tree = final_tree(tmp_path / "tree")
    bad = write(tmp_path, "w.json", '{"waivers": ["x"]}')
    assert emb.main([str(tree), "--waivers", str(bad)]) == 2


def test_redaction_hides_matched_text(tmp_path, capsys):
    tree = final_tree(tmp_path / "tree")
    write(tree, "src/demo/paths.py", 'DATA = "D:/vesuvius_data/outputs"\n')
    emb.main([str(tree), "--redact"])
    assert "vesuvius_data" not in capsys.readouterr().out
    emb.main([str(tree)])
    assert "vesuvius_data" in capsys.readouterr().out


# --- the second review's reproduced bypasses, each in the reviewer's own form ---------------------


def _tip_receipt(repo: Path) -> dict:
    """A hand-written receipt that lists the files at the tip, as the reviewer wrote one."""
    files = []
    for rel in _git(repo, "ls-files", "-z").split("\0"):
        if rel:
            files.append({"path": rel, "sha256": sha(repo / rel)})
    return {"mode": "final", "ok": True, "files": files}


@needs_git
def test_review2_commit_and_tag_messages_are_checked(tmp_path):
    # Reproduced bypass 1: a commit message and an annotated tag message carrying the marker and a
    # workstation path passed --final in git mode with no finding.
    repo = final_tree(tmp_path / "r")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", f"Release {MARKER}\n\nBuilt from D:\\vesuvius_data\\outputs")
    _git(repo, "tag", "-a", "v1", "-m", f"Tagged {MARKER} from D:\\vesuvius_data\\outputs\\tree")
    commit = _git(repo, "rev-parse", "HEAD").strip()[:12]
    tag = _git(repo, "rev-parse", "v1").strip()[:12]
    report = emb.check_tree(repo, final=True)
    labels = {f"(commit {commit})", f"(tag {tag})"}
    assert labels <= {f.path for f in of_rule(report, "private-marker")}
    assert labels <= {f.path for f in of_rule(report, "private-ref") if f.severity == "error"}
    # The tag is also a ref the audited release does not have.
    assert "refs/tags/v1" in {f.path for f in of_rule(report, "release-history")}


@needs_git
def test_review2_a_marker_in_a_commit_message_fails_in_every_mode(tmp_path):
    repo = clean_tree(tmp_path / "r")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", f"notes {MARKER.lower()}")
    assert rules(check(repo)) == {"private-marker"}


@needs_git
def test_review2_final_mode_cannot_skip_the_history_or_the_required_files(tmp_path, capsys):
    # Reproduced bypass 2: `TREE --final --no-git --require --lab-root LAB --receipt R
    # --private-corpus P` passed a repository with a marked file in an earlier commit, using a
    # hand-written receipt of the one file at the tip; a bare --require dropped the required files.
    repo = tmp_path / "tree"
    write(repo, "notes.md", f"{MARKER}\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "notes")
    _git(repo, "rm", "-q", "notes.md")
    write(repo, "README.md", "# Demo\n\nPublic text only.\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "clean up")
    lab = _repo(tmp_path / "lab")
    corpus = write(tmp_path, "private/notes.md", "A private note.\n")
    receipt = write(tmp_path, "receipt.json", json.dumps(_tip_receipt(repo)))
    reviewers = [
        str(repo),
        "--final",
        "--no-git",
        "--require",
        "--lab-root",
        str(lab),
        "--receipt",
        str(receipt),
        "--private-corpus",
        str(corpus),
    ]
    with pytest.raises(SystemExit) as stopped:  # --require now needs at least one path
        emb.main(reviewers)
    assert stopped.value.code == 2
    capsys.readouterr()
    without_require = [a for a in reviewers if a != "--require"]
    approved = ["--receipt-sha256", sha(receipt)]
    assert emb.main([*without_require, *approved]) == 2
    assert "--no-git" in capsys.readouterr().err
    in_git_mode = [a for a in without_require if a != "--no-git"]
    assert emb.main([*in_git_mode, *approved]) == 2  # the reviewer's receipt names no lab commit
    assert "does not name the lab commit" in capsys.readouterr().err
    # A receipt forged to name the lab's commit gets as far as the scan, and fails it.
    forged = {**_tip_receipt(repo), "lab": {"commit": _git(lab, "rev-parse", "HEAD").strip()}}
    receipt.write_text(json.dumps(forged))
    assert emb.main([*in_git_mode, "--receipt-sha256", sha(receipt)]) == 1
    out = capsys.readouterr().out
    assert "private-marker" in out and "(in commit " in out  # the earlier commit is read
    assert "receipt-mismatch" in out  # a hand-written receipt is not a build receipt
    assert "missing-required" in out  # the fixed required set always applies


def test_review2_require_adds_to_the_required_files(tmp_path, capsys):
    tree = clean_tree(tmp_path / "tree")
    assert emb.main([str(tree), "--no-git", "--require", "docs/extra.md"]) == 0
    out = capsys.readouterr().out
    assert "docs/extra.md" in out and "WEIGHTS.json" in out  # both missing, both reported


UNMARKED_LAB_DOCUMENTS = {
    "NOW.md": "Now: the paired face student trains on the third shard bank while the moat holds.",
    "PLAN.md": "Plan: freeze the weights on the thirtieth and rehearse the release two days later.",
    "research/FINDINGS.md": (
        "- The paired face student beat the frozen teacher by four points once the moat margin "
        "was widened to seven thousand slices ([MAIN-412](ledger.jsonl#L412))."
    ),
    "docs/history/README.md": "History: the first student overfit the low slices of one scroll.",
    "docs/data-map.md": "Data map: shard banks live beside the outputs, one folder per stage run.",
    "docs/prize-rules.md": "Rules as we read them: the reserved top third stays untouched by any run.",
    "HISTORY.md": "Long history of every run, kept for the team and never for the public release.",
}
FINDINGS_PASTED = (
    "The paired face student beat the frozen teacher by four points once the moat margin was "
    "widened to seven thousand slices."
)


@needs_git
def test_review2_unmarked_lab_documents_are_private(tmp_path):
    # Reproduced bypass 3: discovery indexed only files that carry the marker, so a line of
    # research/FINDINGS.md, its ledger link removed, pasted into the write-up passed --final.
    lab = tmp_path / "lab"
    for rel, text in UNMARKED_LAB_DOCUMENTS.items():
        write(lab, rel, f"# {Path(rel).stem}\n\n{text}\n")
    write(lab, "src/demo/tool.py", "print('code is not a document')\n")
    write(lab, "LICENSE", MIT)
    _git(lab, "init", "-q")
    _git(lab, "add", ".")
    _git(lab, "commit", "-q", "-m", "lab")
    corpus = emb.discover_private_corpus(lab)
    assert {r["path"] for r in corpus.records} == set(UNMARKED_LAB_DOCUMENTS)
    assert not any(MARKER in (lab / rel).read_text() for rel in UNMARKED_LAB_DOCUMENTS)

    tree = final_tree(tmp_path / "tree")
    write(tree, "docs/WRITEUP.md", f"# Method\n\n{FINDINGS_PASTED}\n")
    hits = of_rule(emb.check_tree(tree, final=True, private_corpus=corpus), "private-copy")
    assert hits and hits[0].path == "docs/WRITEUP.md" and hits[0].severity == "error"
    assert "research/FINDINGS.md" in hits[0].message
    # A shipped lab file is public by definition, so it is left out of the corpus.
    shipped = emb.discover_private_corpus(lab, exclude=["research/FINDINGS.md"])
    assert "research/FINDINGS.md" not in {r["path"] for r in shipped.records}


def test_a_public_url_shared_with_a_private_document_is_not_a_copy(tmp_path):
    # The open-data URL of a volume appears in lab configs and in the README: a URL is an
    # identifier, not prose, so it never counts as copied text, and no run of words crosses it.
    url = "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV.zarr"
    corpus = emb.PrivateCorpus()
    corpus.add_document(json.dumps({"uri": url}).encode(), "manifest.json", "configs/m.json")
    sentence = (
        "the paired face student beat the frozen teacher by four points on the held out fragment"
    )
    corpus.add_document(f"{sentence}\n".encode(), "NOTES.md", "NOTES.md")
    tree = clean_tree(tmp_path)
    write(tree, "docs/USAGE.md", f"# Usage\n\nVOLUME={url}\n\nRead {url} with any reader.\n")
    assert check(tree, private_corpus=corpus).ok
    # Text around a URL is still matched on each side of it.
    write(tree, "docs/USAGE.md", f"# Usage\n\nSee {url}: {sentence}.\n")
    hits = of_rule(check(tree, private_corpus=corpus), "private-copy")
    assert hits and "NOTES.md" in hits[0].message
