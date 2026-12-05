"""Smoke tests for the released repository: it is complete, it imports, and its guard rails hold.

These run on CPU in a few seconds, after `pip install --no-deps --no-build-isolation -e .`. Set
VESUVIUS_RELEASE_STRICT=1 (the release's CI does) to treat every missing file, placeholder or
unfinished weights entry as a failure instead of a skip; `conftest.py` then also fails the run on
any skipped test and on any required end-to-end test that did not run and pass.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "src" / "vesuvius_lab"
SKIP_PARTS = {".venv", "venv", "build", "dist", "__pycache__", ".git"}
STRICT = os.environ.get("VESUVIUS_RELEASE_STRICT") == "1"
PLACEHOLDER = "[[" + "PLACEHOLDER"
SHA256 = re.compile(r"[0-9a-f]{64}")
REQUIRED_FILES = (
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


def _pending(value: object) -> bool:
    """A value still to be filled in (null or a placeholder): allowed while scaffolding, a failure
    in strict mode."""
    return not STRICT and (
        value is None or (isinstance(value, str) and value.startswith(PLACEHOLDER))
    )


def test_every_required_file_is_present() -> None:
    missing = [rel for rel in REQUIRED_FILES if not (ROOT / rel).is_file()]
    if missing and not STRICT:
        pytest.skip(f"scaffold build, still missing: {', '.join(missing)}")
    assert not missing, f"missing release files: {missing}"


def test_no_placeholder_is_left_in_strict_mode() -> None:
    if not STRICT:
        pytest.skip("placeholders are allowed while scaffolding")
    left = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and not SKIP_PARTS.intersection(path.relative_to(ROOT).parts):
            text = path.read_bytes().decode("utf-8", errors="ignore")
            if PLACEHOLDER in text and path.name != "test_release_smoke.py":
                left.append(path.relative_to(ROOT).as_posix())
    assert not left, f"placeholders left in {left}"


def _shipped_modules() -> list[str]:
    return sorted(p.stem for p in PACKAGE_DIR.glob("*.py") if p.stem != "__init__")


def test_every_python_file_compiles() -> None:
    for py in sorted(ROOT.rglob("*.py")):
        if SKIP_PARTS.intersection(py.relative_to(ROOT).parts):
            continue
        compile(py.read_text(encoding="utf-8"), str(py), "exec")


@pytest.mark.parametrize("name", _shipped_modules())
def test_every_module_imports(name: str) -> None:
    importlib.import_module(f"vesuvius_lab.{name}")


def test_reserved_region_manifest_matches_its_pinned_hash() -> None:
    from vesuvius_lab import ink3d_firewall as fw

    path = ROOT / "configs" / "gp_top_third_holdout.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == fw.EXPECTED_HOLDOUT_MANIFEST_SHA256
    fw.HoldoutFirewall()  # loads the manifest and verifies the hash again


@pytest.mark.parametrize(
    ("edge_voxels", "pitch_um", "legal"),
    [
        (256, 9.362, True),  # 2.397 mm
        (256, 8.64, True),  # 2.212 mm
        (257, 9.362, False),  # more than 256 voxels
        (256, 9.77, False),  # 2.501 mm
    ],
)
def test_crops_over_the_prize_limit_are_refused(
    edge_voxels: int, pitch_um: float, legal: bool
) -> None:
    from vesuvius_lab import ink3d_firewall as fw

    guard = fw.HoldoutFirewall()
    if legal:
        guard.assert_inference_crop_legal((edge_voxels,) * 3, pitch_um)
    else:
        with pytest.raises(fw.HoldoutViolationError):
            guard.assert_inference_crop_legal((edge_voxels,) * 3, pitch_um)


WEIGHTS_CHECKS = {
    "name": lambda v: isinstance(v, str) and bool(v.strip()),
    "url": lambda v: isinstance(v, str) and re.fullmatch(r"https://\S+", v) is not None,
    "sha256": lambda v: isinstance(v, str) and SHA256.fullmatch(v) is not None,
    "bytes": lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0,
    "license": lambda v: isinstance(v, str) and bool(v.strip()),
    "training_receipt_sha256": lambda v: isinstance(v, str) and SHA256.fullmatch(v) is not None,
    "frozen_inference_config_sha256": lambda v: (
        isinstance(v, str) and SHA256.fullmatch(v) is not None
    ),
}


def test_weights_pointer_is_complete() -> None:
    data = json.loads((ROOT / "WEIGHTS.json").read_text(encoding="utf-8"))
    assert isinstance(data.get("weights"), list) and data["weights"], "WEIGHTS.json lists none"
    for i, entry in enumerate(data["weights"]):
        for key, valid in WEIGHTS_CHECKS.items():
            value = entry.get(key)
            if _pending(value):
                continue
            assert valid(value) and PLACEHOLDER not in str(value), f"weights[{i}].{key}: {value!r}"


def test_training_data_manifest_is_well_formed() -> None:
    path = ROOT / "PUBLIC_TRAINING_DATA_MANIFEST.json"
    if not path.is_file() and not STRICT:
        pytest.skip("the training-data manifest is not in this build yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data.get("schema") == "vesuvius_public_training_data_manifest/v1"
    assert isinstance(data.get("records"), list) and data["records"]
    assert data.get("contains_ct_bytes") is False


def test_inference_dependencies_are_installed() -> None:
    # The end-to-end inference tests skip without them; a release install must never skip them.
    for name in ("torch", "zarr", "numcodecs"):
        importlib.import_module(name)


def test_inference_script_prints_its_help() -> None:
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "predict_z_roi.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "--volume" in out.stdout
