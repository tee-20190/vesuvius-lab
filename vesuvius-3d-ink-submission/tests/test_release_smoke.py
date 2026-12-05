"""Smoke tests for the released repository: it is complete, it imports, and its guard rails hold.

These run on CPU in a few seconds, after `pip install --no-deps --no-build-isolation -e .`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "src" / "vesuvius_lab"
SKIP_PARTS = {".venv", "venv", "build", "dist", "__pycache__"}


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


def test_weights_pointer_is_well_formed() -> None:
    data = json.loads((ROOT / "WEIGHTS.json").read_text(encoding="utf-8"))
    assert data["weights"], "WEIGHTS.json lists no weights"
    for entry in data["weights"]:
        for key in ("name", "url", "sha256", "license"):
            assert entry.get(key), f"WEIGHTS.json entry lacks {key}"
        sha = entry["sha256"]
        assert sha.startswith("[[PLACEHOLDER") or re.fullmatch(r"[0-9a-f]{64}", sha), sha


@pytest.mark.skipif(
    not (ROOT / "scripts" / "predict_z_roi.py").is_file(),
    reason="the inference script is not in this build yet",
)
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
