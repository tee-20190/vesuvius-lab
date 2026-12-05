"""Tests for scripts/catalog_outputs.py (read-only catalog of the data drive's outputs)."""

from __future__ import annotations

import importlib.util
import json
import os
from datetime import datetime
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "catalog_outputs.py"


@pytest.fixture(scope="module")
def cat() -> ModuleType:
    spec = importlib.util.spec_from_file_location("catalog_outputs_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("name", "track"),
    [
        ("prize_3d_ink_2027", "3D Ink ($150K, current)"),
        ("stage0_20261203", "3D Ink ($150K, current)"),
        ("trackb-grown-patches-read-20261127", "Surface tools and known-answer checks"),
        ("lead-expand-pherc0826-ct17-20261128", "First Letters: growing, screening and reading"),
        ("fast_triage_wave9_20261129", "First Letters: blind review waves"),
        ("w15_pherc0483b_20261202", "First Letters: blind review waves"),
        ("detector-ml-v2-20261128", "Detector training and diagnostics"),
        ("dec_entry_b_verify_20261130", "December $20K entries"),
        ("paris4_title_hunt_20261130", "Paris 4 title hunt"),
        ("p1-stress-census-20261126-c14ea4c", "Relief3D, Phase 1 and audits (24 to 26 Nov)"),
        ("stage1_v6_neon_audit_20261123", "Stage 1, HerculeX, U5 and early hunts (21 to 24 Nov)"),
        ("drive-mirror-20261124", "Records, reports and operations"),
        ("something-new", "Other"),
    ],
)
def test_classify(cat: ModuleType, name: str, track: str) -> None:
    assert cat.classify(name) == track


def _touch(path: Path, data: bytes, when: datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    ts = when.timestamp()
    os.utime(path, (ts, ts))


def test_build_catalog_is_read_only_and_deterministic(cat: ModuleType, tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    _touch(outputs / "prize_3d_ink_2027" / "a" / "receipt.json", b"x" * 2048, datetime(2026, 12, 2, 9))
    _touch(outputs / "prize_3d_ink_2027" / "b.png", b"y" * 10, datetime(2026, 12, 3, 9))
    _touch(outputs / "rp1-20261124" / "pack.json", b"{}", datetime(2026, 11, 24, 9))
    _touch(outputs / "rp1-20261124-codex-audit" / "audit.md", b"ok", datetime(2026, 11, 25, 9))
    _touch(outputs / "loose_notes.md", b"hello", datetime(2026, 11, 30, 9))
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({"id": "EXP-1", "artifact_paths": ["D:\\vesuvius_data\\outputs\\rp1-20261124\\x"]})
        + "\n",
        encoding="utf-8",
    )
    before = sorted((p.relative_to(outputs), p.stat().st_mtime) for p in outputs.rglob("*"))

    text = cat.build_catalog(outputs, ledger, tmp_path)

    after = sorted((p.relative_to(outputs), p.stat().st_mtime) for p in outputs.rglob("*"))
    assert before == after  # nothing written, nothing touched
    assert cat.build_catalog(outputs, ledger, tmp_path) == text
    assert "3 folders and 1 loose files" in text
    assert "| `prize_3d_ink_2027` | 2026-12-03 | 2.0 KB | 2 |" in text
    # The ledger cites rp1-20261124 only, not the longer folder name that starts the same way.
    assert "| `rp1-20261124` | 2026-11-24 | 2 B | 1 | [1](../research/INDEX.md#EXP-1) |" in text
    assert "| `rp1-20261124-codex-audit` | 2026-11-25 | 2 B | 1 |  |" in text
    assert "| `loose_notes.md` | 2026-11-30 | 5 B |" in text


def test_main_reports_missing_outputs(cat: ModuleType, tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    assert cat.main(["--outputs", str(missing), "--catalog", str(tmp_path / "c.md")]) == 2
    assert not (tmp_path / "c.md").exists()
