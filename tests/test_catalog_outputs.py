"""Tests for scripts/catalog_outputs.py (read-only catalog of the data drive's outputs)."""

from __future__ import annotations

import importlib.util
import json
import os
from datetime import UTC, datetime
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
        ("stage1_prep_20261204", "3D Ink ($150K, current)"),
        ("stage1_wiring_check_20261205", "3D Ink ($150K, current)"),
        ("stage1_baseline_20261205", "3D Ink ($150K, current)"),
        ("public_training_manifest_20261205", "3D Ink ($150K, current)"),
        ("ink3d_blind_dryrun_standin_20261205", "3D Ink ($150K, current)"),
        ("workstream_c_review_20261205", "3D Ink ($150K, current)"),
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
        ("_archive_nov21_30", "Records, reports and operations"),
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
    _touch(outputs / "prize_3d_ink_2027" / "a" / "receipt.json", b"x" * 2048, datetime(2026, 12, 2, 12, tzinfo=UTC))
    _touch(outputs / "prize_3d_ink_2027" / "b.png", b"y" * 10, datetime(2026, 12, 3, 12, tzinfo=UTC))
    _touch(outputs / "rp1-20261124" / "pack.json", b"{}", datetime(2026, 11, 24, 12, tzinfo=UTC))
    _touch(outputs / "rp1-20261124-codex-audit" / "audit.md", b"ok", datetime(2026, 11, 25, 12, tzinfo=UTC))
    _touch(outputs / "loose_notes.md", b"hello", datetime(2026, 11, 30, 12, tzinfo=UTC))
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


def test_dates_are_utc_and_docs_and_empty_folders_count(cat: ModuleType, tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    # 02:00 UTC on 3 December is still 2 December in New York: the catalog must say 3 December.
    _touch(outputs / "stage0_late" / "r.json", b"{}", datetime(2026, 12, 3, 2, tzinfo=UTC))
    empty = outputs / "w15_empty"
    empty.mkdir(parents=True)
    ts = datetime(2026, 12, 1, 12, tzinfo=UTC).timestamp()
    os.utime(empty, (ts, ts))
    repo = tmp_path / "repo"
    (repo / "research").mkdir(parents=True)
    (repo / "NOW.md").write_text("See stage0_late for the receipt.", encoding="utf-8")
    (repo / "research" / "FINDINGS.md").write_text("stage0_late and w15_empty", encoding="utf-8")

    text = cat.build_catalog(outputs, tmp_path / "no-ledger.jsonl", repo)

    assert "| `stage0_late` | 2026-12-03 | 2 B | 1 | now, findings |" in text
    assert "| `w15_empty` | 2026-12-01 | 0 B | 0 | findings |" in text
    assert "Dates are UTC." in text
    assert "could not be read" not in text


def test_unreadable_files_are_counted_not_hidden(
    cat: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outputs = tmp_path / "outputs"
    when = datetime(2026, 12, 2, 12, tzinfo=UTC)
    _touch(outputs / "stage0_x" / "ok.json", b"1234", when)
    _touch(outputs / "stage0_x" / "locked.bin", b"secret", when)
    real_stat = os.stat

    def fake_stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        if str(path).endswith("locked.bin"):
            raise PermissionError(13, "Access is denied", str(path))
        return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cat.os, "stat", fake_stat)
    text = cat.build_catalog(outputs, tmp_path / "no-ledger.jsonl", tmp_path)
    assert "| `stage0_x` | 2026-12-02 | 4 B | 1 (1 unreadable) |" in text
    assert "**1 files or folders could not be read**" in text


def test_default_data_root_follows_env_then_storage_config(
    cat: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "storage.toml"
    config.write_text('[storage]\ndata_root = "E:/elsewhere"\n', encoding="utf-8")
    monkeypatch.delenv("VESUVIUS_DATA_DIR", raising=False)
    assert cat.default_data_root(config) == Path("E:/elsewhere")
    monkeypatch.setenv("VESUVIUS_DATA_DIR", str(tmp_path / "data"))
    assert cat.default_outputs() == tmp_path / "data" / "outputs"


def test_main_writes_the_catalog(cat: ModuleType, tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    _touch(outputs / "plates-x" / "a.png", b"png", datetime(2026, 11, 24, 12, tzinfo=UTC))
    catalog = tmp_path / "docs" / "c.md"
    args = ["--outputs", str(outputs), "--catalog", str(catalog)]
    assert cat.main([*args, "--ledger", str(tmp_path / "none.jsonl")]) == 0
    text = catalog.read_text(encoding="utf-8")
    assert text.startswith("# Outputs catalog")
    assert "| `plates-x` | 2026-11-24 | 3 B | 1 |" in text


def test_main_reports_missing_outputs(cat: ModuleType, tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    assert cat.main(["--outputs", str(missing), "--catalog", str(tmp_path / "c.md")]) == 2
    assert not (tmp_path / "c.md").exists()
