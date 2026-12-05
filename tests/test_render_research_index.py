"""Tests for scripts/render_research_index.py and the committed research ledger."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "render_research_index.py"


@pytest.fixture(scope="module")
def rri() -> ModuleType:
    spec = importlib.util.spec_from_file_location("render_research_index_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entry(eid: str, **over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": eid,
        "date_utc": "2026-12-01",
        "track": "prize_3d_ink",
        "status": "PROVEN_WIN",
        "scope": "PUBLIC_SAFE",
        "model_owner": "Codex",
        "title": f"title {eid}",
        "key_metrics": "AP=0.5",
        "operational_rule": "keep going",
        "artifact_paths": ["D:\\vesuvius_data\\outputs\\x\\receipt.json"],
    }
    base.update(over)
    return base


def _write(path: Path, entries: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


def test_render_groups_by_status_and_keeps_superseded(rri: ModuleType, tmp_path: Path) -> None:
    ledger_path = _write(
        tmp_path / "ledger.jsonl",
        [
            _entry("EXP-A", status="FALSIFIED_DEAD_END", title="pipe | in title"),
            _entry("EXP-B", status="VERIFIED_BREAKTHROUGH", date_utc="2026-12-02"),
            _entry("EXP-C", date_utc="2026-12-03", supersedes=["EXP-B"], scope="PRIVATE_INTERNAL"),
        ],
    )
    ledger = rri.read_ledger(ledger_path)
    assert ledger.superseded_by == {"EXP-B": ["EXP-C"]}
    assert [e["id"] for e in ledger.live()] == ["EXP-A", "EXP-C"]

    text = rri.render_index(ledger)
    assert "3 entries from 2026-12-01 to 2026-12-03: 2 current and 1 superseded." in text
    assert "1 are marked `PRIVATE_INTERNAL`" in text
    assert "pipe \\| in title" in text
    assert '<a id="EXP-B"></a>' in text
    assert "VERIFIED_BREAKTHROUGH (counted as PROVEN_WIN)" in text
    assert "- **Superseded by:** [EXP-C](#EXP-C)" in text
    assert "- **Supersedes:** [EXP-B](#EXP-B)" in text
    dead_ends = text.index("## Dead ends: do not repeat")
    wins = text.index("## Results that held up")
    retired = text.index("## Superseded entries")
    assert dead_ends < text.index("### EXP-A:") < wins < text.index("### EXP-C:") < retired
    assert text.index("### EXP-B:") > retired
    assert rri.render_index(ledger) == text  # deterministic


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", "not valid JSON"),
        ('{"id": "EXP-X"}', "missing"),
    ],
)
def test_read_ledger_rejects_bad_lines(
    rri: ModuleType, tmp_path: Path, line: str, message: str
) -> None:
    path = tmp_path / "ledger.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(rri.LedgerError, match=message):
        rri.read_ledger(path)


def test_read_ledger_rejects_duplicates_and_unknown_supersedes(
    rri: ModuleType, tmp_path: Path
) -> None:
    dup = _write(tmp_path / "dup.jsonl", [_entry("EXP-A"), _entry("EXP-A")])
    with pytest.raises(rri.LedgerError, match="duplicate id EXP-A"):
        rri.read_ledger(dup)
    unknown = _write(tmp_path / "unknown.jsonl", [_entry("EXP-A", supersedes=["EXP-Z"])])
    with pytest.raises(rri.LedgerError, match="supersedes unknown id EXP-Z"):
        rri.read_ledger(unknown)


def test_read_ledger_rejects_supersedes_cycles(rri: ModuleType, tmp_path: Path) -> None:
    pair = _write(
        tmp_path / "pair.jsonl",
        [_entry("EXP-A", supersedes=["EXP-B"]), _entry("EXP-B", supersedes=["EXP-A"])],
    )
    with pytest.raises(rri.LedgerError, match="supersedes cycle EXP-A -> EXP-B -> EXP-A"):
        rri.read_ledger(pair)
    ring = _write(
        tmp_path / "ring.jsonl",
        [
            _entry("EXP-A", supersedes=["EXP-C"]),
            _entry("EXP-B", supersedes=["EXP-A"]),
            _entry("EXP-C", supersedes=["EXP-B"]),
        ],
    )
    with pytest.raises(rri.LedgerError, match="supersedes cycle"):
        rri.read_ledger(ring)
    # A chain is fine: C retires B, which retired A.
    chain = _write(
        tmp_path / "chain.jsonl",
        [
            _entry("EXP-A"),
            _entry("EXP-B", supersedes=["EXP-A"]),
            _entry("EXP-C", supersedes=["EXP-B"]),
        ],
    )
    assert [e["id"] for e in rri.read_ledger(chain).live()] == ["EXP-C"]


def test_corrects_flags_an_entry_without_retiring_it(rri: ModuleType, tmp_path: Path) -> None:
    path = _write(
        tmp_path / "ledger.jsonl",
        [_entry("EXP-A"), _entry("EXP-B", status="BLOCKER_FOUND", corrects=["EXP-A"])],
    )
    ledger = rri.read_ledger(path)
    assert ledger.corrected_by == {"EXP-A": ["EXP-B"]}
    assert [e["id"] for e in ledger.live()] == ["EXP-A", "EXP-B"]
    text = rri.render_index(ledger)
    assert "- **Corrected by:** [EXP-B](#EXP-B) (read it together with this entry)" in text
    assert "- **Corrects:** [EXP-A](#EXP-A)" in text
    assert "- **corrects:**" not in text  # not repeated as an extra field
    bad = _write(tmp_path / "bad.jsonl", [_entry("EXP-A", corrects=["EXP-Z"])])
    with pytest.raises(rri.LedgerError, match="corrects unknown id EXP-Z"):
        rri.read_ledger(bad)
    wrong_type = _write(tmp_path / "type.jsonl", [_entry("EXP-A", corrects="EXP-B")])
    with pytest.raises(rri.LedgerError, match="corrects must be a list of ids"):
        rri.read_ledger(wrong_type)


def test_contents_links_keep_underscores_like_github(rri: ModuleType, tmp_path: Path) -> None:
    assert rri._slug("Other entries (WEIRD_STATUS)") == "other-entries-weird_status"
    assert rri._slug("Dead ends: do not repeat") == "dead-ends-do-not-repeat"
    path = _write(tmp_path / "ledger.jsonl", [_entry("EXP-A", status="WEIRD_STATUS")])
    text = rri.render_index(rri.read_ledger(path))
    assert "[Other entries (WEIRD_STATUS)](#other-entries-weird_status) (1)" in text
    assert "## Other entries (WEIRD_STATUS)" in text


def test_default_data_root_follows_env_then_storage_config(
    rri: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "storage.toml"
    config.write_text('[storage]\ndata_root = "E:/elsewhere"\n', encoding="utf-8")
    monkeypatch.delenv("VESUVIUS_DATA_DIR", raising=False)
    assert rri.default_data_root(config) == Path("E:/elsewhere")
    assert rri.default_data_root(tmp_path / "missing.toml") == Path("D:/vesuvius_data")
    monkeypatch.setenv("VESUVIUS_DATA_DIR", str(tmp_path / "data"))
    assert rri.default_data_root(config) == tmp_path / "data"


def test_unreadable_drive_copy_only_warns(
    rri: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger_path = _write(tmp_path / "ledger.jsonl", [_entry("EXP-A")])
    damaged = tmp_path / "drive.jsonl"
    damaged.write_bytes(b'{"id": "EXP-A"}\n\xff\xfe\x00 not utf-8\n')
    index_path = tmp_path / "INDEX.md"
    common = ["--ledger", str(ledger_path), "--index", str(index_path)]
    common += ["--compare-with", str(damaged)]
    assert rri.main(common) == 0
    assert rri.main([*common, "--check"]) == 0
    assert "warning: could not read" in capsys.readouterr().err


def test_check_mode_and_drive_comparison(
    rri: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger_path = _write(tmp_path / "ledger.jsonl", [_entry("EXP-A")])
    drive_copy = _write(tmp_path / "drive.jsonl", [_entry("EXP-A"), _entry("EXP-NEW")])
    index_path = tmp_path / "INDEX.md"
    common = ["--ledger", str(ledger_path), "--index", str(index_path)]
    common += ["--compare-with", str(drive_copy)]

    assert rri.main([*common, "--check"]) == 1  # no index yet
    assert rri.main(common) == 0
    err = capsys.readouterr().err
    assert "1 entries in" in err and "EXP-NEW" in err
    assert rri.main([*common, "--check"]) == 0
    index_path.write_text(index_path.read_text(encoding="utf-8") + "edited\n", encoding="utf-8")
    assert rri.main([*common, "--check"]) == 1


def test_committed_index_matches_committed_ledger(rri: ModuleType, tmp_path: Path) -> None:
    """The committed INDEX.md must be regenerated whenever the ledger changes."""
    ledger = rri.read_ledger(rri.LEDGER_PATH)
    committed = rri.INDEX_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert committed == rri.render_index(ledger), (
        "research/INDEX.md is stale: run `uv run python scripts/render_research_index.py`"
    )
