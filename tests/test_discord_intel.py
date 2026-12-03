"""Unit tests for vesuvius_lab.discord_intel (stdlib-only, zero torch)."""

from __future__ import annotations

import json
from pathlib import Path

from vesuvius_lab.discord_intel import (
    classify_channel_priority,
    get_intel_stats,
    ingest_discord_payload,
    is_known_organizer,
    rebuild_fts_index,
    search_intel,
)


def test_classify_channel_priority() -> None:
    assert classify_channel_priority("3d-ink-detection", "Research") == "tier1_goldmine"
    assert classify_channel_priority("announcements", "Info") == "tier1_goldmine"
    assert classify_channel_priority("vc3d-dev", "Software") == "tier1_goldmine"
    assert classify_channel_priority("first-letters", "Prizes") == "tier1_goldmine"
    assert classify_channel_priority("papyrology", "Community") == "tier2_watch"
    assert classify_channel_priority("off-topic", "Lounge") == "tier3_other"


def test_is_known_organizer() -> None:
    assert is_known_organizer("pmh47")
    assert is_known_organizer("Paul Henderson")
    assert is_known_organizer("sean")
    assert is_known_organizer("Stephen Parsons")
    assert not is_known_organizer("random_competitor_42")


def test_ingest_dedup_watermarks_and_fts_search(tmp_path: Path) -> None:
    payload = {
        "guild_id": "1079907749569237093",
        "server_name": "Vesuvius Challenge",
        "channels": [
            {
                "channel_id": "1001",
                "name": "3d-ink-detection",
                "category": "Research",
                "url": "https://discord.com/channels/1079907749569237093/1001",
            },
            {
                "channel_id": "1002",
                "name": "off-topic",
                "category": "Lounge",
                "url": "https://discord.com/channels/1079907749569237093/1002",
            },
        ],
        "messages": [
            {
                "channel_id": "1001",
                "channel_name": "3d-ink-detection",
                "message_id": "500001",
                "author": "pmh47",
                "timestamp": "2026-12-02T14:33:00Z",
                "content": "DINOVOL checkpoints are exempt for the 3D ink prize https://huggingface.co/scrollprize",
            },
            {
                "channel_id": "1001",
                "channel_name": "3d-ink-detection",
                "message_id": "500002",
                "author": "alice_ml",
                "timestamp": "2026-12-02T15:00:00Z",
                "content": "Testing 256^3 crops on PHerc0211 lower thirds.",
            },
        ],
    }

    res1 = ingest_discord_payload(tmp_path, payload)
    assert res1["channels_total"] == 2
    assert res1["tier1_channels"] == 1
    assert res1["messages_added"] == 2
    assert res1["messages_total"] == 2

    # Second ingestion of identical payload must add zero duplicates.
    res2 = ingest_discord_payload(tmp_path, payload)
    assert res2["messages_added"] == 0
    assert res2["messages_total"] == 2

    channels_json = json.loads((tmp_path / "channels.json").read_text(encoding="utf-8"))
    assert channels_json["channels"]["1001"]["last_message_id"] == "500002"
    assert channels_json["channels"]["1001"]["message_count"] == 2

    # Add a mock GitHub item and rebuild index to test dual-source FTS5 search.
    gh_row = {
        "record_id": "pr:2836",
        "kind": "pr",
        "number_or_path": "#2836",
        "title": "scrollprize.org: 3D ink prize allows DINOVOL",
        "state": "MERGED",
        "author": "pmh47",
        "updated_at": "2026-12-02T00:27:18Z",
        "url": "https://github.com/ScrollPrize/villa/pull/2836",
        "body": "Allow DINOVOL checkpoints.",
        "comments_text": "",
        "files": ["scrollprize.org/docs/34_prizes.md"],
    }
    (tmp_path / "github_items.jsonl").write_text(json.dumps(gh_row) + "\n", encoding="utf-8")
    rebuild_fts_index(tmp_path)

    all_hits = search_intel(tmp_path, "DINOVOL", source="all")
    assert {h["source"] for h in all_hits} == {"discord", "github"}

    org_hits = search_intel(tmp_path, "DINOVOL", source="discord", organizer_only=True)
    assert len(org_hits) == 1
    assert org_hits[0]["author"] == "pmh47"
    assert org_hits[0]["links"] == ["https://huggingface.co/scrollprize"]

    # Punctuation-heavy query should fall back cleanly to LIKE without crashing FTS5.
    punct_hits = search_intel(tmp_path, "256^3", source="discord")
    assert len(punct_hits) == 1
    assert punct_hits[0]["author"] == "alice_ml"

    # Literal '%' must not act as an unescaped SQL wildcard matching unrelated rows.
    assert search_intel(tmp_path, "%", source="discord") == []

    # U+2028 line separator inside content must survive JSONL round-trips intact.
    u2028_payload = {
        "messages": [
            {
                "channel_id": "1001",
                "channel_name": "3d-ink-detection",
                "message_id": "500003",
                "author": "alice_ml",
                "timestamp": "2026-12-02T15:05:00Z",
                "content": "line one\u2028line two 10% gain",
            }
        ]
    }
    res3 = ingest_discord_payload(tmp_path, u2028_payload)
    assert res3["messages_added"] == 1
    pct_hits = search_intel(tmp_path, "10%", source="discord")
    assert len(pct_hits) == 1
    assert pct_hits[0]["record_id"] == "msg:500003"

    stats = get_intel_stats(tmp_path)
    assert stats["discord_messages_total"] == 3
    assert stats["discord_organizer_messages"] == 1
    assert stats["github_items_total"] == 1
    assert stats["sqlite_exists"] is True
