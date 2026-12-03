"""Sanctioned Vesuvius Discord + ScrollPrize/villa GitHub FTS5 Intelligence Engine."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vesuvius_lab.storage import load_storage_config

TIER1_KEYWORDS = (
    "announce",
    "prize",
    "3d-ink",
    "ink",
    "segment",
    "vc3d",
    "villa",
    "software",
    "spiral",
    "unwrap",
    "open-problem",
    "general",
    "help",
    "dev",
    "model",
    "dataset",
)
TIER2_KEYWORDS = (
    "first-letter",
    "scroll",
    "papyrol",
    "title",
    "paper",
    "fragment",
    "ir",
)
ORGANIZER_TOKENS = (
    "paul",
    "pmh47",
    "sean",
    "stephen",
    "parsons",
    "giorgio",
    "jordi",
    "julian",
    "nat",
    "brent",
    "seales",
    "ben",
    "seth",
)
SCROLLPRIZE_DOC_NAMES = (
    "34_prizes.md",
    "37_2026_open_problems.md",
    "23_open_source_prizes.md",
    "13_ink_detection.md",
    "35_segmentation.md",
    "33_villa_model.md",
    "02_data_datasets.md",
    "38_tutorial_spiral.md",
    "39_winding_annotations.md",
)

_URL_RE = re.compile(r"https?://[^\s<>()\"']+")


def default_intel_dir() -> Path:
    return load_storage_config().data_root / "discord_intel"


def classify_channel_priority(name: str, category: str = "") -> str:
    combined = f"{category} {name}".lower()
    if any(kw in combined for kw in TIER1_KEYWORDS):
        return "tier1_goldmine"
    if any(kw in combined for kw in TIER2_KEYWORDS):
        return "tier2_watch"
    return "tier3_other"


def is_known_organizer(author: str) -> bool:
    low = (author or "").strip().lower()
    if not low:
        return False
    tokens = re.findall(r"[a-z0-9]+", low)
    for tok in tokens:
        if tok in ORGANIZER_TOKENS:
            return True
    return any(key in low for key in ("pmh47", "parsons", "giorgio", "seales", "jordi"))


def _make_discord_record_id(msg: dict[str, Any]) -> str:
    raw_id = str(msg.get("message_id") or "").strip()
    if raw_id:
        return f"msg:{raw_id}"
    channel_id = str(msg.get("channel_id") or msg.get("channel_name") or "").strip()
    author = str(msg.get("author") or "").strip()
    timestamp = str(msg.get("timestamp") or "").strip()
    content = str(msg.get("content") or "").strip()
    digest = hashlib.sha256(f"{channel_id}|{author}|{timestamp}|{content}".encode()).hexdigest()
    return f"sha:{digest[:20]}"


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _extract_links(content: str, explicit_links: Any) -> list[str]:
    seen: list[str] = []
    if isinstance(explicit_links, list):
        for item in explicit_links:
            s = str(item).strip()
            if s and s not in seen:
                seen.append(s)
    for match in _URL_RE.findall(content or ""):
        cleaned = match.rstrip(".,;:!?")
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return seen


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    os.replace(tmp, path)


def _load_channels(channels_path: Path) -> dict[str, Any]:
    if channels_path.is_file():
        return json.loads(channels_path.read_text(encoding="utf-8"))
    return {"guild_id": "", "server_name": "", "updated_at": "", "channels": {}}


def _watermark_greater(candidate: str, current: str) -> bool:
    if not candidate:
        return False
    if not current:
        return True
    if candidate.isdigit() and current.isdigit():
        return int(candidate) > int(current)
    return candidate > current


def ingest_discord_payload(intel_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    intel_dir = Path(intel_dir)
    intel_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(UTC).isoformat()

    channels_path = intel_dir / "channels.json"
    ch_state = _load_channels(channels_path)
    if payload.get("guild_id"):
        ch_state["guild_id"] = str(payload["guild_id"])
    if payload.get("server_name"):
        ch_state["server_name"] = str(payload["server_name"])
    ch_map: dict[str, dict[str, Any]] = ch_state.setdefault("channels", {})

    for ch in payload.get("channels") or []:
        cid = str(ch.get("channel_id") or ch.get("id") or "").strip()
        if not cid:
            continue
        name = str(ch.get("name") or ch.get("channel_name") or "").strip()
        category = str(ch.get("category") or "").strip()
        url = str(ch.get("url") or "").strip()
        existing = ch_map.get(cid, {})
        merged_name = name or existing.get("name", "")
        merged_cat = category or existing.get("category", "")
        ch_map[cid] = {
            "channel_id": cid,
            "name": merged_name,
            "category": merged_cat,
            "url": url or existing.get("url", ""),
            "priority_tier": classify_channel_priority(merged_name, merged_cat),
            "last_message_id": existing.get("last_message_id", ""),
            "last_timestamp": existing.get("last_timestamp", ""),
            "message_count": int(existing.get("message_count", 0)),
        }

    messages_path = intel_dir / "messages.jsonl"
    existing_msgs = _read_jsonl(messages_path)
    by_id: dict[str, dict[str, Any]] = {
        str(r["record_id"]): r for r in existing_msgs if r.get("record_id")
    }

    added = 0
    changed = False
    for raw in payload.get("messages") or []:
        if not isinstance(raw, dict):
            continue
        rec_id = _make_discord_record_id(raw)
        existed = rec_id in by_id

        cid = str(raw.get("channel_id") or "").strip()
        cname = str(raw.get("channel_name") or "").strip()
        cat = str(raw.get("category") or "").strip()
        if cid and cid in ch_map:
            cname = cname or ch_map[cid].get("name", "")
            cat = cat or ch_map[cid].get("category", "")
        elif cid:
            ch_map[cid] = {
                "channel_id": cid,
                "name": cname,
                "category": cat,
                "url": str(raw.get("channel_url") or ""),
                "priority_tier": classify_channel_priority(cname, cat),
                "last_message_id": "",
                "last_timestamp": "",
                "message_count": 0,
            }

        author = str(raw.get("author") or "").strip()
        content = str(raw.get("content") or "").strip()
        ts = str(raw.get("timestamp") or "").strip()
        mid = str(raw.get("message_id") or "").strip()
        links = _extract_links(content, raw.get("links"))

        row = {
            "record_id": rec_id,
            "channel_id": cid,
            "channel_name": cname,
            "category": cat,
            "author": author,
            "is_organizer": bool(raw.get("is_organizer") or is_known_organizer(author)),
            "timestamp": ts,
            "message_id": mid,
            "content": content,
            "links": links,
            "thread_name": str(raw.get("thread_name") or "").strip(),
            "query_tag": str(raw.get("query_tag") or "").strip(),
            "harvested_at": str(raw.get("harvested_at") or now_iso),
        }
        if not existed:
            by_id[rec_id] = row
            added += 1
            changed = True
        else:
            prev = by_id[rec_id]
            merged_links = list(dict.fromkeys([*(prev.get("links") or []), *links]))
            if content != prev.get("content") or merged_links != (prev.get("links") or []):
                updated = dict(prev)
                if content:
                    updated["content"] = content
                updated["links"] = merged_links
                updated["harvested_at"] = row["harvested_at"]
                by_id[rec_id] = updated
                changed = True

    all_msgs = list(by_id.values())
    if changed:
        _write_jsonl(messages_path, all_msgs)
    counts_by_cid: dict[str, int] = {}
    max_mid_by_cid: dict[str, str] = {}
    max_ts_by_cid: dict[str, str] = {}
    for row in all_msgs:
        cid = str(row.get("channel_id") or "").strip()
        if not cid:
            continue
        counts_by_cid[cid] = counts_by_cid.get(cid, 0) + 1
        mid = str(row.get("message_id") or "").strip()
        ts = str(row.get("timestamp") or "").strip()
        if _watermark_greater(mid, max_mid_by_cid.get(cid, "")):
            max_mid_by_cid[cid] = mid
        if _watermark_greater(ts, max_ts_by_cid.get(cid, "")):
            max_ts_by_cid[cid] = ts

    for cid, meta in ch_map.items():
        if cid in counts_by_cid:
            meta["message_count"] = counts_by_cid[cid]
        if cid in max_mid_by_cid and _watermark_greater(
            max_mid_by_cid[cid], str(meta.get("last_message_id") or "")
        ):
            meta["last_message_id"] = max_mid_by_cid[cid]
        if cid in max_ts_by_cid and _watermark_greater(
            max_ts_by_cid[cid], str(meta.get("last_timestamp") or "")
        ):
            meta["last_timestamp"] = max_ts_by_cid[cid]

    ch_state["updated_at"] = now_iso
    tmp_ch = channels_path.with_suffix(".json.tmp")
    tmp_ch.write_text(json.dumps(ch_state, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp_ch, channels_path)
    rebuild_fts_index(intel_dir)

    tier1 = [c for c in ch_map.values() if c.get("priority_tier") == "tier1_goldmine"]
    return {
        "channels_total": len(ch_map),
        "tier1_channels": len(tier1),
        "messages_added": added,
        "messages_total": len(all_msgs),
    }


def _run_gh(args: list[str]) -> str:
    proc = subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout


def sync_scrollprize_github(
    intel_dir: Path,
    repo: str = "ScrollPrize/villa",
    issue_limit: int = 80,
    pr_limit: int = 80,
) -> dict[str, int]:
    intel_dir = Path(intel_dir)
    intel_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(UTC).isoformat()

    by_id: dict[str, dict[str, Any]] = {}
    gh_path = intel_dir / "github_items.jsonl"
    for row in _read_jsonl(gh_path):
        if row.get("record_id"):
            by_id[str(row["record_id"])] = row

    docs_count = 0
    for doc_name in SCROLLPRIZE_DOC_NAMES:
        try:
            body = _run_gh(
                [
                    "api",
                    f"repos/{repo}/contents/scrollprize.org/docs/{doc_name}",
                    "-H",
                    "Accept: application/vnd.github.raw",
                ]
            )
        except subprocess.CalledProcessError:
            continue
        rec_id = f"doc:{repo}:{doc_name}"
        by_id[rec_id] = {
            "record_id": rec_id,
            "kind": "doc",
            "number_or_path": f"scrollprize.org/docs/{doc_name}",
            "title": doc_name,
            "state": "MAIN",
            "author": "ScrollPrize",
            "updated_at": now_iso,
            "url": f"https://github.com/{repo}/blob/main/scrollprize.org/docs/{doc_name}",
            "body": body,
            "comments_text": "",
            "files": [f"scrollprize.org/docs/{doc_name}"],
        }
        docs_count += 1

    issues_raw = json.loads(
        _run_gh(
            [
                "issue",
                "list",
                "-R",
                repo,
                "--state",
                "open",
                "--limit",
                str(issue_limit),
                "--json",
                "number,title,author,state,updatedAt,url,body,comments,labels",
            ]
        )
    )
    for item in issues_raw:
        num = item["number"]
        comments = item.get("comments") or []
        comments_text = "\n\n".join(
            f"[{(c.get('author') or {}).get('login', 'unknown')} @ {c.get('createdAt', '')}] "
            f"{c.get('body', '')}"
            for c in comments
        )
        labels = [lbl.get("name", "") for lbl in (item.get("labels") or []) if lbl.get("name")]
        rec_id = f"issue:{repo}:{num}"
        by_id[rec_id] = {
            "record_id": rec_id,
            "kind": "issue",
            "number_or_path": f"#{num}",
            "title": str(item.get("title") or ""),
            "state": str(item.get("state") or "OPEN"),
            "author": str((item.get("author") or {}).get("login") or ""),
            "updated_at": str(item.get("updatedAt") or ""),
            "url": str(item.get("url") or ""),
            "body": str(item.get("body") or ""),
            "comments_text": comments_text,
            "files": labels,
        }

    prs_raw = json.loads(
        _run_gh(
            [
                "pr",
                "list",
                "-R",
                repo,
                "--state",
                "all",
                "--limit",
                str(pr_limit),
                "--json",
                "number,title,author,state,mergedAt,updatedAt,url,body,files,labels",
            ]
        )
    )
    for item in prs_raw:
        num = item["number"]
        files = [f.get("path", "") for f in (item.get("files") or []) if f.get("path")]
        rec_id = f"pr:{repo}:{num}"
        by_id[rec_id] = {
            "record_id": rec_id,
            "kind": "pr",
            "number_or_path": f"#{num}",
            "title": str(item.get("title") or ""),
            "state": str(item.get("state") or ""),
            "author": str((item.get("author") or {}).get("login") or ""),
            "updated_at": str(item.get("mergedAt") or item.get("updatedAt") or ""),
            "url": str(item.get("url") or ""),
            "body": str(item.get("body") or ""),
            "comments_text": "",
            "files": files,
        }

    rows = sorted(by_id.values(), key=lambda r: (r["kind"], r["record_id"]))
    _write_jsonl(gh_path, rows)
    rebuild_fts_index(intel_dir)
    return {
        "docs": docs_count,
        "issues": len(issues_raw),
        "prs": len(prs_raw),
        "total_github_items": len(rows),
    }


def rebuild_fts_index(intel_dir: Path) -> None:
    intel_dir = Path(intel_dir)
    intel_dir.mkdir(parents=True, exist_ok=True)
    db_path = intel_dir / "vesuvius_intel.sqlite"
    tmp_db = intel_dir / "vesuvius_intel.sqlite.tmp"
    if tmp_db.exists():
        tmp_db.unlink()

    discord_by_id = {
        str(r["record_id"]): r
        for r in _read_jsonl(intel_dir / "messages.jsonl")
        if r.get("record_id")
    }
    github_by_id = {
        str(r["record_id"]): r
        for r in _read_jsonl(intel_dir / "github_items.jsonl")
        if r.get("record_id")
    }
    discord_rows = list(discord_by_id.values())
    github_rows = list(github_by_id.values())

    conn = sqlite3.connect(tmp_db)
    try:
        conn.executescript(
            """
            CREATE TABLE discord_messages (
                record_id TEXT PRIMARY KEY,
                channel_id TEXT,
                channel_name TEXT,
                category TEXT,
                author TEXT,
                is_organizer INTEGER,
                timestamp TEXT,
                message_id TEXT,
                content TEXT,
                links_json TEXT,
                thread_name TEXT,
                query_tag TEXT,
                harvested_at TEXT
            );

            CREATE VIRTUAL TABLE discord_fts USING fts5(
                record_id UNINDEXED,
                channel_name,
                author,
                content,
                links,
                thread_name
            );

            CREATE TABLE github_items (
                record_id TEXT PRIMARY KEY,
                kind TEXT,
                number_or_path TEXT,
                title TEXT,
                state TEXT,
                author TEXT,
                updated_at TEXT,
                url TEXT,
                body TEXT,
                comments_text TEXT,
                files_json TEXT
            );

            CREATE VIRTUAL TABLE github_fts USING fts5(
                record_id UNINDEXED,
                kind,
                number_or_path,
                title,
                author,
                body,
                comments_text,
                files
            );
            """
        )
        with conn:

            for r in discord_rows:
                links_list = r.get("links") or []
                links_str = " ".join(str(x) for x in links_list)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO discord_messages VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        r["record_id"],
                        r.get("channel_id", ""),
                        r.get("channel_name", ""),
                        r.get("category", ""),
                        r.get("author", ""),
                        1 if r.get("is_organizer") else 0,
                        r.get("timestamp", ""),
                        r.get("message_id", ""),
                        r.get("content", ""),
                        json.dumps(links_list, ensure_ascii=False),
                        r.get("thread_name", ""),
                        r.get("query_tag", ""),
                        r.get("harvested_at", ""),
                    ),
                )
                conn.execute(
                    "INSERT INTO discord_fts VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        r["record_id"],
                        r.get("channel_name", ""),
                        r.get("author", ""),
                        r.get("content", ""),
                        links_str,
                        r.get("thread_name", ""),
                    ),
                )

            for r in github_rows:
                files_list = r.get("files") or []
                files_str = " ".join(str(x) for x in files_list)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO github_items VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        r["record_id"],
                        r.get("kind", ""),
                        r.get("number_or_path", ""),
                        r.get("title", ""),
                        r.get("state", ""),
                        r.get("author", ""),
                        r.get("updated_at", ""),
                        r.get("url", ""),
                        r.get("body", ""),
                        r.get("comments_text", ""),
                        json.dumps(files_list, ensure_ascii=False),
                    ),
                )
                conn.execute(
                    "INSERT INTO github_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        r["record_id"],
                        r.get("kind", ""),
                        r.get("number_or_path", ""),
                        r.get("title", ""),
                        r.get("author", ""),
                        r.get("body", ""),
                        r.get("comments_text", ""),
                        files_str,
                    ),
                )
    finally:
        conn.close()
    os.replace(tmp_db, db_path)


def search_intel(
    intel_dir: Path,
    query: str,
    source: str = "all",
    limit: int = 25,
    organizer_only: bool = False,
) -> list[dict[str, Any]]:
    intel_dir = Path(intel_dir)
    db_path = intel_dir / "vesuvius_intel.sqlite"
    if not db_path.is_file():
        return []

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    results: list[dict[str, Any]] = []
    try:
        if source in ("all", "discord"):
            org_clause = "AND m.is_organizer = 1" if organizer_only else ""
            try:
                rows = conn.execute(
                    f"""
                    SELECT m.*, bm25(discord_fts) AS rank
                    FROM discord_fts
                    JOIN discord_messages m ON m.record_id = discord_fts.record_id
                    WHERE discord_fts MATCH ? {org_clause}
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (query, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            if not rows:
                like = f"%{_escape_like(query)}%"
                rows = conn.execute(
                    f"""
                    SELECT m.*, 0.0 AS rank
                    FROM discord_messages m
                    WHERE (
                        m.content LIKE ? ESCAPE '\\'
                        OR m.author LIKE ? ESCAPE '\\'
                        OR m.channel_name LIKE ? ESCAPE '\\'
                    )
                    {org_clause}
                    ORDER BY m.timestamp DESC
                    LIMIT ?
                    """,
                    (like, like, like, limit),
                ).fetchall()
            for r in rows:
                results.append(
                    {
                        "source": "discord",
                        "record_id": r["record_id"],
                        "channel_name": r["channel_name"],
                        "author": r["author"],
                        "is_organizer": bool(r["is_organizer"]),
                        "timestamp": r["timestamp"],
                        "content": r["content"],
                        "links": json.loads(r["links_json"] or "[]"),
                        "rank": float(r["rank"]),
                    }
                )

        if source in ("all", "github") and not organizer_only:
            try:
                rows = conn.execute(
                    """
                    SELECT g.*, bm25(github_fts) AS rank
                    FROM github_fts
                    JOIN github_items g ON g.record_id = github_fts.record_id
                    WHERE github_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (query, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            if not rows:
                like = f"%{_escape_like(query)}%"
                rows = conn.execute(
                    """
                    SELECT g.*, 0.0 AS rank
                    FROM github_items g
                    WHERE g.title LIKE ? ESCAPE '\\'
                       OR g.body LIKE ? ESCAPE '\\'
                       OR g.comments_text LIKE ? ESCAPE '\\'
                    ORDER BY g.updated_at DESC
                    LIMIT ?
                    """,
                    (like, like, like, limit),
                ).fetchall()
            for r in rows:
                results.append(
                    {
                        "source": "github",
                        "record_id": r["record_id"],
                        "kind": r["kind"],
                        "number_or_path": r["number_or_path"],
                        "title": r["title"],
                        "state": r["state"],
                        "author": r["author"],
                        "updated_at": r["updated_at"],
                        "url": r["url"],
                        "snippet": (r["body"] or "")[:360],
                        "rank": float(r["rank"]),
                    }
                )
    finally:
        conn.close()

    results.sort(key=lambda item: item["rank"])
    return results[:limit]


def get_intel_stats(intel_dir: Path) -> dict[str, Any]:
    intel_dir = Path(intel_dir)
    ch_state = _load_channels(intel_dir / "channels.json")
    channels = list((ch_state.get("channels") or {}).values())
    by_tier: dict[str, int] = {}
    for ch in channels:
        tier = str(ch.get("priority_tier") or "tier3_other")
        by_tier[tier] = by_tier.get(tier, 0) + 1

    msgs = _read_jsonl(intel_dir / "messages.jsonl")
    org_msgs = sum(1 for m in msgs if m.get("is_organizer"))

    gh_rows = _read_jsonl(intel_dir / "github_items.jsonl")
    by_kind: dict[str, int] = {}
    for item in gh_rows:
        kind = str(item.get("kind") or "other")
        by_kind[kind] = by_kind.get(kind, 0) + 1

    return {
        "intel_dir": str(intel_dir),
        "guild_id": ch_state.get("guild_id", ""),
        "server_name": ch_state.get("server_name", ""),
        "channels_total": len(channels),
        "channels_by_tier": by_tier,
        "discord_messages_total": len(msgs),
        "discord_organizer_messages": org_msgs,
        "github_items_total": len(gh_rows),
        "github_by_kind": by_kind,
        "sqlite_exists": (intel_dir / "vesuvius_intel.sqlite").is_file(),
    }
