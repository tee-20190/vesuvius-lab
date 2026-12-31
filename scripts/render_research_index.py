"""Render research/INDEX.md from research/ledger.jsonl.

The ledger is the project's record of verified results, dead ends, blockers and
decisions: one JSON object per line, appended and never rewritten. To retire an
entry, append a new one that names it in ``supersedes``; to flag one point in an
entry that otherwise stands, name it in ``corrects`` instead. This script checks the
ledger and writes a readable index of every entry, superseded ones included.

Usage:
    uv run python scripts/render_research_index.py           # write research/INDEX.md
    uv run python scripts/render_research_index.py --check   # exit 1 if INDEX.md is stale

It also compares the ledger with the old copy on the data drive
(``<data root>/outputs/RESEARCH_LEDGER.jsonl``, where the data root is
``VESUVIUS_DATA_DIR`` or else ``configs/storage.toml``) when that file exists, and
warns about entries recorded there but not here. If that copy cannot be read, it
warns and carries on. Pure standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "research" / "ledger.jsonl"
INDEX_PATH = REPO_ROOT / "research" / "INDEX.md"
STORAGE_CONFIG = REPO_ROOT / "configs" / "storage.toml"

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "date_utc",
    "track",
    "status",
    "scope",
    "model_owner",
    "title",
    "key_metrics",
    "operational_rule",
    "artifact_paths",
)

# Older statuses that count as one of the five canonical ones.
STATUS_ALIASES: dict[str, str] = {
    "VERIFIED_BREAKTHROUGH": "PROVEN_WIN",
    "VERIFIED_MECHANISM": "PROVEN_WIN",
    "VERIFIED_LIMIT_DISCOVERY": "BLOCKER_FOUND",
}

SECTIONS: tuple[tuple[str, str, str], ...] = (
    ("FALSIFIED_DEAD_END", "Dead ends: do not repeat", "Tested and failed. Do not spend on these again."),
    ("PROVEN_WIN", "Results that held up", "Verified results we build on."),
    ("BLOCKER_FOUND", "Blockers, traps and constraints", "Problems found, and limits we must respect."),
    ("DELIVERABLE_READY", "Shipped tools and deliverables", "Code and packages that were built and checked."),
    ("OPEN_HYPOTHESIS", "Open ideas, not yet tested", "Proposed experiments with no result yet."),
)


class LedgerError(ValueError):
    """The ledger cannot be read or breaks a rule."""


class Ledger:
    """Validated ledger entries, and which entries later ones superseded or corrected."""

    def __init__(
        self,
        entries: list[dict[str, Any]],
        superseded_by: dict[str, list[str]] | None = None,
        corrected_by: dict[str, list[str]] | None = None,
    ) -> None:
        self.entries = entries
        self.superseded_by = superseded_by or {}
        self.corrected_by = corrected_by or {}

    @property
    def ids(self) -> list[str]:
        return [str(e["id"]) for e in self.entries]

    def live(self) -> list[dict[str, Any]]:
        return [e for e in self.entries if e["id"] not in self.superseded_by]

    def retired(self) -> list[dict[str, Any]]:
        return [e for e in self.entries if e["id"] in self.superseded_by]


def canonical_status(status: str) -> str:
    return STATUS_ALIASES.get(status, status)


def _is_id_list(value: Any) -> bool:
    return value is None or (isinstance(value, list) and all(isinstance(v, str) for v in value))


def _supersedes_cycle(entries: list[dict[str, Any]]) -> list[str]:
    """One cycle in the supersedes links, as ids with the first repeated at the end; [] if none."""
    graph = {
        str(e["id"]): [s for s in (e.get("supersedes") or []) if s != e["id"]] for e in entries
    }
    state: dict[str, int] = {}  # 1: on the current path, 2: finished
    for start, children in graph.items():
        if state.get(start):
            continue
        state[start] = 1
        path = [start]
        stack: list[Iterator[str]] = [iter(children)]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                state[path.pop()] = 2
            elif child not in graph:
                continue  # an unknown id, reported separately
            elif state.get(child) == 1:
                return path[path.index(child) :] + [child]
            elif not state.get(child):
                state[child] = 1
                path.append(child)
                stack.append(iter(graph[child]))
    return []


def read_ledger(path: Path) -> Ledger:
    """Parse and validate a ledger file. Raises LedgerError on any problem."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise LedgerError(f"ledger not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise LedgerError(f"cannot read {path}: {exc}") from exc
    entries: list[dict[str, Any]] = []
    problems: list[str] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"line {lineno}: not valid JSON ({exc.msg})")
            continue
        if not isinstance(entry, dict):
            problems.append(f"line {lineno}: not a JSON object")
            continue
        missing = [k for k in REQUIRED_FIELDS if k not in entry]
        if missing:
            problems.append(f"line {lineno}: missing {', '.join(missing)}")
            continue
        entry_id = str(entry["id"])
        if entry_id in seen:
            problems.append(f"line {lineno}: duplicate id {entry_id}")
            continue
        seen.add(entry_id)
        bad = [f for f in ("supersedes", "corrects") if not _is_id_list(entry.get(f))]
        if bad:
            problems.append(f"line {lineno}: {' and '.join(bad)} must be a list of ids")
            continue
        entries.append(entry)

    superseded_by: dict[str, list[str]] = {}
    corrected_by: dict[str, list[str]] = {}
    for entry in entries:
        eid = str(entry["id"])
        for field, links in (("supersedes", superseded_by), ("corrects", corrected_by)):
            for old in entry.get(field) or []:
                if old not in seen:
                    problems.append(f"{eid}: {field} unknown id {old}")
                elif old == eid:
                    problems.append(f"{eid}: {field} itself")
                else:
                    links.setdefault(old, []).append(eid)
    cycle = _supersedes_cycle(entries)
    if cycle:
        problems.append(
            "supersedes cycle " + " -> ".join(cycle) + ": these entries would retire each other"
        )
    if problems:
        raise LedgerError("ledger problems:\n  " + "\n  ".join(problems))
    return Ledger(entries=entries, superseded_by=superseded_by, corrected_by=corrected_by)


def _cell(value: Any) -> str:
    """One Markdown table cell: no line breaks, no bare pipes."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return " ".join(text.split()).replace("|", "\\|")


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _paths(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if value in (None, ""):
        return []
    return [str(value)]


def _sort_key(entry: dict[str, Any]) -> tuple[str, str]:
    return (str(entry["date_utc"]), str(entry["id"]))


def render_index(ledger: Ledger) -> str:
    """Render the full index as Markdown. Deterministic for a given ledger."""
    live = ledger.live()
    retired = ledger.retired()
    by_status: dict[str, list[dict[str, Any]]] = {}
    for entry in live:
        by_status.setdefault(canonical_status(str(entry["status"])), []).append(entry)
    sections = list(SECTIONS)
    known = {key for key, _, _ in sections}
    for key in sorted(by_status):
        if key not in known:
            sections.append((key, f"Other entries ({key})", "Entries with a status outside the usual five."))

    dates = sorted(str(e["date_utc"]) for e in ledger.entries)
    private = sum(1 for e in ledger.entries if e.get("scope") == "PRIVATE_INTERNAL")
    out: list[str] = [
        "# Research index",
        "",
        (
            "_Generated from [ledger.jsonl](ledger.jsonl) by `scripts/render_research_index.py`."
            " Do not edit by hand: append to the ledger and run the script._"
        ),
        "",
        (
            f"{len(ledger.entries)} entries from {dates[0] if dates else '-'} to"
            f" {dates[-1] if dates else '-'}: {len(live)} current and {len(retired)} superseded."
            f" {private} are marked `PRIVATE_INTERNAL`, a label from before this repository"
            " was made public."
        ),
        "",
        "For the short version, grouped by topic, read [FINDINGS.md](FINDINGS.md).",
        "",
        "## Contents",
        "",
    ]
    for n, (key, heading, _) in enumerate(sections, start=1):
        count = len(by_status.get(key, []))
        out.append(f"{n}. [{heading}](#{_slug(heading)}) ({count})")
    out.append(f"{len(sections) + 1}. [Superseded entries](#superseded-entries) ({len(retired)})")
    out.append("")

    for key, heading, blurb in sections:
        items = sorted(by_status.get(key, []), key=_sort_key, reverse=True)
        out += [f"## {heading}", "", blurb, ""]
        if not items:
            out += ["_None._", ""]
            continue
        out += ["| ID | Date | Track | Title |", "|---|---|---|---|"]
        for entry in items:
            eid = str(entry["id"])
            out.append(
                f"| [{eid}](#{eid}) | {_cell(entry['date_utc'])} | {_cell(entry['track'])}"
                f" | {_cell(entry['title'])} |"
            )
        out.append("")
        for entry in items:
            out += _render_entry(entry, ledger)

    out += [
        "## Superseded entries",
        "",
        "Kept for the record. Each was replaced by the entry named; read that one instead.",
        "",
    ]
    if not retired:
        out += ["_None._", ""]
    for entry in sorted(retired, key=_sort_key, reverse=True):
        out += _render_entry(entry, ledger)
    return "\n".join(out).rstrip("\n") + "\n"


def _slug(heading: str) -> str:
    """GitHub-style anchor for a heading: letters, digits, '_' and '-' kept, spaces to '-'."""
    keep = [
        ch.lower() if ch.isalnum() or ch in "_-" else ("-" if ch == " " else "") for ch in heading
    ]
    return "".join(keep)


def _render_entry(entry: dict[str, Any], ledger: Ledger) -> list[str]:
    eid = str(entry["id"])
    status = str(entry["status"])
    canon = canonical_status(status)
    status_text = status if canon == status else f"{status} (counted as {canon})"
    lines = [
        f'<a id="{eid}"></a>',
        "",
        f"### {eid}: {_cell(entry['title'])}",
        "",
        (
            f"- **Date:** {_cell(entry['date_utc'])} · **Track:** {_cell(entry['track'])}"
            f" · **Status:** {status_text} · **Scope:** {_cell(entry['scope'])}"
        ),
        f"- **By:** {_cell(entry['model_owner'])}",
    ]
    replaced_by = ledger.superseded_by.get(eid)
    if replaced_by:
        lines.append("- **Superseded by:** " + ", ".join(f"[{r}](#{r})" for r in replaced_by))
    if entry.get("supersedes"):
        lines.append("- **Supersedes:** " + ", ".join(f"[{s}](#{s})" for s in entry["supersedes"]))
    corrections = ledger.corrected_by.get(eid)
    if corrections:
        lines.append(
            "- **Corrected by:** "
            + ", ".join(f"[{c}](#{c})" for c in corrections)
            + " (read it together with this entry)"
        )
    if entry.get("corrects"):
        lines.append("- **Corrects:** " + ", ".join(f"[{c}](#{c})" for c in entry["corrects"]))
    lines.append(f"- **Key metrics:** {_cell(entry['key_metrics'])}")
    lines.append(f"- **Rule it set:** {_cell(entry['operational_rule'])}")
    paths = _paths(entry["artifact_paths"])
    if paths:
        lines.append("- **Evidence:**")
        lines += [f"  - `{p}`" for p in paths]
    extra = sorted(set(entry) - set(REQUIRED_FIELDS) - {"supersedes", "corrects"})
    for key in extra:
        lines.append(f"- **{key}:** {_cell(_text(entry[key]))}")
    lines.append("")
    return lines


def default_data_root(config_path: Path = STORAGE_CONFIG) -> Path:
    """The data drive root: VESUVIUS_DATA_DIR, else configs/storage.toml, else D:/vesuvius_data."""
    env = os.environ.get("VESUVIUS_DATA_DIR")
    if env:
        return Path(env)
    try:
        with config_path.open("rb") as fh:
            root = tomllib.load(fh).get("storage", {}).get("data_root")
    except (OSError, tomllib.TOMLDecodeError):
        root = None
    return Path(root) if isinstance(root, str) and root else Path("D:/vesuvius_data")


def missing_from_repo(repo: Ledger, other_path: Path) -> list[str]:
    """Ids recorded in another ledger file (the old D: copy) but not in the repo ledger."""
    if not other_path.is_file():
        return []
    other = read_ledger(other_path)
    known = set(repo.ids)
    return [eid for eid in other.ids if eid not in known]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if the index is out of date; write nothing"
    )
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help="another ledger to compare with (default: the old copy on the data drive)",
    )
    args = parser.parse_args(argv)

    try:
        ledger = read_ledger(args.ledger)
    except LedgerError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    other = args.compare_with or (default_data_root() / "outputs" / "RESEARCH_LEDGER.jsonl")
    try:
        missing = missing_from_repo(ledger, other)
    except (LedgerError, OSError) as exc:
        print(f"warning: could not read {other}: {exc}", file=sys.stderr)
        missing = []
    if missing:
        print(
            f"warning: {len(missing)} entries in {other} are not in {args.ledger}: "
            + ", ".join(missing)
            + ". Copy them into the repo ledger.",
            file=sys.stderr,
        )

    text = render_index(ledger)
    if args.check:
        current = args.index.read_text(encoding="utf-8") if args.index.is_file() else ""
        if current.replace("\r\n", "\n") != text:
            print(f"{args.index} is out of date: run scripts/render_research_index.py", file=sys.stderr)
            return 1
        print(f"{args.index} is up to date ({len(ledger.entries)} entries)")
        return 0
    args.index.parent.mkdir(parents=True, exist_ok=True)
    args.index.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.index} ({len(ledger.entries)} entries, {len(ledger.live())} current)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
