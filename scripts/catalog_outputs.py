"""Write docs/outputs-catalog.md: every run folder in the data drive's outputs, by track.

Read-only on the data drive. For each top-level folder of ``<data root>/outputs`` it
records the track (from the folder name), the date of its newest file, its size and
file count, and which ledger entries and project documents cite it. Loose files at the
top level are listed too. Files and folders that cannot be read are counted and shown,
not skipped silently. Dates are UTC, so the output depends only on the folders, the
ledger and the documents: running it twice on the same data gives the same file, on
any machine. The data root is ``VESUVIUS_DATA_DIR``, else ``configs/storage.toml``.

Usage:
    uv run python scripts/catalog_outputs.py                # write docs/outputs-catalog.md
    uv run python scripts/catalog_outputs.py --outputs E:/vesuvius_data/outputs

Pure standard library.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "docs" / "outputs-catalog.md"
LEDGER_PATH = REPO_ROOT / "research" / "ledger.jsonl"
STORAGE_CONFIG = REPO_ROOT / "configs" / "storage.toml"

# Documents whose mentions of a folder are worth showing, with the short name used.
CITING_DOCS: tuple[tuple[str, str], ...] = (
    ("NOW.md", "now"),
    ("PLAN.md", "plan"),
    ("research/FINDINGS.md", "findings"),
    ("docs/data-map.md", "data-map"),
    ("docs/history/2026-11-21_to_11-27_detailed.md", "history"),
    ("docs/archive/DIRECTION_2026-11-21_to_12-04.md", "direction"),
)

# First match wins. Order the groups from current work to old work.
TRACKS: tuple[tuple[str, str], ...] = (
    (
        "3D Ink ($150K, current)",
        (
            r"^(prize_3d_ink|stage0_|stage1_prep|stage1_wiring|stage1_baseline|council_|ink3d_"
            r"|public_training_manifest|workstream_c_)"
        ),
    ),
    (
        "Surface tools and known-answer checks",
        r"^(track-b|trackb|surface-volumes|surface-eng|cpu-reader-parity)",
    ),
    (
        "First Letters: growing, screening and reading",
        (
            r"^(eligible-growth|deep-clean|scale-clean|hero-clean|lead-expan|ct-scout|ct17-"
            r"|focus-diag|laser-focus|sweep-laser-focus|metal_detector|day1_manifests"
            r"|reread-track-a|pherc1203-grown)"
        ),
    ),
    (
        "First Letters: blind review waves",
        r"^(fast_triage_|w13a|w14_|w15_|wave\d+-|adhesion_hn_control_bank)",
    ),
    ("Detector training and diagnostics", r"^(detector-ml|rung1|diag_b)"),
    (
        "Research wings and dossiers",
        r"^(parallel-research-wing|herculaneum-inverse-lab|deep-research|strategy_)",
    ),
    ("December $20K entries", r"^(parallel-dec-prize-wing|dec_entry_|entryb_|pr_a2_)"),
    ("Paris 4 title hunt", r"^(paris4|reader-pack-v2-paris4)"),
    (
        "Relief3D, Phase 1 and audits (24 to 26 Nov)",
        (
            r"^(phase[12]|pherc0500p2|p1-|reader-pack-v2-window-census|nov2[45]-|unknowns"
            r"|detector-exposure)"
        ),
    ),
    (
        "Stage 1, HerculeX, U5 and early hunts (21 to 24 Nov)",
        (
            r"^(stage1|step[1-3]|u5_|w040|gpu_parity|cross_scroll_v2|pherc1203_sprint3|hunt[12]-"
            r"|rp1-|cr-|codex_review|claude_review|neon4_review|codex-|hx5-|pherc0139-"
            r"|pherc0841-|pherc0846b-prize|pherc1203-polar|pherc0813-middle|pherc0800_)"
        ),
    ),
    (
        "Records, reports and operations",
        r"^(plates-|project-history|evidence-backup|drive-mirror|fleet_|campaign_ops|__pycache__|_archive)",
    ),
)
OTHER = "Other"


def classify(name: str) -> str:
    for track, pattern in TRACKS:
        if re.search(pattern, name, flags=re.IGNORECASE):
            return track
    return OTHER


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def scan_folder(path: Path) -> tuple[int, int, float, int]:
    """Return (file count, total bytes, newest file mtime, unreadable count) for a folder tree.

    The newest time comes from files only; an empty folder falls back to its own time.
    Files and subfolders that cannot be read are counted in the last value.
    """
    files = 0
    total = 0
    newest = 0.0
    walk_errors: list[OSError] = []
    stat_errors = 0
    for root, _dirs, names in os.walk(path, onerror=walk_errors.append):
        for name in names:
            try:
                st = os.stat(os.path.join(root, name))
            except OSError:
                stat_errors += 1
                continue
            files += 1
            total += st.st_size
            newest = max(newest, st.st_mtime)
    if not files:
        try:
            newest = path.stat().st_mtime
        except OSError:
            stat_errors += 1
    return files, total, newest, stat_errors + len(walk_errors)


def _utc_date(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).strftime("%Y-%m-%d")


def _mention_pattern(name: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(name) + r"(?![A-Za-z0-9_-])")


def _short_id(entry_id: str) -> str:
    """A ledger id as a short link into research/INDEX.md."""
    return f"[{entry_id.removeprefix('EXP-')}](../research/INDEX.md#{entry_id})"


def citations(
    name: str, ledger_lines: list[tuple[str, str]], docs: dict[str, str]
) -> tuple[list[str], list[str]]:
    pat = _mention_pattern(name)
    ids = [_short_id(eid) for eid, line in ledger_lines if pat.search(line)]
    tags = [tag for tag, text in docs.items() if pat.search(text)]
    return ids, tags


def load_ledger_lines(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        return []
    out: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.search(r'"id"\s*:\s*"([^"]+)"', line)
        if m:
            out.append((m.group(1), line.replace("\\\\", "\\")))
    return out


def load_docs(repo_root: Path) -> dict[str, str]:
    docs: dict[str, str] = {}
    for rel, tag in CITING_DOCS:
        p = repo_root / rel
        if p.is_file():
            docs[tag] = p.read_text(encoding="utf-8", errors="replace")
    return docs


def build_catalog(outputs: Path, ledger_path: Path, repo_root: Path) -> str:
    if not outputs.is_dir():
        raise FileNotFoundError(f"outputs folder not found: {outputs}")
    ledger_lines = load_ledger_lines(ledger_path)
    docs = load_docs(repo_root)

    rows: dict[str, list[tuple[str, str, int, str, str, str]]] = {}
    loose: list[tuple[str, int, str]] = []
    total_bytes = 0
    newest_all = 0.0
    unreadable = 0
    for entry in sorted(outputs.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            files, size, newest, errors = scan_folder(entry)
            ids, tags = citations(entry.name, ledger_lines, docs)
            count = f"{files} ({errors} unreadable)" if errors else str(files)
            rows.setdefault(classify(entry.name), []).append(
                (entry.name, _utc_date(newest), size, count, ", ".join(ids), ", ".join(tags))
            )
            total_bytes += size
            newest_all = max(newest_all, newest)
            unreadable += errors
        elif entry.is_file():
            try:
                st = entry.stat()
            except OSError:
                unreadable += 1
                continue
            loose.append((entry.name, st.st_size, _utc_date(st.st_mtime)))
            total_bytes += st.st_size
            newest_all = max(newest_all, st.st_mtime)

    folder_count = sum(len(v) for v in rows.values())
    order = [t for t, _ in TRACKS] + [OTHER]
    newest_text = _utc_date(newest_all) if newest_all else "-"
    warning = (
        [
            (
                f"**{unreadable} files or folders could not be read**, so the sizes and counts"
                " below are low where it says so. See [data-map.md](data-map.md#backup-and-repair)."
            ),
            "",
        ]
        if unreadable
        else []
    )
    lines = [
        "# Outputs catalog",
        "",
        (
            f"_Generated by `scripts/catalog_outputs.py` from `{outputs.as_posix()}`. Do not edit"
            " by hand; run the script again after new runs. It only reads the drive._"
        ),
        "",
        (
            f"{folder_count} folders and {len(loose)} loose files, {human_size(total_bytes)} in"
            f" all; newest change {newest_text}. Dates are UTC. Where things are and what to keep"
            " is explained in [data-map.md](data-map.md)."
        ),
        "",
        *warning,
        (
            "**Cited by** lists the ledger entries (see [research/INDEX.md](../research/INDEX.md))"
            " and the documents that mention the folder by name: `now`, `plan`, `findings`,"
            " `data-map`, `history` (the detailed history, 21 to 27 Nov) and `direction` (the"
            " archived plan, 21 Nov to 4 Dec)."
        ),
        "",
        "## Summary",
        "",
        "| Track | Folders | Size | Dates |",
        "|---|---|---|---|",
    ]
    for track in order:
        items = rows.get(track)
        if not items:
            continue
        dates = sorted(r[1] for r in items)
        size = sum(r[2] for r in items)
        lines.append(
            f"| [{track}](#{_slug(track)}) | {len(items)} | {human_size(size)}"
            f" | {dates[0]} to {dates[-1]} |"
        )
    lines.append("")
    for track in order:
        items = rows.get(track)
        if not items:
            continue
        lines += [f"## {track}", "", "| Folder | Last change | Size | Files | Cited by |"]
        lines.append("|---|---|---|---|---|")
        for name, date, size, files, ids, tags in sorted(
            items, key=lambda r: (r[1], r[0]), reverse=True
        ):
            cited = "; ".join(x for x in (ids, tags) if x)
            lines.append(f"| `{name}` | {date} | {human_size(size)} | {files} | {cited} |")
        lines.append("")
    if loose:
        lines += ["## Loose files at the top of outputs", ""]
        lines += ["| File | Last change | Size |", "|---|---|---|"]
        for name, size, date in loose:
            lines.append(f"| `{name}` | {date} | {human_size(size)} |")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _slug(heading: str) -> str:
    """GitHub-style anchor for a heading: letters, digits, '_' and '-' kept, spaces to '-'."""
    keep = [
        ch.lower() if ch.isalnum() or ch in "_-" else ("-" if ch == " " else "") for ch in heading
    ]
    return "".join(keep)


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


def default_outputs() -> Path:
    return default_data_root() / "outputs"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=None, help="default: <data root>/outputs")
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    args = parser.parse_args(argv)
    outputs = args.outputs or default_outputs()
    try:
        text = build_catalog(outputs, args.ledger, REPO_ROOT)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args.catalog.parent.mkdir(parents=True, exist_ok=True)
    args.catalog.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.catalog}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
