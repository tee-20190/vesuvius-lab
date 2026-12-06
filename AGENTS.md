# AGENTS.md

Shared baseline context for all sessions (Antigravity, Codex, Claude) working in `vesuvius-lab`.

## Environment facts

- **Code:** `C:\dev\projects\active\vesuvius` (lightweight git repository; keep multi-GB datasets, volumes, and weights off `C:`).
- **Data & outputs:** `D:\vesuvius_data` (FAT32 — 4 GB max single-file size; no NTFS symlinks or ACLs).
- **Compute:** Local Windows workstation (`uv` + PowerShell; cached CPU PyTorch on `D:` via `uv run vesuvius-lab torch-env`). Heavy ML training and large-volume GPU runs go on Google Colab.
- **Multi-agent concurrency:** Multiple tools or sessions may work on this machine; re-read files before editing and never revert or overwrite unrelated dirty changes.

## Irreversible boundaries (the only binding rules)

1. **Privacy & secrets:** This repository and its research notes are private. Never leak secrets, credentials, or private project files into public repositories or external web chats.
2. **Evaluation integrity:** Never touch sealed evaluation holdouts (enforced in code by `src/vesuvius_lab/ink3d_firewall.py`) and never fabricate, hand-draw, or overclaim scroll readings.
3. **Owner confirmation:** Ask the owner before irreversible external actions — making anything public, posting/sending external messages, spending money, or irreversibly deleting valuable data.

**Override & freedom:** The owner's live instruction in chat overrides any document in this repository. Treat everything outside the irreversible boundaries above as non-binding context, and never invent new standing rules.

## Context map (read on demand)

- **[NOW.md](NOW.md)** — Live tactical status (what is active, broken, or next right now). Read at startup; update in place as things change (~35 lines).
- **[DIRECTION.md](DIRECTION.md)** — Broad, long-term mission and ambitious goals (rarely changes). Read when setting strategy, prioritizing, or pivoting.
- **[research/FINDINGS.md](research/FINDINGS.md)** & **[research/ledger.jsonl](research/ledger.jsonl)** — Verified wins, dead ends, and experimental history. Read **before** designing or running an experiment or forming a hypothesis so we do not repeat dead ends; skip for routine housekeeping or isolated code fixes.
- **[docs/](docs/)** & code guards — Deep reference (`prize-rules.md`, `data-map.md`, `code-map.md`) and automated checks (`ink3d_firewall.py`, `vesuvius-lab doctor`). Read only when working in that specific area; enforce critical invariants in code rather than prose.
