# Frontier Arsenal, Subscription Capacities & Unified Synthesis Operating System

> **Scope:** `PRIVATE_INTERNAL` (NEVER copy into public open-source submission repositories or external web chats)
> **Last Verified:** `2026-12-03` (web research + local CLI binary/auth verification + Round-2 owner lock)
> **Locked Dual Campaign Focus:** **#1 `$150,000` 3D Ink Detection Prize (`2027-01-10 23:59 PT`)** & **#2 `$20,000` Monthly Open-Source Progress Prizes**
> **Owner Operational Locks (`2026-12-03`):**
> 1. **STRICT Two-Tier Model Routing Law:**
>    - **Default Automated CLI Tier (No Extra Approval Needed):** `claude.exe` -> **`Opus 5.5` (`--model opus --effort medium --tools ""`)**; `node.exe codex.js` -> **`GPT-6.2 Sol` (`-m gpt-6.2-sol -c 'model_reasoning_effort="medium"'`)** (ALWAYS pass explicitly since `~/.codex/config.toml` defaults to `astra`); **`Gemini 4 Neon`** runs natively via Antigravity subagents (`--seed-proposal`, no standalone `gemini` CLI required).
>    - **Permission-Gated Apex Tier (`Claude Fable`, `GPT-6.2 Astra`, `Gemini 4 Carbon`):** Blocked on CLI by default (`assert_cli_model_allowed(..., allow_apex_cli=False)`); **may be invoked in CLI ONLY with explicit prior owner permission for that specific task (`--owner-approved-apex`)**, or run manually via copy-paste prompts (`scripts/run_frontier_council.py emit-manual`).
> 2. **OAuth CLIs ONLY** — hold off on separate API credit keys for now.
> 3. **`teevalorant@gmail.com` CONFIRMED** across `30 TB` Google Drive, `3,272.73 CU` Colab Ultra, and `gdrive` CLI.
> 4. **Pure first-principles Vesuvius CT focus** (zero crossover from prior 2D LiDAR projects).

This document is the authoritative capacity reference for all future sessions (`Antigravity` / `Gemini`, `Codex`, `Claude`). Never leave bundled quotas, cloud storage, or monthly API credits unused, and never bottleneck experiments on local workstation RAM or bandwidth.

---

## 1. Local Workstation Constraints ("Air-Traffic Control Tower Only")

| Resource | Verified Local Spec | Operational Rule |
|---|---|---|
| **Machine / CPU** | Windows (`Gigabyte B560 DS3H`), `12` logical threads | Orchestrator & lightweight verification only |
| **RAM / GPU** | `15.9 GB` RAM, **no local discrete GPU** (CPU-only) | Never run heavy multi-GB data prep or training locally |
| **Storage** | `C:` ~20 GB free (`>= 15 GB` hard floor); `D:` ~1.29 TB free (`D:\vesuvius_data`) | Zero data/weights/wheels on `C:`; local CPU PyTorch via `uv run vesuvius-lab torch-env` |
| **Installed CLIs (Updated `2026-12-03`)** | `claude.exe` (`2.1.335`), `node.exe codex.js` (`0.173.0`), `gh`, WSL `colab` (`0.8.0`) | Programmatically orchestrate `Opus 5.5` + `GPT-6.2 Sol` (`medium`) + native Antigravity `Gemini 4 Neon` (no standalone `gemini` CLI) |

**Offloading Mandate:** Treat this workstation strictly as the **Air-Traffic Control Tower**. Offload heavy RAM/CPU/disk/GPU workloads to:
1. **Colab `CPU-hm` (`0.26 CU/hr`, `53.5 GB` RAM, `8 vCPU`):** `10 CU` buys `~38 hours` of cloud Linux RAM right next to AWS S3 (`us-east-1`) and Google Drive.
2. **`30 TB` Google Drive (`colab drivemount`):** Persistent terabyte-scale shard cache mounted across Colab VMs over Google's internal network (zero home upload/download bottleneck, zero S3 re-caching).
3. **`codex cloud` & `claude --cloud`:** Off-box Linux containers for parallel prototyping, heavy test suites, and standalone `$20K` repo verification.
4. **Top-Tier Colab Ultra GPUs (`G4` 96 GB Blackwell / `H100` 80 GB / `A100`):** Up to 3 concurrent slots for pure `>= 85%` GPU compute.

---

## 2. Complete Frontier Subscription Matrix (`$500/mo` Combined Stack)

| Plan | Cost | Flagship Models | Quota / Window Mechanics | Bundled Cloud / Compute / Storage | Bundled API Credits |
|---|---:|---|---|---|---|
| **Google AI Ultra (Ultra 20x)** | `$199.99/mo` | **Gemini 4 Carbon** (Ultra-exclusive), **Gemini 4 Neon**, Hydrogen / Flash, Deep Think, Deep Research | `20x` Google AI Pro compute allowance; **5-hr rolling refresh + weekly cap**; Gemini CLI `~2,000 req/day` | **`2,000 CU/mo` Colab (90-day rollover, up to `6,000 CU`)**; **`30 TB` Google Drive**; **Gemini Notebook Ultra (`600` sources)**; Antigravity priority; Google Flow | **`$100/mo`** claimable Google Cloud / Gemini API credits in AI Studio (12-mo validity) |
| **Anthropic Claude Ultra** *(formerly Max 20x)* | `$200/mo` | **Claude Fable (`5.1`/`5.2`)**, **Claude Opus (`5.5`)**, Sonnet (`--effort` up to `max`) | **`10x` Pro weekly capacity** shared across web, Desktop, Cowork, CLI; **NO 5-hr lockout on verified Ultra accounts**; `200K` std ctx (`--autocompact` up to `1M`) | **`claude --cloud`** remote sessions; **`claude ultrareview`** cloud multi-agent PR review; Claude Research | **`$200/mo`** Anthropic Console API credits (**NO rollover — expires monthly**, separate from CLI/web pool) |
| **OpenAI ChatGPT Pro 100** | `$100/mo` | **GPT-6.2 Astra** (`low..ultra` reasoning effort), Deep Research, native live `web_search` | **`10x` Plus Work/Codex token pool**; **NO 5-hr lockout** on Work & Codex (weekly cap; excludes Pro-500 Ultrafast) | **`codex cloud`** asynchronous isolated Linux sandboxes | **`$100/mo`** matching OpenAI API credit perk (eligible Pro subs, separate from Codex/web pool) |

> **Combined Monthly Firepower:** Up to **`$400/mo` in separate programmatic API credits** (`$200` Anthropic + `$100` Google AI Studio + `$100` OpenAI) ON TOP OF **no-5-hour-lockout** `Claude Ultra` + `Pro 100` pools, `20x` `Google AI Ultra`, **`3,272.73 CU` banked + `2,000 CU/mo` Colab GPU compute**, and **`30 TB` Google Drive**.

### 2.1 Google AI Ultra (`Ultra 20x` — `$199.99/mo`) Details
- **Models & Metering:** Dual-clock compute budget (5-hour rolling refresh + weekly ceiling). Heavy reasoning (`Deep Think`, `Deep Research`, huge contexts) consumes budget faster than `Flash`/`Flash-Lite`. Unlocks **Gemini 4 Carbon** (Ultra-exclusive planning/reasoning) alongside **Gemini 4 Neon** (coding/execution).
- **Developer & Agent Surfaces:**
  - **Google Antigravity:** Priority traffic, Plan/Execute split, `run_workflow` (Python multi-agent fan-out/pipelines), authenticated `browser` subagent (`Flash`), connected Google Workspace CLIs (`gdrive`, `gdocs`, `gmail`, `gcalendar` as `teevalorant@gmail.com`). Standalone *Jules* has been folded into Antigravity.
  - **Antigravity Native Gemini Surface (No Standalone `gemini` CLI):** `Gemini 4 Neon` runs natively via Antigravity subagents (`--seed-proposal` into `run_frontier_council.py`); no separate `gemini` CLI authentication is required.
- **Colab Ultra Compute & Storage:**
  - **`2,000` Colab Compute Units / month** with **90-day rollover** (currently **`3,272.73 CU` banked**). Accesses **`G4` Blackwell (96 GB VRAM)**, **`H100` (80 GB)**, **`A100` (40/80 GB)**, **`TPU v6e1/v5e1`**, and **`0.26 CU/hr` `CPU-hm` (53.5 GB RAM)**.
  - **`30 TB` Google One / Drive:** Mount inside Colab via `colab drivemount` for zero-S3-wait persistent shard banks across runs.
  - **Gemini Notebook (formerly NotebookLM, Ultra Tier):** Up to **`600` sources per notebook** with priority grounded synthesis (ideal for Discord + `ScrollPrize/villa` + physics literature vaults).
  - **`$100/mo` AI Studio API Credits:** Claim monthly in Google AI Studio (12-month validity) to fund bulk programmatic `google-genai` / `gemini-api` batch classification without burning interactive Antigravity quota.

### 2.2 Anthropic Claude Ultra (`$200/mo`, formerly Max 20x) Details
- **Models & Metering:** Installed locally as `claude.exe v2.1.335` (`claude.ai` OAuth). `10x` Pro weekly pool shared across web, Desktop, **Claude Cowork**, and **Claude Code CLI** — **zero 5-hour session lockout on verified Ultra accounts**. Automated CLI strictly uses **`Opus 5.5` (`--model opus --effort medium`)**; **`Fable`** is reserved exclusively for manual owner pasting.
- **Approved Automated Clean-Room CLI Invocation (`Opus 5.5 medium` ONLY — NEVER `fable`):**
  ```powershell
  claude -p --model opus --effort medium --safe-mode --restricted --no-session-persistence `
    --tools "Read,Glob,Grep" --add-dir "<clean_dir>" `
    --output-format json "<prompt>"
  ```
  - `--safe-mode` disables all `CLAUDE.md`, plugins, hooks, MCP servers, and auto-memory.
  - `--restricted` confines file tools to the clean-room directory and removes shell/code execution.
  - `--no-session-persistence` leaves zero conversation residue; `--json-schema` enforces machine-validated structured output.
- **Cloud Offload & API Credits:**
  - `claude --cloud "<description>"` offloads sessions to cloud compute; `claude ultrareview [target]` runs cloud-hosted multi-agent branch/PR review.
  - **`$200/mo` Anthropic Console API Credits** are **platform API only, expire monthly with NO rollover**, and do **not** bypass consumer CLI quotas — route bulk automated scripts through `claude --bare` + `ANTHROPIC_API_KEY` (or Anthropic SDK) so zero credits expire unused.

### 2.3 OpenAI ChatGPT Pro 100 (`$100/mo`) Details
- **Models & Metering:** Installed locally as `codex-cli v0.173.0` (`10x` Plus Work/Codex token allowance, **NO 5-hour rolling lockout**, includes OpenAI Deep Research). Automated CLI strictly uses **`GPT-6.2 Sol` (`medium`)** — ALWAYS pass `-m gpt-6.2-sol -c 'model_reasoning_effort="medium"'` explicitly (since `~/.codex/config.toml` defaults to `astra`); **`Astra`** is reserved exclusively for manual owner pasting.
- **Verified Live Hermetic Clean-Room CLI Invocation (`GPT-6.2 Sol medium` ONLY — NEVER `astra`):**
  ```powershell
  $prompt | codex exec -m gpt-6.2-sol -c 'model_reasoning_effort="medium"' -s read-only `
    --ignore-user-config --ephemeral --skip-git-repo-check `
    -C "<clean_dir>" -o "<out.txt>" -
  ```
  - `-s read-only --ignore-user-config --ephemeral --skip-git-repo-check` guarantees zero repo, memory, or config leakage.
- **Cloud Offload & API Credits:**
  - **`codex cloud`:** Asynchronous OpenAI-hosted isolated Linux containers for parallel prototyping, heavy `pytest` verification, and standalone `$20K` repo audits off local Windows RAM.
  - **`$100/mo` Matching OpenAI API Credit Perk:** Separate from subscription quota for eligible Pro subscribers.

---

## 3. The 4-Engine Unified Synthesis Architecture (`$150K` 3D Ink + `$20K` Monthly Progress)

### Engine 1 — Sanctioned Vesuvius Discord & `ScrollPrize/villa` Intelligence Pipeline (`D:\vesuvius_data\discord_intel\`)
- **Strict Compliance Rule:** **NEVER** extract Discord user tokens or run ToS-violating self-bot REST scrapers.
- **Two Sanctioned Ingestion Paths:**
  1. **Antigravity Authenticated `browser` Subagent (`Flash`):** Incrementally reads logged-in Vesuvius Discord channels (`#announcements`, `#3d-ink-detection` / `#ink-detection`, `#segmentation`, `#vc3d` / `#villa`, `#progress-prizes`, `#general`) plus targeted native searches (`from:paul`, `from:sean`, `from:stephen`, `from:giorgio`, `from:jordi`), appending deduplicated timestamped records to `D:\vesuvius_data\discord_intel\messages.jsonl`.
  2. **Official GitHub Sync (`github-mcp-server` / `gh`):** Daily sync of `ScrollPrize/villa` open issues, PR review comments, and commits cross-linked with Discord discussions.
- **Indexing & Consumption:** Index everything into `D:\vesuvius_data\discord_intel\vesuvius_intel.sqlite` (SQLite FTS5) and distill into live intelligence boards (`CHANNEL_DIRECTORY_AND_GOLDMINES.md`, `RULES_AND_RULINGS.md`, `PROGRESS_PRIZE_DEMAND_BOARD.md`, `3D_INK_COMMUNITY_AND_PHYSICS_INTEL.md`) + optional sync into a **600-source Gemini Notebook Ultra** vault.
  - **CLI Commands (`scripts/sync_vesuvius_intel.py`):**
    - `uv run --no-sync python scripts/sync_vesuvius_intel.py sync-github` — refresh `ScrollPrize/villa` official docs, open issues, and recent PRs.
    - `uv run --no-sync python scripts/sync_vesuvius_intel.py ingest-json <browser_sandbox_json...>` — deduplicate & ingest harvested Discord channels/messages and rebuild FTS5 index.
    - `uv run --no-sync python scripts/sync_vesuvius_intel.py search "<query>" [--source all|discord|github] [--organizer-only] [--limit 25]` — sub-millisecond full-text lookup across Discord + GitHub.
    - `uv run --no-sync python scripts/sync_vesuvius_intel.py stats` — inspect indexed counts and channel watermarks.

### Engine 2 — Two-Tier Multi-Round Anonymized Blind Convergence Council (`scripts/run_frontier_council.py`)
- **Hard Gate:** No major Colab GPU campaign (`>= 25 CU`) or `$20K` Monthly Progress Prize build starts until **both** isolated blind `Claude` and isolated blind `Codex` independently vote **`CONVERGED_GO`** on the same specification and falsification criteria.
- **Automated CLI Tier (`run-cli`):** Defaults to **`Opus 5.5 medium`** (`claude.exe --tools ""`) + **`GPT-6.2 Sol medium`** (`node.exe codex.js --ignore-user-config --ignore-rules`) + optional native Antigravity **`Gemini 4 Neon`** (`--seed-proposal gemini=...`); `assert_cli_model_allowed` blocks `fable`/`astra`/`carbon` unless `--owner-approved-apex` is passed after explicit owner permission.
- **Apex Tier (`--owner-approved-apex` OR `emit-manual`):** Run `Claude Fable`, `GPT-6.2 Astra`, and `Gemini 4 Carbon` via CLI **only when explicitly authorized by the owner for that run**, or generate copy-paste prompts (`MANUAL_APEX_ROUND1_PROMPT.md`) via `emit-manual`.
- **Multi-Round Protocol:**
  - **Round 0 — Unanchored Problem Packet (`D:\vesuvius_data\outputs\council_<slug>\BRIEF.md`):** Official prize rules + CT physics + Discord Intel Boards + raw empirical ledger, **stripped of any favored pet roadmap**.
  - **Round 1 — Independent Divergent Invention:** Each independent family proposes its highest-EV architecture & decisive experiment.
  - **Rounds 2..N — Anonymized Adversarial Cross-Examination:** Strip model authorship (`Proposal Alpha / Beta / Gamma`), shuffle order per reviewer, attack physics/math/rules/compute flaws, and iterate until **both blind `Claude` and blind `Codex` vote `CONVERGED_GO`**.

### Engine 3 — Cloud-Scale Compute & `30 TB` Drive Backbone
- Pre-build reusable compact 3D CT shard banks once on `0.26 CU/hr` `CPU-hm` (`53.5 GB` RAM) directly onto **`30 TB` Google Drive** (`colab drivemount`).
- Deploy converged high-conviction runs (`100–800+ CU` when justified by `Claude + Codex` convergence, fueled by `3,272.73 CU` banked + `+2,000 CU/mo` replenishment) across up to 3 concurrent **`G4` 96 GB Blackwell / `H100` / `A100`** slots.

### Engine 4 — Synergistic Dual-Track Execution
1. **Track #1 — `$150,000` 3D Ink Detection Prize (Due `2027-01-10 23:59 PT`):** Converge on a paradigm-level segmentation-free raw-CT (`<= 2.5 mm`) ink engine proven on **crisp, visually readable Greek strokes** (`PHerc0846B` + `PHerc0211`) before sweeping GP-13 reserved highest-z thirds (`>= 10` consecutive letters in `>= 5/13` GP scrolls; strict holdout firewall `configs/gp_top_third_holdout.json` `5ba6f0d5`).
2. **Track #2 — `$20,000` Monthly Open-Source Progress Prizes:** Select ONLY high-impact tools, benchmarks, or upstream fixes proven in `PROGRESS_PRIZE_DEMAND_BOARD.md`, passing a **2-Family Blind Maintainer Convergence Gate** both *before coding* and *before any public PR/release*.
