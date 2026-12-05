# vesuvius-lab

We are trying to read the carbonized Herculaneum scrolls from X-ray CT scans, and to share every reading openly with the evidence behind it. Until 10 January 2027 everything here points at one target: the **$150K 3D Ink Detection Prize**. The model for it is a 3D network, `PairedFaceStudent3D`, that looks for ink directly inside a raw CT crop, with no traced surface; its trainer is `src/vesuvius_lab/ink3d_stage1_trainer.py`.

## Start here

| Open | To find out |
|---|---|
| **[NOW.md](NOW.md)** | Where things stand today, and what is waiting on you |
| **[PLAN.md](PLAN.md)** | The agenda to 10 January: dates, budget, gates, and how we measure progress |
| **[research/FINDINGS.md](research/FINDINGS.md)** | What we have learned so far, one line per finding, with the evidence |

## Everything else

| Where | What |
|---|---|
| [AGENTS.md](AGENTS.md) | The rules every agent follows: storage, compute, holdouts, who does what |
| [INVARIANTS.md](INVARIANTS.md) | Five rules that code refers to by number |
| [REVIEW.md](REVIEW.md) | How changes are reviewed |
| [GEMINI.md](GEMINI.md) | Extra rules for the lead (Gemini) sessions |
| [docs/prize-rules.md](docs/prize-rules.md) | The official prize rules, checked live, with sources |
| [docs/data-map.md](docs/data-map.md) | Where the data lives on `D:` and Google Drive, and how to back it up |
| [docs/outputs-catalog.md](docs/outputs-catalog.md) | Every run folder in `D:\vesuvius_data\outputs`, grouped by track (generated) |
| [docs/code-map.md](docs/code-map.md) | What each module and script is for, which are current, and the branches |
| [docs/history/](docs/history/README.md) | What happened, day by day, since 21 November |
| [docs/archive/](docs/archive/README.md) | Superseded documents, kept unchanged |
| [research/INDEX.md](research/INDEX.md) | Every research ledger entry in full (generated) |
| [research/ledger.jsonl](research/ledger.jsonl) | The research ledger itself, one JSON line per result |
| [docs/FRONTIER_ARSENAL.md](docs/FRONTIER_ARSENAL.md) | Subscriptions and compute reference (private) |

This repository is private, and so is everything built from it: NOW.md, PLAN.md, `research/` and `docs/` summarize ledger entries marked `PRIVATE_INTERNAL`, as is `docs/FRONTIER_ARSENAL.md`. Never copy them into a public repository or an external chat. The public prize release goes to a separate repository, built from an explicit list of files after the two-family blind release review ([AGENTS.md](AGENTS.md) section 3).

## Quickstart

```powershell
uv run vesuvius-lab doctor                      # check the D: data routing and free space
uv run vesuvius-lab catalog --save              # index the scrolls on AWS Open Data
uv run vesuvius-lab inspect PHerc0125           # volumes, resolutions, surface predictions
uv run vesuvius-lab prize-check PHerc1203 20250820131727 --track grand_prize
uv run vesuvius-lab torch-env | Invoke-Expression   # wire the CPU PyTorch cached on D:
uv run --no-sync python scripts/colab_pipeline/job_stage1_paired_face.py --dry-test   # the Stage 1 trainer on synthetic data, CPU
uv run pytest tests/test_stage1_runner.py tests/test_ink3d_stage0_firewall.py -q   # fast checks, no PyTorch needed
uv run pytest -q                                # the full suite, with the CPU PyTorch above; it needs several GB of memory, run it alone
uv run --no-sync python scripts/sync_vesuvius_intel.py stats                         # the Discord and GitHub database
uv run --no-sync python scripts/sync_vesuvius_intel.py search "dinovol" --organizer-only
uv run --no-sync python scripts/run_frontier_council.py --help                       # the blind council (AGENTS.md section 3)
```

Run `doctor` before any heavy job. Data never goes in this repository: it lives in `D:\vesuvius_data` (set by `configs/storage.toml` or `VESUVIUS_DATA_DIR`).

## Layout

| Folder | Holds |
|---|---|
| `src/vesuvius_lab/` | The library and the `vesuvius-lab` command. The current 3D ink work is in the `ink3d_*` modules. |
| `scripts/` | Command-line jobs. Colab jobs are in `scripts/colab_pipeline/`. |
| `configs/` | Frozen benchmarks, studies and holdout manifests. Do not edit a frozen config. |
| `tests/` | The test suite. |
| `research/` | The research ledger and its generated index and findings. |
| `docs/` | Rules, maps, history and the archive. |
