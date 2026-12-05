# Data map

Where the project's data lives, what matters most, and how to keep it safe. Code lives in this repository; data never does.

## Where things live

| Place | What | Backed up? |
|---|---|---|
| `C:\dev\projects\active\vesuvius` | This repository: code, configs, documents, the research ledger | GitHub (`tee-20190/vesuvius-lab`, private) |
| `D:\vesuvius_data` | All data, caches, run outputs and checkpoints (set by `configs/storage.toml` or `VESUVIUS_DATA_DIR`). An external USB drive, FAT32 (no file over 4 GB). | Partly: see below |
| `C:\vesuvius_readers` | Small sandboxes for blind readers (NTFS, so sessions can be kept apart) | No |
| `G:\My Drive\vesuvius_data` | Google Drive mirror of `D:\vesuvius_data\outputs`, written by the mirror script | It is the backup |
| Google Drive folder `vesuvius_stage1_bank_20261203` (`1VnD9pysb5lqYGaGthZJh2XHqdn35FLVY`) | The Stage 1 training bank archives: the signed bank `stage1_compact_bank_det1_20261204.tar.gz`, file `1dZPkU5lQIqfrEJ7Qywr2mWzEgtwFjuYq` (3,261,593,385 bytes, the same size as on `D:`, checked 5 December), with its manifest and orientation receipt; and the earlier unsigned archive, file `1UZP5e0SSzF-Nsjj5SquSmWpCsJ232x02` | It is the backup |

## Inside `D:\vesuvius_data`

| Folder | Holds | Notes |
|---|---|---|
| `outputs\` | One folder per run or study (224 folders on 5 December), plus 5 loose files | Every folder is listed by track in [outputs-catalog.md](outputs-catalog.md). Do not rename or move folders: the ledger and the documents cite them by path. On the night of 4 December another session moved 16 loose files (the 22 November zips, `SESSION_HANDOFF_20261130.md` and others) into `_archive_nov21_30\`, with its own three restart notes; nothing was deleted. |
| `cache\` | The Stage 1 bank, CT caches, the CPU PyTorch, tool environments, git bundles | `stage1_bank_20261204_det1\` is the current training data: the same 208 pieces as `stage1_bank_20261203\`, with each piece's surface normal signed to point to the recto side (60 pieces flipped) and the scan handedness fixed at det = +1 (receipt `ALL_STAGE1_BANK_DET1_DONE`, orientation audit `ORIENTATION_AUDIT_RECEIPT.json`). The unsigned `stage1_bank_20261203\` is its source and stays as it is. `uv_cpu_audit\archive-v0` is the CPU PyTorch that `vesuvius-lab torch-env` wires in. `vesuvius_*.bundle` are eight older snapshots of this repository. |
| `checkpoints\` | Stock models: reader-v3, reader-v4, argus-v3-ik-clean | argus-v3-ik-clean is excluded from the $150K pipeline until cleared in writing. |
| `keys\` | Blind keys: the reader pack v2 key and the Stage 0 control panel key | **Do not open** unless you are the keyholder. Opening a key unblinds every reader who uses it. |
| `discord_intel\` | The searchable Discord and GitHub database (`vesuvius_intel.sqlite`), the 90-day history, and the 4 December synthesis | Not covered by the mirror script's default run. |
| `catalog\`, `slices\` | The AWS scroll catalog, and early preview slices | Small. |

## What the current campaign uses

| What | Where |
|---|---|
| Stage 1 training bank, signed (208 pieces, 3.04 GiB, archive SHA-256 `0d7a82e8…`) | `D:\vesuvius_data\cache\stage1_bank_20261204_det1\` (manifest `arm_s_bank_manifest.json`); the trainer refuses unsigned pieces unless given `--allow-unsigned-legacy` |
| Stage 0 diagnostics | `D:\vesuvius_data\outputs\stage0_20261203\` |
| Arm T, V2.0 and the pilots; the teacher provenance audit | `D:\vesuvius_data\outputs\prize_3d_ink_2027\` |
| The Phase B design brief and council votes | `D:\vesuvius_data\outputs\council_20261203_phase_b_v2\` |
| The 90-day synthesis | `D:\vesuvius_data\discord_intel\synthesis_90d_20261204\MASTER_90D_SYNTHESIS_REPORT.md` |
| Holdout manifest (reserved regions of the 13 Grand Prize scrolls) | `configs/gp_top_third_holdout.json` in this repository (hash-pinned; do not edit) |
| Sources of the picture page | `D:\vesuvius_data\outputs\plates-20261124\` |

## The old state files on `D:`

Until 4 December the current state lived on `D:`. These files are now superseded by the repository, and are left exactly as they were:

| File in `D:\vesuvius_data\outputs\` | Replaced by |
|---|---|
| `CURRENT_STATE.md` | [NOW.md](../NOW.md) |
| `RESEARCH_LEDGER.jsonl` | [research/ledger.jsonl](../research/ledger.jsonl) (the same 59 entries, plus those added since) |
| `RESEARCH_INDEX.md` and `render_research_index.py` | [research/INDEX.md](../research/INDEX.md) and [scripts/render_research_index.py](../scripts/render_research_index.py) |
| `SESSION_HANDOFF_20261130.md` (in `_archive_nov21_30\` since 4 December) | Nothing; it is a dated handoff, kept as a record |

`scripts/render_research_index.py` warns if anyone adds an entry to the old `D:` ledger that the repository's ledger lacks.

Proposed, waiting on tee: once this layout is on `main`, rename each of the first three files with a `.superseded-20261204` suffix and put a three-line pointer to its replacement at the old path, so an agent that still opens the old path lands in the right place. Nothing would be deleted, and renaming the originals back undoes it.

## Backup and repair

**The situation (checked 4 December 2026).** Windows reports the `D:` volume as "Full Repair Needed" (health: Warning), first seen on 25 November; on 26 November the disk itself reported healthy, so the fault is in the file system. `D:` holds the only copy of most results. The mirror last ran on 27 November at 07:43; since then 44,771 files (52.4 GB) have been written to `outputs\` alone. `C:` has about 55 GB free.

**Step 1, back up.** The mirror script copies one way, never deletes, skips files already copied, sends small files (reports, receipts, JSON) first, and waits whenever `C:` would drop below 22 GB free, because Drive stages uploads on `C:`. It can be stopped at any time by creating `mirror.stop` beside its log. Expect it to run for hours.

```powershell
pwsh -NoProfile -File D:\vesuvius_data\outputs\drive-mirror-20261124\mirror_outputs.ps1
```

```powershell
pwsh -NoProfile -File D:\vesuvius_data\outputs\drive-mirror-20261124\mirror_outputs.ps1 -Src D:\vesuvius_data\discord_intel -Dst "G:\My Drive\vesuvius_data\discord_intel"
```

**Step 2, repair**, only after the mirror log ends with `errors 0`. Close everything that uses `D:`, then from an administrator prompt:

```powershell
chkdsk D: /f
```

`D:` is unavailable while it runs. Any damaged files it finds are saved as `FOUND.000` folders at the top of `D:`; compare them against the mirror before deleting anything.

## Rules

- Never edit frozen configs, raw data or run results. Write a new folder instead.
- Never open a blind key unless you are its keyholder.
- Never put data or weights in this repository (see [INVARIANTS.md](../INVARIANTS.md) rule 1).
- Refuse heavy jobs when `C:` has under 15 GB free; `uv run vesuvius-lab doctor` checks.
