# NOW.md

_Live tactical snapshot — updated 6 December 2026. Keep short (~35 lines) and overwrite in place as state moves. Broad mission lives in [DIRECTION.md](DIRECTION.md); history lives in [research/ledger.jsonl](research/ledger.jsonl)._

## Current status

- **Active target:** $150K 3D Ink Detection Prize (deadline **10 January 2027**, 35 days remaining).
- **What works so far:**
  - Zero-training teacher renderer (`Arm T` / two cleared teachers) locates ink on PHerc0846B (`AP 0.736`) and a PHerc0211 crop (`AP 0.846`), though outputs are diffuse clouds rather than crisp letters ([MAIN-028](research/INDEX.md#EXP-20261202-MAIN-028), [MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034)).
  - Trained 3D network `V2.0` achieved cross-scroll raw-3D signal on an unseen PHerc0139 window (`AP 0.677`, [MAIN-024](research/INDEX.md#EXP-20261202-MAIN-024)).
- **Latest experiment (Stage 1 / Phase 1B baseline, 5 Dec):** Ran 160 updates on A100 (`10.66 CU`) and gave a null result — geometry losses fell, ink loss stayed flat (`0.734 -> 0.721`), and cross-scroll detection scored at chance (`AP ~0.46`, [MAIN-038](research/INDEX.md#EXP-20261205-MAIN-038)).
- **Flat-ink CPU diagnosis (5 Dec):** Completed off-`main` at `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\DIAGNOSIS.md` (with ledger entries `MAIN-041`/`045`/`046` sitting on unmerged branch `claude/ledger-sync-main-041-046`).
- **Judges inference CLI:** `scripts/predict_z_roi.py` and `scripts/export_public_training_manifest.py` are on `main` (`edaec25`, not yet GPU-tested on a live remote volume).
- **Compute:** Colab balance ~`3,261.55 CU` (`11.18 CU` spent on Stage 0+1 so far).

## Open items & blockers

- **Repo reconciliation:** Four open GitHub PRs (#3–#6) and four worktrees (`blind-check`, `ledger-sync`, `pr1-refresh`, `zroi-public-cli`) plus unmerged ledger entries (`MAIN-041`–`046`) await owner triage.
- **Storage health:** `D:` has been flagged `Full Repair Needed` since 25 Nov (needs admin `chkdsk D: /f` once safe); `C:` free space is ~30–31 GB.
- **Pending external checks:** Two organizer Discord questions (z-ROI output format and EduceLab fetch-script data-license compliance) remain drafted.

## Immediate next steps

1. Finalize the cross-family audit workflow plan.
2. Triage/reconcile open PRs (#3–#6), active worktrees, and the research ledger.
3. Repair `D:` (`chkdsk D: /f`) and verify `uv run vesuvius-lab doctor`.
4. Fix the Stage 1 flat-ink-loss root cause on CPU, confirm a minimal overfit/signal check, then run the next bounded GPU validation.
