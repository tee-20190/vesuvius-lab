# Now

_Updated Saturday 5 December 2026, 07:10 EST. Private, like everything in this repository (see [README](README.md)). This page replaces `D:\vesuvius_data\outputs\CURRENT_STATE.md` as the one place for the current state. Keep it true: see the last section._

**In one line:** The Stage 1 model now has a trainer, a Colab job and a signed training bank on `main`, and it passed short checks on real bank pieces on CPU. Its first GPU training run, the baseline (15 CU or less), is next. No compute is running. The deadline is **Sunday 10 January 2027, 11:59 pm Pacific** (2:59 am Monday in New York), 36 days from now.

## Waiting on you

| | Decision | Recommendation | Why it matters |
|---|---|---|---|
| **D1 to D3** | Confirm what `main` records as your decisions | **Confirm, or correct.** Gemini's ledger entry [MAIN-037](research/INDEX.md#EXP-20261204-MAIN-037) (5 December, 00:53) records three "Owner Locks" as ratified: skip the December $20K (D2); run Stage 1 as one sequence inside the 50 CU cap (D1); start Stage 2 only after Stage 1's dev result (D3). They match what was recommended here. Neither the project chat nor this repository holds your own words for them. | Lock B is what lets the baseline start without another relay. |
| **D4** | Back up and repair the D: drive | **Yes, this weekend.** Claude can start the Drive mirror on your word; the repair needs you. | Windows has reported D: as "Full Repair Needed" since 25 November. It is the only copy of most results: 52 GB written since the last mirror on 27 November is on D: alone (checked 4 December). See [docs/data-map.md](docs/data-map.md#backup-and-repair). |
| **D5** | Merge [pull request 1](https://github.com/tee-20190/vesuvius-lab/pull/1) (this layout) and [pull request 2](https://github.com/tee-20190/vesuvius-lab/pull/2) (the Stage 1 wiring checks) | **Yes, both.** Pull request 2 has had four review rounds (the Codex CLI in all four, the Antigravity CLI in the last two); every finding is fixed or answered on the pull request. | Pull request 2 makes every training run prove that its saved checkpoints reload and that every head was trained by a real gradient. |
| **D6** | Three questions from the 5 December prize-rules check | See the [rules checklist](https://claude.ai/code/artifact/10296db9-12b7-40d1-85a6-bd2790188fa4). Recommended: ask the organizers now whether our training data may be published under the data license; start the DINOVOL approach early as a hedge (extra compute); allow one look at the judged regions (this loosens our own blind rule and cannot be undone). | Only 2 of the 11 submission requirements are met today, and a late "no" on the data license could sink the submission. |

**To give the go** on the baseline, say so in the project chat, edited to your choices; Claude types it into the lead (Gemini) session in the Antigravity app:

> Stage 1 baseline approved inside 15 CU, after pull request 2 merges: first a metering run of about 20 updates to measure seconds per update on the GPU, then `--max-updates` sized to fit. Stop and report if the baseline is not visibly sharper than Arm T on the known passages.

## Where we are

- **The target.** The [$150K 3D Ink Detection Prize](docs/prize-rules.md): read text from raw CT crops no bigger than 2.5 mm, with no segmentation or mesh. To win outright, a method must produce 10 or more consecutive legible letters in at least 5 of the 13 reserved regions (the top third of each Grand Prize scroll). Nobody has done it. Partial awards are possible.
- **What works already.**
  - With zero training and no mesh, our "Arm T" method finds ink in the right place on the known PHerc0846B passage (average precision 0.736) and on a Grand Prize scroll crop (PHerc0211, 0.326). The output is blurry blobs nobody could read. ([MAIN-028](research/INDEX.md#EXP-20261202-MAIN-028)) One of its three teacher models, argus-v3-ik-clean, is now banned, but Stage 0's renderer test with only the two cleared teachers also found the ink (AP 0.736 on PHerc0846B, 0.846 on the PHerc0211 crop) and also gave diffuse clouds rather than letters ([MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034), [CLAUDE-002](research/INDEX.md#EXP-20261205-CLAUDE-002)).
  - A trained 3D network (V2.0) scored 0.677 on a PHerc0139 window it never saw: the first real signal across scrolls from raw 3D. ([MAIN-024](research/INDEX.md#EXP-20261202-MAIN-024))
- **Stage 0 closed on 3 December at zero GPU cost.** Frozen known-answer panels (PHerc0846B "ΑΠΑΝΤΑ", PHerc0306B with 15 letters kept blind, a PHerc0211 crop, 24 negative regions registered, of which 9 have been run). Hand-made rules for telling the writing face from the back failed (chance level), so the model must learn it and may abstain. ([MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034))
- **Phase 1A landed on `main` on 5 December at zero GPU cost** (`1d2ed4a`, Gemini, after a clean-room Codex review; [MAIN-037](research/INDEX.md#EXP-20261204-MAIN-037)). The paired-face trainer (`src/vesuvius_lab/ink3d_stage1_trainer.py`) and its Colab job (`scripts/colab_pipeline/job_stage1_paired_face.py`); the 208-piece bank signed so every normal points to the written face (all 60 PHercParis4 pieces were reversed); the firewall's PHerc0343P alias and PHerc1447 halo; equal-false-positive-rate and anti-bleed scores, with the seam-filled PHerc0139-w045 reported apart. A 4-update CPU smoke test on 5 real pieces passed. Gemini merged and pushed this itself; your approval of that merge is not on record.
- **The checks Phase 1A lacked are in pull request 2** (Claude, 5 December; [CLAUDE-005](research/INDEX.md#EXP-20261205-CLAUDE-005)). Every run now reloads its raw, EMA and soup checkpoints from disk and compares them with the weights in memory; a gradient audit names any weight that never got a real gradient (weight decay moves untrained weights too, so "110 of 110 updated" could not show it); the old pilot job refuses the signed bank. Before anything is unpacked, the job checks every bank record against the reserved top third, and every shard against its SHA-256. On 11 real bank pieces at full model size, on CPU, all checks pass, and the full test suite passes (1,181 tests). Four review rounds (the Codex CLI in all four, the Antigravity CLI in the last two); every finding that held up is fixed.
- **Three things to settle before or in the baseline** ([CLAUDE-004](research/INDEX.md#EXP-20261205-CLAUDE-004)): the Stage 1 job has no compute cap (it runs all 800 updates whatever they cost); the sampler gives one zero-ink PHerc0009B piece 12.5% of all draws; and 60 of the 160 training pieces (about 37% of draws) were signed on the geometry witness alone, the reader witness pointing the other way on weak evidence.
- **Budget.** 0.52 of the 50 CU Stage 0+1 cap spent (49.48 left). About 3,272 CU banked, plus 2,000 a month. No machines running.
- **Closed, and why.** The First Letters hunt is closed until a sharper detector can read known passages: over 3,300 cm² of surface grown on the 17 eligible scrolls, 15 blind review waves, several leads with strokes both readers agreed on, no legible letters, and 0 false calls in 184 blind controls. Both December entries were dropped by our own blind review. Paris 4 is parked. See [research/FINDINGS.md](research/FINDINGS.md#ruled-out).

## Next, in order

| # | Step | Owner | Cost | Done when |
|---|---|---|---|---|
| 1 | Your decisions D1 to D6 | tee | 0 | Recorded in the [plan's decision log](PLAN.md#decision-log) |
| 2 | **Merge pull request 2** (training code is Gemini's and Codex's lane, see [AGENTS.md](AGENTS.md) section 3; four review rounds done by the Codex and Antigravity CLIs) | tee | 0 | Merged to `main` |
| 3 | **Panel renders for every run**: render the frozen PHerc0846B, PHerc0306B and PHerc0211 panels, with controls, from any checkpoint, so each run can be read blind. The Stage 1 job does not do this yet. | Claude or Gemini (inference, not training code) | 0 | The baseline's panels exist the hour it finishes |
| 4 | **Stage 1 baseline.** A metering run of about 20 updates (under 1 CU at the job's own rates: A100 12, G4 14, H100 15 CU an hour), then the paired-face model on the signed bank, without Frag1, with EMA and soup, `--max-updates` sized to fit. Also the 1,024-tile inference timing benchmark (150 ms a tile or less) that [MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034) calls for. | Gemini, Codex audits | 15 CU or less | Scored on the clean dev split, and the panels read blind by two model families |
| 5 | **Single-change tests**, one at a time: donor swaps, a split ink decoder with centreline loss, back-face negatives, and training with no teacher against the offline e041ca87 teacher ([MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034)). | Gemini | 30 CU or less | Each change kept only if the dev score and the blind read both improve |
| 6 | **Back up, then repair D:**: run the Drive mirror, then `chkdsk D: /f` from an admin prompt. | tee (Claude can start the mirror) | 0 | Mirror log shows no errors; Windows reports D: healthy |

## Who does what

- **Gemini (Antigravity)** leads, builds the engine and all training code, and runs Colab.
- **Codex** audits every change and every result before it counts.
- **Claude** reads blind, critiques, and writes documents and non-ML tools. On 5 December it added checks to the Stage 1 trainer (pull request 2), outside that lane, so the Codex CLI reviewed it in four rounds and the Antigravity CLI in two.
- **The project coordinator** (Claude, in the claude.ai project) keeps the agenda and relays between sessions and tee.
- **tee** decides the gates.

## Keeping this page true

- Any session that changes the state edits this page in place, on a branch merged to `main`, and keeps it within 70 lines: the decisions, then one table of next steps.
- Record each verified result, dead end or decision as one line in [research/ledger.jsonl](research/ledger.jsonl), then run `uv run python scripts/render_research_index.py`. The [plan](PLAN.md) changes only when a gate or date changes.
- Do not grow this page into a log. History goes in the ledger.
