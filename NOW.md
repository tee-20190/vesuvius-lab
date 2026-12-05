# Now

_Updated Saturday 5 December 2026, 00:43 EST. Private, like everything in this repository (see [README](README.md)). This page replaces `D:\vesuvius_data\outputs\CURRENT_STATE.md` as the one place for the current state. Keep it true: see the last section._

**In one line:** Stage 0 of the $150K 3D Ink campaign is finished and the Stage 1 training data is built. No compute is running, and none will start until you decide D1 to D3 below. The deadline is **Sunday 10 January 2027, 11:59 pm Pacific** (2:59 am Monday in New York), 36 days from now.

## Waiting on you

| | Decision | Recommendation | Why it matters |
|---|---|---|---|
| **D1** | Start Stage 1 | **Yes, as one standing approval** for the whole sequence inside the 45 compute units (CU) the Stage 1 plan allows (49.48 of the 50 CU cap is unspent): correctness fixes first (0 CU), then one baseline run (15 CU or less), then single-change tests (30 CU or less). Add one stop rule: if the baseline is not visibly sharper than today's blurry output on the known passages, stop and re-plan. | No model is training. Every day spent waiting comes out of the 36. A standing go inside a hard cap means the agents do not wait on a relay between steps. |
| **D2** | December $20K Progress Prize | **Skip it.** | You approved a geometry-only release for 10 to 12 December on 3 December. The case for keeping it: $20K is real money, past winners were surface and unwrapping tools like this one, and part of it is built. The case for skipping, which wins in my view: three strong surface tools were posted on 2 to 4 December, our own blind review dropped both earlier December entries, the release could hand rivals part of our 3D ink method a month before the deadline, and the same engineers are needed for Stage 1 that week. The January release competes for January's $20K anyway. |
| **D3** | Stage 2 (the exempt DINOVOL 781k teacher, and the Paris 4 Radon reconstruction) | **Queue it behind Stage 1**, with its own budget set when Stage 1's results are in. | Keeps the bigger, costlier experiments from starting before we know what the baseline does. |
| **D4** | Back up and repair the D: drive | **Yes, this weekend.** I can start the Drive mirror on your word; the repair needs you. | Windows has reported D: as "Full Repair Needed" since 25 November. It is the only copy of most results: 52 GB written since the last mirror on 27 November is on D: alone (checked 4 December). See [docs/data-map.md](docs/data-map.md#backup-and-repair). |

**To give the go**, paste this to the lead (Gemini) session, edited to your choices:

> Gate 1 approved as one sequence inside 45 CU: the 0-CU correctness PR (first wire the paired-face model into the bank trainer, which still builds the older V1/V2 model, and prove it on CPU), then the Stage 1 baseline (15 CU or less), then single-change A/B tests (30 CU or less). Stop and report if the baseline is not visibly sharper than Arm T on the known passages. Gate 2: skip December $20K. Gate 3: queue Stage 2 after Stage 1's dev gate.

## Where we are

- **The target.** The [$150K 3D Ink Detection Prize](docs/prize-rules.md): read text from raw CT crops no bigger than 2.5 mm, with no segmentation or mesh. To win outright, a method must produce 10 or more consecutive legible letters in at least 5 of the 13 reserved regions (the top third of each Grand Prize scroll). Nobody has done it. Partial awards are possible.
- **What works already.**
  - With zero training and no mesh, our "Arm T" method finds ink in the right place on the known PHerc0846B passage (average precision 0.736) and on a Grand Prize scroll crop (PHerc0211, 0.326). The output is blurry blobs nobody could read. ([MAIN-028](research/INDEX.md#EXP-20261202-MAIN-028)) One of its three teacher models, argus-v3-ik-clean, is now banned, but Stage 0's renderer test with only the two cleared teachers also found the ink (AP 0.736 on PHerc0846B, 0.846 on the PHerc0211 crop) and also gave diffuse clouds rather than letters ([MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034), [CLAUDE-002](research/INDEX.md#EXP-20261205-CLAUDE-002)).
  - A trained 3D network (V2.0) scored 0.677 on a PHerc0139 window it never saw: the first real signal across scrolls from raw 3D. ([MAIN-024](research/INDEX.md#EXP-20261202-MAIN-024))
- **Stage 0 closed on 3 December at zero GPU cost.** Frozen known-answer panels (PHerc0846B "ΑΠΑΝΤΑ", PHerc0306B with 15 letters kept blind, a PHerc0211 crop, 24 negative regions registered, of which 9 have been run). Hand-made rules for telling the writing face from the back failed (chance level), so the model must learn it and may abstain. A 208-piece (3.04 GiB) training bank is built and copied to Google Drive. ([MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034))
- **A 90-day read of the community Discord** (11,899 messages) found no rule that blocks the plan, and four problems to fix before training. ([MAIN-036](research/INDEX.md#EXP-20261204-MAIN-036), report at `D:\vesuvius_data\discord_intel\synthesis_90d_20261204\MASTER_90D_SYNTHESIS_REPORT.md`)
- **Budget.** 0.52 of the 50 CU Stage 0+1 cap spent. About 3,272 CU banked, plus 2,000 a month. No machines running.
- **Closed, and why.** The First Letters hunt is closed until a sharper detector can read known passages: over 3,300 cm² of surface grown on the 17 eligible scrolls, 15 blind review waves, several leads with strokes both readers agreed on, no legible letters, and 0 false calls in 184 blind controls. Both December entries were dropped by our own blind review. Paris 4 is parked. See [research/FINDINGS.md](research/FINDINGS.md#ruled-out).

## Next, in order

| # | Step | Owner | Cost | Done when |
|---|---|---|---|---|
| 1 | Your decisions D1 to D3 | tee | 0 | You have pasted the go (above) |
| 2 | **Correctness PR.** (0) Wire the paired-face model into training: today the job that loads the bank (`job_ink3d_pilot.py`) builds the older V1/V2 model (`build_crop_ink_3d`), and the paired-face model has only run in synthetic tests ([CLAUDE-001](research/INDEX.md#EXP-20261205-CLAUDE-001)). Then a CPU check: a real bank piece feeds its targets, its heads get gradients, and a saved checkpoint reloads to the same predictions. (a) Work out the handedness of the five scans behind the 172 of 208 bank pieces where it is unknown (PHercParis4, PHerc1667, PHerc0009B, PHerc0139, PHerc0814). They include every evaluation and validation piece, so start with PHerc0139 and PHerc0814; leave unresolved pieces out of orientation-dependent comparisons. (b) Mask or drop the 8 PHerc0139-w045 evaluation pieces, whose labels have seam fill. (c) Firewall: add the PHerc0343P alias, and check that every caller passes native, pre-flip z including the halo. (d) The equal-false-positive-rate and anti-bleed checks from the synthesis. (e) My addition: render the frozen known-answer panels for every run, so each run can be read blind. Gemini started on this on 5 December in its own worktree (a paired-face trainer, an orientation audit, firewall edits); none of it is committed yet. | Gemini builds, Codex audits | 0 CU | Codex signs off and the tests pass |
| 3 | **Stage 1 baseline.** The paired-face 3D model on the existing bank, without Frag1, with weight averaging (EMA). The real cost is unknown until the wired trainer is metered, so check it in the first minutes. Also run the 1,024-tile inference timing benchmark (150 ms a tile or less) that [MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034) calls for. | Gemini, Codex audits | 15 CU or less | Scored on the clean dev split, and the panels read blind by two model families |
| 4 | **Single-change tests**, one at a time: donor swaps, a split ink decoder with centreline loss, back-face negatives, and training with no teacher against the offline e041ca87 teacher ([MAIN-034](research/INDEX.md#EXP-20261203-MAIN-034)). | Gemini | 30 CU or less | Each change kept only if the dev score and the blind read both improve |
| 5 | **Back up, then repair D:** run the Drive mirror, then `chkdsk D: /f` from an admin prompt. | tee (Claude can start the mirror) | 0 | Mirror log shows no errors; Windows reports D: healthy |

Checked by Claude on 4 and 5 December. Nothing in `src/`, `scripts/` or `tests/` reads `volume.properties.transforms` (removed upstream after 31 December), so that needs no work. The firewall's training check refuses PHerc0841 and opens PHerc1447's lower part only when two flags are both set ([ink3d_firewall.py:230](src/vesuvius_lab/ink3d_firewall.py)). Its constant names run the other way from AGENTS.md (the code calls PHerc1447 "sealed" and PHerc0841 "reserved for final evaluation"), and its registry and teacher-ancestry checks refuse PHerc1447 outright, which is stricter than the rule, not looser. So the synthesis's "inverted" fits the names; it is not a leak in the training check. Item 2c still stands: check that every training and evaluation path goes through these checks, and rename the constants to match AGENTS.md.

## Why this is worth doing

- **The bar is concrete and still open.** Ten letters in five regions. Organizer staff said on Discord on 2 and 3 December that no 3D ink model has yet carried over from Paris 4 to another 9 µm scroll (recorded in the 90-day synthesis, [MAIN-036](research/INDEX.md#EXP-20261204-MAIN-036)).
- **The hard half is half-done.** Our zero-training method already puts ink in the right place inside a raw crop. The gap is sharpness, blobs into strokes, and that is exactly what Stage 1 trains for.
- **The reading side works.** Our pipeline reproduced the awarded PHerc0846B letters from a surface we grew ourselves ([the picture page](https://claude.ai/artifact/StQbGohDV4qMWxGtYPV1Pe)), and our blind readers made no false calls in 184 controls.
- **Compute is not the constraint.** Stage 1 needs 45 CU or less; about 3,272 are banked.
- **It ends in open code either way.** The prize requires releasing code, weights and data, so whatever we reach by January becomes a tool the whole field can use to read these scrolls.

## Who does what

- **Gemini (Antigravity)** leads, builds the engine and all training code, and runs Colab.
- **Codex** audits every change and every result before it counts.
- **Claude** reads blind, critiques, and writes documents and non-ML tools. Claude does not touch training code.
- **tee** decides the gates, and relays between sessions.

## Keeping this page true

- Any session that changes the state edits this page in place, on a branch merged to `main`, and keeps it within 70 lines: the decisions, then one table of next steps.
- Record each verified result, dead end or decision as one line in [research/ledger.jsonl](research/ledger.jsonl), then run `uv run python scripts/render_research_index.py`. The [plan](PLAN.md) changes only when a gate or date changes.
- Do not grow this page into a log. History goes in the ledger.
