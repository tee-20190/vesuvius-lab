# Plan to 10 January 2027

_Written 4 December 2026 by Claude from the 3 December council design (MAIN-032, MAIN-034) and the 4 December synthesis milestones (MAIN-036, section 7); updated 5 December after Phase 1A landed on `main` (MAIN-037), and again after tee's handoff and the Phase 1B result (MAIN-038). Change it only when a gate, a date or the goal changes, and log the change at the bottom. Private, like everything in this repository._

## The goal

Win the **$150K 3D Ink Detection Prize**, due **Sunday 10 January 2027, 11:59 pm Pacific**, and release the method openly so anyone can use it on the scrolls.

The rules that shape everything (full text and sources in [docs/prize-rules.md](docs/prize-rules.md)):

- The input is one raw CT crop, at most 2.5 mm on a side (256³ voxels at 9 µm fits), and the output an ink prediction for that crop. No segmentation, no mesh, and nothing from outside the crop, except blending overlapping predictions from adjacent crops.
- The bar is legible text, 10 or more consecutive letters on one line or across two consecutive lines, in at least 5 of the 13 reserved regions: the highest third of the z range of each volume listed under the Grand Prize. Among methods that reach it, the most readable text wins, as judged by the organizers' papyrologists. If nobody reaches it, the organizers may award all or part of the prize.
- Nothing from the reserved regions may be used for training, in any form, and no model trained on them may be used. The official DINOVOL checkpoints are exempt. A model may be run on them during development.
- The same method, with the same weights and settings, must run on every scroll; no per-scroll tuning. The judges may run it on unreleased data.
- By the deadline, code, weights and training data must be public under an open license, with an inference script for a whole volume or a z range, and a write-up that lists every training volume and region with coordinates. Submission is a Google Form, before the deadline.

## The bet

A 3D model that looks at a raw crop, finds the papyrus sheet itself, decides which face carries the writing (or abstains), and paints ink sharply enough to read letters.

What we already know (details in [research/FINDINGS.md](research/FINDINGS.md)):

- Ink can be located inside a raw crop with no training at all (Arm T, average precision 0.736 on the known PHerc0846B passage), but the result is blobs, not strokes.
- A trained 3D network can carry signal to a scroll it never saw (V2.0, 0.677 on PHerc0139-w040).
- Tiny 3D networks trained from scratch on a few dozen blocks memorize and fail (V1 and V1.1, chance level).
- Hand-made rules for which face carries the writing do not work at 9 µm (chance level), so the model must learn it.

The Stage 1 model (the paired-face 3D student, `src/vesuvius_lab/ink3d_paired_face.py`) is built to close exactly the gap between "ink in the right place" and "strokes you can read". Since 5 December it has a trainer and a Colab job on `main` (`src/vesuvius_lab/ink3d_stage1_trainer.py`, `scripts/colab_pipeline/job_stage1_paired_face.py`), and the checks from pull request 2 (checkpoint reload, a real-gradient audit). Its first GPU run, the Phase 1B baseline on 5 December, learned the geometry but not ink: chance across scrolls, below the constant predictor on same-scroll validation, a flat ink loss (MAIN-038). That is a null for one short recipe, not a dead end; the next step is finding out why on CPU.

## Milestones

The dates follow tee's handoff of 5 December, which replaced the synthesis dates. The Phase 1B result puts everything after 7 December behind the CPU diagnosis and tee's review.

| Dates | Milestone | Done when | Owner | Compute |
|---|---|---|---|---|
| 5 Dec | **Done: the correctness PR and the Phase 1B baseline.** Phase 1A on `main` (MAIN-037); pull request 2's checks merged as `27f2309` (CLAUDE-006); the baseline ran: 160 updates, a null result (MAIN-038); the judges' inference script and the training-region manifest merged as `edaec25` (MAIN-040) | Done | tee, Gemini, Codex, Claude | 11.18 CU of the 50 CU cap |
| 6 to 7 Dec | **Phase 1B gate**: find on CPU why the ink loss stayed flat; read the baseline's PHerc0846B and dev panels blind; tee reviews the scorecard and panels. tee's stop rule: if Phase 1B is not visibly sharper than Arm T, stop and re-plan | A CPU overfit run shows the ink loss falling, or the cause is found; tee has reviewed | Gemini, Codex; blind readers; tee | 0 |
| 8 to 15 Dec | **Single-change tests**, after the gate, one at a time: donor swaps (+0343, +0500P2, with and without 1667), split ink decoder with centreline loss, back-face negatives, no teacher against the offline e041ca87 teacher (MAIN-034) and against the exempt DINOVOL 781k behind `--allow-exempt-dinovol-v3` (from about 8 to 9 December, after Phase 1B is scored), optionally the Paris 4 Radon reconstruction; with no training, stride-192 single-crop tiling against stride-160 cosine blending | Each change kept only if the dev score and the blind read both improve | Gemini, Codex | Inside the 38.82 CU left; Stage 2 budget set at Gate 3 |
| 16 to 28 Dec | **Scale-up** of the best model so far | Two model families, reading blind, see crisp strokes on the frozen PHerc0846B, PHerc0306B and PHerc0211 panels | Gemini, Codex, blind readers | Set at Gate 3 |
| By 20 Dec | **A minimal compliant package, end to end**, and the 1,024-tile timing benchmark (150 ms a tile or less, MAIN-034) on the GPUs named for judging (AWS L4, L40 and H100; on Discord, unverified; see [prize rules](docs/prize-rules.md)), with no Blackwell-only dependencies | Runs end to end from the submission repository | Gemini; Claude for the release files | small |
| 30 to 31 Dec | **Freeze**: final weights hashed; the one PHerc0841 evaluation; no dependency on the upstream `transforms` field before its removal on 31 December | Weights and the evaluation logged with hashes | Gemini, Codex | small |
| 2 to 4 Jan | **Dry run** of `scripts/predict_z_roi.py` on a clean 24 GB L4 machine, streaming, in a fresh container, and the one read-only sanity check of the frozen weights on lower-two-thirds and minimal judged-volume slabs (tee's decision, 5 December). The L4 run is the one planned exception to the top-tier GPU rule in [AGENTS.md](AGENTS.md) section 1; tee planned it in the 5 December handoff | Runs end to end; the 2.5 mm locality test passes | Gemini | small |
| 5 to 7 Jan | **Compliance and embargo audit** by two model families: coordinates of every training region, zero overlap with reserved regions, no EduceLab raw CT redistributed, no private material, a clean rebuild from the submission repository | Both families sign off; blind release review passes | Codex, Claude | 0 |
| 8 to 9 Jan | **Public release and form**: the submission repository made public under MIT, the write-up, the Google Form | Submitted with 24 to 48 hours to spare | tee submits | 0 |

## Gates and budget

- **Gate 1, Stage 1:** recorded as approved in MAIN-037 ("Owner Lock B": Stage 1 as one sequence inside the cap); tee to confirm (see [NOW.md](NOW.md), D1). Of the Stage 0+1 cap of 50 CU, 11.18 is spent (0.52 for the bank, 10.66 for the Phase 1B baseline) and 38.82 is left (MAIN-038). No Phase 1C or Stage 2 GPU run until tee has reviewed the Phase 1B scorecard and blind PHerc0846B panels (tee's handoff, 5 December).
- **Gate 2, December $20K:** recorded as skipped in MAIN-037 ("Owner Lock A"); tee to confirm.
- **Gate 3, Stage 2:** opens only when Stage 1 clears its dev gate ("Owner Lock C" in MAIN-037). tee moved the exempt DINOVOL 781k test to about 8 to 9 December, after Phase 1B is scored (handoff, 5 December). Its budget is set then.
- **Compute bank:** 3,261.55 CU after the Phase 1B baseline (MAIN-038), plus 2,000 a month (MAIN-029). Top-tier GPUs only (G4, H100, A100); CPU-only work (crop banks, surface growth) runs on CPU high-memory machines, never on GPU machines. See [AGENTS.md](AGENTS.md) section 1.
- **The council** (blind Claude and Codex both voting go) is required before any single campaign of 25 CU or more, and before any $20K Progress Prize build.

## How we measure

1. **Primary: can a blind reader read it?** Every run renders the frozen known-answer panels, mixed with controls, and two model families score them blind on the 0 to 3 scale our fast blind packs already use (3 means letters are legible). A run counts as progress only if the known passages read better and the controls stay clean.
2. **Secondary: pixel scores** (average precision and related measures) on the clean dev split: the clean PHerc0139 windows and the PHerc0814 validation set. The PHerc0846B, PHerc0211 and PHerc0306B panels are controls, never training data.
3. **Final, once:** a single locked evaluation on PHerc0841 at freeze. It is never used to pick checkpoints.

Why legibility first: the judges score letters, not pixels. Arm T scores 0.736 average precision and still produces unreadable blobs, so a pixel score alone can say "progress" when there is none.

## Risks

| Risk | What we do about it |
|---|---|
| The model does not learn ink at all (Phase 1B: a flat ink loss and chance scores, MAIN-038) | Find the cause on CPU at 0 CU before any more Stage 1 compute; tee's stop rule: stop and re-plan if Phase 1B is not visibly sharper than Arm T |
| The output stays blurry | Blind legibility from the first run |
| The Stage 1 job has no compute cap of its own: 800 updates by default, about 36 CU at Phase 1B's 16.7 s an update on an A100 40 GB | Set `--max-updates` for every run from a measured time per update, inside the cap (Phase 1B ran 160) |
| The bank's orientation rests on the geometry witness alone for three training segments (60 of 160 pieces, about 37% of expected draws), and the sampler gives one zero-ink PHerc0009B piece 12.5% of draws (CLAUDE-004) | The trainer's owners decide; the Phase 1B receipt records the draws per scroll (MAIN-038) |
| Training data is mostly old 54 keV scans (116 of 176 training pieces), and Frag1 shows no transfer | Baseline drops Frag1; donor swaps are tested one at a time |
| Leakage from reserved regions or PHerc0841 | Firewall in code, a coordinate manifest for every training region, Codex audit |
| The D: drive fails | The small irreplaceable files are on Drive (MAIN-039); repair it (NOW.md, D4); the research ledger lives in git |
| Judging hardware is unknown (Discord mentions AWS H100, L40 and L4) | Dry run on a 24 GB L4 |
| Process eats the calendar | Standing approvals inside caps; councils only for big spends |
| The release is rushed | MIT is chosen and the scaffold is in pull request 3; a minimal compliant package by 20 December (tee's handoff) |
| EduceLab-licensed scans (PHercParis4, PHerc1667, Frag1) cannot be redistributed | The release publishes coordinates, normal signs, derived labels, SHA-256 manifests and a fetch-and-build script, never their raw CT (tee, 5 December); the organizers are asked whether that is enough (NOW.md, D6) |

## Claude's recommendations

These are recommendations, not decisions. tee decides.

1. **Make blind legibility the first yardstick**, from the baseline on (see "How we measure").
2. **Give standing approvals inside hard caps**, so the agents do not wait a day on a relay between two cheap steps.
3. **Keep process in proportion.** A 15 CU run needs the audit and the blind read, not a multi-round council. Save councils for spends of 25 CU or more and for $20K builds, as the rules already say.
4. **Repair D: as soon as nothing writes to it.** The small irreplaceable files are on Drive (MAIN-039), but most results are still only on D:.
5. **Keep the release moving.** The license (MIT) is chosen and the scaffold is in pull request 3; the write-up should not wait for 9 January.

## After 10 January

Other prizes stay open until 25 June 2027: First Letters ($50K per scroll, 5 left), the Paris 4 title ($50K) and the 2027 Grand Prize ($1M). The Monthly Progress Prize ($20K) runs every month. First Letters was closed until a sharper detector reads known passages; if the 3D model gets there, reopening it is the obvious next move. Decide in January.

## Decision log

| Date | Decision | By | Record |
|---|---|---|---|
| 23 Nov | Deciphering first, prizes second | tee | project memory |
| 2 Dec | Focus locked on the $150K 3D Ink prize; Monthly Progress Prize second | lead (Gemini) | MAIN-019, MAIN-029 |
| 3 Dec | Phase B design approved by both blind council families | council | MAIN-032 |
| 3 Dec | Stage 0 approved; December geometry release approved; 50 CU cap for Stage 0+1 | tee | MAIN-034 |
| 4 Dec | Synthesis recommends skipping December $20K (awaiting tee) | lead | MAIN-036 |
| 5 Dec | Plan corrected after two second-opinion reviews of the reorganization: MAIN-034's no-teacher test and 1,024-tile timing benchmark restored (left out by mistake), the council rule for $20K builds, and the L4 caveat | Claude | pull request 1 |
| 5 Dec | "Owner Locks" A, B and C (skip December $20K; Stage 1 as one sequence inside 50 CU; Stage 2 after Stage 1's dev gate) recorded as ratified; tee's own words not on record | lead (Gemini) recorded it; tee to confirm | MAIN-037 |
| 5 Dec | Phase 1A merged into `main` and pushed (`1d2ed4a`) without a pull request | lead (Gemini) | MAIN-037 |
| 5 Dec | Pull request 2 (the Stage 1 wiring checks) merged into `main` (`27f2309`) before the baseline | tee ("merge first then") | CLAUDE-006 |
| 5 Dec | Phase 1B baseline and Workstream C briefed: the D: backup, the baseline, the z-ROI inference script, the training-region manifest and the DINOVOL v3 gate; no Phase 1C or Stage 2 GPU run in that session | tee | project chat, 5 December |
| 5 Dec | Phase 1B cut from 800 to 160 updates, because 800 would have cost about 36 CU against its 12 to 15 CU budget | the Phase 1B session (Claude), reported to tee | MAIN-038 |
| 5 Dec | The release never redistributes EduceLab raw CT and publishes coordinates, normal signs, derived labels, SHA-256 manifests and a fetch-and-build script; the exempt DINOVOL 781k test moves to about 8 to 9 December, after Phase 1B is scored; development stays off the reserved regions until 28 December, with one read-only sanity check during the 2 to 4 January dry run; the dated runbook above; no Phase 1C or Stage 2 GPU run until tee reviews the Phase 1B scorecard and blind panels; stop and re-plan if Phase 1B is not visibly sharper than Arm T | tee | project chat, 5 December (handoff) |
| 5 Dec | Workstream C merged into `main` (`edaec25`) after two Codex CLI review rounds | Claude, as tee's brief asked | MAIN-040 |
| 5 Dec | Plan updated for tee's handoff and the Phase 1B result, after the second review round of the reorganization | Claude | pull request 1 |
| 5 Dec | Changes reach `main` only through a pull request, never a direct push or fast-forward ([AGENTS.md](AGENTS.md) section 2a) | tee, by voice through the project coordinator | CLAUDE-009 |
| 5 Dec | Pull request 1 (the reorganization) squash-merged into `main` (`6a65375`); its branch kept | tee (decision card) | pull request 1 |
| | _Record tee's answers to D1 to D7 here_ | | |
