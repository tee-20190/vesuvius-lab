# Plan to 10 January 2027

_Written 4 December 2026 by Claude from the 3 December council design (MAIN-032, MAIN-034) and the 4 December synthesis milestones (MAIN-036, section 7); updated 5 December after Phase 1A landed on `main` (MAIN-037). Change it only when a gate, a date or the goal changes, and log the change at the bottom. Private, like everything in this repository._

## The goal

Win the **$150K 3D Ink Detection Prize**, due **Sunday 10 January 2027, 11:59 pm Pacific**, and release the method openly so anyone can use it on the scrolls.

The rules that shape everything (full text and sources in [docs/prize-rules.md](docs/prize-rules.md)):

- The input is one raw CT crop, at most 2.5 mm on a side (256³ voxels at 9 µm fits). No segmentation, no mesh, and nothing from outside the crop, except blending overlapping predictions.
- The win bar is legible text, 10 or more consecutive letters, in at least 5 of the 13 reserved regions. The reserved regions are the top third (highest z) of each Grand Prize scroll volume. The method that recovers the most text wins. If nobody reaches the bar, the organizers may award part of the prize.
- Nothing from the reserved regions may be used for training, in any form. The official DINOVOL checkpoints are exempt.
- The same method must run unchanged on every scroll. The judges may run it on unreleased data.
- By the deadline, code, weights and training data must be public under an open license, with an inference script for a whole volume or a z range, and a write-up that lists every training volume and region with coordinates. Submission is a Google Form.

## The bet

A 3D model that looks at a raw crop, finds the papyrus sheet itself, decides which face carries the writing (or abstains), and paints ink sharply enough to read letters.

What we already know (details in [research/FINDINGS.md](research/FINDINGS.md)):

- Ink can be located inside a raw crop with no training at all (Arm T, average precision 0.736 on the known PHerc0846B passage), but the result is blobs, not strokes.
- A trained 3D network can carry signal to a scroll it never saw (V2.0, 0.677 on PHerc0139-w040).
- Tiny 3D networks trained from scratch on a few dozen blocks memorize and fail (V1 and V1.1, chance level).
- Hand-made rules for which face carries the writing do not work at 9 µm (chance level), so the model must learn it.

The Stage 1 model (the paired-face 3D student, `src/vesuvius_lab/ink3d_paired_face.py`) is built to close exactly the gap between "ink in the right place" and "strokes you can read". Since 5 December it has a trainer and a Colab job on `main` (`src/vesuvius_lab/ink3d_stage1_trainer.py`, `scripts/colab_pipeline/job_stage1_paired_face.py`), and short CPU checks on real bank pieces pass (MAIN-037; pull request 2 adds checkpoint reload and a real-gradient audit). It has not had a real training run yet.

## Milestones

The dates follow the synthesis, with the first two steps moved by up to two days because the decisions were still open on 4 December.

| Dates | Milestone | Done when | Owner | Compute |
|---|---|---|---|---|
| 5 to 7 Dec | **Decisions and the correctness PR.** Mostly done on 5 December: Phase 1A (MAIN-037, `1d2ed4a`) put the paired-face trainer on `main`, signed the bank (scan handedness and which face is written), added the firewall alias and halo, the equal-FPR and anti-bleed scores, and kept w045 apart; pull request 2 adds the CPU check that checkpoints reload and every head gets a real gradient. Still open: panel renders for every run | tee's go is given; Codex signs off; tests pass | tee, Gemini, Codex, Claude | 0 |
| 6 to 8 Dec | **Stage 1 baseline** on the signed bank, without Frag1, with EMA weight averaging and soup; a short metering run first, because the job has no compute cap of its own | Scored on the clean dev split, frozen panels read blind; stop rule applied; the 1,024-tile timing benchmark run (150 ms a tile or less, MAIN-034) | Gemini, Codex | 15 CU or less |
| 8 to 15 Dec | **Single-change tests**: donor swaps (+0343, +0500P2, with and without 1667), split ink decoder with centreline loss, back-face negatives, no teacher against the offline e041ca87 teacher (MAIN-034) | Each change kept only if the dev score and the blind read both improve | Gemini, Codex | 30 CU or less |
| 16 to 28 Dec | **Stage 2 scale-up**: the best Stage 1 model scaled up; the exempt DINOVOL 781k teacher and Paris 4 Radon reconstruction tested against it | Two model families, reading blind, see crisp strokes on the frozen PHerc0846B, PHerc0306B and PHerc0211 panels | Gemini, Codex, blind readers | Set at Gate 3 |
| 30 to 31 Dec | **Freeze**: final weights hashed; the one PHerc0841 evaluation; dependency check for the upstream `transforms` removal | Weights and the evaluation logged with hashes | Gemini, Codex | small |
| 2 to 4 Jan | **Dry run** on a clean 24 GB L4 machine, the smallest GPU named for judging (on Discord, unverified; see [prize rules](docs/prize-rules.md)): whole-volume and z-range inference in a fresh container. It is the one planned exception to the top-tier GPU rule in [AGENTS.md](AGENTS.md) section 1, so it needs tee's OK | Runs end to end; the 2.5 mm locality test passes | Gemini | small |
| 5 to 7 Jan | **Compliance audit**: coordinates of every training volume and label; zero overlap with reserved regions; licenses; organizer clearances archived | Codex signs off; blind release review passes | Codex | 0 |
| 8 to 9 Jan | **Public release and form**: code, weights and data public; write-up; Google Form submitted | Submitted with 24 to 48 hours to spare | tee submits | 0 |

## Gates and budget

- **Gate 1, Stage 1:** recorded as approved in MAIN-037 ("Owner Lock B": Stage 1 as one sequence inside the cap); tee to confirm (see [NOW.md](NOW.md)). Inside the Stage 0+1 cap of 50 CU, of which 0.52 is spent: baseline 15 CU or less, single-change tests 30 CU or less.
- **Gate 2, December $20K:** recorded as skipped in MAIN-037 ("Owner Lock A"); tee to confirm.
- **Gate 3, Stage 2:** opens only when Stage 1 clears its dev gate ("Owner Lock C" in MAIN-037). Its budget is set then.
- **Compute bank:** about 3,272 CU, plus 2,000 a month. Top-tier GPUs only (G4, H100, A100); CPU-only work (crop banks, surface growth) runs on CPU high-memory machines, never on GPU machines. See [AGENTS.md](AGENTS.md) section 1.
- **The council** (blind Claude and Codex both voting go) is required before any single campaign of 25 CU or more, and before any $20K Progress Prize build.

## How we measure

1. **Primary: can a blind reader read it?** Every run renders the frozen known-answer panels, mixed with controls, and two model families score them blind on the 0 to 3 scale our fast blind packs already use (3 means letters are legible). A run counts as progress only if the known passages read better and the controls stay clean.
2. **Secondary: pixel scores** (average precision and related measures) on the clean dev split: the clean PHerc0139 windows and the PHerc0814 validation set. The PHerc0846B, PHerc0211 and PHerc0306B panels are controls, never training data.
3. **Final, once:** a single locked evaluation on PHerc0841 at freeze. It is never used to pick checkpoints.

Why legibility first: the judges score letters, not pixels. Arm T scores 0.736 average precision and still produces unreadable blobs, so a pixel score alone can say "progress" when there is none.

## Risks

| Risk | What we do about it |
|---|---|
| The output stays blurry | Blind legibility from the first run, and the stop rule after the baseline |
| The paired-face model has only had a 4-update smoke test, and the Stage 1 job has no compute cap: it runs all 800 updates whatever they cost | The CPU wiring check (pull request 2) before any GPU spend; a metering run of about 20 updates first, then `--max-updates` sized to the 15 CU cap |
| The bank's orientation rests on the geometry witness alone for three training segments (60 of 160 pieces, about 37% of draws), and the sampler gives one zero-ink PHerc0009B piece 12.5% of draws (CLAUDE-004) | The trainer's owners decide before or after the baseline; the receipt now counts draws per piece, so the baseline can report those pieces apart |
| Training data is mostly old 54 keV scans (116 of 176 training pieces), and Frag1 shows no transfer | Baseline drops Frag1; donor swaps are tested one at a time |
| Leakage from reserved regions or PHerc0841 | Firewall in code, a coordinate manifest for every training region, Codex audit |
| The D: drive fails | Mirror to Drive, then repair (NOW.md, D4); the research ledger now lives in git |
| Judging hardware is unknown (Discord mentions AWS H100, L40 and L4) | Dry run on a 24 GB L4 |
| Process eats the calendar | Standing approvals inside caps; councils only for big spends |
| The release is rushed | Write-up and license chosen by 20 December, not on 9 January |

## Claude's recommendations

These are recommendations, not decisions. tee decides.

1. **Make blind legibility the first yardstick**, from the baseline on (see "How we measure").
2. **Give standing approvals inside hard caps**, so the agents do not wait a day on a relay between two cheap steps.
3. **Keep process in proportion.** A 15 CU run needs the audit and the blind read, not a multi-round council. Save councils for spends of 25 CU or more and for $20K builds, as the rules already say.
4. **Back up and repair D: first.** It is cheap, and losing it would cost weeks.
5. **Start the release now.** Pick the license and draft the write-up skeleton by 20 December; both are required, and neither should be written on 9 January.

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
| | _Record tee's answers to D1 to D6 here_ | | |
