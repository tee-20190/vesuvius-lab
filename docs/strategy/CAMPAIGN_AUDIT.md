# Campaign Audit: Vesuvius Challenge campaign, to 2 December 2026

**Auditor:** Claude (Fable 5.2). Independent, adversarial, advisory only. Nothing here is a rule, a freeze or a gate. Every item is a finding or a recommendation for the human and lead team to accept or reject.

**Evidence:** every file in this folder, `01` to `12`, including the live V2.0 code under `10_CURRENT_3D_INK_V2_CODE/`. Nothing outside the folder was read. Citations give the ledger ID, or the file and line (`06` l.288 means line 288 of `06_DIRECTION_HISTORY.md`). Figures I derived myself are marked as mine and worked in the appendix.

---

## 0. Bottom line

The scoreboard on 2 December reads 0 prizes, 0 blind-verified new letters and 0 public releases (`07` l.43). Behind it sit about 151,000 lines of authored code, about 5,000 cm² of grown surface, four whole-scroll screens covering 40,854 cm², thirteen completed waves, two Progress entries and two 3D-ink pilots.

1. **One pattern explains most of it.** The campaign has built instruments that say "no" with great rigour and has never shown that they can say "yes" to anything fainter than the one passage another team already found (PHerc0846B). Seventeen gated attempts (13 waves, 2 pilots, 2 entries) returned seventeen negatives. Each was logged as a fact about the scrolls, the physics or the entry, when it may be a fact about the instrument.
2. **Ink at 8–9 µm is limited by supervision and coverage, and the effort went into models, physics and gates.** Geometry, where signal is abundant and self-checking, is where the team wins in CPU-minutes. Those wins are on the shelf.
3. **The live plan repeats the pattern.** 3D Ink V2.0 trains a 15.8M-parameter network from scratch for at most 13 to 16 minutes per arm, on 56 blocks by code default, then applies a "hard kill gate" on a validation strip that held about 15 mm² of scored labels in V1.1, where the nulls ranged from 0.352 to 0.532 AP. Wave-15 is on the only one of the four top-ranked zero-pending scrolls that is not a Grand Prize scroll, so it cannot count toward the $150K prize, and its gate ratios (2.0× to 4.8×) are below those of leads that never got past 2+2.
4. **The rules are strict in the wrong places.** Four self-imposed rules are tighter than the 3D-ink prize rules exactly where it costs most: no DINOVOL, no training on the legal lower two-thirds of the 13 prize scrolls, scratch-only, and PHerc1447 sealed although it is one of the 13. The one place the prize rules do bite, reserved-region exposure of the 2.5D detectors you plan to distil from, is unaudited.
5. **The leap I recommend.** Make the $150K 3D Ink prize the primary target, and stop trying to learn ink in 3D from a few cm² of labels. Turn the asset that works (hard-negative-hardened 2.5D detectors plus whole-scroll screening) into a segmentation-free detector that runs inside a 2.5 mm crop with no training, prove it on known answers, then distil at scale. Point waves only at scrolls that count twice (First Letters and Grand Prize). Publish the small true things.
6. **Honest odds (my subjective estimates).** On the current path: under 1% for the 3D prize and low single digits for a First Letters win by 10 January. With the redirect: perhaps 3–8% and 5–10%. The most likely result on 10 January is still $0, so the plan should also be judged by what it leaves standing for June 2027: a working segmentation-free ink detector, a public track record, and the geometry stack.

## Limits of this audit

- **Waves 10–12 are not documented in the folder.** There are a handful of indirect mentions, including a commit that protects "Wave-11/12 leads" from hard-negative mining (`09` l.16). I cannot tell what happened to `PHerc0826_ct17_nw3`, the campaign's best lead, after the 29 November rendering fixes.
- **The ledger speaks of six "killed" scrolls and eleven "alive" ones** (MAIN-001, MAIN-013). The folder does not list them.
- **Entry A's blind reviews are absent.** The brief lists "Entry A verification receipts" and a "Wave-13 audit receipt" under `11_…`; that folder holds three files and neither is among them. I audit Entry A from the ledger only.
- **The V2.0 launch command is not in evidence.** I audit the code defaults and say so where it matters.
- **Four things I flag but could not check:** the z-ranges of the hard-negative and validation banks, whether PHerc1447 ink labels are public, the exact wording of the 3D-ink rules, and which PHerc0814 mesh the V1.1 run used (its receipt records no mesh URIs).
- **`12_…` lists `paris4-title-hunt` at 3,304 Python files and 1,661,311 lines.** That is almost certainly a vendored environment and I exclude it. It is also worth knowing before that staging tree is ever published.
- **CU accounting is inconsistent** (2,112.81 on 28 November, 4,329.26 on 29 November; `06` l.170, l.196). I use only the 29 November to 2 December interval.
- **Conflict of interest.** One of the two Entry B blind judges was the same model family and version as this auditor, and Claude models are one of the two blind readers in every wave. I weighed the Codex Entry B review separately; it reaches the same verdict through a different defect (D = 0).
- **The brief calls the entry reviews "external".** They were internal model judges. No person outside the project has seen any of this work.

---

## 1. Everything we are doing wrong

Ranked by damage to winning prizes within each group.

### 1a. Scientific and ML mistakes

**1. No instrument's sensitivity has been measured since 24 November, and the one measurement that exists is bad news.**

- Every detector, both gates, the whole-scroll screen and both readers are calibrated on one positive, the PHerc0846B awarded passage (`argus_v2_step800` 35.19× forward/reverse; `r3_q4_v1_s500` 130.8×; readers 16/16 = 3 in MAIN-013), and on blanks (0/154 controls at ≥2).
- The only reading of *other* known writing is the 24 November dry run (`06` l.283-288; two Codex sessions, exploratory, a different pack format). A 3 went to 7 of 20 readings of forward known writing. A 2-or-better went to 19 of 20, and also to 4 of 18 reversed controls and 6 of 10 PHerc0800 panels. In Codex's audit a made-up reader that scored by mean grey alone qualified in both slots (`06` l.287). The report's conclusion: "A score of 2 is not evidence of writing; a score of 3 may be."
- The wave rule promotes only on 3+3. If a 3 lands on about a third of readings of ordinary known writing, about one known-writing window in eight clears 3+3 (0.35², my arithmetic, assuming independent readers; an order of magnitude, not a measurement of the wave protocol). The rest goes to forensics or a hard kill.
- Candidates are admitted at a ratio of 2 or more (1.5 with high excess, `WAVE15_PHERC0483B_SPEC.md` §3) when the only real positive sits at 35× to 130×. At that margin faint true positives and the detector's false-positive tail look the same. PHerc0257 Cluster A shows the bind: 16/16 readings at 2 (Fisher p = 1.49e-16 against controls) on a 2 cm intact pocket in sheets that are otherwise 99.5–99.7% blank, no way to say whether the pocket is faint ink or relief, and a hard kill as the protocol's answer (MAIN-013).
- **Cost:** thirteen waves of kills cannot separate "no ink here" from "ink below our threshold". The ledger still carries scroll-level verdicts: MAIN-001's operating rule is to "skip all 6 killed scrolls". Where the folder gives coverage it is single-digit percent (about 1–3% per scroll on 27 November, `06` l.157; under 6% on PHerc0813, `08`).

**2. A supervision shortage is being treated as an architecture problem (3D ink).**

- V1 trained for 104.5 s and 174.2 s per arm. V1.1 trained for 458.5 s and 687.2 s (1,200 updates) on 56 blocks with 0.73M parameters and one seed. `07` files both as "Falsifications".
- The V1.1 forensic table shows Arm A reached AP 0.9026, 0.9590 and 0.9597 on seen PHerc0814 and PHerc1667 blocks, and 0.5519 against prevalence 0.6718 on a strip of the same PHerc0814 segment 1.51 mm away. That is memorisation of eight blocks per segment. The "completely flat `l_ink`" in the brief is an artefact, as the forensic itself explains: single-update losses (0.868 to 1.017, last-20 mean 0.9365) from a model whose train-block AP had risen to 0.90–0.96.
- The forensic blames receptive field ("cannot see even half of a single Greek letter"). Context does matter to the 2.5D models (MAIN-009). But a network that fits its training blocks at 0.90–0.96 and falls below prevalence 1.5 mm away is short of data before it is short of field of view, and a community 3D ResNet-18 at 9 µm reports AP 0.794 to 0.849 (`07` l.16). Official native-grid labels on the two development scrolls total 2.55 cm² (PHerc0009B) and 0.54 cm² (PHerc0814) (`06` l.323).
- V2.0 answers with 21.6× the parameters (732,753 to 15.8M). By code default it draws 56 blocks from the same seven segments (`job_ink3d_pilot.py:916`, 8 per segment) where the plan says "200+ aligned blocks". Its optimiser budget is capped at 3.5 CU per arm against 6.0 in the older branch (`job_ink3d_pilot.py:491`, `:499`), which is at most 945 s on an A100 (`ink3d_pilot.py:59-71`). V1.1 needed 0.59 s per update for a network one twentieth the size on 96³ crops. Cropping 192³ blocks to 160³ leaves 32 voxels of travel, so each block is close to one sample.
- The plan's own "highest data-scale multiplier (20–100×)", Jordi's 2D-to-3D pseudo-labels, is scheduled third: "ONLY after V2.0 clears PHerc0814-val". The lever most likely to fix the failure is offered as a reward for passing a test that most plausibly fails for lack of it.

**3. The labels have no blank class, and the metrics are dominated by prevalence.**

- No labelled public segment holds blank papyrus at window scale. The largest ink-free square is 0.24 cm² (`06` l.309).
- In the 3D pilots the "blank" crops contain thousands of ink voxels and label prevalence runs from 0.39 to 0.87. On PHerc0139-w040 the voxel prevalence is 0.8691, so "+0.15 AP over prevalence" is arithmetically out of reach there (ceiling +0.131). The same PHerc0814 validation set carries two prevalences: 0.3911 in `PILOT_V1_1_RESULTS.json` and 0.6718 in the forensic table.
- In V1.1 the sheet-brightness head alone scored 0.8159 on w044 against prevalence 0.6908, while the ink head scored 0.5531. The metric rewards "is the mesh on papyrus here" at least as much as ink.
- Real prevalence on a searched sheet is probably well under 1% (PHerc0257 Cluster A: 99.5–99.7% blank). Models and metrics tuned at 40–87% say little about that regime.

**4. Kills and hard negatives were minted before the renderer was shown to be broken, and never re-qualified.**

- The 29 November laser-focus diagnostic, run on the Wave-9 renders of the best lead (`06` l.206-210), found a half-integer Z-interpolation sawtooth (−18.52% mean), candidate panels rotated upside-down by 165–171° while anchors were upright, edge-crop truncation and autofocus clipping. On 30 November EXP-20261130-011 found mirror reversal (det = −1) on 57 of 96 patches (59.4%; 8/8 on PHerc1545 and PHerc0490B). The fix is enforced from Wave-13 on.
- The folder does not record which earlier waves each defect touched. Mesh handedness is a property of the grown surface, so mirrored candidates beside correctly handed anchors were plausibly the norm through Wave-12. Autofocus was in use from Wave-7 (`06` l.176).
- The blind-verified hard-negative bank (35 windows after Wave-6, 40 after Wave-9; `06` l.175, l.202) was assembled in that period and trained `argus_v2`, `r3_v2` and their successors.
- Nothing in the folder shows the bank or the early kills were re-read with the fixed renderer. If any window holds faint real ink, the detectors have been trained to suppress it. `PHerc0826_z6700_f35` is the one to look at first (my inference; it may well be adhesion): both backbones still fire on it after hard-negative training, it is the "correlated FP wall" that motivated the coupled model (MAIN-004), and its blank label comes from the Wave-6 read.

**5. "Wins" measured on seen material, on synthetic data, on one anchor, or true by construction.**

- Entry A: Dice 0.8648 to 0.9871 on PHerc0139-w035, which is in reader-v3's training config (EXP-20261130-013).
- Track A reports "unseen PHerc0814" AUC 0.8838 and 0.9027 (`06` l.184, l.204). The 25 November standing decision says no public detector is unseen there: `reader_v3` "inherits exposure to PHerc0343P, PHerc0009B and PHerc0814" (`06` l.324).
- Engine B: pixel AUC 0.6366 on PHerc0846B. Pooled over all 586,717 ground-truth pixels of PHerc0139-w035 it is 0.5232 against 0.4768 reversed, and 0.5433 on its best PHerc0211 tile (shelved README l.18-20).
- Engine A: 0 wrong-wrap jumps on synthetic phantoms. The live figures (15.07× and 11.22×) are compression ratios with no ground truth.
- Entry B: "certified" is true by construction (`surgical_prune.py:587-591`, Claude review).
- `verify_uv_xyz_uv_roundtrip` checks the geometry on a flat synthetic 10 × 10 plane (`ink3d_dataset.py:741-771`). On real data 44.6% of blocks were misaligned.
- Detector selection: eight or more checkpoints ranked on a bank of 10 to 12 windows, where one window is 8.3 points ("2/12 new record", "3/12", MAIN-004).

**6. The same multiplicative-head failure, twice in three days.**

- MAIN-008 multiplied an 83K-parameter scratch branch into a converged 34.55M backbone for 500 steps. Local AUC was 0.5303 and PHerc0846B forward share at 0.50 collapsed 31× (0.1268 to 0.004077). EXP-20261130-015 had titled this idea "Convergent #1 ML breakthrough" on the strength of "100% 2-session convergence", which is two model sessions agreeing with each other.
- 3D Ink Arm B outputs `h·k`. `h.sigmoid()` never exceeded 0.491 because the recto mask labelled 84.13% of bright neighbouring wraps as void, so every prediction was "all zero" at 0.5.
- In both cases a product with an untrained or mis-supervised factor destroyed a signal the other factor carried.

**7. Forensic conclusions became plans without being re-verified.**

- The V1.1 forensic says PHerc0814 needs a `[-8,-7]` px label shift (NCC −0.0232 to +0.7790), and the V2 plan repeats it. The V2.0 code applies `(0, 0)` to PHerc0814 and records the opposite measurement for the mesh in its registry: NCC +0.7534 at `[0,0]`, −0.0990 at `[-8,-7]` (`ink3d_dataset.py:287-303`). The V1.1 registry in the same file lists the same mesh (`:167`), and the V1.1 receipt records no mesh URIs. Either V1.1 was already UV-aligned on the gate scroll, so the forensic's first cause never applied there, or the mesh changed between diagnosis and fix and nothing documents it. In both cases a "proven" cause did not survive contact with the code.
- Paris4 and PHerc1667 (five of seven training segments) run at `(0,0)` with no NCC receipt in evidence. Two of the three Paris4 segments are ones V1.1 could not fit even on its own training blocks (0.6739 against prevalence 0.7180; 0.7584 against 0.7768). The plan's remedy, "2.4→9.6 µm degraded cubes", was not built: `degrade_hires_to_native_survey` (`ink3d_pilot.py:195`) is defined and never called in the V2.0 code.
- Held-out AP sat below prevalence by 0.12 to 0.14 on three of four sets (PHerc0814-val, w044, w045). A consistent sign is not noise. The forensic does not explain it.

**8. The physics insight has not been turned into a requirement.**

- Theorem 1 (`PHYSICS_3D_CHANNELS_SPEC.md` §3.2) says a thin ink film on the recto face is, to first order, the same as shifting the sheet by half the film's thickness and thickening it by the whole. Ink is then visible only as a stroke-scale pattern of sub-voxel changes in face position and thickness, which needs surfaces accurate to well under a voxel.
- The surfaces in use are not: the published mesh sits a median 1.5 voxels off the CT crest (EXP-20261130-023); 44.6% of blocks had the density peak more than 18 µm from the mesh; VC3D patches drift off-sheet over 60–75% of their area (`06` l.157); three growth seeds agree within 3 voxels on 8.6% and 21.5% of surface (Entry B reviews); the public HerculeX sheet follows the awarded PHerc0846A mesh over 0.244 cm² of 8.338 cm² (`06` l.310).
- The one supervision with continuous ink density, fragment IR, has never been used: `ir` and `ir_mask` are hard-coded to zero in the crop rasteriser (`ink3d_dataset.py:609-610`) and IR is scheduled only for V2.2. The design's teacher arm, its PHerc0172 and PHerc0306B evaluations, and its +0.03 AP effect size within 30 CU (`DESIGN_3D_INK_V1.md` §6) were never built either.

### 1b. Engineering and process traps

**1. Gates that have never passed anything and have no positive control.**

- Thirteen waves produced 0 results at 3+3. Two pilots produced 0 passes. Two entries produced 0 releases.
- `AGENTS.md` l.46 already says what is needed: "Every gate must carry a known-answer derivation and a reachable pass condition. Never build a bench whose only possible outcomes are `HOLD` and `INCONCLUSIVE`." The V2.0 verdicts are `PASS_PROMOTE_V2_1` and `FAIL_HOLD_FOR_FORENSICS` (`job_ink3d_pilot.py:455`), on a test with no known-answer derivation and a pass condition that is not realistically reachable (§6).
- The lesson was already in the record. On 24 November Codex showed, in a proxy test, that upstream's screen "would have passed over a surface that won a prize": its probes read 1.7% and 3.5% against a 10% pass mark on the PHerc0846B finder's own surface (`06` l.311). A threshold set without positives misses real ink. The team wrote that down and then set its own thresholds the same way.

**2. There is no external feedback loop.**

- 0 pull requests, 0 issues, 0 questions to organizers in evidence. MAIN-005 recommended a three-sentence clarification to the organizers on 30 November; nothing in `07` shows it was posted.
- The release gate has two outcomes, ship or drop. Both entries were dropped and recorded as "0 reputation damage". The judges were right that neither package was a $20,000 entry. The drop still discarded what was true inside them: `--resume-opt local` on a schedule gives +22.3% and +27.8% accepted area at 1.66–2.01× wall time; the Zarr 3 thread-pool spinlock fix (MAIN-017); the honest result that stock three-seed consensus matches the "certified" pipeline at 50–60% of the compute. The Claude review named the honest form: a field note.
- The ledger section "Shipped & Verified Code/Prize Deliverables (4)" contains nothing that left the project.

**3. Code volume and receipts are counted as progress.**

- The main repo holds 107,093 lines (`src` 43,149, `scripts` 34,310, `tests` 29,634) and the staging packages another 43,777. `train_ink_detector.py` alone is 8,941 lines. The Entry B reviewers found a 1,242-line README, 44% of `src` (9,037 lines) unrelated to the live evidence, a quickstart that reads a directory a stalled run never writes, and a shipped default preset that was never run live.
- The receipts and tests (837, then 895 passing; `06` l.166, l.195) verify that the code ran as written. Every major defect was found by someone looking at pixels or a known answer: the Stage-1 mask that blanked 39–46% of each piece (`06` l.257), 8.64 µm data fed un-resampled, the four rendering bugs, mirror reversal on 59.4% of patches, 44.6% normal-axis misalignment, the recto-mask bug.
- A current example: receipts record `augmentation_policy = "xy_rot90_only_no_zflip"` (`ink3d_pilot.py:55`) while the function also applies a mirror in X (`ink3d_pilot.py:149`). The receipt will be hash-perfect and inaccurate.

**4. GPU credits are spent on work that is not GPU work.**

- V1.1 billed 18.84 CU for 5,650.8 s, of which 1,145.7 s (20.3%) was optimiser time. The rest was crop-bank streaming, rasterisation and evaluation on an A100. V2.0 keeps that design, and adds a post-snap alignment check that aborts after the downloads (`ink3d_dataset.py:1252-1256`).
- The "≤ 8 CU" figure for V2.0 is written into the hyperparameters and not enforced (`job_ink3d_pilot.py:492`). On V1.1's proportions the run will bill about 20 CU (my estimate).
- Wave-15 has held an A100 for 19.67 hours, about 236 CU at the 12 CU/h rate the team's own code assumes (my estimate). In that time all twelve seeds finished VC3D growth, which the evidence shows to be an OpenMP and OpenBLAS CPU solver (`06` l.186-187), and GPU reading had reached two patches (`07` l.33).
- Meanwhile the $150K experiment waited on HTTP 503 for 28 probes.

**5. Micro-iteration with forking paths.**

- Eight or more detector variants in five days (`step500`, `argus_v2_step800`, `r3_v2_step600`, `r4_v3`, `argus_q4_v2_s500`, `r3_q4_v1_s250/s500`, `v8in_q4_s500`, `coupled_r3_h1_v1`, X′), each "Pareto-evaluated" on the same small bank.
- V1, V1.1 and V2.0 followed one another within about two days of the prize announcement (the nine most recent commits in `09`), each at 19 CU or less. Each cycle is pilot, forensic, micro-fix, re-gate. None was large enough to answer its question.

**6. The author of a design never reviews its implementation.**

- `AGENTS.md` §3 bars Claude from ML training code, loaders and gating logic. The 3D track is nonetheless built on two Claude specs (`DESIGN_3D_INK_V1.md`, `PHYSICS_3D_CHANNELS_SPEC.md`), implemented by other agents with no author review.
- The drift is large: no teacher arm, no IR supervision, no degradation of high-resolution donors, a different evaluation set, and a 30 CU, +0.03 AP design replaced by an 8 CU gate at +0.15. The recto-mask bug cost two pilots and 33 CU and sat in a target rasteriser, the kind of code a read-only review catches in an hour.
- I am a Claude-family auditor, so discount this point for bias. The narrow version stands on the evidence: every 3D-ink defect so far was in labels, masks, splits or metrics, and none was in optimiser settings.

**7. The ledger rewards artefacts and hides gaps.**

- Eighteen entries sit under "Proven Breakthroughs" beside a scoreboard of zero. A calibration run (MAIN-001) is filed as one of them, and the two dropped entries are filed under "Shipped & Verified".
- Waves 10–12 are missing. "Cumulative 0/154" controls sits beside Wave-7, where Codex scored two of eight reversed controls at 2 (`06` l.177); the ledger does not say how the two are reconciled.

### 1c. Strategic and prize-selection errors

**1. The largest prize inside the horizon is starved and placed behind a kill gate.**

- Between the 29 November and 2 December balances about 981 CU were spent. The 3D-ink track received about 33 of them (roughly 14 for V1 and 18.84 for V1.1), which is 3.3%.
- The whole V2 ladder is budgeted at 48 CU (8 + 15 + 25), 1.4% of what is left, and is headed "Wait Until Wave-15 Harvests" (`V1_1_FORENSIC_DIAGNOSIS_AND_V2_PLAN.md` l.63-66).
- The prize is $150K, closes on 10 January, and the field is open by the Discord record: no strong native 8–9 µm 3D model exists publicly (`07` l.15).
- The next step is capped at 8 CU and can stop the track.

**2. Targets are chosen to avoid collisions, with no weight on ink likelihood or prize synergy.**

- Wave-14 on PHerc1545 was stopped mid-run on seeing 20 pending submissions.
- Wave-15 runs on PHerc0483B: CT rank 11 of 17, 50% clean, no umbilicus or lasagna, 8.64 µm needing a scale match, First Letters only. `08` itself calls PHerc0813 the "Top 0-pending CT #1 scroll overall" (rank 1, 80% clean, native 9.362 µm, published umbilicus, eligible for both First Letters and the Grand Prize, and the site of the team's first 2+2) and still ranks PHerc0483B above it.
- Pending counts are information about where other teams see ink. Twenty submissions on PHerc1545 and thirteen on PHerc0358 are a reason to avoid those scrolls for First Letters and a reason to study them for the 3D prize, which needs letters in five of the thirteen.

**3. The rules are stricter than prize law where it costs signal, and silent where prize law bites.**

- The 3D-ink rules exempt organizer DINOVOL checkpoints, allow all data outside the reserved top third at any resolution, and permit evaluation inside the reserved third (`07` l.14; `gp_top_third_holdout.json`, `scope` and `checkpoint_provenance`).
- The pilots ban DINOVOL, exclude all thirteen prize scrolls from training (`allow_gp_lower=False`, `ink3d_firewall.py:213-216`), train from scratch, and seal PHerc1447 completely (`ink3d_firewall.py:32`). PHerc1447 is one of the thirteen prize scrolls, and the forensic records that DINOVOL v3 was trained with an ink term on it, so ink labels for it exist somewhere.
- In the other direction, nothing shows that the hard-negative bank behind `argus_v2` and `r3_v2` was ever checked against the reserved thirds. See §4.2.

**4. Six tracks in the period.**

First Letters waves, the Paris4 title hunt, two Progress entries, Grand Prize geometry, Track A detector research and 3D ink all received enough effort to produce a null or a draft. None received enough to produce a win. The last 40 commits on `main` (`09`) cover four of the six; the other two live in the staging packages (`12`).

**5. The Progress prize was approached against its grain.**

The published rules "discourage standalone audit and evaluation tools" (Claude review). Competitors' entries are small and specific (`tifxyz-repair` PR #1, a winding-field update, a pose-graph annealer), and on 22 November Paul said the month had no clear front-runner (`07` l.18). The team built a 41,100-line package (Entry B) and two PRs (Entry A), one colliding with open #2664 and one duplicating upstream's `--label-canvas-offset` (MAIN-011), then dropped all of it.

**6. The burn rate does not match the horizon.**

About 981 CU went between the 29 November and 2 December balances, roughly 280 to 330 CU per day. At that rate 3,348 CU lasts ten to twelve days. Thirty-eight days needs under 90 per day, or a decision to buy more.

**7. Nobody has done the First Letters slot arithmetic.**

Five prizes remain for seventeen volumes (`06` l.298). Sixty-nine submissions are pending on nine scrolls (`07` l.8). If valid claims exist on five distinct scrolls, the remaining prizes may already be spoken for, whichever scroll Wave-15 searches. One question to the organizers settles how the slots are allocated.

---

## 2. Everything we are doing right

### Genuine, rare advantages

| Asset | Evidence | Why it is real | Caveat |
|---|---|---|---|
| Whole-scroll screening that passed a known-answer test | MAIN-001: top four hits within 1.0 mm of the awarded surface out of 9,583.53 cm², 0.00% control FPR. Throughput 29–42 cm²/min; a scroll in about five hours (MAIN-014, MAIN-015). | It is the closest thing to a calibrated search instrument in the campaign, and few teams can sweep 10,000 cm² in an afternoon. | Proven on the easiest positive only. No dose-response. |
| Hard-negative-hardened 2.5D detectors | `argus_v2_step800`: 35.19× on the awarded passage, Cons-AUC 0.9507, all-HN rate 0.000026 (2,451× below stock). `r3_v2_step600`: Cons-AUC 0.9527. | Measured on prize-winning text that was not in the fine-tune's training set. This is the campaign's working ink model. | Checkpoints were selected on that same passage. Reserved-third exposure unaudited (§4.2). Hard negatives pre-date the renderer fixes (§1a.4). |
| A blind-reading protocol with demonstrated specificity | 16/16 anchors at 3; 0/46 controls and 0/12 adhesion decoys at ≥2 in Wave-13. The PHerc0257 lead was closed by raw-CT forensics, not submitted. | It stops the team from submitting pareidolia, which is plausibly what much of the 69-submission queue is. Credibility will matter on the day there is something to claim. | Specificity only. Sensitivity unmeasured since 24 November. |
| Zero-ML geometry kernels | ARAP on 743,972 nodes: p95 distortion 15.93% to 8.58%, 0 foldovers, 34 s CPU (EXP-20261130-007). Holonomy winding solver: 3/3 rogues rejected; PHerc1667 16/16; PHerc0211 54/60 and 50/56 (EXP-20261130-022). Seam stitcher: 0/6 wrong-wrap joins (EXP-20261130-008). | Self-verifying results on real meshes, in CPU-minutes. Unrolling is the bottleneck every competitor names. | Weaker on crushed PHerc0211 (suspect-band AUC 0.72). Nothing published. |
| The eight-hour framing of the Grand Prize | EXP-20261130-018: blanket seam review takes 2,975 minutes, 6.2× over the limit; the target is 0.16–0.31 interventions per 100 cm². | It states the Grand Prize as an engineering budget, which most teams have not done. | Arithmetic, not yet a pipeline. |
| Rule and provenance tooling | A 13-volume reserved-third manifest with a verified hash, 74 misfiled HF rows noted, checkpoint lineage audited across 53 public checkpoints (EXP-20261130-012), the rules audit (MAIN-005). | Disqualification is a real risk in a prize with data rules. | Pointed at the 3D crop bank only, not at teacher lineage. |
| Negative knowledge with receipts | Handcrafted CT physics veto at chance (EXP-20261130-001). Six domain-invariance tricks killed (EXP-20261130-003). 2D chirality 0/7 (EXP-20261130-021). Slit-ARAP floor (EXP-20261130-023). Naive 1.129 µm topography AUC 0.5879 (EXP-20261130-020). Cold-start coupling (MAIN-008). | These save real time and are publishable as they stand. | Several are under-powered nulls and should not be read as "impossible". |
| Forensic honesty | The V1.1 forensic found three real defects at 0 CU. Every evaluation carries displaced and shuffled nulls. Uncensored tables. | The nulls are the reason this audit can show the V2.0 gate is noise-limited. | It arrives after the spend, not before. |

### Mirage progress

- **"18 proven breakthroughs" and 895 passing tests.** Counts of artefacts.
- **Geometry heads "converging hard" in the 3D pilots** (`l_n` 0.516 to 0.067). The network learned the mesh it was given as a label. It says nothing about ink.
- **2+2 promotions and "three-wave replication" on PHerc0826_ct17_nw3.** Both readers looked at output from the same detector on overlapping surface, and a different detector on the same region scored 1+1 (`06` l.201). That is agreement about one render, not independent replication.
- **0/154 controls called "calibration".** It measures one error rate of two.
- **Infinite or 100×-plus forward/reverse ratios.** Ratios with a near-zero denominator on small windows.
- **Chirality locks (671/671 pairs) and SHA-pinned specs.** Necessary plumbing.
- **Engine A and Engine B headline numbers.** Synthetic or single-anchor (§1a.5).
- **Entry A and Entry B verification** (Dice 0.9871; 705 tests; "5/5 certified gates"). Seen material and by-construction checks.
- **Square centimetres grown.** Surface that drifts off-sheet over most of its area is not coverage of ink.
- **Pareto evaluations on 10–12 windows.**

---

## 3. The story the results are telling

**The single pattern.** The campaign has two kinds of problem and uses one method on both. Where truth is dense and checks itself, as in geometry, a small experiment with a hard gate is the right tool, and the team wins in minutes. Where truth is scarce and has to be bought with supervision, coverage and sensitivity, as with ink at 8–9 µm, the same small-experiment-plus-hard-gate method can only return nulls. The campaign then records each null as a property of the scroll or of physics. Rigour of process has been standing in for power of measurement.

Three mechanisms sit under that, and each is documented.

1. **One positive operating point.** Everything is tuned to say yes to PHerc0846B-grade ink and no to blanks. Nothing in between has been characterised.
2. **A supervision deficit.** A few cm² of labels, from other scrolls, with no blank class, often misaligned by more than the signal's own depth.
3. **Surface dependence.** By Theorem 1 the signal lives within a voxel or two of the true recto face. The surfaces miss it by more than that over most of their area.

A fourth condition lets the first three persist: **no outside feedback**. Every calibration is internal.

| Outcome | What the evidence says happened |
|---|---|
| Waves 1–13, 0 new letters | Admission at 2× to 5× against a positive at 35× to 130× fills the packs with windows where faint ink and false positives cannot be told apart. Readers who give a 3 to about a third of ordinary known writing then reject them, correctly on what they are shown. Through Wave-12 many candidates were probably mirrored as well, and some were upside-down or blurred. |
| PHerc0257, intact blank pocket | The detector fired on a 2 cm delaminated pocket. By Theorem 1 a local change in face position is degenerate with ink at this resolution. Readers gave a unanimous 2, the score that 95% of known writing and 22% of reversed controls also received. Raw CT showed the sheets 99.5–99.7% blank and could not say what the pocket is. The ledger keeps it as a "sub-threshold 2+2 lead". |
| PHerc0191, hard kill | Nothing at 0846B grade on the surfaces reached. The result does not speak to fainter ink. |
| Paris4, 0 titles beside a crisp 5753_0 anchor | Where ink is crisp the pipeline sees it (22.0–29.3% against 0.00%). On the 404 chunks of already-segmented wraps there is no title. The places a title is most likely, the unsegmented inner core and the outer verso, were not reached beyond one 14.4 mm² probe (EXP-20261130-006; MAIN-007 caveat). The hunt covered what was accessible. |
| Track A wall | Hard-negative mining bought specificity (0.000026). Both backbones share one supervision, so they share one false positive (PHerc0826_z6700_f35). Blanking the surround removes 23.6–30.9% of true positives (MAIN-009), so the models lean on context statistics because local evidence is weak. The coupled branch had nothing to learn from in 500 steps (AUC 0.5303). |
| Entry A and Entry B, REVISE/HURT | Internal metrics were self-referential. A reviewer taking the outside view found a small kernel (an upstream flag on a schedule; a duplicate of an upstream option) inside a large package. Packaging rigour stood in for contribution. |
| 3D Ink V1 and V1.1 | The clearest case, because it happens inside one network. Geometry heads converge in minutes because mesh supervision is dense and strong. The ink head memorises 56 blocks and fails 1.5 mm away because ink supervision is a few cm², misaligned in 44.6% of blocks, without blanks, trained for minutes. |
| ARAP, holonomy, Engine A, seam stitcher | Sheets are ten or more voxels thick, high contrast, and constrained by invariants anyone can check (foldovers, winding consistency). Truth is abundant, so small tools work. |
| Engine B | In between. A zero-label physical feature reaches 0.6366 on the crisp anchor and about chance pooled over ordinary labelled ink (0.5232). The physics is right about where the signal is and shows how little of it there is. |

**What would prove this reading wrong.** Two cheap results would. If readers give a 3 to most faint, real, labelled ink rendered through the current pipeline, the wave nulls are about the scrolls and the waves should simply stop on those scrolls. If the existing 2.5D detector fails the V2.0 gate on PHerc0814-val, the labels there are the problem and no 3D result on them means anything. Both tests are in §6.

---

## 4. What is slipping through the cracks

**1. The legal in-domain data and weights you have banned yourselves from.**

- *DINOVOL v3.* Three organizer checkpoints, each trained on all thirteen prize volumes at 8–9.6 µm, explicitly allowed "as teachers, initialization or components even with reserved-region exposure". They are the only legal representation that has seen the reserved thirds. The ban rests on the internal holdouts and on a frozen-feature test of a different, older checkpoint (DinoVol v2, EXP-20261130-002, where a shuffled-label control beat the real labels, 0.8472 to 0.6899, which indicts the test at least as much as the backbone).
- *The lower two-thirds of the thirteen prize scrolls.* Legal for training, SSL and pseudo-labels. `allow_gp_lower=False` excludes all of it.
- *PHerc1447.* One of the thirteen. Organizer ink labels evidently exist. It is being rescanned at ESRF now. A sealed scroll cannot be one of your five.
- *Fragments.* IR-registered fragments are the one ground truth with real blank area. The IR head has never had a target. Seven new fragments with clean IR are being scanned (`07` l.21).

**2. Reserved-third exposure in the 2.5D teachers.**

- The 3D-ink rules forbid training signal, pseudo-labels, manual labels and non-exempt pretrained models from the highest-z third of each prize volume.
- The hard-negative bank behind `argus_v2_step800` and `r3_v2_step600` was mined from prize scrolls: at least PHerc1203 (9 windows), PHerc0813 (3), PHerc0358 (14) and PHerc0826 (7) (`06` l.152, l.169, l.175). A blind "blank" verdict on such a window is a manual label.
- The z-positions of those windows are mostly not in the folder. The one that carries its z in its name (`PHerc0826_z6700`) is below its boundary (11,280). The `ct17` leads, which sit above their boundaries if the recorded z values are level-0 indices (`PHerc0813_ct17_z11455` against 11,328; `PHerc0826_ct17_z12607` against 11,280), were explicitly kept out of the negatives and out of `argus_v2` training (`06` l.175, l.181). Other families worked in the same days (`PHerc0813_z11800`) would be inside a reserved third.
- I cannot tell from the folder whether any training window is inside a reserved third. Nothing shows anyone has checked. The V2.2 plan distils from exactly these detectors and firewalls only where the pseudo-labels land (`z < z_holdout_min`), not where the teacher learned.
- The same fact has a useful side. On the same assumption the best lead of the campaign, `PHerc0826_ct17_nw3` at z ≈ 11,926, is inside a reserved third. Evaluation there is allowed. It is a ready-made test site for a 3D model and must never become a training site.

**3. A calibration set of faint positives and verified blanks. You already own both halves.**

- *Faint positives.* Labelled ink on PHerc0139, PHerc0814 and PHerc0009B, rendered through the current wave renderer and read blind. It has not been done since 24 November, when 3 was given to 35% of such readings.
- *Verified blanks.* PHerc0257 Cluster A is four sheets of 26.5–41.7 cm², forensically 99.5–99.7% blank outside one 2 cm pocket, with 49–53% adhesion. That is the "blank papyrus at window scale" that no public label set contains. It is filed as a dead end.
- *Unfinished business.* The hard-negative bank needs re-reading under the fixed renderer. The fate of `PHerc0826_ct17_nw3` after the fixes is not in the folder. If it was killed, that is the most informative negative of the campaign and belongs in the ledger. If it was never re-read, it is the best prior you have.

**4. Community baselines you are behind and have not reproduced.**

- A community 3D ResNet-18 at 9 µm reports AP 0.849 across 12 evaluation sets. The team's two 3D models are at chance. The difference is the data pipeline and training length, and the cheapest way to find it is to reproduce that recipe before inventing further.
- The organizers' 3D teachers (`ink_3d_dino_guided`, `ink_paris4_3d_4.8um_gambiarra`) have no prize-scroll parents in the ancestry table of `ink3d_firewall.py`. The design's teacher arm, which would have used them, was never run. One caution: the first lists PHerc0841 among its parents, so nothing built on it can be scored on that hold-out.
- A 2 µm baseline and write-up from `@err` is expected within days (`07` l.15).

**5. Free information you are not collecting.**

- *First Letters adjudications.* Each award on a prize scroll publishes a known-answer site for the 3D prize. The discovery problem for the $150K prize is being crowdsourced by the $50K race. The team that wins the 3D prize may simply be the one with the best segmentation-free pipeline on the day five prize scrolls have known letters.
- *Four questions to the organizers,* each of which changes the plan and costs nothing:
  1. Does a deterministic in-crop surface estimate feeding a 2.5D network count as 3D detection with one set of weights, and may an external surface be used to choose where to look?
  2. Must the revealed letters lie in the reserved third, and may they be letters already known (PHerc0211)?
  3. How are the five remaining First Letters slots allocated against 69 pending submissions?
  4. The other-scroll-rescan question MAIN-005 already drafted.
- *New data.* The ESRF session (the PHerc1447 rescan and seven IR fragments) may land inside the window.

---

## 5. The 38-day plan

### Which prize to make primary

This is a real judgment call, so here is the strongest case for each option.

- **3D Ink first ($150K).** It is the largest prize inside the horizon, the field is open, and it is judged by the organizers on readable text. Your working assets (2.5D detectors, whole-scroll screening, the reserved-third manifest, the blind-reading harness, compute) all transfer. A segmentation-free ink detector is also the missing half of the Grand Prize. Against: two pilots at chance, 38 days, five scrolls needed when only PHerc0211 among the thirteen has confirmed letters.
- **First Letters first ($50K each).** The pipeline exists end to end, the marginal cost per scroll is known, the readers are calibrated for specificity, nine scrolls have no pending claims, and one hit pays for the campaign many times over. Against: 0 for 13 at a detection limit nobody has measured; the five slots may be consumed by the pending queue; the scrolls with visible ink are probably the contested ones.
- **Geometry first (Progress now, Grand Prize later).** The only verified, rare results in the ledger are geometric. Unrolling is the bottleneck everyone names. The Grand Prize is most of the money. Geometry checks itself, so progress is real when it happens. Against: nothing pays before June except $20K a month, two packaging attempts failed review, and results on crushed PHerc0211 are weaker than on PHerc1667.

**My recommendation.** 3D Ink first, pursued as a conversion of the working 2.5D asset and not as learning from scratch. First Letters second, as a by-product, on scrolls eligible for both prizes only. Geometry third, as publication of what already exists, at near-zero cost. The reason is that one piece of work, segmentation-free ink detection on the thirteen prize scrolls, advances all three and the Grand Prize.

### Stop

1. **Wave-15 expansion.** Let the read already paid for finish and score it. Spend nothing further unless a window reaches 3+3. Skip the other First-Letters-only scrolls (PHerc0483A, PHerc0490A/B, PHerc0175B).
2. **Growing surface on a GPU VM, and building crop banks on one.**
3. **Track A micro-iterations** (further q4 variants, X′, coupling). The detector's false-positive rate is already 0.000026. More specificity does not create letters.
4. **The V2.0 gate as arbiter of the 3D track,** and the V2.0 → V2.1 → V2.2 order. Run V2.0 if it is already in flight, and treat a fail as uninformative (§6).
5. **For the prize model only:** scratch-only training, `allow_gp_lower=False`, and, subject to the two judgment calls below, the DINOVOL ban and the seal on PHerc1447.
6. **"Ship or drop" as the only release outcomes,** and large standalone packages for the Progress prize.
7. **Calling an under-powered pilot a falsification** in the ledger.
8. **The Paris4 title hunt.** It is already parked. Leave it parked until the inner core can be segmented.

**Two of these are judgment calls. The strongest case each way:**

- *DINOVOL v3.* Keep the ban: it was trained with an ink term on PHerc1447 and PHerc0841, so nothing built on it can be scored cleanly on the team's two holdouts; the one test of its predecessor showed scroll-identity bias; a scratch model is simpler to reason about and to publish. Drop it: it is the only legal model that has seen the reserved thirds, where the prize is judged; the rules name it as allowed; competitors will use it; the failed test was of v2, frozen. *Recommendation:* one bounded arm (25 CU or less) on the same harness, scored on PHerc0139, with the scratch line kept as the clean comparison. Decide on the result.
- *The PHerc1447 seal.* Keep it: it is the only prize-scroll volume the campaign has never touched, and an untouched scroll is the most convincing final check of any claim; the seal costs nothing while no pipeline needs the scroll. Drop it below the reserved boundary (16,198): it is one of the thirteen scrolls the prize counts, labels for it exist, it is being rescanned, and five of thirteen is hard enough without giving one away. *Recommendation:* keep its reserved third evaluation-only as the prize requires, open the lower two-thirds, and let PHerc0841, which is not a prize scroll, carry the "never touched" role alone.

### Double down

1. **The $150K 3D Ink prize, through the experiment below.** Roughly 60% of remaining compute.
2. **First Letters on PHerc0813, then PHerc0125 and PHerc0800.** All three have zero pending claims and are eligible for both prizes. Run the whole-scroll screen first (about 70–110 CU for PHerc0813 or PHerc0125, roughly twice that for PHerc0800; my estimate from the measured 29–42 cm²/min). Grow and read only seeds that clear a threshold set from the PHerc0846B known-answer distribution and from the killed-scroll null distribution. Every lead doubles as a 3D-prize evaluation site. Roughly 20% of compute. Two checks first: whether PHerc0813 is one of the six scrolls the ledger calls killed (if so, that verdict rests on under 6% coverage), and why a community note of 26 November warns off PHerc0125 (`07` l.10).
3. **Hold about 20% in reserve.**

### The single highest-EV experiment: KA-3D (known-answer 3D)

**The question it answers.** Can the ink signal your 2.5D detector already sees be produced from a raw crop of 2.5 mm or less, with no mesh? If yes, the 3D prize becomes an engineering race you are equipped for. If no, you learn which link breaks.

**Arm T: teacher in the crop. Zero training. At most 20 CU.**

- *Architecture.* For each raw crop of 256³ voxels or less: normals and planarity from the existing physics channels (`ink3d_physics.py`); CT-crest surface extraction along the normal, reusing the peak-snap logic in `ink3d_dataset.py`; one local height-field patch per sheet; resample the slab the 2.5D detector expects, in both polarities; run the detector; splat its probability back into 3D inside a ±18 µm band.
- *Weights.* Stock organizer weights, whose recorded training parents are not prize scrolls (`06` l.324; EXP-20261130-013). Confirm the full lineage before relying on that. Add `argus_v2_step800` only if the provenance audit (§4.2) comes back clean.
- *Why this arm.* It reuses the two things that work, and it produces the pseudo-label factory for Arm S without any VC3D growth.

**Arm S: student. At most 75 CU, about six hours on an A100, with the crop bank built on CPU beforehand.**

- *Architecture.* The existing V2.0 `CropInk3D` in ink-only form (Arm A, 15.8M parameters, 160³ crops, GroupNorm, no Z-flip). Drop the `h·k` product head.
- *Data, in three parts.*
  1. Every labelled segment at full area, with per-segment NCC-verified shifts, including Paris4 and PHerc1667.
  2. Soft teacher targets projected from 2D maps already on disk (the 3,320.67 cm² and ~882 cm² harvests), restricted to non-reserved z, across eight or more scrolls, and only from a teacher that passes the provenance audit.
  3. Verified blanks: the PHerc0257 Cluster A sheets and blind-killed patches, re-read under the fixed renderer first, and only where z is below the reserved boundary.
- *Scale.* Aim for at least 5,000 blocks.
- *Supervision.* Soft BCE to teacher probability, weighted by teacher confidence. Hard BCE plus Dice on real labels. CT-confirmed air as negative. Other wraps ignored.
- *Training.* At least 6,000 updates of four crops. Three seeds if budget allows; one seed and one label-shuffled control at minimum.
- *One bounded side arm (at most 25 CU, outside the first 100).* DINOVOL v3 as a frozen encoder with a small convolutional decoder, on the same data and harness. Read its model card before designing the decoder. I have not seen its architecture and am not assuming it.

**Validation, identical for both arms.**

1. *Known-answer rendering (primary).* Render each arm's 3D output on the PHerc0846B awarded passage, using the mesh for display only. Blind-read with the existing protocol. Pass: 3+3 on at least three of four anchor windows, with clean controls. Add the awarded PHerc0211 passage (the `crop1711` mesh), the one prize-scroll site with confirmed letters, after checking which side of that scroll's reserved boundary (12,944) it sits on.
2. *Labelled hold-out.* PHerc0139 w040, w044 and w045 through the existing mesh-slab harness, on a prevalence-corrected set that is at least half verified blank. Report AUC and AP beside the 2.5D teacher scored through the same harness.
3. *Reserved-third probe.* `PHerc0826_ct17_nw3`. Does either arm reproduce the structure the mesh pipeline showed?

**How to read the result.**

| Result | Meaning | Next move |
|---|---|---|
| T passes the known answer | The prize is an inference-engineering problem. | Sweep the reserved thirds of the prize scrolls, best-evidenced first. |
| S matches or beats T | S is the submission model. | Scale data and training. |
| T fails, mesh teacher passes | In-crop surface estimation is the bottleneck. | The geometry kernels are the fix. |
| T passes, S fails | Distillation budget or data, not physics. | More data and steps, not architecture. |
| Both fail by 10 December | The 3D prize is out of reach in this window. | Fall back to FL+GP screens and Progress notes, and say so in the ledger. |

### Calendar and compute

| Dates | Work | CU |
|---|---|---|
| 2–4 Dec | The zero-CU tests in §6. The four organizer questions. Teacher provenance audit. Reader dose-response on labelled segments. Score Wave-15. | under 15 |
| 4–10 Dec | KA-3D Arms T and S. Reproduce the community 3D ResNet-18 recipe as a reference. Screen PHerc0813. | about 180 |
| 11–24 Dec | Scale the student. Sweep reserved thirds, starting with PHerc0211, PHerc1447, the scrolls with pending claims, and your own leads on PHerc0826 and PHerc0813. Screen PHerc0125 and PHerc0800. | about 1,400 |
| 25 Dec–6 Jan | Readable renders on five or more scrolls. Blind reads. First Letters claims for any 3+3. Assemble the submission. | about 800 |
| 7–10 Jan | Buffer. | reserve about 950 |

A whole-volume sweep looks affordable by the team's own numbers. At 29–42 cm²/min a full scroll's sheet area screens in about five hours, and the reserved third is a third of that. This assumes in-crop surface extraction costs no more than fetching precomputed sheets, so it is an order-of-magnitude estimate. Check it in the first week.

### Process changes

Suggestions that keep the guardrails that have earned their place: blind two-family reading, no claim without 3+3, PHerc0841 untouched, receipts, and "freeze claims, never exploration".

1. **Apply the positive-control rule you already have.** `AGENTS.md` l.46 requires a known-answer derivation and a reachable pass condition for every gate. Before any gate is used to stop work, show that it passes a known positive of realistic difficulty and state its noise floor from nulls or seeds. A gate that has never passed anything is a hypothesis.
2. **Pre-mortem before spend.** Ten minutes, read-only, by a model family that did not write the experiment, answering one question: can this gate pass if the hypothesis is true?
3. **Three release outcomes.** Entry, field note or small PR, or drop. Ask the blind judges for "the smallest true thing here worth publishing". Open an issue upstream before building a PR. The case against is reputational, since a thin note costs standing with maintainers; the judges' own advice on Entry B was the note.
4. **Data-path review.** Label rasterisers, alignment, splits and metric definitions get a read-only review by any family before a GPU run, and the author of a spec checks the implementation against it in a short conformance table. Optimiser and hyperparameter ownership can stay where `AGENTS.md` puts it. I have a family bias here, so weigh it accordingly.
5. **Compute hygiene.** CPU work never runs on a GPU VM. Data preparation is separate from training. A training job that spends less than about 70% of its billed time in optimiser steps is redesigned before it is launched.
6. **One primary objective per week.** Each job names the prize probability it is meant to move.
7. **Evidence tiers in the ledger.** Externally verified, known-answer, internal-only, synthetic. "Breakthrough" is reserved for the first two. Every wave is recorded, including 10–12.
8. **A rules table** with three columns: prize law, our rule, what our rule costs. MAIN-005 started it. Give each self-imposed rule an owner and an expiry.
9. **A daily pixel half-hour for the human.** Raw renders and known answers. Every major bug in this campaign was found that way.
10. **An organizer-question queue.** Anything that would change the plan if answered is asked the same day.

---

## 6. Red-team falsification

**The assumption most likely to be wrong:** that the plan's gates are sensitive. That is, that a fail from the V2.0 gate, or a kill from the Wave-15 chain, is evidence about ink and not about the instrument.

### V2.0: a fail is close to guaranteed whatever the truth is

- **Optimiser time.** Each arm gets at most 945 s on an A100, 810 s on a Blackwell or G4, 756 s on an H100 (`0.9 × 3.5 CU × 3600 / rate`), for a 15.8M-parameter network from random weights. If a 160³ update costs ten times V1.1's 0.59 s, that is about 160 updates (my estimate; the launch log will say).
- **Data.** By default 56 blocks from the same seven segments, the count V1.1 memorised.
- **Validation area.** The V1.1 run of this gate scored 162,695 label pixels, which is 14.9 mm². That is about two letters' worth of papyrus, from one strip of one segment.
- **Noise floor.** On that set in V1.1 the nulls scored 0.352, 0.405, 0.480 and 0.532 AP against a prevalence of 0.391. A z-shuffled null "lifted" by +0.141. The gate asks for +0.15 over prevalence and +0.05 over the best null. Null excursions are as large as the threshold, so a pass could be noise as well.
- **Three chances.** The gate passes if any of three heads passes (`job_ink3d_pilot.py:403-455`).
- **The UV fix may not touch the gate scroll.** The V2.0 registry gives PHerc0814 a shift of (0, 0) on the mesh the V1.1 registry also lists (§1a.7), and only 2 of its 8 validation blocks were off-peak on the normal axis. If V1.1 used that mesh, what changes on the gate scroll is mostly the recto mask and the model size.
- **What a fail triggers.** "Hold for forensics" on the $150K track, with the 20–100× data lever locked behind it.

### Wave-15: gate ratios in the historical null range

- Three Gate-2 passes at 2.015×, 2.578× and 4.830× on the first two patches (`07` l.33). The campaign's two best leads entered at Gate-2 ratios of 7.9–13.0× and 4.3–4.5×, the second with 121.7× on the primary detector, and neither got past 2+2 (`06` l.170-178). Wave-4 candidates reached 4.46× and went 0/14 (`06` l.169). Detector generations differ across these, so the comparison is loose.
- At least 41 stock Gate-2 passes fed Waves 3–5B (`06` l.167) and none became a confirmed letter. That caps the pipeline's confirmed-letter yield at about 7% per admitted window (95% bound, rule of three, my arithmetic). It says nothing about how many held ink the readers could not confirm.
- The top screen score is 2.1755, below PHerc1545's 2.557 and PHerc1218's 2.4397. The scores of the known-answer hits in the PHerc0846B calibration are not recorded in the folder, so none of these sits on a calibrated scale.

### The cheapest tests

**Test 1 (0 CU, about an hour): score the 2.5D detector through the V2.0 gate.**

- Take the existing `argus_v2_step800` map on PHerc0814 and score it with `score_3d_ink_predictions` on the same validation pixels, with a UV-shifted null.
- If it clears +0.15 easily, the gate is reachable and the teacher map is ready-made supervision. The detector lineage has seen PHerc0814 (`06` l.324), so a pass shows no more than that.
- If the working detector cannot clear the gate, nothing can, and the gate should be retired before it stops anything.
- At the same time, check the launch log for the block count and the update count.

**Test 2 (0 CU): place Wave-15 on a calibrated scale.**

- Compare its candidates' screen scores and Gate-2 ratios with the PHerc0846B known-answer seeds from MAIN-001 and with every admitted candidate that ended in a hard kill.
- If Wave-15 sits inside the killed distribution and several-fold below the weakest known-answer seed, expect the base rate, read what is already rendered, and spend nothing on expansion.

**Test 3 (0 CU plus reader time): dose-response.**

- Render labelled ink from PHerc0139, PHerc0814 and PHerc0009B through the current wave pipeline, mix it into a blind pack, and record how often real ink scores 3.
- This is the number that says whether thirteen waves of kills meant anything.

**Test 4 (optional, at most 4 CU): a positive-control arm.**

- Train V2.0 Arm A on teacher-projected targets under the identical budget.
- Those targets are a function of the same CT, so they are learnable by construction. If the network cannot clear the gate against them in 15 minutes, the budget is the binding constraint and the physics has not been tested.

---

## Appendix: arithmetic behind derived figures

Figures marked as mine in the text are derived here. Everything else is quoted from the evidence.

| Figure | Derivation |
|---|---|
| About 151,000 authored lines | 43,149 + 34,310 + 29,634 = 107,093 (main repo); 41,132 + 2,645 = 43,777 (staging, excluding `paris4-title-hunt`). Total 150,870. |
| About 5,000 cm² grown | 829.5 + ~882 + 3,320.67 (`06` l.151, l.167, l.196), before Wave-15's twelve seeds of 38.4–41.7 cm². |
| 40,854 cm² screened | 9,583.53 + 11,954.91 + 10,093.88 + 9,221.52. |
| About 981 CU in the interval | 4,329.26 (29 Nov) − ~3,348 (2 Dec). Over three to three and a half days: 280–330 CU per day. |
| 3.3% to 3D ink | (~14 + 18.84) / 981. |
| V2 ladder 48 CU, 1.4% | 8 + 15 + 25; 48 / 3,348. |
| Wave-15 about 236 CU | 19.67 h × 12 CU/h, the A100 rate in `job_ink3d_pilot.py:51`. Colab's actual rate may differ. |
| V1.1 training fraction 20.3% | (458.496 + 687.173) / 5,650.82 s. |
| V2.0 bill about 20 CU | V1.1's non-training time (4,505 s, 15.0 CU at 12 CU/h) plus two arms at the 945 s cap (6.3 CU). |
| V2.0 per-arm cap | 0.9 × 3.5 × 3600 = 11,340 CU-seconds; divided by 12, 14 and 15 CU/h gives 945, 810 and 756 s. Applies unless `--arm-cu-budget` or `--force-updates` was overridden at launch. |
| About 160 updates | 945 s / (10 × 0.5934 s). The factor of ten for a 15.8M network on 160³ crops is a guess. |
| 21.6× parameters | 15.8M / 732,753. |
| 14.9 mm² validation area | 162,695 px × (9.5808 µm)². The cross-scroll set is 372,111 px × (9.3949 µm)² = 32.8 mm². Two letters: the forensic puts a letter at 2.0–3.5 mm. |
| w040 ceiling +0.131 | 1 − 0.8691. |
| One window in eight | 0.35² = 0.12, from 7/20 readings at 3 (`06` l.288), assuming independent readers. |
| 95% bound of about 7% | 3 / 41, rule of three on 0 confirmed letters from at least 41 admitted windows. |
| Pending claims | 20 + 18 + 13 + 6 + 5 + 3 + 2 + 1 + 1 = 69 on nine scrolls; 50 of them on seven of the thirteen prize scrolls. |
| Screen cost per scroll | Sheet area / (29–42 cm²/min) × 14 CU/h: PHerc0813 (12,104 cm²) 67–97 CU; PHerc0125 (13,561 cm²) 75–109 CU; PHerc0800 (22,521 cm²) 125–181 CU. |
| Odds in §0 | Subjective. No calculation supports them. |
