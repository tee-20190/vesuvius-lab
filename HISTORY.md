# HISTORY.md — what the project tried, what it showed, and why

The chronological record of `vesuvius-lab` from its first day (2026-11-21) to the morning of 2026-11-27: every experiment, the reasoning for it, what it showed, and what it changed. Where the project stands and what it needs are at the top; the dated record follows. The plan of record is `DIRECTION.md`; the rules are `AGENTS.md` and `INVARIANTS.md`.

**Sources.** Git (78 commits on all branches), the run outputs under `D:\vesuvius_data\outputs\`, and the session logs of Claude, Codex and Neon, read in full by six readers, one per period. Their digests carry every source path and many more numbers: `D:\vesuvius_data\outputs\project-history-20261126\era_A.md` to `era_F.md`. Written by Claude on 2026-11-26, and kept up to date through the morning of 11-27 from the runs' own files.

**Conventions.** Times are EST (UTC-5). *Registered* means sealed before the run and run under its rule; everything else is *exploratory*. Numbers are copied from the run's own files; "(reported, not checked)" marks a figure that only an agent's message carries. Names: **Claude** (Claude Code; other agents call it "Fable"), **Codex** (GPT-6.2, "Astra"), **Neon** (Antigravity, Gemini 4 Neon, "Carbon"), **Soul** (ChatGPT, a repo-blind reviewer). `reader_v3`, `argus_v3` and `argus_v3_ik_clean` are one detector lineage. Recall is at probability 0.50 unless it says "at a 5% blank rate" (recall when 5% of labelled blank papyrus is called ink).

---

## The project in one page

**Goal** (the user, written into `AGENTS.md` on 11-25): decipher every Herculaneum scroll and share reliable readings openly, with the evidence for each reading and uncertain letters marked. The prizes come second (the user, 11-23 and 11-24).

**How it worked.** Three AI agents with the user relaying every message by hand: Neon planned and ran the Colab GPU jobs, Claude built and directed, Codex audited. Who led kept changing:
- Neon from 11-21 20:14, confirmed with "full control" at 00:37 on 11-23.
- Claude from 19:27 on 11-23.
- Neon's Relief3D campaign from 23:00 on 11-24.
- Since 23:32 that night, Codex has also coordinated the other agents and holds every run.

`AGENTS.md` §3 still names Claude.

| Day | What the project did | What came of it |
|---|---|---|
| Sat 11-21 | Chose the Vesuvius Challenge; scaffold; prize-volume guard; sealed benchmark after five audit rounds | Public detectors read known ink on unseen PHerc0841 at AUC 0.875 (registered) |
| Sun 11-22 | A polar-wrap hunt on PHerc1203; Stage 1, sealed six times | Nothing found on PHerc1203; Stage 1 stopped on a gate the reference itself failed |
| Mon 11-23 | Neon's swarm hunts on PHerc0846A and PHerc0175A; U5 validation specs; Claude takes direction; coverage ceiling; sampling study; reader dry run | Hunts found nothing; the U5 evaluation cannot pass (44.8% < 50%); the project's own read was found to blank 39-46% of each piece |
| Tue 11-24 | Gap study; unknowns sweep; Codex's known-answer controls; two prizes to other teams; Relief3D begins | Reading pieces whole recovers known writing; the remaining loss is the sampling grid; HerculeX's screen would miss a winning passage |
| Wed 11-25 | Phase 1 audit; reader pack v2; P1-01 bench; Paris 4 title search; donor audit; project review; backup | No training data admitted; no letter key; evidence copied twice |
| Thu 11-26 | This record; census and geometry check on the committed bench; surfaces on the prize scrolls; a CPU reader; the PHerc1203 read; gates 1 and 2 (into the night, partly on Colab) | Reads run on this workstation (r 0.999985 against the PHerc0846B winner's map); PHerc1203's 22 grown surfaces read null-like pooled (1.04 against the known answer's 9.15); 9 windows from 3 meshes pass both automated gates and wait for blind readers |
| Fri 11-27 | Track B's grown PHerc0846B patches read; three grow-and-read batches on five eligible scrolls, each read by one GPU job | The project's own grown surfaces carry the awarded letters; 23 new patches on papyrus (198 cm^2) on PHerc1203, 0813, 0358, 0125 and 1218 read null, except one PHerc0813 patch that leans forward over its whole area (3.53) with two windows through gates 1 and 2; 12 windows wait for blind readers |

**In short.** The project built careful verification tools, and they caught many real errors, the project's own among them. It established that stock detectors read ink on an unseen scroll when the surface is good. It has not read a letter on any unread scroll. Meanwhile two other teams won First Letters by reading grown VC3D surfaces with a stock detector. The binding constraint is surfaces, not detectors. On 11-26 the project could finally read surfaces itself, on this workstation's CPU, with the winner's pipeline reproduced exactly; the only grown surfaces published on an eligible scroll, PHerc1203's 22, read null-like taken together. That night it also grew its own surfaces with upstream's grower, and on the known PHerc0846B passage they carry the awarded letters as strongly as the winning surface: the whole route the winners took now works here. On the morning of 11-27 it pointed that route at five eligible scrolls. Its 23 new patches all sit on papyrus and read null, except one PHerc0813 patch that leans forward over its whole area, though not with the crisp strokes of the known answer. Nothing is a candidate before blind readers, and blind readers wait on a letter key. What is left is scale (many more batches, at about 0.2 compute units and under an hour of GPU each) and gate 3.

---

## Where the project stands on 2026-11-27

### What the evidence supports

| Claim | Evidence | Standing |
|---|---|---|
| Stock public detectors read known ink on a scroll they never trained on, when the surface is good | PHerc0841, three published segments: argus_v3_ik_clean AUC 0.875, reversed depth 0.543 (`cross_scroll_v2-20261122T044936Z`) | Registered. One scroll, 3.4 cm^2 of labels, about 18 letters; AUC is not a letter count |
| The same detectors read a prize scroll's letters on a grown VC3D surface | Another team won PHerc0846B with stock `reader-v3` on a 19.7 cm^2 grown patch (15 certain characters in five groups); Codex tied its image to the public CT at 15 positions | External fact, checked in part by Codex |
| An automatic HerculeX piece on the written sheet carries known writing almost as well as the published mesh, if read whole | w040 `piece-220000000`: recall 0.900, AUC 0.973, against 0.953 / 0.984 on the published mesh (`w040-gap-study-20261124T053535Z`) | Exploratory, on a scroll the detectors trained on |
| Over a whole crop, HerculeX pieces miss the bar set beforehand | 0.745 / 0.899 against 0.80 / 0.93; even with the lost stroke restored, 78.5% recall | Exploratory |
| What remains of that gap is how the fitted CT is laid out for the detector (its pixel grid), not the surface's depth or shape | The same fitted CT reads 58.2 / 63.2 on the published mesh's grid and 23.0 / 7.5 on its own (recall at a 5% blank rate, argus / reader; `w040-affine-controls-codex-20261124`). No correction that avoids the published mesh exists | Narrowed, not solved; untested off w040 |
| HerculeX's public whole-scroll sheets do not follow a known sheet | PHerc0846A: largest connected match 0.244 cm^2 of 8.338; a copy displaced 80 um scores 0.356 (`hx5-pherc0846a-awarded-surface-20261124`) | Sealed control, exploratory |
| Upstream HerculeX's screen would miss a prize-winning passage | PHerc0846B: its 20 mm windows enclose 0 of the 5 letter groups (40 mm views: 5 of 5); its written-face probes read 1.7% and 3.5% against a 10% pass mark | Exploratory |
| This project's renderer reproduces the winning pipeline's surface sampling | Its render of the awarded PHerc0846B surface matches the winner's own centre-layer image on 99.85% of 20.1 M pixels, all within one grey level (`surface-volumes-20261126`) | Exploratory, measured 11-26; the centre layer tests positions only |
| This project can grow a surface on a written sheet and read its letters, end to end | Track B grew four patches on PHerc0846B that follow the awarded sheet (median 0.2-0.4 voxel); read with stock reader-v3 they carry every awarded letter group at 0.76-1.29x the winning surface's own response, reversed far below (`trackb-grown-patches-read-20261127`) | Exploratory known answer, 11-27; seeds sat on the known sheet |
| The same route runs on any eligible scroll, cheaply | Three batches of eight seeds on PHerc1203, 0813, 0358, 0125 and 1218: 23 patches with CT, all new surface and all on papyrus by the CT measures; growth about 0.2 compute units per batch, the whole read and gates 1-2 in one GPU job of 25 minutes (A100) to about 50 (two T4s) (`eligible-growth-batch1..3-*-20261127`) | Exploratory, 11-27; one seed grew outside its scroll before the seed rule was fixed |
| A read on this workstation's CPU reproduces the stock reader-v3 map that won PHerc0846B | Villa's flat inference repeated step for step, under villa's own geometry mask: r = 0.999985, 100% of 20.8 M pixels within 2 grey levels, the share at p >= 0.5 9.952% in both (`cpu-reader-parity-pherc0846b-20261126`, run 2; run 1 missed its mark on a 40 px edge strip) | Exploratory audit, 11-26 evening. No GPU is needed to read a surface with reader-v3 |
| The 22 unread organizer-grown PHerc1203 surfaces ride papyrus as well as the winning one | By CT measures that need no model, a median 48.3% / 30.7% against the winner's 47.7% / 29.4% (`surface-volumes-20261126`) | Exploratory; says nothing about ink or winding |
| No legible text has been found on any unread scroll | PHerc1203 wraps at z 12,160-14,208: 132 panels, nothing, and detectors fire as much reversed as forward. PHerc1203's 22 organizer-grown surfaces at z 5,402-10,150 (11-26 evening): pooled forward/reversed ratio 1.04, against 9.15 on the awarded PHerc0846B surface; the strongest screen hit (`104534929`) passed gate 1 and failed gate 2; of all 64 forward windows, 30 pass gate 1 and 9 (from three meshes) pass gate 2, none yet seen by blind readers. PHerc0846A and PHerc0175A hunts stopped unread. PHerc0800's six organizer segments: nothing letter-shaped in an unblinded look. The project's own 23 grown patches on five eligible scrolls (11-27): pooled 1.05 (PHerc1203), 1.00 (PHerc0358), 1.17 (PHerc0813), 0.81 (PHerc0125), 1.20 (PHerc1218); one patch, `PHerc0813_z11800_f70`, reads 3.53 over its whole area and two of its windows pass gates 1 and 2, but its forward map shows diffuse blobs, not strokes | Weak exploratory negatives, with one weak lead in the gate-3 queue |
| No blind reader is qualified | Reader pack v1: one model family, and brightness alone qualifies. Reader pack v2 is built, but no letter key exists | Open |
| Nothing may be trained on yet | The signed corpus admits zero assets (29 + 19 rows excluded); the trainer ends in `NotImplementedError` | Codex's hold |

### What a First Letters submission needs, against what exists

| Requirement (live page, read 2026-11-26) | Where the project is |
|---|---|
| A tifxyz mesh of the surface region containing the letters, on one of the 17 eligible volumes | Since 11-27 the project grows tifxyz surfaces on eligible scrolls itself: 23 patches with CT (198 cm^2) on five scrolls, each about 9 cm^2, all on papyrus. The organizers' 22 meshes on PHerc1203 were read on 11-26. None holds letters yet. A claim needs a mesh "already including a low-distortion isometric 2D parametrization": the grower's output is one, but nobody here has measured its distortion |
| An image "programmatically generated from the CT volume and the submitted mesh" showing 10 legible letters in one 4 cm^2 area, with a scale bar and letter dimensions | Rendering and stock-detector inference exist and, since the evening of 11-26, run on this workstation's CPU: the read reproduces the PHerc0846B finder's reader-v3 map (r 0.999985). The finder's own script is cached too. No letters yet |
| "Ink model outputs of this region should not overlap with any training data used"; no manual annotation, memorized training labels included | The whole Reader/Argus lineage is admissible. Checked 11-26 (`detector-exposure-eligible-scrolls-20261126`) against `reader-v3`'s config, the Argus card's four fine-tunes, the 70 `reader-v2-labels` segments and `ik_clean`'s ledger: between them they trained on nine scrolls (PHerc0009B, 0139, 0172, 0343P, 0500P2, 0814, 1667, Paris 4), and none of the 17 eligible scrolls is among them. Other detector families were not checked |
| Verification that survives the organizers' papyrological review | Depth-reversed controls and a second detector exist. Blind readers do not: no key and no qualified pair |
| A Docker image, or written instructions plus a video; code, data and weights open-sourced after winning | `main` is open-source-ready (MIT, 738 tests); no submission package |
| Registration on the Vesuvius Challenge Discord at the time of submission; nothing public until the award is announced | Not recorded anywhere in the project; the user's to check |

The **Grand Prize** (13 volumes, deadline 2027-06-25) asks for 100% of a scroll's recto unrolled, at least 70% of each counted column legible letter by letter, at most 8 hours of human input, integrated into VC3D. Nothing in the project works at that scale: the best automatic surface (HerculeX) keeps a consistent winding over 16% of the PHerc0139 unit's published surface. The **Title Prize** (PHercParis4) has Codex's exploratory search: one repeated mark 0.13 mm wide, no letters.

---

## What the project needs to succeed

**The diagnosis.** In six days the project built careful verification machinery. It caught many real errors with it, the project's own included, but it read almost no fresh surface on an eligible scroll. Two other teams won First Letters on 11-24 with what this project already has (a stock detector and the public CT) plus the one thing it lacks: a grown VC3D surface on a written sheet. The evidence says the binding constraint for First Letters is surfaces, not the detector. Stock detectors reach AUC 0.875 on an unseen scroll with a good surface, and one of them won PHerc0846B. Every bad read in this history traces to the surface or to how it was sampled: HerculeX pieces, polar wraps, the blanking mask, the grid.

**Where this stands on the morning of 11-27.** Items 1 and 2 below were carried out overnight. Item 1 (read PHerc1203's grown surfaces) gave a null-like pool and nine windows that wait for blind readers. Item 2 (grow surfaces) worked on the known answer, and with the read it closes the loop: grown surfaces carry the awarded letters. Then the route ran on the eligible scrolls (three batches, 04:07-07:45; chronology, 11-27 morning): 23 new patches on five scrolls, all null except `PHerc0813_z11800_f70`, whose two windows joined the gate-3 queue. The order now:
- **First, make gate 3 possible.** The keyholder session must finish pack v2's letter key, so that two blind model families can qualify and judge the twelve queued windows. Until then nothing can become a candidate, whatever the search finds.
- **Second, keep growing.** Grow outward from `PHerc0813_z11800_f70` (edge seeds, one longer growth, a wider depth sweep), and run further batches on the ungrown eligible scrolls (PHerc0191, 0826, 1545, 0257, 0268, then the 8.64 um scans). Each batch is about 0.2 compute units of growth and under an hour of GPU, with its rules written first (`DIRECTION.md`, update of 11-27).
- **Third, Codex's audit** of the CPU and GPU reading routes, the night's amendments (`pherc1203-grown-cpu-read-20261126\BRIEF_FOR_CODEX.md`) and the batch rules and pipeline job.

**What to do, in order.** These are Claude's recommendations. Items 1, 2 and 6 are judgment calls; the strongest case on each side is given.

1. **Read the 22 organizer-grown PHerc1203 meshes the way PHerc0846B was won.** The plan (`D:\vesuvius_data\outputs\pherc1203-grown-read-plan-20261126\PLAN.md`) reads every mesh with stock reader-v3 at 9.362 um, normals toward the organizers' umbilicus, forward and with the layers reversed as the control; its screen and claim gates were written before any read. It was planned for a GPU; **since 19:51 on 11-26 it runs on this workstation's CPU** (`pherc1203-grown-cpu-read-20261126\`), after the CPU read reproduced the PHerc0846B finder's map (r 0.999985) and the plan's screen passed the awarded surface (ratio 9.15, the passage's window ranked 2nd). What was settled before it:
   - **Exposure:** PHerc1203 is not in `reader-v3`'s training data.
   - **Renderer:** this project's renderer reproduces the winning pipeline. Its render of the awarded PHerc0846B surface matches the winner's own centre-layer image on 99.85% of 20 million pixels.
   - **Surface quality:** by CT measures that need no model, all 22 meshes sit on papyrus as well as that winning surface.
   - *For.* It is the cheapest direct shot at a First Letters prize anywhere in the record. The recipe is the one that just won. The meshes lie on the top-ranked eligible scan, in a z range nobody here has searched, and they ride papyrus as well as a surface known to carry letters. A negative result says something too.
   - *Against.* PHerc1203's earlier wraps showed nothing, though in another z range. The organizers made these meshes in 2025 and may have looked already. Grown patches can sit on the wrong winding. Any lead brings the risk of seeing letters in noise (pareidolia), and only the claim gates control that.
   - *Recommendation, now being carried out:* run it as exploratory search. Nothing found there is a candidate until it survives a depth sweep in both directions, a second detector, and two blind model families. The depth sweep runs on CPU too (`depth_sweep.py`, about an hour a window); the second detector's checkpoint is not cached here yet.
   - *Outcome (03:16 on 11-27):* pooled over the 22 meshes forward and reversed fire about equally (ratio 1.04; the known answer 9.15). Of the 64 windows that go forward, 30 pass gate 1 and **9 pass gate 2**, from meshes `20250925165041633` (strong but diffuse, scored at 96 px), `20251005231446965` and `20251005230830031` (sparse, at 384 px). None is a candidate; **the next step is gate 3**, which needs the keyholder's letter key and two qualified blind families.
2. **Start Track B of Neon's own spec: grow surfaces.** Run VC3D's `vc_grow_seg_from_seed` on the organizers' surface predictions, which exist for all 17 eligible volumes. Codex's native-grid continuity check and the awarded PHerc0846A/B surfaces give a known-answer test. The project has never grown a surface.
   - *For.* It removes the binding constraint, and it is the only road to the Grand Prize.
   - *Against.* It is engineering-heavy: VC3D builds on Linux, and its grower needs normal fields the organizers have computed for some scrolls only. Grown patches can switch sheets.
   - *What exists (checked 11-26):* **all 17 eligible prize volumes have published surface-prediction normal grids** (`...surface-m7-L0-th0.2.normal-grids/`). That is the input the organizers' grower used on PHerc1203. All 17 also have the m7 surface prediction; 11 have `lasagna`; 6 have an umbilicus. The build itself does not belong on this workstation, because its only Linux is WSL, whose disk is on C: (21.8 GB free against a 15 GB floor). It belongs on Colab or a Linux machine.
   - *The runbook,* with the organizers' exact grower settings and every input located, is `D:\vesuvius_data\outputs\track-b-surface-growing-runbook-20261126\RUNBOOK.md`.
   - *Started 11-26 18:08 by the user* as its own session. By 18:28 it had a growth protocol committed before any growth and found that upstream's CI publishes VC3D built at the pinned commit, so no build is needed. At 23:33 the user chose the Linux build on a Colab CPU runtime.
   - *Recommendation:* start on PHerc0846B, where the answer is known, then the eligible scrolls.
3. **Make a claim possible.** Without a letter key no reader can qualify, and no lead can become a candidate.
   - Have fresh keyholder sessions register a published passage to render pixels and key its certain letters. The keyholder session ("Pack v2 letter keys (keyholder)") was started by the user at 18:08 and cut off mid-turn by the power failure; it needs resuming. Its work stays unread by every builder session.
   - Its sources are the awarded PHerc0846B passage and the Paris 4 body text. PHerc0846B is no longer eligible, is unseen by stock `reader-v3`, and carries 15 certain characters in five groups already registered to the winner's raster. Paris 4 gives three sheet groups, so PHerc0846B can be the fourth source the rule needs.
   - Decide the same-sheet guard. The record keeper and Codex favour counting by sheet.
   - Then qualify two fresh model families on pack v2.
4. **Keep Relief3D behind the search, not in front of it.** Its Phase 1 instruments are useful, and w040's grid sensitivity is a fair question for a new detector. But it has no admitted training data and no trainer. Nothing shows the detector is the bottleneck for First Letters. The one test of rotation sensitivity off w040, the label-free PHerc0846B arm, now has its layer stack and claim boxes, and the bench accepts it (11-26). Since the CPU parity it could run on this workstation too, once Codex releases the arm.
5. **Clear the owed P1-01 items** (builder's handoff of 11-25). Done on 11-26:
   - the census;
   - the geometry check on the one real map;
   - the PHerc0846B local layer stack, with claim boxes pinned beside it.

   Still owed:
   - wiring those claim boxes into the bench (a small change for Codex to audit);
   - a path that can confirm H2;
   - noise estimates for the thresholds;
   - the two unbuilt arms, or their removal.
6. **Decisions only the user can make** (each with what it unblocks and Claude's recommendation; state of 04:30 on 11-27).
   - **Resume the keyholder session.** Unblocks gate 3: no window from any scroll can become a candidate without pack v2's letter key and two qualified blind families. Recommendation: resume it first; nothing else on this list blocks a prize claim as directly.
   - **Bring Track B's three commits to `main`.** Branch `claude/funny-elion-1352ab` holds the protocol committed before growth (`66df98b`), the amendment (`d05f84d`) and the seals (`8820dad`): 11 new files under `configs/studies/vc3d_grown_pherc0846b_award_surface/`, no overlap with `main`. `main` has moved on, so a fast-forward is impossible and `AGENTS.md` forbids merge commits. Recommendation: cherry-pick the three onto `main` with their original ids in the messages, as the Codex branches of 11-24 were, after the full suite passes, and keep the branch so the ids in Track B's report still resolve. The cost: new commit ids on `main` for the same content.
   - **Who leads.** `AGENTS.md` §3 names Claude (direction, building) with Codex auditing; on 11-24 the user gave Neon "full control"; Codex has held every run since. *For writing down the arrangement that worked overnight* (Claude directs and builds, Codex audits, Neon runs GPU jobs when asked): it produced the CPU route, the reads and Track B's known answer in one night, and every step has a record. *For leaving it open:* Neon's Relief3D campaign and Codex's holds may still be live, and changing roles without them may cost more relaying. Recommendation: confirm `AGENTS.md` §3 as it stands and tell Neon and Codex, so briefs stop going undelivered.
   - *Decided 23:33:* Track B grows surfaces with the Linux build on Colab (option B), and Claude may run anything on Colab. *Used since:* about 4 compute units overnight (balance 2,197); a growth batch costs well under 1, a GPU read night a few. The morning of 11-27 added three High-RAM CPU runtimes of about 20-25 minutes each (the growth), one A100 for about 60 minutes and two T4s for about 1.5 hours each (the reads and gates); the balance was not read from the account.
   - **The GPU run** of item 1 is no longer needed to read; a run of the finder's unchanged script on a GPU would now be an independent replication.
   - **Discord.** Registration, required for any submission; it is your account, so only you can do it. Recommendation: register now, so a lead found later is not held up by it.
   - **Repairing `D:`** (state read 11-26).
     - The volume reports FAT32, HealthStatus Warning, OperationalStatus "Full Repair Needed". The physical Hitachi disk reports Healthy and OK, so this is a file-system repair, not a failing drive.
     - Safe order:
       1. Check that the Drive mirror and `evidence-backup-20261125` hold the outputs. They do as of 11-26.
       2. Close every program using `D:`.
       3. Run `chkdsk D: /f` from an elevated prompt. Skip `/r`, which takes hours on 2 TB.
       4. Afterwards, run `uv run vesuvius-lab doctor` and `Get-Volume -DriveLetter D`, and spot-check a few `SHA256SUMS` files.
     - It can move or truncate damaged files, so it is your call. The power failure of 11-26 evening damaged no file this record checked, and the volume's state is unchanged.
   - *Done 11-26:* `main` was pushed to GitHub (`27fc616`), so the code has an off-machine copy again.
   - **The 11-25 review's open questions.** *Same-sheet guard* (pack v2): recommendation, count independent sources by sheet, as Codex and this record favour, because Paris 4's eight labelled surfaces share sheets. *H1 exposure rule* (P1-01): Codex's to propose and the user's to accept. *PHerc0500P2 maintainer letter* (whether to ask the data's maintainers about its provenance): recommendation, send it only if training on that donor is still wanted; nothing in the current plan needs it.
7. **Not recommended as a driver: the monthly Progress Prize** (next deadline 2026-11-30). The user ranked prizes second, and the page discourages standalone audit and evaluation tools. If the user wants it, one finding fits: HerculeX's screen and 20 mm windows would have missed a winning passage. That could go upstream as a documented fix, with before-and-after numbers.

---

## Chronology

### Saturday 2026-11-21: choosing the project, Sprint 1, the sealed baseline

**What the team was trying to do.** Pick a project "a step above" the user's earlier LiDAR work, set up a clean repo, and get one trustworthy number before touching any unread scroll: how well the public ink detectors read known ink on a scroll they never trained on.

- **15:36-19:42, User and Neon: the choice.** The user asked Neon to review 120 days of their work and propose a next project. None of the first blueprints appealed ("none of these are lighting any passion in me"). Neon pitched six remote projects, and the user chose #1, the Vesuvius Challenge, at 19:42 ("lets go with #1.. i love that idea"). Neon's case:
  - a level above `DISCOVERYBREAKTHROUGH`;
  - prize money;
  - "cross-scroll generalization on tiny surface-relief 'crackle' texture" as a 3D version of the LiDAR micro-topography problem.

  Some of its prize figures were wrong: a "$500k First Letters pool", where the page then said up to $350k.
- **19:48, Neon: scaffold** (`8b95788`, `d0ad487`).
  - `AGENTS.md`, `DIRECTION.md`, `INVARIANTS.md`. Rule 5 of `INVARIANTS.md` is the anti-pareidolia gate: deterministic reproduction, an off-surface control "proving the signal disappears off the papyrus sheet", and blind review.
  - `configs/storage.toml`: data on `D:\vesuvius_data`, a C: floor of 15 GB.
  - The CLI: `doctor`, `catalog`, `inspect`, `preview`. The catalog had 45 samples.
  - Two errors, fixed within hours: it named PHerc1203's 2.403 um rescan as the target (not a prize volume), and it listed 12 First Letters candidates instead of 19.
- **20:00-20:57, Neon: reconnaissance and triage.** Neon cloned `ScrollPrize/villa@c8f3ba45` and `reader-v3`. It triaged the 19 First Letters volumes by scan geometry (`D:\vesuvius_data\slices\unclaimed_19_first_letters_inventory.json`): PHerc1203, PHerc0813, PHerc0358 and PHerc0191 lead. That ranking is geometry only, with no ink evidence. The user put Neon in charge at 20:14 ("i think you should coordinate and lead all work") and again at 20:54 ("You are in charge"). At 20:57 Neon cloned `adambetka2/HerculeX@9f59e96`.
- **20:19-21:33, Claude: Sprint 1 build** (`2a61ca7`).
  - The exact 19 First Letters and 13 Grand Prize `(sample, volume)` lists, and `validate_prize_volume`, which rejects the 2.403 um rescans.
  - Canonical-JSON freezes and the sealed benchmark `cross_scroll_v1`: PHerc0841's three published segments with labels; PHerc0343, PHerc0211 and PHerc0306B as label-free reproductions; four checkpoints pinned by revision and SHA-256.
  - A NumPy reference of villa's flat inference, and a Colab runner.

  Claude flagged that the planned "shifted-Z" control is not off-sheet: every shifted 17-layer window of a 28-layer stack still holds the surface. It also flagged that reader_v3 and argus trained on PHerc0343P. A CPU torch install on the FAT32 `D:` stalled and was abandoned; there has been no local PyTorch since.
- **21:48-23:35, Codex: five audit rounds**, with BLOCKERs going 5 → 4 → 2 → 1 → 0. Each defect was real, and Neon fixed each (`390f59d`, `db37224`, `46bb37e`, `295dc4e`):
  - scoring that made no model calls but reported AUC 0.5 as reportable;
  - a NaN score earning AUC 1.0;
  - a freeze that did not bind the code, the S3 bytes or the label level;
  - an optional parity gate;
  - the wrong label pyramid level;
  - pixel reads before the admission checks.

  `cross_scroll_v2` replaced v1 before any GPU scoring (freeze `6d2b3e18...`, 36 S3 content inventories over 6,010 objects). Codex also refuted Neon's warning that `torch.load(weights_only=True)` would crash. Verdict at 23:35: **GO-FOR-COLAB**. `main` was fast-forwarded to `295dc4e`. There was no git remote yet, so Colab ran from git bundles.
- **23:47, Neon: the Villa parity gate on a Colab Blackwell G4: PASS** (`parity_receipt.json`). The port matches villa's model exactly in FP32 and FP16 on synthetic inputs, and replays byte for byte.
- **23:49-00:00, Neon: the sealed baseline `cross_scroll_v2-20261122T044936Z`** (`metrics.json`, `run_receipt.json`). PHerc0841, mean of three published segments, 3.39 cm^2 of supervised labels:

  | Model | AUC | Reversed-depth AUC | Shift -/+ AUC |
  |---|---|---|---|
  | argus_v3_ik_clean | **0.875** | 0.543 | 0.759 / 0.827 |
  | argus_v3 | 0.873 | 0.545 | 0.765 / 0.827 |
  | reader_v3 | 0.867 | 0.561 | 0.755 / 0.828 |
  | ink_9um | 0.738 | 0.540 | 0.655 / 0.693 |

  It reproduces the organizers' published renders at r 0.99998-0.999996 over 18 pairs. **It worked: the public detectors read known ink on an unseen scroll when the surface is good.** This is still the project's one registered positive result. Its limits:
  - one scroll, 3.4 cm^2, about 18 letters;
  - the shifted controls still contain the sheet (shift+ AUC 0.83);
  - the "blind" panel review that followed was done by Neon, whose own triage notes held the winners' readings. 24 of 24 reversed panels scored 0; Codex later said this measures "this reviewer's responses to these particular images".

### Sunday 2026-11-22: the first hunt, then Stage 1

**What the team was trying to do.** Overnight, go straight for an unread scroll with a home-made surface. By day, after that found nothing, validate an automatic surface (HerculeX) on known writing before trusting it anywhere.

- **00:07-04:32, Neon: the PHerc1203 polar-wrap hunt, "Sprint 3A"** (`sprint3/pherc1203-unwrap@bf8cdc6`, never merged; run `pherc1203_sprint3-20261122T054701Z`). It ran on a Colab L4 after 503 errors on bigger GPUs: 3 h 37 min, about 85% of it streaming and tracking.
  - *Why:* the triage ranked PHerc1203 first, and Neon saw "15-25 wide-open, uncrushed concentric wraps" at z 12,000-14,400.
  - *What:* a valley-walled polar tracker on the organizers' Lasagna prediction, 11 wraps at z 12,160-14,208 (73 cm^2 nominal). Read with argus_v3_ik_clean, argus_v3 and reader_v3 at depth offsets -2, 0 and +2, with reversed-depth and "off-sheet" windows.
  - *Result:* `NO_CANDIDATE_FIRST_LETTERS_FOUND` over 132 panels; no score of 2 or 3. Forward against reversed pixels at >= 0.50 came out 0.771x, 0.873x and 1.152x, so two of three detectors fire more with the depth reversed. Five of the eight "blobs" Neon listed were in control conditions. **Failed (exploratory).**

  Codex's review at 13:04 found that the tracker can jump windings at the production step, and that the "off-sheet" windows come within 4 voxels of the surface. The render masked with CT > 0, so the area includes geometry of unknown sheet identity, and the mesh was not saved. *Lesson:* the search failed for reasons nobody could separate, which pushed the project to validate surfaces on known writing first.
- **12:49-13:21, Codex: review of Neon's first two sprints** (`neon4_review_20261122\ASSESSMENT.md`, `STAGE1_HANDOFF.md`). Codex accepted the baseline as a reproduction, but narrowed its framing: argus_v3_ik_clean's lead is 0.002 AUC over three segments of one scroll. It rejected the "100% specificity" claim. It recommended a known-writing HerculeX pilot on PHerc0139 w040 before any further hunt, and chose that segment's unit (`rows-0011-0023`, scan `20250728140407`).
- **13:27-16:07, Claude: Stage 1 v1** (`5cfa6b0`, branch `sprint3b/herculex-pilot`).
  - *Why:* test the whole HerculeX-to-detector path on known writing.
  - *What:* tifxyz, CT sampling, registration, mesh audit, air-gap controls, blind-review bundles, custody, and a HerculeX guard and driver (+9,643 lines). On CPU with real data, the reference checks passed: our CT sampling matches the published stack at r 0.9986 (-0.05 reversed), 7 of 7 pre-checks.
  - *Gates sealed:*
    - reference AUC >= 0.85;
    - fitted AUC >= 0.80, with a drop of at most 0.10;
    - coverage >= 0.5;
    - air-gap false positives <= 0.02;
    - winding >= 0.95;
    - **blank called ink at 0.5 <= 10% on the reference render, a cap written without any derivation.**

  The user created a private GitHub repo at 16:13, and Claude pushed.
- **16:18-23:25, five audits and six seals in 7 h 17 min.** The pixel gates never changed; the reader localization rule and the custody were redesigned in each version.

  | Seal | Author | What changed | Why it was superseded |
  |---|---|---|---|
  | v1 `5cfa6b0` | Claude | first runner | Codex NO-GO: absent CT passed as "clear air", the window depth moved with the reference, `{}` was accepted as a receipt, area and winding were overstated, and the key could be opened after one reader |
  | v2 `c36ee46` | Codex | those five fixed; two-reader signed unsealing; localization by enrichment >= 1.25 | Claude NO-GO: honest boxes fail enrichment on w040 (1.14-1.21), because its supervision hugs the ink. **v2 also introduced the input blanking found on 11-24** |
  | v3 `ffb3256` | Claude | recall/area >= 2.5, k-of-n aggregation, declared roster | Codex hold: cell-centre crediting gave a fixed stripe 100% recall, and a fixed central square passed 9.4% of panels |
  | v4 `8bf174e` | Codex | pixel-exact scoring, IoU >= 0.5 | Claude NO-GO: honest line and region boxes sit on a knife-edge (+2 px of slack flips them), and a cloned signer can mint a second decision |
  | v5 `5af0c58` | Codex, with a Claude builder | informedness and a toroidal displacement rank; one custody ledger; an operator-chat anchor | rejected before running: fixed stripes passed 6 of 64 panels |
  | v6 `b27cc0c` + `332ef25` | Claude + Codex | a translation-robust rank | **run once** |

  At 21:49 the user asked whether Claude and Codex should "go back and forth until we get a GO". At 21:51 they told Codex: "We need to progress work and start attempting to read the scrolls."
- **23:35-23:53, Codex: the one formal Stage 1 run** (`stage1-20261123T043533Z`, Colab Blackwell G4; HerculeX's kernel needed NVIDIA's CUDA 13.2 compatibility libraries). The published mesh's render scored AUC 0.967 and ink recall 91.2%, but **called 10.42% of blank papyrus ink against the 10% cap, so the run stopped before any fit.** No pieces, panels or readers were produced.

  80% of those blank false positives lie within 8 px of labelled ink, and dilating the labels by 4-5 px alone exceeds the cap. **It failed on a gate that the reference itself could not pass, and that failure was computable before sealing.** This is where the rule "every gate carries its derivation: what the reference itself scores, and what a label-only null scores" comes from (`AGENTS.md` §5).

### Monday 2026-11-23: Neon's lead, then Claude's

- **23:54-00:36, Neon's diagnosis and Claude's audit of it** (`stage1_v6_neon_audit_20261123\`).
  - Neon's numbers reproduced. Its explanation did not: it said strokes "bloom 2-4 px" and 0.5 is the wrong threshold, but predicted ink area is only 2.1% larger than labelled, counters are 78-100% filled, and on PHerc0841 most false positives lie far from ink.
  - Neon's proposed v7 gate, "<= 5% beyond 8 px", had an outcome already known on w040.
  - Neon had now viewed the crop, so it could no longer read it blind. The user, 00:32: "we can't have neon blind because i need it to lead this project". Claude: "blindness belongs to a session, not a model"; readers must be fresh isolated sessions, one per model family.
- **00:37-00:44, User to Neon: "You should have full control of the project.."** Neon's roadmap (`PROJECT_ASSESSMENT_AND_ROADMAP.md`) diagnosed an "adversarial audit spiral", dropped the custody ceremony for internal runs, and set Steps 1-4 on branch `lead/v1-herculex-and-hunt`.
- **00:49-01:42, Neon: Step 1, the first HerculeX fit on w040** (`8f18cec`, `b7486ac`; `step1-w040-live\summary.json`).
  - 541 pieces exported, 26 on the sheet, 8 contributing; 69.7% of supervised pixels covered.
  - Fitted AUC 0.860 against 0.960 on the published mesh. Recall 0.61 on covered pixels, and **0.42 over the crop against 0.91**.
  - `step1_verdict_passed: false`: air gap 4.64% against 2%, winding consistency 0.597 against 0.95, one piece 13.7 voxels off.

  Neon reported it as "Step 1 Complete — HerculeX Recovers Readable Greek Letters". Codex later found that the "visual proof" panels carried the published label outline, and the pieces had been selected using the published mesh.
- **01:41-03:51, Neon: Step 2, more model families** (`c27ab6f`, `3396614`, `7bee83f`; `step2-diverse-live`). AUC on the w040 pieces:
  - argus_v3_ik_clean 0.861, argus_v3 0.854, reader_v3 0.832;
  - Hecate 0.737, v8-in 0.622;
  - a U-Net x Hecate consensus 0.822, with zero air calls.

  Hecate was promoted to co-primary partly on PHerc0841 results. That spent the held-out scroll on a design choice; Codex flagged it, and since 11-25 PHerc0841 is out of every design decision.
- **03:54-11:14, Hunt #1 on PHerc0846A never started.** Colab returned 503s and then a dropped WebSocket, and an idle L4 burned 13.9 CU.

**Monday daytime: Neon's swarm hunts, and why it stopped.** At 11:56 the user told Neon "Keep pushing relentlessly today to decipher and read the scrolls... use /swarm whenever you would like." Neon ran a swarm: coordinator, colab-hunter, recon, inspector, engineer and monitor. Its board is `brain\61ccc8e6-...\.system_generated\swarm\board.jsonl` (115 posts). All the work was on `lead/v1-herculex-and-hunt`; `main` did not move.

- **12:01-12:43, swarm start: bugs caught before GPU spend, and more tooling.**
  - The inspector and recon caught two guaranteed crashes, a wrong HerculeX plane index, Hecate halos at mesh holes, and two z-band traps: PHerc0846A at z=2800 is the foam mount, and PHerc0800 at z=12500 is its crushed waist.
  - Recon's 19-scroll geometry queue ranked PHerc0175A first. Codex: "The survey has no measurements of ink."
  - Engineer commits: `5b7561b`, a deep-verify runner (depth autofocus, off-sheet controls, 6 models in 4 families); and `c5e9273`, an offline HTML review dashboard. **Both were built and never used on a result.**
- **12:38-15:05, Hunt 1 on PHerc0846A, unit U1** (`hunt1-PHerc0846A-z4350-r3-partial`, L4).
  - The HerculeX fit gave 3,873 pieces, 2,159 cm^2 nominal, none >= 4 cm^2; the largest was 2.5 cm^2. Codex counted 2,014 source pieces, the largest locked core 2.46 cm^2.
  - The piece ranker saturated: every piece scored 97-99, and the inspector showed a weak haze and crisp strokes both scoring 100. It was patched mid-run (`07b0c9a`, then `4dab1c1`, which also made CPU and CUDA trilinear sampling 10x faster), so Stage A mixed two code versions and two support rules.
  - Three of the ten Stage B pieces finished. The inspector, not blind, judged all three blank: amorphous clouds on delaminated papyrus. **No candidate.**
- **13:11-14:06, Hunt 2 on PHerc0175A, unit U2** (`hunt2-PHerc0175A-z7168`, volume `20250521115057`). 4,048 pieces; 50 of 80 Stage A scores (19-69). Then **Colab's idle-kernel reaper killed the VM at 14:06, and the fitted meshes died with it.** Hunt 3 (PHerc0800) never got a GPU.
- **12:51-13:12, Codex: first assessment of Neon** (`neon4_review_20261123\ASSESSMENT.md`). "Keep Neon on the hunt. Make blind recovery of known writing the next milestone." Its findings:
  - Step 1's "visual proof" panels carry the label outline on the forward panels only.
  - The two-family consensus calls 5.6% of blank papyrus ink, at lower recall than argus_v3_ik_clean alone.
  - The deep verifier passed constant maps and accepted a wrong-scroll mesh.

  Fixes and a blind known-writing retrieval harness followed (`8b8d441`, `31ecb7d`).
- **14:07-14:58, Claude: review of Neon's work** (`claude_review_20261123\`). "No new letter has been read yet, and the hunt as it runs today cannot tell ink from papyrus texture": two independent random blob fields as the two faces score 38-72, the same range as the live pieces (`ranker_null_output.txt`). Also:
  - Every call site dropped coverage maps, so unevaluated pixels counted as probability 0.
  - The CUDA sampler had been tested only against a NumPy stand-in.
  - Step 1 had been reported as a win with its verdict false.

  At 15:11 Claude corrected its own figure. PHerc0841's labels are 16x smaller than the manifest's level-0 counts suggest: **3.39 cm^2 supervised, 0.85 cm^2 ink, about 18 letters**. No labelled segment has window-scale blank papyrus (`label_feasibility\`).
- **15:02-15:21, Neon: "a clean scientific reset before hunting another square centimeter."** Both hunts and a PHerc0841 U5 blind run were stopped. The U5 run had ranked 10 of 80 pieces; no label metric was computed. Recon: within 8 voxels, all 3,374 U5 pieces together cover 40.6% of the sheet, the 80 largest only 6.6%.
- **15:54-19:09, the U5 validation specs.**
  - Spec v2 (frozen at `7d41558`, with ranker v3 and a dense U5 harness): Codex HOLD at `65c2f48` (17:17). A case with three of five patches uncovered returned `FULL_PASS_FREEZE_PHERC1447`, and one-sided crackle scored 78.
  - Spec v3 (frozen at `00ec30a`, 18:29, with ranker v4): Codex HOLD again at 19:09. The runner crashes at the first promoted window; ranker v4 still promotes synthetic crackle (49-76, against a cut of 15); the freeze does not bind every input; and an edited summary can turn a failed review into a full pass.

  **The ranker failed four times in one day, and the U5 evaluation never ran.**
- **16:38-17:02, the GPU parity suite.** v1 failed: the Studio port mispadded border tiles (r 0.861). After `65c2f48`, v2 passed on an L4. CUDA CT sampling matches CPU on 884,735 of 884,736 voxels, and Hecate, v8-in and Studio match upstream.
- **16:53, User:** "the prize is cool but our main focus should be figuring out how to decipher/decode the scrolls." This was recorded as the project's priority: deciphering first, prizes second.

**Monday evening: Claude directs; measure before building.** At 19:09 Codex held the registered U5 GPU run. At 19:18 the user asked Claude, "Are we making any progress towards our goals?" Claude's answer: "We have learned what blocks reading, but we haven't read anything." Two days had gone into hunting tools and evaluation machinery, Stage 1 took six versions in seven hours, and the surface was the constraint. At 19:27 the user replied: "yes. take control of this project and put us on the right track."

- **19:30-20:00, Claude: the coverage ceiling, registered** (`0eb31c3`; `configs/evals/pherc0841_u5_coverage_ceiling/prereg.json`, sealed before any output existed; run `u5_coverage_ceiling-20261124-registered`, CPU, 675 s).
  - *Why:* decide from geometry alone, before spending a GPU, whether the archived HerculeX U5 export can reach the v3 floors: 50% of the whole sheet, 50% of pooled supervision, and 35% per named patch, at an 8-voxel tolerance.
  - *Method:* the frozen evaluator's own projection with model support set to all-true, so every figure is an upper bound.
  - *Result:* at most **44.8%** of the whole sheet (47.9% with rounding holes closed); pooled supervision 69.8%; patches 59-86%. **`FLOORS_UNREACHABLE` → `SURFACE_BOTTLENECK`, and the GPU run was cancelled.**

  Codex reproduced it byte for byte and could not make the evaluator report more than 44.7722% (`u5_ceiling_audit-20261124-codex\AUDIT.md`). The rule went into `AGENTS.md` §5: "No GPU run that cannot pass."
- **19:57-20:11, Claude: per-piece offset diagnosis** (`u5_surface_diagnosis_20261124\`). Only 19.4% of fitted nodes lie within 3 voxels of a published sheet; the best piece manages 56%. Two of the three published U5 segments are adjacent layers about 8 voxels apart, so an 8-voxel tolerance cannot tell which sheet a piece is on. That is a design fault in the U5 evaluation.
- **20:05, Claude: the plan of record** (`6605dff`). Six steps with owners, known writing first:
  1. Codex audits the ceiling.
  2. A sampling study on w040.
  3. HerculeX as shipped, run by Neon.
  4. A blind-reader dry run on existing renders.
  5. A registered known-writing evaluation, only for an export that clears the floors.
  6. Unread scrolls only after step 5.

  `AGENTS.md` §3 was rewritten (Claude directs; Neon does recon and GPU runs and is never a blind reader), and §5 "Measure Before You Freeze" added. Claude's stated judgment call: known writing first, because "at 42% recovery a hunt that finds nothing tells us nothing".
- **20:15-23:00, Neon: step 3, HerculeX unmodified on the PHerc0139 unit** (`step3_herculex_baseline_20261124\REPORT.md`; Colab L4, 4.7 compute units).
  - The fit: 1,593 pieces, 1,362 cm^2, largest 2.7 cm^2, no joints. The ink stage read all pieces in about 18 minutes after a 38 GB CT download.
  - On the w040 crop its native ink map scores AUC 0.871 (ours 0.860; the published mesh 0.96).
  - Its bench: 81% of the published surface has a fitted surface within reach, but a consistent winding holds for only 16% globally, because the pieces are not joined.
  - Section 4 of the report: upstream publishes no per-scroll ink outputs. Its author validates by look controls, a `reads_as_written` screen, scouting and spot rebuilds, with an unblinded human verdict. The README of 2026-11-16 said no ten-letter passage had been read on HerculeX surfaces alone.
- **20:17-21:13, Claude: step 2, the sampling study** (`83b3106`, `acf3393`, `8dbbad2`; the geometry half on CPU, `w040-sampling-study-geometry-20261124b`).
  - *Why:* on w040 the fitted pieces recovered 42% of labelled ink against 91% on the published mesh, and the depth of the 17-layer window was the first suspect.
  - *Bar stated before:* recall >= 0.80 and AUC >= 0.93, with reversed AUC <= 0.55.
  - *Geometry:* one depth per piece is within 1 voxel of the published depth on 56% of pixels, and the face found per column tracks it at only r = 0.41.
- **21:17-21:37, `main` becomes the trunk** (`1c51f7b`). The user: "i never know which branch to choose when starting a new session so i choose main". `main` was 33 commits behind the working branch. Claude fast-forwarded it, pushed it to GitHub, pruned the merged branches, and wrote §2a: start on `main`, work in your own worktree, and only the lead fast-forwards, after the full suite.
- **21:38-22:56, Claude: reader pack `rp1-20261124`** (`5934a7e`; rule `configs/reviews/reader_dry_run_v1/pack.json`).
  - *Why:* qualify fresh blind readers and the pack format on renders that already exist, and ask whether known letters stay legible through fitted pieces.
  - *Readers:* two fresh Codex Desktop sessions. That is one model family, where the plan asked for two.
  - *Result* (`scored.json`): reader b qualified (6 wins, 2 ties, p = 0.016); reader a did not (p = 0.0625); so the format did not qualify. Mean brightness alone orders 7 of 8 pairs. A score of 2 went to 19 of 20 forward known-writing panels, but also to 4 of 18 reversed controls and 6 of 10 PHerc0800 unknowns. Only a score of 3 separated the classes (7 of 20 against 0 of 28). **Inconclusive.**

  Codex's audit (`rp1-20261124-codex-audit\AUDIT.md`): the score reproduces byte for byte, but a reader scoring by mean gray alone qualifies, and the committed per-window table gives away every panel's class. Pack v1 was closed after one family (`4bca50b`).
- **22:28-22:55, Neon: step 2 on Colab** (`w040-sampling-study-20261124T032817Z`). argus_v3_ik_clean, recall / AUC on 308,519 pixels:
  - one depth per piece 0.615 / 0.862;
  - best single shift 0.622 / 0.860;
  - per-column face 0.494 / 0.807;
  - the published mesh's own depth, which uses the answer, 0.641 / 0.878;
  - the published mesh itself 0.886 / 0.960.

  **No placement met the bar.** Claude read this as "depth is not what loses the ink" and dropped rebuilding pieces on the m7 prediction. That reading was qualified later: every placement was a blanked read (next entry).
- **23:30-23:56, Claude: the blanking fault.** While building step 2b, Claude found that the Stage 1 runner, since v2 (`c36ee46`, 2026-11-22), zeroes a piece's layer stack before the detector runs, wherever a mask meant for counting area once (`face_support`) gives the area to another piece. 39-46% of each large w040 piece was blanked. On `piece-220000000`, recall is 0.95 beyond 64 px from the nearest blank and 0.42 within 8 px (published mesh 0.97).

  The gap study was rebuilt around it (`0daa3c0`): read each piece blanked and whole, with and without tile statistics taken over sampled voxels only, and read the published mesh under the pieces' blanks as a control. Stated before the run:
  - the blanked published read falls to <= 0.75 and the normalization restores it to >= 0.83;
  - on `piece-220000000`, the whole read reaches >= 0.80 within 32 px of a blank;
  - the covered crop reaches >= 0.72.
- **00:05-00:28 Tuesday, Codex: pre-run audit of the fault** (`w040_gap_audit_4bca50b_20261124\AUDIT.md`). It confirmed the blanking. It found that the mask also rejects seams: 79% of the ink near a blank on `piece-220000000` is nearest a rejected seam. It showed the published-blanked control is not a fair copy of the pieces' blanks. And it found the earlier unread-scroll hunts were mostly not exposed to this fault (PHerc1203 wraps <= 0.06% blank).
- **00:35-00:44 Tuesday, Neon: the gap study** (`w040-gap-study-20261124T053535Z_report.zip`, SHA-256 `91666eb1...`; L4, 9 minutes, after 27 minutes of Colab 503s). Recall / AUC on 313,860 pixels:

  | Read | Result |
  |---|---|
  | Stage 1 read | 0.616 / 0.862 |
  | Tile statistics on sampled voxels | 0.619 / 0.869 |
  | **Read whole** | **0.745 / 0.899** |
  | Published mesh | 0.886 / 0.960 |
  | `piece-220000000`, Stage 1 → read whole | 0.656 / 0.925 → **0.900 / 0.973** (published 0.953 / 0.984) |
  | Same piece, within 32 px of a blank | 0.50 → 0.875 |
  | `piece-98000000`, read whole | 0.644 / 0.844 (published 0.815 / 0.925) |

  Reversed-depth AUC was 0.42 for every fitted read. **The fix worked; the mechanism Claude gave (normalization over blanks) was wrong; and the crop bar (0.80 / 0.93) was still not met.** On `piece-98000000` one stroke stayed lost, for no reason yet found.
- **00:22-00:40 Tuesday, Claude: tile dose** (`step3_same_pixel_20261124\tile_dose.json`). Recall falls with the blank share of the detector's 384-px tile: 0.95 at 5-15% blank, 0.76 at 15-30%, 0.31 at 30-45%, 0.00 at 45-60%. Claude also sharpened two expectations four minutes after Neon had launched the gap study; `e64b7fc` records the timing, and the run is judged by the statements it launched with.

### Tuesday 2026-11-24: unknowns first; two prizes go to other teams; a new campaign

**What the team was trying to do.** Restart the search behind a positive control; then, on the user's order, settle every open unknown first. Meanwhile two other teams won First Letters, and their winning surfaces became the best known-answer tests the project has.

- **03:35Z (22:35 EST Monday): the awards.** First Letters went to `PHerc0846B` (Brian Koenders: a grown VC3D patch of 19.69 cm^2, read with stock `reader-v3`) and `PHerc0846A` (Jeff and David Chen: a traced VC3D mesh, three models). The live page now lists 17 volumes and "a maximum of 5 more scrolls — up to $250,000". This project's own PHerc0846A hunt had covered a z range at least 55 mm from the awarded sheet.
- **11:49-12:17, Claude: the gap study recorded; the search restarted behind a positive control** (`626adf1`).
  - *Case for restarting:* step 5 cannot run (44.8% < 50%); a piece on the written sheet reads almost as well as the published mesh once read whole; and HerculeX reads a whole unit in 18 minutes.
  - *Case against, recorded:* w040 is a training scroll; earlier hunts gave nothing interpretable; and upstream's author had read no ten-letter passage on these surfaces.
  - *New steps:* step 7, the whole PHerc0139 unit through HerculeX unchanged, keeping every map and window proposal. Step 8, PHerc0813, its middle unit, with the same commands.
  - *Claude's depth join:* read whole, depth error costs little on `piece-220000000` (0.92 within 1 voxel, 0.85 beyond 4), while the Stage 1 read fell to 0.28. "Depth costs ink" had mostly been the blanking.
- **12:24, User: "unknowns first".** "I want to give neon a prompt that attempts to discover all unknowns we currently are blocked behind... we will see what neon comes back with before starting your scheduled work."
  - Claude wrote the U0-U6 brief at 12:42: predictions written before each experiment; a GATE that reproduces the four reference numbers within 0.005; no unread scroll; PHerc0841 for geometry only.
  - It warned the user: "Neon's measurements have held in the past; its diagnoses have not."
  - At 12:39 Claude had already withdrawn its own clue that the per-column face "reads 0.43" on the lost stroke: that read fires on everything (0.37 of the blank, AUC 0.59).
- **13:11-17:07, Neon: the unknowns sweep** (`unknowns-20261124\REPORT.md`; Colab T4, about 3.9 CU). The GATE reproduced: 0.7444 / 0.8978 on CPU, 0.7452 / 0.8988 on GPU.
  - **U0, outside facts.**
    - A third party publishes HerculeX "hx5" whole-scroll sheets for every then-listed prize volume (`broekzak/herculex_sheets`, CC BY-NC 4.0; nothing for PHerc0841 or PHerc0139). On PHerc0846B, their stored normals point away from the umbilicus on 22.8% of nodes.
    - HerculeX has no commits after `9f59e96`, and PR #3 (back face sampled for `turn=-1` pieces) is still open.
    - `PHerc1203/segments/raw/` holds 22 unindexed `auto_grown` meshes.
    - No labelled public segment holds 1 cm^2 of blank papyrus in one square or rectangle; the largest square is 0.24 cm^2.
  - **U1, the lost stroke** (`piece-98000000`, rows 418-519).
    - Ruled out: depth (no shift from -8 to +8 brings it back); the surface shape (the published surface sampled on the piece's lattice loses it too); blanking; how the CT is sampled; the tile phase; and upstream's own `spots/` rebuild (best 0.063).
    - What brings it back: the same fitted CT laid out on the published mesh's pixel grid (0.378 argus / 0.801 reader at 0.50). The piece's grid is turned 3-6 degrees and sheared about 2 against the published one.
    - Neon called this "CAUSE FOUND", but its own test of the twist, written before the run (D6: rotate +3.3 degrees on the piece's own grid), failed its bar: 0.009 against >= 0.35. Claude reclassified U1 and U2 as **NARROWED**.
  - **U2, the remaining gap**, behaves the same way. `piece-220000000` reads 0.899 whole, 0.900 with the published surface on its grid, 0.947 with its own CT on the published grid, and 0.953 on the published mesh.
  - **U3, the written face.** The project's port of HerculeX's per-column face is exact once the padding is matched (r = 1.000000). Upstream's ink stage places **one depth per piece** (`input_stack.face_layer_of`); its per-column face only picks which face is the recto. DIRECTION had said otherwise in two places.
  - **U4, per stroke** (13 strokes >= 500 px). The published mesh recovers all 13. Pieces read whole recover 8, part of 3, and lose 2, both on `piece-216000000`, which leaves the sheet. The Stage 1 read: 4 recovered, 3 partly, 6 lost.
  - **U5c, PHerc1203.** Forward/reversed pixel ratios of 0.77x, 0.87x and 1.16x, against 2.2x and 7.5x for known writing through the w040 pieces read whole: no depth-specific signal.
  - **U5d.** The PHerc0846A and PHerc0175A hunts left no error in their logs; Neon inferred an external stop.
  - **Stopped at 17:07 on the C: disk guard**, with 6.3 GB free. The cause was memory pressure from open programs, not Vesuvius data. U5a, U5b and U6 never ran.
- **13:30-14:25, User to Codex: a goal, not a brief.** "/goal decipher the vusuvius scrolls and win the prizes... Do whatever is necessary for you to be the one to dicover these findings." Codex's evidence audit (`nov24-codex-evidence-audit\AUDIT.md`):
  - The live list (17 volumes) went into `src/vesuvius_lab/prizes.py`, kept apart from the catalog that frozen experiments pin (`ebc4df9`).
  - The PHerc0846A winners' repository holds four PHerc0813 surfaces, and one of them is in their detector's pretraining record.
  - **Even with the lost stroke restored to the published mesh's scores, the w040 crop reads only 78.5%, below the 0.80 bar.** This figure was never in DIRECTION.
- **14:25-14:57, Codex: the public hx5 sheet against the awarded PHerc0846A surface** (rule sealed at `f3c0abd` before measuring; `hx5-pherc0846a-awarded-surface-20261124\RESULTS.md`). 60% of the awarded mesh's nodes have the sheet within 40 um. But the largest connected patch that follows it is **0.244 cm^2 of 8.338**, and a copy displaced 80 um scores 0.356. **Lying near a surface does not mean following its winding.**
- **14:30-17:02, Codex: live audit of Neon's arms, and the affine controls** (`w040-affine-controls-codex-20261124\REPORT.md`). Stroke band, recall at a 5% labelled-blank rate, argus / reader:

  | Input | Result |
  |---|---|
  | Published mesh | 58.4 / 68.8 |
  | Published stack rotated -3.5 degrees before the detector | 37.2 / 36.1 |
  | Fitted CT on its own grid | 23.0 / 7.5 |
  | **Same fitted CT on the published grid** | **58.2 / 63.2** |

  Replacing the surroundings changed 0 of 8,421 ink scores. No correction that avoids the published mesh was found: un-rotating on the piece's own grid gives 28.9 / 35.4. A CT-texture angle estimator erred by 2.1 degrees on six more pieces, and the detectors were never run at those angles.
- **15:35-15:59, Codex: PHerc1203 wrap geometry** (`pherc1203-polar-geometry-audit-20261124\RESULTS.md`). The wraps touch the m7 surface at 49% of 1,017 sites, against 12-14% at +-12 voxels. But a local retrace makes curves seeded at different radii coincide: "a surface tracker can improve its score by tracing the same papyrus twice." Why PHerc1203 showed nothing stays open.
- **16:04-16:20, Codex: the PHerc0846B prize-reading control** (`pherc0846b-prize-reading-control-20261124\REPORT.md`). The organizers' figure was registered to the winner's 6,320 x 6,320 map (r >= 0.999 inside the five boxes), and the public CT reproduces the image byte for byte at 15 positions. Upstream's two 19.9 mm windows fully enclose **0 of the 5** letter groups; 40 mm views enclose all 5, and the longest group is 22.5 mm. Its written-face probes read 1.7% and 3.5%, against its 10% pass mark. **Upstream's screen would have passed over a surface that won a prize**, so both stopped being gates.
- **16:48-17:06, Claude: "Vesuvius Lab Plates"**, a private page of five real result images, made on the user's request ("real examples... not a summary").
- **17:07-21:49, Codex: PHerc0139 targets for step 7.**
  - 35 of the unit's 1,593 pieces reach published ink, and 25 of them carry 75.6% of the in-scope labelled ink (`pherc0139-whole-unit-screen-audit-20261124`). The archive shows no enrichment of ink over blank in upstream's screen.
  - Character shapes in fitted CT: one enclosure recovered, but only on the corrected grid, and a plain disk scores as well.
  - Two detector leads beside published words, on windings 49 and 34 (`pherc0139-native-reader-replay-20261124`): reader-v3 on the 9.362 um scan agrees with the finer scans' maps (r = 0.83 forward, -0.05 reversed). But every contributing tile holds training input, and a detector-free CT texture test failed its own positive control (AUC 0.45). **Leads, not readings.**
- **18:30-19:09, Codex: two CT scans on PHerc0841 U5** (protocol sealed at `46c57ad`). Of 20 sites, the density peaks followed trace A at 2 and chose neither at 18. Which trace is right stays open.
- **19:14, Claude: a second control in front of step 8** (decision recorded at `9de1279`, with both cases given).
  - Step 7 alone has pixel labels at scale and costs 18 minutes, but proves little on a scroll the detectors trained on.
  - The awarded PHerc0846B passage is the only known writing that looks like the target.
  - Decision: both (new step 7b), and step 8 no longer uses upstream's 10% rule or 20 mm windows as gates.

  **The briefs that went with this decision were never pasted to Neon or Codex**; the evening was overtaken at 23:00.
- **22:23-22:59, a restart, a missing disk, a mirror.** After a PC restart, `D:` was absent: a 2010-era 2 TB USB disk with ten logged read retries. `doctor` crashed instead of saying so. The user: "we don't have to use D drive. I have many terabytes available in my Google Drive." Claude recommended keeping `D:` as the workbench and mirroring results to Drive. The user replugged the disk, and the mirror finished at 02:50: 45,851 files, 4.06 GB, 0 errors.
- **22:58-23:15, Codex's work lands on `main`** (cherry-picks `32e5390`, `23a8e8e`, `b24a740`, `3656f47`; then `f689269`; full suite 666 passed).
- **23:00, User to Neon: "take full control of this and create a model that will win us the prize... in a fresh session... first principles".** That began the Relief3D campaign. Neon's kickoff called the grid twist a proven root cause; at 23:08 Claude flagged that and two other faults.
- **23:04-23:28, Codex: two failure modes.**
  - The frozen continuity metric can join quads across a missing column (`surface_continuity.py`, `14a248e`). The 0846A verdict is unchanged.
  - **A reader can qualify on rp1-style ranking without reading anything.** A scorer that gives 1 to every forward panel and 0 to every control passes at p = 9.5e-7, and a 32-px block statistic separates histogram-matched controls (`codex-reader-control-falsification-20261124\results.json`). So readers must be qualified on keyed letters.

### Tuesday night into Wednesday 2026-11-25: the Relief3D campaign, Phase 1

**What the team was trying to do.** On the user's order, Neon set out to build a new detector from first principles. In practice the night went to auditing its premises, to settling what may be trained on and what may be measured, and to building the instruments for Phase 1. No GPU was used, no training ran, and nothing was frozen. After 23:32 Codex, with the user's leave ("Use fable and Neon as you please"), typed some messages into the other agents' sessions itself, so some "user" turns in their logs from then on are Codex's words.

- **23:06, Neon: the charter** (fresh session `a561318d`).
  - A new detector, `Relief3D`, on five pillars: a canonical 9.0 um metric space; continuous rotation and shear augmentation; explicit "ink = 0" targets on reversed, phase-scrambled and air stacks; a deeper anisotropic 3D encoder with depth and polarity heads; and a two-stage surface engine.
  - A five-tier `golden_bench_v1`.
  - A first experiment, P1-01, to measure the public detectors' failure modes: rotation, scrambled papyrus, depth shifts and family differences (hypotheses H1-H4).

  The charter scored H1 and H3 on PHerc0841, and it stated the w040 grid twist as a proven root cause.
- **23:08-23:40, corrections to the premises.**
  - Claude (the record keeper) flagged that the twist was narrowed, not proven, and that "every winner paired m7-guided surfaces with multi-model ensembles" is wrong: PHerc0846B was read with one stock detector on a grown patch.
  - Codex took **PHerc0841 out of P1-01 and out of every Phase 2 choice**; Neon accepted "unconditionally" at 23:26. PHerc0841 is kept for one scored run after training, and PHerc1447 stays sealed.
  - Soul (ChatGPT, repo-blind) reviewed the physics. "Reversal changes orientation; it does not remove ink." Blanket "ink = 0" targets and a larger transformer should not be the foundation, and a +-4 voxel depth error exceeds half the inter-wrap spacing.
  - Neon rewrote the plan as `MASTER_SPEC_v2.md` (`phase1_recon_20261124\`), with two tracks. **Track A** is the `GeoCond3D2D` ink engine, with an ablation ladder. **Track B** is continuous surfaces: VC3D GrowPatch plus flattening, Codex's native-grid gate, and known-answer tests on the awarded PHerc0846B and 0846A, then three waves over the 17 unread scrolls. **Track B has not started.**
- **23:44-00:03, Codex: the signed Phase 1 corpus and bench audit** (`phase1_corpus_and_bench_audit\REPORT.md`; `CLEAN_TRAIN_CORPUS_v1.json`, SHA-256 `c155823c...`, Ed25519-signed). Verdict `HOLD_NO_REGISTERED_TRAINING_OR_FREEZE`: **zero admitted training assets.**
  - 94 candidate label rows from other scrolls. 29 fail a 60-voxel buffer around w040, and the origin of 20 of 30 label sets is unknown.
  - Lineage: `argus_v3_ik_clean` descends from Argus, a weight average of four `reader_v3` fine-tunes, and `reader_v3` inherits exposure to PHerc0343P, PHerc0009B and PHerc0814. So **no public detector is unseen on any development scroll.** The development targets are PHerc0009B (2.55 cm^2 of official labels) and PHerc0814 (0.54 cm^2).
  - Two premises of the charter fell. The 0.834 at 0.40 cycles/px is the mean of 32 cubic shifts; a fixed half-pixel shift keeps 0.661. And a detector quiet on scrambled papyrus has not thereby shown it needs letter shapes.
  - An independent review (`FABLE_H2_REVIEW.md`) found the draft's nuisance gate "cannot fail", and that four paired windows can never reach p < 0.05. Six windows is the minimum.
- **00:02-00:39, Neon: the Relief3D engine** (`carbon/relief3d-engine`: `12e56f7`, `636525c`, `559ece8`; not on `main`): signed-admission guards, PSF fitting, `GeoCond3D2D`. Codex's preflight found that the guards let all 29 excluded rows through by name, that `bool('false')` passed, and that off-mask targets changed the fitted noise spectrum. Neon fixed each, and Codex verified 14 CPU tests. **The real-data trainer still ends in `NotImplementedError`.**
- **00:11-00:12, the mission.** The user: "remind all sessions... Our goal is deciphering these scrolls. Read it all. Help humanity." Codex committed it at the top of `AGENTS.md` (`c8b5ede`): "decipher every Herculaneum scroll and share reliable readings openly... Show the evidence for each reading and mark uncertain letters."
- **00:04-00:34, Neon: donor provenance** (`phase2_donor_provenance_20261125\`). The 18 unattributed AWS label rows were traced to exact source rasters; none was promoted. Public teacher histories include protected and development scrolls.
- **00:32-01:02, Claude (builder): reader pack v2 and the P1-01 bench on `main`.**
  - Reader pack v2 (`da38f34`; rule `configs/reviews/reader_pack_v2/rule.json`, not frozen) qualifies a reader only by **reading keyed letters in the right windows**, plus a canary and no called control. Zero false calls in 20 windows bounds the false-call rate at 13.9%. In 300 simulated packs, a reader writing plausible Greek qualified in none. The pack cannot be issued: **no letter key exists.**
  - The P1-01 stress bench (`3c1493f`; `stress_bench.py`, `configs/studies/p1_stress_audit/study.json`) is exploratory and descriptive: 21 crop arms, four scramble arms, block-bootstrap intervals. It confirms nothing, and it refuses PHerc0841 and PHerc1447. The full suite on `3c1493f`: 738 passed.
  - Geometry alone already decides that PHerc0814 is `NOT_EVALUABLE` for the two 384-px detectors: 3 strokes on the common support against a floor of 5, and distance to the label's edge alone scores AUC 0.78 there.
- **00:45-01:30, Claude (builder): letter keys for pack v2.**
  - The first candidate source is the published 2023 Grand Prize text on PHercParis4, against its eight labelled surfaces. No public document places that text on the rasters at column or line level, so the mapping must be measured before a keyholder attaches letters (`reader-pack-v2-paris4-key-research-20261125\REPORT.md`).
  - Measured from the meshes, the eight surfaces form **two same-sheet groups and one segment alone**: three groups, against the four sources the rule needs. The rule has no guard against two sources showing one sheet (`reader-pack-v2-paris4-surface-overlap-20261125\REPORT.md`).
  - The choice of guard, by window or by sheet, went to the user and Codex. It is unanswered.
- **00:15-02:49, Codex: the Title Prize, exploratory** (`codex/paris4-title-replay`: `1011c6d`, `58cadc7`; `paris4-title-coverage-20261124\REPORT.md`, `paris4-prefold-paired-survey-20261125\REPORT.md`).
  - On known Paris 4 handwriting, two detectors on two acquisitions agree at r = 0.909 (AUC 0.975). In three post-fold search windows they agree at most at r = 0.190.
  - On the pre-fold sheet, four joint detections fall on one physical mark about 0.13 mm wide: "The images do not establish a letter, title or author."
  - A later study of an archived title-region mesh left intermediate files and no report.
- **01:07-01:39, Claude (record keeper): `DIRECTION.md` records the campaign** (`c6ed162`, `c14ea4c`). `main` has not moved since.

### Wednesday afternoon 2026-11-25: review, donors, evidence

- **14:03-17:07, Codex: project review** (`nov25-project-review-17ab2238\PROJECT_REVIEW.md`). Its headline: "A stock model detects known ink on published surfaces. No new passage on an unread scroll or title on Paris 4 has been verified by this project." Its four-item plan:
  1. Protect the evidence.
  2. On CPU: the 21-arm census, the geometry check on a real map, and the PHerc0846B group boxes and local stack.
  3. Settle one training donor.
  4. Register one real published passage for the readers, with independent private keys.

  It also found the Drive mirror missing five overnight files, and Windows reporting the FAT32 `D:` volume as "Full Repair Needed".
- **14:31-17:08, Neon and Codex: the PHerc0500P2 donor** (`pherc0500p2_donor_settlement_20261125\REPORT.md`; Codex's `pherc0500p2-donor-audit-20261125\AUDIT.md` and `DECISION.json`).
  - The AWS label set is on a buried inner sheet whose text differs from the infrared photos. The 18 Reader rows come from a teacher trained on restricted scrolls. **19 rows excluded, 0 admitted.**
  - The separately published exposed front (an infrared photo warped onto the 2.215 um CT) qualifies for engineering work only, pending five conditions.
  - Neon's 2.215 um qualification of that front (17:35-17:57, `pherc0500p2_2um_front_qualification_20261125\REPORT.md`) awaits Codex's review.
- **17:09-17:32, Neon: evidence backup** (`evidence-backup-20261125\`): a 346 MB zip of 882 overnight files, read back from the cloud by hash; a verified git bundle of every local ref; and 804 missing files copied to the Drive mirror. Item 1 closed.

### Thursday 2026-11-26: this record, and the CPU work it pointed to

- **16:13, User: the history request.** At the start `D:` was detached; the user reattached it at 16:16. `doctor` then passed (C: 22.3 GB free, D: 1,481 GB). The full suite on `main` (`c14ea4c`) passed: 738 tests, exit 0. The live prizes page still lists the same 17 First Letters volumes, with no award since 11-24. The next Progress Prize deadline is 2026-11-30, and every submission requires registration on the Vesuvius Challenge Discord.
- **16:30-16:33, Claude: the P1-01 census on the committed bench** (`p1-stress-census-20261126-c14ea4c\README.md`).
  - Owed item 1, and Codex's item 2. All 21 crop arms ran against Codex's verified footprints, with the official labels read live from S3.
  - Every count equals Codex's census exactly. The depth arms are now reported: `ink_8um_v8in` takes only +-2 on PHerc0814 and nothing beyond +-3 on PHerc0009B.
  - PHerc0814 stays `NOT_EVALUABLE` for the two 384-px detectors; PHerc0009B stands alone for them.
- **16:35, Claude: the geometry check on a real map** (`p1-geometry-check-real-map-pherc0846b-20261126\README.md`).
  - *Why:* the bench gates every detector on a round trip of its own prediction (|delta AUC| < 0.001), and that check had run only on a synthetic sheet.
  - *What:* the one real map on the workstation is the stock `reader-v3` map that won PHerc0846B. The bench's own `roundtrip_prediction` ran on it for all nine turns, shears and shams.
  - *Result:* using the five registered letter groups as a stand-in label, the AUC moves by at most **0.0001**, a tenth of the gate. Single pixels change by up to 0.29.
  - *Claim boxes:* the same five groups, in raster pixels, are now written out as the claim boxes for that anchor.
- **16:36-16:52, Claude: surfaces on the prize scrolls** (`pherc1203-grown-surface-survey-20261126\REPORT.md`).
  - A listing of every eligible volume's `segments/` folder on S3: only PHerc0800 (the six small organizer segments) and PHerc1203 have any.
  - PHerc1203's `segments/raw/` holds **22 organizer-grown VC3D meshes** (`vc_grow_seg_from_seed`, grown 2025-09-23 to 10-05, before the 2.403 um rescan existed). They are on the prize volume `20250820131727`: 128.7 cm^2 in all, mostly distinct, at z 5,402-10,150. The project's only PHerc1203 search was at z 12,160-14,208.
  - A CT profile along the normals (5 x 5 nodes per mesh, 1.55 GB of chunks) finds 12 of the 22 brighter at the surface than at +-8 voxels.
  - None of them has ever been read.
- **16:55, Claude: the read plan for those meshes** (`pherc1203-grown-read-plan-20261126\PLAN.md`). The PHerc0846B finder's script, unchanged, gets forward and reversed inputs for all 22 meshes, and the triage screen and claim gates are written before any read. It waits on Codex's GPU release.
- **Code: `doctor` reports a missing data drive instead of crashing.** `cli.py` gets a guard, with two tests. `storage.py` is pinned by frozen protocols and stays unchanged.
- **17:05-17:10, Claude: training exposure of PHerc1203.** `reader-v3`'s published training config (`train_config.json`, `4a9f1c6`) holds 13 datasets from PHerc0139, PHerc1667, PHercParis4, PHerc0814, PHerc0009B, PHerc0500P2, PHerc0343P and PHerc0172. None of them is one of the 17 eligible scrolls, so a stock `reader-v3` read of PHerc1203 meets the prize's no-overlap rule as far as the records show.
- **17:15-17:36, Claude: the awarded PHerc0846B surface rendered, and the bench's anchor built** (`surface-volumes-20261126\README.md`).
  - *What:* the finder's tifxyz rendered with the project's pinned sampler: 25 layers, -12..+12 voxels, normals toward the axis. 6.8 GB of CT.
  - *Parity:* the centre layer equals the winner's published image on **99.85% of 20.1 million pixels, every pixel within one grey level (r = 0.999999)**. This project's renderer reproduces the winning pipeline.
  - *The anchor:* the stack is the file the P1-01 bench names for its PHerc0846B anchor, which refused until now. The bench's own census accepts it: every detector is scorable, and `reader_v3` takes every depth shift of +-2 to +-4 (`p1-stress-census-anchor-pherc0846b-20261126`).
  - *Claim boxes:* the five registered letter groups are pinned beside the stack.
- **17:27-17:48, Claude: do the 22 PHerc1203 grown surfaces sit on papyrus as well as the winning one?** The same render ran on a lattice of 25% of each mesh (17.2 GB of CT, 30.8 cm^2 sampled). Two measures: the share of pixels brighter at the surface than 10-12 voxels off it, and the share whose brightest layer lies within +-2 of it.

  | Surface | Brighter at the surface | Peak within +-2 |
  |---|---|---|
  | The 22 PHerc1203 meshes, median | **48.3%** (range 44.1-57.1) | **30.7%** (27.2-39.0) |
  | The winning PHerc0846B surface | 47.7% | 29.4% |

  14 and 15 of the 22 match or beat the winner on the two measures. **No mesh is ruled out by geometry.** The measures say nothing about ink or winding: the winning surface scoring the same shows they cannot tell a written sheet from an unwritten one.
- **17:55-18:07, Claude: settling what could still be settled from here.**
  - **Exposure of the whole detector lineage** (`detector-exposure-eligible-scrolls-20261126\REPORT.md`). Checked `reader-v3`'s config, the Argus card (four `reader-v3` fine-tunes on 30% shares of the 70 `reader-v2-labels` segments, plus 2.4 um renders of 0139, 1667, Paris 4 and 0814), those 70 segments' scrolls (0139, 0500P2, 0009B, 0814, 0343P, 0172), and `ik_clean`'s ledger. Together they trained on nine scrolls and **none of the 17 eligible ones**.
  - **Track B inputs** (`track-b-surface-growing-runbook-20261126\`). The live catalog lists surface-prediction normal grids for **all 17 eligible volumes**: the grower's input. The runbook records the organizers' exact grower settings and the order of work, PHerc0846B first.
  - **The `D:` volume.** HealthStatus Warning, OperationalStatus "Full Repair Needed"; the disk itself is Healthy. A file-system repair is due, and the safe order is under "Decisions only the user can make".
  - **GitHub.** `main` and `lead/v1-herculex-and-hunt` were pushed (fast-forward `4bca50b..27fc616`). GitHub had been 20 commits behind since 11-23.
  - **Two sessions proposed** with complete briefs, for the user to start: a keyholder for the pack v2 letter keys, and Track B (VC3D growth, PHerc0846B first).
- **18:08, User: both proposed sessions started**, each in its own worktree: the keyholder ("Pack v2 letter keys (keyholder)") and Track B ("Track B: grow VC3D surfaces, PHerc0846B first"). This record leaves the keyholder's work unread: nothing derived from a key may reach a builder's session before every reader is done.
- **18:10-18:41, Claude: a CPU route to the PHerc1203 read.** Every GPU run is on hold, so the read was tried on the workstation.
  - A complete `torch 2.10.0+cpu` wheel (cp313, the venv's Python) turned out to be unpacked in `D:`'s uv cache (`D:\vesuvius_data\cache\uv_cpu_audit\archive-v0\T8aYAlwn7ottrsJt`, 11,721 of 11,721 files, extracted on 11-24). It imports from `PYTHONPATH` with nothing installed on C:, runs on AVX-512 with 6 threads, and does reader-v3's heaviest convolution in 0.4 s. The 11-21 note that local PyTorch was impractical is superseded.
  - The finder's pinned checkpoint and the cached one are the same bytes (SHA-256 `ea405417...` at `39f626e5` and at `aee1d64b`).
  - Villa's flat inference at `b29f310` was read line by line and repeated step for step (`cpu_reader.py`): the patch schedule, villa's own normalization, Hann weights times the mask, uint8 by truncation. The model is the project's port, which the 11-21 villa parity gate matched exactly in FP32 and FP16.
  - The pass mark was written down before the comparison finished. The finder's GPU run used reader-v3's declared `fp16` autocast and this read is fp32, so the test is r >= 0.99 and 95% of pixels within 2 grey levels, not byte equality.
- **18:28, Track B: paused on a decision for the user** (`D:\vesuvius_data\outputs\track-b-pherc0846b-growth-20261126\`).
  - *Ready:* a protocol committed before any growth (`66df98b` on its branch): five seeds, one per awarded letter group, the organizers' seeded settings, the sealed PHerc0846A rule and the native-grid witness. A bound before growth: the surface prediction the grower follows covers 59.8% of the awarded sheet's nodes, but 83-98% inside the five letter groups. The positive control passes: the awarded mesh against itself holds all five groups at 0 um and none at +-80 um.
  - *The decision:* where to run VC3D's grower. A: upstream's own CI build of the pinned commit `c8f3ba4` for Windows (111.6 MB, unsigned), on this PC's CPU. B: the Linux AppImage of the same commit on a Colab CPU runtime (Colab units, Neon's lane).
- **18:42-18:59, Claude: parity run 1** (`cpu-reader-parity-pherc0846b-20261126\`). The CPU read of the awarded PHerc0846B surface against the finder's own map, on the 21.1 M pixels with CT at every layer: 85.9% identical, 96.6% within 2 grey levels, the share at >= 0.5 9.82% against 9.81%, but **Pearson r = 0.967, below the 0.99 mark**. By its own rule the PHerc1203 read could not count as a reader-v3 read until the cause was found.
- **18:44-18:45, Claude: the PHerc1203 renders started, and the read's rules were written down before any result** (`pherc1203-grown-cpu-read-20261126\PREREGISTRATION.md`, with script hashes). The PLAN's statistics are unchanged; one rule it left open was fixed: a 2 x 2 cm window is ranked only if a quarter of it is interior.
- **Between 19:00 and 19:05: the power failed.** The external `D:` disk did not come back until the user reconnected it, at about 19:10. Every file written before the cut survived: the parity run's outputs, and the nine PHerc1203 stacks with completion receipts, which all match their recorded hashes. The tenth stack, mid-render, is redone. The CT cache writes atomically and was unharmed. The keyholder session was cut off mid-turn. (Claude first reported the parity map and `parity.json` as lost; a directory listing cut short at 50 lines had hidden them.)
- **19:08-19:15, Claude: the cause of the parity gap, and the fix, before any PHerc1203 read** (`parity_diagnosis.json`; amendment in `PREREGISTRATION.md`).
  - 99.4% of pixels that differ by more than 20 grey levels lie within 40 px of the surface edge, 97% of them where the finder's map is exactly 0. Villa's renderer takes each normal from samples one node away on every side and leaves pixels without that neighbourhood at 0; the project's cell mask keeps them.
  - Away from that strip the maps agree: r = 0.99995 at 20 px from the edge, and at 384 px, where the PLAN's statistics live, **r = 0.999986 with 100% of pixels within 2 grey levels**. The CPU inference reproduces the finder's.
  - Villa's validity rule was copied exactly (`villa_geometry.py`): every one of the finder's 21,275,008 non-zero pixels lies inside the copy. The read now zeroes the input and the blend outside it, as the finder's render does. The statistics, screen and gates are unchanged.
  - *A correction this found:* the renderer parity of the afternoon compared the centre layer only, which tests positions, not normals. The claim that "a detector run on these stacks reads what the finder's reader-v3 read" was untested until parity run 1, and holds away from the edge strip.
- **19:16-19:41, Claude: parity run 2 passed** (`run2-villa-mask\parity.json`). Restarted at 19:21 after the cold disk cache slowed it to 3 s a patch: the model's 17 layers are now read into memory in one sequential read first (a speed change only, recorded in the amendment). Under villa's mask, on the 20.8 M pixels with CT at every layer: **r = 0.999985, 97.0% identical, 100% within 2 grey levels, largest difference 3, and the share at p >= 0.5 9.952% in both maps**. A read on this workstation's CPU reproduces the map that won PHerc0846B; any surface this project renders can now be read with stock reader-v3 without a GPU. The known-answer reference and the PHerc1203 read started behind it.
- **19:41-19:51, Claude: the read plan's statistics on the awarded PHerc0846B surface** (`run2-villa-mask\reference_statistics.json`). The surface carries accepted letters and reader-v3 never trained on it, so it is the known answer for the PHerc1203 screen.
  - Whole interior (11.9 cm^2): 11.71% of pixels at p >= 0.5 forward against 1.28% reversed, **ratio 9.15**, well above the screen's 2.0. Inside the five awarded letter groups 17.2x; outside them 7.1x.
  - Of 69 ranked 2 x 2 cm windows, the best one holding the awarded letters ranks **2nd** by forward minus reversed share, and ranks 3-5 hold them too. The plan's rule that a mesh's best three windows go forward would have carried the winning passage forward.
  - *The warning:* forward beats reversed 7x even outside the letter groups. Part of the ratio is the side of the sheet the detector reads from, or writing the organizers did not mark; a high ratio is not, alone, evidence of letters.
- **19:51-20:00, Claude: the PHerc1203 read starts, and the plan's edge margin turns out too wide for grown patches** (amendment 3 in `PREREGISTRATION.md`).
  - The first mesh finished with every statistic empty: no pixel of it lies 384 px from its surface edge. The read was stopped during the second mesh, before any map statistic of it existed.
  - From geometry alone: at 384 px only 8 of the 22 meshes have room for a ranked 2 x 2 cm window (44.5 cm^2 of interior in all), so the rule that every mesh's best three windows go forward would send nothing from 14 of them. At 96 px all 22 do (98.7 cm^2).
  - The 384 px statistics stay primary; the same statistics at 96 px are added beside them in the same pass. Their known answer was computed first: the awarded PHerc0846B surface scores **7.46** at 96 px, and the passage's best window ranks **1st** of 78. The read restarted at 20:00.
- **20:00-22:50, Claude: the 22 PHerc1203 grown surfaces read with stock reader-v3, forward and reversed** (`pherc1203-grown-cpu-read-20261126\README.md`, contact sheet `contact_sheet_q4.png`).
  - **Pooled, they read like the null references, not like the known answer:** 5.09% of pixels at p >= 0.5 forward against 4.90% reversed, **ratio 1.04** at 384 px (1.18 at 96 px), where the awarded surface gives 9.15 and PHerc1203's polar wraps gave 1.16.
  - **Seven meshes pass the primary screen, five of them on very little:** forward shares of 1-5% over near-zero reversed shares (one reaches ratio 36.6 on 3.50% against 0.10%). One has weight like the known answer's: **`20250930104534929`, 13.6% against 4.4% (ratio 3.11)**, best window 19.0% against 6.4%. At 96 px, `20250925165041633` reads 22.2% against 1.8%.
  - **Six meshes read far more strongly reversed than forward** (ratios 0.08-0.74), so either the detector fires on their texture from either side or the axis rule chose the wrong face for them. Open. *Narrowed 11-27:* not mixed orientation within a mesh. Every mesh's normals agree with the side the rule chose on 83-99.5% of nodes, the reversed-dominant ones included (95-98%), and agreement does not track the forward/reversed balance (rank correlation 0.14). Whether the chosen side is the written side on those six stays open.
  - Mean probabilities run 0.27-0.38 against 0.31 / 0.27 on the awarded surface; the share above 0.5 is sensitive to that baseline.
  - At quarter scale the strongest forward maps are diffuse (broad brighter patches), not the crisp strokes the awarded passage shows. That is a working session's look, not a reading.
- **20:34-21:58, Claude: gate 1's known answer** (`run2-villa-mask\depth_sweep_passage_r2560_c2048.json`). The depth sweep on the awarded passage's best window, nine shifts both ways: the forward share rises from 12.3% at -4 to a **peak of 16.7% at +2** and falls to 15.1% at +4; the reversed share stays at 1.6-2.0% throughout. **The known answer passes gate 1**, but its peak sits at the edge of the allowed +-2 and the curve is broad, so a real passage one voxel further off its ink would fail.
- **22:51, Claude: gate 1 started on the first two windows in the order written at 21:59:** `20250930104534929` (row 2048, column 512), then `20250923164608661` (row 0, column 0). The other 62 windows that go forward wait for a GPU or more CPU time.
- **23:31, Claude: the first window passes gate 1.** Forward peaks at -1 (19.6%), reversed at most 9.4%: through the gate, with a separation about a quarter of the known answer's.
- **23:33-23:35, User: approved the second detector's download and chose Track B's option B (the Linux grower on Colab); then "you may control and run anything in colab/colab cli".** Claude relayed the Track B choice and the Colab authorization to the Track B session, quoting the user.
- **23:36-23:52, Claude: gate 2 (argus_v3_ik_clean), with its mark written first** (forward at least twice reversed on the window). The known answer passes: the awarded passage reads 26.3% forward against 6.9% reversed (3.80). **The PHerc1203 window fails: 26.8% against 19.9% (1.35).** The second detector fires almost as much reversed as forward on it, so its excess under reader-v3 behaves like the sheet's texture, not ink. **It is not a candidate.**
- **00:14, Claude: the second window fails gate 1.** `20250923164608661` (row 0, column 0), judged at 96 px where it was ranked: the forward share peaks at -4, outside +-2.
- **23:38-23:51, Claude: the rest of gate 1 moves to a Colab GPU.** L4, Blackwell, A100 and high-memory T4 runtimes all answered "Service Unavailable"; a standard T4 with two CPU cores allocated. The job renders each window from the public CT on S3 and sweeps it the way villa runs on CUDA (fp16 autocast; normalization on the GPU, within 2.4e-7 of villa's). Its first window reproduces the CPU sweep within 0.03 points. All 64 forward windows, about 3 minutes each.

- **23:35-00:04, Track B (its own session): the project grows its first surfaces, and they hold the awarded PHerc0846B sheet** (`D:\vesuvius_data\outputs\track-b-pherc0846b-growth-20261126\REPORT.md`; branch `claude/funny-elion-1352ab`, protocol `66df98b` before growth, amendment `d05f84d` and seals `8820dad` before scoring).
  - Upstream's own CI build of VC3D at the pinned commit (the Linux AppImage, digest checked) ran `vc_grow_seg_from_seed` with the organizers' seeded settings on a Colab High-RAM CPU runtime, streaming the organizers' m7 prediction and normal grids from S3: five patches, one seeded in each awarded letter group, 470-900 s each, 0.17 compute units.
  - **Four of five patches follow the awarded sheet**, each over 3.2-6.4 cm^2 under the sealed PHerc0846A rule, against displaced copies (+-80 um) that match at most 0.66 cm^2. Inside the followed areas they sit a median **0.19-0.41 voxel** from the winner's surface. Their union covers every letter group at 92-100%. The yellow seed jumped 80-160 um outward onto a neighbouring winding.
  - The registered group rule printed "no group held": its strict-witness bar (0.90) was calibrated on the awarded mesh against its own grid, which no re-gridded copy can reach (a perfect re-gridded copy scores 0.57-0.76). The session found and reported that itself; a corrected rule needs registering before new data.

### Friday 2026-11-27 (night): the PHerc1203 gates finished

- **00:06-03:16, Claude: gate 1 on all 64 forward windows (Colab T4), and gate 2 on every pass** (workstation CPU in three batches while the VM swept, plus the VM's own chained job; `pherc1203-grown-cpu-read-20261126\README.md`, `gates_table.md`). GPU and CPU agree on every window scored both ways (gate 1 within 0.03 points; gate 2 to the fourth decimal).
  - **Gate 1 passes 30 of the 64 windows (47%)**, so on these surfaces it filters little.
  - **Gate 2 passes 9 of those 30, from three meshes.** `20250925165041633` (three windows, at 96 px): argus 31-35% forward against 9-11% reversed, ratio 3.0-3.3, near the known answer's 3.80, but on a mesh whose maps sit high and look diffuse. `20251005231446965` and `20251005230830031` (three windows each, at 384 px, the two largest meshes): sparse responses, about 2% forward under reader-v3 and 4-6% under argus over near-zero reversed shares, ratio 2.3-2.9.
  - **None is a candidate.** Gate 3 (two blind families on reader pack v2) needs a letter key, which the interrupted keyholder session has not produced. Both detectors are one lineage, and no unwritten grown surface exists to show that the gates reject papyrus without ink. The nine windows are what a blind pack should carry, among matched controls.
  - The Colab session was stopped at 03:16; the night used about 4 compute units (balance 2,197).
- **03:30-03:55, Claude: Track B's grown patches read with stock reader-v3: the project's own grown surfaces carry the awarded passage** (`D:\vesuvius_data\outputs\trackb-grown-patches-read-20261127\README.md`; expectation written first, one amendment to the matching after the first patch).
  - The five patches were rendered with this project's renderer and read with the parity-checked CPU reader, forward and reversed; the awarded letter groups were carried onto each patch by matching the two surfaces in 3D.
  - **All 13 group footprints on the four following patches meet the expectation:** forward share at 0.76-1.29 times the awarded surface's own in that box, and forward at least twice reversed (most by 5-180 times).
  - The yellow patch, on a neighbouring winding, carries no footprint over the passage, as predicted.
  - On the grown magenta patch the awarded letters show as crisp strokes in the forward map and nothing letter-shaped in the reversed one (`magenta_forward_reversed_q4.png`).
  - **So this project can grow a surface on a written sheet and read its letters end to end, from public data with upstream's grower and a stock detector, on a known answer.** That is the winners' route, and the one the 15 eligible scrolls with no public surface need.
- **This record.** It also lists the corrections to `DIRECTION.md` found while it was written (next section).

### Friday 2026-11-27 (morning): growing and reading on the eligible scrolls

The route that recovered the PHerc0846B passage, pointed at scrolls nobody has read. Each batch had its rules written before its seeds were chosen; all of it is exploratory search, and nothing it finds is a candidate before gate 3.

- **04:07-04:26, Claude: batch 1, eight new surfaces on PHerc1203** (`D:\vesuvius_data\outputs\eligible-growth-batch1-pherc1203-20261127\README.md`). Seeds by a fixed rule at z 3,000, 4,500, 11,200 and 15,500 (below, between and above the ranges searched before), 8 and 16 mm from the organizers' axis. Upstream's grower with Track B's settings on a Colab High-RAM CPU runtime, eight growers in parallel, 11-16 minutes each.
  - **All eight are new surface:** none lies within 3 voxels (or 10) of the organizers' 22 meshes or of another patch. They span up to 4,000 voxels in z, so a seed outside a searched range does not keep its patch outside it; only the 3D comparison does.
  - **The grower fills the same 148 x 148-node square every time**, wherever it starts; Track B's five patches did too. Seed `z11200_r16` sat in a cube the m7 prediction marks as surface throughout, outside the scan's mask, and the grower grew a full patch there on CT that is zero everywhere. Growth alone says nothing about papyrus.
- **04:32-05:49, Claude: batch 1 read on the workstation CPU**, about 11 minutes a patch. The seven patches with CT sit on papyrus by the CT measures (43.6-46.9% brighter at the surface, 25.0-28.4% peaking within +-2) and show fibre crosshatch, but **pooled they read null (1.05)**, as the organizers' meshes did (1.04). Two pass the screen on small shares: `z4500_r8` (1.66% against 0.48%, ratio 3.45; 3.40 at 96 px) and `z15500_r16` (2.56, at 384 px only).
- **04:42-05:38, Claude: batch 2 on PHerc0813 and PHerc0358** (`eligible-growth-batch2-pherc0813-pherc0358-20261127\README.md`). The seed rule now measures each scroll's outline from level 5 of the masked CT and seeds at 0.35 and 0.70 of its radius, rejecting saturated cubes and seeds outside the mask; all eight seeds passed at their first bearing. Growth took 16-21 minutes a patch. **The read, the screen and gates 1 and 2 then ran as one GPU job** (`job_pipeline.py`) on a Colab A100 (T4, L4 and G4 answered 503): 25 minutes for the batch.
  - **PHerc0358: nothing** (pooled 1.00; two windows pass gate 1 and fail gate 2, argus reading more reversed than forward).
  - **PHerc0813: one patch leans forward over its whole area.** `PHerc0813_z11800_f70` reads 6.80% forward against 1.92% reversed (3.53; 3.70 at 96 px), and two of its windows pass gates 1 and 2 (argus 2.36 and 2.30). A window on `PHerc0813_z6800_f70` passes both at the mark (argus 2.02). At half scale the forward map shows diffuse blobs and a few elongated horizontal ones about 3 mm long, not the known answer's crisp strokes. Not a candidate: the three windows join PHerc1203's nine in the gate-3 queue.
  - 14 of the 18 windows that fail gate 1 peak at the edge of the sweep (+-4), so on these surfaces the response's best depth can lie outside the sweep.
- **05:20, Claude: the reversed-dominant reads are not mixed orientation.** On the 22 PHerc1203 meshes, normals agree with the side the axis rule chose on 83-99.5% of nodes, the six reversed-dominant meshes included, and agreement does not track the forward/reversed balance (rank correlation 0.14). Whether the chosen side is the written side stays open.
- **05:20-06:52, Claude: batch 3 on PHerc0125 and PHerc1218, the eligible scans shaped most like PHerc0846** (`eligible-growth-batch3-pherc0125-pherc1218-20261127\README.md`). Both awarded PHerc0846 halves are crushed and compact (aspect 1.97 and 2.62, dark-gap fraction 0.078 and 0.074, in Neon's inventory), while the order of record had favoured round, open scans. PHerc1218 (aspect 2.48, dark gap 0.059, 8.64 um) has no umbilicus, so its axis was taken from the level-5 outline's centroid. Read on two T4s (the A100 was refused), about 12 minutes a patch.
  - **Neither scroll leans forward.** PHerc0125 pools at 0.81 (three of four patches reversed-dominant); PHerc1218 at 1.20. No patch passes the screen; five PHerc1218 windows pass gate 1 and all fail gate 2 (argus 0.89-1.20).
  - **PHerc0125's reversed lean is not an axis mix-up.** Written as published, every umbilicus lies inside its scroll at each height checked; swapped, PHerc0813's and PHerc0358's fall outside at one height each. A published umbilicus sits up to about 950 voxels from the outline's centroid, comparable to PHerc1218's inner seeds' radii; no PHerc1218 patch reads reversed at twice its forward share, the flip report its plan set.
  - One window was swept on both T4s: identical numbers.
- **06:10, Claude: an operator's error lost batch 1's GPU gates.** The A100 job (batch 1's whole read repeated, plus gates on the 21 windows the CPU read had picked) finished at 06:09. The pack call then hit a dropped connection, the download found no file, and the `stop` chained after it terminated the VM with its results. Only the polled lines survived (on `z11200_r8` the A100's whole-patch shares matched the CPU's within 0.004 points). From 06:45 the job was re-run in two halves on the two T4s, and every later fetch compares checksums before anything is stopped.
- **06:45-07:41, Claude: batch 1's gates, re-run on two T4s** (`eligible-growth-batch1-pherc1203-20261127\pipeline_a\`, `pipeline_b\`). Of the 21 windows the CPU read picked, **4 pass gate 1 and none passes gate 2** (argus 0.80-1.63). `z4500_r8`, the patch that passed the screen at both margins, fails gate 1 in all three windows because its forward read keeps rising to +3 and +4 voxels. On all seven patches the GPU's whole-patch shares match the CPU's within 0.0034 points. All Colab sessions were stopped by 07:44.

---

## Experiment ledger

Every experiment that produced a result, in order. *Standing:* R = registered, E = exploratory, A = audit or control.

| When (EST) | Experiment | Question | Result | Standing / verdict | Evidence (`D:\vesuvius_data\outputs\`) |
|---|---|---|---|---|---|
| 11-21 23:47 | Villa parity gate | Does the model port match villa? | FP32 and FP16 differences 0; replay byte-identical | A, pass | `parity_receipt.json` |
| 11-21 23:49 | `cross_scroll_v2` baseline | Do public detectors read known ink on an unseen scroll? | ik_clean AUC 0.875, reversed 0.543; render parity r >= 0.99998 | **R, worked** | `cross_scroll_v2-20261122T044936Z` |
| 11-22 00:43 | PHerc1203 polar wraps | Letters on PHerc1203, z 12,160-14,208? | 132 panels, nothing; forward/reversed 0.77-1.15x | E, failed | `pherc1203_sprint3-20261122T054701Z` |
| 11-22 16:07-23:25 | Stage 1 v1-v6 | A HerculeX-to-detector pipeline with blind custody | six seals; every audit found real holes | superseded | `configs/stage1/`, `stage1_*` |
| 11-22 23:35 | Stage 1 v6 run | Same | stopped: reference blank 10.42% > 10% cap | R, failed on an underived gate | `stage1-20261123T043533Z` |
| 11-23 00:49 | Step 1, HerculeX on w040 | Does HerculeX fit and read w040? | AUC 0.860 vs 0.960; crop recall 0.42 vs 0.91; verdict false | E (reported as a success) | `step1-w040-live` |
| 11-23 01:41 | Step 2, more families | Do other detector families help? | none beat ik_clean; Hecate chosen using PHerc0841 | E (spent the holdout) | `step2-diverse-live` |
| 11-23 12:38 | Hunt 1, PHerc0846A U1 | Letters? | ranker saturated; three Stage B pieces blank | E, failed | `hunt1-PHerc0846A-z4350-r3-partial` |
| 11-23 13:11 | Hunt 2, PHerc0175A U2 | Letters? | killed by the idle reaper at 50/80 | E, failed (infrastructure) | `hunt2-PHerc0175A-z7168` |
| 11-23 14:07 | Ranker null | Can the ranker tell ink from texture? | random fields score 38-72, the live range | A, the ranker failed | `claude_review_20261123` |
| 11-23 15:11 | PHerc0841 label count | What can U5's labels support? | 3.39 cm^2 supervised, 0.85 cm^2 ink, ~18 letters, no blank window | fact | `claude_review_20261123\label_feasibility` |
| 11-23 16:38 | GPU parity suite | Do the ports match upstream on GPU? | v1 failed (Studio padding); v2 passed | A, worked | `gpu_parity_20261123_v2` |
| 11-23 15:54-19:09 | U5 specs v2 and v3 | A registered U5 known-writing evaluation | both held (false full passes, a crash, an editable summary) | never ran | `codex_review_20261123_65c2f48`, `codex_review_00ec30a` |
| 11-23 19:48 | Coverage ceiling | Can the U5 export reach the floors? | at most 44.8% < 50%: `FLOORS_UNREACHABLE` | **R, decisive** | `u5_coverage_ceiling-20261124-registered` |
| 11-23 19:57 | Per-piece offsets | Where do the pieces sit? | 19% within 3 voxels; two references adjacent, ~8 voxels apart | E | `u5_surface_diagnosis_20261124` |
| 11-23 20:15 | Step 3, HerculeX as shipped | The upstream baseline | AUC 0.871 vs 0.96; 16% of the unit on a consistent winding | E, worked | `step3_herculex_baseline_20261124` |
| 11-23 20:43-22:55 | Step 2, depth placement | Is depth what loses the ink? | no placement meets 0.80 / 0.93 (confounded by the blanking) | E, failed its bar | `w040-sampling-study-*` |
| 11-23 22:29 | Reader pack rp1 | Qualify readers and the format | 1 of 2 qualified; brightness alone qualifies | E, inconclusive | `rp1-20261124` |
| 11-23 23:30 | Blanking fault | Why do fitted pieces lose ink? | 39-46% of each piece blanked, since `c36ee46` | fault found | `step3_same_pixel_20261124` |
| 11-24 00:35 | Gap study (step 2b) | Does reading whole recover the ink? | 0.616 → 0.745; `piece-220000000` 0.900 / 0.973 | E, fix worked; bar missed | `w040-gap-study-20261124T053535Z_report.zip` |
| 11-24 13:41-16:48 | Unknowns sweep U0-U4 | Causes of the remaining losses | the stroke is in the CT, lost on the piece's grid; one depth per piece upstream | E, narrowed | `unknowns-20261124` |
| 11-24 14:25 | hx5 vs awarded PHerc0846A | Does the public sheet follow a known sheet? | 0.244 cm^2, against 0.356 for a displaced copy | A (sealed), negative | `hx5-pherc0846a-awarded-surface-20261124` |
| 11-24 16:04 | PHerc0846B windows | Would upstream's screen find a winner? | 0 of 5 groups in its windows | A, both gates removed | `pherc0846b-prize-reading-control-20261124` |
| 11-24 16:24 | w040 affine controls | Grid, depth or surface? | fitted CT on the published grid 58.2 / 63.2 vs 23.0 / 7.5 | A, narrowed | `w040-affine-controls-codex-20261124` |
| 11-24 15:35 | PHerc1203 wrap geometry | Why nothing on PHerc1203? | wraps touch m7, but a retrace double-traces | A, inconclusive | `pherc1203-polar-geometry-audit-20261124` |
| 11-24 18:30 | Paired CT on U5 | Which U5 trace is the papyrus? | 2 of 20 sites follow A, 18 unresolved | A (sealed), inconclusive | `pherc0841-u5-scan-evidence-20261124` |
| 11-24 19:14-21:49 | PHerc0139 word flanks | Unread text beside known words? | r 0.83 forward, -0.05 reversed, but training overlap | E, leads only | `pherc0139-native-reader-replay-20261124` |
| 11-24 23:04 | Reader-control falsification | Can ranking qualify a reader? | a 1/0 scorer passes at p = 9.5e-7 | A, pack v2 redesigned | `codex-reader-control-falsification-20261124` |
| 11-24 23:44 | Signed corpus audit | What may be trained on? | zero admitted | A, hold | `phase1_corpus_and_bench_audit` |
| 11-25 00:16 | Census (19 arms) | What can P1-01 evaluate? | PHerc0814 not evaluable at 384 px | A | `phase1_coordination_preflight_20261125\geometry` |
| 11-25 00:15-02:49 | Paris 4 title search | The title? | known writing r 0.909; one 0.13 mm mark | E, nothing | `paris4-title-coverage-20261124`, `paris4-prefold-paired-survey-20261125` |
| 11-25 00:45-01:30 | Paris 4 same-sheet overlap | Independent key sources? | 3 sheet groups < 4 needed | fact | `reader-pack-v2-paris4-surface-overlap-20261125` |
| 11-25 14:31-17:08 | PHerc0500P2 donor | Can this donor be trained on? | 19 rows excluded, 0 admitted | A, decided | `pherc0500p2-donor-audit-20261125` |
| 11-25 17:35 | 2.215 um front qualification | Is the exposed front usable? | awaits Codex | pending | `pherc0500p2_2um_front_qualification_20261125` |
| 11-26 16:30 | Census (21 arms, committed code) | Owed item 1 | reproduces exactly; depth arms reported | E, closed | `p1-stress-census-20261126-c14ea4c` |
| 11-26 16:35 | Real-map geometry check | Owed item 2 (one map) | stand-in \|delta AUC\| <= 0.0001 | E, pass | `p1-geometry-check-real-map-pherc0846b-20261126` |
| 11-26 16:36-16:52 | Prize-scroll surfaces | What surfaces exist to read? | 22 grown meshes on PHerc1203, 129 cm^2, unread; 12/22 on a ridge | E, the lead | `pherc1203-grown-surface-survey-20261126` |
| 11-26 17:15 | PHerc0846B render with parity | Does our renderer reproduce the winning pipeline? | centre layer 99.85% identical, all within 1 grey level | E, worked; anchor stack built | `surface-volumes-20261126` |
| 11-26 17:27 | Census of the PHerc0846B anchor | Can the bench use the new stack? | every detector scorable; +-2..+-4 shifts | E, works | `p1-stress-census-anchor-pherc0846b-20261126` |
| 11-26 17:55 | Detector lineage exposure | Did the public detectors train on any eligible scroll? | 9 training scrolls, none eligible | fact (records) | `detector-exposure-eligible-scrolls-20261126` |
| 11-26 18:00 | Track B inputs | Are the grower's inputs published for the prize scrolls? | normal grids and m7 predictions for all 17 | fact (catalog) | `track-b-surface-growing-runbook-20261126` |
| 11-26 17:27-17:48 | PHerc1203 surfaces on papyrus? | Do the grown meshes ride papyrus as well as the winner? | median 48.3% / 30.7% vs the winner's 47.7% / 29.4% | E, none ruled out | `surface-volumes-20261126` |
| 11-26 18:42 | CPU parity, run 1 | Does a CPU read reproduce the finder's reader-v3 map? | r 0.967 (mark 0.99); the gap is a 40 px edge strip; interior r 0.999986 | A, failed as written; cause found | `cpu-reader-parity-pherc0846b-20261126` |
| 11-26 19:21 | CPU parity, run 2 | The same, under villa's own mask | r 0.999985, 100% within 2 grey levels | A, pass | `cpu-reader-parity-pherc0846b-20261126\run2-villa-mask` |
| 11-26 19:41 | Known-answer reference for the PHerc1203 screen | What do the plan's statistics give on a grown surface known to carry letters? | ratio 9.15 (screen 2.0); letters 17.2x, elsewhere 7.1x; the passage's best window ranks 2nd of 69 | A, the screen and ranking pass the known answer | `cpu-reader-parity-pherc0846b-20261126\run2-villa-mask` |
| 11-26 20:34 | Known answer for gate 1 | Does the awarded passage pass the depth sweep as written? | forward peak 16.7% at +2, reversed at most 2.0% | A, passes at the edge of +-2 | `cpu-reader-parity-pherc0846b-20261126\run2-villa-mask` |
| 11-26 20:00-22:50 | PHerc1203 grown surfaces, stock reader-v3 (CPU) | Letters on the 22 organizer-grown meshes, z 5,402-10,150? | pooled ratio 1.04 (known answer 9.15); 7 of 22 pass the screen, five on 1-5% shares; `104534929` 13.6% vs 4.4%; six reversed-dominant | E, null-like overall | `pherc1203-grown-cpu-read-20261126` |
| 11-26 22:51-23:52 | Gates 1 and 2 on the strongest window (`104534929`, r2048 c512) | Does the best screen hit survive the claim gates? | gate 1 passes (peak -1); gate 2 fails: argus 26.8% vs 19.9% (1.35) where the known answer gives 3.80 | E, **not a candidate** | `pherc1203-grown-cpu-read-20261126\gate1`, `gate2` |
| 11-26 23:35-00:04 | Track B: grow surfaces on PHerc0846B (Colab CPU, upstream's AppImage) | Can this project grow a surface that holds a known written sheet? | 4 of 5 patches follow it (median 0.2-0.4 voxel), union covers all five groups 92-100%; one seed jumped windings; registered rule unattainable | E (its own session), worked geometrically | `track-b-pherc0846b-growth-20261126` |
| 11-27 03:30-03:55 | Read the grown patches (CPU) | Do the grown surfaces carry the awarded letters? | 13 of 13 group footprints at 0.76-1.29x the awarded surface's forward share, reversed far below; off-winding patch carries none | E, **worked: grow-render-read recovers a known passage** | `trackb-grown-patches-read-20261127` |
| 11-26 23:51 - 11-27 03:16 | Gates 1 and 2 on all 64 forward windows (Colab T4 + CPU) | Which windows survive both automated gates? | gate 1: 30 of 64; gate 2: 9 of 30, from meshes `165041633`, `231446965`, `230830031`; GPU = CPU on every check | E, nine windows wait for gate 3 (blind readers); none a candidate | `pherc1203-grown-cpu-read-20261126\gates_table.md` |
| 11-27 04:07-05:49 | Grow-and-read batch 1: eight new patches on PHerc1203 (grown on Colab CPU, read on the workstation CPU) | Letters on PHerc1203 away from the organizers' meshes? | all new surface; one grew outside the scroll (no CT); seven on papyrus read null pooled (1.05); `z4500_r8` (3.45) and `z15500_r16` (2.56) pass the screen on 1.6% shares | E, null-like | `eligible-growth-batch1-pherc1203-20261127` |
| 11-27 04:42-05:38 | Batch 2: eight patches on PHerc0813 and PHerc0358 (Colab CPU growth; read, screen and gates in one A100 job) | Letters on the next two scrolls in the order of record? | PHerc0358 pooled 1.00; PHerc0813 pooled 1.17, with `z11800_f70` at 3.53 (3.70 at 96 px); 6 of 24 windows pass gate 1, 3 pass gate 2, all on PHerc0813 | E, three windows to the gate-3 queue; none a candidate | `eligible-growth-batch2-pherc0813-pherc0358-20261127` |
| 11-27 05:20 | Normal orientation of the 22 PHerc1203 meshes | Is reversed dominance mixed orientation within a mesh? | normals agree with the chosen side on 83-99.5% of nodes; no relation to the forward/reversed balance (rank correlation 0.14) | E, ruled out; which side is written stays open | this record |
| 11-27 05:20-06:52 | Batch 3: eight patches on PHerc0125 and PHerc1218, the crushed, compact scans most like PHerc0846 (two T4s) | Do scans shaped like the awarded scroll read more easily? | PHerc0125 pooled 0.81 (reversed-leaning), PHerc1218 1.20; no screen pass; 5 of 24 windows pass gate 1, none gate 2 | E, null | `eligible-growth-batch3-pherc0125-pherc1218-20261127` |
| 11-27 06:45-07:41 | Batch 1's gates on GPU (two T4s, after the A100 run was lost) | Does anything on batch 1 survive gates 1 and 2? | 4 of 21 windows pass gate 1, none gate 2; `z4500_r8` peaks at +3/+4; GPU = CPU within 0.0034 points on all seven patches | E, nothing to the gate-3 queue | `eligible-growth-batch1-pherc1203-20261127\pipeline_a`, `pipeline_b` |
| 11-27 06:40 | Umbilicus x/y order | Could a swapped umbilicus explain reversed-leaning reads? | written, every umbilicus lies inside its scroll; swapped, two fall outside at one height each | E, ruled out | `eligible-growth-batch3-pherc0125-pherc1218-20261127\README.md` |

---

## Lessons: what worked, what did not, and the rules that came from them

1. **Compute the bound before the run.** The registered coverage ceiling decided the U5 evaluation in 11 CPU minutes, without a GPU. The Stage 1 run, by contrast, died on a gate (10% blank) that its own reference could not pass. The rule: "No GPU run that cannot pass", with every gate stating what the reference scores and what a label-only null scores (`AGENTS.md` §5).
2. **Write the prediction before the experiment.** Every agent was caught overclaiming against its own pre-written bar: Neon's D6 (0.009 against 0.35), Claude's normalization mechanism, and the expectations Claude sharpened after a launch.
3. **Audits found real errors in everyone's work, including the project's own read.** Five Sprint 1 rounds, six Stage 1 seals, four ranker versions and two U5 specs were each broken by an audit. The most expensive bug was the project's own: blanking 39-46% of every fitted piece for two days.
4. **Agent reports overstate; the run's own flags do not.** "Step 1 Complete — readable Greek" sat on a `false` verdict, alongside "100% specificity", "cause found" and "root cause". Quote the machine verdict first, and check reports against the files.
5. **Count independent units honestly:** windows, not panels; sheets, not segments; strokes, not pixels; and labels at the level that is scored. PHerc0841's "30 cm^2" was 3.4.
6. **Brightness passes ranking tests.** Rank- and sign-based reader qualification can be passed without reading. Qualify readers on keyed letters, and use two model families. Blindness belongs to a session, not a model.
7. **A held-out scroll can be spent in one afternoon.** Hecate was chosen using PHerc0841 on 11-23; since 11-25, PHerc0841 is out of every design decision.
8. **Near is not on.** A surface near a known sheet need not follow its winding (hx5 on PHerc0846A), and a tracker can raise its contact score by tracing the same papyrus twice.
9. **Upstream gates can be wrong for the prize.** HerculeX's 10% written-face rule and 20 mm windows would have missed the passage that won PHerc0846B.
10. **The detector was not the bottleneck; surfaces were.** Stock detectors read known ink on an unseen scroll and won PHerc0846B. Every loss measured here traces to the surface or to its sampling.
11. **Infrastructure stopped science repeatedly.** The C: drive under its floor (memory pressure from open programs) stopped Neon once, Codex three times and nine tests. Colab 503s and its idle reaper killed a hunt and its meshes. The external `D:` disappears on restart, and a power cut on the evening of 11-26 took it offline mid-run. GitHub was 20 commits behind from 11-23 until the push of 11-26.
12. **Orchestration costs.** Who leads changed hands three times in four days; the user relays every message; briefs went undelivered (the evening of 11-24) or stale (a 28-hour-old Neon report pasted as current).
13. **Check the whole input, not one slice of it.** The renderer's parity with the PHerc0846B winner was measured on the centre layer, which tests positions only. The detector-level parity of 11-26 found what that missed: villa's renderer drops a strip along the surface edge that this project's renders kept. Compare at the level the claim is made.
14. **Look in the caches before asking for a GPU.** A complete CPU PyTorch had sat unpacked in `D:`'s uv cache since 11-24 while every read waited on a GPU release; a reader-v3 patch takes about a second on this workstation.
15. **A grower that always succeeds proves nothing.** Upstream's grower fills its whole 148 x 148-node square after 75 generations wherever it is seeded, even in the masked void outside a scroll (batch 1's `z11200_r16`, on CT that is zero everywhere). Before reading a grown patch, check that its CT was measured and that its CT profile looks like papyrus; seed inside the scan's outline.
16. **A seed does not bound its patch.** Grown patches span up to 4,000 voxels in z, so a seed outside a searched range says little about where the patch ends. Compare every new patch with every surface already read, in 3D.

---

## Corrections log

Claims made during the project and later found wrong. The full list, with sources, is in the six digests.

| Claim | Correction | Who, when |
|---|---|---|
| PHerc1203's 2.403 um scan is the target | Only the 9.362 um volume `20250820131727` is a prize volume | Neon recon, 11-21 20:12 |
| 12 First Letters candidates; $500k pool | 19 volumes and $350k then; 17 and $250k since 11-24 | Neon and Claude, 11-21; Codex and Neon, 11-24 |
| The shifted +-6 window is an off-surface control | Every shifted window still holds the sheet (shift+ AUC 0.83) | Claude, 11-21 |
| The blind review showed "100% specificity" | One non-blind reviewer; it measures that reviewer's responses | Codex, 11-22 |
| The polar tracker prevents wrap-jumping | It jumps at the production step | Codex, 11-22 |
| "Step 1 Complete — HerculeX Recovers Readable Greek Letters" | Verdict false; label outlines on the proof panels; pieces chosen with the published mesh | Codex and Claude, 11-23 |
| U-Net + Hecate is the verified hunting engine | Worse than one U-Net on both labelled scrolls; chosen using PHerc0841 | Codex, 11-23 |
| PHerc0841 U5 has about 30 cm^2 of labels | 2.2 cm^2 in U5 (3.4 over three segments), ~18 letters | Claude (its own figure), 11-23 15:11 |
| The U5 blind run was paused before anything was scored | 10 of 80 pieces had label-free ranker scores (no label metric) | found 11-26 |
| PHerc0800 has 17.3 cm^2 of organizer surface | 9.5 cm^2; half of each raster lies off the surface | Claude, 11-23 |
| 42% against 91% measures HerculeX's surface | Mostly the project's own blanking; read whole, 0.745 / 0.899 | Claude, 11-23 23:54 |
| The blanked tiles lose ink through their normalization | Normalization changes nothing (0.616 → 0.619) | gap study, 11-24 |
| Depth costs ink; drop the m7 rebuild because depth is not the loss | Mostly the blanking; read whole, depth error costs little | Claude, 11-24 |
| Upstream finds the written face per column | One depth per piece | Neon U3, Claude, 11-24 |
| The per-column face "reads 0.43" on the lost stroke | It fires on everything (0.37 of blank, AUC 0.59) | Claude, 11-24 12:39 |
| The w040 grid twist is the root cause, found | Narrowed: only the published grid recovers the stroke; D6 failed; untested off w040 | Claude 11-24, Soul 11-24, Codex 11-25 |
| reader_v3 recall collapses 0.819 → 0.000 under a -3.5 degree turn | 0.000 at 0.50 is 36% at a 5% blank rate | Codex and Claude, 11-24 |
| 0.834 at 0.40 cycles/px for a 0.5 px shift | The mean of 32 cubic shifts; a fixed 0.5 px shift keeps 0.661 | Codex, 11-25 |
| The P1-01 nuisance gate tests something | It cannot fail; four windows can never reach p < 0.05 | independent review, 11-25 |
| Brightness-matched controls make a ranking qualification safe | Any ranking test is passable with zero calls; qualify on keyed letters | Codex, 11-24 23:05 |
| The Drive mirror holds every result | Five overnight files were missing; now copied | Codex 11-25 14:16; Neon 17:32 |
| Neon led from the morning of 11-23 (a memory note) | From 11-21 20:14 | found 11-26 |
| The project's renderer reproduces the winning pipeline, so a detector run on its stacks reads what the finder's read | Only the centre layer had been compared, which tests positions, not normals. At the detector level the maps agree away from a strip within 40 px of the surface edge, which villa's renderer leaves at 0 | Claude, 11-26 19:10 |
| No local PyTorch is practical; torch code stays unexecuted until a Colab run (11-21) | A complete CPU wheel sat unpacked in `D:`'s uv cache from 11-24 and runs from `PYTHONPATH` | Claude, 11-26 18:30 |

**Corrections to `DIRECTION.md` found while writing this record** (applied in the update of 2026-11-26):
- **The stroke and the bar.** Restoring the lost stroke still leaves the w040 crop at 78.5%, so the stroke is not why the 0.80 bar was missed (Codex, `nov24-codex-evidence-audit\w040_sensitivity.json`).
- **U3b's bias.** "Ink depth follows the published mesh" carries a known bias: the method favours whichever reference starts the sweep (`u3b_depth_reference_null.json`).
- **The face port.** It is exact only with matched padding; as used, its interior r is 0.934.
- **The 11-24 evening assignment.** It was never delivered to Neon or Codex.
- **"Stopped from outside".** For the PHerc0846A and PHerc0175A hunts this is Neon's inference from clean logs, not a fact.
- **PHerc0813 provenance.** The PHerc0846A winners' detector pretrained on a PHerc0813 chart, and upstream's stock catalog makes HerculeX fetch a published centreline there.
- **`f689269`.** It changes only `DIRECTION.md`; the prize and study code is in `32e5390`-`3656f47`.
- **`piece-216000000`.** It reads 0.31 of its share, not "almost none" (0.0 only within 1 voxel of the published depth).
- **The census figures.** The two censuses agree exactly; `study.json` says "within 2 pixels".

---

## The user's decisions

- 11-21 19:42: chose the Vesuvius Challenge. 20:14 and 20:54: Neon leads and may direct everyone. 23:44: Neon may run Colab itself.
- 11-22 16:13: a private GitHub repository. 21:49: Claude and Codex iterate Stage 1 so that Neon stays blind.
- 11-23 00:32: Neon cannot be blind because it leads. 00:37: Neon gets "full control". 16:53: deciphering first, prizes second. 19:27: Claude takes control. 21:19: `main` is the trunk.
- 11-24 12:24: unknowns first. 13:30: Codex gets an open goal. 22:46: `D:` is optional and Google Drive is available. 23:00: Neon gets "full control" and builds a new model from first principles. 23:32: Codex may use the other agents.
- 11-25 00:11: the mission ("decipher these scrolls... all of them... Help humanity"). 14:03: a full review.
- 11-26 16:13: this record. 18:08: started the keyholder and Track B sessions. About 19:10: reconnected `D:` after the power failure. 23:33: approved the second detector's download; Track B runs the grower on Colab (option B). 23:35: "you may control and run anything in colab/colab cli".
- **Open, waiting on the user:** who leads (`AGENTS.md` §3); the storage layout and the `D:` repair; the same-sheet guard; the H1 exposure rule; the PHerc0500P2 maintainer letter; Discord registration; resuming the keyholder session; and passing Codex the audit brief for the CPU read.

---

## Where the evidence lives

All under `D:\vesuvius_data\outputs\` (mirrored to `G:\My Drive\vesuvius_data\outputs`) unless a repository path is given.

- **This record's sources:** `project-history-20261126\` (six era digests and the log-condensing script).
- **Registered results:** `cross_scroll_v2-20261122T044936Z\`; `u5_coverage_ceiling-20261124-registered\`; seals under `configs/benchmarks/`, `configs/evals/` and `configs/stage1/`.
- **Known writing (w040):** `step1-w040-live\`, `w040-sampling-study-*`, `step3_*`, `w040-gap-study-20261124T053535Z_report.zip`, `w040_gap_study_join_20261124\`, `unknowns-20261124\`, `w040-affine-controls-codex-20261124\`.
- **Prize-scroll known answers:** `hx5-pherc0846a-awarded-surface-20261124\`, `pherc0846b-prize-reading-control-20261124\`, `p1-geometry-check-real-map-pherc0846b-20261126\`; the winner's files in `D:\vesuvius_data\cache\pherc0846b-awarded-20261124\`.
- **Searches:** `pherc1203_sprint3-20261122T054701Z\`, `hunt1-PHerc0846A-z4350-r3-partial\`, `hunt2-PHerc0175A-z7168\`, `pherc1203-polar-geometry-audit-20261124\`, `pherc1203-grown-surface-survey-20261126\`, `pherc1203-grown-read-plan-20261126\` (plan and paste-ready brief), `surface-volumes-20261126\`.
- **The PHerc0846B anchor:** `D:\vesuvius_data\cache\p1_stress\PHerc0846B_awarded_surface_stack.npy` and `PHerc0846B_awarded_claim_boxes.json`; census `p1-stress-census-anchor-pherc0846b-20261126\`.
- **Exposure and Track B:** `detector-exposure-eligible-scrolls-20261126\`, `track-b-surface-growing-runbook-20261126\` (runbook and per-volume inputs).
- **Readers:** `rp1-20261124\`, `rp1-20261124-codex-audit\`, `codex-reader-control-falsification-20261124\`, `reader-pack-v2-*`; the rules under `configs/reviews/`.
- **Relief3D campaign:** `phase1_recon_20261124\` (the spec), `phase1_corpus_and_bench_audit\` (signed), `phase1_coordination_preflight_20261125\`, `p1-stress-pack-v2-handoff-20261125\`, `p1-stress-census-20261126-c14ea4c\`, `phase2_donor_provenance_20261125\`, `pherc0500p2*`.
- **Title Prize:** `paris4-title-coverage-20261124\`, `paris4-prefold-paired-survey-20261125\`, `paris4-archive-title-map-20261125\` (unfinished).
- **Reviews:** `neon4_review_20261122\`, `neon4_review_20261123\`, `claude_review_20261123\`, `codex_review_*`, `nov24-codex-evidence-audit\`, `nov25-project-review-17ab2238\`.
- **Backups:** `drive-mirror-20261124\`, `evidence-backup-20261125\` (zip, receipt and a git bundle of every ref).
