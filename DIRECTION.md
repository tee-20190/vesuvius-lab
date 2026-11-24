# DIRECTION.md — Vesuvius Challenge North Star

**Project:** `vesuvius-lab`  
**Started:** `2026-11-21`  
**Repo:** `C:\dev\projects\active\vesuvius` | **Data Root:** `D:\vesuvius_data`

---

## North Star

**Uncover real, papyrologist-verified ancient Greek/Latin text inside unopened 79 AD Herculaneum scrolls — and solve the cross-scroll generalization & automated 3D unwrapping bottlenecks at prize-winning open-source quality.**

This project intentionally levels up beyond 2D terrestrial LiDAR detection (`DISCOVERYBREAKTHROUGH`) into **3D volumetric synchrotron micro-CT unwrapping and micro-topography ("crackle") ink detection** — running cloud-first on AWS Open Data OME-Zarr (`s3://vesuvius-challenge-open-data`) and Google Colab Pro+ GPUs (**NVIDIA L4 24 GB** for daily validation/hunting and **Blackwell 95 GB** when allocated), with zero local `C:` disk sprawl.

---

## Active 2026–2027 Prize Tracks (`scrollprize.org`)

1. **Track 1 — First Letters Prizes (`$50,000` per scroll; `$350,000` remaining across up to 7 scrolls):**
   - **Target:** First team to programmatically uncover **>= 10 legible letters within a single 4 cm^2 area** of an eligible unread scroll, open-sourcing code, data, weights, and results.
   - **Eligible scroll volumes (19) — exact `(sample_id, volume_id)` list from `scrollprize.org/prizes`, verified `2026-11-21`. Each scroll is eligible through this one volume only. Source of truth in code: `FIRST_LETTERS_ELIGIBLE_VOLUMES` in `src/vesuvius_lab/catalog.py`; check any pair with `uv run vesuvius-lab prize-check <sample> <volume> --track first_letters`.**

     | Scroll | Volume | Pixel size / energy | Also Grand Prize |
     |---|---|---|---|
     | `PHerc0125` | `20250821151825` | `9.362 um` / `113 keV` | yes |
     | `PHerc0175A` | `20250521115057` | `8.640 um` / `116 keV` | no |
     | `PHerc0175B` | `20250521125822` | `8.640 um` / `116 keV` | no |
     | `PHerc0191` | `20250821151635` | `9.362 um` / `113 keV` | yes |
     | `PHerc0257` | `20250821151750` | `9.362 um` / `113 keV` | yes |
     | `PHerc0268` | `20251110183117` | `8.640 um` / `116 keV` | yes |
     | `PHerc0358` | `20250821151737` | `9.362 um` / `113 keV` | yes |
     | `PHerc0483A` | `20250521140913` | `8.640 um` / `116 keV` | no |
     | `PHerc0483B` | `20251124083638` | `8.640 um` / `116 keV` | no |
     | `PHerc0490A` | `20250521151210` | `8.640 um` / `116 keV` | no |
     | `PHerc0490B` | `20250521151215` | `8.640 um` / `116 keV` | no |
     | `PHerc0800` | `20250521135224` | `8.640 um` / `116 keV` | yes |
     | `PHerc0813` | `20250821151723` | `9.362 um` / `113 keV` | yes |
     | `PHerc0826` | `20250821151701` | `9.362 um` / `113 keV` | yes |
     | `PHerc0846A` | `20250728152254` | `9.362 um` / `113 keV` | no |
     | `PHerc0846B` | `20250804142305` | `9.362 um` / `113 keV` | no |
     | `PHerc1203` | `20250820131727` | `9.362 um` / `113 keV` | yes |
     | `PHerc1218` | `20250521120456` | `8.640 um` / `116 keV` | yes |
     | `PHerc1545` | `20250821151648` | `9.362 um` / `113 keV` | yes |

     Only `PHerc0800` has public segments (`6`); the other 18 have none yet. All 19 have a precomputed `surface-prediction-zarr`.
   - **`PHerc1203` target volume is `20250820131727` (`9.362 um`), not the 2.4 um rescan.** `PHerc1203` `20260319130212` and `PHerc0846A` `20260319102732` (both `2.403 um`, `77 keV`) are on AWS Open Data but are **not prize volumes**; `validate_prize_volume` rejects them. Grand Prize rule: "Data derived from higher resolution scans of the submitted scroll volume cannot be used."
   - **Not First Letters targets:** `PHerc1447` and `PHerc0211` are Grand Prize only. First Letters have already been found on `PHerc0211`, `PHerc0306B` and `PHerc0343`; they serve as blind-reproduction anchors in `configs/benchmarks/cross_scroll_v1` (`CLAIMED_RECENT_FIRST_LETTERS`).
   - **Submission rule to design for:** "Ink model outputs of this region should not overlap with any training data used."
   - **Why This Matches Our Exact Superpower:** Ink on carbonized papyrus has near-zero X-ray density contrast and appears primarily via **micro-topography surface relief ("crackle")**. Models trained on Scroll 4 (`PHerc1667`) struggle to generalize to new scrolls — the exact cross-domain micro-relief generalization problem we already solved in LiDAR, elevated to 3D.

2. **Track 2 — Monthly Open-Source Progress Prizes (`$20,000` guaranteed every month):**
   - **Target:** Ship clean, reproducible open-source tooling, automated surface-tracing improvements, or generalist cross-scroll ink-detection benchmarks/weights integrated with `ScrollPrize/villa` (`vesuvius` + `VC3D`).
   - **Role:** Fastest concrete external feedback loop + non-dilutive monthly cash milestone while pushing toward First Letters and Grand Prize.

3. **Track 3 — Title Prize (`$50,000` on `PHerc. Paris. 4` / Scroll 1):**
   - **Target:** Uncover and verify the work's title / end-title (*subscriptio*) inside `PHerc. Paris. 4`, 100% programmatically from synchrotron micro-CT data with open-source code and reproducible provenance.

4. **Track 4 — 2027 Grand Prize (`$1,000,000` total: `$800k / $100k / $50k / $50k`; Deadline `2027-06-25`):**
   - **Target:** Fully digitally unroll and read a complete eligible scroll with **`<= 8 hours` of human input**, **`>= 70%` letter-by-letter legibility** per counted column, 100% programmatic from CT data, permissive open-source release.
   - **Eligible scroll volumes (13), verified `2026-11-21` (`GRAND_PRIZE_ELIGIBLE_VOLUMES`):** the 11 scrolls marked "yes" above through the same volumes, plus `PHerc0211` `20250821151803` (`9.362 um` / `113 keV`) and `PHerc1447` `20250521151220` (`8.640 um` / `116 keV`).
   - **No higher-resolution data:** nothing derived from a higher-resolution scan of the submitted scroll may be used, so the `2.403 um` `PHerc1203` volume is off-limits for a `PHerc1203` Grand Prize entry.

---

## Status and plan of record (`2026-11-24`)

Direction: Claude Code, by the user's instruction of `2026-11-23`. This section is the plan every model works from. It replaces the execution phases that stood here; what they completed is listed under History.

### What is established

| Question | Result | Standing |
|---|---|---|
| Do published detectors work on an unseen scroll when the surface is good? | `PHerc0841`, three published segments: `argus_v3_ik_clean` AUC `0.875` forward, `0.543` with depth reversed. | Registered (`cross_scroll_v2`, `2026-11-22`). Rests on `3.4 cm^2` of labels, about 18 letters. |
| Does a HerculeX surface carry the same ink on known writing? | `PHerc0139 w040`: `42%` of labelled ink recovered, against `91%` on the published mesh; AUC `0.86` against `0.96` on the same pixels. | Exploratory (`step1-w040-live`). The pieces were chosen with the published mesh. |
| Can the HerculeX `PHerc0841 U5` export reach the coverage floors of the U5 evaluation? | No. At most `44.8%` of the published sheet is covered within the frozen 8-voxel tolerance (`47.9%` with the metric's rounding holes closed); the floor is `50%`. Labelled areas: `69.8%` pooled, `59-86%` per named patch. | Registered CPU ceiling `u5_coverage_ceiling-20261124-registered`; rule sealed at `0eb31c3` before any output existed. |
| Is there legible text on an unread scroll? | No. `PHerc1203`: 132 blind panels, none read as text. The `PHerc0846A` and `PHerc0175A` hunts stopped partway and were never read blind. | Exploratory. |

### What the ceiling run showed

Outputs: `D:\vesuvius_data\outputs\u5_coverage_ceiling-20261124-registered\` (registered) and `D:\vesuvius_data\outputs\u5_surface_diagnosis_20261124\` (exploratory).

- **Verdict `FLOORS_UNREACHABLE`.** By the pre-registered rule the U5 evaluation's outcome on this export is `SURFACE_BOTTLENECK` without a GPU run. `configs/evals/pherc0841_u5_v3` stays in history, on hold.
- **The fitted surface is close to the published one on a minority of the sheet.** Share of published-sheet grid nodes with any fitted surface within 3 / 5 / 8 / 16 voxels: `28% / 44% / 62% / 82%` (labelled nodes: `48% / 69% / 84% / 94%`). 99 of the 3,374 exported pieces contribute, and ten of them carry half the matched area.
- **Two of the three published segments are adjacent layers about 8 voxels apart.** For `...213127` and `...214732`, `52%` of one lies within 8 voxels of the other and `12.5%` within 3. An 8-voxel tolerance cannot say which of the two sheets a fitted piece is on, so every figure at 8 voxels or more mixes them. This is a fault in the design of the U5 evaluation, not a bug in its code.
- **Even the best-matching pieces leave the published sheet.** Seen from the pieces (exploratory), the closest one (`piece-0212`) is within 3 voxels of a published sheet over `56%` of its area and up to 7 voxels away elsewhere; the largest contributor (`piece-26000000`) manages `26%`. HerculeX's locked nodes are no closer than its interpolated ones (`19%` within 3 voxels either way). The surfaces are locally parallel (median `|cos| = 0.99`) and layers here are about 8 voxels apart, so where the two part, one of them is on a neighbouring layer or on the other face of the sheet. Geometry cannot say which: the published segments are themselves automatic traces, and nobody has measured how far they lie from the papyrus.
- **The evaluator undercounts coverage by about 3 points** because it rounds each piece pixel onto one reference pixel (`44.8%` against `47.9%`). It did not change the verdict. Any successor must count without the holes.

### What else changed the plan

- **We use HerculeX for meshes only.** The pinned checkout (`adambetka2/HerculeX@9f59e96`) also ships per-column written-face detection (`sampling/fibre_faces.py`), a route that rebuilds candidate spots on the organizers' m7 surface prediction and reads them from -15 to +15 layers with several readers (`spots/`), and a bench that scores fits against published meshes, with `PHerc0841` and `PHerc1447` as its own holdouts (`calibration/bench/`). This project calls detection, the level fit and the `readable_mesh` export, then places the layer stack with its own code: the hunt and U5 runners centre it on the mesh and try -2 / 0 / +2 voxels with no face detection, and the Stage 1 w040 run finds the face once per piece. Neither finds it per column as HerculeX's sampling does.
- **`PHerc0800` is not a shortcut.** Its six organizer-made segments are small: `0.4-2.4 cm^2` of traced surface each, `9.5 cm^2` in all. (An earlier version of this section gave `17.3 cm^2`; that was the area of the rasters, and about half of each raster lies off the traced surface, where the renders show tile outlines.) They already carry organizer renders from three models. On the traced surface `argus-v3` marks `6.7-28.2%` of pixels as ink, against `16.7-19.1%` on `PHerc0841`, so the rate alone says nothing. An unblinded look at downsampled renders showed streaks and blobs and nothing letter-shaped; that look is not evidence (`D:\vesuvius_data\outputs\pherc0800_published_triage_20261124\`).

### What the w040 sampling study has shown so far

The inference-free half ran on the workstation on `2026-11-24` (`D:\vesuvius_data\outputs\w040-sampling-study-geometry-20261124b\`), and its window depths were joined with the probability maps the `2026-11-23` run archived (`D:\vesuvius_data\outputs\w040_depth_error_analysis_20261124\`). No model was run. All of it is exploratory.

- **One depth per piece is often the wrong depth.** On the 313,860 covered labelled pixels the per-piece window sat within 1 voxel of the published mesh's depth on `56%`, within 2 on `74%` and within 3 on `84%`.
- **Depth costs ink, and the right depth alone does not close the gap.** Where the window was within 1 voxel, the fitted pieces recovered `67%` of the labelled ink against `91%` on the published mesh at those same pixels. Where it was more than 2 voxels off they recovered `37-59%`.
- **The face found per column does not track the published depth on real CT** (Pearson `r = 0.41`; within 1 voxel of it on `31%` of pixels, where the single per-piece depth manages `55%`).
- **Two pieces carry the result.** `piece-98000000` and `piece-220000000` hold `95%` of the covered labelled ink; at the right depth they recover `59%` and `75%` against `84%` and `96%` on the published mesh. A third, `piece-216000000`, lies mostly on another layer (median offset -13.7 voxels) and reads almost none of its share.
- **Orientation and scale are not the cause.** All eight pieces sit within 5 degrees and 5% of the published raster, and none is mirrored.
- Still open: what the best single shift and the published depth actually read (the GPU half, step 2), and whether HerculeX's own sampling reads these pixels better than ours (step 3).

### What the reader dry run showed

Pack `rp1-20261124`, read on `2026-11-24` by two fresh Codex Desktop sessions of `gpt-6.2-astra`, one per ZIP. Rule: `configs/reviews/reader_dry_run_v1/pack.json`, committed before the pack was issued. Responses, the scored result and a per-window table: `configs/reviews/reader_dry_run_v1/responses/rp1-20261124/`. Exploratory; it decides nothing about prizes.

- **The format works mechanically.** Both sessions passed the six-panel canary and returned complete verdicts that validate against their ZIP. Their session records show 54 and 43 image views for 30 panels and no tool call naming a path outside the reader's own folder. They agreed on 20 of the 21 panels both saw. They are one model, so that is repeatability, not two independent readings.
- **By the rule written beforehand, one reader qualifies and one does not, so the pack format is not qualified.** On the 8 `PHerc0841` windows, reader b scored the forward render above its depth-reversed control in 6 and tied 2 (`p = 0.016`); reader a scored it above in 6, tied 1 and scored one control higher (`p = 0.0625`, bound `0.05`). With 8 pairs the test has no room for a single inversion.
- **The readers did no better than brightness.** Ordering each pair by mean gray gets 7 of 8 (`p = 0.035`). A single cut on the share of a panel's pixels above mid-gray (`18.6%`, chosen after the fact) reproduces 44 of the 48 decisions between a score of 2 or 3 and a score of 0 or 1. One of the four it misses is a fitted w040 render that a reader scored 2 below that cut.
- **A score of 2 is not evidence of writing; a score of 3 may be.** "Probable multi-stroke cluster" (2) or better went to 19 of 20 readings of forward known writing, to 4 of 18 readings of depth-reversed controls and to 6 of 10 readings of `PHerc0800`. "Coherent multi-letter text" (3) went to 7 of 20 readings of forward known writing and to none of the 28 others.
- **`PHerc0800`: no panel scored 3.** Both readers gave a 2 to the three brightest of the five panels and a 0 or 1 to the other two. By the stated rule a called panel is a lead that needs its own depth controls; given the line above, these are weak ones.
- **Through the fitted pieces the w040 letters still read as stroke clusters.** Both windows scored 2 on the fitted render and 1 and 0 on its reversed control; on the published mesh they scored 3 and 2, from the other reader each time. Two windows: a table, not a test.
- **Not yet checked:** two of the three `PHerc0841` segments are adjacent layers about 8 voxels apart, inside the 17-layer window. A depth-reversed render of one may show the other's writing, which would make these controls less than blank. One of the two controls that scored 2 is on `...213127`, one of that pair; it is the place to look.

### Plan of record

| # | Step | Owner | Done when |
|---|---|---|---|
| 1 | **Audit the ceiling.** Done `2026-11-24`: Codex reproduced the registered result byte for byte, could not make the v3 evaluator report more coverage than the ceiling, attributed `94%` of the rounding gain to pixels inside fitted cells, and confirmed the two traces run a median 7.7 voxels apart (`D:\vesuvius_data\outputs\u5_ceiling_audit-20261124-codex\AUDIT.md`). | Codex | Done. |
| 2 | **Known-writing sampling study on `PHerc0139 w040`** (development scroll, exploratory). On the eight archived fitted pieces, measure labelled-ink recall and AUC for four ways of placing the layer stack: one face depth per piece, as that run did; that window swept from -12 to +12 voxels; the face found per column, by HerculeX's rule; and the published mesh's own depth at every pixel, which uses the answer and bounds what re-snapping a piece onto a surface prediction can recover. Rebuilding pieces on the m7 prediction follows only if that bound recovers known writing. Reference on the same pixels: recall `0.886`, AUC `0.960` on the published mesh; today `0.613` / `0.860`. A placement recovers known writing when it closes two thirds of that gap (recall `>= 0.80`, AUC `>= 0.93`) with reversed-depth AUC `<= 0.55`. Runner: `scripts/colab_w040_sampling_study.py`, settings in `configs/studies/w040_sampling_study/study.json`; its `--geometry-only` half runs on the workstation. | Claude wrote the runner and its tests; Neon runs it on Colab | One table: the placements beside the reference. |
| 3 | **Upstream-native baseline.** Run HerculeX's own bench and its own ink stage on the w040 control. Report coverage on the right winding, the wrong-winding share, and the ink map's recall against the labels. Measure how far the published `PHerc0841 U5` and w040 meshes themselves lie from the papyrus ridge (`calibration.bench.ridge`), which is the floor for any distance to them. Establish whether upstream publishes per-scroll outputs and how its author validates First Letters candidates. | Neon | A one-page note: every number with the command that produced it, every claim with its source. |
| 4 | **Blind-reader dry run on renders that already exist** (no GPU). Published-surface renders of known writing as positives, the archived fitted-piece renders of the same w040 letters as a second class, reversed-depth renders as controls and `PHerc0800` organizer renders as unknowns, all at one physical scale and unmarked. It qualifies fresh readers and the pack format, and it says whether known letters stay legible through a fitted surface, which pixel recall does not. It decides nothing about prizes. **Read and scored `2026-11-24`** (`rp1-20261124`; see "What the reader dry run showed"). Both readers were sessions of one model, so the two-family half is still open: the same two ZIPs wait for a second family in `C:esuvius_readers
p1-20261124
eader_c` and `reader_d`. | Claude built the pack and ran the scorer on the committed responses; the user opened the reader sessions; Codex reproduces the score and audits | Done for one model family. Open: a second family's two responses. |
| 4b | **Reader pack v2, before any unread scroll is read blind.** What v1 exposed, fixed: at least 20 forward/reversed pairs of known writing, so the separation test survives a few inversions (extra pairs need forward and reversed renders of more labelled published segments, a small Colab job with no HerculeX); controls matched in brightness, made by scrambling forward renders, so that brightness cannot pass; only a score of 3 counts as a call; two model families. The rule is written and committed before the pack is cut, and this time it is not changed during the build. | Claude builds; Neon renders the extra pairs; the user opens the reader sessions; Codex audits | Two families qualified on a test that brightness alone fails. |
| 5 | **Rerun the ceiling on any new surface export, then one registered known-writing evaluation on `PHerc0841 U5`,** only for an export that clears the floors and with the placement step 2 selects. The 8-voxel tolerance and the `0.50 / 0.50 / 0.35` floors carry over unchanged. The evaluation adds sheet identity by winding, counts coverage without rounding holes, closes the four release blockers of the Codex review at `00ec30a`, and finishes an end-to-end synthetic run in the test suite before it is frozen. | Claude builds; Codex audits; Neon runs once | A single registered run with a verdict. |
| 6 | **Resume unread-scroll work** only after step 5 passes: whole-band reading with the placement that passed, candidates rebuilt and swept in depth, then blind reading by fresh sessions. `PHerc1447` stays sealed until then. | Claude plans; Neon runs; fresh sessions read | A candidate region that survives depth controls and two blind readers. |

### Parked until step 5

- Ranker changes. The ranker is on its fourth patch against synthetic textures, and no labelled scroll holds verified blank papyrus at window scale to settle it.
- Reader-gate (B1) and custody changes, Stage 1 v6, and the deep-verify gate.
- Unread-scroll hunts with the current 80-piece screen, which reached about `7%` of the published U5 sheet in recon's estimate.

### History (through `2026-11-23`)

- Repo and `D:\vesuvius_data` set up; the 45-sample open-data catalog indexed; `ScrollPrize/villa` and the public checkpoints reviewed; First Letters eligibility verified (`2026-11-21`).
- `cross_scroll_v2` frozen and run on Colab, with `r = 0.999995` parity against the official `argus-v3` renders.
- HerculeX fit and air-gap controls run on `PHerc0139 w040`; S3 prefetching (`~80 MB/s`) and CUDA trilinear sampling (`10x` on L4) added; the GPU parity suite passed on `65c2f48`.
- Stage 1 (`PHerc0139 w040`) went through six versions. Its one formal run stopped at a blank-pixel gate that the published reference itself exceeded (`10.42%` against `10%`).
- The U5 evaluation reached v3 (`00ec30a`) after two Codex holds and is superseded by the ceiling result above.
- `surface-m7` predictions inspected across all 19 eligible scrolls to rank scan quality (`PHerc1203`, `PHerc0813`, `PHerc0358`, `PHerc0191` lead).
