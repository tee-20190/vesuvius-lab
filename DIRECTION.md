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
| Does a HerculeX surface carry the same ink on known writing? | `PHerc0139 w040`: `42%` of labelled ink recovered, against `91%` on the published mesh; AUC `0.86` against `0.96` on the same pixels. | Exploratory (`step1-w040-live`). The pieces were chosen with the published mesh. **The fitted figures are depressed by a fault in this project's own read, which blanks `39-46%` of each piece before the detector runs (see "What steps 2 and 3 showed"); step 2b remeasures them.** |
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

### What steps 2 and 3 showed (`2026-11-24`)

Neon ran both on Colab from `main@1c51f7b` with unmodified `HerculeX@9f59e96`. Outputs: `D:\vesuvius_data\outputs\w040-sampling-study-20261124T032817Z\` (step 2) and `D:\vesuvius_data\outputs\step3_herculex_baseline_20261124\` (step 3). Claude's joins of the two on the same pixels: `D:\vesuvius_data\outputs\step3_same_pixel_20261124\`. All exploratory: one crop of a development scroll, eight pieces chosen with the published mesh.

- **No placement of the layer stack recovers known writing.** `argus_v3_ik_clean`, 308,519 common labelled pixels, recall at 0.50 / AUC: one face depth per piece `0.615 / 0.862` (reproducing `2026-11-23`); best single shift (-2 voxels) `0.622 / 0.860`; the face found per column `0.494 / 0.807`; the published mesh's own depth at every pixel `0.641 / 0.878`; the published mesh itself `0.886 / 0.960`. The bar stated beforehand was `0.80 / 0.93`.
- **So depth is not what loses the ink, and rebuilding pieces on the m7 prediction does not follow.** Putting the window at the published depth, which uses the answer, gains 2.6 points of recall. Step 2 tied the m7 rebuild to that bound; it is dropped.
- **HerculeX used as designed reads these pixels no better.** Its own ink stage (its sampler, its per-column face, its Reader v3 tile reader; all 1,593 pieces of the unit read in about 18 minutes on an L4, after a 38 GB CT download) scores AUC `0.870` on the 313,743 pixels it shares with our read, with `0.58` of the labelled ink at a 5% false-positive rate on labelled blank. Ours on the same pixels: `0.860` and `0.575` (`argus_v3_ik_clean`), `0.830` and `0.515` (`reader_v3`). The published mesh: `0.96-0.97` and `0.81-0.85`. Its reader does better than ours beside gaps in a piece and worse away from them (next point).
- **On the piece that lies on the written sheet, the ink is lost beside areas that this project's own read blanks out.** The Stage 1 read zeroes a piece's layer stack wherever the once-counted union of pieces gives the area to another piece, before the detector runs (`scripts/colab_stage1_herculex.py`, the `face_support` mask). The mask exists to count area once. On w040 it blanks `39-46%` of what each large piece's mesh covers, so less than half of a piece's raster reaches the detector. The detectors normalize every tile on all of its voxels, blanks included, exactly as upstream does, and a tile that is a third blank no longer shows the papyrus the way the detector was trained to see it. On `piece-220000000` (45% of the labelled ink) every labelled pixel is more than 64 pixels from a real hole in the mesh. By distance to the nearest blanked pixel in the piece's own raster, the read recovers `95%` of the labelled ink beyond 64 pixels (published mesh `99%`) and `42%` within 8 pixels (published mesh `97%`). HerculeX's own reader, which reads each piece whole, keeps `89%` within 8 pixels. `56%` of that piece's labelled ink lies within 32 pixels of a blank. Cut into the detector's own 384-pixel tiles (`tile_dose.py`), the same read's recall falls with the share of a tile that was blank: `0.95` at 5-15% blank, `0.76` at 15-30%, `0.31` at 30-45% and `0.00` at 45-60%, while the published mesh stays at `0.94-0.98` on those pixels. Read whole, all of that piece's labelled ink sits in fully sampled tiles. This is a fault in this project's read, present since Stage 1 v2 (`c36ee46`, `2026-11-22`), where the mask that counts area once was also applied to the detector's input; it is not a property of HerculeX's surfaces. Measured on CPU from the archived maps (`input_zeros.py` in the folder above); step 2b measures the read without it.
- **The other large piece reads badly everywhere, and nothing measured so far says why.** `piece-98000000` (50% of the labelled ink): `0.57-0.68` at every distance from a gap, `0.49-0.65` with HerculeX's reader, `0.80-0.85` on the published mesh. It is not depth (`0.62` at the published depth), not a sideways shift (its read correlates best with the published read at zero displacement) and not the blanking: its tiles were barely blank (median `6.5%`). On `29%` of its labelled ink every read does well (ours `0.84`, HerculeX's `0.84`, published mesh `0.90`); on the rest ours reads `0.51`, HerculeX's `0.41` and the published mesh itself only `0.77`.
- **HerculeX's bench on this unit** (`calibration.bench.score`, `PHerc0139` train and val zones): `81%` of the published surface has a fitted surface within the bench's reach, a median `1.5` voxels away. Judged piece by piece, `68%` of the published surface is covered on the right sheet (`86%` of the points that can be judged). The pieces are not joined to each other (0 joints; the largest is `2.7 cm^2`), so when HerculeX's winding numbers are compared across the unit that `68%` falls to `16%`.
- **How close published meshes are to the papyrus** (`calibration.bench.ridge`, distance to the density ridge along the normal): a median `3.0` voxels for w040 (`p90 7.0`; a copy displaced 6 voxels scores `4.0-6.5`) and `3.5` for the three `PHerc0841 U5` segments (`p90 7.5`; displaced copies score `4.5`). On `PHerc0841` the ridge barely tells the published mesh from a displaced one, so distances to that mesh below about 4 voxels carry little meaning.
- Still due from step 3: Neon's written note, with whether upstream publishes per-scroll outputs and how its author validates candidates.

### What the reader dry run showed

Pack `rp1-20261124`, read on `2026-11-24` by two fresh Codex Desktop sessions of `gpt-6.2-astra`, one per ZIP. Rule: `configs/reviews/reader_dry_run_v1/pack.json`, committed before the pack was issued. Responses, the scored result and a per-window table: `configs/reviews/reader_dry_run_v1/responses/rp1-20261124/`. Exploratory; it decides nothing about prizes.

- **The format works mechanically.** Both sessions passed the six-panel canary and returned complete verdicts that validate against their ZIP. Their session records show 54 and 43 image views for 30 panels and no tool call naming a path outside the reader's own folder. On the 21 panels both saw they agreed on the call (a score of 2 or more) for 20 and on the exact score for 19. They are one model, so that is repeatability, not two independent readings.
- **By the rule written beforehand, one reader qualifies and one does not, so the pack format is not qualified.** On the 8 `PHerc0841` windows, reader b scored the forward render above its depth-reversed control in 6 and tied 2 (`p = 0.016`); reader a scored it above in 6, tied 1 and scored one control higher (`p = 0.0625`, bound `0.05`). With 8 pairs the test allows one inversion (7 against 1 gives `p = 0.035`) but not an inversion and a tie.
- **The readers did no better than brightness.** Ordering each pair by mean gray gets 7 of 8 (`p = 0.035`). A single cut on the share of a panel's pixels at mid-gray or above (`18.0%`, chosen after the fact; anything from `14.7%` to `18.5%` does the same) reproduces 44 of the 48 decisions between a score of 2 or 3 and a score of 0 or 1. One of the four it misses is a fitted w040 render that a reader scored 2 below that cut. In Codex's audit a made-up reader that scores each ZIP by mean gray alone passes both canaries and qualifies in both reader slots.
- **A score of 2 is not evidence of writing; a score of 3 may be.** "Probable multi-stroke cluster" (2) or better went to 19 of 20 readings of forward known writing, to 4 of 18 readings of depth-reversed controls and to 6 of 10 readings of `PHerc0800`. "Coherent multi-letter text" (3) went to 7 of 20 readings of forward known writing and to none of the 28 others.
- **`PHerc0800`: no panel scored 3.** Both readers gave a 2 to the three brightest of the five panels and a 0 or 1 to the other two. By the stated rule a called panel is a lead that needs its own depth controls; given the line above, these are weak ones.
- **Through the fitted pieces the w040 letters still read as stroke clusters.** Both windows scored 2 on the fitted render and 1 and 0 on its reversed control; on the published mesh they scored 3 and 2, from the other reader each time. Two windows: a table, not a test.
- **Do the depth-reversed controls show the neighbouring sheet's writing?** Two of the three `PHerc0841` segments are adjacent layers about 8 voxels apart, inside the 17-layer window, and one of the two controls that scored 2 is on `...213127`, one of that pair. Codex checked: in that window, no. Where the traces are within 8 voxels the reversed render correlates with the neighbour's forward render at `r = 0.006` (442,370 pixels), and no labelled neighbour pixel maps into the window. Over the whole mesh there is a weak link that grows as the traces converge: against the neighbour's labels the reversed render scores AUC `0.60` within 8 voxels and `0.83` within 3, where the two traces sample nearly the same material. So these controls are not blank everywhere.
- **Audited by Codex** (`D:\vesuvius_data\outputs\rp1-20261124-codex-audit\AUDIT.md`): the score reproduces byte for byte, all 54 issued images reproduce pixel for pixel from the pinned sources, and the ZIPs name no class. Three sentences of this section were wrong or loose and are corrected above (agreement, what the test tolerates, the brightness cut). Two things to carry into pack v2: the per-window table committed with the result gives away every panel's class to anyone who can read the repository, so nothing derived from the key goes into git until every reader has finished; and the canary verdict is not bound to the review verdict of the same reader.

### Plan of record

| # | Step | Owner | Done when |
|---|---|---|---|
| 1 | **Audit the ceiling.** Done `2026-11-24`: Codex reproduced the registered result byte for byte, could not make the v3 evaluator report more coverage than the ceiling, attributed `94%` of the rounding gain to pixels inside fitted cells, and confirmed the two traces run a median 7.7 voxels apart (`D:\vesuvius_data\outputs\u5_ceiling_audit-20261124-codex\AUDIT.md`). | Codex | Done. |
| 2 | **Known-writing sampling study on `PHerc0139 w040`** (development scroll, exploratory). On the eight archived fitted pieces, measure labelled-ink recall and AUC for four ways of placing the layer stack: one face depth per piece, as that run did; that window swept from -12 to +12 voxels; the face found per column, by HerculeX's rule; and the published mesh's own depth at every pixel, which uses the answer and bounds what re-snapping a piece onto a surface prediction can recover. Rebuilding pieces on the m7 prediction follows only if that bound recovers known writing. Reference on the same pixels: recall `0.886`, AUC `0.960` on the published mesh; today `0.613` / `0.860`. A placement recovers known writing when it closes two thirds of that gap (recall `>= 0.80`, AUC `>= 0.93`) with reversed-depth AUC `<= 0.55`. Runner: `scripts/colab_w040_sampling_study.py`, settings in `configs/studies/w040_sampling_study/study.json`; its `--geometry-only` half runs on the workstation. **Done `2026-11-24`: no placement meets the bar, the depth bound included.** | Claude wrote the runner and its tests; Neon ran it on Colab | Done. |
| 2b | **Read the pieces whole (the gap study).** On the same eight pieces and at the same depth, read each piece four ways: blanked as Stage 1 does; the same blanks with each tile normalized on its sampled voxels only; everything the mesh and CT give fed to the detector; and both. Beside them, read the published surface under the pieces' own blanks, with and without that normalization: if the perfect surface loses what the fitted read loses, the blanking is the cause. Stated before the run (`configs/studies/w040_gap_study/study.json`): the blanked published read falls to a recall of `0.75` or less and comes back to `0.83` or more; on `piece-220000000` the read without the fault recovers at least `0.80` within 32 pixels of a blank (now about `0.5`), and at least `0.72` on the whole crop (now `0.615`). `piece-98000000` is expected to stay where it is, since its tiles were barely blank. Runner: `scripts/colab_w040_gap_study.py`; it ran end to end on a synthetic scene before this row was written. In parallel, find out on CPU why `piece-98000000` reads badly (normals, sheet, local stretch). | Claude built it; Neon runs it once; Codex takes `piece-98000000` and checks the blanking finding | One table: the seven reads overall, by piece and by distance from a blank; and a cause for `piece-98000000` or a list of what was ruled out. |
| 3 | **Upstream-native baseline.** Run HerculeX's own bench and its own ink stage on the w040 control. Report coverage on the right winding, the wrong-winding share, and the ink map's recall against the labels. Measure how far the published `PHerc0841 U5` and w040 meshes themselves lie from the papyrus ridge (`calibration.bench.ridge`), which is the floor for any distance to them. Establish whether upstream publishes per-scroll outputs and how its author validates First Letters candidates. **Run `2026-11-24`; numbers above, read by Claude from the artifacts.** | Neon | Numbers in. The written note is still due. |
| 4 | **Blind-reader dry run on renders that already exist** (no GPU). Published-surface renders of known writing as positives, the archived fitted-piece renders of the same w040 letters as a second class, reversed-depth renders as controls and `PHerc0800` organizer renders as unknowns, all at one physical scale and unmarked. It qualifies fresh readers and the pack format, and it says whether known letters stay legible through a fitted surface, which pixel recall does not. It decides nothing about prizes. **Read and scored `2026-11-24`** (`rp1-20261124`; see "What the reader dry run showed"). Both readers were sessions of one model. No second family will read this pack: Codex's audit showed that a reader judging brightness alone qualifies on it, and the per-window table committed with the result gives away its classes. Two families read pack v2 instead (step 4b). The key is committed beside the responses. | Claude built the pack and ran the scorer on the committed responses; the user opened the reader sessions; Codex reproduced the score and audited | Done, for one model family. |
| 4b | **Reader pack v2, before any unread scroll is read blind.** What v1 exposed, fixed: at least 20 forward/reversed pairs of known writing, so the separation test survives a few inversions (extra pairs need forward and reversed renders of more labelled published segments, a small Colab job with no HerculeX); controls matched in brightness, made by scrambling forward renders, so that brightness cannot pass; only a score of 3 counts as a call; two model families. The rule is written and committed before the pack is cut, and this time it is not changed during the build. | Claude builds; Neon renders the extra pairs; the user opens the reader sessions; Codex audits | Two families qualified on a test that brightness alone fails. |
| 5 | **Rerun the ceiling on any new surface export, then one registered known-writing evaluation on `PHerc0841 U5`,** only for an export that clears the floors and with a read that recovers known writing on w040. Step 2 selected none, so this waits on step 2b. The 8-voxel tolerance and the `0.50 / 0.50 / 0.35` floors carry over unchanged. The evaluation adds sheet identity by winding, counts coverage without rounding holes, closes the four release blockers of the Codex review at `00ec30a`, and finishes an end-to-end synthetic run in the test suite before it is frozen. | Claude builds; Codex audits; Neon runs once | A single registered run with a verdict. |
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
