# Findings

What the project has learned, in plain words, one line per finding. Each line links to its full entry in [INDEX.md](INDEX.md), which has the exact numbers, the rule it set and the evidence paths on `D:`. Where a line here and its entry differ, the entry wins. Lines marked _Note (Claude, 4 Dec)_ are cross-checks added while writing this page, not part of the entry. This page is private, like the entries it summarizes.

_Written 4 December 2026, updated 5 December, from [ledger.jsonl](ledger.jsonl) (all 60 current entries appear below) and, for 21 to 29 November, from [docs/history](../docs/history/README.md)._

## The ten that matter most now

1. **Ink can be found inside a raw crop with no training, but only as blobs.** Arm T reached AP 0.7359 on the known PHerc0846B passage and 0.3262 on a Grand Prize crop, and the output is unreadable. ([MAIN-028](INDEX.md#EXP-20261202-MAIN-028)) Stage 0's renderer test, with only the two cleared teachers, also found the ink (AP 0.7358 and 0.8462) and also gave diffuse clouds. ([MAIN-034](INDEX.md#EXP-20261203-MAIN-034))
2. **A trained 3D network carries signal to an unseen scroll, but the first paired-face baseline learned no ink.** V2.0: AP 0.6765 on PHerc0139-w040. ([MAIN-024](INDEX.md#EXP-20261202-MAIN-024)) The Stage 1 paired-face baseline (160 updates, 5 December) scored at chance with a flat ink loss while its geometry losses fell: a null for that short recipe, not a dead end. ([MAIN-038](INDEX.md#EXP-20261205-MAIN-038))
3. **Tiny 3D networks trained from scratch on a few dozen blocks memorize them and fail.** ([MAIN-021](INDEX.md#EXP-20261202-MAIN-021))
4. **Which face carries the writing must be learned.** Hand-made face tests scored at chance at 9 µm. ([MAIN-034](INDEX.md#EXP-20261203-MAIN-034))
5. **Handedness had to be fixed first, and now is.** 59.4% of grown surface patches were mirror images ([011](INDEX.md#EXP-20261130-011)), and handedness was unknown for 172 of the 208 Stage 1 bank pieces, from five scans that include every evaluation and validation piece ([MAIN-036](INDEX.md#EXP-20261204-MAIN-036), [CLAUDE-001](INDEX.md#EXP-20261205-CLAUDE-001)). On 5 December all 208 were brought to det = +1, and the 192 mesh-backed pieces were signed so each normal points to the written face ([MAIN-037](INDEX.md#EXP-20261204-MAIN-037)); for three training segments the sign rests on the geometry witness alone ([CLAUDE-004](INDEX.md#EXP-20261205-CLAUDE-004)).
6. **Our fine-tuned hard-negative models are banned for the $150K prize**, because they trained on windows inside reserved regions ([MAIN-020](INDEX.md#EXP-20261202-MAIN-020)). _Note (Claude, 4 Dec): argus-v3-ik-clean is also excluded now, until cleared in writing (Phase B v2 brief, line 105; banned in `ink3d_firewall.py` since `ec13a33`)._
7. **Stock reader-v3 and reader-v4 are cleared by the organizers, and the official DINOVOL checkpoints are exempt.** ([MAIN-019](INDEX.md#EXP-20261202-MAIN-019), [MAIN-036](INDEX.md#EXP-20261204-MAIN-036))
8. **Blank surroundings fool 2D-style readers**: all five tested lose 24% to 31% of their true ink on an unseen scroll when the edges are blanked. A 2.5 mm crop has edges. ([MAIN-009](INDEX.md#EXP-20261130-MAIN-009))
9. **Blind reading with known-answer anchors is reliable**: 0 false calls in 184 controls over 15 waves, so it can serve as the legibility yardstick. ([MAIN-026](INDEX.md#EXP-20261202-MAIN-026))
10. **Our pipeline reproduces awarded letters end to end.** Surfaces we grew on PHerc0846B, read with stock reader-v3, carry all 13 awarded letter groups (27 November, [history](../docs/history/README.md#27-november)).

## 3D ink (the $150K track)

**Holds up**

- Stage 0 is closed at zero GPU cost: frozen known-answer panels, face tests at chance (so the face is learned, with abstention), and the 208-piece, 3.04 GiB Stage 1 bank built for 0.52 CU and copied to Drive. ([MAIN-034](INDEX.md#EXP-20261203-MAIN-034))
- The Phase B design (paired-face 3D student, z-range submission mechanics, a pilot capped at 50 CU) got a unanimous go from both blind council families. ([MAIN-032](INDEX.md#EXP-20261203-MAIN-032))
- Arm T on a full A100 run (about 12.1 CU, no training, no mesh): AP 0.7359 on PHerc0846B, up 0.525; AP 0.3262 on PHerc0211_crop1711, 4.1 times the previous; blurry. Its PHerc0211 shuffled-z control is a bug and must not be cited. ([MAIN-028](INDEX.md#EXP-20261202-MAIN-028)) _Note (Claude, 4 and 5 Dec): its teachers were reader-v3, reader-v4 and argus-v3-ik-clean, and the last is now banned ([CLAUDE-002](INDEX.md#EXP-20261205-CLAUDE-002)). Stage 0's renderer test used only reader-v3 and reader-v4: AP 0.7358 on PHerc0846B and 0.8462 on the PHerc0211 crop, still diffuse ([MAIN-034](INDEX.md#EXP-20261203-MAIN-034)). Quote those for the prize method._
- Arm T's first CPU proof on one PHerc0846B cube: a sheet fitted inside the crop matched the awarded mesh closely and reached AP 0.8212 on that cube, with zero compute units. ([MAIN-025](INDEX.md#EXP-20261202-MAIN-025))
- V2.0 (15.8M-parameter 3D ResUNet on 160³ crops, 20.6 CU): AP 0.6765 on unseen PHerc0139-w040; over all of PHerc0139 only 0.5009, and w045 got worse (−0.0743). Multiplying surface by ink (h*k) was dropped for good. ([MAIN-024](INDEX.md#EXP-20261202-MAIN-024))
- A zero-label physics decomposition, with no trained weights, separates ink weakly: pixel AUC 0.6366 on the PHerc0846B passage, 0.7115 at a coarser scale. ([017](INDEX.md#EXP-20261130-017))
- All five 2D-style readers lose 23.6% to 30.9% of their true positives on unseen PHerc0814 when the surroundings are blanked; a protected-core normalization cut the shift 8.4 times. ([MAIN-009](INDEX.md#EXP-20261130-MAIN-009))
- The judges' inference path is on `main`: `scripts/predict_z_roi.py` streams a z range from an OME-Zarr volume and, in tests, matches the in-memory predictor; the training-region exporter lists 208 records on 7 volumes; the exempt DINOVOL v3 checkpoint is gated on its file's hash. Not yet run on a GPU or on a real remote volume. ([MAIN-040](INDEX.md#EXP-20261205-MAIN-040))
- Hard-negative fine-tunes of two readers (argus_q4, r3_q4) cleaned most blank windows but shared the same false positives on one window: 2D-style models make correlated errors. Both are now banned for the $150K prize. ([MAIN-004](INDEX.md#EXP-20261130-MAIN-004))

**Failed**

- Tiny scratch 3D U-Nets (V1, about 14 CU; V1.1, 18.84 CU) scored at chance: they memorized 56 blocks. ([MAIN-021](INDEX.md#EXP-20261202-MAIN-021))
- Pairing a tiny scratch 3D branch with a converged 2D-style model for 500 steps collapsed recall and hit all three pre-registered kill tests. ([MAIN-008](INDEX.md#EXP-20261130-MAIN-008))
- Frozen DinoVol v2 features carry scroll identity, not ink (0.69, against 0.85 with shuffled labels). Retired. ([002](INDEX.md#EXP-20261130-002)) _Note (Claude, 4 Dec): the entry also calls DinoVol v3 blocked; the later organizer exemption for official DINOVOL checkpoints (MAIN-036) changes that._
- The 64×64 v8in model caps at noisy mosaics, and six domain-invariance methods all failed. ([003](INDEX.md#EXP-20261130-003))
- Hand-made CT physics (gap, dipole, roughness) as a hard veto: chance. Diagnostics only. ([001](INDEX.md#EXP-20261130-001))

**Constraints and open questions**

- The paired-face Stage 1 model has a trainer and a Colab job on `main` since 5 December, and a 4-update CPU smoke test passed (5 real pieces, per its receipt). ([MAIN-037](INDEX.md#EXP-20261204-MAIN-037)) The checks it lacked (every saved checkpoint reloads byte for byte, every head gets a real gradient, the old pilot job cannot train the old model on the signed bank) passed on 11 real bank pieces (7 of them training pieces) on CPU, and are on `main` since pull request 2 merged on 5 December. ([CLAUDE-005](INDEX.md#EXP-20261205-CLAUDE-005), [CLAUDE-006](INDEX.md#EXP-20261205-CLAUDE-006)) A Stage 1 receipt without the reload check, the gradient audit and the bank manifest's SHA-256 came from older code or from a run stopped before its checks: do not score it. ([CLAUDE-008](INDEX.md#EXP-20261205-CLAUDE-008))
- The first Stage 1 baseline (Phase 1B, 5 December, 160 updates, 10.66 CU on an A100 40 GB) was at chance across scrolls (AP 0.459 to 0.460 against a displaced null of 0.449 to 0.451), below the constant predictor on same-scroll validation, with a flat ink loss while the geometry losses fell, and fibre texture rather than strokes on PHerc0846B. A null for this recipe at 640 crops, not a dead end: find the cause on CPU before more Stage 1 compute. ([MAIN-038](INDEX.md#EXP-20261205-MAIN-038))
- The Stage 1 bank is at det = +1, and its 192 mesh-backed pieces are signed so their normals point to the written face; all three PHercParis4 segments (60 pieces) had pointed the other way. ([MAIN-037](INDEX.md#EXP-20261204-MAIN-037)) For three training segments (PHercParis4-20231210121321 and both PHerc1667 segments: 60 of the 160 pieces training draws from, about 37% of expected draws) the reader witness points the other way on weak evidence (an average-precision gap of 0.03 or less, or none recorded), and the sign follows the geometry witness. The sampler gives the one zero-ink PHerc0009B blank piece 12.5% of all draws, because it is that scroll's whole negative pool. Both are the trainer owners' calls. The Stage 1 job also has no compute cap of its own: it runs every update it is given, 800 by default, so set `--max-updates` from a measured time per update. ([CLAUDE-004](INDEX.md#EXP-20261205-CLAUDE-004))
- argus-v3-ik-clean is banned for the $150K prize (MAIN-032's rule and `ink3d_firewall.py`), so the teacher lists in MAIN-019, MAIN-020, MAIN-021 and MAIN-028 are out of date on that point; reader-v3 and reader-v4 stay cleared. ([CLAUDE-002](INDEX.md#EXP-20261205-CLAUDE-002))
- Organizer rulings, 1 to 2 December: the $150K rules; community models trained outside the reserved regions may be used without retraining; reader-v3 and reader-v4 cleared. ([MAIN-019](INDEX.md#EXP-20261202-MAIN-019)) The published rules, re-read live on 5 December, win where they differ: a model may be run on the reserved regions during development, and the final model must retrain reproducibly from what is submitted, including the training data the repository links. ([CLAUDE-007](INDEX.md#EXP-20261205-CLAUDE-007), corrected by [CLAUDE-008](INDEX.md#EXP-20261205-CLAUDE-008); [prize rules](../docs/prize-rules.md))
- The five fine-tuned hard-negative checkpoints are tainted for the $150K prize; the stock public models are clean. ([MAIN-020](INDEX.md#EXP-20261202-MAIN-020)) _Note (Claude, 5 Dec): one of those stock models, argus-v3-ik-clean, was banned later ([CLAUDE-002](INDEX.md#EXP-20261205-CLAUDE-002))._
- Open: at 9.362 µm, 10 µm detail is lost and 30 to 50 µm partly survives; a sheet innovation test (29.5 CU or less) is proposed, not run. ([019](INDEX.md#EXP-20261130-019))

## Which way is up, and which face is written

- Winding direction can be read from sheets traced through at least one full turn: 6 of 6 scrolls agree with the known answer. ([009](INDEX.md#EXP-20261130-009))
- From patches under 360°, the direction flips within the same scroll on 10 of 11 crushed scrolls. Never use it. ([004](INDEX.md#EXP-20261130-004))
- Fixed-radius CT rings make 0 calls on 7 scrolls and invent a pitch on a phantom. Never use them. ([005](INDEX.md#EXP-20261130-005))
- Single 2D slices never show a full turn on any of 7 real scrolls (longest 332°). Needs 3D tracing. ([021](INDEX.md#EXP-20261130-021))
- 57 of 96 grown patches (59.4%) were mirror images of the true surface. ([011](INDEX.md#EXP-20261130-011))
- Fixed in code: `--upright-recto-handed` flips every input to det = +1 before reading; PHerc0191's direction locked from three multi-turn traces. ([MAIN-003](INDEX.md#EXP-20261130-MAIN-003))

## Geometry and surface tools

- ARAP flattening in pure SciPy on a real 743,972-node PHerc1667 mesh: 95th-percentile stretch from 15.9% to 8.6%, no foldovers, 34 s on CPU. ([007](INDEX.md#EXP-20261130-007))
- A geometry-only seam stitcher joined a 2×3 patch grid on PHerc1667 with 0 of 6 wrong-wrap joins. ([008](INDEX.md#EXP-20261130-008))
- Tear-aware winding foliation: perfect on synthetic tests; compresses winding error 11 to 15 times on live PHerc0211 and PHerc0846B. ([016](INDEX.md#EXP-20261130-016))
- Under the Grand Prize's 8-hour human limit, reviewing every seam of PHerc0211 would take 49.6 hours; a global winding graph is required. ([018](INDEX.md#EXP-20261130-018))
- A holonomy winding solver rejected 3 of 3 constructed sheet-switching errors; on live CT it missed 4 of 60 pressed-sheet seams on PHerc0211. ([022](INDEX.md#EXP-20261130-022))
- Slit cuts barely help on real meshes: the curvature is spread-out roughness. Use plain ARAP. ([023](INDEX.md#EXP-20261130-023))
- The 2027 Grand Prize targets PHerc0211, not PHerc1667; none of 53 audited pretrained checkpoints is unconditionally native-only. ([012](INDEX.md#EXP-20261130-012))

## First Letters hunt (closed 2 December)

- The full-scroll "metal detector" screen, calibrated on PHerc0846B, put its top 4 hits within 1 mm of the awarded letters, out of 9,584 cm² screened. ([MAIN-001](INDEX.md#EXP-20261130-MAIN-001))
- PHerc0257 Cluster A: a high within-tile score next to a low global score came from a mostly blank crop, not a failure. ([010](INDEX.md#EXP-20261130-010))
- PHerc1218 screened in full (10,094 cm², 12 seeds, controls clean) and queued for growth. ([MAIN-015](INDEX.md#EXP-20261201-MAIN-015))
- Wave 13: PHerc0191 and PHerc0257 Cluster A reached strokes at best, no letters. Hard kill for current detectors. ([MAIN-013](INDEX.md#EXP-20261201-MAIN-013))
- Wave 15: all 5 PHerc0483B leads failed blind review; 0 false calls in 184 controls across waves 1 to 15. Track closed. ([MAIN-026](INDEX.md#EXP-20261202-MAIN-026))

## December Progress Prize entries (dropped)

- Entry A (two pull requests to the organizers' code) dropped after both blind reviewers said revise. Rule since: every public release passes a two-family blind review. ([MAIN-011](INDEX.md#EXP-20261201-MAIN-011))
- Entry B (vesuvius-antiwarp-grow) dropped: blind judges found an export bug, and plain stock runs matched the certified pruning at half the compute. ([MAIN-018](INDEX.md#EXP-20261202-MAIN-018))
- Still true: Entry B's scheduled local re-optimization beat stock surface growth on 2 of 2 scrolls (+49% accepted area on PHerc0846B, +32% on PHerc0211). ([MAIN-012](INDEX.md#EXP-20261201-MAIN-012))
- A live shakedown on Colab caught three real bugs before release. ([MAIN-010](INDEX.md#EXP-20261130-MAIN-010))

## Paris 4 title hunt (parked)

- All five archives searched: no multi-letter title strokes in 404 new chunks; every spike explained as bleed-through, mineral or fibres. The unsegmented inner core and the outer cover remain untested. ([MAIN-007](INDEX.md#EXP-20261130-MAIN-007))
- The inner-core hotspot was mineral blobs and fibres. ([006](INDEX.md#EXP-20261130-006))
- The top torn edge and native 1.129 µm topography fail the letter-level control. ([020](INDEX.md#EXP-20261130-020))

## Rules, tools and how we work

- Live prize rules against our own policies: several of our limits were stricter than the rules require (for example, the higher-resolution scan ban covers only the submitted scroll). ([MAIN-005](INDEX.md#EXP-20261130-MAIN-005))
- Whole-campaign blind audit: too little supervision, CPU work wasted on GPUs, self-imposed limits tighter than prize law. The $150K track was opened to official law (PHerc1447's lower two thirds open, PHerc0841 sealed). ([MAIN-023](INDEX.md#EXP-20261202-MAIN-023))
- Colab speed-ups: the `--high-mem` guard, 4× faster S3 fetches, paced retries for top-tier GPUs. ([MAIN-006](INDEX.md#EXP-20261130-MAIN-006))
- Colab traps met in Phase 1B: top-tier GPUs returned HTTP 503 for about 23 minutes before a standard A100 was granted; 100 MiB upload parts failed where 64 MiB parts worked; the GPU machines lack `numcodecs`; Git Bash rewrites the paths of WSL calls. The small irreplaceable D: files are backed up to Drive. ([MAIN-039](INDEX.md#EXP-20261205-MAIN-039))
- Subscriptions and compute audited ([MAIN-029](INDEX.md#EXP-20261203-MAIN-029)); command-line tools updated and the two-tier council runner shipped ([MAIN-031](INDEX.md#EXP-20261203-MAIN-031)).
- Discord and GitHub intelligence: the searchable database ([MAIN-030](INDEX.md#EXP-20261203-MAIN-030)), the 3 December sweep with no rule changes ([MAIN-033](INDEX.md#EXP-20261203-MAIN-033)), the full 90-day history of 11,899 messages ([MAIN-035](INDEX.md#EXP-20261203-MAIN-035)), and the synthesis with four risks to fix before training ([MAIN-036](INDEX.md#EXP-20261204-MAIN-036)).

## Before the ledger: 21 to 29 November

The ledger starts on 30 November. Earlier results are told day by day in [docs/history](../docs/history/README.md); the ones still worth knowing:

- **Reading known letters works end to end.** Surfaces grown on PHerc0846B with the organizers' grower, read with stock reader-v3 on this workstation's CPU, carry all 13 awarded letter groups at 0.76 to 1.29 times the winning surface's response (27 Nov).
- **The CPU reader matches the PHerc0846B finder's pipeline**: r = 0.999985 over 20.8 million pixels (26 Nov).
- **A high forward/reversed ratio is not evidence of letters by itself**: the awarded passage scores 9.15, but 7.1 outside its letters (26 Nov).
- **Organizer-grown meshes on PHerc1203 read as null**: pooled ratio 1.04 over 22 meshes (26 Nov).
- **The early reads blanked 39 to 46% of each piece before inference**, a fault in our own pipeline (24 Nov).
- **`render > 0` is not "on the surface"**: organizer rasters are half off the mesh; PHerc0800 is 9.5 cm², not 17.3.
- **The public detector family has seen the development scrolls; only PHerc0841 is unseen**, so it is reserved for one final scored run (Codex audit, 25 Nov).
- **PHerc0841's labels are tiny**: 3.4 cm² with about 18 letters.
- **The organizers' grower fills its full square even off the scroll**, so every patch needs a check of measured CT support (27 Nov).
- **An upstream grower bug dropped about half of the straightness terms**; fixed in VC3D `cc0c530` (28 Nov).
- **Four rendering bugs held blind scores at "strokes"**: half-voxel z interpolation, panels shown upside down, edge crops cutting letters, autofocus clipping (29 Nov).
- **PHerc0846A and PHerc0846B were awarded to other teams** on 24 November; PHerc0846B's passage is now our known-answer control.

## Ruled out

Do not spend on these again without new evidence.

| Idea | Why | Entry |
|---|---|---|
| Tiny 3D networks trained from scratch on a few dozen blocks | Memorize, chance on new data | [MAIN-021](INDEX.md#EXP-20261202-MAIN-021) |
| A scratch 3D branch bolted onto a converged 2D-style model in a short run | Recall collapses | [MAIN-008](INDEX.md#EXP-20261130-MAIN-008) |
| Frozen DinoVol v2 features for cross-scroll ink | Learns scroll identity | [002](INDEX.md#EXP-20261130-002) |
| Hand-made CT physics as a veto | Chance | [001](INDEX.md#EXP-20261130-001) |
| More training of 64×64 v8in alone; domain-invariance tricks | Capped, all failed | [003](INDEX.md#EXP-20261130-003) |
| Hand-made rules for which face is written, at 9 µm | Chance | [MAIN-034](INDEX.md#EXP-20261203-MAIN-034) |
| Multiplying surface by ink (h*k) | Worse than plain ink output | [MAIN-024](INDEX.md#EXP-20261202-MAIN-024) |
| Winding direction from patches under 360°, fixed rings, or 2D slices | Flips, invents pitch, or never calls | [004](INDEX.md#EXP-20261130-004), [005](INDEX.md#EXP-20261130-005), [021](INDEX.md#EXP-20261130-021) |
| Heavy slit cutting before flattening | Barely helps on real meshes | [023](INDEX.md#EXP-20261130-023) |
| Fine-tuned hard-negative checkpoints in the $150K pipeline | Trained inside reserved regions | [MAIN-020](INDEX.md#EXP-20261202-MAIN-020) |
| First Letters with current detectors on PHerc0191, PHerc0257 Cluster A, PHerc0483B | Blind review: no letters | [MAIN-013](INDEX.md#EXP-20261201-MAIN-013), [MAIN-026](INDEX.md#EXP-20261202-MAIN-026) |
| December entries A and B | Dropped by blind review | [MAIN-011](INDEX.md#EXP-20261201-MAIN-011), [MAIN-018](INDEX.md#EXP-20261202-MAIN-018) |
| Paris 4 title in the segmented regions | Nothing found, spikes explained | [MAIN-007](INDEX.md#EXP-20261130-MAIN-007), [006](INDEX.md#EXP-20261130-006), [020](INDEX.md#EXP-20261130-020) |
| CPU work (crop caching, surface growth) on GPU machines | Wastes top-tier GPU time | [MAIN-021](INDEX.md#EXP-20261202-MAIN-021), [MAIN-024](INDEX.md#EXP-20261202-MAIN-024) |

## Superseded entries

Kept in the ledger and shown at the end of [INDEX.md](INDEX.md#superseded-entries):

| Entry | Replaced by |
|---|---|
| [013](INDEX.md#EXP-20261130-013), [014](INDEX.md#EXP-20261130-014), [MAIN-002](INDEX.md#EXP-20261130-MAIN-002), [MAIN-017](INDEX.md#EXP-20261201-MAIN-017) (December entries A and B, in progress) | [MAIN-018](INDEX.md#EXP-20261202-MAIN-018) |
| [MAIN-014](INDEX.md#EXP-20261201-MAIN-014), [MAIN-016](INDEX.md#EXP-20261201-MAIN-016) (PHerc1545) | [MAIN-019](INDEX.md#EXP-20261202-MAIN-019) |
| [015](INDEX.md#EXP-20261130-015) (coupled 3D and 2.5D idea) | [MAIN-023](INDEX.md#EXP-20261202-MAIN-023) |
| [MAIN-022](INDEX.md#EXP-20261202-MAIN-022) (PHerc0483B harvest) | [MAIN-026](INDEX.md#EXP-20261202-MAIN-026) |
| [MAIN-027](INDEX.md#EXP-20261202-MAIN-027) (Arm T, first write-up) | [MAIN-028](INDEX.md#EXP-20261202-MAIN-028) |
| [CLAUDE-001](INDEX.md#EXP-20261205-CLAUDE-001) (Stage 1 not runnable as planned; bank handedness unknown) | [CLAUDE-003](INDEX.md#EXP-20261205-CLAUDE-003) and [CLAUDE-004](INDEX.md#EXP-20261205-CLAUDE-004) |
| [CLAUDE-003](INDEX.md#EXP-20261205-CLAUDE-003) (Stage 1 wiring checks, before the fourth review round) | [CLAUDE-005](INDEX.md#EXP-20261205-CLAUDE-005) |

## Adding a finding

Append one line to [ledger.jsonl](ledger.jsonl) with the fields the other entries use (`id`, `date_utc`, `track`, `status`, `scope`, `model_owner`, `title`, `key_metrics`, `operational_rule`, `artifact_paths`, and `supersedes` when it replaces an entry). Run `uv run python scripts/render_research_index.py`. Add a line here only if it changes what someone should do.
