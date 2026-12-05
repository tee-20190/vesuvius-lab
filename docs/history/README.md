# History

What the project did, day by day, from the start on 21 November 2026. For 21 to 27 November the full account, with every experiment, correction and decision, is [2026-11-21_to_11-27_detailed.md](2026-11-21_to_11-27_detailed.md) (the former `HISTORY.md`). From 30 November each result is a ledger entry in [research/INDEX.md](../../research/INDEX.md). The plan of record for 21 November to 4 December is archived in [docs/archive](../archive/DIRECTION_2026-11-21_to_12-04.md).

## In one paragraph

The project began as a First Letters hunt: grow or borrow a surface inside an unread scroll, flatten it, run an ink detector, and look for letters. It built careful verification tools (sealed benchmarks, blind readers with known-answer anchors, frozen gates) that caught many real errors, including its own. By 27 November it could reproduce the awarded PHerc0846B letters end to end with its own grown surfaces. Over the next week it grew and read thousands of square centimetres on all 17 eligible scrolls; blind reviewers saw strokes on a few leads but never legible letters. On 2 December the focus moved to the $150K 3D Ink Prize, where a method must read text straight from raw 3D crops, with no surface at all. Stage 0 of that campaign closed on 3 December.

## Week 1: building the tools (21 to 27 November)

### 21 November
- Chose the Vesuvius Challenge; built the scaffold, a guard that checks each prize's eligible scan volume, and a sealed benchmark after five audit rounds.
- Public detectors read known ink on the unseen PHerc0841 at AUC 0.875 (registered in advance).

### 22 November
- A polar-wrap hunt on PHerc1203 found nothing.
- Stage 1 (the HerculeX reader gate) was sealed six times and stopped on a gate the reference itself failed.

### 23 November
- Hunts on PHerc0846A and PHerc0175A found nothing. Direction passed from Neon (Gemini) to Claude in the evening.
- Found that the project's own read blanked 39 to 46% of each piece before the detector saw it.

### 24 November
- Reading pieces whole recovered known writing; the remaining loss was the sampling grid.
- **PHerc0846A and PHerc0846B were awarded to other teams**, read from grown surfaces with a stock detector. The Relief3D campaign began, led by Neon.

### 25 November
- Phase 1 audit, reader pack v2, the P1-01 stress bench, a Paris 4 title search, a donor audit and a project review. No training data admitted.
- Windows began reporting the `D:` drive as "Full Repair Needed".

### 26 November
- A CPU reader on this workstation matched the PHerc0846B finder's pipeline (r 0.999985).
- The organizers' 22 grown meshes on PHerc1203 read null when pooled (ratio 1.04, against 9.15 for the known answer); 9 windows passed both automated gates.

### 27 November
- **The project's own grown surfaces on PHerc0846B carry all 13 awarded letter groups** when read with stock reader-v3: the pipeline works end to end on a known answer.
- Grow-and-read batches covered all 17 eligible scrolls by the evening (829.5 cm² over 102 patches). Wave 1 of the fast blind review: both reader families calibrated, 0 of 12 queued windows promoted.
- The working engine (reader, grower, blind packs) was promoted into `src/vesuvius_lab/`.

## Week 2: hunting at scale (28 November to 2 December)

### 28 November
- Clean-sheet growth on four scrolls (about 882 cm²) and hard-negative detector training (`argus_v2_step800` promoted for First Letters).
- An upstream bug in the organizers' grower, dropping about half its straightness terms, was fixed; the project moved to VC3D `cc0c530`.
- Waves 6 and 7: both blind families saw the same stroke shapes on PHerc0813 and PHerc0826 leads, but no letters.

### 29 November
- Growth harvest of 3,320 cm² on PHerc0826, 0813, 0257 and 0191. Waves 8 and 9 replicated strokes on PHerc0826, still not legible.
- Four rendering bugs were found that had held blind scores at "strokes".

### 30 November
- Parallel research wing: chirality laws, geometry tools (ARAP flattening, seam stitching, winding solvers), and the discovery that 59.4% of grown patches were mirror images. ([ledger, 30 Nov](../../research/INDEX.md))
- The "metal detector" full-scroll screen hit the awarded PHerc0846B letters within 1 mm.
- Paris 4 title hunt parked: nothing found.

### 1 December
- Wave 13 killed the PHerc0191 and PHerc0257 leads. December entry A dropped by blind review; the two-family blind release review became permanent.
- Full-scroll screens of PHerc1545 and PHerc1218.

### 2 December
- Organizer rulings on Discord clarified the $150K 3D Ink Prize. **Focus locked on the $150K prize.**
- December entry B dropped. Wave 15 killed PHerc0483B, and the First Letters hunt closed.
- Our five fine-tuned hard-negative models were found tainted for the $150K prize; scratch 3D U-Nets failed; the V2.0 3D network gave the first cross-scroll signal (AP 0.6765); Arm T localized ink with no training and no mesh.

## Week 3: the $150K campaign (3 December onward)

### 3 December
- Arm T's full run audited: right place, blurry blobs (AP 0.7359 on PHerc0846B).
- The Phase B design got a unanimous go from both blind council families. tee approved Stage 0, a December geometry release, and a 50 CU cap for Stage 0 and 1.
- **Stage 0 closed** at zero GPU cost: frozen control panels, the face-rule test failed (so the model learns the face), and the 208-piece Stage 1 bank built and copied to Drive.

### 4 December
- The 90-day Discord history (11,899 messages) was captured and synthesized: no rule blocks the plan; four risks to fix before training; the synthesis recommends skipping December's $20K.
- The project's documents were reorganized into [NOW.md](../../NOW.md), [PLAN.md](../../PLAN.md) and [research/FINDINGS.md](../../research/FINDINGS.md).
