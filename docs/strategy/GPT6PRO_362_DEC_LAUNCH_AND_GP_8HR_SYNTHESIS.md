# GPT-6-Pro `#362` — December 2026 Launch Kit & 2027 Grand Prize 8-Hour Roadmap Synthesis

> **Provenance:** Extracted read-only from ChatGPT export archive (`conversations-003.json` index `[61]`, conversation `#362` `Launch Kit Roadmap Draft`, id `6b0d077d-c5b4-83ea-a9c3-906f26be0b7a`, date `2026-11-30`, model `gpt-6-pro`), `domain_packets/07b_lidar_archaeology_oct21_to_nov_and_vesuvius.md`, and `merged/unlinked_complete.md` (`[288]`–`[289]`).
> **Companion verbatim reports:** [`DEC_LAUNCH_KIT.md`](DEC_LAUNCH_KIT.md) (`[288]`), [`GRAND_PRIZE_8HR_ROADMAP.md`](GRAND_PRIZE_8HR_ROADMAP.md) (`[289]`).

## Archive Digest (`07b`, `#362`)

### [#362] 2026-11-30 — Launch Kit Roadmap Draft
- **Meta**: Model=`gpt-6-pro` | Turns=`8` (1 user, 7 assistant) | Shared=`False` | Attachments=`None` (ChatGPT Library file links: `DEC_LAUNCH_KIT.md`, `GRAND_PRIZE_8HR_ROADMAP.md`)
- **Project / Domain**: Vesuvius Challenge / December Launch Package & 2027 Grand Prize 8-Hour Roadmap
- **User Request / Input**: Requested (1) `DEC_LAUNCH_KIT.md` containing `<200`-word Discord launch posts for Entry A (`pr-a1-blurfree-autofocus-upright`, `pr-a2-s3-label-shift-ncc` off `8184e8c`) and Entry B (`vesuvius-antiwarp-grow` on `VC3D-17502fd`), separate Google Form narratives with `[INSERT COLAB VALUE]` slots, and a `CONTRIBUTING.md` human-signoff template; and (2) `GRAND_PRIZE_8HR_ROADMAP.md` detailing a `<= 8.0h` 5-stage human budget, top 2 open-source bottlenecks for Jan–Mar 2027 `$20k/mo` prizes, and a 3-week spec for bottleneck #1.
- **Key Findings, Outputs, Decisions & Numbers**:
  - Delivered `DEC_LAUNCH_KIT.md` (Entry A post: `171` words, Entry B post: `185` words; form narratives: `238` and `248` words) and `GRAND_PRIZE_8HR_ROADMAP.md`.
  - Recorded Round-1 verified CPU numbers: PR A1 (`33/33` tests; cubic Z retention `99.37%`/`99.42%` vs `92.32%`/`91.79%`; direct 1-pass MAE `0.000000` vs `0.5077`/`0.2929`), PR A2 (`22/22` tests; `PHerc0814` `(-8,-7)` `-0.018 -> +0.710`, `PHerc0009B` `(-5,-8)` `+0.052 -> +0.577`, `PHerc0139-w030` `(-7,-7)` `+0.055 -> +0.495`, `PHercParis4`/`PHerc1667` `(0,0)` `+0.99995`/`+0.99997`, `PHerc0139` dual-label Dice `0.9937–0.9953`, `w044` `0.829 -> 0.907` vs `0.919` ceiling flagged with an unresolved metric-definition slot), Entry B (`267/267` tests; 8 upstream CLI edge cases including `seed_anchor_xyz` rollback and `vc_object_ingest`). Left one-command repro slots, URLs, full commits, B0–B3 treatments, and GPU measurements as explicit placeholders.
  - Noted `$1M` Grand Prize is a prize pool (`$800,000` 1st place), `PHerc0211` is the eligible target on the allowlist, and `winding_model_9um` must be excluded under the zero-rescan rule (trained on downsampled higher-res scans per official tutorial).
  - Budgeted `6.00 h` planned + `2.00 h` reserve = `8.00 h` ceiling across: Umbilicus/seed (`0.50/0.75 h`), Winding/topology (`1.00/1.50 h`), Multi-patch stitching/splicing (`1.50/2.00 h`), QA/defect repair (`2.50/3.00 h`), Flattening/ink rendering (`0.50/0.75 h`).
  - Prioritized (1) coverage-preserving column assembly with join repair (`Jan 4–24` 3-week spec on `PHerc1667` `20231117161658` `7.91 µm` / segment `20240304141531` + transfer to `PHerc0211` `20250821151803`; targets: `≥99%` valid area retention, `0` wrong-sheet joins, `≥50%` active correction time reduction) and (2) trusted winding constraints coupled to refitting (February).

## Full `gpt-6-pro` Synthesis (`#362`)

Completed both documents, using your supplied Round-1 results and public primary sources. The roadmap prioritizes **reliable column assembly with repair**, followed by **trusted winding constraints that reduce human intervention**.

## Deliverables

| File | Contents |
|---|---|
| [DEC_LAUNCH_KIT.md](https://chatgpt.com/library?file_id=libfile_fde3_f-0da09ff97f648191a7d450c63c8c01ad_593705f08fb48191bf4534baf6bb71d8&account_id=personal) | December launch sequence; two Discord posts; separate Google Form narratives; complete supplied-results ledger; attribution and licensing boundaries; Colab measurement tables; reproduction requirements; four personal signoff prompts |
| [GRAND_PRIZE_8HR_ROADMAP.md](https://chatgpt.com/library?file_id=libfile_fde3_f-760eb746603881919575dfdfd0f0b448_593705f08fb48191bf4534baf6bb71d8&account_id=personal) | Five-stage human-time budget; ecosystem assessment; two prioritized bottlenecks; a three-week engineering specification with identified native data; January–March release strategy; proposed acceptance criteria |

Both files stay within your eight-scroll allowlist. No local repository was accessed, and no new GPU measurements are implied.

## Important findings incorporated

**The $1M is a prize pool, with $800,000 for first place; PHerc0211 is the eligible target within your allowlist.** The roadmap therefore uses the other permitted scrolls for development and validation.

The launch kit treats the “Anti-Audit” concern through **demonstrated workflow improvements**: repaired sampling and label preparation for Entry A, and actual recovery actions and usable exports for Entry B. Certificates and test counts support those claims; Entry B still needs its live before/action/after surface evidence.

Two ecosystem findings materially affect the roadmap:

- **Patch fusion already exists.** FASP documents patch-consensus growth and fusion/flattening, while ScrollFiesta provides registration, overlap handling, and snapping. The proposed contribution therefore focuses on trustworthy joins, retained coverage, and bounded repair effort.
- **Native input resolution does not establish native-only model lineage.** The official spiral tutorial describes `winding_model_9um` as trained on downsampled higher-resolution scans. The roadmap excludes it under your stricter zero-rescan constraint and requires provenance checks for other checkpoints.

## What is ready in the launch kit

The Discord drafts are **171 words for Entry A** and **185 words for Entry B**, including their current placeholders. The separate form narratives are **238 and 248 words**.

The supplied results are preserved with their proper interpretation:

- A1’s `0.000000` MAE is described as agreement **to reported precision**.
- A2’s offsets remain **reported offsets**, pending an explicit axis, sign, and resolution convention.
- The PHerc0139 `w044` comparison remains in the evidence ledger with a metric-definition placeholder; it is not silently labeled NCC or Dice.
- B0–B3 remain pinned to `17502fd`, with slots for the actual treatment definitions.
- MIT applies to Entry B’s original package; external tools retain their attribution and licenses.

### Fields that still require release-owner input

These remain explicit because the brief does not provide them:

| Field | Treatment in the draft |
|---|---|
| Live Colab measurements | `[INSERT COLAB VALUE]` in narratives; `[INSERT MEASURED VALUE]` in measurement tables |
| One-command reproduction | Verified-command slots, with the required runner behavior specified |
| PR, repository, notebook, and evidence links | Release URL placeholders |
| Full candidate commits and B0–B3 treatments | Manifest fields |
| `w044` metric and ceiling definition | Explicit unresolved-definition field |
| Human signoff | Four prompts to complete personally for each PR |

The **one-command repro slots are the main publication gap**: no executable entrypoints or notebook paths were supplied, so the documents do not present a fabricated command as runnable. The kit explains exactly what each verified command must reproduce.

The human signoff prompts follow villa’s requirement for real-scroll use, before/after evidence, personal code review, and human-written relevance commentary for LLM-assisted PRs.

The currently linked Progress Prize form is still titled **November 2026**. The kit calls for checking the December form during release.

## Proposed eight-hour operating budget

The roadmap allocates **six planned hours plus two hours of reserve**, with the reserve distributed across the five stages.

| Stage | Planned human time | Ceiling including reserve |
|---|---:|---:|
| Umbilicus and seed setup | 0.50 h | 0.75 h |
| Winding and topology constraints | 1.00 h | 1.50 h |
| Multi-patch stitching and splicing | 1.50 h | 2.00 h |
| QA inspection and defect repair | 2.50 h | 3.00 h |
| Flattening and ink rendering | 0.50 h | 0.75 h |
| **Total** | **6.00 h** | **8.00 h** |

This is a **proposed operating budget**. It becomes a performance claim only after a logged full-scroll run.

The timing protocol counts all contributors’ active time, including retries, inspection, parameter choices, and output selection. It keeps unattended computation separate. Assembly and QA receive five of the eight available hours because those stages must resolve failures that can invalidate otherwise extensive geometry.

## The two engineering priorities

### 1. Column assembly that preserves coverage and repairs bad joins

The first tool should consume existing patches and global winding evidence, choose supported joins, construct a common surface grid, and invoke local regrowth, snapping, or rollback when a seam fails.

Its strongest evidence would be:

- A real upstream failure repaired into a usable surface.
- Preserved unique coverage against the same-input baseline.
- Fewer active correction minutes.
- Correct VC3D import and flattening.
- An explicit inventory of unresolved regions.

The coverage condition is essential. A method can appear cleaner by rejecting difficult material; the specification requires reporting coverage over a fixed reference domain so that behavior remains visible.

### 2. Trusted winding constraints coupled to refitting

The second tool should evaluate existing fiber, track, and winding proposals, identify conflicting evidence, select the next useful human decision, and apply the result to the reconstruction.

This goes beyond generating more annotations. The output must improve the fitted geometry and reduce intervention demand. The official winding-constraints discussion specifically identifies accuracy or measurable confidence, verifiability, and integration with global fitters as desirable properties.

## The three-week specification

The primary benchmark is concretely identified:

- **PHerc1667 original volume:** `20231117161658`, at **7.91 µm**.
- **Public reference segment:** `20240304141531`.
- **Transfer target:** PHerc0211 volume `20250821151803`.

The segment metadata explicitly binds the reference to the original PHerc1667 volume.

The document makes a necessary distinction: this is a **native-frame geometry reference**, not a verified full text column or native-scan legibility ground truth. Full-column completeness remains unverified until a native-only case establishes its surviving bounds and margins.

The sprint is bounded to **one growth/fusion backend and one flattening backend**:

| Week | Deliverable |
|---|---|
| **January 4–10** | Admissible input manifest, coordinate adapters, fixed benchmark, baseline, and actual failure cases |
| **January 11–17** | Join selection, coverage accounting, common-grid export, and local repair/rollback |
| **January 18–24** | Frozen evaluation, PHerc0211 integration, VC3D import, operator timing, and public reproduction package |

Proposed acceptance targets include **≥99% retention of reference-confirmed valid input area**, no decrease in reference-supported coverage against the baseline, **zero observed wrong-sheet joins in the evaluated seam set**, and a **≥50% reduction in active correction time** on the matched benchmark. These are clearly labeled development targets, with every current result left as `[INSERT MEASURED VALUE]`.

The January–March sequence then follows the dependencies: **assembly and repair in January, trusted constraints in February, and a measured native-only PHerc0211 pipeline in March**. Each release needs a distinct working improvement and evidence of what it changes in the actual reconstruction.
