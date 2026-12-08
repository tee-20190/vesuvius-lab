# GRAND_PRIZE_8HR_ROADMAP.md

## 2027 Grand Prize and January–March Progress Prize strategy

**Prepared:** November 30, 2026. **Scope:** public information and the contributor’s supplied Round-1 record; no local repository access or live GPU execution.

**Decision:** build a topology-aware column assembler that preserves coverage and can repair or undo bad joins; then reduce the human decisions needed to supply trustworthy winding constraints. Use PHerc0211 for the Grand Prize target and the other permitted scrolls for explicitly bounded development and validation.

**Evidence status:** the budget, milestones, and acceptance thresholds below are engineering targets. They are not measured performance or a prediction of an award. Every unrun measurement remains **[INSERT MEASURED VALUE]**.

## 1. Prize and scope boundaries

### What the public rules change in our planning

The **$1M pool pays $800,000 for first place**. Within our allowlist, **PHerc0211 (`20250821151803`)** is eligible. Deadline: **June 25, 2027, 11:59 p.m. Pacific** / June 26, 2:59 a.m. Eastern. Monthly $20,000 awards are competitive. [Official prize rules](https://scrollprize.org/prizes).

| Permitted scroll | Role in this plan |
|---|---|
| PHerc0211 | Grand Prize target at its explicitly eligible volume; transfer and full-run evaluation |
| PHerc0846B | Entry B integration, recovery, and growth benchmark |
| PHerc1667 | Native-resolution geometry benchmark, with the exact original volume specified in Section 5 |
| PHerc0139, PHerc0009B, PHerc0814 | Public alignment fixtures from Entry A; optional native-data validation only when provenance is documented |
| PHercParis4 | Public same-canvas control and optional native-data benchmark |
| PHerc172 | Optional public validation; no current eligibility claim |

Successful benchmark runs support tooling claims; the target still needs its own qualifying run.

### Non-negotiable project gates

The brief supplies these gates: **≤8.0 hours human input per scroll; essentially all surviving recto; ≤1 low-distortion isometric tifxyz per complete column; ≥70% legibility; MIT original code with VC3D compatibility; no higher-resolution-rescan data.**

Apply them as follows:

| Gate | Engineering interpretation and evidence |
|---|---|
| Human input | Time the whole target-specific workflow, including failed attempts, repairs, review, and export decisions. Keep unattended compute separate. |
| Surviving recto | Maintain a whole-scroll coverage inventory, including missing or unresolved areas. A visually large layout is not a coverage denominator. |
| Column mesh | Export a continuous, physically correct grid per column plus margins. Naming a collection of disconnected pieces `column_01.tifxyz` does not make it one valid surface. |
| Isometry | Evaluate physical distances and local area change in the final parameterization. A seam-free 2D picture does not establish low distortion. |
| Legibility | At least 70% of each counted column’s preserved characters must be legible letter by letter, without papyrological interpolation. NCC, Dice, gradient retention, and contrast do not establish this. |
| MIT / VC3D | Release our new implementation under MIT; preserve all external licenses. Demonstrate actual VC3D import, coordinate fidelity, repair, and rendering. |
| Native-data lineage | Freeze an allowed-volume manifest. Reject higher-resolution rescans and their derived meshes, labels, transferred annotations, pseudo-labels, or checkpoints under this project’s strict policy. |

Apply the supplied gates conservatively. Consult the live rules for the limited disconnected-patch exception, training/prediction separation, public training artifacts, and discovery embargo. This plan targets full coverage. [Official prize rules](https://scrollprize.org/prizes#2027-grand-prize).

**Policy distinction:** the official rescan exclusion concerns the submitted volume; our native-only policy is stricter. Public availability and a low-resolution filename do not establish acceptable ancestry.

For example, the official spiral tutorial states that `winding_model_9um` was trained from higher-resolution scans downsampled to approximately 9.6 µm. Exclude that checkpoint here. Require lineage evidence before admitting any surface, fiber, or ink checkpoint; use a native-only alternative or a direct-CT path when it is absent. [Spiral tutorial: winding inference](https://scrollprize.org/tutorial_spiral).

## 2. Per-scroll human-time budget

### Proposed operating budget: 6.0 hours planned, 8.0 hours maximum

The planned work totals six hours. Two additional hours are assigned within the five stages as contingency, rather than left as invisible repair time. This budget is feasible only if routine tracing, joins, reruns, and exports execute without a person supervising every patch. It is a design constraint to test on PHerc0211, not an achieved result.

| Stage | Planned active time | Stage ceiling, including reserve | What the person does | Automation required to make the ceiling credible |
|---|---:|---:|---|---|
| (a) Umbilicus & seed setup | 0.50 h / 30 min | 0.75 h / 45 min | Verify the native volume/frame, outward winding sense, proposed centerline and a small seed set; correct failures | Centerline/seed proposals; coordinate/scale checks; one reproducible run configuration |
| (b) Winding/topology constraints | 1.00 h / 60 min | 1.50 h / 90 min | Decide genuinely ambiguous same-winding/relative-winding relationships and resolve conflicts | Existing global fit plus accepted automatic evidence; calibrated exception selection; local reruns |
| (c) Multi-patch stitching/splicing | 1.50 h / 90 min | 2.00 h / 120 min | Resolve ambiguous joins, broken-material boundaries, and column extents | Proposed column assembler; coverage accounting; global-prior consistency; joint flattening and rollback |
| (d) QA inspection & defect repair | 2.50 h / 150 min | 3.00 h / 180 min | Inspect prioritized defects plus an independent coverage sample; approve or correct genuine sheet switches | Cross-section/fiber views; defect-localized repairs; preserved checkpoints; automatic revalidation |
| (e) Flattening & ink rendering | 0.50 h / 30 min | 0.75 h / 45 min | Check orientation, final column pairing, rendering parameters, and final package | Batch flattening/rendering/inference; scale bars; numbered outputs; deterministic packaging |
| **Total** | **6.00 h / 360 min** | **8.00 h / 480 min** | **All contributors combined** | **Measured end-to-end, including retries** |

**Why the allocation:** stitching and QA receive five of the eight available hours because wrong joins, sheet switches, and difficult repairs can invalidate otherwise extensive geometry. The upstream open-problems description identifies these as remaining practical failures; the time allocations themselves are our proposal. [Open Problems](https://scrollprize.org/2026_open_problems).

The render stage has a small human allocation because the software must batch it. If ink recovery requires extensive target-specific labeling, manual depth selection, or repeated tuning, that work is charged here and the budget must be revised honestly. Geometry completion does not ensure that native data can meet the legibility gate.

### Conservative timing protocol

Our conservative internal convention is:

- Sum **person-minutes**, including concurrent contributors. Two people working for one hour consume two hours.
- Count target-specific annotation, inspection, parameter choices, failure diagnosis, recovery, command preparation, file manipulation, output selection, and active waiting/monitoring.
- Exclude only unattended machine execution and genuinely generic tool development or dataset work. Do not move our own target-specific annotations outside the ledger by calling them preparation or publishing them first.
- Record inherited public target-specific inputs and their provenance. Do not rely on an assumed exemption for earlier human annotation if qualification depends on it.
- Avoid double-counting a single action across stages; assign a stage when it starts. Retain all unsuccessful runs and interventions.
- Record timestamp, actor, stage, action, input/output IDs, decision, and elapsed active time in an append-only event log. Reconcile it with a screen/task record.
- Track cumulative planned time and remaining reserve. Crossing a stage ceiling triggers reallocation within the same 480-minute total; crossing the total ends the ≤8h claim for that run.

**Current total:** [INSERT MEASURED VALUE] person-hours.  
**Current unattended runtime:** [INSERT MEASURED VALUE].  
**Current full-scroll coverage and per-column legibility:** [INSERT MEASURED VALUE].

Do not multiply a crop’s speed or intervention rate by scroll area and present that as a completed full-scroll time. Difficult-region density, queue size, and repair cascades may scale very differently.

## 3. Existing ecosystem: build on it accurately

These sources establish available capabilities, not comparable performance on our native-only benchmark. Pin the version actually used in each comparison.

| Project | Publicly documented capability | Remaining issue relevant to this plan |
|---|---|---|
| **HerculeX Trace 1.5** | Traces slabs, solves integer winding relationships, reconciles slab overlaps, writes tifxyz pieces, and lays out a strip | A large layout does not establish correct sheet assignment or one continuous mesh per text column. Its own README warns about mosaics joining different wraps where reference geometry is absent. |
| **villa spiral-fitting** | Fits a global spiral from geometric evidence; supports tracks, graph patches, fiber directions, object-store inputs, and spliced outputs | Input reliability and model/data provenance remain material. Existing automatic inputs do not remove the need to detect and repair incorrect topology. |
| **`vc_grow_seg_from_segments` / FASP tools** | Grow larger surfaces using consensus across patches; winding estimation and `vc_fill_quadmesh` support fusion, flattening, and hole handling | Existing fusion is the baseline. Our opportunity is preserving valid coverage while resolving difficult joins and reducing manual corrections. |
| **Qualzz AFV** | Converts V/H probability fields into indexed splines in native voxel coordinates | Probability-family validation does not prove physical fiber identity or sheet membership. The documented generator does not perform final endpoint bridging or cross-fiber merging. |
| **ScrollFiesta** | Cube meshing, global registration, seam diagnostics, UV unrolling, overlap ownership, and surface snapping | Existing geometric processing must be compared fairly. Final column validity and bounded human repair still need to be demonstrated on our chosen inputs. |

Sources: [HerculeX 1.5 at commit 1123639dfe4e57588d78f6c8a1e851dd9ca30794](https://github.com/adambetka2/HerculeX/blob/1123639dfe4e57588d78f6c8a1e851dd9ca30794/README.md); [official spiral tutorial](https://scrollprize.org/tutorial_spiral); [FASP](https://github.com/hendrikschilling/FASP); [Qualzz AFV generator](https://github.com/Qualzz/AVF_SPLINE_GENERATOR/blob/main/README.md); [ScrollFiesta](https://github.com/Hob3rMallow/scrollfiesta_public).

**Version discipline:** use the pinned 1.5 source when calling the comparator “Trace 1.5.” Current HerculeX main already references 1.6. Similarly, current tutorial capabilities are not evidence that every feature exists in VC3D `17502fd`. Keep December’s all-17502fd experiment fixed; run a separately identified current-upstream comparison for January if appropriate.

**License discipline:** wrapper MIT terms do not replace external terms. Qualzz’s generator is Apache-2.0; ScrollFiesta’s own code is MIT but its vendored dependencies have separate restrictions. Inspect the specific distribution and models before bundling. [AFV license section](https://github.com/Qualzz/AVF_SPLINE_GENERATOR/blob/main/README.md#license); [ScrollFiesta license section](https://github.com/Hob3rMallow/scrollfiesta_public#license).

## 4. The two highest-value remaining bottlenecks

These are **priorities inferred from the published gaps and our own output requirements**, not claims that no related software exists or guarantees of winning $20,000.

### #1 — Reliable column assembly without losing coverage

**Problem:** several good patches or a large mosaic can still contain wrong-wrap joins, duplicate areas, tears disguised by interpolation, or incompatible flattenings. Keeping only easy patches improves apparent quality while failing the coverage gate. Existing growth/fusion/layout tools provide much of the machinery; the missing deliverable is a dependable way to turn their outputs into continuous column geometry with bounded repair work.

**Focused tool:** an MIT **column assembly and repair module** inside or alongside `vesuvius-antiwarp-grow`. It consumes existing patches plus a global winding prior, selects supported joins, locally regrows or snaps failing seams, reruns flattening, and exports a single accepted surface per actual column. If the evidence is insufficient, it keeps the affected area in an explicit unresolved inventory and requests a bounded decision.

**Why this ranks first:** it directly addresses the one-mesh-per-column gate and the largest combined human-time allocation: assembly plus QA. It also provides a concrete output improvement that a user can inspect in VC3D.

**Monthly Prize case:** demonstrate new accepted continuous geometry, fewer human corrections, preserved unique coverage, and a usable workflow on public data against existing fusion. The release needs actual repaired exports and community use; a better seam score alone is insufficient.

**Connection to Entry B:** reuse its process adapters, checkpoints, JSON-certificate handling, snapping, and export. Do not rebrand upstream growth or flattening as a new algorithm.

### #2 — Trustworthy constraint selection that drives repair

**Problem:** automatic fiber/tracking/winding proposals already exist, but an incorrect same-sheet or relative-winding claim can propagate into a global fit. A confidence score based only on agreement between related predictions can be confidently wrong in a compressed region.

**Focused tool:** a **constraint selection and repair module** that combines native CT evidence, existing AFV/track geometry, global winding consistency, and disagreement checks. It accepts well-supported constraints, localizes conflicts, chooses the next useful human question, updates the upstream object store, and reruns the affected fit or column. Its output is revised geometry and lower intervention demand.

The official winding-constraints discussion explicitly seeks accurate or confidence-measured, fast, verifiable evidence that integrates with global fitters. That supports this direction without implying that another generic constraint generator is novel. [Winding Constraints](https://scrollprize.org/open_problems/winding_annotations).

**Monthly Prize case:** show fewer active human minutes at matched valid coverage and defect levels, versus the existing automatic-input-plus-review workflow. Include held-out confidence calibration, rejected constraints, mistakes, and repaired surfaces. Do not count a dashboard or additional annotations alone as success.

**Grand Prize effect:** it attacks stages (a), (b), and (d), and prevents corrections in one column from causing unnoticed failures elsewhere.

**Boundary between the tools:** #1 converts candidate geometry into accepted column surfaces; #2 determines which geometric evidence and human decisions should change that reconstruction. Keep their interfaces separate, but make both act on the same provenance and time ledger.

## 5. Three-week engineering spec for #1

### Deliverable and scope

**Working module name:** `column_assembler` — a proposed interface, not a currently verified executable.

**Three-week outcome:** a reproducible MIT module that accepts real public-scan patches, produces a single continuous low-distortion surface where supported, repairs or rolls back bad joins, and exposes every unresolved area. This is a bounded engineering release. It does not claim to solve whole-scroll segmentation, full-column textual identity, or ≥70% native-scan legibility in three weeks.

**MVP boundary:** implement one pinned upstream growth/fusion backend and one flattening backend. Additional HerculeX, ScrollFiesta, and AFV adapters are later work. Availability of admissible native-only predictions and global evidence is a day-1 prerequisite; do not assume that default upstream weights qualify.

### Public benchmark: exact native data

| Asset | Exact identity / location | Use |
|---|---|---|
| Primary scroll and CT | PHerc1667, original DLS volume **`20231117161658`**, **7.91 µm** | Native CT evidence, independent of later rescans |
| CT store | [`20231117161658.zarr`](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr/) | Streaming source; read actual multiscale metadata |
| Reference segment | **`20240304141531`**; [public segment directory](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/paths/20240304141531/) | Reference geometry and evaluation mask |
| Reference mesh | [`20240304141531.obj`](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/paths/20240304141531/20240304141531.obj) | Fixed geometry reference; convert only with a validated coordinate/UV adapter |
| Reference metadata | [`meta.json`](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/paths/20240304141531/meta.json) | Explicitly binds the segment to volume `20231117161658` |
| Reference valid mask | [`20240304141531_mask.png`](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/paths/20240304141531/20240304141531_mask.png) | Use only after verifying its alignment with the reference UV grid |
| Transfer target | PHerc0211, volume **`20250821151803`**, **9.362 µm** | Frozen-config integration and later full-scroll timing; no invented ROI results |

Source for scan identities: [PHerc1667 catalog](https://scrollprize.org/data_browser/PHerc1667); [PHerc0211 catalog](https://scrollprize.org/data_browser/PHerc0211).

**Critical limitation:** the legacy PHerc1667 segment is a verified native-frame geometry reference, **not a verified full text column or a native-scan legibility ground truth**. Treat its geometry as an approximate reference: adjudicate disagreements against native CT and record uncertain support. The currently displayed later-resolution column products are excluded. Do not import their column labels or meshes into this benchmark.

The release can pass the geometry benchmark without passing the full-column gate. To advertise “one mesh per full column,” an additional native-only case must establish the column’s surviving bounds and margins. If no such case can be validated during the sprint, label column completeness **unverified** and ship the useful geometry tool with that limitation. Do not relabel a winding or arbitrary rectangle as a column.

### Exact input contract

A single manifest supplies the following. Coordinates, units, and transforms are explicit; autodetecting an axis order is forbidden.

| Input | Required contents |
|---|---|
| `run_manifest.json` | Schema version; allowed scroll/volume; canonical public URLs; input hashes or immutable object identifiers; full tool commits; seeds; configuration; no-rescan ancestry declarations |
| CT | OME-Zarr URI, chosen array/group, native `ZYX` shape, native voxel-to-world transform, selected half-open ROI, intensity normalization, pixel-center convention |
| Candidate patches | Standard tifxyz directories with `x.tif`, `y.tif`, `z.tif`, metadata and valid mask, or UV-bearing OBJ converted through the validated adapter; native `XYZ` coordinates and source UUID |
| Global evidence | Umbilicus; outward winding sense; available same/relative-winding constraints or a spiral fit; declared native frame, provenance, and confidence. They are evidence, not unquestionable truth. |
| Optional fields | Surface probabilities, normals, or AFV fibers only with documented native-data lineage and transforms. Missing optional inputs disable corresponding terms. |
| Column bounds | Optional native-only reviewed extent and margins, plus author/provenance. Absent bounds force `column_completeness: unverified`. |
| Execution policy | Allowed repair operations, maximum retry count, stopping conditions, stage time ceilings, and external-tool versions |

The immutable primary benchmark is the complete valid domain of the named reference segment. On day 1, derive and save the native CT bounding box from its vertices, adding a **proposed 32-native-voxel halo** and clipping to the actual volume extent. This deterministic rule avoids inventing coordinates before the geometry is loaded. Save the resulting numeric ROI and all adapter checks in the manifest.

### Benchmark construction and controls

1. Split the reference UV domain into a **proposed 2×3 tile grid with 20% overlap**. Project one seed per tile onto its nearest valid reference point, breaking ties deterministically. These seeds are a disclosed input common to every arm.
2. Use the same pinned upstream pipeline and admitted native-only evidence to grow overlapping candidate patches independently on real CT. Keep the full reference connectivity and withheld reference regions out of the assembler’s inputs. If upstream growth cannot run with admissible inputs, report a failed prerequisite.
3. Preserve easy, curved, low-signal, and genuinely failing joins actually encountered. Freeze their identities before adjusting thresholds; report counts as **[INSERT MEASURED VALUE]**. Do not invent that every category is present.
4. Use cuts of the reference mesh only for adapter and reconstruction sanity checks. Improvements on such artificial seams are not the main usefulness claim. The headline evidence must use independently generated real-scroll patches.
5. Compare the same candidate patches under existing fusion/export and under the new module. Add a separate end-to-end growth/recovery comparison if the module changes upstream retries. Hold the rest of each comparison fixed.
6. Freeze spatial calibration/evaluation regions before tuning. Share the reference, masks, accepted/rejected cases, and exclusions so another contributor can reproduce the selection.
7. Counterbalance the baseline/new-method order across matched held-out seam sets or operators. Do not let the second method inherit the first method’s corrections. Count all review, retry, and output-selection time; publish raw times and operator experience as well as the paired comparison.

### Algorithm and repair behavior

Use a global prior to constrain local assembly; do not build an unrelated replacement for the spiral fitter.

- Form candidate joins from physical overlap, CT surface support, compatible normals/fiber directions, and winding evidence. Record the evidence used by each edge.
- Resolve competing ownership and inconsistent joins jointly. Penalize wrong-sheet transitions, local strain, and unsupported bridges. Graph consistency alone is not proof of physical correctness.
- Reparameterize the accepted physical surface as a common grid. Merge coordinates and geometry, not merely rendered images.
- Check the seam in native CT cross-sections and in the flattened fiber view. Evaluate the final grid’s distortion and orientation.
- If a join fails, restore its prior checkpoint, re-run a bounded local growth/snap operation, and reflatten. Stop after the declared attempt limit. A failure stays in the unresolved-area ledger; it does not disappear from the denominator.
- Preserve real tears and detached material. Do not manufacture a smooth surface through missing papyrus or use an ink-language prior to invent strokes.
- Export only supported geometry. Attach why each repaired or rejected region changed, the upstream command, and all prior state IDs.

### Exact output contract

| Output | Required content |
|---|---|
| `segments/segment_0001/` | Accepted tifxyz triplet, metadata, valid mask, physical units, transform, source references |
| `columns/column_01.tifxyz/` | Same native community representation, numbered by column; emitted as column-complete only when native column bounds are verified |
| `assembly.json` | Candidate/accepted/rejected joins, winding assignments, transform/ownership map, repair history, unresolved region inventory |
| `coverage.json` | Unique retained area, duplicate area, missing/unresolved area, reference support, tolerances, and denominator definition |
| `distortion.json` | Singular-value/area-distortion distribution, foldovers, self-intersections, evaluated and excluded regions |
| `human_time.jsonl` | Per-actor active interventions and cumulative person-minutes, including retries |
| `renders/` | CT-supported raw/fiber views and seam cross-sections; ink results only from an admitted model, paired to their geometry |
| `run.json` plus logs | All input/tool versions, commands, random seeds, runtime scope, environment, failures, and output hashes |

A `.tifxyz` name denotes the community surface representation, including its coordinate images and metadata; it is not assumed to be a single TIFF file. Verify compatibility against the installed VC3D reader. [Official data formats](https://scrollprize.org/data).

### Week-by-week plan

| Dates, 2027 | Work | Demonstrable output |
|---|---|---|
| **Week 1: January 4–10** | Lock admissible data and tool versions; validate axes/units/masks; build adapters and deterministic benchmark; run existing fusion baseline; publish an early interface preview | Reproducible baseline, actual failure cases, full input manifest, and empty/unrun measurement fields clearly marked |
| **Week 2: January 11–17** | Implement evidence-weighted joins, overlap ownership, common-grid export, coverage ledger, local rollback/regrowth, and flattening checks | At least one real failing seam repaired into useful exported geometry; if absent, report that the proposed benefit is not yet demonstrated |
| **Week 3: January 18–24** | Freeze configuration; evaluate held-out regions; run PHerc0211 integration on a frozen ROI; exercise VC3D import; time a second operator; publish artifacts and limitations | Reproduction command, before/after surfaces, failure inventory, measured intervention record, and a bounded Progress Prize submission |

The second operator is a reproducibility target, not an existing adoption claim. Their benchmark time is reported separately from any later Grand Prize production run.

### Acceptance criteria: proposed targets, not official thresholds

The official low-distortion requirement does not prescribe the numerical tolerances below. These are our proposed release gates; preregister them before evaluation.

| Criterion | Proposed acceptance target | Current result |
|---|---|---|
| Provenance | Every admitted asset has a declared native source and immutable identity; unknown or rescan-derived lineage is excluded | [INSERT MEASURED VALUE] |
| Real utility | At least one preregistered real upstream failure is repaired into an accepted export without hiding discarded area | [INSERT MEASURED VALUE] |
| Coverage | Retain **≥99%** of reference-confirmed valid input area; no decrease in reference-supported unique area versus the same-input baseline; report candidate and accepted coverage over the fixed whole-reference domain | [INSERT MEASURED VALUE] |
| Benchmark-domain accounting | Account for the entire reference segment as accepted, unresolved, or documented missing material; do not shrink the denominator after failures | [INSERT MEASURED VALUE] |
| Topology | **Zero observed wrong-sheet joins** in the evaluated seam set; report the set size, inspected length/area, and remaining uncertainty | [INSERT MEASURED VALUE] |
| Geometric error | Proposed **95th-percentile distance ≤2 native voxels** on fixed reference support, with independent sheet-identity checks | [INSERT MEASURED VALUE] |
| Flattening | Proposed **95th-percentile local stretch error ≤5%**, plus no new foldovers or self-intersections on valid benchmark support | [INSERT MEASURED VALUE] |
| Repair efficiency | Proposed **≥50% lower active correction time** versus existing fusion on the same task, with coverage/topology gates still met; publish raw minutes and operator details | [INSERT MEASURED VALUE] |
| Column export | Exactly one accepted continuous mesh per independently verified full-column extent; absent native bounds means **unverified**, not pass | [INSERT MEASURED VALUE] |
| Integration/reproduction | Another operator reproduces the declared outputs from the published command and imports them in VC3D with correct units/orientation | [INSERT MEASURED VALUE] |
| Runtime and memory | Measure Colab GPU/configuration, elapsed time, peak GPU memory, and fetch/setup scope; no guessed target hardware performance | [INSERT MEASURED VALUE] |

For stretch, compute the singular values `σ1, σ2` of the mapping from flattened physical coordinates to the 3D surface and summarize `max(|σ1−1|, |σ2−1|)` with area weighting. Report tails and seams separately; a percentile alone can hide localized catastrophic strain.

Define distance support and area sampling before evaluation. Nearby sheets can be closer than the distance tolerance, so passing the distance target never substitutes for checking which sheet was joined.

The ≥99% benchmark target is a development gate, **not permission to omit 1% of a Grand Prize scroll**. The final production pipeline still has to satisfy the full coverage and legibility conditions. Likewise, a measured 50% reduction on one benchmark is not a claim of 50% savings across a full scroll.

## 6. January–March 2027 release and prize strategy

| Month | Main contribution | Evidence for a competitive monthly submission | Own-pipeline milestone |
|---|---|---|---|
| **January** | #1 column assembly and repair | Early usable release; fixed real-scroll comparison; repaired continuous exports; unique-area preservation; measured operator time; honest full-column status | A tested assembly/repair module and a measured estimate of stage (c) demand |
| **February** | #2 constraint selection with integrated refitting | Compare to existing automatic inputs; publish confidence/error calibration and accepted/rejected constraints; show the resulting repaired surfaces and active-time reduction | Reduce topology decisions and repeated QA without losing coverage |
| **March** | Combined native-only pipeline and actual PHerc0211 run | Fresh end-to-end evidence; reproducible data/model lineage; total person-time; coverage inventory; per-column output and legibility assessment; genuine external use | Establish which Grand Prize gates pass and which remain unresolved before the June deadline |

Release useful versions early enough to be tried by other contributors. Submit the implemented capability and its new evidence; do not re-enter the same wrapper under a new name. Keep March’s contribution distinct through a substantive integration advance and new measured results.

The program does not supply a guaranteed $60,000 budget for three submissions. Plan development so it can continue without awards. Verify each month’s live form, deadline, and policy when it opens; the checked page does not establish future form URLs.

### Success and failure decisions

- **Assembly improves but coverage falls:** fix the join/recovery policy. Do not celebrate cleaner pictures obtained by discarding difficult papyrus.
- **Geometry passes but human time exceeds 480 minutes:** identify the measured intervention category and prioritize #2; stop claiming an eight-hour workflow.
- **Human time passes on small regions only:** report a prototype result and run a full target. Do not infer a whole-scroll result.
- **Geometry and time pass but native ink fails:** prioritize eligible native-data rendering/ink improvements. Do not import a prohibited rescan or hide the problem behind a good geometric score.
- **Existing upstream tools close the proposed gap:** integrate and attribute them; redirect new work to the remaining measured bottleneck instead of maintaining redundant infrastructure.

## 7. Connection to December’s two entries

| December result | How it helps the roadmap | What it does not establish |
|---|---|---|
| A1 sampling/orientation fixes | More faithful sampling and consistent upright inputs for later rendering experiments | Better character legibility or GPU speed |
| A2 label/mask alignment | Corrects input correspondence where those assets are permitted; prevents avoidable supervision misalignment | Permission to use rescan-derived labels in the native-only run |
| Entry B orchestration and recovery | Reusable process adapters, rollback, QA parsing, snapping, and export around pinned upstream tools | Whole-scroll coverage, one mesh per full column, or ≤8h |
| Clean all-17502fd B0–B3 design | Separates wrapper effects from upstream revision changes | Evidence that a new January component is better than current upstream |

**Strategic conclusion:** the next contribution should change the accepted surface or the number of human decisions required to obtain it. Make the geometry, remaining failures, and active human time independently inspectable. A certificate, a large mosaic, and a passing test suite each support that work, but none alone satisfies the Grand Prize gates.

## Source and evidence notes

All source checks were public and made for this drafting task on November 30, 2026. The named 1.5 commit is pinned; unpinned upstream documentation may change. The Round-1 numbers used to motivate the December connection come from the contributor’s brief and were not independently reproduced here. The benchmark identities are public-source facts; every budget allocation, prioritization, schedule, and acceptance threshold is an explicitly proposed engineering decision.

