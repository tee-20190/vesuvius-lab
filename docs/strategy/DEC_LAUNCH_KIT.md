# DEC_LAUNCH_KIT.md

## December 5–14, 2026: launch and Progress Prize submission package

**Prepared:** November 30, 2026. **Status:** editorial drafts, using the contributor’s verified Round-1 record. No local repository was accessed and no CPU suite, S3 experiment, Colab notebook, or GPU benchmark was rerun for this document.

**Public-scroll allowlist:** PHerc0846B, PHerc0211, PHerc0139, PHerc0009B, PHerc0814, PHercParis4, PHerc1667, PHerc172. Only these scrolls may appear in the release examples, fixtures, screenshots, or submission attachments.

### Evidence conventions

- **R1** means the verified results supplied by the contributor in the task brief. Preserve them as reported; this document does not turn them into an independent reproduction.
- **[INSERT COLAB VALUE]** is an unrun Colab field in the submission narratives. **[INSERT MEASURED VALUE]** is an unrun measurement elsewhere. Neither is an estimate.
- **[INSERT … URL / COMMIT / COMMAND]** denotes missing release wiring. No repository owner, candidate commit, notebook path, or project-specific executable command has been invented.
- Proposed release requirements below are recommendations, not claims that those artifacts already exist.

The current official monthly form asks for the data used, contribution to reading scrolls, newly enabled capability, and evidence. It is still titled **November 2026**, so obtain the December form from the [official prize page](https://scrollprize.org/prizes#progress-prizes) during release; do not relabel the current form or invent a December deadline. [Current form, checked November 30](https://docs.google.com/forms/d/e/1FAIpQLSeB6MC_--4UCCEGc3zalX57-uE4puRcE_vJoYJCrEt4uYaaaw/viewform).

## 1. Launch sequence

| Window | Deliverable | Evidence that must accompany it |
|---|---|---|
| December 5–7 | Entry A: open A1 and A2 separately; announce the pair once in #ink-detection / #villa-dev | Contributor-written motivations; baseline and candidate commits; real-scroll before/after images; metric definitions; verified reproduction command |
| December 8–9 | Respond to reproducibility questions and retain the evidence | Record actual feedback, failures, and fixes with links; do not invent adoption or endorsements |
| December 10–14 | Entry B: publish the MIT package and public S3 Colab notebook; announce in #segmentation / #vc3d | Dependency/attribution manifest; all-17502fd treatment manifest; real exported surfaces; completed or explicitly unrun GPU table |
| By December 14, if ready | Submit Entry A and Entry B separately through the verified December form | A bundles the related villa fixes; B describes the substantive standalone workflow without counting A’s results again |

These are our launch targets, not organizer deadlines. Obtain the actual December submission cutoff from the live official page.

## 2. Discord launch posts

**Posting instructions:** use each block once, then cross-link if appropriate. Both drafts are below 200 words before inserting final URLs and commands. Discord does not render Markdown tables consistently; if necessary, put the small table in a code block without changing its numbers.

**One-command limitation:** the brief supplies no executable entrypoints or release URLs. Replace the command slot with a command actually run in a clean environment. A clone command or CPU-test invocation alone does not reproduce the metric table. The drafts are not ready to post with unresolved command/URL slots.

### Post 1 — #ink-detection / #villa-dev

<!-- POST_A_START -->
Two `ScrollPrize/villa` fixes for the ink-data path, based on `8184e8c`.

**A1** adds cubic Z resampling, single-pass 3D sampling, upright `pos_z_down`/`neg_z_down` handling, a 1.42× centered parent crop, and symmetric `independent_control`.

| Round-1 check | PHerc0846B | PHerc0211 |
|---|---:|---:|
| Depth-gradient retained: linear → cubic | 92.32% → 99.37% | 91.79% → 99.42% |
| Reference MAE: two-pass → direct | 0.5077 → 0.000000 | 0.2929 → 0.000000 |

**A2** corrects residual cross-resolution label translation in `make_label_zarrs.py`, moving `_inklabels` and both supervision/validation masks together. Shifted-out edges receive zero weight. On public PHerc0814, PHerc0009B, and PHerc0139-w030 fixtures, NCC changes from −0.018→0.710, 0.052→0.577, and 0.055→0.495. PHercParis4/PHerc1667 controls retain zero offset. This complements upstream #2505.

CPU tests: A1 **33/33**; A2 **22/22**. These are sampling/alignment results; downstream GPU and ink effects remain unmeasured.

PRs: [INSERT A1 PR URL] · [INSERT A2 PR URL]  
Evidence and environment: [INSERT PINNED ENTRY A REPRO URL]

One-command reproduction:
```text
[INSERT VERIFIED ENTRY_A_ONE_COMMAND_REPRO]
```

If you encounter a remaining orientation or alignment failure, please share the public scroll, region, and command.
<!-- POST_A_END -->

### Post 2 — #segmentation / #vc3d

<!-- POST_B_START -->
`vesuvius-antiwarp-grow` packages growth orchestration, QA handling, checkpoint recovery, snapping, and export for public PHerc0846B and PHerc0211.

| Component | Work credited |
|---|---|
| Our MIT package | Orchestration, recovery policy, integration |
| External VC3D `17502fd` | Upstream growth |
| `windcheck` / `tifxyz-doctor` | Upstream validation certificates |
| `flatboi` | Upstream flattening |

Round 1: **267/267 CPU tests**, covering eight upstream CLI edge cases. Examples include `seed_anchor_xyz` checkpoint rollback versus `--rewind-gen`, JSON certificate parsing, and `vc_object_ingest` for `spiral-fitting`.

B0–B3 all use VC3D `17502fd`. Exact treatments, controlled inputs, and seeds: [INSERT PINNED ABLATION MANIFEST URL]. The contribution is the workflow that grows, recovers, and exports surfaces; upstream algorithms retain their attribution.

Colab runtime, peak GPU memory, usable exported area, and human intervention time: **not yet measured**. We are not reporting an eight-hour or whole-scroll result.

Repo and evidence: [INSERT PUBLIC ENTRY B URL]  
One-click Colab: [INSERT PINNED COLAB URL]

One-command reproduction:
```text
[INSERT VERIFIED ENTRY_B_ONE_COMMAND_REPRO]
```

The MIT license covers our original package; external VC3D remains GPL-3.0-or-later, and other dependencies retain their licenses. Feedback on actual growth failures and exported surfaces is welcome.
<!-- POST_B_END -->

## 3. Google Form submissions

**Destination:** [INSERT VERIFIED DECEMBER 2026 PROGRESS PRIZE FORM URL].

Use the separate URL field for immutable PR/repo, evidence, and notebook links. The narratives below follow the current form’s four questions. Fill attachment fields only after the linked artifacts exist. Report incomplete measurements as “not run”; never substitute a projected value.

### Entry A — title and URL field

**Suggested title:** Correct sampling, orientation, and label alignment in the villa ink-data pipeline.

**URLs:** [INSERT A1 PR URL]; [INSERT A2 PR URL]; [INSERT IMMUTABLE ENTRY A EVIDENCE URL].

**Branches:** `pr-a1-blurfree-autofocus-upright` and `pr-a2-s3-label-shift-ncc`, both based on `8184e8c`.

### Entry A — contribution narrative

We submit two focused fixes to the actual `ScrollPrize/villa` ink-data pipeline. A1 replaces linear Z resampling with cubic resampling, removes the second interpolation pass through direct 3D sampling, corrects upright handling, adds a 1.42× centered parent crop, and makes `independent_control` symmetric. On PHerc0846B/PHerc0211, Round-1 depth-gradient retention is 99.37%/99.42%, versus 92.32%/91.79% with linear resampling; reference MAE is 0.000000 to reported precision, versus 0.5077/0.2929 for two-pass sampling. Its CPU suite passes 33/33 tests.

A2 corrects residual translation across `_inklabels`, `_supervision_mask`, and `_validation_mask` in `make_label_zarrs.py`, with zero weight on shifted-out edges. Anonymous-S3 fixtures show NCC improvements of −0.018→0.710 on PHerc0814, 0.052→0.577 on PHerc0009B, and 0.055→0.495 on PHerc0139-w030; PHercParis4/PHerc1667 are zero-offset controls. PHerc0139 dual-label Dice is 0.9937–0.9953. Its CPU suite passes 22/22 tests.

The contribution repairs sampling and training-input preparation. The measurements support those behaviors; they do not establish new readable text or a downstream training gain. A2 complements the volume-registration work in upstream PR #2505; its remaining label-canvas issue is documented separately.

Each PR needs the contributor’s own account of the real-scroll task, personal code review, before/after images, and exact reproduction: [INSERT HUMAN EVIDENCE LINKS]. Candidate commits, inputs, offset conventions, masks, and metric definitions: [INSERT EVIDENCE URL].

Pending Colab results: GPU/configuration [INSERT COLAB VALUE]; elapsed time [INSERT COLAB VALUE]; peak GPU memory [INSERT COLAB VALUE]; held-out ink metric, if run, [INSERT COLAB VALUE]. Patches retain applicable upstream licenses and attribution. Evaluation supports the repaired workflow; it is not the submitted product.

### Entry A — panel-risk notes to accompany the evidence

| Likely question | Concrete answer / attachment |
|---|---|
| “Is this another code audit?” | Show the production transformation and label outputs before/after, tied to a task the human actually performed. The contribution changes those outputs. |
| “Did a person use and understand this?” | Complete the four personal prompts in Section 7 for each PR. An AI-written first-person attestation is not a substitute. |
| “Are the zero MAEs overclaimed?” | Say “0.000000 at reported precision.” Define reference, intensity normalization, sample count, and valid support. Do not claim bitwise equality. |
| “Does sharper interpolation recover ink?” | No measured inference follows from gradient retention alone. Cubic ringing/overshoot, boundary behavior, and actual ink inference remain separate checks. |
| “Did A2 tune against validation labels?” | Record which signals determine the shift. Estimate it from permitted inputs or a calibration split; evaluate on a separate fixed region. If validation labels influenced alignment, disclose it and rerun an independent evaluation. |
| “Does #2505 already solve this?” | Attach a minimal residual label-canvas example with #2505 present. If it no longer reproduces, update or withdraw that claim rather than credit the upstream fix to A2. |
| “Is the change still needed on current main?” | Keep the original `8184e8c` result immutable; add a current-main compatibility run with its own commit and results. Never relabel an older run as current. |

Public PR #2505 is the [interactive dense-correlation volume-registration pipeline](https://github.com/ScrollPrize/villa/pull/2505); its public record marks it merged. This establishes related upstream work, not a source-code verification of A2’s residual failure.

## 4. Entry B — Google Form submission

### Title and URL field

**Suggested title:** Reproducible growth recovery and export around VC3D: vesuvius-antiwarp-grow.

**URLs:** [INSERT PUBLIC REPO URL]; [INSERT IMMUTABLE RELEASE COMMIT URL]; [INSERT COLAB URL]; [INSERT LIVE OUTPUT/EVIDENCE URL].

### Contribution narrative

`vesuvius-antiwarp-grow` is an MIT package for growth orchestration, recovery, QA handling, snapping, and export on public PHerc0846B and PHerc0211. It invokes external VC3D `17502fd`, `windcheck`, `tifxyz-doctor`, and `flatboi`. Its new work is the executable integration and recovery policy; those upstream projects retain credit for growth, validation, and flattening algorithms.

The verified Round-1 record contains 267/267 passing CPU tests and eight upstream CLI edge cases, including `seed_anchor_xyz` checkpoint rollback versus generation rewind, JSON certificate parsing, and `vc_object_ingest` integration for `spiral-fitting`. The real-surface example must show the failed state, action taken, and accepted export: [INSERT BEFORE/ACTION/AFTER EVIDENCE URL]. CPU tests alone do not establish live-binary behavior or useful surface gain.

All B0–B3 arms use VC3D `17502fd`. Their exact treatment definitions and remaining dependency pins are recorded at [INSERT ABLATION MANIFEST URL]; inputs, seeds, and resource budgets are matched. Report wrapper effects only against this common upstream baseline.

The one-click S3 notebook and verified command are at [INSERT PINNED REPRO URL]. Pending Colab results are usable exported area [INSERT COLAB VALUE], repair/failure outcomes [INSERT COLAB VALUE], active human minutes [INSERT COLAB VALUE], wall time [INSERT COLAB VALUE], and peak GPU memory [INSERT COLAB VALUE]. No full-scroll completion, eight-hour result, or legibility improvement has yet been established by these fields.

MIT covers our original package. VC3D remains GPL-3.0-or-later; the other external tools retain their licenses. The dependency and distribution manifest documents the boundary. QA belongs inside the repair/export workflow; a certificate without a corresponding useful output does not establish the claimed benefit.

### Entry B — attribution and license boundary

| Layer | What may be credited to Entry B | What stays upstream / must be recorded |
|---|---|---|
| MIT repository | Original orchestration, state/recovery policy, QA-result handling, snapping/export glue, notebook, documentation, tests | Identify actual new files and release commit |
| VC3D `17502fd` | Integration and the measured effect of choosing/retrying its operations | Growth and other invoked implementations; full commit, source URL, build, GPL-3.0-or-later notice |
| `windcheck`, `tifxyz-doctor` | Consuming their actual JSON schema and acting on it | Certificate algorithms and meanings; exact versions and licenses |
| `flatboi` | Invoking flattening and validating/packaging its output | Flattening algorithm; exact version and license |
| `vc_object_ingest` / `spiral-fitting` | Correctly preparing and passing upstream inputs | Object-store and fitting implementations, formats, versions, and licenses |
| Public datasets/models | Reproduction manifests and accurate attribution | Original data/model licenses, origin, transformations, and training provenance |

The **entire stack is not MIT**. The claimed design uses separate processes and standard file interfaces. Check the released source for copied code, linking, or tightly coupled internal interfaces before making stronger claims. The GNU FAQ explains that separation depends on communication semantics as well as mechanism; subprocess invocation alone is not a blanket exemption. If GPL binaries are redistributed, honor their applicable notice and corresponding-source requirements. [GNU FAQ](https://www.gnu.org/licenses/gpl-faq.html#MereAggregation).

The user supplied the pinned VC3D GPL-3.0-or-later designation. This drafting pass did not inspect that pin’s license tree. Preserve it and attach the exact license files at release; do not infer nested-component terms from villa’s root license.

## 5. Evidence ledger and metric discipline

### A1: supplied Round-1 results

| Measure | PHerc0846B | PHerc0211 | Meaning |
|---|---:|---:|---|
| Linear Z resampling: depth-gradient retained | 92.32% | 91.79% | Reported fixture metric |
| Cubic Z resampling: depth-gradient retained | 99.37% | 99.42% | Stage-1 result |
| Two-pass 3D sampling: reference MAE | 0.5077 | 0.2929 | Reported reference comparison |
| Direct single-pass 3D sampling: reference MAE | 0.000000 | 0.000000 | Stage-2 agreement to reported precision |

Additional supplied behavior: upright `pos_z_down` / `neg_z_down` fix; 1.42× centered parent crop; symmetric `independent_control`; **33/33 CPU tests**.

Attach the gradient formula/denominator, tensor shapes, coordinate and interpolation conventions, intensity units, seed, and valid-pixel definition. The 1.42× crop is an implemented setting, not a guarantee against clipping for arbitrary transforms. Evaluate its supported transform domain.

### A2: supplied anonymous-S3 verification

| Public fixture | Reported offset | NCC before | NCC after |
|---|---:|---:|---:|
| PHerc0814 | (−8, −7) | −0.018 | +0.710 |
| PHerc0009B | (−5, −8) | +0.052 | +0.577 |
| PHerc0139-w030 | (−7, −7) | +0.055 | +0.495 |
| PHercParis4, same canvas | (0, 0) | Not separately supplied | +0.99995 |
| PHerc1667, same canvas | (0, 0) | Not separately supplied | +0.99997 |

The brief calls the residual translation **5–9 px**. Do not label that a Euclidean displacement range: the supplied offset components do not support that interpretation. Confirm the reported per-axis convention.

**PHerc0139 dual-label Dice:** 0.9937–0.9953. **w044 comparison:** 0.829 → 0.907 versus a reported 0.919 ceiling; **[INSERT VERIFIED w044 METRIC NAME, REFERENCE, AND CEILING DEFINITION]**. The brief does not unambiguously name this last metric. Retain the values here, but omit them from short publicity until the definition is supplied.

**CPU tests:** 22/22. Before release, attach:

1. Public source objects and destination canvases, volume/segment IDs, array names, pyramid levels, voxel sizes, and hashes.
2. Offset axis order, sign, application direction, pixel grid, and conversion between resolutions. Do not silently call the tuple `(dx, dy)`.
3. The same valid-overlap support for before/after NCC, plus a separate coverage-loss report. Do not improve NCC merely by dropping difficult borders.
4. Joint movement of labels and both masks; zero weights at newly invalid edges; no wraparound or independent mask misalignment.
5. Shift-selection inputs and held-out regions; mask-overlap/leakage checks; definitions of dual-label Dice and its evaluation support.

High dual-label agreement is not an independent ground-truth guarantee. Any cross-resolution assets in this December experiment remain outside the native-only Grand Prize run unless their provenance meets that run’s rules.

### Entry B: clean B0–B3 treatment manifest

The supplied record establishes an all-`17502fd` ablation, but does not identify the exact toggles. Fill these from the implemented experiment; do not retrofit labels after seeing outcomes.

| Arm | VC3D revision | Exact enabled treatment |
|---|---|---|
| B0 | `17502fd` | [INSERT ORIGINAL B0 DEFINITION] |
| B1 | `17502fd` | [INSERT ORIGINAL B1 DEFINITION AND DELTA FROM B0] |
| B2 | `17502fd` | [INSERT ORIGINAL B2 DEFINITION AND DELTA] |
| B3 | `17502fd` | [INSERT ORIGINAL B3 DEFINITION AND DELTA] |

Pin all other executables, configs, predictions, seeds, ROIs, machines, caches, stopping criteria, and compute budgets. Keep them constant except where the named treatment intentionally changes a recovery decision. If the arms change several factors, attribute the effect to the bundle; do not claim an isolated component effect.

The eight-case claim has three supplied examples: seed-anchor rollback versus `--rewind-gen`; JSON certificates; `vc_object_ingest`. Link the actual eight-case inventory rather than inventing the remaining case names. Separate mocked/unit subprocess tests from live external-binary smoke runs.

### Unrun GPU results: publish one row per scroll and arm

Use the following table for **each** of PHerc0846B and PHerc0211. Record the scope as the exact tested ROI; do not extrapolate crop performance to a full scroll.

| Arm | Wall time (s) | Peak GPU memory (GiB) | Accepted unique surface (cm²) | Remaining defects / repairs | Active human time (min) |
|---|---|---|---|---|---|---|
| B0 | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] |
| B1 | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] |
| B2 | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] |
| B3 | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] | [INSERT MEASURED VALUE] |

For A1/A2, record baseline/candidate elapsed time, peak GPU memory, and any held-out downstream ink metric as **[INSERT MEASURED VALUE]**, separately per scroll and stage. If no downstream training experiment is run, explicitly report “not run.”

Record GPU model, driver/CUDA, package versions, full commits, cold/warm-cache state, repeat count, failures, and whether time includes S3 fetch, setup, compilation, QA, flattening, and export. Report observed repeats and variability; a single run is a single run. Preserve raw logs and failed runs.

“Accepted unique surface” must count nonduplicated geometry that passes the stated sheet/coverage checks. Report rejected and unresolved area separately so an apparent improvement cannot come from deleting difficult regions.

## 6. Reproduction and judging package

### Required behavior of the one-command runners

**Entry A runner:** resolve the pinned public fixtures anonymously; isolate `8184e8c` and each candidate; execute the same benchmark definitions; write the supplied comparison tables, orientation/crop examples, label/mask overlays, and logs. Each PR must also be reproducible independently. Preserve full resolved commits even though this brief uses abbreviated pins.

**Entry B runner:** resolve the pinned public PHerc0846B and PHerc0211 fixtures; verify external-tool versions; run B0–B3 from independent starting states; save commands, checkpoints, certificates, actual recovery actions, meshes, flattened exports, and measurements. A Colab link opens the environment; execution still requires the user to connect an appropriate runtime and run it.

**Release fields:**

- A combined command: [INSERT VERIFIED ENTRY_A_ONE_COMMAND_REPRO].
- A1/A2 individual commands: [INSERT VERIFIED A1 COMMAND]; [INSERT VERIFIED A2 COMMAND].
- B command: [INSERT VERIFIED ENTRY_B_ONE_COMMAND_REPRO].
- Clean-environment run records: [INSERT PUBLIC EXECUTED LOG URLS].

If the existing B notebook also runs outside Colab, Jupyter provides a standard execution interface:

```sh
jupyter nbconvert --to notebook --execute "[INSERT ACTUAL NOTEBOOK PATH]" --output entry-b.executed.ipynb
```

This is a documented Jupyter command template, **not a verified project reproduction command**. Notebook dependencies, noninteractive behavior, GPU access, and the actual path must first be verified. [Jupyter nbconvert documentation](https://nbconvert.readthedocs.io/en/latest/usage.html#notebook-and-preprocessors).

### Why the submissions fit the requested judging concerns

The public policy discourages standalone auditing tools and favors contributions used in real unwrapping/ink workflows. Entry A repairs those workflows directly. Entry B must demonstrate a failed growth/geometry state, an implemented recovery or snapping action, and a usable export; if its current policy merely flags a problem, disclose the remaining human repair and measure it. Early release and real community use strengthen a submission; neither adoption nor an award is established here. [Progress Prize rules](https://scrollprize.org/prizes#progress-prizes).

Package a compact methods note, real before/after artifacts, immutable evidence index, commands, tests, licenses, dependency attribution, and measured/unrun fields. Include only actual community feedback, with links. Keep new Grand Prize or First Letters discoveries out of these public tool posts pending the organizer’s announcement process; these drafts contain tool results, not new-text claims.

## 7. Human signoff for CONTRIBUTING.md compliance

Complete these **personally, separately for A1 and A2**, before opening the PR. These are prompts, not ready-made attestations. The contributor must supply the relevance commentary in their own words and perform the review they describe.

- **Actual use:** What public-scroll task did I personally attempt, with which tool, and what failure did I encounter?
- **Before/after:** Which exact commands, commits, scroll/ROI, error screenshot, and corrected-output screenshot did I personally verify?
- **Reason for the patch:** Why does this small change help that task, and what limits or remaining failures did I observe?
- **Personal review:** Which code and results did I review for simplicity and correctness, what is upstream work, and which Colab measurements remain unrun?

These prompts implement the public [villa contribution guidelines](https://github.com/ScrollPrize/villa/blob/main/CONTRIBUTING.md), including real-data evidence and human-written relevance commentary for LLM-assisted PRs. Do not treat this AI-generated kit as that personal commentary. An AI-assistance disclosure may be added voluntarily; this document does not invent a separate disclosure requirement.

## 8. Claim boundary at submission

The defensible completed results are the contributor’s supplied CPU/S3 Round-1 results. GPU speed, GPU memory, usable-area gain, human-time savings, full-column coverage, and legibility stay unmeasured until the linked live runs exist.

Do not claim the two entries have already won, that passing tests establish Grand Prize qualification, or that subprocess invocation makes every dependency MIT. A current public benchmark can support a concrete software improvement without establishing any of those larger claims.

