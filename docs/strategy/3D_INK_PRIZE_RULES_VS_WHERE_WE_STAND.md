# 3D Ink Detection Prize: rules vs. where we stand

Dec 5, 2026 · @Thomas Shanahan

## Bottom line

A winning entry is a GitHub repository, submitted through the official form and public by Jan 10, 2027 at 11:59 pm Pacific. Its 3D model, reading only small CT crops, is expected to show 10 or more consecutive legible letters in at least 5 of the 13 reserved regions. Among entries that clear that bar, the most readable text wins.

The project's design already fits the input rules, and its safeguards keep reserved data out of training. It does not yet have a trained Stage 1 model, a release package, or a cleared way to publish its training data.

The plan targets the right prize and reads the rules correctly, but four things look misaimed for a 36-day race:

1. **The release is back-loaded.** The public repository, data release, whole-volume inference script, write-up and dry run all fall between 30 December and 9 January, leaving 24 to 48 hours of buffer. Build a minimal compliant entry by about 20 December, then improve it. If nobody reaches the bar, the organizers may still pay the strongest entries, so a clean entry has value on its own.
2. **Publishing the training data may clash with a data license.** 116 of 176 training pieces come from older Diamond Light Source scans, which carry the EduceLab Data License: no redistribution without written approval (inferred from the ledger and the data browser). The rules require training data to be public by the deadline. Settle this by mid-December, not in the 5 to 7 January audit, because a late answer could force retraining.
3. **The best-supported route starts late.** The organizers exempt their three DINOVOL v3 checkpoints even though those saw the reserved regions, and credit DINOVOL-guided distillation for their 3D ink result on PHerc. Paris. 4 at 2.4 µm. Project code blocks all three by default to protect its own test scrolls, and the plan tries the 781k one only from 16 December. A DINOVOL arm beside the Stage 1 baseline would test this early.
4. **Nobody will see the judged regions before the judges do.** The rules allow running the model on the reserved regions during development to inspect output; the project chose zero exposure. Without one look before the freeze, the team cannot tell whether the 5-region bar is close.

Points 2 to 4 are decisions for tee. Point 1 is scheduling the coordinator can do now.

## Checklist, riskiest gaps first

Two of eleven requirements are met today, five are partly met, and four are not met yet. The rule text behind each row is quoted in the next section.

| # | Requirement | Status | Where the project is today | Gap and next step |
| --- | --- | --- | --- | --- |
| 1 | Legible text: 10 or more consecutive letters in at least 5 of 13 reserved regions; most readable text wins; ink on one sheet, no bleed | Not yet | Best 3D output is blurry blobs with no letters (Arm T, AP 0.736 on the known PHerc0846B passage). The Stage 1 model has never been trained, and the bank trainer still builds the older model. | Wire and train Stage 1, which needs tee's D1 go. This is the race itself, with 36 days left. |
| 2 | Training data public under an open license by the deadline, linked from the repository | Not yet | The 208-piece bank is private, on D: and Drive. 116 of 176 training pieces come from older DLS scans, which appear to fall under the EduceLab Data License (inferred); it bars redistribution without written approval. Teacher pseudo-labels also count as training data. | Choose the release form by mid-December: labels, coordinates and a fetch script, or the crops themselves. Asking the organizers about DLS data is tee's call. |
| 3 | Code and weights public under an open license; one GitHub repository covering model, training and inference | Partly | An MIT license is in place, but the repository is private and mixes in internal material (Discord intel, First Letters hunts, the private ledger). No final weights exist. The DINOVOL v3 checkpoints carry no license on Hugging Face. | Start a clean, public-ready repository now and choose the weights license. The plan already says to pick the license by 20 December. |
| 4 | Final model trainable from what is submitted, using only non-reserved data | Not yet | No Stage 1 run exists. The bank lives on D:, which Windows has flagged "Full Repair Needed" since 25 November, with 52 GB not mirrored. | Back up D: (decision D4). Fix seeds, log configs, and make the bank rebuildable from public sources. |
| 5 | Inference script for a whole volume or a z-range, with instructions | Partly | An in-memory tiler with cosine blending and a crop guard passes synthetic tests. Nothing streams the official OME-Zarr volumes or writes a prediction volume, and the 13 judged regions total about 6 TB at 8 bits (estimate). | Build a streaming command-line script and README, run the 150 ms-per-tile benchmark, then the 2 to 4 January dry run. |
| 6 | One crop of at most 2.5 mm per side; no segmentation, mesh or outside data; only blending across crops | Partly | The firewall refuses crops over 256³ voxels or 2.5 mm. Stage 1 normalizes inside each crop and needs no scan handedness. The tiler keeps each crop's central 192³, which fits the rules' weighted-tiling exception. | Run the planned locality test: change voxels outside a crop, and the prediction must not move. Confirm no inference path uses per-scan flips. |
| 7 | Same weights and settings on every scroll; judges may also use unreleased scans | Partly | The Stage 1 tiler has no per-scroll switch. Most training pieces come from older 54 keV scans, while the judged volumes are newer 8.64 and 9.362 µm scans. | Keep one config, and check transfer to scans unlike the training set. |
| 8 | Nothing from reserved regions in training, in any form; no model trained on them except DINOVOL | Met | `configs/gp_top_third_holdout.json` matches the live roster 13 of 13 (scan IDs checked today). The firewall adds a 32-voxel margin and blocks tainted checkpoints, stricter than the rules. | Final coordinate audit before release, planned for 5 to 7 January. |
| 9 | Short write-up listing every training volume and region with coordinates | Partly | Coordinates are kept in the bank manifests. No write-up exists yet. | Draft the skeleton by 20 December, as the plan says. |
| 10 | Google Form before Sunday 10 January, 11:59 pm Pacific: full name, team name, GitHub link, terms accepted | Not yet | The plan has tee submitting on 8 or 9 January. | Name the team leader, who must submit, and leave room to fix a mistake. |
| 11 | Terms: a permissive open-source license to accept the prize; payment details within 30 days of the announcement | Met | Code is under MIT. | Nothing now. |

Statuses are as of 5 December. Change them here as gaps close.

## What the official rules say

The rules below were read live on 5 December 2026 from the [3D Ink Detection Prize section](https://scrollprize.org/prizes#3d-ink-detection-prize) of scrollprize.org, its [Terms and Conditions](https://scrollprize.org/prizes#terms-and-conditions) and the [submission form](https://docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA/viewform). Quotes are verbatim; the organizers say they may change the terms at any time.

| Topic | Official wording |
| --- | --- |
| Prize and deadline | "$150,000 for the best model that detects ink directly in the 3D CT volume, without relying on a segmentation." Deadline: "January 10th, 2027 (11:59pm Pacific)". |
| Input | "Your method must take a single 3D crop of the volume as input, at most 2.5 mm on each side (so 256×256×256 voxels at 9 µm is fine), and output an ink prediction for that crop." |
| Outside information | "Inference must not depend on a segmentation, mesh or any information from outside the crop." "You may predict intermediate quantities (e.g. surfaces or fibres) from the same crop." "Similarly, any post-processing may only use information from within the current crop." |
| Blending | "The one exception is simple blending of overlapping predictions from adjacent crops during inference (e.g. averaging or weighted tiling), which is allowed." |
| One method | "Your method, including any model weights and settings, must be applied unchanged to every evaluation scroll. Per-scroll fine-tuning or per-scroll parameter choices are not allowed." |
| Reserved regions | "The reserved evaluation regions are the highest-z third of each 8–9 µm scroll volume listed under the 2027 Grand Prize (the highest 1/3 of that listed volume's z-voxel range), plus any other scan, at any resolution, covering the same physical region." |
| Training ban | "No data from them may be used for training in any form: supervised training or fine-tuning, self-supervised pretraining, distillation, pseudo-labels or manual labels. Nor may you use any model trained on them, whether as a teacher, an initialisation or a component." |
| DINOVOL exception | "The one exception is the DINOVOL checkpoints released by the Vesuvius Challenge team on Hugging Face: you may use them in any of these ways even if they were trained on reserved regions." |
| Use during development | "You may run your model on the reserved regions during development, e.g. to inspect predictions or choose hyperparameters, but your final model must be trained only on other data, reproducibly from what you submit." |
| Other data | "All other data, at any resolution, is yours to use however you like. We may also evaluate on additional unreleased data." |
| Win bar | "We expect a winning method to detect legible text in at least 5 of the reserved scroll regions, in each revealing at least ten consecutive letters on a single line or across two consecutive lines." |
| Partial award | "If no submission reaches this bar, we may still award all or part of the prize to the strongest submissions, at our discretion." |
| Ranking | "Among submissions that meet this bar, the prize goes to the method that recovers the most total readable text on our evaluation data, as judged by our papyrology experts. Complete words, sentences and columns carry more weight than isolated characters." |
| How ink is scored | "We evaluate predictions within a thin slab around the recto, and strongly favour ink that is well localised to a single sheet, without bleeding onto neighbouring sheets." |
| Deliverables | "Include: code, model weights, a script that runs inference on a whole volume or on a z-range of one (z-ROI), instructions for running it, and a short write-up of your method. List every volume and region used in training, with coordinates, so we can verify none overlaps a reserved region." |
| Open release | "Your submission does not need to be open source when you submit it, but to be eligible, your code, model weights and training data must be publicly released under an open license by the deadline." |
| Submission form | Four required answers: "Your full name"; "Team name (required if on a team; the team leader should be the one filling out this form)"; "Link to a GitHub repository containing your submission. This should cover model, training, inference script, etc.; it should link to all required training data"; and acceptance of the terms. |
| General terms | "You agree to make your method open source if you win a prize. It does not have to be open source at the time of submission, but you have to make it open source under a permissive license to accept the prize." "Prize winner must provide payment information to Scroll Prize, Inc. within 30 days of prize announcement to receive prize." |

The 13 [Grand Prize volumes](https://scrollprize.org/prizes#2027-grand-prize) whose top thirds are judged: PHerc0125 (20250821151825), PHerc0191 (20250821151635), PHerc0211 (20250821151803), PHerc0257 (20250821151750), PHerc0268 (20251110183117), PHerc0358 (20250821151737), PHerc0800 (20250521135224), PHerc0813 (20250821151723), PHerc0826 (20250821151701), PHerc1203 (20250820131727), PHerc1218 (20250521120456), PHerc1447 (20250521151220) and PHerc1545 (20250821151648).

The data licenses also bind the release. The [data browser](https://scrollprize.org/data_browser) lists most volumes under CC BY-NC 4.0, but the older Diamond Light Source scans of Scrolls 1, 3 and 4 and of six fragments under the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt), which says: "I will not redistribute the data without the written approval of Vesuvius Challenge."

Only the Grand Prize asks for a Docker image, VC3D integration, fixed and reported seeds, and public experiment tracking; the 3D prize does not. Nothing on the page states an output format, a limit on submissions, hardware or runtime limits, or registration. The [FAQ](https://scrollprize.org/faq) adds that people outside the US can win "as long as we can legally pay you (no US sanctions)", and that the organizers' own team is not eligible.

## Where the project stands

On PR 1's branch (head `bd7db86`, 5 December), Stage 0 is closed and the Stage 1 training bank is built. No compute will run until tee answers decisions D1 to D3 in NOW.md, and the deadline is 36 days away.

- **Best results so far.** Arm T, with no training and no mesh, finds ink in the right place: AP 0.736 on the known PHerc0846B passage and 0.846 on a PHerc0211 crop, using only cleared teachers. Its output is diffuse blobs, not letters. A trained 3D network (V2.0) reached AP 0.677 on an unseen PHerc0139 window.
- **The Stage 1 model is untested on real data.** The paired-face 3D student in `src/vesuvius_lab/ink3d_paired_face.py` passes synthetic tests only. The job that loads the bank still builds the older V1/V2 model, and handedness is unknown for 172 of the 208 bank pieces.
- **The plan's dates.** Correctness fixes 5 to 7 December, Stage 1 baseline 6 to 8 December, single-change tests 8 to 15 December, and Stage 2 with the DINOVOL 781k teacher 16 to 28 December. Then freeze 30 to 31 December, dry run 2 to 4 January, compliance audit 5 to 7 January, and public release and form 8 to 9 January.
- **The compliance machinery is strong.** The reserved-region config matches the live roster exactly, and `src/vesuvius_lab/ink3d_firewall.py` enforces the 2.5 mm crop limit, a 32-voxel margin and a banned-checkpoint list. The Stage 1 design (crop-local normalization, a learned writing face with abstention, a narrow recto-band output) fits the thin-slab scoring.
- **Several project rules are stricter than the prize.** They are zero exposure to reserved regions during development, PHerc0841 kept for one final evaluation, PHerc0846B, PHerc0211 and PHerc0306B kept as controls, bans on argus-v3-ik-clean and ink\_3d\_dino\_guided, and the three exempt DINOVOL v3 checkpoints blocked unless a flag is set. These mostly protect the project's own measurements; the prize does not require them.
- **The repository's own rules page is accurate but incomplete.** `docs/prize-rules.md` (checked 4 December) matches the live page on the main points. It leaves out that the model may be run on reserved regions during development, the "reproducibly from what you submit" condition, the thin-slab and no-bleed scoring, other scans of the same physical region, the form's GitHub field and the EduceLab no-redistribution clause.

## Ambiguities in the rules

Ten points in the rules are unclear enough to matter; the first three affect what the project must build. None of these questions has been sent; asking the organizers is tee's call.

| # | What is unclear | Why it matters | Question for the organizers |
| --- | --- | --- | --- |
| 1 | "Open license" is not defined for weights and training data, while the terms ask for a "permissive license" for the method. | It decides the weights and data licenses. CC BY-NC is not a permissive license. | Is CC BY-NC 4.0 acceptable for weights and training data, as the Grand Prize requires for datasets? |
| 2 | Training data must be "publicly released", yet the EduceLab Data License bars redistribution, and the form only asks the repository to "link to all required training data". | It decides whether the DLS-based pieces can stay in training. | Do our labels, crop coordinates and a download script, with links to the official volumes, satisfy the rule? |
| 3 | No prediction format is given: data type, resolution, file layout or coordinate frame. | Thin-slab scoring needs predictions aligned voxel for voxel with the listed volume, in its native orientation. | What format and resolution should the z-ROI script write, and do you want our predictions or only the script? |
| 4 | "8–9 µm scroll volume", while 9 of the 13 listed volumes are 9.362 µm. | Read literally, some regions would not be reserved. The project reserves all 13, the safe reading. | Are all 13 listed volumes evaluation regions? |
| 5 | "Plus any other scan … covering the same physical region", with no official registration between scans. | The PHerc1203 2.4 µm rescan has no published transform; the project's own fit found no overlap. | Will you publish transforms, or confirm which other scans are off limits? |
| 6 | Which checkpoints count as "the DINOVOL checkpoints". | The Hugging Face "dinovol" collection lists three (781k, 8 µm ps192, 9.6 µm); older dinovol\_v2 and dinov2 models sit outside it. The three carry no license. | Are all DINOVOL-family checkpoints exempt, and may we ship their weights inside an open release? |
| 7 | Whether scan metadata, such as voxel size, is "information from outside the crop". | Four volumes are 8.64 µm and nine are 9.362 µm, so a method may want to rescale. | May inference read the volume's voxel size? |
| 8 | How exact "reproducibly from what you submit" must be. | It sets how much seed and environment pinning the release needs. | Is retraining to similar quality enough, or must runs match? |
| 9 | No limits are stated on resubmission, hardware or runtime. | Scoring all 13 regions is about 60 GPU-hours at 150 ms a tile before skipping air (estimate). Discord talk of H100, L40 and L4 judging machines is unverified. | Can we resubmit before the deadline, and what hardware will run our script? |
| 10 | The 3D section has no "do not make your discovery public" clause, and the FAQ's list of prizes under that rule leaves it out. | The EduceLab license still restricts publishing hidden text. | May the public release include predictions on reserved regions, or none? |

## Method and sources

Everything quoted above was read directly on 5 December; the judgments about the plan are mine. Nothing in the repository was changed, the organizers were not contacted, and nothing was submitted or registered.

- **Read directly:** the live prizes page, the FAQ and the site's full-text export; the submission form's questions (read only); the EduceLab Data License; Hugging Face listings for the DINOVOL collection, reader-v3, reader-v4 and the label dataset. On PR 1's branch: NOW.md, PLAN.md, `docs/prize-rules.md`, `research/FINDINGS.md`, ledger entries MAIN-005, MAIN-019, MAIN-030, MAIN-032, MAIN-034, MAIN-036, CLAUDE-001 and CLAUDE-002, `configs/gp_top_third_holdout.json`, and the firewall, Stage 1, model-registry and Arm T code.
- **Inferred, not verified:** that the 116 older 54 keV training pieces fall under the EduceLab license, from the ledger's wording and the data browser's license notes. The region sizes and GPU-hour figures, estimated from volume shapes in the repository's config. Every judgment that the plan is misaimed.
- **Not checked:** organizer rulings on Discord, which this session cannot read (the project's ledger records them). The organizers' prize document and pull request #2836 in their GitHub repository, which sit outside this session's access. Whether the form requires a Google sign-in.

Sources:

- [3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize), [2027 Grand Prize volume list](https://scrollprize.org/prizes#2027-grand-prize) and [Terms and Conditions](https://scrollprize.org/prizes#terms-and-conditions)
- [Submission form](https://docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA/viewform)
- [FAQ](https://scrollprize.org/faq), on eligibility and on keeping discoveries private
- [Data browser](https://scrollprize.org/data_browser) and [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt)
- [Direct 3D ink segmentation, 2026 open problems](https://scrollprize.org/2026_open_problems#direct-3d-ink-segmentation)
- [Site full-text export](https://scrollprize.org/llms-full.txt)
- [DINOVOL collection](https://huggingface.co/collections/scrollprize/dinovol-6ae3b9c0b267f00aef9d7f25), [reader-v3](https://huggingface.co/domenicor046/reader-v3), [reader-v4](https://huggingface.co/domenicor046/reader-v4) and [herculaneum-ink-labels](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels) on Hugging Face
- [Pull request 1](https://github.com/tee-20190/vesuvius-lab/pull/1) in the private project repository
