# Submission repository: runbook (lab only)

Scope: PRIVATE_INTERNAL. This file, `RELEASE_FILES.json`, `EMBARGO_WAIVERS.json` and `RELEASE_SIGNOFFS.json` never ship; each carries the private marker, so the embargo check fails if one is ever copied into the public tree.

## What this folder is

`vesuvius-3d-ink-submission/` holds the files that exist only in the public submission repository (README, license, pinned environments, write-up, smoke tests, strict-mode `conftest.py`, its own CI). The public repository itself is never edited by hand and never shares history with this one: `scripts/build_submission_package.py` assembles it fresh from the explicit list in `RELEASE_FILES.json`, taking release-only files from this folder and code from the lab. Nothing that is not listed can ship, and nothing is added to the public repository by hand, figures included.

```bash
# Scaffold build (CI runs it on every pull request): open slots, open sign-offs and placeholders are
# listed, not errors.
python scripts/build_submission_package.py --out /tmp/vesuvius-3d-ink-submission
# The check on its own, on any tree or repository. In a git repository it reads every blob of every
# commit on any ref, the index, and every commit and tag message, not the files on disk.
python scripts/check_public_release_embargo.py /tmp/vesuvius-3d-ink-submission
```

The release-day commands are below, complete; they are the only supported way to run `--final`.

`--out` must not exist. The tree is built in a staging folder beside it; a passing build is renamed to `--out`, a failing one is kept as `<out>.REJECTED-<time>`. Either way `<tree>.build_receipt.json` is written beside it first, and never overwritten. The receipt (schema v3) names the lab commit; the SHA-256, size, mode and source of every shipped file; the SHA-256 of the list, the waivers, the binary allowlist, the sign-offs, the checker and the builder, as the bytes the build actually used; every private document read, with its SHA-256; the open slots and sign-offs; and the full check report.

## What the check enforces

Hard rules, errors in every mode that no waiver or allowlist silences: the private marker in any spelling, and credentials, wherever they sit (in text, in a path, in a commit or tag message, after decoding escapes, entities, URL encoding, base64 or hex of any length, in UTF-16, in binary content, inside an archive member or a PNG text chunk); raw CT data (TIFF, BigTIFF, NumPy, HDF5 also behind a user block, NRRD, NIfTI, DICOM, MRC, JPEG 2000, Zarr or N5 stores, found by content and by name, also in decoded payloads and inside zip, tar, gzip, bzip2 and xz archives at any depth); symbolic links; anything it cannot see into in full (Git LFS pointers, submodules, encrypted, corrupt, prefixed or unsupported archives, compressed streams with bytes after their end, PNG files it cannot parse completely, files over 64 MiB, archives past the inspection limits, failed git reads); version-control, environment and cache folders in any letter case; history shared with this repository or a shallow clone; and files that differ from the build receipt.

Errors that a reviewed waiver can silence, one finding at a time: references to the upstream `volume.properties.transforms` field, embedded base64 or notebook outputs or large numeric arrays, text files over 2 MiB, and text copied from a private lab document (twelve words in a row in prose and data files, or a whole line of 40 characters or more in any file). Also errors: binary files other than allowlisted PNG images (weights, archives and PDFs never ship as files), invalid JSON, dependencies without exact pins or valid hashes, locks that miss a pin or carry the wrong PyTorch build, and a LICENSE that is not the complete MIT text. Internal references (workstation paths, Drive and Docs links, research-ledger ids, internal document names, this repository's name or links to it), missing required files, malformed release files, unapproved waivers and allowlisted images without provenance or approval are warnings while scaffolding and errors with `--final`. With `--final` on a repository, it also needs exactly one root commit, one branch, no tags or other refs, and an approved receipt that it verifies against the lab commit it names.

**The private documents** are every file in this repository that is not code and does not ship, marked or not, tracked or untracked (ignored files aside): the plans, notes, findings, history, ledgers and this runbook. The files the release ships and the build's own policy files are left out, by their path in the lab. Whatever `--private-corpus` names is added. Since pull request 1 (merged on 5 December) the research ledger, its index, the findings and the state live in this repository (`research/`, `NOW.md`, `PLAN.md`, `docs/`) and are read as lab documents. The superseded state files on `D:` (`RESEARCH_LEDGER.jsonl`, `RESEARCH_INDEX.md`, `CURRENT_STATE.md`) still hold private text, so the release-day commands keep naming them; add any other private document kept outside the lab.

**Waivers** in `EMBARGO_WAIVERS.json` are reviewed exceptions. Each names the path, rule, line, exact matched text, the file's SHA-256, a reason and who approved it, and silences that one finding while the file is unchanged. There is one, pending tee's approval: the reserved-region manifest's evidence note that the organizers' `properties.transforms` fields were null. The firewall checks that file's hash at run time, so it ships unchanged. A waiver whose `approved_by` is not `<name>, <YYYY-MM-DD>` fails `--final`.

**Figures** go through the build like every other file: add them to this folder (the lab `.gitignore` ignores `*.png`, so add a `!` exception for this folder), list them in `RELEASE_FILES.json`, and pin each in `BINARY_ALLOWLIST.json` with its SHA-256, its provenance, `contains_scan_pixels` and tee's dated approval. Only PNG ships, parsed in full. A figure that shows scan pixels (a CT slab, a thin-slab render) is scan data: AGENTS.md keeps scan data out of this repository, and its redistribution terms must be cleared (`redistribution`). Prefer figures of model output alone, and point to the open-data scan for the rest.

Changes to `RELEASE_FILES.json`, `EMBARGO_WAIVERS.json`, `BINARY_ALLOWLIST.json`, `RELEASE_SIGNOFFS.json`, the checker or the builder need tee's review. A pull request can edit the gate itself, so its green embargo check is not the release audit.

## Open slots: who fills them, and how

| Release path | Filled by | Contract |
|---|---|---|
| `PUBLIC_TRAINING_DATA_MANIFEST.json`, `TRAINING_REGIONS.md` | `scripts/export_public_training_manifest.py` (on `main`), run on the final Stage 1 bank's `arm_s_bank_manifest.json` at the freeze | Commit its two outputs into this folder. Its rebuild text currently points to "the vesuvius-lab repository", which judges cannot open: it must name the release instead, and the check flags that name. Raw CT bytes never appear; the check fails on embedded arrays or base64, and validates every record against the exporter's schema. |
| `scripts/fetch_and_build_training_data.py` | z-ROI and release workstream | Not written yet: the manifest says how to fetch each crop and rebuild each shard, but no script does it end to end. Set the entry's `source` in `RELEASE_FILES.json` to the real path when it lands. |
| `WEIGHTS.json` placeholders | the freeze (30 to 31 December) | Download URL, byte size, SHA-256, license, training-receipt hash and frozen inference-config hash of the submitted weights. The weights themselves are a release download, never a git file. With pull request 6, the script refuses any run whose settings do not hash to `frozen_inference_config_sha256`, so the value must be exact: in the lab, run `python scripts/lab_predict_z_roi.py --plan-only --volume <any volume> --checkpoint <the weights> --allow-unsubmitted-config` with the submitted settings and copy the plan's `frozen_config_sha256`. It does not depend on the volume, the ROI or the pitch. |
| `LICENSE` copyright holder | tee | The team name or its members. |
| `docs/WRITEUP.md` placeholders (from `docs/submission_writeup_skeleton.md`) | freeze and audit | Written against the prize requirements; section 5 maps each rule to evidence. |
| `README.md` placeholders | freeze and dry run | Final inference command and output format, training reproduction commands, licenses, acknowledgements. |

Filled since the scaffold: `scripts/predict_z_roi.py`, `src/vesuvius_lab/ink3d_zroi_stream.py`, `tests/test_ink3d_zroi_stream.py` and `tests/test_torch_zroi_stream.py` (end-to-end CPU inference through the script) ship from `main`.

## Release sign-offs

`RELEASE_SIGNOFFS.json` lists the release questions no automatic check can answer: training-data licensing, cross-scan overlap with the reserved regions, teacher provenance, the signed-out data rebuild, the weights asset, the inference script's behaviour on unseen scrolls, the CUDA lock on a permitted GPU, the third-party notices and the editorial read. A `--final` build fails until tee approves each one (`approved_by`: `<name>, <YYYY-MM-DD>`) and names its evidence. Scaffold builds list the open ones.

## Known release risks

1. **Internal references in shipped modules** (16 lines today): mentions of AGENTS.md and INVARIANTS.md, research-ledger ids, `D:\vesuvius_data` paths and this repository's name (in two User-Agent strings) in `ct_sampling.py`, `ink3d_firewall.py`, `ink3d_model.py`, `ink3d_paired_face.py`, `ink3d_pilot.py`, `ink3d_zroi_stream.py` and `storage.py`. Clean them at the source in the lab, so the lab and the release stay byte-identical. They are errors with `--final`.
2. **Training-data licensing is unresolved, and it blocks the release** (sign-off `training-data-license`). The prize asks for training data public under an open license. The 2023 Diamond Light Source scans (PHercParis4, PHerc1667, PHercParis2Fr47) are under EduceLab-Scrolls terms that forbid redistributing the data without written approval from Vesuvius Challenge. Pointing judges to the official download respects the redistribution limit but may not meet the open-license condition. tee decides: ask the organizers, or train without those scans.
3. **Cross-scan overlap evidence is missing, and it blocks the release** (sign-off `cross-scan-overlap`). The holdout manifest pins z-ranges in the Grand Prize volumes; a training region in another scan of the same scroll needs registration evidence that it does not image the reserved third. The write-up's rule table has a slot for it.
4. **The release needs pull request 6 on `main` first** (sign-off `inference-cli`). On `main` today, `scripts/predict_z_roi.py` refuses PHerc0841 unless `--locked-final-eval-0841` is passed and needs `--scroll-id` when the path does not name the scroll. Pull request 6 (open, waiting on tee) moves that lab policy into `scripts/lab_predict_z_roi.py`, lets the public script read any scroll, and checks every run against the release's `WEIGHTS.json`. This folder's README, write-up skeleton and strict test list already describe that version: strict mode requires its two end-to-end tests (`test_cli_runs_the_submitted_config_on_a_whole_volume_and_a_z_roi_and_nothing_else` and `test_cli_output_depends_only_on_the_ct_inside_its_crop_and_the_crop_size_is_checked`), so a release built without it fails. After it lands, in the lab checkout:
   - every run of `scripts/predict_z_roi.py` goes through `scripts/lab_predict_z_roi.py` (the script refuses any other run there); judges run `scripts/predict_z_roi.py` as the README shows, because the release has no lab entry point;
   - `RELEASE_FILES.json` never lists `scripts/lab_predict_z_roi.py` or `tests/test_lab_predict_z_roi.py`: both carry the private marker, so the embargo check fails if one ships.
5. **The trainer's import chain is long.** `ink3d_stage1_trainer.py` pulls in `ink3d_arm_s_data`, `surface_growth`, `ct_quality`, `prizes`, `catalog` and `storage`, so 17 package files ship for one model. Trimming those imports would shrink the release and its audit.
6. **The code reads `configs/gp_top_third_holdout.json` relative to its own source file**, so the release must be installed in editable mode. The README says so.
7. **The PyTorch pin is provisional**: 2.14.1, CPU and CUDA 12.6 builds. Change it to the version in the final training receipt and re-run `sh requirements/lock.sh` in this folder (it pins uv 0.11.32). CI installs only the CPU lock; the CUDA lock is checked statically. Confirm the CUDA install and inference in the 2 to 4 January dry run on a GPU that AGENTS.md permits (G4, H100 or A100); sign-off `cuda-lock`.
8. **Third-party notices** in `LICENSE`: confirm them against the final file list and against upstream's own LICENSE text (copyright line and year) before release; sign-off `third-party-notices`.
9. **What the check cannot prove.** Paraphrased or short excerpts from private documents, and text inside images, pass the matching rules. Every shipped text gets an editorial read in the release audit; sign-off `editorial-read`.
10. **CI minutes.** The reproducibility job takes several minutes per qualifying pull request (CPU PyTorch, cached); the submission repository's own CI runs once per pull request and once per push to `main`, also while private. Check the account's included minutes before widening triggers.

## Release day: the commands

Run in Git Bash on tee's PC (the same lines work in WSL with `/mnt/c` and `/mnt/d` paths). Every path is absolute, so no command depends on the folder it runs from. `LAB` is a clean checkout of the approved commit on `main`. Fill in `REMOTE`, the commit identity (a GitHub noreply address: commit authors are published) and, after step 2, `APPROVED_RECEIPT_SHA256`. The lab's tests run these exact lines, values aside, on a small lab before every merge.

<!-- release-day-commands: tests/test_build_submission_package.py runs this block -->
```bash
LAB=C:/dev/projects/active/vesuvius
OUT=D:/vesuvius_data/outputs
TREE=$OUT/release/tree
CLONE=$OUT/release/clone
REMOTE=https://github.com/TEAM/vesuvius-3d-ink-submission.git
APPROVED_RECEIPT_SHA256=SET_AT_STEP_2

# Step 1: the final build. Shipped files and the policy come from the lab's HEAD.
python "$LAB/scripts/build_submission_package.py" --lab-root "$LAB" --out "$TREE" --final \
  --private-corpus "$OUT/RESEARCH_LEDGER.jsonl" \
  --private-corpus "$OUT/RESEARCH_INDEX.md" \
  --private-corpus "$OUT/CURRENT_STATE.md"

# Step 4: one root commit on one branch, pushed to the new private repository, checked from a
# fresh full clone against the approved receipt.
git -C "$TREE" init -b main
git -C "$TREE" add --all
git -C "$TREE" -c user.name="TEAM" -c user.email="TEAM@users.noreply.github.com" commit -m "3D ink detection submission"
git -C "$TREE" push "$REMOTE" main
git clone "$REMOTE" "$CLONE"
python "$LAB/scripts/check_public_release_embargo.py" "$CLONE" --final --lab-root "$LAB" \
  --receipt "$TREE.build_receipt.json" --receipt-sha256 "$APPROVED_RECEIPT_SHA256" \
  --private-corpus "$OUT/RESEARCH_LEDGER.jsonl" \
  --private-corpus "$OUT/RESEARCH_INDEX.md" \
  --private-corpus "$OUT/CURRENT_STATE.md"
git ls-remote "$REMOTE"
```

The release-day check takes the waivers and the binary allowlist from the lab commit the receipt names, so the approved waiver and every approved figure apply without naming them; `--waivers` or `--allow-binary`, if given, must be byte-for-byte those files. It refuses `--no-git`, needs the full clone, verifies every receipt claim against the lab commit (shipped files, policy files, the checker itself), reads every private document the build read, and compares the repository's history with the lab's.

## Release day (8 to 9 January): the steps; each outward step needs tee's go

1. Final build (step 1 above) from a clean lab checkout of the approved commit, with every sign-off approved. It must report no errors, and its receipt must name that commit. It prints the receipt's path and SHA-256.
2. Two-family blind release audit of the built tree, its receipt, the weights file itself and every external label, plus an editorial read of every shipped text. tee then approves the receipt by its SHA-256: that digest goes into `APPROVED_RECEIPT_SHA256` and into the audit record.
3. In a fresh virtual environment, install the tree from `requirements/cpu.txt` and run `VESUVIUS_RELEASE_STRICT=1 python -m pytest -q`: strict mode fails on any skipped test and on any required end-to-end test that did not pass.
4. tee creates the GitHub repository `vesuvius-3d-ink-submission` as private, with no README, license or other generated commit. Then step 4 above: push, clone, check. The check must pass, and `git ls-remote` must list only `HEAD` and `refs/heads/main`, both at the audited commit. Keep that listing.
5. Create the GitHub release `v1` on the audited commit (`gh release create v1 --target <the audited commit> --title v1 --notes "..."`, or the web form) and upload the weights as its asset. This adds one ref, the tag `refs/tags/v1`, at the audited commit; the release title and notes are public text, so keep them to the version and the weights' file name and SHA-256, and give them the same editorial read as the tree. While the repository is private, download the asset with authorized access (`gh release download`, or `curl` with a token) and check its size and SHA-256 against `WEIGHTS.json`, and the digests of its training receipt and frozen inference config.
6. The repository's own CI (strict mode) passes on `main`.
7. Just before the visibility change, run `git ls-remote "$REMOTE"` again: it must list the refs from step 4, unchanged, plus `refs/tags/v1` at the same audited commit, and nothing else. tee makes the repository public. Then, signed out: clone, install, run the tests, download the weights anonymously and check size and SHA-256 again.
8. tee submits the Google Form: full name, email, team name (the team leader submits), the GitHub link, terms accepted.

Before then, the 20 December packaging milestone runs these same commands end to end on a private repository with the scaffold contents, so that release day only repeats a rehearsed procedure; creating that repository is tee's call.
