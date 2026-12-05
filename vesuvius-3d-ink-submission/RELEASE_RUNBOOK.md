# Submission repository: runbook (lab only)

Scope: PRIVATE_INTERNAL. This file, `RELEASE_FILES.json` and `EMBARGO_WAIVERS.json` never ship; each carries the private marker, so the embargo check fails if one is ever copied into the public tree.

## What this folder is

`vesuvius-3d-ink-submission/` holds the files that exist only in the public submission repository (README, license, pinned environments, write-up, smoke tests, its own CI). The public repository itself is never edited by hand and never shares history with this one: `scripts/build_submission_package.py` assembles it fresh from the explicit list in `RELEASE_FILES.json`, taking release-only files from this folder and code from the lab. Nothing that is not listed can ship, and nothing is added to the public repository by hand, figures included.

```bash
# Scaffold build (CI runs it on every pull request): open slots and placeholders are listed, not errors.
python scripts/build_submission_package.py --out /tmp/vesuvius-3d-ink-submission
# Release-day build, from a clean lab checkout of the commit tee approved: every open slot, placeholder,
# internal reference, missing file or uncommitted input is an error, and each file is copied from the
# blob committed at HEAD.
python scripts/build_submission_package.py --out D:/vesuvius_data/outputs/release/tree --final \
  --private-corpus D:/vesuvius_data/outputs/RESEARCH_LEDGER.jsonl \
  --private-corpus D:/vesuvius_data/outputs/RESEARCH_INDEX.md \
  --private-corpus D:/vesuvius_data/outputs/CURRENT_STATE.md
# The check on its own. In a git repository it reads every blob of every commit on any ref and the
# index, not the files on disk. With --final it needs --lab-root, --receipt and --private-corpus.
python scripts/check_public_release_embargo.py TREE --lab-root . --waivers vesuvius-3d-ink-submission/EMBARGO_WAIVERS.json
```

`--out` must not exist. The tree is built in a staging folder beside it; a passing build is renamed to `--out`, a failing one is kept as `<out>.REJECTED-<time>`. Either way `<tree>.build_receipt.json` is written beside it and never overwritten: the lab commit, the SHA-256, source and origin (working copy or HEAD) of every shipped file, the SHA-256 of the list, the waivers, the checker, the builder and every private document read, the open slots and the full check report.

## What the check enforces

Hard rules, errors in every mode that no waiver or allowlist silences: the private marker in any spelling (in text, after decoding escapes, entities, URL encoding, base64 or hex, in UTF-16, in binary content, in a path, or inside an archive), raw CT data (TIFF, BigTIFF, NumPy, HDF5 also behind a user block, NRRD, NIfTI, DICOM, MRC, JPEG 2000, Zarr or N5 stores, found by content and by name, also inside zip, tar, gzip, bzip2 and xz archives at any depth), credentials, symbolic links, anything it cannot see into (Git LFS pointers, submodules, encrypted, corrupt or unsupported archives, archives past the inspection limits, text files over 64 MiB), version-control, environment and cache folders, history shared with this repository or a shallow clone, and files that differ from the build receipt.

Errors that a reviewed waiver can silence, one finding at a time: references to the upstream `volume.properties.transforms` field, embedded base64 or notebook outputs or large numeric arrays, text files over 2 MiB, and text copied from a private lab document (twelve words in a row in prose and data files, or a whole line of 40 characters or more in any file). Also errors: unlisted binary files, invalid JSON, dependencies without exact pins or valid hashes, locks that miss a pin or carry the wrong PyTorch build, and a LICENSE that is not the complete MIT text. Internal references (workstation paths, Drive and Docs links, research-ledger ids, internal document names, this repository's name or links to it), missing required files and malformed `WEIGHTS.json`, training manifest or `.python-version` are warnings while scaffolding and errors with `--final`.

The private documents it matches against are every file in this repository that carries the private marker (tracked or untracked, code excepted), plus whatever `--private-corpus` names. The research ledger, the research index and the current-state file live on `D:` and must be named on release day.

`EMBARGO_WAIVERS.json` holds reviewed exceptions. Each names the path, rule, line, exact matched text, the file's SHA-256, a reason and who approved it, and silences that one finding while the file is unchanged. There is one, pending tee's approval: the reserved-region manifest's evidence note that the organizers' `properties.transforms` fields were null. The firewall checks that file's hash at run time, so it ships unchanged. A waiver whose `approved_by` says pending fails `--final`.

Changes to `RELEASE_FILES.json`, `EMBARGO_WAIVERS.json`, `BINARY_ALLOWLIST.json`, the checker or the builder need tee's review. A pull request can edit the gate itself, so its green embargo check is not the release audit.

## Open slots: who fills them, and how

| Release path | Filled by | Contract |
|---|---|---|
| `PUBLIC_TRAINING_DATA_MANIFEST.json`, `TRAINING_REGIONS.md` | `scripts/export_public_training_manifest.py` (on `main`), run on the final Stage 1 bank's `arm_s_bank_manifest.json` at the freeze | Commit its two outputs into this folder. Its rebuild text currently points to "the vesuvius-lab repository", which judges cannot open: it must name the release instead, and the check now flags that name. Raw CT bytes never appear; the check fails on embedded arrays or base64. |
| `scripts/fetch_and_build_training_data.py` | z-ROI and release workstream | Not written yet: the manifest says how to fetch each crop and rebuild each shard, but no script does it end to end. Set the entry's `source` in `RELEASE_FILES.json` to the real path when it lands. |
| `WEIGHTS.json` placeholders | the freeze (30 to 31 December) | Download URL, byte size, SHA-256, license, training-receipt hash and frozen inference-config hash of the submitted weights. The weights themselves are a release download, never a git file. |
| `LICENSE` copyright holder | tee | The team name or its members. |
| `docs/WRITEUP.md` placeholders (from `docs/submission_writeup_skeleton.md`) | freeze and audit | Written against the prize requirements; section 5 maps each rule to evidence. |
| `README.md` placeholders | freeze and dry run | Final inference command and output format, training reproduction commands, licenses, acknowledgements. |

Filled since the scaffold: `scripts/predict_z_roi.py`, `src/vesuvius_lab/ink3d_zroi_stream.py`, `tests/test_ink3d_zroi_stream.py` and `tests/test_torch_zroi_stream.py` (end-to-end CPU inference through the script) ship from `main`.

## Known release risks

1. **Internal references in shipped modules** (16 lines today): mentions of AGENTS.md and INVARIANTS.md, research-ledger ids, `D:\vesuvius_data` paths and this repository's name (in two User-Agent strings) in `ct_sampling.py`, `ink3d_firewall.py`, `ink3d_model.py`, `ink3d_paired_face.py`, `ink3d_pilot.py`, `ink3d_zroi_stream.py` and `storage.py`. Clean them at the source in the lab, so the lab and the release stay byte-identical. They are errors with `--final`.
2. **Training-data licensing is unresolved, and it blocks the release.** The prize asks for training data public under an open license. The 2023 Diamond Light Source scans (PHercParis4, PHerc1667, PHercParis2Fr47) are under EduceLab-Scrolls terms that forbid redistributing the data without written approval from Vesuvius Challenge. Pointing judges to the official download respects the redistribution limit but may not meet the open-license condition. tee decides: ask the organizers, or train without those scans.
3. **Cross-scan overlap evidence is missing, and it blocks the release.** The holdout manifest pins z-ranges in the Grand Prize volumes; a training region in another scan of the same scroll needs registration evidence that it does not image the reserved third. The write-up's rule table has a slot for it.
4. **The inference script applies a lab rule to everyone.** As on `main` (edaec25) it refuses PHerc0841 unless `--locked-final-eval-0841` is passed, and needs `--scroll-id` when the path does not name the scroll. It now reads the voxel size from the volume. The judges must be able to run the public script on any scroll, including unreleased data, with the volume and the weights. Sealing PHerc0841 is our evaluation rule, not the prize's: keep it in a lab entry point, or document the flag in the write-up.
5. **The trainer's import chain is long.** `ink3d_stage1_trainer.py` pulls in `ink3d_arm_s_data`, `surface_growth`, `ct_quality`, `prizes`, `catalog` and `storage`, so 17 package files ship for one model. Trimming those imports would shrink the release and its audit.
6. **The code reads `configs/gp_top_third_holdout.json` relative to its own source file**, so the release must be installed in editable mode. The README says so.
7. **The PyTorch pin is provisional**: 2.14.1, CPU and CUDA 12.6 builds. Change it to the version in the final training receipt and re-run `sh requirements/lock.sh` in this folder (it pins uv 0.11.32). CI installs only the CPU lock; the CUDA lock is checked statically. Confirm the CUDA install and inference in the 2 to 4 January dry run on a GPU that AGENTS.md permits (G4, H100 or A100). A run on a smaller card such as a 24 GB L4, to tell judges the minimum, needs tee's explicit exception to the top-tier rule.
8. **Figures** go through the build like every other file: add them to this folder (the lab `.gitignore` ignores `*.png`, so add a `!` exception for this folder), list them in `RELEASE_FILES.json`, and pin each in `BINARY_ALLOWLIST.json` with its SHA-256. A figure of a CT slab is scan data: use open-data scans only, and review each one like any other asset.
9. **Third-party notices** in `LICENSE`: confirm them against the final file list and against upstream's own LICENSE text (copyright line and year) before release.
10. **What the check cannot prove.** Paraphrased or short excerpts from private documents, and text inside images, pass the matching rules. Every shipped text gets an editorial read in the release audit.
11. **CI minutes.** The reproducibility job takes several minutes per qualifying pull request (CPU PyTorch, cached); check the account's included minutes before widening its triggers.

## Release day (8 to 9 January); each outward step needs tee's go

1. Final build from a clean lab checkout of the approved commit, with the three `--private-corpus` documents (command above). It must report no errors, and its receipt must name that commit.
2. Two-family blind release audit of the built tree, its receipt and the weights file itself, plus an editorial read of every shipped text.
3. In a fresh virtual environment, install the tree from `requirements/cpu.txt` and run `VESUVIUS_RELEASE_STRICT=1 python -m pytest -q`: no skips, no placeholders, end-to-end inference included.
4. tee creates the GitHub repository `vesuvius-3d-ink-submission` as private. In the built tree: `git init`, one commit, push. Clone it fresh (full history, never `--depth`) and run `python scripts/check_public_release_embargo.py CLONE --final --lab-root . --receipt TREE.build_receipt.json` with the same three `--private-corpus` documents: it proves every ref holds exactly the audited files and shares no history with this repository.
5. Upload the weights as a release asset. Download it signed out (`curl -L` with no token) and check its size and SHA-256 against `WEIGHTS.json`.
6. The repository's own CI (strict mode) passes on its default branch.
7. tee makes the repository public. Signed out: clone, install, run the tests, download the weights again and check the hash.
8. tee submits the Google Form: full name, email, team name (the team leader submits), the GitHub link, terms accepted.

A separate private repository is not needed before then. The first point where it helps is the minimal compliant package around 20 December, to run its CI in place; creating it is tee's call.
