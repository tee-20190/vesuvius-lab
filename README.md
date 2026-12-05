# `vesuvius-lab`

Cloud-first, verification-driven research workbench for the **Vesuvius Challenge** — currently focused on the **`$150,000` 3D Ink Detection Prize (`2027-01-10`)** via segmentation-free `<= 2.5 mm` paired-face 3D ink detection (`PairedFaceStudent3D`), backed by strict holdout firewalls and 2-family blind verification.

## Architecture Principles (`2026-12-04`)

- **Code vs. Data Separation:** Lightweight git repo in `C:\dev\projects\active\vesuvius`; all OME-Zarr caches, compact shard banks, Discord/GitHub intelligence databases, outputs, and checkpoints live in `D:\vesuvius_data` (enforced by `configs/storage.toml` and `vesuvius_lab.storage`).
- **Off-GPU Cloud Staging + Top-Tier Colab Ultra GPUs:** Compact `uint8/int8` shard banks are pre-staged on `CPU-hm` (`0.26 CU/hr`) and mirrored to `30 TB` Google Drive; training runs strictly on `G4` Blackwell / `H100` / `A100` (`scripts/colab_pipeline/job_stage1_paired_face.py`). Local Windows CPU PyTorch (`2.10.0+cpu`) runs directly from `D:\vesuvius_data\cache\uv_cpu_audit` via `uv run vesuvius-lab torch-env` (zero `C:` install).
- **Governance & Persistent Memory:** See [`AGENTS.md`](AGENTS.md), [`DIRECTION.md`](DIRECTION.md) (incl. the Repository Module Map), [`REVIEW.md`](REVIEW.md), and [`INVARIANTS.md`](INVARIANTS.md). Live experiment state is tracked in `D:\vesuvius_data\outputs\RESEARCH_INDEX.md` and `CURRENT_STATE.md`.

## Quickstart (`2026-12-04`)

```powershell
# 1. Verify C:/D: disk guards and data routing
uv run vesuvius-lab doctor

# 2. Run lazy-torch unit tests (zero PyTorch required)
uv run pytest tests/test_stage1_runner.py tests/test_ink3d_stage0_firewall.py -q

# 3. Activate D:-cached local CPU PyTorch and run Stage-1 PairedFaceStudent3D dry-test
uv run vesuvius-lab torch-env
uv run --no-sync python scripts/colab_pipeline/job_stage1_paired_face.py --dry-test

# 4. Query unified 90-day Discord + ScrollPrize/villa FTS5 intelligence vault
uv run --no-sync python scripts/sync_vesuvius_intel.py stats
uv run --no-sync python scripts/sync_vesuvius_intel.py search "dinovol" --organizer-only

# 5. Run two-tier anonymized blind convergence council (Workhorse tier: Opus 5.5 + GPT-6.2 Sol)
uv run --no-sync python scripts/run_frontier_council.py --help

# 6. Verify prize volume eligibility & holdout rules
uv run vesuvius-lab prize-check PHerc1203 20250820131727 --track grand_prize
```

## Baseline runner (Colab only)

Before starting a prize hunt, run `uv run vesuvius-lab prize-check` with the sample, volume and track. The older Colab runners carry eligibility rules from their recorded experiments. PHerc0846A and PHerc0846B received First Letters awards on November 24, 2026. [Official prize list](https://scrollprize.org/prizes)

1. `scripts/colab_villa_parity_check.py` loads all pinned checkpoints on Colab GPU and verifies FP32 + deployment FP16 activation parity (depth-fusion and logits) against pinned `ScrollPrize/villa@c8f3ba45`, plus exact deterministic replay on fixed synthetic inputs, before touching held-out data.
2. `scripts/colab_blackwell_baseline.py` runs the public `ink_9um` / `reader-v3` / `argus-v3` / `argus-v3-ik-clean` checkpoints over `configs/benchmarks/cross_scroll_v2` on Colab GPU, streaming surface volumes from S3 after verifying frozen S3 content inventories, clean git state, and `--parity-receipt`. It refuses to run on Windows; `--dry-run` verifies the freeze and prints the plan locally without PyTorch.

## Coverage ceiling (CPU, before any registered GPU run)

`scripts/u5_coverage_ceiling.py` runs the frozen retrieval evaluator's own projection and canvases with model support set to its maximum. Its coverage figures therefore bound what a registered GPU run can report, without reading CT, weights or predictions. The inputs and the three-way decision rule are sealed in `configs/evals/pherc0841_u5_coverage_ceiling/`; the script refuses to run unless that registration and the code are committed and every pinned digest matches.

```powershell
uv run --with "zarr>=3" python scripts/u5_coverage_ceiling.py
```

It also reports two diagnostics that never gate: how much coverage the evaluator's pixel rounding costs, and how far each reference grid node is from the nearest fitted surface.

## Known-writing sampling study (exploratory)

`scripts/colab_w040_sampling_study.py` reads the eight fitted pieces archived from the 2026-11-23 w040 run with the 17-layer model window placed four ways (one face depth per piece, that window swept in depth, the face per column as HerculeX finds it, and the published mesh's own depth) and scores each against the labels on the same pixels. The pieces' hashes, the settings and the reading stated in advance are in `configs/studies/w040_sampling_study/study.json`. It needs no HerculeX.

```powershell
# Workstation, CPU, no model: where each placement puts the window on the real pieces
uv run python scripts/colab_w040_sampling_study.py --geometry-only --pieces-dir D:/vesuvius_data/outputs/step1-w040-live/step1-w040-live --reference-cache D:/vesuvius_data/cache/stage1_reference
```

On Colab (CUDA), the whole study: `python scripts/colab_w040_sampling_study.py --pieces-zip step1-w040-live_report.zip`.

## Gap study (exploratory)

`scripts/colab_w040_gap_study.py` tests one fault in the Stage 1 read. That read zeroes a fitted piece's layer stack wherever another piece also covers the area (a mask meant for counting area once), and the detectors then normalize each tile on all of its voxels, blanks included. The study reads the same eight w040 pieces blanked and whole, with upstream normalization and with statistics over the sampled voxels only (`sampling_study.measured_normalize`), and reads the published surface under the pieces' own blanks as the control. What it expects is written in `configs/studies/w040_gap_study/study.json` before the run.

On Colab (CUDA): `python scripts/colab_w040_gap_study.py --pieces-zip step1-w040-live_report.zip`. `--dry-run` prints the plan anywhere.

## Blind reader pack (exploratory, no GPU)

`scripts/reader_pack.py` cuts blinded panels from renders that already exist and scores what fresh readers say about them. Sources, the selection rule and the scoring rule are in `configs/reviews/reader_dry_run_v1/pack.json`; every source file is pinned by SHA-256 and every mesh by content digest. Each reader gets two ZIPs in the `blind_review` bundle format: a synthetic canary, then the review. A reader is qualified when it passes the canary and scores known writing above its depth-reversed control often enough (exact sign test). The pack decides nothing about prizes.

```powershell
# What each reader would get; writes nothing
uv run python scripts/reader_pack.py build --plan
# Issue: reader folders under issue/, the sealed key under sealed/, and ISSUED.json
uv run python scripts/reader_pack.py build --run-id <run_id>
# Check a response against its ZIP (and grade it, for the canary). Does not open the key.
uv run python scripts/reader_pack.py check --run-dir D:/vesuvius_data/outputs/<run_id> --reader a --canary a_part1.json --verdict a_part2.json
# After every response is committed: open the key and score
uv run python scripts/reader_pack.py score --run-dir D:/vesuvius_data/outputs/<run_id> --verdict a=a_part2.json --verdict b=b_part2.json --canary a=a_part1.json --canary b=b_part1.json
```

Readers are fresh sessions that open only their own folder: a copy of `issue/reader_<name>/` outside the repo and the data root, on an NTFS drive (`C:\vesuvius_readers\<run_id>\reader_<name>`). `D:` is FAT32, which has no file permissions, so a reader app cannot sandbox a session there. The first issue is recorded in `configs/reviews/reader_dry_run_v1/ISSUED.json`.

## Sprint 3B Stage 1 runner (Colab only)

`scripts/colab_stage1_herculex.py` validates the HerculeX-to-inference path on known writing (`PHerc0139` w040). Inputs, the one HerculeX work unit, sampling settings, every acceptance tolerance, the reader rules and the external anchor procedure are sealed in `configs/stage1/herculex_pherc0139_w040_v6` before any candidate output exists.

```powershell
# Verify the Stage 1 seal and clean git state
uv run vesuvius-lab stage1-verify configs/stage1/herculex_pherc0139_w040_v6

# Print the plan locally (no PyTorch, no S3, no HerculeX). With --parity-receipt the receipt is verified
# strictly; the report lists what only the Colab runtime can check.
uv run python scripts/colab_stage1_herculex.py --stage-dir configs/stage1/herculex_pherc0139_w040_v6 --dry-run

# Re-measure the reference-only quantities the declaration was fixed on (CPU; published mesh, raw CT
# and published stack only; no fitted mesh, no ink model; caches about 1.5 GB of CT under D:\vesuvius_data)
uv run --with "zarr>=3" python scripts/stage1_reference_probe.py --stage-dir configs/stage1/herculex_pherc0139_w040_v6 --labels

# From the project checkout, set these paths to the issued bundle, run folder and custody folder.
$stage = "configs/stage1/herculex_pherc0139_w040_v6"
$run = "D:/vesuvius_data/outputs/<run_id>"
$bundle = "${run}_blinded_review.zip"
$custody = "D:/vesuvius_data/custody/<run_id>_CUSTODY"
$receipt = "$run/run_receipt.json"
# 0. Before any reader gets the ZIP: record the printed issuance digest (CUSTODY.json) in the anchor log.
# 1. Declare the readers before committing any verdict.
uv run vesuvius-lab verdict-roster $bundle reader-a reader-b --custody $custody
# 2. Check drafts as often as needed. Read-only: nothing is written or committed.
uv run vesuvius-lab verdict-validate $bundle reader-a-draft.json
# 3. Lock each declared reader's FINAL file. A committed verdict can never be replaced.
uv run vesuvius-lab verdict-commit $bundle reader-a.json --custody $custody
uv run vesuvius-lab verdict-commit $bundle reader-b.json --custody $custody
# 4. Close the ballot. The key stays closed; record the printed pre-unseal digest in the anchor log.
uv run vesuvius-lab verdict-seal $bundle --custody $custody
# 5. Decide from exactly the sealed ballot, citing the log record of the pre-unseal digest.
uv run vesuvius-lab stage1-advance $bundle reader-a.json reader-b.json --custody $custody `
    --pixel-receipt $receipt --stage-dir $stage --anchor "<reference to the pre-unseal record in the log>"
```

The run creates one custody folder, `<custody-dir>/<run_id>_CUSTODY`, outside the outputs. It holds the
only copy of the private decision signer, copies of the commitment and the sealed key, and `CUSTODY.json`,
the signed issuance statement. All review state stays in its `ledger/`: the signed roster, the committed
verdict bytes, the signed pre-unseal statement, the anchor record and the signed `advance_decision.json`.
Copies of the public ZIP or of the run receipt carry no state, and a copy of the signer cannot open a
ledger under a different issuance statement. A replayed `stage1-advance` returns the same signed bytes;
another anchor, verdict or receipt is refused rather than producing a second decision.
Exit code 0 means advance, 3 records a failed decision, and 2 means verification failed.

The external anchor is one predeclared log: the existing access-controlled operator chat with the
independent auditor and the user, each of whom keeps their own copy. The issuer records only two digests
there, and for each run id the first of each counts: the issuance digest before any reader gets the ZIP,
and the pre-unseal digest (which names the bundle, key, roster and every committed verdict digest) before
the key is opened. An RFC 3161 token or a time-stamped private issue can be added as evidence; neither is
required. The auditor checks a custody copy without the signer, read-only and offline:

```powershell
uv run vesuvius-lab stage1-anchor-verify $bundle --custody "<copy of the run's _CUSTODY folder>" `
    --issuance-sha256 "<first issuance record>" --pre-unseal-sha256 "<first pre-unseal record>"
```

This makes a second ballot detectable, not impossible. Whoever holds the signer can still clone the
custody folder or read the unencrypted key early. Every accepted custody folder carries the same issuance
statement, so a clone shows up only as a second, differing pre-unseal record in the log. The offline check
proves that the files match the digests; it cannot prove when a digest was recorded, that it was first, or
that the log is complete. That rests on the retained copies of the log. `blind_review.external_anchor` in
the sealed manifest gives the full procedure and its limits.

The run ends with a STAGE 1 CUSTODY block. It lists the reader ZIP, the commitment, the sealed key, the
custody folder, the signer, `<custody-dir>/<run_id>_CUSTODY.zip` (statement, commitment and key, never the
signer), the archive parts and the issuance digest. Download the custody ZIP and the signer file before the
Colab runtime ends, unpack the ZIP under `D:/vesuvius_data/custody/` and put the signer into that folder;
make no other copy. The run archive parts contain the sealed key: never give them to a reader. The v1
(`5cfa6b0`), v2 (`c36ee46`), v3 (`ffb3256`), v4 (`8bf174e`) and v5 (`5af0c58`) directories preserve the
historical audit baselines. An incomplete export returns a nonzero status and reports the original paths
and every completed archive part.

v6 differs from v5 only in the displacement statistic that `max_displacement_p` gates. v5 was sealed
and then rejected before any run: its fixed horizontal stripe boxes passed 6 of 64 cached w040 reference
panels, above the 5% per-pattern ceiling. v6 ranks the same exact integer score field `S` at
`T = min(S(0,0), median of S over the offsets [-r, r]^2)`, wrapping toroidally, with
`r = (min(H, W) + 128) // 256` (4 px at 1024 px). The median is the middle order statistic of the
`(2r + 1)^2` integer scores, never a float. The robust rank counts the offsets with `S >= T`, ties
included, and is never below the raw identity rank. Every threshold, label definition, gate, the reader
instructions, custody and the anchor procedure are those of v5. The runner writes `localization_scorer`
into the sealed key, and `stage1-advance` refuses a key scored under another version. Each ranked panel
reports the raw identity count and p, the robust count and p, and `alignment_radius`. A key without a
scorer (v5) is scored by the raw rank exactly as before. `blind_review.localization_derivation` records
how v6 was derived, including the v5 selection-timing correction. Dense, full-width, perfectly periodic
line layouts can still have low power with line boxes; region boxes do better there.

HerculeX runs from its own pinned checkout and locked interpreter in a fresh single-volume root (`src/vesuvius_lab/herculex_guard.py`, `herculex_driver.py`); meshes are rendered only after being written, hashed and reloaded (`tifxyz.py`). Everything that does not need the fit (seal, GPU match, HerculeX kernel preflight, reference pre-check, checkpoints, reference render gate) runs before it. The Colab setup and the resume rules are in the runner's docstring.

`tests/test_stage1_runner.py` executes the runner's `main()` end to end on stand-ins (synthetic CT, a stand-in HerculeX session and network), so its glue is exercised on the workstation; the real HerculeX fit and the real checkpoints run only on Colab.
