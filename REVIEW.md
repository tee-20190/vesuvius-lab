# REVIEW.md — Code & PR Review Contract (`vesuvius-lab`)

Review diffs strictly for bugs, scientific/prize invariant violations, and `AGENTS.md` / `INVARIANTS.md` breaches. Ignore minor style nits.

## Hard Rejections (Block Immediately)
1. **Data / Weights in Git:** Any `.zarr`, `.tif`, `.pt`, `.safetensors`, `.npy`, or `.png` render outputs staged or committed in `C:\dev\projects\active\vesuvius` (all live in `D:\vesuvius_data` or cloud storage).
2. **Holdout & Tainted-Checkpoint Firewall (`$150K` 3D Ink):** Any access to or tuning on the reserved top-z third (`>= z_holdout_min` per `configs/gp_top_third_holdout.json` `5ba6f0d5`), sealed `PHerc0841`, or use of GP-tainted HN checkpoints (`argus_v2_step800`, `r3_v2_step600`, `*_q4_*`) in `$150K` 3D Ink evaluations.
3. **Prize Compliance & Anti-Pareidolia:** Any manual drawing/painting/unverified inpainting, missing off-surface negative controls, or unblinded letter claims.
4. **Colab & Storage Traps:**
   - Passing `--high-mem` on `G4`, `H100`, or `L4` (`colab-cli 0.8.0` bug -> HTTP 400).
   - Running CPU S3 crop-bank caching or CPU VC3D growth on GPU VMs instead of `CPU-hm`.
   - Installing PyTorch/CUDA onto `C:`, introducing `sys.path.insert` hacks, or omitting disk-space guards (`C: >= 15 GB`, `D: >= 50 GB`).
   - Stopping Colab VMs without SHA-256 verification of downloaded tarballs.
5. **Silent Drift & Privacy Leaks:** Missing training/benchmark receipts (resolved hyperparameters, seed, dataset SHA-256, uncensored raw metrics), `HOLD`-only uncalibrated gates, or `PRIVATE_INTERNAL` content leaking into `vesuvius-dec-open-source/`.

## Required Verification Evidence
- **Docs-only changes:** `git diff --name-only` + `uv run --no-sync ruff check .` + `uv run python scripts/render_research_index.py --check`
- **Code changes:** `uv run ruff check .` + `uv run pytest tests/test_stage1_runner.py -q` + targeted module tests (and full `uv run vesuvius-lab torch-env` `pytest -q` when touching shared core modules like `villa_reader.py`, `ct_sampling.py`, or `diverse_models.py`).
