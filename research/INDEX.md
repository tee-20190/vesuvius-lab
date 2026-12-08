# Research index

_Generated from [ledger.jsonl](ledger.jsonl) by `scripts/render_research_index.py`. Do not edit by hand: append to the ledger and run the script._

81 entries from 2026-11-30 to 2026-12-07: 70 current and 11 superseded. 52 are marked `PRIVATE_INTERNAL` and must never leave this private repository.

For the short version, grouped by topic, read [FINDINGS.md](FINDINGS.md).

## Contents

1. [Dead ends: do not repeat](#dead-ends-do-not-repeat) (17)
2. [Results that held up](#results-that-held-up) (28)
3. [Blockers, traps and constraints](#blockers-traps-and-constraints) (14)
4. [Shipped tools and deliverables](#shipped-tools-and-deliverables) (9)
5. [Open ideas, not yet tested](#open-ideas-not-yet-tested) (2)
6. [Superseded entries](#superseded-entries) (11)

## Dead ends: do not repeat

Tested and failed. Do not spend on these again.

| ID | Date | Track | Title |
|---|---|---|---|
| [EXP-20261206-MAIN-046](#EXP-20261206-MAIN-046) | 2026-12-06 | prize_3d_ink | Overfit confirmation batch (CPU, 0 CU): MAIN-045's learning-rate lead does not hold up. On new crops, ink-only at lr 1e-3 ends at a held-out per-crop AUC of 0.64 and 0.69 (pre-registered bar 0.70; the same crops score 0.61 and 0.55 at random init), and 0.61 on PHerc0139; MAIN-045's 0.91 came from one crop, on which lr 3e-4 also climbs, peaking at 0.80 in a 450-step run |
| [EXP-20261205-MAIN-043](#EXP-20261205-MAIN-043) | 2026-12-05 | prize_3d_ink | Phase 1B blind visual read (0 CU, two hermetic readers on ink3d_blind_pack_20261205): no Phase 1B checkpoint (raw_final, ema, soup) is visibly sharper than Arm T on the known-answer or eval_clean targets, and neither reader saw stroke structure in any panel of any arm, so the Phase 1B stop rule's condition is not met |
| [EXP-20261202-MAIN-026](#EXP-20261202-MAIN-026) | 2026-12-02 | first_letters | Wave-15 PHerc0483B (0-pending, neg_z_down, det=+1) Unblinded Scoring -> CLEAN HARD KILL (0/5 2+2, 0/5 3+3) |
| [EXP-20261202-MAIN-021](#EXP-20261202-MAIN-021) | 2026-12-02 | prize_3d_ink | Scratch 732K 96^3 3D Ink Pilots V1 (~14 CU G4) & V1.1 (18.84 CU A100) + 0-CU Forensic Root Causes |
| [EXP-20261202-MAIN-018](#EXP-20261202-MAIN-018) | 2026-12-02 | dec_progress_prize | Dec Entry B (vesuvius-antiwarp-grow) CLEAN DROP via unanimous REVISE/HURT blind judge gate |
| [EXP-20261201-MAIN-013](#EXP-20261201-MAIN-013) | 2026-12-01 | first_letters | Wave-13 Option W13-A Twin 1-Shot unblinded scoring & PHerc0257 Cluster A raw-CT forensic closeout (HARD KILL) |
| [EXP-20261201-MAIN-011](#EXP-20261201-MAIN-011) | 2026-12-01 | dec_progress_prize | Dec Entry A (ScrollPrize/villa PR A1 84a749b & PR A2 4a2d6d0/12f29a64) CLEAN DROP + Permanent 2-Family Blind Release Gate |
| [EXP-20261130-MAIN-008](#EXP-20261130-MAIN-008) | 2026-12-01 | ml_detector | Cold-start 83K scratch Local3D x warm 34.55M 2.5D conjunction in 500 steps (coupled_r3_h1_v1) |
| [EXP-20261130-MAIN-007](#EXP-20261130-MAIN-007) | 2026-11-30 | paris4_title | PHerc. Paris. 4 Phase 1-4 full 5/5-archive inner-wrap title hunt (CLEAN-PARK) |
| [EXP-20261130-021](#EXP-20261130-021) | 2026-11-30 | chirality_orientation | Raw 2D single-slice continuous-wrap CT chirality fails on all 7 real scrolls (0/7 calls, 0 false positives) |
| [EXP-20261130-020](#EXP-20261130-020) | 2026-11-30 | paris4_title | PHerc. Paris. 4 top torn-edge continuation (3.22 mm2) & native 1.129 um faint-ink sweep |
| [EXP-20261130-006](#EXP-20261130-006) | 2026-11-30 | paris4_title | PHercParis4 180,094-vx inner-core student-v12A hotspot (16070,17614,49996) |
| [EXP-20261130-005](#EXP-20261130-005) | 2026-11-30 | orientation_physics | Fixed-annulus CT-only spiral chirality (without single-sheet tracing) |
| [EXP-20261130-004](#EXP-20261130-004) | 2026-11-30 | orientation_physics | Single-patch (<360 deg) dR/dtheta chirality on crushed scrolls |
| [EXP-20261130-003](#EXP-20261130-003) | 2026-11-30 | ml_detector | Further training of 64x64 v8in alone & domain-invariance heuristics |
| [EXP-20261130-002](#EXP-20261130-002) | 2026-11-30 | ml_detector | Frozen DinoVol v2 (260M 3D ViT) cross-scroll transfer |
| [EXP-20261130-001](#EXP-20261130-001) | 2026-11-30 | ml_detector | Standalone handcrafted CT physics veto (gap+dipole+roughness) |

<a id="EXP-20261206-MAIN-046"></a>

### EXP-20261206-MAIN-046: Overfit confirmation batch (CPU, 0 CU): MAIN-045's learning-rate lead does not hold up. On new crops, ink-only at lr 1e-3 ends at a held-out per-crop AUC of 0.64 and 0.69 (pre-registered bar 0.70; the same crops score 0.61 and 0.55 at random init), and 0.61 on PHerc0139; MAIN-045's 0.91 came from one crop, on which lr 3e-4 also climbs, peaking at 0.80 in a 450-step run

- **Date:** 2026-12-06 · **Track:** prize_3d_ink · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Claude thread (CPU, scratch diagnostic script running the trainer's model and loss unchanged; no repository code changed); predictions written and SHA-256-hashed before the first run
- **Corrects:** [EXP-20261205-MAIN-045](#EXP-20261205-MAIN-045)
- **Key metrics:** Follow-up of MAIN-045, whose ink-only lr 1e-3 run reached a held-out per-crop AUC of 0.908 on one crop (PHerc0814 val 0140, seed 20261205 anchor) against 0.594 at lr 3e-4. Predictions written at about 22:54Z on 2026-12-05 and hashed at 22:54:28Z (confirm\PREDICTIONS_SHA256.txt; both hashes re-checked at 03:09Z on 2026-12-06: unchanged); the first run started at 22:54:36Z, the last ended at 00:47:05Z on 2026-12-06 (the lane logs give times without dates). Setup as MAIN-045 (fresh init, the trainer's model and loss unchanged, 4 fixed 48^3 crops every step, AdamW with weight decay 0.01, clip 1.0, 2 threads); the seed sets both the crop anchors and the init; the new-seed runs hold out 6 anchors (PHerc0814 val 0140, PHercParis4 0040 and PHerc0139 w040 0148, each twice), of which 3 (seed 20261206) and 4 (seed 20261207) have >= 50 voxels of each class. Per-crop = mean AUC over those mixed held-out crops. The loop scores the held-out crops after that step's update: a held-out reading logged at step s before the last comes after s+1 updates, so the first comes after one update; the last row comes after all of them, since no update runs at the last step. Results as train l_ink drop; held-out l_ink first->last; per-crop AUC first reading -> end (best over the logged readings: 7 in the 150-step runs, 19 in C7); pooled at the end: C1 ink-only lr 1e-3 seed 20261206: 82.4%; 0.772->0.799; 0.604->0.642 (0.657); 0.524. C2 the same at lr 3e-4: 80.5%; 0.773->0.784; 0.612->0.452 (0.612); 0.496. C3 ink-only lr 1e-3 seed 20261207: 78.1%; 0.725->1.147; 0.606->0.685 (0.685); 0.493. C4 the same at lr 3e-4: 62.7%; 0.726->0.896; 0.594->0.550 (0.680); 0.462. C5 ink-only lr 1e-3 on the PHerc0139 set (train w040 0148, hold out w045 0164): 82.9%; 0.854->0.988; 0.444->0.607 (0.672); 0.582 (MAIN-045's lr 3e-4 run: 0.601). C6 full loss lr 1e-3, MAIN-045's crops: 78.4% (G at 3e-4: 54.2%); 0.710->0.790; held 0140 0.493->0.550 (0.550; G ended inverted at 0.272); 0.426. C7 ink-only lr 3e-4 for 450 steps, MAIN-045's crops: 83.2%; 0.712->0.505; held 0140 0.498->0.785 (0.801 at logged step 400), rising after the training loss flattened at about 0.12 (0.596 at step 150, 0.655 at 200, 0.720 at 250, 0.770 at 300); pooled 0.792. Measured after the batch, not pre-registered: the held-out crops at true random init (the same script, crops and seed with --steps 0, so no update runs; each run's step-0 training loss, scored before any update, matches to 5 decimals; confirm\init0): per-crop 0.612 (seed 20261206), 0.551 (seed 20261207), 0.418 (PHerc0139 set) and 0.495 (MAIN-045's crops, held 0140); held-out l_ink 0.773, 0.726, 0.856 and 0.714; pooled 0.420, 0.517, 0.409 and 0.342. Single held-out crops in the ink-only lr 1e-3 runs (C1, C3, C5) end between 0.58 and 0.77 (C6, the full loss at 1e-3, ends at 0.55 on its one crop); the four other PHerc0814 val 0140 anchors score 0.58, 0.67, 0.62 and 0.62. Pre-registered checks: C1 per-crop >= 0.70 and >= C2 + 0.10 FAILED (0.642; +0.19 over C2); C3 the same FAILED (0.685; +0.14 over C4); C5 w045 >= 0.70 FAILED (0.607); C6 train l_ink falls more than G's 54% HELD (78.4%); C6 held 0140 >= 0.60 FAILED (0.550); C7 held 0140 >= 0.75 once train l_ink flattens HELD (train l_ink about 0.12 from step 200; the held-out crop first logs above 0.75 at step 300, 0.770, and peaks at 0.801 at step 400). Reading by the rules written beforehand: not confirmed (both seeds and PHerc0139 miss the bar; C3 is not below 0.65, so this is the 'mixed' case: report the numbers and do not act on the learning rate alone; the 'closed' case needed both seeds below 0.65). By the same rules, C7 reaching 0.75 means the 3e-4 runs were under-trained on that crop, not wrongly stepped. MAIN-045's 0.91 came from one crop: with more training, lr 3e-4 also climbs on it (peaking at 0.80 at logged step 400 and ending at 0.785; no logged reading reaches 0.91), while the held-out l_ink averaged over all held-out crops falls (C7 0.71->0.51). On the new crops, 150 steps at lr 1e-3 fit the training crops (train l_ink down 78-82%) and move the held-out per-crop mean from 0.61 to 0.64 (C1) and from 0.55 to 0.69 (C3) over random init, while the held-out loss rises (C1 0.77->0.80, C3 0.73->1.15): some ranking transfers, under the bar (C3's pooled AUC, which mixes crops of different ink prevalence, fell from 0.517 at random init to 0.493). These runs do not show why. MAIN-045's points 1 to 4 stand (no structural block; the true normal does not help; the full loss slows the ink fit; about 0.60 held-out at the trainer's lr in 150 steps).
- **Rule it set:** The dead end is acting on MAIN-045's 0.91 as a learning-rate lead: do not raise the Stage-1 learning rate on its strength, since no lr 1e-3 run on new crops or seeds reached the pre-registered 0.70 bar. C7 met its own bar, which reads as under-training at 3e-4 on that one crop; longer runs were not tested on other crops. MAIN-045's other readings stand. Score fixed-crop overfit tests by the per-crop AUC over several held-out anchors, and report beside it the held-out value at random init, scored before the first update (0.61 and 0.55 on the two new crop sets here; this loop's first logged reading comes after one update). The data and label reading of MAIN-041 stays the leading explanation of the flat ink loss; these runs did not test it. These runs trained on PHerc0139 crops as a throwaway diagnostic; no model was kept or benchmarked.
- **Evidence:**
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\DIAGNOSIS.md`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\confirm_predictions.txt`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\PREDICTIONS_SHA256.txt`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\run_confirm.sh`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\summarize_confirm.py`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\results\confirm_summary.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\results\SHA256SUMS.txt`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\init0\run_init0.sh`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\init0\SHA256SUMS.txt`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\scripts\ink_torch_diag_as_run.py`

<a id="EXP-20261205-MAIN-043"></a>

### EXP-20261205-MAIN-043: Phase 1B blind visual read (0 CU, two hermetic readers on ink3d_blind_pack_20261205): no Phase 1B checkpoint (raw_final, ema, soup) is visibly sharper than Arm T on the known-answer or eval_clean targets, and neither reader saw stroke structure in any panel of any arm, so the Phase 1B stop rule's condition is not met

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Opus 5.5 thread (keyholder: launched the readers and scored them, never viewed a panel) + blind readers: Claude CLI (Opus 5.5 medium, zero tools) on reader_a and Codex CLI (GPT-6.2 Sol medium, shell/code mode/image viewer/sub-agents off) on reader_b
- **Key metrics:** Readers: each a fresh process given only its own folder's README, PROMPT, verdict template and 144 panels in one message; Claude's start event listed 0 tools and 0 MCP servers, Codex made 0 tool calls; 57 s and 112 s; both verdicts complete (144/144 integer ratings, assignment id echoed). Harness check first: 144 synthetic numbered images read 144/144 at the right ids by both CLIs, canary file outside the folder unreadable (NO_ACCESS). Panels scored 2-3 (stroke structure/letters): 0/144 for each reader, including Arm T on PHerc0846B_apanta and PHerc0211_crop1711; letters named: none. Recto means (score/sharpness): Claude Arm T 0.67/0.89, every Phase 1B arm 0.00/0.00 (all 108 Phase 1B panels rated 0/0); Codex Arm T 0.67/1.00, every Phase 1B arm 0.67/1.33. Controls: Claude Arm T recto 6/9 score 1 vs Arm T controls 0/9; Codex controls equal recto means for every arm, and its Phase 1B bleed slabs rate higher than recto (verso 0.78/1.56, wrap 1.00/2.00). Paired recto sharpness, Phase 1B minus Arm T (better/tied/worse, identical for all three checkpoints): known_answer Claude 0/0/2, Codex 1/0/1; eval_clean Claude 0/0/2, Codex 0/0/2; transfer_lower23 Claude 0/1/4, Codex 5/0/0; all 9 Claude 0/1/8 (mean -0.89), Codex 6/0/3 (+0.33). On known_answer + eval_clean: 7 of 8 reader-target pairs worse, 1 better.
- **Rule it set:** The stop rule is tee's call; the read gives it no case for Phase 1C on these checkpoints (consistent with EXP-20261205-MAIN-041: ink head learned a global negative bias, volumes < 0.47). Panels of 128 px (~1.2 mm) at ROI 256 show no letter-level structure even for Arm T on the known-answer patches, so a future visual gate needs larger windows (bigger ROI or stitched crops) to show a letter-level gain. Hermetic blind reads: use reads/tools/blind_read.py (Claude: -p --safe-mode --restricted --strict-mcp-config --no-session-persistence --tools '' with stream-json base64 images, each after its panel id; Codex: exec -s read-only --ignore-user-config --ignore-rules --ephemeral -c agents.enabled=false -c web_search=disabled, --disable shell_tool unified_exec view_image code_mode_host multi_agent and the other tool features, -i images in panel order); both CLIs took 144 images in one request. Run the synthetic test (make_synthetic.py) after any CLI upgrade.
- **Evidence:**
  - `D:\vesuvius_data\outputs\ink3d_blind_pack_20261205\reads\READ_REPORT.md`
  - `D:\vesuvius_data\outputs\ink3d_blind_pack_20261205\reads\SCORE.json`
  - `D:\vesuvius_data\outputs\ink3d_blind_pack_20261205\reads`
  - `C:\vesuvius_readers\ink3d_blind_pack_20261205\reader_a\verdict.json`
  - `C:\vesuvius_readers\ink3d_blind_pack_20261205\reader_b\verdict.json`

<a id="EXP-20261202-MAIN-026"></a>

### EXP-20261202-MAIN-026: Wave-15 PHerc0483B (0-pending, neg_z_down, det=+1) Unblinded Scoring -> CLEAN HARD KILL (0/5 2+2, 0/5 3+3)

- **Date:** 2026-12-02 · **Track:** first_letters · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm + 2-Family Blind Readers (Claude Fable 5.2 + Codex Astra 6.2)
- **Supersedes:** [EXP-20261202-MAIN-022](#EXP-20261202-MAIN-022)
- **Key metrics:** Both isolated readers 100% calibrated on C:\vesuvius_readers\wave15_20261202\ (ANSWER_KEY 92e6a6e8): 8/8=3 PHerc0846B positive anchors (4/4 Claude, 4/4 Codex), 0/30>=2 controls (10/10 blank=0, 8/8 rev<=1, 6/6 shuf=1, 6/6 adhesion-HN=1; cumul W1-15 0/184 controls, 0/22 adhesion-HN). PHerc0483B 5 spatially distinct leads (up to 4.845x Gate-2): 0/5 3+3, 0/5 2+2 — md01_r4096_c1536 (1+2), md02_r2048_c2048 (1+1), md05_r1536_c0 (1+1), md06_r3072_c4096 (1+1), md09_r4096_c4096 (1+1). Staged at 0 extra GPU CU from 23.6h SHA-checkpoint (26ed87b1).
- **Rule it set:** CLEAN HARD KILL on PHerc0483B (0 further CU, no expansion). Skip all FL-only scrolls (0483A, 0490A/B, 0175B); keep 100% focus on 3D Ink KA-3D + dual FL+GP 0-pending scrolls only (PHerc0813 CT #1 -> PHerc0125).
- **Evidence:**
  - `C:\vesuvius_readers\wave15_20261202\reader_claude\verdict.json`
  - `C:\vesuvius_readers\wave15_20261202\reader_codex\verdict.json`
  - `D:\vesuvius_data\outputs\w15_pherc0483b_20261202\wave15_blind_pack_keys\ANSWER_KEY.json`

<a id="EXP-20261202-MAIN-021"></a>

### EXP-20261202-MAIN-021: Scratch 732K 96^3 3D Ink Pilots V1 (~14 CU G4) & V1.1 (18.84 CU A100) + 0-CU Forensic Root Causes

- **Date:** 2026-12-02 · **Track:** prize_3d_ink · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (focus-eng + colab-ops + auditor)
- **Corrected by:** [EXP-20261205-CLAUDE-002](#EXP-20261205-CLAUDE-002) (read it together with this entry)
- **Key metrics:** V1 (80255355) & V1.1 (fcc6f603, 0/88 holdout violations) both hit chance on PHerc0139 (0.4084/0.3948; 0.4300/0.4721 vs 0.4671) and PHerc0814-val (0.4055/0.3998 vs 0.3911; B nulls 0.480/0.532 > primary) despite Arm B geometry converging (l_n 0.516->0.067). 0-CU forensics (7d4f3b3a, c5b1870d) proved: 56-block memorization (0.90-0.96 seen AP -> chance 1.5mm away), 44.6% normal drift, PHerc0009B [-5,-8] UV shift, 84.13% bright neighbor wraps mislabeled recto=0 (crushing h*k<0.5), 80% A100 time wasted on CPU S3 caching, 15/28 overlapping val boxes (14.9 mm2)
- **Rule it set:** NEVER train tiny scratch 3D U-Nets on ~56 blocks or spend top-tier GPU time on CPU S3 crop-caching; do not let noisy 14.9 mm2 V2.0 kill gates stop the $150K track. Build KA-3D (Arm T in-crop surface -> clean stock reader-v3/v4/argus-v3-ik-clean -> Arm S 5,000+ CPU-cached blocks + Frag1 continuous IR + PHerc0257 real blanks).
- **Evidence:**
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\pilot_v1\gpu_harvest\PILOT_V1_RESULTS.json`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\pilot_v1_1\gpu_harvest\PILOT_V1_RESULTS.json`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\pilot_v1_1\V1_1_FORENSIC_DIAGNOSIS_AND_V2_PLAN.md`

<a id="EXP-20261202-MAIN-018"></a>

### EXP-20261202-MAIN-018: Dec Entry B (vesuvius-antiwarp-grow) CLEAN DROP via unanimous REVISE/HURT blind judge gate

- **Date:** 2026-12-02 · **Track:** dec_progress_prize · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm + 2-Family Blind Judge Gate (Codex Astra 6.2 + Claude Fable 5.2)
- **Supersedes:** [EXP-20261201-MAIN-017](#EXP-20261201-MAIN-017), [EXP-20261130-014](#EXP-20261130-014), [EXP-20261130-MAIN-002](#EXP-20261130-MAIN-002), [EXP-20261130-013](#EXP-20261130-013)
- **Key metrics:** Full 3-seed live VC3D-17502fd harvest (4c1d8738, manifest 05118dc6) returned unanimous REVISE/HURT from isolated Codex (2/2/1/0) + Claude (1/1/1/1): real export certification manifest bug, 3 plain stock B0 runs intersected (2.91/9.21 cm2) matched/beat certified pruning (2.46/9.37 cm2) at 50-60% compute, recto_bias=0 everywhere, 7,364 components on 0846B, 41k-line wrapper bloat; 0 GitHub pushes, 0 PRs, 0 reputation damage
- **Rule it set:** CLEAN DROP Entry B as a Dec $20K Progress Prize submission (never build 40k-line wrappers or ship without downstream operator gain). Keep the 2-Family Blind Release Firewall permanent.
- **Evidence:**
  - `C:\vesuvius_readers\entry_b_judge_gate_20261201\reviewer_codex\REVIEW.md`
  - `C:\vesuvius_readers\entry_b_judge_gate_20261201\reviewer_claude\REVIEW.md`

<a id="EXP-20261201-MAIN-013"></a>

### EXP-20261201-MAIN-013: Wave-13 Option W13-A Twin 1-Shot unblinded scoring & PHerc0257 Cluster A raw-CT forensic closeout (HARD KILL)

- **Date:** 2026-12-01 · **Track:** first_letters · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + focus-eng + auditor + coordinator)
- **Key metrics:** 4/4 stateless readers 100% calibrated (receipt 57db5a6a): 16/16=3 PHerc0846B anchors, 0/46>=2 blank/rev/shuffled (cumul W1-13 0/154), 0/12>=2 adhesion-HN decoys incl. PHerc0257_hero08 (cumul 0/16). PHerc0191 (hero02/md03/md04): 0/3 2+2, 0/3 3+3 (1+2,1+2,1+1) -> HARD KILL. PHerc0257 Cluster A (hero01/ca01/ca03/ca04): 16/16=2 (8/8 2+2, 0/16=3, Fisher p=1.49e-16, zero 0/180 deg split) + zero-CU raw-CT forensic proof (0936508e, 084babd4): intact ~2 cm delaminated pocket inside crushed/fused papyrus (49-53% adhesion), NOT cracks/mineral/adhesion, yet 99.5%-99.7% of all four 26.5-41.7 cm2 uncut sheets is blank with 0 multi-line Greek column
- **Rule it set:** Honor preregistered WAVE13_STATS §5.9 HARD KILL for current-detector GPU spend on BOTH PHerc0191 and PHerc0257 Cluster A (0 further CU; archive PHerc0257 Cluster A strictly as a clean intact-pocket sub-threshold 2+2 lead only for materially stronger future modalities); keep 100% First Letters GPU capacity on the 11-alive-scroll Global Atlas.
- **Evidence:**
  - `D:\vesuvius_data\outputs\w13a_twin_1shot_20261130\wave13_blind_pack_keys\WAVE13_UNBLINDED_SCORING_RECEIPT.json`
  - `D:\vesuvius_data\outputs\w13a_twin_1shot_20261130\pherc0257_forensic_verdict.json`
  - `D:\vesuvius_data\outputs\w13a_twin_1shot_20261130\pherc0257_cluster_a_raw_ct_forensic.png`

<a id="EXP-20261201-MAIN-011"></a>

### EXP-20261201-MAIN-011: Dec Entry A (ScrollPrize/villa PR A1 84a749b & PR A2 4a2d6d0/12f29a64) CLEAN DROP + Permanent 2-Family Blind Release Gate

- **Date:** 2026-12-01 · **Track:** dec_progress_prize · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (User + 2-Family Blind Maintainer Gate: Codex Astra 6.2 Max + Claude Fable 5.2 Max)
- **Key metrics:** PR A1 collided with open #2664 + weak visual proof; PR A2 v1 & v2 returned unanimous REVISE/HURT across 2-family blind maintainer review (Codex + Claude: manufactured post-hoc use case outside real transfer.py, Windows vc_reader shim, upstream transfer --label-canvas-offset already exists); 0 GitHub pushes, 0 PRs opened, 0 reputation damage
- **Rule it set:** CLEAN DROP Entry A (do NOT revive PR A1/A2). PERMANENT RELEASE FIREWALL: every future public PR or prize submission MUST pass an isolated 2-Family Blind Maintainer/Judge Review Gate (fresh Codex + Claude sessions, unanimous SHIP + HELP, real target-platform binary verification, zero manufactured demos) before any public push.
- **Evidence:**
  - `C:\vesuvius_readers\pr_review_a2_20261201`
  - `C:\vesuvius_readers\pr_review_a2_v2_20261201`
  - `D:\vesuvius_data\outputs\campaign_ops_20261130\PRIZE_OPS_LAUNCH_AND_ATLAS_PLAN.md`

<a id="EXP-20261130-MAIN-008"></a>

### EXP-20261130-MAIN-008: Cold-start 83K scratch Local3D x warm 34.55M 2.5D conjunction in 500 steps (coupled_r3_h1_v1)

- **Date:** 2026-12-01 · **Track:** ml_detector · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (detector-v2 + colab-ops + auditor)
- **Key metrics:** main@13c9ea9, 282/282 tensors updated, 0 bugs; hit all 3 pre-registered kills: local_macro_auc=0.5303 (<0.70, loss_h1_local flat 1.123->1.057, sigma(a)~0.356), unseen PHerc0814=0.9203 (<0.925, recall@0.50 0.741->0.252), tp_ret=0.8398 (<0.90), unseen PHerc0846B fwd@0.50 collapsed 31x (0.1268->0.004077), context-only PHerc0826_z6700 worsened 2.45%->5.77%; Command B aborted saving ~60 min L4; SHAs eb50c10a, 33016e61, d3998d0f
- **Rule it set:** NEVER pair a cold-start tiny scratch Local3D branch with a converged 2.5D context backbone in 500 steps (multiplicative 0.5x recall collapse + dynamic_bg_weight/grad-clip deadlock). Require standalone pre-converged 3D (AUC>=0.85) or apply X' directly to 2.5D.
- **Evidence:**
  - `D:\vesuvius_data\outputs\detector-ml-v2-20261130\COUPLED_H1_V1_POSTMORTEM.md`
  - `D:\vesuvius_data\outputs\detector-ml-v2-20261130\colab_runs\COUPLED_R3_H1_V1_HARVEST_RECEIPT.json`

<a id="EXP-20261130-MAIN-007"></a>

### EXP-20261130-MAIN-007: PHerc. Paris. 4 Phase 1-4 full 5/5-archive inner-wrap title hunt (CLEAN-PARK)

- **Date:** 2026-11-30 · **Track:** paris4_title · **Status:** FALSIFIED_DEAD_END · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm (colab-ops + focus-eng + auditor + coordinator)
- **Key metrics:** 5/5 archives verified (f67aa3f1); 5753_0 col-2 anchor crisp OYI 22.0-29.3% R vs 0.00% V, but 0 multi-letter Greek title strokes across all 404 newly harvested chunks Z[0:75784] (dz=6-182 mm) at 9.6/4.8/2.258 um on 5753_-4..-7 & w010-027; all >1.5% spikes falsified as 5753_0 60-114 um bleed-through, mineral blister (5753_-4 c010), or fiber seams (5753_-5 c008); coordinator visually verified top-6 contact sheet (213958dc) & triage report (ff7745b3)
- **Rule it set:** CLEAN-PARK PHerc. Paris. 4 (0 further GPU CU under <=7.5 CU cap); do not re-scan segmented 5753_-4..-7 or w010-027. Caveat: unsegmented inner core R<2.3 mm and outer cover verso remain physically untested.
- **Evidence:**
  - `D:\vesuvius_data\outputs\paris4_title_hunt_20261130\phase1_completion\PARIS4_PHASE1_4_HARVEST_RECEIPT.json`
  - `D:\vesuvius_data\outputs\paris4_title_hunt_20261130\phase1_completion\triage_report.json`
  - `D:\vesuvius_data\outputs\paris4_title_hunt_20261130\phase1_completion\paris4_phase1_top6_contact_sheet.png`

<a id="EXP-20261130-021"></a>

### EXP-20261130-021: Raw 2D single-slice continuous-wrap CT chirality fails on all 7 real scrolls (0/7 calls, 0 false positives)

- **Date:** 2026-11-30 · **Track:** chirality_orientation · **Status:** FALSIFIED_DEAD_END · **Scope:** PUBLIC_SAFE
- **By:** Codex R3 (GPT-6.2 Astra)
- **Key metrics:** Passed zero-pitch phantom (0.00 px/turn, 15 closed contours, 0 false calls) & 2:1/3:1 crushed spirals, but 0 certified full turns across 70 primary slices on all 7 public scrolls (longest raw ridges: Paris4 332.3 deg, 0139 269.7 deg, 1667 265.5 deg, 172 258.9 deg, 0846B 216.2 deg [280.6 deg L3 3-slice median, 225.8 deg L2], 0814 214.4 deg, 0211 195.8 deg); visual check confirms 2D ridges terminate at inner-core pinch/adhesion tangles; SHA 024fdcc5
- **Rule it set:** Book closed on 2D single-slice CT-only chirality: resolving PHerc0846B and other scrolls requires 3D multi-turn >=360-deg surface tracing (6/6=100% in EXP-20261130-005) or Neon Engine A 3D foliation.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\paris4-title-hunt\results\public_slice_wrap_chirality_benchmark.json`
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\embargo_audit_codex_r3.json`

<a id="EXP-20261130-020"></a>

### EXP-20261130-020: PHerc. Paris. 4 top torn-edge continuation (3.22 mm2) & native 1.129 um faint-ink sweep

- **Date:** 2026-11-30 · **Track:** paris4_title · **Status:** FALSIFIED_DEAD_END · **Scope:** PUBLIC_SAFE
- **By:** Codex R3 (GPT-6.2 Astra)
- **Key metrics:** 3.221705 mm2 verified new top-edge area (1,402 complete faces across 5753_-4..-7; 5753_-7 reached Z=73,367.87; last L3 material Z=74,032; sheet identity lost before Z=75,783); native 1.129 um morphological topography failed letter-level control on col.-2 (held-out ROC-AUC 0.5879, PR-AUC 0.3683, r=0.1587; sparse survey r=0.0812); dense remeasurement of all 4 top core/trailing windows gave negative sparse-to-dense correlation (strongest core Z=51,512-52,716 r=-0.5076); 0 legible titles; ruff 0, 273 passed, EMBARGO PASS (164 files), SHA 62e4bd7f
- **Rule it set:** Reinforces CLEAN-PARK on PHerc. Paris. 4 (0 further GPU CU); do not chase naive 1.129 um single-sheet morphological topography for faint-ink discovery — use crackle/burnishing (Neon Engine B) or coupled 3D+2.5D context (GPT-6 Pro H1).
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\paris4-title-hunt\results\phase4_moonshot_title_verdict.json`
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\embargo_audit_codex_r3.json`

<a id="EXP-20261130-006"></a>

### EXP-20261130-006: PHercParis4 180,094-vx inner-core student-v12A hotspot (16070,17614,49996)

- **Date:** 2026-11-30 · **Track:** paris4_title · **Status:** FALSIFIED_DEAD_END · **Scope:** PUBLIC_SAFE
- **By:** Codex
- **Key metrics:** Unwrapped 14.42 mm2 clean sheet on CPU (0 CU; 5753_0 pos-ctrl r=0.599); diffuse cloud over diagonal fibers + mineral blob, 0 Greek strokes, 1.129um corr +0.079/+0.099/-0.002; 1351-vx dual-scan 0/294 overlap; SHA 6f96da39
- **Rule it set:** Do NOT spend heavy GPU CU chasing student-v12A inner-core mineral blobs; keep Paris4 strictly within <=7.5 CU negative-search cap.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\paris4-title-hunt\results\phase3_core_hotspot_verdict.json`

<a id="EXP-20261130-005"></a>

### EXP-20261130-005: Fixed-annulus CT-only spiral chirality (without single-sheet tracing)

- **Date:** 2026-11-30 · **Track:** orientation_physics · **Status:** FALSIFIED_DEAD_END · **Scope:** PUBLIC_SAFE
- **By:** Codex
- **Key metrics:** 0 calls, 7/7 abstentions on live rolls (PHerc0846B 95% CI [-29.18,+33.10]); closed-wrap zero-pitch phantom gives >14 px/turn fake pitch; SHA d86d2ef4
- **Rule it set:** NEVER use fixed-radius CT rings for chirality (sheet-switching bias). Require continuous >=360 deg single-sheet loops.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\paris4-title-hunt\results\public_ct_chirality_benchmark.json`

<a id="EXP-20261130-004"></a>

### EXP-20261130-004: Single-patch (<360 deg) dR/dtheta chirality on crushed scrolls

- **Date:** 2026-11-30 · **Track:** orientation_physics · **Status:** FALSIFIED_DEAD_END · **Scope:** PRIVATE_INTERNAL
- **By:** Director
- **Key metrics:** 10/11 alive scrolls flip dR/dtheta sign within-scroll (96 patches; elliptical crush +-500-1500 vx/rad swamps ~5-10 vx/rad pitch); SHA bc7fe0b7
- **Rule it set:** NEVER lock pos_z_down vs neg_z_down from <360 deg patches; require >=360 deg single-sheet tracing or GPT-6 Pro 2x24 split-half blinding.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\PRIVATE_ORIENTATION_AND_BLOCKSHUFFLE_AUDIT.md`

<a id="EXP-20261130-003"></a>

### EXP-20261130-003: Further training of 64x64 v8in alone & domain-invariance heuristics

- **Date:** 2026-11-30 · **Track:** ml_detector · **Status:** FALSIFIED_DEAD_END · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm
- **Key metrics:** 64x64 caps at noisy 21px mosaics (25.7x slower than argus_v2); GRL/V-REx/GroupDRO/Fishr/entropy-TTA/clDice killed
- **Rule it set:** Keep harvested v8in_q4_s500 (17284184) strictly as orthogonal veto (rho=-0.0132, 102.36x product w/ argus_v2, 0/4 W1 FP); do not retrain 64x64 alone.
- **Evidence:**
  - `D:\vesuvius_data\outputs\SESSION_HANDOFF_20261130.md`

<a id="EXP-20261130-002"></a>

### EXP-20261130-002: Frozen DinoVol v2 (260M 3D ViT) cross-scroll transfer

- **Date:** 2026-11-30 · **Track:** ml_detector · **Status:** FALSIFIED_DEAD_END · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm
- **Key metrics:** Double-LOSO Task2=0.6899 vs shuffled=0.8472 (net=-0.1574, pure scroll-ID bias); Paris4 Task1=0.5050; SHA a72324db
- **Rule it set:** Permanently retired. Do not spend CU on frozen DinoVol v2 (and DinoVol v3 is holdout-contaminated/blocked).
- **Evidence:**
  - `D:\vesuvius_data\outputs\SESSION_HANDOFF_20261130.md`

<a id="EXP-20261130-001"></a>

### EXP-20261130-001: Standalone handcrafted CT physics veto (gap+dipole+roughness)

- **Date:** 2026-11-30 · **Track:** ml_detector · **Status:** FALSIFIED_DEAD_END · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm
- **Key metrics:** Double-LOSO a_G=0, a_D=0 on all folds; univariate AUCs 0.385-0.554 (chance); SHA 50c93951
- **Rule it set:** NEVER use standalone handcrafted CT physics as a hard veto (diagnostics only).
- **Evidence:**
  - `D:\vesuvius_data\outputs\SESSION_HANDOFF_20261130.md`

## Results that held up

Verified results we build on.

| ID | Date | Track | Title |
|---|---|---|---|
| [EXP-20261207-RULES-001](#EXP-20261207-RULES-001) | 2026-12-07 | prize_rules | Dec 7 Binding Rule Unlocks: @Paul 'yes' Unlocks 2027 Grand Prize Branch A (Other-Scroll 2.4 um Models on PHerc0211) + ScrollPrize/villa PR #2912 (7b71d139) Codifies CC BY-NC 4.0, DINOVOL/ATLAS-15k/reader-v3/v4/ink_9um/m7 Clearances & Inference-Only 2.5 mm |
| [EXP-20261205-SWEEP-001](#EXP-20261205-SWEEP-001) | 2026-12-05 | prize_3d_ink | Dec 5 Read-Only Discord Intel Sweep (+468 msgs -> 12,452 total): Official scrollprize/stos 25.57M 3D Ink Baseline + 4 New Paul Rule Unlocks (Umbilicus, Inference-Only 2.5mm, Within-Crop Upsampling, Specifiable Slab Thickness) |
| [EXP-20261204-MAIN-037](#EXP-20261204-MAIN-037) | 2026-12-05 | prize_3d_ink | Phase 0 Repo Reset + Phase 1A (0.00 GPU CU, main@1d2ed4a): 208/208 det=+1 Signed Stage-1 Bank (60 Reversed Paris4 Shards Fixed), Firewall Reconciliation & PairedFaceStudent3D Trainer Verified |
| [EXP-20261204-MAIN-036](#EXP-20261204-MAIN-036) | 2026-12-04 | strategy_governance | 100%-Coverage 90-Day Discord Synthesis (11,899/11,899 Msgs, 0.00 GPU CU) & Direct Delta Audit Catching 4 Live Stage-1/Dec-$20K Risks |
| [EXP-20261203-MAIN-035](#EXP-20261203-MAIN-035) | 2026-12-04 | strategy_governance | Full 90-Day Sanctioned Vesuvius Discord History Sweep (11,899 Unique Messages, 258/258 Threads, 0 Missing Fields) & Unified FTS5 Source of Truth |
| [EXP-20261203-MAIN-034](#EXP-20261203-MAIN-034) | 2026-12-03 | ink3d_stage0_and_bank_staging | Stage-0 0-GPU-CU Falsification Complete + 75x Fast 256^3 Rasterizer + Verified 208-Shard (3.04 GiB) Stage-1 Bank Built on CPU-hm (0.52 CU) & Mirrored to 30 TB Drive |
| [EXP-20261203-MAIN-033](#EXP-20261203-MAIN-033) | 2026-12-03 | strategy_governance | Dec 3 Morning Sanctioned Discord + GitHub Sweep (406 Discord / 150 GitHub) & Parallel Stage-0 Readiness Audit — Zero Rule Changes, #robots 27/28 Resolved, Zero rvsf-9um Collisions |
| [EXP-20261203-MAIN-032](#EXP-20261203-MAIN-032) | 2026-12-03 | strategy_governance | Phase B Blind Convergence UNANIMOUS CONVERGED_GO (main@b87fd10, 0.00 CU/hr): Compact Paired-Face 3D Student + Verbatim z-ROI Submission Mechanics + Bounded <=50 CU Pilot |
| [EXP-20261202-MAIN-028](#EXP-20261202-MAIN-028) | 2026-12-03 | prize_3d_ink | KA-3D Arm T Audited A100 Proof (6ee18ba0, ~12.1 CU, 0 Mesh, 0 Train): Real 3D Ink Localization on PHerc0846B (+0.525 AP) & GP PHerc0211 (4.12x Prev), Visual Blur & z_shuffled ROI Bug Diagnosed |
| [EXP-20261202-MAIN-025](#EXP-20261202-MAIN-025) | 2026-12-02 | prize_3d_ink | KA-3D Arm T (Teacher-in-the-Crop, main@63b71feb) 0-CU Raw-Cube Breakthrough on PHerc0846B (AP=0.8212, +0.434 lift, 0 external mesh) |
| [EXP-20261202-MAIN-024](#EXP-20261202-MAIN-024) | 2026-12-02 | prize_3d_ink | 3D Ink V2.0 (15.8M 160^3 ResUNet, 306 upd, 20.6 CU): First Real Cross-Scroll Raw-3D Signal (+0.213 on PHerc0139-w040) & h*k Retirement |
| [EXP-20261202-MAIN-023](#EXP-20261202-MAIN-023) | 2026-12-02 | strategy_governance | Whole-Campaign Blind Audit Synthesis, GEMINI.md Ownership Rule (8b35370) & $150K Policy Unlock |
| [EXP-20261202-MAIN-019](#EXP-20261202-MAIN-019) | 2026-12-02 | prize_rules | Official Dec 1-2 Discord Rulings (Paul/sean/Jordi): $150K 3D Ink Prize (Jan 10) & FLP Congestion Map |
| [EXP-20261201-MAIN-015](#EXP-20261201-MAIN-015) | 2026-12-01 | first_letters | PHerc1218-hx6 Tier-1 #3 Metal Detector full-scroll harvest (10,093.88 cm2, 12 Top-K NMS seeds, 12/12 ctrl=0.0) |
| [EXP-20261201-MAIN-012](#EXP-20261201-MAIN-012) | 2026-12-01 | dec_progress_prize | Entry B live Linux VC3D-17502fd seed_1 2-scroll discovery: B1 beats B0 2/2 while binary 0-tolerance B2 stalls |
| [EXP-20261130-MAIN-009](#EXP-20261130-MAIN-009) | 2026-12-01 | ml_detector | 7-model blank-surround causal probe & post-MAD protected-core X' stabilization mechanism |
| [EXP-20261130-MAIN-005](#EXP-20261130-MAIN-005) | 2026-11-30 | prize_rules | Live scrollprize.org/prizes official rules audit vs self-imposed policy matrix |
| [EXP-20261130-MAIN-004](#EXP-20261130-MAIN-004) | 2026-11-30 | ml_detector | Track A Option-2 harvest (argus_q4_canon_v2 + r3_q4_canon_v1) & 2.5D correlated-error diagnosis |
| [EXP-20261130-MAIN-003](#EXP-20261130-MAIN-003) | 2026-11-30 | orientation_physics | det=-1 mirror-reversal fix, PHerc0191 multi-turn chirality lock & 3mm KD-tree val-bank upgrade |
| [EXP-20261130-MAIN-001](#EXP-20261130-MAIN-001) | 2026-11-30 | first_letters | PHerc0846B-hx5 Metal Detector Step-0 calibration bullseye |
| [EXP-20261130-022](#EXP-20261130-022) | 2026-11-30 | grand_prize_geometry | Holonomy winding solver rejects 3/3 zero-margin sheet-switching rogues & live-CT seam audit on PHerc1667/PHerc0211 |
| [EXP-20261130-018](#EXP-20261130-018) | 2026-11-30 | grand_prize_2027 | Exact <=480 person-minute queueing & defect-rate proof for PHerc0211 |
| [EXP-20261130-017](#EXP-20261130-017) | 2026-11-30 | ml_detector | Engine B Zero-Label, Zero-Weights Physical Carbon-Ink Decomposition on Live 9.362um Scrolls |
| [EXP-20261130-016](#EXP-20261130-016) | 2026-11-30 | geometry_unwrapping | Engine A Tear-Aware Ambrosio-Tortorelli Global Winding Foliation (Synthetic + Live PHerc0211/PHerc0846B) |
| [EXP-20261130-010](#EXP-20261130-010) | 2026-11-30 | first_letters | PHerc0257 Cluster A Block-Shuffle B=128 paradox resolved |
| [EXP-20261130-009](#EXP-20261130-009) | 2026-11-30 | orientation_physics | Multi-turn (>=360 deg) public spiral-chirality law |
| [EXP-20261130-008](#EXP-20261130-008) | 2026-11-30 | geometry_unwrapping | Pure-geometry 2x3 adversarial multi-patch seam stitcher on real PHerc1667 |
| [EXP-20261130-007](#EXP-20261130-007) | 2026-11-30 | geometry_unwrapping | Pure-SciPy MIT ARAP isometric flattener on real PHerc1667 (743,972 nodes) |

<a id="EXP-20261207-RULES-001"></a>

### EXP-20261207-RULES-001: Dec 7 Binding Rule Unlocks: @Paul 'yes' Unlocks 2027 Grand Prize Branch A (Other-Scroll 2.4 um Models on PHerc0211) + ScrollPrize/villa PR #2912 (7b71d139) Codifies CC BY-NC 4.0, DINOVOL/ATLAS-15k/reader-v3/v4/ink_9um/m7 Clearances & Inference-Only 2.5 mm

- **Date:** 2026-12-07 · **Track:** prize_rules · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Antigravity (Live ScrollPrize/villa PR #2912 + Discord #general/#ink-detection Rule Sync)
- **Key metrics:** 0.00 GPU CU. (1) 2027 $1M Grand Prize Branch A unlocked: @Paul (@pmh47, roles admin, team) replied binding 'yes' on 2026-12-08T00:30:16Z in Discord #general (msg:1579656323388416152, replying to @tee201 msg:1579650335381651628), confirming models such as reader-v3 or m7 trained on other scrolls' 2.4 um rescans may be used on PHerc0211 (20250821151803, 9.362 um) provided no higher-resolution PHerc0211 scans or data derived from them enter the pipeline. (2) Official rules codified in ScrollPrize/villa PR #2912 (commit 7b71d139, merged 2026-12-08T00:29:36Z; announced by @Paul msg:1579656178844049470 and msg:1579656203028398146; plus Dec 6 #ink-detection msg:1579337002095214663): (a) Terms & Conditions amended so CC BY-NC 4.0 and other non-commercial licenses are explicitly allowed for 3D Ink Detection Prize code, weights, and training data; (b) two explicit reserved-region exceptions: all Vesuvius Challenge team DINOVOL checkpoints on Hugging Face ('1 - all of them', msg:1579337002095214663) and Qualzz20/ATLAS-15k (revision fabd0c5) restricted strictly to patches outside the 13 reserved regions (surface geometry only; atlas-mini-h or anything trained on the full set remains disallowed, msg:1579656203028398146); (c) explicitly cleared models named on 34_prizes.md: reader-v3, reader-v4, scrollprize/ink_9um (also cleared as teacher), scrollprize/surface_m7_nnunet (m7), and third-party non-scroll pretrained weights (e.g. ImageNet backbones); (d) 2.5 mm crop limit codified as inference-only (larger patches allowed in training), two inference exceptions codified (umbilicus file + simple overlapping-crop blending), preferred slab thickness specifiable at submission, and no segments or evaluation ROIs required at submission; (e) 2027 Grand Prize clarifies no train/pred overlap for every learned stage, no hi-res scans/derivatives of the submitted scroll, and <10% aggregate skippable disconnected outer patches.
- **Rule it set:** Treat docs/prize-rules.md (synced to ScrollPrize/villa 7b71d139) as binding for both the Jan 10 $150K 3D Ink Prize and the 2027 $1M Grand Prize. For 3D Ink: exploit wider training crops (>2.5 mm), cleared teachers/backbones (DINOVOL, reader-v3/v4, scrollprize/ink_9um, m7, MIT scrollprize/stos, ImageNet), CC BY-NC 4.0 compatibility, umbilicus + overlapping-crop blending at inference, and specifiable slab thickness; keep atlas-mini-h and all GP-13 reserved top-third patches strictly banned from training (enforce ink3d_firewall.py). For 2027 Grand Prize on PHerc0211: Branch A (other-scroll 2.4 um pretrained models) is cleared as long as zero hi-res PHerc0211 data enters any stage and train/pred regions remain strictly disjoint across every learned stage.
- **Evidence:**
  - `docs/prize-rules.md`

<a id="EXP-20261205-SWEEP-001"></a>

### EXP-20261205-SWEEP-001: Dec 5 Read-Only Discord Intel Sweep (+468 msgs -> 12,452 total): Official scrollprize/stos 25.57M 3D Ink Baseline + 4 New Paul Rule Unlocks (Umbilicus, Inference-Only 2.5mm, Within-Crop Upsampling, Specifiable Slab Thickness)

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Antigravity (Read-Only Discord Intel Sweep + Browser Subagent)
- **Key metrics:** Host-verified read-only DOM sweep of Vesuvius Challenge Discord (guild 1079907749569237093) from Dec 3 watermarks through 2026-12-05T19:51:48Z across all priority channels, active forum threads, and server-wide organizer searches (Paul/sean/Forrest/Jordi/federican/jrudolph/stephen/giorgio/seth/nat/julian/brent): 0 new server channels, +468 strictly new messages ingested into vesuvius_intel.sqlite (11,984 -> 12,452 Discord msgs; 3,365 -> 3,410 org msgs; 0 missing authors/timestamps; 240 priority + 228 secondary #speculation/#offtopic organizer context). Major discoveries: (1) Official team member @err shipped scribble-to-scribe (stos) on Dec 5 05:28Z (msg:1578644301561339904, msg:1578644432981594243) — MIT 25.57M residual 3D U-Net (huggingface.co/scrollprize/stos, stos-25.57m-linear-fs4.pt, 100k updates, spacing-conditioned FiLM layer, pure BCE on sparse 3D scribbles with ink vs no_ink/verso/verso_fibre/air shares + papyrus_threshold=0.25) trained strictly on 6 non-GP scrolls (PHerc1667, 0139, Paris4, 0814, 0009B, 0500P2 — 0 GP-13/0841/0846B/0306B/0211 overlap) + 6-scroll Parquet/S3-manifest dataset (hf://buckets/scrollprize/datasets/stos) + PHerc1667 two-faced boundary/recto/verso dataset (hf://buckets/scrollprize/datasets/pherc1667-two-faced) + merged ScrollPrize/villa code (vesuvius.ink_detection.stos: 2.4um in -> 9.6um level-2 aligned out; uint8 multiscale OME-Zarr output); (2) 4 binding @Paul rule clarifications: precomputed/auto-computed umbilicus allowed at inference with rules page update pending (msg:1578438378049900584, 1578811636888903681, 1578827459862986814 — cautioned not reliable for recto/verso and judges may swap umbilicus), 2.5mm cap is inference-only (msg:1578475723738448074), within-crop resampling/upsampling/SR allowed (msg:1578438378049900584, 1578802120885542923), and competitors may specify optimal slab thickness while judges also check cross-sections for adjacent-sheet bleed-through (msg:1578851302421700681); (3) @Jordi released Orc & Unfolded Muon CNN optimizers (github.com/giorgioangel/orc, msg:1578511818094018690); (4) Competitors: nobody publicly showing legible multi-scroll 8-9um 3D ink yet (@KLAVIS still strongest 8-9um rival via lifted V3/V4 PU labels; @Jason struggling with 64-vx recto prediction; @Chase active; @Armando_Gaona skeptical); (5) Open questions (z-ROI output format & EduceLab non-redistribution) remain explicitly unanswered on Discord, though official stos sets strong uint8 OME-Zarr + Parquet/S3-manifest defaults.
- **Rule it set:** Before spending further GPU CU after Phase 1B null (MAIN-038), run 0-CU CPU diagnosis comparing our 362K multi-head PairedFaceStudent3D against official MIT 25.57M scrollprize/stos (ink-only, sparse BCE + explicit verso/no_ink/air shares + FiLM spacing layer), benchmark zero-shot/fine-tuned stos on 9um non-GP scrolls, harvest cleaner recto-placed labels via stos + pherc1667-two-faced, exploit Paul's inference-only 2.5mm / within-crop resampling / specifiable slab-thickness rulings (adding cross-section bleed-through eval), default z-ROI output to uint8 multiscale OME-Zarr and open training-data release to Parquet/coords + S3 manifest matching stos while tee confirms both open questions directly with @Paul by mid-December.
- **Evidence:**
  - `D:\vesuvius_data\discord_intel\sweep_20261205\SWEEP_REPORT.md`
  - `D:\vesuvius_data\discord_intel\sweep_20261205\priority_text_channels.json`
  - `D:\vesuvius_data\discord_intel\sweep_20261205\forum_threads.json`
  - `D:\vesuvius_data\discord_intel\sweep_20261205\organizer_search_context_channels.json`
  - `D:\vesuvius_data\discord_intel\vesuvius_intel.sqlite`

<a id="EXP-20261204-MAIN-037"></a>

### EXP-20261204-MAIN-037: Phase 0 Repo Reset + Phase 1A (0.00 GPU CU, main@1d2ed4a): 208/208 det=+1 Signed Stage-1 Bank (60 Reversed Paris4 Shards Fixed), Firewall Reconciliation & PairedFaceStudent3D Trainer Verified

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Lead Owner (Antigravity / Gemini 4 Neon) + Clean-Room GPT-6.2 Sol Audit
- **Corrected by:** [EXP-20261205-CLAUDE-008](#EXP-20261205-CLAUDE-008) (read it together with this entry)
- **Key metrics:** Owner Locks A/B/C ratified (Lock A: Skip Dec to protect polarity/abstention IP; Lock B: sequenced Stage-1 inside <=50 CU cap, 49.48 CU left; Lock C: Stage-2 offline exempt g256_compassrope_qknorm_step_781000 & Radon/FBP Paris4 gated behind Stage-1 dev). Phase 0 hygiene (0.00 CU): archived 3 Nov 22-25 unmerged branches + main into verified bundle f9d4a31d, removed all 9 stale worktrees/branches + merged remote origin/sprint3b/herculex-pilot, archived 19 unreferenced root/outputs files to _archive_nov21_30/, promoted FAT32-safe <4 GiB streaming split/reassemble helper to scripts/colab_pipeline/colab_bank_transfer.py, synced DIRECTION.md & README.md. Phase 1A.1-1A.3 shipped & ff-merged main@1d2ed4a (lead/v1-herculex-and-hunt == origin, 0 drift, ruff=0, lazy-torch 60/60 PASS, full 54-module CPU PyTorch pytest 100% PASS): (1) Reconciled ink3d_firewall.py (PHerc0841 100% sealed, PHerc1447 lower-2/3 explicit opt-in + L0 pre-flip halo moat >=32 vx forbidden to shrink, PHerc0343P->PHerc0343 alias, check_teacher_ancestry pure metadata) + normal_oriented=True in build_blank_scroll_blocks; (2) 12-segment physical recto-normal audit (PHerc0846B calibrated inward==forward: rad=0.7844, r3 fwd=0.246 vs rev=0.0) caught ALL 3 PHercParis4 segments (60 shards = 37.5% of non-Frag1 train pool!) having REVERSED (-1) normals while all other scrolls are +1 inward (volume_det3d=+1); signed & repacked 208/208 shards det=+1 (192/192 mesh-backed shards incl. 20 PHerc0257 blanks >=405,391 signed normal vox; 3.038 GiB FAT32-safe tar SHA 0d7a82e8..., manifest SHA 05978570...; mirrored to 30 TB Drive folder 1VnD9pysb5lqYGaGthZJh2XHqdn35FLVY, tar ID 1dZPkU5lQIqfrEJ7Qywr2mWzEgtwFjuYq, manifest 1jNGVscXgdANv-srzkgqDZnzEgGTeKnX5, receipt 1w1qiKMkULOwc7YH-WDC-2WLRp2L2pjTB, sentinel 1-3UowwBXGOn8H_YeKZfLN2h3j_xWM7gw); (3) Built ink3d_stage1_trainer.py + job_stage1_paired_face.py (parent-balanced sampler excluding Frag1, strict SO(3) det=+1 XY-rot90 no Z-flip, gauge-equivariant loss incl. exact s_dot==0 tie invariance, FP32 EMA + soup, w045-separated clean dev scorecard); (4) Triaged hermetic GPT-6.2 Sol medium diff audit (12 findings): rejected Bucket-2 PHerc0846B calibration objection, fixed all 11 Bucket-1 defects incl. strict single-crop Voronoi stride-192 tiling (<=2.397 mm <=2.5 mm, 1.73x faster, eliminating 3.895 mm overlap-blend union), pre-Otsu 255 saturation exclusion, threshold-honoring soft_gate, centerline BrierNNPU + PU-consistent l_soft, w045-isolated anti_bleed_summary, firewall seal/bounds/split-leak enforcement, and tar SHA cache invalidation; (5) 4-update real-shard CPU smoke PASS (CPU_REAL_SHARD_SMOKE_RECEIPT.json: 110/110 tensors updated, skipped_frag1=1, loss 2.469->2.326, locality diff_tiler=0.0 diff_batch=0.0, eval_clean & anti_bleed == [w040, w044]).
- **Rule it set:** Phase 0 + Phase 1A are CLOSED at 0.00 GPU CU (main@1d2ed4a, 0 drift). Next single action = Phase 1B Clean Stage-1 GPU Baseline (<=12-15 CU of 49.48 CU cap on G4/H100/A100 ONLY, NEVER --high-mem on G4/H100/L4): run scripts/colab_pipeline/job_stage1_paired_face.py --require-top-tier-gpu --bf16 against det=+1 bank 1dZPkU5lQIqfrEJ7Qywr2mWzEgtwFjuYq (SHA 0d7a82e8..., minus Frag1, parent-balanced, strict single-crop stride-192, EMA/soup), then Phase 1C isolated 1-variable A/Bs (+0343/+0500P2 & +/-1667; split dec_ink + centerline BrierNNPU; det=+1 90-deg verso negatives). Keep Dec skipped, PHerc0306B strictly blind control, and PHerc0841 100% sealed for ONE locked final eval (Dec 30-31).
- **Evidence:**
  - `D:\vesuvius_data\cache\stage1_bank_20261204_det1\ALL_STAGE1_BANK_DET1_DONE`
  - `D:\vesuvius_data\cache\stage1_bank_20261204_det1\ORIENTATION_AUDIT_RECEIPT.json`
  - `D:\vesuvius_data\cache\stage1_bank_20261204_det1\arm_s_bank_manifest.json`
  - `D:\vesuvius_data\outputs\stage1_prep_20261204\CPU_REAL_SHARD_SMOKE_RECEIPT.json`
  - `D:\vesuvius_data\cache\git_archive_bundles_20261204\ARCHIVE_MANIFEST.json`
  - `C:\vesuvius_readers\stage1_prep_audit_20261204\sol_audit.md`

<a id="EXP-20261204-MAIN-036"></a>

### EXP-20261204-MAIN-036: 100%-Coverage 90-Day Discord Synthesis (11,899/11,899 Msgs, 0.00 GPU CU) & Direct Delta Audit Catching 4 Live Stage-1/Dec-$20K Risks

- **Date:** 2026-12-04 · **Track:** strategy_governance · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Antigravity (18-Shard run_workflow + Dual Workhorse Red-Team: GPT-6.2 Sol + Claude Opus 5.5)
- **Key metrics:** Zero-sampling 18-shard Map->Aggregate->4-Specialist-Synthesis run_workflow + 6-second 0-CU local tarball check + hermetic GPT-6.2 Sol & Claude Opus 5.5 red-team triage (COVERAGE_AUDIT_RECEIPT.json SHA dd22e83f2c48, MASTER_90D_SYNTHESIS_REPORT.md SHA ebee3f3a0a9b): 11,899/11,899 unique msgs (258/258 threads, 3,220 90d org + 49 @Bruniss, 156 GitHub items), 2,851 extractions, 667 deduplicated assets, 3,044 citations verified across 10 deliverables/live boards (0 missing/mismatched msg_ids). Local 0-CU bank audit + 90d synthesis caught: (1) 172/208 staged shards have canonicalized_det1=False / handedness_det=None (must compute per-scan det & face orientation before training); (2) 8/24 (33%) eval split is PHerc0139-w045 (~10% unmasked seam fill in 20260918 labels) + 116/176 train shards are legacy 2023 DLS 54 keV (locally verified full 8-bit 216-256 unique levels, NOT 5-bit, yet Frag1 has ~200-run 0.000 transfer & 1667 has multi-scroll poison signal); (3) ink3d_firewall.py:32-33 seals PHerc1447 instead of PHerc0841 (inverted vs AGENTS.md §3); (4) PairedFaceStudent3D shares one decoder (sean warns surface/ink conflict) + zero EMA/step-soup (+0.084 author-reported AUC lever) + AWS judging fleet is H100/L40/L4 (no Blackwell-only FP4) + volume.properties.transforms removes after 2026-12-31; (5) Dec 2-3 clearances for m7 & surface-recto_3dunet + quietly dropped exempt g256_compassrope_qknorm_step_781000; (6) Tier-1 $150K rivals (KLAVIS DINO-free 3D edging V3, Prodigle 4090 chain, Jason, Chase H200s) + Dec $20K geometry collision (larlyssa Atlas-Aff18 0.057 VOI / 13.6x fewer merges, lilashes121 recto-field-snap +15.04%) make skipping Dec $20K (Option C) highest-EV default.
- **Rule it set:** Before spending Stage-1 GPU CU, await owner sign-off on Gate 1-3 in MASTER_90D_SYNTHESIS_REPORT.md: (1) 0-CU correctness PR (reconcile PHerc0841 seal + L0 pre-flip range seal on PHerc1447, keep PHerc0306B strictly blind control, verify per-scan det across 208 shards, mask PHerc0139-w045, wire equal-FPR + Elai anti-bleed eval on clean dev split keeping PHerc0841 for ONE locked final eval); (2) run clean Stage-1 baseline minus Frag1 + EMA/soup first, then isolated A/Bs (+0343/+0500P2 & +/-1667, split dec_ink + 3-px centerline BrierNNPU, det-gated 90-deg verso negatives); (3) skip Dec $20K by default to protect IP & hit Dec 31 transforms cutover / Jan 3 L4 dry-run / Jan 8-9 release before Jan 10 23:59 PT.
- **Evidence:**
  - `D:\vesuvius_data\discord_intel\synthesis_90d_20261204\MASTER_90D_SYNTHESIS_REPORT.md`
  - `D:\vesuvius_data\discord_intel\synthesis_90d_20261204\CATALOG_ASSETS_MODELS_DATASETS.md`
  - `D:\vesuvius_data\discord_intel\synthesis_90d_20261204\CATALOG_ASSETS_MODELS_DATASETS.json`
  - `D:\vesuvius_data\discord_intel\synthesis_90d_20261204\CATALOG_EXPERIMENTS_AND_DEAD_ENDS.md`
  - `D:\vesuvius_data\discord_intel\synthesis_90d_20261204\ORGANIZER_TIMELINE_AND_RULINGS.md`
  - `D:\vesuvius_data\discord_intel\synthesis_90d_20261204\COVERAGE_AUDIT_RECEIPT.json`

<a id="EXP-20261203-MAIN-035"></a>

### EXP-20261203-MAIN-035: Full 90-Day Sanctioned Vesuvius Discord History Sweep (11,899 Unique Messages, 258/258 Threads, 0 Missing Fields) & Unified FTS5 Source of Truth

- **Date:** 2026-12-04 · **Track:** strategy_governance · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Antigravity (Gemini 4 Neon + Authenticated Browser Subagent)
- **Key metrics:** Completed 100% DOM-only sanctioned 90-day sweep (2026-09-04T00:00:00Z to 2026-12-03T23:30:41Z; host-verified https://discord.com, 0 blocked, 0 token reads, 0.00 GPU CU) across all 13 server channels (0 new channels) + all 258/258 active 90d forum/inline threads (694 deduplicated raw step files archived under D:\vesuvius_data\discord_intel\sweep_90d_20261203\raw_turns\). Consolidated 11,899 unique messages (11,470 strictly in 90d window; 3,220 organizer posts [sean:2304, Forrest:566, Paul:165, Jordi:125, jrudolph:41, federican:15, Seth:3]; 297 unique authors; 1,963 attachments; 3,096 links incl. 489 GitHub & 113 HuggingFace; 0 missing authors; 0 missing timestamps): #general 6,412 (6,385 90d) + 9 inline threads (81), #unrolling-vc3d 1,371 (1,370 90d) + 6 inline threads (49), #papyrology 662, #announcements 31, #rules 2, #ink-detection 56/56 threads (566 msgs, 457 90d), #robots 37/37 threads (137 msgs, 80 90d), #show-and-tell 150/150 threads (2,588 msgs, 2,355 90d). Ingested cleanly via scripts/sync_vesuvius_intel.py ingest-json + sync-github into unified source of truth: vesuvius_intel.sqlite (17.31 MB, SHA f3aa4618..., 11,984 Discord msgs + 156 GitHub docs/issues/PRs), vesuvius_discord_90d_rich.jsonl (8.65 MB, SHA 072e9de9..., full structured attachments/embeds/reply_to/reactions/links), messages.jsonl (8.04 MB, SHA cddfddfd...), and SWEEP_90D_MANIFEST.json.
- **Rule it set:** Use D:\vesuvius_data\discord_intel\vesuvius_intel.sqlite (FTS5 via scripts/sync_vesuvius_intel.py search) and vesuvius_discord_90d_rich.jsonl as the single authoritative 90-day Discord + GitHub intelligence source of truth before designing experiments, mining community findings, or checking rules/competitors.
- **Evidence:**
  - `D:\vesuvius_data\discord_intel\vesuvius_intel.sqlite`
  - `D:\vesuvius_data\discord_intel\vesuvius_discord_90d_rich.jsonl`
  - `D:\vesuvius_data\discord_intel\messages.jsonl`
  - `D:\vesuvius_data\discord_intel\SWEEP_90D_MANIFEST.json`

<a id="EXP-20261203-MAIN-034"></a>

### EXP-20261203-MAIN-034: Stage-0 0-GPU-CU Falsification Complete + 75x Fast 256^3 Rasterizer + Verified 208-Shard (3.04 GiB) Stage-1 Bank Built on CPU-hm (0.52 CU) & Mirrored to 30 TB Drive

- **Date:** 2026-12-03 · **Track:** ink3d_stage0_and_bank_staging · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Lead Owner (Antigravity / Gemini 4 Carbon & Neon) + Clean-Room GPT-6.2 Sol Audit
- **Key metrics:** Owner approved all 3 Phase B locks (immediate 0-CU Stage 0, Dec $20K = rvsf-9um geometry-only Dec 10-12 withholding ink head until Jan 9, <=50 CU Stage-0+1 cap). Shipped & ff-merged commits ec13a33 + 5544fb2 + 3162a0d onto main & lead/v1-herculex-and-hunt (0 drift; ruff=0; full CPU torch-env pytest 100% PASS; GPT-6.2 Sol clean-room audit resolved all 8 critical + 4 minor Bucket-1 defects incl. 32-vx GP moat, whole-scroll PHerc0846B/0211/0841/0306B exclusions, conditional 0846A guard, det=+1 canonicalization, <=256^3 crop limit, Paul-cleared SHA allowlist, PairedFaceStudent3D + rvsf-9um withhold_ink_head, 1D normal NMS + unresolved owner blocking + exact tie abstention, air-heavy Otsu upper-edge cutoff, and connected-component UV + bounded KD-tree 75x rasterizer speedup). Executed scripts/run_stage0_diagnostics.py at 0.00 GPU CU (STAGE0_DIAGNOSTICS_RECEIPT.json SHA=94427745033b6ff0, wall=1536.55s): (1) Control panels frozen (STAGE0_CONTROL_PANELS_MANIFEST.json SHA=ac6dfc630dd70db8, PHerc0846B 6-letter + PHerc0306B 15-letter N. Bodill ΤΟΔΙΑΥΤΟΑΙΡΕΤΟΝ + PHerc0211_crop1711 + 24 spatial negatives registered / 9 in-cube probes executed); (2) S0-POLARITY decisively falsified hand-crafted 30-60um structure-tensor fiber face gate (T_local_median=6.0 vx on all 3 scrolls; acc_fixed_sign=0.5075 on 0846B, 0.5556 on 0211 dense, 0.4773 on 0257 dense -> hard_face_gate_forbidden=True -> locked LEARNED_RESOLVABILITY_AND_ABSTENTION_ONLY); (3) S0-RENDERER (2-teacher reader-v3+reader-v4, 100% blind CT-only 256^3) lifted z_shuffled contrast 1.349x -> 6.838x on 0846B (sheet_dom AP=0.7358, pol_contrast AP=0.7519 at 5.044x) and AP=0.8462 (+48um drop=0.3210) on 0211, yet wrong_face_m28_ratio=0.80-0.96 and visual PNG inspection proved 2.5D foliation splatting yields diffuse coarse clouds rather than crisp recto-localized letters -> confirms PairedFaceStudent3D narrow recto writeout; (4) S0-1203 confirmed FALLBACK_CALIBRATED_SYNTHETIC_AND_PARIS4_0846A. Built & verified 208-shard Stage-1 compact_u8_v1 bank on CPU-hm (0.26 CU/hr; total spend 0.52 CU, 0.00 GPU CU, 3,272.21 CU remaining, 0 active VMs): 176 train (140 256^3 donor across 0814/0009B/Paris4/1667 + 16 160^3 Frag1 degraded IR + 20 256^3 PHerc0257 lower-2/3 blank with z_max_0257=12467 << 12549 moat), 8 val_same_scroll (0814), 24 cross-scroll eval (PHerc0139); 0 excluded control scrolls; tar_bytes=3,261,623,244 (3.04 GiB), tar_sha256=add5fcec63ff874b3bab96380136a2310710cdd36685acc26727f270f6bd545b, manifest_sha256=7fd68995a0ecddae7d092ef75cef1fee851d05b0924c891553319f4ce31c903c; mirrored & verified on 30 TB Google Drive folder vesuvius_stage1_bank_20261203 (1VnD9pysb5lqYGaGthZJh2XHqdn35FLVY, tar ID 1UZP5e0SSzF-Nsjj5SquSmWpCsJ232x02).
- **Rule it set:** Stage-0 is CLOSED and LEARNED_RESOLVABILITY_AND_ABSTENTION_ONLY is permanently locked (hand-crafted structure-tensor recto/verso face gates are forbidden at 9.362 um). Reuse the SHA-verified 208-shard Stage-1 bank on D:\vesuvius_data\cache\stage1_bank_20261203\ and 30 TB Drive (1VnD9pysb5lqYGaGthZJh2XHqdn35FLVY) for Stage-1 G4/H100 training (<=45 CU remaining inside the <=50 CU cap): head-to-head teacher-free vs offline e041ca87 PairedFaceStudent3D + 1,024-tile <=150 ms/tile z-ROI benchmark. Keep ink head withheld in Dec 10-12 rvsf-9um open-source release until Jan 9.
- **Evidence:**
  - `D:\vesuvius_data\keys\stage0_3d_ink_controls_20261203\STAGE0_CONTROL_PANELS_MANIFEST.json`
  - `D:\vesuvius_data\outputs\stage0_20261203\STAGE0_DIAGNOSTICS_RECEIPT.json`
  - `D:\vesuvius_data\cache\stage1_bank_20261203\ALL_ARM_S_BANK_DONE`
  - `D:\vesuvius_data\cache\stage1_bank_20261203\arm_s_bank_manifest.json`
  - `D:\vesuvius_data\cache\stage1_bank_20261203\stage1_compact_bank_20261203.tar.gz`

<a id="EXP-20261203-MAIN-033"></a>

### EXP-20261203-MAIN-033: Dec 3 Morning Sanctioned Discord + GitHub Sweep (406 Discord / 150 GitHub) & Parallel Stage-0 Readiness Audit — Zero Rule Changes, #robots 27/28 Resolved, Zero rvsf-9um Collisions

- **Date:** 2026-12-03 · **Track:** strategy_governance · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Antigravity Synthesis Workflow (Browser Discord Scout + 3-Worker run_workflow Audit)
- **Key metrics:** Incremental browser sweep (discord.com host-verified, 0 blocked) + sync-github added 72 Discord messages (406 total, 102 organizer posts) + 1 PR (150 GitHub items) into vesuvius_intel.sqlite at 0.00 GPU CU. Key findings: (1) Zero breaking 34_prizes.md rule changes; Paul verbatim cleared reader-v3/v4 (2026-12-02T19:33:57Z); (2) #robots thread 1564220183931912192 (27 of 28) audited ONLY Oct-2026 640k/305k checkpoints (PHerc0139:8, 1667:6, Paris4:8, 0841:3, 0500P2:1, 0814:1; only PHerc0009B 20250919125754 unseen) — e041ca87 (dinovol_v2_ps8_with_paris4_352500) is UNAFFECTED and structurally vindicated; (3) Elai prize_3d anti-bleed eval on 256^3 PHerc0009B showed zero-shot e041ca87 bleeds heavily on -d (recto_AUC=0.638, nbr- bleed=0.589, leak=0.645, air_spill=0.88), validating paired-face + rvsf-9um; (4) Competitive signal: Prodigle building 3D U-Net chain on 4090s (sean 11:30Z: 'been sayin!'), reinforcing keeping ink weights private until Jan 9; (5) Zero rvsf-9um collisions: PR #2855 FoldBridge is C++20 2D edge-walk, Will Stevens 650cm2 is PHerc1667 surface unwrap, PR #2852 vc_wgraph radius=33 fits 49-50GB RAM but only 47% winding stability; (6) 3-worker Stage-0 audit mapped exact gaps in ink3d_firewall.py/ink3d_arm_s_data.py/ink3d_model.py, proved job_ka3d_arm_t.py z_shuffled=0.0 root cause (0/1,950 mesh nodes in center 256^3 box), confirmed 0-CU local S0-RENDERER/S0-POLARITY readiness on cached PHerc0846B + PHerc0257 (need 1-4 S3 cubes for PHerc0211_crop1711 + certified 10-letter key for 0211/0306B).
- **Rule it set:** Keep MAIN-032 unanimous CONVERGED_GO lock intact (0 re-plan needed). Execute 0-CU Stage 0 immediately upon owner sign-off (S0-FIREWALL 32-vx moat + whole-scroll 0846B/0211/0841/0846A exclusion + det=+1 canonicalization + <=256^3 guard + checkpoint banlist; local S0-RENDERER & S0-POLARITY + job_ka3d_arm_t.py ROI fix; S0-SYNTHETIC + freeze certified 10-letter 0211/0306B key). Recommend rvsf-9um geometry-only Dec 10-12 release to avoid leaking ink weights to active 3D ink competitors before Jan 10.
- **Evidence:**
  - `D:\vesuvius_data\discord_intel\sweep_20261203_am.json`
  - `D:\vesuvius_data\discord_intel\CHANNEL_DIRECTORY_AND_GOLDMINES.md`
  - `D:\vesuvius_data\discord_intel\RULES_AND_RULINGS.md`
  - `D:\vesuvius_data\discord_intel\PROGRESS_PRIZE_DEMAND_BOARD.md`
  - `D:\vesuvius_data\discord_intel\3D_INK_COMMUNITY_AND_PHYSICS_INTEL.md`

<a id="EXP-20261203-MAIN-032"></a>

### EXP-20261203-MAIN-032: Phase B Blind Convergence UNANIMOUS CONVERGED_GO (main@b87fd10, 0.00 CU/hr): Compact Paired-Face 3D Student + Verbatim z-ROI Submission Mechanics + Bounded <=50 CU Pilot

- **Date:** 2026-12-03 · **Track:** strategy_governance · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Multi-Family Blind Council (Claude Opus 5.5 + Codex GPT-6.2 Sol + Clean-Room Gemini 4 Neon)
- **Key metrics:** Shipped main@b87fd10 (ruff=0, full CPU torch-env pytest 100% PASS, GPT-6.2 Sol audit fixed 4 edge cases): direct node.exe codex.js + zero-tool stdin clean rooms + chemistry/SIMD-safe vendor scrubbing + native Antigravity Gemini --seed-proposal (no standalone gemini CLI). Ran 5 anonymized blind rounds at 0.00 CU/hr: Phase B v1 (3 rounds: Claude GO, Codex ITERATE, caught 20+ rule/leakage/physics/ops landmines) -> resolved missing facts verbatim from 34_prizes.md (judges execute submitted z-ROI script + weights, NO 6 TB upload; public open-license release of code+weights+training data MUST land BY Jan 10 23:59 PT, target Jan 9 NOT Jan 11; exact GP-13 top-third domain = 6.035 TB / 1,505,939 stride-160 / 885,064 stride-192 tiles) and gp_top_third_holdout.json 5ba6f0d5 (dinovol_v2_ps8_with_paris4_352500 e041ca87 excludes GP-13/0846B/0211/0841; ink_3d_dino_guided saw 0841; 74/81 vincentl065 1667 rows are physically Paris4; PHerc1203 2.4um envelope is 733 slices below cut) -> Phase B v2 hit UNANIMOUS CONVERGED_GO in Round 2 (Claude CONVERGED_GO + Codex CONVERGED_GO) on a single compact GroupNorm 3D CNN (1x256^3 -> 2^3 pack 8x128^3 -> 5 depthwise residual stages -> 16x256^3 native slab head -> native 1-vx raw-CT paired-face anchor MLP -> <=+-2vx unique-owner writeout w/ abstention, stride-160 192^3 core, offline e041ca87 A/B teacher, 0 runtime ViT/h*k/TTA, <=150 ms/tile) + <=50 CU Stage-0/1 pilot cap. Killed standalone Dec Kollesis3D; remaining owner choice on Dec $20K (rvsf-9um geometry-only Dec 10-12 vs Dec 9 pilot ink release vs Jan 9 $150K-only).
- **Rule it set:** Do NOT spend >=25 CU until owner signs off on the 3 strategic decisions in phase_b_blind_council_report.md. Enforce strict Stage-0/1 <=50 CU cap, whole-scroll exclusions of PHerc0846B & PHerc0211 (and 0846A until disjointness verified), mandatory det=+1 canonicalization of 59.4% det=-1 VC3D labels, exclusion of atlas-mini-h/argus-v3-ik-clean/ink_3d_dino_guided/5 HN ckpts, and Jan 9 public open-license release buffer before Jan 10 23:59 PT.
- **Evidence:**
  - `D:\vesuvius_data\outputs\council_20261203_phase_b\COUNCIL_SUMMARY.json`
  - `D:\vesuvius_data\outputs\council_20261203_phase_b_v2\COUNCIL_SUMMARY.json`
  - `D:\vesuvius_data\outputs\council_20261203_phase_b_v2\round2_claude_verdict.json`
  - `D:\vesuvius_data\outputs\council_20261203_phase_b_v2\round2_codex_verdict.json`
  - `C:\Users\15516\.gemini\antigravity\brain\4500a41e-5698-4bf4-9224-c3726c2f88ea\phase_b_blind_council_report.md`

<a id="EXP-20261202-MAIN-028"></a>

### EXP-20261202-MAIN-028: KA-3D Arm T Audited A100 Proof (6ee18ba0, ~12.1 CU, 0 Mesh, 0 Train): Real 3D Ink Localization on PHerc0846B (+0.525 AP) & GP PHerc0211 (4.12x Prev), Visual Blur & z_shuffled ROI Bug Diagnosed

- **Date:** 2026-12-03 · **Track:** prize_3d_ink · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + focus-eng + auditor + coordinator)
- **Supersedes:** [EXP-20261202-MAIN-027](#EXP-20261202-MAIN-027)
- **Corrected by:** [EXP-20261205-CLAUDE-002](#EXP-20261205-CLAUDE-002) (read it together with this entry)
- **Key metrics:** Audited PASS (6ee18ba0, KA3D_ARM_T_RESULTS 917a671e, main@36a8552->b13b6dc, ~12.1 CU A100, locality=0.0, crop_size=256 = 2.40mm <= 2.5mm, Paul-cleared stock reader-v3/reader-v4/argus-v3-ik-clean ONLY, 0 GP-13 violations): PHerc0846B_apanta (144 tiles, 924,933 px) base AP=0.7359 (+0.5248 lift over 0.2111 prev), Dice@0.5=0.6588, r=+0.6779, +48um drops -0.2207 (0.5152), z_shuffled_mean=0.2580 (1.326x); GP scroll PHerc0211_crop1711 (84 tiles, 792,842 px, z=[8100..8740], 39.4mm below cut=12,944) base AP=0.3262 (4.12x prev 0.0792, +0.2470 lift), Dice@0.5=0.4149, r=+0.3027, +48um halved to 0.1656 (NOTE: PHerc0211 z_shuffled_mean=0.0 was an empty-gap center-ROI bug in job_ka3d_arm_t.py:360-380 -- DO NOT CITE). Direct visual audit of both PNGs (deb9a1a2, 91a2bfe4): dead-on ink localization, but coarse ~40-50px blobs over ~0.342 grey floor due to (1) 4-way max across orientations, (2) s_stride=4 / splat_radius=3 (+-28um), and (3) 256px unpadded context (pad_to_384=False).
- **Rule it set:** Do NOT blind-read blurry max_4 Arm T blobs and NEVER cite PHerc0211 z_shuffled=0.0 (fix ROI selector to require >=10k covered mesh px). Finish 0-CU Arm T v1.1 ablation (ablate_arm_t_v1_1.py: signed polarity contrast + gmean + s_stride=2 + 384 reflect pad) AND train native 1:1-voxel 15.8M 160^3 KA-3D Arm S on top-tier G4/H100/A100 using the CPU-hm pre-built compact shard bank (Frag1 IR + PHerc0257 real blanks + matched-brightness paired loss).
- **Evidence:**
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\ka3d_arm_t\gpu_harvest\KA3D_ARM_T_RESULTS.json`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\ka3d_arm_t\gpu_harvest\unmarked_panels\PHerc0846B_apanta_arm_t_2d_projection.png`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\ka3d_arm_t\gpu_harvest\unmarked_panels\PHerc0211_crop1711_arm_t_2d_projection.png`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\ka3d_arm_t_smoke\ablate_arm_t_v1_1.py`

<a id="EXP-20261202-MAIN-025"></a>

### EXP-20261202-MAIN-025: KA-3D Arm T (Teacher-in-the-Crop, main@63b71feb) 0-CU Raw-Cube Breakthrough on PHerc0846B (AP=0.8212, +0.434 lift, 0 external mesh)

- **Date:** 2026-12-02 · **Track:** prize_3d_ink · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (focus-eng + auditor + coordinator)
- **Key metrics:** Merged & audited PASS (main@63b71feb, 9/9 live URLs HTTP 200, locality=0.0, strict Paul-cleared SHA whitelist reader-v3 ea405417 / reader-v4 d3bf96b9 / argus-v3-ik-clean 6d1d0ebe, all 5 GP-tainted HN SHAs blocked). 0-CU real-cube CPU proof on single raw 256^3 (2.397mm <= 2.5mm) PHerc0846B apanta cube [3814,3248,6902] with ZERO external mesh (receipt 31ca06d1, PNG 037c9199): 5-param quadratic foliation matched unseen awarded mesh to MAE=1.85 vx (17.4 um), p50=1.43 vx, coherence=0.9718, det=+1.0; post-prediction 2D projection vs published reader-v3 hit base(0um) AP=0.8212 (+0.4339 lift), r=+0.6735, Dice@0.5=0.6601 (max=0.884), dropping sharply to +48um AP=0.4993 (-0.322) and +96um AP=0.3254 (r=-0.1321, below chance — true single-wrap 3D localization). Also verified PHerc0814-val positive control PASS (reader-v3 +0.166, argus-v3-ik-clean +0.195), PHerc0211 crop1711 z_max=9310.8 (34mm below cut=12944), and PHerc0813/0125 alive & 0-pending.
- **Rule it set:** Run full GPU known-answer benchmark on PHerc0846B_apanta + PHerc0211_crop1711 (job_ka3d_arm_t.py --require-top-tier-gpu, <=15 CU) + blind-read renders; if 3+3 passes on known passages, scale Arm T as our immediate segmentation-free 3D engine AND CPU-offloaded 5,000+ block pseudo-label factory for KA-3D Arm S + bounded DINOVOL v3.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius\src\vesuvius_lab\ink3d_arm_t.py`
  - `C:\dev\projects\active\vesuvius\scripts\colab_pipeline\job_ka3d_arm_t.py`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\KA3D_PREFLIGHT_AUDIT.json`

<a id="EXP-20261202-MAIN-024"></a>

### EXP-20261202-MAIN-024: 3D Ink V2.0 (15.8M 160^3 ResUNet, 306 upd, 20.6 CU): First Real Cross-Scroll Raw-3D Signal (+0.213 on PHerc0139-w040) & h*k Retirement

- **Date:** 2026-12-02 · **Track:** prize_3d_ink · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + focus-eng + auditor)
- **Key metrics:** Harvest 536dbdbc (receipt 475b9e67, main@7485b05, 306 matched upd/arm @ 3.08s/upd, 15.3/40.9 GB VRAM, 0 OOM, locality=0.0, 94.3% post-snap <=12um): cross-scroll unseen PHerc0139-w040 hit AP=0.6765 (+0.2128 over prev, Arm A) & 0.6617 (+0.1979, Arm B k_sigmoid); overall PHerc0139 Arm B k_sigmoid AP=0.5009 (+0.0598 over prev, +0.0251 over +48um null, +0.0532 over Z-shuf; w044 +0.0824, w045 -0.0743); same-scroll PHerc0814-val b_k - a = +0.0688 (95% CI [+0.0142, +0.1294], beating both nulls); h*k product hurt (-0.0272 on 0139). 1.35h of 2.15h billed A100 was CPU S3 caching.
- **Rule it set:** Keep 15.8M 160^3 ResUNet + analytic custom-autograd Catmull-Rom + raw k.sigmoid() (PERMANENTLY DROP h*k multiplication!). NEVER cache S3 crop banks on GPU VMs (use CPU-hm). Proceed straight into KA-3D Arm T -> Arm S (5,000+ blocks, 6,000+ updates, Frag1 continuous IR + PHerc0257 real blanks + legal lower 2/3 GP-13).
- **Evidence:**
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\pilot_v2_0\gpu_harvest\PILOT_V1_RESULTS.json`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\pilot_v2_0\gpu_harvest\INK3D_PILOT_V1_HARVEST_RECEIPT.json`

<a id="EXP-20261202-MAIN-023"></a>

### EXP-20261202-MAIN-023: Whole-Campaign Blind Audit Synthesis, GEMINI.md Ownership Rule (8b35370) & $150K Policy Unlock

- **Date:** 2026-12-02 · **Track:** strategy_governance · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Lead Owner + 2-Family Campaign Audit (Codex + Claude)
- **Supersedes:** [EXP-20261130-015](#EXP-20261130-015)
- **Key metrics:** 28-file clean-room audit (campaign_audit_20261202) converged on specificity-vs-supervision imbalance, CPU-on-GPU waste, and self-imposed handcuffs tighter than prize law. Unlocked $150K 3D Ink to official prize law (allow_gp_lower=True, PHerc1447 lower 2/3 open while PHerc0841 remains 100% sealed, 1 bounded <=25 CU official-exempt DINOVOL v3 arm) + codified GEMINI.md lead-owner & anti-appeasement 3-bucket triage (main@8b35370)
- **Rule it set:** Execute KA-3D fused plan (Arm T in-crop surface + clean stock reader-v3/v4/argus-v3-ik-clean -> Arm S 5,000+ CPU-cached blocks + Frag1 continuous IR + PHerc0257 real blanks + matched-brightness paired loss + 1 bounded DINOVOL v3 arm); NEVER run CPU crop-caching or VC3D growth on GPU VMs; always positive-control calibrate gates before letting them kill a track.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius\GEMINI.md`
  - `C:\vesuvius_readers\campaign_audit_20261202\auditor_codex\CAMPAIGN_AUDIT.md`
  - `C:\vesuvius_readers\campaign_audit_20261202\auditor_claude\CAMPAIGN_AUDIT.md`

<a id="EXP-20261202-MAIN-019"></a>

### EXP-20261202-MAIN-019: Official Dec 1-2 Discord Rulings (Paul/sean/Jordi): $150K 3D Ink Prize (Jan 10) & FLP Congestion Map

- **Date:** 2026-12-02 · **Track:** prize_rules · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm (Browser Discord Audit, Dec 1-2)
- **Supersedes:** [EXP-20261201-MAIN-014](#EXP-20261201-MAIN-014), [EXP-20261201-MAIN-016](#EXP-20261201-MAIN-016)
- **Corrected by:** [EXP-20261205-CLAUDE-002](#EXP-20261205-CLAUDE-002) (read it together with this entry)
- **Key metrics:** $150K 3D Ink Prize due Jan 10, 2027 (<=2.5mm raw CT crop, no external mesh, >=10 consecutive letters in >=5/13 GP scrolls; highest-z third reserved). Paul (Dec 2 3:22 AM): pretrained community surface/ink components outside reserved thirds allowed WITHOUT retraining; Paul (2:33 PM): reader-v3 & reader-v4 EXPLICITLY CLEARED ('yes'); Paul (4:02 AM) & sean (2:20 PM): any model/predictions touching GP-13 top-third strictly DISALLOWED; sean (6:44 AM): reserved third = 'highest z coordinates in the zarr' matching gp_top_third_holdout.json (5ba6f0d5) 13/13 exact. FLP Nov 26: 5 $50K prizes left, 69 pending (PHerc1545:20, 0175:18, 0358:13, 0826:6, 1203:5, 0257:3, 1218:2, 0191:1, 0175A:1; 0483B/0813/0125/0800=0 pending) -> stopped Wave-14 PHerc1545 mid-run
- **Rule it set:** Target $150K 3D Ink (Jan 10) as #1 sprint using Paul-cleared stock components (reader-v3/v4/argus-v3-ik-clean) inside <=2.5mm crops + official-exempt DINOVOL v3; for First Letters target ONLY 0-pending dual FL+GP scrolls (PHerc0813 -> PHerc0125 -> PHerc0800), NEVER 20-pending PHerc1545.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius\configs\gp_top_third_holdout.json`
  - `D:\vesuvius_data\outputs\w15_pherc0483b_20261202\ZERO_PENDING_FIRST_LETTERS_TABLE.md`

<a id="EXP-20261201-MAIN-015"></a>

### EXP-20261201-MAIN-015: PHerc1218-hx6 Tier-1 #3 Metal Detector full-scroll harvest (10,093.88 cm2, 12 Top-K NMS seeds, 12/12 ctrl=0.0)

- **Date:** 2026-12-01 · **Track:** first_letters · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + auditor)
- **Key metrics:** Audited PASS (receipt 8cd323d0, archive aebf0f59, argus_v2_step800 5ac94eaf, eligible 8.64um vol 20250521120456 FL+GP unclaimed): 10,093.88 cm2 in 5.74h on 96GB Blackwell (29.3 cm2/min), 208/208 chunks (205 screened + 3 resumed, 89 sparse skipped), 15,793 windows, 3,947 unique candidates (573 prior-read excluded across 4 meshes, 470 NMS suppressed), 12 Top-K NMS seeds (min_sep=15.765 mm, 6 fwd / 6 rev, 12/12 share_ctrl_50=0.0); #01 comp=2.4397 (7.21% vs 0.00% inf, 13 c60 / 137,701 px, peak_cycles=4.0, ct_lam=0.742, xyz=[4347.21,4783.17,10350.05]), #02 comp=1.5924 (3.37% vs 0.00% inf, 5 c60, xyz=[2970.79,3894.84,3846.56]), #03 comp=1.2805 (2.42% vs 0.00% inf, band_ratio=0.633); vc3d_growth_protocol valid (b0ee0b33, gen=165, VC3D-cc0c530 48e79e0d)
- **Rule it set:** Queue validated PHerc1218-hx6 vc3d_growth_protocol.json (b0ee0b33, 12 seeds, gen=165) behind Wave-14 PHerc1545-hx6; umbilicus_file=None requires multi-turn spiral chirality audit or dual-orientation --upright-recto-handed (det=+1) split-half blinding before reader triage.
- **Evidence:**
  - `D:\vesuvius_data\outputs\metal_detector_pherc1218_hx_20261201\PHERC1218_HX_HARVEST_RECEIPT.json`
  - `D:\vesuvius_data\outputs\metal_detector_pherc1218_hx_20261201\PHerc1218_hx\metal_detector_topk.json`
  - `D:\vesuvius_data\outputs\metal_detector_pherc1218_hx_20261201\PHerc1218_hx\vc3d_growth_protocol.json`

<a id="EXP-20261201-MAIN-012"></a>

### EXP-20261201-MAIN-012: Entry B live Linux VC3D-17502fd seed_1 2-scroll discovery: B1 beats B0 2/2 while binary 0-tolerance B2 stalls

- **Date:** 2026-12-01 · **Track:** dec_progress_prize · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm (colab-ops + focus-eng + auditor)
- **Key metrics:** hotfix_v3 (3158a2c2, fixing windcheck/doctor cwd relative-path bug) live seed_1 receipt (0d4c0199): B1 (resume_opt=local) beat stock B0 on 2/2 public scrolls — PHerc0846B accepted 9.63->14.35 cm2 (+49%), windcheck_crossings 1265->627 (-50%), dup -34%; PHerc0211 accepted 23.28->30.80 cm2 (+32%), largest conn +33%, crossings 515->420 (-18%), wrap jumps 102->79 (-23%), dup -19%; meanwhile naive 0-tolerance binary whole-patch rollback (B2/B3) stalled on stage 0 (0.30 / 1.31 cm2, 0 wrap jumps, retries=2)
- **Rule it set:** Use scheduled local-opt resumes (B1) as the proven core geometry gain and replace binary 0-tolerance whole-patch rollback (B2) with surgical defect-masked pruning / B3 recto-snap on B1 once seed_2/seed_3 complete; gate final Entry B release behind the 2-Family Blind Review.
- **Evidence:**
  - `D:\vesuvius_data\outputs\dec_entry_b_verify_20261130\seed1_snapshot\ENTRYB_SEED1_SNAPSHOT_RECEIPT.json`
  - `D:\vesuvius_data\outputs\entryb_hotfix_20261130\vesuvius-antiwarp-grow_hotfix_v3.tar.gz`

<a id="EXP-20261130-MAIN-009"></a>

### EXP-20261130-MAIN-009: 7-model blank-surround causal probe & post-MAD protected-core X' stabilization mechanism

- **Date:** 2026-12-01 · **Track:** ml_detector · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (detector-v2 + colab-ops + auditor)
- **Key metrics:** identity_diff=0.0 across all 7 models (core=128, feather=16, seed=42); proved ALL 5 pure 2.5D baselines lose 23.6%-30.9% of unseen PHerc0814 TPs under blank outer surround (argus_v2 0.6912 med=0.0954; r3_q4_v1_s250 0.7135 med=0.0679 pooled mean_d=-0.1292); post-MAD protected-core X' slashed PHerc0814 median shift 8.4x (0.0679->0.0081), pooled mean_d 5.9x (-0.1292->-0.0218), and lifted 0814_ret +10.7 pp (71.4%->82.0%) despite dead Local3D; SHAs a57e8410, 7ebbdd26, d3998d0f
- **Rule it set:** Next post-Wave-13/Entry-B Track A cycle: apply direct X' blank-surround regularization on standalone r3_q4_v1_s250 / argus_q4_v2_s250 (NO scratch Local3D multiplier) and test zero-training r3_q4_v1_s250 * v8in_q4_s500.
- **Evidence:**
  - `D:\vesuvius_data\outputs\detector-ml-v2-20261130\COUPLED_H1_V1_POSTMORTEM.md`
  - `D:\vesuvius_data\outputs\detector-ml-v2-20261130\colab_runs\BASELINE_CAUSAL_PROBE_V1_HARVEST_RECEIPT.json`
  - `D:\vesuvius_data\outputs\detector-ml-v2-20261130\colab_runs\baseline_causal_probe_v1_and_pareto.tar.gz`

<a id="EXP-20261130-MAIN-005"></a>

### EXP-20261130-MAIN-005: Live scrollprize.org/prizes official rules audit vs self-imposed policy matrix

- **Date:** 2026-11-30 · **Track:** prize_rules · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm (strategist)
- **Key metrics:** Published 2027 GP & FL wording bans higher-res scans of the submitted scroll volume only (winding_model_9um trained on PHerc0139/1667/Paris4 is permitted under literal text); spatially-disjoint scroll fine-tuning permitted; GP mandates Discord reg, <=8h target unrolling, 100% surviving recto, <=1 tifxyz/column, >=70% legibility, Docker image, VC3D integration, public W&B train/infer + fixed seeds + CC-BY-NC 4.0; SHA 62248fc5
- **Rule it set:** Distinguish official prize law from self-imposed strictness; post 3-sentence Discord organizer clarification on other-scroll rescan-trained weights before committing full scratch native-only PHerc0211 ink retrain CU.
- **Evidence:**
  - `D:\vesuvius_data\outputs\campaign_ops_20261130\OFFICIAL_PRIZE_RULES_MATRIX.md`
  - `D:\vesuvius_data\outputs\campaign_ops_20261130\live_rules_snapshot`

<a id="EXP-20261130-MAIN-004"></a>

### EXP-20261130-MAIN-004: Track A Option-2 harvest (argus_q4_canon_v2 + r3_q4_canon_v1) & 2.5D correlated-error diagnosis

- **Date:** 2026-11-30 · **Track:** ml_detector · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + detector-v2 + auditor)
- **Key metrics:** 264/264 tensors updated, 0 frozen, 34.55% pooled donor; argus_q4_v2_s500 hits 0/2 unseen PHerc0257 & 0/10 all other HNs except PHerc0826_z6700_f35 (2/12 new record); r3_q4_v1_s500 hits 130.8x 0846B fwd/rev (3/12 HN, 0/2 0257); r3_q4_v1_s250 hits 0.9478 PHerc0814 / 0.9876 0846B Cons-AUC; both 2.5D backbones hit correlated FP wall on PHerc0826_z6700_f35 motivating coupled_h1; SHA a326a754
- **Rule it set:** Include argus_q4_v2_s500 (4cf97096) and r3_q4_v1_s500 (c86bd499) in Wave-13 consensus diagnostics; build and run coupled_h1 (~6 CU warm-start from r3_q4_v1_s250 / argus_q4_v2_s250) to break the 2.5D correlated adhesion wall.
- **Evidence:**
  - `D:\vesuvius_data\outputs\detector-ml-v2-20261130\colab_runs\track_a_q4_canon_v2_meta_and_pareto.tar.gz`
  - `D:\vesuvius_data\outputs\detector-ml-v2-20261130\colab_runs\TRACK_A_Q4_CANON_V2_HARVEST_RECEIPT.json`

<a id="EXP-20261130-MAIN-003"></a>

### EXP-20261130-MAIN-003: det=-1 mirror-reversal fix, PHerc0191 multi-turn chirality lock & 3mm KD-tree val-bank upgrade

- **Date:** 2026-11-30 · **Track:** orientation_physics · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (focus-eng + detector-v2 + auditor)
- **Key metrics:** main@90f624b --upright-recto-handed enforces det=+1 pre-inference; PHerc0191 locked neg_z_down 3/3 VCTRK01 multi-turn spirals (1079-1465 deg, agr=1.0); PHerc0257_sc48 excluded at 1.158 mm 3D KD-tree (<3.0 mm); Option-2 val bank upgraded to 12 windows incl. 2 unseen PHerc0257 Cluster B; det=+1 adhesion decoy tarball packed; SHAs 80b68610, 07ef86ec, 1918a227
- **Rule it set:** ALWAYS run --upright-recto-handed (source Wave-13 panels from maps/autofocus/*_upright_raw.tif); run PHerc0191_hero02 in neg_z_down only and PHerc0257 Cluster A in 2x24 split-half both-orientation blinding.
- **Evidence:**
  - `D:\vesuvius_data\outputs\sweep-laser-focus-pherc0257-20261130\wave13_readiness_audit.json`
  - `D:\vesuvius_data\outputs\detector-ml-v2-20261130\pherc0257_wave12_kdtree_3mm_receipt.json`
  - `D:\vesuvius_data\outputs\adhesion_hn_control_bank_v1\jobp_adhesion_hn_det1.tar.gz`

<a id="EXP-20261130-MAIN-001"></a>

### EXP-20261130-MAIN-001: PHerc0846B-hx5 Metal Detector Step-0 calibration bullseye

- **Date:** 2026-11-30 · **Track:** first_letters · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + focus-eng)
- **Key metrics:** Top #1-#4 all <1.0 mm on awarded surface (#3 = 0.08 mm / 80 um) out of 9,583.53 cm2 screened, 0.00% ctrl FPR; SHA 657c3604
- **Rule it set:** Step-0 calibration PASSED; greenlight Tier-1 First Letters Atlas sweeps (PHerc0483B -> PHerc1545 -> PHerc1218 -> PHerc0257) and skip all 6 killed scrolls.
- **Evidence:**
  - `D:\vesuvius_data\outputs\metal_detector_pherc0846b_hx5_20261130\final_harvest`
  - `D:\vesuvius_data\outputs\metal_detector_20261129\GLOBAL_17SCROLL_ATLAS_QUEUE.json`

<a id="EXP-20261130-022"></a>

### EXP-20261130-022: Holonomy winding solver rejects 3/3 zero-margin sheet-switching rogues & live-CT seam audit on PHerc1667/PHerc0211

- **Date:** 2026-11-30 · **Track:** grand_prize_geometry · **Status:** VERIFIED_BREAKTHROUGH (counted as PROVEN_WIN) · **Scope:** PUBLIC_SAFE
- **By:** Claude Code R3 (ZERO ML)
- **Key metrics:** Pure-SciPy winding_solver.py (0 ML): 3/3 constructed zero-margin (<=0.0003 vx) sheet-switching rogues rejected (0 false joins, 0 honest contacts removed, 0 mislabelled nodes); honest adjacent-wrap patch kept & labelled +1 wrap; split-and-re-solve re-admits 3/3 halves cleanly. Live CT 48-chord seams: PHerc1667 16/16 (100%) different & 16/16 same; crushed PHerc0211 (9.362 um) 54/60 different (4 missed pressed sheets, 2 undecided) & 50/56 same (3 false, 3 undecided); suspect-band AUC 0.72 vs 0.57/0.45 controls; ruff 0, Zero-ML 0 hits, EMBARGO PASS (305 files across 13 targets), SHA f2161d39
- **Rule it set:** Pair global holonomy winding synchronization (winding_solver.py) with Neon Engine A 3D foliation for PHerc0211; never rely on local CT chord/ridge tracking alone (18/20 false flags on real ridge tracking, 4/60 missed pressed-sheet seams on PHerc0211). Note: PHerc0211 volumes.pick_seed sits outside papyrus (requires 160 vx inward shift).
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\vesuvius-antiwarp-grow\src\vesuvius_antiwarp_grow\winding_solver.py`
  - `C:\dev\projects\active\vesuvius-dec-open-source\vesuvius-antiwarp-grow\manifests\pherc1667_pherc0211_moonshot_receipt.json`
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\embargo_audit_round3_final_all.json`

<a id="EXP-20261130-018"></a>

### EXP-20261130-018: Exact <=480 person-minute queueing & defect-rate proof for PHerc0211

- **Date:** 2026-11-30 · **Track:** grand_prize_2027 · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** GPT-6 Pro
- **Key metrics:** T0=120m, c=6m/job (max 60 jobs): 15,000 cm2 requires <=0.311 jobs/100cm2 (Poisson 97.5%, >=99.843% unattended) or <=0.160 jobs/100cm2 (clustered b<=5, >=99.919% unattended); blanket 6s/seam review on 29,750 seams takes 2,975 min (49.6h, 6.2x over limit); SHA pending
- **Rule it set:** Blanket seam review is mathematically infeasible; build global winding/foliation graph where 1 human constraint triggers global refitting, targeting <=0.16-0.31 interventions/100cm2.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\PHerc0211_8HR_QUEUEING_PROOF_AND_PRIZE_PORTFOLIO.md`

<a id="EXP-20261130-017"></a>

### EXP-20261130-017: Engine B Zero-Label, Zero-Weights Physical Carbon-Ink Decomposition on Live 9.362um Scrolls

- **Date:** 2026-11-30 · **Track:** ml_detector · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Gemini 4 Neon (Extra High)
- **Key metrics:** 0 trained weights: PHerc0846B apanta pixel AUC 0.6366 (crackle 0.6750, zeta=+3 0.7100), aggregated 187um AUC 0.7115 (crackle 0.7497), 3.40-3.65x F/R, 2.70x vs same-sheet blank; PHerc0139-w035 clean tiles 0.622->0.7554 AUC; synthetic adhesion AUC 0.9537; exposed blank recto-burnishing baseline (+0.0226, B1) & fused verso contamination on PHerc0211 (recto zeta=+2 0.6155, B2); SHA 2d20ad4a
- **Rule it set:** Feed exact [B, P_ortho, A_persist, K_odd, adhesion] channels + antisymmetric parity (h(X)-h(X_rev)) + margin baseline calibration into ~36 CU SSL dual-branch pilot; swap PHerc0139 calibration seed to confirmed native-only pre-rescan labels for strict 2027 GP.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\herculaneum-inverse-lab\src\herculaneum_inverse_lab\physical_decomposition.py`
  - `C:\dev\projects\active\vesuvius-dec-open-source\herculaneum-inverse-lab\results\figures\theorem2_snr_and_selectivity.png`

<a id="EXP-20261130-016"></a>

### EXP-20261130-016: Engine A Tear-Aware Ambrosio-Tortorelli Global Winding Foliation (Synthetic + Live PHerc0211/PHerc0846B)

- **Date:** 2026-11-30 · **Track:** geometry_unwrapping · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Gemini 4 Neon (Extra High)
- **Key metrics:** Synthetic zero-gap pinch + 1.75-wrap slip crack: 0 wrong-wrap jumps, 100% crack recall, 0.0% pinch false-tear, 4.0x lower MAE (0.0109 vs 0.0441), 0 foldovers (0.94s CPU). Live unsupervised S3 (9.4-9.7s CPU): PHerc0211 15.07x wrap compression (10.6 deg), PHerc0846B 11.22x (6.2 deg); SHA 2d20ad4a
- **Rule it set:** Prototype 3D Level-2 tangent-synchronized Ambrosio-Tortorelli foliation (~6 CU) to fix hairpin sign-flip (A1) and collapse PHerc0211 human stitches to O(10-50) (<1h).
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\herculaneum-inverse-lab\GRAND_UNIFIED_TREATISE.md`
  - `C:\dev\projects\active\vesuvius-dec-open-source\herculaneum-inverse-lab\results\live_proof_receipt.json`

<a id="EXP-20261130-010"></a>

### EXP-20261130-010: PHerc0257 Cluster A Block-Shuffle B=128 paradox resolved

- **Date:** 2026-11-30 · **Track:** first_letters · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Director
- **Key metrics:** sc09 within_tile=0.8929 (>0846B 0.8445) vs global_ov05=0.1175 due to 96.8% blank crop (71/81 blank blocks); hero01 collapse (0.08/-0.02) due to local stretch step_p99=35.10 vx (vs sc09 22.59) + 1.77% core60; SHA 0a37dbe9
- **Rule it set:** Seed Cluster A uncut expansion strictly from glass-flat sc09; do not treat sparse-crop global_ov05 drop as a kill.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\PRIVATE_ORIENTATION_AND_BLOCKSHUFFLE_AUDIT.md`

<a id="EXP-20261130-009"></a>

### EXP-20261130-009: Multi-turn (>=360 deg) public spiral-chirality law

- **Date:** 2026-11-30 · **Track:** orientation_physics · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Codex
- **Key metrics:** 6/6 (100%) agreement: CW->+Z down (0211/0139/0814), CCW->-Z down (1667/Paris4/172); PHerc0009B det=+0.999885; SHA 05586ed0
- **Rule it set:** Use >=360 deg multi-turn traced sheets to lock pos_z_down vs neg_z_down; abstain when max span <360 deg.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\paris4-title-hunt\results\public_spiral_chirality_calibration.json`

<a id="EXP-20261130-008"></a>

### EXP-20261130-008: Pure-geometry 2x3 adversarial multi-patch seam stitcher on real PHerc1667

- **Date:** 2026-11-30 · **Track:** geometry_unwrapping · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Claude Code
- **Key metrics:** 0/6 wrong-wrap joins (+18 vx rogue rejected), 0 tear bridges, 0.00 cm2 provenance duplicates, 99.59% valid-area retention, p95 15.82%->8.56%, 97s CPU; 705 tests, 0 ML
- **Rule it set:** Pair with cycle-holonomy + live-CT valley solver (Round 3) to close the thin 3.4-vx wrong-wrap margin on crushed PHerc0211.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\vesuvius-antiwarp-grow\src\vesuvius_antiwarp_grow\seam_stitcher.py`

<a id="EXP-20261130-007"></a>

### EXP-20261130-007: Pure-SciPy MIT ARAP isometric flattener on real PHerc1667 (743,972 nodes)

- **Date:** 2026-11-30 · **Track:** geometry_unwrapping · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Claude Code
- **Key metrics:** p50 4.22%->2.72%, p95 15.93%->8.58% (-46.1%), max 102.3%->50.6%, 0 foldovers, <=0.0005 vx 3D dev, 34s CPU; 5mm isolated windows still need 5.5% p95 (intrinsic Gaussian curvature); SHA 908fff13
- **Rule it set:** Use arap_flatten.py as core Jan $20k engine; calibrate stretch gates to intrinsic curvature floor (not arbitrary 5% unslit).
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\vesuvius-antiwarp-grow\manifests\pherc1667_assembly_benchmark_receipt.json`

## Blockers, traps and constraints

Problems found, and limits we must respect.

| ID | Date | Track | Title |
|---|---|---|---|
| [EXP-20261207-MAIN-047](#EXP-20261207-MAIN-047) | 2026-12-07 | prize_3d_ink | 0-CU MIT scrollprize/stos (25.57M) vs Arm T Benchmark: stos_up4 Crushes Arm T on In-Domain PHerc0139-w040 (wAP 0.919, 4.5x Lift, -0.458 Verso Bleed), While Unseen PHerc0846B Exposes standardization='none' Intensity Shift & Per-Crop CDF-Match Collapse |
| [EXP-20261205-MAIN-044](#EXP-20261205-MAIN-044) | 2026-12-05 | prize_3d_ink | Handoff item 5 pre-audit (0 CU): none of the modern 9 um donor candidates (PHerc0343 via 0343P, PHerc0500P2, lower-2/3 PHerc0125) can be staged as a labelled ink donor without overriding a standing project rule; the +/-1667 A/B needs no new bank (--exclude-parents PHerc1667 on the signed det=+1 bank) |
| [EXP-20261205-MAIN-041](#EXP-20261205-MAIN-041) | 2026-12-05 | prize_3d_ink | Phase 1B flat l_ink diagnosed on CPU (0 CU): the ink head learned only a global negative bias; no wiring, sign or weighting bug; the training shards give no consistent ink signal along the normal (PHerc0139 does), and the small readout could not have found one in 160 updates |
| [EXP-20261205-MAIN-039](#EXP-20261205-MAIN-039) | 2026-12-05 | infra_ops | Colab Ultra ops traps from Phase 1B: top-tier 503 streaks, 100 MiB upload parts failing, numcodecs missing on GPU VMs, Git-Bash path mangling of WSL colab calls; brain backup verified on Drive |
| [EXP-20261205-MAIN-038](#EXP-20261205-MAIN-038) | 2026-12-05 | prize_3d_ink | Phase 1B Clean Stage-1 PairedFaceStudent3D Baseline (A100-40GB, 160 updates, 10.66 CU): NULL RESULT - raw/EMA/soup at chance cross-scroll, below constant on same-scroll val, ink loss flat, no PHerc0846B stroke localization |
| [EXP-20261205-CLAUDE-009](#EXP-20261205-CLAUDE-009) | 2026-12-05 | strategy_governance | Constraint: changes reach main only through a pull request, never by a direct push, fast-forward or local merge; GitHub does not enforce this on the private repository, so it holds only while every session keeps it |
| [EXP-20261205-CLAUDE-008](#EXP-20261205-CLAUDE-008) | 2026-12-05 | prize_3d_ink | Correction: MAIN-037's baseline command sets no update cap and no metering run; a Stage 1 receipt without the new check fields may come from an interrupted run as well as from older code; and the final model must retrain from what is submitted, including the training data the repository links |
| [EXP-20261205-CLAUDE-007](#EXP-20261205-CLAUDE-007) | 2026-12-05 | prize_3d_ink | docs/prize-rules.md now carries the $150K rules it lacked, re-read live on 5 December: the model may be run on the reserved regions during development, the final model must retrain reproducibly from what is submitted, scoring favours ink kept to one sheet in a thin slab around the recto, blending overlapping crops is the only step that may look past a crop, other scans of a reserved region are reserved too, the form asks for one GitHub repository that links all required training data, and the EduceLab Data License bars redistribution without written approval |
| [EXP-20261205-CLAUDE-004](#EXP-20261205-CLAUDE-004) | 2026-12-05 | prize_3d_ink | Three things to settle before or in the Stage 1 baseline: the job has no compute cap, the sampler gives one zero-ink PHerc0009B piece 12.5% of all draws, and 60 of the 160 training pieces are oriented on the geometry witness alone |
| [EXP-20261205-CLAUDE-002](#EXP-20261205-CLAUDE-002) | 2026-12-05 | prize_3d_ink | Correction: argus-v3-ik-clean is banned for the $150K prize, so the teacher lists in MAIN-019, MAIN-020, MAIN-021 and MAIN-028 are out of date on that point; reader-v3 and reader-v4 stay cleared |
| [EXP-20261202-MAIN-020](#EXP-20261202-MAIN-020) | 2026-12-02 | compliance_lineage | $150K 3D Ink Teacher Provenance Audit: All 5 Fine-Tuned HN Checkpoints TAINTED; All 4 Stock Base Models 100% CLEAN |
| [EXP-20261130-023](#EXP-20261130-023) | 2026-11-30 | grand_prize_geometry | Slit-ARAP curvature floor discovery on 743,972-node PHerc1667: distributed roughness (18,239 rad abs vs 10.5 rad net) |
| [EXP-20261130-012](#EXP-20261130-012) | 2026-11-30 | compliance_lineage | 2027 $1M Grand Prize target list & 53-repo native-only lineage census |
| [EXP-20261130-011](#EXP-20261130-011) | 2026-11-30 | orientation_physics | Systemic det=-1 horizontal mirror-reversal on 59.4% of VC3D patches |

<a id="EXP-20261207-MAIN-047"></a>

### EXP-20261207-MAIN-047: 0-CU MIT scrollprize/stos (25.57M) vs Arm T Benchmark: stos_up4 Crushes Arm T on In-Domain PHerc0139-w040 (wAP 0.919, 4.5x Lift, -0.458 Verso Bleed), While Unseen PHerc0846B Exposes standardization='none' Intensity Shift & Per-Crop CDF-Match Collapse

- **Date:** 2026-12-07 · **Track:** prize_3d_ink · **Status:** VERIFIED_LIMIT_DISCOVERY (counted as BLOCKER_FOUND) · **Scope:** PRIVATE_INTERNAL
- **By:** Antigravity (0-CU CPU Benchmark: scripts/eval_stos_baseline.py, verified read-only by verifier)
- **Key metrics:** 0.00 GPU CU (312.732s CPU wall, D: NOT Dirty). Model: MIT scrollprize/stos stos-25.57m-linear-fs4.pt (25,572,369 params, SHA-256 6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba, TOCTOU-free in-memory weights_only=True load, weights_key='teacher', update=100000, 0 GP-13 overlap, standardization='none') vs Paul-cleared Arm T (reader-v3 ea405417 + reader-v4 d3bf96b9, provenance verified) on roi_side=96, up4_step_vx=31 (64 non-overlapping windows). (1) PHerc0139-w040 (eval_clean, human labels, stos_in_domain_scroll=True, n_pos=9318, n_neg=2311): stos_up4 wAP=0.91855 (+0.12366 lift, 4.5x Arm T's +0.02742), clAUC=0.82427 (+0.31457 vs Arm T 0.50970), clAP=0.39609, rocAUC=0.72934, bestSlab +-4vx (0.92321), versoR=0.43883 (-0.45819 vs Arm T 0.89702), wrapR=0.81530 (-0.22997 vs Arm T 1.04527), airR=0.06982 (6.9x lower than Arm T 0.47931); stos_native wAP=0.86544 (+0.07055); stos_up4_cdf collapsed wAP=0.67630 (lift=-0.11859, rocAUC=0.31286); arm_t wAP=0.82231 (+0.02742, versoR=0.89702, airR=0.47931). (2) PHerc0846B_apanta (known_answer, unseen by stos, stos_in_domain_scroll=False, clean-margin <=0.26 vs >=0.50, n_pos=2917, n_neg=3994): stos_native wAP=0.58793 (+0.16459, clAUC=0.91950, bestSlab +-1vx 0.59714); stos_up4 wAP=0.45208 (+0.02874, recto_mean=0.01258) degraded by standardization='none' cross-scroll intensity shift; stos_up4_cdf wAP=0.66584 (+0.24249, versoR=0.46268, airR=0.00858) but collapsed PHerc0139; arm_t wAP=0.87677 (+0.45343, includes reader-v3 proxy overlap caveat).
- **Rule it set:** Warm-start Dec 18 Gate 1 (<=12 CU) from MIT stos-25.57m-linear-fs4.pt (25.57M residual 3D U-Net with spacing-conditioned FiLM layer, 0 GP-13 overlap), DROP per-32^3 --cdf-match (falsified: collapses PHerc0139-w040 to -0.11859 lift), add intensity/contrast augmentation (or papyrus-masked standardization) to fix standardization='none' cross-scroll shift, and train on 9 um clean scrolls with stos CATEGORY_SHARES sparse BCE + Frag1 IR loss (Gate 1) and training-only wider-crop (>2.5 mm) cubic-spline distillation (Gate 2).
- **Evidence:**
  - `docs/research/STOS_0CU_BASELINE_20261207.md`
  - `D:\vesuvius_data\outputs\stos_baseline_20261207\STOS_0CU_BENCHMARK_SUMMARY.json`
  - `D:\vesuvius_data\external\stos_20261205\STOS_WEIGHTS_MANIFEST.json`

<a id="EXP-20261205-MAIN-044"></a>

### EXP-20261205-MAIN-044: Handoff item 5 pre-audit (0 CU): none of the modern 9 um donor candidates (PHerc0343 via 0343P, PHerc0500P2, lower-2/3 PHerc0125) can be staged as a labelled ink donor without overriding a standing project rule; the +/-1667 A/B needs no new bank (--exclude-parents PHerc1667 on the signed det=+1 bank)

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Opus 5.5 thread (zero-cost audit: S3 listings, public meshes, firewall and orientation code run unchanged; no repository code changed)
- **Key metrics:** PHerc0343/0343P: 9 S3 segments, none with ink-labels; only known label HF ink/unused/P343p/20250511003658; firewall code allows it (alias -> PHerc0343, not GP), but train_ink_detector PROTECTED_ANCHOR_SCROLLS and cross_scroll_v2 FREEZE keep PHerc0343 as a protected anchor (the 3D firewall's whole-scroll exclusions do not include it); geometric witness: 6/8 meshes agree +1, the labelled 20250511003658 and 20250902170447 contested. PHerc0500P2: 1 of 46 segments labelled (20250825181859--1, 2.215 um, buried layer), excluded by the signed 11-25 Stage A audit (ancestry unresolved); witnesses decisively contested (curvature -1 at 0.29, radial +1 at 0.83). PHerc0125: no S3 segments or labels; own 11-27 patches z8200_f35 (z 6,156-10,145) and z8200_f70 (6,234-10,186) pass the firewall with a 96-vx halo (3,579-3,620 slices below 13,861), unlabelled, f70 agrees -1, f35 contested; z14300_f35 (12,413-16,249) and z14300_f70 (12,903-15,977) cross the reserved top third (firewall refuses). Signed bank stage1_bank_20261204_det1 (208 shards): train ink shards Paris4 30 + PHerc1667 20 (7.91 um), PHerc0814 10 (9.362), PHerc0009B 10 (8.64); --exclude-parents PHerc1667 drops PHerc1667's 40 shards.
- **Rule it set:** Do not stage PHerc0343P, PHerc0500P2 or PHerc0125 shards as labelled donors without tee's explicit decision (retiring the PHerc0343 anchor, or overriding the signed PHerc0500P2 exclusion). Never use the 11-27 PHerc0125 z14300 patches. Run the -1667 arm with --exclude-parents PHerc1667 on the existing signed bank; no new bank or PR.
- **Evidence:**
  - `D:\vesuvius_data\outputs\item5_donor_preaudit_20261205\PREAUDIT.md`
  - `D:\vesuvius_data\outputs\item5_donor_preaudit_20261205\preaudit.json`
  - `D:\vesuvius_data\outputs\item5_donor_preaudit_20261205\item5_preaudit.py`
  - `C:\vesuvius_staging\item5_preaudit_20261205\meshes`

<a id="EXP-20261205-MAIN-041"></a>

### EXP-20261205-MAIN-041: Phase 1B flat l_ink diagnosed on CPU (0 CU): the ink head learned only a global negative bias; no wiring, sign or weighting bug; the training shards give no consistent ink signal along the normal (PHerc0139 does), and the small readout could not have found one in 160 updates

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Opus 5.5 thread (CPU diagnosis with scratch scripts; the existing model and loss run unchanged; no repository code changed) + GPT-6.2 Sol (medium) hermetic second opinion via Codex CLI
- **Key metrics:** Question (coordinator, 12-05): why l_ink stayed flat (0.723 first step / 0.734 first-20 mean -> 0.721 last window, MAIN-038) while l_mid 1.14->0.89, l_axis 0.66->0.54, l_verso 0.65->0.55 fell. (1) What the run learned, measured on the Phase 1B raw_final checkpoint with the trainer's own model and loss on 48^3 crops (CPU): the recto AND verso ink logits are about -0.30 on every crop (ink-rich, ink-free PHerc0009B, PHerc0257 blank scroll alike; both faces within 0.02; fresh init +0.03..+0.04), with no in-crop discrimination (recto-logit AUC vs labels 0.36-0.49); a single constant logit reproduces the final l_ink on all 6 crops to within 0.01 (trainer smoothing 0.975/0.025 and pos_weight rule); l_ink rose on ink crops (0.69/0.77/0.68/0.67 -> 0.75/0.78/0.84/0.84) and fell on ink-free and blank crops (0.71 -> 0.56), so the logged mean stayed flat. Every ink-related term except the recto term pushes the logit down everywhere: l_verso (all-zero target, weight 0.4, faces share the MLP), the 320/640 zero-ink micro-steps (82 PHerc0009B, 71 PHerc1667, 80 PHercParis4, 87 PHerc0257 window-scale blanks), and l_soft (unweighted BCE on band prevalence ~0.3); the recto term is nearly flat between +0.04 and -0.30 over this crop mix. (2) Why it could not discriminate: (a) the readout's raw inputs carry no shared signal: along the bank's TRUE signed normal a class-balanced linear readout of 25 CT taps reaches held-out-block AUC 0.72/0.58/0.60/0.66/0.56 per shard (PHerc0814 0000, PHerc1667 0100, PHercParis4 0040, 0050, PHerc0009B 0020; balanced-BCE drop 0.6-10.3%), but one readout shared across those shards gets AUC 0.45-0.59 on them (BCE drop -0.3..+0.8%) and 0.52/0.52/0.50 on PHerc0814 val 0140 and PHerc0139 eval 0148/0164; locally matched (same 16^3 block) ink-minus-blank CT along the signed normal averages +11.2/+8.3/+4.9 grey levels over +1..+3 vx (the bank's recto side) in PHerc0814 val and PHercParis4 0050/0040, +8.6/+3.4 over -1..-3 vx (the other side) in PHerc0139 eval 0148/0164, and peaks away from the face or nowhere in PHerc0814 train (+11.5 at -4 vx), PHerc1667 (+2.9 at 0) and PHerc0009B (+4.1 at +4.5 vx), so even the train and val parts of one PHerc0814 segment disagree; in PHercParis4 the sheet under ink also sits 0.14-0.28 vx further along +normal than under blank; (b) the learned inputs are starved: l_ink's gradient on the shared trunk is 2-4% of l_axis's at init (0.017-0.034 vs 0.46-1.09) and 10-21% at the end (0.07-0.23 vs 0.68-1.45); the appearance head gets 0.002-0.054 from l_ink; (c) the taps are read along a predicted axis that is still near random in the band (mean \|cos\| with the label normal 0.43-0.66 at the end vs 0.36-0.59 at init; 0.5 for a random direction); l_side stayed at chance; (d) 160 AdamW updates at peak 3e-4 with cosine decay let each weight move about 0.027 in total. (3) Ruled out: a code defect or wiring fault (CLAUDE-003/005 wiring checks; Sol finds none), a sign error in the training target (the recto face is routed by the bank's signed normal), class weighting alone; the PHerc0257 window-scale blanks carry no ink labels (all 20 shards ink=0), so the blank-l_soft inconsistency Sol noted does not occur in this bank. (4) Label alignment: tangential 3D label-shift scan v2 worked on 3/8 shards; zero shift ranks 7th/32nd/25th of 49, best shifts at the scan edge in 2 of 3; inconclusive, not ruled out (v1 was confounded by a moving voxel set and regional trends). (5) Independent second opinion, GPT-6.2 Sol medium (hermetic bundle of code, receipt and CPU outputs, no author conclusions): same reading (negative bias, no discrimination, no defect); ranks readout/feature design 38%, competing losses and weak trunk ink gradients 22%, label misalignment 14%, sampler mix 10%, optimisation budget 8%, wrong recto sign 5%, class weighting 2%, code defect 1%; ~40% sure of its top cause. (6) Reference, organizers' open stos model (read on the web, not run): 25.57M residual 3D U-Net with a dense per-voxel head, one weighted BCE on sparse scribble labels (ink vs no_ink/verso/verso_fibre/air) with ink at half the weight of every ink-bearing crop, 100,000 updates, trained at 2.2-2.4 um on PHerc1667/0139/Paris4/0814/0009B/0500P2; reportedly does not work natively at 9 um (author, Discord); it differs from Phase 1B in label type, loss mix, readout reach and budget. (7) Context check (model-free, added after Sol's review, predictions written before running): class-balanced logistic readout of 13 offsets along the TRUE signed normal from raw CT (A0), high-passed CT (A1), multi-scale high-passed CT (A2), A2+raw (A3); one readout fitted on the 5 training shards -> PHerc0814 val 0140 / PHerc0139 w040 0148 / w045 0164 AUC 0.53/0.54/0.50 (A0), 0.55/0.49/0.70 (A2), 0.56/0.43/0.58 (A3); within-segment pairs (fit on all of one shard, test on the other): PHercParis4 0040<->0050 0.45-0.47 (all arms, below chance), PHerc0814 train 0000<->val 0140 0.50-0.59, PHerc0139 w040<->w045 0.72/0.63 (A0) to 0.85/0.69 (A3); context lifts own-shard fits (0.55-0.72 -> 0.60-0.77) but not cross-scroll transfer; predictions held except Paris4 within-pair (predicted >=0.58) and A2 on w045. Reading: the cue along the normal is consistent inside PHerc0139 but not inside the training segments, so the training shards' 3D labels either miss the ink layer or mark ink too faint at 8-9 um; bank normal snaps differ by scroll (PHerc0814 0/+4 um, PHerc1667 -12, PHercParis4 +28/+32, PHerc0009B -8/-16, PHerc0139 +8/-4). (8) Queued, not yet run: the 0-CU fixed-crop overfit check (48^3, 150 steps, fresh init): F ink-only lr 3e-4 and H ink-only with bank normals on 4 training-scroll crops (held out PHerc0814 val, PHercParis4 0040, PHerc0139 w040), F-0139 and H-0139 on 4 PHerc0139 w040 crops (held out w045; throwaway diagnostic, no model kept), G full loss, F2 ink-only lr 1e-3; starts after another session's render frees the PC; predictions recorded before running: F training l_ink falls >=20% (Sol 25-50%) with held-out AUC 0.45-0.58, F-0139 falls >=20% with held-out w045 mean AUC >=0.60, H at least as much as F (Sol 25-55%), H-0139 >= F-0139 held-out, G falls less than F (Sol 10-30%), F2 falls more than F. Confidence: ~85-90% not a bug and bias-only; ~50% the training data (labels vs ink layer or visibility) is the main limit, ~30% the model (readout reach, starved features, budget), ~20% other or mixed. A void first pass of the local-contrast and ceiling checks read normal_xyz's x and z in the wrong order; kept under results/void_swapped_axes, superseded.
- **Rule it set:** Do not spend more Stage-1 CU on the paired-face recipe with these training shards as they are: in short runs it can only learn a global bias. First read the queued fixed-crop overfit (training-scroll crops vs PHerc0139 crops): if it learns and transfers on PHerc0139 but not on the training scrolls, fix the training labels (where the 3D labels sit relative to the ink layer in PHerc0814/1667/Paris4/0009B, against PHerc0139) before any model change; if ink-only l_ink does not fall even at lr 1e-3, the ink path has a structural block. The decision-grade model test is a short same-bank A/B of the paired-face readout against a dense per-voxel ink head with a single ink objective and a fixed ink share per ink-bearing crop (stos is a public example). stos trained on PHerc0139 and PHerc0814, so our bank's 0139 eval and 0814 val splits are not clean tests for anything built on stos. Any model-free CT check must read normal_xyz channels as (x, y, z) against (z, y, x) voxel axes.
- **Evidence:**
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\DIAGNOSIS.md`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\grads_mini48.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\profile_ceiling_mini.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\side_local_mini.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\side_profile_mini.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\label_shift_scan_v2_mini.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\context_ceiling_mini.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\scripts\context_check_predictions.txt`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\sol_second_opinion\sol_inkdiag.md`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\scripts\run_overfits.sh`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\scripts\queue_overfit_after_render.sh`

<a id="EXP-20261205-MAIN-039"></a>

### EXP-20261205-MAIN-039: Colab Ultra ops traps from Phase 1B: top-tier 503 streaks, 100 MiB upload parts failing, numcodecs missing on GPU VMs, Git-Bash path mangling of WSL colab calls; brain backup verified on Drive

- **Date:** 2026-12-05 · **Track:** infra_ops · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Opus 5.5 thread
- **Key metrics:** G4 -> H100 -> A100 --high-mem -> A100 retry loop (45 s between cycles) got HTTP 503 on all four for cycle 1 and on G4/H100/A100-hm in cycle 2; standard A100 granted at 16:40:48Z after ~23 min. colab-cli 0.8.0 uploads of 100 MiB parts failed; 64 MiB parts (32 parts, 6 workers) succeeded and every part was SHA-verified on /content before reassembly. The GPU VM image lacks numcodecs (zarr shard decode), so the worker pip-installs it. 'colab usage' reports balance and rate (use it before and after a run for exact CU). From Git Bash, wsl.exe calls need MSYS_NO_PATHCONV=1 or a script under /mnt/c, otherwise /home/... paths are rewritten to C:/Program Files/Git/.... Workstream A: campaign brain archive 7,000,233 bytes SHA c158aa57..., Drive file 1mm_IenxOdCdzPJlrNwAodZTgp61wjZ_3, receipt D:\vesuvius_data\cache\CAMPAIGN_BRAIN_BACKUP_RECEIPT.json mirrored to Drive with equal SHA. D: (FAT32 HITACHI) still reports HealthStatus Warning / Full Repair Needed: chkdsk D: /f is the owner's step.
- **Rule it set:** Budget ~20-25 min of 503 retries before a top-tier GPU arrives; never fall back to L4/T4. Upload in 64 MiB parts and SHA-verify each on the VM. Install numcodecs in every GPU worker. Read 'colab usage' at allocation and after stop and report the balance difference as the CU spent. Run chkdsk on D: before the next heavy job writes there.
- **Evidence:**
  - `D:\vesuvius_data\cache\CAMPAIGN_BRAIN_BACKUP_RECEIPT.json`
  - `G:\My Drive\vesuvius_stage1_bank_20261203\CAMPAIGN_BRAIN_BACKUP_RECEIPT.json`
  - `D:\vesuvius_data\outputs\stage1_baseline_20261205\run_logs`

<a id="EXP-20261205-MAIN-038"></a>

### EXP-20261205-MAIN-038: Phase 1B Clean Stage-1 PairedFaceStudent3D Baseline (A100-40GB, 160 updates, 10.66 CU): NULL RESULT - raw/EMA/soup at chance cross-scroll, below constant on same-scroll val, ink loss flat, no PHerc0846B stroke localization

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Opus 5.5 thread (ran main@27f2309 scripts/colab_pipeline/job_stage1_paired_face.py unchanged; no training/optimizer/dataloader code written or edited)
- **Key metrics:** Run: standard A100 40 GB (G4, H100 and A100-high-mem all HTTP 503 for two cycles; A100 granted 16:40:48Z), bf16 autocast + fp32 weights/loss, torch 2.14.1+cu130, 160 updates x effective batch 4 (micro 1 x accum 4) = 640 training crops of 192^3, AdamW lr 3e-4 (8-step warmup, cosine to 3e-5), wd 0.01, seed 20261204, EMA decay 0.96875, soup of steps 100/120/140/160, 362,162 trainable / 0 frozen params, gradient audit passed (110/110 tensors updated, 0 terms never supervised, 0 non-finite skips), 16.71 s/update, train 2,673 s, total wall 3,012 s, peak ~14.2 GB. Bank: det=+1 manifest SHA 05978570..., 160 shards used (16 Frag1 skipped), parent draws 0009B 158 / 0257 87 / 0814 83 / 1667 163 / Paris4 149. Locality receipt PASS (diff 0.0), checkpoint reload PASS; ckpt SHAs raw 0a2e7c87..., ema bbc30a79..., soup 9220ad6a.... UNCENSORED METRICS (weighted AP vs prevalence; +48um null AP; Z-shuffle null AP; ROC AUC; 3-px centerline AUC/AP; recall at 1/2/4/8% blank FPR; -28um wrong-face bleed; air spill): eval_clean PHerc0139 w040+w044 (prevalence 0.43869): raw 0.45857 (+48 0.44936, Zshuf 0.44446, AUC 0.51936, clAUC 0.54451, clAP 0.01358, R 0.0120/0.0251/0.0513/0.1000, bleed 0.7296, air 0.2364); EMA 0.45988 (+48 0.45083, Zshuf 0.44735, AUC 0.52291, clAUC 0.53837, clAP 0.01289, R 0.0110/0.0238/0.0503/0.0999, bleed 0.7341, air 0.2543); soup 0.45928 (+48 0.44940, Zshuf 0.44581, AUC 0.52098, clAUC 0.53705, clAP 0.01294, R 0.0112/0.0241/0.0511/0.1004, bleed 0.7329, air 0.2490). Best AP lift over the +48um displaced null = +0.009. val_same_scroll PHerc0814-val (prevalence 0.45493): raw 0.41712 (AUC 0.45398), EMA 0.41975 (AUC 0.45501), soup 0.41907 (AUC 0.45470) - all BELOW the constant predictor and below the +48um null (0.449-0.451). eval_w045_diagnostic (separated, prevalence 0.31560): raw 0.31228, EMA 0.30673, soup 0.30691 (AUC 0.476-0.483). all_zero_predictions=True at 0.5 for every variant/split. Latency ~823 ms per 256^3 cube (p95 ~835) on A100. Loss: l_ink first-20 mean 0.734 -> last-20 0.721 (flat) while l_mid 1.120->0.893, l_axis 0.659->0.541, l_verso 0.643->0.551 fell. PHerc0846B_apanta known-answer cube (256^3 at 6774/3120/3686, CT-only strict single crop, EMA, CPU 362 s): mean prob recto 0um 0.212 / verso -28um 0.251 / +48um 0.125, frac>=0.5 = 0 everywhere, Pearson vs awarded reader-v3 map -0.040 / -0.074 / -0.109 and negative at every shift -64..+64um (best -16um r=-0.038); projections show papyrus fibre texture, not strokes. Exact CU 10.66 by account balance (3272.21 at allocation -> 3261.55 after stop; includes the killed 800-update attempt and staging). VM s1b stopped 17:50:06Z after TAR_VERIFIED c39f691b...; 0 active assignments at 18:04Z.
- **Rule it set:** This is a null result for this exact recipe at 640 crops, NOT a falsification of PairedFaceStudent3D or of 3D ink: do not cite it as a dead end, and do not repeat it or launch a longer copy of it before the Track A owners (Codex/Antigravity) diagnose on CPU at 0 CU why l_ink stayed flat while the geometry heads learned. At 16.7 s/update on A100-40GB the planned 800 updates would cost ~3.7 h (~36 CU), above the 12-15 CU Phase 1B budget, so the run was cut to 160 updates (owner-visible deviation). PHerc0306B stays untouched (0846B probe not crisp). Phase 1C / Stage-2 were NOT launched. Lock-B cap: 49.48 - 10.66 = 38.82 CU left.
- **Evidence:**
  - `D:\vesuvius_data\outputs\stage1_baseline_20261205\stage1_baseline_v1\STAGE1_PAIRED_FACE_RESULTS.json`
  - `D:\vesuvius_data\outputs\stage1_baseline_20261205\stage1_baseline_v1\checkpoints\stage1_training_receipt.json`
  - `D:\vesuvius_data\outputs\stage1_baseline_20261205\stage1_baseline_v1_results.tar.gz`
  - `D:\vesuvius_data\outputs\stage1_baseline_20261205\ALL_STAGE1_PAIRED_FACE_DONE.json`
  - `D:\vesuvius_data\outputs\stage1_baseline_20261205\STAGE1_READOUT_v1.md`
  - `D:\vesuvius_data\outputs\stage1_baseline_20261205\visual_probe_0846b\VISUAL_PROBE_RECEIPT.json`
  - `D:\vesuvius_data\outputs\stage1_baseline_20261205\visual_probe_0846b\panel_recto_verso_air_reference.png`
  - `G:\My Drive\vesuvius_stage1_bank_20261203\stage1_baseline_v1_results.tar.gz`

<a id="EXP-20261205-CLAUDE-009"></a>

### EXP-20261205-CLAUDE-009: Constraint: changes reach main only through a pull request, never by a direct push, fast-forward or local merge; GitHub does not enforce this on the private repository, so it holds only while every session keeps it

- **Date:** 2026-12-05 · **Track:** strategy_governance · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (branch claude/project-thread-5i51o4, pull request 4)
- **Key metrics:** Pull-request-only changes to main: tee's go-ahead by voice on 5 December, passed on by the project coordinator (project chat, 20:22 UTC). tee's written project instructions already require an independent review of every pull request (from Codex, an Antigravity Gemini session or a separate Claude session), tee's say-so before anything merges to main, and that nothing is deleted. Squash-only merges and the session-start sync, worktree, stacked-branch and lead-mirror steps in AGENTS.md section 2a are pull request 4's proposals, in force only if tee merges it. On 5 December main moved three times by direct push: Phase 1A by Gemini (1d2ed4a; MAIN-037), pull request 2 as a fast-forward push after its reviews, which GitHub then showed as merged at 15:58:25 UTC (27f2309; CLAUDE-006), and Workstream C as a fast-forward push (edaec25; MAIN-040). GitHub's pull request list on 5 December held only pull requests 1 to 4, none for Phase 1A or Workstream C. The old AGENTS.md section 2a told sessions to fast-forward main, push it and remove the merged worktree and branch; no other ledger entry's operational rule says to push main or delete branches. On 5 December GitHub's branch-protection and rulesets APIs answered HTTP 403 (upgrade to GitHub Pro), main was unprotected, and delete_branch_on_merge was off. AGENTS.md stays at 60 lines.
- **Rule it set:** Never push to main, and never merge or fast-forward a branch into it yourself, however small or urgent the change. Start each session in the shared checkout on main with git fetch origin and git status -sb; fast-forward main only when it is just behind origin/main, otherwise change nothing and tell tee. Branch new work from origin/main in a worktree (--no-track), push it and open a pull request. Before it goes to tee it gets an independent review from Codex, an Antigravity Gemini session or a separate Claude session (never the one that wrote it), posted on the pull request with the model and the commit it read, and the author posts a response; blocking findings are fixed or accepted by tee, and later pushes are reviewed again or listed for tee. Merge only on tee's say-so, with Squash and merge. Never delete a branch; after the merge remove a worktree only with a plain git worktree remove, once git status --ignored there shows nothing worth keeping. After a parent merges, rebase a stacked pull request's own commits onto main. Then fast-forward lead/v1-herculex-and-hunt to origin/main without force, while tee keeps that mirror.
- **Evidence:**
  - `AGENTS.md`
  - `docs/code-map.md`

<a id="EXP-20261205-CLAUDE-008"></a>

### EXP-20261205-CLAUDE-008: Correction: MAIN-037's baseline command sets no update cap and no metering run; a Stage 1 receipt without the new check fields may come from an interrupted run as well as from older code; and the final model must retrain from what is submitted, including the training data the repository links

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (branch claude/project-thread-vqlr3a, pull request 1), answering the Codex CLI's second review round
- **Corrects:** [EXP-20261204-MAIN-037](#EXP-20261204-MAIN-037), [EXP-20261205-CLAUDE-006](#EXP-20261205-CLAUDE-006), [EXP-20261205-CLAUDE-007](#EXP-20261205-CLAUDE-007)
- **Key metrics:** (1) MAIN-037's operational rule gives the baseline as job_stage1_paired_face.py --require-top-tier-gpu --bf16 with no --max-updates; the job's default is 800 updates (scripts/colab_pipeline/job_stage1_paired_face.py), and CLAUDE-004 asked for a metering run of about 20 updates first. Phase 1B (MAIN-038) measured 16.7 s an update on an A100 40 GB, so 800 updates would have cost about 36 CU against its 12 to 15 CU budget; it ran 160. (2) CLAUDE-005 records that a process killed during the reload check leaves the results file but no archive or done marker, so a receipt can lack checkpoint_reload_passed because its run stopped early, not only because it ran older code. (3) Pull request 2: GitHub reports it merged at 2026-12-05T15:58:25Z; this machine's reflogs record origin/main and origin/lead/v1-herculex-and-hunt moving from 1d2ed4a to 27f2309 by push at 15:58:24 UTC; tee approved the merge in the project chat at 15:56:59 UTC ('merge first then'). (4) The live rules (scrollprize.org/prizes, read 5 December) require the final model to be trained only on other data 'reproducibly from what you submit', and the submission form (docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA) asks for a GitHub repository that 'should link to all required training data'; its team-name question applies only to teams, whose leader fills in the form, and the form is due before the deadline. CLAUDE-007's 'from the submitted repository alone' and its 'all required' list of the form's questions overstate both. The license text is dl.ash2txt.org/LICENSE.txt. (5) CLAUDE-005's 'reload byte for byte' stands: the check compares each tensor's dtype, shape and raw bytes (src/vesuvius_lab/ink3d_stage1_trainer.py).
- **Rule it set:** Do not run MAIN-037's command line as written: set --max-updates from a measured time per update so that the whole run, setup and any metering included, fits its budget (CLAUDE-004), and launch from main at 27f2309 or later (CLAUDE-006). Score a Stage 1 run only if its receipt carries checkpoint_reload_passed, the gradient audit and the bank manifest's SHA-256; a receipt without them came from older code or from a run stopped before its checks, so rerun it either way. Pin the seeds, configs and bank recipe in the submitted repository and link every training volume it needs, so the final model retrains from what is submitted.
- **Evidence:**
  - `scripts/colab_pipeline/job_stage1_paired_face.py`
  - `src/vesuvius_lab/ink3d_stage1_trainer.py`
  - `docs/prize-rules.md`

<a id="EXP-20261205-CLAUDE-007"></a>

### EXP-20261205-CLAUDE-007: docs/prize-rules.md now carries the $150K rules it lacked, re-read live on 5 December: the model may be run on the reserved regions during development, the final model must retrain reproducibly from what is submitted, scoring favours ink kept to one sheet in a thin slab around the recto, blending overlapping crops is the only step that may look past a crop, other scans of a reserved region are reserved too, the form asks for one GitHub repository that links all required training data, and the EduceLab Data License bars redistribution without written approval

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (branch claude/project-thread-vqlr3a, pull request 1)
- **Corrected by:** [EXP-20261205-CLAUDE-008](#EXP-20261205-CLAUDE-008) (read it together with this entry)
- **Key metrics:** Re-read live on 5 December 2026: the 3D Ink Detection Prize section and the Terms and Conditions on scrollprize.org/prizes, the submission form's questions (read only; all required: email, full name, team name, a link to a GitHub repository covering model, training and inference that must link all required training data, and acceptance of the terms) and dl.ash2txt.org/LICENSE.txt. The wording matched the same-day rules audit (the Claude Doc linked from NOW.md D6) on all seven points; the page also allows predicting intermediate quantities from the same crop and limits post-processing to the crop, now noted too. In code, the Stage 1 job's bank check (assert_outside_reserved_top_third in src/vesuvius_lab/ink3d_firewall.py) accepts a Grand Prize scroll's records only from its listed volume, so other scans of those scrolls stay out of training. Nothing was sent to the organizers and nothing was submitted.
- **Rule it set:** Read docs/prize-rules.md before any release or submission step, and re-read the live page before relying on a detail. Two release risks follow. Training data drawn from EduceLab-licensed volumes cannot be published as crops without written approval from Vesuvius Challenge, so settle the release form (labels, coordinates and a script that fetches the official volumes, or the organizers' approval) by mid-December; asking the organizers is tee's call (NOW.md D6). The final model must retrain from the submitted repository alone, so its seeds, configs and bank recipe must be pinned there. The prize allows running the model on the reserved regions during development; the project's own blind rule does not, and changing that is also D6.
- **Evidence:**
  - `docs/prize-rules.md`
  - `src/vesuvius_lab/ink3d_firewall.py`

<a id="EXP-20261205-CLAUDE-004"></a>

### EXP-20261205-CLAUDE-004: Three things to settle before or in the Stage 1 baseline: the job has no compute cap, the sampler gives one zero-ink PHerc0009B piece 12.5% of all draws, and 60 of the 160 training pieces are oriented on the geometry witness alone

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (read at main 1d2ed4a while building pull request 2; the first Codex review raised points 2 and 3 independently)
- **Supersedes:** [EXP-20261205-CLAUDE-001](#EXP-20261205-CLAUDE-001)
- **Key metrics:** (1) scripts/colab_pipeline/job_stage1_paired_face.py runs every --max-updates (default 800, each 4 micro-steps of 192^3 crops) whatever an update costs; colab_driver.py timeouts apply per command, so nothing stops a run at 15 CU, and seconds per update on a GPU have never been measured (the pilot job's rates: H100 15, G4 14, A100 12 CU an hour). (2) The sampler draws half the micro-steps from each pool and the physical parent uniformly within a pool. In the signed bank's 160 included training pieces the positive pools are PHerc0009B 19, PHerc0814 20, PHerc1667 34, PHercParis4 57, and the negative pools PHerc0009B 1, PHerc0257 20, PHerc1667 6, PHercParis4 3. The single zero-ink PHerc0009B piece (donor_train_0034) is its scroll's whole negative pool, so it gets 1/2 x 1/4 = 12.50% of draws (a uniform share is 0.62%). (3) ORIENTATION_AUDIT_RECEIPT.json lists three disagreements: PHercParis4-20231210121321 (reader-v3 average AP gap +0.028), PHerc1667-20240304144031 (no AP recorded) and PHerc1667-20240304161941 (-0.017); in each the reader-v3 witness points the other way on weak evidence and the applied sign follows the geometry witness (both geometry measures agree). These segments hold 60 of the 160 pieces and 37.28% of expected draws. The applied signs match the audit's choices (checked). 0 CU.
- **Rule it set:** Meter first: about 20 updates on the chosen GPU, then set --max-updates to fit the 15 CU baseline cap and record seconds per update; 15 CU is a cap, not an estimate. Report the baseline with the PHerc0009B zero-ink piece and the three geometry-only segments broken out (the receipt counts draws per piece once pull request 2 is merged). Rebalancing the sampler or re-checking those orientations is the trainer owners' call, before or after the baseline; do not change either silently.
- **Evidence:**
  - `scripts/colab_pipeline/job_stage1_paired_face.py`
  - `src/vesuvius_lab/ink3d_stage1_trainer.py`
  - `src/vesuvius_lab/ink3d_orientation_audit.py`
  - `D:\vesuvius_data\cache\stage1_bank_20261204_det1\ORIENTATION_AUDIT_RECEIPT.json`
  - `D:\vesuvius_data\cache\stage1_bank_20261204_det1\arm_s_bank_manifest.json`

<a id="EXP-20261205-CLAUDE-002"></a>

### EXP-20261205-CLAUDE-002: Correction: argus-v3-ik-clean is banned for the $150K prize, so the teacher lists in MAIN-019, MAIN-020, MAIN-021 and MAIN-028 are out of date on that point; reader-v3 and reader-v4 stay cleared

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (records check on pull request 1, after the Codex second-opinion review)
- **Corrects:** [EXP-20261202-MAIN-019](#EXP-20261202-MAIN-019), [EXP-20261202-MAIN-020](#EXP-20261202-MAIN-020), [EXP-20261202-MAIN-021](#EXP-20261202-MAIN-021), [EXP-20261202-MAIN-028](#EXP-20261202-MAIN-028)
- **Key metrics:** MAIN-019's rule names reader-v3/v4/argus-v3-ik-clean as cleared stock components; MAIN-020 lists argus-v3-ik-clean (6d1d0ebe) among the clean stock models; MAIN-021's rule builds KA-3D on reader-v3/v4/argus-v3-ik-clean; MAIN-028's Arm T run (AP 0.7359 on PHerc0846B, 0.3262 on PHerc0211_crop1711) used all three. MAIN-032's rule (3 Dec) then excluded atlas-mini-h, argus-v3-ik-clean, ink_3d_dino_guided and the 5 HN checkpoints, and src/vesuvius_lab/ink3d_firewall.py at main 3162a0d lists argus-v3-ik-clean in BANNED_150K_CHECKPOINT_TOKENS and its SHA-256 (6d1d0ebe...) in BANNED_150K_CHECKPOINT_SHAS, while ALLOWED_150K_TEACHER_SHAS holds only reader-v3 (ea405417), reader-v4 (d3bf96b9) and dinovol_v2_ps8_with_paris4_352500 (e041ca87). MAIN-033 records reader-v3/v4 cleared verbatim on 2026-12-02. MAIN-034's Stage 0 renderer test used only reader-v3 and reader-v4: sheet_dom AP 0.7358 on PHerc0846B and AP 0.8462 on PHerc0211, with diffuse clouds rather than letters. 0 CU.
- **Rule it set:** For the $150K prize use only the teachers in ALLOWED_150K_TEACHER_SHAS; read argus-v3-ik-clean in MAIN-019, MAIN-020, MAIN-021 and MAIN-028 as out of date. Quote MAIN-034, not MAIN-028, for renderer numbers made with cleared teachers. Everything else in those entries stands.
- **Evidence:**
  - `src/vesuvius_lab/ink3d_firewall.py`

<a id="EXP-20261202-MAIN-020"></a>

### EXP-20261202-MAIN-020: $150K 3D Ink Teacher Provenance Audit: All 5 Fine-Tuned HN Checkpoints TAINTED; All 4 Stock Base Models 100% CLEAN

- **Date:** 2026-12-02 · **Track:** compliance_lineage · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (auditor)
- **Corrected by:** [EXP-20261205-CLAUDE-002](#EXP-20261205-CLAUDE-002) (read it together with this entry)
- **Key metrics:** TEACHER_PROVENANCE_AUDIT.json (51e3e5ab) audited all 54/54 HN meshes vs gp_top_third_holdout.json (5ba6f0d5): argus_v2_step800 & r3_v2_step600 (5/25 HN windows in PHerc0813 z=10432-12732 >= 11328 & PHerc0358 z<=11073 >= 9829) and argus_q4/r3_q4/v8in_q4 (3/24 PHerc0358 windows) intersect forbidden GP-13 top-thirds. All 4 stock public models verified 0 GP-13 parents: reader-v3 (ea405417), reader-v4 (d3bf96b9), argus-v3-ik-clean (6d1d0ebe), ink-8um-v8in (d89166b4)
- **Rule it set:** BANNED for $150K 3D Ink: NEVER wire argus_v2_step800, r3_v2_step600, or *_q4_* into any $150K 3D Ink teacher/student/pseudo-label pipeline (they remain legal ONLY for First Letters!). Use ONLY Paul-cleared GP-free stock models (reader-v3, reader-v4, argus-v3-ik-clean, ink-8um-v8in) or freshly trained <z_holdout_min models.
- **Evidence:**
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\TEACHER_PROVENANCE_AUDIT.json`

<a id="EXP-20261130-023"></a>

### EXP-20261130-023: Slit-ARAP curvature floor discovery on 743,972-node PHerc1667: distributed roughness (18,239 rad abs vs 10.5 rad net)

- **Date:** 2026-11-30 · **Track:** grand_prize_geometry · **Status:** VERIFIED_LIMIT_DISCOVERY (counted as BLOCKER_FOUND) · **Scope:** PUBLIC_SAFE
- **By:** Claude Code R3 (ZERO ML)
- **Key metrics:** Pure-SciPy slit_arap.py (0 ML): on true cone 1 slit drops p95 28.8%->0.3%, but on real PHerc1667 (743,972 nodes, <=0.0005 vx 3D fidelity, 0 foldovers) angle defects sum to 10.5 rad net vs 18,239 rad absolute (alternating-sign roughness, not discrete cones). 10 slits move p95 8.58%->8.28% (max 50.6%->51.5%); p95<5% requires 948 slits (2.54 m of cuts, 92.9% area kept); max never drops below 47.7% (cut-mesh slit banks reach >100% squashed triangles). Published mesh already sits median 1.5 vx off CT crest; SHA f2161d39
- **Rule it set:** Do NOT use high-budget Slit-ARAP under a 0.01 vx 3D fidelity gate to flatten rough VC3D meshes (preserving 0.01 vx locks in 1.5 vx mesh quantization noise). Instead, keep plain ARAP (p95 8.58%, 0 foldovers, 39s) or test light multi-cell surface smoothing before ARAP while reporting 3D deviation.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius-dec-open-source\vesuvius-antiwarp-grow\src\vesuvius_antiwarp_grow\slit_arap.py`
  - `C:\dev\projects\active\vesuvius-dec-open-source\vesuvius-antiwarp-grow\manifests\pherc1667_pherc0211_moonshot_receipt.json`
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\embargo_audit_round3_final_all.json`

<a id="EXP-20261130-012"></a>

### EXP-20261130-012: 2027 $1M Grand Prize target list & 53-repo native-only lineage census

- **Date:** 2026-11-30 · **Track:** compliance_lineage · **Status:** BLOCKER_FOUND · **Scope:** PUBLIC_SAFE
- **By:** GPT-6 Pro
- **Key metrics:** PHerc1667 absent from live 2027 GP list (target PHerc0211 20250821151803); 0/53 audited pretrained checkpoints earn unconditional CONFIRMED_NATIVE_ONLY (reader-v3/v4, argus, ink_9um, Hecate, winding_model_9um, AFV V2, LOGOS v0 all rescan-derived); SHA 458f73fd
- **Rule it set:** Target PHerc0211 for 2027 GP; keep PHerc1667 as geometry benchmark only; post 3-sentence organizer clarification on other-scroll rescan-trained weights before scratch-retraining.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\GRAND_PRIZE_NATIVE_LINEAGE_AND_COMPETITION_CHECK.md`

<a id="EXP-20261130-011"></a>

### EXP-20261130-011: Systemic det=-1 horizontal mirror-reversal on 59.4% of VC3D patches

- **Date:** 2026-11-30 · **Track:** orientation_physics · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Director
- **Key metrics:** 57/96 (59.4%) fwd patches across 11 alive scrolls have det_fwd=-1 (1545 8/8, 0490B 8/8, 0125 4/4, 0257 5/12, 0191 5/12); train_ink_detector.py protected by d4_prob=1.0
- **Rule it set:** ALWAYS enforce --upright-recto-handed (det=+1 pre-inference flip) on all candidates and controls in Waves 13+.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\PRIVATE_ORIENTATION_AND_BLOCKSHUFFLE_AUDIT.md`

## Shipped tools and deliverables

Code and packages that were built and checked.

| ID | Date | Track | Title |
|---|---|---|---|
| [EXP-20261205-MAIN-042](#EXP-20261205-MAIN-042) | 2026-12-05 | prize_3d_ink | Handoff item 4: blind visual panel packager in pull request 5, and the real Phase 1B blind pack ink3d_blind_pack_20261205 rendered (9 targets x raw_final/ema/soup/incumbent Arm T x 3 slabs + tile-shuffled control = 144 unmarked PNGs per reader slot, 2 slots, key on D:); not yet read by any blind reader. One 256^3 CPU forward of the Phase 1B student needs ~20 GB, so its 27 volumes were computed on Colab CPU-hm for 0.40 CU |
| [EXP-20261205-MAIN-040](#EXP-20261205-MAIN-040) | 2026-12-05 | prize_3d_ink | Workstream C merged (main@edaec25): judge-facing z-ROI streamer + predict_z_roi.py CLI, public training-manifest exporter, file-hash-only DINOVOL v3 exemption gate; two review rounds answered |
| [EXP-20261205-CLAUDE-006](#EXP-20261205-CLAUDE-006) | 2026-12-05 | prize_3d_ink | The Stage 1 wiring checks are on main: pull request 2 merged on 5 December as a fast-forward to 27f2309, so a Stage 1 run launched from main reloads its checkpoints, audits its gradients and checks its bank against the reserved top third before unpacking it |
| [EXP-20261205-CLAUDE-005](#EXP-20261205-CLAUDE-005) | 2026-12-05 | prize_3d_ink | Stage 1 wiring checks, tightened after four review rounds, pass on real bank pieces at full model width: crops trace back to their shard voxels, the ink gradient matches the loss's own formula, each loss term's gradient lands on the voxels it supervises, checkpoints reload byte for byte, and the bank is checked against the reserved top third before it is unpacked (pull request 2, not yet on main) |
| [EXP-20261203-MAIN-031](#EXP-20261203-MAIN-031) | 2026-12-03 | strategy_governance | All 4 CLIs Updated + Two-Tier Frontier Council Runner (main@8391ff5: Opus/Sol/Neon Medium Default + Permission-Gated Apex CLI) & Unanchored Phase B Brief |
| [EXP-20261203-MAIN-030](#EXP-20261203-MAIN-030) | 2026-12-03 | strategy_governance | Sanctioned Vesuvius Discord + ScrollPrize/villa FTS5 Intelligence Engine (334 Discord + 149 GitHub Items) & Live Dec 2-3 Organizer Blueprints |
| [EXP-20261203-MAIN-029](#EXP-20261203-MAIN-029) | 2026-12-03 | strategy_governance | Complete $500/mo Frontier Arsenal Audit (Google AI Ultra 20x + Claude Ultra $200 + OpenAI Pro 100) & 4-Engine Synthesis Architecture |
| [EXP-20261130-MAIN-010](#EXP-20261130-MAIN-010) | 2026-12-01 | dec_progress_prize | Entry B live VC3D-17502fd shakedown fixes: normal-grid cache layout, Colab MPLBACKEND & CT-gated pick_seed |
| [EXP-20261130-MAIN-006](#EXP-20261130-MAIN-006) | 2026-11-30 | infra_velocity | Colab Ultra velocity stack: --high-mem guard, wrap-seam AABB 4x S3 fix & breakeven top-tier retry |

<a id="EXP-20261205-MAIN-042"></a>

### EXP-20261205-MAIN-042: Handoff item 4: blind visual panel packager in pull request 5, and the real Phase 1B blind pack ink3d_blind_pack_20261205 rendered (9 targets x raw_final/ema/soup/incumbent Arm T x 3 slabs + tile-shuffled control = 144 unmarked PNGs per reader slot, 2 slots, key on D:); not yet read by any blind reader. One 256^3 CPU forward of the Phase 1B student needs ~20 GB, so its 27 volumes were computed on Colab CPU-hm for 0.40 CU

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** DELIVERABLE_READY · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Opus 5.5 thread (branch claude/project-thread-58ppbr, pull request 5; non-ML evaluation packager, no training/optimizer/dataloader code) + Codex CLI (GPT-6.2 Sol medium) and Claude CLI (Opus 5.5 medium) review, 2 rounds
- **Key metrics:** Code: scripts/render_ink3d_blind_check.py (render \| plan \| score \| targets) + src/vesuvius_lab/ink3d_blind_check.py; pull request https://github.com/tee-20190/vesuvius-lab/pull/5 from da035e5 (main edaec25 + e3739ac packager with round-2 fixes, 58bf0ed checkpoint prediction cache, da035e5 lazy torch import in tests). Tests on da035e5: ruff 0; lazy-torch 98 passed; full suite with torch 1,306 passed, 0 failed (34 min). Reviews: round 2 Codex CLI DO_NOT_SHIP (2 blockers, 9 major, 3 minor), Claude CLI SHIP_WITH_FIXES (12); both blockers and all but one finding fixed with tests (tile-shuffle control kept as specified, counts reported as a lower bound); the fixes, the cache and the test fix are not re-reviewed (2-round cap), as the PR states. Pack: ROI 256, one 128 px window per target (edge margin 32 = (crop 256 - core 192)/2), shown at 256 px; targets PHerc0846B_apanta, PHerc0211_crop1711 (known answer), PHerc0268/0800/1218 (8.64 um) and PHerc0125/0813 (9.362 um) lower-2/3, PHerc0139 w040/w044 (eval_clean); recto sign contested on 0846B, 0211, 0125, w040 (bleed tables use consistent targets only); 0211's frozen centre is 91 vx off its mesh and snapped. Readers 19.0 MB; a scan for 54 arm/slab/target/scroll/volume names in reader files found none; scorer ran end to end on random synthetic verdicts. Memory: Phase 1B student CPU forward ~1.1 GB commit per million voxels (3.3 GB at 128^3, 8.4 GB at 192^3, 19.5 GB peak at 256^3); two local renders died with exit 139 under commit exhaustion. Colab CPU high-mem (8 vCPU, 51 GB, torch 2.10.0+cpu): 27 forwards 182-191 s, 12.6 GB peak RSS, all 9 CT ROI SHA-256 equal to this PC's, balance 3,261.55 -> 3,261.15 = 0.40 CU, VM stopped, 0 sessions. Every downloaded file matched the VM manifest and the render's own cache ident; the render then read 27/27 checkpoint and 9/9 Arm T cache hits, ~1 GB, 41.5 s. Cross-platform (raw_final x PHerc0268, Windows vs Linux): mean \|diff\| 3e-7, 19 of 16.8M voxels differ by more than 1/255 (15 zero on one side: writeout on/off). Phase 1B volumes stay below 0.47 everywhere (means 0.14-0.16).
- **Rule it set:** Readers are fresh isolated Claude and Codex sessions, one per slot folder (C:\vesuvius_readers\ink3d_blind_pack_20261205\reader_a and reader_b); no session that has seen the key, including the thread that built it, may read. Score with render_ink3d_blind_check.py score --key ... --verdict ...; it makes no pass/fail call: tee applies the Phase 1B stop rule (stop if not visibly sharper than Arm T). Do not render 256^3 paired-face ROIs on tee's 16 GB PC: fill the checkpoint cache on Colab CPU-hm (same torch build) and render from cache hits with --checkpoint-cache-dir. After tee's chkdsk on D:, move C:\vesuvius_staging\ink3d_blind_check_20261205 (1.8 GB of cached checkpoint volumes) to D:.
- **Evidence:**
  - `D:\vesuvius_data\outputs\ink3d_blind_pack_20261205\ANSWER_KEY.json`
  - `D:\vesuvius_data\outputs\ink3d_blind_pack_20261205\RUN_RECEIPT.json`
  - `D:\vesuvius_data\outputs\ink3d_blind_pack_20261205\contact_sheets`
  - `C:\vesuvius_readers\ink3d_blind_pack_20261205`
  - `C:\vesuvius_staging\ink3d_blind_check_20261205\paired_face_volumes`
  - `D:\vesuvius_data\cache\ink3d_blind_check\arm_t_volumes`
  - `https://github.com/tee-20190/vesuvius-lab/pull/5`

<a id="EXP-20261205-MAIN-040"></a>

### EXP-20261205-MAIN-040: Workstream C merged (main@edaec25): judge-facing z-ROI streamer + predict_z_roi.py CLI, public training-manifest exporter, file-hash-only DINOVOL v3 exemption gate; two review rounds answered

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** DELIVERABLE_READY · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Opus 5.5 thread (Workstream C: inference streaming, CLI, manifest exporter, firewall gate; no training/optimizer/dataloader code) + GPT-6.2 Sol (medium) hermetic review via Codex CLI, 2 rounds
- **Key metrics:** main fast-forwarded 27f2309 -> edaec25 (9a17d08 feature, ace83ea review round 1, edaec25 review round 2; 9 files, +4,621/-99), lead/v1-herculex-and-hunt fast-forwarded to the same commit, both pushed; branch claude/project-thread-dels4k pushed and kept as annotated tag archive/claude-project-thread-dels4k-20261205 before its worktree and local branch were removed. (1) src/vesuvius_lab/ink3d_zroi_stream.py: streams a z-ROI from a local, https:// or s3:// zarr v2/v3 (sharded) array or OME-Zarr group with a bounded chunk cache and parallel fetches; HTTP status, content coding and Content-Range are checked before any body byte, whole objects are capped at 1 GiB, ignored Range requests at 64 MiB, short bodies are retried, shard indexes over 1 PiB refused; tiles share the in-memory predictor's plan and forward pass (ink3d_paired_face.validate_zroi_tiling / zroi_axis_plan / forward_crop_paired_face, inference only), and a test proves streamed == in-memory prediction. (2) scripts/predict_z_roi.py: pitch from the volume itself (store name like 9.362um, or OME units converted to micrometres, level scale applied); --pitch-um is needed only when the volume states none and must agree (1e-3) otherwise; Grand Prize copies are identified by shape; downsampled OME levels and sealed scrolls are refused (the sealed holdout only with the locked-final-eval flag); output is an OME-Zarr v2 uint8 voxel-aligned with the input (axes, units and transforms copied) plus ZROI_RECEIPT.json (checkpoint SHA, tiling, crop legality, sealed check, output alignment); the run is written in a staging directory and published by one rename, a failed run keeps --out-dir untouched and leaves ZROI_RUN_FAILED.json beside its partial output. This answers the coordinator's 12-05 note that judges run the script on volumes the code does not know. (3) scripts/export_public_training_manifest.py: typed bank header (schema, ISO created_utc, SHA-256 teacher digests, booleans, moat, +1/-1 sign maps), records must be objects; export at D:\vesuvius_data\outputs\public_training_manifest_20261205 re-exported with the final code byte-identical: PUBLIC_TRAINING_DATA_MANIFEST.json SHA a5c25f300bbb776b58824dd5469ddce6bef60e3f2732f8b7c113d5bd921eec18, TRAINING_REGIONS.md SHA acf2fa14e72f3d51ee7ee07b05c46a010872fa5f147f942b3a768011acc3c517 (208 records, 7 volumes, 11 segments, min moat 82 voxels). (4) src/vesuvius_lab/ink3d_firewall.py: the v3 DINOVOL exemption (--allow-exempt-dinovol-v3) is granted only when the checkpoint file's own bytes hash to the pinned SHA, never to a caller-supplied SHA. Review: round 1 (16 proven findings) fixed in ace83ea except two left by choice: air skipping stays on by default as a stated approximation (every receipt says exact parity with the in-memory predictor holds only with --air-max-u8 -1), and the chunk-cache refusal and the materialised tile list stay (they bind only with a cache far below the 2 GiB default or a stride near 1 voxel); round 2 (10 findings): Bucket 1 fixed 2, 3a-c, 4, 5a-b, 6, 8, 9; Bucket 3 (own call) 10 = require the file for the v3 exemption; Bucket 2 rejected with reason: 1 (relabelled or downsampled copy of a sealed volume: kept sealed by process and by name/shape checks, no such copy exists), 5c (whole-object re-download per inner chunk from a server that ignores Range: bounded at 64 MiB), 7 (binding index and payload reads to one object version: published volumes are not rewritten in place). Tests: ruff 0; lazy-torch tests/test_stage1_runner.py 50/50; targeted module tests 162 passed in one process; full torch-env suite on the final tip edaec25: 1,251 passed, 1 skipped, 0 failed (exit 0).
- **Rule it set:** Use scripts/predict_z_roi.py for any z-ROI inference a judge or release user runs; never pass --pitch-um to override a pitch the volume states. Keep the exempt DINOVOL v3 checkpoint behind --allow-exempt-dinovol-v3 and never claim unseen PHerc0139/0814 AP on it. Name new torch-importing test files tests/test_torch_*.py so they sort after the lazy-torch checks in a full run. The CLI has not yet been run on a GPU or on a real remote volume end to end (tests use local and mocked HTTP volumes); the vc-delta3d codec path is untested.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius\src\vesuvius_lab\ink3d_zroi_stream.py`
  - `C:\dev\projects\active\vesuvius\scripts\predict_z_roi.py`
  - `C:\dev\projects\active\vesuvius\scripts\export_public_training_manifest.py`
  - `C:\dev\projects\active\vesuvius\src\vesuvius_lab\ink3d_firewall.py`
  - `C:\dev\projects\active\vesuvius\tests\test_ink3d_zroi_stream.py`
  - `C:\dev\projects\active\vesuvius\tests\test_torch_zroi_stream.py`
  - `D:\vesuvius_data\outputs\public_training_manifest_20261205\PUBLIC_TRAINING_DATA_MANIFEST.json`
  - `D:\vesuvius_data\outputs\public_training_manifest_20261205\TRAINING_REGIONS.md`

<a id="EXP-20261205-CLAUDE-006"></a>

### EXP-20261205-CLAUDE-006: The Stage 1 wiring checks are on main: pull request 2 merged on 5 December as a fast-forward to 27f2309, so a Stage 1 run launched from main reloads its checkpoints, audits its gradients and checks its bank against the reserved top third before unpacking it

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** DELIVERABLE_READY · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (branch claude/project-thread-k6gb9k, pull request 2)
- **Corrected by:** [EXP-20261205-CLAUDE-008](#EXP-20261205-CLAUDE-008) (read it together with this entry)
- **Key metrics:** origin/main fast-forwarded from 1d2ed4a (Phase 1A) to 27f2309 at 15:58 UTC on 5 December, adding the six commits of pull request 2; lead/v1-herculex-and-hunt is at 27f2309 too. 27f2309 is the commit CLAUDE-005 verified: the full test suite passed (1,181 passed, 0 failed, run just before a last edit that changed only a docstring), and the real-bank CPU check passed on a clean tree at 27f2309 (receipt run_v5, all_passed).
- **Rule it set:** Launch Stage 1 runs from main at 27f2309 or later. A Stage 1 receipt without checkpoint_reload_passed, the gradient audit and the bank manifest's SHA-256 came from older code: do not score it (CLAUDE-005).
- **Evidence:**
  - `scripts/stage1_cpu_wiring_check.py`
  - `src/vesuvius_lab/ink3d_stage1_trainer.py`
  - `scripts/colab_pipeline/job_stage1_paired_face.py`
  - `tests/test_torch_stage1_wiring.py`

<a id="EXP-20261205-CLAUDE-005"></a>

### EXP-20261205-CLAUDE-005: Stage 1 wiring checks, tightened after four review rounds, pass on real bank pieces at full model width: crops trace back to their shard voxels, the ink gradient matches the loss's own formula, each loss term's gradient lands on the voxels it supervises, checkpoints reload byte for byte, and the bank is checked against the reserved top third before it is unpacked (pull request 2, not yet on main)

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** DELIVERABLE_READY · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (branch claude/project-thread-k6gb9k, pull request 2; Codex CLI reviews in four rounds, the Antigravity CLI in the last two)
- **Supersedes:** [EXP-20261205-CLAUDE-003](#EXP-20261205-CLAUDE-003)
- **Key metrics:** scripts/stage1_cpu_wiring_check.py at commit 27f2309 (clean tree), receipt schema vesuvius_stage1_cpu_wiring_check/v5, torch 2.10.0+cpu, widths 32/48/80/128/192, 64^3 crops, seed 20261205, the same 11 pieces as CLAUDE-003 (bank manifest 62d80536, holdout manifest 5ba6f0d5); the manifest passed the job's firewall check on every record of every split before any shard was opened, and 11 shards matched their records' SHA-256. Check 1 on all 7 training pieces the job draws from: every crop voxel traced back to its shard voxel (labels, masks and turned normals exact); with the CT jitter set to identity every CT voxel of the whole crop equals its source (262144 voxels per crop), and with the real jitter the CT correlates with its source at least 0.993 at zero shift (floor 0.5), best among the 27 one-voxel shifts; the ink term supervises 11,985 to 84,116 voxels per crop, its gradient at zero logits finite, on the written face only, inside the ink mask only, and within 1.5e-07 (relative) of the loss's own cross-entropy derivative. Check 2: 9 of 9 loss terms pass (counted only where supervised, carried by the total with their declared weight, and, at neutral head outputs, with a gradient on exactly the voxels they supervise and the way their targets say); 13 of 13 top-level modules reached. Check 3: raw_final, ema and soup reload byte for byte, outputs exactly equal (max difference 0.0). Training audit over 3 CPU updates with activation checkpointing on: 110 of 110 trainable tensors had a finite, non-zero gradient, no update skipped, every loss term supervised. 539 s wall, 0 CU. Full test suite: 1,181 passed, 0 failed (tests/test_stage1_runner.py run alone), run just before the last edit to 27f2309, which changed only the CPU check's docstring.
- **Rule it set:** Merge pull request 2 before the Stage 1 baseline, so the baseline's receipt carries checkpoint_reload_passed, the gradient audit, any skipped updates, per-piece draw counts and the bank manifest's SHA-256 with every shard verified against it. Treat a run whose reload check or gradient audit fails, or that skipped an update, as unscored. Re-run scripts/stage1_cpu_wiring_check.py (0 CU, about 10 minutes on CPU) after any change to the Stage 1 loss, heads, sampler, bank format or checkpoint format. Known limits: the trainer's own per-term supervision count comes from the support the loss reports (this check verifies that support against the gradient on real pieces, not inside the trainer's micro-steps); a process killed during the reload check (about 10 s) leaves the results file but no archive or done marker. CLAUDE-004's three open points stand.
- **Evidence:**
  - `scripts/stage1_cpu_wiring_check.py`
  - `tests/test_torch_stage1_wiring.py`
  - `src/vesuvius_lab/ink3d_stage1_trainer.py`
  - `src/vesuvius_lab/ink3d_firewall.py`
  - `scripts/colab_pipeline/job_stage1_paired_face.py`
  - `scripts/colab_pipeline/job_ink3d_pilot.py`
  - `D:\vesuvius_data\outputs\stage1_wiring_check_20261205\run_v5\CPU_WIRING_CHECK_RECEIPT.json`

<a id="EXP-20261203-MAIN-031"></a>

### EXP-20261203-MAIN-031: All 4 CLIs Updated + Two-Tier Frontier Council Runner (main@8391ff5: Opus/Sol/Neon Medium Default + Permission-Gated Apex CLI) & Unanchored Phase B Brief

- **Date:** 2026-12-03 · **Track:** strategy_governance · **Status:** DELIVERABLE_READY · **Scope:** PRIVATE_INTERNAL
- **By:** Lead Owner (Gemini 4 Carbon) + GPT-6.2 Sol Audit
- **Key metrics:** Updated all 4 CLIs to latest: claude 2.1.335 (OAuth expired -> user runs 'claude auth login'), codex 0.173.0 (LIVE VERIFIED gpt-6.2-sol medium -> OK), gemini 0.72.0 (exit 41 -> user runs 'gemini' OAuth + 'gemini --list-models' for exact Neon slug), WSL colab 0.8.0 (verified client.py:95 STILL omits G4/H100 from HIGH_MEM_ONLY_ACCELERATORS). Shipped & merged main@8391ff5 (ruff=0, full torch-env CPU pytest 100% PASS, GPT-6.2 Sol medium diff audit fixed all 4 findings): src/vesuvius_lab/frontier_council.py + scripts/run_frontier_council.py + tests/test_frontier_council.py + updated docs/FRONTIER_ARSENAL.md & AGENTS.md (48 lines). Enforces default automated CLI tier (Opus 5.5 --model opus --effort medium, GPT-6.2 Sol -m gpt-6.2-sol medium, Gemini 4 Neon medium) and blocks apex tokens (fable/astra/carbon) in CLI unless allow_apex_cli=True (--owner-approved-apex) with explicit per-run owner permission; supports manual emit-manual/ingest-manual workflow. Staged unanchored Phase B brief (BRIEF.md) + MANUAL_APEX_ROUND1_PROMPT.md (17,218 chars) + user-facing apex_blind_round1_prompt.md at 0.00 CU/hr.
- **Rule it set:** Default automated CLI runs use Opus 5.5 medium + GPT-6.2 Sol medium + Gemini 4 Neon medium. NEVER run Fable, Astra, or Carbon via CLI without explicit per-run owner permission (--owner-approved-apex); otherwise emit manual prompts via emit-manual. Keep Colab at 0.00 CU/hr until Phase B blind Claude + Codex reach unanimous CONVERGED_GO.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius\src\vesuvius_lab\frontier_council.py`
  - `C:\dev\projects\active\vesuvius\scripts\run_frontier_council.py`
  - `C:\dev\projects\active\vesuvius\tests\test_frontier_council.py`
  - `D:\vesuvius_data\outputs\council_20261203_phase_b\BRIEF.md`
  - `D:\vesuvius_data\outputs\council_20261203_phase_b\MANUAL_APEX_ROUND1_PROMPT.md`

<a id="EXP-20261203-MAIN-030"></a>

### EXP-20261203-MAIN-030: Sanctioned Vesuvius Discord + ScrollPrize/villa FTS5 Intelligence Engine (334 Discord + 149 GitHub Items) & Live Dec 2-3 Organizer Blueprints

- **Date:** 2026-12-03 · **Track:** strategy_governance · **Status:** DELIVERABLE_READY · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (Browser Discord Scout + Gemini 4 Carbon + Codex Audit)
- **Key metrics:** Shipped main@ba1c89b (ruff=0, full torch-env pytest PASS, Codex audit triaged): indexed 334 Vesuvius Discord messages/forum cards (98 organizer posts across all 13 server channels; guild 1079907749569237093) + 149 ScrollPrize/villa GitHub items (9 official docs, 60 open issues, 80 recent PRs) in D:\vesuvius_data\discord_intel\vesuvius_intel.sqlite. Major intelligence uncovered: (1) sean & Jordi (#general Dec 2): DINOVOL ps256 -> fine-detail 3D UNet distillation was the 3D ink game-changer (not extruded 2D probability clouds), and PR #2836 officially exempts all scrollprize HF DINOVOL checkpoints; (2) 34_prizes.md verbatim unlock: 'All other data, at any resolution, is yours to use however you like' outside GP-13 top-thirds (2.4um PHerc0846A/Paris4, 3.24um 1667, 0500P2, PR #2835 aligned Fragment IR + 7 new IR fragments being scanned this week, ATLAS 15k); (3) Forrest (Dec 2): 3D ink evaluated via thin recto-slab composite — zero verso/neighbor bleed is paramount; (4) $20K Monthly Progress: early-month real unwrapping/ink models win (Oct $20K HercUNet/HercuViT, Nov had no clear front-runner 8d out; standalone audits discouraged; bug-fix bar raised to $250-$500); top uncrowded targets: early-Dec 3D Ink suite, vc_wgraph 278GB OOM fix at 9um (Dec 3), 8-9um kollesis seam detector (Dec 2); (5) FLP correction: Paul Nov 26 queue shows PHerc0125=18 pending (NOT 0).
- **Rule it set:** Feed all 4 citation-backed boards in D:\vesuvius_data\discord_intel\ into Phase B Multi-Round Blind Convergence Council (Claude Fable 5.2 + Codex GPT-6.2 Astra + Gemini 4 Carbon) before launching any >=25 CU Colab GPU run or $20K Progress build. Query live intel via scripts/sync_vesuvius_intel.py search/sync-github.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius\src\vesuvius_lab\discord_intel.py`
  - `C:\dev\projects\active\vesuvius\scripts\sync_vesuvius_intel.py`
  - `D:\vesuvius_data\discord_intel\CHANNEL_DIRECTORY_AND_GOLDMINES.md`
  - `D:\vesuvius_data\discord_intel\RULES_AND_RULINGS.md`
  - `D:\vesuvius_data\discord_intel\PROGRESS_PRIZE_DEMAND_BOARD.md`
  - `D:\vesuvius_data\discord_intel\3D_INK_COMMUNITY_AND_PHYSICS_INTEL.md`

<a id="EXP-20261203-MAIN-029"></a>

### EXP-20261203-MAIN-029: Complete $500/mo Frontier Arsenal Audit (Google AI Ultra 20x + Claude Ultra $200 + OpenAI Pro 100) & 4-Engine Synthesis Architecture

- **Date:** 2026-12-03 · **Track:** strategy_governance · **Status:** DELIVERABLE_READY · **Scope:** PRIVATE_INTERNAL
- **By:** Lead Owner (Gemini 4 Carbon)
- **Key metrics:** Verified full capacities in docs/FRONTIER_ARSENAL.md (main@0a65e58, ruff=0): Google AI Ultra 20x ($199.99/mo: Gemini 4 Carbon/Neon, 20x allowance, ~2,000 req/day gemini.ps1 v0.55.1, +2,000 CU/mo Colab w/ 90-day rollover on top of 3,272.73 CU banked, 30 TB Drive mountable via colab drivemount, 600-source Gemini Notebook Ultra, $100/mo AI Studio API credits); Claude Ultra ($200/mo: Fable 5.2 + Opus 5.5 --effort max, 10x weekly w/ NO 5h lockout on verified accounts, claude.exe v2.1.317 --safe-mode --restricted clean rooms, claude --cloud/ultrareview, $200/mo expiring Anthropic API credits); OpenAI Pro 100 ($100/mo: GPT-6.2 Astra max/ultra, 10x Work/Codex w/ NO 5h lockout, codex-cli v0.166.0 -s read-only --ephemeral clean rooms, codex cloud Linux sandboxes, $100/mo OpenAI API perk). Total $400/mo bundled API credits; local PC (12t/15.9GB RAM, CPU-only) acts strictly as Control Tower.
- **Rule it set:** Dual absolute main focus: #1 $150K 3D Ink (Jan 10) + #2 $20K Monthly Progress Prizes. Consult docs/FRONTIER_ARSENAL.md when planning compute, multi-agent councils, API credit batch jobs, 30 TB Drive/CPU-hm offloading, or sanctioned Discord Intel ingestion. Require unanimous blind Claude + Codex CONVERGED_GO before any >=25 CU campaign or $20K build.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius\docs\FRONTIER_ARSENAL.md`
  - `C:\dev\projects\active\vesuvius\AGENTS.md`

<a id="EXP-20261130-MAIN-010"></a>

### EXP-20261130-MAIN-010: Entry B live VC3D-17502fd shakedown fixes: normal-grid cache layout, Colab MPLBACKEND & CT-gated pick_seed

- **Date:** 2026-12-01 · **Track:** dec_progress_prize · **Status:** DELIVERABLE_READY · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm (colab-ops + focus-eng + auditor)
- **Key metrics:** Live slot3-entryb shakedown caught 3 real bugs fixed in live vesuvius-antiwarp-grow/ (hotfix v2 tarball 6e2b90af, patch 59cf48fd): (1) VC3D_CONFIG_DIR + cache.json + https/... normal-grids-remote.json; (2) headless Agg MPLBACKEND sanitization; (3) CT-gated volumes.pick_seed (pred>=128 & ct>=80) moving PHerc0846B off CT=0 holder air (5943,4071,6967 -> 5175,4247,6967 CT=131) and PHerc0211 off CT=57 air edge (5090,3471,9703 -> 4885,3625,9704 CT=137); ruff 0, 225 targeted / 791 full tests pass, 0 ML, EMBARGO PASS 281/281
- **Rule it set:** ALWAYS run real external-binary shakedowns on Colab before publishing; deploy vesuvius-antiwarp-grow_hotfix_v2.tar.gz (6e2b90af) for real CT-gated judge-b0-b3 on PHerc0846B + PHerc0211.
- **Evidence:**
  - `D:\vesuvius_data\outputs\entryb_hotfix_20261130\vesuvius-antiwarp-grow_hotfix_v2.tar.gz`
  - `D:\vesuvius_data\outputs\entryb_hotfix_20261130\entryb_colab_vc3d_hotfix.patch`
  - `C:\dev\projects\active\vesuvius-dec-open-source\vesuvius-antiwarp-grow\src\vesuvius_antiwarp_grow\volumes.py`

<a id="EXP-20261130-MAIN-006"></a>

### EXP-20261130-MAIN-006: Colab Ultra velocity stack: --high-mem guard, wrap-seam AABB 4x S3 fix & breakeven top-tier retry

- **Date:** 2026-11-30 · **Track:** infra_velocity · **Status:** DELIVERABLE_READY · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm (colab-ops + focus-eng + strategist + auditor)
- **Key metrics:** colab-cli 0.7.4 --high-mem HTTP 400 guard codified in AGENTS.md (main@871e88c); metal_detector wrap-seam AABB fix merged (main@b227b64, 987 passed, bloat-free 3.5-4.5 GB/chunk 4x S3 prefetch); 20-30 min breakeven top-tier GPU retry acquired NVIDIA A100-SXM4-40GB on Slot 1 in 12 min
- **Rule it set:** NEVER pass --high-mem on G4/H100/L4; run 20-30 min paced G4/H100/A100 retries before L4 fallback; always run metal_detector off main@871e88c+ with LRU disk guard.
- **Evidence:**
  - `C:\dev\projects\active\vesuvius\AGENTS.md`
  - `C:\dev\projects\active\vesuvius\src\vesuvius_lab\metal_detector.py`

## Open ideas, not yet tested

Proposed experiments with no result yet.

| ID | Date | Track | Title |
|---|---|---|---|
| [EXP-20261205-MAIN-045](#EXP-20261205-MAIN-045) | 2026-12-05 | prize_3d_ink | Overfit test of the Stage-1 ink path on fixed 48^3 crops (CPU, 0 CU): no structural block (it memorizes at lr 3e-4 and 1e-3); at the trainer's peak lr 3e-4 held-out transfer stays near 0.60; the bank's true normal does not help; ink-only at lr 1e-3 reached held-out AUC 0.91 on the one mixed held-out crop (a lead, unconfirmed; pre-registered confirmation batch running) |
| [EXP-20261130-019](#EXP-20261130-019) | 2026-11-30 | ml_detector | 9.362um/113keV phase-contrast signal budget + Sheet Innovation Test (<=29.5 CU) |

<a id="EXP-20261205-MAIN-045"></a>

### EXP-20261205-MAIN-045: Overfit test of the Stage-1 ink path on fixed 48^3 crops (CPU, 0 CU): no structural block (it memorizes at lr 3e-4 and 1e-3); at the trainer's peak lr 3e-4 held-out transfer stays near 0.60; the bank's true normal does not help; ink-only at lr 1e-3 reached held-out AUC 0.91 on the one mixed held-out crop (a lead, unconfirmed; pre-registered confirmation batch running)

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** OPEN_HYPOTHESIS · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Opus 5.5 thread (CPU, scratch diagnostic script running the trainer's model and loss unchanged; no repository code changed); predictions pre-registered in DIAGNOSIS.md section 8, with GPT-6.2 Sol (medium) predictions from MAIN-041
- **Corrected by:** [EXP-20261206-MAIN-046](#EXP-20261206-MAIN-046) (read it together with this entry)
- **Key metrics:** Follow-up of MAIN-041. Setup (pre-registered in DIAGNOSIS.md section 8 before running): fresh init, the trainer's model and loss unchanged, 4 fixed 48^3 crops every step, AdamW with the trainer's weight decay 0.01, clip 1.0, 150 steps, 2 threads, seed 20261205. Training-scroll set: train PHerc0814 0000, PHerc1667 0100, PHercParis4 0050, PHerc0009B 0020; hold out PHerc0814 val 0140, PHercParis4 0040, PHerc0139 w040 0148, of which only 0140 has >= 50 voxels of each class, so its per-crop held-out AUC is one crop. PHerc0139 set: train 4 crops of w040 (0148), hold out 3 crops of w045 (0164), 2 of them mixed. Results as train l_ink drop; held-out l_ink first->last; held-out per-crop AUC last (best over the 7 logged steps); pooled held-out AUC: F ink-only lr 3e-4: 78.4%; 0.712->0.631; 0.594 (0.594); 0.604. F-0139: 75.6%; 0.855->0.844; 0.601 (0.612); 0.593. H, the bank's true signed normal with faces fixed at +/-1.5 vx: 78.4%; 0.713->0.628; 0.417 (0.591); 0.477. H-0139: 70.8%; 0.855->0.847; 0.547 (0.628); 0.541. G full loss lr 3e-4: 54.2%; 0.713->0.622; 0.272 (0.539; inverted at the end); 0.353. F2 ink-only lr 1e-3: 83.1%; 0.709->0.423; 0.908 (0.932 at step 100); 0.923. F2's train l_ink flattened at about 0.12 by step 75 (grad norm 0.02-0.09 after that) and its held-out AUC rose after the plateau (0.755 at step 75, 0.932 at 100, 0.908 at 150). Every run reached train recto AUC 1.0 (G 0.997). Pre-registered checks (mine; the summarizer scores 9, 5 HELD and 4 FAILED): F falls >= 20% HELD; F held-out 0.45-0.58 FAILED pooled and per crop (0.604 and 0.594: above the band); F-0139 falls >= 20% HELD; F-0139 w045 per-crop >= 0.60 HELD (0.6007); H falls at least as much as F FAILED by 0.05 points (78.38% vs 78.43%, a tie); H-0139 >= F-0139 FAILED (0.547 vs 0.601); G falls less than F HELD (54% vs 78%); F2 falls more than F HELD (83% vs 78%); not scored by the summarizer: H held-out 0.45-0.58 is in the band pooled (0.477) and below it per crop (0.417). Sol's training-scroll predictions (F falls 25-50% with AUC 0.50-0.55; H 25-55% with 0.50-0.57; G 10-30% with 0.48-0.54) all FAILED on both counts: every run fell more, F's AUC was above its band and H's and G's below theirs. Readings: (1) no structural block in the ink path: it memorizes fixed crops at both learning rates, so MAIN-041's no-bug call stands; (2) predicted geometry is not the bottleneck: the true normal lowered held-out AUC (0.594->0.417 and 0.601->0.547), so feeding or supervising the normal is not the cheap fix this test was looking for; (3) under the full loss the ink fit is slower (54% vs 78%) and the one held-out crop ends inverted (0.27), consistent with competing losses; (4) at the trainer's peak lr of 3e-4 neither set transfers beyond about 0.60 in 150 steps, whether or not the data are consistent (0139 vs training scrolls); (5) at lr 1e-3 the one mixed training-scroll held-out crop reaches 0.91 and the held-out ink loss falls 40% (11% at 3e-4). That is a lead, not a result: one held-out crop, one seed, and that crop is from the same scroll (PHerc0814) as a training crop. The Stage-1 trainer runs peak lr 3e-4 with cosine decay to 3e-5 over 800 updates.
- **Rule it set:** Do not change the Stage-1 learning rate, loss weights or schedule on this result alone. A pre-registered CPU confirmation batch is running (confirm\confirm_predictions.txt, hashed before the first run in confirm\PREDICTIONS_SHA256.txt): lr 1e-3 vs 3e-4 at two new seeds with 6 held-out anchors each, lr 1e-3 on PHerc0139, the full loss at 1e-3, and lr 3e-4 for 450 steps. Its result gets its own ledger entry. Any trainer change belongs to the Track A owners, and a real GPU run is tee's call. This test does not support feeding the bank normal to the ink path as a fix. These runs trained on PHerc0139 crops as a throwaway diagnostic; no model was kept or benchmarked.
- **Evidence:**
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\DIAGNOSIS.md`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\overfit\overfit_summary.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\overfit\overfit48_ink_lr3e-4.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\overfit\overfit48_ink_lr3e-4_0139.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\overfit\overfit48_oracle_ink_lr3e-4.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\overfit\overfit48_oracle_ink_lr3e-4_0139.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\overfit\overfit48_full_lr3e-4.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\overfit\overfit48_ink_lr1e-3.json`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\results\overfit\SHA256SUMS.txt`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\scripts\ink_torch_diag_as_run.py`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\scripts\run_overfits_as_run.sh`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\scripts\summarize_overfits.py`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\confirm_predictions.txt`
  - `D:\vesuvius_data\outputs\stage1_inkflat_diagnosis_20261205\confirm\PREDICTIONS_SHA256.txt`

<a id="EXP-20261130-019"></a>

### EXP-20261130-019: 9.362um/113keV phase-contrast signal budget + Sheet Innovation Test (<=29.5 CU)

- **Date:** 2026-11-30 · **Track:** ml_detector · **Status:** OPEN_HYPOTHESIS · **Scope:** PUBLIC_SAFE
- **By:** GPT-6 Pro
- **Key metrics:** lambda=0.1097 A, delta/beta~1273, f_N=53.4 cyc/mm; 10um dead (0.00006), 30-50um survives (0.388-0.712), 250-800um envelope 0.987-0.999; multi-wrap innovation xi_w=(Z_wR-Z_wV)-0.5*(Z_w-1+Z_w+1) (Var=3*sigma^2) + GLS nuisance projection + hard local-support cap 0<=S<=L_local
- **Rule it set:** Pair GPT-6 Pro's hard local-support cap (0<=S<=L_local) and multi-wrap GLS innovation with Gemini 4 Neon's Engine B zero-label decomposition in the ~30-42 CU pilot.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\PHYSICS_OF_9UM_INK_AND_ZERO_LABEL_BREAKTHROUGH.md`

## Superseded entries

Kept for the record. Each was replaced by the entry named; read that one instead.

<a id="EXP-20261205-CLAUDE-003"></a>

### EXP-20261205-CLAUDE-003: Stage 1 wiring checks pass on real bank pieces at full model width: a real piece feeds the ink targets, every loss term reaches its own head, and the raw, EMA and soup checkpoints reload bit for bit (pull request 2, not yet on main)

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** DELIVERABLE_READY · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (branch claude/project-thread-k6gb9k, pull request 2; two Codex CLI second-opinion reviews)
- **Superseded by:** [EXP-20261205-CLAUDE-005](#EXP-20261205-CLAUDE-005)
- **Supersedes:** [EXP-20261205-CLAUDE-001](#EXP-20261205-CLAUDE-001)
- **Key metrics:** scripts/stage1_cpu_wiring_check.py at commit 9d01d90 (clean tree), receipt schema vesuvius_stage1_cpu_wiring_check/v3, torch 2.10.0+cpu, widths 32/48/80/128/192, 64^3 crops, seed 20261205, 11 pieces copied and SHA-verified from the signed bank stage1_bank_20261204_det1 (mini manifest 62d80536, holdout manifest 5ba6f0d5). Check 1 (targets fed): on all 7 training pieces the job draws from (PHerc0814, PHerc1667, PHercParis4 ink and blank, PHerc0009B ink and blank, the PHerc0257 window-scale blank; the Frag1 piece and the 3 eval/val pieces left out as the job leaves them out) the ink term supervises 11,985 to 84,116 voxels, none outside the ink mask and none once the mask is cleared; on the 6 pieces with ink labels every supervised voxel's face-logit gradient changes when the labels flip; the first crop sufficed on every piece. Check 2 (heads get gradients): all 9 loss terms reach their intended heads on 7 of 7 pieces, counting only supervised terms; 13 of 13 top-level modules reached; 110 of 110 tensors non-zero on every piece; 0 non-finite. Check 3 (reload): raw_final, ema and soup reload with identical state dicts (dtype, shape and value, compared as saved and after loading) and maximum output difference 0.0 (checkpoint SHA-256 9e4f0d8f, bc59daa8, c42741e2). Training gradient audit over 3 CPU updates: 110/110 trainable tensors had a finite, non-zero gradient (weight decay alone moves untrained weights, so the smoke test's 110/110 updated could not show this). 638 s wall, 0 CU. Earlier runs on e66b16e and 1fde062 also passed. tests/test_torch_stage1_wiring.py: 36 pass, each check paired with a fault it must catch (changed tensor, wrong dtype, dropped, reshaped or NaN output, head cut off, loss ignoring the labels or the mask, crop with nothing to supervise, non-finite gradient, missing checkpoint record, selector spellings, signed-bank markers, unsigned banks that must pass). The full suite on 9d01d90 failed one test: the old pilot job's guard counted canonicalized_det1, which the compact shard writer sets for any scan of known handedness (36 pieces of the unsigned 3 December bank carry it), so it refused an unsigned synthetic bank; 88a4e0c counts recto_normal_sign_applied, which only the signing step writes (checked on both real manifests). Full suite on 88a4e0c: 1,107 passed, 0 failed. Two Codex CLI reviews (merge after fixes): every finding checked against the code; all that held up fixed except the deep copy of the 1.4 MB live model, kept on purpose. Also in the pull request: job_ink3d_pilot.py --pilot-version paired_face hands over to the Stage 1 job, and the older pilot versions refuse a signed bank.
- **Rule it set:** Merge pull request 2 before the Stage 1 baseline, so the baseline's receipt carries checkpoint_reload_passed, the gradient audit and per-piece draw counts. Treat a run whose reload check or gradient audit fails as unscored. Re-run scripts/stage1_cpu_wiring_check.py (0 CU, about 10 minutes on CPU) after any change to the Stage 1 loss, heads, sampler or checkpoint format. CLAUDE-001's blockers are closed: MAIN-037 put the paired-face trainer on main and signed the bank (det=+1), and these checks prove the wiring on CPU; its metering rule and the orientation caveat continue in CLAUDE-004.
- **Evidence:**
  - `scripts/stage1_cpu_wiring_check.py`
  - `tests/test_torch_stage1_wiring.py`
  - `src/vesuvius_lab/ink3d_stage1_trainer.py`
  - `scripts/colab_pipeline/job_stage1_paired_face.py`
  - `scripts/colab_pipeline/job_ink3d_pilot.py`
  - `D:\vesuvius_data\outputs\stage1_wiring_check_20261205\run_v3\CPU_WIRING_CHECK_RECEIPT.json`

<a id="EXP-20261205-CLAUDE-001"></a>

### EXP-20261205-CLAUDE-001: Stage 1 is not runnable as planned: the bank trainer builds the older V1/V2 model, and the 172 unknown-handedness bank pieces come from five scans that include every evaluation and validation piece

- **Date:** 2026-12-05 · **Track:** prize_3d_ink · **Status:** BLOCKER_FOUND · **Scope:** PRIVATE_INTERNAL
- **By:** Claude Code (records check at main 3162a0d; first raised by a separate records audit on 2026-12-04)
- **Superseded by:** [EXP-20261205-CLAUDE-003](#EXP-20261205-CLAUDE-003), [EXP-20261205-CLAUDE-004](#EXP-20261205-CLAUDE-004)
- **Key metrics:** scripts/colab_pipeline/job_ink3d_pilot.py, the only job that reads arm_s_bank_manifest.json (--prebuilt-bank-dir), imports ink3d_model and calls m3d.build_crop_ink_3d (CropInk3D) at lines 135, 695, 767 and 775; src/vesuvius_lab/ink3d_paired_face.py (PairedFaceStudent3D) is imported only by tests/test_torch_ink3d_stage0.py; no file named *paired* under D:/vesuvius_data outputs, checkpoints or cache (depth 4). Bank manifest: 172 of 208 records have handedness_det=null (140 train, 8 val_same_scroll, 24 eval), from five volumes: PHercParis4 20230205180739 (60 train), PHerc1667 20231117161658 (40 train), PHerc0009B 20250521125136 (20 train), PHerc0139 20250728140407 (24 eval), PHerc0814 20250804134230 (20 train, 8 val). Only PHercParis2Fr47 (16) and PHerc0257 (20) have handedness_det=1. 0 CU.
- **Rule it set:** Before any Stage 1 GPU spend: wire PairedFaceStudent3D into the bank trainer and prove on CPU that a real bank piece supplies its targets, its heads receive gradients, and a saved checkpoint reloads to identical predictions. Resolve handedness for the five scans, PHerc0139 and PHerc0814 first, or keep their pieces out of orientation-dependent comparisons. Meter the baseline's real cost in its first minutes: 15 CU is a cap, not an estimate.
- **Evidence:**
  - `scripts/colab_pipeline/job_ink3d_pilot.py`
  - `src/vesuvius_lab/ink3d_paired_face.py`
  - `tests/test_torch_ink3d_stage0.py`
  - `D:\vesuvius_data\cache\stage1_bank_20261203\arm_s_bank_manifest.json`

<a id="EXP-20261202-MAIN-027"></a>

### EXP-20261202-MAIN-027: KA-3D Arm T Full A100 Proof (6ee18ba0, ~12.1 CU, 0 Mesh, 0 Train): Strong 3D Ink Localization on PHerc0846B (+0.525 AP) & GP Scroll PHerc0211 (4.1x Prev), Soft-Blob Sharpness Gap Diagnosed

- **Date:** 2026-12-02 · **Track:** prize_3d_ink · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + focus-eng + auditor + coordinator)
- **Superseded by:** [EXP-20261202-MAIN-028](#EXP-20261202-MAIN-028)
- **Key metrics:** Harvest 6ee18ba0 (KA3D_ARM_T_RESULTS 917a671e, main@36a8552, ~12.1 CU A100, locality=0.0, Paul-cleared stock reader-v3/reader-v4/argus-v3-ik-clean ONLY, 0 GP-13): PHerc0846B_apanta (144 tiles, 924,933 px) hit base AP=0.7359 (+0.5248 lift over 0.2111 prev), Dice@0.5=0.6588, r=+0.6779, +48um drop -0.2207 (0.5152); GP scroll PHerc0211_crop1711 (84 tiles, 792,842 px, z=[8100..8740] >39mm below 12,944) hit base AP=0.3262 (4.1x prev 0.0792, +0.2470 lift), Dice@0.5=0.4149, r=+0.3027, +48um halved to 0.1656, Z-shuf=0.0. Direct visual inspection of PNGs (deb9a1a2, 91a2bfe4): ink regions hit dead-on, but outputs are soft ~30-40 px blobs over a 0.342 grey floor (base/disp_mean~1.0) caused by pixelwise max_4 across all 4 orientations + s_stride=4 + 256px context.
- **Rule it set:** Do NOT blind-read raw max_4 Arm T blobs yet; test 0-CU signed polarity contrast (relu(p_fwd-p_rev)) + gmean + s_stride=2 locally to crush the 0.342 grey floor, AND train native 1:1-voxel-resolution 15.8M 160^3 KA-3D Arm S on the CPU-hm pre-built shard bank (Frag1 IR + PHerc0257 real blanks + matched-brightness paired loss + polarity-cleaned Arm T teacher) for crisp readable strokes.
- **Evidence:**
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\ka3d_arm_t\gpu_harvest\KA3D_ARM_T_RESULTS.json`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\ka3d_arm_t\gpu_harvest\unmarked_panels\PHerc0846B_apanta_arm_t_2d_projection.png`
  - `D:\vesuvius_data\outputs\prize_3d_ink_2027\ka3d_arm_t\gpu_harvest\unmarked_panels\PHerc0211_crop1711_arm_t_2d_projection.png`

<a id="EXP-20261202-MAIN-022"></a>

### EXP-20261202-MAIN-022: 0-Pending PHerc0483B-hx6 Full-Scroll Harvest (9,221.52 cm2, 12/12 ctrl=0.0) & Case-1 neg_z_down Lock

- **Date:** 2026-12-02 · **Track:** first_letters · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + auditor + focus-eng)
- **Superseded by:** [EXP-20261202-MAIN-026](#EXP-20261202-MAIN-026)
- **Key metrics:** Audited PASS (39e8af82, receipt fd451e83, 280/280 chunks, 22,948 evals, 12/12 Top-K NMS seeds share_ctrl_50=0.0 & c60_ctrl=0, #01 comp=2.1755, 6 seeds >1.38, min_sep=15.97mm, protocol d71897ae). VCTRK01 chirality audit (2a078393) locked RESOLVED_CASE_1_NEG_Z_DOWN (4/4 core tracks 100% CCW, 671/671 pairs, 18/18 dirs). Wave-15 (c71570ea) live on A100: 12/12 seeds grown (~38-42 cm2 each, SHA-checkpointed 9278142c), 8 Gate-2 passes across md01-05 (up to 4.845x)
- **Rule it set:** Finish and blind-score Wave-15 PHerc0483B cleanly (0 expansion unless 3+3). Skip all other FL-only scrolls (0483A, 0490A/B, 0175B) and target ONLY 0-pending dual FL+GP scrolls (PHerc0813 -> PHerc0125 -> PHerc0800) with CPU-hm VC3D growth.
- **Evidence:**
  - `D:\vesuvius_data\outputs\metal_detector_pherc0483b_hx6_20261201\PHERC0483B_HX_HARVEST_RECEIPT.json`
  - `D:\vesuvius_data\outputs\metal_detector_pherc0483b_hx6_20261201\pherc0483b_chirality_audit.json`
  - `D:\vesuvius_data\outputs\w15_pherc0483b_20261202\W15_BUNDLE_MANIFEST.json`

<a id="EXP-20261201-MAIN-017"></a>

### EXP-20261201-MAIN-017: Entry B full 3-seed live VC3D-17502fd harvest (6/6 crossing wins) + surgical prune/snap & Zarr-3 spinlock fix (hotfix_v4f)

- **Date:** 2026-12-01 · **Track:** dec_progress_prize · **Status:** PROVEN_WIN · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm (colab-ops + focus-eng + auditor + strategist)
- **Superseded by:** [EXP-20261202-MAIN-018](#EXP-20261202-MAIN-018)
- **Key metrics:** 3-seed live Linux VC3D-17502fd receipt (84089694, tarballs 628ba481/fca3b9a3): B1 cuts windcheck_crossings 6/6 seeds (-35%..-50% on PHerc0846B, -18%..-41% on PHerc0211), sweeps PHerc0211 3/3 accepted_cm2 (mean 22.87->29.21 cm2, +27.8%) and PHerc0846B mean +22.3% (11.32->13.84 cm2; ~2x wall time uncensored). Surgical prune + 3D-crossing-guarded B3 snap (seed1 e5f8a06c: 0 crossings, 0 folds, 0.00 dup, 5/5 certified gates pass: 14.45 cm2 0846B / 30.88 cm2 0211) + _UncompressedHttpZarrV2 (fixing zarr 3.4.2 ThreadPoolExecutor spinlock across Python 3.10-3.13, 134 MB/2.01s) + bit-exact coverage_audit branch-and-bound (max_abs_diff=0.000e+00, ~20x faster; hotfix_v4f 36ffbc5ab4c9, 101 passed, 0 ML, EMBARGO PASS 59/59)
- **Rule it set:** Audit hotfix_v4f (36ffbc5ab4c9) and overlay onto slot3-entryb-v4 (~18m total), populate uncensored 3-seed README tables, and gate ANY public Entry B release behind unanimous SHIP + HELP in isolated Codex + Claude blind review (ENTRY_B_BLIND_JUDGE_GATE_PROTOCOL.md ac9fa666).
- **Evidence:**
  - `D:\vesuvius_data\outputs\dec_entry_b_verify_20261130\ENTRYB_PUBLIC_VERIFY_HARVEST_RECEIPT.json`
  - `D:\vesuvius_data\outputs\dec_entry_b_verify_20261130\ENTRY_B_BLIND_JUDGE_GATE_PROTOCOL.md`
  - `D:\vesuvius_data\outputs\entryb_hotfix_v4_20261201\ENTRYB_HOTFIX_V4_MANIFEST.json`

<a id="EXP-20261201-MAIN-016"></a>

### EXP-20261201-MAIN-016: PHerc1545 multi-turn spiral chirality Case-2 proof & audited Wave-14 dual-orientation det=+1 bundle

- **Date:** 2026-12-01 · **Track:** orientation_physics · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (auditor + strategist + focus-eng)
- **Superseded by:** [EXP-20261202-MAIN-019](#EXP-20261202-MAIN-019)
- **Key metrics:** pherc1545_chirality_audit.json (a8cd36b4) proved UNRESOLVED_INSUFFICIENT_GEOMETRY_CASE_2 on 20250821151648: VCTRK01 HTTP 404, surface-m7 9-slice max_span=306.44 deg (<360), hx6 5-plane max_proxy_span=330.76 deg (<360), 0 accepted full turns, S3 catalog_down=pos_z_down vs prior 8/8 det_fwd=-1; audited Wave-14 bundle (f088d0ccf6d0, spec d7aa27253a58) enforces --upright-recto-handed (det=+1) across BOTH pos_z_down & neg_z_down, union-autofocus twin backfill, 4-border-cleared blanks, and 2x24/2x26 split-half packs with locked 66d7a8d1 HN decoys
- **Rule it set:** Run PHerc1545 strictly in BOTH pos_z_down and neg_z_down with --upright-recto-handed (det=+1) and split-half blinding (WAVE14_PREREGISTERED_SPEC.md d7aa27253a58); parse job_pipeline gate1/*.json via gate1[str(ranked_at_margin)] primary_peak_share - control_max_share.
- **Evidence:**
  - `D:\vesuvius_data\outputs\metal_detector_pherc1545_hx_20261201\pherc1545_chirality_audit.json`
  - `D:\vesuvius_data\outputs\w14_pherc1545_20261201\WAVE14_PREREGISTERED_SPEC.md`
  - `D:\vesuvius_data\outputs\w14_pherc1545_20261201\W14_BUNDLE_MANIFEST.json`

<a id="EXP-20261201-MAIN-014"></a>

### EXP-20261201-MAIN-014: PHerc1545-hx6 Tier-1 Metal Detector full-scroll harvest (11,954.91 cm2, 12 Top-K NMS seeds)

- **Date:** 2026-12-01 · **Track:** first_letters · **Status:** PROVEN_WIN · **Scope:** PRIVATE_INTERNAL
- **By:** Main Swarm (colab-ops + auditor)
- **Superseded by:** [EXP-20261202-MAIN-019](#EXP-20261202-MAIN-019)
- **Key metrics:** Audited PASS (receipt 9de0202a, archive 1e55186d, argus_v2_step800 5ac94eaf, eligible 9.362um vol 20250821151648 FL+GP unclaimed): 11,954.91 cm2 in 4.70h on 96GB Blackwell (42.37 cm2/min), 232/232 chunks (86 sparse skipped), 19,354 windows, 8,433 raw candidates, 12 Top-K NMS seeds (min_sep=15.93 mm, 9 fwd / 3 rev, 11/12 s50_ctrl=0.000000); #01 comp=2.557 (10.97% vs 0.00% inf, row_per=0.640, ct_lam=0.704, xyz=[4498,2507,2690]), #02 comp=2.511 (7.51% vs 0.0044% = 1696x, 9 c60, peak_cycles=4.0, xyz=[3928,3824,10647]), #03 comp=2.308; vc3d_growth_protocol valid=True (8786a967, gen=165, VC3D-cc0c530 48e79e0d)
- **Rule it set:** Execute validated vc3d_growth_protocol.json (8786a967, 12 seeds, gen=165) on PHerc1545-hx6 on the first free GPU slot + run --upright-recto-handed (det=+1) multi-model reads into Wave-14 strict blind review.
- **Evidence:**
  - `D:\vesuvius_data\outputs\metal_detector_pherc1545_hx_20261201\PHERC1545_HX_HARVEST_RECEIPT.json`
  - `D:\vesuvius_data\outputs\metal_detector_pherc1545_hx_20261201\PHerc1545_hx\metal_detector_topk.json`
  - `D:\vesuvius_data\outputs\metal_detector_pherc1545_hx_20261201\PHerc1545_hx\vc3d_growth_protocol.json`

<a id="EXP-20261130-MAIN-002"></a>

### EXP-20261130-MAIN-002: Dec $20k Entry A Colab L4 GPU verification & red-team launch kit

- **Date:** 2026-11-30 · **Track:** dec_progress_prize · **Status:** DELIVERABLE_READY · **Scope:** PUBLIC_SAFE
- **By:** Main Swarm (colab-ops + strategist + auditor)
- **Superseded by:** [EXP-20261202-MAIN-018](#EXP-20261202-MAIN-018)
- **Key metrics:** 390.33s total, 2,619.88 MiB peak VRAM on NVIDIA L4; PHerc0139-w035 training-domain Dice 0.8648->0.9871 (+12.23 pp), frozen reader-v3 PR-AUC 0.715947 vs 0.716033 (close descriptive agreement); EMBARGO_AUDIT PASS 166/166 (0 findings); 0 merge conflicts on ScrollPrize/villa main@8e24544; SHA f475de4b
- **Rule it set:** Open PR A1 (84a749b) and PR A2 (4a2d6d0) on Dec 1-2 after human CONTRIBUTING.md prompts and current-main check (#2484/#2717, watch #2664); verify December 2026 Google Form URL post-Dec 1.
- **Evidence:**
  - `D:\vesuvius_data\outputs\dec_entry_a_verify_20261130\dec_entry_a_verify_20261130.tar.gz`
  - `D:\vesuvius_data\outputs\parallel-dec-prize-wing-20261129\reports\DEC_LAUNCH_KIT.md`
  - `C:\dev\projects\active\vesuvius-dec-open-source\villa-fork\PR_A1_DESCRIPTION.md`
  - `C:\dev\projects\active\vesuvius-dec-open-source\villa-fork\PR_A2_DESCRIPTION.md`

<a id="EXP-20261130-015"></a>

### EXP-20261130-015: Convergent #1 ML breakthrough H1: coupled local-3D (128^2) x 2.5D (384^2) + unchanged-center context intervention

- **Date:** 2026-11-30 · **Track:** ml_detector · **Status:** OPEN_HYPOTHESIS · **Scope:** PUBLIC_SAFE
- **By:** GPT-6 Pro
- **Superseded by:** [EXP-20261202-MAIN-023](#EXP-20261202-MAIN-023)
- **Key metrics:** 54-line AMP-safe PyTorch core (z=a+b-LSE(0,a,b) + outer-annulus blank replacement reusing local logit a); <=29 CU falsification budget; 100% 2-session convergence; SHA 3104bc51
- **Rule it set:** Queue H1 as next Track A ML R&D experiment after argus_q4_canon_v2 / r3_q4_canon_v1; gate on >=50% adhesion-FPR drop & >=95% isolated-ink retention.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\CROSS_SCROLL_INK_BREAKTHROUGH_HYPOTHESES_existing.md`

<a id="EXP-20261130-014"></a>

### EXP-20261130-014: Dec $20k Entry A (GPU verified) & Entry B (705 tests, 0 ML) + Paris4 Phase-2/3 engine (254 tests)

- **Date:** 2026-11-30 · **Track:** dec_prize · **Status:** DELIVERABLE_READY · **Scope:** PUBLIC_SAFE
- **By:** Codex + Claude Code + Main Swarm
- **Superseded by:** [EXP-20261202-MAIN-018](#EXP-20261202-MAIN-018)
- **Key metrics:** Entry A L4 GPU verified (f475de4b, 390s, w035 Dice 0.8648->0.9871); Entry B 705 passed, 0 ML; Paris4 254 passed + 65 VC3D seeds + 183-landmark r2 TPS (0.6535 vx RMS); full EMBARGO_AUDIT PASS (226 files, 0 findings)
- **Rule it set:** Launch Entry A Dec 5-7, Entry B Dec 10-14 (after Slot 3 GPU bench), and keep all public repos embargo-clean.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\HANDOFF_TO_MAIN.md`

<a id="EXP-20261130-013"></a>

### EXP-20261130-013: Entry A pre-submission PR polishes (Dec 5-7 launch)

- **Date:** 2026-11-30 · **Track:** dec_prize · **Status:** BLOCKER_FOUND · **Scope:** PUBLIC_SAFE
- **By:** GPT-6 Pro + Claude Code
- **Superseded by:** [EXP-20261202-MAIN-018](#EXP-20261202-MAIN-018)
- **Key metrics:** villa main@8e24544 has 0 merge conflicts w/ A1+A2; PHerc0139-w035 is in reader-v3 train_config.json; upstream ships estimate_canvas_offset.py; open #2664 touches upright.py; VC3D is plain GPL-3.0; PHerc1667 is EduceLab Data License
- **Rule it set:** Reframe w035 as training-domain compatibility check, address estimate_canvas_offset.py/#2644/#2449, check Dec Google Form URL after Dec 1 before opening PRs.
- **Evidence:**
  - `D:\vesuvius_data\outputs\parallel-research-wing-20261130\reports\UPSTREAM_VILLA_AND_HERCULEX_AUDIT.md`
