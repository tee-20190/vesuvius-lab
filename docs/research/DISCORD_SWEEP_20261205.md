# Vesuvius Challenge Discord Intel Sweep — 2026-12-05

## TL;DR

1. **Major official 3D ink drop (Dec 5):** Vesuvius team member `@err` released **`stos` (`scribble-to-scribe`)** — an MIT-licensed **25.57M-parameter 3D U-Net** trained solely on **6 non-Grand-Prize scrolls** (`100%` clean of GP-13 reserved thirds), plus a 6-scroll 3D scribble dataset, a `PHerc1667` recto/verso/winding dataset, and merged `ScrollPrize/villa` train/grow/infer code (`2.4 µm` in → `9.6 µm` level-2 aligned out, with a spacing-conditioned FiLM layer for `9 µm` fine-tuning).
2. **Four binding rule unlocks from `@Paul` (Dec 4–5):** Precomputed **umbilici are now allowed** at inference (and you may auto-compute one from raw CT volume alone when none is public; rules page will be updated), the **`2.5 mm` cube cap is inference-only**, **resampling / upsampling / super-resolution inside the crop is allowed**, and competitors **may specify their model's preferred slab thickness** alongside submission (judges will also inspect cross-sections directly for adjacent-sheet bleed-through).
3. **Competitor 3D ink status:** Nobody has publicly shown legible multi-scroll 3D ink at `8–9 µm` yet; `@KLAVIS` (lifted Reader V3/V4 PU labels, matching 2D on known scrolls) remains the strongest public rival, `@err`'s `stos` is the first open proof-of-concept generalizing across rolled `2.4 µm` scrolls, `@Jason` is debugging raw-cube 3D models, `@Chase` believes 5 weeks is doable, and `@Armando_Gaona` doubts anyone will hit 5 scrolls by Jan 10.
4. **Our two open organizer questions:** **Neither has been explicitly answered by organizers on Discord yet**, but today's official `stos` release sets strong practical defaults — `stos/infer.py` writes **multiscale `uint8` `[0, 255]` OME-Zarr** (`zstd`, `["z","y","x"]`) and distributes training data as **Parquet 3D coordinates + labels + a JSON manifest of official S3 Zarr URLs** (no raw CT redistribution).
5. **Bottom line for our plan after our Phase 1B null (`EMA AP 0.460` vs `0.439`):** Stop iterating blind on our tiny `362K` multi-head recipe; immediately audit our flat-`l_ink` failure against `stos` (`25.57M`, ink-only, pure BCE on sparse scribbles + explicit `no_ink`/`verso`/`verso_fibre`/`air` shares, `100K` updates), leverage `stos` + `pherc1667-two-faced` for cleaner 3D labels/warm-starts, adopt the `stos` OME-Zarr/manifest defaults while asking Paul our 2 short compliance questions, and keep `PHerc0841` sealed.

---

## 1. Coverage

- **Server:** Vesuvius Challenge (`guild_id: 1079907749569237093`), read-only DOM sweep via authenticated browser subagent (`https://discord.com`, host-verified, `0` blocked origins, `0` messages/reactions/settings changed).
- **Watermark baseline (prior store):** `11,984` Discord messages (`3,365` organizer messages) across `271` channels/threads + `156` GitHub items (`9` docs, `60` issues, `87` PRs). Prior newest timestamps: `#announcements` `2026-12-01T11:32:20Z`, `#rules` `2026-07-29T16:44:34Z`, `#general` `2026-12-03T23:22:48Z`, `#unrolling-vc3d` `2026-12-03T16:15:02Z`, `#papyrology` `2026-12-03T21:56:03Z`, `#ink-detection` `2026-12-03T19:15:39Z`, `#show-and-tell` `2026-12-03T23:30:41Z`, `#robots` `2026-12-01T18:14:02Z`.
- **Sidebar audit (`0` new channels):** Exact same 13 channels as Dec 3 (`#rules`, `#announcements`, `#general`, `#show-and-tell`, `#ink-detection`, `#unrolling-vc3d`, `#papyrology`, `#speculation`, `#offtopic`, `#find-a-team`, `#intros`, `#robots`, `#office-hours`). There is no separate `#3d-ink`, `#segmentation`, `#progress-prizes`, `#villa`, or `#data` channel.
- **Sweep date range:** From each channel's watermark through **`2026-12-05T19:51:48Z`** (`#general` / `#speculation` / `#ink-detection` live captures).
- **Ingested into store (`D:\vesuvius_data\discord_intel\vesuvius_intel.sqlite`):** **`468` strictly new messages** saved in [sweep_20261205](file:///D:/vesuvius_data/discord_intel/sweep_20261205/) (`priority_text_channels.json`: `207`; `forum_threads.json`: `33`; `organizer_search_context_channels.json`: `228`), bringing the store to **`12,452` Discord messages** (`3,410` organizer messages) across `274` channels/threads (`0` missing authors, `0` missing timestamps).

| Channel / Forum | Type | New Messages | Organizer Posts | Date Range (UTC) | Notes |
|---|---|---:|---:|---|---|
| `#announcements` | Announcement | `0` | `0` | — | Confirmed watermark (`2026-12-01T11:32Z`) is still latest post |
| `#rules` | Text | `0` | `0` | — | Unchanged since `2026-07-29` |
| `#general` | Text | `146` | `18` | `2026-12-04T04:16Z` – `2026-12-05T19:51Z` | Zero gaps; 0 inline threads active in last 30d |
| `#unrolling-vc3d` | Text | `29` | `0` | `2026-12-04T01:05Z` – `2026-12-05T18:32Z` | Zero gaps; 0 inline threads active after watermark |
| `#papyrology` | Text | `32` | `0` | `2026-12-03T22:02Z` – `2026-12-05T18:58Z` | Zero gaps |
| `#ink-detection` | Forum | `12` | `6` | `2026-12-04T15:41Z` – `2026-12-05T19:11Z` | `11` new in *3D Ink Prize rules* thread + `1` in *reader-v4 in villa*; `0` new in *reserved z-ranges*; server search `in:ink-detection after:2026-12-03` confirmed `0` missed threads |
| `#show-and-tell` | Forum | `19` | `1` (+`4` `@err`) | `2026-12-04T02:40Z` – `2026-12-05T11:24Z` | `3` new threads (*scribble-to-scribe* `7`, *orc optimizer* `7`, *V³* `2`) + `3` updated (*ATLAS 15k* `1`, *Synthetic CT* `1`, *vesuvius-surface-kit* `1`); `6` other recent threads checked (`0` new) |
| `#robots` | Forum | `2` | `0` | `2026-12-04T22:39Z` | `2` new in *PHerc0332 spiral fit* (`Jason`); all other threads `>=5d` old |
| `#speculation` *(search hit)* | Text | `39` | `4` | `2026-10-30T21:55Z` – `2026-12-05T19:41Z` | Previously unswept; harvested due to Dec 5 `@sean` & `@Forrest` posts |
| `#offtopic` *(search hit)* | Text | `189` | `16` | `2026-12-02T20:13Z` – `2026-12-05T19:01Z` | Previously unswept; harvested due to Dec 4 `@Forrest` posts (confirmed casual/hardware/Claude discussion, no hidden rules) |

- **Organizer Discord UI searches (`after:2026-12-02`):**
  - `Paul` (`pmh47`): `10` hits (`7` new post-watermark — all captured in full).
  - `sean` (`bruniss`): `26` hits + `3` live `#speculation`/`#general` posts — all captured in full.
  - `Forrest` (`verditelabs`): `47` hits + `1` live `#speculation` post — all captured in full.
  - `Jordi` (`jordi45698`, `alumni`): `3` hits — all captured in full.
  - `federican` (`0`), `jrudolph` / `johannes9317` (`0`), `stephen` / `.scrollboy` (`0`), `giorgio` (`0` — Jordi uses `giorgioangel` on GitHub), `seth` / `stewart` (`0`), `natfriedman` (`0`), `julian_swearengin` / `julianch` (`0`), `brent` / `seales` (`0`).
- **What could not be reached / limitations:**
  - Low-priority channels `#find-a-team`, `#intros`, and voice `#office-hours` were not directly scrolled (covered only by server-wide organizer searches, which returned `0` hits there).
  - Image attachments posted in `#general`, `#unrolling-vc3d`, `#papyrology`, and `#show-and-tell` (including `@err`'s `stos` preview image, `@KLAVIS`'s V3 vs V4 comparisons, `@Hari Seldon`'s `p30m` comparisons, and `@Qual`'s MANB unroll) were not downloaded or visually inspected; only text and links were harvested.
  - `@err` was not run through `from:err` search (not on the initial organizer list prior to discovering `stos`), though all 10 active text/forum channels were completely swept since the watermark.

---

## 2. Organizer Statements and Rule Clarifications (Quoted Exactly)

### 3D Ink Detection Prize Rules (`\$150K`, deadline `2027-01-10 23:59 PT`)

1. **Intermediate quantities predicted inside the crop are allowed**
   - **Author:** `Forrest` | **Channel:** `#general` | **Date:** `2026-12-04 04:19 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1079907750265499772/1578264358507773973
   - *(Replying to `@Jason` asking if a raw-CT-only model may predict mesh, page normal, recto face, and ink):*
   > "You may predict intermediate quantities (e.g. surfaces or fibres) from the same crop."

2. **Resampling inside the crop + precomputed umbilicus allowed (with recto/verso caveat)**
   - **Author:** `Paul` | **Channel:** `#ink-detection` (*3D Ink Prize rules: can pretrained community models be used as components?*) | **Date:** `2026-12-04 15:50 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1577597382995087412/1578438378049900584
   - *(Replying to `@Tyler` asking (1) about resampling `8.64 µm` and `9.36 µm` volumes to a fixed `9 µm` voxel size before cropping, and (2) about computing a scroll centre axis from a low-res view of the whole volume):*
   > "1 - your method should work on crops (of the allowed physical size) from the original volume; you can choose to resample as the first stage of your method
   >
   > 2 - you can assume access to a precomputed umbilicus -- but note this is not very reliable for determining recto vs verso sides of the sheet"

3. **`2.5 mm` window applies to inference only (not training)**
   - **Author:** `Paul` | **Channel:** `#ink-detection` (*3D Ink Prize rules...*) | **Date:** `2026-12-04 18:18 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1577597382995087412/1578475723738448074
   - *(Replying to `@Forrest`: "Does the 2.5mm^3 window apply to 1) training, 2) inference, or 3) both training and inference?"):*
   > "inference only"

4. **Within-crop super-resolution / upsampling is allowed**
   - **Author:** `Paul` | **Channel:** `#general` | **Date:** `2026-12-05 15:55 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1079907750265499772/1578802120885542923
   - *(Replying to `@Forrest`: "I assume that you are allowed to do things like super resolution and upsampling which would increase the voxel count of your cube, but that doesn't increase the actual physical dimensions of what you're inferencing on"):*
   > "yes"

5. **Rules page will be updated to allow umbilici**
   - **Author:** `Paul` | **Channel:** `#ink-detection` (*3D Ink Prize rules...*) | **Date:** `2026-12-05 16:33 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1577597382995087412/1578811636888903681
   - *(Replying to `@Tyler` asking to add umbilicus allowance to the rules page):*
   > "we'll update the rules page to say umbilici are allowed"
   - *(Fact check against live GitHub `ScrollPrize/villa` `scrollprize.org/docs/34_prizes.md` as of `2026-12-05 20:00 UTC`: the latest commit on `34_prizes.md` is still `6d96303a` from `2026-12-03T17:56Z`; the umbilicus edit has not been merged to the web page yet.)*

6. **Auto-computing an umbilicus from raw scan volume alone is allowed when none is public**
   - **Author:** `Paul` | **Channel:** `#ink-detection` (*3D Ink Prize rules...*) | **Date:** `2026-12-05 17:36 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1577597382995087412/1578827459862986814
   - *(Replying to `@Chase`: "when a scroll has no public umbilicus, may we compute the umbilicus automatically from the scan volume alone (no segmentation or meshes) and use it as the precomputed umbilicus at inference?"):*
   > "yes, you may. we might or might not use a different one when evaluating"

7. **Slab thickness & cross-section bleed-through judging**
   - **Author:** `Paul` | **Channel:** `#ink-detection` (*3D Ink Prize rules...*) | **Date:** `2026-12-05 19:11 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1577597382995087412/1578851302421700681
   - *(Replying to `@Swedisch_Fish`: "roughly what slab half-width (in voxels around the recto, like +-2, +-4, or +-8) is used when projecting 3D predictions onto the reference surface for judging?"):*
   > "you can specify what slab thickness your model is best at, alongside your submission. if you don't specify, we'll try different values. in any case we will assess the trade-off between readability and thickness -- and also evaluate in cross-section to directly check for bleed-through to adjacent sheets"

### Other Organizer Technical & Policy Notes

8. **First Letters Prize privacy rule**
   - **Author:** `Paul` | **Channel:** `#general` | **Date:** `2026-12-04 15:15 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1079907750265499772/1578429515091410985
   > "you shouldn't show/publicise your first letters prize submissions until they're judged; you could show some preliminary result on the same area though"

9. **Free voxel-accurate recto/verso + instance labels from masked windings**
   - **Author:** `sean` | **Channel:** `#general` | **Date:** `2026-12-04 20:08 UTC`
   - **Link:** https://discord.com/channels/1079907749569237093/1079907750265499772/1578503275945132154
   > "in this instance @Hari Seldon has masked out adjacent windings, and thus has "free" voxel accurate recto and verso models (we obv know the recto since the sheet is there) , so you can just cv find contours or raycast from either side and have perf lbls"

10. **Official `stos` 3D ink proof-of-concept release (team baseline previewed by Paul on Dec 1)**
    - **Author:** `err` | **Channel:** `#show-and-tell` (*scribble-to-scribe: a proof of concept for generalizable 3d ink detection in rolled herc scrolls*) | **Date:** `2026-12-05 05:28–05:29 UTC` & `09:24 UTC`
    - **Links:** https://discord.com/channels/1079907749569237093/1578644301561339904/1578644301561339904 , https://discord.com/channels/1079907749569237093/1578644301561339904/1578644432981594243 , https://discord.com/channels/1079907749569237093/1578644301561339904/1578703478610595841
    > "stos is a 3d unet with bce trained on ink and no-ink scribbles (drawn in 3d or placed onto the recto from segment meshes). from scribbles alone, it learns to shape full letters! so once it's trained, you can grow the scribbles on the "ink prediction manifold" to get dense pseudo-labels directly on the recto, all bootstrapped from scribbles"
    >
    > "the shared checkpoint was trained with very few labels, but still shows promising generalization across untrained scrolls. if you want to follow this direction, i'd say the main quest right now is to harvest as many labels as possible: its inputs are ~2.4um, and its outputs are ~9.6um (aligned to the ct zarr's level 2!). you can use it to harvest and directly add recto-placed labels to your 9um model (even in scrolls where nothing has been read so far :))"
    >
    > "another direction is training/finetuning recto/verso/winding models for recto-placing 2d labels/scribbles. for that, we're also releasing a mini-set of accurate winding boundaries and recto/verso faces for 1667: https://huggingface.co/buckets/scrollprize/datasets/tree/pherc1667-two-faced"
    >
    > "for 9um scans, the network already has a spacing-conditioned film layer, so you can train or finetune it on 9um directly. if you upsample your 9um scan and cdf-match it with a few of the trained scrolls, the model can find some signal already (though it's the same case as ink_9um, this checkpoint doesn't natively work on the 9um distribution)"
    >
    > *(On whether the shown preview was a full held-out region):* "not entirely, but, if you held it out, the model seems to converge on the same signal if you train it with the rest of 1667"

11. **Why inner/middle sheets show more ink than outer sheets (unwrappability, not ink physics)**
    - **Author:** `sean` | **Channel:** `#speculation` | **Date:** `2026-12-05 19:19–19:41 UTC`
    - **Links:** https://discord.com/channels/1079907749569237093/1164719267565027399/1578853277280243753 , `.../1578858837987819662` , `.../1578858936134803568`
    > "interestingly its the exact opposite in pherc 172"
    > "the middle is usually a bit more "open" and it is stiffer, so typically straighter"
    > "i think its just a consequence of unwrappability rather than a characteristic of ink"

12. **Scroll 3 unroll in progress + `Orc` / Unfolded Muon CNN optimizer release**
    - **Author:** `sean` | **Channel:** `#general` | **Date:** `2026-12-05 19:19 UTC` | **Link:** https://discord.com/channels/1079907749569237093/1079907750265499772/1578853355810459800
    > "we're workin on a unroll still will share soon!"
    - **Author:** `Jordi` (`alumni`) | **Channel:** `#show-and-tell` (*orc optimizer*) | **Date:** `2026-12-04 20:42 UTC` | **Link:** https://discord.com/channels/1079907749569237093/1578511818094018690/1578511818094018690
    > "https://github.com/giorgioangel/orc ... an optimizer for convolutional layers in CNNs called Orc. It's a sort of fancy Muon-C with some tunable hyperparameters. I found it to work decently well on some architectures and losses, on others it still trails the Unfolded Muon. So I am also sharing an optimized version of the latter (Unfolded Muon) for convolutions."

---

## 3. Data, License and Submission News

### Facts (verified from Discord + live `ScrollPrize/villa` / `huggingface.co/scrollprize/stos`)
- **Brand-new official 3D ink checkpoint, code, and two datasets (Dec 5, `@err`):**
  - **Checkpoint (MIT):** `https://huggingface.co/scrollprize/stos` (`stos-25.57m-linear-fs4.pt`, `98 MiB`, `25.57M`-param residual 3D U-Net, `linear` head, `field_stride=4`, `update=100000`, EMA teacher, spacing-conditioned FiLM layer).
  - **Clean non-GP provenance verified on model card:** Trained strictly across 6 non-Grand-Prize scrolls — **`PHerc1667`, `PHerc0139`, `PHercParis4`, `PHerc0814`, `PHerc0009B`, `PHerc0500P2`**. Zero GP-13 scrolls and zero `PHerc0841`/`0846B`/`0306B`/`0211` overlap.
  - **6-scroll 3D scribble + grown-region dataset:** `https://huggingface.co/buckets/scrollprize/datasets/tree/stos` (`stos_ink_labels.parquet` with `points_zyx` in level-0 voxels and `label` in `{ink, no_ink, verso, verso_fibre, air}` + `manifest.json` pointing to official S3 Zarr URLs).
  - **`PHerc1667` two-faced boundary/recto/verso dataset:** `https://huggingface.co/buckets/scrollprize/datasets/tree/pherc1667-two-faced`.
  - **Code merged into `ScrollPrize/villa` `main`:** `https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/ink_detection/stos` (`train.py`, `grow.py`, `infer.py`, `model.py`, `data.py`, `kernels.py`).
- **New community tools released Dec 4–5:**
  - `@Jordi` (`giorgioangel/orc`): `Orc` and optimized `Unfolded Muon` optimizers for CNNs (`#show-and-tell`, Dec 4).
  - `@Jmsteph` (`jstephens38/v-cubed`, MIT): browser-based 3D voxel + `.npy` ink prediction inspector streaming directly from S3 (`#show-and-tell`, Dec 4).
  - `@jamiejmann` (`jamiejmann/vesuvius-cpu-reader`): Windows CPU reader supporting Reader V4 (`#ink-detection`, Dec 5).
  - `@lilashes121`: `ScrollPrize/villa` PRs `#2855` (FoldBridge walker) and `#2859` (`12.6x` exact CPU speedup for `SheetNormalField`), both with `villa-review` merge recommendations (`#unrolling-vc3d`, Dec 4).
- **No new scrolls, no deadline changes, no license changes, and no blog post yet:**
  - Zero new `#announcements` posts since Dec 1 (the 3D ink blog post Paul previewed on Dec 1 has not shipped yet).
  - `2027-01-10 23:59 PT` deadline is unchanged.
  - Judging mechanics clarified (not changed): umbilici allowed (rules page update pending), `2.5 mm` is inference-only, within-crop upsampling/resampling allowed, competitors can specify preferred slab thickness, and cross-section bleed-through will be checked directly.

---

## 4. Competitor Progress on 3D Ink Detection

### What is verified fact vs. what is actually producing legible 3D ink
1. **Vesuvius Team (`@err`) — `stos` (`scribble-to-scribe`) [FACT, Dec 5]:**
   - **Approach:** `25.57M`-parameter residual 3D U-Net with a spacing-conditioned FiLM layer, trained with **pure BCE** on sparse 3D ink/no-ink/verso/verso_fibre/air scribbles (`1-vx` tube expansion dropping contested voxels + `--papyrus-threshold 0.25` air filtering + explicit class-balance shares `ink` 40–50% and negatives split `30:10:5:5` across `no_ink:verso:verso_fibre:air`), EMA teacher, `100,000` updates. Followed by `grow.py` (oriented-face geodesic propagation along one CT face within `<=30°` normal change and `<=12 vx` column depth without crossing the sheet midline, gated by teacher probability `>=0.8`/`<=0.1` and `4-vx` opposite-label veto) to bootstrap dense recto-localized pseudo-labels.
   - **Results:** `@err` reports that from sparse scribbles alone it learns full letter shapes in 3D and *"shows promising generalization across untrained scrolls"* at **`~2.4 µm` input → `~9.6 µm` level-2 aligned output**. Critically, `@err` states explicitly: *"this checkpoint doesn't natively work on the 9um distribution"* (though upsampling + CDF-matching finds some signal, and the spacing-conditioned FiLM layer is ready to train/fine-tune directly on `9 µm`).
2. **`@KLAVIS` (Domenico Russo) — DINO-free 3D ink from Reader V3/V4 labels [FACT, Dec 3–5]:**
   - **Approach:** Lifting 2D `Reader V3`/`V4` PU-trained labels onto 3D surfaces (`~2 vx` normal accuracy on good meshes; keeping details private since Dec 3). On Dec 4–5 in `#general`, `@KLAVIS` spent most of his public messages debating `Reader V3` vs `Reader V4` (noting `V4` opens glyph loops like `ρ` and cuts 3D blobbiness when stretched P60/65–P99, while `V3` retains slightly more faint ink; `@Hari Seldon` and `@nvining` showed regions where `V4` drops faint strokes/half an upsilon).
   - **Results:** No new 3D ink renders posted Dec 4–5; his Dec 3 baseline claim (matching 2D `V3` in blind tests on known scrolls and edging plain `V3` on an unseen scroll) remains the strongest public competitor claim on `8–9 µm` 3D ink.
3. **`@Jason` — Raw-cube 3D ink + surface/normal/recto prototype [FACT, Dec 4]:**
   - **Approach:** Transitioning from a mesh-steered 3D model to a raw-CT-cube-only 3D model predicting mesh, page normal, recto face, and ink (fits multiple batches under 10 GB VRAM).
   - **Results:** Explicitly struggling with recto-face prediction from a small cube: *"accurately predicting recto face off a 64 voxel cube...... was a pain in the butt..... I need to stop over complicating everything"* (`#general`, Dec 4 `04:16Z`). No legible unseen-scroll 3D results posted.
4. **`@Prodigle`, `@Chase`, `@brak`, `@Billow`, `@Mohamad Al-zawahreh`, `@Armando_Gaona`, `@VSkinox` [FACT, Dec 4–5]:**
   - **`@Prodigle`:** Quiet Dec 4–5 (no new public updates after his Dec 3 RunPod+local 4090s comment).
   - **`@Chase`:** Asked Paul about auto-computing umbilici on Dec 5 (`17:22Z`) — confirming he is actively building an inference pipeline — and replied to `@Armando_Gaona` on Dec 5 (`02:07Z`) that *"5 weeks is manageable imo"*.
   - **`@brak`:** Actively testing 3D ink, asked `@err` about `stos` held-out generalization, lamented that `atlas-mini-h` is disqualified due to GP-scroll training, and plans to try Jordi's `Orc`/Muon optimizers to save vast.ai compute.
   - **`@VSkinox`:** Pivoted from `PHerc0175A` FLP to the 3D ink challenge (`#papyrology`, Dec 3 `22:08Z`) and updated his 3D synthetic scroll generator + small 3D sheet detector (`#show-and-tell`, Dec 4 `22:42Z`, roughly on par with `atlas-mini-h` on sheets, not yet ink).
   - **`@Armando_Gaona`:** Reported running V3/V4 across `~55,000 cm²` of lower-2/3 surfaces across 26 scrolls and finding very few legible letters, concluding odds of anyone hitting `5` scrolls by Jan 10 are very low (`#show-and-tell/orc optimizer`, Dec 5 `01:55Z`).
   - **`@Billow`** & **`@Mohamad Al-zawahreh`:** Both announced entering the `\$150K` 3D ink challenge on Dec 4 (no 3D results yet).
   - **`@Qual`:** Actively unrolling `MANB` with an unreleased larger Atlas surface model (`#unrolling-vc3d`, Dec 4–5) and explicitly said *"ink is too much time consuming"* — not competing on 3D ink.
   - **`@Hari Seldon` / `@nvining` (`ScrollFiesta!`):** Open-sourced their `p30m` 2D ink model + geometry pipeline on Dec 4; focused on 2D surfaces/FLP, not 3D ink.

**Inference (plain assessment):** Nobody on Discord has demonstrated legible, bleed-free `8–9 µm` 3D ink generalizing across unseen scrolls yet. The ONLY open, concrete 3D ink recipe currently demonstrating legible cross-scroll letter formation in rolled 3D CT space is **`@err`'s `stos` (`25.57M` 3D U-Net + pure BCE on sparse scribbles + explicit `no_ink`/`verso`/`verso_fibre`/`air` negatives + oriented-face geodesic pseudo-label growth)** — and right now even `stos` only works natively at `2.4 µm`, leaving the `8–9 µm` prize field wide open.

---

## 5. Answers to Our Two Open Organizer Questions

### Question (a): What output format do the organizers prefer for a z-ROI 3D ink inference script?
- **Status: Not answered yet** directly by any organizer across the entire `12,452`-message Discord corpus or `156` GitHub items.
- **Exact current written rule (`34_prizes.md`):** *"Include: code, model weights, a script that runs inference on a whole volume or on a z-range of one (z-ROI), instructions for running it, and a short write-up of your method."* No file container, dtype, compression, or axis order is mandated in the 3D Ink section.
- **Closest official precedent (FACT — inference from team's own Dec 5 code):**
  - Today's official team 3D ink PoC (`ScrollPrize/villa/vesuvius/src/vesuvius/ink_detection/stos/infer.py`) outputs a **multiscale OME-Zarr** (`pred.ome.zarr`) with **`dtype=uint8`** (`np.rint(np.clip(prob, 0, 1) * 255)`), **`zstd` level 3 (`shuffle=2`)**, `separator="/"`, `fill_value=0`, `skip_empty=True`, and `_ARRAY_DIMENSIONS = ["z", "y", "x"]` (with `.npz` supported as an alternate debug output and LZW `.tif` for `.tifxyz` surface projections).
  - Earlier in `#unrolling-vc3d` (`2026-09-24`, `msg:1552733186851606530`), `@sean` likewise remarked: *"future ones we prob should output the uint8 softmax/sigmoid"*, and `34_prizes.md` Progress Prizes cites *"OME-Zarr or Zarr arrays"* as standard community format.
  - Paul's Dec 5 ruling (`msg:1578851302421700681`) adds one concrete submission metadata point: you can specify your model's preferred **slab thickness** alongside the submission.

### Question (b): Does publishing crop coordinates, derived masks, hashes and a fetch script satisfy the open training-data rule without redistributing EduceLab raw CT?
- **Status: Not answered yet** directly by any organizer across the entire `12,452`-message Discord corpus or `156` GitHub items.
- **Exact current written rule (`34_prizes.md` + submission form):** *"your code, model weights and training data must be publicly released under an open license by the deadline"*, *"List every volume and region used in training, with coordinates, so we can verify none overlaps a reserved region"*, and the submission form asks for a GitHub repo that links all required training data; meanwhile `dl.ash2txt.org/LICENSE.txt` bars raw CT redistribution without written approval. No organizer has ruled on whether the coordinates + masks + hashes + fetch-script pattern satisfies the rule by itself.
- **Closest official precedent (FACT — inference from team's own Dec 5 dataset release):**
  - `@err`'s official `stos` dataset (`hf://buckets/scrollprize/datasets/stos`, Dec 5) does **NOT** redistribute raw CT crops. Instead, it publishes **Parquet coordinate/label files (`stos_ink_labels.parquet` with `scroll`, `label`, `points_zyx`) plus a `manifest.json` linking each scroll's official S3 Open Data Zarr URL** (`https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/...`).
  - **Inference:** That strongly suggests coordinates + derived labels/masks + SHA-256 hashes + an official S3 fetch script is the exact intended pattern, **but** because no organizer has confirmed it in writing for third-party prize entries under the EduceLab license, tee should still post a concise confirmation question to `@Paul` in `#ink-detection` by mid-December.

---

## 6. What This Should Change in Our Plan (Top 5 Concrete Recommendations)

1. **Halt blind scaling of our `362K` multi-head `PairedFaceStudent3D` baseline; run a 0-CU diagnostic directly contrasting it against `@err`'s `stos` (`25.57M`) before spending any more of our `38.82 CU` Stage-1 cap.**
   - *Tied to evidence:* Our Phase 1B baseline (`EXP-20261205-MAIN-038`) had `362,162` params, shared a single decoder across `l_mid` + `l_axis` + `l_verso` + `l_ink`, ran `160` updates (`640` crops), and left `l_ink` completely flat (`0.734 → 0.721`) while geometry losses fell — yielding chance cross-scroll AP (`0.460` vs `0.439`) and zero `PHerc0846B` stroke localization. By contrast, today's working official `stos` model uses **`25.57M` params (`70×` larger)**, **ink-only supervision** (zero competing geometry heads — reinforcing `@sean`'s Oct 14 split-decoder warning and `@Jason`'s Dec 4 warning against overcomplicating small-cube recto prediction), **sparse clean BCE with explicit `no_ink:verso:verso_fibre:air` class shares + `--papyrus-threshold 0.25` air filtering**, and **`100,000` updates**.
   - *Concrete action:* At `0 CU` on CPU, inspect `vesuvius/src/vesuvius/ink_detection/stos/{model,data,train,grow}.py` and diagnose whether our flat `l_ink` came from (i) `362K` capacity starvation, (ii) shared-decoder gradient conflict with `l_mid`/`l_axis`/`l_verso`, (iii) noisy dense labels / missing `--papyrus-threshold` air masking, or (iv) `160`-update under-training.

2. **Add a clean, bounded `scrollprize/stos` fine-tune / warm-start track on `9 µm` scrolls (100% prize-clean, zero GP-13 overlap, leaves `PHerc0841` sealed).**
   - *Tied to evidence:* `scrollprize/stos` is MIT-licensed, trained strictly on 6 non-GP scrolls (`1667`, `0139`, `Paris4`, `0814`, `0009B`, `0500P2`), already has a **spacing-conditioned FiLM layer** explicitly built by `@err` for `9 µm` fine-tuning (`msg:1578644432981594243`), and is immediately compliant under `@Paul`'s Dec 2 pretrained-component clearance (`msg:1577600793710698638`).
   - *Concrete action:* First run a fast `0 CU` CPU probe of `stos-25.57m-linear-fs4.pt` (upsample + CDF-match on cached `PHerc0846B_apanta` and `PHerc0139-w040/w044`) to see its exact zero-shot baseline, then budget a clean Stage-1 GPU comparison fine-tuning `stos` directly on `9 µm` non-GP + allowed lower-2/3 scrolls (using `--preload-ram` and exact `ink`/`no_ink`/`verso`/`verso_fibre`/`air` category shares) against a split-decoder / higher-capacity fix of our own model.

3. **Upgrade our 3D training labels using `stos` (`2.4 µm → 9.6 µm` level-2 aligned) + `pherc1667-two-faced` + V3/V4 consensus — instead of noisy dense 2D projections alone.**
   - *Tied to evidence:* `@err` called harvesting recto-placed `9.6 µm` labels via `stos` *"the main quest right now"* and shipped `stos_ink_labels.parquet` + `pherc1667-two-faced` today (`msg:1578644432981594243`). Meanwhile, Dec 4–5 `#general` comparisons (`@KLAVIS`, `@Hari Seldon`, `@nvining`) showed `Reader V4` yields crisp separated strokes but can drop faint strokes that `Reader V3` catches.
   - *Concrete action:* Pull `hf://buckets/scrollprize/datasets/stos` and `pherc1667-two-faced` on `CPU-hm` (`0.26 CU/hr`, zero GPU CU), audit every coordinate against `configs/gp_top_third_holdout.json` (`5ba6f0d5`), and replace/augment our dense rasterized masks with sparse high-confidence `ink` + oriented-face `grow.py` pseudo-scribbles + explicit `verso` / `no_ink` / `air` negatives (strictly excluding `PHerc0841`, `PHerc0846B`, `PHerc0306B`, `PHerc0211` and all GP-13 top thirds).

4. **Revisit three constraints we were over-tightening — now explicitly loosened by `@Paul` on Dec 4–5:**
   - *Tied to evidence:*
     1. **`2.5 mm` is inference-only** (`msg:1578475723738448074`) → we may train on wider spatial context or multi-scale crops if helpful, while keeping inference strictly `<= 2.5 mm`.
     2. **Within-crop resampling / upsampling is allowed at inference** (`msg:1578438378049900584`, `msg:1578802120885542923`) → we can normalize `8.64 µm` and `9.36 µm` scrolls to a single canonical voxel spacing inside the `<=2.5 mm` crop (removing cross-scanner scale shift!) and even test 2× within-crop upsampling for `stos`.
     3. **Precomputed / auto-computed umbilicus is allowed at inference** (`msg:1578811636888903681`, `msg:1578827459862986814`) — *but* keep Paul's two caveats front and center: *"not very reliable for determining recto vs verso"* and *"we might or might not use a different one when evaluating"*.
     4. **Slab thickness is specifiable alongside submission & cross-section bleed-through is judged directly** (`msg:1578851302421700681`) → add an explicit **cross-section bleed-through check + slab-thickness sweep (`±1, ±2, ±3, ±4 vx`)** to our clean dev scorecard so we ship an evidence-backed slab-thickness recommendation.

5. **Standardize our submission packaging on `stos`'s OME-Zarr + Parquet/S3-manifest pattern now, and have tee post one short 2-question check to `@Paul` in `#ink-detection` by mid-December.**
   - *Tied to evidence:* Both open questions (z-ROI output format and non-redistribution of EduceLab raw CT) remain explicitly unanswered on Discord, creating a compliance gap noted in `CLAUDE-007`/`CLAUDE-008`.
   - *Concrete action:* Implement `uint8` `[0, 255]` multiscale OME-Zarr (`zstd`, `["z","y","x"]`) as our z-ROI inference output format (matching `stos/infer.py`), package training data as coordinates + masks/Parquet scribbles + SHA-256 checksums + S3 fetch manifest (matching `hf://buckets/scrollprize/datasets/stos`), and ask `@Paul` directly to confirm both points before our Jan 3 `L4` dry run. *(Keep Jordi's Dec 4 `Orc`/Unfolded Muon optimizer parked until after we establish a clear above-chance 3D baseline with standard AdamW.)*
