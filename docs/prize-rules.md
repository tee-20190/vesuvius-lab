# Prize rules

_The $150K prize was checked live on 5 December 2026 against its section and the Terms and Conditions on [scrollprize.org/prizes](https://scrollprize.org/prizes), its [submission form](https://docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA/viewform) and the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt); the other prizes on 4 December, against the same page and the organizers' prize document (`34_prizes.md` in the ScrollPrize/villa repository). Rules change. Check the live page before relying on a detail; where this page and the live page differ, the live page wins._

## $150K 3D Ink Detection Prize (our target)

- **Deadline:** Sunday 10 January 2027, 11:59 pm Pacific.
- **Input:** one 3D crop of the CT volume, at most 2.5 mm on each side (256³ voxels at 9 µm fits). No segmentation or mesh, and no information from outside the crop; the one exception is simple blending of overlapping predictions from adjacent crops at inference, such as averaging or weighted tiling. The model may predict intermediate quantities, such as surfaces or fibres, from the same crop, and any post-processing may use only what is inside the crop.
- **How ink is scored:** predictions are evaluated in a thin slab around the recto, and ink that stays on a single sheet, without bleeding onto the neighbouring sheets, is strongly favoured.
- **To win outright:** legible text in at least 5 of the reserved regions, each with at least 10 consecutive letters, on one line or across two lines. The reserved regions are the highest-z third of each of the 13 Grand Prize volumes (8 to 9 µm scans), plus any other scan, at any resolution, of the same physical region. The method that recovers the most text wins, and whole words, sentences and columns count for more than isolated letters. If nobody reaches the bar, the organizers may award part of the prize.
- **Training data:** nothing from the reserved regions, in any form, from any scan of them. The official DINOVOL checkpoints on Hugging Face are exempt. All other data may be used.
- **Use during development:** the model may be run on the reserved regions while it is being developed, for example to inspect predictions or choose hyperparameters. The final model must still be trained only on other data, "reproducibly from what you submit".
- **One method:** it must run unchanged on every scroll. The judges may also run it on data that has not been released.
- **Release, by the deadline:** the entry need not be open source when it is submitted, but by the deadline its code, weights and training data must be public under "an open license" (no specific license is named). It must include an inference script for a whole volume or a z range, with instructions, a short write-up of the method, and a list of every training volume and region, with coordinates, so the organizers can check that none overlaps a reserved region. To accept a prize, the method must be open source under a permissive license, and payment details are due within 30 days of the announcement.
- **Submission:** the [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA/viewform), filled in by the team leader for a team. It asks for an email address, full name, team name, a link to one GitHub repository that covers the model, training and the inference script and links to all the training data it needs, and acceptance of the terms.
- **Not stated on the page:** an output format, registration requirements, Docker, limits on the number of submissions, and judging hardware. Discord posts mention AWS H100, L40 and L4 machines for judging; treat that as unverified.

**Organizer rulings on Discord** (recorded in [MAIN-019](../research/INDEX.md#EXP-20261202-MAIN-019) and [MAIN-033](../research/INDEX.md#EXP-20261203-MAIN-033)):

- Pretrained community models trained outside the reserved regions may be used without retraining.
- reader-v3 and reader-v4 are explicitly cleared.
- Any model or prediction that touches a reserved region is disallowed.
- The official DINOVOL checkpoints are exempt (organizers' pull request #2836).

**How the project enforces this:** `src/vesuvius_lab/ink3d_firewall.py` (reserved regions with a 32-voxel safety margin, the 2.5 mm crop limit, banned checkpoints, control scrolls) and `configs/gp_top_third_holdout.json` (the reserved region of each Grand Prize volume, hash-pinned). The project also keeps PHerc0841 for one final evaluation and keeps its control scrolls (PHerc0846B, PHerc0211, PHerc0306B) out of training; those are our rules, not the prize's. The Stage 1 job's bank check accepts records of a Grand Prize scroll only from its listed volume, so other scans of those scrolls, such as a higher-resolution rescan, stay out of training. The prize lets a model be run on the reserved regions during development; our own blind rule does not, and whether to allow one look is decision D6 in [NOW.md](../NOW.md).

## Other prizes

| Prize | Money | Deadline | Notes |
|---|---|---|---|
| Monthly Progress Prize | $20K for the best submission each month | Next: 31 December 2026, 11:59 pm Pacific | Standalone audit tools are discouraged. Past $20K winners were surface and unwrapping tools. |
| First Letters | $50K per scroll, up to 5 more | 25 June 2027 | 17 eligible volumes. PHerc0846A and PHerc0846B were awarded to other teams on 24 November 2026. |
| Paris 4 title | $50K | 25 June 2027 | Our hunt is parked. |
| 2027 Grand Prize | $1M ($800K, $100K, $50K, $50K) | 25 June 2027 | 13 volumes. On 30 November the project also recorded these requirements from the rules: Discord registration, at most 8 hours of human time on the target unrolling, a Docker image and public training runs ([MAIN-005](../research/INDEX.md#EXP-20261130-MAIN-005)); recheck before relying on them. |

## Data licenses

The AWS Open Data volumes are under CC BY-NC 4.0. Volumes hosted by EduceLab and ash2txt are under the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt), which forbids redistributing the data without written approval from Vesuvius Challenge. Training data drawn from those volumes therefore cannot simply be published to meet the release rule: publishing the crops needs that approval, and the organizers have not been asked whether labels, coordinates and a script that fetches the official volumes would be enough (decision D6 in [NOW.md](../NOW.md)). See [INVARIANTS.md](../INVARIANTS.md) rule 4.
