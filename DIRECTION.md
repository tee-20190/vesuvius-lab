# DIRECTION.md

Broad, long-term mission and overarching goals for `vesuvius-lab`. This file changes rarely; day-to-day tactical state lives in [NOW.md](NOW.md).

## Mission

Decipher the carbonized Herculaneum scrolls from X-ray CT scans and share reliable, evidence-backed readings openly so people everywhere can study the ancient texts.

## Long-term objectives

- **Generalizable 3D ink reading:** Detect and render legible ancient Greek text directly from raw CT volumes without brittle manual segmentation (currently focused on the $150K 3D Ink Detection Prize, deadline 10 January 2027, and continuing beyond it).
- **Real legibility over proxy scores:** Prioritize actual readable strokes and letters backed by transparent evidence, negative controls, and honest marking of uncertain characters.
- **Open, reproducible tooling:** Keep code, methods, and evaluations clean and reproducible so verified breakthroughs can be shared cleanly with the Vesuvius community.

## Scientific compass (non-binding)

- Test core hypotheses and failure modes cheaply (on CPU or small slices) before scaling to large GPU runs.
- Trust reproducible receipts, visual evidence, and independent verification over narrative optimism.
- Record verified wins and dead ends honestly in [research/ledger.jsonl](research/ledger.jsonl) so every future session learns from what actually happened.
- Favor simple, working pipelines over premature scaffolding, ceremony, or abstractions before the core signal works.
