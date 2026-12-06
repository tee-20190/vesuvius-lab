# INVARIANTS.md — Non-Negotiable Technical, Scientific & Prize Rules

1. **Zero Data or Weights in Git:** No `.zarr`, `.tif`, `.pt`, `.safetensors`, `.npy`, or `.png` render outputs may ever be committed to `C:\dev\projects\active\vesuvius`. All live inside `D:\vesuvius_data` or cloud object storage.
2. **Disk Safety Guard:** Every CLI command and script checks disk space before writing. Refuse execution if `C:` free space `< 15 GB` or `D:` free space `< 50 GB`.
3. **Zero Training-Scroll Leakage:** Never tune thresholds, augmentations, or architectures on held-out test scroll regions. Commit SHA-256 `FREEZE.json` before evaluating any sealed split.
4. **Strict Vesuvius Prize Compliance:**
   - All ink renders, meshes, and flattenings must be **100% programmatically generated** from official CT scan volumes.
   - **Zero manual character drawing, painting, or unverified papyrological inpainting.**
   - Track exact wall-clock human interaction hours on any Grand Prize unwrapping run (`<= 8.0 hours` cap).
   - Keep code, scripts, and model definitions clean for permissive open-source release (required for every Vesuvius prize).
   - Respect scroll dataset licenses: AWS Open Data volumes under `CC BY-NC 4.0`; EduceLab/ash2txt volumes under the EduceLab Data License (`vesuvius.accept_terms` required before pulling ash2txt-hosted volumes).
5. **Anti-Pareidolia Verification Gate:** Before claiming candidate letters on an unread scroll, require: (a) deterministic reproduction from frozen checkpoint + volume coordinates, (b) shifted-depth / off-surface negative-control render proving the signal disappears off the papyrus sheet, and (c) independent blind review without telling the reviewer what Greek word is "expected."
