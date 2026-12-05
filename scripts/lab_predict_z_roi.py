#!/usr/bin/env python3
"""Lab entry point for z-ROI inference: `scripts/predict_z_roi.py` under the lab's holdout policy.

Scope: PRIVATE_INTERNAL. Lab-only: this file never ships in the public submission. The public CLI,
`scripts/predict_z_roi.py`, applies no lab policy, and in the lab's checkout it refuses command-line runs and points
here, so that every run of ours goes through this policy:

- PHerc0841 is the sealed internal holdout: a volume that `--scroll-id`, its path or a Grand Prize manifest match
  names as that scroll is refused before the checkpoint loads, unless `--locked-final-eval-0841` is passed for the
  one locked final evaluation.
- The lab must know which scroll it reads (from `--scroll-id`, the Grand Prize manifest or the path), so that a
  renamed copy cannot slip past the seal; `--scroll-id` and the path must name the same physical scroll.
- A copy of a Grand Prize volume (a volume with its level-0 shape) runs only as that volume, at the manifest's pitch.

Everything else, flags included, is the public CLI's; this adds only `--locked-final-eval-0841`.

    python scripts/lab_predict_z_roi.py --volume <CT volume> --checkpoint <weights> --out-dir <new dir> [...]
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import ink3d_zroi_stream as zs

PUBLIC_CLI = Path(__file__).resolve().with_name("predict_z_roi.py")
ENTRY_POINT = "scripts/lab_predict_z_roi.py"


def load_public_cli() -> ModuleType:
    """The public CLI as a module (its command-line guard does not run on import)."""
    spec = importlib.util.spec_from_file_location("predict_z_roi_public_cli", PUBLIC_CLI)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load the public CLI {PUBLIC_CLI}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_volume_check(*, locked_final_eval: bool) -> Callable[..., dict[str, Any]]:
    """The lab's holdout policy as a `volume_check` for the public CLI's `main`."""

    def check(
        *,
        args: argparse.Namespace,
        vol: Any,
        ident: dict[str, Any],
        roi: tuple[tuple[int, int, int], tuple[int, int, int]],
        firewall: fw.HoldoutFirewall,
    ) -> dict[str, Any]:
        def parent(sid: str) -> str:
            return firewall.resolve_physical_parent(sid)

        gp = ident["gp"]
        same = ident["gp_shape_match"]
        path_scroll = ident["scroll_id_in_path"]
        # every scroll this volume is said to be, or looks like, is checked against the sealed list first
        named = {args.scroll_id, path_scroll, gp["scroll_id"] if gp else None, *(g["scroll_id"] for g in same)}
        for sid in sorted(s for s in named if s):
            firewall.assert_not_sealed(sid, context="z-ROI inference", allow_locked_final_eval_0841=locked_final_eval)
        if args.scroll_id and path_scroll and parent(args.scroll_id) != parent(path_scroll):
            raise SystemExit(
                f"--scroll-id {args.scroll_id} (parent {parent(args.scroll_id)}) disagrees with {path_scroll} in the "
                f"path (parent {parent(path_scroll)})"
            )
        claimed = args.scroll_id or path_scroll
        if gp is None and same:
            if claimed:
                mine = [g for g in same if parent(claimed) == parent(g["scroll_id"])]
            else:
                mine = same if len(same) == 1 else []
            if not mine:
                names = ", ".join(f"{g['scroll_id']} {g['listed_volume_id']}" for g in same)
                raise SystemExit(
                    f"{args.volume} has the level-0 shape {list(vol.shape)} of Grand Prize volume {names}: in the lab a "
                    "copy of a Grand Prize volume runs only as that volume (pass its --scroll-id)"
                )
            gp = mine[0]
            if not math.isclose(float(ident["pitch_um"]), float(gp["pitch_um"]), rel_tol=1e-6):
                raise SystemExit(
                    f"voxel pitch {ident['pitch_um']} um ({ident['pitch_source']}) disagrees with the manifest pitch "
                    f"{gp['pitch_um']} um of {gp['scroll_id']} {gp['listed_volume_id']}, whose copy this is"
                )
        scroll_id = args.scroll_id or (gp["scroll_id"] if gp else path_scroll)
        if not scroll_id:
            raise SystemExit("cannot tell which scroll this volume is: pass --scroll-id (the lab's holdout policy needs it)")
        physical = parent(scroll_id)
        if gp and physical != parent(gp["scroll_id"]):
            raise SystemExit(f"--scroll-id {scroll_id} (parent {physical}) disagrees with the volume's scroll {gp['scroll_id']}")
        firewall.assert_not_sealed(physical, context="z-ROI inference", allow_locked_final_eval_0841=locked_final_eval)
        lo, hi = roi
        return {
            "entry_point": ENTRY_POINT,
            "scroll_id": scroll_id,
            "physical_parent": physical,
            "gp_volume": gp,
            "reserved_third": zs.reserved_third_overlap(gp, lo[0], hi[0]),
            "sealed_check": "PHerc0841 locked final evaluation" if locked_final_eval else "passed",
            "holdout_manifest_sha256": firewall.manifest_sha256,
        }

    return check


def main(argv: list[str] | None = None) -> int:
    rest = list(sys.argv[1:] if argv is None else argv)
    lab = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    lab.add_argument("--locked-final-eval-0841", action="store_true")
    known, rest = lab.parse_known_args(rest)
    cli = load_public_cli()
    if {"-h", "--help"} & set(rest):
        print(__doc__)
    return int(cli.main(rest, volume_check=make_volume_check(locked_final_eval=bool(known.locked_final_eval_0841))))


if __name__ == "__main__":
    raise SystemExit(main())
