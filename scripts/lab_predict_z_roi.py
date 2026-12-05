#!/usr/bin/env python3
"""Lab entry point for z-ROI inference: `scripts/predict_z_roi.py` under the lab's holdout policy.

Scope: PRIVATE_INTERNAL. Lab-only: this file never ships in the public submission. The public CLI,
`scripts/predict_z_roi.py`, applies no lab policy, and in the lab's checkout its `main()` refuses any run whose volume
check does not return this policy's record, from the command line or imported, and points here, so that every run
of ours goes through this policy:

- PHerc0841 is the sealed internal holdout: a volume that `--scroll-id`, any scroll-shaped segment of its path, any
  path segment containing that ID, or a Grand Prize manifest match names as that scroll is refused before the
  checkpoint loads, unless `--locked-final-eval-0841` is passed for the one locked final evaluation.
- The lab must know which scroll it reads (from `--scroll-id`, the Grand Prize manifest or the path), so that a
  renamed copy cannot slip past the seal; `--scroll-id` and the path must name the same physical scroll.
- A copy of a Grand Prize volume (a volume with its level-0 shape) runs only as that volume: the public CLI then uses
  that volume's manifest pitch (no `--pitch-um` needed; one that disagrees is refused, and so is a pitch the copy
  states that is not the manifest's) and reports its reserved third.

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
# every name of a sealed scroll, aliases included: a path segment containing one names that scroll
SEALED_NAMES = tuple(
    sorted({*fw.SEALED_SCROLLS, *(a for a, parent in fw.PARENT_SCROLL_ALIASES.items() if parent in fw.SEALED_SCROLLS)})
)


def load_public_cli() -> ModuleType:
    """The public CLI as a module. In this checkout its `main()` runs only with a volume check, such as this one."""
    spec = importlib.util.spec_from_file_location("predict_z_roi_public_cli", PUBLIC_CLI)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load the public CLI {PUBLIC_CLI}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sealed_names_in_path(location: str) -> list[str]:
    """The sealed scrolls a segment of `location` names: a scroll-shaped segment, or any segment containing a sealed
    scroll's name in any case (`<sealed>.zarr`, `<sealed>_crop`)."""
    segments = [s.lower() for s in str(location).replace("\\", "/").split("/") if s]
    return [name for name in SEALED_NAMES if any(name.lower() in seg for seg in segments)]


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
        """Refuse the run under the lab's policy, or return its record. `roi` is not needed here: the public CLI
        reports the reserved third of the Grand Prize volume this returns."""

        def parent(sid: str) -> str:
            return firewall.resolve_physical_parent(sid)

        def seal(sid: str) -> None:
            firewall.assert_not_sealed(sid, context="z-ROI inference", allow_locked_final_eval_0841=locked_final_eval)

        gp = ident["gp"]
        same = ident["gp_shape_match"]
        path_scrolls = zs.scroll_ids_in_path(args.volume)
        path_scroll = path_scrolls[0] if path_scrolls else None
        # every scroll this volume is said to be, or looks like, is checked against the sealed list first
        named = {
            args.scroll_id,
            *path_scrolls,
            *sealed_names_in_path(args.volume),
            gp["scroll_id"] if gp else None,
            *(g["scroll_id"] for g in same),
        }
        for sid in sorted(s for s in named if s):
            seal(sid)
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
            # a copy that states a pitch must state the manifest's (the public CLI allows 0.1% for stated metadata)
            try:
                stated = zs.volume_pitch_from_metadata(vol)
            except zs.VolumeFormatError:
                stated = None  # metadata that cannot be used: the public CLI refuses it when it resolves the pitch
            if stated is not None and not math.isclose(float(stated["pitch_um"]), float(gp["pitch_um"]), rel_tol=1e-6):
                raise SystemExit(
                    f"the voxel pitch {stated['pitch_um']} um that {args.volume} states ({stated['source']}) disagrees "
                    f"with the manifest pitch {gp['pitch_um']} um of {gp['scroll_id']} {gp['listed_volume_id']}, whose "
                    "copy this is"
                )
        scroll_id = args.scroll_id or (gp["scroll_id"] if gp else path_scroll)
        if not scroll_id:
            raise SystemExit("cannot tell which scroll this volume is: pass --scroll-id (the lab's holdout policy needs it)")
        physical = parent(scroll_id)
        if gp and physical != parent(gp["scroll_id"]):
            raise SystemExit(f"--scroll-id {scroll_id} (parent {physical}) disagrees with the volume's scroll {gp['scroll_id']}")
        seal(physical)
        return {
            "entry_point": ENTRY_POINT,
            "scroll_id": scroll_id,
            "physical_parent": physical,
            "scroll_ids_in_path": path_scrolls,
            "gp_volume": gp,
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
