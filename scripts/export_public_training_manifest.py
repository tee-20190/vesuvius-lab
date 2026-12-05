"""Export a pointer-only public manifest of the regions a Stage-1 shard bank was cut from.

Reads an `arm_s_bank_manifest.json` and writes two files: `PUBLIC_TRAINING_DATA_MANIFEST.json` and
`TRAINING_REGIONS.md`. They say where every shard came from (public volume URL, native L0 [z, y, x] crop origin,
size, recto normal sign, shard SHA-256), how to fetch the CT and rebuild a shard, and prove with HoldoutFirewall that
no record touches a reserved top third or a sealed or excluded scroll. They hold no CT bytes, no local or VM paths and
no internal notes; a leak scan refuses to write them otherwise. The 2023 EduceLab DLS scans (PHercParis4, PHerc1667,
Frag1 / PHercParis2Fr47) are pointer-only: their terms forbid redistributing the data, so fetch them from the source.

usage: python scripts/export_public_training_manifest.py --bank-manifest arm_s_bank_manifest.json --out-dir DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from vesuvius_lab import ink3d_arm_s_data as arm_s
from vesuvius_lab import ink3d_dataset as ds
from vesuvius_lab import ink3d_firewall as fw

SCHEMA = "vesuvius_public_training_data_manifest/v1"
JSON_NAME = "PUBLIC_TRAINING_DATA_MANIFEST.json"
MD_NAME = "TRAINING_REGIONS.md"
EXPORTER = "scripts/export_public_training_manifest.py"

# 2023 Diamond Light Source scans released under EduceLab-Scrolls terms: no redistribution, fetch from the source.
EDUCELAB_DLS_2023_PARENTS: frozenset[str] = frozenset({"PHercParis4", "PHerc1667", "PHercParis2Fr47"})
EDUCELAB_NOTE = (
    "2023 DLS scan under EduceLab-Scrolls data terms: do not redistribute the data; this manifest only points to it. "
    "Fetch it from the official source after accepting the data agreement."
)
PUBLIC_DATA_TERMS_URL = "https://scrollprize.org/data"

# Fields copied from a bank record as they are (everything else, including VM paths, is dropped).
RECORD_FIELDS: tuple[str, ...] = (
    "split",
    "kind",
    "scroll",
    "physical_parent",
    "segment_id",
    "volume_id",
    "pitch_um",
    "row_frac",
    "label_shift_yx",
    "recto_normal_sign_applied",
    "volume_det3d",
    "canonicalized_det1",
    "handedness_det",
    "source_mesh",
    "shard_format",
)

LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal tag", re.compile(r"PRIVATE_INTERNAL", re.IGNORECASE)),
    ("windows path", re.compile(r"\b[A-Za-z]:[\\/]")),
    ("backslash path", re.compile(r"\\\\")),
    ("colab vm path", re.compile(r"/content/")),
    ("wsl mount path", re.compile(r"/mnt/[a-z]/")),
    ("home path", re.compile(r"/(home|Users)/[^/\s\"]+/")),
    ("google drive", re.compile(r"drive\.google\.com|My Drive", re.IGNORECASE)),
    ("email address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("local host", re.compile(r"localhost|127\.0\.0\.1")),
)


class ExportError(RuntimeError):
    """The bank cannot be exported publicly as it stands."""


def _https(uri: str | None) -> str | None:
    return ds.uri_to_https(uri) if uri else None


def _segment_registry() -> dict[str, ds.DonorSegmentSpec]:
    reg: dict[str, ds.DonorSegmentSpec] = {}
    for spec in ds.PILOT_V1_1_SEGMENTS:
        reg.setdefault(spec.segment_id, spec)
    return reg


def _volume_sources() -> dict[tuple[str, str], dict[str, Any]]:
    """(physical parent, volume id) -> public CT pointer, from the same registries the bank builders use."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for spec in ds.PILOT_V1_1_SEGMENTS:
        out.setdefault(
            (spec.scroll, spec.volume_id),
            {"ome_zarr_l0_uri": spec.volume_uri, "pitch_um": spec.pitch_um, "frame": "native_L0"},
        )
    f1 = arm_s.FRAG1_SPEC
    out[(f1["scroll"], f1["volume_id"])] = {
        "ome_zarr_l0_uri": f1["zarr_url"],
        "pitch_um": f1["src_pitch_um"],
        "frame": f"resampled_{f1['src_pitch_um']}um_to_{f1['dst_pitch_um']}um",
        "extra_uris": {
            "meta": f1["meta_url"],
            "ir": f1["ir_url"],
            "mask": f1["mask_url"],
            "inklabels": f1["inklabels_url"],
            "ppm": f1["ppm_url"],
        },
    }
    p257 = arm_s.PH0257_CLUSTER_A_SPEC
    out.setdefault(
        (p257["scroll"], p257["volume_id"]),
        {"ome_zarr_l0_uri": p257["ct_http_base"], "pitch_um": p257["pitch_um"], "frame": "native_L0"},
    )
    return out


def _record_proof(
    firewall: fw.HoldoutFirewall,
    rec: dict[str, Any],
    *,
    eval_parents: frozenset[str],
    allow_gp_lower: bool,
    allow_pherc1447_lower: bool,
) -> dict[str, Any]:
    scroll = str(rec.get("scroll") or "")
    volume_id = rec.get("volume_id")
    volume_id = None if volume_id is None else str(volume_id)
    hf_row_path = rec.get("hf_row_path")
    split = str(rec.get("split"))
    shape = [int(v) for v in rec["shape_zyx"]]
    origin = rec.get("crop_origin_zyx")
    parent = firewall.resolve_record_parent(scroll, volume_id=volume_id, hf_row_path=hf_row_path)
    declared = rec.get("physical_parent")
    if declared is not None and str(declared) != parent:
        raise ExportError(f"record {rec.get('rel_shard')}: physical_parent {declared!r} != firewall parent {parent!r}")
    firewall.assert_not_sealed(parent, context=f"public export of {rec.get('rel_shard')}")
    if origin is None:
        if parent in firewall.gp_volumes:
            raise ExportError(
                f"record {rec.get('rel_shard')} on GP scroll {parent} has no native L0 crop origin, so it cannot be "
                "proven outside the reserved top third"
            )
        if split != "train":
            raise ExportError(f"record {rec.get('rel_shard')}: {split} record without a crop origin")
        # Not a GP volume: only identity, sealing and exclusion rules apply; z is in the record's own frame.
        firewall.assert_training_box_allowed(
            scroll,
            0,
            shape[0],
            volume_id=volume_id,
            hf_row_path=hf_row_path,
            allow_gp_lower=allow_gp_lower,
            allow_pherc1447_lower=allow_pherc1447_lower,
            eval_parents=eval_parents,
        )
        return {
            "physical_parent": parent,
            "gp_volume": False,
            "rule": "training_box_identity_and_exclusions",
            "z_interval": None,
            "checked": True,
            "reserved_third_overlap_slices": 0,
        }
    z_lo = int(origin[0])
    z_hi = z_lo + shape[0]
    if split == "train":
        res = firewall.assert_training_box_allowed(
            scroll,
            z_lo,
            z_hi,
            volume_id=volume_id,
            hf_row_path=hf_row_path,
            allow_gp_lower=allow_gp_lower,
            allow_pherc1447_lower=allow_pherc1447_lower,
            eval_parents=eval_parents,
        )
        rule = "training_box"
    else:
        res = firewall.assert_outside_reserved_top_third(
            scroll,
            z_lo,
            z_hi,
            volume_id=volume_id,
            hf_row_path=hf_row_path,
            context=f"public export of {rec.get('rel_shard')}",
        )
        rule = "outside_reserved_top_third"
    proof: dict[str, Any] = {
        "physical_parent": parent,
        "gp_volume": bool(res.get("gp_volume")),
        "rule": rule,
        "z_interval": [z_lo, z_hi],
        "checked": True,
    }
    if res.get("gp_volume"):
        zmin = int(res["z_holdout_min"])
        proof["z_holdout_min"] = zmin
        proof["moat_margin_slices"] = int(res["moat_margin_slices"])
        proof["reserved_third_overlap_slices"] = max(0, z_hi - zmin)
    else:
        proof["reserved_third_overlap_slices"] = 0
    return proof


def build_public_manifest(bank: dict[str, Any], *, bank_manifest_sha256: str, firewall: fw.HoldoutFirewall) -> dict:
    """The public manifest for a bank manifest, after every record passes the firewall (raises otherwise)."""
    records = bank.get("records") or []
    if not records:
        raise ExportError("bank manifest has no records")
    if bank.get("holdout_manifest_sha256") != firewall.manifest_sha256:
        raise ExportError(
            f"bank was built against holdout manifest {bank.get('holdout_manifest_sha256')!r}, "
            f"not the current {firewall.manifest_sha256!r}"
        )
    eval_parents = frozenset(
        firewall.resolve_record_parent(
            str(r.get("scroll") or ""), volume_id=r.get("volume_id"), hf_row_path=r.get("hf_row_path")
        )
        for r in records
        if r.get("split") == "eval"
    )
    allow_gp_lower = bool(bank.get("allow_gp_lower", False))
    allow_pherc1447_lower = bool(bank.get("allow_pherc1447_lower", False))
    registry = _segment_registry()
    sources = _volume_sources()
    recto_signs = bank.get("segment_recto_signs") or {}
    det3d = bank.get("scroll_volume_det3d") or {}

    out_records: list[dict[str, Any]] = []
    volumes: dict[tuple[str, str], dict[str, Any]] = {}
    segments: dict[str, dict[str, Any]] = {}
    for rec in records:
        proof = _record_proof(
            firewall,
            rec,
            eval_parents=eval_parents,
            allow_gp_lower=allow_gp_lower,
            allow_pherc1447_lower=allow_pherc1447_lower,
        )
        parent = proof["physical_parent"]
        rel = str(rec.get("rel_shard") or rec.get("path") or "")
        entry: dict[str, Any] = {k: rec[k] for k in RECORD_FIELDS if rec.get(k) is not None}
        entry["shard"] = Path(rel.replace("\\", "/")).name
        entry["shard_sha256"] = str(rec["sha256"]).lower()
        entry["shard_bytes"] = int(rec["bytes"])
        entry["crop_shape_zyx"] = [int(v) for v in rec["shape_zyx"]]
        origin = rec.get("crop_origin_zyx")
        entry["crop_origin_zyx_L0"] = None if origin is None else [int(v) for v in origin]
        entry["educelab_dls_2023_pointer_only"] = parent in EDUCELAB_DLS_2023_PARENTS
        entry["firewall"] = proof
        out_records.append(entry)

        vid = str(rec.get("volume_id"))
        key = (parent, vid)
        if key not in volumes:
            src = sources.get(key)
            if src is None:
                raise ExportError(f"no public source registered for volume {vid} of {parent}")
            vol: dict[str, Any] = {
                "physical_parent": parent,
                "volume_id": vid,
                "pitch_um": src["pitch_um"],
                "ome_zarr_l0_https": _https(src["ome_zarr_l0_uri"]),
                "frame": src["frame"],
                "volume_det3d": det3d.get(parent),
                "educelab_dls_2023_pointer_only": parent in EDUCELAB_DLS_2023_PARENTS,
            }
            if src["ome_zarr_l0_uri"].startswith("s3://"):
                vol["s3_uri"] = src["ome_zarr_l0_uri"]
            if "extra_uris" in src:
                vol["extra_https"] = dict(src["extra_uris"])
            spec = firewall.gp_volumes.get(parent)
            if spec is not None:
                vol["gp_volume"] = True
                vol["shape_zyx_L0"] = list(spec.shape_zyx_l0)
                vol["z_holdout_min"] = int(spec.z_holdout_min)
            else:
                vol["gp_volume"] = False
            vol["terms"] = EDUCELAB_NOTE if parent in EDUCELAB_DLS_2023_PARENTS else f"See {PUBLIC_DATA_TERMS_URL}"
            volumes[key] = vol

        seg_id = rec.get("segment_id")
        if seg_id and seg_id not in segments:
            spec_seg = registry.get(str(seg_id))
            if spec_seg is None:
                raise ExportError(f"segment {seg_id!r} is not in the public segment registry")
            segments[str(seg_id)] = {
                "segment_id": spec_seg.segment_id,
                "physical_parent": parent,
                "split": spec_seg.split,
                "volume_id": spec_seg.volume_id,
                "mesh_tifxyz_https": _https(spec_seg.tifxyz_uri),
                "ink_labels_https": _https(spec_seg.labels_uri),
                "label_level": spec_seg.label_level,
                "row_frac": list(spec_seg.row_frac),
                "recto_normal_sign": recto_signs.get(str(seg_id)),
            }

    out_records.sort(key=lambda e: (e["split"], e["physical_parent"], e.get("segment_id") or "", e["kind"], e["shard"]))
    overlap = sum(int(e["firewall"]["reserved_third_overlap_slices"]) for e in out_records)
    if overlap:
        raise ExportError(f"reserved-third overlap {overlap} slices; refusing to export")
    gp_margins = [e["firewall"]["moat_margin_slices"] for e in out_records if e["firewall"].get("gp_volume")]
    counts = Counter((e["split"], e["kind"], e["physical_parent"]) for e in out_records)
    return {
        "schema": SCHEMA,
        "exporter": EXPORTER,
        "source_bank": {
            "schema": bank.get("schema"),
            "manifest_sha256": bank_manifest_sha256,
            "created_utc": bank.get("created_utc"),
            "n_shards": len(out_records),
            "all_shards_det1_signed": bank.get("all_shards_det1_signed"),
            "teacher_sha256s": list(bank.get("teacher_sha256s") or []),
        },
        "contains_ct_bytes": False,
        "coordinates": "native L0 voxel [z, y, x] crop origins in the listed volume, unless the volume frame says otherwise",
        "volumes": sorted(volumes.values(), key=lambda v: (v["physical_parent"], v["volume_id"])),
        "segments": sorted(segments.values(), key=lambda s: s["segment_id"]),
        "records": out_records,
        "counts": [
            {"split": k[0], "kind": k[1], "physical_parent": k[2], "n": n} for k, n in sorted(counts.items())
        ],
        "firewall_proof": {
            "holdout_manifest_sha256": firewall.manifest_sha256,
            "safety_moat_voxels": int(bank.get("safety_moat_voxels", fw.SAFETY_MOAT_VOXELS)),
            "records_checked": len(out_records),
            "gp_records": len(gp_margins),
            "reserved_third_overlap_slices": 0,
            "min_moat_margin_slices": min(gp_margins) if gp_margins else None,
            "eval_parents": sorted(eval_parents),
            "sealed_or_excluded_records": 0,
        },
        "rebuild": {
            "ct": (
                "Open the volume's OME-Zarr level 0 (anonymous HTTPS or s3 --no-sign-request) and read "
                "[z0:z0+dz, y0:y0+dy, x0:x0+dx] at crop_origin_zyx_L0 with crop_shape_zyx."
            ),
            "labels": (
                "Rasterise the segment's ink labels onto its tifxyz mesh with the listed label_shift_yx and recto "
                "normal sign (vesuvius_lab.ink3d_dataset / ink3d_arm_s_data in the vesuvius-lab repository)."
            ),
            "verify": "A rebuilt shard should hash to shard_sha256 (SHA-256 of the .npz file).",
        },
    }


def render_markdown(man: dict[str, Any]) -> str:
    fp = man["firewall_proof"]
    lines = [
        "# Training regions of the Stage-1 shard bank",
        "",
        (
            f"Bank manifest SHA-256 `{man['source_bank']['manifest_sha256']}` ({man['source_bank']['n_shards']} "
            f"shards, schema `{man['source_bank']['schema']}`). This file holds pointers only: no CT bytes."
        ),
        "",
        "## Firewall proof",
        "",
        f"- Holdout manifest SHA-256 `{fp['holdout_manifest_sha256']}`",
        f"- Records checked: {fp['records_checked']} ({fp['gp_records']} on Grand Prize volumes)",
        f"- Overlap with any reserved top third: {fp['reserved_third_overlap_slices']} slices",
        (
            f"- Smallest margin below `z_holdout_min - moat`: {fp['min_moat_margin_slices']} slices "
            f"(moat {fp['safety_moat_voxels']} voxels)"
        ),
        f"- Records on sealed or excluded scrolls: {fp['sealed_or_excluded_records']}",
        "",
        "## Volumes",
        "",
        "| Parent | Volume | Pitch (um) | Frame | OME-Zarr L0 | Terms |",
        "|---|---|---|---|---|---|",
    ]
    for v in man["volumes"]:
        terms = "EduceLab terms, pointer only" if v["educelab_dls_2023_pointer_only"] else "see scrollprize.org/data"
        lines.append(
            f"| {v['physical_parent']} | {v['volume_id']} | {v['pitch_um']} | {v['frame']} | "
            f"{v['ome_zarr_l0_https']} | {terms} |"
        )
    lines += [
        "",
        f"EduceLab note: {EDUCELAB_NOTE}",
        "",
        "## Segments",
        "",
        "| Segment | Split | Mesh (tifxyz) | Ink labels | Rows | Recto sign |",
        "|---|---|---|---|---|---|",
    ]
    for s in man["segments"]:
        lines.append(
            f"| {s['segment_id']} | {s['split']} | {s['mesh_tifxyz_https']} | {s['ink_labels_https']} | "
            f"{s['row_frac'][0]}-{s['row_frac'][1]} | {s['recto_normal_sign']} |"
        )
    lines += ["", "## Counts", "", "| Split | Kind | Parent | Shards |", "|---|---|---|---|"]
    for c in man["counts"]:
        lines.append(f"| {c['split']} | {c['kind']} | {c['physical_parent']} | {c['n']} |")
    lines += [
        "",
        "## How to fetch and rebuild",
        "",
        f"- CT: {man['rebuild']['ct']}",
        f"- Labels: {man['rebuild']['labels']}",
        f"- Check: {man['rebuild']['verify']}",
        "",
        "## Records",
        "",
        "| Shard | Split | Kind | Parent | Segment | Origin z,y,x (L0) | Shape | Recto sign | SHA-256 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in man["records"]:
        origin = "resampled frame" if e["crop_origin_zyx_L0"] is None else ",".join(map(str, e["crop_origin_zyx_L0"]))
        lines.append(
            f"| {e['shard']} | {e['split']} | {e['kind']} | {e['physical_parent']} | {e.get('segment_id') or '-'} | "
            f"{origin} | {'x'.join(map(str, e['crop_shape_zyx']))} | {e.get('recto_normal_sign_applied')} | "
            f"`{e['shard_sha256']}` |"
        )
    return "\n".join(lines) + "\n"


def leak_scan(text: str) -> list[str]:
    """Names of the leak patterns found in `text` (empty when it is clean)."""
    return [name for name, pat in LEAK_PATTERNS if pat.search(text)]


def export(bank_manifest: Path, out_dir: Path, *, firewall: fw.HoldoutFirewall | None = None) -> dict[str, Any]:
    raw = bank_manifest.read_bytes()
    bank = json.loads(raw.decode("utf-8"))
    fwall = firewall or fw.HoldoutFirewall()
    man = build_public_manifest(bank, bank_manifest_sha256=hashlib.sha256(raw).hexdigest(), firewall=fwall)
    js = json.dumps(man, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    md = render_markdown(man)
    leaks = sorted(set(leak_scan(js)) | set(leak_scan(md)))
    if leaks:
        raise ExportError(f"leak scan refused the export: {leaks}")
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = (out_dir / JSON_NAME, out_dir / MD_NAME)
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise ExportError(f"refusing to overwrite {existing} in {out_dir}")
    targets[0].write_text(js, encoding="utf-8", newline="\n")
    targets[1].write_text(md, encoding="utf-8", newline="\n")
    return {
        "json": str(targets[0]),
        "markdown": str(targets[1]),
        "json_sha256": hashlib.sha256(js.encode("utf-8")).hexdigest(),
        "markdown_sha256": hashlib.sha256(md.encode("utf-8")).hexdigest(),
        "records": len(man["records"]),
        "volumes": len(man["volumes"]),
        "segments": len(man["segments"]),
        "min_moat_margin_slices": man["firewall_proof"]["min_moat_margin_slices"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        summary = export(args.bank_manifest, args.out_dir)
    except (ExportError, fw.HoldoutViolationError) as exc:
        print(f"EXPORT_REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
