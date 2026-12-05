"""Export a pointer-only public manifest of the regions a Stage-1 shard bank was cut from.

Reads an `arm_s_bank_manifest.json` and writes two files: `PUBLIC_TRAINING_DATA_MANIFEST.json` and
`TRAINING_REGIONS.md`. They say where every shard came from (public volume URL, native L0 [z, y, x] crop origin,
size, recto normal sign, shard SHA-256), how to fetch the CT and rebuild a shard, and prove with HoldoutFirewall that
no record touches a reserved top third or a sealed or excluded scroll. They hold no CT bytes, no local or VM paths and
no internal notes: every exported bank and record field is type-checked (identifiers, numbers, signs, digests, an ISO
timestamp), and a leak scan of the finished text refuses to write them otherwise. The 2023 EduceLab DLS scans (PHercParis4, PHerc1667,
Frag1 / PHercParis2Fr47) are pointer-only: their terms forbid redistributing the data, so fetch them from the source.

usage: python scripts/export_public_training_manifest.py --bank-manifest arm_s_bank_manifest.json --out-dir DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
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

SPLITS: tuple[str, ...] = ("train", "eval", "val_same_scroll")

# Exported identifier fields must be plain names: no paths, spaces or free text.
_ID_FIELDS: dict[str, re.Pattern[str]] = {
    "scroll": re.compile(r"^PHerc[0-9A-Za-z]+$"),
    "physical_parent": re.compile(r"^PHerc[0-9A-Za-z]+$"),
    "segment_id": re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"),
    "volume_id": re.compile(r"^[0-9]{8,20}$"),
    "kind": re.compile(r"^[a-z0-9_]{1,64}$"),
    "shard_format": re.compile(r"^[a-z0-9_.]{1,64}$"),
    "source_mesh": re.compile(r"^[A-Za-z0-9._-]{1,128}$"),
}
_SHARD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
# Stage-1 shard bank schemas (`ka3d_arm_s_shard_bank_v2`, `..._v2_1_det1`, ...): nothing else is exported as one.
_BANK_SCHEMA = re.compile(r"^ka3d_arm_s_shard_bank_v[0-9][0-9a-z_]{0,40}$")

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
    ("temp path", re.compile(r"/tmp/|/var/folders/|AppData", re.IGNORECASE)),
    ("data uri", re.compile(r"\bdata:[a-z]+/[a-z0-9.+-]+[;,]", re.IGNORECASE)),
)


class ExportError(RuntimeError):
    """The bank cannot be exported publicly as it stands."""


def _https(uri: str | None) -> str | None:
    return ds.uri_to_https(uri) if uri else None


def _shard_name(rec: dict[str, Any]) -> str:
    return Path(str(rec.get("rel_shard") or rec.get("path") or "").replace("\\", "/")).name


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _int_list(v: Any, n: int) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == n and all(_is_int(x) for x in v)


def validate_record(rec: dict[str, Any]) -> None:
    """Refuse a record whose exported fields are not of the expected type and shape (raises ExportError)."""
    name = _shard_name(rec)

    def bad(field: str, expected: str) -> ExportError:
        return ExportError(f"record {name or '?'}: {field}={rec.get(field)!r} is not {expected}")

    if not _SHARD_NAME.match(name):
        raise ExportError(f"record shard name {name!r} is not a plain file name")
    if rec.get("split") not in SPLITS:
        raise bad("split", f"one of {list(SPLITS)}")
    for field, pat in _ID_FIELDS.items():
        v = rec.get(field)
        if v is None and field in ("scroll", "kind"):
            raise bad(field, "set")
        if v is not None and (not isinstance(v, str) or not pat.match(v)):
            raise bad(field, f"a plain identifier matching {pat.pattern}")
    if rec.get("pitch_um") is not None and not (_is_num(rec["pitch_um"]) and float(rec["pitch_um"]) > 0):
        raise bad("pitch_um", "a positive finite number")
    if not (_int_list(rec.get("shape_zyx"), 3) and all(v > 0 for v in rec["shape_zyx"])):
        raise bad("shape_zyx", "three positive integers")
    origin = rec.get("crop_origin_zyx")
    if origin is not None and not (_int_list(origin, 3) and all(v >= 0 for v in origin)):
        raise bad("crop_origin_zyx", "three non-negative integers")
    for field in ("recto_normal_sign_applied", "volume_det3d"):
        v = rec.get(field)
        if v is not None and (not _is_num(v) or float(v) not in (-1.0, 1.0)):
            raise bad(field, "+1 or -1")
    if rec.get("handedness_det") is not None and not _is_num(rec["handedness_det"]):
        raise bad("handedness_det", "a finite number")
    if rec.get("canonicalized_det1") is not None and not isinstance(rec["canonicalized_det1"], bool):
        raise bad("canonicalized_det1", "true or false")
    rf = rec.get("row_frac")
    if rf is not None and not (
        isinstance(rf, (list, tuple)) and len(rf) == 2 and all(_is_num(x) for x in rf) and 0 <= rf[0] <= rf[1] <= 1
    ):
        raise bad("row_frac", "[lo, hi] with 0 <= lo <= hi <= 1")
    if rec.get("label_shift_yx") is not None and not _int_list(rec["label_shift_yx"], 2):
        raise bad("label_shift_yx", "two integers")
    if not (_is_int(rec.get("bytes")) and int(rec["bytes"]) > 0):
        raise bad("bytes", "a positive integer")
    if not (isinstance(rec.get("sha256"), str) and _SHA256.match(str(rec["sha256"]).lower())):
        raise bad("sha256", "64 hex digits")


def _bank_bool(bank: dict[str, Any], field: str) -> bool | None:
    v = bank.get(field)
    if v is not None and not isinstance(v, bool):
        raise ExportError(f"bank {field}={v!r} is not true, false or absent")
    return v


def _bank_signs(bank: dict[str, Any], field: str, key: re.Pattern[str]) -> dict[str, int]:
    raw = bank.get(field)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ExportError(f"bank {field} is not a mapping")
    out: dict[str, int] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not key.match(k):
            raise ExportError(f"bank {field} key {k!r} is not a plain identifier")
        if not _is_num(v) or float(v) not in (-1.0, 1.0):
            raise ExportError(f"bank {field}[{k}]={v!r} is not +1 or -1")
        out[k] = int(v)
    return out


def bank_header(bank: dict[str, Any]) -> dict[str, Any]:
    """The bank-level fields the export uses, typed: a public manifest never copies a bank value as it stands."""
    schema = bank.get("schema")
    if not isinstance(schema, str) or not _BANK_SCHEMA.match(schema):
        raise ExportError(f"bank schema {schema!r} is not a Stage-1 shard bank schema ({_BANK_SCHEMA.pattern})")
    created = bank.get("created_utc")
    created_iso = None
    if created is not None:
        if not isinstance(created, str) or len(created) > 40:
            raise ExportError(f"bank created_utc={created!r} is not an ISO 8601 timestamp")
        try:
            created_iso = datetime.fromisoformat(created).isoformat()
        except ValueError as exc:
            raise ExportError(f"bank created_utc={created!r} is not an ISO 8601 timestamp") from exc
    teachers = bank.get("teacher_sha256s")
    teachers = [] if teachers is None else teachers
    if not isinstance(teachers, list) or not all(isinstance(t, str) and _SHA256.match(t.lower()) for t in teachers):
        raise ExportError(f"bank teacher_sha256s={teachers!r} is not a list of SHA-256 digests")
    moat = bank.get("safety_moat_voxels")
    if moat is not None and not (_is_int(moat) and moat >= 0):
        raise ExportError(f"bank safety_moat_voxels={moat!r} is not a non-negative integer")
    return {
        "schema": schema,
        "created_utc": created_iso,
        "teacher_sha256s": [t.lower() for t in teachers],
        "all_shards_det1_signed": _bank_bool(bank, "all_shards_det1_signed"),
        "safety_moat_voxels": moat,
        "allow_gp_lower": bool(_bank_bool(bank, "allow_gp_lower")),
        "allow_pherc1447_lower": bool(_bank_bool(bank, "allow_pherc1447_lower")),
        "segment_recto_signs": _bank_signs(bank, "segment_recto_signs", _ID_FIELDS["segment_id"]),
        "scroll_volume_det3d": _bank_signs(bank, "scroll_volume_det3d", _ID_FIELDS["physical_parent"]),
    }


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
    if not records or not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ExportError("bank manifest has no records, or records that are not objects")
    header = bank_header(bank)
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
    allow_gp_lower = header["allow_gp_lower"]
    allow_pherc1447_lower = header["allow_pherc1447_lower"]
    registry = _segment_registry()
    sources = _volume_sources()
    recto_signs = header["segment_recto_signs"]
    det3d = header["scroll_volume_det3d"]

    for rec in records:
        validate_record(rec)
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
        if origin is None:
            frame = (sources.get((parent, vid)) or {}).get("frame", "unknown")
            entry["rebuild_note"] = (
                f"No native L0 crop origin: this shard was cut in the volume's {frame} frame. Rebuild it from the "
                "volume's listed sources with vesuvius_lab.ink3d_arm_s_data (FRAG1_SPEC) in the vesuvius-lab repository."
            )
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
        if seg_id:
            spec_seg = registry.get(str(seg_id))
            if spec_seg is None:
                raise ExportError(f"segment {seg_id!r} is not in the public segment registry")
            seg_parent = firewall.resolve_physical_parent(spec_seg.scroll)
            if seg_parent != parent or str(spec_seg.volume_id) != vid:
                raise ExportError(
                    f"record {entry['shard']}: segment {seg_id!r} belongs to {seg_parent} volume {spec_seg.volume_id}, "
                    f"not to the record's {parent} volume {vid}"
                )
        if seg_id and seg_id not in segments:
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
            "schema": header["schema"],
            "manifest_sha256": bank_manifest_sha256,
            "created_utc": header["created_utc"],
            "n_shards": len(out_records),
            "all_shards_det1_signed": header["all_shards_det1_signed"],
            "teacher_sha256s": header["teacher_sha256s"],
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
            "safety_moat_voxels": int(fw.SAFETY_MOAT_VOXELS),
            "bank_declared_safety_moat_voxels": header["safety_moat_voxels"],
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
            "no_origin_records": "Records without crop_origin_zyx_L0 carry their own rebuild_note.",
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
