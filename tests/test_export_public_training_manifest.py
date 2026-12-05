"""scripts/export_public_training_manifest.py: pointer-only, deterministic, firewall-proven, leak-scanned."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from vesuvius_lab import ink3d_firewall as fw

REPO = Path(__file__).resolve().parents[1]


def _load_exporter():
    spec = importlib.util.spec_from_file_location(
        "export_public_training_manifest", REPO / "scripts" / "export_public_training_manifest.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


ex = _load_exporter()


@pytest.fixture(scope="module")
def firewall() -> fw.HoldoutFirewall:
    return fw.HoldoutFirewall()


def _rec(**kw) -> dict:
    base = {
        "bytes": 1000,
        "shape_zyx": [256, 256, 256],
        "shard_format": "compact_u8_v1",
        "handedness_det": 1.0,
        "canonicalized_det1": True,
        "recto_normal_sign_applied": 1,
        "volume_det3d": 1,
    }
    base.update(kw)
    base.setdefault("path", f"/content/arm_s_bank/{base['rel_shard']}")
    return base


def _bank(firewall: fw.HoldoutFirewall) -> dict:
    return {
        "schema": "ka3d_arm_s_shard_bank_v2_1_det1",
        "holdout_manifest_sha256": firewall.manifest_sha256,
        "safety_moat_voxels": 32,
        "allow_gp_lower": True,
        "allow_pherc1447_lower": False,
        "teacher_sha256s": [],
        "created_utc": "2026-12-05T05:19:03+00:00",
        "all_shards_det1_signed": True,
        "segment_recto_signs": {"PHercParis4-20231012184424": -1, "PHerc0139-w040": 1, "PHerc0814-20260226000000-val": 1},
        "scroll_volume_det3d": {"PHercParis4": 1, "PHerc0139": 1, "PHerc0814": 1, "PHerc0257": 1, "PHercParis2Fr47": 1},
        "records": [
            _rec(
                split="train", kind="ink", scroll="PHercParis4", physical_parent="PHercParis4",
                segment_id="PHercParis4-20231012184424", volume_id="20230205180739", pitch_um=7.91,
                crop_origin_zyx=[5000, 3000, 2000], rel_shard="shards/donor_train_0001.npz", sha256="a" * 64,
                recto_normal_sign_applied=-1, row_frac=[0.0, 1.0], label_shift_yx=[0, 0],
            ),
            _rec(
                split="eval", kind="ink", scroll="PHerc0139", physical_parent="PHerc0139",
                segment_id="PHerc0139-w040", volume_id="20250728140407", pitch_um=9.362,
                crop_origin_zyx=[5784, 4258, 2394], shape_zyx=[192, 192, 192],
                rel_shard="shards/donor_eval_0148.npz", sha256="b" * 64,
                mesh_dir="eval/PHerc0139-w040/mesh", ink_2d_path="eval/PHerc0139-w040/ink_2d.npy",
            ),
            _rec(
                split="val_same_scroll", kind="blank", scroll="PHerc0814", physical_parent="PHerc0814",
                segment_id="PHerc0814-20260226000000-val", volume_id="20250804134230", pitch_um=9.362,
                crop_origin_zyx=[3000, 3528, 1737], rel_shard="shards/donor_val_0003.npz", sha256="c" * 64,
            ),
            _rec(
                split="train", kind="window_scale_blank", scroll="PHerc0257", physical_parent="PHerc0257",
                hf_row_path=None, volume_id="20250821151750", source_mesh="ca03", pitch_um=9.362,
                crop_origin_zyx=[10892, 4766, 4280], rel_shard="shards/blank_PHerc0257_000.npz", sha256="d" * 64,
            ),
            _rec(
                split="train", kind="frag1_degraded_ir", scroll="PHercParis2Fr47", physical_parent="PHercParis2Fr47",
                volume_id="20230205142449", pitch_um=9.362, shape_zyx=[160, 160, 160],
                rel_shard="shards/frag1_ir_b000.npz", sha256="e" * 64,
            ),
        ],
    }


def _write(tmp_path: Path, bank: dict, name: str = "arm_s_bank_manifest.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(bank, indent=2), encoding="utf-8")
    return p


def test_export_writes_a_pointer_only_firewall_proven_manifest(tmp_path: Path, firewall: fw.HoldoutFirewall) -> None:
    src = _write(tmp_path, _bank(firewall))
    out = tmp_path / "pub"
    summary = ex.export(src, out, firewall=firewall)
    js = (out / ex.JSON_NAME).read_text(encoding="utf-8")
    md = (out / ex.MD_NAME).read_text(encoding="utf-8")
    assert summary["records"] == 5 and summary["volumes"] == 5 and summary["segments"] == 3
    for text in (js, md):
        assert "/content/" not in text and "PRIVATE_INTERNAL" not in text and "ink_2d.npy" not in text
        assert ex.leak_scan(text) == []
    man = json.loads(js)
    assert man["schema"] == ex.SCHEMA and man["contains_ct_bytes"] is False
    proof = man["firewall_proof"]
    assert proof["records_checked"] == 5 and proof["reserved_third_overlap_slices"] == 0
    assert proof["holdout_manifest_sha256"] == firewall.manifest_sha256
    assert proof["eval_parents"] == ["PHerc0139"]
    gp = firewall.gp_volumes["PHerc0257"]
    expect_margin = gp.z_holdout_min - 32 - (10892 + 256)
    assert proof["gp_records"] == 1 and proof["min_moat_margin_slices"] == expect_margin
    by_shard = {r["shard"]: r for r in man["records"]}
    paris = by_shard["donor_train_0001.npz"]
    assert paris["crop_origin_zyx_L0"] == [5000, 3000, 2000] and paris["recto_normal_sign_applied"] == -1
    assert paris["educelab_dls_2023_pointer_only"] is True and paris["shard_sha256"] == "a" * 64
    assert by_shard["frag1_ir_b000.npz"]["crop_origin_zyx_L0"] is None
    assert by_shard["frag1_ir_b000.npz"]["educelab_dls_2023_pointer_only"] is True
    assert by_shard["donor_eval_0148.npz"]["firewall"]["rule"] == "outside_reserved_top_third"
    assert by_shard["blank_PHerc0257_000.npz"]["firewall"]["gp_volume"] is True
    vols = {v["physical_parent"]: v for v in man["volumes"]}
    assert vols["PHerc0257"]["z_holdout_min"] == gp.z_holdout_min
    assert vols["PHercParis4"]["ome_zarr_l0_https"].startswith("https://")
    assert vols["PHerc0139"]["terms"].startswith("See ") and "EduceLab" in vols["PHercParis4"]["terms"]
    assert all(v["educelab_dls_2023_pointer_only"] == (k in ex.EDUCELAB_DLS_2023_PARENTS) for k, v in vols.items())
    segs = {s["segment_id"]: s for s in man["segments"]}
    assert segs["PHercParis4-20231012184424"]["recto_normal_sign"] == -1
    assert segs["PHerc0139-w040"]["ink_labels_https"].startswith("https://")
    assert "| donor_train_0001.npz | train | ink | PHercParis4 |" in md


def test_export_is_deterministic(tmp_path: Path, firewall: fw.HoldoutFirewall) -> None:
    bank = _bank(firewall)
    a = ex.export(_write(tmp_path, bank, "a.json"), tmp_path / "a", firewall=firewall)
    bank_rev = copy.deepcopy(bank)
    bank_rev["records"].reverse()
    b = ex.export(_write(tmp_path, bank, "b.json"), tmp_path / "b", firewall=firewall)
    assert a["json_sha256"] == b["json_sha256"] and a["markdown_sha256"] == b["markdown_sha256"]
    # record order in the bank does not change the record list (only the bank manifest hash differs)
    c = ex.export(_write(tmp_path, bank_rev, "c.json"), tmp_path / "c", firewall=firewall)
    ra = json.loads((tmp_path / "a" / ex.JSON_NAME).read_text())["records"]
    rc = json.loads((tmp_path / "c" / ex.JSON_NAME).read_text())["records"]
    assert ra == rc and c["records"] == 5


def _refused(tmp_path: Path, bank: dict, firewall: fw.HoldoutFirewall, match: str) -> None:
    out = tmp_path / "refused"
    with pytest.raises((ex.ExportError, fw.HoldoutViolationError), match=match):
        ex.export(_write(tmp_path, bank, "bad.json"), out, firewall=firewall)
    assert not (out / ex.JSON_NAME).exists() and not (out / ex.MD_NAME).exists()


def test_export_refuses_reserved_third_and_sealed_or_excluded_records(
    tmp_path: Path, firewall: fw.HoldoutFirewall
) -> None:
    zmin = firewall.gp_volumes["PHerc0257"].z_holdout_min
    bank = _bank(firewall)
    bank["records"][3]["crop_origin_zyx"] = [zmin - 200, 4766, 4280]  # ends 56 slices above the moat line
    _refused(tmp_path, bank, firewall, "TOP-THIRD")

    bank = _bank(firewall)
    bank["records"][1]["crop_origin_zyx"] = [zmin, 0, 0]
    bank["records"][1]["scroll"] = bank["records"][1]["physical_parent"] = "PHerc0257"
    bank["records"][1]["volume_id"] = "20250821151750"
    _refused(tmp_path, bank, firewall, "TOP-THIRD")

    for sid in ("PHerc0841", "PHerc0306B", "PHerc0846B"):
        bank = _bank(firewall)
        bank["records"][0].update(scroll=sid, physical_parent=sid, volume_id=None)
        _refused(tmp_path, bank, firewall, "SEALED|EXCLUSION|reserved|VIOLATION")

    bank = _bank(firewall)
    bank["records"][0].update(scroll="PHerc0139", physical_parent="PHerc0139", volume_id="20250728140407")
    _refused(tmp_path, bank, firewall, "SPLIT LEAK")


def test_export_refuses_leaks_unknown_sources_overwrites_and_other_holdout_manifests(
    tmp_path: Path, firewall: fw.HoldoutFirewall
) -> None:
    bank = _bank(firewall)
    bank["records"][3]["source_mesh"] = "D:\\vesuvius_data\\meshes\\ca03"
    _refused(tmp_path, bank, firewall, "plain identifier")
    bank = _bank(firewall)
    bank["records"][0]["kind"] = "ink PRIVATE_INTERNAL"
    _refused(tmp_path, bank, firewall, "plain identifier")
    # bank-level fields are typed before anything is exported: free text and objects never reach the manifest
    for field, value in (
        ("schema", "ka3d_bank built in /content/arm_s_bank"),
        ("schema", "built by someone@example.org"),
        ("schema", None),
        ("created_utc", "2026-12-05 from /tmp/bank"),
        ("created_utc", 20261205),
        ("teacher_sha256s", ["data:text/plain;base64,AAAA"]),
        ("teacher_sha256s", "a" * 64),
        ("safety_moat_voxels", {"note": "unreleased run notes", "ct": [1, 2, 3, 4]}),
        ("safety_moat_voxels", True),
        ("safety_moat_voxels", -1),
        ("all_shards_det1_signed", "yes"),
        ("allow_gp_lower", "false"),
        ("allow_pherc1447_lower", 1),
        ("segment_recto_signs", {"PHercParis4-20231012184424": 0}),
        ("segment_recto_signs", {"see /content/notes": 1}),
        ("scroll_volume_det3d", ["PHercParis4"]),
        ("scroll_volume_det3d", {"PHercParis4": "+1"}),
    ):
        bank = _bank(firewall)
        bank[field] = value
        _refused(tmp_path, bank, firewall, f"bank {field}")
    bank = _bank(firewall)
    bank["records"] = [bank["records"][0], "shards/donor_train_0002.npz"]
    _refused(tmp_path, bank, firewall, "not objects")
    bank = _bank(firewall)
    bank["records"][0]["segment_id"] = "PHercParis4-unlisted"
    _refused(tmp_path, bank, firewall, "not in the public segment registry")
    bank = _bank(firewall)
    bank["holdout_manifest_sha256"] = "0" * 64
    _refused(tmp_path, bank, firewall, "holdout manifest")

    out = tmp_path / "once"
    src = _write(tmp_path, _bank(firewall), "ok.json")
    ex.export(src, out, firewall=firewall)
    with pytest.raises(ex.ExportError, match="overwrite"):
        ex.export(src, out, firewall=firewall)
    assert ex.leak_scan("see https://scrollprize.org/data") == []
    assert ex.leak_scan("/home/someone/x") == ["home path"]
    assert ex.leak_scan("a@b.org") == ["email address"]
    assert ex.leak_scan("built in /content/arm_s_bank") == ["colab vm path"]
    assert ex.leak_scan("from /tmp/bank") == ["temp path"]
    assert ex.leak_scan("data:text/plain;base64,AAAA") == ["data uri"]


def test_export_types_and_normalises_the_bank_header(tmp_path: Path, firewall: fw.HoldoutFirewall) -> None:
    bank = _bank(firewall)
    bank["created_utc"] = "2026-12-05T05:19:03Z"
    bank["teacher_sha256s"] = ["AB" * 32]
    bank["segment_recto_signs"]["PHerc0139-w040"] = 1.0
    del bank["all_shards_det1_signed"], bank["safety_moat_voxels"]
    ex.export(_write(tmp_path, bank), tmp_path / "hdr", firewall=firewall)
    man = json.loads((tmp_path / "hdr" / ex.JSON_NAME).read_text(encoding="utf-8"))
    src = man["source_bank"]
    assert src["schema"] == "ka3d_arm_s_shard_bank_v2_1_det1" and src["created_utc"] == "2026-12-05T05:19:03+00:00"
    assert src["teacher_sha256s"] == ["ab" * 32] and src["all_shards_det1_signed"] is None
    assert man["firewall_proof"]["bank_declared_safety_moat_voxels"] is None
    segs = {s["segment_id"]: s for s in man["segments"]}
    assert segs["PHerc0139-w040"]["recto_normal_sign"] == 1 and isinstance(segs["PHerc0139-w040"]["recto_normal_sign"], int)


@pytest.mark.parametrize(
    ("index", "field", "value", "match"),
    [
        (0, "split", "test", "split"),
        (0, "split", None, "split"),
        (0, "volume_id", "../20230205180739", "plain identifier"),
        (0, "segment_id", "PHercParis4/20231012184424", "plain identifier"),
        (0, "scroll", "PHercParis4 ", "plain identifier"),
        (0, "pitch_um", float("nan"), "pitch_um"),
        (0, "pitch_um", "7.91", "pitch_um"),
        (0, "shape_zyx", [256, 256], "shape_zyx"),
        (0, "shape_zyx", [256, 256, 0], "shape_zyx"),
        (0, "crop_origin_zyx", [5000, -1, 2000], "crop_origin_zyx"),
        (0, "crop_origin_zyx", [5000.5, 3000, 2000], "crop_origin_zyx"),
        (0, "recto_normal_sign_applied", 0, "recto_normal_sign_applied"),
        (0, "canonicalized_det1", "yes", "canonicalized_det1"),
        (0, "row_frac", [0.6, 0.2], "row_frac"),
        (0, "label_shift_yx", [0, 0.5], "label_shift_yx"),
        (0, "bytes", -1, "bytes"),
        (0, "bytes", True, "bytes"),
        (0, "sha256", "a" * 63, "sha256"),
        (0, "rel_shard", "shards/bad name.npz", "shard name"),
    ],
)
def test_export_refuses_mistyped_record_fields(
    tmp_path: Path, firewall: fw.HoldoutFirewall, index: int, field: str, value, match: str
) -> None:
    bank = _bank(firewall)
    bank["records"][index][field] = value
    _refused(tmp_path, bank, firewall, match)


def test_export_binds_segments_to_their_volume_and_reports_the_moat_it_used(
    tmp_path: Path, firewall: fw.HoldoutFirewall
) -> None:
    bank = _bank(firewall)
    bank["records"][1]["segment_id"] = "PHercParis4-20231012184424"  # a PHercParis4 segment on a PHerc0139 record
    _refused(tmp_path, bank, firewall, "belongs to PHercParis4")
    bank = _bank(firewall)
    bank["records"][0]["volume_id"] = "20230205142449"  # the Frag1 volume id on a PHercParis4 record
    _refused(tmp_path, bank, firewall, "VIOLATION|belongs to|no public source|disagree|parent")

    bank = _bank(firewall)
    bank["safety_moat_voxels"] = 8  # what the bank says it used is reported, never trusted
    ex.export(_write(tmp_path, bank), tmp_path / "moat", firewall=firewall)
    man = json.loads((tmp_path / "moat" / ex.JSON_NAME).read_text(encoding="utf-8"))
    proof = man["firewall_proof"]
    assert proof["safety_moat_voxels"] == fw.SAFETY_MOAT_VOXELS and proof["bank_declared_safety_moat_voxels"] == 8
    frag = next(r for r in man["records"] if r["crop_origin_zyx_L0"] is None)
    assert "No native L0 crop origin" in frag["rebuild_note"] and "FRAG1_SPEC" in frag["rebuild_note"]
    assert all("rebuild_note" not in r for r in man["records"] if r["crop_origin_zyx_L0"] is not None)


def test_cli_exit_codes(tmp_path: Path, firewall: fw.HoldoutFirewall, capsys: pytest.CaptureFixture[str]) -> None:
    src = _write(tmp_path, _bank(firewall))
    assert ex.main(["--bank-manifest", str(src), "--out-dir", str(tmp_path / "cli")]) == 0
    assert json.loads(capsys.readouterr().out)["records"] == 5
    bank = _bank(firewall)
    bank["records"][0]["kind"] = "PRIVATE_INTERNAL"
    bad = _write(tmp_path, bank, "bad_cli.json")
    assert ex.main(["--bank-manifest", str(bad), "--out-dir", str(tmp_path / "cli_bad")]) == 2
    assert "EXPORT_REFUSED" in capsys.readouterr().err
