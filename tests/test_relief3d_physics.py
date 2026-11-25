"""CPU unit tests for Relief3D physics, Ed25519 admission guards, off-mask PSF invariance, and audits."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from scipy import ndimage

from vesuvius_lab import relief3d_model
from vesuvius_lab import relief3d_physics as rp
from vesuvius_lab import relief3d_transfer as rt

# All 29 signed Stage A w040 <= 60 native voxel exclusions from Astra's signed CLEAN_TRAIN_CORPUS_v1.json
# (sha256 c155823c93c9a010a805ce1ad5c15a8dcc53ed574e647af42e69c288636703f3):
# AWS (10), Reader v2 (9), official HF ink_9um (10).
SIGNED_29_W040_EXCLUSIONS: tuple[tuple[str, str, str, str, str, float], ...] = (
    # (source, sample, segment, mesh, volume, w040_sampled_min_vox)
    ("aws", "PHerc0139", "20260302000000", "20260302000000-w039_2026030210", "20260102150214", 1.33),
    ("aws", "PHerc0139", "20260302000000", "20260302000000-w039_2026030210", "20250728140407", 1.33),
    ("aws", "PHerc0139", "20260115000000", "20260115000000-w044_2026011522", "20250728140407", 10.98),
    ("aws", "PHerc0139", "20260115000000", "20260115000000-w044_2026011522", "20260102150214", 10.98),
    ("aws", "PHerc0139", "20260126000000", "20260126000000-w045_2026012619", "20260102150214", 26.70),
    ("aws", "PHerc0139", "20260317000000", "20260317000000-w035_2026031718", "20260102150214", 23.06),
    ("aws", "PHerc0139", "20260317000000", "20260317000000-w035_2026031718", "20250728140407", 23.06),
    ("aws", "PHerc0139", "20260108000000", "20260108000000-w041_2026010816", "20260102150214", 0.49),
    ("aws", "PHerc0139", "20260108000000", "20260108000000-w041_2026010816", "20250728140407", 0.49),
    ("aws", "PHerc0139", "20260112000000", "20260112000000-w043_2026011217", "20260102150214", 3.81),
    ("reader_v2", "PHerc0139", "20260112000000", "20260112000000-w043_2026011217", "20250728140407", 3.81),
    ("reader_v2", "PHerc0139", "20260126000000", "20260126000000-w045_2026012619", "20250728140407", 26.70),
    ("reader_v2", "PHerc0139", "20260130000000", "20260130000000-w031_2026013019", "20250728140407", 51.12),
    ("reader_v2", "PHerc0139", "20260203000000", "20260203000000-w032_2026020303", "20250728140407", 43.81),
    ("reader_v2", "PHerc0139", "20260206000000", "20260206000000-w042_2026020613", "20250728140407", 2.51),
    ("reader_v2", "PHerc0139", "20260219000000", "20260219000000-w033_2026021913", "20250728140407", 32.52),
    ("reader_v2", "PHerc0139", "20260219000001", "20260219000001-w048_2026021912", "20250728140407", 27.49),
    ("reader_v2", "PHerc0139", "20260227000000", "20260227000000-w052_2026022705", "20250728140407", 53.65),
    ("reader_v2", "PHerc0139", "20260302000001", "20260302000001-w050_2026030220", "20250728140407", 39.43),
    ("official_hf_9um", "PHerc0139", "20260115000000", "20260115000000-w044_2026011522", "20260102150214", 10.98),
    ("official_hf_9um", "PHerc0139", "20260126000000", "20260126000000-w045_2026012619", "20260102150214", 26.70),
    ("official_hf_9um", "PHerc0139", "20260317000000", "20260317000000-w035_2026031718", "20260102150214", 23.06),
    ("official_hf_9um", "PHerc0139", "20260302000000", "20260302000000-w039_2026030210", "20260102150214", 1.33),
    ("official_hf_9um", "PHerc0139", "20260108000000", "20260108000000-w041_2026010816", "20260102150214", 0.49),
    ("official_hf_9um", "PHerc0139", "20260112000000", "20260112000000-w043_2026011217", "20260102150214", 3.81),
    ("official_hf_9um", "PHerc0139", "20260317000000", "20260317000000-w035_2026031718", "20250728140407", 23.06),
    ("official_hf_9um", "PHerc0139", "20260302000000", "20260302000000-w039_2026030210", "20250728140407", 1.33),
    ("official_hf_9um", "PHerc0139", "20260108000000", "20260108000000-w041_2026010816", "20250728140407", 0.49),
    ("official_hf_9um", "PHerc0139", "20260115000000", "20260115000000-w044_2026011522", "20250728140407", 10.98),
)


def _import_runner() -> Any:
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import colab_train_relief3d as ctr

    return ctr


def _write_signed_test_bundle(
    directory: Path,
    payload: dict[str, Any],
    *,
    filename: str = "CLEAN_TRAIN_CORPUS_v1.json",
) -> dict[str, Any]:
    """Generate a fresh Ed25519 keypair and signed ledger + SHA256SUMS bundle in tmp_path."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    pub_pem = pub.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    pub_der = pub.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    spki_sha = hashlib.sha256(pub_der).hexdigest()

    (directory / "AUDIT_PUBLIC_KEY.pem").write_bytes(pub_pem)
    ledger_path = directory / filename
    ledger_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    ledger_path.write_bytes(ledger_bytes)
    ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()
    (directory / f"{filename}.sig").write_bytes(priv.sign(ledger_bytes))

    sums_text = f"{ledger_sha}  {filename}\n"
    sums_bytes = sums_text.encode("utf-8")
    sums_path = directory / "SHA256SUMS"
    sums_path.write_bytes(sums_bytes)
    sums_sha = hashlib.sha256(sums_bytes).hexdigest()
    (directory / "SHA256SUMS.sig").write_bytes(priv.sign(sums_bytes))

    return {
        "priv": priv,
        "pub_pem": pub_pem,
        "spki_sha": spki_sha,
        "ledger_path": ledger_path,
        "ledger_sha": ledger_sha,
        "sums_sha": sums_sha,
    }


def test_training_guard_refuses_all_protected_stage_a_dev_and_all_29_w040_exclusions() -> None:
    assert len(SIGNED_29_W040_EXCLUSIONS) == 29

    for blocked in (
        "PHerc1447",
        "PHerc. 1447",
        "PHerc0841",
        "PHerc0343",
        "PHerc0343P",
        "PHerc0211",
        "PHerc0306B",
        "PHerc0846A",
        "PHerc0846B",
        "PHerc0813",
        "PHerc1203",
        "PHerc0009B",
        "PHerc0814",
    ):
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_scroll_allowed_for_training(blocked, stage="A")

    # PHerc0139 without an explicit segment is denied in Stage A
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_scroll_allowed_for_training("PHerc0139", stage="A")

    # w040 itself + EVERY ONE of the 29 signed w040 <= 60 vox exclusion rows (by mesh AND by segment ID) MUST fail!
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_scroll_allowed_for_training("PHerc0139", stage="A", segment="20250831000000-w040_2025083102")
    for _src, sample, seg_id, mesh_id, _vol, dist_vox in SIGNED_29_W040_EXCLUSIONS:
        assert dist_vox <= 60.0
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_scroll_allowed_for_training(sample, stage="A", segment=mesh_id)
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_scroll_allowed_for_training(sample, stage="A", segment=seg_id)

    # Known HF aliases for w045 (26.70 vox) and w031 (51.12 vox) MUST also fail
    for alias in ("w029_202601261946", "pherc0139-w029", "w030_202601301912"):
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_scroll_allowed_for_training("PHerc0139", stage="A", segment=alias)

    # w041 (0.49 vox from w040!) MUST be refused — regression for prior bug allowing 20260108000000
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_scroll_allowed_for_training("PHerc0139", stage="A", segment="20260108000000")

    # Distant PHerc0139 segment (> 60 vox at sampled nodes) and other non-protected scrolls pass deny-layer only
    # (real training STILL requires positive signed-ledger admission via assert_asset_admitted!)
    rp.assert_scroll_allowed_for_training("PHerc0139", stage="A", segment="20250108000000-w025_2025010863")
    rp.assert_scroll_allowed_for_training("PHerc0500P2", stage="A")
    rp.assert_scroll_allowed_for_training("PHerc1667", stage="A")
    rp.assert_scroll_allowed_for_training("PHercParis4", stage="A")

    # Stage B permits former dev scrolls (0009B, 0814) at deny-layer, while permanently blocking 0841, 1447, 0343P, prizes
    rp.assert_scroll_allowed_for_training("PHerc0009B", stage="B")
    rp.assert_scroll_allowed_for_training("PHerc0814", stage="B")
    for still_blocked in ("PHerc1447", "PHerc0841", "PHerc0343P", "PHerc0813", "PHerc1203"):
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_scroll_allowed_for_training(still_blocked, stage="B")


def test_signed_ed25519_verification_strict_bools_and_positive_asset_admission(tmp_path: Path) -> None:
    ctr = _import_runner()

    # 1. Strict boolean handling: string "false", "true", ints 0/1, None MUST ALL be rejected!
    for bad_bool in ("false", "true", 1, 0, None, []):
        bad_dir = tmp_path / f"bad_bool_{type(bad_bool).__name__}_{bad_bool}"
        bad_dir.mkdir()
        bundle = _write_signed_test_bundle(
            bad_dir,
            {
                "training_enabled": bad_bool,
                "verdict": "HOLD",
                "admitted_training_assets": [],
            },
        )
        with pytest.raises(rp.TrainingGuardError, match="exact JSON boolean"):
            rp.verify_signed_corpus_ledger(
                bundle["ledger_path"],
                expected_key_spki_sha256=bundle["spki_sha"],
                expected_ledger_sha256=bundle["ledger_sha"],
                expected_release_sums_sha256=bundle["sums_sha"],
                public_key_pem=bundle["pub_pem"],
            )

    # 2. Signed hold ledger (training_enabled=False) refuses BOTH registered AND exploratory_ablation!
    hold_dir = tmp_path / "hold_bundle"
    hold_dir.mkdir()
    hold_b = _write_signed_test_bundle(
        hold_dir,
        {
            "training_enabled": False,
            "verdict": "HOLD_NO_REGISTERED_TRAINING_OR_FREEZE",
            "admitted_training_assets": [],
            "clean_release_blockers": ["lineage"],
        },
    )
    for mode in ("registered", "exploratory_ablation"):
        with pytest.raises(rp.TrainingGuardError, match="REFUSED"):
            ctr.check_corpus_ledger_gate(
                hold_b["ledger_path"],
                mode=mode,
                stage="A",
                requested_assets=[{"scroll": "PHerc1667", "asset_id": "20240304141531-w013_20240304141531_flatboi"}],
                expected_key_spki_sha256=hold_b["spki_sha"],
                expected_ledger_sha256=hold_b["ledger_sha"],
                expected_release_sums_sha256=hold_b["sums_sha"],
                public_key_pem=hold_b["pub_pem"],
            )

    # 3. Signed release ledger admitting ONE exact Stage A asset and ONE Stage B-only asset
    admit_dir = tmp_path / "admit_bundle"
    admit_dir.mkdir()
    admit_b = _write_signed_test_bundle(
        admit_dir,
        {
            "training_enabled": True,
            "verdict": "TEST_ADMITTED_RELEASE",
            "admitted_training_assets": [
                {
                    "sample": "PHerc1667",
                    "asset_id": "20240304141531-w013_20240304141531_flatboi",
                    "mesh": "20240304141531-w013_20240304141531_flatboi",
                    "volume": "20251217075048",
                    "stages": ["A", "B"],
                    "admitted": True,
                },
                {
                    "sample": "PHerc0009B",
                    "asset_id": "20250919055754487_inp_hr",
                    "mesh": "20250919055754487_inp_hr",
                    "volume": "20250910000000",
                    "stages": ["B"],
                    "admitted": True,
                },
                # Even if a buggy ledger tries to list a w040 <= 60 vox exclusion, deny rules STILL block Stage A!
                {
                    "sample": "PHerc0139",
                    "asset_id": "20260108000000-w041_2026010816",
                    "mesh": "20260108000000-w041_2026010816",
                    "volume": "20260102150214",
                    "stages": ["A"],
                    "admitted": True,
                },
            ],
        },
    )
    verified = rp.verify_signed_corpus_ledger(
        admit_b["ledger_path"],
        expected_key_spki_sha256=admit_b["spki_sha"],
        expected_ledger_sha256=admit_b["ledger_sha"],
        expected_release_sums_sha256=admit_b["sums_sha"],
        public_key_pem=admit_b["pub_pem"],
    )

    # Exact Stage A admission passes for both registered and exploratory_ablation
    for mode in ("registered", "exploratory_ablation"):
        gate = ctr.check_corpus_ledger_gate(
            admit_b["ledger_path"],
            mode=mode,
            stage="A",
            requested_assets=[
                {
                    "scroll": "PHerc1667",
                    "asset_id": "20240304141531-w013_20240304141531_flatboi",
                    "segment": "20240304141531-w013_20240304141531_flatboi",
                    "volume": "20251217075048",
                }
            ],
            expected_key_spki_sha256=admit_b["spki_sha"],
            expected_ledger_sha256=admit_b["ledger_sha"],
            expected_release_sums_sha256=admit_b["sums_sha"],
            public_key_pem=admit_b["pub_pem"],
        )
        assert gate["admitted_count"] == 1
        assert gate["training_enabled"] is True

    # Unadmitted asset, wrong volume, wrong stage, missing assets, and ALL 29 w040 exclusions MUST FAIL
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_asset_admitted(
            verified,
            scroll="PHerc1667",
            stage="A",
            asset_id="20240304144031-w018_20240304144031_flatboi",
        )
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_asset_admitted(
            verified,
            scroll="PHerc1667",
            stage="A",
            asset_id="20240304141531-w013_20240304141531_flatboi",
            volume="99999999999999",
        )
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_asset_admitted(
            verified,
            scroll="PHerc0009B",
            stage="A",
            asset_id="20250919055754487_inp_hr",
        )
    # Missing volume on a volume-scoped mesh entry MUST fail (closes dual-volume mesh ambiguity)
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_asset_admitted(
            verified,
            scroll="PHerc1667",
            stage="A",
            asset_id="20240304141531-w013_20240304141531_flatboi",
        )
    # Stage B admits the Stage-B-only asset
    rp.assert_asset_admitted(
        verified,
        scroll="PHerc0009B",
        stage="B",
        asset_id="20250919055754487_inp_hr",
        volume="20250910000000",
    )
    # All 29 w040 exclusions fail even against an enabled ledger!
    for _src, sample, _seg_id, mesh_id, vol, _dist in SIGNED_29_W040_EXCLUSIONS:
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_asset_admitted(verified, scroll=sample, stage="A", asset_id=mesh_id, segment=mesh_id, volume=vol)

    # 4. Tampering, wrong key, wrong pinned digest, or wrong SHA256SUMS MUST ALL FAIL
    # Default pinned key rejects test-signed bundle (catches sibling key mismatch first)
    with pytest.raises(rp.TrainingGuardError, match="does not match independently pinned Ed25519 key"):
        rp.verify_signed_corpus_ledger(admit_b["ledger_path"])
    # Wrong expected SPKI digest fails explicitly
    with pytest.raises(rp.TrainingGuardError, match="SPKI SHA-256 mismatch"):
        rp.verify_signed_corpus_ledger(
            admit_b["ledger_path"],
            expected_key_spki_sha256="a" * 64,
            expected_ledger_sha256=admit_b["ledger_sha"],
            expected_release_sums_sha256=admit_b["sums_sha"],
            public_key_pem=admit_b["pub_pem"],
        )
    # Wrong ledger digest fails
    with pytest.raises(rp.TrainingGuardError, match="Ledger SHA-256 mismatch"):
        rp.verify_signed_corpus_ledger(
            admit_b["ledger_path"],
            expected_key_spki_sha256=admit_b["spki_sha"],
            expected_ledger_sha256="0" * 64,
            expected_release_sums_sha256=admit_b["sums_sha"],
            public_key_pem=admit_b["pub_pem"],
        )
    # Tampered signature fails even with matching digests
    sig_file = Path(f"{admit_b['ledger_path']}.sig")
    orig_sig = sig_file.read_bytes()
    sig_file.write_bytes(bytes([orig_sig[0] ^ 0xFF]) + orig_sig[1:])
    with pytest.raises(rp.TrainingGuardError, match="Invalid Ed25519 signature"):
        rp.verify_signed_corpus_ledger(
            admit_b["ledger_path"],
            expected_key_spki_sha256=admit_b["spki_sha"],
            expected_ledger_sha256=admit_b["ledger_sha"],
            expected_release_sums_sha256=admit_b["sums_sha"],
            public_key_pem=admit_b["pub_pem"],
        )
    sig_file.write_bytes(orig_sig)
    # Tampered SHA256SUMS fails
    with pytest.raises(rp.TrainingGuardError, match="SHA256SUMS digest mismatch"):
        rp.verify_signed_corpus_ledger(
            admit_b["ledger_path"],
            expected_key_spki_sha256=admit_b["spki_sha"],
            expected_ledger_sha256=admit_b["ledger_sha"],
            expected_release_sums_sha256="f" * 64,
            public_key_pem=admit_b["pub_pem"],
        )


def test_signed_positive_admission_rejects_contradictory_volume_even_on_exact_uri(tmp_path: Path) -> None:
    """Regression: exact label_uri match MUST NOT override an explicitly contradictory non-empty CT volume."""
    ctr = _import_runner()
    label_uri = (
        "s3://vesuvius-challenge-open-data/PHerc1667/segments/"
        "20240304141531-w013_20240304141531_flatboi/ink-labels/2.399um-volume-20251217075048/20260918/"
    )
    mesh_id = "20240304141531-w013_20240304141531_flatboi"
    good_vol = "20251217075048"
    bad_vol = "20260323082859"

    bundle = _write_signed_test_bundle(
        tmp_path,
        {
            "training_enabled": True,
            "verdict": "TEST_POSITIVE_URI_VOLUME_BINDING",
            "admitted_training_assets": [
                {
                    "sample": "PHerc1667",
                    "asset_id": mesh_id,
                    "mesh": mesh_id,
                    "label_uri": label_uri,
                    "volume": good_vol,
                    "stages": ["A"],
                    "admitted": True,
                },
                {
                    "sample": "PHerc0500P2",
                    "asset_id": "20250825181859--1",
                    "mesh": "20250825181859--1",
                    "stages": ["A"],
                    "admitted": True,
                },
            ],
        },
    )
    verified = rp.verify_signed_corpus_ledger(
        bundle["ledger_path"],
        expected_key_spki_sha256=bundle["spki_sha"],
        expected_ledger_sha256=bundle["ledger_sha"],
        expected_release_sums_sha256=bundle["sums_sha"],
        public_key_pem=bundle["pub_pem"],
    )

    # Exact URI with matching volume (or omitted volume) passes
    rp.assert_asset_admitted(verified, scroll="PHerc1667", stage="A", asset_id=label_uri, volume=good_vol)
    rp.assert_asset_admitted(verified, scroll="PHerc1667", stage="A", asset_id=label_uri, volume=None)

    # Exact URI with contradictory non-empty volume MUST fail across direct admission, CLI gate, and PSF helper!
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_asset_admitted(verified, scroll="PHerc1667", stage="A", asset_id=label_uri, volume=bad_vol)
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_asset_admitted(verified, scroll="PHerc1667", stage="A", asset_id=label_uri, volume="   ")
    # Explicit volume against an entry without a bound volume MUST also fail
    with pytest.raises(rp.TrainingGuardError):
        rp.assert_asset_admitted(
            verified, scroll="PHerc0500P2", stage="A", asset_id="20250825181859--1", volume="20250526151718"
        )

    for mode in ("registered", "exploratory_ablation"):
        # Positive control with exact URI + matching volume succeeds
        gate_ok = ctr.check_corpus_ledger_gate(
            bundle["ledger_path"],
            mode=mode,
            stage="A",
            requested_assets=[{"scroll": "PHerc1667", "asset_id": label_uri, "segment": mesh_id, "volume": good_vol}],
            expected_key_spki_sha256=bundle["spki_sha"],
            expected_ledger_sha256=bundle["ledger_sha"],
            expected_release_sums_sha256=bundle["sums_sha"],
            public_key_pem=bundle["pub_pem"],
        )
        assert gate_ok["admitted_count"] == 1
        # Exact URI + conflicting volume is refused
        with pytest.raises(rp.TrainingGuardError):
            ctr.check_corpus_ledger_gate(
                bundle["ledger_path"],
                mode=mode,
                stage="A",
                requested_assets=[{"scroll": "PHerc1667", "asset_id": label_uri, "segment": mesh_id, "volume": bad_vol}],
                expected_key_spki_sha256=bundle["spki_sha"],
                expected_ledger_sha256=bundle["ledger_sha"],
                expected_release_sums_sha256=bundle["sums_sha"],
                public_key_pem=bundle["pub_pem"],
            )

    # Direct PSF helper also refuses exact URI + conflicting volume before touching any voxel
    rng = np.random.default_rng(19)
    x = rng.normal(100.0, 15.0, size=(15, 24, 24)).astype(np.float32)
    y = x + 2.0
    with pytest.raises(rp.TrainingGuardError):
        rt.fit_acquisition_transfer(
            x,
            y,
            scroll="PHerc1667",
            stage="A",
            asset_id=label_uri,
            segment=mesh_id,
            volume=bad_vol,
            verified_ledger=verified,
            kernel_shape_zyx=(3, 3, 3),
        )
    ok_model = rt.fit_acquisition_transfer(
        x,
        y,
        scroll="PHerc1667",
        stage="A",
        asset_id=label_uri,
        segment=mesh_id,
        volume=good_vol,
        verified_ledger=verified,
        kernel_shape_zyx=(3, 3, 3),
    )
    assert ok_model.synthetic is False


def test_actual_signed_astra_ledger_enforces_hold_and_all_29_exclusions_if_present() -> None:
    """When Astra's signed D: audit package is present, verify pinned Ed25519 key, digests, and all 29 rows live."""
    real_ledger = Path(r"D:\vesuvius_data\outputs\phase1_corpus_and_bench_audit\CLEAN_TRAIN_CORPUS_v1.json")
    if not real_ledger.is_file():
        pytest.skip("Local D: Phase 1 audit package not present on this host")

    ctr = _import_runner()
    verified = rp.verify_signed_corpus_ledger(real_ledger)
    assert verified.ledger_sha256 == rp.PINNED_AUDIT_LEDGER_SHA256
    assert verified.key_spki_sha256 == rp.PINNED_AUDIT_KEY_SPKI_SHA256
    assert verified.release_sums_sha256 == rp.PINNED_AUDIT_RELEASE_SUMS_SHA256
    assert verified.training_enabled is False
    assert verified.admitted_training_assets == ()

    # Cross-check that every SAMPLED_PAIR_WITHIN_60 row in the real signed ledger (all 29) fails assert_scroll_allowed
    raw = json.loads(real_ledger.read_text(encoding="utf-8"))
    live_29 = [
        (src, row)
        for src, rows in raw["candidate_rows"].items()
        for row in rows
        if row.get("w040_screen") == "SAMPLED_PAIR_WITHIN_60"
    ]
    assert len(live_29) == 29
    for _src, row in live_29:
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_scroll_allowed_for_training(row["sample"], stage="A", segment=row["mesh"])
        with pytest.raises(rp.TrainingGuardError):
            rp.assert_asset_admitted(
                verified, scroll=row["sample"], stage="A", asset_id=row["mesh"], segment=row["mesh"]
            )

    # Both registered AND exploratory_ablation are refused on the real signed hold ledger
    for mode in ("registered", "exploratory_ablation"):
        with pytest.raises(rp.TrainingGuardError, match="REFUSED"):
            ctr.check_corpus_ledger_gate(
                real_ledger,
                mode=mode,
                stage="A",
                requested_assets=[{"scroll": "PHerc1667", "asset_id": "20240304141531-w013_20240304141531_flatboi"}],
            )


def test_filter_specific_noise_floors_stop_air_void_explosion() -> None:
    rng = np.random.default_rng(7)
    air = np.clip(rng.normal(loc=10.0, scale=2.0, size=(29, 64, 64)), 0, 255).astype(np.float32)
    ch = rp.build_physical_channels(air, include_derivatives=True)
    assert ch.shape == (4, 29, 64, 64)
    assert float(ch[0].std()) < 0.3
    assert float(ch[2].std()) < 0.3
    assert float(ch[3].std()) < 0.3
    assert float(ch[1].mean()) < 0.25


def test_single_pass_sampler_identity_and_delta_z_equivariance() -> None:
    z, h, w = 29, 64, 64
    zz, yy, xx = np.meshgrid(np.arange(z), np.arange(h), np.arange(w), indexing="ij")
    slab = (zz * 5.0 + 0.3 * yy + 0.2 * xx).astype(np.float32)
    ink = (yy[0] >= 20) & (yy[0] < 44) & (xx[0] >= 24) & (xx[0] < 40)
    sup = np.ones((h, w), dtype=bool)
    base_dz = np.full((h, w), 1.25, dtype=np.float32)

    res0 = rp.sample_single_pass_patch(
        slab, out_shape_zhw=(21, 48, 48), ink=ink, supervision=sup, base_delta_z=base_dz
    )
    assert res0["slab"].shape == (21, 48, 48)
    assert bool(res0["valid"].all())
    assert np.allclose(res0["slab"], slab[4:25, 8:56, 8:56], atol=1e-4)
    assert np.allclose(res0["delta_z"], 1.25, atol=1e-5)

    spec = rp.GeometricPerturbationSpec(
        angle_deg=5.0,
        shear_deg=2.0,
        z_shift_global=2.5,
        z_warp_grid=np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=np.float32),
        order=1,
    )
    res1 = rp.sample_single_pass_patch(
        slab, out_shape_zhw=(19, 40, 40), spec=spec, ink=ink, supervision=sup, base_delta_z=base_dz
    )
    assert bool(res1["valid"].all())
    expected_dz = 1.25 - res1["drift_z"]
    assert np.allclose(res1["delta_z"], expected_dz, atol=1e-5)

    res_oob = rp.sample_single_pass_patch(
        slab,
        out_shape_zhw=(25, 32, 32),
        spec=rp.GeometricPerturbationSpec(z_shift_global=5.0),
    )
    assert not bool(res_oob["valid"].any())
    assert float(res_oob["slab"].max()) == 0.0


def test_dual_face_reversal_is_involution_and_masks_unknown_opposite_face() -> None:
    slab = np.arange(17 * 16 * 16, dtype=np.float32).reshape(17, 16, 16)
    dz = np.full((16, 16), 0.75, dtype=np.float32)
    ink = np.zeros((16, 16), dtype=bool)
    ink[4:10, 4:10] = True
    sup = np.ones((16, 16), dtype=bool)

    rev = rp.reverse_depth_consistent(slab, delta_z=dz, ink_front=ink, sup_front=sup)
    assert not bool(rev["sup_front"].any())
    assert bool(rev["sup_back"].all())
    assert np.array_equal(rev["ink_back"], ink)
    assert np.allclose(rev["delta_z"], -0.75)

    rev2 = rp.reverse_depth_consistent(
        rev["slab"],
        delta_z=rev["delta_z"],
        ink_front=rev["ink_front"],
        sup_front=rev["sup_front"],
        ink_back=rev["ink_back"],
        sup_back=rev["sup_back"],
    )
    assert np.array_equal(rev2["slab"], slab)
    assert np.allclose(rev2["delta_z"], dz)
    assert np.array_equal(rev2["ink_front"], ink)
    assert np.array_equal(rev2["sup_front"], sup)


def test_multivariate_iaaft_matches_exact_marginals_and_destroys_structure() -> None:
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:64, :64]
    letter = ((yy >= 16) & (yy < 48) & (xx >= 24) & (xx < 32)) | ((yy >= 28) & (yy < 36) & (xx >= 24) & (xx < 44))
    base = 70.0 + 30.0 * letter.astype(np.float32) + rng.normal(0, 6.0, (64, 64))
    slab = np.stack([np.clip(base + 3.0 * z + rng.normal(0, 2.0, (64, 64)), 0, 255) for z in range(17)], axis=0)

    sur, info = rp.multivariate_common_phase_iaaft(slab, seed=123, iterations=10)
    assert sur.shape == slab.shape
    assert info["neg_share_surrogate"] == 0.0
    assert info["rel_amplitude_error"] < 0.08
    assert abs(info["mid_slice_pearson_r"]) < 0.25
    for z in range(17):
        assert np.allclose(np.sort(sur[z].ravel()), np.sort(slab[z].ravel()), atol=1e-4)


def test_neighbor_wrap_ablation_and_context_intervention_preserve_target_exact() -> None:
    rng = np.random.default_rng(9)
    a = rng.integers(10, 200, size=(29, 128, 128), dtype=np.uint8)
    b = rng.integers(10, 200, size=(29, 128, 128), dtype=np.uint8)

    abl = rp.ablate_neighbor_wraps(a, keep_half_width=4, mode="roll_xy", seed=1)
    assert np.array_equal(abl[10:19], a[10:19])
    assert not np.array_equal(abl[0:10], a[0:10])
    assert not np.array_equal(abl[19:], a[19:])

    mixed, mask = rp.context_intervention_patch(a, b, center_box_px=64)
    assert int(mask.sum()) == 64 * 64
    assert np.array_equal(mixed[:, mask], a[:, mask])
    assert np.array_equal(mixed[:, ~mask], b[:, ~mask])


def test_relief3d_model_config_and_syntax_valid_without_torch() -> None:
    cfg = relief3d_model.Relief3DConfig()
    cfg.validate()
    assert len(cfg.sha256()) == 64
    with pytest.raises(ValueError):
        relief3d_model.Relief3DConfig(in_depth=17, max_drift_vox=5, band_half_width=3).validate()
    src = Path(relief3d_model.__file__).read_text(encoding="utf-8")
    ast.parse(src)


def test_conservative_3d_context_envelope_distinguishes_screen_from_clearance() -> None:
    prot = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    cand_near = np.array([[0.0, 80.0, 0.0], [10.0, 85.0, 0.0]], dtype=np.float32)
    r_near = rp.conservative_context_clearance(cand_near, prot)
    assert r_near["min_node_distance_vox"] == pytest.approx(80.0)
    assert r_near["required_conservative_margin_vox"] == pytest.approx(350.0)
    assert r_near["conservative_envelope_clear"] is False

    cand_far = np.array([[0.0, 400.0, 0.0], [10.0, 410.0, 0.0]], dtype=np.float32)
    r_far = rp.conservative_context_clearance(cand_far, prot)
    assert r_far["conservative_envelope_clear"] is True


def test_acquisition_transfer_requires_positive_admission_and_keeps_synthetic_unrestricted(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(100.0, 20.0, size=(15, 24, 24)).astype(np.float32)
    true_k = np.zeros((3, 3, 3), dtype=np.float32)
    true_k[1, 1, 1] = 0.65
    true_k[0, 1, 1] = 0.20
    true_k[2, 1, 1] = 0.15
    y = ndimage.correlate(x, true_k, mode="nearest") + 5.0 + rng.normal(0.0, 1.5, size=x.shape).astype(np.float32)

    # Direct PSF helper MUST refuse real-data calls without a verified positively-admitted ledger
    for scroll, seg in (
        ("PHerc0009B", None),
        ("PHerc0814", None),
        ("PHerc0841", None),
        ("PHerc1447", None),
        ("PHerc0343P", None),
        ("PHerc0139", "20250831000000-w040_2025083102"),
        ("PHerc0139", "20260108000000-w041_2026010816"),
        ("PHerc1667", "20240304141531-w013_20240304141531_flatboi"),
    ):
        with pytest.raises(rp.TrainingGuardError):
            rt.fit_acquisition_transfer(x, y, scroll=scroll, stage="A", segment=seg, kernel_shape_zyx=(3, 3, 3))

    # Strict bool on synthetic parameter: synthetic="false" or synthetic=1 MUST fail
    for bad_synth in ("false", "true", 1, 0, None):
        with pytest.raises(rp.TrainingGuardError, match="exact JSON boolean"):
            rt.fit_acquisition_transfer(
                x, y, scroll="SYNTHETIC", stage="A", synthetic=bad_synth, kernel_shape_zyx=(3, 3, 3)  # type: ignore[arg-type]
            )

    # Synthetic fixture (synthetic=True) remains completely unrestricted and recovers the PSF
    syn_model = rt.fit_acquisition_transfer(
        x, y, scroll="SYNTHETIC", stage="A", segment="synth_pair", synthetic=True, kernel_shape_zyx=(3, 3, 3)
    )
    assert syn_model.synthetic is True
    assert syn_model.fit_r2 > 0.92
    assert syn_model.bias == pytest.approx(5.0, abs=1.5)
    transferred = rt.apply_acquisition_transfer(x, syn_model, add_colored_noise=True, seed=3)
    assert transferred.shape == x.shape
    assert float(transferred.min()) >= 0.0 and float(transferred.max()) <= 255.0

    # Positively admitted asset on a verified signed test ledger passes; unadmitted & all-29 w040 fail
    bundle = _write_signed_test_bundle(
        tmp_path,
        {
            "training_enabled": True,
            "verdict": "TEST_ADMITTED",
            "admitted_training_assets": [
                {
                    "sample": "PHerc1667",
                    "asset_id": "20240304141531-w013_20240304141531_flatboi",
                    "mesh": "20240304141531-w013_20240304141531_flatboi",
                    "volume": "20251217075048",
                    "stages": ["A"],
                    "admitted": True,
                }
            ],
        },
    )
    verified = rp.verify_signed_corpus_ledger(
        bundle["ledger_path"],
        expected_key_spki_sha256=bundle["spki_sha"],
        expected_ledger_sha256=bundle["ledger_sha"],
        expected_release_sums_sha256=bundle["sums_sha"],
        public_key_pem=bundle["pub_pem"],
    )
    real_model = rt.fit_acquisition_transfer(
        x,
        y,
        scroll="PHerc1667",
        stage="A",
        segment="20240304141531-w013_20240304141531_flatboi",
        volume="20251217075048",
        verified_ledger=verified,
        kernel_shape_zyx=(3, 3, 3),
    )
    assert real_model.synthetic is False
    assert real_model.fit_r2 > 0.92


def test_acquisition_transfer_strict_off_mask_invariance_15x24x24() -> None:
    """Regression for Astra's 15x24x24 off-mask audit: altering ONLY ~mask voxels must produce bit-identical fits."""
    rng = np.random.default_rng(20261125)
    x = rng.normal(100.0, 18.0, size=(15, 24, 24)).astype(np.float32)
    true_k = np.zeros((5, 3, 3), dtype=np.float32)
    true_k[2, 1, 1] = 0.55
    true_k[1, 1, 1] = 0.20
    true_k[3, 1, 1] = 0.15
    true_k[2, 0, 1] = 0.05
    true_k[2, 2, 1] = 0.05
    y = ndimage.correlate(x, true_k, mode="nearest") + 7.5 + rng.normal(0.0, 2.0, size=x.shape).astype(np.float32)

    # 3D valid mask with masked borders AND an interior masked-out strip (leaving >= 10x10 full-kernel interior)
    mask = np.zeros((15, 24, 24), dtype=bool)
    mask[1:14, 2:22, 2:22] = True
    mask[:, 2:6, 2:6] = False  # corner cutout inside the bounding box

    base = rt.fit_acquisition_transfer(
        x,
        y,
        scroll="SYNTHETIC",
        stage="A",
        synthetic=True,
        valid_mask=mask,
        kernel_shape_zyx=(5, 3, 3),
    )
    assert base.admitted_fit_voxels > 0
    assert base.noise_patch_shape_zhw[1] >= 4 and base.noise_patch_shape_zhw[2] >= 4

    # Case 1: Alter ONLY masked-out target voxels (~mask in y) by huge values
    y_pert = y.copy()
    y_pert[~mask] = rng.uniform(-5000.0, 5000.0, size=int((~mask).sum())).astype(np.float32)
    m_y = rt.fit_acquisition_transfer(
        x, y_pert, scroll="SYNTHETIC", stage="A", synthetic=True, valid_mask=mask, kernel_shape_zyx=(5, 3, 3)
    )
    assert np.array_equal(m_y.kernel_weights, base.kernel_weights)
    assert m_y.bias == base.bias
    assert m_y.fit_r2 == base.fit_r2
    assert m_y.residual_noise_std == base.residual_noise_std
    assert np.array_equal(m_y.residual_psd_2d, base.residual_psd_2d)

    # Case 2: Alter ONLY masked-out input voxels (~mask in x) by huge values
    x_pert = x.copy()
    x_pert[~mask] = rng.uniform(-5000.0, 5000.0, size=int((~mask).sum())).astype(np.float32)
    m_x = rt.fit_acquisition_transfer(
        x_pert, y, scroll="SYNTHETIC", stage="A", synthetic=True, valid_mask=mask, kernel_shape_zyx=(5, 3, 3)
    )
    assert np.array_equal(m_x.kernel_weights, base.kernel_weights)
    assert m_x.bias == base.bias
    assert m_x.fit_r2 == base.fit_r2
    assert m_x.residual_noise_std == base.residual_noise_std
    assert np.array_equal(m_x.residual_psd_2d, base.residual_psd_2d)

    # Case 3: Set ALL masked-out voxels in BOTH x and y to NaN — proves zero off-mask reads anywhere!
    x_nan = x.copy()
    y_nan = y.copy()
    x_nan[~mask] = np.nan
    y_nan[~mask] = np.nan
    m_nan = rt.fit_acquisition_transfer(
        x_nan, y_nan, scroll="SYNTHETIC", stage="A", synthetic=True, valid_mask=mask, kernel_shape_zyx=(5, 3, 3)
    )
    assert np.array_equal(m_nan.kernel_weights, base.kernel_weights)
    assert m_nan.bias == base.bias
    assert m_nan.fit_r2 == base.fit_r2
    assert m_nan.residual_noise_std == base.residual_noise_std
    assert np.array_equal(m_nan.residual_psd_2d, base.residual_psd_2d)

    # Case 4: Mask too narrow to contain any contiguous 4x4 full-kernel noise patch MUST fail closed
    thin_mask = np.zeros((15, 24, 24), dtype=bool)
    thin_mask[1:14, 10:15, 10:15] = True  # after (5,3,3) erosion -> only 3x3 interior (< 4x4)
    with pytest.raises(ValueError, match="No fully admitted contiguous noise patch"):
        rt.fit_acquisition_transfer(
            x, y, scroll="SYNTHETIC", stage="A", synthetic=True, valid_mask=thin_mask, kernel_shape_zyx=(5, 3, 3)
        )


def test_training_runner_synthetic_smoke_unrestricted_and_batch_builder_valid() -> None:
    ctr = _import_runner()

    # Synthetic smoke remains unrestricted without requiring any ledger
    syn_gate = ctr.check_corpus_ledger_gate(None, mode="synthetic_smoke")
    assert syn_gate["gate"] == "SYNTHETIC_SMOKE_UNRESTRICTED"

    # Synthetic batch builder runs cleanly on CPU without torch
    batch = ctr.make_synthetic_training_batch(batch_size=2, in_depth=29, hw=64, include_derivatives=True)
    assert batch["x"].shape == (2, 4, 29, 64, 64)
    assert batch["ink"].shape == (2, 2, 64, 64)
    assert float(batch["has_sheet"][0].mean()) == 1.0
    assert float(batch["has_sheet"][1].mean()) == 0.0
    assert np.isfinite(batch["x"]).all()
