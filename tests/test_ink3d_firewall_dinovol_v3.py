"""The broad DINOVOL gate on assert_checkpoint_allowed_150k: all three releases blocked by default (by id, leaf, file
name or pinned bytes), and the opt-in allow_exempt_dinovol_v3 admitting only the exact v3 781k file, with a receipt
that says it is exempt and not leave-scroll-out."""

from __future__ import annotations

from pathlib import Path

import pytest

from vesuvius_lab import ink3d_firewall as fw
from vesuvius_lab import villa_reader as vr

V3 = "scrollprize/g256_compassrope_qknorm_step_781000"
V3_SHA = "63f87d6217e3fbb5534dd4d941ed2676ab6d5fe00b9dccbca5f682a5c6b1749b"
OTHERS = ("scrollprize/dinovol_8um_ps192_102126", "scrollprize/dinovol_ps8_9.6um_101626")


@pytest.fixture(scope="module")
def firewall() -> fw.HoldoutFirewall:
    return fw.HoldoutFirewall()


def _names(firewall: fw.HoldoutFirewall, model: str) -> list[str]:
    spec = firewall.broad_dinovol_specs[model]
    leaf = model.split("/")[-1]
    return [model, leaf, f"/models/{leaf}/{spec['filename']}", spec["filename"], spec["filename"].upper()]


def test_pinned_shas_cover_every_broad_release_in_the_manifest(firewall: fw.HoldoutFirewall) -> None:
    assert set(fw.BROAD_DINOVOL_FILE_SHA256) == set(firewall.broad_dinovol_models)
    assert fw.EXEMPT_DINOVOL_V3_MODEL == V3
    assert fw.BROAD_DINOVOL_FILE_SHA256[V3] == V3_SHA
    assert len(set(fw.BROAD_DINOVOL_FILE_SHA256.values())) == 3
    assert set(fw.EXEMPT_DINOVOL_V3_NOT_LEAVE_SCROLL_OUT) == {"PHerc0139", "PHerc0814", "PHerc0306B", "PHerc0841"}


@pytest.mark.parametrize("model", [V3, *OTHERS])
def test_default_blocks_each_broad_release_by_name_and_by_bytes(firewall: fw.HoldoutFirewall, model: str) -> None:
    for name in _names(firewall, model):
        with pytest.raises(fw.HoldoutViolationError, match="BROAD DINOVOL BLOCKED"):
            firewall.assert_checkpoint_allowed_150k(name, sha256=fw.BROAD_DINOVOL_FILE_SHA256[model])
    # renamed file: only the bytes give it away
    with pytest.raises(fw.HoldoutViolationError, match="BROAD DINOVOL BLOCKED"):
        firewall.assert_checkpoint_allowed_150k("opaque_teacher.pt", sha256=fw.BROAD_DINOVOL_FILE_SHA256[model])


def _stand_in_v3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str]) -> tuple[list[Path], str]:
    """Small files standing in for the 781k release (the real one is 1+ GB): the pinned SHA is patched to theirs."""
    blob = b"stand-in for the pinned v3 781k checkpoint bytes"
    paths = []
    for i, name in enumerate(names):
        p = tmp_path / f"copy{i}" / name
        p.parent.mkdir(parents=True)
        p.write_bytes(blob)
        paths.append(p)
    sha = fw.sha256_file(paths[0])
    monkeypatch.setitem(fw.BROAD_DINOVOL_FILE_SHA256, V3, sha)
    return paths, sha


def test_v3_opt_in_admits_only_the_pinned_781k_bytes(
    firewall: fw.HoldoutFirewall, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the pinned SHA on the caller's word alone never earns the exemption: the bytes must be hashed here
    for name in [*_names(firewall, V3), "renamed_backbone.pt"]:
        with pytest.raises(fw.HoldoutViolationError, match="EXEMPT DINOVOL V3 NEEDS THE FILE"):
            firewall.assert_checkpoint_allowed_150k(name, sha256=V3_SHA, allow_exempt_dinovol_v3=True)
    fname = firewall.broad_dinovol_specs[V3]["filename"]
    paths, sha = _stand_in_v3(tmp_path, monkeypatch, [fname, fname.upper(), "renamed_backbone.pt"])
    for p in paths:
        for supplied in (None, sha, sha.upper()):
            rec = firewall.assert_checkpoint_allowed_150k(p, sha256=supplied, allow_exempt_dinovol_v3=True)
            assert rec["name"] == "g256_compassrope_qknorm_step_781000"
            assert rec["sha256"] == sha
            assert rec["sha256_source"] == "file"
            assert rec["source"] == str(p)
            assert rec["exempt_under_pr2836"] is True
        assert rec["zero_exposure"] is False
        assert rec["hf_model"] == V3
        assert rec["hf_revision"] == "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae"
        assert rec["hf_filename"] == "g256_compass_qknorm_checkpoint_step_781000.pt"
        assert rec["manifest_data_pkl_sha256"] == "6c88437a3922211ac82bf9d97b87f9fc906d8dd9176814106a38b25843156dc0"
        assert rec["matched_listed_gp_volume_ids"] == 13
        assert rec["leave_scroll_out_clean"] == {
            "PHerc0139": False,
            "PHerc0814": False,
            "PHerc0306B": False,
            "PHerc0841": False,
        }
        assert "never reported as unseen-scroll generalisation" in rec["claim_rule"]


def test_v3_opt_in_refuses_other_bytes_under_the_781k_name(firewall: fw.HoldoutFirewall, tmp_path: Path) -> None:
    with pytest.raises(fw.HoldoutViolationError, match="EXEMPT DINOVOL V3 SHA MISMATCH"):
        firewall.assert_checkpoint_allowed_150k(V3, sha256="0" * 64, allow_exempt_dinovol_v3=True)
    fake = tmp_path / "g256_compass_qknorm_checkpoint_step_781000.pt"
    fake.write_bytes(b"not the release")
    with pytest.raises(fw.HoldoutViolationError, match="EXEMPT DINOVOL V3 SHA MISMATCH"):
        firewall.assert_checkpoint_allowed_150k(fake, allow_exempt_dinovol_v3=True)
    # a supplied SHA that disagrees with the file on disk is refused before anything else
    with pytest.raises(fw.HoldoutViolationError, match="CHECKPOINT SHA MISMATCH"):
        firewall.assert_checkpoint_allowed_150k(fake, sha256=V3_SHA, allow_exempt_dinovol_v3=True)
    # without the opt-in the name alone blocks it, before the file is hashed
    with pytest.raises(fw.HoldoutViolationError, match="allow_exempt_dinovol_v3=True"):
        firewall.assert_checkpoint_allowed_150k(fake)
    # the 781k name with no file and no SHA stays unverified
    with pytest.raises(fw.HoldoutViolationError, match="UNVERIFIED"):
        firewall.assert_checkpoint_allowed_150k(V3, allow_exempt_dinovol_v3=True)


@pytest.mark.parametrize("model", OTHERS)
def test_v3_opt_in_still_blocks_the_other_two_releases(firewall: fw.HoldoutFirewall, model: str) -> None:
    sha = fw.BROAD_DINOVOL_FILE_SHA256[model]
    for name in [*_names(firewall, model), "opaque_teacher.pt"]:
        with pytest.raises(fw.HoldoutViolationError, match="admits only"):
            firewall.assert_checkpoint_allowed_150k(name, sha256=sha, allow_exempt_dinovol_v3=True)
    # the 781k name cannot carry another release's bytes through the opt-in
    with pytest.raises(fw.HoldoutViolationError, match="EXEMPT DINOVOL V3 SHA MISMATCH"):
        firewall.assert_checkpoint_allowed_150k(V3, sha256=sha, allow_exempt_dinovol_v3=True)


def test_v3_opt_in_does_not_lift_bans_or_change_allowlisted_receipts(firewall: fw.HoldoutFirewall) -> None:
    with pytest.raises(fw.HoldoutViolationError, match="BANNED"):
        firewall.assert_checkpoint_allowed_150k(
            "argus_v2_step800_g256_compassrope_qknorm_step_781000.pt", sha256=V3_SHA, allow_exempt_dinovol_v3=True
        )
    for bad_sha in fw.BANNED_150K_CHECKPOINT_SHAS:
        with pytest.raises(fw.HoldoutViolationError, match="BANNED"):
            firewall.assert_checkpoint_allowed_150k("opaque.pt", sha256=bad_sha, allow_exempt_dinovol_v3=True)
    for flag in (False, True):
        rec = firewall.assert_checkpoint_allowed_150k(
            "reader-v3", sha256=vr.READER_V3_SHA256, allow_exempt_dinovol_v3=flag
        )
        assert rec == {
            "name": "reader-v3",
            "sha256": vr.READER_V3_SHA256,
            "sha256_source": "caller_supplied",
            "source": "reader-v3",
            "exempt_under_pr2836": False,
        }
    with pytest.raises(fw.HoldoutViolationError, match="UNVERIFIED"):
        firewall.assert_checkpoint_allowed_150k("opaque.pt", sha256="1" * 64, allow_exempt_dinovol_v3=True)


def test_receipts_say_whether_the_sha_was_hashed_from_the_file(
    firewall: fw.HoldoutFirewall, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "teacher.pth"
    ckpt.write_bytes(b"a small allowlisted test teacher")
    sha = fw.sha256_file(ckpt)
    monkeypatch.setitem(fw.ALLOWED_150K_TEACHER_SHAS, "test-teacher", sha)
    rec = firewall.assert_checkpoint_allowed_150k(ckpt)
    assert rec["name"] == "test-teacher" and rec["sha256_source"] == "file" and rec["sha256"] == sha
    rec = firewall.assert_checkpoint_allowed_150k(ckpt, sha256=sha.upper())
    assert rec["sha256_source"] == "file"
    rec = firewall.assert_checkpoint_allowed_150k("test-teacher", sha256=sha)
    assert rec["sha256_source"] == "caller_supplied"


def test_legacy_broad_flag_keeps_its_old_meaning(
    firewall: fw.HoldoutFirewall, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # allow_exempt_broad_dinovol skips the name block only; no broad release is on the allowlist, so all stay refused
    for model, sha in fw.BROAD_DINOVOL_FILE_SHA256.items():
        with pytest.raises(fw.HoldoutViolationError, match="UNVERIFIED \\$150K CHECKPOINT SHA"):
            firewall.assert_checkpoint_allowed_150k(model, sha256=sha, allow_exempt_broad_dinovol=True)
    # both flags together go through the v3 path: the pinned SHA alone is refused, the hashed file admitted
    with pytest.raises(fw.HoldoutViolationError, match="EXEMPT DINOVOL V3 NEEDS THE FILE"):
        firewall.assert_checkpoint_allowed_150k(
            V3, sha256=V3_SHA, allow_exempt_broad_dinovol=True, allow_exempt_dinovol_v3=True
        )
    (path,), _sha = _stand_in_v3(tmp_path, monkeypatch, ["renamed_backbone.pt"])
    rec = firewall.assert_checkpoint_allowed_150k(path, allow_exempt_broad_dinovol=True, allow_exempt_dinovol_v3=True)
    assert rec["exempt_under_pr2836"] is True and rec["sha256_source"] == "file"
