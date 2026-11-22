from __future__ import annotations

from pathlib import Path

import pytest

from vesuvius_lab.storage import (
    StorageConfig,
    check_disk_guards,
    ensure_data_dirs,
    load_storage_config,
    sha256_file,
    write_receipt,
)


def test_default_config_routes_to_d_drive() -> None:
    cfg = load_storage_config()
    assert str(cfg.data_root).upper().startswith("D:")
    assert cfg.min_c_drive_free_gb >= 10.0
    assert cfg.aws_open_data_bucket == "vesuvius-challenge-open-data"


def test_ensure_data_dirs_creates_expected_subdirs(tmp_path: Path) -> None:
    cfg = StorageConfig(
        data_root=tmp_path / "vesuvius_data",
        min_c_drive_free_gb=0.0,
        min_data_drive_free_gb=0.0,
        aws_open_data_bucket="vesuvius-challenge-open-data",
        aws_open_data_http_base="https://vesuvius-challenge-open-data.s3.amazonaws.com",
        aws_region="us-east-1",
        metadata_url="https://vesuvius-challenge-open-data.s3.amazonaws.com/metadata.min.json",
    )
    dirs = ensure_data_dirs(cfg, enforce_guards=True)
    for key in ("cache", "catalog", "checkpoints", "outputs", "slices"):
        assert dirs[key].is_dir()


def test_disk_guard_refuses_impossible_threshold(tmp_path: Path) -> None:
    cfg = StorageConfig(
        data_root=tmp_path / "vesuvius_data",
        min_c_drive_free_gb=999_999.0,
        min_data_drive_free_gb=0.0,
        aws_open_data_bucket="vesuvius-challenge-open-data",
        aws_open_data_http_base="https://vesuvius-challenge-open-data.s3.amazonaws.com",
        aws_region="us-east-1",
        metadata_url="https://vesuvius-challenge-open-data.s3.amazonaws.com/metadata.min.json",
    )
    status = check_disk_guards(cfg)
    assert status["ok"] is False
    with pytest.raises(RuntimeError, match="Disk safety guard tripped"):
        ensure_data_dirs(cfg, enforce_guards=True)


def test_sha256_and_receipt(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"herculaneum-79ad")
    digest = sha256_file(sample)
    assert len(digest) == 64
    receipt = write_receipt(tmp_path / "receipt.json", {"sha256": digest})
    assert receipt.exists()
    assert digest in receipt.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Out of range float"):
        write_receipt(tmp_path / "nan.json", {"bad": float("nan")})


def test_doctor_and_freeze_write_obey_disk_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vesuvius_lab import cli

    data_root = tmp_path / "uncreated_data_root"
    failing_cfg = StorageConfig(
        data_root=data_root,
        min_c_drive_free_gb=999_999.0,
        min_data_drive_free_gb=999_999.0,
        aws_open_data_bucket="vesuvius-challenge-open-data",
        aws_open_data_http_base="https://vesuvius-challenge-open-data.s3.amazonaws.com",
        aws_region="us-east-1",
        metadata_url="https://example.invalid/metadata.min.json",
    )
    monkeypatch.setattr(cli, "load_storage_config", lambda: failing_cfg)

    assert cli.main(["doctor"]) == 2
    assert not data_root.exists()

    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "manifest.json").write_text("{}", encoding="utf-8")
    assert cli.main(["freeze-write", str(bench)]) == 2
    assert not (bench / "FREEZE.json").exists()


def test_storage_rejects_c_drive_repo_root_and_nan_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vesuvius_lab.storage import REPO_ROOT, validate_workstation_data_root

    with pytest.raises(ValueError, match="inside the git repository"):
        validate_workstation_data_root(REPO_ROOT / "data", os_name="posix")
    with pytest.raises(ValueError, match="outside approved workstation data root"):
        validate_workstation_data_root(Path("C:/some_data_dir"), os_name="nt")
    with pytest.raises(ValueError, match="outside approved workstation data root"):
        validate_workstation_data_root(Path("E:/other"), os_name="nt")
    assert validate_workstation_data_root(Path("D:/vesuvius_data"), os_name="nt") == Path(
        "D:/vesuvius_data"
    ).resolve()

    monkeypatch.setenv("VESUVIUS_DATA_DIR", str(REPO_ROOT / "bad_data"))
    with pytest.raises(ValueError, match="inside the git repository"):
        load_storage_config()

    bad_cfg = StorageConfig(
        data_root=Path("D:/vesuvius_data"),
        min_c_drive_free_gb=float("nan"),
        min_data_drive_free_gb=50.0,
        aws_open_data_bucket="vesuvius-challenge-open-data",
        aws_open_data_http_base="https://vesuvius-challenge-open-data.s3.amazonaws.com",
        aws_region="us-east-1",
        metadata_url="https://example.invalid/metadata.min.json",
    )
    with pytest.raises(ValueError, match="finite"):
        check_disk_guards(bad_cfg)
