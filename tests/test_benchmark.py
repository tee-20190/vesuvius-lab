from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from vesuvius_lab.benchmark import (
    FREEZE_FILENAME,
    MANIFEST_FILENAME,
    S3_BUCKET_PREFIX,
    FreezeError,
    build_freeze,
    canonical_sha256,
    check_manifest_against_metadata,
    code_file_digests,
    git_freeze_state,
    inventory_digest,
    iter_segments,
    load_frozen_manifest,
    load_json_strict,
    validate_manifest,
    verify_freeze,
    write_freeze,
)
from vesuvius_lab.catalog import (
    CLAIMED_RECENT_FIRST_LETTERS,
    FIRST_LETTERS_ELIGIBLE_VOLUMES,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CROSS_SCROLL_V1 = REPO_ROOT / "configs" / "benchmarks" / "cross_scroll_v1"
CROSS_SCROLL_V2 = REPO_ROOT / "configs" / "benchmarks" / "cross_scroll_v2"
SEG_PATH = "PHercX/segments/1-a/surface-volumes/9um-volume-10.zarr/"
LABEL_PATH = "PHercX/segments/1-a/ink-labels/2um-volume-11/20260918/"


def mini_manifest() -> dict:
    return {
        "benchmark_id": "mini_v1",
        "manifest_format": 1,
        "inference": {"input_depth": 17},
        "tiers": {
            "quantitative": {
                "requires_labels": True,
                "segments": [
                    {
                        "sample_id": "PHercX",
                        "segment_id": "1",
                        "long_id": "1-a",
                        "volume_id": "10",
                        "pixel_size_um": 9.0,
                        "energy_kev": 113.0,
                        "surface_volume_uri": S3_BUCKET_PREFIX + SEG_PATH,
                        "surface_volume_shape_zyx": [28, 100, 200],
                        "labels": {"uri": S3_BUCKET_PREFIX + LABEL_PATH},
                    }
                ],
            }
        },
        "checkpoints": {
            "m": {"hf_repo": "org/m", "filename": "m.pth", "revision": "abc", "sha256": "a" * 64}
        },
    }


def mini_metadata() -> dict:
    root = [{"url": "s3://vesuvius-challenge-open-data"}]
    return {
        "samples": {
            "PHercX": {
                "volumes": {"10": {"properties": {"pixel_size_um": 9.0, "energy_keV": 113.0}}},
                "segments": {
                    "1": {
                        "long_id": "1-a",
                        "data": [
                            {"type": "layers-zarr", "origins": [{"path": SEG_PATH, "access_roots": root}]},
                            {"type": "ink-labels", "origins": [{"path": LABEL_PATH, "access_roots": root}]},
                        ],
                    }
                },
            }
        }
    }


def write_benchmark(directory: Path, manifest: dict | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST_FILENAME).write_text(
        json.dumps(manifest or mini_manifest(), indent=2), encoding="utf-8"
    )
    return directory


# --- canonical hashing -----------------------------------------------------------------------


def test_canonical_hash_ignores_key_order_and_formatting_only() -> None:
    assert canonical_sha256({"a": 1, "b": [1, 2]}) == canonical_sha256({"b": [1, 2], "a": 1})
    assert canonical_sha256({"a": 1}) != canonical_sha256({"a": 2})
    assert canonical_sha256({"a": [1, 2]}) != canonical_sha256({"a": [2, 1]})
    assert canonical_sha256({"a": 1}) != canonical_sha256({"a": "1"})


def test_freeze_is_identical_for_lf_and_crlf_checkouts(tmp_path: Path) -> None:
    text = json.dumps(mini_manifest(), indent=2) + "\n"
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    for directory, payload in ((lf, text), (crlf, text.replace("\n", "\r\n"))):
        directory.mkdir()
        (directory / MANIFEST_FILENAME).write_bytes(payload.encode("utf-8"))
    assert build_freeze(lf) == build_freeze(crlf)


def test_strict_json_rejects_duplicate_keys_and_nan(tmp_path: Path) -> None:
    dup = tmp_path / "dup.json"
    dup.write_text('{"sha256": "aaa", "sha256": "bbb"}', encoding="utf-8")
    with pytest.raises(FreezeError, match="duplicate JSON key"):
        load_json_strict(dup)
    nan = tmp_path / "nan.json"
    nan.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(FreezeError, match="non-finite"):
        load_json_strict(nan)


# --- freeze round trip and tamper detection --------------------------------------------------


def test_freeze_round_trip_is_deterministic(tmp_path: Path) -> None:
    bench = write_benchmark(tmp_path / "bench")
    first = build_freeze(bench)
    assert first == build_freeze(bench)
    assert set(first["files"]) == {MANIFEST_FILENAME}
    assert first["sealed"]["holdout_samples"] == ["PHercX"]
    assert first["sealed"]["checkpoints"] == {"m": "a" * 64}
    freeze_path = write_freeze(bench)
    assert freeze_path.name == FREEZE_FILENAME
    assert verify_freeze(bench) == first
    manifest, freeze = load_frozen_manifest(bench / MANIFEST_FILENAME)
    assert manifest["benchmark_id"] == "mini_v1"
    assert freeze["freeze_digest"] == first["freeze_digest"]


def test_unfrozen_benchmark_cannot_be_loaded(tmp_path: Path) -> None:
    bench = write_benchmark(tmp_path / "bench")
    with pytest.raises(FreezeError, match="not sealed"):
        load_frozen_manifest(bench)


def test_write_freeze_refuses_to_refreeze(tmp_path: Path) -> None:
    bench = write_benchmark(tmp_path / "bench")
    write_freeze(bench)
    with pytest.raises(FreezeError, match="already exists"):
        write_freeze(bench)
    write_freeze(bench, force=True)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["tiers"]["quantitative"]["segments"][0].update(surface_volume_shape_zyx=[28, 100, 201]),
        lambda m: m["checkpoints"]["m"].update(sha256="b" * 64),
        lambda m: m["checkpoints"]["m"].update(revision="def"),
        lambda m: m["inference"].update(input_depth=21),
        lambda m: m.update(extra_note="tuned after looking at the holdout"),
    ],
)
def test_any_manifest_change_breaks_the_freeze(tmp_path: Path, mutate) -> None:
    bench = write_benchmark(tmp_path / "bench")
    write_freeze(bench)
    changed = mini_manifest()
    mutate(changed)
    write_benchmark(bench, changed)
    with pytest.raises(FreezeError, match="content changed since freeze"):
        verify_freeze(bench)


def test_added_removed_and_foreign_files_break_the_freeze(tmp_path: Path) -> None:
    bench = write_benchmark(tmp_path / "bench")
    (bench / "splits.json").write_text("{}", encoding="utf-8")
    write_freeze(bench)
    verify_freeze(bench)

    (bench / "late_addition.json").write_text('{"threshold": 0.42}', encoding="utf-8")
    with pytest.raises(FreezeError, match="late_addition.json: present on disk but not sealed"):
        verify_freeze(bench)
    (bench / "late_addition.json").unlink()

    (bench / "splits.json").unlink()
    with pytest.raises(FreezeError, match="splits.json: sealed in FREEZE.json but missing"):
        verify_freeze(bench)
    (bench / "splits.json").write_text("{}", encoding="utf-8")
    verify_freeze(bench)

    (bench / "render.png").write_bytes(b"\x89PNG")
    with pytest.raises(FreezeError, match="only .json files"):
        verify_freeze(bench)


def test_edited_freeze_file_is_detected(tmp_path: Path) -> None:
    bench = write_benchmark(tmp_path / "bench")
    freeze_path = write_freeze(bench)
    recorded = json.loads(freeze_path.read_text(encoding="utf-8"))

    # Hand-editing the sealed summary without touching the manifest.
    edited = copy.deepcopy(recorded)
    edited["sealed"]["holdout_samples"] = []
    freeze_path.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(FreezeError, match="freeze_digest does not match"):
        verify_freeze(bench)

    # Changing the manifest and re-hashing only the file entry still fails: the digest covers it.
    changed = mini_manifest()
    changed["checkpoints"]["m"]["sha256"] = "c" * 64
    write_benchmark(bench, changed)
    forged = copy.deepcopy(recorded)
    forged["files"][MANIFEST_FILENAME] = canonical_sha256(changed)
    freeze_path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(FreezeError, match="freeze_digest does not match"):
        verify_freeze(bench)

    freeze_path.write_text(json.dumps({**recorded, "freeze_format": 99}), encoding="utf-8")
    with pytest.raises(FreezeError, match="unsupported freeze_format"):
        verify_freeze(bench)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda m: m.pop("checkpoints"), "missing required keys"),
        (lambda m: m["tiers"]["quantitative"].update(segments=[]), "has no segments"),
        (lambda m: m["tiers"]["quantitative"]["segments"][0].pop("volume_id"), "missing keys"),
        (
            lambda m: m["tiers"]["quantitative"]["segments"][0].update(
                surface_volume_uri="s3://someone-elses-bucket/x.zarr/"
            ),
            "is not under s3://vesuvius-challenge-open-data/",
        ),
        (lambda m: m["tiers"]["quantitative"]["segments"][0].pop("labels"), "requires labels"),
        (lambda m: m["checkpoints"]["m"].update(sha256="XYZ"), "64 lowercase hex"),
        (
            lambda m: m["tiers"]["quantitative"]["segments"].append(
                copy.deepcopy(m["tiers"]["quantitative"]["segments"][0])
            ),
            "appears more than once",
        ),
    ],
)
def test_validate_manifest_rejects_malformed(mutate, message: str) -> None:
    manifest = mini_manifest()
    mutate(manifest)
    with pytest.raises(FreezeError, match=message):
        validate_manifest(manifest)


# --- catalog cross-check ---------------------------------------------------------------------


def test_manifest_matches_catalog_metadata() -> None:
    assert check_manifest_against_metadata(mini_manifest(), mini_metadata()) == []


def test_catalog_check_reports_each_mismatch() -> None:
    manifest = mini_manifest()
    seg = manifest["tiers"]["quantitative"]["segments"][0]
    seg["surface_volume_uri"] = S3_BUCKET_PREFIX + "PHercX/segments/1-a/surface-volumes/typo.zarr/"
    seg["pixel_size_um"] = 2.403
    seg["long_id"] = "1-b"
    problems = "\n".join(check_manifest_against_metadata(manifest, mini_metadata()))
    assert "URI not associated with this segment" in problems
    assert "pixel_size_um 2.403 != catalog 9.0" in problems
    assert "long_id is '1-a' in the catalog" in problems

    manifest = mini_manifest()
    manifest["tiers"]["quantitative"]["segments"][0]["sample_id"] = "PHercNope"
    assert "sample not in catalog metadata" in check_manifest_against_metadata(
        manifest, mini_metadata()
    )[0]


def test_catalog_check_rejects_swapped_segment_uris_and_wrong_volume() -> None:
    root = [{"url": "s3://vesuvius-challenge-open-data"}]
    meta = mini_metadata()
    seg2_sv = "PHercX/segments/2-b/surface-volumes/9um-volume-10.zarr/"
    seg2_lb = "PHercX/segments/2-b/ink-labels/2um-volume-11/20260918/"
    meta["samples"]["PHercX"]["segments"]["1"]["data"][0]["parameters"] = {"target_volume": "10"}
    meta["samples"]["PHercX"]["segments"]["2"] = {
        "long_id": "2-b",
        "data": [
            {
                "type": "layers-zarr",
                "parameters": {"target_volume": "10"},
                "origins": [{"path": seg2_sv, "access_roots": root}],
            },
            {
                "type": "ink-labels",
                "parameters": {"target_volume": "11", "label_set": "20260918"},
                "origins": [{"path": seg2_lb, "access_roots": root}],
            },
        ],
    }
    manifest = mini_manifest()
    # Swap segment 1's label URI to segment 2's label URI (both exist in catalog!).
    manifest["tiers"]["quantitative"]["segments"][0]["labels"]["uri"] = S3_BUCKET_PREFIX + seg2_lb
    problems = check_manifest_against_metadata(manifest, meta)
    assert any("URI not associated with this segment (ink-labels)" in p for p in problems)

    # Wrong catalog target_volume on layers-zarr is caught.
    meta["samples"]["PHercX"]["segments"]["1"]["data"][0]["parameters"] = {"target_volume": "999"}
    manifest = mini_manifest()
    problems = check_manifest_against_metadata(manifest, meta)
    assert any("target_volume='999', expected '10'" in p for p in problems)

    # Swapping Reader and Argus published TIFFs within the SAME segment is caught via model_id.
    meta = mini_metadata()
    reader_path = "PHercX/segments/1-a/ink-detection/PHercX-1-20261019111505-reader-v3-tile384.tif"
    argus_path = "PHercX/segments/1-a/ink-detection/PHercX-1-20261117205746-argus-v3-tile384.tif"
    meta["samples"]["PHercX"]["segments"]["1"]["data"].extend(
        [
            {
                "type": "ink-detection",
                "parameters": {"target_volume": "10", "model_id": "20261019111505"},
                "origins": [{"path": reader_path, "access_roots": root}],
            },
            {
                "type": "ink-detection",
                "parameters": {"target_volume": "10", "model_id": "20261117205746"},
                "origins": [{"path": argus_path, "access_roots": root}],
            },
        ]
    )
    manifest = mini_manifest()
    manifest["tiers"]["quantitative"]["segments"][0]["published_predictions"] = {
        "reader_v3": S3_BUCKET_PREFIX + argus_path,
        "argus_v3": S3_BUCKET_PREFIX + reader_path,
    }
    problems = check_manifest_against_metadata(manifest, meta)
    assert any("model_id='20261117205746', expected '20261019111505'" in p for p in problems)
    assert any("model_id='20261019111505', expected '20261117205746'" in p for p in problems)


def test_inventory_digest_code_digests_and_single_checkout(tmp_path: Path) -> None:
    from vesuvius_lab.benchmark import verify_single_checkout

    d1 = inventory_digest([("b", 10, '"etag2"'), ("a", 5, '"etag1"')])
    d2 = inventory_digest([("/a", 5, "etag1"), ("b", 10, "etag2")])
    assert d1 == d2
    assert d1["object_count"] == 2 and d1["total_bytes"] == 15 and len(d1["sha256"]) == 64
    assert d1["sha256"] != inventory_digest([("a", 5, "etag1"), ("b", 11, "etag2")])["sha256"]

    digests = code_file_digests(REPO_ROOT)
    assert "src/vesuvius_lab/metrics.py" in digests
    assert "scripts/colab_blackwell_baseline.py" in digests
    assert all(len(v) == 64 for v in digests.values())

    # Missing required code files must fail instead of returning a partial/empty dict.
    with pytest.raises(FreezeError, match="missing required scoring/inference files"):
        code_file_digests(tmp_path)

    # Split-checkout (runner outside manifest git root) AND untracked .venv site-packages module
    # inside the same checkout must both fail exact tracked-file identity check.
    with pytest.raises(FreezeError, match="does not resolve to the exact tracked files"):
        verify_single_checkout(
            CROSS_SCROLL_V2,
            expected_paths={
                "scripts/colab_blackwell_baseline.py": tmp_path / "foreign_runner.py",
                "src/vesuvius_lab/metrics.py": REPO_ROOT / "src" / "vesuvius_lab" / "metrics.py",
            },
        )
    with pytest.raises(FreezeError, match="does not resolve to the exact tracked files"):
        verify_single_checkout(
            CROSS_SCROLL_V2,
            expected_paths={
                "src/vesuvius_lab/metrics.py": REPO_ROOT
                / ".venv"
                / "Lib"
                / "site-packages"
                / "vesuvius_lab"
                / "metrics.py",
            },
        )


def test_git_freeze_state_detects_modified_code_outside_benchmark_dir(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path / "repo"
    bench = write_benchmark(repo / "configs" / "bench")
    write_freeze(bench)
    (repo / "metrics.py").write_text("x = 1\n", encoding="utf-8")

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-m", "init")

    clean = git_freeze_state(bench)
    assert clean["state"] == "committed" and clean["benchmark_clean"] and clean["repo_clean"]

    # Editing scoring code outside the benchmark directory must break the committed seal.
    (repo / "metrics.py").write_text("x = 2\n", encoding="utf-8")
    dirty = git_freeze_state(bench)
    assert dirty["state"] == "dirty"
    assert dirty["benchmark_clean"] is True
    assert dirty["repo_clean"] is False
    assert "metrics.py" in dirty["detail"]


def test_freeze_verify_cli_enforces_git_state_and_pins(tmp_path: Path) -> None:
    from vesuvius_lab import cli

    bench = write_benchmark(tmp_path / "bench")
    write_freeze(bench)
    # Outside git -> state is unknown -> exit code 2 without --allow-uncommitted.
    assert cli.main(["freeze-verify", str(bench)]) == 2
    assert cli.main(["freeze-verify", str(bench), "--allow-uncommitted"]) == 0
    assert (
        cli.main(
            ["freeze-verify", str(bench), "--allow-uncommitted", "--expected-digest", "0" * 64]
        )
        == 2
    )


def test_git_state_is_unknown_outside_a_repository(tmp_path: Path) -> None:
    bench = write_benchmark(tmp_path / "bench")
    assert git_freeze_state(bench)["state"] in {"unknown", "dirty"}


# --- the committed cross_scroll_v1 benchmark -------------------------------------------------


def test_committed_cross_scroll_v1_freeze_verifies() -> None:
    manifest, freeze = load_frozen_manifest(CROSS_SCROLL_V1)
    assert manifest["benchmark_id"] == freeze["benchmark_id"] == "cross_scroll_v1"
    assert set(freeze["files"]) == {MANIFEST_FILENAME}
    # The committed FREEZE.json is byte-for-byte what a fresh freeze produces.
    on_disk = (CROSS_SCROLL_V1 / FREEZE_FILENAME).read_bytes().replace(b"\r\n", b"\n")
    assert on_disk == (json.dumps(build_freeze(CROSS_SCROLL_V1), indent=2, sort_keys=True) + "\n").encode()


def test_cross_scroll_v1_contents() -> None:
    manifest = load_json_strict(CROSS_SCROLL_V1 / MANIFEST_FILENAME)
    quantitative = manifest["tiers"]["quantitative_never_seen"]["segments"]
    qualitative = manifest["tiers"]["qualitative_first_letters"]["segments"]

    assert {s["sample_id"] for s in quantitative} == {"PHerc0841"}
    assert [s["long_id"].split("-")[0] for s in quantitative] == [
        "20260220213127",
        "20260220214732",
        "20260221022814",
    ]
    for seg in quantitative:
        assert seg["volume_id"] == "20250821151531"
        assert seg["pixel_size_um"] == 9.366 and seg["energy_kev"] == 113.0
        assert "/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr/" in seg["surface_volume_uri"]
        assert seg["labels"]["uri"].endswith("/ink-labels/2.403um-volume-20260319124803/20260918/")
        assert seg["surface_volume_shape_zyx"][0] == 28

    assert [(s["sample_id"], s["long_id"], s["pixel_size_um"], s["energy_kev"]) for s in qualitative] == [
        ("PHerc0343", "20261007213123-concat_w047-w048_R5B2_z9500-11000", 8.64, 116.0),
        ("PHerc0211", "20261028201525-crop1711-lines123-v9", 9.362, 113.0),
        ("PHerc0306B", "20261028110559-w074own_touchup_V5Rc", 8.64, 116.0),
    ]
    assert all("labels" not in s for s in qualitative)
    # Qualitative anchors are exactly the claimed First Letters scrolls; the quantitative holdout
    # is a validation scroll, not a prize target.
    assert {s["sample_id"] for s in qualitative} == CLAIMED_RECENT_FIRST_LETTERS
    assert "PHerc0841" not in FIRST_LETTERS_ELIGIBLE_VOLUMES

    for _, seg in iter_segments(manifest):
        assert seg["surface_volume_uri"].startswith(S3_BUCKET_PREFIX)

    checkpoints = manifest["checkpoints"]
    assert {name: (c["hf_repo"], c["filename"]) for name, c in checkpoints.items()} == {
        "ink_9um": ("scrollprize/ink_9um", "hybrid_3d2d-seed43/step-020000.pth"),
        "reader_v3": ("domenicor046/reader-v3", "reader-v3.pth"),
        "argus_v3": ("ruiconte/argus-v3", "argus-v3.pth"),
        "argus_v3_ik_clean": (
            "l1t-w1n/argus-v3-ik-clean",
            "argus-v3-surface-ft_ik_clean_step12000.pth",
        ),
    }
    assert checkpoints["argus_v3"]["sha256"] == (
        "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"
    )
    assert checkpoints["argus_v3_ik_clean"]["sha256"] == (
        "6d1d0ebe25a4aabad7f434adb5cdc732fd1b1673c763e07a6969229e83617c60"
    )
    for spec in checkpoints.values():
        assert len(spec["revision"]) == 40  # pinned to an immutable Hugging Face commit
        assert spec["sha256"] is not None


def test_cross_scroll_v2_freeze_and_inventories() -> None:
    manifest, freeze = load_frozen_manifest(CROSS_SCROLL_V2)
    assert manifest["benchmark_id"] == freeze["benchmark_id"] == "cross_scroll_v2"
    assert manifest["supersedes"] == "cross_scroll_v1"
    on_disk = (CROSS_SCROLL_V2 / FREEZE_FILENAME).read_bytes().replace(b"\r\n", b"\n")
    assert on_disk == (json.dumps(build_freeze(CROSS_SCROLL_V2), indent=2, sort_keys=True) + "\n").encode()
    assert manifest["negative_controls"]["shifted_z"]["off_sheet"] is False
    assert "protocol_comparison" in manifest
    for tier_name, seg in iter_segments(manifest):
        inv = seg["surface_volume_inventory"]
        assert inv["object_count"] > 0 and inv["total_bytes"] > 0 and len(inv["sha256"]) == 64
        if manifest["tiers"][tier_name].get("requires_labels"):
            assert seg["labels"]["annotated_on"] == "unknown"
            assert seg["labels"]["registration"] == "transferred"
            lb_inv = seg["labels"]["inventory"]
            for key in (
                "inklabels_zarr_json",
                "inklabels_level_2",
                "supervision_zarr_json",
                "supervision_level_2",
            ):
                assert len(lb_inv[key]["sha256"]) == 64
    ik = manifest["checkpoints"]["argus_v3_ik_clean"]
    assert ik["training_ledger"]["trained_sources_count"] == 59
    assert ik["training_ledger"]["held_back_sources_count"] == 5
    assert "PHerc0841" not in ik["training_ledger"]["trained_scrolls"]
    assert "PHerc0343P" in ik["training_ledger"]["held_back_scrolls"]
