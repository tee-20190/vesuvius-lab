import json
import sys

import numpy as np
import pytest
from PIL import Image

from vesuvius_lab.paired_ink_replay import compare, image_values, main, replay
from vesuvius_lab.storage import sha256_file


def test_replays_original_image_bytes_through_the_entry_point(tmp_path, monkeypatch, capsys):
    # The two coordinates differ only by a fractional pixel. Floor indexing selects distinct
    # intensities, and the mask deliberately leaves a hole between the evaluated positions.
    source = tmp_path / "source.jpg"
    Image.fromarray(np.tile(np.arange(8, dtype=np.uint8) * 32, (8, 1))).save(source, quality=100)
    with Image.open(source) as img:
        data = np.asarray(img).copy()
    source_spec = {
        "cache": source.name,
        "url": "https://example.invalid/source.jpg",
        "bytes": source.stat().st_size,
        "sha256": sha256_file(source),
        "size_xy": [8, 8],
    }
    mask = np.array([[True, False, True], [True, True, False]])
    common = np.array([[True, False, True], [False, True, False]])
    uv = np.array([[0.1, 1.49], [1.1, 1.51], [2.0, 0.0], [3.0, 3.0]])
    y, x = np.floor(uv * 2).astype(int).T
    scores = np.zeros(mask.shape, dtype=np.uint8)
    scores[mask] = data[y, x]
    archive = tmp_path / "samples.npz"
    contents = {
        "valid": mask,
        "common": common,
        "uv": uv,
        "score": scores,
        "row": np.array([0, 2]),
        "col": np.array([0, 6]),
        "truth": np.array([False, True]),
    }
    np.savez(archive, **contents)
    scan = {"image": "source", "uv": "uv", "score": "score", "jpeg_pixels_per_mesh_node": 2}
    pair = tmp_path / "pair.npz"
    np.savez(
        pair,
        common=np.array([True, True, False, True]),
        supervised=np.ones(4, dtype=bool),
        truth=np.array([False, True, False, True]),
        uv=uv,
        score=data[y, x],
    )
    manifest = {
        "evidence_directory": ".",
        "source_cache": ".",
        "evidence_sha256": {archive.name: sha256_file(archive), pair.name: sha256_file(pair)},
        "images": {"source": source_spec},
        "body_control": {"file": archive.name, "image": "source", "downsample": 1},
        "labeled_pair": {"file": pair.name, "scans": [scan, scan]},
        "regions": [
            {
                "name": "window",
                "coordinates": archive.name,
                "geometry": archive.name,
                "footprint_key": "valid",
                "comparison_key": "common",
                "scans": [scan, scan],
            }
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        sys, "argv", ["replay", "--manifest", str(path), "--data-root", str(tmp_path)]
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["body_control_auc"] == 1.0
    assert result["regions"]["window"]["sites"] == 3
    assert result["regions"]["window"]["pearson"] == pytest.approx(1.0)
    assert result["regions"]["window"]["top_one_percent"]["shared"] == 1
    assert result["labeled_pair"]["supervised_auc"] == [1.0, 1.0]
    assert result["labeled_pair"]["supervised_ink"] == 2
    assert result["labeled_pair"]["shared_top_percentile_labeled_ink"] == 1
    assert result["labeled_pair"]["shared_strictly_above_both_cutoffs"] == 0

    scores[0, 0] += 1
    np.savez(archive, **contents)
    with pytest.raises(ValueError, match="evidence SHA-256 mismatch"):
        replay(path, tmp_path)
    manifest["evidence_sha256"][archive.name] = sha256_file(archive)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="source JPEG and archived score differ"):
        replay(path, tmp_path)


def test_source_pixel_index_preserves_the_published_scale_at_a_pixel_boundary():
    with Image.fromarray(np.array([[10, 20, 30]], dtype=np.uint8)) as image:
        below = np.nextafter(2.0, 0.0)
        assert image_values(image, np.array([[0.0, below], [0.0, 2.0]])).tolist() == [20, 30]
        with pytest.raises(ValueError, match="outside the source image"):
            image_values(image, np.array([[0.0, -0.01]]))


def test_constant_and_empty_regions_preserve_ties_and_undefined_correlation():
    ones = np.ones(5, dtype=np.uint8)
    assert compare(ones, ones) == {
        "sites": 5,
        "pearson": None,
        "top_one_percent": {"thresholds": [1, 1], "counts": [5, 5], "shared": 5},
    }
    assert compare(ones[:0], ones[:0]) == {"sites": 0, "pearson": None, "top_one_percent": None}
