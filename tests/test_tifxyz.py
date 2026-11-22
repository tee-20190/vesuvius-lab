"""tifxyz I/O, receipt-bound reloading and per-pixel geometry."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from synthetic import cylinder_mesh, make_mesh, plane_mesh

from vesuvius_lab import tifxyz


def test_float_tiff_round_trip_is_bit_exact(tmp_path):
    grid = np.array([[1.5, -1.0, 20973.123], [np.float32(1e-7), 0.0, 6620.999]], dtype=np.float32)
    tifxyz.write_float_tiff(tmp_path / "x.tif", grid)
    assert tifxyz.read_float_tiff(tmp_path / "x.tif").tobytes() == grid.tobytes()


def test_non_float_tiff_is_refused(tmp_path):
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(tmp_path / "x.tif", format="TIFF")
    with pytest.raises(tifxyz.TifxyzError, match="32-bit float"):
        tifxyz.read_float_tiff(tmp_path / "x.tif")


def test_write_then_read_preserves_mesh_validity_and_quality(tmp_path):
    valid = np.ones((6, 7), dtype=bool)
    valid[2, 3] = valid[0, 0] = False
    mesh = plane_mesh(6, 7, 16)
    mesh = make_mesh(mesh.xyz, 16, valid=valid, sample="PHerc0139", scan="20250728140407")
    quality = mesh.quality.copy()
    quality[4, 4] = tifxyz.QUALITY_INTERPOLATED
    mesh = tifxyz.Tifxyz(mesh.xyz, mesh.valid, mesh.stride, mesh.meta, quality)
    hashes = tifxyz.write_tifxyz(tmp_path / "piece", mesh)
    assert sorted(hashes) == ["meta.json", "quality.npy", "valid.npy", "x.tif", "y.tif", "z.tif"]
    loaded = tifxyz.read_tifxyz(tmp_path / "piece", require_quality=True)
    assert np.array_equal(loaded.valid, valid)
    assert np.array_equal(loaded.quality, quality)
    assert loaded.quality[4, 4] == tifxyz.QUALITY_INTERPOLATED and loaded.quality[0, 0] == 0
    assert np.array_equal(loaded.xyz, mesh.xyz) and (loaded.xyz[:, ~valid] == -1).all()
    assert loaded.stride == 16.0 and loaded.meta["scan"] == "20250728140407"
    assert tifxyz.content_sha256(loaded) == tifxyz.content_sha256(mesh)


def test_refuses_to_overwrite_an_existing_mesh_folder(tmp_path):
    mesh = plane_mesh(3, 3, 16)
    tifxyz.write_tifxyz(tmp_path / "piece", mesh)
    with pytest.raises(FileExistsError):
        tifxyz.write_tifxyz(tmp_path / "piece", mesh)


def test_load_verified_requires_the_exact_recorded_files(tmp_path):
    mesh = plane_mesh(5, 5, 16)
    hashes = tifxyz.write_tifxyz(tmp_path / "piece", mesh)
    verified = tifxyz.load_verified(tmp_path / "piece", hashes)
    assert verified.content_sha256 == tifxyz.content_sha256(mesh)
    assert verified.file_sha256 == hashes

    # A mesh changed after its receipt was written (the hidden mutation the receipt exists to stop).
    moved = mesh.xyz.copy()
    moved[0, 2, 2] += 0.5
    tifxyz.write_float_tiff(tmp_path / "piece" / "x.tif", moved[0])
    with pytest.raises(tifxyz.TifxyzError, match="x.tif"):
        tifxyz.load_verified(tmp_path / "piece", hashes)
    tifxyz.write_float_tiff(tmp_path / "piece" / "x.tif", mesh.xyz[0])
    tifxyz.load_verified(tmp_path / "piece", hashes)

    (tmp_path / "piece" / "extra.npy").write_bytes(b"x")
    with pytest.raises(tifxyz.TifxyzError, match="extra.npy"):
        tifxyz.load_verified(tmp_path / "piece", hashes)
    (tmp_path / "piece" / "extra.npy").unlink()
    (tmp_path / "piece" / "valid.npy").unlink()
    with pytest.raises(tifxyz.TifxyzError, match="valid.npy"):
        tifxyz.load_verified(tmp_path / "piece", hashes)


def test_read_rejects_inconsistent_folders(tmp_path):
    mesh = plane_mesh(4, 4, 16)
    folder = tmp_path / "piece"
    tifxyz.write_tifxyz(folder, mesh)

    quality = mesh.quality.copy()
    quality[1, 1] = tifxyz.QUALITY_UNKNOWN  # claims a node is unknown while its position is set
    np.save(folder / "quality.npy", quality)
    with pytest.raises(tifxyz.TifxyzError, match=r"quality\.npy disagrees"):
        tifxyz.read_tifxyz(folder)
    np.save(folder / "quality.npy", np.full((4, 4), 7, dtype=np.uint8))
    with pytest.raises(tifxyz.TifxyzError, match="codes outside"):
        tifxyz.read_tifxyz(folder)
    np.save(folder / "quality.npy", mesh.quality)

    np.save(folder / "valid.npy", np.zeros((4, 4), dtype=bool))
    with pytest.raises(tifxyz.TifxyzError, match=r"valid\.npy disagrees"):
        tifxyz.read_tifxyz(folder)
    np.save(folder / "valid.npy", mesh.valid)

    tifxyz.write_float_tiff(folder / "y.tif", np.zeros((4, 5), dtype=np.float32))
    with pytest.raises(tifxyz.TifxyzError, match="differ in shape"):
        tifxyz.read_tifxyz(folder)


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ({"format": "obj", "scale": [0.0625, 0.0625]}, "format"),
        ({"format": "tifxyz", "scale": [0.0625, 0.05]}, "isotropic"),
        ({"format": "tifxyz", "scale": [0.0625]}, "scale must be"),
        ({"format": "tifxyz", "scale": [0.0625, 0.0625], "stride": 20}, "disagrees"),
    ],
)
def test_read_rejects_bad_meta(tmp_path, meta, message):
    folder = tmp_path / "piece"
    tifxyz.write_tifxyz(folder, plane_mesh(3, 3, 16))
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(tifxyz.TifxyzError, match=message):
        tifxyz.read_tifxyz(folder)


def test_stride_snaps_the_published_float32_scale():
    # The published w040 mesh stores scale = float32(0.05).
    assert tifxyz.stride_of({"scale": [0.05000000074505806, 0.05000000074505806]}) == 20.0
    assert tifxyz.stride_of({"scale": [0.0625, 0.0625], "stride": 16}) == 16.0


def test_quality_required_when_asked(tmp_path):
    folder = tmp_path / "piece"
    tifxyz.write_tifxyz(folder, plane_mesh(3, 3, 16))
    (folder / "quality.npy").unlink()
    assert tifxyz.read_tifxyz(folder).quality is None
    with pytest.raises(tifxyz.TifxyzError, match="required"):
        tifxyz.read_tifxyz(folder, require_quality=True)


def test_node_tangents_are_central_inside_and_one_sided_at_holes_and_edges():
    mesh = plane_mesh(6, 6, 16)
    valid = mesh.valid.copy()
    valid[3, 3] = False
    holed = make_mesh(mesh.xyz, 16, valid=valid)
    t_row, t_col, known = tifxyz.node_tangents(holed.xyz, holed.valid)
    assert known.sum() == 35 and not known[3, 3]
    # rows run along +z, columns along +y, one stride per grid step, everywhere it is known
    assert np.allclose(t_row[:, known].T, [0, 0, 16]) and np.allclose(t_col[:, known].T, [0, 16, 0])

    lonely = np.zeros((6, 6), dtype=bool)
    lonely[2, 2] = lonely[2, 3] = True  # a neighbour along the row axis only
    _, _, known = tifxyz.node_tangents(mesh.xyz, lonely)
    assert not known.any()


@pytest.mark.parametrize(("convention", "sign", "expected_x"), [
    ("row_cross_col", 1, -1.0),
    ("col_cross_row", 1, 1.0),
    ("row_cross_col", -1, 1.0),
])
def test_pixel_surface_normals_follow_the_named_convention(convention, sign, expected_x):
    mesh = plane_mesh(5, 5, 16)
    patch = tifxyz.pixel_surface(
        mesh, (0, 65), (0, 65), normal_convention=convention, pixel_convention="node", normal_sign=sign
    )
    assert patch.valid.all() and patch.points.shape == (3, 65, 65)
    assert np.allclose(patch.normals[0], expected_x) and np.allclose(patch.normals[1:], 0.0)
    # node convention: pixel (r, c) sits r voxels along z and c voxels along y from the origin node
    assert np.allclose(patch.points[2, :, 0], 30 + np.arange(65))
    assert np.allclose(patch.points[1, 0, :], 20 + np.arange(65))


def test_center_convention_shifts_pixels_by_half_a_voxel():
    mesh = plane_mesh(5, 5, 16)
    kwargs = {"normal_convention": "row_cross_col"}
    node = tifxyz.pixel_surface(mesh, (0, 8), (0, 8), pixel_convention="node", **kwargs)
    center = tifxyz.pixel_surface(mesh, (0, 8), (0, 8), pixel_convention="center", **kwargs)
    assert np.allclose(center.points[2] - node.points[2], 0.5)
    assert np.allclose(center.points[1] - node.points[1], 0.5)
    # node convention reaches the last node; centre convention would step past it
    assert tifxyz.pixel_surface(mesh, (64, 65), (0, 1), pixel_convention="node", **kwargs).valid.all()
    with pytest.raises(ValueError, match="leave the grid"):
        tifxyz.pixel_surface(mesh, (64, 65), (0, 1), pixel_convention="center", **kwargs)
    with pytest.raises(ValueError, match="pixel convention"):
        tifxyz.pixel_surface(mesh, (0, 1), (0, 1), pixel_convention="corner", **kwargs)


def test_pixel_surface_masks_every_cell_touching_a_hole():
    mesh = plane_mesh(6, 6, 16)
    valid = mesh.valid.copy()
    valid[2, 2] = False
    patch = tifxyz.pixel_surface(
        make_mesh(mesh.xyz, 16, valid=valid), (0, 81), (0, 81),
        normal_convention="row_cross_col", pixel_convention="node",
    )
    # the four cells around node (2, 2) are rows/cols [16, 48); the far corner pixel stays valid
    assert not patch.valid[17:48, 17:48].any()
    assert patch.valid[0:16, 0:16].all() and patch.valid[49:, 49:].all()
    assert (patch.points[:, ~patch.valid] == 0).all() and (patch.normals[:, ~patch.valid] == 0).all()


def test_cylinder_normals_point_at_the_axis():
    mesh = cylinder_mesh(200.0, 16, 6, 12)
    patch = tifxyz.pixel_surface(
        mesh, (0, 81), (0, 161), normal_convention="row_cross_col", pixel_convention="node"
    )
    inward = np.array([300.0, 300.0])[:, None, None] - patch.points[:2]
    inward /= np.linalg.norm(inward, axis=0)
    assert ((patch.normals[:2] * inward).sum(axis=0) > 0.999).all()
    assert np.abs(patch.normals[2]).max() < 1e-6
    assert np.allclose(np.linalg.norm(patch.normals, axis=0), 1.0, atol=1e-6)


def test_pillow_reads_what_tifffile_writes(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    grid = np.linspace(-1, 9000, 35, dtype=np.float32).reshape(5, 7)
    tifffile.imwrite(tmp_path / "x.tif", grid)
    assert tifxyz.read_float_tiff(tmp_path / "x.tif").tobytes() == grid.tobytes()


def test_upstream_meta_with_nan_statistics_still_loads_but_duplicate_keys_do_not(tmp_path):
    folder = tmp_path / "piece"
    tifxyz.write_tifxyz(folder, plane_mesh(3, 3, 16))
    # HerculeX writes meta.json with plain json.dumps, which emits NaN for an uncomputable statistic.
    (folder / "meta.json").write_text(
        '{"format": "tifxyz", "scale": [0.0625, 0.0625], "stride": 16, "isometry": {"jitter": NaN}}', encoding="utf-8"
    )
    loaded = tifxyz.read_tifxyz(folder)
    assert loaded.stride == 16.0 and loaded.meta["isometry"]["jitter"] != loaded.meta["isometry"]["jitter"]
    (folder / "meta.json").write_text('{"format": "tifxyz", "scale": [0.0625, 0.0625], "scale": [0.05, 0.05]}', encoding="utf-8")
    with pytest.raises(tifxyz.TifxyzError, match="duplicate JSON key"):
        tifxyz.read_tifxyz(folder)
    (folder / "meta.json").write_text("not json", encoding="utf-8")
    with pytest.raises(tifxyz.TifxyzError, match="unreadable meta.json"):
        tifxyz.read_tifxyz(folder)


def test_locked_pixels_are_those_on_cells_with_four_locked_nodes():
    mesh = plane_mesh(4, 5, 10)
    mesh.quality[1, 2] = tifxyz.QUALITY_INTERPOLATED
    locked = tifxyz.locked_pixels(mesh, (0, 30), (0, 40), pixel_convention="node")
    # the four cells around node (1, 2) lose their lock: pixel rows 0..19, columns 10..29
    assert locked.shape == (30, 40) and not locked[:20, 10:30].any()
    assert locked[20:].all() and locked[:, :10].all() and locked[:, 30:].all()
    # with pixels at their centres the same cells cover the same pixels
    assert np.array_equal(tifxyz.locked_pixels(mesh, (0, 30), (0, 40), pixel_convention="center"), locked)
    bare = tifxyz.Tifxyz(mesh.xyz, mesh.valid, mesh.stride, mesh.meta)
    with pytest.raises(tifxyz.TifxyzError, match="no quality.npy"):
        tifxyz.locked_pixels(bare, (0, 30), (0, 40), pixel_convention="node")
