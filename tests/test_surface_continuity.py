import numpy as np
import pytest
from scipy import ndimage

from vesuvius_lab.registration import NodeMatch, continuous_cells
from vesuvius_lab.surface_continuity import native_supported_cells


def matched(rows, cols, ok=None):
    unused = np.zeros_like(rows, dtype=float)
    if ok is None:
        ok = np.ones_like(rows, dtype=bool)
    return NodeMatch(rows, cols, unused, unused, ok)


def all_nodes(rows, cols):
    return np.argwhere(np.ones((rows, cols), dtype=bool))


def test_native_support_removes_a_reference_bridge_across_a_missing_column():
    rows, cols = np.indices((3, 4))
    match = matched(rows, cols + (cols >= 2))
    nodes = all_nodes(3, 5)
    split_nodes = nodes[nodes[:, 1] != 2]
    legacy = continuous_cells(match, 4)
    strict = native_supported_cells(match, split_nodes, 4)
    assert (int(legacy.sum()), ndimage.label(legacy)[1]) == (6, 1)
    assert (int(strict.sum()), ndimage.label(strict)[1]) == (4, 2)
    np.testing.assert_array_equal(strict, [[True, False, True], [True, False, True]])
    np.testing.assert_array_equal(native_supported_cells(match, nodes, 4), legacy)
    assert not native_supported_cells(match, nodes, 1)[:, 1].any()


def test_sparse_native_coordinates_without_materializing_distant_empty_canvas():
    rows, cols = np.indices((2, 2))
    offset = np.array([850_000, 120_000])
    match = matched(rows + offset[0], cols + offset[1])
    nearby = all_nodes(2, 2) + offset
    native = np.concatenate((nearby, [[0, 0], [1, 1]]), axis=0)[::-1]
    assert native_supported_cells(match, native, 4).item()
    assert not native_supported_cells(match, native[1:5], 4).item()


def test_requires_native_area_distinct_edges_and_all_supported_corners():
    rows, cols = np.indices((2, 2))
    nodes = all_nodes(3, 3)
    collapsed = matched(rows, np.array([[0, 0], [0, 1]]))
    assert continuous_cells(collapsed, 4).item()
    assert not native_supported_cells(collapsed, nodes, 4).item()
    assert not native_supported_cells(matched(np.zeros_like(rows), cols), nodes, 4).item()
    ok = np.array([[True, True], [True, False]])
    assert not native_supported_cells(matched(rows, cols, ok), nodes, 4).item()
    assert not native_supported_cells(matched(rows, cols), np.empty((0, 2), int), 4).item()


def test_diagonal_footprint_requires_intermediate_native_vertices():
    rows = np.array([[1, 0], [2, 1]])
    cols = np.array([[0, 1], [1, 2]])
    match = matched(rows, cols)
    nodes = all_nodes(3, 3)
    assert native_supported_cells(match, nodes, 2).item()
    assert not native_supported_cells(match, nodes[(nodes != [1, 1]).any(axis=1)], 2).item()


def test_landing_coordinates_must_name_vertices():
    rows, cols = np.indices((2, 2), dtype=float)
    nodes = all_nodes(2, 2)
    assert native_supported_cells(matched(rows, cols), nodes, 4).item()
    with pytest.raises(ValueError, match="integer landing"):
        native_supported_cells(matched(rows + 0.5, cols), nodes, 4)


def test_vertex_only_contact_cannot_join_adjacent_reference_cells():
    rows = np.array([[0, 1, 1], [1, 1, 2]])
    cols = np.array([[0, 1, 2], [0, 1, 2]])
    match = matched(rows, cols)
    native = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 1], [2, 2]])
    assert continuous_cells(match, 4).all()
    assert not native_supported_cells(match, native, 4).any()
