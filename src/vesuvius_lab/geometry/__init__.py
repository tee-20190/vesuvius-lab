"""Pure NumPy/SciPy geometry kernels for scroll column assembly and isometric flattening.

Modules:
- :mod:`vesuvius_lab.geometry.holonomy_solver`: global cycle-holonomy rogue-edge
  excision and strong-relation sheet-switch suspect quarantine.
- :mod:`vesuvius_lab.geometry.arap_flatten`: flip-free ARAP isometric flattening
  (closed-form 2x2 proper-rotation SVD + SuperLU cotangent Laplacian).
"""

from __future__ import annotations

from .arap_flatten import (
    ArapOptions,
    FlattenResult,
    GridMesh,
    GridResample,
    MeshFlattening,
    cotangent_laplacian,
    flatten_mesh,
    flatten_tifxyz,
    grid_mesh,
    grid_uv,
    jacobian_singular_values,
    lscm_uv,
    max_flip_free_step,
    reference_triangles,
    resample_flattening,
    rotations_and_singular_values,
    signed_uv_areas,
    stretch_from_singular_values,
    stretch_statistics,
)
from .holonomy_solver import (
    PRIOR_NODE,
    Umbilicus,
    WindingConfig,
    WindingEdge,
    WindingField,
    WindingSolution,
    estimate_umbilicus,
    node_labels,
    node_name,
    solve_winding,
    winding_field,
    winding_field_from_tifxyz,
)

__all__ = [
    "PRIOR_NODE",
    "ArapOptions",
    "FlattenResult",
    "GridMesh",
    "GridResample",
    "MeshFlattening",
    "Umbilicus",
    "WindingConfig",
    "WindingEdge",
    "WindingField",
    "WindingSolution",
    "cotangent_laplacian",
    "estimate_umbilicus",
    "flatten_mesh",
    "flatten_tifxyz",
    "grid_mesh",
    "grid_uv",
    "jacobian_singular_values",
    "lscm_uv",
    "max_flip_free_step",
    "node_labels",
    "node_name",
    "reference_triangles",
    "resample_flattening",
    "rotations_and_singular_values",
    "signed_uv_areas",
    "solve_winding",
    "stretch_from_singular_values",
    "stretch_statistics",
    "winding_field",
    "winding_field_from_tifxyz",
]
