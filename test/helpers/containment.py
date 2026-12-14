# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Relocation's containment test, recomputed in float64, for tests to
check which cell relocation assigns a particle to."""

import numpy as np

import basix
import dolfinx

# Distance in a cell's reference coordinates within which relocation,
# walking or searching bounding boxes, treats a point as inside the
# reference cell (walk::reference_tol)
REFERENCE_TOL = 1e-6

# Error of relocation's pull-back to reference coordinates, computed in
# the dtype of the mesh, against the float64 pull-back here: rounding in
# the inverse Jacobian and in the point relative to the cell, with
# reference coordinates of order one. In float32 it exceeds
# REFERENCE_TOL, so containment_tol does not pin the tolerance down;
# test_relocate_tolerance_is_relative_to_cell_size does.
PULL_BACK_ROUNDING = {dtype: 16 * np.finfo(dtype).eps
                      for dtype in (np.float32, np.float64)}


def containment_tol(mesh):
    """Largest reference_distance of a point that relocation may have
    treated as inside a cell of the mesh."""
    return REFERENCE_TOL + PULL_BACK_ROUNDING[mesh.geometry.x.dtype.type]


def reference_coordinates(mesh, cells, x):
    """Reference coordinates of each point, pulled back to the given
    local cell in float64.

    x has a row per point, of at least gdim components."""
    tdim, gdim = mesh.topology.dim, mesh.geometry.dim
    cmap = mesh.geometry.cmaps[0]
    cmap64 = dolfinx.fem.coordinate_element(
        mesh.topology.cell_type, cmap.degree,
        basix.LagrangeVariant(cmap.variant), dtype=np.float64)
    dofmap = mesh.geometry.dofmaps[0]

    cells = np.asarray(cells)
    x = np.asarray(x, dtype=np.float64)[:, :gdim]
    X = np.empty((x.shape[0], tdim))
    for c in np.unique(cells):
        in_c = cells == c
        nodes = mesh.geometry.x[dofmap[c], :gdim].astype(np.float64)
        X[in_c] = cmap64.pull_back(x[in_c] - nodes[0], nodes - nodes[0])
    return X


def reference_distance(mesh, cells, x):
    """Largest signed distance, in reference coordinates, of each point
    beyond the facets of the reference cell, pulled back to the given
    local cell in float64. At most REFERENCE_TOL if relocation treats
    the point as inside the cell.

    x has a row per point, of at least gdim components."""
    tdim = mesh.topology.dim
    ctype = basix.CellType[mesh.topology.cell_type.name]
    normals = basix.cell.facet_outward_normals(ctype)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    vertices = basix.geometry(ctype)
    facet_vertex = vertices[[f[0] for f in basix.topology(ctype)[tdim - 1]]]
    offsets = np.sum(normals * facet_vertex, axis=1)

    X = reference_coordinates(mesh, cells, x)
    return np.max(X @ normals.T - offsets, axis=1)
