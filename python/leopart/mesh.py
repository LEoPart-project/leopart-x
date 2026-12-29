# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Meshes for discretisations whose velocity is divergence free at
every point, which carries particles without changing their volume."""

from __future__ import annotations

import typing

import numpy as np

import basix.ufl
import dolfinx

if typing.TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["barycentric_split"]


def barycentric_split(
        mesh: dolfinx.mesh.Mesh,
        partitioner: Callable | None = None,
) -> dolfinx.mesh.Mesh:
    """Split each cell of a mesh of triangles or tetrahedra at its
    centroid, into three triangles or four tetrahedra.

    On the split mesh the Scott-Vogelius pair, continuous Lagrange
    velocity of degree k with discontinuous Lagrange pressure of degree
    k - 1, is stable for k at least the dimension of the cells, and its
    velocity is divergence free at every point.

    The cells of the split mesh are partitioned anew, so a cell's
    pieces may belong to different processes.

    Args:
        mesh: A mesh of triangles in two dimensions or tetrahedra in
            three, with straight edges (geometry of degree one).
        partitioner: The partitioner of the cells of the split mesh, as
            `dolfinx.mesh.create_mesh` takes it. Without one, each
            process is given the cells across the facets of its own as
            ghosts, which lets particles be handed from process to
            process directly.

    Returns:
        The split mesh, on the communicator of `mesh` and with its
        floating point type.
    """
    cell_type = mesh.topology.cell_type
    if cell_type not in (dolfinx.mesh.CellType.triangle,
                         dolfinx.mesh.CellType.tetrahedron):
        msg = f"Cannot split cells of type {cell_type.name}"
        raise ValueError(msg)
    if mesh.topology.dim != mesh.geometry.dim:
        msg = (f"Cannot split cells of dimension {mesh.topology.dim} "
               f"in {mesh.geometry.dim} dimensions")
        raise ValueError(msg)
    if mesh.geometry.cmaps[0].degree != 1:
        msg = "Cannot split cells with geometry of degree greater than one"
        raise ValueError(msg)

    tdim = mesh.topology.dim
    gdim = mesh.geometry.dim
    cell_map = mesh.topology.index_map(tdim)
    node_map = mesh.geometry.index_map()
    num_cells = cell_map.size_local
    num_nodes = node_map.size_local

    # Each process numbers the nodes it owns and then the centroids of
    # its cells, so a node's index grows by the number of cells of the
    # processes before its owner
    cell_offsets = np.cumsum([0, *mesh.comm.allgather(num_cells)])
    cell_offset = cell_offsets[mesh.comm.rank]
    shift = np.full(num_nodes + node_map.num_ghosts, cell_offset)
    shift[num_nodes:] = cell_offsets[node_map.owners]
    nodes = shift + node_map.local_to_global(
        np.arange(len(shift), dtype=np.int32))
    centroids = (node_map.local_range[1] + cell_offset
                 + np.arange(num_cells))

    # A piece is the cell with one vertex moved to the centroid
    dofmap = mesh.geometry.dofmaps[0][:num_cells]
    vertices = nodes[dofmap]
    cells = np.tile(vertices, (tdim + 1, 1))
    for i in range(tdim + 1):
        cells[i * num_cells:(i + 1) * num_cells, i] = centroids

    x = mesh.geometry.x
    x = np.vstack([x[:num_nodes, :gdim], x[dofmap].mean(axis=1)[:, :gdim]])

    if partitioner is None:
        partitioner = dolfinx.mesh.create_cell_partitioner(
            dolfinx.mesh.GhostMode.shared_facet, 2)
    element = basix.ufl.element(
        "Lagrange", mesh.basix_cell(), 1, shape=(gdim,), dtype=x.dtype)
    return dolfinx.mesh.create_mesh(
        mesh.comm, cells, element, x, partitioner=partitioner)
