# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Generation of particles in the cells of a mesh."""

from __future__ import annotations

import typing

import leopart.cpp as _cpp
from leopart.cpp import CellKey

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import numpy.typing as npt

    import dolfinx

__all__ = ["CellKey", "claim_from_global_points", "disc",
           "generate_at_dof_coords", "mesh_fill",
           "random_reference_tetrahedron", "random_reference_triangle"]


def mesh_fill(
        mesh: dolfinx.mesh.Mesh,
        np_per_cell: int | npt.NDArray[np.int32],
        cells: npt.NDArray[np.int32] | None = None,
        seed: int | None = None,
        key: CellKey = CellKey.original_index,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.int32]]:
    """Generate particles at random positions in cells of a mesh.

    A cell's particles depend only on the seed and on the cell's key,
    so a seed gives each cell the same particles, up to rounding,
    whichever other cells are filled; a cell filled twice with one seed
    is given the same particles twice. With `CellKey.original_index`
    the key is the cell's index in the mesh as it was created
    (`mesh.topology.original_cell_index`), and a seed gives each cell
    the same particles however the mesh is partitioned, unless
    refinement created the mesh. With `CellKey.global_index` the key is
    the cell's global index, which every topology has and which
    depends on the partition.

    Args:
        mesh: The mesh.
        np_per_cell: The number of particles in each owned cell, or
            with `cells` an int32 array of the number in each of them.
        cells: The cells to fill, an int32 array. Every owned cell if
            `None`, in which case `np_per_cell` is one number.
        seed: The seed. Without one, each call on each process draws
            its own.
        key: The index of a cell that selects its sequence of points.

    Returns:
        The positions, shape (number of particles, geometric
        dimension), and their cells, an int32 array.

    Raises:
        RuntimeError: With `CellKey.original_index` on a topology
            without original indices, such as a submesh's.
    """
    if cells is None:
        return _cpp.mesh_fill(mesh._cpp_object, np_per_cell, seed, key)
    return _cpp.mesh_fill(mesh._cpp_object, np_per_cell, cells, seed, key)


def generate_at_dof_coords(
        V: dolfinx.fem.FunctionSpace,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.int32]]:
    """Points at the coordinates of the DoFs of a function space in
    every cell. A DoF that cells share gives a point in each of them.

    Args:
        V: The function space.

    Returns:
        The positions, shape (number of points, 3), and their cells, an
        int32 array.
    """
    return _cpp.generate_at_dof_coords(V._cpp_object)


def claim_from_global_points(
        mesh: dolfinx.mesh.Mesh, tree: dolfinx.geometry.BoundingBoxTree,
        x: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Of a global set of points, which every process holds whole,
    those in the owned cells of this process, and their cells. Each
    process creates its particles from the points it is given:

        indices, cells = leopart.generation.claim_from_global_points(
            mesh, tree, x)
        particles = leopart.Particles(mesh.comm, x[indices], cells)

    Every process passes the same points, in the same order. A point at
    a boundary between processes is given to one of them only, that of
    lowest rank, and a point outside the mesh to none. Collective.

    Args:
        mesh: The mesh.
        tree: The mesh's relocation tree of its owned cells
            (`leopart.relocate.create_relocation_trees`).
        x: The points, shape (number of points, up to 3), of the
            mesh's geometry dtype, the same on every process.

    Returns:
        The indices in `x` of the points in this process's owned cells,
        in increasing order, and the cell of each, int32 arrays.
    """
    return _cpp.claim_from_global_points(
        mesh._cpp_object, tree._cpp_object, x)


def disc(centre: Sequence[float], radius: float, spacing: float,
         ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Points that fill a disc, on rings about its centre, and the area
    that each stands for, its share of the area of its ring. The areas
    sum to that of the disc.

    The rings are of equal width, the nearest to `spacing` that divides
    the radius, with the points of each as far apart around it. Each
    ring is turned by a radian from the one inside it.

    Args:
        centre: The two coordinates of the centre.
        radius: The radius.
        spacing: The distance between neighbouring points, about.

    Returns:
        The points, shape (number of points, 2), and the area of each.
    """
    return _cpp.disc(centre, radius, spacing)


def random_reference_triangle(n: int, seed: int) -> npt.NDArray[np.float64]:
    """Points at random positions, uniformly distributed, in the
    reference triangle.

    Args:
        n: The number of points.
        seed: The seed.

    Returns:
        The points, shape (n, 2).
    """
    return _cpp.random_reference_triangle(n, seed)


def random_reference_tetrahedron(
        n: int, seed: int) -> npt.NDArray[np.float64]:
    """Points at random positions, uniformly distributed, in the
    reference tetrahedron.

    Args:
        n: The number of points.
        seed: The seed.

    Returns:
        The points, shape (n, 3).
    """
    return _cpp.random_reference_tetrahedron(n, seed)
