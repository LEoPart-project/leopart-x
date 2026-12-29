# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""What relocation of particles in a mesh needs besides the particles
(see `leopart.Particles.relocate`): the mesh's bounding-box trees, and
its periodic boundaries."""

from __future__ import annotations

import typing

import dolfinx
import leopart.cpp as _cpp

if typing.TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


def containment_padding(mesh: dolfinx.mesh.Mesh) -> float:
    """The least padding of the boxes of a bounding-box tree of a
    mesh's cells for relocation: the distance from a cell within which
    relocation may treat a point as inside it.

    `create_relocation_trees` uses it; use it to build trees otherwise.
    Not collective.

    Args:
        mesh: The mesh.
    """
    return _cpp.containment_padding(mesh._cpp_object)


def create_relocation_trees(mesh: dolfinx.mesh.Mesh) -> tuple[
        dolfinx.geometry.BoundingBoxTree, dolfinx.geometry.BoundingBoxTree]:
    """Create the bounding-box trees that relocation and
    `leopart.advect.RungeKutta` search.

    Relocation finds the processes that may contain a point in the
    global tree, of one box per process around all its owned cells, and
    each of them the cells that may contain it in its tree, of a box
    per owned cell. It never builds the trees itself, so that building
    them is an explicit cost, paid once per mesh.

    The trees must be built in a particular way, which relocation does
    not check and which the defaults of `dolfinx.geometry.bb_tree` are
    not: of owned cells only, since a tree that includes ghost cells
    lets two processes both keep a particle, duplicating it; and with
    each box padded by at least `containment_padding(mesh)`, since with
    less, particles near the boundaries of cells may be lost. This
    function builds them so.

    The trees are of the mesh as it is now: create them again after
    moving the mesh's nodes or replacing the mesh. Collective over the
    mesh's communicator.

    Args:
        mesh: The mesh.

    Returns:
        The tree of the owned cells and the global tree.
    """
    tree, global_tree = _cpp.create_relocation_trees(mesh._cpp_object)
    return (dolfinx.geometry.BoundingBoxTree(tree),
            dolfinx.geometry.BoundingBoxTree(global_tree))


def create_bbox_pointcloud(
        x: npt.NDArray[np.float64],
        indices: npt.NDArray[np.int32]) -> dolfinx.geometry.BoundingBoxTree:
    """A bounding-box tree of points, each a leaf.

    Args:
        x: The points, shape (number of points, 3), float64.
        indices: The index that identifies each point's leaf, an int32
            array.
    """
    return dolfinx.geometry.BoundingBoxTree(
        _cpp.create_bbox_pointcloud(x, indices))


class PeriodicFacetPairing:
    """Periodic boundaries of a mesh for relocation and
    `leopart.advect.RungeKutta`: exterior facets, each with a
    translation. A walk leaving an owned cell through one is translated
    and goes on from the cell beyond the paired facet, on whichever
    process owns it.

    The pairing is of the mesh as it is now: create it again, after the
    trees, when the mesh moves or is replaced.
    """

    def __init__(
            self, mesh: dolfinx.mesh.Mesh,
            tree: dolfinx.geometry.BoundingBoxTree,
            global_tree: dolfinx.geometry.BoundingBoxTree,
            facets: npt.NDArray[np.int32],
            translations: npt.NDArray[np.floating]) -> None:
        """Collective.

        Args:
            mesh: The mesh.
            tree: The mesh's relocation tree of its owned cells
                (`create_relocation_trees`), searched for each facet's
                translated midpoint.
            global_tree: The mesh's global relocation tree.
            facets: Exterior facets of the mesh, an int32 array of local
                indices, e.g. from
                `dolfinx.mesh.locate_entities_boundary`. Give both
                sides of a periodic boundary.
            translations: How a particle leaving through each facet is
                moved, shape (number of facets, geometric dimension),
                of the mesh's geometry dtype: e.g. (-1, 0) on x = 1 and
                (1, 0) on x = 0 for a unit square periodic in x.
        """
        self._cpp_object = _cpp.PeriodicFacetPairing(
            mesh._cpp_object, tree._cpp_object, global_tree._cpp_object,
            facets, translations)

    @property
    def facets(self) -> npt.NDArray[np.int32]:
        """A read-only view of the periodic facets of owned cells,
        sorted: those a walk can cross."""
        return self._cpp_object.facets()
