# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Particles in the cells of a DOLFINx mesh, and their properties."""

from __future__ import annotations

import typing

import numpy as np

import leopart.cpp as _cpp

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mpi4py import MPI

    import numpy.typing as npt

    import dolfinx
    from leopart.forms import Expression
    from leopart.relocate import PeriodicFacetPairing


class Property:
    """A property of particles, with a value at each particle.

    `Particles.add_property`, `Particles.property` and `Particles.x` create
    it, as a reference to the particles' data and not a copy. Its value
    type is float32, float64, int8, int32 or int64.
    """

    def __init__(self, prop: _cpp.Property_float32 | _cpp.Property_float64
                 | _cpp.Property_int8 | _cpp.Property_int32
                 | _cpp.Property_int64, particles: Particles) -> None:
        """
        Args:
            prop: The C++ property.
            particles: The particles whose property it is.
        """
        self._cpp_object = prop
        self._particles = particles

    @property
    def name(self) -> str:
        """The name of the property"""
        return self._cpp_object.name

    @property
    def value_shape(self) -> Sequence[int]:
        """The shape of a particle's value"""
        return self._cpp_object.value_shape

    @property
    def value_size(self) -> int:
        """The number of components of a particle's value"""
        return self._cpp_object.value_size

    @property
    def array(self) -> npt.NDArray:
        """A view of the values, of shape (number of particles, *value
        shape): that of a property of value shape `()` is one-dimensional,
        so indexing it with one particle gives a copy and
        `array[p:p + 1]` a view. It does not survive adding, deleting or
        relocating particles."""
        data = self._cpp_object.data()
        return data.reshape(data.shape[0], *self.value_shape)

    @array.setter
    def array(self, values: npt.ArrayLike) -> None:
        """Copy values into the property: this is what makes
        `prop.array += values` work."""
        self.array[:] = values

    def interpolate(
            self, u: Expression | Callable[[npt.NDArray], npt.ArrayLike],
    ) -> None:
        """Set the property to an expression, or to a function of the
        position, at each particle.

        A function is called once, as `dolfinx.fem.Function.interpolate`
        calls one, with a copy of the positions of shape (3, number of
        particles), the third row zero for particles with two position
        components. It returns the values, of shape (value size, number
        of particles), a particle's in row-major order, or (*value
        shape, number of particles), or, for a property of value size 1,
        (number of particles,). They are cast to the property's value
        type.

        For an expression, the particles, their properties, the functions
        and the constants are read as they are now. The property may be
        one that the expression reads. Either way, the property may be the
        positions, `particles.x`: a particle's new value depends on
        the values before the call only. Moved particles are not
        relocated.

        Args:
            u: An expression that `leopart.forms.expression` compiled
                for the property's particles, with as many components as
                the property, which are set in row-major order, or a
                function of the positions.

        Raises:
            ValueError: If a function returns values of another size.
            RuntimeError: If, for an expression, the property has another
                number of components or of particles, a property in the
                expression is not of the expression's scalar type, or
                the pull-back of a particle to its cell does not
                converge.
            TypeError: If the property is not of the expression's scalar
                type.
        """
        if not callable(u):
            u._eval(self)
            return
        xp = self._particles.x.array
        x = np.zeros((3, xp.shape[0]), dtype=xp.dtype)
        x[:xp.shape[1]] = xp.T
        self._cpp_object.data()[:] = np.asarray(u(x)).reshape(
            self.value_size, xp.shape[0]).T


class Particles:
    """Particles in the cells of a mesh, with their properties.

    The positions are float32 or float64, and the particles are located
    in meshes of that geometry dtype. They are stored sorted by cell,
    so adding, deleting and relocating particles changes their indices,
    and views of their data do not survive it.
    """

    def __init__(self, comm: MPI.Intracomm, x: npt.NDArray[np.floating],
                 cells: npt.NDArray[np.int32]) -> None:
        """Collective over `comm`.

        Args:
            comm: The communicator over which the particles' global IDs
                are unique.
            x: The positions, shape (number of particles, 2 or 3), of
                dtype float32 or float64.
            cells: The cell of each particle, an int32 array. A particle
                with a negative cell is dropped.
        """
        self._cpp_object = _cpp.Particles(comm, x, cells)

    @classmethod
    def from_points(
            cls, mesh: dolfinx.mesh.Mesh,
            tree: dolfinx.geometry.BoundingBoxTree,
            global_tree: dolfinx.geometry.BoundingBoxTree,
            x: npt.NDArray[np.floating],
            properties: Mapping[str, npt.NDArray] | None = None,
            global_ids: npt.NDArray[np.int64] | None = None,
    ) -> Particles:
        """Particles from points whose cells are not known, with
        properties of them.

        Each process passes points of its own, anywhere in the mesh, and
        each point is passed by one process. So one process may create
        all of them, and the rest pass none:

            x, volume = np.zeros((0, 2)), np.zeros(0)
            if mesh.comm.rank == 0:
                x, volume = leopart.generation.disc((0.5, 0.5), 0.2, 0.01)
            particles = leopart.Particles.from_points(
                mesh, tree, global_tree, x, {"volume": volume})

        Each point is found in the mesh and becomes a particle of the
        process that owns its cell, as `relocate_bbox` finds it, with
        its values. Points outside the mesh are dropped. Collective.

        Args:
            mesh: The mesh, of the geometry dtype of the positions.
            tree: The mesh's relocation tree of its owned cells
                (`leopart.relocate.create_relocation_trees`).
            global_tree: The mesh's global relocation tree.
            x: The positions, shape (number of points, 2 or 3), of dtype
                float32 or float64.
            properties: Properties to create, by their names, and their
                values at the points: C-contiguous arrays of shape
                (number of points, *value shape), whose dtype is the
                property's. Every process passes the same properties,
                in the same order, also a process without points.
            global_ids: The global ID of each point, in place of new
                ones, passed by every process or by none. They must be
                unique over all processes, which is not checked.
                Particles added later are numbered from after the
                largest.

        Returns:
            The particles.
        """
        cpp_cls = (_cpp.Particles_float32 if x.dtype == np.float32
                   else _cpp.Particles_float64)
        particles = cls.__new__(cls)
        particles._cpp_object = cpp_cls.from_points(
            mesh._cpp_object, tree._cpp_object, global_tree._cpp_object, x,
            properties, global_ids)
        return particles

    @property
    def comm(self) -> MPI.Intracomm:
        """The communicator over which global IDs are unique"""
        return self._cpp_object.comm

    @property
    def x(self) -> Property:
        """The positions, as a property"""
        return Property(self._cpp_object.x(), self)

    @property
    def num_particles(self) -> int:
        """The number of particles on this process"""
        return self._cpp_object.num_particles()

    @property
    def num_cells(self) -> int:
        """The number of cells that `cell_offsets` covers"""
        return self._cpp_object.num_cells()

    @property
    def cell_offsets(self) -> npt.NDArray[np.int32]:
        """A read-only view: the particles of cell c are
        `offsets[c]:offsets[c + 1]`. Invalidated when particles are
        added, deleted or relocated."""
        return self._cpp_object.cell_offsets()

    @property
    def particle_to_cell(self) -> npt.NDArray[np.int32]:
        """A read-only view of the cell of each particle. Invalidated
        when particles are added, deleted or relocated."""
        return self._cpp_object.particle_to_cell()

    @property
    def global_ids(self) -> npt.NDArray[np.int64]:
        """A read-only view of the global ID of each particle, unique
        over `comm` and kept by the particle when it is sorted or sent
        to another process. Invalidated when particles are added,
        deleted or relocated."""
        return self._cpp_object.global_ids()

    def add_property(self, name: str, shape: Sequence[int],
                     dtype: npt.DTypeLike | None = None) -> Property:
        """Add a property, with its values zero.

        Args:
            name: The name of the property.
            shape: The shape of a particle's value, `()` for a scalar.
            dtype: The value type of the property, one of those of `Property`.
                That of the positions if `None`.

        Returns:
            The property.
        """
        self._cpp_object.add_property(name, shape, dtype)
        return self.property(name)

    def property(self, name: str) -> Property:
        """The property with the given name.

        It stays valid when properties are added, but views of its data do
        not survive adding, deleting or relocating particles.
        """
        return Property(self._cpp_object.property(name), self)

    def property_exists(self, name: str) -> bool:
        """Whether there is a property with the given name"""
        return self._cpp_object.property_exists(name)

    def add_particles(
            self, x: npt.NDArray[np.floating], cells: npt.NDArray[np.int32],
            values: Mapping[str, npt.NDArray] | None = None,
    ) -> npt.NDArray[np.int32]:
        """Add particles. Changes the indices of existing particles.

        Collective: every process calls it, possibly with no particles.

        Args:
            x: The positions, shape (number of new particles, the value
                size of `x`), of the dtype of the positions.
            cells: The cell of each new particle, an int32 array.
            values: The new particles' values of properties, by the properties'
                names: C-contiguous arrays of the property's dtype and of
                shape (number of new particles, *value shape). Properties
                not named are zero.

        Returns:
            The indices of the new particles.
        """
        return self._cpp_object.add_particles(x, cells, values)

    def delete_particles(self, pidxs: npt.NDArray[np.int32]) -> None:
        """Delete particles. Changes the indices of the remaining
        particles.

        Args:
            pidxs: The indices of the particles to delete, an int32
                array.
        """
        self._cpp_object.delete_particles(pidxs)

    def relocate(
            self, mesh: dolfinx.mesh.Mesh,
            tree: dolfinx.geometry.BoundingBoxTree,
            global_tree: dolfinx.geometry.BoundingBoxTree,
            pidxs: npt.NDArray[np.int32] | None = None, *,
            periodic: PeriodicFacetPairing | None = None,
            translated_properties: Sequence[str] = (),
            stop_facets: npt.NDArray[np.int32] | None = None) -> int:
        """Relocate particles after their positions changed, walking
        from each particle's cell through neighbouring cells.

        Particles whose walk ends in a ghost cell are handed over to the
        process that owns it, and those whose walk fails fall back to
        `relocate_bbox`, with the trees. Collective.

        With `periodic`, a walk leaving the mesh through a periodic
        facet is translated and goes on from the cell beyond the paired
        facet, on whichever process owns it. Only walks cross periodic
        facets: a particle falling back to `relocate_bbox` is deleted
        if it is outside the mesh.

        With `stop_facets`, a particle whose walk leaves the mesh
        through one of them is not deleted: it stops in the facet's
        cell, at the point of the cell nearest to it in the cell's
        reference coordinates, keeping its data. That point is on the
        cell's boundary, but on a skewed cell is not the nearest in
        space, nor where the particle's path crossed the facet. The
        global search comes first, so a particle it finds in the mesh
        goes there, and every particle reaching a stop facet counts as
        fallen back. Only walks stop: a particle outside the mesh whose
        walk failed otherwise is deleted, e.g. by moving more than a
        walk allows, or where a non-affine pull-back did not converge,
        as is one whose walk left this process's cells through the
        process boundary of a mesh without ghost cells. A stopped
        particle does not slide along the boundary: while each move
        takes it further beyond the stop facet than beyond its cell's
        other facets, it gets no further than that cell's corner. A
        facet of `periodic` is periodic even if also in `stop_facets`.

        Args:
            mesh: The mesh, of the geometry dtype of the positions.
            tree: The bounding-box tree of the mesh's owned cells, as
                `leopart.relocate.create_relocation_trees` creates it.
                Relocation does not build or check the trees.
            global_tree: The tree of the processes, likewise.
            pidxs: The indices of the particles to relocate, an int32
                array. Every particle if `None`.
            periodic: Periodic boundaries of the mesh.
            translated_properties: The names of properties, of the dtype and
                value shape of the positions, that are translated with
                the positions at a periodic facet. Ignored without
                `periodic`.
            stop_facets: Exterior facets of owned cells, a sorted int32
                array of local indices; others have no effect. Nothing
                checks that it is sorted.

        Returns:
            The number of particles that fell back on this process.

        Raises:
            ValueError: On a mesh that the walk does not support: with
                a geometric dimension above the topological, where
                `relocate_bbox` is used instead, or with more than one
                cell type; and with `stop_facets` on a mesh of
                pyramids.
        """
        args = (mesh._cpp_object, tree._cpp_object, global_tree._cpp_object)
        if pidxs is not None:
            args = (*args, pidxs)
        return self._cpp_object.relocate(
            *args,
            periodic=None if periodic is None else periodic._cpp_object,
            translated_properties=list(translated_properties),
            stop_facets=stop_facets)

    def relocate_bbox(
            self, mesh: dolfinx.mesh.Mesh,
            tree: dolfinx.geometry.BoundingBoxTree,
            global_tree: dolfinx.geometry.BoundingBoxTree,
            pidxs: npt.NDArray[np.int32] | None = None) -> None:
        """Relocate particles by searching bounding-box trees.
        Collective.

        Args:
            mesh: The mesh, of the geometry dtype of the positions.
            tree: A bounding-box tree of the owned cells of the mesh,
                and no others, as it is now, its boxes padded by at
                least `leopart.relocate.containment_padding(mesh)`, as
                `leopart.relocate.create_relocation_trees` creates it.
                Relocation does not build or check the trees.
            global_tree: `tree.create_global_tree(mesh.comm)`.
            pidxs: The indices of the particles to relocate, an int32
                array. Every particle if `None`.
        """
        args = (mesh._cpp_object, tree._cpp_object, global_tree._cpp_object)
        if pidxs is not None:
            args = (*args, pidxs)
        self._cpp_object.relocate_bbox(*args)

    def relocate_bbox_on_proc(
            self, mesh: dolfinx.mesh.Mesh,
            tree: dolfinx.geometry.BoundingBoxTree,
            pidxs: npt.NDArray[np.int32]) -> None:
        """As `relocate_bbox`, on this process alone, searching `tree`
        only. Not collective.

        Args:
            mesh: The mesh.
            tree: The bounding-box tree of the mesh's owned cells.
            pidxs: The indices of the particles to relocate, an int32
                array.
        """
        self._cpp_object.relocate_bbox_on_proc(
            mesh._cpp_object, tree._cpp_object, pidxs)

    def drop_search_neighbourhood(self) -> None:
        """Drop the communicator that `relocate_bbox` keeps over the
        processes particles were sent between, which only gains
        processes otherwise; the next call builds one over the
        processes it sends between alone.

        For use after sending particles further than they will usually
        go, e.g. after relocating particles created on one process, and
        required before relocating on a mesh with another communicator.
        Communicates nothing. A process keeps the processes that did
        not call this and still reach it, so call it on every process
        to drop them all.
        """
        self._cpp_object.drop_search_neighbourhood()

    def relocate_refined(self, mesh: dolfinx.mesh.Mesh,
                         parent_cell: npt.NDArray[np.int32]) -> None:
        """Relocate every particle into the cells of a mesh refined
        from the mesh that the particles are in, testing each particle
        only against the children of its cell. Collective.

        A particle in no child is assigned to the child it is least far
        outside, in the child's reference coordinates, so none is
        deleted or sent to another process. The tolerance is relative
        to cell size, so a particle kept just outside the domain may be
        deleted by the next relocation on the mesh. Create the
        relocation trees of the mesh before relocating on it.

        Args:
            mesh: The refined mesh, as `dolfinx.mesh.refine` returns it
                with its default partitioner, the particles being in
                their owned cells of the coarse mesh. Not checked.
            parent_cell: The parent of each cell of the refined mesh, as
                `dolfinx.mesh.refine` returns it, an int32 array. Not
                checked.
        """
        self._cpp_object.relocate_refined(mesh._cpp_object, parent_cell)
