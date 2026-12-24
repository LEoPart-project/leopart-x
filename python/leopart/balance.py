# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""The number of particles in each cell of a mesh."""

from __future__ import annotations

import typing

import leopart.cpp as _cpp
from leopart.generation import CellKey

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import numpy.typing as npt

    import dolfinx
    from leopart.particles import Particles


def particles_per_cell(
        particles: Particles, mesh: dolfinx.mesh.Mesh, np_min: int,
        np_max: int,
        functions: Sequence[tuple[str, dolfinx.fem.Function]] = (),
        key: CellKey = CellKey.original_index) -> tuple[int, int]:
    """Bound the number of particles in each owned cell of a mesh.

    A cell holding fewer than `np_min` is made up to `np_min` with
    particles at random positions, as an unseeded
    `leopart.generation.mesh_fill` with this key gives them. A cell
    holding more than `np_max` is cut down to `np_max` by deleting
    particles evenly spaced through its range of indices.

    Relocate the particles first. Changes particle indices. Collective.

    Args:
        particles: The particles.
        mesh: The mesh that they are in.
        np_min: The least number of particles in a cell.
        np_max: The greatest number of particles in a cell, at least
            `np_min`.
        functions: Pairs of a property's name and a function: a new
            particle's datum of the property is the function at the
            particle. Its data of properties not listed are zero.
        key: The index of a cell that selects its sequence of points.

    Returns:
        The numbers of particles deleted and added on this process.
    """
    return _cpp.balance_particles_per_cell(
        particles._cpp_object, mesh._cpp_object, np_min, np_max,
        [(name, f._cpp_object) for name, f in functions], key)


def find_deficient_cells(f: dolfinx.fem.Function,
                         particles: Particles) -> npt.NDArray[np.int32]:
    """The cells that hold fewer particles than their DoFs of a
    function's space, in which the cell-local l_2 projection of a
    particle property onto the space
    (`leopart.transfer.transfer_to_function`) is not determined.

    Args:
        f: The function.
        particles: The particles.

    Returns:
        The owned cells with too few particles, in increasing order.
    """
    return _cpp.find_deficient_cells(f._cpp_object, particles._cpp_object)
