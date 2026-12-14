# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Meshes and functions that the tests of several modules share."""

from mpi4py import MPI

import numpy as np

import basix.ufl
import dolfinx


def deform_nodes(x):
    x[:, 0] += 0.08 * np.sin(2.5 * x[:, 1]) * (1 + x[:, 0])
    x[:, 1] += 0.05 * x[:, 0] * x[:, 1]


def create_mesh(cell_type, dtype, n, deform=False, degree=1):
    """A unit square or cube. Deformed, its quadrilaterals and hexahedra
    are not affine, and with a geometry of a degree above one its cells
    are curved."""
    tdim = dolfinx.mesh.cell_dim(cell_type)
    mesh_fn = {2: dolfinx.mesh.create_unit_square,
               3: dolfinx.mesh.create_unit_cube}
    if degree == 1:
        mesh = mesh_fn[tdim](MPI.COMM_WORLD, *[n] * tdim,
                             cell_type=cell_type, dtype=dtype)
        if deform:
            deform_nodes(mesh.geometry.x)
        return mesh

    # The nodes of the geometry are the DoFs of a Lagrange space on a
    # mesh of the first process, which gives every cell to be
    # distributed
    element = basix.ufl.element("Lagrange", cell_type.name, degree,
                                shape=(tdim,), dtype=dtype)
    cells = np.zeros((0, element.dim // tdim), dtype=np.int64)
    x = np.zeros((0, tdim), dtype=dtype)
    if MPI.COMM_WORLD.rank == 0:
        straight = mesh_fn[tdim](MPI.COMM_SELF, *[n] * tdim,
                                 cell_type=cell_type, dtype=dtype)
        S = dolfinx.fem.functionspace(straight, ("Lagrange", degree))
        cells = S.dofmap.list.astype(np.int64)
        x = S.tabulate_dof_coordinates()[:, :tdim].copy()
        if deform:
            deform_nodes(x)
    return dolfinx.mesh.create_mesh(MPI.COMM_WORLD, cells, element, x)


def parts(f):
    """The functions that a function of a mixed space is made of, none
    of them of a mixed space: the function itself on any other space"""
    V = f.function_space
    if not V.ufl_element().is_mixed:
        return [f]
    return [g for i in range(V.num_sub_spaces) for g in parts(f.sub(i))]


def smooth_function(V, shift):
    """A function of V that is not in a smaller polynomial space"""
    def scalar(x, k):
        return np.sin(3 * x[0] + k + shift) * np.cos(2 * x[1] - k) + x[0]

    f = dolfinx.fem.Function(V, dtype=V.mesh.geometry.x.dtype)
    k0 = 0
    for g in parts(f):
        size = g.function_space.value_size
        if size == 1:
            g.interpolate(lambda x, k0=k0: scalar(x, k0))
        else:
            g.interpolate(lambda x, k0=k0, size=size: np.stack(
                [scalar(x, k0 + k) for k in range(size)]))
        k0 += size
    f.x.scatter_forward()
    return f
