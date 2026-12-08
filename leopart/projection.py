# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""The PDE-constrained projection of a particle field onto a function
space, after Maljaars, Labeur, Trask and Sulsky, "Conservative,
high-order particle-mesh scheme with applications to advection-dominated
flows", Comput. Methods Appl. Mech. Engrg. 348 (2019).

The projection of a scalar particle field psi_p, advected by a velocity
a, is the function psi of a discontinuous space W that is closest to the
particles' data,

    minimise  1/2 sum_p (psi(x_p) - psi_p)^2
              + 1/2 sum_K int_dK beta (psibar - psi)^2 ds,

among those that satisfy a discrete advection equation over the time
step from the previous projection psi0: for all tau in T,

    int (psi - psi0) / dt tau dx
    - int a (theta psi + (1 - theta) psi0) . grad(tau) dx
    + sum_K int_dK a . n psibar tau ds = 0.

Here psibar, in a space Wbar on the mesh's facets, is the flux variable
through which cells exchange psi, n is the outward normal of a cell K
and beta > 0. With the Lagrange multiplier lambda in T that enforces the
constraint, the optimality conditions are the linear system

    [ M_p + N   G    L ] [ psi    ]   [ chi_p + Q ]
    [ G^T       0    H ] [ lambda ] = [ R         ]
    [ L^T       H^T  B ] [ psibar ]   [ S         ]

where M_p and chi_p are the particles' mass matrix and load vector on W
(see `leopart.assemble`) and the other blocks are the forms that
`pde_projection_forms` returns.

psibar is single-valued on a facet, so the fluxes of the cells on its
two sides cancel: when T holds the constants, the integral of psi over a
cell changes by the flux through its facets only, and, with no flux
through the boundary of the domain, the integral of psi over the domain
is that of psi0.
"""

import typing

import numpy as np

import dolfinx
import ufl


class PDEProjectionForms(typing.NamedTuple):
    """The blocks of the PDE-constrained projection (see
    `leopart.projection`): UFL forms as `pde_projection_forms` returns
    them, or the same compiled. The blocks below the diagonal are the
    transposes of `G`, `L` and `H`."""

    N: typing.Any
    """Bilinear on (W, W): what the objective adds to the particles'
    mass matrix."""
    G: typing.Any
    """Bilinear, test function in W and trial function in T: the
    constraint's cell terms, transposed."""
    L: typing.Any
    """Bilinear, test function in W and trial function in Wbar."""
    H: typing.Any
    """Bilinear, test function in T and trial function in Wbar: the
    constraint's flux."""
    B: typing.Any
    """Bilinear on (Wbar, Wbar)."""
    Q: typing.Any
    """Linear on W, added to the particles' load vector, or None."""
    R: typing.Any
    """Linear on T: the constraint's right-hand side."""
    S: typing.Any
    """Linear on Wbar, or None."""


def create_facet_mesh(mesh):
    """The mesh of all the facets of a mesh, on which the flux variable
    of the PDE-constrained projection lives.

    Args:
        mesh: The mesh.

    Returns:
        The mesh of the facets, and the entity map from its cells to
        the facets of `mesh`, which forms that hold functions of both
        meshes are compiled with (`entity_maps` of `dolfinx.fem.form`).
    """
    fdim = mesh.topology.dim - 1
    mesh.topology.create_entities(fdim)
    index_map = mesh.topology.index_map(fdim)
    facets = np.arange(index_map.size_local + index_map.num_ghosts,
                       dtype=np.int32)
    return dolfinx.mesh.create_submesh(mesh, fdim, facets)[:2]


def cell_boundary_measure(mesh):
    """The measure of integrals over the boundary of each owned cell of
    a mesh, sum_K int_dK ds. A facet between two cells is integrated
    over once from each, with the `ufl.FacetNormal` pointing out of the
    cell.

    Args:
        mesh: The mesh.

    Returns:
        The `ufl.Measure`.
    """
    tdim = mesh.topology.dim
    num_facets = dolfinx.cpp.mesh.cell_num_entities(
        mesh.topology.cell_type, tdim - 1)
    num_cells = mesh.topology.index_map(tdim).size_local
    entities = np.empty((num_cells, num_facets, 2), dtype=np.int32)
    entities[:, :, 0] = np.arange(num_cells, dtype=np.int32)[:, None]
    entities[:, :, 1] = np.arange(num_facets, dtype=np.int32)
    return ufl.Measure("ds", domain=mesh,
                       subdomain_data=[(1, entities.reshape(-1))])(1)


def pde_projection_forms(W, T, Wbar, psi0, a, dt, theta, beta):
    """The forms of the PDE-constrained projection of a scalar particle
    field (see `leopart.projection`), for a domain with no flux through
    its boundary, a . n = 0.

    The forms are UFL forms, for the caller to alter and to compile,

        dolfinx.fem.form(forms, entity_maps=[entity_map]),

    with the entity map of the facets' mesh (see `create_facet_mesh`).
    The forms hold `psi0`, `a`, `dt`, `theta` and `beta`, whose values
    are read when a form is assembled.

    Args:
        W: The space of the projection, discontinuous, on the mesh.
        T: The space of the Lagrange multiplier, discontinuous, on the
            mesh. The projection conserves the integral of the field
            over each cell, up to the flux through its facets, when
            this space holds the constants.
        Wbar: The space of the flux variable, discontinuous, on the
            mesh of the facets.
        psi0: The projection at the start of the time step, in `W`.
        a: The velocity that advects the particles, on the mesh, with
            no component normal to the boundary of the domain.
        dt: The time step.
        theta: The weight of the end of the step in the constraint's
            advective term: 1/2 for a second order scheme, 1 for
            backward Euler.
        beta: The penalty, positive, on the difference between the
            projection and the flux variable on the facets.

    Returns:
        The `PDEProjectionForms`, with `Q` and `S` None.
    """
    mesh = W.mesh
    psi, w = ufl.TrialFunction(W), ufl.TestFunction(W)
    lam, tau = ufl.TrialFunction(T), ufl.TestFunction(T)
    psibar, wbar = ufl.TrialFunction(Wbar), ufl.TestFunction(Wbar)
    dx = ufl.Measure("dx", domain=mesh)
    ds = cell_boundary_measure(mesh)
    n = ufl.FacetNormal(mesh)

    N = beta * psi * w * ds
    G = lam * w / dt * dx - theta * ufl.dot(a, ufl.grad(lam)) * w * dx
    L = -beta * psibar * w * ds
    H = ufl.dot(a, n) * psibar * tau * ds
    B = beta * psibar * wbar * ds
    R = (psi0 * tau / dt * dx
         + (1 - theta) * ufl.dot(a, ufl.grad(tau)) * psi0 * dx)
    return PDEProjectionForms(N, G, L, H, B, None, R, None)
