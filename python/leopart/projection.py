# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""The PDE-constrained projection of a particle property onto a function
space, after Maljaars, Labeur, Trask and Sulsky, "Conservative,
high-order particle-mesh scheme with applications to advection-dominated
flows", Comput. Methods Appl. Mech. Engrg. 348 (2019).

The projection of a scalar particle property psi_p, advected by a velocity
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
(see `leopart.forms.mass_form` and
`leopart.forms.load_form`) and the other blocks are the forms that
`pde_projection_forms` returns.

psibar is single-valued on a facet, so the fluxes of the cells on its
two sides cancel: when T holds the constants, the integral of psi over a
cell changes by the flux through its facets only, and, with no flux
through the boundary of the domain, the integral of psi over the domain
is that of psi0.
"""

from __future__ import annotations

import typing

import numpy as np

import dolfinx
import leopart.cpp
import ufl

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from petsc4py import PETSc

    import numpy.typing as npt

    from leopart.particles import Particles, Property


class PDEProjectionForms(typing.NamedTuple):
    """The blocks of the PDE-constrained projection (see
    `leopart.projection`): UFL forms as `pde_projection_forms` returns
    them, or the same compiled. The blocks below the diagonal are the
    transposes of `G`, `L` and `H`."""

    N: ufl.Form | dolfinx.fem.Form
    """Bilinear on (W, W): what the objective adds to the particles'
    mass matrix."""
    G: ufl.Form | dolfinx.fem.Form
    """Bilinear, test function in W and trial function in T: the
    constraint's cell terms, transposed."""
    L: ufl.Form | dolfinx.fem.Form
    """Bilinear, test function in W and trial function in Wbar."""
    H: ufl.Form | dolfinx.fem.Form
    """Bilinear, test function in T and trial function in Wbar: the
    constraint's flux."""
    B: ufl.Form | dolfinx.fem.Form
    """Bilinear on (Wbar, Wbar)."""
    Q: ufl.Form | dolfinx.fem.Form | None
    """Linear on W, added to the particles' load vector, if any."""
    R: ufl.Form | dolfinx.fem.Form
    """Linear on T: the constraint's right-hand side."""
    S: ufl.Form | dolfinx.fem.Form | None
    """Linear on Wbar, if any."""


def create_facet_mesh(
        mesh: dolfinx.mesh.Mesh,
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.EntityMap]:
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


def cell_boundary_measure(mesh: dolfinx.mesh.Mesh) -> ufl.Measure:
    """The measure of integrals over the boundary of each owned cell of
    a mesh, sum_K int_dK ds. A facet between two cells is integrated
    over once from each, with the `ufl.FacetNormal` pointing out of the
    cell.

    Args:
        mesh: The mesh.

    Returns:
        The measure.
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


def pde_projection_forms(
        W: dolfinx.fem.FunctionSpace,
        T: dolfinx.fem.FunctionSpace,
        Wbar: dolfinx.fem.FunctionSpace,
        psi0: dolfinx.fem.Function,
        a: ufl.core.expr.Expr,
        dt: ufl.core.expr.Expr | float,
        theta: ufl.core.expr.Expr | float,
        beta: ufl.core.expr.Expr | float) -> PDEProjectionForms:
    """The forms of the PDE-constrained projection of a scalar particle
    property (see `leopart.projection`), for a domain with no flux through
    its boundary, a . n = 0.

    The forms are UFL forms, for the caller to alter and to compile,

        dolfinx.fem.form(forms, entity_maps=[entity_map]),

    with the entity map of the facets' mesh (see `create_facet_mesh`).
    The forms hold `psi0`, `a`, `dt`, `theta` and `beta`, whose values
    are read when a form is assembled.

    Nothing in the objective holds the projection in a cell without
    particles, where the cell's system may be singular: it is for
    bicubics on quadrilaterals. A term 1/2 int zeta (psi - psi0)^2 dx
    in the objective, with a small zeta > 0, keeps it solvable. The
    forms do not have it, and the caller adds it to them: with `psi`
    and `w` the trial and test functions of `W`,

        forms = forms._replace(
            N=forms.N + zeta * psi * w * ufl.dx,
            Q=zeta * psi0 * w * ufl.dx)

    Args:
        W: The space of the projection, discontinuous, on the mesh.
        T: The space of the Lagrange multiplier, discontinuous, on the
            mesh. The projection conserves the integral of the property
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
        The forms, with `Q` and `S` None.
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


class PDEStaticCondensation:
    """The PDE-constrained projection of a scalar particle property (see
    `leopart.projection`), statically condensed.

    The projection and the Lagrange multiplier couple the DoFs of one
    cell only. They are eliminated cell by cell, in one pass over the
    particles, which leaves a system for the flux variable alone,

        (B - C^T K^-1 C) psibar = S - C^T K^-1 f,

    with K = [[M_p + N, G], [G^T, 0]], C = [[L], [H]] and
    f = [chi_p + Q, R]. `assemble` adds this system to a matrix and a
    vector of the caller, who solves it, and `backsubstitute` recovers
    the projection and the multiplier from the solution:

        sc = PDEStaticCondensation(forms, particles, prop)
        pattern = sc.create_sparsity_pattern()
        pattern.finalize()
        A = dolfinx.la.matrix_csr(pattern)
        (or A = sc.create_matrix_petsc())
        sc.assemble(A, b)
        (solve A psibar = b)
        sc.backsubstitute(psibar, psi, lam)

    Args:
        forms: The compiled forms N, G, L, H, B, Q, R and S, in this
            order (`PDEProjectionForms`); Q and S may be None. N and G
            must not couple the DoFs of different cells.
        particles: The particles, in the mesh of the forms.
        prop: The scalar property of `particles` to project, of the
            forms' dtype.

    Raises:
        RuntimeError: If the basis of the projection's space is not
            scalar-valued and mapped by the identity, or the space is
            blocked.
    """

    def __init__(
            self, forms: Sequence[dolfinx.fem.Form | None],
            particles: Particles,
            prop: Property,
    ) -> None:
        self._forms = PDEProjectionForms(*forms)
        self._particles = particles
        self._property = prop
        f = self._forms
        self._dtype = np.dtype(f.N.dtype)
        self._N, self._G, self._L, self._H = (
            dolfinx.fem.create_matrix(a) for a in (f.N, f.G, f.L, f.H))
        W, T = f.G.function_spaces
        self._Wbar = f.B.function_spaces[0]
        self._Q = None if f.Q is None else self._vector(W)
        self._R = self._vector(T)
        self._cpp = getattr(
            leopart.cpp, f"StaticCondensation_{self._dtype.name}")(
                W, T, self._L._cpp_object, self._H._cpp_object)
        self._work = None

    def _vector(self, V: dolfinx.fem.FunctionSpace) -> npt.NDArray:
        index_map = V.dofmap.index_map
        return np.zeros(index_map.size_local + index_map.num_ghosts,
                        dtype=self._dtype)

    def create_sparsity_pattern(self) -> dolfinx.cpp.la.SparsityPattern:
        """The sparsity pattern of the system of the flux variable,
        which couples the DoFs on the facets of each cell. The matrix
        given to `assemble` has this pattern.

        Returns:
            The pattern, not finalised.
        """
        index_map = self._Wbar.dofmap.index_map
        pattern = dolfinx.cpp.la.SparsityPattern(
            self._Wbar.mesh.comm, [index_map, index_map], [1, 1])
        self._cpp.insert_sparsity(pattern)
        return pattern

    def create_matrix_petsc(self, kind: str | None = None) -> PETSc.Mat:
        """A PETSc matrix that the system of the flux variable can be
        assembled into, with the sparsity pattern of
        `create_sparsity_pattern`.

        Args:
            kind: The PETSc matrix type. See
                `dolfinx.fem.petsc.create_matrix`.

        Returns:
            The matrix, which the caller destroys.
        """
        pattern = self.create_sparsity_pattern()
        pattern.finalize()
        return dolfinx.cpp.la.petsc.create_matrix(
            self._Wbar.mesh.comm, pattern, kind)

    def assemble(
            self, A: dolfinx.la.MatrixCSR | PETSc.Mat,
            b: npt.NDArray[np.floating] | PETSc.Vec,
    ) -> tuple[dolfinx.la.MatrixCSR | PETSc.Mat,
               npt.NDArray[np.floating] | PETSc.Vec]:
        """Add the system of the flux variable to a matrix and a vector.

        The forms are assembled as they are now, and the particles and
        the property are read as they are now.

        As for DOLFINx's assembly of a form, the matrix and the vector
        are neither zeroed nor finalised, and the values added to ghost
        DoFs are left for the caller to send to their owners.

        Args:
            A: The matrix, created from the sparsity pattern of
                `create_sparsity_pattern`.
            b: The vector of the flux variable. An array holds its
                owned and ghost DoFs.

        Returns:
            `A` and `b`.

        Raises:
            RuntimeError: If the pull-back of a particle to its cell
                does not converge, or a cell's system is singular, as
                it may be with too few particles in the cell.
        """
        f = self._forms
        for matrix, a in ((self._N, f.N), (self._G, f.G), (self._L, f.L),
                          (self._H, f.H)):
            matrix.set_value(0.0)
            dolfinx.fem.assemble_matrix(matrix, a)
        self._R[:] = 0
        dolfinx.fem.assemble_vector(self._R, f.R)
        if f.Q is not None:
            self._Q[:] = 0
            dolfinx.fem.assemble_vector(self._Q, f.Q)

        if isinstance(b, np.ndarray):
            self._assemble(A, b)
        else:
            with b.localForm() as b_local:
                self._assemble(A, b_local.array_w)
        return A, b

    def _assemble(self, A: dolfinx.la.MatrixCSR | PETSc.Mat,
                  b: npt.NDArray[np.floating]) -> None:
        f = self._forms
        if f.S is not None:
            dolfinx.fem.assemble_vector(b, f.S)
        blocks = (self._N._cpp_object, self._G._cpp_object,
                  self._L._cpp_object, self._H._cpp_object, self._Q, self._R)
        if isinstance(A, dolfinx.la.MatrixCSR):
            dolfinx.fem.assemble_matrix(A, f.B)
            self._cpp.assemble(A._cpp_object, b, self._particles._cpp_object,
                               self._property._cpp_object, *blocks)
            return

        # A PETSc matrix takes the cells' contributions from a matrix
        # of the same sparsity pattern
        from petsc4py import PETSc

        from dolfinx.fem import petsc
        petsc.assemble_matrix(A, f.B)
        if self._work is None:
            pattern = self.create_sparsity_pattern()
            pattern.finalize()
            self._work = dolfinx.la.matrix_csr(pattern, dtype=self._dtype)
        self._work.set_value(0.0)
        self._cpp.assemble(self._work._cpp_object, b,
                           self._particles._cpp_object,
                           self._property._cpp_object, *blocks)
        A.setValuesLocalCSR(self._work.indptr.astype(PETSc.IntType),
                            self._work.indices, self._work.data,
                            addv=PETSc.InsertMode.ADD)

    def backsubstitute(
            self, psibar: dolfinx.fem.Function, psi: dolfinx.fem.Function,
            lam: dolfinx.fem.Function) -> None:
        """Set the projection and the Lagrange multiplier from the flux
        variable that solves the system of the last `assemble`.

        Args:
            psibar: The flux variable, with its ghosts up to date.
            psi: The projection. Its DoFs of the owned cells are set.
            lam: The Lagrange multiplier, likewise.
        """
        self._cpp.backsubstitute(psibar.x.array, psi.x.array, lam.x.array)
