# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Assemble sums over particles into a DOLFINx matrix or vector
(leopart.assemble).

Terms:
  matrix: assemble_matrix, the particles' mass matrix.
  vector: assemble_vector, the load vector of a scalar particle field.
  dx:     DOLFINx's assembly of the mass matrix of a dx form on the same
          space into the same matrix: what the insertion alone costs,
          with a kernel that does no work per particle.

The space is scalar, discontinuous by default, with the particles and
the field of bench_project.py, so that the records compare with the
local projection's. The matrix is a dolfinx.la.MatrixCSR.

The particle kernels record the time to pull particles back and to
tabulate the basis. The rest of a call's time is the kernel's sum over
each cell's particles and DOLFINx's insertion."""

import common
import numpy as np

import dolfinx
import leopart.assemble
import ufl

TERMS = ["matrix", "vector", "dx"]
SPACES = {"DG": "DG", "CG": "Lagrange"}


class ParticleAssembly(common.Benchmark):
    name = "particle_assembly"

    def add_arguments(self, parser):
        parser.add_argument("--term", choices=TERMS, default="matrix")
        parser.add_argument("--space", choices=SPACES, default="DG")

    def setup(self, mesh, args, state):
        dtype = mesh.geometry.x.dtype
        V = dolfinx.fem.functionspace(mesh, (SPACES[args.space], args.degree))
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        a = dolfinx.fem.form(ufl.inner(u, v) * ufl.dx, dtype=dtype)
        state["V"] = V
        state["a"] = a
        state["A"] = dolfinx.fem.create_matrix(a)
        state["b"] = dolfinx.fem.create_vector(V, dtype)
        state["ppc"] = common.default_np_per_cell(
            args, 2 * V.dofmap.dof_layout.num_dofs)

    def create_particles(self, mesh, args, state):
        ptcls = common.fill_mesh(mesh, state["ppc"])
        ptcls.add_field("v", [1])
        x = ptcls.x().data()
        ptcls.field("v").data()[:, 0] = (
            np.sin(2.0 * np.pi * x[:, 0]) * np.cos(2.0 * np.pi * x[:, 1]))
        return ptcls

    def prepare(self, mesh, args, state):
        # Assembly adds to the matrix and to the vector
        state["A"].set_value(0.0)
        state["b"].array[:] = 0.0

    def run(self, mesh, args, state):
        V, ptcls = state["V"], state["ptcls"]
        if args.term == "matrix":
            leopart.assemble.assemble_matrix(state["A"], V, ptcls)
        elif args.term == "vector":
            leopart.assemble.assemble_vector(
                state["b"].array, V, ptcls, ptcls.field("v"))
        else:
            dolfinx.fem.assemble_matrix(state["A"], state["a"])

    def config(self, args, state):
        return {"ppc": state["ppc"], "space": args.space,
                "term": args.term}


if __name__ == "__main__":
    common.main(ParticleAssembly())
