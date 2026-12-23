# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Assemble sums over particles into a DOLFINx matrix or vector
(leopart.forms).

Terms:
  matrix: assemble_matrix, the particles' mass matrix.
  vector: assemble_vector, the load vector of a scalar particle property.
  dx:     DOLFINx's assembly of the mass matrix of a dx form on the same
          space into the same matrix: what the insertion alone costs,
          with a kernel that does no work per particle.

Forms:
  written:  the kernels written by hand, of leopart.forms.mass_form and
            leopart.forms.load_form.
  compiled: the same matrix and vector from the UFL forms u * v * dp and
            v_p * v * dp, compiled by leopart.forms.form, which calls a
            generated kernel for each particle. Compiling is not timed.

Integrands, of the compiled forms:
  property: the two forms above.
  function: with a function f of the space, f * u * v * dp and
            f * v * dp.
  gradient: the same with the square of the gradient of f in place of f.

The space is scalar, discontinuous by default, with the particles and
the property of bench_project.py, so that the records compare with the
local projection's. The matrix is a dolfinx.la.MatrixCSR.

The particle kernels record the time to pull particles back and to
tabulate the basis, and the compiled forms that to evaluate functions at
the particles. The rest of a call's time is the kernel's sum over
each cell's particles and DOLFINx's insertion."""

import common
import numpy as np

import dolfinx
import leopart
import ufl

TERMS = ["matrix", "vector", "dx"]
FORMS = ["written", "compiled"]
INTEGRANDS = ["property", "function", "gradient"]
SPACES = {"DG": "DG", "CG": "Lagrange"}


class ParticleAssembly(common.Benchmark):
    name = "particle_assembly"

    def add_arguments(self, parser):
        parser.add_argument("--term", choices=TERMS, default="matrix")
        parser.add_argument("--space", choices=SPACES, default="DG")
        parser.add_argument("--form", choices=FORMS, default="written")
        parser.add_argument("--integrand", choices=INTEGRANDS,
                            default="property",
                            help="What is in the integrand of the compiled "
                                 "forms besides the arguments")

    def setup(self, mesh, args, state):
        if args.integrand != "property" and args.form != "compiled":
            msg = "--integrand is of the compiled forms: add --form compiled."
            raise ValueError(msg)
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
        ptcls.add_property("v", ())
        x = ptcls.x().array
        ptcls.property("v").array[:] = (
            np.sin(2.0 * np.pi * x[:, 0]) * np.cos(2.0 * np.pi * x[:, 1]))
        if args.form == "compiled":
            V = state["V"]
            u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
            dp = leopart.forms.particle_measure(mesh, ptcls)
            v_p = leopart.forms.ParticleCoefficient(mesh, ptcls, "v")
            a, L = u * v * dp, v_p * v * dp
            if args.integrand != "property":
                f = dolfinx.fem.Function(V, dtype=mesh.geometry.x.dtype)
                f.interpolate(lambda x: np.sin(2.0 * np.pi * x[0]) + x[1])
                f.x.scatter_forward()
                g = (f if args.integrand == "function"
                     else ufl.inner(ufl.grad(f), ufl.grad(f)))
                a, L = g * u * v * dp, g * v * dp
            state["a_p"] = leopart.forms.form(a)
            state["L_p"] = leopart.forms.form(L)
        return ptcls

    def prepare(self, mesh, args, state):
        # Assembly adds to the matrix and to the vector
        state["A"].set_value(0.0)
        state["b"].array[:] = 0.0

    def run(self, mesh, args, state):
        V, ptcls = state["V"], state["ptcls"]
        if args.term == "matrix" and args.form == "compiled":
            leopart.forms.assemble_matrix(state["A"], state["a_p"])
        elif args.term == "vector" and args.form == "compiled":
            leopart.forms.assemble_vector(state["b"].array, state["L_p"])
        elif args.term == "matrix":
            leopart.forms.assemble_matrix(
                state["A"], leopart.forms.mass_form(V, ptcls))
        elif args.term == "vector":
            leopart.forms.assemble_vector(
                state["b"].array,
                leopart.forms.load_form(V, ptcls, ptcls.property("v")))
        else:
            dolfinx.fem.assemble_matrix(state["A"], state["a"])

    def config(self, args, state):
        return {"ppc": state["ppc"], "space": args.space,
                "term": args.term, "form": args.form,
                "integrand": args.integrand}


if __name__ == "__main__":
    common.main(ParticleAssembly())
