# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Runge-Kutta methods for several properties of particles together
# (`leopart.advect.RungeKutta`), whose rates of change depend on each
# other and on a PDE that is solved at each stage.
#
# The particles are the electrons of a plasma, which move in the electric
# field that they create over a uniform background of ions at rest. In
# scaled units, particle $p$ has the position $x_p$ and the velocity $v_p$
# with
#
# $$
#   \frac{\mathrm{d} x_p}{\mathrm{d} t} = v_p, \qquad
#   \frac{\mathrm{d} v_p}{\mathrm{d} t} = \nabla \phi(x_p),
# $$
#
# where the electric potential $\phi$ is a function of the mesh. It solves
# a Poisson problem whose source is the charge of the ions and of the
# electrons, each with the weight $w$: for all test functions $q$,
#
# $$
#   \int_\Omega \nabla \phi \cdot \nabla q \, \mathrm{d}x
#   = \int_\Omega q \, \mathrm{d}x - \sum_p w \, q(x_p).
# $$
#
# The electrons start at rest, displaced in the direction $x$ by
# $A \sin(2 \pi X)$ from the positions $X$ in which their charge balances
# that of the ions. Each then oscillates about its $X$ with the
# displacement
#
# $$
#   A \sin(2 \pi X) \cos(t),
# $$
#
# which is exact as long as no electron overtakes another,
# $A < 1 / (2 \pi)$. The sum of their kinetic energy and the energy of the
# field does not change. Both are checked after the period $2 \pi$.

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl


def pprint(*msg):
    if MPI.COMM_WORLD.rank == 0:
        print(*msg, flush=True)


n = 32
mesh = dolfinx.mesh.create_unit_square(
    MPI.COMM_WORLD, n, n, cell_type=dolfinx.mesh.CellType.quadrilateral)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

# The electrons' balanced positions X, a regular grid with 8 by 8 in each
# cell, and their displaced positions. One process creates all of them.
n_grid = 8 * n
amplitude = 0.05
X = np.zeros((0, 2))
if mesh.comm.rank == 0:
    grid = (np.arange(n_grid) + 0.5) / n_grid
    X = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
x_initial = X + amplitude * np.sin(2.0 * np.pi * X) * [1.0, 0.0]

ptcls = leopart.Particles.from_points(
    mesh, tree, global_tree, x_initial,
    {"X": X, "v": np.zeros_like(x_initial)})
X_p = leopart.forms.ParticleCoefficient(mesh, ptcls, "X")
v_p = leopart.forms.ParticleCoefficient(mesh, ptcls, "v")

# The weight of an electron, their charge being that of the ions in total,
# and the measure of a sum over them
w = dolfinx.fem.Constant(mesh, 1.0 / n_grid**2)
dp = leopart.forms.particle_measure(mesh, ptcls)

# The Poisson problem. The potential is zero on the left and right
# boundaries.
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2))
phi = dolfinx.fem.Function(V)
r, q = ufl.TrialFunction(V), ufl.TestFunction(V)
a = dolfinx.fem.form(ufl.inner(ufl.grad(r), ufl.grad(q)) * ufl.dx)
L_ions = dolfinx.fem.form(q * ufl.dx)
L_electrons = leopart.forms.form(-w * q * dp)
bc = dolfinx.fem.dirichletbc(0.0, dolfinx.fem.locate_dofs_geometrical(
    V, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)), V)

# The matrix does not change, so it is factorised once
A = dolfinx.fem.petsc.assemble_matrix(a, [bc])
A.assemble()
b = dolfinx.fem.petsc.create_vector(V)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")


def solve_potential():
    """Solve for the potential of the electrons where they are now"""
    with b.localForm() as b_local:
        b_local.set(0)
    dolfinx.fem.petsc.assemble_vector(b, L_ions)
    leopart.forms.assemble_vector(b, L_electrons)
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    dolfinx.fem.petsc.set_bc(b, [bc])
    ksp.solve(b, phi.x.petsc_vec)
    phi.x.scatter_forward()


# The rate of change of each property that evolves, "x" being the
# positions. That of the positions is another property of the particles,
# and that of the velocities the gradient of a function of the mesh.
rates = {"x": leopart.forms.expression(v_p, ptcls),
         "v": leopart.forms.expression(ufl.grad(phi), ptcls)}

# The kinetic energy, a sum over the electrons
kinetic_form = leopart.forms.form(0.5 * w * ufl.inner(v_p, v_p) * dp)

# The energy of the field, an integral over the mesh
field_form = dolfinx.fem.form(
    0.5 * ufl.inner(ufl.grad(phi), ufl.grad(phi)) * ufl.dx)

# The mean square error of the positions after a period, when the
# displacements are the initial ones
x_exact = X_p + ufl.as_vector(
    (amplitude * ufl.sin(2.0 * ufl.pi * X_p[0]), 0.0))
error = ufl.SpatialCoordinate(mesh) - x_exact
error_form = leopart.forms.form(w * ufl.inner(error, error) * dp)


def energy():
    """The sum of the energies, for the potential as last solved for"""
    return mesh.comm.allreduce(
        leopart.forms.assemble_scalar(kinetic_form)
        + dolfinx.fem.assemble_scalar(field_form), op=MPI.SUM)


solve_potential()
energy_initial = energy()

# The stepper adds the storage that the method needs to the particles. At
# each stage it moves the electrons, calls the function given to `step`
# with the number of the stage and its time, and then evaluates the rates.
stepper = leopart.advect.RungeKutta(
    ptcls, leopart.advect.tableaus.order4.classic(), rates)
n_steps = 40
dt = 2.0 * np.pi / n_steps
for j in range(n_steps):
    stepper.step(mesh, tree, global_tree, j * dt, dt,
                 lambda i, t: solve_potential())

# After a step the potential is that of the last stage, and not of the end
# of the step
solve_potential()
energy_change = energy() / energy_initial - 1.0
position_error = mesh.comm.allreduce(
    leopart.forms.assemble_scalar(error_form), op=MPI.SUM) ** 0.5
pprint(f"Relative change of the energy:    {energy_change:+.2e}")
pprint(f"Error of the positions, over A:   {position_error / amplitude:.2e}")

for obj in (ksp, b, A):
    obj.destroy()

# Optionally, with Matplotlib and on one process, plot the displacements of
# a sample of the electrons from their balanced positions after the period,
# with the exact solution
if mesh.comm.size == 1:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        pprint("Matplotlib is needed to plot the electrons")
    else:
        fig, ax = plt.subplots(layout="constrained")
        X_line = np.linspace(0.0, 1.0, 200)
        ax.plot(X_line, amplitude * np.sin(2.0 * np.pi * X_line),
                color="black", linewidth=1, label="Exact")
        sample = slice(None, None, n_grid**2 // 100)
        X_sample = ptcls.property("X").array[sample, 0]
        ax.plot(X_sample, ptcls.x.array[sample, 0] - X_sample, ".",
                label="Electrons")
        ax.set_xlabel("Balanced position $X$")
        ax.set_ylabel("Displacement in $x$ after one period")
        ax.legend()
        plt.show()
