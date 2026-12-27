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
# $A < 1 / (2 \pi)$. After the period $2 \pi$ all are back where they
# started, and the sum of their kinetic energy and the energy of the
# field has not changed. This is compared for two methods.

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


n = 16
mesh = dolfinx.mesh.create_unit_square(
    MPI.COMM_WORLD, n, n, cell_type=dolfinx.mesh.CellType.quadrilateral)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

# The electrons' balanced positions X, a regular grid with 4 by 4 in each
# cell, and their displaced positions. One process creates all of them.
n_grid = 4 * n
amplitude = 0.05
X = np.zeros((0, 2))
if mesh.comm.rank == 0:
    grid = (np.arange(n_grid) + 0.5) / n_grid
    X = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
x_initial = X.copy()
x_initial[:, 0] += amplitude * np.sin(2.0 * np.pi * X[:, 0])

ptcls = leopart.Particles.from_points(
    mesh, tree, global_tree, x_initial,
    {"x_initial": x_initial, "v": np.zeros_like(x_initial)})
x_initial_p = leopart.forms.ParticleCoefficient(mesh, ptcls, "x_initial")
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

# The kinetic energy, a sum over the electrons, the energy of the field, an
# integral over the mesh, and the mean square distance of the electrons
# from where they started
kinetic_form = leopart.forms.form(0.5 * w * ufl.inner(v_p, v_p) * dp)
field_form = dolfinx.fem.form(
    0.5 * ufl.inner(ufl.grad(phi), ufl.grad(phi)) * ufl.dx)
offset = ufl.SpatialCoordinate(mesh) - x_initial_p
distance_form = leopart.forms.form(w * ufl.inner(offset, offset) * dp)


def energy():
    # After a step the potential is that of the last stage, and not of the
    # end of the step
    solve_potential()
    return mesh.comm.allreduce(
        leopart.forms.assemble_scalar(kinetic_form)
        + dolfinx.fem.assemble_scalar(field_form), op=MPI.SUM)


n_steps = 40
dt = 2.0 * np.pi / n_steps


# An electron near X = 1/4, where the displacement is greatest, is followed
# for the plot, by its global ID as relocation changes the indices of
# particles
tracked_id = None
if mesh.comm.size == 1:
    tracked_id = ptcls.global_ids[np.argmin(np.abs(
        ptcls.x.array[:, 0] - (0.25 + amplitude)))]


def run(tableau):
    """Advance the electrons by one period from their initial state.
    Returns the position and velocity in x of the tracked electron at the
    start and after each step."""
    ptcls.x.array[:] = ptcls.property("x_initial").array
    ptcls.relocate(mesh, tree, global_tree)
    ptcls.property("v").array[:] = 0.0
    energy_initial = energy()

    # The stepper adds the storage that the method needs to the particles.
    # At each stage it moves the electrons, calls the function given to
    # `step` with the number of the stage and its time, and then evaluates
    # the rates.
    stepper = leopart.advect.RungeKutta(ptcls, tableau, rates)
    orbit = []

    def record():
        if tracked_id is not None:
            p = np.flatnonzero(ptcls.global_ids == tracked_id)[0]
            orbit.append((ptcls.x.array[p, 0],
                          ptcls.property("v").array[p, 0]))

    record()
    for j in range(n_steps):
        stepper.step(mesh, tree, global_tree, j * dt, dt,
                     lambda i, t: solve_potential())
        record()

    distance = mesh.comm.allreduce(
        leopart.forms.assemble_scalar(distance_form), op=MPI.SUM) ** 0.5
    pprint(f"  relative change of the energy:   "
           f"{energy() / energy_initial - 1.0:+.2e}")
    pprint(f"  distance from the start, over A: {distance / amplitude:.2e}")
    return np.array(orbit)


# The methods differ in their tableau alone. The energy shows the error of
# the time stepping. The distance from the start has that of the mesh
# as well, which is most of it for the fourth order method.
methods = {
    "Forward Euler": leopart.advect.tableaus.order1.forward_euler(),
    "Classic fourth order": leopart.advect.tableaus.order4.classic()}
orbits = {}
for name, tableau in methods.items():
    pprint(f"{name}, {n_steps} steps")
    orbits[name] = run(tableau)

for obj in (ksp, b, A):
    obj.destroy()

# Optionally, with Matplotlib and on one process, plot the velocity of the
# tracked electron against its position, which is a closed curve in the
# exact solution
if mesh.comm.size == 1:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        pprint("Matplotlib is needed to plot the orbit of an electron")
    else:
        fig, ax = plt.subplots()
        for name, orbit in orbits.items():
            ax.plot(*orbit.T, ".-", label=name)
        ax.set_xlabel("Position of an electron")
        ax.set_ylabel("Velocity")
        ax.set_aspect("equal")
        ax.legend()
        plt.show()
