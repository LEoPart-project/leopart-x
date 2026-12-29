# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Evolution of several properties of particles together
(leopart.advect.RungeKutta)"""

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart
import ufl
from leopart.advect import tableaus
from leopart.forms import ParticleCoefficient, expression

# Each method with its order of accuracy
METHODS = {
    "forward_euler": (tableaus.order1.forward_euler(), 1),
    "generic_alpha2": (tableaus.order2.generic_alpha(0.5), 2),
    "explicit_midpoint": (tableaus.order2.explicit_midpoint(), 2),
    "heun2": (tableaus.order2.heun(), 2),
    "ralston2": (tableaus.order2.ralston(), 2),
    "generic_alpha3": (tableaus.order3.generic_alpha(0.5), 3),
    "heun3": (tableaus.order3.heun(), 3),
    "wray": (tableaus.order3.wray(), 3),
    "ralston3": (tableaus.order3.ralston(), 3),
    "ssp": (tableaus.order3.ssp(), 3),
    "classic": (tableaus.order4.classic(), 4),
    "kutta1901": (tableaus.order4.kutta1901(), 4),
    "ralston4": (tableaus.order4.ralston(), 4),
    "low_storage_euler": (tableaus.low_storage.order1.forward_euler(), 1),
    "low_storage_heun": (tableaus.low_storage.order2.heun(), 2),
    "williamson": (tableaus.low_storage.order3.williamson(), 3),
    "carpenter_kennedy": (
        tableaus.low_storage.order4.carpenter_kennedy(), 4),
}


def gather(ptcls, values):
    """Values of the particles of every process, ordered by global ID"""
    ids = np.concatenate(ptcls.comm.allgather(np.array(ptcls.global_ids)))
    values = np.concatenate(ptcls.comm.allgather(np.array(values)))
    return values[np.argsort(ids)]


def storage_names(ptcls, names, tableau):
    """The properties that a step of evolving properties, by rates that
    are expressions, stores its data in"""
    suffixes = (
        ("increment", "rate")
        if isinstance(tableau, leopart.advect.LowStorageTableau)
        else ("start", *(f"rate_{i}" for i in range(tableau.num_stages))))
    storage = [f"{name}_{suffix}" for name in names for suffix in suffixes]
    assert all(ptcls.property_exists(name) for name in storage)
    return storage


class Rotation:
    """Particles in a rotation by the angle s(t) = t + sin(t), with the
    gradient F of the motion, dF/dt = grad(u) F, and a scalar y with
    dy/dt = -cos(t) y^2, whose exact solutions are known"""

    def __init__(self, tableau, dtype=np.float64):
        self.mesh = mesh = dolfinx.mesh.create_rectangle(
            MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [8, 8], dtype=dtype)
        self.trees = leopart.relocate.create_relocation_trees(mesh)
        x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
        # Forward Euler's particles spiral outwards, but not to the boundary
        inside = np.linalg.norm(x, axis=1) < 0.6
        self.ptcls = ptcls = leopart.Particles(
            mesh.comm, x[inside], cells[inside])
        ptcls.add_property("F", [2, 2]).array[:] = np.eye(2)
        ptcls.add_property("y", ()).array[:] = 1.0 + ptcls.x.array[:, 0] / 2
        self.x0 = gather(ptcls, ptcls.x.array).astype(np.float64)
        self.y0 = gather(ptcls, ptcls.property("y").array).astype(np.float64)

        # Linear in space, so without error in the space
        V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
        u = dolfinx.fem.Function(V, dtype=dtype)
        u.interpolate(lambda x: np.stack((-x[1], x[0])))
        self.speed = dolfinx.fem.Constant(mesh, dtype(0.0))
        self.cos_t = dolfinx.fem.Constant(mesh, dtype(0.0))
        F = ParticleCoefficient(mesh, ptcls, "F")
        y = ParticleCoefficient(mesh, ptcls, "y")
        self.tableau = tableau
        self.stepper = leopart.advect.RungeKutta(
            ptcls, tableau,
            {"x": expression(self.speed * u, ptcls),
             "F": expression(self.speed * ufl.grad(u) * F, ptcls),
             "y": expression(-self.cos_t * y**2, ptcls)})

    def stage(self, i, t):
        self.speed.value = 1.0 + np.cos(t)
        self.cos_t.value = np.cos(t)

    def run(self, t_end, num_steps):
        """The largest errors of x, F and y at t_end"""
        ptcls = self.ptcls
        dt = t_end / num_steps
        for n in range(num_steps):
            # Nothing that an earlier step stored is read
            for name in storage_names(ptcls, "xFy", self.tableau):
                ptcls.property(name).array[:] = np.nan
            self.stepper.step(self.mesh, *self.trees, n * dt, dt, self.stage)

        s = t_end + np.sin(t_end)
        R = np.array([[np.cos(s), -np.sin(s)], [np.sin(s), np.cos(s)]])
        exact = {"x": self.x0 @ R.T, "F": R,
                 "y": self.y0 / (1.0 + self.y0 * np.sin(t_end))}
        x = gather(ptcls, ptcls.x.array)
        assert x.shape == self.x0.shape
        values = {"x": x, **{name: gather(ptcls, ptcls.property(name).array)
                             for name in "Fy"}}
        return np.array([np.abs(values[name] - exact[name]).max()
                         for name in "xFy"])


@pytest.mark.parametrize("method", METHODS)
def test_order_of_accuracy(method):
    tableau, order = METHODS[method]
    coarse, fine = (Rotation(tableau).run(1.5, n) for n in (20, 40))
    # From below only: a method may do better than its order
    assert np.all(np.log2(coarse / fine) > order - 0.25)


@pytest.mark.parametrize("method", ["classic", "carpenter_kennedy"])
def test_float32(method):
    tableau, _ = METHODS[method]
    problem = Rotation(tableau, np.float32)
    errors = problem.run(1.5, 20)
    ptcls = problem.ptcls
    assert ptcls.x.array.dtype == np.float32
    for name in ("F", "y", *storage_names(ptcls, "xFy", tableau)):
        assert ptcls.property(name).array.dtype == np.float32
    assert np.all(errors < 2e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gdim", [2, 3])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("method", ["classic", "carpenter_kennedy"])
def test_function_and_expression_agree(method, periodic, gdim, dtype):
    # A function as the rate of the positions, which have a third
    # component in 2D too, and an expression of it, in a flow that is not
    # linear, across periodic boundaries in x or not
    n = 8 if gdim == 2 else 4
    create = (dolfinx.mesh.create_unit_square if gdim == 2
              else dolfinx.mesh.create_unit_cube)
    mesh = create(MPI.COMM_WORLD, *[n] * gdim, dtype=dtype)
    trees = leopart.relocate.create_relocation_trees(mesh)
    pairing = pair_x_boundaries(mesh, trees) if periodic else None

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,)))
    u = dolfinx.fem.Function(V, dtype=dtype)

    # No flow through the boundaries but the periodic ones
    def velocity(x):
        values = np.zeros((gdim, x.shape[1]), dtype=dtype)
        values[0] = (1.0 + x[1] if periodic
                     else x[0] * (1 - x[0]) * (1 + x[1]))
        values[1] = x[1] * (1 - x[1]) * (x[0] - 0.5) * (not periodic)
        return values

    u.interpolate(velocity)
    u.x.scatter_forward()

    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    tableau, _ = METHODS[method]
    ptcls = leopart.Particles(mesh.comm, x, cells)
    other = leopart.Particles(
        mesh.comm, np.c_[x, np.zeros((len(x), 3 - gdim), dtype=dtype)], cells)
    stepper = leopart.advect.RungeKutta(
        ptcls, tableau, {"x": expression(u, ptcls)})
    other_stepper = leopart.advect.RungeKutta(other, tableau, {"x": u})
    # The one that a low-storage method needs for an expression alone
    assert not other.property_exists("x_rate")
    x0 = gather(ptcls, ptcls.x.array)
    for _ in range(5):
        stepper.step(mesh, *trees, 0.0, 0.1, periodic=pairing)
        other_stepper.step(mesh, *trees, 0.0, 0.1, periodic=pairing)
    x1 = gather(ptcls, ptcls.x.array)
    assert x1.shape == x0.shape
    assert np.abs(x1 - x0).max() > 0.1
    x1_other = gather(other, other.x.array)
    assert not np.any(x1_other[:, gdim:])
    difference = np.abs(x1 - x1_other[:, :gdim])
    if periodic:
        difference[:, 0] = np.minimum(difference[:, 0], 1 - difference[:, 0])
    assert difference.max() < 100 * np.finfo(dtype).eps


def test_stage_callback():
    # In a uniform flow the particles of stage i are where the flow takes
    # them in the time c[i] dt
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    trees = leopart.relocate.create_relocation_trees(mesh)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    inside = np.all(x < 0.7, axis=1)
    ptcls = leopart.Particles(mesh.comm, x[inside], cells[inside])
    ptcls.add_property("y", ())
    x0 = gather(ptcls, ptcls.x.array)
    velocity = np.array([1.0, 0.5])
    u = dolfinx.fem.Constant(mesh, velocity)
    # The second and third stages of the method are at the same time
    tableau = tableaus.order4.classic()
    stepper = leopart.advect.RungeKutta(
        ptcls, tableau, {"y": expression(u[0], ptcls),
                         "x": expression(u, ptcls)})

    t, dt = 3.0, 0.25
    calls = []

    def stage(i, t_i):
        calls.append((i, t_i))
        # Each particle is in its cell
        located = leopart.Particles(mesh.comm, ptcls.x.array.copy(),
                                    ptcls.particle_to_cell.copy())
        assert located.relocate(mesh, *trees) == 0
        assert np.array_equal(np.sort(located.particle_to_cell),
                              np.sort(ptcls.particle_to_cell))
        elapsed = tableau.c[i] * dt
        assert np.allclose(gather(ptcls, ptcls.x.array),
                           x0 + elapsed * velocity, rtol=0, atol=1e-14)
        assert np.allclose(ptcls.property("y").array, elapsed,
                           rtol=0, atol=1e-14)

    stepper.step(mesh, *trees, t, dt, stage)
    assert [i for i, _ in calls] == [0, 1, 2, 3]
    assert np.allclose([t_i for _, t_i in calls], t + tableau.c * dt)
    assert np.allclose(gather(ptcls, ptcls.x.array), x0 + dt * velocity,
                       rtol=0, atol=1e-14)


def pair_x_boundaries(mesh, trees):
    """The boundaries x = 0 and x = 1 of a unit box as periodic"""
    facets, translations = [], []
    for side, shift in ((0.0, 1.0), (1.0, -1.0)):
        f = dolfinx.mesh.locate_entities_boundary(
            mesh, mesh.topology.dim - 1,
            lambda x, side=side: np.isclose(x[0], side))
        translation = np.zeros((f.size, mesh.geometry.dim),
                               dtype=mesh.geometry.x.dtype)
        translation[:, 0] = shift
        facets.append(f)
        translations.append(translation)
    return leopart.relocate.PeriodicFacetPairing(
        mesh, *trees, np.concatenate(facets).astype(np.int32),
        np.concatenate(translations))


def test_periodic():
    # Particles cross the periodic boundary, some of them during a step,
    # with a vector of the positions' shape that is not translated
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    trees = leopart.relocate.create_relocation_trees(mesh)
    pairing = pair_x_boundaries(mesh, trees)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    ptcls = leopart.Particles(mesh.comm, x, cells)
    ptcls.add_property("v", [2]).array[:] = ptcls.x.array
    x0 = gather(ptcls, ptcls.x.array)
    u = dolfinx.fem.Constant(mesh, np.array([1.0, 0.0]))
    v = ParticleCoefficient(mesh, ptcls, "v")
    tableau = tableaus.order4.classic()
    stepper = leopart.advect.RungeKutta(
        ptcls, tableau,
        {"x": expression(u, ptcls), "v": expression(-v, ptcls)})

    dt, num_steps = 0.1, 13

    def stage(i, t):
        # The start of the step is translated with the positions. If not,
        # a particle that crossed would cross again at the next stage,
        # after a walk through the whole mesh.
        assert np.allclose(
            ptcls.x.array - ptcls.property("x_start").array,
            [tableau.c[i] * dt, 0.0], rtol=0, atol=1e-14)

    for n in range(num_steps):
        stepper.step(mesh, *trees, n * dt, dt, stage, periodic=pairing)

    x1 = gather(ptcls, ptcls.x.array)
    assert x1.shape == x0.shape
    moved = x1 - x0 - [num_steps * dt, 0.0]
    assert np.allclose(moved, np.round(moved), rtol=0, atol=1e-13)
    assert np.all((x1 > -1e-13) & (x1 < 1 + 1e-13))
    growth = 1 - dt + dt**2 / 2 - dt**3 / 6 + dt**4 / 24
    assert np.allclose(gather(ptcls, ptcls.property("v").array),
                       x0 * growth**num_steps, rtol=0, atol=1e-13)


def test_without_positions():
    # Particles that do not move are not relocated, which would need the
    # trees
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    ptcls = leopart.Particles(mesh.comm, x, cells)
    ptcls.add_property("y", ()).array[:] = 1.0
    ids, x0 = ptcls.global_ids.copy(), ptcls.x.array.copy()
    y = ParticleCoefficient(mesh, ptcls, "y")
    stepper = leopart.advect.RungeKutta(
        ptcls, tableaus.order2.heun(), {"y": expression(-y, ptcls)})
    stepper.step(mesh, None, None, 0.0, 0.1)
    assert np.array_equal(ptcls.global_ids, ids)
    assert np.array_equal(ptcls.x.array, x0)
    assert not ptcls.property_exists("x_start")
    assert np.allclose(ptcls.property("y").array, 1 - 0.1 + 0.1**2 / 2)


def test_steppers_share_storage():
    # Of methods with two and four stages
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    ptcls = leopart.Particles(mesh.comm, x, cells)
    ptcls.add_property("y", ()).array[:] = 1.0
    rates = {"y": expression(-ParticleCoefficient(mesh, ptcls, "y"), ptcls)}
    heun, classic = (
        leopart.advect.RungeKutta(ptcls, tableau, rates)
        for tableau in (tableaus.order2.heun(), tableaus.order4.classic()))
    dt = 0.1
    second = 1 - dt + dt**2 / 2
    fourth = second - dt**3 / 6 + dt**4 / 24
    for stepper in (classic, heun, classic):
        stepper.step(mesh, None, None, 0.0, dt)
    assert np.allclose(ptcls.property("y").array, fourth**2 * second,
                       rtol=1e-14, atol=0)


@pytest.mark.parametrize("name", ["y_start", "y_rate_1"])
@pytest.mark.parametrize(("shape", "dtype"), [
    ((), np.float32), ((), np.int32), ((1,), np.float64), ((2,), np.float64)])
def test_unsuitable_storage(name, shape, dtype):
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    ptcls = leopart.Particles(mesh.comm, x, cells)
    ptcls.add_property("y", ())
    ptcls.add_property(name, shape, dtype)
    rates = {"y": expression(-ParticleCoefficient(mesh, ptcls, "y"), ptcls)}
    with pytest.raises(ValueError, match=f'"{name}" has'):
        leopart.advect.RungeKutta(ptcls, tableaus.order2.heun(), rates)
    # Nothing was added before the check failed
    assert not ptcls.property_exists("y_rate_0")


@pytest.mark.parametrize("name", ["y_start", "y_rate_1"])
def test_evolving_storage(name):
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    ptcls = leopart.Particles(mesh.comm, x, cells)
    for evolving in ("y", name):
        ptcls.add_property(evolving, ())
    rate = expression(-ParticleCoefficient(mesh, ptcls, "y"), ptcls)
    with pytest.raises(ValueError, match=f'"{name}" evolves'):
        leopart.advect.RungeKutta(
            ptcls, tableaus.order2.heun(), {"y": rate, name: rate})


def test_storage_takes_type_of_its_property():
    # And not that of the positions
    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD, 4, 4, dtype=np.float32)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    ptcls = leopart.Particles(mesh.comm, x, cells)
    ptcls.add_property("y", [2, 3], np.float64)
    tableau = tableaus.order2.heun()
    tableau.check_and_create_properties(ptcls, ["x", "y"])
    for name, shape, dtype in (("x", [2], np.float32),
                               ("y", [2, 3], np.float64)):
        for storage in storage_names(ptcls, [name], tableau):
            prop = ptcls.property(storage)
            assert list(prop.value_shape) == shape
            assert prop.array.dtype == dtype


@pytest.mark.parametrize(("shape", "dtype"), [([2], np.float32),
                                              ([3], np.float64)])
def test_unsuitable_storage_of_positions(shape, dtype):
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    x, cells = leopart.generation.mesh_fill(mesh, 2, seed=1)
    ptcls = leopart.Particles(mesh.comm, x, cells)
    ptcls.add_property("x_rate_1", shape, dtype)
    with pytest.raises(ValueError, match='"x_rate_1" has'):
        tableaus.order2.heun().check_and_create_properties(ptcls)
    assert not ptcls.property_exists("x_start")
