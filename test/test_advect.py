# Copyright (c) 2023-2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart

tableaus = [
    leopart.advect.tableaus.order1.forward_euler(),
    leopart.advect.tableaus.order2.generic_alpha(0.5),
    leopart.advect.tableaus.order2.explicit_midpoint(),
    leopart.advect.tableaus.order2.heun(),
    leopart.advect.tableaus.order2.ralston(),
    leopart.advect.tableaus.order3.generic_alpha(0.5),
    leopart.advect.tableaus.order3.heun(),
    leopart.advect.tableaus.order3.wray(),
    leopart.advect.tableaus.order3.ralston(),
    leopart.advect.tableaus.order3.ssp(),
    leopart.advect.tableaus.order4.classic(),
    leopart.advect.tableaus.order4.kutta1901(),
    leopart.advect.tableaus.order4.ralston(),
]

low_storage_tableaus = [
    leopart.advect.tableaus.low_storage.order1.forward_euler(),
    leopart.advect.tableaus.low_storage.order2.heun(),
    leopart.advect.tableaus.low_storage.order3.williamson(),
    leopart.advect.tableaus.low_storage.order4.carpenter_kennedy(),
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tableau", tableaus + low_storage_tableaus)
def test_advect_exact_space(tableau, dtype):
    mesh = dolfinx.mesh.create_rectangle(
        MPI.COMM_WORLD, [[-1.0, -1.0], [1.0, 1.0]], [8, 8], dtype=dtype)

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (mesh.geometry.dim,)))
    u = dolfinx.fem.Function(V, dtype=dtype)
    u.interpolate(lambda x: np.stack((x[1], -x[0])))

    xp = np.array([
                   [0.1, 0.0, 0.0],
                   [0.0, 0.2, 0.0],
                   [0.1215, -0.35, 0.0],
                   [-0.4, 0.5, 0.0],
                   [np.pi / 11.0, -np.pi / 10.0, 0.0]
                   ], dtype=np.double)

    # All particles traverse single rotation in same time frame
    r = np.linalg.norm(xp, axis=1)
    d = 2 * np.pi * r
    speed = np.linalg.norm(xp, axis=1)
    t_max = d / speed
    assert np.all(np.isclose(t_max, t_max[0]))
    t_max = t_max[0]

    # In float32 the accumulated rounding is about 1e-6, which the
    # fourth order schemes' error reaches at 80 steps, and that of the
    # low-storage one, whose error is some 2.5 times smaller, at 40. So
    # they take fewer, longer steps.
    if dtype == np.float32 and tableau.order == 4:
        n_steps_vals = np.array([12, 18, 24], dtype=int)
    else:
        n_steps_vals = np.array([40, 60, 80], dtype=int)
    l2_errors = np.zeros((xp.shape[0], n_steps_vals.shape[0]), dtype=np.double)
    dt_vals = t_max / n_steps_vals
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    for run_num, (dt, n_steps) in enumerate(zip(dt_vals, n_steps_vals)):
        xp_arr = xp if mesh.comm.rank == 0 else np.zeros((0, 3))
        ptcls = leopart.Particles(
            mesh.comm, xp_arr.astype(dtype),
            np.zeros(xp_arr.shape[0], dtype=np.int32))
        ptcls.add_property("idx", [1])
        if mesh.comm.rank == 0:
            ptcls.property("idx").array.T[:] = np.arange(xp.shape[0],
                                                       dtype=np.double)
        ptcls.relocate_bbox(mesh, tree, global_tree)
        stepper = leopart.advect.RungeKutta(ptcls, tableau, {"x": u})

        t = 0.0
        for j in range(n_steps):
            t += dt
            stepper.step(mesh, tree, global_tree, t, dt)

        idxs = ptcls.property("idx").array[:, 0].astype(int)
        l2_err = np.linalg.norm(ptcls.x.array - xp[idxs], axis=1)
        idxs = np.concatenate(mesh.comm.allgather(idxs))
        l2_err = np.concatenate(mesh.comm.allgather(l2_err))
        l2_errors[idxs, run_num] = l2_err

    rates = np.log(l2_errors[:, 1:] / l2_errors[:, :-1]) \
            / np.log(dt_vals[1:] / dt_vals[:-1])
    TOL = 1e-1
    assert np.all(rates > tableau.order - TOL)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gdim", [2, 3])
@pytest.mark.parametrize("tableau", tableaus)
def test_tableau_check_and_create_properties(gdim, tableau, dtype):
    if gdim == 2:
        mesh = dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, 8, 8, dtype=dtype)
    else:
        mesh = dolfinx.mesh.create_unit_cube(
            MPI.COMM_WORLD, 4, 4, 4, dtype=dtype)

    xp, p2c = leopart.generation.mesh_fill(mesh, 1, seed=1)
    if gdim == 2:
        xp = np.c_[xp, np.zeros_like(xp[:, 0])]
    ptcls = leopart.Particles(mesh.comm, xp, p2c)

    tableau.check_and_create_properties(ptcls)

    assert ptcls.property_exists(tableau.property_name_start("x"))
    xdim = ptcls.x.value_shape
    assert ptcls.property(tableau.property_name_start("x")).value_shape == xdim
    # The properties take the dtype of the positions
    property_type = type(ptcls.property(tableau.property_name_start("x")))
    assert property_type is type(ptcls.x)
    for s in range(tableau.num_stages):
        assert ptcls.property_exists(tableau.property_name_substep(s, "x"))
        k = ptcls.property(tableau.property_name_substep(s, "x"))
        assert k.value_shape == xdim
        assert type(k) is property_type


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gdim", [2, 3])
@pytest.mark.parametrize("tableau", low_storage_tableaus)
def test_low_storage_tableau_check_and_create_properties(gdim, tableau, dtype):
    if gdim == 2:
        mesh = dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, 8, 8, dtype=dtype)
    else:
        mesh = dolfinx.mesh.create_unit_cube(
            MPI.COMM_WORLD, 4, 4, 4, dtype=dtype)

    xp, p2c = leopart.generation.mesh_fill(mesh, 1, seed=1)
    if gdim == 2:
        xp = np.c_[xp, np.zeros_like(xp[:, 0])]
    ptcls = leopart.Particles(mesh.comm, xp, p2c)

    # One property whatever the number of stages, with the value shape and
    # dtype of the positions, and neither the start position nor the
    # stages' velocities of a ButcherTableau
    assert not ptcls.property_exists(tableau.property_name_increment("x"))
    tableau.check_and_create_properties(ptcls)
    tableau.check_and_create_properties(ptcls)
    assert not ptcls.property_exists("x_start")
    assert not ptcls.property_exists("x_rate_0")
    assert not ptcls.property_exists(tableau.property_name_rate("x"))
    dx = ptcls.property(tableau.property_name_increment("x"))
    assert dx.value_shape == ptcls.x.value_shape
    assert dx.array.dtype == dtype

    # The rate of change is stored if it is asked for
    tableau.check_and_create_properties(ptcls, ["x"], ["x"])
    rate = ptcls.property(tableau.property_name_rate("x"))
    assert rate.value_shape == ptcls.x.value_shape
    assert rate.array.dtype == dtype
    assert tableau.num_stages == len(tableau.A) == len(tableau.B) \
        == len(tableau.c)


def test_low_storage_tableau_rejects_sizes_that_differ():
    with pytest.raises(RuntimeError, match="differ in size"):
        leopart.advect.LowStorageTableau(
            2, np.array([0.0, -1.0]), np.array([1.0, 0.5]), np.array([0.0]))


def test_butcher_tableau_from_arrays():
    # Heun's method
    a, b, c = np.array([[0.0, 0.0], [1.0, 0.0]]), [0.5, 0.5], [0.0, 1.0]
    tableau = leopart.advect.ButcherTableau(a, b, c)
    assert tableau.num_stages == 2
    assert np.array_equal(tableau.a, a)
    assert np.array_equal(tableau.b, b)
    assert np.array_equal(tableau.c, c)


@pytest.mark.parametrize(("shape", "num_b", "num_c", "match"), [
    ((1, 4), 2, 2, "not square"),
    ((2, 2), 3, 2, "b size 3"),
    ((2, 2), 2, 1, "c size 1")])
def test_butcher_tableau_rejects_shapes_that_differ(
        shape, num_b, num_c, match):
    with pytest.raises(RuntimeError, match=match):
        leopart.advect.ButcherTableau(
            np.zeros(shape), [0.0] * num_b, [0.0] * num_c)


def test_low_storage_tableau_rejects_no_stages():
    empty = np.array([], dtype=np.float64)
    with pytest.raises(RuntimeError, match="no stages"):
        leopart.advect.LowStorageTableau(1, empty, empty, empty)


def test_low_storage_tableau_rejects_an_increment_of_another_shape():
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    xp, p2c = leopart.generation.mesh_fill(mesh, 1, seed=1)
    xp = np.c_[xp, np.zeros_like(xp[:, 0])]
    ptcls = leopart.Particles(mesh.comm, xp, p2c)
    tableau = leopart.advect.tableaus.low_storage.order2.heun()
    ptcls.add_property(tableau.property_name_increment("x"), [2])
    with pytest.raises(ValueError, match="another value shape"):
        tableau.check_and_create_properties(ptcls)


def test_low_storage_tableau_takes_float64_arrays_alone():
    A, B, c = np.array([0.0, -1.0]), np.array([1.0, 0.5]), np.array([0.0, 1.0])
    tableau = leopart.advect.LowStorageTableau(2, A, B, c)
    assert np.array_equal(tableau.A, A)
    assert np.array_equal(tableau.B, B)
    assert np.array_equal(tableau.c, c)
    with pytest.raises(TypeError):
        leopart.advect.LowStorageTableau(2, list(A), list(B), list(c))
    with pytest.raises(TypeError):
        leopart.advect.LowStorageTableau(2, A.astype(np.float32), B, c)


def test_low_storage_tableau_stores_a_zero_first_scale():
    # The first stage does not read the increment, and the tableau shows
    # the method that is integrated
    tableau = leopart.advect.LowStorageTableau(
        2, np.array([0.5, -1.0]), np.array([1.0, 0.5]), np.array([0.0, 1.0]))
    assert np.array_equal(tableau.A, [0.0, -1.0])


def test_low_storage_step_does_not_take_stop_facets():
    # A stop at a stage would be carried into the end of the step, so
    # only a ButcherTableau's step stops particles
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
    u = dolfinx.fem.Function(V)
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    xp, p2c = leopart.generation.mesh_fill(mesh, 1, seed=1)
    ptcls = leopart.Particles(mesh.comm, xp, p2c)
    tableau = leopart.advect.tableaus.low_storage.order2.heun()
    stepper = leopart.advect.RungeKutta(ptcls, tableau, {"x": u})
    with pytest.raises(ValueError, match="use a ButcherTableau"):
        stepper.step(mesh, tree, global_tree, 0.0, 0.01,
                     stop_facets=np.array([0], dtype=np.int32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_low_storage_step_does_not_read_the_increment(dtype):
    # The first stage scales the increment by zero, so what an earlier
    # step, or anything else, left in it does not reach the positions:
    # not even NaN, which a product with zero would keep
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8, dtype=dtype)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
    u = dolfinx.fem.Function(V, dtype=dtype)
    u.interpolate(lambda x: np.stack((0.1 * x[1], -0.1 * x[0])))
    tree, global_tree = leopart.relocate.create_relocation_trees(mesh)
    tableau = leopart.advect.tableaus.low_storage.order3.williamson()

    positions = []
    for fill in (0.0, np.nan):
        xp, p2c = leopart.generation.mesh_fill(mesh, 3, seed=1)
        xp = np.c_[xp, np.zeros_like(xp[:, 0])]
        ptcls = leopart.Particles(mesh.comm, xp, p2c)
        stepper = leopart.advect.RungeKutta(ptcls, tableau, {"x": u})
        ptcls.property(
            tableau.property_name_increment("x")).array[:] = fill
        stepper.step(mesh, tree, global_tree, 0.0, 0.01)
        ids = np.argsort(ptcls.global_ids)
        positions.append(ptcls.x.array[ids].copy())
    assert np.all(np.isfinite(positions[1]))
    assert np.array_equal(positions[0], positions[1])
    # Positions keep their third component on a 2D mesh
    assert not np.any(positions[0][:, 2])
