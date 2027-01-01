# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest
from helpers.common import create_mesh, smooth_function

import dolfinx
import leopart
import ufl
from leopart.forms import ParticleCoefficient, expression, form

CellType = dolfinx.mesh.CellType
cell_types = [CellType.triangle, CellType.tetrahedron,
              CellType.quadrilateral, CellType.hexahedron]
dtypes = [np.float32, np.float64]


def offsets(n, gdim):
    """The points of a unit domain, relative to its centre"""
    s = (np.arange(n) + 0.5) / n - 0.5
    return np.stack(np.meshgrid(*[s] * gdim, indexing="ij"),
                    axis=-1).reshape(-1, gdim)


def create_particles(mesh, size, margin=0.0, xdim=None):
    """Particles filling a unit mesh but for a margin at its boundary,
    with random "edges" of about the given size"""
    gdim = mesh.geometry.dim
    x, cells = leopart.generation.mesh_fill(mesh, 5, seed=1)
    keep = np.all((x > margin) & (x < 1 - margin), axis=1)
    x, cells = x[keep], cells[keep]
    if xdim is not None:
        x = np.c_[x, np.full((len(x), xdim - gdim), 0.5, dtype=x.dtype)]
    ptcls = leopart.Particles(mesh.comm, x, cells)
    edges = ptcls.add_property("edges", [gdim, gdim])
    rng = np.random.default_rng(3 + mesh.comm.rank)
    edges.array[:] = size * (
        np.eye(gdim) + rng.uniform(-0.4, 0.4, edges.array.shape))
    return ptcls


def relocate(points, mesh, **kwargs):
    points.relocate(
        mesh, *leopart.relocate.create_relocation_trees(mesh), **kwargs)


def total(comm, value):
    return comm.allreduce(value, op=MPI.SUM)


def assert_close(comm, values, exact, factor=200):
    scale = comm.allreduce(np.abs(exact).max(initial=0), op=MPI.MAX)
    error = comm.allreduce(np.abs(values - exact).max(initial=0),
                           op=MPI.MAX)
    assert scale > 0
    assert error <= factor * np.finfo(values.dtype).eps * scale


@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("cell_type", cell_types)
def test_place(cell_type, n, dtype):
    mesh = create_mesh(cell_type, dtype, 3)
    gdim = mesh.geometry.dim
    ptcls = create_particles(mesh, 0.1)
    edges = ptcls.property("edges").array
    domains = leopart.subparticles.ParticleDomains(ptcls, n)
    points = domains.points
    assert points.num_particles == 0

    # Each call replaces the points of the last, and zeroes their
    # properties
    tag = points.add_property("tag", ())
    for _ in range(2):
        domains.place(edges)
        assert domains.points is points
        assert points.x.array.dtype == dtype
        assert points.num_particles == n**gdim * ptcls.num_particles
        assert np.all(tag.array == 0)
        tag.array[:] = 1

    parent = points.property("parent_index").array
    assert np.array_equal(
        parent, np.repeat(np.arange(ptcls.num_particles), n**gdim))
    assert np.all(points.property("parent_rank").array == mesh.comm.rank)
    assert np.array_equal(points.particle_to_cell,
                          ptcls.particle_to_cell[parent])
    exact = ptcls.x.array[:, None] + np.einsum(
        "pij,qj->pqi", edges, offsets(n, gdim))
    assert_close(mesh.comm, points.x.array, exact.reshape(-1, gdim), 10)


def test_place_keeps_further_position_components():
    mesh = create_mesh(CellType.triangle, np.float64, 3)
    ptcls = create_particles(mesh, 0.1, xdim=3)
    domains = leopart.subparticles.ParticleDomains(ptcls)
    domains.place(ptcls.property("edges").array)
    assert domains.points.x.array.shape == (4 * ptcls.num_particles, 3)
    assert np.array_equal(domains.points.x.array[:, 2],
                          np.repeat(ptcls.x.array[:, 2], 4))


@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("cell_type", cell_types)
def test_average_across_processes(cell_type, dtype):
    """The mean of a cubic over each domain, with points in other cells
    and on other processes than their particles"""
    mesh = create_mesh(cell_type, dtype, 4)
    gdim = mesh.geometry.dim
    ptcls = create_particles(mesh, 0.3, margin=0.2)
    edges = ptcls.property("edges")
    domains = leopart.subparticles.ParticleDomains(ptcls)
    points = domains.points
    source = points.add_property("f", [2])
    target = ptcls.add_property("f", [2])

    def f(x):
        return np.stack([x[0]**3 - x[1], x[0] * x[1]**2 + x[gdim - 1]])

    num_points = total(mesh.comm, 2**gdim * ptcls.num_particles)
    for scale in (1.0, 0.5):
        E = (scale * edges.array).astype(dtype)
        domains.place(E)
        relocate(points, mesh)
        assert total(mesh.comm, points.num_particles) == num_points
        num_away = total(mesh.comm, int(np.sum(
            points.property("parent_rank").array != mesh.comm.rank)))
        assert (num_away > 0) == (mesh.comm.size > 1)

        source.interpolate(f)
        target.array[:] = np.nan
        domains.average(source, target)
        x = ptcls.x.array[:, None] + np.einsum(
            "pij,qj->pqi", E, offsets(2, gdim))
        exact = f(np.moveaxis(x, -1, 0)).mean(axis=-1).T
        assert_close(mesh.comm, target.array, exact)


def test_average_after_particles_change():
    """Particles added, deleted and relocated between placings"""
    mesh = create_mesh(CellType.triangle, np.float64, 4)
    ptcls = create_particles(mesh, 0.2, margin=0.2)
    edges = ptcls.property("edges")
    domains = leopart.subparticles.ParticleDomains(ptcls)
    source = domains.points.add_property("x", [2])
    target = ptcls.add_property("mean x", [2])
    for change in range(3):
        if change == 1:
            ptcls.delete_particles(
                np.arange(0, ptcls.num_particles, 3, dtype=np.int32))
        elif change == 2:
            ptcls.x.array[:] = 1 - ptcls.x.array
            relocate(ptcls, mesh)
        domains.place(edges.array)
        relocate(domains.points, mesh)
        source.array[:] = domains.points.x.array
        domains.average(source, target)
        assert_close(mesh.comm, target.array, ptcls.x.array)


@pytest.mark.parametrize("stop", [False, True])
def test_points_outside_mesh(stop):
    """Points out of the mesh stop at its boundary, or are deleted and
    then count as zero"""
    mesh = create_mesh(CellType.triangle, np.float64, 4)
    ptcls = create_particles(mesh, 0.3)
    E = ptcls.property("edges").array
    domains = leopart.subparticles.ParticleDomains(ptcls)
    points = domains.points
    domains.place(E)
    num_placed = total(mesh.comm, points.num_particles)
    if stop:
        mesh.topology.create_connectivity(1, 2)
        relocate(points, mesh, stop_facets=dolfinx.mesh.
                 exterior_facet_indices(mesh.topology))
    else:
        relocate(points, mesh)
    num_points = total(mesh.comm, points.num_particles)
    assert num_points == num_placed if stop else num_points < num_placed

    source = points.add_property("one", ())
    target = ptcls.add_property("one", ())
    source.array[:] = 1
    domains.average(source, target)
    if stop:
        assert np.all(target.array == 1)
    else:
        x = ptcls.x.array[:, None] + np.einsum(
            "pij,qj->pqi", E, offsets(2, 2))
        inside = np.all((x > 0) & (x < 1), axis=-1)
        assert np.array_equal(target.array, inside.mean(axis=1))


@pytest.mark.parametrize("margin", [0.0, 0.2])
@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("cell_type", cell_types)
def test_power_of_force(cell_type, dtype, margin):
    """The power of the force of the domains on a flow is minus the rate
    of change of the energy of the particles by the mean gradient, also
    where points were deleted"""
    mesh = create_mesh(cell_type, dtype, 4)
    gdim = mesh.geometry.dim
    ptcls = create_particles(mesh, 0.25, margin=margin)
    stress = ptcls.add_property("stress", [gdim, gdim])
    volume = ptcls.add_property("volume", ())
    rng = np.random.default_rng(11 + mesh.comm.rank)
    stress.array[:] = rng.random(stress.array.shape)
    volume.array[:] = rng.random(volume.array.shape)
    mean_gradient = ptcls.add_property("grad u", [gdim, gdim])

    domains = leopart.subparticles.ParticleDomains(ptcls)
    points = domains.points
    stress_q = points.add_property("stress", [gdim, gdim])
    volume_q = points.add_property("volume", ())
    gradient_q = points.add_property("grad u", [gdim, gdim])

    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (gdim,)))
    u = smooth_function(V, 0)
    power = form(
        -ParticleCoefficient(mesh, points, "volume") * ufl.inner(
            ParticleCoefficient(mesh, points, "stress"), ufl.grad(u))
        * leopart.forms.particle_measure(mesh, points))
    gradient = expression(ufl.grad(u), points)

    domains.place(ptcls.property("edges").array)
    parent = points.property("parent_index").array
    stress_q.array[:] = stress.array[parent]
    volume_q.array[:] = volume.array[parent] / 2**gdim
    relocate(points, mesh)

    gradient_q.interpolate(gradient)
    domains.average(gradient_q, mean_gradient)
    rates = volume.array * np.einsum(
        "pij,pij->p", stress.array, mean_gradient.array)
    rate = total(mesh.comm, rates.sum(dtype=np.float64))
    scale = total(mesh.comm, np.abs(rates).sum(dtype=np.float64))
    assembled = total(mesh.comm, leopart.forms.assemble_scalar(power))
    assert abs(assembled + rate) <= 200 * np.finfo(dtype).eps * scale


def test_invalid_arguments():
    mesh = create_mesh(CellType.triangle, np.float64, 3)
    ptcls = create_particles(mesh, 0.1)
    with pytest.raises(ValueError, match="point along each edge"):
        leopart.subparticles.ParticleDomains(ptcls, 0)
    domains = leopart.subparticles.ParticleDomains(ptcls)
    n = ptcls.num_particles
    with pytest.raises(ValueError, match="square matrix"):
        domains.place(np.zeros((n + 1, 2, 2)))
    with pytest.raises(ValueError, match="square"):
        domains.place(np.zeros((n, 2, 1)))
    with pytest.raises(TypeError):
        domains.place(np.zeros((n, 2, 2), dtype=np.float32))
    domains.place(ptcls.property("edges").array)
    with pytest.raises(ValueError, match="value size"):
        domains.average(domains.points.x, ptcls.property("edges"))
    with pytest.raises(ValueError, match="of the points"):
        domains.average(ptcls.x, ptcls.x)
