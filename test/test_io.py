# Copyright (c) 2023-2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

import pathlib
import shutil
import subprocess
import xml.etree.ElementTree as ET

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart

# Some tests read the files with HDF5's h5dump
needs_h5dump = pytest.mark.skipif(
    shutil.which("h5dump") is None, reason="h5dump not found")


def read_dataset(h5_filename, path, dtype, num_cols):
    """The dataset as stored, read on this process"""
    out = h5_filename.with_suffix(".bin")
    subprocess.run(
        ["h5dump", "-d", path, "-b", "NATIVE", "-o", str(out),
         str(h5_filename)],
        check=True, capture_output=True)
    return np.fromfile(out, dtype=dtype).reshape((-1, num_cols))


def gather(comm, data):
    """The data of every process in order of rank, on process 0"""
    data = comm.gather(np.array(data))
    return np.concatenate(data) if comm.rank == 0 else None


def read_step(filename, step):
    """On process 0, the datasets of a step named in the XDMF file, by
    attribute name, with the positions as "x", and the step's time"""
    grid = ET.parse(filename).getroot().findall("Domain/Grid/Grid")[step]
    num_global = int(grid.find("Topology").attrib["NumberOfElements"])
    items = {"x": grid.find("Geometry/DataItem")}
    for attribute in grid.findall("Attribute"):
        items[attribute.attrib["Name"]] = attribute.find("DataItem")

    data = {}
    for name, item in items.items():
        num_rows, num_cols = map(int, item.attrib["Dimensions"].split())
        assert num_rows == num_global
        kind = {"Float": "f", "Int": "i"}[item.attrib["NumberType"]]
        dtype = np.dtype(kind + item.attrib["Precision"])
        h5_name, path = item.text.split(":")
        data[name] = read_dataset(
            filename.parent / h5_name, path, dtype, num_cols)
        assert data[name].shape == (num_global, num_cols)
        assert data[name].dtype == dtype
    return data, float(grid.find("Time").attrib["Value"])


property_types = {"f64": (np.float64, 1), "f32": (np.float32, 2),
                  "i32": (np.int32, 3), "i64": (np.int64, 1),
                  "i8": (np.int8, 4)}


@needs_h5dump
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gdim", [2, 3])
def test_xdmf_output(tempdir, dtype, gdim):
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_rectangle(
        comm, [[-1.0, -1.0], [1.0, 1.0]], [4, 4],
        cell_type=dolfinx.mesh.CellType.triangle, dtype=dtype)
    x, p2c = leopart.generation.mesh_fill(mesh, 5, seed=1)
    if gdim == 3:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    x = np.ascontiguousarray(x[:, :gdim])
    ptcls = leopart.Particles(comm, x, p2c)
    for name, (property_dtype, value_size) in property_types.items():
        ptcls.add_property(name, [value_size], property_dtype)

    def set_properties(scale):
        # Values identifying the particle and the component
        ids = ptcls.global_ids
        for name, (_, value_size) in property_types.items():
            ptcls.property(name).array[:] = scale * (
                (ids[:, None] % 30) + np.arange(value_size)[None, :] - 3)

    # Two steps at the same time, and one with no properties
    filename = pathlib.Path(tempdir) / "particles.xdmf"
    names = list(property_types)
    expected = []
    with leopart.io.XDMFParticlesFile(comm, filename) as fi:
        for step, (t, scale, step_names) in enumerate(
                [(0.25, 1, names), (0.25, 2, names[::2]), (1.0, 3, [])]):
            set_properties(scale)
            fi.write_particles(ptcls, t, step_names)
            assert fi.step_count == step + 1
            data = {name: gather(comm, ptcls.property(name).array)
                    for name in step_names}
            data["x"] = gather(comm, ptcls.x.array)
            data["global_ids"] = gather(comm, ptcls.global_ids)
            expected.append((data, t))

    if comm.rank != 0:
        return
    assert len(ET.parse(filename).getroot().findall(
        "Domain/Grid/Grid")) == len(expected)
    for step, (data, t) in enumerate(expected):
        written, written_t = read_step(filename, step)
        assert written_t == t
        assert set(written) == set(data)
        assert written["x"].dtype == dtype
        assert written["x"].shape[1] == gdim
        assert written["global_ids"].dtype == np.int64
        for name, values in data.items():
            if name in property_types:
                # int8 is written as int32
                property_dtype = property_types[name][0]
                assert written[name].dtype == (
                    np.int32 if property_dtype == np.int8 else property_dtype)
            assert np.array_equal(
                written[name], values.reshape(written[name].shape))


@needs_h5dump
def test_xdmf_output_empty_processes(tempdir):
    # Every particle on process 0, and then none anywhere
    comm = MPI.COMM_WORLD
    n = 7 if comm.rank == 0 else 0
    x = np.arange(3.0 * n).reshape((n, 3))
    ptcls = leopart.Particles(comm, x, np.zeros(n, dtype=np.int32))
    ptcls.add_property("v", [3])
    ptcls.property("v").array[:] = -x

    filename = pathlib.Path(tempdir) / "particles.xdmf"
    fi = leopart.io.XDMFParticlesFile(comm, filename, "w")
    fi.write_particles(ptcls, 0.0, ["v"])
    ptcls.delete_particles(np.arange(n, dtype=np.int32))
    fi.write_particles(ptcls, 1.0, ["v"])
    fi.close()
    fi.close()

    if comm.rank != 0:
        return
    written, _ = read_step(filename, 0)
    assert np.array_equal(written["x"], x)
    assert np.array_equal(written["v"], -x)
    assert np.array_equal(written["global_ids"].ravel(), np.arange(n))
    written, _ = read_step(filename, 1)
    assert all(values.shape[0] == 0 for values in written.values())


def by_id(comm, ptcls, names):
    """On every process, the particles of all, in order of global ID"""
    ids = np.concatenate(comm.allgather(np.array(ptcls.global_ids)))
    order = np.argsort(ids)
    data = {"global_ids": ids[order]}
    for name in names:
        prop = ptcls.x if name == "x" else ptcls.property(name)
        data[name] = np.concatenate(
            comm.allgather(np.array(prop.array)))[order]
    return data


def assert_same_particles(comm, ptcls, expected):
    data = by_id(comm, ptcls, [n for n in expected if n != "global_ids"])
    for name, values in expected.items():
        assert data[name].dtype == values.dtype
        assert data[name].shape == values.shape
        assert np.array_equal(data[name], values)


def create_particles(comm, dtype=np.float64, gdim=2):
    """A mesh, its trees and particles with a property of each type and
    of several shapes"""
    mesh = dolfinx.mesh.create_unit_square(comm, 5, 5, dtype=dtype)
    trees = leopart.relocate.create_relocation_trees(mesh)
    x, p2c = leopart.generation.mesh_fill(mesh, 4, seed=3)
    x = np.c_[x, np.zeros((len(x), gdim - 2), dtype=dtype)]
    ptcls = leopart.Particles(comm, x, p2c)
    rng = np.random.default_rng(comm.rank)
    for name, shape, property_dtype in [
            ("F", (2, 2), np.float64), ("s", (), np.float32),
            ("one", (1,), np.int64), ("i32", (3,), np.int32),
            ("i8", (2,), np.int8), ("T", (2, 1, 3), np.float64)]:
        prop = ptcls.add_property(name, shape, property_dtype)
        prop.array[...] = rng.uniform(-100, 100, prop.array.shape)
    return mesh, trees, ptcls


all_names = ["T", "F", "s", "one", "i32", "i8"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("write_alone", "read_alone"), [
    (False, False), (True, False), (False, True)])
def test_read_particles(tempdir, dtype, write_alone, read_alone):
    """Particles written on one number of processes and read on another"""
    world = MPI.COMM_WORLD
    filename = pathlib.Path(tempdir) / "particles.xdmf"

    expected = None
    comm = MPI.COMM_SELF if write_alone else world
    if world.rank == 0 or not write_alone:
        _, _, ptcls = create_particles(comm, dtype)
        # The newest particles are deleted, so the next ID is not after
        # the largest
        num_global = comm.allreduce(ptcls.num_particles)
        ptcls.delete_particles(np.flatnonzero(
            ptcls.global_ids >= num_global - 5).astype(np.int32))
        with leopart.io.XDMFParticlesFile(comm, filename) as fi:
            fi.write_particles(ptcls, 0.1, all_names)
            first = by_id(comm, ptcls, ["x", *all_names])
            ptcls.property("F").array[:] *= -1
            fi.write_particles(ptcls, 1 / 3, ["F"])
            second = by_id(comm, ptcls, ["x", "F"])
        expected = num_global, first, second
    num_global, first, second = world.bcast(expected)

    comm = MPI.COMM_SELF if read_alone else world
    if world.rank != 0 and read_alone:
        return
    mesh = dolfinx.mesh.create_unit_square(comm, 5, 5, dtype=dtype)
    trees = leopart.relocate.create_relocation_trees(mesh)
    with leopart.io.XDMFParticlesFile(comm, filename, "r") as fi:
        assert fi.times == [0.1, 1 / 3]
        ptcls = fi.read_particles(mesh, *trees, step=0)
        last = fi.read_particles(mesh, *trees)
        with pytest.raises(IndexError):
            fi.read_particles(mesh, *trees, step=2)
    assert_same_particles(comm, ptcls, first)
    assert_same_particles(comm, last, second)
    with pytest.raises(IndexError):
        last.property("s")

    added = ptcls.add_particles(
        np.full((1, 2), 0.5, dtype=dtype), np.zeros(1, dtype=np.int32))
    assert ptcls.global_ids[added[0]] == num_global + comm.rank


def test_read_no_particles(tempdir):
    comm = MPI.COMM_WORLD
    mesh, trees, ptcls = create_particles(comm, gdim=3)
    ptcls.delete_particles(np.arange(ptcls.num_particles, dtype=np.int32))
    filename = pathlib.Path(tempdir) / "particles.xdmf"
    with leopart.io.XDMFParticlesFile(comm, filename) as fi:
        fi.write_particles(ptcls, 0.0, all_names)
        # Read from the file being written
        ptcls = fi.read_particles(mesh, *trees)
    assert ptcls.num_particles == 0
    assert ptcls.x.array.shape == (0, 3)
    assert ptcls.property("F").array.shape == (0, 2, 2)


def test_append(tempdir):
    """Steps added to a file, the first in place of a step that is in
    the HDF5 file only, as an interrupted write leaves it"""
    comm = MPI.COMM_WORLD
    mesh, trees, ptcls = create_particles(comm)
    filename = pathlib.Path(tempdir) / "particles.xdmf"
    with leopart.io.XDMFParticlesFile(comm, filename) as fi:
        fi.write_particles(ptcls, 0.0, all_names)
        expected = [by_id(comm, ptcls, ["x", *all_names])]
        comm.Barrier()
        index = filename.read_text()
        comm.Barrier()
        fi.write_particles(ptcls, 1.0, all_names)
    if comm.rank == 0:
        filename.write_text(index)
    comm.Barrier()

    # Fewer particles than in the step replaced
    ptcls.delete_particles(np.arange(
        ptcls.num_particles // 2, dtype=np.int32))
    for t in (2.0, 3.0):
        with leopart.io.XDMFParticlesFile(comm, filename, "a") as fi:
            assert fi.step_count == len(expected)
            fi.write_particles(ptcls, t, ["F"])
            expected.append(by_id(comm, ptcls, ["x", "F"]))

    with leopart.io.XDMFParticlesFile(comm, filename, "r") as fi:
        assert fi.times == [0.0, 2.0, 3.0]
        for step, data in enumerate(expected):
            assert_same_particles(
                comm, fi.read_particles(mesh, *trees, step), data)


def test_restart(tempdir):
    """A run stopped, and continued from its file, ends as one that was
    not"""
    comm = MPI.COMM_WORLD
    mesh, trees, ptcls = create_particles(comm)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
    u = dolfinx.fem.Function(V)
    u.interpolate(lambda x: np.stack((
        x[0] * (1 - x[0]) * (1 - 2 * x[1]),
        -x[1] * (1 - x[1]) * (1 - 2 * x[0]))))

    def run(ptcls, num_steps):
        stepper = leopart.advect.RungeKutta(
            ptcls, leopart.advect.tableaus.order4.classic(), {"x": u})
        for _ in range(num_steps):
            stepper.step(mesh, *trees, 0.0, 0.1)

    filename = pathlib.Path(tempdir) / "particles.xdmf"
    run(ptcls, 10)
    with leopart.io.XDMFParticlesFile(comm, filename) as fi:
        fi.write_particles(ptcls, 1.0, ["F"])
    with leopart.io.XDMFParticlesFile(comm, filename, "r") as fi:
        restarted = fi.read_particles(mesh, *trees)
    run(ptcls, 10)
    run(restarted, 10)

    data = by_id(comm, restarted, ["x", "F"])
    expected = by_id(comm, ptcls, ["x", "F"])
    assert np.array_equal(data["global_ids"], expected["global_ids"])
    assert np.array_equal(data["F"], expected["F"])
    assert np.allclose(data["x"], expected["x"], rtol=0, atol=1e-13)


def test_xdmf_modes(tempdir):
    comm = MPI.COMM_WORLD
    filename = pathlib.Path(tempdir) / "p.xdmf"
    with pytest.raises(ValueError, match="Mode must be"):
        leopart.io.XDMFParticlesFile(comm, filename, "x")
    # On every process
    for mode in ("r", "a"):
        with pytest.raises(FileNotFoundError):
            leopart.io.XDMFParticlesFile(comm, filename, mode)


def test_replace_files(tempdir):
    """Files opened to be replaced have no steps, also before a write"""
    comm = MPI.COMM_WORLD
    mesh, trees, ptcls = create_particles(comm)
    filename = pathlib.Path(tempdir) / "p.xdmf"
    with leopart.io.XDMFParticlesFile(comm, filename) as fi:
        fi.write_particles(ptcls, 0.0)
        fi.write_particles(ptcls, 1.0)
    leopart.io.XDMFParticlesFile(comm, filename, "w").close()
    with leopart.io.XDMFParticlesFile(comm, filename, "r") as fi:
        assert fi.times == []

    with leopart.io.XDMFParticlesFile(comm, filename, "a") as fi:
        fi.write_particles(ptcls, 2.0, ["F"])
    with leopart.io.XDMFParticlesFile(comm, filename, "r") as fi:
        assert fi.times == [2.0]
        assert_same_particles(comm, fi.read_particles(mesh, *trees),
                              by_id(comm, ptcls, ["x", "F"]))


@pytest.mark.parametrize("mode", ["r", "a"])
def test_open_invalid_files(tempdir, mode):
    """An error is raised on every process"""
    comm = MPI.COMM_WORLD
    filename = pathlib.Path(tempdir) / "p.xdmf"
    leopart.io.XDMFParticlesFile(comm, filename).close()

    time = '<Grid><Grid><Time Value="{}"/></Grid></Grid>'
    for domain, error in [("", AttributeError),
                          (time.format("a"), ValueError)]:
        if comm.rank == 0:
            filename.write_text(f"<Xdmf><Domain>{domain}</Domain></Xdmf>")
        comm.Barrier()
        with pytest.raises(error):
            leopart.io.XDMFParticlesFile(comm, filename, mode)

    h5_filename = filename.with_suffix(".h5")
    if comm.rank == 0:
        filename.write_text("<Xdmf><Domain><Grid/></Domain></Xdmf>")
        h5_filename.unlink()
    comm.Barrier()
    with pytest.raises(FileNotFoundError):
        leopart.io.XDMFParticlesFile(comm, filename, mode)
    comm.Barrier()
    assert not h5_filename.exists()


def test_write_repeated_property(tempdir):
    comm = MPI.COMM_WORLD
    _, _, ptcls = create_particles(comm)
    filename = pathlib.Path(tempdir) / "p.xdmf"
    with leopart.io.XDMFParticlesFile(comm, filename) as fi:
        with pytest.raises(ValueError, match="Repeated property name"):
            fi.write_particles(ptcls, 0.0, ["F", "s", "F"])
        assert fi.step_count == 0
